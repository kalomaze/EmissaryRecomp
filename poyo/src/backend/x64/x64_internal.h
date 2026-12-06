// Poyo x86-64 backend internals: the assembler wrapper shared by the stubs and the region emitter, and the region
// emitter itself. Uses Poyo's native TextWriter + CodeWriter (x64_emitter.h).
#pragma once

#include "backend/backend.h"
#include "backend/x64/x64_backend.h"
#include "backend/x64/x64_emitter.h"
#include "base/cpu_features.h"
#include "ir/ir.h"
#include "ir/regalloc.h"
#include "runtime/jit_abi.h"

#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <vector>

namespace poyo::backend::x64 {

#if defined(_WIN32)
inline constexpr bool kWin64 = true;
#else
inline constexpr bool kWin64 = false;
#endif

// [CTX + Disp(offsetof(State, field))] addresses a State field (CTX = State + kCtxBiasX64).
constexpr int32_t Disp(uint32_t stateOffset) { return static_cast<int32_t>(stateOffset) - abi::kCtxBiasX64; }
constexpr int32_t SlotDisp(uint32_t slot) { return Disp(abi::ScratchOffset(slot)); }
inline constexpr int32_t kSpillDisp = SlotDisp(abi::kSlotSpill);
inline constexpr int32_t kTempIntDisp = SlotDisp(abi::kSlotTempInt);
inline constexpr int32_t kTempVecDisp = SlotDisp(abi::kSlotTempVec);
inline constexpr int32_t kThunkArgsDisp = SlotDisp(abi::kSlotThunkArgs);
inline constexpr uint32_t kShadowBytes = kWin64 ? 32 : 0;

// All 13 allocatable GPRs (every GPR except rsp, rbx, r15) and the 4 classic scratch GPRs / XMMs.
inline constexpr uint32_t kAllocIntMask = (1u << kRax) | (1u << kRcx) | (1u << kRdx) | (1u << kRbp) | (1u << kRsi) |
                                          (1u << kRdi) | (1u << kR8) | (1u << kR9) | (1u << kR10) | (1u << kR11) |
                                          (1u << kR12) | (1u << kR13) | (1u << kR14);
inline constexpr uint32_t kClassicIntTemps = (1u << kRax) | (1u << kRcx) | (1u << kRdx) | (1u << kR11);
inline constexpr uint32_t kClassicVecTemps = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 15);

// The backend's constants in the data arena (StubOffsets::constData + these offsets; 16-byte aligned entries).
enum ConstOffset : uint32_t {
    kConstCrvTable = 0,     // isa::kCrvTable, 16 x 8 bytes
    kConstSignMask = 128,   // {0x8000000000000000} x 2
    kConstAbsMask = 144,    // {0x7FFFFFFFFFFFFFFF} x 2
    kConstBit27 = 160,      // {0x0000000008000000} x 2  (Force25Bit: add, then mask)
    kConstMaskF0 = 176,     // {0xFFFFFFFFF0000000} x 2
    kConstTieMask = 192,    // {0x7FF000001FFFFFFF} x 2: the single-tie bits and the exponent (EmitFma's cold test)
    kConstTieValue = 208,   // {0x7FF0000010000000} x 2
    kConstOne = 224,        // {1.0} x 2
    kConstGqrTable = 240,       // the GQR table (jit_abi.h): 8 x {u32 value, u32 mask}, rewritten by the runtime
    kConstFrsqrteTable = 304,   // isa::kFrsqrteTable: 32 x {i32 base, i32 dec} (256 B)
    kConstFresTable = 560,      // isa::kFresTable: 32 x {i32 base, i32 dec} (256 B)
    kConstSdaTable = 816,       // SDA base table (r2, r13): 2 x {u32 value, u32 mask}, rewritten by the runtime
    kConstLow64Ones = 832,      // {0xFFFFFFFFFFFFFFFF, 0}: EmitFma scalar single vptest mask
    kConstSwap32x4 = 848,       // SSSE3/AVX pshufb: byte-swap each 32-bit lane (4x u32, 2x f32, 1x f32)
    kConstSwap64x2 = 864,       // SSSE3/AVX pshufb: byte-swap each 64-bit lane (2x u64, 1x f64)
    kConstBytes = 880,
};

// Shared helper stubs (StubOffsets::helpers[...]): cold-path code every region would otherwise carry its own copy of.
enum HelperStub : uint32_t {
    // call, r11d = the guest address, rax = the value in host order (its low 1 / 2 / 4 / 8 bytes stored big-endian):
    // a complete store (PoyoThunkStore: both pages' policy, slow path, dirty marks). Preserves every register but rax,
    // rcx, rdx, r11 and the flags.
    kStubStore1,
    kStubStore2,
    kStubStore4,
    kStubStore8,
    kStubSingleNaN,       // call, eax = single bits with an all-ones exponent -> rdx = ConvertToDouble bits (rcx clobbered)
    kStubDoubleToSingle,  // call, rax = double bits, ecx = biased exponent <= 896 -> eax = ConvertToSingle (rcx, rdx)
    kStubReset,           // jmp, eax = a call target: reset the host return stack (kSlotResetSp), dispatch eax
    kStubDispatch,        // jmp: dispatch eax (rcx, rdx clobbered)
    kStubInterpExit,      // jmp, rax = the interpreter's ExitReason: leave as HostExit
    // call, ecx = n: PoyoRtGqrWrite(state, n) (jit_abi.h "GQR table"). Preserves every register but rax, rcx, rdx,
    // r11 and the flags.
    kStubGqrWrite,
    // Quantized loads / stores whose GQR is only known at run time (x64_emit_psq.cpp), W=0 and W=1. Clobber rax, rcx,
    // rdx, r11, xmm0, xmm1, xmm2 and the flags; every allocatable register survives.
    //   load:  call, eax = canonical address, ecx = the GQR value -> xmm0 = the pair
    //   store: call, r11d = guest address, xmm0 = the pair, ecx = the GQR value (the complete store, slow path too)
    kStubPsqLoad0,
    kStubPsqLoad1,
    kStubPsqStore0,
    kStubPsqStore1,
    // jmp, eax = a pc outside the fetchable range (jit_abi.h "fetch exit"): leave as HostExit Invalid at it
    kStubFetchExit,
    kStubCount
};
static_assert(kStubCount <= 16);

struct Fixup {
    uint32_t field;   // offset of the rel32 field in the emitted bytes
    uint32_t next;    // offset of the next instruction (the field is target - (rx + next))
    bool data;        // target is a data-arena offset (else a code-arena offset)
    uint32_t target;
    bool cold = false;
};

struct CrossJump {
    uint32_t field;  // offset of rel32 field in the unified buffer (before hot/cold split)
    uint32_t next;   // offset of next instruction in the unified buffer
};

struct Config {
    CpuFeatures features;
    uint32_t (*interpThunk)(State*, uint32_t, uint32_t) noexcept = nullptr;
    uint64_t (*byteStats)[2 * static_cast<size_t>(ir::Op::Count) + 2] = nullptr;
};

using Address = Mem;

inline Reg64 R64(int id) { return Reg64(static_cast<uint8_t>(id)); }
inline Reg32 R32(int id) { return Reg32(static_cast<uint8_t>(id)); }
inline Reg8 R8(int id) { return Reg8(static_cast<uint8_t>(id)); }
inline Reg16 R16(int id) { return Reg16(static_cast<uint8_t>(id)); }
inline Xmm X(int id) { return Xmm(static_cast<uint8_t>(id)); }

// The assembler wrapper: position-independent code plus recorded fixups for everything that refers to the code
// arena, the data arena or a host function, so the bytes can be emitted into a scratch buffer and copied anywhere.
class Asm {
public:
    explicit Asm(CodeWriter& gen) : g(gen) {}
    CodeWriter& g;
    std::vector<Fixup> fixups;
    std::vector<Reloc> relocs;
    bool inCold = false;

    uint32_t Pos() const { return static_cast<uint32_t>(g.getSize()); }
    // Call right after emitting an instruction whose last rel32 field (followed by `immBytes` of immediate) refers
    // to code-arena offset `target` / data-arena offset `target`.
    void FixCode(uint32_t target, uint32_t immBytes = 0);
    void FixData(uint32_t target, uint32_t immBytes = 0);
    void LeaCode(const Reg64& r, uint32_t codeOffset);
    void LeaData(const Reg64& r, uint32_t dataOffset);
    void JmpCode(uint32_t codeOffset);                 // jmp rel32 to a code-arena offset
    void JccCode(int cc, uint32_t codeOffset);         // jcc rel32 (cc = x86 condition nibble)
    void CallCode(uint32_t codeOffset);                // call rel32 to a code-arena offset
    void MovAbs(const Reg64& r, const void* p);
    void CallAbs(const void* fn);  // movabs rax, fn; call rax
    // dispatch(pc): NPC = eax = pc, then jump through the dispatch table (rcx, rdx clobbered). eax must be word
    // aligned; an unfetchable one goes to the fetch exit (jit_abi.h).
    void DispatchStatic(uint32_t pc);  // pc must be fetchable (a static target is checked at compile time)
    void DispatchEax();  // eax already holds the pc
    void TableTargetEax();  // rdx = CODE + table[eax ^ 0x80000000] (rcx clobbered), or the fetch exit
    // Where TableTargetEax sends an unfetchable eax: the kStubFetchExit helper (regions), or a label (the stubs,
    // emitted before the helper offsets are known).
    uint32_t fetchExit = 0;
    const Label* fetchExitLabel = nullptr;
};

// Emits one region.
class Emitter : public Asm {
public:
    Emitter(CodeWriter& gen, const Config& cfg, const ir::Function& f, const ir::Allocation& a,
            const ir::TargetRegs& t, const RegionEnv& env)
        : Asm(gen), cfg_(cfg), f_(f), a_(a), t_(t), env_(env) {
        fetchExit = env.stubs.helpers[kStubFetchExit];
    }
    bool Run(std::string* error);
    uint32_t hotSize() const noexcept { return hotSize_; }
    const std::vector<CrossJump>& hotToCold() const noexcept { return hotToCold_; }
    const std::vector<CrossJump>& coldToHot() const noexcept { return coldToHot_; }

private:
    // --- operand sources
    enum class SrcKind : uint8_t { Reg, Mem, Imm };
    struct Src {
        SrcKind kind;
        uint8_t reg;
        int32_t disp;  // Mem: [CTX + disp] (a spill slot or, for LocKind::StateRemat, the register's State field)
        uint64_t imm;
    };
    Src Get(ir::ValueId v) const;
    ir::Type TypeOf(ir::ValueId v) const { return f_.insts[v].type; }
    const ir::Location& Loc(ir::ValueId v) const { return a_.loc[v]; }
    static Address CtxAddr(int32_t disp, int bits);
    static Address SlotAddr(uint32_t slot, int bits) { return CtxAddr(kSpillDisp + static_cast<int32_t>(slot), bits); }
    static int32_t MemDisp(const ir::Location& l);  // Spill or StateRemat location: its CTX displacement

    // --- integer operands / results
    void LoadI(const Reg64& dst, ir::ValueId v);             // dst = v (32-bit zero-extended or 64-bit by type)
    Reg64 InReg(ir::ValueId v);                              // v's own register, or a dynamic TakeI() loaded with it
    Reg64 Res(ir::ValueId v);                                // v's result register, or a dynamic TakeI()
    void Done(ir::ValueId v, const Reg64& r);                // result computed in r: store it if spilled
    enum class Alu : uint8_t { Add, Sub, And, Or, Xor, Cmp, Imul, Test };
    void AluOp(Alu op, const Reg64& dst, int bits, ir::ValueId src);
    void CmpZero(ir::ValueId v, int bits);                   // flags of v against 0 (ZF)

    // --- dynamic temporaries (per instruction, chosen from unused allocatable regs, spilling to kSlotTemp* if full)
    void BeginInstTemps(ir::ValueId v, ir::BlockId b);
    void RestoreInstTemps();
    Reg64 TakeI();
    void ResetTemps() { vFree_ = 0x8007; vTaken_ = 0; vProtect_ = 0; vSavedCount_ = 0; }
    Xmm TakeV();

    // --- cold-path stack save/restore around shared helper stubs
    struct ColdSave {
        uint64_t intSaved = 0;
        uint64_t vecSaved = 0;
        uint32_t frame = 0;
    };
    ColdSave BeginColdSave(ir::ValueId at, uint64_t clobberInt, uint64_t clobberVec, uint64_t excludeInt = 0,
                           uint64_t excludeVec = 0);
    void EndColdSave(const ColdSave& cs);
    void LoadV(const Xmm& dst, ir::ValueId v);               // dst = v (movsd for F64, movups for V128)
    Xmm VReg(ir::ValueId v);                                 // v's register, or a temp loaded with it
    Xmm VCopy(ir::ValueId v);                                // a temp holding v that the op may clobber
    using VOperand = Rm;
    VOperand VRm(ir::ValueId v);
    Xmm VRes(ir::ValueId v);                                 // result register (dest or a temp)
    void VDone(ir::ValueId v, const Xmm& x);
    void MaterializeF64(const Xmm& dst, uint64_t bits);

    // --- moves
    void EmitMove(const ir::Move& m, int scratchInt, int tmpInt, int scratchVec, int tmpVec);
    void EmitEdge(ir::BlockId from, uint32_t succ);

    // --- C calls
    struct CallFrame {
        uint32_t bytes = 0;
        uint32_t saveBase = 0;
        uint64_t intSaved = 0;
        uint64_t vecSaved = 0;
    };
    enum class ArgKind : uint8_t { Value, State, ThunkArea, Imm };
    struct Arg {
        ArgKind kind;
        ir::ValueId v = ir::kNoValue;
        uint64_t imm = 0;  // Imm value / ThunkArea byte offset
    };
    CallFrame BeginCall(ir::ValueId at, bool save, uint32_t stackArgs);
    void SetIntArgs(const Arg* args, uint32_t n, const CallFrame& fr);
    void EndCall(const CallFrame& fr);
    void CallThunkF64(ir::ValueId v, const Xmm& out);       // F64 thunk of v's op, result into out
    void CallThunkPair(ir::ValueId v, const Xmm& out);      // Pair thunk of v's op

    // --- instructions
    void EmitInst(ir::ValueId v, ir::BlockId b, ir::BlockId next);
    bool EmitInt(ir::ValueId v);
    void EmitCr(ir::ValueId v);
    void Nibble(const Reg32& dst, const Reg64& src, const Reg64& t);
    void EmitLoad(ir::ValueId v);
    void EmitLoadFrom(ir::Op op, const Reg64& r, const RegExp& at);
    void EmitLoadGuard(ir::ValueId v);
    void EmitGLoad(ir::ValueId v);
    void EmitStore(ir::ValueId v, uint32_t prepSize = 0, int prepReg = -1);  // prepSize: host-order value in prepReg
    void CallStoreStubCold(ir::ValueId v, uint32_t size, bool swap, int prepReg, int32_t gstoreRel, bool isGStore);
    void EmitPsqLoadFloat(ir::ValueId v);
    void EmitPsqStoreFloat(ir::ValueId v);
    // Native quantized memory (x64_emit_psq.cpp): PsqLoadK / PsqStoreK straight-line, PsqLoad / PsqStore with an
    // inline float case and the kStubPsq* helpers; the StoreReg-of-GQR check (jit_abi.h "GQR table").
    void EmitPsqLoadNative(ir::ValueId v);
    void EmitPsqStoreNative(ir::ValueId v);
    void EmitPsqUnpack(ir::ValueId v);
    void EmitPsqPack(ir::ValueId v);
    void EmitGqrStore(ir::ValueId v, uint32_t n);  // StoreReg of GQRn: the store, then the table check
    void EmitDcbz(ir::ValueId v);
    void WriteStoreValue(const RegExp& at, const Src& sv, uint32_t size, bool swap, const Reg64& tmp);
    void EmitPshufbConst(const Xmm& dst, const Xmm& src, uint32_t constOff);  // requires cfg_.features.ssse3
    void EmitPsqLoadFloatW0(const Xmm& dst, const Address& m64);              // requires cfg_.features.ssse3
    void EmitSwap32x4Copy(const Xmm& tmp, const Address& dst, const Address& src,
                          const Xmm* mask = nullptr);                         // requires cfg_.features.ssse3
    void WriteFusedStoreValue(const RegExp& at, ir::ValueId fv, const Xmm& t);
    void LoadFusedStoreValToRax(ir::ValueId fv);
    void ScanBlockFusions(ir::BlockId b);
    bool TryEmitFusedLoadFp(ir::ValueId loadV, ir::ValueId fpV, ir::BlockId b);
    void MarkDirtyRange(const RegExp& firstBlock, const RegExp& lastBlock, uint32_t span);
    void EmitStoreGuard(ir::ValueId v);
    void EmitGStore(ir::ValueId v);
    void EmitGStoreRun(ir::BlockId b, ir::ValueId tok, const ir::ValueId* run, uint32_t len);
    void Canon(const Reg32& dst, ir::ValueId addr, uint32_t mask);
    bool FusedAddr(ir::ValueId a) const;               // a fused address Add (ir.h kFlagFusedAddr) without code
    Src AddrSrc(ir::ValueId a) const;                  // Imm for a constant address, else "computed at the use"
    void LoadAddr(const Reg64& dst, ir::ValueId a);    // dst = address a (unmasked)
    bool EmitFp(ir::ValueId v);
    bool EmitFpNative(ir::ValueId v);
    void EmitFma(ir::ValueId v, bool single, bool packed);
    void EmitFmaTie(ir::ValueId v, bool packed, bool sub, const Xmm& w, bool wTemp, Label& resume);
    // ir::SingleLanes of v covers every lane in `lanes` (bit 0 ps0, bit 1 ps1): Force25Bit of it is the identity.
    // Computed on first use.
    bool SingleLane(ir::ValueId v, uint8_t lanes);
    void LoadLanes(const Xmm& dst, ir::ValueId v, int lane);  // v (lane < 0) or its lane 0 / 1 in both lanes
    void EmitCmpF(ir::ValueId v);
    void EmitSingleToDouble(ir::ValueId v);
    void EmitDoubleToSingle(ir::ValueId v);
    void EmitFRsqrte(ir::ValueId v);
    void EmitFRes(ir::ValueId v);
    void EmitSelect(ir::ValueId v);
    void EmitHelper(ir::ValueId v);
    void EmitInterp(ir::ValueId v);
    void EmitBranch(ir::ValueId v, ir::BlockId b, ir::BlockId next);
    void EmitCallTerm(ir::ValueId v, ir::BlockId next);
    void LoadTargetEax(ir::ValueId v);  // eax = a dispatch target, word aligned (jit_abi.h NPC)
    void JumpTo(ir::BlockId target, ir::BlockId next);
    void HostExit(uint32_t reason, uint32_t pc);

    void HotStub(std::function<void()> fn) {
        hotStubs_.push_back(std::move(fn));
        hotStubOp_.push_back(curOp_);
    }
    void Cold(std::function<void()> fn) {
        cold_.push_back(std::move(fn));
        coldOp_.push_back(curOp_);
    }
    void JccCold(int cc, const Label& l);
    void JmpCold(const Label& l);
    void JccHot(int cc, const Label& l);
    void JmpHot(const Label& l);
    Label& NewLabel() { return pool_.emplace_back(); }
    uint32_t ConstData(uint32_t off) const { return env_.stubs.constData + off; }
    uint32_t Helper(HelperStub h) const { return env_.stubs.helpers[h]; }
    Address ConstAddr();  // xmmword [rip + 0]: follow the instruction with FixData(ConstData(...))
    void ConstOp(uint32_t off, const std::function<void(const Address&)>& emit);

    const Config& cfg_;
    const ir::Function& f_;
    const ir::Allocation& a_;
    const ir::TargetRegs& t_;
    const RegionEnv& env_;
    std::deque<Label> labels_;
    std::deque<Label> pool_;
    std::vector<std::function<void()>> hotStubs_;
    std::vector<ir::Op> hotStubOp_;
    std::vector<std::function<void()>> cold_;
    std::vector<ir::Op> coldOp_;  // byteStats: the op whose code queued each cold path
    std::vector<CrossJump> hotToCold_;
    std::vector<CrossJump> coldToHot_;
    uint32_t hotSize_ = 0;
    ir::Op curOp_ = ir::Op::Count;
    uint32_t iFree_ = 0;
    uint32_t iTaken_ = 0;
    uint32_t iProtect_ = 0;
    uint32_t iSavedCount_ = 0;
    uint8_t iSaved_[4] = {};
    uint32_t vFree_ = 0;
    uint32_t vTaken_ = 0;
    uint32_t vProtect_ = 0;
    uint32_t vSavedCount_ = 0;
    uint8_t vSaved_[4] = {};
    std::vector<uint8_t> single_;  // ir::SingleLanes(f_), empty until SingleLane's first call
    std::vector<uint32_t> useCount_;
    std::vector<ir::ValueId> fusedStoreVal_;  // per store ValueId: fused PsqPackF64/F64ToBits/DoubleToSingle ValueId
    std::vector<uint8_t> skipDef_;            // 1 when a def was fused into its single store use
    uint16_t deferredVecRef_[16] = {};        // XMM regs kept alive between a skipped def and its fused store
    uint32_t edgeBytes_ = 0;  // byteStats: edge-move bytes emitted inside the current instruction
    bool stackCheckedAtEntry_ = false;
    bool failed_ = false;
    std::string error_;
};

// Emits the kStubPsq* helper stubs (x64_emit_psq.cpp) at the current position of `s` (the stub area); store slow paths
// tail-jump to the store helpers already in helpers[kStubStore*].
void EmitPsqStubs(Asm& s, const CpuFeatures& cpu, uint32_t helpers[kStubCount]);

}  // namespace poyo::backend::x64
