// Poyo x86-64 backend: the Backend implementation (register file, runtime stubs, region compilation driver).
//
// Registers (ids = x86 numbers, see x64_backend.h):
//   pinned      rbx = CTX (State + 0x80), r15 = MEM (layout base), rsp
//   temporaries rax (NPC at transfers), rcx (shift counts), rdx (mul / div), r11 (edge-move scratch);
//               xmm0, xmm1, xmm2 (also the F64 thunk arguments), xmm15 (edge-move scratch)
//   allocated   int: rbp r12 r13 r14 (callee-saved) then rsi rdi r8 r9 r10 (SysV; Win64 keeps rsi / rdi with the
//               callee-saved group); vec: xmm3-xmm14 (Win64 prefers xmm6-xmm14, which survive calls)
// Regions never save callee-saved registers: the trampoline saved the host's, and nothing lives in a register
// across a transfer between regions.
#include "backend/x64/x64_internal.h"

#include "backend/common/thunks.h"
#include "isa/cr.h"
#include "isa/fp.h"
#include "mem/exec_memory.h"

#include <cstring>

namespace poyo::backend {

namespace {

using namespace x64::regs;
using namespace x64;

uint64_t Bits(std::initializer_list<int> ids) {
    uint64_t m = 0;
    for (int i : ids) m |= uint64_t{1} << i;
    return m;
}

bool ApplyFixups(uint8_t* hotW, const uint8_t* hotRx, uint8_t* coldW, const uint8_t* coldRx, uint32_t hotSize,
                 const std::vector<Fixup>& fixups, const ExecMemory& exec, std::string* error) {
    for (const Fixup& f : fixups) {
        const uint8_t* base = f.data ? exec.dataBase() : exec.codeBase();
        uint8_t* w = f.cold ? coldW : hotW;
        const uint8_t* rx = f.cold ? coldRx : hotRx;
        const uint32_t field = f.cold ? f.field - hotSize : f.field;
        const uint32_t next = f.cold ? f.next - hotSize : f.next;
        const int64_t disp = static_cast<int64_t>(reinterpret_cast<intptr_t>(base + f.target) -
                                                  reinterpret_cast<intptr_t>(rx + next));
        if (disp != static_cast<int32_t>(disp)) {
            if (error) *error = "x64: a code / data reference is out of rel32 reach";
            return false;
        }
        const int32_t d = static_cast<int32_t>(disp);
        std::memcpy(w + field, &d, 4);
    }
    return true;
}

class X64Backend final : public Backend {
public:
    explicit X64Backend(const X64Options& o) noexcept {
        const CpuFeatures host = DetectCpuFeatures();
        CpuFeatures c = o.features;
        for (int i = 0; i < static_cast<int>(CpuFeature::Count); ++i) {
            const auto f = static_cast<CpuFeature>(i);
            SetFeature(c, f, HasFeature(c, f) && HasFeature(host, f));
        }
        cfg_.features = c;
        cfg_.interpThunk = o.interpThunk;
        cfg_.byteStats = o.byteStats;

        const uint64_t temps = Bits({kRax, kRcx, kRdx, kR11});
        if (kWin64) {
            target_.intRegs = {kRbp, kRsi, kRdi, kR12, kR13, kR14, kR8, kR9, kR10, kR11, kRdx, kRcx, kRax};
            target_.intCallerSaved = temps | Bits({kR8, kR9, kR10});
            target_.vecRegs = {6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 3, 4, 5, 2, 1, 0};
            target_.vecCallerSaved = Bits({0, 1, 2, 3, 4, 5});
        } else {
            target_.intRegs = {kRbp, kR12, kR13, kR14, kRsi, kRdi, kR8, kR9, kR10, kR11, kRdx, kRcx, kRax};
            target_.intCallerSaved = temps | Bits({kRsi, kRdi, kR8, kR9, kR10});
            target_.vecRegs = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 2, 1, 0};
            target_.vecCallerSaved = 0xFFFF;
        }
        target_.spillBytes = abi::kSpillBytes;
        // All 13 GPRs and 16 XMMs are allocatable; only fixed-register x86 instructions keep minimal clobber masks.
        target_.clobberInt[static_cast<size_t>(ir::Op::DivS)] = Bits({kRax, kRcx, kRdx});
        target_.clobberInt[static_cast<size_t>(ir::Op::DivU)] = Bits({kRax, kRcx, kRdx});
        target_.clobberInt[static_cast<size_t>(ir::Op::Rotl)] = Bits({kRcx});
        target_.clobberInt[static_cast<size_t>(ir::Op::CarrySar)] = Bits({kRcx});
        if (!cfg_.features.bmi2) {
            target_.clobberInt[static_cast<size_t>(ir::Op::Shl)] = Bits({kRcx});
            target_.clobberInt[static_cast<size_t>(ir::Op::Shr)] = Bits({kRcx});
            target_.clobberInt[static_cast<size_t>(ir::Op::Sar)] = Bits({kRcx});
        }
        // Integer ops emitted as "result = a; result op= rest" or one instruction reading a: the result may reuse a
        // dying `a`'s register (regalloc.h tiedOps), which drops the mov.
        for (ir::Op op : {ir::Op::Add, ir::Op::Sub, ir::Op::And, ir::Op::Or, ir::Op::Xor, ir::Op::Mul, ir::Op::Nand,
                          ir::Op::Nor, ir::Op::Eqv, ir::Op::Shl, ir::Op::Shr, ir::Op::Sar, ir::Op::ShlI, ir::Op::ShrI,
                          ir::Op::SarI, ir::Op::RotlI, ir::Op::Rotl, ir::Op::Ubfx, ir::Op::Bfi, ir::Op::Neg,
                          ir::Op::Not, ir::Op::Extsb, ir::Op::Extsh, ir::Op::Cntlz, ir::Op::MulHS, ir::Op::MulHU})
            target_.tiedOps[static_cast<size_t>(op)] = true;
        // FP ops emitted as LoadV(result, a) then SSE ops on the result (x64_emit_fp.cpp), every other operand read
        // from its own location or copied to a temporary first. Not the fused ops: their cold path hands the
        // operands to the thunk after the result register was written.
        for (ir::Op op : {ir::Op::FAdd, ir::Op::FSub, ir::Op::FMul, ir::Op::FDiv, ir::Op::FAddS, ir::Op::FSubS,
                          ir::Op::FMulS, ir::Op::FDivS, ir::Op::PsAdd, ir::Op::PsSub, ir::Op::PsMul, ir::Op::PsDiv,
                          ir::Op::PsMuls0, ir::Op::PsMuls1, ir::Op::FNeg, ir::Op::FAbs, ir::Op::FNabs, ir::Op::PsNeg,
                          ir::Op::PsAbs, ir::Op::PsNabs, ir::Op::FRsp, ir::Op::Ps0, ir::Op::Ps1, ir::Op::InsertPs0,
                          ir::Op::Dup, ir::Op::MakePair, ir::Op::PsMerge00, ir::Op::PsMerge01, ir::Op::PsMerge10,
                          ir::Op::PsMerge11})
            target_.tiedOps[static_cast<size_t>(op)] = true;
    }

    const ir::TargetRegs& Target() const noexcept override { return target_; }

    bool EmitStubs(ExecMemory& exec, const RuntimeSymbols& symbols, StubOffsets& out,
                   std::string* error) noexcept override;
    bool Compile(const ir::Function& f, const ir::Allocation& alloc, const RegionEnv& env, CompiledCode& out,
                 std::string* error) noexcept override;
    uint32_t EmitLeafHookStub(ExecMemory& exec, const StubOffsets& stubs, const void* fn, void* user,
                              uint32_t pipeEmptyDelta, uint32_t* leafCursor = nullptr, uint32_t leafLimit = 0,
                              uint32_t* outSize = nullptr) noexcept override;
    const char* HelperStubName(size_t index) const noexcept override {
        static constexpr const char* kNames[kStubCount] = {
            "poyo_stub_store1",      "poyo_stub_store2",    "poyo_stub_store4",   "poyo_stub_store8",
            "poyo_stub_single_nan",  "poyo_stub_d2s",       "poyo_stub_reset",    "poyo_stub_dispatch",
            "poyo_stub_interp_exit", "poyo_stub_gqr_write", "poyo_stub_psq_ld0",  "poyo_stub_psq_ld1",
            "poyo_stub_psq_st0",     "poyo_stub_psq_st1",   "poyo_stub_fetch_exit",
        };
        return index < kStubCount ? kNames[index] : nullptr;
    }

private:
    Config cfg_;
    ir::TargetRegs target_;
};

bool X64Backend::EmitStubs(ExecMemory& exec, const RuntimeSymbols& symbols, StubOffsets& out,
                           std::string* error) noexcept {
    if (!symbols.lookup || !symbols.hook) {
        if (error) *error = "x64: RuntimeSymbols lookup and hook are required";
        return false;
    }
    if (exec.codeUsed() != 0) {
        if (error) *error = "x64: EmitStubs needs an empty code arena (the compile stub must be at offset 0)";
        return false;
    }
    // Constants first (data arena, never written after this, except the GQR table the runtime keeps up to date).
    const uint32_t constData = exec.AllocData(kConstBytes, 64);
    if (constData == ExecMemory::kNoSpace) {
        if (error) *error = "x64: data arena full";
        return false;
    }
    {
        uint8_t* d = exec.Data(constData);
        std::memset(d, 0, kConstBytes);
        auto put2 = [&](uint32_t off, uint64_t v) {
            std::memcpy(d + off, &v, 8);
            std::memcpy(d + off + 8, &v, 8);
        };
        std::memcpy(d + kConstCrvTable, isa::kCrvTable, sizeof isa::kCrvTable);
        put2(kConstSignMask, 0x8000000000000000ull);
        put2(kConstAbsMask, 0x7FFFFFFFFFFFFFFFull);
        put2(kConstBit27, 0x0000000008000000ull);
        put2(kConstMaskF0, 0xFFFFFFFFF0000000ull);
        put2(kConstTieMask, 0x7FF000001FFFFFFFull);
        put2(kConstTieValue, 0x7FF0000010000000ull);
        put2(kConstOne, 0x3FF0000000000000ull);
        std::memcpy(d + kConstFrsqrteTable, isa::kFrsqrteTable, sizeof isa::kFrsqrteTable);
        std::memcpy(d + kConstFresTable, isa::kFresTable, sizeof isa::kFresTable);
        const uint64_t low64Ones[2] = {0xFFFFFFFFFFFFFFFFull, 0ull};
        std::memcpy(d + kConstLow64Ones, low64Ones, 16);
        static constexpr uint8_t kSwap32x4[16] = {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12};
        static constexpr uint8_t kSwap64x2[16] = {7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8};
        std::memcpy(d + kConstSwap32x4, kSwap32x4, 16);
        std::memcpy(d + kConstSwap64x2, kSwap64x2, 16);
    }

    CodeWriter gen(16384);
    gen.setDefaultJmpNEAR(true);
    Asm s(gen);
    CodeWriter& g = gen;
    const Reg64 arg0 = kWin64 ? rcx : rdi;
    const Reg32 arg1d = kWin64 ? edx : esi;
    Label exitL, stopL, mismatchL, fetchExitL;
    s.fetchExitLabel = &fetchExitL;  // the stubs' own dispatches (kStubFetchExit is placed below)

    // --- compile stub (offset 0): NPC = eax = pc. The topmost guest frame's sp first (jit_abi.h "Reclamation").
    g.mov(qword[rbx + SlotDisp(abi::kSlotFrameSp)], rsp);
    g.mov(ebp, eax);
    if (kShadowBytes) g.sub(rsp, kShadowBytes);
    const uint32_t compileCallBegin = s.Pos();
    g.lea(arg0, ptr[rbx - abi::kCtxBiasX64]);
    g.mov(arg1d, eax);
    s.CallAbs(reinterpret_cast<const void*>(symbols.lookup));
    if (kShadowBytes) g.add(rsp, kShadowBytes);
    const uint32_t compileCallEnd = s.Pos();
    g.cmp(eax, 0x7FFFFFFF);  // patched: the exit stub's offset
    const uint32_t exitCmpField = s.Pos() - 4;
    g.je(stopL);
    g.mov(ecx, eax);
    g.mov(eax, ebp);
    s.LeaCode(rdx, 0);
    g.add(rdx, rcx);
    g.jmp(rdx);
    g.L(stopL);
    g.mov(eax, abi::kStatusStop);
    g.jmp(exitL);

    // --- exit stub
    const uint32_t exitOff = s.Pos();
    g.L(exitL);
    g.mov(rsp, qword[rbx + SlotDisp(abi::kSlotExitSp)]);
    if (kWin64) {
        for (int i = 0; i < 10; ++i) g.movaps(Xmm(6 + i), xword[rsp + 16 * i]);
        g.add(rsp, 168);
        g.pop(r15);
        g.pop(r14);
        g.pop(r13);
        g.pop(r12);
        g.pop(rsi);
        g.pop(rdi);
        g.pop(rbp);
        g.pop(rbx);
    } else {
        g.add(rsp, 8);
        g.pop(r15);
        g.pop(r14);
        g.pop(r13);
        g.pop(r12);
        g.pop(rbp);
        g.pop(rbx);
    }
    g.ret();

    // --- sentinel stub
    const uint32_t sentinelOff = s.Pos();
    g.mov(eax, abi::kStatusReturned);
    g.jmp(exitL);

    // --- hook stub: NPC = eax = the hooked pc. 0 = a guest return; else continue at that offset with NPC = State::pc.
    const uint32_t hookOff = s.Pos();
    Label hookGoL;
    g.mov(qword[rbx + SlotDisp(abi::kSlotFrameSp)], rsp);
    if (kShadowBytes) g.sub(rsp, kShadowBytes);
    const uint32_t hookCallBegin = s.Pos();
    g.lea(arg0, ptr[rbx - abi::kCtxBiasX64]);
    g.mov(arg1d, eax);
    s.CallAbs(reinterpret_cast<const void*>(symbols.hook));
    if (kShadowBytes) g.add(rsp, kShadowBytes);
    const uint32_t hookCallEnd = s.Pos();
    g.test(eax, eax);
    g.jnz(hookGoL);
    g.mov(eax, dword[rbx + Disp(offsetof(State, lr))]);
    g.and_(eax, ~3u);  // the hook may leave any LR; NPC is word aligned (jit_abi.h), as blr's target is
    g.cmp(eax, dword[rsp + 8]);
    g.jne(mismatchL);
    g.ret(8);
    const uint32_t mismatchOff = s.Pos();
    g.L(mismatchL);
    s.DispatchEax();
    // Permanent fallback tail (< stubs.end) for direct leaf-hook trampolines whose callback returned non-Return.
    // Entered via jnz from EmitLeafHookStub with eax = hookResult (uint8_t zero-extended) and ebp = guest pc.
    // Keeping the call to PoyoRtHookFallback below stubs.end guarantees its host return address survives arena reclaim.
    uint32_t leafFallbackOff = 0;
    uint32_t leafFallbackCallBegin = 0, leafFallbackCallEnd = 0;
    if (symbols.hookFallback) {
        leafFallbackOff = s.Pos();
        const Reg32 arg2d = kWin64 ? r8d : edx;
        g.mov(qword[rbx + SlotDisp(abi::kSlotFrameSp)], rsp);
        if (kShadowBytes) g.sub(rsp, kShadowBytes);
        leafFallbackCallBegin = s.Pos();
        g.mov(arg2d, eax);
        g.mov(arg1d, ebp);
        g.lea(arg0, ptr[rbx - abi::kCtxBiasX64]);
        s.CallAbs(reinterpret_cast<const void*>(symbols.hookFallback));
        if (kShadowBytes) g.add(rsp, kShadowBytes);
        leafFallbackCallEnd = s.Pos();
        // Fall through directly into hookGoL with eax = target offset (or exitOff -> stopL).
    }
    const uint32_t hookGoOff = s.Pos();
    g.L(hookGoL);
    g.cmp(eax, exitOff);
    g.je(stopL);
    g.mov(ecx, eax);
    g.mov(eax, dword[rbx + Disp(offsetof(State, pc))]);
    s.LeaCode(rdx, 0);
    g.add(rdx, rcx);
    g.jmp(rdx);

    // --- stale-return stub: entered by a `ret` with eax = the return pc; dispatch on it as an exit.
    const uint32_t staleOff = s.Pos();
    s.DispatchEax();

    // --- trampoline: uint32_t enter(State*, uint8_t* mem, uint32_t entryOffset)
    const uint32_t trampOff = s.Pos();
    g.push(rbx);
    g.push(rbp);
    if (kWin64) {
        g.push(rdi);
        g.push(rsi);
    }
    g.push(r12);
    g.push(r13);
    g.push(r14);
    g.push(r15);
    if (kWin64) {
        g.sub(rsp, 168);
        for (int i = 0; i < 10; ++i) g.movaps(xword[rsp + 16 * i], Xmm(6 + i));
        g.mov(r11d, r8d);
        g.lea(rbx, ptr[rcx + abi::kCtxBiasX64]);
        g.mov(r15, rdx);
    } else {
        g.sub(rsp, 8);
        g.mov(r11d, edx);
        g.lea(rbx, ptr[rdi + abi::kCtxBiasX64]);
        g.mov(r15, rsi);
    }
    g.mov(qword[rbx + SlotDisp(abi::kSlotExitSp)], rsp);
    g.lea(rax, ptr[rsp - 16]);
    g.mov(qword[rbx + SlotDisp(abi::kSlotResetSp)], rax);
    s.LeaCode(rcx, 0);
    g.add(rcx, r11);
    g.mov(eax, dword[rbx + Disp(offsetof(State, pc))]);  // NPC = State::pc (entering a stub works too)
    g.push(abi::kSentinelPc);
    const uint32_t trampCallBegin = s.Pos();
    g.call(rcx);
    g.mov(eax, abi::kStatusReturned);
    g.jmp(exitL);
    const uint32_t trampEnd = s.Pos();

    // --- helper stubs (x64_internal.h HelperStub)
    uint32_t helpers[kStubCount] = {};
    uint32_t storeCallBegin = 0, storeCallEnd = 0;
    uint32_t gqrCallBegin = 0, gqrCallEnd = 0;
    uint32_t helperFrameBytes = 0;
    {
        // Stores: fast paths before saving caller-saved registers:
        //   1. Computed-address gather-pipe store (symbols.gatherPipe != 0): append big-endian bytes to the
        //      activation's pipe buffer inline, falling through to PoyoThunkStore only when the buffer is full.
        //   2. Misaligned plain-RAM store (size > 1, policy == 0, inside one 4 KiB page): store big-endian directly
        //      and set the 2-byte dirty mark (covering a 64-byte block crossing).
        //   3. Unchanged RAM store on a kPolicyCode-only page (symbols.skipUnchangedCodeStores): if RAM already holds
        //      the exact bytes being stored (e.g. Gecko codehandlers rewriting identical patches every frame), return
        //      immediately without saving registers or acquiring the runtime lock.
        Label body;
        const uint32_t pipeCanon = symbols.gatherPipe ? (symbols.gatherPipe & layout::kWindowMask) : 0;
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t size = 1u << i;
            helpers[kStubStore1 + i] = s.Pos();
            Label slowThis;
            if (symbols.gatherPipe != 0 || size > 1 || symbols.skipUnchangedCodeStores) {
                g.mov(ecx, r11d);
                g.and_(ecx, layout::kWindowMask);
            }
            if (symbols.gatherPipe != 0) {
                Label notPipe;
                g.cmp(ecx, pipeCanon);
                g.jne(notPipe);
                g.mov(rdx, qword[rbx + SlotDisp(abi::kSlotPipeCursor)]);
                g.cmp(rdx, qword[rbx + SlotDisp(abi::kSlotPipeLimit)]);
                g.ja(slowThis);
                if (size == 1) {
                    g.mov(byte[rdx], al);
                } else if (size == 2) {
                    g.mov(ecx, eax);
                    g.rol(cx, 8);
                    g.mov(word[rdx], cx);
                } else if (size == 4) {
                    g.mov(ecx, eax);
                    g.bswap(ecx);
                    g.mov(dword[rdx], ecx);
                } else {
                    g.mov(rcx, rax);
                    g.bswap(rcx);
                    g.mov(qword[rdx], rcx);
                }
                g.add(rdx, size);
                g.mov(qword[rbx + SlotDisp(abi::kSlotPipeCursor)], rdx);
                g.ret();
                g.L(notPipe);
            }
            if (size > 1 || symbols.skipUnchangedCodeStores) {
                g.mov(edx, ecx);
                g.shr(edx, layout::kPolicyShift);
                g.movzx(edx, byte[r15 + rdx + layout::kPolicyOffset]);
                if (size > 1) {
                    Label notPlain;
                    g.test(edx, edx);
                    g.jnz(notPlain);
                    g.mov(edx, ecx);
                    g.and_(edx, 0xFFFu);
                    g.cmp(edx, 0x1000u - size);
                    g.ja(slowThis);
                    if (size == 2) {
                        g.mov(edx, eax);
                        g.rol(dx, 8);
                        g.mov(word[r15 + rcx], dx);
                    } else if (size == 4) {
                        g.mov(edx, eax);
                        g.bswap(edx);
                        g.mov(dword[r15 + rcx], edx);
                    } else {
                        g.mov(rdx, rax);
                        g.bswap(rdx);
                        g.mov(qword[r15 + rcx], rdx);
                    }
                    g.lea(edx, ptr[rcx + static_cast<int>(size - 1)]);
                    g.shr(ecx, layout::kDirtyShift);
                    g.shr(edx, layout::kDirtyShift);
                    g.mov(byte[r15 + rcx + layout::kDirtyOffset], 1);
                    g.mov(byte[r15 + rdx + layout::kDirtyOffset], 1);
                    g.ret();
                    g.L(notPlain);
                }
                if (symbols.skipUnchangedCodeStores) {
                    g.cmp(edx, layout::kPolicyCode);
                    g.jne(slowThis);
                    if (size > 1) {
                        g.mov(edx, ecx);
                        g.and_(edx, 0xFFFu);
                        g.cmp(edx, 0x1000u - size);
                        g.ja(slowThis);
                    }
                    if (size == 1) {
                        g.cmp(byte[r15 + rcx], al);
                    } else if (size == 2) {
                        g.mov(edx, eax);
                        g.rol(dx, 8);
                        g.cmp(word[r15 + rcx], dx);
                    } else if (size == 4) {
                        g.mov(edx, eax);
                        g.bswap(edx);
                        g.cmp(dword[r15 + rcx], edx);
                    } else {
                        g.mov(rdx, rax);
                        g.bswap(rdx);
                        g.cmp(qword[r15 + rcx], rdx);
                    }
                    g.jne(slowThis);
                    g.ret();
                }
            }
            g.L(slowThis);
            g.mov(ecx, size);
            if (i != 3) g.jmp(body);
        }
        g.L(body);
        std::vector<int> ints, vecs;
        for (uint8_t r : target_.intRegs)
            if (((target_.intCallerSaved & ~uint64_t{kClassicIntTemps}) >> r) & 1) ints.push_back(r);
        for (uint8_t r : target_.vecRegs)
            if ((target_.vecCallerSaved >> r) & 1) vecs.push_back(r);
        // Entered with rsp = 8 mod 16 (the call); pushes make it 0 mod 16 again with the padding below.
        for (int r : ints) g.push(Reg64(r));
        const uint32_t pushed = 8 + 8 * static_cast<uint32_t>(ints.size());
        const uint32_t pad = (pushed % 16) ? 8 : 0;
        const uint32_t frame = kShadowBytes + 16 * static_cast<uint32_t>(vecs.size()) + pad;
        helperFrameBytes = frame + 8u * static_cast<uint32_t>(ints.size());
        if (frame) g.sub(rsp, frame);
        storeCallBegin = s.Pos();
        for (size_t i = 0; i < vecs.size(); ++i) g.movups(xword[rsp + kShadowBytes + 16 * i], Xmm(vecs[i]));
        if (kWin64) {
            g.mov(r9d, ecx);
            g.lea(rcx, ptr[rbx - abi::kCtxBiasX64]);
            g.mov(edx, r11d);
            g.mov(r8, rax);
        } else {
            g.lea(rdi, ptr[rbx - abi::kCtxBiasX64]);
            g.mov(esi, r11d);
            g.mov(rdx, rax);
        }
        s.CallAbs(reinterpret_cast<const void*>(&PoyoThunkStore));
        for (size_t i = 0; i < vecs.size(); ++i) g.movups(Xmm(vecs[i]), xword[rsp + kShadowBytes + 16 * i]);
        storeCallEnd = s.Pos();
        if (frame) g.add(rsp, frame);
        for (size_t i = ints.size(); i-- > 0;) g.pop(Reg64(ints[i]));
        g.ret();

        // ConvertToDouble of a NaN / infinity: sign and bit 30 to bits 63-62, bits 61-59 set, bits 29-0 to 58-29.
        helpers[kStubSingleNaN] = s.Pos();
        g.mov(edx, eax);
        g.and_(edx, 0x3FFFFFFF);
        g.shl(rdx, 29);
        g.mov(ecx, eax);
        g.and_(ecx, 0xC0000000u);
        g.shl(rcx, 32);
        g.or_(rdx, rcx);
        g.mov(rcx, 0x3800000000000000ull);
        g.or_(rdx, rcx);
        g.ret();

        // ConvertToSingle for exponents <= 896: +-0 and the "undefined" range (< 874) use the plain formula,
        // otherwise the denormalizing shift.
        helpers[kStubDoubleToSingle] = s.Pos();
        Label plain;
        g.mov(rdx, rax);
        g.add(rdx, rdx);
        g.jz(plain);
        g.cmp(ecx, 874);
        g.jb(plain);
        g.mov(rdx, 0x000FFFFFFFFFFFFFull);
        g.and_(rdx, rax);
        g.shr(rdx, 21);
        g.or_(edx, 0x80000000u);
        g.neg(ecx);
        g.add(ecx, 905);
        g.shr(edx, cl);
        g.shr(rax, 32);
        g.and_(eax, 0x80000000u);
        g.or_(eax, edx);
        g.ret();
        g.L(plain);
        g.mov(rdx, rax);
        g.shr(rdx, 32);
        g.and_(edx, 0xC0000000u);
        g.shr(rax, 29);
        g.and_(eax, 0x3FFFFFFF);
        g.or_(eax, edx);
        g.ret();

        helpers[kStubReset] = s.Pos();
        g.mov(rsp, qword[rbx + SlotDisp(abi::kSlotResetSp)]);
        helpers[kStubDispatch] = s.Pos();
        s.DispatchEax();

        helpers[kStubInterpExit] = s.Pos();
        g.mov(qword[rbx + SlotDisp(abi::kSlotExitReason)], rax);
        g.mov(eax, abi::kStatusHostExit);
        g.jmp(exitL);

        // The fetch exit (jit_abi.h): a dispatch to an unfetchable pc leaves as HostExit Invalid with State::pc = it.
        helpers[kStubFetchExit] = s.Pos();
        g.L(fetchExitL);
        g.mov(dword[rbx + Disp(offsetof(State, pc))], eax);
        g.mov(qword[rbx + SlotDisp(abi::kSlotExitReason)], static_cast<uint32_t>(ir::ExitReason::Invalid));
        g.mov(eax, abi::kStatusHostExit);
        g.jmp(exitL);

        // GQR write (ecx = n): PoyoRtGqrWrite(state, n) with the allocatable caller-saved registers saved, as the
        // store body above.
        helpers[kStubGqrWrite] = s.Pos();
        if (symbols.gqrWrite) {
            for (int r : ints) g.push(Reg64(r));
            if (frame) g.sub(rsp, frame);
            gqrCallBegin = s.Pos();
            for (size_t i = 0; i < vecs.size(); ++i) g.movups(xword[rsp + kShadowBytes + 16 * i], Xmm(vecs[i]));
            if (kWin64) {
                g.mov(edx, ecx);
                g.lea(rcx, ptr[rbx - abi::kCtxBiasX64]);
            } else {
                g.mov(esi, ecx);
                g.lea(rdi, ptr[rbx - abi::kCtxBiasX64]);
            }
            s.CallAbs(reinterpret_cast<const void*>(symbols.gqrWrite));
            for (size_t i = 0; i < vecs.size(); ++i) g.movups(Xmm(vecs[i]), xword[rsp + kShadowBytes + 16 * i]);
            gqrCallEnd = s.Pos();
            if (frame) g.add(rsp, frame);
            for (size_t i = ints.size(); i-- > 0;) g.pop(Reg64(ints[i]));
        }
        g.ret();

        EmitPsqStubs(s, cfg_.features, helpers);  // x64_emit_psq.cpp
    }

    if (!gen.ok()) {
        if (error) *error = "x64: stubs: code writer error";
        return false;
    }
    const uint32_t size = s.Pos();
    std::memcpy(gen.data() + exitCmpField, &exitOff, 4);
    const uint32_t off = exec.AllocCode(size, 16);
    if (off != 0) {
        if (error) *error = "x64: the stubs did not land at code offset 0";
        return false;
    }
    if (!ApplyFixups(gen.data(), exec.Executable(off), nullptr, nullptr, size, s.fixups, exec, error)) return false;
    exec.BeginWrite();
    std::memcpy(exec.Writable(off), gen.data(), size);
    exec.Publish(off, size);
    out.compileStub = 0;
    out.exitStub = exitOff;
    out.sentinelStub = sentinelOff;
    out.hookStub = hookOff;
    out.hookMismatch = mismatchOff;
    out.hookGo = hookGoOff;
    out.leafHookFallback = leafFallbackOff;
    out.staleReturnStub = staleOff;
    out.trampoline = trampOff;
    out.end = exec.codeUsed();
    out.compileCallBegin = compileCallBegin;
    out.compileCallEnd = compileCallEnd;
    out.hookCallBegin = hookCallBegin;
    out.hookCallEnd = hookCallEnd;
    out.leafFallbackCallBegin = leafFallbackCallBegin;
    out.leafFallbackCallEnd = leafFallbackCallEnd;
    out.storeCallBegin = storeCallBegin;
    out.storeCallEnd = storeCallEnd;
    out.gqrCallBegin = gqrCallBegin;
    out.gqrCallEnd = gqrCallEnd;
    out.helperFrameBytes = helperFrameBytes;
    out.trampCallBegin = trampCallBegin;
    out.trampEnd = trampEnd;
    out.constData = constData;
    out.dataEnd = exec.dataUsed();
    out.gqrTable = constData + kConstGqrTable;
    out.sdaTable = constData + kConstSdaTable;
    for (uint32_t i = 0; i < kStubCount; ++i) out.helpers[i] = helpers[i];
    return true;
}

bool X64Backend::Compile(const ir::Function& f, const ir::Allocation& alloc, const RegionEnv& env, CompiledCode& out,
                         std::string* error) noexcept {
    if (!env.exec || alloc.order.empty() || alloc.order[0] != 0) {
        if (error) *error = "x64: no ExecMemory or no entry block";
        return false;
    }
    if (alloc.spillBytesUsed > abi::kSpillBytes) {
        if (error) *error = "x64: allocation needs more spill bytes than State::scratch has";
        return false;
    }
    ExecMemory& exec = *env.exec;
    CodeWriter gen(4096 + f.insts.size() * 32);
    Emitter e(gen, cfg_, f, alloc, target_, env);
    if (!e.Run(error)) return false;
    if (!gen.ok()) {
        if (error) *error = "x64: code writer error (unbound label or short-branch overflow)";
        return false;
    }
    const uint32_t totalSize = e.Pos();
    const uint32_t hotSize = e.hotSize();
    const uint32_t coldSize = totalSize - hotSize;
    const uint32_t hotOff = exec.AllocCode(hotSize, 16);
    if (hotOff == ExecMemory::kNoSpace) {
        if (error) *error = "x64: code arena full";
        return false;
    }
    uint32_t coldOff = 0;
    if (coldSize > 0) {
        coldOff = exec.AllocCold(coldSize, 16);
        if (coldOff == ExecMemory::kNoSpace) {
            if (error) *error = "x64: cold code arena full";
            return false;
        }
    }
    uint8_t* hotBuf = gen.data();
    const uint8_t* hotRx = exec.Executable(hotOff);
    uint8_t* coldBuf = coldSize > 0 ? gen.data() + hotSize : nullptr;
    const uint8_t* coldRx = coldSize > 0 ? exec.Executable(coldOff) : nullptr;
    if (!ApplyFixups(hotBuf, hotRx, coldBuf, coldRx, hotSize, e.fixups, exec, error)) return false;

    // Convert cold-buffer reloc offsets from unified-buffer positions to cold-buffer offsets before adding
    // cross-jump relocs (whose offsets are already relative to their own buffer).
    for (Reloc& r : e.relocs) {
        if (r.cold) r.offset -= hotSize;
    }
    if (coldSize > 0) {
        const int64_t delta = static_cast<int64_t>(coldOff) - static_cast<int64_t>(hotOff + hotSize);
        for (const CrossJump& j : e.hotToCold()) {
            int32_t cur = 0;
            std::memcpy(&cur, hotBuf + j.field, 4);
            const int64_t targetBuf = static_cast<int64_t>(j.next) + cur;
            const uint32_t coldRel = static_cast<uint32_t>(targetBuf - hotSize);
            const int64_t disp = static_cast<int64_t>(cur) + delta;
            if (disp != static_cast<int32_t>(disp)) {
                if (error) *error = "x64: hot-to-cold jump out of rel32 reach";
                return false;
            }
            const int32_t d = static_cast<int32_t>(disp);
            std::memcpy(hotBuf + j.field, &d, 4);
            e.relocs.push_back({j.field, coldRel, RelocKind::HotToColdRel32, false, 4});
        }
        for (const CrossJump& j : e.coldToHot()) {
            int32_t cur = 0;
            std::memcpy(&cur, gen.data() + j.field, 4);
            const uint32_t hotRel = static_cast<uint32_t>(static_cast<int64_t>(j.next) + cur);
            const uint32_t cf = j.field - hotSize;
            const int64_t disp = static_cast<int64_t>(cur) - delta;
            if (disp != static_cast<int32_t>(disp)) {
                if (error) *error = "x64: cold-to-hot jump out of rel32 reach";
                return false;
            }
            const int32_t d = static_cast<int32_t>(disp);
            std::memcpy(coldBuf + cf, &d, 4);
            e.relocs.push_back({cf, hotRel, RelocKind::ColdToHotRel32, true, 4});
        }
    }
    exec.BeginWrite();
    std::memcpy(exec.Writable(hotOff), hotBuf, hotSize);
    if (coldSize > 0) std::memcpy(exec.Writable(coldOff), coldBuf, coldSize);
    exec.Publish(hotOff, hotSize);
    if (coldSize > 0) exec.Publish(coldOff, coldSize);
    out.offset = hotOff;
    out.size = hotSize;
    out.coldOffset = coldOff;
    out.coldSize = coldSize;
    out.relocs = std::move(e.relocs);
    return true;
}

uint32_t X64Backend::EmitLeafHookStub(ExecMemory& exec, const StubOffsets& stubs, const void* fn, void* user,
                                      uint32_t pipeEmptyDelta, uint32_t* leafCursor, uint32_t leafLimit,
                                      uint32_t* outSize) noexcept {
    if (!fn || stubs.leafHookFallback == 0) return 0;
    CodeWriter g(256);
    g.setDefaultJmpNEAR(true);
    const Reg64 arg0 = kWin64 ? rcx : rdi;
    const Reg64 arg1 = kWin64 ? rdx : rsi;

    uint32_t pipeJneDisp = 0;
    if (pipeEmptyDelta != 0) {
        g.mov(rdx, qword[rbx + SlotDisp(abi::kSlotPipeLimit)]);
        g.sub(rdx, qword[rbx + SlotDisp(abi::kSlotPipeCursor)]);
        g.cmp(rdx, static_cast<int32_t>(pipeEmptyDelta));
        // 0F 85 rel32: jne stubs.hookStub (patched once offset is allocated)
        g.db(0x0F);
        g.db(0x85);
        pipeJneDisp = g.getSize();
        g.dd(0);
    }

    g.mov(ebp, eax);
    g.mov(dword[rbx + Disp(offsetof(State, pc))], eax);
    if (kShadowBytes) g.sub(rsp, kShadowBytes);
    g.lea(arg0, ptr[rbx - abi::kCtxBiasX64]);
    g.mov(arg1, reinterpret_cast<uint64_t>(user));
    g.mov(rax, reinterpret_cast<uint64_t>(fn));
    g.call(rax);
    if (kShadowBytes) g.add(rsp, kShadowBytes);
    g.movzx(eax, al);  // HookResult is uint8_t: upper 24 bits of eax are undefined per SysV / Win64 ABI
    g.test(eax, eax);
    // 0F 85 rel32: jnz stubs.leafHookFallback (permanent stub < stubs.end so PoyoRtHookFallback never returns into
    // reclaimable code memory)
    g.db(0x0F);
    g.db(0x85);
    const uint32_t fallbackJnzDisp = g.getSize();
    g.dd(0);
    g.mov(eax, dword[rbx + Disp(offsetof(State, lr))]);
    g.and_(eax, ~3u);
    g.cmp(eax, dword[rsp + 8]);
    // 0F 85 rel32: jne stubs.hookMismatch
    g.db(0x0F);
    g.db(0x85);
    const uint32_t mismatchJneDisp = g.getSize();
    g.dd(0);
    g.ret(8);

    if (!g.ok()) return 0;
    const uint32_t size = g.getSize();
    uint32_t off = ExecMemory::kNoSpace;
    if (leafCursor && leafLimit > *leafCursor) {
        const uint32_t aligned = (*leafCursor + 15u) & ~15u;
        if (aligned <= leafLimit && size <= leafLimit - aligned) {
            off = aligned;
            *leafCursor = aligned + size;
        } else {
            return 0;  // reserved leaf-hook unwind arena full: fall back to hookStub
        }
    } else {
        off = exec.AllocCode(size, 16);
        if (off == ExecMemory::kNoSpace) return 0;
    }
    if (outSize) *outSize = size;

    auto patchRel32 = [&](uint32_t dispPos, uint32_t targetOff) -> bool {
        const int64_t rel = static_cast<int64_t>(targetOff) - static_cast<int64_t>(uint64_t{off} + dispPos + 4);
        if (rel != static_cast<int32_t>(rel)) return false;
        const int32_t d = static_cast<int32_t>(rel);
        std::memcpy(g.data() + dispPos, &d, 4);
        return true;
    };
    if ((pipeEmptyDelta != 0 && !patchRel32(pipeJneDisp, stubs.hookStub)) ||
        !patchRel32(fallbackJnzDisp, stubs.leafHookFallback) || !patchRel32(mismatchJneDisp, stubs.hookMismatch)) {
        return 0;
    }

    exec.BeginWrite();
    std::memcpy(exec.Writable(off), g.data(), size);
    exec.Publish(off, size);
    return off;
}

}  // namespace

std::unique_ptr<Backend> CreateX64Backend(const X64Options& options) noexcept {
    return std::make_unique<X64Backend>(options);
}

std::unique_ptr<Backend> CreateX64Backend() noexcept { return CreateX64Backend(X64Options{}); }

}  // namespace poyo::backend
