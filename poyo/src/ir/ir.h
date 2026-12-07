// Poyo IR: one region (a function-shaped piece of guest code) as a CFG of blocks of SSA instructions.
//
// This header is the contract between the frontend (PPC -> IR), the passes, the IR interpreter (the executable
// specification the backends are tested against) and the backends. Keep it data-only: arrays of fixed-size records,
// indices instead of pointers, everything owned by one Function that lives in a per-compilation arena.
//
// Semantics in one paragraph: values are SSA (each Inst defines at most one value; its id is its index in
// Function::insts). Guest registers are not values: the frontend reads and writes them through Builder (builder.h),
// which turns them into SSA values and phis and inserts LoadReg/StoreReg where the region meets memory-resident state
// (its entry, call continuations, barriers, exits). Every terminator that leaves the region (Exit*, Return, Call*,
// HostExit) is preceded by StoreReg of every guest register the region may have changed; no value lives across a
// Call* terminator (its continuation block starts with nothing in registers). Floating-point and paired-single
// operations mean exactly what the named function in src/isa/ computes (bit for bit, NaNs included); the backends
// either call that function or emit code proven equal to it by tests.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace poyo::ir {

using ValueId = uint32_t;
using BlockId = uint32_t;
inline constexpr ValueId kNoValue = ~0u;
inline constexpr BlockId kNoBlock = ~0u;

enum class Type : uint8_t {
    None,
    I32,   // integers, booleans (0/1), guest addresses
    I64,   // CR field values (crv encoding, src/isa/cr.h), raw 64-bit memory words
    F64,   // one IEEE double (a scalar FPR's ps0)
    V128,  // a whole FPR: ps0 in lane 0, ps1 in lane 1, both doubles
};

// Every guest register the IR can name. Types: Gpr* I32, Cr* I64, Fpr* V128, the rest I32.
enum class Reg : uint16_t {
    Gpr0 = 0,             // .. Gpr31 = 31
    Cr0 = 32,             // .. Cr7 = 39
    Fpr0 = 40,            // .. Fpr31 = 71
    Lr = 72,
    Ctr,
    XerCa,                // 0 or 1
    XerSoOv,              // kXerSo | kXerOv
    XerByteCount,
    Fpscr,
    Gqr0,                 // .. Gqr7 = Gqr0 + 7
    Msr = Gqr0 + 8,
    Count
};
constexpr Reg GprReg(uint32_t n) { return static_cast<Reg>(n); }
constexpr Reg CrReg(uint32_t n) { return static_cast<Reg>(32 + n); }
constexpr Reg FprReg(uint32_t n) { return static_cast<Reg>(40 + n); }
constexpr Reg GqrReg(uint32_t n) { return static_cast<Reg>(static_cast<uint32_t>(Reg::Gqr0) + n); }
inline constexpr uint32_t kRegCount = static_cast<uint32_t>(Reg::Count);
Type RegType(Reg r);
uint32_t RegStateOffset(Reg r);  // offsetof(poyo::State, ...) of the register's storage
// Bytes of the register's storage in State: 4, 8 (Cr), 16 (Fpr), or 1 for XerCa / XerSoOv / XerByteCount, which are
// I32 values stored as one byte (LoadReg zero-extends the byte, StoreReg writes the low byte).
uint32_t RegStateSize(Reg r);
const char* RegName(Reg r);  // "r3", "cr0", "f1", "lr", "ctr", "xer.ca", "xer.soov", "xer.bc", "fpscr", "gqr2", "msr"

// Operand naming below: a, b, c are value operands (Inst::a/b/c); imm is Inst::imm.
enum class Op : uint16_t {
    // --- constants and SSA plumbing
    ConstI32,      // imm (low 32 bits)
    ConstI64,      // imm
    ConstF64,      // imm = IEEE bits
    Phi,           // operands in Function::phiArgs[imm .. imm + a), one per predecessor in Block::preds order
    LoadReg,       // imm = Reg: read the register from State
    StoreReg,      // imm = Reg, a = value: write the register to State

    // --- 32-bit integer (I32 -> I32)
    Add, Sub,      // a + b, a - b
    Mul,           // low 32 bits of a * b
    MulHS, MulHU,  // high 32 bits of the signed / unsigned 64-bit product
    DivS, DivU,    // divw / divwu, including the results for b == 0 and INT_MIN / -1 (isa::DivwS / isa::DivwU)
    And, Or, Xor, AndC, OrC, Nand, Nor, Eqv,  // AndC = a & ~b, OrC = a | ~b, Eqv = ~(a ^ b)
    Shl, Shr, Sar,  // slw / srw / sraw: shift by b & 63, 32..63 shift everything out (Sar fills with the sign)
    ShlI, ShrI, SarI, RotlI,  // shift / rotate by imm (0..31)
    Rotl,           // rotate left by b & 31
    Ubfx,           // unsigned bitfield extract: (a >> lsb) & ((1 << width) - 1); imm = lsb | (width << 8)
    Bfi,            // bitfield insert: (a & ~mask) | ((b << lsb) & mask); imm = lsb | (width << 8)
    Cntlz, Extsb, Extsh, Neg, Not,
    Adde,           // a + b + c (c is a carry, 0 or 1)
    // carries and overflows (I32 0/1)
    CarryAdd,       // carry out of a + b
    CarryAdde,      // carry out of a + b + c
    CarrySar,       // sraw's CA: a < 0 and a nonzero bit shifted out (shift b & 63)
    CarrySarI,      // srawi's CA, shift imm
    OvAdd,          // signed overflow of a + b
    OvAdde,         // signed overflow of a + b + c
    OvSub,          // signed overflow of a - b
    OvMul,          // signed overflow of the 32-bit product (mullwo)
    OvDivS, OvDivU, // divwo / divwuo overflow (b == 0, or INT_MIN / -1 for DivS)

    // --- condition register (crv values are I64)
    CmpS,           // crv of the signed compare a, b
    CmpU,           // crv of the unsigned compare a, b
    CrWithSo,       // a (crv) with SO set when b (I32) is nonzero
    CrBit,          // I32: bit imm (0 LT, 1 GT, 2 EQ, 3 SO) of crv a
    CrFromNibble,   // I64 from the 4-bit field value a
    CrNibble,       // I32 4-bit field value of crv a
    CrSetBit,       // crv a with bit imm set to b (I32 0/1)

    // --- moves between types
    Select,         // a ? b : c (a I32; b, c any matching type)
    ZExt,           // I32 -> I64
    Trunc,          // I64 -> I32
    BitsToF64,      // I64 -> F64
    F64ToBits,      // F64 -> I64

    // --- guest memory (a = I32 effective address; big-endian; no alignment requirement)
    Load8, Load16, Load16S, Load32,  // -> I32 (zero- or sign-extended)
    Load64,                          // -> I64
    LoadRev16, LoadRev32,            // lhbrx / lwbrx (little-endian) -> I32
    LoadRev64,                       // little-endian 64-bit load -> I64
    Store8, Store16, Store32,        // b = I32 value
    Store64,                         // b = I64 value
    StoreRev16, StoreRev32,          // sthbrx / stwbrx
    StoreRev64,                      // little-endian 64-bit store (b = I64)
    Dcbz,                            // zero the 32-byte line holding a
    Icbi,                            // invalidate code in the 32-byte line holding a (may end the region)
    DcbFlush,                        // dcbst / dcbf / dcbi: as Icbi (Dolphin's heuristic with the dcache off)

    // --- grouped stores / loads (passes.h CoalesceStores / CoalesceLoads): a guard produces an opaque I64 token
    // covering [a + lo, a + lo + span). Guarded Load* / Store* carry kFlagGuarded, with `a` = the guard token (I64)
    // and `imm` = byte offset in [0, span). Rules (checked by verify.cpp):
    //   - StoreGuard: every guarded Store* lies after it in the same block, within [0, span), with no BreaksStoreGroup
    //     instruction in between. The pass also guarantees the group's stores touch every 64-byte block of the range.
    //   - LoadGuard: every guarded Load* lies after it in the same block, within [0, span).
    StoreGuard,      // -> I64 token for [a + lo, a + lo + span), lo = int32(imm), span = imm >> 32 (1 .. kMaxGuardSpan)
    LoadGuard,       // -> I64 token for [a + lo, a + lo + span), lo = int32(imm), span = imm >> 32 (1 .. kMaxLoadGuardSpan)

    // --- single <-> double bit conversions of loads and stores
    SingleToDouble,  // F64 from the 32-bit single bits a (lfs, isa::ConvertToDouble)
    DoubleToSingle,  // I32 single bits of F64 a (stfs, isa::ConvertToSingle)

    // --- quantized paired-single memory (psq_l / psq_st and their indexed / update forms)
    PsqLoad,         // V128 from address a; b = the GQR value (I32); imm bit 0 = W (one value, ps1 = 1.0)
    PsqStore,        // address a, value b (V128), c = the GQR value; imm bit 0 = W
    PsqLoadK,        // PsqLoad with a known GQR: imm = (W) | (type << 1) | (scale << 4) (the load half of a GQR)
    PsqStoreK,       // PsqStore with a known GQR: imm = (W) | (type << 1) | (scale << 4) (the store half)
    // Lowered float PsqLoadK / PsqStoreK conversions (so the memory access itself is a plain Load64/32 or Store64/32
    // that participates in CoalesceLoads / CoalesceStores / ForwardGuestMemory / PairMemoryOps).
    PsqUnpackF64,    // I64 (be64: hi32=ps0, lo32=ps1) -> V128 {ps0, ps1} (CVTPS2PD; quiets SNaN)
    PsqUnpackF32,    // I32 (be32: ps0) -> V128 {ps0, 1.0} (CVTSS2SD; quiets SNaN)
    PsqPackF64,      // V128 {ps0, ps1} -> I64 (be64: hi32=ps0, lo32=ps1) (CVTPD2PS; guest rounding + FTZ)
    PsqPackF32,      // V128 {ps0, ps1} -> I32 (ps0) (CVTSD2SS; guest rounding + FTZ)

    // --- scalar floating point (F64 operands; fused forms take (a, c, b) as the guest names them: a*c +- b)
    FAdd, FSub, FMul, FDiv,
    FAddS, FSubS, FMulS, FDivS,
    FMadd, FMsub, FNmadd, FNmsub,
    FMaddS, FMsubS, FNmaddS, FNmsubS,
    FNeg, FAbs, FNabs,               // sign-bit operations, never change a NaN's payload
    FSel,                            // a >= 0.0 ? c : b  (fsel frD, frA, frC, frB)
    FRsp,                            // round to single
    FRes, FRsqrte,
    FCtiw, FCtiwz,                   // F64 whose bits are the converted word (as isa::FCtiw*)
    CmpF,                            // I64 crv of fcmpu a, b

    // --- paired single (V128)
    PsAdd, PsSub, PsMul, PsDiv,
    PsMadd, PsMsub, PsNmadd, PsNmsub,  // (a, c, b)
    PsMadds0, PsMadds1,                // (a, c, b): c's ps0 / ps1 for both lanes
    PsMuls0, PsMuls1,                  // (a, c)
    PsSum0, PsSum1,                    // (a, c, b)
    PsSel,                             // (a, c, b)
    PsRes, PsRsqrte,
    PsNeg, PsAbs, PsNabs,
    PsMerge00, PsMerge01, PsMerge10, PsMerge11,
    PsCmp0, PsCmp1,                    // I64 crv of ps_cmpu0 / ps_cmpu1 (a, b)
    // lanes
    Ps0, Ps1,                          // V128 -> F64
    InsertPs0,                         // V128 a with lane 0 replaced by F64 b
    Dup,                               // F64 -> V128 with both lanes a
    MakePair,                          // V128 (ps0 = a, ps1 = b)

    // --- host environment
    SyncFpEnv,       // a = the new FPSCR value: set the host rounding mode / flush-to-zero to match it

    // --- calls into the runtime
    RegionValid,     // I32: 1 while this region's code is valid, 0 once the runtime invalidated it (its validity byte;
                     // the region's own stores can clear it). imm bit 0 ("poll"): also 0 once the runtime asked
                     // compiled code to come back (Engine::RequestStop; natively: the region's own dispatch entry is
                     // no longer published). The frontend checks it around inlined calls, where a real call's
                     // dispatch and return would have (frontend.h); passes.h ElideValidityChecks folds the checks
                     // nothing could fail, keeping a poll on every cycle that had one.
    CallHelper,      // imm = HelperId | (helper immediate << 32) (helpers.h); a, b, c = arguments (kNoValue if
                     // unused); result per helper signature
    Interp,          // imm = pc | (word << 32): run one instruction in the reference interpreter (a full barrier).
                     // If the interpreter reports an ExitReason, control leaves the region at once as HostExit with
                     // that reason and State::pc as the interpreter left it (State is complete: it is a barrier).

    // --- terminators (the last Inst of every block, and only there). A transfer to guest code (Exit, ExitIndirect,
    // Return, Call, CallIndirect) whose target is not fetchable (mem/guest_map.h IsFetchable: outside
    // [0x80000000, 0xA0000000)) means HostExit(Invalid, target) instead.
    Jump,            // imm = target BlockId
    Branch,          // a = condition (I32), imm = true BlockId | (false BlockId << 32)
    Exit,            // imm = guest pc: continue at a static guest address (through the dispatch table)
    ExitIndirect,    // a = guest pc (I32)
    Return,          // a = guest pc (I32, the value of LR): blr, through the host return stack when it matches
    Call,            // imm = target pc | (return pc << 32), a = continuation BlockId (not a value)
    CallIndirect,    // a = target pc (I32), imm = return pc, b = continuation BlockId (not a value)
    HostExit,        // imm = ExitReason | (pc << 32): leave compiled code to the embedder (sc, rfi, traps...)
    Count
};

enum class ExitReason : uint8_t {
    None = 0,
    Syscall,       // sc: pc is the instruction after it
    Rfi,           // rfi: pc is srr0's value at the time (the embedder decides)
    Trap,          // tw/twi taken: pc is the trap instruction
    Invalid,       // an undecodable word at pc
    Breakpoint,    // embedder-requested stop at pc
    Idle,          // an unconditional branch to itself (RegionOptions::idleExit): pc is the branch
    FpUnavailable, // a floating-point instruction with MSR[FP] clear (RegionOptions::fpUnavailable): pc is it, not run
};

// Inst::flags bits.
inline constexpr uint8_t kFlagSideEffect = 0x01;  // never removed even if its value is unused
inline constexpr uint8_t kFlagBarrier = 0x02;     // reads and writes all of State (builder flushes and reloads)
// Compare/branch fusion (set by passes.h FuseCompareBranches, an analysis: semantics unchanged). On a Branch: its
// condition `a` is a CrBit whose only use is this Branch, and that CrBit's operand is a CmpS / CmpU in the same block.
// On that CrBit: it needs no code (the register allocator gives it no location). A backend may then emit
// "compare cmp.a, cmp.b; conditional jump" at the Branch; the allocator keeps cmp.a and cmp.b live up to the Branch.
// The compare itself is still materialized when it has other uses (e.g. a StoreReg of the CR field).
inline constexpr uint8_t kFlagFusedCmp = 0x04;
// Address fusion (also set by FuseCompareBranches, also an analysis): on an Add whose every use is the address operand
// `a` of a Load* / Store* (Load8 .. LoadRev32, Store8 .. StoreRev32). The register allocator gives the Add no location
// and keeps its two operands live to each of those uses instead; a backend computes the address there (x86-64:
// lea + mask; AArch64: add + and).
inline constexpr uint8_t kFlagFusedAddr = 0x08;
// NaN-oblivious SingleToDouble (set by FuseCompareBranches, an analysis: observable semantics unchanged): every use of
// this SingleToDouble (transitively through lane/sign/select/phi ops) either quiets NaNs or only tests NaN-ness, so
// backends may emit a plain cvtss2sd / fcvt without the signaling-NaN check or cold stub.
inline constexpr uint8_t kFlagNoSnan = 0x10;
// Guarded Load* / Store* (set by CoalesceLoads / CoalesceStores): operand `a` is a LoadGuard / StoreGuard I64 token
// rather than an I32 guest address, and `imm` is the byte offset within the guard's range.
inline constexpr uint8_t kFlagGuarded = 0x20;

struct Inst {
    Op op = Op::Count;
    Type type = Type::None;
    uint8_t flags = 0;
    ValueId a = kNoValue, b = kNoValue, c = kNoValue;
    uint64_t imm = 0;
};
static_assert(sizeof(Inst) == 24);

// Memory op predicates and guarded access helpers (LoadGuard / StoreGuard + kFlagGuarded).
inline constexpr uint32_t kMaxGuardSpan = 512;        // bytes: at most 2 pages and 9 dirty blocks per store guard
inline constexpr uint32_t kMaxLoadGuardSpan = 4096;   // bytes: load cluster span (only wraparound checked)
inline bool IsLoadOp(Op op) noexcept { return op >= Op::Load8 && op <= Op::LoadRev64; }
inline bool IsStoreOp(Op op) noexcept { return op >= Op::Store8 && op <= Op::StoreRev64; }
// Whether inst is an unguarded Load* / Store* whose operand `a` may be a fused address.
inline bool IsPlainMemoryOp(const Inst& inst) noexcept {
    return (IsLoadOp(inst.op) || IsStoreOp(inst.op)) && !(inst.flags & kFlagGuarded);
}
inline bool IsGuardedLoad(const Inst& inst) noexcept { return IsLoadOp(inst.op) && (inst.flags & kFlagGuarded) != 0; }
inline bool IsGuardedStore(const Inst& inst) noexcept { return IsStoreOp(inst.op) && (inst.flags & kFlagGuarded) != 0; }
// Whether inst ends every store group: a barrier, CallHelper, Interp, Icbi, DcbFlush or terminator.
bool BreaksStoreGroup(const Inst& inst);
uint32_t StoreBytes(Op op);                           // bytes written by Store* (0 for anything else)
uint32_t LoadBytes(Op op);                            // bytes read by Load* (0 for anything else)
inline int32_t GuardLo(const Inst& guard) { return static_cast<int32_t>(static_cast<uint32_t>(guard.imm)); }
inline uint32_t GuardSpan(const Inst& guard) { return static_cast<uint32_t>(guard.imm >> 32); }

struct Block {
    uint32_t pc = 0;             // guest address of the block's first instruction (diagnostics, side entries)
    std::vector<ValueId> insts;  // in order; the last one is the terminator
    std::vector<BlockId> preds;
    bool barrierEntry = false;   // starts with every guest register in State (region entry, call continuations)
};

// A guest address range the region decoded, for invalidation and the code map. Word aligned, end exclusive.
struct CodeRange {
    uint32_t start;
    uint32_t end;
};

struct Function {
    uint32_t entryPc = 0;
    std::vector<Inst> insts;
    std::vector<Block> blocks;  // blocks[0] is the entry
    std::vector<ValueId> phiArgs;
    std::vector<CodeRange> code;
    // GQR specialization (ir/gqr_specialize.h): bit n set = the region's code assumes State::gqr[n] == gqrAssumed[n]
    // wherever it read GQRn from State (entry, call continuations); the runtime drops it when GQRn changes.
    uint8_t gqrMask = 0;
    uint32_t gqrAssumed[8] = {};
    // SDA specialization (ir/gqr_specialize.h): bit 0 = r2 (_SDA2_BASE_), bit 1 = r13 (_SDA_BASE_). Same runtime
    // tracking & invalidation contract as GQR specialization.
    uint8_t sdaMask = 0;
    uint32_t sdaAssumed[2] = {};

    const Inst& operator[](ValueId v) const { return insts[v]; }
    Inst& operator[](ValueId v) { return insts[v]; }
};

// Per-op metadata (what the verifier checks and the passes rely on).
enum class OperandKind : uint8_t {
    None,
    I32,
    I64,
    F64,
    V128,
    Same,  // the instruction's own result type (Select's b and c)
    Reg,   // RegType(Reg(imm)) (StoreReg's a)
    Block, // a BlockId, not a value (Call's a, CallIndirect's b)
};
enum class ResultRule : uint8_t {
    None,    // no value
    Fixed,   // OpInfo::result
    Reg,     // RegType(Reg(imm)) (LoadReg)
    Any,     // set by the builder: Phi, Select (b/c's type), CallHelper (the helper's signature)
};
inline constexpr uint8_t kOpSideEffect = 0x01;   // has an effect besides its value (stores, calls, ...)
inline constexpr uint8_t kOpBarrier = 0x02;      // always a barrier (Interp; CallHelper per helper)
inline constexpr uint8_t kOpTerminator = 0x04;
inline constexpr uint8_t kOpLeavesRegion = 0x08; // Exit*, Return, Call*, HostExit: State must be complete before it
inline constexpr uint8_t kOpCommutative = 0x10;  // integer a op b == b op a
inline constexpr uint8_t kOpMemory = 0x20;       // reads or writes guest memory
inline constexpr uint8_t kOpFloat = 0x40;        // depends on the host FP environment (isa/fpenv.h)
struct OpInfo {
    const char* name;
    uint8_t numOperands;       // among a, b, c (Phi: 0)
    OperandKind operands[3];
    ResultRule resultRule;
    Type result;               // when resultRule == Fixed
    uint8_t flags;             // kOp*
};
extern const std::array<OpInfo, static_cast<uint32_t>(Op::Count) + 1> kOpInfoTable;

inline const OpInfo& GetOpInfo(Op op) noexcept {
    const uint32_t i = static_cast<uint32_t>(op);
    constexpr uint32_t kCount = static_cast<uint32_t>(Op::Count);
    return kOpInfoTable[i <= kCount ? i : kCount];
}

inline const char* OpName(Op op) noexcept { return GetOpInfo(op).name; }

inline bool IsTerminator(Op op) noexcept { return (GetOpInfo(op).flags & kOpTerminator) != 0; }

// Successors of a block, from its terminator (0, 1 or 2; a call's continuation counts). Branch: true, then false.
inline uint32_t Successors(const Function& f, BlockId b, BlockId out[2]) noexcept {
    const Block& block = f.blocks[b];
    if (block.insts.empty()) return 0;
    const Inst& t = f.insts[block.insts.back()];
    switch (t.op) {
        case Op::Jump: out[0] = static_cast<BlockId>(t.imm); return 1;
        case Op::Branch:
            out[0] = static_cast<BlockId>(t.imm & 0xFFFFFFFFu);
            out[1] = static_cast<BlockId>(t.imm >> 32);
            return 2;
        case Op::Call: out[0] = t.a; return 1;
        case Op::CallIndirect: out[0] = t.b; return 1;
        default: return 0;
    }
}

// The value operands of an instruction among a, b, c (Phi arguments are in Function::phiArgs; Phi's `a`, Call's `a`
// and CallIndirect's `b` are not values). Returns how many were written to `out`, in operand order.
inline uint32_t ValueOperands(const Inst& inst, ValueId out[3]) noexcept {
    if (inst.op == Op::CallHelper) {
        uint32_t n = 0;
        if (inst.a != kNoValue) out[n++] = inst.a;
        if (inst.b != kNoValue) out[n++] = inst.b;
        if (inst.c != kNoValue) out[n++] = inst.c;
        return n;
    }
    const OpInfo& info = GetOpInfo(inst.op);
    uint32_t n = 0;
    const uint8_t num = info.numOperands;
    if (num >= 1 && info.operands[0] != OperandKind::Block) out[n++] = inst.a;
    if (num >= 2 && info.operands[1] != OperandKind::Block) out[n++] = inst.b;
    if (num >= 3 && info.operands[2] != OperandKind::Block) out[n++] = inst.c;
    return n;
}

// Calls fn(ValueId&) for every value operand of `inst` among a, b, c (CallHelper operands included; Block operands
// skipped). Phi arguments live in Function::phiArgs and are handled separately.
template <typename Fn>
inline void ForEachValueOperandMut(Inst& inst, Fn&& fn) noexcept {
    if (inst.op == Op::CallHelper) {
        if (inst.a != kNoValue) fn(inst.a);
        if (inst.b != kNoValue) fn(inst.b);
        if (inst.c != kNoValue) fn(inst.c);
        return;
    }
    const OpInfo& info = GetOpInfo(inst.op);
    const uint8_t num = info.numOperands;
    if (num >= 1 && info.operands[0] != OperandKind::Block) fn(inst.a);
    if (num >= 2 && info.operands[1] != OperandKind::Block) fn(inst.b);
    if (num >= 3 && info.operands[2] != OperandKind::Block) fn(inst.c);
}

inline bool IsConstOp(Op op) noexcept {
    return op == Op::ConstI32 || op == Op::ConstI64 || op == Op::ConstF64;
}

inline bool HasSideEffect(const Inst& inst) noexcept {
    return (inst.flags & (kFlagSideEffect | kFlagBarrier)) != 0 ||
           (GetOpInfo(inst.op).flags & (kOpSideEffect | kOpBarrier | kOpTerminator)) != 0;
}

inline bool ModifiesFpEnv(const Inst& inst) noexcept {
    return inst.op == Op::SyncFpEnv || inst.op == Op::Call || inst.op == Op::CallIndirect || inst.op == Op::Interp ||
           inst.op == Op::CallHelper || (inst.flags & kFlagBarrier) != 0 ||
           (GetOpInfo(inst.op).flags & kOpBarrier) != 0;
}

inline bool IsGqrReg(Reg reg) noexcept {
    return static_cast<uint32_t>(reg) - static_cast<uint32_t>(Reg::Gqr0) < 8u;
}

inline bool IsSdaReg(Reg reg) noexcept { return reg == GprReg(2) || reg == GprReg(13); }

inline bool IsTrackedSpecialReg(Reg reg) noexcept { return IsGqrReg(reg) || IsSdaReg(reg); }

}  // namespace poyo::ir
