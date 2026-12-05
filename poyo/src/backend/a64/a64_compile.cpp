// Poyo AArch64 backend: one region (an allocated ir::Function) to machine code, per the register allocator's
// backend contract (ir/regalloc.h) and the machine contract (runtime/jit_abi.h). Semantics are the IR interpreter's
// (ir/ir_interp.cpp, ir/eval.cpp) bit for bit; tests/backend_exec_*_tests.cpp check it differentially.
//
// Code shape: blocks in Allocation::order; edge moves on the edge (a stub for a Branch's taken side); cold paths
// (store slow paths, page-crossing checks, FP fix-ups, depth-guard resets, stale continuations, interpreter exits,
// return mismatches) after the last block.
#include "backend/a64/a64_compile.h"

#include "backend/common/thunks.h"
#include "ir/analysis.h"
#include "ir/helpers.h"
#include "mem/guest_map.h"
#include "mem/layout.h"
#include "runtime/jit_abi.h"

#include <cstddef>

namespace poyo::a64 {
namespace {

using namespace poyo::ir;

constexpr uint32_t kSpillBase = abi::ScratchOffset(abi::kSlotSpill);
constexpr uint32_t kThunkArea = abi::ScratchOffset(abi::kSlotThunkArgs);
constexpr uint32_t kOffExitReason = abi::ScratchOffset(abi::kSlotExitReason);
constexpr uint32_t kOffStackLimit = abi::ScratchOffset(abi::kSlotStackLimit);
constexpr uint32_t kOffPc = static_cast<uint32_t>(offsetof(State, pc));
constexpr uint64_t kCallerSavedInt = 0x3FFFFull;  // x0-x17
constexpr uint32_t kCanonMask = layout::kWindowMask;
constexpr uint32_t kDispatchMask = layout::kWindowMask & ~3u;

static_assert(kSpillBase % 16 == 0, "V128 spill slots need 16-byte alignment");
static_assert(kThunkArea % 16 == 0);

bool HasEffect(const Inst& inst) {
    return (inst.flags & (kFlagSideEffect | kFlagBarrier)) || (GetOpInfo(inst.op).flags & kOpSideEffect) ||
           IsTerminator(inst.op);
}

// Ops whose code calls into C++ (clobbering x30) on some path.
bool CallsHost(const Inst& inst) {
    if (IsStoreOp(inst.op)) return true;  // the slow path
    if (inst.op == Op::StoreReg &&
        (inst.imm - static_cast<uint32_t>(Reg::Gqr0) < 8 || inst.imm == static_cast<uint32_t>(GprReg(2)) ||
         inst.imm == static_cast<uint32_t>(GprReg(13))))
        return true;  // the GQR / SDA check
    switch (inst.op) {
        case Op::FCtiw: case Op::FCtiwz:
            return false;  // branchless native sequence, never calls host
        case Op::Call: case Op::CallIndirect: case Op::CallHelper: case Op::Interp: case Op::Dcbz: case Op::Icbi:
        case Op::DcbFlush: case Op::PsqLoad: case Op::PsqStore: case Op::PsqLoadK: case Op::PsqStoreK:
        case Op::PsqPackF64: case Op::PsqPackF32:
        case Op::SyncFpEnv: case Op::SingleToDouble: case Op::DoubleToSingle:
            return true;
        default: break;
    }
    return backend::F64ThunkFor(inst.op) || backend::PairThunkFor(inst.op);
}

template <typename Fn>
uint64_t FnAddr(Fn* fn) {
    return reinterpret_cast<uint64_t>(fn);
}

// Encodes an IEEE-754 double into AArch64's 8-bit FMOV immediate (sign + 3-bit exp in [-3,+4] + 4-bit mantissa).
bool EncodeFmovImm64(uint64_t bits, uint8_t* imm8) {
    if ((bits & 0x0000FFFFFFFFFFFFull) != 0) return false;
    const uint32_t exp = static_cast<uint32_t>((bits >> 52) & 0x7FFu);
    if (exp < 0x3FCu || exp > 0x403u) return false;
    const uint32_t a = static_cast<uint32_t>(bits >> 63);
    const uint32_t b = exp < 0x400u ? 1u : 0u;
    const uint32_t cd = exp & 3u;
    const uint32_t efgh = static_cast<uint32_t>((bits >> 48) & 0xFu);
    *imm8 = static_cast<uint8_t>((a << 7) | (b << 6) | (cd << 4) | efgh);
    return true;
}

class Compiler {
public:
    Compiler(const Function& f, const Allocation& a, const backend::RegionEnv& env, const A64Options& o,
             uint64_t codeCapacity, bool far, RegionCode& out)
        : f_(f),
          a_(a),
          env_(env),
          o_(o),
          codeCapacity_(codeCapacity),
          splitCold_(codeCapacity <= (uint64_t{1} << 27)),
          far_(far),
          out_(out) {}

    bool Run(std::string* error);

private:
    struct Pool {
        uint32_t i = 0;
        uint32_t v = 0;
    };
    enum class ColdKind : uint8_t {
        SlowStore, PageCross, CallReset, Stale, InterpExit, RetMismatch, FpSlow, GuardFail, SlowGStoreRun,
        PsqStub,       // aux bit 0 W, bit 1 store; reg: a load's result register
        PsqSlowStore,  // aux = size; the value in x16
        PsqThunk,      // the whole psq op through its thunk
        GqrWrite,      // aux = n
    };
    static constexpr uint32_t kColdLabelBit = 0x80000000u;
    struct Cold {
        ColdKind kind;
        Label entry;
        Label back;
        uint32_t backPos = 0;  // resolved hot offset of `back` when splitCold_
        ValueId v;
        uint32_t aux;  // Stale: return pc; SlowGStoreRun: run index
        R reg;         // FpSlow, GuardFail: result register
        R reg2;
    };
    // An integer argument of a C call.
    struct IArg {
        enum Kind : uint8_t { Value, Staged, Imm, Ctx, CtxOff } kind;
        ValueId v = kNoValue;
        uint64_t imm = 0;   // Imm: the value; CtxOff: byte offset from CTX
        R reg = 0;          // Staged: a scratch register already holding the (zero-extended) value
        bool wide = false;  // Value / Staged: pass all 64 bits (I64); else zero-extend 32
    };
    enum class Res : uint8_t { None, I32, I64, F64, Pair };
    struct SaveSet {
        R ints[32];
        V vecs[32];
        uint32_t ni = 0, nv = 0;
        uint32_t intBytes = 0, size = 0;
    };

    void Fail(const char* why) {
        if (!err_) err_ = why;
    }
    R TakeInt(Pool& p) {
        if (p.i >= kNumIntScratch) {
            Fail("a64: out of integer scratch registers");
            return kIntScratch[0];
        }
        return kIntScratch[p.i++];
    }
    V TakeVec(Pool& p) {
        if (p.v >= kNumVecScratch) {
            Fail("a64: out of vector scratch registers");
            return kVecScratch[0];
        }
        return kVecScratch[p.v++];
    }
    const Location& Loc(ValueId v) const { return a_.loc[v]; }
    Type TypeOf(ValueId v) const { return f_.insts[v].type; }
    bool IsRemat(ValueId v) const { return Loc(v).kind == LocKind::Remat; }
    uint64_t ConstOf(ValueId v) const {
        const Inst& c = f_.insts[v];
        return c.type == Type::I32 ? (c.imm & 0xFFFFFFFFu) : c.imm;
    }

    // ---- operands and results
    void MovConst(Type t, R r, uint64_t k) {
        if (t == Type::I32)
            e_.MovImm32(r, static_cast<uint32_t>(k));
        else
            e_.MovImm64(r, k);
    }
    R UseI(ValueId v, Pool& p);
    R UseIZ(ValueId v, Pool& p);  // may return ZR for a zero constant (never use as a base / SP operand)
    // The guest address operand of a plain load / store into d (unmasked; computes a fused address Add).
    void Addr(R d, ValueId a, Pool& p);
    V UseV(ValueId v, Pool& p);
    V UseVLane1(ValueId v, Pool& p);  // lane 1 of a V128 in lane 0 of a scratch
    R DefI(ValueId v, Pool& p) { return Loc(v).kind == LocKind::Int ? Loc(v).reg : TakeInt(p); }
    V DefV(ValueId v, Pool& p) { return Loc(v).kind == LocKind::Vec ? Loc(v).reg : TakeVec(p); }
    void EndI(ValueId v, R r);
    void EndV(ValueId v, V r);
    void LoadSpill(Type t, bool vec, uint8_t r, uint32_t slot);
    void LoadState(Type t, bool vec, uint8_t r, uint32_t reg);
    void LoadMem(Type t, bool vec, uint8_t r, const Location& l);
    void StoreSpill(Type t, bool vec, uint8_t r, uint32_t slot);
    void StoreMem(Type t, bool vec, uint8_t r, const Location& l);  // a Spill or StateRemat (State home) location

    // ---- control flow helpers (far-aware, hot/cold split aware)
    void EmitHotToColdB(uint32_t coldIdx) {
        out_.patches.push_back(Patch{Patch::HotToColdB26, e_.Pos(), coldIdx, false});
        e_.Emit(0x14000000u);
    }
    void BLabel(Label l) {
        if (l.id & kColdLabelBit) {
            EmitHotToColdB(l.id & ~kColdLabelBit);
            return;
        }
        e_.B(l);
    }
    void ReturnToHot(const Cold& c) {
        if (splitCold_) {
            out_.patches.push_back(Patch{Patch::ColdToHotB26, e_.Pos(), c.backPos, true});
            e_.Emit(0x14000000u);
        } else {
            e_.B(c.back);
        }
    }
    void JCond(Cond c, Label l);
    void JCbz(bool x, R r, Label l);
    void JCbnz(bool x, R r, Label l);
    void JTbz(R r, uint32_t bit, Label l);
    void JTbnz(R r, uint32_t bit, Label l);
    void JCondStub(Cond c, uint32_t stubOffset);
    void JCbnzStub(bool x, R r, uint32_t stubOffset);
    void JumpToStub(uint32_t stubOffset);
    void EmitLoadLinkSlot(R dst, uint32_t targetPc);
    void LoadTargetW0(ValueId v);
    void EmitHostExit(uint32_t reason, uint32_t pc);
    Label FetchExitLabel() {
        if (!fetchExitLabel_.valid()) fetchExitLabel_ = e_.NewLabel();
        return fetchExitLabel_;
    }
    void DispatchW0(bool reloadX30);
    void DispatchConst(uint32_t pc, bool reloadX30);

    // ---- calls into C++
    SaveSet SaveSetFor(ValueId v) const;
    void Save(const SaveSet& s);
    void Restore(const SaveSet& s);
    void CallC(ValueId inst, uint64_t fn, const IArg* iargs, uint32_t ni, const ValueId* vargs, uint32_t nv,
               Res res, uint8_t resReg, Pool& p);

    // ---- instructions
    void EmitInst(BlockId b, ValueId v, BlockId next);
    void EmitIntOp(ValueId v, const Inst& inst);
    void EmitCrOp(ValueId v, const Inst& inst);
    void EmitLoad(ValueId v, const Inst& inst);
    void EmitStore(ValueId v, const Inst& inst);
    void EmitDcbz(ValueId v, const Inst& inst);
    void EmitInvalidate(ValueId v, const Inst& inst);
    bool ConstAddr(ValueId a, uint32_t* out) const;
    static bool CtxMemOffset(const Location& l, uint32_t* out);
    void EmitLdStOffset(LS op, uint8_t rt, R base, int64_t rel, Pool& p);
    void ScanBlockFusions(BlockId b);
    bool TryEmitFusedLoadFp(ValueId loadV, ValueId fpV);
    void WriteFusedStore(ValueId fusedV, bool guarded, R baseOrCanon, int64_t rel, Label slow, Pool& p);
    // The write-gather pipe (jit_abi.h): whether address `a` is a constant equal to the pipe's, and the inline append
    // of `val` (`size` bytes in host order, stored big-endian unless !swap; ZR allowed) to the activation's buffer,
    // branching to `slow` when it is full (or absent).
    bool PipeStore(ValueId a) const;
    void EmitPipeAppend(R val, uint32_t size, bool swap, Label slow, Pool& p);
    void EmitStoreGuard(ValueId v, const Inst& inst);
    void EmitGStore(ValueId v, const Inst& inst);
    void EmitGStoreRun(ValueId tokV, const ValueId* run, uint32_t len);
    void EmitLoadFrom(Op op, R d, R base, int64_t rel, Pool& p);
    void EmitLoadGuard(ValueId v, const Inst& inst);
    void EmitGLoad(ValueId v, const Inst& inst);
    void EmitFpOp(ValueId v, const Inst& inst);
    void EmitThunkOp(ValueId v, const Inst& inst);
    void BlStub(uint32_t helper);
    void EmitPsqLoadFloat(V d, R a, bool w, Pool& p);
    void EmitPsqLoad(ValueId v, const Inst& inst);
    void EmitPsqStore(ValueId v, const Inst& inst);
    void EmitPsqStoreTail(ValueId v, const Inst& inst, uint32_t size, Label done);
    void EmitGqrStore(ValueId v, const Inst& inst, uint32_t n);
    void EmitNibble(R dst, R crv, R tmp);
    void EmitCrvFromNibble(R dst, R nib, R tmp);
    void EmitCmpFCrv(R dst, R tmp);
    void EmitMoves(const EdgeMoves* e);
    void EmitMove(const Move& m);
    void EmitBranch(BlockId b, const Inst& inst, BlockId next);
    void EmitCold(const Cold& c);
    void EmitSlowStoreCall(ValueId v);
    void EmitFpThunkCall(ValueId v, uint8_t dst, Pool& p);
    void CheckDouble(V d, R t, Label slow);
    void CheckSingle(V s, R t, Label slow);
    void CheckSinglePair(V s, R x, R y, Label slow);
    void EmitConstAddr(R d, uint32_t constOff);
    void Force25Vec(V dst, V src, R tmpR, V tmpV);
    void EmitNativeFp(ValueId v, const Inst& inst);
    void EmitNativePair(ValueId v, const Inst& inst);
    void EmitCtiw(ValueId v, const Inst& inst);
    void EmitFRsqrte(ValueId v, const Inst& inst);
    void EmitFRes(ValueId v, const Inst& inst);
    void Force25(R x, R tmp);

    Label NewCold(ColdKind kind, ValueId v, Label back, uint32_t aux = 0, R reg = 0, R reg2 = 0) {
        const uint32_t idx = static_cast<uint32_t>(colds_.size());
        const Label entry = splitCold_ ? Label{kColdLabelBit | idx} : e_.NewLabel();
        Cold c{kind, entry, back, 0, v, aux, reg, reg2};
        colds_.push_back(c);
        return entry;
    }

    const Function& f_;
    const Allocation& a_;
    const backend::RegionEnv& env_;
    const A64Options& o_;
    uint64_t codeCapacity_;
    bool splitCold_ = false;
    bool inCold_ = false;
    bool far_;
    RegionCode& out_;
    Emitter e_;
    const char* err_ = nullptr;
    bool needX30_ = false;
    bool stackCheckedAtEntry_ = false;
    std::vector<Label> blockLabel_;
    std::vector<uint8_t> single_;  // ir::SingleLanes(f_), empty until SingleLane's first call
    std::vector<uint32_t> useCount_;
    std::vector<uint8_t> skipDef_;
    std::vector<ValueId> fusedStoreVal_;
    // ir::SingleLanes of v covers every lane in `lanes` (bit 0 ps0, bit 1 ps1): Force25Bit of it is the identity.
    bool SingleLane(ValueId v, uint8_t lanes) {
        if (single_.empty()) single_ = SingleLanes(f_);
        return (single_[v] & lanes) == lanes;
    }
    std::vector<Cold> colds_;
    std::vector<std::vector<ValueId>> coldRuns_;
    Label fetchExitLabel_;
};

// ---------------------------------------------------------------------------------------------------------------
// operands

// A StateRemat value (regalloc.h): the register's field in State, the same width as a spill slot of the type.
void Compiler::LoadState(Type t, bool vec, uint8_t r, uint32_t reg) {
    LS op;
    if (vec)
        op = t == Type::V128 ? LS::LDR_Q : LS::LDR_D;
    else
        op = t == Type::I32 ? LS::LDR_W : LS::LDR_X;
    e_.LdSt(op, r, kCtx, RegStateOffset(static_cast<Reg>(reg)));
}

// Loads a Spill or StateRemat location.
void Compiler::LoadMem(Type t, bool vec, uint8_t r, const Location& l) {
    if (l.kind == LocKind::StateRemat)
        LoadState(t, vec, r, l.slot);
    else
        LoadSpill(t, vec, r, l.slot);
}

void Compiler::LoadSpill(Type t, bool vec, uint8_t r, uint32_t slot) {
    LS op;
    if (vec)
        op = t == Type::V128 ? LS::LDR_Q : LS::LDR_D;
    else
        op = t == Type::I32 ? LS::LDR_W : LS::LDR_X;
    e_.LdSt(op, r, kCtx, kSpillBase + slot);
}

void Compiler::StoreMem(Type t, bool vec, uint8_t r, const Location& l) {
    if (l.kind != LocKind::StateRemat) return StoreSpill(t, vec, r, l.slot);
    LS op;
    if (vec)
        op = t == Type::V128 ? LS::STR_Q : LS::STR_D;
    else
        op = t == Type::I32 ? LS::STR_W : LS::STR_X;
    e_.LdSt(op, r, kCtx, RegStateOffset(static_cast<Reg>(l.slot)));
}

void Compiler::StoreSpill(Type t, bool vec, uint8_t r, uint32_t slot) {
    LS op;
    if (vec)
        op = t == Type::V128 ? LS::STR_Q : LS::STR_D;
    else
        op = t == Type::I32 ? LS::STR_W : LS::STR_X;
    e_.LdSt(op, r, kCtx, kSpillBase + slot);
}

R Compiler::UseI(ValueId v, Pool& p) {
    const Location& l = Loc(v);
    switch (l.kind) {
        case LocKind::Int: return l.reg;
        case LocKind::Spill:
        case LocKind::StateRemat: {
            const R r = TakeInt(p);
            LoadMem(TypeOf(v), false, r, l);
            return r;
        }
        case LocKind::Remat: {
            const R r = TakeInt(p);
            MovConst(TypeOf(v), r, ConstOf(v));
            return r;
        }
        default: Fail("a64: integer operand without a location"); return kIntScratch[0];
    }
}

void Compiler::Addr(R d, ValueId a, Pool& p) {
    const Inst& add = f_.insts[a];
    if (!((add.flags & kFlagFusedAddr) && add.op == Op::Add && Loc(a).kind == LocKind::None)) {
        const R r = UseI(a, p);
        if (r != d) e_.Mov(false, d, r);
        return;
    }
    if (IsRemat(add.a) && IsRemat(add.b)) return e_.MovImm32(d, static_cast<uint32_t>(ConstOf(add.a) + ConstOf(add.b)));
    const ValueId x = IsRemat(add.a) ? add.b : add.a;
    const ValueId y = IsRemat(add.a) ? add.a : add.b;
    const R rx = UseI(x, p);
    if (IsRemat(y)) {
        const int64_t k = static_cast<int32_t>(static_cast<uint32_t>(ConstOf(y)));
        if (e_.TryAddImm(false, d, rx, k)) return;
    }
    const R ry = UseI(y, p);
    e_.AddReg(false, d, rx, ry);
}

R Compiler::UseIZ(ValueId v, Pool& p) {
    if (IsRemat(v) && ConstOf(v) == 0) return ZR;
    return UseI(v, p);
}

V Compiler::UseV(ValueId v, Pool& p) {
    const Location& l = Loc(v);
    switch (l.kind) {
        case LocKind::Vec: return l.reg;
        case LocKind::Spill:
        case LocKind::StateRemat: {
            const V r = TakeVec(p);
            LoadMem(TypeOf(v), true, r, l);
            return r;
        }
        case LocKind::Remat: {  // ConstF64
            const V r = TakeVec(p);
            const uint64_t k = ConstOf(v);
            uint8_t imm8 = 0;
            if (k == 0) {
                e_.Movi2DZero(r);
            } else if (EncodeFmovImm64(k, &imm8)) {
                e_.FmovImm(FSize::D, r, imm8);
            } else {
                Pool q = p;  // an integer scratch for the bits
                const R t = TakeInt(q);
                e_.MovImm64(t, k);
                e_.FmovFromGpr(FSize::D, r, t);
            }
            return r;
        }
        default: Fail("a64: vector operand without a location"); return kVecScratch[0];
    }
}

V Compiler::UseVLane1(ValueId v, Pool& p) {
    const Location& l = Loc(v);
    const V r = TakeVec(p);
    if (l.kind == LocKind::Vec)
        e_.DupDScalar(r, l.reg, 1);
    else if (l.kind == LocKind::Spill)
        e_.LdSt(LS::LDR_D, r, kCtx, kSpillBase + l.slot + 8);
    else if (l.kind == LocKind::StateRemat)
        e_.LdSt(LS::LDR_D, r, kCtx, RegStateOffset(static_cast<Reg>(l.slot)) + 8);
    else
        Fail("a64: V128 operand without a location");
    return r;
}

void Compiler::EndI(ValueId v, R r) {
    const Location& l = Loc(v);
    if (IsMemLoc(l.kind)) StoreMem(TypeOf(v), false, r, l);
}

void Compiler::EndV(ValueId v, V r) {
    const Location& l = Loc(v);
    if (IsMemLoc(l.kind)) StoreMem(TypeOf(v), true, r, l);
}

// ---------------------------------------------------------------------------------------------------------------
// control flow helpers

void Compiler::JCond(Cond c, Label l) {
    if (l.id & kColdLabelBit) {
        const Label skip = e_.NewLabel();
        e_.BCond(Invert(c), skip);
        EmitHotToColdB(l.id & ~kColdLabelBit);
        e_.Bind(skip);
        return;
    }
    if (!far_) return e_.BCond(c, l);
    const Label skip = e_.NewLabel();
    e_.BCond(Invert(c), skip);
    e_.B(l);
    e_.Bind(skip);
}

void Compiler::JCbz(bool x, R r, Label l) {
    if (l.id & kColdLabelBit) {
        const Label skip = e_.NewLabel();
        e_.Cbnz(x, r, skip);
        EmitHotToColdB(l.id & ~kColdLabelBit);
        e_.Bind(skip);
        return;
    }
    if (!far_) return e_.Cbz(x, r, l);
    const Label skip = e_.NewLabel();
    e_.Cbnz(x, r, skip);
    e_.B(l);
    e_.Bind(skip);
}

void Compiler::JCbnz(bool x, R r, Label l) {
    if (l.id & kColdLabelBit) {
        const Label skip = e_.NewLabel();
        e_.Cbz(x, r, skip);
        EmitHotToColdB(l.id & ~kColdLabelBit);
        e_.Bind(skip);
        return;
    }
    if (!far_) return e_.Cbnz(x, r, l);
    const Label skip = e_.NewLabel();
    e_.Cbz(x, r, skip);
    e_.B(l);
    e_.Bind(skip);
}

void Compiler::JTbz(R r, uint32_t bit, Label l) {
    if (l.id & kColdLabelBit) {
        const Label skip = e_.NewLabel();
        e_.Tbnz(r, bit, skip);
        EmitHotToColdB(l.id & ~kColdLabelBit);
        e_.Bind(skip);
        return;
    }
    if (!far_) return e_.Tbz(r, bit, l);
    const Label skip = e_.NewLabel();
    e_.Tbnz(r, bit, skip);
    e_.B(l);
    e_.Bind(skip);
}

void Compiler::JTbnz(R r, uint32_t bit, Label l) {
    if (l.id & kColdLabelBit) {
        const Label skip = e_.NewLabel();
        e_.Tbz(r, bit, skip);
        EmitHotToColdB(l.id & ~kColdLabelBit);
        e_.Bind(skip);
        return;
    }
    if (!far_) return e_.Tbnz(r, bit, l);
    const Label skip = e_.NewLabel();
    e_.Tbz(r, bit, skip);
    e_.B(l);
    e_.Bind(skip);
}

void Compiler::JCondStub(Cond c, uint32_t stubOffset) {
    const Label skip = e_.NewLabel();
    e_.BCond(Invert(c), skip);
    JumpToStub(stubOffset);
    e_.Bind(skip);
}

void Compiler::JCbnzStub(bool x, R r, uint32_t stubOffset) {
    const Label skip = e_.NewLabel();
    e_.Cbz(x, r, skip);
    JumpToStub(stubOffset);
    e_.Bind(skip);
}

void Compiler::JumpToStub(uint32_t stubOffset) {
    // A direct B reaches +-128 MiB; larger arenas use CODE + offset.
    if (codeCapacity_ <= (uint64_t{1} << 27)) {
        out_.patches.push_back(Patch{Patch::StubB26, e_.Pos(), stubOffset, inCold_});
        e_.Emit(0x14000000u);
        return;
    }
    e_.MovImm32(16, stubOffset);
    e_.AddReg(true, 16, kCode, 16);
    e_.Br(16);
}

void Compiler::EmitLoadLinkSlot(R dst, uint32_t targetPc) {
    const uint32_t canon = guest::Canonical(targetPc);
    const uint32_t slot = env_.linkSlot(env_.linkSlotUser, canon);
    if (slot == ExecMemory::kNoSpace) {
        Fail("a64: data arena full");
        return;
    }
    out_.patches.push_back(Patch{Patch::LinkSlotAdrp, e_.Pos(), canon, inCold_, slot});
    e_.Adrp(dst, 0);
    e_.LdSt(LS::LDR_X, dst, dst, 0);
}

void Compiler::LoadTargetW0(ValueId v) {
    Pool p;
    const R a = UseI(v, p);
    if (a != kNpc) e_.Mov(false, kNpc, a);
    if (!backend::WordAligned(f_, v)) e_.AndImm(false, kNpc, kNpc, ~uint32_t{3});
}

void Compiler::EmitHostExit(uint32_t reason, uint32_t pc) {
    e_.MovImm32(16, reason);
    e_.LdSt(LS::STR_X, 16, kCtx, kOffExitReason);
    e_.MovImm32(16, pc);
    e_.LdSt(LS::STR_W, 16, kCtx, kOffPc);
    e_.MovImm32(0, abi::kStatusHostExit);
    JumpToStub(env_.stubs.exitStub);
}

void Compiler::DispatchW0(bool reloadX30) {
    if (reloadX30) e_.LdSt(LS::LDR_X, 30, SP, 8);
    // w16 = w0 ^ 0x80000000: top 3 bits clear iff w0 is fetchable (guest_map.h IsFetchable), and then its window
    // offset (w0 is word aligned: jit_abi.h NPC).
    e_.EorImm(false, 16, kNpc, guest::kFetchBase);
    e_.TstImm(false, 16, ~uint32_t{guest::kFetchSize - 1});
    if (splitCold_)
        JCondStub(Cond::NE, env_.stubs.helpers[kStubFetchExit]);
    else
        JCond(Cond::NE, FetchExitLabel());
    e_.LdStReg(LS::LDR_W, 16, kTbl, 16);
    e_.AddReg(true, 16, kCode, 16);
    e_.Br(16);
}

void Compiler::DispatchConst(uint32_t pc, bool reloadX30) {
    e_.MovImm32(kNpc, pc);
    if (reloadX30) e_.LdSt(LS::LDR_X, 30, SP, 8);
    if (env_.linkSlot != nullptr) {
        EmitLoadLinkSlot(16, pc);
    } else {
        e_.MovImm32(16, pc & kDispatchMask);
        e_.LdStReg(LS::LDR_W, 16, kTbl, 16);
        e_.AddReg(true, 16, kCode, 16);
    }
    e_.Br(16);
}

// ---------------------------------------------------------------------------------------------------------------
// calls into C++

Compiler::SaveSet Compiler::SaveSetFor(ValueId v) const {
    SaveSet s;
    const RegMask& m = a_.liveAcross[v];
    for (uint32_t r = 0; r < 32; ++r)
        if (((m.intRegs & kCallerSavedInt) >> r) & 1) s.ints[s.ni++] = static_cast<R>(r);
    for (uint32_t r = 0; r < 32; ++r)
        if ((m.vecRegs >> r) & 1) s.vecs[s.nv++] = static_cast<V>(r);
    s.intBytes = (8 * s.ni + 15) & ~15u;
    s.size = s.intBytes + 16 * s.nv;
    return s;
}

void Compiler::Save(const SaveSet& s) {
    if (!s.size) return;
    e_.SubImm(true, SP, SP, s.size);
    uint32_t i = 0;
    for (; i + 1 < s.ni; i += 2) e_.LdStPair(LSP::STP_X, s.ints[i], s.ints[i + 1], SP, static_cast<int32_t>(8 * i));
    if (i < s.ni) e_.LdSt(LS::STR_X, s.ints[i], SP, 8 * i);
    uint32_t k = 0;
    for (; k + 1 < s.nv; k += 2) {
        const uint32_t off = s.intBytes + 16 * k;
        if (off <= 1008u)
            e_.LdStPair(LSP::STP_Q, s.vecs[k], s.vecs[k + 1], SP, static_cast<int32_t>(off));
        else {
            e_.LdSt(LS::STR_Q, s.vecs[k], SP, off);
            e_.LdSt(LS::STR_Q, s.vecs[k + 1], SP, off + 16);
        }
    }
    if (k < s.nv) e_.LdSt(LS::STR_Q, s.vecs[k], SP, s.intBytes + 16 * k);
}

void Compiler::Restore(const SaveSet& s) {
    if (!s.size) return;
    uint32_t i = 0;
    for (; i + 1 < s.ni; i += 2) e_.LdStPair(LSP::LDP_X, s.ints[i], s.ints[i + 1], SP, static_cast<int32_t>(8 * i));
    if (i < s.ni) e_.LdSt(LS::LDR_X, s.ints[i], SP, 8 * i);
    uint32_t k = 0;
    for (; k + 1 < s.nv; k += 2) {
        const uint32_t off = s.intBytes + 16 * k;
        if (off <= 1008u)
            e_.LdStPair(LSP::LDP_Q, s.vecs[k], s.vecs[k + 1], SP, static_cast<int32_t>(off));
        else {
            e_.LdSt(LS::LDR_Q, s.vecs[k], SP, off);
            e_.LdSt(LS::LDR_Q, s.vecs[k + 1], SP, off + 16);
        }
    }
    if (k < s.nv) e_.LdSt(LS::LDR_Q, s.vecs[k], SP, s.intBytes + 16 * k);
    e_.AddImm(true, SP, SP, s.size);
}

// Calls fn with the host C convention. Integer arguments go to x0.., F64 arguments (vargs) to d0..; the result
// (Res) is moved into resReg (an integer / vector register that is not live across), then the caller-saved
// registers holding values live across `inst` are restored.
void Compiler::CallC(ValueId inst, uint64_t fn, const IArg* iargs, uint32_t ni, const ValueId* vargs,
                     uint32_t nv, Res res, uint8_t resReg, Pool& p) {
    // 1. stage every value operand in scratch registers (argument registers may hold other operands)
    R staged[8];
    for (uint32_t k = 0; k < ni; ++k) {
        if (iargs[k].kind == IArg::Value) {
            const R home = UseI(iargs[k].v, p);
            bool isScratch = false;
            for (R s : kIntScratch) isScratch |= s == home;
            if (isScratch) {
                staged[k] = home;
            } else {
                staged[k] = TakeInt(p);
                e_.Mov(true, staged[k], home);
            }
        } else if (iargs[k].kind == IArg::Staged) {
            staged[k] = iargs[k].reg;
        }
    }
    V vstaged[3];
    for (uint32_t k = 0; k < nv; ++k) {
        const V home = UseV(vargs[k], p);
        bool isScratch = false;
        for (V s : kVecScratch) isScratch |= s == home;
        if (isScratch) {
            vstaged[k] = home;
        } else {
            vstaged[k] = TakeVec(p);
            e_.MovV(vstaged[k], home);
        }
    }
    // 2. save what the call would clobber
    const SaveSet save = SaveSetFor(inst);
    Save(save);
    // 3. arguments
    for (uint32_t k = 0; k < ni; ++k) {
        const R dst = static_cast<R>(k);
        switch (iargs[k].kind) {
            case IArg::Value:
            case IArg::Staged: e_.Mov(iargs[k].wide, dst, staged[k]); break;
            case IArg::Imm: e_.MovImm64(dst, iargs[k].imm); break;
            case IArg::Ctx: e_.Mov(true, dst, kCtx); break;
            case IArg::CtxOff: e_.AddImm(true, dst, kCtx, static_cast<uint32_t>(iargs[k].imm)); break;
        }
    }
    for (uint32_t k = 0; k < nv; ++k) e_.FmovReg(FSize::D, static_cast<V>(k), vstaged[k]);
    // 4. call
    e_.MovImm64(16, fn);
    e_.Blr(16);
    // 5. result, then restore
    switch (res) {
        case Res::None: break;
        case Res::I32: e_.Mov(false, resReg, 0); break;
        case Res::I64: e_.Mov(true, resReg, 0); break;
        case Res::F64: e_.FmovReg(FSize::D, resReg, 0); break;
        case Res::Pair: e_.LdSt(LS::LDR_Q, resReg, kCtx, kThunkArea + 48); break;
    }
    Restore(save);
}

// ---------------------------------------------------------------------------------------------------------------
// CR helpers (crv encoding, isa/cr.h)

// dst = CrvNibble(crv): LT << 3 | GT << 2 | EQ << 1 | SO. dst, crv, tmp distinct.
void Compiler::EmitNibble(R dst, R crv, R tmp) {
    e_.Ubfx(true, dst, crv, 62, 1);  // LT
    e_.CmpImm(true, crv, 0);
    e_.Cset(false, tmp, Cond::GT);
    e_.OrrReg(false, dst, tmp, dst, Shift::LSL, 1);
    e_.CmpImm(false, crv, 0);
    e_.Cset(false, tmp, Cond::EQ);
    e_.OrrReg(false, dst, tmp, dst, Shift::LSL, 1);
    e_.Ubfx(true, tmp, crv, 59, 1);  // SO
    e_.OrrReg(false, dst, tmp, dst, Shift::LSL, 1);
}

// dst = CrvEncode(nib & 15) via the 128-byte kConstCrvTable in the data arena. dst, nib, tmp: dst != tmp.
void Compiler::EmitCrvFromNibble(R dst, R nib, R tmp) {
    EmitConstAddr(tmp, kConstCrvTable);
    e_.AndImm(false, dst, nib, 15);
    e_.LdStReg(LS::LDR_X, dst, tmp, dst, Ext::UXTX, true);
}

// dst = crv of an FCMP just executed (isa::CrvCompareFloat): LT / GT / EQ / SO(unordered).
void Compiler::EmitCmpFCrv(R dst, R tmp) {
    e_.Cset(false, dst, Cond::NE);  // !EQ (unordered included)
    e_.OrrImm(true, dst, dst, uint64_t{1} << 32);
    e_.Cset(false, tmp, Cond::LE);  // !GT
    e_.OrrReg(true, dst, dst, tmp, Shift::LSL, 63);
    e_.Cset(false, tmp, Cond::MI);  // LT
    e_.OrrReg(true, dst, dst, tmp, Shift::LSL, 62);
    e_.Cset(false, tmp, Cond::VS);  // unordered
    e_.OrrReg(true, dst, dst, tmp, Shift::LSL, 59);
}

// ---------------------------------------------------------------------------------------------------------------
// integer ops

void Compiler::EmitIntOp(ValueId v, const Inst& inst) {
    Pool p;
    const Op op = inst.op;
    // Immediate forms for a rematerialized constant right operand.
    if (inst.b != kNoValue && IsRemat(inst.b) && TypeOf(inst.b) == Type::I32) {
        const uint32_t k = static_cast<uint32_t>(ConstOf(inst.b));
        uint32_t enc;
        switch (op) {
            case Op::Add:
            case Op::Sub: {
                const int64_t s = op == Op::Add ? static_cast<int32_t>(k) : -static_cast<int64_t>(static_cast<int32_t>(k));
                const uint64_t mag = s < 0 ? 0 - static_cast<uint64_t>(s) : static_cast<uint64_t>(s);
                if (!Emitter::IsAddImm(mag)) break;
                const R a = UseI(inst.a, p);
                const R d = DefI(v, p);
                e_.TryAddImm(false, d, a, s);
                return EndI(v, d);
            }
            case Op::And:
            case Op::Or:
            case Op::Xor: {
                if (!Emitter::EncodeLogicalImm(k, false, &enc)) break;
                const R a = UseI(inst.a, p);
                const R d = DefI(v, p);
                if (op == Op::And) e_.AndImm(false, d, a, k);
                else if (op == Op::Or) e_.OrrImm(false, d, a, k);
                else e_.EorImm(false, d, a, k);
                return EndI(v, d);
            }
            default: break;
        }
    }

    const uint32_t n = GetOpInfo(op).numOperands;
    const R a = n >= 1 ? UseI(inst.a, p) : ZR;
    const R b = n >= 2 ? UseI(inst.b, p) : ZR;
    const R c = n >= 3 ? UseI(inst.c, p) : ZR;
    const R d = DefI(v, p);
    switch (op) {
        case Op::Add: e_.AddReg(false, d, a, b); break;
        case Op::Sub: e_.SubReg(false, d, a, b); break;
        case Op::Mul: e_.Mul(false, d, a, b); break;
        case Op::MulHS:
            e_.Smull(d, a, b);
            e_.LsrImm(true, d, d, 32);
            break;
        case Op::MulHU:
            e_.Umull(d, a, b);
            e_.LsrImm(true, d, d, 32);
            break;
        case Op::DivS:
        case Op::OvDivS: {
            // overflow (b == 0, or INT_MIN / -1): Z set after this chain
            const R t = TakeInt(p);
            e_.EorImm(false, t, a, 0x80000000u);   // zero iff a == INT_MIN
            e_.CmnImm(false, b, 1);                // Z: b == -1
            e_.CcmpImm(false, t, 0, 0, Cond::EQ);  // b == -1: Z = (a == INT_MIN); else Z = 0
            e_.CcmpImm(false, b, 0, 4, Cond::NE);  // not yet overflow: Z = (b == 0); else keep Z = 1
            if (op == Op::OvDivS) {
                e_.Cset(false, d, Cond::EQ);
            } else {
                e_.Sdiv(false, d, a, b);  // flags untouched
                e_.AsrImm(false, t, a, 31);
                e_.Csel(false, d, t, d, Cond::EQ);
            }
            break;
        }
        case Op::DivU: e_.Udiv(false, d, a, b); break;  // b == 0 gives 0, as divwu
        case Op::OvDivU:
            e_.CmpImm(false, b, 0);
            e_.Cset(false, d, Cond::EQ);
            break;
        case Op::And: e_.AndReg(false, d, a, b); break;
        case Op::Or: e_.OrrReg(false, d, a, b); break;
        case Op::Xor: e_.EorReg(false, d, a, b); break;
        case Op::AndC: e_.BicReg(false, d, a, b); break;
        case Op::OrC: e_.OrnReg(false, d, a, b); break;
        case Op::Nand:
            e_.AndReg(false, d, a, b);
            e_.Mvn(false, d, d);
            break;
        case Op::Nor:
            e_.OrrReg(false, d, a, b);
            e_.Mvn(false, d, d);
            break;
        case Op::Eqv: e_.EonReg(false, d, a, b); break;
        case Op::Shl: {  // 64-bit shift by b & 63 (I32 values are zero-extended), keep the low word
            const R t = TakeInt(p);
            e_.Lslv(true, t, a, b);
            e_.Mov(false, d, t);
            break;
        }
        case Op::Shr: e_.Lsrv(true, d, a, b); break;
        case Op::Sar: {
            const R t = TakeInt(p);
            e_.Sxtw(t, a);
            e_.Asrv(true, t, t, b);
            e_.Mov(false, d, t);
            break;
        }
        case Op::ShlI: e_.LslImm(false, d, a, static_cast<uint32_t>(inst.imm & 31)); break;
        case Op::ShrI: e_.LsrImm(false, d, a, static_cast<uint32_t>(inst.imm & 31)); break;
        case Op::SarI: e_.AsrImm(false, d, a, static_cast<uint32_t>(inst.imm & 31)); break;
        case Op::RotlI: e_.RorImm(false, d, a, (32 - static_cast<uint32_t>(inst.imm & 31)) & 31); break;
        case Op::Rotl: {
            const R t = TakeInt(p);
            e_.Neg(false, t, b);
            e_.Rorv(false, d, a, t);
            break;
        }
        case Op::Ubfx:
            e_.Ubfx(false, d, a, static_cast<uint32_t>(inst.imm & 31u), static_cast<uint32_t>((inst.imm >> 8) & 31u));
            break;
        case Op::Bfi: {
            if (d != a) e_.Mov(false, d, a);
            e_.Bfi(false, d, b, static_cast<uint32_t>(inst.imm & 31u), static_cast<uint32_t>((inst.imm >> 8) & 31u));
            break;
        }
        case Op::Cntlz: e_.Clz(false, d, a); break;
        case Op::Extsb: e_.Sxtb(false, d, a); break;
        case Op::Extsh: e_.Sxth(false, d, a); break;
        case Op::Neg: e_.Neg(false, d, a); break;
        case Op::Not: e_.Mvn(false, d, a); break;
        case Op::Adde:
            e_.AddReg(false, d, a, b);
            e_.AddReg(false, d, d, c);
            break;
        case Op::CarryAdd:
            e_.CmnReg(false, a, b);
            e_.Cset(false, d, Cond::HS);
            break;
        case Op::CarryAdde: {  // bit 32 of the zero-extended 64-bit sum
            const R t = TakeInt(p);
            e_.AddReg(true, t, a, b);
            e_.AddReg(true, t, t, c);
            e_.Ubfx(true, d, t, 32, 1);
            break;
        }
        case Op::OvAdd:
            e_.CmnReg(false, a, b);
            e_.Cset(false, d, Cond::VS);
            break;
        case Op::OvAdde: {  // the exact sum sa + sb + zext(c) leaves the int32 range
            const R t = TakeInt(p);
            e_.Sxtw(t, a);
            e_.AddExt(true, t, t, b, Ext::SXTW);
            e_.AddExt(true, t, t, c, Ext::UXTW);
            e_.CmpExt(true, t, t, Ext::SXTW);
            e_.Cset(false, d, Cond::NE);
            break;
        }
        case Op::OvSub:
            e_.CmpReg(false, a, b);
            e_.Cset(false, d, Cond::VS);
            break;
        case Op::OvMul: {
            const R t = TakeInt(p);
            e_.Smull(t, a, b);
            e_.CmpExt(true, t, t, Ext::SXTW);
            e_.Cset(false, d, Cond::NE);
            break;
        }
        case Op::CarrySar: {  // a < 0 and (a & ((1 << min(b & 63, 32)) - 1)) != 0
            const R t = TakeInt(p);
            e_.Movz(true, t, 1);
            e_.Lslv(true, t, t, b);
            e_.SubImm(true, t, t, 1);
            e_.TstReg(true, t, a);
            e_.CcmpImm(false, a, 0, 0, Cond::NE);
            e_.Cset(false, d, Cond::LT);
            break;
        }
        case Op::CarrySarI: {
            const uint32_t sh = static_cast<uint32_t>(inst.imm & 31);
            if (sh == 0) {
                e_.Movz(false, d, 0);
                break;
            }
            e_.TstImm(false, a, (uint64_t{1} << sh) - 1);
            e_.CcmpImm(false, a, 0, 0, Cond::NE);
            e_.Cset(false, d, Cond::LT);
            break;
        }
        default: Fail("a64: unexpected integer op"); break;
    }
    EndI(v, d);
}

// ---------------------------------------------------------------------------------------------------------------
// CR ops, Select, conversions

void Compiler::EmitCrOp(ValueId v, const Inst& inst) {
    Pool p;
    switch (inst.op) {
        case Op::CmpS:
        case Op::CmpU: {
            const R a = UseI(inst.a, p);
            if (IsRemat(inst.b)) {
                const uint32_t k = static_cast<uint32_t>(ConstOf(inst.b));
                const int64_t kk = inst.op == Op::CmpS ? int64_t{static_cast<int32_t>(k)} : int64_t{k};
                const uint64_t mag = kk < 0 ? 0 - static_cast<uint64_t>(kk) : static_cast<uint64_t>(kk);
                if (Emitter::IsAddImm(mag)) {
                    const R d = DefI(v, p);
                    if (inst.op == Op::CmpS)
                        e_.Sxtw(d, a);
                    else
                        e_.Mov(false, d, a);
                    e_.TryAddImm(true, d, d, -kk);
                    return EndI(v, d);
                }
            }
            const R b = UseI(inst.b, p);
            const R d = DefI(v, p);
            if (inst.op == Op::CmpS) {
                e_.Sxtw(d, a);
                e_.SubExt(true, d, d, b, Ext::SXTW);
            } else {
                e_.Mov(false, d, a);
                e_.SubExt(true, d, d, b, Ext::UXTW);
            }
            return EndI(v, d);
        }
        case Op::CrBit: {
            const R a = UseI(inst.a, p);
            const R d = DefI(v, p);
            switch (inst.imm & 3) {
                case 0: e_.Ubfx(true, d, a, 62, 1); break;
                case 1:
                    e_.CmpImm(true, a, 0);
                    e_.Cset(false, d, Cond::GT);
                    break;
                case 2:
                    e_.CmpImm(false, a, 0);
                    e_.Cset(false, d, Cond::EQ);
                    break;
                default: e_.Ubfx(true, d, a, 59, 1); break;
            }
            return EndI(v, d);
        }
        case Op::CrNibble: {
            const R a = UseI(inst.a, p);
            const R d = DefI(v, p);
            EmitNibble(d, a, TakeInt(p));
            return EndI(v, d);
        }
        case Op::CrFromNibble: {
            const R a = UseI(inst.a, p);
            const R d = DefI(v, p);
            EmitCrvFromNibble(d, a, TakeInt(p));
            return EndI(v, d);
        }
        case Op::CrSetBit: {
            const R a = UseI(inst.a, p);
            const R b = UseI(inst.b, p);
            const R d = DefI(v, p);
            const R t1 = TakeInt(p), t2 = TakeInt(p);
            EmitNibble(t1, a, t2);
            e_.CmpImm(false, b, 0);
            e_.Cset(false, t2, Cond::NE);
            e_.Bfi(false, t1, t2, 3 - static_cast<uint32_t>(inst.imm & 3), 1);
            EmitCrvFromNibble(d, t1, t2);
            return EndI(v, d);
        }
        case Op::CrWithSo: {
            const R a = UseI(inst.a, p);
            const R b = UseI(inst.b, p);
            const R d = DefI(v, p);
            const R t1 = TakeInt(p), t2 = TakeInt(p);
            EmitNibble(t1, a, t2);
            e_.OrrImm(false, t1, t1, 1);
            EmitCrvFromNibble(d, t1, t2);
            e_.CmpImm(false, b, 0);
            e_.Csel(true, d, d, a, Cond::NE);
            return EndI(v, d);
        }
        case Op::Select: {
            const Type t = inst.type;
            const R c = UseI(inst.a, p);
            if (t == Type::I32 || t == Type::I64) {
                const R x = UseIZ(inst.b, p);
                const R y = UseIZ(inst.c, p);
                const R d = DefI(v, p);
                e_.CmpImm(false, c, 0);
                e_.Csel(t == Type::I64, d, x, y, Cond::NE);
                return EndI(v, d);
            }
            const V x = UseV(inst.b, p);
            const V y = UseV(inst.c, p);
            const V d = DefV(v, p);
            if (t == Type::F64) {
                e_.CmpImm(false, c, 0);
                e_.Fcsel(FSize::D, d, x, y, Cond::NE);
            } else {
                const R m = TakeInt(p);
                e_.CmpImm(false, c, 0);
                e_.Csetm(true, m, Cond::NE);
                e_.DupDFromGpr(d, m);
                e_.Bsl16B(d, x, y);
            }
            return EndV(v, d);
        }
        case Op::ZExt:
        case Op::Trunc: {
            const R a = UseI(inst.a, p);
            const R d = DefI(v, p);
            e_.Mov(false, d, a);
            return EndI(v, d);
        }
        case Op::BitsToF64: {
            const R a = UseIZ(inst.a, p);
            const V d = DefV(v, p);
            e_.FmovFromGpr(FSize::D, d, a);
            return EndV(v, d);
        }
        case Op::F64ToBits: {
            const V a = UseV(inst.a, p);
            const R d = DefI(v, p);
            e_.FmovToGpr(FSize::D, d, a);
            return EndI(v, d);
        }
        default: Fail("a64: unexpected CR op"); return;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// memory

bool Compiler::ConstAddr(ValueId a, uint32_t* out) const {
    if (IsRemat(a)) {
        *out = static_cast<uint32_t>(ConstOf(a));
        return true;
    }
    const Inst& add = f_.insts[a];
    if ((add.flags & kFlagFusedAddr) && add.op == Op::Add && Loc(a).kind == LocKind::None && IsRemat(add.a) &&
        IsRemat(add.b)) {
        *out = static_cast<uint32_t>(ConstOf(add.a) + ConstOf(add.b));
        return true;
    }
    return false;
}

bool Compiler::CtxMemOffset(const Location& l, uint32_t* out) {
    if (l.kind == LocKind::StateRemat) {
        *out = RegStateOffset(static_cast<Reg>(l.slot));
        return true;
    }
    if (l.kind == LocKind::Spill) {
        *out = kSpillBase + l.slot;
        return true;
    }
    return false;
}

void Compiler::EmitLdStOffset(LS op, uint8_t rt, R base, int64_t rel, Pool& p) {
    if (e_.TryLdStOffset(op, rt, base, rel)) return;
    const R a = TakeInt(p);
    if (!e_.TryAddImm(true, a, base, rel)) {
        e_.MovImm32(a, static_cast<uint32_t>(rel));
        e_.AddReg(true, a, base, a);
    }
    e_.LdSt(op, rt, a, 0);
}

void Compiler::ScanBlockFusions(BlockId b) {
    const auto& binsts = f_.blocks[b].insts;
    const size_t n = binsts.size();
    for (size_t i = 0; i < n; ++i) {
        const ValueId v = binsts[i];
        const Inst& in = f_.insts[v];
        const bool isPack64 = in.op == Op::PsqPackF64 || in.op == Op::F64ToBits;
        const bool isD2S = in.op == Op::DoubleToSingle && (in.flags & kFlagNoSnan);
        if (!isPack64 && !isD2S) continue;
        if (v >= useCount_.size() || useCount_[v] != 1) continue;
        if (Loc(v).kind == LocKind::StateRemat) continue;
        const ValueId x = in.a;
        if (IsRemat(x)) continue;
        const Op wantStore = isPack64 ? Op::Store64 : Op::Store32;
        const bool needsFpcr = in.op == Op::PsqPackF64 || isD2S;
        const Location& lx = Loc(x);
        uint32_t xOff = 0;
        const bool xMem = CtxMemOffset(lx, &xOff);
        const uint32_t xBytes = TypeOf(x) == Type::V128 ? 16 : 8;
        for (size_t j = i + 1; j < n; ++j) {
            const ValueId u = binsts[j];
            const Inst& uin = f_.insts[u];
            if (uin.op == wantStore && uin.b == v && uin.a != v) {
                if (!IsGuardedStore(uin) && PipeStore(uin.a)) break;
                fusedStoreVal_[u] = v;
                skipDef_[v] = 1;
                break;
            }
            const uint8_t ufl = GetOpInfo(uin.op).flags;
            const bool isCallOrBarrier =
                (ufl & (kOpBarrier | kOpTerminator)) != 0 || (uin.flags & kFlagBarrier) != 0 ||
                uin.op == Op::Call || uin.op == Op::CallIndirect || uin.op == Op::CallHelper ||
                uin.op == Op::Interp || uin.op == Op::SyncFpEnv;
            if (needsFpcr) {
                if (isCallOrBarrier || (uin.op == Op::StoreReg && uin.imm == static_cast<uint64_t>(Reg::Fpscr))) break;
            }
            if (lx.kind == LocKind::Vec) {
                if (isCallOrBarrier) break;
                // AArch64 kStubStore* preserves v0..v27, except a fused PsqPackF64 slow path calls PoyoThunkPsqPackF64
                // via CallC (which only saves liveAcross[store]), so never let a Vec source span across PsqPackF64
                // or any non-store CallsHost op (nor let PsqPackF64 itself span across another store).
                if (uin.op == Op::PsqPackF64) break;
                if (CallsHost(uin) && (in.op == Op::PsqPackF64 || !IsStoreOp(uin.op))) break;
                if (Loc(u).kind == LocKind::Vec && Loc(u).reg == lx.reg) break;
            } else if (xMem) {
                if (lx.kind == LocKind::StateRemat && isCallOrBarrier) break;
                if (uin.op == Op::StoreReg && lx.kind == LocKind::StateRemat) {
                    const Reg r = static_cast<Reg>(uin.imm);
                    const uint32_t rOff = RegStateOffset(r);
                    const uint32_t rBytes = RegStateSize(r);
                    if (rOff < xOff + xBytes && xOff < rOff + rBytes) break;
                }
                const Location& lu = Loc(u);
                uint32_t uOff = 0;
                if (lu.kind == lx.kind && CtxMemOffset(lu, &uOff)) {
                    const uint32_t uBytes = TypeOf(u) == Type::V128 ? 16 : 8;
                    if (uOff < xOff + xBytes && xOff < uOff + uBytes) break;
                }
            }
        }
    }
}

bool Compiler::TryEmitFusedLoadFp(ValueId loadV, ValueId fpV) {
    const Inst& lin = f_.insts[loadV];
    const Inst& fin = f_.insts[fpV];
    const bool ok64 = lin.op == Op::Load64 && (fin.op == Op::PsqUnpackF64 || fin.op == Op::BitsToF64);
    const bool ok32 = lin.op == Op::Load32 && fin.op == Op::SingleToDouble && (fin.flags & kFlagNoSnan);
    if (!ok64 && !ok32) return false;
    if (fin.a != loadV) return false;
    Pool p;
    const V d = DefV(fpV, p);
    const LS ls = ok64 ? LS::LDR_D : LS::LDR_S;
    if (IsGuardedLoad(lin)) {
        Pool q = p;
        const R tok = UseI(lin.a, q);
        EmitLdStOffset(ls, d, tok, static_cast<int64_t>(lin.imm), q);
    } else {
        Pool q = p;
        const R canon = TakeInt(q);
        uint32_t caddr = 0;
        if (ConstAddr(lin.a, &caddr)) {
            e_.MovImm32(canon, caddr & kCanonMask);
        } else {
            Pool r = q;
            Addr(canon, lin.a, r);
            e_.AndImm(false, canon, canon, kCanonMask);
        }
        e_.LdStReg(ls, d, kMem, canon);
    }
    if (fin.op == Op::PsqUnpackF64) {
        e_.Rev32_8B(d, d);
        e_.Fcvtl2D(d, d);
    } else if (fin.op == Op::BitsToF64) {
        e_.Rev64_8B(d, d);
    } else {
        e_.Rev32_8B(d, d);
        e_.FcvtDS(d, d);
    }
    EndV(fpV, d);
    return true;
}

void Compiler::WriteFusedStore(ValueId fusedV, bool guarded, R baseOrCanon, int64_t rel, Label slow, Pool& p) {
    const Inst& fin = f_.insts[fusedV];
    Pool q = p;
    const V src = UseV(fin.a, q);
    const V tv = TakeVec(q);
    LS ls;
    if (fin.op == Op::F64ToBits) {
        e_.Rev64_8B(tv, src);
        ls = LS::STR_D;
    } else if (fin.op == Op::DoubleToSingle) {
        e_.FcvtSD(tv, src);
        e_.Rev32_8B(tv, tv);
        ls = LS::STR_S;
    } else {  // PsqPackF64
        const R t1 = TakeInt(q), t2 = TakeInt(q);
        e_.Fcvtn2S(tv, src);
        CheckSinglePair(tv, t1, t2, slow);
        e_.Rev32_8B(tv, tv);
        ls = LS::STR_D;
    }
    if (guarded)
        EmitLdStOffset(ls, tv, baseOrCanon, rel, q);
    else
        e_.LdStReg(ls, tv, kMem, baseOrCanon);
}

void Compiler::EmitLoad(ValueId v, const Inst& inst) {
    Pool p;
    const R d = DefI(v, p);
    uint32_t caddr = 0;
    if (ConstAddr(inst.a, &caddr)) {
        e_.MovImm32(d, caddr & kCanonMask);
    } else {
        Addr(d, inst.a, p);
        e_.AndImm(false, d, d, kCanonMask);
    }
    switch (inst.op) {
        case Op::Load8: e_.LdStReg(LS::LDRB, d, kMem, d); break;
        case Op::Load16:
            e_.LdStReg(LS::LDRH, d, kMem, d);
            e_.Rev16(false, d, d);
            break;
        case Op::Load16S:
            e_.LdStReg(LS::LDRH, d, kMem, d);
            e_.Rev16(false, d, d);
            e_.Sxth(false, d, d);
            break;
        case Op::Load32:
            e_.LdStReg(LS::LDR_W, d, kMem, d);
            e_.Rev(false, d, d);
            break;
        case Op::Load64:
            e_.LdStReg(LS::LDR_X, d, kMem, d);
            e_.Rev(true, d, d);
            break;
        case Op::LoadRev16: e_.LdStReg(LS::LDRH, d, kMem, d); break;
        case Op::LoadRev32: e_.LdStReg(LS::LDR_W, d, kMem, d); break;
        case Op::LoadRev64: e_.LdStReg(LS::LDR_X, d, kMem, d); break;
        default: Fail("a64: unexpected load"); break;
    }
    EndI(v, d);
}

void Compiler::EmitLoadFrom(Op op, R d, R base, int64_t rel, Pool& p) {
    LS ls;
    switch (op) {
        case Op::Load8: ls = LS::LDRB; break;
        case Op::Load16: case Op::Load16S: case Op::LoadRev16: ls = LS::LDRH; break;
        case Op::Load32: case Op::LoadRev32: ls = LS::LDR_W; break;
        case Op::Load64: case Op::LoadRev64: ls = LS::LDR_X; break;
        default: Fail("a64: EmitLoadFrom"); return;
    }
    if (!e_.TryLdStOffset(ls, d, base, rel)) {
        const R a = TakeInt(p);
        if (rel >= 0 && rel <= 0xFFF) {
            e_.AddImm(true, a, base, static_cast<uint32_t>(rel));
        } else {
            e_.MovImm32(a, static_cast<uint32_t>(rel));
            e_.AddReg(true, a, base, a);
        }
        e_.LdSt(ls, d, a, 0);
    }
    switch (op) {
        case Op::Load16: e_.Rev16(false, d, d); break;
        case Op::Load16S:
            e_.Rev16(false, d, d);
            e_.Sxth(false, d, d);
            break;
        case Op::Load32: e_.Rev(false, d, d); break;
        case Op::Load64: e_.Rev(true, d, d); break;
        default: break;
    }
}

void Compiler::EmitLoadGuard(ValueId v, const Inst& inst) {
    // GuestMemory maps a 64 KiB read-only mirror of MEM1[0..64 KiB) at kMem + 1 GiB, so LoadGuard is branchless.
    Pool p;
    const uint32_t lo = static_cast<uint32_t>(GuardLo(inst));
    const R d = DefI(v, p);
    if (IsRemat(inst.a)) {
        const uint32_t c = (static_cast<uint32_t>(ConstOf(inst.a)) + lo) & kCanonMask;
        const R t = TakeInt(p);
        e_.MovImm32(t, c);
        e_.AddReg(true, d, kMem, t);
        EndI(v, d);
        return;
    }
    {
        Pool q = p;
        const R rb = UseI(inst.a, q);
        if (!e_.TryAddImm(false, d, rb, static_cast<int32_t>(lo))) {
            const R t = TakeInt(q);
            e_.MovImm32(t, lo);
            e_.AddReg(false, d, rb, t);
        }
        e_.AndImm(false, d, d, kCanonMask);
    }
    e_.AddReg(true, d, kMem, d);
    EndI(v, d);
}

void Compiler::EmitGLoad(ValueId v, const Inst& inst) {
    Pool p;
    const R tok = UseI(inst.a, p);
    const R d = DefI(v, p);
    EmitLoadFrom(inst.op, d, tok, static_cast<int64_t>(inst.imm), p);
    EndI(v, d);
}

uint32_t StoreSize(Op op) { return ir::StoreBytes(op); }  // Store* and GStore*

// Store fast path, for a naturally aligned store (inside one 64-byte block and one page) to a page whose policy byte
// is 0: canonical address, alignment and policy tests, byte-swapped store, one dirty mark. Anything else goes to the
// shared store stub (kStubStore*: the complete store, bus.h BusWriteBytes).
bool Compiler::PipeStore(ValueId a) const {
    if (!env_.gatherPipe) return false;
    uint32_t c = 0;
    return ConstAddr(a, &c) && backend::IsGatherPipeStore(env_.gatherPipe, c);
}

void Compiler::EmitPipeAppend(R val, uint32_t size, bool swap, Label slow, Pool& p) {
    constexpr uint32_t kOffCursor = abi::ScratchOffset(abi::kSlotPipeCursor);
    constexpr uint32_t kOffLimit = abi::ScratchOffset(abi::kSlotPipeLimit);
    const R cur = TakeInt(p), t = TakeInt(p);
    e_.LdSt(LS::LDR_X, cur, kCtx, kOffCursor);
    e_.LdSt(LS::LDR_X, t, kCtx, kOffLimit);
    e_.CmpReg(true, cur, t);
    JCond(Cond::HI, slow);  // cursor > limit: fewer than 8 bytes left (or no buffer)
    R w = val;
    if (swap && size > 1 && val != ZR) {
        w = t;
        if (size == 2)
            e_.Rev16(false, w, val);
        else
            e_.Rev(size == 8, w, val);
    }
    e_.LdSt(size == 1 ? LS::STRB : size == 2 ? LS::STRH : size == 4 ? LS::STR_W : LS::STR_X, w, cur, 0);
    e_.AddImm(true, cur, cur, size);
    e_.LdSt(LS::STR_X, cur, kCtx, kOffCursor);
}

void Compiler::EmitStore(ValueId v, const Inst& inst) {
    Pool p;
    const uint32_t size = StoreSize(inst.op);
    const ValueId fusedV = v < fusedStoreVal_.size() ? fusedStoreVal_[v] : kNoValue;
    if (fusedV == kNoValue && PipeStore(inst.a)) {
        const R b = UseIZ(inst.b, p);
        const Label done = e_.NewLabel();
        EmitPipeAppend(b, size, inst.op != Op::StoreRev16 && inst.op != Op::StoreRev32 && inst.op != Op::StoreRev64,
                       NewCold(ColdKind::SlowStore, v, done), p);
        e_.Bind(done);
        return;
    }
    const R b = fusedV == kNoValue ? UseIZ(inst.b, p) : ZR;
    const R canon = TakeInt(p);
    const Label done = e_.NewLabel();
    const Label slow = NewCold(ColdKind::SlowStore, v, done);
    uint32_t caddr = 0;
    const bool isConst = ConstAddr(inst.a, &caddr);
    const R t = TakeInt(p);
    if (isConst) {
        const uint32_t c = caddr & kCanonMask;
        const bool aligned = size == 8 ? (c & 63u) <= 56u : (c & (size - 1)) == 0;
        if (!aligned) {
            BLabel(slow);
            e_.Bind(done);
            return;
        }
        e_.MovImm32(canon, c);
        e_.MovImm32(t, c >> layout::kPolicyShift);
        e_.LdStReg(LS::LDRB, t, kPol, t);
        JCbnz(false, t, slow);
    } else {
        {
            Pool q = p;  // the address operands' scratch registers are free again once canon holds the address
            Addr(canon, inst.a, q);
        }
        e_.AndImm(false, canon, canon, kCanonMask);
        if (size == 8) {
            // 4B-aligned Store64 stays inside one 64B dirty line whenever (canon & 63) <= 56.
            e_.AndImm(false, t, canon, 63);
            e_.CmpImm(false, t, 56);
            JCond(Cond::HI, slow);
        } else if (size > 1) {
            e_.TstImm(false, canon, size - 1);
            JCond(Cond::NE, slow);
        }
        e_.LsrImm(false, t, canon, layout::kPolicyShift);
        e_.LdStReg(LS::LDRB, t, kPol, t);
        JCbnz(false, t, slow);
    }
    if (fusedV != kNoValue) {
        // Reserve `canon` only; `t` is free inside WriteFusedStore.
        Pool q;
        q.i = 1;  // canon is kIntScratch[0] when fusedV != kNoValue
        WriteFusedStore(fusedV, false, canon, 0, slow, q);
    } else {
        switch (inst.op) {
            case Op::Store8: e_.LdStReg(LS::STRB, b, kMem, canon); break;
            case Op::Store16:
                if (b == ZR) {
                    e_.LdStReg(LS::STRH, ZR, kMem, canon);
                } else {
                    e_.Rev16(false, t, b);
                    e_.LdStReg(LS::STRH, t, kMem, canon);
                }
                break;
            case Op::Store32:
                if (b == ZR) {
                    e_.LdStReg(LS::STR_W, ZR, kMem, canon);
                } else {
                    e_.Rev(false, t, b);
                    e_.LdStReg(LS::STR_W, t, kMem, canon);
                }
                break;
            case Op::Store64:
                if (b == ZR) {
                    e_.LdStReg(LS::STR_X, ZR, kMem, canon);
                } else {
                    e_.Rev(true, t, b);
                    e_.LdStReg(LS::STR_X, t, kMem, canon);
                }
                break;
            case Op::StoreRev16: e_.LdStReg(LS::STRH, b, kMem, canon); break;
            case Op::StoreRev32: e_.LdStReg(LS::STR_W, b, kMem, canon); break;
            case Op::StoreRev64: e_.LdStReg(LS::STR_X, b, kMem, canon); break;
            default: Fail("a64: unexpected store"); break;
        }
    }
    const R one = TakeInt(p);
    e_.Movz(false, one, 1);
    e_.LsrImm(false, t, canon, layout::kDirtyShift);
    e_.LdStReg(LS::STRB, one, kDirty, t);
    e_.Bind(done);
}

void Compiler::EmitDcbz(ValueId v, const Inst& inst) {
    Pool p;
    const R canon = TakeInt(p), t = TakeInt(p);
    const Label done = e_.NewLabel();
    const Label slow = NewCold(ColdKind::PsqThunk, v, done);
    uint32_t caddr = 0;
    if (ConstAddr(inst.a, &caddr)) {
        const uint32_t c = caddr & 0x3FFFFFE0u;
        e_.MovImm32(canon, c);
        e_.MovImm32(t, c >> layout::kPolicyShift);
    } else {
        {
            Pool q = p;
            Addr(canon, inst.a, q);
        }
        e_.AndImm(false, canon, canon, 0x3FFFFFE0u);
        e_.LsrImm(false, t, canon, layout::kPolicyShift);
    }
    e_.LdStReg(LS::LDRB, t, kPol, t);
    JCbnz(false, t, slow);
    e_.AddReg(true, t, kMem, canon);
    e_.LdStPair(LSP::STP_X, ZR, ZR, t, 0);
    e_.LdStPair(LSP::STP_X, ZR, ZR, t, 16);
    e_.Movz(false, t, 1);
    e_.LsrImm(false, canon, canon, layout::kDirtyShift);
    e_.LdStReg(LS::STRB, t, kDirty, canon);
    e_.Bind(done);
}

void Compiler::EmitInvalidate(ValueId v, const Inst& inst) {
    static_assert(layout::kPolicyCode == (1u << 1));
    Pool p;
    const R t = TakeInt(p);
    const Label done = e_.NewLabel();
    const Label slow = NewCold(ColdKind::PsqThunk, v, done);
    uint32_t caddr = 0;
    if (ConstAddr(inst.a, &caddr)) {
        e_.MovImm32(t, (caddr & kCanonMask) >> layout::kPolicyShift);
    } else {
        {
            Pool q = p;
            Addr(t, inst.a, q);
        }
        e_.AndImm(false, t, t, kCanonMask);
        e_.LsrImm(false, t, t, layout::kPolicyShift);
    }
    e_.LdStReg(LS::LDRB, t, kPol, t);
    JTbnz(t, 1, slow);
    e_.Bind(done);
}

// Grouped stores (ir.h StoreGuard / GStore*). The token is the host address of the range's first byte when the whole
// range may take the fast path (no wrap at the window's end, both pages' policy bytes 0; the range's dirty bytes are
// set here), else bit 63 set over the guest address of the first byte (every member then takes the complete store,
// EmitSlowStoreCall). A member is then `tbnz token, #63, slow; store [token, #offset]`.
void Compiler::EmitStoreGuard(ValueId v, const Inst& inst) {
    Pool p;
    const uint32_t span = GuardSpan(inst);
    const uint32_t lo = static_cast<uint32_t>(GuardLo(inst));
    const R d = DefI(v, p);
    const Label done = e_.NewLabel();
    const Label fail = NewCold(ColdKind::GuardFail, v, done, 0, d);
    const R first = TakeInt(p), last = TakeInt(p), t = TakeInt(p);
    const uint32_t m = (span + 63) / 64;  // dirty bytes from first >> 6 that all lie in the range's blocks
    if (IsRemat(inst.a)) {
        const uint32_t c = (static_cast<uint32_t>(ConstOf(inst.a)) + lo) & kCanonMask;
        if (uint64_t{c} + span - 1 > kCanonMask) {
            BLabel(fail);
            e_.Bind(done);
            EndI(v, d);
            return;
        }
        const uint32_t lastC = c + span - 1;
        const uint32_t p0 = c >> layout::kPolicyShift, p1 = lastC >> layout::kPolicyShift;
        e_.MovImm32(t, p0);
        e_.LdStReg(LS::LDRB, t, kPol, t);
        if (p0 != p1) {
            e_.MovImm32(last, p1);
            e_.LdStReg(LS::LDRB, last, kPol, last);
            e_.OrrReg(false, t, t, last);
        }
        JCbnz(false, t, fail);
        const uint32_t d0 = c >> layout::kDirtyShift, d1 = lastC >> layout::kDirtyShift;
        if (d0 == d1) {
            e_.Movz(false, last, 1);
            e_.MovImm32(t, d0);
            e_.LdStReg(LS::STRB, last, kDirty, t);
        } else {
            e_.MovImm32(last, m == 1 ? 1u : m == 2 || m == 3 ? 0x0101u : 0x01010101u);
            e_.MovImm32(t, d0);
            e_.AddReg(true, t, kDirty, t);
            switch (m) {
                case 1: e_.LdSt(LS::STRB, last, t, 0); break;
                case 2: e_.LdStUnscaled(LS::STRH, last, t, 0); break;
                case 3:
                    e_.LdStUnscaled(LS::STRH, last, t, 0);
                    e_.LdStUnscaled(LS::STRH, last, t, 1);
                    break;
                case 4: e_.LdStUnscaled(LS::STR_W, last, t, 0); break;
                default:
                    e_.LdStUnscaled(LS::STR_W, last, t, 0);
                    e_.LdStUnscaled(LS::STR_W, last, t, static_cast<int32_t>(m - 4));
                    break;
            }
            e_.MovImm32(t, d1);
            e_.LdStReg(LS::STRB, last, kDirty, t);
        }
        e_.MovImm32(first, c);
        e_.AddReg(true, d, kMem, first);
        e_.Bind(done);
        EndI(v, d);
        return;
    }
    {
        Pool q = p;
        const R rb = UseI(inst.a, q);
        if (!e_.TryAddImm(false, first, rb, static_cast<int32_t>(lo))) {
            e_.MovImm32(first, lo);
            e_.AddReg(false, first, rb, first);
        }
        e_.AndImm(false, first, first, kCanonMask);
    }
    e_.AddImm(false, last, first, span - 1);
    JTbnz(last, 30, fail);  // past the window's end (first <= kCanonMask, span <= 512)
    e_.LsrImm(false, t, first, layout::kPolicyShift);
    e_.LdStReg(LS::LDRB, t, kPol, t);
    {
        Pool q = p;
        const R t2 = TakeInt(q);
        e_.LsrImm(false, t2, last, layout::kPolicyShift);
        e_.LdStReg(LS::LDRB, t2, kPol, t2);
        e_.OrrReg(false, t, t, t2);
    }
    JCbnz(false, t, fail);
    {
        Pool q = p;
        const R ones = TakeInt(q);
        e_.MovImm32(ones, m == 1 ? 1u : m == 2 || m == 3 ? 0x0101u : 0x01010101u);
        e_.LsrImm(false, t, first, layout::kDirtyShift);
        e_.AddReg(true, t, kDirty, t);
        switch (m) {
            case 1: e_.LdSt(LS::STRB, ones, t, 0); break;
            case 2: e_.LdStUnscaled(LS::STRH, ones, t, 0); break;
            case 3:
                e_.LdStUnscaled(LS::STRH, ones, t, 0);
                e_.LdStUnscaled(LS::STRH, ones, t, 1);
                break;
            case 4: e_.LdStUnscaled(LS::STR_W, ones, t, 0); break;
            default:
                e_.LdStUnscaled(LS::STR_W, ones, t, 0);
                e_.LdStUnscaled(LS::STR_W, ones, t, static_cast<int32_t>(m - 4));
                break;
        }
        if (span > 1) {
            e_.LsrImm(false, last, last, layout::kDirtyShift);
            e_.LdStReg(LS::STRB, ones, kDirty, last);
        }
    }
    e_.AddReg(true, d, kMem, first);
    e_.Bind(done);
    EndI(v, d);
}

void Compiler::EmitGStore(ValueId v, const Inst& inst) {
    Pool p;
    const uint32_t size = StoreSize(inst.op);
    const int64_t rel = static_cast<int64_t>(inst.imm);
    const ValueId fusedV = v < fusedStoreVal_.size() ? fusedStoreVal_[v] : kNoValue;
    const R tok = UseI(inst.a, p);
    const Label done = e_.NewLabel();
    const Label slow = NewCold(ColdKind::SlowStore, v, done);
    JTbnz(tok, 63, slow);
    if (fusedV != kNoValue) {
        WriteFusedStore(fusedV, true, tok, rel, slow, p);
        e_.Bind(done);
        return;
    }
    const R b = UseIZ(inst.b, p);
    R val = b;
    if (b != ZR) {
        switch (inst.op) {
            case Op::Store16: val = TakeInt(p); e_.Rev16(false, val, b); break;
            case Op::Store32: val = TakeInt(p); e_.Rev(false, val, b); break;
            case Op::Store64: val = TakeInt(p); e_.Rev(true, val, b); break;
            default: break;
        }
    }
    const LS op = size == 1 ? LS::STRB : size == 2 ? LS::STRH : size == 4 ? LS::STR_W : LS::STR_X;
    EmitLdStOffset(op, val, tok, rel, p);
    e_.Bind(done);
}

void Compiler::EmitGStoreRun(ValueId tokV, const ValueId* run, uint32_t len) {
    const R tok = Loc(tokV).reg;
    const Label done = e_.NewLabel();
    const uint32_t runIdx = static_cast<uint32_t>(coldRuns_.size());
    coldRuns_.emplace_back(run, run + len);
    const Label slow = NewCold(ColdKind::SlowGStoreRun, tokV, done, runIdx);
    JTbnz(tok, 63, slow);
    auto fusedOf = [&](ValueId sv) -> ValueId {
        return sv < fusedStoreVal_.size() ? fusedStoreVal_[sv] : kNoValue;
    };
    for (uint32_t k = 0; k < len; ++k) {
        const ValueId v = run[k];
        const Inst& inst = f_.insts[v];
        const ValueId fv = fusedOf(v);
        // NEON 16-byte contiguous Store32 batch from State::gpr / Spill (_savegpr / stmw): LDR Q + REV32.16B + STR Q.
        if (fv == kNoValue && inst.op == Op::Store32 && k + 4 <= len) {
            uint32_t off0 = 0;
            if (CtxMemOffset(Loc(inst.b), &off0)) {
                const int64_t rel0 = static_cast<int64_t>(inst.imm);
                bool ok = true;
                for (uint32_t j = 1; j < 4; ++j) {
                    const ValueId vj = run[k + j];
                    const Inst& ij = f_.insts[vj];
                    uint32_t offj = 0;
                    if (ij.op != Op::Store32 || fusedOf(vj) != kNoValue ||
                        static_cast<int64_t>(ij.imm) != rel0 + 4 * j || !CtxMemOffset(Loc(ij.b), &offj) ||
                        offj != off0 + 4 * j) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    Pool p;
                    const V tv = TakeVec(p);
                    EmitLdStOffset(LS::LDR_Q, tv, kCtx, off0, p);
                    e_.Rev32_16B(tv, tv);
                    EmitLdStOffset(LS::STR_Q, tv, tok, rel0, p);
                    k += 3;
                    continue;
                }
            }
        }
        if (fv != kNoValue) {
            Pool p;
            const Label itemDone = e_.NewLabel();
            // PsqPackF64 CheckSinglePair failure takes its own SlowStore so earlier stores in the run are not repeated.
            const Label itemSlow = f_.insts[fv].op == Op::PsqPackF64 ? NewCold(ColdKind::SlowStore, v, itemDone) : Label{};
            WriteFusedStore(fv, true, tok, static_cast<int64_t>(inst.imm), itemSlow, p);
            if (itemSlow.valid()) e_.Bind(itemDone);
            continue;
        }
        // Pair adjacent aligned 32-bit or 64-bit stores into one STP.
        if (k + 1 < len && fusedOf(run[k + 1]) == kNoValue) {
            const Inst& inst2 = f_.insts[run[k + 1]];
            const bool pair32 = (inst.op == Op::Store32 || inst.op == Op::StoreRev32) &&
                                (inst2.op == Op::Store32 || inst2.op == Op::StoreRev32) &&
                                inst2.imm == inst.imm + 4 && (inst.imm & 3) == 0 && inst.imm <= 252;
            const bool pair64 = (inst.op == Op::Store64 || inst.op == Op::StoreRev64) &&
                                (inst2.op == Op::Store64 || inst2.op == Op::StoreRev64) &&
                                inst2.imm == inst.imm + 8 && (inst.imm & 7) == 0 && inst.imm <= 504;
            if (pair32 || pair64) {
                Pool p;
                const R b0 = UseIZ(inst.b, p);
                R v0 = b0;
                if (b0 != ZR && (inst.op == Op::Store32 || inst.op == Op::Store64)) {
                    v0 = TakeInt(p);
                    e_.Rev(pair64, v0, b0);
                }
                const R b1 = UseIZ(inst2.b, p);
                R v1 = b1;
                if (b1 != ZR && (inst2.op == Op::Store32 || inst2.op == Op::Store64)) {
                    v1 = TakeInt(p);
                    e_.Rev(pair64, v1, b1);
                }
                e_.LdStPair(pair32 ? LSP::STP_W : LSP::STP_X, v0, v1, tok, static_cast<int32_t>(inst.imm));
                ++k;
                continue;
            }
        }
        Pool p;
        const uint32_t size = StoreSize(inst.op);
        const int64_t rel = static_cast<int64_t>(inst.imm);
        const R b = UseIZ(inst.b, p);
        R val = b;
        if (b != ZR) {
            switch (inst.op) {
                case Op::Store16: val = TakeInt(p); e_.Rev16(false, val, b); break;
                case Op::Store32: val = TakeInt(p); e_.Rev(false, val, b); break;
                case Op::Store64: val = TakeInt(p); e_.Rev(true, val, b); break;
                default: break;
            }
        }
        const LS op = size == 1 ? LS::STRB : size == 2 ? LS::STRH : size == 4 ? LS::STR_W : LS::STR_X;
        EmitLdStOffset(op, val, tok, rel, p);
    }
    e_.Bind(done);
}

// The store's general case: w16 = address, x17 = value in host order (sthbrx / stwbrx: swapped), bl the shared stub.
void Compiler::EmitSlowStoreCall(ValueId v) {
    const Inst& inst = f_.insts[v];
    const uint32_t size = StoreSize(inst.op);
    const ValueId fusedV = v < fusedStoreVal_.size() ? fusedStoreVal_[v] : kNoValue;
    Pool p;
    const R addr = TakeInt(p), val = TakeInt(p);
    if (addr != 16 || val != 17) Fail("a64: store helper registers");
    {
        Pool q = p;
        if (IsGuardedStore(inst))  // the token's low half is the guest address of the guard's first byte
            e_.AddImm(false, addr, UseI(inst.a, q), static_cast<uint32_t>(inst.imm));
        else
            Addr(addr, inst.a, q);
    }
    if (fusedV != kNoValue) {
        const Inst& fin = f_.insts[fusedV];
        if (fin.op == Op::PsqPackF64) {
            e_.LdSt(LS::STR_W, addr, kCtx, kThunkArea + 48);
            {
                Pool q = p;
                const V r = UseV(fin.a, q);
                e_.LdSt(LS::STR_Q, r, kCtx, kThunkArea);
            }
            IArg args[1];
            args[0].kind = IArg::CtxOff;
            args[0].imm = kThunkArea;
            CallC(v, FnAddr(&PoyoThunkPsqPackF64), args, 1, nullptr, 0, Res::I64, val, p);
            e_.LdSt(LS::LDR_W, addr, kCtx, kThunkArea + 48);
        } else if (fin.op == Op::F64ToBits) {
            Pool q = p;
            e_.FmovToGpr(FSize::D, val, UseV(fin.a, q));
        } else {  // DoubleToSingle (kFlagNoSnan)
            Pool q = p;
            const V tv = TakeVec(q);
            e_.FcvtSD(tv, UseV(fin.a, q));
            e_.FmovToGpr(FSize::S, val, tv);
        }
    } else {
        Pool q = p;
        const R b = UseI(inst.b, q);
        if (inst.op == Op::StoreRev16)
            e_.Rev16(false, val, b);
        else if (inst.op == Op::StoreRev32)
            e_.Rev(false, val, b);
        else if (inst.op == Op::StoreRev64)
            e_.Rev(true, val, b);
        else
            e_.Mov(size == 8, val, b);
    }
    const HelperStub stub = size == 1 ? kStubStore1 : size == 2 ? kStubStore2 : size == 4 ? kStubStore4 : kStubStore8;
    BlStub(stub);
}

// ---------------------------------------------------------------------------------------------------------------
// floating point

// The thunk of a natively compiled FP op (its cold path), result into dst.
void Compiler::EmitFpThunkCall(ValueId v, uint8_t dst, Pool& p) {
    const Inst& inst = f_.insts[v];
    if (inst.op == Op::SingleToDouble) {
        IArg args[1];
        args[0].kind = IArg::Value;
        args[0].v = inst.a;
        CallC(v, FnAddr(&PoyoThunkSingleToDouble), args, 1, nullptr, 0, Res::F64, dst, p);
        return;
    }
    if (inst.op == Op::DoubleToSingle) {
        const ValueId ops[1] = {inst.a};
        CallC(v, FnAddr(&PoyoThunkDoubleToSingle), nullptr, 0, ops, 1, Res::I32, dst, p);
        return;
    }
    if (inst.op == Op::PsqPackF64 || inst.op == Op::PsqPackF32) {
        {
            Pool q = p;
            const V r = UseV(inst.a, q);
            e_.LdSt(LS::STR_Q, r, kCtx, kThunkArea);
        }
        IArg args[1];
        args[0].kind = IArg::CtxOff;
        args[0].imm = kThunkArea;
        if (inst.op == Op::PsqPackF64)
            CallC(v, FnAddr(&PoyoThunkPsqPackF64), args, 1, nullptr, 0, Res::I64, dst, p);
        else
            CallC(v, FnAddr(&PoyoThunkPsqPackF32), args, 1, nullptr, 0, Res::I32, dst, p);
        return;
    }
    ValueId ops[3];
    const uint32_t n = ValueOperands(inst, ops);
    if (const backend::PairThunk pfn = backend::PairThunkFor(inst.op)) {
        for (uint32_t k = 0; k < n; ++k) {
            Pool q = p;
            const V r = UseV(ops[k], q);
            e_.LdSt(LS::STR_Q, r, kCtx, kThunkArea + 16 * k);
        }
        IArg args[4];
        for (uint32_t k = 0; k < 4; ++k) {
            args[k].kind = IArg::CtxOff;
            args[k].imm = kThunkArea + (k == 0 ? 48 : 16 * (k - 1));
        }
        CallC(v, FnAddr(pfn), args, 4, nullptr, 0, Res::Pair, dst, p);
        return;
    }
    const backend::F64Thunk fn = backend::F64ThunkFor(inst.op);
    CallC(v, FnAddr(fn), nullptr, 0, ops, n, Res::F64, dst, p);
}

// x = Force25BitJit(x) (fp_internal.h): the double's bits rounded half away at bit 27.
void Compiler::Force25(R x, R tmp) {
    e_.AndImm(true, tmp, x, 0x8000000u);
    e_.AndImm(true, x, x, 0xFFFFFFFFF8000000ull);
    e_.AddReg(true, x, x, tmp);
}

void Compiler::EmitConstAddr(R d, uint32_t constOff) {
    out_.patches.push_back(Patch{Patch::Adrp, e_.Pos(), env_.stubs.constData + constOff, inCold_});
    e_.Adrp(d, 0);
    e_.AddImm(true, d, d, 0);
}

void Compiler::Force25Vec(V dst, V src, R tmpR, V tmpV) {
    EmitConstAddr(tmpR, kConstBit27);
    e_.LdSt(LS::LDR_Q, tmpV, tmpR, 0);
    e_.Add2D(dst, src, tmpV);
    e_.LdSt(LS::LDR_Q, tmpV, tmpR, kConstMaskF0 - kConstBit27);
    e_.And16B(dst, dst, tmpV);
}

void Compiler::CheckSinglePair(V s, R x, R y, Label slow) {
    e_.FmovToGpr(FSize::D, x, s);  // both singles
    e_.LslImm(false, y, x, 1);
    e_.SubImm(false, y, y, 1);
    e_.TstImm(false, y, 0xFF000000u);
    JCond(Cond::EQ, slow);
    e_.LsrImm(true, y, x, 32);
    e_.LslImm(false, y, y, 1);
    e_.SubImm(false, y, y, 1);
    e_.TstImm(false, y, 0xFF000000u);
    JCond(Cond::EQ, slow);
}

// Paired-single arithmetic ops: per lane the scalar single semantics:
//   - 2D operation (or scalar sum + merge for PsSum0/1; FMA for PsMadd*/PsMadds0/1)
//   - NaN check on both lanes (plus single-precision tie check for FMA ops)
//   - optional negation (for PsNmadd/PsNmsub, BEFORE rounding to single)
//   - FCVTN (guest rounding), both singles checked for tiny/smallest-normal, FCVTL.
void Compiler::EmitNativePair(ValueId v, const Inst& inst) {
    Pool p;
    const Op op = inst.op;
    const V d = DefV(v, p);
    const R x = TakeInt(p), y = TakeInt(p);
    const Label done = e_.NewLabel();
    const Label slow = NewCold(ColdKind::FpSlow, v, done, 0, d);
    bool isFma = false;
    bool negate = false;
    switch (op) {
        case Op::PsAdd: case Op::PsSub: case Op::PsDiv: {
            Pool q = p;
            const V a = UseV(inst.a, q);
            const V b = UseV(inst.b, q);
            if (op == Op::PsAdd) e_.Fadd2D(d, a, b);
            else if (op == Op::PsSub) e_.Fsub2D(d, a, b);
            else e_.Fdiv2D(d, a, b);
            break;
        }
        case Op::PsMul:
        case Op::PsMuls0:
        case Op::PsMuls1: {
            const uint8_t lanes = op == Op::PsMuls0 ? 1 : op == Op::PsMuls1 ? 2 : 3;
            const bool exact = SingleLane(inst.b, lanes);
            if (op == Op::PsMul && exact) {
                Pool q = p;
                const V a = UseV(inst.a, q);
                const V b = UseV(inst.b, q);
                e_.Fmul2D(d, a, b);
                break;
            }
            Pool r = p;
            const V t = TakeVec(r);
            {
                Pool q = r;
                const V b = UseV(inst.b, q);
                if (op == Op::PsMuls0) e_.DupD(t, b, 0);
                else if (op == Op::PsMuls1) e_.DupD(t, b, 1);
                if (!exact) {
                    const V tmpV = TakeVec(q);
                    Force25Vec(t, op == Op::PsMul ? b : t, x, tmpV);
                }
            }
            {
                Pool q = r;
                const V a = UseV(inst.a, q);
                e_.Fmul2D(d, a, t);
            }
            break;
        }
        case Op::PsSum0:
        case Op::PsSum1: {
            {
                Pool q = p;
                const V a = UseV(inst.a, q);
                const V c1 = UseVLane1(inst.c, q);
                e_.Fadd(FSize::D, d, a, c1);
            }
            {
                Pool q = p;
                const V b = UseV(inst.b, q);
                if (op == Op::PsSum0) e_.InsD(d, 1, b, 1);
                else e_.Zip1D(d, b, d);
            }
            break;
        }
        case Op::PsMadd: case Op::PsMsub: case Op::PsNmadd: case Op::PsNmsub:
        case Op::PsMadds0: case Op::PsMadds1: {
            isFma = true;
            const bool sub = op == Op::PsMsub || op == Op::PsNmsub;
            negate = op == Op::PsNmadd || op == Op::PsNmsub;
            const uint8_t lanes = op == Op::PsMadds0 ? 1 : op == Op::PsMadds1 ? 2 : 3;
            const bool exact = SingleLane(inst.b, lanes);
            // d = +-c
            {
                Pool q = p;
                const V c = UseV(inst.c, q);
                if (sub) e_.Fneg2D(d, c);
                else if (d != c) e_.MovV(d, c);
            }
            if (lanes == 3 && exact) {
                Pool q = p;
                const V a = UseV(inst.a, q);
                const V b = UseV(inst.b, q);
                e_.Fmla2D(d, a, b);
            } else {
                Pool r = p;
                const V t = TakeVec(r);
                {
                    Pool q = r;
                    const V b = UseV(inst.b, q);
                    if (op == Op::PsMadds0) e_.DupD(t, b, 0);
                    else if (op == Op::PsMadds1) e_.DupD(t, b, 1);
                    if (!exact) {
                        const V tmpV = TakeVec(q);
                        Force25Vec(t, lanes == 3 ? b : t, x, tmpV);
                    }
                }
                {
                    Pool q = r;
                    const V a = UseV(inst.a, q);
                    e_.Fmla2D(d, a, t);
                }
            }
            break;
        }
        default: Fail("a64: unexpected native pair op"); break;
    }
    // Check both double lanes for NaN (and single-precision ties for FMA ops); single-precision tiny check below
    // handles any tiny double that rounds to a single subnormal (flushed +-0.0 already matches FTZ).
    {
        Pool q = p;
        const V t1 = TakeVec(q);
        e_.Fcmeq2D(t1, d, d);  // ~0 iff ordered (not NaN)
        if (isFma) {
            const V t2 = TakeVec(q);
            const V t3 = TakeVec(q);
            EmitConstAddr(x, kConstSignMask);
            e_.LdSt(LS::LDR_Q, t3, x, 0);
            e_.Shl2D(t2, d, 35);        // 0x8000000000000000 iff (low32 & 0x1FFFFFFF) == 0x10000000
            e_.Cmeq2D(t2, t2, t3);      // ~0 iff tie
            e_.Bic16B(t1, t1, t2);      // ~0 iff (ordered && !tie)
        }
        e_.Uminv4S(t1, t1);
        e_.FmovToGpr(FSize::S, x, t1);
        e_.CmnImm(false, x, 1);
        JCond(Cond::NE, slow);
    }
    if (negate) e_.Fneg2D(d, d);
    e_.Fcvtn2S(d, d);
    CheckSinglePair(d, x, y, slow);
    e_.Fcvtl2D(d, d);
    e_.Bind(done);
    EndV(v, d);
}

// Never-taken checks of a native result. Natively computed results equal x86 SSE's (fp_internal.h) except for a
// NaN (Poyo's NaN policy picks the payload) and a tiny result or the smallest normal (x86 FTZ under NI, applied
// after rounding): those go to the thunk.
void Compiler::CheckDouble(V d, R t, Label slow) {
    e_.Fcmp(FSize::D, d, d);
    JCond(Cond::VS, slow);
    e_.FmovToGpr(FSize::D, t, d);
    e_.LslImm(true, t, t, 1);
    e_.SubImm(true, t, t, 1);
    e_.TstImm(true, t, 0xFFE0000000000000ull);  // (|r| << 1) - 1 < 2^53: tiny or the smallest normal
    JCond(Cond::EQ, slow);
}

// The single in s (not NaN: it was rounded from a non-NaN double) is tiny or the smallest normal single.
void Compiler::CheckSingle(V s, R t, Label slow) {
    e_.FmovToGpr(FSize::S, t, s);
    e_.LslImm(false, t, t, 1);
    e_.SubImm(false, t, t, 1);
    e_.TstImm(false, t, 0xFF000000u);  // (|r| << 1) - 1 < 2^24
    JCond(Cond::EQ, slow);
}

// FP ops compiled natively with a cold call to their thunk (see CheckDouble).
void Compiler::EmitNativeFp(ValueId v, const Inst& inst) {
    Pool p;
    const Op op = inst.op;
    const Label done = e_.NewLabel();
    if (op == Op::SingleToDouble) {  // exact widening (FZ clear); a NaN keeps its signaling bit: the thunk
        const R a = UseI(inst.a, p);
        const V d = DefV(v, p);
        e_.FmovFromGpr(FSize::S, d, a);
        e_.FcvtDS(d, d);
        if (!(inst.flags & kFlagNoSnan)) {
            e_.Fcmp(FSize::D, d, d);
            JCond(Cond::VS, NewCold(ColdKind::FpSlow, v, done, 0, d));
            e_.Bind(done);
        }
        return EndV(v, d);
    }
    if (op == Op::DoubleToSingle) {  // Dolphin's bit narrowing; exponents 874..896 (denormalizing shift): the thunk
        const V a = UseV(inst.a, p);
        const R d = DefI(v, p);
        if (inst.flags & kFlagNoSnan) {
            const V tmp = TakeVec(p);
            e_.FcvtSD(tmp, a);
            e_.FmovToGpr(FSize::S, d, tmp);
            return EndI(v, d);
        }
        const R t = TakeInt(p), u = TakeInt(p);
        e_.FmovToGpr(FSize::D, t, a);
        e_.Ubfx(true, u, t, 52, 11);
        e_.SubImm(false, u, u, 874);
        e_.CmpImm(false, u, 896 - 874);
        JCond(Cond::LS, NewCold(ColdKind::FpSlow, v, done, 0, d));
        e_.LsrImm(true, u, t, 32);
        e_.AndImm(false, u, u, 0xC0000000u);
        e_.Ubfx(true, t, t, 29, 30);
        e_.OrrReg(false, d, u, t);
        e_.Bind(done);
        return EndI(v, d);
    }
    if (op == Op::PsqUnpackF64) {
        const R a = UseI(inst.a, p);
        const V d = DefV(v, p);
        const R t = TakeInt(p);
        e_.RorImm(true, t, a, 32);  // put ps0 in low 32 bits, ps1 in high 32 bits
        e_.FmovFromGpr(FSize::D, d, t);
        e_.Fcvtl2D(d, d);
        return EndV(v, d);
    }
    if (op == Op::PsqUnpackF32) {
        const R a = UseI(inst.a, p);
        const V d = DefV(v, p);
        const V one = TakeVec(p);
        e_.FmovFromGpr(FSize::S, d, a);
        e_.FcvtDS(d, d);
        e_.FmovImm(FSize::D, one, 0x70);  // 1.0
        e_.InsD(d, 1, one, 0);
        return EndV(v, d);
    }
    if (op == Op::PsqPackF64) {
        const V a = UseV(inst.a, p);
        const R d = DefI(v, p);
        const V s = TakeVec(p);
        const R t = TakeInt(p);
        const Label slow = NewCold(ColdKind::FpSlow, v, done, 0, d);
        e_.Fcvtn2S(s, a);
        e_.FmovToGpr(FSize::D, d, s);
        e_.LslImm(false, t, d, 1);
        e_.SubImm(false, t, t, 1);
        e_.TstImm(false, t, 0xFF000000u);
        JCond(Cond::EQ, slow);
        e_.LsrImm(true, t, d, 32);
        e_.LslImm(false, t, t, 1);
        e_.SubImm(false, t, t, 1);
        e_.TstImm(false, t, 0xFF000000u);
        JCond(Cond::EQ, slow);
        e_.RorImm(true, d, d, 32);  // big-endian order: ps0 in high 32 bits, ps1 in low 32 bits
        e_.Bind(done);
        return EndI(v, d);
    }
    if (op == Op::PsqPackF32) {
        const V a = UseV(inst.a, p);
        const R d = DefI(v, p);
        const V s = TakeVec(p);
        const R t = TakeInt(p);
        const Label slow = NewCold(ColdKind::FpSlow, v, done, 0, d);
        e_.FcvtSD(s, a);
        e_.FmovToGpr(FSize::S, d, s);
        e_.LslImm(false, t, d, 1);
        e_.SubImm(false, t, t, 1);
        e_.TstImm(false, t, 0xFF000000u);
        JCond(Cond::EQ, slow);
        e_.Bind(done);
        return EndI(v, d);
    }
    const V d = DefV(v, p);
    const R t = TakeInt(p);
    const Label slow = NewCold(ColdKind::FpSlow, v, done, 0, d);
    bool single = false, negate = false, singleFma = false;
    switch (op) {
        case Op::FAdd: case Op::FAddS:
        case Op::FSub: case Op::FSubS:
        case Op::FDiv: case Op::FDivS:
        case Op::FMul: {
            Pool q = p;
            const V a = UseV(inst.a, q);
            const V b = UseV(inst.b, q);
            if (op == Op::FAdd || op == Op::FAddS) e_.Fadd(FSize::D, d, a, b);
            else if (op == Op::FSub || op == Op::FSubS) e_.Fsub(FSize::D, d, a, b);
            else if (op == Op::FDiv || op == Op::FDivS) e_.Fdiv(FSize::D, d, a, b);
            else e_.Fmul(FSize::D, d, a, b);
            break;
        }
        case Op::FMulS: {  // a * Force25BitJit(c): c's bits rounded half away at bit 27
            Pool q = p;
            const V a = UseV(inst.a, q);
            if (SingleLane(inst.b, 1)) {
                const V b = UseV(inst.b, q);
                e_.Fmul(FSize::D, d, a, b);
            } else if (IsRemat(inst.b)) {
                const uint64_t k = ConstOf(inst.b);
                e_.MovImm64(t, (k & 0xFFFFFFFFF8000000ull) + (k & 0x8000000ull));
                e_.FmovFromGpr(FSize::D, d, t);
                e_.Fmul(FSize::D, d, a, d);
            } else {
                const V b = UseV(inst.b, q);
                const R u = TakeInt(q);
                e_.FmovToGpr(FSize::D, t, b);
                Force25(t, u);
                e_.FmovFromGpr(FSize::D, d, t);
                e_.Fmul(FSize::D, d, a, d);
            }
            break;
        }
        // fused, (a, c, b) as the guest names them: IR a * IR b +- IR c, one rounding; the n-forms negate after
        case Op::FMadd: case Op::FNmadd:
        case Op::FMsub: case Op::FNmsub: {
            Pool q = p;
            const V a = UseV(inst.a, q);
            const V b = UseV(inst.b, q);
            const V c = UseV(inst.c, q);
            if (op == Op::FMadd || op == Op::FNmadd) e_.Fmadd(FSize::D, d, a, b, c);
            else e_.Fnmsub(FSize::D, d, a, b, c);
            break;
        }
        case Op::FMaddS: case Op::FNmaddS:
        case Op::FMsubS: case Op::FNmsubS: {
            singleFma = true;
            const bool sub = op == Op::FMsubS || op == Op::FNmsubS;
            if (SingleLane(inst.b, 1)) {
                Pool q = p;
                const V a = UseV(inst.a, q);
                const V b = UseV(inst.b, q);
                const V c = UseV(inst.c, q);
                if (sub) e_.Fnmsub(FSize::D, d, a, b, c);
                else e_.Fmadd(FSize::D, d, a, b, c);
            } else {
                if (IsRemat(inst.b)) {
                    const uint64_t k = ConstOf(inst.b);
                    e_.MovImm64(t, (k & 0xFFFFFFFFF8000000ull) + (k & 0x8000000ull));
                    e_.FmovFromGpr(FSize::D, d, t);
                } else {
                    Pool q = p;
                    const V b = UseV(inst.b, q);
                    const R u = TakeInt(q);
                    e_.FmovToGpr(FSize::D, t, b);
                    Force25(t, u);
                    e_.FmovFromGpr(FSize::D, d, t);
                }
                Pool q = p;
                const V a = UseV(inst.a, q);
                const V c = UseV(inst.c, q);
                if (sub) e_.Fnmsub(FSize::D, d, a, d, c);
                else e_.Fmadd(FSize::D, d, a, d, c);
            }
            break;
        }
        case Op::FRsp: {
            Pool q = p;
            const V a = UseV(inst.a, q);
            e_.FmovReg(FSize::D, d, a);
            break;
        }
        default: Fail("a64: unexpected native FP op"); break;
    }
    switch (op) {
        case Op::FAddS: case Op::FSubS: case Op::FMulS: case Op::FDivS: case Op::FRsp:
        case Op::FMaddS: case Op::FMsubS: case Op::FNmaddS: case Op::FNmsubS: single = true; break;
        default: break;
    }
    switch (op) {
        case Op::FNmadd: case Op::FNmsub: case Op::FNmaddS: case Op::FNmsubS: negate = true; break;
        default: break;
    }
    if (single) {
        e_.Fcmp(FSize::D, d, d);
        JCond(Cond::VS, slow);
        if (singleFma) {
            // Single-precision tie check: (low32 & 0x1FFFFFFF) == 0x10000000 -> thunk (MaddTie).
            e_.FmovToGpr(FSize::S, t, d);
            e_.LslImm(false, t, t, 3);
            e_.EorImm(false, t, t, 0x80000000u);
            JCbz(false, t, slow);
        }
        if (negate) e_.Fneg(FSize::D, d, d);
        e_.FcvtSD(d, d);
        CheckSingle(d, t, slow);
        e_.FcvtDS(d, d);
    } else {
        CheckDouble(d, t, slow);
        if (negate) e_.Fneg(FSize::D, d, d);
    }
    e_.Bind(done);
    EndV(v, d);
}

void Compiler::EmitCtiw(ValueId v, const Inst& inst) {
    Pool p;
    const V a = UseV(inst.a, p);
    const V d = DefV(v, p);
    const R t = TakeInt(p), u = TakeInt(p);
    e_.Fcmp(FSize::D, a, a);
    if (inst.op == Op::FCtiw) {
        e_.Frinti(FSize::D, d, a);
        e_.Fcvtzs(false, FSize::D, t, d);
    } else {
        e_.Fcvtzs(false, FSize::D, t, a);
    }
    e_.Movz(false, u, 0x8000u, 1);  // 0x80000000 (NaN -> INT32_MIN)
    e_.Csel(false, t, u, t, Cond::VS);
    e_.OrrImm(true, t, t, 0xFFF8000000000000ull);
    e_.FmovFromGpr(FSize::D, d, t);
    EndV(v, d);
}

void Compiler::EmitFRsqrte(ValueId v, const Inst& inst) {
    Pool p;
    const V d = DefV(v, p);
    const R t0 = TakeInt(p);
    const Label done = e_.NewLabel();
    const Label slow = NewCold(ColdKind::FpSlow, v, done, 0, d);
    if (IsRemat(inst.a)) {
        e_.MovImm64(t0, ConstOf(inst.a));
    } else {
        Pool q = p;
        const V a = UseV(inst.a, q);
        e_.FmovToGpr(FSize::D, t0, a);
    }
    const R t1 = TakeInt(p), t2 = TakeInt(p), t3 = TakeInt(p), t4 = TakeInt(p);
    // Positive normal doubles: sign = 0 and 1 <= exp <= 2046 ((bits >> 52) - 1 <= 0x7FD).
    e_.LsrImm(true, t2, t0, 52);
    e_.SubImm(false, t1, t2, 1);
    e_.CmpImm(false, t1, 0x7FD);
    JCond(Cond::HI, slow);
    e_.Movz(false, t1, 0xBFC);
    e_.SubReg(false, t1, t1, t2);
    e_.LsrImm(false, t1, t1, 1);
    e_.LslImm(true, t1, t1, 52);
    e_.Ubfx(true, t2, t0, 37, 16);
    e_.LsrImm(false, t3, t2, 11);
    e_.AndImm(false, t2, t2, 0x7FF);
    EmitConstAddr(t0, kConstFrsqrteTable);
    e_.AddReg(true, t0, t0, t3, Shift::LSL, 3);
    e_.LdStPair(LSP::LDP_W, t3, t4, t0, 0);  // t3 = base, t4 = dec
    e_.Madd(false, t2, t2, t4, t3);
    e_.Sxtw(t2, t2);
    e_.LslImm(true, t2, t2, 26);
    e_.OrrReg(true, t1, t1, t2);
    e_.FmovFromGpr(FSize::D, d, t1);
    e_.Bind(done);
    EndV(v, d);
}

void Compiler::EmitFRes(ValueId v, const Inst& inst) {
    Pool p;
    const V d = DefV(v, p);
    const R t0 = TakeInt(p);
    const Label done = e_.NewLabel();
    const Label slow = NewCold(ColdKind::FpSlow, v, done, 0, d);
    if (IsRemat(inst.a)) {
        e_.MovImm64(t0, ConstOf(inst.a));
    } else {
        Pool q = p;
        const V a = UseV(inst.a, q);
        e_.FmovToGpr(FSize::D, t0, a);
    }
    const R t1 = TakeInt(p), t2 = TakeInt(p), t3 = TakeInt(p), t4 = TakeInt(p);
    // Normal doubles with biased exponent in [895, 1148] (fp_tables.cpp FRes).
    e_.LsrImm(true, t2, t0, 52);
    e_.AndImm(false, t3, t2, 0x7FF);
    e_.SubImm(false, t1, t3, 895);
    e_.CmpImm(false, t1, 1148 - 895);
    JCond(Cond::HI, slow);
    e_.Movz(false, t1, 0x7FD);
    e_.SubReg(false, t1, t1, t3);
    e_.AndImm(false, t2, t2, 0x800);
    e_.OrrReg(false, t1, t1, t2);
    e_.LslImm(true, t1, t1, 52);
    e_.Ubfx(true, t3, t0, 47, 5);
    e_.Ubfx(true, t0, t0, 37, 10);
    EmitConstAddr(t2, kConstFresTable);
    e_.AddReg(true, t2, t2, t3, Shift::LSL, 3);
    e_.LdStPair(LSP::LDP_W, t3, t4, t2, 0);  // t3 = base, t4 = dec
    e_.Mul(false, t0, t0, t4);
    e_.AddImm(false, t0, t0, 1);
    e_.LsrImm(false, t0, t0, 1);
    e_.SubReg(false, t2, t3, t0);
    e_.Sxtw(t2, t2);
    e_.LslImm(true, t2, t2, 29);
    e_.OrrReg(true, t1, t1, t2);
    e_.FmovFromGpr(FSize::D, d, t1);
    e_.Bind(done);
    EndV(v, d);
}

void Compiler::EmitFpOp(ValueId v, const Inst& inst) {
    Pool p;
    switch (inst.op) {
        case Op::FNeg:
        case Op::FAbs:
        case Op::FNabs: {
            const V a = UseV(inst.a, p);
            const V d = DefV(v, p);
            if (inst.op == Op::FNeg) {
                e_.Fneg(FSize::D, d, a);
            } else {
                e_.Fabs(FSize::D, d, a);
                if (inst.op == Op::FNabs) e_.Fneg(FSize::D, d, d);
            }
            return EndV(v, d);
        }
        case Op::PsNeg:
        case Op::PsAbs:
        case Op::PsNabs: {
            const V a = UseV(inst.a, p);
            const V d = DefV(v, p);
            if (inst.op == Op::PsNeg) {
                e_.Fneg2D(d, a);
            } else {
                e_.Fabs2D(d, a);
                if (inst.op == Op::PsNabs) e_.Fneg2D(d, d);
            }
            return EndV(v, d);
        }
        case Op::FSel: {  // a >= -0.0 (ordered) ? b : c  (IR operands; guest fsel frA, frC, frB)
            if (IsRemat(inst.a)) {
                const double av = BitCast<double>(ConstOf(inst.a));
                const V src = UseV(av >= -0.0 ? inst.b : inst.c, p);
                const V d = DefV(v, p);
                if (d != src) e_.FmovReg(FSize::D, d, src);
                return EndV(v, d);
            }
            const V a = UseV(inst.a, p);
            const V b = UseV(inst.b, p);
            const V c = UseV(inst.c, p);
            const V d = DefV(v, p);
            e_.FcmpZero(FSize::D, a);
            e_.Fcsel(FSize::D, d, b, c, Cond::GE);
            return EndV(v, d);
        }
        case Op::PsSel: {
            const V a = UseV(inst.a, p);
            const V b = UseV(inst.b, p);
            const V c = UseV(inst.c, p);
            const V d = DefV(v, p);
            e_.Fcmge2DZero(d, a);
            e_.Bsl16B(d, b, c);
            return EndV(v, d);
        }
        case Op::PsMerge00:
        case Op::PsMerge01:
        case Op::PsMerge10:
        case Op::PsMerge11:
        case Op::MakePair: {
            const V a = UseV(inst.a, p);
            const V b = UseV(inst.b, p);
            const V d = DefV(v, p);
            switch (inst.op) {
                case Op::PsMerge00:
                case Op::MakePair: e_.Zip1D(d, a, b); break;
                case Op::PsMerge11: e_.Zip2D(d, a, b); break;
                case Op::PsMerge10: e_.Ext16B(d, a, b, 8); break;
                default:
                    if (d == a) {
                        e_.InsD(d, 1, b, 1);
                    } else {
                        if (d != b) e_.MovV(d, b);
                        e_.InsD(d, 0, a, 0);
                    }
                    break;
            }
            return EndV(v, d);
        }
        case Op::Ps0:
        case Op::Ps1:
        case Op::Dup: {
            const V a = UseV(inst.a, p);
            const V d = DefV(v, p);
            if (inst.op == Op::Ps0)
                e_.FmovReg(FSize::D, d, a);
            else if (inst.op == Op::Ps1)
                e_.DupDScalar(d, a, 1);
            else
                e_.DupD(d, a, 0);
            return EndV(v, d);
        }
        case Op::InsertPs0: {
            // The result homed in the State field that holds the old pair (regalloc.h StateRemat): only ps0
            // changes, so one 8-byte store.
            const Location& lr = Loc(v);
            const Location& la = Loc(inst.a);
            if (lr.kind == LocKind::StateRemat && la.kind == LocKind::StateRemat && lr.slot == la.slot) {
                StoreMem(Type::F64, true, UseV(inst.b, p), lr);
                return;
            }
            const V a = UseV(inst.a, p);
            const V b = UseV(inst.b, p);
            const V d = DefV(v, p);
            if (d != a) e_.MovV(d, a);
            e_.InsD(d, 0, b, 0);
            return EndV(v, d);
        }
        case Op::CmpF:
        case Op::PsCmp0:
        case Op::PsCmp1: {
            V a, b;
            if (inst.op == Op::PsCmp1) {
                a = UseVLane1(inst.a, p);
                b = UseVLane1(inst.b, p);
            } else {
                a = UseV(inst.a, p);
                b = UseV(inst.b, p);
            }
            const R d = DefI(v, p);
            e_.Fcmp(FSize::D, a, b);
            EmitCmpFCrv(d, TakeInt(p));
            return EndI(v, d);
        }
        default: Fail("a64: unexpected FP op"); return;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// quantized memory (psq_l / psq_st and their forms) and the StoreReg of a GQR (jit_abi.h "GQR table"). Each step
// equals isa::PsqLoadValue / PsqStoreValue, which are x86 SSE sequences (fp_quant.cpp):
//   - float loads: FCVTL / FCVT of the big-endian singles is CVTPS2PD / CVTSS2SD: exact (FPCR.FZ is clear), a
//     signaling NaN quieted with its payload kept (FPCR.DN is clear: fpenv.cpp never sets it). W=1: ps1 = 1.0.
//   - integer loads: SCVTF and a multiply by 2^-s in double, both exact (the reference's single product is exact too:
//     at most 16 significant bits, magnitude in [2^-31, 2^48]), so the same double in every mode.
//   - float stores: FCVTN / FCVT under the guest rounding mode is CVTPD2PS / CVTSD2SS except for a tiny result or the
//     smallest normal, which x86's FTZ (the virtual NI) may flush: those take the thunk. NaNs convert alike.
//   - integer stores: FCVT, FMUL by 2^s in single (MULSS), FCVTZS (saturating truncation), clamp to the type's range;
//     a NaN gives the type's minimum (W=1: MAXSS) or maximum (W=0: MINPS). FTZ never matters: a flushed single and the
//     denormal it replaces both truncate to 0 (a power-of-two factor of at most 2^31 keeps a denormal below 1).
//   - types 1-3 (illegal): loads give {0, 0} without reading, stores write nothing.
// PsqLoadK / PsqStoreK are straight-line code; PsqLoad / PsqStore test the GQR's type, do a float access inline and
// call the kStubPsq* helpers otherwise (a64_psq_stubs.cpp; they preserve every allocatable register).

namespace {
constexpr uint32_t kQU8 = 4, kQU16 = 5, kQS8 = 6, kQS16 = 7;
uint32_t QuantElemSize(uint32_t type) { return type == kQU8 || type == kQS8 ? 1u : type == kQU16 || type == kQS16 ? 2u : 0u; }
int QuantScale(uint32_t scale) { return (scale & 0x20u) ? static_cast<int>(scale & 0x3Fu) - 64 : static_cast<int>(scale & 0x3Fu); }
}  // namespace

void Compiler::BlStub(uint32_t helper) {
    const uint32_t target = env_.stubs.helpers[helper];
    if (codeCapacity_ <= (uint64_t{1} << 27)) {
        out_.patches.push_back(Patch{Patch::StubB26, e_.Pos(), target, inCold_});
        e_.Emit(0x94000000u);  // bl (imm26 patched like a B)
    } else {
        e_.MovImm32(15, target);
        e_.AddReg(true, 15, kCode, 15);
        e_.Blr(15);
    }
}

// d = the float pair (W=0) or single and 1.0 (W=1) at canonical address a.
void Compiler::EmitPsqLoadFloat(V d, R a, bool w, Pool& p) {
    if (!w) {
        e_.LdStReg(LS::LDR_D, d, kMem, a);
        e_.Rev32_8B(d, d);
        e_.Fcvtl2D(d, d);
        return;
    }
    e_.LdStReg(LS::LDR_S, d, kMem, a);
    e_.Rev32_8B(d, d);
    e_.FcvtDS(d, d);
    const V one = TakeVec(p);
    e_.FmovImm(FSize::D, one, 0x70);  // 1.0
    e_.InsD(d, 1, one, 0);
}

void Compiler::EmitPsqLoad(ValueId v, const Inst& inst) {
    Pool p;
    const bool w = inst.imm & 1;
    const V d = DefV(v, p);
    if (inst.op == Op::PsqLoadK) {
        const uint32_t type = static_cast<uint32_t>(inst.imm >> 1) & 7u;
        const uint32_t scale = static_cast<uint32_t>(inst.imm >> 4) & 63u, es = QuantElemSize(type);
        if (type != 0 && es == 0) {
            e_.Movi2DZero(d);
            return EndV(v, d);
        }
        const R a = TakeInt(p);
        {
            Pool q = p;
            Addr(a, inst.a, q);
        }
        e_.AndImm(false, a, a, kCanonMask);
        if (type == 0) {
            EmitPsqLoadFloat(d, a, w, p);
            return EndV(v, d);
        }
        // NEON vectorized W=0 integer PsqLoadK (U8/S8/U16/S16): 1 load + widen + SCVTF.2D (+ FMUL.2D).
        if (!w) {
            const R x = TakeInt(p);
            if (type == kQU8 || type == kQS8) {
                e_.LdStReg(LS::LDRH, x, kMem, a);
                e_.FmovFromGpr(FSize::S, d, x);
                if (type == kQU8) {
                    e_.Uxtl8H(d, d);
                    e_.Uxtl4S(d, d);
                    e_.Uxtl2D(d, d);
                } else {
                    e_.Sxtl8H(d, d);
                    e_.Sxtl4S(d, d);
                    e_.Sxtl2D(d, d);
                }
            } else {  // kQU16 / kQS16
                e_.LdStReg(LS::LDR_S, d, kMem, a);
                e_.Rev16_8B(d, d);
                if (type == kQU16) {
                    e_.Uxtl4S(d, d);
                    e_.Uxtl2D(d, d);
                } else {
                    e_.Sxtl4S(d, d);
                    e_.Sxtl2D(d, d);
                }
            }
            e_.Scvtf2D(d, d);
            if (scale) {
                const V f = TakeVec(p);
                e_.MovImm64(x, static_cast<uint64_t>(1023 - QuantScale(scale)) << 52);  // 2^-s
                e_.DupDFromGpr(f, x);
                e_.Fmul2D(d, d, f);
            }
            return EndV(v, d);
        }
        const R base = TakeInt(p), x = TakeInt(p);
        e_.AddReg(true, base, kMem, a);
        auto elem = [&](uint32_t off) {
            switch (type) {
                case kQU8: e_.LdSt(LS::LDRB, x, base, off); break;
                case kQS8: e_.LdSt(LS::LDRSB_W, x, base, off); break;
                default:
                    e_.LdSt(LS::LDRH, x, base, off);
                    e_.Rev16(false, x, x);
                    if (type == kQS16) e_.Sxth(false, x, x);
                    break;
            }
        };
        const V t = TakeVec(p);
        V f = t;
        if (scale) {
            f = TakeVec(p);
            e_.MovImm64(x, static_cast<uint64_t>(1023 - QuantScale(scale)) << 52);  // 2^-s
            e_.FmovFromGpr(FSize::D, f, x);
        }
        elem(0);
        e_.Scvtf(false, FSize::D, d, x);
        if (scale) e_.Fmul(FSize::D, d, d, f);
        if (!w) {
            elem(es);
            e_.Scvtf(false, FSize::D, t, x);
            if (scale) e_.Fmul(FSize::D, t, t, f);
        } else {
            e_.FmovImm(FSize::D, t, 0x70);
        }
        e_.InsD(d, 1, t, 0);
        return EndV(v, d);
    }
    // PsqLoad: the GQR's load type (bits 16-18) decides. a = x16, g = x17: the stub's arguments.
    const R a = TakeInt(p);
    {
        Pool q = p;
        Addr(a, inst.a, q);
    }
    e_.AndImm(false, a, a, kCanonMask);
    const R g = TakeInt(p);
    {
        Pool q = p;
        const R r = UseI(inst.b, q);
        if (r != g) e_.Mov(false, g, r);
    }
    if (a != 16 || g != 17) Fail("a64: psq stub registers");
    const Label done = e_.NewLabel();
    e_.TstImm(false, g, 0x70000u);
    JCond(Cond::NE, NewCold(ColdKind::PsqStub, v, done, w ? 1u : 0u, d));
    EmitPsqLoadFloat(d, a, w, p);
    e_.Bind(done);
    EndV(v, d);
}

// The store of x16 (the value in host order, `size` bytes) to the instruction's address: the region store's fast
// path (aligned, policy byte 0, one dirty mark), else the store helper; then binds `done`.
void Compiler::EmitPsqStoreTail(ValueId v, const Inst& inst, uint32_t size, Label done) {
    Pool q;
    q.i = 1;  // x16 holds the value
    if (PipeStore(inst.a)) {  // the write-gather pipe (jit_abi.h)
        EmitPipeAppend(16, size, true, NewCold(ColdKind::PsqSlowStore, v, done, size), q);
        e_.Bind(done);
        return;
    }
    const R canon = TakeInt(q);
    {
        Pool r = q;
        Addr(canon, inst.a, r);
    }
    const R t = TakeInt(q);
    const Label slow = NewCold(ColdKind::PsqSlowStore, v, done, size);
    e_.AndImm(false, canon, canon, kCanonMask);
    if (size == 8) {
        e_.AndImm(false, t, canon, 63);
        e_.CmpImm(false, t, 56);
        JCond(Cond::HI, slow);
    } else if (size > 1) {
        e_.TstImm(false, canon, size - 1);
        JCond(Cond::NE, slow);
    }
    e_.LsrImm(false, t, canon, layout::kPolicyShift);
    e_.LdStReg(LS::LDRB, t, kPol, t);
    JCbnz(false, t, slow);
    switch (size) {
        case 1: e_.LdStReg(LS::STRB, 16, kMem, canon); break;
        case 2:
            e_.Rev16(false, t, 16);
            e_.LdStReg(LS::STRH, t, kMem, canon);
            break;
        case 4:
            e_.Rev(false, t, 16);
            e_.LdStReg(LS::STR_W, t, kMem, canon);
            break;
        default:
            e_.Rev(true, t, 16);
            e_.LdStReg(LS::STR_X, t, kMem, canon);
            break;
    }
    e_.Movz(false, t, 1);
    e_.LsrImm(false, canon, canon, layout::kDirtyShift);
    e_.LdStReg(LS::STRB, t, kDirty, canon);
    e_.Bind(done);
}

void Compiler::EmitPsqStore(ValueId v, const Inst& inst) {
    const bool w = inst.imm & 1;
    const Label done = e_.NewLabel();
    uint32_t type = 0, scale = 0;
    if (inst.op == Op::PsqStoreK) {
        type = static_cast<uint32_t>(inst.imm >> 1) & 7u;
        scale = static_cast<uint32_t>(inst.imm >> 4) & 63u;
        if (type != 0 && QuantElemSize(type) == 0) return;  // illegal type: nothing stored
    } else {
        // PsqStore: the GQR's store type (bits 0-2) decides; float inline, anything else in the stub.
        Pool p;
        const R g = UseI(inst.c, p);
        e_.TstImm(false, g, 7);
        JCond(Cond::NE, NewCold(ColdKind::PsqStub, v, done, w ? 3u : 2u));
    }
    Pool p;
    p.i = 1;  // x16: the value for EmitPsqStoreTail
    const V b = UseV(inst.b, p);
    const V s = TakeVec(p);
    if (type == 0) {
        const R t = TakeInt(p);
        const Label thunk = NewCold(ColdKind::PsqThunk, v, done);
        auto tiny = [&](R x) {  // EQ: the single in x's low word is tiny or the smallest normal
            e_.LslImm(false, t, x, 1);
            e_.SubImm(false, t, t, 1);
            e_.TstImm(false, t, 0xFF000000u);
            JCond(Cond::EQ, thunk);
        };
        if (!w) {
            e_.Fcvtn2S(s, b);
            e_.FmovToGpr(FSize::D, 16, s);
            tiny(16);
            const R hi = TakeInt(p);
            e_.LsrImm(true, hi, 16, 32);
            tiny(hi);
            e_.RorImm(true, 16, 16, 32);  // host order: the first single in the high half
            return EmitPsqStoreTail(v, inst, 8, done);
        }
        e_.FcvtSD(s, b);
        e_.FmovToGpr(FSize::S, 16, s);
        tiny(16);
        return EmitPsqStoreTail(v, inst, 4, done);
    }
    const uint32_t es = QuantElemSize(type);
    const int32_t lo = type == kQS8 ? -128 : type == kQS16 ? -32768 : 0;
    const uint32_t hi = type == kQU8 ? 255u : type == kQS8 ? 127u : type == kQU16 ? 65535u : 32767u;
    if (!w) {
        // NEON vectorized W=0 integer PsqStoreK (U8/S8/U16/S16): FCVTN.2S + FMUL.2S + FCVTZS.2S + saturating narrow.
        {
            Pool q = p;
            e_.Fcvtn2S(s, UseV(inst.b, q));
        }
        const R t = TakeInt(p);
        const V m = TakeVec(p);
        const V vhi = TakeVec(p);
        if (scale) {
            e_.MovImm32(t, static_cast<uint32_t>(127 + QuantScale(scale)) << 23);  // 2^s
            e_.Dup2SFromGpr(vhi, t);
            e_.Fmul2S(s, s, vhi);
        }
        e_.Fcmeq2S(m, s, s);  // ~0 iff ordered, 0 iff NaN (W=0: NaN -> hi)
        e_.Fcvtzs2S(s, s);
        e_.MovImm32(t, hi);
        e_.Dup2SFromGpr(vhi, t);
        e_.Bsl16B(m, s, vhi);
        if (type == kQU16) {
            e_.Sqxtun4H(s, m);
        } else if (type == kQS16) {
            e_.Sqxtn4H(s, m);
        } else if (type == kQU8) {
            e_.Sqxtn4H(s, m);
            e_.Sqxtun8B(s, s);
        } else {  // kQS8
            e_.Sqxtn4H(s, m);
            e_.Sqxtn8B(s, s);
        }
        e_.FmovToGpr(FSize::S, 16, s);
        if (es == 1)
            e_.Rev16(false, 16, 16);   // host order: elem0 in high byte, elem1 in low byte
        else
            e_.RorImm(false, 16, 16, 16);  // host order: elem0 in high halfword, elem1 in low halfword
        return EmitPsqStoreTail(v, inst, 2 * es, done);
    }
    const R tlo = TakeInt(p), thi = TakeInt(p), e0 = TakeInt(p);
    V f = s;
    if (scale) {
        f = TakeVec(p);
        e_.MovImm32(tlo, static_cast<uint32_t>(127 + QuantScale(scale)) << 23);  // 2^s
        e_.FmovFromGpr(FSize::S, f, tlo);
    }
    e_.MovImm32(tlo, static_cast<uint32_t>(lo));
    e_.MovImm32(thi, hi);
    auto quantize = [&](R dst, V x, bool nanToMin) {  // x: the double lane, converted in place
        e_.FcvtSD(x, x);
        if (scale) e_.Fmul(FSize::S, x, x, f);
        e_.Fcvtzs(false, FSize::S, dst, x);  // saturating truncation (a NaN gives 0: fixed below)
        e_.CmpReg(false, dst, tlo);
        e_.Csel(false, dst, tlo, dst, Cond::LT);
        e_.CmpReg(false, dst, thi);
        e_.Csel(false, dst, thi, dst, Cond::GT);
        e_.Fcmp(FSize::S, x, x);
        e_.Csel(false, dst, nanToMin ? tlo : thi, dst, Cond::VS);
    };
    e_.FmovReg(FSize::D, s, b);
    quantize(e0, s, w);
    if (w) {
        e_.Mov(false, 16, e0);
        return EmitPsqStoreTail(v, inst, es, done);
    }
    e_.DupDScalar(s, b, 1);
    quantize(16, s, false);
    e_.AndImm(false, 16, 16, es == 1 ? 0xFFu : 0xFFFFu);
    e_.Bfi(false, 16, e0, 8 * es, 8 * es);  // the first element in the high bytes
    EmitPsqStoreTail(v, inst, 2 * es, done);
}

void Compiler::EmitGqrStore(ValueId v, const Inst& inst, uint32_t n) {
    Pool p;
    const Reg reg = n < 8 ? GqrReg(n) : (n == 8 ? GprReg(2) : GprReg(13));
    const uint32_t tableOff = n < 8 ? env_.stubs.gqrTable + 8 * n : env_.stubs.sdaTable + 8 * (n - 8);
    const R s = UseIZ(inst.a, p);
    e_.LdSt(LS::STR_W, s, kCtx, RegStateOffset(reg));
    // ((v ^ value[n]) & mask[n]) != 0: the runtime must hear about it before the region goes on.
    const R t = TakeInt(p), m = TakeInt(p);
    out_.patches.push_back(Patch{Patch::Adrp, e_.Pos(), tableOff, inCold_});
    e_.Adrp(t, 0);
    e_.AddImm(true, t, t, 0);
    e_.LdStPair(LSP::LDP_W, t, m, t, 0);
    e_.EorReg(false, t, t, s);
    e_.TstReg(false, t, m);
    const Label back = e_.NewLabel();
    JCond(Cond::NE, NewCold(ColdKind::GqrWrite, v, back, n));
    e_.Bind(back);
}

// Everything implemented by a call (the thunks.h kinds).
void Compiler::EmitThunkOp(ValueId v, const Inst& inst) {
    Pool p;
    Pool rp;  // the result register: written only after the call, so it may share a scratch with staged operands
    const Op op = inst.op;
    if (backend::F64ThunkFor(op) || backend::PairThunkFor(op)) {
        const V d = DefV(v, rp);
        EmitFpThunkCall(v, d, p);
        return EndV(v, d);
    }
    switch (op) {
        case Op::PsqStore:
        case Op::PsqStoreK: {
            {
                Pool q = p;
                const V r = UseV(inst.b, q);
                e_.LdSt(LS::STR_Q, r, kCtx, kThunkArea);
            }
            IArg args[6];
            args[0].kind = IArg::Ctx;
            args[1].kind = IArg::CtxOff;
            args[1].imm = kThunkArea;
            args[2].kind = IArg::Value;
            args[2].v = inst.a;
            if (op == Op::PsqStore) {
                args[3].kind = IArg::Value;
                args[3].v = inst.c;
            } else {
                args[3].kind = IArg::Imm;
            }
            args[4].kind = IArg::Imm;
            args[4].imm = inst.imm & 0xFFFFFFFFu;
            args[5].kind = IArg::Imm;
            args[5].imm = op == Op::PsqStoreK ? 1 : 0;
            CallC(v, FnAddr(&PoyoThunkPsqStore), args, 6, nullptr, 0, Res::None, 0, p);
            return;
        }
        case Op::Dcbz:
        case Op::Icbi:
        case Op::DcbFlush: {
            IArg args[2];
            args[0].kind = IArg::Ctx;
            args[1].kind = IArg::Value;
            args[1].v = inst.a;
            if (op == Op::Dcbz)
                CallC(v, FnAddr(&PoyoThunkDcbz), args, 2, nullptr, 0, Res::None, 0, p);
            else
                CallC(v, FnAddr(&PoyoThunkInvalidate), args, 2, nullptr, 0, Res::None, 0, p);
            return;
        }
        case Op::SyncFpEnv: {
            IArg args[1];
            args[0].kind = IArg::Value;
            args[0].v = inst.a;
            CallC(v, FnAddr(&PoyoThunkSyncFpEnv), args, 1, nullptr, 0, Res::None, 0, p);
            return;
        }
        case Op::CallHelper: {
            IArg args[5];
            uint32_t n = 0;
            args[n].kind = IArg::Ctx;
            ++n;
            args[n].kind = IArg::Imm;
            args[n].imm = inst.imm;
            ++n;
            for (ValueId x : {inst.a, inst.b, inst.c}) {
                if (x == kNoValue) break;
                args[n].kind = IArg::Value;
                args[n].v = x;
                args[n].wide = TypeOf(x) == Type::I64;
                ++n;
            }
            const bool hasResult = inst.type == Type::I32 || inst.type == Type::I64;
            const R d = hasResult ? DefI(v, rp) : ZR;
            CallC(v, FnAddr(&PoyoThunkHelper), args, n, nullptr, 0,
                  !hasResult ? Res::None : inst.type == Type::I64 ? Res::I64 : Res::I32, d, p);
            if (hasResult) EndI(v, d);
            return;
        }
        case Op::Interp: {
            IArg args[3];
            args[0].kind = IArg::Ctx;
            args[1].kind = IArg::Imm;
            args[1].imm = inst.imm & 0xFFFFFFFFu;
            args[2].kind = IArg::Imm;
            args[2].imm = inst.imm >> 32;
            const uint64_t fn = o_.interp ? FnAddr(o_.interp) : FnAddr(&PoyoThunkInterp);
            if (SaveSetFor(v).size) Fail("a64: values in caller-saved registers across Interp");
            CallC(v, fn, args, 3, nullptr, 0, Res::None, 0, p);
            if (splitCold_) {
                JCbnzStub(false, 0, env_.stubs.helpers[kStubInterpExit]);
            } else {
                const Label resume = e_.NewLabel();
                JCbnz(false, 0, NewCold(ColdKind::InterpExit, v, resume));
                e_.Bind(resume);
            }
            return;
        }
        default: Fail("a64: unexpected thunk op"); return;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// edge moves

void Compiler::EmitMove(const Move& m) {
    const bool vec = ClassOf(m.type) == RegClass::Vec;
    Location from = m.from, to = m.to;
    if (from.kind == LocKind::Scratch) from = Location{vec ? LocKind::Vec : LocKind::Int, vec ? kVecEdge : kIntEdge, 0};
    if (to.kind == LocKind::Scratch) to = Location{vec ? LocKind::Vec : LocKind::Int, vec ? kVecEdge : kIntEdge, 0};
    const Type t = m.type;
    const bool wide = t == Type::I64;
    if (!vec) {
        if (to.kind == LocKind::Int) {
            if (from.kind == LocKind::Int) {
                if (from.reg != to.reg) e_.Mov(wide, to.reg, from.reg);
            } else if (IsMemLoc(from.kind)) {
                LoadMem(t, false, to.reg, from);
            } else if (from.kind == LocKind::Remat) {
                MovConst(t, to.reg, ConstOf(m.value));
            } else {
                Fail("a64: bad edge move source");
            }
        } else if (IsMemLoc(to.kind)) {
            if (from.kind == LocKind::Int) {
                StoreMem(t, false, from.reg, to);
            } else if (IsMemLoc(from.kind)) {
                if (!(from == to)) {
                    LoadMem(t, false, 16, from);
                    StoreMem(t, false, 16, to);
                }
            } else if (from.kind == LocKind::Remat) {
                const uint64_t k = ConstOf(m.value);
                if (k == 0) {
                    StoreMem(t, false, ZR, to);
                } else {
                    MovConst(t, 16, k);
                    StoreMem(t, false, 16, to);
                }
            } else {
                Fail("a64: bad edge move source");
            }
        } else {
            Fail("a64: bad edge move destination");
        }
        return;
    }
    const bool q = t == Type::V128;
    if (to.kind == LocKind::Vec) {
        if (from.kind == LocKind::Vec) {
            if (from.reg != to.reg) {
                if (q)
                    e_.MovV(to.reg, from.reg);
                else
                    e_.FmovReg(FSize::D, to.reg, from.reg);
            }
        } else if (IsMemLoc(from.kind)) {
            LoadMem(t, true, to.reg, from);
        } else if (from.kind == LocKind::Remat) {
            const uint64_t k = ConstOf(m.value);
            uint8_t imm8 = 0;
            if (k == 0) {
                e_.Movi2DZero(to.reg);
            } else if (EncodeFmovImm64(k, &imm8)) {
                e_.FmovImm(FSize::D, to.reg, imm8);
            } else {
                e_.MovImm64(16, k);
                e_.FmovFromGpr(FSize::D, to.reg, 16);
            }
        } else {
            Fail("a64: bad edge move source");
        }
    } else if (IsMemLoc(to.kind)) {
        if (from.kind == LocKind::Vec) {
            StoreMem(t, true, from.reg, to);
        } else if (IsMemLoc(from.kind)) {
            if (!(from == to)) {
                LoadMem(t, true, kVecScratch[0], from);
                StoreMem(t, true, kVecScratch[0], to);
            }
        } else if (from.kind == LocKind::Remat) {
            e_.MovImm64(16, ConstOf(m.value));
            StoreMem(Type::I64, false, 16, to);
        } else {
            Fail("a64: bad edge move source");
        }
    } else {
        Fail("a64: bad edge move destination");
    }
}

void Compiler::EmitMoves(const EdgeMoves* e) {
    if (!e) return;
    for (uint32_t i = 0; i < e->count; ++i) EmitMove(a_.moves[e->first + i]);
}

// ---------------------------------------------------------------------------------------------------------------
// terminators

void Compiler::EmitBranch(BlockId b, const Inst& inst, BlockId next) {
    const BlockId t = static_cast<BlockId>(inst.imm), fl = static_cast<BlockId>(inst.imm >> 32);
    const EdgeMoves* et = a_.FindEdge(b, 0);
    const EdgeMoves* ef = a_.FindEdge(b, 1);
    // Invert the branch condition when:
    //   1. only the taken edge has moves (run them inline, saving the jump over them), OR
    //   2. neither edge has moves and `t == next` (lets `t` fall through with zero unconditional B).
    const bool invert = (et && !ef && t != fl) || (!et && !ef && t == next && fl != next);
    const Label trueTarget = invert ? blockLabel_[fl] : et ? e_.NewLabel() : blockLabel_[t];
    Pool p;
    if ((inst.flags & kFlagFusedCmp) && f_.insts[inst.a].op == Op::RegionValid) {
        const bool poll = (f_.insts[inst.a].imm & 1) != 0;
        const R rv = TakeInt(p);
        out_.patches.push_back(Patch{Patch::Adrp, e_.Pos(), env_.validityData});
        e_.Adrp(rv, 0);
        e_.LdSt(LS::LDRB, rv, rv, 0);
        if (!poll) {
            if (invert) JCbz(false, rv, trueTarget);
            else JCbnz(false, rv, trueTarget);
        } else if (invert) {
            JCbz(false, rv, trueTarget);
            e_.MovImm32(rv, f_.entryPc & kDispatchMask);
            e_.LdStReg(LS::LDR_W, rv, kTbl, rv);
            JCbz(false, rv, trueTarget);
        } else {
            const Label skip = e_.NewLabel();
            JCbz(false, rv, skip);
            e_.MovImm32(rv, f_.entryPc & kDispatchMask);
            e_.LdStReg(LS::LDR_W, rv, kTbl, rv);
            JCbnz(false, rv, trueTarget);
            e_.Bind(skip);
        }
    } else if ((inst.flags & kFlagFusedCmp) && f_.insts[inst.a].op == Op::CrBit) {
        const Inst& bit = f_.insts[inst.a];
        const Inst& cmp = f_.insts[bit.a];
        bool emitted = false;
        Cond c = Cond::EQ;
        if (cmp.op == Op::CmpF || cmp.op == Op::PsCmp0 || cmp.op == Op::PsCmp1) {
            const V a = cmp.op == Op::PsCmp1 ? UseVLane1(cmp.a, p) : UseV(cmp.a, p);
            const V b2 = cmp.op == Op::PsCmp1 ? UseVLane1(cmp.b, p) : UseV(cmp.b, p);
            e_.Fcmp(FSize::D, a, b2);
            switch (bit.imm & 3) {
                case 0: c = Cond::MI; break;
                case 1: c = Cond::GT; break;
                case 2: c = Cond::EQ; break;
                default: c = Cond::VS; break;
            }
        } else if ((f_.insts[cmp.a].flags & kFlagFusedCmp) && f_.insts[cmp.a].op == Op::And) {
            const Inst& an = f_.insts[cmp.a];
            const R x = UseI(an.a, p);
            const uint32_t mask = IsRemat(an.b) ? static_cast<uint32_t>(ConstOf(an.b)) : 0u;
            if (IsRemat(an.b) && mask != 0 && (mask & (mask - 1)) == 0) {
                const uint32_t bitPos = static_cast<uint32_t>(__builtin_ctz(mask));
                if (invert) JTbnz(x, bitPos, trueTarget);
                else JTbz(x, bitPos, trueTarget);
                emitted = true;
            } else {
                uint32_t enc = 0;
                if (IsRemat(an.b) && Emitter::EncodeLogicalImm(ConstOf(an.b) & 0xFFFFFFFFu, false, &enc))
                    e_.TstImm(false, x, ConstOf(an.b) & 0xFFFFFFFFu);
                else
                    e_.TstReg(false, x, UseI(an.b, p));
                c = Cond::EQ;
            }
        } else {
            const bool sgn = cmp.op == Op::CmpS;
            const R x = UseI(cmp.a, p);
            switch (bit.imm & 3) {
                case 0: c = sgn ? Cond::LT : Cond::LO; break;
                case 1: c = sgn ? Cond::GT : Cond::HI; break;
                case 2: c = Cond::EQ; break;
                default: c = sgn ? Cond::LT : Cond::LO; break;  // SO of a 32-bit compare is bit 59 = its sign = LT
            }
            const Cond eff = invert ? Invert(c) : c;
            if (IsRemat(cmp.b) && static_cast<uint32_t>(ConstOf(cmp.b)) == 0u) {
                if (eff == Cond::EQ) {
                    JCbz(false, x, trueTarget);
                    emitted = true;
                } else if (eff == Cond::NE) {
                    JCbnz(false, x, trueTarget);
                    emitted = true;
                } else if (sgn && eff == Cond::LT) {
                    JTbnz(x, 31, trueTarget);
                    emitted = true;
                } else if (sgn && eff == Cond::GE) {
                    JTbz(x, 31, trueTarget);
                    emitted = true;
                }
            }
            if (!emitted) {
                bool done = false;
                if (IsRemat(cmp.b)) {
                    const uint32_t k = static_cast<uint32_t>(ConstOf(cmp.b));
                    if (k < 0x1000u) {
                        e_.CmpImm(false, x, k);
                        done = true;
                    } else if (static_cast<uint32_t>(0 - k) < 0x1000u) {
                        e_.CmnImm(false, x, 0 - k);
                        done = true;
                    }
                }
                if (!done) e_.CmpReg(false, x, UseI(cmp.b, p));
            }
        }
        if (!emitted) JCond(invert ? Invert(c) : c, trueTarget);
    } else if (IsRemat(inst.a)) {
        if ((ConstOf(inst.a) != 0) != invert) e_.B(trueTarget);
    } else if (invert) {
        JCbz(false, UseI(inst.a, p), trueTarget);
    } else {
        JCbnz(false, UseI(inst.a, p), trueTarget);
    }
    if (invert) {
        EmitMoves(et);
        if (t != next) e_.B(blockLabel_[t]);
        return;
    }
    EmitMoves(ef);
    if (et) {
        e_.B(blockLabel_[fl]);
        e_.Bind(trueTarget);
        EmitMoves(et);
        if (t != next) e_.B(blockLabel_[t]);
    } else if (fl != next) {
        e_.B(blockLabel_[fl]);
    }
}

void Compiler::EmitInst(BlockId b, ValueId v, BlockId next) {
    const Inst& inst = f_.insts[v];
    const Op op = inst.op;
    switch (op) {
        case Op::ConstI32:
        case Op::ConstI64: {
            Pool p;
            const R d = DefI(v, p);
            MovConst(inst.type, d, ConstOf(v));
            return EndI(v, d);
        }
        case Op::ConstF64: {
            Pool p;
            const V d = DefV(v, p);
            if (inst.imm == 0) {
                e_.Movi2DZero(d);
            } else {
                const R t = TakeInt(p);
                e_.MovImm64(t, inst.imm);
                e_.FmovFromGpr(FSize::D, d, t);
            }
            return EndV(v, d);
        }
        case Op::LoadReg: {
            const Reg r = static_cast<Reg>(inst.imm);
            const uint32_t off = RegStateOffset(r), size = RegStateSize(r);
            Pool p;
            if (inst.type == Type::V128 || inst.type == Type::F64) {
                const V d = DefV(v, p);
                e_.LdSt(size == 16 ? LS::LDR_Q : LS::LDR_D, d, kCtx, off);
                return EndV(v, d);
            }
            const R d = DefI(v, p);
            e_.LdSt(size == 1 ? LS::LDRB : size == 4 ? LS::LDR_W : LS::LDR_X, d, kCtx, off);
            return EndI(v, d);
        }
        case Op::StoreReg: {
            const Reg r = static_cast<Reg>(inst.imm);
            if (const uint32_t gn = static_cast<uint32_t>(r) - static_cast<uint32_t>(Reg::Gqr0); gn < 8)
                return EmitGqrStore(v, inst, gn);  // the store plus the GQR table check (jit_abi.h)
            if (r == GprReg(2) || r == GprReg(13))
                return EmitGqrStore(v, inst, r == GprReg(2) ? 8u : 9u);  // SDA base table check
            const uint32_t off = RegStateOffset(r), size = RegStateSize(r);
            // A value homed in this register's field is already there (regalloc.h StateRemat).
            if (Loc(inst.a).kind == LocKind::StateRemat && Loc(inst.a).slot == inst.imm) return;
            Pool p;
            if (ClassOf(TypeOf(inst.a)) == RegClass::Vec) {
                const V s = UseV(inst.a, p);
                e_.LdSt(size == 16 ? LS::STR_Q : LS::STR_D, s, kCtx, off);
                return;
            }
            const R s = UseIZ(inst.a, p);
            e_.LdSt(size == 1 ? LS::STRB : size == 4 ? LS::STR_W : LS::STR_X, s, kCtx, off);
            return;
        }

        case Op::Add: case Op::Sub: case Op::Mul: case Op::MulHS: case Op::MulHU: case Op::DivS: case Op::DivU:
        case Op::And: case Op::Or: case Op::Xor: case Op::AndC: case Op::OrC: case Op::Nand: case Op::Nor:
        case Op::Eqv: case Op::Shl: case Op::Shr: case Op::Sar: case Op::ShlI: case Op::ShrI: case Op::SarI:
        case Op::RotlI: case Op::Rotl: case Op::Ubfx: case Op::Bfi:
        case Op::Cntlz: case Op::Extsb: case Op::Extsh: case Op::Neg: case Op::Not:
        case Op::Adde: case Op::CarryAdd: case Op::CarryAdde: case Op::CarrySar: case Op::CarrySarI:
        case Op::OvAdd: case Op::OvAdde: case Op::OvSub: case Op::OvMul: case Op::OvDivS: case Op::OvDivU:
            return EmitIntOp(v, inst);

        case Op::CmpS: case Op::CmpU: case Op::CrWithSo: case Op::CrBit: case Op::CrFromNibble:
        case Op::CrNibble: case Op::CrSetBit: case Op::Select: case Op::ZExt: case Op::Trunc: case Op::BitsToF64:
        case Op::F64ToBits:
            return EmitCrOp(v, inst);

        case Op::Load8: case Op::Load16: case Op::Load16S: case Op::Load32: case Op::Load64: case Op::LoadRev16:
        case Op::LoadRev32: case Op::LoadRev64:
            return (inst.flags & kFlagGuarded) ? EmitGLoad(v, inst) : EmitLoad(v, inst);
        case Op::Store8: case Op::Store16: case Op::Store32: case Op::Store64: case Op::StoreRev16:
        case Op::StoreRev32: case Op::StoreRev64:
            return (inst.flags & kFlagGuarded) ? EmitGStore(v, inst) : EmitStore(v, inst);
        case Op::StoreGuard: return EmitStoreGuard(v, inst);
        case Op::LoadGuard: return EmitLoadGuard(v, inst);
        case Op::Dcbz: return EmitDcbz(v, inst);
        case Op::Icbi: case Op::DcbFlush: return EmitInvalidate(v, inst);
        case Op::RegionValid: {  // the validity byte (as a call's return checks it); a poll: and the region's entry
            Pool p;
            const R d = DefI(v, p);
            out_.patches.push_back(Patch{Patch::Adrp, e_.Pos(), env_.validityData});
            e_.Adrp(d, 0);
            e_.LdSt(LS::LDRB, d, d, 0);
            if (inst.imm & 1) {  // still published (RequestStop unpublishes every entry, as invalidation does this one)
                const R t = TakeInt(p);
                e_.MovImm32(t, f_.entryPc & kDispatchMask);
                e_.LdStReg(LS::LDR_W, t, kTbl, t);
                e_.CmpImm(false, t, 0);
                e_.Csel(false, d, d, ZR, Cond::NE);
            }
            EndI(v, d);
            return;
        }

        case Op::FNeg: case Op::FAbs: case Op::FNabs: case Op::FSel: case Op::CmpF: case Op::PsNeg: case Op::PsAbs:
        case Op::PsNabs: case Op::PsSel: case Op::PsMerge00: case Op::PsMerge01: case Op::PsMerge10:
        case Op::PsMerge11: case Op::PsCmp0: case Op::PsCmp1: case Op::Ps0: case Op::Ps1: case Op::InsertPs0:
        case Op::Dup: case Op::MakePair:
            return EmitFpOp(v, inst);
        case Op::FAdd: case Op::FSub: case Op::FMul: case Op::FDiv: case Op::FAddS: case Op::FSubS:
        case Op::FMulS: case Op::FDivS: case Op::FMadd: case Op::FMsub: case Op::FNmadd: case Op::FNmsub:
        case Op::FMaddS: case Op::FMsubS: case Op::FNmaddS: case Op::FNmsubS:
        case Op::FRsp: case Op::SingleToDouble: case Op::DoubleToSingle:
        case Op::PsqUnpackF64: case Op::PsqUnpackF32: case Op::PsqPackF64: case Op::PsqPackF32:
            return EmitNativeFp(v, inst);
        case Op::FCtiw: case Op::FCtiwz:
            return EmitCtiw(v, inst);
        case Op::FRsqrte:
            return EmitFRsqrte(v, inst);
        case Op::FRes:
            return EmitFRes(v, inst);
        case Op::PsAdd: case Op::PsSub: case Op::PsMul: case Op::PsDiv: case Op::PsMuls0: case Op::PsMuls1:
        case Op::PsMadd: case Op::PsMsub: case Op::PsNmadd: case Op::PsNmsub: case Op::PsMadds0: case Op::PsMadds1:
        case Op::PsSum0: case Op::PsSum1:
            return EmitNativePair(v, inst);

        case Op::Jump: {
            const BlockId t = static_cast<BlockId>(inst.imm);
            EmitMoves(a_.FindEdge(b, 0));
            if (t != next) e_.B(blockLabel_[t]);
            return;
        }
        case Op::Branch: return EmitBranch(b, inst, next);
        case Op::Exit: {
            const uint32_t target = static_cast<uint32_t>(inst.imm);
            if (!guest::IsFetchable(target)) return EmitHostExit(static_cast<uint32_t>(ExitReason::Invalid), target);
            return DispatchConst(target, needX30_);
        }
        case Op::ExitIndirect: {
            LoadTargetW0(inst.a);
            return DispatchW0(needX30_);
        }
        case Op::Return: {
            LoadTargetW0(inst.a);
            e_.LdStPair(LSP::LDP_X, 17, 30, SP, 0);
            e_.CmpReg(false, 17, kNpc);
            if (splitCold_)
                JCondStub(Cond::NE, env_.stubs.helpers[kStubDispatch]);
            else
                JCond(Cond::NE, NewCold(ColdKind::RetMismatch, v, Label{}));
            e_.AddImm(true, SP, SP, 16);
            e_.Ret();
            return;
        }
        case Op::Call:
        case Op::CallIndirect: {
            const uint32_t retPc = op == Op::Call ? static_cast<uint32_t>(inst.imm >> 32) : static_cast<uint32_t>(inst.imm);
            const BlockId cont = op == Op::Call ? inst.a : inst.b;
            if (op == Op::Call) {
                const uint32_t target = static_cast<uint32_t>(inst.imm);
                if (!guest::IsFetchable(target))
                    return EmitHostExit(static_cast<uint32_t>(ExitReason::Invalid), target);
                e_.MovImm32(kNpc, target);
            } else {
                LoadTargetW0(inst.a);
            }
            if (!stackCheckedAtEntry_) {
                e_.LdSt(LS::LDR_X, 16, kCtx, kOffStackLimit);
                e_.CmpExt(true, SP, 16, Ext::UXTX);
                if (splitCold_)
                    JCondStub(Cond::LS, env_.stubs.helpers[kStubReset]);
                else
                    JCond(Cond::LS, NewCold(ColdKind::CallReset, v, Label{}));
            }
            if (op == Op::CallIndirect) {
                e_.EorImm(false, 16, kNpc, guest::kFetchBase);
                e_.TstImm(false, 16, ~uint32_t{guest::kFetchSize - 1});
                if (splitCold_)
                    JCondStub(Cond::NE, env_.stubs.helpers[kStubFetchExit]);
                else
                    JCond(Cond::NE, FetchExitLabel());
                e_.MovImm32(17, retPc);
                e_.LdStPre(LS::STR_X, 17, SP, -16);
                e_.LdStReg(LS::LDR_W, 16, kTbl, 16);
                e_.AddReg(true, 16, kCode, 16);
            } else {
                e_.MovImm32(17, retPc);
                e_.LdStPre(LS::STR_X, 17, SP, -16);
                if (env_.linkSlot != nullptr) {
                    EmitLoadLinkSlot(16, static_cast<uint32_t>(inst.imm));
                } else {
                    e_.MovImm32(16, static_cast<uint32_t>(inst.imm) & kDispatchMask);
                    e_.LdStReg(LS::LDR_W, 16, kTbl, 16);
                    e_.AddReg(true, 16, kCode, 16);
                }
            }
            e_.Blr(16);
            // back from the callee: is this region still valid?
            out_.patches.push_back(Patch{Patch::Adrp, e_.Pos(), env_.validityData, inCold_});
            e_.Adrp(16, 0);
            e_.LdSt(LS::LDRB, 16, 16, 0);
            JCbz(false, 16, NewCold(ColdKind::Stale, v, Label{}, retPc));
            if (cont != next) e_.B(blockLabel_[cont]);
            return;
        }
        case Op::HostExit:
            return EmitHostExit(static_cast<uint32_t>(inst.imm & 0xFF), static_cast<uint32_t>(inst.imm >> 32));
        case Op::PsqLoad: case Op::PsqLoadK: return EmitPsqLoad(v, inst);
        case Op::PsqStore: case Op::PsqStoreK: return EmitPsqStore(v, inst);
        default: return EmitThunkOp(v, inst);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// cold paths

void Compiler::EmitCold(const Cold& c) {
    if (!splitCold_) e_.Bind(c.entry);
    switch (c.kind) {
        case ColdKind::SlowStore:
            EmitSlowStoreCall(c.v);
            ReturnToHot(c);
            return;
        case ColdKind::PageCross:
            Fail("a64: unexpected PageCross cold");
            return;
        case ColdKind::CallReset:
            if (c.aux != 0) e_.MovImm32(kNpc, f_.entryPc);
            JumpToStub(env_.stubs.helpers[kStubReset]);
            return;
        case ColdKind::Stale:
            e_.MovImm32(kNpc, c.aux);
            JumpToStub(env_.stubs.helpers[kStubDispatch]);
            return;
        case ColdKind::InterpExit:
            JumpToStub(env_.stubs.helpers[kStubInterpExit]);
            return;
        case ColdKind::RetMismatch:
            JumpToStub(env_.stubs.helpers[kStubDispatch]);
            return;
        case ColdKind::PsqStub: {
            const Inst& inst = f_.insts[c.v];
            const bool w = c.aux & 1;
            if (!(c.aux & 2)) {  // load: w16 / w17 were set before the branch
                BlStub(w ? kStubPsqLoad1 : kStubPsqLoad0);
                e_.MovV(c.reg, 31);
            } else {  // store: v31 = the pair, w17 = the GQR, w16 = the address
                Pool q;
                e_.MovV(31, UseV(inst.b, q));
                Pool qg;
                qg.i = 2;
                const R g = UseI(inst.c, qg);
                if (g != 17) e_.Mov(false, 17, g);
                Pool qa;
                qa.i = 2;
                Addr(16, inst.a, qa);
                BlStub(w ? kStubPsqStore1 : kStubPsqStore0);
            }
            ReturnToHot(c);
            return;
        }
        case ColdKind::PsqSlowStore: {  // the store helper: w16 = address, x17 = the value
            e_.Mov(true, 17, 16);
            Pool q;
            q.i = 2;
            Addr(16, f_.insts[c.v].a, q);
            BlStub(c.aux == 1 ? kStubStore1 : c.aux == 2 ? kStubStore2 : c.aux == 4 ? kStubStore4 : kStubStore8);
            ReturnToHot(c);
            return;
        }
        case ColdKind::PsqThunk:
            EmitThunkOp(c.v, f_.insts[c.v]);
            ReturnToHot(c);
            return;
        case ColdKind::GqrWrite:
            e_.Movz(false, 16, static_cast<uint16_t>(c.aux));
            BlStub(kStubGqrWrite);
            ReturnToHot(c);
            return;
        case ColdKind::FpSlow: {
            const Inst& inst = f_.insts[c.v];
            if (inst.op == Op::SingleToDouble) {
                Pool q;
                q.i = 1;  // reserve x16
                const R s = UseI(inst.a, q);
                if (s != 16) e_.Mov(false, 16, s);
                BlStub(kStubSingleNaN);
                e_.FmovFromGpr(FSize::D, c.reg, 16);
                ReturnToHot(c);
                return;
            }
            if (inst.op == Op::DoubleToSingle) {
                Pool q;
                const V a = UseV(inst.a, q);
                e_.FmovToGpr(FSize::D, 16, a);
                e_.Ubfx(true, 17, 16, 52, 11);
                BlStub(kStubDoubleToSingle);
                if (c.reg != 16) e_.Mov(false, c.reg, 16);
                ReturnToHot(c);
                return;
            }
            Pool p;
            EmitFpThunkCall(c.v, c.reg, p);
            ReturnToHot(c);
            return;
        }
        case ColdKind::GuardFail: {
            // The token "every member takes the complete store": bit 63 over the guest address of the first byte.
            const Inst& g = f_.insts[c.v];
            const uint32_t lo = static_cast<uint32_t>(GuardLo(g));
            if (IsRemat(g.a)) {
                e_.MovImm64(c.reg, (uint64_t{1} << 63) | static_cast<uint32_t>(ConstOf(g.a) + lo));
            } else {
                // The guard's scratch registers are dead here: only c.reg (the result) and the base matter.
                const Location& l = Loc(g.a);
                R rb = c.reg;
                if (l.kind == LocKind::Int)
                    rb = l.reg;
                else
                    LoadMem(Type::I32, false, c.reg, l);
                if (!e_.TryAddImm(false, c.reg, rb, static_cast<int32_t>(lo))) {
                    R t = kIntScratch[0];
                    for (R s : kIntScratch)
                        if (s != c.reg && s != rb) t = s;
                    e_.MovImm32(t, lo);
                    e_.AddReg(false, c.reg, rb, t);
                }
                e_.OrrImm(true, c.reg, c.reg, uint64_t{1} << 63);
            }
            ReturnToHot(c);
            return;
        }
        case ColdKind::SlowGStoreRun: {
            for (ValueId v : coldRuns_[c.aux]) EmitSlowStoreCall(v);
            ReturnToHot(c);
            return;
        }
    }
}

bool Compiler::Run(std::string* error) {
    blockLabel_.assign(f_.blocks.size(), Label{});
    for (BlockId b = 0; b < f_.blocks.size(); ++b) blockLabel_[b] = e_.NewLabel();
    useCount_.assign(f_.insts.size(), 0);
    skipDef_.assign(f_.insts.size(), 0);
    fusedStoreVal_.assign(f_.insts.size(), kNoValue);
    for (BlockId b : a_.order) {
        const size_t np = f_.blocks[b].preds.size();
        for (ValueId v : f_.blocks[b].insts) {
            const Inst& in = f_.insts[v];
            if (CallsHost(in)) needX30_ = true;
            if (in.op == Op::Phi) {
                if (a_.loc[v].kind == LocKind::None) continue;
                for (size_t pi = 0; pi < np; ++pi) {
                    const ValueId a = f_.phiArgs[in.imm + pi];
                    if (a < useCount_.size()) ++useCount_[a];
                }
            } else {
                ValueId ops[3];
                const uint32_t n = ValueOperands(in, ops);
                for (uint32_t k = 0; k < n; ++k)
                    if (ops[k] < useCount_.size()) ++useCount_[ops[k]];
            }
        }
    }

    // Region entry (jit_abi.h): every region may be entered by a guest call.
    e_.LdSt(LS::STR_X, 30, SP, 8);
    if (!env_.isOriginal && guest::IsFetchable(f_.entryPc)) {
        uint32_t callSites = 0;
        for (BlockId b : a_.order) {
            const auto& bi = f_.blocks[b].insts;
            if (bi.empty()) continue;
            const Inst& term = f_.insts[bi.back()];
            if (term.op == Op::CallIndirect ||
                (term.op == Op::Call && guest::IsFetchable(static_cast<uint32_t>(term.imm))))
                ++callSites;
        }
        if (callSites >= 2) {
            stackCheckedAtEntry_ = true;
            e_.LdSt(LS::LDR_X, 16, kCtx, kOffStackLimit);
            e_.CmpExt(true, SP, 16, Ext::UXTX);
            JCond(Cond::LS, NewCold(ColdKind::CallReset, 0, Label{}, 1));
        }
    }
    for (size_t i = 0; i < a_.order.size(); ++i) {
        const BlockId b = a_.order[i];
        const BlockId next = i + 1 < a_.order.size() ? a_.order[i + 1] : kNoBlock;
        ScanBlockFusions(b);
        e_.Bind(blockLabel_[b]);
        const auto& binsts = f_.blocks[b].insts;
        auto isZeroEmit = [&](ValueId ev) -> bool {
            const Inst& ein = f_.insts[ev];
            if (ein.op == Op::Phi) return true;
            if (ev < skipDef_.size() && skipDef_[ev]) return true;
            if (!HasEffect(ein)) {
                const LocKind k = a_.loc[ev].kind;
                if (k == LocKind::None || k == LocKind::Remat) return true;
                if (k == LocKind::StateRemat && ein.op == Op::LoadReg) return true;
            }
            return false;
        };
        for (size_t ii = 0; ii < binsts.size() && !err_; ++ii) {
            const ValueId v = binsts[ii];
            const Inst& inst = f_.insts[v];
            if (isZeroEmit(v)) continue;
            // NEON 16-byte contiguous guarded Load32 -> State::gpr / Spill batch (_restgpr / lmw):
            // LDR Q + REV32.16B + STR Q (3 instructions, zero shuffle mask).
            if (IsGuardedLoad(inst) && inst.op == Op::Load32 && Loc(inst.a).kind == LocKind::Int &&
                ii + 4 <= binsts.size()) {
                uint32_t off0 = 0;
                if (CtxMemOffset(Loc(v), &off0)) {
                    const int64_t rel0 = static_cast<int64_t>(inst.imm);
                    bool ok = true;
                    for (size_t j = 1; j < 4; ++j) {
                        const ValueId ev = binsts[ii + j];
                        const Inst& ein = f_.insts[ev];
                        uint32_t offj = 0;
                        if (!IsGuardedLoad(ein) || ein.op != Op::Load32 || ein.a != inst.a ||
                            static_cast<int64_t>(ein.imm) != rel0 + static_cast<int64_t>(4 * j) ||
                            !CtxMemOffset(Loc(ev), &offj) || offj != off0 + static_cast<uint32_t>(4 * j)) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        Pool p;
                        const V tv = TakeVec(p);
                        EmitLdStOffset(LS::LDR_Q, tv, Loc(inst.a).reg, rel0, p);
                        e_.Rev32_16B(tv, tv);
                        EmitLdStOffset(LS::STR_Q, tv, kCtx, off0, p);
                        ii += 3;
                        continue;
                    }
                }
            }
            // NEON fused single-use Load64 -> PsqUnpackF64 / BitsToF64 or Load32 -> SingleToDouble(nosnan).
            if ((inst.op == Op::Load64 || inst.op == Op::Load32) && v < useCount_.size() && useCount_[v] == 1 &&
                Loc(v).kind != LocKind::StateRemat) {
                size_t jj = ii + 1;
                while (jj < binsts.size() && isZeroEmit(binsts[jj])) ++jj;
                if (jj < binsts.size() && TryEmitFusedLoadFp(v, binsts[jj])) {
                    ii = jj;
                    continue;
                }
            }
            // Pair adjacent aligned 32-bit or 64-bit guarded Loads sharing a register-resident LoadGuard into one LDP.
            if (IsGuardedLoad(inst) && Loc(v).kind == LocKind::Int && Loc(inst.a).kind == LocKind::Int &&
                ii + 1 < binsts.size()) {
                const ValueId v2 = binsts[ii + 1];
                const Inst& inst2 = f_.insts[v2];
                if (IsGuardedLoad(inst2) && inst2.a == inst.a && Loc(v2).kind == LocKind::Int) {
                    const R hp = Loc(inst.a).reg;
                    const R d0 = Loc(v).reg, d1 = Loc(v2).reg;
                    const bool pair32 = (inst.op == Op::Load32 || inst.op == Op::LoadRev32) &&
                                        (inst2.op == Op::Load32 || inst2.op == Op::LoadRev32) &&
                                        inst2.imm == inst.imm + 4 && (inst.imm & 3) == 0 && inst.imm <= 252;
                    const bool pair64 = (inst.op == Op::Load64 || inst.op == Op::LoadRev64) &&
                                        (inst2.op == Op::Load64 || inst2.op == Op::LoadRev64) &&
                                        inst2.imm == inst.imm + 8 && (inst.imm & 7) == 0 && inst.imm <= 504;
                    if ((pair32 || pair64) && d0 != d1 && d0 != hp && d1 != hp) {
                        e_.LdStPair(pair32 ? LSP::LDP_W : LSP::LDP_X, d0, d1, hp, static_cast<int32_t>(inst.imm));
                        if (inst.op == Op::Load32) e_.Rev(false, d0, d0);
                        else if (inst.op == Op::Load64) e_.Rev(true, d0, d0);
                        if (inst2.op == Op::Load32) e_.Rev(false, d1, d1);
                        else if (inst2.op == Op::Load64) e_.Rev(true, d1, d1);
                        ++ii;
                        continue;
                    }
                }
            }
            if (IsGuardedStore(inst) && Loc(inst.a).kind == LocKind::Int) {
                std::vector<ValueId> srun;
                srun.push_back(v);
                size_t end = ii + 1;
                size_t lastStoreEnd = end;
                while (end < binsts.size()) {
                    const ValueId ev = binsts[end];
                    const Inst& ein = f_.insts[ev];
                    if (IsGuardedStore(ein) && ein.a == inst.a) {
                        srun.push_back(ev);
                        ++end;
                        lastStoreEnd = end;
                    } else if (isZeroEmit(ev)) {
                        ++end;
                    } else {
                        break;
                    }
                }
                if (srun.size() >= 2) {
                    EmitGStoreRun(inst.a, srun.data(), static_cast<uint32_t>(srun.size()));
                    ii = lastStoreEnd - 1;
                    continue;
                }
            }
            EmitInst(b, v, next);
        }
        if (err_) break;
    }
    if (splitCold_) {
        if (err_) {
            if (error) *error = err_;
            return false;
        }
        if (!e_.Finish() || !e_.ok()) {
            out_.rangeError = e_.rangeError();
            if (error) *error = e_.error();
            return false;
        }
        for (Cold& c : colds_)
            if (c.back.valid()) c.backPos = e_.LabelPos(c.back);
        out_.e = std::move(e_);
        e_.Clear();
        if (!colds_.empty()) {
            inCold_ = true;
            std::vector<uint32_t> coldPos(colds_.size(), 0);
            for (size_t i = 0; i < colds_.size() && !err_; ++i) {
                coldPos[i] = e_.Pos();
                EmitCold(colds_[i]);
            }
            if (err_) {
                if (error) *error = err_;
                return false;
            }
            if (!e_.Finish() || !e_.ok()) {
                out_.rangeError = e_.rangeError();
                if (error) *error = e_.error();
                return false;
            }
            out_.cold = std::move(e_);
            for (Patch& p : out_.patches)
                if (p.kind == Patch::HotToColdB26) p.aux = coldPos[p.aux];
        }
        return true;
    }
    // Single-buffer path (arenas > 128 MiB): cold stubs appended after the last hot block.
    for (size_t i = 0; i < colds_.size() && !err_; ++i) EmitCold(colds_[i]);
    if (fetchExitLabel_.valid() && !err_) {
        e_.Bind(fetchExitLabel_);
        JumpToStub(env_.stubs.helpers[kStubFetchExit]);
    }
    if (err_) {
        if (error) *error = err_;
        return false;
    }
    if (!e_.Finish() || !e_.ok()) {
        out_.rangeError = e_.rangeError();
        if (error) *error = e_.error();
        return false;
    }
    out_.e = std::move(e_);
    return true;
}

}  // namespace

bool CompileRegion(const Function& f, const Allocation& a, const backend::RegionEnv& env, const A64Options& options,
                   uint64_t codeCapacity, bool far, RegionCode& out, std::string* error) {
    out.e.Clear();
    out.cold.Clear();
    out.patches.clear();
    out.rangeError = false;
    Compiler c(f, a, env, options, codeCapacity, far, out);
    return c.Run(error);
}

}  // namespace poyo::a64
