#include "ir/ir_interp.h"

#include "base/base.h"
#include "interp/interp.h"
#include "ir/analysis.h"
#include "ir/eval.h"
#include "ir/helpers.h"
#include "ir/regalloc.h"
#include "isa/fp.h"
#include "isa/fpenv.h"
#include "mem/guest_map.h"

#include <cstring>
#include <vector>

namespace poyo::ir {
namespace {

struct Val {
    uint64_t lo = 0;
    uint64_t hi = 0;
};

double D(uint64_t bits) { return BitCast<double>(bits); }
uint64_t B(double d) { return BitCast<uint64_t>(d); }
isa::Pair P(const Val& v) { return isa::Pair{D(v.lo), D(v.hi)}; }
Val V(isa::Pair p) { return Val{B(p.ps0), B(p.ps1)}; }

Val LoadRegValue(const State& s, Reg r) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&s) + RegStateOffset(r);
    Val v;
    switch (RegStateSize(r)) {
        case 1: v.lo = *p; break;
        case 4: {
            uint32_t x;
            std::memcpy(&x, p, 4);
            v.lo = x;
            break;
        }
        case 8: std::memcpy(&v.lo, p, 8); break;
        default:
            std::memcpy(&v.lo, p, 8);
            std::memcpy(&v.hi, p + 8, 8);
            break;
    }
    return v;
}

void StoreRegValue(State& s, Reg r, const Val& v) {
    uint8_t* p = reinterpret_cast<uint8_t*>(&s) + RegStateOffset(r);
    switch (RegStateSize(r)) {
        case 1: *p = static_cast<uint8_t>(v.lo); break;
        case 4: {
            const uint32_t x = static_cast<uint32_t>(v.lo);
            std::memcpy(p, &x, 4);
            break;
        }
        case 8: std::memcpy(p, &v.lo, 8); break;
        default:
            std::memcpy(p, &v.lo, 8);
            std::memcpy(p + 8, &v.hi, 8);
            break;
    }
}

isa::Pair PsOp(Op op, isa::Pair a, isa::Pair b, isa::Pair c) {
    // Operand naming follows ir.h: (a, c, b) for the fused forms, i.e. fields a, b, c = guest a, c, b.
    switch (op) {
        case Op::PsAdd: return isa::PsAdd(a, b);
        case Op::PsSub: return isa::PsSub(a, b);
        case Op::PsMul: return isa::PsMul(a, b);
        case Op::PsDiv: return isa::PsDiv(a, b);
        case Op::PsMadd: return isa::PsMadd(a, b, c);
        case Op::PsMsub: return isa::PsMsub(a, b, c);
        case Op::PsNmadd: return isa::PsNmadd(a, b, c);
        case Op::PsNmsub: return isa::PsNmsub(a, b, c);
        case Op::PsMadds0: return isa::PsMadds0(a, b, c);
        case Op::PsMadds1: return isa::PsMadds1(a, b, c);
        case Op::PsMuls0: return isa::PsMuls0(a, b);
        case Op::PsMuls1: return isa::PsMuls1(a, b);
        case Op::PsSum0: return isa::PsSum0(a, b, c);
        case Op::PsSum1: return isa::PsSum1(a, b, c);
        case Op::PsSel: return isa::PsSel(a, b, c);
        case Op::PsRes: return isa::PsRes(a);
        case Op::PsRsqrte: return isa::PsRsqrte(a);
        case Op::PsNeg: return isa::PsNeg(a);
        case Op::PsAbs: return isa::PsAbs(a);
        case Op::PsNabs: return isa::PsNabs(a);
        case Op::PsMerge00: return isa::PsMerge00(a, b);
        case Op::PsMerge01: return isa::PsMerge01(a, b);
        case Op::PsMerge10: return isa::PsMerge10(a, b);
        case Op::PsMerge11: return isa::PsMerge11(a, b);
        default: return a;
    }
}

double FOp(Op op, double a, double b, double c) {
    switch (op) {
        case Op::FAdd: return isa::FAdd(a, b);
        case Op::FSub: return isa::FSub(a, b);
        case Op::FMul: return isa::FMul(a, b);
        case Op::FDiv: return isa::FDiv(a, b);
        case Op::FAddS: return isa::FAddS(a, b);
        case Op::FSubS: return isa::FSubS(a, b);
        case Op::FMulS: return isa::FMulS(a, b);
        case Op::FDivS: return isa::FDivS(a, b);
        case Op::FMadd: return isa::FMadd(a, b, c);
        case Op::FMsub: return isa::FMsub(a, b, c);
        case Op::FNmadd: return isa::FNmadd(a, b, c);
        case Op::FNmsub: return isa::FNmsub(a, b, c);
        case Op::FMaddS: return isa::FMaddS(a, b, c);
        case Op::FMsubS: return isa::FMsubS(a, b, c);
        case Op::FNmaddS: return isa::FNmaddS(a, b, c);
        case Op::FNmsubS: return isa::FNmsubS(a, b, c);
        case Op::FNeg: return isa::FNeg(a);
        case Op::FAbs: return isa::FAbs(a);
        case Op::FNabs: return isa::FNabs(a);
        case Op::FSel: return isa::FSel(a, b, c);
        case Op::FRsp: return isa::FRsp(a);
        case Op::FRes: return isa::FRes(a);
        case Op::FRsqrte: return isa::FRsqrte(a);
        case Op::FCtiw: return isa::FCtiw(a);
        case Op::FCtiwz: return isa::FCtiwz(a);
        default: return a;
    }
}

IrResult Leave(State& s, IrExitKind kind, uint32_t target, uint64_t steps) {
    IrResult r;
    r.kind = kind;
    r.target = target;
    r.steps = steps;
    s.pc = target;
    return r;
}

// A transfer to guest code (Exit*, Return, Call*): the fetch at the target happens first, and outside the fetchable
// range (guest_map.h IsFetchable) it is a HostExit Invalid at the target, as the backends' dispatch makes it (a
// Call's LR was stored before the terminator, so State matches the interpreter's after the branch).
IrResult Transfer(State& s, IrExitKind kind, uint32_t target, uint64_t steps) {
    if (guest::IsFetchable(target)) return Leave(s, kind, target, steps);
    IrResult r = Leave(s, IrExitKind::HostExit, target, steps);
    r.reason = ExitReason::Invalid;
    return r;
}


// Plain SSA values.
struct SsaStore {
    const Function& f;
    std::vector<Val> vals;
    std::vector<Val> tmp;
    explicit SsaStore(const Function& fn) : f(fn), vals(fn.insts.size()) {}
    Val Get(ValueId v) const { return v < vals.size() ? vals[v] : Val{}; }
    void Set(ValueId v, const Val& x) { vals[v] = x; }
    bool Skip(ValueId) const { return false; }
    void After(ValueId, const Inst&) {}
    uint32_t BranchCond(const Inst&, const Val& a, const IrInterpOptions&) const { return static_cast<uint32_t>(a.lo); }
    // Phis read their arguments in parallel on the edge.
    void Edge(BlockId from, uint32_t, BlockId to) {
        const Block& block = f.blocks[to];
        const uint32_t k = PredIndex(f, to, from);
        tmp.clear();
        for (ValueId v : block.insts) {
            const Inst& inst = f.insts[v];
            if (inst.op != Op::Phi) break;
            tmp.push_back(vals[f.phiArgs[inst.imm + k]]);
        }
        for (size_t i = 0; i < tmp.size(); ++i) vals[block.insts[i]] = tmp[i];
    }
};

// Values in the locations of an Allocation, as compiled code keeps them.
struct AllocStore {
    static constexpr uint64_t kPoison = 0xBAD0BAD0BAD0BAD0ull;
    const Function& f;
    const Allocation& a;
    const TargetRegs& t;
    State& state;  // StateRemat (State home) operands read the register's field at the use; homed results write it
    Val intRegs[64];
    Val vecRegs[64];
    Val scratch[2];
    std::vector<uint8_t> spill;
    AllocStore(const Function& fn, const Allocation& al, const TargetRegs& tr, State& st)
        : f(fn), a(al), t(tr), state(st) {
        for (Val& v : intRegs) v = Val{kPoison, kPoison};
        for (Val& v : vecRegs) v = Val{kPoison, kPoison};
        scratch[0] = scratch[1] = Val{kPoison, kPoison};
        spill.assign(al.spillBytesUsed + 16, 0xA5);
    }
    Val Read(const Location& l, Type type, ValueId v) const {
        Val x{kPoison, kPoison};
        switch (l.kind) {
            case LocKind::Int: x = intRegs[l.reg]; break;
            case LocKind::Vec: x = vecRegs[l.reg]; break;
            case LocKind::Scratch: x = scratch[ClassOf(type) == RegClass::Int ? 0 : 1]; break;
            case LocKind::Spill:
                std::memcpy(&x.lo, &spill[l.slot], 8);
                if (type == Type::V128) std::memcpy(&x.hi, &spill[l.slot + 8], 8);
                break;
            case LocKind::Remat: x = Val{f.insts[v].imm, 0}; break;
            case LocKind::StateRemat: x = LoadRegValue(state, static_cast<Reg>(l.slot)); break;
            case LocKind::None: break;
        }
        if (type == Type::I32) x.lo &= 0xFFFFFFFFu;
        return x;
    }
    void Write(const Location& l, Type type, const Val& x) {
        switch (l.kind) {
            case LocKind::Int: intRegs[l.reg] = x; break;
            case LocKind::Vec: vecRegs[l.reg] = x; break;
            case LocKind::Scratch: scratch[ClassOf(type) == RegClass::Int ? 0 : 1] = x; break;
            case LocKind::Spill:
                std::memcpy(&spill[l.slot], &x.lo, 8);
                if (type == Type::V128) std::memcpy(&spill[l.slot + 8], &x.hi, 8);
                break;
            case LocKind::StateRemat: StoreRegValue(state, static_cast<Reg>(l.slot), x); break;
            default: break;
        }
    }
    Val Get(ValueId v) const {
        const Inst& inst = f.insts[v];
        // A fused address (no code of its own): as a backend does, add its operands at the load / store.
        if ((inst.flags & kFlagFusedAddr) && inst.op == Op::Add && a.loc[v].kind == LocKind::None)
            return Val{(Get(inst.a).lo + Get(inst.b).lo) & 0xFFFFFFFFu, 0};
        return Read(a.loc[v], inst.type, v);
    }
    void Set(ValueId v, const Val& x) { Write(a.loc[v], f.insts[v].type, x); }
    // The backend contract: no code for values without a location unless the instruction has an effect.
    bool Skip(ValueId v) const {
        const Inst& inst = f.insts[v];
        if ((inst.flags & (kFlagSideEffect | kFlagBarrier)) || (GetOpInfo(inst.op).flags & kOpSideEffect) ||
            IsTerminator(inst.op))
            return false;
        const LocKind k = a.loc[v].kind;
        // A LoadReg homed in its own field: State already holds it. Other homed values are computed and stored.
        return k == LocKind::None || k == LocKind::Remat || (k == LocKind::StateRemat && inst.op == Op::LoadReg);
    }
    void After(ValueId, const Inst& inst) {
        if (!t.IsCall(inst.op)) return;
        for (uint32_t r = 0; r < 64; ++r) {
            if ((t.intCallerSaved >> r) & 1) intRegs[r] = Val{kPoison ^ r, kPoison};
            if ((t.vecCallerSaved >> r) & 1) vecRegs[r] = Val{kPoison ^ r, kPoison};
        }
    }
    uint32_t BranchCond(const Inst& inst, const Val& a, const IrInterpOptions& options) const {
        if (!(inst.flags & kFlagFusedCmp)) return static_cast<uint32_t>(a.lo);
        const Inst& cond = f.insts[inst.a];
        if (cond.op == Op::RegionValid)
            return !options.valid || options.valid(options.validUser, (cond.imm & 1) != 0) ? 1u : 0u;
        // As a backend does: compare the operands at the branch; the CrBit (and fused And) has no code.
        const Inst& cmp = f.insts[cond.a];
        uint64_t crv = 0;
        if (cmp.op == Op::CmpF) {
            crv = static_cast<uint64_t>(isa::CmpF(D(Get(cmp.a).lo), D(Get(cmp.b).lo)));
        } else if (cmp.op == Op::PsCmp0) {
            crv = static_cast<uint64_t>(isa::PsCmp0(P(Get(cmp.a)), P(Get(cmp.b))));
        } else if (cmp.op == Op::PsCmp1) {
            crv = static_cast<uint64_t>(isa::PsCmp1(P(Get(cmp.a)), P(Get(cmp.b))));
        } else if ((f.insts[cmp.a].flags & kFlagFusedCmp) && f.insts[cmp.a].op == Op::And) {
            const Inst& an = f.insts[cmp.a];
            const uint64_t masked = EvalPure(Op::And, Get(an.a).lo, Get(an.b).lo, 0, 0);
            crv = EvalPure(cmp.op, masked, 0, 0, 0);
        } else {
            crv = EvalPure(cmp.op, Get(cmp.a).lo, Get(cmp.b).lo, 0, 0);
        }
        return static_cast<uint32_t>(EvalPure(Op::CrBit, crv, 0, 0, cond.imm));
    }
    void Edge(BlockId from, uint32_t succ, BlockId) {
        const EdgeMoves* e = a.FindEdge(from, succ);
        if (!e) return;
        for (uint32_t i = 0; i < e->count; ++i) {
            const Move& m = a.moves[e->first + i];
            Write(m.to, m.type, Read(m.from, m.type, m.value));
        }
    }
};

template <typename Store>
IrResult Run(const Function& f, State& s, const Bus& bus, BlockId start, const IrInterpOptions& options, Store& st) {
    uint64_t steps = 0;
    BlockId b = start;
    while (true) {
        const Block& block = f.blocks[b];
        if (options.onBlock) options.onBlock(options.onBlockUser, f, b, s);
        for (uint32_t i = 0; i < block.insts.size(); ++i) {
            const ValueId v = block.insts[i];
            const Inst& inst = f.insts[v];
            if (inst.op == Op::Phi) continue;  // assigned on the edge (Store::Edge)
            if (++steps > options.maxSteps) {
                IrResult r;
                r.kind = IrExitKind::StepLimit;
                r.steps = steps;
                return r;
            }
            if (st.Skip(v)) continue;
            Val a, bv, cv;
            {
                const OpInfo& info = GetOpInfo(inst.op);
                const ValueId fields[3] = {inst.a, inst.b, inst.c};
                Val* outs[3] = {&a, &bv, &cv};
                for (uint32_t k = 0; k < 3; ++k) {
                    const bool isValue = inst.op == Op::CallHelper
                                             ? fields[k] != kNoValue
                                             : (k < info.numOperands && info.operands[k] != OperandKind::Block);
                    if (isValue) *outs[k] = st.Get(fields[k]);
                }
            }
            Val out;
            const uint32_t addr =
                static_cast<uint32_t>(a.lo) + ((inst.flags & kFlagGuarded) ? static_cast<uint32_t>(inst.imm) : 0u);
            switch (inst.op) {
                case Op::LoadReg: out = LoadRegValue(s, static_cast<Reg>(inst.imm)); break;
                case Op::StoreReg: StoreRegValue(s, static_cast<Reg>(inst.imm), a); break;
                case Op::Select: out = static_cast<uint32_t>(a.lo) ? bv : cv; break;

                case Op::Load8: out.lo = BusRead8(bus, addr); break;
                case Op::Load16: out.lo = BusRead16(bus, addr); break;
                case Op::Load16S: out.lo = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(BusRead16(bus, addr)))); break;
                case Op::Load32: out.lo = BusRead32(bus, addr); break;
                case Op::Load64: out.lo = BusRead64(bus, addr); break;
                case Op::LoadRev16: out.lo = Bswap16(BusRead16(bus, addr)); break;
                case Op::LoadRev32: out.lo = Bswap32(BusRead32(bus, addr)); break;
                case Op::LoadRev64: out.lo = Bswap64(BusRead64(bus, addr)); break;
                case Op::Store8: BusWrite8(bus, addr, static_cast<uint8_t>(bv.lo)); break;
                case Op::Store16: BusWrite16(bus, addr, static_cast<uint16_t>(bv.lo)); break;
                case Op::Store32: BusWrite32(bus, addr, static_cast<uint32_t>(bv.lo)); break;
                case Op::Store64: BusWrite64(bus, addr, bv.lo); break;
                case Op::StoreRev16: BusWrite16(bus, addr, Bswap16(static_cast<uint16_t>(bv.lo))); break;
                case Op::StoreRev32: BusWrite32(bus, addr, Bswap32(static_cast<uint32_t>(bv.lo))); break;
                case Op::StoreRev64: BusWrite64(bus, addr, Bswap64(bv.lo)); break;
                case Op::Dcbz: {
                    static const uint8_t kZero[32] = {};
                    BusWriteBytes(bus, addr & ~31u, kZero, 32);
                    break;
                }
                case Op::Icbi:
                case Op::DcbFlush:
                    if (bus.invalidate) bus.invalidate(bus.user, addr & ~31u, 32);
                    break;
                case Op::RegionValid:
                    out.lo = !options.valid || options.valid(options.validUser, (inst.imm & 1) != 0) ? 1 : 0;
                    break;
                // The IR's own guard token encoding: the guest address of the range's first byte.
                case Op::StoreGuard:
                case Op::LoadGuard:
                    out.lo = static_cast<uint32_t>(addr + static_cast<uint32_t>(GuardLo(inst)));
                    break;

                case Op::SingleToDouble: out.lo = B(isa::ConvertToDouble(static_cast<uint32_t>(a.lo))); break;
                case Op::DoubleToSingle: out.lo = isa::ConvertToSingle(D(a.lo)); break;
                case Op::PsqLoad:
                case Op::PsqLoadK: {
                    uint32_t type, scale;
                    if (inst.op == Op::PsqLoad) {
                        const uint32_t gqr = static_cast<uint32_t>(bv.lo);
                        type = (gqr >> 16) & 7u;
                        scale = (gqr >> 24) & 0x3Fu;
                    } else {
                        type = static_cast<uint32_t>(inst.imm >> 1) & 7u;
                        scale = static_cast<uint32_t>(inst.imm >> 4) & 0x3Fu;
                    }
                    const bool w = inst.imm & 1;
                    uint8_t bytes[8] = {};
                    const uint32_t n = isa::PsqLoadSize(type, w);
                    for (uint32_t k = 0; k < n && k < 8; ++k) bytes[k] = BusRead8(bus, addr + k);
                    out = V(isa::PsqLoadValue(bytes, type, scale, w));
                    break;
                }
                case Op::PsqStore:
                case Op::PsqStoreK: {
                    uint32_t type, scale;
                    if (inst.op == Op::PsqStore) {
                        const uint32_t gqr = static_cast<uint32_t>(cv.lo);
                        type = gqr & 7u;
                        scale = (gqr >> 8) & 0x3Fu;
                    } else {
                        type = static_cast<uint32_t>(inst.imm >> 1) & 7u;
                        scale = static_cast<uint32_t>(inst.imm >> 4) & 0x3Fu;
                    }
                    uint8_t bytes[8] = {};
                    const uint32_t n = isa::PsqStoreValue(bytes, P(bv), type, scale, inst.imm & 1);
                    if (n) BusWriteBytes(bus, addr, bytes, n < 8 ? n : 8);
                    break;
                }
                case Op::PsqUnpackF64: {
                    uint8_t bytes[8];
                    for (uint32_t k = 0; k < 8; ++k) bytes[k] = static_cast<uint8_t>(a.lo >> (8 * (7 - k)));
                    out = V(isa::PsqLoadValue(bytes, 0, 0, false));
                    break;
                }
                case Op::PsqUnpackF32: {
                    uint8_t bytes[4];
                    for (uint32_t k = 0; k < 4; ++k) bytes[k] = static_cast<uint8_t>(a.lo >> (8 * (3 - k)));
                    out = V(isa::PsqLoadValue(bytes, 0, 0, true));
                    break;
                }
                case Op::PsqPackF64: {
                    uint8_t bytes[8] = {};
                    isa::PsqStoreValue(bytes, P(a), 0, 0, false);
                    uint64_t r = 0;
                    for (uint32_t k = 0; k < 8; ++k) r = (r << 8) | bytes[k];
                    out.lo = r;
                    break;
                }
                case Op::PsqPackF32: {
                    uint8_t bytes[4] = {};
                    isa::PsqStoreValue(bytes, P(a), 0, 0, true);
                    uint32_t r = 0;
                    for (uint32_t k = 0; k < 4; ++k) r = (r << 8) | bytes[k];
                    out.lo = r;
                    break;
                }

                case Op::FAdd: case Op::FSub: case Op::FMul: case Op::FDiv: case Op::FAddS: case Op::FSubS:
                case Op::FMulS: case Op::FDivS: case Op::FMadd: case Op::FMsub: case Op::FNmadd: case Op::FNmsub:
                case Op::FMaddS: case Op::FMsubS: case Op::FNmaddS: case Op::FNmsubS: case Op::FNeg: case Op::FAbs:
                case Op::FNabs: case Op::FSel: case Op::FRsp: case Op::FRes: case Op::FRsqrte: case Op::FCtiw:
                case Op::FCtiwz:
                    out.lo = B(FOp(inst.op, D(a.lo), D(bv.lo), D(cv.lo)));
                    break;
                case Op::CmpF: out.lo = static_cast<uint64_t>(isa::CmpF(D(a.lo), D(bv.lo))); break;
                case Op::PsCmp0: out.lo = static_cast<uint64_t>(isa::PsCmp0(P(a), P(bv))); break;
                case Op::PsCmp1: out.lo = static_cast<uint64_t>(isa::PsCmp1(P(a), P(bv))); break;
                case Op::PsAdd: case Op::PsSub: case Op::PsMul: case Op::PsDiv: case Op::PsMadd: case Op::PsMsub:
                case Op::PsNmadd: case Op::PsNmsub: case Op::PsMadds0: case Op::PsMadds1: case Op::PsMuls0:
                case Op::PsMuls1: case Op::PsSum0: case Op::PsSum1: case Op::PsSel: case Op::PsRes: case Op::PsRsqrte:
                case Op::PsNeg: case Op::PsAbs: case Op::PsNabs: case Op::PsMerge00: case Op::PsMerge01:
                case Op::PsMerge10: case Op::PsMerge11:
                    out = V(PsOp(inst.op, P(a), P(bv), P(cv)));
                    break;
                case Op::Ps0: out.lo = a.lo; break;
                case Op::Ps1: out.lo = a.hi; break;
                case Op::InsertPs0: out = Val{bv.lo, a.hi}; break;
                case Op::Dup: out = Val{a.lo, a.lo}; break;
                case Op::MakePair: out = Val{a.lo, bv.lo}; break;
                case Op::SyncFpEnv: isa::ApplyFpscr(static_cast<uint32_t>(a.lo)); break;

                case Op::CallHelper: {
                    const HelperInfo& h = GetHelperInfo(HelperOf(inst));
                    out.lo = h.fn ? h.fn(s, bus, HelperImm(inst), a.lo, bv.lo, cv.lo) : 0;
                    break;
                }
                case Op::Interp: {
                    const uint32_t pc = static_cast<uint32_t>(inst.imm);
                    const uint32_t word = static_cast<uint32_t>(inst.imm >> 32);
                    const ExitReason why =
                        options.interp ? options.interp(s, bus, pc, word) : interp::Execute(s, bus, pc, word);
                    if (why != ExitReason::None) {
                        IrResult r = Leave(s, IrExitKind::HostExit, s.pc, steps);
                        r.reason = why;
                        return r;
                    }
                    break;
                }

                case Op::Jump:
                    st.Edge(b, 0, static_cast<BlockId>(inst.imm));
                    b = static_cast<BlockId>(inst.imm);
                    goto next_block;
                case Op::Branch: {
                    const bool taken = st.BranchCond(inst, a, options) != 0;
                    const BlockId to = taken ? static_cast<BlockId>(inst.imm) : static_cast<BlockId>(inst.imm >> 32);
                    st.Edge(b, taken ? 0 : 1, to);
                    b = to;
                    goto next_block;
                }
                case Op::Exit: return Transfer(s, IrExitKind::Exit, static_cast<uint32_t>(inst.imm), steps);
                case Op::ExitIndirect: return Transfer(s, IrExitKind::ExitIndirect, static_cast<uint32_t>(a.lo), steps);
                case Op::Return: return Transfer(s, IrExitKind::Return, static_cast<uint32_t>(a.lo), steps);
                case Op::Call: {
                    IrResult r = Transfer(s, IrExitKind::Call, static_cast<uint32_t>(inst.imm), steps);
                    if (r.kind == IrExitKind::HostExit) return r;
                    r.retPc = static_cast<uint32_t>(inst.imm >> 32);
                    r.cont = inst.a;
                    return r;
                }
                case Op::CallIndirect: {
                    IrResult r = Transfer(s, IrExitKind::CallIndirect, static_cast<uint32_t>(a.lo), steps);
                    if (r.kind == IrExitKind::HostExit) return r;
                    r.retPc = static_cast<uint32_t>(inst.imm);
                    r.cont = inst.b;
                    return r;
                }
                case Op::HostExit: {
                    IrResult r = Leave(s, IrExitKind::HostExit, static_cast<uint32_t>(inst.imm >> 32), steps);
                    r.reason = static_cast<ExitReason>(inst.imm & 0xFF);
                    return r;
                }
                default:
                    if (IsPureScalar(inst.op)) {
                        out.lo = EvalPure(inst.op, a.lo, bv.lo, cv.lo, inst.imm);
                        break;
                    }
                    Fatal("ir::RunIr: unhandled op %s", OpName(inst.op));
            }
            if (inst.type == Type::I32) out.lo &= 0xFFFFFFFFu;
            st.After(v, inst);
            if (inst.type != Type::None) st.Set(v, out);
        }
        Fatal("ir::RunIr: block%u fell off its end", b);
    next_block:;
    }
}

}  // namespace

IrResult RunIr(const Function& f, State& s, const Bus& bus, BlockId start, const IrInterpOptions& options) {
    if (start >= f.blocks.size() || !f.blocks[start].barrierEntry)
        Fatal("ir::RunIr: start block%u is not barrier-entry", start);
    if (options.allocation) {
        if (!options.target) Fatal("ir::RunIr: allocated mode needs the TargetRegs");
        AllocStore st(f, *options.allocation, *options.target, s);
        return Run(f, s, bus, start, options, st);
    }
    SsaStore st(f);
    return Run(f, s, bus, start, options, st);
}

IrResult RunIrWithCalls(const Function& f, State& s, const Bus& bus, uint64_t maxCalleeInstructions,
                        const IrInterpOptions& options) {
    BlockId start = 0;
    uint64_t steps = 0;
    while (true) {
        IrResult r = RunIr(f, s, bus, start, options);
        steps += r.steps;
        r.steps = steps;
        if (r.kind != IrExitKind::Call && r.kind != IrExitKind::CallIndirect) return r;
        uint64_t executed = 0;
        const ExitReason why = interp::Run(s, bus, r.retPc, maxCalleeInstructions, &executed);
        if (why != ExitReason::None) {
            IrResult h;
            h.kind = IrExitKind::HostExit;
            h.reason = why;
            h.target = s.pc;
            h.steps = steps;
            return h;
        }
        if (s.pc != r.retPc) return r;  // the callee did not come back within the budget
        start = r.cont;
    }
}

}  // namespace poyo::ir
