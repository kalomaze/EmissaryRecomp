#include "ir_test_support.h"

#include "ir/passes.h"
#include "ir/verify.h"
#include "isa/cr.h"

#include <cstdio>

namespace poyo_test_ir {

using namespace poyo;
using namespace poyo::ir;

namespace {

uint32_t Interesting32(Rng& rng) {
    static const uint32_t kVals[] = {0, 1, 2, 3, 31, 32, 33, 63, 64, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu,
                                     0xFFFFFFFEu, 0x8000u, 0xFFFF8000u, 0x80u, 0xFFu, 0xFFFFu};
    switch (rng.Below(4)) {
        case 0: return kVals[rng.Below(sizeof kVals / sizeof kVals[0])];
        case 1: return rng.Below(64);
        default: return rng.U32();
    }
}

}  // namespace

void RandomState(State& s, Rng& rng) {
    poyo_test::FillRandomState(s, rng, /*rawFpr=*/true);
    for (int64_t& c : s.cr)
        if (rng.Chance(50)) c = static_cast<int64_t>(static_cast<int32_t>(Interesting32(rng)));
    s.lr = 0x80004000u + 4 * rng.Below(64);
    s.ctr = Interesting32(rng);
    s.pc = 0x80003000u;
    s.msr = Interesting32(rng);
    for (uint32_t& g : s.gqr) g = rng.U32();
    for (uint32_t n = 270; n < 280; ++n) s.spr[n] = rng.U32();
}

void RandomMemory(TestWindow& w, Rng& rng) {
    for (uint32_t off = 0; off < kMemSize; off += 4) w.Poke32(kMemBase + off, Interesting32(rng));
}

bool SameMemory(TestWindow& a, TestWindow& b, std::string* diff) {
    for (uint32_t off = 0; off < kMemSize; off += 4) {
        const uint32_t x = BusRead32(a.bus(), kMemBase + off), y = BusRead32(b.bus(), kMemBase + off);
        if (x != y) {
            if (diff) {
                char buf[96];
                std::snprintf(buf, sizeof buf, "memory 0x%08x: 0x%08x vs 0x%08x", kMemBase + off, x, y);
                *diff = buf;
            }
            return false;
        }
    }
    return true;
}

ExitReason FakeInterp(State& s, const Bus&, uint32_t pc, uint32_t word) noexcept {
    s.gpr[5] = s.gpr[5] * 3u + (s.gpr[6] ^ word);
    s.gpr[6] += pc;
    s.cr[1] = isa::CrvFromNibble(word & 15u);
    s.xerCa ^= 1u;
    s.fpr[1].ps1 ^= word;
    s.pc = pc + 4;
    return ExitReason::None;
}

void FakeCallee(State& s, uint32_t target) {
    s.gpr[3] = s.gpr[3] * 7u + target;
    s.gpr[4] ^= s.gpr[3];
    s.cr[0] = isa::CrvFromNibble(target >> 2);
    s.fpr[2].ps0 += target;
    s.xerSoOv = static_cast<uint8_t>(target & 3u);
}

IrResult RunFake(const Function& f, State& s, const Bus& bus, const IrInterpOptions* base) {
    IrInterpOptions opt = base ? *base : IrInterpOptions{};
    opt.interp = &FakeInterp;
    opt.maxSteps = 1u << 20;
    BlockId start = 0;
    uint64_t steps = 0;
    for (int calls = 0; calls < 10000; ++calls) {
        IrResult r = RunIr(f, s, bus, start, opt);
        steps += r.steps;
        r.steps = steps;
        if (r.kind != IrExitKind::Call && r.kind != IrExitKind::CallIndirect) return r;
        FakeCallee(s, r.target);
        s.pc = r.retPc;
        start = r.cont;
    }
    IrResult r;
    r.kind = IrExitKind::StepLimit;
    return r;
}

// --- random functions

namespace {

struct Gen {
    Rng& rng;
    const GenOptions& opt;
    Builder b;
    uint32_t pc = 0x80003000u;
    std::vector<ValueId> temps;  // values defined in the current block (usable while it is current)

    Gen(Rng& r, const GenOptions& o) : rng(r), opt(o), b(0x80003000u) {}

    uint32_t NextPc() {
        const uint32_t p = pc;
        b.NoteCode(p);
        pc += 4;
        return p;
    }
    void Enter(BlockId blk) {
        b.SetInsertBlock(blk);
        temps.clear();
    }
    Reg Gpr() { return GprReg(3 + rng.Below(10)); }  // r3..r12; r30/r31 and ctr are loop counters
    Reg Cr() {
        static const uint32_t kCr[] = {0, 1, 6};
        return CrReg(kCr[rng.Below(3)]);
    }
    Reg Fpr() { return FprReg(1 + rng.Below(4)); }

    ValueId Temp(Type t) {
        for (int tries = 0; tries < 4 && !temps.empty(); ++tries) {
            const ValueId v = temps[rng.Below(static_cast<uint32_t>(temps.size()))];
            if (b.TypeOf(v) == t) return v;
        }
        return kNoValue;
    }
    ValueId Keep(ValueId v) {
        if (v != kNoValue) temps.push_back(v);
        return v;
    }
    ValueId I32() {
        const uint32_t k = rng.Below(10);
        if (k < 2) {
            const ValueId t = Temp(Type::I32);
            if (t != kNoValue) return t;
        }
        if (k < 4) return Keep(b.ConstI32(Interesting32(rng)));
        return b.Get(Gpr());
    }
    ValueId Crv() {
        if (rng.Chance(20)) {
            const ValueId t = Temp(Type::I64);
            if (t != kNoValue) return t;
        }
        if (rng.Chance(15)) return Keep(b.ConstI64(static_cast<uint64_t>(isa::CrvFromNibble(rng.Below(16)))));
        return b.Get(Cr());
    }
    ValueId F64() {
        if (rng.Chance(20)) return Keep(b.ConstF64Bits(rng.Next()));
        return Keep(rng.Chance(50) ? b.Ps0(b.Get(Fpr())) : b.Ps1(b.Get(Fpr())));
    }
    ValueId Addr() {
        const ValueId off = Keep(b.And(I32(), b.ConstI32((kMemSize - 8) & ~7u)));
        return Keep(b.Add(off, b.ConstI32(kMemBase)));
    }
    void SetGpr(ValueId v) { b.Set(Gpr(), Keep(v)); }

    // A run of stores around one base, as function prologues, stmw and unrolled fills make them: offsets from -32 to
    // +160 (some unaligned), mixed sizes, a stwu-like derived base, loads and arithmetic in between. The base ranges
    // over kMemBase - 0x20 .. kMemBase + 0xFD8, so runs also cross into the pages before and after the test page.
    void StoreBurst() {
        ValueId base = Keep(b.Add(b.And(I32(), b.ConstI32(0xFF8u)), b.ConstI32(kMemBase - 0x20u)));
        const uint32_t n = 2 + rng.Below(8);
        for (uint32_t i = 0; i < n; ++i) {
            if (i) NextPc();
            const uint32_t k = rng.Below(100);
            if (k < 10) {
                base = Keep(b.Add(base, b.ConstI32(rng.Below(5) * 8u - 16u)));
                continue;
            }
            if (k < 20) {
                SetGpr(b.Load32(Keep(b.Add(base, b.ConstI32(rng.Below(16) * 4u)))));
                continue;
            }
            if (k < 25) {
                SetGpr(b.Add(I32(), I32()));
                continue;
            }
            uint32_t off = rng.Below(192) - 32u;
            if (rng.Chance(75)) off &= ~3u;
            const ValueId a = off == 0 ? base : Keep(b.Add(base, b.ConstI32(off)));
            switch (rng.Below(6)) {
                case 0: b.Store8(a, I32()); break;
                case 1: b.Store16(a, I32()); break;
                case 2: b.Store64(a, Crv()); break;
                case 3: b.StoreRev16(a, I32()); break;
                case 4: b.StoreRev32(a, I32()); break;
                default: b.Store32(a, I32()); break;
            }
        }
    }

    void Op1() {
        NextPc();
        static const Op kBin[] = {Op::Add, Op::Sub, Op::Mul, Op::MulHS, Op::MulHU, Op::DivS, Op::DivU, Op::And,
                                  Op::Or, Op::Xor, Op::AndC, Op::OrC, Op::Nand, Op::Nor, Op::Eqv, Op::Shl, Op::Shr,
                                  Op::Sar, Op::Rotl, Op::OvSub, Op::OvMul, Op::OvDivS, Op::OvDivU, Op::CarrySar};
        static const Op kUn[] = {Op::Cntlz, Op::Extsb, Op::Extsh, Op::Neg, Op::Not};
        static const Op kImm[] = {Op::ShlI, Op::ShrI, Op::SarI, Op::RotlI, Op::CarrySarI};
        switch (rng.Below(opt.fp ? 17 : 15)) {
            case 0:
            case 1:
            case 2: SetGpr(b.Emit(kBin[rng.Below(sizeof kBin / sizeof kBin[0])], Type::I32, I32(), I32())); break;
            case 3: SetGpr(b.Emit(kUn[rng.Below(5)], Type::I32, I32())); break;
            case 4: SetGpr(b.Emit(kImm[rng.Below(5)], Type::I32, I32(), kNoValue, kNoValue, rng.Below(32))); break;
            case 5: {  // addc / adde / addo
                const ValueId x = I32(), y = I32();
                if (rng.Chance(50)) {
                    b.Set(Reg::XerCa, Keep(b.CarryAdd(x, y)));
                    SetGpr(b.Add(x, y));
                } else {
                    const ValueId ca = b.Get(Reg::XerCa);
                    const ValueId ov = Keep(b.OvAdde(x, y, ca));
                    b.Set(Reg::XerCa, Keep(b.CarryAdde(x, y, ca)));
                    SetGpr(b.Adde(x, y, ca));
                    b.Set(Reg::XerSoOv, Keep(b.Or(b.Get(Reg::XerSoOv), b.ShlI(ov, rng.Below(2)))));
                }
                break;
            }
            case 6: {  // compare into a CR field, SO from XER
                const ValueId c = Keep(rng.Chance(50) ? b.CmpS(I32(), I32()) : b.CmpU(I32(), I32()));
                const ValueId so = b.And(b.Get(Reg::XerSoOv), b.ConstI32(2));
                b.Set(Cr(), rng.Chance(30) ? Keep(b.CrWithSo(c, so)) : c);
                break;
            }
            case 7: {  // CR logic and moves
                switch (rng.Below(4)) {
                    case 0: b.Set(Cr(), Keep(b.CrSetBit(Crv(), rng.Below(4), b.And(I32(), b.ConstI32(1))))); break;
                    case 1: SetGpr(b.CrNibble(Crv())); break;
                    case 2: b.Set(Cr(), Keep(b.CrFromNibble(b.And(I32(), b.ConstI32(15))))); break;
                    default: SetGpr(b.CrBit(Crv(), rng.Below(4))); break;
                }
                break;
            }
            case 8: {
                const ValueId c = I32();
                if (rng.Chance(50))
                    SetGpr(b.Select(c, I32(), I32()));
                else
                    b.Set(Cr(), Keep(b.Select(c, Crv(), Crv())));
                break;
            }
            case 9: SetGpr(rng.Chance(50) ? b.Trunc(Crv()) : b.Trunc(Keep(b.ZExt(I32())))); break;
            case 10:
            case 11: {
                if (!opt.memory) break;
                if (opt.storeBursts && rng.Chance(20)) {
                    StoreBurst();
                    break;
                }
                const ValueId a = Addr();
                switch (rng.Below(11)) {
                    case 0: SetGpr(b.Load8(a)); break;
                    case 1: SetGpr(b.Load16(a)); break;
                    case 2: SetGpr(b.Load16S(a)); break;
                    case 3: SetGpr(b.Load32(a)); break;
                    case 4: SetGpr(b.Trunc(Keep(b.Load64(a)))); break;
                    case 5: SetGpr(b.LoadRev32(a)); break;
                    case 6: b.Store8(a, I32()); break;
                    case 7: b.Store16(a, I32()); break;
                    case 8: b.Store32(a, I32()); break;
                    case 9: b.Store64(a, Crv()); break;
                    default:
                        if (rng.Chance(30))
                            b.Dcbz(a);
                        else
                            b.StoreRev32(a, I32());
                        break;
                }
                break;
            }
            case 12: {
                const uint32_t n = 270 + rng.Below(10);
                if (rng.Chance(50))
                    SetGpr(b.CallHelper(HelperId::MfSpr, n));
                else
                    b.CallHelper(HelperId::MtSpr, n, I32());
                break;
            }
            case 13: {
                if (!opt.barriers) break;
                // A value computed before the barrier and used after it: lives across the Interp call.
                const ValueId keep = Keep(b.Add(I32(), I32()));
                b.Interp(pc - 4, static_cast<uint32_t>(rng.Next()));
                if (rng.Chance(60)) SetGpr(b.Xor(keep, b.Get(Gpr())));
                break;
            }
            case 14: SetGpr(b.Add(I32(), I32())); break;
            case 15:
            case 16: {
                switch (rng.Below(5)) {
                    case 0: b.Set(Fpr(), b.MakePair(F64(), F64())); break;
                    case 1: b.Set(Fpr(), b.InsertPs0(b.Get(Fpr()), Keep(b.FAdd(F64(), F64())))); break;
                    case 2: b.Set(Fpr(), b.Ps(Op::PsMerge01, b.Get(Fpr()), b.Get(Fpr()))); break;
                    case 3: b.Set(Fpr(), b.Dup(Keep(b.FNeg(F64())))); break;
                    default: SetGpr(b.DoubleToSingle(F64())); break;
                }
                break;
            }
        }
    }

    ValueId Cond() {
        switch (rng.Below(4)) {
            case 0: return b.CrBit(Crv(), rng.Below(4));
            case 1: return I32();
            default: return b.CrBit(Keep(rng.Chance(50) ? b.CmpS(I32(), I32()) : b.CmpU(I32(), I32())), rng.Below(3));
        }
    }

    void Leave() {
        NextPc();
        switch (rng.Below(5)) {
            case 0: b.Return(b.Get(Reg::Lr)); break;
            case 1: b.ExitIndirect(b.And(I32(), b.ConstI32(~3u))); break;
            case 2: b.HostExit(ExitReason::Syscall, pc); break;
            default: b.Exit(0x80005000u + 4 * rng.Below(16)); break;
        }
    }

    // Emits statements into the current block; returns false when it ended the block with an exit.
    bool Seq(uint32_t depth, uint32_t loops, bool mayExit) {
        const uint32_t n = 1 + rng.Below(4);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t k = rng.Below(10);
            if (k < 4 || depth >= opt.maxDepth) {
                const uint32_t ops = 1 + rng.Below(opt.maxOpsPerBlock);
                for (uint32_t j = 0; j < ops; ++j) Op1();
            } else if (k < 6) {  // diamond or triangle
                const ValueId c = Cond();
                const BlockId t = b.NewBlock(pc), m = b.NewBlock(pc + 0x100);
                const bool triangle = rng.Chance(30);
                const BlockId e = triangle ? m : b.NewBlock(pc + 0x80);
                b.Branch(c, t, e);
                b.Seal(t);
                if (!triangle) b.Seal(e);
                Enter(t);
                const bool openT = Seq(depth + 1, loops, mayExit && !triangle);
                if (openT) b.Jump(m);
                if (!triangle) {
                    Enter(e);
                    if (Seq(depth + 1, loops, mayExit && openT)) b.Jump(m);
                }
                b.Seal(m);
                Enter(m);
            } else if (k < 8 && loops < 3) {  // counted loop
                const Reg counter = loops == 0 ? Reg::Ctr : GprReg(30 + (loops - 1));
                b.Set(counter, Keep(b.ConstI32(1 + rng.Below(3))));
                const BlockId h = b.NewBlock(pc);
                b.Jump(h);
                Enter(h);
                Seq(depth + 1, loops + 1, false);
                NextPc();
                const ValueId c = b.Sub(b.Get(counter), b.ConstI32(1));
                b.Set(counter, c);
                const ValueId done = b.CrBit(b.CmpU(c, b.ConstI32(0)), 2);
                const BlockId x = b.NewBlock(pc);
                b.Branch(done, x, h);
                b.Seal(h);
                b.Seal(x);
                Enter(x);
            } else if (k < 9 && opt.calls) {
                const uint32_t ret = NextPc() + 4;
                if (rng.Chance(60)) b.Set(Reg::Lr, b.ConstI32(ret));
                const BlockId cont = rng.Chance(70) ? b.Call(0x80006000u + 4 * rng.Below(8), ret)
                                                    : b.CallIndirect(b.And(I32(), b.ConstI32(~3u)), ret);
                Enter(cont);
                if (rng.Chance(30)) {  // code after the call that is also a branch target elsewhere: via a Jump
                    const BlockId n2 = b.NewBlock(ret);
                    b.Jump(n2);
                    b.Seal(n2);
                    Enter(n2);
                }
            } else if (mayExit && rng.Chance(30)) {
                Leave();
                return false;
            } else {
                Op1();
            }
        }
        return true;
    }
};

}  // namespace

Function RandomFunction(Rng& rng, const GenOptions& opt) {
    Gen g(rng, opt);
    g.temps.clear();
    if (g.Seq(0, 0, true)) g.Leave();
    return g.b.Finish();
}

bool SameBehaviour(const Function& a, const Function& b, uint64_t seed, int runs, std::string* diff,
                   const IrInterpOptions* optionsB) {
    static TestWindow* wa = new TestWindow();
    static TestWindow* wb = new TestWindow();
    for (int run = 0; run < runs; ++run) {
        Rng r1(seed * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(run) + 1);
        State sa, sb;
        RandomState(sa, r1);
        sb = sa;
        Rng m1(seed + 77u * static_cast<uint64_t>(run)), m2(seed + 77u * static_cast<uint64_t>(run));
        RandomMemory(*wa, m1);
        RandomMemory(*wb, m2);
        const IrResult ra = RunFake(a, sa, wa->bus());
        const IrResult rb = RunFake(b, sb, wb->bus(), optionsB);
        // Generated functions always terminate (bounded loops): a step limit means a broken function, and states
        // stopped mid-region at different instruction counts are not comparable anyway.
        if (ra.kind == IrExitKind::StepLimit || rb.kind == IrExitKind::StepLimit) {
            if (diff)
                *diff = "run " + std::to_string(run) + ": step limit (non-terminating loop) in " +
                        (ra.kind == IrExitKind::StepLimit ? "the first" : "the second") + " function";
            return false;
        }
        if (ra.kind != rb.kind || ra.target != rb.target || ra.reason != rb.reason) {
            if (diff) {
                char buf[128];
                std::snprintf(buf, sizeof buf, "run %d: exit kind %d target 0x%08x vs kind %d target 0x%08x", run,
                              static_cast<int>(ra.kind), ra.target, static_cast<int>(rb.kind), rb.target);
                *diff = buf;
            }
            return false;
        }
        std::string d;
        if (!SameState(sa, sb, &d) || !SameMemory(*wa, *wb, &d)) {
            if (diff) *diff = "run " + std::to_string(run) + ": " + d;
            return false;
        }
    }
    return true;
}

Function GroupedStoreFunction(int shape) {
    Builder b(0x80003000u);
    b.NoteCode(0x80003000u);
    const ValueId r3 = b.Get(GprReg(3));
    auto at = [&](ValueId base, uint32_t off) { return off ? b.Add(base, b.ConstI32(off)) : base; };
    switch (shape) {
        case 0:
            for (uint32_t k = 0; k < 4; ++k) b.Store32(at(r3, 4 * k), b.Get(GprReg(5 + k)));
            break;
        case 1: {  // stw r0,4(r1); stwu r1,-16(r1); stw r31,12(r1); stw r30,8(r1)
            b.Store32(at(r3, 4), b.Get(GprReg(5)));
            const ValueId n = b.Add(r3, b.ConstI32(0xFFFFFFF0u));
            b.Store32(n, r3);
            b.Set(GprReg(3), n);
            b.Store32(at(n, 12), b.Get(GprReg(6)));
            b.Store32(at(n, 8), b.Get(GprReg(7)));
            break;
        }
        case 2:
            b.Store8(at(r3, 3), b.Get(GprReg(5)));
            b.Store16(at(r3, 5), b.Get(GprReg(6)));
            b.Set(GprReg(9), b.Load32(at(r3, 4)));
            b.Store64(at(r3, 9), b.Get(CrReg(1)));
            b.StoreRev32(r3, b.Get(GprReg(7)));
            b.StoreRev16(at(r3, 17), b.Get(GprReg(8)));
            b.Store32(at(r3, 24), b.ConstI32(0x12345678u));
            b.Store64(at(r3, 28), b.ConstI64(0x8899AABBCCDDEEFFull));
            b.Store16(at(r3, 36), b.ConstI32(0xBEEF));
            b.StoreRev32(at(r3, 38), b.ConstI32(0x01020304u));
            b.Store8(at(r3, 42), b.ConstI32(0x5A));
            break;
        case 3:
            for (uint32_t k = 0; k < 64; ++k) b.Store32(at(r3, 4 * k), b.Get(GprReg(5 + (k & 3))));
            break;
        case 4: {
            const ValueId r4 = b.Get(GprReg(4));
            for (uint32_t k = 0; k < 3; ++k) {
                b.Store32(at(r3, 4 * k), b.Get(GprReg(5)));
                b.Store16(at(r4, 2 * k), b.Get(GprReg(6)));
            }
            break;
        }
        case 5:
            for (uint32_t k = 0; k < 4; ++k) b.Store32(b.ConstI32(kMemBase + 0xFF8u + 4 * k), b.Get(GprReg(5 + k)));
            break;
        case 6:
            for (uint32_t k = 0; k < 64; ++k) b.Store64(at(r3, 8 * k), b.Get(CrReg(1)));
            break;
        default:
            for (uint32_t k = 0; k < 75; ++k) b.Store32(at(r3, 4 * k), b.Get(GprReg(5 + (k & 3))));
            break;
    }
    b.Exit(0x80003100u);
    Function f = b.Finish();
    CoalesceStores(f, 2);
    EliminateDeadCode(f);
    std::string err;
    if (!Verify(f, &err)) Fatal("GroupedStoreFunction(%d): %s", shape, err.c_str());
    return f;
}

}  // namespace poyo_test_ir
