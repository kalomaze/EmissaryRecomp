// Register allocation: directed shapes (calls, phi cycles, pressure, fused branches, remat), the checker's
// negatives, and random functions on several register files, each run in allocated mode against plain SSA.
#include "harness.h"
#include "ir_test_support.h"

#include "ir/builder.h"
#include "ir/passes.h"
#include "ir/print.h"
#include "ir/regalloc.h"
#include "ir/verify.h"

#include <string>

using namespace poyo;
using namespace poyo::ir;
using namespace poyo_test_ir;

namespace {

// Tiny: forces spills and remat everywhere; one callee-saved register per class.
TargetRegs Tiny() {
    TargetRegs t;
    t.intRegs = {0, 1, 2};
    t.intCallerSaved = RegBits({0, 1});
    t.vecRegs = {0, 1};
    t.vecCallerSaved = RegBits({0});
    t.spillBytes = 1 << 16;
    return t;
}

bool AllocCheckRun(const Function& f, const TargetRegs& t, uint64_t seed, const char* what, Allocation* outAlloc = nullptr) {
    Allocation a;
    std::string err;
    if (!Allocate(f, t, a, &err)) {
        CHECK_MSG(false, "%s: allocate: %s", what, err.c_str());
        return false;
    }
    if (!CheckAllocation(f, t, a, &err)) {
        CHECK_MSG(false, "%s: check: %s", what, err.c_str());
        std::fprintf(stderr, "%s", Print(f).c_str());
        return false;
    }
    IrInterpOptions opt;
    opt.allocation = &a;
    opt.target = &t;
    std::string diff;
    if (!SameBehaviour(f, f, seed, 6, &diff, &opt)) {
        CHECK_MSG(false, "%s: allocated run differs: %s", what, diff.c_str());
        std::fprintf(stderr, "%s", Print(f).c_str());
        return false;
    }
    if (outAlloc) *outAlloc = a;
    return true;
}

}  // namespace

TEST(ir_regalloc_values_across_helper_calls) {
    Builder b(0x100);
    const ValueId x = b.Add(b.Get(GprReg(3)), b.Get(GprReg(4)));
    const ValueId tb = b.CallHelper(HelperId::MfTbl);  // a call: x lives across it
    b.Set(GprReg(5), b.Add(x, tb));
    b.Exit(0x104);
    const Function f = b.Finish();
    const TargetRegs t = X64Regs();
    Allocation a;
    REQUIRE(AllocCheckRun(f, t, 1, "helper", &a));
    const Location lx = a.loc[x];
    CHECK(lx.kind == LocKind::Spill || (lx.kind == LocKind::Int && !((t.intCallerSaved >> lx.reg) & 1)));
    CHECK(a.loc[tb].kind != LocKind::None);
}

TEST(ir_regalloc_phi_swap_cycle) {
    // Loop swapping r3 and r4 each iteration: the back edge needs a parallel copy with a cycle.
    Builder b(0x100);
    b.Set(Reg::Ctr, b.Add(b.And(b.Get(Reg::Ctr), b.ConstI32(3)), b.ConstI32(1)));  // 1..4 iterations
    const BlockId h = b.NewBlock(0x104);
    b.Jump(h);
    b.SetInsertBlock(h);
    const ValueId x = b.Get(GprReg(3)), y = b.Get(GprReg(4));
    b.Set(GprReg(3), y);
    b.Set(GprReg(4), x);
    const ValueId n = b.Sub(b.Get(Reg::Ctr), b.ConstI32(1));
    b.Set(Reg::Ctr, n);
    const BlockId out = b.NewBlock(0x120);
    b.Branch(b.CrBit(b.CmpU(n, b.ConstI32(0)), 2), out, h);
    b.Seal(h);
    b.Seal(out);
    b.SetInsertBlock(out);
    b.Exit(0x200);
    Function f = b.Finish();
    RunDefaultPasses(f);
    REQUIRE(Verify(f));
    bool first = true;
    for (const TargetRegs& t : {X64Regs(), A64Regs(), Tiny()}) {
        Allocation a;
        REQUIRE(AllocCheckRun(f, t, 2, "swap", &a));
        if (first) {
            // With registers to spare the phis get registers, and the hint makes them share with their arguments,
            // which forces a real swap on the back edge.
            bool scratch = false;
            for (const Move& m : a.moves)
                scratch |= m.to.kind == LocKind::Scratch || m.from.kind == LocKind::Scratch;
            CHECK(scratch);
            first = false;
        }
    }
}

TEST(ir_regalloc_pressure_spills) {
    // 24 values live at once in one block.
    Builder b(0x100);
    std::vector<ValueId> vals;
    for (uint32_t i = 0; i < 24; ++i) vals.push_back(b.Add(b.Get(GprReg(i % 8 + 3)), b.ConstI32(i)));
    ValueId acc = b.ConstI32(0);
    for (ValueId v : vals) acc = b.Xor(b.RotlI(acc, 1), v);
    b.Set(GprReg(3), acc);
    std::vector<ValueId> fv;
    for (uint32_t i = 0; i < 20; ++i) fv.push_back(b.Get(FprReg(i)));
    for (uint32_t i = 0; i < 20; ++i) b.Set(FprReg(19 - i), fv[i]);
    b.Exit(0x104);
    const Function f = b.Finish();
    for (const TargetRegs& t : {X64Regs(), A64Regs(), Tiny()}) {
        Allocation a;
        REQUIRE(AllocCheckRun(f, t, 3, "pressure", &a));
        if (t.intRegs.size() == 3) CHECK(a.spillBytesUsed > 0);
    }
    TargetRegs small = Tiny();
    small.spillBytes = 16;
    Allocation a;
    std::string err;
    CHECK(!Allocate(f, small, a, &err));
    CHECK(err.find("spill area") != std::string::npos);
}

TEST(ir_regalloc_fused_branch_and_remat) {
    Builder b(0x100);
    const ValueId k = b.ConstI32(1000);
    const ValueId c = b.CmpS(b.Get(GprReg(3)), k);
    const BlockId t = b.NewBlock(0x110), e = b.NewBlock(0x120);
    const ValueId bit = b.CrBit(c, 0);
    b.Branch(bit, t, e);
    b.Seal(t);
    b.Seal(e);
    b.SetInsertBlock(t);
    b.Set(GprReg(4), b.ConstI32(1));
    b.Exit(0x200);
    b.SetInsertBlock(e);
    b.Set(GprReg(4), b.ConstI32(2));
    b.Exit(0x300);
    Function f = b.Finish();
    FuseCompareBranches(f);
    REQUIRE(Verify(f));
    Allocation a;
    REQUIRE(AllocCheckRun(f, X64Regs(), 4, "fused", &a));
    CHECK(a.loc[bit].kind == LocKind::None);
    CHECK(a.loc[c].kind == LocKind::None);  // the compare has no other use
    Allocation tiny;
    REQUIRE(AllocCheckRun(f, Tiny(), 4, "fused-tiny", &tiny));
}

TEST(ir_regalloc_result_never_shares_operand_register) {
    Builder b(0x100);
    const ValueId x = b.Get(GprReg(3));
    const ValueId y = b.Add(x, x);  // x dies here
    b.Set(GprReg(4), b.Sub(y, b.Get(GprReg(5))));
    b.Exit(0x104);
    const Function f = b.Finish();
    TargetRegs untied = X64Regs();
    untied.tiedOps.fill(false);
    Allocation a;
    REQUIRE(AllocCheckRun(f, untied, 5, "share", &a));
    CHECK(!(a.loc[x] == a.loc[y]));
    // With Add tied, the result takes the dying operand's register (x is both operands here), and the checker
    // accepts that only for tied ops.
    Allocation tied;
    REQUIRE(AllocCheckRun(f, X64Regs(), 5, "tied", &tied));
    CHECK(tied.loc[x] == tied.loc[y]);
    std::string err;
    CHECK(!CheckAllocation(f, untied, tied, &err));
    // Not when the first operand lives on (here x is read again later).
    Builder b2(0x100);
    const ValueId x2 = b2.Get(GprReg(3));
    const ValueId y2 = b2.Add(x2, b2.Get(GprReg(5)));
    b2.Set(GprReg(4), b2.Sub(y2, x2));
    b2.Exit(0x104);
    const Function f2 = b2.Finish();
    Allocation a2;
    REQUIRE(AllocCheckRun(f2, X64Regs(), 6, "tied-live", &a2));
    CHECK(!(a2.loc[x2] == a2.loc[y2]));
}

TEST(ir_regalloc_checker_catches_conflicts) {
    Builder b(0x100);
    const ValueId x = b.Get(GprReg(3));
    const ValueId y = b.Get(GprReg(4));
    b.Set(GprReg(5), b.Add(x, y));
    b.Exit(0x104);
    const Function f = b.Finish();
    const TargetRegs t = X64Regs();
    Allocation a;
    std::string err;
    REQUIRE(Allocate(f, t, a, &err));
    REQUIRE(CheckAllocation(f, t, a, &err));
    Allocation bad = a;
    bad.loc[y] = bad.loc[x];  // both live at the Add
    CHECK(!CheckAllocation(f, t, bad, &err));
    bad = a;
    bad.loc[x] = Location{LocKind::Int, 0, 0};  // not allocatable (scratch)
    CHECK(!CheckAllocation(f, t, bad, &err));
    bad = a;
    bad.loc[x] = Location{LocKind::Remat, 0, 0};  // not a constant
    CHECK(!CheckAllocation(f, t, bad, &err));
}

TEST(ir_regalloc_checker_catches_call_clobber) {
    Builder b(0x100);
    const ValueId x = b.Add(b.Get(GprReg(3)), b.Get(GprReg(4)));
    b.CallHelper(HelperId::MtSpr, 272, b.Get(GprReg(6)));
    b.Set(GprReg(5), x);
    b.Exit(0x104);
    const Function f = b.Finish();
    const TargetRegs t = X64Regs();
    Allocation a;
    std::string err;
    REQUIRE(Allocate(f, t, a, &err));
    REQUIRE(CheckAllocation(f, t, a, &err));
    Allocation bad = a;
    bad.loc[x] = Location{LocKind::Int, 2, 0};  // rdx: caller-saved, clobbered by the helper call
    CHECK(!CheckAllocation(f, t, bad, &err));
}

TEST(ir_regalloc_live_across_masks) {
    Builder b(0x100);
    const ValueId x = b.Add(b.Get(GprReg(3)), b.Get(GprReg(4)));
    const ValueId addr = b.Add(b.And(b.Get(GprReg(7)), b.ConstI32(0xFF8)), b.ConstI32(kMemBase));
    b.Store32(addr, b.Get(GprReg(6)));  // x is live across the store
    b.Set(GprReg(5), x);
    b.Exit(0x104);
    const Function f = b.Finish();
    Allocation a;
    REQUIRE(AllocCheckRun(f, X64Regs(), 6, "mask", &a));
    ValueId store = kNoValue;
    for (ValueId v : f.blocks[0].insts)
        if (f.insts[v].op == Op::Store32) store = v;
    REQUIRE(store != kNoValue);
    REQUIRE(a.loc[x].kind == LocKind::Int);
    CHECK(((a.liveAcross[store].intRegs >> a.loc[x].reg) & 1) != 0);
    CHECK(((a.liveAcross[store].intRegs >> a.loc[addr].reg) & 1) == 0);  // dies at the store
}

// StateRemat: a LoadReg State still holds at its use needs no register and no spill slot; one whose register is stored
// with something else before the use (here before a barrier) must not live in State.
TEST(ir_regalloc_state_remat) {
    {
        Builder b(0x100);
        const ValueId x = b.Get(GprReg(3));
        ValueId acc = b.Get(GprReg(4));
        for (int i = 0; i < 12; ++i) acc = b.Add(b.Mul(acc, b.Get(GprReg(5 + i))), b.ConstI32(i));
        b.Set(GprReg(4), b.Add(acc, x));
        b.Exit(0x104);
        const Function f = b.Finish();
        for (const TargetRegs& t : {X64Regs(), A64Regs(), Tiny()}) {
            Allocation a;
            REQUIRE(AllocCheckRun(f, t, 11, "state-remat", &a));
            CHECK(a.loc[x].kind == LocKind::StateRemat);
            CHECK_EQ(a.loc[x].slot, static_cast<uint32_t>(GprReg(3)));
            for (ValueId v = 0; v < f.insts.size(); ++v)  // constants never take a register
                if (f.insts[v].op == Op::ConstI32) CHECK(a.loc[v].kind == LocKind::Remat || a.loc[v].kind == LocKind::None);
        }
    }
    {
        Builder b(0x100);
        const ValueId x = b.Get(GprReg(3));
        b.Set(GprReg(3), b.ConstI32(5));
        b.Interp(0x104, 0x60000000);  // r3 = 5 is stored before the barrier: State no longer holds x
        b.Set(GprReg(4), b.Add(x, b.Get(GprReg(4))));
        b.Exit(0x108);
        const Function f = b.Finish();
        const TargetRegs t = X64Regs();
        Allocation a;
        REQUIRE(AllocCheckRun(f, t, 12, "state-remat-killed", &a));
        CHECK(a.loc[x].kind != LocKind::StateRemat);
        std::string err;
        Allocation bad = a;
        bad.loc[x] = Location{LocKind::StateRemat, 0, static_cast<uint32_t>(GprReg(3))};
        CHECK(!CheckAllocation(f, t, bad, &err));
        bad.loc[x] = Location{LocKind::StateRemat, 0, static_cast<uint32_t>(GprReg(4))};  // the wrong register
        CHECK(!CheckAllocation(f, t, bad, &err));
    }
}

// Fused addresses: an Add used only as load / store addresses has no location; its operands live to the uses.
TEST(ir_regalloc_fused_address) {
    Builder b(0x100);
    const ValueId base = b.Add(b.And(b.Get(GprReg(3)), b.ConstI32(0xFF0)), b.ConstI32(kMemBase));
    const ValueId addr = b.Add(base, b.ConstI32(8));
    const ValueId v = b.Load32(addr);
    b.Store32(b.Add(base, b.And(b.Get(GprReg(5)), b.ConstI32(0x7))), v);  // misaligned too
    b.Store16(addr, b.Get(GprReg(6)));
    b.Set(GprReg(4), v);
    b.Exit(0x104);
    Function f = b.Finish();
    FuseCompareBranches(f);
    REQUIRE(Verify(f));
    CHECK((f.insts[addr].flags & kFlagFusedAddr) != 0);
    CHECK((f.insts[base].flags & kFlagFusedAddr) == 0);  // also an operand of other Adds
    for (const TargetRegs& t : {X64Regs(), A64Regs(), Tiny()}) {
        Allocation a;
        REQUIRE(AllocCheckRun(f, t, 13, "fused-addr", &a));
        CHECK(a.loc[addr].kind == LocKind::None);
    }
    // The verifier rejects a fused address used as anything but an address.
    Function g = f;
    g.insts[base].flags |= kFlagFusedAddr;
    CHECK(!Verify(g));
}

// State homes: values without a register live in their guest register's State field instead of a spill slot. A loop
// carrying 24 FPRs (a V128 phi each) on two vector registers and a 64-byte spill area: without homes it needs 384
// bytes of slots; with them the phis and the values feeding them share the fields, and the back edge has no moves
// into homes for them.
TEST(ir_regalloc_state_homes) {
    Builder b(0x100);
    b.Set(Reg::Ctr, b.Add(b.And(b.Get(Reg::Ctr), b.ConstI32(3)), b.ConstI32(1)));  // 1..4 iterations
    const BlockId h = b.NewBlock(0x104);
    b.Jump(h);
    b.SetInsertBlock(h);
    constexpr uint32_t kN = 24;
    std::vector<ValueId> cur(kN);
    for (uint32_t i = 0; i < kN; ++i) cur[i] = b.Get(FprReg(i));
    for (uint32_t i = 0; i < kN; ++i) b.Set(FprReg(i), b.Ps(Op::PsAdd, cur[i], cur[(i + 1) % kN]));
    const ValueId n = b.Sub(b.Get(Reg::Ctr), b.ConstI32(1));
    b.Set(Reg::Ctr, n);
    const BlockId out = b.NewBlock(0x120);
    b.Branch(b.CrBit(b.CmpU(n, b.ConstI32(0)), 2), out, h);
    b.Seal(h);
    b.Seal(out);
    b.SetInsertBlock(out);
    b.Exit(0x200);
    Function f = b.Finish();
    RunDefaultPasses(f);
    REQUIRE(Verify(f));
    TargetRegs t = Tiny();
    t.spillBytes = 64;
    Allocation a;
    REQUIRE(AllocCheckRun(f, t, 21, "homes", &a));
    uint32_t homedPhis = 0, homedOther = 0;
    for (ValueId v = 0; v < f.insts.size(); ++v) {
        if (a.loc[v].kind != LocKind::StateRemat || f.insts[v].op == Op::LoadReg) continue;
        CHECK(f.insts[v].type == RegType(static_cast<Reg>(a.loc[v].slot)));
        (f.insts[v].op == Op::Phi ? homedPhis : homedOther)++;
    }
    CHECK(homedPhis >= kN - 4);  // (the two vector registers hold a few)
    CHECK(homedOther >= kN - 4);
    CHECK(a.spillBytesUsed <= 64);
    for (const EdgeMoves& e : a.edges) {
        if (e.to != h || e.from == 0) continue;  // the back edge
        uint32_t intoHomes = 0;
        for (uint32_t i = 0; i < e.count; ++i) intoHomes += a.moves[e.first + i].to.kind == LocKind::StateRemat;
        CHECK(intoHomes <= 2);
    }
    for (const TargetRegs& other : {X64Regs(), A64Regs()}) REQUIRE(AllocCheckRun(f, other, 22, "homes-wide"));
}

// The checker's view of State homes: a homed value is fine while nothing reads its field as the program's State; a
// LoadReg of the field, or leaving the region before the StoreReg that ends it, is caught.
TEST(ir_regalloc_checker_state_homes) {
    const TargetRegs t = X64Regs();
    std::string err;
    {
        Builder b(0x100);
        const ValueId v = b.Add(b.Get(GprReg(3)), b.ConstI32(1));
        b.Set(GprReg(4), v);
        b.Exit(0x104);
        const Function f = b.Finish();
        Allocation a;
        REQUIRE(Allocate(f, t, a, &err));
        Allocation homed = a;
        homed.loc[v] = Location{LocKind::StateRemat, 0, static_cast<uint32_t>(GprReg(4))};  // its own register
        CHECK_MSG(CheckAllocation(f, t, homed, &err), "%s", err.c_str());
        IrInterpOptions opt;
        opt.allocation = &homed;
        opt.target = &t;
        std::string diff;
        CHECK_MSG(SameBehaviour(f, f, 31, 4, &diff, &opt), "%s", diff.c_str());
        Allocation bad = a;
        bad.loc[v] = Location{LocKind::StateRemat, 0, static_cast<uint32_t>(GprReg(5))};  // r5 is never stored again
        CHECK(!CheckAllocation(f, t, bad, &err));
        CHECK(err.find("homed") != std::string::npos);
        bad.loc[v] = Location{LocKind::StateRemat, 0, static_cast<uint32_t>(FprReg(1))};  // a field of another type
        CHECK(!CheckAllocation(f, t, bad, &err));
    }
    {
        Builder b(0x100);
        const ValueId v = b.Add(b.Get(GprReg(3)), b.ConstI32(1));
        const ValueId w = b.Get(GprReg(4));  // reads r4's field after v's definition
        b.Set(GprReg(5), b.Add(w, v));
        b.Set(GprReg(4), v);
        b.Exit(0x104);
        const Function f = b.Finish();
        Allocation a;
        REQUIRE(AllocCheckRun(f, t, 32, "home-read", &a));
        CHECK(!(a.loc[v].kind == LocKind::StateRemat && a.loc[v].slot == static_cast<uint32_t>(GprReg(4))));
        Allocation bad = a;
        bad.loc[v] = Location{LocKind::StateRemat, 0, static_cast<uint32_t>(GprReg(4))};
        CHECK(!CheckAllocation(f, t, bad, &err));
    }
    {
        Builder b(0x100);
        const ValueId v = b.Add(b.Get(GprReg(3)), b.ConstI32(1));
        b.Set(GprReg(4), b.ConstI32(7));
        b.Interp(0x104, 0x60000000);  // r4 = 7 is stored before the barrier, over v's home
        b.Set(GprReg(4), v);
        b.Exit(0x108);
        const Function f = b.Finish();
        Allocation a;
        REQUIRE(AllocCheckRun(f, t, 33, "home-clobbered", &a));
        Allocation bad = a;
        bad.loc[v] = Location{LocKind::StateRemat, 0, static_cast<uint32_t>(GprReg(4))};
        CHECK(!CheckAllocation(f, t, bad, &err));
    }
}
