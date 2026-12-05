// Passes: directed checks of what each pass does, and semantics preservation on random functions and states.
#include "harness.h"
#include "ir_test_support.h"

#include "ir/analysis.h"
#include "ir/builder.h"
#include "ir/gqr_specialize.h"
#include "ir/passes.h"
#include "ir/pipeline.h"
#include "ir/print.h"
#include "ir/verify.h"
#include "mem/guest_memory.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

using namespace poyo;
using namespace poyo::ir;
using namespace poyo_test_ir;

namespace {

// Appends a raw instruction to block b before its terminator (for shapes the builder never makes).
ValueId Raw(Function& f, BlockId b, Op op, Type t, ValueId a, uint64_t imm, uint8_t flags) {
    Inst inst;
    inst.op = op;
    inst.type = t;
    inst.a = a;
    inst.imm = imm;
    inst.flags = flags;
    f.insts.push_back(inst);
    const ValueId v = static_cast<ValueId>(f.insts.size() - 1);
    auto& insts = f.blocks[b].insts;
    insts.insert(insts.end() - 1, v);
    return v;
}

// Finishes a conditional branch to two exit blocks (optionally setting a GPR in each arm).
void MakeBranchExit(Builder& b, ValueId cond, uint32_t pc, uint32_t exitT, uint32_t exitF, int setGpr = -1) {
    const BlockId bt = b.NewBlock(pc + 4), bf = b.NewBlock(pc + 8);
    b.Branch(cond, bt, bf);
    b.Seal(bt);
    b.Seal(bf);
    b.SetInsertBlock(bt);
    if (setGpr >= 0) b.Set(GprReg(static_cast<uint32_t>(setGpr)), b.ConstI32(1));
    b.Exit(exitT);
    b.SetInsertBlock(bf);
    if (setGpr >= 0) b.Set(GprReg(static_cast<uint32_t>(setGpr)), b.ConstI32(2));
    b.Exit(exitF);
}

ValueId At(Builder& b, ValueId base, uint32_t off) { return off ? b.Add(base, b.ConstI32(off)) : base; }

template <typename InitMemFn, typename CheckFn>
void CompareOnGuestMem(const Function& before, const Function& after, const State& init, InitMemFn initMem,
                       CheckFn check) {
    auto m0 = GuestMemory::Create(), m1 = GuestMemory::Create();
    REQUIRE(m0 && m1);
    initMem(*m0);
    initMem(*m1);
    State s0 = init, s1 = init;
    const IrResult r0 = RunIr(before, s0, m0->MakeBus());
    const IrResult r1 = RunIr(after, s1, m1->MakeBus());
    CHECK_EQ(static_cast<int>(r0.kind), static_cast<int>(r1.kind));
    std::string diff;
    CHECK_MSG(SameState(s0, s1, &diff), "%s", diff.c_str());
    check(s0, s1, *m0, *m1);
}

}  // namespace

TEST(ir_pass_fold_constants) {
    Builder b(0x100);
    const ValueId k = b.Add(b.ConstI32(2), b.ConstI32(3));
    const ValueId x = b.Get(GprReg(4));
    b.Set(GprReg(3), b.Add(b.Mul(x, b.ConstI32(1)), b.Sub(k, k)));  // x
    b.Set(GprReg(5), b.Shl(x, b.ConstI32(40)));                       // 0
    b.Set(GprReg(6), b.Sar(x, b.ConstI32(3)));                        // SarI 3
    b.Set(GprReg(7), b.Add(b.ConstI32(7), x));                        // constant moves right
    b.Set(CrReg(0), b.CmpS(k, b.ConstI32(9)));                        // folded crv
    b.Exit(0x104);
    Function f = b.Finish();
    Function before = f;
    CHECK(FoldConstants(f));
    EliminateDeadCode(f);
    REQUIRE(VerifyOk(f, "fold"));
    CHECK_EQ(CountOp(f, Op::Mul), 0u);
    CHECK_EQ(CountOp(f, Op::Sub), 0u);
    CHECK_EQ(CountOp(f, Op::Shl), 0u);
    CHECK_EQ(CountOp(f, Op::Sar), 0u);
    CHECK_EQ(CountOp(f, Op::SarI), 1u);
    CHECK_EQ(CountOp(f, Op::CmpS), 0u);
    for (const Block& blk : f.blocks)
        for (ValueId v : blk.insts)
            if (f.insts[v].op == Op::Add) CHECK(f.insts[f.insts[v].b].op == Op::ConstI32);
    std::string diff;
    CHECK_MSG(SameBehaviour(before, f, 11, 50, &diff), "%s", diff.c_str());
}

TEST(ir_pass_fold_branch_removes_edge) {
    Builder b(0x100);
    const BlockId t = b.NewBlock(0x110), e = b.NewBlock(0x120), m = b.NewBlock(0x130);
    b.Branch(b.CrBit(b.CmpS(b.ConstI32(1), b.ConstI32(2)), 0), t, e);  // 1 < 2: true
    b.Seal(t);
    b.Seal(e);
    b.SetInsertBlock(t);
    b.Set(GprReg(3), b.ConstI32(10));
    b.Jump(m);
    b.SetInsertBlock(e);
    b.Set(GprReg(3), b.ConstI32(20));
    b.Jump(m);
    b.Seal(m);
    b.SetInsertBlock(m);
    b.Exit(0x200);
    Function f = b.Finish();
    const Function before = f;
    RunDefaultPasses(f);
    REQUIRE(VerifyOk(f, "branch fold"));
    CHECK_EQ(CountOp(f, Op::Branch), 0u);
    CHECK_EQ(CountOp(f, Op::Phi), 0u);
    CHECK_EQ(f.blocks.size(), 3u);  // the false arm is gone
    std::string diff;
    CHECK_MSG(SameBehaviour(before, f, 12, 10, &diff), "%s", diff.c_str());
}

TEST(ir_pass_dce_keeps_effects) {
    Builder b(0x100);
    b.Add(b.Get(GprReg(3)), b.ConstI32(1));  // dead
    b.Load32(b.Get(GprReg(4)));              // dead load
    b.Store32(b.Get(GprReg(4)), b.ConstI32(5));
    b.CallHelper(HelperId::MfTbl);           // side effect, result unused
    b.Exit(0x104);
    Function f = b.Finish();
    CHECK(EliminateDeadCode(f));
    REQUIRE(VerifyOk(f, "dce"));
    CHECK_EQ(CountOp(f, Op::Add), 0u);
    CHECK_EQ(CountOp(f, Op::Load32), 0u);
    CHECK_EQ(CountOp(f, Op::Store32), 1u);
    CHECK_EQ(CountOp(f, Op::CallHelper), 1u);
    CHECK_EQ(CountOp(f, Op::LoadReg), 1u);  // r4 (r3 was only read by the dead Add)
}

TEST(ir_pass_cleanup_phis) {
    // A phi made trivial by removing a predecessor edge.
    Builder b(0x100);
    const BlockId t = b.NewBlock(0x110), m = b.NewBlock(0x130);
    b.Branch(b.ConstI32(1), t, m);
    b.Seal(t);
    b.SetInsertBlock(t);
    b.Set(GprReg(3), b.ConstI32(10));
    b.Jump(m);
    b.Seal(m);
    b.SetInsertBlock(m);
    b.Set(GprReg(4), b.Get(GprReg(3)));
    b.Exit(0x200);
    Function f = b.Finish();
    CHECK_EQ(CountOp(f, Op::Phi), 1u);
    FoldConstants(f);
    CHECK(CleanupPhis(f));
    REQUIRE(VerifyOk(f, "phis"));
    CHECK_EQ(CountOp(f, Op::Phi), 0u);
}

TEST(ir_pass_forward_reg_loads_and_dead_stores) {
    Builder b(0x100);
    b.Set(GprReg(3), b.ConstI32(1));
    b.Exit(0x104);
    Function f = b.Finish();
    // entry: ... StoreReg r3, k; [LoadReg r3; StoreReg r3, k; StoreReg r4, load] Exit
    ValueId k = kNoValue;
    for (ValueId v : f.blocks[0].insts)
        if (f.insts[v].op == Op::ConstI32) k = v;
    const ValueId load = Raw(f, 0, Op::LoadReg, Type::I32, kNoValue, 3, 0);
    Raw(f, 0, Op::StoreReg, Type::None, k, 3, kFlagSideEffect);
    Raw(f, 0, Op::StoreReg, Type::None, load, 4, kFlagSideEffect);
    const ValueId k2 = Raw(f, 0, Op::ConstI32, Type::I32, kNoValue, 2, 0);
    Raw(f, 0, Op::StoreReg, Type::None, k2, 4, kFlagSideEffect);  // overwrites the previous r4 store
    REQUIRE(VerifyOk(f, "raw"));
    const Function before = f;
    CHECK(ForwardRegLoads(f));
    REQUIRE(VerifyOk(f, "forward"));
    CHECK_EQ(CountOp(f, Op::LoadReg), 0u);  // r3's load is the stored constant
    CHECK(EliminateDeadStores(f));
    REQUIRE(VerifyOk(f, "dead stores"));
    uint32_t r4 = 0, r3 = 0;
    for (ValueId v : f.blocks[0].insts) {
        if (f.insts[v].op == Op::StoreReg && f.insts[v].imm == 4) ++r4;
        if (f.insts[v].op == Op::StoreReg && f.insts[v].imm == 3) ++r3;
    }
    CHECK_EQ(r4, 1u);
    CHECK_EQ(r3, 1u);
    std::string diff;
    CHECK_MSG(SameBehaviour(before, f, 13, 10, &diff), "%s", diff.c_str());
}

TEST(ir_pass_dead_stores_respect_barriers) {
    Builder b(0x100);
    b.Set(GprReg(3), b.ConstI32(1));
    b.Interp(0x104, 0);
    b.Set(GprReg(3), b.ConstI32(2));
    b.Exit(0x108);
    Function f = b.Finish();
    CHECK(!EliminateDeadStores(f));  // the store before the barrier is read by it
    CHECK_EQ(CountOp(f, Op::StoreReg), 2u);
}

TEST(ir_pass_fuse_compare_branch) {
    Builder b(0x100);
    const ValueId c = b.CmpS(b.Get(GprReg(3)), b.Get(GprReg(4)));
    b.Set(CrReg(0), c);
    MakeBranchExit(b, b.CrBit(c, 1), 0x10C, 0x200, 0x300);
    Function f = b.Finish();
    FuseCompareBranches(f);
    REQUIRE(VerifyOk(f, "fuse"));
    const Inst& br = f.insts[f.blocks[0].insts.back()];
    CHECK(br.op == Op::Branch);
    CHECK((br.flags & kFlagFusedCmp) != 0);
    CHECK((f.insts[br.a].flags & kFlagFusedCmp) != 0);
    // A second use of the CrBit prevents fusion.
    Builder b2(0x100);
    const ValueId bit = b2.CrBit(b2.CmpU(b2.Get(GprReg(3)), b2.Get(GprReg(4))), 2);
    b2.Set(GprReg(5), bit);
    MakeBranchExit(b2, bit, 0x10C, 0x200, 0x300);
    Function g = b2.Finish();
    FuseCompareBranches(g);
    CHECK((g.insts[g.blocks[0].insts.back()].flags & kFlagFusedCmp) == 0);
}

TEST(ir_pass_split_critical_edges) {
    Builder b(0x100);
    const BlockId t = b.NewBlock(0x110), m = b.NewBlock(0x130);
    b.Branch(b.Get(GprReg(7)), t, m);  // block0 -> m is critical (block0 has 2 succs, m has 2 preds)
    b.Seal(t);
    b.SetInsertBlock(t);
    b.Set(GprReg(3), b.ConstI32(10));
    b.Jump(m);
    b.Seal(m);
    b.SetInsertBlock(m);
    b.Set(GprReg(4), b.Get(GprReg(3)));
    b.Exit(0x200);
    Function f = b.Finish();
    const Function before = f;
    CHECK(SplitCriticalEdges(f));
    REQUIRE(VerifyOk(f, "split"));
    CHECK_EQ(f.blocks.size(), 4u);
    std::string diff;
    CHECK_MSG(SameBehaviour(before, f, 14, 20, &diff), "%s", diff.c_str());
}

TEST(ir_pass_random_semantics_preserved) {
    Rng rng(poyo_test::Seed() + 1);
    using Pass = bool (*)(Function&);
    struct Named {
        const char* name;
        Pass pass;
    };
    const Named passes[] = {
        {"dce", &EliminateDeadCode},
        {"fold", &FoldConstants},
        {"unreachable", &RemoveUnreachableBlocks},
        {"phis", &CleanupPhis},
        {"forward", &ForwardRegLoads},
        {"deadstores", &EliminateDeadStores},
        {"split", &SplitCriticalEdges},
        {"clean", &EliminateCleanValues},
        {"lanes", &SimplifyLanes},
        {"coalesce-stores-2", [](Function& f) -> bool { const bool c = CoalesceStores(f, 2); return EliminateDeadCode(f) || c; }},
        {"coalesce-stores-3", [](Function& f) -> bool { const bool c = CoalesceStores(f, 3); return EliminateDeadCode(f) || c; }},
    };
    uint32_t grouped = 0;
    for (int i = 0; i < 150; ++i) {
        const Function f = RandomFunction(rng);
        for (const Named& p : passes) {
            Function g = f;
            p.pass(g);
            grouped += CountOp(g, Op::StoreGuard);
            std::string err;
            if (!Verify(g, &err)) {
                CHECK_MSG(false, "function %d after %s: %s", i, p.name, err.c_str());
                std::fprintf(stderr, "before:\n%s\nafter:\n%s", Print(f).c_str(), Print(g).c_str());
                return;
            }
            std::string diff;
            if (!SameBehaviour(f, g, static_cast<uint64_t>(i), 6, &diff)) {
                CHECK_MSG(false, "function %d after %s: %s", i, p.name, diff.c_str());
                std::fprintf(stderr, "before:\n%s\nafter:\n%s", Print(f).c_str(), Print(g).c_str());
                return;
            }
        }
        Function g = f;
        RunDefaultPasses(g);
        std::string err, diff;
        if (!Verify(g, &err) || !SameBehaviour(f, g, static_cast<uint64_t>(i), 6, &diff)) {
            CHECK_MSG(false, "function %d after the pipeline: %s%s", i, err.c_str(), diff.c_str());
            std::fprintf(stderr, "before:\n%s\nafter:\n%s", Print(f).c_str(), Print(g).c_str());
            return;
        }
    }
    CHECK(grouped > 20);
}

// Lane algebra: a chain of double ops reads the previous result directly (no Ps0 of a rebuilt pair), only the last
// InsertPs0 survives, repeated Ps0 of one pair are shared across dominating blocks, and lane round trips fold.
TEST(ir_pass_simplify_lanes) {
    Builder b(0x100);
    const BlockId t = b.NewBlock(0x108), e = b.NewBlock(0x110);
    // f3 = f1 * f2 (double, ps1 of f3 kept); f3 = f3 + f1; f4 = single(f3 * f3); f5 = {f4.ps1, f4.ps0} rebuilt.
    const ValueId f1 = b.Get(FprReg(1)), f2 = b.Get(FprReg(2));
    const ValueId m = b.FMul(b.Ps0(f1), b.Ps0(f2));
    b.Set(FprReg(3), b.InsertPs0(b.Get(FprReg(3)), m));
    const ValueId s = b.FAdd(b.Ps0(b.Get(FprReg(3))), b.Ps0(f1));
    b.Set(FprReg(3), b.InsertPs0(b.Get(FprReg(3)), s));
    const ValueId p3 = b.Get(FprReg(3));
    b.Set(FprReg(4), b.Dup(b.FMulS(b.Ps0(p3), b.Ps0(p3))));
    const ValueId p4 = b.Get(FprReg(4));
    b.Set(FprReg(5), b.MakePair(b.Ps1(p4), b.Ps0(p4)));
    b.Set(FprReg(6), b.MakePair(b.Ps0(f2), b.Ps1(f2)));                       // == f2
    b.Set(GprReg(3), b.Trunc(b.F64ToBits(b.BitsToF64(b.Get(CrReg(2))))));      // round trip
    b.Branch(b.CrBit(b.CmpS(b.Get(GprReg(4)), b.ConstI32(0)), 0), t, e);
    b.Seal(t);
    b.Seal(e);
    b.SetInsertBlock(t);
    b.Set(FprReg(7), b.Dup(b.Ps0(b.Get(FprReg(1)))));  // Ps0(f1) again: shared with the entry block's
    b.Exit(0x200);
    b.SetInsertBlock(e);
    b.Exit(0x300);
    Function f = b.Finish();
    const Function before = f;
    RunDefaultPasses(f);
    REQUIRE(VerifyOk(f, "lanes"));
    std::string diff;
    CHECK_MSG(SameBehaviour(before, f, 31, 40, &diff), "%s\n%s", diff.c_str(), Print(f).c_str());
    // Ps0(f1), Ps0(f2) once each; no Ps1 (f4's lanes are the FMulS result, f6 is f2); one InsertPs0 (f3).
    CHECK_EQ(CountOp(f, Op::Ps0), 2u);
    CHECK_EQ(CountOp(f, Op::Ps1), 0u);
    CHECK_EQ(CountOp(f, Op::InsertPs0), 1u);
    CHECK_EQ(CountOp(f, Op::MakePair), 0u);
    CHECK_EQ(CountOp(f, Op::BitsToF64), 0u);
    // f4 = Dup(x); f5 = MakePair(Ps1(Dup x), Ps0(Dup x)) = MakePair(x, x) = Dup(x), the same value; f7.
    CHECK_EQ(CountOp(f, Op::Dup), 2u);
}

// Clean values: after a call on one path, joins merge different LoadRegs of the same register. A phi State already
// holds becomes a LoadReg at the join, and an exit no longer stores a register whose value is State's.
TEST(ir_pass_clean_phis_after_calls) {
    Builder b(0x100);
    const BlockId t = b.NewBlock(0x108), e = b.NewBlock(0x110), join = b.NewBlock(0x120);
    b.Branch(b.CrBit(b.CmpU(b.Get(GprReg(4)), b.ConstI32(0)), 2), t, e);
    b.Seal(t);
    b.Seal(e);
    b.SetInsertBlock(t);
    const BlockId cont = b.Call(0x400, 0x10C);
    b.SetInsertBlock(cont);
    b.Jump(join);
    b.SetInsertBlock(e);
    b.Set(GprReg(5), b.Add(b.Get(GprReg(5)), b.ConstI32(1)));
    b.Set(GprReg(7), b.Get(GprReg(7)));  // "mr r7, r7": modified, but always State's own value
    b.Jump(join);
    b.Seal(join);
    b.SetInsertBlock(join);
    b.Set(GprReg(6), b.Get(GprReg(3)));  // phi(r3 at entry, r3 after the call): clean
    b.Exit(0x200);
    const Function f = b.Finish();
    REQUIRE(Verify(f));
    Function g = f;
    RunDefaultPasses(g);
    REQUIRE(Verify(g));
    uint32_t phis = 0;
    bool storesR7 = false;
    for (const Block& block : g.blocks)
        for (ValueId v : block.insts) {
            phis += g.insts[v].op == Op::Phi;
            storesR7 |= g.insts[v].op == Op::StoreReg && g.insts[v].imm == static_cast<uint32_t>(GprReg(7));
        }
    CHECK_EQ(phis, 1u);  // r5's (really different values); r3's and r7's are gone
    CHECK(!storesR7);
    std::string diff;
    CHECK_MSG(SameBehaviour(f, g, 7, 8, &diff), "%s", diff.c_str());
}

// StateValues must not claim anything a predecessor contradicts: a register stored with a new value on one path, or
// reloaded after a barrier, is not State's at the join unless a phi merges exactly what State holds on each edge.
TEST(ir_pass_state_values_claims) {
    Builder b(0x100);
    const BlockId t = b.NewBlock(0x108), e = b.NewBlock(0x110), join = b.NewBlock(0x120);
    const ValueId r3 = b.Get(GprReg(3));
    b.Branch(b.CrBit(b.CmpU(b.Get(GprReg(4)), b.ConstI32(0)), 2), t, e);
    b.Seal(t);
    b.Seal(e);
    b.SetInsertBlock(t);
    b.Set(GprReg(3), b.ConstI32(9));
    b.Interp(0x108, 0x60000000);  // a barrier: r3 = 9 is stored before it, r3 is reloaded after it
    b.Jump(join);
    b.SetInsertBlock(e);
    b.Jump(join);
    b.Seal(join);
    b.SetInsertBlock(join);
    b.Set(GprReg(6), b.Get(GprReg(3)));
    b.Exit(0x200);
    Function f = b.Finish();
    REQUIRE(Verify(f));
    const StateValues sv = ComputeStateValues(f);
    const ValueId claim = sv.In(join, GprReg(3));
    REQUIRE(claim != kNoValue);
    CHECK(f.insts[claim].op == Op::Phi);  // r3 at entry on one edge, r3 reloaded after the Interp on the other
    CHECK(sv.In(join, GprReg(6)) == kNoValue || f.insts[sv.In(join, GprReg(6))].op == Op::LoadReg);
    CHECK(sv.In(t, GprReg(3)) == r3);
    Function g = f;
    CHECK(EliminateCleanValues(g));
    REQUIRE(Verify(g));
    std::string diff;
    CHECK_MSG(SameBehaviour(f, g, 9, 8, &diff), "%s", diff.c_str());
}

// ---------------------------------------------------------------------------------------------------------------
// CoalesceStores

namespace {

// The guards of f in order, and how many GStores read each.
std::vector<std::pair<ValueId, uint32_t>> Guards(const Function& f) {
    std::vector<std::pair<ValueId, uint32_t>> out;
    for (const Block& blk : f.blocks)
        for (ValueId v : blk.insts) {
            const Inst& in = f.insts[v];
            if (in.op == Op::StoreGuard) out.push_back({v, 0});
            if (IsGuardedStore(in))
                for (auto& [g, n] : out)
                    if (g == in.a) ++n;
        }
    return out;
}

bool CoalesceChecked(Function& f, const char* what, uint32_t minMembers = 3) {
    const Function before = f;
    CoalesceStores(f, minMembers);
    EliminateDeadCode(f);
    if (!VerifyOk(f, what)) return false;
    std::string diff;
    if (!SameBehaviour(before, f, 21, 40, &diff)) {
        CHECK_MSG(false, "%s: %s\nbefore:\n%s\nafter:\n%s", what, diff.c_str(), Print(before).c_str(), Print(f).c_str());
        return false;
    }
    return true;
}

// A base in r3 the random states point into the test memory: kMemBase + 0x100 + (r3 & 0xE00) (+ r4 & 3 for
// unaligned bases).
ValueId TestBase(Builder& b, bool unaligned = false) {
    ValueId off = b.And(b.Get(GprReg(3)), b.ConstI32(0xE00));
    if (unaligned) off = b.Add(off, b.And(b.Get(GprReg(4)), b.ConstI32(3)));
    return b.Add(off, b.ConstI32(poyo_test_ir::kMemBase + 0x100));
}

}  // namespace

TEST(ir_pass_coalesce_stores_basic) {
    Builder b(0x100);
    const ValueId base = TestBase(b);
    for (uint32_t k = 0; k < 4; ++k) b.Store32(At(b, base, 4 * k), b.Get(GprReg(5 + k)));
    b.Exit(0x104);
    Function f = b.Finish();
    REQUIRE(CoalesceChecked(f, "basic"));
    const auto guards = Guards(f);
    REQUIRE(guards.size() == 1u);
    CHECK_EQ(guards[0].second, 4u);
    CHECK_EQ(CountOpGuarded(f, Op::Store32, false), 0u);
    CHECK_EQ(GuardSpan(f.insts[guards[0].first]), 16u);
    // The guard comes right before the first store, the stores keep their order (offsets 0, 4, 8, 12).
    uint32_t next = 0;
    for (ValueId v : f.blocks[0].insts)
        if (f.insts[v].op == Op::Store32 && (f.insts[v].flags & kFlagGuarded)) CHECK_EQ(f.insts[v].imm, 4u * next++);
}

TEST(ir_pass_coalesce_stores_stwu_chain) {
    // A prologue: stw r0,4(r1); stwu r1,-16(r1); stw r31,12(r1); stw r30,8(r1): one group over [r1-16, r1+8).
    Builder b(0x100);
    const ValueId r1 = TestBase(b);
    b.Store32(At(b, r1, 4), b.Get(GprReg(0)));
    const ValueId nr1 = At(b, r1, static_cast<uint32_t>(-16));
    b.Store32(nr1, r1);
    b.Set(GprReg(1), nr1);
    b.Store32(At(b, nr1, 12), b.Get(GprReg(31)));
    b.Store32(At(b, nr1, 8), b.Get(GprReg(30)));
    b.Exit(0x104);
    Function f = b.Finish();
    REQUIRE(CoalesceChecked(f, "stwu"));
    const auto guards = Guards(f);
    REQUIRE(guards.size() == 1u);
    CHECK_EQ(guards[0].second, 4u);
    const Inst& g = f.insts[guards[0].first];
    CHECK_EQ(GuardSpan(g), 24u);  // r1-16 .. r1+8
    CHECK_EQ(GuardLo(g), -16);
}

TEST(ir_pass_coalesce_stores_mixed_and_unaligned) {
    Builder b(0x100);
    const ValueId base = TestBase(b, true);
    b.Store8(At(b, base, 3), b.Get(GprReg(5)));
    b.Store16(At(b, base, 5), b.Get(GprReg(6)));
    b.Set(GprReg(9), b.Load32(At(b, base, 4)));  // loads in between are fine
    b.Store64(At(b, base, 9), b.Get(CrReg(1)));
    b.StoreRev32(base, b.Get(GprReg(7)));
    b.StoreRev16(At(b, base, 17), b.Get(GprReg(8)));
    b.Exit(0x104);
    Function f = b.Finish();
    REQUIRE(CoalesceChecked(f, "mixed"));
    const auto guards = Guards(f);
    REQUIRE(guards.size() == 1u);
    CHECK_EQ(guards[0].second, 5u);
    CHECK_EQ(GuardSpan(f.insts[guards[0].first]), 19u);
}

TEST(ir_pass_coalesce_stores_breakers) {
    // A helper, an interpreter fallback, a cache flush: each ends the group (3 + 2 stores: only the first run forms
    // one with minMembers 3).
    for (int kind = 0; kind < 3; ++kind) {
        Builder b(0x100);
        const ValueId base = TestBase(b);
        b.Set(GprReg(20), base);
        for (uint32_t k = 0; k < 3; ++k) b.Store32(At(b, base, 4 * k), b.Get(GprReg(5)));
        if (kind == 0) b.CallHelper(HelperId::MtSpr, 272, b.Get(GprReg(6)));
        if (kind == 1) b.Interp(0x104, 0x7C0004AC);
        if (kind == 2) b.Icbi(b.Get(GprReg(20)));
        const ValueId base2 = b.Get(GprReg(20));
        for (uint32_t k = 3; k < 5; ++k) b.Store32(At(b, base2, 4 * k), b.Get(GprReg(5)));
        b.Exit(0x108);
        Function f = b.Finish();
        REQUIRE(CoalesceChecked(f, "breakers"));
        const auto guards = Guards(f);
        REQUIRE(guards.size() == 1u);
        CHECK_EQ(guards[0].second, 3u);
        CHECK_EQ(CountOpGuarded(f, Op::Store32, false), 2u);
    }
    // Calls end blocks: stores on either side of a call are never grouped together.
    Builder b(0x100);
    const ValueId base = TestBase(b);
    b.Set(GprReg(20), base);
    for (uint32_t k = 0; k < 2; ++k) b.Store32(At(b, base, 4 * k), b.Get(GprReg(5)));
    b.SetInsertBlock(b.Call(0x2000, 0x104));
    const ValueId base2 = b.Get(GprReg(20));
    for (uint32_t k = 2; k < 4; ++k) b.Store32(At(b, base2, 4 * k), b.Get(GprReg(5)));
    b.Exit(0x108);
    Function f = b.Finish();
    REQUIRE(CoalesceChecked(f, "call", 2));
    CHECK_EQ(Guards(f).size(), 2u);
}

TEST(ir_pass_coalesce_stores_not_mmio_constants) {
    // Constant addresses in the MMIO window stay plain stores (a guard there always fails, and the backends append
    // stores to the write-gather pipe inline only as plain constant-address stores); constant RAM ones still group.
    Builder b(0x100);
    for (uint32_t k = 0; k < 4; ++k) b.Store32(b.ConstI32(0xCC008000u), b.Get(GprReg(5)));
    for (uint32_t k = 0; k < 3; ++k) b.Store32(b.ConstI32(0x0D000000u + 4 * k), b.Get(GprReg(6)));
    for (uint32_t k = 0; k < 3; ++k) b.Store32(b.ConstI32(0x80001000u + 4 * k), b.Get(GprReg(7)));
    b.Exit(0x104);
    Function f = b.Finish();
    CoalesceStores(f);
    EliminateDeadCode(f);
    REQUIRE(VerifyOk(f, "mmio constants"));
    const auto guards = Guards(f);
    REQUIRE(guards.size() == 1u);
    CHECK_EQ(guards[0].second, 3u);
    CHECK_EQ(CountOpGuarded(f, Op::Store32, false), 7u);
}

TEST(ir_pass_coalesce_stores_bases_gaps_and_spans) {
    Builder b(0x100);
    const ValueId p = TestBase(b);
    const ValueId q = b.Add(b.And(b.Get(GprReg(4)), b.ConstI32(0x3F0)), b.ConstI32(poyo_test_ir::kMemBase + 0x800));
    // Interleaved stores to two bases: two groups.
    for (uint32_t k = 0; k < 3; ++k) {
        b.Store32(At(b, p, 4 * k), b.Get(GprReg(5)));
        b.Store32(At(b, q, 4 * k), b.Get(GprReg(6)));
    }
    // From p: a cluster far away (a 64-byte gap or more splits; every block of a guard's range holds a member byte).
    for (uint32_t k = 0; k < 3; ++k) b.Store32(At(b, p, 0x100 + 4 * k), b.Get(GprReg(7)));
    b.Store8(At(b, p, 0x10C + 63), b.Get(GprReg(7)));  // 63 bytes after the last: same cluster
    b.Exit(0x104);
    Function f = b.Finish();
    REQUIRE(CoalesceChecked(f, "bases"));
    const auto guards = Guards(f);
    REQUIRE(guards.size() == 3u);
    CHECK_EQ(guards[0].second, 3u);
    CHECK_EQ(guards[1].second, 3u);
    CHECK_EQ(guards[2].second, 4u);
    CHECK_EQ(GuardSpan(f.insts[guards[2].first]), 0x10Cu + 64u - 0x100u);

    // A long run (a 1 KiB unrolled fill): split at kMaxGuardSpan.
    Builder c(0x100);
    const ValueId r = TestBase(c);
    for (uint32_t k = 0; k < 256; ++k) c.Store32(At(c, r, 4 * k), c.Get(GprReg(5)));
    c.Exit(0x104);
    Function g = c.Finish();
    REQUIRE(CoalesceChecked(g, "span"));
    const auto spans = Guards(g);
    REQUIRE(spans.size() == 2u);
    for (const auto& [gv, n] : spans) {
        CHECK_EQ(n, kMaxGuardSpan / 4);
        CHECK_EQ(GuardSpan(g.insts[gv]), kMaxGuardSpan);
    }
}

TEST(ir_pass_coalesce_stores_min_members_and_constants) {
    Builder b(0x100);
    const ValueId base = TestBase(b);
    b.Store32(base, b.Get(GprReg(5)));
    b.Store32(At(b, base, 4), b.Get(GprReg(6)));
    // Constant addresses share one root.
    for (uint32_t k = 0; k < 3; ++k) b.Store16(b.ConstI32(poyo_test_ir::kMemBase + 0x40 + 2 * k), b.Get(GprReg(7)));
    b.Exit(0x104);
    Function f = b.Finish();
    REQUIRE(CoalesceChecked(f, "min"));
    const auto guards = Guards(f);
    REQUIRE(guards.size() == 1u);  // the two r3 stores stay plain with minMembers 3
    CHECK_EQ(guards[0].second, 3u);
    CHECK(f.insts[f.insts[guards[0].first].a].op == Op::ConstI32);
    CHECK_EQ(CountOp(f, Op::Store32), 2u);
}

// The verifier's rules for grouped stores.
TEST(ir_verify_grouped_stores) {
    Builder b(0x100);
    const ValueId base = TestBase(b);
    for (uint32_t k = 0; k < 3; ++k) b.Store32(b.Add(base, b.ConstI32(4 * k)), b.Get(GprReg(5)));
    b.Exit(0x104);
    Function f = b.Finish();
    REQUIRE(CoalesceChecked(f, "verify"));
    ValueId gs = kNoValue, guard = kNoValue;
    for (ValueId v : f.blocks[0].insts) {
        if (f.insts[v].op == Op::Store32 && (f.insts[v].flags & kFlagGuarded) && gs == kNoValue) gs = v;
        if (f.insts[v].op == Op::StoreGuard) guard = v;
    }
    REQUIRE(gs != kNoValue && guard != kNoValue);
    std::string err;
    {
        Function g = f;  // bytes outside the range
        g.insts[gs].imm = 9;
        CHECK(!Verify(g, &err));
    }
    {
        Function g = f;  // a barrier in between
        Inst in;
        in.op = Op::Interp;
        in.flags = kFlagSideEffect | kFlagBarrier;
        in.imm = 0x104;
        g.insts.push_back(in);
        auto& insts = g.blocks[0].insts;
        insts.insert(std::find(insts.begin(), insts.end(), gs), static_cast<ValueId>(g.insts.size() - 1));
        CHECK(!Verify(g, &err));
    }
    {
        Function g = f;  // the token used as a value
        g.insts[gs].b = guard;
        CHECK(!Verify(g, &err));
    }
}

TEST(ir_single_lanes_fres_and_lanes) {
    // FRes preserves single provenance (non-NaN outputs are exact singles, NaNs keep low 29 bits of the input),
    // and Select preserves single provenance when both arms are single.
    Builder b(0x100);
    const ValueId s0 = b.SingleToDouble(b.Get(GprReg(3)));
    const ValueId s1 = b.SingleToDouble(b.Get(GprReg(4)));
    const ValueId d0 = b.Ps0(b.Get(FprReg(1)));
    const ValueId fresSingle = b.FRes(s0);
    const ValueId fresDouble = b.FRes(d0);
    const ValueId selBoth = b.Select(b.Get(GprReg(5)), fresSingle, s1);
    const ValueId selMixed = b.Select(b.Get(GprReg(5)), fresSingle, d0);
    const ValueId psRes = b.Ps(Op::PsRes, b.Get(FprReg(2)));
    const ValueId dupSingle = b.Dup(fresSingle);
    b.Set(FprReg(3), b.MakePair(selBoth, selMixed));
    b.Set(FprReg(4), psRes);
    b.Set(FprReg(5), dupSingle);
    b.Set(FprReg(6), b.Dup(fresDouble));
    b.Exit(0x104);
    Function f = b.Finish();
    REQUIRE(VerifyOk(f, "single lanes"));
    const std::vector<uint8_t> sl = SingleLanes(f);
    CHECK_EQ(sl[fresSingle], 1u);
    CHECK_EQ(sl[fresDouble], 0u);
    CHECK_EQ(sl[selBoth], 1u);
    CHECK_EQ(sl[selMixed], 0u);
    CHECK_EQ(sl[psRes], 3u);
    CHECK_EQ(sl[dupSingle], 3u);
}

TEST(ir_pass_float_copy_fold) {
    // DoubleToSingle(SingleToDouble(x)) -> x for all 32-bit patterns including denormals, -0.0, QNaN, and SNaN.
    Builder b(0x100);
    const ValueId x = b.Get(GprReg(3));
    const ValueId d = b.SingleToDouble(x);
    const ValueId s = b.DoubleToSingle(d);
    b.Set(GprReg(4), s);
    // Also fold DoubleToSingle(SingleToDouble(ConstI32)) -> ConstI32 directly.
    b.Set(GprReg(5), b.DoubleToSingle(b.SingleToDouble(b.ConstI32(0x7F800001u))));
    b.Exit(0x104);
    Function f = b.Finish();
    const Function before = f;
    CHECK(FoldConstants(f));
    EliminateDeadCode(f);
    REQUIRE(VerifyOk(f, "float copy fold"));
    CHECK_EQ(CountOp(f, Op::SingleToDouble), 0u);
    CHECK_EQ(CountOp(f, Op::DoubleToSingle), 0u);

    const uint32_t edgeBits[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x007FFFFFu, 0x807FFFFFu, 0x00800000u,
                                 0x3F800000u, 0x7F7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7F800001u, 0x7FC00001u};
    TestWindow w;
    for (uint32_t bits : edgeBits) {
        State s1{}, s2{};
        s1.gpr[3] = s2.gpr[3] = bits;
        const IrResult r1 = RunFake(before, s1, w.bus());
        const IrResult r2 = RunFake(f, s2, w.bus());
        CHECK_EQ(r1.reason, r2.reason);
        CHECK_EQ(s1.gpr[4], bits);
        CHECK_EQ(s2.gpr[4], bits);
        CHECK_EQ(s1.gpr[5], 0x7F800001u);
        CHECK_EQ(s2.gpr[5], 0x7F800001u);
    }
}

TEST(ir_pass_endian_neutral) {
    // 1. Raw copy Load32 -> Store32 and Load16 -> Store16 become Rev; bitwise flag + EQ-only CmpU get pre-swapped
    //    constants; inequality CmpU (<) stays big-endian Load32.
    Builder b(0x100);
    const ValueId src = TestBase(b);
    const ValueId dst = b.Add(src, b.ConstI32(0x40));
    // Raw 32-bit copy + bitwise op with const + EQ compare
    const ValueId w = b.Load32(src);
    b.Store32(dst, b.Or(b.And(w, b.ConstI32(0x00FF00AAu)), b.ConstI32(0x12003400u)));
    const ValueId eqCmp = b.CmpU(b.And(w, b.ConstI32(0x0000F0F0u)), b.ConstI32(0x0000A050u));
    b.Set(GprReg(5), b.CrBit(eqCmp, 2));  // EQ only -> allowed
    // Raw 16-bit copy + EQ compare
    const ValueId h = b.Load16(b.Add(src, b.ConstI32(4)));
    b.Store16(b.Add(dst, b.ConstI32(4)), h);
    const ValueId hCmp = b.CmpU(b.And(h, b.ConstI32(0x00FFu)), b.ConstI32(0x005Au));
    b.Set(GprReg(6), b.CrBit(hCmp, 2));
    // Inequality compare (<) must stay big-endian Load32.
    const ValueId ltLoad = b.Load32(b.Add(src, b.ConstI32(8)));
    const ValueId ltCmp = b.CmpU(ltLoad, b.ConstI32(0x12345678u));
    b.Set(GprReg(7), b.CrBit(ltCmp, 0));  // LT -> NOT endian-neutral
    b.Exit(0x104);

    Function f = b.Finish();
    const Function before = f;
    CHECK(OptimizeEndianNeutral(f));
    EliminateDeadCode(f);
    REQUIRE(VerifyOk(f, "endian neutral"));
    CHECK_EQ(CountOp(f, Op::LoadRev32), 1u);
    CHECK_EQ(CountOp(f, Op::StoreRev32), 1u);
    CHECK_EQ(CountOp(f, Op::LoadRev16), 1u);
    CHECK_EQ(CountOp(f, Op::StoreRev16), 1u);
    CHECK_EQ(CountOp(f, Op::Load32), 1u);  // ltLoad untouched
    std::string diff;
    CHECK_MSG(SameBehaviour(before, f, 0x55AA, 12, &diff), "%s", diff.c_str());
}

TEST(ir_pass_coalesce_loads_and_pair_memory) {
    // CoalesceLoads + CoalesceStores + PairMemoryOps:
    // - 4 loads from src coalesce into 1 LoadGuard + 4 GLoad*; the two adjacent raw-copy words pair into GLoadRev64 +
    //   GStoreRev64.
    // - Two adjacent constant GStore32s (even emitted hi before lo) pair into GStore64.
    // - An intervening overlapping byte store blocks pairing for the third pair.
    Builder b(0x100);
    const ValueId src = TestBase(b);
    const ValueId dst = b.Add(src, b.ConstI32(0x100));
    const ValueId w0 = b.Load32(src);
    const ValueId w1 = b.Load32(b.Add(src, b.ConstI32(4)));
    const ValueId w2 = b.Load32(b.Add(src, b.ConstI32(8)));
    const ValueId w3 = b.Load16(b.Add(src, b.ConstI32(12)));
    b.Set(GprReg(5), b.Add(w2, w3));
    b.Store32(dst, w0);
    b.Store32(b.Add(dst, b.ConstI32(4)), w1);
    // Reverse-order constant pair at +12 then +8
    b.Store32(b.Add(dst, b.ConstI32(12)), b.ConstI32(0xCAFEBABEu));
    b.Store32(b.Add(dst, b.ConstI32(8)), b.ConstI32(0xDEADBEEFu));
    // Overlapping byte store blocks pairing at +16/+20
    b.Store32(b.Add(dst, b.ConstI32(16)), b.ConstI32(0x11223344u));
    b.Store8(b.Add(dst, b.ConstI32(17)), b.ConstI32(0x99u));
    b.Store32(b.Add(dst, b.ConstI32(20)), b.ConstI32(0x55667788u));
    b.Exit(0x104);

    Function f = b.Finish();
    const Function before = f;
    RunDefaultPasses(f);
    REQUIRE(VerifyOk(f, "coalesce loads + pair memory"));
    CHECK_EQ(CountOp(f, Op::LoadGuard), 1u);
    CHECK_EQ(CountOpGuarded(f, Op::LoadRev64, true), 1u);
    CHECK_EQ(CountOpGuarded(f, Op::StoreRev64, true), 1u);
    CHECK_EQ(CountOpGuarded(f, Op::Store64, true), 1u);
    CHECK_EQ(CountOpGuarded(f, Op::Store32, true), 2u);  // +16 and +20 stayed unpaired due to +17 Store8
    std::string diff;
    CHECK_MSG(SameBehaviour(before, f, 0x9911, 12, &diff), "%s", diff.c_str());
}

TEST(ir_verify_ubfx_and_bfi) {
    Builder b(0x100);
    const ValueId u = b.Ubfx(b.Get(GprReg(3)), 8, 8);
    const ValueId f0 = b.Bfi(b.Get(GprReg(4)), u, 16, 8);
    b.Set(GprReg(5), f0);
    b.Exit(0x104);
    Function f = b.Finish();
    REQUIRE(VerifyOk(f, "ubfx/bfi valid"));
    std::string err;
    {
        Function bad = f;
        bad.insts[u].imm = 8u | (0u << 8);  // width 0
        CHECK(!Verify(bad, &err));
    }
    {
        Function bad = f;
        bad.insts[u].imm = 8u | (25u << 8);  // lsb + width == 33 > 32
        CHECK(!Verify(bad, &err));
    }
    {
        Function bad = f;
        bad.insts[f0].imm = 0u | (32u << 8);  // width 32 > 31
        CHECK(!Verify(bad, &err));
    }
}

TEST(ir_pass_no_snan_and_cross_store_loads) {
    // 1. NaN-oblivious SingleToDouble: set when every use (even through FNeg/Dup) quiets NaNs; unset when escaping
    //    to StoreReg or FSel data arm.
    Builder b(0x100);
    const ValueId sQuiet = b.SingleToDouble(b.Get(GprReg(3)));
    const ValueId sEsc = b.SingleToDouble(b.Get(GprReg(4)));
    const ValueId sum = b.FAddS(b.FNeg(sQuiet), b.SingleToDouble(b.Get(GprReg(5))));
    b.Set(FprReg(1), b.Dup(sum));
    b.Set(FprReg(2), b.Dup(sEsc));
    b.Exit(0x104);
    Function f = b.Finish();
    FuseCompareBranches(f);
    REQUIRE(VerifyOk(f, "no_snan"));
    CHECK((f.insts[sQuiet].flags & kFlagNoSnan) != 0);
    CHECK((f.insts[sEsc].flags & kFlagNoSnan) == 0);

    // 2. CoalesceLoads across an intervening store (read-modify-write) with minMembers = 2.
    Builder c(0x200);
    const ValueId base = TestBase(c);
    const ValueId a0 = c.Load32(base);
    c.Store32(base, c.Add(a0, c.ConstI32(1)));
    const ValueId a1 = c.Load32(c.Add(base, c.ConstI32(4)));
    c.Store32(c.Add(base, c.ConstI32(4)), c.Add(a1, c.ConstI32(2)));
    c.Exit(0x204);
    Function g = c.Finish();
    const Function before = g;
    RunDefaultPasses(g);
    REQUIRE(VerifyOk(g, "cross-store LoadGuard"));
    CHECK_EQ(CountOp(g, Op::LoadGuard), 1u);
    CHECK_EQ(CountOpGuarded(g, Op::Load32, true), 2u);
    std::string diff;
    CHECK_MSG(SameBehaviour(before, g, 0x7788, 12, &diff), "%s", diff.c_str());
}

TEST(ir_pass_extended_branch_fusion) {
    // 1. CmpF -> CrBit -> Branch fuses.
    {
        Builder b(0x100);
        const ValueId bit = b.CrBit(b.CmpF(b.Ps0(b.Get(FprReg(1))), b.Ps0(b.Get(FprReg(2)))), 2);
        MakeBranchExit(b, bit, 0x100, 0x110, 0x114, 3);
        Function f = b.Finish();
        FuseCompareBranches(f);
        REQUIRE(VerifyOk(f, "fused CmpF branch"));
        CHECK((f.insts[f.blocks[0].insts.back()].flags & kFlagFusedCmp) != 0);
        CHECK((f.insts[bit].flags & kFlagFusedCmp) != 0);
    }
    // 2. And(r3, 0x10) -> CmpS(res, 0) -> CrBit(EQ) -> Branch fuses And too.
    {
        Builder b(0x200);
        const ValueId an = b.And(b.Get(GprReg(3)), b.ConstI32(0x10u));
        const ValueId bit = b.CrBit(b.CmpS(an, b.ConstI32(0)), 2);
        MakeBranchExit(b, bit, 0x200, 0x210, 0x214, 4);
        Function f = b.Finish();
        FuseCompareBranches(f);
        REQUIRE(VerifyOk(f, "fused And branch"));
        CHECK((f.insts[f.blocks[0].insts.back()].flags & kFlagFusedCmp) != 0);
        CHECK((f.insts[an].flags & kFlagFusedCmp) != 0);
    }
}

TEST(ir_passes_lower_float_psq_and_forward_mem) {
    // 1. LowerFloatPsqK lowers float (type == 0) PsqLoadK / PsqStoreK so a 6-pair matrix block collapses to
    //    1 LoadGuard + 6 GLoad64 + 6 PsqUnpackF64 and 6 PsqPackF64 + 1 StoreGuard + 6 GStore64, while keeping
    //    non-float PsqLoadK / PsqStoreK untouched.
    {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        const ValueId src = b.Get(GprReg(3));
        const ValueId dst = b.Get(GprReg(4));
        for (uint32_t i = 0; i < 6; ++i) {
            const ValueId p = b.PsqLoadK(At(b, src, i * 8u), false, 0, 0);
            b.PsqStoreK(At(b, dst, i * 8u), p, false, 0, 0);
        }
        const ValueId q = b.PsqLoadK(At(b, src, 48u), true, 7, 2);  // s16: stays PsqLoadK
        b.Set(FprReg(1), q);
        b.Exit(0x80002000u);

        Function before = b.Finish();
        Function after = before;
        REQUIRE(LowerFloatPsqK(after));
        EliminateDeadCode(after);
        ForwardGuestMemory(after);
        CoalesceStores(after);
        CoalesceLoads(after);
        PairMemoryOps(after);
        EliminateDeadCode(after);
        FuseCompareBranches(after);
        REQUIRE(VerifyOk(after, "lowered float PSQ"));

        CHECK_EQ(CountOp(after, Op::LoadGuard), 1u);
        CHECK_EQ(CountOpGuarded(after, Op::Load64, true), 6u);
        CHECK_EQ(CountOp(after, Op::PsqUnpackF64), 6u);
        CHECK_EQ(CountOp(after, Op::PsqPackF64), 6u);
        CHECK_EQ(CountOp(after, Op::StoreGuard), 1u);
        CHECK_EQ(CountOpGuarded(after, Op::Store64, true), 6u);
        CHECK_EQ(CountOp(after, Op::PsqLoadK), 1u);
        CHECK_EQ(CountOp(after, Op::PsqStoreK), 0u);

        State init{};
        init.gpr[3] = 0x80010000u;
        init.gpr[4] = 0x80010100u;
        CompareOnGuestMem(
            before, after, init,
            [](GuestMemory& gm) {
                for (uint32_t i = 0; i < 16; ++i) {
                    const uint32_t w = Bswap32(0x3F800000u + i * 0x00100000u);
                    gm.Write(0x80010000u + 4 * i, &w, 4);
                }
            },
            [](const State&, const State&, GuestMemory& m0, GuestMemory& m1) {
                uint8_t b0[48], b1[48];
                m0.Read(0x80010100u, b0, sizeof b0);
                m1.Read(0x80010100u, b1, sizeof b1);
                CHECK_EQ(std::memcmp(b0, b1, sizeof b0), 0);
            });
    }

    // 2. ForwardGuestMemory: redundant load across non-aliasing same-root store, eviction across 32 MiB MEM1 mirror
    //    alias, constant-RAM store-to-load forwarding (cached -> uncached alias), and negative test for unbacked RAM.
    {
        Builder b(0x80003000u);
        b.NoteCode(0x80003000u);
        const ValueId base = b.Get(GprReg(3));
        const ValueId a0 = b.Load32(base);
        b.Store32(At(b, base, 4u), b.ConstI32(0x11112222u));          // disjoint from [base, +4)
        const ValueId a1 = b.Load32(base);                            // redundant -> forwards a0!
        b.Store32(At(b, base, 0x02000000u), b.ConstI32(0x33334444u)); // MEM1 32 MiB mirror alias!
        const ValueId a2 = b.Load32(base);                            // MUST NOT forward a0!
        // Provably-RAM constant store -> load across cached/uncached alias.
        b.Store32(b.ConstI32(0x80010200u), b.Get(GprReg(4)));
        const ValueId cRam = b.Load32(b.ConstI32(0xC0010200u));       // forwards r4!
        // Unbacked constant store -> load MUST NOT forward (unbacked stores are dropped; reads return 0).
        b.Store32(b.ConstI32(0x08000000u), b.Get(GprReg(4)));
        const ValueId cUnbacked = b.Load32(b.ConstI32(0x08000000u));
        b.Set(GprReg(5), b.Add(a0, a1));
        b.Set(GprReg(6), a2);
        b.Set(GprReg(7), cRam);
        b.Set(GprReg(8), cUnbacked);
        b.Exit(0x80004000u);

        Function before = b.Finish();
        Function after = before;
        REQUIRE(ForwardGuestMemory(after));
        EliminateDeadCode(after);
        REQUIRE(VerifyOk(after, "ForwardGuestMemory"));
        // 5 Load32s originally -> a1 and cRam eliminated -> 3 Load32s remain (a0, a2, cUnbacked).
        CHECK_EQ(CountOp(after, Op::Load32), 3u);

        State init{};
        init.gpr[3] = 0x80010000u;
        init.gpr[4] = 0xDEADBEEFu;
        CompareOnGuestMem(
            before, after, init,
            [](GuestMemory& gm) {
                const uint32_t initBe = Bswap32(0xCAFEBABEu);
                gm.Write(0x80010000u, &initBe, 4);
            },
            [](const State& s0, const State&, GuestMemory&, GuestMemory&) {
                CHECK_EQ(s0.gpr[6], 0x33334444u);
                CHECK_EQ(s0.gpr[7], 0xDEADBEEFu);
                CHECK_EQ(s0.gpr[8], 0u);
            });
    }
}

TEST(Passes_Bswap_Sda_DeadCallStores) {
    // 1. Software 32-bit byte-swap recognition on Load32 -> LoadRev32.
    {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        const ValueId w = b.Load32(b.Get(GprReg(3)));
        const ValueId b0 = b.ShlI(w, 24);
        const ValueId b1 = b.And(b.ShlI(w, 8), b.ConstI32(0x00FF0000u));
        const ValueId b2 = b.And(b.ShrI(w, 8), b.ConstI32(0x0000FF00u));
        const ValueId b3 = b.ShrI(w, 24);
        const ValueId swapped = b.Or(b.Or(b0, b1), b.Or(b2, b3));
        b.Set(GprReg(4), swapped);
        b.Exit(0x80002000u);

        Function before = b.Finish();
        Function after = before;
        REQUIRE(FoldBswapLoads(after));
        EliminateDeadCode(after);
        REQUIRE(VerifyOk(after, "FoldBswapLoads"));
        CHECK_EQ(CountOp(after, Op::Load32), 0u);
        CHECK_EQ(CountOp(after, Op::LoadRev32), 1u);

        TestWindow tw;
        const uint32_t rawBe = Bswap32(0x12345678u);
        std::memcpy(tw.bus().base + 0x1000, &rawBe, 4);
        State s0{}, s1{};
        s0.gpr[3] = s1.gpr[3] = 0x80001000u;
        RunIr(before, s0, tw.bus());
        RunIr(after, s1, tw.bus());
        CHECK_EQ(s0.gpr[4], 0x78563412u);
        CHECK_EQ(s1.gpr[4], 0x78563412u);
    }

    // 4. SDA specialization + read-only .sdata2 float constant folding.
    {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        const ValueId r2 = b.Get(GprReg(2));
        const ValueId addr = b.Add(r2, b.ConstI32(static_cast<uint32_t>(-16)));
        const ValueId bits = b.Load32(addr);
        const ValueId dbl = b.Emit(Op::SingleToDouble, Type::F64, bits);
        b.Set(FprReg(1), b.Dup(dbl));
        b.Exit(0x80002000u);

        Function f = b.Finish();
        SdaAssumption sda;
        sda.usable = 1;
        sda.value[0] = 0x80500100u;
        CHECK_EQ(SpecializeSda(f, sda), 1u);
        CHECK_EQ(f.sdaMask, 1u);
        CHECK_EQ(f.sdaAssumed[0], 0x80500100u);
        FoldConstants(f);
        // 1.5f = 0x3FC00000 (big-endian bytes: 3F C0 00 00)
        auto readMock = [](void*, uint32_t addr, uint8_t* dst, uint32_t sz) noexcept -> bool {
            if (addr != 0x805000F0u || sz != 4) return false;
            dst[0] = 0x3F;
            dst[1] = 0xC0;
            dst[2] = 0x00;
            dst[3] = 0x00;
            return true;
        };
        CHECK_EQ(FoldReadOnlySda2(f, readMock, nullptr), 1u);
        FoldConstants(f);
        EliminateDeadCode(f);
        REQUIRE(VerifyOk(f, "Sda2Fold"));
        CHECK_EQ(CountOp(f, Op::Load32), 0u);
        CHECK_EQ(CountOp(f, Op::SingleToDouble), 0u);
        CHECK_EQ(CountOp(f, Op::ConstF64), 1u);
        // Folded word [0x805000F0, 0x805000F4) must have been added to f.code for invalidation protection.
        bool foundRange = false;
        for (const CodeRange& cr : f.code)
            if (cr.start <= 0x805000F0u && cr.end >= 0x805000F4u) foundRange = true;
        CHECK(foundRange);
    }

    // 5. EliminateDeadCallStores: table-driven callee-prologue dead StoreReg elimination + hook & SDA guards.
    {
        constexpr uint32_t kCallee = 0x80003000u;
        // Callee words: mflr r0 (0x7C0802A6), li r11, 7 (0x39600007), cmpwi cr0, r3, 0 (0x2C030000), blr (0x4E800020)
        const uint32_t calleeWords[4] = {0x7C0802A6u, 0x39600007u, 0x2C030000u, 0x4E800020u};
        auto readCallee = [](void* u, uint32_t addr, uint32_t* out) noexcept -> bool {
            const auto* words = static_cast<const uint32_t*>(u);
            if (addr < kCallee || addr >= kCallee + 16u || (addr & 3u) != 0) return false;
            *out = words[(addr - kCallee) >> 2];
            return true;
        };

        auto makeCaller = [&]() {
            Builder b(0x80001000u);
            b.NoteCode(0x80001000u);
            b.Set(GprReg(2), b.ConstI32(0x805A8E00u));   // SDA: never dropped
            b.Set(GprReg(3), b.ConstI32(42u));           // read by cmpwi: must stay
            b.Set(GprReg(0), b.ConstI32(111u));          // killed by mflr r0
            b.Set(GprReg(11), b.ConstI32(222u));         // killed by li r11, 7
            b.Set(CrReg(0), b.CmpS(b.ConstI32(1u), b.ConstI32(2u)));  // killed by cmpwi cr0
            const BlockId cont = b.Call(kCallee, 0x80001004u);
            b.SetInsertBlock(cont);
            b.Exit(0x80001008u);
            return b.Finish();
        };

        // Unhooked: drops r0, r11, cr0 (3 stores), keeps r2 and r3, merges [kCallee, kCallee+12) into f.code.
        Function f = makeCaller();
        CHECK_EQ(EliminateDeadCallStores(f, readCallee, const_cast<uint32_t*>(calleeWords)), 3u);
        REQUIRE(VerifyOk(f, "EliminateDeadCallStores"));
        CHECK_EQ(CountOp(f, Op::StoreReg), 2u);
        bool hasCalleeRange = false;
        for (const CodeRange& cr : f.code)
            if (cr.start <= kCallee && cr.end >= kCallee + 12u) hasCalleeRange = true;
        CHECK(hasCalleeRange);

        // Hooked callee: must drop 0 stores.
        Function hooked = makeCaller();
        auto isHooked = [](void*, uint32_t pc) noexcept -> bool { return pc == kCallee; };
        CHECK_EQ(EliminateDeadCallStores(hooked, readCallee, const_cast<uint32_t*>(calleeWords), isHooked, nullptr),
                 0u);
        CHECK_EQ(CountOp(hooked, Op::StoreReg), 5u);
    }

    // 6. Single-exact DoubleToSingle fast-path marking (kFlagNoSnan): set after FAddS, NOT after FAdd or SyncFpEnv.
    {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        const ValueId a = b.Ps0(b.Get(FprReg(1)));
        const ValueId c = b.Ps0(b.Get(FprReg(2)));
        const ValueId fs = b.Emit(Op::FAddS, Type::F64, a, c);
        const ValueId d2sFast = b.DoubleToSingle(b.Emit(Op::FNeg, Type::F64, fs));
        const ValueId fd = b.Emit(Op::FAdd, Type::F64, a, c);
        const ValueId d2sDouble = b.DoubleToSingle(fd);
        b.Emit(Op::SyncFpEnv, Type::None, b.ConstI32(0u));
        const ValueId d2sAfterSync = b.DoubleToSingle(fs);
        b.Set(GprReg(3), b.Add(b.Add(d2sFast, d2sDouble), d2sAfterSync));
        b.Exit(0x80002000u);
        Function f = b.Finish();
        FuseCompareBranches(f);
        REQUIRE(VerifyOk(f, "DoubleToSingleFast"));
        CHECK((f.insts[d2sFast].flags & kFlagNoSnan) != 0);
        CHECK((f.insts[d2sDouble].flags & kFlagNoSnan) == 0);
        CHECK((f.insts[d2sAfterSync].flags & kFlagNoSnan) == 0);
    }

    // 7. FuseCompareBranches must NOT fuse an FP compare past an intervening SyncFpEnv.
    {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        const ValueId cmp = b.Emit(Op::CmpF, Type::I64, b.Ps0(b.Get(FprReg(1))), b.Ps0(b.Get(FprReg(2))));
        const ValueId bit = b.CrBit(cmp, 0);
        b.Emit(Op::SyncFpEnv, Type::None, b.ConstI32(4u));  // changes MXCSR/FPCR before branch
        MakeBranchExit(b, bit, 0x8000100Cu, 0x80002000u, 0x80002004u);
        Function f = b.Finish();
        FuseCompareBranches(f);
        REQUIRE(VerifyOk(f, "FuseFpEnvGuard"));
        const Inst& term = f.insts[f.blocks[0].insts.back()];
        CHECK((term.flags & kFlagFusedCmp) == 0);
        CHECK((f.insts[bit].flags & kFlagFusedCmp) == 0);
    }
}
