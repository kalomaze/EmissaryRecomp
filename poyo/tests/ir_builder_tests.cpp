// Builder: SSA construction (phis in loops and diamonds, trivial-phi removal), LoadReg / StoreReg placement around
// the entry, barriers, calls and exits, code ranges.
#include "harness.h"
#include "ir_test_support.h"

#include "ir/builder.h"
#include "ir/print.h"
#include "ir/verify.h"

#include <string>

using namespace poyo;
using namespace poyo::ir;
using namespace poyo_test_ir;

namespace {

// The index of the first instruction with `op` (and imm) in block b, or ~0u.
uint32_t IndexOfOp(const Function& f, BlockId b, Op op, int64_t imm = -1) {
    for (uint32_t i = 0; i < f.blocks[b].insts.size(); ++i) {
        const Inst& inst = f.insts[f.blocks[b].insts[i]];
        if (inst.op == op && (imm < 0 || inst.imm == static_cast<uint64_t>(imm))) return i;
    }
    return ~0u;
}

}  // namespace

TEST(ir_builder_straight_line_loads_once_stores_modified) {
    Builder b(0x80001000u);
    const ValueId x = b.Get(GprReg(3));
    const ValueId y = b.Get(GprReg(3));
    CHECK_EQ(x, y);
    b.Set(GprReg(4), b.Add(x, b.ConstI32(1)));
    b.Set(GprReg(4), b.Add(b.Get(GprReg(4)), b.Get(GprReg(5))));
    b.Exit(0x80001010u);
    const Function f = b.Finish();
    REQUIRE(VerifyOk(f));
    CHECK_EQ(CountOp(f, 0, Op::LoadReg, 3), 1u);
    CHECK_EQ(CountOp(f, 0, Op::LoadReg, 4), 0u);  // r4 was Set before any Get
    CHECK_EQ(CountOp(f, 0, Op::LoadReg, 5), 1u);
    CHECK_EQ(CountOp(f, 0, Op::StoreReg, 4), 1u);
    CHECK_EQ(CountOp(f, 0, Op::StoreReg, 3), 0u);  // never Set: not stored
    // LoadRegs at the block start, the StoreReg right before the exit.
    CHECK_EQ(f.insts[f.blocks[0].insts[0]].op, Op::LoadReg);
    CHECK_EQ(IndexOfOp(f, 0, Op::StoreReg, 4) + 2, static_cast<uint32_t>(f.blocks[0].insts.size()));

    TestWindow w;
    State s{};
    s.gpr[3] = 10;
    s.gpr[5] = 7;
    const IrResult r = RunIr(f, s, w.bus());
    CHECK(r.kind == IrExitKind::Exit);
    CHECK_EQ(s.pc, 0x80001010u);
    CHECK_EQ(s.gpr[4], 18u);
}

TEST(ir_builder_diamond_phi) {
    Builder b(0x100);
    const BlockId t = b.NewBlock(0x110), e = b.NewBlock(0x120), m = b.NewBlock(0x130);
    b.Branch(b.CrBit(b.Get(CrReg(0)), 2), t, e);
    b.Seal(t);
    b.Seal(e);
    b.SetInsertBlock(t);
    b.Set(GprReg(3), b.ConstI32(1));
    b.Jump(m);
    b.SetInsertBlock(e);
    b.Set(GprReg(4), b.ConstI32(2));
    b.Jump(m);
    b.Seal(m);
    b.SetInsertBlock(m);
    b.Set(GprReg(5), b.Add(b.Get(GprReg(3)), b.Get(GprReg(4))));
    b.Exit(0x200);
    const Function f = b.Finish();
    REQUIRE(VerifyOk(f));
    // r3 and r4 differ by path: two phis at the merge (the r5 add and the exit stores read them).
    CHECK_EQ(CountOp(f, m, Op::Phi), 2u);
    // Unmodified-path values come from the entry block's LoadRegs.
    CHECK_EQ(CountOp(f, 0, Op::LoadReg, 3), 1u);
    CHECK_EQ(CountOp(f, 0, Op::LoadReg, 4), 1u);
    CHECK_EQ(CountOp(f, m, Op::StoreReg), 3u);

    TestWindow w;
    for (int eq = 0; eq < 2; ++eq) {
        State s{};
        s.cr[0] = eq ? 0 : 5;  // EQ set when the low word is 0
        s.gpr[3] = 100;
        s.gpr[4] = 200;
        RunIr(f, s, w.bus());
        CHECK_EQ(s.gpr[5], eq ? 1u + 200u : 100u + 2u);
        CHECK_EQ(s.gpr[3], eq ? 1u : 100u);
        CHECK_EQ(s.gpr[4], eq ? 200u : 2u);
    }
}

TEST(ir_builder_loop_phis_and_trivial_phi_removal) {
    // r3 = sum of 1..ctr; r4 read in the loop but never written (its header phi is trivial and removed).
    Builder b(0x100);
    b.Set(GprReg(3), b.ConstI32(0));
    const BlockId h = b.NewBlock(0x104);
    b.Jump(h);
    b.SetInsertBlock(h);  // unsealed: the back edge is not known yet
    const ValueId ctr = b.Get(Reg::Ctr);
    b.Set(GprReg(3), b.Add(b.Add(b.Get(GprReg(3)), ctr), b.Get(GprReg(4))));
    const ValueId next = b.Sub(ctr, b.ConstI32(1));
    b.Set(Reg::Ctr, next);
    const BlockId x = b.NewBlock(0x120);
    b.Branch(b.CrBit(b.CmpU(next, b.ConstI32(0)), 2), x, h);
    b.Seal(h);
    b.Seal(x);
    b.SetInsertBlock(x);
    b.Exit(0x200);
    const Function f = b.Finish();
    REQUIRE(VerifyOk(f));
    CHECK_EQ(CountOp(f, h, Op::Phi), 2u);  // r3 and ctr; not r4
    CHECK_EQ(CountOp(f, 0, Op::LoadReg, 4), 1u);
    CHECK_EQ(CountOp(f, Op::LoadReg, static_cast<int64_t>(Reg::Ctr)), 1u);

    TestWindow w;
    State s{};
    s.ctr = 5;
    s.gpr[4] = 1000;
    RunIr(f, s, w.bus());
    CHECK_EQ(s.gpr[3], 15u + 5000u);
    CHECK_EQ(s.ctr, 0u);
}

TEST(ir_builder_exit_before_later_set_stores_phi) {
    // The loop header's exit is emitted before the body sets r5: Finish must still store r5 there (the region may
    // have changed it on an earlier iteration).
    Builder b(0x100);
    b.Set(GprReg(6), b.ConstI32(0));
    const BlockId h = b.NewBlock(0x104), body = b.NewBlock(0x110), out = b.NewBlock(0x120);
    b.Jump(h);
    b.SetInsertBlock(h);
    const ValueId i = b.Get(GprReg(6));
    b.Branch(b.CrBit(b.CmpU(i, b.ConstI32(3)), 2), out, body);
    b.Seal(out);
    b.Seal(body);
    b.SetInsertBlock(out);
    b.Exit(0x300);  // emitted before any Set of r5
    b.SetInsertBlock(body);
    b.Set(GprReg(5), b.Add(b.Get(GprReg(5)), b.ConstI32(10)));
    b.Set(GprReg(6), b.Add(b.Get(GprReg(6)), b.ConstI32(1)));
    b.Jump(h);
    b.Seal(h);
    const Function f = b.Finish();
    REQUIRE(VerifyOk(f));
    CHECK_EQ(CountOp(f, out, Op::StoreReg, 5), 1u);
    CHECK_EQ(CountOp(f, out, Op::StoreReg, 6), 1u);
    TestWindow w;
    State s{};
    s.gpr[5] = 1;
    RunIr(f, s, w.bus());
    CHECK_EQ(s.gpr[5], 31u);
    CHECK_EQ(s.gpr[6], 3u);
}

TEST(ir_builder_barrier_flushes_and_reloads) {
    Builder b(0x100);
    b.Set(GprReg(5), b.ConstI32(7));
    b.Set(GprReg(9), b.ConstI32(9));
    b.Interp(0x104, 0x12345678u);  // FakeInterp: r5 = r5*3 + (r6 ^ word), r6 += pc
    const ValueId r5 = b.Get(GprReg(5));
    b.Set(GprReg(3), b.Add(r5, b.Get(GprReg(9))));
    b.Exit(0x200);
    const Function f = b.Finish();
    REQUIRE(VerifyOk(f));
    const uint32_t barrier = IndexOfOp(f, 0, Op::Interp);
    REQUIRE(barrier != ~0u);
    // Both modified registers stored before the barrier; r5 and r9 reloaded after it (r9 is a LoadReg after the
    // barrier, so it is not stored again at the exit).
    CHECK(IndexOfOp(f, 0, Op::StoreReg, 5) < barrier);
    CHECK(IndexOfOp(f, 0, Op::StoreReg, 9) < barrier);
    CHECK_EQ(CountOp(f, 0, Op::LoadReg, 5), 1u);
    CHECK(IndexOfOp(f, 0, Op::LoadReg, 5) > barrier);
    CHECK_EQ(CountOp(f, 0, Op::StoreReg, 9), 1u);
    CHECK_EQ(CountOp(f, 0, Op::StoreReg, 3), 1u);

    TestWindow w;
    State s{};
    s.gpr[6] = 1;
    RunFake(f, s, w.bus());
    const uint32_t want5 = 7u * 3u + (1u ^ 0x12345678u);
    CHECK_EQ(s.gpr[5], want5);
    CHECK_EQ(s.gpr[3], want5 + 9u);
    CHECK_EQ(s.gpr[6], 1u + 0x104u);
}

TEST(ir_builder_barrier_in_non_entry_block_uses_entry_value) {
    // r3 is Set only after the barrier (in another block); the barrier must store r3's entry value of its block
    // (a phi) because the region may have changed it on the other path.
    Builder b(0x100);
    const BlockId t = b.NewBlock(0x110), m = b.NewBlock(0x120);
    b.Branch(b.Get(GprReg(7)), t, m);
    b.Seal(t);
    b.SetInsertBlock(t);
    b.Set(GprReg(3), b.ConstI32(55));
    b.Jump(m);
    b.Seal(m);
    b.SetInsertBlock(m);
    b.Interp(0x124, 0);
    b.Set(GprReg(4), b.Get(GprReg(5)));
    b.Exit(0x200);
    const Function f = b.Finish();
    REQUIRE(VerifyOk(f));
    CHECK(IndexOfOp(f, m, Op::StoreReg, 3) < IndexOfOp(f, m, Op::Interp));
    TestWindow w;
    for (uint32_t c = 0; c < 2; ++c) {
        State s{};
        s.gpr[3] = 1;
        s.gpr[7] = c;
        RunFake(f, s, w.bus());
        CHECK_EQ(s.gpr[3], c ? 55u : 1u);
        CHECK_EQ(s.gpr[4], s.gpr[5]);
    }
}

TEST(ir_builder_call_continuation_reloads) {
    Builder b(0x80000100u);  // a fetchable pc: the Return below must reach its target (guest_map.h IsFetchable)
    b.Set(GprReg(3), b.ConstI32(5));
    b.Set(Reg::Lr, b.ConstI32(0x80000108u));
    const BlockId cont = b.Call(0x80006000u, 0x80000108u);
    CHECK(b.function().blocks[cont].barrierEntry);
    CHECK(b.IsSealed(cont));
    b.SetInsertBlock(cont);
    b.Set(GprReg(4), b.Add(b.Get(GprReg(3)), b.ConstI32(1)));
    b.Return(b.Get(Reg::Lr));
    const Function f = b.Finish();
    REQUIRE(VerifyOk(f));
    CHECK_EQ(CountOp(f, 0, Op::StoreReg, 3), 1u);
    CHECK_EQ(CountOp(f, 0, Op::StoreReg, static_cast<int64_t>(Reg::Lr)), 1u);
    CHECK_EQ(CountOp(f, cont, Op::LoadReg, 3), 1u);
    // r3 and lr reloaded in the continuation: equal to State, so not stored again before the Return.
    CHECK_EQ(CountOp(f, cont, Op::StoreReg, 3), 0u);
    CHECK_EQ(CountOp(f, cont, Op::StoreReg, 4), 1u);

    TestWindow w;
    State s{};
    const IrResult r = RunFake(f, s, w.bus());
    CHECK(r.kind == IrExitKind::Return);
    CHECK_EQ(s.gpr[3], 5u * 7u + 0x80006000u);  // FakeCallee
    CHECK_EQ(s.gpr[4], s.gpr[3] + 1u);
    CHECK_EQ(s.pc, 0x80000108u);
}

TEST(ir_builder_branch_same_target_is_jump) {
    Builder b(0x100);
    const BlockId t = b.NewBlock(0x110);
    b.Branch(b.Get(GprReg(3)), t, t);
    b.Seal(t);
    b.SetInsertBlock(t);
    b.Exit(0x200);
    const Function f = b.Finish();
    REQUIRE(VerifyOk(f));
    CHECK_EQ(f.insts[f.blocks[0].insts.back()].op, Op::Jump);
    CHECK_EQ(f.blocks[t].preds.size(), 1u);
}

TEST(ir_builder_code_ranges_coalesce) {
    Builder b(0x100);
    for (uint32_t pc : {0x100u, 0x104u, 0x108u, 0x200u, 0x10Cu, 0x204u, 0x104u}) b.NoteCode(pc);
    b.Exit(0x300);
    const Function f = b.Finish();
    REQUIRE(f.code.size() == 2u);
    CHECK_EQ(f.code[0].start, 0x100u);
    CHECK_EQ(f.code[0].end, 0x110u);
    CHECK_EQ(f.code[1].start, 0x200u);
    CHECK_EQ(f.code[1].end, 0x208u);
}

TEST(ir_builder_byte_registers_and_fprs) {
    Builder b(0x100);
    b.Set(Reg::XerCa, b.CarryAdd(b.Get(GprReg(3)), b.Get(GprReg(4))));
    b.Set(FprReg(2), b.MakePair(b.Ps1(b.Get(FprReg(1))), b.Ps0(b.Get(FprReg(1)))));
    b.Exit(0x200);
    const Function f = b.Finish();
    REQUIRE(VerifyOk(f));
    TestWindow w;
    State s{};
    s.gpr[3] = 0xFFFFFFFFu;
    s.gpr[4] = 1;
    s.xerSoOv = 3;
    s.fpr[1] = {0x1111, 0x2222};
    RunIr(f, s, w.bus());
    CHECK_EQ(s.xerCa, 1u);
    CHECK_EQ(s.xerSoOv, 3u);  // the neighbour byte is untouched
    CHECK_EQ(s.fpr[2].ps0, 0x2222u);
    CHECK_EQ(s.fpr[2].ps1, 0x1111u);
}

TEST(ir_builder_random_functions_verify) {
    Rng rng(poyo_test::Seed());
    for (int i = 0; i < 300; ++i) {
        const Function f = RandomFunction(rng);
        std::string err;
        const bool ok = Verify(f, &err);
        CHECK_MSG(ok, "function %d: %s", i, err.c_str());
        if (!ok) {
            std::fprintf(stderr, "%s", Print(f).c_str());
            break;
        }
    }
}

TEST(ir_builder_unreachable_single_pred_cycle) {
    // block1 <-> block2, each the other's only predecessor, unreachable from the entry; block3 exits from the
    // cycle. Finish reads r3 for block3's exit through the cycle: must terminate.
    Builder b(0x100);
    b.Set(GprReg(3), b.ConstI32(1));
    b.Exit(0x104);
    const BlockId c1 = b.NewBlock(0x200), c2 = b.NewBlock(0x210), x = b.NewBlock(0x220);
    b.SetInsertBlock(c1);
    b.Jump(c2);
    b.SetInsertBlock(c2);
    b.Branch(b.ConstI32(0), c1, x);
    b.Seal(c1);
    b.Seal(c2);
    b.Seal(x);
    b.SetInsertBlock(x);
    b.Exit(0x300);
    const Function f = b.Finish();
    std::string err;
    CHECK_MSG(Verify(f, &err), "%s", err.c_str());
}
