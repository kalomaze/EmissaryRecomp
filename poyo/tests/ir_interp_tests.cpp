// IR interpreter: integer / CR / memory / control semantics on hand-built functions, exits, Interp, calls through
// the reference interpreter, and a cross-check of the integer ops against interp::Execute on real instruction words.
#include "harness.h"
#include "ir_test_support.h"

#include "interp/interp.h"
#include "ir/builder.h"
#include "ir/ir_interp.h"
#include "ir/print.h"
#include "ir/verify.h"
#include "isa/cr.h"
#include "isa/fpenv.h"

#include <functional>
#include <string>

using namespace poyo;
using namespace poyo::ir;
using namespace poyo_test_ir;

namespace {

// r3 = op(r4, r5) as a one-block function.
Function Binary(Op op) {
    Builder b(0x100);
    b.Set(GprReg(3), b.Emit(op, Type::I32, b.Get(GprReg(4)), b.Get(GprReg(5))));
    b.Exit(0x104);
    return b.Finish();
}

uint32_t RunBinary(Op op, uint32_t x, uint32_t y) {
    static TestWindow* w = new TestWindow();
    const Function f = Binary(op);
    State s{};
    s.gpr[4] = x;
    s.gpr[5] = y;
    RunIr(f, s, w->bus());
    return s.gpr[3];
}

}  // namespace

TEST(ir_interp_divide_edge_cases) {
    CHECK_EQ(RunBinary(Op::DivS, 7, 0), 0u);
    CHECK_EQ(RunBinary(Op::DivS, 0xFFFFFFF9u, 0), 0xFFFFFFFFu);
    CHECK_EQ(RunBinary(Op::DivS, 0x80000000u, 0xFFFFFFFFu), 0xFFFFFFFFu);
    CHECK_EQ(RunBinary(Op::DivS, 0xFFFFFFF9u, 2), 0xFFFFFFFDu);  // truncates toward zero
    CHECK_EQ(RunBinary(Op::DivU, 7, 0), 0u);
    CHECK_EQ(RunBinary(Op::DivU, 0xFFFFFFFFu, 2), 0x7FFFFFFFu);
    CHECK_EQ(RunBinary(Op::OvDivS, 0x80000000u, 0xFFFFFFFFu), 1u);
    CHECK_EQ(RunBinary(Op::OvDivS, 5, 0), 1u);
    CHECK_EQ(RunBinary(Op::OvDivS, 5, 1), 0u);
    CHECK_EQ(RunBinary(Op::OvDivU, 5, 0), 1u);
}

TEST(ir_interp_shifts_and_carries) {
    CHECK_EQ(RunBinary(Op::Shl, 1, 31), 0x80000000u);
    CHECK_EQ(RunBinary(Op::Shl, 1, 32), 0u);
    CHECK_EQ(RunBinary(Op::Shl, 1, 63), 0u);
    CHECK_EQ(RunBinary(Op::Shl, 1, 64), 1u);  // only the low 6 bits count
    CHECK_EQ(RunBinary(Op::Shr, 0x80000000u, 32), 0u);
    CHECK_EQ(RunBinary(Op::Sar, 0x80000000u, 40), 0xFFFFFFFFu);
    CHECK_EQ(RunBinary(Op::Sar, 0x40000000u, 40), 0u);
    CHECK_EQ(RunBinary(Op::CarrySar, 0xFFFFFFFFu, 1), 1u);
    CHECK_EQ(RunBinary(Op::CarrySar, 0xFFFFFFFEu, 1), 0u);
    CHECK_EQ(RunBinary(Op::CarrySar, 0x80000000u, 32), 1u);
    CHECK_EQ(RunBinary(Op::CarrySar, 0x7FFFFFFFu, 32), 0u);
    CHECK_EQ(RunBinary(Op::CarrySar, 0xFFFFFFFFu, 0), 0u);
    CHECK_EQ(RunBinary(Op::Rotl, 0x80000001u, 33), 0x00000003u);
    CHECK_EQ(RunBinary(Op::CarryAdd, 0xFFFFFFFFu, 1), 1u);
    CHECK_EQ(RunBinary(Op::OvAdd, 0x7FFFFFFFu, 1), 1u);
    CHECK_EQ(RunBinary(Op::OvSub, 0x80000000u, 1), 1u);
    CHECK_EQ(RunBinary(Op::OvMul, 0x10000u, 0x10000u), 1u);
    CHECK_EQ(RunBinary(Op::MulHS, 0xFFFFFFFFu, 0xFFFFFFFFu), 0u);
    CHECK_EQ(RunBinary(Op::MulHU, 0xFFFFFFFFu, 0xFFFFFFFFu), 0xFFFFFFFEu);
}

TEST(ir_interp_cr_ops) {
    TestWindow w;
    Builder b(0x100);
    const ValueId c = b.CmpS(b.Get(GprReg(4)), b.Get(GprReg(5)));
    b.Set(CrReg(0), c);
    b.Set(CrReg(1), b.CmpU(b.Get(GprReg(4)), b.Get(GprReg(5))));
    b.Set(CrReg(2), b.CrWithSo(c, b.Get(GprReg(6))));
    b.Set(GprReg(7), b.CrNibble(b.Get(CrReg(2))));
    b.Set(CrReg(3), b.CrSetBit(c, 2, b.ConstI32(1)));
    b.Set(CrReg(4), b.CrFromNibble(b.ConstI32(0xB)));
    b.Set(GprReg(8), b.CrBit(c, 0));
    b.Exit(0x104);
    const Function f = b.Finish();
    REQUIRE(Verify(f));
    State s{};
    s.gpr[4] = 0xFFFFFFFFu;  // -1 signed, max unsigned
    s.gpr[5] = 1;
    s.gpr[6] = 1;
    RunIr(f, s, w.bus());
    CHECK_EQ(isa::CrvNibble(s.cr[0]), isa::kCrLt | isa::kCrSo);  // Dolphin's encoding: negative reads SO too
    CHECK_EQ(isa::CrvNibble(s.cr[1]), isa::kCrGt);
    CHECK_EQ(s.gpr[7], isa::kCrLt | isa::kCrSo);
    CHECK_EQ(isa::CrvNibble(s.cr[3]), isa::kCrLt | isa::kCrEq | isa::kCrSo);
    CHECK_EQ(isa::CrvNibble(s.cr[4]), 0xBu);
    CHECK_EQ(s.gpr[8], 1u);
}

TEST(ir_interp_memory) {
    TestWindow w;
    Builder b(0x100);
    const ValueId base = b.Get(GprReg(4));
    b.Store32(base, b.ConstI32(0x11223344u));
    b.Set(GprReg(5), b.Load16(b.Add(base, b.ConstI32(2))));
    b.Set(GprReg(6), b.LoadRev32(base));
    b.Store16(b.Add(base, b.ConstI32(4)), b.ConstI32(0xFF80u));
    b.Set(GprReg(7), b.Load16S(b.Add(base, b.ConstI32(4))));
    b.StoreRev16(b.Add(base, b.ConstI32(6)), b.ConstI32(0xAABBu));
    b.Store64(b.Add(base, b.ConstI32(8)), b.ConstI64(0x0102030405060708ull));
    b.Set(GprReg(8), b.Trunc(b.Load64(b.Add(base, b.ConstI32(8)))));
    b.Dcbz(b.Add(base, b.ConstI32(0x45)));  // zeroes [base + 0x40, base + 0x60)
    b.Exit(0x104);
    const Function f = b.Finish();
    REQUIRE(Verify(f));
    for (uint32_t off = 0; off < 0x80; off += 4) w.Poke32(kMemBase + off, 0xFFFFFFFFu);
    State s{};
    s.gpr[4] = kMemBase;
    RunIr(f, s, w.bus());
    CHECK_EQ(s.gpr[5], 0x3344u);
    CHECK_EQ(s.gpr[6], 0x44332211u);
    CHECK_EQ(s.gpr[7], 0xFFFFFF80u);
    CHECK_EQ(BusRead16(w.bus(), kMemBase + 6), 0xBBAAu);
    CHECK_EQ(s.gpr[8], 0x05060708u);
    CHECK_EQ(BusRead32(w.bus(), kMemBase + 0x3C), 0xFFFFFFFFu);
    for (uint32_t off = 0x40; off < 0x60; off += 4) CHECK_EQ(BusRead32(w.bus(), kMemBase + off), 0u);
    CHECK_EQ(BusRead32(w.bus(), kMemBase + 0x60), 0xFFFFFFFFu);
    CHECK_EQ(w.bus().Dirty()[(kMemBase & 0x3FFFFFFFu) >> 6], 1u);
}

namespace {
uint32_t g_invalidated = 0;
void CountInvalidate(void*, uint32_t address, uint32_t size) noexcept {
    g_invalidated = address | (size == 32 ? 1u : 0u);
}
}  // namespace

TEST(ir_interp_icbi_invalidates_line) {
    TestWindow w;
    w.bus().invalidate = &CountInvalidate;
    Builder b(0x100);
    b.Icbi(b.Get(GprReg(4)));
    b.Exit(0x104);
    const Function f = b.Finish();
    State s{};
    s.gpr[4] = 0x8000123Fu;
    RunIr(f, s, w.bus());
    CHECK_EQ(g_invalidated, 0x80001220u | 1u);
}

TEST(ir_interp_exits_set_pc) {
    TestWindow w;
    {
        Builder b(0x100);
        b.Return(b.Get(Reg::Lr));
        const Function f = b.Finish();
        State s{};
        s.lr = 0x80004444u;
        const IrResult r = RunIr(f, s, w.bus());
        CHECK(r.kind == IrExitKind::Return);
        CHECK_EQ(r.target, 0x80004444u);
        CHECK_EQ(s.pc, 0x80004444u);
    }
    {
        Builder b(0x100);
        b.HostExit(ExitReason::Trap, 0x100);
        const Function f = b.Finish();
        State s{};
        const IrResult r = RunIr(f, s, w.bus());
        CHECK(r.kind == IrExitKind::HostExit);
        CHECK(r.reason == ExitReason::Trap);
        CHECK_EQ(s.pc, 0x100u);
    }
    {
        Builder b(0x100);
        b.ExitIndirect(b.Get(Reg::Ctr));
        const Function f = b.Finish();
        State s{};
        s.ctr = 0x80008888u;
        const IrResult r = RunIr(f, s, w.bus());
        CHECK(r.kind == IrExitKind::ExitIndirect);
        CHECK_EQ(s.pc, 0x80008888u);
    }
}

TEST(ir_interp_loop_and_step_limit) {
    TestWindow w;
    Builder b(0x100);
    const BlockId h = b.NewBlock(0x104);
    b.Jump(h);
    b.SetInsertBlock(h);
    b.Set(GprReg(3), b.Add(b.Get(GprReg(3)), b.ConstI32(1)));
    b.Jump(h);  // infinite
    b.Seal(h);
    const Function f = b.Finish();
    REQUIRE(Verify(f));
    State s{};
    IrInterpOptions opt;
    opt.maxSteps = 100;
    const IrResult r = RunIr(f, s, w.bus(), 0, opt);
    CHECK(r.kind == IrExitKind::StepLimit);
}

TEST(ir_interp_helpers) {
    TestWindow w;
    w.bus().timebase = [](void*) noexcept -> uint64_t { return 0x1122334455667788ull; };
    Builder b(0x100);
    b.Set(GprReg(3), b.CallHelper(HelperId::MfTbl));
    b.Set(GprReg(4), b.CallHelper(HelperId::MfTbu));
    b.CallHelper(HelperId::MtSpr, 272, b.Get(GprReg(5)));
    b.Set(GprReg(6), b.CallHelper(HelperId::MfSpr, 272));
    b.Exit(0x104);
    const Function f = b.Finish();
    REQUIRE(Verify(f));
    State s{};
    s.gpr[5] = 0xABCD;
    RunIr(f, s, w.bus());
    CHECK_EQ(s.gpr[3], 0x55667788u);
    CHECK_EQ(s.gpr[4], 0x11223344u);
    CHECK_EQ(s.spr[272], 0xABCDu);
    CHECK_EQ(s.gpr[6], 0xABCDu);
}

namespace {

uint32_t XForm(uint32_t xo, uint32_t d, uint32_t a, uint32_t b, bool oe = false) {
    return (31u << 26) | (d << 21) | (a << 16) | (b << 11) | (oe ? (1u << 10) : 0u) | (xo << 1);
}

// Runs `word` in the reference interpreter and `ir` in the IR interpreter from the same random states and memory;
// compares the states and the memory.
void CrossCheck(const char* name, uint32_t word, const std::function<void(Builder&)>& ir,
                const std::function<void(State&, Rng&)>& prepare = nullptr) {
    Builder b(0x80001000u);
    ir(b);
    b.Exit(0x80001004u);
    const Function f = b.Finish();
    std::string err;
    if (!Verify(f, &err)) {
        CHECK_MSG(false, "%s: %s", name, err.c_str());
        return;
    }
    static TestWindow* wa = new TestWindow();
    static TestWindow* wb = new TestWindow();
    Rng rng(poyo_test::Seed() ^ word);
    for (int i = 0; i < 400; ++i) {
        State s0;
        RandomState(s0, rng);
        s0.pc = 0x80001000u;
        if (prepare) prepare(s0, rng);
        Rng m1 = rng, m2 = rng;
        RandomMemory(*wa, m1);
        RandomMemory(*wb, m2);
        rng = m1;
        State a = s0, c = s0;
        {
            isa::FpEnvScope env(s0.fpscr);
            interp::Execute(a, wa->bus(), 0x80001000u, word);
        }
        {
            isa::FpEnvScope env(s0.fpscr);
            RunIr(f, c, wb->bus());
        }
        std::string d;
        if (!SameState(a, c, &d) || !SameMemory(*wa, *wb, &d)) {
            CHECK_MSG(false, "%s (r4=0x%08x r5=0x%08x ca=%u): %s", name, s0.gpr[4], s0.gpr[5], s0.xerCa, d.c_str());
            return;
        }
    }
}

ValueId R(Builder& b, uint32_t n) { return b.Get(GprReg(n)); }

// OE forms: OV = ov, SO |= ov.
void SetOv(Builder& b, ValueId ov) {
    const ValueId keepSo = b.And(b.Get(Reg::XerSoOv), b.ConstI32(kXerSo));
    b.Set(Reg::XerSoOv, b.Or(keepSo, b.Select(ov, b.ConstI32(kXerSo | kXerOv), b.ConstI32(0))));
}

}  // namespace

TEST(ir_interp_matches_reference_interpreter) {
    // D=3, A=4, B=5 for arithmetic; S=4, A=3, B=5 for logical / shift forms.
    struct Bin { const char* name; uint32_t word; Op op; bool swap = false; };
    const Bin kBins[] = {
        {"add", XForm(266, 3, 4, 5), Op::Add},       {"subf", XForm(40, 3, 4, 5), Op::Sub, true},
        {"mullw", XForm(235, 3, 4, 5), Op::Mul},     {"mulhw", XForm(75, 3, 4, 5), Op::MulHS},
        {"mulhwu", XForm(11, 3, 4, 5), Op::MulHU},   {"divw", XForm(491, 3, 4, 5), Op::DivS},
        {"divwu", XForm(459, 3, 4, 5), Op::DivU},    {"and", XForm(28, 4, 3, 5), Op::And},
        {"andc", XForm(60, 4, 3, 5), Op::AndC},      {"or", XForm(444, 4, 3, 5), Op::Or},
        {"orc", XForm(412, 4, 3, 5), Op::OrC},       {"xor", XForm(316, 4, 3, 5), Op::Xor},
        {"nand", XForm(476, 4, 3, 5), Op::Nand},     {"nor", XForm(124, 4, 3, 5), Op::Nor},
        {"eqv", XForm(284, 4, 3, 5), Op::Eqv},       {"slw", XForm(24, 4, 3, 5), Op::Shl},
        {"srw", XForm(536, 4, 3, 5), Op::Shr},
        // rlwnm rA, rS, rB, 0, 31 (rotate by register, full mask)
        {"rlwnm", (23u << 26) | (4u << 21) | (3u << 16) | (5u << 11) | (31u << 1), Op::Rotl},
    };
    for (const Bin& c : kBins)
        CrossCheck(c.name, c.word, [c](Builder& b) {
            b.Set(GprReg(3), b.Emit(c.op, Type::I32, R(b, c.swap ? 5 : 4), R(b, c.swap ? 4 : 5)));
        });
    struct BinOe { const char* name; uint32_t xo; Op op, ov; bool swap = false; };
    const BinOe kOe[] = {
        {"divwo", 491, Op::DivS, Op::OvDivS},  {"divwuo", 459, Op::DivU, Op::OvDivU},
        {"mullwo", 235, Op::Mul, Op::OvMul},   {"addo", 266, Op::Add, Op::OvAdd},
        {"subfo", 40, Op::Sub, Op::OvSub, true},
    };
    for (const BinOe& c : kOe)
        CrossCheck(c.name, XForm(c.xo, 3, 4, 5, true), [c](Builder& b) {
            const ValueId x = R(b, c.swap ? 5 : 4), y = R(b, c.swap ? 4 : 5);
            b.Set(GprReg(3), b.Emit(c.op, Type::I32, x, y));
            SetOv(b, b.Emit(c.ov, Type::I32, x, y));
        });
    struct Un { const char* name; uint32_t word; Op op; };
    for (const Un& c : {Un{"neg", XForm(104, 3, 4, 0), Op::Neg}, Un{"cntlzw", XForm(26, 4, 3, 0), Op::Cntlz},
                        Un{"extsb", XForm(954, 4, 3, 0), Op::Extsb}, Un{"extsh", XForm(922, 4, 3, 0), Op::Extsh}})
        CrossCheck(c.name, c.word, [c](Builder& b) { b.Set(GprReg(3), b.Emit(c.op, Type::I32, R(b, 4))); });

    CrossCheck("addc", XForm(10, 3, 4, 5), [](Builder& b) {
        b.Set(GprReg(3), b.Add(R(b, 4), R(b, 5)));
        b.Set(Reg::XerCa, b.CarryAdd(R(b, 4), R(b, 5)));
    });
    CrossCheck("adde", XForm(138, 3, 4, 5), [](Builder& b) {
        const ValueId ca = b.Get(Reg::XerCa);
        b.Set(GprReg(3), b.Adde(R(b, 4), R(b, 5), ca));
        b.Set(Reg::XerCa, b.CarryAdde(R(b, 4), R(b, 5), ca));
    });
    CrossCheck("addeo", XForm(138, 3, 4, 5, true), [](Builder& b) {
        const ValueId ca = b.Get(Reg::XerCa);
        b.Set(GprReg(3), b.Adde(R(b, 4), R(b, 5), ca));
        SetOv(b, b.OvAdde(R(b, 4), R(b, 5), ca));
        b.Set(Reg::XerCa, b.CarryAdde(R(b, 4), R(b, 5), ca));
    });
    CrossCheck("subfe", XForm(136, 3, 4, 5), [](Builder& b) {
        const ValueId ca = b.Get(Reg::XerCa);
        const ValueId na = b.Not(R(b, 4));
        b.Set(GprReg(3), b.Adde(na, R(b, 5), ca));
        b.Set(Reg::XerCa, b.CarryAdde(na, R(b, 5), ca));
    });
    CrossCheck("sraw", XForm(792, 4, 3, 5), [](Builder& b) {
        b.Set(GprReg(3), b.Sar(R(b, 4), R(b, 5)));
        b.Set(Reg::XerCa, b.CarrySar(R(b, 4), R(b, 5)));
    });
    for (uint32_t sh : {0u, 1u, 7u, 31u}) {
        CrossCheck("srawi", XForm(824, 4, 3, sh), [sh](Builder& b) {
            b.Set(GprReg(3), b.SarI(R(b, 4), sh));
            b.Set(Reg::XerCa, b.CarrySarI(R(b, 4), sh));
        });
    }
    // cmpw cr2, r4, r5 / cmplw cr3, r4, r5: the 64-bit difference, XER[SO] not copied (Jit64, isa/cr.h).
    CrossCheck("cmpw", (31u << 26) | (2u << 23) | (4u << 16) | (5u << 11), [](Builder& b) {
        b.Set(CrReg(2), b.CmpS(R(b, 4), R(b, 5)));
    });
    CrossCheck("cmplw", (31u << 26) | (3u << 23) | (4u << 16) | (5u << 11) | (32u << 1), [](Builder& b) {
        b.Set(CrReg(3), b.CmpU(R(b, 4), R(b, 5)));
    });
}

TEST(ir_interp_interp_op_runs_reference_interpreter) {
    TestWindow w;
    Builder b(0x80001000u);
    b.Set(GprReg(3), b.Add(b.Get(GprReg(3)), b.ConstI32(1)));
    b.Interp(0x80001004u, 0x38630005u);  // addi r3, r3, 5
    b.Set(GprReg(4), b.Get(GprReg(3)));
    b.Exit(0x80001008u);
    const Function f = b.Finish();
    REQUIRE(Verify(f));
    State s{};
    s.gpr[3] = 10;
    const IrResult r = RunIr(f, s, w.bus());
    CHECK(r.kind == IrExitKind::Exit);
    CHECK_EQ(s.gpr[3], 16u);
    CHECK_EQ(s.gpr[4], 16u);
    CHECK_EQ(s.pc, 0x80001008u);
}

TEST(ir_interp_interp_exit_reason_leaves) {
    TestWindow w;
    Builder b(0x80001000u);
    b.Set(GprReg(3), b.ConstI32(9));
    b.Interp(0x80001004u, 0x44000002u);  // sc
    b.Set(GprReg(3), b.ConstI32(10));
    b.Exit(0x80001008u);
    const Function f = b.Finish();
    State s{};
    const IrResult r = RunIr(f, s, w.bus());
    CHECK(r.kind == IrExitKind::HostExit);
    CHECK(r.reason == ExitReason::Syscall);
    CHECK_EQ(s.gpr[3], 9u);  // stored before the barrier; the code after it did not run
    CHECK_EQ(s.pc, 0x80001008u);  // sc: the instruction after it
}

TEST(ir_interp_calls_through_reference_interpreter) {
    TestWindow w;
    // Callee at 0x80006000: li r3, 42; blr
    w.Poke32(0x80006000u, 0x3860002Au);
    w.Poke32(0x80006004u, 0x4E800020u);
    Builder b(0x80001000u);
    b.Set(GprReg(5), b.ConstI32(1));
    b.Set(Reg::Lr, b.ConstI32(0x80001008u));
    const BlockId cont = b.Call(0x80006000u, 0x80001008u);
    b.SetInsertBlock(cont);
    b.Set(GprReg(4), b.Add(b.Get(GprReg(3)), b.Get(GprReg(5))));
    b.Exit(0x80001010u);
    const Function f = b.Finish();
    REQUIRE(Verify(f));
    State s{};
    const IrResult r = RunIrWithCalls(f, s, w.bus());
    CHECK(r.kind == IrExitKind::Exit);
    CHECK_EQ(s.gpr[3], 42u);
    CHECK_EQ(s.gpr[4], 43u);
    CHECK_EQ(s.pc, 0x80001010u);
}

TEST(ir_interp_fp_moves) {
    TestWindow w;
    Builder b(0x100);
    const ValueId f1 = b.Get(FprReg(1));
    b.Set(FprReg(2), b.InsertPs0(b.Get(FprReg(2)), b.Ps1(f1)));
    b.Set(FprReg(3), b.Dup(b.Ps0(f1)));
    b.Set(FprReg(4), b.Select(b.Get(GprReg(3)), f1, b.Get(FprReg(5))));
    b.Set(GprReg(4), b.Trunc(b.F64ToBits(b.Ps1(f1))));
    b.Exit(0x104);
    const Function f = b.Finish();
    REQUIRE(Verify(f));
    State s{};
    s.fpr[1] = {0xAAAA, 0xBBBB};
    s.fpr[2] = {0x1, 0x2};
    s.fpr[5] = {0x5, 0x6};
    s.gpr[3] = 1;
    RunIr(f, s, w.bus());
    CHECK_EQ(s.fpr[2].ps0, 0xBBBBu);
    CHECK_EQ(s.fpr[2].ps1, 0x2u);
    CHECK_EQ(s.fpr[3].ps0, 0xAAAAu);
    CHECK_EQ(s.fpr[3].ps1, 0xAAAAu);
    CHECK_EQ(s.fpr[4].ps1, 0xBBBBu);
    CHECK_EQ(s.gpr[4], 0xBBBBu);
}

namespace {

uint32_t AForm(uint32_t opcd, uint32_t xo, uint32_t d, uint32_t a, uint32_t b, uint32_t c) {
    return (opcd << 26) | (d << 21) | (a << 16) | (b << 11) | (c << 6) | (xo << 1);
}
uint32_t XForm4(uint32_t opcd, uint32_t xo, uint32_t d, uint32_t a, uint32_t b) {
    return (opcd << 26) | (d << 21) | (a << 16) | (b << 11) | (xo << 1);
}
ValueId F(Builder& b, uint32_t n) { return b.Get(FprReg(n)); }
ValueId P0(Builder& b, uint32_t n) { return b.Ps0(b.Get(FprReg(n))); }
// Scalar double result: ps0 only (ps1 kept).
void SetPs0(Builder& b, uint32_t d, ValueId v) { b.Set(FprReg(d), b.InsertPs0(b.Get(FprReg(d)), v)); }
// Scalar single result: both lanes.
void SetBoth(Builder& b, uint32_t d, ValueId v) { b.Set(FprReg(d), b.Dup(v)); }
// EA = r4 + 0x10 inside the test memory.
void MemBase(State& s, Rng& rng) { s.gpr[4] = kMemBase + (rng.Below(kMemSize - 0x40) & ~7u); }
ValueId Ea(Builder& b) { return b.Add(b.Get(GprReg(4)), b.ConstI32(0x10)); }

}  // namespace

// The FP ops through the isa functions, against the interpreter: operand order (a, c, b), which lanes are written,
// conversions on loads and stores, quantized loads and stores with the GQR fields.
TEST(ir_interp_fp_matches_reference_interpreter) {
    struct ScalarFp { const char* name; uint32_t word; Op op; bool single; uint32_t a, b, c; };
    const ScalarFp kScalar[] = {
        {"fadd", AForm(63, 21, 3, 4, 5, 0), Op::FAdd, false, 4, 5, 0},
        {"fsub", AForm(63, 20, 3, 4, 5, 0), Op::FSub, false, 4, 5, 0},
        {"fmul", AForm(63, 25, 3, 4, 0, 6), Op::FMul, false, 4, 6, 0},
        {"fdiv", AForm(63, 18, 3, 4, 5, 0), Op::FDiv, false, 4, 5, 0},
        {"fmadd", AForm(63, 29, 3, 4, 5, 6), Op::FMadd, false, 4, 6, 5},
        {"fnmsub", AForm(63, 30, 3, 4, 5, 6), Op::FNmsub, false, 4, 6, 5},
        {"fsel", AForm(63, 23, 3, 4, 5, 6), Op::FSel, false, 4, 6, 5},
        {"fadds", AForm(59, 21, 3, 4, 5, 0), Op::FAddS, true, 4, 5, 0},
        {"fmuls", AForm(59, 25, 3, 4, 0, 6), Op::FMulS, true, 4, 6, 0},
        {"fmadds", AForm(59, 29, 3, 4, 5, 6), Op::FMaddS, true, 4, 6, 5},
        {"fneg", XForm4(63, 40, 3, 0, 5), Op::FNeg, false, 5, 0, 0},
        {"fabs", XForm4(63, 264, 3, 0, 5), Op::FAbs, false, 5, 0, 0},
        {"fctiwz", XForm4(63, 15, 3, 0, 5), Op::FCtiwz, false, 5, 0, 0},
        {"frsp", XForm4(63, 12, 3, 0, 5), Op::FRsp, true, 5, 0, 0},
    };
    for (const ScalarFp& s : kScalar)
        CrossCheck(s.name, s.word, [s](Builder& b) {
            const ValueId r = b.Emit(s.op, Type::F64, P0(b, s.a), s.b ? P0(b, s.b) : kNoValue,
                                     s.c ? P0(b, s.c) : kNoValue);
            (s.single ? SetBoth : SetPs0)(b, 3, r);
        });
    struct PairFp { const char* name; uint32_t word; Op op; uint32_t b, c; };
    for (const PairFp& p : {
             PairFp{"ps_add", AForm(4, 21, 3, 4, 5, 0), Op::PsAdd, 5, 0},
             PairFp{"ps_madd", AForm(4, 29, 3, 4, 5, 6), Op::PsMadd, 6, 5},
             PairFp{"ps_sum0", AForm(4, 10, 3, 4, 5, 6), Op::PsSum0, 6, 5},
             PairFp{"ps_muls1", AForm(4, 13, 3, 4, 0, 6), Op::PsMuls1, 6, 0},
             PairFp{"ps_merge01", XForm4(4, 560, 3, 4, 5), Op::PsMerge01, 5, 0},
         })
        CrossCheck(p.name, p.word, [p](Builder& b) {
            b.Set(FprReg(3), b.Ps(p.op, F(b, 4), F(b, p.b), p.c ? F(b, p.c) : kNoValue));
        });
    CrossCheck("fcmpu", XForm4(63, 0, 2u << 2, 4, 5), [](Builder& b) { b.Set(CrReg(2), b.CmpF(P0(b, 4), P0(b, 5))); });
    CrossCheck("ps_cmpu1", XForm4(4, 64, 3u << 2, 4, 5), [](Builder& b) { b.Set(CrReg(3), b.Ps(Op::PsCmp1, F(b, 4), F(b, 5))); });
    // lfs f3, 0x10(r4) / lfd / stfs / stfd
    CrossCheck("lfs", (48u << 26) | (3u << 21) | (4u << 16) | 0x10u,
               [](Builder& b) { SetBoth(b, 3, b.SingleToDouble(b.Load32(Ea(b)))); }, &MemBase);
    CrossCheck("lfd", (50u << 26) | (3u << 21) | (4u << 16) | 0x10u,
               [](Builder& b) { SetPs0(b, 3, b.BitsToF64(b.Load64(Ea(b)))); }, &MemBase);
    CrossCheck("stfs", (52u << 26) | (3u << 21) | (4u << 16) | 0x10u,
               [](Builder& b) { b.Store32(Ea(b), b.DoubleToSingle(P0(b, 3))); }, &MemBase);
    CrossCheck("stfd", (54u << 26) | (3u << 21) | (4u << 16) | 0x10u,
               [](Builder& b) { b.Store64(Ea(b), b.F64ToBits(P0(b, 3))); }, &MemBase);
    // psq_l / psq_st f3, 0x10(r4), W, I=2 (GQR2), and the known-GQR forms.
    for (uint32_t w = 0; w < 2; ++w) {
        auto gqr = [](State& s, Rng& rng) {
            MemBase(s, rng);
            static const uint32_t kTypes[] = {0, 4, 5, 6, 7};
            const uint32_t lt = kTypes[rng.Below(5)], st = kTypes[rng.Below(5)];
            s.gqr[2] = (rng.Below(64) << 24) | (lt << 16) | (rng.Below(64) << 8) | st;
        };
        CrossCheck(w ? "psq_l w" : "psq_l", (56u << 26) | (3u << 21) | (4u << 16) | (w << 15) | (2u << 12) | 0x10u,
                   [w](Builder& b) { b.Set(FprReg(3), b.PsqLoad(Ea(b), b.Get(GqrReg(2)), w != 0)); }, gqr);
        CrossCheck(w ? "psq_st w" : "psq_st", (60u << 26) | (3u << 21) | (4u << 16) | (w << 15) | (2u << 12) | 0x10u,
                   [w](Builder& b) { b.PsqStore(Ea(b), F(b, 3), b.Get(GqrReg(2)), w != 0); }, gqr);
        auto fixed = [](State& s, Rng& rng) {
            MemBase(s, rng);
            s.gqr[2] = (5u << 24) | (6u << 16) | (3u << 8) | 7u;  // load s8 scale 5, store s16 scale 3
        };
        CrossCheck("psq_l known", (56u << 26) | (3u << 21) | (4u << 16) | (w << 15) | (2u << 12) | 0x10u,
                   [w](Builder& b) { b.Set(FprReg(3), b.PsqLoadK(Ea(b), w != 0, 6, 5)); }, fixed);
        CrossCheck("psq_st known", (60u << 26) | (3u << 21) | (4u << 16) | (w << 15) | (2u << 12) | 0x10u,
                   [w](Builder& b) { b.PsqStoreK(Ea(b), F(b, 3), w != 0, 7, 3); }, fixed);
    }
}
