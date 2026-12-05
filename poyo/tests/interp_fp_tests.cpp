// Reference interpreter: floating-point plumbing (which operands go to which isa/fp.h function, which lanes the result
// lands in, CR1 / CR fields) and the FPSCR instructions. FP arithmetic itself is tested with isa/fp.h.
#include "interp_test_util.h"

#include "isa/fp.h"
#include "isa/fpenv.h"

using namespace interp_test;
namespace isa = poyo::isa;
using isa::Pair;

namespace {

uint64_t U(double d) { return poyo::BitCast<uint64_t>(d); }
double Dv(uint64_t u) { return poyo::BitCast<double>(u); }

constexpr uint64_t kSentinel = 0x5A5A5A5A5A5A5A5Aull;
constexpr double kA0 = 1.25, kA1 = -3.5, kB0 = 0.75, kB1 = 6.0, kC0 = -2.0, kC1 = 0.5;

// A CPU with frA = f1, frB = f2, frC = f3 and frD = f4 holding a sentinel.
struct FpCpu : Cpu {
    isa::FpEnvScope env{0};  // the host environment is restored after each test
    FpCpu() {
        s.fpr[1] = {U(kA0), U(kA1)};
        s.fpr[2] = {U(kB0), U(kB1)};
        s.fpr[3] = {U(kC0), U(kC1)};
        s.fpr[4] = {kSentinel, kSentinel};
    }
    Pair A() const { return {kA0, kA1}; }
    Pair Bp() const { return {kB0, kB1}; }
    Pair C() const { return {kC0, kC1}; }
};

uint32_t Fpscr(FpCpu& c, uint32_t value, uint32_t word) {
    c.s.fpscr = value;
    c.Exec(word);
    return c.s.fpscr;
}

constexpr uint32_t kFx = 1u << 31, kFex = 1u << 30, kVx = 1u << 29, kOx = 1u << 28, kZx = 1u << 26,
                   kVxSnan = 1u << 24, kVe = 1u << 7, kZe = 1u << 4;

uint32_t Mtfsb(Opcode op, uint32_t bit, bool rc = false) { return E(op) | (bit << 21) | (rc ? 1u : 0u); }
uint32_t Mtfsfi(uint32_t field, uint32_t imm, bool rc = false) {
    return E(Opcode::Mtfsfi) | (field << 23) | (imm << 12) | (rc ? 1u : 0u);
}
uint32_t Mtfsf(uint32_t fm, uint32_t frb, bool rc = false) {
    return E(Opcode::Mtfsf) | (fm << 17) | (frb << 11) | (rc ? 1u : 0u);
}

}  // namespace

TEST(interp_fp_scalar_double_keeps_ps1) {
    struct Case {
        Opcode op;
        double expect;
    };
    const Case cases[] = {
        {Opcode::Fadd, isa::FAdd(kA0, kB0)},
        {Opcode::Fsub, isa::FSub(kA0, kB0)},
        {Opcode::Fmul, isa::FMul(kA0, kC0)},
        {Opcode::Fdiv, isa::FDiv(kA0, kB0)},
        {Opcode::Fmadd, isa::FMadd(kA0, kC0, kB0)},
        {Opcode::Fmsub, isa::FMsub(kA0, kC0, kB0)},
        {Opcode::Fnmadd, isa::FNmadd(kA0, kC0, kB0)},
        {Opcode::Fnmsub, isa::FNmsub(kA0, kC0, kB0)},
        {Opcode::Fsel, isa::FSel(kA0, kC0, kB0)},
        {Opcode::Frsqrte, isa::FRsqrte(kB0)},
        {Opcode::Fctiw, isa::FCtiw(kB0)},
        {Opcode::Fctiwz, isa::FCtiwz(kB0)},
        {Opcode::Fneg, isa::FNeg(kB0)},
        {Opcode::Fabs, isa::FAbs(kB0)},
        {Opcode::Fnabs, isa::FNabs(kB0)},
    };
    for (const Case& k : cases) {
        FpCpu c;
        c.Exec(AForm(k.op, 4, 1, 2, 3));
        CHECK_MSG(c.s.fpr[4].ps0 == U(k.expect), "%s ps0", isa::Mnemonic(k.op));
        CHECK_MSG(c.s.fpr[4].ps1 == kSentinel, "%s keeps ps1", isa::Mnemonic(k.op));
        CHECK_EQ(c.s.pc, kPc + 4);
        // Sources unchanged.
        CHECK_EQ(c.s.fpr[1].ps1, U(kA1));
        CHECK_EQ(c.s.fpr[2].ps0, U(kB0));
    }
    // fmr is a bit copy of ps0, even of a signalling NaN.
    FpCpu c;
    c.s.fpr[2].ps0 = 0x7FF0000000000001ull;
    c.Exec(AForm(Opcode::Fmr, 4, 0, 2, 0));
    CHECK_EQ(c.s.fpr[4].ps0, 0x7FF0000000000001ull);
    CHECK_EQ(c.s.fpr[4].ps1, kSentinel);
    // frD = frA works (result written after the operands are read).
    c.s.fpr[1] = {U(kA0), kSentinel};
    c.Exec(AForm(Opcode::Fadd, 1, 1, 2, 0));
    CHECK_EQ(c.s.fpr[1].ps0, U(isa::FAdd(kA0, Dv(0x7FF0000000000001ull))));
    CHECK_EQ(c.s.fpr[1].ps1, kSentinel);
}

TEST(interp_fp_scalar_single_fills_both) {
    struct Case {
        Opcode op;
        double expect;
    };
    const Case cases[] = {
        {Opcode::Fadds, isa::FAddS(kA0, kB0)},          {Opcode::Fsubs, isa::FSubS(kA0, kB0)},
        {Opcode::Fmuls, isa::FMulS(kA0, kC0)},          {Opcode::Fdivs, isa::FDivS(kA0, kB0)},
        {Opcode::Fmadds, isa::FMaddS(kA0, kC0, kB0)},   {Opcode::Fmsubs, isa::FMsubS(kA0, kC0, kB0)},
        {Opcode::Fnmadds, isa::FNmaddS(kA0, kC0, kB0)}, {Opcode::Fnmsubs, isa::FNmsubS(kA0, kC0, kB0)},
        {Opcode::Fres, isa::FRes(kB0)},                 {Opcode::Frsp, isa::FRsp(kB0)},
    };
    for (const Case& k : cases) {
        FpCpu c;
        c.Exec(AForm(k.op, 4, 1, 2, 3));
        CHECK_MSG(c.s.fpr[4].ps0 == U(k.expect), "%s ps0", isa::Mnemonic(k.op));
        CHECK_MSG(c.s.fpr[4].ps1 == U(k.expect), "%s ps1", isa::Mnemonic(k.op));
    }
}

TEST(interp_fp_paired) {
    FpCpu c0;
    const Pair a = c0.A(), b = c0.Bp(), cc = c0.C();
    struct Case {
        Opcode op;
        Pair expect;
    };
    const Case cases[] = {
        {Opcode::PsAdd, isa::PsAdd(a, b)},           {Opcode::PsSub, isa::PsSub(a, b)},
        {Opcode::PsMul, isa::PsMul(a, cc)},          {Opcode::PsDiv, isa::PsDiv(a, b)},
        {Opcode::PsMadd, isa::PsMadd(a, cc, b)},     {Opcode::PsMsub, isa::PsMsub(a, cc, b)},
        {Opcode::PsNmadd, isa::PsNmadd(a, cc, b)},   {Opcode::PsNmsub, isa::PsNmsub(a, cc, b)},
        {Opcode::PsMadds0, isa::PsMadds0(a, cc, b)}, {Opcode::PsMadds1, isa::PsMadds1(a, cc, b)},
        {Opcode::PsMuls0, isa::PsMuls0(a, cc)},      {Opcode::PsMuls1, isa::PsMuls1(a, cc)},
        {Opcode::PsSum0, isa::PsSum0(a, cc, b)},     {Opcode::PsSum1, isa::PsSum1(a, cc, b)},
        {Opcode::PsSel, isa::PsSel(a, cc, b)},       {Opcode::PsRes, isa::PsRes(b)},
        {Opcode::PsRsqrte, isa::PsRsqrte(b)},        {Opcode::PsNeg, isa::PsNeg(b)},
        {Opcode::PsAbs, isa::PsAbs(b)},              {Opcode::PsNabs, isa::PsNabs(b)},
        {Opcode::PsMerge00, isa::PsMerge00(a, b)},   {Opcode::PsMerge01, isa::PsMerge01(a, b)},
        {Opcode::PsMerge10, isa::PsMerge10(a, b)},   {Opcode::PsMerge11, isa::PsMerge11(a, b)},
    };
    for (const Case& k : cases) {
        FpCpu c;
        c.Exec(AForm(k.op, 4, 1, 2, 3));
        CHECK_MSG(c.s.fpr[4].ps0 == U(k.expect.ps0), "%s ps0", isa::Mnemonic(k.op));
        CHECK_MSG(c.s.fpr[4].ps1 == U(k.expect.ps1), "%s ps1", isa::Mnemonic(k.op));
    }
    FpCpu c;
    c.s.fpr[2] = {0x7FF0000000000001ull, 0xFFF0000000000002ull};
    c.Exec(AForm(Opcode::PsMr, 4, 0, 2, 0));
    CHECK_EQ(c.s.fpr[4].ps0, 0x7FF0000000000001ull);
    CHECK_EQ(c.s.fpr[4].ps1, 0xFFF0000000000002ull);
}

TEST(interp_fp_compares) {
    FpCpu c;
    c.SetCr(0, 0xF);
    c.Exec(E(Opcode::Fcmpu) | (5u << 23) | (1u << 16) | (2u << 11));
    CHECK_EQ(c.s.cr[5], isa::CmpF(kA0, kB0));
    c.Exec(E(Opcode::Fcmpo) | (6u << 23) | (2u << 16) | (1u << 11));
    CHECK_EQ(c.s.cr[6], isa::CmpF(kB0, kA0));
    c.Exec(E(Opcode::PsCmpu0) | (1u << 23) | (1u << 16) | (2u << 11));
    CHECK_EQ(c.s.cr[1], isa::PsCmp0(c.A(), c.Bp()));
    c.Exec(E(Opcode::PsCmpo0) | (2u << 23) | (1u << 16) | (2u << 11));
    CHECK_EQ(c.s.cr[2], isa::PsCmp0(c.A(), c.Bp()));
    c.Exec(E(Opcode::PsCmpu1) | (3u << 23) | (1u << 16) | (2u << 11));
    CHECK_EQ(c.s.cr[3], isa::PsCmp1(c.A(), c.Bp()));
    c.Exec(E(Opcode::PsCmpo1) | (7u << 23) | (1u << 16) | (2u << 11));
    CHECK_EQ(c.s.cr[7], isa::PsCmp1(c.A(), c.Bp()));
    CHECK_EQ(c.Cr(0), 0xFu);  // compares write only their field
    CHECK_EQ(c.s.fpr[4].ps0, kSentinel);
}

TEST(interp_fp_reciprocal_estimates_set_fpscr) {
    // Jit64's fres / frsqrte asm routines write FPSCR (FX|ZX, FX|VXSQRT) even with FPRF off.
    const double inputs[] = {0.0, -0.0, -4.0, 2.0};
    for (double in : inputs)
        for (uint32_t before : {0u, kFx | kZx}) {
            FpCpu c;
            c.s.fpr[2] = {U(in), U(-in)};
            c.s.fpscr = before;
            c.Exec(AForm(Opcode::Fres, 4, 0, 2, 0));
            CHECK_EQ(c.s.fpscr, isa::FResFpscr(in, before));
            CHECK_EQ(c.s.fpr[4].ps1, U(isa::FRes(in)));
            c.s.fpscr = before;
            c.Exec(AForm(Opcode::Frsqrte, 4, 0, 2, 0));
            CHECK_EQ(c.s.fpscr, isa::FRsqrteFpscr(in, before));
            CHECK_EQ(c.s.fpr[4].ps1, U(isa::FRes(in)));  // kept from fres
            c.s.fpscr = before;
            c.Exec(AForm(Opcode::PsRes, 4, 0, 2, 0));
            CHECK_EQ(c.s.fpscr, isa::PsResFpscr(Pair{in, -in}, before));
            c.s.fpscr = before;
            c.Exec(AForm(Opcode::PsRsqrte, 4, 0, 2, 0));
            CHECK_EQ(c.s.fpscr, isa::PsRsqrteFpscr(Pair{in, -in}, before));
            // frD = frB: the FPSCR comes from the input, not the result.
            c.s.fpscr = before;
            c.Exec(AForm(Opcode::Fres, 2, 0, 2, 0));
            CHECK_EQ(c.s.fpscr, isa::FResFpscr(in, before));
        }
}

TEST(interp_fp_record_forms) {
    // Arithmetic record forms run Dolphin's Interpreter semantics (isa::*Rc): value, FPSCR, and the register write only
    // when the function allows it; then CR1 = FPSCR[FX FEX VX OX].
    struct Case {
        Opcode op;
        isa::FpRc r;
        bool both;
    };
    const uint32_t f0 = kFx | kOx | kZe | 0x1u;
    const double inf = __builtin_inf();
    // b = 0 makes the divides raise ZX with ZE enabled: the Interpreter then skips the write.
    const double xa = kA0, xb = 0.0, xc = kC0;
    const Case cases[] = {
        {Opcode::Fadd, isa::FAddRc(xa, xb, f0), false},       {Opcode::Fsub, isa::FSubRc(xa, xb, f0), false},
        {Opcode::Fmul, isa::FMulRc(xa, xc, f0), false},       {Opcode::Fdiv, isa::FDivRc(xa, xb, f0), false},
        {Opcode::Fmadd, isa::FMaddRc(xa, xc, xb, f0), false},  {Opcode::Fmsub, isa::FMsubRc(xa, xc, xb, f0), false},
        {Opcode::Fnmadd, isa::FNmaddRc(xa, xc, xb, f0), false}, {Opcode::Fnmsub, isa::FNmsubRc(xa, xc, xb, f0), false},
        {Opcode::Frsqrte, isa::FRsqrteRc(xb, f0), false},    {Opcode::Fctiw, isa::FCtiwRc(xb, f0), false},
        {Opcode::Fctiwz, isa::FCtiwzRc(xb, f0), false},      {Opcode::Fadds, isa::FAddSRc(xa, xb, f0), true},
        {Opcode::Fsubs, isa::FSubSRc(xa, xb, f0), true},      {Opcode::Fmuls, isa::FMulSRc(xa, xc, f0), true},
        {Opcode::Fdivs, isa::FDivSRc(xa, xb, f0), true},      {Opcode::Fmadds, isa::FMaddSRc(xa, xc, xb, f0), true},
        {Opcode::Fmsubs, isa::FMsubSRc(xa, xc, xb, f0), true}, {Opcode::Fnmadds, isa::FNmaddSRc(xa, xc, xb, f0), true},
        {Opcode::Fnmsubs, isa::FNmsubSRc(xa, xc, xb, f0), true}, {Opcode::Fres, isa::FResRc(xb, f0), true},
        {Opcode::Frsp, isa::FRspRc(inf, f0), true},
    };
    int skipped = 0;
    for (const Case& k : cases) skipped += k.r.write ? 0 : 1;
    CHECK(skipped > 0);  // fdiv / fdivs by zero with ZE set
    for (const Case& k : cases) {
        FpCpu c;
        c.s.fpr[2] = {U(k.op == Opcode::Frsp ? inf : xb), U(9.0)};
        c.s.fpscr = f0;
        c.SetCr(1, 0);
        c.SetCr(0, 0x2);
        c.Exec(AForm(k.op, 4, 1, 2, 3, true));
        const char* mn = isa::Mnemonic(k.op);
        CHECK_MSG(c.s.fpscr == k.r.fpscr, "%s. fpscr %08x != %08x", mn, c.s.fpscr, k.r.fpscr);
        CHECK_MSG(c.Cr(1) == (k.r.fpscr >> 28), "%s. CR1 %x", mn, c.Cr(1));
        CHECK_EQ(c.Cr(0), 0x2u);
        if (k.r.write) {
            CHECK_MSG(c.s.fpr[4].ps0 == U(k.r.value), "%s. ps0", mn);
            CHECK_MSG(c.s.fpr[4].ps1 == (k.both ? U(k.r.value) : kSentinel), "%s. ps1", mn);
        } else {
            CHECK_MSG(c.s.fpr[4].ps0 == kSentinel && c.s.fpr[4].ps1 == kSentinel, "%s. skipped write", mn);
        }
    }
    // Paired record forms write both lanes.
    struct PCase {
        Opcode op;
        isa::PsRc r;
    };
    FpCpu c0;
    const Pair pa = c0.A(), pb = c0.Bp(), pc = c0.C();
    const PCase pcases[] = {
        {Opcode::PsAdd, isa::PsAddRc(pa, pb, f0)},           {Opcode::PsSub, isa::PsSubRc(pa, pb, f0)},
        {Opcode::PsMul, isa::PsMulRc(pa, pc, f0)},           {Opcode::PsDiv, isa::PsDivRc(pa, pb, f0)},
        {Opcode::PsMadd, isa::PsMaddRc(pa, pc, pb, f0)},     {Opcode::PsMsub, isa::PsMsubRc(pa, pc, pb, f0)},
        {Opcode::PsNmadd, isa::PsNmaddRc(pa, pc, pb, f0)},   {Opcode::PsNmsub, isa::PsNmsubRc(pa, pc, pb, f0)},
        {Opcode::PsMadds0, isa::PsMadds0Rc(pa, pc, pb, f0)}, {Opcode::PsMadds1, isa::PsMadds1Rc(pa, pc, pb, f0)},
        {Opcode::PsMuls0, isa::PsMuls0Rc(pa, pc, f0)},       {Opcode::PsMuls1, isa::PsMuls1Rc(pa, pc, f0)},
        {Opcode::PsSum0, isa::PsSum0Rc(pa, pc, pb, f0)},     {Opcode::PsSum1, isa::PsSum1Rc(pa, pc, pb, f0)},
        {Opcode::PsRes, isa::PsResRc(pb, f0)},               {Opcode::PsRsqrte, isa::PsRsqrteRc(pb, f0)},
    };
    for (const PCase& k : pcases) {
        FpCpu c;
        c.s.fpscr = f0;
        c.Exec(AForm(k.op, 4, 1, 2, 3, true));
        const char* mn = isa::Mnemonic(k.op);
        CHECK_MSG(c.s.fpscr == k.r.fpscr, "%s. fpscr", mn);
        CHECK_MSG(c.s.fpr[4].ps0 == U(k.r.value.ps0) && c.s.fpr[4].ps1 == U(k.r.value.ps1), "%s. lanes", mn);
        CHECK_EQ(c.Cr(1), k.r.fpscr >> 28);
    }
    // Bit moves: the plain result, FPSCR unchanged, CR1 from it.
    const Opcode moves[] = {Opcode::Fmr,   Opcode::Fneg,  Opcode::Fabs,      Opcode::Fnabs,     Opcode::Fsel,
                            Opcode::PsMr,  Opcode::PsNeg, Opcode::PsAbs,     Opcode::PsNabs,    Opcode::PsSel,
                            Opcode::PsMerge00, Opcode::PsMerge01, Opcode::PsMerge10, Opcode::PsMerge11};
    for (Opcode op : moves) {
        FpCpu c, d;
        c.s.fpscr = d.s.fpscr = kFx | kOx | 0x3u;
        c.SetCr(1, 0);
        c.Exec(AForm(op, 4, 1, 2, 3, true));
        d.Exec(AForm(op, 4, 1, 2, 3, false));
        CHECK_MSG(c.Cr(1) == 0x9u, "%s CR1 %x", isa::Mnemonic(op), c.Cr(1));
        CHECK_EQ(c.s.fpscr, kFx | kOx | 0x3u);
        CHECK_EQ(c.s.fpr[4].ps0, d.s.fpr[4].ps0);
        CHECK_EQ(c.s.fpr[4].ps1, d.s.fpr[4].ps1);
        CHECK_EQ(d.Cr(1), poyo::isa::CrvNibble(0));  // Rc=0 leaves CR1 (a zeroed field reads EQ)
    }
    // Compares have no Rc: bit 31 set does not touch CR1.
    FpCpu c;
    c.s.fpscr = kFx;
    c.SetCr(1, 0);
    c.Exec(E(Opcode::Fcmpu) | (5u << 23) | (1u << 16) | (2u << 11) | 1u);
    CHECK_EQ(c.Cr(1), 0u);
}

TEST(interp_fpscr_mffs_mcrfs) {
    FpCpu c;
    c.s.fpscr = 0x12345678u;
    c.Exec(E(Opcode::Mffs) | (4u << 21));
    CHECK_EQ(c.s.fpr[4].ps0, 0xFFF8000012345678ull);
    CHECK_EQ(c.s.fpr[4].ps1, kSentinel);
    c.s.fpscr = kFx | kOx;
    c.Exec(E(Opcode::Mffs) | (4u << 21) | 1u);
    CHECK_EQ(c.Cr(1), 0x9u);

    // mcrfs: the field goes to CR, its exception bits (FX, sticky X bits) clear, then the summaries recompute.
    c.s.fpscr = kFx | kVx | kOx | kVxSnan | kVe | 0x3u;  // FEX would be VXSNAN & VE
    c.Exec(E(Opcode::Mcrfs) | (2u << 23) | (0u << 18));  // field 0: FX FEX VX OX
    CHECK_EQ(c.Cr(2), 0xBu);
    // FX and OX cleared; VX stays (VXSNAN still set) and FEX recomputes to 1 (VE enabled).
    CHECK_EQ(c.s.fpscr, kVx | kFex | kVxSnan | kVe | 0x3u);
    c.Exec(E(Opcode::Mcrfs) | (3u << 23) | (1u << 18));  // field 1: UX ZX XX VXSNAN
    CHECK_EQ(c.Cr(3), 0x1u);
    CHECK_EQ(c.s.fpscr, kVe | 0x3u);  // VXSNAN cleared -> VX and FEX clear
    c.Exec(E(Opcode::Mcrfs) | (4u << 23) | (7u << 18));  // field 7: control bits, nothing clears
    CHECK_EQ(c.Cr(4), 0x3u);
    CHECK_EQ(c.s.fpscr, kVe | 0x3u);
}

TEST(interp_fpscr_mtfsb) {
    FpCpu c;
    // mtfsb1 of an exception bit sets FX when the bit was clear; the summaries follow.
    CHECK_EQ(Fpscr(c, 0, Mtfsb(Opcode::Mtfsb1, 3)), kFx | kOx);
    CHECK_EQ(Fpscr(c, kOx, Mtfsb(Opcode::Mtfsb1, 3)), kOx);  // already set: FX unchanged
    CHECK_EQ(Fpscr(c, kZe, Mtfsb(Opcode::Mtfsb1, 5)), kFx | kZx | kZe | kFex);
    CHECK_EQ(Fpscr(c, 0, Mtfsb(Opcode::Mtfsb1, 7)), kFx | kVxSnan | kVx);
    CHECK_EQ(Fpscr(c, 0, Mtfsb(Opcode::Mtfsb1, 30)), 0x2u);  // RN bit
    CHECK_EQ(Fpscr(c, 0, Mtfsb(Opcode::Mtfsb1, 29)), 0x4u);  // NI
    CHECK_EQ(Fpscr(c, kVxSnan | kVx, Mtfsb(Opcode::Mtfsb1, 24)), kVxSnan | kVx | kVe | kFex);  // enable -> FEX
    // FEX / VX: Jit64 leaves them alone (Rc=0); the interpreter (Rc=1) recomputes the summaries.
    CHECK_EQ(Fpscr(c, 0, Mtfsb(Opcode::Mtfsb1, 1)), 0u);
    CHECK_EQ(Fpscr(c, 0, Mtfsb(Opcode::Mtfsb1, 2, true)), 0u);
    CHECK_EQ(Fpscr(c, kVx | kVxSnan, Mtfsb(Opcode::Mtfsb0, 2)), kVx | kVxSnan);
    CHECK_EQ(Fpscr(c, kVx | kVxSnan, Mtfsb(Opcode::Mtfsb0, 2, true)), kVx | kVxSnan);
    // Reserved bit 20: Jit64 sets it, the interpreter's FPSCR masks it.
    CHECK_EQ(Fpscr(c, 0, Mtfsb(Opcode::Mtfsb1, 20)), 0x800u);
    CHECK_EQ(Fpscr(c, 0, Mtfsb(Opcode::Mtfsb1, 20, true)), 0u);
    // ... but an already-set bit 20 survives the interpreter's mtfsb0. / mtfsb1. (they change Hex bit-wise), while its
    // mtfsf. / mtfsfi. (operator=) clear it.
    CHECK_EQ(Fpscr(c, 0x800u | kOx, Mtfsb(Opcode::Mtfsb0, 3, true)), 0x800u);
    CHECK_EQ(Fpscr(c, 0x800u, Mtfsb(Opcode::Mtfsb1, 30, true)), 0x802u);
    CHECK_EQ(Fpscr(c, 0x800u, Mtfsfi(7, 0x1, true)), 0x1u);
    // mtfsb0 clears; clearing the last VX bit clears VX and FEX.
    CHECK_EQ(Fpscr(c, kFx | kVxSnan | kVx | kVe | kFex, Mtfsb(Opcode::Mtfsb0, 7)), kFx | kVe);
    CHECK_EQ(Fpscr(c, kFx | kOx, Mtfsb(Opcode::Mtfsb0, 0)), kOx);
    CHECK_EQ(Fpscr(c, 0x3u, Mtfsb(Opcode::Mtfsb0, 31)), 0x2u);
    // Rc=1: CR1 after the update.
    c.s.fpscr = 0;
    c.Exec(Mtfsb(Opcode::Mtfsb1, 3, true));
    CHECK_EQ(c.Cr(1), 0x9u);  // FX | OX
}

TEST(interp_fpscr_mtfsfi_mtfsf) {
    FpCpu c;
    CHECK_EQ(Fpscr(c, 0xFFFFFFF0u, Mtfsfi(7, 0x5)), 0xFFFFFFF5u);
    CHECK_EQ(Fpscr(c, 0, Mtfsfi(6, 0x8)), 0x80u);  // VE alone: no exception pending, FEX stays 0
    CHECK_EQ(Fpscr(c, kVxSnan, Mtfsfi(6, 0x8)), kVxSnan | kVe | kFex | kVx);
    // Field 0: FX and OX as given; FEX and VX are recomputed.
    CHECK_EQ(Fpscr(c, 0, Mtfsfi(0, 0xF)), kFx | kOx);
    CHECK_EQ(Fpscr(c, kFx | kOx, Mtfsfi(0, 0x0)), 0u);
    // A field not touching exception bits leaves an inconsistent summary alone under Jit64 (Rc=0).
    // (Field 4 is FPRF; field 7 holds XE, so it does recompute.)
    CHECK_EQ(Fpscr(c, kFex, Mtfsfi(4, 0x1)), kFex | 0x1000u);
    CHECK_EQ(Fpscr(c, kFex, Mtfsfi(4, 0x1, true)), 0x1000u);  // the interpreter recomputes it
    CHECK_EQ(Fpscr(c, kFex, Mtfsfi(7, 0x1)), 0x1u);
    // Field 5 holds the reserved bit 20 (0x800) and three VX bits: Jit64 writes the reserved bit, the interpreter
    // masks it; both set VX.
    CHECK_EQ(Fpscr(c, 0, Mtfsfi(5, 0xF)), 0xF00u | kVx);
    CHECK_EQ(Fpscr(c, 0, Mtfsfi(5, 0xF, true)), 0x700u | kVx);

    // mtfsf takes the low word of frB's ps0 under the FM field mask (FM bit 0 = field 7).
    c.s.fpr[5] = {0xFFF80000AAAAAAA5ull, kSentinel};
    CHECK_EQ(Fpscr(c, 0, Mtfsf(0x01, 5)), 0x5u);
    CHECK_EQ(Fpscr(c, 0x11111111u, Mtfsf(0x81, 5)), (0x11111115u & 0x0FFFFFFFu) | 0xA0000000u);
    c.s.fpr[5].ps0 = 0x00000000F0000003ull;
    CHECK_EQ(Fpscr(c, 0, Mtfsf(0xFF, 5)), kFx | kOx | 0x3u);  // FEX / VX recomputed (both 0)
    c.s.fpr[5].ps0 = 0x0000000000000800ull;
    CHECK_EQ(Fpscr(c, 0, Mtfsf(0xFF, 5)), 0x800u);
    CHECK_EQ(Fpscr(c, 0, Mtfsf(0xFF, 5, true)), 0u);
    c.s.fpr[5].ps0 = 0x0000000000000000ull;
    c.s.fpscr = kFx | kOx;
    c.Exec(Mtfsf(0x04, 5, true));  // field 5 only; CR1 from the result
    CHECK_EQ(c.Cr(1), 0x9u);
    CHECK_EQ(c.s.fpr[4].ps0, kSentinel);
}
