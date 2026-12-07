// isa/fp: directed tests of every function family against values derived by hand from Brawl Online's Dolphin
// (Jit64 emitted code, its asm routines, the Interpreter for the Rc forms), in every rounding mode and with NI on/off.
#include "isa_fp_test_util.h"

#include "isa/cr.h"
#include "isa/fp.h"

using namespace fptest;
using namespace poyo::isa;
namespace fpi = poyo::isa::fpi;

namespace {

constexpr uint64_t kInfP = 0x7FF0000000000000ull, kInfN = 0xFFF0000000000000ull;
constexpr uint64_t kDefaultNaN = 0xFFF8000000000000ull;
constexpr uint32_t kFX = 1u << 31, kFEX = 1u << 30, kVX = 1u << 29, kZX = 1u << 26, kXX = 1u << 25;
constexpr uint32_t kVXSNAN = 1u << 24, kVXISI = 1u << 23, kVXZDZ = 1u << 21, kVXIMZ = 1u << 20;
constexpr uint32_t kFR = 1u << 18, kFI = 1u << 17, kVXSQRT = 1u << 9, kVXCVI = 1u << 8, kVE = 1u << 7, kZE = 1u << 4;

double S(uint32_t single) { return ConvertToDouble(single); }
uint64_t B(double d) { return Bits(d); }
uint32_t Fprf(uint32_t fpscr) { return (fpscr >> 12) & 0x1Fu; }

}  // namespace

// --- the host environment

TEST(HostFpControlMapping) {
#if POYO_HOST_X64
    // Jit_SystemRegisters.cpp s_fpscr_to_mxcsr: exactly Dolphin's MXCSR (no DAZ) for each FPSCR & 7.
    static constexpr uint32_t kDolphin[8] = {0x1F80, 0x7F80, 0x5F80, 0x3F80, 0x9F80, 0xFF80, 0xDF80, 0xBF80};
    for (uint32_t f = 0; f < 8; ++f) {
        CHECK_EQ(HostFpControlFor(f, 0), kDolphin[f]);
        CHECK_EQ(HostFpControlFor(f | 0xFFFFFFF8u, 0x0040u /* DAZ */), kDolphin[f]);  // DAZ cleared, FPSCR rest ignored
    }
#else
    static constexpr uint32_t kRm[4] = {0u << 22, 3u << 22, 1u << 22, 2u << 22};
    for (uint32_t f = 0; f < 8; ++f)
        CHECK_EQ(HostFpControlFor(f, 0x3u /* AH FIZ */ | (1u << 25) /* DN kept */),
                 (1u << 25) | kRm[f & 3] | ((f & 4) ? (1u << 24) : 0u));
#endif
    const uint32_t before = GetHostFpControl();
    {
        FpEnvScope scope(kRnUp | kNi);
        CHECK_EQ(GetHostFpControl(), HostFpControlFor(kRnUp | kNi, before));
    }
    CHECK_EQ(GetHostFpControl(), before);
}

// x86 FTZ looks after rounding (measured: ftz.cpp experiment; Intel SDM "tininess after rounding"), flushes exact
// tiny results too, and has no DAZ.
TEST(FtzIsAfterRounding) {
    const double m = Dbl(0x0010000000000000ull);
    const double a = Dbl(0x3FF0000000000001ull), c = Dbl(0x3FEFFFFFFFFFFFFEull);  // a*c = 1 - 2^-104
    const double am = a * m;
    {
        FpEnvScope env(kRnNearest | kNi);
        CHECK_EQ(B(FMul(am, c)), 0x0010000000000000ull);  // unbounded rounding reaches 2^-1022: kept
        CHECK_EQ(B(FMul(Dbl(0x3FEFFFFFFFFFFFFFull), m)), 0x0ull);  // 2^-1022 - 2^-1075 is representable unbounded
        CHECK_EQ(B(FMadd(am, c, 0.0)), 0x0010000000000000ull);
        CHECK_EQ(B(FMadd(Dbl(0x3FEFFFFFFFFFFFFFull), m, -0.0)), 0x0ull);
        CHECK_EQ(B(FNmadd(Dbl(0x3FEFFFFFFFFFFFFFull), m, 0.0)), 0x8000000000000000ull);
        CHECK_EQ(B(FDiv(Dbl(0x3FEFFFFFFFFFFFFFull), 0x1p1022)), 0x0ull);
        CHECK_EQ(B(FMulS(Dbl(0x3FEFFFFFFFFFFFFFull), Dbl(0x3810000000000000ull))), 0x3810000000000000ull);
        CHECK_EQ(B(FSub(Dbl(0x0010000000000001ull), m)), 0x0ull);  // exact denormal difference flushed
        CHECK_EQ(B(FSub(m, Dbl(0x0010000000000001ull))), 0x8000000000000000ull);
        CHECK_EQ(B(FRsp(Dbl(0x380FFFFFF0000000ull))), 0x3810000000000000ull);  // 2^-126 (1 - 2^-25): ties up to FLT_MIN
        CHECK_EQ(B(FRsp(Dbl(0x380FFFFFE0000000ull))), 0x0ull);                 // 2^-126 (1 - 2^-24): tiny
        CHECK_EQ(B(FRsp(Dbl(0x36A0000000000000ull))), 0x0ull);                 // a single denormal
        // No DAZ: a denormal input is used.
        CHECK_EQ(B(FMul(Dbl(0x0000000000000001ull), 0x1p60)), 0x0090000000000000ull);
        CHECK_EQ(CmpF(Dbl(0x0000000000000001ull), 0.0), kCrvGt);
        CHECK_EQ(B(FSel(Dbl(0x8000000000000001ull), 1.0, 2.0)), B(2.0));
    }
    {
        FpEnvScope env(kRnDown | kNi);
        CHECK_EQ(B(FMul(am, c)), 0x0ull);
        CHECK_EQ(B(FMadd(am, c, 0.0)), 0x0ull);
        CHECK_EQ(B(FMsub(am, c, -0.0)), 0x0ull);
        CHECK_EQ(B(FRsp(Dbl(0x380FFFFFF0000000ull))), 0x0ull);
    }
    {
        FpEnvScope env(kRnDown);
        CHECK_EQ(B(FMul(am, c)), 0x000FFFFFFFFFFFFFull);
    }
    {
        FpEnvScope env(kRnNearest);
        CHECK_EQ(B(FMul(Dbl(0x3FEFFFFFFFFFFFFFull), m)), 0x0010000000000000ull);  // tie to even at the denormal grid
        CHECK_EQ(B(FDiv(Dbl(0x3FEFFFFFFFFFFFFFull), 0x1p1022)), 0x0010000000000000ull);
        CHECK_EQ(B(FMadd(Dbl(0x3FEFFFFFFFFFFFFFull), m, 0.0)), 0x0010000000000000ull);
        CHECK_EQ(B(FRsp(Dbl(0x380FFFFFE0000000ull))), 0x3810000000000000ull);
        CHECK_EQ(B(FRsp(Dbl(0x36A0000000000000ull))), 0x36A0000000000000ull);
        CHECK_EQ(B(FSub(Dbl(0x0010000000000001ull), m)), 0x0000000000000001ull);
    }
}

// --- NaN policy

TEST(NanPolicy) {
    FpEnvScope env(kRnNearest);
    const double qa = Dbl(0x7FF8000000000AAAull), qb = Dbl(0xFFF8000000000BBBull);
    const double sa = Dbl(0x7FF0000000000AAAull), sb = Dbl(0xFFF0000000000BBBull);
    CHECK_EQ(B(FAdd(qa, qb)), 0x7FF8000000000AAAull);
    CHECK_EQ(B(FAdd(1.0, qb)), 0xFFF8000000000BBBull);
    CHECK_EQ(B(FAdd(1.0, sb)), 0xFFF8000000000BBBull);  // quieted
    CHECK_EQ(B(FSub(sa, qb)), 0x7FF8000000000AAAull);   // first operand first, signaling or not
    CHECK_EQ(B(FMul(qb, sa)), 0xFFF8000000000BBBull);
    CHECK_EQ(B(FDiv(2.0, sa)), 0x7FF8000000000AAAull);
    CHECK_EQ(B(FAdd(Dbl(kInfP), Dbl(kInfN))), kDefaultNaN);
    CHECK_EQ(B(FMul(0.0, Dbl(kInfN))), kDefaultNaN);
    CHECK_EQ(B(FDiv(0.0, -0.0)), kDefaultNaN);
    CHECK_EQ(B(FDiv(Dbl(kInfP), Dbl(kInfP))), kDefaultNaN);
    // Fused: (a, c, b); msub's b not negated; nmadd negates the NaN.
    CHECK_EQ(B(FMadd(1.0, qb, qa)), 0xFFF8000000000BBBull);
    CHECK_EQ(B(FMadd(1.0, 2.0, sa)), 0x7FF8000000000AAAull);
    CHECK_EQ(B(FMsub(1.0, 2.0, sb)), 0xFFF8000000000BBBull);
    CHECK_EQ(B(FNmadd(qa, 2.0, 1.0)), 0xFFF8000000000AAAull);
    CHECK_EQ(B(FNmsub(0.0, Dbl(kInfP), 1.0)), 0x7FF8000000000000ull);  // -(default NaN)
    CHECK_EQ(B(FMadd(Dbl(kInfP), 1.0, Dbl(kInfN))), kDefaultNaN);
    // Single rounding cuts the low 29 fraction bits.
    CHECK_EQ(B(FAddS(Dbl(0x7FF80000DEADBEEFull), 1.0)), 0x7FF80000C0000000ull);
    CHECK_EQ(B(FRsp(Dbl(0xFFF0000000000001ull))), 0xFFF8000000000000ull);  // SNaN with only low payload bits
    CHECK_EQ(B(FMaddS(1.0, 1.0, Dbl(0x7FF0000040000001ull))), 0x7FF8000040000000ull);
    CHECK_EQ(B(FNmaddS(1.0, 1.0, Dbl(0x7FF0000040000001ull))), 0xFFF8000040000000ull);
    // The 25-bit frC is the operand: it can make a NaN frC an infinity or a zero (non-NaN results, as in Dolphin).
    CHECK_EQ(B(FMulS(2.0, Dbl(0x7FF0000004000000ull))), kInfP);
    CHECK_EQ(B(FMulS(3.0, Dbl(0x7FFFFFFFFFFFFFFFull))), 0x8000000000000000ull);
    CHECK_EQ(B(FMulS(qa, Dbl(0x7FF0000008000000ull))), 0x7FF8000000000000ull);  // a's NaN, then cut
    CHECK_EQ(B(FMulS(1.0, Dbl(0x7FF0000018000000ull))), 0x7FF8000020000000ull);  // c25 = ...20000000, quieted
    // Paired: per lane.
    const Pair p = PsAdd({qa, 1.0}, {2.0, sb});
    CHECK_EQ(B(p.ps0), 0x7FF8000000000000ull);
    CHECK_EQ(B(p.ps1), 0xFFF8000000000000ull);
    // Bit moves keep signaling NaNs.
    CHECK_EQ(B(FSel(1.0, sa, 0.0)), B(sa));
    CHECK_EQ(B(FNeg(sa)), 0xFFF0000000000AAAull);
    CHECK_EQ(B(PsMerge10({1.0, sb}, {sa, 2.0}).ps0), B(sb));
}

// --- arithmetic in the four rounding modes

TEST(ArithRoundingModes) {
    const double third = 1.0 / 3.0;  // computed at compile time, nearest
    struct Case {
        uint32_t rn;
        uint64_t div, divs, adds;
    };
    // 1/3 in double: ...555 (nearest, down, zero), ...556 (up). As single: 0x3EAAAAAB nearest/up, ...AA down/zero.
    // 1 + 2^-30 as single: 1.0, except up.
    static constexpr Case kCases[] = {
        {kRnNearest, 0x3FD5555555555555ull, 0x3FD5555560000000ull, 0x3FF0000000000000ull},
        {kRnZero, 0x3FD5555555555555ull, 0x3FD5555540000000ull, 0x3FF0000000000000ull},
        {kRnUp, 0x3FD5555555555556ull, 0x3FD5555560000000ull, 0x3FF0000020000000ull},
        {kRnDown, 0x3FD5555555555555ull, 0x3FD5555540000000ull, 0x3FF0000000000000ull},
    };
    for (const Case& k : kCases) {
        FpEnvScope env(k.rn);
        CHECK_EQ(B(FDiv(1.0, 3.0)), k.div);
        CHECK_EQ(B(FDivS(1.0, 3.0)), k.divs);
        CHECK_EQ(B(FAddS(1.0, 0x1p-30)), k.adds);
        CHECK_EQ(B(FRsp(1.0 + 0x1p-30)), k.adds);
        CHECK_EQ(B(PsAdd({1.0, 1.0}, {0x1p-30, 0x1p-30}).ps1), k.adds);
        // FMadd is fused: 3 * fl(1/3) - 1 is fl(1/3)'s error (-2^-54 / 3 ... exactly -0x1p-54 here).
        CHECK_EQ(B(FMsub(3.0, third, 1.0)), 0xBC90000000000000ull);
        CHECK_EQ(B(FNmsub(3.0, third, 1.0)), 0x3C90000000000000ull);
    }
    // Overflow per mode, double and single.
    {
        FpEnvScope env(kRnZero);
        CHECK_EQ(B(FMul(1e300, 1e300)), 0x7FEFFFFFFFFFFFFFull);
        CHECK_EQ(B(FMulS(1e30, 1e30)), 0x47EFFFFFE0000000ull);
    }
    {
        FpEnvScope env(kRnDown);
        CHECK_EQ(B(FMul(-1e300, 1e300)), kInfN);
        CHECK_EQ(B(FAddS(Dbl(0x47EFFFFFE0000000ull), 1e30)), 0x47EFFFFFE0000000ull);
    }
    {
        FpEnvScope env(kRnUp);
        CHECK_EQ(B(FAddS(Dbl(0x47EFFFFFE0000000ull), 1e30)), kInfP);
        // nmadd negates before rounding to single: -(1 + 2^-30) rounds up to -1.0, not -(1 + 2^-23).
        CHECK_EQ(B(FNmaddS(1.0, 1.0, 0x1p-30)), 0xBFF0000000000000ull);
        CHECK_EQ(B(FMaddS(1.0, 1.0, 0x1p-30)), 0x3FF0000020000000ull);
    }
    // Sign of an exact zero: -0 rounding down.
    {
        FpEnvScope env(kRnDown);
        CHECK_EQ(B(FSub(1.0, 1.0)), 0x8000000000000000ull);
        CHECK_EQ(B(FMadd(2.0, 3.0, -6.0)), 0x8000000000000000ull);
    }
}

// fmuls rounds frC to 25 significant bits (half away from zero on the bits) before multiplying.
TEST(Force25BitFrc) {
    FpEnvScope env(kRnNearest);
    CHECK_EQ(B(Force25Bit(Dbl(0x3FF0000008000000ull))), 0x3FF0000010000000ull);  // round bit set: up
    CHECK_EQ(B(Force25Bit(Dbl(0x3FF0000007FFFFFFull))), 0x3FF0000000000000ull);  // below half: down
    CHECK_EQ(B(Force25Bit(Dbl(0xBFF0000018000000ull))), 0xBFF0000020000000ull);
    CHECK_EQ(B(Force25Bit(Dbl(0x0000000008000000ull))), 0x0000000010000000ull);  // raw bits, denormal too
    CHECK_EQ(B(Force25Bit(Dbl(0x7FEFFFFFF8000000ull))), kInfP);                  // carries into the exponent
    // c = 1 + 2^-24 + 2^-52: c25 = 1 + 2^-24, a tie that rounds to even (1.0); rounding c itself gives 1 + 2^-23.
    CHECK_EQ(B(FMulS(1.0, Dbl(0x3FF0000010000001ull))), 0x3FF0000000000000ull);
    CHECK_EQ(B(FRsp(FMul(1.0, Dbl(0x3FF0000010000001ull)))), 0x3FF0000020000000ull);
    CHECK_EQ(B(FMul(1.0, Dbl(0x3FF0000008000000ull))), 0x3FF0000008000000ull);   // the double op does not round c
    const Pair m = PsMuls1({1.0, 2.0}, {0.0, Dbl(0x3FF0000018000000ull)});
    CHECK_EQ(B(m.ps0), 0x3FF0000020000000ull);
    CHECK_EQ(B(m.ps1), 0x4000000020000000ull);
}

// --- the single-precision madd's even-tie correction

namespace {
// Correctly rounded single of a*c + b (RN, inputs singles in a moderate range): TwoSum of the exact product and b,
// then the tie at single precision decided by the error term.
uint32_t ExactMaddSingle(double a, double c, double b) {
    const double p = a * c;  // exact: 24 x 24 bits
    const double s = p + b;
    const double bb = s - p;
    const double e = (p - (s - bb)) + (b - bb);
    float r = static_cast<float>(s);
    if ((Bits(s) & 0x1FFFFFFFull) == 0x10000000ull && e != 0.0) {
        const uint64_t t = Bits(s) & ~0x1FFFFFFFull;  // the tie's lower neighbour (in magnitude)
        const bool up = (e > 0.0) == (s > 0.0);
        r = static_cast<float>(Dbl(up ? t + 0x20000000ull : t));
    }
    return BitsF(r);
}
}  // namespace

TEST(MaddEvenTie) {
    FpEnvScope env(kRnNearest);
    // Interpreter_FPUtils.h's Mario Strikers Charged example: 0xbf55bf17, where rounding the double fma gives ...18.
    const double a = S(0x42480000), c = S(0xbc88cc38), b = S(0x1b1c72a0);
    CHECK_EQ(B(FMaddS(a, c, b)), B(S(0xbf55bf17)));
    CHECK_EQ(B(fpi::ToSingle(fpi::SoftFma(a, c, b, fpi::kRcNearest, false))), B(S(0xbf55bf18)));
    CHECK_EQ(B(FNmaddS(a, c, b)), B(S(0x3f55bf17)));
    CHECK_EQ(B(PsMadd({a, a}, {c, c}, {b, b}).ps1), B(S(0xbf55bf17)));
    CHECK_EQ(B(PsMadds0({1.0, a}, {c, 0.0}, {0.0, b}).ps1), B(S(0xbf55bf17)));
    CHECK_EQ(B(FMsubS(a, c, -b)), B(S(0xbf55bf17)));

    // Random singles with constructed ties: b chosen so that a*c + b sits near a single-precision tie.
    Rng r(poyo_test::Seed() ^ 0x7E);
    int ties = 0;
    for (int i = 0; i < 200000; ++i) {
        const double x = SingleWithExp(r, -10, 10), y = SingleWithExp(r, -10, 10);
        double z;
        if (r.Below(2)) {
            const double p = x * y;
            const uint64_t tie = (Bits(p) & ~0x1FFFFFFFull) | 0x10000000ull;  // the tie next to p
            z = static_cast<double>(static_cast<float>(Dbl(tie) - p));        // a single near the gap
            z = Dbl(Bits(z) ^ (r.Below(2) ? 0 : 0x8000000000000000ull));
        } else {
            z = SingleWithExp(r, -40, 10);
        }
        const double s = fpi::SoftFma(x, y, z, fpi::kRcNearest, false);
        if ((Bits(s) & 0x1FFFFFFFull) == 0x10000000ull) ++ties;
        const uint32_t want = ExactMaddSingle(x, y, z);
        if (B(FMaddS(x, y, z)) != B(S(want))) {
            CHECK_MSG(false, "fmadds(%016llx, %016llx, %016llx) = %016llx, exact %08x", (unsigned long long)B(x),
                      (unsigned long long)B(y), (unsigned long long)B(z), (unsigned long long)B(FMaddS(x, y, z)), want);
            break;
        }
        CHECK_EQ(B(PsMsub({x, 0.0}, {y, 0.0}, {-z, 0.0}).ps0), B(S(want)));
    }
    CHECK(ties > 100);  // the construction reaches the correction path
}

// --- fres / frsqrte

TEST(EstimateTables) {
    CHECK_EQ(B(FRes(1.0)), 0x3FEFFF0000000000ull);     // fres_expected[0].base << 29, exponent 0x7FD - 0x3FF
    CHECK_EQ(B(FRes(-2.0)), 0xBFDFFF0000000000ull);
    CHECK_EQ(B(FRsqrte(1.0)), 0x3FEFFE8000000000ull);  // frsqrte_expected[16].base << 26
    CHECK_EQ(B(FRsqrte(4.0)), 0x3FDFFE8000000000ull);
    CHECK_EQ(B(FRsqrte(2.0)), 0x3FE69FA000000000ull);  // frsqrte_expected[0]: 0x1a7e800 << 26, exponent 0x3FE
    CHECK_EQ(B(FRes(0.0)), kInfP);
    CHECK_EQ(B(FRes(-0.0)), kInfN);
    CHECK_EQ(B(FRes(Dbl(kInfN))), 0x8000000000000000ull);
    CHECK_EQ(B(FRes(Dbl(0x37E0000000000000ull))), 0x47EFFFFFE0000000ull);  // exponent < 895: FLT_MAX
    CHECK_EQ(B(FRes(Dbl(0xC7D0000000000000ull))), 0x8000000000000000ull);  // exponent >= 1149: -0
    CHECK_EQ(B(FRes(Dbl(0x7FF0000000000001ull))), 0x7FF8000000000001ull);  // NaN quieted, full payload
    CHECK_EQ(B(FRsqrte(-1.0)), 0x7FF8000000000000ull);
    CHECK_EQ(B(FRsqrte(Dbl(kInfN))), 0x7FF8000000000000ull);
    CHECK_EQ(B(FRsqrte(Dbl(kInfP))), 0x0ull);
    CHECK_EQ(B(FRsqrte(-0.0)), kInfN);
    CHECK_EQ(B(FRsqrte(Dbl(0xFFF0000000000001ull))), 0xFFF8000000000001ull);
    CHECK_EQ(B(FRsqrte(Dbl(0x0000000000000001ull))), 0x617FFE8000000000ull);  // denormal normalized: 2^-1074 -> 2^536
    // Paired: rounded to single afterwards (frsqrte's 26-bit significand does not fit a single).
    FpEnvScope env(kRnNearest);
    CHECK_EQ(B(PsRsqrte({2.0, 2.0}).ps0), B(fpi::ToSingle(FRsqrte(2.0))));
    CHECK_EQ(B(PsRes({Dbl(0x7FF0000000000001ull), 1.0}).ps0), 0x7FF8000000000000ull);
    // Jit64's routines set FPSCR bits even with FPRF off.
    CHECK_EQ(FResFpscr(0.0, 0), kFX | kZX);
    CHECK_EQ(FResFpscr(-0.0, 0), 0u);  // -0.0 takes the C++ path
    CHECK_EQ(FResFpscr(0.0, kZX), kZX);
    CHECK_EQ(FResFpscr(1.0, 0), 0u);
    CHECK_EQ(FRsqrteFpscr(-0.0, 0), kFX | kZX);
    CHECK_EQ(FRsqrteFpscr(-1.0, 0), kFX | kVXSQRT);
    CHECK_EQ(FRsqrteFpscr(Dbl(kInfN), 0), kFX | kVXSQRT);
    CHECK_EQ(FRsqrteFpscr(Dbl(0x8000000000000001ull), 0), kFX | kVXSQRT);
    CHECK_EQ(FRsqrteFpscr(Dbl(0xFFF8000000000000ull), 0), 0u);
    CHECK_EQ(FRsqrteFpscr(-1.0, kVXSQRT), kVXSQRT);
    CHECK_EQ(PsResFpscr({1.0, 0.0}, 0), kFX | kZX);
    CHECK_EQ(PsRsqrteFpscr({0.0, -2.0}, 0), kFX | kZX | kVXSQRT);
}

// --- fctiw / fctiwz

TEST(ConvertToInteger) {
    auto lo = [](double r) { return static_cast<int32_t>(B(r)); };
    auto hi = [](double r) { return static_cast<uint32_t>(B(r) >> 32); };
    {
        FpEnvScope env(kRnNearest);
        CHECK_EQ(lo(FCtiw(2.5)), 2);
        CHECK_EQ(lo(FCtiw(3.5)), 4);
        CHECK_EQ(lo(FCtiw(-2.5)), -2);
        CHECK_EQ(lo(FCtiw(2147483647.5)), INT32_MAX);  // MINSD clamps to 2^31 - 1 first
        CHECK_EQ(lo(FCtiw(1e300)), INT32_MAX);
        CHECK_EQ(lo(FCtiw(Dbl(kInfP))), INT32_MAX);
        CHECK_EQ(lo(FCtiw(-2147483648.5)), INT32_MIN);
        CHECK_EQ(lo(FCtiw(-1e300)), INT32_MIN);
        CHECK_EQ(lo(FCtiw(Dbl(0x7FF8000000000000ull))), INT32_MIN);
        CHECK_EQ(lo(FCtiw(Dbl(0x0000000000000001ull))), 0);
        CHECK_EQ(B(FCtiw(-0.0)), 0xFFF8000000000000ull);  // Jit64: no 0xFFF80001 (a TODO there)
        CHECK_EQ(hi(FCtiw(-5.0)), 0xFFF80000u);
        CHECK_EQ(lo(FCtiwz(-2.9)), -2);
        CHECK_EQ(lo(FCtiwz(2147483647.9)), INT32_MAX);
        CHECK_EQ(lo(FCtiwz(-2147483648.9)), INT32_MIN);
        CHECK_EQ(lo(FCtiwz(Dbl(0xFFF0000000000001ull))), INT32_MIN);
    }
    {
        FpEnvScope env(kRnZero);
        CHECK_EQ(lo(FCtiw(2.7)), 2);
        CHECK_EQ(lo(FCtiw(-2.7)), -2);
    }
    {
        FpEnvScope env(kRnUp);
        CHECK_EQ(lo(FCtiw(2.1)), 3);
        CHECK_EQ(lo(FCtiw(Dbl(0x0000000000000001ull))), 1);
        CHECK_EQ(lo(FCtiw(-0.5)), 0);
        CHECK_EQ(lo(FCtiwz(2.9)), 2);
    }
    {
        FpEnvScope env(kRnDown);
        CHECK_EQ(lo(FCtiw(-2.1)), -3);
        CHECK_EQ(lo(FCtiw(-2147483648.5)), INT32_MIN);
        CHECK_EQ(lo(FCtiw(4503599627370497.0)), INT32_MAX);
    }
}

// --- compares, selects, moves, conversions

TEST(CompareSelectMove) {
    CHECK_EQ(CmpF(1.0, 2.0), kCrvLt);
    CHECK_EQ(CmpF(2.0, 1.0), kCrvGt);
    CHECK_EQ(CmpF(0.0, -0.0), kCrvEq);
    CHECK_EQ(CmpF(Dbl(0x7FF0000000000001ull), 1.0), kCrvSo);
    CHECK_EQ(CmpF(1.0, Dbl(0xFFF8000000000000ull)), kCrvSo);
    CHECK_EQ(CmpF(Dbl(kInfN), -1e308), kCrvLt);
    CHECK_EQ(PsCmp0({1.0, 5.0}, {2.0, 3.0}), kCrvLt);
    CHECK_EQ(PsCmp1({1.0, 5.0}, {2.0, 3.0}), kCrvGt);
    CHECK_EQ(B(FSel(-0.0, 1.0, 2.0)), B(1.0));
    CHECK_EQ(B(FSel(Dbl(0xFFF8000000000000ull), 1.0, 2.0)), B(2.0));
    CHECK_EQ(B(FSel(-1e-300, 1.0, 2.0)), B(2.0));
    const Pair s = PsSel({-1.0, 0.0}, {1.0, 3.0}, {2.0, 4.0});
    CHECK_EQ(B(s.ps0), B(2.0));
    CHECK_EQ(B(s.ps1), B(3.0));
    CHECK_EQ(B(FAbs(Dbl(0xFFF0000000000001ull))), 0x7FF0000000000001ull);
    CHECK_EQ(B(FNabs(0.0)), 0x8000000000000000ull);
    CHECK_EQ(B(PsNeg({1.0, -0.0}).ps1), 0x0ull);
    CHECK_EQ(B(PsAbs({-1.0, -0.0}).ps1), 0x0ull);
    CHECK_EQ(B(PsNabs({1.0, 0.0}).ps0), B(-1.0));
    const Pair a{1.0, 2.0}, b{3.0, 4.0};
    CHECK_EQ(B(PsMerge00(a, b).ps1), B(3.0));
    CHECK_EQ(B(PsMerge01(a, b).ps1), B(4.0));
    CHECK_EQ(B(PsMerge11(a, b).ps0), B(2.0));
}

TEST(LoadStoreConversions) {
    CHECK_EQ(B(ConvertToDouble(0x3F800000)), B(1.0));
    CHECK_EQ(B(ConvertToDouble(0x00000001)), 0x36A0000000000000ull);  // smallest single denormal, exact
    CHECK_EQ(B(ConvertToDouble(0x807FFFFF)), 0xB80FFFFFC0000000ull);
    CHECK_EQ(B(ConvertToDouble(0x7F800001)), 0x7FF0000020000000ull);  // signaling NaN stays signaling
    CHECK_EQ(B(ConvertToDouble(0xFFC00000)), 0xFFF8000000000000ull);
    CHECK_EQ(ConvertToSingle(1.0), 0x3F800000u);
    CHECK_EQ(ConvertToSingle(Dbl(0x3FF0000010000000ull)), 0x3F800000u);  // truncation, not rounding
    CHECK_EQ(ConvertToSingle(Dbl(0x3800000000000000ull)), 0x00400000u);  // 2^-127: denormalized (exponent 896)
    CHECK_EQ(ConvertToSingle(Dbl(0x36A0000000000000ull)), 0x00000001u);  // exponent 874
    CHECK_EQ(ConvertToSingle(Dbl(0x7FF0000020000000ull)), 0x7F800001u);  // signaling NaN kept
    CHECK_EQ(ConvertToSingle(Dbl(0x0000000000000001ull)), 0x00000000u);  // "undefined" range: the bit extraction
    CHECK_EQ(ConvertToSingle(1e300), 0x71BF21E4u);                        // out of range: bits 63-62, 58-29
    CHECK_EQ(ConvertToSingleFtz(Dbl(0x3800000000000000ull)), 0x00000000u);
    CHECK_EQ(ConvertToSingleFtz(Dbl(0xB810000000000000ull)), 0x80800000u);
    // Every single survives ConvertToDouble then ConvertToSingle.
    Rng r(poyo_test::Seed() ^ 0xC0);
    for (int i = 0; i < 100000; ++i) {
        const uint32_t x = static_cast<uint32_t>(r.Next());
        CHECK_EQ(ConvertToSingle(ConvertToDouble(x)), x);
    }
    CHECK_EQ(ClassifyDouble(-0.0), 0x12u);
    CHECK_EQ(ClassifyDouble(Dbl(1)), 0x14u);
    CHECK_EQ(ClassifyDouble(Dbl(kInfN)), 0x9u);
    CHECK_EQ(ClassifyFloat(Flt(0x7FC00000)), 0x11u);
    CHECK_EQ(ClassifyFloat(Flt(0x80000001)), 0x18u);
}

// --- paired specifics

TEST(PairedLanes) {
    FpEnvScope env(kRnNearest);
    const double inexact = 1.0 + 0x1p-30;
    const Pair s0 = PsSum0({1.0, 99.0}, {7.0, inexact}, {5.0, 2.0});
    CHECK_EQ(B(s0.ps0), B(3.0));  // a0 + b1
    CHECK_EQ(B(s0.ps1), B(1.0));  // c1, rounded to single
    const Pair s1 = PsSum1({1.0, 99.0}, {inexact, 7.0}, {5.0, 2.0});
    CHECK_EQ(B(s1.ps0), B(1.0));
    CHECK_EQ(B(s1.ps1), B(3.0));
    const Pair m0 = PsMuls0({2.0, 3.0}, {5.0, 7.0});
    CHECK_EQ(B(m0.ps0), B(10.0));
    CHECK_EQ(B(m0.ps1), B(15.0));
    const Pair d = PsMadds1({2.0, 3.0}, {5.0, 7.0}, {1.0, 1.0});
    CHECK_EQ(B(d.ps0), B(15.0));
    CHECK_EQ(B(d.ps1), B(22.0));
    const Pair n = PsNmsub({2.0, 3.0}, {5.0, 7.0}, {1.0, 1.0});
    CHECK_EQ(B(n.ps0), B(-9.0));
    CHECK_EQ(B(n.ps1), B(-20.0));
    CHECK_EQ(B(PsDiv({1.0, 1.0}, {3.0, 0.0}).ps1), kInfP);
    CHECK_EQ(B(PsSub({1.0, 1.0}, {inexact, 1.0}).ps0), B(fpi::ToSingle(-0x1p-30)));
}

// --- quantized

TEST(QuantizedLoads) {
    const uint8_t u8[] = {0x80, 0xFF};
    Pair p = PsqLoadValue(u8, 4, 0, false);
    CHECK_EQ(B(p.ps0), B(128.0));
    CHECK_EQ(B(p.ps1), B(255.0));
    p = PsqLoadValue(u8, 4, 1, false);  // 2^-1
    CHECK_EQ(B(p.ps1), B(127.5));
    p = PsqLoadValue(u8, 4, 63, false);  // scale -1: 2^1
    CHECK_EQ(B(p.ps0), B(256.0));
    p = PsqLoadValue(u8, 4, 32, true);  // scale -32: 2^32; W: ps1 = 1
    CHECK_EQ(B(p.ps0), B(128.0 * 4294967296.0));
    CHECK_EQ(B(p.ps1), B(1.0));
    p = PsqLoadValue(u8, 6, 31, false);  // s8, 2^-31
    CHECK_EQ(B(p.ps0), B(-128.0 * 0x1p-31));
    CHECK_EQ(B(p.ps1), B(-1.0 * 0x1p-31));
    const uint8_t u16[] = {0x80, 0x00, 0x7F, 0xFF};
    p = PsqLoadValue(u16, 5, 0, false);
    CHECK_EQ(B(p.ps0), B(32768.0));
    CHECK_EQ(B(p.ps1), B(32767.0));
    p = PsqLoadValue(u16, 7, 2, false);
    CHECK_EQ(B(p.ps0), B(-8192.0));
    CHECK_EQ(PsqLoadSize(7, false), 4u);
    CHECK_EQ(PsqLoadSize(6, true), 1u);
    CHECK_EQ(PsqLoadSize(0, false), 8u);
    CHECK_EQ(PsqLoadSize(2, false), 0u);
    const uint8_t f[] = {0x7F, 0x80, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01};
    p = PsqLoadValue(f, 0, 0, false);  // CVTPS2PD: SNaN quieted, denormal exact (no DAZ)
    CHECK_EQ(B(p.ps0), 0x7FF8000020000000ull);
    CHECK_EQ(B(p.ps1), 0x36A0000000000000ull);
    p = PsqLoadValueInterp(f, 0, 0, false);  // ConvertToDouble: SNaN kept
    CHECK_EQ(B(p.ps0), 0x7FF0000020000000ull);
    p = PsqLoadValue(f, 1, 0, false);
    CHECK_EQ(B(p.ps0), 0x0ull);
    CHECK_EQ(B(p.ps1), 0x0ull);
}

TEST(QuantizedStores) {
    const double nan = Dbl(0x7FF8000000000000ull);
    struct Case {
        uint32_t fpscr;
        bool interp;
        Pair v;
        uint32_t type, scale;
        bool w;
        uint32_t len;
        uint8_t expect[8];
    };
    const Case cases[] = {
        {kRnNearest, false, {300.0, -5.0}, 4, 0, false, 2, {255, 0}},
        {kRnNearest, false, {nan, 1.7}, 4, 0, false, 2, {255, 1}},  // paired: NaN saturates high
        {kRnNearest, false, {nan, 0.0}, 4, 0, true, 1, {0}},        // single: NaN clamps low
        {kRnNearest, false, {nan, nan}, 6, 0, false, 2, {127, 127}},
        {kRnNearest, false, {nan, nan}, 6, 0, true, 1, {0x80}},
        {kRnNearest, false, {nan, -1e9}, 5, 0, false, 4, {0xFF, 0xFF, 0, 0}},
        {kRnNearest, false, {nan, 0.0}, 5, 0, true, 2, {0, 0}},
        {kRnNearest, false, {nan, 40000.0}, 7, 0, false, 4, {0x7F, 0xFF, 0x7F, 0xFF}},
        {kRnNearest, false, {nan, 0.0}, 7, 0, true, 2, {0x80, 0x00}},
        {kRnNearest, false, {-40000.0, -1.9}, 7, 0, false, 4, {0x80, 0x00, 0xFF, 0xFF}},  // -1 trunc toward zero
        {kRnNearest, false, {1.75, 3.0}, 4, 1, false, 2, {3, 6}},                         // x2: 3.5 -> 3, 6
        {kRnNearest, false, {3.0, 5.0}, 4, 63, false, 2, {1, 2}},                         // scale -1: x0.5
        {kRnNearest, false, {Dbl(kInfN), Dbl(kInfP)}, 6, 0, true, 1, {0x80}},
        {kRnNearest, false, {0x1p-40, 0.0}, 4, 32, false, 2, {0, 0}},
        {kRnNearest, false, {0x1p20, 0.0}, 7, 12, true, 2, {0x7F, 0xFF}},  // 2^32 before saturation
        // Float: CVTSD2SS rounds in current mode, NaN quieted and cut; invalid type 2 writes 0 bytes.
        {kRnNearest, false, {1.0 + 0x1p-30, Dbl(0xFFF0000000000001ull)}, 0, 0, false, 8,
         {0x3F, 0x80, 0x00, 0x00, 0xFF, 0xC0, 0x00, 0x00}},
        {kRnNearest, false, {1.0, 2.0}, 2, 0, false, 0, {}},
        {kRnUp, false, {1.0 + 0x1p-30, 0.0}, 0, 0, true, 4, {0x3F, 0x80, 0x00, 0x01}},
        // Rounding the register to single decides an integer store: 2.9999999999 -> 3 nearest, 2 toward zero.
        {kRnNearest, false, {2.9999999999, 0.0}, 4, 0, true, 1, {3}},
        {kRnZero, false, {2.9999999999, 0.0}, 4, 0, true, 1, {2}},
        // Single denormal stored as float: FTZ under NI, preserved otherwise.
        {kRnNearest | kNi, false, {0x1p-130, 0.0}, 0, 0, true, 4, {0, 0, 0, 0}},
        {kRnNearest, false, {0x1p-130, 0.0}, 0, 0, true, 4, {0x00, 0x08, 0x00, 0x00}},
        // Interpreter variant (rA = 0): truncating float conversion, exp <= 896 flushed, NaN -> 0 for integers.
        {kRnNearest, true, {1.0 + 0x1p-22 + 0x1p-30, 0x1p-130}, 0, 0, false, 8,
         {0x3F, 0x80, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00}},
        {kRnNearest, true, {nan, 300.0}, 6, 0, false, 2, {0, 127}},
        {kRnNearest, true, {-3.7, 0.0}, 5, 0, true, 2, {0, 0}},
    };
    for (const Case& k : cases) {
        FpEnvScope env(k.fpscr);
        uint8_t m[8];
        std::memset(m, 0xCC, sizeof m);
        const uint32_t n = k.interp ? PsqStoreValueInterp(m, k.v, k.type, k.scale, k.w)
                                    : PsqStoreValue(m, k.v, k.type, k.scale, k.w);
        CHECK_EQ(n, k.len);
        for (uint32_t i = 0; i < k.len; ++i) CHECK_EQ(m[i], k.expect[i]);
        for (uint32_t i = k.len; i < 8; ++i) CHECK_EQ(m[i], 0xCCu);
    }
}

// --- Rc forms (Interpreter)

TEST(RecordForms) {
    FpEnvScope env(kRnNearest);
    FpRc r = FAddRc(1.0, 1.0, 0);
    CHECK_EQ(B(r.value), B(2.0));
    CHECK(r.write);
    CHECK_EQ(r.fpscr, 0x4u << 12);  // FPRF +normal, nothing else
    r = FAddRc(Dbl(kInfP), Dbl(kInfN), 0);
    CHECK_EQ(B(r.value), kDefaultNaN);
    CHECK_EQ(r.fpscr, kFX | kVX | kVXISI | (0x11u << 12));
    r = FAddRc(Dbl(kInfP), Dbl(kInfN), kVE);
    CHECK(!r.write);
    CHECK_EQ(r.fpscr, kFX | kFEX | kVX | kVXISI | kVE);  // FPRF untouched without the write
    r = FSubRc(Dbl(0x7FF0000000000001ull), 1.0, kVXSNAN);  // already set: no new FX
    CHECK_EQ(r.fpscr, kVX | kVXSNAN | (0x11u << 12));
    r = FMulRc(0.0, Dbl(kInfP), kFI | kFR);
    CHECK_EQ(r.fpscr, kFX | kVX | kVXIMZ | (0x11u << 12));  // NaN path clears FI/FR
    r = FMulRc(3.0, 1.0 / 3.0, kFI | kFR);
    CHECK_EQ(r.fpscr, 0x4u << 12);  // fmulx clears FI and FR
    r = FDivRc(1.0, 0.0, 0);
    CHECK_EQ(B(r.value), kInfP);
    CHECK_EQ(r.fpscr, kFX | kZX | (0x5u << 12));
    r = FDivRc(-1.0, 0.0, kZE);
    CHECK(!r.write);
    CHECK_EQ(r.fpscr, kFX | kFEX | kZX | kZE);
    r = FDivRc(0.0, 0.0, 0);
    CHECK_EQ(r.fpscr, kFX | kVX | kVXZDZ | (0x11u << 12));
    r = FDivSRc(1.0, 3.0, 0);
    CHECK_EQ(B(r.value), 0x3FD5555560000000ull);
    r = FMaddRc(Dbl(kInfP), 0.0, 1.0, 0);
    CHECK_EQ(r.fpscr, kFX | kVX | kVXIMZ | (0x11u << 12));
    r = FMaddRc(Dbl(kInfP), 1.0, Dbl(kInfN), 0);
    CHECK_EQ(r.fpscr, kFX | kVX | kVXISI | (0x11u << 12));
    r = FNmaddRc(1.0, 2.0, 3.0, 0);
    CHECK_EQ(B(r.value), B(-5.0));
    CHECK_EQ(Fprf(r.fpscr), 0x8u);
    // fmaddsx alone sets FI = (double result != single result), without XX.
    r = FMaddSRc(1.0, 1.0, 0x1p-30, 0);
    CHECK_EQ(r.fpscr, kFI | (0x4u << 12));
    r = FMsubSRc(1.0, 1.0, 0x1p-30, 0);
    CHECK_EQ(r.fpscr, 0x4u << 12);
    // frsp: FI with XX and FX, FR when rounding up in magnitude.
    r = FRspRc(1.0 + 0x1p-30, 0);
    CHECK_EQ(B(r.value), B(1.0));
    CHECK_EQ(r.fpscr, kFX | kXX | kFI | (0x4u << 12));
    r = FRspRc(1.0 + 0x1p-23 + 0x1p-24 + 0x1p-30, kXX);
    CHECK_EQ(r.fpscr, kXX | kFI | kFR | (0x4u << 12));
    r = FRspRc(Dbl(0x7FF0000000000001ull), kVE);
    CHECK(!r.write);
    // The Interpreter's NI flush is before rounding: 2^-126 (1 - 2^-25) -> 0 (Jit64's frsp gives FLT_MIN).
    {
        FpEnvScope ni(kRnNearest | kNi);
        r = FRspRc(Dbl(0x380FFFFFF0000000ull), kNi);
        CHECK_EQ(B(r.value), 0x0ull);
        CHECK_EQ(B(FRsp(Dbl(0x380FFFFFF0000000ull))), 0x3810000000000000ull);
        r = FAddSRc(Dbl(0x380FFFFFF0000000ull), 0.0, kNi);
        CHECK_EQ(B(r.value), 0x0ull);
        CHECK_EQ(Fprf(r.fpscr), 0x2u);
    }
    // fctiw: 0xFFF80001 for a zero from a negative input; FI/FR/XX; VXCVI.
    r = FCtiwRc(-0.0, 0);
    CHECK_EQ(B(r.value), 0xFFF8000100000000ull);
    CHECK_EQ(r.fpscr, 0u);
    r = FCtiwRc(-0.4, 0);
    CHECK_EQ(B(r.value), 0xFFF8000100000000ull);
    CHECK_EQ(r.fpscr, kFX | kXX | kFI);
    r = FCtiwRc(2.5, 0);
    CHECK_EQ(B(r.value), 0xFFF8000000000002ull);
    CHECK_EQ(r.fpscr, kFX | kXX | kFI);
    r = FCtiwRc(3.5, 0);
    CHECK_EQ(r.fpscr, kFX | kXX | kFI | kFR);
    r = FCtiwRc(Dbl(0x7FF0000000000001ull), 0);
    CHECK_EQ(B(r.value), 0xFFF8000080000000ull);
    CHECK_EQ(r.fpscr, kFX | kVX | kVXSNAN | kVXCVI);
    r = FCtiwRc(3e9, kVE);
    CHECK(!r.write);
    {
        FpEnvScope up(kRnUp);
        r = FCtiwRc(2.1, kRnUp);
        CHECK_EQ(B(r.value), 0xFFF8000000000003ull);
    }
    r = FCtiwzRc(-2.9, 0);
    CHECK_EQ(B(r.value), 0xFFF80000FFFFFFFEull);
    // fres / frsqrte: full exception handling.
    r = FResRc(0.0, 0);
    CHECK_EQ(r.fpscr, kFX | kZX | (0x5u << 12));
    r = FResRc(-0.0, kZE);
    CHECK(!r.write);
    r = FRsqrteRc(-1.0, 0);
    CHECK_EQ(B(r.value), 0x7FF8000000000000ull);
    CHECK_EQ(r.fpscr, kFX | kVX | kVXSQRT | (0x11u << 12));
    // Paired: exceptions from both lanes, FPRF from ps0 (ps1 for ps_sum1), always written.
    PsRc p = PsAddRc({1.0, Dbl(kInfP)}, {1.0, Dbl(kInfN)}, 0);
    CHECK_EQ(B(p.value.ps1), kDefaultNaN);
    CHECK_EQ(p.fpscr, kFX | kVX | kVXISI | (0x4u << 12));
    p = PsSum1Rc({1.0, 0.0}, {-0.0, 0.0}, {0.0, 1.0}, 0);
    CHECK_EQ(Fprf(p.fpscr), 0x4u);
    p = PsResRc({Dbl(0x7FF0000000000001ull), 0.0}, 0);
    CHECK_EQ(B(p.value.ps0), 0x7FF8000000000001ull);  // the Interpreter does not round ps_res
    CHECK_EQ(p.fpscr, kFX | kVX | kZX | kVXSNAN | (0x11u << 12));
    p = PsMadds0Rc({2.0, 3.0}, {5.0, 7.0}, {1.0, 1.0}, 0);
    CHECK_EQ(B(p.value.ps1), B(16.0));
}

// The Rc forms compute the non-Rc values wherever the Interpreter and Jit64 agree (no NI corner, no denormal frC,
// nmadds/nmsubs only in the symmetric rounding modes).
TEST(RecordFormsAgreeWithJit) {
    Rng r(poyo_test::Seed() ^ 0x8C);
    for (uint32_t rn = 0; rn < 4; ++rn) {
        FpEnvScope env(rn);
        for (int i = 0; i < 20000; ++i) {
            const double a = AnyDouble(r), b = AnyDouble(r), c = AnyDouble(r);
            const double cn = (Bits(c) & fpi::kExp) ? c : 1.5;  // Force25Bit differs on denormals
            CHECK(SameBits(FAddRc(a, b, rn).value, FAdd(a, b)));
            CHECK(SameBits(FSubSRc(a, b, rn).value, FSubS(a, b)));
            CHECK(SameBits(FMulSRc(a, cn, rn).value, FMulS(a, cn)));
            CHECK(SameBits(FDivRc(a, b, rn).value, FDiv(a, b)));
            CHECK(SameBits(FMsubRc(a, c, b, rn).value, FMsub(a, c, b)));
            // The Interpreter negates nmadds after rounding to single, Jit64 before: equal only where rounding is
            // symmetric (nearest, zero). Its tie correction differs from Jit64's in directed modes too.
            if (rn <= kRnZero) {
                CHECK(SameBits(FNmaddSRc(a, cn, b, rn).value, FNmaddS(a, cn, b), true));
                CHECK(SameBits(FMaddSRc(a, cn, b, rn).value, FMaddS(a, cn, b), true));
            }
            CHECK(SameBits(FRspRc(a, rn).value, FRsp(a)));
            CHECK(SameBits(FRsqrteRc(a, rn).value, FRsqrte(a)));
        }
    }
}
