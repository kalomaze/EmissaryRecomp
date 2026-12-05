// isa/fp: the software pieces that stand in for x86 hardware, checked against it. On x86-64, SoftFma against VFMADD
// and the software FTZ (used on AArch64) against MXCSR.FTZ; on AArch64, the FMADD + software-FTZ path against SoftFma.
#include "isa_fp_test_util.h"

#if POYO_HOST_X64
#include <cpuid.h>
#include <xmmintrin.h>
#endif

using namespace fptest;
namespace fpi = poyo::isa::fpi;

namespace {

uint32_t RnToRc(uint32_t rn) {
    static constexpr uint32_t k[4] = {fpi::kRcNearest, fpi::kRcZero, fpi::kRcUp, fpi::kRcDown};
    return k[rn];
}

#if POYO_HOST_X64
bool HasFma3() {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
    if (!(c & (1u << 12)) || !(c & (1u << 27)) || !(c & (1u << 28))) return false;
    uint32_t lo, hi;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (lo & 6u) == 6u;
}
__attribute__((target("fma"), noinline)) double HwFma(double a, double b, double c) { return __builtin_fma(a, b, c); }
__attribute__((noinline)) double HwMul(double a, double b) { return a * b; }
__attribute__((noinline)) double HwDiv(double a, double b) { return a / b; }
__attribute__((noinline)) double HwAdd(double a, double b) { return a + b; }
__attribute__((noinline)) float HwCvt(double a) { return static_cast<float>(a); }
#endif

}  // namespace

TEST(SoftFmaDirected) {
    // (1 + 2^-52)(1 - 2^-52) + 0 = 1 - 2^-104: nearest -> 1, down/zero -> 1 - 2^-53.
    const double a = Dbl(0x3FF0000000000001ull), b = Dbl(0x3FEFFFFFFFFFFFFEull);
    CHECK_EQ(Bits(fpi::SoftFma(a, b, 0.0, fpi::kRcNearest, false)), 0x3FF0000000000000ull);
    CHECK_EQ(Bits(fpi::SoftFma(a, b, 0.0, fpi::kRcDown, false)), 0x3FEFFFFFFFFFFFFFull);
    CHECK_EQ(Bits(fpi::SoftFma(a, b, 0.0, fpi::kRcZero, false)), 0x3FEFFFFFFFFFFFFFull);
    CHECK_EQ(Bits(fpi::SoftFma(a, b, 0.0, fpi::kRcUp, false)), 0x3FF0000000000000ull);
    // Fused: 3 * (1/3) - 1 is the rounding error of 1/3, not 0.
    const double third = 1.0 / 3.0;
    CHECK_EQ(Bits(fpi::SoftFma(3.0, third, -1.0, fpi::kRcNearest, false)), 0xBC90000000000000ull);
    // Exact cancellation: +0, or -0 rounding down.
    CHECK_EQ(Bits(fpi::SoftFma(2.0, 3.0, -6.0, fpi::kRcNearest, false)), 0x0ull);
    CHECK_EQ(Bits(fpi::SoftFma(2.0, 3.0, -6.0, fpi::kRcDown, false)), 0x8000000000000000ull);
    // Zero product plus zero: same signs keep it, else +0 (-0 rounding down).
    CHECK_EQ(Bits(fpi::SoftFma(-0.0, 1.0, -0.0, fpi::kRcNearest, false)), 0x8000000000000000ull);
    CHECK_EQ(Bits(fpi::SoftFma(-0.0, 1.0, 0.0, fpi::kRcNearest, false)), 0x0ull);
    CHECK_EQ(Bits(fpi::SoftFma(-0.0, 1.0, 0.0, fpi::kRcDown, false)), 0x8000000000000000ull);
    // Specials.
    CHECK(fpi::IsNan(fpi::SoftFma(Dbl(0x7FF0000000000000ull), 0.0, 1.0, fpi::kRcNearest, false)));
    CHECK(fpi::IsNan(fpi::SoftFma(Dbl(0x7FF0000000000000ull), 1.0, Dbl(0xFFF0000000000000ull), 0, false)));
    CHECK_EQ(Bits(fpi::SoftFma(1e300, 1e300, Dbl(0xFFF0000000000000ull), 0, false)), 0xFFF0000000000000ull);
    // Overflow per mode.
    CHECK_EQ(Bits(fpi::SoftFma(1e300, 1e300, 0.0, fpi::kRcNearest, false)), 0x7FF0000000000000ull);
    CHECK_EQ(Bits(fpi::SoftFma(1e300, 1e300, 0.0, fpi::kRcZero, false)), 0x7FEFFFFFFFFFFFFFull);
    CHECK_EQ(Bits(fpi::SoftFma(-1e300, 1e300, 0.0, fpi::kRcUp, false)), 0xFFEFFFFFFFFFFFFFull);
    CHECK_EQ(Bits(fpi::SoftFma(-1e300, 1e300, 0.0, fpi::kRcDown, false)), 0xFFF0000000000000ull);
    // FTZ after rounding: 2^-1022 (1 - 2^-104) rounds (unbounded) to 2^-1022 in nearest: kept; flushed rounding down.
    const double m = Dbl(0x0010000000000000ull);
    CHECK_EQ(Bits(fpi::SoftFma(a * m, b, 0.0, fpi::kRcNearest, true)), 0x0010000000000000ull);
    CHECK_EQ(Bits(fpi::SoftFma(a * m, b, 0.0, fpi::kRcDown, true)), 0x0ull);
    CHECK_EQ(Bits(fpi::SoftFma(a * m, b, 0.0, fpi::kRcDown, false)), 0x000FFFFFFFFFFFFFull);
    // An exact denormal sum is flushed too.
    CHECK_EQ(Bits(fpi::SoftFma(0.0, 1.0, Dbl(0x8000000000000005ull), 0, true)), 0x8000000000000000ull);
    CHECK_EQ(Bits(fpi::SoftFma(0.0, 1.0, Dbl(0x8000000000000005ull), 0, false)), 0x8000000000000005ull);
}

#if POYO_HOST_X64
TEST(SoftFmaMatchesVfmadd) {
    if (!HasFma3()) {
        std::fprintf(stderr, "  (no FMA3 on this CPU: skipped)\n");
        return;
    }
    Rng r(poyo_test::Seed() ^ 0x5F3A);
    const uint32_t saved = _mm_getcsr();
    int fails = 0;
    for (int i = 0; i < 300000 && fails < 20; ++i) {
        double a, b, c;
        FmaInputs(r, a, b, c);
        for (uint32_t rn = 0; rn < 4; ++rn) {
            for (int ftz = 0; ftz < 2; ++ftz) {
                _mm_setcsr(0x1F80u | (RnToRc(rn) << 13) | (ftz ? 0x8000u : 0u));
                const double hw = HwFma(a, b, c);
                _mm_setcsr(saved);
                const double sw = fpi::SoftFma(a, b, c, RnToRc(rn), ftz != 0);
                if (!SameBits(hw, sw, true)) {
                    ++fails;
                    CHECK_MSG(false, "fma(%016llx, %016llx, %016llx) rn %u ftz %d: hw %016llx soft %016llx",
                              (unsigned long long)Bits(a), (unsigned long long)Bits(b), (unsigned long long)Bits(c), rn,
                              ftz, (unsigned long long)Bits(hw), (unsigned long long)Bits(sw));
                }
            }
        }
    }
}

// The software FTZ AArch64 uses, against MXCSR.FTZ: the FTZ-off result passed through FtzAfter* equals the FTZ-on one.
TEST(SoftwareFtzMatchesMxcsr) {
    Rng r(poyo_test::Seed() ^ 0xF72);
    const uint32_t saved = _mm_getcsr();
    const bool fma3 = HasFma3();
    int fails = 0;
    auto check = [&](const char* op, double a, double b, double hwFtz, double fixed) {
        if (!SameBits(hwFtz, fixed, true) && fails++ < 20)
            CHECK_MSG(false, "%s(%016llx, %016llx): hw %016llx soft %016llx", op, (unsigned long long)Bits(a),
                      (unsigned long long)Bits(b), (unsigned long long)Bits(hwFtz), (unsigned long long)Bits(fixed));
    };
    for (int i = 0; i < 200000; ++i) {
        // Products / quotients / sums landing near 2^-1022, and doubles near 2^-126 for the conversion.
        const int ea = static_cast<int>(r.Below(1060)) - 1040;
        const double a = r.Below(8) ? WithExp(r, ea) : AnyDouble(r);
        const double b = r.Below(8) ? WithExp(r, -1022 - ea + static_cast<int>(r.Below(3)) - 1) : AnyDouble(r);
        const double d = r.Below(8) ? WithExp(r, ea + 1022 + static_cast<int>(r.Below(3)) - 1) : AnyDouble(r);
        const double s = r.Below(2) ? Dbl(Bits(WithExp(r, -1022 + static_cast<int>(r.Below(3)))) ^ 0) : AnyDouble(r);
        const double x = r.Below(4) ? WithExp(r, -126 - static_cast<int>(r.Below(30))) : AnyDouble(r);
        const double c = r.Below(2) ? 0.0 : WithExp(r, -1022 - static_cast<int>(r.Below(4)));
        for (uint32_t rn = 0; rn < 4; ++rn) {
            const uint32_t on = 0x1F80u | (RnToRc(rn) << 13) | 0x8000u, off = 0x1F80u | (RnToRc(rn) << 13);
            _mm_setcsr(on);
            const double hm = HwMul(a, b), hd = HwDiv(a, d), ha = HwAdd(s, -Dbl(Bits(s) ^ 0x0000000000000003ull));
            const float hc = HwCvt(x);
            const double hf = fma3 ? HwFma(a, b, c) : 0.0;
            _mm_setcsr(off);
            double m = HwMul(a, b), q = HwDiv(a, d), sum = HwAdd(s, -Dbl(Bits(s) ^ 0x3ull));
            float cv = HwCvt(x);
            double f = fma3 ? HwFma(a, b, c) : 0.0;
            if (fpi::TinyOrMinNormal(m)) m = fpi::FtzAfterMul(m, a, b);
            if (fpi::TinyOrMinNormal(q)) q = fpi::FtzAfterDiv(q, a, d);
            if (fpi::TinyOrMinNormal(sum)) sum = fpi::FtzAfterAdd(sum);
            if (fpi::TinyOrMinNormalF(cv)) cv = fpi::FtzAfterCvt(cv, x);
            if (fma3 && fpi::TinyOrMinNormal(f)) f = fpi::FtzAfterFma(f, a, b, c);
            _mm_setcsr(saved);
            check("mul", a, b, hm, m);
            check("div", a, d, hd, q);
            check("add", s, s, ha, sum);
            check("cvt", x, 0, static_cast<double>(hc), static_cast<double>(cv));
            if (fma3) check("fma", a, b, hf, f);
        }
    }
}
#endif

#if POYO_HOST_A64
// FMADD with FZ clear plus the software FTZ, against the integer reference, in every mode with NI on and off.
TEST(SseFmaMatchesSoftFma) {
    Rng r(poyo_test::Seed() ^ 0xA64);
    int fails = 0;
    for (int i = 0; i < 60000 && fails < 20; ++i) {
        double a, b, c;
        FmaInputs(r, a, b, c);
        for (uint32_t fpscr = 0; fpscr < 8; ++fpscr) {
            double hw;
            {
                poyo::isa::FpEnvScope env(fpscr);
                hw = fpi::SseFma(a, b, c);
            }
            const double sw = fpi::SoftFma(a, b, c, RnToRc(fpscr & 3), (fpscr & 4) != 0);
            if (!SameBits(hw, sw, true)) {
                ++fails;
                CHECK_MSG(false, "fma(%016llx, %016llx, %016llx) fpscr %u: host %016llx soft %016llx",
                          (unsigned long long)Bits(a), (unsigned long long)Bits(b), (unsigned long long)Bits(c), fpscr,
                          (unsigned long long)Bits(hw), (unsigned long long)Bits(sw));
            }
        }
    }
}
#endif
