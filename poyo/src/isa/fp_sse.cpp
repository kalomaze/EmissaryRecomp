// Poyo: x86 SSE arithmetic semantics on both hosts (see fp_internal.h): NaN choice, software FMA, AArch64 FTZ.
#include "base/cpu_features.h"
#include "isa/fp_internal.h"

#if POYO_HOST_X64
#include <xmmintrin.h>

#include <cstdlib>
#endif

namespace poyo::isa::fpi {

double PickNaN2(double first, double second) noexcept {
    if (IsNan(first)) return Quiet(first);
    if (IsNan(second)) return Quiet(second);
    return Dbl(kX86DefaultNaN);
}

double PickNaN3(double first, double second, double third) noexcept {
    if (IsNan(first)) return Quiet(first);
    if (IsNan(second)) return Quiet(second);
    if (IsNan(third)) return Quiet(third);
    return Dbl(kX86DefaultNaN);
}

HostMode CurrentHostMode() noexcept {
#if POYO_HOST_X64
    const uint32_t csr = _mm_getcsr();
    return {(csr >> 13) & 3u, (csr & 0x8000u) != 0};
#else
    uint64_t fpcr;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    static constexpr uint32_t kArmToRc[4] = {kRcNearest, kRcUp, kRcDown, kRcZero};  // RMode: RN, RP, RM, RZ
    return {kArmToRc[(fpcr >> 22) & 3u], t_virtualFtz};
#endif
}

double CvtSsSdBits(uint32_t single) noexcept {
    // Every single is exact as a double; ConvertToDouble is that exact widening on the bits, so a NaN only needs
    // CVTSS2SD's quieting first.
    if ((single & 0x7FFFFFFFu) > 0x7F800000u) single |= 0x00400000u;
    return ConvertToDouble(single);
}

// ---------------------------------------------------------------------------------------------------------------------
// SoftFma: exact a * b + c with one rounding, on 128-bit integers.

namespace {

using u128 = unsigned __int128;

int Clz128(u128 v) noexcept {
    const uint64_t hi = static_cast<uint64_t>(v >> 64);
    if (hi) return __builtin_clzll(hi);
    return 64 + __builtin_clzll(static_cast<uint64_t>(v));
}

// v >> sh rounded per rc for a value of sign `neg` (sh <= 0: exact, the caller knows the result fits).
uint64_t RoundShift(u128 v, int sh, bool neg, uint32_t rc) noexcept {
    u128 q;
    bool round, sticky;
    if (sh <= 0) {
        return static_cast<uint64_t>(v << -sh);
    } else if (sh > 128) {
        q = 0;
        round = false;
        sticky = v != 0;
    } else if (sh == 128) {
        q = 0;
        round = (v >> 127) != 0;
        sticky = (v & ((u128{1} << 127) - 1)) != 0;
    } else {
        q = v >> sh;
        round = ((v >> (sh - 1)) & 1) != 0;
        sticky = (v & ((u128{1} << (sh - 1)) - 1)) != 0;
    }
    bool up = false;
    switch (rc) {
    case kRcNearest: up = round && (sticky || (q & 1)); break;
    case kRcDown: up = neg && (round || sticky); break;
    case kRcUp: up = !neg && (round || sticky); break;
    default: break;
    }
    return static_cast<uint64_t>(q + (up ? 1 : 0));
}

double Overflow(bool neg, uint32_t rc) noexcept {
    const uint64_t sign = neg ? kSign : 0;
    const bool toInf = rc == kRcNearest || (rc == kRcUp && !neg) || (rc == kRcDown && neg);
    return Dbl(sign | (toInf ? kExp : 0x7FEFFFFFFFFFFFFFull));
}

// The double nearest (per rc) to s * 2^e, s != 0, with x86 FTZ when `ftz`.
double RoundToDouble(u128 s, int e, bool neg, uint32_t rc, bool ftz) noexcept {
    const uint64_t sign = neg ? kSign : 0;
    const int msb = 127 - Clz128(s);
    int exp = e + msb;  // the value is in [2^exp, 2^(exp+1))
    // With an unbounded exponent: 53 significant bits.
    uint64_t mant;
    if (msb >= 52) {
        mant = RoundShift(s, msb - 52, neg, rc);
        if (mant >> 53) {
            mant >>= 1;
            ++exp;
        }
    } else {
        mant = static_cast<uint64_t>(s) << (52 - msb);
    }
    if (exp > 1023) return Overflow(neg, rc);
    if (exp >= -1022) return Dbl(sign | (static_cast<uint64_t>(exp + 1023) << 52) | (mant & kFrac));
    // Tiny after rounding: x86 FTZ returns a zero; IEEE rounds again at the denormal grid (weight 2^-1074).
    if (ftz) return Dbl(sign);
    const int sh = -1074 - e;  // > msb - 52 here, so a right shift
    return Dbl(sign | RoundShift(s, sh, neg, rc));  // 2^52 (a carry to the smallest normal) encodes itself
}

struct Unpacked {
    uint64_t mant;  // < 2^53
    int exp;        // value = mant * 2^exp
};

Unpacked Unpack(uint64_t b) noexcept {
    const uint32_t e = static_cast<uint32_t>(b >> 52) & 0x7FFu;
    const uint64_t f = b & kFrac;
    if (e == 0) return {f, -1074};
    return {f | (uint64_t{1} << 52), static_cast<int>(e) - 1075};
}

}  // namespace

double SoftFma(double a, double b, double c, uint32_t rc, bool ftz) noexcept {
    const uint64_t ia = Bits(a), ib = Bits(b), ic = Bits(c);
    const bool negP = ((ia ^ ib) >> 63) != 0;
    const bool negC = (ic >> 63) != 0;
    const bool specialA = (ia & kExp) == kExp, specialB = (ib & kExp) == kExp, specialC = (ic & kExp) == kExp;

    if (specialA || specialB || specialC) {
        if (IsNan(a) || IsNan(b) || IsNan(c)) return PickNaN3(a, b, c);
        const bool zeroA = (ia & ~kSign) == 0, zeroB = (ib & ~kSign) == 0;
        if ((specialA && zeroB) || (specialB && zeroA)) return Dbl(kX86DefaultNaN);  // inf * 0
        if (specialA || specialB) {
            if (specialC && negC != negP) return Dbl(kX86DefaultNaN);  // inf - inf
            return Dbl((negP ? kSign : 0) | kExp);
        }
        return c;  // finite product + infinite addend
    }

    const bool zeroP = (ia & ~kSign) == 0 || (ib & ~kSign) == 0;
    const bool zeroC = (ic & ~kSign) == 0;
    if (zeroP) {
        if (!zeroC) {
            // 0 + c is c, exact; x86 FTZ flushes even an exact denormal result.
            if (ftz && (ic & kExp) == 0) return Dbl(ic & kSign);
            return c;
        }
        if (negP == negC) return Dbl(negP ? kSign : 0);
        return Dbl(rc == kRcDown ? kSign : 0);
    }

    // Product: up to 106 bits, normalized so its top bit is bit 125 (two bits of headroom for the sum's carry).
    const Unpacked ua = Unpack(ia), ub = Unpack(ib);
    u128 p = static_cast<u128>(ua.mant) * ub.mant;
    int pe = ua.exp + ub.exp;
    {
        const int sh = Clz128(p) - 2;
        p <<= sh;
        pe -= sh;
    }
    if (zeroC) return RoundToDouble(p, pe, negP, rc, ftz);

    const Unpacked uc = Unpack(ic);
    u128 q = uc.mant;
    int qe = uc.exp;
    {
        const int sh = Clz128(q) - 2;
        q <<= sh;
        qe -= sh;
    }

    // x: the operand with the larger exponent (both have their top bit at 125), y: the other, aligned to x.
    u128 x = p, y = q;
    int xe = pe, ye = qe;
    bool negX = negP, negY = negC;
    if (qe > pe) {
        x = q;
        y = p;
        xe = qe;
        ye = pe;
        negX = negC;
        negY = negP;
    }
    const int d = xe - ye;
    u128 yt;
    bool sticky;
    if (d >= 128) {
        yt = 0;
        sticky = true;
    } else if (d == 0) {
        yt = y;
        sticky = false;
    } else {
        yt = y >> d;
        sticky = (y & ((u128{1} << d) - 1)) != 0;
    }

    u128 s;
    bool neg = negX;
    if (negX == negY) {
        s = x + yt;
        if (sticky) s |= 1;
    } else if (!sticky && yt > x) {  // only with d == 0
        s = yt - x;
        neg = negY;
    } else {
        // The true difference lies strictly between x - yt - 1 and x - yt when bits of y were shifted out: its floor
        // with a sticky bit. The rounding position is at bit 72 or above whenever d > 0, far from bit 0.
        s = x - yt - (sticky ? 1 : 0);
        if (sticky) s |= 1;
    }
    if (s == 0) return Dbl(rc == kRcDown ? kSign : 0);  // exact cancellation
    return RoundToDouble(s, xe, neg, rc, ftz);
}

// ---------------------------------------------------------------------------------------------------------------------
// SseFma

#if POYO_HOST_X64
namespace {

__attribute__((target("fma"))) double HwFma(double a, double b, double c) noexcept { return __builtin_fma(a, b, c); }

double SoftFmaHost(double a, double b, double c) noexcept {
    const HostMode m = CurrentHostMode();
    return SoftFma(a, b, c, m.rc, m.ftz);
}

using FmaFn = double (*)(double, double, double) noexcept;
// Respects both POYO_CPU_DISABLE=fma3/all (HostCpuFeatures) and POYO_SOFT_FMA=1 (golden digest test override).
FmaFn ChooseFma() noexcept {
    const char* force = std::getenv("POYO_SOFT_FMA");
    if (force && force[0] == '1') return &SoftFmaHost;
    return HostCpuFeatures().fma3 ? &HwFma : &SoftFmaHost;
}

}  // namespace

double SseFma(double a, double b, double c) noexcept {
    static const FmaFn fn = ChooseFma();
    return fn(a, b, c);
}
#else
double SseFma(double a, double b, double c) noexcept {
    double r = __builtin_fma(a, b, c);  // FMADD, FPCR.FZ clear
    if (POYO_UNLIKELY(TinyOrMinNormal(r))) r = FtzFixFma(r, a, b, c);
    return r;
}
#endif

// ---------------------------------------------------------------------------------------------------------------------
// x86 FTZ in software (AArch64; tested on x86-64 against MXCSR.FTZ). With flush-to-zero off the host result r is the
// IEEE result. x86 FTZ replaces it by a zero of the same sign exactly when the result rounded with an unbounded
// exponent is below the smallest normal:
//  - r denormal: always (a finer grid cannot round up past the smallest normal when the denormal grid did not);
//  - |r| the smallest normal: when the exact value was below it and the unbounded rounding stays below it, which only
//    a recomputation with a scaled operand can tell (the scaled result is the unbounded rounding, scaled);
//  - anything else (zeros included: both give the true sign) is unchanged.
// A sum or difference that is tiny is exact (both are multiples of 2^-1074), so it never needs the recomputation.
namespace {
constexpr double kTwo64 = 0x1p64;
POYO_FORCE_INLINE double SignedZero(double r) noexcept { return Dbl(Bits(r) & kSign); }
POYO_FORCE_INLINE bool IsDenormalOrZero(double r) noexcept { return (Bits(r) & kExp) == 0; }
POYO_FORCE_INLINE double Abs(double r) noexcept { return Dbl(Bits(r) & ~kSign); }
}  // namespace

double FtzAfterAdd(double r) noexcept { return IsDenormalOrZero(r) ? SignedZero(r) : r; }

double FtzAfterMul(double r, double a, double b) noexcept {
    if (IsDenormalOrZero(r)) return SignedZero(r);
    // |a * b| ~ 2^-1022: the smaller factor is below 2^-510, so scaling it by 2^64 is exact and stays finite.
    const bool aSmaller = (Bits(a) & ~kSign) <= (Bits(b) & ~kSign);
    const double s = aSmaller ? (a * kTwo64) * b : a * (b * kTwo64);
    return Abs(s) < 0x1p-958 ? SignedZero(r) : r;
}

double FtzAfterDiv(double r, double a, double b) noexcept {
    if (IsDenormalOrZero(r)) return SignedZero(r);
    // |a / b| ~ 2^-1022 means |a| <= 4, so a * 2^64 is exact and finite.
    const double s = (a * kTwo64) / b;
    return Abs(s) < 0x1p-958 ? SignedZero(r) : r;
}

double FtzAfterFma(double r, double a, double b, double c) noexcept {
    if (IsDenormalOrZero(r)) return SignedZero(r);
    // A result ~ 2^-1022 from |c| >= 2^960 would need a*b ~ -c, whose exact sum is a multiple of 2^856 or zero: c is
    // small, c * 2^64 exact. The smaller factor is below 2^512 for the same reason. Software FMA: this also runs on
    // x86-64 without FMA3 (tests), and it is exact in every environment.
    const bool aSmaller = (Bits(a) & ~kSign) <= (Bits(b) & ~kSign);
    const HostMode m = CurrentHostMode();
    const double s = aSmaller ? SoftFma(a * kTwo64, b, c * kTwo64, m.rc, false)
                              : SoftFma(a, b * kTwo64, c * kTwo64, m.rc, false);
    return Abs(s) < 0x1p-958 ? SignedZero(r) : r;
}

float FtzAfterCvt(float r, double x) noexcept {
    if ((BitsF(r) & 0x7F800000u) == 0) return Flt(BitsF(r) & kSignF);
    // |x| ~ 2^-126 is a normal double: scaling is exact, and the scaled single rounding is the unbounded one.
    const float s = static_cast<float>(x * kTwo64);
    return (BitsF(s) & ~kSignF) < 0x20800000u /* 2^-62 */ ? Flt(BitsF(r) & kSignF) : r;
}

}  // namespace poyo::isa::fpi
