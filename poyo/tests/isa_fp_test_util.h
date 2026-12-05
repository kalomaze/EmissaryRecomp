// Shared helpers of the isa/fp tests: a deterministic integer-only input generator (so every host sees the same
// inputs) and the host-environment switch.
#pragma once

#include "harness.h"
#include "isa/fp_internal.h"
#include "isa/fpenv.h"

#include <cstdint>

namespace fptest {

using poyo::isa::fpi::Bits;
using poyo::isa::fpi::BitsF;
using poyo::isa::fpi::Dbl;
using poyo::isa::fpi::Flt;

// FPSCR RN encoding: 0 nearest, 1 zero, 2 +inf, 3 -inf; NI is bit 2.
constexpr uint32_t kRnNearest = 0, kRnZero = 1, kRnUp = 2, kRnDown = 3, kNi = 4;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t Next() {  // splitmix64
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t Below(uint32_t n) { return static_cast<uint32_t>(Next() % n); }
};

// A double with the given unbiased exponent (normal range) and random sign and fraction.
inline double WithExp(Rng& r, int exp) {
    const uint64_t frac = r.Next() & 0x000FFFFFFFFFFFFFull;
    const uint64_t sign = r.Next() & 0x8000000000000000ull;
    if (exp < -1022) {  // denormal: shift the significand down
        const int sh = -1022 - exp;
        const uint64_t m = sh >= 53 ? 1 : ((frac | (1ull << 52)) >> sh);
        return Dbl(sign | m);
    }
    if (exp > 1023) exp = 1023;
    return Dbl(sign | (static_cast<uint64_t>(exp + 1023) << 52) | frac);
}

// A single-precision value (as a double) with a random exponent in [lo, hi].
inline double SingleWithExp(Rng& r, int lo, int hi) {
    const int e = lo + static_cast<int>(r.Below(static_cast<uint32_t>(hi - lo + 1)));
    const uint64_t frac = (r.Next() & 0x007FFFFFull) << 29;
    return Dbl((r.Next() & 0x8000000000000000ull) | (static_cast<uint64_t>(e + 1023) << 52) | frac);
}

// Special values every op is tried with.
inline constexpr uint64_t kSpecials[] = {
    0x0000000000000000ull, 0x8000000000000000ull,  // +-0
    0x0000000000000001ull, 0x8000000000000001ull,  // +-smallest denormal
    0x000FFFFFFFFFFFFFull, 0x800FFFFFFFFFFFFFull,  // +-largest denormal
    0x0010000000000000ull, 0x8010000000000000ull,  // +-smallest normal
    0x0010000000000001ull, 0x3FF0000000000000ull, 0xBFF0000000000000ull, 0x3FF0000000000001ull,
    0x3FEFFFFFFFFFFFFFull, 0x4000000000000000ull, 0x3FE0000000000000ull, 0xC008000000000000ull,
    0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull,  // +-max
    0x7FF0000000000000ull, 0xFFF0000000000000ull,  // +-inf
    0x7FF8000000000000ull, 0xFFF8000000000000ull,  // QNaNs
    0x7FF8000000000001ull, 0x7FFC0000DEADBEEFull, 0xFFF80000F0000000ull, 0x7FFFFFFFFFFFFFFFull,
    0x7FF0000000000001ull, 0x7FF4000000000000ull, 0xFFF0000020000000ull, 0x7FF0000004000000ull,  // SNaNs
    0x7FF00000F8000000ull, 0x7FF7FFFFFFFFFFFFull,
    0x3810000000000000ull, 0xB810000000000000ull,  // +-FLT_MIN
    0x380FFFFFE0000000ull, 0x380FFFFFF0000000ull, 0x380FFFFFF0000001ull, 0x380FFFFFFFFFFFFFull,  // just below FLT_MIN
    0x36A0000000000000ull, 0xB6A0000000000000ull,  // +-smallest single denormal
    0x3690000000000000ull, 0x3698000000000000ull,  // half / 0.75 of it
    0x47EFFFFFE0000000ull, 0xC7EFFFFFE0000000ull,  // +-FLT_MAX
    0x47EFFFFFF0000000ull, 0x47EFFFFFEFFFFFFFull, 0x47F0000000000000ull,  // FLT_MAX ties / 2^128
    0x3FF0000010000000ull, 0x3FF0000030000000ull, 0x3FF000000FFFFFFFull, 0x3FF0000010000001ull,  // single ties
    0x41DFFFFFFFC00000ull, 0x41DFFFFFFFE00000ull, 0xC1E0000000000000ull, 0xC1E0000000100000ull,  // 2^31 edges
    0x41E0000000000000ull, 0x4330000000000000ull, 0xC330000000000001ull, 0x3FE0000000000001ull,
    0x4004000000000000ull, 0xBFE8000000000000ull, 0x406FE00000000000ull, 0x40EFFFE000000000ull,  // 2.5 -0.75 255 65535
    0x4060000000000000ull, 0xC060200000000000ull, 0x40DFFFC000000000ull, 0xC0E0000000000000ull,  // 128 -129 32767 -32768
};
inline constexpr int kNumSpecials = static_cast<int>(sizeof(kSpecials) / sizeof(kSpecials[0]));

// A varied double: specials, random bits, singles, moderate values, tiny/huge exponents.
inline double AnyDouble(Rng& r) {
    switch (r.Below(10)) {
    case 0: return Dbl(kSpecials[r.Below(kNumSpecials)]);
    case 1: return Dbl(r.Next());
    case 2: return SingleWithExp(r, -126, 127);
    case 3: return SingleWithExp(r, -20, 20);
    case 4: return WithExp(r, static_cast<int>(r.Below(41)) - 20);
    case 5: return WithExp(r, static_cast<int>(r.Below(200)) - 1100);  // denormals and the bottom
    case 6: return WithExp(r, static_cast<int>(r.Below(60)) - 160);   // around the single denormal range
    case 7: return WithExp(r, static_cast<int>(r.Below(40)) + 985);   // near overflow
    case 8: return poyo::isa::ConvertToDouble(static_cast<uint32_t>(r.Next()));  // any single, NaNs included
    default: return WithExp(r, static_cast<int>(r.Below(2047)) - 1023);
    }
}

// Operand triples that stress an FMA: random, specials, cancellation, tiny and near-overflow results.
inline void FmaInputs(Rng& r, double& a, double& b, double& c) {
    switch (r.Below(8)) {
    case 0:
        a = AnyDouble(r);
        b = AnyDouble(r);
        c = AnyDouble(r);
        break;
    case 1: {  // cancellation: c ~ -(a*b)
        a = WithExp(r, static_cast<int>(r.Below(200)) - 100);
        b = WithExp(r, static_cast<int>(r.Below(200)) - 100);
        const double p = a * b;
        c = -Dbl(Bits(p) + (r.Next() % 9) - 4);
        break;
    }
    case 2: {  // results around 2^-1022
        const int ea = static_cast<int>(r.Below(1000)) - 1000;
        a = WithExp(r, ea);
        b = WithExp(r, -1022 - ea + static_cast<int>(r.Below(5)) - 2);
        c = r.Below(2) ? 0.0 : WithExp(r, -1022 - static_cast<int>(r.Below(60)));
        break;
    }
    case 3: {  // singles (the madd use)
        a = SingleWithExp(r, -30, 30);
        b = SingleWithExp(r, -30, 30);
        c = SingleWithExp(r, -60, 60);
        break;
    }
    case 4: {  // near overflow
        a = WithExp(r, 500 + static_cast<int>(r.Below(30)));
        b = WithExp(r, 500 + static_cast<int>(r.Below(30)));
        c = WithExp(r, 1000 + static_cast<int>(r.Below(24)));
        break;
    }
    case 5: {  // addend far below / above the product
        a = WithExp(r, static_cast<int>(r.Below(40)) - 20);
        b = WithExp(r, static_cast<int>(r.Below(40)) - 20);
        c = WithExp(r, static_cast<int>(r.Below(400)) - 200);
        break;
    }
    case 6: {  // exact products of short significands, halfway cases
        a = Dbl((Bits(1.0) + ((r.Next() & 0xFFFF) << 36)) ^ (r.Next() & 0x8000000000000000ull));
        b = Dbl(Bits(1.0) + ((r.Next() & 0xFFFF) << 36));
        c = Dbl(Bits(WithExp(r, static_cast<int>(r.Below(8)) - 60)) & ~0xFFFFFFFull);
        break;
    }
    default: {  // denormal operands
        a = WithExp(r, -1022 - static_cast<int>(r.Below(52)));
        b = WithExp(r, static_cast<int>(r.Below(1100)));
        c = WithExp(r, -1022 - static_cast<int>(r.Below(52)));
        break;
    }
    }
}

// Same bits, or both NaN when `nanAny`.
inline bool SameBits(double x, double y, bool nanAny = false) {
    if (nanAny && poyo::isa::fpi::IsNan(x) && poyo::isa::fpi::IsNan(y)) return true;
    return Bits(x) == Bits(y);
}

}  // namespace fptest
