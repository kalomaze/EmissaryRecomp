// SPDX-License-Identifier: GPL-2.0-or-later
//
// Copyright 2018 Dolphin Emulator Project
//
// Derived from the Dolphin Emulator (https://github.com/dolphin-emu/dolphin), as carried by Brawl Online
// (brawlonline-test-all/dolphin):
//   * Source/Core/Common/FloatUtils.cpp: the Gekko/Broadway fres and frsqrte estimate tables (fres_expected,
//     frsqrte_expected), ApproximateReciprocal, ApproximateReciprocalSquareRoot, ClassifyDouble, ClassifyFloat.
//   * Source/Core/Core/PowerPC/Interpreter/Interpreter_FPUtils.h: ConvertToDouble, ConvertToSingle,
//     ConvertToSingleFTZ.
// Jit64's asm routines (Source/Core/Core/PowerPC/Jit64Common/Jit64AsmCommon.cpp GenFres, GenFrsqrte,
// GenConvertDoubleToSingle) compute the same bits; their fast paths are inlined copies of these functions.
//
// Poyo changes: integer-only code (no host FP operation, so no FP environment can change a bit), Poyo names.
#include "isa/fp_internal.h"

namespace poyo::isa {

using namespace fpi;

const ApproxTableEntry kFrsqrteTable[32] = {
    {0x1a7e800, -0x568}, {0x17cb800, -0x4f3}, {0x1552800, -0x48d}, {0x130c000, -0x435},
    {0x10f2000, -0x3e7}, {0x0eff000, -0x3a2}, {0x0d2e000, -0x365}, {0x0b7c000, -0x32e},
    {0x09e5000, -0x2fc}, {0x0867000, -0x2d0}, {0x06ff000, -0x2a8}, {0x05ab800, -0x283},
    {0x046a000, -0x261}, {0x0339800, -0x243}, {0x0218800, -0x226}, {0x0105800, -0x20b},
    {0x3ffa000, -0x7a4}, {0x3c29000, -0x700}, {0x38aa000, -0x670}, {0x3572000, -0x5f2},
    {0x3279000, -0x584}, {0x2fb7000, -0x524}, {0x2d26000, -0x4cc}, {0x2ac0000, -0x47e},
    {0x2881000, -0x43a}, {0x2665000, -0x3fa}, {0x2468000, -0x3c2}, {0x2287000, -0x38e},
    {0x20c1000, -0x35e}, {0x1f12000, -0x332}, {0x1d79000, -0x30a}, {0x1bf4000, -0x2e6},
};

const ApproxTableEntry kFresTable[32] = {
    {0x7ff800, 0x3e1}, {0x783800, 0x3a7}, {0x70ea00, 0x371}, {0x6a0800, 0x340}, {0x638800, 0x313},
    {0x5d6200, 0x2ea}, {0x579000, 0x2c4}, {0x520800, 0x2a0}, {0x4cc800, 0x27f}, {0x47ca00, 0x261},
    {0x430800, 0x245}, {0x3e8000, 0x22a}, {0x3a2c00, 0x212}, {0x360800, 0x1fb}, {0x321400, 0x1e5},
    {0x2e4a00, 0x1d1}, {0x2aa800, 0x1be}, {0x272c00, 0x1ac}, {0x23d600, 0x19b}, {0x209e00, 0x18b},
    {0x1d8800, 0x17c}, {0x1a9000, 0x16e}, {0x17ae00, 0x15b}, {0x14f800, 0x15b}, {0x124400, 0x143},
    {0x0fbe00, 0x143}, {0x0d3800, 0x12d}, {0x0ade00, 0x12d}, {0x088400, 0x11a}, {0x065000, 0x11a},
    {0x041c00, 0x108}, {0x020c00, 0x106},
};

namespace {

constexpr uint64_t kFloatMaxAsDouble = 0x47EFFFFFE0000000ull;  // std::numeric_limits<float>::max()
constexpr uint64_t kPositiveQNaN = 0x7FF8000000000000ull;      // std::numeric_limits<double>::quiet_NaN()

}  // namespace

// Common::ApproximateReciprocalSquareRoot (frsqrte, ps_rsqrte).
double FRsqrte(double b) {
    uint64_t integral = Bits(b);
    int64_t mantissa = static_cast<int64_t>(integral & ((1ull << 52) - 1));
    const uint64_t sign = integral & kSign;
    int64_t exponent = static_cast<int64_t>(integral & kExp);

    if (mantissa == 0 && exponent == 0) return Dbl(sign | kExp);  // +-0 -> +-inf
    if (exponent == static_cast<int64_t>(kExp)) {
        if (mantissa == 0) return sign ? Dbl(kPositiveQNaN) : 0.0;  // -inf -> NaN, +inf -> +0
        return Quiet(b);
    }
    if (sign) return Dbl(kPositiveQNaN);  // negative numbers

    if (exponent == 0) {
        // "Normalize" denormal values.
        do {
            exponent -= 1ll << 52;
            mantissa <<= 1;
        } while (!(mantissa & (1ll << 52)));
        mantissa &= (1ll << 52) - 1;
        exponent += 1ll << 52;
    }

    const int64_t exponentLsb = exponent & (1ll << 52);
    exponent = ((0x3FFll << 52) - ((exponent - (0x3FEll << 52)) / 2)) & (0x7FFll << 52);
    integral = sign | static_cast<uint64_t>(exponent);

    const int i = static_cast<int>((exponentLsb | mantissa) >> 37);
    const ApproxTableEntry& entry = kFrsqrteTable[i / 2048];
    integral |= static_cast<uint64_t>(static_cast<int64_t>(entry.base + entry.dec * (i % 2048)) << 26);
    return Dbl(integral);
}

// Common::ApproximateReciprocal (fres, ps_res).
double FRes(double b) {
    uint64_t integral = Bits(b);
    const int64_t mantissa = static_cast<int64_t>(integral & ((1ull << 52) - 1));
    const uint64_t sign = integral & kSign;
    int64_t exponent = static_cast<int64_t>(integral & kExp);

    if (mantissa == 0 && exponent == 0) return Dbl(sign | kExp);  // CopySign(inf, b)
    if (exponent == static_cast<int64_t>(kExp)) {
        if (mantissa == 0) return Dbl(sign);  // CopySign(0.0, b)
        return Quiet(b);
    }
    if (exponent < (895ll << 52)) return Dbl(sign | kFloatMaxAsDouble);  // small inputs
    if (exponent >= (1149ll << 52)) return Dbl(sign);                    // large inputs

    exponent = (0x7FDll << 52) - exponent;
    const int i = static_cast<int>(mantissa >> 37);
    const ApproxTableEntry& entry = kFresTable[i / 1024];
    integral = sign | static_cast<uint64_t>(exponent);
    integral |= static_cast<uint64_t>(static_cast<int64_t>(entry.base - (entry.dec * (i % 1024) + 1) / 2) << 29);
    return Dbl(integral);
}

uint32_t ClassifyDouble(double v) {
    const uint64_t i = Bits(v);
    const uint64_t sign = i & kSign, exp = i & kExp, frac = i & kFrac;
    if (exp > 0 && exp < kExp) return sign ? 0x8u : 0x4u;  // NN / PN
    if (frac) {
        if (exp) return 0x11u;           // QNaN (any NaN)
        return sign ? 0x18u : 0x14u;     // ND / PD
    }
    if (exp) return sign ? 0x9u : 0x5u;  // NINF / PINF
    return sign ? 0x12u : 0x2u;          // NZ / PZ
}

uint32_t ClassifyFloat(float v) {
    const uint32_t i = BitsF(v);
    const uint32_t sign = i & 0x80000000u, exp = i & 0x7F800000u, frac = i & 0x007FFFFFu;
    if (exp > 0 && exp < 0x7F800000u) return sign ? 0x8u : 0x4u;
    if (frac) {
        if (exp) return 0x11u;
        return sign ? 0x18u : 0x14u;
    }
    if (exp) return sign ? 0x9u : 0x5u;
    return sign ? 0x12u : 0x2u;
}

// Interpreter_FPUtils.h ConvertToDouble: the PowerPC manual's widening of a single on the bits.
double ConvertToDouble(uint32_t value) {
    const uint64_t x = value;
    uint64_t exp = (x >> 23) & 0xff;
    uint64_t frac = x & 0x007fffff;
    if (exp > 0 && exp < 255) {  // normal
        const uint64_t y = !(exp >> 7);
        const uint64_t z = y << 61 | y << 60 | y << 59;
        return Dbl(((x & 0xc0000000) << 32) | z | ((x & 0x3fffffff) << 29));
    }
    if (exp == 0 && frac != 0) {  // denormal
        exp = 1023 - 126;
        do {
            frac <<= 1;
            exp -= 1;
        } while ((frac & 0x00800000) == 0);
        return Dbl(((x & 0x80000000) << 32) | (exp << 52) | ((frac & 0x007fffff) << 29));
    }
    // QNaN, SNaN, infinity or zero
    const uint64_t y = exp >> 7;
    const uint64_t z = y << 61 | y << 60 | y << 59;
    return Dbl(((x & 0xc0000000) << 32) | z | ((x & 0x3fffffff) << 29));
}

// Interpreter_FPUtils.h ConvertToSingle (stfs; Jit64's cdts).
uint32_t ConvertToSingle(double value) {
    const uint64_t x = Bits(value);
    const uint32_t exp = static_cast<uint32_t>((x >> 52) & 0x7ff);
    if (exp > 896 || (x & ~kSign) == 0) return static_cast<uint32_t>(((x >> 32) & 0xc0000000) | ((x >> 29) & 0x3fffffff));
    if (exp >= 874) {
        uint32_t t = static_cast<uint32_t>(0x80000000 | ((x & kFrac) >> 21));
        t = t >> (905 - exp);
        t |= static_cast<uint32_t>((x >> 32) & 0x80000000);
        return t;
    }
    // "This is said to be undefined. The code is based on hardware tests."
    return static_cast<uint32_t>(((x >> 32) & 0xc0000000) | ((x >> 29) & 0x3fffffff));
}

// Interpreter_FPUtils.h ConvertToSingleFTZ.
uint32_t ConvertToSingleFtz(double value) {
    const uint64_t x = Bits(value);
    const uint32_t exp = static_cast<uint32_t>((x >> 52) & 0x7ff);
    if (exp > 896 || (x & ~kSign) == 0) return static_cast<uint32_t>(((x >> 32) & 0xc0000000) | ((x >> 29) & 0x3fffffff));
    return static_cast<uint32_t>((x >> 32) & 0x80000000);
}

}  // namespace poyo::isa
