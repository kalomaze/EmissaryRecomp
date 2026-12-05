// Poyo: Jit64's fused multiply-add (Jit_FloatingPoint.cpp Jit64::fmaddXX) for fp.cpp and fp_paired.cpp.
#pragma once

#include "isa/fp_internal.h"

namespace poyo::isa::fpi {

// Double precision (host_fma, not single): VFMADD132SD / VFMSUB132SD, result = c * a +- b with one rounding.
// NaN: (a, c, b) with b as the guest wrote it.
POYO_FORCE_INLINE double MaddDouble(double a, double c, double b, bool sub) noexcept {
    const double r = SseFma(a, c, sub ? Neg(b) : b);
    return POYO_UNLIKELY(IsNan(r)) ? PickNaN3(a, c, b) : r;
}

// The even-tie correction of a single-precision madd's double sum s = a*c25 + bs (bs = b or -b): the far code of
// fmaddXX's error_free_transformation block and CommonAsmRoutines::GenerateFmaddsEft / GeneratePsMaddEft
// (Jit64AsmCommon.cpp). Rounding s to single can only differ from rounding the exact sum when s is an even tie at
// single precision (low 29 bits 0x10000000); then the error of s is recovered (Moller's 2Sum with the FMA for a*c25)
// and s moves one ulp towards the exact sum. Every step is an SSE instruction under the guest MXCSR, so FTZ applies to
// each, as in Dolphin.
POYO_COLD double MaddTie(double s, double a, double c25, double bs, bool packed) noexcept;

POYO_FORCE_INLINE double MaddEft(double s, double a, double c25, double bs, bool packed) noexcept {
    if (POYO_UNLIKELY((Bits(s) & 0x1FFFFFFFull) == 0x10000000ull)) return MaddTie(s, a, c25, bs, packed);
    return s;
}

// The single-precision madd before the final negation and rounding: s = fma(a, Force25Bit(c), +-b) with the tie
// correction, or the policy NaN (a, c25, b). `packed`: ps_madd_eft's rule for a NaN error (see MaddTie).
POYO_FORCE_INLINE double MaddSingle(double a, double c, double b, bool sub, bool packed) noexcept {
    const double c25 = Force25BitJit(c);
    const double bs = sub ? Neg(b) : b;
    const double s = SseFma(a, c25, bs);
    if (POYO_UNLIKELY(IsNan(s))) return PickNaN3(a, c25, b);
    return MaddEft(s, a, c25, bs, packed);
}

}  // namespace poyo::isa::fpi
