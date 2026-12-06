// Poyo: building blocks of isa/fp.h, internal to src/isa (and its tests).
//
// The ground truth runs on x86-64: Brawl Online's Jit64 emits SSE scalar/packed instructions and Dolphin's Interpreter
// is C++ compiled to the same instructions, both under the MXCSR that Common::FPU::SetSIMDMode / Jit64::UpdateMXCSR
// derive from FPSCR (Source/Core/Common/x64FPURoundMode.cpp, Jit_SystemRegisters.cpp s_fpscr_to_mxcsr):
//   RC from FPSCR[RN], FTZ from FPSCR[NI], *no* DAZ, every exception masked.
// So "the x86 SSE result" is the IEEE result in the current rounding mode, except that with FTZ a result that is tiny
// *after* rounding (rounded with an unbounded exponent, the result is below the smallest normal) becomes a zero of
// the same sign, whether exact or not (measured on x86-64; tests/isa_fp_tests.cpp FtzIsAfterRounding).
// Denormal *inputs* are used as they are (no DAZ).
//
// The Sse* functions below give exactly that value for every non-NaN result on both hosts (a NaN result is some NaN;
// the callers apply Poyo's NaN policy, fp.h):
//   x86-64:  the plain C++ operation, which compiles to the SSE instruction, under the host MXCSR (fpenv.h). FMA uses
//            VFMADD when CPUID has FMA3 and SoftFma otherwise (baseline -march=x86-64 has no FMA3, and libm's fma
//            ignores MXCSR.FTZ in software: Dolphin's madd_one comment, Jit_FloatingPoint.cpp).
//   AArch64: the plain operation with FPCR.FZ clear (fpenv.cpp keeps it clear and holds NI in a thread-local), then a
//            never-taken check of the result's exponent and a cold fix-up that applies x86's FTZ in software when NI
//            is set. AArch64's own FZ would differ twice: it flushes denormal inputs, and it decides tininess before
//            rounding (a product just below 2^-1022 that rounds up to it is kept by x86 FTZ, flushed by FZ).
#pragma once

// The functions here run under the guest's rounding mode: keep the compiler from folding or moving FP operations as
// if the mode were round-to-nearest.
#pragma STDC FENV_ACCESS ON

#include "base/base.h"
#include "isa/fp.h"

#include <cstdint>

namespace poyo::isa::fpi {

// --- bit helpers
inline constexpr uint64_t kSign = 0x8000000000000000ull;
inline constexpr uint64_t kExp = 0x7FF0000000000000ull;
inline constexpr uint64_t kFrac = 0x000FFFFFFFFFFFFFull;
inline constexpr uint64_t kQuiet = 0x0008000000000000ull;
inline constexpr uint64_t kMinNormal = 0x0010000000000000ull;
inline constexpr uint64_t kX86DefaultNaN = 0xFFF8000000000000ull;  // what SSE generates (inf - inf, 0 * inf, 0 / 0)
inline constexpr uint32_t kSignF = 0x80000000u;
inline constexpr uint32_t kMinNormalF = 0x00800000u;

POYO_FORCE_INLINE uint64_t Bits(double d) noexcept { return BitCast<uint64_t>(d); }
POYO_FORCE_INLINE double Dbl(uint64_t b) noexcept { return BitCast<double>(b); }
POYO_FORCE_INLINE uint32_t BitsF(float f) noexcept { return BitCast<uint32_t>(f); }
POYO_FORCE_INLINE float Flt(uint32_t b) noexcept { return BitCast<float>(b); }
POYO_FORCE_INLINE bool IsNan(double d) noexcept { return (Bits(d) & ~kSign) > kExp; }
POYO_FORCE_INLINE bool IsSnan(double d) noexcept { return IsNan(d) && (Bits(d) & kQuiet) == 0; }
POYO_FORCE_INLINE bool IsInf(double d) noexcept { return (Bits(d) & ~kSign) == kExp; }
POYO_FORCE_INLINE double Quiet(double d) noexcept { return Dbl(Bits(d) | kQuiet); }
POYO_FORCE_INLINE double Neg(double d) noexcept { return Dbl(Bits(d) ^ kSign); }

// --- Poyo's NaN policy (fp.h): the x86 SSE choice with the guest operands in architectural order.
POYO_COLD double PickNaN2(double first, double second) noexcept;
POYO_COLD double PickNaN3(double first, double second, double third) noexcept;

// --- the host environment, as x86 MXCSR means it. rc: 0 nearest, 1 down (-inf), 2 up (+inf), 3 zero.
inline constexpr uint32_t kRcNearest = 0, kRcDown = 1, kRcUp = 2, kRcZero = 3;
struct HostMode {
    uint32_t rc;
    bool ftz;
};
HostMode CurrentHostMode() noexcept;

// x86 FTZ applied to an IEEE result r computed with flush-to-zero off, for the r that TinyOrMinNormal flags (the only
// results FTZ can change): a zero of r's sign when the result rounded with an unbounded exponent is tiny, else r.
// Compiled on every host (x86-64 tests them against MXCSR.FTZ); AArch64 uses them under the virtual FZ.
POYO_FORCE_INLINE bool TinyOrMinNormal(double r) noexcept { return ((Bits(r) & ~kSign) - 1) < kMinNormal; }
POYO_FORCE_INLINE bool TinyOrMinNormalF(float r) noexcept { return ((BitsF(r) & ~kSignF) - 1) < kMinNormalF; }
double FtzAfterAdd(double r) noexcept;  // add / sub: a tiny sum is exact, so only denormals change
double FtzAfterMul(double r, double a, double b) noexcept;
double FtzAfterDiv(double r, double a, double b) noexcept;
double FtzAfterFma(double r, double a, double b, double c) noexcept;
float FtzAfterCvt(float r, double x) noexcept;

#if POYO_HOST_A64
extern thread_local bool t_virtualFtz;  // FPSCR[NI] while FPCR.FZ stays clear (fpenv.cpp)
POYO_COLD inline double FtzFixAdd(double r) noexcept { return t_virtualFtz ? FtzAfterAdd(r) : r; }
POYO_COLD inline double FtzFixMul(double r, double a, double b) noexcept { return t_virtualFtz ? FtzAfterMul(r, a, b) : r; }
POYO_COLD inline double FtzFixDiv(double r, double a, double b) noexcept { return t_virtualFtz ? FtzAfterDiv(r, a, b) : r; }
POYO_COLD inline double FtzFixFma(double r, double a, double b, double c) noexcept {
    return t_virtualFtz ? FtzAfterFma(r, a, b, c) : r;
}
POYO_COLD inline float FtzFixCvt(float r, double x) noexcept { return t_virtualFtz ? FtzAfterCvt(r, x) : r; }
#endif

// Correctly rounded a * b + c in rounding mode `rc`, with x86 FTZ semantics when `ftz` (tininess after rounding, no
// DAZ). A NaN result is some NaN. Integer arithmetic only, so it gives the same bits on every host and in every FP
// environment; the x86-64 fallback when CPUID has no FMA3, and the reference the hardware paths are tested against.
double SoftFma(double a, double b, double c, uint32_t rc, bool ftz) noexcept;

// a * b + c fused, x86 VFMADD semantics under the host environment.
double SseFma(double a, double b, double c) noexcept;

// --- x86 SSE scalar semantics under the host environment (non-NaN results exact on both hosts).
POYO_FORCE_INLINE double SseAdd(double a, double b) noexcept {  // ADDSD
    double r = a + b;
#if POYO_HOST_A64
    if (POYO_UNLIKELY(TinyOrMinNormal(r))) r = FtzFixAdd(r);
#endif
    return r;
}
POYO_FORCE_INLINE double SseSub(double a, double b) noexcept {  // SUBSD
    double r = a - b;
#if POYO_HOST_A64
    if (POYO_UNLIKELY(TinyOrMinNormal(r))) r = FtzFixAdd(r);
#endif
    return r;
}
POYO_FORCE_INLINE double SseMul(double a, double b) noexcept {  // MULSD
    double r = a * b;
#if POYO_HOST_A64
    if (POYO_UNLIKELY(TinyOrMinNormal(r))) r = FtzFixMul(r, a, b);
#endif
    return r;
}
POYO_FORCE_INLINE double SseDiv(double a, double b) noexcept {  // DIVSD
    double r = a / b;
#if POYO_HOST_A64
    if (POYO_UNLIKELY(TinyOrMinNormal(r))) r = FtzFixDiv(r, a, b);
#endif
    return r;
}
// CVTSD2SS (a non-NaN result exact; a NaN result: see CvtSdSsBits).
POYO_FORCE_INLINE float SseCvtSdSs(double x) noexcept {
    float r = static_cast<float>(x);
#if POYO_HOST_A64
    if (POYO_UNLIKELY(TinyOrMinNormalF(r))) r = FtzFixCvt(r, x);
#endif
    return r;
}
// CVTSD2SS with x86's NaN conversion made explicit: a NaN keeps its sign and the top 22 fraction bits, quieted.
POYO_FORCE_INLINE uint32_t CvtSdSsBits(double x) noexcept {
    const uint64_t b = Bits(x);
    if (POYO_UNLIKELY((b & ~kSign) > kExp))
        return static_cast<uint32_t>((b >> 32) & kSignF) | 0x7FC00000u | static_cast<uint32_t>((b & kFrac) >> 29);
    return BitsF(SseCvtSdSs(x));
}
// CVTSS2SD with x86's NaN conversion explicit (a signaling NaN is quieted); every other single is exact.
double CvtSsSdBits(uint32_t single) noexcept;
// MULSS: the product of two singles is exact in double, so one CVTSD2SS rounding of it is MULSS's rounding,
// overflow and FTZ included.
POYO_FORCE_INLINE float SseMulSs(float a, float b) noexcept {
    return SseCvtSdSs(static_cast<double>(a) * static_cast<double>(b));
}

// FinalizeSingleResult with accurateSinglePrecision (Jit_FloatingPoint.cpp): CVTSD2SS then CVTSS2SD.
POYO_FORCE_INLINE double ToSingle(double x) noexcept {
    const uint64_t b = Bits(x);
    if (POYO_UNLIKELY((b & ~kSign) > kExp)) return Dbl((b | kQuiet) & ~uint64_t{0x1FFFFFFF});
    return static_cast<double>(SseCvtSdSs(x));
}

// Jit64's Force25BitPrecision (EmuCodeBlock.cpp): frC of a single-precision multiply keeps 25 significant bits,
// rounded half away from zero on the raw bits (denormals and NaNs included, unlike Interpreter's Force25Bit).
POYO_FORCE_INLINE double Force25BitJit(double c) noexcept {
    const uint64_t b = Bits(c);
    return Dbl((b & 0xFFFFFFFFF8000000ull) + (b & 0x8000000ull));
}

}  // namespace poyo::isa::fpi
