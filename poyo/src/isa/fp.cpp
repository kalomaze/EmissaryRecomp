// Poyo: scalar floating-point semantics (fp.h). Ground truth: Brawl Online's Jit64,
// dolphin/Source/Core/Core/PowerPC/Jit64/Jit_FloatingPoint.cpp (cited per function), under the configuration fp.h
// describes; the x86 instructions it emits are modelled by fp_internal.h's Sse* functions.
#include "isa/cr.h"
#include "isa/fp_internal.h"
#include "isa/fp_madd.h"

namespace poyo::isa {

using namespace fpi;

double Force25Bit(double c) { return Force25BitJit(c); }

// --- fp_arith (OPCD 63 / 59, SUBOP5 18 div, 20 sub, 21 add, 25 mul). Double results: FinalizeDoubleResult (MOVSD,
// ps1 kept). Single results: FinalizeSingleResult, CVTSD2SS + CVTSS2SD + MOVDDUP; fmuls rounds frC first
// (round_rhs: Force25BitPrecision unless frC is known single, where it changes nothing).

double FAdd(double a, double b) {
    const double r = SseAdd(a, b);
    return POYO_UNLIKELY(IsNan(r)) ? PickNaN2(a, b) : r;
}

double FSub(double a, double b) {
    const double r = SseSub(a, b);
    return POYO_UNLIKELY(IsNan(r)) ? PickNaN2(a, b) : r;
}

double FMul(double a, double c) {
    const double r = SseMul(a, c);
    return POYO_UNLIKELY(IsNan(r)) ? PickNaN2(a, c) : r;
}

double FDiv(double a, double b) {
    const double r = SseDiv(a, b);
    return POYO_UNLIKELY(IsNan(r)) ? PickNaN2(a, b) : r;
}

double FAddS(double a, double b) { return ToSingle(FAdd(a, b)); }
double FSubS(double a, double b) { return ToSingle(FSub(a, b)); }
double FDivS(double a, double b) { return ToSingle(FDiv(a, b)); }
double FMulS(double a, double c) { return ToSingle(FMul(a, Force25BitJit(c))); }

// --- fmaddXX's tie correction (fp_madd.h): a' = s - bs, b' = s - a', da = c25*a - a' (VFMSUB231SD), -db = b' - bs,
// error = da - (-db). fmadds_eft (scalar) leaves s when UCOMISD finds error == 0 or unordered; ps_madd_eft (packed)
// moves every tie lane whose error is not equal to zero, a NaN error included. The move: +1 to s's bits when error
// and s have the same sign, else -1 (towards the exact sum; s is a tie, so never zero, and the carry stays in the low
// 29 bits).
double fpi::MaddTie(double s, double a, double c25, double bs, bool packed) noexcept {
    const double ap = SseSub(s, bs);
    const double bp = SseSub(s, ap);
    const double da = SseFma(c25, a, Neg(ap));
    const double ndb = SseSub(bp, bs);
    const double err = SseSub(da, ndb);
    const bool move = packed ? !(err == 0.0) : (err != 0.0 && !IsNan(err));
    if (!move) return s;
    const uint64_t sb = Bits(s);
    return Dbl(((Bits(err) ^ sb) >> 63) ? sb - 1 : sb + 1);
}

// --- fmaddXX, double: host_fma, VFMADD132SD / VFMSUB132SD (c * a +- b), then XORPD for the negated forms.
double FMadd(double a, double c, double b) { return MaddDouble(a, c, b, false); }
double FMsub(double a, double c, double b) { return MaddDouble(a, c, b, true); }
double FNmadd(double a, double c, double b) { return Neg(MaddDouble(a, c, b, false)); }
double FNmsub(double a, double c, double b) { return Neg(MaddDouble(a, c, b, true)); }

// --- fmaddXX, single: the error-free-transformation path (single && m_accurate_fmadds), scalar (not packed).
double FMaddS(double a, double c, double b) { return ToSingle(MaddSingle(a, c, b, false, false)); }
double FMsubS(double a, double c, double b) { return ToSingle(MaddSingle(a, c, b, true, false)); }
double FNmaddS(double a, double c, double b) { return ToSingle(Neg(MaddSingle(a, c, b, false, false))); }
double FNmsubS(double a, double c, double b) { return ToSingle(Neg(MaddSingle(a, c, b, true, false))); }

// --- frspx: FinalizeSingleResult(Rd, Rb, packed, duplicate).
double FRsp(double b) { return ToSingle(b); }

// --- fselx: CMPSD(0, a, NLE) selects b where 0 > a or a is NaN, c otherwise; BLENDVPD copies bits.
double FSel(double a, double c, double b) { return a >= -0.0 ? c : b; }

// --- fsign: XORPD / ANDPD / ORPD with the sign mask on ps0.
double FNeg(double b) { return Dbl(Bits(b) ^ kSign); }
double FAbs(double b) { return Dbl(Bits(b) & ~kSign); }
double FNabs(double b) { return Dbl(Bits(b) | kSign); }

// --- fctiwx: MINSD(2^31-1, b) then CVTPD2DQ / CVTTPD2DQ, MOVSD of the low quadword: the integer word under
// 0xFFF80000 (the converted second lane, half_qnan_and_s32_max's -0x80000).
namespace {
constexpr uint64_t kCtiwHigh = 0xFFF8000000000000ull;
constexpr double kTwo52 = 0x1p52;

// MINSD(2^31 - 1, b): the first operand when it is smaller, else the second (b), NaN included.
POYO_FORCE_INLINE double MinS32Max(double b) noexcept { return 2147483647.0 < b ? 2147483647.0 : b; }

POYO_FORCE_INLINE double CtiwResult(int32_t i) noexcept { return Dbl(kCtiwHigh | static_cast<uint32_t>(i)); }
}  // namespace

double FCtiw(double b) {
    const double v = MinS32Max(b);
    if (IsNan(v)) return CtiwResult(INT32_MIN);
    double r = v;
    // Rounding to an integer in the current mode: below 2^52, adding and subtracting 2^52 (signed like v) rounds once
    // at the integer grid; at or above 2^52 every double is an integer.
    if ((Bits(v) & ~kSign) < Bits(kTwo52)) {
        const double c = Dbl(Bits(kTwo52) | (Bits(v) & kSign));
        r = SseSub(SseAdd(v, c), c);
    }
    if (r < -2147483648.0) return CtiwResult(INT32_MIN);  // CVTPD2DQ's "integer indefinite"
    return CtiwResult(static_cast<int32_t>(r));
}

double FCtiwz(double b) {
    const double v = MinS32Max(b);
    if (IsNan(v) || v <= -2147483649.0) return CtiwResult(INT32_MIN);
    return CtiwResult(static_cast<int32_t>(v));  // truncation toward zero, as CVTTPD2DQ
}

// --- FloatCompare: UCOMISD b, a; LT if b > a, unordered SO, GT if b < a, else EQ (Dolphin's output order; with FPRF
// off neither FPCC nor VXSNAN/VXVC is touched).
int64_t CmpF(double a, double b) {
    if (IsNan(a) || IsNan(b)) return kCrvSo;
    if (a < b) return kCrvLt;
    if (a > b) return kCrvGt;
    return kCrvEq;
}

// --- Jit64AsmCommon.cpp GenFres / GenFrsqrte: the FPSCR bits the routines OR in.
namespace {
constexpr uint32_t kFx = 1u << 31, kZx = 1u << 26, kVxsqrt = 1u << 9;
}

uint32_t FResFpscr(double b, uint32_t fpscr) {
    // TEST(64, RSCRATCH, RSCRATCH): only +0.0; -0.0 goes to the C++ routine, which sets nothing.
    if (Bits(b) == 0 && !(fpscr & kZx)) fpscr |= kFx | kZx;
    return fpscr;
}

uint32_t FRsqrteFpscr(double b, uint32_t fpscr) {
    const uint64_t bits = Bits(b);
    if ((bits << 1) == 0) {
        if (!(fpscr & kZx)) fpscr |= kFx | kZx;
    } else if ((bits & kSign) && !IsNan(b)) {  // negative finite or -inf
        if (!(fpscr & kVxsqrt)) fpscr |= kFx | kVxsqrt;
    }
    return fpscr;
}

}  // namespace poyo::isa
