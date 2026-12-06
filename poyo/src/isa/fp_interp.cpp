// SPDX-License-Identifier: GPL-2.0-or-later
//
// Copyright 2008-2009 Dolphin Emulator Project
//
// Poyo: the record (Rc=1) floating-point forms, which Brawl Online's Jit64 hands to Dolphin's Interpreter
// (FALLBACK_IF(inst.Rc)). A port of Source/Core/Core/PowerPC/Interpreter/Interpreter_FloatingPoint.cpp,
// Interpreter_Paired.cpp and Interpreter_FPUtils.h (NI_add/sub/mul/div/madd_msub, ForceSingle, Force25Bit,
// SetFPException, ConvertToInteger) from the Dolphin Emulator (https://github.com/dolphin-emu/dolphin) as carried by
// brawlonline-test-all/dolphin.
//
// Poyo changes: the FPSCR is a value in and out instead of PowerPCState; host arithmetic is fp_internal.h's x86 SSE
// semantics (the Interpreter is C++ compiled to SSE and runs under the same MXCSR as Jit64: RC, FTZ, no DAZ, so
// ForceDouble is the identity and ForceSingle's static_cast is CVTSD2SS); NaN results follow Poyo's NaN policy
// (fp.h) instead of the Interpreter's PowerPC order and positive generated NaN, nmadd/nmsub negating a NaN too.
#include "isa/fp_internal.h"

namespace poyo::isa {

using namespace fpi;

namespace {

constexpr uint32_t kFX = 1u << 31, kFEX = 1u << 30, kVX = 1u << 29, kZX = 1u << 26, kXX = 1u << 25;
constexpr uint32_t kVXSNAN = 1u << 24, kVXISI = 1u << 23, kVXIDI = 1u << 22, kVXZDZ = 1u << 21, kVXIMZ = 1u << 20;
constexpr uint32_t kVXVC = 1u << 19, kFR = 1u << 18, kFI = 1u << 17, kVXSOFT = 1u << 10, kVXSQRT = 1u << 9;
constexpr uint32_t kVXCVI = 1u << 8, kVE = 1u << 7, kZE = 1u << 4, kNI = 1u << 2;
constexpr uint32_t kVxAny = kVXSNAN | kVXISI | kVXIDI | kVXZDZ | kVXIMZ | kVXVC | kVXSOFT | kVXSQRT | kVXCVI;
constexpr uint32_t kAnyE = 0xF8u;  // VE OE UE ZE XE
constexpr uint32_t kFprfShift = 12, kFprfMask = 0x1Fu << kFprfShift;

// The FPSCR as Interpreter_FPUtils.h updates it.
struct Fpscr {
    uint32_t v;

    void UpdateExceptionSummary() {  // UpdateFPExceptionSummary (VX first: FEX reads the new VX)
        v = (v & ~kVX) | ((v & kVxAny) ? kVX : 0u);
        v = (v & ~kFEX) | ((((v >> 22) & (v & kAnyE)) != 0) ? kFEX : 0u);
    }
    void SetException(uint32_t mask) {  // SetFPException
        if ((v & mask) != mask) v |= kFX;
        v |= mask;
        UpdateExceptionSummary();
    }
    void ClearFIFR() { v &= ~(kFI | kFR); }
    void SetFI(bool fi) {  // SetFI (Interpreter_FloatingPoint.cpp): FI with XX
        if (fi) SetException(kXX);
        v = (v & ~kFI) | (fi ? kFI : 0u);
    }
    void SetFR(bool fr) { v = (v & ~kFR) | (fr ? kFR : 0u); }
    void SetFIBit(bool fi) { v = (v & ~kFI) | (fi ? kFI : 0u); }
    void SetFprf(uint32_t cls) { v = (v & ~kFprfMask) | (cls << kFprfShift); }
    bool Ve() const { return (v & kVE) != 0; }
    bool Ze() const { return (v & kZE) != 0; }
    bool Ni() const { return (v & kNI) != 0; }
};

// FPResult: the value and the last exception flag SetException recorded.
struct NiResult {
    double value;
    uint32_t exception;
    bool NoInvalid() const { return (exception & kVxAny) == 0; }
};

void SetResultException(Fpscr& f, NiResult& r, uint32_t flag) {
    r.exception = flag;
    f.SetException(flag);
}

NiResult NiMul(Fpscr& f, double a, double b) {
    NiResult r{SseMul(a, b), 0};
    if (IsNan(r.value)) {
        if (IsSnan(a) || IsSnan(b)) SetResultException(f, r, kVXSNAN);
        f.ClearFIFR();
        if (!IsNan(a) && !IsNan(b)) SetResultException(f, r, kVXIMZ);
        r.value = PickNaN2(a, b);
    }
    return r;
}

NiResult NiDiv(Fpscr& f, double a, double b) {
    NiResult r{SseDiv(a, b), 0};
    if (IsInf(r.value)) {
        if (b == 0.0) SetResultException(f, r, kZX);
    } else if (IsNan(r.value)) {
        if (IsSnan(a) || IsSnan(b)) SetResultException(f, r, kVXSNAN);
        f.ClearFIFR();
        if (!IsNan(a) && !IsNan(b)) {
            if (b == 0.0)
                SetResultException(f, r, kVXZDZ);
            else if (IsInf(a) && IsInf(b))
                SetResultException(f, r, kVXIDI);
        }
        r.value = PickNaN2(a, b);
    }
    return r;
}

NiResult NiAddSub(Fpscr& f, double a, double b, bool sub) {
    NiResult r{sub ? SseSub(a, b) : SseAdd(a, b), 0};
    if (IsNan(r.value)) {
        if (IsSnan(a) || IsSnan(b)) SetResultException(f, r, kVXSNAN);
        f.ClearFIFR();
        if (!IsNan(a) && !IsNan(b)) SetResultException(f, r, kVXISI);
        r.value = PickNaN2(a, b);
        return r;
    }
    if (IsInf(a) || IsInf(b)) f.ClearFIFR();
    return r;
}

// Interpreter_FPUtils.h Force25Bit: like Jit64's, but a denormal is normalized first (rounded at the bit 25 places
// below its leading one).
double Force25BitInterp(double d) {
    uint64_t integral = Bits(d);
    const uint64_t exponent = integral & kExp;
    const uint64_t fraction = integral & kFrac;
    if (exponent == 0 && fraction != 0) {
        int64_t keepMask = static_cast<int64_t>(0xFFFFFFFFF8000000ull);
        uint64_t round = 0x8000000;
        const uint32_t shift = static_cast<uint32_t>(__builtin_clzll(fraction)) - (63 - 52);
        keepMask >>= shift;
        round >>= shift;
        integral = (integral & static_cast<uint64_t>(keepMask)) + (integral & round);
    } else {
        integral = (integral & 0xFFFFFFFFF8000000ull) + (integral & 0x8000000ull);
    }
    return Dbl(integral);
}

// NI_madd_msub<sub, single>.
NiResult NiMadd(Fpscr& f, double a, double c, double b, bool sub, bool single) {
    NiResult r{0.0, 0};
    const double bSign = sub ? Neg(b) : b;
    const double cUsed = single ? Force25BitInterp(c) : c;
    r.value = SseFma(a, cUsed, bSign);
    if (single) {
        const uint64_t resultBits = Bits(r.value);
        if ((resultBits & 0x1FFFFFFFull) == 0x10000000ull) {
            // Moller's 2Sum with a * c_round as the first term, signs arranged as the Interpreter does.
            const double aPrime = SseSub(bSign, r.value);
            const double bPrime = SseAdd(r.value, aPrime);
            const double deltaA = SseFma(a, cUsed, aPrime);
            const double deltaB = SseSub(bSign, bPrime);
            const double error = SseAdd(deltaA, deltaB);
            if (error != 0.0) {  // true for a NaN error too
                r.value = ((error > 0.0) == (r.value > 0.0)) ? Dbl(resultBits + 1) : Dbl(resultBits - 1);
            }
        }
    }
    if (IsNan(r.value)) {
        if (IsSnan(a) || IsSnan(b) || IsSnan(c)) SetResultException(f, r, kVXSNAN);
        f.ClearFIFR();
        if (!IsNan(a) && !IsNan(b) && !IsNan(c)) SetResultException(f, r, IsNan(SseMul(a, c)) ? kVXIMZ : kVXISI);
        r.value = PickNaN3(a, cUsed, b);
        return r;
    }
    if (IsInf(a) || IsInf(b) || IsInf(c)) f.ClearFIFR();
    return r;
}

// ForceSingle: under NI, anything below the smallest normal single *before* rounding is a signed zero (unlike
// CVTSD2SS's FTZ, which looks after rounding); otherwise static_cast<float> (CVTSD2SS, NaN quieted and cut).
uint32_t ForceSingleBits(const Fpscr& f, double value) {
    if (f.Ni() && (Bits(value) & ~kSign) < 0x3810000000000000ull) return static_cast<uint32_t>((Bits(value) & kSign) >> 32);
    return CvtSdSsBits(value);
}

double SingleAsDouble(uint32_t s) { return ConvertToDouble(s); }  // CVTSS2SD of a quiet NaN or a number: exact

POYO_FORCE_INLINE double NegNan(double v, bool neg) { return neg ? Neg(v) : v; }

// --- scalar helpers following each Interpreter function's write and FPRF rules
FpRc DoubleArith(Fpscr f, NiResult r) {
    const bool write = !f.Ve() || r.NoInvalid();
    if (write) f.SetFprf(ClassifyDouble(r.value));
    return {r.value, f.v, write};
}

FpRc SingleArith(Fpscr f, NiResult r) {
    const bool write = !f.Ve() || r.NoInvalid();
    double value = 0.0;
    if (write) {
        const uint32_t s = ForceSingleBits(f, r.value);
        value = SingleAsDouble(s);
        f.SetFprf(ClassifyFloat(Flt(s)));
    }
    return {value, f.v, write};
}

FpRc Madd(double a, double c, double b, uint32_t fpscr, bool sub, bool neg, bool single) {
    Fpscr f{fpscr};
    NiResult r = NiMadd(f, a, c, b, sub, single);
    const bool write = !f.Ve() || r.NoInvalid();
    if (!write) return {0.0, f.v, false};
    if (!single) {
        const double v = NegNan(r.value, neg);
        f.SetFprf(ClassifyDouble(v));
        return {v, f.v, true};
    }
    uint32_t s = ForceSingleBits(f, r.value);
    if (neg) s ^= 0x80000000u;
    if (!sub && !neg) {
        // fmaddsx alone: FI = (product.value != result), FR = 0 (no XX).
        f.SetFIBit(!(r.value == static_cast<double>(Flt(s))));
        f.SetFR(false);
    }
    f.SetFprf(ClassifyFloat(Flt(s)));
    return {SingleAsDouble(s), f.v, true};
}

// --- paired helpers: both lanes written, FPRF from one lane (ps0, or ps1 for ps_sum1), VE ignored.
struct Lanes {
    uint32_t s0, s1;
};

PsRc PairResult(Fpscr f, Lanes l, bool fprfFromPs1 = false) {
    f.SetFprf(ClassifyFloat(Flt(fprfFromPs1 ? l.s1 : l.s0)));
    return {{SingleAsDouble(l.s0), SingleAsDouble(l.s1)}, f.v};
}

uint32_t MaddLane(Fpscr& f, double a, double c, double b, bool sub, bool neg) {
    uint32_t s = ForceSingleBits(f, NiMadd(f, a, c, b, sub, true).value);
    return neg ? s ^ 0x80000000u : s;
}

PsRc PairMadd(Pair a, double c0, double c1, Pair b, uint32_t fpscr, bool sub, bool neg) {
    Fpscr f{fpscr};
    const uint32_t s0 = MaddLane(f, a.ps0, c0, b.ps0, sub, neg);
    const uint32_t s1 = MaddLane(f, a.ps1, c1, b.ps1, sub, neg);
    return PairResult(f, {s0, s1});
}

// --- ConvertToInteger (fctiwx, fctiwzx)
double TruncBits(double x) {  // std::trunc on the bits
    const uint64_t b = Bits(x);
    const int e = static_cast<int>((b >> 52) & 0x7FF) - 1023;
    if (e >= 52) return x;  // integral, infinite or NaN
    if (e < 0) return Dbl(b & kSign);
    return Dbl(b & ~(kFrac >> e));
}

FpRc ConvertToInteger(double b, uint32_t fpscr, uint32_t rn) {
    Fpscr f{fpscr};
    double rounded;
    switch (rn) {
    case 0: {  // RoundToIntegerMode: (b + 2^52) - 2^52, signed like b, in the host's (nearest) mode
        const double c = Dbl(Bits(0x1p52) | (Bits(b) & kSign));
        rounded = SseSub(SseAdd(b, c), c);
        break;
    }
    case 1: rounded = TruncBits(b); break;
    case 2: {
        const double t = TruncBits(b);
        rounded = b > t ? t + 1.0 : t;  // std::ceil
        break;
    }
    default: {
        const double t = TruncBits(b);
        rounded = b < t ? t - 1.0 : t;  // std::floor
        break;
    }
    }

    uint32_t value;
    bool exception = false;
    if (IsNan(b)) {
        if (IsSnan(b)) f.SetException(kVXSNAN);
        value = 0x80000000u;
        f.SetException(kVXCVI);
        exception = true;
    } else if (rounded >= 2147483648.0) {
        value = 0x7fffffffu;
        f.SetException(kVXCVI);
        exception = true;
    } else if (rounded < -2147483648.0) {
        value = 0x80000000u;
        f.SetException(kVXCVI);
        exception = true;
    } else {
        const int32_t signedValue = static_cast<int32_t>(rounded);
        value = static_cast<uint32_t>(signedValue);
        const double di = static_cast<double>(signedValue);
        if (di == b) {
            f.ClearFIFR();
        } else {
            f.SetFI(true);
            f.SetFR((Bits(di) & ~kSign) > (Bits(b) & ~kSign));  // fabs(di) > fabs(b), both finite
        }
    }
    if (exception) f.ClearFIFR();
    const bool write = !exception || !f.Ve();
    uint64_t result = 0xfff8000000000000ull | value;
    if (value == 0 && (Bits(b) & kSign)) result |= 0x100000000ull;  // FPRF not affected
    return {Dbl(result), f.v, write};
}

}  // namespace

// --- scalar double: faddx, fsubx, fmulx (FI = FR = 0), fdivx (ZE / VE), fmaddx family
FpRc FAddRc(double a, double b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const NiResult r = NiAddSub(f, a, b, false);
    return DoubleArith(f, r);
}
FpRc FSubRc(double a, double b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const NiResult r = NiAddSub(f, a, b, true);
    return DoubleArith(f, r);
}
FpRc FMulRc(double a, double c, uint32_t fpscr) {
    Fpscr f{fpscr};
    const NiResult r = NiMul(f, a, c);
    if (f.Ve() && !r.NoInvalid()) return {0.0, f.v, false};
    f.ClearFIFR();
    f.SetFprf(ClassifyDouble(r.value));
    return {r.value, f.v, true};
}
FpRc FDivRc(double a, double b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const NiResult r = NiDiv(f, a, b);
    const bool write = (!f.Ze() || r.exception != kZX) && (!f.Ve() || r.NoInvalid());
    if (write) f.SetFprf(ClassifyDouble(r.value));
    return {r.value, f.v, write};
}
FpRc FMaddRc(double a, double c, double b, uint32_t fpscr) { return Madd(a, c, b, fpscr, false, false, false); }
FpRc FMsubRc(double a, double c, double b, uint32_t fpscr) { return Madd(a, c, b, fpscr, true, false, false); }
FpRc FNmaddRc(double a, double c, double b, uint32_t fpscr) { return Madd(a, c, b, fpscr, false, true, false); }
FpRc FNmsubRc(double a, double c, double b, uint32_t fpscr) { return Madd(a, c, b, fpscr, true, true, false); }

// --- scalar single: faddsx, fsubsx, fmulsx (Force25Bit, FI = FR = 0), fdivsx, fmaddsx family (ForceSingle)
FpRc FAddSRc(double a, double b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const NiResult r = NiAddSub(f, a, b, false);
    return SingleArith(f, r);
}
FpRc FSubSRc(double a, double b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const NiResult r = NiAddSub(f, a, b, true);
    return SingleArith(f, r);
}
FpRc FMulSRc(double a, double c, uint32_t fpscr) {
    Fpscr f{fpscr};
    const NiResult r = NiMul(f, a, Force25BitInterp(c));
    if (f.Ve() && !r.NoInvalid()) return {0.0, f.v, false};
    const uint32_t s = ForceSingleBits(f, r.value);
    f.ClearFIFR();
    f.SetFprf(ClassifyFloat(Flt(s)));
    return {SingleAsDouble(s), f.v, true};
}
FpRc FDivSRc(double a, double b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const NiResult r = NiDiv(f, a, b);
    const bool write = (!f.Ze() || r.exception != kZX) && (!f.Ve() || r.NoInvalid());
    if (!write) return {0.0, f.v, false};
    const uint32_t s = ForceSingleBits(f, r.value);
    f.SetFprf(ClassifyFloat(Flt(s)));
    return {SingleAsDouble(s), f.v, true};
}
FpRc FMaddSRc(double a, double c, double b, uint32_t fpscr) { return Madd(a, c, b, fpscr, false, false, true); }
FpRc FMsubSRc(double a, double c, double b, uint32_t fpscr) { return Madd(a, c, b, fpscr, true, false, true); }
FpRc FNmaddSRc(double a, double c, double b, uint32_t fpscr) { return Madd(a, c, b, fpscr, false, true, true); }
FpRc FNmsubSRc(double a, double c, double b, uint32_t fpscr) { return Madd(a, c, b, fpscr, true, true, true); }

// --- frspx
FpRc FRspRc(double b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const uint32_t rounded = ForceSingleBits(f, b);
    const double rd = SingleAsDouble(rounded);
    if (IsNan(b)) {
        const bool snan = IsSnan(b);
        if (snan) f.SetException(kVXSNAN);
        const bool write = !snan || !f.Ve();
        if (write) f.SetFprf(ClassifyFloat(Flt(rounded)));
        f.ClearFIFR();
        return {rd, f.v, write};
    }
    f.SetFI(!(b == rd));
    f.SetFR((Bits(rd) & ~kSign) > (Bits(b) & ~kSign));  // fabs(rounded) > fabs(b); infinities compare as bits too
    f.SetFprf(ClassifyFloat(Flt(rounded)));
    return {rd, f.v, true};
}

// --- fresx (Fill: the double result in both lanes, not rounded)
FpRc FResRc(double b, uint32_t fpscr) {
    Fpscr f{fpscr};
    bool write = true;
    if (b == 0.0) {
        f.SetException(kZX);
        f.ClearFIFR();
        write = !f.Ze();
    } else if (IsSnan(b)) {
        f.SetException(kVXSNAN);
        f.ClearFIFR();
        write = !f.Ve();
    } else if (IsNan(b) || IsInf(b)) {
        f.ClearFIFR();
    }
    const double v = FRes(b);
    if (write) f.SetFprf(ClassifyFloat(Flt(CvtSdSsBits(v))));
    return {v, f.v, write};
}

// --- frsqrtex
FpRc FRsqrteRc(double b, uint32_t fpscr) {
    Fpscr f{fpscr};
    bool write = true;
    if (b < 0.0) {
        f.SetException(kVXSQRT);
        f.ClearFIFR();
        write = !f.Ve();
    } else if (b == 0.0) {
        f.SetException(kZX);
        f.ClearFIFR();
        write = !f.Ze();
    } else if (IsSnan(b)) {
        f.SetException(kVXSNAN);
        f.ClearFIFR();
        write = !f.Ve();
    } else if (IsNan(b) || IsInf(b)) {
        f.ClearFIFR();
    }
    const double v = FRsqrte(b);
    if (write) f.SetFprf(ClassifyDouble(v));
    return {v, f.v, write};
}

FpRc FCtiwRc(double b, uint32_t fpscr) { return ConvertToInteger(b, fpscr, fpscr & 3u); }
FpRc FCtiwzRc(double b, uint32_t fpscr) { return ConvertToInteger(b, fpscr, 1u); }

// --- paired (Interpreter_Paired.cpp)
PsRc PsAddRc(Pair a, Pair b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const uint32_t s0 = ForceSingleBits(f, NiAddSub(f, a.ps0, b.ps0, false).value);
    const uint32_t s1 = ForceSingleBits(f, NiAddSub(f, a.ps1, b.ps1, false).value);
    return PairResult(f, {s0, s1});
}
PsRc PsSubRc(Pair a, Pair b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const uint32_t s0 = ForceSingleBits(f, NiAddSub(f, a.ps0, b.ps0, true).value);
    const uint32_t s1 = ForceSingleBits(f, NiAddSub(f, a.ps1, b.ps1, true).value);
    return PairResult(f, {s0, s1});
}
PsRc PsMulRc(Pair a, Pair c, uint32_t fpscr) {
    Fpscr f{fpscr};
    const double c0 = Force25BitInterp(c.ps0), c1 = Force25BitInterp(c.ps1);
    const uint32_t s0 = ForceSingleBits(f, NiMul(f, a.ps0, c0).value);
    const uint32_t s1 = ForceSingleBits(f, NiMul(f, a.ps1, c1).value);
    return PairResult(f, {s0, s1});
}
PsRc PsDivRc(Pair a, Pair b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const uint32_t s0 = ForceSingleBits(f, NiDiv(f, a.ps0, b.ps0).value);
    const uint32_t s1 = ForceSingleBits(f, NiDiv(f, a.ps1, b.ps1).value);
    return PairResult(f, {s0, s1});
}
PsRc PsMaddRc(Pair a, Pair c, Pair b, uint32_t fpscr) { return PairMadd(a, c.ps0, c.ps1, b, fpscr, false, false); }
PsRc PsMsubRc(Pair a, Pair c, Pair b, uint32_t fpscr) { return PairMadd(a, c.ps0, c.ps1, b, fpscr, true, false); }
PsRc PsNmaddRc(Pair a, Pair c, Pair b, uint32_t fpscr) { return PairMadd(a, c.ps0, c.ps1, b, fpscr, false, true); }
PsRc PsNmsubRc(Pair a, Pair c, Pair b, uint32_t fpscr) { return PairMadd(a, c.ps0, c.ps1, b, fpscr, true, true); }
PsRc PsMadds0Rc(Pair a, Pair c, Pair b, uint32_t fpscr) { return PairMadd(a, c.ps0, c.ps0, b, fpscr, false, false); }
PsRc PsMadds1Rc(Pair a, Pair c, Pair b, uint32_t fpscr) { return PairMadd(a, c.ps1, c.ps1, b, fpscr, false, false); }
PsRc PsMuls0Rc(Pair a, Pair c, uint32_t fpscr) {
    Fpscr f{fpscr};
    const double c0 = Force25BitInterp(c.ps0);
    const uint32_t s0 = ForceSingleBits(f, NiMul(f, a.ps0, c0).value);
    const uint32_t s1 = ForceSingleBits(f, NiMul(f, a.ps1, c0).value);
    return PairResult(f, {s0, s1});
}
PsRc PsMuls1Rc(Pair a, Pair c, uint32_t fpscr) {
    Fpscr f{fpscr};
    const double c1 = Force25BitInterp(c.ps1);
    const uint32_t s0 = ForceSingleBits(f, NiMul(f, a.ps0, c1).value);
    const uint32_t s1 = ForceSingleBits(f, NiMul(f, a.ps1, c1).value);
    return PairResult(f, {s0, s1});
}
PsRc PsSum0Rc(Pair a, Pair c, Pair b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const uint32_t s0 = ForceSingleBits(f, NiAddSub(f, a.ps0, b.ps1, false).value);
    const uint32_t s1 = ForceSingleBits(f, c.ps1);
    return PairResult(f, {s0, s1});
}
PsRc PsSum1Rc(Pair a, Pair c, Pair b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const uint32_t s0 = ForceSingleBits(f, c.ps0);
    const uint32_t s1 = ForceSingleBits(f, NiAddSub(f, a.ps0, b.ps1, false).value);
    return PairResult(f, {s0, s1}, true);
}
PsRc PsResRc(Pair b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const double x = b.ps0, y = b.ps1;
    if (x == 0.0 || y == 0.0) {
        f.SetException(kZX);
        f.ClearFIFR();
    }
    if (IsNan(x) || IsInf(x) || IsNan(y) || IsInf(y)) f.ClearFIFR();
    if (IsSnan(x) || IsSnan(y)) f.SetException(kVXSNAN);
    const double ps0 = FRes(x), ps1 = FRes(y);  // SetBoth(double, double): not rounded
    f.SetFprf(ClassifyFloat(Flt(CvtSdSsBits(ps0))));
    return {{ps0, ps1}, f.v};
}
PsRc PsRsqrteRc(Pair b, uint32_t fpscr) {
    Fpscr f{fpscr};
    const double x = b.ps0, y = b.ps1;
    if (x == 0.0 || y == 0.0) {
        f.SetException(kZX);
        f.ClearFIFR();
    }
    if (x < 0.0 || y < 0.0) {
        f.SetException(kVXSQRT);
        f.ClearFIFR();
    }
    if (IsNan(x) || IsInf(x) || IsNan(y) || IsInf(y)) f.ClearFIFR();
    if (IsSnan(x) || IsSnan(y)) f.SetException(kVXSNAN);
    const uint32_t s0 = ForceSingleBits(f, FRsqrte(x));
    const uint32_t s1 = ForceSingleBits(f, FRsqrte(y));
    return PairResult(f, {s0, s1});
}

}  // namespace poyo::isa
