// Poyo: the exact floating-point and paired-single semantics of the Gekko/Broadway, as Brawl Online's Dolphin
// computes them (Jit64 on an FMA3 host with FPRF off and AccurateNaNs off, and Dolphin's Interpreter for what Jit64
// falls back on), with Poyo's NaN policy (DESIGN.md: a NaN result is the x86 SSE result with the guest operands in
// architectural order; fused ops take (a, c, b)). Every function gives the same bits on x86-64 and AArch64.
//
// Precondition: the host floating-point environment matches the guest FPSCR (rounding mode, NI -> flush-to-zero);
// see fpenv.h. These functions are what the IR's FP ops mean (src/ir/ir.h) and what the interpreter executes; compiled
// code calls them or emits code proven equal by tests.
//
// Configuration modelled (Brawl Online dolphin/Source/Core/Core/PowerPC/Jit64, P+ session): Jit64 on a host with
// FMA3 and SSE4.1, jo.accurateSinglePrecision on, m_fprf off, m_accurate_nans off, m_accurate_fmadds on (its
// default), SESSION_USE_FMA following the host (so fused), no FP exceptions (jo.fp_exceptions off). The host MXCSR is
// RC from FPSCR[RN] and FTZ from FPSCR[NI], without DAZ (fp_internal.h). With FPRF off Jit64 leaves FPSCR alone in
// every arithmetic instruction it compiles; the exceptions are fres / frsqrte / ps_res / ps_rsqrte, whose asm routines
// set FX|ZX or FX|VXSQRT (the *Fpscr functions), and the record (Rc=1) forms, which Jit64 never compiles (the *Rc
// functions, Dolphin's Interpreter).
//
// NaN policy, precisely. Brawl Online's Jit64 picks NaN payloads by register allocation (fp_arith's `reversible`
// swaps the x86 operands), so Poyo defines one rule (DESIGN.md "NaN policy"):
//   * An arithmetic result that is NaN (add, sub, mul, div, the fused ops, ps_sum's sum, and the Rc forms of all of
//     them) is: the first operand, in architectural order, that is a NaN, with its quiet bit (bit 51) set; else, when
//     the NaN was generated from non-NaN inputs (inf - inf, 0 * inf, 0 / 0, inf / inf), the x86 default NaN
//     0xFFF8000000000000 (negative). Architectural order: (a, b) for add/sub/div, (a, c) for mul, (a, c, b) for the
//     fused ops (the multiplicands, then the addend; msub's addend b is taken as it is, not negated). The operands
//     are the values the operation consumes: for single-precision multiplies and fused ops, c is the 25-bit-rounded
//     frC (Force25Bit), which can turn a NaN frC into an infinity or a zero and so a non-NaN result, as in Dolphin.
//   * nmadd / nmsub (and ps_nmadd / ps_nmsub) negate the result after rounding, a NaN included (Jit64 XORs the sign
//     whatever the value; Jit_FloatingPoint.cpp fmaddXX).
//   * Rounding to single (every single-precision and paired result, frsp, psq_st float) treats a NaN as CVTSD2SS
//     does: sign kept, quiet bit set, the low 29 fraction bits dropped (bits & ~0x1FFFFFFF, quiet).
//   * Paired-single ops apply all of this per lane.
//   * Everything else is bit-exact Dolphin, NaNs included, because Dolphin is deterministic there: moves and sign ops
//     (fmr, fneg, fabs, fnabs, fsel, ps_mr, ps_neg/abs/nabs, ps_sel, ps_merge) copy bits; fres/frsqrte return
//     Common::ApproximateReciprocal(SquareRoot)'s NaNs (a NaN input quieted; frsqrte of a negative number is
//     0x7FF8000000000000, positive); loads/stores convert as Jit64 does (lfs keeps a signaling NaN, psq_l float
//     quiets it via CVTPS2PD, stfs stores ConvertToSingle's bits, psq_st float rounds via CVTSD2SS).
// The x86-64 hardware would give these bits for the guest-ordered operation; the implementation picks them
// explicitly (a never-taken check) so neither the compiler's operand order nor AArch64's own NaN rules (positive
// default NaN, signaling-first priority) can leak through.
#pragma once

#include <cstdint>

namespace poyo::isa {

// A whole FPR as values: ps0 and ps1, each a double.
struct Pair {
    double ps0;
    double ps1;
};

// --- conversions used by loads and stores
// lfs / lfsx / lfsu / lfsux: the exact widening (Interpreter_FPUtils.h ConvertToDouble; Jit64's
// EmuCodeBlock::ConvertSingleToDouble gives the same bits: CVTSS2SD is exact without DAZ, and it restores a signaling
// NaN's quiet bit). lfs writes the result to ps0 and ps1.
double ConvertToDouble(uint32_t singleBits);
// stfs / stfsx / stfsu / stfsux: Dolphin's bit-exact narrowing (Interpreter_FPUtils.h ConvertToSingle, Jit64's
// CommonAsmRoutines::GenConvertDoubleToSingle "cdts"): bits 63-62 and 58-29, or a denormalizing shift for exponents
// 874..896; no rounding, no quieting. (Jit64's CVTSD2SS shortcut for store-safe single registers gives the same bits.)
uint32_t ConvertToSingle(double value);
// Interpreter_FPUtils.h ConvertToSingleFTZ: ConvertToSingle with everything at or below exponent 896 flushed to a
// signed zero. Only Dolphin's Interpreter uses it (psq_st float with rA = 0, PsqStoreValueInterp); Jit64's psq_st
// rounds with CVTSD2SS instead (PsqStoreValue).
uint32_t ConvertToSingleFtz(double value);

// --- scalar double (results are ps0; the caller keeps ps1: Brawl Online's c5fed4df3, Jit64 keeps ps1 after a
// double-precision result as the interpreter and JitArm64 do)
double FAdd(double a, double b);  // fp_arith ADDSD
double FSub(double a, double b);  // fp_arith SUBSD
double FMul(double a, double c);  // fp_arith MULSD
double FDiv(double a, double b);  // fp_arith DIVSD
double FMadd(double a, double c, double b);   // fmaddXX VFMADD132SD: a*c + b, one rounding
double FMsub(double a, double c, double b);   // fmaddXX VFMSUB132SD: a*c - b, one rounding
double FNmadd(double a, double c, double b);  // -(a*c + b): the rounded result negated (x86 VFNMADD is not used)
double FNmsub(double a, double c, double b);  // -(a*c - b)

// --- scalar single (the result rounded to single, as a double; the caller writes it to ps0 and ps1:
// FinalizeSingleResult's MOVDDUP)
double FAddS(double a, double b);  // round(a + b): the double sum, then CVTSD2SS (two roundings, as Jit64)
double FSubS(double a, double b);
double FMulS(double a, double c);  // round(a * Force25Bit(c))
double FDivS(double a, double b);
// round(EFT(a*c25 + b)): the fused sum s with c25 = Force25Bit(c), then Jit64's even-tie correction (error-free
// transformation, fmadds_eft: when s's low 29 bits are 0x10000000 and the error terms are nonzero and not NaN, s moves
// one ulp towards the exact value) so that rounding s to single rounds once; negated for nmadd/nmsub before rounding.
double FMaddS(double a, double c, double b);
double FMsubS(double a, double c, double b);
double FNmaddS(double a, double c, double b);
double FNmsubS(double a, double c, double b);

// --- other scalar
double FRsp(double b);     // round(b) (CVTSD2SS + CVTSS2SD); written to ps0 and ps1
double FRes(double b);     // Common::ApproximateReciprocal; not rounded again; written to both lanes (MOVDDUP)
// Estimate tables for frsqrte / fres (32 entries each; shared by isa::FRsqrte / FRes and native backends).
struct ApproxTableEntry {
    int32_t base;
    int32_t dec;
};
extern const ApproxTableEntry kFrsqrteTable[32];
extern const ApproxTableEntry kFresTable[32];

double FRsqrte(double b);  // Common::ApproximateReciprocalSquareRoot; double result (ps0, ps1 kept)
double FSel(double a, double c, double b);  // a >= -0.0 (not NaN) ? c : b, bits copied; ps0 (ps1 kept)
double FNeg(double b);                      // sign flipped; ps0 (ps1 kept)
double FAbs(double b);                      // sign cleared; ps0 (ps1 kept)
double FNabs(double b);                     // sign set; ps0 (ps1 kept)
// fctiw / fctiwz: bits 0xFFF80000'iiiiiiii, i the integer word (MINSD against 2^31-1, then CVTPD2DQ in the current
// rounding mode / CVTTPD2DQ truncating; NaN and anything below -2^31 give 0x80000000). Jit64 always writes the upper
// word 0xFFF80000 (the hardware's 0xFFF80001 for -0.0 is a TODO in Jit64; the Interpreter, FCtiwRc, has it). ps0 only.
double FCtiw(double b);
double FCtiwz(double b);
int64_t CmpF(double a, double b);  // crv of fcmpu / fcmpo (FPSCR untouched, as Jit64 with FPRF off): LT GT EQ or SO

// Jit64's asm routines also write FPSCR (Jit64AsmCommon.cpp GenFres / GenFrsqrte), whatever m_fprf says. The FPSCR
// after fres / frsqrte of b: fres(+0.0) (only the bits 0: -0.0 takes the C++ path, which sets nothing) sets FX|ZX
// unless ZX is set; frsqrte(+-0.0) sets FX|ZX unless ZX is set; frsqrte of a negative non-NaN (-inf, -denormal
// included) sets FX|VXSQRT unless VXSQRT is set. VX and FEX are not recomputed (Jit64 just ORs).
uint32_t FResFpscr(double b, uint32_t fpscr);
uint32_t FRsqrteFpscr(double b, uint32_t fpscr);

// --- paired single (both lanes written; each lane is the scalar single semantics on that lane's operands)
Pair PsAdd(Pair a, Pair b);
Pair PsSub(Pair a, Pair b);
Pair PsMul(Pair a, Pair c);  // c rounded with Force25Bit per lane
Pair PsDiv(Pair a, Pair b);
// The fused pair ops: per lane like FMaddS, but the even-tie correction is ps_madd_eft's, which also moves a tie whose
// error term is NaN (CMPPD EQ is false for NaN; only reachable when s is within an ulp of overflowing).
Pair PsMadd(Pair a, Pair c, Pair b);
Pair PsMsub(Pair a, Pair c, Pair b);
Pair PsNmadd(Pair a, Pair c, Pair b);
Pair PsNmsub(Pair a, Pair c, Pair b);
Pair PsMadds0(Pair a, Pair c, Pair b);  // {madd(a0, c0, b0), madd(a1, c0, b1)}
Pair PsMadds1(Pair a, Pair c, Pair b);  // {madd(a0, c1, b0), madd(a1, c1, b1)}
Pair PsMuls0(Pair a, Pair c);           // {a0 * c0, a1 * c0}, c0 rounded with Force25Bit
Pair PsMuls1(Pair a, Pair c);
Pair PsSum0(Pair a, Pair c, Pair b);  // {round(a0 + b1), round(c1)}: Jit64 rounds the copied lane to single too
Pair PsSum1(Pair a, Pair c, Pair b);  // {round(c0), round(a0 + b1)}
Pair PsSel(Pair a, Pair c, Pair b);   // per lane FSel
Pair PsRes(Pair b);                   // per lane FRes, then rounded to single (FinalizeSingleResult)
Pair PsRsqrte(Pair b);                // per lane FRsqrte, then rounded to single
Pair PsNeg(Pair b);
Pair PsAbs(Pair b);
Pair PsNabs(Pair b);
Pair PsMerge00(Pair a, Pair b);  // {a0, b0}
Pair PsMerge01(Pair a, Pair b);  // {a0, b1}
Pair PsMerge10(Pair a, Pair b);  // {a1, b0}
Pair PsMerge11(Pair a, Pair b);  // {a1, b1}
int64_t PsCmp0(Pair a, Pair b);  // CmpF on ps0
int64_t PsCmp1(Pair a, Pair b);  // CmpF on ps1
uint32_t PsResFpscr(Pair b, uint32_t fpscr);     // FResFpscr of ps0, then of ps1
uint32_t PsRsqrteFpscr(Pair b, uint32_t fpscr);  // FRsqrteFpscr of ps0, then of ps1

// --- quantized paired-single memory. `type` and `scale` are a GQR half's fields (type 0 float, 4 u8, 5 u16, 6 s8,
// 7 s16; 1-3 are illegal: Jit64 emits UD2, the Interpreter asserts and reads nothing, giving {0.0, 0.0}, and stores
// nothing: these functions do what the Interpreter does), `w` the instruction's W bit (one value; ps1 = 1.0).
// Scale s means 2^-s on loads and 2^s on stores, s a 6-bit two's complement number (32..63 = -32..-1).
uint32_t PsqLoadSize(uint32_t type, bool w);  // bytes read (0 for types 1-3)
// psq_l as Jit64 executes it (Jit_LoadStorePaired.cpp + GenQuantizedLoad, then CVTPS2PD): integers are exact
// (int * 2^-s); a float pair is widened exactly, a signaling NaN quieted.
Pair PsqLoadValue(const uint8_t* bytes, uint32_t type, uint32_t scale, bool w);  // bytes: big-endian guest bytes
// psq_st as Jit64 executes it: CVTSD2SS / CVTPD2PS of the register (current rounding mode, FTZ, NaN quieted), then
// type 0 stores those singles; integer types multiply by 2^s (MULSS / MULPS) and saturate. W=1 clamps with
// MAXSS/MINSS before CVTTSS2SI (a NaN becomes the type's minimum: 0, -128, 0, -32768); W=0 clamps with MINPS(65535),
// CVTTPS2DQ and the saturating packs (a NaN becomes the maximum: 255, 127, 65535, 32767). Truncation toward zero.
uint32_t PsqStoreValue(uint8_t* bytes, Pair value, uint32_t type, uint32_t scale, bool w);  // returns bytes written
// psq_l / psq_st with rA = 0, which Jit64 hands to the Interpreter (FALLBACK_IF(!a)), Interpreter_LoadStorePaired.cpp:
// a float load is ConvertToDouble (signaling NaN kept); a float store ConvertToSingleFtz (truncation, flush at or
// below exponent 896); an integer store rounds with CVTSD2SS, MULSS and clamps (std::clamp), a NaN storing 0.
Pair PsqLoadValueInterp(const uint8_t* bytes, uint32_t type, uint32_t scale, bool w);
uint32_t PsqStoreValueInterp(uint8_t* bytes, Pair value, uint32_t type, uint32_t scale, bool w);

// --- record (Rc=1) forms. Jit64 compiles none of them (FALLBACK_IF(inst.Rc) in fp_arith, fmaddXX, fsign, fselx, fmrx,
// fctiwx, frspx, frsqrtex, fresx, ps_sum, ps_muls, ps_res, ps_rsqrte, ps_mr, ps_mergeXX), so Dolphin's Interpreter is
// the spec (Interpreter_FloatingPoint.cpp, Interpreter_Paired.cpp, Interpreter_FPUtils.h): its values (its single
// rounding flushes before rounding under NI, its Force25Bit normalizes denormals, its madd tie correction differs in
// the NaN case, fctiw writes 0xFFF80001 for a zero result from a negative input) and its FPSCR updates (exception bits
// with FX, VX and FEX recomputed, FI/FR where it touches them, FPRF always). A NaN result still follows Poyo's NaN
// policy above, so a NaN never depends on Rc. The caller sets CR1 from the returned FPSCR (FX, FEX, VX, OX -> LT, GT,
// EQ, SO: UpdateCR1) and, when `write`, stores the value with the lane rule of the non-Rc function (double: ps0,
// single: both lanes); `write` is false when an enabled exception (VE / ZE) makes the Interpreter skip the store.
// Bit moves (fmr., fneg., fabs., fnabs., fsel., ps_mr., ps_neg., ps_abs., ps_nabs., ps_sel., ps_merge*.) compute
// exactly what the non-Rc functions compute and leave FPSCR alone: they need no Rc function.
struct FpRc {
    double value;
    uint32_t fpscr;
    bool write;
};
struct PsRc {  // paired Rc forms always write both lanes
    Pair value;
    uint32_t fpscr;
};
FpRc FAddRc(double a, double b, uint32_t fpscr);
FpRc FSubRc(double a, double b, uint32_t fpscr);
FpRc FMulRc(double a, double c, uint32_t fpscr);
FpRc FDivRc(double a, double b, uint32_t fpscr);
FpRc FMaddRc(double a, double c, double b, uint32_t fpscr);
FpRc FMsubRc(double a, double c, double b, uint32_t fpscr);
FpRc FNmaddRc(double a, double c, double b, uint32_t fpscr);
FpRc FNmsubRc(double a, double c, double b, uint32_t fpscr);
FpRc FAddSRc(double a, double b, uint32_t fpscr);
FpRc FSubSRc(double a, double b, uint32_t fpscr);
FpRc FMulSRc(double a, double c, uint32_t fpscr);
FpRc FDivSRc(double a, double b, uint32_t fpscr);
FpRc FMaddSRc(double a, double c, double b, uint32_t fpscr);
FpRc FMsubSRc(double a, double c, double b, uint32_t fpscr);
FpRc FNmaddSRc(double a, double c, double b, uint32_t fpscr);
FpRc FNmsubSRc(double a, double c, double b, uint32_t fpscr);
FpRc FRspRc(double b, uint32_t fpscr);
FpRc FResRc(double b, uint32_t fpscr);
FpRc FRsqrteRc(double b, uint32_t fpscr);
FpRc FCtiwRc(double b, uint32_t fpscr);
FpRc FCtiwzRc(double b, uint32_t fpscr);
PsRc PsAddRc(Pair a, Pair b, uint32_t fpscr);
PsRc PsSubRc(Pair a, Pair b, uint32_t fpscr);
PsRc PsMulRc(Pair a, Pair c, uint32_t fpscr);
PsRc PsDivRc(Pair a, Pair b, uint32_t fpscr);
PsRc PsMaddRc(Pair a, Pair c, Pair b, uint32_t fpscr);
PsRc PsMsubRc(Pair a, Pair c, Pair b, uint32_t fpscr);
PsRc PsNmaddRc(Pair a, Pair c, Pair b, uint32_t fpscr);
PsRc PsNmsubRc(Pair a, Pair c, Pair b, uint32_t fpscr);
PsRc PsMadds0Rc(Pair a, Pair c, Pair b, uint32_t fpscr);
PsRc PsMadds1Rc(Pair a, Pair c, Pair b, uint32_t fpscr);
PsRc PsMuls0Rc(Pair a, Pair c, uint32_t fpscr);
PsRc PsMuls1Rc(Pair a, Pair c, uint32_t fpscr);
PsRc PsSum0Rc(Pair a, Pair c, Pair b, uint32_t fpscr);
PsRc PsSum1Rc(Pair a, Pair c, Pair b, uint32_t fpscr);
PsRc PsResRc(Pair b, uint32_t fpscr);
PsRc PsRsqrteRc(Pair b, uint32_t fpscr);

// --- helpers other modules need
double Force25Bit(double c);       // Jit64's Force25BitPrecision on frC (bit pattern rounding, see FMulS)
uint32_t ClassifyDouble(double v);  // FPRF class (Common::ClassifyDouble), for mffs / lazy FPRF
uint32_t ClassifyFloat(float v);    // Common::ClassifyFloat

}  // namespace poyo::isa
