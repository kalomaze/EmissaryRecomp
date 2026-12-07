// Poyo: paired-single semantics (fp.h). Ground truth: Brawl Online's Jit64 — fp_arith and fmaddXX with OPCD 4
// (Jit_FloatingPoint.cpp: packed SSE on both lanes, FinalizeSingleResult's CVTPD2PS + CVTPS2PD), fselx, fsign, and
// Jit_Paired.cpp for ps_sum, ps_muls, ps_merge, ps_res, ps_rsqrte, ps_cmp. Each lane is computed exactly as the scalar
// single-precision instruction, so these are lane-wise compositions of fp_internal.h / fp_madd.h.
#include "isa/fp_internal.h"
#include "isa/fp_madd.h"

namespace poyo::isa {

using namespace fpi;

Pair PsAdd(Pair a, Pair b) { return {FAddS(a.ps0, b.ps0), FAddS(a.ps1, b.ps1)}; }
Pair PsSub(Pair a, Pair b) { return {FSubS(a.ps0, b.ps0), FSubS(a.ps1, b.ps1)}; }
Pair PsMul(Pair a, Pair c) { return {FMulS(a.ps0, c.ps0), FMulS(a.ps1, c.ps1)}; }  // round_rhs per lane
Pair PsDiv(Pair a, Pair b) { return {FDivS(a.ps0, b.ps0), FDivS(a.ps1, b.ps1)}; }

// fmaddXX, packed: VFMADD132PD / VFMSUB132PD, the packed tie test (PSLLQ 35 / PCMPEQQ) and ps_madd_eft, XORPD of
// both signs for the negated forms, then CVTPD2PS.
namespace {
POYO_FORCE_INLINE double Lane(double a, double c, double b, bool sub, bool neg) noexcept {
    const double s = MaddSingle(a, c, b, sub, true);
    return ToSingle(neg ? Neg(s) : s);
}
}  // namespace

Pair PsMadd(Pair a, Pair c, Pair b) { return {Lane(a.ps0, c.ps0, b.ps0, false, false), Lane(a.ps1, c.ps1, b.ps1, false, false)}; }
Pair PsMsub(Pair a, Pair c, Pair b) { return {Lane(a.ps0, c.ps0, b.ps0, true, false), Lane(a.ps1, c.ps1, b.ps1, true, false)}; }
Pair PsNmadd(Pair a, Pair c, Pair b) { return {Lane(a.ps0, c.ps0, b.ps0, false, true), Lane(a.ps1, c.ps1, b.ps1, false, true)}; }
Pair PsNmsub(Pair a, Pair c, Pair b) { return {Lane(a.ps0, c.ps0, b.ps0, true, true), Lane(a.ps1, c.ps1, b.ps1, true, true)}; }
// madds0 / madds1: MOVDDUP / SHUFPD(3) duplicate frC's lane before Force25BitPrecision.
Pair PsMadds0(Pair a, Pair c, Pair b) { return {Lane(a.ps0, c.ps0, b.ps0, false, false), Lane(a.ps1, c.ps0, b.ps1, false, false)}; }
Pair PsMadds1(Pair a, Pair c, Pair b) { return {Lane(a.ps0, c.ps1, b.ps0, false, false), Lane(a.ps1, c.ps1, b.ps1, false, false)}; }

// ps_muls: the duplicated frC lane, Force25BitPrecision, MULPD with a.
Pair PsMuls0(Pair a, Pair c) { return {FMulS(a.ps0, c.ps0), FMulS(a.ps1, c.ps0)}; }
Pair PsMuls1(Pair a, Pair c) { return {FMulS(a.ps0, c.ps1), FMulS(a.ps1, c.ps1)}; }

// ps_sum: MOVDDUP(a) + b = {a0 + b0, a0 + b1}; UNPCKHPD with c (sum0) or MOVSD of c (sum1); then both lanes rounded.
Pair PsSum0(Pair a, Pair c, Pair b) { return {FAddS(a.ps0, b.ps1), ToSingle(c.ps1)}; }
Pair PsSum1(Pair a, Pair c, Pair b) { return {ToSingle(c.ps0), FAddS(a.ps0, b.ps1)}; }

Pair PsSel(Pair a, Pair c, Pair b) { return {FSel(a.ps0, c.ps0, b.ps0), FSel(a.ps1, c.ps1, b.ps1)}; }

// ps_res / ps_rsqrte: the asm routine per lane, then FinalizeSingleResult (packed).
Pair PsRes(Pair b) { return {ToSingle(FRes(b.ps0)), ToSingle(FRes(b.ps1))}; }
Pair PsRsqrte(Pair b) { return {ToSingle(FRsqrte(b.ps0)), ToSingle(FRsqrte(b.ps1))}; }
uint32_t PsResFpscr(Pair b, uint32_t fpscr) { return FResFpscr(b.ps1, FResFpscr(b.ps0, fpscr)); }
uint32_t PsRsqrteFpscr(Pair b, uint32_t fpscr) { return FRsqrteFpscr(b.ps1, FRsqrteFpscr(b.ps0, fpscr)); }

Pair PsNeg(Pair b) { return {FNeg(b.ps0), FNeg(b.ps1)}; }
Pair PsAbs(Pair b) { return {FAbs(b.ps0), FAbs(b.ps1)}; }
Pair PsNabs(Pair b) { return {FNabs(b.ps0), FNabs(b.ps1)}; }

// ps_mergeXX: UNPCKLPD / SHUFPD(2) / SHUFPD(1) / UNPCKHPD, bit copies.
Pair PsMerge00(Pair a, Pair b) { return {a.ps0, b.ps0}; }
Pair PsMerge01(Pair a, Pair b) { return {a.ps0, b.ps1}; }
Pair PsMerge10(Pair a, Pair b) { return {a.ps1, b.ps0}; }
Pair PsMerge11(Pair a, Pair b) { return {a.ps1, b.ps1}; }

// ps_cmpXX: FloatCompare(inst, upper).
int64_t PsCmp0(Pair a, Pair b) { return CmpF(a.ps0, b.ps0); }
int64_t PsCmp1(Pair a, Pair b) { return CmpF(a.ps1, b.ps1); }

}  // namespace poyo::isa
