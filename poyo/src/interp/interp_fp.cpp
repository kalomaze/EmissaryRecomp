// SPDX-License-Identifier: GPL-2.0-or-later
// Poyo reference interpreter: floating-point and paired-single instructions (operands, lanes, CR) and the FPSCR
// instructions. The arithmetic itself is isa/fp.h's; this file decides which register lanes go in and come out.
//
// Lane rules are Brawl Online's Jit64 (Jit_FloatingPoint.cpp, Jit_Paired.cpp; GPL-2.0-or-later, Copyright Dolphin
// Emulator Project), which agrees with its interpreter here: scalar double results replace ps0 and keep ps1
// (fp_arith / fmaddXX FinalizeDoubleResult, fsign, fselx, fmrx, fctiwx, frsqrtex: "ps1 kept"), scalar single results
// fill both lanes (FinalizeSingleResult with duplicate, frspx, fresx MOVDDUP), paired results are both lanes.
//
// Rc=1 forms: Jit64 falls back to the interpreter for every one (FALLBACK_IF(inst.Rc)), so the arithmetic record
// forms run Dolphin's Interpreter semantics (isa::*Rc: its values, its FPSCR updates, its skipped write on an enabled
// exception), then UpdateCR1 copies FPSCR[FX, FEX, VX, OX] into CR1. The record forms of bit moves are the plain
// operation plus CR1. Rc=0 arithmetic leaves FPSCR alone (Jit64 with FPRF off), except fres / frsqrte / ps_res /
// ps_rsqrte, whose Jit64 asm routines set FX|ZX or FX|VXSQRT (isa::*Fpscr).
//
// FPSCR instructions (Rc=0) follow Jit64 (Jit_SystemRegisters.cpp mtfsb0x ... mtfsfx, mcrfs, mffsx); the Rc=1 forms
// follow the interpreter (Interpreter_SystemRegisters.cpp) because that is what Jit64 runs for them. They differ in
// two places: Jit64 never masks FPSCR bit 20 (reserved, "ignored by hardware"; UReg_FPSCR::operator= masks it) and
// leaves mtfsb0 / mtfsb1 of FEX or VX as no-ops instead of recomputing the summaries.
#include "interp/interp_internal.h"
#include "isa/fp.h"
#include "isa/fpenv.h"

namespace poyo::interp::detail {

using isa::Opcode;

namespace {

// Gekko.h FPSCRExceptionFlag.
constexpr uint32_t kFx = 1u << 31, kFex = 1u << 30, kVx = 1u << 29, kOx = 1u << 28, kUx = 1u << 27, kZx = 1u << 26,
                   kXx = 1u << 25, kVxSnan = 1u << 24, kVxIsi = 1u << 23, kVxIdi = 1u << 22, kVxZdz = 1u << 21,
                   kVxImz = 1u << 20, kVxVc = 1u << 19, kVxSoft = 1u << 10, kVxSqrt = 1u << 9, kVxCvi = 1u << 8,
                   kVe = 1u << 7, kOe = 1u << 6, kUe = 1u << 5, kZe = 1u << 4, kXe = 1u << 3;
constexpr uint32_t kVxAny = kVxSnan | kVxIsi | kVxIdi | kVxZdz | kVxImz | kVxVc | kVxSoft | kVxSqrt | kVxCvi;
constexpr uint32_t kAnyX = kOx | kUx | kZx | kXx | kVxAny;
constexpr uint32_t kAnyE = kVe | kOe | kUe | kZe | kXe;
constexpr uint32_t kFpscrMask = 0xFFFFF7FFu;  // UReg_FPSCR::mask: bit 20 (LE bit 11) is reserved

// UpdateFPExceptionSummary (Interpreter_FPUtils.h; Jit64::UpdateFPExceptionSummary is the same computation).
constexpr uint32_t WithSummary(uint32_t f) noexcept {
    f &= ~(kVx | kFex);
    if (f & kVxAny) f |= kVx;
    if ((f >> 22) & (f & kAnyE)) f |= kFex;
    return f;
}

// PowerPCState::UpdateCR1.
void UpdateCr1(State& s) noexcept {
    const uint32_t f = s.fpscr;
    SetCrField(s, 1, (((f & kFx) != 0) << 3) | (((f & kFex) != 0) << 2) | (((f & kVx) != 0) << 1) | ((f & kOx) != 0));
}

void SetFpscr(State& s, uint32_t value) noexcept {
    s.fpscr = value;
    isa::ApplyFpscr(value);  // RN and NI drive the host environment
}

POYO_FORCE_INLINE double D(uint64_t bits) noexcept { return BitCast<double>(bits); }
POYO_FORCE_INLINE uint64_t Bits(double d) noexcept { return BitCast<uint64_t>(d); }
POYO_FORCE_INLINE isa::Pair P(const Fpr& f) noexcept { return isa::Pair{D(f.ps0), D(f.ps1)}; }

POYO_FORCE_INLINE void SetPs0(State& s, uint32_t fd, double v) noexcept { s.fpr[fd].ps0 = Bits(v); }
POYO_FORCE_INLINE void SetBoth(State& s, uint32_t fd, double v) noexcept {
    s.fpr[fd].ps0 = Bits(v);
    s.fpr[fd].ps1 = Bits(v);
}
POYO_FORCE_INLINE void SetPair(State& s, uint32_t fd, isa::Pair p) noexcept {
    s.fpr[fd].ps0 = Bits(p.ps0);
    s.fpr[fd].ps1 = Bits(p.ps1);
}

// FPSCR instructions. Each returns after setting FPSCR (and the host environment); Rc is handled by the caller.
void Mtfsb0(State& s, uint32_t w) noexcept {
    const uint32_t bit = isa::CrbD(w);
    const uint32_t mask = 0x80000000u >> bit;
    if (isa::Rc(w)) {  // Interpreter::mtfsb0x: `fpscr.Hex &= ~b` on Hex, so an already-set reserved bit 20 stays
        SetFpscr(s, WithSummary(s.fpscr & ~mask));
        return;
    }
    // Jit64::mtfsb0x
    if (mask == kFex || mask == kVx) return;
    uint32_t f = s.fpscr & ~mask;
    if (mask & (kAnyX | kAnyE)) f = WithSummary(f);
    SetFpscr(s, f);
}

void Mtfsb1(State& s, uint32_t w) noexcept {
    const uint32_t bit = isa::CrbD(w);
    const uint32_t mask = 0x80000000u >> bit;
    if (isa::Rc(w)) {  // Interpreter::mtfsb1x: SetFPException for exception bits (FX when newly set), else |=
        uint32_t f = s.fpscr;
        if (mask & kAnyX) {
            if ((f & mask) != mask) f |= kFx;
            f |= mask;
        } else {
            f |= mask & kFpscrMask;
        }
        SetFpscr(s, WithSummary(f));
        return;
    }
    // Jit64::mtfsb1x
    if (mask == kFex || mask == kVx) return;
    uint32_t f = s.fpscr;
    if (mask & kAnyX) {
        if ((f & mask) == 0) f |= kFx;
        f |= mask;
    } else {
        f |= mask;
    }
    if (mask & (kAnyX | kAnyE)) f = WithSummary(f);
    SetFpscr(s, f);
}

void Mtfsfi(State& s, uint32_t w) noexcept {
    const uint32_t field = isa::CrfD(w);
    const uint32_t mask = 0xF0000000u >> (4u * field);
    const uint32_t imm = isa::FpImm(w) << (28u - 4u * field);
    uint32_t f = (s.fpscr & ~mask) | imm;
    if (isa::Rc(w)) {  // Interpreter::mtfsfix
        SetFpscr(s, WithSummary(f & kFpscrMask));
        return;
    }
    if (mask & (kFex | kVx | kAnyX | kAnyE)) f = WithSummary(f);  // Jit64::mtfsfix
    SetFpscr(s, f);
}

void Mtfsf(State& s, uint32_t w) noexcept {
    const uint32_t fm = isa::Fm(w);
    uint32_t mask = 0;
    for (uint32_t i = 0; i < 8; ++i)
        if (fm & (1u << i)) mask |= 0xFu << (i * 4u);
    const uint32_t value = static_cast<uint32_t>(s.fpr[isa::Frb(w)].ps0);
    uint32_t f = (s.fpscr & ~mask) | (value & mask);
    if (isa::Rc(w)) {  // Interpreter::mtfsfx
        SetFpscr(s, WithSummary(f & kFpscrMask));
        return;
    }
    if (mask & (kFex | kVx | kAnyX | kAnyE)) f = WithSummary(f);  // Jit64::mtfsfx
    SetFpscr(s, f);
}

// Jit64::mcrfs (== Interpreter::mcrfs when the summaries are consistent): CR field = FPSCR field, then the exception
// bits read (FX and the sticky X bits, not FEX / VX) clear.
void Mcrfs(State& s, uint32_t w) noexcept {
    const uint32_t shift = 4u * (7u - isa::CrfS(w));
    SetCrField(s, isa::CrfD(w), (s.fpscr >> shift) & 0xFu);
    const uint32_t mask = (0xFu << shift) & (kFx | kAnyX);
    if (mask != 0) SetFpscr(s, WithSummary(s.fpscr & ~mask));
}

// The record forms of arithmetic instructions: Dolphin's Interpreter (isa::*Rc), which updates FPSCR and may skip the
// register write when an enabled exception fires. Returns false for the instructions whose record form is the plain
// form plus CR1 (bit moves, FPSCR instructions).
bool ExecRecordForm(State& s, Opcode op, uint32_t fd, isa::Pair a, isa::Pair b, isa::Pair c) noexcept {
    isa::FpRc r{};
    enum { kNone, kPs0, kBoth, kPaired } lanes = kNone;
    isa::PsRc p{};
    const uint32_t f = s.fpscr;
    switch (op) {
        case Opcode::Fadd: r = isa::FAddRc(a.ps0, b.ps0, f), lanes = kPs0; break;
        case Opcode::Fsub: r = isa::FSubRc(a.ps0, b.ps0, f), lanes = kPs0; break;
        case Opcode::Fmul: r = isa::FMulRc(a.ps0, c.ps0, f), lanes = kPs0; break;
        case Opcode::Fdiv: r = isa::FDivRc(a.ps0, b.ps0, f), lanes = kPs0; break;
        case Opcode::Fmadd: r = isa::FMaddRc(a.ps0, c.ps0, b.ps0, f), lanes = kPs0; break;
        case Opcode::Fmsub: r = isa::FMsubRc(a.ps0, c.ps0, b.ps0, f), lanes = kPs0; break;
        case Opcode::Fnmadd: r = isa::FNmaddRc(a.ps0, c.ps0, b.ps0, f), lanes = kPs0; break;
        case Opcode::Fnmsub: r = isa::FNmsubRc(a.ps0, c.ps0, b.ps0, f), lanes = kPs0; break;
        case Opcode::Frsqrte: r = isa::FRsqrteRc(b.ps0, f), lanes = kPs0; break;
        case Opcode::Fctiw: r = isa::FCtiwRc(b.ps0, f), lanes = kPs0; break;
        case Opcode::Fctiwz: r = isa::FCtiwzRc(b.ps0, f), lanes = kPs0; break;
        case Opcode::Fadds: r = isa::FAddSRc(a.ps0, b.ps0, f), lanes = kBoth; break;
        case Opcode::Fsubs: r = isa::FSubSRc(a.ps0, b.ps0, f), lanes = kBoth; break;
        case Opcode::Fmuls: r = isa::FMulSRc(a.ps0, c.ps0, f), lanes = kBoth; break;
        case Opcode::Fdivs: r = isa::FDivSRc(a.ps0, b.ps0, f), lanes = kBoth; break;
        case Opcode::Fmadds: r = isa::FMaddSRc(a.ps0, c.ps0, b.ps0, f), lanes = kBoth; break;
        case Opcode::Fmsubs: r = isa::FMsubSRc(a.ps0, c.ps0, b.ps0, f), lanes = kBoth; break;
        case Opcode::Fnmadds: r = isa::FNmaddSRc(a.ps0, c.ps0, b.ps0, f), lanes = kBoth; break;
        case Opcode::Fnmsubs: r = isa::FNmsubSRc(a.ps0, c.ps0, b.ps0, f), lanes = kBoth; break;
        case Opcode::Fres: r = isa::FResRc(b.ps0, f), lanes = kBoth; break;
        case Opcode::Frsp: r = isa::FRspRc(b.ps0, f), lanes = kBoth; break;
        case Opcode::PsAdd: p = isa::PsAddRc(a, b, f), lanes = kPaired; break;
        case Opcode::PsSub: p = isa::PsSubRc(a, b, f), lanes = kPaired; break;
        case Opcode::PsMul: p = isa::PsMulRc(a, c, f), lanes = kPaired; break;
        case Opcode::PsDiv: p = isa::PsDivRc(a, b, f), lanes = kPaired; break;
        case Opcode::PsMadd: p = isa::PsMaddRc(a, c, b, f), lanes = kPaired; break;
        case Opcode::PsMsub: p = isa::PsMsubRc(a, c, b, f), lanes = kPaired; break;
        case Opcode::PsNmadd: p = isa::PsNmaddRc(a, c, b, f), lanes = kPaired; break;
        case Opcode::PsNmsub: p = isa::PsNmsubRc(a, c, b, f), lanes = kPaired; break;
        case Opcode::PsMadds0: p = isa::PsMadds0Rc(a, c, b, f), lanes = kPaired; break;
        case Opcode::PsMadds1: p = isa::PsMadds1Rc(a, c, b, f), lanes = kPaired; break;
        case Opcode::PsMuls0: p = isa::PsMuls0Rc(a, c, f), lanes = kPaired; break;
        case Opcode::PsMuls1: p = isa::PsMuls1Rc(a, c, f), lanes = kPaired; break;
        case Opcode::PsSum0: p = isa::PsSum0Rc(a, c, b, f), lanes = kPaired; break;
        case Opcode::PsSum1: p = isa::PsSum1Rc(a, c, b, f), lanes = kPaired; break;
        case Opcode::PsRes: p = isa::PsResRc(b, f), lanes = kPaired; break;
        case Opcode::PsRsqrte: p = isa::PsRsqrteRc(b, f), lanes = kPaired; break;
        default: return false;
    }
    uint32_t newFpscr;
    if (lanes == kPaired) {
        SetPair(s, fd, p.value);
        newFpscr = p.fpscr;
    } else {
        if (r.write) {
            if (lanes == kBoth)
                SetBoth(s, fd, r.value);
            else
                SetPs0(s, fd, r.value);
        }
        newFpscr = r.fpscr;
    }
    // Only exception and status bits change; the host environment needs no update unless RN / NI did.
    if ((newFpscr ^ s.fpscr) & 7u)
        SetFpscr(s, newFpscr);
    else
        s.fpscr = newFpscr;
    return true;
}

}  // namespace

void ExecFloat(State& s, uint32_t w, Opcode op) noexcept {
    const uint32_t fd = isa::Frd(w);
    const Fpr& fa = s.fpr[isa::Fra(w)];
    const Fpr& fb = s.fpr[isa::Frb(w)];
    const Fpr& fc = s.fpr[isa::Frc(w)];
    const double a = D(fa.ps0), b = D(fb.ps0), c = D(fc.ps0);
    const bool rc = (isa::Flags(op) & isa::kOpRc) && isa::Rc(w);

    if (rc && ExecRecordForm(s, op, fd, P(fa), P(fb), P(fc))) {
        UpdateCr1(s);
        return;
    }

    switch (op) {
        // --- scalar double: ps0 = result, ps1 kept
        case Opcode::Fadd: SetPs0(s, fd, isa::FAdd(a, b)); break;
        case Opcode::Fsub: SetPs0(s, fd, isa::FSub(a, b)); break;
        case Opcode::Fmul: SetPs0(s, fd, isa::FMul(a, c)); break;
        case Opcode::Fdiv: SetPs0(s, fd, isa::FDiv(a, b)); break;
        case Opcode::Fmadd: SetPs0(s, fd, isa::FMadd(a, c, b)); break;
        case Opcode::Fmsub: SetPs0(s, fd, isa::FMsub(a, c, b)); break;
        case Opcode::Fnmadd: SetPs0(s, fd, isa::FNmadd(a, c, b)); break;
        case Opcode::Fnmsub: SetPs0(s, fd, isa::FNmsub(a, c, b)); break;
        case Opcode::Fsel: SetPs0(s, fd, isa::FSel(a, c, b)); break;
        case Opcode::Frsqrte: {  // Jit64's GenFrsqrte also sets FX|ZX / FX|VXSQRT in FPSCR
            const uint32_t f = isa::FRsqrteFpscr(b, s.fpscr);
            SetPs0(s, fd, isa::FRsqrte(b));
            s.fpscr = f;
            break;
        }
        case Opcode::Fctiw: SetPs0(s, fd, isa::FCtiw(b)); break;
        case Opcode::Fctiwz: SetPs0(s, fd, isa::FCtiwz(b)); break;
        case Opcode::Fneg: SetPs0(s, fd, isa::FNeg(b)); break;
        case Opcode::Fabs: SetPs0(s, fd, isa::FAbs(b)); break;
        case Opcode::Fnabs: SetPs0(s, fd, isa::FNabs(b)); break;
        case Opcode::Fmr: s.fpr[fd].ps0 = fb.ps0; break;  // a bit copy (Interpreter::fmrx, Jit64::fmrx MOVSD)

        // --- scalar single: the result fills both lanes
        case Opcode::Fadds: SetBoth(s, fd, isa::FAddS(a, b)); break;
        case Opcode::Fsubs: SetBoth(s, fd, isa::FSubS(a, b)); break;
        case Opcode::Fmuls: SetBoth(s, fd, isa::FMulS(a, c)); break;
        case Opcode::Fdivs: SetBoth(s, fd, isa::FDivS(a, b)); break;
        case Opcode::Fmadds: SetBoth(s, fd, isa::FMaddS(a, c, b)); break;
        case Opcode::Fmsubs: SetBoth(s, fd, isa::FMsubS(a, c, b)); break;
        case Opcode::Fnmadds: SetBoth(s, fd, isa::FNmaddS(a, c, b)); break;
        case Opcode::Fnmsubs: SetBoth(s, fd, isa::FNmsubS(a, c, b)); break;
        case Opcode::Fres: {  // Jit64's GenFres also sets FX|ZX in FPSCR
            const uint32_t f = isa::FResFpscr(b, s.fpscr);
            SetBoth(s, fd, isa::FRes(b));
            s.fpscr = f;
            break;
        }
        case Opcode::Frsp: SetBoth(s, fd, isa::FRsp(b)); break;

        // --- compares (FPSCR untouched: Jit64 FloatCompare with FPRF off)
        case Opcode::Fcmpu:
        case Opcode::Fcmpo: s.cr[isa::CrfD(w)] = isa::CmpF(a, b); break;
        case Opcode::PsCmpu0:
        case Opcode::PsCmpo0: s.cr[isa::CrfD(w)] = isa::PsCmp0(P(fa), P(fb)); break;
        case Opcode::PsCmpu1:
        case Opcode::PsCmpo1: s.cr[isa::CrfD(w)] = isa::PsCmp1(P(fa), P(fb)); break;

        // --- paired single: both lanes
        case Opcode::PsAdd: SetPair(s, fd, isa::PsAdd(P(fa), P(fb))); break;
        case Opcode::PsSub: SetPair(s, fd, isa::PsSub(P(fa), P(fb))); break;
        case Opcode::PsMul: SetPair(s, fd, isa::PsMul(P(fa), P(fc))); break;
        case Opcode::PsDiv: SetPair(s, fd, isa::PsDiv(P(fa), P(fb))); break;
        case Opcode::PsMadd: SetPair(s, fd, isa::PsMadd(P(fa), P(fc), P(fb))); break;
        case Opcode::PsMsub: SetPair(s, fd, isa::PsMsub(P(fa), P(fc), P(fb))); break;
        case Opcode::PsNmadd: SetPair(s, fd, isa::PsNmadd(P(fa), P(fc), P(fb))); break;
        case Opcode::PsNmsub: SetPair(s, fd, isa::PsNmsub(P(fa), P(fc), P(fb))); break;
        case Opcode::PsMadds0: SetPair(s, fd, isa::PsMadds0(P(fa), P(fc), P(fb))); break;
        case Opcode::PsMadds1: SetPair(s, fd, isa::PsMadds1(P(fa), P(fc), P(fb))); break;
        case Opcode::PsMuls0: SetPair(s, fd, isa::PsMuls0(P(fa), P(fc))); break;
        case Opcode::PsMuls1: SetPair(s, fd, isa::PsMuls1(P(fa), P(fc))); break;
        case Opcode::PsSum0: SetPair(s, fd, isa::PsSum0(P(fa), P(fc), P(fb))); break;
        case Opcode::PsSum1: SetPair(s, fd, isa::PsSum1(P(fa), P(fc), P(fb))); break;
        case Opcode::PsSel: SetPair(s, fd, isa::PsSel(P(fa), P(fc), P(fb))); break;
        case Opcode::PsRes: {
            const isa::Pair pb = P(fb);
            SetPair(s, fd, isa::PsRes(pb));
            s.fpscr = isa::PsResFpscr(pb, s.fpscr);
            break;
        }
        case Opcode::PsRsqrte: {
            const isa::Pair pb = P(fb);
            SetPair(s, fd, isa::PsRsqrte(pb));
            s.fpscr = isa::PsRsqrteFpscr(pb, s.fpscr);
            break;
        }
        case Opcode::PsNeg: SetPair(s, fd, isa::PsNeg(P(fb))); break;
        case Opcode::PsAbs: SetPair(s, fd, isa::PsAbs(P(fb))); break;
        case Opcode::PsNabs: SetPair(s, fd, isa::PsNabs(P(fb))); break;
        case Opcode::PsMr: s.fpr[fd] = fb; break;  // a bit copy of both lanes (Interpreter::ps_mr)
        case Opcode::PsMerge00: SetPair(s, fd, isa::PsMerge00(P(fa), P(fb))); break;
        case Opcode::PsMerge01: SetPair(s, fd, isa::PsMerge01(P(fa), P(fb))); break;
        case Opcode::PsMerge10: SetPair(s, fd, isa::PsMerge10(P(fa), P(fb))); break;
        case Opcode::PsMerge11: SetPair(s, fd, isa::PsMerge11(P(fa), P(fb))); break;

        // --- FPSCR
        case Opcode::Mffs:  // Interpreter::mffsx / Jit64::mffsx: ps0 = 0xFFF80000'00000000 | FPSCR, ps1 kept
            s.fpr[fd].ps0 = 0xFFF8000000000000ull | s.fpscr;
            break;
        case Opcode::Mtfsb0: Mtfsb0(s, w); break;
        case Opcode::Mtfsb1: Mtfsb1(s, w); break;
        case Opcode::Mtfsfi: Mtfsfi(s, w); break;
        case Opcode::Mtfsf: Mtfsf(s, w); break;
        case Opcode::Mcrfs: Mcrfs(s, w); break;

        default: return;  // not a floating-point instruction (ExecuteOne dispatches by flags)
    }
    if ((isa::Flags(op) & isa::kOpRc) && isa::Rc(w)) UpdateCr1(s);
}

}  // namespace poyo::interp::detail
