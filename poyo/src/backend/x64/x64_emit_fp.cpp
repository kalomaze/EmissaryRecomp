// Poyo x86-64 backend: floating-point and paired-single ops. Native code only where its bits provably equal
// src/isa/fp.h on every input under any guest MXCSR (RC from FPSCR[RN], FTZ from FPSCR[NI], never DAZ); everything
// else calls the thunk (backend/common/thunks.h). The arguments, per op:
//   - add / sub / mul / div (scalar and packed): SSE with the destination holding the guest's first operand returns
//     that operand's NaN quieted, else the second's, else the default NaN 0xFFF8000000000000 = PickNaN2 (fp.h policy).
//   - rounding to single (FAddS..., Ps*, FRsp): CVTSD2SS / CVTPD2PS then the exact widening back = fpi::ToSingle,
//     NaNs included (sign kept, quiet, low 29 fraction bits dropped).
//   - Force25Bit(c) = (c + 2^27) & ~(2^28 - 1) on the bits: the same integer as (c & ~(2^27-1)) + (c & 2^27).
//   - fused ops (FMA3 only): VFMADD213/VFMSUB213 with the destination = a, src2 = c, src3 = b give a*c +- b with one
//     rounding (fpi::SseFma) for every non-NaN result; a NaN result (any lane) and, for single precision, an even
//     tie at single precision (fpi::MaddEft) take a cold path that calls the thunk, so no vendor-specific FMA NaN
//     rule and no tie correction is ever relied on.
//   - sign ops, merges, lane moves, fsel / ps_sel: bit operations.
//   - fctiw / fctiwz: MINSD(2^31-1, b) then CVTSD2SI / CVTTSD2SI (NaN and out of range give 0x80000000) under the
//     upper word 0xFFF80000, which is fp.cpp's FCtiw / FCtiwz.
//   - CmpF / ps_cmp: UCOMISD flags (unordered sets ZF, PF, CF).
//   - lfs (SingleToDouble): CVTSS2SD is the exact widening for every non-NaN single (no DAZ; the result is never
//     tiny); a NaN takes ConvertToDouble's bit formula (a signaling NaN stays signaling).
//   - stfs (DoubleToSingle): ConvertToSingle's integer formula.
#include "backend/x64/x64_internal.h"

#include "backend/common/thunks.h"
#include "base/base.h"
#include "ir/analysis.h"
#include "isa/cr.h"
#include "isa/fp.h"

namespace poyo::backend::x64 {

using namespace regs;
using namespace poyo::ir;

namespace {

bool IsFpOp(Op op) {
    switch (op) {
        case Op::SingleToDouble: case Op::DoubleToSingle:
        case Op::FAdd: case Op::FSub: case Op::FMul: case Op::FDiv: case Op::FAddS: case Op::FSubS: case Op::FMulS:
        case Op::FDivS: case Op::FMadd: case Op::FMsub: case Op::FNmadd: case Op::FNmsub: case Op::FMaddS:
        case Op::FMsubS: case Op::FNmaddS: case Op::FNmsubS: case Op::FNeg: case Op::FAbs: case Op::FNabs:
        case Op::FSel: case Op::FRsp: case Op::FRes: case Op::FRsqrte: case Op::FCtiw: case Op::FCtiwz:
        case Op::CmpF:
        case Op::PsAdd: case Op::PsSub: case Op::PsMul: case Op::PsDiv: case Op::PsMadd: case Op::PsMsub:
        case Op::PsNmadd: case Op::PsNmsub: case Op::PsMadds0: case Op::PsMadds1: case Op::PsMuls0:
        case Op::PsMuls1: case Op::PsSum0: case Op::PsSum1: case Op::PsSel: case Op::PsRes: case Op::PsRsqrte:
        case Op::PsNeg: case Op::PsAbs: case Op::PsNabs: case Op::PsMerge00: case Op::PsMerge01:
        case Op::PsMerge10: case Op::PsMerge11: case Op::PsCmp0: case Op::PsCmp1:
        case Op::Ps0: case Op::Ps1: case Op::InsertPs0: case Op::Dup: case Op::MakePair:
            return true;
        default: return false;
    }
}

uint64_t Force25(uint64_t b) { return (b & 0xFFFFFFFFF8000000ull) + (b & 0x8000000ull); }

}  // namespace

bool Emitter::EmitFp(ValueId v) {
    const Inst& in = f_.insts[v];
    if (!IsFpOp(in.op)) return false;
    if (EmitFpNative(v)) return true;
    // Remaining ops: PsRes, PsRsqrte, and fused ops when !cpu.fma3.
    const bool f64 = F64ThunkFor(in.op) != nullptr;
    if (!f64 && !PairThunkFor(in.op)) return false;
    const Location& l = a_.loc[v];
    const Xmm w = l.kind == LocKind::Vec ? X(l.reg) : TakeV();
    if (f64) CallThunkF64(v, w);
    else CallThunkPair(v, w);
    VDone(v, w);
    return true;
}

bool Emitter::EmitFpNative(ValueId v) {
    const Inst& in = f_.insts[v];
    const CpuFeatures& cpu = cfg_.features;
    // AVX 3-op when `lhs` is already in an XMM register, else load `lhs` into `w` and emit the 2-op SSE form.
    auto avxOrSse = [&](ValueId lhs, const Xmm& w, auto&& avxFn, auto&& sseFn) {
        const Src sa = Get(lhs);
        if (cpu.avx && sa.kind == SrcKind::Reg) {
            avxFn(X(sa.reg));
        } else {
            LoadV(w, lhs);
            sseFn();
        }
    };
    auto force25 = [&](const Xmm& t) {
        if (cpu.avx) {
            ConstOp(kConstBit27, [&](const Address& m) { g.vpaddq(t, t, m); });
            ConstOp(kConstMaskF0, [&](const Address& m) { g.vpand(t, t, m); });
        } else {
            ConstOp(kConstBit27, [&](const Address& m) { g.paddq(t, m); });
            ConstOp(kConstMaskF0, [&](const Address& m) { g.pand(t, m); });
        }
    };
    auto toSingle = [&](const Xmm& w, bool packed) {
        if (packed) {
            if (cpu.avx) {
                g.vcvtpd2ps(w, w);
                g.vcvtps2pd(w, w);
            } else {
                g.cvtpd2ps(w, w);
                g.cvtps2pd(w, w);
            }
        } else {
            if (cpu.avx) {
                g.vcvtsd2ss(w, w, w);
                g.vcvtss2sd(w, w, w);
            } else {
                g.cvtsd2ss(w, w);
                g.cvtss2sd(w, w);
            }
        }
    };
    // Scalar c rounded to 25 bits, in a fresh temp. Stays in XMM (paddq/pand or vpaddq/vpand) to avoid GPR crossings.
    auto force25Scalar = [&](ValueId c) -> Xmm {
        const Src s = Get(c);
        const Xmm t = TakeV();
        if (s.kind == SrcKind::Imm) {
            MaterializeF64(t, Force25(s.imm));
            return t;
        }
        if (cpu.avx && s.kind == SrcKind::Reg) {
            ConstOp(kConstBit27, [&](const Address& m) { g.vpaddq(t, X(s.reg), m); });
            ConstOp(kConstMaskF0, [&](const Address& m) { g.vpand(t, t, m); });
            return t;
        }
        LoadV(t, c);
        force25(t);
        return t;
    };
    switch (in.op) {
        case Op::FAdd: case Op::FSub: case Op::FMul: case Op::FDiv:
        case Op::FAddS: case Op::FSubS: case Op::FDivS: {
            const Xmm w = VRes(v);
            const VOperand b = VRm(in.b);
            avxOrSse(
                in.a, w,
                [&](const Xmm& a) {
                    if (in.op == Op::FAdd || in.op == Op::FAddS) g.vaddsd(w, a, b);
                    else if (in.op == Op::FSub || in.op == Op::FSubS) g.vsubsd(w, a, b);
                    else if (in.op == Op::FMul) g.vmulsd(w, a, b);
                    else g.vdivsd(w, a, b);
                },
                [&] {
                    if (in.op == Op::FAdd || in.op == Op::FAddS) g.addsd(w, b);
                    else if (in.op == Op::FSub || in.op == Op::FSubS) g.subsd(w, b);
                    else if (in.op == Op::FMul) g.mulsd(w, b);
                    else g.divsd(w, b);
                });
            if (in.op == Op::FAddS || in.op == Op::FSubS || in.op == Op::FDivS) toSingle(w, false);
            VDone(v, w);
            return true;
        }
        case Op::FMulS: {
            const bool exact = SingleLane(in.b, 1);  // Force25Bit(c) == c: Jit64's round_rhs skip
            const Xmm c25 = exact ? Xmm(0) : force25Scalar(in.b);
            const Xmm w = VRes(v);
            const VOperand rhs = exact ? VRm(in.b) : VOperand(c25);
            avxOrSse(in.a, w, [&](const Xmm& a) { g.vmulsd(w, a, rhs); }, [&] { g.mulsd(w, rhs); });
            toSingle(w, false);
            VDone(v, w);
            return true;
        }
        case Op::PsAdd: case Op::PsSub: case Op::PsDiv: {
            const Xmm w = VRes(v);
            const VOperand b = VRm(in.b);
            avxOrSse(
                in.a, w,
                [&](const Xmm& a) {
                    if (in.op == Op::PsAdd) g.vaddpd(w, a, b);
                    else if (in.op == Op::PsSub) g.vsubpd(w, a, b);
                    else g.vdivpd(w, a, b);
                },
                [&] {
                    if (in.op == Op::PsAdd) g.addpd(w, b);
                    else if (in.op == Op::PsSub) g.subpd(w, b);
                    else g.divpd(w, b);
                });
            toSingle(w, true);
            VDone(v, w);
            return true;
        }
        case Op::PsMul: case Op::PsMuls0: case Op::PsMuls1: {
            const uint8_t lanes = in.op == Op::PsMuls0 ? 1 : in.op == Op::PsMuls1 ? 2 : 3;
            const bool direct = in.op == Op::PsMul && SingleLane(in.b, lanes);  // c's lanes already single: no Force25Bit
            Xmm c = Xmm(0);
            if (!direct) {
                c = TakeV();
                LoadLanes(c, in.b, in.op == Op::PsMuls0 ? 0 : in.op == Op::PsMuls1 ? 1 : -1);
                if (!SingleLane(in.b, lanes)) force25(c);
            }
            const Xmm w = VRes(v);
            const VOperand rhs = direct ? VRm(in.b) : VOperand(c);
            avxOrSse(in.a, w, [&](const Xmm& a) { g.vmulpd(w, a, rhs); }, [&] { g.mulpd(w, rhs); });
            toSingle(w, true);
            VDone(v, w);
            return true;
        }
        case Op::FMadd: case Op::FMsub: case Op::FNmadd: case Op::FNmsub:
            if (!cpu.fma3) return false;
            EmitFma(v, false, false);
            return true;
        case Op::FMaddS: case Op::FMsubS: case Op::FNmaddS: case Op::FNmsubS:
            if (!cpu.fma3) return false;
            EmitFma(v, true, false);
            return true;
        case Op::PsMadd: case Op::PsMsub: case Op::PsNmadd: case Op::PsNmsub: case Op::PsMadds0: case Op::PsMadds1:
            if (!cpu.fma3) return false;
            EmitFma(v, true, true);
            return true;
        case Op::FNeg: case Op::FAbs: case Op::FNabs: case Op::PsNeg: case Op::PsAbs: case Op::PsNabs: {
            const Xmm w = VRes(v);
            const bool isXor = in.op == Op::FNeg || in.op == Op::PsNeg;
            const bool isAnd = in.op == Op::FAbs || in.op == Op::PsAbs;
            const uint32_t mask = isAnd ? kConstAbsMask : kConstSignMask;
            avxOrSse(
                in.a, w,
                [&](const Xmm& a) {
                    ConstOp(mask, [&](const Address& m) {
                        if (isXor) g.vxorpd(w, a, m);
                        else if (isAnd) g.vandpd(w, a, m);
                        else g.vorpd(w, a, m);
                    });
                },
                [&] {
                    ConstOp(mask, [&](const Address& m) {
                        if (isXor) g.xorpd(w, m);
                        else if (isAnd) g.andpd(w, m);
                        else g.orpd(w, m);
                    });
                });
            VDone(v, w);
            return true;
        }
        case Op::FSel:
        case Op::PsSel: {
            // a >= -0.0 (ordered) ? c : b, as b ^ ((c ^ b) & mask), mask = (0 <= a). Operands (a, c, b).
            const bool packed = in.op == Op::PsSel;
            const Src sa = Get(in.a);
            if (!packed && sa.kind == SrcKind::Imm) {
                const double a = BitCast<double>(sa.imm);
                const Xmm w = VRes(v);
                LoadV(w, a >= -0.0 ? in.b : in.c);
                VDone(v, w);
                return true;
            }
            if (cpu.avx) {
                const Xmm m = TakeV();
                g.vxorpd(m, m, m);
                if (packed) g.vcmplepd(m, m, VRm(in.a));
                else g.vcmplesd(m, m, VRm(in.a));
                const Xmm bReg = VReg(in.c);
                const Location& l = a_.loc[v];
                const Xmm w = l.kind == LocKind::Vec ? X(l.reg) : m;
                if (packed) g.vblendvpd(w, bReg, VRm(in.b), m);
                else g.vblendvpd(w, bReg, VReg(in.b), m);
                VDone(v, w);
                return true;
            }
            const Xmm m = TakeV();
            g.xorpd(m, m);
            if (packed) g.cmplepd(m, VRm(in.a));
            else g.cmplesd(m, VRm(in.a));
            const Xmm t = VCopy(in.b);
            const Xmm bReg = packed ? Xmm(0) : VReg(in.c);
            if (packed) g.xorpd(t, VRm(in.c));
            else g.xorpd(t, bReg);
            g.andpd(t, m);
            const Location& l = a_.loc[v];
            const Xmm w = l.kind == LocKind::Vec ? X(l.reg) : m;
            if (packed) LoadV(w, in.c);
            else if (w.getIdx() != bReg.getIdx()) g.movapd(w, bReg);
            g.xorpd(w, t);
            VDone(v, w);
            return true;
        }
        case Op::FRsp: {
            const Xmm w = VRes(v);
            avxOrSse(
                in.a, w,
                [&](const Xmm& a) {
                    g.vcvtsd2ss(w, a, a);
                    g.vcvtss2sd(w, w, w);
                },
                [&] { toSingle(w, false); });
            VDone(v, w);
            return true;
        }
        case Op::FCtiw:
        case Op::FCtiwz: {
            const Xmm t = TakeV();
            MaterializeF64(t, BitCast<uint64_t>(2147483647.0));
            g.minsd(t, VRm(in.a));
            const Reg64 ti0 = TakeI(), ti1 = TakeI();
            if (in.op == Op::FCtiw) g.cvtsd2si(ti0.cvt32(), t);
            else g.cvttsd2si(ti0.cvt32(), t);
            g.mov(ti1, 0xFFF8000000000000ull);
            g.or_(ti1, ti0);
            const Xmm w = VRes(v);
            g.movq(w, ti1);
            VDone(v, w);
            return true;
        }
        case Op::CmpF:
        case Op::PsCmp0:
        case Op::PsCmp1: EmitCmpF(v); return true;
        case Op::PsSum0:
        case Op::PsSum1: {
            // Operands (a, c, b): sum0 = {round(a0 + b1), round(c1)}, sum1 = {round(c0), round(a0 + b1)}.
            const Src sc = Get(in.c);
            const Xmm b1 = TakeV();
            if (sc.kind == SrcKind::Mem) {
                g.movsd(b1, CtxAddr(sc.disp + 8, 64));
            } else {
                avxOrSse(in.c, b1, [&](const Xmm& c) { g.vunpckhpd(b1, c, c); }, [&] { g.unpckhpd(b1, b1); });
            }
            const Src sa = Get(in.a);
            Xmm s = Xmm(0);
            if (cpu.avx && sa.kind == SrcKind::Reg) {
                s = b1;
                g.vaddsd(s, X(sa.reg), b1);
            } else {
                s = VCopy(in.a);
                g.addsd(s, b1);
            }
            const Xmm w = VRes(v);
            avxOrSse(
                in.b, w,
                [&](const Xmm& b) {
                    if (in.op == Op::PsSum0) g.vmovsd(w, b, s);
                    else g.vunpcklpd(w, b, s);
                },
                [&] {
                    if (in.op == Op::PsSum0) g.movsd(w, s);
                    else g.unpcklpd(w, s);
                });
            toSingle(w, true);
            VDone(v, w);
            return true;
        }
        case Op::PsMerge00: case Op::PsMerge01: case Op::PsMerge10: case Op::PsMerge11: {
            const Xmm w = VRes(v);
            const VOperand b = VRm(in.b);
            avxOrSse(
                in.a, w,
                [&](const Xmm& a) {
                    if (in.op == Op::PsMerge00) g.vunpcklpd(w, a, b);
                    else if (in.op == Op::PsMerge01) g.vshufpd(w, a, b, 2);
                    else if (in.op == Op::PsMerge10) g.vshufpd(w, a, b, 1);
                    else g.vunpckhpd(w, a, b);
                },
                [&] {
                    if (in.op == Op::PsMerge00) g.unpcklpd(w, b);
                    else if (in.op == Op::PsMerge01) g.shufpd(w, b, 2);
                    else if (in.op == Op::PsMerge10) g.shufpd(w, b, 1);
                    else g.unpckhpd(w, b);
                });
            VDone(v, w);
            return true;
        }
        case Op::Ps0:
        case Op::Ps1: {
            const Xmm w = VRes(v);
            const Src s = Get(in.a);
            if (s.kind == SrcKind::Reg) {
                if (in.op == Op::Ps0) {
                    if (s.reg != w.getIdx()) g.movapd(w, X(s.reg));
                } else if (cpu.avx) {
                    g.vunpckhpd(w, X(s.reg), X(s.reg));
                } else {
                    g.movhlps(w, X(s.reg));
                }
            } else {
                g.movsd(w, CtxAddr(s.disp + (in.op == Op::Ps1 ? 8 : 0), 64));
            }
            VDone(v, w);
            return true;
        }
        case Op::InsertPs0: {
            // The result homed in the State field that holds the old pair (regalloc.h StateRemat): only ps0 changes,
            // so one 8-byte store replaces load pair / insert / store pair.
            const Location& lr = a_.loc[v];
            const Location& la = a_.loc[in.a];
            if (lr.kind == LocKind::StateRemat && la.kind == LocKind::StateRemat && lr.slot == la.slot) {
                g.movsd(CtxAddr(MemDisp(lr), 64), VReg(in.b));
                return true;
            }
            const Xmm w = VRes(v);
            const Src sb = Get(in.b);
            avxOrSse(
                in.a, w,
                [&](const Xmm& a) {
                    if (sb.kind == SrcKind::Mem) g.vmovlpd(w, a, CtxAddr(sb.disp, 64));
                    else g.vmovsd(w, a, VReg(in.b));
                },
                [&] {
                    if (sb.kind == SrcKind::Mem) g.movlpd(w, CtxAddr(sb.disp, 64));
                    else g.movsd(w, VReg(in.b));
                });
            VDone(v, w);
            return true;
        }
        case Op::Dup: {
            const Xmm w = VRes(v);
            const Src s = Get(in.a);
            if (cpu.sse3 && s.kind == SrcKind::Mem) {
                if (cpu.avx) g.vmovddup(w, CtxAddr(s.disp, 64));
                else g.movddup(w, CtxAddr(s.disp, 64));
            } else if (cpu.sse3 && s.kind == SrcKind::Reg) {
                if (cpu.avx) g.vmovddup(w, X(s.reg));
                else g.movddup(w, X(s.reg));
            } else {
                LoadV(w, in.a);
                if (cpu.avx) g.vmovddup(w, w);
                else g.unpcklpd(w, w);
            }
            VDone(v, w);
            return true;
        }
        case Op::MakePair: {
            const Xmm w = VRes(v);
            const Src sb = Get(in.b);
            avxOrSse(
                in.a, w,
                [&](const Xmm& a) {
                    if (sb.kind == SrcKind::Mem) g.vmovhpd(w, a, CtxAddr(sb.disp, 64));
                    else g.vunpcklpd(w, a, VReg(in.b));
                },
                [&] {
                    if (sb.kind == SrcKind::Mem) g.movhpd(w, CtxAddr(sb.disp, 64));
                    else g.unpcklpd(w, VReg(in.b));
                });
            VDone(v, w);
            return true;
        }
        case Op::SingleToDouble: EmitSingleToDouble(v); return true;
        case Op::DoubleToSingle: EmitDoubleToSingle(v); return true;
        case Op::FRsqrte: EmitFRsqrte(v); return true;
        case Op::FRes: EmitFRes(v); return true;
        default: return false;  // PsRes, PsRsqrte: table-driven, thunks
    }
}

bool Emitter::SingleLane(ValueId v, uint8_t lanes) {
    if (single_.empty()) single_ = SingleLanes(f_);
    return (single_[v] & lanes) == lanes;
}

// dst = v (lane < 0), or v's lane 0 / 1 in both lanes.
void Emitter::LoadLanes(const Xmm& dst, ValueId v, int lane) {
    const CpuFeatures& cpu = cfg_.features;
    if (lane < 0) {
        LoadV(dst, v);
        return;
    }
    const Src s = Get(v);
    if (s.kind == SrcKind::Mem && cpu.sse3) {
        if (cpu.avx) g.vmovddup(dst, CtxAddr(s.disp + 8 * lane, 64));
        else g.movddup(dst, CtxAddr(s.disp + 8 * lane, 64));
    } else if (s.kind == SrcKind::Reg && lane == 0 && cpu.sse3) {
        if (cpu.avx) g.vmovddup(dst, X(s.reg));
        else g.movddup(dst, X(s.reg));
    } else if (s.kind == SrcKind::Reg && lane == 1 && cpu.avx) {
        g.vunpckhpd(dst, X(s.reg), X(s.reg));
    } else {
        LoadV(dst, v);
        if (lane == 0) g.unpcklpd(dst, dst);
        else g.unpckhpd(dst, dst);
    }
}

// The fused ops, FMA3 (so AVX: VEX forms are used freely). Operands (a, c, b): multiplicands a (field a) and c
// (field b), addend b (field c). Shape, as Jit64's fmaddXX: the result register first receives c (duplicated for
// madds0 / madds1, rounded with Force25Bit unless it is single already, SingleLanes), then VFMADD132 / VFMSUB132
// result, b, a = c*a +- b with one rounding, so a, b and c stay intact for the cold path.
// The cold path (the thunk, fp.h) takes every lane whose sum is a NaN or, for single precision, an even tie at
// single precision (fpi::MaddEft). Packed and scalar single test both with one compare: per lane, dword 0 masked
// with 0x1FFFFFFF equal to 0x10000000 (the tie) or dword 1 masked with 0x7FF00000 equal to it (an all-ones
// exponent: NaN, or an infinity, which the thunk computes just as well). No vendor's FMA NaN rule and no tie
// correction is relied on.
void Emitter::EmitFma(ValueId v, bool single, bool packed) {
    const Inst& in = f_.insts[v];
    const bool sub = in.op == Op::FMsub || in.op == Op::FNmsub || in.op == Op::FMsubS || in.op == Op::FNmsubS ||
                     in.op == Op::PsMsub || in.op == Op::PsNmsub;
    const bool neg = in.op == Op::FNmadd || in.op == Op::FNmsub || in.op == Op::FNmaddS || in.op == Op::FNmsubS ||
                     in.op == Op::PsNmadd || in.op == Op::PsNmsub;
    const Location& l = a_.loc[v];
    const Xmm w = l.kind == LocKind::Vec ? X(l.reg) : TakeV();
    if (packed) {
        const int lane = in.op == Op::PsMadds0 ? 0 : in.op == Op::PsMadds1 ? 1 : -1;
        const Src s = Get(in.b);
        if (lane >= 0 && s.kind == SrcKind::Mem) g.vmovddup(w, CtxAddr(s.disp + 8 * lane, 64));
        else if (lane == 0) g.vmovddup(w, VReg(in.b));
        else if (lane == 1) {
            const Xmm c = VReg(in.b);
            g.vunpckhpd(w, c, c);
        } else LoadV(w, in.b);
        if (!SingleLane(in.b, lane == 0 ? 1 : lane == 1 ? 2 : 3)) {
            ConstOp(kConstBit27, [&](const Address& m) { g.vpaddq(w, w, m); });
            ConstOp(kConstMaskF0, [&](const Address& m) { g.vpand(w, w, m); });
        }
    } else if (single && !SingleLane(in.b, 1)) {
        const Src s = Get(in.b);
        if (s.kind == SrcKind::Imm) {
            MaterializeF64(w, Force25(s.imm));
        } else if (s.kind == SrcKind::Reg) {
            ConstOp(kConstBit27, [&](const Address& m) { g.vpaddq(w, X(s.reg), m); });
            ConstOp(kConstMaskF0, [&](const Address& m) { g.vpand(w, w, m); });
        } else {
            LoadV(w, in.b);
            ConstOp(kConstBit27, [&](const Address& m) { g.vpaddq(w, w, m); });
            ConstOp(kConstMaskF0, [&](const Address& m) { g.vpand(w, w, m); });
        }
    } else {
        LoadV(w, in.b);
    }
    const Src sa = Get(in.a);
    const Src sb = Get(in.c);
    if (sb.kind == SrcKind::Mem && sa.kind == SrcKind::Reg) {
        const VOperand bm = VRm(in.c);
        if (packed) {
            if (sub) g.vfmsub213pd(w, X(sa.reg), bm);
            else g.vfmadd213pd(w, X(sa.reg), bm);
        } else {
            if (sub) g.vfmsub213sd(w, X(sa.reg), bm);
            else g.vfmadd213sd(w, X(sa.reg), bm);
        }
    } else {
        const Xmm b = VReg(in.c);
        const VOperand a = VRm(in.a);
        if (packed) {
            if (sub) g.vfmsub132pd(w, b, a);
            else g.vfmadd132pd(w, b, a);
        } else {
            if (sub) g.vfmsub132sd(w, b, a);
            else g.vfmadd132sd(w, b, a);
        }
    }
    Label& cold = NewLabel();
    Label& resume = NewLabel();
    Label& done = NewLabel();
    if (single) {
        const Xmm t = TakeV();
        ConstOp(kConstTieMask, [&](const Address& m) { g.vpand(t, w, m); });
        ConstOp(kConstTieValue, [&](const Address& m) { g.vpcmpeqd(t, t, m); });
        if (packed) {
            g.vptest(t, t);
        } else {
            ConstOp(kConstLow64Ones, [&](const Address& m) { g.vptest(t, m); });
        }
        JccCold(5, cold);  // jnz
    } else {
        g.ucomisd(w, w);
        JccCold(10, cold);  // jp
    }
    g.L(resume);
    if (neg) ConstOp(kConstSignMask, [&](const Address& m) { g.vxorpd(w, w, m); });
    if (single) {
        if (packed) {
            g.vcvtpd2ps(w, w);
            g.vcvtps2pd(w, w);
        } else {
            g.vcvtsd2ss(w, w, w);
            g.vcvtss2sd(w, w, w);
        }
    }
    g.L(done);
    VDone(v, w);
    const int wid = w.getIdx();
    // The tie correction inline needs 3 temporaries besides w (and a 4th for a constant a, scalar only).
    const bool wTemp = l.kind != LocKind::Vec;
    const bool inlineTie = single && !(wTemp && !packed && Get(in.a).kind == SrcKind::Imm);
    Cold([this, &cold, &resume, &done, v, packed, sub, wid, wTemp, inlineTie] {
        g.L(cold);
        if (inlineTie) EmitFmaTie(v, packed, sub, X(wid), wTemp, resume);
        if (packed) CallThunkPair(v, X(wid));
        else CallThunkF64(v, X(wid));
        JmpHot(done);
    });
}

// The cold path of a single-precision madd whose sum s (in w, before negation and rounding) was flagged: a NaN lane
// falls through to the thunk (Poyo's NaN policy); otherwise each lane that is an even tie at single precision is
// corrected as fpi::MaddTie does, inline, and execution resumes at the negation / rounding. (An infinite lane was
// flagged too; it is no tie, so it is left as it is.) MaddTie's steps, each one SSE instruction under the guest
// MXCSR like the reference's Sse* calls: ap = s - bs, bp = s - ap, ndb = bp - bs, da = c25*a - ap (fused),
// err = da - ndb; scalar moves when err is nonzero and not NaN, packed (ps_madd_eft) when !(err == 0); the move adds
// +1 to s's bits when err and s have the same sign, else -1. bs = b, or -b for msub / nmsub; c25 = frC's lane(s) as
// EmitFma rounds them.
void Emitter::EmitFmaTie(ValueId v, bool packed, bool sub, const Xmm& w, bool wTemp, Label& resume) {
    const Inst& in = f_.insts[v];
    // Choose 4 distinct XMMs not overlapping w or operands (in.a, in.b, in.c); save any that are live across v.
    uint32_t prot = 1u << w.getIdx();
    for (ValueId u : {in.a, in.b, in.c}) {
        if (u < a_.loc.size() && a_.loc[u].kind == LocKind::Vec) prot |= 1u << a_.loc[u].reg;
    }
    const uint32_t liveV = v < a_.liveAcross.size() ? static_cast<uint32_t>(a_.liveAcross[v].vecRegs) : 0u;
    uint32_t avail = 0xFFFFu & ~prot;
    auto pickVec = [&]() -> int {
        uint32_t freeFirst = avail & ~liveV;
        uint32_t pool = freeFirst ? freeFirst : avail;
        static constexpr int kOrd[16] = {0, 1, 2, 15, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
        for (int id : kOrd) {
            if (pool & (1u << id)) {
                avail &= ~(1u << id);
                return id;
            }
        }
        Fatal("x64: EmitFmaTie out of XMMs");
    };
    const int id0 = pickVec(), id1 = pickVec(), id2 = pickVec(), id3 = pickVec();
    const uint64_t usedVec = (uint64_t{1} << id0) | (uint64_t{1} << id1) | (uint64_t{1} << id2) | (uint64_t{1} << id3);
    const uint64_t exclVec = wTemp ? (uint64_t{1} << w.getIdx()) : 0u;
    const ColdSave cs = BeginColdSave(v, (uint64_t{1} << kRax) | (uint64_t{1} << kRcx), usedVec, 0, exclVec);
    // Provide id3 to VRm(in.a) / MaterializeF64 if in.a is a constant.
    vFree_ = 1u << id3;
    vTaken_ = 0;
    vProtect_ = 0xFFFFu;
    vSavedCount_ = 0;
    iFree_ = (1u << kRax) | (1u << kRcx);
    iTaken_ = 0;
    iProtect_ = kAllocIntMask;
    iSavedCount_ = 0;
    const Xmm t0 = X(id0), t1 = X(id1), t2 = X(id2);
    Label& thunk = NewLabel();
    Label& retResume = NewLabel();
    if (packed) {
        g.vcmpunordpd(t0, w, w);
        g.vmovmskpd(eax, t0);
        g.test(eax, eax);
        g.jnz(thunk);
    } else {
        g.ucomisd(w, w);
        g.jp(thunk);
        g.movq(rax, w);
        g.mov(ecx, eax);
        g.and_(ecx, 0x1FFFFFFF);
        g.cmp(ecx, 0x10000000);
        g.jne(retResume);  // an infinity
    }
    // bs: b's operand as it is, or in t0 (negated, or a constant).
    const Src sb = Get(in.c);
    VOperand bs;
    if (sub || sb.kind == SrcKind::Imm) {
        LoadV(t0, in.c);
        if (sub) ConstOp(kConstSignMask, [&](const Address& m) { g.vxorpd(t0, t0, m); });
        bs = t0;
    } else if (sb.kind == SrcKind::Reg) {
        bs = X(sb.reg);
    } else {
        bs = CtxAddr(sb.disp, packed ? 128 : 64);
    }
    if (packed) {
        g.vsubpd(t1, w, bs);   // ap
        g.vsubpd(t2, w, t1);   // bp
        g.vsubpd(t2, t2, bs);  // ndb
    } else {
        g.vsubsd(t1, w, bs);
        g.vsubsd(t2, w, t1);
        g.vsubsd(t2, t2, bs);
    }
    // c25 into t0 (bs is dead), as EmitFma made it.
    const int lane = in.op == Op::PsMadds0 ? 0 : in.op == Op::PsMadds1 ? 1 : -1;
    if (packed) {
        LoadLanes(t0, in.b, lane);
        if (!SingleLane(in.b, lane == 0 ? 1 : lane == 1 ? 2 : 3)) {
            ConstOp(kConstBit27, [&](const Address& m) { g.vpaddq(t0, t0, m); });
            ConstOp(kConstMaskF0, [&](const Address& m) { g.vpand(t0, t0, m); });
        }
    } else if (!SingleLane(in.b, 1)) {
        const Src sc = Get(in.b);
        if (sc.kind == SrcKind::Imm) {
            MaterializeF64(t0, Force25(sc.imm));
        } else {
            if (sc.kind == SrcKind::Reg) g.movq(rax, X(sc.reg));
            else g.mov(rax, CtxAddr(sc.disp, 64));
            g.add(rax, 0x8000000);
            g.and_(rax, 0xF0000000u);
            g.movq(t0, rax);
        }
    } else {
        LoadV(t0, in.b);
    }
    const VOperand a = VRm(in.a);
    if (packed) {
        g.vfmsub231pd(t1, t0, a);  // da = c25 * a - ap
        g.vsubpd(t1, t1, t2);      // err
        g.vxorpd(t2, t2, t2);
        g.vcmpneqpd(t2, t1, t2);   // !(err == 0): NaN included
        g.vpsllq(t0, w, 35);
        ConstOp(kConstSignMask, [&](const Address& m) { g.vpcmpeqq(t0, t0, m); });  // the tie lanes
        g.vpand(t2, t2, t0);       // lanes to move
        g.vpxor(t1, t1, w);
        g.vpxor(t0, t0, t0);
        g.vpcmpgtq(t1, t0, t1);    // err and s differ in sign: -1, else 0
        g.vpcmpeqd(t0, t0, t0);
        g.vpsrlq(t0, t0, 63);
        g.vpor(t1, t1, t0);        // -1 or +1
        g.vpand(t1, t1, t2);
        g.vpaddq(w, w, t1);
    } else {
        g.vfmsub231sd(t1, t0, a);
        g.vsubsd(t1, t1, t2);
        g.vxorpd(t2, t2, t2);
        g.ucomisd(t1, t2);
        g.jp(retResume);  // err NaN
        g.je(retResume);  // err zero
        g.movq(rax, w);
        g.movq(rcx, t1);
        g.xor_(rcx, rax);
        g.sar(rcx, 63);
        g.or_(rcx, 1);
        g.add(rax, rcx);
        g.movq(w, rax);
    }
    g.L(retResume);
    EndColdSave(cs);
    JmpHot(resume);
    g.L(thunk);
    EndColdSave(cs);
}

void Emitter::EmitCmpF(ValueId v) {
    const Inst& in = f_.insts[v];
    const bool hi = in.op == Op::PsCmp1;
    // Low (or high) lane of a in a register; b as a register or an m64.
    Xmm a = Xmm(0);
    {
        const Src s = Get(in.a);
        if (s.kind == SrcKind::Reg && !hi) {
            a = X(s.reg);
        } else if (s.kind == SrcKind::Reg) {
            a = TakeV();
            g.movhlps(a, X(s.reg));
        } else if (s.kind == SrcKind::Mem) {
            a = TakeV();
            g.movsd(a, CtxAddr(s.disp + (hi ? 8 : 0), 64));
        } else {
            a = TakeV();
            MaterializeF64(a, s.imm);
        }
    }
    Xmm bt = Xmm(0);
    Address bm = qword[rbx];
    bool bMem = false;
    {
        const Src s = Get(in.b);
        if (s.kind == SrcKind::Reg && !hi) {
            bt = X(s.reg);
        } else if (s.kind == SrcKind::Reg) {
            bt = TakeV();
            g.movhlps(bt, X(s.reg));
        } else if (s.kind == SrcKind::Mem) {
            bm = CtxAddr(s.disp + (hi ? 8 : 0), 64);
            bMem = true;
        } else {
            bt = TakeV();
            MaterializeF64(bt, s.imm);
        }
    }
    const Reg64 r = Res(v);
    g.mov(r, qword[rip]);
    FixData(ConstData(kConstCrvTable + 8 * isa::kCrEq));
    if (bMem) g.ucomisd(a, bm);
    else g.ucomisd(a, bt);
    g.cmovb(r, qword[rip]);
    FixData(ConstData(kConstCrvTable + 8 * isa::kCrLt));
    g.cmova(r, qword[rip]);
    FixData(ConstData(kConstCrvTable + 8 * isa::kCrGt));
    g.cmovp(r, qword[rip]);
    FixData(ConstData(kConstCrvTable + 8 * isa::kCrSo));
    Done(v, r);
}

void Emitter::EmitSingleToDouble(ValueId v) {
    const Inst& in = f_.insts[v];
    const Xmm w = VRes(v);
    if (in.flags & kFlagNoSnan) {
        const Src s = Get(in.a);
        if (s.kind == SrcKind::Mem) {
            g.cvtss2sd(w, CtxAddr(s.disp, 32));
        } else {
            const Reg64 t0 = InReg(in.a);
            g.movd(w, t0.cvt32());
            g.cvtss2sd(w, w);
        }
        VDone(v, w);
        return;
    }
    const Reg64 t0 = InReg(in.a);
    const Reg64 t1 = TakeI();
    Label& nan = NewLabel();
    Label& done = NewLabel();
    g.mov(t1.cvt32(), t0.cvt32());
    g.and_(t1.cvt32(), 0x7FFFFFFF);
    g.cmp(t1.cvt32(), 0x7F800000);
    JccCold(7, nan);  // ja
    g.movd(w, t0.cvt32());
    g.cvtss2sd(w, w);
    g.L(done);
    VDone(v, w);
    const int wid = w.getIdx();
    const int t0id = t0.getIdx();
    Cold([this, &nan, &done, v, wid, t0id] {
        g.L(nan);
        const ColdSave cs = BeginColdSave(v, (uint64_t{1} << kRax) | (uint64_t{1} << kRcx) | (uint64_t{1} << kRdx), 0);
        if (t0id != kRax) g.mov(eax, R32(t0id));
        CallCode(Helper(kStubSingleNaN));
        g.movq(X(wid), rdx);
        EndColdSave(cs);
        JmpHot(done);
    });
}

void Emitter::EmitDoubleToSingle(ValueId v) {
    const Inst& in = f_.insts[v];
    const Reg64 r = Res(v);
    if (in.flags & kFlagNoSnan) {
        const Src s = Get(in.a);
        if (s.kind == SrcKind::Imm) {
            g.mov(r.cvt32(), isa::ConvertToSingle(BitCast<double>(s.imm)));
        } else {
            const Xmm t = TakeV();
            g.xorps(t, t);
            if (s.kind == SrcKind::Reg) g.cvtsd2ss(t, X(s.reg));
            else g.cvtsd2ss(t, CtxAddr(s.disp, 64));
            g.movd(r.cvt32(), t);
        }
        Done(v, r);
        return;
    }
    const Reg64 t1 = TakeI(), t2 = TakeI();
    const Src s = Get(in.a);
    if (s.kind == SrcKind::Reg) g.movq(r, X(s.reg));
    else if (s.kind == SrcKind::Mem) g.mov(r, CtxAddr(s.disp, 64));
    else g.mov(r, s.imm);
    Label& slow = NewLabel();
    Label& join = NewLabel();
    g.mov(t1, r);
    g.shr(t1, 52);
    g.and_(t1.cvt32(), 0x7FF);
    g.lea(t2.cvt32(), ptr[t1 - 874]);
    g.cmp(t2.cvt32(), 896 - 874);  // only biased exponents [874, 896] denormalize; +-0.0 stays on the fast path
    JccCold(6, slow);  // jbe
    g.mov(t2, r);
    g.shr(t2, 32);
    g.and_(t2.cvt32(), 0xC0000000u);
    g.shr(r, 29);
    g.and_(r.cvt32(), 0x3FFFFFFF);
    g.or_(r.cvt32(), t2.cvt32());
    g.L(join);
    Done(v, r);
    const int rid = r.getIdx(), t1id = t1.getIdx();
    Cold([this, &slow, &join, v, rid, t1id] {
        g.L(slow);
        const ColdSave cs = BeginColdSave(v, (uint64_t{1} << kRax) | (uint64_t{1} << kRcx) | (uint64_t{1} << kRdx), 0,
                                          uint64_t{1} << rid);
        // Move (r -> rax, t1 -> ecx) alias-free (rid and t1id are distinct).
        if (rid == kRcx && t1id == kRax) {
            g.xchg(rax, rcx);
        } else if (t1id == kRax) {
            g.mov(ecx, eax);
            g.mov(rax, R64(rid));
        } else {
            if (rid != kRax) g.mov(rax, R64(rid));
            if (t1id != kRcx) g.mov(ecx, R32(t1id));
        }
        CallCode(Helper(kStubDoubleToSingle));
        if (rid != kRax) g.mov(R32(rid), eax);
        EndColdSave(cs);
        JmpHot(join);
    });
}

void Emitter::EmitFRsqrte(ValueId v) {
    const Inst& in = f_.insts[v];
    const Xmm w = VRes(v);
    const Reg64 t0 = TakeI(), t1 = TakeI(), t2 = TakeI(), t3 = TakeI();
    const Src s = Get(in.a);
    if (s.kind == SrcKind::Reg) g.movq(t0, X(s.reg));
    else if (s.kind == SrcKind::Mem) g.mov(t0, CtxAddr(s.disp, 64));
    else g.mov(t0, s.imm);
    Label& cold = NewLabel();
    Label& done = NewLabel();
    // Positive normal doubles: sign = 0 and 1 <= exp <= 2046 ((bits >> 52) - 1 <= 0x7FD).
    g.mov(t2, t0);
    g.shr(t2, 52);
    g.lea(t1.cvt32(), ptr[t2 - 1]);
    g.cmp(t1.cvt32(), 0x7FD);
    JccCold(7, cold);  // ja
    g.mov(t1.cvt32(), 0xBFC);
    g.sub(t1.cvt32(), t2.cvt32());
    g.shr(t1.cvt32(), 1);
    g.shl(t1, 52);
    g.shr(t0, 37);
    g.movzx(t2.cvt32(), R16(t0.getIdx()));
    g.mov(t3.cvt32(), t2.cvt32());
    g.shr(t3.cvt32(), 11);
    g.and_(t2.cvt32(), 0x7FF);
    g.lea(t0, ptr[rip]);
    FixData(ConstData(kConstFrsqrteTable));
    g.imul(t2.cvt32(), dword[t0 + t3 * 8 + 4]);
    g.add(t2.cvt32(), dword[t0 + t3 * 8]);
    g.movsxd(t2, t2.cvt32());
    g.shl(t2, 26);
    g.or_(t1, t2);
    g.movq(w, t1);
    g.L(done);
    VDone(v, w);
    const int wid = w.getIdx();
    Cold([this, &cold, &done, v, wid] {
        g.L(cold);
        CallThunkF64(v, X(wid));
        JmpHot(done);
    });
}

void Emitter::EmitFRes(ValueId v) {
    const Inst& in = f_.insts[v];
    const Xmm w = VRes(v);
    const Reg64 t0 = TakeI(), t1 = TakeI(), t2 = TakeI(), t3 = TakeI();
    const Src s = Get(in.a);
    if (s.kind == SrcKind::Reg) g.movq(t0, X(s.reg));
    else if (s.kind == SrcKind::Mem) g.mov(t0, CtxAddr(s.disp, 64));
    else g.mov(t0, s.imm);
    Label& cold = NewLabel();
    Label& done = NewLabel();
    // Normal doubles with biased exponent in [895, 1148] (fp_tables.cpp FRes).
    g.mov(t2, t0);
    g.shr(t2, 52);
    g.mov(t3.cvt32(), t2.cvt32());
    g.and_(t3.cvt32(), 0x7FF);
    g.lea(t1.cvt32(), ptr[t3 - 895]);
    g.cmp(t1.cvt32(), 1148 - 895);
    JccCold(7, cold);  // ja
    g.mov(t1.cvt32(), 0x7FD);
    g.sub(t1.cvt32(), t3.cvt32());
    g.and_(t2.cvt32(), 0x800);
    g.or_(t1.cvt32(), t2.cvt32());
    g.shl(t1, 52);
    g.shr(t0, 37);
    g.and_(t0.cvt32(), 0x7FFF);
    g.mov(t3.cvt32(), t0.cvt32());
    g.shr(t3.cvt32(), 10);
    g.and_(t0.cvt32(), 0x3FF);
    g.lea(t2, ptr[rip]);
    FixData(ConstData(kConstFresTable));
    g.imul(t0.cvt32(), dword[t2 + t3 * 8 + 4]);
    g.add(t0.cvt32(), 1);
    g.shr(t0.cvt32(), 1);
    g.mov(t2.cvt32(), dword[t2 + t3 * 8]);
    g.sub(t2.cvt32(), t0.cvt32());
    g.movsxd(t2, t2.cvt32());
    g.shl(t2, 29);
    g.or_(t1, t2);
    g.movq(w, t1);
    g.L(done);
    VDone(v, w);
    const int wid = w.getIdx();
    Cold([this, &cold, &done, v, wid] {
        g.L(cold);
        CallThunkF64(v, X(wid));
        JmpHot(done);
    });
}

}  // namespace poyo::backend::x64
