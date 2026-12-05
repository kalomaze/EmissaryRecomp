// Poyo x86-64 backend: quantized paired-single loads and stores (psq_l / psq_st and their forms) and the StoreReg
// of a GQR (jit_abi.h "GQR table").
//
// Semantics are isa::PsqLoadValue / PsqStoreValue (src/isa/fp_quant.cpp), which are Jit64's own sequences, so the
// native code below is those same instructions under the guest MXCSR (bit-identical by construction):
//   - float loads: the big-endian singles widened by CVTPS2PD / CVTSS2SD (exact, a signaling NaN quieted); W=1: ps1 =
//     1.0. Float stores: CVTPD2PS / CVTSD2SS of the register (guest rounding, FTZ, NaN quieted), stored big-endian.
//   - integer loads: the element zero- or sign-extended, CVTSI2SD, times 2^-scale in double. The reference computes
//     float(v) * 2^-s in single precision and widens; both products are exact (at most 16 significant bits, magnitude
//     in [2^-31, 2^48]), so they are the same double in every rounding mode with or without FTZ.
//   - integer stores: CVTSD2SS / CVTPD2PS, MULSS / MULPS by 2^scale, then W=1: MAXSS(x, min), MINSS(x, max),
//     CVTTSS2SI; W=0: MINPS(x, 65535), CVTTPS2DQ and saturating packs (PACKSSDW, then PACKSSWB / PACKUSWB for bytes;
//     u16 clamps below at 0 with PCMPGTD + PAND instead of SSE4.1's PACKUSDW). A NaN gives the type's minimum (W=1) or
//     maximum (W=0) exactly as Jit64.
//   - types 1-3 (illegal): loads give {0.0, 0.0} and read nothing, stores write nothing (the Interpreter's choice).
// PsqLoadK / PsqStoreK are straight-line code. PsqLoad / PsqStore (GQR known only at run time) test the type inline,
// do a float access inline, and call a shared stub (kStubPsq*) for everything else; the stubs dispatch on the type,
// compute the scale factor from the GQR and preserve every allocatable register, so no live value is spilled.
#include "backend/x64/x64_internal.h"

#include "base/base.h"
#include "mem/layout.h"

namespace poyo::backend::x64 {

using namespace regs;
using namespace poyo::ir;
using CodeGenerator = CodeWriter;

namespace {

constexpr int32_t kPolicy = static_cast<int32_t>(layout::kPolicyOffset);
constexpr int32_t kDirty = static_cast<int32_t>(layout::kDirtyOffset);
constexpr uint32_t kMask = layout::kWindowMask;

constexpr uint32_t kU8 = 4, kU16 = 5, kS8 = 6, kS16 = 7;
constexpr uint32_t kElemSize[8] = {4, 0, 0, 0, 1, 2, 1, 2};
constexpr uint32_t k65535F = 0x477FFF00u;  // 65535.0f
constexpr uint64_t kOneD = 0x3FF0000000000000ull;

int Scale6(uint32_t scale) { return (scale & 0x20u) ? static_cast<int>(scale & 0x3Fu) - 64 : static_cast<int>(scale & 0x3Fu); }
uint64_t DequantBits(uint32_t scale) { return static_cast<uint64_t>(1023 - Scale6(scale)) << 52; }  // 2^-s, double
uint32_t QuantBitsF(uint32_t scale) { return static_cast<uint32_t>(127 + Scale6(scale)) << 23; }    // 2^s, single
uint32_t LoBitsF(uint32_t type) { return BitCast<uint32_t>(type == kS8 ? -128.0f : type == kS16 ? -32768.0f : 0.0f); }
uint32_t HiBitsF(uint32_t type) {
    return BitCast<uint32_t>(type == kU8 ? 255.0f : type == kS8 ? 127.0f : type == kU16 ? 65535.0f : 32767.0f);
}

// One integer element at `at`, zero- or sign-extended into dst.
void LoadElem(CodeGenerator& g, const Reg32& dst, const RegExp& at, uint32_t type) {
    switch (type) {
        case kU8: g.movzx(dst, byte[at]); break;
        case kS8: g.movsx(dst, byte[at]); break;
        default:
            g.movzx(dst, word[at]);
            g.rol(Reg16(dst.getIdx()), 8);
            if (type == kS16) g.movsx(dst, Reg16(dst.getIdx()));
            break;
    }
}

// x = {e0 * f, W ? 1.0 : e1 * f} with f = the double factor in `f` (or 1 when f is null); t is a scratch xmm.
void IntPair(CodeGenerator& g, const Xmm& x, const Xmm& t, const Xmm* f, bool w, const Reg32& e0 = ecx,
             const Reg32& e1 = edx, const Reg64& oneTmp = r11) {
    g.xorps(x, x);  // CVTSI2SD writes only the low lane: no dependency on x's old value
    g.cvtsi2sd(x, e0);
    if (!w) {
        g.xorps(t, t);
        g.cvtsi2sd(t, e1);
        g.unpcklpd(x, t);
        if (f) {
            g.unpcklpd(*f, *f);
            g.mulpd(x, *f);
        }
        return;
    }
    if (f) g.mulsd(x, *f);
    g.mov(oneTmp, kOneD);
    g.movq(t, oneTmp);
    g.unpcklpd(x, t);
}

// The quantized integer(s) of the singles in x (W=1: lane 0; W=0: lanes 0 and 1), already rounded from the register,
// into `dst` as the value to store in host order (big-endian meaning: the first element in the high bytes). f: the
// single factor 2^scale (broadcast for W=0), or null for scale 0. t, t2: scratch xmms. Returns the store size.
uint32_t Quantize(CodeGenerator& g, const CpuFeatures& cpu, const Xmm& x, const Xmm* f, const Xmm& t, const Xmm& t2,
                  uint32_t type, bool w, const Reg64& dst = r11, const Reg32& immTmp = eax) {
    const uint32_t size = kElemSize[type];
    const Reg32 dst32 = dst.cvt32();
    const int did = dst.getIdx();
    if (w) {
        if (f) g.mulss(x, *f);
        if (LoBitsF(type) == 0) {
            g.xorps(t, t);
        } else {
            g.mov(immTmp, LoBitsF(type));
            g.movd(t, immTmp);
        }
        g.maxss(x, t);  // x > min ? x : min (a NaN gives min)
        g.mov(immTmp, HiBitsF(type));
        g.movd(t, immTmp);
        g.minss(x, t);  // x < max ? x : max
        g.cvttss2si(dst32, x);
        if (size == 1) g.movzx(dst32, R8(did));
        else g.movzx(dst32, R16(did));
        return size;
    }
    if (f) g.mulps(x, *f);
    g.mov(immTmp, k65535F);
    g.movd(t, immTmp);
    g.shufps(t, t, 0);
    g.minps(x, t);  // a NaN lane gives 65535
    g.cvttps2dq(x, x);
    switch (type) {
        case kS16:
            g.packssdw(x, x);
            break;
        case kS8:
            g.packssdw(x, x);
            g.packsswb(x, x);
            break;
        case kU8:
            g.packssdw(x, x);
            g.packuswb(x, x);
            break;
        default:  // u16: the lanes are <= 65535 already; SSE4.1 packusdw saturates < 0 to 0 and gathers words 0 & 2
            if (cpu.sse41) {
                if (cpu.avx) g.vpackusdw(x, x, x);
                else g.packusdw(x, x);
            } else {
                g.movdqa(t, x);
                g.pxor(t2, t2);
                g.pcmpgtd(t, t2);
                g.pand(x, t);
                g.pshuflw(x, x, 0x08);
            }
            break;
    }
    g.movd(dst32, x);
    if (size == 1) {
        g.rol(R16(did), 8);  // [e0, e1] in memory order: e0 is the high byte of the 16-bit value
        g.movzx(dst32, R16(did));
        return 2;
    }
    g.rol(dst32, 16);
    return 4;
}

// The big-endian single(s) at `at` in host order: W=0 dst = the first single in the low half, the second in the high
// half (ready for MOVQ + CVTPS2PD); W=1 dst32 = the single.
void FloatLoadBits(CodeGenerator& g, const RegExp& at, bool w, bool movbe, const Reg64& dst = rcx) {
    if (!w) {
        if (movbe) {
            g.movbe(dst, qword[at]);
        } else {
            g.mov(dst, qword[at]);
            g.bswap(dst);
        }
        g.rol(dst, 32);  // the first single in the low half
    } else if (movbe) {
        g.movbe(dst.cvt32(), dword[at]);
    } else {
        g.mov(dst.cvt32(), dword[at]);
        g.bswap(dst.cvt32());
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Regions

void Emitter::EmitPsqLoadNative(ValueId v) {
    const Inst& in = f_.insts[v];
    const bool w = in.imm & 1;
    const bool movbe = cfg_.features.movbe;
    if (in.op == Op::PsqLoadK) {
        const uint32_t type = static_cast<uint32_t>(in.imm >> 1) & 7u, scale = static_cast<uint32_t>(in.imm >> 4) & 63u;
        if (type == 0) return EmitPsqLoadFloat(v);
        const Xmm x = VRes(v);
        if (kElemSize[type] == 0) {
            g.xorps(x, x);
            VDone(v, x);
            return;
        }
        const Src sa = Get(in.a);
        const Reg64 tAddr = sa.kind == SrcKind::Imm ? rax : TakeI();
        if (sa.kind != SrcKind::Imm) Canon(tAddr.cvt32(), in.a, kMask);
        const RegExp at = sa.kind == SrcKind::Imm ? r15 + static_cast<int32_t>(sa.imm & kMask) : r15 + tAddr;
        const Reg64 t0 = TakeI();
        const Reg64 t1 = (!w || scale != 0) ? TakeI() : t0;
        LoadElem(g, t0.cvt32(), at, type);
        if (!w) LoadElem(g, t1.cvt32(), at + static_cast<int32_t>(kElemSize[type]), type);
        const Xmm t = TakeV();
        if (scale == 0) {
            IntPair(g, x, t, nullptr, w, t0.cvt32(), t1.cvt32(), t1);
        } else {
            const Xmm f = TakeV();
            const Reg64 tOne = w ? t1 : TakeI();
            g.mov(tOne, DequantBits(scale));
            g.movq(f, tOne);
            IntPair(g, x, t, &f, w, t0.cvt32(), t1.cvt32(), tOne);
        }
        VDone(v, x);
        return;
    }
    // PsqLoad: the GQR's load type (bits 16-18) decides; a float pair inline, anything else in the stub.
    const Xmm x = VRes(v);
    const Reg64 tAddr = TakeI(), tGqr = TakeI();
    Canon(tAddr.cvt32(), in.a, kMask);
    LoadI(tGqr, in.b);
    Label& cold = NewLabel();
    Label& done = NewLabel();
    g.test(tGqr.cvt32(), 0x70000);
    JccCold(5, cold);  // jnz
    if (!w && cfg_.features.ssse3) {
        EmitPsqLoadFloatW0(x, qword[r15 + tAddr]);
    } else {
        FloatLoadBits(g, r15 + tAddr, w, movbe, tGqr);
        if (!w) {
            g.movq(x, tGqr);
            g.cvtps2pd(x, x);
        } else {
            g.movd(x, tGqr.cvt32());
            g.cvtss2sd(x, x);
            ConstOp(kConstOne, [&](const Address& a) { g.unpcklpd(x, a); });
        }
    }
    g.L(done);
    VDone(v, x);
    const int xid = x.getIdx(), aid = tAddr.getIdx(), gid = tGqr.getIdx();
    Cold([this, &cold, &done, v, w, xid, aid, gid] {
        g.L(cold);  // tAddr = canonical address, tGqr = the GQR value (both intact: the branch came first)
        const ColdSave cs = BeginColdSave(v, kClassicIntTemps,
                                          (uint64_t{1} << 0) | (uint64_t{1} << 1) | (uint64_t{1} << 2), 0,
                                          uint64_t{1} << xid);
        // Move (tAddr -> eax, tGqr -> ecx) alias-free (aid and gid are distinct).
        if (aid == kRcx && gid == kRax) {
            g.xchg(rax, rcx);
        } else if (gid == kRax) {
            g.mov(ecx, eax);
            g.mov(eax, R32(aid));
        } else {
            if (aid != kRax) g.mov(eax, R32(aid));
            if (gid != kRcx) g.mov(ecx, R32(gid));
        }
        CallCode(Helper(w ? kStubPsqLoad1 : kStubPsqLoad0));
        if (xid != 0) g.movapd(X(xid), xmm0);
        EndColdSave(cs);
        JmpHot(done);
    });
}

void Emitter::EmitPsqStoreNative(ValueId v) {
    const Inst& in = f_.insts[v];
    const bool w = in.imm & 1;
    if (in.op == Op::PsqStoreK) {
        const uint32_t type = static_cast<uint32_t>(in.imm >> 1) & 7u, scale = static_cast<uint32_t>(in.imm >> 4) & 63u;
        if (type == 0) return EmitPsqStoreFloat(v);
        if (kElemSize[type] == 0) return;  // illegal type: nothing is stored (no dirty mark either)
        // t0 = the register rounded to single(s) (the value is a register or memory operand, never a constant).
        const Xmm t0 = TakeV(), t1 = TakeV(), t2 = TakeV();
        const Reg64 tPrep = TakeI(), tImm = TakeI();
        const Src s = Get(in.b);
        if (w) {
            if (s.kind == SrcKind::Reg) g.cvtsd2ss(t0, X(s.reg));
            else g.cvtsd2ss(t0, CtxAddr(s.disp, 64));
        } else {
            if (s.kind == SrcKind::Reg) g.cvtpd2ps(t0, X(s.reg));
            else g.cvtpd2ps(t0, CtxAddr(s.disp, 128));
        }
        uint32_t size;
        if (scale == 0) {
            size = Quantize(g, cfg_.features, t0, nullptr, t1, t2, type, w, tPrep, tImm.cvt32());
        } else {
            const Xmm t3 = TakeV();
            g.mov(tImm.cvt32(), QuantBitsF(scale));
            g.movd(t3, tImm.cvt32());
            if (!w) g.shufps(t3, t3, 0);
            size = Quantize(g, cfg_.features, t0, &t3, t1, t2, type, w, tPrep, tImm.cvt32());
        }
        // Release tImm before EmitStore so EmitStore has more free temps (only tPrep carries the value into EmitStore).
        if (iSavedCount_ == 0) {
            iTaken_ &= ~(1u << tImm.getIdx());
            iFree_ |= 1u << tImm.getIdx();
        }
        EmitStore(v, size, tPrep.getIdx());
        return;
    }
    // PsqStore: the GQR's store type (bits 0-2) decides; a float store inline, anything else in the stub.
    Label& cold = NewLabel();
    Label& done = NewLabel();
    const Src sg = Get(in.c);
    if (sg.kind == SrcKind::Reg) {
        g.test(R32(sg.reg), 7);
        JccCold(5, cold);  // jnz
    } else if (sg.kind == SrcKind::Mem) {
        g.test(CtxAddr(sg.disp, 32), 7);
        JccCold(5, cold);  // jnz
    } else if (sg.imm & 7) {
        JmpCold(cold);
    }
    EmitPsqStoreFloat(v);
    RestoreInstTemps();  // EmitPsqStoreFloat took temps after JccCold: restore before shared done label
    g.L(done);
    Cold([this, &cold, &done, v, w] {
        const Inst& si = f_.insts[v];
        g.L(cold);
        const ColdSave cs = BeginColdSave(v, kClassicIntTemps,
                                          (uint64_t{1} << 0) | (uint64_t{1} << 1) | (uint64_t{1} << 2));
        // LoadV for V128 never uses GPRs (never an immediate); BeginColdSave preserved xmm0 without modifying regs.
        LoadV(xmm0, si.b);
        const Src sgv = Get(si.c);
        if (!(sgv.kind == SrcKind::Reg && sgv.reg == kR11)) {
            LoadAddr(r11, si.a);
            LoadI(rcx, si.c);
        } else {
            uint32_t addrMask = 0;
            if (si.a < a_.loc.size() && a_.loc[si.a].kind == LocKind::Int) addrMask |= 1u << a_.loc[si.a].reg;
            if (!(addrMask & (1u << kRcx))) {
                g.mov(ecx, r11d);
                LoadAddr(r11, si.a);
            } else {
                g.mov(eax, r11d);
                LoadAddr(r11, si.a);
                g.mov(ecx, eax);
            }
        }
        CallCode(Helper(w ? kStubPsqStore1 : kStubPsqStore0));
        EndColdSave(cs);
        JmpHot(done);
    });
}

void Emitter::EmitPsqUnpack(ValueId v) {
    const Inst& in = f_.insts[v];
    const Xmm x = VRes(v);
    const Src s = Get(in.a);
    if (in.op == Op::PsqUnpackF64) {
        if (s.kind == SrcKind::Reg) {
            g.movq(x, R64(s.reg));
        } else if (s.kind == SrcKind::Mem) {
            g.movq(x, CtxAddr(s.disp, 64));
        } else {
            const Reg64 t = TakeI();
            g.mov(t, s.imm);
            g.movq(x, t);
        }
        g.pshufd(x, x, 0x01);  // swap dword 0 (ps1) and dword 1 (ps0) so low 64 bits hold {ps0, ps1}
        g.cvtps2pd(x, x);
    } else {
        if (s.kind == SrcKind::Reg) {
            g.movd(x, R32(s.reg));
        } else if (s.kind == SrcKind::Mem) {
            g.movd(x, CtxAddr(s.disp, 32));
        } else {
            const Reg64 t = TakeI();
            g.mov(t.cvt32(), static_cast<uint32_t>(s.imm));
            g.movd(x, t.cvt32());
        }
        g.cvtss2sd(x, x);
        ConstOp(kConstOne, [&](const Address& a) { g.unpcklpd(x, a); });
    }
    VDone(v, x);
}

void Emitter::EmitPsqPack(ValueId v) {
    const Inst& in = f_.insts[v];
    const Reg64 r = Res(v);
    const Xmm t = TakeV();
    if (in.op == Op::PsqPackF64) {
        g.cvtpd2ps(t, VRm(in.a));
        g.movq(r, t);
        g.rol(r, 32);  // big-endian order: ps0 in high 32 bits, ps1 in low 32 bits
    } else {
        const Src s = Get(in.a);
        if (s.kind == SrcKind::Reg) g.cvtsd2ss(t, X(s.reg));
        else g.cvtsd2ss(t, CtxAddr(s.disp, 64));
        g.movd(r.cvt32(), t);
    }
    Done(v, r);
}

void Emitter::EmitGqrStore(ValueId v, uint32_t n) {
    const Inst& in = f_.insts[v];
    const Reg reg = n < 8 ? GqrReg(n) : (n == 8 ? GprReg(2) : GprReg(13));
    const uint32_t tableOff = n < 8 ? env_.stubs.gqrTable + 8 * n : env_.stubs.sdaTable + 8 * (n - 8);
    const int32_t d = Disp(RegStateOffset(reg));
    const Src s = Get(in.a);
    const Reg64 t = TakeI();
    if (s.kind == SrcKind::Imm) {
        g.mov(dword[rbx + d], static_cast<uint32_t>(s.imm));
        g.mov(t.cvt32(), static_cast<uint32_t>(s.imm));
    } else {
        const Reg64 r = InReg(in.a);
        g.mov(dword[rbx + d], r.cvt32());
        g.mov(t.cvt32(), r.cvt32());
    }
    // ((v ^ value[n]) & mask[n]) != 0: the runtime must hear about it before the region goes on.
    g.xor_(t.cvt32(), dword[rip]);
    FixData(tableOff);
    g.test(dword[rip], t.cvt32());
    FixData(tableOff + 4);
    Label& cold = NewLabel();
    Label& done = NewLabel();
    JccCold(5, cold);  // jnz
    g.L(done);
    Cold([this, &cold, &done, v, n] {
        g.L(cold);
        const ColdSave cs = BeginColdSave(v, kClassicIntTemps, 0);
        g.mov(ecx, n);
        CallCode(Helper(kStubGqrWrite));
        EndColdSave(cs);
        JmpHot(done);
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Stubs

void EmitPsqStubs(Asm& s, const CpuFeatures& cpu, uint32_t helpers[kStubCount]) {
    CodeGenerator& g = s.g;
    for (int wi = 0; wi < 2; ++wi) {
        const bool w = wi != 0;
        // --- load: eax = canonical address, ecx = GQR -> xmm0.
        helpers[w ? kStubPsqLoad1 : kStubPsqLoad0] = s.Pos();
        {
            Label flt, ints, perType[4];
            g.mov(edx, ecx);
            g.shr(edx, 16);
            g.and_(edx, 7);
            g.cmp(edx, 4);
            g.jae(ints);
            g.test(edx, edx);
            g.jz(flt);
            g.xorps(xmm0, xmm0);  // types 1-3: {0, 0}, nothing read
            g.ret();
            g.L(flt);
            FloatLoadBits(g, r15 + rax, w, cpu.movbe);
            if (!w) {
                g.movq(xmm0, rcx);
                g.cvtps2pd(xmm0, xmm0);
            } else {
                g.movd(xmm0, ecx);
                g.cvtss2sd(xmm0, xmm0);
                g.mov(r11, kOneD);
                g.movq(xmm1, r11);
                g.unpcklpd(xmm0, xmm1);
            }
            g.ret();
            g.L(ints);
            // xmm1 = 2^-s: s = the 6-bit two's complement scale in bits 24-29, double bits (1023 - s) << 52.
            g.mov(r11d, ecx);
            g.shl(r11d, 2);
            g.sar(r11d, 26);
            g.neg(r11d);
            g.add(r11d, 1023);
            g.shl(r11, 52);
            g.movq(xmm1, r11);
            g.cmp(edx, kU16);
            g.jb(perType[0]);
            g.je(perType[1]);
            g.cmp(edx, kS8);
            g.je(perType[2]);
            g.jmp(perType[3]);
            const uint32_t types[4] = {kU8, kU16, kS8, kS16};
            for (int k = 0; k < 4; ++k) {
                g.L(perType[k]);
                const uint32_t t = types[k];
                if (!w) LoadElem(g, edx, r15 + rax + static_cast<int32_t>(kElemSize[t]), t);
                LoadElem(g, ecx, r15 + rax, t);
                IntPair(g, xmm0, xmm2, &xmm1, w);
                g.ret();
            }
        }
        // --- store: r11d = guest address, xmm0 = the pair, ecx = GQR.
        helpers[w ? kStubPsqStore1 : kStubPsqStore0] = s.Pos();
        {
            Label ints, none, perType[4], store[4];
            g.mov(edx, ecx);
            g.and_(edx, 7);
            g.cmp(edx, 4);
            g.jae(ints);
            g.test(edx, edx);
            g.jnz(none);
            // float: rax = the value in host order
            if (!w) {
                g.cvtpd2ps(xmm0, xmm0);
                g.movq(rax, xmm0);
                g.rol(rax, 32);
                g.jmp(store[3]);
            } else {
                g.cvtsd2ss(xmm0, xmm0);
                g.movd(eax, xmm0);
                g.jmp(store[2]);
            }
            g.L(none);
            g.ret();  // types 1-3: nothing stored
            g.L(ints);
            if (!w) g.cvtpd2ps(xmm0, xmm0);
            else g.cvtsd2ss(xmm0, xmm0);
            // xmm1 = 2^s as a single: (127 + s) << 23 with s from bits 8-13 (broadcast for W=0)
            g.mov(eax, ecx);
            g.shl(eax, 18);
            g.sar(eax, 26);
            g.add(eax, 127);
            g.shl(eax, 23);
            g.movd(xmm1, eax);
            if (!w) g.shufps(xmm1, xmm1, 0);
            if (!w) g.mulps(xmm0, xmm1);
            else g.mulss(xmm0, xmm1);
            g.cmp(edx, kU16);
            g.jb(perType[0]);
            g.je(perType[1]);
            g.cmp(edx, kS8);
            g.je(perType[2]);
            g.jmp(perType[3]);
            // The value is in r11 after Quantize; the store paths below take it in rax and the address in r11.
            const uint32_t types[4] = {kU8, kU16, kS8, kS16};
            for (int k = 0; k < 4; ++k) {
                g.L(perType[k]);
                g.mov(ecx, r11d);  // keep the address (Quantize writes r11)
                const uint32_t size = Quantize(g, cpu, xmm0, nullptr, xmm1, xmm2, types[k], w);
                g.mov(rax, r11);
                g.mov(r11d, ecx);
                g.jmp(store[size == 1 ? 0 : size == 2 ? 1 : 2]);
            }
            // rax = value (host order), r11d = guest address: the region store's fast path, else the store helper.
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t size = 1u << i;
                Label slow;
                g.L(store[i]);
                g.mov(ecx, r11d);
                g.and_(ecx, kMask);
                if (size > 1) {
                    g.test(cl, static_cast<uint8_t>(size - 1));
                    g.jnz(slow);
                }
                g.mov(edx, ecx);
                g.shr(edx, 12);
                g.cmp(byte[r15 + rdx + kPolicy], 0);
                g.jne(slow);
                switch (size) {
                    case 1: g.mov(byte[r15 + rcx], al); break;
                    case 2:
                        g.rol(ax, 8);
                        g.mov(word[r15 + rcx], ax);
                        break;
                    case 4:
                        g.bswap(eax);
                        g.mov(dword[r15 + rcx], eax);
                        break;
                    default:
                        g.bswap(rax);
                        g.mov(qword[r15 + rcx], rax);
                        break;
                }
                g.shr(ecx, 6);
                g.mov(byte[r15 + rcx + kDirty], 1);
                g.ret();
                g.L(slow);
                s.JmpCode(helpers[kStubStore1 + i]);  // returns to our caller
            }
        }
    }
}

}  // namespace poyo::backend::x64
