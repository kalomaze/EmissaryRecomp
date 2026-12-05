// Poyo AArch64 backend: the quantized load / store helpers for GQRs known only at run time (a64_compile.h
// kStubPsq*). The arithmetic is the regions' own (a64_compile.cpp "quantized memory" says why each step equals
// isa::PsqLoadValue / PsqStoreValue), with the type and scale read from the GQR instead of the instruction.
#include "backend/a64/a64_compile.h"

#include "backend/common/thunks.h"
#include "mem/layout.h"
#include "runtime/jit_abi.h"

namespace poyo::a64 {
namespace {

constexpr uint32_t kThunkArea = abi::ScratchOffset(abi::kSlotThunkArgs);
constexpr uint32_t kU8 = 4, kU16 = 5, kS8 = 6, kS16 = 7;
constexpr uint8_t kFmovOne = 0x70;  // FMOV #1.0

// One integer element of `type` at [x15, #off] into w (zero- or sign-extended).
void LoadElem(Emitter& e, R w, uint32_t type, uint32_t off) {
    switch (type) {
        case kU8: e.LdSt(LS::LDRB, w, 15, off); break;
        case kS8: e.LdSt(LS::LDRSB_W, w, 15, off); break;
        default:
            e.LdSt(LS::LDRH, w, 15, off);
            e.Rev16(false, w, w);
            if (type == kS16) e.Sxth(false, w, w);
            break;
    }
}

// dst = the quantized value of the single in s: truncated, clamped to [w14, w15]; a NaN gives w14 (nanToMin) or w15.
void ClampToType(Emitter& e, R dst, V s, bool nanToMin) {
    e.Fcvtzs(false, FSize::S, dst, s);  // saturating truncation; NaN gives 0 (fixed below)
    e.CmpReg(false, dst, 14);
    e.Csel(false, dst, 14, dst, Cond::LT);
    e.CmpReg(false, dst, 15);
    e.Csel(false, dst, 15, dst, Cond::GT);
    e.Fcmp(FSize::S, s, s);
    e.Csel(false, dst, nanToMin ? 14 : 15, dst, Cond::VS);
}

// Branch-to-stub helper: B to an earlier position of the same emitter.
void BTo(Emitter& e, uint32_t target) { e.BRel(static_cast<int64_t>(target) - static_cast<int64_t>(e.Pos())); }

// The tiny / smallest-normal single test of the low word of x (not NaN): EQ when tiny.
void TinyTest(Emitter& e, R x, R t) {
    e.LslImm(false, t, x, 1);
    e.SubImm(false, t, t, 1);
    e.TstImm(false, t, 0xFF000000u);
}

}  // namespace

void EmitPsqStubs(Emitter& e, backend::StubOffsets& out) {
    for (int wi = 0; wi < 2; ++wi) {
        const bool w = wi != 0;
        // ---- load: w16 = canonical address, w17 = GQR -> v31.
        out.helpers[w ? kStubPsqLoad1 : kStubPsqLoad0] = e.Pos();
        {
            const Label ints = e.NewLabel(), flt = e.NewLabel();
            e.Ubfx(false, 12, 17, 16, 3);
            e.CmpImm(false, 12, 4);
            e.BCond(Cond::HS, ints);
            e.Cbz(false, 12, flt);
            e.Movi2DZero(31);  // types 1-3: {0, 0}, nothing read
            e.Ret();
            e.Bind(flt);
            if (!w) {
                e.LdStReg(LS::LDR_D, 31, kMem, 16);
                e.Rev32_8B(31, 31);
                e.Fcvtl2D(31, 31);
            } else {
                e.LdStReg(LS::LDR_S, 31, kMem, 16);
                e.Rev32_8B(31, 31);
                e.FcvtDS(31, 31);
                e.FmovImm(FSize::D, 30, kFmovOne);
                e.InsD(31, 1, 30, 0);
            }
            e.Ret();
            e.Bind(ints);
            // d30 (or v30.2d for W=0) = 2^-s: double bits (1023 - s) << 52, s = the signed 6-bit scale in bits 24-29.
            e.Sbfx(false, 13, 17, 24, 6);
            e.MovImm32(14, 1023);
            e.SubReg(false, 14, 14, 13);
            e.LslImm(true, 14, 14, 52);
            if (!w)
                e.DupDFromGpr(30, 14);
            else
                e.FmovFromGpr(FSize::D, 30, 14);
            e.AddReg(true, 15, kMem, 16);
            Label perType[4];
            for (Label& l : perType) l = e.NewLabel();
            e.CmpImm(false, 12, kU16);
            e.BCond(Cond::LO, perType[0]);
            e.BCond(Cond::EQ, perType[1]);
            e.CmpImm(false, 12, kS8);
            e.BCond(Cond::EQ, perType[2]);
            e.B(perType[3]);
            const uint32_t types[4] = {kU8, kU16, kS8, kS16};
            for (int k = 0; k < 4; ++k) {
                e.Bind(perType[k]);
                const uint32_t t = types[k];
                if (!w) {
                    if (t == kU8 || t == kS8) {
                        e.LdSt(LS::LDRH, 13, 15, 0);
                        e.FmovFromGpr(FSize::S, 31, 13);
                        if (t == kU8) {
                            e.Uxtl8H(31, 31);
                            e.Uxtl4S(31, 31);
                            e.Uxtl2D(31, 31);
                        } else {
                            e.Sxtl8H(31, 31);
                            e.Sxtl4S(31, 31);
                            e.Sxtl2D(31, 31);
                        }
                    } else {
                        e.LdSt(LS::LDR_S, 31, 15, 0);
                        e.Rev16_8B(31, 31);
                        if (t == kU16) {
                            e.Uxtl4S(31, 31);
                            e.Uxtl2D(31, 31);
                        } else {
                            e.Sxtl4S(31, 31);
                            e.Sxtl2D(31, 31);
                        }
                    }
                    e.Scvtf2D(31, 31);
                    e.Fmul2D(31, 31, 30);
                } else {
                    LoadElem(e, 13, t, 0);
                    e.Scvtf(false, FSize::D, 31, 13);  // exact
                    e.Fmul(FSize::D, 31, 31, 30);      // exact (never tiny, never rounded)
                    e.FmovImm(FSize::D, 29, kFmovOne);
                    e.InsD(31, 1, 29, 0);
                }
                e.Ret();
            }
        }
        // ---- store: w16 = guest address, w17 = GQR, v31 = the pair.
        out.helpers[w ? kStubPsqStore1 : kStubPsqStore0] = e.Pos();
        {
            const Label ints = e.NewLabel(), none = e.NewLabel(), thunk = e.NewLabel();
            Label store[4];
            for (Label& l : store) l = e.NewLabel();
            e.AndImm(false, 12, 17, 7);
            e.CmpImm(false, 12, 4);
            e.BCond(Cond::HS, ints);
            e.Cbnz(false, 12, none);
            // float: guest-rounded singles; a tiny / smallest-normal one (x86 FTZ under the virtual NI) goes to the
            // thunk. A NaN converts as x86 does (sign, quiet bit, top payload bits: FPCR.DN is clear).
            if (!w) {
                e.Fcvtn2S(30, 31);
                e.FmovToGpr(FSize::D, 17, 30);
                TinyTest(e, 17, 13);
                e.BCond(Cond::EQ, thunk);
                e.LsrImm(true, 14, 17, 32);
                TinyTest(e, 14, 13);
                e.BCond(Cond::EQ, thunk);
                e.RorImm(true, 17, 17, 32);  // host order: the first single in the high half
                e.B(store[3]);
            } else {
                e.FcvtSD(30, 31);
                e.FmovToGpr(FSize::S, 17, 30);
                TinyTest(e, 17, 13);
                e.BCond(Cond::EQ, thunk);
                e.B(store[2]);
            }
            e.Bind(none);
            e.Ret();  // types 1-3: nothing stored
            e.Bind(ints);
            // s29 (or v29.2s for W=0) = 2^s: single bits (127 + s) << 23, s the signed 6-bit scale in bits 8-13.
            e.Sbfx(false, 13, 17, 8, 6);
            e.AddImm(false, 13, 13, 127);
            e.LslImm(false, 13, 13, 23);
            if (!w) {
                e.Dup2SFromGpr(29, 13);
                e.Fcvtn2S(30, 31);
                e.Fmul2S(30, 30, 29);
                e.Fcmeq2S(28, 30, 30);  // ~0 iff ordered, 0 iff NaN (W=0: NaN -> hi)
                e.Fcvtzs2S(30, 30);
            } else {
                e.FmovFromGpr(FSize::S, 29, 13);
                e.FcvtSD(30, 31);
                e.Fmul(FSize::S, 30, 30, 29);
            }
            Label perType[4];
            for (Label& l : perType) l = e.NewLabel();
            e.CmpImm(false, 12, kU16);
            e.BCond(Cond::LO, perType[0]);
            e.BCond(Cond::EQ, perType[1]);
            e.CmpImm(false, 12, kS8);
            e.BCond(Cond::EQ, perType[2]);
            e.B(perType[3]);
            const uint32_t types[4] = {kU8, kU16, kS8, kS16};
            for (int k = 0; k < 4; ++k) {
                e.Bind(perType[k]);
                const uint32_t t = types[k], es = (t == kU8 || t == kS8) ? 1u : 2u;
                const int32_t lo = t == kS8 ? -128 : t == kS16 ? -32768 : 0;
                const uint32_t hi = t == kU8 ? 255u : t == kS8 ? 127u : t == kU16 ? 65535u : 32767u;
                if (w) {
                    e.MovImm32(14, static_cast<uint32_t>(lo));
                    e.MovImm32(15, hi);
                    ClampToType(e, 13, 30, true);
                    e.Mov(false, 17, 13);
                    e.B(store[es == 1 ? 0 : 1]);
                } else {
                    e.MovImm32(15, hi);
                    e.Dup2SFromGpr(29, 15);
                    e.Bsl16B(28, 30, 29);
                    if (t == kU16) {
                        e.Sqxtun4H(30, 28);
                    } else if (t == kS16) {
                        e.Sqxtn4H(30, 28);
                    } else if (t == kU8) {
                        e.Sqxtn4H(30, 28);
                        e.Sqxtun8B(30, 30);
                    } else {
                        e.Sqxtn4H(30, 28);
                        e.Sqxtn8B(30, 30);
                    }
                    e.FmovToGpr(FSize::S, 17, 30);
                    if (es == 1)
                        e.Rev16(false, 17, 17);
                    else
                        e.RorImm(false, 17, 17, 16);
                    e.B(store[es == 1 ? 1 : 2]);
                }
            }
            // x17 = value (host order), w16 = guest address: the region store's fast path, else the store helper.
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t size = 1u << i;
                const Label slow = e.NewLabel();
                e.Bind(store[i]);
                e.AndImm(false, 13, 16, layout::kWindowMask);
                if (size == 8) {
                    e.AndImm(false, 14, 13, 63);
                    e.CmpImm(false, 14, 56);
                    e.BCond(Cond::HI, slow);
                } else if (size > 1) {
                    e.TstImm(false, 13, size - 1);
                    e.BCond(Cond::NE, slow);
                }
                e.LsrImm(false, 14, 13, layout::kPolicyShift);
                e.LdStReg(LS::LDRB, 14, kPol, 14);
                e.Cbnz(false, 14, slow);
                switch (size) {
                    case 1: e.LdStReg(LS::STRB, 17, kMem, 13); break;
                    case 2:
                        e.Rev16(false, 14, 17);
                        e.LdStReg(LS::STRH, 14, kMem, 13);
                        break;
                    case 4:
                        e.Rev(false, 14, 17);
                        e.LdStReg(LS::STR_W, 14, kMem, 13);
                        break;
                    default:
                        e.Rev(true, 14, 17);
                        e.LdStReg(LS::STR_X, 14, kMem, 13);
                        break;
                }
                e.Movz(false, 14, 1);
                e.LsrImm(false, 13, 13, layout::kDirtyShift);
                e.LdStReg(LS::STRB, 14, kDirty, 13);
                e.Ret();
                e.Bind(slow);
                BTo(e, out.helpers[kStubStore1 + i]);  // returns to our caller (x30 untouched)
            }
            // A float store whose single is tiny: the whole store in C++ (PoyoThunkPsqStore applies the virtual
            // FTZ), every register the allocator may use saved. w17 was overwritten above: the GQR's store type is
            // 0 here and the thunk only reads type and scale, so pass type 0 (scale is unused for floats).
            e.Bind(thunk);
            constexpr uint32_t kInts = 112;              // x0-x11, x30 (13 slots, 16-aligned)
            constexpr uint32_t kSize = kInts + 32 * 16;  // + v0-v31
            e.LdSt(LS::STR_Q, 31, kCtx, kThunkArea);
            e.SubImm(true, SP, SP, kSize);
            for (uint32_t r = 0; r < 12; r += 2) e.LdStPair(LSP::STP_X, r, r + 1, SP, static_cast<int32_t>(8 * r));
            e.LdSt(LS::STR_X, 30, SP, 96);
            for (uint32_t v = 0; v < 32; v += 2) {
                if (kInts + 16 * v <= 1008) {
                    e.LdStPair(LSP::STP_Q, v, v + 1, SP, static_cast<int32_t>(kInts + 16 * v));
                } else {
                    e.LdSt(LS::STR_Q, v, SP, kInts + 16 * v);
                    e.LdSt(LS::STR_Q, v + 1, SP, kInts + 16 * (v + 1));
                }
            }
            e.Mov(true, 0, kCtx);
            e.AddImm(true, 1, kCtx, kThunkArea);
            e.Mov(false, 2, 16);
            e.Movz(false, 3, 0);
            e.Movz(false, 4, w ? 1 : 0);
            e.Movz(false, 5, 0);
            e.MovImm64Fixed(16, reinterpret_cast<uint64_t>(&PoyoThunkPsqStore));
            e.Blr(16);
            for (uint32_t v = 0; v < 32; v += 2) {
                if (kInts + 16 * v <= 1008) {
                    e.LdStPair(LSP::LDP_Q, v, v + 1, SP, static_cast<int32_t>(kInts + 16 * v));
                } else {
                    e.LdSt(LS::LDR_Q, v, SP, kInts + 16 * v);
                    e.LdSt(LS::LDR_Q, v + 1, SP, kInts + 16 * (v + 1));
                }
            }
            for (uint32_t r = 0; r < 12; r += 2) e.LdStPair(LSP::LDP_X, r, r + 1, SP, static_cast<int32_t>(8 * r));
            e.LdSt(LS::LDR_X, 30, SP, 96);
            e.AddImm(true, SP, SP, kSize);
            e.Ret();
        }
    }
}

}  // namespace poyo::a64
