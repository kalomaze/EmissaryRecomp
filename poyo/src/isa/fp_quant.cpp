// Poyo: quantized paired-single loads and stores (fp.h). Ground truth: Brawl Online's Jit64, Jit_LoadStorePaired.cpp
// (psq_lXX: GenQuantizedLoad then CVTPS2PD; psq_stXX: CVTSD2SS / CVTPD2PS then GenQuantizedStore) and
// Jit64AsmCommon.cpp QuantizedMemoryRoutines; for rA = 0 (FALLBACK_IF(!a)) Interpreter_LoadStorePaired.cpp.
#include "isa/fp_internal.h"

namespace poyo::isa {

using namespace fpi;

namespace {

constexpr uint32_t kFloat = 0, kU8 = 4, kU16 = 5, kS8 = 6, kS16 = 7;

// Bytes per value (Jit64AsmCommon.cpp `sizes`, in bytes); 0 for the illegal types 1-3.
constexpr uint32_t kSize[8] = {4, 0, 0, 0, 1, 2, 1, 2};

// m_quantizeTableS / m_dequantizeTableS (JitAsmCommon.cpp) and the Interpreter's m_quantizeTable / m_dequantizeTable:
// scale s (6-bit two's complement) stores x * 2^s and loads x * 2^-s. Exact powers of two as singles.
POYO_FORCE_INLINE float QuantizeFactor(uint32_t scale) noexcept {
    const int s = (scale & 0x20u) ? static_cast<int>(scale & 0x3Fu) - 64 : static_cast<int>(scale & 0x3Fu);
    return Flt(static_cast<uint32_t>(127 + s) << 23);
}
POYO_FORCE_INLINE float DequantizeFactor(uint32_t scale) noexcept {
    const int s = (scale & 0x20u) ? static_cast<int>(scale & 0x3Fu) - 64 : static_cast<int>(scale & 0x3Fu);
    return Flt(static_cast<uint32_t>(127 - s) << 23);
}

POYO_FORCE_INLINE uint32_t LoadBe32(const uint8_t* p) noexcept {
    return (uint32_t{p[0]} << 24) | (uint32_t{p[1]} << 16) | (uint32_t{p[2]} << 8) | p[3];
}
POYO_FORCE_INLINE void StoreBe32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v >> 24);
    p[1] = static_cast<uint8_t>(v >> 16);
    p[2] = static_cast<uint8_t>(v >> 8);
    p[3] = static_cast<uint8_t>(v);
}

// One integer element as the int the load converts (zero- or sign-extended).
POYO_FORCE_INLINE int32_t LoadInt(const uint8_t* p, uint32_t type) noexcept {
    switch (type) {
    case kU8: return p[0];
    case kS8: return static_cast<int8_t>(p[0]);
    case kU16: return (int32_t{p[0]} << 8) | p[1];
    default: return static_cast<int16_t>((uint16_t{p[0]} << 8) | p[1]);
    }
}

POYO_FORCE_INLINE void StoreInt(uint8_t* p, int32_t v, uint32_t type) noexcept {
    if (type == kU8 || type == kS8) {
        p[0] = static_cast<uint8_t>(v);
    } else {
        p[0] = static_cast<uint8_t>(v >> 8);
        p[1] = static_cast<uint8_t>(v);
    }
}

// CVTSI2SS / CVTDQ2PS of an 8- or 16-bit integer (exact), MULSS / MULPS by 2^-s (exact: |x| >= 2^-31 or 0, at most
// 65535 * 2^32), CVTPS2PD (exact). Identical in the Interpreter (float(T(value)) * m_dequantizeTable[ld_scale]).
POYO_FORCE_INLINE double Dequantize(int32_t v, uint32_t scale) noexcept {
    return static_cast<double>(static_cast<float>(v) * DequantizeFactor(scale));
}

POYO_FORCE_INLINE int32_t TypeMin(uint32_t type) noexcept {
    return type == kS8 ? -128 : type == kS16 ? -32768 : 0;
}
POYO_FORCE_INLINE int32_t TypeMax(uint32_t type) noexcept {
    return type == kU8 ? 255 : type == kS8 ? 127 : type == kU16 ? 65535 : 32767;
}

// W=1 (GenQuantizedStore single): MULSS, MAXSS(x, min) (x when x > min, else min: a NaN gives min), MINSS(x, max),
// CVTTSS2SI.
POYO_FORCE_INLINE int32_t QuantizeOne(float s, uint32_t type, uint32_t scale) noexcept {
    float x = SseMulSs(s, QuantizeFactor(scale));
    const float lo = static_cast<float>(TypeMin(type)), hi = static_cast<float>(TypeMax(type));
    x = x > lo ? x : lo;
    x = x < hi ? x : hi;
    return static_cast<int32_t>(x);  // truncation; x is in [lo, hi]
}

// W=0 (GenQuantizedStore paired): MULPS, MINPS(x, 65535) (a NaN gives 65535), CVTTPS2DQ (truncation, anything below
// -2^31 gives 0x80000000), then PACKSSDW+PACKUSWB (u8), PACKSSDW+PACKSSWB (s8), PACKUSDW (u16), PACKSSDW (s16): each
// a saturation, so together a clamp to the type's range.
POYO_FORCE_INLINE int32_t QuantizePairLane(float s, uint32_t type, uint32_t scale) noexcept {
    float x = SseMulSs(s, QuantizeFactor(scale));
    x = x < 65535.0f ? x : 65535.0f;
    const int32_t i = x < -2147483648.0f ? INT32_MIN : static_cast<int32_t>(x);
    const int32_t lo = TypeMin(type), hi = TypeMax(type);
    return i < lo ? lo : i > hi ? hi : i;
}

// The Interpreter's ScaleAndClamp: float(ps) * m_quantizeTable[st_scale], std::clamp, SType(x). std::clamp passes a
// NaN through and SType(NaN) is CVTTSS2SI's 0x80000000 cut to the type: 0 for every type.
POYO_FORCE_INLINE int32_t QuantizeInterp(double ps, uint32_t type, uint32_t scale) noexcept {
    const float x = SseMulSs(Flt(CvtSdSsBits(ps)), QuantizeFactor(scale));
    const float lo = static_cast<float>(TypeMin(type)), hi = static_cast<float>(TypeMax(type));
    if (x != x) return 0;
    const float c = x < lo ? lo : hi < x ? hi : x;
    return static_cast<int32_t>(c);
}

}  // namespace

uint32_t PsqLoadSize(uint32_t type, bool w) { return kSize[type & 7u] * (w ? 1u : 2u); }

Pair PsqLoadValue(const uint8_t* bytes, uint32_t type, uint32_t scale, bool w) {
    type &= 7u;
    if (type == kFloat) {
        // GenQuantizedLoadFloat (UNPCKLPS with m_one for W=1), then CVTPS2PD: exact, a signaling NaN quieted.
        const double ps0 = CvtSsSdBits(LoadBe32(bytes));
        return {ps0, w ? 1.0 : CvtSsSdBits(LoadBe32(bytes + 4))};
    }
    if (kSize[type] == 0) return {0.0, 0.0};
    const double ps0 = Dequantize(LoadInt(bytes, type), scale);
    return {ps0, w ? 1.0 : Dequantize(LoadInt(bytes + kSize[type], type), scale)};
}

uint32_t PsqStoreValue(uint8_t* bytes, Pair value, uint32_t type, uint32_t scale, bool w) {
    type &= 7u;
    if (kSize[type] == 0) return 0;
    // CVTSD2SS (W=1) / CVTPD2PS (W=0) of the register.
    const float s0 = Flt(CvtSdSsBits(value.ps0));
    const float s1 = Flt(CvtSdSsBits(value.ps1));
    if (type == kFloat) {
        StoreBe32(bytes, BitsF(s0));
        if (!w) StoreBe32(bytes + 4, BitsF(s1));
        return w ? 4 : 8;
    }
    const uint32_t size = kSize[type];
    if (w) {
        StoreInt(bytes, QuantizeOne(s0, type, scale), type);
        return size;
    }
    StoreInt(bytes, QuantizePairLane(s0, type, scale), type);
    StoreInt(bytes + size, QuantizePairLane(s1, type, scale), type);
    return 2 * size;
}

Pair PsqLoadValueInterp(const uint8_t* bytes, uint32_t type, uint32_t scale, bool w) {
    type &= 7u;
    if (type == kFloat) {  // ConvertToDouble: a signaling NaN stays signaling
        const double ps0 = ConvertToDouble(LoadBe32(bytes));
        return {ps0, w ? 1.0 : ConvertToDouble(LoadBe32(bytes + 4))};
    }
    return PsqLoadValue(bytes, type, scale, w);  // integer loads are the same (and types 1-3 give {0, 0})
}

uint32_t PsqStoreValueInterp(uint8_t* bytes, Pair value, uint32_t type, uint32_t scale, bool w) {
    type &= 7u;
    if (kSize[type] == 0) return 0;
    if (type == kFloat) {
        StoreBe32(bytes, ConvertToSingleFtz(value.ps0));
        if (!w) StoreBe32(bytes + 4, ConvertToSingleFtz(value.ps1));
        return w ? 4 : 8;
    }
    const uint32_t size = kSize[type];
    StoreInt(bytes, QuantizeInterp(value.ps0, type, scale), type);
    if (w) return size;
    StoreInt(bytes + size, QuantizeInterp(value.ps1, type, scale), type);
    return 2 * size;
}

}  // namespace poyo::isa
