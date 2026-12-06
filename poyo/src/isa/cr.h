// Poyo: condition register fields in the 64-bit "crv" encoding (State::cr), exactly as Brawl Online's Dolphin keeps
// them (Source/Core/Core/PowerPC/ConditionRegister.h), so a compare is a subtraction and the IR, the interpreter and both
// backends share one representation. For a field value v:
//   LT  bit 62 of v
//   GT  v > 0 (signed)
//   EQ  the low 32 bits of v are 0
//   SO  bit 59 of v
// A compare (and a record form) stores its operands' 64-bit difference (sign- or zero-extended) and nothing else, as
// Jit64 does: XER[SO] is never copied, and a negative difference reads SO set (bits 59 and 62 are both sign copies).
// That is not the architecture, but it is what the other machines in a Brawl Online session compute, and Brawl's OS
// saves CR (mfcr) into thread contexts in RAM. (wiicompiled's "exact SO", bit 59 != bit 62, differs from Dolphin after
// every negative compare; the oracle shows Jit64 reading SO = LT.) Any field value from a nibble: CrvEncode (Dolphin's
// ConditionRegister::PPCToInternal). The packed word (mfcr, mtcrf, CR logic): CrvPack / CrvUnpack.
#pragma once

#include "base/base.h"

#include <cstdint>

namespace poyo::isa {

// CR field nibble bits (LT 8, GT 4, EQ 2, SO 1), as in the packed CR, and bit indices inside a field.
inline constexpr uint32_t kCrLt = 0x8u, kCrGt = 0x4u, kCrEq = 0x2u, kCrSo = 0x1u;
inline constexpr uint32_t kCrBitLt = 0u, kCrBitGt = 1u, kCrBitEq = 2u, kCrBitSo = 3u;

// The field value of a 4-bit CR field.
constexpr int64_t CrvEncode(uint32_t nibble) noexcept {
    uint64_t v = uint64_t{1} << 32;                          // ConditionRegister::PPCToInternal
    v |= uint64_t{(nibble & kCrSo) != 0} << 59;
    v |= uint64_t{(nibble & kCrEq) == 0};                   // EQ clear: a nonzero low word
    v |= uint64_t{(nibble & kCrGt) == 0} << 63;             // GT clear: negative
    v |= uint64_t{(nibble & kCrLt) != 0} << 62;
    return static_cast<int64_t>(v);
}

// CrvEncode of every nibble, for values only known at run time (one load instead of the bit work).
inline constexpr int64_t kCrvTable[16] = {
    CrvEncode(0),  CrvEncode(1),  CrvEncode(2),  CrvEncode(3),  CrvEncode(4),  CrvEncode(5),
    CrvEncode(6),  CrvEncode(7),  CrvEncode(8),  CrvEncode(9),  CrvEncode(10), CrvEncode(11),
    CrvEncode(12), CrvEncode(13), CrvEncode(14), CrvEncode(15)};
POYO_FORCE_INLINE constexpr int64_t CrvFromNibble(uint32_t nibble) noexcept { return kCrvTable[nibble & 0xFu]; }

inline constexpr int64_t kCrvLt = CrvEncode(kCrLt);
inline constexpr int64_t kCrvGt = CrvEncode(kCrGt);
inline constexpr int64_t kCrvEq = CrvEncode(kCrEq);
inline constexpr int64_t kCrvSo = CrvEncode(kCrSo);

POYO_FORCE_INLINE constexpr bool CrvLt(int64_t v) noexcept { return ((static_cast<uint64_t>(v) >> 62) & 1u) != 0; }
POYO_FORCE_INLINE constexpr bool CrvGt(int64_t v) noexcept { return v > 0; }
POYO_FORCE_INLINE constexpr bool CrvEq(int64_t v) noexcept { return static_cast<uint32_t>(v) == 0; }
POYO_FORCE_INLINE constexpr bool CrvSo(int64_t v) noexcept { return ((static_cast<uint64_t>(v) >> 59) & 1u) != 0; }

// The field's 4-bit value.
POYO_FORCE_INLINE constexpr uint32_t CrvNibble(int64_t v) noexcept {
    return (uint32_t{CrvLt(v)} << 3) | (uint32_t{CrvGt(v)} << 2) | (uint32_t{CrvEq(v)} << 1) | uint32_t{CrvSo(v)};
}

// One bit of a field, numbered as in the CR (0 LT, 1 GT, 2 EQ, 3 SO).
POYO_FORCE_INLINE constexpr bool CrvBit(int64_t v, uint32_t bit) noexcept {
    return ((CrvNibble(v) >> (3u - (bit & 3u))) & 1u) != 0;
}

// The field with one bit (0 LT .. 3 SO) set or cleared.
POYO_FORCE_INLINE constexpr int64_t CrvWithBit(int64_t v, uint32_t bit, bool set) noexcept {
    const uint32_t mask = 0x8u >> (bit & 3u);
    const uint32_t nibble = CrvNibble(v);
    return CrvFromNibble(set ? (nibble | mask) : (nibble & ~mask));
}

// A field value with SO set.
POYO_FORCE_INLINE constexpr int64_t CrvWithSo(int64_t v) noexcept { return CrvFromNibble(CrvNibble(v) | 1u); }

// cmp / cmpi (signed), cmpl / cmpli (unsigned) and the record forms (a result against 0): the 64-bit difference
// (Jit64's ComputeRC / cmpXX; XER[SO] is not copied).
POYO_FORCE_INLINE constexpr int64_t CrvCompare(int32_t a, int32_t b) noexcept {
    return static_cast<int64_t>(a) - static_cast<int64_t>(b);
}
POYO_FORCE_INLINE constexpr int64_t CrvCompare(uint32_t a, uint32_t b) noexcept {
    return static_cast<int64_t>(static_cast<uint64_t>(a) - static_cast<uint64_t>(b));
}

// fcmpu / fcmpo / ps_cmp*: unordered (a NaN operand) is SO alone.
POYO_FORCE_INLINE int64_t CrvCompareFloat(double a, double b) noexcept {
    return a < b ? kCrvLt : a > b ? kCrvGt : a == b ? kCrvEq : kCrvSo;
}

// The packed 32-bit CR (cr0 in the top nibble) from its eight fields, and back.
POYO_FORCE_INLINE constexpr uint32_t CrvPack(const int64_t (&f)[8]) noexcept {
    uint32_t cr = 0;
    for (uint32_t i = 0; i < 8; ++i) cr |= CrvNibble(f[i]) << ((7u - i) * 4u);
    return cr;
}
POYO_FORCE_INLINE constexpr void CrvUnpack(uint32_t cr, int64_t (&f)[8]) noexcept {
    for (uint32_t i = 0; i < 8; ++i) f[i] = CrvFromNibble(cr >> ((7u - i) * 4u));
}

// A bit of the packed CR, numbered as BI / crbA (0 = cr0 LT .. 31 = cr7 SO), read from the fields.
POYO_FORCE_INLINE constexpr bool CrvGetBit(const int64_t (&f)[8], uint32_t bi) noexcept {
    return CrvBit(f[(bi >> 2) & 7u], bi & 3u);
}
POYO_FORCE_INLINE constexpr void CrvSetBit(int64_t (&f)[8], uint32_t bi, bool set) noexcept {
    int64_t& field = f[(bi >> 2) & 7u];
    field = CrvWithBit(field, bi & 3u, set);
}

// crand / cror / crxor / ... on two CR bits. `op` numbering: 0 crnor, 1 crandc, 2 crxor, 3 crnand, 4 crand,
// 5 creqv, 6 crorc, 7 cror (isa::CrLogicOp maps an Opcode to it).
POYO_FORCE_INLINE constexpr bool CrvLogic(uint32_t op, bool a, bool b) noexcept {
    switch (op & 7u) {
        case 0: return !(a || b);
        case 1: return a && !b;
        case 2: return a != b;
        case 3: return !(a && b);
        case 4: return a && b;
        case 5: return a == b;
        case 6: return a || !b;  // crorc complements crbB
        default: return a || b;
    }
}

}  // namespace poyo::isa
