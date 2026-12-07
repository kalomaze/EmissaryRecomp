#include "backend/a64/a64_emitter.h"

#include <bit>

namespace poyo::a64 {
namespace {

constexpr uint32_t Sf(bool x) { return x ? 0x80000000u : 0u; }
constexpr uint32_t Rd(uint32_t r) { return r & 31u; }
constexpr uint32_t Rn(uint32_t r) { return (r & 31u) << 5; }
constexpr uint32_t Rm(uint32_t r) { return (r & 31u) << 16; }
constexpr uint32_t Ra(uint32_t r) { return (r & 31u) << 10; }
constexpr uint32_t Ftype(FSize s) { return s == FSize::D ? 0x00400000u : 0u; }

bool IsMask(uint64_t v) { return v && ((v + 1) & v) == 0; }
bool IsShiftedMask(uint64_t v) { return v && IsMask((v - 1) | v); }
uint32_t Ctz(uint64_t v) { return static_cast<uint32_t>(std::countr_zero(v)); }
uint32_t CountTrailingOnes(uint64_t v) { return ~v ? Ctz(~v) : 64u; }
uint32_t CountLeadingOnes(uint64_t v) { return ~v ? static_cast<uint32_t>(std::countl_zero(~v)) : 64u; }

struct LSInfo {
    uint32_t uimm;   // unsigned-offset encoding
    uint32_t scale;  // log2 bytes
};
constexpr LSInfo kLS[] = {
    {0x39000000u, 0},  // STRB
    {0x39400000u, 0},  // LDRB
    {0x39C00000u, 0},  // LDRSB_W
    {0x39800000u, 0},  // LDRSB_X
    {0x79000000u, 1},  // STRH
    {0x79400000u, 1},  // LDRH
    {0x79C00000u, 1},  // LDRSH_W
    {0x79800000u, 1},  // LDRSH_X
    {0xB9000000u, 2},  // STR_W
    {0xB9400000u, 2},  // LDR_W
    {0xB9800000u, 2},  // LDRSW
    {0xF9000000u, 3},  // STR_X
    {0xF9400000u, 3},  // LDR_X
    {0xBD000000u, 2},  // STR_S
    {0xBD400000u, 2},  // LDR_S
    {0xFD000000u, 3},  // STR_D
    {0xFD400000u, 3},  // LDR_D
    {0x3D800000u, 4},  // STR_Q
    {0x3DC00000u, 4},  // LDR_Q
};

struct LSPInfo {
    uint32_t base;   // signed-offset form without the index bits
    uint32_t scale;  // log2 bytes
};
constexpr LSPInfo kLSP[] = {
    {0x28000000u, 2},  // STP_W
    {0x28400000u, 2},  // LDP_W
    {0xA8000000u, 3},  // STP_X
    {0xA8400000u, 3},  // LDP_X
    {0x2C000000u, 2},  // STP_S
    {0x2C400000u, 2},  // LDP_S
    {0x6C000000u, 3},  // STP_D
    {0x6C400000u, 3},  // LDP_D
    {0xAC000000u, 4},  // STP_Q
    {0xAC400000u, 4},  // LDP_Q
};

}  // namespace

void Emitter::Clear() {
    code_.clear();
    labelPos_.clear();
    fixups_.clear();
    error_ = nullptr;
    rangeError_ = false;
}

void Emitter::Bad(const char* why) {
    if (!error_) error_ = why;
    code_.push_back(0xD4200000u);  // brk #0
}

// ---------------------------------------------------------------------------------------------------------------
// labels

Label Emitter::NewLabel() {
    labelPos_.push_back(kUnbound);
    return Label{static_cast<uint32_t>(labelPos_.size() - 1)};
}

void Emitter::Bind(Label l) {
    if (!l.valid() || l.id >= labelPos_.size() || labelPos_[l.id] != kUnbound) return Bad("label bound twice");
    labelPos_[l.id] = Pos();
}

void Emitter::LabelRef(Fix kind, Label l, uint32_t word) {
    if (!l.valid() || l.id >= labelPos_.size()) return Bad("invalid label");
    fixups_.push_back(Fixup{Pos(), l.id, kind});
    code_.push_back(word);
}

bool Emitter::Finish() {
    for (const Fixup& f : fixups_) {
        const uint32_t target = labelPos_[f.label];
        if (target == kUnbound) {
            if (!error_) error_ = "unbound label";
            continue;
        }
        const int64_t delta = static_cast<int64_t>(target) - static_cast<int64_t>(f.pos);
        uint32_t& w = code_[f.pos / 4];
        bool inRange = false;
        switch (f.kind) {
            case Fix::B26:
                inRange = delta >= -(int64_t{1} << 27) && delta < (int64_t{1} << 27);
                w |= static_cast<uint32_t>(delta >> 2) & 0x03FFFFFFu;
                break;
            case Fix::Imm19:
                inRange = delta >= -(int64_t{1} << 20) && delta < (int64_t{1} << 20);
                w |= (static_cast<uint32_t>(delta >> 2) & 0x7FFFFu) << 5;
                break;
            case Fix::Imm14:
                inRange = delta >= -(int64_t{1} << 15) && delta < (int64_t{1} << 15);
                w |= (static_cast<uint32_t>(delta >> 2) & 0x3FFFu) << 5;
                break;
            case Fix::Adr21:
                inRange = delta >= -(int64_t{1} << 20) && delta < (int64_t{1} << 20);
                w |= ((static_cast<uint32_t>(delta) & 3u) << 29) | (((static_cast<uint32_t>(delta) >> 2) & 0x7FFFFu) << 5);
                break;
        }
        if (!inRange) {
            rangeError_ = true;
            if (!error_) error_ = "branch target out of range";
        }
    }
    fixups_.clear();
    return error_ == nullptr;
}

// ---------------------------------------------------------------------------------------------------------------
// integer arithmetic

void Emitter::AddSubImm(uint32_t base, bool x, R d, R n, uint32_t imm12, bool lsl12) {
    if (imm12 > 0xFFFu) return Bad("add/sub immediate out of range");
    Emit(base | Sf(x) | (lsl12 ? 0x00400000u : 0u) | (imm12 << 10) | Rn(n) | Rd(d));
}
void Emitter::AddImm(bool x, R d, R n, uint32_t imm12, bool lsl12) { AddSubImm(0x11000000u, x, d, n, imm12, lsl12); }
void Emitter::AddsImm(bool x, R d, R n, uint32_t imm12, bool lsl12) { AddSubImm(0x31000000u, x, d, n, imm12, lsl12); }
void Emitter::SubImm(bool x, R d, R n, uint32_t imm12, bool lsl12) { AddSubImm(0x51000000u, x, d, n, imm12, lsl12); }
void Emitter::SubsImm(bool x, R d, R n, uint32_t imm12, bool lsl12) { AddSubImm(0x71000000u, x, d, n, imm12, lsl12); }

bool Emitter::TryAddImm(bool x, R d, R n, int64_t imm) {
    const bool neg = imm < 0;
    const uint64_t mag = neg ? 0 - static_cast<uint64_t>(imm) : static_cast<uint64_t>(imm);
    if (!IsAddImm(mag)) return false;
    const bool hi = mag >= 0x1000u;
    const uint32_t field = static_cast<uint32_t>(hi ? mag >> 12 : mag);
    if (neg)
        SubImm(x, d, n, field, hi);
    else
        AddImm(x, d, n, field, hi);
    return true;
}

void Emitter::AddSubShifted(uint32_t base, bool x, R d, R n, R m, Shift s, uint32_t amount) {
    if (amount >= (x ? 64u : 32u) || s == Shift::ROR) return Bad("add/sub shift out of range");
    Emit(base | Sf(x) | (static_cast<uint32_t>(s) << 22) | Rm(m) | (amount << 10) | Rn(n) | Rd(d));
}
void Emitter::AddReg(bool x, R d, R n, R m, Shift s, uint32_t a) { AddSubShifted(0x0B000000u, x, d, n, m, s, a); }
void Emitter::AddsReg(bool x, R d, R n, R m, Shift s, uint32_t a) { AddSubShifted(0x2B000000u, x, d, n, m, s, a); }
void Emitter::SubReg(bool x, R d, R n, R m, Shift s, uint32_t a) { AddSubShifted(0x4B000000u, x, d, n, m, s, a); }
void Emitter::SubsReg(bool x, R d, R n, R m, Shift s, uint32_t a) { AddSubShifted(0x6B000000u, x, d, n, m, s, a); }

void Emitter::AddSubExt(uint32_t base, bool x, R d, R n, R m, Ext e, uint32_t amount) {
    if (amount > 4) return Bad("extend shift out of range");
    Emit(base | Sf(x) | Rm(m) | (static_cast<uint32_t>(e) << 13) | (amount << 10) | Rn(n) | Rd(d));
}
void Emitter::AddExt(bool x, R d, R n, R m, Ext e, uint32_t a) { AddSubExt(0x0B200000u, x, d, n, m, e, a); }
void Emitter::AddsExt(bool x, R d, R n, R m, Ext e, uint32_t a) { AddSubExt(0x2B200000u, x, d, n, m, e, a); }
void Emitter::SubExt(bool x, R d, R n, R m, Ext e, uint32_t a) { AddSubExt(0x4B200000u, x, d, n, m, e, a); }
void Emitter::SubsExt(bool x, R d, R n, R m, Ext e, uint32_t a) { AddSubExt(0x6B200000u, x, d, n, m, e, a); }

void Emitter::Adc(bool x, R d, R n, R m) { Emit(0x1A000000u | Sf(x) | Rm(m) | Rn(n) | Rd(d)); }
void Emitter::Adcs(bool x, R d, R n, R m) { Emit(0x3A000000u | Sf(x) | Rm(m) | Rn(n) | Rd(d)); }
void Emitter::Sbc(bool x, R d, R n, R m) { Emit(0x5A000000u | Sf(x) | Rm(m) | Rn(n) | Rd(d)); }
void Emitter::Sbcs(bool x, R d, R n, R m) { Emit(0x7A000000u | Sf(x) | Rm(m) | Rn(n) | Rd(d)); }

// ---------------------------------------------------------------------------------------------------------------
// logical

bool Emitter::EncodeLogicalImm(uint64_t imm, bool x, uint32_t* out) {
    const uint32_t regSize = x ? 64u : 32u;
    if (!x) imm &= 0xFFFFFFFFu;
    if (imm == 0 || imm == ~uint64_t{0} || (!x && imm == 0xFFFFFFFFu)) return false;
    // The element size: the smallest power of two the value repeats with.
    uint32_t size = regSize;
    do {
        size /= 2;
        const uint64_t mask = (uint64_t{1} << size) - 1;
        if ((imm & mask) != ((imm >> size) & mask)) {
            size *= 2;
            break;
        }
    } while (size > 2);
    // The rotation that makes the element 0..01..1.
    const uint64_t mask = ~uint64_t{0} >> (64 - size);
    imm &= mask;
    uint32_t cto, i;
    if (IsShiftedMask(imm)) {
        i = Ctz(imm);
        cto = CountTrailingOnes(imm >> i);
    } else {
        imm |= ~mask;
        if (!IsShiftedMask(~imm)) return false;
        const uint32_t clo = CountLeadingOnes(imm);
        i = 64 - clo;
        cto = clo + CountTrailingOnes(imm) - (64 - size);
    }
    const uint32_t immr = (size - i) & (size - 1);
    uint64_t nimms = ~uint64_t{size - 1} << 1;
    nimms |= cto - 1;
    const uint32_t n = static_cast<uint32_t>((nimms >> 6) & 1u) ^ 1u;
    if (!x && n) return false;
    *out = (n << 12) | (immr << 6) | static_cast<uint32_t>(nimms & 0x3Fu);
    return true;
}

void Emitter::LogicalImm(uint32_t base, bool x, R d, R n, uint64_t imm) {
    uint32_t enc;
    if (!EncodeLogicalImm(imm, x, &enc)) return Bad("logical immediate not encodable");
    Emit(base | Sf(x) | (enc << 10) | Rn(n) | Rd(d));
}
void Emitter::AndImm(bool x, R d, R n, uint64_t imm) { LogicalImm(0x12000000u, x, d, n, imm); }
void Emitter::OrrImm(bool x, R d, R n, uint64_t imm) { LogicalImm(0x32000000u, x, d, n, imm); }
void Emitter::EorImm(bool x, R d, R n, uint64_t imm) { LogicalImm(0x52000000u, x, d, n, imm); }
void Emitter::AndsImm(bool x, R d, R n, uint64_t imm) { LogicalImm(0x72000000u, x, d, n, imm); }

void Emitter::LogicalReg(uint32_t base, bool x, R d, R n, R m, Shift s, uint32_t amount) {
    if (amount >= (x ? 64u : 32u)) return Bad("logical shift out of range");
    Emit(base | Sf(x) | (static_cast<uint32_t>(s) << 22) | Rm(m) | (amount << 10) | Rn(n) | Rd(d));
}
void Emitter::AndReg(bool x, R d, R n, R m, Shift s, uint32_t a) { LogicalReg(0x0A000000u, x, d, n, m, s, a); }
void Emitter::BicReg(bool x, R d, R n, R m, Shift s, uint32_t a) { LogicalReg(0x0A200000u, x, d, n, m, s, a); }
void Emitter::OrrReg(bool x, R d, R n, R m, Shift s, uint32_t a) { LogicalReg(0x2A000000u, x, d, n, m, s, a); }
void Emitter::OrnReg(bool x, R d, R n, R m, Shift s, uint32_t a) { LogicalReg(0x2A200000u, x, d, n, m, s, a); }
void Emitter::EorReg(bool x, R d, R n, R m, Shift s, uint32_t a) { LogicalReg(0x4A000000u, x, d, n, m, s, a); }
void Emitter::EonReg(bool x, R d, R n, R m, Shift s, uint32_t a) { LogicalReg(0x4A200000u, x, d, n, m, s, a); }
void Emitter::AndsReg(bool x, R d, R n, R m, Shift s, uint32_t a) { LogicalReg(0x6A000000u, x, d, n, m, s, a); }
void Emitter::BicsReg(bool x, R d, R n, R m, Shift s, uint32_t a) { LogicalReg(0x6A200000u, x, d, n, m, s, a); }

// ---------------------------------------------------------------------------------------------------------------
// move wide

void Emitter::Wide(uint32_t base, bool x, R d, uint16_t imm, uint32_t hw) {
    if (hw > (x ? 3u : 1u)) return Bad("move-wide shift out of range");
    Emit(base | Sf(x) | (hw << 21) | (uint32_t{imm} << 5) | Rd(d));
}
void Emitter::Movz(bool x, R d, uint16_t imm, uint32_t hw) { Wide(0x52800000u, x, d, imm, hw); }
void Emitter::Movn(bool x, R d, uint16_t imm, uint32_t hw) { Wide(0x12800000u, x, d, imm, hw); }
void Emitter::Movk(bool x, R d, uint16_t imm, uint32_t hw) { Wide(0x72800000u, x, d, imm, hw); }

void Emitter::MovImm32(R d, uint32_t v) {
    const uint16_t lo = static_cast<uint16_t>(v), hi = static_cast<uint16_t>(v >> 16);
    if (hi == 0) return Movz(false, d, lo, 0);
    if (lo == 0) return Movz(false, d, hi, 1);
    if (hi == 0xFFFF) return Movn(false, d, static_cast<uint16_t>(~lo), 0);
    if (lo == 0xFFFF) return Movn(false, d, static_cast<uint16_t>(~hi), 1);
    uint32_t enc;
    if (EncodeLogicalImm(v, false, &enc)) return OrrImm(false, d, ZR, v);
    Movz(false, d, lo, 0);
    Movk(false, d, hi, 1);
}

void Emitter::MovImm64(R d, uint64_t v) {
    if ((v >> 32) == 0) return MovImm32(d, static_cast<uint32_t>(v));
    uint32_t enc;
    if (EncodeLogicalImm(v, true, &enc)) return OrrImm(true, d, ZR, v);
    uint32_t zeros = 0, ones = 0;
    for (uint32_t i = 0; i < 4; ++i) {
        const uint16_t h = static_cast<uint16_t>(v >> (16 * i));
        zeros += h == 0;
        ones += h == 0xFFFF;
    }
    const bool useNot = ones > zeros;
    const uint16_t skip = useNot ? 0xFFFF : 0;
    bool first = true;
    for (uint32_t i = 0; i < 4; ++i) {
        const uint16_t h = static_cast<uint16_t>(v >> (16 * i));
        if (h == skip) continue;
        if (first) {
            if (useNot)
                Movn(true, d, static_cast<uint16_t>(~h), i);
            else
                Movz(true, d, h, i);
            first = false;
        } else {
            Movk(true, d, h, i);
        }
    }
    if (first) Movn(true, d, 0, 0);  // every halfword 0xFFFF: ~0
}

void Emitter::MovImm64Fixed(R d, uint64_t v) {
    Movz(true, d, static_cast<uint16_t>(v), 0);
    Movk(true, d, static_cast<uint16_t>(v >> 16), 1);
    Movk(true, d, static_cast<uint16_t>(v >> 32), 2);
    Movk(true, d, static_cast<uint16_t>(v >> 48), 3);
}

// ---------------------------------------------------------------------------------------------------------------
// bitfield / shifts

void Emitter::Bitfield(uint32_t base, bool x, R d, R n, uint32_t immr, uint32_t imms) {
    const uint32_t lim = x ? 64u : 32u;
    if (immr >= lim || imms >= lim) return Bad("bitfield field out of range");
    Emit(base | Sf(x) | (x ? 0x00400000u : 0u) | (immr << 16) | (imms << 10) | Rn(n) | Rd(d));
}
void Emitter::Sbfm(bool x, R d, R n, uint32_t immr, uint32_t imms) { Bitfield(0x13000000u, x, d, n, immr, imms); }
void Emitter::Bfm(bool x, R d, R n, uint32_t immr, uint32_t imms) { Bitfield(0x33000000u, x, d, n, immr, imms); }
void Emitter::Ubfm(bool x, R d, R n, uint32_t immr, uint32_t imms) { Bitfield(0x53000000u, x, d, n, immr, imms); }

void Emitter::Extr(bool x, R d, R n, R m, uint32_t lsb) {
    if (lsb >= (x ? 64u : 32u)) return Bad("extr lsb out of range");
    Emit(0x13800000u | Sf(x) | (x ? 0x00400000u : 0u) | Rm(m) | (lsb << 10) | Rn(n) | Rd(d));
}

void Emitter::LslImm(bool x, R d, R n, uint32_t sh) {
    const uint32_t size = x ? 64u : 32u;
    if (sh >= size) return Bad("shift out of range");
    Ubfm(x, d, n, (size - sh) & (size - 1), size - 1 - sh);
}
void Emitter::LsrImm(bool x, R d, R n, uint32_t sh) {
    const uint32_t size = x ? 64u : 32u;
    if (sh >= size) return Bad("shift out of range");
    Ubfm(x, d, n, sh, size - 1);
}
void Emitter::AsrImm(bool x, R d, R n, uint32_t sh) {
    const uint32_t size = x ? 64u : 32u;
    if (sh >= size) return Bad("shift out of range");
    Sbfm(x, d, n, sh, size - 1);
}
void Emitter::Ubfx(bool x, R d, R n, uint32_t lsb, uint32_t width) {
    if (width == 0 || lsb + width > (x ? 64u : 32u)) return Bad("ubfx field out of range");
    Ubfm(x, d, n, lsb, lsb + width - 1);
}
void Emitter::Sbfx(bool x, R d, R n, uint32_t lsb, uint32_t width) {
    if (width == 0 || lsb + width > (x ? 64u : 32u)) return Bad("sbfx field out of range");
    Sbfm(x, d, n, lsb, lsb + width - 1);
}
void Emitter::Bfi(bool x, R d, R n, uint32_t lsb, uint32_t width) {
    const uint32_t size = x ? 64u : 32u;
    if (width == 0 || lsb + width > size) return Bad("bfi field out of range");
    Bfm(x, d, n, (size - lsb) & (size - 1), width - 1);
}
void Emitter::Bfxil(bool x, R d, R n, uint32_t lsb, uint32_t width) {
    if (width == 0 || lsb + width > (x ? 64u : 32u)) return Bad("bfxil field out of range");
    Bfm(x, d, n, lsb, lsb + width - 1);
}
void Emitter::Ubfiz(bool x, R d, R n, uint32_t lsb, uint32_t width) {
    const uint32_t size = x ? 64u : 32u;
    if (width == 0 || lsb + width > size) return Bad("ubfiz field out of range");
    Ubfm(x, d, n, (size - lsb) & (size - 1), width - 1);
}

void Emitter::DataProc2(uint32_t opcode, bool x, R d, R n, R m) {
    Emit(0x1AC00000u | Sf(x) | Rm(m) | (opcode << 10) | Rn(n) | Rd(d));
}
void Emitter::Lslv(bool x, R d, R n, R m) { DataProc2(0x08, x, d, n, m); }
void Emitter::Lsrv(bool x, R d, R n, R m) { DataProc2(0x09, x, d, n, m); }
void Emitter::Asrv(bool x, R d, R n, R m) { DataProc2(0x0A, x, d, n, m); }
void Emitter::Rorv(bool x, R d, R n, R m) { DataProc2(0x0B, x, d, n, m); }
void Emitter::Udiv(bool x, R d, R n, R m) { DataProc2(0x02, x, d, n, m); }
void Emitter::Sdiv(bool x, R d, R n, R m) { DataProc2(0x03, x, d, n, m); }

// ---------------------------------------------------------------------------------------------------------------
// multiply

void Emitter::Madd(bool x, R d, R n, R m, R a) { Emit(0x1B000000u | Sf(x) | Rm(m) | Ra(a) | Rn(n) | Rd(d)); }
void Emitter::Msub(bool x, R d, R n, R m, R a) { Emit(0x1B008000u | Sf(x) | Rm(m) | Ra(a) | Rn(n) | Rd(d)); }
void Emitter::Smaddl(R d, R n, R m, R a) { Emit(0x9B200000u | Rm(m) | Ra(a) | Rn(n) | Rd(d)); }
void Emitter::Umaddl(R d, R n, R m, R a) { Emit(0x9BA00000u | Rm(m) | Ra(a) | Rn(n) | Rd(d)); }
void Emitter::Smulh(R d, R n, R m) { Emit(0x9B407C00u | Rm(m) | Rn(n) | Rd(d)); }
void Emitter::Umulh(R d, R n, R m) { Emit(0x9BC07C00u | Rm(m) | Rn(n) | Rd(d)); }

// ---------------------------------------------------------------------------------------------------------------
// one-source

void Emitter::DataProc1(uint32_t opcode, bool x, R d, R n) { Emit(0x5AC00000u | Sf(x) | (opcode << 10) | Rn(n) | Rd(d)); }
void Emitter::Rbit(bool x, R d, R n) { DataProc1(0x0, x, d, n); }
void Emitter::Rev16(bool x, R d, R n) { DataProc1(0x1, x, d, n); }
void Emitter::Rev(bool x, R d, R n) { DataProc1(x ? 0x3 : 0x2, x, d, n); }
void Emitter::Rev32(R d, R n) { DataProc1(0x2, true, d, n); }
void Emitter::Clz(bool x, R d, R n) { DataProc1(0x4, x, d, n); }
void Emitter::Cls(bool x, R d, R n) { DataProc1(0x5, x, d, n); }

// ---------------------------------------------------------------------------------------------------------------
// conditional

void Emitter::CondSel(uint32_t base, bool x, R d, R n, R m, Cond c) {
    Emit(base | Sf(x) | Rm(m) | (static_cast<uint32_t>(c) << 12) | Rn(n) | Rd(d));
}
void Emitter::Csel(bool x, R d, R n, R m, Cond c) { CondSel(0x1A800000u, x, d, n, m, c); }
void Emitter::Csinc(bool x, R d, R n, R m, Cond c) { CondSel(0x1A800400u, x, d, n, m, c); }
void Emitter::Csinv(bool x, R d, R n, R m, Cond c) { CondSel(0x5A800000u, x, d, n, m, c); }
void Emitter::Csneg(bool x, R d, R n, R m, Cond c) { CondSel(0x5A800400u, x, d, n, m, c); }

void Emitter::CondCmp(uint32_t base, bool x, R n, uint32_t rmOrImm, uint32_t nzcv, Cond c, bool imm) {
    if (rmOrImm > 31 || nzcv > 15) return Bad("ccmp field out of range");
    Emit(base | Sf(x) | (rmOrImm << 16) | (static_cast<uint32_t>(c) << 12) | (imm ? 0x800u : 0u) | Rn(n) | nzcv);
}
void Emitter::CcmpImm(bool x, R n, uint32_t imm5, uint32_t nzcv, Cond c) { CondCmp(0x7A400000u, x, n, imm5, nzcv, c, true); }
void Emitter::CcmnImm(bool x, R n, uint32_t imm5, uint32_t nzcv, Cond c) { CondCmp(0x3A400000u, x, n, imm5, nzcv, c, true); }
void Emitter::CcmpReg(bool x, R n, R m, uint32_t nzcv, Cond c) { CondCmp(0x7A400000u, x, n, m, nzcv, c, false); }
void Emitter::CcmnReg(bool x, R n, R m, uint32_t nzcv, Cond c) { CondCmp(0x3A400000u, x, n, m, nzcv, c, false); }

// ---------------------------------------------------------------------------------------------------------------
// loads / stores

uint32_t Emitter::LSScaleLog2(LS op) { return kLS[static_cast<uint32_t>(op)].scale; }

void Emitter::LdSt(LS op, uint8_t rt, R n, uint32_t byteOffset) {
    const LSInfo& info = kLS[static_cast<uint32_t>(op)];
    if ((byteOffset & ((1u << info.scale) - 1)) || (byteOffset >> info.scale) > 0xFFFu)
        return Bad("load/store offset out of range");
    Emit(info.uimm | ((byteOffset >> info.scale) << 10) | Rn(n) | Rd(rt));
}

void Emitter::LdStIdx(LS op, uint8_t rt, R n, int32_t offset, uint32_t idxBits) {
    if (offset < -256 || offset > 255) return Bad("load/store unscaled offset out of range");
    const uint32_t base = kLS[static_cast<uint32_t>(op)].uimm & ~0x01000000u;
    Emit(base | ((static_cast<uint32_t>(offset) & 0x1FFu) << 12) | idxBits | Rn(n) | Rd(rt));
}
void Emitter::LdStUnscaled(LS op, uint8_t rt, R n, int32_t offset) { LdStIdx(op, rt, n, offset, 0x000u); }
void Emitter::LdStPre(LS op, uint8_t rt, R n, int32_t offset) { LdStIdx(op, rt, n, offset, 0xC00u); }
void Emitter::LdStPost(LS op, uint8_t rt, R n, int32_t offset) { LdStIdx(op, rt, n, offset, 0x400u); }

void Emitter::LdStReg(LS op, uint8_t rt, R n, R m, Ext e, bool shift) {
    if (e != Ext::UXTW && e != Ext::UXTX && e != Ext::SXTW && e != Ext::SXTX) return Bad("load/store extend");
    const uint32_t base = (kLS[static_cast<uint32_t>(op)].uimm & ~0x01000000u) | 0x00200800u;
    Emit(base | Rm(m) | (static_cast<uint32_t>(e) << 13) | (shift ? 0x1000u : 0u) | Rn(n) | Rd(rt));
}

bool Emitter::TryLdStOffset(LS op, uint8_t rt, R n, int64_t offset) {
    const uint32_t scale = kLS[static_cast<uint32_t>(op)].scale;
    if (offset >= 0 && (offset & ((int64_t{1} << scale) - 1)) == 0 && (offset >> scale) <= 0xFFF) {
        LdSt(op, rt, n, static_cast<uint32_t>(offset));
        return true;
    }
    if (offset >= -256 && offset <= 255) {
        LdStUnscaled(op, rt, n, static_cast<int32_t>(offset));
        return true;
    }
    return false;
}

void Emitter::LdStPair(LSP op, uint8_t t1, uint8_t t2, R n, int32_t offset, Index idx) {
    const LSPInfo& info = kLSP[static_cast<uint32_t>(op)];
    const int32_t unit = 1 << info.scale;
    if (offset % unit != 0 || offset / unit < -64 || offset / unit > 63) return Bad("load/store pair offset");
    const uint32_t idxBits = idx == Index::Post ? (1u << 23) : idx == Index::Offset ? (2u << 23) : (3u << 23);
    Emit(info.base | idxBits | ((static_cast<uint32_t>(offset / unit) & 0x7Fu) << 15) | (uint32_t{t2 & 31u} << 10) |
         Rn(n) | Rd(t1));
}

void Emitter::Ldar(bool x, R t, R n) { Emit((x ? 0xC8DFFC00u : 0x88DFFC00u) | Rn(n) | Rd(t)); }
void Emitter::Stlr(bool x, R t, R n) { Emit((x ? 0xC89FFC00u : 0x889FFC00u) | Rn(n) | Rd(t)); }

// ---------------------------------------------------------------------------------------------------------------
// branches

void Emitter::B(Label l) { LabelRef(Fix::B26, l, 0x14000000u); }
void Emitter::Bl(Label l) { LabelRef(Fix::B26, l, 0x94000000u); }
void Emitter::BCond(Cond c, Label l) { LabelRef(Fix::Imm19, l, 0x54000000u | static_cast<uint32_t>(c)); }
void Emitter::Cbz(bool x, R t, Label l) { LabelRef(Fix::Imm19, l, 0x34000000u | Sf(x) | Rd(t)); }
void Emitter::Cbnz(bool x, R t, Label l) { LabelRef(Fix::Imm19, l, 0x35000000u | Sf(x) | Rd(t)); }
void Emitter::Tbz(R t, uint32_t bit, Label l) {
    if (bit > 63) return Bad("tbz bit");
    LabelRef(Fix::Imm14, l, 0x36000000u | ((bit >> 5) << 31) | ((bit & 31u) << 19) | Rd(t));
}
void Emitter::Tbnz(R t, uint32_t bit, Label l) {
    if (bit > 63) return Bad("tbnz bit");
    LabelRef(Fix::Imm14, l, 0x37000000u | ((bit >> 5) << 31) | ((bit & 31u) << 19) | Rd(t));
}
void Emitter::Adr(R d, Label l) { LabelRef(Fix::Adr21, l, 0x10000000u | Rd(d)); }

void Emitter::BRel(int64_t offset) {
    if (!BRelInRange(offset)) return Bad("b out of range");
    Emit(0x14000000u | (static_cast<uint32_t>(offset >> 2) & 0x03FFFFFFu));
}
void Emitter::BlRel(int64_t offset) {
    if (!BRelInRange(offset)) return Bad("bl out of range");
    Emit(0x94000000u | (static_cast<uint32_t>(offset >> 2) & 0x03FFFFFFu));
}
void Emitter::BCondRel(Cond c, int64_t offset) {
    if ((offset & 3) || offset < -(int64_t{1} << 20) || offset >= (int64_t{1} << 20)) return Bad("b.cond out of range");
    Emit(0x54000000u | ((static_cast<uint32_t>(offset >> 2) & 0x7FFFFu) << 5) | static_cast<uint32_t>(c));
}
void Emitter::AdrRel(R d, int64_t offset) {
    if (offset < -(int64_t{1} << 20) || offset >= (int64_t{1} << 20)) return Bad("adr out of range");
    const uint32_t v = static_cast<uint32_t>(offset);
    Emit(0x10000000u | ((v & 3u) << 29) | (((v >> 2) & 0x7FFFFu) << 5) | Rd(d));
}
void Emitter::Adrp(R d, int64_t pageDelta) {
    if (pageDelta < -(int64_t{1} << 20) || pageDelta >= (int64_t{1} << 20)) return Bad("adrp out of range");
    const uint32_t v = static_cast<uint32_t>(pageDelta);
    Emit(0x90000000u | ((v & 3u) << 29) | (((v >> 2) & 0x7FFFFu) << 5) | Rd(d));
}
void Emitter::Br(R n) { Emit(0xD61F0000u | Rn(n)); }
void Emitter::Blr(R n) { Emit(0xD63F0000u | Rn(n)); }
void Emitter::Ret(R n) { Emit(0xD65F0000u | Rn(n)); }

// ---------------------------------------------------------------------------------------------------------------
// floating point

void Emitter::Fp2(uint32_t opcode, FSize s, V d, V n, V m) {
    Emit(0x1E200800u | Ftype(s) | Rm(m) | (opcode << 12) | Rn(n) | Rd(d));
}
void Emitter::Fp1(uint32_t opcode, FSize s, V d, V n) { Emit(0x1E204000u | Ftype(s) | (opcode << 15) | Rn(n) | Rd(d)); }
void Emitter::Fp3(uint32_t base, FSize s, V d, V n, V m, V a) {
    Emit(base | Ftype(s) | Rm(m) | Ra(a) | Rn(n) | Rd(d));
}
void Emitter::FpInt(uint32_t base, bool x, FSize s, uint32_t d, uint32_t n) {
    Emit(base | Sf(x) | Ftype(s) | Rn(n) | Rd(d));
}

void Emitter::FmovReg(FSize s, V d, V n) { Fp1(0x0, s, d, n); }
void Emitter::Fabs(FSize s, V d, V n) { Fp1(0x1, s, d, n); }
void Emitter::Fneg(FSize s, V d, V n) { Fp1(0x2, s, d, n); }
void Emitter::Fsqrt(FSize s, V d, V n) { Fp1(0x3, s, d, n); }
void Emitter::Frinti(FSize s, V d, V n) { Fp1(0xF, s, d, n); }
void Emitter::FcvtDS(V d, V n) { Fp1(0x5, FSize::S, d, n); }
void Emitter::FcvtSD(V d, V n) { Fp1(0x4, FSize::D, d, n); }
void Emitter::FmovToGpr(FSize s, R d, V n) { FpInt(0x1E260000u, s == FSize::D, s, d, n); }
void Emitter::FmovFromGpr(FSize s, V d, R n) { FpInt(0x1E270000u, s == FSize::D, s, d, n); }
void Emitter::FmovToGprHigh(R d, V n) { Emit(0x9EAE0000u | Rn(n) | Rd(d)); }
void Emitter::FmovFromGprHigh(V d, R n) { Emit(0x9EAF0000u | Rn(n) | Rd(d)); }
void Emitter::Fmul(FSize s, V d, V n, V m) { Fp2(0x0, s, d, n, m); }
void Emitter::Fdiv(FSize s, V d, V n, V m) { Fp2(0x1, s, d, n, m); }
void Emitter::Fadd(FSize s, V d, V n, V m) { Fp2(0x2, s, d, n, m); }
void Emitter::Fsub(FSize s, V d, V n, V m) { Fp2(0x3, s, d, n, m); }
void Emitter::Fmax(FSize s, V d, V n, V m) { Fp2(0x4, s, d, n, m); }
void Emitter::Fmin(FSize s, V d, V n, V m) { Fp2(0x5, s, d, n, m); }
void Emitter::Fnmul(FSize s, V d, V n, V m) { Fp2(0x8, s, d, n, m); }
void Emitter::Fmadd(FSize s, V d, V n, V m, V a) { Fp3(0x1F000000u, s, d, n, m, a); }
void Emitter::Fmsub(FSize s, V d, V n, V m, V a) { Fp3(0x1F008000u, s, d, n, m, a); }
void Emitter::Fnmadd(FSize s, V d, V n, V m, V a) { Fp3(0x1F200000u, s, d, n, m, a); }
void Emitter::Fnmsub(FSize s, V d, V n, V m, V a) { Fp3(0x1F208000u, s, d, n, m, a); }
void Emitter::Fcmp(FSize s, V n, V m) { Emit(0x1E202000u | Ftype(s) | Rm(m) | Rn(n)); }
void Emitter::FcmpZero(FSize s, V n) { Emit(0x1E202008u | Ftype(s) | Rn(n)); }
void Emitter::Fcmpe(FSize s, V n, V m) { Emit(0x1E202010u | Ftype(s) | Rm(m) | Rn(n)); }
void Emitter::Fcsel(FSize s, V d, V n, V m, Cond c) {
    Emit(0x1E200C00u | Ftype(s) | Rm(m) | (static_cast<uint32_t>(c) << 12) | Rn(n) | Rd(d));
}
void Emitter::Fcvtzs(bool x, FSize s, R d, V n) { FpInt(0x1E380000u, x, s, d, n); }
void Emitter::Fcvtzu(bool x, FSize s, R d, V n) { FpInt(0x1E390000u, x, s, d, n); }
void Emitter::Scvtf(bool x, FSize s, V d, R n) { FpInt(0x1E220000u, x, s, d, n); }
void Emitter::Ucvtf(bool x, FSize s, V d, R n) { FpInt(0x1E230000u, x, s, d, n); }
void Emitter::FmovImm(FSize s, V d, uint8_t imm8) { Emit(0x1E201000u | Ftype(s) | (uint32_t{imm8} << 13) | Rd(d)); }

// ---------------------------------------------------------------------------------------------------------------
// SIMD

void Emitter::MovV(V d, V n) { Vec3(0x4EA01C00u, d, n, n); }
void Emitter::InsD(V d, uint32_t di, V n, uint32_t ni) {
    if (di > 1 || ni > 1) return Bad("lane index");
    Emit(0x6E000400u | (((di << 4) | 8u) << 16) | ((ni << 3) << 11) | Rn(n) | Rd(d));
}
void Emitter::InsDFromGpr(V d, uint32_t di, R n) {
    if (di > 1) return Bad("lane index");
    Emit(0x4E001C00u | (((di << 4) | 8u) << 16) | Rn(n) | Rd(d));
}
void Emitter::UmovD(R d, V n, uint32_t i) {
    if (i > 1) return Bad("lane index");
    Emit(0x4E003C00u | (((i << 4) | 8u) << 16) | Rn(n) | Rd(d));
}
void Emitter::DupD(V d, V n, uint32_t i) {
    if (i > 1) return Bad("lane index");
    Emit(0x4E000400u | (((i << 4) | 8u) << 16) | Rn(n) | Rd(d));
}
void Emitter::DupDScalar(V d, V n, uint32_t i) {
    if (i > 1) return Bad("lane index");
    Emit(0x5E000400u | (((i << 4) | 8u) << 16) | Rn(n) | Rd(d));
}
void Emitter::DupDFromGpr(V d, R n) { Emit(0x4E080C00u | Rn(n) | Rd(d)); }
void Emitter::Zip1D(V d, V n, V m) { Vec3(0x4EC03800u, d, n, m); }
void Emitter::Zip2D(V d, V n, V m) { Vec3(0x4EC07800u, d, n, m); }
void Emitter::Ext16B(V d, V n, V m, uint32_t imm4) {
    if (imm4 > 15) return Bad("ext index");
    Emit(0x6E000000u | Rm(m) | (imm4 << 11) | Rn(n) | Rd(d));
}
void Emitter::And16B(V d, V n, V m) { Vec3(0x4E201C00u, d, n, m); }
void Emitter::Orr16B(V d, V n, V m) { Vec3(0x4EA01C00u, d, n, m); }
void Emitter::Eor16B(V d, V n, V m) { Vec3(0x6E201C00u, d, n, m); }
void Emitter::Bsl16B(V d, V n, V m) { Vec3(0x6E601C00u, d, n, m); }
void Emitter::Bit16B(V d, V n, V m) { Vec3(0x6EA01C00u, d, n, m); }
void Emitter::Bif16B(V d, V n, V m) { Vec3(0x6EE01C00u, d, n, m); }
void Emitter::Fadd2D(V d, V n, V m) { Vec3(0x4E60D400u, d, n, m); }
void Emitter::Fsub2D(V d, V n, V m) { Vec3(0x4EE0D400u, d, n, m); }
void Emitter::Fmul2D(V d, V n, V m) { Vec3(0x6E60DC00u, d, n, m); }
void Emitter::Fdiv2D(V d, V n, V m) { Vec3(0x6E60FC00u, d, n, m); }
void Emitter::Fneg2D(V d, V n) { Vec2(0x6EE0F800u, d, n); }
void Emitter::Fabs2D(V d, V n) { Vec2(0x4EE0F800u, d, n); }
void Emitter::Fcmge2DZero(V d, V n) { Vec2(0x6EE0C800u, d, n); }
void Emitter::Fcmeq2D(V d, V n, V m) { Vec3(0x4E60E400u, d, n, m); }
void Emitter::Fcvtl2D(V d, V n) { Vec2(0x0E617800u, d, n); }
void Emitter::Fcvtn2S(V d, V n) { Vec2(0x0E616800u, d, n); }
void Emitter::Movi2DZero(V d) { Emit(0x6F00E400u | Rd(d)); }
void Emitter::Fmla2D(V d, V n, V m) { Vec3(0x4E60CC00u, d, n, m); }
void Emitter::Fmls2D(V d, V n, V m) { Vec3(0x4EE0CC00u, d, n, m); }
void Emitter::Add2D(V d, V n, V m) { Vec3(0x4EE08400u, d, n, m); }
void Emitter::Shl2D(V d, V n, uint32_t shift) {
    if (shift > 63) return Bad("shl2d shift");
    Emit(0x4F405400u | (shift << 16) | Rn(n) | Rd(d));
}
void Emitter::Cmeq2D(V d, V n, V m) { Vec3(0x6EE08C00u, d, n, m); }
void Emitter::Bic16B(V d, V n, V m) { Vec3(0x4E601C00u, d, n, m); }
void Emitter::Uminv4S(V d, V n) { Vec2(0x6EB1A800u, d, n); }
void Emitter::Umaxv4S(V d, V n) { Vec2(0x6EB0A800u, d, n); }
void Emitter::Rev32_8B(V d, V n) { Vec2(0x2E200800u, d, n); }
void Emitter::Rev32_16B(V d, V n) { Vec2(0x6E200800u, d, n); }
void Emitter::Rev64_8B(V d, V n) { Vec2(0x0E200800u, d, n); }
void Emitter::Rev64_16B(V d, V n) { Vec2(0x4E200800u, d, n); }
void Emitter::Rev16_8B(V d, V n) { Vec2(0x0E201800u, d, n); }
void Emitter::Ext8B(V d, V n, V m, uint32_t imm3) {
    if (imm3 > 7) return Bad("ext8b index");
    Emit(0x2E000000u | Rm(m) | (imm3 << 11) | Rn(n) | Rd(d));
}
void Emitter::Fmul2S(V d, V n, V m) { Vec3(0x2E20DC00u, d, n, m); }
void Emitter::Fcvtzs2S(V d, V n) { Vec2(0x0EA1B800u, d, n); }
void Emitter::Scvtf2D(V d, V n) { Vec2(0x4E61D800u, d, n); }
void Emitter::Smin2S(V d, V n, V m) { Vec3(0x0EA06C00u, d, n, m); }
void Emitter::Smax2S(V d, V n, V m) { Vec3(0x0EA06400u, d, n, m); }
void Emitter::Fcmeq2S(V d, V n, V m) { Vec3(0x0E20E400u, d, n, m); }
void Emitter::Dup2SFromGpr(V d, R n) { Emit(0x0E040C00u | Rn(n) | Rd(d)); }
void Emitter::Dup2S(V d, V n, uint32_t i) {
    if (i > 3) return Bad("lane index");
    Emit(0x0E000400u | (((i << 3) | 4u) << 16) | Rn(n) | Rd(d));
}
void Emitter::Uxtl8H(V d, V n) { Vec2(0x2F08A400u, d, n); }
void Emitter::Sxtl8H(V d, V n) { Vec2(0x0F08A400u, d, n); }
void Emitter::Uxtl4S(V d, V n) { Vec2(0x2F10A400u, d, n); }
void Emitter::Sxtl4S(V d, V n) { Vec2(0x0F10A400u, d, n); }
void Emitter::Uxtl2D(V d, V n) { Vec2(0x2F20A400u, d, n); }
void Emitter::Sxtl2D(V d, V n) { Vec2(0x0F20A400u, d, n); }
void Emitter::Sqxtn4H(V d, V n) { Vec2(0x0E614800u, d, n); }
void Emitter::Sqxtun4H(V d, V n) { Vec2(0x2E612800u, d, n); }
void Emitter::Sqxtn8B(V d, V n) { Vec2(0x0E214800u, d, n); }
void Emitter::Sqxtun8B(V d, V n) { Vec2(0x2E212800u, d, n); }

// ---------------------------------------------------------------------------------------------------------------
// system

void Emitter::MrsFpcr(R t) { Emit(0xD53B4400u | Rd(t)); }
void Emitter::MsrFpcr(R t) { Emit(0xD51B4400u | Rd(t)); }
void Emitter::MrsFpsr(R t) { Emit(0xD53B4420u | Rd(t)); }
void Emitter::MsrFpsr(R t) { Emit(0xD51B4420u | Rd(t)); }
void Emitter::Dmb(uint32_t crm) { Emit(0xD50330BFu | ((crm & 15u) << 8)); }
void Emitter::Dsb(uint32_t crm) { Emit(0xD503309Fu | ((crm & 15u) << 8)); }
void Emitter::Isb() { Emit(0xD5033FDFu); }
void Emitter::Brk(uint16_t imm) { Emit(0xD4200000u | (uint32_t{imm} << 5)); }
void Emitter::Nop() { Emit(0xD503201Fu); }

}  // namespace poyo::a64
