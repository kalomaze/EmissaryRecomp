// Poyo x86-64 native code writer implementation (x64_emitter.h).
#include "backend/x64/x64_emitter.h"

#include <algorithm>

namespace poyo::backend::x64 {

namespace {
constexpr bool FitsS8(int64_t v) noexcept { return v >= -128 && v <= 127; }
constexpr bool FitsS32(int64_t v) noexcept { return v >= INT32_MIN && v <= INT32_MAX; }
constexpr bool NeedsLowByteRex(uint8_t id) noexcept { return id >= 4 && id <= 7; }
}  // namespace

void TextWriter::Grow(size_t need) noexcept {
    const size_t used = static_cast<size_t>(cur_ - buf_.data());
    size_t cap = buf_.size();
    while (cap - used < need) cap = cap < 4096 ? 4096 : cap * 2;
    buf_.resize(cap);
    cur_ = buf_.data() + used;
    end_ = buf_.data() + cap;
}

uint32_t CodeWriter::EnsureLabel(const Label& l) noexcept {
    if (l.id == Label::kUnassigned) {
        l.id = static_cast<uint32_t>(labels_.size());
        labels_.push_back({});
    }
    return l.id;
}

void CodeWriter::L(const Label& l) noexcept {
    const uint32_t id = EnsureLabel(l);
    LabelEntry& e = labels_[id];
    const uint32_t target = tw_.size();
    e.boundOffset = target;
    for (uint32_t p = e.firstPatch; p != kNoPatch; p = patches_[p].nextPatch) {
        const PatchEntry& pe = patches_[p];
        const int64_t rel = static_cast<int64_t>(target) - static_cast<int64_t>(pe.nextOffset);
        if (pe.isShort) {
            if (!FitsS8(rel)) {
                failed_ = true;
            } else {
                tw_.Patch8(pe.dispOffset, static_cast<uint8_t>(static_cast<int8_t>(rel)));
            }
        } else {
            if (!FitsS32(rel)) {
                failed_ = true;
            } else {
                tw_.Patch32(pe.dispOffset, static_cast<uint32_t>(static_cast<int32_t>(rel)));
            }
        }
        --unboundUses_;
    }
    e.firstPatch = kNoPatch;
}

void CodeWriter::jmp(const Label& l, BranchHint hint) noexcept {
    const uint32_t id = EnsureLabel(l);
    LabelEntry& e = labels_[id];
    tw_.Ensure(5);
    if (e.boundOffset != kUnbound) {
        const int64_t relShort = static_cast<int64_t>(e.boundOffset) - static_cast<int64_t>(tw_.size() + 2);
        const bool useShort = hint == BranchHint::Short || (hint == BranchHint::Auto && !defaultNear_ && FitsS8(relShort));
        if (useShort) {
            if (!FitsS8(relShort)) failed_ = true;
            tw_.U8(0xEB);
            tw_.U8(static_cast<uint8_t>(static_cast<int8_t>(relShort)));
        } else {
            const int64_t relNear = static_cast<int64_t>(e.boundOffset) - static_cast<int64_t>(tw_.size() + 5);
            if (!FitsS32(relNear)) failed_ = true;
            tw_.U8(0xE9);
            tw_.U32(static_cast<uint32_t>(static_cast<int32_t>(relNear)));
        }
        return;
    }
    const bool useShort = hint == BranchHint::Short;
    const uint32_t pIdx = static_cast<uint32_t>(patches_.size());
    if (useShort) {
        tw_.U8(0xEB);
        const uint32_t dispOff = tw_.size();
        tw_.U8(0);
        patches_.push_back({dispOff, tw_.size(), e.firstPatch, true});
    } else {
        tw_.U8(0xE9);
        const uint32_t dispOff = tw_.size();
        tw_.U32(0);
        patches_.push_back({dispOff, tw_.size(), e.firstPatch, false});
    }
    e.firstPatch = pIdx;
    ++unboundUses_;
}

void CodeWriter::jcc(uint8_t cc, const Label& l, BranchHint hint) noexcept {
    const uint32_t id = EnsureLabel(l);
    LabelEntry& e = labels_[id];
    const uint8_t c = cc & 0x0Fu;
    tw_.Ensure(6);
    if (e.boundOffset != kUnbound) {
        const int64_t relShort = static_cast<int64_t>(e.boundOffset) - static_cast<int64_t>(tw_.size() + 2);
        const bool useShort = hint == BranchHint::Short || (hint == BranchHint::Auto && !defaultNear_ && FitsS8(relShort));
        if (useShort) {
            if (!FitsS8(relShort)) failed_ = true;
            tw_.U8(static_cast<uint8_t>(0x70u | c));
            tw_.U8(static_cast<uint8_t>(static_cast<int8_t>(relShort)));
        } else {
            const int64_t relNear = static_cast<int64_t>(e.boundOffset) - static_cast<int64_t>(tw_.size() + 6);
            if (!FitsS32(relNear)) failed_ = true;
            tw_.U8(0x0F);
            tw_.U8(static_cast<uint8_t>(0x80u | c));
            tw_.U32(static_cast<uint32_t>(static_cast<int32_t>(relNear)));
        }
        return;
    }
    const bool useShort = hint == BranchHint::Short;
    const uint32_t pIdx = static_cast<uint32_t>(patches_.size());
    if (useShort) {
        tw_.U8(static_cast<uint8_t>(0x70u | c));
        const uint32_t dispOff = tw_.size();
        tw_.U8(0);
        patches_.push_back({dispOff, tw_.size(), e.firstPatch, true});
    } else {
        tw_.U8(0x0F);
        tw_.U8(static_cast<uint8_t>(0x80u | c));
        const uint32_t dispOff = tw_.size();
        tw_.U32(0);
        patches_.push_back({dispOff, tw_.size(), e.firstPatch, false});
    }
    e.firstPatch = pIdx;
    ++unboundUses_;
}

void CodeWriter::EmitRex(bool w, uint8_t reg, const Rm& rm, bool forceRex) noexcept {
    uint8_t base = kNoReg, index = kNoReg;
    if (rm.isMem) {
        if (!rm.mem.ea.isRip) {
            base = rm.mem.ea.base;
            index = rm.mem.ea.index;
            if (index == 4 && rm.mem.ea.scale == 1 && base != 4 && base != kNoReg) std::swap(base, index);
        }
    }
    const uint8_t r = static_cast<uint8_t>((reg >> 3) & 1u);
    const uint8_t x = static_cast<uint8_t>(rm.isMem && index != kNoReg ? ((index >> 3) & 1u) : 0u);
    const uint8_t b = static_cast<uint8_t>(rm.isMem ? (base != kNoReg ? ((base >> 3) & 1u) : 0u) : ((rm.reg >> 3) & 1u));
    const uint8_t rex = static_cast<uint8_t>(0x40u | (w ? 8u : 0u) | (r << 2) | (x << 1) | b);
    if (rex != 0x40u || forceRex) tw_.U8(rex);
}

void CodeWriter::EmitModRm(uint8_t reg, const Rm& rm) noexcept {
    const uint8_t r3 = static_cast<uint8_t>((reg & 7u) << 3);
    if (!rm.isMem) {
        tw_.U8(static_cast<uint8_t>(0xC0u | r3 | (rm.reg & 7u)));
        return;
    }
    const RegExp& ea = rm.mem.ea;
    if (ea.isRip) {
        tw_.U8(static_cast<uint8_t>(r3 | 5u));
        tw_.U32(static_cast<uint32_t>(ea.disp));
        return;
    }
    uint8_t base = ea.base;
    uint8_t index = ea.index;
    const uint8_t scale = ea.scale;
    const int32_t disp = ea.disp;
    if (index == 4 && scale == 1 && base != 4 && base != kNoReg) std::swap(base, index);
    if (index == 4) {
        failed_ = true;  // rsp cannot be a SIB index register
        return;
    }
    const uint8_t ss = scale == 1 ? 0u : scale == 2 ? 1u : scale == 4 ? 2u : 3u;
    if (base == kNoReg) {
        tw_.U8(static_cast<uint8_t>(r3 | 4u));
        const uint8_t idx = index == kNoReg ? 4u : static_cast<uint8_t>(index & 7u);
        tw_.U8(static_cast<uint8_t>((ss << 6) | (idx << 3) | 5u));
        tw_.U32(static_cast<uint32_t>(disp));
        return;
    }
    uint8_t mod = 0;
    int dispBytes = 0;
    if (disp == 0 && (base & 7u) != 5u) {
        mod = 0;
        dispBytes = 0;
    } else if (FitsS8(disp)) {
        mod = 1;
        dispBytes = 1;
    } else {
        mod = 2;
        dispBytes = 4;
    }
    if (index == kNoReg) {
        const bool needSib = (base & 7u) == 4u;
        tw_.U8(static_cast<uint8_t>((mod << 6) | r3 | (needSib ? 4u : (base & 7u))));
        if (needSib) tw_.U8(0x24u);
    } else {
        tw_.U8(static_cast<uint8_t>((mod << 6) | r3 | 4u));
        tw_.U8(static_cast<uint8_t>((ss << 6) | ((index & 7u) << 3) | (base & 7u)));
    }
    if (dispBytes == 1) tw_.U8(static_cast<uint8_t>(static_cast<int8_t>(disp)));
    else if (dispBytes == 4) tw_.U32(static_cast<uint32_t>(disp));
}

void CodeWriter::jmp(const Rm& rm) noexcept {
    tw_.Ensure(16);
    EmitRex(false, 4, rm);
    tw_.U8(0xFF);
    EmitModRm(4, rm);
}

void CodeWriter::call(const Rm& rm) noexcept {
    tw_.Ensure(16);
    EmitRex(false, 2, rm);
    tw_.U8(0xFF);
    EmitModRm(2, rm);
}

void CodeWriter::push(Reg64 r) noexcept {
    tw_.Ensure(2);
    if (r.id >= 8) tw_.U8(0x41);
    tw_.U8(static_cast<uint8_t>(0x50u + (r.id & 7u)));
}

void CodeWriter::push(uint32_t imm) noexcept {
    tw_.Ensure(5);
    const int32_t s32 = static_cast<int32_t>(imm);
    if (FitsS8(s32)) {
        tw_.U8(0x6A);
        tw_.U8(static_cast<uint8_t>(static_cast<int8_t>(s32)));
    } else {
        tw_.U8(0x68);
        tw_.U32(imm);
    }
}

void CodeWriter::pop(Reg64 r) noexcept {
    tw_.Ensure(2);
    if (r.id >= 8) tw_.U8(0x41);
    tw_.U8(static_cast<uint8_t>(0x58u + (r.id & 7u)));
}

void CodeWriter::mov(Gpr dst, const Rm& src) noexcept {
    tw_.Ensure(16);
    if (dst.bits == 16) tw_.U8(0x66);
    const bool forceRex = dst.bits == 8 && (NeedsLowByteRex(dst.id) || (!src.isMem && NeedsLowByteRex(src.reg)));
    if (!src.isMem) {
        EmitRex(dst.bits == 64, src.reg, dst, forceRex);
        tw_.U8(dst.bits == 8 ? 0x88u : 0x89u);
        EmitModRm(src.reg, dst);
        return;
    }
    EmitRex(dst.bits == 64, dst.id, src, forceRex);
    tw_.U8(dst.bits == 8 ? 0x8Au : 0x8Bu);
    EmitModRm(dst.id, src);
}

void CodeWriter::mov(Mem dst, Gpr src) noexcept {
    tw_.Ensure(16);
    if (src.bits == 16) tw_.U8(0x66);
    const bool forceRex = src.bits == 8 && NeedsLowByteRex(src.id);
    EmitRex(src.bits == 64, src.id, dst, forceRex);
    tw_.U8(src.bits == 8 ? 0x88u : 0x89u);
    EmitModRm(src.id, dst);
}

void CodeWriter::mov(Reg8 dst, uint64_t imm) noexcept {
    tw_.Ensure(4);
    const uint8_t rex = static_cast<uint8_t>(0x40u | (dst.id >= 8 ? 1u : 0u));
    if (rex != 0x40u || NeedsLowByteRex(dst.id)) tw_.U8(rex);
    tw_.U8(static_cast<uint8_t>(0xB0u + (dst.id & 7u)));
    tw_.U8(static_cast<uint8_t>(imm));
}

void CodeWriter::mov(Reg16 dst, uint64_t imm) noexcept {
    tw_.Ensure(5);
    tw_.U8(0x66);
    if (dst.id >= 8) tw_.U8(0x41);
    tw_.U8(static_cast<uint8_t>(0xB8u + (dst.id & 7u)));
    tw_.U16(static_cast<uint16_t>(imm));
}

void CodeWriter::mov(Reg32 dst, uint64_t imm) noexcept {
    tw_.Ensure(6);
    if (dst.id >= 8) tw_.U8(0x41);
    tw_.U8(static_cast<uint8_t>(0xB8u + (dst.id & 7u)));
    tw_.U32(static_cast<uint32_t>(imm));
}

void CodeWriter::mov(Reg64 dst, uint64_t imm) noexcept {
    if (imm <= 0xFFFFFFFFull) {
        mov(dst.cvt32(), imm);
        return;
    }
    tw_.Ensure(10);
    if (FitsS32(static_cast<int64_t>(imm))) {
        EmitRex(true, 0, dst);
        tw_.U8(0xC7);
        EmitModRm(0, dst);
        tw_.U32(static_cast<uint32_t>(imm));
        return;
    }
    tw_.U8(static_cast<uint8_t>(0x48u | (dst.id >= 8 ? 1u : 0u)));
    tw_.U8(static_cast<uint8_t>(0xB8u + (dst.id & 7u)));
    tw_.U64(imm);
}

void CodeWriter::mov(Mem dst, uint64_t imm) noexcept {
    tw_.Ensure(16);
    if (dst.bits == 16) tw_.U8(0x66);
    EmitRex(dst.bits == 64, 0, dst);
    tw_.U8(dst.bits == 8 ? 0xC6u : 0xC7u);
    EmitModRm(0, dst);
    if (dst.bits == 8) tw_.U8(static_cast<uint8_t>(imm));
    else if (dst.bits == 16) tw_.U16(static_cast<uint16_t>(imm));
    else tw_.U32(static_cast<uint32_t>(imm));
}

void CodeWriter::lea(Reg64 dst, Mem src) noexcept {
    tw_.Ensure(16);
    EmitRex(true, dst.id, src);
    tw_.U8(0x8D);
    EmitModRm(dst.id, src);
}

void CodeWriter::lea(Reg32 dst, Mem src) noexcept {
    tw_.Ensure(16);
    EmitRex(false, dst.id, src);
    tw_.U8(0x8D);
    EmitModRm(dst.id, src);
}

void CodeWriter::movzx(Gpr dst, const Rm& src) noexcept {
    tw_.Ensure(16);
    const bool src8 = src.bits == 8;
    const bool forceRex = src8 && !src.isMem && NeedsLowByteRex(src.reg);
    EmitRex(dst.bits == 64, dst.id, src, forceRex);
    tw_.U8(0x0F);
    tw_.U8(src8 ? 0xB6u : 0xB7u);
    EmitModRm(dst.id, src);
}

void CodeWriter::movsx(Gpr dst, const Rm& src) noexcept {
    tw_.Ensure(16);
    const bool src8 = src.bits == 8;
    const bool forceRex = src8 && !src.isMem && NeedsLowByteRex(src.reg);
    EmitRex(dst.bits == 64, dst.id, src, forceRex);
    tw_.U8(0x0F);
    tw_.U8(src8 ? 0xBEu : 0xBFu);
    EmitModRm(dst.id, src);
}

void CodeWriter::movsxd(Reg64 dst, const Rm& src) noexcept {
    tw_.Ensure(16);
    EmitRex(true, dst.id, src);
    tw_.U8(0x63);
    EmitModRm(dst.id, src);
}

void CodeWriter::movbe(Gpr dst, Mem src) noexcept {
    tw_.Ensure(16);
    if (dst.bits == 16) tw_.U8(0x66);
    EmitRex(dst.bits == 64, dst.id, src);
    tw_.U8(0x0F);
    tw_.U8(0x38);
    tw_.U8(0xF0);
    EmitModRm(dst.id, src);
}

void CodeWriter::movbe(Mem dst, Gpr src) noexcept {
    tw_.Ensure(16);
    if (src.bits == 16) tw_.U8(0x66);
    EmitRex(src.bits == 64, src.id, dst);
    tw_.U8(0x0F);
    tw_.U8(0x38);
    tw_.U8(0xF1);
    EmitModRm(src.id, dst);
}

void CodeWriter::xchg(Reg64 a, Reg64 b) noexcept {
    tw_.Ensure(4);
    if (a.id == 0) {
        tw_.U8(static_cast<uint8_t>(0x48u | (b.id >= 8 ? 1u : 0u)));
        tw_.U8(static_cast<uint8_t>(0x90u + (b.id & 7u)));
    } else if (b.id == 0) {
        tw_.U8(static_cast<uint8_t>(0x48u | (a.id >= 8 ? 1u : 0u)));
        tw_.U8(static_cast<uint8_t>(0x90u + (a.id & 7u)));
    } else {
        EmitRex(true, b.id, a);
        tw_.U8(0x87);
        EmitModRm(b.id, a);
    }
}

void CodeWriter::bswap(Reg32 r) noexcept {
    tw_.Ensure(3);
    if (r.id >= 8) tw_.U8(0x41);
    tw_.U8(0x0F);
    tw_.U8(static_cast<uint8_t>(0xC8u + (r.id & 7u)));
}

void CodeWriter::bswap(Reg64 r) noexcept {
    tw_.Ensure(3);
    tw_.U8(static_cast<uint8_t>(0x48u | (r.id >= 8 ? 1u : 0u)));
    tw_.U8(0x0F);
    tw_.U8(static_cast<uint8_t>(0xC8u + (r.id & 7u)));
}

void CodeWriter::EmitAlu(uint8_t opIdx, Gpr dst, const Rm& src) noexcept {
    tw_.Ensure(16);
    if (dst.bits == 16) tw_.U8(0x66);
    const bool forceRex = dst.bits == 8 && (NeedsLowByteRex(dst.id) || (!src.isMem && NeedsLowByteRex(src.reg)));
    if (!src.isMem) {
        EmitRex(dst.bits == 64, src.reg, dst, forceRex);
        tw_.U8(static_cast<uint8_t>((opIdx << 3) | (dst.bits == 8 ? 0u : 1u)));
        EmitModRm(src.reg, dst);
        return;
    }
    EmitRex(dst.bits == 64, dst.id, src, forceRex);
    tw_.U8(static_cast<uint8_t>((opIdx << 3) | (dst.bits == 8 ? 2u : 3u)));
    EmitModRm(dst.id, src);
}

void CodeWriter::EmitAluMemReg(uint8_t opIdx, Mem dst, Gpr src) noexcept {
    tw_.Ensure(16);
    if (src.bits == 16) tw_.U8(0x66);
    const bool forceRex = src.bits == 8 && NeedsLowByteRex(src.id);
    EmitRex(src.bits == 64, src.id, dst, forceRex);
    tw_.U8(static_cast<uint8_t>((opIdx << 3) | (src.bits == 8 ? 0u : 1u)));
    EmitModRm(src.id, dst);
}

void CodeWriter::EmitAluImm(uint8_t opIdx, const Rm& dst, uint64_t imm) noexcept {
    tw_.Ensure(16);
    const uint8_t bits = dst.bits;
    if (bits == 8) {
        const bool forceRex = !dst.isMem && NeedsLowByteRex(dst.reg);
        EmitRex(false, opIdx, dst, forceRex);
        tw_.U8(0x80);
        EmitModRm(opIdx, dst);
        tw_.U8(static_cast<uint8_t>(imm));
        return;
    }
    if (bits == 16) tw_.U8(0x66);
    EmitRex(bits == 64, opIdx, dst);
    const int32_t s32 = static_cast<int32_t>(imm);
    if (FitsS8(s32)) {
        tw_.U8(0x83);
        EmitModRm(opIdx, dst);
        tw_.U8(static_cast<uint8_t>(static_cast<int8_t>(s32)));
    } else if (!dst.isMem && dst.reg == 0) {
        tw_.U8(static_cast<uint8_t>((opIdx << 3) | 5u));
        if (bits == 16) tw_.U16(static_cast<uint16_t>(imm));
        else tw_.U32(static_cast<uint32_t>(imm));
    } else {
        tw_.U8(0x81);
        EmitModRm(opIdx, dst);
        if (bits == 16) tw_.U16(static_cast<uint16_t>(imm));
        else tw_.U32(static_cast<uint32_t>(imm));
    }
}

void CodeWriter::test(const Rm& dst, Gpr src) noexcept {
    tw_.Ensure(16);
    if (src.bits == 16) tw_.U8(0x66);
    const bool forceRex = src.bits == 8 && (NeedsLowByteRex(src.id) || (!dst.isMem && NeedsLowByteRex(dst.reg)));
    EmitRex(src.bits == 64, src.id, dst, forceRex);
    tw_.U8(src.bits == 8 ? 0x84u : 0x85u);
    EmitModRm(src.id, dst);
}

void CodeWriter::test(const Rm& dst, uint64_t imm) noexcept {
    tw_.Ensure(16);
    const uint8_t bits = dst.bits;
    if (bits == 8) {
        if (!dst.isMem && dst.reg == 0) {
            tw_.U8(0xA8);
            tw_.U8(static_cast<uint8_t>(imm));
            return;
        }
        const bool forceRex = !dst.isMem && NeedsLowByteRex(dst.reg);
        EmitRex(false, 0, dst, forceRex);
        tw_.U8(0xF6);
        EmitModRm(0, dst);
        tw_.U8(static_cast<uint8_t>(imm));
        return;
    }
    if (bits == 16) tw_.U8(0x66);
    EmitRex(bits == 64, 0, dst);
    if (!dst.isMem && dst.reg == 0) {
        tw_.U8(0xA9);
    } else {
        tw_.U8(0xF7);
        EmitModRm(0, dst);
    }
    if (bits == 16) tw_.U16(static_cast<uint16_t>(imm));
    else tw_.U32(static_cast<uint32_t>(imm));
}

void CodeWriter::EmitUnaryF7(uint8_t digit, Gpr r) noexcept {
    tw_.Ensure(4);
    if (r.bits == 16) tw_.U8(0x66);
    EmitRex(r.bits == 64, digit, r);
    tw_.U8(0xF7);
    EmitModRm(digit, r);
}

void CodeWriter::imul(Gpr dst, const Rm& src) noexcept {
    tw_.Ensure(16);
    if (dst.bits == 16) tw_.U8(0x66);
    EmitRex(dst.bits == 64, dst.id, src);
    tw_.U8(0x0F);
    tw_.U8(0xAF);
    EmitModRm(dst.id, src);
}

void CodeWriter::imul(Gpr dst, const Rm& src, int32_t imm) noexcept {
    tw_.Ensure(16);
    if (dst.bits == 16) tw_.U8(0x66);
    EmitRex(dst.bits == 64, dst.id, src);
    if (FitsS8(imm)) {
        tw_.U8(0x6B);
        EmitModRm(dst.id, src);
        tw_.U8(static_cast<uint8_t>(static_cast<int8_t>(imm)));
    } else {
        tw_.U8(0x69);
        EmitModRm(dst.id, src);
        if (dst.bits == 16) tw_.U16(static_cast<uint16_t>(imm));
        else tw_.U32(static_cast<uint32_t>(imm));
    }
}

void CodeWriter::EmitShiftCl(uint8_t digit, Gpr dst) noexcept {
    tw_.Ensure(4);
    if (dst.bits == 16) tw_.U8(0x66);
    EmitRex(dst.bits == 64, digit, dst);
    tw_.U8(0xD3);
    EmitModRm(digit, dst);
}

void CodeWriter::EmitShiftImm(uint8_t digit, Gpr dst, uint8_t imm) noexcept {
    tw_.Ensure(5);
    if (dst.bits == 16) tw_.U8(0x66);
    EmitRex(dst.bits == 64, digit, dst);
    if (imm == 1) {
        tw_.U8(0xD1);
        EmitModRm(digit, dst);
    } else {
        tw_.U8(0xC1);
        EmitModRm(digit, dst);
        tw_.U8(imm);
    }
}

void CodeWriter::bts(Gpr dst, uint8_t imm) noexcept {
    tw_.Ensure(6);
    EmitRex(dst.bits == 64, 5, dst);
    tw_.U8(0x0F);
    tw_.U8(0xBA);
    EmitModRm(5, dst);
    tw_.U8(imm);
}

void CodeWriter::bsr(Gpr dst, const Rm& src) noexcept {
    tw_.Ensure(16);
    EmitRex(dst.bits == 64, dst.id, src);
    tw_.U8(0x0F);
    tw_.U8(0xBD);
    EmitModRm(dst.id, src);
}

void CodeWriter::lzcnt(Gpr dst, const Rm& src) noexcept {
    tw_.Ensure(16);
    tw_.U8(0xF3);
    EmitRex(dst.bits == 64, dst.id, src);
    tw_.U8(0x0F);
    tw_.U8(0xBD);
    EmitModRm(dst.id, src);
}

void CodeWriter::andn(Gpr dst, Gpr src1, const Rm& src2) noexcept {
    EmitVex(kPpNone, kMap0F38, dst.bits == 64, src1.id, 0xF2, dst.id, src2);
}

void CodeWriter::shlx(Gpr dst, const Rm& src, Gpr cnt) noexcept {
    EmitVex(kPp66, kMap0F38, dst.bits == 64, cnt.id, 0xF7, dst.id, src);
}

void CodeWriter::shrx(Gpr dst, const Rm& src, Gpr cnt) noexcept {
    EmitVex(kPpF2, kMap0F38, dst.bits == 64, cnt.id, 0xF7, dst.id, src);
}

void CodeWriter::sarx(Gpr dst, const Rm& src, Gpr cnt) noexcept {
    EmitVex(kPpF3, kMap0F38, dst.bits == 64, cnt.id, 0xF7, dst.id, src);
}

void CodeWriter::rorx(Gpr dst, const Rm& src, uint8_t imm) noexcept {
    EmitVexImm(kPpF2, kMap0F3A, dst.bits == 64, 0, 0xF0, dst.id, src, imm);
}

void CodeWriter::cmovcc(uint8_t cc, Gpr dst, const Rm& src) noexcept {
    tw_.Ensure(16);
    EmitRex(dst.bits == 64, dst.id, src);
    tw_.U8(0x0F);
    tw_.U8(static_cast<uint8_t>(0x40u | (cc & 0x0Fu)));
    EmitModRm(dst.id, src);
}

void CodeWriter::setcc(uint8_t cc, Reg8 dst) noexcept {
    tw_.Ensure(5);
    EmitRex(false, 0, dst, NeedsLowByteRex(dst.id));
    tw_.U8(0x0F);
    tw_.U8(static_cast<uint8_t>(0x90u | (cc & 0x0Fu)));
    EmitModRm(0, dst);
}

void CodeWriter::EmitSse(uint8_t prefix, uint8_t op, uint8_t reg, const Rm& rm, bool w) noexcept {
    tw_.Ensure(16);
    if (prefix) tw_.U8(prefix);
    EmitRex(w, reg, rm);
    tw_.U8(0x0F);
    tw_.U8(op);
    EmitModRm(reg, rm);
}

void CodeWriter::EmitSse38(uint8_t prefix, uint8_t op, uint8_t reg, const Rm& rm) noexcept {
    tw_.Ensure(16);
    if (prefix) tw_.U8(prefix);
    EmitRex(false, reg, rm);
    tw_.U8(0x0F);
    tw_.U8(0x38);
    tw_.U8(op);
    EmitModRm(reg, rm);
}

void CodeWriter::EmitSseImm(uint8_t prefix, uint8_t op, uint8_t reg, const Rm& rm, uint8_t imm) noexcept {
    tw_.Ensure(16);
    if (prefix) tw_.U8(prefix);
    EmitRex(false, reg, rm);
    tw_.U8(0x0F);
    tw_.U8(op);
    EmitModRm(reg, rm);
    tw_.U8(imm);
}

void CodeWriter::EmitVex(uint8_t pp, uint8_t map, bool w, uint8_t vvvv, uint8_t op, uint8_t reg,
                         const Rm& rm) noexcept {
    tw_.Ensure(16);
    uint8_t base = kNoReg, index = kNoReg;
    if (rm.isMem && !rm.mem.ea.isRip) {
        base = rm.mem.ea.base;
        index = rm.mem.ea.index;
        if (index == 4 && rm.mem.ea.scale == 1 && base != 4 && base != kNoReg) std::swap(base, index);
    }
    const uint8_t rInv = static_cast<uint8_t>(((reg >> 3) & 1u) ^ 1u);
    const uint8_t xInv = static_cast<uint8_t>((rm.isMem && index != kNoReg ? ((index >> 3) & 1u) : 0u) ^ 1u);
    const uint8_t bInv =
        static_cast<uint8_t>((rm.isMem ? (base != kNoReg ? ((base >> 3) & 1u) : 0u) : ((rm.reg >> 3) & 1u)) ^ 1u);
    const uint8_t vInv = static_cast<uint8_t>((~vvvv) & 0x0Fu);
    if (xInv && bInv && !w && map == kMap0F) {
        tw_.U8(0xC5);
        tw_.U8(static_cast<uint8_t>((rInv << 7) | (vInv << 3) | (pp & 3u)));
    } else {
        tw_.U8(0xC4);
        tw_.U8(static_cast<uint8_t>((rInv << 7) | (xInv << 6) | (bInv << 5) | (map & 0x1Fu)));
        tw_.U8(static_cast<uint8_t>((w ? 0x80u : 0u) | (vInv << 3) | (pp & 3u)));
    }
    tw_.U8(op);
    EmitModRm(reg, rm);
}

void CodeWriter::EmitVexImm(uint8_t pp, uint8_t map, bool w, uint8_t vvvv, uint8_t op, uint8_t reg, const Rm& rm,
                            uint8_t imm) noexcept {
    EmitVex(pp, map, w, vvvv, op, reg, rm);
    tw_.U8(imm);
}

}  // namespace poyo::backend::x64
