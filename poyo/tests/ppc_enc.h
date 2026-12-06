// Shared constexpr PowerPC 750CL instruction encoders built on poyo::isa::Encode.
#pragma once

#include "isa/decode.h"

#include <cstdint>

namespace poyo_test::ppc {

using poyo::isa::Opcode;

constexpr uint32_t E(Opcode op) { return poyo::isa::Encode(op); }

constexpr uint32_t DForm(Opcode op, uint32_t d, uint32_t a, int32_t imm) {
    return E(op) | (d << 21) | (a << 16) | (static_cast<uint32_t>(imm) & 0xFFFFu);
}

constexpr uint32_t XForm(Opcode op, uint32_t d, uint32_t a, uint32_t b, bool rc = false, bool oe = false) {
    const bool hasOe = poyo::isa::Has(op, poyo::isa::kOpOe);
    return E(op) | (d << 21) | (a << 16) | (b << 11) | ((oe && hasOe) ? 0x400u : 0u) | (rc ? 1u : 0u);
}

constexpr uint32_t MForm(Opcode op, uint32_t a, uint32_t s, uint32_t shOrB, uint32_t mb, uint32_t me, bool rc = false) {
    return E(op) | (s << 21) | (a << 16) | (shOrB << 11) | (mb << 6) | (me << 1) | (rc ? 1u : 0u);
}

constexpr uint32_t AForm(Opcode op, uint32_t d, uint32_t a, uint32_t b, uint32_t c, bool rc = false) {
    const bool aForm = poyo::isa::Info(op).xoKind == poyo::isa::XoKind::X5;
    return E(op) | (d << 21) | (a << 16) | (b << 11) | (aForm ? (c << 6) : 0u) | (rc ? 1u : 0u);
}

constexpr uint32_t Cmp(Opcode op, uint32_t crf, uint32_t a, uint32_t bOrImm) {
    const bool imm = op == Opcode::Cmpi || op == Opcode::Cmpli;
    return E(op) | (crf << 23) | (a << 16) | (imm ? (bOrImm & 0xFFFFu) : (bOrImm << 11));
}
constexpr uint32_t Cmpi(uint32_t crf, uint32_t ra, int32_t simm) {
    return Cmp(Opcode::Cmpi, crf, ra, static_cast<uint32_t>(simm));
}
constexpr uint32_t Cmpli(uint32_t crf, uint32_t ra, uint32_t uimm) { return Cmp(Opcode::Cmpli, crf, ra, uimm); }
constexpr uint32_t CmpReg(uint32_t crf, uint32_t ra, uint32_t rb, bool logical = false) {
    return Cmp(logical ? Opcode::Cmpl : Opcode::Cmp, crf, ra, rb);
}

constexpr uint32_t Rlwinm(uint32_t ra, uint32_t rs, uint32_t sh, uint32_t mb, uint32_t me, bool rc = false) {
    return MForm(Opcode::Rlwinm, ra, rs, sh, mb, me, rc);
}

constexpr uint32_t B(int32_t disp, bool lk = false, bool aa = false) {
    return E(Opcode::B) | (static_cast<uint32_t>(disp) & 0x03FFFFFCu) | (aa ? 2u : 0u) | (lk ? 1u : 0u);
}
constexpr uint32_t Bc(uint32_t bo, uint32_t bi, int32_t disp, bool lk = false, bool aa = false) {
    return E(Opcode::Bc) | (bo << 21) | (bi << 16) | (static_cast<uint32_t>(disp) & 0xFFFCu) | (aa ? 2u : 0u) |
           (lk ? 1u : 0u);
}
constexpr uint32_t BcReg(Opcode op, uint32_t bo, uint32_t bi, bool lk = false) {
    return E(op) | (bo << 21) | (bi << 16) | (lk ? 1u : 0u);
}
constexpr uint32_t Bclr(uint32_t bo, uint32_t bi, bool lk = false) { return BcReg(Opcode::Bclr, bo, bi, lk); }
constexpr uint32_t Bcctr(uint32_t bo, uint32_t bi, bool lk = false) { return BcReg(Opcode::Bcctr, bo, bi, lk); }

constexpr uint32_t CrOp(Opcode op, uint32_t d, uint32_t a, uint32_t b) {
    return E(op) | (d << 21) | (a << 16) | (b << 11);
}
constexpr uint32_t SprOp(Opcode op, uint32_t r, uint32_t spr) { return E(op) | (r << 21) | poyo::isa::SprField(spr); }
constexpr uint32_t Mtspr(uint32_t spr, uint32_t rs) { return SprOp(Opcode::Mtspr, rs, spr); }
constexpr uint32_t Mfspr(uint32_t rd, uint32_t spr) { return SprOp(Opcode::Mfspr, rd, spr); }
constexpr uint32_t Mtcrf(uint32_t crm, uint32_t rs) { return E(Opcode::Mtcrf) | (rs << 21) | ((crm & 0xFFu) << 12); }
constexpr uint32_t Mfcr(uint32_t rd) { return E(Opcode::Mfcr) | (rd << 21); }

constexpr uint32_t Li(uint32_t rd, int32_t v) { return DForm(Opcode::Addi, rd, 0, v); }
constexpr uint32_t Lis(uint32_t rd, uint32_t hi) {
    return DForm(Opcode::Addis, rd, 0, static_cast<int32_t>(hi & 0xFFFFu));
}
constexpr uint32_t Ori(uint32_t ra, uint32_t rs, uint32_t uimm) {
    return DForm(Opcode::Ori, rs, ra, static_cast<int32_t>(uimm));
}

constexpr uint32_t PsqD(Opcode op, uint32_t fd, uint32_t ra, int32_t disp, uint32_t w, uint32_t i) {
    return E(op) | (fd << 21) | (ra << 16) | ((w & 1u) << 15) | ((i & 7u) << 12) | (static_cast<uint32_t>(disp) & 0xFFFu);
}
constexpr uint32_t PsqX(Opcode op, uint32_t fd, uint32_t ra, uint32_t rb, uint32_t w, uint32_t i) {
    return E(op) | (fd << 21) | (ra << 16) | (rb << 11) | ((w & 1u) << 10) | ((i & 7u) << 7);
}

inline constexpr uint32_t kBlr = 0x4E800020u;
inline constexpr uint32_t kNop = 0x60000000u;
inline constexpr uint32_t kMflrR0 = 0x7C0802A6u;
inline constexpr uint32_t kMtlrR0 = 0x7C0803A6u;

}  // namespace poyo_test::ppc
