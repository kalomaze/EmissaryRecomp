// Reference interpreter: integer, condition register, branch and system instructions, and small programs.
#include "interp_test_util.h"

using namespace interp_test;
using poyo::isa::kCrEq;
using poyo::isa::kCrGt;
using poyo::isa::kCrLt;
using poyo::isa::kCrSo;
namespace spr = poyo::spr;
using poyo::kXerOv;
using poyo::kXerSo;

namespace {

// A negative compare difference / record result reads LT and SO: Dolphin's SO is bit 59, a sign copy (cr.h).
constexpr uint32_t kCrNeg = kCrLt | kCrSo;

uint32_t Cr0Of(uint32_t v) { return static_cast<int32_t>(v) < 0 ? kCrNeg : v == 0 ? kCrEq : kCrGt; }

struct XoCase {
    Opcode op;
    uint32_t a, b;
    uint8_t caIn;
    bool oe, rc;
    uint8_t soovIn;
    uint32_t d;
    uint8_t caOut;
    uint8_t soovOut;
};

template <size_t N>
void CheckXoCases(const XoCase (&cases)[N]) {
    for (const XoCase& k : cases) {
        Cpu c;
        c.s.gpr[4] = k.a;
        c.s.gpr[5] = k.b;
        c.s.xerCa = k.caIn;
        c.s.xerSoOv = k.soovIn;
        c.SetCr(0, 0xAu);
        const char* mn = poyo::isa::Mnemonic(k.op);
        CHECK_MSG(c.Exec(XForm(k.op, 3, 4, 5, k.rc, k.oe)) == ExitReason::None, "%s", mn);
        CHECK_EQ(c.s.pc, kPc + 4);
        CHECK_MSG(c.s.gpr[3] == k.d, "%s(%08x, %08x): %08x != %08x", mn, k.a, k.b, c.s.gpr[3], k.d);
        CHECK_MSG(c.s.xerCa == k.caOut, "%s(%08x, %08x) ca: %u != %u", mn, k.a, k.b, c.s.xerCa, k.caOut);
        CHECK_MSG(c.s.xerSoOv == k.soovOut, "%s(%08x, %08x) soov: %x != %x", mn, k.a, k.b, c.s.xerSoOv, k.soovOut);
        CHECK_MSG(c.Cr(0) == (k.rc ? Cr0Of(k.d) : 0xAu), "%s(%08x, %08x) cr0: %x", mn, k.a, k.b, c.Cr(0));
    }
}

uint64_t FakeTimebase(void*) noexcept { return 0x0000001234567890ull; }

}  // namespace

TEST(interp_addi_addis) {
    Cpu c;
    c.s.gpr[0] = 100;
    c.s.gpr[4] = 0x10;
    c.Exec(DForm(Opcode::Addi, 3, 0, -1));  // li r3, -1: rA=0 reads as 0, not r0
    CHECK_EQ(c.s.gpr[3], 0xFFFFFFFFu);
    c.Exec(DForm(Opcode::Addi, 3, 4, -0x20));
    CHECK_EQ(c.s.gpr[3], 0xFFFFFFF0u);
    c.Exec(DForm(Opcode::Addis, 3, 0, 0x8000));
    CHECK_EQ(c.s.gpr[3], 0x80000000u);
    c.Exec(DForm(Opcode::Addis, 3, 4, -1));
    CHECK_EQ(c.s.gpr[3], 0xFFFF0010u);
    CHECK_EQ(c.s.pc, kPc + 4);
}

TEST(interp_addic_subfic_mulli) {
    struct Case {
        Opcode op;
        uint32_t a;
        int32_t imm;
        uint8_t soovIn;
        uint32_t d;
        uint8_t ca;
    };
    // subfic: rD = SIMM - rA; CA = no borrow (rA <= SIMM unsigned), always set for rA = 0.
    // addic.: XER[SO] is not copied to CR0 (Jit64 ComputeRC).
    const Case cases[] = {
        {Opcode::Addic, 0xFFFFFFFFu, 1, 0, 0u, 1},
        {Opcode::Addic, 5u, -6, 0, 0xFFFFFFFFu, 0},
        {Opcode::Addic, 5u, -5, 0, 0u, 1},
        {Opcode::AddicRc, 5u, -6, 0, 0xFFFFFFFFu, 0},
        {Opcode::AddicRc, 5u, -5, kXerSo, 0u, 1},
        {Opcode::Subfic, 0u, 0, 0, 0u, 1},
        {Opcode::Subfic, 5u, 3, 0, 0xFFFFFFFEu, 0},
        {Opcode::Subfic, 5u, 5, 0, 0u, 1},
        {Opcode::Subfic, 5u, -1, 0, 0xFFFFFFFAu, 1},
        {Opcode::Mulli, 0x7FFFFFFFu, 2, 0, 0xFFFFFFFEu, 0},
        {Opcode::Mulli, 0xFFFFFFFDu, -7, 0, 21u, 0},
    };
    for (const Case& k : cases) {
        Cpu c;
        c.s.gpr[4] = k.a;
        c.s.xerSoOv = k.soovIn;
        c.SetCr(0, 0);
        c.Exec(DForm(k.op, 3, 4, k.imm));
        CHECK_EQ(c.s.gpr[3], k.d);
        if (poyo::isa::Has(k.op, poyo::isa::kOpWritesCa)) CHECK_EQ(c.s.xerCa, k.ca);
        if (poyo::isa::Has(k.op, poyo::isa::kOpSetsCr0)) CHECK_EQ(c.Cr(0), Cr0Of(k.d));
    }
}

TEST(interp_add_family_carry_overflow) {
    // addme: rA + CA - 1; CA out is true carry (Jit64's ADC: a != 0 or CA in).
    const XoCase cases[] = {
        {Opcode::Add, 0x7FFFFFFFu, 1, 0, true, true, 0, 0x80000000u, 0, kXerSo | kXerOv},
        {Opcode::Add, 1, 2, 0, true, true, kXerSo | kXerOv, 3u, 0, kXerSo},  // OV cleared, SO sticky, not in CR0
        {Opcode::Add, 0x80000000u, 0x80000000u, 1, true, false, 0, 0u, 1, kXerSo | kXerOv},  // CA untouched
        {Opcode::Add, 0x7FFFFFFFu, 1, 0, false, false, 0, 0x80000000u, 0, 0},                // OE=0: XER untouched
        {Opcode::Addc, 0xFFFFFFFFu, 1, 0, true, true, 0, 0u, 1, 0},
        {Opcode::Addc, 0xFFFFFFFEu, 1, 0, true, true, 0, 0xFFFFFFFFu, 0, 0},
        {Opcode::Adde, 0xFFFFFFFFu, 0, 1, true, true, 0, 0u, 1, 0},
        {Opcode::Adde, 0xFFFFFFFFu, 0, 0, true, true, 0, 0xFFFFFFFFu, 0, 0},
        {Opcode::Adde, 0x7FFFFFFFu, 0, 1, true, true, 0, 0x80000000u, 0, kXerSo | kXerOv},
        {Opcode::Adde, 0xFFFFFFFFu, 0xFFFFFFFFu, 1, true, true, 0, 0xFFFFFFFFu, 1, 0},
        {Opcode::Addme, 0, 0, 0, true, true, 0, 0xFFFFFFFFu, 0, 0},
        {Opcode::Addme, 0, 0, 1, true, true, 0, 0u, 1, 0},
        {Opcode::Addme, 5, 0, 1, true, true, 0, 5u, 1, 0},
        {Opcode::Addme, 1, 0, 0, true, true, 0, 0u, 1, 0},
        {Opcode::Addme, 0x80000000u, 0, 0, true, true, 0, 0x7FFFFFFFu, 1, kXerSo | kXerOv},
        {Opcode::Addze, 0xFFFFFFFFu, 0, 1, true, true, 0, 0u, 1, 0},
        {Opcode::Addze, 0x7FFFFFFFu, 0, 1, true, true, 0, 0x80000000u, 0, kXerSo | kXerOv},
    };
    CheckXoCases(cases);
}

TEST(interp_subtract_family) {
    // subf: rB - rA; subfc: CA = no borrow (rB >= rA); subfe: ~rA + rB + CA;
    // subfme: ~rA + CA - 1 (CA out: true carry as Jit64); subfze: ~rA + CA.
    const XoCase cases[] = {
        {Opcode::Subf, 3, 10, 0, true, true, 0, 7u, 0, 0},
        {Opcode::Subf, 1, 0x80000000u, 0, true, true, 0, 0x7FFFFFFFu, 0, kXerSo | kXerOv},
        {Opcode::Subf, 0x80000000u, 0, 0, true, true, 0, 0x80000000u, 0, kXerSo | kXerOv},
        {Opcode::Subfc, 3, 10, 0, true, true, 0, 7u, 1, 0},
        {Opcode::Subfc, 10, 3, 0, true, true, 0, 0xFFFFFFF9u, 0, 0},
        {Opcode::Subfc, 0, 0, 0, true, true, 0, 0u, 1, 0},
        {Opcode::Subfc, 5, 5, 0, true, true, 0, 0u, 1, 0},
        {Opcode::Subfe, 5, 5, 0, true, true, 0, 0xFFFFFFFFu, 0, 0},
        {Opcode::Subfe, 5, 5, 1, true, true, 0, 0u, 1, 0},
        {Opcode::Subfe, 0, 0xFFFFFFFFu, 1, true, true, 0, 0xFFFFFFFFu, 1, 0},
        {Opcode::Subfme, 0, 0, 1, true, true, 0, 0xFFFFFFFFu, 1, 0},
        {Opcode::Subfme, 0xFFFFFFFFu, 0, 0, true, true, 0, 0xFFFFFFFFu, 0, 0},
        {Opcode::Subfme, 0xFFFFFFFFu, 0, 1, true, true, 0, 0u, 1, 0},
        {Opcode::Subfze, 0, 0, 1, true, true, 0, 0u, 1, 0},
        {Opcode::Subfze, 0, 0, 0, true, true, 0, 0xFFFFFFFFu, 0, 0},
        {Opcode::Subfze, 0x80000000u, 0, 0, true, true, 0, 0x7FFFFFFFu, 0, 0},
        {Opcode::Subfze, 0x80000000u, 0, 1, true, true, 0, 0x80000000u, 0, kXerSo | kXerOv},
        {Opcode::Neg, 5, 0, 0, true, true, 0, 0xFFFFFFFBu, 0, 0},
        {Opcode::Neg, 0x80000000u, 0, 0, true, true, 0, 0x80000000u, 0, kXerSo | kXerOv},
        {Opcode::Neg, 0, 0, 0, true, true, 0, 0u, 0, 0},
    };
    CheckXoCases(cases);
}

TEST(interp_multiply_divide) {
    const XoCase cases[] = {
        {Opcode::Mullw, 0x10000u, 0x10000u, 0, true, true, 0, 0u, 0, kXerSo | kXerOv},
        {Opcode::Mullw, 0xFFFFFFFFu, 0x80000000u, 0, true, true, 0, 0x80000000u, 0, kXerSo | kXerOv},
        {Opcode::Mullw, 0xFFFF8000u, 0x10000u, 0, true, true, 0, 0x80000000u, 0, 0},
        {Opcode::Mulhw, 0xFFFFFFFFu, 0xFFFFFFFFu, 0, true, true, 0, 0u, 0, 0},
        {Opcode::Mulhw, 0x80000000u, 0x7FFFFFFFu, 0, true, true, 0, 0xC0000000u, 0, 0},
        {Opcode::Mulhwu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0, true, true, 0, 0xFFFFFFFEu, 0, 0},
        {Opcode::Mulhwu, 0x80000000u, 2, 0, true, true, 0, 1u, 0, 0},
        {Opcode::Divw, static_cast<uint32_t>(-7), 2, 0, true, true, 0, static_cast<uint32_t>(-3), 0, 0},
        {Opcode::Divw, 7, 0, 0, true, true, 0, 0u, 0, kXerSo | kXerOv},
        {Opcode::Divw, static_cast<uint32_t>(-7), 0, 0, true, true, 0, 0xFFFFFFFFu, 0, kXerSo | kXerOv},
        {Opcode::Divw, 0x80000000u, 0xFFFFFFFFu, 0, true, true, 0, 0xFFFFFFFFu, 0, kXerSo | kXerOv},
        {Opcode::Divw, 0x80000000u, 1, 0, true, true, 0, 0x80000000u, 0, 0},
        {Opcode::Divwu, 0xFFFFFFFFu, 2, 0, true, true, 0, 0x7FFFFFFFu, 0, 0},
        {Opcode::Divwu, 0xFFFFFFFFu, 0, 0, true, true, 0, 0u, 0, kXerSo | kXerOv},
        {Opcode::Divwu, 0xFFFFFFFFu, 0, 0, false, true, 0, 0u, 0, 0},  // OE=0: XER untouched
    };
    CheckXoCases(cases);
}

TEST(interp_logical) {
    struct Case {
        Opcode op;
        uint32_t expect;
    };
    const uint32_t s = 0xF0F0FF00u, b = 0xFF00F0F0u;
    const Case cases[] = {
        {Opcode::And, s & b},       {Opcode::Andc, s & ~b},     {Opcode::Or, s | b},  {Opcode::Orc, s | ~b},
        {Opcode::Nor, ~(s | b)},    {Opcode::Nand, ~(s & b)},   {Opcode::Eqv, ~(s ^ b)}, {Opcode::Xor, s ^ b},
    };
    for (const Case& k : cases) {
        Cpu c;
        c.s.gpr[4] = s;
        c.s.gpr[5] = b;
        c.Exec(XForm(k.op, 4, 3, 5, true));  // rA=3, rS=4, rB=5
        CHECK_MSG(c.s.gpr[3] == k.expect, "%s", poyo::isa::Mnemonic(k.op));
        CHECK_EQ(c.Cr(0), Cr0Of(k.expect));
    }
    struct ImmLog {
        Opcode op;
        uint32_t s;
        int32_t imm;
        uint32_t expect;
    };
    const ImmLog imms[] = {
        {Opcode::Ori, 0x12345678u, 0xFFFF, 0x1234FFFFu},
        {Opcode::Oris, 0x12345678u, 0xFFFF, 0xFFFF5678u},
        {Opcode::Xori, 0x12345678u, 0xFFFF, 0x1234A987u},
        {Opcode::Xoris, 0x12345678u, 0xFFFF, 0xEDCB5678u},
        {Opcode::AndiRc, 0x12345678u, 0x0F00, 0x0600u},
        {Opcode::AndisRc, 0x12345678u, 0x0001, 0u},
        {Opcode::AndisRc, 0x80000000u, 0x8000, 0x80000000u},
    };
    for (const ImmLog& k : imms) {
        Cpu c;
        c.s.gpr[4] = k.s;
        c.SetCr(0, 0);
        c.Exec(DForm(k.op, 4, 3, k.imm));
        CHECK_EQ(c.s.gpr[3], k.expect);
        if (poyo::isa::Has(k.op, poyo::isa::kOpSetsCr0)) CHECK_EQ(c.Cr(0), Cr0Of(k.expect));
    }

    // Count leading zeros, sign extension.
    Cpu c;
    const uint32_t clz[][2] = {{0, 32}, {1, 31}, {0x80000000u, 0}, {0x00010000u, 15}, {0xFFFFFFFFu, 0}};
    for (auto& k : clz) {
        c.s.gpr[4] = k[0];
        c.Exec(XForm(Opcode::Cntlzw, 4, 3, 0, true));
        CHECK_EQ(c.s.gpr[3], k[1]);
        CHECK_EQ(c.Cr(0), k[1] == 0 ? kCrEq : kCrGt);
    }
    c.s.gpr[4] = 0x12345680;
    c.Exec(XForm(Opcode::Extsb, 4, 3, 0, true));
    CHECK_EQ(c.s.gpr[3], 0xFFFFFF80u);
    CHECK_EQ(c.Cr(0), kCrNeg);
    c.s.gpr[4] = 0x1234807F;
    c.Exec(XForm(Opcode::Extsb, 4, 3, 0));
    CHECK_EQ(c.s.gpr[3], 0x7Fu);
    c.Exec(XForm(Opcode::Extsh, 4, 3, 0));
    CHECK_EQ(c.s.gpr[3], 0xFFFF807Fu);
}

TEST(interp_shifts) {
    struct Case {
        uint32_t value, amount, slw, srw, sraw, ca;
    };
    const Case cases[] = {
        {0x80000001u, 0, 0x80000001u, 0x80000001u, 0x80000001u, 0},
        {0x80000001u, 1, 0x00000002u, 0x40000000u, 0xC0000000u, 1},
        {0x80000000u, 1, 0x00000000u, 0x40000000u, 0xC0000000u, 0},  // only zeros shifted out: CA 0
        {0x80000001u, 31, 0x80000000u, 0x00000001u, 0xFFFFFFFFu, 1},
        {0x80000001u, 32, 0, 0, 0xFFFFFFFFu, 1},
        {0x80000001u, 63, 0, 0, 0xFFFFFFFFu, 1},
        {0x80000001u, 64, 0x80000001u, 0x80000001u, 0x80000001u, 0},  // only 6 bits count: 64 is 0
        {0x7FFFFFFFu, 32, 0, 0, 0, 0},
        {0x7FFFFFFFu, 4, 0xFFFFFFF0u, 0x07FFFFFFu, 0x07FFFFFFu, 0},  // positive: CA 0
        {0xFFFFFFFFu, 33, 0, 0, 0xFFFFFFFFu, 1},
    };
    for (const Case& k : cases) {
        Cpu c;
        c.s.gpr[4] = k.value;
        c.s.gpr[5] = k.amount;
        c.s.xerCa = 1;
        c.Exec(XForm(Opcode::Slw, 4, 3, 5, true));
        CHECK_MSG(c.s.gpr[3] == k.slw, "slw %08x by %u: %08x", k.value, k.amount, c.s.gpr[3]);
        CHECK_EQ(c.Cr(0), Cr0Of(k.slw));
        c.Exec(XForm(Opcode::Srw, 4, 3, 5));
        CHECK_MSG(c.s.gpr[3] == k.srw, "srw %08x by %u: %08x", k.value, k.amount, c.s.gpr[3]);
        CHECK_EQ(c.s.xerCa, 1u);  // slw / srw leave CA
        c.Exec(XForm(Opcode::Sraw, 4, 3, 5, true));
        CHECK_MSG(c.s.gpr[3] == k.sraw, "sraw %08x by %u: %08x", k.value, k.amount, c.s.gpr[3]);
        CHECK_EQ(c.s.xerCa, k.ca);
        CHECK_EQ(c.Cr(0), Cr0Of(k.sraw));
        if (k.amount < 32) {
            c.s.xerCa = 1;
            c.Exec(E(Opcode::Srawi) | (4u << 21) | (3u << 16) | (k.amount << 11) | 1u);
            CHECK_EQ(c.s.gpr[3], k.sraw);
            CHECK_EQ(c.s.xerCa, k.ca);
        }
    }
}

TEST(interp_rotates) {
    Cpu c;
    c.s.gpr[4] = 0x12345678;
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 8, 0, 31));  // rotlwi 8
    CHECK_EQ(c.s.gpr[3], 0x34567812u);
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 0, 24, 31));  // clrlwi 24
    CHECK_EQ(c.s.gpr[3], 0x78u);
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 2, 0, 29));  // slwi 2
    CHECK_EQ(c.s.gpr[3], 0x48D159E0u);
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 28, 4, 31));  // srwi 4
    CHECK_EQ(c.s.gpr[3], 0x01234567u);
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 0, 28, 3));  // MB > ME: mask 0xF000000F
    CHECK_EQ(c.s.gpr[3], 0x10000008u);
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 0, 16, 15));  // MB = ME + 1: full mask
    CHECK_EQ(c.s.gpr[3], 0x12345678u);
    c.s.gpr[4] = 0x80000000;
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 0, 0, 0, true));
    CHECK_EQ(c.s.gpr[3], 0x80000000u);
    CHECK_EQ(c.Cr(0), kCrNeg);

    // rlwimi inserts under the mask, keeps rA elsewhere.
    c.s.gpr[3] = 0xAAAAAAAA;
    c.s.gpr[4] = 0x000000FF;
    c.Exec(MForm(Opcode::Rlwimi, 3, 4, 8, 16, 23));
    CHECK_EQ(c.s.gpr[3], 0xAAAAFFAAu);
    c.s.gpr[3] = 0xAAAAAAAA;
    c.Exec(MForm(Opcode::Rlwimi, 3, 4, 0, 30, 1));  // wrapping mask 0xC0000003
    CHECK_EQ(c.s.gpr[3], 0x2AAAAAABu);

    // rlwnm uses rB's low 5 bits.
    c.s.gpr[4] = 0x12345678;
    c.s.gpr[5] = 36;  // = 4
    c.Exec(MForm(Opcode::Rlwnm, 3, 4, 5, 0, 31));
    CHECK_EQ(c.s.gpr[3], 0x23456781u);
    c.s.gpr[5] = 0xFFFFFFE0u;  // = 0
    c.Exec(MForm(Opcode::Rlwnm, 3, 4, 5, 0, 31));
    CHECK_EQ(c.s.gpr[3], 0x12345678u);
}

TEST(interp_rlwinm_record_jit64_quirk) {
    // Jit64::rlwinmx's general path stores CR0 sign-extended only when MB == 0 (needs_sext = MB == 0): a wrapping
    // mask (MB > ME) whose pre-rotate mask is not 0xFF / 0xFFFF gives a negative result a zero-extended CR0, which
    // reads GT (no LT, no SO).
    Cpu c;
    c.s.gpr[4] = 0x80000001u;
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 0, 31, 0, true));  // mask 0x80000001
    CHECK_EQ(c.s.gpr[3], 0x80000001u);
    CHECK_EQ(c.Cr(0), kCrGt);
    CHECK_EQ(static_cast<uint64_t>(c.s.cr[0]), 0x80000001ull);
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 0, 16, 15, true));  // MB = ME + 1: full mask, still MB != 0
    CHECK_EQ(c.s.gpr[3], 0x80000001u);
    CHECK_EQ(c.Cr(0), kCrGt);
    c.s.gpr[4] = 0x00000001u;
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 0, 31, 0, true));  // positive result: same either way
    CHECK_EQ(c.Cr(0), kCrGt);
    c.s.gpr[4] = 0x00000002u;
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 0, 31, 0, true));  // 0 result
    CHECK_EQ(c.s.gpr[3], 0u);
    CHECK_EQ(c.Cr(0), kCrEq);
    // Pre-rotate mask 0xFF / 0xFFFF (Jit64's MOVZX + ROL path): sign-extended when the mask's top bit is set.
    c.s.gpr[4] = 0xFFFFFFFFu;
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 28, 28, 3, true));  // mask 0xF000000F = rotl(0xFF, 28)
    CHECK_EQ(c.s.gpr[3], 0xF000000Fu);
    CHECK_EQ(c.Cr(0), kCrNeg);
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 24, 24, 7, true));  // mask 0xFF0000FF = rotl(0xFFFF, 24)
    CHECK_EQ(c.s.gpr[3], 0xFF0000FFu);
    CHECK_EQ(c.Cr(0), kCrNeg);
    // MB = 0: the ordinary sign-extended record.
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 0, 0, 3, true));
    CHECK_EQ(c.Cr(0), kCrNeg);
    // Rc = 0 leaves CR0; rlwnm. and rlwimi. are not affected.
    c.SetCr(0, kCrEq);
    c.s.gpr[4] = 0x80000001u;
    c.Exec(MForm(Opcode::Rlwinm, 3, 4, 0, 31, 0, false));
    CHECK_EQ(c.Cr(0), kCrEq);
    c.s.gpr[5] = 0;
    c.Exec(MForm(Opcode::Rlwnm, 3, 4, 5, 31, 0, true));
    CHECK_EQ(c.Cr(0), kCrNeg);
    c.s.gpr[3] = 0;
    c.Exec(MForm(Opcode::Rlwimi, 3, 4, 0, 31, 0, true));
    CHECK_EQ(c.Cr(0), kCrNeg);
}

TEST(interp_compares_and_so) {
    Cpu c;
    c.s.gpr[4] = 0xFFFFFFFF;
    c.s.gpr[5] = 1;
    c.Exec(Cmp(Opcode::Cmp, 3, 4, 5));
    CHECK_EQ(c.Cr(3), kCrNeg);  // signed: -1 < 1 (a negative difference also reads SO)
    c.Exec(Cmp(Opcode::Cmpl, 4, 4, 5));
    CHECK_EQ(c.Cr(4), kCrGt);  // unsigned
    c.Exec(Cmp(Opcode::Cmpi, 0, 4, 0xFFFF));
    CHECK_EQ(c.Cr(0), kCrEq);  // -1 == SIMM -1
    c.Exec(Cmp(Opcode::Cmpli, 7, 4, 0xFFFF));
    CHECK_EQ(c.Cr(7), kCrGt);  // UIMM 0xFFFF zero-extended
    c.s.gpr[4] = 0x80000000;
    c.s.gpr[5] = 0x7FFFFFFF;
    c.Exec(Cmp(Opcode::Cmp, 1, 4, 5));
    CHECK_EQ(c.Cr(1), kCrNeg);
    c.Exec(Cmp(Opcode::Cmpl, 1, 4, 5));
    CHECK_EQ(c.Cr(1), kCrGt);
    // XER[SO] is never copied into a compare or record form (Jit64 cmpXX / ComputeRC).
    c.s.xerSoOv = kXerSo;
    c.Exec(Cmp(Opcode::Cmp, 2, 5, 5));
    CHECK_EQ(c.Cr(2), kCrEq);
    c.Exec(Cmp(Opcode::Cmpli, 2, 5, 0));
    CHECK_EQ(c.Cr(2), kCrGt);
    c.s.gpr[4] = 0;
    c.Exec(XForm(Opcode::Or, 4, 3, 4, true));
    CHECK_EQ(c.Cr(0), kCrEq);
    // Other fields stay.
    CHECK_EQ(c.Cr(3), kCrNeg);
    CHECK_EQ(c.Cr(4), kCrGt);
}

TEST(interp_cr_logic) {
    // Every op on every combination of two bits in different fields, result into a third field's bit.
    struct Op {
        Opcode op;
        bool (*f)(bool, bool);
    };
    const Op ops[] = {
        {Opcode::Crand, [](bool a, bool b) { return a && b; }},
        {Opcode::Crandc, [](bool a, bool b) { return a && !b; }},
        {Opcode::Creqv, [](bool a, bool b) { return a == b; }},
        {Opcode::Crnand, [](bool a, bool b) { return !(a && b); }},
        {Opcode::Crnor, [](bool a, bool b) { return !(a || b); }},
        {Opcode::Cror, [](bool a, bool b) { return a || b; }},
        {Opcode::Crorc, [](bool a, bool b) { return a || !b; }},
        {Opcode::Crxor, [](bool a, bool b) { return a != b; }},
    };
    for (const Op& o : ops)
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b)
                for (int old = 0; old < 2; ++old) {
                    Cpu c;
                    c.SetCr(1, a ? kCrGt : 0);        // bit 5
                    c.SetCr(6, b ? kCrSo : kCrLt);    // bit 27
                    c.SetCr(3, old ? 0xF : 0x0);      // destination bit 14 (cr3 EQ)
                    c.Exec(CrOp(o.op, 14, 5, 27));
                    const uint32_t expect = (old ? 0xFu : 0u) & ~kCrEq;
                    CHECK_EQ(c.Cr(3), expect | (o.f(a, b) ? kCrEq : 0u));
                    CHECK_EQ(c.Cr(1), a ? kCrGt : 0u);
                }
    // Same-bit idioms: crset / crclr / crmove / crnot.
    Cpu c;
    c.SetCr(0, kCrLt);
    c.SetCr(1, 0);
    c.SetCr(7, 0);  // a zeroed field value reads as EQ: start from an empty nibble
    c.Exec(CrOp(Opcode::Creqv, 6, 6, 6));  // crset cr1 EQ
    CHECK_EQ(c.Cr(1), kCrEq);
    c.Exec(CrOp(Opcode::Crxor, 6, 6, 6));  // crclr
    CHECK_EQ(c.Cr(1), 0u);
    c.Exec(CrOp(Opcode::Cror, 31, 0, 0));  // crmove cr7 SO = cr0 LT
    CHECK_EQ(c.Cr(7), kCrSo);
    c.Exec(CrOp(Opcode::Crnor, 29, 0, 0));  // crnot cr7 GT = !cr0 LT
    CHECK_EQ(c.Cr(7), kCrSo);
}

TEST(interp_mcrf_mfcr_mtcrf_mcrxr) {
    Cpu c;
    c.SetCr(7, 0xA);
    c.Exec(E(Opcode::Mcrf) | (2u << 23) | (7u << 18));
    CHECK_EQ(c.Cr(2), 0xAu);
    CHECK_EQ(c.Cr(7), 0xAu);
    int64_t f[8];
    poyo::isa::CrvUnpack(0x13579BDFu, f);
    for (int i = 0; i < 8; ++i) c.s.cr[i] = f[i];
    c.Exec(E(Opcode::Mfcr) | (3u << 21));
    CHECK_EQ(c.s.gpr[3], 0x13579BDFu);

    const uint32_t masks[] = {0xFF, 0x80, 0x01, 0x5A, 0x00};
    for (uint32_t crm : masks) {
        Cpu d;
        poyo::isa::CrvUnpack(0x13579BDFu, f);
        for (int i = 0; i < 8; ++i) d.s.cr[i] = f[i];
        d.s.gpr[4] = 0xECA86420u;
        d.Exec(E(Opcode::Mtcrf) | (4u << 21) | (crm << 12));
        uint32_t mask = 0;
        for (int i = 0; i < 8; ++i)
            if (crm & (1u << i)) mask |= 0xFu << (i * 4);
        CHECK_EQ(d.PackedCr(), (0x13579BDFu & ~mask) | (0xECA86420u & mask));
    }

    // mcrxr: the field is XER[SO OV CA 0], and those bits clear.
    c.s.xerSoOv = kXerSo | kXerOv;
    c.s.xerCa = 1;
    c.s.xerByteCount = 9;
    c.Exec(E(Opcode::Mcrxr) | (5u << 23));
    CHECK_EQ(c.Cr(5), 0xEu);
    CHECK_EQ(c.s.xerSoOv, 0u);
    CHECK_EQ(c.s.xerCa, 0u);
    CHECK_EQ(c.s.xerByteCount, 9u);
    c.s.xerCa = 1;
    c.Exec(E(Opcode::Mcrxr) | (5u << 23));
    CHECK_EQ(c.Cr(5), 0x2u);
}

TEST(interp_unconditional_branches) {
    Cpu c;
    c.Exec(B(0x100));
    CHECK_EQ(c.s.pc, kPc + 0x100);
    CHECK_EQ(c.s.lr, 0u);
    c.Exec(B(-0x1000, true));
    CHECK_EQ(c.s.pc, kPc - 0x1000);
    CHECK_EQ(c.s.lr, kPc + 4);
    c.Exec(B(0x1F0, false, true));  // ba
    CHECK_EQ(c.s.pc, 0x1F0u);
    c.Exec(B(-0x2000000, false, true));  // ba to the sign-extended bottom
    CHECK_EQ(c.s.pc, 0xFE000000u);

    // bclr: target = LR & ~3, read before LR is written (blrl swaps).
    c.s.lr = 0x80002003;
    c.Exec(BcReg(Opcode::Bclr, 20, 0, true));
    CHECK_EQ(c.s.pc, 0x80002000u);
    CHECK_EQ(c.s.lr, kPc + 4);
    c.s.ctr = 0x80003007;
    c.Exec(BcReg(Opcode::Bcctr, 20, 0));
    CHECK_EQ(c.s.pc, 0x80003004u);
    c.Exec(BcReg(Opcode::Bcctr, 20, 0, true));
    CHECK_EQ(c.s.lr, kPc + 4);
    CHECK_EQ(c.s.ctr, 0x80003007u);
}

TEST(interp_bc_every_bo) {
    // Every BO value, CTR in {0, 1, 2}, the tested bit clear / set, LK clear / set, against the architecture's
    // equations written out independently.
    for (uint32_t bo = 0; bo < 32; ++bo)
        for (uint32_t ctr = 0; ctr < 3; ++ctr)
            for (int bit = 0; bit < 2; ++bit)
                for (int lk = 0; lk < 2; ++lk) {
                    Cpu c;
                    c.s.ctr = ctr;
                    c.SetCr(2, bit ? kCrGt : 0);  // BI = 9 (cr2 GT)
                    c.s.lr = 0xDEAD0000;
                    c.Exec(Bc(bo, 9, 0x40, lk));
                    const bool decrement = !(bo & 4);
                    const uint32_t ctrAfter = decrement ? ctr - 1 : ctr;
                    bool ctrOk = true;
                    if (decrement) ctrOk = (bo & 2) ? ctrAfter == 0 : ctrAfter != 0;
                    const bool condOk = (bo & 16) || (bit != 0) == ((bo & 8) != 0);
                    const bool taken = ctrOk && condOk;
                    CHECK_MSG(c.s.pc == (taken ? kPc + 0x40 : kPc + 4), "BO %u CTR %u bit %d", bo, ctr, bit);
                    CHECK_EQ(c.s.ctr, ctrAfter);
                    CHECK_EQ(c.s.lr, (taken && lk) ? kPc + 4 : 0xDEAD0000u);

                    // bclr: same rules, target LR.
                    Cpu d;
                    d.s.ctr = ctr;
                    d.SetCr(2, bit ? kCrGt : 0);
                    d.s.lr = 0x80005000;
                    d.Exec(BcReg(Opcode::Bclr, bo, 9, lk));
                    CHECK_EQ(d.s.pc, taken ? 0x80005000u : kPc + 4);
                    CHECK_EQ(d.s.ctr, ctrAfter);
                    CHECK_EQ(d.s.lr, (taken && lk) ? kPc + 4 : 0x80005000u);

                    // bcctr: the condition only; CTR is neither decremented nor tested (Dolphin).
                    Cpu e;
                    e.s.ctr = 0x80006000 + ctr;
                    e.SetCr(2, bit ? kCrGt : 0);
                    e.Exec(BcReg(Opcode::Bcctr, bo, 9, lk));
                    CHECK_EQ(e.s.pc, condOk ? 0x80006000u : kPc + 4);
                    CHECK_EQ(e.s.ctr, 0x80006000u + ctr);
                }
    // Backward and absolute bc.
    Cpu c;
    c.Exec(Bc(20, 0, -8));
    CHECK_EQ(c.s.pc, kPc - 8);
    c.Exec(Bc(20, 0, 0x7FFC, false, true));
    CHECK_EQ(c.s.pc, 0x7FFCu);
    c.Exec(Bc(20, 0, -0x8000, false, true));
    CHECK_EQ(c.s.pc, 0xFFFF8000u);
}

TEST(interp_traps_sc_rfi_invalid) {
    Cpu c;
    c.s.gpr[3] = 5;
    c.s.gpr[4] = 0xFFFFFFFF;
    // TO bits: 0x10 lt, 0x08 gt, 0x04 eq, 0x02 ltu, 0x01 gtu. 5 vs -1: gt signed, ltu unsigned.
    const struct {
        uint32_t to;
        bool taken;
    } tw[] = {{0x10, false}, {0x08, true}, {0x04, false}, {0x02, true}, {0x01, false}, {0x1F, true}, {0, false}};
    for (auto& k : tw) {
        c.s.pc = 0;
        const ExitReason r = c.Exec(XForm(Opcode::Tw, k.to, 3, 4));
        CHECK(r == (k.taken ? ExitReason::Trap : ExitReason::None));
        CHECK_EQ(c.s.pc, k.taken ? kPc : kPc + 4);
    }
    CHECK(c.Exec(DForm(Opcode::Twi, 0x04, 3, 5)) == ExitReason::Trap);  // eq
    CHECK_EQ(c.s.pc, kPc);
    CHECK(c.Exec(DForm(Opcode::Twi, 0x10, 3, 5)) == ExitReason::None);

    CHECK(c.Exec(0x44000002) == ExitReason::Syscall);
    CHECK_EQ(c.s.pc, kPc + 4);

    c.s.msr = 0x00002032;
    c.s.srr0 = 0x80004003;
    c.s.srr1 = 0xFFFFFFFF;
    CHECK(c.Exec(0x4C000064) == ExitReason::Rfi);
    CHECK_EQ(c.s.pc, 0x80004000u);
    CHECK_EQ(c.s.msr, (0x00002032u & ~0x87C0FFFFu) | (0x87C0FFFFu & 0xFFFBFFFFu));

    CHECK(c.Exec(0x00000000) == ExitReason::Invalid);
    CHECK_EQ(c.s.pc, kPc);
    CHECK(c.Exec(0x7C632496) == ExitReason::Invalid);  // mulhwo
    CHECK_EQ(c.s.pc, kPc);
}

TEST(interp_spr_access) {
    Cpu c;
    // LR, CTR, XER (split), SRR0/1, GQR map to fields.
    c.s.gpr[3] = 0x80001234;
    c.Exec(SprOp(Opcode::Mtspr, 3, spr::kLr));
    CHECK_EQ(c.s.lr, 0x80001234u);
    c.Exec(SprOp(Opcode::Mtspr, 3, spr::kCtr));
    CHECK_EQ(c.s.ctr, 0x80001234u);
    c.s.gpr[3] = 0xE000FF7F;
    c.Exec(SprOp(Opcode::Mtspr, 3, spr::kXer));
    CHECK_EQ(c.s.xerCa, 1u);
    CHECK_EQ(c.s.xerSoOv, kXerSo | kXerOv);
    CHECK_EQ(c.s.xerByteCount, 0x7Fu);
    CHECK_EQ(c.s.xerCmpByte, 0xFFu);
    c.Exec(SprOp(Opcode::Mfspr, 5, spr::kXer));
    CHECK_EQ(c.s.gpr[5], 0xE000FF7Fu);
    c.s.gpr[3] = 0x12345678;
    for (uint32_t i = 0; i < 8; ++i) {
        c.s.gpr[3] = 0x00070004u + i;
        c.Exec(SprOp(Opcode::Mtspr, 3, spr::kGqr0 + i));
        CHECK_EQ(c.s.gqr[i], 0x00070004u + i);
        c.Exec(SprOp(Opcode::Mfspr, 6, spr::kGqr0 + i));
        CHECK_EQ(c.s.gpr[6], 0x00070004u + i);
    }
    c.s.gpr[3] = 0x11;
    c.Exec(SprOp(Opcode::Mtspr, 3, spr::kSrr0));
    c.s.gpr[3] = 0x22;
    c.Exec(SprOp(Opcode::Mtspr, 3, spr::kSrr1));
    CHECK_EQ(c.s.srr0, 0x11u);
    CHECK_EQ(c.s.srr1, 0x22u);
    c.Exec(SprOp(Opcode::Mfspr, 7, spr::kSrr1));
    CHECK_EQ(c.s.gpr[7], 0x22u);
    c.s.lr = 0xAAAA;
    c.s.ctr = 0xBBBB;
    c.Exec(SprOp(Opcode::Mfspr, 8, spr::kLr));
    c.Exec(SprOp(Opcode::Mfspr, 9, spr::kCtr));
    CHECK_EQ(c.s.gpr[8], 0xAAAAu);
    CHECK_EQ(c.s.gpr[9], 0xBBBBu);

    // Other SPRs live in spr[].
    c.s.gpr[3] = 0xCAFEF00D;
    c.Exec(SprOp(Opcode::Mtspr, 3, spr::kSprg0));
    CHECK_EQ(c.s.spr[spr::kSprg0], 0xCAFEF00Du);
    c.Exec(SprOp(Opcode::Mfspr, 4, spr::kSprg0));
    CHECK_EQ(c.s.gpr[4], 0xCAFEF00Du);
    // PVR is read-only; HID1 keeps bits 0..4; HID2's DMAQL is read-only; HID0's ICFI reads back clear.
    c.s.spr[spr::kPvr] = 0x00087102;
    c.Exec(SprOp(Opcode::Mtspr, 3, spr::kPvr));
    CHECK_EQ(c.s.spr[spr::kPvr], 0x00087102u);
    c.s.gpr[3] = 0xFFFFFFFF;
    c.Exec(SprOp(Opcode::Mtspr, 3, spr::kHid1));
    CHECK_EQ(c.s.spr[spr::kHid1], 0xF8000000u);
    c.s.spr[spr::kHid2] = 0x05000000;
    c.Exec(SprOp(Opcode::Mtspr, 3, spr::kHid2));
    CHECK_EQ(c.s.spr[spr::kHid2], 0xF5FF0000u);
    c.Exec(SprOp(Opcode::Mtspr, 3, spr::kHid0));
    CHECK_EQ(c.s.spr[spr::kHid0], 0xFFFFF7FFu);
    // UPMC1 mirrors PMC1; IABR reads with bit 0 clear.
    c.s.spr[953] = 77;
    c.Exec(SprOp(Opcode::Mfspr, 4, 937));
    CHECK_EQ(c.s.gpr[4], 77u);
    c.s.spr[1010] = 0x80001003;
    c.Exec(SprOp(Opcode::Mfspr, 4, 1010));
    CHECK_EQ(c.s.gpr[4], 0x80001002u);

    // Time base: from Bus::timebase (0 without one), via mftb or mfspr.
    c.Exec(0x7C6C42E6);  // mftb r3
    CHECK_EQ(c.s.gpr[3], 0u);
    c.bus().timebase = FakeTimebase;
    c.Exec(0x7C6C42E6);
    CHECK_EQ(c.s.gpr[3], 0x34567890u);
    c.Exec(0x7C6D42E6);  // mftbu r3
    CHECK_EQ(c.s.gpr[3], 0x12u);
    c.Exec(SprOp(Opcode::Mfspr, 4, spr::kTbl));
    CHECK_EQ(c.s.gpr[4], 0x34567890u);
    c.s.gpr[3] = 99;
    c.Exec(SprOp(Opcode::Mtspr, 3, spr::kTblW));
    CHECK_EQ(c.s.spr[spr::kTbl], 99u);
}

TEST(interp_msr_sr) {
    Cpu c;
    c.s.gpr[3] = 0x0000B032;
    c.Exec(E(Opcode::Mtmsr) | (3u << 21));
    CHECK_EQ(c.s.msr, 0x0000B032u);
    c.Exec(E(Opcode::Mfmsr) | (4u << 21));
    CHECK_EQ(c.s.gpr[4], 0x0000B032u);
    for (uint32_t i = 0; i < 16; ++i) {
        c.s.gpr[3] = 0x100 + i;
        c.Exec(E(Opcode::Mtsr) | (3u << 21) | (i << 16));
        CHECK_EQ(c.s.sr[i], 0x100u + i);
    }
    c.Exec(E(Opcode::Mfsr) | (5u << 21) | (7u << 16));
    CHECK_EQ(c.s.gpr[5], 0x107u);
    c.s.gpr[6] = 0xC0000000;  // segment 12
    c.s.gpr[3] = 0xABC;
    c.Exec(E(Opcode::Mtsrin) | (3u << 21) | (6u << 11));
    CHECK_EQ(c.s.sr[12], 0xABCu);
    c.Exec(E(Opcode::Mfsrin) | (7u << 21) | (6u << 11));
    CHECK_EQ(c.s.gpr[7], 0xABCu);
    // No-effect instructions just advance.
    const uint32_t nops[] = {0x7C0004AC, 0x4C00012C, 0x7C0006AC, 0x7C00222C, 0x7C0021EC, 0x7C0025EC,
                             0x7C002264, 0x7C00046C};
    for (uint32_t w : nops) {
        poyo::State before = c.s;
        CHECK(c.Exec(w) == ExitReason::None);
        CHECK_EQ(c.s.pc, kPc + 4);
        before.pc = c.s.pc;
        CHECK(std::memcmp(&before, &c.s, sizeof before) == 0);
    }
}

TEST(interp_locked_cache_dma) {
    Cpu c;
    for (uint32_t i = 0; i < 64; ++i) c.Write32(0x80100000u + i * 4, 0xA0000000u + i);
    // DMAU: memory address | length upper; DMAL: cache address | LD (to cache) | T (start) | length lower.
    c.s.gpr[3] = 0x00100000u | 0u;              // 2 blocks: LEN_U 0, LEN_L 2
    c.s.gpr[4] = 0xE0000100u | 0x10 | 0x2 | (2u << 2);
    c.Exec(SprOp(Opcode::Mtspr, 3, spr::kDmaU));
    c.Exec(SprOp(Opcode::Mtspr, 4, spr::kDmaL));
    CHECK_EQ(c.s.spr[spr::kDmaL] & 2u, 0u);  // done
    for (uint32_t i = 0; i < 16; ++i) CHECK_EQ(c.Read32(0xE0000100u + i * 4), 0xA0000000u + i);
    CHECK_EQ(c.Read32(0xE0000140u), 0u);  // only 64 bytes
    // And back to memory elsewhere.
    c.s.gpr[3] = 0x80200000u;
    c.s.gpr[4] = 0xE0000100u | 0x2 | (1u << 2);
    c.Exec(SprOp(Opcode::Mtspr, 3, spr::kDmaU));
    c.Exec(SprOp(Opcode::Mtspr, 4, spr::kDmaL));
    for (uint32_t i = 0; i < 8; ++i) CHECK_EQ(c.Read32(0x80200000u + i * 4), 0xA0000000u + i);
    CHECK_EQ(c.Read32(0x80200020u), 0u);
}

// --- small program through interp::Run

TEST(interp_program_string_copy_and_step_limits) {
    // Copy a NUL-terminated string with lbzu / stbu; cmpwi / bne.
    Cpu c;
    constexpr char text[] = "Poyo!";
    constexpr uint32_t kLen = static_cast<uint32_t>(sizeof(text));
    for (uint32_t i = 0; i < kLen; ++i) poyo::BusWrite8(c.bus(), 0x80200000u + i, static_cast<uint8_t>(text[i]));
    const uint32_t at = 0x80005000u;
    c.Load(at, {
                   DForm(Opcode::Addi, 3, 3, -1),  // addi r3, r3, -1 (source - 1)
                   DForm(Opcode::Addi, 4, 4, -1),  // addi r4, r4, -1
                   DForm(Opcode::Lbzu, 5, 3, 1),   // loop: lbzu r5, 1(r3)
                   DForm(Opcode::Stbu, 5, 4, 1),   // stbu r5, 1(r4)
                   Cmp(Opcode::Cmpi, 0, 5, 0),     // cmpwi r5, 0
                   Bc(4, 2, -12),                  // bne loop
                   kBlr,
               });
    c.s.gpr[3] = 0x80200000u;
    c.s.gpr[4] = 0x80300000u;
    c.s.lr = 0x80000000u;
    uint64_t n = 0;
    // Stop after 5 instructions: Run reports None and how many ran.
    CHECK(poyo::interp::Run(c.s, c.bus(), 0x80000000u, 5, &n) == ExitReason::None);
    CHECK_EQ(n, 5u);
    CHECK_EQ(c.s.pc, at + 0x14);
    CHECK(poyo::interp::Run(c.s, c.bus(), 0x80000000u, 1000, &n) == ExitReason::None);
    for (uint32_t i = 0; i < kLen; ++i) CHECK_EQ(c.Read8(0x80300000u + i), static_cast<uint8_t>(text[i]));
    CHECK_EQ(c.s.gpr[4], 0x80300000u + kLen - 1u);
    // An exit stops Run and is reported.
    c.Load(0x80006000u, {DForm(Opcode::Addi, 3, 0, 1), 0x44000002, DForm(Opcode::Addi, 3, 0, 2)});
    CHECK(poyo::interp::Run(c.s, c.bus(), 0x80000000u, 100, &n) == ExitReason::Syscall);
    CHECK_EQ(n, 2u);
    CHECK_EQ(c.s.pc, 0x80006008u);
    CHECK_EQ(c.s.gpr[3], 1u);
    c.Load(0x80006100u, {0});
    CHECK(poyo::interp::Step(c.s, c.bus()) == ExitReason::Invalid);
    CHECK_EQ(c.s.pc, 0x80006100u);
}
