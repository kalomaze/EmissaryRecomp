// Decoder tests: every opcode round-trips, hand-encoded words decode to the right instruction and fields, the tables
// have exactly Dolphin's entry counts, invalid words are Invalid, and the disassembler prints known words.
#include "harness.h"

#include "isa/cr.h"
#include "isa/decode.h"

#include <cstring>

using namespace poyo::isa;

namespace {

bool Disasm(uint32_t word, uint32_t pc, const char* expected) {
    char buf[96];
    Disassemble(word, pc, buf, sizeof buf);
    if (std::strcmp(buf, expected) != 0) {
        std::fprintf(stderr, "  disassembly of %08x: \"%s\", expected \"%s\"\n", word, buf, expected);
        return false;
    }
    return true;
}

}  // namespace

TEST(decode_every_opcode_round_trips) {
    for (size_t i = 1; i < kOpcodeCount; ++i) {
        const Opcode op = static_cast<Opcode>(i);
        const OpInfo& info = Info(op);
        const uint32_t w = Encode(op);
        CHECK_MSG(Decode(w) == op, "%s: Encode %08x decodes to %s", info.mnemonic, w, Mnemonic(Decode(w)));
        // Operand fields never change the opcode: set every bit outside the opcode fields.
        uint32_t opcodeBits = 0xFC000000u;
        switch (info.xoKind) {
            case XoKind::None: break;
            case XoKind::X10: opcodeBits |= 0x7FEu; break;
            case XoKind::X10Oe: opcodeBits |= 0x3FEu; break;
            case XoKind::X5: opcodeBits |= 0x3Eu; break;
            case XoKind::X6: opcodeBits |= 0x7Eu; break;
        }
        if (info.primary == 59) opcodeBits = 0xFC00003Eu;
        CHECK_MSG(Decode(w | ~opcodeBits) == op, "%s with all operand bits set", info.mnemonic);
        if (info.xoKind == XoKind::X10Oe) CHECK(Decode(w | 0x400u) == op);
        CHECK(std::strlen(info.mnemonic) > 0);
    }
}

TEST(decode_table_sizes_match_dolphin) {
    // PPCTables.cpp: 49 primary instructions besides the 5 subtables; table 19: 13, table 31: 107 (OE forms are
    // separate entries there), table 59: 9; table 4: 13 exact + 17 A-form (x32) + 4 psq_*x (x16); table 63:
    // 15 exact + 10 A-form (x32).
    int primary = 0;
    for (uint32_t p = 0; p < 64; ++p) {
        if (p == 4 || p == 19 || p == 31 || p == 59 || p == 63) continue;
        if (Decode(p << 26) != Opcode::Invalid) ++primary;
    }
    CHECK_EQ(primary, 49);
    auto count10 = [](uint32_t p) {
        int n = 0;
        for (uint32_t xo = 0; xo < 1024; ++xo)
            if (Decode((p << 26) | (xo << 1)) != Opcode::Invalid) ++n;
        return n;
    };
    CHECK_EQ(count10(19), 13);
    CHECK_EQ(count10(31), 107);
    CHECK_EQ(count10(4), 13 + 17 * 32 + 4 * 16);
    CHECK_EQ(count10(63), 15 + 10 * 32);
    int n59 = 0;
    for (uint32_t xo = 0; xo < 32; ++xo)
        if (Decode((59u << 26) | (xo << 1)) != Opcode::Invalid) ++n59;
    CHECK_EQ(n59, 9);
}

TEST(decode_hand_encoded_words) {
    // Representative words across primary and all 5 subtables (4 X10/X5/X6, 19, 31 X10/X10Oe, 59, 63 X10/X5).
    struct Case {
        uint32_t word;
        Opcode op;
    };
    static const Case cases[] = {
        {0x7C0802A6, Opcode::Mfspr},   // mflr r0 (31/339)
        {0x7C70E3A6, Opcode::Mtspr},   // mtspr GQR0, r3 (31/467)
        {0x7C6C42E6, Opcode::Mftb},    // mftb r3 (31/371)
        {0x7C6D42E6, Opcode::Mftb},    // mftbu r3 (31/371)
        {0x7C632214, Opcode::Add},     // add r3, r3, r4 (31/266, OE=0)
        {0x7C632615, Opcode::Add},     // addo. r3, r3, r4 (31/266, OE=1, Rc=1)
        {0x7C64192D, Opcode::Stwcx},   // stwcx. (31/150)
        {0x4E800020, Opcode::Bclr},    // blr (19/16)
        {0x4E800420, Opcode::Bcctr},   // bctr (19/528)
        {0x4C000064, Opcode::Rfi},     // rfi (19/50)
        {0x100007EC, Opcode::DcbzL},   // dcbz_l (4/1014 X10)
        {0x1022182A, Opcode::PsAdd},   // ps_add (4/21 X5)
        {0x1023268C, Opcode::PsqLx},   // psq_lx f1, r3, r4, 1, qr5 (4/6 X6)
        {0xE0232008, Opcode::PsqL},    // psq_l f1, 8(r3), 0, qr2 (primary 56)
        {0xEC2100F2, Opcode::Fmuls},   // fmuls f1, f1, f3 (59/25 X5)
        {0xFC2208FA, Opcode::Fmadd},   // fmadd f1, f2, f3, f1 (63/29 X5)
        {0xFDFE0D8E, Opcode::Mtfsf},   // mtfsf 0xFF, f1 (63/711 X10)
    };
    for (const Case& c : cases)
        CHECK_MSG(Decode(c.word) == c.op, "%08x decodes to %s, expected %s", c.word, Mnemonic(Decode(c.word)),
                  Mnemonic(c.op));
}

TEST(decode_invalid_words) {
    static const uint32_t invalid[] = {
        0x00000000, 0x04000000, 0x08000000, 0x14000000, 0x18000000, 0x24000000, 0x58000000, 0x78000000,
        0xE8000000, 0xF8000000,
        0x7C000002,                   // 31/1
        0x7C632496,                   // mulhwo (31/587: Dolphin has no OE form of mulhw)
        0x7C632416,                   // mulhwuo
        0xEC000000,                   // 59/0
        0xEC00002E,                   // 59/23 (fsels does not exist)
        0xFC000002,                   // 63/1
        0x10000002,                   // 4/1
        0x4C000002,                   // 19/1
        0x7C00002C,                   // 31/22
    };
    for (uint32_t w : invalid) CHECK_MSG(Decode(w) == Opcode::Invalid, "%08x decoded as %s", w, Mnemonic(Decode(w)));
    CHECK(Has(Opcode::Invalid, kOpEndsRegion));
}

TEST(decode_random_words_are_consistent) {
    // Whatever a word decodes to has the word's primary opcode and disassembles.
    poyo_test::Rng rng(poyo_test::Seed());
    int valid = 0;
    for (int i = 0; i < 200000; ++i) {
        const uint32_t w = rng.U32();
        const Opcode op = Decode(w);
        if (op == Opcode::Invalid) continue;
        ++valid;
        CHECK_EQ(Primary(w), Info(op).primary);
        CHECK(Decode(Encode(op)) == op);
        char buf[96];
        CHECK(Disassemble(w, 0x80000000u, buf, sizeof buf) > 0);
    }
    CHECK(valid > 1000);
}

TEST(decode_fields) {
    const uint32_t stwu = 0x9421FFF0;  // stwu r1, -16(r1)
    CHECK_EQ(Rs(stwu), 1u);
    CHECK_EQ(Ra(stwu), 1u);
    CHECK_EQ(Simm(stwu), -16);
    CHECK_EQ(Uimm(stwu), 0xFFF0u);

    const uint32_t rlwinm = 0x5463103A;  // rlwinm r3, r3, 2, 0, 29
    CHECK_EQ(Sh(rlwinm), 2u);
    CHECK_EQ(Mb(rlwinm), 0u);
    CHECK_EQ(Me(rlwinm), 29u);
    CHECK_EQ(RotMask(0, 29), 0xFFFFFFFCu);
    CHECK_EQ(RotMask(0, 31), 0xFFFFFFFFu);
    CHECK_EQ(RotMask(31, 31), 0x00000001u);
    CHECK_EQ(RotMask(16, 15), 0xFFFFFFFFu);  // MB = ME + 1: every bit (wrap)
    CHECK_EQ(RotMask(30, 1), 0xC0000003u);   // MB > ME wraps
    CHECK_EQ(RotMask(5, 5), 0x04000000u);

    const uint32_t beq = 0x4182000C;
    CHECK_EQ(Bo(beq), 12u);
    CHECK_EQ(Bi(beq), 2u);
    CHECK_EQ(Bd(beq), 12);
    CHECK_EQ(Bd(0x4200FFF8), -8);
    CHECK_EQ(Li(0x4BFFFFFC), -4);         // b .-4
    CHECK_EQ(Li(0x49FFFFFC), 0x1FFFFFC);  // largest forward displacement
    CHECK_EQ(Li(0x4A000000), -0x2000000);
    CHECK(Lk(0x48000001));
    CHECK(Aa(0x48000002));

    CHECK_EQ(Spr(0x7C0802A6), 8u);          // mflr
    CHECK_EQ(Spr(0x7C70E3A6), 912u);        // GQR0
    CHECK_EQ(Tbr(0x7C6D42E6), 269u);        // mftbu
    CHECK_EQ(SprField(912), 0x0010E000u);   // inverse of Spr
    for (uint32_t n = 0; n < 1024; ++n) CHECK_EQ(Spr(SprField(n)), n);

    CHECK_EQ(CrfD(0x7C832000), 1u);   // cmpw cr1
    CHECK_EQ(CrfS(0x4C1C0000), 7u);   // mcrf cr0, cr7
    CHECK_EQ(Crm(0x7C6FF120), 0xFFu);
    CHECK_EQ(Crm(0x7C680120), 0x80u);  // mtcrf 0x80, r3
    CHECK_EQ(CrbD(0x4C221982), 1u);
    CHECK_EQ(CrbA(0x4C221982), 2u);
    CHECK_EQ(CrbB(0x4C221982), 3u);
    CHECK_EQ(To(0x7FE00008), 31u);
    CHECK_EQ(Nb(0x7C6404AA), 0u);
    CHECK_EQ(Nb(0x7C643CAA), 7u);
    CHECK_EQ(Sr(0x7C6F01A4), 15u);
    CHECK_EQ(Fm(0xFDFE0D8E), 0xFFu);
    CHECK_EQ(FpImm(0xFF80F10C), 0xFu);  // mtfsfi cr7, 15

    const uint32_t psql = 0xE0232008;  // psq_l f1, 8(r3), 0, qr2
    CHECK_EQ(Frd(psql), 1u);
    CHECK_EQ(Ra(psql), 3u);
    CHECK(!PsqW(psql));
    CHECK_EQ(PsqI(psql), 2u);
    CHECK_EQ(PsqD(psql), 8);
    CHECK_EQ(PsqD(0xE0239FFC), -4);   // W=1, I=1, d=-4
    CHECK(PsqW(0xE0239FFC));
    CHECK_EQ(PsqI(0xE0239FFC), 1u);
    const uint32_t psqlx = 0x1023268C;  // psq_lx f1, r3, r4, 1, qr5
    CHECK(PsqWx(psqlx));
    CHECK_EQ(PsqIx(psqlx), 5u);
    CHECK_EQ(Rb(psqlx), 4u);

    const uint32_t fmadd = 0xFC2208FA;  // fmadd f1, f2, f3, f1
    CHECK_EQ(Frd(fmadd), 1u);
    CHECK_EQ(Fra(fmadd), 2u);
    CHECK_EQ(Frc(fmadd), 3u);
    CHECK_EQ(Frb(fmadd), 1u);

    CHECK(Oe(0x7C632615));
    CHECK(Rc(0x7C632615));
    CHECK(!Oe(0x7C632214));
}

TEST(decode_flags) {
    // Memory instructions name their size, or are variable-size by construction.
    for (size_t i = 1; i < kOpcodeCount; ++i) {
        const Opcode op = static_cast<Opcode>(i);
        const OpInfo& info = Info(op);
        if (info.flags & (kOpLoad | kOpStore)) {
            const bool variable = (info.flags & (kOpMultiple | kOpQuantized)) != 0;
            CHECK_MSG(variable ? info.memSize == 0 : info.memSize != 0, "%s size %u", info.mnemonic, info.memSize);
        }
        if (info.flags & kOpUpdate) CHECK_MSG((info.flags & kOpOutA) != 0, "%s update without rA out", info.mnemonic);
        if (info.flags & kOpOe) CHECK(info.xoKind == XoKind::X10Oe);
        if (info.flags & kOpPaired) CHECK(info.flags & kOpFloat);
    }
    CHECK(Has(Opcode::Lha, kOpSignExtend));
    CHECK(Has(Opcode::Lwbrx, kOpByteReverse));
    CHECK(Has(Opcode::Stwcx, kOpSetsCr0));
    CHECK(Has(Opcode::Adde, kOpReadsCa));
    CHECK(Has(Opcode::Srawi, kOpWritesCa));
    CHECK(!Has(Opcode::Add, kOpWritesCa));
    CHECK(Has(Opcode::Fadd, kOpKeepsPs1));
    CHECK(Has(Opcode::Fadds, kOpSingle));
    CHECK(Has(Opcode::Frsp, kOpSingle));
    CHECK(Has(Opcode::Fres, kOpSingle));
    CHECK(Has(Opcode::Frsqrte, kOpKeepsPs1));
    CHECK(Has(Opcode::Lfd, kOpKeepsPs1));
    CHECK(!Has(Opcode::Lfs, kOpKeepsPs1));
    CHECK(Has(Opcode::Icbi, kOpInvalidate));
    CHECK(Has(Opcode::Dcbz, kOpZeroLine));
    CHECK(Has(Opcode::Mtmsr, kOpPrivileged));
    CHECK(Has(Opcode::Sc, kOpEndsRegion));
    CHECK(Has(Opcode::Rfi, kOpEndsRegion));
    CHECK_EQ(Info(Opcode::Lfd).memSize, 8u);
    CHECK_EQ(Info(Opcode::Dcbz).memSize, 32u);
    CHECK_EQ(CrLogicOp(Opcode::Crorc), 6);
    CHECK_EQ(CrLogicOp(Opcode::Add), -1);
}

TEST(decode_analyze_branch) {
    BranchInfo b = AnalyzeBranch(0x48000101, 0x80001000);  // bl +0x100
    CHECK(b.isBranch && b.link && !b.conditional && !b.indirect);
    CHECK_EQ(b.target, 0x80001100u);
    b = AnalyzeBranch(0x4BFFFFFC, 0x80001000);  // b .-4
    CHECK_EQ(b.target, 0x80000FFCu);
    b = AnalyzeBranch(0x48000102, 0x80001000);  // ba 0x100
    CHECK_EQ(b.target, 0x100u);
    b = AnalyzeBranch(0x4182000C, 0x80001000);  // beq +12
    CHECK(b.conditional && !b.decrementsCtr);
    CHECK_EQ(b.target, 0x8000100Cu);
    b = AnalyzeBranch(0x4200FFF8, 0x80001000);  // bdnz -8
    CHECK(b.conditional && b.decrementsCtr);
    CHECK_EQ(b.target, 0x80000FF8u);
    b = AnalyzeBranch(0x42800010, 0x80001000);  // bc 20, 0 (always)
    CHECK(!b.conditional);
    b = AnalyzeBranch(0x4E800020, 0);  // blr
    CHECK(b.indirect && b.fromLr && !b.conditional && !b.link);
    b = AnalyzeBranch(0x4E800421, 0);  // bctrl
    CHECK(b.indirect && !b.fromLr && b.link && !b.conditional);
    b = AnalyzeBranch(0x4C820020, 0);  // bnelr
    CHECK(b.indirect && b.conditional);
    b = AnalyzeBranch(0x4C000420, 0);  // bcctr with BO=0: still no CTR decrement
    CHECK(b.conditional && !b.decrementsCtr);
    CHECK(!AnalyzeBranch(0x7C632214, 0).isBranch);
}

TEST(decode_disassembly_samples) {
    CHECK(Disasm(0x7C0802A6, 0, "mflr r0"));
    CHECK(Disasm(0x9421FFF0, 0, "stwu r1, -16(r1)"));
    CHECK(Disasm(0x4E800020, 0, "blr"));
    CHECK(Disasm(0x4E800421, 0, "bctrl"));
    CHECK(Disasm(0x38600001, 0, "li r3, 1"));
    CHECK(Disasm(0x38630001, 0, "addi r3, r3, 1"));
    CHECK(Disasm(0x7C632615, 0, "addo. r3, r3, r4"));
    CHECK(Disasm(0x60000000, 0, "nop"));
    CHECK(Disasm(0x7C641B78, 0, "mr r4, r3"));
    CHECK(Disasm(0x5463103A, 0, "rlwinm r3, r3, 2, 0, 29"));
    CHECK(Disasm(0x48000101, 0x80001000, "bl 0x80001100"));
    CHECK(Disasm(0x4182000C, 0x80001000, "beq 0x8000100c"));
    CHECK(Disasm(0x4186000C, 0x80001000, "beq cr1, 0x8000100c"));
    CHECK(Disasm(0x4082000C, 0x80001000, "bne 0x8000100c"));
    CHECK(Disasm(0x4200FFF8, 0x80001000, "bdnz 0x80000ff8"));
    CHECK(Disasm(0x4C820020, 0, "bnelr"));
    CHECK(Disasm(0x2C030000, 0, "cmpwi cr0, r3, 0"));
    CHECK(Disasm(0x7C832000, 0, "cmpw cr1, r3, r4"));
    CHECK(Disasm(0x7C6C42E6, 0, "mftb r3"));
    CHECK(Disasm(0x7C70E3A6, 0, "mtspr gqr0, r3"));
    CHECK(Disasm(0xE0232008, 0, "psq_l f1, 8(r3), 0, qr2"));
    CHECK(Disasm(0x1023268C, 0, "psq_lx f1, r3, r4, 1, qr5"));
    CHECK(Disasm(0xFC2208FA, 0, "fmadd f1, f2, f3, f1"));
    CHECK(Disasm(0xEC2100F3, 0, "fmuls. f1, f1, f3"));
    CHECK(Disasm(0x7C6FF120, 0, "mtcr r3"));
    CHECK(Disasm(0x44000002, 0, "sc"));
    CHECK(Disasm(0x00000000, 0, ".word 0x00000000"));
    CHECK(Disasm(0x7C64192D, 0, "stwcx. r3, r4, r3"));
    char tiny[4];
    CHECK(Disassemble(0x7C0802A6, 0, tiny, sizeof tiny) < sizeof tiny);
    CHECK_EQ(std::strlen(tiny), 3u);
}

TEST(cr_encoding) {
    for (uint32_t n = 0; n < 16; ++n) {
        const int64_t v = CrvEncode(n);
        CHECK_EQ(CrvNibble(v), n);
        CHECK_EQ(CrvFromNibble(n), v);
        for (uint32_t bit = 0; bit < 4; ++bit) {
            CHECK_EQ(CrvBit(v, bit), ((n >> (3 - bit)) & 1u) != 0);
            CHECK_EQ(CrvNibble(CrvWithBit(v, bit, true)), n | (8u >> bit));
            CHECK_EQ(CrvNibble(CrvWithBit(v, bit, false)), n & ~(8u >> bit));
        }
    }
    // Dolphin's encoding: a negative difference reads SO too (bits 59 and 62 are sign copies); XER[SO] is not copied.
    CHECK_EQ(CrvNibble(CrvCompare(int32_t{-1}, 0)), kCrLt | kCrSo);
    CHECK_EQ(CrvNibble(CrvCompare(int32_t{1}, 0)), kCrGt);
    CHECK_EQ(CrvNibble(CrvCompare(int32_t{5}, 5)), kCrEq);
    CHECK_EQ(CrvNibble(CrvCompare(INT32_MIN, INT32_MAX)), kCrLt | kCrSo);
    CHECK_EQ(CrvNibble(CrvCompare(INT32_MAX, INT32_MIN)), kCrGt);
    CHECK_EQ(CrvNibble(CrvCompare(0xFFFFFFFFu, 0u)), kCrGt);
    CHECK_EQ(CrvNibble(CrvCompare(0u, 0xFFFFFFFFu)), kCrLt | kCrSo);
    CHECK_EQ(CrvNibble(CrvCompareFloat(1.0, 2.0)), kCrLt);
    CHECK_EQ(CrvNibble(CrvCompareFloat(__builtin_nan(""), 2.0)), kCrSo);
    int64_t f[8];
    CrvUnpack(0x12345678u, f);
    CHECK_EQ(CrvPack(f), 0x12345678u);
    CHECK(CrvGetBit(f, 3));    // cr0 = 1: SO
    CHECK(!CrvGetBit(f, 0));
    CrvSetBit(f, 0, true);
    CHECK_EQ(CrvPack(f), 0x92345678u);
    for (uint32_t op = 0; op < 8; ++op)
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) {
                static const bool table[8][4] = {{1, 0, 0, 0}, {0, 0, 1, 0}, {0, 1, 1, 0}, {1, 1, 1, 0},
                                                 {0, 0, 0, 1}, {1, 0, 0, 1}, {1, 0, 1, 1}, {0, 1, 1, 1}};
                CHECK_EQ(CrvLogic(op, a, b), table[op][a * 2 + b]);
            }
}
