// Reference interpreter: loads, stores, string / multiple, reservation, cache-line operations, FP and quantized
// memory plumbing.
#include "interp_test_util.h"

#include "isa/fp.h"

#include <vector>

using namespace interp_test;
using poyo::isa::kCrEq;
using poyo::isa::kCrSo;

namespace {

struct InvalidateLog {
    std::vector<std::pair<uint32_t, uint32_t>> calls;
};
void LogInvalidate(void* user, uint32_t address, uint32_t size) noexcept {
    static_cast<InvalidateLog*>(user)->calls.push_back({address, size});
}

uint64_t D2U(double d) { return poyo::BitCast<uint64_t>(d); }
double U2D(uint64_t u) { return poyo::BitCast<double>(u); }

}  // namespace

TEST(interp_loads_big_endian_and_forms) {
    Cpu c;
    c.Write32(0x80001100u, 0x8899AABBu);
    c.Write32(0x80001104u, 0x11223344u);
    c.s.gpr[4] = 0x80001100u;
    c.s.gpr[5] = 4;
    c.Exec(DForm(Opcode::Lwz, 3, 4, 0));
    CHECK_EQ(c.s.gpr[3], 0x8899AABBu);
    c.Exec(DForm(Opcode::Lbz, 3, 4, 1));
    CHECK_EQ(c.s.gpr[3], 0x99u);
    c.Exec(DForm(Opcode::Lhz, 3, 4, 2));
    CHECK_EQ(c.s.gpr[3], 0xAABBu);
    c.Exec(DForm(Opcode::Lha, 3, 4, 2));
    CHECK_EQ(c.s.gpr[3], 0xFFFFAABBu);
    c.Exec(DForm(Opcode::Lha, 3, 4, 6));
    CHECK_EQ(c.s.gpr[3], 0x3344u);
    c.Exec(DForm(Opcode::Lwz, 3, 4, 1));  // unaligned
    CHECK_EQ(c.s.gpr[3], 0x99AABB11u);
    c.Exec(XForm(Opcode::Lwzx, 3, 4, 5));
    CHECK_EQ(c.s.gpr[3], 0x11223344u);
    c.Exec(XForm(Opcode::Lbzx, 3, 4, 5));
    CHECK_EQ(c.s.gpr[3], 0x11u);
    c.Exec(XForm(Opcode::Lhzx, 3, 4, 5));
    CHECK_EQ(c.s.gpr[3], 0x1122u);
    c.Exec(XForm(Opcode::Lhax, 3, 4, 0));  // rB = r0 = 0
    CHECK_EQ(c.s.gpr[3], 0xFFFF8899u);
    c.Exec(XForm(Opcode::Lwbrx, 3, 4, 5));
    CHECK_EQ(c.s.gpr[3], 0x44332211u);
    c.Exec(XForm(Opcode::Lhbrx, 3, 4, 5));
    CHECK_EQ(c.s.gpr[3], 0x2211u);

    // rA = 0 in a non-update form is the literal 0.
    c.s.gpr[0] = 0x12345678;
    c.Write32(0x00000010u, 0xCAFEBABEu);
    c.Exec(DForm(Opcode::Lwz, 3, 0, 0x10));
    CHECK_EQ(c.s.gpr[3], 0xCAFEBABEu);
    c.s.gpr[6] = 0x10;
    c.Exec(XForm(Opcode::Lwzx, 3, 0, 6));
    CHECK_EQ(c.s.gpr[3], 0xCAFEBABEu);
    // Negative displacement.
    c.s.gpr[7] = 0x80001108u;
    c.Exec(DForm(Opcode::Lwz, 3, 7, -8));
    CHECK_EQ(c.s.gpr[3], 0x8899AABBu);
}

TEST(interp_load_update_forms) {
    struct Case {
        Opcode op;
        bool indexed;
        uint32_t expect;
    };
    const Case cases[] = {
        {Opcode::Lwzu, false, 0x11223344u}, {Opcode::Lbzu, false, 0x11u},       {Opcode::Lhzu, false, 0x1122u},
        {Opcode::Lhau, false, 0x1122u},     {Opcode::Lwzux, true, 0x11223344u}, {Opcode::Lbzux, true, 0x11u},
        {Opcode::Lhzux, true, 0x1122u},     {Opcode::Lhaux, true, 0x1122u},
    };
    for (const Case& k : cases) {
        Cpu c;
        c.Write32(0x80001104u, 0x11223344u);
        c.s.gpr[4] = 0x80001100u;
        c.s.gpr[5] = 4;
        c.Exec(k.indexed ? XForm(k.op, 3, 4, 5) : DForm(k.op, 3, 4, 4));
        CHECK_MSG(c.s.gpr[3] == k.expect, "%s", poyo::isa::Mnemonic(k.op));
        CHECK_EQ(c.s.gpr[4], 0x80001104u);
        // Invalid form rA = rD: Dolphin writes rD, then rA, so rA holds the address.
        c.s.gpr[4] = 0x80001100u;
        c.Exec(k.indexed ? XForm(k.op, 4, 4, 5) : DForm(k.op, 4, 4, 4));
        CHECK_EQ(c.s.gpr[4], 0x80001104u);
        // Invalid form rA = 0: the update form uses r0's value as the base and writes r0.
        c.s.gpr[0] = 0x80001100u;
        c.Exec(k.indexed ? XForm(k.op, 3, 0, 5) : DForm(k.op, 3, 0, 4));
        CHECK_EQ(c.s.gpr[3], k.expect);
        CHECK_EQ(c.s.gpr[0], 0x80001104u);
    }
    Cpu c;
    c.Write32(0x80001100u, 0x80000000u);
    c.s.gpr[4] = 0x80001102u;
    c.Exec(DForm(Opcode::Lhau, 3, 4, -2));
    CHECK_EQ(c.s.gpr[3], 0xFFFF8000u);
    CHECK_EQ(c.s.gpr[4], 0x80001100u);
}

TEST(interp_stores_and_dirty_marks) {
    Cpu c;
    c.s.gpr[3] = 0x11223344u;
    c.s.gpr[4] = 0x80002000u;
    c.s.gpr[5] = 8;
    c.Exec(DForm(Opcode::Stw, 3, 4, 0));
    CHECK_EQ(c.Read8(0x80002000u), 0x11u);  // big-endian in memory
    CHECK_EQ(c.Read8(0x80002003u), 0x44u);
    c.Exec(DForm(Opcode::Sth, 3, 4, 4));
    CHECK_EQ(c.Read32(0x80002004u), 0x33440000u);
    c.Exec(DForm(Opcode::Stb, 3, 4, 7));
    CHECK_EQ(c.Read32(0x80002004u), 0x33440044u);
    c.Exec(XForm(Opcode::Stwx, 3, 4, 5));
    CHECK_EQ(c.Read32(0x80002008u), 0x11223344u);
    c.Exec(XForm(Opcode::Sthx, 3, 4, 5));
    CHECK_EQ(c.Read32(0x80002008u), 0x33443344u);
    c.Exec(XForm(Opcode::Stbx, 3, 4, 5));
    CHECK_EQ(c.Read32(0x80002008u), 0x44443344u);
    c.Exec(XForm(Opcode::Stwbrx, 3, 4, 5));
    CHECK_EQ(c.Read32(0x80002008u), 0x44332211u);
    c.Exec(XForm(Opcode::Sthbrx, 3, 4, 5));
    CHECK_EQ(c.Read32(0x80002008u), 0x44332211u);  // the halfword 0x4433 over the same bytes

    // Dirty marks: every 64-byte block a store touches.
    uint8_t* dirty = c.bus().Dirty();
    c.s.gpr[6] = 0x8000403Eu;  // crosses 0x4040
    c.Exec(DForm(Opcode::Stw, 3, 6, 0));
    CHECK_EQ(dirty[0x4000u >> 6], 1u);
    CHECK_EQ(dirty[0x4040u >> 6], 1u);
    CHECK_EQ(dirty[0x4080u >> 6], 0u);
}

TEST(interp_store_update_forms) {
    struct Case {
        Opcode op;
        bool indexed;
        uint32_t expectWord;
    };
    const Case cases[] = {
        {Opcode::Stwu, false, 0x80001104u}, {Opcode::Sthu, false, 0x11040000u}, {Opcode::Stbu, false, 0x04000000u},
        {Opcode::Stwux, true, 0x80001104u}, {Opcode::Sthux, true, 0x11040000u}, {Opcode::Stbux, true, 0x04000000u},
    };
    for (const Case& k : cases) {
        Cpu c;
        c.s.gpr[4] = 0x80001100u;
        c.s.gpr[5] = 4;
        c.s.gpr[3] = 0x80001104u;
        c.Exec(k.indexed ? XForm(k.op, 3, 4, 5) : DForm(k.op, 3, 4, 4));
        CHECK_EQ(c.s.gpr[4], 0x80001104u);
        const uint32_t w = c.Read32(0x80001104u);
        CHECK_MSG(w == k.expectWord, "%s: %08x", poyo::isa::Mnemonic(k.op), w);
    }
    // stwu r1, -16(r1): stores the old r1 below and moves r1.
    Cpu c;
    c.s.gpr[1] = 0x80100000u;
    c.Exec(0x9421FFF0);
    CHECK_EQ(c.s.gpr[1], 0x800FFFF0u);
    CHECK_EQ(c.Read32(0x800FFFF0u), 0x80100000u);
}

TEST(interp_lmw_stmw) {
    for (uint32_t first = 0; first < 32; first += 5) {
        Cpu c;
        for (uint32_t i = 0; i < 32; ++i) c.s.gpr[i] = 0x1000u + i;
        const uint32_t base = 0x80010000u;
        c.s.gpr[1] = base;
        c.Exec(DForm(Opcode::Stmw, first, 1, 8));
        for (uint32_t i = first; i < 32; ++i) CHECK_EQ(c.Read32(base + 8 + (i - first) * 4), c.s.gpr[i]);
        CHECK_EQ(c.Read32(base + 4), 0u);
        CHECK_EQ(c.Read32(base + 8 + (32 - first) * 4), 0u);
    }
    // lmw with rA inside the range: the base is read once, rA is loaded like the others.
    Cpu c;
    for (uint32_t i = 0; i < 8; ++i) c.Write32(0x80020000u + i * 4, 0xA0u + i);
    c.s.gpr[26] = 0x80020000u;
    c.Exec(DForm(Opcode::Lmw, 24, 26, 0));
    for (uint32_t i = 24; i < 32; ++i) CHECK_EQ(c.s.gpr[i], 0xA0u + (i - 24));
    c.s.gpr[3] = 0x80020004u;
    c.Exec(DForm(Opcode::Lmw, 31, 3, -4));
    CHECK_EQ(c.s.gpr[31], 0xA0u);
    // rA = 0: absolute.
    c.Write32(0x00000100u, 0x55u);
    c.Exec(DForm(Opcode::Lmw, 31, 0, 0x100));
    CHECK_EQ(c.s.gpr[31], 0x55u);
}

TEST(interp_string_loads) {
    // lswi for every byte count 1..32 (NB = 0 is 32) from rD = 30, wrapping to r0.
    for (uint32_t n = 1; n <= 32; ++n) {
        Cpu c;
        for (uint32_t i = 0; i < 32; ++i) c.s.gpr[i] = 0xEEEEEEEEu;
        for (uint32_t i = 0; i < 40; ++i) poyo::BusWrite8(c.bus(), 0x80030000u + i, static_cast<uint8_t>(i + 1));
        c.s.gpr[29] = 0x80030000u;
        c.Exec(E(Opcode::Lswi) | (30u << 21) | (29u << 16) | ((n & 31u) << 11));
        const uint32_t regs = (n + 3) / 4;
        for (uint32_t k = 0; k < regs; ++k) {
            uint32_t expect = 0;
            for (uint32_t b = 0; b < 4; ++b) {
                const uint32_t idx = k * 4 + b;
                if (idx < n) expect |= (idx + 1) << (24 - 8 * b);
            }
            const uint32_t reg = (30 + k) & 31u;
            if (reg == 29) continue;  // rA in the range is overwritten too (checked below)
            CHECK_MSG(c.s.gpr[reg] == expect, "lswi n=%u r%u = %08x expected %08x", n, reg, c.s.gpr[reg], expect);
        }
        const uint32_t next = (30 + regs) & 31u;
        if (regs < 32 && next != 29) CHECK_EQ(c.s.gpr[next], 0xEEEEEEEEu);
    }
    // lswx with XER byte counts 0..32, EA = (rA|0) + rB.
    for (uint32_t n = 0; n <= 32; ++n) {
        Cpu c;
        for (uint32_t i = 0; i < 32; ++i) c.s.gpr[i] = 0xEEEEEEEEu;
        for (uint32_t i = 0; i < 40; ++i) poyo::BusWrite8(c.bus(), 0x80030010u + i, static_cast<uint8_t>(0x80 + i));
        c.s.gpr[1] = 0x80030000u;
        c.s.gpr[2] = 0x10;
        c.s.xerByteCount = static_cast<uint8_t>(n);
        c.Exec(XForm(Opcode::Lswx, 5, 1, 2));
        if (n == 0) CHECK_EQ(c.s.gpr[5], 0xEEEEEEEEu);  // nothing touched
        for (uint32_t k = 0; k < (n + 3) / 4; ++k) {
            uint32_t expect = 0;
            for (uint32_t b = 0; b < 4; ++b)
                if (k * 4 + b < n) expect |= (0x80u + k * 4 + b) << (24 - 8 * b);
            const uint32_t reg = (5 + k) & 31u;
            if (reg == 1 || reg == 2) continue;
            CHECK_MSG(c.s.gpr[reg] == expect, "lswx n=%u r%u", n, reg);
        }
    }
}

TEST(interp_string_stores) {
    // stswi / stswx at every misalignment and byte count: exactly bytes [EA, EA + n) change, holding the register
    // bytes in order (wrapping r31 -> r0).
    for (uint32_t misalign = 0; misalign < 4; ++misalign)
        for (uint32_t n = 0; n <= 32; ++n)
            for (int indexed = 0; indexed < 2; ++indexed) {
                if (!indexed && n == 0) continue;  // NB = 0 means 32 for stswi
                Cpu c;
                for (uint32_t i = 0; i < 32; ++i) c.s.gpr[i] = 0x01020304u * (i + 1);
                for (uint32_t i = 0; i < 48; ++i) poyo::BusWrite8(c.bus(), 0x80040000u + i, 0xCC);
                const uint32_t ea = 0x80040004u + misalign;
                const uint32_t rs = 29;
                if (indexed) {
                    c.s.gpr[3] = 0x80040000u;
                    c.s.gpr[4] = 4 + misalign;
                    c.s.xerByteCount = static_cast<uint8_t>(n);
                    c.Exec(XForm(Opcode::Stswx, rs, 3, 4));
                } else {
                    c.s.gpr[3] = ea;
                    c.Exec(E(Opcode::Stswi) | (rs << 21) | (3u << 16) | ((n & 31u) << 11));
                }
                for (uint32_t i = 0; i < 48; ++i) {
                    const uint32_t a = 0x80040000u + i;
                    uint8_t expect = 0xCC;
                    if (a >= ea && a < ea + n) {
                        const uint32_t k = a - ea;
                        const uint32_t reg = (rs + k / 4) & 31u;
                        // r3 / r4 were changed for addressing after the fill pattern: use their current values.
                        expect = static_cast<uint8_t>(c.s.gpr[reg] >> (24 - 8 * (k & 3)));
                    }
                    CHECK_MSG(c.Read8(a) == expect, "%s misalign %u n %u byte %u: %02x != %02x",
                              indexed ? "stswx" : "stswi", misalign, n, i, c.Read8(a), expect);
                }
            }
}

TEST(interp_reservation) {
    Cpu c;
    c.Write32(0x80050000u, 7);
    c.s.gpr[4] = 0x80050000u;
    c.s.gpr[5] = 0;
    c.s.gpr[6] = 99;
    // stwcx. without a reservation fails.
    c.Exec(XForm(Opcode::Stwcx, 6, 4, 5, true));
    CHECK_EQ(c.Cr(0), 0u);
    CHECK_EQ(c.Read32(0x80050000u), 7u);
    c.Exec(XForm(Opcode::Lwarx, 3, 4, 5));
    CHECK_EQ(c.s.gpr[3], 7u);
    CHECK_EQ(c.s.reserve, 1u);
    CHECK_EQ(c.s.reserveAddress, 0x80050000u);
    // To another address: fails, keeps the reservation.
    c.s.gpr[7] = 4;
    c.Exec(XForm(Opcode::Stwcx, 6, 4, 7, true));
    CHECK_EQ(c.Cr(0), 0u);
    CHECK_EQ(c.s.reserve, 1u);
    CHECK_EQ(c.Read32(0x80050004u), 0u);
    // To the reserved address: stores, EQ, drops the reservation; SO is copied.
    c.s.xerSoOv = poyo::kXerSo;
    c.Exec(XForm(Opcode::Stwcx, 6, 4, 5, true));
    CHECK_EQ(c.Cr(0), kCrEq | kCrSo);
    CHECK_EQ(c.Read32(0x80050000u), 99u);
    CHECK_EQ(c.s.reserve, 0u);
    c.Exec(XForm(Opcode::Stwcx, 6, 4, 5, true));
    CHECK_EQ(c.Cr(0), kCrSo);
}

TEST(interp_cache_lines) {
    Cpu c;
    InvalidateLog log;
    c.bus().invalidate = LogInvalidate;
    c.bus().user = &log;
    for (uint32_t i = 0; i < 24; ++i) c.Write32(0x80060000u + i * 4, 0xFFFFFFFFu);
    c.s.gpr[3] = 0x80060020u;
    c.s.gpr[4] = 0x13;
    c.Exec(XForm(Opcode::Dcbz, 0, 3, 4));  // EA 0x80060033 -> line 0x80060020
    for (uint32_t i = 0; i < 24; ++i) {
        const uint32_t a = 0x80060000u + i * 4;
        CHECK_EQ(c.Read32(a), (a >= 0x80060020u && a < 0x80060040u) ? 0u : 0xFFFFFFFFu);
    }
    CHECK_EQ(c.bus().Dirty()[0x60020u >> 6], 1u);
    c.s.gpr[5] = 0x80060040u;
    c.Exec(XForm(Opcode::DcbzL, 0, 0, 5));  // rA = 0
    for (uint32_t i = 16; i < 24; ++i) CHECK_EQ(c.Read32(0x80060000u + i * 4), 0u);
    CHECK(log.calls.empty());

    // icbi / dcbst / dcbf / dcbi invalidate the 32-byte line; dcbt / dcbtst / dcba do nothing.
    const Opcode inval[] = {Opcode::Icbi, Opcode::Dcbst, Opcode::Dcbf, Opcode::Dcbi};
    for (Opcode op : inval) {
        log.calls.clear();
        c.Exec(XForm(op, 0, 3, 4));
        REQUIRE(log.calls.size() == 1);
        CHECK_EQ(log.calls[0].first, 0x80060020u);
        CHECK_EQ(log.calls[0].second, 32u);
    }
    log.calls.clear();
    c.Exec(XForm(Opcode::Dcbt, 0, 3, 4));
    c.Exec(XForm(Opcode::Dcbtst, 0, 3, 4));
    c.Exec(XForm(Opcode::Dcba, 0, 3, 4));
    CHECK(log.calls.empty());
    // Without a callback nothing happens.
    c.bus().invalidate = nullptr;
    CHECK(c.Exec(XForm(Opcode::Icbi, 0, 3, 4)) == ExitReason::None);
}

TEST(interp_eciwx_ecowx) {
    Cpu c;
    c.Write32(0x80070000u, 0x12345678u);
    c.s.gpr[4] = 0x80070000u;
    c.s.gpr[3] = 1;
    c.Exec(XForm(Opcode::Eciwx, 3, 0, 4));  // EAR[E] clear: no access
    CHECK_EQ(c.s.gpr[3], 1u);
    c.s.spr[poyo::spr::kEar] = 0x80000000u;
    c.Exec(XForm(Opcode::Eciwx, 3, 0, 4));
    CHECK_EQ(c.s.gpr[3], 0x12345678u);
    c.s.gpr[3] = 0xABCDEF01u;
    c.Exec(XForm(Opcode::Ecowx, 3, 0, 4));
    CHECK_EQ(c.Read32(0x80070000u), 0xABCDEF01u);
}

TEST(interp_fp_loads_stores_plumbing) {
    Cpu c;
    c.Write32(0x80080000u, 0x3FC00000u);  // 1.5f
    c.Write32(0x80080008u, 0x40091EB8u);
    c.Write32(0x8008000Cu, 0x51EB851Fu);  // 3.14 as a double
    c.s.gpr[4] = 0x80080000u;
    c.s.gpr[5] = 8;
    c.s.fpr[1] = {0x1111111111111111ull, 0x2222222222222222ull};
    c.Exec(DForm(Opcode::Lfs, 1, 4, 0));
    const uint64_t widened = D2U(poyo::isa::ConvertToDouble(0x3FC00000u));
    CHECK_EQ(c.s.fpr[1].ps0, widened);
    CHECK_EQ(c.s.fpr[1].ps1, widened);  // lfs fills both lanes
    c.s.fpr[2] = {0x1111111111111111ull, 0x2222222222222222ull};
    c.Exec(DForm(Opcode::Lfd, 2, 4, 8));
    CHECK_EQ(c.s.fpr[2].ps0, 0x40091EB851EB851Full);
    CHECK_EQ(c.s.fpr[2].ps1, 0x2222222222222222ull);  // lfd keeps ps1
    c.s.fpr[2].ps1 = 0x3333333333333333ull;
    c.Exec(XForm(Opcode::Lfdx, 2, 4, 5));
    CHECK_EQ(c.s.fpr[2].ps0, 0x40091EB851EB851Full);
    CHECK_EQ(c.s.fpr[2].ps1, 0x3333333333333333ull);
    c.Exec(XForm(Opcode::Lfsx, 3, 0, 4));
    CHECK_EQ(c.s.fpr[3].ps0, widened);

    // Update load forms.
    struct FpLoadUpd {
        Opcode op;
        bool indexed;
        uint32_t base;
        int32_t dispOrReg;
        uint32_t expectEa;
        uint64_t expectPs0;
    };
    const FpLoadUpd loadUpd[] = {
        {Opcode::Lfsu, false, 0x80080004u, -4, 0x80080000u, widened},
        {Opcode::Lfdu, false, 0x80080000u, 8, 0x80080008u, 0x40091EB851EB851Full},
        {Opcode::Lfsux, true, 0x80080000u, 5, 0x80080008u, D2U(poyo::isa::ConvertToDouble(0x40091EB8u))},
        {Opcode::Lfdux, true, 0x80080000u, 5, 0x80080008u, 0x40091EB851EB851Full},
    };
    for (const FpLoadUpd& k : loadUpd) {
        c.s.gpr[6] = k.base;
        c.Exec(k.indexed ? XForm(k.op, 3, 6, static_cast<uint32_t>(k.dispOrReg)) : DForm(k.op, 3, 6, k.dispOrReg));
        CHECK_EQ(c.s.gpr[6], k.expectEa);
        CHECK_EQ(c.s.fpr[3].ps0, k.expectPs0);
    }

    // Stores: ps0 only.
    c.s.fpr[7] = {0x400921FB54442D18ull, 0x7FF0000000000000ull};
    const uint32_t singlePi = poyo::isa::ConvertToSingle(U2D(0x400921FB54442D18ull));
    c.s.gpr[8] = 0x80081000u;
    c.Exec(DForm(Opcode::Stfd, 7, 8, 0));
    CHECK_EQ(c.Read32(0x80081000u), 0x400921FBu);
    CHECK_EQ(c.Read32(0x80081004u), 0x54442D18u);
    c.Exec(DForm(Opcode::Stfs, 7, 8, 8));
    CHECK_EQ(c.Read32(0x80081008u), singlePi);
    c.Exec(XForm(Opcode::Stfiwx, 7, 8, 5));  // low word of ps0, bit for bit
    CHECK_EQ(c.Read32(0x80081008u), 0x54442D18u);
    c.s.gpr[9] = 16;
    c.Exec(XForm(Opcode::Stfdx, 7, 8, 9));
    CHECK_EQ(c.Read32(0x80081010u), 0x400921FBu);
    c.Exec(XForm(Opcode::Stfsx, 7, 8, 9));
    CHECK_EQ(c.Read32(0x80081010u), singlePi);
    struct FpStoreUpd {
        Opcode op;
        bool indexed;
        int32_t dispOrReg;
        uint32_t expectEa;
        uint32_t expectWord;
    };
    const FpStoreUpd storeUpd[] = {
        {Opcode::Stfdu, false, 0x20, 0x80081020u, 0x400921FBu},
        {Opcode::Stfsu, false, 8, 0x80081028u, singlePi},
        {Opcode::Stfdux, true, 9, 0x80081038u, 0x400921FBu},
        {Opcode::Stfsux, true, 9, 0x80081048u, singlePi},
    };
    for (const FpStoreUpd& k : storeUpd) {
        c.Exec(k.indexed ? XForm(k.op, 7, 8, static_cast<uint32_t>(k.dispOrReg)) : DForm(k.op, 7, 8, k.dispOrReg));
        CHECK_EQ(c.s.gpr[8], k.expectEa);
        CHECK_EQ(c.Read32(k.expectEa), k.expectWord);
    }
}

TEST(interp_psq_plumbing) {
    // The GQR selected by I / Ix supplies type and scale (load half bits 16..18 / 24..29, store half 0..2 /
    // 8..13); the EA and update rules are the D / X forms'. Values come from isa::PsqLoadValue / PsqStoreValue.
    Cpu c;
    const uint32_t gqr = (5u << 24) | (7u << 16) | (3u << 8) | 6u;  // load s16 scale 5, store s8 scale 3
    c.s.gqr[2] = gqr;
    c.s.gqr[5] = gqr;
    for (uint32_t i = 0; i < 8; ++i) poyo::BusWrite8(c.bus(), 0x80090008u + i, static_cast<uint8_t>(0x10 * i + 1));
    uint8_t bytes[8];
    for (uint32_t i = 0; i < 8; ++i) bytes[i] = c.Read8(0x80090008u + i);
    const poyo::isa::Pair paired = poyo::isa::PsqLoadValue(bytes, 7, 5, false);
    const poyo::isa::Pair single = poyo::isa::PsqLoadValue(bytes, 7, 5, true);

    c.s.gpr[3] = 0x80090000u;
    c.Exec(0xE0232008);  // psq_l f1, 8(r3), 0, qr2
    CHECK_EQ(c.s.fpr[1].ps0, D2U(paired.ps0));
    CHECK_EQ(c.s.fpr[1].ps1, D2U(paired.ps1));
    c.Exec(0xE0232008 | 0x8000u);  // W = 1
    CHECK_EQ(c.s.fpr[1].ps0, D2U(single.ps0));
    CHECK_EQ(c.s.fpr[1].ps1, D2U(single.ps1));
    CHECK_EQ(c.s.gpr[3], 0x80090000u);
    c.Exec(E(Opcode::PsqLu) | (1u << 21) | (3u << 16) | (2u << 12) | 8u);
    CHECK_EQ(c.s.gpr[3], 0x80090008u);
    CHECK_EQ(c.s.fpr[1].ps0, D2U(paired.ps0));
    c.s.gpr[3] = 0x80090000u;
    c.s.gpr[4] = 8;
    c.Exec(0x1023268C & ~0x400u);  // psq_lx f1, r3, r4, 0, qr5
    CHECK_EQ(c.s.fpr[1].ps1, D2U(paired.ps1));
    c.Exec(E(Opcode::PsqLux) | (1u << 21) | (3u << 16) | (4u << 11) | (5u << 7));
    CHECK_EQ(c.s.gpr[3], 0x80090008u);
    for (uint32_t i = 0; i < 8; ++i) poyo::BusWrite8(c.bus(), 0x10u + i, static_cast<uint8_t>(0x10 * i + 1));
    c.s.fpr[1] = {};
    // rA = 0: absolute 0x10, and Dolphin's Interpreter conversions (Jit64 falls back for any psq_* with rA = 0).
    const poyo::isa::Pair interpPaired = poyo::isa::PsqLoadValueInterp(bytes, 7, 5, false);
    c.Exec(E(Opcode::PsqL) | (1u << 21) | (0u << 16) | (2u << 12) | 0x10u);
    CHECK_EQ(c.s.fpr[1].ps0, D2U(interpPaired.ps0));
    CHECK_EQ(c.s.fpr[1].ps1, D2U(interpPaired.ps1));
    c.s.gpr[4] = 0x10;
    c.s.fpr[1] = {};
    c.Exec(E(Opcode::PsqLx) | (1u << 21) | (0u << 16) | (4u << 11) | (5u << 7));
    CHECK_EQ(c.s.fpr[1].ps0, D2U(interpPaired.ps0));
    CHECK_EQ(c.s.fpr[1].ps1, D2U(interpPaired.ps1));

    // Stores.
    c.s.fpr[6] = {D2U(1.5), D2U(-2.25)};
    uint8_t expect[8] = {};
    const uint32_t n = poyo::isa::PsqStoreValue(expect, poyo::isa::Pair{1.5, -2.25}, 6, 3, false);
    c.s.gpr[3] = 0x800A0000u;
    c.Exec(E(Opcode::PsqSt) | (6u << 21) | (3u << 16) | (2u << 12) | 0x10u);
    for (uint32_t i = 0; i < n && i < 8; ++i) CHECK_EQ(c.Read8(0x800A0010u + i), expect[i]);
    c.Exec(E(Opcode::PsqStu) | (6u << 21) | (3u << 16) | (2u << 12) | 0x20u);
    CHECK_EQ(c.s.gpr[3], 0x800A0020u);
    for (uint32_t i = 0; i < n && i < 8; ++i) CHECK_EQ(c.Read8(0x800A0020u + i), expect[i]);
    c.s.gpr[4] = 0x10;
    c.Exec(E(Opcode::PsqStx) | (6u << 21) | (3u << 16) | (4u << 11) | (5u << 7));
    for (uint32_t i = 0; i < n && i < 8; ++i) CHECK_EQ(c.Read8(0x800A0030u + i), expect[i]);
    c.Exec(E(Opcode::PsqStux) | (6u << 21) | (3u << 16) | (4u << 11) | (5u << 7));
    CHECK_EQ(c.s.gpr[3], 0x800A0030u);
    // rA = 0: the Interpreter's store conversion, at the absolute address.
    uint8_t expectInterp[8] = {};
    const uint32_t ni = poyo::isa::PsqStoreValueInterp(expectInterp, poyo::isa::Pair{1.5, -2.25}, 6, 3, false);
    c.Exec(E(Opcode::PsqSt) | (6u << 21) | (0u << 16) | (2u << 12) | 0x40u);
    for (uint32_t i = 0; i < ni && i < 8; ++i) CHECK_EQ(c.Read8(0x40u + i), expectInterp[i]);
}
