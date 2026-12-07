// AArch64 encoder: byte-exact against clang's assembler (tests/backend_a64_encoder_cases.inc, generated offline by
// src/backend/a64/tools/gen_encoder_cases.py), the bitmask-immediate encoder against a reference decoder over every
// encoding, the constant-materialization sequences against a tiny simulator, and branch range / label errors.
// Portable: runs on every host.
#include "harness.h"

#include "backend/a64/a64_emitter.h"

#include <algorithm>
#include <cstdio>
#include <vector>
#include <set>
#include <string>

using namespace poyo::a64;

namespace {

struct EncCase {
    const char* text;
    void (*emit)(Emitter& e);
    uint32_t words[4];
    uint32_t count;
};

const EncCase kCases[] = {
#include "backend_a64_encoder_cases.inc"
};

// DecodeBitMasks (Arm ARM) for the 64-bit / 32-bit logical-immediate forms; false for reserved encodings.
bool DecodeLogical(uint32_t n, uint32_t immr, uint32_t imms, bool x, uint64_t* out) {
    const uint32_t combined = (n << 6) | (~imms & 0x3Fu);
    if (combined == 0) return false;
    uint32_t len = 31 - static_cast<uint32_t>(__builtin_clz(combined));
    if (len < 1) return false;
    const uint32_t size = 1u << len;
    if (!x && size > 32) return false;
    const uint32_t levels = size - 1;
    const uint32_t s = imms & levels, r = immr & levels;
    if (s == levels) return false;
    uint64_t welem = (uint64_t{1} << (s + 1)) - 1;
    // rotate right by r within `size` bits
    const uint64_t emask = size == 64 ? ~uint64_t{0} : (uint64_t{1} << size) - 1;
    uint64_t elem = r ? (((welem >> r) | (welem << (size - r))) & emask) : welem;
    uint64_t v = 0;
    for (uint32_t i = 0; i < (x ? 64u : 32u); i += size) v |= elem << i;
    *out = v;
    return true;
}

// Executes movz / movn / movk / orr-immediate words (the only instructions MovImm* emits) on one register.
bool SimulateMov(const std::vector<uint32_t>& words, uint32_t reg, uint64_t* value) {
    uint64_t v = 0xDEADBEEFDEADBEEFull;
    for (uint32_t w : words) {
        const bool x = (w >> 31) != 0;
        if ((w & 31u) != reg) return false;
        const uint32_t opc = (w >> 23) & 0xFFu;  // bits 30..23 without sf
        if ((opc & 0x3Fu) == 0x25) {             // move wide
            const uint32_t kind = (w >> 29) & 3u;
            const uint32_t hw = (w >> 21) & 3u;
            const uint64_t imm = (w >> 5) & 0xFFFFu;
            if (kind == 0) v = ~(imm << (16 * hw));
            else if (kind == 2) v = imm << (16 * hw);
            else if (kind == 3) v = (v & ~(uint64_t{0xFFFF} << (16 * hw))) | (imm << (16 * hw));
            else return false;
        } else if ((w & 0x7F800000u) == 0x32000000u) {  // orr immediate
            if (((w >> 5) & 31u) != 31) return false;
            uint64_t imm;
            if (!DecodeLogical((w >> 22) & 1u, (w >> 16) & 0x3Fu, (w >> 10) & 0x3Fu, x, &imm)) return false;
            v = imm;
        } else {
            return false;
        }
        if (!x) v &= 0xFFFFFFFFu;
    }
    *value = v;
    return true;
}

std::string Hex(const uint32_t* w, size_t n) {
    std::string s;
    char buf[16];
    for (size_t i = 0; i < n; ++i) {
        std::snprintf(buf, sizeof buf, "%s%08x", i ? " " : "", w[i]);
        s += buf;
    }
    return s;
}

}  // namespace

TEST(A64EncoderMatchesAssembler) {
    uint32_t failures = 0;
    for (const EncCase& c : kCases) {
        Emitter e;
        c.emit(e);
        const bool finished = e.Finish();
        const auto& w = e.words();
        const bool same = finished && e.ok() && w.size() == c.count &&
                          std::equal(w.begin(), w.end(), c.words);
        if (!same && failures++ < 40)
            CHECK_MSG(same, "%s: emitted [%s]%s%s, assembler [%s]", c.text, Hex(w.data(), w.size()).c_str(),
                      e.ok() ? "" : " error: ", e.ok() ? "" : e.error(), Hex(c.words, c.count).c_str());
    }
    std::printf("  %zu encoder cases, %u mismatches\n", sizeof kCases / sizeof kCases[0], failures);
    CHECK_EQ(failures, 0u);
}

TEST(A64LogicalImmediateAllEncodings) {
    for (int x = 0; x < 2; ++x) {
        std::set<uint64_t> encodable;
        for (uint32_t n = 0; n < (x ? 2u : 1u); ++n)
            for (uint32_t immr = 0; immr < 64; ++immr)
                for (uint32_t imms = 0; imms < 64; ++imms) {
                    uint64_t v;
                    if (!DecodeLogical(n, immr, imms, x != 0, &v)) continue;
                    if (!x && immr >= 32) continue;
                    encodable.insert(v);
                }
        // Every decodable value encodes, and the encoding decodes back to it.
        for (uint64_t v : encodable) {
            uint32_t enc;
            const bool ok = Emitter::EncodeLogicalImm(v, x != 0, &enc);
            CHECK_MSG(ok, "x=%d value %016llx not encoded", x, static_cast<unsigned long long>(v));
            if (!ok) continue;
            uint64_t back;
            const bool dec = DecodeLogical(enc >> 12, (enc >> 6) & 63u, enc & 63u, x != 0, &back);
            CHECK_MSG(dec && back == v, "x=%d value %016llx encodes to %05x", x, static_cast<unsigned long long>(v),
                      enc);
        }
        std::printf("  %s: %zu encodable bitmask immediates\n", x ? "64-bit" : "32-bit", encodable.size());
        if (x) CHECK_EQ(encodable.size(), 5334u);  // the well-known count of 64-bit bitmask immediates
        // Random values: encodable exactly when in the set.
        const std::vector<uint64_t> list(encodable.begin(), encodable.end());
        uint64_t s = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < 200000; ++i) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            uint64_t v = s;
            if (i & 1) v = list[s % list.size()];  // half encodable
            if (!x) v &= 0xFFFFFFFFu;
            uint32_t enc;
            const bool ok = Emitter::EncodeLogicalImm(v, x != 0, &enc);
            CHECK_MSG(ok == (encodable.count(v) != 0), "x=%d value %016llx", x, static_cast<unsigned long long>(v));
        }
    }
}

TEST(A64MovImmSequences) {
    uint64_t s = 0x1234567887654321ull;
    auto next = [&] {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    };
    const uint64_t fixed[] = {0, ~uint64_t{0}, 0xFFFFFFFFull, 0xFFFFFFFF00000000ull, 0xFFFF0000FFFFFFFFull, 1,
                              0x8000000000000000ull, 0xFFFFFFFFFFFF0000ull, 0x0000FFFFFFFFFFFFull};
    for (int i = 0; i < 100000; ++i) {
        uint64_t v = next();
        if (i < static_cast<int>(sizeof fixed / sizeof fixed[0])) v = fixed[i];
        // Bias towards values with zero / all-ones halfwords and small magnitudes.
        switch (i < 16 ? 5 : i % 6) {
            case 0: v &= 0xFFFF0000FFFF0000ull; break;
            case 1: v |= 0xFFFF00000000FFFFull; break;
            case 2: v = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v))); break;
            case 3: v >>= (v & 63); break;
            default: break;
        }
        {
            Emitter e;
            e.MovImm64(5, v);
            uint64_t got;
            const bool sim = SimulateMov(e.words(), 5, &got);
            CHECK_MSG(sim && got == v && e.words().size() <= 4, "MovImm64 %016llx -> %016llx (%zu words)",
                      static_cast<unsigned long long>(v), static_cast<unsigned long long>(got), e.words().size());
        }
        {
            Emitter e;
            e.MovImm32(7, static_cast<uint32_t>(v));
            uint64_t got;
            const bool sim = SimulateMov(e.words(), 7, &got);
            CHECK_MSG(sim && got == static_cast<uint32_t>(v) && e.words().size() <= 2, "MovImm32 %08x",
                      static_cast<uint32_t>(v));
        }
        {
            Emitter e;
            e.MovImm64Fixed(9, v);
            uint64_t got;
            CHECK(e.words().size() == 4 && SimulateMov(e.words(), 9, &got) && got == v);
        }
    }
}

TEST(A64BranchRangeAndLabelErrors) {
    {  // b.cond reaches +-1 MiB: one word past it fails with a range error.
        Emitter e;
        Label l = e.NewLabel();
        e.BCond(Cond::EQ, l);
        for (int i = 0; i < (1 << 18) - 1; ++i) e.Nop();
        e.Bind(l);  // exactly +1 MiB - 4 + 4 = 1 MiB away: out of range
        CHECK(!e.Finish());
        CHECK(e.rangeError());
    }
    {
        Emitter e;
        Label l = e.NewLabel();
        e.BCond(Cond::EQ, l);
        for (int i = 0; i < (1 << 18) - 2; ++i) e.Nop();
        e.Bind(l);  // 1 MiB - 4: in range
        CHECK(e.Finish());
        CHECK_EQ(e.words()[0], 0x54000000u | (0x3FFFFu << 5));
    }
    {  // tbz reaches +-32 KiB
        Emitter e;
        Label l = e.NewLabel();
        e.Bind(l);
        for (int i = 0; i < (1 << 13); ++i) e.Nop();
        e.Tbz(3, 1, l);  // -32 KiB: in range
        CHECK(e.Finish());
        Emitter f;
        Label m = f.NewLabel();
        f.Bind(m);
        for (int i = 0; i < (1 << 13) + 1; ++i) f.Nop();
        f.Tbz(3, 1, m);
        CHECK(!f.Finish() && f.rangeError());
    }
    {  // unbound label
        Emitter e;
        Label l = e.NewLabel();
        e.B(l);
        CHECK(!e.Finish());
        CHECK(!e.rangeError());
    }
    {  // operand errors mark the emitter bad
        Emitter e;
        e.AddImm(true, 0, 1, 0x1000);
        CHECK(!e.ok());
        Emitter f;
        f.AndImm(false, 0, 1, 0x12345678);
        CHECK(!f.ok());
        Emitter g;
        g.LdSt(LS::LDR_X, 0, 1, 4);  // not a multiple of 8
        CHECK(!g.ok());
        Emitter h;
        h.BRel(int64_t{1} << 27);
        CHECK(!h.ok());
        Emitter i;
        CHECK(!i.TryLdStOffset(LS::LDR_W, 0, 1, 0x10001));
        CHECK(i.words().empty());
    }
}

TEST(A64NeonFpParityEncodings) {
    Emitter e;
    e.Frinti(FSize::D, 3, 4);
    e.Frinti(FSize::S, 3, 4);
    e.Fmla2D(3, 4, 5);
    e.Fmls2D(3, 4, 5);
    e.Add2D(3, 4, 5);
    e.Shl2D(3, 4, 35);
    e.Cmeq2D(3, 4, 5);
    e.Bic16B(3, 4, 5);
    e.Uminv4S(3, 4);
    e.Umaxv4S(3, 4);
    e.Rev32_8B(3, 4);
    e.Rev32_16B(3, 4);
    e.Rev64_8B(3, 4);
    e.Rev64_16B(3, 4);
    e.Rev16_8B(3, 4);
    e.Ext8B(3, 4, 5, 4);
    e.Fmul2S(3, 4, 5);
    e.Fcvtzs2S(3, 4);
    e.Scvtf2D(3, 4);
    e.Smin2S(3, 4, 5);
    e.Smax2S(3, 4, 5);
    e.Fcmeq2S(3, 4, 5);
    e.Dup2SFromGpr(3, 4);
    e.Dup2S(3, 4, 0);
    e.Uxtl8H(3, 4);
    e.Sxtl8H(3, 4);
    e.Uxtl4S(3, 4);
    e.Sxtl4S(3, 4);
    e.Uxtl2D(3, 4);
    e.Sxtl2D(3, 4);
    e.Sqxtn4H(3, 4);
    e.Sqxtun4H(3, 4);
    e.Sqxtn8B(3, 4);
    e.Sqxtun8B(3, 4);
    CHECK(e.Finish());
    const uint32_t expected[] = {
        0x1E67C083u, 0x1E27C083u, 0x4E65CC83u, 0x4EE5CC83u, 0x4EE58483u, 0x4F635483u, 0x6EE58C83u, 0x4E651C83u,
        0x6EB1A883u, 0x6EB0A883u, 0x2E200883u, 0x6E200883u, 0x0E200883u, 0x4E200883u, 0x0E201883u, 0x2E052083u,
        0x2E25DC83u, 0x0EA1B883u, 0x4E61D883u, 0x0EA56C83u, 0x0EA56483u, 0x0E25E483u, 0x0E040C83u, 0x0E040483u,
        0x2F08A483u, 0x0F08A483u, 0x2F10A483u, 0x0F10A483u, 0x2F20A483u, 0x0F20A483u, 0x0E614883u, 0x2E612883u,
        0x0E214883u, 0x2E212883u,
    };
    CHECK_EQ(e.words().size(), sizeof(expected) / sizeof(expected[0]));
    for (size_t i = 0; i < e.words().size(); ++i) CHECK_EQ(e.words()[i], expected[i]);
}
