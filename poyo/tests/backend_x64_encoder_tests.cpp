// Poyo x86-64 native CodeWriter encoder verification: checks every instruction family, register class, addressing mode,
// REX/VEX2/VEX3 prefix, and label/branch patching path against ground-truth GNU as bytes.
#include "harness.h"

#include "backend/x64/x64_emitter.h"

#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

using namespace poyo::backend::x64;
using namespace poyo::backend::x64::regs;

std::string HexStr(const uint8_t* p, size_t n) {
    std::string out;
    char buf[4];
    for (size_t i = 0; i < n; ++i) {
        if (i) out.push_back(' ');
        std::snprintf(buf, sizeof buf, "%02X", p[i]);
        out += buf;
    }
    return out;
}

}  // namespace

TEST(X64Encoder_AllInstructionsMatchAssembler) {
    int checked = 0;
#define CHECK_ENC(expr, asmText, ...)                                                                                 \
    do {                                                                                                              \
        CodeWriter g(64);                                                                                             \
        expr;                                                                                                         \
        CHECK_MSG(g.ok(), "CodeWriter failed on: %s", asmText);                                                       \
        const std::vector<uint8_t> want __VA_ARGS__;                                                                  \
        const bool same = g.getSize() == want.size() && std::memcmp(g.data(), want.data(), want.size()) == 0;         \
        CHECK_MSG(same, "mismatch for `%s`: got [%s], want [%s]", asmText, HexStr(g.data(), g.getSize()).c_str(),     \
                  HexStr(want.data(), want.size()).c_str());                                                          \
        ++checked;                                                                                                    \
    } while (0)
#include "backend_x64_encoder_cases.inc"
#undef CHECK_ENC
    CHECK(checked >= 150);
}

TEST(X64Encoder_LabelsBranchesAndGrowth) {
    // 1. Forward & backward branches (short, near, auto) + TextWriter automatic growth beyond initial capacity.
    {
        CodeWriter g(64);
        Label top, mid, end;
        g.L(top);
        g.jne(mid, CodeWriter::T_SHORT);
        g.je(end, CodeWriter::T_NEAR);
        g.mov(eax, 1);
        g.L(mid);
        g.sub(ecx, 1);
        g.jnz(top);  // backward short (defaultNear_ == false)
        // Force growth past 64 bytes.
        for (int i = 0; i < 40; ++i) g.add(eax, 1);
        g.jmp(end, CodeWriter::T_NEAR);
        g.L(end);
        g.ret();
        REQUIRE(g.ok());
        // Verify short forward jne at offset 0: 75 rel8 where next=2, target=mid=13 -> rel8=11.
        CHECK_EQ(g.data()[0], 0x75u);
        CHECK_EQ(g.data()[1], 11u);
        // Verify near forward je at offset 2: 0F 84 rel32.
        CHECK_EQ(g.data()[2], 0x0Fu);
        CHECK_EQ(g.data()[3], 0x84u);
        int32_t rel = 0;
        std::memcpy(&rel, g.data() + 4, 4);
        CHECK_EQ(static_cast<uint32_t>(8 + rel), g.getSize() - 1u);
    }

    // 2. Short forward branch overflow reports !ok() instead of silently truncating.
    {
        CodeWriter g(256);
        Label far;
        g.jmp(far, CodeWriter::T_SHORT);
        for (int i = 0; i < 140; ++i) g.db(0x90);
        g.L(far);
        CHECK(!g.ok());
    }

    // 3. Unbound label reports !ok().
    {
        CodeWriter g(64);
        Label missing;
        g.je(missing);
        CHECK(!g.ok());
    }
}
