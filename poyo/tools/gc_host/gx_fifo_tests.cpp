// SPDX-License-Identifier: GPL-2.0-or-later
//
// GxFifo: command sizing from the vertex format, commands cut across pushes, BP's write mask, TMEM loads, display
// lists walked in place, frame counting.
#include "gx_fifo.h"
#include "harness.h"

#include <cstring>
#include <vector>

namespace {

struct Bp {
    uint8_t reg;
    uint32_t value;
    bool fromDl;
};

struct Rig {
    gc::GxFifo f;
    std::vector<uint8_t> ram = std::vector<uint8_t>(1u << 20);
    std::vector<Bp> bps;
    Rig() {
        f.ram = ram.data();
        f.ramMask = 0x000FFFFFu;
        f.onBpUser = this;
        f.onBp = [](void* u, uint8_t reg, uint32_t v, bool dl) { static_cast<Rig*>(u)->bps.push_back({reg, v, dl}); };
    }
    void Push(const std::vector<uint8_t>& b) { f.Push(b.data(), static_cast<uint32_t>(b.size())); }
};

void Put32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(uint8_t(v >> (24 - 8 * i)));
}
std::vector<uint8_t> CpLoad(uint8_t reg, uint32_t v) {
    std::vector<uint8_t> b = {0x08, reg};
    Put32(b, v);
    return b;
}
std::vector<uint8_t> BpWrite(uint8_t reg, uint32_t v) {
    std::vector<uint8_t> b = {0x61};
    Put32(b, (uint32_t{reg} << 24) | (v & 0xFFFFFFu));
    return b;
}
void Append(std::vector<uint8_t>& a, const std::vector<uint8_t>& b) { a.insert(a.end(), b.begin(), b.end()); }

}  // namespace

TEST(gx_fifo_vertex_size_from_vcd_vat) {
    Rig r;
    std::vector<uint8_t> s;
    Append(s, CpLoad(0x50, (1u << 9) | (1u << 13)));                // VCD: position and colour 0 direct
    Append(s, CpLoad(0x60, 2u));                                     // tex 0 coordinate: 8-bit index
    Append(s, CpLoad(0x70, 1u | (4u << 1) | (1u << 13) | (5u << 14)));  // VAT 0: XYZ float, RGBA8888
    s.insert(s.end(), {0x98, 0x00, 0x02});                           // triangle strip, VAT 0, 2 vertices
    s.insert(s.end(), 2 * (12 + 4 + 1), 0xAB);                       // 17 bytes each
    Append(s, BpWrite(0x45, 2));                                     // in sync after the vertices
    r.Push(s);
    CHECK_EQ(r.f.draws, 1u);
    CHECK_EQ(r.f.vertices, 2u);
    REQUIRE(r.bps.size() == 1);
    CHECK_EQ(r.bps[0].reg, 0x45u);
}

TEST(gx_fifo_command_cut_across_pushes) {
    Rig r;
    const std::vector<uint8_t> w = BpWrite(0x47, 0x1234);
    r.Push({w.begin(), w.begin() + 2});
    CHECK(r.bps.empty());
    r.Push({w.begin() + 2, w.end()});
    REQUIRE(r.bps.size() == 1);
    CHECK_EQ(r.bps[0].value, 0x1234u);
}

TEST(gx_fifo_bp_mask) {
    Rig r;
    std::vector<uint8_t> s;
    Append(s, BpWrite(0x10, 0xAAAAAA));
    Append(s, BpWrite(0xFE, 0x00FF00));  // the next write changes only bits 8..15
    Append(s, BpWrite(0x10, 0x123456));
    Append(s, BpWrite(0x10, 0x000001));  // the mask applies once
    r.Push(s);
    REQUIRE(r.bps.size() == 3);
    CHECK_EQ(r.bps[1].value, 0xAA34AAu);
    CHECK_EQ(r.bps[2].value, 0x000001u);
}

TEST(gx_fifo_tmem_loads) {
    Rig r;
    for (uint32_t i = 0; i < 256; ++i) r.ram[0x2000 + i] = uint8_t(i);
    std::vector<uint8_t> s;
    Append(s, BpWrite(0x64, 0x2000 >> 5));                // TLUT source
    Append(s, BpWrite(0x65, 3u | (2u << 10)));             // to TMEM 3 << 9, 2 lines of 32 bytes
    Append(s, BpWrite(0x60, 0x2000 >> 5));                // preload source
    Append(s, BpWrite(0x61, 0x100));                       // even bank line
    Append(s, BpWrite(0x62, 0x200));                       // odd bank line
    Append(s, BpWrite(0x63, 2u | (3u << 15)));             // 2 RGBA8 tiles: 64-byte blocks split across the banks
    r.Push(s);
    CHECK(std::memcmp(r.f.tmem.data() + (3u << 9), r.ram.data() + 0x2000, 64) == 0);
    CHECK(std::memcmp(r.f.tmem.data() + 0x100 * 32, r.ram.data() + 0x2000, 32) == 0);
    CHECK(std::memcmp(r.f.tmem.data() + 0x200 * 32, r.ram.data() + 0x2020, 32) == 0);
    CHECK(std::memcmp(r.f.tmem.data() + 0x101 * 32, r.ram.data() + 0x2040, 32) == 0);
    Rig q;  // a one-bank preload: count lines straight to the even bank
    for (uint32_t i = 0; i < 64; ++i) q.ram[0x3000 + i] = uint8_t(0x80 + i);
    std::vector<uint8_t> t;
    Append(t, BpWrite(0x60, 0x3000 >> 5));
    Append(t, BpWrite(0x61, 0x10));
    Append(t, BpWrite(0x63, 2u));
    q.Push(t);
    CHECK(std::memcmp(q.f.tmem.data() + 0x10 * 32, q.ram.data() + 0x3000, 64) == 0);
}

TEST(gx_fifo_display_list_in_place) {
    Rig r;
    std::vector<uint8_t> dl;
    Append(dl, BpWrite(0x48, 0xBEEF));
    dl.resize(32, 0x00);  // NOP padding to the list's size
    std::memcpy(r.ram.data() + 0x4000, dl.data(), dl.size());
    std::vector<uint8_t> s = {0x40};
    Put32(s, 0x4000);
    Put32(s, 32);
    r.Push(s);
    CHECK_EQ(r.f.dlCalls, 1u);
    REQUIRE(r.bps.size() == 1);
    CHECK_EQ(r.bps[0].value, 0xBEEFu);
    CHECK(r.bps[0].fromDl);
}

TEST(gx_fifo_frames_count_xfb_copies) {
    Rig r;
    std::vector<uint8_t> s;
    Append(s, BpWrite(0x52, 1u << 14));  // EFB copy to the XFB
    Append(s, BpWrite(0x52, 0));         // EFB copy to a texture
    Append(s, BpWrite(0x52, 1u << 14));
    r.Push(s);
    CHECK_EQ(r.f.xfbCopies, 2u);
}
