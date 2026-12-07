// Loader: DOL / REL parsing on synthetic files (and main.dol when Disc/ has it), linked-module reading, symbol maps,
// function-entry discovery, and malformed inputs (mutated / truncated files never crash the parsers).
#include "dol_test_util.h"
#include "harness.h"

#include "loader/loader.h"
#include "mem/guest_memory.h"
#include "poyo/engine.h"

#include <algorithm>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace poyo;
using namespace poyo::loader;

namespace {

void Put32(std::vector<uint8_t>& d, size_t at, uint32_t v) {
    if (d.size() < at + 4) d.resize(at + 4);
    d[at] = static_cast<uint8_t>(v >> 24);
    d[at + 1] = static_cast<uint8_t>(v >> 16);
    d[at + 2] = static_cast<uint8_t>(v >> 8);
    d[at + 3] = static_cast<uint8_t>(v);
}
void Put16(std::vector<uint8_t>& d, size_t at, uint16_t v) {
    if (d.size() < at + 2) d.resize(at + 2);
    d[at] = static_cast<uint8_t>(v >> 8);
    d[at + 1] = static_cast<uint8_t>(v);
}
uint32_t Get32(const std::vector<uint8_t>& d, size_t at) {
    return (uint32_t{d[at]} << 24) | (uint32_t{d[at + 1]} << 16) | (uint32_t{d[at + 2]} << 8) | d[at + 3];
}
uint32_t Bl(uint32_t from, uint32_t to) { return 0x48000001u | ((to - from) & 0x03FFFFFCu); }
constexpr uint32_t kBlr = 0x4E800020u;

std::unique_ptr<Engine> NewEngine() {
    EngineOptions o;
    o.jit = false;
    std::string error;
    auto e = Engine::Create(o, &error);
    if (!e) Fatal("Engine::Create: %s", error.c_str());
    return e;
}

// text 0x80003100 (0x40 bytes), data 0x80400000 (0x20), bss 0x80500000 (0x100), entry 0x80003100.
std::vector<uint8_t> SyntheticDol() {
    std::vector<uint8_t> d(0x160, 0);
    Put32(d, 0x00, 0x100);  // text0 offset
    Put32(d, 0x48, 0x80003100);
    Put32(d, 0x90, 0x40);
    Put32(d, 0x1C, 0x140);  // data0 offset (slot 7)
    Put32(d, 0x64, 0x80400000);
    Put32(d, 0xAC, 0x20);
    Put32(d, 0xD8, 0x80500000);
    Put32(d, 0xDC, 0x100);
    Put32(d, 0xE0, 0x80003100);
    Put32(d, 0x100, 0x7C0802A6u);                  // entry: mflr r0
    Put32(d, 0x104, Bl(0x80003104, 0x80003120));  // bl 0x80003120
    Put32(d, 0x108, 0x7C0803A6u);                  // mtlr r0
    Put32(d, 0x10C, kBlr);
    Put32(d, 0x110, Bl(0x80003110, 0x80003114));  // bl pc+4 (get-pc idiom: not an entry)
    Put32(d, 0x118, Bl(0x80003118, 0x80009000));  // bl outside the text: not an entry
    Put32(d, 0x120, kBlr);
    Put32(d, 0x130, kBlr);
    for (uint32_t i = 0; i < 0x20; i += 4) Put32(d, 0x140 + i, 0xD0D00000u + i);
    return d;
}

}  // namespace

TEST(Loader_DolParseAndLoad) {
    const std::vector<uint8_t> file = SyntheticDol();
    DolImage img;
    std::string error;
    REQUIRE(ParseDol(file.data(), file.size(), img, &error));
    REQUIRE(img.sections.size() == 2);
    CHECK(img.sections[0].text);
    CHECK_EQ(img.sections[0].address, 0x80003100u);
    CHECK_EQ(img.sections[0].size, 0x40u);
    CHECK(!img.sections[1].text);
    CHECK_EQ(img.sections[1].index, 7u);
    CHECK_EQ(img.entry, 0x80003100u);
    CHECK_EQ(img.bssAddress, 0x80500000u);

    auto e = NewEngine();
    e->memory().Fill(0x80500000u, 0xFF, 0x100);
    LoadDol(*e, file.data(), img);
    uint8_t buf[4];
    e->memory().Read(0x80003100u, buf, 4);
    CHECK_EQ(buf[0], 0x7Cu);
    e->memory().Read(0x80400004u, buf, 4);
    CHECK_EQ(buf[3], 0x04u);
    e->memory().Read(0x805000FCu, buf, 4);
    CHECK_EQ(buf[0] | buf[1] | buf[2] | buf[3], 0u);

    std::vector<uint32_t> entries = DolFunctionEntries(e->memory(), img);
    CHECK(entries == (std::vector<uint32_t>{0x80003100u, 0x80003120u}));
    std::vector<MapSymbol> map = {{0x80003130u, 4, "f"}, {0x80003131u, 4, "odd"}, {0x80400000u, 4, "data"}};
    entries = DolFunctionEntries(e->memory(), img, &map);
    CHECK(entries == (std::vector<uint32_t>{0x80003100u, 0x80003120u, 0x80003130u}));

    // Executes: the entry calls 0x80003120 and returns.
    State s{};
    s.gpr[1] = 0x80F00000u;
    CHECK(e->Call(s, img.entry).kind == ExitKind::Returned);
}

TEST(Loader_DolMalformed) {
    const std::vector<uint8_t> good = SyntheticDol();
    DolImage img;
    std::string error;
    CHECK(!ParseDol(good.data(), 0x80, img, &error));
    std::vector<uint8_t> d = good;
    Put32(d, 0x90, 0x1000);  // text size past the file
    CHECK(!ParseDol(d.data(), d.size(), img, &error));
    d = good;
    Put32(d, 0x00, 0x20);  // offset inside the header
    CHECK(!ParseDol(d.data(), d.size(), img, &error));
    d = good;
    Put32(d, 0xE0, 0x80003102);
    CHECK(!ParseDol(d.data(), d.size(), img, &error));
    d = good;
    Put32(d, 0x48, 0xFFFFFFF0u);  // wraps
    CHECK(!ParseDol(d.data(), d.size(), img, &error));
    std::mt19937_64 rng(poyo_test::Seed());
    for (int i = 0; i < 20000; ++i) {
        d = good;
        for (int k = 1 + static_cast<int>(rng() % 8); k > 0; --k) d[rng() % 0x100] = static_cast<uint8_t>(rng());
        d.resize(rng() % (d.size() + 1));
        if (ParseDol(d.data(), d.size(), img, &error))
            for (const DolSection& s : img.sections) CHECK(uint64_t{s.fileOffset} + s.size <= d.size());
    }
}

namespace {

// A version-3 module: id 5; sections 0 (null), 1 .text (exec, 0x40), 2 .data (0x20), 3 .bss (0x10). Relocations:
// self: .data+0 = &text[0x10], .data+4 = &text[0x24], text+0 = bl text+0x30; main: text+8 = bl 0x80004000,
// text+0xC = ha(0x80300000). prolog text+0x10, epilog text+0x24, unresolved text+0x30.
std::vector<uint8_t> SyntheticRel() {
    std::vector<uint8_t> d(0x200, 0);
    Put32(d, 0x00, 5);       // id
    Put32(d, 0x0C, 4);       // sections
    Put32(d, 0x10, 0x4C);    // section table
    Put32(d, 0x14, 0x1F0);   // name
    Put32(d, 0x18, 8);
    Put32(d, 0x1C, 3);       // version
    Put32(d, 0x20, 0x10);    // bss size
    Put32(d, 0x24, 0xF0);    // relocations
    Put32(d, 0x28, 0xE0);    // imports
    Put32(d, 0x2C, 16);
    d[0x30] = 1;
    d[0x31] = 1;
    d[0x32] = 1;
    d[0x33] = 3;
    Put32(d, 0x34, 0x10);
    Put32(d, 0x38, 0x24);
    Put32(d, 0x3C, 0x30);
    Put32(d, 0x40, 32);  // align
    Put32(d, 0x44, 32);  // bss align
    Put32(d, 0x48, 0xF0);
    // section table
    Put32(d, 0x54, 0x80 | 1);
    Put32(d, 0x58, 0x40);
    Put32(d, 0x5C, 0xC0);
    Put32(d, 0x60, 0x20);
    Put32(d, 0x64, 0);
    Put32(d, 0x68, 0x10);
    // text: unrelocated calls, returns
    Put32(d, 0x80, 0x48000001u);
    Put32(d, 0x88, 0x48000001u);
    Put32(d, 0x90, kBlr);
    Put32(d, 0xA4, kBlr);
    Put32(d, 0xB0, kBlr);
    // imports: self, then main
    Put32(d, 0xE0, 5);
    Put32(d, 0xE4, 0xF0);
    Put32(d, 0xE8, 0);
    Put32(d, 0xEC, 0x130);
    size_t at = 0xF0;
    const auto rel = [&](uint16_t delta, uint8_t type, uint8_t section, uint32_t addend) {
        Put16(d, at, delta);
        d[at + 2] = type;
        d[at + 3] = section;
        Put32(d, at + 4, addend);
        at += 8;
    };
    rel(0, kRelDolphinSection, 2, 0);
    rel(0, kRelAddr32, 1, 0x10);
    rel(4, kRelAddr32, 1, 0x24);
    rel(0, kRelDolphinSection, 1, 0);
    rel(0, kRelRel24, 1, 0x30);
    rel(0, kRelDolphinEnd, 0, 0);
    at = 0x130;
    rel(0, kRelDolphinSection, 1, 0);
    rel(8, kRelRel24, 0, 0x80004000u);
    rel(2, kRelDolphinNop, 0, 0);
    rel(2, kRelAddr16Ha, 0, 0x80300000u);
    rel(0, kRelDolphinEnd, 0, 0);
    std::memcpy(&d[0x1F0], "module5", 8);
    return d;
}

}  // namespace

TEST(Loader_RelParse) {
    const std::vector<uint8_t> file = SyntheticRel();
    RelModule m;
    std::string error;
    REQUIRE(ParseRel(file.data(), file.size(), m, &error));
    CHECK_EQ(m.id, 5u);
    CHECK_EQ(m.version, 3u);
    CHECK_EQ(m.fixSize, 0xF0u);
    REQUIRE(m.sections.size() == 4);
    CHECK(m.sections[1].exec);
    CHECK_EQ(m.sections[1].offset, 0x80u);
    CHECK_EQ(m.sections[1].size, 0x40u);
    CHECK(!m.sections[2].exec);
    CHECK(m.sections[3].bss);
    CHECK_EQ(m.prolog, 0x10u);
    REQUIRE(m.imports.size() == 2);
    CHECK_EQ(m.imports[0].module, 5u);
    REQUIRE(m.imports[0].relocations.size() == 3);
    CHECK_EQ(m.imports[0].relocations[0].section, 2u);
    CHECK_EQ(m.imports[0].relocations[1].offset, 4u);
    CHECK_EQ(m.imports[0].relocations[1].addend, 0x24u);
    CHECK_EQ(m.imports[0].relocations[2].type, kRelRel24);
    CHECK_EQ(m.imports[0].relocations[2].section, 1u);
    REQUIRE(m.imports[1].relocations.size() == 2);
    CHECK_EQ(m.imports[1].relocations[0].offset, 8u);
    CHECK_EQ(m.imports[1].relocations[1].offset, 12u);  // after the NOP's delta
    CHECK_EQ(m.imports[1].relocations[1].type, kRelAddr16Ha);
}

TEST(Loader_RelLinkedInMemory) {
    const std::vector<uint8_t> file = SyntheticRel();
    RelModule fileModule;
    REQUIRE(ParseRel(file.data(), file.size(), fileModule));
    for (bool rebased : {true, false}) {
        // What OSLink leaves: the image at the module address, the table and the header's offsets made absolute
        // (or, `rebased` false, still relative: ReadLinkedRel rebases them), relocations applied.
        constexpr uint32_t kBase = 0x80500000u, kBss = 0x80600000u;
        std::vector<uint8_t> img = file;
        const uint32_t text = kBase + 0x80, data = kBase + 0xC0;
        if (rebased) {
            Put32(img, 0x10, kBase + 0x4C);
            Put32(img, 0x54, text | 1);
            Put32(img, 0x5C, data);
            Put32(img, 0x64, kBss);
            Put32(img, 0x34, text + 0x10);
            Put32(img, 0x38, text + 0x24);
            Put32(img, 0x3C, text + 0x30);
        }
        Put32(img, 0xC0, text + 0x10);
        Put32(img, 0xC4, text + 0x24);
        Put32(img, 0x80, Bl(text, text + 0x30));
        Put32(img, 0x88, Bl(text + 8, 0x80004000u));
        auto e = NewEngine();
        e->memory().Write(kBase, img.data(), static_cast<uint32_t>(img.size()));
        RelModule linked;
        std::string error;
        REQUIRE(ReadLinkedRel(e->memory(), kBase, linked, &error));
        CHECK_EQ(linked.id, 5u);
        REQUIRE(linked.sections.size() == 4);
        CHECK_EQ(linked.sections[1].offset, text);
        CHECK(linked.sections[1].exec);
        CHECK_EQ(linked.sections[2].offset, data);
        CHECK_EQ(linked.prolog, text + 0x10);
        CHECK_EQ(linked.epilog, text + 0x24);
        CHECK_EQ(linked.unresolved, text + 0x30);
        const std::vector<CodeSpan> spans = RelTextSpans(linked);
        REQUIRE(spans.size() == 1);
        CHECK_EQ(spans[0].start, text);
        CHECK_EQ(spans[0].end, text + 0x40);
        const std::vector<uint32_t> want = {text, text + 0x10, text + 0x24, text + 0x30};
        CHECK(RelFunctionEntries(e->memory(), linked, &fileModule) == want);
        CHECK(RelFunctionEntries(e->memory(), linked) == want);  // here the bl scan and prolog/epilog find them all
        // Without the file and without prolog/epilog, the vtable targets come only from the relocations.
        RelModule bare = linked;
        bare.prolog = bare.epilog = bare.unresolved = 0;
        CHECK(RelFunctionEntries(e->memory(), bare) == (std::vector<uint32_t>{text, text + 0x30}));
        CHECK(RelFunctionEntries(e->memory(), bare, &fileModule) == want);
    }
}

TEST(Loader_RelMalformed) {
    const std::vector<uint8_t> good = SyntheticRel();
    RelModule m;
    std::string error;
    std::vector<uint8_t> d = good;
    Put32(d, 0x1C, 4);  // version
    CHECK(!ParseRel(d.data(), d.size(), m, &error));
    d = good;
    Put32(d, 0x0C, 1000);
    CHECK(!ParseRel(d.data(), d.size(), m, &error));
    d = good;
    d[0x32] = 9;  // unresolved section out of range
    CHECK(!ParseRel(d.data(), d.size(), m, &error));
    d = good;
    Put32(d, 0xE4, 0x1FC);  // relocation list running off the end (no END)
    CHECK(!ParseRel(d.data(), d.size(), m, &error));
    d = good;
    CHECK(!ParseRel(d.data(), 0x3F, m, &error));
    std::mt19937_64 rng(poyo_test::Seed() ^ 0x4E1);
    uint64_t parsed = 0;
    for (int i = 0; i < 20000; ++i) {
        d = good;
        for (int k = 1 + static_cast<int>(rng() % 8); k > 0; --k) d[rng() % d.size()] = static_cast<uint8_t>(rng());
        if (rng() & 1) d.resize(rng() % (d.size() + 1));
        if (ParseRel(d.data(), d.size(), m, &error)) {
            ++parsed;
            for (const RelSection& s : m.sections) CHECK(s.offset == 0 || uint64_t{s.offset} + s.size <= d.size());
        }
    }
    CHECK(parsed > 0);
    // Garbage where a linked module should be.
    auto e = NewEngine();
    for (int i = 0; i < 2000; ++i) {
        uint8_t junk[0x60];
        for (auto& b : junk) b = static_cast<uint8_t>(rng());
        if (i & 1) {
            junk[0x1C] = junk[0x1D] = junk[0x1E] = 0;
            junk[0x1F] = static_cast<uint8_t>(1 + rng() % 3);
            junk[0x0C] = junk[0x0D] = junk[0x0E] = 0;
        }
        e->memory().Write(0x80500000u, junk, sizeof junk);
        RelModule linked;
        if (ReadLinkedRel(e->memory(), 0x80500000u, linked, &error)) RelFunctionEntries(e->memory(), linked);
    }
}

TEST(Loader_SymbolMaps) {
    const char* cw =
        ".init section layout\n"
        "  Starting        Virtual\n"
        "  address  Size   address\n"
        "  -----------------------\n"
        "  00000000 000058 80004000  4 __start \t__start.o\n"
        "  00000058 000020 80004058  1 add \tfoo.o\n"
        "  UNUSED   000044 ........ dead_fn foo.o\n"
        ".data section layout\n"
        "  00000000 000010 80400000  8 some_table \tbar.o\n"
        ".text section layout\n"
        "  00000000 000100 80005000  4 main \tmain.o\n"
        "  00000100 00000c 80005100  4 cafe \tmain.o\n";
    std::vector<MapSymbol> out;
    ParseSymbolMap(cw, std::strlen(cw), out);
    REQUIRE(out.size() == 4);
    CHECK_EQ(out[0].address, 0x80004000u);
    CHECK_EQ(out[0].size, 0x58u);
    CHECK(out[0].name == "__start");
    CHECK(out[1].name == "add");
    CHECK_EQ(out[2].address, 0x80005000u);
    CHECK(out[3].name == "cafe");
    CHECK_EQ(out[3].size, 0xCu);

    const char* dolphin =
        ".text section layout\n"
        "80004000 00000058 80004000 0 __start\n"
        "80004058 00000020 80004058 0 memcpy\n"
        "\n"
        ".data section layout\n"
        "80400000 00000010 80400000 0 table\n";
    out.clear();
    ParseSymbolMap(dolphin, std::strlen(dolphin), out);
    REQUIRE(out.size() == 2);
    CHECK_EQ(out[1].address, 0x80004058u);
    CHECK(out[1].name == "memcpy");

    const char* plain = "80003100 entry\r\n80003120 20 helper\nnot a symbol line\n0 zero\n";
    out.clear();
    ParseSymbolMap(plain, std::strlen(plain), out);
    REQUIRE(out.size() == 2);
    CHECK_EQ(out[0].address, 0x80003100u);
    CHECK(out[0].name == "entry");
    CHECK_EQ(out[1].size, 0x20u);
    CHECK(out[1].name == "helper");

    std::mt19937_64 rng(poyo_test::Seed() ^ 0x3A9);
    for (int i = 0; i < 2000; ++i) {
        std::string junk(rng() % 300, ' ');
        for (char& c : junk) c = "0123456789abcdefx \t\n.section layout"[rng() % 35];
        out.clear();
        ParseSymbolMap(junk.data(), junk.size(), out);
    }
}

TEST(Loader_MainDol) {
    poyo_test::MainDol dol;
    if (!dol.Load()) return;
    const DolImage& img = dol.image;
    size_t text = 0, textBytes = 0;
    for (const DolSection& s : img.sections) {
        text += s.text;
        if (s.text) textBytes += s.size;
        // The header agrees with the parse.
        CHECK_EQ(Get32(dol.file, 4u * s.index), s.fileOffset);
        CHECK_EQ(Get32(dol.file, 0x48u + 4u * s.index), s.address);
    }
    CHECK(text >= 2);
    auto e = NewEngine();
    LoadDol(*e, dol.file.data(), img);
    const std::vector<uint32_t> entries = dol.Entries(e->memory());
    CHECK(std::binary_search(entries.begin(), entries.end(), img.entry));
    CHECK(entries.size() > 5000);
    std::fprintf(stderr, "  main.dol: %zu sections (%zu text, %zu KiB), entry %08x, %zu function entries\n",
                 img.sections.size(), text, textBytes >> 10, img.entry, entries.size());
}

TEST(Loader_SecurityBounds) {
    // 1. ParseRel must validate version and HeaderSize(version) before reading v2/v3 header fields (0x40..0x4B).
    for (uint32_t ver : {2u, 3u, 99u}) {
        std::vector<uint8_t> shortRel(0x40, 0);
        Put32(shortRel, 0x0C, 1);
        Put32(shortRel, 0x1C, ver);
        RelModule m;
        std::string error;
        CHECK(!ParseRel(shortRel.data(), shortRel.size(), m, &error));
    }

    // 2. ParseRel quadratic relocation amplification across multiple imports pointing to the same list.
    {
        std::vector<uint8_t> d(0x200, 0);
        Put32(d, 0x0C, 1);      // 1 section
        Put32(d, 0x10, 0x50);   // sectionInfo
        Put32(d, 0x1C, 3);      // v3
        Put32(d, 0x28, 0x60);   // impOffset
        Put32(d, 0x2C, 8 * 8);  // 8 imports
        Put32(d, 0x50, 0x100 | 1);
        Put32(d, 0x54, 0x20);
        // 8 imports all pointing at a 16-entry relocation list at 0x120 -> 128 relocs > file.size()/8 (64).
        for (uint32_t i = 0; i < 8; ++i) {
            Put32(d, 0x60 + 8 * i, i + 1);
            Put32(d, 0x64 + 8 * i, 0x120);
        }
        for (uint32_t i = 0; i < 16; ++i) {
            d[0x120 + 8 * i + 2] = kRelDolphinNop;
        }
        d[0x120 + 8 * 16 + 2] = kRelDolphinEnd;
        RelModule m;
        std::string error;
        CHECK(!ParseRel(d.data(), d.size(), m, &error));
    }

    // 3. ParseDol rejects a section ending at exactly 0x100000000 (which would wrap uint32 end to 0).
    {
        std::vector<uint8_t> dol(0x104, 0);
        Put32(dol, 0x00, 0x100);       // text0 file offset
        Put32(dol, 0x48, 0xFFFFFFFCu); // text0 addr
        Put32(dol, 0x90, 4);           // text0 size
        Put32(dol, 0xE0, 0xFFFFFFFCu); // entry
        DolImage img;
        std::string error;
        CHECK(!ParseDol(dol.data(), dol.size(), img, &error));
    }

    // 4. FindCallTargets / RelTextSpans safely handle unaligned high spans and oversized REL sections without OOM.
    {
        auto e = NewEngine();
        std::vector<uint32_t> out;
        const std::vector<CodeSpan> badSpans = {{0xFFFFFFFEu, 0xFFFFFFFFu}, {0xFFFFFFFDu, 0xFFFFFFFFu}};
        FindCallTargets(e->memory(), badSpans, out);
        CHECK(out.empty());

        RelModule huge;
        RelSection sec;
        sec.exec = true;
        sec.offset = 0x80000000u;
        sec.size = 0x70000000u;  // 1.75 GiB -> rejected by kMaxRelSection cap
        huge.sections.push_back(sec);
        CHECK(RelTextSpans(huge).empty());
    }
}

TEST(Loader_DataCodePointersAndCrossModuleCalls) {
    auto e = NewEngine();
    constexpr uint32_t kDolText = 0x80004000u;
    constexpr uint32_t kRelText = 0x80700000u;
    constexpr uint32_t kRelData = 0x80710000u;

    // Populate DOL text with valid instructions (blr) at +0x00 and +0x10, zero at +0x20, invalid opcode at +0x30.
    constexpr uint32_t kInvalid = 0x04000000u;
    auto writeWord = [&](uint32_t addr, uint32_t w) {
        const uint8_t b[4] = {static_cast<uint8_t>(w >> 24), static_cast<uint8_t>(w >> 16),
                              static_cast<uint8_t>(w >> 8), static_cast<uint8_t>(w)};
        e->memory().Write(addr, b, 4);
    };
    writeWord(kDolText + 0x00u, kBlr);
    writeWord(kDolText + 0x10u, kBlr);
    writeWord(kDolText + 0x20u, 0u);
    writeWord(kDolText + 0x30u, kInvalid);

    // REL text has a bl into itself (+0x10), a cross-module bl into DOL (+0x00), and valid code at +0x10.
    writeWord(kRelText + 0x00u, Bl(kRelText + 0x00u, kRelText + 0x10u));
    writeWord(kRelText + 0x04u, Bl(kRelText + 0x04u, kDolText + 0x00u));
    writeWord(kRelText + 0x10u, kBlr);

    // REL data contains pointers to valid REL code, valid DOL code, unaligned, zero-word target, invalid-word target,
    // and out-of-text address.
    writeWord(kRelData + 0x00u, kRelText + 0x10u);  // valid
    writeWord(kRelData + 0x04u, kDolText + 0x10u);  // valid cross-module
    writeWord(kRelData + 0x08u, kDolText + 0x02u);  // unaligned -> rejected
    writeWord(kRelData + 0x0Cu, kDolText + 0x20u);  // zero word -> rejected
    writeWord(kRelData + 0x10u, kDolText + 0x30u);  // invalid opcode -> rejected
    writeWord(kRelData + 0x14u, 0x80900000u);       // outside text -> rejected

    const std::vector<CodeSpan> relText = {{kRelText, kRelText + 0x40u}};
    const std::vector<CodeSpan> allText = {{kRelText, kRelText + 0x40u}, {kDolText, kDolText + 0x40u}};
    const std::vector<CodeSpan> relData = {{kRelData, kRelData + 0x20u}};

    std::vector<uint32_t> calls;
    FindCallTargets(e->memory(), relText, allText, calls);
    CHECK(calls == (std::vector<uint32_t>{kDolText + 0x00u, kRelText + 0x10u}));

    std::vector<uint32_t> ptrs;
    FindDataCodePointers(e->memory(), relData, allText, ptrs);
    CHECK(ptrs == (std::vector<uint32_t>{kDolText + 0x10u, kRelText + 0x10u}));

    // DolDataSpans returns only non-text sections with size >= 4.
    DolImage dol;
    dol.sections.push_back({0x100u, kDolText, 0x40u, true, 0});
    dol.sections.push_back({0x140u, 0x80100000u, 0x80u, false, 7});
    dol.sections.push_back({0x1C0u, 0x80100100u, 2u, false, 8});
    const std::vector<CodeSpan> dspans = DolDataSpans(dol);
    REQUIRE(dspans.size() == 1);
    CHECK_EQ(dspans[0].start, 0x80100000u);
    CHECK_EQ(dspans[0].end, 0x80100080u);
}
