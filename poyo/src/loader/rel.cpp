// Poyo loader: REL modules (loader.h). Format (big-endian, OSModuleHeader):
//   0x00 id, 0x04 next, 0x08 prev, 0x0C numSections, 0x10 sectionInfoOffset, 0x14 nameOffset, 0x18 nameSize,
//   0x1C version, 0x20 bssSize, 0x24 relOffset, 0x28 impOffset, 0x2C impSize, 0x30 prolog / epilog / unresolved /
//   bss section (u8 each), 0x34 prolog, 0x38 epilog, 0x3C unresolved, v2+: 0x40 align, 0x44 bssAlign, v3: 0x48
//   fixSize. Section table: {u32 offset | exec bit 0, u32 size}. Imports: {u32 module, u32 offset of its relocation
//   list}. Relocations: {u16 delta, u8 type, u8 section, u32 addend}; R_DOLPHIN_SECTION switches the patched section
//   (offset back to 0), R_DOLPHIN_NOP only advances, R_DOLPHIN_END ends the list.
#include "loader/loader.h"

#include "mem/guest_memory.h"

namespace poyo::loader {
namespace {

constexpr uint32_t kMaxSections = 256;

uint32_t Be32(const uint8_t* p) {
    return (uint32_t{p[0]} << 24) | (uint32_t{p[1]} << 16) | (uint32_t{p[2]} << 8) | p[3];
}
uint16_t Be16(const uint8_t* p) { return static_cast<uint16_t>((p[0] << 8) | p[1]); }

bool Fail(std::string* error, const char* text) {
    if (error) *error = text;
    return false;
}

uint32_t HeaderSize(uint32_t version) { return version >= 3 ? 0x4C : version == 2 ? 0x48 : 0x40; }

// Decodes the fixed header fields (everything but the tables).
void DecodeHeader(const uint8_t* h, RelModule& m, uint32_t* numSections, uint32_t* sectionInfo) {
    m.id = Be32(h);
    *numSections = Be32(h + 0x0C);
    *sectionInfo = Be32(h + 0x10);
    m.nameOffset = Be32(h + 0x14);
    m.nameSize = Be32(h + 0x18);
    m.version = Be32(h + 0x1C);
    m.bssSize = Be32(h + 0x20);
    m.relOffset = Be32(h + 0x24);
    m.impOffset = Be32(h + 0x28);
    m.impSize = Be32(h + 0x2C);
    m.prologSection = h[0x30];
    m.epilogSection = h[0x31];
    m.unresolvedSection = h[0x32];
    m.bssSection = h[0x33];
    m.prolog = Be32(h + 0x34);
    m.epilog = Be32(h + 0x38);
    m.unresolved = Be32(h + 0x3C);
    if (m.version >= 2) {
        m.align = Be32(h + 0x40);
        m.bssAlign = Be32(h + 0x44);
    }
    if (m.version >= 3) m.fixSize = Be32(h + 0x48);
}

}  // namespace

bool ParseRel(const uint8_t* data, size_t size, RelModule& out, std::string* error) noexcept {
    out = RelModule{};
    if (!data || size < 0x40) return Fail(error, "rel: shorter than its header");
    const uint32_t version = Be32(data + 0x1C);
    if (version < 1 || version > 3) return Fail(error, "rel: unknown version");
    if (size < HeaderSize(version)) return Fail(error, "rel: shorter than its header");
    uint32_t numSections = 0, sectionInfo = 0;
    DecodeHeader(data, out, &numSections, &sectionInfo);
    if (numSections == 0 || numSections > kMaxSections) return Fail(error, "rel: bad section count");
    if (uint64_t{sectionInfo} + uint64_t{numSections} * 8 > size) return Fail(error, "rel: section table outside");
    for (uint32_t i = 0; i < numSections; ++i) {
        const uint8_t* e = data + sectionInfo + 8 * i;
        RelSection s;
        const uint32_t raw = Be32(e);
        s.size = Be32(e + 4);
        s.exec = (raw & 1) != 0;
        s.offset = raw & ~1u;
        s.bss = s.offset == 0 && s.size != 0;
        if (s.offset != 0 && uint64_t{s.offset} + s.size > size) return Fail(error, "rel: a section lies outside");
        out.sections.push_back(s);
    }
    for (uint8_t idx : {out.prologSection, out.epilogSection, out.unresolvedSection, out.bssSection})
        if (idx >= numSections) return Fail(error, "rel: section index out of range");
    if (out.impSize % 8 != 0 || uint64_t{out.impOffset} + out.impSize > size)
        return Fail(error, "rel: import table outside");
    const size_t maxEntries = size / 8;
    size_t totalRelocs = 0;
    for (uint32_t i = 0; i < out.impSize / 8; ++i) {
        const uint8_t* e = data + out.impOffset + 8 * i;
        RelImport imp;
        imp.module = Be32(e);
        imp.offset = Be32(e + 4);
        size_t at = imp.offset;
        uint8_t section = 0;
        uint32_t offset = 0;
        for (size_t n = 0;; ++n) {
            if (n > maxEntries || totalRelocs > maxEntries || at > size || size - at < 8)
                return Fail(error, "rel: relocation list runs off the file");
            const uint8_t* r = data + at;
            at += 8;
            ++totalRelocs;
            const uint8_t type = r[2];
            if (type == kRelDolphinEnd) break;
            if (type == kRelDolphinSection) {
                section = r[3];
                offset = 0;
                if (section >= numSections) return Fail(error, "rel: relocation section out of range");
                continue;
            }
            offset += Be16(r);
            if (type == kRelDolphinNop) continue;
            RelRelocation rel;
            rel.type = type;
            rel.section = section;
            rel.offset = offset;
            rel.targetSection = r[3];
            rel.addend = Be32(r + 4);
            imp.relocations.push_back(rel);
        }
        out.imports.push_back(std::move(imp));
    }
    return true;
}

bool ReadLinkedRel(const GuestMemory& memory, uint32_t moduleAddress, RelModule& out, std::string* error) noexcept {
    out = RelModule{};
    uint8_t h[0x4C];
    memory.Read(moduleAddress, h, sizeof h);
    uint32_t numSections = 0, sectionInfo = 0;
    DecodeHeader(h, out, &numSections, &sectionInfo);
    if (out.version < 1 || out.version > 3) return Fail(error, "rel: no linked module header there");
    if (numSections == 0 || numSections > kMaxSections) return Fail(error, "rel: bad section count");
    const auto rebase = [&](uint32_t v) { return v != 0 && v < 0x80000000u ? v + moduleAddress : v; };
    sectionInfo = rebase(sectionInfo);
    std::vector<uint8_t> table(size_t{numSections} * 8);
    memory.Read(sectionInfo, table.data(), static_cast<uint32_t>(table.size()));
    for (uint32_t i = 0; i < numSections; ++i) {
        RelSection s;
        const uint32_t raw = Be32(&table[8 * i]);
        s.size = Be32(&table[8 * i + 4]);
        s.exec = (raw & 1) != 0;
        s.offset = rebase(raw & ~1u);
        s.bss = i == out.bssSection && out.bssSection != 0;
        out.sections.push_back(s);
    }
    const auto entry = [&](uint32_t v, uint8_t section) {
        if (section == 0 || v >= 0x80000000u || section >= out.sections.size()) return v;
        return v + out.sections[section].offset;
    };
    out.prolog = entry(out.prolog, out.prologSection);
    out.epilog = entry(out.epilog, out.epilogSection);
    out.unresolved = entry(out.unresolved, out.unresolvedSection);
    return true;
}

std::vector<CodeSpan> RelTextSpans(const RelModule& linked) {
    constexpr uint32_t kMaxRelSection = 0x05000000u;  // largest RAM bank (80 MiB)
    std::vector<CodeSpan> spans;
    for (const RelSection& s : linked.sections)
        if (s.exec && s.offset != 0 && s.size != 0 && s.size <= kMaxRelSection &&
            uint64_t{s.offset} + s.size < 0x100000000ull)
            spans.push_back({s.offset, s.offset + s.size});
    return spans;
}

}  // namespace poyo::loader
