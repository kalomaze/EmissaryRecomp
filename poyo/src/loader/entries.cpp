// Poyo loader: function-entry discovery and symbol maps (loader.h).
#include "loader/loader.h"

#include "base/base.h"
#include "isa/decode.h"
#include "mem/guest_memory.h"

#include <algorithm>
#include <string_view>

namespace poyo::loader {
namespace {

bool Inside(const std::vector<CodeSpan>& spans, uint32_t a) {
    for (const CodeSpan& s : spans)
        if (a >= s.start && a < s.end) return true;
    return false;
}

void SortUnique(std::vector<uint32_t>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

void AddMap(const std::vector<MapSymbol>* map, const std::vector<CodeSpan>& text, std::vector<uint32_t>& out) {
    if (!map) return;
    for (const MapSymbol& s : *map)
        if (!(s.address & 3) && Inside(text, s.address)) out.push_back(s.address);
}

bool IsHex(std::string_view t) {
    if (t.empty() || t.size() > 8) return false;
    for (char c : t)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    return true;
}

uint32_t Hex(std::string_view t) {
    uint32_t v = 0;
    for (char c : t) v = v * 16 + static_cast<uint32_t>(c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10);
    return v;
}

}  // namespace

void FindCallTargets(const GuestMemory& memory, const std::vector<CodeSpan>& scanText,
                     const std::vector<CodeSpan>& targetText, std::vector<uint32_t>& out) {
    if (scanText.empty() || targetText.empty()) return;
    constexpr uint32_t kChunk = 1u << 20;  // 1 MiB bounded scan buffer
    std::vector<uint8_t> buf;
    for (const CodeSpan& s : scanText) {
        const uint64_t start64 = (uint64_t{s.start} + 3u) & ~uint64_t{3};
        if (s.end <= start64) continue;
        const uint32_t start = static_cast<uint32_t>(start64);
        const uint32_t total = (s.end - start) & ~3u;
        for (uint32_t base = 0; base < total;) {
            const uint32_t chunk = total - base > kChunk ? kChunk : (total - base);
            if (buf.size() < chunk) buf.resize(chunk);
            memory.Read(start + base, buf.data(), chunk);
            for (uint32_t i = 0; i < chunk; i += 4) {
                const uint32_t w = (uint32_t{buf[i]} << 24) | (uint32_t{buf[i + 1]} << 16) |
                                   (uint32_t{buf[i + 2]} << 8) | buf[i + 3];
                if ((w & 0xFC000003u) != 0x48000001u) continue;  // b with LK = 1, AA = 0
                const int32_t li = static_cast<int32_t>(w << 6) >> 6 & ~3;
                const uint32_t pc = start + base + i;
                const uint32_t target = pc + static_cast<uint32_t>(li);
                if (target != pc + 4 && Inside(targetText, target)) out.push_back(target);  // not the "get pc" idiom
            }
            base += chunk;
        }
    }
    SortUnique(out);
}

void FindCallTargets(const GuestMemory& memory, const std::vector<CodeSpan>& text, std::vector<uint32_t>& out) {
    FindCallTargets(memory, text, text, out);
}

std::vector<CodeSpan> RelDataSpans(const RelModule& linked) {
    constexpr uint32_t kMaxRelSection = 0x05000000u;  // largest RAM bank (80 MiB)
    std::vector<CodeSpan> spans;
    for (const RelSection& s : linked.sections)
        if (!s.exec && !s.bss && s.offset != 0 && s.size >= 4 && s.size <= kMaxRelSection &&
            uint64_t{s.offset} + s.size < 0x100000000ull)
            spans.push_back({s.offset, s.offset + s.size});
    return spans;
}

void FindDataCodePointers(const GuestMemory& memory, const std::vector<CodeSpan>& data,
                          const std::vector<CodeSpan>& text, std::vector<uint32_t>& out) {
    if (data.empty() || text.empty()) return;
    constexpr uint32_t kChunk = 1u << 20;
    std::vector<uint8_t> buf;
    for (const CodeSpan& s : data) {
        const uint64_t start64 = (uint64_t{s.start} + 3u) & ~uint64_t{3};
        if (s.end <= start64) continue;
        const uint32_t start = static_cast<uint32_t>(start64);
        const uint32_t total = (s.end - start) & ~3u;
        for (uint32_t base = 0; base < total;) {
            const uint32_t chunk = total - base > kChunk ? kChunk : (total - base);
            if (buf.size() < chunk) buf.resize(chunk);
            memory.Read(start + base, buf.data(), chunk);
            for (uint32_t i = 0; i < chunk; i += 4) {
                const uint32_t ptr = (uint32_t{buf[i]} << 24) | (uint32_t{buf[i + 1]} << 16) |
                                     (uint32_t{buf[i + 2]} << 8) | buf[i + 3];
                if ((ptr & 3u) != 0 || !Inside(text, ptr)) continue;
                uint8_t insnBytes[4];
                memory.Read(ptr, insnBytes, 4);
                const uint32_t insn = (uint32_t{insnBytes[0]} << 24) | (uint32_t{insnBytes[1]} << 16) |
                                      (uint32_t{insnBytes[2]} << 8) | insnBytes[3];
                if (insn == 0 || isa::Decode(insn) == isa::Opcode::Invalid) continue;
                out.push_back(ptr);
            }
            base += chunk;
        }
    }
    SortUnique(out);
}

std::vector<uint32_t> DolFunctionEntries(const GuestMemory& memory, const DolImage& image,
                                         const std::vector<MapSymbol>* map) {
    const std::vector<CodeSpan> text = DolTextSpans(image);
    std::vector<uint32_t> out;
    FindCallTargets(memory, text, out);
    if (Inside(text, image.entry)) out.push_back(image.entry);
    AddMap(map, text, out);
    SortUnique(out);
    return out;
}

std::vector<uint32_t> RelFunctionEntries(const GuestMemory& memory, const RelModule& linked, const RelModule* file,
                                         const std::vector<MapSymbol>* map) {
    const std::vector<CodeSpan> text = RelTextSpans(linked);
    std::vector<uint32_t> out;
    FindCallTargets(memory, text, out);
    for (uint32_t a : {linked.prolog, linked.epilog, linked.unresolved})
        if (!(a & 3) && Inside(text, a)) out.push_back(a);
    for (const CodeSpan& s : text) {
        const uint64_t a = (uint64_t{s.start} + 3u) & ~uint64_t{3};
        if (a < s.end) out.push_back(static_cast<uint32_t>(a));
    }
    if (file) {
        // Relocations against the module's own executable sections: calls and function pointers (vtables, tables).
        for (const RelImport& imp : file->imports) {
            if (imp.module != file->id) continue;
            for (const RelRelocation& r : imp.relocations) {
                if (r.type != kRelAddr32 && r.type != kRelRel24) continue;
                if (r.targetSection >= linked.sections.size() || !linked.sections[r.targetSection].exec) continue;
                const uint32_t a = linked.sections[r.targetSection].offset + r.addend;
                if (!(a & 3) && Inside(text, a)) out.push_back(a);
            }
        }
    }
    AddMap(map, text, out);
    SortUnique(out);
    return out;
}

void ParseSymbolMap(const char* text, size_t size, std::vector<MapSymbol>& out) {
    if (!text || size == 0) return;
    bool headers = false, inText = true;
    std::vector<std::string_view> tok;
    size_t i = 0;
    while (i < size) {
        size_t end = i;
        while (end < size && text[end] != '\n') ++end;
        const std::string_view line(text + i, end - i);
        i = end + 1;
        if (line.find("section layout") != std::string_view::npos) {
            headers = true;
            inText = line.find(".text") != std::string_view::npos || line.find(".init") != std::string_view::npos;
            continue;
        }
        if (headers && !inText) continue;
        tok.clear();
        size_t p = 0;
        while (p < line.size()) {
            while (p < line.size() && (line[p] == ' ' || line[p] == '\t' || line[p] == '\r')) ++p;
            size_t q = p;
            while (q < line.size() && line[q] != ' ' && line[q] != '\t' && line[q] != '\r') ++q;
            if (q > p) tok.push_back(line.substr(p, q - p));
            p = q;
        }
        size_t hex = 0;
        while (hex < tok.size() && hex < 4 && IsHex(tok[hex])) ++hex;
        MapSymbol s;
        size_t name = hex;
        if (hex >= 3) {  // offset size vaddr [align] name
            s.size = Hex(tok[1]);
            s.address = Hex(tok[2]);
            if (hex == 4 && tok[3].size() > 2) name = 3;  // a hex-looking name, no alignment column
        } else if (hex == 2) {
            s.address = Hex(tok[0]);
            s.size = Hex(tok[1]);
        } else if (hex == 1) {
            s.address = Hex(tok[0]);
        } else {
            continue;
        }
        if (s.address == 0) continue;
        if (name < tok.size()) s.name.assign(tok[name].data(), tok[name].size());
        out.push_back(std::move(s));
    }
}

}  // namespace poyo::loader
