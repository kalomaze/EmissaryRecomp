// Poyo loader: DOL images (loader.h).
#include "loader/loader.h"

#include "base/base.h"
#include "mem/guest_memory.h"
#include "mem/layout.h"
#include "poyo/engine.h"

#include <vector>

namespace poyo::loader {
namespace {

constexpr uint32_t kHeaderSize = 0x100;
constexpr uint32_t kMaxSection = layout::kMem2.size;  // larger than any bank

bool Fail(std::string* error, const char* text) {
    if (error) *error = text;
    return false;
}

}  // namespace

bool ParseDol(const uint8_t* data, size_t size, DolImage& out, std::string* error) noexcept {
    out = DolImage{};
    if (!data || size < kHeaderSize) return Fail(error, "dol: shorter than its header");
    for (uint32_t i = 0; i < 18; ++i) {
        const uint32_t off = ReadBe32(data + 4 * i), addr = ReadBe32(data + 0x48 + 4 * i),
                       len = ReadBe32(data + 0x90 + 4 * i);
        if (len == 0) continue;
        if (off < kHeaderSize || len > kMaxSection || uint64_t{off} + len > size)
            return Fail(error, "dol: a section lies outside the file");
        if (uint64_t{addr} + len >= 0x100000000ull) return Fail(error, "dol: a section wraps the address space");
        DolSection s;
        s.fileOffset = off;
        s.address = addr;
        s.size = len;
        s.text = i < 7;
        s.index = static_cast<uint8_t>(i);
        out.sections.push_back(s);
    }
    out.bssAddress = ReadBe32(data + 0xD8);
    out.bssSize = ReadBe32(data + 0xDC);
    out.entry = ReadBe32(data + 0xE0);
    if (out.bssSize > kMaxSection || uint64_t{out.bssAddress} + out.bssSize >= 0x100000000ull)
        return Fail(error, "dol: bad bss");
    if (out.sections.empty()) return Fail(error, "dol: no sections");
    if (out.entry & 3) return Fail(error, "dol: unaligned entry point");
    return true;
}

void LoadDol(Engine& engine, const uint8_t* data, const DolImage& image) noexcept {
    if (image.bssSize) {
        static const uint8_t kZero[4096] = {};
        for (uint32_t done = 0; done < image.bssSize;) {
            const uint32_t n = image.bssSize - done < sizeof kZero ? image.bssSize - done : sizeof kZero;
            engine.WriteDeferred(image.bssAddress + done, kZero, n);
            done += n;
        }
        engine.InvalidateRange(image.bssAddress, image.bssSize);
    }
    for (const DolSection& s : image.sections) engine.Write(s.address, data + s.fileOffset, s.size);
}

std::vector<CodeSpan> DolTextSpans(const DolImage& image) {
    std::vector<CodeSpan> spans;
    for (const DolSection& s : image.sections)
        if (s.text) spans.push_back({s.address, s.address + s.size});
    return spans;
}

std::vector<CodeSpan> DolDataSpans(const DolImage& image) {
    std::vector<CodeSpan> spans;
    for (const DolSection& s : image.sections)
        if (!s.text && s.size >= 4) spans.push_back({s.address, s.address + s.size});
    return spans;
}

}  // namespace poyo::loader
