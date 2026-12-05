// Poyo: what each part of the guest window is (src/mem/layout.h), as constexpr functions of a window offset.
// Guest address a lives at window offset a & kWindowMask, which already folds the cached (0x80000000), uncached
// (0xC0000000) and physical (0x00000000) views together. What remains are MEM1's four 32 MiB copies in
// [0, 0x08000000): OS-level aliases of the same bytes. The canonical offset of a MEM1 byte is the one in the first
// copy; everything else is its own canonical offset.
#pragma once

#include "mem/layout.h"

#include <cstdint>

namespace poyo::guest {

inline constexpr uint32_t kMem1Copies = layout::kMem1.viewBytes / layout::kMem1.size;  // 4

// A maximal run of the window with one meaning: one MEM1 copy, MEM2, the locked cache, or unbacked space.
struct Span {
    uint32_t start;      // window offset
    uint32_t end;        // exclusive (up to kWindowSize, so it can be 0x40000000)
    uint32_t canonical;  // canonical offset of `start` (== start except in MEM1's copies 1..3)
    bool ram;
    bool mmio = false;   // the MMIO window (layout::kMmioOffset): backed, but not RAM
};

constexpr Span SpanAt(uint32_t offset) noexcept {
    const uint32_t o = offset & layout::kWindowMask;
    if (o < layout::kMem1.viewBytes) {
        const uint32_t copy = o & ~(layout::kMem1.size - 1);
        return {copy, copy + layout::kMem1.size, 0u, true};  // every copy starts at canonical offset 0
    }
    if (o < layout::kMmioOffset) return {layout::kMem1.viewBytes, layout::kMmioOffset, 0, false};
    if (o < layout::kMmioOffset + layout::kMmioSize)
        return {layout::kMmioOffset, layout::kMmioOffset + layout::kMmioSize, layout::kMmioOffset, false, true};
    if (o < layout::kMem2.windowOffset)
        return {layout::kMmioOffset + layout::kMmioSize, layout::kMem2.windowOffset, 0, false};
    if (o < layout::kMem2.windowOffset + layout::kMem2.viewBytes)
        return {layout::kMem2.windowOffset, layout::kMem2.windowOffset + layout::kMem2.viewBytes,
                layout::kMem2.windowOffset, true};
    if (o < layout::kLockedCache.windowOffset)
        return {layout::kMem2.windowOffset + layout::kMem2.viewBytes, layout::kLockedCache.windowOffset, 0, false};
    if (o < layout::kLockedCache.windowOffset + layout::kLockedCache.viewBytes)
        return {layout::kLockedCache.windowOffset, layout::kLockedCache.windowOffset + layout::kLockedCache.viewBytes,
                layout::kLockedCache.windowOffset, true};
    return {layout::kLockedCache.windowOffset + layout::kLockedCache.viewBytes, static_cast<uint32_t>(layout::kWindowSize),
            0, false};
}

// The canonical window offset of guest address (or window offset) `address`.
constexpr uint32_t Canonical(uint32_t address) noexcept {
    const uint32_t o = address & layout::kWindowMask;
    return o < layout::kMem1.viewBytes ? (o & (layout::kMem1.size - 1)) : o;
}

constexpr bool IsRam(uint32_t address) noexcept { return SpanAt(address).ram; }

// Instruction fetch (DESIGN.md "Instruction fetch only from 0x80000000-0x9FFFFFFF"): Dolphin's boot maps only
// IBAT0 = 0x80000000 and IBAT4 = 0x90000000 (256 MiB each); a fetch anywhere else takes an ISI there. Poyo makes it
// an Invalid exit at that pc in every mode. Regions are keyed by canonical pc but compute absolute pcs (LR, branch
// targets, exit pcs) from the pc they were built for, so admitting one view only is what makes a region unique per
// key. For a fetchable pc, pc ^ kFetchBase is its window offset (the dispatch-table index).
inline constexpr uint32_t kFetchBase = 0x80000000u;
inline constexpr uint32_t kFetchSize = 0x20000000u;
constexpr bool IsFetchable(uint32_t pc) noexcept { return (pc ^ kFetchBase) < kFetchSize; }
constexpr bool IsMmio(uint32_t address) noexcept {
    return (address & layout::kWindowMask) - layout::kMmioOffset < layout::kMmioSize;
}

// Every window offset holding the same byte as `address` (MEM1: its four copies, canonical first; else itself).
template <typename F>
constexpr void ForEachAlias(uint32_t address, F&& f) {
    const uint32_t c = Canonical(address);
    if (c < layout::kMem1.size) {
        for (uint32_t copy = 0; copy < kMem1Copies; ++copy) f(c + copy * layout::kMem1.size);
    } else {
        f(c);
    }
}

// Splits the guest range [address, address + size) (wrapping at the end of the 32-bit space / the window) into Spans
// clipped to the range: f(windowOffset, bytes, canonicalOffset, ram).
template <typename F>
constexpr void ForEachSpan(uint32_t address, uint64_t size, F&& f) {
    uint32_t o = address & layout::kWindowMask;
    while (size != 0) {
        const Span s = SpanAt(o);
        const uint64_t room = uint64_t{s.end} - o;
        const uint32_t bytes = static_cast<uint32_t>(size < room ? size : room);
        f(o, bytes, s.ram ? s.canonical + (o - s.start) : o, s.ram);
        size -= bytes;
        o = (o + bytes) & layout::kWindowMask;
    }
}

static_assert(Canonical(0x8348B5C8u) == 0x0148B5C8u, "MEM1's copies repeat it every 32 MiB");
static_assert(Canonical(0xC7F00000u) == 0x01F00000u, "the uncached view reaches MEM1's last copy's tail");
static_assert(Canonical(0x90001234u) == 0x10001234u && Canonical(0xE0000040u) == 0x20000040u);
static_assert(IsMmio(0xCC008000u) && IsMmio(0xCD800000u) && IsMmio(0xCDFFFFFFu) && !IsMmio(0xCE000000u) &&
              !IsMmio(0xCBFFFFFFu) && !IsRam(0xCC008000u) && SpanAt(0xCD000000u).mmio);
static_assert(IsFetchable(0x80000000u) && IsFetchable(0x9FFFFFFFu) && !IsFetchable(0xA0000000u) &&
              !IsFetchable(0x7FFFFFFCu) && !IsFetchable(0x00000000u) && !IsFetchable(0xC0000000u));
static_assert(IsFetchable(kFetchBase + layout::kSentinelOffset) && !IsRam(layout::kSentinelOffset));
static_assert(IsRam(0x80000000u) && IsRam(0x87FFFFFFu) && !IsRam(0x88000000u) && IsRam(0x94FFFFFFu) &&
              !IsRam(0x95000000u) && IsRam(0xE003FFFFu) && !IsRam(0xE0040000u) && !IsRam(0xFFFFFFFFu));

}  // namespace poyo::guest
