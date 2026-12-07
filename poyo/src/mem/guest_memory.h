// Poyo: the real guest memory: one host reservation laid out as src/mem/layout.h says, with
//   - MEM1 (32 MiB) as ONE shared memory object mapped at window offsets 0, 32, 64 and 96 MiB (true OS aliases: a
//     store through any copy is visible through all),
//   - MEM2 (80 MiB) at 0x10000000 and the locked cache (256 KiB) at 0x20000000 as private memory,
//   - the MMIO window (32 MiB at 0x0C000000, layout::kMmioOffset) as private memory the embedder writes (MmioHost);
//     guest stores never land there (kPolicySlow: they go to the runtime's slow path, then the store handler),
//   - every other window byte reading as zero and faulting on a write (its store-policy byte is kPolicySlow, so plain
//     stores never reach it),
//   - the dispatch table readable everywhere (zero = compile stub): writable over the three banks' window ranges and
//     over the granule holding layout::kSentinelOffset (the entry of the runtime's sentinel pc 0x9FFFFFFC),
//     read-only zero elsewhere,
//   - a no-access guard after the window, then the store-policy, dirty and code maps.
// The dirty map's MEM1 part is itself four aliases of one 512 KiB object, so a store through a MEM1 copy marks the
// canonical dirty byte: snapshots scan MEM1's 32 MiB once and compiled code still marks `dirty[(a & mask) >> 6]`.
//
// Mirror rules for the runtime (MEM1's copies 1..3, i.e. guest 0x82000000-0x87FFFFFF and their 0xC0/0x00 views):
//   - bytes and dirty marks: shared by the OS mappings, nothing to do;
//   - store policy: one byte per window page, NOT aliased (8 KiB per copy cannot be mapped at 16 KiB pages), so
//     SetPolicy / ClearPolicy update every copy of a MEM1 page;
//   - code map: indexed by canonical offset only (MarkCode / TestCode / ClearCode canonicalize);
//   - dispatch table: indexed by raw window offset (compiled code cannot canonicalize for free); code compiled for a
//     mirror address has its own entries, and invalidating a MEM1 byte must clear every alias's entry
//     (guest::ForEachAlias).
// No global state: two GuestMemory instances are independent.
#pragma once

#include "mem/bus.h"
#include "mem/guest_map.h"
#include "mem/layout.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace poyo {

namespace vm {
class Reservation;
}

class GuestMemory {
public:
    struct Options {
        // Tests: pretend the host maps at this granularity (e.g. 16 KiB or 64 KiB) so a layout that only works with
        // 4 KiB pages fails here even on a 4 KiB host. 0 = the host's own granularity.
        uint64_t simulatedGranule = 0;
    };

    // Null (and *error set, when error is non-null) if the OS refuses any part of the layout.
    static std::unique_ptr<GuestMemory> Create(const Options& options, std::string* error = nullptr) noexcept;
    static std::unique_ptr<GuestMemory> Create(std::string* error = nullptr) noexcept { return Create(Options{}, error); }
    ~GuestMemory();
    GuestMemory(const GuestMemory&) = delete;
    GuestMemory& operator=(const GuestMemory&) = delete;

    // The layout base: guest address a lives at base() + (a & layout::kWindowMask).
    uint8_t* base() const noexcept { return base_; }
    // A Bus over this memory. slowStore = SlowStoreRaw (performs RAM stores with dirty marks, drops the rest),
    // invalidate = no-op, timebase = 0, user = this. The runtime replaces the hooks with its own.
    Bus MakeBus() const noexcept;
    // A slow-path store with no policy: copies the RAM part of the bytes (marking dirty), drops the rest.
    // `user` is the GuestMemory. The runtime's slow path calls it after its invalidation work.
    static void SlowStoreRaw(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept;

    // ---- Store policy: one byte per 4 KiB window page. Every page touching [address, address + size) gets `flags`
    // ORed in (Set) or cleared (Clear). Pages outside RAM keep kPolicySlow whatever is cleared. MEM1 pages are
    // updated in all four copies.
    void SetPolicy(uint32_t address, uint32_t size, uint8_t flags) noexcept;
    void ClearPolicy(uint32_t address, uint32_t size, uint8_t flags) noexcept;
    uint8_t Policy(uint32_t address) const noexcept { return PolicyMap()[(address & layout::kWindowMask) >> layout::kPolicyShift]; }
    // Whether any page touching the range has any of `flags` (e.g. kPolicyCode before a host write).
    bool AnyPolicy(uint32_t address, uint32_t size, uint8_t flags) const noexcept;

    // ---- Code map: one bit per guest word (bit w & 7 of byte w >> 3, w = canonical offset >> 2), set for every word
    // a compiled region decoded. Every word touching [address, address + size) is affected / tested.
    void MarkCode(uint32_t address, uint32_t size) noexcept;
    void ClearCode(uint32_t address, uint32_t size) noexcept;
    bool TestCode(uint32_t address, uint32_t size) const noexcept;

    // ---- Host-side access (DMA, HLE, loaders). Write / Fill copy the bytes that land in RAM, mark their 64-byte
    // blocks dirty, drop bytes outside RAM, and return the number of bytes stored. They do NOT check the store
    // policy or invalidate compiled code: callers test AnyPolicy(..., kPolicyCode) and invalidate.
    uint32_t Write(uint32_t address, const void* src, uint32_t size) noexcept;
    uint32_t Fill(uint32_t address, uint8_t value, uint32_t size) noexcept;
    // Reads guest bytes (zero outside RAM and the MMIO window). Never faults.
    void Read(uint32_t address, void* dst, uint32_t size) const noexcept;
    // The MMIO window's backing byte for guest address `address` (any view: 0xCC.., 0x8C.., 0x0C..), null outside the
    // window. What guest loads there read: the embedder keeps register values here (big-endian, as the guest sees
    // them). Write tracking does not apply (no dirty marks, never code).
    uint8_t* MmioHost(uint32_t address) const noexcept;

    // ---- Tables (layout.h). Dispatch entry of guest address a: at window offset (a & kWindowMask & ~3).
    uint32_t* DispatchEntry(uint32_t address) const noexcept {
        return reinterpret_cast<uint32_t*>(base_ + layout::kDispatchOffset + (address & layout::kWindowMask & ~3u));
    }
    uint8_t* PolicyMap() const noexcept { return base_ + layout::kPolicyOffset; }
    uint8_t* DirtyMap() const noexcept { return base_ + layout::kDirtyOffset; }
    uint8_t* CodeMap() const noexcept { return base_ + layout::kCodeMapOffset; }

    // Host page size (queried, never assumed) and the mapping granularity the layout must be aligned to.
    static size_t PageSize() noexcept;
    static size_t MapGranularity() noexcept;
    // The granule this instance was built with (max of the host's and Options::simulatedGranule).
    uint64_t granule() const noexcept { return granule_; }

private:
    GuestMemory() noexcept;
    bool Build(const Options& options, std::string* error) noexcept;
    void UpdatePolicy(uint32_t address, uint32_t size, uint8_t orBits, uint8_t clearBits) noexcept;
    void UpdateCode(uint32_t address, uint32_t size, bool set) noexcept;

    std::unique_ptr<vm::Reservation> reservation_;
    uint8_t* base_ = nullptr;
    uint64_t granule_ = 0;
};

// The bytes of the dirty map that cover MEM1's first copy (aliased under the other three).
inline constexpr uint32_t kDirtyMem1Bytes = layout::kMem1.size >> layout::kDirtyShift;  // 512 KiB

}  // namespace poyo
