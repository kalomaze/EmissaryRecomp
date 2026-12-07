// Poyo: how everything that is not compiled code (the reference interpreter, the IR interpreter, runtime helpers)
// touches guest memory. Compiled code inlines exactly the same rules (src/mem/layout.h): mask, store-policy test,
// big-endian access, dirty mark.
#pragma once

#include "base/base.h"
#include "mem/layout.h"

#include <cstdint>
#include <cstring>

namespace poyo {

struct Bus {
    uint8_t* base = nullptr;  // layout base: guest address a lives at base + (a & layout::kWindowMask)
    // A store whose policy byte is nonzero (not RAM, watched, or a page holding compiled code). It performs the store
    // (or drops it for read-only / unmapped space) and any invalidation. `bytes` are big-endian guest order.
    void (*slowStore)(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept = nullptr;
    // icbi / dcbst / dcbf / dcbi: invalidate compiled code in [address & ~31, +32).
    void (*invalidate)(void* user, uint32_t address, uint32_t size) noexcept = nullptr;
    // mftb: the time base (the embedder's deterministic clock).
    uint64_t (*timebase)(void* user) noexcept = nullptr;
    // Locked-cache DMA store into guest RAM (LC -> RAM): notify the embedder after the bytes land.
    void (*dmaWrite)(void* user, uint32_t address, uint32_t size) noexcept = nullptr;
    // mfspr / mtspr of the SPRs the embedder owns (DEC, and the time base writes TBL_W / TBU_W): read returns false
    // to fall back to State::spr. Null: as stored.
    bool (*sprRead)(void* user, uint32_t spr, uint32_t* value) noexcept = nullptr;
    void (*sprWrite)(void* user, uint32_t spr, uint32_t value) noexcept = nullptr;
    void* user = nullptr;

    uint8_t* Host(uint32_t address) const noexcept { return base + (address & layout::kWindowMask); }
    uint8_t* Policy() const noexcept { return base + layout::kPolicyOffset; }
    uint8_t* Dirty() const noexcept { return base + layout::kDirtyOffset; }
};

// Big-endian loads.
POYO_FORCE_INLINE uint8_t BusRead8(const Bus& bus, uint32_t a) noexcept { return *bus.Host(a); }
POYO_FORCE_INLINE uint16_t BusRead16(const Bus& bus, uint32_t a) noexcept {
    uint16_t v;
    std::memcpy(&v, bus.Host(a), 2);
    return Bswap16(v);
}
POYO_FORCE_INLINE uint32_t BusRead32(const Bus& bus, uint32_t a) noexcept {
    uint32_t v;
    std::memcpy(&v, bus.Host(a), 4);
    return Bswap32(v);
}
POYO_FORCE_INLINE uint64_t BusRead64(const Bus& bus, uint32_t a) noexcept {
    uint64_t v;
    std::memcpy(&v, bus.Host(a), 8);
    return Bswap64(v);
}

// A store of `size` (1..32) big-endian bytes: the slow path when either end's page has a policy byte, else the bytes
// and the dirty marks of every 64-byte block they touch.
POYO_FORCE_INLINE void BusWriteBytes(const Bus& bus, uint32_t a, const uint8_t* bytes, uint32_t size) noexcept {
    if (POYO_UNLIKELY(size == 0)) return;
    if (POYO_UNLIKELY(size > 32)) {
        if (bus.slowStore) bus.slowStore(bus.user, a, bytes, size);
        return;
    }
    const uint32_t first = a & layout::kWindowMask;
    const uint32_t last = (a + size - 1) & layout::kWindowMask;
    const uint8_t* policy = bus.Policy();
    // Relaxed atomic loads: the runtime changes policy bytes (kPolicyCode) while other threads store.
    if (POYO_UNLIKELY(__atomic_load_n(&policy[first >> layout::kPolicyShift], __ATOMIC_RELAXED) |
                      __atomic_load_n(&policy[last >> layout::kPolicyShift], __ATOMIC_RELAXED)) ||
        POYO_UNLIKELY(last < first)) {
        if (bus.slowStore) bus.slowStore(bus.user, a, bytes, size);
        return;
    }
    std::memcpy(bus.base + first, bytes, size);
    uint8_t* dirty = bus.Dirty();
    dirty[first >> layout::kDirtyShift] = 1;
    dirty[last >> layout::kDirtyShift] = 1;
}
POYO_FORCE_INLINE void BusWrite8(const Bus& bus, uint32_t a, uint8_t v) noexcept { BusWriteBytes(bus, a, &v, 1); }
POYO_FORCE_INLINE void BusWrite16(const Bus& bus, uint32_t a, uint16_t v) noexcept {
    const uint16_t be = Bswap16(v);
    BusWriteBytes(bus, a, reinterpret_cast<const uint8_t*>(&be), 2);
}
POYO_FORCE_INLINE void BusWrite32(const Bus& bus, uint32_t a, uint32_t v) noexcept {
    const uint32_t be = Bswap32(v);
    BusWriteBytes(bus, a, reinterpret_cast<const uint8_t*>(&be), 4);
}
POYO_FORCE_INLINE void BusWrite64(const Bus& bus, uint32_t a, uint64_t v) noexcept {
    const uint64_t be = Bswap64(v);
    BusWriteBytes(bus, a, reinterpret_cast<const uint8_t*>(&be), 8);
}

}  // namespace poyo
