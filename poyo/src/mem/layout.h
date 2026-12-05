// Poyo: the host address-space layout around the guest memory window.
//
// One reservation holds everything compiled code addresses relative to its pinned memory-base register `base`:
//
//   [base - 1 GiB, base)                       dispatch table: u32 per guest word, entry for canonical address c at
//                                              base - 1 GiB + c (c word aligned). The value is an offset into the
//                                              code arena; 0 is the arena's compile stub, so an entry nobody wrote
//                                              (an untouched zero page) dispatches to the compiler.
//   [base, base + 1 GiB)                       the guest window: guest address a lives at base + (a & kWindowMask).
//                                              0x80000000/0xC0000000/0x00000000 views fold onto MEM1 at 0, MEM2 at
//                                              0x10000000, the locked cache at 0x20000000. MEM1's 32 MiB repeats four
//                                              times in [0, 0x08000000) by OS-level aliasing of one shared object.
//                                              The MMIO window at 0x0C000000 (kMmioOffset) is backed for the
//                                              embedder. Everything else reads as zero. Neither is ever written by
//                                              plain stores (their store-policy byte sends stores to the slow path).
//   [base + 1 GiB, + 64 KiB)                   read-only mirror of MEM1[0..64 KiB): loads wrapping past 1 GiB
//                                              (LoadGuard / GLoad* with span <= 64 KiB, or misaligned loads at the
//                                              window's end) read the exact wrapped MEM1 bytes without branching;
//                                              writes still fault.
//   [kPolicyOffset, + 256 KiB)                 store policy: u8 per 4 KiB guest page, 0 = a plain RAM store.
//   [kDirtyOffset, + 16 MiB + 64)              dirty map: u8 per 64 guest bytes, set to 1 by every store (rollback
//                                              snapshots consume it).
//   [kCodeMapOffset, + 32 MiB)                 code map: 1 bit per guest word that some compiled region decoded.
//
// All offsets from base fit a signed 32-bit displacement (x86-64 [base + index + disp32]).
#pragma once

#include <cstddef>
#include <cstdint>

namespace poyo::layout {

inline constexpr uint32_t kWindowMask = 0x3FFFFFFFu;
inline constexpr uint64_t kWindowSize = uint64_t{1} << 30;

inline constexpr int64_t kDispatchOffset = -static_cast<int64_t>(kWindowSize);  // table at base + this + c
inline constexpr uint64_t kDispatchSize = kWindowSize;                           // u32 per 4-byte word

inline constexpr uint64_t kGuardSize = 64 * 1024;

inline constexpr uint32_t kPolicyShift = 12;  // 4 KiB pages
inline constexpr int64_t kPolicyOffset = static_cast<int64_t>(kWindowSize + kGuardSize);
inline constexpr uint64_t kPolicySize = kWindowSize >> kPolicyShift;  // 256 KiB

inline constexpr uint32_t kDirtyShift = 6;  // 64-byte blocks
inline constexpr int64_t kDirtyOffset = kPolicyOffset + static_cast<int64_t>(kPolicySize);
inline constexpr uint64_t kDirtySize = (kWindowSize >> kDirtyShift) + 64 * 1024;  // + slack, page rounded

inline constexpr int64_t kCodeMapOffset = kDirtyOffset + static_cast<int64_t>(kDirtySize);
inline constexpr uint64_t kCodeMapSize = kWindowSize / 4 / 8;  // 32 MiB

inline constexpr int64_t kReservationStart = kDispatchOffset;
inline constexpr int64_t kReservationEnd = kCodeMapOffset + static_cast<int64_t>(kCodeMapSize);

static_assert(kReservationEnd < (int64_t{1} << 31), "every table must be reachable with a disp32 from base");
static_assert(kDispatchOffset >= -(int64_t{1} << 31));

// Guest RAM banks (Dolphin's decode for a Wii title; see wiicompiled/runtime/include/guest_memory_map.h).
struct Bank {
    uint32_t windowOffset;  // where the bank's first copy sits in the window
    uint32_t size;          // backed bytes
    uint32_t viewBytes;     // bytes of window the bank's copies fill (MEM1: 4 copies = 128 MiB)
};
inline constexpr Bank kMem1{0x00000000u, 0x02000000u, 0x08000000u};
inline constexpr Bank kMem2{0x10000000u, 0x05000000u, 0x05000000u};  // 64 MiB the game sees + 16 MiB host tail
inline constexpr Bank kLockedCache{0x20000000u, 0x00040000u, 0x00040000u};

// The hardware-register (MMIO) window: guest 0xCC000000-0xCDFFFFFF (GX FIFO 0xCC008000, the legacy devices at
// 0xCC00xxxx / 0xCD006xxx, Hollywood at 0xCD000000 and its 0xCD800000 mirror), the range wiicompiled's lean memory
// backs. Plain memory the embedder owns: guest loads read whatever it put there; guest stores never land in it (its
// pages keep kPolicySlow) but reach the embedder's store handler (Engine::SetStoreHandler). Not RAM: no dirty marks,
// no code, not in snapshots. Pages nobody touches cost nothing.
inline constexpr uint32_t kMmioOffset = 0x0C000000u;
inline constexpr uint32_t kMmioSize = 0x02000000u;

// The window offset of the runtime's return sentinel (jit_abi.h kSentinelPc = guest::kFetchBase + this): the last word
// of the fetchable range (guest_map.h IsFetchable), which no bank backs, so no guest code can live there and a guest
// branch to it is as invalid as one to any unbacked address. Its dispatch-table entry is writable (the runtime points
// it at the sentinel stub); the rest of that unbacked span's table stays read-only zero.
inline constexpr uint32_t kSentinelOffset = 0x1FFFFFFCu;
static_assert(kSentinelOffset + 4 == kLockedCache.windowOffset &&
                  kSentinelOffset >= kMem2.windowOffset + kMem2.viewBytes,
              "the sentinel is the last word of the unbacked span before the locked cache");

// Store-policy byte values (bit flags).
inline constexpr uint8_t kPolicySlow = 0x01;  // not RAM, or watched: the store goes to the slow path
inline constexpr uint8_t kPolicyCode = 0x02;  // the page holds compiled code: the slow path checks the code map

}  // namespace poyo::layout
