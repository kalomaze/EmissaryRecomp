// Poyo runtime: GQR specialization bookkeeping (gqr.cpp). Regions compile their quantized loads / stores against
// the GQR values the runtime assumes (ir/gqr_specialize.h); the runtime drops a region when a GQR it assumed changes
// (jit_abi.h "GQR table" for the compiled side). Assumptions follow the State that last entered compiled code or
// wrote a GQR; a GQR that changes too often (or that two concurrently running activations disagree on) becomes
// dynamic: new regions no longer specialize on it.
#pragma once

#include "poyo/engine.h"

#include <atomic>
#include <cstdint>

namespace poyo::rt {

// Value changes of one GQR after which it is dynamic for good. A boot writes each GQR a handful of times (zeroed, then
// set; Brawl's OS and game init: ~37 static mtspr sites, most of them once); the game-time writers (GQR5 / GQR6 around
// 0x8025D034) either keep one value or flip per call. Every change costs one recompile of the regions that assumed the
// old value, so 8 bounds a flipping GQR's total cost at 8 rounds of recompiles while leaving room for staged setup.
inline constexpr uint32_t kGqrThrashLimit = 8;

// Under Runtime::mutex_.
struct GqrTracker {
    uint32_t value[8] = {};      // assumed value of each known, non-dynamic GQR (mirrored in the GQR table)
    uint8_t known = 0;           // bit n: value[n] was seen in a State
    uint8_t dynamic = 0;         // bit n: never assumed again
    uint32_t changes[8] = {};
    uint32_t sdaValue[2] = {};   // assumed value of r2 (0) / r13 (1) (mirrored in the SDA table)
    uint8_t sdaKnown = 0;
    uint8_t sdaDynamic = 0;
    uint32_t sdaChanges[2] = {};
    uint64_t invalidations = 0;  // regions dropped because a GQR / SDA base they assumed changed
    uint64_t specialized = 0;    // regions compiled / installed with at least one assumption
};

struct GqrStats {
    uint8_t known = 0;
    uint8_t dynamic = 0;
    uint32_t value[8] = {};
    uint32_t changes[8] = {};
    uint8_t sdaKnown = 0;
    uint8_t sdaDynamic = 0;
    uint32_t sdaValue[2] = {};
    uint32_t sdaChanges[2] = {};
    uint64_t invalidations = 0;
    uint64_t specialized = 0;
};

// For tests and telemetry; `engine` must come from Engine::Create.
GqrStats GetGqrStats(const Engine& engine) noexcept;

}  // namespace poyo::rt
