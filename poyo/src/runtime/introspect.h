// Poyo runtime: counters of an Engine, for tests, benchmarks and telemetry (not part of the embedding API).
#pragma once

#include "poyo/engine.h"

#include <cstdint>
#include <string>

namespace poyo::rt {

struct EngineStats {
    bool native = false;          // compiling to host code (false: IR-interpreter mode)
    uint64_t nativeRegions = 0;   // regions compiled to host code
    uint64_t irRegions = 0;       // regions built for the IR interpreter (IR mode, or native mode's stand-ins)
    uint64_t invalidated = 0;     // regions dropped (writes, InvalidateRange, Flush, reclaims)
    uint64_t reclaims = 0;        // code memory reclaimed (Flush, full arena)
    uint64_t irFallbacks = 0;     // native mode: regions run in the IR interpreter (full arena, backend refusal)
    uint64_t shrinks = 0;         // compiles retried with a smaller region
    uint64_t worldStops = 0;       // reclaims while activations were alive (all brought to a C++ boundary first)
    uint64_t framesRewritten = 0;  // suspended frames redirected to the stale-return stub by them
    uint64_t lastWorldStopNs = 0;  // pause of the last one (waiting for the activations + walking + resetting)
    uint64_t maxWorldStopNs = 0;
};

// `engine` must come from Engine::Create.
EngineStats GetEngineStats(const Engine& engine) noexcept;

}  // namespace poyo::rt
