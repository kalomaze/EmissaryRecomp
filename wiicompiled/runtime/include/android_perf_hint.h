// android_perf_hint.h - Android's performance hints for the game's thread (src/android_perf_hint.cpp).
#pragma once

#include <cstdint>

namespace AndroidPerfHint {
// From the game's thread, once per presented frame: how long the frame's work took and the frame's budget (both in
// nanoseconds). The first call opens the session for the calling thread. A no-op where hints are unavailable or off.
void ReportFrame(int64_t workNs, int64_t targetNs);
}  // namespace AndroidPerfHint
