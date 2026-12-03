// android_perf_hint.cpp - Android's performance hints (ADPF) for the game's thread.
//
// Phones raise a CPU's clock from how busy it was a little while ago, so a frame that suddenly needs more (a rollback's
// re-runs: a load and several frames of game code at once) runs at the clock of the light frames before it and is
// shown late. A hint session tells the kernel how long each frame's work took against the frame's budget, and it
// raises the clock (or moves the thread to a faster core) from the first heavy frame instead of a few frames later.
//
// Each presented frame reports the game thread's work: from the end of the previous present to the start of this one's
// pacing, less the time the deterministic clock slept inside it (det_clock.cpp, the online match's pacing). API 33
// (Android 13): looked up at run time, as the app runs from API 30. BRAWL_PERF_HINT=0: no session; =log: also log the
// reported work every 600 frames.
#if defined(__ANDROID__)

#include "android_perf_hint.h"

#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace AndroidPerfHint {
namespace {
struct Api {
    using GetManager = void* (*)();
    using CreateSession = void* (*)(void* manager, const int32_t* tids, size_t count, int64_t targetNs);
    using ReportActual = int (*)(void* session, int64_t actualNs);
    using UpdateTarget = int (*)(void* session, int64_t targetNs);
    GetManager getManager = nullptr;
    CreateSession createSession = nullptr;
    ReportActual reportActual = nullptr;
    UpdateTarget updateTarget = nullptr;
};

void* g_session = nullptr;
Api g_api;
bool g_tried = false;
int64_t g_targetNs = 0;

bool Open(int64_t targetNs) {
    g_tried = true;
    if (const char* env = std::getenv("BRAWL_PERF_HINT"); env && std::strcmp(env, "0") == 0) return false;
    void* lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return false;
    g_api.getManager = reinterpret_cast<Api::GetManager>(dlsym(lib, "APerformanceHint_getManager"));
    g_api.createSession = reinterpret_cast<Api::CreateSession>(dlsym(lib, "APerformanceHint_createSession"));
    g_api.reportActual = reinterpret_cast<Api::ReportActual>(dlsym(lib, "APerformanceHint_reportActualWorkDuration"));
    g_api.updateTarget = reinterpret_cast<Api::UpdateTarget>(dlsym(lib, "APerformanceHint_updateTargetWorkDuration"));
    if (!g_api.getManager || !g_api.createSession || !g_api.reportActual || !g_api.updateTarget) {
        std::fprintf(stderr, "[perf-hint] no performance hint API (Android 13+)\n");
        return false;
    }
    void* manager = g_api.getManager();
    if (!manager) return false;
    const int32_t tid = static_cast<int32_t>(gettid());
    g_session = g_api.createSession(manager, &tid, 1, targetNs);
    if (!g_session) {
        std::fprintf(stderr, "[perf-hint] the device refused a hint session\n");
        return false;
    }
    g_targetNs = targetNs;
    std::fprintf(stderr, "[perf-hint] session for the game thread (tid %d), target %.2f ms\n", tid, targetNs / 1e6);
    return true;
}
}  // namespace

void ReportFrame(int64_t workNs, int64_t targetNs) {
    if (!g_tried && !Open(targetNs)) return;
    if (!g_session || workNs <= 0) return;
    if (targetNs > 0 && targetNs != g_targetNs) {
        g_api.updateTarget(g_session, targetNs);
        g_targetNs = targetNs;
    }
    g_api.reportActual(g_session, workNs);
    // BRAWL_PERF_HINT=log: every 600 frames, what was reported (the average and the largest), to check the measure.
    static const bool log = [] { const char* env = std::getenv("BRAWL_PERF_HINT"); return env && std::strcmp(env, "log") == 0; }();
    if (!log) return;
    static int64_t sum = 0, most = 0;
    static int frames = 0;
    sum += workNs;
    most = workNs > most ? workNs : most;
    if (++frames == 600) {
        std::fprintf(stderr, "[perf-hint] 600 frames: work avg %.2f ms, max %.2f ms\n", sum / 600 / 1e6, most / 1e6);
        sum = most = 0;
        frames = 0;
    }
}
}  // namespace AndroidPerfHint

#endif
