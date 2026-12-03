#include <vector>
#include "guest_code_patch.h"
#include "guest_thread_guard.h"
#include "hle/gecko.h"
#include "save_states.h"
#include "frame_input.h"
#include "brawl_online_core.h"
#include "det_hash.h"
#include "timebase_contract.h"
#include "det_clock.h"
#include "display_refresh.h"
#include "hle_stubs.h"
#include "runtime_config.h"
#include "dvd_root.h"
#include "memory.h"
#include "abi_bridge.h"
#include "guest_interrupt_context.h"
#include "ppc_runtime.h"
#include "aurora_events.h"
#include "settings_overlay.h"
#include "fiber_manager.h"
#include "platform/host_platform.h"
#include "runtime_log.h"
#include "ppc_interpreter.h"
#if defined(__ANDROID__)
#include "android_perf_hint.h"
#endif

#include <dolphin/gx/GXAurora.h>
#include <dolphin/vi.h>
#include <aurora/gfx.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <string>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <unordered_map>
#include <thread>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dwmapi.h>
#elif !defined(__SWITCH__)
#include <sys/resource.h>
#endif
#if defined(__APPLE__)
#include "display_timing_macos.h"
#endif

#include <aurora/aurora.h>

// Forward declaration for OSWakeupThread - used to wake threads on VI retrace queue
extern "C" void OSWakeupThread_HLE(CpuContext* ctx);

// Forward declaration for OSSleepThread - used by VIWaitForRetrace HLE
extern "C" void OSSleepThread_HLE(CpuContext* cpu);
extern "C" int g_gxFrameCount;
extern "C" int32_t OS__DisableInterrupts_HLE();
extern "C" int32_t OS__RestoreInterrupts_HLE(int32_t level);

// Aurora frame cycle tracking - needs external linkage for the GX HLE
// (declared in gx_internal.h, consumed by gx_frame.cpp). We need to call
// aurora_begin_frame() before GX commands and aurora_end_frame() after.
std::atomic_bool g_auroraFrameActive{false};
std::atomic_bool g_auroraFrameHadWork{false};

int32_t SpmDumpTarget();  // gx_vertex.cpp: drawdump.txt's frame

namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kGuestGxRenderModeCopyBytes = 0x39;

bool ReadGuestRenderModeObj(uint32_t guestPtr, GXRenderModeObj& out) {
    if (guestPtr == 0 || !Memory::Contains(guestPtr, kGuestGxRenderModeCopyBytes)) {
        return false;
    }

    try {
        out.viTVmode = static_cast<VITVMode>(Memory::Read32(guestPtr + 0x00));
        out.fbWidth = Memory::Read16(guestPtr + 0x04);
        out.efbHeight = Memory::Read16(guestPtr + 0x06);
        out.xfbHeight = Memory::Read16(guestPtr + 0x08);
        out.viXOrigin = Memory::Read16(guestPtr + 0x0a);
        out.viYOrigin = Memory::Read16(guestPtr + 0x0c);
        out.viWidth = Memory::Read16(guestPtr + 0x0e);
        out.viHeight = Memory::Read16(guestPtr + 0x10);
        out.xFBmode = static_cast<VIXFBMode>(Memory::Read32(guestPtr + 0x14));
        out.field_rendering = Memory::Read8(guestPtr + 0x18);
        out.aa = Memory::Read8(guestPtr + 0x19);

        for (size_t i = 0; i < 12; ++i) {
            out.sample_pattern[i][0] = Memory::Read8(guestPtr + 0x1a + static_cast<uint32_t>(i * 2));
            out.sample_pattern[i][1] = Memory::Read8(guestPtr + 0x1a + static_cast<uint32_t>(i * 2) + 1);
        }
        for (size_t i = 0; i < 7; ++i) {
            out.vfilter[i] = Memory::Read8(guestPtr + 0x32 + static_cast<uint32_t>(i));
        }
    } catch (const Memory::AccessViolation&) {
        return false;
    }

    return true;
}

struct ViState {
    bool initialized = false;
    uint32_t tvFormat = 0; // VIGetTvFormat returns VI_NTSC before VIInit
    uint32_t nextFrameBuffer = 0;
    uint32_t currentFrameBuffer = 0;
    uint32_t retraceCount = 0;
    bool black = false;
    uint32_t preRetraceCallback = 0;
    uint32_t postRetraceCallback = 0;
    uint32_t renderWidth = 640;
    uint32_t renderHeight = 480;
    uint32_t viXOrigin = 0;
    uint32_t viYOrigin = 0;
    uint32_t xfbWidth = 640;
    uint32_t xfbHeight = 480;
    bool fieldOdd = false;
    Clock::time_point lastRetrace = Clock::now();
    std::chrono::microseconds retraceInterval{16666us}; // ~60 Hz
    // Deterministic mode: the virtual tick of the last retrace (see det_clock.h); lastRetrace above
    // keeps real time for presentation only.
    uint64_t detLastRetraceTicks = 0;
    bool hasValidXfb = false; // True once we've received at least one GXCopyDisp
    uint32_t readyXfb = 0;    // XFB address from the most recent GXCopyDisp

    // VIConfigure/VISetNextFrameBuffer/VISetBlack only write pending values below; VIFlush arms them but
    // the commit happens at the next retrace, matching real VI hardware. A VIFlush called from a
    // pre-retrace callback therefore misses the imminent field and lands one field late.

    // Pending values (written by VISetNextFrameBuffer, VISetBlack, VIConfigure)
    uint32_t pendingNextFrameBuffer = 0;
    bool pendingBlack = false;
    // Matches the active-state default (NTSC before VIInit) and the pending
    // 16666us interval below; a flush before any VIConfigure must not commit
    // PAL timing onto an NTSC-interval state.
    uint32_t pendingTvFormat = 0;
    uint32_t pendingRenderWidth = 640;
    uint32_t pendingRenderHeight = 480;
    uint32_t pendingViXOrigin = 0;
    uint32_t pendingViYOrigin = 0;
    uint32_t pendingXfbWidth = 640;
    uint32_t pendingXfbHeight = 480;
    std::chrono::microseconds pendingRetraceInterval{16666us};
    // V-Sync: the interval the display lock wants for the next retrace (0 = the game's own interval).
    std::chrono::nanoseconds lockedInterval{0};
    
    // Set by VIFlush(); cleared after commit in AdvanceRetrace
    bool flushArmed = false;
};

// Guest-thread state (guest_thread_guard.h): the VI HLE, retrace pumping and Aurora's frame-wait callback all run on
// the guest CPU's thread. ~35 lock/unlock pairs a frame in P+ Training as a mutex.
GuestThreadGuard g_viGuard{"g_viGuard"};
ViState g_vi;


// Guest-side state addresses used by the SDK's VI globals.
constexpr uint32_t kViInitializedFlagAddr   = 0x805a07a0;  // IsInitialized (NSMBW)
constexpr uint32_t kViTvFormatAddr          = 0x805a0810;  // CurrTvMode (NSMBW)
constexpr uint32_t kViRenderWidthAddr       = 0x804de644;  // HorVer.DispSizeX (NSMBW)
constexpr uint32_t kViRenderHeightAddr      = 0x804de646;  // HorVer.DispSizeY (NSMBW)
constexpr uint32_t kViXfbWidthAddr          = 0x804de652;  // HorVer.FBSizeX (NSMBW)
constexpr uint32_t kViXfbHeightAddr         = 0x804de65c;  // HorVer+0x1C (PanSizeY) (NSMBW)
constexpr uint32_t kViRetraceCountAddr      = 0x805a084c;  // retraceCount (NSMBW); // matches VIWaitForRetrace/handler
constexpr uint32_t kViTimingGuardAddr       = 0x805a07ac;  // IsInitialized+0xC = __VIDimming_All_Clear in NSMBW (offset-matched; MKW name unverified)
constexpr uint32_t kViPreRetraceCallback    = 0x805a0820;  // PreCB (NSMBW)
constexpr uint32_t kViPostRetraceCallback   = 0x805a081c;  // PostCB (NSMBW)
constexpr uint32_t kViNextFrameBufferAddr   = 0x805a0808;  // CurrBufAddr in the SDK layout (offset-matched to MKW) (NSMBW)
constexpr uint32_t kViNextFrameBufferHwAddr = 0x804de670;  // HorVer.bufAddr (NSMBW)
constexpr uint32_t kViRetraceQueueAddr      = 0x805a0828;  // retraceQueue (NSMBW); // Thread queue for VIWaitForRetrace

// (MKW gated the post-retrace callback on EGG::BaseSystem::sSystem at 0x80386F60; not used for NSMBW.)


// ============================================================================
// V-Sync display lock (Windows: DWM's timing; macOS: a CoreVideo display link)
// ============================================================================
// With V-Sync on, presents wait for vblank. A game clock of exactly 60.000 Hz against a display that
// really runs at 59.94 (or 179.96 / 3) drops or repeats a frame every few seconds, and a full flip
// queue makes Present block. So the VI clock runs at exactly k display periods per retrace (k = 1 on a
// 60 Hz display, 3 at 180 Hz), with its phase pulled gently toward the middle of a vblank interval so
// each frame lands on the same vblank every time. The compositor reports the display's exact period
// and the time of its last vblank. Displays with no whole fraction near 60 (75, 144 Hz) keep the
// game's own clock.

struct DisplayLock {
    bool valid = false;
    int k = 0;
    std::chrono::nanoseconds period{0};
    Clock::time_point vblank{};
    Clock::time_point lastQuery{};
    bool logged = false;
};
DisplayLock g_displayLock;  // under g_viGuard
#if defined(__APPLE__)
const Clock::time_point g_displayLockSince = Clock::now();  // the display link's first report takes a moment
#endif

void RefreshDisplayLockLocked(Clock::time_point now) {
    DisplayLock& d = g_displayLock;
    if (!settings_overlay::VSync()) {
        d.valid = false;
        d.logged = false;
        return;
    }
    if (d.lastQuery != Clock::time_point{} && now - d.lastQuery < 250ms) {
        return;
    }
    d.lastQuery = now;
#if defined(_WIN32)
    using GetTimingFn = HRESULT(WINAPI*)(HWND, DWM_TIMING_INFO*);
    static const GetTimingFn getTiming = [] {
        HMODULE dwm = ::LoadLibraryW(L"dwmapi.dll");
        return dwm != nullptr ? reinterpret_cast<GetTimingFn>(
                                    reinterpret_cast<void*>(::GetProcAddress(dwm, "DwmGetCompositionTimingInfo")))
                              : nullptr;
    }();
    DWM_TIMING_INFO info{};
    info.cbSize = sizeof(info);
    LARGE_INTEGER frequency{}, qpcNow{};
    const HRESULT result = getTiming != nullptr ? getTiming(nullptr, &info) : E_NOTIMPL;
    if (FAILED(result) || info.qpcRefreshPeriod == 0 || !::QueryPerformanceFrequency(&frequency) ||
        !::QueryPerformanceCounter(&qpcNow)) {
        if (!d.logged) {
            d.logged = true;
            RT_LOGF(RT_TAG_VI, "V-Sync: no display timing (0x%08lX); the game keeps its own clock\n",
                    static_cast<unsigned long>(result));
        }
        d.valid = false;
        return;
    }
    const auto steadyNow = Clock::now();
    const double nsPerTick = 1e9 / static_cast<double>(frequency.QuadPart);
    const auto period = std::chrono::nanoseconds(static_cast<int64_t>(info.qpcRefreshPeriod * nsPerTick));
    const double hz = 1e9 / static_cast<double>(period.count());
    const int k = static_cast<int>(std::lround(hz / 60.0));
    d.valid = k >= 1 && k <= 8 && std::fabs(hz / k - 60.0) < 60.0 * 0.02;
    d.k = k;
    d.period = period;
    d.vblank = steadyNow - std::chrono::nanoseconds(static_cast<int64_t>(
                               static_cast<double>(qpcNow.QuadPart - static_cast<LONGLONG>(info.qpcVBlank)) * nsPerTick));
    if (!d.logged) {
        d.logged = true;
        RT_LOGF(RT_TAG_VI, "V-Sync: display %.3f Hz, %s\n", hz,
                d.valid ? (std::string("game clock locked at ") + std::to_string(k) + " refresh(es) per frame").c_str()
                        : "no whole fraction near 60 Hz; the game keeps its own clock");
    }
#elif defined(__APPLE__)
    // The main display's refresh from a CoreVideo display link (display_timing_macos.cpp), as DWM's above.
    int64_t periodNanos = 0, vblankNanos = 0;
    if (!DisplayTimingMac::Read(&periodNanos, &vblankNanos)) {
        if (!d.logged && now - g_displayLockSince > 2s) {
            d.logged = true;
            RT_LOGF(RT_TAG_VI, "V-Sync: no display timing; the game keeps its own clock\n");
        }
        d.valid = false;
        return;
    }
    const auto period = std::chrono::nanoseconds(periodNanos);
    const double hz = 1e9 / static_cast<double>(periodNanos);
    const int k = static_cast<int>(std::lround(hz / 60.0));
    d.valid = k >= 1 && k <= 8 && std::fabs(hz / k - 60.0) < 60.0 * 0.02;
    d.k = k;
    d.period = period;
    d.vblank = Clock::time_point(std::chrono::nanoseconds(vblankNanos));
    if (!d.logged) {
        d.logged = true;
        RT_LOGF(RT_TAG_VI, "V-Sync: display %.3f Hz, %s\n", hz,
                d.valid ? (std::string("game clock locked at ") + std::to_string(k) + " refresh(es) per frame").c_str()
                        : "no whole fraction near 60 Hz; the game keeps its own clock");
    }
#else
    d.valid = false;
#endif
}

// The interval to the retrace after `retrace`: k display periods, nudged toward the target phase.
std::chrono::nanoseconds LockedIntervalAfter(Clock::time_point retrace) {
    const DisplayLock& d = g_displayLock;
    if (!d.valid || d.period.count() <= 0) {
        return std::chrono::nanoseconds(0);
    }
    const int64_t period = d.period.count();
    // Presents go out about 6.5 ms after their retrace (aurora's kNativePresentOffsetNanos): put that
    // moment halfway between two vblanks, the most room either way.
    constexpr int64_t kPresentOffset = 6'500'000;
    int64_t target = (period / 2 - kPresentOffset) % period;
    if (target < 0) target += period;
    int64_t phase = (std::chrono::duration_cast<std::chrono::nanoseconds>(retrace - d.vblank).count()) % period;
    if (phase < 0) phase += period;
    int64_t error = phase - target;
    if (error > period / 2) error -= period;
    if (error < -period / 2) error += period;
    const int64_t correction = std::clamp<int64_t>(-error / 20, -100'000, 100'000);
    return std::chrono::nanoseconds(period * d.k + correction);
}

std::chrono::microseconds IntervalForFormat(uint32_t tvFormat) {
    // NTSC-ish defaults to 60 Hz; PAL uses 50 Hz.
    return tvFormat == 1 ? 20000us : 16666us;
}

// Shared busy-wait budget for deadline-precise sleeps (matches Aurora's
// presenter spin window). Larger windows burn a core for no visible gain.
constexpr std::chrono::microseconds kFinalSpinWindow{500};

void SleepPreciselyUntil(Clock::time_point deadline, bool finishWithSpin = false,
                         std::chrono::microseconds spinWindow = 750us) {
    // BRAWL_PACE_NO_SPIN=1 (measurement): sleep to the deadline instead of busy-polling its last 500-750 us. Every frame
    // with slack spun that whole window (~2.3M cycles, ~20% of the game thread's cycles in 60 fps Training), which the
    // per-frame cycle counts (nf-measure PFRAME) charged as game work; a CPU-bound Switch has no slack to spin in.
    static const bool noSpin = std::getenv("BRAWL_PACE_NO_SPIN") != nullptr;
    if (noSpin) {
        finishWithSpin = false;
    }
    const auto now = Clock::now();
    if (now >= deadline) {
        return;
    }
    const auto timerDeadline =
        finishWithSpin && deadline - now > spinWindow ? deadline - spinWindow : deadline;
#if defined(_WIN32)
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
    struct HighResolutionTimer {
        HANDLE handle = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                               TIMER_MODIFY_STATE | SYNCHRONIZE);
        ~HighResolutionTimer() {
            if (handle != nullptr) {
                CloseHandle(handle);
            }
        }
    };
    static thread_local HighResolutionTimer timer;
    if (timer.handle != nullptr) {
        const auto remaining100ns =
            std::chrono::duration_cast<std::chrono::duration<int64_t, std::ratio<1, 10000000>>>(timerDeadline - now);
        LARGE_INTEGER due{};
        due.QuadPart = -std::max<int64_t>(remaining100ns.count(), 1);
        if (SetWaitableTimerEx(timer.handle, &due, 0, nullptr, nullptr, nullptr, 0) != FALSE) {
            WaitForSingleObject(timer.handle, INFINITE);
            if (!finishWithSpin) {
                return;
            }
        }
    }
#endif
    if (!finishWithSpin) {
        std::this_thread::sleep_until(deadline);
        return;
    }
    if (Clock::now() < timerDeadline) {
        std::this_thread::sleep_until(timerDeadline);
    }
    // This runs only for the final fraction of a VI interval. Do not yield the
    // host thread here: a scheduler quantum is larger than the remaining
    // budget and would recreate the 17-18 ms sawtooth this path removes.
    while (Clock::now() < deadline) {
#if defined(_WIN32)
        YieldProcessor();
#endif
    }
}

void ViSetR3(CpuContext* ctx, uint32_t value)
{
    if (ctx) {
        ctx->gpr[3] = value;
    }
}

void WriteGuestStateLocked() {
    try {
        Memory::Write8(kViInitializedFlagAddr, 1);
        Memory::Write8(kViTimingGuardAddr, 1);
        Memory::Write32(kViTvFormatAddr, g_vi.tvFormat);
        Memory::Write16(kViRenderWidthAddr, static_cast<uint16_t>(g_vi.renderWidth));
        Memory::Write16(kViRenderHeightAddr, static_cast<uint16_t>(g_vi.renderHeight));
        Memory::Write16(kViXfbWidthAddr, static_cast<uint16_t>(g_vi.xfbWidth));
        Memory::Write16(kViXfbHeightAddr, static_cast<uint16_t>(g_vi.xfbHeight));
        Memory::Write32(kViRetraceCountAddr, g_vi.retraceCount);
        Memory::Write32(kViPreRetraceCallback, g_vi.preRetraceCallback);
        Memory::Write32(kViPostRetraceCallback, g_vi.postRetraceCallback);
        // Write PENDING frame buffer to guest memory so SDK code sees the queued value
        Memory::Write32(kViNextFrameBufferAddr, g_vi.pendingNextFrameBuffer);
        Memory::Write32(kViNextFrameBufferHwAddr, g_vi.pendingNextFrameBuffer);
    } catch (const ::Memory::AccessViolation& e) {
        LogMemoryError(RT_TAG_VI, "WriteGuestStateLocked", e);
    }
}

// The interval to the next retrace: the display lock's while V-Sync holds one (NTSC only).
std::chrono::nanoseconds ActiveIntervalLocked() {
    const int speed = settings_overlay::GameSpeed();
    if (g_vi.lockedInterval.count() > 0 && g_vi.tvFormat != 1) {
        return g_vi.lockedInterval / speed;
    }
    return g_vi.retraceInterval / speed;
}

uint64_t IntervalTicks(std::chrono::microseconds interval) {
    return TimeBaseContract::NanosecondsToTicks(
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(interval).count()));
}

// The deterministic clock's retrace period (DetClock: network play). NTSC is the console's field, 1001/60000 s
// (59.94 Hz: 60.75 MHz * 1001 / 60000 = 1,013,512.5 ticks, rounded as Brawl Online's engine counts a field), as on a
// Wii and in Dolphin; the wall-clock path's 16,666 us is 60.00 Hz, which made this game's frames come 0.1% early
// against a Dolphin, so the time sync of a crossplay match spent its correction holding a third of a frame's gap.
uint64_t DetIntervalTicks() {
    return g_vi.retraceInterval == IntervalForFormat(1) ? IntervalTicks(g_vi.retraceInterval) : 1'013'513u;
}

void EnsureInitializedLocked() {
    if (g_vi.initialized) {
        return;
    }
    g_vi.initialized = true;
    g_vi.retraceInterval = IntervalForFormat(g_vi.tvFormat);
    g_vi.lastRetrace = Clock::now();
    g_vi.detLastRetraceTicks = DetClock::Now();
    WriteGuestStateLocked();
}

// GXRenderModeObj::viTVmode encodes the output family (0 NTSC, 1 PAL, 2 MPAL,
// 5 EURGB60) in bits [4:2].
uint32_t ExtractTvFormat(uint32_t tvMode) {
    return (tvMode >> 2) & 0x7;
}

// Re-entry guard to prevent AdvanceRetrace calling itself via OSWakeupThread -> SelectThread
static std::atomic<bool> s_inAdvanceRetrace{false};

// Set while VI_HLE_PresentFrame runs its seal/pace/pre-warm sequence. Guest callbacks
// serviced during that window (pace-loop alarms, GX timing polls) still see the stale
// hasValidXfb/g_auroraFrameActive flags; a retrace-context present fired from them would
// end the freshly pre-warmed empty frame and show it as a black frame group.
static std::atomic<bool> s_presentSequenceActive{false};

// VI_HLE_SetPresentSuppressed (hle_stubs.h): set by rollback while it replays frames nobody will see.
static std::atomic<bool> s_presentSuppressed{false};
} // namespace
void VI_HLE_SetPresentSuppressed(bool suppressed) { s_presentSuppressed.store(suppressed, std::memory_order_relaxed); }
static std::atomic<bool> s_rollbackSincePresent{false};
void VI_HLE_NoteRollback() { s_rollbackSincePresent.store(true, std::memory_order_relaxed); }
bool VI_HLE_PresentSuppressed() { return s_presentSuppressed.load(std::memory_order_relaxed); }
static std::atomic<bool> s_keepDisplayCopy{false};
void VI_HLE_SetKeepDisplayCopy(bool keep) { s_keepDisplayCopy.store(keep, std::memory_order_relaxed); }
bool VI_HLE_KeepDisplayCopy() { return s_keepDisplayCopy.load(std::memory_order_relaxed); }
// 0: no light batch; 1: the batch's first display copy is still to come; 2: keep copies until the real frame's.
static std::atomic<int> s_lightResimCopies{0};
void VI_HLE_BeginLightResim() { s_lightResimCopies.store(1, std::memory_order_relaxed); }
bool VI_HLE_LightResimKeepsCopy() {
    const int state = s_lightResimCopies.load(std::memory_order_relaxed);
    if (state == 1) {
        s_lightResimCopies.store(2, std::memory_order_relaxed);
        return false;
    }
    if (state == 2) {
        if (!VI_HLE_PresentSuppressed()) s_lightResimCopies.store(0, std::memory_order_relaxed);  // the real frame's copy
        return true;
    }
    return false;
}
namespace {

// Frames the guest actually handed to the presenter (an XFB was ready).
static std::atomic<uint32_t> s_presentedXfbFrames{0};
extern "C" { extern int g_spmDrawDump; }  // aurora command_processor (SPM bring-up diagnostics)
static uint32_t SpmPresentedFramesLocal() { return s_presentedXfbFrames.load(std::memory_order_relaxed); }
static uint32_t (*const g_spmFramesFn)() = &SpmPresentedFramesLocal;

// Brawl: report every .rel module the game links (gfModuleManager -> OSLink) with its image and bss address. The
// translated modules are pre-linked for these addresses (projects/brawl/tools), so this log is where they come from;
// a module at an address it was not pre-linked for runs untranslated code.
// Walks __OSModuleInfoList (0x800030C8) once per retrace and logs each new (id, image) pair.
void LogGuestModulesOnce() {
    static uint64_t s_seen[64] = {};
    static size_t s_count = 0;
    uint32_t module = 0;
    if (!Memory::TryRead32(0x800030C8u, module)) {
        return;
    }
    for (int guard = 0; module != 0 && guard < 64; ++guard) {
        uint32_t id = 0, next = 0, sectionInfo = 0, sectionBytes = 0, bss = 0;
        if (!Memory::TryRead32(module + 0x00u, id) || !Memory::TryRead32(module + 0x04u, next) ||
            !Memory::TryRead32(module + 0x10u, sectionInfo) || !Memory::TryRead32(module + 0x30u, sectionBytes)) {
            return;
        }
        const uint64_t key = (static_cast<uint64_t>(id) << 32) | module;
        bool seen = false;
        for (size_t i = 0; i < s_count && i < 64; ++i) {
            seen = seen || s_seen[i] == key;
        }
        if (!seen) {
            s_seen[s_count++ % 64] = key;
            const uint32_t bssSection = sectionBytes & 0xFFu;  // OSModuleHeader.bssSection (+0x33)
            if (bssSection != 0) {
                Memory::TryRead32(sectionInfo + bssSection * 8u, bss);  // absolute after OSLink
            }
            RT_LOGF(RT_TAG_OS, "REL module %u linked at image 0x%08X bss 0x%08X\n", id, module, bss & ~1u);
        }
        module = next;
    }
}

void AdvanceRetrace(CpuContext* ctx, Clock::time_point retraceStamp, bool serviceAurora) {
    // Prevent re-entry - this can happen if OSWakeupThread triggers SelectThread
    // which goes idle and calls ProcessTimerEvents again
    if (s_inAdvanceRetrace.exchange(true)) {
        return;
    }
    LogGuestModulesOnce();

    uint32_t preCb = 0;
    uint32_t postCb = 0;
    uint32_t retraceValue = 0;
    bool hasXfbReady = false;
    uint32_t readyXfb = 0;
    uint32_t currentFb = 0;
    bool isBlack = false;
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();
        
        // Commit pending state if VIFlush armed it (see ViState).
        if (g_vi.flushArmed) {
            // Commit pending -> active
            g_vi.nextFrameBuffer = g_vi.pendingNextFrameBuffer;
            g_vi.black = g_vi.pendingBlack;
            g_vi.tvFormat = g_vi.pendingTvFormat;
            g_vi.renderWidth = g_vi.pendingRenderWidth;
            g_vi.renderHeight = g_vi.pendingRenderHeight;
            g_vi.viXOrigin = g_vi.pendingViXOrigin;
            g_vi.viYOrigin = g_vi.pendingViYOrigin;
            g_vi.xfbWidth = g_vi.pendingXfbWidth;
            g_vi.xfbHeight = g_vi.pendingXfbHeight;
            g_vi.retraceInterval = g_vi.pendingRetraceInterval;
            
            // Clear flush armed flag
            g_vi.flushArmed = false;
            
        }
        
        g_vi.retraceCount++;
        g_vi.fieldOdd = !g_vi.fieldOdd;
        g_vi.currentFrameBuffer = g_vi.nextFrameBuffer;
        currentFb = g_vi.currentFrameBuffer;
        g_vi.lastRetrace = retraceStamp;
        RefreshDisplayLockLocked(Clock::now());
        g_vi.lockedInterval = LockedIntervalAfter(retraceStamp);
        retraceValue = g_vi.retraceCount;
        preCb = g_vi.preRetraceCallback;
        postCb = g_vi.postRetraceCallback;
        hasXfbReady = g_vi.hasValidXfb;
        readyXfb = g_vi.readyXfb;
        isBlack = g_vi.black;
        WriteGuestStateLocked();
    }

    // Deterministic mode: this retrace starts a frame. Fingerprint guest memory as the previous
    // frame left it, then latch every channel's input for the new one before any guest code reads it.
    if (DetClock::Enabled()) {
        DetHash::OnRetrace(retraceValue);
        FrameInput::Latch(retraceValue);
    } else {
        DetHash::OnRetrace(retraceValue);  // NSMBW_DET_DUMP memory images work outside sessions too
    }

    // Wake up threads sleeping on the VI retrace queue (VIWaitForRetrace).
    // The retrace count has been incremented and written to guest memory.
    if (ctx) {
        // Bring-up trace: the first wakeups show whether a VIWaitForRetrace sleeper was queued and
        // whether waking it made the OS see a runnable thread.
        static int s_wakeLogs = 0;
        const bool logWake = s_wakeLogs < 6;
        uint32_t queueHead = 0;
        if (logWake) {
            Memory::TryRead32(kViRetraceQueueAddr, queueHead);
        }
        ctx->gpr[3] = kViRetraceQueueAddr;
        OSWakeupThread_HLE(ctx);
        if (logWake) {
            ++s_wakeLogs;
            uint32_t runQueueBits = 0;
            Memory::TryRead32(0x805A06F8u, runQueueBits);  // RunQueueBits (NSMBW)
            RT_LOGF(RT_TAG_VI, "[retrace %u] woke retrace queue (head 0x%08X) -> RunQueueBits 0x%08X\n",
                    retraceValue, queueHead, runQueueBits);
        }
    }

    if (serviceAurora) {
        // Process window events (but don't present - that happens in GXCopyDisp)
        UpdateAuroraAndProcessEvents();

        // Start a new Aurora frame if one isn't already active
        if (!g_auroraFrameActive.load(std::memory_order_acquire)) {
            if (BeginAuroraFrame()) {
                g_auroraFrameActive.store(true, std::memory_order_release);
            }
        }
    }

    if (ctx) {
        ctx->gpr[3] = retraceValue;
        if (preCb) {
            InvokeIndirectCpu(preCb, ctx);
        }
        if (postCb) {
            // Mario Kart Wii gated this on EGG::BaseSystem::sSystem being non-null because its
            // callback dereferenced it during early boot. NSMBW has no BaseSystem (its EGG is the
            // older TSystem<...>), and none of its direct VISetPostRetraceCallback calls install a
            // callback, so follow the SDK: call whatever callback is set.
            InvokeIndirectCpu(postCb, ctx);
        }
    }

    // VISetBlack(TRUE) keeps frame submission running but shows only the clear color: GX render work is
    // skipped and Aurora's end_frame() clears to black, matching the hardware manual's "signal continues,
    // pixels go black" behavior. When not black, submission waits for hasXfbReady (GXCopyDisp done).
    if (serviceAurora && !s_presentSequenceActive.load(std::memory_order_acquire)) {
        const bool frameActive = g_auroraFrameActive.load(std::memory_order_acquire);
        const bool xfbMatches = (readyXfb != 0 && readyXfb == currentFb);
        const bool shouldPresentXfb = hasXfbReady && !isBlack && xfbMatches;
        const bool shouldPresentBlack = isBlack && frameActive;
        const bool shouldSubmit = frameActive && (shouldPresentXfb || shouldPresentBlack);

        if (shouldSubmit) {
            if (!isBlack || settings_overlay::StartupScreenVisible()) {
                // Normal presentation: draw overlay on top of GX content
                settings_overlay::Draw();
            }
            // Outside startup, VI black remains a pure black presentation.
            // Unpaced: this present already runs in retrace context.
            VI_HLE_PresentFrame(shouldPresentXfb, false);
        } else if (g_auroraFrameHadWork.load(std::memory_order_acquire) && !shouldPresentXfb && !isBlack) {
            // GX work is in progress but frame not complete - just poll window events
            // Don't call aurora_end_frame() as that would present incomplete work
            UpdateAuroraAndProcessEvents();
        }
    }

    // Clear re-entry guard
    s_inAdvanceRetrace.store(false);
}

bool AdvanceDueRetraces(CpuContext* ctx, int maxToProcess, bool serviceAurora)
{
    bool advancedAny = false;

    if (DetClock::Enabled()) {
        for (int catchUpCount = 0; catchUpCount < maxToProcess; ++catchUpCount) {
            {
                std::lock_guard<GuestThreadGuard> lock(g_viGuard);
                if (!g_vi.initialized) {
                    return advancedAny;
                }
                const uint64_t due = g_vi.detLastRetraceTicks + DetIntervalTicks();
                if (DetClock::Now() < due) {
                    return advancedAny;
                }
                g_vi.detLastRetraceTicks = due;
            }
            AdvanceRetrace(ctx, Clock::now(), serviceAurora);
            advancedAny = true;
        }
        return advancedAny;
    }

    for (int catchUpCount = 0; catchUpCount < maxToProcess; ++catchUpCount) {
        Clock::time_point target;
        auto now = Clock::now();
        {
            std::lock_guard<GuestThreadGuard> lock(g_viGuard);
            if (!g_vi.initialized) {
                return advancedAny;
            }
            target = g_vi.lastRetrace + ActiveIntervalLocked();
            if (now < target) {
                return advancedAny;
            }
        }


        AdvanceRetrace(ctx, target, serviceAurora);
        advancedAny = true;
    }

    return advancedAny;
}

} // namespace

// Force one retrace boundary to pass, whether or not its wall-clock deadline
// has arrived, so the guest's retrace callbacks (AsyncDisplay's counters and
// friends) run. VI_HLE_PollRetrace below is the time-driven counterpart.
void VI_HLE_ForceRetrace(CpuContext* ctx) {
    Clock::time_point target;
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();
        target = g_vi.lastRetrace + ActiveIntervalLocked();
    }
    AdvanceRetrace(ctx, target, true);
}

bool VI_HLE_IsAdvancingRetrace() {
    return s_inAdvanceRetrace.load(std::memory_order_acquire);
}

// Advance every retrace whose interval has already elapsed. Safe to call from
// busy loops (GX drawing, the scheduler's idle spin) to keep VBlank ticking.
void VI_HLE_PollRetrace(CpuContext* ctx) {
    AdvanceDueRetraces(ctx, 8, true);
}

void VI_HLE_ProcessRetracesDeferred(int maxToProcess) {
    // A wall-clock pump (GX work, host frame waits); deterministic mode delivers retraces only from
    // the scheduler and the guest's own VI calls.
    if (maxToProcess <= 0 || !OS_HLE_InterruptsEnabled() || DetClock::Enabled()) {
        return;
    }

    // This entry point runs from the middle of an arbitrary translated function
    // (GX__Begin's timing service, the host frame loop). Retrace callbacks are
    // an interrupt from that function's point of view, so they get a private
    // copy of its register file exactly as the hardware interrupt would.
    GuestInterruptCallbackContext interrupt;
    CpuContext* cpu = interrupt.get();

    // Host renderer ownership is not a guest critical section. Deliver due VI
    // callbacks at wall-clock cadence while suppressing thread switches and
    // all recursive Aurora/event work until the native GX call has unwound.
    OS_HLE_BeginDeferredGuestCallbacks();
    try {
        AdvanceDueRetraces(cpu, maxToProcess, false);
    } catch (...) {
        OS_HLE_EndDeferredGuestCallbacks();
        throw;
    }
    OS_HLE_EndDeferredGuestCallbacks();
}

uint64_t VI_HLE_DetNextRetraceTicks() {
    std::lock_guard<GuestThreadGuard> lock(g_viGuard);
    if (!g_vi.initialized) {
        return DetClock::kNever;
    }
    return g_vi.detLastRetraceTicks + DetIntervalTicks();
}

void VI_HLE_WaitForNextRetracePoll() {
    Clock::time_point retraceDeadline;
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();
        retraceDeadline = g_vi.lastRetrace + ActiveIntervalLocked();
    }

    const auto now = Clock::now();
    if (now >= retraceDeadline) {
        return;
    }
    // Audio DMA and alarm queues still need regular service even when the VI
    // deadline is farther away. The high-resolution wait removes the 1 ms
    // scheduler overshoot when retrace is the next event.
    const bool retraceIsNext = retraceDeadline <= now + 1ms;
    SleepPreciselyUntil(retraceIsNext ? retraceDeadline : now + 1ms, retraceIsNext,
                        kFinalSpinWindow);
}

namespace {

// Retrace count consumed by the most recent paced present. This is a slot memo
// against the VI timeline, not a second clock: it only answers "did a retrace
// already elapse while this frame was being produced?". Producer-thread only.
uint32_t s_lastPacedRetraceCount = ~0u;

// Last presentation anchor handed to Aurora, in nanoseconds on the VI retrace
// grid. Guarantees consecutive sealed frames never share an anchor (see the
// comment at the stamping site). Producer-thread only, like the memo above.
uint64_t s_lastPresentAnchorNanos = 0;

// Sleeps to the same VI retrace boundary VIWaitForRetrace targets, servicing alarms every 1 ms so audio
// DMA and timers keep running, then delivers that retrace so guest logic starts exactly on the grid.
void PaceToRetraceBoundary(Clock::time_point deadline) {
    constexpr auto kServiceSlice = 1ms;
    for (;;) {
        const auto now = Clock::now();
        if (now >= deadline) {
            break;
        }
        if (deadline - now > kServiceSlice + kFinalSpinWindow) {
            SleepPreciselyUntil(now + kServiceSlice);
            OS_HLE_ProcessAlarmsDeferred(8);
            // Audio DMA is a 3 ms cadence and this wait is up to a full display
            // period long. Without a pump here the blocks that came due during
            // the wait are all delivered at once when the guest next reaches
            // idle, which the guest observes as AI slack jitter.
            Audio_HLE_PollDeferred();
            continue;
        }
        SleepPreciselyUntil(deadline, true, kFinalSpinWindow);
        break;
    }
    VI_HLE_ProcessRetracesDeferred(1);
}

} // namespace

// Single owner of the Aurora frame presentation sequence: seals the active frame, optionally paces the
// producer to the VI retrace boundary, and pre-warms the next frame. Paced from GXCopyDisp; unpaced for
// the retrace-context black/boot present path in AdvanceRetrace.
// NSMBW_LOG_FPS (debug.nsmbw.logfps on Android): every two seconds, the frames presented and where
// each frame's time went: the game (guest code and GX command building), aurora_end_frame (encoding,
// submission, and waiting on the GPU when it falls behind) and pacing to the retrace. A game share near
// the frame budget is CPU-bound; a large end_frame share is GPU-bound.
struct FrameTimes {
    Clock::time_point windowStart{};
    Clock::time_point lastPresentEnd{};
    double gameMs = 0, endFrameMs = 0, paceMs = 0, worstMs = 0, sumSq = 0;
    int slow = 0;
    int frames = 0;
    // The game thread's CPU cycles over each frame's game share (Windows: QueryThreadCycleTime), which a host clock
    // that swings with load and boost does not change: the number to compare two builds by on one PC.
    uint64_t lastPresentEndCycles = 0, gameCycles = 0;
};

static uint64_t GameThreadCycles() {
#if defined(_WIN32)
    ULONG64 cycles = 0;
    ::QueryThreadCycleTime(::GetCurrentThread(), &cycles);
    return cycles;
#else
    return 0;
#endif
}

// Called once per presented frame, on the game's thread. Does nothing: it is a uprobe target, so perf can split a
// cycles recording into frames (cycles per frame, independent of the host clock, which swings 1.5-5 GHz here as the
// mostly sleeping thread runs). The uprobe also reads the arguments (first and second argument registers): this
// thread's time blocked during the frame waiting for Aurora's GX thread and for its frame worker, which lengthens the
// frame without costing it cycles. Never inlined, so the symbol and the call stay.
extern "C" [[gnu::noinline]] [[gnu::used]] void BrawlFrameCpuMarker(uint64_t gxWaitNanos, uint64_t frameWorkerWaitNanos) {
    asm volatile("" : : "r"(gxWaitNanos), "r"(frameWorkerWaitNanos) : "memory");
}
extern "C" uint64_t aurora_gx_take_sync_wait_nanos();
extern "C" uint64_t aurora_take_frame_worker_wait_nanos();
// Summed over the presented frames of the current fps-log window (NSMBW_LOG_FPS).
static uint64_t s_frameUnmergedDraws = 0, s_frameMergedDraws = 0;
void G3dNativeLogStats(double frames);  // hle/g3d_native.cpp: the native nw4r g3d draw path's counters
void GameNativesLogStats(double frames);  // hle/game_natives.cpp: the game-code natives' counters

static bool LogFpsEnabled() {
    static const bool on = std::getenv("NSMBW_LOG_FPS") != nullptr;
    return on;
}

// dvd.cpp: time in the game's disc reads since start, and their count.
uint64_t DvdReadNanosTotal();
uint32_t DvdReadCount();

// Test captures: shots.txt beside the executable lists seconds after the first presented frame; at each, the next
// rendered frame is saved as shot_<n>.bmp (Aurora reads it back from the GPU, so it works with the window covered).
// shots.txt: capture times, each "<seconds>" after launch or "<scene>+<seconds>" after the game first enters <scene>.
// "<scene>#<frames>": after that many presented frames in <scene> instead (frame-exact, for comparing builds).
static std::mutex s_shotSceneMutex;
static std::unordered_map<std::string, Clock::time_point> s_shotSceneStart;
static std::unordered_map<std::string, uint32_t> s_shotSceneStartFrame;
void NoteSceneForCaptures(const std::string& scene) {
    std::lock_guard<std::mutex> lock(s_shotSceneMutex);
    s_shotSceneStart.emplace(scene, Clock::now());
    const bool first = s_shotSceneStartFrame.emplace(scene, s_presentedXfbFrames.load(std::memory_order_relaxed)).second;
    // BRAWL_TEST_SEED=<n> (test captures): on entering each scene the first time, the game's random generators
    // (the three seeds Brawl Online's WriteMatchSeeds sets) get fixed values from n and the scene's name, so runs with
    // the same pad script make the same random choices (Training's CPU fighter) without deterministic timing.
    if (const char* seed = std::getenv("BRAWL_TEST_SEED"); seed != nullptr && first) {
        uint32_t h = static_cast<uint32_t>(std::strtoul(seed, nullptr, 0)) ^ 0x9E3779B9u;
        for (const char c : scene) h = (h ^ static_cast<uint8_t>(c)) * 16777619u;
        Memory::Write32(0x805A00BC, h & 0x7FFFFFFFu);
        Memory::Write32(0x805A0424, (h * 2654435761u) & 0x7FFFFFFFu);
        Memory::Write32(0x8059FF58, h * 40503u + 1u);
        RT_LOGF(RT_TAG_VI, "[testseed] %s: seeded from %s\n", scene.c_str(), seed);
    }
}

void RequestScheduledCaptures() {
    // BRAWL_CAPTURE_FRAME=<n>: save rendered frame n as frame_<n>.bmp. Frame-exact, so with NSMBW_DETERMINISTIC two
    // builds can be compared pixel for pixel.
    static const bool frameCaptureRequested = [] {
        if (const char* frame = std::getenv("BRAWL_CAPTURE_FRAME")) {
            static const std::string framePath = std::string("frame_") + frame + ".bmp";
            aurora_request_frame_capture(static_cast<uint32_t>(std::strtoul(frame, nullptr, 10)), framePath.c_str());
            return true;
        }
        return false;
    }();
    (void)frameCaptureRequested;
    // BRAWL_CAPTURE_GAME_FRAME=<n>: save the first presented frame whose game frame counter (gfApplication's, at
    // 0x901812A4) has reached n as frame_g<n>.bmp: the same picture whatever else differs between two runs (a rollback's
    // re-runs, frames presented or not), for comparing builds or settings pixel for pixel.
    static const uint32_t gameFrameToCapture = [] {
        const char* frame = std::getenv("BRAWL_CAPTURE_GAME_FRAME");
        return frame != nullptr ? static_cast<uint32_t>(std::strtoul(frame, nullptr, 10)) : 0u;
    }();
    if (static bool gameFrameCaptured = false; gameFrameToCapture != 0 && !gameFrameCaptured) {
        uint32_t gameFrame = 0;
        if (Memory::TryRead32(0x901812A4u, gameFrame) && gameFrame >= gameFrameToCapture && gameFrame < 0x10000000u) {
            static const std::string path = "frame_g" + std::to_string(gameFrameToCapture) + ".bmp";
            aurora_request_frame_capture(0, path.c_str());
            gameFrameCaptured = true;
        }
    }
    struct Shot { std::string scene; double seconds; long frames = -1; };
    static const std::vector<Shot> shots = [] {
        std::vector<Shot> out;
        std::ifstream in("shots.txt");
        for (std::string token; in >> token;) {
            const size_t plus = token.find('+'), hash = token.find('#');
            if (hash != std::string::npos) out.push_back({token.substr(0, hash), 0.0, std::atol(token.c_str() + hash + 1)});
            else if (plus == std::string::npos) out.push_back({{}, std::atof(token.c_str())});
            else out.push_back({token.substr(0, plus), std::atof(token.c_str() + plus + 1)});
        }
        return out;
    }();
    static const Clock::time_point start = Clock::now();
    static size_t next = 0;
    static std::string path;
    if (next >= shots.size()) return;
    Clock::time_point base = start;
    if (shots[next].frames >= 0) {
        std::lock_guard<std::mutex> lock(s_shotSceneMutex);
        const auto it = s_shotSceneStartFrame.find(shots[next].scene);
        if (it == s_shotSceneStartFrame.end() ||
            s_presentedXfbFrames.load(std::memory_order_relaxed) - it->second < static_cast<uint32_t>(shots[next].frames))
            return;
        path = "shot_" + std::to_string(next) + ".bmp";
        aurora_request_frame_capture(0, path.c_str());
        ++next;
        return;
    }
    if (!shots[next].scene.empty()) {
        std::lock_guard<std::mutex> lock(s_shotSceneMutex);
        const auto it = s_shotSceneStart.find(shots[next].scene);
        if (it == s_shotSceneStart.end()) return;
        base = it->second;
    }
    if (std::chrono::duration<double>(Clock::now() - base).count() >= shots[next].seconds) {
        path = "shot_" + std::to_string(next) + ".bmp";
        aurora_request_frame_capture(0, path.c_str());
        ++next;
    }
}

// BRAWL_WATCH=805664EC,80001800: log each listed guest word whenever it changes (checked once per frame).
static void LogWatchedWords() {
    static const std::vector<uint32_t> addresses = [] {
        std::vector<uint32_t> out;
        if (const char* list = std::getenv("BRAWL_WATCH")) {
            for (const char* p = list; *p;) {
                char* end = nullptr;
                const unsigned long value = std::strtoul(p, &end, 16);
                if (end == p) break;
                out.push_back(static_cast<uint32_t>(value));
                p = *end ? end + 1 : end;
            }
        }
        return out;
    }();
    static std::vector<uint32_t> last(addresses.size(), 0xFFFFFFFFu);
    for (size_t i = 0; i < addresses.size(); ++i) {
        uint32_t value = 0;
        if (Memory::TryRead32(addresses[i], value) && value != last[i]) {
            RT_LOGF(RT_TAG_VI, "[watch] %08X = %08X (frame %u)\n", addresses[i], value,
                    s_presentedXfbFrames.load(std::memory_order_relaxed));
            last[i] = value;
        }
    }
}

// After aurora_end_frame: the frame is no longer active, the XFB it showed is consumed, and the next frame is begun so
// subsequent GX work has a valid frame context (Aurora's frame worker prepares it only once a frame is begun).
static void FinishEndedFrame(bool presentedXfb) {
    g_auroraFrameActive.store(false, std::memory_order_release);
    g_auroraFrameHadWork.store(false, std::memory_order_release);
    if (presentedXfb) {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        g_vi.hasValidXfb = false;
        g_vi.readyXfb = 0;
    }
    // Pre-warm the next frame so subsequent GX work has a valid frame context.
    {
        UpdateAuroraAndProcessEvents();
        if (BeginAuroraFrame()) {
            g_auroraFrameActive.store(true, std::memory_order_release);
        }
    }
}

static void TickPacingWindow();

// A display copy's frame-boundary work, at the copy whenever its picture is presented (an early present comes before
// it): the watched words, and code patches made outside the code handler (mod plugins), which the game's thread notices
// here.
static void DisplayCopyBoundary() {
    LogWatchedWords();
    GuestCodePatch::SyncFrame();
}

void VI_HLE_DisplayCopyNotPresented() {
    DisplayCopyBoundary();
    // The copy's XFB is consumed now (its picture was presented): the retrace must not present it again.
    std::lock_guard<GuestThreadGuard> lock(g_viGuard);
    g_vi.hasValidXfb = false;
    g_vi.readyXfb = 0;
}

void VI_HLE_PresentFrame(bool presentedXfb, bool paceToRetrace, bool atDisplayCopy) {
    if (atDisplayCopy) DisplayCopyBoundary();
    if (s_presentSequenceActive.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    // A frame rollback replays to catch up (VI_HLE_SetPresentSuppressed): it ends as below, so Aurora's frame
    // boundaries, frame-latent EFB readbacks and the VI/XFB state keep their schedule, but it is not shown, counted,
    // paced or captured.
    if (VI_HLE_PresentSuppressed()) {
        aurora_end_frame_unpresented();
        FinishEndedFrame(presentedXfb);
        s_presentSequenceActive.store(false, std::memory_order_release);
        return;
    }
    RequestScheduledCaptures();
    static FrameTimes times;
    const Clock::time_point presentStart = Clock::now();
    const auto ms = [](Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
    struct SequenceGuard {
        ~SequenceGuard() { s_presentSequenceActive.store(false, std::memory_order_release); }
    } sequenceGuard;
    if (presentedXfb) {
        {
            const uint32_t pf = s_presentedXfbFrames.fetch_add(1, std::memory_order_relaxed) + 1;
            const int32_t dumpTarget = SpmDumpTarget();
            g_spmDrawDump = (dumpTarget >= 0 && pf == static_cast<uint32_t>(dumpTarget)) ? 1 : 0;
        }
        // SPM bring-up: with drawdump.txt present, report any guest write into the DOL's
        // read-only sections (.rodata/.sdata2) once the game has been running a while.
        if (s_presentedXfbFrames.load(std::memory_order_relaxed) == 3000u && std::ifstream("drawdump.txt").good()) {
            std::vector<uint8_t> d;
            if (const auto root = RuntimeConfigFile::ResolvedDvdRoot(); DvdRoot::IsImage(root)) {
                DvdRoot::ReadImageFile(root, "sys/main.dol", d);
            } else {
                std::ifstream dol(root / "sys" / "main.dol", std::ios::binary);
                d.assign(std::istreambuf_iterator<char>(dol), {});
            }
            auto be = [&](size_t o) { return (uint32_t(d[o]) << 24) | (uint32_t(d[o + 1]) << 16) | (uint32_t(d[o + 2]) << 8) | d[o + 3]; };
            for (int sec = 7; d.size() > 0xE4 && sec < 18; ++sec) {
                const uint32_t off = be(sec * 4), addr = be(0x48 + sec * 4), size = be(0x90 + sec * 4);
                if (addr != 0x80406800u && addr != 0x805A0EA8u) continue;  // .rodata, .sdata2
                int reported = 0;
                for (uint32_t i = 0; i + 4 <= size && off + i + 4 <= d.size() && reported < 40; i += 4) {
                    uint32_t v = 0;
                    if (Memory::TryRead32(addr + i, v) && v != be(off + i)) {
                        RT_LOGF(RT_TAG_VI, "[rocheck] 0x%08X dol %08X mem %08X\n", addr + i, be(off + i), v);
                        ++reported;
                    }
                }
                RT_LOGF(RT_TAG_VI, "[rocheck] section 0x%08X checked, %d diffs shown\n", addr, reported);
            }
        }
        // NSMBW: lift the runtime's startup cover at the game's first visible frame. Mario Kart's
        // runtime lifted it from a StrapScene::CheckInput hook that auto-accepted its strap screen;
        // NSMBW shows its own Wii Strap screen instead, and the player presses A as on a console.
        static std::once_flag firstVisibleFrame;
        if (!g_vi.black) {
            std::call_once(firstVisibleFrame, [] {
                // The cover now stays up until the player presses A or 2 (hle/input/kpad.cpp).
                RT_LOGF(RT_TAG_VI, "first visible guest frame presented; waiting for A or 2 to lift the startup cover\n");
            });
        }
    }
    Clock::time_point paceDeadline{};
    bool paceThisFrame = false;
    // Deterministic mode paces in the scheduler's idle wait instead, and must not deliver the
    // retrace from here (PaceToRetraceBoundary does), so frames present as soon as they are sealed.
    if (DetClock::Enabled()) {
        paceToRetrace = false;
    }
    if (paceToRetrace) {
        uint64_t baseNanos = 0;
        uint64_t intervalNanos = 0;
        uint32_t retraceCount = 0;
        {
            std::lock_guard<GuestThreadGuard> lock(g_viGuard);
            EnsureInitializedLocked();
            paceDeadline = g_vi.lastRetrace + ActiveIntervalLocked();
            retraceCount = g_vi.retraceCount;
            baseNanos = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    g_vi.lastRetrace.time_since_epoch())
                    .count());
            intervalNanos = static_cast<uint64_t>(
                ActiveIntervalLocked().count());
        }
        // Hold the frame to its boundary only when no retrace elapsed during
        // its production. A frame that missed its boundary presents
        // immediately: hardware would quantize down to the next vblank here,
        // but free-running late frames matches the previous pacer and keeps a
        // heavy scene at e.g. 50 fps instead of hard 30.
        const uint32_t retracesElapsed = retraceCount - s_lastPacedRetraceCount;
        paceThisFrame = retracesElapsed == 0;
        s_lastPacedRetraceCount = retraceCount;
        // aurora_report_producer_paced needs a different signal than the pace-wait above: the guest
        // self-paces via VIWaitForRetrace, so one retrace per produced frame is the healthy locked-60
        // cadence, and zero only happens when production outruns VI. "Kept up" means <=1 retrace
        // elapsed; 2+ means a boundary was missed, so Aurora seals that frame without its interpolated
        // slots (a windowed backstop lowers the slot target only under sustained overload).
        aurora_report_producer_paced(retracesElapsed <= 1);
        // Stamp the sealed frame's presentation schedule so Aurora paces interpolated slots against
        // this same VI timeline. Anchor to the NEXT retrace boundary, not the period just produced,
        // since slots anchored to the current period would already be expired by seal time. Encoding
        // overruns are corrected by sliding the whole slot group forward onto a later boundary of this
        // same grid, so this stays the single cadence authority. Anchors must also be strictly
        // monotonic: two frames sealed before lastRetrace advances would collide on one boundary and
        // burst-present, so a colliding anchor steps onto the next grid point instead of repeating it.
        uint64_t anchorNanos = baseNanos + intervalNanos;
        if (s_lastPresentAnchorNanos != 0 && anchorNanos <= s_lastPresentAnchorNanos) {
            anchorNanos = s_lastPresentAnchorNanos + intervalNanos;
        }
        s_lastPresentAnchorNanos = anchorNanos;
        aurora_set_present_schedule(anchorNanos, intervalNanos);
    } else if (DetClock::Enabled() && presentedXfb) {
        // Deterministic mode presents each frame as soon as it is sealed, with no retrace to anchor it, so frame
        // interpolation times its frames from that moment (Predict shows the frame at once, its inserted frames over
        // the next game frame). With no schedule at all Aurora sent every slot within a few milliseconds and the
        // screen kept one in four at 240.
        s_lastPresentAnchorNanos = 0;
        if (s_rollbackSincePresent.exchange(false, std::memory_order_relaxed)) {
            aurora_mark_frame_discontinuous();
        }
        // A match's frame (paced on the schedule, DetClock::SetPresentPacing): Aurora holds its image to the time it
        // was due plus the recent frames' lateness, so the frames stay one field apart on screen whatever this one
        // cost (a rollback's re-run, a slower scene). On a screen that follows the frames (G-Sync, FreeSync) every live
        // frame is held so too, the menus and offline play as well: there each frame's refresh lasts as long as the gap
        // since the last one, and frames shown as soon as they were ready came a few milliseconds early or late with
        // what each frame cost, which such a screen shows as flicker, most at 60 frames a second (Brawl Online bug
        // report #428, Samsung Odyssey G40B 240 Hz, G-Sync). Any other frame shows as soon as it is ready.
        Clock::time_point due{};
        const bool paced = DetClock::TakeFrameDue(&due) &&
                           (DetClock::MatchPacing() ||
                            (DetClock::LiveFrame() && DisplayRefresh::VariableRefresh() == 1));
        const auto nanos = [](Clock::time_point t) {
            return static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count());
        };
        if (paced) aurora_set_paced_present_schedule(nanos(due), 16'683'350);  // one NTSC field (59.94 Hz)
        else aurora_set_seal_present_schedule(nanos(Clock::now()), 16'683'350);
    } else {
        // Retrace-context presents (VI black, boot) have no display period of
        // their own to subdivide; present as soon as the frame is ready. The
        // schedule grid is gone, so the anchor cursor must not constrain the
        // next paced frame.
        s_lastPresentAnchorNanos = 0;
        aurora_set_present_schedule(0, 0);
    }

    const Clock::time_point endFrameStart = Clock::now();
    const uint64_t endFrameStartCycles = LogFpsEnabled() && presentedXfb ? GameThreadCycles() : 0;
    aurora_end_frame();
    // The input trace's P line: the picture the core tagged for this pass (PPR_GPRB_INPUT_TRACE).
    if (DetClock::Enabled() && presentedXfb) BrawlOnlineCore::TracePresent(presentStart, Clock::now(), !atDisplayCopy);
    if (presentedXfb) {  // Aurora's draw commands this frame (unmerged) and the primitives merged into them
        if (const AuroraStats* stats = aurora_get_stats()) {
            s_frameUnmergedDraws += stats->drawCallCount;
            s_frameMergedDraws += stats->mergedDrawCallCount;
        }
    }
    const Clock::time_point paceStart = Clock::now();
    if (paceThisFrame) {
        PaceToRetraceBoundary(paceDeadline);
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        s_lastPacedRetraceCount = g_vi.retraceCount;
    }
    // Always on: a frame that took over 20 ms (a dropped frame at 60) goes to the log with where the
    // time went, so a report of drops on someone's machine comes with its cause. At most 30 a minute.
    if (presentedXfb) {
        BrawlFrameCpuMarker(aurora_gx_take_sync_wait_nanos(), aurora_take_frame_worker_wait_nanos());
        static Clock::time_point s_lastEnd{}, s_windowStart{};
        static int s_logged = 0;
        static uint64_t s_lastGx = 0, s_lastDvd = 0;
        static uint32_t s_lastDvdReads = 0;
        const uint64_t gxTotal = AuroraGxProcessNanosTotal();
        const double gxMs = (gxTotal - s_lastGx) / 1e6;
        s_lastGx = gxTotal;
        const uint64_t dvdTotal = DvdReadNanosTotal();
        const uint32_t dvdReads = DvdReadCount();
        const double dvdMs = (dvdTotal - s_lastDvd) / 1e6;
        const uint32_t frameReads = dvdReads - s_lastDvdReads;
        s_lastDvd = dvdTotal;
        s_lastDvdReads = dvdReads;
        const Clock::time_point now = Clock::now();
#if defined(__ANDROID__)
        {
            // Android's performance hints (android_perf_hint.cpp): the frame's work, less the deterministic clock's
            // sleeps inside it (an online match's pacing), against a 60 Hz frame.
            static uint64_t s_lastPacingNs = 0;
            const uint64_t pacingNs = DetClock::PacingNanoseconds();
            if (s_lastEnd != Clock::time_point{}) {
                const int64_t work = std::chrono::duration_cast<std::chrono::nanoseconds>(paceStart - s_lastEnd).count() -
                                     static_cast<int64_t>(pacingNs - s_lastPacingNs);
                AndroidPerfHint::ReportFrame(work, 16'683'333);
            }
            s_lastPacingNs = pacingNs;
        }
#endif
        if (s_lastEnd != Clock::time_point{}) {
            const double frame = ms(now - s_lastEnd);
            if (now - s_windowStart > std::chrono::minutes(1)) {
                s_windowStart = now;
                s_logged = 0;
            }
            if (frame > 20.0 && frame < 2000.0 && s_logged++ < 30) {
                RT_LOGF(RT_TAG_VI,
                        "slow frame %.1f ms: game %.2f (gx %.2f, disc %.2f in %u reads), present %.2f, "
                        "end_frame %.2f, pace %.2f\n",
                        frame, ms(presentStart - s_lastEnd), gxMs, dvdMs, frameReads,
                        ms(endFrameStart - presentStart),
                        ms(paceStart - endFrameStart), ms(now - paceStart));
            }
        }
        s_lastEnd = now;
    }
    if (LogFpsEnabled() && presentedXfb) {
        const Clock::time_point now = Clock::now();
        if (times.lastPresentEnd != Clock::time_point{}) {
            const double game = ms(presentStart - times.lastPresentEnd) + ms(endFrameStart - presentStart);
            const double frame = ms(now - times.lastPresentEnd);
            times.gameMs += game;
            times.gameCycles += endFrameStartCycles - times.lastPresentEndCycles;
            times.endFrameMs += ms(paceStart - endFrameStart);
            times.paceMs += ms(now - paceStart);
            times.worstMs = std::max(times.worstMs, frame);
            times.sumSq += frame * frame;
            times.slow += frame > 20.0 ? 1 : 0;
            ++times.frames;
        } else {
            times.windowStart = now;
        }
        times.lastPresentEnd = now;
        times.lastPresentEndCycles = GameThreadCycles();
        const double window = ms(now - times.windowStart);
        if (window >= 2000.0 && times.frames > 0) {
            const double n = times.frames;
            uint64_t gxNanos = 0, lockNanos = 0, draws = 0;
            AuroraTakeGxStats(&gxNanos, &lockNanos, &draws);
            uint64_t copies = 0, creates = 0;
            AuroraTakeCopyStats(&copies, &creates);
            RT_LOGF(RT_TAG_VI,
                    "fps %.1f: game %.2f ms (gx %.2f ms, lock wait %.2f ms, %.0f draws, %.1f copies, %.1f new copy "
                    "textures), end_frame %.2f ms, pace %.2f ms, worst frame %.1f ms, jitter %.2f ms, %d over 20 ms\n",
                    n * 1000.0 / window, times.gameMs / n, gxNanos / 1e6 / n, lockNanos / 1e6 / n, draws / n,
                    copies / n, creates / n, times.endFrameMs / n, times.paceMs / n, times.worstMs,
                    std::sqrt(std::max(0.0, times.sumSq / n - (window / n) * (window / n))), times.slow);
            RT_LOGF(RT_TAG_VI, "game thread: %.3fM cycles per frame in its game share (%d frames)\n",
                    times.gameCycles / 1e6 / n, times.frames);
            RT_LOGF(RT_TAG_VI, "aurora: %.1f draw commands (unmerged), %.1f merged primitives per frame\n",
                    s_frameUnmergedDraws / n, s_frameMergedDraws / n);
            s_frameUnmergedDraws = s_frameMergedDraws = 0;
            G3dNativeLogStats(n);
            GameNativesLogStats(n);
            static uint64_t lastInstructions = 0;
            const uint64_t instructions = PpcInterpreter::InstructionCount();
            RT_LOGF(RT_TAG_VI, "interpreter: %.2fM instructions per frame\n", (instructions - lastInstructions) / 1e6 / n);
            lastInstructions = instructions;
            if (aurora_get_frame_interpolation_fps() != 0) {  // what the screen shows vs the 60 Hz game
                AuroraPresentTiming present{};
                aurora_get_present_timing(&present);
                AuroraFrameInterpolationDiagnostics fi{};
                aurora_get_frame_interpolation_diagnostics(&fi);
                RT_LOGF(RT_TAG_VI, "interp: displayed %.1f fps (motion %.1f), target %u, slots %u/%u, matched %u/%u of %u draws, "
                        "eligible %u, low-match %llu/%llu frames, reductions %llu, late drops %llu\n",
                        present.framesPerSecond, present.effectiveFramesPerSecond, fi.targetFps, fi.activeSamples,
                        fi.targetSamples, fi.matches, fi.matchable, fi.candidates, fi.eligible,
                        (unsigned long long)fi.framesLowMatch, (unsigned long long)fi.framesSealed,
                        (unsigned long long)fi.slotReductions, (unsigned long long)fi.lateSealDrops);
            }
            {
                // Frame latency (a game frame ready -> its own image's present call), Predict's counters, and the cost:
                // the seal's interpolation work and the slots' encode per game frame, the whole process's CPU time
                // per presented frame.
                AuroraFrameInterpolationDiagnostics d{};
                aurora_get_frame_interpolation_diagnostics(&d);
                AuroraPresentTiming pt{};
                aurora_get_present_timing(&pt);
                static AuroraFrameInterpolationDiagnostics last{};
                static uint64_t lastCpu100ns = 0, lastPresents = 0;
                uint64_t cpu100ns = 0;
#if defined(_WIN32)
                FILETIME created{}, exited{}, kernel{}, user{};
                if (::GetProcessTimes(::GetCurrentProcess(), &created, &exited, &kernel, &user)) {
                    cpu100ns = ((uint64_t(kernel.dwHighDateTime) << 32) | kernel.dwLowDateTime) +
                               ((uint64_t(user.dwHighDateTime) << 32) | user.dwLowDateTime);
                }
#elif !defined(__SWITCH__)
                rusage usage{};
                if (::getrusage(RUSAGE_SELF, &usage) == 0) {
                    cpu100ns = (uint64_t(usage.ru_utime.tv_sec) + uint64_t(usage.ru_stime.tv_sec)) * 10000000ull +
                               (uint64_t(usage.ru_utime.tv_usec) + uint64_t(usage.ru_stime.tv_usec)) * 10ull;
                }
#endif
                const uint64_t frames = d.frameLatencyCount - last.frameLatencyCount;
                const uint64_t encoded = d.encodedFrames - last.encodedFrames;
                const uint64_t presents = pt.totalPresentCount - lastPresents;
                const uint64_t draws = (d.predictDraws - last.predictDraws) + (d.predictHeld - last.predictHeld);
                RT_LOGF(RT_TAG_VI,
                        "frames: %s at %u fps, frame latency %.2f ms (%llu frames, max since start %.2f), seal %.3f ms + "
                        "encode %.3f ms per game frame, process CPU %.2f ms per presented frame (%.1f presented/s), "
                        "predict held %llu of %llu draws, glide %llu draws in %llu frames (largest %.2f), rollback frames "
                        "%llu, camera jolt frames %llu, dropped for a newer frame %llu\n",
                        d.mode == AURORA_FRAME_INTERPOLATION_PREDICT ? "predict" : "interpolate", d.targetFps,
                        frames ? (d.frameLatencyNanos - last.frameLatencyNanos) / 1e6 / double(frames) : 0.0,
                        (unsigned long long)frames, d.frameLatencyMaxNanos / 1e6, (d.sealNanos - last.sealNanos) / 1e6 / n,
                        encoded ? (d.encodeNanos - last.encodeNanos) / 1e6 / double(encoded) : 0.0,
                        presents ? (cpu100ns - lastCpu100ns) / 1e4 / double(presents) : 0.0, presents * 1000.0 / window,
                        (unsigned long long)(d.predictHeld - last.predictHeld), (unsigned long long)draws,
                        (unsigned long long)(d.glideDraws - last.glideDraws),
                        (unsigned long long)(d.glideFrames - last.glideFrames), d.glideLargest,
                        (unsigned long long)(d.discontinuousFrames - last.discontinuousFrames),
                        (unsigned long long)(d.joltFrames - last.joltFrames),
                        (unsigned long long)(d.supersededJobs - last.supersededJobs));
                last = d;
                lastCpu100ns = cpu100ns;
                lastPresents = pt.totalPresentCount;
            }
            times = FrameTimes{};
            times.windowStart = now;
            times.lastPresentEnd = now;
            times.lastPresentEndCycles = GameThreadCycles();
        }
    }
    if (presentedXfb) TickPacingWindow();
    settings_overlay::AdvancePresentedFrame();
    FinishEndedFrame(presentedXfb);
}

// The display cadence (aurora_take_pacing_stats) in windows of about two seconds: a `pacing:` line each with
// NSMBW_LOG_FPS, and the totals since the last VI_HLE_DisplayReport reset (a match's, for its log line).
namespace {
struct DisplayTotals {
    double seconds = 0, shown = 0, uneven = 0;
    uint64_t presents = 0, frames = 0, alone = 0, lateSlots = 0, superseded = 0, queueDrops = 0, holds = 0;
    double holdMsSum = 0, holdMsMax = 0, intervals = 0, intervalSum = 0, intervalSq = 0, intervalMax = 0;
    uint64_t intervalsOff = 0;
    double refreshHz = 0;
};
std::mutex s_displayTotalsMutex;
DisplayTotals s_displayTotals;
}  // namespace

static void TickPacingWindow() {
    static Clock::time_point s_windowStart = Clock::now();
    const Clock::time_point now = Clock::now();
    if (now - s_windowStart < std::chrono::seconds(2)) return;
    s_windowStart = now;
    AuroraPacingStats p{};
    aurora_take_pacing_stats(&p);
    {
        std::lock_guard<std::mutex> lock(s_displayTotalsMutex);
        DisplayTotals& t = s_displayTotals;
        t.seconds += p.seconds;
        t.presents += p.presents;
        t.frames += p.frames;
        t.alone += p.framesAlone;
        t.lateSlots += p.lateSlots;
        t.superseded += p.superseded;
        t.queueDrops += p.queueDrops;
        t.holds += p.holds;
        t.holdMsSum += p.holdMsSum;
        t.holdMsMax = std::max(t.holdMsMax, p.holdMsMax);
        const double n = p.frames > 1 ? double(p.frames - 1) : 0.0;
        t.intervals += n;
        t.intervalSum += p.frameIntervalMs * n;
        t.intervalSq += (p.frameIntervalSdMs * p.frameIntervalSdMs + p.frameIntervalMs * p.frameIntervalMs) * n;
        t.intervalMax = std::max(t.intervalMax, p.frameIntervalMaxMs);
        t.intervalsOff += p.frameIntervalsOff;
        const double shown = p.shownPerSecond * p.seconds;
        t.shown += shown;
        t.uneven += p.unevenShare * shown;
        t.refreshHz = p.refreshHz;
    }
    if (LogFpsEnabled()) {
        RT_LOGF(RT_TAG_VI,
                "pacing: %.1f s, %llu presents (%llu game frames, %llu without inserted frames), frame to frame %.2f ms "
                "sd %.2f max %.1f (%llu over 2 ms off), held %llu (avg %.2f max %.2f ms), late inserted %llu, "
                "superseded %llu, queue drops %llu; at %.0f Hz shown %.1f/s, uneven %.1f%%\n",
                p.seconds, (unsigned long long)p.presents, (unsigned long long)p.frames,
                (unsigned long long)p.framesAlone, p.frameIntervalMs, p.frameIntervalSdMs, p.frameIntervalMaxMs,
                (unsigned long long)p.frameIntervalsOff, (unsigned long long)p.holds,
                p.holds ? p.holdMsSum / double(p.holds) : 0.0, p.holdMsMax, (unsigned long long)p.lateSlots,
                (unsigned long long)p.superseded, (unsigned long long)p.queueDrops, p.refreshHz, p.shownPerSecond,
                100.0 * p.unevenShare);
    }
}

void VI_HLE_DisplayReport(char* out, size_t size, bool reset) {
    std::lock_guard<std::mutex> lock(s_displayTotalsMutex);
    const DisplayTotals& t = s_displayTotals;
    const double mean = t.intervals > 0 ? t.intervalSum / t.intervals : 0.0;
    const double sd = t.intervals > 0 ? std::sqrt(std::max(0.0, t.intervalSq / t.intervals - mean * mean)) : 0.0;
    std::snprintf(out, size,
                  "recomp display: %.1f s, %llu presents (%.1f/s), %llu game frames (%llu without inserted frames), "
                  "frame to frame %.2f ms sd %.2f max %.1f (%llu over 2 ms off), held %llu (avg %.2f max %.2f ms), "
                  "late inserted %llu, superseded %llu, queue drops %llu; at %.0f Hz shown %.1f/s, uneven %.1f%%",
                  t.seconds, (unsigned long long)t.presents, t.seconds > 0 ? double(t.presents) / t.seconds : 0.0,
                  (unsigned long long)t.frames, (unsigned long long)t.alone, mean, sd, t.intervalMax,
                  (unsigned long long)t.intervalsOff, (unsigned long long)t.holds,
                  t.holds ? t.holdMsSum / double(t.holds) : 0.0, t.holdMsMax, (unsigned long long)t.lateSlots,
                  (unsigned long long)t.superseded, (unsigned long long)t.queueDrops, t.refreshHz,
                  t.seconds > 0 ? t.shown / t.seconds : 0.0, t.shown > 0 ? 100.0 * t.uneven / t.shown : 0.0);
    if (reset) s_displayTotals = DisplayTotals{};
}

// -----------------------------------------------------------------------------
// VI_HLE_SetXfbReady - Called by GXCopyDisp to signal EFB->XFB copy completed.
// This marks that we now have valid framebuffer data to present.
// -----------------------------------------------------------------------------
void VI_HLE_SetXfbReady(uint32_t xfbAddr) {
    static uint32_t seen[4] = {};
    for (uint32_t& s : seen) {
        if (s == xfbAddr) break;
        if (s == 0) {
            s = xfbAddr;
            RT_LOGF(RT_TAG_VI, "XFB at 0x%08X\n", xfbAddr);
            break;
        }
    }
    std::lock_guard<GuestThreadGuard> lock(g_viGuard);
    g_vi.hasValidXfb = true;
    g_vi.readyXfb = xfbAddr;
    if (g_vi.currentFrameBuffer == 0 && g_vi.nextFrameBuffer == 0) {
        g_vi.currentFrameBuffer = xfbAddr;
        g_vi.nextFrameBuffer = xfbAddr;
        g_vi.pendingNextFrameBuffer = xfbAddr;
        WriteGuestStateLocked();
    } else if (g_vi.nextFrameBuffer != xfbAddr) {
        g_vi.nextFrameBuffer = xfbAddr;
        g_vi.pendingNextFrameBuffer = xfbAddr;
    }
}

// VIInit (0x801BC7A0) and its lower-level helper __VIInit (0x801BC5A0) both
// program MMIO at 0xCC0020xx on hardware. We skip all hardware access and seed
// the same defaults instead, so the two entry points share one body.
static void SeedViStateForInit(CpuContext* ctx, const char* who)
{
    RT_LOG(RT_TAG_VI) << who << " called: seeding VI state (HLE)" << std::endl;
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();
    }
    ViSetR3(ctx, 0);
}

extern "C" void VIInit_HLE(CpuContext* ctx)
{
    SeedViStateForInit(ctx, "VIInit_801b94a4");
}
PPC_NATIVE_OVERRIDE_VOID(801E83E4, VIInit_HLE, (CpuContext* ctx), (ctx));

extern "C" void __VIInit_HLE(CpuContext* ctx)
{
    SeedViStateForInit(ctx, "__VIInit_801b9294");
}
PPC_NATIVE_OVERRIDE_VOID(801E81D4, __VIInit_HLE, (CpuContext* ctx), (ctx));

// -----------------------------------------------------------------------------
// Helper stubs referenced by VIInit switch cases (case D variants).
// These are hardware-specific; treat as no-ops to keep control flow intact.
// -----------------------------------------------------------------------------
extern "C" void VIInit_caseD_0_HLE_801b9934(CpuContext* ctx)
{
    (void)ctx;
    RT_LOG(RT_TAG_VI) << "VIInit_caseD_0_801b9934 stubbed" << std::endl;
}

extern "C" void VIInit_caseD_1_HLE_801b993c(CpuContext* ctx)
{
    (void)ctx;
    RT_LOG(RT_TAG_VI) << "VIInit_caseD_1_801b993c stubbed" << std::endl;
}

extern "C" void VIInit_caseD_2_HLE_801b9944(CpuContext* ctx)
{
    (void)ctx;
    RT_LOG(RT_TAG_VI) << "VIInit_caseD_2_801b9944 stubbed" << std::endl;
}

// -----------------------------------------------------------------------------
// VISetPreRetraceCallback (0x801BC3E0)
// -----------------------------------------------------------------------------
extern "C" void VISetPreRetraceCallback_HLE(CpuContext* ctx)
{
    const uint32_t newCb = ctx ? ctx->gpr[3] : 0;
    uint32_t prev = 0;
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();
        prev = g_vi.preRetraceCallback;
        g_vi.preRetraceCallback = newCb;
        WriteGuestStateLocked();
    }
    ViSetR3(ctx, prev);
}
PPC_NATIVE_OVERRIDE_VOID(801E8034, VISetPreRetraceCallback_HLE, (CpuContext* ctx), (ctx));

// -----------------------------------------------------------------------------
// VISetPostRetraceCallback (0x801BC430)
// -----------------------------------------------------------------------------
extern "C" void VISetPostRetraceCallback_HLE(CpuContext* ctx)
{
    const uint32_t newCb = ctx ? ctx->gpr[3] : 0;
    uint32_t prev = 0;
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();
        prev = g_vi.postRetraceCallback;
        g_vi.postRetraceCallback = newCb;
        WriteGuestStateLocked();
    }
    ViSetR3(ctx, prev);
}
PPC_NATIVE_OVERRIDE_VOID(801E8078, VISetPostRetraceCallback_HLE, (CpuContext* ctx), (ctx));

// -----------------------------------------------------------------------------
// VIGetDTVStatus (0x801BE070)
// Reads DTV status from VI hardware (MMIO 0xCC00206E). Stub to "not ready".
// -----------------------------------------------------------------------------
extern "C" void VIGetDTVStatus_HLE(CpuContext* ctx)
{
    ViSetR3(ctx, 0); // return 0 -> not ready / disabled
}
PPC_NATIVE_OVERRIDE_VOID(801E9C9C, VIGetDTVStatus_HLE, (CpuContext* ctx), (ctx));

// -----------------------------------------------------------------------------
// VIConfigure & related helpers: translate GXRenderModeObj into guest globals.
// -----------------------------------------------------------------------------
extern "C" void VIConfigure_HLE(CpuContext* ctx)
{
    // One read of the guest GXRenderModeObj serves both the VI pending state and
    // aurora, rather than unpacking the same 0x39 bytes twice.
    const uint32_t renderModePtr = ctx ? ctx->gpr[3] : 0;
    GXRenderModeObj renderMode{};
    if (!ReadGuestRenderModeObj(renderModePtr, renderMode)) {
        RT_LOG(RT_TAG_VI) << "VIConfigure: invalid GXRenderModeObj pointer 0x"
                  << std::hex << renderModePtr << std::dec << std::endl;
        ViSetR3(ctx, 0);
        return;
    }

    const uint32_t decodedTvFormat =
        ExtractTvFormat(static_cast<uint32_t>(renderMode.viTVmode));
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();

        // Write to PENDING state - will be committed on next retrace after VIFlush
        g_vi.pendingTvFormat = decodedTvFormat;
        g_vi.pendingRetraceInterval = IntervalForFormat(g_vi.pendingTvFormat);
        g_vi.pendingRenderWidth =
            renderMode.viWidth != 0 ? renderMode.viWidth : renderMode.fbWidth;
        g_vi.pendingRenderHeight =
            renderMode.viHeight != 0 ? renderMode.viHeight : renderMode.xfbHeight;
        g_vi.pendingViXOrigin = renderMode.viXOrigin;
        g_vi.pendingViYOrigin = renderMode.viYOrigin;
        g_vi.pendingXfbWidth = renderMode.fbWidth;
        g_vi.pendingXfbHeight =
            renderMode.xfbHeight != 0 ? renderMode.xfbHeight : renderMode.efbHeight;
    }

    ::VIConfigure(&renderMode);

    ViSetR3(ctx, 0);
}
PPC_NATIVE_OVERRIDE_VOID(801E8DC8, VIConfigure_HLE, (CpuContext* ctx), (ctx));

extern "C" void VIFlush_HLE(CpuContext* ctx)
{
    uint32_t guestNextFb = 0;
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();

        if (g_vi.pendingNextFrameBuffer == 0) {
            try {
                guestNextFb = Memory::Read32(kViNextFrameBufferAddr);
            } catch (const Memory::AccessViolation&) {
                guestNextFb = 0;
            }
            if (guestNextFb == 0) {
                try {
                    guestNextFb = Memory::Read32(kViNextFrameBufferHwAddr);
                } catch (const Memory::AccessViolation&) {
                    guestNextFb = 0;
                }
            }
            if (guestNextFb != 0) {
                g_vi.pendingNextFrameBuffer = guestNextFb;
            }
        }
        
        // Arm only; the commit happens at the next retrace (see ViState).
        g_vi.flushArmed = true;
    }

    // NOTE: We do NOT set hasValidXfb here. Frame readiness is signaled ONLY by
    // GXCopyDisp (which sets hasValidXfb = true), as that's when the EFB->XFB
    // copy is complete and we have a valid frame to present.

    ViSetR3(ctx, 0);
}
PPC_NATIVE_OVERRIDE_VOID(801E98B0, VIFlush_HLE, (CpuContext* ctx), (ctx));

extern "C" void VISetNextFrameBuffer_HLE(CpuContext* ctx)
{
    const uint32_t fbPtr = ctx ? ctx->gpr[3] : 0;
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();
        // Write to PENDING state - will be committed on next retrace after VIFlush
        g_vi.pendingNextFrameBuffer = fbPtr;
        // Also update guest memory for SDK code that reads this directly
        WriteGuestStateLocked();
    }
    ViSetR3(ctx, 0);
    SaveStates::FrameBoundary();  // a save or load the player asked for: here, between two frames
    Gecko::RunVbiHook(ctx);  // a Gecko code handler hooked at this function's blr
}
PPC_NATIVE_OVERRIDE_VOID(801E99C4, VISetNextFrameBuffer_HLE, (CpuContext* ctx), (ctx));

extern "C" void VIGetNextFrameBuffer_HLE_801bab24(CpuContext* ctx)
{
    uint32_t fb = 0;
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();
        // Return PENDING value - what was set by VISetNextFrameBuffer
        fb = g_vi.pendingNextFrameBuffer;
    }
    ViSetR3(ctx, fb);
    VI_HLE_PollRetrace(ctx);
}

extern "C" void VISetBlack_HLE(CpuContext* ctx)
{
    const bool makeBlack = ctx ? (ctx->gpr[3] != 0) : false;
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();
        // Write to PENDING state - will be committed on next retrace after VIFlush
        g_vi.pendingBlack = makeBlack;
    }
    ViSetR3(ctx, 0);
}
PPC_NATIVE_OVERRIDE_VOID(801E9A30, VISetBlack_HLE, (CpuContext* ctx), (ctx));

extern "C" void VIGetRetraceCount_HLE(CpuContext* ctx)
{
    uint32_t count = 0;
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();
        count = g_vi.retraceCount;
    }
    ViSetR3(ctx, count);
    VI_HLE_PollRetrace(ctx);
}
PPC_NATIVE_OVERRIDE_VOID(801E9AA8, VIGetRetraceCount_HLE, (CpuContext* ctx), (ctx));

extern "C" void VIGetNextField_HLE(CpuContext* ctx)
{
    bool fieldOdd = false;
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();
        fieldOdd = g_vi.fieldOdd;
    }
    ViSetR3(ctx, fieldOdd ? 1 : 0);
    VI_HLE_PollRetrace(ctx);
}
PPC_NATIVE_OVERRIDE_VOID(801E9AB0, VIGetNextField_HLE, (CpuContext* ctx), (ctx));

extern "C" void VIGetCurrentLine_HLE(CpuContext* ctx)
{
    uint32_t height = 480;
    std::chrono::nanoseconds interval{16666us};
    Clock::time_point last;
    {
        std::lock_guard<GuestThreadGuard> lock(g_viGuard);
        EnsureInitializedLocked();
        height = g_vi.xfbHeight;
        interval = ActiveIntervalLocked();
        last = g_vi.lastRetrace;
    }
    auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - last);
    if (DetClock::Enabled()) {
        uint64_t lastTicks = 0;
        {
            std::lock_guard<GuestThreadGuard> lock(g_viGuard);
            lastTicks = g_vi.detLastRetraceTicks;
            // The deterministic field, not the display lock's (which differs from one PC to the next).
            interval = TimeBaseContract::TicksToDuration(DetIntervalTicks());
        }
        const uint64_t now = DetClock::Now();
        elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            TimeBaseContract::TicksToDuration(now > lastTicks ? now - lastTicks : 0));
    }
    uint32_t line = 0;
    if (interval.count() > 0 && height > 0) {
        const uint64_t scaled = static_cast<uint64_t>(elapsed.count()) * height;
        const uint64_t intervalUs = static_cast<uint64_t>(std::max<int64_t>(1, interval.count() / 1000));
        line = static_cast<uint32_t>(std::min<uint64_t>(height - 1, scaled / intervalUs));
    }
    ViSetR3(ctx, line);
}
PPC_NATIVE_OVERRIDE_VOID(801E9B4C, VIGetCurrentLine_HLE, (CpuContext* ctx), (ctx));

extern "C" void VIWaitForRetrace_HLE(CpuContext* ctx)
{
    CpuContext* cpu = ctx ? ctx : &GetPersistentCpuContext();
    
    if (Fiber::GuestFiberManager::IsInitialized()) {
        const int32_t irqState = OS__DisableInterrupts_HLE();
        uint32_t retraceCount = 0;
        {
            std::lock_guard<GuestThreadGuard> lock(g_viGuard);
            EnsureInitializedLocked();
            retraceCount = g_vi.retraceCount;
        }

        do {
            cpu->gpr[3] = kViRetraceQueueAddr;
            OSSleepThread_HLE(cpu);

            {
                std::lock_guard<GuestThreadGuard> lock(g_viGuard);
                EnsureInitializedLocked();
                if (g_vi.retraceCount != retraceCount) {
                    break;
                }
            }
        } while (true);

        OS__RestoreInterrupts_HLE(irqState);
    } else {
        std::chrono::nanoseconds interval{16666us};
        Clock::time_point target;
        {
            std::lock_guard<GuestThreadGuard> lock(g_viGuard);
            EnsureInitializedLocked();
            interval = ActiveIntervalLocked();
            target = g_vi.lastRetrace + interval;
        }

        const auto now = Clock::now();
        if (now < target) {
            SleepPreciselyUntil(target, true);
        }
        AdvanceRetrace(cpu, target, true);
    }
    ViSetR3(cpu, 0);
}
PPC_NATIVE_OVERRIDE_VOID(801E892C, VIWaitForRetrace_HLE, (CpuContext* ctx), (ctx));

// VIGetScanMode (SPM 0x8028211C): reads the VI clock/DTV registers on hardware. The host has no
// cable, so report interlaced (VI_INTERLACE = 0), the mode every NTSC console supports.
extern "C" uint32_t VIGetScanMode_HLE() { return 0; }
PPC_NATIVE_OVERRIDE(801E9C3C, VIGetScanMode_HLE, uint32_t, (), ());


uint32_t SpmPresentedFrames() { return g_spmFramesFn(); }
