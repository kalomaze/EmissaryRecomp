// Brawl Online's core in-process, the runtime side (brawl_online_bridge.h): guest memory, the CPU at
// the main loop's hooks, the deterministic clock and the pads for the core, and the loop driver.

#include "brawl_online_core.h"
#include "profile_flush.h"
#include "brawl_online_bridge.h"

#include "abi_bridge.h"
#include "audio_backend.h"
#include "brawl_dirty_memory.h"
#include "brawl_snapshot_store.h"
#include "brawl_write_watch.h"
#include "det_clock.h"
#include "env_utf8.h"
#include "display_settings.h"
#include "frame_input.h"
#include "game_switch.h"
#include "guest_code_patch.h"
#include "gx_guest_write.h"
#include "hle_stubs.h"
#include "hle/storage/sd_card.h"
#include "memory.h"
#include "memory_access.h"
#include "nand_path.h"
#include "save_states.h"
#include "settings_overlay.h"
#include "aurora_events.h"

#include <aurora/gfx.h>
#include "hle_stubs.h"

#include <cstdio>
#include <exception>
#if defined(__APPLE__)
// The Objective-C runtime's two calls used here, declared rather than included: <objc/objc.h>'s BOOL is not the Wii
// SDK's (dolphin/types.h), and this file sees both.
extern "C" struct objc_selector* sel_registerName(const char* name);
extern "C" void objc_msgSend();
#endif
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>
#include <unordered_map>
#include <atomic>
#include <chrono>
#include <thread>
#include <mutex>
#include <string>

#include <SDL3/SDL_keyboard.h>
#include <SDL3/SDL_properties.h>
#include <SDL3/SDL_video.h>
#include <dolphin/pad.h>
#include <dolphin/pad_b0xx.h>

void PAD_HLE_SampleLocalPads(FrameInput::GcPad* pads);
void PAD_HLE_PumpHostEvents();  // hle/input/pad.cpp: SDL's keyboard and controllers as they are now
extern std::atomic_bool g_auroraFrameActive;
extern "C" void aurora_gx_present_last_display_copy();
extern "C" void aurora_gx_sync();  // aurora.cpp: wait for Aurora's GX thread

namespace {

thread_local CpuContext* t_ctx = nullptr;
std::mutex s_regs_mutex;
std::map<const void*, CpuContext> s_saved_regs;

struct CtxScope {
    CpuContext* previous;
    explicit CtxScope(CpuContext* ctx) : previous(t_ctx) { t_ctx = ctx; }
    ~CtxScope() { t_ctx = previous; }
};

CpuContext& Ctx() {
    if (!t_ctx) {
        if (g_currentCpuContext) return *g_currentCpuContext;
        std::fputs("[brawl-online] core hook without a CPU context\n", stderr);
        std::abort();
    }
    return *t_ctx;
}

// The core's snapshots: the region set packed in physical order, its delta store and write tracking.
struct Snapshots {
    struct Backing { size_t offset, end; uint8_t* data; uint32_t guest; };
    std::vector<Backing> backing;
    size_t total = 0;
    std::unique_ptr<BrawlRollback::SnapshotStore> store;
    std::unique_ptr<BrawlRollback::WriteWatch> watch;
    int anchor = 0;
    std::unordered_map<int, uint32_t> markSequences;

    template <bool Write> void Transfer(size_t& cursor, size_t offset, uint8_t* bytes, size_t count) {
        auto at = backing.begin() + cursor;
        if (offset < at->offset || offset >= at->end)
            at = std::lower_bound(backing.begin(), backing.end(), offset,
                                  [](const Backing& r, size_t o) { return r.end <= o; });
        while (count) {
            if (at == backing.end() || offset < at->offset) throw std::runtime_error("snapshot outside packed memory");
            const size_t n = std::min(count, at->end - offset);
            uint8_t* guest = at->data + (offset - at->offset);
            if constexpr (Write) {
                std::memcpy(guest, bytes, n);
                GxGuestWrite::NoteRestoredRange(at->guest + uint32_t(offset - at->offset), uint32_t(n));
            } else {
                std::memcpy(bytes, guest, n);
            }
            bytes += n; offset += n; count -= n;
            if (count) ++at;
        }
        cursor = size_t(at - backing.begin());
    }
};
Snapshots s_snap;

}  // namespace

namespace BrawlOnlineBridge {

void SnapshotRegions(const uint32_t* addrs, const uint32_t* sizes, size_t count) {
    std::fprintf(stderr, "[brawl-online] snapshot regions: %zu\n", count);
    s_snap.watch.reset();
    s_snap.store.reset();
    s_snap.backing.clear();
    s_snap.total = 0;
    s_snap.anchor = 0;
    s_snap.markSequences.clear();
    BrawlDirtyMemory::MarksCleared();
    if (!count) return;
    s_snap.store = std::make_unique<BrawlRollback::SnapshotStore>();
#if MKW_FLAT_MEMORY
    s_snap.watch = std::make_unique<BrawlRollback::WriteWatch>(reinterpret_cast<uintptr_t>(MKW_FLAT_GUEST_BASE));
#elif MKW_LEAN_MEMORY
    s_snap.watch = std::make_unique<BrawlRollback::WriteWatch>(reinterpret_cast<uintptr_t>(MemoryInline::g_leanBase));
#else
    s_snap.watch = std::make_unique<BrawlRollback::WriteWatch>();
#endif
    BrawlDirtyMemory::hosts.push_back({reinterpret_cast<uintptr_t>(Memory::GetPointer(Memory::kMem1CachedBase, Memory::kMem1BankSize)), Memory::kMem1BankSize, Memory::kMem1CachedBase});
    BrawlDirtyMemory::hosts.push_back({reinterpret_cast<uintptr_t>(Memory::GetPointer(Memory::kMem2CachedBase, Memory::kMem2Size)), Memory::kMem2Size, Memory::kMem2CachedBase});
    for (size_t i = 0; i < count; ++i) {
        uint8_t* host = Memory::GetPointer(addrs[i], sizes[i]);
        s_snap.backing.push_back({s_snap.total, s_snap.total + sizes[i], host, addrs[i]});
        s_snap.watch->Add(host, sizes[i], s_snap.total, addrs[i]);
        s_snap.total += sizes[i];
    }
}

void SnapshotSave(int key) {
    auto& s = s_snap;
    if (!s.store) return;
    auto read = [cursor = size_t{0}](size_t offset, uint8_t* out, size_t n) mutable { s_snap.Transfer<false>(cursor, offset, out, n); };
    const std::vector<uint32_t> none;
    const bool initial = s.store->Empty();
    const auto& dirty = !initial ? s.watch->Capture(s.total, s.store->Jobs()) : none;
    s.store->Save(key, s.total, read, s.store->Empty() ? nullptr : &dirty, s.anchor);
    s.markSequences[key] = BrawlDirtyMemory::consumeSeq.load(std::memory_order_acquire);
    for (auto it = s.markSequences.begin(); it != s.markSequences.end();) {
        if (!s.store->Contains(it->first)) it = s.markSequences.erase(it);
        else ++it;
    }
    if (initial) s.watch->Enable();  // Capture already consumed subsequent saves' marks.
    s.anchor = key;
}

void SnapshotRestore(int key) {
    auto& s = s_snap;
    if (!s.store) return;
    // The restore rewrites guest memory that GX work already handed over may still read: the g3d native draw worker
    // replays deferred draws from resource display lists, vertex and matrix arrays in guest memory (g3d_native.cpp,
    // G3D_NATIVE_ASYNC=2), and only a GX sync orders those reads before the memory is reused. Without one, a rollback
    // every frame (the rollback benchmark's sync test) had the worker walk display lists of garbage length.
    // The store's own part of the restore goes first, while the GX thread may still be busy.
    s.store->PrepareRestore(key, s.anchor);
    aurora_gx_sync();
    BrawlDirtyMemory::MarksRestoring(s.markSequences.at(key));
    // the code caches compare what the restore wrote once it is done, also when it throws (MarksRestoring's contract)
    struct RestoreWritten {
        ~RestoreWritten() { BrawlDirtyMemory::MarksRestoreWritten(); }
    } restoreWritten;
    const auto& dirty = s.watch->Capture(s.total, s.store->Jobs());
    auto read = [cursor = size_t{0}](size_t offset, uint8_t* out, size_t n) mutable { s_snap.Transfer<false>(cursor, offset, out, n); };
    auto write = [cursor = size_t{0}](size_t offset, const uint8_t* in, size_t n) mutable { s_snap.Transfer<true>(cursor, offset, const_cast<uint8_t*>(in), n); };
    s.store->Restore(key, s.anchor, dirty, read, write);
    GxGuestWrite::BumpRestoredPages();  // what the restore rewrote, for the GX caches (gx_guest_write.h)
    // Capture consumed the marks; the direct restore copies do not set new ones.
    s.anchor = key;
}

uint8_t* GuestPointer(uint32_t addr, uint32_t size) {
    return Memory::Contains(addr, size) ? Memory::GetPointer(addr, size) : nullptr;
}
uint8_t* Mem1() { return Memory::GetPointer(Memory::kMem1CachedBase, Memory::kMem1Size); }
uint32_t Mem1Size() { return uint32_t(Memory::kMem1Size); }
uint8_t* Mem2() { return Memory::GetPointer(Memory::kMem2CachedBase, Memory::kMem2Size); }
uint32_t Mem2Size() { return uint32_t(Memory::kMem2Size); }
void MarkDirty(uint32_t addr, uint32_t size) { BrawlDirtyMemory::Mark(addr, size); }

uint32_t Gpr(int index) { return Ctx().gpr[index]; }
void SetGpr(int index, uint32_t value) { Ctx().gpr[index] = value; }
void SetLr(uint32_t value) { Ctx().lr = value; }
void SaveRegs(const void* key) {
    std::lock_guard lock(s_regs_mutex);
    s_saved_regs[key] = Ctx();
}
void RestoreRegs(const void* key) {
    std::lock_guard lock(s_regs_mutex);
    const auto it = s_saved_regs.find(key);
    if (it != s_saved_regs.end()) Ctx() = it->second;
}

void DumpGuestCpu() {
    const CpuContext* c = t_ctx ? t_ctx : g_currentCpuContext;
    if (!c) { std::fputs("[brawl-online] no guest CPU on this thread\n", stderr); return; }
    std::fprintf(stderr, "[brawl-online] guest pc %08x lr %08x ctr %08x cr %08x\n", c->pc, c->lr, c->ctr, PpcGetCr(c));
    for (int i = 0; i < 32; i += 8)
        std::fprintf(stderr, "[brawl-online]  r%-2d %08x %08x %08x %08x %08x %08x %08x %08x\n", i, c->gpr[i], c->gpr[i + 1],
                     c->gpr[i + 2], c->gpr[i + 3], c->gpr[i + 4], c->gpr[i + 5], c->gpr[i + 6], c->gpr[i + 7]);
    std::fflush(stderr);
}

uint64_t TimeBase() { return DetClock::Now(); }
void SetResimulating(bool active) {
    static bool s_active = false;
    if (s_active && !active) VI_HLE_NoteRollback();
    s_active = active;
    DetClock::SetRollbackResimulating(active);
    // Keep rerun frame boundaries/readbacks, but do not display their stale images.
    // The harness rollback path uses the same VI suppression.
    VI_HLE_SetPresentSuppressed(active);
}
void ResetPacing() { DetClock::ResetPacing(); }
void SetSpeed(double factor) { DetClock::SetSpeed(factor); }
void AdvancePacing(int64_t ns) { DetClock::AdvanceSchedule(std::chrono::nanoseconds(ns)); }
void BeginBurst() { DetClock::BeginRollbackBurst(); }
void SetLoadWait(bool waiting) {
    DetClock::SetLoadWait(waiting);
    Audio_HLE_SetLoadWait(waiting);
}
void SetBootFastForward(bool on, uint64_t until_ticks) { DetClock::SetBootFastForward(on, until_ticks); }
void SetAudioWaits(bool wait) { Audio_HLE_SetRollbackWaits(wait); }
void AddAudioPause(int64_t ticks) { Audio_HLE_AddRollbackPause(ticks); }
double SetAudioMuted(bool muted) {
    static uint64_t s_mutedBefore = 0;
    const AudioHleStats a = Audio_HLE_Stats();
    Audio_HLE_SetOutputMuted(muted);
    if (muted) {
        s_mutedBefore = a.muted;
        return 0.0;
    }
    return double((a.muted - s_mutedBefore) * a.blockTicks) / 60'750'000.0;
}
bool ScheduledHostTime(int64_t* steady_ns) {
    std::chrono::steady_clock::time_point due;
    if (!DetClock::ScheduledRealTime(&due)) return false;
    *steady_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(due.time_since_epoch()).count();
    return true;
}
void SleepUntilNs(int64_t steady_ns) {
    DetClock::SleepUntilPrecise(std::chrono::steady_clock::time_point(
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::nanoseconds(steady_ns))));
}
int64_t TakeMaxBehindNs() { return DetClock::TakeMaxBehind().count(); }

namespace {
struct PacingMark {
    bool on = false;
    std::chrono::steady_clock::time_point real{};
    uint64_t ticks = 0, sleptNs = 0;
    DetClock::PacingStats stats;
    AudioHleStats audio;
    AudioBackend::Stats output;
};
PacingMark s_pacingMark;
std::chrono::nanoseconds PacedLead() { return std::chrono::nanoseconds(CorePacedSleepLeadNs()); }
}  // namespace

void SetPresentPacing(bool on, bool lead) {
    DetClock::SetPresentPacing(on, on && lead ? &PacedLead : nullptr);
    if (on && !s_pacingMark.on) {
        DetClock::ResetSpeedRange();
        AudioBackend::Instance().ResetRateRange();
        char discard[8];
        VI_HLE_DisplayReport(discard, sizeof discard, true);
        s_pacingMark = {true, std::chrono::steady_clock::now(), DetClock::Now(), DetClock::PacingNanoseconds(), DetClock::Stats(),
                        Audio_HLE_Stats(), AudioBackend::Instance().GetStats()};
    } else if (!on)
        s_pacingMark.on = false;
}

void DisplayReport(char* out, size_t size) { VI_HLE_DisplayReport(out, size, true); }

void PacingReport(char* out, size_t size) {
    // Since the match's pacing went on: the emulated time against the real time it took (a timeline running slow or
    // fast shows here), the time spent waiting for the schedule, and the pacing's own events.
    const auto& m = s_pacingMark;
    const auto s = DetClock::Stats();
    const double real = std::chrono::duration<double>(std::chrono::steady_clock::now() - m.real).count();
    // Rollback re-runs move the timeline on without real time of their own: they are left out of the comparison.
    const double rerun = double(s.resimTicks - m.stats.resimTicks) / 60'750'000.0;
    const double emulated = double(DetClock::Now() - m.ticks) / 60'750'000.0 - rerun;
    std::snprintf(out, size,
                  "recomp pacing: emulated %.3f s in %.3f s real (%.3f%%; re-runs %.3f s more), waited %.3f s for the "
                  "schedule, speed [%.4f, %.4f], schedule advances %llu, re-anchored %llu times (over 100 ms behind), "
                  "rollback bursts %llu, waits a coming rollback ended early %llu",
                  emulated, real, real > 0 ? 100.0 * emulated / real : 0.0, rerun,
                  double(DetClock::PacingNanoseconds() - m.sleptNs) / 1e9, s.speedMin, s.speedMax,
                  (unsigned long long)(s.advances - m.stats.advances), (unsigned long long)(s.reanchors - m.stats.reanchors),
                  (unsigned long long)(s.bursts - m.stats.bursts), (unsigned long long)(s.leadWakes - m.stats.leadWakes));
}

void AudioReport(char* out, size_t size) {
    // Since the match's pacing went on: the AI DMA blocks played against the shown timeline (the timeline less the
    // re-runs and the load waits: what the audio has to follow), the blocks held for re-runs against the re-runs' own
    // time, those played while a re-run ran, and what the output queue did (its latency, blocks it dropped as full,
    // the times the device ran dry and how much silence that was, the silence that filled the queue again after, the
    // times it was cut back to its target and the sound that skipped, the playback rate's range, and the gaps whose
    // edges were faded: audio_backend.cpp).
    const auto& m = s_pacingMark;
    const AudioHleStats a = Audio_HLE_Stats();
    const AudioBackend::Stats o = AudioBackend::Instance().GetStats();
    const double tps = 60'750'000.0;
    const double block = double(a.blockTicks) / tps;
    const uint64_t played = a.played - m.audio.played, rerunsHeld = a.heldForReruns - m.audio.heldForReruns,
                   loadsHeld = a.heldInLoadWaits - m.audio.heldInLoadWaits;
    const double rerun = double(DetClock::Stats().resimTicks - m.stats.resimTicks) / tps;
    const double shown = double(DetClock::Now() - m.ticks) / tps - rerun - double(loadsHeld) * block;
    const uint64_t offered = o.blocks - m.output.blocks;
    const double perMs = o.bytesPerSecond ? 1000.0 / o.bytesPerSecond : 0.0;
    std::snprintf(out, size,
                  "recomp audio: played %llu blocks (%.3f s) for %.3f s shown (%.2f%%), held %llu for re-runs (%.3f s; "
                  "re-runs %.3f s), %llu in load waits, %llu played during re-runs, %llu muted; output queue avg %.1f ms, "
                  "max %.1f ms, %llu of %llu blocks dropped (full), ran dry %llu times (%.1f ms short), refilled %.1f ms, "
                  "trimmed %llu times (%.1f ms), rate [%.4f, %.4f], faded %llu gap edges",
                  (unsigned long long)played, double(played) * block, shown,
                  shown > 0 ? 100.0 * double(played) * block / shown : 0.0, (unsigned long long)rerunsHeld,
                  double(rerunsHeld) * block, rerun, (unsigned long long)loadsHeld,
                  (unsigned long long)(a.playedInReruns - m.audio.playedInReruns),
                  (unsigned long long)(a.muted - m.audio.muted),
                  offered ? double(o.queuedBytesSum - m.output.queuedBytesSum) / double(offered) * perMs : 0.0,
                  double(o.queuedBytesMax) * perMs, (unsigned long long)(o.dropped - m.output.dropped),
                  (unsigned long long)offered, (unsigned long long)(o.ranDry - m.output.ranDry),
                  double(o.shortBytes - m.output.shortBytes) * perMs, double(o.refillBytes - m.output.refillBytes) * perMs,
                  (unsigned long long)(o.trims - m.output.trims), double(o.trimmedBytes - m.output.trimmedBytes) * perMs,
                  double(o.rateMin), double(o.rateMax), (unsigned long long)(o.fadedEdges - m.output.fadedEdges));
}

Pad LocalPad(int chan) {
    // A look (the core's read after a rollback): what the game would read now, changing nothing; while a test
    // script drives the pads, the latched read.
    // SDL's events first, as the loop top's read does (FrameInput::Relatch): the keyboard's keys are as of the last
    // pump, which here is that loop top's, before the rollback's re-runs: the early read this one replaces.
    PAD_HLE_PumpHostEvents();
    FrameInput::GcPad pads[4]{};
    if (!FrameInput::PeekLocal(pads)) pads[chan & 3] = FrameInput::Get(uint32_t(chan & 3)).pad;
    const auto& p = pads[chan & 3];
    return {p.connected, p.button, p.stickX, p.stickY, p.substickX, p.substickY, p.triggerL, p.triggerR};
}

void ScreenMessage(const char* text, uint32_t, uint32_t) { std::fprintf(stderr, "[brawl-online] %s\n", text); }

namespace {
std::atomic<bool> s_leaveHeld{false};
std::atomic<int64_t> s_leaveReadNs{0};
int64_t SteadyNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace

void StandStill() {
    // As netplay_ui's OnSessionStall: at most about 60 presents a second while nothing moves.
    static int64_t last = 0;
    const int64_t now = SteadyNs();
    if (now - last < 15'000'000) return;
    last = now;
    UpdateAuroraAndProcessEvents();
    // The controllers as the game would read them (the harness's pads while it drives the game, at
    // rest while an overlay owns input): the game's pad thread stands still with it, so they are read
    // here (SampleLocal notes START / B for LeaveButtonsHeld, as at every retrace).
    (void)FrameInput::SampleLocal();
    if (g_auroraFrameActive.load(std::memory_order_acquire)) {
        aurora_gx_present_last_display_copy();  // the last picture, not the empty frame buffer
        settings_overlay::Draw();
        VI_HLE_PresentFrame(/*presentedXfb=*/false, /*paceToRetrace=*/false);
    }
}

void NoteLeaveButtons(const FrameInput::Frame& frame) {
    bool held = false;
    for (const FrameInput::Remote& r : frame) {
        if (r.pad.connected && (r.pad.button & (0x1000u | 0x0200u)) != 0) held = true;  // START, B
        if (r.connected && (r.sample.hold & (0x0400u | 0x0010u)) != 0) held = true;     // B, PLUS
    }
    s_leaveHeld.store(held, std::memory_order_relaxed);
    s_leaveReadNs.store(SteadyNs(), std::memory_order_release);
}

bool LeaveButtonsHeld() {
    const int64_t at = s_leaveReadNs.load(std::memory_order_acquire);
    return at != 0 && SteadyNs() - at < 250'000'000 && s_leaveHeld.load(std::memory_order_relaxed);
}
float DrawAspect() { return DisplaySettings::PictureAspect(); }

bool SceneName(char* out, size_t size) {
    const std::string name = SaveStates::SceneName();
    if (size == 0 || name.size() >= size) return false;
    std::memcpy(out, name.c_str(), name.size() + 1);
    return true;
}
bool SdCardImage(char* out, size_t size) {
    const std::string path = SdCard::PlainImagePath();
    if (path.empty() || path.size() >= size) return false;
    std::memcpy(out, path.c_str(), path.size() + 1);
    return true;
}

void SdCardStamp(const char* card, char* out, size_t size) {
    if (size != 0) std::snprintf(out, size, "%s", SdCard::OverlayStamp(card).c_str());
}

bool BrawlSaveDir(char* out, size_t size) {
    const std::string own = EnvUtf8::Get("BRAWL_SAVE_DIR");  // (nand_fs.cpp: a drive without links)
    const std::filesystem::path dir = own.empty()
        ? RuntimeNandPath::DiscoverNandRootPath() / "title" / "00010000" / "52534245" / "data"
        : std::filesystem::u8path(own);
    const std::u8string text = dir.generic_u8string();
    if (size == 0 || text.size() >= size) return false;
    std::memcpy(out, text.data(), text.size());
    out[text.size()] = ' ';
    return true;
}

int ProfileDelayFrames() { return GX_HLE_PresentsAtFrameEnd() && DetClock::LoopTopPacingOn() ? 1 : 0; }

void SetFrameEndPresent(bool on) {
    if (on != DetClock::FrameEndPresent())
        RT_LOGF(RT_TAG_RUNTIME, "frame-end present %s\n", on ? "on" : "off: an older replay plays as it was recorded");
    DetClock::SetFrameEndPresent(on);
}

void StallReport(char* out, size_t size) {
    // Any thread: the deterministic clock is an atomic, the scheduler's words are guest memory. The
    // emulated time moves while guest threads wait in the scheduler (which paces it to real time) and
    // stands still while guest code runs or the game's thread is held in host code; the idle context
    // current means no guest thread could run. Each report says how far it moved since the last one.
    static std::atomic<uint64_t> s_lastTicks{0};
    static std::atomic<int64_t> s_lastNs{0};
    const auto be32 = [](uint32_t addr) -> uint32_t {
        const uint8_t* p = GuestPointer(addr, 4);
        return p ? (uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | uint32_t(p[3])) : 0;
    };
    const uint64_t ticks = DetClock::Now();
    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch()).count();
    const uint64_t lastTicks = s_lastTicks.exchange(ticks);
    const int64_t lastNs = s_lastNs.exchange(ns);
    constexpr double kTicksPerSecond = 60'750'000.0;
    char moved[96] = "";
    if (lastNs != 0 && ns - lastNs < 60'000'000'000LL && ticks >= lastTicks)
        std::snprintf(moved, sizeof moved, " (%.2f s in the last %.1f s)", double(ticks - lastTicks) / kTicksPerSecond,
                      double(ns - lastNs) / 1e9);
    const uint32_t current = be32(0x800000D4u);  // OSCurrentContext
    const uint32_t running = be32(0x800000E4u);  // the running thread's context
    const uint32_t queued = be32(0x805A06F8u);   // RunQueueBits
    std::snprintf(out, size, "recomp: emulated time %.3f s%s, %s, running thread %08x, run queue bits %08x",
                  double(ticks) / kTicksPerSecond, moved,
                  current == 0x804DD970u ? "the scheduler idles (no guest thread can run)" : "a guest thread runs",
                  running, queued);
}
void StopGame() {
    // As Dolphin's Core::Stop: the core's parts are told it stops (the stopping callbacks: replays finished, the
    // session closed), on a thread of its own so a caller holding one of the core's locks never waits on itself;
    // then the program ends without running static destructors. exit() from here raced aurora's GX and render
    // threads, which still ran, through the destructors (heap corruption, 0xc0000374, seen after a session ended).
    // The core's log flushes every line. If the stop hangs, the program ends after 5 seconds anyway.
    static std::atomic<bool> stopping{false};
    if (stopping.exchange(true)) return;
    std::fputs("[brawl-online] the core stops the game\n", stderr);
    std::thread([] {
        std::this_thread::sleep_for(std::chrono::seconds(5));
        std::fputs("[brawl-online] the stop took over 5 s: ending now\n", stderr);
        std::fflush(nullptr);
        std::_Exit(0);
    }).detach();
    std::thread([] {
        BrawlOnlineCore::Shutdown();
        FlushTrainingProfile();
        std::fflush(nullptr);
        std::_Exit(0);
    }).detach();
}

}  // namespace BrawlOnlineBridge

namespace BrawlOnlineCore {

namespace B = BrawlOnlineBridge;

bool Enabled() {
    static const bool on = std::getenv("BRAWL_ONLINE_CORE") != nullptr;
    return on;
}

namespace {
void StartInputSampler();  // the input sampler thread, below
void StopInputSampler();
}  // namespace

void Start() {
    if (!Enabled()) return;
    // An exception nothing catches (the snapshot store's own checks among them) says what it was.
    std::set_terminate([] {
        try {
            if (auto e = std::current_exception()) std::rethrow_exception(e);
            std::fputs("[brawl-online] terminate without an exception\n", stderr);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[brawl-online] uncaught exception: %s\n", e.what());
        } catch (...) {
            std::fputs("[brawl-online] uncaught exception of an unknown type\n", stderr);
        }
        std::fflush(stderr);
        std::abort();
    });
    DetClock::Enable();
    DetClock::SetWaitHook(&SampleForSuggestions);
    // The core's loop top, frame end and loop end are pcs of the main loop. Project+'s codes and its mods' patch that
    // function, so it ran in the interpreter there; Brawl Minus's do not, and the core never ran.
    GuestCodePatch::InterpretForHooks(0x80016F8Cu, "Brawl Online's main loop hooks");
    // The sound hooks act at pcs inside these two (SoundHook): they run in the interpreter, as a mod's patched code does.
    GuestCodePatch::InterpretForHooks(0x801C9950u, "Brawl Online's sound hooks: SoundArchivePlayer::detail_SetupSound");
    GuestCodePatch::InterpretForHooks(0x801BC684u, "Brawl Online's sound hooks: BasicSound::Stop");
    // In UTF-8, as the core takes every path (env_utf8.h; bug report #641).
    B::CoreStart(EnvUtf8::Get("BRAWL_ONLINE_CORE").c_str(), EnvUtf8::Get("BRAWL_ONLINE_REPLAY_COMM").c_str());
    StartInputSampler();
}

void Shutdown() {
    if (!Enabled()) return;
    StopInputSampler();
    B::CoreShutdown();
}

namespace {
// BRAWL_LATENCY_TRACE=<file> (measurement): a line per loop top that reads the controllers in a match ("R <ns>", after
// its pacing wait) and per presented frame ("P <ns> <1: the pass's own picture, 0: the one before>"), steady clock. A
// picture of the frame whose controllers were read at an R line is shown at the next P line with 1, or at the P line
// after the next R line with 0.
FILE* LatencyTrace() {
    static FILE* file = [] {
        const char* path = std::getenv("BRAWL_LATENCY_TRACE");
        return path != nullptr && *path != '\0' ? std::fopen(path, "w") : nullptr;
    }();
    return file;
}
long long SteadyNanos(std::chrono::steady_clock::time_point t) {
    return static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count());
}
}  // namespace

// Hidden re-runs. The core already skips the drawing of a rollback's re-runs that only another re-run follows (its
// ResimHide: gfSceneRoot's layers neither drawn nor copied, no shadows), since their pictures are never shown. With the
// early present (gx_copy.cpp) no re-run's picture is shown, the last one's included (the presented pass shows its own),
// so the runtime hides that one too, the same way. Not while frame interpolation is on: it predicts the frame after a
// rollback from the last re-run's drawing. Not in a replay (the core hides nothing there: its seeks show frames), nor
// with the core's PPR_GPRB_RESIM_HIDE=0. The bits are put back at the next loop top, before the core saves or loads
// anything; a pass the core hid already has them clear and records nothing here.
// Nor while the game draws with the EFB copy of the frame before (CopiesCarried): Pokemon Stadium 2's big screen shows
// the fighters from it. With the last re-run hidden that copy was still the last presented frame's, drawn from the
// inputs the rollback had just corrected, so the screen showed the wrong picture after every correction (Brawl Online
// bug report #1256).
extern "C" uint32_t aurora_carried_copy_samples();  // gx.cpp: draws so far with a copy a recent earlier frame made
namespace {
constexpr uint32_t kSceneRoot = 0x8059FF80u;   // g_gfSceneRoot (.sbss)
constexpr uint32_t kLayerFlags = 0x399u;        // per layer, kLayerStride apart: kLayerDraw
constexpr uint32_t kLayerStride = 0x18u;
constexpr int kLayers = 9;
constexpr uint8_t kLayerDraw = 0x80u;
constexpr uint32_t kRootShadow = 0x464u;        // kShadowOn
constexpr uint8_t kShadowOn = 0x40u;
constexpr uint32_t kLayerCopy = 0x4F8u;         // per layer {u8 on, s8 gfCopyEFBMgr slot}
constexpr uint8_t kNoCopy = 0xFFu;

struct HiddenByte {
    uint32_t addr;
    uint8_t before, written;
};
std::array<HiddenByte, 2 * kLayers + 1> s_hidden;
int s_hiddenCount = 0;

bool HideRerunsOn() {
    static const bool on = [] {
        const char* v = std::getenv("PPR_GPRB_RESIM_HIDE");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

void WriteHidden(uint32_t addr, uint8_t before, uint8_t value) {
    s_hidden[size_t(s_hiddenCount++)] = {addr, before, value};
    Memory::Write8(addr, value);
    BrawlDirtyMemory::Mark(addr, 1);
}

// Whether a draw used an earlier frame's EFB copy in the last passes. Every pass asks, re-run or not. Kept for a while:
// hidden passes draw nothing with it, and the GX thread runs behind this one.
bool CopiesCarried() {
    constexpr int kKeepPasses = 120;
    static uint32_t seen = 0;
    static int left = 0;
    if (const uint32_t now = aurora_carried_copy_samples(); now != seen) {
        seen = now;
        left = kKeepPasses;
    } else if (left > 0) {
        --left;
    }
    return left > 0;
}

// After the core's loop top, before the pass runs.
void HideIfUnseenRerun() {
    const bool copiesCarried = CopiesCarried();
    if (!DetClock::RollbackResimulating() || !HideRerunsOn() || copiesCarried || !GX_HLE_PresentsAtFrameEnd() ||
        aurora_get_frame_interpolation_fps() != 0 || B::CorePlayback())
        return;
    uint32_t root = 0;
    if (!Memory::TryRead32(kSceneRoot, root) || !Memory::Contains(root + kLayerFlags, kLayerStride * kLayers) ||
        !Memory::Contains(root + kRootShadow, 1) || !Memory::Contains(root + kLayerCopy, 2 * kLayers))
        return;
    const auto clear = [](uint32_t addr, uint8_t bit) {
        const uint8_t b = Memory::Read8(addr);
        if (b & bit) WriteHidden(addr, b, uint8_t(b & ~bit));
    };
    for (int k = 0; k < kLayers; ++k) {
        clear(root + kLayerFlags + kLayerStride * uint32_t(k), kLayerDraw);
        const uint32_t copy = root + kLayerCopy + 2 * uint32_t(k);
        const uint8_t slot = Memory::Read8(copy + 1);
        if (Memory::Read8(copy) != 0 && int8_t(slot) >= 0) WriteHidden(copy + 1, slot, kNoCopy);
    }
    clear(root + kRootShadow, kShadowOn);
}

// At the next loop top: each byte back unless something else wrote it meanwhile.
void UnhideRerun() {
    for (int n = 0; n < s_hiddenCount; ++n) {
        const HiddenByte& h = s_hidden[size_t(n)];
        if (Memory::Read8(h.addr) == h.written) {
            Memory::Write8(h.addr, h.before);
            BrawlDirtyMemory::Mark(h.addr, 1);
        }
    }
    s_hiddenCount = 0;
}
}  // namespace

void RunLoop(CpuContext* ctx, Pass pass) {
    CtxScope scope(ctx);
    // The harness's hold and the game switch's saves and loads (game_switch.h): here, where the machine's threads are
    // at the same places every frame.
    GameSwitch::AtLoopTop(ctx);
    UnhideRerun();
    // The controllers again for the frame that starts here: the retrace latched them about 3 ms ago (the game's other
    // threads run between it and the loop top), and Dolphin's loop top takes its newest SI poll, about 1 ms old. Every
    // live frame, offline too: outside a match nothing else refreshes SDL's controllers between the present (where
    // aurora pumps its events) and the retrace, so an offline frame played the GameCube adapter as it was ~12 ms
    // before (Sarah's board: offline Versus on the TV "there was so much delay", Dolphin after it fine). Not in a
    // rollback's re-run (it replays the inputs it had) or a load wait. BRAWL_LOOPTOP_READ=0: the retrace's read, as
    // before (docs/design/brawl-online-core.md §10.6).
    static const bool loopTopRead = [] {
        const char* env = std::getenv("BRAWL_LOOPTOP_READ");
        return env == nullptr || env[0] != '0';
    }();
    if (DetClock::MatchPacing()) {
        // The frame's pacing wait, here before the controllers are read rather than at the frame's retrace between its
        // game logic and its drawing (DetClock::PaceLoopTop; with the early present at the frame end, gx_copy.cpp, a
        // frame is read, run, drawn and shown in one go). Not in a rollback's re-run (MatchPacing).
        DetClock::PaceLoopTop();
        if (loopTopRead) FrameInput::Relatch();
        if (FILE* trace = LatencyTrace()) std::fprintf(trace, "R %lld\n", SteadyNanos(std::chrono::steady_clock::now()));
    } else if (DetClock::LiveFrame()) {
        // Outside a match (the menus, offline play) the same: the frame waits here, then reads the controllers
        // (DetClock::PaceLoopTop paces only while the frame-end present is on: not while an older replay plays).
        DetClock::PaceLoopTop();
        if (loopTopRead) FrameInput::Relatch();
        if (FILE* trace = LatencyTrace()) std::fprintf(trace, "R %lld\n", SteadyNanos(std::chrono::steady_clock::now()));
    }
    for (;;) {
        uint32_t call = 0;
        switch (B::CoreLoopTop(&call)) {
        case B::Action::Normal:
            ctx->gpr[25] = 1;
            HideIfUnseenRerun();
            pass(ctx);
            return;
        case B::Action::Continue:
            HideIfUnseenRerun();
            pass(ctx);
            return;
        case B::Action::Skip: {
            B::CoreLoopEnd();
            // A skipped pass still lets time go on, as it does in Dolphin (whose CPU keeps running
            // the loop's hooks while the throttle paces it): one retrace, the game's other threads
            // and the deterministic clock run meanwhile. The loop's registers are kept.
            const CpuContext kept = *ctx;
            InvokeIndirectCpu(0x801E892Cu, ctx);  // VIWaitForRetrace
            *ctx = kept;
            return;
        }
        case B::Action::Call:
            // The call returns to the loop top (lr), where the core's hook runs again.
            InvokeIndirectCpu(call, ctx);
            continue;
        }
    }
}

bool FrameEnd(CpuContext* ctx) {
    static bool seen = false;
    if (!seen) { seen = true; std::fprintf(stderr, "[brawl-online] hook reached: frame end 0x80017504\n"); }
    CtxScope scope(ctx);
    return B::CoreFrameEnd();
}

void LoopEnd(CpuContext* ctx) {
    static bool seen = false;
    if (!seen) { seen = true; std::fprintf(stderr, "[brawl-online] hook reached: loop end 0x80017508\n"); }
    CtxScope scope(ctx);
    B::CoreLoopEnd();
}

bool DrivesLoop() { return B::CoreDrivesLoop(); }

uint32_t SoundHook(CpuContext* ctx, uint32_t pc) {
    static bool seenAlloc = false, seenAttach = false, seenStop = false;
    CtxScope scope(ctx);
    switch (pc) {
    case 0x801C9AACu:  // bl detail_AllocSeqSound
    case 0x801C9B54u:  // bl detail_AllocStrmSound
    case 0x801C9BFCu: {  // bl detail_AllocWaveSound
        if (!seenAlloc) { seenAlloc = true; std::fprintf(stderr, "[brawl-online] hook reached: sound allocation %08x\n", pc); }
        // r8 is the sound id at all three call sites, r28 the game's SoundHandle (detail_SetupSound's second argument).
        uint32_t sound = 0;
        switch (B::CoreSoundAlloc(ctx->gpr[8], ctx->gpr[28], &sound)) {
        case B::SoundAlloc::Reattach:
            // The sound an earlier run of this frame started still plays: no allocation and no setup; the success path
            // attaches the handle (r28) to it (r24) and returns START_SUCCESS.
            ctx->gpr[24] = sound;
            return 0x801C9C70u;
        case B::SoundAlloc::NoChannel:
            ctx->gpr[3] = 0;  // the pool's own "no channel" (null)
            return pc + 4;
        case B::SoundAlloc::Proceed:
            break;
        }
        return pc;
    }
    case 0x801C9C70u:  // the success path: handle r28 gets sound r24 (id r29)
        if (!seenAttach) { seenAttach = true; std::fprintf(stderr, "[brawl-online] hook reached: sound attach 801c9c70\n"); }
        B::CoreSoundAttached(ctx->gpr[28], ctx->gpr[24], ctx->gpr[29]);
        return pc;
    case 0x801BC684u:  // BasicSound::Stop(r3 sound, r4 fade frames)
        if (!seenStop) { seenStop = true; std::fprintf(stderr, "[brawl-online] hook reached: sound stop 801bc684\n"); }
        return B::CoreSoundStop(ctx->gpr[3]) ? (ctx->lr & ~3u) : pc;
    }
    return pc;
}

void StageCreate(CpuContext* ctx) {
    CtxScope scope(ctx);
    B::CoreStageCreate();
}
void StageFile(CpuContext* ctx) {
    CtxScope scope(ctx);
    B::CoreStageFile();
}
void PadRead(CpuContext* ctx) {
    static bool seen = false;
    if (!seen) { seen = true; std::fprintf(stderr, "[brawl-online] hook reached: pad read after updateLow\n"); }
    CtxScope scope(ctx);
    B::CorePadRead();
}
void HarnessPads(void* gc_pads) {
    if (!Enabled() || !B::CoreHarnessActive()) return;
    auto* pads = static_cast<FrameInput::GcPad*>(gc_pads);
    B::Pad p[4]{};
    B::CoreHarnessPads(p);
    for (int i = 0; i < 4; ++i)
        pads[i] = {p[i].connected, p[i].button, p[i].stickX, p[i].stickY, p[i].substickX, p[i].substickY, p[i].triggerL, p[i].triggerR};
    // A on the harness's pads lifts the startup cover, as a player's A does.
    for (int i = 0; i < 4; ++i)
        if (p[i].button & 0x0100) settings_overlay::NotifyStrapInputAccepted();
}
void HarnessPeekPads(void* gc_pads) {
    if (!Enabled() || !B::CoreHarnessActive()) return;
    auto* pads = static_cast<FrameInput::GcPad*>(gc_pads);
    B::Pad p[4]{};
    B::CoreHarnessPeekPads(p);
    for (int i = 0; i < 4; ++i)
        pads[i] = {p[i].connected, p[i].button, p[i].stickX, p[i].stickY, p[i].substickX, p[i].substickY, p[i].triggerL, p[i].triggerR};
}
void HostPadsRead(void* frame) {
    if (!Enabled()) return;
    auto& f = *static_cast<FrameInput::Frame*>(frame);
    B::Pad p[4]{};
    for (int i = 0; i < 4; ++i) {
        const FrameInput::GcPad& g = f[size_t(i)].pad;
        p[i] = {g.connected, g.button, g.stickX, g.stickY, g.substickX, g.substickY, g.triggerL, g.triggerR};
    }
    B::CoreHostPadsRead(p);
    for (int i = 0; i < 4; ++i)
        f[size_t(i)].pad = {p[i].connected, p[i].button, p[i].stickX, p[i].stickY, p[i].substickX, p[i].substickY,
                            p[i].triggerL, p[i].triggerR};
}
void TracePresent(std::chrono::steady_clock::time_point copy, std::chrono::steady_clock::time_point done,
                  bool ownPicture) {
    if (!Enabled()) return;
    if (FILE* trace = LatencyTrace()) std::fprintf(trace, "P %lld %d\n", SteadyNanos(done), ownPicture ? 1 : 0);
    const auto ns = [](std::chrono::steady_clock::time_point t) {
        return int64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count());
    };
    B::CoreTracePresent(ns(copy), ns(done), ownPicture);
}
namespace {
// The input sampler: a thread that looks at the local controllers about 1,000 times a second while a match runs, as
// Dolphin's sampler thread does for a controller mapped there. The game's thread looks only while it waits
// (SampleForSuggestions), so nothing was seen while a frame or a rollback's re-run ran. That is when a read comes
// behind schedule, and such a read took the controller as it was by then: frames late after a rollback sampled it
// at uneven instants (a button held a frame more or less), and the frames catching up after a hitch all read the
// same state, so a press made and released in the hitch never reached the game. With the thread's looks the core
// has the controller's past (Gprb::Suggest::ThreadSample), and a late read takes the state of its due instant, as
// Dolphin does from the adapter's or its sampler's history (brawlonline.net GitHub #53, bug reports #70 and #399).
// A look is the game's own read made as a peek (FrameInput::PeekLocal), under aurora's controller lock.
// BRAWL_INPUT_THREAD=0: no thread (the game thread's looks, as before); =1: the thread where it is off by default.
std::thread s_inputSampler;
std::atomic<bool> s_inputSamplerRun{false};
std::atomic<bool> s_inputSamplerLooks{false};  // its last look was used: the game thread's are not needed

void InputSamplerLoop() {
    using Clock = std::chrono::steady_clock;
    const auto period = std::chrono::nanoseconds(B::CoreSuggestPeriodNs());
    const auto ns = [](Clock::time_point t) {
        return int64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count());
    };
    auto next = Clock::now();
    Clock::time_point earliest{};
    while (s_inputSamplerRun.load(std::memory_order_relaxed)) {
        next += period;
        DetClock::NapUntil(std::max(next, earliest));  // a millisecond's sleep without a spin
        const auto start = Clock::now();
        // Times that passed meanwhile (a long look, a suspended process) are skipped, not looked at in a burst.
        if (start - next >= period) next += period * ((start - next) / period);
        const int chan = B::CoreSuggestThreadChannel();
        FrameInput::GcPad pads[4]{};
        bool looked = false;
        if (chan >= 0 && chan < 4) {
            PADLockInput();
            looked = FrameInput::PeekLocal(pads);
            PADUnlockInput();
        }
        if (!looked) {
            // No match with a GameCube port of this player's, or a test script drives the pads.
            s_inputSamplerLooks.store(false, std::memory_order_relaxed);
            next = start + std::chrono::milliseconds(50);
            continue;
        }
        const auto end = Clock::now();
        s_inputSamplerLooks.store(true, std::memory_order_relaxed);
        const FrameInput::GcPad& g = pads[chan];
        B::CoreSuggestThreadSample(
            chan, {g.connected, g.button, g.stickX, g.stickY, g.substickX, g.substickY, g.triggerL, g.triggerR},
            ns(start), ns(end));
        // The controllers are the game thread's too (aurora's lock, SDL's, Dolphin's devices): at most a quarter of
        // the time here, as Dolphin's sampler.
        earliest = end + 3 * (end - start);
    }
    s_inputSamplerLooks.store(false, std::memory_order_relaxed);
}

void StartInputSampler() {
    // On by default on Windows, where it was tested (SDL's XInput and HIDAPI devices, the adapter through libusb,
    // Dolphin's own devices). macOS and Linux: BRAWL_INPUT_THREAD=1 (SDL's joystick updates from a second thread
    // are untried there: macOS's IOKit devices are read on the run loop of the thread that opened them).
#if defined(_WIN32)
    constexpr bool kDefault = true;
#else
    constexpr bool kDefault = false;
#endif
    const char* env = std::getenv("BRAWL_INPUT_THREAD");
    const bool wanted = env != nullptr && env[0] != '\0' ? env[0] != '0' : kDefault;
    if (!wanted || !B::CoreSuggestThread()) {
        std::fprintf(stderr, "[brawl-online] input sampler thread: off\n");
        return;
    }
    s_inputSamplerRun.store(true);
    s_inputSampler = std::thread(InputSamplerLoop);
    std::fprintf(stderr, "[brawl-online] input sampler thread: on\n");
}

void StopInputSampler() {
    s_inputSamplerRun.store(false);
    if (s_inputSampler.joinable()) s_inputSampler.join();
}
}  // namespace

bool SampleForSuggestions() {
    if (!Enabled()) return false;
    // The input sampler thread looks all the time: this thread's waits need no slices for it.
    if (s_inputSamplerLooks.load(std::memory_order_relaxed)) return false;
    const int chan = B::CoreSuggestChannel();
    if (chan < 0 || chan >= 4) return false;
    // About once a period (PPR_GPRB_SUGGEST_SAMPLE_HZ, 1000 by default), however the waits come.
    static const auto period = std::chrono::nanoseconds(B::CoreSuggestPeriodNs());
    static std::chrono::steady_clock::time_point last{};
    const auto start = std::chrono::steady_clock::now();
    if (start - last < period * 9 / 10) return true;
    FrameInput::GcPad pads[4]{};
    if (!FrameInput::PeekLocal(pads)) return false;
    const auto end = std::chrono::steady_clock::now();
    last = start;
    const FrameInput::GcPad& g = pads[chan];
    const auto ns = [](std::chrono::steady_clock::time_point t) {
        return int64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count());
    };
    B::CoreSuggestSample(chan, {g.connected, g.button, g.stickX, g.stickY, g.substickX, g.substickY, g.triggerL, g.triggerR},
                         ns(start), ns(end));
    return true;
}
void NoteLocalPads(const void* frame) {
    if (Enabled()) B::NoteLeaveButtons(*static_cast<const FrameInput::Frame*>(frame));
}
void DrawUi(float top, float topRightBottom) {
    if (Enabled()) B::CoreUiDraw(top, topRightBottom);
}
bool UiBlocksInput() { return Enabled() && B::CoreUiBlocksInput(); }
bool UiPlaybackKey(int scancode) { return Enabled() && B::CoreUiPlaybackKey(scancode); }

namespace {
// Loaded on the first read, once the window is there (DInput's keyboard needs its HWND).
bool DolphinControlsLoaded() {
    static std::once_flag once;
    static bool loaded = false;
    std::call_once(once, [] {
        void* window = nullptr;
        int count = 0;
        if (SDL_Window** windows = SDL_GetWindows(&count)) {
#ifdef _WIN32
            if (count > 0)
                window = SDL_GetPointerProperty(SDL_GetWindowProperties(windows[0]), SDL_PROP_WINDOW_WIN32_HWND_POINTER,
                                                nullptr);
#elif defined(__APPLE__)
            // Dolphin's macOS keyboard and mouse (Quartz) take the window's content view.
            if (count > 0) {
                if (void* ns_window = SDL_GetPointerProperty(SDL_GetWindowProperties(windows[0]),
                                                             SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr)) {
                    window = reinterpret_cast<void* (*)(void*, objc_selector*)>(objc_msgSend)(
                        ns_window, sel_registerName("contentView"));
                }
            }
#endif
            SDL_free(windows);
        }
        B::DolphinControlsLoad(EnvUtf8::Get("BRAWL_ONLINE_CORE").c_str(), window);
        loaded = true;
    });
    return loaded;
}
}  // namespace

namespace {
std::array<std::atomic_bool, 4> g_b0xxOnDolphinPort{};

// Which Dolphin ports play the B0XX keys from the next pad read on, and whether B0XX plays any port now.
void RouteB0xxPorts() {
    bool b0xxPlays = false;
    for (int port = 0; port < 4; ++port) {
        const bool onDolphinPort = B::DolphinControlsKeyboardPort(port) && g_b0xxOnDolphinPort[port];
        PADSetB0xxPort(port, onDolphinPort ? TRUE : FALSE);
        b0xxPlays = b0xxPlays || onDolphinPort ||
                    (B::DolphinControlsSiDevice(port) == 12 && PADIsKeyboardPort(port) &&
                     PADGetKeyboardLayout() == PAD_KEYBOARD_LAYOUT_B0XX);
    }
    B::DolphinControlsRestKeyboardMouse(b0xxPlays);
}
}  // namespace

void SetB0xxOnDolphinPort(int port, bool on) { if (port >= 0 && port < 4) g_b0xxOnDolphinPort[port] = on; }
bool B0xxOnDolphinPort(int port) { return port >= 0 && port < 4 && g_b0xxOnDolphinPort[port]; }
bool DolphinKeyboardPort(int port) { return Enabled() && B::DolphinControlsKeyboardPort(port); }

void ApplyDolphinControls(PADStatus* statuses, bool peek) {
    if (!Enabled() || statuses == nullptr || !DolphinControlsLoaded()) return;
    // The ports `statuses` were read with the B0XX keys on (RouteB0xxPorts below changes them for the next read).
    bool b0xx[4]{};
    for (int port = 0; port < 4; ++port) b0xx[port] = PADIsB0xxPort(port);
    if (!peek) RouteB0xxPorts();
    B::Pad pads[4]{};
    int si[4]{};
    // Dolphin reads the controls only with its game window in front (Dolphin.ini [Input] BackgroundInput off).
    if (peek)
        B::DolphinControlsPeek(SDL_GetKeyboardFocus() != nullptr, pads, si);
    else
        B::DolphinControlsRead(SDL_GetKeyboardFocus() != nullptr, pads, si);
    if (!B::DolphinControlsActive()) return;
    for (int port = 0; port < 4; ++port) {
        PADStatus& s = statuses[port];
        if (si[port] == 12) continue;  // the GameCube adapter: the runtime's own pads
        if (si[port] == 6 && b0xx[port]) continue;  // the B0XX keys instead of its keys in Dolphin
        s = {};
        if (si[port] != 6 || !pads[port].connected) {
            s.err = PAD_ERR_NO_CONTROLLER;
            continue;
        }
        const B::Pad& p = pads[port];
        s.err = PAD_ERR_NONE;
        s.button = p.button;
        s.stickX = p.stickX;
        s.stickY = p.stickY;
        s.substickX = p.substickX;
        s.substickY = p.substickY;
        s.triggerLeft = p.triggerL;
        s.triggerRight = p.triggerR;
    }
}

bool DolphinControlsRumble(int32_t chan, bool on) {
    if (!Enabled() || chan < 0 || chan >= 4 || !B::DolphinControlsActive() || B::DolphinControlsSiDevice(chan) != 6)
        return false;
    B::DolphinControlsRumble(chan, on ? 1.0 : 0.0);
    return true;
}

bool Playback() { return Enabled() && B::CorePlayback(); }
bool InSession() { return Enabled() && B::CoreInSession(); }
int32_t MotorPad(int32_t chan, uint32_t* generation) {
    *generation = 0;
    return Enabled() ? B::CoreMotorPad(chan, generation) : chan;
}
bool DolphinControlsActive() { return Enabled() && B::DolphinControlsActive(); }
int DolphinControlsSiDevice(int port) { return Enabled() ? B::DolphinControlsSiDevice(port) : 0; }
std::string DolphinControlsDevice(int port) {
    char text[256] = {};
    if (Enabled()) B::DolphinControlsDevice(port, text, sizeof(text));
    return text;
}
bool DolphinControlsUseKey(const char* key) { return Enabled() && B::DolphinControlsUseKey(key); }
bool DolphinControllersAvailable() { return Enabled() && B::DolphinControllersAvailable(); }
bool DolphinControllersShowing() { return Enabled() && B::DolphinControllersShowing(); }
bool OpenDolphinControllers() { return Enabled() && B::DolphinControllersOpen(); }
void PadThreadUpdated(CpuContext* ctx) {
    static bool seen = false;
    if (!seen) { seen = true; std::fprintf(stderr, "[brawl-online] hook reached: pad thread loop 0x8002BA84\n"); }
    CtxScope scope(ctx);
    B::CorePadThreadUpdated();
}

}  // namespace BrawlOnlineCore
