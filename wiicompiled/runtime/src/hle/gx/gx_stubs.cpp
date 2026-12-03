#include <chrono>
#include <cstdlib>
#include "gx_internal.h"
#include "runtime_log.h"
#include "hz_perf.h"

// ============================================================================
// Draw Sync & Early Present
// ============================================================================

extern "C" void GX_HLE_FIFO_WriteBurst(const uint8_t* data, uint32_t sizeBytes);

// Hook GXSetDrawSync (0x801F08D8) so Early Present detects the 0xFFE0 frame-end token
// without parsing BP packets on the game thread's FIFO write fast path.
extern "C" void GX__SetDrawSync_HLE(uint32_t token) {
    const uint32_t tok = token & 0xFFFFu;
    GX_HLE_NoteDrawSyncToken((0x48u << 24) | tok);
    const uint8_t pkts[10] = {
        0x61u, 0x48u, 0x00u, static_cast<uint8_t>(tok >> 8), static_cast<uint8_t>(tok),
        0x61u, 0x47u, 0x00u, static_cast<uint8_t>(tok >> 8), static_cast<uint8_t>(tok),
    };
    GX_HLE_FIFO_WriteBurst(pkts, sizeof(pkts));
    try {
        const uint32_t gd = Memory::Read32(kGXDataPtrAddr);
        if (gd) {
            if (Memory::Read32(gd + 0x5FCu) != 0) {
                if (CpuContext* cpu = TryGetCpuContext()) {
                    CpuContext call = *cpu;
                    InvokeIndirectCpu(0x801F0E10u, &call);
                }
            }
            Memory::Write16(gd + 2u, 0);
        }
    } catch (...) {}
    if (!IsDisplayListActive()) {
        GX_HLE_FlushDirectFifo();
    }
}
PPC_NATIVE_OVERRIDE_VOID(801f08d8, GX__SetDrawSync_HLE, (uint32_t token), (token));

extern "C" void OSWakeupThread_HLE(CpuContext* ctx);

// Brawl (RSBE01) GXFinishInterruptHandler globals: DrawDoneCB r13-0x3B5C, FinishQueue r13-0x3B68.
constexpr uint32_t kGxDrawDoneCallbackAddr = 0x805A08C4u;
constexpr uint32_t kGxFinishQueueAddr = 0x805A08B8u;

extern "C" void GX__FinishInterruptHandler_HLE() {
    try {
        uint32_t gd = Memory::Read32(kGXDataPtrAddr);
        if (gd) Memory::Write16(gd + 0x0Au, static_cast<uint16_t>(Memory::Read16(gd + 0x0Au) | 0x0008u));
        Memory::Write8(kGxDrawDoneFlagAddr, 1);
    } catch (...) {}
    if (CpuContext* cpu = TryGetCpuContext()) {
        if (const uint32_t cb = Memory::Read32(kGxDrawDoneCallbackAddr)) {
            CpuContext call = *cpu;
            InvokeIndirectCpu(cb, &call);
        }
        CpuContext wake = *cpu;
        wake.gpr[3] = kGxFinishQueueAddr;
        OSWakeupThread_HLE(&wake);
    }
}
PPC_NATIVE_OVERRIDE_VOID(801f0d2c, GX__FinishInterruptHandler_HLE, (), ());

// BRAWL_DRAWDONE_SITES=1: per call site, how often GXDrawDone runs and how long it blocks.
extern "C" char __executable_start __attribute__((weak));
static void NoteDrawDoneSite(const void* hostReturn, uint32_t guestLr, uint64_t nanos) {
    static const bool on = std::getenv("BRAWL_DRAWDONE_SITES") != nullptr;
    if (!on) return;
    struct Site { const void* host; uint32_t lr; uint64_t calls, nanos; };
    static Site sites[16];
    static uint64_t total = 0;
    for (auto& s : sites) {
        if (s.host == hostReturn || s.host == nullptr) { s.host = hostReturn; s.lr = guestLr; ++s.calls; s.nanos += nanos; break; }
    }
    if (++total % 4800 != 0) return;
    for (auto& s : sites) {
        if (s.host == nullptr) continue;
        RT_LOGF(RT_TAG_GX, "drawdone site +0x%lx lr 0x%08X: %llu calls, mean wait %.3f ms\n",
                static_cast<unsigned long>(static_cast<const char*>(s.host) - &__executable_start), s.lr,
                static_cast<unsigned long long>(s.calls), s.calls ? s.nanos / 1e6 / s.calls : 0.0);
        s.calls = s.nanos = 0;
    }
}

extern "C" void GX__DrawDone_HLE() {
    HZ_PHASE(kHzDrawDoneTicks);
    GX_HLE_FlushDirectFifo();
    try { Memory::Write8(kGxDrawDoneFlagAddr, 0); } catch (...) {}
    static const bool logSites = std::getenv("BRAWL_DRAWDONE_SITES") != nullptr;
    if (!logSites) [[likely]] {
        GXDrawDone();
    } else {
        const auto start = std::chrono::steady_clock::now();
        GXDrawDone();
        const CpuContext* cpu = TryGetCpuContext();
        NoteDrawDoneSite(__builtin_return_address(0), cpu ? cpu->lr : 0,
                         static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - start).count()));
    }
    GX__FinishInterruptHandler_HLE();
}
PPC_NATIVE_OVERRIDE_VOID(801f0a30, GX__DrawDone_HLE, (), ());

// ============================================================================
// Copy Configuration & Bounding Box
// ============================================================================

extern "C" void GX__SetDispCopyFrame2Field_HLE(uint32_t f) {
    GX_HLE_FlushDirectFifo();
    GXSetDispCopyFrame2Field(f);
    try {
        const uint32_t gd = Memory::Read32(kGXDataPtrAddr);
        if (gd) {
            Memory::Write32(gd + 0x23Cu, (Memory::Read32(gd + 0x23Cu) & 0xFFFFCFFFu) | ((f & 3u) << 12));
            Memory::Write32(gd + 0x24Cu, Memory::Read32(gd + 0x24Cu) & 0xFFFFCFFFu);
        }
    } catch (...) {}
}
PPC_NATIVE_OVERRIDE_VOID(801f16e4, GX__SetDispCopyFrame2Field_HLE, (uint32_t f), (f));

extern "C" void GX__SetCopyClamp_HLE(uint32_t c) {
    GX_HLE_FlushDirectFifo();
    GXSetCopyClamp(static_cast<GXFBClamp>(c));
    try {
        const uint32_t gd = Memory::Read32(kGXDataPtrAddr);
        if (gd) {
            const uint32_t clamp = c & 3u;
            Memory::Write32(gd + 0x23Cu, (Memory::Read32(gd + 0x23Cu) & 0xFFFFFFFCu) | clamp);
            Memory::Write32(gd + 0x24Cu, (Memory::Read32(gd + 0x24Cu) & 0xFFFFFFFCu) | clamp);
        }
    } catch (...) {}
}
PPC_NATIVE_OVERRIDE_VOID(801f1704, GX__SetCopyClamp_HLE, (uint32_t c), (c));

extern "C" void GX__ClearBoundingBox_HLE() {
    GX_HLE_FlushDirectFifo();
    GXClearBoundingBox();
    try {
        const uint32_t gd = Memory::Read32(kGXDataPtrAddr);
        if (gd) Memory::Write16(gd + 2, 0);
    } catch (...) {}
}
PPC_NATIVE_OVERRIDE_VOID(801f1fb8, GX__ClearBoundingBox_HLE, (), ());

extern "C" void GX__ResetWriteGatherPipe_HLE() {
    // WPAR reset - not needed on host
}
PPC_NATIVE_OVERRIDE_VOID(801f058c, GX__ResetWriteGatherPipe_HLE, (), ());
