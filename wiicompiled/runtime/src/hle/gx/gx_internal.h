#pragma once

#include "hle_stubs.h"
#include "memory.h"
#include "gx_guest_write.h"
#include "g3d_native.h"
#include "ppc_runtime.h"
#include "aurora_events.h"

#include <dolphin/gx/GXFifo.h>
#include <dolphin/gx/GXManage.h>
#include <dolphin/gx/GXFrameBuffer.h>
#include <dolphin/gx/GXTexture.h>
#include <dolphin/gx/GXDispList.h>
#include <dolphin/gx/GXGet.h>
#include <dolphin/gx/GXPixel.h>
#include <dolphin/gx/GXExtra.h>

#include <aurora/aurora.h>
#include <aurora/gfx.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace aurora::gfx {
bool is_offscreen() noexcept;
}

// --- Guest GX Globals (Brawl RSBE01) ---
constexpr uint32_t kGXDataPtrAddr = 0x805A37B0;      // __GXData
constexpr uint32_t kDlFifoAddr = 0x804DF030;         // DisplayListFifo
constexpr uint32_t kDlWritePtrAddr = 0x804DF044;     // DisplayListFifo + 0x14
constexpr uint32_t kDlCountAddr = 0x804DF04C;        // DisplayListFifo + 0x1C
constexpr uint32_t kDlWrapFlagOffset = 0x20;
constexpr uint32_t kGxDrawDoneFlagAddr = 0x805A08C0; // DrawDone

// --- External OS / GX Declarations ---
extern "C" int32_t OS__DisableInterrupts_HLE();
extern "C" int32_t OS__RestoreInterrupts_HLE(int32_t level);
extern "C" uint32_t __OSSetInterruptHandler_801a65f8_hle(uint32_t interrupt, uint32_t handler);
extern "C" uint32_t __OSUnmaskInterrupts_801a69bc_hle(uint32_t mask);
extern "C" uint32_t OS__GetCurrentThread_801a98b0_hle();
extern "C" void GX__SetCPUFifo_HLE(uint32_t fifoAddr);
extern "C" void GX__GetCPUFifo_HLE(uint32_t fifoAddr);
extern "C" void GX_HLE_FlushDirectFifo();
extern "C" void aurora_gx_sync();

extern std::atomic_bool g_auroraFrameActive;
extern std::atomic_bool g_auroraFrameHadWork;

inline void GXMarkFrameWork() {
    g_auroraFrameHadWork.store(true, std::memory_order_release);
}

extern "C" int g_gxFrameCount;

// --- Copy / Display List State ---
struct TexCopyState {
    uint16_t srcLeft = 0;
    uint16_t srcTop = 0;
    uint16_t srcWidth = 0;
    uint16_t srcHeight = 0;
    uint16_t dstWidth = 0;
    uint16_t dstHeight = 0;
    uint32_t dstFormat = 0;
    uint32_t dstMipmap = 0;
};
extern TexCopyState g_texCopyState;

struct GxDisplayListState {
    uint32_t base = 0;
    uint32_t size = 0;
    uint32_t writePtr = 0;
    uint32_t count = 0;
    bool active = false;
};
extern GxDisplayListState g_dlRecordState;

inline bool IsDisplayListActive() { return g_dlRecordState.active; }

void BeginDisplayListRecording(uint32_t listAddr, uint32_t sizeBytes);
void EndDisplayListRecording();
void WriteDisplayListData(uint32_t val, uint32_t sizeBytes);

// --- Frame & Utility Helpers ---
void BeginNextAuroraFrameWithRetry(std::chrono::milliseconds timeout = std::chrono::milliseconds(500));
void EnsureAuroraFrameActive();

GXColor DecodeGxColor(uint32_t colorWord);
void* GuestToHostPtr(uint32_t addr, size_t len = 1);

// --- EFB Copy & Early Present ---
void InvalidateEfbCopyDestinationsForRange(uint32_t addr, uint32_t size);
bool EfbCopyPagesTouched(uint32_t addr, uint32_t size);
void DownloadEfbCopiesForRange(uint32_t addr, uint32_t size);
void GX_HLE_NoteDrawSyncToken(uint32_t bpWord);
void GX_HLE_FrameEndFlush();

// DMA / cache write invalidation entry point (called from OS cache, DVD, SDIO, g3d_calc, ppc_helpers).
extern "C" void GxNotifyGuestRamDmaWrite(uint32_t addr, uint32_t size);
