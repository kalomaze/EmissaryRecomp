// gx_init.cpp - GX Initialization, FIFO Management, and Display List Recording
#include "brawl_dirty_memory.h"
#include "gx_internal.h"
#include "runtime_log.h"

extern "C" GXFifoObj* GXInit(void* base, u32 size);
extern "C" void aurora_gx_flush_point(); // aurora.cpp

// ============================================================================
// FIFO Management (translated GXInit at 0x801ed908 calls into these)
// ============================================================================

extern "C" void GX__InitFifoBase_8016c7c8(uint32_t fa, uint32_t ba, uint32_t s) {
    constexpr uint32_t kMainFifoObjAddr = 0x804DE6E0u;
    if (fa == kMainFifoObjAddr) {
        GX_HLE_FlushDirectFifo();
        ::GXInit(GuestToHostPtr(ba, s), s);
        BeginDisplayListRecording(0, 0);
        RT_LOGF(RT_TAG_GX, "GX direct-FIFO initialized via translated GXInit (FIFO=0x%08X base=0x%08X size=0x%08X)\n",
                fa, ba, s);
    }
    BrawlDirtyMemory::Mark(fa, sizeof(GXFifoObj));
    GXInitFifoBase((GXFifoObj*)GuestToHostPtr(fa, sizeof(GXFifoObj)), GuestToHostPtr(ba, s), s);
}
PPC_NATIVE_OVERRIDE_VOID(801ee880, GX__InitFifoBase_8016c7c8, (uint32_t fa, uint32_t ba, uint32_t s), (fa, ba, s));

extern "C" void GX__SetCPUFifo_HLE(uint32_t fa) { GXSetCPUFifo((GXFifoObj*)GuestToHostPtr(fa, sizeof(GXFifoObj))); }
PPC_NATIVE_OVERRIDE_VOID(801eea04, GX__SetCPUFifo_HLE, (uint32_t fa), (fa));

extern "C" void GX__SetGPFifo_HLE(uint32_t fa) { GXSetGPFifo((GXFifoObj*)GuestToHostPtr(fa, sizeof(GXFifoObj))); }
PPC_NATIVE_OVERRIDE_VOID(801eebe4, GX__SetGPFifo_HLE, (uint32_t fa), (fa));

extern "C" void __GX__SaveFifo_HLE(uint32_t fa) {
    BrawlDirtyMemory::Mark(fa, sizeof(GXFifoObj));
    GXSaveCPUFifo((GXFifoObj*)GuestToHostPtr(fa, sizeof(GXFifoObj)));
}
PPC_NATIVE_OVERRIDE_VOID(801eee74, __GX__SaveFifo_HLE, (uint32_t fa), (fa));

extern "C" void GX__GetCPUFifo_HLE(uint32_t fa) {
    auto* d = (GXFifoObj*)GuestToHostPtr(fa, sizeof(GXFifoObj));
    auto* s = GXGetCPUFifo();
    if (d && s) {
        BrawlDirtyMemory::Mark(fa, sizeof(GXFifoObj));
        std::memcpy(d, s, sizeof(GXFifoObj));
    }
}
PPC_NATIVE_OVERRIDE_VOID(801eef7c, GX__GetCPUFifo_HLE, (uint32_t fa), (fa));

extern "C" void __GX__FifoInit_8016d180() {
    constexpr uint32_t kCpInterruptId = 0x11u;
    constexpr uint32_t kCpInterruptMask = 0x4000u;
    constexpr uint32_t kCpInterruptHandlerAddr = 0x801ee720u;
    constexpr uint32_t kGxCurrentThreadPtrAddr = 0x805a08acu;
    constexpr uint32_t kGxThreadQueueAddr = 0x805a08a8u;
    constexpr uint32_t kCpuFifoObjAddr = 0x804DED84u;
    constexpr uint32_t kGpFifoObjAddr = 0x804DED60u;
    constexpr size_t kFifoObjSize = 0x24u;
    constexpr uint32_t kFifoWrapFlagAddr = 0x805a0898u;
    constexpr uint32_t kFifoWrapFlag2Addr = 0x805a0899u;

    __OSSetInterruptHandler_801a65f8_hle(kCpInterruptId, kCpInterruptHandlerAddr);
    __OSUnmaskInterrupts_801a69bc_hle(kCpInterruptMask);

    try { Memory::Write32(kGxCurrentThreadPtrAddr, OS__GetCurrentThread_801a98b0_hle()); } catch (const ::Memory::AccessViolation&) {}
    try { Memory::Write32(kGxThreadQueueAddr, 0); } catch (const ::Memory::AccessViolation&) {}

    auto zeroBlock = [](uint32_t addr, size_t sizeBytes) {
        for (size_t offset = 0; offset < sizeBytes; offset += 4) {
            Memory::Write32(addr + static_cast<uint32_t>(offset), 0);
        }
    };

    try { zeroBlock(kCpuFifoObjAddr, kFifoObjSize); } catch (const ::Memory::AccessViolation&) {}
    try { zeroBlock(kGpFifoObjAddr, kFifoObjSize); } catch (const ::Memory::AccessViolation&) {}
    try { Memory::Write8(kFifoWrapFlagAddr, 0); } catch (const ::Memory::AccessViolation&) {}
    try { Memory::Write8(kFifoWrapFlag2Addr, 0); } catch (const ::Memory::AccessViolation&) {}
}
PPC_NATIVE_OVERRIDE_VOID(801ef064, __GX__FifoInit_8016d180, (), ());

extern "C" void __GX__PEInit_HLE() {
    constexpr uint32_t kPeTokenInterruptId = 0x12u;
    constexpr uint32_t kPeFinishInterruptId = 0x13u;
    constexpr uint32_t kPeTokenInterruptMask = 0x1000u;
    constexpr uint32_t kPeFinishInterruptMask = 0x2000u;
    constexpr uint32_t kPeTokenHandlerAddr = 0x801f0c64;
    constexpr uint32_t kPeFinishHandlerAddr = 0x801f0d2c;
    constexpr uint32_t kPeThreadQueueAddr = 0x805a08b8u;

    __OSSetInterruptHandler_801a65f8_hle(kPeTokenInterruptId, kPeTokenHandlerAddr);
    __OSSetInterruptHandler_801a65f8_hle(kPeFinishInterruptId, kPeFinishHandlerAddr);
    __OSUnmaskInterrupts_801a69bc_hle(kPeTokenInterruptMask);
    __OSUnmaskInterrupts_801a69bc_hle(kPeFinishInterruptMask);

    try { Memory::Write32(kPeThreadQueueAddr, 0); } catch (const ::Memory::AccessViolation&) {}
    try {
        const uint32_t gd = Memory::Read32(kGXDataPtrAddr);
        if (gd) {
            const uint16_t cur = Memory::Read16(gd + 0x0Au);
            Memory::Write16(gd + 0x0Au, static_cast<uint16_t>(cur | 0x000Fu));
        }
    } catch (const ::Memory::AccessViolation&) {}
}
PPC_NATIVE_OVERRIDE_VOID(801f0dac, __GX__PEInit_HLE, (), ());

// ============================================================================
// Display List Recording
// ============================================================================

extern "C" void GX__BeginDisplayList_HLE(uint32_t la, uint32_t s) {
    // Drain and sync prior guest FIFO work so no in-flight CP_CMD_CALL_DL on aurora-gx
    // can race with overwriting a reused display list buffer.
    GX_HLE_FlushDirectFifo();
    aurora_gx_sync();
    try {
        uint32_t gd = Memory::Read32(kGXDataPtrAddr);
        if (!gd) return;
        if (Memory::Read32(gd + 0x5FCu) != 0) {
            if (CpuContext* cpu = TryGetCpuContext()) {
                CpuContext call = *cpu;
                InvokeIndirectCpu(0x801F0E10u, &call);
            }
            GX_HLE_FlushDirectFifo();
        }
        if (Memory::Read8(gd + 0x5F9u)) {
            BrawlDirtyMemory::Mark(0x804DF0B0, 0x600);
            std::memcpy(Memory::GetPointer(0x804DF0B0, 0x600), Memory::GetPointer(gd, 0x600), 0x600);
        }
        Memory::Write32(0x804DF034, la + s - 4u);
        Memory::Write32(0x804DF04C, 0);
        Memory::Write32(0x804DF030, la);
        Memory::Write32(0x804DF038, s);
        Memory::Write32(0x804DF044, la);
        Memory::Write32(0x804DF048, la);
        Memory::Write8(gd + 0x5F8u, 1u);
        GXFlush();
        BeginDisplayListRecording(la, s);
        GX__GetCPUFifo_HLE(0x804DF6B0);
        GX__SetCPUFifo_HLE(0x804DF030);
    } catch (...) {}
}
PPC_NATIVE_OVERRIDE_VOID(801f4d50, GX__BeginDisplayList_HLE, (uint32_t la, uint32_t s), (la, s));

extern "C" uint32_t GX__EndDisplayList_HLE() {
    try {
        // Real Wii hardware pads display lists to 32-byte alignment with 0x00 NOPs via GXFlush.
        while (g_dlRecordState.active && (g_dlRecordState.count & 31u) != 0) {
            WriteDisplayListData(0, 1);
        }
        GXFlush();
        GX__GetCPUFifo_HLE(0x804DF030);
        GX__SetCPUFifo_HLE(0x804DF6B0);

        const uint8_t wrapped = Memory::Read8(0x804DF030 + 0x20u);
        const uint32_t gd = Memory::Read32(kGXDataPtrAddr);
        if (gd) {
            if (Memory::Read8(gd + 0x5F9u) != 0) {
                const int32_t interruptLevel = OS__DisableInterrupts_HLE();
                const uint32_t savedWord8 = Memory::Read32(gd + 0x08u);
                BrawlDirtyMemory::Mark(gd, 0x600);
                std::memcpy(Memory::GetPointer(gd, 0x600),
                            Memory::GetPointer(0x804DF0B0, 0x600),
                            0x600);
                Memory::Write32(gd + 0x08u, savedWord8);
                OS__RestoreInterrupts_HLE(interruptLevel);
            }
            Memory::Write8(gd + 0x5F8u, 0);
        }

        EndDisplayListRecording();
        return wrapped == 0 ? Memory::Read32(kDlCountAddr) : 0;
    } catch (...) {
        EndDisplayListRecording();
        return 0;
    }
}
PPC_NATIVE_OVERRIDE(801F4E00, GX__EndDisplayList_HLE, uint32_t, (), ());

// ============================================================================
// Flush
// ============================================================================

extern "C" void GX__Flush_HLE() {
    if (IsDisplayListActive()) {
        return;
    }
    GX_HLE_FlushDirectFifo();
    GXFlush();
    aurora_gx_flush_point();
    GX_HLE_FrameEndFlush(); // presents early when GXSetDrawSync(0xFFE0) armed it
}
PPC_NATIVE_OVERRIDE_VOID(801f0530, GX__Flush_HLE, (), ());
