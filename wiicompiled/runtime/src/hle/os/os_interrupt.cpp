#include "brawl_dirty_memory.h"
// Interrupt masking/dispatch plus the EXI/IPC hardware stubs that hang off it.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>

#include "abi_bridge.h"
#include "memory.h"
#include "hle_stubs.h"
#include "ppc_runtime.h"
#include "runtime_log.h"
#include "os_internal.h"

extern "C" uint32_t SetInterruptMask_HLE(uint32_t mask, uint32_t enable);

namespace OsHleInternal {
std::atomic<bool> g_interrupts_enabled{true};
std::atomic<uint32_t> g_interrupt_mask{0};
} // namespace OsHleInternal

namespace {
std::once_flag interrupt_init_log_once;
std::once_flag exception_init_log_once;

inline void UpdateCurrentContextInterruptFlag(bool enabled)
{
    // Both OSDisableInterrupts and OSRestoreInterrupts land here. A failed lookup means no
    // context exists yet (normal during early boot), so we just skip the write in that case.
#if MKW_LEAN_MEMORY
    // The same accesses through the lean window (~3.7 K calls per update, ~40% of them writing). A read is taken
    // exactly where TryReadGuestScalar takes it (a nonzero full-page bias for its page), and reads the same bytes:
    // under lean memory every region's storage is the window at its canonical offset. Testing the bias apart from the
    // data load takes the table out of the load chain (pointer, then flags, instead of bias, pointer, bias, flags).
    // A write whose 64 KiB chunk has a clear store policy is plain RAM with no executable 4 KiB page under it (the
    // policy flags every chunk holding one, through every view), in a page the read proved mapped: TryWriteGuestScalar
    // stores it too (directly, through the sparse sub-page table or through the page entry), with the same dirty mark;
    // here it skips that table walk. A 1 MiB page crossing, or a flagged chunk, still goes through it as before.
    using MemoryInline::kPageShift;
    if (MemoryInline::g_fullPageBias[kOSCurrentContextAddr >> kPageShift] == 0) [[unlikely]] {
        return;
    }
    uint32_t currentContext = 0;
    std::memcpy(&currentContext, MemoryInline::LeanHost(kOSCurrentContextAddr), sizeof(currentContext));
    currentContext = MemoryInline::MaybeByteSwap(currentContext);
    if (currentContext == 0) {
        return;
    }
    const uint32_t modeFlagsAddr = currentContext + 0x1A2u;
    if (MemoryInline::g_fullPageBias[modeFlagsAddr >> kPageShift] == 0) [[unlikely]] {
        return;
    }
    uint16_t modeFlags = 0;
    std::memcpy(&modeFlags, MemoryInline::LeanHost(modeFlagsAddr), sizeof(modeFlags));
    modeFlags = MemoryInline::MaybeByteSwap(modeFlags);
    const uint16_t updated = enabled ? static_cast<uint16_t>(modeFlags | 0x0002u)
                                     : static_cast<uint16_t>(modeFlags & static_cast<uint16_t>(~0x0002u));
    if (updated == modeFlags) {
        return;
    }
    if ((modeFlagsAddr & MemoryInline::kPageMask) == MemoryInline::kPageMask ||
        MemoryInline::LeanStoreNeedsPolicy(modeFlagsAddr)) [[unlikely]] {
        MemoryInline::TryWriteGuestScalar(modeFlagsAddr, updated);
        return;
    }
    BrawlDirtyMemory::Mark(modeFlagsAddr, sizeof(updated));
    const uint16_t swapped = MemoryInline::MaybeByteSwap(updated);
    std::memcpy(MemoryInline::LeanHost(modeFlagsAddr), &swapped, sizeof(swapped));
#else
    uint32_t currentContext = 0;
    if (!MemoryInline::TryReadGuestScalar(kOSCurrentContextAddr, currentContext) ||
        currentContext == 0) {
        return;
    }
    const uint32_t modeFlagsAddr = currentContext + 0x1A2u;
    uint16_t modeFlags = 0;
    if (!MemoryInline::TryReadGuestScalar(modeFlagsAddr, modeFlags)) {
        return;
    }
    const uint16_t updated = enabled ? static_cast<uint16_t>(modeFlags | 0x0002u)
                                     : static_cast<uint16_t>(modeFlags & static_cast<uint16_t>(~0x0002u));
    if (updated == modeFlags) {
        return;
    }
    MemoryInline::TryWriteGuestScalar(modeFlagsAddr, updated);
#endif
}
} // namespace

namespace {
// The flag's only writers run on the game thread (guest code, every guest thread being a fiber there, and the OS/VI
// HLEs it calls), so the old value is a plain load and the new one a release store, which other threads' acquire loads
// (OS_HLE_InterruptsEnabled) pair with as before. An atomic exchange was a full barrier (x86 lock xchg; an exclusive
// load/store loop plus barrier on the A57) on calls translated code makes thousands of times per frame.
inline bool SetInterruptsEnabledOnGameThread(bool enabled)
{
    const bool previous = g_interrupts_enabled.load(std::memory_order_relaxed);
    if (previous != enabled) g_interrupts_enabled.store(enabled, std::memory_order_release);
    return previous;
}
} // namespace

// Minimal, host-side replacements for early OS interrupt/exception helpers.
extern "C" int32_t OS__DisableInterrupts_HLE()
{
    const bool previous = SetInterruptsEnabledOnGameThread(false);
    UpdateCurrentContextInterruptFlag(false);
    return previous ? 1 : 0;
}

extern "C" int32_t OS__RestoreInterrupts_HLE(int32_t level)
{
    const bool prev = SetInterruptsEnabledOnGameThread(level != 0);
    UpdateCurrentContextInterruptFlag(level != 0);
    return prev ? 1 : 0;
}

extern "C" int32_t OS__EnableInterrupts_HLE()
{
    const bool prev = SetInterruptsEnabledOnGameThread(true);
    UpdateCurrentContextInterruptFlag(true);
    return prev ? 1 : 0;
}

bool OS_HLE_InterruptsEnabled() noexcept
{
    return g_interrupts_enabled.load(std::memory_order_acquire);
}

extern "C" uint32_t OS____InterruptInit_HLE(uint32_t r3, uint32_t r4, uint32_t r5, uint32_t r6, uint32_t r7, uint32_t r8)
{
    (void)r3;
    (void)r4;
    (void)r5;
    (void)r6;
    (void)r7;
    (void)r8;

    std::call_once(interrupt_init_log_once, [&]() {
        RT_LOG(RT_TAG_OS) << "OS____InterruptInit_HLE called: r3=" << r3 << " r4=" << r4 << " r5=" << r5
                  << " r6=" << r6 << " r7=" << r7 << " r8=" << r8 << std::endl;
        RT_LOG(RT_TAG_OS) << "OSInterruptInit: skipped hardware MMIO setup; marking interrupts initialized" << std::endl;
    });

    // Keep interrupts disabled until RestoreInterrupts decides otherwise.
    g_interrupts_enabled.store(false);

    try {
        // Initialize interrupt vector table pointer and clear the table (0x20 entries).
        ::Memory::Write32(kInterruptHandlerTablePtrAddr, kInterruptHandlerTableAddr);
        if (auto* table = ::Memory::GetPointer(kInterruptHandlerTableAddr, kInterruptHandlerTableBytes)) {
            BrawlDirtyMemory::Mark(kInterruptHandlerTableAddr,kInterruptHandlerTableBytes);
            std::memset(table, 0, kInterruptHandlerTableBytes);
        } else {
            for (size_t offset = 0; offset < kInterruptHandlerTableBytes; offset += 4) {
                ::Memory::Write32(kInterruptHandlerTableAddr + static_cast<uint32_t>(offset), 0);
            }
        }

        // Reset interrupt mask state tracked in guest memory and our host mirror.
        ::Memory::Write32(kInterruptMaskLoAddr, 0);
        ::Memory::Write32(kInterruptMaskHiAddr, 0);
        g_interrupt_mask.store(0);
    } catch (const ::Memory::AccessViolation& e) {
        LogMemoryError(RT_TAG_OS, "OS____InterruptInit_HLE", e);
    }

    return 0;
}

extern "C" uint32_t OS__ExceptionInit_HLE(uint32_t r3, uint32_t r4, uint32_t r5, uint32_t r6, uint32_t r7, uint32_t r8, uint32_t r20)
{
    (void)r3;
    (void)r4;
    (void)r5;
    (void)r6;
    (void)r7;
    (void)r8;
    (void)r20;

    std::call_once(exception_init_log_once, [&]() {
        RT_LOG(RT_TAG_OS) << "OS__ExceptionInit_HLE called: r3=" << r3 << " r4=" << r4 << " r5=" << r5
                  << " r6=" << r6 << " r7=" << r7 << " r8=" << r8 << " r20=" << r20 << std::endl;
        RT_LOG(RT_TAG_OS) << "OSExceptionInit: skipped exception vector setup" << std::endl;
    });
    return 0;
}

extern "C" uint32_t __OSSetInterruptHandler_801a65f8_hle(uint32_t interrupt, uint32_t handler)
{
    constexpr uint32_t kMaxInterrupts = 32;

    uint32_t tableBase = 0;
    try {
        tableBase = ::Memory::Read32(kInterruptHandlerTablePtrAddr);
    } catch (const ::Memory::AccessViolation&) {
        tableBase = 0;
    }

    if (tableBase == 0) {
        tableBase = kInterruptHandlerTableAddr;
        try {
            ::Memory::Write32(kInterruptHandlerTablePtrAddr, tableBase);
        } catch (const ::Memory::AccessViolation&) {
            // If we cannot write the pointer, fail gracefully.
        }
    }

    if (interrupt >= kMaxInterrupts) {
        return 0;
    }

    const uint32_t entryAddr = tableBase + interrupt * 4u;
    uint32_t previous = 0;
    try {
        previous = ::Memory::Read32(entryAddr);
        ::Memory::Write32(entryAddr, handler);
    } catch (const ::Memory::AccessViolation& e) {
        LogMemoryError(RT_TAG_OS, "__OSSetInterruptHandler_801a65f8", e);
    }

    return previous;
}

extern "C" uint32_t __OSUnmaskInterrupts_801a69bc_hle(uint32_t mask)
{
    const int32_t level = OS__DisableInterrupts_HLE();

    uint32_t previous = 0;
    try {
        const uint32_t loMask = ::Memory::Read32(kInterruptMaskLoAddr);
        const uint32_t hiMask = ::Memory::Read32(kInterruptMaskHiAddr);
        previous = loMask;

        const uint32_t newLo = loMask & ~mask;
        ::Memory::Write32(kInterruptMaskLoAddr, newLo);
        g_interrupt_mask.store(newLo);

        const uint32_t combinedBefore = loMask | hiMask;
        const uint32_t combinedAfter = newLo | hiMask;
        for (uint32_t pending = mask & combinedBefore; pending != 0; pending = SetInterruptMask_HLE(pending, combinedAfter)) {
        }
    } catch (const ::Memory::AccessViolation& e) {
        LogMemoryError(RT_TAG_OS, "__OSUnmaskInterrupts_801a69bc", e);
    }

    OS__RestoreInterrupts_HLE(level);
    return previous;
}

// EXI: early hardware init touches Hollywood registers (0xCD00xxxx). Provide a no-op stub.
extern "C" uint32_t EXIInit_HLE()
{
    RT_LOG(RT_TAG_OS) << "EXIInit_HLE called: skipping MMIO register setup" << std::endl;
    return 0;
}

// ----------------------------------------------------------------------------
// Interrupt Controller - Mask/Unmask Hardware Interrupts
// ----------------------------------------------------------------------------

// SetInterruptMask (0x801b12b0): stub for Hollywood interrupt controller MMIO we don't emulate.
// Callers loop on this until it returns 0, so always return 0 to break the loop.
extern "C" uint32_t SetInterruptMask_HLE(uint32_t mask, uint32_t enable)
{
    // Keep the state tracking (useful for debugging)
    static std::atomic<int> call_count{0};
    const int prev_count = call_count.fetch_add(1);

    uint32_t old_mask = g_interrupt_mask.load();
    uint32_t new_mask = old_mask;
    if (enable) {
        new_mask = old_mask | mask;
    } else {
        new_mask = old_mask & ~mask;
    }
    g_interrupt_mask.store(new_mask);

    // Log occasionally
    if (prev_count < 8 || (prev_count & 0x3FF) == 0) {
        RT_LOG(RT_TAG_OS) << "SetInterruptMask_HLE called: mask=0x" << std::hex << mask << std::dec
                  << " enable=" << enable
                  << " (forcing return 0 to break loop)" << std::endl;
    }
    return 0;
}

PPC_NATIVE_OVERRIDE(801DCF10, OS__DisableInterrupts_HLE, int32_t, (), ());
PPC_NATIVE_OVERRIDE(801DCF24, OS__EnableInterrupts_HLE, int32_t, (), ());
PPC_NATIVE_OVERRIDE(801DCF38, OS__RestoreInterrupts_HLE, int32_t, (int32_t level), (level));
PPC_NATIVE_OVERRIDE(801DCF80, OS____InterruptInit_HLE, uint32_t, (uint32_t r3, uint32_t r4, uint32_t r5, uint32_t r6, uint32_t r7, uint32_t r8), (r3, r4, r5, r6, r7, r8));
PPC_NATIVE_OVERRIDE(801DD044, SetInterruptMask_HLE, uint32_t, (uint32_t mask, uint32_t enable), (mask, enable));
PPC_NATIVE_OVERRIDE(801D6168, OS__ExceptionInit_HLE, uint32_t, (uint32_t r3, uint32_t r4, uint32_t r5, uint32_t r6, uint32_t r7, uint32_t r8, uint32_t r20), (r3, r4, r5, r6, r7, r8, r20));
PPC_NATIVE_OVERRIDE(801E531C, EXIInit_HLE, uint32_t, (), ());
REGISTER_NATIVE_FUNCTION(0x801DCF5C, __OSSetInterruptHandler_801a65f8_hle);
REGISTER_NATIVE_FUNCTION(0x801DD320, __OSUnmaskInterrupts_801a69bc_hle);

// OS____MaskInterrupts (0x801b1510): stubbed out because its verification loop reads MMIO
// registers we don't emulate, which would spin forever.
extern "C" uint32_t OS____MaskInterrupts_HLE(uint32_t mask, uint32_t unmask)
{
    static std::atomic<int> call_count{0};
    const int count = call_count.fetch_add(1);
    
    if (count < 5) {
        RT_LOG(RT_TAG_OS) << "OS____MaskInterrupts_HLE called: mask=0x" << std::hex << mask
                  << " unmask=0x" << unmask << std::dec 
                  << " (stubbed to prevent MMIO verification loop)" << std::endl;
    }
    
    // Update our internal mask state
    uint32_t old_mask = g_interrupt_mask.load();
    uint32_t new_mask = old_mask;
    
    if (unmask) {
        new_mask = old_mask & ~mask;  // Clear bits
    } else {
        new_mask = old_mask | mask;   // Set bits
    }
    
    g_interrupt_mask.store(new_mask);
    
    // Return the previous mask state
    return old_mask;
}

PPC_NATIVE_OVERRIDE(801DD2A0, OS____MaskInterrupts_HLE, uint32_t, (uint32_t mask, uint32_t unmask), (mask, unmask));

// ----------------------------------------------------------------------------
// EXISelect / EXIDeselect - HLE Stubs (0x801b95c0 / 0x801b96f0)
// Real implementation touches MMIO at 0xCD0068xx; stub returns 1 (success).
// ----------------------------------------------------------------------------

extern "C" uint32_t EXISelect_HLE(uint32_t channel, uint32_t device, uint32_t frequency)
{
    // Log occasionally to avoid spam if polled frequently
    static int log_counter = 0;
    if (log_counter++ < 10) {
        RT_LOG(RT_TAG_OS) << "EXISelect_HLE called: channel=" << channel
                  << " device=" << device << " freq=" << frequency 
                  << " (stubbed success)" << std::endl;
    }
    return 1; // Return 1 (true) to indicate successful selection
}

// Body for the EXI stubs that take only a channel and report success: the real
// ops drive Hollywood MMIO we do not emulate, and the callers loop until they
// see success. Each keeps its own log budget and wording; the registrations
// stay spelled out below because the translator scans them by text.
#define EXI_CHANNEL_STUB(name, logLimit, channelLabel)                    \
    extern "C" uint32_t name(uint32_t channel)                            \
    {                                                                     \
        static int log_count = 0;                                         \
        if (log_count++ < (logLimit)) {                                   \
            RT_LOG(RT_TAG_OS) << #name " called: " channelLabel           \
                      << channel << " (stubbed success)" << std::endl;    \
        }                                                                 \
        return 1;                                                         \
    }

EXI_CHANNEL_STUB(EXIDeselect_HLE, 10, "channel=")

// Register the functions
PPC_NATIVE_OVERRIDE(801E4D4C, EXISelect_HLE, uint32_t, (uint32_t channel, uint32_t device, uint32_t frequency), (channel, device, frequency));
PPC_NATIVE_OVERRIDE(801E4E7C, EXIDeselect_HLE, uint32_t, (uint32_t channel), (channel));

// ----------------------------------------------------------------------------
// SetExiInterruptMask (0x801b8a30): stubbed no-op, our fake EXI devices need no interrupt masking.
// ----------------------------------------------------------------------------
extern "C" void SetExiInterruptMask_HLE(uint32_t channel, uint32_t exi_struct_ptr)
{
    // channel: r3 (0, 1, 2)
    // exi_struct_ptr: r4
    // This function is void and typically just modifies internal OS masks.
    // We treat it as a successful no-op.
}

// Register the function
PPC_NATIVE_OVERRIDE_VOID(801E41F4, SetExiInterruptMask_HLE, (uint32_t channel, uint32_t exi_struct_ptr), (channel, exi_struct_ptr));

// ----------------------------------------------------------------------------
// EXI Transaction Stubs (Imm, Dma, Sync, Unlock)
// ----------------------------------------------------------------------------

// RVL__EXIImm / EXIImm
// Address: 0x801b8b20
// Behavior: Performs an Immediate transfer (1-4 bytes) over EXI.
//           Stub: Return 1 (success). If it's a read, we clear the buffer.
extern "C" uint32_t EXIImm_HLE(uint32_t channel, uint32_t buffer, uint32_t length, uint32_t type, uint32_t callback)
{
    // type: 0=Read, 1=Write, 2=RW
    // If reading, clear the destination buffer to 0 to be safe.
    if (type == 0 || type == 2) {
        try {
            for (uint32_t i = 0; i < length; ++i) {
                ::Memory::Write8(buffer + i, 0);
            }
        } catch (...) {
            RT_LOG(RT_TAG_OS) << "EXIImm: Failed to write to guest buffer 0x" << std::hex << buffer << std::dec << std::endl;
        }
    }
    
    // Log only occasionally
    static int log_count = 0;
    if (log_count++ < 5) {
        RT_LOG(RT_TAG_OS) << "EXIImm_HLE called: chan=" << channel << " len=" << length << " type=" << type << " (stubbed success)" << std::endl;
    }
    return 1; // Success
}

// RVL__EXIDma / EXIDma
// Address: 0x801B8E50
// Behavior: Performs a DMA transfer over EXI.
//           Stub: Return 1 (success).
extern "C" uint32_t EXIDma_HLE(uint32_t channel, uint32_t buffer, uint32_t length, uint32_t type, uint32_t callback)
{
    static int log_count = 0;
    if (log_count++ < 5) {
        RT_LOG(RT_TAG_OS) << "EXIDma_HLE called: chan=" << channel << " len=" << length << " (stubbed success)" << std::endl;
    }
    return 1; // Success
}

// RVL__EXISync / EXISync
// Address: 0x801B8F50
// Behavior: Waits for the current EXI transfer to complete.
//           Stub: Return 1 (success) immediately.
EXI_CHANNEL_STUB(EXISync_HLE, 5, "chan=")

// RVL__EXIUnlock / EXIUnlock
// Address: 0x801B9E70
// Behavior: Unlocks the EXI channel and triggers any pending callbacks.
//           Stub: Return 1 (success) to bypass internal callback logic that causes the 0x0 crash.
EXI_CHANNEL_STUB(EXIUnlock_HLE, 5, "chan=")

// ----------------------------------------------------------------------------
// OSSetPowerCallback (0x801B6730): sets the power-button callback pointer in the SDA (r13);
// the real STM/IOS registration is stubbed.
// ----------------------------------------------------------------------------
extern "C" uint32_t OSSetPowerCallback_HLE(CpuContext* ctx)
{
    CpuContext* cpu = ctx ? ctx : &GetPersistentCpuContext();
    if (!cpu) return 0;

    const uint32_t newCallback = cpu->gpr[3];
    const uint32_t r13 = cpu->gpr[13];

    // __OSDefaultPowerCallback in NSMBW
    constexpr uint32_t kDefaultCallbackAddr = 0x801E2984u;

    // Offsets from R13 (SDA2)
    const uint32_t kCallbackPtrAddr = r13 - 0x3d00u;    // PowerCallback (SPM)
    const uint32_t kHandlerActiveAddr = r13 - 0x3d08u;  // StmEhRegistered (SPM)

    RT_LOG(RT_TAG_OS) << "OSSetPowerCallback_HLE called: newCB=0x"
              << std::hex << newCallback << std::dec << std::endl;

    // 1. Disable Interrupts (Preserve atomicity as per SDK)
    int32_t oldLevel = OS__DisableInterrupts_HLE();

    uint32_t oldCallback = kDefaultCallbackAddr;

    try {
        // 2. Read the current callback
        if (::Memory::Contains(kCallbackPtrAddr, 4)) {
            oldCallback = ::Memory::Read32(kCallbackPtrAddr);
        }

        // 3. Update to the new callback (or reset to default if nullptr passed)
        uint32_t callbackToWrite = (newCallback != 0) ? newCallback : kDefaultCallbackAddr;
        ::Memory::Write32(kCallbackPtrAddr, callbackToWrite);

        // 4. Simulate STM Event Handler Registration
        // Real code calls IOS_IoctlAsync here. We just set the flag to 1 
        // to pretend the event handler was successfully registered.
        uint32_t isActive = ::Memory::Read32(kHandlerActiveAddr);
        if (isActive == 0) {
            ::Memory::Write32(kHandlerActiveAddr, 1);
        }

    } catch (const ::Memory::AccessViolation& e) {
        LogMemoryError(RT_TAG_OS, "OSSetPowerCallback", e);
    }

    // 5. Restore Interrupts
    OS__RestoreInterrupts_HLE(oldLevel);

    // 6. Return logic: If old callback was default, return NULL. Otherwise return old address.
    if (oldCallback == kDefaultCallbackAddr) {
        return 0;
    }
    return oldCallback;
}

// Register the function
PPC_NATIVE_OVERRIDE(801E2504, OSSetPowerCallback_HLE, uint32_t, (CpuContext* ctx), (ctx));

PPC_NATIVE_OVERRIDE(801E42E4, EXIImm_HLE, uint32_t, (uint32_t channel, uint32_t buffer, uint32_t length, uint32_t type, uint32_t callback), (channel, buffer, length, type, callback));
PPC_NATIVE_OVERRIDE(801E4604, EXIDma_HLE, uint32_t, (uint32_t channel, uint32_t buffer, uint32_t length, uint32_t type, uint32_t callback), (channel, buffer, length, type, callback));
PPC_NATIVE_OVERRIDE(801E46FC, EXISync_HLE, uint32_t, (uint32_t channel), (channel));
PPC_NATIVE_OVERRIDE(801E55DC, EXIUnlock_HLE, uint32_t, (uint32_t channel), (channel));

// ----------------------------------------------------------------------------
// IPC Register Access Stubs (0x80224350 write / 0x80224340 read): Broadway-IOS MMIO,
// unmapped here, so abort loudly instead of crashing silently.
// ----------------------------------------------------------------------------

extern "C" void IPCWriteReg_HLE(uint32_t index, uint32_t value)
{
    // index: Register index (0=Command, 1=Result, 2=Control, etc.)
    // value: 32-bit value to write
    // CRASH: We need to identify callers and stub them at a higher level
    RT_LOG(RT_TAG_OS) << "IPCWriteReg_HLE called: idx=" << index
              << " val=0x" << std::hex << value << std::dec << std::endl;
    RT_LOG(RT_TAG_OS) << "IPC hardware access detected - stub the caller instead!" << std::endl;
    std::fflush(stderr);
    std::abort();
}

extern "C" uint32_t IPCReadReg_HLE(uint32_t index)
{
    // index: Register index
    // CRASH: We need to identify callers and stub them at a higher level
    RT_LOG(RT_TAG_OS) << "IPCReadReg_HLE called: idx=" << index << std::endl;
    RT_LOG(RT_TAG_OS) << "IPC hardware access detected - stub the caller instead!" << std::endl;
    std::fflush(stderr);
    std::abort();
}

// Register the functions
PPC_NATIVE_OVERRIDE_VOID(80211ad0, IPCWriteReg_HLE, (uint32_t index, uint32_t value), (index, value));
PPC_NATIVE_OVERRIDE(80211ac0, IPCReadReg_HLE, uint32_t, (uint32_t index), (index));

// ----------------------------------------------------------------------------
// IPCCltInit (Brawl 0x80211F28), as Brawl's runs it, once (its Initialized flag, r13-0x3824): IPCInit (translated,
// IPCBufferLo/Hi from __OSGetIPCBufferLo/Hi; without it ISFS_OpenLib finds no IPC arena), then the 4 KiB iosHeap at the
// buffer's low end - -22 when it does not fit below IPCBufferHi, else iosCreateHeap(lo, 0x1000) with its id at
// r13-0x5754 and IPCSetBufferLo(lo + 0x1000) - then the IOS request tables (0x80213994). Left out: the IPC interrupt
// handler and unmask and the IPC control register write (IPCWriteReg_HLE aborts), hardware the HLE IOS bypasses.
// ----------------------------------------------------------------------------
extern "C" int32_t IPCCltInit_HLE(CpuContext* ctx)
{
    constexpr uint32_t kInitializedOffset = 0x3824u;  // IPCCltInit's Initialized flag
    constexpr uint32_t kBufferLoOffset = 0x3844u;     // IPCBufferLo (IPCGetBufferLo 0x80211AE8, IPCSetBufferLo 0x80211AF0)
    constexpr uint32_t kBufferHiOffset = 0x3840u;     // IPCBufferHi (IPCGetBufferHi 0x80211AE0)
    constexpr uint32_t kIosHeapIdOffset = 0x5754u;    // the iosHeap's id
    constexpr uint32_t kIosHeapSize = 0x1000u;
    const uint32_t r13 = ctx->gpr[13];
    if (Memory::Read32(r13 - kInitializedOffset) != 0) return 0;
    Memory::Write32(r13 - kInitializedOffset, 1);

    InvokeIndirectCpu(0x80211A2Cu, ctx);  // IPCInit
    const uint32_t lo = Memory::Read32(r13 - kBufferLoOffset);
    if (lo + kIosHeapSize > Memory::Read32(r13 - kBufferHiOffset)) return -22;  // IPC_EINVAL: no room for the iosHeap

    const uint32_t savedLr = ctx->lr;
    ctx->gpr[3] = lo;
    ctx->gpr[4] = kIosHeapSize;
    ctx->lr = 0x80211F88u;  // as called from IPCCltInit
    InvokeDirectCpu<0x80213468u>(ctx);  // iosCreateHeap
    Memory::Write32(r13 - kIosHeapIdOffset, ctx->gpr[3]);
    Memory::Write32(r13 - kBufferLoOffset, lo + kIosHeapSize);  // IPCSetBufferLo
    ctx->lr = 0x80211FBCu;
    InvokeDirectCpu<0x80213994u>(ctx);  // the IOS request tables
    ctx->lr = savedLr;

    RT_LOG(RT_TAG_OS) << "IPCCltInit: iosHeap 0x" << std::hex << lo << "+0x1000, IPC buffer lo now 0x" << lo + kIosHeapSize
                      << std::dec << std::endl;
    return 0;
}

PPC_NATIVE_OVERRIDE(80211F28, IPCCltInit_HLE, int32_t, (CpuContext* ctx), (ctx));
