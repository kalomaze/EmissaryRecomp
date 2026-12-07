#pragma once
// MKW_POYO (CMakeLists.txt): guest code runs on Poyo (src/poyo/poyo_bridge.cpp) instead of translated C++. This
// header is the runtime's side of the bridge and includes nothing of Poyo's, so any runtime file may use it.
//
// Registers. Poyo keeps each guest thread's registers in its own poyo::State (one per guest fiber, one per host
// thread outside the fibers); the runtime's natives keep running on CpuContext. The bridge copies between the two at
// the edges: a native Poyo reaches (a hook) gets the persistent CpuContext filled from the State it was called on,
// and what the native changed goes back; a native calling guest code (InvokeIndirectCpu) hands its CpuContext's
// registers to the State and takes the State's back after. Fields the CpuContext cannot hold (ps1 of every FPR, the
// time-base and other SPRs) stay in the State: a value the native did not change keeps them.
//
// Memory. Poyo's GuestMemory owns the 1 GiB window: Memory::Init adopts its base (memory_access.h's lean window), and
// the runtime's dirty marks and store-policy reads use Poyo's tables (memory_access.h, MKW_POYO).

#include <cstddef>
#include <cstdint>
#include <iosfwd>

struct CpuContext;

namespace PoyoBridge {

// Creates the engine and its guest memory. Before Memory::Init (SystemBridge::Initialize); fatal on failure.
void Initialize();
bool Initialized();

// The window: guest address a at Base() + (a & 0x3FFFFFFF). Poyo's dirty map (one byte per 64 bytes of the window,
// the runtime's BrawlDirtyMemory format) and store-policy map (one byte per 4 KiB page; nonzero: the store must take
// the checked path) are at fixed offsets from it (memory_access.h).
uint8_t* Base();

// main.dol from the disc (dvd_root/sys/main.dol) and the Gecko code handler (Sys/Gecko/codehandler.bin beside the
// executable, at 0x80001800) into guest memory. Replaces the translation's embedded data sections. Returns the DOL's
// entry point. Call StartPrecompile() after InstallHooks() to queue ahead-of-time compilation.
uint32_t LoadBootImage();

// After TranslatedFunctionRegistry::Finalize: every native in the registry becomes a Poyo hook at its address, and
// the runtime's mid-function hooks (rollback loop, sound) are set.
void InstallHooks();

// Starts background ahead-of-time compilation of boot entries queued by LoadBootImage(). Must be called after
// InstallHooks() so worker threads see the complete hook table and never inline hooked functions.
void StartPrecompile();
// Queues additional dynamically discovered code entries (e.g. newly patched Gecko C2 hooks and their return points).
void PrecompileEntries(const uint32_t* pcs, size_t count);

// Runs the guest function at `target` with `ctx`'s registers and returns its registers in `ctx` (lr as it was).
// ctx is the persistent context (natives, the main thread, the fibers): the calling guest thread's State; any other
// (an isolated register file, a callback on another host thread): a State of its own for the call.
void CallGuest(uint32_t target, CpuContext* ctx);
// CallGuest of the guest code at `target` even where a native is hooked there (a native's fallback to the code it
// stands in for, func_X_body; the runtime calling a translated function by name).
void CallGuestOriginal(uint32_t target, CpuContext* ctx);

// The host wrote guest memory [address, address + size) (DMA, loaders, HLE copies, snapshot restores): compiled code
// that decoded those bytes is dropped. Cheap when the range holds no compiled code.
void HostWrote(uint32_t address, uint32_t size);
// Post-write invalidation (ICInvalidateRange, rollback RestoreBytes after memcpy): drops only regions whose decoded
// instruction bytes actually changed.
void IcInvalidate(uint32_t address, uint32_t size);
// A host write of bytes that may be code (loaders, Gecko patches): copies and invalidates under the engine's lock.
void WriteCode(uint32_t address, const void* data, uint32_t size);

// Guest fibers (fiber_manager.cpp): every fiber runs its guest thread on its own State. A fiber's State is made
// when the fiber first runs (FiberState) and freed with the fiber; CurrentState / SetCurrentState carry the running
// fiber's across a host context switch (the switch saves the outgoing fiber's and puts it back when it resumes).
void* NewFiberState();
void FreeFiberState(void* state);
void* CurrentState();
void SetCurrentState(void* state);

// Rollback (brawl_rollback.cpp, brawl_online_core.cpp): the calling thread's architectural registers beyond
// CpuContext (ps1, SPRs, the reservation), saved with a snapshot and put back with it.
constexpr size_t kArchStateBytes = 0x310;
void SaveArchState(void* out);
void LoadArchState(const void* in);

// Counters for a log line (compiled / precompiled regions, hooks).
void LogStats(const char* when);

// Pristine-code check for main.dol functions guarded by native bodies (false if Gecko/mods patched the bytes).
bool NativeCodeIntact(uint32_t address);
bool NativeBodyEnabled(uint32_t address);
// True when Poyo's async AXFX join hooks are enabled (single source of truth for axfx_native.cpp).
bool AxfxAsyncEnabled();
// True while executing inside a non-reentrant Poyo callback (leaf hook, MmioStore, or DmaWrite) where Entry::inCode
// is still 1 and calling back into Engine::Call would risk a ReclaimWorldLocked deadlock.
bool InNonReentrantCall() noexcept;

// ---- Crash & hang diagnostics (Format* / WriteCrashSummaryAsyncSafe are lock-free, allocation-free, and signal-safe).
// Formats a host instruction pointer inside Poyo's code arena (e.g. "poyo 0x8019A874+0x14C" or "poyo_stub_store4+0x12").
bool FormatHostCode(uintptr_t hostPc, char* buf, size_t size) noexcept;
// Formats a host pointer inside Poyo's GuestMemory reservation (e.g. "guest RAM 0x80123456" or "guest MMIO 0xCC008000").
bool FormatHostMemory(uintptr_t hostAddr, char* buf, size_t size) noexcept;
// Async-signal-safe / SEH-safe stderr dump of Poyo region, faulting guest memory, live State registers, and guest frames.
void WriteCrashSummaryAsyncSafe(uintptr_t hostPc, uintptr_t hostSp, uintptr_t hostRbx, uintptr_t faultAddr) noexcept;
// Snapshots the current thread/fiber's live poyo::State into `out` (false if Poyo has no active State on this thread).
bool SnapshotCurrentCpu(CpuContext& out) noexcept;
// Writes Poyo host-frame guest call stack, EABI back-chain, and guest words around pc/lr to `os`.
void FormatGuestBacktrace(std::ostream& os, const void* statePtr = nullptr) noexcept;

}  // namespace PoyoBridge
