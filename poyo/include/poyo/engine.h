// Poyo public API: an Engine runs guest PowerPC code on guest State and guest memory, compiling it to host code
// (or, without a native backend, interpreting its IR). The embedder (an HLE runtime) owns the State objects (one per
// guest thread / fiber), registers host functions for guest addresses (hooks), and gets control back on host exits.
#pragma once

#include "poyo/state.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace poyo {

class GuestMemory;

enum class ExitKind : uint8_t {
    Returned,   // Call: the guest function returned
    Syscall,    // sc; state.pc = the instruction after it
    Rfi,        // rfi; state.pc = SRR0
    Trap,       // tw / twi taken; state.pc = the trap
    Invalid,    // undecodable word at state.pc, or state.pc outside the fetchable range [0x80000000, 0xA0000000)
                // (Dolphin's boot IBATs; no ISI is emulated: the embedder may raise one)
    HookExit,   // a hook asked to leave (state as the hook left it)
    Stopped,    // RequestStop()
    Idle,       // an unconditional branch to itself (EngineOptions::idleExit); state.pc = the branch, so resuming
                // spins there until the embedder delivers an interrupt
    FpUnavailable,  // a floating-point instruction with MSR[FP] clear (EngineOptions::fpUnavailable); state.pc = that
                    // instruction, not executed (the embedder raises the FP unavailable exception, vector 0x800)
};

struct RunResult {
    ExitKind kind = ExitKind::Returned;
};

// What the engine does after a hook.
enum class HookResult : uint8_t {
    Return,       // return to LR, as the guest function's blr would (the hook stood in for the whole function)
    ContinueAt,   // continue at state.pc (the hook set it; LR and the host return stack are left as they are)
    RunOriginal,  // run the guest code at the hooked pc as if it were not hooked (wrappers, mid-function hooks); a
                  // later branch or fall-through back to the hooked pc fires the hook again
    Exit,         // the current Run / Call returns ExitKind::HookExit (state as the hook left it)
};

// A host function registered for a guest pc (HLE). It runs whenever guest execution reaches the pc: by a call or
// branch from anywhere, by falling through from the previous instruction, or as the entry of a Run / Call (a hooked
// pc is a region boundary, so compiled code never runs past it). state.pc is the hooked pc when it is called. It
// reads arguments from / writes results to the State like the guest code would (r3.., f1..). It may call Run / Call
// (nested activations), SetHook / ClearHook, InvalidateRange / Write and Flush, and may switch guest fibers (another
// fiber's Run / Call may then run on this host thread and even drop all compiled code: this one's suspended frames
// stay valid). Must not throw.
using HookFn = HookResult (*)(State& state, void* user) noexcept;

// A guest store into the MMIO window (layout.h kMmioOffset: guest 0xCC000000-0xCDFFFFFF in any view). `address` is
// the guest address the store used; `bytes` are the stored bytes in guest (big-endian) order; `size` is 1, 2, 4 or 8
// for scalar stores, 32 for dcbz (zeros at the line, address = line start), anything up to 32 for others (psq_st
// writes its quantized size). Poyo does not write the window's backing: the handler does what the device does and,
// when later loads must read something, writes it through GuestMemory::MmioHost. Without a handler these stores are
// dropped. Called on the thread running the guest code, from compiled code (or the interpreters): it must not call
// Run / Call, switch guest fibers or wait for another guest thread. Must not throw.
//
// Write-gather pipe (EngineOptions::gatherPipeAddress): stores whose address is the pipe's (any view of it, any size,
// psq_st / stfs / stfd after their conversions) are not handed over one by one. They append their big-endian bytes to
// a buffer the activation owns (compiled code inline when the address is a compile-time constant, the slow path
// otherwise), and the handler receives each run of them as one call: `address` = gatherPipeAddress exactly as
// configured, `bytes` the run's bytes in program order, `size` 1 .. kGatherPipeBufferBytes. A store whose address only
// overlaps the pipe address, or lies elsewhere in the pipe's page, is an ordinary MMIO store. Ordering rule: whenever
// Poyo calls into the embedder (this handler for any other store, a hook, the time base) or a Run / Call returns,
// every earlier pipe store of that activation has been delivered first. So the handler sees the pipe and every other
// MMIO store in program order, and a hook or the code after Run / Call sees no pending pipe bytes. (A buffer also
// drains when full.) The buffer and its cursor are per activation (Run / Call, and the State it runs), so host
// threads running guest code at once never share one; each delivers its runs on its own thread.
using StoreHandler = void (*)(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept;

// Most bytes one gather-pipe run delivers to the StoreHandler (the activation's buffer).
inline constexpr uint32_t kGatherPipeBufferBytes = 4096;

// Time base source callback for mftb. Must not throw.
using TimebaseFn = uint64_t (*)(void* user) noexcept;

// The SPRs an embedder owns (DEC; the time base writes TBL_W / TBU_W): mfspr asks `read` (false: State::spr[n] as
// stored), mtspr tells `write` after State::spr[n] holds the value. Called on the thread running guest code (from the
// interpreter: these instructions never run as compiled code); must not call Run / Call, switch fibers, or throw.
using SprReadFn = bool (*)(void* user, uint32_t spr, uint32_t* value) noexcept;
using SprWriteFn = void (*)(void* user, uint32_t spr, uint32_t value) noexcept;

// Locked-cache DMA store notification (LC -> guest RAM). Called after the bytes land in RAM, on the thread running
// guest code; must not call Run / Call, switch fibers, or throw.
using DmaWriteHandler = void (*)(void* user, uint32_t address, uint32_t size) noexcept;

struct EngineOptions {
#if defined(__aarch64__) || defined(_M_ARM64)
    uint64_t codeBytes = 128ull << 20;  // 128 MiB: every offset fits AArch64's +-128 MiB B/BL reach
#else
    uint64_t codeBytes = 256ull << 20;  // code arena
#endif
    uint64_t dataBytes = 32ull << 20;   // data arena
    bool jit = true;                    // false: run the IR interpreter (no native code)
    uint64_t hostStackBudget = 512u << 10;  // host stack bytes guest calls may nest into before the return stack resets
    uint32_t compileThreads = 0;        // Precompile worker threads (0: conservative auto-scaling, 1..4)
    // Guest address of a write-gather pipe in the MMIO window (StoreHandler), e.g. 0xCC008000 for the GX FIFO; 0: none
    // (every MMIO store reaches the handler on its own). Create fails for an address outside the window.
    uint32_t gatherPipeAddress = 0;
    // Map direct absolute branches (`ba`/`bla`/`bca`/`bcla`) targeting low MEM1 addresses (< 32 MiB) into 0x80000000..
    // for Wii mods (Project+, Cobalt, BrawlEx) whose Gecko IBAT1 code aliases virtual 0x00000000 onto physical MEM1.
    bool mapLowBranchesToMem1 = false;
    // Every branch back into a region (a loop) polls for RequestStop, so a guest loop waiting for an interrupt's side
    // effect can be stopped and the embedder can deliver the interrupt (an embedder emulating the hardware's
    // interrupts needs it; an HLE embedder whose waits are natives does not, and saves a check per iteration).
    bool pollLoops = false;
    // An unconditional branch to itself (`b .`, a guest idle loop) exits as ExitKind::Idle instead of spinning, so the
    // embedder can wait for its next interrupt rather than burn a host core.
    bool idleExit = false;
    // A floating-point instruction run with MSR[FP] clear exits as ExitKind::FpUnavailable before it executes, as the
    // hardware raises the FP unavailable exception. An OS that saves FPU state lazily (the GameCube / Wii OS) depends on
    // it; an embedder that never clears MSR[FP] does not, and saves a check per block that uses the FPU.
    bool fpUnavailable = false;
    // When a background-precompiled region hits the block/instruction cap (or shrinks), also enqueue its forward
    // in-window Op::Exit continuation targets so truncated mega-functions do not cold-compile mid-frame.
    bool precompileTruncatedExits = false;
};

// Counters of the code cache and ahead-of-time compilation.
struct CompileStats {
    uint64_t compiled = 0;           // regions compiled to host code (on demand + Precompile)
    uint64_t precompiled = 0;        // of which by Precompile workers
    uint64_t precompileSkipped = 0;  // Precompile pcs that already had code (or a hook) or changed meanwhile
};

// Crash-safe, lock-free inspection results (DescribeHostCode / DescribeHostMemory / WalkGuestFrames).
enum class CodeKind : uint8_t { None, Stub, Region, RegionCold, RegionOriginal, LeafHook };

struct CodeLocation {
    CodeKind kind = CodeKind::None;
    uint32_t entryPc = 0;        // guest entry pc (0 for Stub)
    uint32_t offset = 0;         // byte offset inside this stub or region
    uint32_t size = 0;           // byte size of this stub or region
    const char* name = nullptr;  // static stub name when kind == Stub
};

enum class MemZone : uint8_t { None, GuestRam, GuestMmio, GuestWindow, PolicyMap, DirtyMap, DispatchTable, CodeMap };

struct GuestMemLocation {
    MemZone zone = MemZone::None;
    uint32_t guestAddress = 0;  // guest address (0x80.. / 0x90.. / 0xCC.. or canonical offset)
};

struct GuestFrame {
    uint32_t returnPc = 0;       // guest return PC stored on the host return stack
    uintptr_t hostReturn = 0;    // host return address in the caller
    uint32_t callerEntryPc = 0;  // Poyo region entryPc containing hostReturn (0 if stub / unknown)
};

class Engine {
public:
    static std::unique_ptr<Engine> Create(const EngineOptions& options, std::string* error = nullptr) noexcept;
    virtual ~Engine() = default;

    virtual GuestMemory& memory() noexcept = 0;
    virtual const GuestMemory& memory() const noexcept = 0;

    // Calls the guest function at `pc` (LR = a sentinel) and returns when it returns, or on an exit.
    // An activation (Run / Call) keeps engine bookkeeping in its State until it returns: a hook may start a nested one
    // with the same State, but activations suspended on different guest fibers need a State each.
    virtual RunResult Call(State& state, uint32_t pc) noexcept = 0;
    // Runs from `pc` until an exit (a guest that never exits never returns).
    virtual RunResult Run(State& state, uint32_t pc) noexcept = 0;
    // Unlinks any suspended activations referencing `state` (for embedders destroying a guest fiber without unwinding
    // its host stack out of Run / Call). Call before freeing the fiber's host stack and State.
    virtual void AbandonState(const State& state) noexcept = 0;

    // Registers (or replaces) the hook at pc; null fn clears it. Compiled code that decoded the word at pc is dropped
    // (regions now end there), also while it is on a host stack: it notices when a call it made returns. Thread-safe;
    // code another host thread is executing at that moment may still run past the pc once.
    virtual void SetHook(uint32_t pc, HookFn fn, void* user) noexcept = 0;
    // Fast-path hook for pure C leaf callbacks that never call back into the Engine (Run / Call / SetHook / ClearHook /
    // Flush), never switch fibers, and never modify State::gqr or State::fpscr. When fn returns HookResult::Return,
    // skips the per-call running-counter handshake, FPSCR reload and GQR re-check (pending gather-pipe bytes are still
    // drained before calling fn); returning HookResult::RunOriginal / ContinueAt / Exit falls back to the normal path.
    virtual void SetLeafHook(uint32_t pc, HookFn fn, void* user) noexcept = 0;
    virtual void ClearHook(uint32_t pc) noexcept = 0;
    // Receives guest stores into the MMIO window (StoreHandler). Thread-safe; null: such stores are dropped.
    virtual void SetStoreHandler(StoreHandler fn, void* user) noexcept = 0;
    // Receives locked-cache DMA stores into guest RAM (DmaWriteHandler). Thread-safe; null: no notification.
    virtual void SetDmaWriteHandler(DmaWriteHandler fn, void* user) noexcept = 0;

    // Guest memory written by the host (DMA, HLE copies, loaders): drops compiled code that decoded those bytes.
    // Thread-safe. Writes through GuestMemory::Write must be followed by this when they may hit code.
    virtual void InvalidateRange(uint32_t address, uint32_t size) noexcept = 0;
    // Like InvalidateRange, but skips dropping regions whose decoded instruction bytes still match their compiled
    // hash (use for HLE ICInvalidateRange and bulk host writes / rollback restores that may touch code pages without
    // modifying the instructions themselves).
    virtual void InvalidateIfChanged(uint32_t address, uint32_t size) noexcept = 0;
    // Host write of guest memory that may hold code (loaders, Gecko patches, DMA into code): copies the bytes that
    // land in RAM and invalidates, under the engine lock, so it is race-free with compiles and Precompile workers on
    // other threads (GuestMemory::Write + InvalidateRange is not, while Precompile may read those bytes).
    virtual void Write(uint32_t address, const void* data, uint32_t size) noexcept = 0;
    // Like Write, but copies under the engine lock without invalidating yet; caller must call InvalidateIfChanged (or
    // InvalidateRange) before resuming guest code. Useful for atomic multi-write patch passes (e.g. Gecko code lists)
    // where two patches overwrite the same address back to its original word within one batch.
    virtual void WriteDeferred(uint32_t address, const void* data, uint32_t size) noexcept = 0;
    // Time base source for mftb (deterministic clock of the embedder); null = 0.
    virtual void SetTimebase(TimebaseFn timebase, void* user) noexcept = 0;
    // SPRs the embedder owns (SprReadFn / SprWriteFn). Set before guest code runs; null: as stored.
    virtual void SetSprHandler(SprReadFn read, SprWriteFn write, void* user) noexcept = 0;
    // Asks running guest code to stop at its next dispatch (thread-safe).
    virtual void RequestStop() noexcept = 0;
    // Drops all compiled code. Callable anywhere: between runs (the memory is reused at once), or from a hook, a store
    // handler or another thread while guest code runs (the memory is reused at the next compile of any activation,
    // after every activation was stopped at a C++ boundary and its suspended frames made to return through dispatch).
    virtual void Flush() noexcept = 0;

    // ---- Ahead-of-time compilation (thread-safe; never blocks running guest code for longer than an install).
    // Queues guest function entries for background compilation on worker threads.
    // Typical use: after loading main.dol, Precompile its function entries (src/loader finds them); after the game
    // links a .rel module, Precompile the module's. Code that changes later is invalidated as usual.
    virtual void Precompile(const uint32_t* pcs, size_t count, bool highPriority = false) noexcept = 0;
    // Appends guest PCs that first entered native execution since the last drain (for lightweight executed-PC profiles).
    virtual size_t DrainExecutedPcs(std::vector<uint32_t>& out) noexcept = 0;
    // Blocks until every queued Precompile entry is done.
    virtual void WaitForPrecompile() noexcept = 0;
    // Lock-free check: true while Precompile workers have queued or in-flight work.
    virtual bool IsPrecompiling() const noexcept = 0;
    virtual CompileStats GetCompileStats() const noexcept = 0;

    // ---- Crash-safe diagnostics (lock-free, allocation-free, async-signal-safe).
    // Maps a host instruction pointer inside the JIT code arena to its stub or guest region.
    virtual bool DescribeHostCode(uintptr_t hostPc, CodeLocation& out) const noexcept = 0;
    // Maps a host address inside GuestMemory's reservation to its guest zone and address.
    virtual bool DescribeHostMemory(uintptr_t hostAddr, GuestMemLocation& out) const noexcept = 0;
    // Walks Poyo's 16-byte host return stack frames from `hostSp` (0 = state's last C++-boundary frame sp) to the
    // sentinel frame. Returns the number of guest caller frames written (innermost first).
    virtual size_t WalkGuestFrames(const State& state, uintptr_t hostSp, GuestFrame* out,
                                   size_t maxFrames) const noexcept = 0;
};

}  // namespace poyo
