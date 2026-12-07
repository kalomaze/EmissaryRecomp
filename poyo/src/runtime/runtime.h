// Poyo runtime internals: the Engine implementation (src/runtime). Not a public header: the embedder sees engine.h;
// tests may use runtime/introspect.h and runtime/rollback.h.
//
// Data structures (all guarded by Runtime::mutex_ unless noted):
//   regions_    Region objects by id (a slot vector with a free list). A Region is the metadata of one compiled (or,
//               in IR mode, built) region: entry pc, canonical decoded ranges, the 4 KiB pages they touch, and either
//               its native code offset + validity byte or its IR Function.
//   pcMap_      canonical entry pc -> live region id (the code cache; the dispatch table is only its published view).
//   pageHead_   per canonical 4 KiB page (2^18 of them): head of a singly linked list in links_ of the live regions
//               touching the page. A page with a nonempty list has kPolicyCode; when its list empties the runtime
//               clears kPolicyCode and the page's code-map bits.
//   hooks_      canonical pc -> index into hookFns_.
//   originals_  canonical hooked pc -> id of its RunOriginal region (HookResult::RunOriginal): a region built at the
//               hooked pc whose edges back to it are Exits (frontend.h). Never in pcMap_ or the dispatch table.
//   activations_ every live Run / Call activation (Entry) of every host thread and fiber, for reclamation (jit_abi.h
//               "Reclamation"): running_ counts those whose compiled code may be running; reclaiming_ stops them at
//               their next C++ boundary (worldCv_).
//   workers_    Precompile threads (precompile.cpp), guarded by poolMu_ (never held with mutex_ the other way round:
//               poolMu_ is never taken while holding mutex_). Workers compile into their own scratch ExecMemory
//               outside mutex_, turn the region into a portable record and stage it under mutex_.
// Lock-free state: the dispatch table (release stores by the lock holder, compiled code reads), validity bytes
// (data arena, release stores), Region::alive (IR regions), stopEpoch_, active_.
#pragma once

#include "poyo/state.h"  // before backend.h, which uses State without including it

#include "backend/backend.h"
#include "frontend/frontend.h"
#include "ir/gqr_specialize.h"
#include "ir/ir.h"
#include "mem/bus.h"
#include "mem/exec_memory.h"
#include "mem/guest_memory.h"
#include "poyo/engine.h"
#include "runtime/flat_map.h"
#include "runtime/gqr.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace poyo::rt {

inline constexpr uint32_t kNil = 0xFFFFFFFFu;
inline constexpr uint32_t kNoCode = 0xFFFFFFFFu;
inline constexpr uint32_t kPageShift = 12;
inline constexpr uint32_t kPages = static_cast<uint32_t>(layout::kWindowSize >> kPageShift);

// Halves a region's size limits after an allocation / compile failure. False when it cannot get smaller.
inline bool ShrinkRegionOptions(frontend::RegionOptions& o) noexcept {
    if (o.maxInstructions <= 1) return false;
    o.maxInstructions = std::max<uint32_t>(1, o.maxInstructions / 2);
    o.maxBlocks = std::max<uint32_t>(2, o.maxBlocks / 2);
    return true;
}

struct Region {
    uint32_t id = 0;
    uint32_t entryPc = 0;          // the (aligned) pc it was built from
    uint32_t canon = 0;            // canonical entry pc (the cache key)
    uint32_t codeOffset = kNoCode; // native: the dispatch value; kNoCode for an IR region
    uint32_t validity = 0;         // native: data-arena offset of the validity byte
    bool live = false;
    bool irForced = false;         // the backend could not compile it (not a full arena): stays an IR region
    uint8_t gqrMask = 0;           // native: GQRs whose assumed values the code relies on (gqr.h)
    uint8_t sdaMask = 0;           // native: SDA bases (bit 0 = r2, bit 1 = r13) assumed by specialized code
    uint8_t unspecGqrMask = 0;     // native: GQRs read without specialization (dropped when those GQRs become known)
    uint8_t unspecSdaMask = 0;     // native: SDA bases read without specialization (dropped when r2/r13 initialize)
    bool original = false;         // the RunOriginal region of its (hooked) entry pc: keyed in originals_
    std::atomic<uint8_t> alive{0};      // IR regions: 1 while valid (read by IR frames without the lock)
    std::atomic<uint32_t> irRefs{0};    // IR regions: IR loop frames holding it (a retired region is freed at 0)
    std::vector<ir::CodeRange> ranges;  // canonical, word aligned, RAM only
    std::vector<uint32_t> pages;        // distinct canonical page numbers of `ranges`
    uint64_t codeHash = 0;              // Hash64 (seed 0) of the guest bytes in `ranges` when registered
    uint64_t codeHash2 = 0;             // Hash64 (seed 1) for 128-bit content verification on region revival
    std::unique_ptr<ir::Function> fn;   // IR regions
};

// An invalidated native region whose code bytes still live in the arena until the next reclaim. Self-modifying /
// toggling code (e.g. Gecko patches that flip a word between two values across a frame) revives in O(ranges) without
// arena allocation, relocation, or recompilation.
struct ParkedRegion {
    uint32_t entryPc = 0;
    uint32_t canon = 0;
    uint32_t codeOffset = kNoCode;
    uint32_t validity = 0;
    uint8_t gqrMask = 0;
    uint8_t sdaMask = 0;
    uint8_t unspecGqrMask = 0;
    uint8_t unspecSdaMask = 0;
    uint64_t codeHash = 0;
    uint64_t codeHash2 = 0;
    std::vector<ir::CodeRange> ranges;
};

// Why an entry left compiled code through the exit stub at the runtime's request.
enum class Pending : uint8_t {
    None,
    Stop,           // RequestStop: return ExitKind::Stopped (State::pc = where it stopped)
    HookExit,       // a hook returned HookResult::Exit (State as it left it)
    RunIr,          // the region at State::pc is an IR region: run it in the IR loop
    RunIrOriginal,  // the RunOriginal region of the hooked pc State::pc is an IR region: run it in the IR loop
    Invalid,        // State::pc cannot be fetched (guest_map.h IsFetchable): return ExitKind::Invalid
};

class Runtime;
struct RegionRecord;

// One Run / Call activation (on the C++ stack of Run / Call). State::scratch[kSlotRuntime] points at it.
struct Entry {
    Runtime* rt = nullptr;
    State* state = nullptr;
    Bus bus;                      // user = this Entry (slow stores know their State)
    uint32_t epoch = 0;           // stopEpoch_ when the entry began
    Pending pending = Pending::None;
    uint32_t current = kNil;      // IR loop: id of the running region (for kSlotFlags)
    uintptr_t stackLimit = 0;
    // Reclamation (jit_abi.h): prevActive / nextActive are under Runtime::mutex_. topSp / resetSp are written by the
    // owning thread at a C++ boundary before clearing inCode, and read by a reclaiming thread only while inCode == 0.
    Entry* prevActive = nullptr;
    Entry* nextActive = nullptr;
    Entry* root = nullptr;                   // outer Entry registered in activations_ (this for top-level entries)
    Entry* prevNested = nullptr;             // link in root->nested chain (for nested same-State Enter calls)
    std::atomic<Entry*> nested{nullptr};     // head of nested same-State Enter chain (published release / walked acquire)
    std::atomic<uint8_t> inCode{0};     // 1 while compiled code of this activation may be running
    std::atomic<uint8_t> hasFrames{0};  // 1 while inside trampoline: guest frames in [topSp, resetSp) (valid while !inCode)
    uintptr_t topSp = 0;                // topmost guest frame at the last C++ boundary (State scratch kSlotFrameSp)
    uintptr_t resetSp = 0;              // the sentinel frame (kSlotResetSp)
    void (*releaseIr)(void*) noexcept = nullptr;  // releases held IrLoop Region::irRefs if abandoned
    void* releaseIrCtx = nullptr;
    // The write-gather pipe's buffer (EngineOptions::gatherPipeAddress, jit_abi.h "Write-gather pipe"): compiled code
    // and SlowStore append at State scratch kSlotPipeCursor; [pipe, cursor) is pending until Runtime::PipeDrain. Per
    // activation, so concurrent host threads never share one. Left uninitialized (only [pipe, cursor) is ever read).
    alignas(16) uint8_t pipe[kGatherPipeBufferBytes];
};

struct EngineCounters {
    uint64_t nativeRegions = 0;
    uint64_t irRegions = 0;
    uint64_t invalidated = 0;
    uint64_t reclaims = 0;
    uint64_t irFallbacks = 0;
    uint64_t shrinks = 0;
    uint64_t precompiled = 0;        // regions compiled by Precompile workers and staged
    uint64_t precompileSkipped = 0;  // Precompile pcs that already had code / a hook / no longer matched memory
    uint64_t worldStops = 0;       // reclaims with activations alive (every activation brought to a boundary)
    uint64_t framesRewritten = 0;  // host-return slots pointed at the stale-return stub
    uint64_t lastWorldStopNs = 0;  // the last such reclaim: waiting for the activations, walking, resetting
    uint64_t maxWorldStopNs = 0;
};

class Runtime final : public Engine {
public:
    explicit Runtime(const EngineOptions& options) noexcept;
    ~Runtime() override;
    bool Init(std::string* error) noexcept;

    // Engine
    GuestMemory& memory() noexcept override { return *memory_; }
    const GuestMemory& memory() const noexcept override { return *memory_; }
    RunResult Call(State& state, uint32_t pc) noexcept override;
    RunResult Run(State& state, uint32_t pc) noexcept override;
    void AbandonState(const State& state) noexcept override;
    void SetHook(uint32_t pc, HookFn fn, void* user) noexcept override;
    void SetLeafHook(uint32_t pc, HookFn fn, void* user) noexcept override;
    void ClearHook(uint32_t pc) noexcept override;
    void SetStoreHandler(StoreHandler fn, void* user) noexcept override;
    void SetDmaWriteHandler(DmaWriteHandler fn, void* user) noexcept override;
    void InvalidateRange(uint32_t address, uint32_t size) noexcept override;
    void InvalidateIfChanged(uint32_t address, uint32_t size) noexcept override;
    void Write(uint32_t address, const void* data, uint32_t size) noexcept override;
    void WriteDeferred(uint32_t address, const void* data, uint32_t size) noexcept override;
    void SetTimebase(TimebaseFn timebase, void* user) noexcept override;
    void SetSprHandler(SprReadFn read, SprWriteFn write, void* user) noexcept override;
    void RequestStop() noexcept override;
    void Flush() noexcept override;
    void Precompile(const uint32_t* pcs, size_t count, bool highPriority = false) noexcept override;
    size_t DrainExecutedPcs(std::vector<uint32_t>& out) noexcept override;
    void WaitForPrecompile() noexcept override;
    bool IsPrecompiling() const noexcept override { return precompileActive_.load(std::memory_order_acquire); }
    CompileStats GetCompileStats() const noexcept override;
    bool DescribeHostCode(uintptr_t hostPc, CodeLocation& out) const noexcept override;
    bool DescribeHostMemory(uintptr_t hostAddr, GuestMemLocation& out) const noexcept override;
    size_t WalkGuestFrames(const State& state, uintptr_t hostSp, GuestFrame* out,
                           size_t maxFrames) const noexcept override;

    // C entry points (jit_abi.h): the C++ boundaries of compiled code.
    uint32_t LookupFromCode(Entry& e, State& s, uint32_t pc) noexcept;  // PoyoRtLookup
    uint32_t HookFromCode(Entry& e, State& s, uint32_t pc) noexcept;    // PoyoRtHook
    uint32_t LeafHookFallbackFromCode(Entry& e, State& s, uint32_t pc, uint32_t hookResult) noexcept;  // PoyoRtHookFallback
    void GqrWrite(State& s, uint32_t n) noexcept;  // PoyoRtGqrWrite (gqr.cpp)
    GqrStats GqrStatsSnapshot() const noexcept;

    bool native() const noexcept { return backend_ != nullptr; }
    EngineCounters counters() const noexcept;

private:
    struct HookEntry {
        HookFn fn = nullptr;
        void* user = nullptr;
        bool leaf = false;
        uint32_t leafStub = 0;  // optional direct leaf-hook trampoline offset in exec_ (0: use stubs_.hookStub)
    };
    struct Link {
        uint32_t region;
        uint32_t next;
        uint16_t pageLo;  // earliest code byte offset within this 4 KiB page [0, 4096)
        uint16_t pageHi;  // past-last code byte offset within this 4 KiB page (0, 4096]
    };
    enum class Mode : uint8_t { Ir, Native };
    // A Precompile thread's private compilation target (precompile.cpp).
    struct Snapshot;  // a private copy of a region's guest bytes (precompile.cpp)
    struct Worker {
        Worker() noexcept;
        ~Worker() noexcept;
        std::unique_ptr<ExecMemory> exec;
        backend::StubOffsets stubs;
        std::unique_ptr<Snapshot> snap;
        bool tried = false;  // exec creation attempted
    };

    RunResult Enter(State& s, uint32_t pc, bool call) noexcept;
    RunResult DriveNative(Entry& e, State& s, uint32_t pc) noexcept;
    // Runs regions in the IR interpreter from pc (original: first the RunOriginal region of the hooked pc). Returns
    // true with *result when the entry ends; false with *nativePc (and *nativeOriginal) when (native mode) the next
    // region has native code.
    bool IrLoop(Entry& e, State& s, uint32_t pc, bool original, RunResult* result, uint32_t* nativePc,
                bool* nativeOriginal) noexcept;
    // Enters the trampoline at region code (e already counts as running compiled code: DriveLookup).
    uint32_t EnterNative(Entry& e, State& s, uint32_t pc, uint32_t offset) noexcept;
    // DriveNative's lookup (no guest frame of e exists): the code offset for pc, or for its RunOriginal region when
    // `original`. When it returns region code, e counts as running compiled code from then on (in the same critical
    // section, so no reclaim can come between): the caller must enter the trampoline at it.
    uint32_t DriveLookup(Entry& e, State& s, uint32_t pc, bool original, HookEntry* hookOut = nullptr) noexcept;
    // Runs the hook at pc from C++ (no guest frame of e). False when no hook is registered there any more.
    bool CallHook(Entry& e, State& s, uint32_t pc, HookResult* result, const HookEntry* prefetched = nullptr) noexcept;

    bool StopRequested(const Entry& e) const noexcept {
        return stopEpoch_.load(std::memory_order_acquire) != e.epoch;
    }
    uint32_t ExitWith(Entry& e, State& s, Pending why, uint32_t pc) noexcept;

    // ---- under mutex_ (functions taking the lock may release it while they wait for other activations)
    // The code offset for pc: compiles on demand, stops, reclaims at this boundary when a flush or a full arena asks.
    uint32_t LookupLocked(std::unique_lock<std::mutex>& lock, Entry& e, State& s, uint32_t pc,
                          bool fromDrive = false) noexcept;
    // Emits (if leaf and supported) and publishes a hook's dispatch target, returning the published code offset.
    uint32_t PublishHookLocked(uint32_t canon, HookEntry& h) noexcept;
    // The code offset of the RunOriginal region of the hooked pc (State::pc = pc); LookupLocked's when the hook is
    // gone; the exit stub with Pending::RunIrOriginal when that region is an IR region.
    uint32_t OriginalLocked(std::unique_lock<std::mutex>& lock, Entry& e, State& s, uint32_t pc) noexcept;
    Region* FindOrBuildOriginalLocked(uint32_t pc, bool allowNative) noexcept;
    // Reclamation (jit_abi.h "Reclamation").
    void RegisterActivationLocked(Entry& e) noexcept;
    void UnregisterActivationLocked(Entry& e) noexcept;
    // e reached a C++ boundary from its compiled code: it no longer counts as running; waits out a reclaim.
    void LeaveCodeLocked(std::unique_lock<std::mutex>& lock, Entry& e) noexcept;
    // Lock-free hot-path leave / enter paired with AsymBarrierSlow() on ReclaimWorldLocked / GQR changes.
    bool ObserveReclaimingFast() const noexcept;
    void LeaveCodeFast(Entry& e) noexcept;
    bool TryEnterCodeFast(Entry& e, const State& s) noexcept;
    uint32_t FinishHookLocked(std::unique_lock<std::mutex>& lock, Entry& e, State& s, uint32_t pc,
                              HookResult result, bool syncGqr) noexcept;
    void PruneHookSnapsLocked() noexcept;
    uint32_t RunningCountLocked() const noexcept;
    static void AsymBarrierSlow() noexcept;
    // e goes (back) into compiled code. Only right after LeaveCodeLocked / WaitWorldLocked in the same critical section.
    void EnterCodeLocked(Entry& e) noexcept;
    void WaitWorldLocked(std::unique_lock<std::mutex>& lock) noexcept;
    // Resets the code and data arenas while activations may hold compiled frames: brings every activation to a C++
    // boundary, points their frames' host returns into region code at the stale-return stub, then ReclaimLocked.
    // The caller's own activation (if any) must not count as running.
    void ReclaimWorldLocked(std::unique_lock<std::mutex>& lock) noexcept;
    uint64_t RewriteFramesLocked(const Entry& a) noexcept;
    // Immutable open-addressed copy of hooks_ / hookFns_ for lock-free lookups in HookFromCode. Rebuilt on SetHook /
    // ClearHook under mutex_, published with release, and old snapshots pruned when active_ == 0.
    struct HookSnapshot {
        static constexpr uint32_t kEmpty = 0xFFFFFFFFu;
        struct Slot {
            uint32_t canon = kEmpty;
            HookEntry entry;
        };
        uint32_t mask = 0;
        std::vector<Slot> slots;
        bool Find(uint32_t canon, HookEntry* out) const noexcept {
            if (slots.empty()) return false;
            uint32_t i = ((canon >> 2) * 0x9E3779B1u) & mask;
            for (;;) {
                const uint32_t k = slots[i].canon;
                if (k == canon) {
                    *out = slots[i].entry;
                    return true;
                }
                if (k == kEmpty) return false;
                i = (i + 1u) & mask;
            }
        }
    };
    void SetHookImpl(uint32_t pc, HookFn fn, void* user, bool leaf) noexcept;
    HookEntry* FindHookLocked(uint32_t canon) noexcept;
    void PublishHooksLocked() noexcept;
    bool GqrFastMatches(const State& s) const noexcept;
    // The options of the engine's own compiles: the defaults plus the hook set (hooked pcs are never inlined;
    // frontend.h). Only for builds under mutex_.
    frontend::RegionOptions BaseRegionOptions() const noexcept {
        frontend::RegionOptions opt;
        opt.mapLowBranchesToMem1 = options_.mapLowBranchesToMem1;
        opt.pollLoops = options_.pollLoops;
        opt.idleExit = options_.idleExit;
        opt.fpUnavailable = options_.fpUnavailable;
        return opt;
    }
    frontend::RegionOptions CompileOptionsLocked() const noexcept;
    // Whether a hooked pc lies in the code ranges (a region compiled while it was not hooked may have inlined it).
    bool HookInRangesLocked(const std::vector<ir::CodeRange>& code) const noexcept;
    // The live region for pc, building one if needed. allowNative: compile natively when possible. Returns nullptr
    // only when a native compile ran out of arena (the caller decides between a flush and an IR region).
    Region* FindOrBuildLocked(uint32_t pc, bool allowNative, bool recordHot = true) noexcept;
    // original: build the RunOriginal region of the hooked pc (registered in originals_, never persisted).
    Region* CompileNativeLocked(uint32_t pc, bool* exhausted, bool original = false) noexcept;
    Region* BuildIrLocked(uint32_t pc, bool original = false) noexcept;
    uint32_t NewRegionLocked() noexcept;
    void RegisterLocked(uint32_t id, const std::vector<ir::CodeRange>& code) noexcept;
    void PublishLocked(uint32_t canon, uint32_t offset) noexcept;
    void UnpublishLocked(uint32_t canon, uint32_t offset) noexcept;
    uint32_t GetOrAllocLinkSlotLocked(uint32_t canon) noexcept;
    static uint32_t LinkSlotCallback(void* user, uint32_t canon) noexcept;
    void KillLocked(uint32_t id, bool park = false) noexcept;
    void KillAllLocked() noexcept;
    void ParkLocked(Region& r) noexcept;
    Region* ReviveLocked(uint32_t pc) noexcept;
    Region* ParkReviveOrStagedLocked(uint32_t pc, bool* exhausted) noexcept;
    void ClearStagedLocked() noexcept;
    void ClearParkedLocked() noexcept;
    void DropParkedByGqrLocked(uint8_t bit) noexcept;
    void DropParkedBySdaLocked(uint8_t bit) noexcept;
    // Kills the regions overlapping the guest range. Returns whether it killed `current` (kNil: none tracked) or,
    // when current is kNil, whether it killed any. When `onlyIfChanged` is true, regions whose guest bytes in
    // `ranges` still match `codeHash` are kept (used by guest icbi/dcbst/dcbf).
    bool InvalidateLocked(uint32_t address, uint32_t size, uint32_t current, bool onlyIfChanged = false) noexcept;
    void FreeRetiredLocked() noexcept;
    void ReclaimLocked() noexcept;

    // ---- GQR specialization (gqr.cpp, gqr.h)
    // Under mutex_, while the caller has inCode == false (right before EnterCodeLocked / FindOrBuildLocked, and after
    // any WaitWorldLocked / ReclaimWorldLocked): checks State's GQRs against the assumptions; a difference drops the
    // regions that relied on the old value before any of them runs.
    void GqrSyncLocked(const State& s) noexcept;
    void GqrChangedLocked(uint32_t n, uint32_t value, bool otherRunning, bool callerInCode) noexcept;
    void GqrPublishLocked(uint32_t n) noexcept;  // the GQR table entry from gqr_
    void SdaChangedLocked(uint32_t k, uint32_t value, bool otherRunning, bool callerInCode) noexcept;
    void SdaPublishLocked(uint32_t k) noexcept;  // the SDA table entry from gqr_
    // What a compile may assume now (nothing in IR mode).
    ir::GqrAssumption GqrAssumptionLocked() const noexcept;
    // Whether code compiled under (mask, values) may run now; installing it registers the dependency.
    bool GqrHoldsLocked(uint8_t mask, const uint32_t* values) const noexcept;
    void GqrDependLocked(Region& r, uint8_t mask) noexcept;
    ir::SdaAssumption SdaAssumptionLocked() const noexcept;
    bool SdaHoldsLocked(uint8_t mask, const uint32_t* values) const noexcept;
    void SdaDependLocked(Region& r, uint8_t mask) noexcept;
    backend::RuntimeSymbols MakeRuntimeSymbols() const noexcept;

    // ---- ahead-of-time precompilation (precompile.cpp)
    // Installs a staged region whose guest code still matches memory. Null when the pc already has code or a hook,
    // the words changed, or (with *full) the arena is full.
    Region* InstallLocked(const RegionRecord& rec, bool* full) noexcept;
    // Builds a staged record of a region compiled at `code` (in scratch `exec` with validity byte `validity`) from `f`
    // and `shape`; false when the ranges are empty or wrap.
    bool MakeRecord(const ir::Function& f, backend::CompiledCode&& code, const ExecMemory& exec, uint32_t validity,
                    frontend::RegionShape&& shape, RegionRecord& out) noexcept;
    void StartWorkersLocked() noexcept;  // under poolMu_
    void WorkerLoop(Worker* w) noexcept;
    void PrecompileOne(Worker& w, uint32_t pc) noexcept;
    bool EnsureWorkerExec(Worker& w) noexcept;
    // 1: compiled into `out`; 0: pc already has code / a hook; -1: failed (words changed ...).
    int CompileToRecord(Worker& w, uint32_t pc, RegionRecord& out) noexcept;
    // Under mutex_: false when the pc has code or a hook; else discovers & snapshots.
    bool SnapshotLocked(uint32_t pc, const frontend::RegionOptions& opt, frontend::RegionShape& shape,
                        Snapshot& snap, bool* present) noexcept;
    void StopWorkers() noexcept;

    // ---- Bus hooks (user = Entry* or Runtime*)
    static void SlowStoreEntry(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept;
    static void SlowStoreRuntime(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept;
    static void InvalidateEntry(void* user, uint32_t address, uint32_t size) noexcept;
    static void InvalidateRuntime(void* user, uint32_t address, uint32_t size) noexcept;
    static uint64_t TimebaseEntry(void* user) noexcept;
    // An MMIO store (layout.h kMmioOffset): to the embedder's handler, never to memory.
    void MmioStore(uint32_t address, const uint8_t* bytes, uint32_t size) const noexcept;
    static uint64_t TimebaseRuntime(void* user) noexcept;
    static bool SprReadEntry(void* user, uint32_t spr, uint32_t* value) noexcept;
    static bool SprReadRuntime(void* user, uint32_t spr, uint32_t* value) noexcept;
    static void SprWriteEntry(void* user, uint32_t spr, uint32_t value) noexcept;
    static void SprWriteRuntime(void* user, uint32_t spr, uint32_t value) noexcept;
    static void DmaWriteEntry(void* user, uint32_t address, uint32_t size) noexcept;
    static void DmaWriteRuntime(void* user, uint32_t address, uint32_t size) noexcept;
    void NotifyDmaWrite(uint32_t address, uint32_t size) const noexcept;
    bool SlowStore(Entry* e, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept;
    // The write-gather pipe (engine.h StoreHandler, jit_abi.h): a store to the pipe address joins e's buffer (draining
    // it first when the bytes do not fit); PipeDrain hands the pending bytes to the store handler as one run. Every
    // call into the embedder and every return from Run / Call drains first (the ordering rule in engine.h).
    void PipeAppend(Entry& e, const uint8_t* bytes, uint32_t size) noexcept;
    void PipeDrain(Entry& e) noexcept;
    // The pipe slots of an activation's State: its own buffer, or (no pipe) a cursor above the limit.
    void PipeBegin(Entry& e) const noexcept;
    uint64_t ReadTimebase() const noexcept;
    Bus MakeBus(void* user, bool entry) const noexcept;

    EngineOptions options_;
    std::unique_ptr<GuestMemory> memory_;
    std::unique_ptr<ExecMemory> exec_;
    std::unique_ptr<backend::Backend> backend_;
    backend::StubOffsets stubs_;
    uint32_t (*trampoline_)(State*, uint8_t*, uint32_t) = nullptr;
    Bus bus_;  // runtime-level bus (frontend reads; embedder-independent)

    std::mutex callbackMu_;  // serializes SetStoreHandler / SetTimebase writers for their seqlocks
    std::atomic<uint32_t> timebaseSeq_{0};
    std::atomic<TimebaseFn> timebaseFn_{nullptr};
    std::atomic<void*> timebaseUser_{nullptr};
    std::atomic<SprReadFn> sprReadFn_{nullptr};
    std::atomic<SprWriteFn> sprWriteFn_{nullptr};
    std::atomic<void*> sprUser_{nullptr};
    std::atomic<uint32_t> storeSeq_{0};
    std::atomic<StoreHandler> storeFn_{nullptr};
    std::atomic<void*> storeUser_{nullptr};
    std::atomic<uint32_t> dmaWriteSeq_{0};
    std::atomic<DmaWriteHandler> dmaWriteFn_{nullptr};
    std::atomic<void*> dmaWriteUser_{nullptr};
    uint32_t pipe_ = 0;  // EngineOptions::gatherPipeAddress (0: no pipe), validated by Init

    static uint64_t MonoNowNs() noexcept {
        return static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    }
    std::unique_lock<std::mutex> LockForeground() const noexcept {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (lock.owns_lock()) [[likely]] return lock;
        fgWaiters_.fetch_add(1, std::memory_order_acq_rel);
        lock.lock();
        fgWaiters_.fetch_sub(1, std::memory_order_release);
        // A background worker held mutex_ during a foreground burst: step aside briefly so the foreground lookup or
        // store completes uncontended without stretching precompile queues into active gameplay.
        bgBackoffUntilNs_.store(MonoNowNs() + 150'000ull, std::memory_order_release);
        return lock;
    }
    std::unique_lock<std::mutex> LockBackground() const noexcept {
        for (;;) {
            const uint64_t until = bgBackoffUntilNs_.load(std::memory_order_acquire);
            if (until != 0) {
                const uint64_t now = MonoNowNs();
                if (now < until) {
#if defined(_WIN32)
                    // Windows sleep_for quantizes up to the 1-15.6 ms timer tick; yield instead of stalling 100x longer.
                    std::this_thread::yield();
#else
                    std::this_thread::sleep_for(std::chrono::nanoseconds(std::min<uint64_t>(until - now, 150'000ull)));
#endif
                    continue;
                }
                bgBackoffUntilNs_.store(0, std::memory_order_relaxed);
            }
            while (fgWaiters_.load(std::memory_order_acquire) != 0) std::this_thread::yield();
            std::unique_lock<std::mutex> lock(mutex_);
            if (fgWaiters_.load(std::memory_order_acquire) == 0) return lock;
            lock.unlock();
            std::this_thread::yield();
        }
    }

    // Lightweight inline spinlock for the activation list (held for ~4 pointer writes; contended only on world-stop
    // or multi-threaded Enter/AbandonState). Avoids libc pthread_mutex PLT calls on every HLE -> guest Call.
    class SpinLock {
    public:
        void lock() noexcept {
            if (flag_.exchange(1u, std::memory_order_acquire) == 0u) [[likely]] return;
            LockSlow();
        }
        void unlock() noexcept { flag_.store(0u, std::memory_order_release); }

    private:
        void LockSlow() noexcept {
            for (uint32_t spins = 0;; ++spins) {
                while (flag_.load(std::memory_order_relaxed) != 0u) {
                    if (spins < 64u) {
#if defined(__x86_64__) || defined(_M_X64)
                        __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
                        asm volatile("yield" ::: "memory");
#endif
                        ++spins;
                    } else {
                        std::this_thread::yield();
                    }
                }
                if (flag_.exchange(1u, std::memory_order_acquire) == 0u) return;
            }
        }
        std::atomic<uint32_t> flag_{0u};
    };

    void UpdateCleanupPendingLocked() noexcept {
        cleanupPending_.store(reclaimPending_ || !retired_.empty() || hookSnaps_.size() > 1,
                              std::memory_order_seq_cst);
    }
    void UpdatePrecompileActiveLocked() noexcept {
        precompileActive_.store(!hotJobs_.empty() || !jobs_.empty() || busy_ != 0, std::memory_order_release);
    }

    mutable std::mutex mutex_;
    mutable std::atomic<uint32_t> fgWaiters_{0};  // foreground threads waiting on mutex_; background workers yield
    mutable std::atomic<uint64_t> bgBackoffUntilNs_{0};  // brief quiet window after foreground/background contention
    mutable SpinLock activeMu_;  // leaf lock guarding activations_ (lock order: mutex_ -> activeMu_)
    std::vector<std::unique_ptr<Region>> regions_;
    std::vector<uint32_t> freeIds_;
    std::vector<uint32_t> retired_;  // dead IR regions, freed at a safe point
    FlatMap pcMap_;
    FlatMap hooks_;
    std::vector<HookEntry> hookFns_;
    std::vector<uint32_t> hookPcs_;  // the keys of hooks_, sorted (HookInRangesLocked, Precompile snapshots)
    std::shared_ptr<const std::vector<uint32_t>> hookPcsSnap_;  // copy-free snapshot for Precompile workers
    std::vector<std::unique_ptr<HookSnapshot>> hookSnaps_;
    std::atomic<const HookSnapshot*> hookSnap_{nullptr};
    FlatMap originals_;
    FlatMap linkSlots_;  // canonical guest pc -> data-arena offset of uint64_t host target pointer
    FlatMap parkedMap_;  // canonical guest pc -> index into parkedBuckets_ (at most 2 versions per pc)
    struct ParkedBucket {
        std::vector<ParkedRegion> entries;
    };
    std::vector<ParkedBucket> parkedBuckets_;
    // Precompiled portable records staged in RAM until first execution so only executed functions enter the
    // executable arena, packed contiguously in execution order (callers adjacent to callees).
    FlatMap stagedMap_;
    std::vector<std::unique_ptr<RegionRecord>> staged_;
    std::vector<uint32_t> executedPcs_;  // guest PCs newly entering native execution (drained by DrainExecutedPcs)
    Entry* activations_ = nullptr;
    std::atomic<bool> reclaiming_{false};
    std::condition_variable worldCv_;  // with mutex_: inCode / reclaiming_ changes
    std::vector<uint32_t> pageHead_;
    std::vector<Link> links_;
    uint32_t freeLink_ = kNil;
    bool arenaFull_ = false;      // native compiles wait for the next reclaim
    bool reclaimPending_ = false; // reset the arenas at the next safe point
    std::atomic<bool> cleanupPending_{false};    // reclaimPending_ || !retired_.empty() || hookSnaps_.size() > 1
    std::atomic<bool> precompileActive_{false};  // !hotJobs_.empty() || !jobs_.empty() || busy_ != 0
    EngineCounters counters_;
    GqrTracker gqr_;
    // Atomic mirror of gqr_ (seqlock-guarded by gqrSeq_) for lock-free GQR / SDA checks on HookFromCode return.
    std::atomic<uint32_t> gqrSeq_{0};
    std::atomic<uint8_t> gqrKnown_{0};
    std::atomic<uint8_t> gqrDynamic_{0};
    std::atomic<uint32_t> gqrValue_[8]{};
    std::atomic<uint8_t> sdaKnown_{0};
    std::atomic<uint8_t> sdaDynamic_{0};
    std::atomic<uint32_t> sdaValue_[2]{};

    std::mutex poolMu_;
    std::condition_variable poolWake_, poolIdle_;
    std::deque<uint32_t> hotJobs_;  // FIFO priority lane (hot-PC profiles, truncated continuations)
    std::deque<uint32_t> jobs_;     // background speculative lane (drained only after hotJobs_ is empty)
    FlatMap truncatedFollowed_;     // canonical pcs already enqueued by precompileTruncatedExits (guarded by poolMu_)
    uint32_t busy_ = 0;
    bool poolStop_ = false;
    std::vector<std::unique_ptr<Worker>> workerState_;
    std::vector<std::thread> workers_;

    std::atomic<uint32_t> stopEpoch_{0};
    std::atomic<uint32_t> active_{0};  // Run / Call activations on all threads (nested ones included)

    // Lock-free, crash-safe host-PC -> stub/region symbol slabs (populated under mutex_, read without locks).
    struct CodeSpanEntry {
        uint32_t offset = 0;
        uint32_t size = 0;
        uint32_t entryPc = 0;
        CodeKind kind = CodeKind::None;
        const char* name = nullptr;
    };
    struct AtomicCodeSpan {
        std::atomic<uint64_t> offSize{0};  // low 32 = offset, high 32 = size
        std::atomic<uint64_t> meta{0};     // low 32 = entryPc, high 32 = CodeKind
    };
    static constexpr uint32_t kMaxCodeSpans = 131072;
    static constexpr uint32_t kMaxLeafSpans = 512;
    uintptr_t codeBaseAddr_ = 0;
    uint64_t codeCapacityBytes_ = 0;
    uintptr_t memBaseAddr_ = 0;
    uint32_t dataResetOffset_ = 0;
    uint32_t leafArenaBegin_ = 0;
    uint32_t leafArenaEnd_ = 0;
    uint32_t leafArenaCursor_ = 0;
    CodeSpanEntry stubSpans_[32]{};
    uint32_t stubSpanCount_ = 0;
    std::unique_ptr<AtomicCodeSpan[]> hotSpans_;
    std::unique_ptr<AtomicCodeSpan[]> coldSpans_;
    std::unique_ptr<AtomicCodeSpan[]> leafSpans_;
    std::atomic<uint32_t> spanGen_{0};  // seqlock: odd during reclaim reset, even when readable
    std::atomic<uint32_t> hotSpanCount_{0};
    std::atomic<uint32_t> coldSpanCount_{0};
    std::atomic<uint32_t> leafSpanCount_{0};
    void RecordCodeSpanLocked(uint32_t offset, uint32_t size, uint32_t entryPc, CodeKind kind,
                              bool cold = false) noexcept;
    void RecordStubSpans(const backend::Backend* backend) noexcept;

    // Host stack-unwinding registration for the JIT code arena (registered once in Init, deregistered in ~Runtime).
    struct UnwindState;
    std::unique_ptr<UnwindState> unwind_;
    void RegisterHostUnwind() noexcept;
    void UnregisterHostUnwind() noexcept;
};

// Optional Linux /tmp/perf-<pid>.map emission (gated on POYO_PERF_MAP=1; no-op elsewhere).
void PerfMapAdd(const void* code, size_t size, const char* prefix, uint32_t pc = 0) noexcept;
void PerfMapEmitStubs(const ExecMemory& exec, const backend::StubOffsets& stubs,
                      const backend::Backend* backend = nullptr) noexcept;

}  // namespace poyo::rt
