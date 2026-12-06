// Poyo runtime: ahead-of-time background compilation (Precompile workers).
//
// Threads. Precompile queues pcs for worker threads (EngineOptions::compileThreads). A worker compiles into its own
// scratch ExecMemory (same stubs, so the same stub offsets and constants), without the engine lock; the result is
// staged in RAM until first execution, then installed under the lock into the engine's arena: verify the 128-bit guest
// code hash against memory, allocate, copy, relocate, publish, register.
//
// Validation. A staged record carries a 128-bit hash of the guest words its code was compiled from (DiscoverRegion's),
// and is dropped if guest memory changes before install. Workers never read guest memory without the engine lock
// (slow-path guest stores write it under the lock): under the lock they discover the region and copy its span of guest
// bytes into a private snapshot, then build from the snapshot's bus.
#include "runtime/runtime.h"

#include "base/base.h"
#include "ir/passes.h"
#include "ir/pipeline.h"
#include "ir/regalloc.h"
#include "ir/verify.h"
#include "mem/guest_map.h"
#include "mem/layout.h"
#include "runtime/jit_abi.h"
#include "runtime/portable.h"

#include <algorithm>
#include <iterator>
#include <cstddef>
#if defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace poyo::rt {
namespace {

uint32_t AvailableHardwareThreads() noexcept {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (::sched_getaffinity(0, sizeof set, &set) == 0) {
        const int n = CPU_COUNT(&set);
        if (n > 0) return static_cast<uint32_t>(n);
    }
#elif defined(_WIN32)
    DWORD_PTR procMask = 0, sysMask = 0;
    if (::GetProcessAffinityMask(::GetCurrentProcess(), &procMask, &sysMask) && procMask != 0) {
        uint32_t n = 0;
        for (DWORD_PTR m = procMask; m != 0; m &= m - 1) ++n;
        if (n > 0) return n;
    }
#endif
    const uint32_t hw = std::thread::hardware_concurrency();
    return hw > 0 ? hw : 1u;
}

void LowerWorkerPriority() noexcept {
#if defined(__linux__)
    (void)::setpriority(PRIO_PROCESS, 0, 10);
#elif defined(_WIN32)
    (void)::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
}

// Each worker compiles one region at a time into a small reusable scratch arena and passes the engine arena's full
// capacity through RegionEnv::targetArenaCapacity (so AArch64 picks identical branch forms without allocating 256 MiB
// per worker). The scratch arena is reset before every compile, so only the stubs plus one region's pages are touched.
constexpr uint64_t kScratchCode = 4ull << 20;
constexpr uint64_t kScratchData = 256ull << 10;

bool SameStubs(const backend::StubOffsets& a, const backend::StubOffsets& b) noexcept {
    return a.compileStub == b.compileStub && a.exitStub == b.exitStub && a.sentinelStub == b.sentinelStub &&
           a.hookStub == b.hookStub && a.hookMismatch == b.hookMismatch && a.hookGo == b.hookGo &&
           a.leafHookFallback == b.leafHookFallback && a.staleReturnStub == b.staleReturnStub &&
           a.trampoline == b.trampoline && a.end == b.end && a.constData == b.constData && a.dataEnd == b.dataEnd &&
           a.gqrTable == b.gqrTable && a.sdaTable == b.sdaTable &&
           std::equal(std::begin(a.helpers), std::end(a.helpers), std::begin(b.helpers));
}

// A worker's view of the hook set: the canonical hooked pcs copied under the engine lock with its snapshot, so its
// discovery (under the lock) and its build (outside it) see the same boundaries (frontend.h "Hook boundaries").
// InstallLocked checks the record against the hooks of the moment again.
bool InSortedHooks(void* user, uint32_t pc) {
    const auto& hooks = *static_cast<const std::vector<uint32_t>*>(user);
    return std::binary_search(hooks.begin(), hooks.end(), guest::Canonical(pc) & ~3u);
}
frontend::RegionOptions WithHooks(frontend::RegionOptions o, const std::vector<uint32_t>& hooks) noexcept {
    if (!hooks.empty()) {
        o.isHooked = &InSortedHooks;
        o.hookUser = const_cast<std::vector<uint32_t>*>(&hooks);
    }
    return o;
}

bool SameRanges(const std::vector<ir::CodeRange>& a, const std::vector<ir::CodeRange>& b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].start != b[i].start || a[i].end != b[i].end) return false;
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Portable record staging & installation

Region* Runtime::InstallLocked(const RegionRecord& rec, bool* full) noexcept {
    *full = false;
    const uint32_t canon = guest::Canonical(rec.entryPc);
    if (pcMap_.Find(canon) != FlatMap::kNone || FindHookLocked(canon)) return nullptr;
    if (arenaFull_) {
        *full = true;
        return nullptr;
    }
    if (!RecordMatches(bus_, rec) || !GqrHoldsLocked(rec.gqrMask, rec.gqrAssumed) ||
        !SdaHoldsLocked(rec.sdaMask, rec.sdaAssumed))
        return nullptr;
    if (HookInRangesLocked(rec.code)) return nullptr;  // it may have inlined a call to a pc hooked since (frontend.h)
    const uint32_t validity = exec_->AllocData(1, 1);
    if (validity == ExecMemory::kNoSpace) {
        *full = true;
        return nullptr;
    }
    __atomic_store_n(exec_->Data(validity), uint8_t{1}, __ATOMIC_RELEASE);
    Placement at;
    at.exec = exec_.get();
    at.stubs = stubs_;
    at.validity = validity;
    at.linkSlot = &LinkSlotCallback;
    at.linkSlotUser = this;
    uint32_t offset = 0;
    uint32_t coldOffset = 0;
    if (!Place(rec.native, at, &offset, full, nullptr, &coldOffset)) return nullptr;
    const uint32_t id = NewRegionLocked();
    Region& r = *regions_[id];
    r.entryPc = rec.entryPc;
    r.canon = canon;
    r.codeOffset = offset;
    r.validity = validity;
    r.unspecGqrMask = rec.unspecGqrMask;
    r.unspecSdaMask = rec.unspecSdaMask;
    GqrDependLocked(r, rec.gqrMask);
    SdaDependLocked(r, rec.sdaMask);
    RegisterLocked(id, rec.code);
    RecordCodeSpanLocked(offset, static_cast<uint32_t>(rec.native.bytes.size()), rec.entryPc, CodeKind::Region, false);
    if (!rec.native.coldBytes.empty())
        RecordCodeSpanLocked(coldOffset, static_cast<uint32_t>(rec.native.coldBytes.size()), rec.entryPc,
                             CodeKind::RegionCold, true);
    PerfMapAdd(exec_->Executable(offset), rec.native.bytes.size(), "poyo", rec.entryPc);
    if (!rec.native.coldBytes.empty())
        PerfMapAdd(exec_->Executable(coldOffset), rec.native.coldBytes.size(), "poyo_cold", rec.entryPc);
    return &r;
}

bool Runtime::MakeRecord(const ir::Function& f, backend::CompiledCode&& code, const ExecMemory& exec,
                         uint32_t validity, frontend::RegionShape&& shape, RegionRecord& out) noexcept {
    if (!SameRanges(shape.code, f.code) || shape.code.empty() || code.size == 0) return false;
    for (const ir::CodeRange& c : shape.code)
        if (c.end <= c.start) return false;  // wraps the address space
    const uint8_t* hotSrc = exec.Executable(code.offset);
    out.native.bytes.assign(hotSrc, hotSrc + code.size);
    if (code.coldSize > 0) {
        const uint8_t* coldSrc = exec.Executable(code.coldOffset);
        out.native.coldBytes.assign(coldSrc, coldSrc + code.coldSize);
    } else {
        out.native.coldBytes.clear();
    }
    out.native.relocs = std::move(code.relocs);
    out.native.scratchValidity = validity;
    out.entryPc = f.entryPc;
    out.gqrMask = f.gqrMask;
    for (uint32_t n = 0; n < 8; ++n) out.gqrAssumed[n] = (f.gqrMask >> n) & 1u ? f.gqrAssumed[n] : 0u;
    out.sdaMask = f.sdaMask;
    for (uint32_t k = 0; k < 2; ++k) out.sdaAssumed[k] = (f.sdaMask >> k) & 1u ? f.sdaAssumed[k] : 0u;
    out.code = std::move(shape.code);
    const Hash128 h = HashHostWords128(shape.words);
    out.codeHash = h.h1;
    out.codeHash2 = h.h2;
    return true;
}

CompileStats Runtime::GetCompileStats() const noexcept {
    CompileStats s;
    auto lock = LockForeground();
    s.compiled = counters_.nativeRegions;
    s.precompiled = counters_.precompiled;
    s.precompileSkipped = counters_.precompileSkipped;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// Precompile workers

void Runtime::Precompile(const uint32_t* pcs, size_t count, bool highPriority) noexcept {
    if (count == 0) return;
    std::lock_guard<std::mutex> lock(poolMu_);
    if (poolStop_) return;
    // Two-lane scheduling:
    //  - `hotJobs_`: explicit high-priority batches (executed-PC profiles). Small batches (<= 1024, e.g. a newly-linked
    //    menu/fighter/stage module or a giant module's init prefix) preempt to the front (preserving order) so they are
    //    ready before the imminent scene frame, while giant monolith backlogs append FIFO.
    //  - `jobs_` (cold lane, drained only after `hotJobs_` empties): small batches (<= 2048) preempt large backlogs.
    constexpr size_t kHotPreemptMax = 1024;
    constexpr size_t kPreemptMax = 2048;
    if (highPriority) {
        if (count <= kHotPreemptMax) {
            for (size_t i = count; i-- > 0;)
                if (!(pcs[i] & 3u) && guest::IsFetchable(pcs[i])) hotJobs_.push_front(pcs[i]);
        } else {
            for (size_t i = 0; i < count; ++i)
                if (!(pcs[i] & 3u) && guest::IsFetchable(pcs[i])) hotJobs_.push_back(pcs[i]);
        }
    } else if (count <= kPreemptMax) {
        for (size_t i = count; i-- > 0;)
            if (!(pcs[i] & 3u) && guest::IsFetchable(pcs[i])) jobs_.push_front(pcs[i]);
    } else {
        for (size_t i = 0; i < count; ++i)
            if (!(pcs[i] & 3u) && guest::IsFetchable(pcs[i])) jobs_.push_back(pcs[i]);
    }
    UpdatePrecompileActiveLocked();
    StartWorkersLocked();
    poolWake_.notify_all();
}

size_t Runtime::DrainExecutedPcs(std::vector<uint32_t>& out) noexcept {
    auto lock = LockForeground();
    const size_t n = executedPcs_.size();
    if (n != 0) {
        out.insert(out.end(), executedPcs_.begin(), executedPcs_.end());
        executedPcs_.clear();
    }
    return n;
}

void Runtime::WaitForPrecompile() noexcept {
    std::unique_lock<std::mutex> lock(poolMu_);
    poolIdle_.wait(lock, [&] { return (hotJobs_.empty() && jobs_.empty() && busy_ == 0) || workers_.empty(); });
}

void Runtime::StartWorkersLocked() noexcept {
    if (!workers_.empty()) return;
    uint32_t n = options_.compileThreads;
    if (n == 0) {
        // Keep background compilation conservative so it never starves the game, GPU, or audio threads on 2C4T / 4C
        // laptops and Windows (1 thread on <=7 logical threads, scaling gently at avail/4 up to 4 on 16+ threads so
        // cold Run 1 queues finish before gameplay begins). Callers can override via EngineOptions::compileThreads.
        const uint32_t avail = AvailableHardwareThreads();
        n = std::clamp(avail / 4u, 1u, 4u);
    }
    n = std::min<uint32_t>(n, 16);
    for (uint32_t i = 0; i < n; ++i) workerState_.push_back(std::make_unique<Worker>());
    for (uint32_t i = 0; i < n; ++i) {
        Worker* w = workerState_[i].get();
        workers_.emplace_back([this, w] { WorkerLoop(w); });
    }
}

void Runtime::StopWorkers() noexcept {
    {
        std::lock_guard<std::mutex> lock(poolMu_);
        poolStop_ = true;
        hotJobs_.clear();
        jobs_.clear();
        truncatedFollowed_.Clear();
    }
    poolWake_.notify_all();
    for (std::thread& t : workers_) t.join();
    std::lock_guard<std::mutex> lock(poolMu_);
    workers_.clear();
    workerState_.clear();
    UpdatePrecompileActiveLocked();
    poolIdle_.notify_all();
}

void Runtime::WorkerLoop(Worker* w) noexcept {
    LowerWorkerPriority();
    std::unique_lock<std::mutex> lock(poolMu_);
    for (;;) {
        poolWake_.wait(lock, [&] { return poolStop_ || !hotJobs_.empty() || !jobs_.empty(); });
        if (poolStop_) break;
        uint32_t pc = 0;
        if (!hotJobs_.empty()) {
            pc = hotJobs_.front();
            hotJobs_.pop_front();
        } else {
            pc = jobs_.front();
            jobs_.pop_front();
        }
        ++busy_;
        lock.unlock();
        PrecompileOne(*w, pc);
        lock.lock();
        --busy_;
        if (hotJobs_.empty() && jobs_.empty() && busy_ == 0) {
            UpdatePrecompileActiveLocked();
            poolIdle_.notify_all();
        }
    }
}

struct Runtime::Snapshot {
    struct CalleePrefix {
        uint32_t pc = 0;
        uint32_t count = 0;
        uint32_t words[16] = {};
    };
    std::vector<uint8_t> bytes;
    Bus bus;
    uint32_t from = 0;
    uint32_t to = 0;
    std::shared_ptr<const std::vector<uint32_t>> hooks;  // canonical hooked pcs, sorted (WithHooks)
    std::vector<CalleePrefix> callees;  // 16-word prefixes of direct branch/call targets outside [from, to)
    std::vector<uint32_t> tmpTargets;   // reusable scratch for CalleePrefix collection

    static bool ReadWord(void* u, uint32_t addr, uint32_t* outWord) noexcept {
        const auto& s = *static_cast<const Snapshot*>(u);
        if (addr >= s.from && s.to - s.from >= 4u && addr <= s.to - 4u) {
            *outWord = BusRead32(s.bus, addr);
            return true;
        }
        if (s.callees.empty() || (addr & 3u) != 0) return false;
        auto it = std::upper_bound(s.callees.begin(), s.callees.end(), addr,
                                   [](uint32_t a, const CalleePrefix& c) { return a < c.pc; });
        if (it == s.callees.begin()) return false;
        --it;
        const uint32_t idx = (addr - it->pc) >> 2;
        if (idx < it->count) {
            *outWord = it->words[idx];
            return true;
        }
        return false;
    }
};

Runtime::Worker::Worker() noexcept : snap(std::make_unique<Snapshot>()) {}
Runtime::Worker::~Worker() noexcept = default;

bool Runtime::SnapshotLocked(uint32_t pc, const frontend::RegionOptions& opt, frontend::RegionShape& shape,
                             Snapshot& snap, bool* present) noexcept {
    const uint32_t canon = guest::Canonical(pc);
    if (FindHookLocked(canon) != nullptr || pcMap_.Find(canon) != FlatMap::kNone) {
        *present = true;
        return false;
    }
    const uint32_t sidx = stagedMap_.Find(canon);
    if (sidx != FlatMap::kNone) {
        if (staged_[sidx] && RecordMatches(bus_, *staged_[sidx])) {
            *present = true;
            return false;
        }
        // Stale staged record (e.g. .rel reloaded or Gecko C2 patched it): drop it and re-precompile fresh code.
        staged_[sidx].reset();
        stagedMap_.Erase(canon);
    }
    *present = false;
    if (!hookPcsSnap_) hookPcsSnap_ = std::make_shared<std::vector<uint32_t>>(hookPcs_);
    snap.hooks = hookPcsSnap_;
    if (!frontend::DiscoverRegion(bus_, pc, WithHooks(opt, *snap.hooks), shape) || shape.code.empty()) return false;
    // The span of the decoded words with a margin, in one window-contiguous piece (else: no snapshot).
    constexpr uint32_t kMargin = 256;
    constexpr uint32_t kMaxSpan = 16u << 20;
    const uint32_t lo = shape.code.front().start, hi = shape.code.back().end;
    if (hi <= lo || hi - lo > kMaxSpan) return false;
    const uint32_t from = (lo & layout::kWindowMask) >= kMargin ? lo - kMargin : lo;
    const uint32_t to = (hi & layout::kWindowMask) <= layout::kWindowMask - kMargin ? hi + kMargin : hi;
    if (to <= from || ((to - 1) & layout::kWindowMask) < (from & layout::kWindowMask)) return false;
    snap.from = from;
    snap.to = to;
    snap.bytes.resize(to - from);
    memory_->Read(from, snap.bytes.data(), to - from);
    snap.bus = Bus{};
    // BusRead32(bus, a) reads base + (a & mask): place `from` at the start of the copy.
    snap.bus.base = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(snap.bytes.data()) -
                                               (from & layout::kWindowMask));
    // Capture 16-word prefixes of direct branch/call targets outside [from, to) so EliminateDeadCallStores works
    // identically in worker compiles as in on-demand compiles.
    snap.callees.clear();
    {
        auto& targets = snap.tmpTargets;
        targets.clear();
        size_t wi = 0;
        for (const ir::CodeRange& cr : shape.code) {
            for (uint32_t a = cr.start; a != cr.end && wi < shape.words.size(); a += 4u, ++wi) {
                const uint32_t w = shape.words[wi];
                const uint32_t op = w >> 26;
                uint32_t target = 0;
                if (op == 18u) {
                    int32_t li = static_cast<int32_t>(w & 0x03FFFFFCu);
                    if (li & 0x02000000) li |= ~0x03FFFFFF;
                    target = (w & 2u) ? static_cast<uint32_t>(li) : (a + static_cast<uint32_t>(li));
                } else if (op == 16u) {
                    const int32_t bd = static_cast<int32_t>(static_cast<int16_t>(w & 0xFFFCu));
                    target = (w & 2u) ? static_cast<uint32_t>(bd) : (a + static_cast<uint32_t>(bd));
                } else {
                    continue;
                }
                if (target >= from && to - from >= 64u && target <= to - 64u) continue;
                if (!guest::IsRam(target) || InSortedHooks(const_cast<std::vector<uint32_t>*>(snap.hooks.get()), target))
                    continue;
                targets.push_back(target);
            }
        }
        if (!targets.empty()) {
            std::sort(targets.begin(), targets.end());
            targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
            snap.callees.reserve(targets.size());
            for (uint32_t t : targets) {
                Snapshot::CalleePrefix cp;
                cp.pc = t;
                for (uint32_t k = 0; k < 16u; ++k) {
                    const uint32_t addr = t + k * 4u;
                    if (!guest::IsRam(addr)) break;
                    cp.words[k] = BusRead32(bus_, addr);
                    cp.count = k + 1u;
                }
                if (cp.count > 0) snap.callees.push_back(cp);
            }
        }
    }
    return true;
}

// A worker's build options: its discovery's inlining decisions (RegionShape::inlinedCalls, made under the lock on
// real memory), so the build from the snapshot, which holds the region's words only, probes no other callee.
static frontend::RegionOptions BuildOptions(frontend::RegionOptions o, const frontend::RegionShape& shape) noexcept {
    o.inlineSites = &shape.inlinedCalls;
    return o;
}

int Runtime::CompileToRecord(Worker& w, uint32_t pc, RegionRecord& out) noexcept {
    frontend::RegionOptions opt = BaseRegionOptions();
    const ir::TargetRegs& target = backend_->Target();
    std::string error;
    Snapshot& snap = *w.snap;
    for (bool first = true;; first = false) {
        frontend::RegionShape shape;
        ir::GqrAssumption assume;
        ir::SdaAssumption sdaAssume;
        {
            auto lock = LockBackground();
            bool present = false;
            if (!SnapshotLocked(pc, opt, shape, snap, &present)) return present ? 0 : -1;
            assume = GqrAssumptionLocked();  // InstallLocked rejects the record if these no longer hold
            sdaAssume = SdaAssumptionLocked();
        }
        const std::vector<uint32_t>& hooks = *snap.hooks;
        ir::Function f;
        frontend::RegionStats rstats;
        if (!frontend::BuildRegion(snap.bus, pc, WithHooks(BuildOptions(opt, shape), hooks), f, &error, &rstats))
            return -1;
        if (!SameRanges(f.code, shape.code)) return -1;
#if !defined(NDEBUG)
        if (!ir::Verify(f, &error)) Fatal("Poyo: the region at %08X does not verify: %s", pc, error.c_str());
#endif
        ir::PipelineContext pctx;
        pctx.gqr = assume;
        pctx.sda = sdaAssume;
        pctx.readWord = &Snapshot::ReadWord;
        pctx.readUser = &snap;
        pctx.isHooked = hooks.empty() ? nullptr : &InSortedHooks;
        pctx.hookUser = hooks.empty() ? nullptr : const_cast<std::vector<uint32_t>*>(&hooks);
        const ir::PipelineResult pres = ir::RunPipeline(f, pctx);
#if !defined(NDEBUG)
        if (!ir::Verify(f, &error))
            Fatal("Poyo: optimized worker region at %08X does not verify: %s", pc, error.c_str());
#endif
        ir::Allocation alloc;
        if (!ir::Allocate(f, target, alloc, &error)) {
            if (!ShrinkRegionOptions(opt)) return -1;
            continue;
        }
        // The scratch arena never runs code: reset it before every compile so it stays within a single region's pages.
        w.exec->Reset(w.stubs.end);
        w.exec->ResetData(w.stubs.dataEnd);
        uint32_t validity = w.exec->AllocData(1, 1);
        uint32_t scratchLinkSlot = w.exec->AllocData(8, 8);
        if (validity == ExecMemory::kNoSpace || scratchLinkSlot == ExecMemory::kNoSpace) return -1;
        *w.exec->Data(validity) = 1;
        auto scratchSlotFn = [](void* u, uint32_t) noexcept -> uint32_t {
            return *static_cast<const uint32_t*>(u);
        };
        backend::RegionEnv env;
        env.exec = w.exec.get();
        env.stubs = w.stubs;
        env.validityData = validity;
        env.gatherPipe = pipe_;  // as the engine's own compiles (records stay identical)
        env.targetArenaCapacity = exec_->codeCapacity();  // same branch forms as the engine's arena
        env.linkSlot = scratchSlotFn;
        env.linkSlotUser = &scratchLinkSlot;
        backend::CompiledCode code;
        if (!backend_->Compile(f, alloc, env, code, &error)) {
            if (!ShrinkRegionOptions(opt)) return -1;
            continue;
        }
        if (!SameRanges(shape.code, f.code)) {
            shape.code = f.code;
            shape.words.clear();
            for (const ir::CodeRange& cr : shape.code) {
                for (uint32_t a = cr.start; a != cr.end; a += 4) {
                    uint32_t wWord = 0;
                    if (!Snapshot::ReadWord(&snap, a, &wWord)) return -1;
                    shape.words.push_back(wWord);
                }
            }
        }
        if (!MakeRecord(f, std::move(code), *w.exec, validity, std::move(shape), out)) return -1;
        out.unspecGqrMask = static_cast<uint8_t>(pres.rawGqrMask & ~pctx.gqr.usable);
        out.unspecSdaMask = static_cast<uint8_t>(pres.rawSdaMask & ~pctx.sda.usable);
        if (options_.precompileTruncatedExits &&
            (!first || rstats.instructions + rstats.inlinedWords >= opt.maxInstructions ||
             rstats.leaders >= opt.maxBlocks)) {
            std::vector<uint32_t> followUps;
            auto inCode = [&](uint32_t addr) noexcept -> bool {
                for (const ir::CodeRange& cr : f.code)
                    if (addr >= cr.start && addr < cr.end) return true;
                return false;
            };
            constexpr uint32_t kBackWindow = 0x4000u;
            for (const ir::Block& b : f.blocks) {
                if (b.insts.empty()) continue;
                const ir::Inst& term = f.insts[b.insts.back()];
                if (term.op != ir::Op::Exit) continue;
                const uint32_t target = static_cast<uint32_t>(term.imm);
                if (target == pc || (target & 3u) != 0 || !guest::IsFetchable(target)) continue;
                const bool inFwd = target > pc && (target - pc) < opt.followWindow;
                const bool inBack = target < pc && (pc - target) < kBackWindow;
                if (!inFwd && !inBack) continue;
                if (inCode(target)) continue;
                if (!hooks.empty() && InSortedHooks(const_cast<std::vector<uint32_t>*>(&hooks), target)) continue;
                followUps.push_back(target);
            }
            if (!followUps.empty()) {
                std::sort(followUps.begin(), followUps.end());
                followUps.erase(std::unique(followUps.begin(), followUps.end()), followUps.end());
                std::lock_guard<std::mutex> lock(poolMu_);
                if (!poolStop_) {
                    bool pushed = false;
                    for (auto it = followUps.rbegin(); it != followUps.rend(); ++it) {
                        const uint32_t tc = guest::Canonical(*it);
                        if (truncatedFollowed_.Find(tc) != FlatMap::kNone) continue;
                        truncatedFollowed_.Set(tc, 1u);
                        jobs_.push_front(*it);
                        pushed = true;
                    }
                    if (pushed) poolWake_.notify_all();
                }
            }
        }
        return 1;
    }
}

bool Runtime::EnsureWorkerExec(Worker& w) noexcept {
    if (!w.tried) {
        w.tried = true;
        std::string error;
        const uint64_t scratchCode = std::min(exec_->codeCapacity(), kScratchCode);
        const uint64_t scratchData = std::min(exec_->dataCapacity(), kScratchData);
        w.exec = ExecMemory::CreateScratch(scratchCode, scratchData, &error);
        if (w.exec) {
            const backend::RuntimeSymbols symbols = MakeRuntimeSymbols();
            if (!backend_->EmitStubs(*w.exec, symbols, w.stubs, &error) || !SameStubs(w.stubs, stubs_)) w.exec.reset();
        }
    }
    return w.exec != nullptr;
}

void Runtime::PrecompileOne(Worker& w, uint32_t pc) noexcept {
    const uint32_t canon = guest::Canonical(pc);
    const auto skip = [&] {
        auto lock = LockBackground();
        ++counters_.precompileSkipped;
    };
    if (!backend_) {
        // IR mode: discover + snapshot under the lock, build outside, register under the lock if nothing appeared
        // meanwhile and the words held.
        frontend::RegionShape shape;
        Snapshot& snap = *w.snap;
        {
            auto lock = LockBackground();
            bool present = false;
            if (!SnapshotLocked(pc, BaseRegionOptions(), shape, snap, &present)) {
                ++counters_.precompileSkipped;
                return;
            }
        }
        auto f = std::make_unique<ir::Function>();
        if (!frontend::BuildRegion(snap.bus, pc, WithHooks(BuildOptions(BaseRegionOptions(), shape), *snap.hooks),
                                   *f) ||
            !SameRanges(f->code, shape.code))
            return skip();
        ir::RunDefaultPasses(*f);
        RegionRecord words;
        words.entryPc = pc;
        words.code = std::move(shape.code);
        const Hash128 h = HashHostWords128(shape.words);
        words.codeHash = h.h1;
        words.codeHash2 = h.h2;
        auto lock = LockBackground();
        if (pcMap_.Find(canon) != FlatMap::kNone || FindHookLocked(canon) || !RecordMatches(bus_, words) ||
            HookInRangesLocked(words.code)) {  // a pc hooked since the snapshot: the region would run past it
            ++counters_.precompileSkipped;
            return;
        }
        const uint32_t id = NewRegionLocked();
        Region& r = *regions_[id];
        r.entryPc = pc;
        r.canon = canon;
        r.fn = std::move(f);
        r.alive.store(1, std::memory_order_release);
        RegisterLocked(id, r.fn->code);
        ++counters_.irRegions;
        ++counters_.precompiled;
        return;
    }

    if (!EnsureWorkerExec(w)) {
        // No private arena: compile on this thread under the engine lock (the guest's own path).
        auto lock = LockBackground();
        WaitWorldLocked(lock);
        if (pcMap_.Find(canon) == FlatMap::kNone && stagedMap_.Find(canon) == FlatMap::kNone &&
            !FindHookLocked(canon) && FindOrBuildLocked(pc, true, /*recordHot=*/false))
            ++counters_.precompiled;
        else
            ++counters_.precompileSkipped;
        return;
    }
    auto readyStaged = std::make_unique<RegionRecord>();
    const int result = CompileToRecord(w, pc, *readyStaged);
    if (result <= 0) return skip();  // present already, or not portable: the on-demand path handles it

    auto lock = LockBackground();
    const bool present = pcMap_.Find(canon) != FlatMap::kNone || stagedMap_.Find(canon) != FlatMap::kNone ||
                         FindHookLocked(canon);
    if (!present && RecordMatches(bus_, *readyStaged) &&
        GqrHoldsLocked(readyStaged->gqrMask, readyStaged->gqrAssumed) &&
        SdaHoldsLocked(readyStaged->sdaMask, readyStaged->sdaAssumed) && !HookInRangesLocked(readyStaged->code)) {
        // Stage in RAM until first execution so only executed regions enter the executable arena, packed
        // contiguously in execution order without cold Precompile scatter.
        const uint32_t sidx = static_cast<uint32_t>(staged_.size());
        staged_.push_back(std::move(readyStaged));
        stagedMap_.Set(canon, sidx);
        ++counters_.nativeRegions;
        ++counters_.precompiled;
    } else {
        ++counters_.precompileSkipped;
    }
}

}  // namespace poyo::rt
