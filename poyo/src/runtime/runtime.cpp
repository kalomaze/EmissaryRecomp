// Poyo runtime: construction, the code cache (build / compile / publish), invalidation, hooks, flushes, and the Bus
// hooks guest stores reach. Execution (Run / Call, the IR loop, the C entry points) is in drive.cpp.
#include "runtime/runtime.h"

#include "base/base.h"
#include "base/hash.h"
#include "ir/passes.h"
#include "ir/pipeline.h"
#include "ir/regalloc.h"
#include "ir/verify.h"
#include "mem/guest_map.h"
#include "runtime/introspect.h"
#include "runtime/jit_abi.h"
#include "runtime/portable.h"

#include <algorithm>
#include <array>
#include <cstring>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

#if (defined(__linux__) || defined(__APPLE__)) && (defined(__x86_64__) || defined(__aarch64__))
extern "C" {
void __register_frame(const void* fde);
void __deregister_frame(const void* fde);
}
#endif

namespace poyo {

std::unique_ptr<Engine> Engine::Create(const EngineOptions& options, std::string* error) noexcept {
    std::unique_ptr<rt::Runtime> runtime(new rt::Runtime(options));
    if (!runtime->Init(error)) return nullptr;
    return runtime;
}

namespace rt {
namespace {

std::unique_ptr<backend::Backend> CreateHostBackend() noexcept {
#if defined(POYO_RT_HAVE_BACKEND)
#if POYO_HOST_X64
    return backend::CreateX64Backend();
#else
    return backend::CreateA64Backend();
#endif
#else
    return nullptr;
#endif
}

uint64_t HashCodeRanges(const uint8_t* base, const std::vector<ir::CodeRange>& ranges,
                        uint64_t seed = 0) noexcept {
    Hasher h(seed);
    for (const ir::CodeRange& c : ranges) h.AddBytes(base + c.start, c.end - c.start);
    return h.Finish();
}

constexpr uint64_t kCodeHashSeed2 = 0x9E3779B97F4A7C15ull;

}  // namespace

struct Runtime::UnwindState {
#if defined(_WIN32) && POYO_HOST_X64
    RUNTIME_FUNCTION* winEntries = nullptr;
    bool registered = false;
#elif (defined(__linux__) || defined(__APPLE__)) && (defined(__x86_64__) || defined(__aarch64__))
    struct EhRecord {
        alignas(8) uint8_t bytes[128]{};
        const uint8_t* handle = nullptr;
    };
    EhRecord records[6]{};
    size_t count = 0;
#endif
};

Runtime::Runtime(const EngineOptions& options) noexcept : options_(options) {}

Runtime::~Runtime() {
    StopWorkers();
    UnregisterHostUnwind();
}

backend::RuntimeSymbols Runtime::MakeRuntimeSymbols() const noexcept {
    backend::RuntimeSymbols symbols;
    symbols.lookup = &PoyoRtLookup;
    symbols.hook = &PoyoRtHook;
    symbols.hookFallback = &PoyoRtHookFallback;
    symbols.gqrWrite = &PoyoRtGqrWrite;
    symbols.gatherPipe = pipe_;
    symbols.skipUnchangedCodeStores = true;
    return symbols;
}

bool Runtime::Init(std::string* error) noexcept {
    if (options_.gatherPipeAddress != 0 && !guest::IsMmio(options_.gatherPipeAddress)) {
        if (error) *error = "Poyo: EngineOptions::gatherPipeAddress is outside the MMIO window";
        return false;
    }
    pipe_ = options_.gatherPipeAddress;
    memory_ = GuestMemory::Create(error);
    if (!memory_) return false;
    memBaseAddr_ = reinterpret_cast<uintptr_t>(memory_->base());
    bus_ = MakeBus(this, false);
    pageHead_.assign(kPages, kNil);
    if (!options_.jit) return true;
    std::unique_ptr<backend::Backend> backend = CreateHostBackend();
    if (!backend) return true;  // no backend for this host: IR-interpreter mode
    exec_ = ExecMemory::Create(options_.codeBytes, options_.dataBytes, error);
    if (!exec_) return false;
    const backend::RuntimeSymbols symbols = MakeRuntimeSymbols();
    std::string why;
    if (!backend->EmitStubs(*exec_, symbols, stubs_, &why)) {
        if (error) *error = "Poyo: the backend could not emit its stubs: " + why;
        return false;
    }
    codeBaseAddr_ = reinterpret_cast<uintptr_t>(exec_->codeBase());
    codeCapacityBytes_ = exec_->codeCapacity();
    dataResetOffset_ = stubs_.dataEnd;
#if defined(_WIN32) && POYO_HOST_X64
    // Reserve a dedicated leaf-hook stub range right after stubs_.end (without altering stubs_.end so precompile
    // workers' SameStubs check still matches!) so Win64 unwind tables can give leaf stubs their exact 32-byte shadow
    // frame instead of the compiled-region rule.
    constexpr uint32_t kWin64LeafArenaBytes = 16384;
    if (exec_->codeCapacity() > stubs_.end + kWin64LeafArenaBytes + 65536) {
        const uint32_t leafOff = exec_->AllocCode(kWin64LeafArenaBytes, 16);
        if (leafOff != ExecMemory::kNoSpace) {
            leafArenaBegin_ = leafOff;
            leafArenaEnd_ = exec_->codeUsed();
            leafArenaCursor_ = leafArenaBegin_;
        }
    }
#endif
    hotSpans_ = std::make_unique<AtomicCodeSpan[]>(kMaxCodeSpans);
    coldSpans_ = std::make_unique<AtomicCodeSpan[]>(kMaxCodeSpans);
    leafSpans_ = std::make_unique<AtomicCodeSpan[]>(kMaxLeafSpans);
    RecordStubSpans(backend.get());
    RegisterHostUnwind();
    PerfMapEmitStubs(*exec_, stubs_, backend.get());
    trampoline_ = reinterpret_cast<uint32_t (*)(State*, uint8_t*, uint32_t)>(
        reinterpret_cast<uintptr_t>(exec_->Executable(stubs_.trampoline)));
    PublishOffset(memory_->DispatchEntry(abi::kSentinelPc), stubs_.sentinelStub);
    backend_ = std::move(backend);
    return true;
}

Bus Runtime::MakeBus(void* user, bool entry) const noexcept {
    Bus bus;
    bus.base = memory_->base();
    bus.slowStore = entry ? &SlowStoreEntry : &SlowStoreRuntime;
    bus.invalidate = entry ? &InvalidateEntry : &InvalidateRuntime;
    bus.timebase = entry ? &TimebaseEntry : &TimebaseRuntime;
    bus.dmaWrite = entry ? &DmaWriteEntry : &DmaWriteRuntime;
    bus.sprRead = entry ? &SprReadEntry : &SprReadRuntime;
    bus.sprWrite = entry ? &SprWriteEntry : &SprWriteRuntime;
    bus.user = user;
    return bus;
}

EngineCounters Runtime::counters() const noexcept {
    auto lock = LockForeground();
    return counters_;
}

// ---------------------------------------------------------------------------------------------------------------
// Code cache

uint32_t Runtime::NewRegionLocked() noexcept {
    uint32_t id;
    if (!freeIds_.empty()) {
        id = freeIds_.back();
        freeIds_.pop_back();
    } else {
        id = static_cast<uint32_t>(regions_.size());
        regions_.emplace_back();
    }
    regions_[id] = std::make_unique<Region>();
    regions_[id]->id = id;
    return id;
}

void Runtime::RegisterLocked(uint32_t id, const std::vector<ir::CodeRange>& code) noexcept {
    Region& r = *regions_[id];
    // Canonical RAM pieces of every decoded range, plus the entry word itself (so a region whose entry word did not
    // decode is still dropped when that word changes).
    const auto add = [&](uint32_t start, uint32_t end) {
        if (end <= start) return;
        guest::ForEachSpan(start, end - start, [&](uint32_t, uint32_t bytes, uint32_t canonical, bool ram) {
            if (ram) r.ranges.push_back({canonical, canonical + bytes});
        });
    };
    add(r.entryPc, r.entryPc + 4);
    for (const ir::CodeRange& c : code) add(c.start & ~3u, (c.end + 3) & ~3u);
    if (r.ranges.size() > 1) {
        std::sort(r.ranges.begin(), r.ranges.end(),
                  [](const ir::CodeRange& a, const ir::CodeRange& b) { return a.start < b.start; });
        size_t w = 0;
        for (size_t i = 0; i < r.ranges.size(); ++i) {
            if (w > 0 && r.ranges[i].start <= r.ranges[w - 1].end) {
                if (r.ranges[i].end > r.ranges[w - 1].end) r.ranges[w - 1].end = r.ranges[i].end;
            } else {
                r.ranges[w++] = r.ranges[i];
            }
        }
        r.ranges.resize(w);
    }
    r.codeHash = HashCodeRanges(memory_->base(), r.ranges);
    r.codeHash2 = HashCodeRanges(memory_->base(), r.ranges, kCodeHashSeed2);
    for (const ir::CodeRange& c : r.ranges) {
        memory_->MarkCode(c.start, c.end - c.start);
        memory_->SetPolicy(c.start, c.end - c.start, layout::kPolicyCode);
        for (uint32_t p = c.start >> kPageShift; p <= (c.end - 1) >> kPageShift; ++p) r.pages.push_back(p);
    }
    std::sort(r.pages.begin(), r.pages.end());
    r.pages.erase(std::unique(r.pages.begin(), r.pages.end()), r.pages.end());
    for (uint32_t p : r.pages) {
        const uint32_t pStart = p << kPageShift;
        const uint32_t pEnd = pStart + (1u << kPageShift);
        uint32_t minLo = pEnd, maxHi = pStart;
        for (const ir::CodeRange& c : r.ranges) {
            if (c.start < pEnd && pStart < c.end) {
                minLo = std::min(minLo, std::max(c.start, pStart));
                maxHi = std::max(maxHi, std::min(c.end, pEnd));
            }
        }
        uint32_t l;
        if (freeLink_ != kNil) {
            l = freeLink_;
            freeLink_ = links_[l].next;
        } else {
            l = static_cast<uint32_t>(links_.size());
            links_.push_back({});
        }
        links_[l] = {id, pageHead_[p], static_cast<uint16_t>(minLo - pStart), static_cast<uint16_t>(maxHi - pStart)};
        pageHead_[p] = l;
    }
    if (r.original)
        originals_.Set(r.canon, id);
    else
        pcMap_.Set(r.canon, id);
    r.live = true;
}

Region* Runtime::BuildIrLocked(uint32_t pc, bool original) noexcept {
    auto f = std::make_unique<ir::Function>();
    std::string error;
    if (!frontend::BuildRegion(bus_, pc, CompileOptionsLocked(), *f, &error))
        Fatal("Poyo: no region at %08X: %s", pc, error.c_str());
#if !defined(NDEBUG)
    if (!ir::Verify(*f, &error)) Fatal("Poyo: the region at %08X does not verify: %s", pc, error.c_str());
#endif
    ir::RunDefaultPasses(*f);
    const uint32_t id = NewRegionLocked();
    Region& r = *regions_[id];
    r.entryPc = pc;
    r.canon = guest::Canonical(pc);
    r.fn = std::move(f);
    r.original = original;
    r.alive.store(1, std::memory_order_release);
    RegisterLocked(id, r.fn->code);
    ++counters_.irRegions;
    return &r;
}

Region* Runtime::CompileNativeLocked(uint32_t pc, bool* exhausted, bool original) noexcept {
    *exhausted = false;
    frontend::RegionOptions opt = CompileOptionsLocked();
    const ir::TargetRegs& target = backend_->Target();
    std::string error;
    auto readBusWord = [](void* u, uint32_t addr, uint32_t* out) noexcept -> bool {
        const auto* b = static_cast<const Bus*>(u);
        if (!guest::IsRam(addr)) return false;
        uint32_t raw = 0;
        std::memcpy(&raw, b->base + (addr & layout::kWindowMask), 4);
        *out = Bswap32(raw);
        return true;
    };
    for (;;) {
        ir::Function f;
        if (!frontend::BuildRegion(bus_, pc, opt, f, &error))
            Fatal("Poyo: no region at %08X: %s", pc, error.c_str());
#if !defined(NDEBUG)
        if (!ir::Verify(f, &error)) Fatal("Poyo: the region at %08X does not verify: %s", pc, error.c_str());
#endif
        ir::PipelineContext pctx;
        pctx.gqr = GqrAssumptionLocked();
        pctx.sda = SdaAssumptionLocked();
        pctx.readWord = readBusWord;
        pctx.readUser = &bus_;
        pctx.isHooked = opt.isHooked;
        pctx.hookUser = opt.hookUser;
        const ir::PipelineResult pres = ir::RunPipeline(f, pctx);
#if !defined(NDEBUG)
        if (!ir::Verify(f, &error))
            Fatal("Poyo: optimized region at %08X does not verify: %s", pc, error.c_str());
#endif
        ir::Allocation alloc;
        if (!ir::Allocate(f, target, alloc, &error)) {
            if (!ShrinkRegionOptions(opt)) break;
            ++counters_.shrinks;
            continue;
        }
        const uint32_t validity = exec_->AllocData(1, 1);
        if (validity == ExecMemory::kNoSpace) {
            *exhausted = true;
            return nullptr;
        }
        __atomic_store_n(exec_->Data(validity), uint8_t{1}, __ATOMIC_RELEASE);
        backend::RegionEnv env;
        env.exec = exec_.get();
        env.stubs = stubs_;
        env.validityData = validity;
        env.gatherPipe = pipe_;
        env.isOriginal = original;
        env.linkSlot = &LinkSlotCallback;
        env.linkSlotUser = this;
        backend::CompiledCode code;
        const bool emptyArena = exec_->codeUsed() <= stubs_.end && exec_->coldUsed() == 0;
        if (!backend_->Compile(f, alloc, env, code, &error)) {
            // Out of arena, or a construct the backend cannot emit at this size. A full arena is told apart by the
            // room left: less than a generous estimate of this region's code. A region that does not fit an empty
            // arena is too big, not a reason to flush (that would loop): it shrinks like a refused one.
            const uint64_t hotRoom = exec_->hotCapacity() - exec_->codeUsed();
            const uint64_t coldRoom = exec_->coldCapacity() - exec_->coldUsed();
            const uint64_t dataRoom = exec_->dataCapacity() - exec_->dataUsed();
            const uint64_t need = std::max<uint64_t>(16u << 10, uint64_t{64} * f.insts.size());
            if (!emptyArena &&
                (hotRoom < need || (exec_->coldCapacity() > 0 && coldRoom < need) || dataRoom < 4096)) {
                *exhausted = true;
                return nullptr;
            }
            if (!ShrinkRegionOptions(opt)) break;
            ++counters_.shrinks;
            continue;
        }
        const uint32_t id = NewRegionLocked();
        Region& r = *regions_[id];
        r.entryPc = pc;
        r.canon = guest::Canonical(pc);
        r.codeOffset = code.offset;
        r.validity = validity;
        r.original = original;
        r.unspecGqrMask = static_cast<uint8_t>(pres.rawGqrMask & ~pctx.gqr.usable);
        r.unspecSdaMask = static_cast<uint8_t>(pres.rawSdaMask & ~pctx.sda.usable);
        GqrDependLocked(r, f.gqrMask);
        SdaDependLocked(r, f.sdaMask);
        RegisterLocked(id, f.code);
        ++counters_.nativeRegions;
        RecordCodeSpanLocked(code.offset, code.size, pc, original ? CodeKind::RegionOriginal : CodeKind::Region, false);
        if (code.coldSize > 0) RecordCodeSpanLocked(code.coldOffset, code.coldSize, pc, CodeKind::RegionCold, true);
        PerfMapAdd(exec_->Executable(code.offset), code.size, original ? "poyo_orig" : "poyo", pc);
        if (code.coldSize > 0) PerfMapAdd(exec_->Executable(code.coldOffset), code.coldSize, "poyo_cold", pc);
        return &r;
    }
    // The backend refuses even a one-instruction region: run this pc in the IR interpreter for good.
    ++counters_.irFallbacks;
    Region* r = BuildIrLocked(pc, original);
    r->irForced = true;
    return r;
}

Region* Runtime::FindOrBuildLocked(uint32_t pc, bool allowNative, bool recordHot) noexcept {
    const bool native = allowNative && backend_ && !arenaFull_;
    const uint32_t id = pcMap_.Find(guest::Canonical(pc));
    if (id != FlatMap::kNone) {
        Region* r = regions_[id].get();
        if (r->codeOffset != kNoCode || !native || r->irForced) return r;
        KillLocked(id);  // an IR stand-in built while the arena was full: compile it now
    }
    if (!native) {
        if (backend_) ++counters_.irFallbacks;
        Region* r = BuildIrLocked(pc);
        if (recordHot && r && executedPcs_.size() < 262144u) executedPcs_.push_back(pc);
        return r;
    }
    bool exhausted = false;
    Region* r = ParkReviveOrStagedLocked(pc, &exhausted);
    if (!r && !exhausted) r = CompileNativeLocked(pc, &exhausted);
    if (exhausted) {
        arenaFull_ = true;
        reclaimPending_ = true;
        UpdateCleanupPendingLocked();
        return nullptr;
    }
    if (recordHot && r && executedPcs_.size() < 262144u) executedPcs_.push_back(pc);
    return r;
}

Region* Runtime::FindOrBuildOriginalLocked(uint32_t pc, bool allowNative) noexcept {
    const bool native = allowNative && backend_ && !arenaFull_;
    const uint32_t id = originals_.Find(guest::Canonical(pc));
    if (id != FlatMap::kNone) {
        Region* r = regions_[id].get();
        if (r->codeOffset != kNoCode || !native || r->irForced) return r;
        KillLocked(id);  // an IR stand-in built while the arena was full: compile it now
    }
    if (!native) {
        if (backend_) ++counters_.irFallbacks;
        Region* r = BuildIrLocked(pc, true);
        if (r && executedPcs_.size() < 262144u) executedPcs_.push_back(pc);
        return r;
    }
    bool exhausted = false;
    Region* r = CompileNativeLocked(pc, &exhausted, true);  // never installed from staged precompile (frontend.h)
    if (exhausted) {
        arenaFull_ = true;
        reclaimPending_ = true;
        UpdateCleanupPendingLocked();
        return nullptr;
    }
    if (r && executedPcs_.size() < 262144u) executedPcs_.push_back(pc);
    return r;
}

uint32_t Runtime::GetOrAllocLinkSlotLocked(uint32_t canon) noexcept {
    const uint32_t existing = linkSlots_.Find(canon);
    if (existing != FlatMap::kNone) return existing;
    const uint32_t slot = exec_->AllocData(8, 8);
    if (slot == ExecMemory::kNoSpace) return ExecMemory::kNoSpace;
    const uint32_t curOff = ObserveOffset(memory_->DispatchEntry(canon));
    const uint64_t target = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(exec_->Executable(curOff)));
    __atomic_store_n(reinterpret_cast<uint64_t*>(exec_->Data(slot)), target, __ATOMIC_RELEASE);
    linkSlots_.Set(canon, slot);
    return slot;
}

uint32_t Runtime::LinkSlotCallback(void* user, uint32_t canon) noexcept {
    return static_cast<Runtime*>(user)->GetOrAllocLinkSlotLocked(canon);
}

void Runtime::PublishLocked(uint32_t canon, uint32_t offset) noexcept {
    guest::ForEachAlias(canon, [&](uint32_t a) {
        uint32_t* entry = memory_->DispatchEntry(a);
        if (ObserveOffset(entry) != offset) PublishOffset(entry, offset);
    });
    const uint32_t slot = linkSlots_.Find(canon);
    if (slot != FlatMap::kNone && exec_) {
        const uint64_t target = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(exec_->Executable(offset)));
        __atomic_store_n(reinterpret_cast<uint64_t*>(exec_->Data(slot)), target, __ATOMIC_RELEASE);
    }
}

void Runtime::UnpublishLocked(uint32_t canon, uint32_t offset) noexcept {
    guest::ForEachAlias(canon, [&](uint32_t a) {
        uint32_t* entry = memory_->DispatchEntry(a);
        if (ObserveOffset(entry) == offset) PublishOffset(entry, 0);
    });
    const uint32_t slot = linkSlots_.Find(canon);
    if (slot != FlatMap::kNone && exec_) {
        uint64_t expected = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(exec_->Executable(offset)));
        const uint64_t compileTarget = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(exec_->Executable(0)));
        __atomic_compare_exchange_n(reinterpret_cast<uint64_t*>(exec_->Data(slot)), &expected, compileTarget, false,
                                    __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    }
}

void Runtime::ParkLocked(Region& r) noexcept {
    if (r.original || r.codeOffset == kNoCode || r.ranges.empty()) return;
    constexpr size_t kMaxParkedPcs = 4096;
    constexpr size_t kMaxVersionsPerPc = 3;
    uint32_t idx = parkedMap_.Find(r.canon);
    if (idx == FlatMap::kNone) {
        if (parkedBuckets_.size() >= kMaxParkedPcs) ClearParkedLocked();
        idx = static_cast<uint32_t>(parkedBuckets_.size());
        parkedBuckets_.emplace_back();
        parkedMap_.Set(r.canon, idx);
    }
    auto& entries = parkedBuckets_[idx].entries;
    for (ParkedRegion& e : entries) {
        if (e.codeHash == r.codeHash && e.codeHash2 == r.codeHash2 && e.entryPc == r.entryPc) {
            e.codeOffset = r.codeOffset;
            e.validity = r.validity;
            e.gqrMask = r.gqrMask;
            e.sdaMask = r.sdaMask;
            e.unspecGqrMask = r.unspecGqrMask;
            e.unspecSdaMask = r.unspecSdaMask;
            e.ranges = std::move(r.ranges);
            return;
        }
    }
    if (entries.size() >= kMaxVersionsPerPc) entries.erase(entries.begin());
    ParkedRegion p;
    p.entryPc = r.entryPc;
    p.canon = r.canon;
    p.codeOffset = r.codeOffset;
    p.validity = r.validity;
    p.gqrMask = r.gqrMask;
    p.sdaMask = r.sdaMask;
    p.unspecGqrMask = r.unspecGqrMask;
    p.unspecSdaMask = r.unspecSdaMask;
    p.codeHash = r.codeHash;
    p.codeHash2 = r.codeHash2;
    p.ranges = std::move(r.ranges);
    entries.push_back(std::move(p));
}

Region* Runtime::ReviveLocked(uint32_t pc) noexcept {
    if (parkedBuckets_.empty()) return nullptr;
    const uint32_t canon = guest::Canonical(pc);
    const uint32_t idx = parkedMap_.Find(canon);
    if (idx == FlatMap::kNone) return nullptr;
    auto& entries = parkedBuckets_[idx].entries;
    const uint8_t* base = memory_->base();
    const uint8_t knownGqr = static_cast<uint8_t>(gqr_.known & ~gqr_.dynamic);
    const uint8_t knownSda = static_cast<uint8_t>(gqr_.sdaKnown & ~gqr_.sdaDynamic);
    const uint8_t nonZeroSda = static_cast<uint8_t>((gqr_.sdaValue[0] != 0 ? 1u : 0u) |
                                                    (gqr_.sdaValue[1] != 0 ? 2u : 0u));
    size_t best = entries.size();
    for (size_t i = 0; i < entries.size(); ++i) {
        const ParkedRegion& p = entries[i];
        if (p.entryPc != pc) continue;
        if (p.unspecGqrMask & knownGqr) continue;
        if (p.unspecSdaMask & knownSda & nonZeroSda) continue;
        if (HashCodeRanges(base, p.ranges) != p.codeHash ||
            HashCodeRanges(base, p.ranges, kCodeHashSeed2) != p.codeHash2)
            continue;
        if (HookInRangesLocked(p.ranges)) continue;
        best = i;
        break;
    }
    if (best == entries.size()) return nullptr;
    ParkedRegion p = std::move(entries[best]);
    entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(best));
    __atomic_store_n(exec_->Data(p.validity), uint8_t{1}, __ATOMIC_RELEASE);
    const uint32_t id = NewRegionLocked();
    Region& r = *regions_[id];
    r.entryPc = p.entryPc;
    r.canon = p.canon;
    r.codeOffset = p.codeOffset;
    r.validity = p.validity;
    r.gqrMask = p.gqrMask;
    r.sdaMask = p.sdaMask;
    r.unspecGqrMask = p.unspecGqrMask;
    r.unspecSdaMask = p.unspecSdaMask;
    RegisterLocked(id, p.ranges);
    return &r;
}

void Runtime::ClearStagedLocked() noexcept {
    stagedMap_.Clear();
    staged_.clear();
}

Region* Runtime::ParkReviveOrStagedLocked(uint32_t pc, bool* exhausted) noexcept {
    if (Region* r = ReviveLocked(pc)) return r;
    if (staged_.empty()) return nullptr;
    const uint32_t canon = guest::Canonical(pc);
    const uint32_t idx = stagedMap_.Find(canon);
    if (idx == FlatMap::kNone) return nullptr;
    stagedMap_.Erase(canon);
    std::unique_ptr<RegionRecord> rec = std::move(staged_[idx]);
    if (!rec || rec->entryPc != pc) return nullptr;
    // If this record was precompiled before GQR0..7 or r2/r13 initialized and had unspecialized reads of them,
    // discard it so CompileNativeLocked compiles a fresh specialized region in place.
    const uint8_t knownGqr = static_cast<uint8_t>(gqr_.known & ~gqr_.dynamic);
    if (rec->unspecGqrMask & knownGqr) return nullptr;
    const uint8_t knownSda = static_cast<uint8_t>(gqr_.sdaKnown & ~gqr_.sdaDynamic);
    const uint8_t nonZeroSda = static_cast<uint8_t>((gqr_.sdaValue[0] != 0 ? 1u : 0u) |
                                                    (gqr_.sdaValue[1] != 0 ? 2u : 0u));
    if (rec->unspecSdaMask & knownSda & nonZeroSda) return nullptr;
    return InstallLocked(*rec, exhausted);
}

void Runtime::ClearParkedLocked() noexcept {
    parkedMap_.Clear();
    parkedBuckets_.clear();
}

void Runtime::DropParkedByGqrLocked(uint8_t bit) noexcept {
    for (auto& b : parkedBuckets_) {
        b.entries.erase(
            std::remove_if(b.entries.begin(), b.entries.end(),
                           [bit](const ParkedRegion& p) { return (p.gqrMask & bit) != 0; }),
            b.entries.end());
    }
}

void Runtime::DropParkedBySdaLocked(uint8_t bit) noexcept {
    for (auto& b : parkedBuckets_) {
        b.entries.erase(
            std::remove_if(b.entries.begin(), b.entries.end(),
                           [bit](const ParkedRegion& p) { return (p.sdaMask & bit) != 0; }),
            b.entries.end());
    }
}

void Runtime::KillLocked(uint32_t id, bool park) noexcept {
    Region& r = *regions_[id];
    if (!r.live) return;
    r.live = false;
    ++counters_.invalidated;
    if (r.codeOffset != kNoCode) {
        __atomic_store_n(exec_->Data(r.validity), uint8_t{0}, __ATOMIC_RELEASE);
        if (!r.original) UnpublishLocked(r.canon, r.codeOffset);
    } else {
        r.alive.store(0, std::memory_order_release);
    }
    if (r.original) {
        if (originals_.Find(r.canon) == id) originals_.Erase(r.canon);
    } else if (pcMap_.Find(r.canon) == id) {
        pcMap_.Erase(r.canon);
    }
    for (uint32_t p : r.pages) {
        uint32_t* at = &pageHead_[p];
        while (*at != kNil && links_[*at].region != id) at = &links_[*at].next;
        if (*at != kNil) {
            const uint32_t l = *at;
            *at = links_[l].next;
            links_[l].next = freeLink_;
            freeLink_ = l;
        }
        if (pageHead_[p] == kNil) {
            memory_->ClearPolicy(p << kPageShift, 1u << kPageShift, layout::kPolicyCode);
            memory_->ClearCode(p << kPageShift, 1u << kPageShift);
        }
    }
    if (r.codeOffset != kNoCode) {
        if (park) ParkLocked(r);
        // Nothing refers to a native region's metadata once it is unlinked (its code stays in the arena until the
        // next reclaim).
        regions_[id].reset();
        freeIds_.push_back(id);
    } else {
        retired_.push_back(id);  // IR frames may still hold it
        UpdateCleanupPendingLocked();
    }
}

void Runtime::KillAllLocked() noexcept {
    for (uint32_t id = 0; id < regions_.size(); ++id)
        if (regions_[id] && regions_[id]->live) KillLocked(id);
}

bool Runtime::InvalidateLocked(uint32_t address, uint32_t size, uint32_t current, bool onlyIfChanged) noexcept {
    if (size == 0) return false;
    std::vector<uint32_t> victims;
    std::vector<uint32_t> checked;  // avoid re-hashing the same multi-page region when onlyIfChanged is true
    const uint8_t* policy = memory_->PolicyMap();
    const uint8_t* base = memory_->base();
    guest::ForEachSpan(address, size, [&](uint32_t, uint32_t bytes, uint32_t canonical, bool ram) {
        if (!ram) return;
        const uint32_t end = canonical + bytes;
        for (uint32_t p = canonical >> kPageShift; p <= (end - 1) >> kPageShift; ++p) {
            if (!(policy[p] & layout::kPolicyCode)) continue;
            const uint32_t pStart = p << kPageShift;
            const uint32_t lo = std::max(canonical, pStart);
            const uint32_t hi = std::min(end, pStart + (1u << kPageShift));
            if (!memory_->TestCode(lo, hi - lo)) continue;
            const uint16_t qLo = static_cast<uint16_t>(lo - pStart);
            const uint16_t qHi = static_cast<uint16_t>(hi - pStart);
            for (uint32_t l = pageHead_[p]; l != kNil; l = links_[l].next) {
                const Link& lk = links_[l];
                if (lk.pageLo >= qHi || qLo >= lk.pageHi) continue;
                const Region& r = *regions_[lk.region];
                if (onlyIfChanged && std::find(checked.begin(), checked.end(), r.id) != checked.end()) continue;
                for (const ir::CodeRange& c : r.ranges) {
                    if (c.start < hi && lo < c.end) {
                        if (onlyIfChanged) {
                            checked.push_back(r.id);
                            if (HashCodeRanges(base, r.ranges) != r.codeHash) victims.push_back(r.id);
                        } else {
                            victims.push_back(r.id);
                        }
                        break;
                    }
                }
            }
        }
    });
    bool hit = false;
    for (uint32_t id : victims) {
        if (!regions_[id] || !regions_[id]->live) continue;
        hit |= current == kNil || id == current;
        KillLocked(id, /*park=*/true);
    }
    return hit;
}

void Runtime::FreeRetiredLocked() noexcept {
    // A dead IR region some IR loop frame still holds (any activation, also one suspended in a hook on another
    // fiber) stays until that frame lets go.
    size_t kept = 0;
    for (uint32_t id : retired_) {
        if (regions_[id]->irRefs.load(std::memory_order_acquire) != 0) {
            retired_[kept++] = id;
            continue;
        }
        regions_[id].reset();
        freeIds_.push_back(id);
    }
    retired_.resize(kept);
    UpdateCleanupPendingLocked();
}

void Runtime::ReclaimLocked() noexcept {
    ClearParkedLocked();
    ClearStagedLocked();
    KillAllLocked();
    FreeRetiredLocked();
    pcMap_.Clear();
    originals_.Clear();
    linkSlots_.Clear();
    if (backend_) {
        hooks_.ForEach([&](uint32_t canon, uint32_t idx) {
            HookEntry& h = hookFns_[idx];
            if (h.leafStub != 0) {
                UnpublishLocked(canon, h.leafStub);
                h.leafStub = 0;
            }
        });
    }
    if (exec_) {
        const uint32_t g = spanGen_.load(std::memory_order_relaxed);
        spanGen_.store(g + 1u, std::memory_order_release);  // odd: DescribeHostCode sees reclaim in progress
        hotSpanCount_.store(0, std::memory_order_release);
        coldSpanCount_.store(0, std::memory_order_release);
        leafSpanCount_.store(0, std::memory_order_release);
        leafArenaCursor_ = leafArenaBegin_;
        exec_->Reset(leafArenaEnd_ != 0 ? leafArenaEnd_ : stubs_.end);
        exec_->ResetData(dataResetOffset_);  // keeps the backend's constants and Win64 unwind table
        spanGen_.store(g + 2u, std::memory_order_release);  // even: readable again
    }
    arenaFull_ = false;
    reclaimPending_ = false;
    UpdateCleanupPendingLocked();
    ++counters_.reclaims;
    if (backend_) {
        hooks_.ForEach([&](uint32_t canon, uint32_t idx) { (void)PublishHookLocked(canon, hookFns_[idx]); });
    }
}

uint32_t Runtime::PublishHookLocked(uint32_t canon, HookEntry& h) noexcept {
    if (!backend_) return 0;
    if (h.leaf && h.leafStub == 0 && exec_ && !arenaFull_) {
        const uint32_t pipeDelta = pipe_ ? static_cast<uint32_t>(kGatherPipeBufferBytes - 8) : 0u;
        uint32_t sz = 0;
        const bool useLeafArena = leafArenaEnd_ > leafArenaBegin_;
        h.leafStub = backend_->EmitLeafHookStub(*exec_, stubs_, reinterpret_cast<const void*>(h.fn), h.user, pipeDelta,
                                                useLeafArena ? &leafArenaCursor_ : nullptr,
                                                useLeafArena ? leafArenaEnd_ : 0u, &sz);
        if (h.leafStub != 0 && sz > 0) {
            RecordCodeSpanLocked(h.leafStub, sz, canon | 0x80000000u, CodeKind::LeafHook, false);
            PerfMapAdd(exec_->Executable(h.leafStub), static_cast<size_t>(sz), "poyo_leaf", canon | 0x80000000u);
        }
    }
    const uint32_t target = h.leafStub != 0 ? h.leafStub : stubs_.hookStub;
    PublishLocked(canon, target);
    return target;
}

// ---------------------------------------------------------------------------------------------------------------
// Engine API

void Runtime::InvalidateRange(uint32_t address, uint32_t size) noexcept {
    auto lock = LockForeground();
    InvalidateLocked(address, size, kNil);
}

void Runtime::InvalidateIfChanged(uint32_t address, uint32_t size) noexcept {
    if (size == 0 || !memory_->AnyPolicy(address, size, layout::kPolicyCode) || !memory_->TestCode(address, size))
        return;
    auto lock = LockForeground();
    InvalidateLocked(address, size, kNil, /*onlyIfChanged=*/true);
}

void Runtime::Write(uint32_t address, const void* data, uint32_t size) noexcept {
    if (size == 0) return;
    auto lock = LockForeground();
    if (memory_->AnyPolicy(address, size, layout::kPolicyCode)) {
        const uint8_t* in = static_cast<const uint8_t*>(data);
        const uint8_t* base = memory_->base();
        guest::ForEachSpan(address, size, [&](uint32_t, uint32_t n, uint32_t canonical, bool ram) {
            if (ram && std::memcmp(base + canonical, in, n) != 0) InvalidateLocked(canonical, n, kNil);
            in += n;
        });
    }
    memory_->Write(address, data, size);
}

void Runtime::WriteDeferred(uint32_t address, const void* data, uint32_t size) noexcept {
    if (size == 0) return;
    auto lock = LockForeground();
    memory_->Write(address, data, size);
}

Runtime::HookEntry* Runtime::FindHookLocked(uint32_t canon) noexcept {
    if (hooks_.size() == 0) return nullptr;
    const uint32_t i = hooks_.Find(canon);
    return i == FlatMap::kNone ? nullptr : &hookFns_[i];
}

void Runtime::PublishHooksLocked() noexcept {
    hookPcsSnap_.reset();
    if (hooks_.size() == 0) {
        hookSnap_.store(nullptr, std::memory_order_release);
        return;
    }
    uint32_t cap = 16;
    while (cap < hooks_.size() * 2u) cap <<= 1;
    auto snap = std::make_unique<HookSnapshot>();
    snap->mask = cap - 1u;
    snap->slots.resize(cap);
    hooks_.ForEach([&](uint32_t canon, uint32_t idx) {
        uint32_t pos = ((canon >> 2) * 0x9E3779B1u) & snap->mask;
        while (snap->slots[pos].canon != HookSnapshot::kEmpty) pos = (pos + 1u) & snap->mask;
        snap->slots[pos] = {canon, hookFns_[idx]};
    });
    const HookSnapshot* raw = snap.get();
    hookSnaps_.push_back(std::move(snap));
    hookSnap_.store(raw, std::memory_order_release);
    UpdateCleanupPendingLocked();
}

frontend::RegionOptions Runtime::CompileOptionsLocked() const noexcept {
    frontend::RegionOptions opt = BaseRegionOptions();
    opt.isHooked = [](void* user, uint32_t pc) {
        return static_cast<Runtime*>(user)->FindHookLocked(guest::Canonical(pc) & ~3u) != nullptr;
    };
    opt.hookUser = const_cast<Runtime*>(this);
    return opt;
}

bool Runtime::HookInRangesLocked(const std::vector<ir::CodeRange>& code) const noexcept {
    // A binary search per canonical piece of each range in the sorted hook list (installs of big records stay cheap).
    if (hookPcs_.empty()) return false;
    bool hit = false;
    for (const ir::CodeRange& c : code) {
        if (c.end <= c.start) continue;
        guest::ForEachSpan(c.start, c.end - c.start, [&](uint32_t, uint32_t bytes, uint32_t canonical, bool) {
            const auto it = std::lower_bound(hookPcs_.begin(), hookPcs_.end(), canonical & ~3u);
            hit = hit || (it != hookPcs_.end() && *it < canonical + bytes);
        });
        if (hit) return true;
    }
    return false;
}

void Runtime::SetHook(uint32_t pc, HookFn fn, void* user) noexcept { SetHookImpl(pc, fn, user, false); }

void Runtime::SetLeafHook(uint32_t pc, HookFn fn, void* user) noexcept { SetHookImpl(pc, fn, user, true); }

void Runtime::SetHookImpl(uint32_t pc, HookFn fn, void* user, bool leaf) noexcept {
    if (!fn) return ClearHook(pc);
    auto lock = LockForeground();
    const uint32_t canon = guest::Canonical(pc) & ~3u;
    uint32_t oldStub = 0;
    uint32_t i = hooks_.Find(canon);
    if (i == FlatMap::kNone) {
        // A new hook: regions that decoded the word may have inlined a call to it or run through it (frontend.h);
        // drop them, so the hook fires from now on. (Updating a registered hook's function needs nothing.)
        InvalidateLocked(canon, 4, kNil);
        ClearParkedLocked();
        // Reuse a cleared slot (embedders may set and clear hooks every frame).
        for (i = 0; i < hookFns_.size() && hookFns_[i].fn; ++i) {
        }
        if (i == hookFns_.size()) hookFns_.push_back({});
        hookFns_[i] = {fn, user, leaf, 0};
        hooks_.Set(canon, i);
        hookPcs_.insert(std::lower_bound(hookPcs_.begin(), hookPcs_.end(), canon), canon);
    } else {
        oldStub = hookFns_[i].leafStub ? hookFns_[i].leafStub : stubs_.hookStub;
        hookFns_[i] = {fn, user, leaf, 0};
    }
    PublishHooksLocked();
    if (backend_) {
        if (oldStub != 0) UnpublishLocked(canon, oldStub);
        (void)PublishHookLocked(canon, hookFns_[i]);
    }
}

void Runtime::ClearHook(uint32_t pc) noexcept {
    auto lock = LockForeground();
    const uint32_t canon = guest::Canonical(pc) & ~3u;
    const uint32_t i = hooks_.Find(canon);
    if (i == FlatMap::kNone) return;
    const uint32_t oldStub = hookFns_[i].leafStub ? hookFns_[i].leafStub : stubs_.hookStub;
    hooks_.Erase(canon);
    hookPcs_.erase(std::lower_bound(hookPcs_.begin(), hookPcs_.end(), canon));
    hookFns_[i] = {nullptr, nullptr, false, 0};
    // Unpublish the dispatch entry BEFORE publishing the updated hook snapshot so DriveLookup's lock-free fast path
    // never observes !snap->Find(canon) while DispatchEntry still holds oldStub (a leaf-hook trampoline).
    if (backend_) UnpublishLocked(canon, oldStub);
    PublishHooksLocked();
    // The RunOriginal region decoded the word (its entry). Regions that end at the pc without decoding it stay: their
    // exit there now reaches the guest code through dispatch.
    InvalidateLocked(canon, 4, kNil);
}

void Runtime::SetStoreHandler(StoreHandler fn, void* user) noexcept {
    std::lock_guard<std::mutex> lock(callbackMu_);
    const uint32_t seq = storeSeq_.load(std::memory_order_relaxed);
    storeSeq_.store(seq + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    storeFn_.store(fn, std::memory_order_relaxed);
    storeUser_.store(user, std::memory_order_relaxed);
    storeSeq_.store(seq + 2u, std::memory_order_release);
}

void Runtime::SetDmaWriteHandler(DmaWriteHandler fn, void* user) noexcept {
    std::lock_guard<std::mutex> lock(callbackMu_);
    const uint32_t seq = dmaWriteSeq_.load(std::memory_order_relaxed);
    dmaWriteSeq_.store(seq + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    dmaWriteFn_.store(fn, std::memory_order_relaxed);
    dmaWriteUser_.store(user, std::memory_order_relaxed);
    dmaWriteSeq_.store(seq + 2u, std::memory_order_release);
}

void Runtime::NotifyDmaWrite(uint32_t address, uint32_t size) const noexcept {
    DmaWriteHandler fn = nullptr;
    void* user = nullptr;
    for (;;) {
        const uint32_t seq1 = dmaWriteSeq_.load(std::memory_order_acquire);
        if (seq1 & 1u) continue;
        fn = dmaWriteFn_.load(std::memory_order_relaxed);
        user = dmaWriteUser_.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (dmaWriteSeq_.load(std::memory_order_relaxed) == seq1) break;
    }
    if (fn) fn(user, address, size);
}

void Runtime::MmioStore(uint32_t address, const uint8_t* bytes, uint32_t size) const noexcept {
    StoreHandler fn = nullptr;
    void* user = nullptr;
    for (;;) {
        const uint32_t seq1 = storeSeq_.load(std::memory_order_acquire);
        if (seq1 & 1u) continue;
        fn = storeFn_.load(std::memory_order_relaxed);
        user = storeUser_.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (storeSeq_.load(std::memory_order_relaxed) == seq1) break;
    }
    if (fn) fn(user, address, bytes, size);
}

void Runtime::SetTimebase(TimebaseFn timebase, void* user) noexcept {
    std::lock_guard<std::mutex> lock(callbackMu_);
    const uint32_t seq = timebaseSeq_.load(std::memory_order_relaxed);
    timebaseSeq_.store(seq + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    timebaseFn_.store(timebase, std::memory_order_relaxed);
    timebaseUser_.store(user, std::memory_order_relaxed);
    timebaseSeq_.store(seq + 2u, std::memory_order_release);
}

uint64_t Runtime::ReadTimebase() const noexcept {
    TimebaseFn fn = nullptr;
    void* user = nullptr;
    for (;;) {
        const uint32_t seq1 = timebaseSeq_.load(std::memory_order_acquire);
        if (seq1 & 1u) continue;
        fn = timebaseFn_.load(std::memory_order_relaxed);
        user = timebaseUser_.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (timebaseSeq_.load(std::memory_order_relaxed) == seq1) break;
    }
    return fn ? fn(user) : 0;
}

void Runtime::RequestStop() noexcept {
    stopEpoch_.fetch_add(1, std::memory_order_acq_rel);
    if (!backend_) return;
    // Compiled code only reaches PoyoRtLookup (where the stop is seen) through a dispatch entry of 0, so every
    // published entry goes back to 0; lookups republish them.
    auto lock = LockForeground();
    for (const std::unique_ptr<Region>& r : regions_)
        if (r && r->live && r->codeOffset != kNoCode) UnpublishLocked(r->canon, r->codeOffset);
    hooks_.ForEach([&](uint32_t canon, uint32_t idx) {
        const uint32_t stub = hookFns_[idx].leafStub ? hookFns_[idx].leafStub : stubs_.hookStub;
        UnpublishLocked(canon, stub);
    });
}

void Runtime::Flush() noexcept {
    auto lock = LockForeground();
    KillAllLocked();
    reclaimPending_ = true;  // set before checking active_ (Dekker seq_cst pair with Enter's exit check)
    UpdateCleanupPendingLocked();
    if (active_.load(std::memory_order_seq_cst) == 0) ReclaimLocked();
}

// ---------------------------------------------------------------------------------------------------------------
// Bus hooks

bool Runtime::SlowStore(Entry* e, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
    if (size == 0) return false;
    const uint32_t last = address + size - 1;
    // The MMIO window is not adjacent to RAM, so a store touches one or the other. No lock: never code.
    if (guest::IsMmio(address) || guest::IsMmio(last)) {
        if (e && pipe_) {
            if (backend::IsGatherPipeStore(pipe_, address)) {
                PipeAppend(*e, bytes, size);
                return false;
            }
            PipeDrain(*e);  // the pipe's earlier bytes reach the handler before this store
        }
        MmioStore(address, bytes, size);
        return false;
    }
    if (!guest::IsRam(address) && !guest::IsRam(last)) return false;  // unbacked space: dropped, no lock needed
    auto lock = LockForeground();
    bool hit = false;
    if (memory_->AnyPolicy(address, size, layout::kPolicyCode)) {
        // Guest stores to code pages (notably Gecko codehandlers rewriting identical patches every frame): if every
        // byte landing in RAM is already identical, no instruction changed and no region needs invalidation.
        bool changed = false;
        const uint8_t* in = bytes;
        const uint8_t* base = memory_->base();
        guest::ForEachSpan(address, size, [&](uint32_t, uint32_t n, uint32_t canonical, bool ram) {
            if (ram && std::memcmp(base + canonical, in, n) != 0) changed = true;
            in += n;
        });
        if (!changed) return false;
        if (memory_->TestCode(address, size)) hit = InvalidateLocked(address, size, e ? e->current : kNil);
    }
    memory_->Write(address, bytes, size);
    return hit;
}

void Runtime::PipeBegin(Entry& e) const noexcept {
    State& s = *e.state;
    if (pipe_) {
        s.scratch[abi::kSlotPipeCursor] = reinterpret_cast<uint64_t>(e.pipe);
        s.scratch[abi::kSlotPipeLimit] = reinterpret_cast<uint64_t>(e.pipe + kGatherPipeBufferBytes - 8);
    } else {
        s.scratch[abi::kSlotPipeCursor] = 1;  // > limit: compiled code never appends
        s.scratch[abi::kSlotPipeLimit] = 0;
    }
}

void Runtime::PipeAppend(Entry& e, const uint8_t* bytes, uint32_t size) noexcept {
    if (size == 0) return;
    if (size > kGatherPipeBufferBytes) {
        PipeDrain(e);
        MmioStore(pipe_, bytes, size);
        return;
    }
    uint64_t& cursor = e.state->scratch[abi::kSlotPipeCursor];
    uint8_t* at = reinterpret_cast<uint8_t*>(cursor);
    if (static_cast<size_t>(e.pipe + kGatherPipeBufferBytes - at) < size) {
        PipeDrain(e);
        at = e.pipe;
    }
    std::memcpy(at, bytes, size);
    cursor = reinterpret_cast<uint64_t>(at + size);
}

void Runtime::PipeDrain(Entry& e) noexcept {
    if (!pipe_) return;
    uint64_t& cursor = e.state->scratch[abi::kSlotPipeCursor];
    const uint32_t n = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(cursor) - e.pipe);
    if (n == 0) return;
    cursor = reinterpret_cast<uint64_t>(e.pipe);
    MmioStore(pipe_, e.pipe, n);
}

void Runtime::SlowStoreEntry(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
    Entry* e = static_cast<Entry*>(user);
    if (e->rt->SlowStore(e, address, bytes, size)) e->state->scratch[abi::kSlotFlags] |= 1;
}

void Runtime::SlowStoreRuntime(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
    static_cast<Runtime*>(user)->SlowStore(nullptr, address, bytes, size);
}

void Runtime::InvalidateEntry(void* user, uint32_t address, uint32_t size) noexcept {
    Runtime* rt = static_cast<Entry*>(user)->rt;
    if (size == 0 || !rt->memory_->AnyPolicy(address, size, layout::kPolicyCode) ||
        !rt->memory_->TestCode(address, size))
        return;
    auto lock = rt->LockForeground();
    rt->InvalidateLocked(address, size, kNil, /*onlyIfChanged=*/true);
}

void Runtime::InvalidateRuntime(void* user, uint32_t address, uint32_t size) noexcept {
    Runtime* rt = static_cast<Runtime*>(user);
    if (size == 0 || !rt->memory_->AnyPolicy(address, size, layout::kPolicyCode) ||
        !rt->memory_->TestCode(address, size))
        return;
    auto lock = rt->LockForeground();
    rt->InvalidateLocked(address, size, kNil, /*onlyIfChanged=*/true);
}

uint64_t Runtime::TimebaseEntry(void* user) noexcept {
    Entry* e = static_cast<Entry*>(user);
    e->rt->PipeDrain(*e);  // a call into the embedder (engine.h ordering rule)
    return e->rt->ReadTimebase();
}
uint64_t Runtime::TimebaseRuntime(void* user) noexcept { return static_cast<Runtime*>(user)->ReadTimebase(); }

void Runtime::SetSprHandler(SprReadFn read, SprWriteFn write, void* user) noexcept {
    sprUser_.store(user, std::memory_order_relaxed);
    sprReadFn_.store(read, std::memory_order_relaxed);
    sprWriteFn_.store(write, std::memory_order_release);
}
bool Runtime::SprReadRuntime(void* user, uint32_t spr, uint32_t* value) noexcept {
    const Runtime* rt = static_cast<Runtime*>(user);
    const SprReadFn fn = rt->sprReadFn_.load(std::memory_order_acquire);
    return fn && fn(rt->sprUser_.load(std::memory_order_relaxed), spr, value);
}
bool Runtime::SprReadEntry(void* user, uint32_t spr, uint32_t* value) noexcept {
    Entry* e = static_cast<Entry*>(user);
    e->rt->PipeDrain(*e);  // a call into the embedder (engine.h ordering rule)
    return SprReadRuntime(e->rt, spr, value);
}
void Runtime::SprWriteRuntime(void* user, uint32_t spr, uint32_t value) noexcept {
    const Runtime* rt = static_cast<Runtime*>(user);
    if (const SprWriteFn fn = rt->sprWriteFn_.load(std::memory_order_acquire))
        fn(rt->sprUser_.load(std::memory_order_relaxed), spr, value);
}
void Runtime::SprWriteEntry(void* user, uint32_t spr, uint32_t value) noexcept {
    Entry* e = static_cast<Entry*>(user);
    e->rt->PipeDrain(*e);
    SprWriteRuntime(e->rt, spr, value);
}

void Runtime::DmaWriteEntry(void* user, uint32_t address, uint32_t size) noexcept {
    Entry* e = static_cast<Entry*>(user);
    e->rt->PipeDrain(*e);  // preserve ordering with preceding gather-pipe writes
    e->rt->NotifyDmaWrite(address, size);
}
void Runtime::DmaWriteRuntime(void* user, uint32_t address, uint32_t size) noexcept {
    static_cast<Runtime*>(user)->NotifyDmaWrite(address, size);
}

void PerfMapAdd(const void* code, size_t size, const char* prefix, uint32_t pc) noexcept {
#if defined(__linux__)
    static const bool enabled = [] {
        const char* v = std::getenv("POYO_PERF_MAP");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if (!enabled || !code || size == 0) return;
    static std::mutex mu;
    static FILE* file = [] {
        char path[64];
        std::snprintf(path, sizeof(path), "/tmp/perf-%d.map", static_cast<int>(getpid()));
        const int fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd < 0) return static_cast<FILE*>(nullptr);
        FILE* f = ::fdopen(fd, "a");
        if (f != nullptr)
            std::setvbuf(f, nullptr, _IOLBF, 0);
        else
            ::close(fd);
        return f;
    }();
    if (!file) return;
    std::lock_guard<std::mutex> lock(mu);
    const unsigned long long addr = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(code));
    if (pc != 0)
        std::fprintf(file, "%llx %zx %s_%08X\n", addr, size, prefix, pc);
    else
        std::fprintf(file, "%llx %zx %s\n", addr, size, prefix);
#else
    (void)code;
    (void)size;
    (void)prefix;
    (void)pc;
#endif
}

void PerfMapEmitStubs(const ExecMemory& exec, const backend::StubOffsets& stubs,
                      const backend::Backend* backend) noexcept {
#if defined(__linux__)
    struct Entry {
        uint32_t offset;
        const char* name;
    };
    std::array<Entry, 23> list{};
    size_t n = 0;
    auto push = [&](uint32_t off, const char* name) {
        if (off < stubs.end && name) list[n++] = {off, name};
    };
    push(stubs.compileStub, "poyo_stub_compile");
    push(stubs.exitStub, "poyo_stub_exit");
    push(stubs.sentinelStub, "poyo_stub_sentinel");
    push(stubs.hookStub, "poyo_stub_hook");
    if (stubs.leafHookFallback != 0) push(stubs.leafHookFallback, "poyo_stub_leaf_fallback");
    push(stubs.staleReturnStub, "poyo_stub_stale_return");
    push(stubs.trampoline, "poyo_stub_trampoline");
    for (size_t i = 0; i < 16; ++i)
        if (stubs.helpers[i] != 0) push(stubs.helpers[i], backend ? backend->HelperStubName(i) : nullptr);
    std::sort(list.begin(), list.begin() + static_cast<std::ptrdiff_t>(n),
              [](const Entry& a, const Entry& b) { return a.offset < b.offset; });
    for (size_t i = 0; i < n; ++i) {
        const uint32_t next = (i + 1 < n) ? list[i + 1].offset : stubs.end;
        if (next > list[i].offset)
            PerfMapAdd(exec.Executable(list[i].offset), static_cast<size_t>(next - list[i].offset), list[i].name);
    }
#else
    (void)exec;
    (void)stubs;
    (void)backend;
#endif
}

void Runtime::RecordStubSpans(const backend::Backend* backend) noexcept {
    stubSpanCount_ = 0;
    auto push = [&](uint32_t off, const char* name) {
        if (off < stubs_.end && name && stubSpanCount_ < 32) {
            stubSpans_[stubSpanCount_++] = {off, 0, 0, CodeKind::Stub, name};
        }
    };
    push(stubs_.compileStub, "poyo_stub_compile");
    push(stubs_.exitStub, "poyo_stub_exit");
    push(stubs_.sentinelStub, "poyo_stub_sentinel");
    push(stubs_.hookStub, "poyo_stub_hook");
    if (stubs_.leafHookFallback != 0) push(stubs_.leafHookFallback, "poyo_stub_leaf_fallback");
    push(stubs_.staleReturnStub, "poyo_stub_stale_return");
    push(stubs_.trampoline, "poyo_stub_trampoline");
    for (size_t i = 0; i < 16; ++i)
        if (stubs_.helpers[i] != 0) push(stubs_.helpers[i], backend ? backend->HelperStubName(i) : nullptr);
    std::sort(stubSpans_, stubSpans_ + stubSpanCount_,
              [](const CodeSpanEntry& a, const CodeSpanEntry& b) { return a.offset < b.offset; });
    for (uint32_t i = 0; i < stubSpanCount_; ++i) {
        const uint32_t next = (i + 1 < stubSpanCount_) ? stubSpans_[i + 1].offset : stubs_.end;
        stubSpans_[i].size = next > stubSpans_[i].offset ? next - stubSpans_[i].offset : 0;
    }
}

void Runtime::RecordCodeSpanLocked(uint32_t offset, uint32_t size, uint32_t entryPc, CodeKind kind,
                                   bool cold) noexcept {
    if (size == 0) return;
    const bool inLeafArena = (kind == CodeKind::LeafHook && leafArenaEnd_ > leafArenaBegin_ &&
                              offset >= leafArenaBegin_ && offset < leafArenaEnd_);
    auto& slab = inLeafArena ? leafSpans_ : (cold ? coldSpans_ : hotSpans_);
    auto& countAtom = inLeafArena ? leafSpanCount_ : (cold ? coldSpanCount_ : hotSpanCount_);
    const uint32_t limit = inLeafArena ? kMaxLeafSpans : kMaxCodeSpans;
    if (!slab) return;
    const uint32_t n = countAtom.load(std::memory_order_relaxed);
    if (n >= limit) return;
    const uint64_t offSize = uint64_t{offset} | (uint64_t{size} << 32);
    const uint64_t meta = uint64_t{entryPc} | (uint64_t{static_cast<uint8_t>(kind)} << 32);
    slab[n].offSize.store(offSize, std::memory_order_relaxed);
    slab[n].meta.store(meta, std::memory_order_relaxed);
    countAtom.store(n + 1, std::memory_order_release);
}

bool Runtime::DescribeHostCode(uintptr_t hostPc, CodeLocation& out) const noexcept {
    out = {};
    if (codeBaseAddr_ == 0 || hostPc < codeBaseAddr_) return false;
    const uint64_t rel = static_cast<uint64_t>(hostPc - codeBaseAddr_);
    if (rel >= codeCapacityBytes_) return false;
    const uint32_t off = static_cast<uint32_t>(rel);
    if (off < stubs_.end) {
        for (uint32_t i = 0; i < stubSpanCount_; ++i) {
            const CodeSpanEntry& e = stubSpans_[i];
            if (off >= e.offset && off - e.offset < e.size) {
                out = {e.kind, 0, off - e.offset, e.size, e.name};
                return true;
            }
        }
        return false;
    }
    auto search = [&](const AtomicCodeSpan* arr, uint32_t n) noexcept -> bool {
        if (!arr || n == 0) return false;
        uint32_t lo = 0, hi = n;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            const uint32_t midOff = static_cast<uint32_t>(arr[mid].offSize.load(std::memory_order_relaxed));
            if (midOff <= off) lo = mid + 1;
            else hi = mid;
        }
        if (lo == 0) return false;
        const uint64_t os = arr[lo - 1].offSize.load(std::memory_order_relaxed);
        const uint32_t eOff = static_cast<uint32_t>(os);
        const uint32_t eSize = static_cast<uint32_t>(os >> 32);
        if (off >= eOff && off - eOff < eSize) {
            const uint64_t m = arr[lo - 1].meta.load(std::memory_order_relaxed);
            out = {static_cast<CodeKind>(m >> 32), static_cast<uint32_t>(m), off - eOff, eSize, nullptr};
            return true;
        }
        return false;
    };
    for (int attempt = 0; attempt < 2; ++attempt) {
        const uint32_t gen1 = spanGen_.load(std::memory_order_acquire);
        if (gen1 & 1u) return false;
        bool found = false;
        if (leafArenaEnd_ > leafArenaBegin_ && off >= leafArenaBegin_ && off < leafArenaEnd_) {
            found = search(leafSpans_.get(), leafSpanCount_.load(std::memory_order_acquire));
        } else {
            found = search(hotSpans_.get(), hotSpanCount_.load(std::memory_order_acquire)) ||
                    search(coldSpans_.get(), coldSpanCount_.load(std::memory_order_acquire));
        }
        if (spanGen_.load(std::memory_order_acquire) == gen1) return found;
        out = {};
    }
    return false;
}

bool Runtime::DescribeHostMemory(uintptr_t hostAddr, GuestMemLocation& out) const noexcept {
    out = {};
    if (memBaseAddr_ == 0) return false;
    // Dispatch table: [memBase - 1 GiB, memBase)
    if (memBaseAddr_ >= layout::kWindowSize && hostAddr >= memBaseAddr_ - layout::kWindowSize &&
        hostAddr < memBaseAddr_) {
        const uint32_t off = static_cast<uint32_t>(hostAddr - (memBaseAddr_ - layout::kWindowSize));
        out = {MemZone::DispatchTable, 0x80000000u | (off & ~3u)};
        return true;
    }
    if (hostAddr < memBaseAddr_) return false;
    const uint64_t delta = static_cast<uint64_t>(hostAddr - memBaseAddr_);
    if (delta < layout::kWindowSize + layout::kGuardSize) {
        const uint32_t off = static_cast<uint32_t>(delta) & layout::kWindowMask;
        if (off < layout::kMem1.viewBytes) {
            out = {MemZone::GuestRam, 0x80000000u | (off & (layout::kMem1.size - 1u))};
        } else if (off >= layout::kMem2.windowOffset &&
                   off < layout::kMem2.windowOffset + layout::kMem2.viewBytes) {
            out = {MemZone::GuestRam, 0x80000000u | off};
        } else if (off >= layout::kLockedCache.windowOffset &&
                   off < layout::kLockedCache.windowOffset + layout::kLockedCache.viewBytes) {
            out = {MemZone::GuestRam, 0xC0000000u | off};
        } else if (off >= layout::kMmioOffset && off < layout::kMmioOffset + layout::kMmioSize) {
            out = {MemZone::GuestMmio, 0xC0000000u | off};
        } else {
            out = {MemZone::GuestWindow, 0x80000000u | off};
        }
        return true;
    }
    const uint64_t polOff = static_cast<uint64_t>(layout::kPolicyOffset);
    if (delta >= polOff && delta < polOff + layout::kPolicySize) {
        out = {MemZone::PolicyMap, 0x80000000u | (static_cast<uint32_t>(delta - polOff) << layout::kPolicyShift)};
        return true;
    }
    const uint64_t dirtyOff = static_cast<uint64_t>(layout::kDirtyOffset);
    if (delta >= dirtyOff && delta < dirtyOff + layout::kDirtySize) {
        out = {MemZone::DirtyMap, 0x80000000u | (static_cast<uint32_t>(delta - dirtyOff) << layout::kDirtyShift)};
        return true;
    }
    const uint64_t codeOff = static_cast<uint64_t>(layout::kCodeMapOffset);
    if (delta >= codeOff && delta < codeOff + layout::kCodeMapSize) {
        out = {MemZone::CodeMap, 0x80000000u | (static_cast<uint32_t>(delta - codeOff) << 5)};
        return true;
    }
    return false;
}

POYO_NO_SANITIZE("address") size_t Runtime::WalkGuestFrames(const State& state, uintptr_t hostSp, GuestFrame* out,
                                                            size_t maxFrames) const noexcept {
    if (!out || maxFrames == 0) return 0;
    uintptr_t sp = hostSp != 0 ? hostSp : static_cast<uintptr_t>(state.scratch[abi::kSlotFrameSp]);
    const uintptr_t resetSp = static_cast<uintptr_t>(state.scratch[abi::kSlotResetSp]);
    if (sp == 0 || resetSp <= sp || (resetSp - sp) > (4u << 20)) return 0;
    if ((sp & 7u) != 0 || (resetSp & 7u) != 0) return 0;
    // resetSp is always aligned to the 16-byte guest frame boundary; align sp if interrupted mid-push/call.
    if (((resetSp - sp) & 15u) != 0) sp += 8;
    size_t count = 0;
    for (; sp < resetSp && count < maxFrames; sp += 16) {
        uintptr_t hostRet = 0;
        uint32_t retPc = 0;
#if POYO_HOST_X64
        std::memcpy(&hostRet, reinterpret_cast<const void*>(sp), sizeof hostRet);
        std::memcpy(&retPc, reinterpret_cast<const void*>(sp + 8), sizeof retPc);
#else
        std::memcpy(&retPc, reinterpret_cast<const void*>(sp), sizeof retPc);
        std::memcpy(&hostRet, reinterpret_cast<const void*>(sp + 8), sizeof hostRet);
#endif
        if (retPc == abi::kSentinelPc) break;
        CodeLocation loc;
        const uint32_t callerPc = DescribeHostCode(hostRet, loc) ? loc.entryPc : 0u;
        out[count++] = {retPc, hostRet, callerPc};
    }
    return count;
}

void Runtime::RegisterHostUnwind() noexcept {
    if (!exec_ || stubs_.trampEnd <= stubs_.trampCallBegin) return;
#if defined(_WIN32) && POYO_HOST_X64
    const uintptr_t base = reinterpret_cast<uintptr_t>(exec_->codeBase());
    constexpr uint32_t kTableBytes = 512;
    const uint32_t tableOff = exec_->AllocData(kTableBytes, 16);
    if (tableOff == ExecMemory::kNoSpace) return;
    uint8_t* const tablePtr = exec_->Data(tableOff);
    const uintptr_t tableAddr = reinterpret_cast<uintptr_t>(tablePtr);
    if (tableAddr < base || (tableAddr + kTableBytes - base) > 0xFFFFFFFFull || exec_->codeCapacity() > 0xFFFFFFFFull)
        return;
    // Preserve the unwind table across ResetData() without mutating stubs_.dataEnd (precompile workers compare
    // w.stubs.dataEnd == stubs_.dataEnd in SameStubs).
    dataResetOffset_ = exec_->dataUsed();

    auto rva = [&](const void* p) -> uint32_t { return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) - base); };
    constexpr DWORD kMaxWinEntries = 12;
    auto* entries = reinterpret_cast<RUNTIME_FUNCTION*>(tablePtr);
    uint8_t* next = tablePtr + kMaxWinEntries * sizeof(RUNTIME_FUNCTION);
    DWORD count = 0;
    auto writeInfo = [&](uint32_t allocBytes, const uint8_t* pushes, size_t pushCount) -> uint32_t {
        uint16_t codes[12]{};
        size_t n = 0;
        auto code = [&](uint8_t op, uint8_t info) {
            codes[n++] = static_cast<uint16_t>((static_cast<unsigned>(op) | (static_cast<unsigned>(info) << 4)) << 8);
        };
        if (allocBytes != 0) {
            if (allocBytes <= 128) {
                code(2 /*UWOP_ALLOC_SMALL*/, static_cast<uint8_t>(allocBytes / 8 - 1));
            } else {
                code(1 /*UWOP_ALLOC_LARGE*/, 0);
                codes[n++] = static_cast<uint16_t>(allocBytes / 8);
            }
        }
        for (size_t i = 0; i < pushCount; ++i) code(0 /*UWOP_PUSH_NONVOL*/, pushes[i]);
        uint8_t* const at = next;
        at[0] = 1;  // Version 1, no flags
        at[1] = 0;  // SizeOfProlog = 0 (applies across the entire function range)
        at[2] = static_cast<uint8_t>(n);
        at[3] = 0;  // No frame register
        std::memcpy(at + 4, codes, 2 * n);
        next += (4 + 2 * ((n + 1) & ~size_t{1}) + 3) & ~size_t{3};
        return rva(at);
    };
    auto add = [&](uint32_t begin, uint32_t end, uint32_t unwindRva) {
        if (begin < end && count < kMaxWinEntries) entries[count++] = {begin, end, unwindRva};
    };
    const uint32_t infoShadow32 = writeInfo(32, nullptr, 0);
    // Trampoline pushes: rbx(3), rbp(5), rdi(7), rsi(6), r12(12), r13(13), r14(14), r15(15), then sub rsp, 168 + push 8.
    static constexpr uint8_t kTrampPushes[8] = {15, 14, 13, 12, 6, 7, 5, 3};
    const uint32_t infoTramp = writeInfo(176, kTrampPushes, 8);
    const uint32_t infoRegion = writeInfo(8, nullptr, 0);
    const uint32_t infoHelper = stubs_.helperFrameBytes ? writeInfo(stubs_.helperFrameBytes, nullptr, 0) : 0;
    add(stubs_.compileCallBegin, stubs_.compileCallEnd, infoShadow32);
    add(stubs_.hookCallBegin, stubs_.hookCallEnd, infoShadow32);
    if (stubs_.leafFallbackCallEnd > stubs_.leafFallbackCallBegin)
        add(stubs_.leafFallbackCallBegin, stubs_.leafFallbackCallEnd, infoShadow32);
    if (infoHelper != 0 && stubs_.storeCallEnd > stubs_.storeCallBegin)
        add(stubs_.storeCallBegin, stubs_.storeCallEnd, infoHelper);
    if (infoHelper != 0 && stubs_.gqrCallEnd > stubs_.gqrCallBegin)
        add(stubs_.gqrCallBegin, stubs_.gqrCallEnd, infoHelper);
    add(stubs_.trampCallBegin, stubs_.trampEnd, infoTramp);
    if (leafArenaEnd_ > leafArenaBegin_) add(leafArenaBegin_, leafArenaEnd_, infoShadow32);
    const uint32_t regionStart = leafArenaEnd_ != 0 ? leafArenaEnd_ : stubs_.end;
    add(regionStart, static_cast<uint32_t>(exec_->codeCapacity()), infoRegion);
    std::sort(entries, entries + count,
              [](const RUNTIME_FUNCTION& a, const RUNTIME_FUNCTION& b) { return a.BeginAddress < b.BeginAddress; });
    unwind_ = std::make_unique<UnwindState>();
    unwind_->winEntries = entries;
    unwind_->registered = count != 0 && RtlAddFunctionTable(entries, count, static_cast<DWORD64>(base));
#elif (defined(__linux__) || defined(__APPLE__)) && (defined(__x86_64__) || defined(__aarch64__))
    unwind_ = std::make_unique<UnwindState>();
    auto addEh = [&](uint32_t begin, uint32_t end, uint32_t cfa, uint32_t retOff, bool saved) {
        if (begin >= end || unwind_->count >= 6) return;
        UnwindState::EhRecord& rec = unwind_->records[unwind_->count++];
        std::memset(rec.bytes, 0, sizeof rec.bytes);
        uint8_t* p = rec.bytes + 4;
        auto emitUleb128 = [&](uint32_t v) {
            do {
                uint8_t b = static_cast<uint8_t>(v & 0x7Fu);
                v >>= 7;
                if (v != 0) b |= 0x80u;
                *p++ = b;
            } while (v != 0);
        };
        *p++ = 0; *p++ = 0; *p++ = 0; *p++ = 0;  // CIE id = 0
        *p++ = 1;                                // version = 1
        *p++ = 0;                                // augmentation = ""
        *p++ = 1;                                // code alignment factor = 1
        *p++ = 0x78;                             // data alignment factor = -8 (SLEB128)
#if defined(__x86_64__)
        *p++ = 16;                               // return address register = rip
        *p++ = 0x0C; *p++ = 7; emitUleb128(cfa); // DW_CFA_def_cfa rsp, cfa
        *p++ = 0x80 | 16; emitUleb128(retOff);   // DW_CFA_offset rip, CFA - 8 * retOff
        if (saved) {
            // SysV trampoline pushes: rbx(3), rbp(6), r12(12), r13(13), r14(14), r15(15) at CFA - 16 .. CFA - 56.
            static constexpr uint8_t kRegs[6] = {3, 6, 12, 13, 14, 15};
            for (unsigned i = 0; i < 6; ++i) {
                *p++ = static_cast<uint8_t>(0x80 | kRegs[i]);
                *p++ = static_cast<uint8_t>(2 + i);
            }
        }
#else
        *p++ = 30;                                // return address register = x30 (LR)
        *p++ = 0x0C; *p++ = 31; emitUleb128(cfa); // DW_CFA_def_cfa sp(31), cfa
        *p++ = 0x80 | 30; emitUleb128(retOff);    // DW_CFA_offset x30, CFA - 8 * retOff
        if (saved) {
            // AArch64 trampoline frame (kFrame = 160): x29 at [sp+0] (CFA-160), x30 at [sp+8] (CFA-152),
            // x19..x28 at [sp+16..88] (CFA-144 .. CFA-72).
            *p++ = 0x80 | 29; emitUleb128(20);
            for (unsigned i = 0; i < 10; ++i) {
                *p++ = static_cast<uint8_t>(0x80 | (19 + i));
                emitUleb128(18 - i);
            }
        }
#endif
        while ((p - rec.bytes) % 8 != 0) *p++ = 0;  // DW_CFA_nop
        const uint32_t cieLen = static_cast<uint32_t>(p - rec.bytes) - 4;
        std::memcpy(rec.bytes, &cieLen, 4);
        uint8_t* const fde = p;
        const uint32_t fdeLen = 4 + 8 + 8;
        std::memcpy(fde, &fdeLen, 4);
        const uint32_t ciePtr = static_cast<uint32_t>(fde + 4 - rec.bytes);
        std::memcpy(fde + 4, &ciePtr, 4);
        const uint64_t pcBegin = static_cast<uint64_t>(codeBaseAddr_ + begin);
        const uint64_t pcRange = static_cast<uint64_t>(end - begin);
        std::memcpy(fde + 8, &pcBegin, 8);
        std::memcpy(fde + 16, &pcRange, 8);
        // fde + 24 .. 27: 0 terminator
#if defined(__APPLE__) || !defined(__GLIBC__)
        rec.handle = fde;
#else
        rec.handle = rec.bytes;
#endif
        __register_frame(rec.handle);
    };
#if defined(__x86_64__)
    // Guest 16-byte frame layout on x86-64: [rsp+0] = host_ret, [rsp+8] = retpc.
    // Using CFA = rsp + 16 and rip = *(CFA - 16) = *(rsp + 0) unwinds BOTH direct JIT crashes AND C++ callbacks
    // (compileStub / hookStub / leafHookFallback / EmitLeafHookStub), advancing rsp past retpc into the caller frame.
    // The outermost guest frame skips trampoline's pushed kSentinelPc too, leaving trampoline at CFA = rsp + 64.
    addEh(0, stubs_.trampCallBegin, 16, 2, false);
    addEh(stubs_.trampCallBegin, stubs_.trampEnd, 64, 1, true);
    if (stubs_.helperFrameBytes != 0) {
        addEh(stubs_.storeCallBegin, stubs_.storeCallEnd, stubs_.helperFrameBytes + 8u, 1, false);
        addEh(stubs_.gqrCallBegin, stubs_.gqrCallEnd, stubs_.helperFrameBytes + 8u, 1, false);
    }
    addEh(stubs_.end, static_cast<uint32_t>(exec_->codeCapacity()), 16, 2, false);
#else
    // Guest 16-byte frame layout on AArch64: [sp+0] = retpc, [sp+8] = saved x30.
    // CFA = sp + 16 and x30 = *(CFA - 8) = *(sp + 8) unwinds every region, stub, and leaf hook past retpc;
    // the outermost guest frame skips trampoline's sentinel frame too, leaving trampoline at CFA = sp + 160.
    addEh(0, stubs_.trampCallBegin, 16, 1, false);
    addEh(stubs_.trampCallBegin, stubs_.trampEnd, 160, 19, true);
    if (stubs_.helperFrameBytes != 0) {
        // kStubStore* / kStubGqrWrite: SP -= helperFrameBytes, x30 saved at [SP + 96] = CFA - (helperFrameBytes - 96).
        const uint32_t lrOff = (stubs_.helperFrameBytes - 96u) / 8u;
        addEh(stubs_.storeCallBegin, stubs_.storeCallEnd, stubs_.helperFrameBytes, lrOff, false);
        addEh(stubs_.gqrCallBegin, stubs_.gqrCallEnd, stubs_.helperFrameBytes, lrOff, false);
    }
    addEh(stubs_.end, static_cast<uint32_t>(exec_->codeCapacity()), 16, 1, false);
#endif
#endif
}

void Runtime::UnregisterHostUnwind() noexcept {
    if (!unwind_) return;
#if defined(_WIN32) && POYO_HOST_X64
    if (unwind_->registered && unwind_->winEntries) RtlDeleteFunctionTable(unwind_->winEntries);
#elif (defined(__linux__) || defined(__APPLE__)) && (defined(__x86_64__) || defined(__aarch64__))
    for (size_t i = 0; i < unwind_->count; ++i)
        if (unwind_->records[i].handle) __deregister_frame(unwind_->records[i].handle);
#endif
    unwind_.reset();
}

EngineStats GetEngineStats(const Engine& engine) noexcept {
    const Runtime& r = static_cast<const Runtime&>(engine);
    const EngineCounters c = r.counters();
    EngineStats s;
    s.native = r.native();
    s.nativeRegions = c.nativeRegions;
    s.irRegions = c.irRegions;
    s.invalidated = c.invalidated;
    s.reclaims = c.reclaims;
    s.irFallbacks = c.irFallbacks;
    s.shrinks = c.shrinks;
    s.worldStops = c.worldStops;
    s.framesRewritten = c.framesRewritten;
    s.lastWorldStopNs = c.lastWorldStopNs;
    s.maxWorldStopNs = c.maxWorldStopNs;
    return s;
}

}  // namespace rt
}  // namespace poyo
