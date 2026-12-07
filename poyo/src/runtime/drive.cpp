// Poyo runtime: execution. Run / Call set up an Entry, then either enter compiled code through the trampoline
// (native mode) or run regions in the IR interpreter (IR mode, or native mode's stand-in for regions without native
// code), and turn exits into RunResults. Also the C entry points of jit_abi.h.
#include "runtime/runtime.h"

#include "base/base.h"
#include "ir/ir_interp.h"
#include "isa/fpenv.h"
#include "mem/guest_map.h"
#include "runtime/jit_abi.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#if defined(__SANITIZE_THREAD__)
#define POYO_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define POYO_TSAN 1
#endif
#endif

#if !defined(POYO_TSAN) && defined(__linux__) && defined(__has_include)
#if __has_include(<linux/membarrier.h>)
#include <linux/membarrier.h>
#include <sys/syscall.h>
#include <unistd.h>
#define POYO_USE_LINUX_MEMBARRIER 1
#endif
#elif !defined(POYO_TSAN) && defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define POYO_USE_WIN_MEMBARRIER 1
#endif

namespace poyo::rt {
namespace {

bool HasAsymBarrier() noexcept {
#if defined(POYO_USE_LINUX_MEMBARRIER)
    static const bool supported = [] {
        const long cmds = ::syscall(SYS_membarrier, MEMBARRIER_CMD_QUERY, 0);
        if (cmds < 0 || (cmds & MEMBARRIER_CMD_PRIVATE_EXPEDITED) == 0) return false;
        return ::syscall(SYS_membarrier, MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0) == 0;
    }();
    return supported;
#elif defined(POYO_USE_WIN_MEMBARRIER)
    return true;
#else
    return false;
#endif
}

// Dead IR regions are freed at the end of an activation; a guest that never leaves Run frees them at an IR dispatch
// once this many have piled up (those an IR frame still holds stay).
constexpr size_t kRetiredLimit = 1024;
// The trampoline-managed scratch slots an activation saves and restores (nested Run / Call from a hook),
// including kSlotFlags and kSlotFrameSp so nested activations do not clobber outer WalkGuestFrames state.
constexpr uint32_t kSavedSlots = abi::kSlotFrameSp + 1;

ExitKind MapReason(uint64_t reason) noexcept {
    switch (static_cast<ir::ExitReason>(reason & 0xFF)) {
        case ir::ExitReason::Syscall: return ExitKind::Syscall;
        case ir::ExitReason::Rfi: return ExitKind::Rfi;
        case ir::ExitReason::Trap: return ExitKind::Trap;
        case ir::ExitReason::Invalid: return ExitKind::Invalid;
        case ir::ExitReason::Breakpoint: return ExitKind::Stopped;
        case ir::ExitReason::Idle: return ExitKind::Idle;
        case ir::ExitReason::FpUnavailable: return ExitKind::FpUnavailable;
        case ir::ExitReason::None: break;
    }
    Fatal("Poyo: host exit without a reason (%u)", static_cast<unsigned>(reason & 0xFF));
}

RunResult Result(ExitKind kind) noexcept {
    RunResult r;
    r.kind = kind;
    return r;
}

// Tracks the innermost live Entry on the current host thread so nested same-State Enter() calls can verify that
// s.scratch[kSlotRuntime] points to a live outer activation on this thread without ever dereferencing a stale or
// copied pointer (including across fiber switches or AbandonState).
thread_local Entry* t_activeEntry = nullptr;

}  // namespace

RunResult Runtime::Call(State& state, uint32_t pc) noexcept { return Enter(state, pc, true); }
RunResult Runtime::Run(State& state, uint32_t pc) noexcept { return Enter(state, pc, false); }

void Runtime::AbandonState(const State& state) noexcept {
    bool lastActive = false;
    {
        std::lock_guard<SpinLock> lock(activeMu_);
        for (Entry* cur = activations_; cur;) {
            Entry* const next = cur->nextActive;
            if (cur->state == &state) {
                if (t_activeEntry == cur) t_activeEntry = nullptr;
                for (Entry* n = cur->nested.load(std::memory_order_acquire); n; n = n->prevNested) {
                    if (t_activeEntry == n) t_activeEntry = nullptr;
                    if (n->releaseIr) {
                        n->releaseIr(n->releaseIrCtx);
                        n->releaseIr = nullptr;
                        n->releaseIrCtx = nullptr;
                    }
                }
                cur->nested.store(nullptr, std::memory_order_release);
                if (cur->releaseIr) {
                    cur->releaseIr(cur->releaseIrCtx);
                    cur->releaseIr = nullptr;
                    cur->releaseIrCtx = nullptr;
                }
                UnregisterActivationLocked(*cur);
                const uint32_t n = active_.load(std::memory_order_relaxed) - 1u;
                active_.store(n, n == 0u ? std::memory_order_seq_cst : std::memory_order_relaxed);
                if (n == 0u) lastActive = true;
            }
            cur = next;
        }
    }
    if ((lastActive || !backend_) && cleanupPending_.load(std::memory_order_seq_cst)) {
        auto lock = LockForeground();
        if (active_.load(std::memory_order_seq_cst) == 0) {
            PruneHookSnapsLocked();
            if (reclaimPending_) ReclaimLocked();
            else if (!retired_.empty()) FreeRetiredLocked();
        }
    }
}

uint32_t Runtime::ExitWith(Entry& e, State& s, Pending why, uint32_t pc) noexcept {
    e.pending = why;
    s.pc = pc;
    return stubs_.exitStub;
}

RunResult Runtime::Enter(State& s, uint32_t pc, bool call) noexcept {
    uint64_t saved[kSavedSlots];
    std::memcpy(saved, s.scratch, sizeof saved);
    // The pipe slots too (a nested activation from a hook: the outer one's buffer was drained before the hook).
    const uint64_t savedPipe[2] = {s.scratch[abi::kSlotPipeCursor], s.scratch[abi::kSlotPipeLimit]};

    Entry e;
    e.rt = this;
    e.state = &s;
    e.bus = MakeBus(&e, true);
    e.epoch = stopEpoch_.load(std::memory_order_acquire);
    const uintptr_t sp = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
    const uint64_t stackBudget = std::max<uint64_t>(options_.hostStackBudget, 16u << 10);
    e.stackLimit = sp > stackBudget ? sp - stackBudget : 0;
    s.scratch[abi::kSlotRuntime] = reinterpret_cast<uint64_t>(&e);
    s.scratch[abi::kSlotBus] = reinterpret_cast<uint64_t>(&e.bus);
    s.scratch[abi::kSlotStackLimit] = e.stackLimit;
    s.scratch[abi::kSlotFlags] = 0;
    PipeBegin(e);
    Entry* const prevThreadEntry = t_activeEntry;
    Entry* const outer = reinterpret_cast<Entry*>(saved[abi::kSlotRuntime]);
    const bool isNested = (outer != nullptr && outer == prevThreadEntry && outer->rt == this && outer->state == &s);
    if (isNested) {
        Entry* const root = outer->root;
        e.root = root;
        e.prevNested = root->nested.load(std::memory_order_relaxed);
        root->nested.store(&e, std::memory_order_release);
    } else {
        e.root = &e;
        std::lock_guard<SpinLock> lock(activeMu_);
        RegisterActivationLocked(e);
        active_.store(active_.load(std::memory_order_relaxed) + 1u, std::memory_order_release);
    }
    t_activeEntry = &e;
    if (call) s.lr = abi::kSentinelPc;

    RunResult result;
    {
        isa::FpEnvScope fp(s.fpscr);
        if (backend_) {
            result = DriveNative(e, s, pc);
        } else {
            uint32_t unusedPc = 0;
            bool unusedOriginal = false;
            IrLoop(e, s, pc, false, &result, &unusedPc, &unusedOriginal);
        }
    }
    PipeDrain(e);  // the embedder looks after Run / Call returns (engine.h ordering rule)

    t_activeEntry = prevThreadEntry;
    bool lastActive = false;
    if (isNested) {
        e.root->nested.store(e.prevNested, std::memory_order_release);
        // Asymmetric barrier paired with ReclaimWorldLocked: ensures no concurrent world-stop walk is still reading
        // `e` before its stack frame unwinds.
        if (ObserveReclaimingFast()) [[unlikely]] {
            std::lock_guard<SpinLock> lock(activeMu_);
        }
    } else {
        std::lock_guard<SpinLock> lock(activeMu_);
        UnregisterActivationLocked(e);
        const uint32_t n = active_.load(std::memory_order_relaxed) - 1u;
        active_.store(n, n == 0u ? std::memory_order_seq_cst : std::memory_order_relaxed);
        lastActive = (n == 0u);
    }
    if ((lastActive || !backend_) && cleanupPending_.load(std::memory_order_seq_cst)) {
        auto lock = LockForeground();
        if (active_.load(std::memory_order_seq_cst) == 0) {
            // No activation left anywhere: safe to prune retired hook snapshots and reclaim arenas.
            PruneHookSnapsLocked();
            if (reclaimPending_) ReclaimLocked();
            else if (!retired_.empty()) FreeRetiredLocked();
        } else if (!retired_.empty()) {
            FreeRetiredLocked();
        }
    }
    std::memcpy(s.scratch, saved, sizeof saved);
    s.scratch[abi::kSlotPipeCursor] = savedPipe[0];
    s.scratch[abi::kSlotPipeLimit] = savedPipe[1];
    return result;
}

POYO_NO_SANITIZE("function") uint32_t Runtime::EnterNative(Entry& e, State& s, uint32_t pc,
                                                           uint32_t offset) noexcept {
    s.scratch[abi::kSlotStackLimit] = e.stackLimit;
    s.pc = pc;  // the trampoline enters with NPC = State::pc (the hook stub reads it)
    const uint32_t status = trampoline_(&s, memory_->base(), offset);
    // Out of compiled code: the activation's frames are gone (the exit stub dropped them).
    s.scratch[abi::kSlotResetSp] = 0;
    s.scratch[abi::kSlotFrameSp] = 0;
    e.hasFrames.store(0, std::memory_order_release);
    LeaveCodeFast(e);
    return status;
}

uint32_t Runtime::DriveLookup(Entry& e, State& s, uint32_t pc, bool original, HookEntry* hookOut) noexcept {
    // Lock-free fast path for already-compiled regions and registered hooks (avoids mutex_ on HLE -> guest Call bursts).
    // Establish inCode == 1 via TryEnterCodeFast BEFORE reading DispatchEntry / hookSnap_ so a concurrent
    // ReclaimWorldLocked cannot recycle the code arena, rewrite frames, or free hookSnaps_ underneath us.
    if (!original && !StopRequested(e) && !reclaiming_.load(std::memory_order_relaxed)) {
        const uint32_t aligned = pc & ~3u;
        if (aligned == abi::kSentinelPc) return stubs_.sentinelStub;
        if (guest::IsFetchable(aligned) && TryEnterCodeFast(e, s)) {
            const uint32_t canon = guest::Canonical(aligned);
            const uint32_t offset = ObserveOffset(memory_->DispatchEntry(canon));
            HookEntry tmp{nullptr, nullptr, false};
            const HookSnapshot* snap = hookSnap_.load(std::memory_order_acquire);
            const bool isHooked = snap && snap->Find(canon, &tmp) && tmp.fn != nullptr;
            if (isHooked) {
                if (hookOut) *hookOut = tmp;
                LeaveCodeFast(e);
                return stubs_.hookStub;
            }
            if (offset != 0 && offset != stubs_.hookStub && offset != stubs_.sentinelStub) {
                e.hasFrames.store(1, std::memory_order_release);
                return offset;
            }
            LeaveCodeFast(e);
        }
    }
    auto lock = LockForeground();
    WaitWorldLocked(lock);
    const uint32_t offset = original ? OriginalLocked(lock, e, s, pc) : LookupLocked(lock, e, s, pc, /*fromDrive=*/true);
    if (e.pending == Pending::None && offset != stubs_.sentinelStub && offset != stubs_.hookStub) {
        // Region code: the caller enters the trampoline at it. Its frames count from now on (their bounds are
        // recorded at the first C++ boundary, and nobody looks at them before: inCode).
        e.hasFrames.store(1, std::memory_order_release);
        EnterCodeLocked(e);
    }
    return offset;
}

bool Runtime::CallHook(Entry& e, State& s, uint32_t pc, HookResult* result, const HookEntry* prefetched) noexcept {
    HookEntry hook{nullptr, nullptr};
    if (prefetched && prefetched->fn) {
        hook = *prefetched;
    } else {
        auto lock = LockForeground();
        if (const HookEntry* h = FindHookLocked(guest::Canonical(pc) & ~3u)) hook = *h;
    }
    if (!hook.fn) return false;
    PipeDrain(e);
    s.pc = pc & ~3u;
    *result = hook.fn(s, hook.user);
    isa::ApplyFpscr(s.fpscr);  // the hook may have changed FPSCR or run guest code that did
    return true;
}

RunResult Runtime::DriveNative(Entry& e, State& s, uint32_t pc) noexcept {
    uint32_t next = pc;
    bool original = false;  // run the RunOriginal region of the hooked pc `next`
    for (;;) {
        e.pending = Pending::None;
        HookEntry prefetched{nullptr, nullptr};
        const uint32_t offset = DriveLookup(e, s, next, original, &prefetched);
        original = false;
        if (e.pending == Pending::None) {
            // The trampoline is only ever entered at region code: a hook or the sentinel reached from C++ is handled
            // here (no guest frame exists yet, so the hook's implicit return is a dispatch to LR).
            if (offset == stubs_.sentinelStub) return Result(ExitKind::Returned);
            if (offset == stubs_.hookStub) {
                HookResult hr = HookResult::Return;
                if (!CallHook(e, s, next, &hr, prefetched.fn ? &prefetched : nullptr)) continue;  // cleared meanwhile
                switch (hr) {
                    case HookResult::Return: next = s.lr; break;
                    case HookResult::ContinueAt: next = s.pc; break;
                    case HookResult::RunOriginal: original = true; break;
                    case HookResult::Exit: return Result(ExitKind::HookExit);
                }
                continue;
            }
            const uint32_t status = EnterNative(e, s, next, offset);
            if (e.pending == Pending::None) {
                switch (status) {
                    case abi::kStatusReturned: return Result(ExitKind::Returned);
                    case abi::kStatusHostExit: return Result(MapReason(s.scratch[abi::kSlotExitReason]));
                    case abi::kStatusStop: return Result(ExitKind::Stopped);
                    default: Fatal("Poyo: unknown exit status %u", status);
                }
            }
        }
        // Back in C++ with no compiled frame of this activation on the stack.
        switch (e.pending) {
            case Pending::Stop: return Result(ExitKind::Stopped);
            case Pending::HookExit: return Result(ExitKind::HookExit);
            case Pending::Invalid: return Result(ExitKind::Invalid);
            case Pending::RunIr:
            case Pending::RunIrOriginal: {
                RunResult r;
                if (IrLoop(e, s, s.pc, e.pending == Pending::RunIrOriginal, &r, &next, &original)) return r;
                break;
            }
            case Pending::None: break;
        }
    }
}

bool Runtime::IrLoop(Entry& e, State& s, uint32_t pc, bool original, RunResult* result, uint32_t* nativePc,
                     bool* nativeOriginal) noexcept {
    // The explicit guest call stack mirrors the native host return stack: a call pushes {caller, continuation,
    // return pc}; a return to the top frame's pc pops it and resumes the continuation if its region is still valid
    // (else dispatches to the return pc); any other return dispatches to its target and leaves the frame (stale, as
    // natively); past the depth the host stack budget allows, the stack resets. Every frame and `cur` hold a
    // reference to their region (Region::irRefs): a dead region is freed only once nobody holds it, whichever
    // activation (also one suspended in a hook on another fiber) the frame belongs to.
    struct Frame {
        Region* region;
        ir::BlockId cont;
        uint32_t retPc;
    };
    std::vector<Frame> stack;
    const size_t maxDepth = options_.hostStackBudget / 16 > 0 ? options_.hostStackBudget / 16 : 1;
    ir::IrInterpOptions opts;
    opts.maxSteps = ~uint64_t{0};
    // ir::Op::RegionValid (checks around inlined calls): the running region's liveness, and for a poll no stop.
    struct ValidCtx {
        const Runtime* rt;
        const Entry* e;
        const Region* region;
    } validCtx{this, &e, nullptr};
    opts.valid = [](void* user, bool poll) {
        const ValidCtx& c = *static_cast<const ValidCtx*>(user);
        return c.region->alive.load(std::memory_order_acquire) != 0 && !(poll && c.rt->StopRequested(*c.e));
    };
    opts.validUser = &validCtx;

    Region* cur = nullptr;
    ir::BlockId start = 0;
    const auto release = [](Region* r) { r->irRefs.fetch_sub(1, std::memory_order_release); };
    const auto dropStack = [&] {
        for (const Frame& f : stack) release(f.region);
        stack.clear();
    };
    struct IrCleanupGuard {
        Entry& entry;
        std::vector<Frame>& frames;
        Region*& curRef;
        static void ReleaseAll(void* ctx) noexcept {
            auto* self = static_cast<IrCleanupGuard*>(ctx);
            for (const Frame& f : self->frames) f.region->irRefs.fetch_sub(1, std::memory_order_release);
            self->frames.clear();
            if (self->curRef) {
                self->curRef->irRefs.fetch_sub(1, std::memory_order_release);
                self->curRef = nullptr;
            }
        }
        IrCleanupGuard(Entry& e_, std::vector<Frame>& f_, Region*& c_) noexcept
            : entry(e_), frames(f_), curRef(c_) {
            entry.releaseIr = &ReleaseAll;
            entry.releaseIrCtx = this;
        }
        ~IrCleanupGuard() noexcept {
            entry.releaseIr = nullptr;
            entry.releaseIrCtx = nullptr;
        }
    } irGuard{e, stack, cur};
    const auto finish = [&](ExitKind kind) {
        dropStack();
        e.current = kNil;
        *result = Result(kind);
        return true;
    };
    // A guest return to `target` (blr, or a hook's implicit one): resumes a matching frame or dispatches.
    const auto doReturn = [&](uint32_t target) {
        target &= ~3u;
        if (!stack.empty() && stack.back().retPc == target) {
            const Frame f = stack.back();
            stack.pop_back();
            if (f.region->alive.load(std::memory_order_acquire)) {
                cur = f.region;  // the frame's reference moves to cur
                start = f.cont;
                return;
            }
            release(f.region);
        }
        pc = target;
    };
    const auto findOrBuild = [&](bool allowNative) {
        return original ? FindOrBuildOriginalLocked(pc, allowNative) : FindOrBuildLocked(pc, allowNative);
    };

    for (;;) {
        if (!cur) {
            pc &= ~3u;
            if (!guest::IsFetchable(pc)) {  // as natively (jit_abi.h "fetch exit"): an Invalid exit at pc
                s.pc = pc;
                return finish(ExitKind::Invalid);
            }
            const uint32_t canon = guest::Canonical(pc);
            if (pc == abi::kSentinelPc) return finish(ExitKind::Returned);
            if (StopRequested(e)) {
                s.pc = pc;
                return finish(ExitKind::Stopped);
            }
            HookEntry hook{nullptr, nullptr};
            {
                // No compiled code of this activation runs here (IR frames are C++ data holding references): a
                // boundary, where a pending reclaim may run.
                auto lock = LockForeground();
                WaitWorldLocked(lock);
                if (reclaimPending_) {
                    ReclaimWorldLocked(lock);
                } else if (retired_.size() >= kRetiredLimit) {
                    FreeRetiredLocked();
                }
                if (original && !FindHookLocked(canon)) original = false;  // cleared meanwhile: the guest code runs
                if (const HookEntry* h = original ? nullptr : FindHookLocked(canon)) {
                    hook = *h;
                } else {
                    if (backend_) GqrSyncLocked(s);  // sync before potentially compiling a native region
                    Region* r = findOrBuild(backend_ != nullptr);
                    if (!r) {  // the arena just filled up: reclaim it at this boundary
                        ReclaimWorldLocked(lock);
                        if (backend_) GqrSyncLocked(s);
                        r = findOrBuild(true);
                        if (!r) r = findOrBuild(false);
                    }
                    if (r->codeOffset != kNoCode) {
                        dropStack();
                        e.current = kNil;
                        *nativePc = pc;
                        *nativeOriginal = original;
                        return false;
                    }
                    r->irRefs.fetch_add(1, std::memory_order_relaxed);
                    cur = r;
                    start = 0;
                    original = false;
                }
            }
            if (hook.fn) {
                PipeDrain(e);
                s.pc = pc;
                const HookResult hr = hook.fn(s, hook.user);
                isa::ApplyFpscr(s.fpscr);  // the hook may have changed FPSCR or run guest code that did
                switch (hr) {
                    case HookResult::Return: doReturn(s.lr); break;
                    case HookResult::ContinueAt: pc = s.pc; break;
                    case HookResult::RunOriginal: original = true; break;
                    case HookResult::Exit: return finish(ExitKind::HookExit);
                }
                continue;
            }
        }
        Region* const from = cur;
        e.current = from->id;
        validCtx.region = from;
        const ir::IrResult r = ir::RunIr(*from->fn, s, e.bus, start, opts);
        cur = nullptr;
        switch (r.kind) {
            case ir::IrExitKind::Exit:
            case ir::IrExitKind::ExitIndirect:
                release(from);
                pc = r.target;
                break;
            case ir::IrExitKind::Return:
                release(from);
                doReturn(r.target);
                break;
            case ir::IrExitKind::Call:
            case ir::IrExitKind::CallIndirect:
                if (stack.size() >= maxDepth) dropStack();
                stack.push_back({from, r.cont, r.retPc});  // from's reference moves to the frame
                pc = r.target;
                break;
            case ir::IrExitKind::HostExit:
                release(from);
                return finish(MapReason(static_cast<uint64_t>(r.reason)));
            case ir::IrExitKind::StepLimit: Fatal("Poyo: IR step limit at %08X", s.pc);
        }
    }
}

uint32_t Runtime::LookupLocked(std::unique_lock<std::mutex>& lock, Entry& e, State& s, uint32_t pc,
                               bool fromDrive) noexcept {
    pc &= ~3u;
    // Only [0x80000000, 0xA0000000) is fetchable (guest_map.h IsFetchable); a region is keyed by canonical pc and
    // computes absolute pcs from the view it was built for, so no other view may reach one. Compiled code checks its
    // own dispatches; this covers entries from C++ (Run / Call, hook results).
    if (!guest::IsFetchable(pc)) return ExitWith(e, s, Pending::Invalid, pc);
    const uint32_t canon = guest::Canonical(pc);
    if (pc == abi::kSentinelPc) return stubs_.sentinelStub;
    // Under the lock: RequestStop bumps the epoch before it unpublishes (under the lock), so either this lookup sees
    // the new epoch or its publication below is undone by RequestStop.
    if (StopRequested(e)) return ExitWith(e, s, Pending::Stop, pc);
    // A Flush (or a full arena met by a Precompile install) asked for the memory: reclaim at this boundary.
    if (reclaimPending_) ReclaimWorldLocked(lock);
    // Sync State's GQRs under this lock hold (after any wait / reclaim, before FindOrBuildLocked and EnterCodeLocked)
    // so there is no window between verifying GQRs and counting this activation in running_ (gqr.cpp).
    GqrSyncLocked(s);
    if (HookEntry* h = FindHookLocked(canon)) {
        const uint32_t target = PublishHookLocked(canon, *h);
        return fromDrive ? stubs_.hookStub : target;
    }
    Region* r = FindOrBuildLocked(pc, true);
    if (!r) {
        // The code arena is full: reclaim it here (every activation's frames included) and compile again.
        ReclaimWorldLocked(lock);
        GqrSyncLocked(s);  // ReclaimWorldLocked dropped lock while waiting for other running activations
        r = FindOrBuildLocked(pc, true);
        if (!r) r = FindOrBuildLocked(pc, false);  // cannot happen (an empty arena takes any region after shrinks)
    }
    if (r->codeOffset != kNoCode) {
        PublishLocked(canon, r->codeOffset);
        return r->codeOffset;
    }
    return ExitWith(e, s, Pending::RunIr, pc);
}

uint32_t Runtime::OriginalLocked(std::unique_lock<std::mutex>& lock, Entry& e, State& s, uint32_t pc) noexcept {
    pc &= ~3u;
    if (!FindHookLocked(guest::Canonical(pc))) return LookupLocked(lock, e, s, pc);  // cleared: the guest code runs
    if (StopRequested(e)) return ExitWith(e, s, Pending::Stop, pc);
    if (reclaimPending_) ReclaimWorldLocked(lock);
    GqrSyncLocked(s);
    Region* r = FindOrBuildOriginalLocked(pc, true);
    if (!r) {
        ReclaimWorldLocked(lock);
        GqrSyncLocked(s);
        r = FindOrBuildOriginalLocked(pc, true);
        if (!r) r = FindOrBuildOriginalLocked(pc, false);
    }
    s.pc = pc;  // the hook stub continues with NPC = State::pc
    if (r->codeOffset != kNoCode) return r->codeOffset;
    return ExitWith(e, s, Pending::RunIrOriginal, pc);
}

uint32_t Runtime::LookupFromCode(Entry& e, State& s, uint32_t pc) noexcept {
    // The frames' bounds first, then the lock: a reclaiming thread reads them once this activation stopped running.
    e.topSp = static_cast<uintptr_t>(s.scratch[abi::kSlotFrameSp]);
    e.resetSp = static_cast<uintptr_t>(s.scratch[abi::kSlotResetSp]);
    auto lock = LockForeground();
    LeaveCodeLocked(lock, e);
    const uint32_t offset = LookupLocked(lock, e, s, pc);
    EnterCodeLocked(e);  // also for the exit stub: the frames exist until the trampoline returns
    return offset;
}

uint32_t Runtime::HookFromCode(Entry& e, State& s, uint32_t pc) noexcept {
    pc &= ~3u;
    const uint32_t canon = guest::Canonical(pc);
    HookEntry hook{nullptr, nullptr, false};
    const HookSnapshot* snap = hookSnap_.load(std::memory_order_acquire);
    if (snap && snap->Find(canon, &hook) && hook.leaf) {
        // Pure leaf hook: cannot call into Engine, switch fibers, or modify GQR / FPSCR. Stays counted in running_
        // when returning HookResult::Return, avoiding both seq_cst atomic RMWs, FPSCR reload and GQR verification.
        if (pipe_ && reinterpret_cast<uint8_t*>(s.scratch[abi::kSlotPipeCursor]) != e.pipe) PipeDrain(e);
        s.pc = pc;
        const HookResult result = hook.fn(s, hook.user);
        if (result == HookResult::Return) return 0;  // guest return
        // Rare RunOriginal / ContinueAt / Exit fallback: leave code under the lock and resolve normally.
        e.topSp = static_cast<uintptr_t>(s.scratch[abi::kSlotFrameSp]);
        e.resetSp = static_cast<uintptr_t>(s.scratch[abi::kSlotResetSp]);
        auto lock = LockForeground();
        LeaveCodeLocked(lock, e);
        return FinishHookLocked(lock, e, s, pc, result, /*syncGqr=*/false);
    }
    e.topSp = static_cast<uintptr_t>(s.scratch[abi::kSlotFrameSp]);
    e.resetSp = static_cast<uintptr_t>(s.scratch[abi::kSlotResetSp]);
    // Lock-free leave of compiled code (asymmetric barrier paired with ReclaimWorldLocked).
    LeaveCodeFast(e);
    if (!hook.fn) {
        // Hook was cleared (or snapshot raced with SetHook): take the lock and resolve canonically.
        auto lock = LockForeground();
        WaitWorldLocked(lock);
        if (const HookEntry* h = FindHookLocked(canon)) {
            hook = *h;
        } else {
            s.pc = pc;
            const uint32_t offset = LookupLocked(lock, e, s, pc);
            EnterCodeLocked(e);
            return offset;
        }
    }
    // Outside the lock and outside compiled code: the hook may run nested activations, switch fibers, set hooks and
    // flush; any of them may reclaim code memory, after which this activation's frames return through dispatch.
    if (pipe_ && reinterpret_cast<uint8_t*>(s.scratch[abi::kSlotPipeCursor]) != e.pipe) PipeDrain(e);
    s.pc = pc;
    const HookResult result = hook.fn(s, hook.user);
    isa::ApplyFpscr(s.fpscr);
    // Lock-free return / ContinueAt fast paths: asymmetric barrier handshake with ReclaimWorldLocked + seqlock GQR check.
    if (result == HookResult::Return && TryEnterCodeFast(e, s)) return 0;  // guest return
    if (result == HookResult::ContinueAt && !StopRequested(e) && !reclaiming_.load(std::memory_order_relaxed)) {
        const uint32_t to = s.pc & ~3u;
        if (guest::IsFetchable(to) && TryEnterCodeFast(e, s)) {
            const uint32_t toCanon = guest::Canonical(to);
            const uint32_t offset = ObserveOffset(memory_->DispatchEntry(toCanon));
            if (offset != 0 && offset != stubs_.hookStub && offset != stubs_.sentinelStub) {
                HookEntry tmp{nullptr, nullptr, false};
                const HookSnapshot* curSnap = hookSnap_.load(std::memory_order_acquire);
                if (!curSnap || !curSnap->Find(toCanon, &tmp)) {
                    s.pc = to;
                    return offset;
                }
            }
            LeaveCodeFast(e);
        }
    }
    auto lock = LockForeground();
    WaitWorldLocked(lock);
    return FinishHookLocked(lock, e, s, pc, result, /*syncGqr=*/true);
}

uint32_t Runtime::LeafHookFallbackFromCode(Entry& e, State& s, uint32_t pc, uint32_t hookResult) noexcept {
    e.topSp = static_cast<uintptr_t>(s.scratch[abi::kSlotFrameSp]);
    e.resetSp = static_cast<uintptr_t>(s.scratch[abi::kSlotResetSp]);
    auto lock = LockForeground();
    LeaveCodeLocked(lock, e);
    return FinishHookLocked(lock, e, s, pc & ~3u, static_cast<HookResult>(hookResult), /*syncGqr=*/false);
}

uint32_t Runtime::FinishHookLocked(std::unique_lock<std::mutex>& lock, Entry& e, State& s, uint32_t pc,
                                   HookResult result, bool syncGqr) noexcept {
    uint32_t offset = 0;  // a guest return
    switch (result) {
        case HookResult::Return:
            // Sync under the same lock hold as EnterCodeLocked: the hook (or another fiber while suspended) may have
            // changed State's GQRs or gqr_ (gqr.cpp).
            if (syncGqr) GqrSyncLocked(s);
            break;
        case HookResult::ContinueAt: {
            const uint32_t to = s.pc & ~3u;
            offset = LookupLocked(lock, e, s, to);
            if (e.pending == Pending::None) s.pc = to;  // the hook stub continues with NPC = State::pc
            break;
        }
        case HookResult::RunOriginal: offset = OriginalLocked(lock, e, s, pc); break;
        case HookResult::Exit:
        default:
            e.pending = Pending::HookExit;
            offset = stubs_.exitStub;
            break;
    }
    EnterCodeLocked(e);
    return offset;
}

// ---------------------------------------------------------------------------------------------------------------
// Reclamation (jit_abi.h "Reclamation")

void Runtime::RegisterActivationLocked(Entry& e) noexcept {
    e.prevActive = nullptr;
    e.nextActive = activations_;
    if (activations_) activations_->prevActive = &e;
    activations_ = &e;
}

void Runtime::UnregisterActivationLocked(Entry& e) noexcept {
    (e.prevActive ? e.prevActive->nextActive : activations_) = e.nextActive;
    if (e.nextActive) e.nextActive->prevActive = e.prevActive;
    e.prevActive = e.nextActive = nullptr;
}

void Runtime::AsymBarrierSlow() noexcept {
    if (HasAsymBarrier()) {
#if defined(POYO_USE_LINUX_MEMBARRIER)
        ::syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0);
#elif defined(POYO_USE_WIN_MEMBARRIER)
        ::FlushProcessWriteBuffers();
#endif
    } else {
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}

uint32_t Runtime::RunningCountLocked() const noexcept {
    std::lock_guard<SpinLock> activeLock(activeMu_);
    uint32_t count = 0;
    for (const Entry* a = activations_; a; a = a->nextActive) {
        if (a->inCode.load(std::memory_order_acquire) != 0) ++count;
        for (const Entry* n = a->nested.load(std::memory_order_acquire); n; n = n->prevNested)
            if (n->inCode.load(std::memory_order_acquire) != 0) ++count;
    }
    return count;
}

bool Runtime::ObserveReclaimingFast() const noexcept {
    if (HasAsymBarrier()) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
        return reclaiming_.load(std::memory_order_relaxed);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return reclaiming_.load(std::memory_order_seq_cst);
}

void Runtime::PruneHookSnapsLocked() noexcept {
    if (hookSnaps_.size() <= 1) return;
    const HookSnapshot* cur = hookSnap_.load(std::memory_order_relaxed);
    std::unique_ptr<HookSnapshot> keep;
    for (auto& snap : hookSnaps_)
        if (snap.get() == cur) keep = std::move(snap);
    hookSnaps_.clear();
    if (keep) hookSnaps_.push_back(std::move(keep));
    UpdateCleanupPendingLocked();
}

void Runtime::LeaveCodeFast(Entry& e) noexcept {
    if (e.inCode.load(std::memory_order_relaxed) == 0) return;
    e.inCode.store(0, std::memory_order_release);
    if (!ObserveReclaimingFast()) [[likely]] return;
    auto lock = LockForeground();
    if (RunningCountLocked() == 0) worldCv_.notify_all();
}

bool Runtime::TryEnterCodeFast(Entry& e, const State& s) noexcept {
    e.inCode.store(1, std::memory_order_release);
    if (!ObserveReclaimingFast() && GqrFastMatches(s)) [[likely]] return true;
    LeaveCodeFast(e);
    return false;
}

void Runtime::LeaveCodeLocked(std::unique_lock<std::mutex>& lock, Entry& e) noexcept {
    if (e.inCode.load(std::memory_order_relaxed) != 0) {
        e.inCode.store(0, std::memory_order_release);
        if (reclaiming_.load(std::memory_order_seq_cst) && RunningCountLocked() == 0) worldCv_.notify_all();
    }
    WaitWorldLocked(lock);
}

void Runtime::EnterCodeLocked(Entry& e) noexcept {
    if (e.inCode.load(std::memory_order_relaxed) != 0) return;
    e.inCode.store(1, std::memory_order_release);
}

void Runtime::WaitWorldLocked(std::unique_lock<std::mutex>& lock) noexcept {
    worldCv_.wait(lock, [&] { return !reclaiming_.load(std::memory_order_seq_cst); });
}

void Runtime::ReclaimWorldLocked(std::unique_lock<std::mutex>& lock) noexcept {
    WaitWorldLocked(lock);  // callers reach here after their own wait, so this returns at once
    const auto t0 = std::chrono::steady_clock::now();
    // Every activation of every thread stops at its next C++ boundary (or is out of compiled code already). Fibers
    // suspended in hooks are at one: they do not count as running. The lock is released while waiting; threads that
    // take it meanwhile see reclaiming_ and wait before they touch the arenas or go back into compiled code.
    reclaiming_.store(true, std::memory_order_seq_cst);
    // Unpublished entries and cleared validity bytes send running code to the compile stub at its next dispatch or
    // call return (a boundary). Code looping inside one region without either delays the stop until it does, as for
    // RequestStop.
    KillAllLocked();
    // Asymmetric barrier: guarantees every thread's prior inCode store is visible here, and every thread's subsequent
    // reclaiming_ check sees true before entering or leaving compiled code.
    AsymBarrierSlow();
    worldCv_.wait(lock, [&] { return RunningCountLocked() == 0; });
    uint64_t frames = 0;
    bool any = false;
    {
        std::lock_guard<SpinLock> activeLock(activeMu_);
        for (const Entry* a = activations_; a; a = a->nextActive) {
            any = true;
            if (a->hasFrames.load(std::memory_order_acquire) != 0 && exec_) frames += RewriteFramesLocked(*a);
            for (const Entry* n = a->nested.load(std::memory_order_acquire); n; n = n->prevNested) {
                if (n->hasFrames.load(std::memory_order_acquire) != 0 && exec_) frames += RewriteFramesLocked(*n);
            }
        }
    }
    PruneHookSnapsLocked();
    ReclaimLocked();
    reclaiming_.store(false, std::memory_order_seq_cst);
    worldCv_.notify_all();
    if (any) {
        const uint64_t ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        ++counters_.worldStops;
        counters_.framesRewritten += frames;
        counters_.lastWorldStopNs = ns;
        counters_.maxWorldStopNs = std::max(counters_.maxWorldStopNs, ns);
    }
}

// Reads and writes another activation's host stack (maybe another fiber's or thread's, stopped at a boundary): plain
// memory the sanitizers may know nothing about (the frames were pushed by compiled code).
POYO_NO_SANITIZE("address") uint64_t Runtime::RewriteFramesLocked(const Entry& a) noexcept {
#if POYO_HOST_X64
    constexpr uint32_t kSlot = abi::kFrameHostReturnX64;
#else
    constexpr uint32_t kSlot = abi::kFrameHostReturnA64;
#endif
    const uintptr_t base = reinterpret_cast<uintptr_t>(exec_->codeBase());
    const uintptr_t lo = base + stubs_.end, hi = base + exec_->codeCapacity();
    const uintptr_t stale = base + stubs_.staleReturnStub;
    const uint64_t stackBudget = std::max<uint64_t>(options_.hostStackBudget, 16u << 10);
    if (a.topSp > a.resetSp || (a.resetSp - a.topSp) % abi::kFrameBytes != 0 ||
        a.resetSp - a.topSp > stackBudget + 4 * abi::kFrameBytes)
        Fatal("Poyo: an activation's guest frames are not walkable (top %p, sentinel %p)",
              reinterpret_cast<void*>(a.topSp), reinterpret_cast<void*>(a.resetSp));
    uint64_t n = 0;
    for (uintptr_t sp = a.topSp; sp < a.resetSp; sp += abi::kFrameBytes) {
        uintptr_t ret;
        std::memcpy(&ret, reinterpret_cast<const void*>(sp + kSlot), sizeof ret);
        if (ret >= lo && ret < hi) {
            std::memcpy(reinterpret_cast<void*>(sp + kSlot), &stale, sizeof stale);
            ++n;
        }
    }
    return n;
}

}  // namespace poyo::rt

extern "C" {

uint32_t PoyoRtLookup(poyo::State* s, uint32_t pc) noexcept {
    auto* e = reinterpret_cast<poyo::rt::Entry*>(s->scratch[poyo::abi::kSlotRuntime]);
    return e->rt->LookupFromCode(*e, *s, pc);
}

uint32_t PoyoRtHook(poyo::State* s, uint32_t pc) noexcept {
    auto* e = reinterpret_cast<poyo::rt::Entry*>(s->scratch[poyo::abi::kSlotRuntime]);
    return e->rt->HookFromCode(*e, *s, pc);
}

uint32_t PoyoRtHookFallback(poyo::State* s, uint32_t pc, uint32_t hookResult) noexcept {
    auto* e = reinterpret_cast<poyo::rt::Entry*>(s->scratch[poyo::abi::kSlotRuntime]);
    return e->rt->LeafHookFallbackFromCode(*e, *s, pc, hookResult);
}

}  // extern "C"
