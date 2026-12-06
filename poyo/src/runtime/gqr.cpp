// Poyo runtime: GQR specialization (gqr.h).
//
// Soundness proof. Every live native region with `(r.gqrMask >> n) & 1` was compiled (or installed from a worker /
// staged record via GqrHoldsLocked) assuming `State::gqr[n] == gqr_.value[n]` while GQRn was specialized (`known & ~dynamic`).
// The runtime maintains the following invariant whenever `mutex_` is not held:
//
//   Invariant (GQR-Running): for every activation `a` currently executing compiled code (`a.inCode == true`, counted in
//   `running_`) and every specialized GQRn, `a.state->gqr[n] == gqr_.value[n]` (except between a region's own StoreReg
//   of GQRn and its immediately following PoyoRtGqrWrite call, during which no region assuming GQRn can be entered:
//   the region itself uses its SSA value for GQRn, and StoreReg runs before every call, barrier and exit).
//
// Why this invariant suffices, and why suspended activations (fibers suspended in hooks, outer nested activations) need
// NOT force a GQR dynamic:
//   1. Suspended activations have `inCode == false` (not counted in `running_`). None of them can execute another
//      compiled instruction without first passing through DriveLookup, LookupFromCode, or HookFromCode, each of which
//      holds `mutex_`, waits out any reclaim (WaitWorldLocked / ReclaimWorldLocked), calls GqrSyncLocked(s), and then
//      calls EnterCodeLocked(e) in the SAME lock hold (zero TOCTOU window between checking `s.gqr` and incrementing
//      `running_`).
//   2. Whenever a GQRn changes (in GqrSyncLocked with `otherRunning = running_ > 0`, or in GqrWrite from compiled code
//      where `e.inCode == true` with `otherRunning = running_ > 1`):
//      - First, GqrChangedLocked kills every live native region whose `gqrMask` includes bit n (unpublishing its
//        dispatch entry and clearing its validity byte with release semantics). Any frame on any activation's host
//        stack (running or suspended) whose region assumed the old GQRn sees validity byte 0 upon return and
//        re-dispatches.
//      - If `otherRunning` is true, at least one OTHER activation `b` currently has `b.inCode == true` with
//        `b.state->gqr[n] == old_value != new_value`. Publishing a new assumed value would let `b` dispatch directly
//        into a region compiled for `new_value` without syncing; therefore GQRn becomes dynamic at once (table mask
//        cleared with release ordering; `b` safely finishes its current region because `b.state->gqr[n]` is still
//        `old_value`, and any subsequent dispatch / return compiles dynamically).
//      - If `otherRunning` is false, NO other activation is currently in compiled code (every other activation is
//        suspended at a C++ boundary and will run GqrSyncLocked before re-entering compiled code). Updating
//        `gqr_.value[n] = new_value` (until `changes[n]` reaches kGqrThrashLimit) therefore preserves (GQR-Running)
//        vacuously for all other activations and establishes it for the caller.
//   3. Two fibers that alternate with DIFFERENT values of GQRn are sound on every switch (each resuming fiber syncs
//      in HookFromCode, killing the previous fiber's specialized regions) and hit kGqrThrashLimit after 8 switches so
//      they stop invalidating each other, while all GQRs that fibers agree on (or only initialize once while other
//      fibers exist suspended in hooks) remain specialized.
#include "runtime/gqr.h"

#include "runtime/jit_abi.h"
#include "runtime/runtime.h"

#include <bit>

namespace poyo::rt {

namespace {

uint32_t* Table(ExecMemory& exec, const backend::StubOffsets& stubs) noexcept {
    return reinterpret_cast<uint32_t*>(exec.Data(stubs.gqrTable));
}

uint32_t* SdaTable(ExecMemory& exec, const backend::StubOffsets& stubs) noexcept {
    return reinterpret_cast<uint32_t*>(exec.Data(stubs.sdaTable));
}

}  // namespace

void Runtime::GqrPublishLocked(uint32_t n) noexcept {
    const uint32_t seq = gqrSeq_.load(std::memory_order_relaxed);
    gqrSeq_.store(seq + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    gqrValue_[n].store(gqr_.value[n], std::memory_order_relaxed);
    gqrKnown_.store(gqr_.known, std::memory_order_relaxed);
    gqrDynamic_.store(gqr_.dynamic, std::memory_order_relaxed);
    gqrSeq_.store(seq + 2u, std::memory_order_release);
    if (!backend_) return;
    uint32_t* t = Table(*exec_, stubs_);
    const uint8_t bit = static_cast<uint8_t>(1u << n);
    const bool tracked = (gqr_.known & bit) && !(gqr_.dynamic & bit);
    // Value before mask: when becoming dynamic (the only update possible while another thread is in compiled code),
    // gqr_.value[n] is unchanged and only the mask clears with release ordering. When changing value, no other
    // activation is running compiled code (otherRunning == false).
    __atomic_store_n(&t[2 * n], gqr_.value[n], __ATOMIC_RELAXED);
    __atomic_store_n(&t[2 * n + 1], tracked ? 0xFFFFFFFFu : 0u, __ATOMIC_RELEASE);
}

void Runtime::SdaPublishLocked(uint32_t k) noexcept {
    const uint32_t seq = gqrSeq_.load(std::memory_order_relaxed);
    gqrSeq_.store(seq + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    sdaValue_[k].store(gqr_.sdaValue[k], std::memory_order_relaxed);
    sdaKnown_.store(gqr_.sdaKnown, std::memory_order_relaxed);
    sdaDynamic_.store(gqr_.sdaDynamic, std::memory_order_relaxed);
    gqrSeq_.store(seq + 2u, std::memory_order_release);
    if (!backend_) return;
    uint32_t* t = SdaTable(*exec_, stubs_);
    const uint8_t bit = static_cast<uint8_t>(1u << k);
    const bool tracked = (gqr_.sdaKnown & bit) && !(gqr_.sdaDynamic & bit);
    __atomic_store_n(&t[2 * k], gqr_.sdaValue[k], __ATOMIC_RELAXED);
    __atomic_store_n(&t[2 * k + 1], tracked ? 0xFFFFFFFFu : 0u, __ATOMIC_RELEASE);
}

bool Runtime::GqrFastMatches(const State& s) const noexcept {
    if (!backend_) return true;
    const uint32_t seq1 = gqrSeq_.load(std::memory_order_acquire);
    if (seq1 & 1u) return false;
    if (gqrKnown_.load(std::memory_order_relaxed) != 0xFFu) return false;
    if (sdaKnown_.load(std::memory_order_relaxed) != 0x3u) return false;
    uint8_t active = static_cast<uint8_t>(~gqrDynamic_.load(std::memory_order_relaxed));
    while (active) {
        const uint32_t n = static_cast<uint32_t>(std::countr_zero(active));
        active &= static_cast<uint8_t>(active - 1u);
        if (s.gqr[n] != gqrValue_[n].load(std::memory_order_relaxed)) return false;
    }
    const uint8_t sdaActive = static_cast<uint8_t>(3u & ~sdaDynamic_.load(std::memory_order_relaxed));
    if ((sdaActive & 1u) && s.gpr[2] != sdaValue_[0].load(std::memory_order_relaxed)) return false;
    if ((sdaActive & 2u) && s.gpr[13] != sdaValue_[1].load(std::memory_order_relaxed)) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    return gqrSeq_.load(std::memory_order_relaxed) == seq1;
}

void Runtime::GqrChangedLocked(uint32_t n, uint32_t value, bool otherRunning, bool callerInCode) noexcept {
    const uint8_t bit = static_cast<uint8_t>(1u << n);
    if (gqr_.dynamic & bit) return;
    const uint32_t selfCount = callerInCode ? 1u : 0u;
    if (!(gqr_.known & bit)) {
        gqr_.known |= bit;
        gqr_.value[n] = value;
        // Defensive: whenever running_ > 0, the running activation already synced all 8 GQRs before EnterCodeLocked.
        if (otherRunning) {
            gqr_.dynamic |= bit;
        } else {
            // Drop boot-precompiled regions that read this GQR before it was known so executed ones recompile
            // specialized.
            for (uint32_t id = 0; id < regions_.size(); ++id) {
                const Region* r = regions_[id].get();
                if (r && r->live && r->codeOffset != kNoCode && !r->original && (r->unspecGqrMask & bit))
                    KillLocked(id);
            }
        }
        GqrPublishLocked(n);
        if (!(gqr_.dynamic & bit)) {
            AsymBarrierSlow();
            if (RunningCountLocked() > selfCount) {
                gqr_.dynamic |= bit;
                GqrPublishLocked(n);
            }
        }
        return;
    }
    if (gqr_.value[n] == value) return;
    for (uint32_t id = 0; id < regions_.size(); ++id) {
        const Region* r = regions_[id].get();
        if (r && r->live && r->codeOffset != kNoCode && (r->gqrMask & bit)) {
            KillLocked(id);
            ++gqr_.invalidations;
        }
    }
    DropParkedByGqrLocked(bit);
    ++gqr_.changes[n];
    if (gqr_.changes[n] >= kGqrThrashLimit || otherRunning)
        gqr_.dynamic |= bit;
    else
        gqr_.value[n] = value;
    GqrPublishLocked(n);
    // Asymmetric barrier check against HookFromCode's lock-free fast path (inCode=1 -> GqrFastMatches):
    // if another activation entered compiled code concurrently while observing the old value, promote to dynamic
    // before releasing mutex_ so no region specialized for the new value can ever be published.
    if (!(gqr_.dynamic & bit)) {
        AsymBarrierSlow();
        if (RunningCountLocked() > selfCount) {
            gqr_.dynamic |= bit;
            GqrPublishLocked(n);
        }
    }
}

void Runtime::SdaChangedLocked(uint32_t k, uint32_t value, bool otherRunning, bool callerInCode) noexcept {
    const uint8_t bit = static_cast<uint8_t>(1u << k);
    if (gqr_.sdaDynamic & bit) return;
    const uint32_t selfCount = callerInCode ? 1u : 0u;
    if (!(gqr_.sdaKnown & bit)) {
        gqr_.sdaKnown |= bit;
        gqr_.sdaValue[k] = value;
        if (otherRunning) {
            gqr_.sdaDynamic |= bit;
        } else if (value != 0) {
            for (uint32_t id = 0; id < regions_.size(); ++id) {
                const Region* r = regions_[id].get();
                if (r && r->live && r->codeOffset != kNoCode && !r->original && (r->unspecSdaMask & bit))
                    KillLocked(id);
            }
        }
        SdaPublishLocked(k);
        if (!(gqr_.sdaDynamic & bit)) {
            AsymBarrierSlow();
            if (RunningCountLocked() > selfCount) {
                gqr_.sdaDynamic |= bit;
                SdaPublishLocked(k);
            }
        }
        return;
    }
    if (gqr_.sdaValue[k] == value) return;
    for (uint32_t id = 0; id < regions_.size(); ++id) {
        const Region* r = regions_[id].get();
        if (r && r->live && r->codeOffset != kNoCode &&
            ((r->sdaMask & bit) || (value != 0 && !r->original && (r->unspecSdaMask & bit)))) {
            KillLocked(id);
            ++gqr_.invalidations;
        }
    }
    DropParkedBySdaLocked(bit);
    ++gqr_.sdaChanges[k];
    if (gqr_.sdaChanges[k] >= kGqrThrashLimit || otherRunning)
        gqr_.sdaDynamic |= bit;
    else
        gqr_.sdaValue[k] = value;
    SdaPublishLocked(k);
    if (!(gqr_.sdaDynamic & bit)) {
        AsymBarrierSlow();
        if (RunningCountLocked() > selfCount) {
            gqr_.sdaDynamic |= bit;
            SdaPublishLocked(k);
        }
    }
}

void Runtime::GqrSyncLocked(const State& s) noexcept {
    if (!backend_) return;
    // Fast path once all 8 GQRs and both SDA bases have been observed.
    if (gqr_.known == 0xFFu && gqr_.sdaKnown == 0x3u) {
        uint8_t active = static_cast<uint8_t>(~gqr_.dynamic);
        while (active) {
            const uint32_t n = static_cast<uint32_t>(std::countr_zero(active));
            active &= static_cast<uint8_t>(active - 1u);
            if (s.gqr[n] != gqr_.value[n])
                GqrChangedLocked(n, s.gqr[n], RunningCountLocked() > 0, false);
        }
        const uint8_t sdaActive = static_cast<uint8_t>(3u & ~gqr_.sdaDynamic);
        if ((sdaActive & 1u) && s.gpr[2] != gqr_.sdaValue[0])
            SdaChangedLocked(0, s.gpr[2], RunningCountLocked() > 0, false);
        if ((sdaActive & 2u) && s.gpr[13] != gqr_.sdaValue[1])
            SdaChangedLocked(1, s.gpr[13], RunningCountLocked() > 0, false);
        return;
    }
    // Caller is outside compiled code (inCode == 0), so RunningCountLocked() counts only OTHER activations in code.
    const bool otherRunning = RunningCountLocked() > 0;
    for (uint32_t n = 0; n < 8; ++n) GqrChangedLocked(n, s.gqr[n], otherRunning, false);
    SdaChangedLocked(0, s.gpr[2], otherRunning, false);
    SdaChangedLocked(1, s.gpr[13], otherRunning, false);
}

void Runtime::GqrWrite(State& s, uint32_t n) noexcept {
    auto lock = LockForeground();
    // Caller is inside compiled code (inCode == 1), so another activation is concurrently in code iff count > 1.
    const bool otherRunning = RunningCountLocked() > 1;
    if (n < 8u) {
        GqrChangedLocked(n, s.gqr[n], otherRunning, true);
    } else if (n < 10u) {
        const uint32_t k = n - 8u;
        SdaChangedLocked(k, s.gpr[k == 0 ? 2 : 13], otherRunning, true);
    }
}

ir::GqrAssumption Runtime::GqrAssumptionLocked() const noexcept {
    ir::GqrAssumption a;
    if (!backend_) return a;
    a.usable = static_cast<uint8_t>(gqr_.known & ~gqr_.dynamic);
    for (uint32_t n = 0; n < 8; ++n) a.value[n] = gqr_.value[n];
    return a;
}

bool Runtime::GqrHoldsLocked(uint8_t mask, const uint32_t* values) const noexcept {
    if (mask & ~(gqr_.known & ~gqr_.dynamic)) return false;
    for (uint32_t n = 0; n < 8; ++n)
        if ((mask >> n) & 1u && values[n] != gqr_.value[n]) return false;
    return true;
}

void Runtime::GqrDependLocked(Region& r, uint8_t mask) noexcept {
    r.gqrMask = mask;
    if (mask) ++gqr_.specialized;
}

ir::SdaAssumption Runtime::SdaAssumptionLocked() const noexcept {
    ir::SdaAssumption a;
    if (!backend_) return a;
    const uint8_t nonZero = static_cast<uint8_t>((gqr_.sdaValue[0] != 0 ? 1u : 0u) |
                                                 (gqr_.sdaValue[1] != 0 ? 2u : 0u));
    a.usable = static_cast<uint8_t>(gqr_.sdaKnown & ~gqr_.sdaDynamic & nonZero);
    a.value[0] = gqr_.sdaValue[0];
    a.value[1] = gqr_.sdaValue[1];
    return a;
}

bool Runtime::SdaHoldsLocked(uint8_t mask, const uint32_t* values) const noexcept {
    if (mask & ~(gqr_.sdaKnown & ~gqr_.sdaDynamic)) return false;
    for (uint32_t k = 0; k < 2; ++k)
        if ((mask >> k) & 1u && values[k] != gqr_.sdaValue[k]) return false;
    return true;
}

void Runtime::SdaDependLocked(Region& r, uint8_t mask) noexcept {
    r.sdaMask = mask;
    if (mask && !r.gqrMask) ++gqr_.specialized;
}

GqrStats Runtime::GqrStatsSnapshot() const noexcept {
    auto lock = LockForeground();
    GqrStats s;
    s.known = gqr_.known;
    s.dynamic = gqr_.dynamic;
    for (uint32_t n = 0; n < 8; ++n) {
        s.value[n] = gqr_.value[n];
        s.changes[n] = gqr_.changes[n];
    }
    s.sdaKnown = gqr_.sdaKnown;
    s.sdaDynamic = gqr_.sdaDynamic;
    for (uint32_t k = 0; k < 2; ++k) {
        s.sdaValue[k] = gqr_.sdaValue[k];
        s.sdaChanges[k] = gqr_.sdaChanges[k];
    }
    s.invalidations = gqr_.invalidations;
    s.specialized = gqr_.specialized;
    return s;
}

GqrStats GetGqrStats(const Engine& engine) noexcept {
    const Runtime& r = static_cast<const Runtime&>(engine);
    return r.GqrStatsSnapshot();
}

}  // namespace poyo::rt

extern "C" void PoyoRtGqrWrite(poyo::State* s, uint32_t n) noexcept {
    auto* e = reinterpret_cast<poyo::rt::Entry*>(s->scratch[poyo::abi::kSlotRuntime]);
    e->rt->GqrWrite(*s, n);
}
