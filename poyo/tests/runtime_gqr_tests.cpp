// GQR specialization through the Engine (runtime/gqr.h, ir/gqr_specialize.h): compiled quantized loads / stores
// assume the GQR values the runtime saw; every way a GQR can change must drop the code that assumed the old value
// before it runs again. Each case compares against the reference interpreter (which reads State::gqr at every psq_*),
// so a stale assumption shows up as a wrong converted value:
//   - the embedder writing State between calls (and a rollback-style restore of a saved State, in both modes);
//   - compiled mtspr in a callee while the caller (which assumed the GQR after its call) is on the host stack, with
//     the new value from a register or an in-region constant, and with an unchanged value;
//   - mtspr then an interpreter barrier then psq_* in one region (the reload after the barrier must not be assumed);
//   - a hook writing the GQR (the caller continues after it in compiled code);
//   - a nested activation with another State that disagrees (outer is suspended in a hook: exact, stays specialized);
//   - two fibers with different GQRs alternating through hooks (exact; shared / boot-changed GQRs stay specialized);
//   - two host threads running compiled code concurrently with different GQRs (becomes dynamic at once);
//   - the thrash guard: after kGqrThrashLimit changes a GQR is dynamic and nothing specializes on it.
#include "runtime_test_util.h"
#include "test_fiber.h"

#include "ir/builder.h"
#include "ir/gqr_specialize.h"
#include "runtime/gqr.h"

#include <atomic>
#include <cstring>
#include <thread>

using namespace rt_test;
using poyo::ExitKind;
using poyo::RunResult;
using poyo::State;
using poyo::ir::ExitReason;
using poyo_test::DestroyFiber;
using poyo_test::Fiber;
using poyo_test::InitMainFiber;
using poyo_test::MakeFiber;
using poyo_test::SwitchFiber;

namespace {

constexpr uint32_t kCode = 0x80020000u;
constexpr uint32_t kSetter = 0x80021000u;  // mtspr GQR2, r5; blr
constexpr uint32_t kSetterK = 0x80021100u;  // GQR2 = 0x00060006 (s8) from lis / ori; blr
constexpr uint32_t kHooked = 0x80021200u;   // the guest code under the hook: mtspr GQR2, r5; blr
constexpr uint32_t kSrc = 0x80100000u, kDst = 0x80101000u;

constexpr uint32_t PsqL(uint32_t d, int32_t disp, uint32_t a, uint32_t w, uint32_t i) {
    return poyo_test::ppc::PsqD(Opcode::PsqL, d, a, disp, w, i);
}
constexpr uint32_t PsqSt(uint32_t s, int32_t disp, uint32_t a, uint32_t w, uint32_t i) {
    return poyo_test::ppc::PsqD(Opcode::PsqSt, s, a, disp, w, i);
}
constexpr uint32_t MtGqr(uint32_t n, uint32_t s) { return poyo_test::ppc::Mtspr(poyo::spr::kGqr0 + n, s); }
constexpr uint32_t Stfd(uint32_t s, int32_t disp, uint32_t a) { return poyo_test::ppc::DForm(Opcode::Stfd, s, a, disp); }
constexpr uint32_t kMffsF9 = poyo_test::ppc::XForm(Opcode::Mffs, 9, 0, 0);  // an interpreter fallback (a barrier)

// GQR halves: load type / scale in bits 16-18 / 24-29, store type / scale in bits 0-2 / 8-13.
constexpr uint32_t Gqr(uint32_t ldType, uint32_t ldScale, uint32_t stType, uint32_t stScale) {
    return (ldScale << 24) | (ldType << 16) | (stScale << 8) | stType;
}

void LoadSources(Machine& m) {
    for (uint32_t i = 0; i < 64; ++i) m.Write32(kSrc + 4 * i, 0x9C7F0180u + 0x01030507u * i);
    for (uint32_t i = 0; i < 64; ++i) m.Write32(kDst + 4 * i, 0);
}

// Engine::Call vs the reference from the same state; compares state and the destination area.
State CallAndCompare(Machine& m, const State& init, uint32_t pc, const char* what) {
    State s = init, r = init;
    const RunResult got = m.engine->Call(s, pc);
    const ExitReason want = m.RefCall(r, pc);
    CHECK_MSG(got.kind == ExitKind::Returned && want == ExitReason::None, "%s: exits %d / %d", what,
              static_cast<int>(got.kind), static_cast<int>(want));
    std::string diff;
    CHECK_MSG(SameState(s, r, &diff), "%s: state differs from the reference: %s", what, diff.c_str());
    CHECK_MSG(SameMemory(m, kDst, 0x100, &diff), "%s: memory differs from the reference: %s", what, diff.c_str());
    return s;
}

State Init(uint32_t gqr2, uint32_t gqr3) {
    State s = NewState();
    s.gqr[2] = gqr2;
    s.gqr[3] = gqr3;
    s.gpr[3] = kSrc;
    s.gpr[4] = kDst;
    return s;
}

// conv: psq_l f1, 0(r3), W=0, GQR2; psq_st f1, 0(r4), W=0, GQR3; psq_l f2, 8(r3), W=1, GQR2; stfd f2, 16(r4); blr.
Asm ConvFn(uint32_t at) {
    Asm a(at);
    a.Word(PsqL(1, 0, r3, 0, 2));
    a.Word(PsqSt(1, 0, r4, 0, 3));
    a.Word(PsqL(2, 8, r3, 1, 2));
    a.Word(Stfd(2, 16, r4));
    a.blr();
    a.Finish();
    return a;
}

void LoadHelpers(Machine& m) {
    Asm s(kSetter);
    s.Word(MtGqr(2, r5));
    s.blr();
    s.Finish();
    m.Load(s);
    Asm k(kSetterK);
    k.LoadImm(r6, 0x00060006u);
    k.Word(MtGqr(2, r6));
    k.blr();
    k.Finish();
    m.Load(k);
    Asm h(kHooked);
    h.Word(MtGqr(2, r5));
    h.blr();
    h.Finish();
    m.Load(h);
}

}  // namespace

TEST(RuntimeGqr_EmbedderWritesState) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        LoadSources(*m);
        m->Load(ConvFn(kCode));
        const uint32_t values[][2] = {{Gqr(4, 0, 7, 0), Gqr(0, 0, 0, 0)}, {Gqr(4, 0, 7, 0), Gqr(0, 0, 0, 0)},
                                      {Gqr(6, 3, 5, 2), Gqr(0, 0, 4, 1)}, {Gqr(7, 33, 0, 0), Gqr(0, 0, 6, 63)},
                                      {Gqr(0, 0, 0, 0), Gqr(0, 0, 7, 9)},  {Gqr(5, 31, 0, 0), Gqr(0, 0, 5, 40)}};
        for (const auto& v : values) CallAndCompare(*m, Init(v[0], v[1]), kCode, "embedder");
        // A rollback-style restore: a saved State (older GQRs) copied back over a newer one.
        const State saved = Init(Gqr(6, 1, 0, 0), Gqr(0, 0, 4, 4));
        CallAndCompare(*m, saved, kCode, "before restore");
        State later = Init(Gqr(5, 7, 0, 0), Gqr(0, 0, 6, 2));
        CallAndCompare(*m, later, kCode, "newer state");
        std::memcpy(&later, &saved, sizeof later);
        CallAndCompare(*m, later, kCode, "restored state");
        if (m->native) {
            const poyo::rt::GqrStats st = poyo::rt::GetGqrStats(*m->engine);
            CHECK(st.specialized > 0);
            CHECK(st.invalidations > 0);
        }
    });
}

TEST(RuntimeGqr_CalleeWritesWhileCallerOnStack) {
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    LoadSources(*m);
    LoadHelpers(*m);
    // caller: convert with GQR2 (assumed at entry), call a setter, convert again (GQR2 read after the call).
    for (uint32_t setter : {kSetter, kSetterK}) {
        Asm a(kCode);
        a.Prologue();
        a.Word(PsqL(1, 0, r3, 0, 2));
        a.Word(Stfd(1, 0, r4));
        a.blTo(setter);
        a.Word(PsqL(2, 4, r3, 0, 2));
        a.Word(PsqSt(2, 8, r4, 0, 2));
        a.Word(Stfd(2, 16, r4));
        a.Epilogue();
        a.Finish();
        m->Load(a);
        State s = Init(Gqr(4, 2, 7, 1), 0);
        s.gpr[5] = Gqr(7, 5, 6, 3);
        CallAndCompare(*m, s, kCode, "callee changes GQR2");
        s = Init(Gqr(4, 2, 7, 1), 0);
        s.gpr[5] = s.gqr[2];
        CallAndCompare(*m, s, kCode, "callee writes the same value");
        s = Init(Gqr(5, 0, 4, 0), 0);
        s.gpr[5] = Gqr(6, 60, 5, 30);
        CallAndCompare(*m, s, kCode, "again, other values");
    }
}

TEST(RuntimeGqr_WriteThenBarrierInRegion) {
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    LoadSources(*m);
    // mtspr GQR4, r5; psq_l (the SSA value); mffs (barrier); psq_l (reloaded after the barrier: dynamic); and a
    // constant GQR7 (in-region constant: specialized without any assumption).
    Asm a(kCode);
    a.Word(MtGqr(4, r5));
    a.Word(PsqL(1, 0, r3, 0, 4));
    a.Word(kMffsF9);
    a.Word(PsqL(2, 4, r3, 0, 4));
    a.Word(PsqSt(2, 0, r4, 0, 4));
    a.Word(Stfd(1, 8, r4));
    a.LoadImm(r6, Gqr(6, 4, 7, 2));
    a.Word(MtGqr(7, r6));
    a.Word(PsqL(3, 12, r3, 1, 7));
    a.Word(PsqSt(3, 24, r4, 0, 7));
    a.blr();
    a.Finish();
    m->Load(a);
    for (uint32_t k = 0; k < 4; ++k) {
        State s = Init(0, 0);
        s.gqr[4] = Gqr(4, 1, 5, 1);
        s.gpr[5] = Gqr(4 + k, 3 * k, 7 - k, k);
        CallAndCompare(*m, s, kCode, "mtspr, barrier, psq");
    }
}

namespace {
struct HookCtx {
    poyo::Engine* engine = nullptr;
    uint32_t nestedPc = 0;
    uint32_t nestedGqr2 = 0;
    int calls = 0;
};
poyo::HookResult SetGqr2Hook(State& s, void* user) noexcept {
    ++static_cast<HookCtx*>(user)->calls;
    s.gqr[2] = s.gpr[5];  // what the guest code under the hook does
    return poyo::HookResult::Return;
}
// Runs `nestedPc` on another State whose GQR2 differs, then sets GQR2 like the guest code.
poyo::HookResult NestedHook(State& s, void* user) noexcept {
    auto* c = static_cast<HookCtx*>(user);
    ++c->calls;
    State other = s;
    other.gqr[2] = c->nestedGqr2;
    other.gpr[4] = kDst + 0x80;
    c->engine->Call(other, c->nestedPc);
    s.gqr[2] = s.gpr[5];
    return poyo::HookResult::Return;
}
}  // namespace

TEST(RuntimeGqr_HookWritesGqr) {
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    LoadSources(*m);
    LoadHelpers(*m);
    Asm a(kCode);
    a.Prologue();
    a.Word(PsqL(1, 0, r3, 0, 2));
    a.Word(Stfd(1, 0, r4));
    a.blTo(kHooked);
    a.Word(PsqL(2, 4, r3, 0, 2));
    a.Word(Stfd(2, 8, r4));
    a.Epilogue();
    a.Finish();
    m->Load(a);
    State s = Init(Gqr(4, 0, 0, 0), 0);
    s.gpr[5] = Gqr(7, 9, 0, 0);
    CallAndCompare(*m, s, kCode, "guest setter");  // compiles the caller assuming GQR2
    HookCtx ctx;
    m->engine->SetHook(kHooked, &SetGqr2Hook, &ctx);
    s = Init(Gqr(4, 0, 0, 0), 0);
    s.gpr[5] = Gqr(6, 12, 0, 0);
    CallAndCompare(*m, s, kCode, "hook setter");
    CHECK_EQ(ctx.calls, 1);
}

TEST(RuntimeGqr_NestedActivationDisagrees) {
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    LoadSources(*m);
    LoadHelpers(*m);
    m->Load(ConvFn(kCode + 0x400));
    Asm a(kCode);
    a.Prologue();
    a.Word(PsqL(1, 0, r3, 0, 2));
    a.Word(Stfd(1, 0, r4));
    a.blTo(kHooked);
    a.Word(PsqL(2, 4, r3, 0, 2));
    a.Word(Stfd(2, 8, r4));
    a.Epilogue();
    a.Finish();
    m->Load(a);
    HookCtx ctx;
    ctx.engine = m->engine.get();
    ctx.nestedPc = kCode + 0x400;
    ctx.nestedGqr2 = Gqr(7, 3, 0, 0);
    m->engine->SetHook(kHooked, &NestedHook, &ctx);
    // The reference cannot run the hook: its guest code (mtspr GQR2, r5) stands in, and the nested call (which
    // only writes kDst + 0x80.. and its own State) runs on the reference separately.
    State s = Init(Gqr(4, 1, 0, 0), Gqr(0, 0, 5, 0));
    s.gpr[5] = Gqr(6, 2, 0, 0);
    State r = s;
    const RunResult got = m->engine->Call(s, kCode);
    CHECK(got.kind == ExitKind::Returned);
    State nested = r;
    nested.gqr[2] = ctx.nestedGqr2;
    nested.gpr[4] = kDst + 0x80;
    CHECK(m->RefCall(nested, kCode + 0x400) == ExitReason::None);
    CHECK(m->RefCall(r, kCode) == ExitReason::None);
    std::string diff;
    CHECK_MSG(SameState(s, r, &diff), "state: %s", diff.c_str());
    CHECK_MSG(SameMemory(*m, kDst, 0x100, &diff), "memory: %s", diff.c_str());
    const poyo::rt::GqrStats st = poyo::rt::GetGqrStats(*m->engine);
    // The outer activation is suspended in the hook (inCode == false, running_ == 0), so a single nested call
    // with a different GQR2 invalidates and re-specializes rather than making GQR2 dynamic (gqr.cpp).
    CHECK_MSG(!(st.dynamic & 4u), "GQR2 should stay specialized across a single nested hook call (%02x)", st.dynamic);
    CHECK_EQ(st.changes[2], 2u);
    CHECK(st.invalidations > 0);
    CallAndCompare(*m, Init(Gqr(5, 4, 0, 0), Gqr(0, 0, 6, 1)), kCode + 0x400, "after: still specialized GQR2");
}

// ---------------------------------------------------------------------------------------------------------------
// Two host fibers alternating through hooks with different GQRs (gqr.cpp).

namespace {

constexpr uint32_t kFiberFn = 0x80022000u;
constexpr uint32_t kYield = 0x80022400u;  // hooked: yields to the other fiber (guest body: blr)

struct TwoFiberCtx {
    Machine* m = nullptr;
    Fiber main, fa, fb;
    State sa, sb;
    RunResult ra, rb;
    bool aDone = false, bDone = false;
    bool aTurn = true;
    bool changeGqr4Once = false;
    bool gqr4Changed = false;
    uint32_t newGqr4 = 0;
};

poyo::HookResult YieldFiberHook(State& s, void* user) noexcept {
    auto* c = static_cast<TwoFiberCtx*>(user);
    // Optional one-time shared GQR4 update while the other fiber is suspended inside this hook (modeling OS/game init).
    if (c->changeGqr4Once && !c->gqr4Changed && !c->aTurn) {
        c->gqr4Changed = true;
        s.gqr[4] = c->newGqr4;
        c->sa.gqr[4] = c->newGqr4;
    }
    if (c->aTurn) {
        c->aTurn = false;
        if (!c->bDone) SwitchFiber(c->fb);
    } else {
        c->aTurn = true;
        if (!c->aDone) SwitchFiber(c->fa);
    }
    return poyo::HookResult::Return;
}

void RunFiberA(void* p) {
    auto* c = static_cast<TwoFiberCtx*>(p);
    c->ra = c->m->engine->Call(c->sa, kFiberFn);
    c->aDone = true;
    c->aTurn = false;
    if (!c->bDone) SwitchFiber(c->fb);
    SwitchFiber(c->main);
}

void RunFiberB(void* p) {
    auto* c = static_cast<TwoFiberCtx*>(p);
    c->rb = c->m->engine->Call(c->sb, kFiberFn);
    c->bDone = true;
    c->aTurn = true;
    if (!c->aDone) SwitchFiber(c->fa);
    SwitchFiber(c->main);
}

// Builds kFiberFn: loops r10 times, each step doing psq_l (GQR2) -> psq_st (GQR3) + psq_l (GQR4) -> stfd, then bl kYield.
void LoadFiberGuest(Machine& m) {
    Asm y(kYield);
    y.blr();
    y.Finish();
    m.Load(y);

    Asm a(kFiberFn);
    a.Prologue();
    const int loop = a.Label(), done = a.Label();
    a.Bind(loop);
    a.cmpwi(0, r10, 0);
    a.ble(done);
    a.Word(PsqL(1, 0, r3, 0, 2));
    a.Word(PsqSt(1, 0, r4, 0, 3));
    a.Word(PsqL(2, 8, r3, 1, 4));
    a.Word(Stfd(2, 8, r4));
    a.addi(r4, r4, 16);
    a.addi(r10, r10, -1);
    a.blTo(kYield);
    a.b(loop);
    a.Bind(done);
    a.Epilogue();
    a.Finish();
    m.Load(a);
}

}  // namespace

TEST(RuntimeGqr_TwoFibersAlternate) {
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    LoadSources(*m);
    LoadFiberGuest(*m);

    constexpr uint32_t kGqr2A = Gqr(4, 1, 0, 0);
    constexpr uint32_t kGqr2B = Gqr(7, 3, 0, 0);
    constexpr uint32_t kGqr3Shared = Gqr(0, 0, 5, 2);
    constexpr uint32_t kGqr4Init = Gqr(6, 2, 0, 0);
    constexpr uint32_t kGqr4Next = Gqr(5, 1, 0, 0);

    auto runPair = [&](uint32_t rounds, uint32_t gqr4Start, bool changeGqr4Once) {
        TwoFiberCtx ctx;
        ctx.m = m.get();
        ctx.changeGqr4Once = changeGqr4Once;
        ctx.newGqr4 = kGqr4Next;
        ctx.sa = Init(kGqr2A, kGqr3Shared);
        ctx.sa.gqr[4] = gqr4Start;
        ctx.sa.gpr[4] = kDst;
        ctx.sa.gpr[10] = rounds;
        ctx.sb = Init(kGqr2B, kGqr3Shared);
        ctx.sb.gqr[4] = gqr4Start;
        ctx.sb.gpr[1] = kStackTop - 0x80000;
        ctx.sb.gpr[4] = kDst + 0x200;
        ctx.sb.gpr[10] = rounds;

        // Compute reference states/memory independently (each fiber's output window is disjoint).
        State refA = ctx.sa, refB = ctx.sb;
        m->engine->SetHook(kYield, &YieldFiberHook, &ctx);
        InitMainFiber(ctx.main);
        MakeFiber(ctx.fa, &RunFiberA, &ctx);
        MakeFiber(ctx.fb, &RunFiberB, &ctx);
        SwitchFiber(ctx.fa);
        DestroyFiber(ctx.fa);
        DestroyFiber(ctx.fb);
        CHECK(ctx.aDone && ctx.bDone);
        CHECK(ctx.ra.kind == ExitKind::Returned && ctx.rb.kind == ExitKind::Returned);

        // Reference: if changeGqr4Once fired on B's first yield, step round 1 with gqr4Start, remaining with kGqr4Next.
        if (changeGqr4Once) {
            refA.gpr[10] = 1;
            CHECK(m->RefCall(refA, kFiberFn) == ExitReason::None);
            refA.gqr[4] = kGqr4Next;
            refA.gpr[10] = rounds - 1;
            CHECK(m->RefCall(refA, kFiberFn) == ExitReason::None);
            refB.gpr[10] = 1;
            CHECK(m->RefCall(refB, kFiberFn) == ExitReason::None);
            refB.gqr[4] = kGqr4Next;
            refB.gpr[10] = rounds - 1;
            CHECK(m->RefCall(refB, kFiberFn) == ExitReason::None);
        } else {
            CHECK(m->RefCall(refA, kFiberFn) == ExitReason::None);
            CHECK(m->RefCall(refB, kFiberFn) == ExitReason::None);
        }
        std::string diff;
        CHECK_MSG(SameState(ctx.sa, refA, &diff), "fiber A state: %s", diff.c_str());
        CHECK_MSG(SameState(ctx.sb, refB, &diff), "fiber B state: %s", diff.c_str());
        CHECK_MSG(SameMemory(*m, kDst, rounds * 16, &diff), "fiber A mem: %s", diff.c_str());
        CHECK_MSG(SameMemory(*m, kDst + 0x200, rounds * 16, &diff), "fiber B mem: %s", diff.c_str());
    };

    // Phase 1: 2 rounds (3 switches of differing GQR2, plus 1 change of GQR4 while fiber A is suspended).
    // Under the old !SoloLocked() rule, GQR2 and GQR4 both became dynamic immediately.
    // With running_-based soundness, GQR3 (shared) and GQR4 (changed once while suspended) stay specialized,
    // and even GQR2 stays specialized until it reaches kGqrThrashLimit.
    runPair(2, kGqr4Init, true);
    {
        const poyo::rt::GqrStats st = poyo::rt::GetGqrStats(*m->engine);
        CHECK_MSG(!(st.dynamic & (1u << 2)), "GQR2 should stay specialized before thrash limit (%02x)", st.dynamic);
        CHECK_MSG(!(st.dynamic & (1u << 3)), "shared GQR3 should stay specialized (%02x)", st.dynamic);
        CHECK_MSG(!(st.dynamic & (1u << 4)), "GQR4 changed once while suspended should stay specialized (%02x)",
                  st.dynamic);
        CHECK_EQ(st.changes[3], 0u);
        CHECK_EQ(st.changes[4], 1u);
        CHECK(st.invalidations > 0);
    }

    // Phase 2: 6 more rounds (past kGqrThrashLimit switches for differing GQR2). GQR2 promotes to dynamic so
    // alternating fibers stop invalidating each other, while GQR3 and GQR4 remain specialized.
    runPair(6, kGqr4Next, false);
    {
        const poyo::rt::GqrStats st = poyo::rt::GetGqrStats(*m->engine);
        CHECK_MSG(st.dynamic & (1u << 2), "differing GQR2 should become dynamic after thrash limit (%02x)", st.dynamic);
        CHECK_MSG(!(st.dynamic & (1u << 3)), "shared GQR3 should remain specialized (%02x)", st.dynamic);
        CHECK_MSG(!(st.dynamic & (1u << 4)), "GQR4 should remain specialized (%02x)", st.dynamic);
        const uint64_t inv = st.invalidations;
        runPair(3, kGqr4Next, false);
        CHECK_EQ(poyo::rt::GetGqrStats(*m->engine).invalidations, inv);
    }
}

namespace {
struct ConcurrentGqrCtx {
    std::atomic<bool> t1InCode{false};
    std::atomic<bool> t2Done{false};
};
void BarrierStoreHandler(void* user, uint32_t, const uint8_t*, uint32_t) noexcept {
    auto* c = static_cast<ConcurrentGqrCtx*>(user);
    c->t1InCode.store(true, std::memory_order_release);
    while (!c->t2Done.load(std::memory_order_acquire)) std::this_thread::yield();
}
}  // namespace

// Two host threads truly running compiled code concurrently (running_ > 0) with different GQR2: GQR2 must become
// dynamic at once on the first disagreement so neither thread can dispatch into a region assuming the other's GQR2.
TEST(RuntimeGqr_ConcurrentThreadsDisagree) {
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    LoadSources(*m);
    // kCode: psq_l (GQR2); psq_st (GQR3); stw r0, 0(r6) [MMIO barrier when r6 = 0xCC001000]; psq_l (GQR2); stfd; blr.
    Asm a(kCode);
    a.Word(PsqL(1, 0, r3, 0, 2));
    a.Word(PsqSt(1, 0, r4, 0, 3));
    a.stw(r0, 0, r6);
    a.Word(PsqL(2, 8, r3, 1, 2));
    a.Word(Stfd(2, 16, r4));
    a.blr();
    a.Finish();
    m->Load(a);
    m->Load(ConvFn(kCode + 0x400));

    // Warm up with GQR2 = A so kCode is compiled assuming GQR2 = A before Thread 1 enters it.
    const uint32_t g2A = Gqr(4, 1, 0, 0);
    const uint32_t g2B = Gqr(7, 3, 0, 0);
    const uint32_t g3 = Gqr(0, 0, 5, 2);
    {
        State warm = Init(g2A, g3);
        warm.gpr[6] = kDst + 0xC0;  // RAM store during warm-up (does not hit MMIO barrier)
        CallAndCompare(*m, warm, kCode, "warm");
    }

    ConcurrentGqrCtx sync;
    m->engine->SetStoreHandler(&BarrierStoreHandler, &sync);

    State s1 = Init(g2A, g3);
    s1.gpr[4] = kDst;
    s1.gpr[6] = 0xCC001000u;  // MMIO store: holds Thread 1 inside SlowStore with inCode == true (running_ == 1)
    State ref1 = s1;
    ref1.gpr[6] = kDst + 0xC0;

    State s2 = Init(g2B, g3);
    s2.gpr[1] = kStackTop - 0x80000;
    s2.gpr[4] = kDst + 0x80;
    State ref2 = s2;

    RunResult r1, r2;
    std::thread t1([&] { r1 = m->engine->Call(s1, kCode); });
    while (!sync.t1InCode.load(std::memory_order_acquire)) std::this_thread::yield();
    // Thread 1 is now actively inside compiled code (running_ == 1): Thread 2 enters with a different GQR2.
    r2 = m->engine->Call(s2, kCode + 0x400);
    sync.t2Done.store(true, std::memory_order_release);
    t1.join();

    CHECK(r1.kind == ExitKind::Returned && r2.kind == ExitKind::Returned);
    CHECK(m->RefCall(ref1, kCode) == ExitReason::None);
    CHECK(m->RefCall(ref2, kCode + 0x400) == ExitReason::None);
    ref1.gpr[6] = s1.gpr[6];  // restore the MMIO address for state comparison
    std::string diff;
    CHECK_MSG(SameState(s1, ref1, &diff), "t1 state: %s", diff.c_str());
    CHECK_MSG(SameState(s2, ref2, &diff), "t2 state: %s", diff.c_str());
    CHECK_MSG(SameMemory(*m, kDst, 0x40, &diff), "t1 mem: %s", diff.c_str());
    CHECK_MSG(SameMemory(*m, kDst + 0x80, 0x40, &diff), "t2 mem: %s", diff.c_str());
    const poyo::rt::GqrStats st = poyo::rt::GetGqrStats(*m->engine);
    CHECK_MSG(st.dynamic & 4u, "GQR2 must become dynamic immediately when concurrent threads disagree (%02x)",
              st.dynamic);
    CHECK_EQ(st.changes[2], 1u);
    CHECK_MSG(!(st.dynamic & 8u), "agreed GQR3 should stay specialized (%02x)", st.dynamic);
}

TEST(RuntimeGqr_ThrashGuard) {
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    LoadSources(*m);
    m->Load(ConvFn(kCode));
    for (uint32_t i = 0; i < poyo::rt::kGqrThrashLimit + 3; ++i) {
        const uint32_t g2 = (i & 1) ? Gqr(4, i, 0, 0) : Gqr(7, 2 * i, 0, 0);
        CallAndCompare(*m, Init(g2, Gqr(0, 0, 4 + (i & 3), i)), kCode, "thrash");
    }
    const poyo::rt::GqrStats st = poyo::rt::GetGqrStats(*m->engine);
    CHECK_MSG((st.dynamic & 0xCu) == 0xCu, "GQR2 and GQR3 should be dynamic (%02x)", st.dynamic);
    CHECK(st.changes[2] >= poyo::rt::kGqrThrashLimit);
    // Dynamic GQRs: new code no longer specializes on them, and changing them drops nothing.
    const uint64_t inv = st.invalidations;
    for (uint32_t i = 0; i < 6; ++i)
        CallAndCompare(*m, Init(Gqr(5 + (i & 1), i, 0, 0), Gqr(0, 0, 7, 3 * i)), kCode, "dynamic");
    CHECK_EQ(poyo::rt::GetGqrStats(*m->engine).invalidations, inv);
}

// The pass itself (ir/gqr_specialize.h) on hand-built IR: which GQR reads it may assume, which stay dynamic.
namespace {
using poyo::ir::Block;
using poyo::ir::BlockId;
using poyo::ir::Builder;
using poyo::ir::Function;
using poyo::ir::FprReg;
using poyo::ir::GprReg;
using poyo::ir::GqrAssumption;
using poyo::ir::GqrReg;
using poyo::ir::Inst;
using poyo::ir::Op;
using poyo::ir::PsqKImm;
using poyo::ir::SpecializeGqr;
using poyo::ir::ValueId;

struct PsqCount {
    uint32_t dynamic = 0, known = 0;
    uint64_t imm = 0;  // of the last known one
};
PsqCount Count(const Function& f) {
    PsqCount c;
    for (const Block& blk : f.blocks)
        for (ValueId v : blk.insts) {
            const Inst& in = f.insts[v];
            if (in.op == Op::PsqLoad || in.op == Op::PsqStore) ++c.dynamic;
            if (in.op == Op::PsqLoadK || in.op == Op::PsqStoreK) {
                ++c.known;
                c.imm = in.imm;
            }
        }
    return c;
}
}  // namespace

TEST(RuntimeGqr_SpecializePass) {
    constexpr uint32_t kV = Gqr(6, 5, 7, 3);
    GqrAssumption all;
    all.usable = 0xFF;
    for (uint32_t n = 0; n < 8; ++n) all.value[n] = kV + n;
    // An entry read: assumed (and recorded) when usable, dynamic otherwise.
    for (uint8_t usable : {uint8_t{0xFF}, uint8_t{0xFB}}) {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        b.Set(FprReg(1), b.PsqLoad(b.Get(GprReg(3)), b.Get(GqrReg(2)), true));
        b.Exit(0x80001004u);
        Function f = b.Finish();
        GqrAssumption a = all;
        a.usable = usable;
        const uint32_t n = SpecializeGqr(f, a);
        const PsqCount c = Count(f);
        if (usable & 4u) {
            CHECK_EQ(n, 1u);
            CHECK_EQ(c.known, 1u);
            CHECK_EQ(c.imm, PsqKImm(kV + 2, true, true));
            CHECK_EQ(f.gqrMask, 4u);
            CHECK_EQ(f.gqrAssumed[2], kV + 2);
        } else {
            CHECK_EQ(c.dynamic, 1u);
            CHECK_EQ(f.gqrMask, 0u);
        }
    }
    // An in-region constant: known without any assumption.
    {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        b.Set(GqrReg(3), b.ConstI32(Gqr(0, 0, 5, 9)));
        b.PsqStore(b.Get(GprReg(3)), b.Get(FprReg(1)), b.Get(GqrReg(3)), false);
        b.Exit(0x80001004u);
        Function f = b.Finish();
        GqrAssumption none;
        CHECK_EQ(SpecializeGqr(f, none), 1u);
        CHECK_EQ(Count(f).imm, PsqKImm(Gqr(0, 0, 5, 9), false, false));
        CHECK_EQ(f.gqrMask, 0u);
    }
    // A write of a register value, a barrier, then a read: the reload after the barrier stays dynamic; without the
    // write, the same reload is assumed.
    for (bool write : {true, false}) {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        if (write) b.Set(GqrReg(4), b.Get(GprReg(5)));
        b.Interp(0x80001000u, kMffsF9);
        b.Set(FprReg(2), b.PsqLoad(b.Get(GprReg(3)), b.Get(GqrReg(4)), false));
        b.Exit(0x80001008u);
        Function f = b.Finish();
        SpecializeGqr(f, all);
        const PsqCount c = Count(f);
        CHECK_EQ(c.dynamic, write ? 1u : 0u);
        CHECK_EQ(f.gqrMask, write ? 0u : 0x10u);
    }
    // A call continuation: the read after the call is assumed even when the region wrote the GQR before the call
    // (the write notifies the runtime, which drops the region if the value differs; the continuation checks).
    {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        b.Set(GqrReg(5), b.Get(GprReg(6)));
        const BlockId cont = b.Call(0x80002000u, 0x80001008u);
        b.SetInsertBlock(cont);
        b.Set(FprReg(2), b.PsqLoad(b.Get(GprReg(3)), b.Get(GqrReg(5)), false));
        b.Exit(0x8000100Cu);
        Function f = b.Finish();
        SpecializeGqr(f, all);
        CHECK_EQ(Count(f).known, 1u);
        CHECK_EQ(f.gqrMask, 0x20u);
    }
}

TEST(Runtime_SdaSpecializationAndInvalidation) {
    // End-to-end multi-level non-leaf inlining, SDA r2/r13 specialization, .sdata2 float constant folding,
    // direct dispatch publication, and live invalidation when r2 or .sdata2 changes.
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;

    constexpr uint32_t kMain = 0x80004000u;
    constexpr uint32_t kMid = 0x80004200u;
    constexpr uint32_t kLeaf = 0x80004400u;
    constexpr uint32_t kMutateR2 = 0x80004600u;
    constexpr uint32_t kR2Base = 0x80028000u;
    constexpr uint32_t kR13Base = 0x80020000u;
    constexpr uint32_t kSdata2Slot = kR2Base - 0x10u;  // 0x80027FF0 (clean page)

    // Write float 2.5f (0x40200000) into .sdata2 slot.
    m->Write32(kSdata2Slot, 0x40200000u);

    // kLeaf: lfs f2, -16(r2); fadds f1, f1, f2; blr
    {
        Asm a(kLeaf);
        a.Word(poyo_test::ppc::DForm(Opcode::Lfs, 2, r2, -16));
        a.Word(poyo_test::ppc::AForm(Opcode::Fadds, 1, 1, 2, 0));
        a.blr();
        a.Finish();
        m->Load(a);
    }
    // kMid (non-leaf!): frame; bl kLeaf; unframe
    {
        Asm a(kMid);
        a.Prologue();
        a.blTo(kLeaf);
        a.Epilogue();
        a.Finish();
        m->Load(a);
    }
    // kMain: frame; bl kMid; bl kMid; unframe
    {
        Asm a(kMain);
        a.Prologue();
        a.blTo(kMid);
        a.blTo(kMid);
        a.Epilogue();
        a.Finish();
        m->Load(a);
    }
    // kMutateR2: addi r2, r2, 4; blr
    {
        Asm a(kMutateR2);
        a.addi(r2, r2, 4);
        a.blr();
        a.Finish();
        m->Load(a);
    }

    auto initState = [&](uint32_t r2Val) {
        State s = NewState();
        s.gpr[2] = r2Val;
        s.gpr[13] = kR13Base;
        s.fpr[1].ps0 = 1.0;
        s.fpr[1].ps1 = 1.0;
        return s;
    };

    // First call compiles with SDA r2/r13 specialized and .sdata2 folded (1.0 + 2.5 + 2.5).
    for (int i = 0; i < 8; ++i) CallAndCompare(*m, initState(kR2Base), kMain, "sda specialized");
    const poyo::CompileStats cs = m->engine->GetCompileStats();
    CHECK(cs.compiled >= 1u);
    CHECK(__atomic_load_n(m->engine->memory().DispatchEntry(kMain), __ATOMIC_ACQUIRE) != 0u);

    // Patch the folded .sdata2 float constant to 10.0f (0x41200000): must invalidate the region immediately!
    m->Write32(kSdata2Slot, 0x41200000u);
    CallAndCompare(*m, initState(kR2Base), kMain, "after sdata2 patch");

    // Mutate r2 from compiled code (kMutateR2 shifts r2 by +4, pointing -16(r2) to 0x80027FF4 = 4.0f).
    m->Write32(kSdata2Slot + 4u, 0x40800000u);  // 4.0f
    {
        State s = initState(kR2Base);
        CallAndCompare(*m, s, kMutateR2, "mutate r2");
        CallAndCompare(*m, initState(kR2Base + 4u), kMain, "after r2 change");
    }
}

TEST(Runtime_ParkedRegionRevivalAndDeadCallStores) {
    // Verifies ParkedRegion revival on toggled guest code (no unbounded recompiles) and EliminateDeadCallStores
    // caller invalidation when a callee prologue changes from overwriting r0 to reading r0.
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;

    constexpr uint32_t kToggle = 0x80005000u;
    constexpr uint32_t kCaller = 0x80005200u;
    constexpr uint32_t kCallee = 0x80005400u;

    // kToggle: addi r3, r3, 1; blr (toggled between +1 and +10)
    const uint32_t insnAdd1 = poyo_test::ppc::DForm(Opcode::Addi, r3, r3, 1);
    const uint32_t insnAdd10 = poyo_test::ppc::DForm(Opcode::Addi, r3, r3, 10);
    {
        Asm a(kToggle);
        a.Word(insnAdd1);
        a.blr();
        a.Finish();
        m->Load(a);
    }

    auto makeState = []() {
        State s = NewState();
        s.gpr[2] = 0x80028000u;
        s.gpr[13] = 0x80020000u;
        s.gpr[3] = 5u;
        return s;
    };

    // Compile both toggled versions once, then toggle 20 times: ParkedRegion must revive without recompiling.
    CallAndCompare(*m, makeState(), kToggle, "toggle init +1");
    auto writeWord = [&](uint32_t addr, uint32_t word) {
        const uint32_t be = poyo::Bswap32(word);
        m->engine->WriteDeferred(addr, &be, 4);
        m->engine->InvalidateIfChanged(addr, 4);
        m->ref->Write(addr, &be, 4);
    };
    writeWord(kToggle, insnAdd10);
    CallAndCompare(*m, makeState(), kToggle, "toggle init +10");
    const uint64_t compiledAfterTwo = m->engine->GetCompileStats().compiled;

    for (int i = 0; i < 20; ++i) {
        writeWord(kToggle, (i & 1) ? insnAdd10 : insnAdd1);
        CallAndCompare(*m, makeState(), kToggle, "toggle revived");
    }
    CHECK_EQ(m->engine->GetCompileStats().compiled, compiledAfterTwo);

    // EliminateDeadCallStores soundness: kCaller sets r0 = 77 and calls kCallee (non-leaf so not inlined).
    // Initially kCallee begins with `mflr r0` (overwriting r0), so kCaller drops StoreReg(r0).
    // Then kCallee is patched to `add r3, r3, r0` (reading r0): kCaller MUST invalidate and recompile!
    {
        Asm a(kCallee);
        a.mflr(r0);
        a.stwu(r1, -16, r1);
        a.stw(r0, 20, r1);
        a.addi(r3, r3, 3);
        a.Epilogue();
        a.Finish();
        m->Load(a);
    }
    {
        Asm a(kCaller);
        a.Prologue();
        a.addi(r0, r3, 72);  // r0 = r3 + 72 (= 77)
        a.blTo(kCallee);
        a.Epilogue();
        a.Finish();
        m->Load(a);
    }

    CallAndCompare(*m, makeState(), kCaller, "dead call store before patch");

    // Patch kCallee[0] from `mflr r0` to `add r3, r3, r0` (and skip saving r0 into stack frame).
    const uint32_t insnAddR3R3R0 = poyo_test::ppc::XForm(Opcode::Add, r3, r3, r0);
    writeWord(kCallee, insnAddR3R3R0);
    writeWord(kCallee + 4u, poyo_test::ppc::kBlr);
    CallAndCompare(*m, makeState(), kCaller, "dead call store after patch");
}
