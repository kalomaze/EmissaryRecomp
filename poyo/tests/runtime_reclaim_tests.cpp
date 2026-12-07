// Code reclamation while compiled frames exist on host stacks (jit_abi.h "Reclamation"): guest fibers on real host
// fibers (test_fiber.h) suspended inside hooks while another fiber flushes or fills the code arena and keeps running;
// nested activations; a frame left pointing at the stale-return stub by an earlier reclaim under newer frames; several
// host threads stopped by the handshake (run under TSan too); and rewriting frames across many suspended activations.
#include "harness.h"
#include "runtime_test_util.h"
#include "test_fiber.h"

#include "poyo/engine.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

using namespace rt_test;
using poyo::Engine;
using poyo::EngineOptions;
using poyo::ExitKind;
using poyo::HookResult;
using poyo::RunResult;
using poyo::State;
using poyo_test::DestroyFiber;
using poyo_test::Fiber;
using poyo_test::InitMainFiber;
using poyo_test::MakeFiber;
using poyo_test::SwitchFiber;

namespace {

// ---------------------------------------------------------------------------------------------------------------
// Guest code

constexpr uint32_t kF = 0x80040000u;      // F: frame; bl G; addi r3, r3, 1; frame; blr
constexpr uint32_t kG = 0x80041000u;      // G: frame; bl H1; addi r3, r3, 10; bl H2; addi r3, r3, 100; frame; blr
constexpr uint32_t kH1 = 0x80042000u;     // hooked (guest code: blr)
constexpr uint32_t kH2 = 0x80042100u;     // hooked
constexpr uint32_t kN = 0x80042200u;      // hooked: a nested activation of kK
constexpr uint32_t kK = 0x80043000u;      // K: frame; bl H1; addi r3, r3, 1000; frame; blr
constexpr uint32_t kFl = 0x80042300u;     // hooked: Flush
constexpr uint32_t kChurn = 0x80050000u;  // churn(): frame; bl FL?; bl c0 .. c(n-1); frame; blr
constexpr uint32_t kLeaves = 0x80060000u; // c_i: mflr r0; mtlr r0; addi r3, r3, 1; blr (not inlinable: writes LR)
constexpr uint32_t kLeafCount = 400;

void LoadGuest(Machine& m, bool g2, bool nested) {
    Asm f(kF);
    f.Prologue();
    f.blTo(nested ? kN : kG);
    f.addi(r3, r3, 1);
    f.Epilogue();
    f.Finish();
    m.Load(f);
    Asm g(kG);
    g.Prologue();
    g.blTo(kH1);
    g.addi(r3, r3, 10);
    if (g2) g.blTo(kH2);
    g.addi(r3, r3, 100);
    g.Epilogue();
    g.Finish();
    m.Load(g);
    for (uint32_t pc : {kH1, kH2, kN, kFl}) {
        Asm h(pc);
        h.blr();
        h.Finish();
        m.Load(h);
    }
    Asm k(kK);
    k.Prologue();
    k.blTo(kG);
    k.addi(r3, r3, 1000);
    k.Epilogue();
    k.Finish();
    m.Load(k);
    for (uint32_t i = 0; i < kLeafCount; ++i) {
        Asm c(kLeaves + 0x40 * i);
        c.mflr(r0);
        c.mtlr(r0);
        c.addi(r3, r3, 1);
        c.blr();
        c.Finish();
        m.Load(c);
    }
}

// churn: optional Flush hook, then calls `count` leaves starting at `first` (fresh code over the dropped one).
void LoadChurn(Machine& m, bool flush, uint32_t first, uint32_t count) {
    Asm a(kChurn);
    a.Prologue();
    if (flush) a.blTo(kFl);
    for (uint32_t i = 0; i < count; ++i) a.blTo(kLeaves + 0x40 * ((first + i) % kLeafCount));
    a.Epilogue();
    a.Finish();
    m.Load(a);
}

// ---------------------------------------------------------------------------------------------------------------
// The scenario: fiber A runs F (G, H1 ...); hooks on H1 / H2 switch to fiber B, which runs churn (flushing or filling
// the arena) and switches back.

struct World {
    Machine* m = nullptr;
    Fiber main, a, b;
    State sa, sb;
    RunResult ra;
    int switches = 0;  // A -> B switches so far
    int bRuns = 0;
    bool flush = true;
    uint32_t churnLeaves = 64;
    bool aDone = false;
};
World* g_world = nullptr;

HookResult SwitchHook(State& s, void*) noexcept {
    World& w = *g_world;
    ++w.switches;
    s.gpr[3] += 0x10000;
    SwitchFiber(w.b);
    return HookResult::Return;
}
HookResult FlushHook(State&, void*) noexcept {
    g_world->m->engine->Flush();
    return HookResult::Return;
}
HookResult NestedHook(State& s, void*) noexcept {
    // A nested activation on the same State: K -> G -> H1 (switches to B) ...
    const uint32_t lr = s.lr;
    const RunResult r = g_world->m->engine->Call(s, kK);
    s.lr = lr;
    return r.kind == ExitKind::Returned ? HookResult::Return : HookResult::Exit;
}

void FiberA(void*) {
    World& w = *g_world;
    w.sa = NewState();
    w.ra = w.m->engine->Call(w.sa, kF);
    w.aDone = true;
    SwitchFiber(w.main);
}

void FiberB(void*) {
    World& w = *g_world;
    for (;;) {
        // Fresh code each time (different leaves), so the arena's reused bytes differ from what A's frames ran.
        // Without a flush: rewrite and rerun churn (a new region each time) until the arena filled up once.
        const uint64_t stops = w.m->stats().worldStops;
        for (uint32_t round = 0; round < 64; ++round) {
            LoadChurn(*w.m, w.flush, static_cast<uint32_t>(w.bRuns) * 37u + round, w.churnLeaves);
            w.sb = NewState();
            w.sb.gpr[1] = kStackTop - 0x80000;  // its own guest stack: A's frames hold saved LRs
            const RunResult r = w.m->engine->Call(w.sb, kChurn);
            CHECK(r.kind == ExitKind::Returned);
            CHECK_EQ(w.sb.gpr[3], w.churnLeaves);
            if (w.flush || !w.m->native || w.m->stats().worldStops != stops) break;
        }
        ++w.bRuns;
        SwitchFiber(w.a);
    }
}

// Runs the scenario; returns A's r3.
uint32_t RunScenario(Machine& m, bool flush, bool g2, bool nested, uint32_t churnLeaves) {
    World w;
    w.m = &m;
    w.flush = flush;
    w.churnLeaves = churnLeaves;
    g_world = &w;
    LoadGuest(m, g2, nested);
    m.engine->SetHook(kH1, &SwitchHook, nullptr);
    m.engine->SetHook(kH2, &SwitchHook, nullptr);
    m.engine->SetHook(kN, &NestedHook, nullptr);
    m.engine->SetHook(kFl, &FlushHook, nullptr);
    InitMainFiber(w.main);
    MakeFiber(w.a, &FiberA, nullptr);
    MakeFiber(w.b, &FiberB, nullptr);
    // Warm up: compile F, G (and K) once so A's frames point into compiled code when it is suspended.
    {
        m.engine->ClearHook(kH1);
        m.engine->ClearHook(kH2);
        State s = NewState();
        m.engine->Call(s, kF);
        m.engine->SetHook(kH1, &SwitchHook, nullptr);
        m.engine->SetHook(kH2, &SwitchHook, nullptr);
    }
    SwitchFiber(w.a);
    DestroyFiber(w.a);
    DestroyFiber(w.b);
    CHECK(w.aDone);
    CHECK(w.ra.kind == ExitKind::Returned);
    CHECK_EQ(w.switches, w.bRuns);
    g_world = nullptr;
    return w.sa.gpr[3];
}

}  // namespace

TEST(RuntimeReclaim_FiberFlushWhileSuspended) {
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    const uint32_t r3 = RunScenario(*m, true, false, false, 64);
    CHECK_EQ(r3, 0x10000u + 10u + 100u + 1u);
    const auto st = m->stats();
    CHECK(st.reclaims >= 1);
    CHECK(st.worldStops >= 1);
    CHECK(st.framesRewritten >= 2);  // F's frame (host return into F) and G's call of H1
}

TEST(RuntimeReclaim_FiberArenaFullWhileSuspended) {
    EngineOptions o;
    o.codeBytes = 64u << 10;  // B's churn fills it several times over
    auto m = Machine::Create(Mode::Native, o);
    if (!m->native) return;
    const uint32_t r3 = RunScenario(*m, false, false, false, kLeafCount);
    CHECK_EQ(r3, 0x10000u + 10u + 100u + 1u);
    const auto st = m->stats();
    CHECK(st.worldStops >= 1);
    CHECK(st.framesRewritten >= 2);
    std::fprintf(stderr, "  arena full: %llu world stops, %llu frames rewritten\n",
                 static_cast<unsigned long long>(st.worldStops), static_cast<unsigned long long>(st.framesRewritten));
}

TEST(RuntimeReclaim_FiberTwoReclaimsStaleFrameInTheMiddle) {
    // A is suspended twice (H1, then H2 from G's re-compiled continuation): the first reclaim leaves F's frame on the
    // stale-return stub; at the second, newer frames above it point into the new arena and are rewritten, F's stays.
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    const uint32_t r3 = RunScenario(*m, true, true, false, 64);
    CHECK_EQ(r3, 0x20000u + 10u + 100u + 1u);
    CHECK(m->stats().worldStops >= 2);
}

TEST(RuntimeReclaim_FiberNestedActivations) {
    // F -> N (hook: a nested Call of K on the same State) -> K -> G -> H1 (switch to B): the outer activation's
    // frames (F) and the inner one's (K, G) are both suspended across B's flushes.
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    const uint32_t r3 = RunScenario(*m, true, true, true, 64);
    CHECK_EQ(r3, 0x20000u + 10u + 100u + 1000u + 1u);
    const auto st = m->stats();
    CHECK(st.worldStops >= 2);
    CHECK(st.framesRewritten >= 4);
}

// ---------------------------------------------------------------------------------------------------------------
// Host threads: each runs guest loops through many regions while another thread flushes, and the arena is small
// enough to fill; every reclaim must stop all of them at a boundary first.

namespace {
constexpr uint32_t kLoop = 0x80070000u;  // loop(r31 = n): n times call 16 leaves; r3 += 16 each
HookResult YieldHook(State&, void*) noexcept {
    std::this_thread::yield();
    return HookResult::Return;
}
}  // namespace

TEST(RuntimeReclaim_ThreadsHandshake) {
    ForBothModes([](Mode mode) {
        EngineOptions o;
        o.codeBytes = 64u << 10;
        auto m = Machine::Create(mode, o);
        LoadGuest(*m, false, false);
        constexpr uint32_t kThreads = 4;
        constexpr uint32_t kIters = 40;
        constexpr uint32_t kHy = 0x80042400u;
        {
            Asm h(kHy);
            h.blr();
            h.Finish();
            m->Load(h);
        }
        m->engine->SetHook(kHy, &YieldHook, nullptr);
        for (uint32_t t = 0; t < kThreads; ++t) {
            Asm a(kLoop + 0x1000 * t);
            const int loop = a.Label();
            a.Prologue();
            a.li(r30, 0);
            a.Bind(loop);
            for (uint32_t i = 0; i < 16; ++i) a.blTo(kLeaves + 0x40 * ((t * 53 + i * 7) % kLeafCount));
            a.blTo(kHy);
            a.addi(r30, r30, 1);
            a.cmpw(0, r30, r31);
            a.blt(loop);
            a.Epilogue();
            a.Finish();
            m->Load(a);
        }
        std::atomic<bool> stop{false};
        std::atomic<uint32_t> bad{0};
        std::vector<std::thread> threads;
        for (uint32_t t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t, mode] {
                const uint32_t rounds = mode == Mode::Native ? 20 : 4;  // IR mode rebuilds everything per flush
                for (uint32_t round = 0; round < rounds; ++round) {
                    State s = NewState();
                    s.gpr[1] = kStackTop - 0x10000 * t;  // a guest stack per thread
                    s.gpr[31] = kIters;
                    const RunResult r = m->engine->Call(s, kLoop + 0x1000 * t);
                    if (r.kind != ExitKind::Returned || s.gpr[3] != 16 * kIters) bad.fetch_add(1);
                }
            });
        }
        std::thread flusher([&] {
            while (!stop.load(std::memory_order_acquire)) {
                m->engine->Flush();
                std::this_thread::sleep_for(std::chrono::microseconds(mode == Mode::Native ? 200 : 2000));
            }
        });
        for (std::thread& t : threads) t.join();
        stop.store(true, std::memory_order_release);
        flusher.join();
        CHECK_EQ(bad.load(), 0u);
        const auto st = m->stats();
        CHECK(st.reclaims >= 1);
        std::fprintf(stderr, "  %s: %llu reclaims, %llu world stops, %llu frames rewritten, max pause %.1f us\n",
                     ModeName(mode), static_cast<unsigned long long>(st.reclaims),
                     static_cast<unsigned long long>(st.worldStops),
                     static_cast<unsigned long long>(st.framesRewritten), st.maxWorldStopNs / 1000.0);
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Pause time: N fibers suspended in a hook, each with D guest frames, then one Flush + lookup.

namespace {
constexpr uint32_t kDeep = 0x80080000u;  // deep(r3 = depth): frame; if r3 > 0 { r3 -= 1; bl deep }; else bl H; ...
struct PauseWorld {
    Machine* m = nullptr;
    Fiber main;
    std::vector<Fiber> fibers;
    std::vector<State> states;
    uint32_t done = 0;
};
PauseWorld* g_pause = nullptr;
HookResult ParkHook(State&, void*) noexcept {
    SwitchFiber(g_pause->main);
    return HookResult::Return;
}
void PauseFiber(void* arg) {
    PauseWorld& w = *g_pause;
    const size_t i = reinterpret_cast<uintptr_t>(arg);
    w.states[i] = NewState();
    w.states[i].gpr[3] = 32;
    w.states[i].gpr[1] = kStackTop - 0x10000 * static_cast<uint32_t>(i);
    const RunResult r = w.m->engine->Call(w.states[i], kDeep);
    CHECK(r.kind == ExitKind::Returned);
    ++w.done;
    SwitchFiber(w.main);
}
}  // namespace

TEST(RuntimeReclaim_PauseTime) {
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    LoadGuest(*m, false, false);
    {
        Asm a(kDeep);
        const int leaf = a.Label();
        a.Prologue();
        a.cmpwi(0, r3, 0);
        a.beq(leaf);
        a.addi(r3, r3, -1);
        a.blTo(kDeep);
        a.Epilogue();
        a.Bind(leaf);
        a.blTo(kH1);
        a.Epilogue();
        a.Finish();
        m->Load(a);
    }
    m->engine->SetHook(kH1, &ParkHook, nullptr);
    for (const uint32_t n : {1u, 16u, 64u}) {
        PauseWorld w;
        w.m = m.get();
        g_pause = &w;
        InitMainFiber(w.main);
        w.fibers.resize(n);
        w.states.resize(n);
        for (uint32_t i = 0; i < n; ++i)
            MakeFiber(w.fibers[i], &PauseFiber, reinterpret_cast<void*>(uintptr_t{i}), 1u << 20);
        for (uint32_t i = 0; i < n; ++i) SwitchFiber(w.fibers[i]);  // each parks in the hook with 34 frames
        const uint64_t before = m->stats().framesRewritten;
        m->engine->Flush();
        State s = NewState();
        s.gpr[1] = kStackTop - 0x800000;
        LoadChurn(*m, false, 0, 1);
        m->engine->Call(s, kChurn);  // its first lookup reclaims
        const auto st = m->stats();
        std::fprintf(stderr, "  %u suspended activations: %llu frames rewritten, pause %.1f us\n", n,
                     static_cast<unsigned long long>(st.framesRewritten - before), st.lastWorldStopNs / 1000.0);
        CHECK(st.framesRewritten - before >= uint64_t{33} * n);
        for (uint32_t i = 0; i < n; ++i) SwitchFiber(w.fibers[i]);  // each returns through its rewritten frames
        for (uint32_t i = 0; i < n; ++i) DestroyFiber(w.fibers[i]);
        CHECK_EQ(w.done, n);
        g_pause = nullptr;
    }
}
