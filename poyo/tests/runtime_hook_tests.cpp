// Hook results (Return / ContinueAt / RunOriginal / Exit), hooked pcs as region boundaries (fall-through, in-region
// branches, call continuations), SetHook invalidation (after compiling, and while the region is on the host stack),
// MEM1 mirror aliasing, reentrant hook calls, Precompile never reusing code that would run past a hooked pc, and
// leaf-hook fallback across arena reclamation.
#include "harness.h"
#include "runtime_test_util.h"

#include "poyo/engine.h"

using namespace rt_test;
using poyo::Engine;
using poyo::ExitKind;
using poyo::HookFn;
using poyo::HookResult;
using poyo::RunResult;
using poyo::State;

namespace {

constexpr uint32_t kF = 0x80010000u;  // functions under test
constexpr uint32_t kG = 0x80011000u;
constexpr uint32_t kCaller = 0x80012000u;

// A configurable hook: counts, adds to r3, optionally sets State::pc (ContinueAt) or another hook, returns `result`.
struct Hk {
    int calls = 0;
    HookResult result = HookResult::Return;
    uint32_t addR3 = 0;
    uint32_t continueAt = 0;
    Engine* engine = nullptr;
    uint32_t setPc = 0;  // SetHook(setPc, setFn, setUser) on the first call
    HookFn setFn = nullptr;
    void* setUser = nullptr;
    uint32_t seenPc = 0;
};
HookResult Generic(State& s, void* user) noexcept {
    Hk& h = *static_cast<Hk*>(user);
    ++h.calls;
    h.seenPc = s.pc;
    s.gpr[3] += h.addR3;
    if (h.result == HookResult::ContinueAt) s.pc = h.continueAt;
    if (h.setPc) {
        h.engine->SetHook(h.setPc, h.setFn, h.setUser);
        h.setPc = 0;
    }
    return h.result;
}

// A caller that calls `target` with a proper frame and returns r3 + 0x4000 (so the call goes through the host return
// stack and the continuation runs after the callee).
void LoadCaller(Machine& m, uint32_t target) {
    Asm a(kCaller);
    a.Prologue();
    a.blTo(target);
    a.addi(r3, r3, 0x4000);
    a.Epilogue();
    a.Finish();
    m.Load(a);
}

}  // namespace

TEST(RuntimeHooks_ResultKinds) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        // F: li r3, 1; li r3, 2; addi r3, r3, 10; blr
        Asm f(kF);
        f.li(r3, 1);
        f.li(r3, 2);
        f.addi(r3, r3, 10);
        f.blr();
        f.Finish();
        m->Load(f);
        LoadCaller(*m, kF);
        Hk h;
        m->engine->SetHook(kF, &Generic, &h);
        // Return: the hook stands in for F.
        h.addR3 = 5;
        CHECK_EQ(CallR3(*m, kF, 1), 6u);
        CHECK_EQ(CallR3(*m, kCaller, 1), 0x4006u);
        CHECK_EQ(h.seenPc, kF);
        // ContinueAt: skip F's first two words.
        h.result = HookResult::ContinueAt;
        h.continueAt = kF + 8;
        h.addR3 = 0;
        CHECK_EQ(CallR3(*m, kF, 7), 17u);
        CHECK_EQ(CallR3(*m, kCaller, 7), 0x4011u);
        // RunOriginal: F as if not hooked, after the hook.
        h.result = HookResult::RunOriginal;
        h.addR3 = 1000;
        CHECK_EQ(CallR3(*m, kF, 7), 12u);  // F overwrites r3
        CHECK_EQ(CallR3(*m, kCaller, 7), 0x400Cu);
        // Exit: Call returns HookExit with the state as the hook left it.
        h.result = HookResult::Exit;
        h.addR3 = 3;
        CHECK_EQ(CallR3(*m, kF, 7, ExitKind::HookExit), 10u);
        CHECK_EQ(CallR3(*m, kCaller, 7, ExitKind::HookExit), 10u);
        CHECK_EQ(h.calls, 8);
        // Cleared: the guest code runs.
        m->engine->ClearHook(kF);
        CHECK_EQ(CallR3(*m, kF, 7), 12u);
        CHECK_EQ(CallR3(*m, kCaller, 7), 0x400Cu);
        CHECK_EQ(h.calls, 8);
    });
}

TEST(RuntimeHooks_RunOriginalBranchBackFiresAgain) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        // F: entry: addi r3, r3, 1; cmpwi r3, 5; blt entry; blr  -- every branch back to the hooked entry fires it.
        Asm f(kF);
        const int entry = f.Label();
        f.Bind(entry);
        f.addi(r3, r3, 1);
        f.cmpwi(0, r3, 5);
        f.blt(entry);
        f.blr();
        f.Finish();
        m->Load(f);
        LoadCaller(*m, kF);
        Hk h;
        h.result = HookResult::RunOriginal;
        m->engine->SetHook(kF, &Generic, &h);
        CHECK_EQ(CallR3(*m, kF, 0), 5u);
        CHECK_EQ(h.calls, 5);
        CHECK_EQ(CallR3(*m, kCaller, 0), 0x4005u);
        CHECK_EQ(h.calls, 10);
    });
}

TEST(RuntimeHooks_MidFunctionFallThrough) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        // F: li r3, 1; [M] addi r3, r3, 1; addi r3, r3, 100; blr
        Asm f(kF);
        f.li(r3, 1);
        f.addi(r3, r3, 1);
        f.addi(r3, r3, 100);
        f.blr();
        f.Finish();
        m->Load(f);
        LoadCaller(*m, kF);
        CHECK_EQ(CallR3(*m, kF, 0), 102u);  // compiled without the hook first
        Hk h;
        h.addR3 = 1000;
        h.result = HookResult::RunOriginal;
        m->engine->SetHook(kF + 4, &Generic, &h);  // after the region compiled: it is dropped
        CHECK_EQ(CallR3(*m, kF, 0), 1102u);
        CHECK_EQ(h.calls, 1);
        CHECK_EQ(h.seenPc, kF + 4);
        CHECK_EQ(CallR3(*m, kCaller, 0), 0x4000u + 1102u);
        CHECK_EQ(h.calls, 2);
        h.result = HookResult::ContinueAt;  // skip the hooked instruction
        h.continueAt = kF + 8;
        CHECK_EQ(CallR3(*m, kF, 0), 1101u);
        h.result = HookResult::Exit;  // leave mid-function
        CHECK_EQ(CallR3(*m, kCaller, 0, ExitKind::HookExit), 1001u);
        m->engine->ClearHook(kF + 4);
        CHECK_EQ(CallR3(*m, kF, 0), 102u);
        CHECK_EQ(CallR3(*m, kCaller, 0), 0x4000u + 102u);
        CHECK_EQ(h.calls, 4);
    });
}

TEST(RuntimeHooks_InRegionBranchAndCallContinuation) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        // F: cmpwi r3, 0; beq T; li r4, 1; T: addi r5, r5, 1; bl G; [C] addi r3, r3, 7; ...; blr
        // G: addi r3, r3, 1; blr (a small leaf: may be inlined, which must not hide C)
        Asm f(kF);
        const int t = f.Label();
        f.Prologue();
        f.cmpwi(0, r3, 0);
        f.beq(t);
        f.li(r4, 1);
        f.Bind(t);
        f.addi(r5, r5, 1);
        f.blTo(kG);
        const uint32_t cont = f.pc();
        f.addi(r3, r3, 7);
        f.Epilogue();
        f.Finish();
        m->Load(f);
        const uint32_t target = f.Address(t);
        Asm g(kG);
        g.addi(r3, r3, 1);
        g.blr();
        g.Finish();
        m->Load(g);
        CHECK_EQ(CallR3(*m, kF, 0), 8u);
        Hk branch, after;
        branch.addR3 = 100;
        branch.result = HookResult::RunOriginal;
        after.addR3 = 1000;
        after.result = HookResult::RunOriginal;
        m->engine->SetHook(target, &Generic, &branch);
        m->engine->SetHook(cont, &Generic, &after);
        CHECK_EQ(CallR3(*m, kF, 0), 1108u);  // taken branch to T
        CHECK_EQ(CallR3(*m, kF, 5), 1113u);  // fall-through into T
        CHECK_EQ(branch.calls, 2);
        CHECK_EQ(after.calls, 2);
        CHECK_EQ(branch.seenPc, target);
        CHECK_EQ(after.seenPc, cont);
        // A hook inside the small leaf: never inlined past it.
        Hk leaf;
        leaf.addR3 = 10000;
        leaf.result = HookResult::RunOriginal;
        m->engine->SetHook(kG + 4, &Generic, &leaf);  // G's blr
        CHECK_EQ(CallR3(*m, kF, 0), 11108u);
        CHECK_EQ(leaf.calls, 1);
    });
}

TEST(RuntimeHooks_SetHookWhileRegionOnStack) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        // F: frame; bl G; [Y] addi r3, r3, 1; frame; blr. G is hooked; its hook hooks Y, inside F's compiled region,
        // while F waits for the call to return.
        Asm f(kF);
        f.Prologue();
        f.blTo(kG);
        const uint32_t y = f.pc();
        f.addi(r3, r3, 1);
        f.Epilogue();
        f.Finish();
        m->Load(f);
        Asm g(kG);
        g.blr();
        g.Finish();
        m->Load(g);
        CHECK_EQ(CallR3(*m, kF, 0), 1u);  // F compiled, no hooks
        Hk hy;
        hy.addR3 = 100;
        hy.result = HookResult::RunOriginal;
        Hk hg;
        hg.addR3 = 10;
        hg.engine = m->engine.get();
        hg.setPc = y;
        hg.setFn = &Generic;
        hg.setUser = &hy;
        m->engine->SetHook(kG, &Generic, &hg);
        CHECK_EQ(CallR3(*m, kF, 0), 111u);
        CHECK_EQ(hg.calls, 1);
        CHECK_EQ(hy.calls, 1);
        CHECK_EQ(CallR3(*m, kF, 0), 111u);
        CHECK_EQ(hy.calls, 2);
    });
}

TEST(RuntimeHooks_MirrorAliasingAndReentrant) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        constexpr uint32_t kH = 0x80013000u, kH2 = 0x80013100u;
        m->Load(ConstFn(kH, 0));
        LoadCaller(*m, kH);

        // SetHook through a MEM1 mirror aliases the canonical address, and ClearHook(canonical) removes it.
        Hk h;
        h.addR3 = 5;
        m->engine->SetHook(kH + 0x02000000u, &Generic, &h);
        CHECK_EQ(CallR3(*m, kCaller, 1), 0x4006u);
        CHECK_EQ(h.calls, 1);
        m->engine->ClearHook(kH);
        CHECK_EQ(CallR3(*m, kCaller, 1), 0x4000u);
        CHECK_EQ(h.calls, 1);

        // A hook that calls back into guest code (nested trampolines on one host stack).
        Asm g(kG);
        g.mullw(r3, r3, r3);
        g.blr();
        g.Finish();
        m->Load(g);

        struct ReentrantCtx {
            Engine* engine = nullptr;
            uint32_t callee = 0;
            int calls = 0;
        } re{m->engine.get(), kG, 0};

        m->engine->SetHook(
            kH2,
            [](State& s, void* user) noexcept -> HookResult {
                auto* ctx = static_cast<ReentrantCtx*>(user);
                ++ctx->calls;
                const uint32_t lr = s.lr;
                s.gpr[3] += 1;
                const RunResult r = ctx->engine->Call(s, ctx->callee);
                if (r.kind != ExitKind::Returned) return HookResult::Exit;
                s.lr = lr;
                s.gpr[3] += 1000;
                return HookResult::Return;
            },
            &re);

        Asm c(kF);
        c.Prologue(true);
        c.li(r3, 4);
        c.blTo(kH2);
        c.addi(r3, r3, 1);
        c.mr(r31, r3);
        c.li(r3, 2);
        c.blTo(kH2);  // again, from the cache
        c.add(r3, r3, r31);
        c.Epilogue(true);
        c.Finish();
        m->Load(c);

        State s = NewState();
        const RunResult res = m->engine->Call(s, kF);
        CHECK(res.kind == ExitKind::Returned);
        CHECK_EQ(s.gpr[3], 1026u + 1009u);
        CHECK_EQ(re.calls, 2);
        CHECK_EQ(s.gpr[1], kStackTop);
    });
}

TEST(RuntimeHooks_Precompile) {
    if (!Machine::Create(Mode::Native)->native) return;
    // F: li r3, 1; [M] addi r3, r3, 2; addi r3, r3, 4; blr
    Asm f(kF);
    f.li(r3, 1);
    f.addi(r3, r3, 2);
    f.addi(r3, r3, 4);
    f.blr();
    f.Finish();
    const uint32_t mPc = kF + 4;
    {  // Precompile with the hook set, and a hook set after Precompile staged F
        auto m = Machine::Create(Mode::Native, PrecompileOptions(2));
        m->Load(f);
        Hk h;
        h.addR3 = 100;
        h.result = HookResult::RunOriginal;
        m->engine->SetHook(mPc, &Generic, &h);
        const uint32_t pcs[] = {kF};
        m->engine->Precompile(pcs, 1);
        m->engine->WaitForPrecompile();
        CHECK_EQ(CallR3(*m, kF, 0), 107u);
        CHECK_EQ(h.calls, 1);
        m->engine->ClearHook(mPc);
        auto m2 = Machine::Create(Mode::Native, PrecompileOptions(2));
        m2->Load(f);
        m2->engine->Precompile(pcs, 1);
        m2->engine->WaitForPrecompile();
        CHECK(m2->engine->GetCompileStats().precompiled >= 1);
        Hk h2;
        h2.addR3 = 100;
        h2.result = HookResult::RunOriginal;
        m2->engine->SetHook(mPc, &Generic, &h2);
        CHECK_EQ(CallR3(*m2, kF, 0), 107u);
        CHECK_EQ(h2.calls, 1);
    }
}

// Regression for leaf-hook executable-code UAF: a leaf hook returning non-Return (RunOriginal / ContinueAt) while
// arena reclamation runs inside LeafHookFallbackFromCode must return into permanent stub memory (< stubs_.end),
// never into the reclaimed leaf-hook trampoline.
TEST(RuntimeHooks_LeafFallbackSurvivesReclaim) {
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    constexpr uint32_t kAlt = 0x80011000u;
    constexpr uint32_t kFlushHook = 0x80013000u;
    // kF: r3 += 10; blr
    Asm f(kF);
    f.addi(r3, r3, 10);
    f.blr();
    f.Finish();
    m->Load(f);
    // kAlt: r3 += 20; blr
    Asm alt(kAlt);
    alt.addi(r3, r3, 20);
    alt.blr();
    alt.Finish();
    m->Load(alt);
    // kFlushHook: blr (no-op until hooked to call Flush() + Return)
    Asm fl(kFlushHook);
    fl.blr();
    fl.Finish();
    m->Load(fl);
    // kCaller: frame; bl kFlushHook; bl kF; bl kF; restore; blr
    Asm caller(kCaller);
    caller.Prologue();
    caller.blTo(kFlushHook);
    caller.blTo(kF);
    caller.blTo(kF);
    caller.Epilogue();
    caller.Finish();
    m->Load(caller);

    struct Ctx {
        Engine* engine = nullptr;
        uint32_t calls = 0;
        uint32_t altPc = 0;
    } ctx{m->engine.get(), 0, kAlt};

    m->engine->SetLeafHook(
        kF,
        [](State& s, void* u) noexcept -> HookResult {
            auto* c = static_cast<Ctx*>(u);
            const uint32_t n = c->calls++;
            if (n == 0) return HookResult::RunOriginal;
            if (n == 1) {
                s.pc = c->altPc;
                return HookResult::ContinueAt;
            }
            s.gpr[3] += 1;
            return HookResult::Return;
        },
        &ctx);

    // Prime compilation + leaf stub before installing the flushing hook.
    CHECK_EQ(CallR3(*m, kCaller, 1), 31u);  // 1 + 10 (RunOriginal) + 20 (ContinueAt kAlt)
    ctx.calls = 0;
    m->engine->SetHook(
        kFlushHook,
        [](State&, void* u) noexcept -> HookResult {
            // Flush() marks reclaimPending_ = true while active_ > 0; returning Return takes HookFromCode's
            // lock-free fast path without reclaiming yet, so reclaim runs inside LeafHookFallbackFromCode when
            // kCaller immediately calls kF and its leaf hook returns RunOriginal.
            static_cast<Engine*>(u)->Flush();
            return HookResult::Return;
        },
        m->engine.get());
    const uint64_t reclaimsBefore = m->stats().reclaims;
    CHECK_EQ(CallR3(*m, kCaller, 5), 35u);  // 5 + 10 + 20
    CHECK(m->stats().reclaims > reclaimsBefore);
}
