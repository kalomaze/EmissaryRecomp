// End-to-end tests of the Engine through its public API (plus the runtime's introspection counters), on real PPC
// programs assembled into guest memory. Core tests run in both modes (native backend where the host has one, and the
// IR interpreter) and, where meaningful, compare the final State and memory with the reference interpreter.
#include "runtime_test_util.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif (defined(__linux__) || defined(__APPLE__)) && (defined(__x86_64__) || defined(__aarch64__))
#include <unwind.h>
#endif

using namespace rt_test;
using poyo::CompileStats;
using poyo::Engine;
using poyo::EngineOptions;
using poyo::ExitKind;
using poyo::HookResult;
using poyo::RunResult;
using poyo::State;
using poyo::ir::ExitReason;

namespace {

constexpr uint32_t kCode = 0x80003000u;
constexpr uint32_t kData = 0x80100000u;

// Engine::Call vs the reference interpreter from the same state; compares kinds, states (pc too for host exits)
// and the given memory range. Returns the engine's final state.
State CallAndCompare(Machine& m, const State& init, uint32_t pc, ExitKind expect, uint32_t memAt = kData,
                     uint32_t memSize = 0x1000) {
    State s = init;
    State r = init;
    const RunResult got = m.engine->Call(s, pc);
    const ExitReason want = m.RefCall(r, pc);
    CHECK_MSG(got.kind == expect, "engine exit %s, expected %s", KindName(got.kind), KindName(expect));
    CHECK_MSG(KindOf(want) == expect, "reference exit %s, expected %s", KindName(KindOf(want)), KindName(expect));
    std::string diff;
    CHECK_MSG(SameState(s, r, &diff, expect != ExitKind::Returned), "state differs from the reference: %s",
              diff.c_str());
    CHECK_MSG(SameMemory(m, memAt, memSize, &diff), "memory differs from the reference: %s", diff.c_str());
    CHECK_MSG(SameMemory(m, kStackTop - 0x1000, 0x1000, &diff), "stack differs from the reference: %s", diff.c_str());
    return s;
}

// A guest routine that stores r5 to the address in r4 (stw r5, 0(r4); blr).
Asm StoreFn(uint32_t at) {
    Asm a(at);
    a.stw(r5, 0, r4);
    a.blr();
    a.Finish();
    return a;
}

uint64_t Regions(const Machine& m) {
    const auto s = m.stats();
    return s.nativeRegions + s.irRegions;
}

}  // namespace

TEST(Runtime_StraightLine) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        Asm a(kCode);
        a.li(r3, 5);
        a.addi(r3, r3, 7);
        a.li(r4, 3);
        a.mullw(r5, r3, r4);
        a.add(r3, r5, r3);
        a.subf(r6, r4, r3);
        a.cmpwi(0, r6, 45);
        a.cmplwi(1, r3, 100);
        a.blr();
        a.Finish();
        m->Load(a);
        const State s = CallAndCompare(*m, NewState(), kCode, ExitKind::Returned);
        CHECK_EQ(s.gpr[3], 48u);
        CHECK_EQ(s.gpr[6], 45u);
        CHECK_EQ(s.lr, kSentinel);
    });
}

TEST(Runtime_Loop) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        Asm a(kCode);
        a.li(r3, 0);
        a.li(r4, 1000);
        a.mtctr(r4);
        a.li(r5, 0);
        a.LoadImm(r6, kData);
        const int loop = a.Label();
        a.Bind(loop);
        a.addi(r5, r5, 1);
        a.add(r3, r3, r5);
        a.slwi(r7, r5, 2);
        a.stwx(r3, r6, r7);
        a.bdnz(loop);
        // a second loop on a compare
        a.li(r8, 0);
        const int loop2 = a.Label();
        a.Bind(loop2);
        a.addi(r8, r8, 3);
        a.cmpwi(0, r8, 300);
        a.blt(loop2);
        a.blr();
        a.Finish();
        m->Load(a);
        const State s = CallAndCompare(*m, NewState(), kCode, ExitKind::Returned, kData, 0x1000);
        CHECK_EQ(s.gpr[3], 500500u);
        CHECK_EQ(s.gpr[8], 300u);
        CHECK_EQ(m->Read32(kData + 4000), 500500u);
    });
}

namespace {
// fib(r3) recursively; returns in r3.
Asm FibProgram(uint32_t at) {
    Asm a(at);
    const int fib = a.Label(), base = a.Label();
    a.Bind(fib);
    a.cmpwi(0, r3, 2);
    a.blt(base);
    a.Prologue(true);
    a.mr(r31, r3);
    a.addi(r3, r31, -1);
    a.bl(fib);
    a.mr(r30, r3);
    a.addi(r3, r31, -2);
    a.bl(fib);
    a.add(r3, r3, r30);
    a.Epilogue(true);
    a.Bind(base);
    a.blr();
    a.Finish();
    return a;
}

// sum(r3) = r3 + sum(r3 - 1), sum(0) = 0, recursively (one frame per level).
Asm SumProgram(uint32_t at) {
    Asm a(at);
    const int sum = a.Label(), zero = a.Label();
    a.Bind(sum);
    a.cmpwi(0, r3, 0);
    a.beq(zero);
    a.Prologue(true);
    a.mr(r31, r3);
    a.addi(r3, r3, -1);
    a.bl(sum);
    a.add(r3, r3, r31);
    a.Epilogue(true);
    a.Bind(zero);
    a.blr();
    a.Finish();
    return a;
}
}  // namespace

TEST(Runtime_RecursionFib) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        m->Load(FibProgram(kCode));
        State init = NewState();
        init.gpr[3] = 20;
        const State s = CallAndCompare(*m, init, kCode, ExitKind::Returned);
        CHECK_EQ(s.gpr[3], 6765u);
        CHECK_EQ(s.gpr[1], kStackTop);
    });
}

TEST(Runtime_DeepRecursionPastBudget) {
    // 30,000 nested guest calls with a 16 KiB host stack budget (~1,000 frames): the return stack resets many times
    // and the returns go through the mismatch path.
    ForBothModes([](Mode mode) {
        EngineOptions o;
        o.hostStackBudget = 16u << 10;
        auto m = Machine::Create(mode, o);
        m->Load(SumProgram(kCode));
        State init = NewState();
        init.gpr[3] = 30000;
        const State s = CallAndCompare(*m, init, kCode, ExitKind::Returned, kStackTop - 0x80000, 0x80000);
        CHECK_EQ(s.gpr[3], 450015000u);
        // And again with the default budget (no resets), from the cache.
        auto m2 = Machine::Create(mode);
        m2->Load(SumProgram(kCode));
        init.gpr[3] = 20000;
        const State s2 = CallAndCompare(*m2, init, kCode, ExitKind::Returned);
        CHECK_EQ(s2.gpr[3], 200010000u);
    });
}

TEST(Runtime_LongjmpAndLrTricks) {
    // setjmp / longjmp across five guest frames (the host frames go stale: mismatch path), and a callee that returns
    // past the instruction after its call site (LR + 4).
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        constexpr uint32_t kBuf = kData + 0x100;
        Asm a(kCode);
        const int setjmp = a.Label(), longjmp = a.Label(), deep = a.Label(), dojmp = a.Label(), after = a.Label(),
                  skip = a.Label();
        a.Prologue(true);
        a.LoadImm(r10, kBuf);
        a.li(r29, 0);
        a.bl(skip);
        a.li(r29, 77);  // skipped
        a.bl(setjmp);
        a.cmpwi(0, r3, 0);
        a.bne(after);
        a.li(r3, 5);
        a.bl(deep);
        a.li(r3, 99);  // never reached
        a.Bind(after);
        a.addi(r3, r3, 100);
        a.add(r3, r3, r29);
        a.Epilogue(true);
        a.Bind(setjmp);
        a.mflr(r11);
        a.stw(r11, 0, r10);
        a.stw(r1, 4, r10);
        a.li(r3, 0);
        a.blr();
        a.Bind(longjmp);
        a.lwz(r11, 0, r10);
        a.lwz(r1, 4, r10);
        a.mtlr(r11);
        a.li(r3, 1);
        a.blr();
        a.Bind(deep);
        a.cmpwi(0, r3, 0);
        a.beq(dojmp);
        a.Prologue();
        a.addi(r3, r3, -1);
        a.bl(deep);
        a.Epilogue();
        a.Bind(dojmp);
        a.b(longjmp);
        a.Bind(skip);
        a.mflr(r11);
        a.addi(r11, r11, 4);
        a.mtlr(r11);
        a.blr();
        a.Finish();
        m->Load(a);
        const State s = CallAndCompare(*m, NewState(), kCode, ExitKind::Returned);
        CHECK_EQ(s.gpr[3], 101u);
        CHECK_EQ(s.gpr[1], kStackTop);
        // A second run from the cache.
        const State s2 = CallAndCompare(*m, NewState(), kCode, ExitKind::Returned);
        CHECK_EQ(s2.gpr[3], 101u);
    });
}

TEST(Runtime_FunctionPointerTable) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        constexpr uint32_t kTable = kData + 0x200;
        constexpr uint32_t kFns = 0x80004000u;
        const int32_t adds[4] = {1, 10, -3, 100};
        for (uint32_t i = 0; i < 4; ++i) {
            Asm f(kFns + i * 0x40);
            f.addi(r3, r3, adds[i]);
            f.mullw(r3, r3, r3);
            f.blr();
            f.Finish();
            m->Load(f);
        }
        for (uint32_t i = 0; i < 16; ++i) m->Write32(kTable + 4 * i, kFns + ((i * 7) & 3) * 0x40);
        Asm a(kCode);
        a.Prologue(true);
        a.LoadImm(r30, kTable);
        a.li(r31, 0);
        a.li(r3, 7);
        const int loop = a.Label();
        a.Bind(loop);
        a.slwi(r4, r31, 2);
        a.lwzx(r5, r30, r4);
        a.mtctr(r5);
        a.bctrl();
        a.addi(r31, r31, 1);
        a.cmpwi(0, r31, 16);
        a.blt(loop);
        a.Epilogue(true);
        a.Finish();
        m->Load(a);
        CallAndCompare(*m, NewState(), kCode, ExitKind::Returned);
    });
}

TEST(Runtime_HostExits) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        // sc: exit with pc after it; Run continues to the return.
        Asm a(kCode);
        a.li(r3, 1);
        a.sc();
        a.addi(r3, r3, 2);
        a.blr();
        a.Finish();
        m->Load(a);
        State s = CallAndCompare(*m, NewState(), kCode, ExitKind::Syscall);
        CHECK_EQ(s.pc, kCode + 8);
        CHECK_EQ(s.gpr[3], 1u);
        State r = s;
        RunResult res = m->engine->Run(s, s.pc);
        CHECK(res.kind == ExitKind::Returned);
        CHECK(m->RefRun(r, r.pc) == ExitReason::None);
        CHECK_EQ(s.gpr[3], 3u);
        std::string diff;
        CHECK_MSG(SameState(s, r, &diff), "%s", diff.c_str());

        // An undecodable word.
        Asm b(kCode + 0x100);
        b.li(r3, 1);
        b.Word(0);
        b.blr();
        b.Finish();
        m->Load(b);
        s = CallAndCompare(*m, NewState(), kCode + 0x100, ExitKind::Invalid);
        CHECK_EQ(s.pc, kCode + 0x104);

        // A taken trap.
        Asm c(kCode + 0x200);
        c.li(r3, 1);
        c.trap();
        c.blr();
        c.Finish();
        m->Load(c);
        s = CallAndCompare(*m, NewState(), kCode + 0x200, ExitKind::Trap);
        CHECK_EQ(s.pc, kCode + 0x204);

        // A host exit two calls deep, then Run resumes and the calls return through the dispatch path.
        Asm d(kCode + 0x300);
        const int inner = d.Label();
        d.Prologue(true);
        d.li(r3, 4);
        d.bl(inner);
        d.addi(r3, r3, 1);
        d.Epilogue(true);
        d.Bind(inner);
        d.sc();
        d.mullw(r3, r3, r3);
        d.blr();
        d.Finish();
        m->Load(d);
        s = CallAndCompare(*m, NewState(), kCode + 0x300, ExitKind::Syscall);
        r = s;
        res = m->engine->Run(s, s.pc);
        CHECK(res.kind == ExitKind::Returned);
        CHECK(m->RefRun(r, r.pc) == ExitReason::None);
        CHECK_EQ(s.gpr[3], 17u);
        CHECK_MSG(SameState(s, r, &diff), "%s", diff.c_str());
    });
}

TEST(Runtime_SelfModifyingCode) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        constexpr uint32_t kF = 0x80005000u, kP = 0x80006000u;
        m->Load(ConstFn(kF, 1));
        m->Load(StoreFn(kP));
        CHECK_EQ(CallR3(*m, kF), 1u);
        const uint64_t invalidated = m->stats().invalidated;
        // A guest store into the compiled function's first word.
        State s = NewState();
        s.gpr[4] = kF;
        s.gpr[5] = LiR3(2);
        CHECK(m->engine->Call(s, kP).kind == ExitKind::Returned);
        CHECK(m->stats().invalidated > invalidated);
        CHECK_EQ(CallR3(*m, kF), 2u);

        // The same inside one activation: call F, patch it, call it again.
        Asm main(kCode);
        main.Prologue(true);
        main.blTo(kF);
        main.mr(r31, r3);
        main.LoadImm(r4, kF);
        main.LoadImm(r5, LiR3(3));
        main.blTo(kP);
        main.blTo(kF);
        main.add(r3, r3, r31);
        main.Epilogue(true);
        main.Finish();
        m->Load(main);
        State init = NewState();
        // Reference memory gets the same patch history.
        m->ref->Write(kF, "\x38\x60\x00\x02", 4);
        CallAndCompare(*m, init, kCode, ExitKind::Returned, kF, 16);
        CHECK_EQ(CallR3(*m, kCode), 6u);  // F is now li r3, 3 and stays patched
    });
}

TEST(Runtime_StoreToUndecodedWordInCodePage) {
    // Like P+'s variable at 0x807824D4 right after its hook: a word in a code page that no region decoded. Stores
    // to it take the slow path but invalidate nothing.
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        constexpr uint32_t kF = 0x80005000u, kVar = kF + 8, kW = 0x80006000u;
        m->Load(ConstFn(kF, 1));
        Asm w(kW);
        w.LoadImm(r4, kVar);
        w.lwz(r5, 0, r4);
        w.addi(r5, r5, 1);
        w.stw(r5, 0, r4);
        w.blr();
        w.Finish();
        m->Load(w);
        CHECK_EQ(CallR3(*m, kF), 1u);
        CHECK(m->mem().Policy(kF) & poyo::layout::kPolicyCode);
        CallR3(*m, kW);
        const uint64_t regions = Regions(*m);
        const uint64_t invalidated = m->stats().invalidated;
        for (int i = 0; i < 9; ++i) CallR3(*m, kW);
        CHECK_EQ(m->Read32(kVar), 10u);
        CHECK_EQ(m->stats().invalidated, invalidated);
        CHECK_EQ(CallR3(*m, kF), 1u);
        CHECK_EQ(Regions(*m), regions);  // nothing was recompiled
    });
}

TEST(Runtime_HostInvalidateRange) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        constexpr uint32_t kF = 0x80005000u;
        m->Load(ConstFn(kF, 1));
        CHECK_EQ(CallR3(*m, kF), 1u);
        const uint32_t be = poyo::Bswap32(LiR3(3));
        m->mem().Write(kF, &be, 4);  // a host write without InvalidateRange: the cached code still runs
        CHECK_EQ(CallR3(*m, kF), 1u);
        m->engine->InvalidateRange(kF + 2, 1);  // any byte of the word
        CHECK_EQ(CallR3(*m, kF), 3u);
        // A range that touches no decoded word invalidates nothing.
        const uint64_t invalidated = m->stats().invalidated;
        m->engine->InvalidateRange(kF + 8, 0x100);
        m->engine->InvalidateRange(0x81000000u, 0x10000);
        CHECK_EQ(m->stats().invalidated, invalidated);
        // A huge range.
        m->engine->InvalidateRange(0x80000000u, 0x02000000u);
        CHECK(m->stats().invalidated > invalidated);
        CHECK(!(m->mem().Policy(kF) & poyo::layout::kPolicyCode));
        CHECK_EQ(CallR3(*m, kF), 3u);
    });
}

TEST(Runtime_Mem1MirrorAliasing) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        constexpr uint32_t kF = 0x80005000u, kP = 0x80006000u;
        m->Load(ConstFn(kF, 1));
        m->Load(StoreFn(kP));
        CHECK_EQ(CallR3(*m, kF), 1u);
        // Executing through a mirror reuses the region; the uncached view is not fetchable (guest_map.h IsFetchable).
        const uint64_t regions = Regions(*m);
        CHECK_EQ(CallR3(*m, kF + 0x02000000u), 1u);
        {
            State s = NewState();
            CHECK(m->engine->Call(s, kF + 0x40000000u).kind == ExitKind::Invalid);
            CHECK_EQ(s.pc, kF + 0x40000000u);
        }
        CHECK_EQ(Regions(*m), regions);
        const auto patch = [&](uint32_t address, int32_t value) {
            State s = NewState();
            s.gpr[4] = address;
            s.gpr[5] = LiR3(value);
            CHECK(m->engine->Call(s, kP).kind == ExitKind::Returned);
        };
        patch(0x82005000u, 4);  // MEM1 copy 1
        CHECK_EQ(CallR3(*m, kF), 4u);
        CHECK_EQ(CallR3(*m, kF + 0x06000000u), 4u);
        patch(0xC0005000u, 5);  // the uncached view
        CHECK_EQ(CallR3(*m, kF), 5u);
        CHECK_EQ(CallR3(*m, kF + 0x02000000u), 5u);
        patch(0x86005000u, 6);  // copy 3, after running through copies 1 and 3
        CHECK_EQ(CallR3(*m, kF + 0x02000000u), 6u);
        CHECK_EQ(CallR3(*m, kF + 0x06000000u), 6u);
        // Host invalidation through a mirror.
        const uint32_t be = poyo::Bswap32(LiR3(7));
        m->mem().Write(kF, &be, 4);
        m->engine->InvalidateRange(0x84005000u, 4);
        CHECK_EQ(CallR3(*m, kF), 7u);
        // Code in MEM2 (no mirrors).
        m->Load(ConstFn(0x90001000u, 8));
        CHECK_EQ(CallR3(*m, 0x90001000u), 8u);
        patch(0xD0001000u, 9);
        CHECK_EQ(CallR3(*m, 0x90001000u), 9u);
    });
}

namespace {
HookResult ContinueAtPhysical(State& s, void*) noexcept {
    s.pc = 0x00005100u;  // a physical-view pc: not fetchable
    return HookResult::ContinueAt;
}
}  // namespace

// Instruction fetch only from [0x80000000, 0xA0000000) (guest_map.h IsFetchable, DESIGN.md): a region is keyed by
// canonical pc but computes absolute pcs from the view it was built for, so reaching it through the physical (0x0) or
// uncached (0xC) view must not run it: every way of getting there is an Invalid exit at that pc, in the reference
// interpreter, the IR interpreter and native code alike (CallAndCompare checks all three agree).
TEST(Runtime_FetchOnlyFromCachedView) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        // G reads its own pc: mflr r0; bl pc+4; mflr r3; mtlr r0; blr. Compiled for the cached view first.
        constexpr uint32_t kG = 0x80005100u;
        Asm g(kG);
        g.mflr(r0);
        g.Word(poyo_test::ppc::B(4, true));
        g.mflr(r3);
        g.mtlr(r0);
        g.blr();
        g.Finish();
        m->Load(g);
        CHECK_EQ(CallR3(*m, kG), kG + 8);
        const uint64_t regions = Regions(*m);
        for (uint32_t view : {0x80000000u, 0x40000000u}) {  // G's physical (0x0) and uncached (0xC) views
            const uint32_t at = kG + view;
            // Entries from C++ (Call / Run).
            State s = CallAndCompare(*m, NewState(), at, ExitKind::Invalid);
            CHECK_EQ(s.pc, at);
            CHECK_EQ(s.gpr[3], 0u);  // nothing ran
            s = NewState();
            CHECK(m->engine->Run(s, at).kind == ExitKind::Invalid);
            CHECK_EQ(s.pc, at);
            // Indirect transfers from compiled code: bctr, bctrl (LR written first), blr.
            for (int form = 0; form < 3; ++form) {
                Asm a(kCode + 0x400 * static_cast<uint32_t>(form));
                a.Prologue(true);
                a.LoadImm(r5, at);
                if (form == 2) {
                    a.mtlr(r5);
                    a.blr();
                } else {
                    a.mtctr(r5);
                    if (form == 0) a.bctr();
                    else a.bctrl();
                    a.Epilogue(true);
                }
                a.Finish();
                m->Load(a);
                s = CallAndCompare(*m, NewState(), a.org(), ExitKind::Invalid);
                CHECK_EQ(s.pc, at);
                if (form == 1) CHECK_EQ(s.lr, a.org() + 4 * 9);  // bctrl's return address (prologue 5, lis / ori, mtctr)
            }
            // Direct transfers (AA=1: the only branches that reach another view, and only its low 32 MiB, so the
            // physical one): ba / bla / bca.
            for (int form = 0; form < 3 && at < 0x02000000u; ++form) {
                Asm a(kCode + 0x1000 + 0x400 * static_cast<uint32_t>(form));
                a.li(r3, 7);
                if (form == 0) a.Word(poyo_test::ppc::B(static_cast<int32_t>(at), false, true));       // ba
                else if (form == 1) a.Word(poyo_test::ppc::B(static_cast<int32_t>(at), true, true));   // bla
                else a.Word(poyo_test::ppc::Bc(20, 0, static_cast<int32_t>(at), false, true));         // bca always
                a.blr();
                a.Finish();
                m->Load(a);
                s = CallAndCompare(*m, NewState(), a.org(), ExitKind::Invalid);
                CHECK_EQ(s.pc, at);
                CHECK_EQ(s.gpr[3], 7u);
            }
        }
        CHECK_EQ(Regions(*m) - regions, 9u);  // the callers only (6 + 3): none was built for another view of G
        // A hook continuing at an unfetchable pc.
        constexpr uint32_t kH = 0x80006100u;
        m->Load(ConstFn(kH, 0));
        m->engine->SetHook(kH, &ContinueAtPhysical, nullptr);
        Asm c(kCode + 0x2000);
        c.Prologue(true);
        c.blTo(kH);
        c.Epilogue(true);
        c.Finish();
        m->Load(c);
        State s = NewState();
        CHECK(m->engine->Call(s, c.org()).kind == ExitKind::Invalid);
        CHECK_EQ(s.pc, 0x00005100u);
        s = NewState();
        CHECK(m->engine->Call(s, kH).kind == ExitKind::Invalid);  // the same from C++
        CHECK_EQ(s.pc, 0x00005100u);
        // Code still runs from the cached view, through the sentinel as before.
        CHECK_EQ(CallR3(*m, kG), kG + 8);
    });
}

// EngineOptions::mapLowBranchesToMem1: Wii mod IBAT1 aliasing of virtual [0, MEM1) onto 0x80000000.. for direct
// absolute branches (ba / bla / bca), used by Gecko codes such as Project+ / Cobalt ("BA and BLA are usable").
TEST(Runtime_MapLowBranchesToMem1) {
    ForBothModes([](Mode mode) {
        EngineOptions opt;
        opt.mapLowBranchesToMem1 = true;
        auto m = Machine::Create(mode, opt);
        constexpr uint32_t kCallee = 0x800249E4u;
        constexpr uint32_t kLowCallee = kCallee & 0x01FFFFFFu;
        constexpr uint32_t kShortCallee = 0x80005100u;
        constexpr uint32_t kLowShort = kShortCallee & 0x01FFFFFFu;
        // Callee at 0x800249E4: addi r3, r3, 40; blr.
        {
            Asm g(kCallee);
            g.addi(r3, r3, 40);
            g.blr();
            g.Finish();
            m->Load(g);
        }
        // Callee at 0x80005100 (within 16-bit bca reach): addi r3, r3, 9; blr.
        {
            Asm g(kShortCallee);
            g.addi(r3, r3, 9);
            g.blr();
            g.Finish();
            m->Load(g);
        }
        // 1. ba 0x000249E4 (tail jump to 0x800249E4)
        {
            Asm a(kCode);
            a.addi(r3, r3, 2);
            a.Word(poyo_test::ppc::B(static_cast<int32_t>(kLowCallee), false, true));
            a.Finish();
            m->Load(a);
            CHECK_EQ(CallR3(*m, a.org(), 5), 47u);
        }
        // 2. bla 0x000249E4 (call to 0x800249E4, returns to caller)
        {
            Asm a(kCode + 0x100);
            a.Prologue(true);
            a.addi(r3, r3, 3);
            a.Word(poyo_test::ppc::B(static_cast<int32_t>(kLowCallee), true, true));
            a.addi(r3, r3, 1);
            a.Epilogue(true);
            a.Finish();
            m->Load(a);
            CHECK_EQ(CallR3(*m, a.org(), 10), 54u);
        }
        // 3. bca 20, 0, 0x00005100 (absolute conditional branch to 0x80005100)
        {
            Asm a(kCode + 0x200);
            a.addi(r3, r3, 4);
            a.Word(poyo_test::ppc::Bc(20, 0, static_cast<int32_t>(kLowShort), false, true));
            a.blr();
            a.Finish();
            m->Load(a);
            CHECK_EQ(CallR3(*m, a.org(), 7), 20u);
        }
        // 4. Out-of-MEM1 absolute target (negative sign-extended LI -> 0xFFF00000) still faults with Invalid.
        {
            Asm a(kCode + 0x300);
            a.Word(poyo_test::ppc::B(-0x100000, false, true));
            a.Finish();
            m->Load(a);
            State s = NewState();
            CHECK(m->engine->Call(s, a.org()).kind == ExitKind::Invalid);
            CHECK_EQ(s.pc, 0xFFF00000u);
        }
    });
}

TEST(Runtime_Icbi) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        constexpr uint32_t kF = 0x80005000u, kI = 0x80006000u;
        m->Load(ConstFn(kF, 1));
        Asm a(kI);
        a.icbi(0, r4);
        a.blr();
        a.Finish();
        m->Load(a);
        CHECK_EQ(CallR3(*m, kF), 1u);
        const uint32_t be = poyo::Bswap32(LiR3(6));
        m->mem().Write(kF, &be, 4);
        CHECK_EQ(CallR3(*m, kF), 1u);  // stale until someone flushes
        State s = NewState();
        s.gpr[4] = kF + 0x14;  // any address in the 32-byte line
        CHECK(m->engine->Call(s, kI).kind == ExitKind::Returned);
        CHECK_EQ(CallR3(*m, kF), 6u);
    });
}

TEST(Runtime_Flush) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        m->Load(FibProgram(kCode));
        CHECK_EQ(CallR3(*m, kCode, 15), 610u);
        const uint64_t regions = Regions(*m);
        const uint64_t reclaims = m->stats().reclaims;
        m->engine->Flush();
        CHECK_EQ(m->stats().reclaims, reclaims + 1);
        CHECK(!(m->mem().Policy(kCode) & poyo::layout::kPolicyCode));
        CHECK_EQ(CallR3(*m, kCode, 15), 610u);
        CHECK(Regions(*m) > regions);
    });
}

namespace {
constexpr uint32_t kManyFns = 1500;
constexpr uint32_t kManyBase = 0x80010000u;
constexpr uint32_t kManyTable = 0x80200000u;

struct HookCtx {
    Engine* engine = nullptr;
    uint32_t callee = 0;
    int calls = 0;
};

// kManyFns functions (addi r3, r3, i & 7; blr) reached through a table, three passes: far more code than a small
// arena holds.
void LoadMany(Machine& m) {
    for (uint32_t i = 0; i < kManyFns; ++i) {
        Asm f(kManyBase + i * 0x20);
        f.addi(r3, r3, static_cast<int32_t>(i & 7));
        f.slwi(r4, r3, 1);
        f.add(r3, r3, r4);
        f.blr();
        f.Finish();
        m.Load(f);
        m.Write32(kManyTable + 4 * i, kManyBase + i * 0x20);
    }
    Asm a(kCode);
    a.Prologue(true);
    a.LoadImm(r30, kManyTable);
    a.li(r29, 3);
    const int pass = a.Label(), loop = a.Label();
    a.Bind(pass);
    a.li(r31, 0);
    a.Bind(loop);
    a.slwi(r4, r31, 2);
    a.lwzx(r5, r30, r4);
    a.mtctr(r5);
    a.bctrl();
    a.addi(r31, r31, 1);
    a.cmplwi(0, r31, kManyFns);
    a.blt(loop);
    a.addi(r29, r29, -1);
    a.cmpwi(0, r29, 0);
    a.bne(pass);
    a.Epilogue(true);
    a.Finish();
    m.Load(a);
}

HookResult CallMainHook(State& s, void* user) noexcept {
    auto* ctx = static_cast<HookCtx*>(user);
    ++ctx->calls;
    const uint32_t lr = s.lr;
    const RunResult r = ctx->engine->Call(s, ctx->callee);
    s.lr = lr;
    return r.kind == ExitKind::Returned ? HookResult::Return : HookResult::Exit;
}
}  // namespace

TEST(Runtime_ArenaExhaustion) {
    EngineOptions o;
    o.codeBytes = 64u << 10;
    auto m = Machine::Create(Mode::Native, o);
    if (!m->native) return;
    LoadMany(*m);
    State init = NewState();
    init.gpr[3] = 1;
    CallAndCompare(*m, init, kCode, ExitKind::Returned);
    {
        const auto st = m->stats();
        CHECK(st.reclaims >= 1);
        std::fprintf(stderr, "  arena: %llu native regions, %llu reclaims, %llu IR stand-ins\n",
                     static_cast<unsigned long long>(st.nativeRegions), static_cast<unsigned long long>(st.reclaims),
                     static_cast<unsigned long long>(st.irFallbacks));
    }
    // Nested activation (a hook calling the same code): the arena is reclaimed under the outer activation's
    // compiled frames, which then return through the stale-return stub (jit_abi.h "Reclamation").
    HookCtx ctx;
    ctx.engine = m->engine.get();
    ctx.callee = kCode;
    constexpr uint32_t kH = 0x80008000u;
    m->engine->SetHook(kH, &CallMainHook, &ctx);
    Asm outer(0x80009000u);
    outer.Prologue(true);
    outer.blTo(kH);
    outer.Epilogue(true);
    outer.Finish();
    m->Load(outer);
    State s = NewState();
    s.gpr[3] = 1;
    State r = NewState();
    r.gpr[3] = 1;
    CHECK(m->engine->Call(s, 0x80009000u).kind == ExitKind::Returned);
    CHECK(m->RefCall(r, kCode) == ExitReason::None);
    CHECK_EQ(s.gpr[3], r.gpr[3]);
    CHECK_EQ(ctx.calls, 1);
    const auto st = m->stats();
    CHECK(st.worldStops >= 1);
    CHECK(st.framesRewritten >= 1);
}

namespace {
struct Spin {
    std::atomic<uint64_t> count{0};
};
HookResult CountHook(State&, void* user) noexcept {
    static_cast<Spin*>(user)->count.fetch_add(1, std::memory_order_relaxed);
    return HookResult::Return;
}
}  // namespace

TEST(Runtime_RequestStopFromAnotherThread) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        constexpr uint32_t kH = 0x80004000u, kG = 0x80004100u;
        Spin spin;
        m->engine->SetHook(kH, &CountHook, &spin);
        Asm g(kG);
        g.addi(r3, r3, 1);
        g.blr();
        g.Finish();
        m->Load(g);
        // loop: bl G; bl H; b loop  (every transfer is compiled after the first pass)
        Asm a(kCode);
        const int loop = a.Label();
        a.Bind(loop);
        a.blTo(kG);
        a.blTo(kH);
        a.b(loop);
        a.Finish();
        m->Load(a);
        for (int round = 0; round < 2; ++round) {
            State s = NewState();
            RunResult res;
            const uint64_t before = spin.count.load();
            std::thread t([&] { res = m->engine->Run(s, kCode); });
            while (spin.count.load() < before + 1000) std::this_thread::yield();
            m->engine->RequestStop();
            t.join();
            CHECK(res.kind == ExitKind::Stopped);
            CHECK(s.gpr[3] >= 1000u);
        }
        // A guest loop without hooks: only compiled calls.
        Asm b(kCode + 0x100);
        const int loop2 = b.Label();
        b.Bind(loop2);
        b.blTo(kG);
        b.b(loop2);
        b.Finish();
        m->Load(b);
        State s = NewState();
        RunResult res;
        std::thread t([&] { res = m->engine->Run(s, kCode + 0x100); });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        m->engine->RequestStop();
        t.join();
        CHECK(res.kind == ExitKind::Stopped);
        // Running again after a stop works.
        s = NewState();
        CHECK_EQ(CallR3(*m, kG, 41), 42u);
    });
}

// EngineOptions::pollLoops: a loop stopped at its back edge and resumed from State::pc any number of times ends in the
// same state as an uninterrupted run (every value live around the loop, integer and floating point, comes back).
TEST(Runtime_PollLoopsStopAndResume) {
    ForBothModes([](Mode mode) {
        poyo::EngineOptions o;
        o.pollLoops = true;
        auto m = Machine::Create(mode, o);
        constexpr uint32_t kData = 0x80006000u;
        const uint64_t init[3] = {0x0000000000000000ull, 0x3FF8000000000000ull /* 1.5 */, 0x3FEFF7CED916872Bull /* 0.999 */};
        for (int i = 0; i < 3; ++i) {
            m->Write32(kData + 8 * i, static_cast<uint32_t>(init[i] >> 32));
            m->Write32(kData + 8 * i + 4, static_cast<uint32_t>(init[i]));
        }
        constexpr uint32_t kCount = 3000000;
        Asm a(kCode);
        a.li(r3, 0);
        a.li(r4, 0);
        a.LoadImm(r5, kCount);
        a.LoadImm(r6, kData);
        a.Word(poyo_test::ppc::DForm(Opcode::Lfd, 1, r6, 0));
        a.Word(poyo_test::ppc::DForm(Opcode::Lfd, 2, r6, 8));
        a.Word(poyo_test::ppc::DForm(Opcode::Lfd, 3, r6, 16));
        const int loop = a.Label();
        a.Bind(loop);
        a.Word(poyo_test::ppc::AForm(Opcode::Fmadd, 1, 1, 2, 3));  // f1 = f1 * f3 + f2
        a.addi(r3, r3, 1);
        a.add(r4, r4, r3);
        a.cmpw(0, r3, r5);
        a.blt(loop);
        a.Word(poyo_test::ppc::DForm(Opcode::Stfd, 1, r6, 24));
        a.blr();
        a.Finish();
        m->Load(a);
        State ref = NewState();
        CHECK(m->RefCall(ref, kCode, 100000000ull) == poyo::ir::ExitReason::None);

        State s = NewState();
        std::atomic<bool> done{false};
        std::thread stopper([&] {
            while (!done.load(std::memory_order_relaxed)) {
                m->engine->RequestStop();
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
        });
        uint32_t stops = 0;
        RunResult r = m->engine->Call(s, kCode);
        while (r.kind == ExitKind::Stopped) {
            ++stops;
            r = m->engine->Run(s, s.pc);
        }
        done = true;
        stopper.join();
        CHECK(r.kind == ExitKind::Returned);
        CHECK(stops > 0u);
        std::string diff;
        if (!SameState(ref, s, &diff)) std::fprintf(stderr, "  %s, %u stops: %s\n", ModeName(mode), stops, diff.c_str());
        CHECK(SameState(ref, s));
        CHECK(SameMemory(*m, kData, 32, &diff));
    });
}

// EngineOptions::fpUnavailable: with MSR[FP] clear, a region leaves before its first floating-point instruction
// (state.pc = it, the integer work before it done, no FPR touched); with MSR[FP] set the same code runs through.
TEST(Runtime_FpUnavailableExit) {
    ForBothModes([](Mode mode) {
        poyo::EngineOptions o;
        o.fpUnavailable = true;
        auto m = Machine::Create(mode, o);
        constexpr uint32_t kData = 0x80006000u;
        m->Write32(kData, 0x3FF80000u);  // 1.5
        m->Write32(kData + 4, 0);
        Asm a(kCode);
        a.li(r3, 7);
        a.LoadImm(r6, kData);
        const uint32_t fpPc = a.pc();
        a.Word(poyo_test::ppc::DForm(Opcode::Lfd, 1, r6, 0));
        a.Word(poyo_test::ppc::AForm(Opcode::Fadd, 2, 1, 1, 0));  // f2 = f1 + f1 (no second check in the block)
        a.addi(r3, r3, 1);
        a.blr();
        a.Finish();
        m->Load(a);
        State s = NewState();
        s.msr = 0x00000032u;  // IR | DR | RI, FP clear
        RunResult r = m->engine->Call(s, kCode);
        CHECK(r.kind == ExitKind::FpUnavailable);
        CHECK_EQ(s.pc, fpPc);
        CHECK_EQ(s.gpr[3], 7u);
        CHECK_EQ(s.fpr[1].ps0, 0ull);
        s.msr |= 0x2000u;  // what the OS's FP unavailable handler does before it returns
        r = m->engine->Run(s, s.pc);
        CHECK(r.kind == ExitKind::Returned);
        CHECK_EQ(s.gpr[3], 8u);
        CHECK_EQ(s.fpr[2].ps0, 0x4008000000000000ull);  // 3.0
    });
    // Off (the default): MSR[FP] is not looked at.
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        Asm a(kCode);
        a.Word(poyo_test::ppc::AForm(Opcode::Fadd, 2, 1, 1, 0));
        a.blr();
        a.Finish();
        m->Load(a);
        State s = NewState();
        s.msr = 0x00000032u;
        CHECK(m->engine->Call(s, kCode).kind == ExitKind::Returned);
    });
}

// Engine::SetSprHandler: DEC reads come from the handler, DEC and time-base writes reach it; without one DEC reads as
// stored.
TEST(Runtime_SprHandler) {
    ForBothModes([](Mode mode) {
        struct Seen {
            std::vector<std::pair<uint32_t, uint32_t>> writes;
        } seen;
        auto m = Machine::Create(mode);
        m->engine->SetSprHandler(
            [](void*, uint32_t spr, uint32_t* value) noexcept {
                if (spr != poyo::spr::kDec) return false;
                *value = 0xCAFE0000u;
                return true;
            },
            [](void* u, uint32_t spr, uint32_t value) noexcept { static_cast<Seen*>(u)->writes.push_back({spr, value}); },
            &seen);
        Asm a(kCode);
        a.LoadImm(r3, 0x12345678u);
        a.Word(poyo_test::ppc::Mtspr(poyo::spr::kDec, r3));
        a.Word(poyo_test::ppc::Mfspr(r4, poyo::spr::kDec));
        a.Word(poyo_test::ppc::Mtspr(poyo::spr::kTblW, r3));
        a.blr();
        a.Finish();
        m->Load(a);
        State s = NewState();
        CHECK(m->engine->Call(s, kCode).kind == ExitKind::Returned);
        CHECK_EQ(s.gpr[4], 0xCAFE0000u);
        REQUIRE(seen.writes.size() == 2);
        CHECK_EQ(seen.writes[0].first, poyo::spr::kDec);
        CHECK_EQ(seen.writes[0].second, 0x12345678u);
        CHECK_EQ(seen.writes[1].first, poyo::spr::kTblW);
        auto plain = Machine::Create(mode);  // no handler: as stored
        plain->Load(a);
        State t = NewState();
        CHECK(plain->engine->Call(t, kCode).kind == ExitKind::Returned);
        CHECK_EQ(t.gpr[4], 0x12345678u);
    });
}

// EngineOptions::idleExit: `b .` leaves as ExitKind::Idle at its own pc (resuming there spins until the embedder
// changes something).
TEST(Runtime_IdleExit) {
    ForBothModes([](Mode mode) {
        poyo::EngineOptions o;
        o.idleExit = true;
        auto m = Machine::Create(mode, o);
        Asm a(kCode);
        a.li(r3, 5);
        const uint32_t idle = a.pc();
        a.Word(poyo_test::ppc::B(0));
        a.Finish();
        m->Load(a);
        State s = NewState();
        CHECK(m->engine->Run(s, kCode).kind == ExitKind::Idle);
        CHECK_EQ(s.pc, idle);
        CHECK_EQ(s.gpr[3], 5u);
        CHECK(m->engine->Run(s, s.pc).kind == ExitKind::Idle);
        CHECK_EQ(s.pc, idle);
    });
}

TEST(Runtime_TimebaseAndSprs) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        static uint64_t tb;
        tb = 0x0000000100000005ull;
        m->engine->SetTimebase([](void*) noexcept -> uint64_t { return tb; }, nullptr);
        Asm a(kCode);
        a.Word(poyo_test::ppc::SprOp(Opcode::Mftb, 3, 268));
        a.Word(poyo_test::ppc::SprOp(Opcode::Mftb, 4, 269));
        a.blr();
        a.Finish();
        m->Load(a);
        State s = NewState();
        CHECK(m->engine->Call(s, kCode).kind == ExitKind::Returned);
        CHECK_EQ(s.gpr[3], 5u);
        CHECK_EQ(s.gpr[4], 1u);
    });
}

namespace {
constexpr uint32_t kRandFns = 0x80040000u, kRandTable = 0x80300000u, kRandData = 0x80310000u;

// Random acyclic call graphs: functions with integer ops, loads / stores into a data page, forward conditional skips,
// small counted loops, direct calls and calls through a function-pointer table to later functions.
void LoadRandomProgram(Machine& m, poyo_test::Rng& rng, uint32_t fns) {
    for (uint32_t i = 0; i < fns; ++i) m.Write32(kRandTable + 4 * i, kRandFns + i * 0x400);
    for (uint32_t i = 0; i < fns; ++i) {
        Asm a(kRandFns + i * 0x400);
        a.Prologue(true);
        a.LoadImm(r30, kRandData);
        const auto reg = [&] { return r3 + rng.Below(9); };
        const auto alu = [&] {
            const uint32_t d = reg(), x = reg(), y = reg();
            switch (rng.Below(5)) {
                case 0: a.addi(d, x, static_cast<int32_t>(rng.Below(200)) - 100); break;
                case 1: a.add(d, x, y); break;
                case 2: a.mullw(d, x, y); break;
                case 3: a.subf(d, x, y); break;
                default: a.slwi(d, x, rng.Below(31) + 1); break;
            }
        };
        const uint32_t ops = 4 + rng.Below(20);
        for (uint32_t k = 0; k < ops; ++k) {
            const uint32_t pick = rng.Below(12);
            if (pick < 5) {
                alu();
            } else if (pick == 5) {
                a.rlwinm(r12, reg(), 2, 20, 29);
                a.stwx(reg(), r30, r12);
            } else if (pick == 6) {
                a.rlwinm(r12, reg(), 2, 20, 29);
                a.lwzx(reg(), r30, r12);
            } else if (pick == 7 && i + 1 < fns) {
                a.blTo(kRandFns + (i + 1 + rng.Below(fns - i - 1)) * 0x400);
            } else if (pick == 8 && i + 1 < fns) {
                a.LoadImm(r12, kRandTable + 4 * (i + 1 + rng.Below(fns - i - 1)));
                a.lwz(r12, 0, r12);
                a.mtctr(r12);
                a.bctrl();
            } else if (pick == 9) {
                const int skip = a.Label();
                a.cmpw(rng.Below(8), reg(), reg());
                a.blt(skip, 0);
                alu();
                alu();
                a.Bind(skip);
            } else if (pick == 10) {
                const int loop = a.Label();
                a.li(r31, static_cast<int32_t>(1 + rng.Below(4)));
                a.Bind(loop);
                alu();
                alu();
                a.addi(r31, r31, -1);
                a.cmpwi(0, r31, 0);
                a.bne(loop);
            } else {
                a.cmplwi(1, reg(), rng.Below(1000));
            }
        }
        a.Epilogue(true);
        a.Finish();
        m.Load(a);
    }
}
}  // namespace

TEST(Runtime_RandomCallGraphs) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        for (uint64_t seed = 1; seed <= 60; ++seed) {
            poyo_test::Rng rng(poyo_test::Seed() ^ (seed * 0x9E3779B97F4A7C15ull));
            m->engine->InvalidateRange(kRandFns, 0x10000);
            LoadRandomProgram(*m, rng, 2 + rng.Below(8));
            State init = NewState();
            for (uint32_t r = 3; r <= 11; ++r) init.gpr[r] = rng.U32();
            for (int run = 0; run < 2; ++run) {  // the second run is served by the code cache
                const bool before = poyo_test::CurrentFailed();
                CallAndCompare(*m, init, kRandFns, ExitKind::Returned, kRandData, 0x1000);
                if (!before && poyo_test::CurrentFailed()) {
                    std::fprintf(stderr, "  seed %llu run %d\n", static_cast<unsigned long long>(seed), run);
                    return;
                }
            }
        }
    });
}

TEST(Runtime_InvalidateCallerOnStack) {
    // The callee patches the word right after its call site in the caller: when it returns, the caller's region is
    // invalid (validity byte / IR frame check) and execution continues at the return pc from the new code.
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        constexpr uint32_t kP = 0x80006000u;
        m->Load(StoreFn(kP));
        Asm a(kCode);
        a.Prologue(true);
        a.li(r3, 1);
        a.LoadImm(r4, 0);  // patched below with the address of `after`
        a.LoadImm(r5, LiR3(5));
        a.blTo(kP);
        const int after = a.Label();
        a.Bind(after);
        a.li(r3, 2);
        a.addi(r3, r3, 10);
        a.Epilogue(true);
        a.Finish();
        // r4 = address of `after` (words 5 and 6 are the lis / ori of LoadImm(r4)).
        Asm fixed(kCode);
        fixed.Prologue(true);
        fixed.li(r3, 1);
        fixed.LoadImm(r4, a.Address(after));
        fixed.LoadImm(r5, LiR3(5));
        fixed.blTo(kP);
        fixed.li(r3, 2);
        fixed.addi(r3, r3, 10);
        fixed.Epilogue(true);
        fixed.Finish();
        m->Load(fixed);
        const State s = CallAndCompare(*m, NewState(), kCode, ExitKind::Returned, kCode, 0x80);
        CHECK_EQ(s.gpr[3], 15u);
        // Run again: the patched word stays (li r3, 5 is idempotent), now from fresh regions.
        CHECK_EQ(CallR3(*m, kCode), 15u);
    });
}

// Small-leaf inlining (frontend.h) under the runtime: the callee's words are the caller's code (a store to them drops
// the caller), a store by an inlined callee into the caller's own later code is seen (the check after the copy), and
// the callee is not compiled as a region of its own.
TEST(Runtime_InlinedCalleeInvalidation) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        constexpr uint32_t kF = 0x80005000u, kP = 0x80006000u;
        m->Load(ConstFn(kF, 1));
        m->Load(StoreFn(kP));
        Asm main(kCode);
        main.Prologue(true);
        main.blTo(kF);
        main.Epilogue(true);
        main.Finish();
        m->Load(main);
        CHECK_EQ(CallR3(*m, kCode), 1u);
        CHECK_EQ(Regions(*m), 1u);  // F was inlined: no region of its own
        const uint64_t invalidated = m->stats().invalidated;
        State s = NewState();
        s.gpr[4] = kF;
        s.gpr[5] = LiR3(2);
        CHECK(m->engine->Call(s, kP).kind == ExitKind::Returned);  // a guest store into F's first word
        CHECK(m->stats().invalidated > invalidated);                 // drops the caller
        CHECK_EQ(CallR3(*m, kCode), 2u);
        m->engine->Write(kF, "\x38\x60\x00\x03", 4);                  // a host write too
        CHECK_EQ(CallR3(*m, kCode), 3u);

        // An inlined callee storing into its caller's next instruction: the caller continues with the new code.
        Asm c(kCode + 0x200);
        c.Prologue(true);
        const uint32_t site = c.pc() + 4 * 4 + 4;  // the word after `bl P` (see below)
        c.LoadImm(r4, site);           // 2 words
        c.LoadImm(r5, LiR3(9));        // 2 words
        c.blTo(kP);
        c.li(r3, 4);                   // patched to li r3, 9 by P
        c.Epilogue(true);
        c.Finish();
        m->Load(c);
        CallAndCompare(*m, NewState(), kCode + 0x200, ExitKind::Returned, kCode + 0x200, 0x100);
        CHECK_EQ(CallR3(*m, kCode + 0x200), 9u);
    });
}

// Monomorphic inline cache for CallIndirect (bctrl) and ExitIndirect (bctr): monomorphic hits, polymorphic switching,
// code invalidation clearing cached targets, SetHook / SetLeafHook / ClearHook overriding cached targets, and
// unfetchable targets.
TEST(Runtime_IndirectBranchIc) {
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    constexpr uint32_t kCalleeA = 0x80005000u;
    constexpr uint32_t kCalleeB = 0x80005100u;
    constexpr uint32_t kCalleeC = 0x80005200u;
    constexpr uint32_t kCallInd = 0x80006000u;
    constexpr uint32_t kExitInd = 0x80006100u;

    m->Load(ConstFn(kCalleeA, 11));
    m->Load(ConstFn(kCalleeB, 22));
    m->Load(ConstFn(kCalleeC, 33));

    // kCallInd(r3 = target): mtctr r3; bctrl; blr
    {
        Asm a(kCallInd);
        a.Prologue(true);
        a.mtctr(r3);
        a.bctrl();
        a.Epilogue(true);
        a.Finish();
        m->Load(a);
    }
    // kExitInd(r3 = target): mtctr r3; bctr (tail-calls target)
    {
        Asm a(kExitInd);
        a.mtctr(r3);
        a.bctr();
        a.Finish();
        m->Load(a);
    }

    // 1. Monomorphic hits + polymorphic switching on both bctrl and bctr.
    for (uint32_t site : {kCallInd, kExitInd}) {
        for (int i = 0; i < 4; ++i) CHECK_EQ(CallR3(*m, site, kCalleeA), 11u);
        CHECK_EQ(CallR3(*m, site, kCalleeB), 22u);
        CHECK_EQ(CallR3(*m, site, kCalleeB), 22u);
        CHECK_EQ(CallR3(*m, site, kCalleeC), 33u);
        CHECK_EQ(CallR3(*m, site, kCalleeA), 11u);
    }

    // 2. Host write / invalidation of a cached IC target must invalidate the IC.
    const uint32_t patchBe = poyo::Bswap32(LiR3(77));
    m->engine->Write(kCalleeA, &patchBe, 4);
    CHECK_EQ(CallR3(*m, kCallInd, kCalleeA), 77u);
    CHECK_EQ(CallR3(*m, kExitInd, kCalleeA), 77u);

    // 3. SetHook / SetLeafHook / ClearHook on an IC-cached target must override and restore cleanly.
    int hookCalls = 0;
    auto hookFn = [](State& s, void* u) noexcept -> poyo::HookResult {
        ++*static_cast<int*>(u);
        s.gpr[3] = 99u;
        return poyo::HookResult::Return;
    };
    m->engine->SetHook(kCalleeA, hookFn, &hookCalls);
    CHECK_EQ(CallR3(*m, kCallInd, kCalleeA), 99u);
    CHECK_EQ(CallR3(*m, kExitInd, kCalleeA), 99u);
    CHECK_EQ(hookCalls, 2);

    m->engine->SetLeafHook(kCalleeA, hookFn, &hookCalls);
    CHECK_EQ(CallR3(*m, kCallInd, kCalleeA), 99u);
    CHECK_EQ(CallR3(*m, kExitInd, kCalleeA), 99u);
    CHECK_EQ(hookCalls, 4);

    m->engine->ClearHook(kCalleeA);
    CHECK_EQ(CallR3(*m, kCallInd, kCalleeA), 77u);
    CHECK_EQ(CallR3(*m, kExitInd, kCalleeA), 77u);

    // 4. Unfetchable target leaves as Invalid without corrupting the IC.
    for (uint32_t site : {kCallInd, kExitInd}) {
        State s = NewState();
        s.gpr[3] = 0xC0005000u;
        CHECK(m->engine->Call(s, site).kind == ExitKind::Invalid);
        CHECK_EQ(CallR3(*m, site, kCalleeB), 22u);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Precompile and in-RAM staged portable records on synthetic code: background precompilation, concurrent host writes,
// 128-bit hash validation and stale staged eviction, two-lane hot precompile, and DrainExecutedPcs.

namespace {

constexpr uint32_t kPreOrg = 0x80010000u, kPreData = 0x80400000u;
constexpr uint32_t kPreF = 0x80020000u;

void LoadSum(Machine& m, int32_t k = 7) {
    m.Load(SumMain(kPreOrg, kPreData));
    m.Load(SumHelper(kPreOrg, k));
}

}  // namespace

TEST(RuntimeCache_Precompile) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode, PrecompileOptions(2));
        LoadSum(*m);
        const uint32_t pcs[] = {kPreOrg, kPreOrg + 0x400};
        m->engine->Precompile(pcs, 2);
        m->engine->WaitForPrecompile();
        const CompileStats s0 = m->engine->GetCompileStats();
        CHECK_EQ(s0.precompiled, 2u);
        const auto before = m->stats();
        CHECK_EQ(CallR3(*m, kPreOrg, 30), SumExpected(30, 7));
        const auto after = m->stats();
        // Everything the call reached was precompiled.
        CHECK_EQ(after.nativeRegions, before.nativeRegions);
        CHECK_EQ(after.irRegions, before.irRegions);
        // Again: already present.
        m->engine->Precompile(pcs, 2);
        m->engine->WaitForPrecompile();
        CHECK_EQ(m->engine->GetCompileStats().precompileSkipped, 2u);
    });
}

TEST(RuntimeCache_PrecompileThenModify) {
    // Host writes racing with Precompile: whatever order they land in, the final code is the written one.
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode, PrecompileOptions(2));
        for (int i = 0; i < 60; ++i) {
            const uint32_t pc = kPreF + 0x100u * static_cast<uint32_t>(i & 7);
            const uint32_t w0[2] = {poyo::Bswap32(LiR3(i)), poyo::Bswap32(poyo_test::ppc::kBlr)};
            m->engine->Write(pc, w0, sizeof w0);
            m->engine->Precompile(&pc, 1);
            if (i & 1) m->engine->WaitForPrecompile();
            const uint32_t w1[2] = {poyo::Bswap32(LiR3(i + 1000)), poyo::Bswap32(poyo_test::ppc::kBlr)};
            m->engine->Write(pc, w1, sizeof w1);
            m->engine->WaitForPrecompile();
            CHECK_EQ(CallR3(*m, pc, 0), static_cast<uint32_t>(i + 1000));
        }
    });
}

TEST(RuntimeCache_NoDiskHashStagedAndHotLane) {
    // Worker-staged records validate via 128-bit codeHash/codeHash2. Re-precompiling after guest memory is patched
    // evicts the stale staged record and stages the fresh code.
    EngineOptions o = PrecompileOptions(2);
    o.precompileTruncatedExits = true;
    auto m = Machine::Create(Mode::Native, o);
    if (!m->native) return;
    LoadSum(*m);
    const uint32_t pcs[] = {kPreOrg, kPreOrg + 0x400};
    m->engine->Precompile(pcs, 2, /*highPriority=*/true);
    m->engine->WaitForPrecompile();
    CHECK_EQ(m->engine->GetCompileStats().precompiled, 2u);

    // Patch kPreOrg + 0x400 before executing it (while it is still only in staged_).
    m->Load(SumHelper(kPreOrg, 100));
    const uint32_t single = kPreOrg + 0x400;
    m->engine->Precompile(&single, 1, /*highPriority=*/true);
    m->engine->WaitForPrecompile();
    const auto before = m->stats();
    // kPreOrg + 0x400 was re-precompiled (stale staged record evicted) and runs directly from staged with no recompile.
    CHECK_EQ(CallR3(*m, kPreOrg + 0x400, 5), 115u);
    CHECK_EQ(m->stats().nativeRegions, before.nativeRegions);
    // kPreOrg inlined the old SumHelper; its 128-bit codeHash/codeHash2 detects the patch and recompiles fresh code.
    CHECK_EQ(CallR3(*m, kPreOrg, 30), SumExpected(30, 100));
    CHECK_EQ(m->stats().nativeRegions, before.nativeRegions + 1u);

    // DrainExecutedPcs reports newly installed/executed entry PCs and clears the buffer.
    std::vector<uint32_t> executed;
    CHECK(m->engine->DrainExecutedPcs(executed) >= 2u);
    CHECK(std::find(executed.begin(), executed.end(), kPreOrg) != executed.end());
    CHECK(std::find(executed.begin(), executed.end(), kPreOrg + 0x400) != executed.end());
    std::vector<uint32_t> again;
    CHECK_EQ(m->engine->DrainExecutedPcs(again), 0u);
}

TEST(Runtime_CrashDiagnosticsAndUnwind) {
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;
    constexpr uint32_t kFnA = 0x80005000u;
    constexpr uint32_t kFnB = 0x80005100u;
    constexpr uint32_t kFnC = 0x80005200u;
    constexpr uint32_t kHookPc = 0x80005300u;
    // Build 3 nested guest functions A -> B -> C -> Hook (using indirect bctrl so calls aren't inlined).
    auto buildCaller = [&](uint32_t addr, uint32_t target) {
        Asm a(addr);
        a.Prologue(true);
        a.LoadImm(r12, target);
        a.mtctr(r12);
        a.bctrl();
        a.addi(r3, r3, 1);
        a.Epilogue(true);
        a.Finish();
        m->Load(a);
    };
    buildCaller(kFnA, kFnB);
    buildCaller(kFnB, kFnC);
    buildCaller(kFnC, kHookPc);

    struct DiagCtx {
        Engine* engine = nullptr;
        bool checked = false;
        size_t guestDepth = 0;
        poyo::GuestFrame frames[8]{};
        size_t unwoundPoyoFrames = 0;
        bool unwoundPastTrampoline = false;
    } ctx{m->engine.get()};

    auto diagHook = [](State& s, void* user) noexcept -> HookResult {
        auto* c = static_cast<DiagCtx*>(user);
        c->guestDepth = c->engine->WalkGuestFrames(s, 0, c->frames, 8);
#if defined(_WIN32) && POYO_HOST_X64
        void* bt[32]{};
        const USHORT n = RtlCaptureStackBackTrace(0, 32, bt, nullptr);
        bool sawTramp = false;
        for (USHORT i = 0; i < n; ++i) {
            poyo::CodeLocation loc;
            if (c->engine->DescribeHostCode(reinterpret_cast<uintptr_t>(bt[i]), loc)) {
                ++c->unwoundPoyoFrames;
                if (loc.kind == poyo::CodeKind::Stub && loc.name && std::strcmp(loc.name, "poyo_stub_trampoline") == 0)
                    sawTramp = true;
            } else if (sawTramp) {
                c->unwoundPastTrampoline = true;
            }
        }
#elif (defined(__linux__) || defined(__APPLE__)) && (defined(__x86_64__) || defined(__aarch64__))
        struct TraceCtx {
            DiagCtx* c;
            bool sawTramp = false;
            int count = 0;
        } tc{c};
        _Unwind_Backtrace(
            [](struct _Unwind_Context* uc, void* arg) -> _Unwind_Reason_Code {
                auto* t = static_cast<TraceCtx*>(arg);
                if (t->count++ >= 32) return _URC_END_OF_STACK;
                const uintptr_t ip = _Unwind_GetIP(uc);
                if (ip == 0) return _URC_NO_REASON;
                poyo::CodeLocation loc;
                if (t->c->engine->DescribeHostCode(ip, loc)) {
                    ++t->c->unwoundPoyoFrames;
                    if (loc.kind == poyo::CodeKind::Stub && loc.name &&
                        std::strcmp(loc.name, "poyo_stub_trampoline") == 0)
                        t->sawTramp = true;
                } else if (t->sawTramp) {
                    t->c->unwoundPastTrampoline = true;
                }
                return _URC_NO_REASON;
            },
            &tc);
#endif
        c->checked = true;
        s.gpr[3] = 40;
        return HookResult::Return;
    };
    m->engine->SetHook(kHookPc, diagHook, &ctx);

    State s = NewState();
    CHECK(m->engine->Call(s, kFnA).kind == ExitKind::Returned);
    CHECK_EQ(s.gpr[3], 43u);
    CHECK(ctx.checked);
    // 3 guest caller frames: C -> B -> A.
    CHECK_EQ(ctx.guestDepth, 3u);
    CHECK_EQ(ctx.frames[0].callerEntryPc, kFnC);
    CHECK_EQ(ctx.frames[1].callerEntryPc, kFnB);
    CHECK_EQ(ctx.frames[2].callerEntryPc, kFnA);
    CHECK(ctx.frames[0].returnPc > kFnC && ctx.frames[0].returnPc < kFnC + 0x40);
    CHECK(ctx.frames[1].returnPc > kFnB && ctx.frames[1].returnPc < kFnB + 0x40);
    CHECK(ctx.frames[2].returnPc > kFnA && ctx.frames[2].returnPc < kFnA + 0x40);

    // After EnterNative returns, kSlotResetSp/kSlotFrameSp are cleared so WalkGuestFrames sees 0 frames.
    poyo::GuestFrame postFrames[4]{};
    CHECK_EQ(m->engine->WalkGuestFrames(s, 0, postFrames, 4), 0u);

    // DescribeHostCode maps each recorded host return back to its exact region.
    poyo::CodeLocation loc;
    CHECK(m->engine->DescribeHostCode(ctx.frames[0].hostReturn, loc));
    CHECK(loc.kind == poyo::CodeKind::Region);
    CHECK_EQ(loc.entryPc, kFnC);
    CHECK(!m->engine->DescribeHostCode(0x1234, loc));

    // DescribeHostMemory maps MEM1, MEM2, MMIO, policy, dirty, and dispatch table.
    const uintptr_t memBase = reinterpret_cast<uintptr_t>(m->engine->memory().base());
    poyo::GuestMemLocation mloc;
    CHECK(m->engine->DescribeHostMemory(memBase + 0x1234u, mloc));
    CHECK(mloc.zone == poyo::MemZone::GuestRam);
    CHECK_EQ(mloc.guestAddress, 0x80001234u);
    CHECK(m->engine->DescribeHostMemory(memBase + poyo::layout::kMmioOffset + 0x8000u, mloc));
    CHECK(mloc.zone == poyo::MemZone::GuestMmio);
    CHECK_EQ(mloc.guestAddress, 0xCC008000u);
    CHECK(m->engine->DescribeHostMemory(memBase + static_cast<uintptr_t>(poyo::layout::kPolicyOffset) + 0x10u, mloc));
    CHECK(mloc.zone == poyo::MemZone::PolicyMap);
    CHECK_EQ(mloc.guestAddress, 0x80010000u);
    CHECK(m->engine->DescribeHostMemory(memBase - poyo::layout::kWindowSize + 0x5000u, mloc));
    CHECK(mloc.zone == poyo::MemZone::DispatchTable);
    CHECK_EQ(mloc.guestAddress, 0x80005000u);

#if (defined(_WIN32) && POYO_HOST_X64) || ((defined(__linux__) || defined(__APPLE__)) && (defined(__x86_64__) || defined(__aarch64__)))
    // Host unwinder walked through hookStub + 3 JIT regions + trampoline back into C++!
    CHECK(ctx.unwoundPoyoFrames >= 5u);
    CHECK(ctx.unwoundPastTrampoline);

    // Also verify SetLeafHook unwinds cleanly through EmitLeafHookStub + 3 JIT regions + trampoline!
    DiagCtx leafCtx{m->engine.get()};
    m->engine->SetLeafHook(kHookPc, diagHook, &leafCtx);
    State sLeaf = NewState();
    CHECK(m->engine->Call(sLeaf, kFnA).kind == ExitKind::Returned);
    CHECK_EQ(sLeaf.gpr[3], 43u);
    CHECK(leafCtx.checked);
    CHECK(leafCtx.unwoundPoyoFrames >= 5u);
    CHECK(leafCtx.unwoundPastTrampoline);
#endif

    // Verify background Precompile workers still run with host unwind enabled (SameStubs must match on Win64 too).
    constexpr uint32_t kPrePc = 0x80009000u;
    {
        Asm a(kPrePc);
        a.li(r3, 77);
        a.blr();
        a.Finish();
        m->Load(a);
    }
    const uint32_t preList[1] = {kPrePc};
    m->engine->Precompile(preList, 1);
    m->engine->WaitForPrecompile();
    const poyo::CompileStats st = m->engine->GetCompileStats();
    CHECK(st.precompiled >= 1u);
}

TEST(Runtime_BugPassRegressions) {
    auto writeBe32 = [](poyo::GuestMemory& mem, uint32_t addr, uint32_t v) {
        const uint32_t be = poyo::Bswap32(v);
        mem.Write(addr, &be, 4);
    };
    auto writeBe64 = [](poyo::GuestMemory& mem, uint32_t addr, uint64_t v) {
        const uint64_t be = poyo::Bswap64(v);
        mem.Write(addr, &be, 8);
    };
    auto putWords = [&](poyo::GuestMemory& mem, uint32_t pc, const std::vector<uint32_t>& words) {
        for (size_t i = 0; i < words.size(); ++i) writeBe32(mem, pc + static_cast<uint32_t>(4 * i), words[i]);
    };

    // 1. SpecializeSda across Op::Interp (lwarx r2, 0, r5 then lwz r3, 0(r2)) must NOT fold r2 to stale SDA2.
    {
        auto m = Machine::Create(Mode::Native);
        constexpr uint32_t kPc = 0x80004000u;
        constexpr uint32_t kSda2 = 0x80020000u;
        constexpr uint32_t kNewR2 = 0x80021000u;
        constexpr uint32_t kPtrSlot = 0x80022000u;
        writeBe32(m->engine->memory(), kPtrSlot, kNewR2);
        writeBe32(m->engine->memory(), kSda2, 0x11111111u);
        writeBe32(m->engine->memory(), kNewR2, 0x22222222u);
        // lwarx r2, 0, r5 (XO=20, primary 31); lwz r3, 0(r2); blr
        const uint32_t lwarxR2R5 = (31u << 26) | (2u << 21) | (0u << 16) | (5u << 11) | (20u << 1);
        const uint32_t lwzR3R2 = (32u << 26) | (3u << 21) | (2u << 16);
        putWords(m->engine->memory(), kPc, {lwarxR2R5, lwzR3R2, poyo_test::ppc::kBlr});
        State s = NewState();
        s.gpr[2] = kSda2;
        s.gpr[13] = 0x80030000u;
        s.gpr[5] = kPtrSlot;
        CHECK(m->engine->Call(s, kPc).kind == ExitKind::Returned);
        CHECK_EQ(s.gpr[2], kNewR2);
        CHECK_EQ(s.gpr[3], 0x22222222u);
    }

    // 2. ForwardGuestMemory must NOT eliminate a RAM reload after an MMIO store whose StoreHandler DMAs into RAM.
    {
        auto m = Machine::Create(Mode::Native);
        constexpr uint32_t kPc = 0x80004200u;
        constexpr uint32_t kRamAddr = 0x80024000u;
        writeBe32(m->engine->memory(), kRamAddr, 0xAAAAAAAAu);
        struct DmaCtx {
            poyo::GuestMemory* mem;
            uint32_t ramAddr;
        } dctx{&m->engine->memory(), kRamAddr};
        m->engine->SetStoreHandler(
            [](void* user, uint32_t, const uint8_t*, uint32_t) noexcept {
                auto* d = static_cast<DmaCtx*>(user);
                const uint32_t be = poyo::Bswap32(0xBBBBBBBBu);
                d->mem->Write(d->ramAddr, &be, 4);
            },
            &dctx);
        Asm a(kPc);
        a.LoadImm(r4, kRamAddr);
        a.LoadImm(r5, 0xCC006000u);
        a.lwz(r6, 0, r4);
        a.stw(r6, 0, r5);
        a.lwz(r3, 0, r4);
        a.blr();
        a.Finish();
        m->Load(a);
        State s = NewState();
        CHECK(m->engine->Call(s, kPc).kind == ExitKind::Returned);
        CHECK_EQ(s.gpr[6], 0xAAAAAAAAu);
        CHECK_EQ(s.gpr[3], 0xBBBBBBBBu);
    }

    // 3. stswx with XER[25:31] == 0 at a misaligned MMIO address must be a no-op (zero StoreHandler calls).
    {
        auto m = Machine::Create(Mode::Native);
        constexpr uint32_t kPc = 0x80004400u;
        uint32_t stores = 0;
        m->engine->SetStoreHandler(
            [](void* user, uint32_t, const uint8_t*, uint32_t) noexcept { ++(*static_cast<uint32_t*>(user)); },
            &stores);
        // stswx r3, 0, r4 (primary 31, XO=661)
        const uint32_t stswx = (31u << 26) | (3u << 21) | (0u << 16) | (4u << 11) | (661u << 1);
        putWords(m->engine->memory(), kPc, {stswx, poyo_test::ppc::kBlr});
        State s = NewState();
        s.gpr[4] = 0xCC006001u;
        s.xerByteCount = 0;
        CHECK(m->engine->Call(s, kPc).kind == ExitKind::Returned);
        CHECK_EQ(stores, 0u);
    }

    // 4. 4x Load32 batch with all 16 FPRs/XMMs live must NOT hit "out of vector temporaries".
    {
        auto m = Machine::Create(Mode::Native);
        constexpr uint32_t kPc = 0x80004600u;
        constexpr uint32_t kBuf = 0x80026000u;
        for (uint32_t i = 0; i < 4; ++i) writeBe32(m->engine->memory(), kBuf + 4 * i, 0x1000u + i);
        std::vector<uint32_t> insns;
        // Load 16 distinct doubles into f0..f15 from kBuf+0x40.. (making 16 XMMs live across the 4x Load32).
        for (uint32_t f = 0; f < 16; ++f) {
            writeBe64(m->engine->memory(), kBuf + 0x40 + 8 * f, 0x3FF0000000000000ull + (uint64_t{f} << 48));
            // lfd f, (0x40 + 8*f)(r4)
            insns.push_back((50u << 26) | (f << 21) | (4u << 16) | static_cast<uint16_t>(0x40 + 8 * f));
        }
        // 4 contiguous lwz into r5..r8 (triggers EmitSwap32x4Copy on SSSE3/AVX)
        for (uint32_t i = 0; i < 4; ++i)
            insns.push_back((32u << 26) | ((5u + i) << 21) | (4u << 16) | static_cast<uint16_t>(4 * i));
        // Use all 16 FPRs after the loads so all 16 XMMs stay live across the 4x Load32 batch
        for (uint32_t f = 1; f < 16; ++f) {
            // fadd f0, f0, f (primary 63, XO=21)
            insns.push_back((63u << 26) | (0u << 21) | (0u << 16) | (f << 11) | (21u << 1));
        }
        auto addInsn = [](uint32_t d, uint32_t a, uint32_t b) -> uint32_t {
            return (31u << 26) | (d << 21) | (a << 16) | (b << 11) | (266u << 1);
        };
        insns.push_back(addInsn(3, 5, 6));
        insns.push_back(addInsn(3, 3, 7));
        insns.push_back(addInsn(3, 3, 8));
        insns.push_back(poyo_test::ppc::kBlr);
        putWords(m->engine->memory(), kPc, insns);
        State s = NewState();
        s.gpr[4] = kBuf;
        CHECK(m->engine->Call(s, kPc).kind == ExitKind::Returned);
        CHECK_EQ(s.gpr[3], 0x4006u);
    }
}
