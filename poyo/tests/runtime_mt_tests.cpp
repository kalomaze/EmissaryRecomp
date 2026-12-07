// Multi-threaded runtime and precompile concurrency tests (run under the x64-tsan preset too):
//   - two guest threads running their own code (one self-modifying) while a third invalidates and flushes;
//   - background Precompile racing with foreground calls;
//   - Precompile + host invalidation racing with running guest code;
//   - Engine destruction while precompile workers are active.
#include "runtime_test_util.h"

#include <atomic>
#include <thread>
#include <vector>

using namespace rt_test;
using poyo::ExitKind;
using poyo::RunResult;
using poyo::State;

namespace {

constexpr uint32_t kCodeA = 0x80020000u, kFnA = 0x80021000u, kDataA = 0x80400000u;
constexpr uint32_t kCodeB = 0x80030000u, kFnB = 0x80031000u, kDataB = 0x80500000u;
constexpr uint32_t kStackA = 0x80E00000u, kStackB = 0x80D00000u;

// main(r3 = n): r4 = f(); loop n times accumulating i * f-ish values into r3, storing partial sums to data; then
// stores (r3 + 1) as `li r3, k` into f's first word when r6 != 0 (thread A's self-modification).
Asm Program(uint32_t at, uint32_t fn, uint32_t data) {
    Asm a(at);
    const int loop = a.Label(), noPatch = a.Label();
    a.Prologue(true);
    a.mr(r31, r3);
    a.blTo(fn);  // r3 = f()
    a.mr(r7, r3);
    a.li(r3, 0);
    a.mtctr(r31);
    a.LoadImm(r8, data);
    a.li(r9, 0);
    a.Bind(loop);
    a.addi(r9, r9, 1);
    a.mullw(r10, r9, r7);
    a.add(r3, r3, r10);
    a.slwi(r11, r9, 2);
    a.stwx(r3, r8, r11);
    a.bdnz(loop);
    a.cmpwi(0, r6, 0);
    a.beq(noPatch);
    a.LoadImm(r4, fn);
    a.stw(r6, 0, r4);  // the new first word of f
    a.Bind(noPatch);
    a.Epilogue(true);
    a.Finish();
    return a;
}

uint32_t Expected(uint32_t n, uint32_t f) {
    uint32_t sum = 0;
    for (uint32_t i = 1; i <= n; ++i) sum += i * f;
    return sum;
}

uint32_t ProgramOrg(int i) { return 0x80100000u + 0x10000u * static_cast<uint32_t>(i); }
uint32_t ProgramData(int i) { return 0x80800000u + 0x10000u * static_cast<uint32_t>(i); }

}  // namespace

TEST(Runtime_ThreadsWithConcurrentInvalidation) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        m->Load(Program(kCodeA, kFnA, kDataA));
        m->Load(ConstFn(kFnA, 1));
        m->Load(Program(kCodeB, kFnB, kDataB));
        m->Load(ConstFn(kFnB, 7));

        constexpr uint32_t kIters = 300;
        std::atomic<int> running{2};
        std::atomic<int> failures{0};

        std::thread a([&] {
            uint32_t value = 1;
            for (uint32_t i = 0; i < kIters; ++i) {
                State s = NewState();
                s.gpr[1] = kStackA;
                s.gpr[3] = 50u + (i & 15u);
                const uint32_t next = (value % 200u) + 1u;
                s.gpr[6] = LiR3(static_cast<int32_t>(next));  // patch f for the next iteration
                const RunResult r = m->engine->Call(s, kCodeA);
                if (r.kind != ExitKind::Returned || s.gpr[3] != Expected(50u + (i & 15u), value)) {
                    if (failures.fetch_add(1) < 5)
                        std::fprintf(stderr, "thread A iteration %u: kind %d r3 %u expected %u\n", i,
                                     static_cast<int>(r.kind), s.gpr[3], Expected(50u + (i & 15u), value));
                }
                value = next;
            }
            running.fetch_sub(1);
        });
        std::thread b([&] {
            for (uint32_t i = 0; i < kIters; ++i) {
                State s = NewState();
                s.gpr[1] = kStackB;
                s.gpr[3] = 40u + (i & 7u);
                s.gpr[6] = 0;
                const RunResult r = m->engine->Call(s, kCodeB);
                if (r.kind != ExitKind::Returned || s.gpr[3] != Expected(40u + (i & 7u), 7u)) {
                    if (failures.fetch_add(1) < 5)
                        std::fprintf(stderr, "thread B iteration %u: kind %d r3 %u\n", i, static_cast<int>(r.kind),
                                     s.gpr[3]);
                }
            }
            running.fetch_sub(1);
        });
        std::thread c([&] {
            uint32_t n = 0;
            while (running.load() > 0) {
                m->engine->InvalidateRange(kCodeA, 0x100);
                m->engine->InvalidateRange(kCodeB + 0x20, 4);
                m->engine->InvalidateRange(kFnB, 8);
                if (++n % 64 == 0) m->engine->Flush();
                std::this_thread::yield();
            }
        });
        a.join();
        b.join();
        c.join();
        CHECK_EQ(failures.load(), 0);
        const auto st = m->stats();
        CHECK(st.invalidated > 0);
        CHECK(st.nativeRegions + st.irRegions > 4);
        std::fprintf(stderr, "  %s: %llu regions built, %llu invalidated, %llu reclaims\n", ModeName(mode),
                     static_cast<unsigned long long>(st.nativeRegions + st.irRegions),
                     static_cast<unsigned long long>(st.invalidated), static_cast<unsigned long long>(st.reclaims));
    });
}

TEST(Runtime_PrecompileAndConcurrentCalls) {
    auto m = Machine::Create(Mode::Native);
    if (!m->native) return;

    constexpr uint32_t kEntry = 0x80040000u;
    constexpr uint32_t kTail = 0x80060000u;
    {
        Asm a(kEntry);
        a.addi(r3, r3, 10);
        a.bTo(kTail);
        a.Finish();
        m->Load(a);
    }
    {
        Asm a(kTail);
        a.addi(r3, r3, 32);
        a.blr();
        a.Finish();
        m->Load(a);
    }

    // Queue a batch of valid functions concurrently with foreground calls exercising lock-free DriveLookup + activeMu_.
    constexpr uint32_t kBgBase = 0x80080000u;
    std::vector<uint32_t> bgPcs;
    for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t pc = kBgBase + i * 16u;
        m->Load(ConstFn(pc, static_cast<int32_t>(i + 1)));
        bgPcs.push_back(pc);
    }
    m->engine->Precompile(bgPcs.data(), bgPcs.size());
    const uint32_t entryPcs[2] = {kEntry, kTail};
    m->engine->Precompile(entryPcs, 2);

    std::atomic<int> failures{0};
    std::thread caller([&] {
        for (int i = 0; i < 200; ++i) {
            State s = NewState();
            s.gpr[3] = static_cast<uint32_t>(i);
            const RunResult r = m->engine->Call(s, kEntry);
            if (r.kind != ExitKind::Returned || s.gpr[3] != static_cast<uint32_t>(i + 42)) failures.fetch_add(1);
        }
    });
    caller.join();
    m->engine->WaitForPrecompile();
    CHECK_EQ(failures.load(), 0);
    const auto stats = m->engine->GetCompileStats();
    CHECK(stats.precompiled > 0);
}

TEST(RuntimeCacheMt_PrecompileWhileRunning) {
    // A guest thread keeps calling program 0 while this thread precompiles programs 1..N (and program 0 itself)
    // and rewrites program 1's helper constant through host writes (invalidating precompiled / live regions).
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode, PrecompileOptions(3));
        constexpr int kPrograms = 6;
        for (int i = 0; i < kPrograms; ++i) {
            m->Load(SumMain(ProgramOrg(i), ProgramData(i)));
            m->Load(SumHelper(ProgramOrg(i), i));
        }
        std::atomic<bool> done{false};
        std::atomic<int> wrong{0};
        std::thread guest([&] {
            for (int r = 0; r < 300 && !done.load(); ++r) {
                State s = NewState();
                s.gpr[1] = 0x80E00000u;
                s.gpr[3] = 8;
                m->engine->Call(s, ProgramOrg(0));
                if (s.gpr[3] != SumExpected(8, 0)) wrong.fetch_add(1);
            }
        });
        std::vector<uint32_t> pcs;
        for (int i = 0; i < kPrograms; ++i) {
            pcs.push_back(ProgramOrg(i));
            pcs.push_back(ProgramOrg(i) + 0x400);
        }
        for (int round = 0; round < 20; ++round) {
            m->engine->Precompile(pcs.data(), pcs.size(), (round & 1) != 0);
            // Helper of program 1: `addi r3, r3, k` is its fourth word; k alternates.
            const int32_t k = 1 + (round & 1) * 100;
            const uint32_t be = poyo::Bswap32(poyo_test::ppc::DForm(Opcode::Addi, 3, 3, k));
            m->engine->Write(ProgramOrg(1) + 0x400 + 12, &be, 4);  // under the engine lock: race-free
            if (round % 4 == 3) m->engine->WaitForPrecompile();
        }
        m->engine->WaitForPrecompile();
        const int32_t k = 1 + (19 & 1) * 100;
        done.store(true);
        guest.join();
        CHECK_EQ(wrong.load(), 0);
        CHECK_EQ(CallR3(*m, ProgramOrg(1), 6), SumExpected(6, k));
        for (int i = 2; i < kPrograms; ++i) CHECK_EQ(CallR3(*m, ProgramOrg(i), 6), SumExpected(6, i));
    });
}

TEST(RuntimeCacheMt_EngineDestroyedWhilePrecompiling) {
    // Destruction cleanly stops the workers and drops queued work.
    for (int rep = 0; rep < 5; ++rep) {
        auto m = Machine::Create(Mode::Native, PrecompileOptions(4));
        std::vector<uint32_t> pcs;
        for (int i = 0; i < 6; ++i) {
            m->Load(SumMain(ProgramOrg(i), ProgramData(i)));
            m->Load(SumHelper(ProgramOrg(i), i));
            pcs.push_back(ProgramOrg(i));
            pcs.push_back(ProgramOrg(i) + 0x400);
        }
        m->engine->Precompile(pcs.data(), pcs.size());
        m.reset();
    }
}
