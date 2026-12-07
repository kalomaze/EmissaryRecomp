// Fuzz: random well-formed functions through the default passes, critical-edge splitting, register allocation, the
// allocation checker and allocated execution; each stage verified and compared with the original on random states.
// POYO_TEST_SEED changes the corpus; POYO_IR_FUZZ_COUNT the number of functions.
#include "harness.h"
#include "ir_test_support.h"

#include "ir/passes.h"
#include "ir/print.h"
#include "ir/regalloc.h"
#include "ir/verify.h"

#include <string>

using namespace poyo;
using namespace poyo::ir;
using namespace poyo_test_ir;

TEST(ir_fuzz_pipeline) {
    const int count = static_cast<int>(poyo_test::EnvU64("POYO_IR_FUZZ_COUNT", 400));
    Rng rng(poyo_test::Seed() + 3);
    TargetRegs t;
    for (uint8_t i = 0; i < 6; ++i) t.intRegs.push_back(i);
    t.intCallerSaved = 0x0F;  // 0-3 caller-saved, 4-5 callee-saved
    for (uint8_t i = 0; i < 5; ++i) t.vecRegs.push_back(i);
    t.vecCallerSaved = 0x07;
    t.spillBytes = 4096;
    // Every op may reuse a dying first operand's register (the IR interpreter reads all operands before writing).
    t.tiedOps.fill(true);
    // Coverage of the allocator's constructs (each must show up, or the corpus no longer exercises it).
    uint64_t homed = 0, homedPhis = 0, homeMoves = 0, spilled = 0;
    for (int i = 0; i < count; ++i) {
        GenOptions opt;
        opt.maxDepth = 2 + rng.Below(3);
        opt.maxOpsPerBlock = 4 + rng.Below(12);
        const Function f = RandomFunction(rng, opt);
        std::string err, diff;
        if (!Verify(f, &err)) {
            CHECK_MSG(false, "function %d: builder output: %s", i, err.c_str());
            std::fprintf(stderr, "%s", Print(f).c_str());
            return;
        }
        Function g = f;
        RunDefaultPasses(g);
        if (rng.Chance(50)) SplitCriticalEdges(g);
        if (!Verify(g, &err) || !SameBehaviour(f, g, static_cast<uint64_t>(i), 4, &diff)) {
            CHECK_MSG(false, "function %d after passes: %s%s", i, err.c_str(), diff.c_str());
            std::fprintf(stderr, "before:\n%s\nafter:\n%s", Print(f).c_str(), Print(g).c_str());
            return;
        }
        Allocation a;
        if (!Allocate(g, t, a, &err) || !CheckAllocation(g, t, a, &err)) {
            CHECK_MSG(false, "function %d: regalloc: %s", i, err.c_str());
            std::fprintf(stderr, "%s", Print(g).c_str());
            return;
        }
        for (ValueId v = 0; v < g.insts.size(); ++v) {
            if (a.loc[v].kind == LocKind::Spill) ++spilled;
            if (a.loc[v].kind != LocKind::StateRemat || g.insts[v].op == Op::LoadReg) continue;
            ++homed;
            homedPhis += g.insts[v].op == Op::Phi;
        }
        for (const Move& m : a.moves) homeMoves += m.to.kind == LocKind::StateRemat;
        IrInterpOptions o;
        o.allocation = &a;
        o.target = &t;
        if (!SameBehaviour(f, g, static_cast<uint64_t>(i) + 1000, 4, &diff, &o)) {
            CHECK_MSG(false, "function %d: allocated run: %s", i, diff.c_str());
            std::fprintf(stderr, "%s", Print(g).c_str());
            return;
        }
    }
    std::fprintf(stderr, "  %d functions: %llu values in State homes (%llu phis, %llu edge moves into homes), %llu spilled\n",
                 count, static_cast<unsigned long long>(homed), static_cast<unsigned long long>(homedPhis),
                 static_cast<unsigned long long>(homeMoves), static_cast<unsigned long long>(spilled));
    if (count >= 200) {
        CHECK(homed > 0);
        CHECK(homedPhis > 0);
        CHECK(homeMoves > 0);
        CHECK(spilled > 0);
    }
}

