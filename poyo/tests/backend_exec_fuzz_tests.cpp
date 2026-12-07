// Host backend fuzz: random well-formed IR functions (tests/ir_test_support's generator: loops, diamonds, calls,
// barriers, memory, CR, FP) through the default passes (compare/branch fusion included), sometimes critical-edge
// splitting, allocation with the backend's registers or fewer (forcing spills, rematerialized constants and edge-move
// cycles), compiled and run natively; compared with the IR interpreter (RunFake: FakeInterp, FakeCallee) on random
// states and memory. POYO_BACKEND_FUZZ_COUNT (or POYO_X64_FUZZ_COUNT) sets functions per config; POYO_TEST_SEED seed.
#include "harness.h"
#include "backend_exec_support.h"
#include "ir_test_support.h"

#include "ir/passes.h"
#include "ir/print.h"
#include "ir/verify.h"
#include "mem/layout.h"

#include <cstdio>
#include <string>

using namespace poyo;
using namespace poyo::ir;
using namespace poyo_exec;
using poyo_test_ir::Rng;

namespace {

int Count() {
#if POYO_HOST_X64
    constexpr uint64_t kDefault = 4000;
#else
    constexpr uint64_t kDefault = 1000;
#endif
    const uint64_t v = poyo_test::EnvU64("POYO_BACKEND_FUZZ_COUNT", poyo_test::EnvU64("POYO_X64_FUZZ_COUNT", kDefault));
    return static_cast<int>(v ? v : kDefault);
}

// Swaps the targets of some branches (condition replaced by Select(cond, 0, 1)) so loop back edges become taken
// edges: the generator's loops branch back on the false side only.
void SwapSomeBranches(Function& f, Rng& rng) {
    const size_t nb = f.blocks.size();
    for (size_t b = 0; b < nb; ++b) {
        Block& blk = f.blocks[b];
        if (blk.insts.empty()) continue;
        const ValueId br = blk.insts.back();
        if (f.insts[br].op != Op::Branch || !rng.Chance(60)) continue;
        auto add = [&](Op op, ValueId a, ValueId bb, ValueId c, uint64_t imm) {
            Inst in;
            in.op = op;
            in.type = Type::I32;
            in.a = a;
            in.b = bb;
            in.c = c;
            in.imm = imm;
            f.insts.push_back(in);
            const ValueId v = static_cast<ValueId>(f.insts.size() - 1);
            blk.insts.insert(blk.insts.end() - 1, v);
            return v;
        };
        const ValueId zero = add(Op::ConstI32, kNoValue, kNoValue, kNoValue, 0);
        const ValueId one = add(Op::ConstI32, kNoValue, kNoValue, kNoValue, 1);
        const ValueId sel = add(Op::Select, f.insts[br].a, zero, one, 0);
        Inst& in = f.insts[br];
        in.a = sel;
        in.flags &= static_cast<uint8_t>(~kFlagFusedCmp);
        in.imm = (in.imm >> 32) | (in.imm << 32);
    }
    FuseCompareBranches(f);
}

void Fuzz(const BackendConfig& cfg, uint64_t seedBase) {
    Harness h(cfg.options);
    REQUIRE(h.ok());
    const int count = Count();
    Rng rng(seedBase);
    const TargetRegs full = h.target();
    const TargetRegs variants[4] = {full, Limited(full, 3, 3), Limited(full, 0, 0), Limited(full, 1, 2)};
    uint64_t runs = 0;
    struct {
        uint64_t scratch = 0, takenEdge = 0, fallEdge = 0, spill = 0, remat = 0, fused = 0, calls = 0, homed = 0;
        uint64_t homeMoves = 0;
    } shapes;
    for (int i = 0; i < count; ++i) {
        poyo_test_ir::GenOptions opt;
        opt.maxDepth = 2 + rng.Below(3);
        opt.maxOpsPerBlock = 4 + rng.Below(12);
        const Function f = poyo_test_ir::RandomFunction(rng, opt);
        Function g = f;
        RunDefaultPasses(g);
        if (rng.Chance(50)) SwapSomeBranches(g, rng);
        if (rng.Chance(50)) SplitCriticalEdges(g);
        std::string err;
        if (!Verify(g, &err)) {
            CHECK_MSG(false, "%s function %d: verify after passes: %s", cfg.name, i, err.c_str());
            return;
        }
        const int vi = i % 4;
        uint32_t offset;
        Allocation alloc;
        if (!h.Compile(g, variants[vi], &offset, &err, &alloc)) {
            // A starved allocation of a huge function may exceed the spill area: that is the allocator's answer.
            if (err.find("spill area too small") != std::string::npos) continue;
            CHECK_MSG(false, "%s function %d variant %d: %s\n%s", cfg.name, i, vi, err.c_str(), Print(g).c_str());
            return;
        }
        for (const Move& m : alloc.moves) {
            shapes.scratch += m.to.kind == LocKind::Scratch;
            shapes.homeMoves += m.to.kind == LocKind::StateRemat;
        }
        for (const EdgeMoves& e : alloc.edges)
            if (g.insts[g.blocks[e.from].insts.back()].op == Op::Branch) ++(e.succ == 0 ? shapes.takenEdge : shapes.fallEdge);
        for (ValueId v = 0; v < alloc.loc.size(); ++v) {
            shapes.spill += alloc.loc[v].kind == LocKind::Spill;
            shapes.homed += alloc.loc[v].kind == LocKind::StateRemat && g.insts[v].op != Op::LoadReg;
            shapes.remat += alloc.loc[v].kind == LocKind::Remat;
            shapes.fused += g.insts[v].op == Op::Branch && (g.insts[v].flags & kFlagFusedCmp);
            shapes.calls += g.insts[v].op == Op::Call || g.insts[v].op == Op::CallIndirect;
        }
        // Every third function: the test page's stores take the slow path (liveAcross saving around the call).
        const bool slow = i % 3 == 0;
        if (slow) {
            h.nat().SetPolicy(poyo_test_ir::kMemBase, poyo_test_ir::kMemSize, layout::kPolicyCode);
            h.ref().SetPolicy(poyo_test_ir::kMemBase, poyo_test_ir::kMemSize, layout::kPolicyCode);
        }
        bool failed = false;
        for (int run = 0; run < 4 && !failed; ++run) {
            State s;
            Rng sr(seedBase * 31 + static_cast<uint64_t>(i) * 977 + static_cast<uint64_t>(run));
            poyo_test_ir::RandomState(s, sr);
            std::string diff;
            ++runs;
            if (!h.DifferentialCompiled(g, offset, s, &diff, sr.Next() | 1)) {
                CHECK_MSG(false, "%s function %d variant %d run %d%s: %s\n%s", cfg.name, i, vi, run,
                          slow ? " (slow stores)" : "", diff.c_str(), Print(g).c_str());
                failed = true;
            }
        }
        if (slow) {
            h.nat().ClearPolicy(poyo_test_ir::kMemBase, poyo_test_ir::kMemSize, layout::kPolicyCode);
            h.ref().ClearPolicy(poyo_test_ir::kMemBase, poyo_test_ir::kMemSize, layout::kPolicyCode);
        }
        if (failed) return;
        h.MaybeReset();
    }
    std::printf("backend fuzz %s: %d functions, %llu runs; shapes: %llu cycle moves, %llu / %llu taken / fall-through "
                "branch edges with moves, %llu spilled and %llu rematerialized values, %llu values in State homes (%llu edge "
                "moves into homes), %llu fused branches, %llu calls\n",
                cfg.name, count, static_cast<unsigned long long>(runs), (unsigned long long)shapes.scratch,
                (unsigned long long)shapes.takenEdge, (unsigned long long)shapes.fallEdge,
                (unsigned long long)shapes.spill, (unsigned long long)shapes.remat, (unsigned long long)shapes.homed,
                (unsigned long long)shapes.homeMoves, (unsigned long long)shapes.fused,
                (unsigned long long)shapes.calls);
    if (count >= 1000) {
        CHECK(shapes.scratch > 0);
        CHECK(shapes.takenEdge > 0 && shapes.fallEdge > 0);
        CHECK(shapes.spill > 0 && shapes.remat > 0 && shapes.fused > 0 && shapes.calls > 0);
        CHECK(shapes.homed > 0 && shapes.homeMoves > 0);
    }
}

}  // namespace

TEST(backend_fuzz) {
    uint64_t seed = poyo_test::Seed() * 7919 + 11;
    for (const BackendConfig& cfg : BackendConfigs(false, /*includeFar=*/true)) Fuzz(cfg, ++seed);
}
