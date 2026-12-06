// Frontend on real code: Brawl's main.dol, read from Disc/ at run time (skipped silently without it; no retail byte is
// ever copied into the repository). Its text and data sections are loaded into a GuestMemory per the DOL header;
// region entries are the DOL entry point and every `bl` target inside a text section. Every region must build, verify
// before and after the default passes, and allocate (and pass CheckAllocation) with x86-64-like and AArch64-like
// register files and the real spill area (jit_abi.h kSpillBytes). Prints: regions, instructions, blocks, allocation
// failures, State homes, Interp fallbacks by opcode, build times. POYO_MAIN_DOL overrides the path;
// POYO_DOL_MAX_REGIONS caps the count (0 = all).
#include "dol_test_util.h"
#include "frontend_test_util.h"
#include "harness.h"

#include "ir/passes.h"
#include "ir/print.h"
#include "ir/regalloc.h"
#include "ir/verify.h"
#include "runtime/jit_abi.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

using namespace poyo;
using namespace poyo::ir;
using namespace fe_test;
using isa::Opcode;

namespace {

using Clock = std::chrono::steady_clock;
double Ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

// The 6 regions that needed more than the spill area before State homes (FP-heavy, calls in loops, >100 live V128 phis).
constexpr uint32_t kSpillHeavyEntries[] = {0x80034998u, 0x80080B40u, 0x802FDD08u,
                                           0x80313794u, 0x8031ED68u, 0x8037D738u};

bool IsSpillHeavy(uint32_t pc) {
    for (uint32_t e : kSpillHeavyEntries)
        if (e == pc) return true;
    return false;
}

uint64_t CountHomed(const Function& f, const Allocation& a) {
    uint64_t n = 0;
    for (ValueId v = 0; v < f.insts.size(); ++v)
        n += a.loc[v].kind == LocKind::StateRemat && f.insts[v].op != Op::LoadReg;
    return n;
}

}  // namespace

TEST(frontend_main_dol_regions) {
    poyo_test::MainDol dol;
    if (!dol.Load()) return;
    std::string err;
    auto mem = GuestMemory::Create(&err);
    REQUIRE(mem != nullptr);
    dol.PlaceInto(*mem);
    const Bus bus = mem->MakeBus();
    std::vector<uint32_t> entries = dol.Entries(*mem);
    const uint64_t cap = EnvCount("POYO_DOL_MAX_REGIONS", 0);
    if (cap && entries.size() > cap) entries.resize(cap);

    const TargetRegs target = [] {
        TargetRegs t = X64Regs();
        t.spillBytes = abi::kSpillBytes;
        return t;
    }();
    const TargetRegs targetA64 = [] {
        TargetRegs t = A64Regs();
        t.spillBytes = abi::kSpillBytes;
        return t;
    }();
    uint64_t homed = 0, allocFailuresA64 = 0;
    uint64_t instructions = 0, blocks = 0, blocksAfter = 0, insts = 0, fallbacks = 0, allocFailures = 0;
    uint64_t verifyFailures = 0, maxSpill = 0, largest = 0;
    uint64_t byOpcode[frontend::kStatOpcodes] = {};
    double buildMs = 0, passMs = 0, allocMs = 0;
    std::vector<std::string> failures;
    for (uint32_t pc : entries) {
        Function f;
        frontend::RegionStats st;
        const auto t0 = Clock::now();
        if (!frontend::BuildRegion(bus, pc, {}, f, &err, &st)) {
            CHECK_MSG(false, "%08x: %s", pc, err.c_str());
            continue;
        }
        const auto t1 = Clock::now();
        instructions += st.instructions;
        blocks += st.blocks;
        largest = std::max<uint64_t>(largest, st.instructions);
        fallbacks += st.interpFallbacks;
        for (uint32_t i = 0; i < frontend::kStatOpcodes; ++i) byOpcode[i] += st.interpByOpcode[i];
        if (!Verify(f, &err)) {
            ++verifyFailures;
            if (verifyFailures <= 3) CHECK_MSG(false, "%08x: verify after BuildRegion: %s", pc, err.c_str());
            continue;
        }
        const auto t2 = Clock::now();
        RunDefaultPasses(f);
        const auto t3 = Clock::now();
        if (!Verify(f, &err)) {
            ++verifyFailures;
            if (verifyFailures <= 3) CHECK_MSG(false, "%08x: verify after passes: %s", pc, err.c_str());
            continue;
        }
        blocksAfter += f.blocks.size();
        for (const Block& b : f.blocks) insts += b.insts.size();
        Allocation a;
        const auto t4 = Clock::now();
        const bool ok = Allocate(f, target, a, &err);
        const auto t5 = Clock::now();
        buildMs += Ms(t0, t1);
        passMs += Ms(t2, t3);
        allocMs += Ms(t4, t5);
        if (!ok) {
            ++allocFailures;
            char buf[256];
            std::snprintf(buf, sizeof buf, "%08x (%u instructions, %u blocks): %s", pc, st.instructions, st.blocks,
                          err.c_str());
            failures.push_back(buf);
            continue;
        }
        maxSpill = std::max<uint64_t>(maxSpill, a.spillBytesUsed);
        if (!CheckAllocation(f, target, a, &err)) CHECK_MSG(false, "%08x: CheckAllocation: %s", pc, err.c_str());
        const uint64_t homedX64 = CountHomed(f, a);
        homed += homedX64;
        const bool spillHeavy = IsSpillHeavy(pc);
        if (spillHeavy) {
            CHECK_MSG(homedX64 >= 40, "%08x (x64): only %llu values in State homes", pc,
                      static_cast<unsigned long long>(homedX64));
            CHECK(a.spillBytesUsed <= abi::kSpillBytes / 2);
        }
        Allocation a64;
        if (!Allocate(f, targetA64, a64, &err)) {
            ++allocFailuresA64;
            CHECK_MSG(false, "%08x: allocate (AArch64 registers): %s", pc, err.c_str());
        } else if (!CheckAllocation(f, targetA64, a64, &err)) {
            CHECK_MSG(false, "%08x: CheckAllocation (AArch64 registers): %s", pc, err.c_str());
        } else if (spillHeavy) {
            const uint64_t homedA64 = CountHomed(f, a64);
            CHECK_MSG(homedA64 >= 40, "%08x (a64): only %llu values in State homes", pc,
                      static_cast<unsigned long long>(homedA64));
            CHECK(a64.spillBytesUsed <= abi::kSpillBytes / 2);
        }
    }
    const double n = static_cast<double>(entries.size());
    std::fprintf(stderr,
                 "main.dol: %zu regions, %llu instructions (largest %llu), %llu blocks (%llu after passes), "
                 "%llu IR insts after passes\n"
                 "  build %.1f us/region (%.0f ns/instruction), passes %.1f us/region, allocate %.1f us/region\n"
                 "  allocation failures (%u-byte spill area): x64 %llu, a64 %llu; max spill used %llu bytes; "
                 "%llu values in State homes (x64); verify failures: %llu\n"
                 "  Interp fallbacks: %llu (%.3f%% of instructions):",
                 entries.size(), static_cast<unsigned long long>(instructions),
                 static_cast<unsigned long long>(largest), static_cast<unsigned long long>(blocks),
                 static_cast<unsigned long long>(blocksAfter), static_cast<unsigned long long>(insts),
                 1000.0 * buildMs / n, 1e6 * buildMs / static_cast<double>(instructions ? instructions : 1),
                 1000.0 * passMs / n, 1000.0 * allocMs / n, abi::kSpillBytes,
                 static_cast<unsigned long long>(allocFailures), static_cast<unsigned long long>(allocFailuresA64),
                 static_cast<unsigned long long>(maxSpill), static_cast<unsigned long long>(homed),
                 static_cast<unsigned long long>(verifyFailures), static_cast<unsigned long long>(fallbacks),
                 100.0 * static_cast<double>(fallbacks) / static_cast<double>(instructions ? instructions : 1));
    std::vector<std::pair<uint64_t, uint32_t>> ranked;
    for (uint32_t i = 0; i < isa::kOpcodeCount; ++i)
        if (byOpcode[i]) ranked.push_back({byOpcode[i], i});
    std::sort(ranked.rbegin(), ranked.rend());
    for (const auto& r : ranked)
        std::fprintf(stderr, " %s %llu", isa::Mnemonic(static_cast<Opcode>(r.second)),
                     static_cast<unsigned long long>(r.first));
    std::fprintf(stderr, "\n");
    for (size_t i = 0; i < failures.size() && i < 10; ++i)
        std::fprintf(stderr, "  allocation failure: %s\n", failures[i].c_str());
    CHECK_EQ(verifyFailures, 0u);
    // Every region allocates since State homes (regions with many calls carry a phi per modified register through
    // every join: over 100 live 16-byte FPR phis in the worst ones, more than the spill area holds; their own State
    // fields hold them instead).
    CHECK_MSG(allocFailures == 0, "%llu regions failed to allocate (listed above)",
              static_cast<unsigned long long>(allocFailures));
}

// main.dol functions on synthetic inputs (including the 6 spill-heavy regions): r3..r10 point into a random scratch
// area, r1 is a stack, LR returns to an invalid word; each function runs in the reference interpreter and in compiled
// regions (plain and allocated). Calls run compiled too (every region the execution reaches). Functions that do not
// return within the budget are skipped.
// POYO_DOL_DIFF_FUNCTIONS (default 400; 0 = all) functions, spread over the whole executable.
TEST(frontend_main_dol_differential) {
    poyo_test::MainDol dol;
    if (!dol.Load()) return;
    Differ d;
    if (!d.ReadableWindowEnd()) {
        std::fprintf(stderr, "main.dol differential: needs a readable window end (POSIX), skipped\n");
        return;
    }
    for (const loader::DolSection& s : dol.image.sections) {
        d.LoadImage(s.address, dol.file.data() + s.fileOffset, s.size);
        if (s.text) d.ProtectCode(s.address, s.size);
    }
    std::vector<uint32_t> entries;
    {
        std::string err;
        auto mem = GuestMemory::Create(&err);
        REQUIRE(mem != nullptr);
        dol.PlaceInto(*mem);
        entries = dol.Entries(*mem);
    }
    // Exercise the 6 spill-heavy regions with 4 runs each on the already-loaded image.
    Rng rngHeavy(poyo_test::Seed() ^ 0x5B111);
    for (uint32_t pc : kSpillHeavyEntries) {
        for (int run = 0; run < 4; ++run) {
            char name[48];
            std::snprintf(name, sizeof name, "main.dol@%08x run %d", pc, run);
            const Program p = MakeDolProgram(pc, rngHeavy, 200000, name);
            std::string diff;
            CHECK_MSG(d.Run(p, &diff), "%s", diff.c_str());
        }
    }
    const uint64_t want = EnvCount("POYO_DOL_DIFF_FUNCTIONS", 400);
    const size_t n = entries.size();
    const size_t step = want == 0 || want >= n ? 1 : n / want;
    Rng rng(poyo_test::Seed() ^ 0xD01D01);
    uint64_t failures = 0;
    for (size_t i = 0; i < n; i += step) {
        const Program p = MakeDolProgram(entries[i], rng);
        std::string diff;
        if (!d.Run(p, &diff)) {
            CHECK_MSG(false, "%s", diff.c_str());
            if (++failures >= 5) break;
        }
    }
    const DiffStats& st = d.stats();
    std::fprintf(stderr,
                 "main.dol differential: %llu functions, %llu compared, %llu skipped (no return within budget), "
                 "%llu skipped (stored into code), %llu regions (%llu ran plain: allocation failed), %llu reference "
                 "instructions\n",
                 static_cast<unsigned long long>(st.programs), static_cast<unsigned long long>(st.compared),
                 static_cast<unsigned long long>(st.skipped), static_cast<unsigned long long>(st.selfModifying),
                 static_cast<unsigned long long>(st.regions), static_cast<unsigned long long>(st.allocFailures),
                 static_cast<unsigned long long>(st.refInstructions));
    CHECK_EQ(st.allocFailures, 0u);
}
