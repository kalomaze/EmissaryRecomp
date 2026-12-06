// Precompile and DiscoverRegion on Brawl's main.dol (read from Disc/ at run time, skipped without it).
//   - DiscoverRegion == BuildRegion (hash, ranges, words) for every function entry, default and shrunk options;
//   - execution round trip: functions on synthetic inputs under the reference interpreter and an engine running
//     precompiled code: same state and memory.
// POYO_CACHE_DOL_FUNCTIONS (default 300) caps the executed functions.
#include "dol_test_util.h"
#include "runtime_test_util.h"

#include "base/hash.h"
#include "frontend/frontend.h"
#include "interp/interp.h"
#include "isa/fpenv.h"
#include "mem/layout.h"
#include "runtime/portable.h"

#include <cinttypes>
#include <cstring>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

using namespace rt_test;
using namespace poyo;
using poyo_test::EnvU64;
using poyo_test::MainDol;
using poyo_test::RestoreDolImage;

namespace {

std::vector<uint32_t> Sample(const std::vector<uint32_t>& all, uint64_t want) {
    if (want == 0 || want >= all.size()) return all;
    std::vector<uint32_t> out;
    const double step = static_cast<double>(all.size()) / static_cast<double>(want);
    for (uint64_t i = 0; i < want; ++i) out.push_back(all[static_cast<size_t>(static_cast<double>(i) * step)]);
    return out;
}

}  // namespace

TEST(RuntimeCacheDol_DiscoverRegionEqualsBuildRegion) {
    MainDol dol;
    if (!dol.Load()) return;
    std::string error;
    auto mem = GuestMemory::Create(&error);
    REQUIRE(mem != nullptr);
    dol.PlaceInto(*mem);
    const Bus bus = mem->MakeBus();
    const std::vector<uint32_t> entries = dol.Entries(*mem);
    uint64_t mismatches = 0;
    frontend::RegionOptions shrunk;
    shrunk.maxInstructions = 300;
    shrunk.maxBlocks = 24;
    shrunk.followWindow = 0x800;
    for (size_t i = 0; i < entries.size(); ++i) {
        const uint32_t pc = entries[i];
        for (int variant = 0; variant < (i % 7 == 0 ? 2 : 1); ++variant) {
            const frontend::RegionOptions opt = variant ? shrunk : frontend::RegionOptions{};
            frontend::RegionShape shape;
            ir::Function f;
            REQUIRE(frontend::DiscoverRegion(bus, pc, opt, shape));
            REQUIRE(frontend::BuildRegion(bus, pc, opt, f));
            rt::RegionRecord rec;
            rec.entryPc = pc;
            rec.code = shape.code;
            const rt::Hash128 h = rt::HashHostWords128(shape.words);
            rec.codeHash = h.h1;
            rec.codeHash2 = h.h2;
            const bool match = rt::RecordMatches(bus, rec);
            bool same = shape.code.size() == f.code.size() && match;
            for (size_t k = 0; same && k < f.code.size(); ++k)
                same = shape.code[k].start == f.code[k].start && shape.code[k].end == f.code[k].end;
            if (!same && ++mismatches <= 5) CHECK_MSG(false, "%08x (variant %d): DiscoverRegion != BuildRegion", pc, variant);
        }
    }
    CHECK_EQ(mismatches, 0u);
}

namespace {

constexpr uint32_t kScratch = 0x81000000u, kScratchSize = 0x20000u, kStack = 0x81200000u;

void InvalidateRestored(void* user, uint32_t addr, uint32_t size) {
    static_cast<Engine*>(user)->InvalidateRange(addr, size);
}

bool Prepare(GuestMemory& m, const MainDol& dol, Engine* engine) {
#if defined(_WIN32)
    (void)m;
    (void)dol;
    (void)engine;
    return false;
#else
    // A multi-byte access to the window's last bytes reads zeros instead of faulting (synthetic inputs).
    if (mprotect(m.base() + layout::kWindowSize, layout::kGuardSize, PROT_READ) != 0) return false;
    m.Fill(0x80000000u, 0, layout::kMem1.size);
    m.Fill(0x90000000u, 0, layout::kMem2.size);
    m.Fill(0xA0000000u, 0, layout::kLockedCache.size);
    dol.PlaceInto(m);
    if (engine) engine->InvalidateRange(0x80000000u, layout::kMem1.size);
    std::memset(m.DirtyMap(), 0, layout::kDirtySize - 64 * 1024);
    return true;
#endif
}

State Inputs(uint32_t pc, uint64_t seed) {
    poyo_test::Rng rng(seed ^ (uint64_t{pc} * 0x9E3779B97F4A7C15ull));
    State s{};
    for (uint32_t r = 0; r < 32; ++r)
        s.gpr[r] = (rng.Next() & 1) ? kScratch + 4 * static_cast<uint32_t>(rng.Next() % (kScratchSize / 8))
                                    : static_cast<uint32_t>(rng.Next() % 0x100);
    for (uint32_t r = 0; r < 32; ++r) {
        const double v = static_cast<double>(static_cast<int64_t>(rng.Next() % 2001) - 1000) / 8.0;
        uint64_t bits;
        std::memcpy(&bits, &v, 8);
        s.fpr[r].ps0 = s.fpr[r].ps1 = bits;
    }
    s.gpr[1] = kStack;
    s.ctr = static_cast<uint32_t>(rng.Next() % 16);
    return s;
}

void FillScratch(GuestMemory& m, Engine* engine, uint32_t pc) {
    std::vector<uint8_t> bytes(kScratchSize);
    uint64_t x = 0xC0FFEEull ^ pc;
    for (uint32_t k = 0; k < kScratchSize; k += 4) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        const uint32_t v = (x >> 60) < 5 ? kScratch + 4 * static_cast<uint32_t>((x >> 20) % (kScratchSize / 8))
                                         : static_cast<uint32_t>((x >> 33) % 64);
        for (int j = 0; j < 4; ++j) bytes[k + j] = static_cast<uint8_t>(v >> (24 - 8 * j));
    }
    m.Write(kScratch, bytes.data(), kScratchSize);
    if (engine) engine->InvalidateRange(kScratch, kScratchSize);
}

uint64_t MemHash(const GuestMemory& m) {
    std::vector<uint8_t> a(kScratchSize + 0x4100);
    m.Read(kScratch, a.data(), kScratchSize);
    m.Read(kStack - 0x4000, a.data() + kScratchSize, 0x4100);
    return Hash64(a.data(), a.size());
}

}  // namespace

TEST(RuntimeCacheDol_PrecompileRoundTrip) {
    MainDol dol;
    if (!dol.Load()) return;
    if (!Machine::Create(Mode::Native)->native) return;
    std::string error;
    auto ref = GuestMemory::Create(&error);
    if (!Prepare(*ref, dol, nullptr)) {
        std::fprintf(stderr, "  (no readable guard on this host: execution round trip skipped)\n");
        return;
    }
    std::vector<uint8_t> pristineMem1(layout::kMem1.size);
    ref->Read(0x80000000u, pristineMem1.data(), layout::kMem1.size);
    const Bus refBus = ref->MakeBus();
    const std::vector<uint32_t> all = dol.Entries(*ref);
    const std::vector<uint32_t> fns = Sample(all, EnvU64("POYO_CACHE_DOL_FUNCTIONS", 300));

    // Precompile all sampled main.dol entries on worker threads, then execute each from staged records and verify
    // bit-exact state and memory parity against the interpreter.
    auto eng = Engine::Create(PrecompileOptions(2), &error);
    REQUIRE(eng != nullptr);
    REQUIRE(Prepare(eng->memory(), dol, eng.get()));
    eng->Precompile(fns.data(), fns.size());
    eng->WaitForPrecompile();
    const CompileStats preStats = eng->GetCompileStats();
    CHECK(preStats.precompiled > 0);
    CHECK_EQ(preStats.compiled + preStats.precompileSkipped, fns.size());

    uint64_t compared = 0, skipped = 0, failures = 0;
    for (size_t i = 0; i < fns.size(); ++i) {
        const uint32_t pc = fns[i];
        FillScratch(*ref, nullptr, pc);
        State rs = Inputs(pc, poyo_test::Seed());
        rs.lr = kSentinel;
        rs.pc = pc;
        ir::ExitReason reason;
        {
            isa::FpEnvScope fp(rs.fpscr);
            reason = interp::Run(rs, refBus, kSentinel, 20000);
        }
        const bool finished = reason != ir::ExitReason::None || rs.pc == kSentinel;
        const uint64_t refHash = MemHash(*ref);
        RestoreDolImage(*ref, pristineMem1);
        if (!finished) {
            ++skipped;
            continue;
        }
        FillScratch(eng->memory(), eng.get(), pc);
        State cs = Inputs(pc, poyo_test::Seed());
        const RunResult r = eng->Call(cs, pc);
        const uint64_t memHash = MemHash(eng->memory());
        RestoreDolImage(eng->memory(), pristineMem1, &InvalidateRestored, eng.get());
        std::string diff;
        rs.lr = cs.lr;  // the reference ran with LR = sentinel too; Call restores nothing else
        if (r.kind != KindOf(reason) || !SameState(rs, cs, &diff) || refHash != memHash) {
            CHECK_MSG(false, "%08x: precompiled engine != interpreter: %s", pc, diff.c_str());
            if (++failures >= 5) break;
        }
        ++compared;
    }
    const CompileStats afterStats = eng->GetCompileStats();
    std::fprintf(stderr,
                 "  main.dol precompile round trip: %" PRIu64 " functions compared (%" PRIu64 " skipped: no return "
                 "within 20k instructions); %" PRIu64 " precompiled, %" PRIu64 " total compiled\n",
                 compared, skipped, preStats.precompiled, afterStats.compiled);
    CHECK(compared > 0);
}
