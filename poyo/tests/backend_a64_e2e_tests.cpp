// AArch64 backend end to end: real PowerPC programs (the Dolphin oracle's case generator, every instruction family)
// run natively -- BuildRegion -> passes -> Allocate -> Compile, regions found on demand through the dispatch table,
// guest calls on the host return stack, Op::Interp through the real reference interpreter -- against the reference
// interpreter. State and the programs' memory must be identical. Built a second time with POYO_E2E_X64 for the x86-64
// backend (poyo_backend_x64_dol_tests: the same programs and main.dol functions, natively on x86-64).
#include "dol_test_util.h"
#include "frontend_test_util.h"
#include "harness.h"

#if defined(POYO_E2E_X64)
#include "backend/x64/x64_backend.h"
#else
#include "backend/a64/a64_backend.h"
#endif
#include "backend/backend.h"
#include "case_gen.h"
#include "frontend/frontend.h"
#include "interp/interp.h"
#include "ir/gqr_specialize.h"
#include "ir/passes.h"
#include "ir/print.h"
#include "ir/regalloc.h"
#include "ir/verify.h"
#include "isa/fpenv.h"
#include "mem/exec_memory.h"
#include "mem/guest_memory.h"
#include "runtime/jit_abi.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <vector>

using namespace poyo;
using namespace fe_test;

namespace {

struct E2eEngine {
    std::unique_ptr<GuestMemory> ref, mem;
    std::unique_ptr<ExecMemory> exec;
    std::unique_ptr<backend::Backend> be;
    backend::StubOffsets stubs;
    uint32_t validity = 0;
    Bus refBus, bus;
    const Program* program = nullptr;
    std::vector<uint32_t> compiled;  // pcs with a dispatch entry
    std::vector<ir::CodeRange> codePages;  // ranges given kPolicyCode
    std::vector<ir::CodeRange> protect;    // always kPolicyCode (main.dol's text: a store there makes a run "self-modifying")
    std::string error;
    bool codeWritten = false;
    uint64_t regions = 0, interps = 0, smaller = 0;
    // GQR specialization as the runtime does it (ir/gqr_specialize.h), with fixed assumptions instead of the
    // runtime's tracking: a run whose compiled code writes a GQR value the table flags is not comparable (skipped).
    ir::GqrAssumption assume;
    bool gqrWritten = false;
    uint64_t specialized = 0;
};
E2eEngine* e = nullptr;

void GqrWritten(State*, uint32_t) noexcept { e->gqrWritten = true; }

void DropCode();

// The assumptions compiled code may make from now on (the GQR table follows; cached code is dropped on a change).
void Assume(uint8_t usable, const uint32_t* values) {
    bool same = e->assume.usable == usable;
    for (uint32_t n = 0; n < 8; ++n) same &= !((usable >> n) & 1u) || e->assume.value[n] == values[n];
    if (same) return;
    DropCode();
    e->assume.usable = usable;
    auto* t = reinterpret_cast<uint32_t*>(e->exec->Data(e->stubs.gqrTable));
    for (uint32_t n = 0; n < 8; ++n) {
        e->assume.value[n] = (usable >> n) & 1u ? values[n] : 0u;
        t[2 * n] = e->assume.value[n];
        t[2 * n + 1] = (usable >> n) & 1u ? 0xFFFFFFFFu : 0u;
    }
}

uint64_t Timebase(void*) noexcept { return 0x00000123456789ABull; }

void SlowStore(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
    if (user == e->mem.get() && e->mem->AnyPolicy(address, size, layout::kPolicyCode)) e->codeWritten = true;
    GuestMemory::SlowStoreRaw(user, address, bytes, size);
}

uint32_t Lookup(State* s, uint32_t pc) noexcept {
    ir::Function f;
    ir::Allocation a;
    std::string err;
    // As the runtime does: a region whose allocation does not fit the spill area is rebuilt smaller.
    frontend::RegionOptions o = e->program->options;
    for (int attempt = 0;; ++attempt) {
        if (!frontend::BuildRegion(e->bus, pc, o, f, &err) || !ir::Verify(f, &err)) {
            e->error = "BuildRegion: " + err;
            s->pc = pc;
            return e->stubs.exitStub;
        }
        ir::RunDefaultPasses(f);
        if (ir::SpecializeGqr(f, e->assume) && f.gqrMask) ++e->specialized;
        if (!ir::Verify(f, &err)) {
            e->error = "passes: " + err;
            s->pc = pc;
            return e->stubs.exitStub;
        }
        if (ir::Allocate(f, e->be->Target(), a, &err)) break;
        if (attempt > 12 || (o.maxInstructions <= 1 && o.maxBlocks <= 2)) {
            e->error = "allocate: " + err;
            s->pc = pc;
            return e->stubs.exitStub;
        }
        o.maxInstructions = std::max<uint32_t>(1, o.maxInstructions / 2);
        o.maxBlocks = std::max<uint32_t>(2, o.maxBlocks / 2);
        ++e->smaller;
    }
    for (ir::ValueId v = 0; v < f.insts.size(); ++v)
        if (f.insts[v].op == ir::Op::Interp) ++e->interps;
    backend::RegionEnv env;
    env.exec = e->exec.get();
    env.stubs = e->stubs;
    env.validityData = e->validity;
    backend::CompiledCode code;
    if (!e->be->Compile(f, a, env, code, &err)) {
        e->error = "compile: " + err + "\n" + ir::Print(f);
        s->pc = pc;
        return e->stubs.exitStub;
    }
    ++e->regions;
    // The dispatch table is writable only over the banks' window ranges (guest_memory.h).
    const uint32_t c = pc & layout::kWindowMask;
    const auto in = [c](const layout::Bank& b) { return c - b.windowOffset < b.viewBytes; };
    if (in(layout::kMem1) || in(layout::kMem2) || in(layout::kLockedCache)) {
        PublishOffset(e->mem->DispatchEntry(pc), code.offset);
        e->compiled.push_back(pc);
    }
    for (const ir::CodeRange& c : f.code) {
        e->mem->SetPolicy(c.start, c.end - c.start, layout::kPolicyCode);
        e->codePages.push_back(c);
    }
    return code.offset;
}

uint32_t Hook(State*, uint32_t) noexcept { return 1; }

E2eEngine& Get() {
    if (e) return *e;
    e = new E2eEngine();
    std::string err;
    e->ref = GuestMemory::Create(&err);
    e->mem = GuestMemory::Create(&err);
    e->exec = ExecMemory::Create(64u << 20, 1u << 20, &err);
    if (!e->ref || !e->mem || !e->exec) Fatal("e2e setup: %s", err.c_str());
#if defined(POYO_E2E_X64)
    e->be = backend::CreateX64Backend();
#else
    a64::A64Options opt;  // debugging knob: POYO_A64_E2E_FAR=1
    opt.farBranches = EnvCount("POYO_A64_E2E_FAR", 0) != 0;
    e->be = a64::CreateA64Backend(opt);
#endif
    backend::RuntimeSymbols sym;
    sym.lookup = &Lookup;
    sym.hook = &Hook;
    sym.gqrWrite = &GqrWritten;
    if (!e->be->EmitStubs(*e->exec, sym, e->stubs, &err)) Fatal("EmitStubs: %s", err.c_str());
    e->validity = e->exec->AllocData(1, 1);
    *e->exec->Data(e->validity) = 1;
    for (auto [m, bus] : {std::pair{e->ref.get(), &e->refBus}, std::pair{e->mem.get(), &e->bus}}) {
        *bus = m->MakeBus();
        bus->slowStore = &SlowStore;
        bus->timebase = &Timebase;
    }
    PublishOffset(e->mem->DispatchEntry(abi::kSentinelPc), e->stubs.sentinelStub);
    return *e;
}

void Setup(GuestMemory& m, const Program& p) {
    if (p.dataWindows) {
        std::vector<uint8_t> zero(kDataSize, 0);
        m.Write(kData1, zero.data(), kDataSize);
        m.Write(kData2, zero.data(), kDataSize);
    }
    for (const MemBlock& b : p.mem) m.Write(b.address, b.bytes.data(), static_cast<uint32_t>(b.bytes.size()));
    for (const auto& [a, word] : p.words) {
        const uint32_t be = Bswap32(word);
        m.Write(a, &be, 4);
    }
    const uint32_t zw = 0;
    m.Write(p.end, &zw, 4);
}

__attribute__((no_sanitize("function"))) uint32_t EnterNative(State& s, uint32_t pc) {
    s.scratch[abi::kSlotBus] = reinterpret_cast<uint64_t>(&e->bus);
    int local = 0;
    s.scratch[abi::kSlotStackLimit] = reinterpret_cast<uintptr_t>(&local) - (256u << 10);
    const uint32_t off = Lookup(&s, pc);
    if (!e->error.empty()) return ~0u;
    const auto fn = reinterpret_cast<uint32_t (*)(State*, uint8_t*, uint32_t)>(
        reinterpret_cast<uintptr_t>(e->exec->Executable(e->stubs.trampoline)));
    isa::FpEnvScope env(s.fpscr);
    return fn(&s, e->mem->base(), off);
}

// Runs one program both ways. Returns false with a description on a difference; *skipped when not comparable.
void DropCode() {
    for (uint32_t pc : e->compiled) PublishOffset(e->mem->DispatchEntry(pc), 0);
    e->compiled.clear();
    for (const ir::CodeRange& c : e->codePages) e->mem->ClearPolicy(c.start, c.end - c.start, layout::kPolicyCode);
    e->codePages.clear();
    for (const ir::CodeRange& c : e->protect) e->mem->SetPolicy(c.start, c.end - c.start, layout::kPolicyCode);
    e->exec->Reset(e->stubs.end);
}

// keepCode: the program runs over code compiled for earlier programs (the same image).
bool RunProgram(const Program& p, std::string* diff, bool* skipped, bool keepCode = false) {
    E2eEngine& en = Get();
    *skipped = false;
    en.program = &p;
    en.error.clear();
    en.codeWritten = false;
    en.gqrWritten = false;
    if (!keepCode || en.exec->codeUsed() > (EnvCount("POYO_A64_E2E_ARENA_MB", 48) << 20)) DropCode();
    Setup(*en.ref, p);
    Setup(*en.mem, p);

    State rs = p.init, ns = p.init;
    rs.pc = ns.pc = p.entry;
    ir::ExitReason refReason;
    {
        isa::FpEnvScope env(rs.fpscr);
        refReason = interp::Run(rs, en.refBus, p.end, p.maxInstructions);
    }
    if (refReason == ir::ExitReason::None && rs.pc != p.end) {
        *skipped = true;  // the reference did not finish
        return true;
    }
    const uint32_t status = EnterNative(ns, p.entry);
    if (en.codeWritten || en.gqrWritten) {
        *skipped = true;
        return true;
    }
    if (!en.error.empty()) {
        *diff = en.error;
        return false;
    }
    char buf[192];
    if (status == abi::kStatusReturned && (rs.pc & layout::kWindowMask) == (abi::kSentinelPc & layout::kWindowMask)) {
        *skipped = true;  // the guest jumped to the sentinel pc: the end of a call for the engine, not comparable
        return true;
    }
    const bool refEnd = refReason == ir::ExitReason::None;
    const ir::ExitReason natReason = static_cast<ir::ExitReason>(ns.scratch[abi::kSlotExitReason] & 0xFF);
    const bool natEnd = status == abi::kStatusHostExit && natReason == ir::ExitReason::Invalid && ns.pc == p.end;
    if (refEnd != natEnd || (!refEnd && (status != abi::kStatusHostExit || natReason != refReason))) {
        std::snprintf(buf, sizeof buf, "exit: reference reason %d pc %08x, native status %u reason %d pc %08x",
                      static_cast<int>(refReason), rs.pc, status, static_cast<int>(natReason), ns.pc);
        *diff = buf;
        return false;
    }
    if (!SameState(rs, ns, diff)) return false;
    std::vector<std::pair<uint32_t, uint32_t>> ranges = p.compare;
    if (p.dataWindows) {
        ranges.push_back({kData1, kDataSize});
        ranges.push_back({kData2, kDataSize});
    }
    std::vector<uint8_t> x, y;
    for (const auto& r : ranges) {
        x.resize(r.second);
        y.resize(r.second);
        en.ref->Read(r.first, x.data(), r.second);
        en.mem->Read(r.first, y.data(), r.second);
        if (x != y) {
            uint32_t i = 0;
            while (x[i] == y[i]) ++i;
            std::snprintf(buf, sizeof buf, "memory %08x: reference %02x vs native %02x", r.first + i, x[i], y[i]);
            *diff = buf;
            return false;
        }
    }
    return true;
}

void RunFamilies(uint64_t seed, uint32_t count, bool smallCaps) {
    uint64_t failures = 0, programs = 0, compared = 0, skipped = 0;
    const uint64_t regions0 = Get().regions;
    static const uint32_t kNoValues[8] = {};
    Assume(0, kNoValues);  // the cases' GQRs vary: only in-region constants specialize
    for (oracle::gen::Family fam : oracle::gen::AllFamilies()) {
        oracle::gen::GenOptions o;
        o.seed = seed + static_cast<uint64_t>(fam) * 1000003u;
        o.count = count;
        const std::vector<oracle::Case> cases = oracle::gen::Generate(fam, o);
        uint32_t i = 0, famCompared = 0;
        for (const oracle::Case& c : cases) {
            Program p = FromCase(c);
            if (smallCaps) {
                p.options.maxInstructions = 1 + (i % 5);
                p.options.maxBlocks = 1 + (i % 3);
                p.options.followWindow = (i & 1) ? 0 : 0x10000;
            }
            ++i;
            ++programs;
            std::string diff;
            bool skip = false;
            if (!RunProgram(p, &diff, &skip)) {
                ++failures;
                CHECK_MSG(false, "%s case %u (%s): %s", oracle::gen::FamilyName(fam), c.id, c.name.c_str(), diff.c_str());
                if (failures > 20) return;
            }
            if (skip)
                ++skipped;
            else {
                ++compared;
                ++famCompared;
            }
        }
        std::printf("  %-12s %5zu cases, %5u compared\n", oracle::gen::FamilyName(fam), cases.size(), famCompared);
    }
    std::printf("  %" PRIu64 " programs, %" PRIu64 " compared, %" PRIu64 " skipped, %" PRIu64 " regions compiled\n",
                programs, compared, skipped, Get().regions - regions0);
}

}  // namespace

TEST(A64EndToEndFamilies) {
    RunFamilies(poyo_test::Seed(), static_cast<uint32_t>(EnvCount("POYO_A64_E2E_CASES", 300)), false);
}

TEST(A64EndToEndSmallRegions) {
    RunFamilies(poyo_test::Seed() ^ 0x5555, static_cast<uint32_t>(EnvCount("POYO_A64_E2E_CASES", 300) / 3 + 1), true);
}

// ---------------------------------------------------------------------------------------------------------------
// Brawl's main.dol (read from Disc/ at run time, skipped without it): functions run natively on synthetic inputs.

TEST(A64EndToEndMainDol) {
    poyo_test::MainDol dol;
    if (!dol.Load()) return;
    E2eEngine& en = Get();
    DropCode();
    for (GuestMemory* m : {en.ref.get(), en.mem.get()}) {
        // A multi-byte access to the window's last bytes reads zeros instead of faulting (synthetic inputs).
        REQUIRE(mprotect(m->base() + layout::kWindowSize, layout::kGuardSize, PROT_READ) == 0);
        m->Fill(0x80000000u, 0, layout::kMem1.size);
        m->Fill(0x90000000u, 0, layout::kMem2.size);
        m->Fill(0xA0000000u, 0, layout::kLockedCache.size);
        dol.PlaceInto(*m);
        std::memset(m->DirtyMap(), 0, layout::kDirtySize - 64 * 1024);
    }
    // A store into the text (synthetic inputs make some) would let later programs run regions compiled from modified
    // code after the image is restored: such runs are skipped and the code cache dropped.
    for (const loader::DolSection& s : dol.image.sections)
        if (s.text) en.protect.push_back(ir::CodeRange{s.address, s.address + s.size});
    DropCode();
    std::vector<uint8_t> pristine(layout::kMem1.size);
    en.ref->Read(0x80000000u, pristine.data(), layout::kMem1.size);
    const std::vector<uint32_t> entries = dol.Entries(*en.ref);

    const uint64_t want = EnvCount("POYO_A64_DOL_FUNCTIONS", 400);
    const size_t n = entries.size();
    const size_t step = want == 0 || want >= n ? 1 : n / want;
    fe_test::Rng rng(poyo_test::Seed() ^ 0xD01D01);
    uint64_t failures = 0, programs = 0, compared = 0, skipped = 0;
    const uint64_t regions0 = en.regions;
    // GQRs as a game sets them (u8 / u16 / s8 / s16 halves, two scaled): every function runs with these and the
    // compiled code assumes them, as the runtime would after the game's init.
    static const uint32_t kGameGqr[8] = {0, 0, 0x00040004u, 0x00050005u, 0x00060006u, 0x00070007u, 0x0E070E07u,
                                         0x08060806u};
    Assume(EnvCount("POYO_E2E_GQR_ASSUME", 1) ? 0xFF : 0, kGameGqr);  // debugging: 0 = constants only
    const uint64_t specialized0 = en.specialized;
    for (size_t i = 0; i < n; i += step) {
        Program p = MakeDolProgram(entries[i], rng);
        for (int g = 0; g < 8; ++g) p.init.gqr[g] = kGameGqr[g];
        ++programs;
        std::string diff;
        bool skip = false;
        const bool same = RunProgram(p, &diff, &skip, true);
        if (!same) {
            CHECK_MSG(false, "%s: %s", p.name.c_str(), diff.c_str());
            if (++failures >= 5) break;
        }
        if (skip) ++skipped;
        else ++compared;
        poyo_test::RestoreDolImage(*en.ref, pristine);
        poyo_test::RestoreDolImage(*en.mem, pristine);
        if (en.codeWritten) DropCode();  // regions may have been compiled from the modified code
    }
    std::printf("  main.dol: %" PRIu64 " functions, %" PRIu64 " compared, %" PRIu64 " skipped, %" PRIu64
                " regions compiled (%" PRIu64 " rebuilt smaller to fit the spill area so far), %" PRIu64
                " Interp fallbacks compiled so far\n",
                programs, compared, skipped, en.regions - regions0, en.smaller, en.interps);
    std::printf("  main.dol: %" PRIu64 " regions specialized on assumed GQR values\n", en.specialized - specialized0);
    static const uint32_t kNoValues[8] = {};
    Assume(0, kNoValues);
    DropCode();
    for (const ir::CodeRange& c : en.protect) en.mem->ClearPolicy(c.start, c.end - c.start, layout::kPolicyCode);
    en.protect.clear();
}
