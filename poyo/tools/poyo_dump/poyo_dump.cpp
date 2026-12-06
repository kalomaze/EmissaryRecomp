// poyo_dump: one region of guest code through the whole pipeline, printed at each stage (debugging and code-quality
// work). Usage:
//   poyo_dump <main.dol> <hex pc> [--raw] [--stats N]
// Loads the DOL's sections into a GuestMemory, builds the region at pc, prints the IR before and after the default
// passes, the allocation summary, and the host code (via objdump when present). --stats N instead compiles the first N
// function entries (bl targets) and prints aggregate host bytes / guest instruction.
#include "backend/backend.h"
#if defined(__x86_64__)
#include "backend/x64/x64_backend.h"
#endif
#include "frontend/frontend.h"
#include "ir/gqr_specialize.h"
#include "ir/passes.h"
#include "ir/pipeline.h"
#include "ir/print.h"
#include "ir/regalloc.h"
#include "mem/guest_memory.h"
#include "poyo/engine.h"
#include "runtime/jit_abi.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace poyo;

namespace {

uint32_t Be32(const std::vector<uint8_t>& d, size_t off) {
    return (uint32_t{d[off]} << 24) | (uint32_t{d[off + 1]} << 16) | (uint32_t{d[off + 2]} << 8) | d[off + 3];
}

uint32_t DummyLookup(State*, uint32_t) noexcept { return 0; }

// --stats: compile time per stage (frontend, passes, allocation, emission) and allocation failures.
struct StageTimes {
    double ns[4] = {};
    uint64_t allocFailures = 0;
};
StageTimes g_times;
double NsSince(std::chrono::steady_clock::time_point& t) {
    const auto now = std::chrono::steady_clock::now();
    const double ns = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - t).count());
    t = now;
    return ns;
}
uint32_t DummyHook(State*, uint32_t) noexcept { return 0; }

// GQR values the regions may assume, as the runtime would after the game set them: POYO_DUMP_GQR="g0,g1,...,g7" (hex;
// unset: only in-region constants specialize).
ir::GqrAssumption GqrFromEnv() {
    ir::GqrAssumption a;
    const char* e = std::getenv("POYO_DUMP_GQR");
    for (uint32_t n = 0; e && *e && n < 8; ++n) {
        char* end = nullptr;
        a.value[n] = static_cast<uint32_t>(std::strtoul(e, &end, 16));
        a.usable |= static_cast<uint8_t>(1u << n);
        e = (end && *end == ',') ? end + 1 : nullptr;
    }
    return a;
}

std::string LocName(const ir::Location& l) {
    char buf[32];
    switch (l.kind) {
        case ir::LocKind::Int: std::snprintf(buf, sizeof buf, "i%u", l.reg); break;
        case ir::LocKind::Vec: std::snprintf(buf, sizeof buf, "v%u", l.reg); break;
        case ir::LocKind::Spill: std::snprintf(buf, sizeof buf, "[spill+%u]", l.slot); break;
        case ir::LocKind::Remat: return "const";
        case ir::LocKind::Scratch: return "scratch";
        case ir::LocKind::StateRemat: std::snprintf(buf, sizeof buf, "[%s]", ir::RegName(static_cast<ir::Reg>(l.slot))); break;
        default: return "-";
    }
    return buf;
}

// The allocation: each placed value's location, then the edge moves.
void PrintAllocation(const ir::Function& f, const ir::Allocation& a) {
    std::printf("==== allocation (spill %u bytes)\n", a.spillBytesUsed);
    for (ir::BlockId b : a.order) {
        std::printf("block%u:", b);
        for (ir::ValueId v : f.blocks[b].insts)
            if (a.loc[v].kind != ir::LocKind::None && a.loc[v].kind != ir::LocKind::Remat)
                std::printf(" v%u=%s", v, LocName(a.loc[v]).c_str());
        std::printf("\n");
    }
    for (const ir::EdgeMoves& e : a.edges) {
        std::printf("edge block%u->block%u:", e.from, e.to);
        for (uint32_t i = 0; i < e.count; ++i) {
            const ir::Move& m = a.moves[e.first + i];
            std::printf(" %s->%s(v%u)", LocName(m.from).c_str(), LocName(m.to).c_str(), m.value);
        }
        std::printf("\n");
    }
}

#if defined(__x86_64__)
uint64_t g_byteStats[backend::kStatCount];
#endif

struct Pipeline {
    std::unique_ptr<backend::Backend> be;
    std::unique_ptr<ExecMemory> exec;
    backend::StubOffsets stubs;

    bool Init() {
#if defined(__x86_64__)
        backend::X64Options xo;
        xo.byteStats = &g_byteStats;
        be = backend::CreateX64Backend(xo);
#else
        be = backend::CreateA64Backend();
#endif
        std::string err;
        exec = ExecMemory::Create(EngineOptions{}.codeBytes, 16ull << 20, &err);
        if (!exec) return std::fprintf(stderr, "exec: %s\n", err.c_str()), false;
        backend::RuntimeSymbols sym;
        sym.lookup = &DummyLookup;
        sym.hook = &DummyHook;
        if (!be->EmitStubs(*exec, sym, stubs, &err)) return std::fprintf(stderr, "stubs: %s\n", err.c_str()), false;
        return true;
    }

    bool Compile(const Bus& bus, uint32_t pc, bool print, uint32_t* guestInsns, uint32_t* hostBytes,
                 uint32_t* coldBytes = nullptr) {
        ir::Function f;
        frontend::RegionOptions opt;
        std::string err;
        auto t = std::chrono::steady_clock::now();
        if (!frontend::BuildRegion(bus, pc, opt, f, &err)) return false;
        g_times.ns[0] += NsSince(t);
        uint32_t insns = 0;
        for (const ir::CodeRange& r : f.code) insns += (r.end - r.start) / 4;
        if (print) std::printf("==== IR (frontend) %08x: %u guest instructions\n%s\n", pc, insns, ir::Print(f).c_str());
        if (print) t = std::chrono::steady_clock::now();
        static const ir::GqrAssumption kGqr = GqrFromEnv();
        auto readWord = [](void* u, uint32_t addr, uint32_t* out) noexcept -> bool {
            const auto* b = static_cast<const Bus*>(u);
            if (!guest::IsRam(addr)) return false;
            uint32_t raw = 0;
            std::memcpy(&raw, b->base + (addr & layout::kWindowMask), 4);
            *out = Bswap32(raw);
            return true;
        };
        ir::PipelineContext pctx;
        pctx.gqr = kGqr;
        pctx.readWord = readWord;
        pctx.readUser = const_cast<Bus*>(&bus);
        ir::RunPipeline(f, pctx);
        g_times.ns[1] += NsSince(t);
        if (print) std::printf("==== IR (passes)\n%s\n", ir::Print(f).c_str());
        ir::Allocation a;
        if (print) t = std::chrono::steady_clock::now();
        const bool allocated = ir::Allocate(f, be->Target(), a, &err);
        g_times.ns[2] += NsSince(t);
        if (!allocated) {
            std::fprintf(stderr, "allocate %08x: %s\n", pc, err.c_str());
            ++g_times.allocFailures;
            return false;
        }
        if (print) PrintAllocation(f, a);
        const uint32_t data = exec->AllocData(1, 1);
        *exec->Data(data) = 1;
        backend::RegionEnv env;
        env.exec = exec.get();
        env.stubs = stubs;
        env.validityData = data;
        backend::CompiledCode cc;
        t = std::chrono::steady_clock::now();
        const bool compiled = be->Compile(f, a, env, cc, &err);
        g_times.ns[3] += NsSince(t);
        if (!compiled) {
            std::fprintf(stderr, "compile %08x: %s\n", pc, err.c_str());
            return false;
        }
        if (print) {
            std::printf("==== host code: %u bytes for %u guest instructions (%.1f bytes/insn), spill %u bytes\n", cc.size,
                        insns, insns ? double(cc.size) / insns : 0.0, a.spillBytesUsed);
            const char* path = "/tmp/poyo_dump.bin";
            if (std::FILE* out = std::fopen(path, "wb")) {
                std::fwrite(exec->Executable(cc.offset), 1, cc.size, out);
                std::fclose(out);
                char cmd[256];
#if defined(__x86_64__)
                std::snprintf(cmd, sizeof cmd, "objdump -D -b binary -mi386:x86-64 -M intel %s | tail -n +8", path);
#else
                std::snprintf(cmd, sizeof cmd, "objdump -D -b binary -maarch64 %s | tail -n +8", path);
#endif
                if (std::system(cmd) != 0) std::printf("(objdump failed)\n");
            }
        }
        *guestInsns = insns;
        *hostBytes = cc.size;
        if (coldBytes) *coldBytes = cc.coldSize;
        return true;
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: poyo_dump <main.dol> <hex pc | --stats N>\n");
        return 2;
    }
    std::vector<uint8_t> file;
    if (std::FILE* in = std::fopen(argv[1], "rb")) {
        uint8_t buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, in)) > 0) file.insert(file.end(), buf, buf + n);
        std::fclose(in);
    }
    if (file.size() < 0x100) return std::fprintf(stderr, "cannot read %s\n", argv[1]), 1;
    std::string err;
    auto mem = GuestMemory::Create(&err);
    if (!mem) return std::fprintf(stderr, "memory: %s\n", err.c_str()), 1;
    std::vector<std::pair<uint32_t, uint32_t>> text;
    for (int i = 0; i < 18; ++i) {
        const uint32_t off = Be32(file, 4 * i), addr = Be32(file, 0x48 + 4 * i), size = Be32(file, 0x90 + 4 * i);
        if (!size || size_t{off} + size > file.size()) continue;
        mem->Write(addr, file.data() + off, size);
        if (i < 7) text.push_back({addr, size});
    }
    const Bus bus = mem->MakeBus();
    Pipeline p;
    if (!p.Init()) return 1;
    if (std::strcmp(argv[2], "--stats") == 0) {
        const uint32_t limit = argc > 3 ? static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 0)) : 1000000;
        std::vector<uint32_t> entries;
        for (auto [addr, size] : text)
            for (uint32_t a = addr; a < addr + size; a += 4) {
                const uint32_t w = BusRead32(bus, a);
                if ((w & 0xFC000003u) != 0x48000001u) continue;
                const uint32_t t = a + static_cast<uint32_t>(static_cast<int32_t>(w << 6) >> 6 & ~3);
                for (auto [ta, ts] : text)
                    if (t >= ta && t < ta + ts) entries.push_back(t);
            }
        std::sort(entries.begin(), entries.end());
        entries.erase(std::unique(entries.begin(), entries.end()), entries.end());
        uint64_t g = 0, h = 0, c = 0, n = 0;
        for (uint32_t pc : entries) {
            if (n >= limit) break;
            uint32_t gi = 0, hb = 0, cb = 0;
            if (p.Compile(bus, pc, false, &gi, &hb, &cb)) g += gi, h += hb, c += cb, ++n;
        }
        std::printf("%" PRIu64 " regions, %" PRIu64 " guest instructions, %" PRIu64 " hot bytes (%.2f bytes/insn), %" PRIu64
                    " cold bytes (%.2f bytes/insn)\n",
                    n, g, h, g ? double(h) / double(g) : 0.0, c, g ? double(c) / double(g) : 0.0);
        const double tries = static_cast<double>(n + g_times.allocFailures);
        const double* ns = g_times.ns;
        std::printf("  allocation failures: %" PRIu64 "\n  compile time per region: frontend %.1f us, passes %.1f us, "
                    "allocate %.1f us, emit %.1f us, total %.1f us\n",
                    g_times.allocFailures, ns[0] / tries / 1e3, ns[1] / tries / 1e3, ns[2] / tries / 1e3,
                    ns[3] / double(n ? n : 1) / 1e3, (ns[0] + ns[1] + ns[2]) / tries / 1e3 + ns[3] / double(n ? n : 1) / 1e3);
#if defined(__x86_64__)
        // Where the bytes go (inline code per IR op, edge moves, cold paths), largest first.
        std::vector<std::pair<uint64_t, std::string>> rank;
        uint64_t cold = 0;
        for (size_t i = 0; i < static_cast<size_t>(ir::Op::Count); ++i) {
            const char* name = ir::OpName(static_cast<ir::Op>(i));
            if (g_byteStats[i]) rank.push_back({g_byteStats[i], name});
            if (const uint64_t c = g_byteStats[backend::kStatColdBase + i]) {
                rank.push_back({c, std::string(name) + " (cold)"});
                cold += c;
            }
        }
        rank.push_back({g_byteStats[backend::kStatEdgeMoves], "(edge moves)"});
        std::printf("  cold paths: %" PRIu64 " bytes (%.2f bytes/insn)\n", cold, g ? double(cold) / double(g) : 0.0);
        std::sort(rank.rbegin(), rank.rend());
        uint64_t accounted = 0;
        for (const auto& r : rank) accounted += r.first;
        for (size_t i = 0; i < rank.size() && i < 60; ++i)
            std::printf("  %-22s %10" PRIu64 " bytes  %5.1f%%  %6.2f bytes/insn\n", rank[i].second.c_str(), rank[i].first,
                        100.0 * double(rank[i].first) / double(accounted ? accounted : 1),
                        g ? double(rank[i].first) / double(g) : 0.0);
#endif
        return 0;
    }
    uint32_t gi = 0, hb = 0;
    return p.Compile(bus, static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 16)), true, &gi, &hb) ? 0 : 1;
}
