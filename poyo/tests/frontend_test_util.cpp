#include "frontend_test_util.h"

#ifndef POYO_DISC_DIR
#define POYO_DISC_DIR ""
#endif
#include "dol_test_util.h"

#include "interp/interp.h"
#include "ir/ir_interp.h"
#include "ir/passes.h"
#include "ir/print.h"
#include "ir/verify.h"
#include "isa/cr.h"
#include "isa/fpenv.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace fe_test {

using namespace poyo;
using namespace poyo::ir;

Program FromCase(const oracle::Case& c) {
    Program p;
    p.name = c.name;
    p.entry = c.start;
    p.end = c.EndPc();
    p.maxInstructions = c.MaxInstructions();
    for (size_t i = 0; i < c.code.size(); ++i) p.words.push_back({c.start + 4 * static_cast<uint32_t>(i), c.code[i]});
    for (const oracle::MemInit& m : c.memInit) p.mem.push_back({m.address, m.bytes});
    for (const oracle::MemRange& r : c.memRead) p.compare.push_back({r.address, r.length});
    State& s = p.init;
    std::memset(&s, 0, sizeof s);
    const oracle::RegState& in = c.init;
    for (int i = 0; i < 32; ++i) s.gpr[i] = in.gpr[i];
    isa::CrvUnpack(in.cr, s.cr);
    s.lr = in.lr;
    s.ctr = in.ctr;
    SetXer(s, in.xer);
    s.fpscr = in.fpscr;
    s.msr = in.msr;
    for (int i = 0; i < 8; ++i) s.gqr[i] = in.gqr[i];
    for (int i = 0; i < 32; ++i) {
        s.fpr[i].ps0 = in.fpr[i][0];
        s.fpr[i].ps1 = in.fpr[i][1];
    }
    // Wii BS2 values.
    s.spr[spr::kHid0] = 0x0011c664;
    s.spr[spr::kHid2] = 0xe0000000;
    s.spr[spr::kHid4] = 0x83900000;
    s.spr[spr::kPvr] = 0x00087102;
    return p;
}

Program MakeDolProgram(uint32_t pc, Rng& rng, uint64_t maxInstructions, const char* name) {
    constexpr uint32_t kScratch = 0x81000000u, kScratchSize = 0x20000u, kStack = 0x81200000u, kEndPc = 0x817FFFF0u;
    Program p;
    if (name) {
        p.name = name;
    } else {
        char buf[32];
        std::snprintf(buf, sizeof buf, "main.dol@%08x", pc);
        p.name = buf;
    }
    p.entry = pc;
    p.end = kEndPc;
    p.dataWindows = false;
    p.maxInstructions = maxInstructions;
    RandomState(p.init, rng);
    // Pointers into the scratch area or small integers: random 32-bit values would make some functions access
    // the last bytes of the guest window, where a multi-byte access runs into the guard page.
    for (uint32_t r = 0; r < 32; ++r)
        p.init.gpr[r] = rng.Chance(50) ? kScratch + 4 * rng.Below(kScratchSize / 8) : rng.Below(0x100);
    p.init.gpr[1] = kStack;
    p.init.lr = kEndPc;
    p.init.ctr = rng.Below(16);
    MemBlock scratch{kScratch, std::vector<uint8_t>(kScratchSize)};
    for (uint32_t k = 0; k < kScratchSize; k += 4) {  // small integers and pointers back into the scratch area
        const uint32_t v = rng.Chance(30) ? kScratch + 4 * rng.Below(kScratchSize / 8) : rng.Below(64);
        for (int j = 0; j < 4; ++j) scratch.bytes[k + j] = static_cast<uint8_t>(v >> (24 - 8 * j));
    }
    p.mem.push_back(std::move(scratch));
    p.compare.push_back({kStack - 0x4000, 0x4100});
    p.compare.push_back({kScratch, kScratchSize});
    return p;
}

Differ::Differ() {
    std::string err;
    ref_ = GuestMemory::Create(&err);
    eng_ = GuestMemory::Create(&err);
    if (!ref_ || !eng_) Fatal("frontend tests: GuestMemory::Create failed: %s", err.c_str());
    refBus_ = ref_->MakeBus();
    engBus_ = eng_->MakeBus();
    targets_[0] = X64Regs();
    targets_[1] = A64Regs();
}

namespace {
std::vector<std::pair<uint32_t, uint32_t>> Ranges(const Program& p) {
    std::vector<std::pair<uint32_t, uint32_t>> r = {{p.end, 4}};
    if (p.dataWindows) {
        r.push_back({kData1, kDataSize});
        r.push_back({kData2, kDataSize});
    }
    std::vector<uint32_t> addrs;
    for (const auto& w : p.words) addrs.push_back(w.first);
    std::sort(addrs.begin(), addrs.end());
    for (size_t i = 0; i < addrs.size();) {
        const uint32_t start = addrs[i];
        uint32_t last = start;
        while (i < addrs.size() && addrs[i] - last <= 64) last = addrs[i++];
        r.push_back({start, last + 4 - start});
    }
    for (const MemBlock& m : p.mem) r.push_back({m.address, static_cast<uint32_t>(m.bytes.size())});
    for (const auto& c : p.compare) r.push_back(c);
    return r;
}
}  // namespace

void Differ::LoadImage(uint32_t address, const uint8_t* bytes, uint32_t size) {
    ref_->Write(address, bytes, size);
    eng_->Write(address, bytes, size);
    pristine_.resize(layout::kMem1.size);
    ref_->Read(0x80000000u, pristine_.data(), layout::kMem1.size);
}

bool Differ::ReadableWindowEnd() {
#if defined(_WIN32)
    return false;
#else
    for (GuestMemory* m : {ref_.get(), eng_.get()})
        if (mprotect(m->base() + layout::kWindowSize, layout::kGuardSize, PROT_READ) != 0) return false;
    return true;
#endif
}

void Differ::ProtectCode(uint32_t address, uint32_t size) {
    eng_->SetPolicy(address, size, layout::kPolicyCode);
    engBus_.slowStore = &Differ::SlowStore;
    engBus_.user = this;
}

void Differ::SlowStore(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
    Differ* d = static_cast<Differ*>(user);
    if (d->eng_->AnyPolicy(address, size, layout::kPolicyCode)) d->codeWritten_ = true;
    GuestMemory::SlowStoreRaw(d->eng_.get(), address, bytes, size);
}

void Differ::RestoreImage(GuestMemory& m) {
    if (!pristine_.empty()) poyo_test::RestoreDolImage(m, pristine_);
}

void Differ::Setup(GuestMemory& m, const Program& p) {
    RestoreImage(m);
    for (const auto& r : lastRanges_) m.Fill(r.first, 0, r.second);
    for (const auto& r : Ranges(p)) m.Fill(r.first, 0, r.second);
    for (const MemBlock& b : p.mem) m.Write(b.address, b.bytes.data(), static_cast<uint32_t>(b.bytes.size()));
    for (const auto& w : p.words) {
        const uint32_t be = Bswap32(w.second);
        m.Write(w.first, &be, 4);
    }
    const uint32_t zero = 0;
    m.Write(p.end, &zero, 4);
}

const Differ::Compiled* Differ::Compile(const Program& p, uint32_t pc, std::string* err) {
    auto it = cache_.find(pc);
    if (it != cache_.end()) return it->second.get();
    auto c = std::make_unique<Compiled>();
    frontend::RegionStats st;
    std::string e;
    if (!frontend::BuildRegion(engBus_, pc, p.options, c->f, &e, &st)) {
        *err = "BuildRegion: " + e;
        return nullptr;
    }
    ++stats_.regions;
    stats_.interpFallbacks += st.interpFallbacks;
    if (!Verify(c->f, &e)) {
        *err = "Verify after BuildRegion: " + e + "\n" + Print(c->f);
        return nullptr;
    }
    RunDefaultPasses(c->f);
    if (!Verify(c->f, &e)) {
        *err = "Verify after passes: " + e + "\n" + Print(c->f);
        return nullptr;
    }
    if (allocatedModes) {
        for (int t = 0; t < 2; ++t) {
            if (!Allocate(c->f, targets_[t], c->alloc[t], &e)) {
                ++stats_.allocFailures;  // the region runs plain in this mode (reported, not a frontend failure)
                continue;
            }
            if (!CheckAllocation(c->f, targets_[t], c->alloc[t], &e)) {
                *err = std::string("CheckAllocation (") + (t ? "a64" : "x64") + "): " + e + "\n" + Print(c->f);
                return nullptr;
            }
            c->allocated[t] = true;
        }
    }
    const Compiled* out = c.get();
    cache_.emplace(pc, std::move(c));
    return out;
}

bool Differ::RunEngine(const Program& p, State& s, int mode, ExitReason& reason, std::string* err) {
    struct Frame {
        const Compiled* c;
        BlockId cont;
        uint32_t ret;
    };
    std::vector<Frame> frames;
    const Compiled* cur = nullptr;
    BlockId start = 0;
    uint64_t steps = 0;
    isa::FpEnvScope env(s.fpscr);
    for (uint64_t dispatches = 0; dispatches < 4000000; ++dispatches) {
        if (!cur) {
            cur = Compile(p, s.pc, err);
            if (!cur) return false;
            start = 0;
        }
        IrInterpOptions o;
        o.maxSteps = uint64_t{1} << 26;
        if (mode > 0 && cur->allocated[mode - 1]) {
            o.allocation = &cur->alloc[mode - 1];
            o.target = &targets_[mode - 1];
        }
        const IrResult r = RunIr(cur->f, s, engBus_, start, o);
        steps += r.steps;
        if (r.kind != IrExitKind::HostExit && r.kind != IrExitKind::StepLimit && s.pc != r.target) {
            *err = "exit target differs from State::pc";
            return false;
        }
        switch (r.kind) {
            case IrExitKind::Call:
            case IrExitKind::CallIndirect:
                frames.push_back({cur, r.cont, r.retPc});
                if (frames.size() > 256) frames.erase(frames.begin());  // the depth guard
                cur = nullptr;
                break;
            case IrExitKind::Return:
                if (!frames.empty() && frames.back().ret == r.target) {  // the host return stack matches
                    cur = frames.back().c;
                    start = frames.back().cont;
                    frames.pop_back();
                } else {
                    cur = nullptr;
                }
                break;
            case IrExitKind::Exit:
            case IrExitKind::ExitIndirect: cur = nullptr; break;
            case IrExitKind::HostExit: reason = r.reason; return true;
            case IrExitKind::StepLimit: {
                char buf[96];
                std::snprintf(buf, sizeof buf, "IR step limit in the region at %08x (block %u)", cur->f.entryPc,
                              start);
                *err = buf;
                if (EnvCount("POYO_FE_DUMP", 0)) *err += "\n" + Print(cur->f);
                return false;
            }
        }
        if (steps > (uint64_t{1} << 32)) {
            *err = "engine step budget exhausted";
            return false;
        }
    }
    *err = "engine dispatch budget exhausted";
    return false;
}

std::string Differ::Lockstep(const Program& p) {
    Setup(*ref_, p);
    Setup(*eng_, p);
    auto rsp = std::make_unique<State>(p.init), esp = std::make_unique<State>(p.init);
    State &rs = *rsp, &es = *esp;
    rs.pc = es.pc = p.entry;
    isa::FpEnvScope env(es.fpscr);
    for (int region = 0; region < 100000; ++region) {
        std::string err;
        const uint32_t from = es.pc;
        const Compiled* c = Compile(p, from, &err);
        if (!c) return "lockstep: " + err;
        const State before = es;
        IrInterpOptions o;
        o.maxSteps = uint64_t{1} << 24;
        const IrResult r = RunIr(c->f, es, engBus_, 0, o);
        uint64_t n = 0;
        ExitReason why;
        {
            isa::FpEnvScope renv(rs.fpscr);
            why = interp::Run(rs, refBus_, es.pc, 1u << 20, &n);
            // A region exit to its own entry (a loop exited and re-entered): step at least once.
            if (n == 0 && r.kind != IrExitKind::HostExit) why = interp::Run(rs, refBus_, es.pc, 1u << 20, &n);
        }
        std::string d;
        if (!SameState(rs, es, &d) || (r.kind == IrExitKind::HostExit && why != r.reason)) {
            char buf[200];
            std::snprintf(buf, sizeof buf,
                          "\nlockstep: first difference after region #%d at %08x (exit kind %d to %08x, reference ran "
                          "%llu instructions): %s",
                          region, from, static_cast<int>(r.kind), es.pc, static_cast<unsigned long long>(n),
                          d.c_str());
            std::string out = buf;
            if (EnvCount("POYO_FE_DUMP", 0)) {
                out += "\n" + Print(c->f);
                (void)before;
            }
            return out;
        }
        if (r.kind == IrExitKind::HostExit || r.kind == IrExitKind::StepLimit) break;
        if (es.pc == p.end) break;
    }
    return "\nlockstep: no difference found at region exits";
}

bool Differ::Run(const Program& p, std::string* diff) {
    ++stats_.programs;
    Setup(*ref_, p);
    auto refState = std::make_unique<State>(p.init);
    State& rs = *refState;
    rs.pc = p.entry;
    ExitReason refReason;
    uint64_t executed = 0;
    {
        isa::FpEnvScope env(rs.fpscr);
        refReason = interp::Run(rs, refBus_, p.end, p.maxInstructions, &executed);
    }
    if (refReason == ExitReason::None && rs.pc != p.end) {
        ++stats_.skipped;
        lastRanges_ = Ranges(p);
        return true;
    }
    stats_.refInstructions += executed;
    ++stats_.compared;
    cache_.clear();
    const auto ranges = Ranges(p);
    const int modes = allocatedModes ? 3 : 1;
    static const char* const kModeNames[] = {"plain", "x64-allocated", "a64-allocated"};
    bool ok = true;
    for (int mode = 0; mode < modes && ok; ++mode) {
        Setup(*eng_, p);
        auto engState = std::make_unique<State>(p.init);
        State& es = *engState;
        es.pc = p.entry;
        ExitReason engReason = ExitReason::None;
        std::string err;
        char head[160];
        std::snprintf(head, sizeof head, "%s [%s]: ", p.name.c_str(), kModeNames[mode]);
        codeWritten_ = false;
        const bool ran = RunEngine(p, es, mode, engReason, &err);
        if (codeWritten_) {
            ++stats_.selfModifying;
            --stats_.compared;
            break;
        }
        if (!ran) {
            if (diff) *diff = head + err;
            ok = false;
            break;
        }
        const bool refEnd = refReason == ExitReason::None;
        const bool engEnd = engReason == ExitReason::Invalid && es.pc == p.end;
        if (refEnd != engEnd || (!refEnd && engReason != refReason)) {
            char buf[160];
            std::snprintf(buf, sizeof buf, "exit: ref reason %d pc %08x vs compiled reason %d pc %08x",
                          static_cast<int>(refReason), rs.pc, static_cast<int>(engReason), es.pc);
            if (diff) *diff = head + std::string(buf);
            ok = false;
            break;
        }
        std::string d;
        if (!SameState(rs, es, &d)) {
            if (diff) *diff = head + d;
            ok = false;
            break;
        }
        std::vector<uint8_t> x, y;
        for (const auto& r : ranges) {
            x.resize(r.second);
            y.resize(r.second);
            ref_->Read(r.first, x.data(), r.second);
            eng_->Read(r.first, y.data(), r.second);
            if (x != y) {
                uint32_t i = 0;
                while (x[i] == y[i]) ++i;
                char buf[160];
                std::snprintf(buf, sizeof buf, "memory %08x: ref %02x vs compiled %02x", r.first + i, x[i], y[i]);
                if (diff) *diff = head + std::string(buf);
                ok = false;
                break;
            }
        }
    }
    if (!ok && diff && !codeWritten_ && EnvCount("POYO_FE_LOCKSTEP", 1)) *diff += Lockstep(p);
    lastRanges_ = ranges;
    return ok;
}

}  // namespace fe_test
