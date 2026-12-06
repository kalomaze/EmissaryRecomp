#include "backend_exec_support.h"

#include "ir_test_support.h"

#if POYO_HOST_X64
#include "backend/x64/x64_backend.h"
#include "backend/x64/x64_emitter.h"
#else
#include "backend/a64/a64_backend.h"
#include "backend/a64/a64_emitter.h"
#endif
#include "ir/verify.h"
#include "ir/print.h"
#include "isa/fpenv.h"
#include "mem/layout.h"
#include "runtime/jit_abi.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>

namespace poyo_exec {

using namespace poyo;
using namespace poyo::ir;

namespace {

thread_local Harness* t_current = nullptr;

void FakeCalleeC(State* s, uint32_t target) noexcept { poyo_test_ir::FakeCallee(*s, target); }

uint64_t FixedTimebase(void*) noexcept { return 0x0123456789ABCDEFull; }

void RecordingSlowStore(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
    auto* u = static_cast<Harness::BusUser*>(user);
    if (u->native) ++u->h->natSlowStores;
    else ++u->h->refSlowStores;
    GuestMemory::SlowStoreRaw(u->m, address, bytes, size);
}

}  // namespace

uint32_t FakeInterpThunk(State* s, uint32_t pc, uint32_t word) noexcept {
    const Bus& bus = *reinterpret_cast<const Bus*>(s->scratch[abi::kSlotBus]);
    return static_cast<uint32_t>(poyo_test_ir::FakeInterp(*s, bus, pc, word));
}

uint32_t TestLookup(State* s, uint32_t pc) noexcept {
    Harness* h = t_current;
    const uint32_t c = pc & 0x3FFFFFFCu;
    ++h->lookupCount[c];
    if (h->hooks.count(c)) return h->stubs_.hookStub;
    auto it = h->regions_.find(c);
    if (it != h->regions_.end()) return it->second;
    if (h->stopOnUnknown) {
        s->pc = pc;
        return h->stubs_.exitStub;
    }
    return h->fakeStub_;
}

uint32_t TestHook(State* s, uint32_t pc) noexcept {
    Harness* h = t_current;
    h->hookPcs.push_back(pc);
    return h->hookFn ? h->hookFn(s, pc) : 0;
}

Harness::Harness(const BackendOptions& options) {
    std::string err;
    nat_ = GuestMemory::Create(&err);
    ref_ = GuestMemory::Create(&err);
    if (!nat_ || !ref_) {
        error_ = "GuestMemory: " + err;
        return;
    }
    exec_ = ExecMemory::Create(16u << 20, 1u << 20, &err);
    if (!exec_) {
        error_ = "ExecMemory: " + err;
        return;
    }
    userNat_ = {this, nat_.get(), true};
    userRef_ = {this, ref_.get(), false};
    natBus_ = nat_->MakeBus();
    natBus_.slowStore = &RecordingSlowStore;
    natBus_.timebase = &FixedTimebase;
    natBus_.user = &userNat_;
    refBus_ = ref_->MakeBus();
    refBus_.slowStore = &RecordingSlowStore;
    refBus_.timebase = &FixedTimebase;
    refBus_.user = &userRef_;
    auto* const interpThunk = options.interpThunk ? options.interpThunk : &FakeInterpThunk;
#if POYO_HOST_X64
    poyo::backend::X64Options opt;
    opt.features = options.features;
    opt.interpThunk = interpThunk;
    backend_ = poyo::backend::CreateX64Backend(opt);
#else
    poyo::a64::A64Options opt;
    opt.interp = interpThunk;
    opt.farBranches = options.farBranches;
    backend_ = poyo::a64::CreateA64Backend(opt);
#endif
    poyo::backend::RuntimeSymbols sym;
    sym.lookup = &TestLookup;
    sym.hook = &TestHook;
    if (!backend_->EmitStubs(*exec_, sym, stubs_, &err)) {
        error_ = "EmitStubs: " + err;
        return;
    }
    validity_ = exec_->AllocData(64, 64);
    *exec_->Data(validity_) = 1;
    if (!EmitFakeStub()) return;
    keep_ = exec_->codeUsed();
    ok_ = true;
}

Harness::~Harness() = default;

bool Harness::EmitFakeStub() {
#if POYO_HOST_X64
    using namespace poyo::backend::x64;
    using namespace poyo::backend::x64::regs;
    CodeWriter g(256);
#if defined(_WIN32)
    const Reg64 arg0 = rcx;
    const Reg32 arg1 = edx;
    const uint32_t shadow = 32;
#else
    const Reg64 arg0 = rdi;
    const Reg32 arg1 = esi;
    const uint32_t shadow = 0;
#endif
    Label stop;
    g.cmp(dword[rsp + 8], abi::kSentinelPc);
    g.je(stop, CodeWriter::T_NEAR);
    if (shadow) g.sub(rsp, shadow);
    g.lea(arg0, ptr[rbx - abi::kCtxBiasX64]);
    g.mov(arg1, eax);
    g.mov(rax, reinterpret_cast<uint64_t>(&FakeCalleeC));
    g.call(rax);
    if (shadow) g.add(rsp, shadow);
    g.ret(8);
    g.L(stop);
    g.mov(dword[rbx + static_cast<int32_t>(offsetof(State, pc)) - abi::kCtxBiasX64], eax);
    g.mov(eax, abi::kStatusStop);
    g.mov(rcx, reinterpret_cast<uint64_t>(exec_->Executable(stubs_.exitStub)));
    g.jmp(rcx);
    if (!g.ok()) {
        error_ = "fake stub: code writer error";
        return false;
    }
    const uint32_t size = g.getSize();
    fakeStub_ = exec_->AllocCode(size, 16);
    exec_->BeginWrite();
    std::memcpy(exec_->Writable(fakeStub_), g.data(), size);
    exec_->Publish(fakeStub_, size);
    return true;
#else
    using namespace poyo::a64;
    Emitter e;
    const Label stop = e.NewLabel();
    e.LdSt(LS::LDR_W, 17, SP, 0);
    e.MovImm32(16, abi::kSentinelPc);
    e.CmpReg(false, 17, 16);
    e.BCond(Cond::EQ, stop);
    e.LdSt(LS::STR_X, 30, SP, 8);
    e.Mov(false, 1, kNpc);
    e.Mov(true, 0, kCtx);
    e.MovImm64Fixed(16, reinterpret_cast<uint64_t>(&FakeCalleeC));
    e.Blr(16);
    e.LdSt(LS::LDR_X, 30, SP, 8);
    e.AddImm(true, SP, SP, 16);
    e.Ret();
    e.Bind(stop);
    e.LdSt(LS::STR_W, kNpc, kCtx, static_cast<uint32_t>(offsetof(State, pc)));
    e.Movz(false, 0, abi::kStatusStop);
    e.MovImm64Fixed(16, reinterpret_cast<uint64_t>(exec_->Executable(stubs_.exitStub)));
    e.Br(16);
    if (!e.Finish()) {
        error_ = std::string("fake stub: ") + (e.error() ? e.error() : "emitter error");
        return false;
    }
    const uint32_t size = e.Pos();
    fakeStub_ = exec_->AllocCode(size, 16);
    exec_->BeginWrite();
    std::memcpy(exec_->Writable(fakeStub_), e.words().data(), size);
    exec_->Publish(fakeStub_, size);
    return true;
#endif
}

void Harness::MaybeReset() {
    if (exec_->codeUsed() > exec_->codeCapacity() / 2) {
        exec_->Reset(keep_);
        regions_.clear();
    }
}

bool Harness::Compile(const Function& f, const TargetRegs& t, uint32_t* offset, std::string* error,
                      Allocation* allocOut) {
    Allocation a;
    std::string err;
    if (!Allocate(f, t, a, &err)) {
        if (error) *error = "Allocate: " + err;
        return false;
    }
    if (!CheckAllocation(f, t, a, &err)) {
        if (error) *error = "CheckAllocation: " + err;
        return false;
    }
    poyo::backend::RegionEnv env;
    env.exec = exec_.get();
    env.stubs = stubs_;
    env.validityData = validity_;
    poyo::backend::CompiledCode code;
    if (!backend_->Compile(f, a, env, code, &err)) {
        if (error) *error = "Compile: " + err;
        return false;
    }
    *offset = code.offset;
    if (allocOut) *allocOut = std::move(a);
    return true;
}

__attribute__((no_sanitize("function"))) RunResult Harness::Enter(State& s, uint32_t entry) {
    t_current = this;
    s.scratch[abi::kSlotBus] = reinterpret_cast<uint64_t>(&natBus_);
    using Tramp = uint32_t (*)(State*, uint8_t*, uint32_t);
    const Tramp fn = reinterpret_cast<Tramp>(const_cast<uint8_t*>(exec_->Executable(stubs_.trampoline)));
    RunResult r;
    {
        isa::FpEnvScope env(s.fpscr);
        r.status = fn(&s, nat_->base(), entry);
    }
    r.pc = s.pc;
    r.reason = static_cast<uint32_t>(s.scratch[abi::kSlotExitReason] & 0xFF);
    return r;
}

void Harness::RandomizeMemory(uint64_t seed) {
    poyo_test_ir::Rng rng(seed);
    static const uint32_t kVals[] = {0, 1, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu, 0x8000u, 0xFF, 0x3F800000u};
    std::vector<uint32_t> words(kCmpSize / 4);
    for (uint32_t& w : words)
        w = rng.Chance(25) ? kVals[rng.Below(sizeof kVals / sizeof kVals[0])] : static_cast<uint32_t>(rng.Next());
    std::vector<uint8_t> bytes(kCmpSize);
    for (size_t i = 0; i < words.size(); ++i) {
        const uint32_t be = Bswap32(words[i]);
        std::memcpy(&bytes[4 * i], &be, 4);
    }
    nat_->Write(kCmpBase, bytes.data(), kCmpSize);
    ref_->Write(kCmpBase, bytes.data(), kCmpSize);
    const uint32_t d0 = (kCmpBase & layout::kWindowMask) >> layout::kDirtyShift;
    std::memset(nat_->DirtyMap() + d0, 0, kCmpSize >> layout::kDirtyShift);
    std::memset(ref_->DirtyMap() + d0, 0, kCmpSize >> layout::kDirtyShift);
}

bool Harness::SameMemory(std::string* diff) {
    std::vector<uint8_t> a(kCmpSize), b(kCmpSize);
    nat_->Read(kCmpBase, a.data(), kCmpSize);
    ref_->Read(kCmpBase, b.data(), kCmpSize);
    for (uint32_t i = 0; i < kCmpSize; ++i)
        if (a[i] != b[i]) {
            if (diff) {
                char buf[96];
                std::snprintf(buf, sizeof buf, "memory 0x%08x: native 0x%02x vs ref 0x%02x", kCmpBase + i, a[i], b[i]);
                *diff = buf;
            }
            return false;
        }
    const uint32_t d0 = (kCmpBase & layout::kWindowMask) >> layout::kDirtyShift;
    for (uint32_t i = 0; i < (kCmpSize >> layout::kDirtyShift); ++i)
        if (nat_->DirtyMap()[d0 + i] != ref_->DirtyMap()[d0 + i]) {
            if (diff) {
                char buf[96];
                std::snprintf(buf, sizeof buf, "dirty block 0x%08x: native %u vs ref %u", kCmpBase + 64 * i,
                              nat_->DirtyMap()[d0 + i], ref_->DirtyMap()[d0 + i]);
                *diff = buf;
            }
            return false;
        }
    return true;
}

bool Harness::Differential(const Function& f, const TargetRegs& t, const State& init, std::string* diff,
                           uint64_t memorySeed) {
    uint32_t offset;
    if (!Compile(f, t, &offset, diff)) return false;
    return DifferentialCompiled(f, offset, init, diff, memorySeed);
}

bool Harness::DifferentialCompiled(const Function& f, uint32_t offset, const State& init, std::string* diff,
                                   uint64_t memorySeed) {
    if (memorySeed) RandomizeMemory(memorySeed);
    State sr = init, sn = init;
    natSlowStores = refSlowStores = 0;
    IrResult rr;
    {
        isa::FpEnvScope env(sr.fpscr);
        sr.scratch[abi::kSlotBus] = reinterpret_cast<uint64_t>(&refBus_);
        rr = poyo_test_ir::RunFake(f, sr, refBus_);
    }
    if (rr.kind == IrExitKind::StepLimit) {
        if (diff) *diff = "reference hit the step limit";
        return false;
    }
    const RunResult rn = Enter(sn, offset);
    const uint32_t wantStatus = rr.kind == IrExitKind::HostExit ? abi::kStatusHostExit : abi::kStatusStop;
    char buf[256];
    if (rn.status != wantStatus || sn.pc != sr.pc ||
        (wantStatus == abi::kStatusHostExit && rn.reason != static_cast<uint32_t>(rr.reason))) {
        if (diff) {
            std::snprintf(buf, sizeof buf, "exit: native status %u pc 0x%08x reason %u vs ref kind %d pc 0x%08x reason %u",
                          rn.status, sn.pc, rn.reason, static_cast<int>(rr.kind), sr.pc,
                          static_cast<uint32_t>(rr.reason));
            *diff = buf;
        }
        return false;
    }
    std::string d;
    if (!poyo_test_ir::SameState(sn, sr, &d)) {
        if (diff) *diff = "state (native vs ref): " + d;
        return false;
    }
    if (!SameMemory(&d)) {
        if (diff) *diff = d;
        return false;
    }
    if (natSlowStores != refSlowStores) {
        if (diff) {
            std::snprintf(buf, sizeof buf, "slow stores: native %u vs ref %u", natSlowStores, refSlowStores);
            *diff = buf;
        }
        return false;
    }
    return true;
}

TargetRegs Limited(const TargetRegs& full, uint32_t nInt, uint32_t nVec) {
    TargetRegs t = full;
    if (t.intRegs.size() > nInt) t.intRegs.resize(nInt);
    if (t.vecRegs.size() > nVec) t.vecRegs.resize(nVec);
    return t;
}

std::vector<BackendConfig> BackendConfigs(bool eachOff, bool includeFar) {
    std::vector<BackendConfig> out;
#if POYO_HOST_X64
    (void)includeFar;
    const CpuFeatures host = HostCpuFeatures();
    out.push_back({"host", BackendOptions{host, false, nullptr}});
    out.push_back({"baseline", BackendOptions{CpuFeatures{}, false, nullptr}});
    if (eachOff) {
        static std::string names[static_cast<int>(CpuFeature::Count)];
        for (int i = 0; i < static_cast<int>(CpuFeature::Count); ++i) {
            const auto f = static_cast<CpuFeature>(i);
            if (!HasFeature(host, f)) continue;
            CpuFeatures c = host;
            SetFeature(c, f, false);
            names[i] = std::string("no-") + FeatureName(f);
            out.push_back({names[i].c_str(), BackendOptions{c, false, nullptr}});
        }
    }
#else
    (void)eachOff;
    out.push_back({"default", BackendOptions{}});
    if (includeFar) {
        BackendOptions farOpt;
        farOpt.farBranches = true;
        out.push_back({"far", farOpt});
    }
#endif
    return out;
}

}  // namespace poyo_exec
