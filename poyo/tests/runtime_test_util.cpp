#include "runtime_test_util.h"

#include "state_test_util.h"

#include "base/base.h"
#include "isa/fpenv.h"

#include <cstring>

namespace rt_test {

int Asm::Label() {
    labels_.push_back(-1);
    return static_cast<int>(labels_.size() - 1);
}

void Asm::Bind(int label) { labels_[static_cast<size_t>(label)] = static_cast<int64_t>(words_.size()); }

uint32_t Asm::Address(int label) const {
    const int64_t idx = labels_[static_cast<size_t>(label)];
    if (idx < 0) poyo::Fatal("Asm: unbound label %d", label);
    return org_ + 4 * static_cast<uint32_t>(idx);
}

void Asm::Prologue(bool saveRegs) {
    stwu(r1, -16, r1);
    mflr(r0);
    stw(r0, 20, r1);
    if (saveRegs) {
        stw(r31, 12, r1);
        stw(r30, 8, r1);
    }
}

void Asm::Epilogue(bool saveRegs) {
    if (saveRegs) {
        lwz(r30, 8, r1);
        lwz(r31, 12, r1);
    }
    lwz(r0, 20, r1);
    mtlr(r0);
    addi(r1, r1, 16);
    blr();
}

void Asm::LoadImm(uint32_t d, uint32_t value) {
    lis(d, static_cast<int32_t>(static_cast<int16_t>(value >> 16)));
    ori(d, d, value & 0xFFFFu);
}

void Asm::Branch(int label, bool link) {
    fixups_.push_back({words_.size(), label, false});
    Word(poyo_test::ppc::B(0, link));
}

void Asm::Cond(int label, uint32_t bo, uint32_t bi) {
    fixups_.push_back({words_.size(), label, true});
    Word(poyo_test::ppc::Bc(bo, bi, 0));
}

void Asm::Finish() {
    for (const Fixup& f : fixups_) {
        const int32_t disp = static_cast<int32_t>(Address(f.label) - (org_ + 4 * static_cast<uint32_t>(f.index)));
        words_[f.index] |= f.conditional ? (static_cast<uint32_t>(disp) & 0xFFFCu)
                                         : (static_cast<uint32_t>(disp) & 0x03FFFFFCu);
    }
    fixups_.clear();
}

const char* ModeName(Mode m) { return m == Mode::Native ? "native" : "ir"; }

std::unique_ptr<Machine> Machine::Create(Mode mode, poyo::EngineOptions options) {
    auto m = std::make_unique<Machine>();
    m->mode = mode;
    options.jit = mode == Mode::Native;
    std::string error;
    m->engine = poyo::Engine::Create(options, &error);
    if (!m->engine) poyo::Fatal("Engine::Create: %s", error.c_str());
    m->ref = poyo::GuestMemory::Create(&error);
    if (!m->ref) poyo::Fatal("GuestMemory::Create: %s", error.c_str());
    m->refBus = m->ref->MakeBus();
    m->native = m->stats().native;
    return m;
}

void Machine::Load(const Asm& a) {
    std::vector<uint8_t> bytes(a.words().size() * 4);
    for (size_t i = 0; i < a.words().size(); ++i) {
        const uint32_t be = poyo::Bswap32(a.words()[i]);
        std::memcpy(&bytes[i * 4], &be, 4);
    }
    const uint32_t size = static_cast<uint32_t>(bytes.size());
    mem().Write(a.org(), bytes.data(), size);
    engine->InvalidateRange(a.org(), size);
    ref->Write(a.org(), bytes.data(), size);
}

void Machine::Write32(uint32_t address, uint32_t value) {
    const uint32_t be = poyo::Bswap32(value);
    mem().Write(address, &be, 4);
    engine->InvalidateRange(address, 4);
    ref->Write(address, &be, 4);
}

uint32_t Machine::Read32(uint32_t address) {
    uint32_t v;
    mem().Read(address, &v, 4);
    return poyo::Bswap32(v);
}

poyo::ir::ExitReason Machine::RefCall(poyo::State& s, uint32_t pc, uint64_t maxInstructions) {
    s.lr = kSentinel;
    return RefRun(s, pc, maxInstructions);
}

poyo::ir::ExitReason Machine::RefRun(poyo::State& s, uint32_t pc, uint64_t maxInstructions) {
    poyo::isa::FpEnvScope fp(s.fpscr);
    s.pc = pc;
    return poyo::interp::Run(s, refBus, kSentinel, maxInstructions);
}

poyo::State NewState() {
    poyo::State s{};
    s.gpr[1] = kStackTop;
    return s;
}

bool SameState(const poyo::State& a, const poyo::State& b, std::string* diff, bool comparePc) {
    return poyo_test::SameState(a, b, diff, comparePc);
}

bool SameMemory(Machine& m, uint32_t address, uint32_t size, std::string* diff) {
    std::vector<uint8_t> x(size), y(size);
    m.mem().Read(address, x.data(), size);
    m.ref->Read(address, y.data(), size);
    for (uint32_t i = 0; i < size; ++i) {
        if (x[i] != y[i]) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "byte at %08X: %02X != %02X", address + i, x[i], y[i]);
            if (diff) *diff = buf;
            return false;
        }
    }
    return true;
}

const char* KindName(poyo::ExitKind k) {
    switch (k) {
        case poyo::ExitKind::Returned: return "Returned";
        case poyo::ExitKind::Syscall: return "Syscall";
        case poyo::ExitKind::Rfi: return "Rfi";
        case poyo::ExitKind::Trap: return "Trap";
        case poyo::ExitKind::Invalid: return "Invalid";
        case poyo::ExitKind::HookExit: return "HookExit";
        case poyo::ExitKind::Stopped: return "Stopped";
        case poyo::ExitKind::Idle: return "Idle";
        case poyo::ExitKind::FpUnavailable: return "FpUnavailable";
    }
    return "?";
}

poyo::ExitKind KindOf(poyo::ir::ExitReason r) {
    switch (r) {
        case poyo::ir::ExitReason::None: return poyo::ExitKind::Returned;
        case poyo::ir::ExitReason::Syscall: return poyo::ExitKind::Syscall;
        case poyo::ir::ExitReason::Rfi: return poyo::ExitKind::Rfi;
        case poyo::ir::ExitReason::Trap: return poyo::ExitKind::Trap;
        case poyo::ir::ExitReason::Invalid: return poyo::ExitKind::Invalid;
        case poyo::ir::ExitReason::Breakpoint: return poyo::ExitKind::Stopped;
        case poyo::ir::ExitReason::Idle: return poyo::ExitKind::Idle;
        case poyo::ir::ExitReason::FpUnavailable: return poyo::ExitKind::FpUnavailable;
    }
    return poyo::ExitKind::Stopped;
}

uint32_t CallR3(Machine& m, uint32_t pc, uint32_t arg, poyo::ExitKind expect) {
    poyo::State s = NewState();
    s.gpr[3] = arg;
    const poyo::RunResult got = m.engine->Call(s, pc);
    CHECK_MSG(got.kind == expect, "exit %s at %08X (expected %s)", KindName(got.kind), s.pc, KindName(expect));
    return s.gpr[3];
}

Asm ConstFn(uint32_t at, int32_t value) {
    Asm a(at);
    a.li(r3, value);
    a.blr();
    a.Finish();
    return a;
}

Asm SumMain(uint32_t org, uint32_t data) {
    Asm a(org);
    const int loop = a.Label();
    a.stwu(r1, -32, r1);
    a.mflr(r0);
    a.stw(r0, 36, r1);
    a.stw(r31, 28, r1);
    a.stw(r30, 24, r1);
    a.stw(r29, 20, r1);
    a.mr(r31, r3);
    a.li(r30, 0);
    a.li(r29, 0);
    a.Bind(loop);
    a.addi(r29, r29, 1);
    a.mr(r3, r29);
    a.blTo(org + 0x400);
    a.add(r30, r30, r3);
    a.LoadImm(r8, data);
    a.slwi(r9, r29, 2);
    a.stwx(r30, r8, r9);
    a.cmpw(0, r29, r31);
    a.blt(loop);
    a.mr(r3, r30);
    a.lwz(r29, 20, r1);
    a.lwz(r30, 24, r1);
    a.lwz(r31, 28, r1);
    a.lwz(r0, 36, r1);
    a.mtlr(r0);
    a.addi(r1, r1, 32);
    a.blr();
    a.Finish();
    return a;
}

Asm SumHelper(uint32_t org, int32_t k) {
    Asm a(org + 0x400);
    a.mullw(r4, r3, r3);  // r4 = i * i (unused by the result, exercises mul)
    a.slwi(r5, r3, 1);
    a.add(r3, r3, r5);
    a.addi(r3, r3, k);  // the fourth word (tests patch k there)
    // LR rewritten with its own value: not a small leaf the frontend would inline, so the program stays two regions
    // (r0 is free here: SumMain reloads it from its frame).
    a.mflr(r0);
    a.mtlr(r0);
    a.blr();
    a.Finish();
    return a;
}

void Recorder::Callback(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
    static_cast<Recorder*>(user)->events.push_back({address, std::vector<uint8_t>(bytes, bytes + size)});
}

}  // namespace rt_test
