// The write-gather pipe (EngineOptions::gatherPipeAddress; engine.h StoreHandler, jit_abi.h "Write-gather pipe").
// Every store kind to the pipe (stb / sth / stw / stfs / stfd / stfiwx / byte-reversed / indexed / update forms /
// psq_st with every GQR type, known and run-time GQRs), at constant and computed addresses, mixed with other MMIO
// stores: the handler sees the same bytes in the same order natively, in the IR interpreter and in the reference
// interpreter (which reports each pipe store on its own; its consecutive pipe stores are merged before comparing),
// and with the pipe one call per run. Also: drains before hooks, the time base, nested activations and exits;
// buffer overflow at every alignment and store size; the feature off (per-store calls); Precompile with the feature
// on and off.
#include "runtime_test_util.h"

#include "mem/guest_map.h"
#include "poyo/engine.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

using namespace rt_test;
using poyo::EngineOptions;
using poyo::ExitKind;
using poyo::HookResult;
using poyo::RunResult;
using poyo::State;

namespace {

constexpr uint32_t kPipe = 0xCC008000u;
constexpr uint32_t kCode = 0x80020000u;
constexpr uint32_t kNested = 0x80022000u;
constexpr uint32_t kHooked = 0x80024000u;
constexpr uint32_t kData = 0x80030000u;     // word 0: the pipe address (loaded, so unknown to the compiler)
constexpr uint32_t kScratch = 0x80030100u;  // RAM the programs write
constexpr uint32_t kMarkHook = 0xFFFFFF01u, kMarkHookEnd = 0xFFFFFF02u, kMarkTimebase = 0xFFFFFF03u;

using Event = StoreEvent;

bool IsPipe(uint32_t address) { return ((address ^ kPipe) & 0x3FFFFFFFu) == 0; }

// Consecutive events at the pipe address (any view) as one, reported at kPipe: how the pipe delivers them.
std::vector<Event> Merge(const std::vector<Event>& in) {
    std::vector<Event> out;
    for (const Event& e : in) {
        if (IsPipe(e.address) && !out.empty() && out.back().address == kPipe) {
            out.back().bytes.insert(out.back().bytes.end(), e.bytes.begin(), e.bytes.end());
        } else {
            out.push_back(e);
            if (IsPipe(e.address)) out.back().address = kPipe;
        }
    }
    return out;
}

bool SameEvents(const std::vector<Event>& a, const std::vector<Event>& b, std::string* diff) {
    char buf[160];
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if (a[i].address != b[i].address || a[i].bytes != b[i].bytes) {
            size_t k = 0;
            while (k < a[i].bytes.size() && k < b[i].bytes.size() && a[i].bytes[k] == b[i].bytes[k]) ++k;
            std::snprintf(buf, sizeof buf, "event %zu: %08x (%zu bytes) vs %08x (%zu bytes), first byte difference at %zu",
                          i, a[i].address, a[i].bytes.size(), b[i].address, b[i].bytes.size(), k);
            *diff = buf;
            return false;
        }
    }
    if (a.size() != b.size()) {
        std::snprintf(buf, sizeof buf, "%zu events vs %zu", a.size(), b.size());
        *diff = buf;
        return false;
    }
    return true;
}

// The reference interpreter's MMIO stores, recorded (other slow stores go on to the reference memory).
struct RefTap {
    poyo::Bus inner;
    Recorder* rec;
};
void RefSlowStore(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
    RefTap* t = static_cast<RefTap*>(user);
    if (poyo::guest::IsMmio(address) || poyo::guest::IsMmio(address + size - 1))
        Recorder::Callback(t->rec, address, bytes, size);
    else if (t->inner.slowStore)
        t->inner.slowStore(t->inner.user, address, bytes, size);
}

// ---- encodings
void Emit(Asm& a, Opcode op, uint32_t s, uint32_t ra, int32_t d) { a.Word(poyo_test::ppc::DForm(op, s, ra, d)); }
void EmitX(Asm& a, Opcode op, uint32_t s, uint32_t ra, uint32_t rb) { a.Word(poyo_test::ppc::XForm(op, s, ra, rb)); }
constexpr uint32_t kMftbR5 = poyo_test::ppc::SprOp(Opcode::Mftb, r5, 268);

// GQR store halves (type in bits 0-2, scale in bits 8-13) the programs set up from constants.
constexpr uint32_t kGqrs[8] = {0, 0x00000001u /* illegal: stores nothing */, 0x00000000u /* float */,
                               0x00000204u /* u8, 2 */, 0x00000005u /* u16 */, 0x00000306u /* s8, 3 */,
                               0x00003E07u /* s16, -2 */, 0x00000805u /* u16, 8 */};

// r3, r4: integers; r6 = 0xCC010000 (-0x8000(r6) is the pipe, a constant); r11 = the pipe (constant, for psq_st's
// 12-bit displacement); r9 = -0x8000 (r6 + r9 = the pipe); r10 = 0; r7 = kData; r8 = the pipe loaded from memory.
void Setup(Asm& a, bool gqrs = true) {
    a.LoadImm(r3, 0x11223344u);
    a.LoadImm(r4, 0x8899AABBu);
    a.lis(r6, static_cast<int16_t>(0xCC01));
    a.addi(r11, r6, -0x8000);
    a.li(r9, -0x8000);
    a.li(r10, 0);
    a.LoadImm(r7, kData);
    a.lwz(r8, 0, r7);
    if (!gqrs) return;
    for (uint32_t n = 1; n < 8; ++n) {
        a.LoadImm(r5, kGqrs[n]);
        a.Word(poyo_test::ppc::Mtspr(poyo::spr::kGqr0 + n, r5));
    }
}

State Init() {
    State s = NewState();
    const auto bits = [](double d) {
        uint64_t b;
        std::memcpy(&b, &d, 8);
        return b;
    };
    s.fpr[1] = {bits(1.1), bits(-3.75)};
    s.fpr[2] = {bits(70000.4), bits(-129.6)};
    s.fpr[3] = {0x7FF8000000000001ull, bits(1e-40)};
    s.fpr[4] = {0x36A0000000000000ull, bits(65535.5)};
    return s;
}

struct Kind {
    const char* name;
    void (*emit)(Asm& a);
};

const Kind kKinds[] = {
    {"stb", [](Asm& a) {
         Emit(a, Opcode::Stb, r3, r6, -0x8000);
         Emit(a, Opcode::Stb, r4, r6, -0x8000);
     }},
    {"sth", [](Asm& a) {
         Emit(a, Opcode::Sth, r3, r6, -0x8000);
         Emit(a, Opcode::Sth, r4, r6, -0x8000);
     }},
    {"stw", [](Asm& a) {
         Emit(a, Opcode::Stw, r3, r6, -0x8000);
         Emit(a, Opcode::Stw, r4, r6, -0x8000);
         Emit(a, Opcode::Stw, r10, r6, -0x8000);  // a zero register
     }},
    {"stfs", [](Asm& a) {
         for (uint32_t f = 1; f <= 4; ++f) Emit(a, Opcode::Stfs, f, r6, -0x8000);
     }},
    {"stfd", [](Asm& a) {
         for (uint32_t f = 1; f <= 4; ++f) Emit(a, Opcode::Stfd, f, r6, -0x8000);
     }},
    {"stfiwx", [](Asm& a) {
         EmitX(a, Opcode::Stfiwx, 1, r6, r9);
         EmitX(a, Opcode::Stfiwx, 3, r6, r9);
     }},
    {"byte-reversed", [](Asm& a) {
         EmitX(a, Opcode::Sthbrx, r3, r6, r9);
         EmitX(a, Opcode::Stwbrx, r4, r6, r9);
     }},
    {"indexed", [](Asm& a) {
         EmitX(a, Opcode::Stbx, r3, r6, r9);
         EmitX(a, Opcode::Sthx, r4, r6, r9);
         EmitX(a, Opcode::Stwx, r3, r6, r9);
         EmitX(a, Opcode::Stfsx, 1, r6, r9);
         EmitX(a, Opcode::Stfdx, 2, r6, r9);
         a.Word(poyo_test::ppc::PsqX(Opcode::PsqStx, 1, r6, r9, 0, 3));
         a.Word(poyo_test::ppc::PsqX(Opcode::PsqStx, 2, r6, r9, 1, 6));
     }},
    {"update", [](Asm& a) {
         Emit(a, Opcode::Stwu, r3, r6, -0x8000);  // r6 = the pipe from here on (still a constant)
         Emit(a, Opcode::Stbu, r4, r6, 0);
         Emit(a, Opcode::Sthu, r3, r6, 0);
         Emit(a, Opcode::Stfsu, 1, r6, 0);
         Emit(a, Opcode::Stfdu, 2, r6, 0);
         a.Word(poyo_test::ppc::PsqD(Opcode::PsqStu, 2, r6, 0, 0, 4));
         a.Word(poyo_test::ppc::PsqX(Opcode::PsqStux, 1, r6, r10, 1, 2));
         EmitX(a, Opcode::Stwux, r4, r6, r10);
     }},
    {"psq_st", [](Asm& a) {
         uint32_t f = 1;
         for (uint32_t i = 1; i < 8; ++i)
             for (uint32_t w = 0; w < 2; ++w) {
                 a.Word(poyo_test::ppc::PsqD(Opcode::PsqSt, f, r11, 0, w, i));
                 f = f % 4 + 1;
             }
         a.Word(poyo_test::ppc::PsqD(Opcode::PsqSt, 3, r11, 0, 0, 3));  // NaN and a tiny single, quantized
         a.Word(poyo_test::ppc::PsqD(Opcode::PsqSt, 4, r11, 0, 0, 2));  // a tiny single (the virtual NI on AArch64), float
     }},
    {"computed", [](Asm& a) {  // the pipe address unknown to the compiler: the slow path appends
         Emit(a, Opcode::Stw, r3, r8, 0);
         Emit(a, Opcode::Stb, r4, r8, 0);
         Emit(a, Opcode::Stfs, 1, r8, 0);
         Emit(a, Opcode::Stfd, 2, r8, 0);
         a.Word(poyo_test::ppc::PsqD(Opcode::PsqSt, 1, r8, 0, 0, 3));
         a.Word(poyo_test::ppc::PsqD(Opcode::PsqSt, 2, r8, 0, 1, 2));
         EmitX(a, Opcode::Sthbrx, r3, 0, r8);
         Emit(a, Opcode::Stw, r4, r6, -0x8000);  // and a constant one between
         Emit(a, Opcode::Sth, r3, r8, 0);
     }},
    {"mixed", [](Asm& a) {  // pipe runs between other MMIO stores (order), RAM stores, aliases and dcbz
         Emit(a, Opcode::Stw, r3, r6, -0x8000);
         Emit(a, Opcode::Stw, r4, r6, -0x7FF4);  // 0xCC00800C: another register
         Emit(a, Opcode::Stfs, 1, r6, -0x8000);
         Emit(a, Opcode::Stfs, 2, r6, -0x8000);
         a.LoadImm(r12, 0xCD000000u);
         Emit(a, Opcode::Stw, r3, r12, 0);       // Hollywood
         Emit(a, Opcode::Stb, r3, r6, -0x8000);
         Emit(a, Opcode::Stb, r4, r6, -0x8000);
         Emit(a, Opcode::Stb, r3, r6, -0x8000);
         Emit(a, Opcode::Stw, r3, r6, -0x7FFC);  // 0xCC008004: the pipe's page, not the pipe
         Emit(a, Opcode::Sth, r4, r6, -0x8000);
         Emit(a, Opcode::Stw, r3, r7, 4);        // RAM
         Emit(a, Opcode::Stw, r4, r6, -0x7FFE);  // 0xCC008002: overlaps the pipe address, starts elsewhere
         Emit(a, Opcode::Stw, r4, r8, 0);
         EmitX(a, Opcode::Dcbz, 0, 0, r8);       // 32 zeros at the pipe
         a.LoadImm(r12, 0x0C008000u);
         Emit(a, Opcode::Stw, r3, r12, 0);       // the pipe through the physical view
         a.LoadImm(r12, 0x8C008000u);
         Emit(a, Opcode::Sth, r3, r12, 0);       // and the cached view (constants: inline)
         Emit(a, Opcode::Stfd, 1, r6, -0x8000);
         Emit(a, Opcode::Stw, r4, r6, -0x7FF4);
     }},
};

Asm Program(void (*emit)(Asm&), bool gqrs = true) {
    Asm a(kCode);
    Setup(a, gqrs);
    emit(a);
    a.blr();
    a.Finish();
    return a;
}

struct Outcome {
    std::vector<Event> events;
    State state;
};

EngineOptions PipeOptions(uint32_t pipe) {
    EngineOptions o;
    o.gatherPipeAddress = pipe;
    return o;
}

std::unique_ptr<Machine> NewMachine(Mode mode, uint32_t pipe, Recorder& rec, EngineOptions o = {}) {
    o.gatherPipeAddress = pipe;
    auto m = Machine::Create(mode, o);
    m->engine->SetStoreHandler(&Recorder::Callback, &rec);
    m->Write32(kData, kPipe);
    return m;
}

// Engine::Call twice (the second run on published code), both runs' events checked equal; the second returned.
Outcome RunEngine(Mode mode, uint32_t pipe, const Asm& code, const State& init, const char* what) {
    Recorder rec;
    auto m = NewMachine(mode, pipe, rec);
    m->Load(code);
    Outcome out;
    std::vector<Event> first;
    for (int run = 0; run < 2; ++run) {
        rec.events.clear();
        m->Write32(kData, kPipe);
        out.state = init;
        const RunResult r = m->engine->Call(out.state, code.org());
        CHECK_MSG(r.kind == ExitKind::Returned, "%s (%s, pipe %08x): exit %d", what, ModeName(mode), pipe,
                  static_cast<int>(r.kind));
        if (run == 0) first = rec.events;
    }
    std::string diff;
    CHECK_MSG(SameEvents(first, rec.events, &diff), "%s (%s): first and second run differ: %s", what, ModeName(mode),
              diff.c_str());
    out.events = std::move(rec.events);
    return out;
}

Outcome RunReference(const Asm& code, const State& init) {
    Recorder rec;
    auto m = Machine::Create(Mode::Ir);
    m->Load(code);
    m->Write32(kData, kPipe);
    RefTap tap{m->refBus, &rec};
    m->refBus.slowStore = &RefSlowStore;
    m->refBus.user = &tap;
    Outcome out;
    out.state = init;
    CHECK(m->RefCall(out.state, code.org()) == poyo::ir::ExitReason::None);
    out.events = std::move(rec.events);
    return out;
}

// The pipe's contract against the reference for one program: native and IR deliver exactly the reference's merged
// stream (one call per run), the feature off delivers the reference's own per-store stream, states agree.
void CheckProgram(const Asm& code, const State& init, const char* what) {
    const Outcome ref = RunReference(code, init);
    const std::vector<Event> merged = Merge(ref.events);
    std::string diff;
    for (Mode mode : {Mode::Native, Mode::Ir}) {
        const Outcome on = RunEngine(mode, kPipe, code, init, what);
        CHECK_MSG(SameEvents(on.events, merged, &diff), "%s (%s, pipe on): %s", what, ModeName(mode), diff.c_str());
        CHECK_MSG(SameState(on.state, ref.state, &diff), "%s (%s, pipe on): state: %s", what, ModeName(mode),
                  diff.c_str());
        const Outcome off = RunEngine(mode, 0, code, init, what);
        CHECK_MSG(SameEvents(off.events, ref.events, &diff), "%s (%s, pipe off): %s", what, ModeName(mode),
                  diff.c_str());
        CHECK_MSG(SameState(off.state, ref.state, &diff), "%s (%s, pipe off): state: %s", what, ModeName(mode),
                  diff.c_str());
    }
}

}  // namespace

TEST(RuntimePipe_Options) {
    std::string error;
    CHECK(poyo::Engine::Create(PipeOptions(0x80000000u), &error) == nullptr);  // not MMIO
    CHECK(!error.empty());
    CHECK(poyo::Engine::Create(PipeOptions(kPipe), &error) != nullptr);
    CHECK(poyo::Engine::Create(PipeOptions(0x0C008000u), &error) != nullptr);
}

TEST(RuntimePipe_StoreKinds) {
    const State init = Init();
    for (const Kind& k : kKinds) CheckProgram(Program(k.emit), init, k.name);
}

TEST(RuntimePipe_RunTimeGqrs) {
    // psq_st with GQRs from State (assumed at the entry, then dynamic once they changed often enough): each call
    // against the reference, cycling the store types of GQR2 / GQR3.
    const auto emit = [](Asm& a) {
        a.Word(poyo_test::ppc::PsqD(Opcode::PsqSt, 1, r11, 0, 0, 2));
        a.Word(poyo_test::ppc::PsqD(Opcode::PsqSt, 2, r11, 0, 1, 3));
        a.Word(poyo_test::ppc::PsqD(Opcode::PsqSt, 3, r8, 0, 0, 2));  // computed address
        Emit(a, Opcode::Stw, r3, r6, -0x7FF4);
        a.Word(poyo_test::ppc::PsqD(Opcode::PsqSt, 4, r11, 0, 0, 3));
    };
    const Asm code = Program(emit, false);
    static const uint32_t kTypes[] = {0x00000000u, 0x00000204u, 0x00000005u, 0x00000306u, 0x00003E07u, 0x00000001u,
                                      0x00000805u, 0x00000006u};
    for (Mode mode : {Mode::Native, Mode::Ir}) {
        Recorder rec;
        auto m = NewMachine(mode, kPipe, rec);
        m->Load(code);
        for (uint32_t i = 0; i < 24; ++i) {
            State init = Init();
            init.gqr[2] = kTypes[i % 8];
            init.gqr[3] = kTypes[(i * 3 + 1) % 8];
            const Outcome ref = RunReference(code, init);
            rec.events.clear();
            State s = init;
            CHECK(m->engine->Call(s, kCode).kind == ExitKind::Returned);
            std::string diff;
            CHECK_MSG(SameEvents(rec.events, Merge(ref.events), &diff), "%s, call %u: %s", ModeName(mode), i,
                      diff.c_str());
        }
    }
}

namespace {

struct HookCtx {
    poyo::Engine* engine = nullptr;
    Recorder* rec = nullptr;
    bool nested = false;
};

HookResult MarkHook(State& s, void* user) noexcept {
    HookCtx* c = static_cast<HookCtx*>(user);
    c->rec->events.push_back({kMarkHook, {}});
    if (c->nested) {
        // A nested activation on the same State: its pipe bytes are its own run, delivered when it returns.
        const uint32_t lr = s.lr;
        const RunResult r = c->engine->Call(s, kNested);
        if (r.kind != ExitKind::Returned) c->rec->events.push_back({0xDEADu, {}});
        s.lr = lr;
        c->rec->events.push_back({kMarkHookEnd, {}});
    }
    return HookResult::Return;
}

uint64_t MarkTimebase(void* user) noexcept {
    static_cast<Recorder*>(user)->events.push_back({kMarkTimebase, {}});
    return 0x1234;
}

std::vector<uint8_t> Be32(uint32_t v) {
    return {static_cast<uint8_t>(v >> 24), static_cast<uint8_t>(v >> 16), static_cast<uint8_t>(v >> 8),
            static_cast<uint8_t>(v)};
}

std::vector<uint8_t> Cat(std::initializer_list<std::vector<uint8_t>> parts) {
    std::vector<uint8_t> out;
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

}  // namespace

TEST(RuntimePipe_DrainsBeforeTheEmbedderLooks) {
    // Hooks (also one running a nested activation on the same State), the time base and exits see every earlier pipe
    // store delivered.
    for (Mode mode : {Mode::Native, Mode::Ir}) {
        for (bool nested : {false, true}) {
            Recorder rec;
            auto m = NewMachine(mode, kPipe, rec);
            HookCtx ctx{m->engine.get(), &rec, nested};
            m->engine->SetHook(kHooked, &MarkHook, &ctx);
            m->engine->SetTimebase(&MarkTimebase, &rec);
            Asm a(kCode);
            a.Prologue();
            Setup(a, false);
            Emit(a, Opcode::Stw, r3, r6, -0x8000);
            Emit(a, Opcode::Stw, r4, r6, -0x8000);
            a.blTo(kHooked);
            a.lis(r6, static_cast<int16_t>(0xCC01));  // the call clobbered nothing, but reload: a new constant
            Emit(a, Opcode::Stw, r3, r6, -0x8000);
            a.Word(kMftbR5);
            Emit(a, Opcode::Stw, r5, r6, -0x8000);
            a.Epilogue();
            a.Finish();
            m->Load(a);
            Asm n(kNested);
            n.lis(r6, static_cast<int16_t>(0xCC01));
            n.LoadImm(r12, 0xA1A2A3A4u);  // r12: the caller's r3 stays
            Emit(n, Opcode::Stw, r12, r6, -0x8000);
            Emit(n, Opcode::Stw, r12, r6, -0x7FF4);
            Emit(n, Opcode::Stw, r12, r6, -0x8000);
            n.blr();
            n.Finish();
            m->Load(n);
            for (int run = 0; run < 2; ++run) {
                rec.events.clear();
                State s = Init();
                CHECK(m->engine->Call(s, kCode).kind == ExitKind::Returned);
                std::vector<Event> want = {{kPipe, Cat({Be32(0x11223344u), Be32(0x8899AABBu)})}, {kMarkHook, {}}};
                if (nested) {
                    want.push_back({kPipe, Be32(0xA1A2A3A4u)});
                    want.push_back({0xCC00800Cu, Be32(0xA1A2A3A4u)});
                    want.push_back({kPipe, Be32(0xA1A2A3A4u)});
                    want.push_back({kMarkHookEnd, {}});
                }
                want.push_back({kPipe, Be32(0x11223344u)});
                want.push_back({kMarkTimebase, {}});
                want.push_back({kPipe, Be32(0x1234u)});  // delivered when the Call returns
                std::string diff;
                CHECK_MSG(SameEvents(rec.events, want, &diff), "%s, nested %d, run %d: %s", ModeName(mode),
                          nested ? 1 : 0, run, diff.c_str());
            }
            // An exit (sc) from Run: the bytes before it are delivered when Run returns.
            Asm e(kNested + 0x100);
            e.lis(r6, static_cast<int16_t>(0xCC01));
            e.li(r3, 0x77);
            Emit(e, Opcode::Stb, r3, r6, -0x8000);
            e.sc();
            e.Finish();
            m->Load(e);
            rec.events.clear();
            State s = Init();
            CHECK(m->engine->Run(s, kNested + 0x100).kind == ExitKind::Syscall);
            CHECK_EQ(rec.events.size(), 1u);
            CHECK(!rec.events.empty() && rec.events[0].address == kPipe &&
                  rec.events[0].bytes == std::vector<uint8_t>{0x77});
        }
    }
}

TEST(RuntimePipe_Overflow) {
    // p single bytes, then a loop of n stores of `size` counter-valued bytes: the buffer fills at every alignment.
    // Natively and in IR mode the runs are identical (a run drains only when the next store does not fit, so every
    // run but the last is longer than kGatherPipeBufferBytes - size), and their bytes are the reference's.
    constexpr uint32_t kBuf = poyo::kGatherPipeBufferBytes;
    for (uint32_t size : {1u, 2u, 4u, 8u}) {
        for (uint32_t p = 0; p < 8; ++p) {
            const uint32_t n = (2 * kBuf + 100) / size;
            Asm a(kCode);
            Setup(a, false);
            for (uint32_t i = 0; i < p; ++i) {
                a.li(r3, static_cast<int32_t>(0x50 + i));
                Emit(a, Opcode::Stb, r3, r6, -0x8000);
            }
            a.LoadImm(r12, kScratch);
            a.LoadImm(r4, 0x01020304u);
            a.LoadImm(r5, 0x0A0B0C0Du);
            a.LoadImm(r3, n);
            a.mtctr(r3);
            const int loop = a.Label();
            a.Bind(loop);
            switch (size) {
                case 1: Emit(a, Opcode::Stb, r4, r6, -0x8000); break;
                case 2: Emit(a, Opcode::Sth, r4, r6, -0x8000); break;
                case 4: Emit(a, Opcode::Stw, r4, r6, -0x8000); break;
                default:
                    a.stw(r4, 0, r12);
                    a.stw(r5, 4, r12);
                    Emit(a, Opcode::Lfd, 1, r12, 0);
                    Emit(a, Opcode::Stfd, 1, r6, -0x8000);
                    a.addi(r5, r5, 7);
                    break;
            }
            a.addi(r4, r4, 0x101);
            a.bdnz(loop);
            a.blr();
            a.Finish();
            const State init = Init();
            const Outcome ref = RunReference(a, init);
            const std::vector<Event> merged = Merge(ref.events);
            REQUIRE(merged.size() == 1);
            std::vector<std::vector<Event>> runs;
            for (Mode mode : {Mode::Native, Mode::Ir}) {
                const Outcome o = RunEngine(mode, kPipe, a, init, "overflow");
                std::vector<uint8_t> all;
                bool sizes = true;
                for (size_t i = 0; i < o.events.size(); ++i) {
                    const Event& e = o.events[i];
                    CHECK(e.address == kPipe);
                    all.insert(all.end(), e.bytes.begin(), e.bytes.end());
                    sizes &= e.bytes.size() <= kBuf && (i + 1 == o.events.size() || e.bytes.size() > kBuf - size);
                }
                CHECK_MSG(sizes, "size %u, prefix %u (%s): run sizes", size, p, ModeName(mode));
                CHECK_MSG(all == merged[0].bytes, "size %u, prefix %u (%s): bytes differ from the reference", size, p,
                          ModeName(mode));
                CHECK(o.events.size() >= 2);
                runs.push_back(o.events);
            }
            std::string diff;
            CHECK_MSG(SameEvents(runs[0], runs[1], &diff), "size %u, prefix %u: native and IR runs differ: %s", size, p,
                      diff.c_str());
        }
    }
}

TEST(RuntimePipe_Precompile) {
    if (!Machine::Create(Mode::Native)->native) return;
    // One program holding every kind (constant and computed pipe stores, other MMIO between them).
    const auto emitAll = [](Asm& a) {
        for (const Kind& k : kKinds)
            if (std::strcmp(k.name, "update") != 0) k.emit(a);  // "update" moves r6: last
        kKinds[8].emit(a);
    };
    REQUIRE(std::strcmp(kKinds[8].name, "update") == 0);
    const Asm code = Program(emitAll);
    const State init = Init();
    const Outcome ref = RunReference(code, init);
    const std::vector<Event> merged = Merge(ref.events);
    const auto run = [&](poyo::Engine& e, Recorder& rec, const std::vector<Event>& want, const char* what) {
        rec.events.clear();
        State s = init;
        CHECK(e.Call(s, kCode).kind == ExitKind::Returned);
        std::string diff;
        CHECK_MSG(SameEvents(rec.events, want, &diff), "%s: %s", what, diff.c_str());
        CHECK_MSG(SameState(s, ref.state, &diff), "%s: state: %s", what, diff.c_str());
    };
    {  // Precompile workers with the pipe on: portable staged records execute identically
        Recorder rec;
        auto m = NewMachine(Mode::Native, kPipe, rec, PrecompileOptions(2));
        m->Load(code);
        const uint32_t pc = kCode;
        m->engine->Precompile(&pc, 1);
        m->engine->WaitForPrecompile();
        const auto before = m->stats();
        run(*m->engine, rec, merged, "precompiled, pipe on");
        CHECK_EQ(m->stats().nativeRegions, before.nativeRegions);
        const poyo::CompileStats st = m->engine->GetCompileStats();
        CHECK(st.precompiled >= 1);
    }
    {  // Precompile workers with the pipe off: per-store calls
        Recorder rec;
        auto m = NewMachine(Mode::Native, 0, rec, PrecompileOptions(2));
        m->Load(code);
        const uint32_t pc = kCode;
        m->engine->Precompile(&pc, 1);
        m->engine->WaitForPrecompile();
        run(*m->engine, rec, ref.events, "precompiled, pipe off");
    }
}
