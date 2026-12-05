// The MMIO window (layout.h kMmioOffset): guest stores of every size and form reach Engine::SetStoreHandler with the
// exact bytes, from compiled code (constant and computed addresses, inline fast path and the store stub), the IR
// interpreter and the reference interpreter's fallbacks (stswi), dcbz included; guest loads read the backing the
// embedder writes (GuestMemory::MmioHost); nothing lands in the backing, the dirty map or a snapshot.
#include "harness.h"
#include "runtime_test_util.h"

#include "mem/guest_map.h"
#include "mem/layout.h"
#include "poyo/engine.h"

#include <cstring>
#include <vector>

using namespace rt_test;
using poyo::ExitKind;
using poyo::RunResult;
using poyo::State;
using poyo::isa::Opcode;
namespace layout = poyo::layout;

namespace {

constexpr uint32_t kCode = 0x80020000u;
constexpr uint32_t kData = 0x80030000u;
constexpr uint32_t kFifo = 0xCC008000u;

std::vector<uint8_t> Be(uint64_t v, uint32_t size) {
    std::vector<uint8_t> b(size);
    for (uint32_t i = 0; i < size; ++i) b[i] = static_cast<uint8_t>(v >> (8 * (size - 1 - i)));
    return b;
}

void Emit(Asm& a, Opcode op, uint32_t s, uint32_t ra, int32_t d) { a.Word(poyo_test::ppc::DForm(op, s, ra, d)); }
void EmitX(Asm& a, Opcode op, uint32_t s, uint32_t ra, uint32_t rb) { a.Word(poyo_test::ppc::XForm(op, s, ra, rb)); }

}  // namespace

TEST(RuntimeMmio_WindowLayout) {
    std::string error;
    auto mem = poyo::GuestMemory::Create(&error);
    REQUIRE(mem);
    CHECK(poyo::guest::IsMmio(0xCC000000u) && poyo::guest::IsMmio(0xCD800000u) &&
          poyo::guest::IsMmio(0x0DFFFFFFu) && !poyo::guest::IsMmio(0xCE000000u));
    // Backed, reading zero, every page slow, the host pointer the same for every view.
    CHECK(mem->MmioHost(0xCC008000u) != nullptr);
    CHECK(mem->MmioHost(0xCC008000u) == mem->MmioHost(0x8C008000u));
    CHECK(mem->MmioHost(0xCC008000u) == mem->MmioHost(0x0C008000u));
    CHECK(mem->MmioHost(0xCBFFFFFCu) == nullptr);
    CHECK(mem->MmioHost(0x80000000u) == nullptr);
    uint32_t slow = 0;
    for (uint32_t a = layout::kMmioOffset; a < layout::kMmioOffset + layout::kMmioSize; a += 1u << layout::kPolicyShift)
        slow += (mem->Policy(a) & layout::kPolicySlow) != 0;
    CHECK_EQ(slow, layout::kMmioSize >> layout::kPolicyShift);
    std::memcpy(mem->MmioHost(0xCD800010u), "\x12\x34\x56\x78", 4);
    uint32_t v = 0;
    mem->Read(0xCD800010u, &v, 4);
    CHECK_EQ(poyo::Bswap32(v), 0x12345678u);
    CHECK_EQ(poyo::BusRead32(mem->MakeBus(), 0x0D800010u), 0x12345678u);
    // Host writes through GuestMemory::Write never reach it (not RAM).
    CHECK_EQ(mem->Write(0xCC008000u, "abcd", 4), 0u);
    CHECK_EQ(mem->MmioHost(0xCC008000u)[0], 0u);
}

TEST(RuntimeMmio_StoresReachTheHandler) {
    ForBothModes([](Mode mode) {
        auto m = Machine::Create(mode);
        Recorder rec;
        m->engine->SetStoreHandler(&Recorder::Callback, &rec);
        // Register values the guest loads: written by the embedder into the backing.
        std::memcpy(m->mem().MmioHost(0xCC003000u), "\xDE\xAD\xBE\xEF", 4);
        std::memcpy(m->mem().MmioHost(0xCD806000u), "\x01\x02\x03\x04\x05\x06\x07\x08", 8);
        m->Write32(kData, kFifo);  // a FIFO pointer loaded from memory: a computed address
        Asm a(kCode);
        a.LoadImm(r3, 0x11223344u);
        a.LoadImm(r4, 0x55667788u);
        a.lis(r6, static_cast<int16_t>(0xCC01));  // r6 = 0xCC010000: constant addresses -0x8000(r6) = the FIFO
        Emit(a, Opcode::Stb, r3, r6, -0x8000);
        Emit(a, Opcode::Sth, r3, r6, -0x8000);
        Emit(a, Opcode::Stw, r3, r6, -0x8000);
        Emit(a, Opcode::Stfd, 1, r6, -0x8000);
        a.LoadImm(r7, kData);
        a.lwz(r8, 0, r7);                        // r8 = 0xCC008000, unknown to the compiler
        Emit(a, Opcode::Stw, r4, r8, 0);
        Emit(a, Opcode::Stw, r4, r8, 1);         // unaligned (the store stub)
        Emit(a, Opcode::Sth, r4, r8, 3);         // unaligned halfword
        EmitX(a, Opcode::Stwbrx, r3, 0, r8);     // byte-reversed
        a.addi(r9, r8, 0x25);
        EmitX(a, Opcode::Dcbz, 0, 0, r9);        // the line at 0xCC008020
        EmitX(a, Opcode::Stswi, r3, r8, 3);      // a reference-interpreter fallback (3 bytes of r3)
        a.LoadImm(r10, 0xCD800004u);
        a.stw(r3, 0, r10);                       // Hollywood
        a.LoadImm(r10, 0x0C001000u);
        a.stw(r4, 0, r10);                       // the physical view
        a.LoadImm(r10, 0xCC003000u);
        a.lwz(r11, 0, r10);                      // a register value
        a.LoadImm(r10, 0x8D806000u);
        Emit(a, Opcode::Lfd, 2, r10, 0);         // 8 bytes through the cached view
        a.stw(r3, 4, r7);                        // and a RAM store
        a.blr();
        a.Finish();
        m->Load(a);
        State s = NewState();
        s.fpr[1].ps0 = 0x0123456789ABCDEFull;
        poyo::GuestMemory& mem = m->mem();
        std::memset(mem.DirtyMap(), 0, 1u << 20);  // MEM1's first MiB of dirty bytes, MMIO's dirty bytes below
        std::memset(mem.DirtyMap() + (layout::kMmioOffset >> layout::kDirtyShift), 0,
                    layout::kMmioSize >> layout::kDirtyShift);
        for (int run = 0; run < 2; ++run) {  // the second run: everything compiled and published
            rec.events.clear();
            const RunResult r = m->engine->Call(s, kCode);
            CHECK(r.kind == ExitKind::Returned);
            const std::vector<StoreEvent> want = {
                {kFifo, Be(0x44, 1)},
                {kFifo, Be(0x3344, 2)},
                {kFifo, Be(0x11223344u, 4)},
                {kFifo, Be(0x0123456789ABCDEFull, 8)},
                {kFifo, Be(0x55667788u, 4)},
                {kFifo + 1, Be(0x55667788u, 4)},
                {kFifo + 3, Be(0x7788, 2)},
                {kFifo, Be(0x44332211u, 4)},
                {kFifo + 0x20, std::vector<uint8_t>(32, 0)},
                {kFifo, Be(0x11223300u, 4)},  // stswi: Dolphin's aligned word write merging the backing's byte
                {0xCD800004u, Be(0x11223344u, 4)},
                {0x0C001000u, Be(0x55667788u, 4)},
            };
            CHECK_EQ(rec.events.size(), want.size());
            for (size_t i = 0; i < want.size() && i < rec.events.size(); ++i) {
                CHECK_MSG(rec.events[i].address == want[i].address && rec.events[i].bytes == want[i].bytes,
                          "store %zu: address %08x size %zu (want %08x size %zu)", i, rec.events[i].address,
                          rec.events[i].bytes.size(), want[i].address, want[i].bytes.size());
            }
            CHECK_EQ(s.gpr[11], 0xDEADBEEFu);
            CHECK_EQ(s.fpr[2].ps0, 0x0102030405060708ull);
        }
        // Nothing landed in the backing, no dirty mark in the window, the RAM store still marked.
        uint32_t backing = 0;
        for (uint32_t i = 0; i < 0x40; ++i) backing |= mem.MmioHost(kFifo)[i];
        CHECK_EQ(backing, 0u);
        CHECK_EQ(mem.MmioHost(0xCD800004u)[0], 0u);
        uint32_t marks = 0;
        for (uint32_t i = 0; i < (layout::kMmioSize >> layout::kDirtyShift); ++i)
            marks += mem.DirtyMap()[(layout::kMmioOffset >> layout::kDirtyShift) + i];
        CHECK_EQ(marks, 0u);
        CHECK_EQ(mem.DirtyMap()[((kData + 4) & layout::kWindowMask) >> layout::kDirtyShift], 1u);
        CHECK_EQ(m->Read32(kData + 4), 0x11223344u);
        // Without a handler: dropped.
        m->engine->SetStoreHandler(nullptr, nullptr);
        rec.events.clear();
        m->Write32(kData, kFifo);
        CHECK(m->engine->Call(s, kCode).kind == ExitKind::Returned);
        CHECK(rec.events.empty());
        CHECK_EQ(mem.MmioHost(kFifo)[0], 0u);
    });
}
