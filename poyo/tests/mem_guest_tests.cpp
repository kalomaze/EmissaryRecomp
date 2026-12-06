// GuestMemory: MEM1 aliasing, zero-reading space, store policy, code map, dispatch table, host copies, granule
// independence, protections.
#include "harness.h"
#include "mem_test_util.h"

#include "mem/guest_memory.h"

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using poyo::Bus;
using poyo::GuestMemory;
namespace layout = poyo::layout;

namespace {

std::unique_ptr<GuestMemory> Make(uint64_t simulatedGranule = 0) {
    std::string error;
    GuestMemory::Options options;
    options.simulatedGranule = simulatedGranule;
    auto memory = GuestMemory::Create(options, &error);
    if (!memory) std::fprintf(stderr, "GuestMemory::Create failed: %s\n", error.c_str());
    return memory;
}

// A Bus whose slow path counts calls and then performs the raw store.
struct SlowCounter {
    GuestMemory* memory;
    int calls = 0;
    static void Store(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
        auto* self = static_cast<SlowCounter*>(user);
        ++self->calls;
        GuestMemory::SlowStoreRaw(self->memory, address, bytes, size);
    }
};

constexpr uint32_t kMem1Views[] = {0x80000000u, 0x82000000u, 0x84000000u, 0x86000000u,
                                   0xC0000000u, 0xC2000000u, 0xC6000000u, 0x00000000u, 0x06000000u};

}  // namespace

TEST(mem_guest_create_and_page_size) {
    const size_t page = GuestMemory::PageSize();
    CHECK(page >= 4096 && (page & (page - 1)) == 0);
    CHECK(GuestMemory::MapGranularity() >= page);
    auto memory = Make();
    REQUIRE(memory);
    CHECK(memory->base() != nullptr);
    CHECK(memory->granule() >= page);
}

TEST(mem_guest_mem1_aliases) {
    auto memory = Make();
    REQUIRE(memory);
    Bus bus = memory->MakeBus();
    uint32_t value = 0x11000000u;
    for (uint32_t writer : kMem1Views) {
        for (uint32_t offset : {0x00000000u, 0x00001234u, 0x0148B5C8u, 0x01FFFFFCu}) {
            ++value;
            poyo::BusWrite32(bus, writer + offset, value);
            for (uint32_t reader : kMem1Views) {
                CHECK_MSG(poyo::BusRead32(bus, reader + offset) == value, "wrote via %08x, read via %08x",
                          writer + offset, reader + offset);
            }
        }
    }
    // A store through a mirror marks the canonical dirty byte (the dirty map's MEM1 part is aliased too).
    std::memset(memory->DirtyMap(), 0, poyo::kDirtyMem1Bytes);
    poyo::BusWrite8(bus, 0x84000040u, 7);
    CHECK_EQ(memory->DirtyMap()[1], 1u);
    CHECK_EQ(memory->DirtyMap()[(0x02000040u >> 6)], 1u);
    poyo::BusWrite8(bus, 0x87FFFFC0u, 7);
    CHECK_EQ(memory->DirtyMap()[(0x01FFFFC0u >> 6)], 1u);
    // P+'s online read: 0x8348B5C8 sees MEM1 at 0x0148B5C8.
    poyo::BusWrite32(bus, 0x8148B5C8u, 0xCAFEF00Du);
    CHECK_EQ(poyo::BusRead32(bus, 0x8348B5C8u), 0xCAFEF00Du);
}

TEST(mem_guest_mem2_and_locked_cache) {
    auto memory = Make();
    REQUIRE(memory);
    Bus bus = memory->MakeBus();
    poyo::BusWrite64(bus, 0x90000000u, 0x0102030405060708ull);
    CHECK_EQ(poyo::BusRead64(bus, 0xD0000000u), 0x0102030405060708ull);
    CHECK_EQ(poyo::BusRead64(bus, 0x10000000u), 0x0102030405060708ull);
    poyo::BusWrite32(bus, 0x94FFFFFCu, 0xA5A5A5A5u);  // the 16 MiB host tail's last word
    CHECK_EQ(poyo::BusRead32(bus, 0x94FFFFFCu), 0xA5A5A5A5u);
    CHECK_EQ(poyo::BusRead32(bus, 0x92FFFFFCu), 0u);  // MEM2 is not mirrored
    poyo::BusWrite32(bus, 0xE0000000u, 0x12345678u);
    poyo::BusWrite32(bus, 0xE003FFFCu, 0x9ABCDEF0u);
    CHECK_EQ(poyo::BusRead32(bus, 0xE0000000u), 0x12345678u);
    CHECK_EQ(poyo::BusRead32(bus, 0xE003FFFCu), 0x9ABCDEF0u);
}

TEST(mem_guest_unbacked_space_reads_zero_and_is_slow) {
    auto memory = Make();
    REQUIRE(memory);
    Bus bus = memory->MakeBus();
    // Every MiB of unbacked window, plus the edges of each hole.
    std::vector<uint32_t> probes = {0x88000000u, 0x8FFFFFFCu, 0x95000000u, 0x9FFFFFFCu,
                                    0xE0040000u, 0xFFFFFFFCu, 0xBFFFFFFCu, 0x48000000u};
    for (uint32_t o = 0; o < 0x40000000u; o += 0x100000u)
        if (!poyo::guest::IsRam(o)) probes.push_back(0x80000000u + o + 0x7FFC);
    uint32_t nonzero = 0, notSlow = 0;
    for (uint32_t a : probes) {
        nonzero += poyo::BusRead32(bus, a) != 0;
        notSlow += (memory->Policy(a) & layout::kPolicySlow) == 0;
    }
    CHECK_EQ(nonzero, 0u);
    CHECK_EQ(notSlow, 0u);
    // Plain stores there go to the slow path, which drops them.
    SlowCounter counter{memory.get()};
    bus.slowStore = &SlowCounter::Store;
    bus.user = &counter;
    poyo::BusWrite32(bus, 0x88000000u, 0xFFFFFFFFu);
    poyo::BusWrite32(bus, 0xE0040000u, 0xFFFFFFFFu);
    CHECK_EQ(counter.calls, 2);
    CHECK_EQ(poyo::BusRead32(bus, 0x88000000u), 0u);
    // RAM pages are plain: no slow path.
    poyo::BusWrite32(bus, 0x80003000u, 1);
    poyo::BusWrite32(bus, 0x86003000u, 1);
    poyo::BusWrite32(bus, 0x94FFF000u, 1);
    CHECK_EQ(counter.calls, 2);
    // Every policy byte: RAM exactly where the banks are.
    uint32_t wrong = 0;
    for (uint32_t page = 0; page < layout::kPolicySize; ++page) {
        const bool ram = poyo::guest::IsRam(page << layout::kPolicyShift);
        wrong += memory->PolicyMap()[page] != (ram ? 0 : layout::kPolicySlow);
    }
    CHECK_EQ(wrong, 0u);
}

TEST(mem_guest_policy) {
    auto memory = Make();
    REQUIRE(memory);
    // MEM1 pages: every copy.
    memory->SetPolicy(0x80001FFEu, 4, layout::kPolicyCode);  // straddles pages 1 and 2
    for (uint32_t copy : {0x80000000u, 0x82000000u, 0x84000000u, 0x86000000u}) {
        CHECK_EQ(memory->Policy(copy + 0x1000u), layout::kPolicyCode);
        CHECK_EQ(memory->Policy(copy + 0x2000u), layout::kPolicyCode);
        CHECK_EQ(memory->Policy(copy + 0x3000u), 0u);
        CHECK_EQ(memory->Policy(copy + 0x0FFFu), 0u);
    }
    CHECK(memory->AnyPolicy(0x86000000u, 0x2000u, layout::kPolicyCode));
    CHECK(!memory->AnyPolicy(0x86000000u, 0x1000u, layout::kPolicyCode));
    memory->ClearPolicy(0xC2001000u, 1, layout::kPolicyCode);  // through an alias
    CHECK_EQ(memory->Policy(0x80001000u), 0u);
    CHECK_EQ(memory->Policy(0x80002000u), layout::kPolicyCode);
    memory->ClearPolicy(0x80002000u, 0x1000u, layout::kPolicyCode);
    // MEM2: one copy only.
    memory->SetPolicy(0x90004000u, 0x2000u, layout::kPolicySlow | layout::kPolicyCode);
    CHECK_EQ(memory->Policy(0x90004000u), layout::kPolicySlow | layout::kPolicyCode);
    CHECK_EQ(memory->Policy(0x90005FFFu), layout::kPolicySlow | layout::kPolicyCode);
    CHECK_EQ(memory->Policy(0x90006000u), 0u);
    memory->ClearPolicy(0x90004000u, 0x2000u, layout::kPolicySlow);
    CHECK_EQ(memory->Policy(0x90004000u), layout::kPolicyCode);
    // Unbacked pages keep kPolicySlow whatever is cleared; a range crossing out of RAM.
    memory->ClearPolicy(0x87FFF000u, 0x2000u, 0xFF);
    CHECK_EQ(memory->Policy(0x87FFF000u), 0u);
    CHECK_EQ(memory->Policy(0x88000000u), layout::kPolicySlow);
    memory->SetPolicy(0x88000000u, 4, layout::kPolicyCode);
    CHECK_EQ(memory->Policy(0x88000000u), layout::kPolicySlow | layout::kPolicyCode);
    memory->ClearPolicy(0x88000000u, 4, 0xFF);
    CHECK_EQ(memory->Policy(0x88000000u), layout::kPolicySlow);
    // A store to a code page takes the slow path, through any copy.
    memory->SetPolicy(0x80010000u, 4, layout::kPolicyCode);
    Bus bus = memory->MakeBus();
    SlowCounter counter{memory.get()};
    bus.slowStore = &SlowCounter::Store;
    bus.user = &counter;
    poyo::BusWrite32(bus, 0x84010010u, 0x60000000u);
    CHECK_EQ(counter.calls, 1);
    CHECK_EQ(poyo::BusRead32(bus, 0x80010010u), 0x60000000u);
}

TEST(mem_guest_code_map) {
    auto memory = Make();
    REQUIRE(memory);
    memory->MarkCode(0x80001000u, 8);
    CHECK(memory->TestCode(0x80001000u, 4));
    CHECK(memory->TestCode(0x82001004u, 4));  // canonicalized
    CHECK(memory->TestCode(0x00001006u, 1));
    CHECK(!memory->TestCode(0x80001008u, 4));
    CHECK(!memory->TestCode(0x80000FFCu, 4));
    CHECK(memory->TestCode(0x80000FFEu, 4));  // touches word 0x80001000
    memory->ClearCode(0xC6001004u, 4);
    CHECK(memory->TestCode(0x80001000u, 4));
    CHECK(!memory->TestCode(0x80001004u, 4));
    memory->ClearCode(0x80001000u, 4);
    // A range crossing MEM1's end wraps to its start (copy 0's end is copy 1's start, the same bytes as 0).
    memory->MarkCode(0x81FFFFFCu, 8);
    CHECK(memory->TestCode(0x80000000u, 4));
    CHECK(memory->TestCode(0x81FFFFFCu, 4));
    memory->ClearCode(0x80000000u, 4);
    memory->ClearCode(0x81FFFFFCu, 4);

    // Random ranges against a bit-per-word model over 64 KiB of MEM2.
    mem_test::Rng rng(poyo_test::Seed());
    constexpr uint32_t kBase = 0x90100000u, kWords = 0x4000u;
    std::vector<uint8_t> model(kWords, 0);
    uint32_t mismatches = 0;
    for (int step = 0; step < 4000; ++step) {
        const uint32_t start = rng.Below(kWords * 4 - 64);
        const uint32_t size = 1 + rng.Below(rng.Below(4) == 0 ? 2000 : 40);
        if (start + size > kWords * 4) continue;
        const uint32_t first = start / 4, end = (start + size - 1) / 4 + 1;
        const int op = static_cast<int>(rng.Below(3));
        if (op == 0) {
            memory->MarkCode(kBase + start, size);
            for (uint32_t w = first; w < end; ++w) model[w] = 1;
        } else if (op == 1) {
            memory->ClearCode(kBase + start, size);
            for (uint32_t w = first; w < end; ++w) model[w] = 0;
        } else {
            bool expect = false;
            for (uint32_t w = first; w < end; ++w) expect |= model[w] != 0;
            mismatches += memory->TestCode(kBase + start, size) != expect;
        }
    }
    for (uint32_t w = 0; w < kWords; ++w) mismatches += memory->TestCode(kBase + w * 4, 4) != (model[w] != 0);
    CHECK_EQ(mismatches, 0u);
    CHECK(!memory->TestCode(kBase - 4, 4));
    CHECK(!memory->TestCode(kBase + kWords * 4, 4));
}

TEST(mem_guest_dispatch_table) {
    auto memory = Make();
    REQUIRE(memory);
    // Zero (the compile stub) everywhere, banks or not.
    uint32_t nonzero = 0;
    for (uint32_t o = 0; o < 0x40000000u; o += 0x40000u) nonzero += *memory->DispatchEntry(0x80000000u + o + 0x1F0) != 0;
    CHECK_EQ(nonzero, 0u);
    CHECK_EQ(*memory->DispatchEntry(0xFFFFFFFCu), 0u);
    // Bank entries are writable and not aliased between MEM1's copies.
    *memory->DispatchEntry(0x80003100u) = 0x40;
    *memory->DispatchEntry(0x94FFFFFCu) = 0x80;
    *memory->DispatchEntry(0xE003FFFCu) = 0xC0;
    CHECK_EQ(*memory->DispatchEntry(0x80003100u), 0x40u);
    CHECK_EQ(*memory->DispatchEntry(0xC0003100u), 0x40u);  // the uncached view folds onto the same entry
    CHECK_EQ(*memory->DispatchEntry(0x82003100u), 0u);
    CHECK_EQ(*memory->DispatchEntry(0x94FFFFFCu), 0x80u);
    CHECK_EQ(*memory->DispatchEntry(0xE003FFFCu), 0xC0u);
    CHECK(memory->DispatchEntry(0x80000004u) - memory->DispatchEntry(0x80000000u) == 1);
    // The entry sits exactly where layout.h puts it.
    CHECK(reinterpret_cast<uint8_t*>(memory->DispatchEntry(0x90000010u)) ==
          memory->base() + layout::kDispatchOffset + 0x10000010);
}

TEST(mem_guest_host_copies) {
    auto memory = Make();
    REQUIRE(memory);
    uint8_t* dirty = memory->DirtyMap();
    std::vector<uint8_t> bytes(4096);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(i * 7 + 1);
    // Across MEM1's end: canonical wraps to its start (one more copy follows).
    CHECK_EQ(memory->Write(0x81FFFFF0u, bytes.data(), 32), 32u);
    uint8_t back[32];
    memory->Read(0x83FFFFF0u, back, 32);
    CHECK(std::memcmp(back, bytes.data(), 32) == 0);
    memory->Read(0x80000000u, back, 16);
    CHECK(std::memcmp(back, bytes.data() + 16, 16) == 0);
    CHECK_EQ(dirty[0x01FFFFC0u >> 6], 1u);
    CHECK_EQ(dirty[0], 1u);
    // Out of the last copy into unbacked space: only the RAM part lands.
    CHECK_EQ(memory->Write(0x87FFFFF8u, bytes.data(), 16), 8u);
    memory->Read(0x87FFFFF8u, back, 16);
    CHECK(std::memcmp(back, bytes.data(), 8) == 0);
    for (int i = 8; i < 16; ++i) CHECK_EQ(back[i], 0u);
    // Fully unbacked: nothing.
    CHECK_EQ(memory->Write(0xA8000000u, bytes.data(), 64), 0u);
    // A large DMA into MEM2 marks every block.
    std::memset(dirty + (0x10000000u >> 6), 0, 4096);
    CHECK_EQ(memory->Write(0x90000020u, bytes.data(), 4096), 4096u);
    uint32_t marked = 0;
    for (uint32_t b = 0; b < 4096 / 64 + 2; ++b) marked += dirty[(0x10000000u >> 6) + b];
    CHECK_EQ(marked, 4096u / 64 + 1);  // 0x20..0x101F touches 65 blocks
    std::vector<uint8_t> big(4096);
    memory->Read(0x90000020u, big.data(), 4096);
    CHECK(big == bytes);
    CHECK_EQ(memory->Fill(0xE0000010u, 0xAB, 100), 100u);
    memory->Read(0xE0000010u, back, 1);
    CHECK_EQ(back[0], 0xABu);
    // Reads wrap at the end of the address space without faulting.
    uint8_t wrap[8];
    memory->Read(0xFFFFFFFCu, wrap, 8);
}

TEST(mem_guest_granule_independence) {
    // The layout must work at 16 KiB and 64 KiB pages; a 1 MiB granule must be refused (the 64 KiB guard).
    for (uint64_t granule : {uint64_t{16} << 10, uint64_t{64} << 10}) {
        auto memory = Make(granule);
        REQUIRE(memory);
        CHECK(memory->granule() >= granule);
        Bus bus = memory->MakeBus();
        poyo::BusWrite32(bus, 0x86000100u, 0x5A5A5A5Au);
        CHECK_EQ(poyo::BusRead32(bus, 0x80000100u), 0x5A5A5A5Au);
    }
    std::string error;
    GuestMemory::Options options;
    options.simulatedGranule = uint64_t{1} << 20;
    auto refused = GuestMemory::Create(options, &error);
    CHECK(!refused);
    CHECK(!error.empty());
}

TEST(mem_guest_instances_are_independent) {
    auto a = Make();
    auto b = Make();
    REQUIRE(a && b);
    Bus busA = a->MakeBus(), busB = b->MakeBus();
    poyo::BusWrite32(busA, 0x80000010u, 1);
    poyo::BusWrite32(busB, 0x80000010u, 2);
    CHECK_EQ(poyo::BusRead32(busA, 0x82000010u), 1u);
    CHECK_EQ(poyo::BusRead32(busB, 0x82000010u), 2u);
    a->SetPolicy(0x80000000u, 4, layout::kPolicyCode);
    CHECK_EQ(b->Policy(0x80000000u), 0u);
}

TEST(mem_guest_protections) {
    auto memory = Make();
    REQUIRE(memory);
    uint8_t* base = memory->base();
#if defined(_WIN32)
    const auto protect = [](const void* p) {
        MEMORY_BASIC_INFORMATION info{};
        VirtualQuery(p, &info, sizeof info);
        return info.State == MEM_COMMIT ? info.Protect : 0u;
    };
    CHECK_EQ(protect(base + 0x08000000u), static_cast<DWORD>(PAGE_READONLY));   // unbacked window
    CHECK_EQ(protect(base + 0x3FFF0000u), static_cast<DWORD>(PAGE_READONLY));
    CHECK_EQ(protect(base + layout::kDispatchOffset + 0x30000000), static_cast<DWORD>(PAGE_READONLY));
    CHECK_EQ(protect(base + layout::kDispatchOffset + 0x10000000), static_cast<DWORD>(PAGE_READWRITE));
    CHECK_EQ(protect(base + 0x00000000u), static_cast<DWORD>(PAGE_READWRITE));
    CHECK_EQ(protect(base + 0x06000000u), static_cast<DWORD>(PAGE_READWRITE));
    CHECK_EQ(protect(base + layout::kWindowSize), static_cast<DWORD>(PAGE_READONLY));  // wrap-mirror of MEM1[0..64 KiB)
    CHECK_EQ(protect(base + layout::kDirtyOffset + 0x100000), static_cast<DWORD>(PAGE_READWRITE));
    CHECK_EQ(protect(base + layout::kCodeMapOffset), static_cast<DWORD>(PAGE_READWRITE));
#else
    using mem_test::Probe;
    using mem_test::RunsWithoutFault;
    volatile uint8_t* v = base;
    CHECK(RunsWithoutFault([&] { (void)v[0x08000000u]; (void)v[0x3FFFFFFFu]; }) == Probe::Ok);
    CHECK(RunsWithoutFault([&] { v[0x08000000u] = 1; }) == Probe::Faulted);     // unbacked window: read-only
    CHECK(RunsWithoutFault([&] { v[0x20040000u] = 1; }) == Probe::Faulted);
    v[0] = 0x5Au;
    v[layout::kGuardSize - 1] = 0xA5u;
    CHECK(RunsWithoutFault([&] {
              CHECK_EQ(v[layout::kWindowSize], 0x5Au);
              CHECK_EQ(v[layout::kWindowSize + layout::kGuardSize - 1], 0xA5u);
          }) == Probe::Ok);
    CHECK(RunsWithoutFault([&] { v[layout::kWindowSize] = 1; }) == Probe::Faulted);  // wrap-mirror is read-only
    CHECK(RunsWithoutFault([&] { v[layout::kWindowSize + layout::kGuardSize - 1] = 1; }) == Probe::Faulted);
    CHECK(RunsWithoutFault([&] { v[layout::kDispatchOffset + 0x30000000] = 1; }) == Probe::Faulted);
    CHECK(RunsWithoutFault([&] { (void)v[layout::kDispatchOffset + 0x30000000]; }) == Probe::Ok);
    CHECK(RunsWithoutFault([&] { v[layout::kDispatchOffset + 0x04000000] = 1; v[layout::kCodeMapOffset] = 1; }) ==
          Probe::Ok);
#endif
}
