// ExecMemory: allocation, W^X (the executable view is not writable, the writable view not executable, the data arena
// not executable), execution of code written through the writable view, reach, and cross-thread publication
// (release / acquire, TSan-checked).
#include "harness.h"
#include "mem_test_util.h"

#include "base/base.h"
#include "mem/exec_memory.h"
#include "mem/guest_memory.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using poyo::ExecMemory;

namespace {

using Fn = uint32_t (*)();

// The smallest function returning `value` (< 0x10000 on AArch64).
size_t EmitReturn(uint8_t* out, uint32_t value) {
#if POYO_HOST_X64
    out[0] = 0xB8;  // mov eax, imm32
    std::memcpy(out + 1, &value, 4);
    out[5] = 0xC3;  // ret
    return 6;
#else
    const uint32_t movz = 0x52800000u | ((value & 0xFFFFu) << 5);  // movz w0, #value
    const uint32_t ret = 0xD65F03C0u;
    std::memcpy(out, &movz, 4);
    std::memcpy(out + 4, &ret, 4);
    return 8;
#endif
}

uint32_t EmitFunction(ExecMemory& exec, uint32_t value) {
    const uint32_t offset = exec.AllocCode(16, 16);
    if (offset == ExecMemory::kNoSpace) return offset;
    exec.BeginWrite();
    const size_t size = EmitReturn(exec.Writable(offset), value);
    exec.Publish(offset, size);
    return offset;
}

// UBSan's -fsanitize=function reads a signature word in front of every indirect call target; JIT code has none (and
// at offset 0 the bytes in front are unmapped).
__attribute__((no_sanitize("function"))) uint32_t Call(const ExecMemory& exec, uint32_t offset) {
    return reinterpret_cast<Fn>(const_cast<uint8_t*>(exec.Executable(offset)))();
}

#if defined(__linux__)
__attribute__((no_sanitize("function"))) uint32_t CallRaw(const uint8_t* code) {
    return reinterpret_cast<Fn>(const_cast<uint8_t*>(code))();
}
#endif

std::unique_ptr<ExecMemory> Make(uint64_t code, uint64_t data) {
    std::string error;
    auto exec = ExecMemory::Create(code, data, &error);
    if (!exec) std::fprintf(stderr, "ExecMemory::Create failed: %s\n", error.c_str());
    return exec;
}

#if defined(__linux__)
// The permission string ("r-xs") of the /proc/self/maps line holding p.
std::string MapsPerms(const void* p) {
    FILE* f = std::fopen("/proc/self/maps", "r");
    if (!f) return "";
    char line[512];
    std::string perms;
    const uintptr_t at = reinterpret_cast<uintptr_t>(p);
    while (std::fgets(line, sizeof line, f)) {
        unsigned long long lo = 0, hi = 0;
        char pr[8] = {};
        if (std::sscanf(line, "%llx-%llx %7s", &lo, &hi, pr) == 3 && at >= lo && at < hi) {
            perms = pr;
            break;
        }
    }
    std::fclose(f);
    return perms;
}
#endif

}  // namespace

TEST(mem_exec_alloc) {
    auto exec = Make(1 << 20, 1 << 20);
    REQUIRE(exec);
    CHECK(exec->codeCapacity() >= (1u << 20));
    CHECK_EQ(exec->AllocCode(10, 16), 0u);  // offset 0: the runtime's compile stub
    CHECK_EQ(exec->AllocCode(4, 64), 64u);
    CHECK_EQ(exec->AllocCode(1, 1), 68u);
    CHECK_EQ(exec->codeUsed(), 69u);
    CHECK_EQ(exec->AllocCode(exec->codeCapacity(), 16), ExecMemory::kNoSpace);
    exec->Reset(16);
    CHECK_EQ(exec->AllocCode(4, 16), 16u);
    exec->Reset();
    CHECK_EQ(exec->AllocCode(4, 16), 0u);
    CHECK_EQ(exec->AllocData(8, 8), 0u);
    CHECK_EQ(exec->AllocData(8, 64), 64u);
    CHECK_EQ(exec->AllocData(exec->dataCapacity(), 8), ExecMemory::kNoSpace);
    exec->ResetData();
    CHECK_EQ(exec->AllocData(1, 1), 0u);
}

TEST(mem_exec_write_publish_execute) {
    auto exec = Make(1 << 20, 64 << 10);
    REQUIRE(exec);
    const uint32_t stub = EmitFunction(*exec, 0);
    CHECK_EQ(stub, 0u);
    std::vector<uint32_t> offsets;
    for (uint32_t i = 1; i <= 100; ++i) offsets.push_back(EmitFunction(*exec, 0x1000 + i));
    CHECK_EQ(Call(*exec, stub), 0u);
    uint32_t wrong = 0;
    for (uint32_t i = 1; i <= 100; ++i) wrong += Call(*exec, offsets[i - 1]) != 0x1000 + i;
    CHECK_EQ(wrong, 0u);
#if !defined(__APPLE__)
    CHECK(exec->dualMapped());
    // Both views show the same bytes.
    CHECK(std::memcmp(exec->Writable(offsets[5]), exec->Executable(offsets[5]), 6) == 0);
#endif
}

TEST(mem_exec_reset_reuses_memory) {
    // After Reset (a safe point) the same offsets hold new code; Publish makes it visible to instruction fetch.
    auto exec = Make(1 << 20, 64 << 10);
    REQUIRE(exec);
    REQUIRE(EmitFunction(*exec, 0) == 0);
    const uint32_t first = EmitFunction(*exec, 111);
    CHECK_EQ(Call(*exec, first), 111u);
    exec->Reset(16);
    const uint32_t again = EmitFunction(*exec, 222);
    CHECK_EQ(again, first);
    CHECK_EQ(Call(*exec, again), 222u);
}

TEST(mem_exec_reach) {
    auto exec = Make(64 << 20, 16 << 20);
    REQUIRE(exec);
    const uintptr_t code = reinterpret_cast<uintptr_t>(exec->codeBase());
    const uintptr_t data = reinterpret_cast<uintptr_t>(exec->dataBase());
    const uintptr_t lo = code < data ? code : data;
    const uintptr_t hi = std::max(code + exec->codeCapacity(), data + exec->dataCapacity());
    CHECK(hi - lo <= (uint64_t{1} << 31));
    // Too large for the reach requirement: refused.
    std::string error;
    CHECK(!ExecMemory::Create(uint64_t{3} << 30, uint64_t{2} << 30, &error));
    CHECK(!error.empty());
}

TEST(mem_exec_w_xor_x) {
    auto exec = Make(1 << 20, 1 << 20);
    REQUIRE(exec);
    const uint32_t offset = EmitFunction(*exec, 42);
    REQUIRE(offset != ExecMemory::kNoSpace);
    const uint32_t dataOff = exec->AllocData(16, 16);
    REQUIRE(dataOff != ExecMemory::kNoSpace);
    CHECK_EQ(Call(*exec, offset), 42u);
#if defined(__linux__)
    // The executable view: r-x, shared. The writable view: rw-, shared. The data arena: rw-, private.
    CHECK_MSG(MapsPerms(exec->Executable(offset)) == "r-xs", "rx view perms '%s'",
              MapsPerms(exec->Executable(offset)).c_str());
    CHECK_MSG(MapsPerms(exec->Writable(offset)) == "rw-s", "rw view perms '%s'",
              MapsPerms(exec->Writable(offset)).c_str());
    CHECK_MSG(MapsPerms(exec->Data(dataOff)) == "rw-p", "data perms '%s'", MapsPerms(exec->Data(dataOff)).c_str());
    // And the hardware agrees.
    using mem_test::Probe;
    using mem_test::RunsWithoutFault;
    uint8_t* rx = const_cast<uint8_t*>(exec->Executable(offset));
    CHECK(RunsWithoutFault([&] { *reinterpret_cast<volatile uint8_t*>(rx + 64) = 0; }) == Probe::Faulted);
    CHECK(RunsWithoutFault([&] { CallRaw(exec->Writable(offset)); }) == Probe::Faulted);
    uint8_t* data = exec->Data(dataOff);
    EmitReturn(data, 7);
    CHECK(RunsWithoutFault([&] { CallRaw(data); }) == Probe::Faulted);
    CHECK(RunsWithoutFault([&] { CallRaw(rx); }) == Probe::Ok);
#elif defined(_WIN32)
    const auto protect = [](const void* p) {
        MEMORY_BASIC_INFORMATION info{};
        VirtualQuery(p, &info, sizeof info);
        return info.Protect;
    };
    CHECK_EQ(protect(exec->Executable(offset)), static_cast<DWORD>(PAGE_EXECUTE_READ));
    CHECK_EQ(protect(exec->Writable(offset)), static_cast<DWORD>(PAGE_READWRITE));
    CHECK_EQ(protect(exec->Data(dataOff)), static_cast<DWORD>(PAGE_READWRITE));
#else
    // macOS: MAP_JIT pages are RWX at the VM level; W^X is the per-thread APRR switch, which cannot be queried
    // portably. Execution after BeginWrite / Publish is what this test can check.
#endif
}

TEST(mem_exec_lazy_commit) {
    // A large arena (64 MiB code + 8 MiB data) commits only the granules actually allocated (Windows SEC_RESERVE +
    // MEM_RESERVE commit-on-demand; POSIX is already demand-paged).
    auto exec = Make(64u << 20, 8u << 20);
    REQUIRE(exec);
    const uint32_t offset = EmitFunction(*exec, 123);
    REQUIRE(offset != ExecMemory::kNoSpace);
    const uint32_t dataOff = exec->AllocData(16, 16);
    REQUIRE(dataOff != ExecMemory::kNoSpace);
    *exec->Data(dataOff) = 0x5A;
    CHECK_EQ(Call(*exec, offset), 123u);
    CHECK_EQ(*exec->Data(dataOff), 0x5Au);
#if defined(_WIN32)
    const auto state = [](const void* p) {
        MEMORY_BASIC_INFORMATION info{};
        VirtualQuery(p, &info, sizeof info);
        return info.State;
    };
    CHECK_EQ(state(exec->Executable(offset)), static_cast<DWORD>(MEM_COMMIT));
    CHECK_EQ(state(exec->Writable(offset)), static_cast<DWORD>(MEM_COMMIT));
    CHECK_EQ(state(exec->Data(dataOff)), static_cast<DWORD>(MEM_COMMIT));
    // Untouched pages far past codeUsed / dataUsed stay MEM_RESERVE (0 commit charge).
    CHECK_EQ(state(exec->Executable(32u << 20)), static_cast<DWORD>(MEM_RESERVE));
    CHECK_EQ(state(exec->Writable(32u << 20)), static_cast<DWORD>(MEM_RESERVE));
    CHECK_EQ(state(exec->Data(4u << 20)), static_cast<DWORD>(MEM_RESERVE));
#endif
}

TEST(mem_exec_two_instances) {
    auto a = Make(1 << 20, 1 << 20);
    auto b = Make(1 << 20, 1 << 20);
    REQUIRE(a && b);
    const uint32_t oa = EmitFunction(*a, 1), ob = EmitFunction(*b, 2);
    CHECK_EQ(Call(*a, oa), 1u);
    CHECK_EQ(Call(*b, ob), 2u);
}

// A compiling thread publishes functions (and a data-arena value each) through release stores; reader threads observe
// them with acquire loads, check the bytes through the writable view (the address the writer wrote, so TSan sees the
// ordering), check the data value, and execute through the executable view. The same protocol through the guest
// dispatch table.
TEST(mem_exec_publication_threads) {
    auto exec = Make(4 << 20, 1 << 20);
    std::string error;
    auto memory = poyo::GuestMemory::Create(&error);
    REQUIRE(exec && memory);
    constexpr uint32_t kFunctions = 512;
    constexpr int kReaders = 3;
    REQUIRE(EmitFunction(*exec, 0) == 0);  // the stub: offset 0 means "not yet"
    uint32_t* slots = reinterpret_cast<uint32_t*>(exec->Data(exec->AllocData(kFunctions * 4, 64)));
    uint32_t* values = reinterpret_cast<uint32_t*>(exec->Data(exec->AllocData(kFunctions * 4, 64)));
    std::memset(slots, 0, kFunctions * 4);
    const auto guestPc = [](uint32_t i) { return 0x80100000u + i * 4; };

    std::atomic<uint32_t> failures{0};
    std::vector<std::thread> readers;
    for (int r = 0; r < kReaders; ++r) {
        readers.emplace_back([&, r] {
            for (uint32_t n = 0; n < kFunctions; ++n) {
                const uint32_t i = (n * 7 + static_cast<uint32_t>(r) * 13) % kFunctions;  // different orders
                uint32_t offset;
                while ((offset = poyo::ObserveOffset(&slots[i])) == 0) std::this_thread::yield();
                uint8_t expect[16];
                const size_t size = EmitReturn(expect, 0x2000 + i);
                if (std::memcmp(exec->Writable(offset), expect, size) != 0) failures.fetch_add(1);
                if (values[i] != i * 3 + 1) failures.fetch_add(1);
                if (Call(*exec, offset) != 0x2000 + i) failures.fetch_add(1);
                uint32_t entry;
                while ((entry = poyo::ObserveOffset(memory->DispatchEntry(guestPc(i)))) == 0)
                    std::this_thread::yield();
                if (entry != offset) failures.fetch_add(1);
            }
        });
    }
    std::thread writer([&] {
        for (uint32_t i = 0; i < kFunctions; ++i) {
            const uint32_t offset = exec->AllocCode(16, 16);
            exec->BeginWrite();
            const size_t size = EmitReturn(exec->Writable(offset), 0x2000 + i);
            exec->Publish(offset, size);
            values[i] = i * 3 + 1;
            poyo::PublishOffset(&slots[i], offset);
            poyo::PublishOffset(memory->DispatchEntry(guestPc(i)), offset);
        }
    });
    writer.join();
    for (auto& t : readers) t.join();
    CHECK_EQ(failures.load(), 0u);
}

TEST(mem_exec_alloc_overflow_guards) {
    std::string error;
    CHECK(!ExecMemory::Create(~uint64_t{0}, 4096, &error));
    CHECK(!ExecMemory::Create(4096, ~uint64_t{0}, &error));
    auto exec = Make(1 << 20, 64 << 10);
    REQUIRE(exec);
    CHECK_EQ(exec->AllocCode(~uint64_t{0} - 15, 16), ExecMemory::kNoSpace);
    CHECK_EQ(exec->AllocCold(~uint64_t{0} - 15, 16), ExecMemory::kNoSpace);
    CHECK_EQ(exec->AllocData(~uint64_t{0} - 15, 16), ExecMemory::kNoSpace);
    CHECK_EQ(exec->AllocCode(16, 0), ExecMemory::kNoSpace);
    CHECK_EQ(exec->AllocCode(16, 3), ExecMemory::kNoSpace);
    CHECK_EQ(exec->AllocData(16, 0), ExecMemory::kNoSpace);
}
