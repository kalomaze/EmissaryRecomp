#include "mem/test_window.h"

#include <initializer_list>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace poyo {

namespace {
constexpr uint64_t kTotal = static_cast<uint64_t>(layout::kReservationEnd - layout::kReservationStart);

void SlowStoreDefault(void*, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
    Fatal("TestWindow: slow-path store to %08x (%u bytes) with no handler", address, size);
}

#if defined(_WIN32)
void Commit(uint8_t* p, uint64_t size) {
    if (!VirtualAlloc(p, size, MEM_COMMIT, PAGE_READWRITE)) Fatal("TestWindow: commit failed");
}
#endif
}  // namespace

TestWindow::TestWindow() {
#if defined(_WIN32)
    reservation_ = VirtualAlloc(nullptr, kTotal, MEM_RESERVE, PAGE_NOACCESS);
    if (!reservation_) Fatal("TestWindow: reserve failed");
    uint8_t* base = static_cast<uint8_t*>(reservation_) - layout::kReservationStart;
    // The banks' window views, their dispatch-table slices, and the side tables.
    for (const layout::Bank& bank : {layout::kMem1, layout::kMem2, layout::kLockedCache}) {
        Commit(base + bank.windowOffset, bank.viewBytes);
        Commit(base + layout::kDispatchOffset + bank.windowOffset, bank.viewBytes);
    }
    Commit(base + layout::kPolicyOffset, layout::kPolicySize);
    Commit(base + layout::kDirtyOffset, layout::kDirtySize);
    Commit(base + layout::kCodeMapOffset, layout::kCodeMapSize);
#else
    reservation_ = mmap(nullptr, kTotal, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (reservation_ == MAP_FAILED) Fatal("TestWindow: reserve failed");
    uint8_t* base = static_cast<uint8_t*>(reservation_) - layout::kReservationStart;
#endif
    bus_.base = base;
    bus_.slowStore = &SlowStoreDefault;
}

TestWindow::~TestWindow() {
#if defined(_WIN32)
    VirtualFree(reservation_, 0, MEM_RELEASE);
#else
    munmap(reservation_, kTotal);
#endif
}

void TestWindow::Poke32(uint32_t address, uint32_t value) noexcept {
    const uint32_t be = Bswap32(value);
    PokeBytes(address, &be, 4);
}

void TestWindow::PokeBytes(uint32_t address, const void* bytes, uint32_t size) noexcept {
    std::memcpy(bus_.Host(address), bytes, size);
}

}  // namespace poyo
