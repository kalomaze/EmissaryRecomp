#include "mem/guest_memory.h"

#include "mem/vm.h"

#include <cstring>

namespace poyo {

namespace {
constexpr uint64_t kTotal = static_cast<uint64_t>(layout::kReservationEnd - layout::kReservationStart);

// Reservation offset of a base-relative layout offset.
constexpr uint64_t At(int64_t baseRelative) noexcept {
    return static_cast<uint64_t>(baseRelative - layout::kReservationStart);
}

// The shared object behind MEM1: the bank, then the dirty bytes of its first copy (64 KiB aligned for Windows views).
constexpr uint64_t kSharedMem1 = 0;
constexpr uint64_t kSharedDirty = layout::kMem1.size;
constexpr uint64_t kSharedSize = kSharedDirty + kDirtyMem1Bytes;
static_assert(kSharedDirty % 0x10000 == 0 && kDirtyMem1Bytes % 0x10000 == 0, "Windows views need 64 KiB alignment");

void InvalidateNone(void*, uint32_t, uint32_t) noexcept {}
uint64_t TimebaseZero(void*) noexcept { return 0; }

void SetBits(uint8_t* map, uint32_t first, uint32_t end) noexcept {
    if (first >= end) return;
    const uint32_t fb = first >> 3, lb = (end - 1) >> 3;
    const uint8_t fm = static_cast<uint8_t>(0xFFu << (first & 7));
    const uint8_t lm = static_cast<uint8_t>(0xFFu >> (7 - ((end - 1) & 7)));
    if (fb == lb) {
        const uint8_t v = static_cast<uint8_t>(__atomic_load_n(&map[fb], __ATOMIC_RELAXED) | (fm & lm));
        __atomic_store_n(&map[fb], v, __ATOMIC_RELAXED);
        return;
    }
    __atomic_store_n(&map[fb], static_cast<uint8_t>(__atomic_load_n(&map[fb], __ATOMIC_RELAXED) | fm), __ATOMIC_RELAXED);
    for (uint32_t b = fb + 1; b < lb; ++b) __atomic_store_n(&map[b], uint8_t{0xFFu}, __ATOMIC_RELAXED);
    __atomic_store_n(&map[lb], static_cast<uint8_t>(__atomic_load_n(&map[lb], __ATOMIC_RELAXED) | lm), __ATOMIC_RELAXED);
}

void ClearBits(uint8_t* map, uint32_t first, uint32_t end) noexcept {
    if (first >= end) return;
    const uint32_t fb = first >> 3, lb = (end - 1) >> 3;
    const uint8_t fm = static_cast<uint8_t>(0xFFu << (first & 7));
    const uint8_t lm = static_cast<uint8_t>(0xFFu >> (7 - ((end - 1) & 7)));
    if (fb == lb) {
        const uint8_t v = static_cast<uint8_t>(__atomic_load_n(&map[fb], __ATOMIC_RELAXED) & ~(fm & lm));
        __atomic_store_n(&map[fb], v, __ATOMIC_RELAXED);
        return;
    }
    __atomic_store_n(&map[fb], static_cast<uint8_t>(__atomic_load_n(&map[fb], __ATOMIC_RELAXED) & ~fm), __ATOMIC_RELAXED);
    for (uint32_t b = fb + 1; b < lb; ++b) __atomic_store_n(&map[b], uint8_t{0}, __ATOMIC_RELAXED);
    __atomic_store_n(&map[lb], static_cast<uint8_t>(__atomic_load_n(&map[lb], __ATOMIC_RELAXED) & ~lm), __ATOMIC_RELAXED);
}

bool AnyBits(const uint8_t* map, uint32_t first, uint32_t end) noexcept {
    if (first >= end) return false;
    const uint32_t fb = first >> 3, lb = (end - 1) >> 3;
    const uint8_t fm = static_cast<uint8_t>(0xFFu << (first & 7));
    const uint8_t lm = static_cast<uint8_t>(0xFFu >> (7 - ((end - 1) & 7)));
    if (fb == lb) return (__atomic_load_n(&map[fb], __ATOMIC_RELAXED) & fm & lm) != 0;
    if (__atomic_load_n(&map[fb], __ATOMIC_RELAXED) & fm) return true;
    uint32_t b = fb + 1;
    while (b < lb && (b & 7u) != 0) {
        if (__atomic_load_n(&map[b], __ATOMIC_RELAXED)) return true;
        ++b;
    }
    while (b + 8 <= lb) {
        if (__atomic_load_n(reinterpret_cast<const uint64_t*>(map + b), __ATOMIC_RELAXED) != 0) return true;
        b += 8;
    }
    for (; b < lb; ++b)
        if (__atomic_load_n(&map[b], __ATOMIC_RELAXED)) return true;
    return (__atomic_load_n(&map[lb], __ATOMIC_RELAXED) & lm) != 0;
}
}  // namespace

GuestMemory::GuestMemory() noexcept : reservation_(std::make_unique<vm::Reservation>()) {}
GuestMemory::~GuestMemory() = default;

size_t GuestMemory::PageSize() noexcept { return vm::PageSize(); }
size_t GuestMemory::MapGranularity() noexcept { return vm::MapGranularity(); }

std::unique_ptr<GuestMemory> GuestMemory::Create(const Options& options, std::string* error) noexcept {
    std::unique_ptr<GuestMemory> memory(new GuestMemory());
    if (!memory->Build(options, error)) return nullptr;
    return memory;
}

bool GuestMemory::Build(const Options& options, std::string* error) noexcept {
    vm::Reservation& r = *reservation_;
    if (!r.Reserve(kTotal, options.simulatedGranule, error)) return false;
    granule_ = r.granule();
    base_ = r.data() - layout::kReservationStart;

    vm::SharedObject shared;
    if (!shared.Create(kSharedSize, false, error)) return false;

    // The window and, at the same offsets, the dispatch table: banks get memory, everything else reads as zero.
    for (uint64_t o = 0; o < layout::kWindowSize;) {
        const guest::Span s = guest::SpanAt(static_cast<uint32_t>(o));
        const uint64_t bytes = uint64_t{s.end} - s.start;
        const uint64_t dispatch = At(layout::kDispatchOffset + static_cast<int64_t>(s.start));
        const uint64_t window = At(static_cast<int64_t>(s.start));
        if (s.mmio) {
            // The MMIO window: the embedder's register file (private, zero until written). Never code: its part of
            // the dispatch table stays read-only zero.
            if (!r.ZeroReadOnly(dispatch, bytes, error) || !r.Private(window, bytes, vm::Access::ReadWrite, error))
                return false;
        } else if (!s.ram) {
            // The granule holding the entry of the sentinel pc (layout::kSentinelOffset, the last word of its span) is
            // writable: the runtime points that entry at its sentinel stub.
            const uint64_t tail = s.end == layout::kSentinelOffset + 4 ? granule_ : 0;
            if (!r.ZeroReadOnly(dispatch, bytes - tail, error) || !r.ZeroReadOnly(window, bytes, error)) return false;
            if (tail && !r.Private(dispatch + bytes - tail, tail, vm::Access::ReadWrite, error)) return false;
        } else {
            if (!r.Private(dispatch, bytes, vm::Access::ReadWrite, error)) return false;
            const bool mem1 = s.start < layout::kMem1.viewBytes;
            if (mem1 ? !r.View(shared, kSharedMem1, window, bytes, vm::Access::ReadWrite, error)
                     : !r.Private(window, bytes, vm::Access::ReadWrite, error))
                return false;
            // Guest RAM is hit at random by compiled code and snapshots: huge pages where the OS takes the hint (Linux
            // THP on private memory; on MEM1's memfd only where shmem THP is set to "advise").
            vm::AdviseHugePages(r.data() + window, bytes);
        }
        o = s.end;
    }

    // 64 KiB read-only mirror of MEM1[0..64 KiB) at the window's end: loads starting at any canonical address with
    // offset < 64 KiB wrap into MEM1 without branching, while stores still fault on the read-only mapping.
    if (!r.View(shared, kSharedMem1, At(static_cast<int64_t>(layout::kWindowSize)), layout::kGuardSize,
                vm::Access::Read, error))
        return false;
    if (!r.Private(At(layout::kPolicyOffset), layout::kPolicySize, vm::Access::ReadWrite, error)) return false;
    for (uint32_t copy = 0; copy < guest::kMem1Copies; ++copy)
        if (!r.View(shared, kSharedDirty, At(layout::kDirtyOffset) + uint64_t{copy} * kDirtyMem1Bytes, kDirtyMem1Bytes,
                    vm::Access::ReadWrite, error))
            return false;
    const uint64_t dirtyMirrors = uint64_t{guest::kMem1Copies} * kDirtyMem1Bytes;
    if (!r.Private(At(layout::kDirtyOffset) + dirtyMirrors, layout::kDirtySize - dirtyMirrors, vm::Access::ReadWrite,
                   error))
        return false;
    if (!r.Private(At(layout::kCodeMapOffset), layout::kCodeMapSize, vm::Access::ReadWrite, error)) return false;
    shared.Close();  // the views keep it

    // Every page is slow except the banks' (all of MEM1's copies are RAM).
    uint8_t* policy = PolicyMap();
    std::memset(policy, layout::kPolicySlow, layout::kPolicySize);
    for (const layout::Bank& bank : {layout::kMem1, layout::kMem2, layout::kLockedCache})
        std::memset(policy + (bank.windowOffset >> layout::kPolicyShift), 0, bank.viewBytes >> layout::kPolicyShift);
    return true;
}

Bus GuestMemory::MakeBus() const noexcept {
    Bus bus;
    bus.base = base_;
    bus.slowStore = &SlowStoreRaw;
    bus.invalidate = &InvalidateNone;
    bus.timebase = &TimebaseZero;
    bus.user = const_cast<GuestMemory*>(this);
    return bus;
}

uint8_t* GuestMemory::MmioHost(uint32_t address) const noexcept {
    return guest::IsMmio(address) ? base_ + (address & layout::kWindowMask) : nullptr;
}

void GuestMemory::SlowStoreRaw(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
    static_cast<GuestMemory*>(user)->Write(address, bytes, size);
}

void GuestMemory::UpdatePolicy(uint32_t address, uint32_t size, uint8_t orBits, uint8_t clearBits) noexcept {
    uint8_t* policy = PolicyMap();
    guest::ForEachSpan(address, size, [&](uint32_t o, uint32_t bytes, uint32_t canonical, bool ram) {
        // Spans start and end on 64 KiB boundaries or inside one, so no page is shared by two spans.
        const auto apply = [&](uint32_t start, uint8_t clear) {
            const uint32_t first = start >> layout::kPolicyShift;
            const uint32_t last = (start + bytes - 1) >> layout::kPolicyShift;
            // Release atomic stores: pair with AnyPolicy's acquire load so MarkCode precedes kPolicyCode visibility.
            for (uint32_t p = first; p <= last; ++p)
                __atomic_store_n(&policy[p], static_cast<uint8_t>((policy[p] & ~clear) | orBits), __ATOMIC_RELEASE);
        };
        if (!ram) {
            apply(o, static_cast<uint8_t>(clearBits & ~layout::kPolicySlow));
        } else if (canonical < layout::kMem1.size) {
            guest::ForEachAlias(canonical, [&](uint32_t alias) { apply(alias, clearBits); });
        } else {
            apply(o, clearBits);
        }
    });
}

void GuestMemory::SetPolicy(uint32_t address, uint32_t size, uint8_t flags) noexcept {
    UpdatePolicy(address, size, flags, 0);
}
void GuestMemory::ClearPolicy(uint32_t address, uint32_t size, uint8_t flags) noexcept {
    UpdatePolicy(address, size, 0, flags);
}

bool GuestMemory::AnyPolicy(uint32_t address, uint32_t size, uint8_t flags) const noexcept {
    const uint8_t* policy = PolicyMap();
    bool any = false;
    guest::ForEachSpan(address, size, [&](uint32_t o, uint32_t bytes, uint32_t, bool) {
        for (uint32_t p = o >> layout::kPolicyShift, last = (o + bytes - 1) >> layout::kPolicyShift; p <= last; ++p)
            any |= (__atomic_load_n(&policy[p], __ATOMIC_ACQUIRE) & flags) != 0;
    });
    return any;
}

void GuestMemory::UpdateCode(uint32_t address, uint32_t size, bool set) noexcept {
    uint8_t* map = CodeMap();
    guest::ForEachSpan(address, size, [&](uint32_t, uint32_t bytes, uint32_t canonical, bool) {
        const uint32_t first = canonical >> 2, end = ((canonical + bytes - 1) >> 2) + 1;
        set ? SetBits(map, first, end) : ClearBits(map, first, end);
    });
}

void GuestMemory::MarkCode(uint32_t address, uint32_t size) noexcept { UpdateCode(address, size, true); }
void GuestMemory::ClearCode(uint32_t address, uint32_t size) noexcept { UpdateCode(address, size, false); }

bool GuestMemory::TestCode(uint32_t address, uint32_t size) const noexcept {
    const uint8_t* map = CodeMap();
    bool any = false;
    guest::ForEachSpan(address, size, [&](uint32_t, uint32_t bytes, uint32_t canonical, bool) {
        any = any || AnyBits(map, canonical >> 2, ((canonical + bytes - 1) >> 2) + 1);
    });
    return any;
}

uint32_t GuestMemory::Write(uint32_t address, const void* src, uint32_t size) noexcept {
    const uint8_t* in = static_cast<const uint8_t*>(src);
    uint8_t* dirty = DirtyMap();
    uint32_t stored = 0;
    guest::ForEachSpan(address, size, [&](uint32_t o, uint32_t bytes, uint32_t canonical, bool ram) {
        if (ram) {
            std::memcpy(base_ + canonical, in, bytes);
            const uint32_t first = canonical >> layout::kDirtyShift, last = (canonical + bytes - 1) >> layout::kDirtyShift;
            std::memset(dirty + first, 1, last - first + 1);
            stored += bytes;
        }
        in += bytes;
    });
    return stored;
}

uint32_t GuestMemory::Fill(uint32_t address, uint8_t value, uint32_t size) noexcept {
    uint8_t* dirty = DirtyMap();
    uint32_t stored = 0;
    guest::ForEachSpan(address, size, [&](uint32_t, uint32_t bytes, uint32_t canonical, bool ram) {
        if (!ram) return;
        std::memset(base_ + canonical, value, bytes);
        const uint32_t first = canonical >> layout::kDirtyShift, last = (canonical + bytes - 1) >> layout::kDirtyShift;
        std::memset(dirty + first, 1, last - first + 1);
        stored += bytes;
    });
    return stored;
}

void GuestMemory::Read(uint32_t address, void* dst, uint32_t size) const noexcept {
    uint8_t* out = static_cast<uint8_t*>(dst);
    guest::ForEachSpan(address, size, [&](uint32_t o, uint32_t bytes, uint32_t, bool) {
        std::memcpy(out, base_ + o, bytes);  // unbacked window space reads as zero
        out += bytes;
    });
}

}  // namespace poyo
