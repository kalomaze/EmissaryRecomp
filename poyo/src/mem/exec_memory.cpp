#include "mem/exec_memory.h"

#include "base/base.h"
#include "mem/vm.h"

#include <algorithm>

namespace poyo {

namespace {
// Reach between any code byte and any data byte: the whole [code, data) pair must fit in it.
#if POYO_HOST_X64
constexpr uint64_t kMaxReach = uint64_t{1} << 31;  // RIP-relative disp32
#else
constexpr uint64_t kMaxReach = (uint64_t{1} << 32) - (uint64_t{1} << 16);  // ADRP +-4 GiB, u32 code offsets
#endif
}  // namespace

ExecMemory::ExecMemory() noexcept = default;

ExecMemory::~ExecMemory() {
    if (rw_ && rw_ != rx_) vm::UnmapViewAnywhere(rw_, codeSize_);
    if (jit_) jit_->Release();
    // reservation_'s destructor unmaps the RX view and the data arena.
}

std::unique_ptr<ExecMemory> ExecMemory::Create(uint64_t codeBytes, uint64_t dataBytes, std::string* error) noexcept {
    std::unique_ptr<ExecMemory> memory(new ExecMemory());
    if (!memory->Build(codeBytes, dataBytes, /*scratch=*/false, error)) return nullptr;
    return memory;
}

std::unique_ptr<ExecMemory> ExecMemory::CreateScratch(uint64_t codeBytes, uint64_t dataBytes,
                                                      std::string* error) noexcept {
    std::unique_ptr<ExecMemory> memory(new ExecMemory());
    if (!memory->Build(codeBytes, dataBytes, /*scratch=*/true, error)) return nullptr;
    return memory;
}

bool ExecMemory::Build(uint64_t codeBytes, uint64_t dataBytes, bool scratch, std::string* error) noexcept {
    const uint64_t granule = vm::MapGranularity();
    const uint64_t reqCode = codeBytes ? codeBytes : 1;
    const uint64_t reqData = dataBytes ? dataBytes : 1;
    if (reqCode > kMaxReach || reqData > kMaxReach) {
        if (error) *error = "code + data arenas exceed the host's code-to-data reach";
        return false;
    }
    const uint64_t code = AlignUp(reqCode, granule);
    const uint64_t data = AlignUp(reqData, granule);
    if (code < reqCode || data < reqData || code > kMaxReach || data > kMaxReach - code) {
        if (error) *error = "code + data arenas exceed the host's code-to-data reach";
        return false;
    }
    scratch_ = scratch;
    if (scratch) {
        reservation_ = std::make_unique<vm::Reservation>();
        if (!reservation_->Reserve(code + data, 0, error)) return false;
        if (!reservation_->Private(0, code + data, vm::Access::ReadWrite, error, /*lazy=*/true)) return false;
        rx_ = rw_ = reservation_->data();
        data_ = rx_ + code;
    } else {
#if defined(__APPLE__)
        jit_ = std::make_unique<vm::JitRegion>();
        if (!jit_->Create(code, data, kMaxReach, error)) return false;
        rx_ = rw_ = jit_->code;
        data_ = jit_->data;
#else
        // Lazy commit on Windows (SEC_RESERVE + MEM_RESERVE): a 256 MiB code + 32 MiB data arena starts at 0 commit
        // charge and commits chunks on demand in AllocCode / AllocData (W^X preserved: rw_ committed RW, rx_ RX).
        vm::SharedObject object;
        if (!object.Create(code, true, error, /*lazy=*/true)) return false;
        reservation_ = std::make_unique<vm::Reservation>();
        if (!reservation_->Reserve(code + data, 0, error)) return false;
        if (!reservation_->View(object, 0, 0, code, vm::Access::ReadExecute, error)) return false;
        if (!reservation_->Private(code, data, vm::Access::ReadWrite, error, /*lazy=*/true)) return false;
        rw_ = vm::MapViewAnywhere(object, 0, code, vm::Access::ReadWrite, error);
        if (!rw_) return false;
        rx_ = reservation_->data();
        data_ = rx_ + code;
        object.Close();  // the two views keep it
#endif
    }
    codeSize_ = code;
    uint64_t coldBase = code >= 4 * granule ? AlignUp(code * 5 / 8, granule) : code;
    const auto initZone = [](uint64_t base, uint64_t limit) noexcept {
        CodeZone z;
        z.base = base;
        z.limit = limit;
#if defined(_WIN32)
        z.committed = base;
#else
        z.committed = limit;
#endif
        z.used = static_cast<uint32_t>(base);
        return z;
    };
    hot_ = initZone(0, coldBase);
    cold_ = initZone(coldBase, code);
    dataSize_ = data;
    // On Windows, commit large executable arenas in 1 MiB code / 256 KiB data chunks instead of 64 KiB granules so
    // scene loads do not trigger hundreds of VirtualAlloc(MEM_COMMIT) syscalls on the foreground thread.
    codeCommitGranule_ = (!scratch && code >= (16ull << 20)) ? std::max(granule, uint64_t{1} << 20) : granule;
    dataCommitGranule_ = (!scratch && data >= (1ull << 20)) ? std::max(granule, uint64_t{256} << 10) : granule;
    if (!scratch && code >= (16ull << 20) && hot_.limit > 0) {
        vm::AdviseHugePages(rx_, hot_.limit);
        if (rw_ != rx_) vm::AdviseHugePages(rw_, hot_.limit);
    }
#if defined(_WIN32)
    dataCommitted_ = 0;
#else
    dataCommitted_ = data;
#endif
    return true;
}

uint32_t ExecMemory::AllocInZone(CodeZone& zone, uint64_t size, uint64_t align) noexcept {
    if (align == 0 || (align & (align - 1)) != 0) return kNoSpace;
    const uint64_t at = AlignUp(zone.used, align);
    if (at < zone.used || at > zone.limit || size > zone.limit - at) return kNoSpace;
    const uint64_t need = at + size;
    if (need > zone.committed) {
        const uint64_t next = std::min(zone.limit, AlignUp(need, codeCommitGranule_));
        const uint64_t delta = next - zone.committed;
        if (!vm::Commit(rw_ + zone.committed, delta, vm::Access::ReadWrite)) return kNoSpace;
        if (rx_ != rw_ && !vm::Commit(rx_ + zone.committed, delta, vm::Access::ReadExecute)) return kNoSpace;
        zone.committed = next;
    }
    zone.used = static_cast<uint32_t>(need);
    return static_cast<uint32_t>(at);
}

uint32_t ExecMemory::AllocCode(uint64_t size, uint64_t align) noexcept { return AllocInZone(hot_, size, align); }

uint32_t ExecMemory::AllocCold(uint64_t size, uint64_t align) noexcept {
    return cold_.base == cold_.limit ? AllocCode(size, align) : AllocInZone(cold_, size, align);
}

void ExecMemory::BeginWrite() noexcept {
    if (!scratch_) vm::SetJitWritable(true);
}

void ExecMemory::EndWrite() noexcept {
    if (!scratch_) vm::SetJitWritable(false);
}

void ExecMemory::Publish(uint32_t offset, uint64_t size) noexcept {
    if (scratch_) return;
    vm::SetJitWritable(false);
    vm::FlushInstructionCache(rx_ + offset, size);
}

void ExecMemory::Reset(uint32_t keep) noexcept {
    hot_.used = keep <= hot_.limit ? keep : static_cast<uint32_t>(hot_.limit);
    cold_.used = static_cast<uint32_t>(cold_.base);
}

uint32_t ExecMemory::AllocData(uint64_t size, uint64_t align) noexcept {
    if (align == 0 || (align & (align - 1)) != 0) return kNoSpace;
    const uint64_t at = AlignUp(dataUsed_, align);
    if (at < dataUsed_ || at > dataSize_ || size > dataSize_ - at) return kNoSpace;
    const uint64_t need = at + size;
    if (need > dataCommitted_) {
        const uint64_t next = std::min(dataSize_, AlignUp(need, dataCommitGranule_));
        const uint64_t delta = next - dataCommitted_;
        if (!vm::Commit(data_ + dataCommitted_, delta, vm::Access::ReadWrite)) return kNoSpace;
        dataCommitted_ = next;
    }
    dataUsed_ = static_cast<uint32_t>(need);
    return static_cast<uint32_t>(at);
}

void ExecMemory::ResetData(uint32_t keep) noexcept {
    dataUsed_ = keep <= dataSize_ ? keep : static_cast<uint32_t>(dataSize_);
}

}  // namespace poyo
