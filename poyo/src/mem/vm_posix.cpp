// vm.h on Linux and macOS. Linux backs shared objects with memfd; macOS with a named mach memory entry mapped by
// vm_map (Dolphin's MemArenaDarwin does the same: an unlinked /tmp file would be written back to disk, shm_open needs
// a global name). Both carve the PROT_NONE reservation with MAP_FIXED, which replaces only our own pages.
#if !defined(_GNU_SOURCE)
#define _GNU_SOURCE 1  // memfd_create on glibc and musl
#endif

#include "mem/vm.h"

#include "base/base.h"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>

#include <sys/mman.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <mach/mach.h>
#include <mach/vm_map.h>
#include <pthread.h>
#endif

#if defined(__linux__)
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
#ifndef MFD_EXEC
#define MFD_EXEC 0x0010U  // Linux 6.3: an executable memfd even when vm.memfd_noexec seals new ones by default
#endif
#endif

namespace poyo::vm {

bool Fail(std::string* error, const char* what) noexcept {
    const int code = errno;
    if (error) {
        char buffer[256];
        std::snprintf(buffer, sizeof buffer, "%s failed: %s (errno %d)", what, std::strerror(code), code);
        *error = buffer;
    }
    return false;
}

namespace {
constexpr uint64_t kReserveAlign = uint64_t{2} << 20;

bool FailText(std::string* error, const char* text) noexcept {
    if (error) *error = text;
    return false;
}

int Prot(Access access) noexcept {
    switch (access) {
        case Access::None: return PROT_NONE;
        case Access::Read: return PROT_READ;
        case Access::ReadWrite: return PROT_READ | PROT_WRITE;
        case Access::ReadExecute: return PROT_READ | PROT_EXEC;
    }
    return PROT_NONE;
}

#if defined(__APPLE__)
vm_prot_t MachProt(Access access) noexcept {
    switch (access) {
        case Access::None: return VM_PROT_NONE;
        case Access::Read: return VM_PROT_READ;
        case Access::ReadWrite: return VM_PROT_READ | VM_PROT_WRITE;
        case Access::ReadExecute: return VM_PROT_READ | VM_PROT_EXECUTE;
    }
    return VM_PROT_NONE;
}

bool FailMach(std::string* error, const char* what, kern_return_t kr) noexcept {
    if (error) {
        char buffer[256];
        std::snprintf(buffer, sizeof buffer, "%s failed: %s (kern_return %d)", what, mach_error_string(kr), kr);
        *error = buffer;
    }
    return false;
}
#endif
}  // namespace

size_t PageSize() noexcept { return static_cast<size_t>(sysconf(_SC_PAGESIZE)); }
size_t MapGranularity() noexcept { return PageSize(); }

bool SharedObject::Create(uint64_t size, bool executable, std::string* error, bool) noexcept {
    Close();
#if defined(__linux__)
    int fd = memfd_create("poyo", MFD_CLOEXEC | (executable ? MFD_EXEC : 0u));
    if (fd < 0 && errno == EINVAL && executable) fd = memfd_create("poyo", MFD_CLOEXEC);  // kernel < 6.3
    if (fd < 0) return Fail(error, "memfd_create");
    int r;
    do {
        r = ftruncate(fd, static_cast<off_t>(size));
    } while (r != 0 && errno == EINTR);
    if (r != 0) {
        Fail(error, "ftruncate(memfd)");
        close(fd);
        return false;
    }
    handle_ = fd;
#elif defined(__APPLE__)
    if (executable) return FailText(error, "macOS executable memory uses MAP_JIT, not a shared object");
    memory_object_size_t entrySize = size;
    mach_port_t port = MACH_PORT_NULL;
    // MAP_MEM_NAMED_CREATE: a fresh zero-filled VM object owned by the entry (no source mapping needed).
    const kern_return_t kr = mach_make_memory_entry_64(mach_task_self(), &entrySize, 0,
                                                       MAP_MEM_NAMED_CREATE | VM_PROT_READ | VM_PROT_WRITE, &port,
                                                       MACH_PORT_NULL);
    if (kr != KERN_SUCCESS) return FailMach(error, "mach_make_memory_entry_64", kr);
    if (entrySize < size) {
        mach_port_deallocate(mach_task_self(), port);
        return FailText(error, "mach_make_memory_entry_64 returned a short entry");
    }
    handle_ = static_cast<intptr_t>(port);
#else
#error "Poyo: no shared-memory backend for this POSIX host"
#endif
    size_ = size;
    return true;
}

void SharedObject::Close() noexcept {
    if (handle_ == kInvalid) return;
#if defined(__linux__)
    close(static_cast<int>(handle_));
#elif defined(__APPLE__)
    mach_port_deallocate(mach_task_self(), static_cast<mach_port_t>(handle_));
#endif
    handle_ = kInvalid;
    size_ = 0;
}

uint8_t* MapViewAnywhere(const SharedObject& object, uint64_t objectOffset, uint64_t size, Access access,
                         std::string* error) noexcept {
#if defined(__linux__)
    void* view = mmap(nullptr, size, Prot(access), MAP_SHARED, static_cast<int>(object.handle()),
                      static_cast<off_t>(objectOffset));
    if (view == MAP_FAILED) {
        Fail(error, "mmap(shared view)");
        return nullptr;
    }
    return static_cast<uint8_t*>(view);
#else
    vm_address_t address = 0;
    const kern_return_t kr = vm_map(mach_task_self(), &address, size, 0, VM_FLAGS_ANYWHERE,
                                    static_cast<mach_port_t>(object.handle()), objectOffset, FALSE, MachProt(access),
                                    VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_DEFAULT);
    if (kr != KERN_SUCCESS) {
        FailMach(error, "vm_map(anywhere)", kr);
        return nullptr;
    }
    return reinterpret_cast<uint8_t*>(address);
#endif
}

void UnmapViewAnywhere(uint8_t* view, uint64_t size) noexcept {
    if (view) munmap(view, size);
}

bool Reservation::CheckPiece(uint64_t offset, uint64_t size, std::string* error) const noexcept {
    if (!data_) return FailText(error, "reservation not made");
    if (offset % granule_ != 0 || size % granule_ != 0 || size == 0 || offset + size > size_ || offset + size < offset) {
        if (error) {
            char buffer[160];
            std::snprintf(buffer, sizeof buffer, "piece [+%#llx, +%#llx) is not aligned to the %#llx-byte granule",
                          static_cast<unsigned long long>(offset), static_cast<unsigned long long>(size),
                          static_cast<unsigned long long>(granule_));
            *error = buffer;
        }
        return false;
    }
    return true;
}

bool Reservation::Reserve(uint64_t size, uint64_t granule, std::string* error) noexcept {
    Release();
    const uint64_t host = MapGranularity();
    granule_ = granule > host ? granule : host;
    if ((granule_ & (granule_ - 1)) != 0 || size % granule_ != 0) return FailText(error, "bad reservation granule");
    // MAP_NORESERVE: nothing is charged until a page is touched (Linux would otherwise account the writable pieces).
    // Over-reserve by max(kReserveAlign, granule_) and trim both ends, so the reservation starts on a huge-page
    // boundary (or a larger test granule): transparent huge pages only back 2 MiB-aligned extents, and every bank's
    // offset in the layout is 2 MiB aligned.
    const uint64_t align = kReserveAlign > granule_ ? kReserveAlign : granule_;
    const uint64_t slop = align > host ? align : 0;
    if (size > UINT64_MAX - slop) return FailText(error, "reservation size overflow");
    void* p = mmap(nullptr, size + slop, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return Fail(error, "mmap(reserve)");
    uint8_t* raw = static_cast<uint8_t*>(p);
    uint8_t* aligned = reinterpret_cast<uint8_t*>(AlignUp(reinterpret_cast<uintptr_t>(raw), align));
    if (aligned > raw) munmap(raw, static_cast<size_t>(aligned - raw));
    if (raw + size + slop > aligned + size) munmap(aligned + size, static_cast<size_t>(raw + size + slop - (aligned + size)));
    data_ = aligned;
    size_ = size;
    return true;
}

bool Reservation::Private(uint64_t offset, uint64_t size, Access access, std::string* error, bool) noexcept {
    if (!CheckPiece(offset, size, error)) return false;
    // A fresh anonymous mapping (not mprotect), so the piece is demand-zero whatever was there.
    void* p = mmap(data_ + offset, size, Prot(access), MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
    if (p != data_ + offset) return Fail(error, "mmap(private piece)");
    return true;
}

bool Reservation::ZeroReadOnly(uint64_t offset, uint64_t size, std::string* error) noexcept {
    // Untouched anonymous PROT_READ pages all map the kernel's shared zero page: no memory, no commit.
    return Private(offset, size, Access::Read, error);
}

bool Reservation::View(const SharedObject& object, uint64_t objectOffset, uint64_t offset, uint64_t size,
                       Access access, std::string* error) noexcept {
    if (!CheckPiece(offset, size, error)) return false;
    if (!object.valid() || objectOffset > object.size() || size > object.size() - objectOffset)
        return FailText(error, "view outside its object");
#if defined(__linux__)
    void* p = mmap(data_ + offset, size, Prot(access), MAP_SHARED | MAP_FIXED, static_cast<int>(object.handle()),
                   static_cast<off_t>(objectOffset));
    if (p != data_ + offset) return Fail(error, "mmap(shared view)");
#else
    vm_address_t address = reinterpret_cast<vm_address_t>(data_ + offset);
    const kern_return_t kr = vm_map(mach_task_self(), &address, size, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                                    static_cast<mach_port_t>(object.handle()), objectOffset, FALSE, MachProt(access),
                                    VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_DEFAULT);
    if (kr != KERN_SUCCESS) return FailMach(error, "vm_map(fixed view)", kr);
#endif
    return true;
}

void Reservation::Release() noexcept {
    if (data_) munmap(data_, size_);  // every piece lies inside the reservation
    data_ = nullptr;
    size_ = 0;
}

bool JitRegion::Create(uint64_t codeBytes, uint64_t dataBytes, uint64_t maxDistance, std::string* error) noexcept {
#if defined(__APPLE__)
    Release();
    const uint64_t total = codeBytes + dataBytes;
    // XNU rejects MAP_JIT together with MAP_FIXED, so the pair cannot be carved from one reservation. Instead: find a
    // free range of the combined size, release it, and ask for both regions there by hint (XNU's hint search starts
    // at the hint, so an untouched range is granted as asked). Another thread may take part of it in between; then
    // the distance check fails and the dance repeats.
    for (int attempt = 0; attempt < 16; ++attempt) {
        void* probe = mmap(nullptr, total, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (probe == MAP_FAILED) return Fail(error, "mmap(probe)");
        munmap(probe, total);
        void* c = mmap(probe, codeBytes, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
        if (c == MAP_FAILED) return Fail(error, "mmap(MAP_JIT)");
        void* d = mmap(static_cast<uint8_t*>(c) + codeBytes, dataBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON,
                       -1, 0);
        if (d == MAP_FAILED) {
            munmap(c, codeBytes);
            return Fail(error, "mmap(jit data)");
        }
        const uintptr_t lo = reinterpret_cast<uintptr_t>(c < d ? c : d);
        const uintptr_t codeEnd = reinterpret_cast<uintptr_t>(c) + codeBytes;
        const uintptr_t dataEnd = reinterpret_cast<uintptr_t>(d) + dataBytes;
        const uintptr_t hi = codeEnd > dataEnd ? codeEnd : dataEnd;
        if (hi - lo <= maxDistance) {
            code = static_cast<uint8_t*>(c);
            data = static_cast<uint8_t*>(d);
            codeSize = codeBytes;
            dataSize = dataBytes;
            return true;
        }
        munmap(c, codeBytes);
        munmap(d, dataBytes);
    }
    return FailText(error, "could not place the MAP_JIT code region next to its data region");
#else
    (void)codeBytes, (void)dataBytes, (void)maxDistance;
    return FailText(error, "MAP_JIT regions exist only on macOS");
#endif
}

void JitRegion::Release() noexcept {
    if (code) munmap(code, codeSize);
    if (data) munmap(data, dataSize);
    code = data = nullptr;
    codeSize = dataSize = 0;
}

void AdviseHugePages(uint8_t* p, uint64_t size) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    madvise(p, size, MADV_HUGEPAGE);
#else
    (void)p, (void)size;
#endif
}

bool Commit(void*, uint64_t, Access) noexcept { return true; }

void SetJitWritable(bool writable) noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    // Per thread, takes effect immediately (APRR / SPRR register switch, no syscall): enabled = executable, not
    // writable. The call itself orders this thread's later instruction fetch, so no extra barrier is needed.
    pthread_jit_write_protect_np(writable ? 0 : 1);
#else
    (void)writable;
#endif
}

void FlushInstructionCache(const void* rx, uint64_t size) noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    sys_icache_invalidate(const_cast<void*>(rx), size);
#elif defined(__aarch64__)
    // compiler-rt's __clear_cache: DC CVAU over the range (by the executable alias's VA: AArch64 data caches behave
    // as PIPT, so cleaning through any alias cleans the lines the writable alias dirtied), DSB ISH, IC IVAU over the
    // range (broadcast to the inner shareable domain: every core's instruction cache), DSB ISH, ISB. It honours
    // CTR_EL0.IDC/DIC (skips the steps the CPU declares unnecessary) and reads the line sizes from CTR_EL0. DC CVAU
    // needs only read permission, which the RX view has.
    char* begin = static_cast<char*>(const_cast<void*>(rx));
    __builtin___clear_cache(begin, begin + size);
#else
    // x86-64 keeps instruction fetch coherent with stores (including through another virtual alias); the only thing
    // needed is that the compiler not sink the code stores past the publication that follows.
    (void)rx, (void)size;
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

}  // namespace poyo::vm
