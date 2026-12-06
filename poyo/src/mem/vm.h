// Poyo: the host virtual-memory primitives src/mem builds on (internal to src/mem; platform headers stay in
// vm_posix.cpp / vm_win.cpp). Three ideas cover every OS:
//   - a Reservation: an inaccessible address range, later carved in place into private memory, read-only zero memory
//     and views of shared objects (POSIX: PROT_NONE mmap + mprotect / MAP_FIXED; Windows: one VirtualAlloc2
//     placeholder split and replaced piece by piece);
//   - a SharedObject: memory that several views alias (Linux memfd, macOS mach memory entry, Windows pagefile
//     section);
//   - the macOS MAP_JIT region, which cannot be a shared object (see JitRegion).
// No global state: each Reservation owns its OS handles and looks up what it needs per instance.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace poyo::vm {

// The host's page size (4 KiB on x86-64 and most AArch64 Linux, 16 KiB on Apple Silicon and some AArch64 Linux).
size_t PageSize() noexcept;
// The alignment every mapping address and size must have: the page size on POSIX, the 64 KiB allocation granularity
// on Windows (MapViewOfFile3 and placeholder splits work at that granularity).
size_t MapGranularity() noexcept;

enum class Access : uint8_t { None, Read, ReadWrite, ReadExecute };

class SharedObject {
public:
    SharedObject() = default;
    ~SharedObject() { Close(); }
    SharedObject(const SharedObject&) = delete;
    SharedObject& operator=(const SharedObject&) = delete;

    // A zero-filled object of `size` bytes. `executable`: views may be mapped ReadExecute (Linux: MFD_EXEC where the
    // kernel knows it, so vm.memfd_noexec does not seal it; Windows: a PAGE_EXECUTE_READWRITE section).
    // `lazy`: on Windows uses SEC_RESERVE (0 commit charge until vm::Commit is called on its views); POSIX is always
    // demand-paged.
    bool Create(uint64_t size, bool executable, std::string* error, bool lazy = false) noexcept;
    // Drops this handle. Mapped views keep the object alive, so callers close it once every view is placed.
    void Close() noexcept;
    bool valid() const noexcept { return handle_ != kInvalid; }
    uint64_t size() const noexcept { return size_; }
    intptr_t handle() const noexcept { return handle_; }

private:
    static constexpr intptr_t kInvalid = -1;
    intptr_t handle_ = kInvalid;  // fd (Linux), mach port (macOS), HANDLE (Windows)
    uint64_t size_ = 0;
};

// Maps a view of `object` anywhere (outside any reservation); null on failure. The executable memory's writable view.
uint8_t* MapViewAnywhere(const SharedObject& object, uint64_t objectOffset, uint64_t size, Access access,
                         std::string* error) noexcept;
void UnmapViewAnywhere(uint8_t* view, uint64_t size) noexcept;

class Reservation {
public:
    Reservation() = default;
    ~Reservation() { Release(); }
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;

    // Reserves `size` inaccessible bytes. `granule` (0 = MapGranularity()) is the alignment every later piece's
    // offset and size must have; a larger value than the host's lets tests prove the layout never depends on 4 KiB
    // pages (a misaligned piece then fails here, exactly as it would on a 16 KiB / 64 KiB host).
    bool Reserve(uint64_t size, uint64_t granule, std::string* error) noexcept;
    // The reservation starts 2 MiB aligned on POSIX (huge-page boundaries), 64 KiB aligned on Windows.
    // Demand-zero private memory with `access` (None leaves the range inaccessible). `lazy`: on Windows reserves the
    // range without committing pages (0 commit charge until vm::Commit); POSIX is always demand-paged.
    bool Private(uint64_t offset, uint64_t size, Access access, std::string* error, bool lazy = false) noexcept;
    // Memory that reads as zero, never faults on a read, faults on a write, and costs (next to) no physical memory or
    // commit charge. POSIX: PROT_READ anonymous pages (reads map the shared zero page). Windows: read-only views of
    // one small zero section repeated over the range (Dolphin's LazyMemoryRegion trick), so ~1.6 GiB of it commits
    // only the section's 16 MiB.
    bool ZeroReadOnly(uint64_t offset, uint64_t size, std::string* error) noexcept;
    // A view of [objectOffset, + size) of `object` at `offset` (ReadWrite or ReadExecute).
    bool View(const SharedObject& object, uint64_t objectOffset, uint64_t offset, uint64_t size, Access access,
              std::string* error) noexcept;
    // Unmaps every piece and the reservation. Safe on a partly built or empty reservation.
    void Release() noexcept;

    uint8_t* data() const noexcept { return data_; }
    uint64_t size() const noexcept { return size_; }
    uint64_t granule() const noexcept { return granule_; }

private:
    bool CheckPiece(uint64_t offset, uint64_t size, std::string* error) const noexcept;

    uint8_t* data_ = nullptr;
    uint64_t size_ = 0;
    uint64_t granule_ = 0;
#if defined(_WIN32)
    // Windows frees each piece by its own call, so the pieces are remembered (offset order is restored at release).
    enum class PieceKind : uint8_t { Private, View };
    struct Piece {
        uint64_t offset;
        uint64_t size;
        PieceKind kind;
    };
    std::vector<Piece> pieces_;
    void* zeroSection_ = nullptr;  // HANDLE of the zero section ZeroReadOnly repeats, created on first use
    void* virtualAlloc2_ = nullptr;
    void* mapViewOfFile3_ = nullptr;
    bool Split(uint64_t offset, uint64_t size) noexcept;
#endif
};

// macOS arm64 only: a MAP_JIT region (RWX at the VM level, toggled per thread between writable and executable by
// pthread_jit_write_protect_np) followed, at a fixed distance, by a plain RW data region. Elsewhere Create fails.
struct JitRegion {
    uint8_t* code = nullptr;
    uint8_t* data = nullptr;
    uint64_t codeSize = 0;
    uint64_t dataSize = 0;
    // Maps both. The data region must start within `maxDistance` bytes of every code byte.
    bool Create(uint64_t codeBytes, uint64_t dataBytes, uint64_t maxDistance, std::string* error) noexcept;
    void Release() noexcept;
};
// Per-thread MAP_JIT protection (macOS; no-ops elsewhere): writable == true lets this thread write MAP_JIT pages and
// forbids it to execute them.
void SetJitWritable(bool writable) noexcept;
// Makes freshly written code at the executable address `rx` visible to instruction fetch: AArch64 data-cache clean
// + instruction-cache invalidate to the point of unification (inner shareable, so every core), x86-64 nothing but a
// compiler barrier (the hardware keeps instruction fetch coherent with stores); Windows FlushInstructionCache.
void FlushInstructionCache(const void* rx, uint64_t size) noexcept;

// Commits a range inside a lazy SharedObject view or lazy Reservation::Private piece (page-aligned; no-op on POSIX).
bool Commit(void* address, uint64_t size, Access access) noexcept;

// Hints that [p, p + size) (page aligned, private anonymous memory) should use huge pages. No-op where unsupported.
void AdviseHugePages(uint8_t* p, uint64_t size) noexcept;

// Appends "<what> failed: <OS error text>" to *error (if error is non-null) and returns false.
bool Fail(std::string* error, const char* what) noexcept;

}  // namespace poyo::vm
