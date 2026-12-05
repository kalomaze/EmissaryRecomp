// vm.h on Windows 10 1803+ (VirtualAlloc2 / MapViewOfFile3 placeholders; wiicompiled's lean_window.cpp and Dolphin's
// MemArenaWin.cpp use the same calls). A reservation is one placeholder; each piece is split off it
// (VirtualFree(MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)) and replaced by a commit (VirtualAlloc2 MEM_REPLACE_PLACEHOLDER)
// or a section view (MapViewOfFile3 MEM_REPLACE_PLACEHOLDER). The two functions are looked up per reservation from
// kernelbase.dll so the binary still starts (and reports a clear error) on older Windows.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "mem/vm.h"

#include "base/base.h"

#include <algorithm>
#include <cstdio>

namespace poyo::vm {

namespace {
// Declared here so the build does not depend on the SDK / mingw headers that first shipped them.
constexpr DWORD kMemReplacePlaceholder = 0x00004000;
constexpr DWORD kMemReservePlaceholder = 0x00040000;
constexpr DWORD kMemPreservePlaceholder = 0x00000002;
using VirtualAlloc2Fn = PVOID(WINAPI*)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, void*, ULONG);
using MapViewOfFile3Fn = PVOID(WINAPI*)(HANDLE, HANDLE, PVOID, ULONG64, SIZE_T, ULONG, ULONG, void*, ULONG);

// The zero section ZeroReadOnly repeats. 16 MiB keeps the view count near a hundred for the ~1.6 GiB of zero space
// while charging only 16 MiB of commit (physical pages appear only for pages actually read, shared by all views).
constexpr uint64_t kZeroSectionSize = 16ull << 20;

bool FailText(std::string* error, const char* text) noexcept {
    if (error) *error = text;
    return false;
}

DWORD PageProt(Access access) noexcept {
    switch (access) {
        case Access::None: return PAGE_NOACCESS;
        case Access::Read: return PAGE_READONLY;
        case Access::ReadWrite: return PAGE_READWRITE;
        case Access::ReadExecute: return PAGE_EXECUTE_READ;
    }
    return PAGE_NOACCESS;
}

SYSTEM_INFO SystemInfo() noexcept {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return info;
}
}  // namespace

bool Fail(std::string* error, const char* what) noexcept {
    const DWORD code = GetLastError();
    if (error) {
        char text[160] = {};
        FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, text,
                       sizeof text - 1, nullptr);
        for (char* p = text; *p; ++p)
            if (*p == '\r' || *p == '\n') *p = ' ';
        char buffer[256];
        std::snprintf(buffer, sizeof buffer, "%s failed: %s(error %lu)", what, text, static_cast<unsigned long>(code));
        *error = buffer;
    }
    return false;
}

size_t PageSize() noexcept { return SystemInfo().dwPageSize; }
size_t MapGranularity() noexcept { return SystemInfo().dwAllocationGranularity; }

bool SharedObject::Create(uint64_t size, bool executable, std::string* error, bool lazy) noexcept {
    Close();
    // A pagefile-backed section: SEC_RESERVE when lazy (0 commit charge until vm::Commit on the mapped views),
    // SEC_COMMIT (the default) otherwise.
    const DWORD prot = (executable ? PAGE_EXECUTE_READWRITE : PAGE_READWRITE) | (lazy ? SEC_RESERVE : 0u);
    HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, prot, static_cast<DWORD>(size >> 32),
                                        static_cast<DWORD>(size), nullptr);
    if (!section) return Fail(error, "CreateFileMapping");
    handle_ = reinterpret_cast<intptr_t>(section);
    size_ = size;
    return true;
}

void SharedObject::Close() noexcept {
    if (handle_ == kInvalid) return;
    CloseHandle(reinterpret_cast<HANDLE>(handle_));
    handle_ = kInvalid;
    size_ = 0;
}

uint8_t* MapViewAnywhere(const SharedObject& object, uint64_t objectOffset, uint64_t size, Access access,
                         std::string* error) noexcept {
    const DWORD desired = access == Access::ReadExecute ? (FILE_MAP_READ | FILE_MAP_EXECUTE)
                          : access == Access::ReadWrite ? FILE_MAP_WRITE
                                                        : FILE_MAP_READ;
    void* view = MapViewOfFile(reinterpret_cast<HANDLE>(object.handle()), desired, static_cast<DWORD>(objectOffset >> 32),
                               static_cast<DWORD>(objectOffset), static_cast<SIZE_T>(size));
    if (!view) {
        Fail(error, "MapViewOfFile");
        return nullptr;
    }
    return static_cast<uint8_t*>(view);
}

void UnmapViewAnywhere(uint8_t* view, uint64_t) noexcept {
    if (view) UnmapViewOfFile(view);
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

bool Reservation::Split(uint64_t offset, uint64_t size) noexcept {
    // Carves [offset, + size) out of the placeholder holding it. A placeholder of exactly that extent cannot be split
    // and the call fails harmlessly; the replace that follows reports real errors.
    VirtualFree(data_ + offset, static_cast<SIZE_T>(size), MEM_RELEASE | kMemPreservePlaceholder);
    return true;
}

bool Reservation::Reserve(uint64_t size, uint64_t granule, std::string* error) noexcept {
    Release();
    const uint64_t host = MapGranularity();
    granule_ = granule > host ? granule : host;
    if ((granule_ & (granule_ - 1)) != 0 || size % granule_ != 0) return FailText(error, "bad reservation granule");
    HMODULE kernelBase = GetModuleHandleW(L"kernelbase.dll");
    if (!kernelBase) kernelBase = LoadLibraryW(L"kernelbase.dll");
    if (kernelBase) {
        virtualAlloc2_ = reinterpret_cast<void*>(GetProcAddress(kernelBase, "VirtualAlloc2"));
        mapViewOfFile3_ = reinterpret_cast<void*>(GetProcAddress(kernelBase, "MapViewOfFile3"));
    }
    if (!virtualAlloc2_ || !mapViewOfFile3_)
        return FailText(error, "VirtualAlloc2 / MapViewOfFile3 unavailable (Poyo needs Windows 10 1803 or newer)");
    void* p = reinterpret_cast<VirtualAlloc2Fn>(virtualAlloc2_)(GetCurrentProcess(), nullptr, static_cast<SIZE_T>(size),
                                                                 MEM_RESERVE | kMemReservePlaceholder, PAGE_NOACCESS,
                                                                 nullptr, 0);
    if (!p) return Fail(error, "VirtualAlloc2(placeholder)");
    data_ = static_cast<uint8_t*>(p);
    size_ = size;
    return true;
}

bool Reservation::Private(uint64_t offset, uint64_t size, Access access, std::string* error, bool lazy) noexcept {
    if (!CheckPiece(offset, size, error)) return false;
    Split(offset, size);
    if (access == Access::None) {
        // Stays a (now separate) placeholder: no access. Remembered so Release frees it by its own base.
        pieces_.push_back({offset, size, PieceKind::Private});
        return true;
    }
    const DWORD type = MEM_RESERVE | kMemReplacePlaceholder | (lazy ? 0u : MEM_COMMIT);
    void* p = reinterpret_cast<VirtualAlloc2Fn>(virtualAlloc2_)(GetCurrentProcess(), data_ + offset,
                                                                 static_cast<SIZE_T>(size), type, PageProt(access),
                                                                 nullptr, 0);
    // Split already carved a separate placeholder at [offset, offset + size); record it even on failure so Release()
    // frees it cleanly instead of leaking the split placeholder.
    pieces_.push_back({offset, size, PieceKind::Private});
    if (p != data_ + offset) return Fail(error, lazy ? "VirtualAlloc2(reserve piece)" : "VirtualAlloc2(commit piece)");
    return true;
}

bool Reservation::ZeroReadOnly(uint64_t offset, uint64_t size, std::string* error) noexcept {
    if (!CheckPiece(offset, size, error)) return false;
    if (!zeroSection_) {
        zeroSection_ = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READONLY,
                                          static_cast<DWORD>(kZeroSectionSize >> 32),
                                          static_cast<DWORD>(kZeroSectionSize), nullptr);
        if (!zeroSection_) return Fail(error, "CreateFileMapping(zero section)");
    }
    for (uint64_t at = offset, end = offset + size; at < end;) {
        // Chunks end on section-size boundaries of the reservation so neighbouring ranges reuse the same cut points.
        const uint64_t next = std::min(end, AlignDown(at, kZeroSectionSize) + kZeroSectionSize);
        const uint64_t chunk = next - at;
        Split(at, chunk);
        void* p = reinterpret_cast<MapViewOfFile3Fn>(mapViewOfFile3_)(zeroSection_, GetCurrentProcess(), data_ + at, 0,
                                                                       static_cast<SIZE_T>(chunk),
                                                                       kMemReplacePlaceholder, PAGE_READONLY, nullptr, 0);
        if (p != data_ + at) {
            pieces_.push_back({at, chunk, PieceKind::Private});
            return Fail(error, "MapViewOfFile3(zero view)");
        }
        pieces_.push_back({at, chunk, PieceKind::View});
        at = next;
    }
    return true;
}

bool Reservation::View(const SharedObject& object, uint64_t objectOffset, uint64_t offset, uint64_t size,
                       Access access, std::string* error) noexcept {
    if (!CheckPiece(offset, size, error)) return false;
    if (!object.valid() || objectOffset > object.size() || size > object.size() - objectOffset)
        return FailText(error, "view outside its object");
    Split(offset, size);
    void* p = reinterpret_cast<MapViewOfFile3Fn>(mapViewOfFile3_)(reinterpret_cast<HANDLE>(object.handle()),
                                                                   GetCurrentProcess(), data_ + offset, objectOffset,
                                                                   static_cast<SIZE_T>(size), kMemReplacePlaceholder,
                                                                   PageProt(access), nullptr, 0);
    if (p != data_ + offset) {
        pieces_.push_back({offset, size, PieceKind::Private});
        return Fail(error, "MapViewOfFile3(view)");
    }
    pieces_.push_back({offset, size, PieceKind::View});
    return true;
}

void Reservation::Release() noexcept {
    if (data_) {
        // Every placed piece is its own allocation; every stretch between them is one leftover placeholder (each
        // piece was split off at both its ends).
        std::sort(pieces_.begin(), pieces_.end(), [](const Piece& a, const Piece& b) { return a.offset < b.offset; });
        uint64_t cursor = 0;
        for (const Piece& piece : pieces_) {
            if (piece.offset > cursor) VirtualFree(data_ + cursor, 0, MEM_RELEASE);
            if (piece.kind == PieceKind::View)
                UnmapViewOfFile(data_ + piece.offset);
            else
                VirtualFree(data_ + piece.offset, 0, MEM_RELEASE);
            cursor = piece.offset + piece.size;
        }
        if (cursor < size_) VirtualFree(data_ + cursor, 0, MEM_RELEASE);
    }
    pieces_.clear();
    if (zeroSection_) CloseHandle(zeroSection_);
    zeroSection_ = nullptr;
    data_ = nullptr;
    size_ = 0;
}

bool JitRegion::Create(uint64_t, uint64_t, uint64_t, std::string* error) noexcept {
    return FailText(error, "MAP_JIT regions exist only on macOS");
}
void JitRegion::Release() noexcept {}

bool Commit(void* address, uint64_t size, Access access) noexcept {
    return VirtualAlloc(address, static_cast<SIZE_T>(size), MEM_COMMIT, PageProt(access)) != nullptr;
}

void AdviseHugePages(uint8_t*, uint64_t) noexcept {}

void SetJitWritable(bool) noexcept {}

void FlushInstructionCache(const void* rx, uint64_t size) noexcept {
    // A no-op on x86-64 hardware, but the documented contract for code written through another view.
    ::FlushInstructionCache(GetCurrentProcess(), rx, static_cast<SIZE_T>(size));
}

}  // namespace poyo::vm
