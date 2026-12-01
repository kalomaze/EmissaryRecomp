// FontFileMap::Map (menu/font_file_map.h, not included: this file needs no ImGui).

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <utility>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <string>
#elif defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace FontFileMap {
namespace {

const void* MapFile(const char* utf8Path, size_t* size) {
#if defined(_WIN32)
    const int length = MultiByteToWideChar(CP_UTF8, 0, utf8Path, -1, nullptr, 0);
    if (length <= 0) return nullptr;
    std::wstring wide(static_cast<size_t>(length), L'\0');
    if (MultiByteToWideChar(CP_UTF8, 0, utf8Path, -1, wide.data(), length) <= 0) return nullptr;
    const HANDLE file = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return nullptr;
    const void* data = nullptr;
    LARGE_INTEGER bytes{};
    if (GetFileSizeEx(file, &bytes) && bytes.QuadPart > 0) {
        if (const HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr)) {
            data = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
            CloseHandle(mapping);  // the view keeps the mapping
        }
    }
    CloseHandle(file);
    if (data != nullptr) *size = static_cast<size_t>(bytes.QuadPart);
    return data;
#elif defined(__linux__) || defined(__APPLE__)
    const int fd = open(utf8Path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return nullptr;
    const void* data = nullptr;
    struct stat st {};
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
        void* map = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        if (map != MAP_FAILED) {
            data = map;
            *size = static_cast<size_t>(st.st_size);
        }
    }
    close(fd);  // the mapping stays
    return data;
#else
    return nullptr;
#endif
}

std::mutex g_mutex;
std::map<std::string, std::pair<const void*, size_t>> g_mapped;
// The addresses mappings start at lie in [g_lowest, g_highest]: Mapped() is asked about every block ImGui frees.
std::atomic<uintptr_t> g_lowest{UINTPTR_MAX}, g_highest{0};

}  // namespace

// One mapping per file: a face merged into several fonts is added once for each.
const void* Map(const char* utf8Path, size_t* size) {
    *size = 0;
    if (utf8Path == nullptr || utf8Path[0] == '\0') return nullptr;
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_mapped.find(utf8Path);
    if (it == g_mapped.end()) {
        size_t bytes = 0;
        const void* data = MapFile(utf8Path, &bytes);
        if (data == nullptr) return nullptr;
        it = g_mapped.emplace(utf8Path, std::make_pair(data, bytes)).first;
        const auto address = reinterpret_cast<uintptr_t>(data);
        g_lowest.store(std::min(g_lowest.load(), address));
        g_highest.store(std::max(g_highest.load(), address));
    }
    *size = it->second.second;
    return it->second.first;
}

bool Mapped(const void* data) {
    const auto address = reinterpret_cast<uintptr_t>(data);
    if (address < g_lowest.load(std::memory_order_relaxed) || address > g_highest.load(std::memory_order_relaxed))
        return false;
    std::lock_guard<std::mutex> lock(g_mutex);
    for (const auto& [path, mapping] : g_mapped)
        if (mapping.first == data) return true;
    return false;
}

}  // namespace FontFileMap
