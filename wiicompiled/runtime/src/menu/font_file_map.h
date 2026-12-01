#pragma once

// A font file for ImGui without a copy of it on the heap: the file is mapped read-only for the life of the program,
// so only the pages FreeType reads are in memory, and the system can drop them.

#include <imgui.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace FontFileMap {

// The file at `utf8Path` mapped read-only, never unmapped: its bytes and their count, or null when the platform has
// no mapping or the file can't be mapped.
const void* Map(const char* utf8Path, size_t* size);

// Whether `data` is what Map returned for some file.
bool Mapped(const void* data);

// ImGui copies font data it does not own (ImFontAtlas::AddFont), and frees the data it owns with its allocator. So
// the atlas is told it owns a mapping, and ImGui's free leaves mappings alone. Otherwise the allocator is ImGui's
// default, malloc and free.
inline void KeepMappingsOnImGuiFree() {
    static bool installed = false;
    if (installed) return;
    installed = true;
    ImGui::SetAllocatorFunctions([](size_t bytes, void*) { return std::malloc(bytes); },
                                 [](void* data, void*) {
                                     if (!Mapped(data)) std::free(data);
                                 });
}

// ImFontAtlas::AddFontFromFileTTF, with the file mapped and not read into memory. Where it can't be mapped, that
// call itself.
inline ImFont* AddFontFromFile(ImFontAtlas* atlas, const char* filename, float sizePixels, const ImFontConfig* config) {
    size_t size = 0;
    const void* data = Map(filename, &size);
    // AddFontFromMemoryTTF takes an int, and asserts on fewer than 100 bytes.
    if (data == nullptr || size <= 100 || size > 0x7FFFFFFFu) {
        return atlas->AddFontFromFileTTF(filename, sizePixels, config);
    }
    ImFontConfig cfg = config != nullptr ? *config : ImFontConfig();
    if (cfg.Name[0] == '\0') {  // as AddFontFromFileTTF: the file's name
        const char* p = filename;
        for (const char* q = filename; *q != '\0'; ++q) {
            if (*q == '/' || *q == '\\') p = q + 1;
        }
        std::snprintf(cfg.Name, sizeof cfg.Name, "%s", p);
    }
    KeepMappingsOnImGuiFree();
    cfg.FontDataOwnedByAtlas = true;  // read in place, never written; its free is KeepMappingsOnImGuiFree's
    return atlas->AddFontFromMemoryTTF(const_cast<void*>(data), static_cast<int>(size), sizePixels, &cfg);
}

}  // namespace FontFileMap
