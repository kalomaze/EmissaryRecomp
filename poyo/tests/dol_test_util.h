// Shared retail main.dol loader and dirty-map image restorer for DOL tests (uses poyo_loader).
#pragma once

#include "loader/loader.h"
#include "mem/guest_memory.h"
#include "mem/layout.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace poyo_test {

struct MainDol {
    std::vector<uint8_t> file;
    poyo::loader::DolImage image;

    bool Load() {
        const char* env = std::getenv("POYO_MAIN_DOL");
        const std::string path = env && *env ? env : POYO_DISC_DIR "/DATA/sys/main.dol";
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            std::fprintf(stderr, "  main.dol: %s not found, skipped\n", path.c_str());
            return false;
        }
        uint8_t buf[1 << 16];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) file.insert(file.end(), buf, buf + n);
        std::fclose(f);
        std::string error;
        if (!poyo::loader::ParseDol(file.data(), file.size(), image, &error)) {
            std::fprintf(stderr, "  main.dol: %s\n", error.c_str());
            return false;
        }
        return true;
    }

    void PlaceInto(poyo::GuestMemory& mem) const {
        for (const poyo::loader::DolSection& s : image.sections)
            mem.Write(s.address, file.data() + s.fileOffset, s.size);
    }

    std::vector<uint32_t> Entries(poyo::GuestMemory& mem) const {
        return poyo::loader::DolFunctionEntries(mem, image);
    }
};

// Restores every 64-byte block dirtied in MEM1 (from `pristineMem1`), MEM2, and the locked cache (to zero).
// Optional `onRestore(user, addr, size)` lets runtime tests invalidate restored ranges in an Engine.
inline void RestoreDolImage(poyo::GuestMemory& m, const std::vector<uint8_t>& pristineMem1,
                            void (*onRestore)(void*, uint32_t, uint32_t) = nullptr, void* user = nullptr) {
    uint8_t* dirty = m.DirtyMap();
    static const uint8_t kZero[64] = {};
    constexpr uint32_t kMem1Blocks = static_cast<uint32_t>(poyo::layout::kMem1.size >> poyo::layout::kDirtyShift);
    for (uint32_t i = 0; i < kMem1Blocks; ++i) {
        if (dirty[i]) {
            const uint32_t addr = 0x80000000u + 64u * i;
            m.Write(addr, pristineMem1.data() + 64u * i, 64);
            if (onRestore) onRestore(user, addr, 64);
            dirty[i] = 0;
        }
    }
    for (const poyo::layout::Bank& bank : {poyo::layout::kMem2, poyo::layout::kLockedCache}) {
        const uint32_t first = bank.windowOffset >> poyo::layout::kDirtyShift;
        for (uint32_t i = 0; i < (bank.size >> poyo::layout::kDirtyShift); ++i) {
            if (dirty[first + i]) {
                const uint32_t addr = 0x80000000u + bank.windowOffset + 64u * i;
                m.Write(addr, kZero, 64);
                if (onRestore) onRestore(user, addr, 64);
                dirty[first + i] = 0;
            }
        }
    }
}

}  // namespace poyo_test
