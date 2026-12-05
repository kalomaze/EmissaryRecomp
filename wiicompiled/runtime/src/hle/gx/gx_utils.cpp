#include "gx_internal.h"
#include "runtime_log.h"

#include <atomic>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <string>

extern "C" {
int g_gxFrameCount = 0;
}

TexCopyState g_texCopyState;

uint32_t SpmPresentedFrames();
namespace {
std::string g_drawDumpScene;
int32_t g_drawDumpSceneOffset = 0;
std::atomic<int32_t> g_drawDumpTarget{[] {
    std::ifstream in("drawdump.txt");
    std::string first;
    in >> first;
    if (first.empty()) return -1;
    if (std::isdigit(static_cast<unsigned char>(first[0]))) return std::atoi(first.c_str());
    g_drawDumpScene = first;
    in >> g_drawDumpSceneOffset;
    return -1;
}()};
}  // namespace

int32_t SpmDumpTarget() { return g_drawDumpTarget.load(std::memory_order_relaxed); }

void NoteDrawDumpScene(const std::string& scene) {
    static std::atomic<bool> fired{false};
    if (!g_drawDumpScene.empty() && scene == g_drawDumpScene && !fired.exchange(true)) {
        g_drawDumpTarget.store(static_cast<int32_t>(SpmPresentedFrames()) + g_drawDumpSceneOffset,
                               std::memory_order_relaxed);
        RT_LOGF(RT_TAG_GX, "[drawdump] %s entered: dumping frame %d\n", scene.c_str(), SpmDumpTarget());
    }
}

GXColor DecodeGxColor(uint32_t colorWord) {
    GXColor color{};
    color.r = static_cast<uint8_t>((colorWord >> 24) & 0xFF);
    color.g = static_cast<uint8_t>((colorWord >> 16) & 0xFF);
    color.b = static_cast<uint8_t>((colorWord >> 8) & 0xFF);
    color.a = static_cast<uint8_t>(colorWord & 0xFF);
    return color;
}

void* GuestToHostPtr(uint32_t addr, size_t len) {
    if (addr == 0) return nullptr;
#if defined(__APPLE__)
    addr = CanonicalizeGxMainRamAddress(addr);
#endif
    try {
        return Memory::GetPointer(addr, len);
    } catch (const Memory::AccessViolation& e) {
        LogMemoryError(RT_TAG_GX, "GX guest pointer", e);
        return nullptr;
    }
}
