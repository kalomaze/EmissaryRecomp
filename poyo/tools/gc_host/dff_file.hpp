#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace aurora::dff {

constexpr uint32_t kFileId = 0x0d01f1f0u;
constexpr uint32_t kVersion = 6u;
constexpr uint32_t kMinLoaderVersion = 1u;

constexpr uint32_t kBpMemSize = 256u;
constexpr uint32_t kCpMemSize = 256u;
constexpr uint32_t kXfMemSize = 4096u;
constexpr uint32_t kXfRegsSize = 88u;
constexpr uint32_t kTexMemSize = 1024u * 1024u;
constexpr uint32_t kMem1RetailSize = 24u * 1024u * 1024u;
constexpr uint32_t kMem2RetailSize = 64u * 1024u * 1024u;

enum class MemoryUpdateType : uint8_t {
  TextureMap = 0x01,
  XFData = 0x02,
  VertexStream = 0x04,
  TMEM = 0x08,
};

struct MemoryUpdate {
  uint32_t fifoPosition = 0;
  uint32_t address = 0;  // physical address (MEM1 0x00000000.., MEM2 0x10000000..)
  std::vector<uint8_t> data;
  MemoryUpdateType type = MemoryUpdateType::TextureMap;
};

struct FrameInfo {
  std::vector<uint8_t> fifoData;
  uint32_t fifoStart = 0;
  uint32_t fifoEnd = 0;
  std::vector<MemoryUpdate> memoryUpdates;  // sorted by fifoPosition
};

#pragma pack(push, 1)
struct FileHeader {
  uint32_t fileId = kFileId;
  uint32_t fileVersion = kVersion;
  uint32_t minLoaderVersion = kMinLoaderVersion;
  uint64_t bpMemOffset = 0;
  uint32_t bpMemSize = kBpMemSize;
  uint64_t cpMemOffset = 0;
  uint32_t cpMemSize = kCpMemSize;
  uint64_t xfMemOffset = 0;
  uint32_t xfMemSize = kXfMemSize;
  uint64_t xfRegsOffset = 0;
  uint32_t xfRegsSize = kXfRegsSize;
  uint64_t frameListOffset = 0;
  uint32_t frameCount = 0;
  uint32_t flags = 0;
  uint64_t texMemOffset = 0;
  uint32_t texMemSize = kTexMemSize;
  uint32_t mem1Size = kMem1RetailSize;
  uint32_t mem2Size = kMem2RetailSize;
  char gameId[8]{};
  uint8_t reserved[24]{};
};
static_assert(sizeof(FileHeader) == 128, "DFF FileHeader must be 128 bytes");

struct FileFrameInfo {
  uint64_t fifoDataOffset = 0;
  uint32_t fifoDataSize = 0;
  uint32_t fifoStart = 0;
  uint32_t fifoEnd = 0;
  uint64_t memoryUpdatesOffset = 0;
  uint32_t numMemoryUpdates = 0;
  uint8_t reserved[32]{};
};
static_assert(sizeof(FileFrameInfo) == 64, "DFF FileFrameInfo must be 64 bytes");

struct FileMemoryUpdate {
  uint32_t fifoPosition = 0;
  uint32_t address = 0;
  uint64_t dataOffset = 0;
  uint32_t dataSize = 0;
  uint8_t type = 0;
  uint8_t reserved[3]{};
};
static_assert(sizeof(FileMemoryUpdate) == 24, "DFF FileMemoryUpdate must be 24 bytes");
#pragma pack(pop)

struct DffFile {
  static constexpr uint32_t kFlagIsWii = 1u;

  std::array<uint32_t, kBpMemSize> bpMem{};
  std::array<uint32_t, kCpMemSize> cpMem{};
  std::array<uint32_t, kXfMemSize> xfMem{};
  std::array<uint32_t, kXfRegsSize> xfRegs{};
  std::vector<uint8_t> texMem = std::vector<uint8_t>(kTexMemSize, 0);

  uint32_t mem1Size = kMem1RetailSize;
  uint32_t mem2Size = kMem2RetailSize;
  uint32_t flags = kFlagIsWii;
  uint32_t version = kVersion;
  std::string gameId = "RSBE01";
  std::vector<FrameInfo> frames;

  bool isWii() const noexcept { return (flags & kFlagIsWii) != 0; }
  void setIsWii(bool wii) noexcept {
    if (wii) flags |= kFlagIsWii;
    else flags &= ~kFlagIsWii;
  }

  static bool ReadExact(std::FILE* f, void* dst, size_t bytes) {
    return bytes == 0 || std::fread(dst, 1, bytes, f) == bytes;
  }
  static bool WriteExact(std::FILE* f, const void* src, size_t bytes) {
    return bytes == 0 || std::fwrite(src, 1, bytes, f) == bytes;
  }
  static bool SeekAbs(std::FILE* f, uint64_t off) {
    return std::fseek(f, static_cast<long>(off), SEEK_SET) == 0;
  }
  static uint64_t TellAbs(std::FILE* f) {
    const long pos = std::ftell(f);
    return pos < 0 ? 0 : static_cast<uint64_t>(pos);
  }

  bool load(const std::string& path, std::string* errOut = nullptr) {
    auto fail = [&](const char* msg) {
      if (errOut) *errOut = msg;
      return false;
    };
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail("failed to open DFF file");
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};

    FileHeader hdr{};
    if (!ReadExact(f, &hdr, sizeof(hdr))) return fail("truncated DFF header");
    if (hdr.fileId != kFileId) return fail("invalid DFF magic");
    if (hdr.minLoaderVersion > kVersion) return fail("DFF min_loader_version too new");

    version = hdr.fileVersion;
    flags = hdr.flags;
    mem1Size = hdr.fileVersion < 5 ? kMem1RetailSize : hdr.mem1Size;
    mem2Size = hdr.fileVersion < 5 ? kMem2RetailSize : hdr.mem2Size;
    if (hdr.fileVersion >= 6) {
      size_t len = 0;
      while (len < sizeof(hdr.gameId) && hdr.gameId[len] != '\0') ++len;
      gameId.assign(hdr.gameId, len);
    } else {
      gameId = "00000000";
    }

    bpMem.fill(0);
    cpMem.fill(0);
    xfMem.fill(0);
    xfRegs.fill(0);
    texMem.assign(kTexMemSize, 0);

    if (hdr.bpMemSize > 0) {
      if (!SeekAbs(f, hdr.bpMemOffset)) return fail("seek bpMem failed");
      if (!ReadExact(f, bpMem.data(), std::min<uint32_t>(kBpMemSize, hdr.bpMemSize) * sizeof(uint32_t)))
        return fail("read bpMem failed");
    }
    if (hdr.cpMemSize > 0) {
      if (!SeekAbs(f, hdr.cpMemOffset)) return fail("seek cpMem failed");
      if (!ReadExact(f, cpMem.data(), std::min<uint32_t>(kCpMemSize, hdr.cpMemSize) * sizeof(uint32_t)))
        return fail("read cpMem failed");
    }
    if (hdr.xfMemSize > 0) {
      if (!SeekAbs(f, hdr.xfMemOffset)) return fail("seek xfMem failed");
      if (!ReadExact(f, xfMem.data(), std::min<uint32_t>(kXfMemSize, hdr.xfMemSize) * sizeof(uint32_t)))
        return fail("read xfMem failed");
    }
    if (hdr.xfRegsSize > 0) {
      if (!SeekAbs(f, hdr.xfRegsOffset)) return fail("seek xfRegs failed");
      if (!ReadExact(f, xfRegs.data(), std::min<uint32_t>(kXfRegsSize, hdr.xfRegsSize) * sizeof(uint32_t)))
        return fail("read xfRegs failed");
    }
    if (version >= 4 && hdr.texMemSize > 0 && hdr.texMemOffset > 0) {
      if (!SeekAbs(f, hdr.texMemOffset)) return fail("seek texMem failed");
      if (!ReadExact(f, texMem.data(), std::min<uint32_t>(kTexMemSize, hdr.texMemSize)))
        return fail("read texMem failed");
    }

    frames.clear();
    frames.resize(hdr.frameCount);
    std::vector<FileFrameInfo> rawFrames(hdr.frameCount);
    if (hdr.frameCount > 0) {
      if (!SeekAbs(f, hdr.frameListOffset)) return fail("seek frameList failed");
      if (!ReadExact(f, rawFrames.data(), rawFrames.size() * sizeof(FileFrameInfo)))
        return fail("read frameList failed");
    }

    for (uint32_t i = 0; i < hdr.frameCount; ++i) {
      const auto& rf = rawFrames[i];
      auto& dst = frames[i];
      dst.fifoStart = rf.fifoStart;
      dst.fifoEnd = rf.fifoEnd;
      dst.fifoData.resize(rf.fifoDataSize);
      if (rf.fifoDataSize > 0) {
        if (!SeekAbs(f, rf.fifoDataOffset)) return fail("seek fifoData failed");
        if (!ReadExact(f, dst.fifoData.data(), rf.fifoDataSize)) return fail("read fifoData failed");
      }
      if (rf.numMemoryUpdates > 0) {
        std::vector<FileMemoryUpdate> rawUpdates(rf.numMemoryUpdates);
        if (!SeekAbs(f, rf.memoryUpdatesOffset)) return fail("seek memoryUpdates failed");
        if (!ReadExact(f, rawUpdates.data(), rawUpdates.size() * sizeof(FileMemoryUpdate)))
          return fail("read memoryUpdates failed");
        dst.memoryUpdates.resize(rf.numMemoryUpdates);
        for (uint32_t u = 0; u < rf.numMemoryUpdates; ++u) {
          const auto& ru = rawUpdates[u];
          auto& mu = dst.memoryUpdates[u];
          mu.fifoPosition = ru.fifoPosition;
          mu.address = ru.address;
          mu.type = static_cast<MemoryUpdateType>(ru.type);
          mu.data.resize(ru.dataSize);
          if (ru.dataSize > 0) {
            if (!SeekAbs(f, ru.dataOffset)) return fail("seek memoryUpdate data failed");
            if (!ReadExact(f, mu.data.data(), ru.dataSize)) return fail("read memoryUpdate data failed");
          }
        }
        std::stable_sort(dst.memoryUpdates.begin(), dst.memoryUpdates.end(),
                         [](const MemoryUpdate& a, const MemoryUpdate& b) {
                           return a.fifoPosition < b.fifoPosition;
                         });
      }
    }
    return true;
  }

  bool save(const std::string& path, std::string* errOut = nullptr) const {
    auto fail = [&](const char* msg) {
      if (errOut) *errOut = msg;
      return false;
    };
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return fail("failed to open DFF output file");
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};

    auto pad = [&](size_t n) -> bool {
      static const uint8_t zeros[256]{};
      while (n > 0) {
        const size_t chunk = std::min(n, sizeof(zeros));
        if (!WriteExact(f, zeros, chunk)) return false;
        n -= chunk;
      }
      return true;
    };

    if (!pad(sizeof(FileHeader))) return fail("write header placeholder failed");
    const uint64_t frameListOffset = TellAbs(f);
    if (!pad(frames.size() * sizeof(FileFrameInfo))) return fail("write frameList placeholder failed");

    const uint64_t bpMemOffset = TellAbs(f);
    if (!WriteExact(f, bpMem.data(), bpMem.size() * sizeof(uint32_t))) return fail("write bpMem failed");

    const uint64_t cpMemOffset = TellAbs(f);
    if (!WriteExact(f, cpMem.data(), cpMem.size() * sizeof(uint32_t))) return fail("write cpMem failed");

    const uint64_t xfMemOffset = TellAbs(f);
    if (!WriteExact(f, xfMem.data(), xfMem.size() * sizeof(uint32_t))) return fail("write xfMem failed");

    const uint64_t xfRegsOffset = TellAbs(f);
    if (!WriteExact(f, xfRegs.data(), xfRegs.size() * sizeof(uint32_t))) return fail("write xfRegs failed");

    const uint64_t texMemOffset = TellAbs(f);
    if (texMem.size() >= kTexMemSize) {
      if (!WriteExact(f, texMem.data(), kTexMemSize)) return fail("write texMem failed");
    } else {
      if (!WriteExact(f, texMem.data(), texMem.size()) || !pad(kTexMemSize - texMem.size()))
        return fail("write texMem failed");
    }

    std::vector<FileFrameInfo> rawFrames(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
      const auto& sf = frames[i];
      auto& rf = rawFrames[i];
      rf.fifoDataOffset = TellAbs(f);
      rf.fifoDataSize = static_cast<uint32_t>(sf.fifoData.size());
      rf.fifoStart = sf.fifoStart;
      rf.fifoEnd = sf.fifoEnd;
      if (!WriteExact(f, sf.fifoData.data(), sf.fifoData.size())) return fail("write fifoData failed");

      rf.numMemoryUpdates = static_cast<uint32_t>(sf.memoryUpdates.size());
      rf.memoryUpdatesOffset = TellAbs(f);
      if (!sf.memoryUpdates.empty()) {
        const uint64_t updateListOff = TellAbs(f);
        if (!pad(sf.memoryUpdates.size() * sizeof(FileMemoryUpdate)))
          return fail("write memoryUpdates placeholder failed");
        std::vector<FileMemoryUpdate> rawUpdates(sf.memoryUpdates.size());
        for (size_t u = 0; u < sf.memoryUpdates.size(); ++u) {
          const auto& mu = sf.memoryUpdates[u];
          auto& ru = rawUpdates[u];
          ru.fifoPosition = mu.fifoPosition;
          ru.address = mu.address;
          ru.dataOffset = TellAbs(f);
          ru.dataSize = static_cast<uint32_t>(mu.data.size());
          ru.type = static_cast<uint8_t>(mu.type);
          if (!WriteExact(f, mu.data.data(), mu.data.size())) return fail("write memoryUpdate data failed");
        }
        const uint64_t endPos = TellAbs(f);
        if (!SeekAbs(f, updateListOff) ||
            !WriteExact(f, rawUpdates.data(), rawUpdates.size() * sizeof(FileMemoryUpdate)) ||
            !SeekAbs(f, endPos)) {
          return fail("patch memoryUpdates list failed");
        }
      }
    }

    FileHeader hdr{};
    hdr.fileId = kFileId;
    hdr.fileVersion = kVersion;
    hdr.minLoaderVersion = kMinLoaderVersion;
    hdr.bpMemOffset = bpMemOffset;
    hdr.bpMemSize = kBpMemSize;
    hdr.cpMemOffset = cpMemOffset;
    hdr.cpMemSize = kCpMemSize;
    hdr.xfMemOffset = xfMemOffset;
    hdr.xfMemSize = kXfMemSize;
    hdr.xfRegsOffset = xfRegsOffset;
    hdr.xfRegsSize = kXfRegsSize;
    hdr.frameListOffset = frameListOffset;
    hdr.frameCount = static_cast<uint32_t>(frames.size());
    hdr.flags = flags;
    hdr.texMemOffset = texMemOffset;
    hdr.texMemSize = kTexMemSize;
    hdr.mem1Size = mem1Size;
    hdr.mem2Size = mem2Size;
    std::memset(hdr.gameId, 0, sizeof(hdr.gameId));
    std::memcpy(hdr.gameId, gameId.data(), std::min(gameId.size(), sizeof(hdr.gameId)));

    if (!SeekAbs(f, 0) || !WriteExact(f, &hdr, sizeof(hdr))) return fail("write header failed");
    if (!rawFrames.empty()) {
      if (!SeekAbs(f, frameListOffset) ||
          !WriteExact(f, rawFrames.data(), rawFrames.size() * sizeof(FileFrameInfo))) {
        return fail("write frameList failed");
      }
    }
    return true;
  }
};

}  // namespace aurora::dff
