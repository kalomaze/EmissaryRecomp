#include "efb_ram_encoder.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>

namespace aurora::gfx::efb_ram {
namespace {

struct Pixel {
  uint8_t r;
  uint8_t g;
  uint8_t b;
  uint8_t a;
};

struct BlockInfo {
  uint32_t width;
  uint32_t height;
  uint32_t bytes;
};

enum class Layout {
  I4,
  I8,
  IA4,
  IA8,
  RGB565,
  RGB5A3,
  RGBA8,
};

bool describe(GXTexFmt format, Layout& layout, BlockInfo& block) noexcept {
  switch (format) {
  case GX_TF_I4:
  case GX_CTF_R4:
    layout = Layout::I4;
    block = {8, 8, 32};
    return true;
  case GX_TF_I8:
  case GX_CTF_A8:
  case GX_CTF_R8:
  case GX_CTF_G8:
  case GX_CTF_B8:
    layout = Layout::I8;
    block = {8, 4, 32};
    return true;
  case GX_TF_IA4:
  case GX_CTF_RA4:
    layout = Layout::IA4;
    block = {8, 4, 32};
    return true;
  case GX_TF_IA8:
  case GX_TF_Z16:
  case GX_CTF_RA8:
  case GX_CTF_RG8:
  case GX_CTF_GB8:
    layout = Layout::IA8;
    block = {4, 4, 32};
    return true;
  case GX_TF_RGB565:
    layout = Layout::RGB565;
    block = {4, 4, 32};
    return true;
  case GX_TF_RGB5A3:
    layout = Layout::RGB5A3;
    block = {4, 4, 32};
    return true;
  case GX_TF_RGBA8:
  case GX_TF_Z24X8:
    layout = Layout::RGBA8;
    block = {4, 4, 64};
    return true;
  default:
    return false;
  }
}

template <HostPixelOrder Order>
inline Pixel load_host_pixel(const uint8_t* src) noexcept {
  if constexpr (Order == HostPixelOrder::BGRA) {
    return {src[2], src[1], src[0], src[3]};
  } else {
    return {src[0], src[1], src[2], src[3]};
  }
}

void write_be16(uint8_t*& dst, uint16_t value) noexcept {
  *dst++ = static_cast<uint8_t>(value >> 8);
  *dst++ = static_cast<uint8_t>(value);
}

template <HostPixelOrder Order>
bool encode_order(uint8_t* dst, Layout layout, BlockInfo block, uint32_t guestWidth, uint32_t guestHeight,
                  const uint8_t* hostPixels, uint32_t hostWidth, uint32_t hostHeight,
                  uint32_t hostBytesPerRow) noexcept {
  const uint32_t blocksX = (guestWidth + block.width - 1) / block.width;
  const uint32_t blocksY = (guestHeight + block.height - 1) / block.height;
  const uint32_t paddedW = blocksX * block.width;
  const uint32_t paddedH = blocksY * block.height;
  const bool oneToOne = (hostWidth == guestWidth && hostHeight == guestHeight);

  // Precompute host byte-offsets per guest X and row pointers per guest Y once (O(W+H) instead of
  // two 64-bit integer divisions per pixel).
  std::array<uint32_t, 1024> stackHostX;
  std::array<uint32_t, 1024> stackHostY;
  std::unique_ptr<uint32_t[]> heapHostX;
  std::unique_ptr<uint32_t[]> heapHostY;
  uint32_t* hostXOff = stackHostX.data();
  uint32_t* hostYRow = stackHostY.data();
  if (paddedW > stackHostX.size()) {
    heapHostX = std::make_unique_for_overwrite<uint32_t[]>(paddedW);
    hostXOff = heapHostX.get();
  }
  if (paddedH > stackHostY.size()) {
    heapHostY = std::make_unique_for_overwrite<uint32_t[]>(paddedH);
    hostYRow = heapHostY.get();
  }
  if (oneToOne) {
    for (uint32_t gx = 0; gx < paddedW; ++gx) {
      hostXOff[gx] = std::min(gx, guestWidth - 1) * 4u;
    }
    for (uint32_t gy = 0; gy < paddedH; ++gy) {
      hostYRow[gy] = std::min(gy, guestHeight - 1);
    }
  } else {
    const uint64_t denomX = static_cast<uint64_t>(guestWidth) * 2ull;
    const uint64_t denomY = static_cast<uint64_t>(guestHeight) * 2ull;
    for (uint32_t gx = 0; gx < paddedW; ++gx) {
      const uint32_t cgx = std::min(gx, guestWidth - 1);
      const uint32_t hx = std::min<uint32_t>(
          static_cast<uint32_t>(((static_cast<uint64_t>(cgx) * 2ull + 1ull) * hostWidth) / denomX), hostWidth - 1);
      hostXOff[gx] = hx * 4u;
    }
    for (uint32_t gy = 0; gy < paddedH; ++gy) {
      const uint32_t cgy = std::min(gy, guestHeight - 1);
      hostYRow[gy] = std::min<uint32_t>(
          static_cast<uint32_t>(((static_cast<uint64_t>(cgy) * 2ull + 1ull) * hostHeight) / denomY), hostHeight - 1);
    }
  }

  switch (layout) {
  case Layout::RGBA8:
    for (uint32_t blockY = 0; blockY < blocksY; ++blockY) {
      const uint8_t* rows[4] = {
          hostPixels + static_cast<size_t>(hostYRow[blockY * 4 + 0]) * hostBytesPerRow,
          hostPixels + static_cast<size_t>(hostYRow[blockY * 4 + 1]) * hostBytesPerRow,
          hostPixels + static_cast<size_t>(hostYRow[blockY * 4 + 2]) * hostBytesPerRow,
          hostPixels + static_cast<size_t>(hostYRow[blockY * 4 + 3]) * hostBytesPerRow,
      };
      for (uint32_t blockX = 0; blockX < blocksX; ++blockX) {
        uint8_t* ar = dst + (static_cast<size_t>(blockY) * blocksX + blockX) * 64u;
        uint8_t* gb = ar + 32;
        const uint32_t* xOffs = hostXOff + blockX * 4u;
        for (uint32_t y = 0; y < 4; ++y) {
          const uint8_t* row = rows[y];
          for (uint32_t x = 0; x < 4; ++x) {
            const Pixel p = load_host_pixel<Order>(row + xOffs[x]);
            *ar++ = p.a;
            *ar++ = p.r;
            *gb++ = p.g;
            *gb++ = p.b;
          }
        }
      }
    }
    return true;
  case Layout::I4:
    for (uint32_t blockY = 0; blockY < blocksY; ++blockY) {
      for (uint32_t blockX = 0; blockX < blocksX; ++blockX) {
        uint8_t* out = dst + (static_cast<size_t>(blockY) * blocksX + blockX) * 32u;
        const uint32_t* xOffs = hostXOff + blockX * 8u;
        for (uint32_t y = 0; y < 8; ++y) {
          const uint8_t* row = hostPixels + static_cast<size_t>(hostYRow[blockY * 8 + y]) * hostBytesPerRow;
          for (uint32_t x = 0; x < 8; x += 2) {
            const Pixel first = load_host_pixel<Order>(row + xOffs[x]);
            const Pixel second = load_host_pixel<Order>(row + xOffs[x + 1]);
            *out++ = static_cast<uint8_t>((first.r & 0xf0) | (second.r >> 4));
          }
        }
      }
    }
    return true;
  case Layout::I8:
    for (uint32_t blockY = 0; blockY < blocksY; ++blockY) {
      for (uint32_t blockX = 0; blockX < blocksX; ++blockX) {
        uint8_t* out = dst + (static_cast<size_t>(blockY) * blocksX + blockX) * 32u;
        const uint32_t* xOffs = hostXOff + blockX * 8u;
        for (uint32_t y = 0; y < 4; ++y) {
          const uint8_t* row = hostPixels + static_cast<size_t>(hostYRow[blockY * 4 + y]) * hostBytesPerRow;
          for (uint32_t x = 0; x < 8; ++x) {
            *out++ = load_host_pixel<Order>(row + xOffs[x]).r;
          }
        }
      }
    }
    return true;
  case Layout::IA4:
    for (uint32_t blockY = 0; blockY < blocksY; ++blockY) {
      for (uint32_t blockX = 0; blockX < blocksX; ++blockX) {
        uint8_t* out = dst + (static_cast<size_t>(blockY) * blocksX + blockX) * 32u;
        const uint32_t* xOffs = hostXOff + blockX * 8u;
        for (uint32_t y = 0; y < 4; ++y) {
          const uint8_t* row = hostPixels + static_cast<size_t>(hostYRow[blockY * 4 + y]) * hostBytesPerRow;
          for (uint32_t x = 0; x < 8; ++x) {
            const Pixel p = load_host_pixel<Order>(row + xOffs[x]);
            *out++ = static_cast<uint8_t>((p.a & 0xf0) | (p.r >> 4));
          }
        }
      }
    }
    return true;
  case Layout::IA8:
    for (uint32_t blockY = 0; blockY < blocksY; ++blockY) {
      for (uint32_t blockX = 0; blockX < blocksX; ++blockX) {
        uint8_t* out = dst + (static_cast<size_t>(blockY) * blocksX + blockX) * 32u;
        const uint32_t* xOffs = hostXOff + blockX * 4u;
        for (uint32_t y = 0; y < 4; ++y) {
          const uint8_t* row = hostPixels + static_cast<size_t>(hostYRow[blockY * 4 + y]) * hostBytesPerRow;
          for (uint32_t x = 0; x < 4; ++x) {
            const Pixel p = load_host_pixel<Order>(row + xOffs[x]);
            *out++ = p.a;
            *out++ = p.r;
          }
        }
      }
    }
    return true;
  case Layout::RGB565:
    for (uint32_t blockY = 0; blockY < blocksY; ++blockY) {
      for (uint32_t blockX = 0; blockX < blocksX; ++blockX) {
        uint8_t* out = dst + (static_cast<size_t>(blockY) * blocksX + blockX) * 32u;
        const uint32_t* xOffs = hostXOff + blockX * 4u;
        for (uint32_t y = 0; y < 4; ++y) {
          const uint8_t* row = hostPixels + static_cast<size_t>(hostYRow[blockY * 4 + y]) * hostBytesPerRow;
          for (uint32_t x = 0; x < 4; ++x) {
            const Pixel p = load_host_pixel<Order>(row + xOffs[x]);
            const uint16_t packed = static_cast<uint16_t>(((p.r >> 3) << 11) | ((p.g >> 2) << 5) | (p.b >> 3));
            write_be16(out, packed);
          }
        }
      }
    }
    return true;
  case Layout::RGB5A3:
    for (uint32_t blockY = 0; blockY < blocksY; ++blockY) {
      for (uint32_t blockX = 0; blockX < blocksX; ++blockX) {
        uint8_t* out = dst + (static_cast<size_t>(blockY) * blocksX + blockX) * 32u;
        const uint32_t* xOffs = hostXOff + blockX * 4u;
        for (uint32_t y = 0; y < 4; ++y) {
          const uint8_t* row = hostPixels + static_cast<size_t>(hostYRow[blockY * 4 + y]) * hostBytesPerRow;
          for (uint32_t x = 0; x < 4; ++x) {
            const Pixel p = load_host_pixel<Order>(row + xOffs[x]);
            const uint16_t packed =
                p.a >= 224
                    ? static_cast<uint16_t>(0x8000 | ((p.r >> 3) << 10) | ((p.g >> 3) << 5) | (p.b >> 3))
                    : static_cast<uint16_t>(((p.a >> 5) << 12) | ((p.r >> 4) << 8) | ((p.g >> 4) << 4) | (p.b >> 4));
            write_be16(out, packed);
          }
        }
      }
    }
    return true;
  }
  return false;
}

} // namespace

bool supports_format(GXTexFmt format) noexcept {
  Layout layout{};
  BlockInfo block{};
  return describe(format, layout, block);
}

size_t encoded_size(GXTexFmt format, uint32_t width, uint32_t height) noexcept {
  Layout layout{};
  BlockInfo block{};
  if (width == 0 || height == 0 || !describe(format, layout, block)) {
    return 0;
  }
  const uint64_t blocksX = (static_cast<uint64_t>(width) + block.width - 1) / block.width;
  const uint64_t blocksY = (static_cast<uint64_t>(height) + block.height - 1) / block.height;
  const uint64_t size = blocksX * blocksY * block.bytes;
  return size <= SIZE_MAX ? static_cast<size_t>(size) : 0;
}

bool encode(void* dstValue, size_t dstSize, GXTexFmt format, uint32_t guestWidth, uint32_t guestHeight,
            const uint8_t* hostPixels, uint32_t hostWidth, uint32_t hostHeight, uint32_t hostBytesPerRow,
            HostPixelOrder order) noexcept {
  Layout layout{};
  BlockInfo block{};
  const size_t required = encoded_size(format, guestWidth, guestHeight);
  if (dstValue == nullptr || hostPixels == nullptr || required == 0 || dstSize < required || hostWidth == 0 ||
      hostHeight == 0 || hostBytesPerRow < hostWidth * 4 || !describe(format, layout, block)) {
    return false;
  }

  auto* dst = static_cast<uint8_t*>(dstValue);
  if (order == HostPixelOrder::BGRA) {
    return encode_order<HostPixelOrder::BGRA>(dst, layout, block, guestWidth, guestHeight, hostPixels, hostWidth,
                                              hostHeight, hostBytesPerRow);
  }
  return encode_order<HostPixelOrder::RGBA>(dst, layout, block, guestWidth, guestHeight, hostPixels, hostWidth,
                                            hostHeight, hostBytesPerRow);
}

} // namespace aurora::gfx::efb_ram
