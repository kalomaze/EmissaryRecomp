#include <set>
#include <tuple>
#include <set>
#include <cstdio>
#include <absl/container/flat_hash_set.h>
#include <array>
#include "command_processor.hpp"
#include "gx_worker.hpp"

#include "../gfx/common.hpp"
#include "../dolphin/gx/__gx.h"
#include "../gfx/texture_replacement.hpp"
#include "dolphin/gx/GXAurora.h"
#include "gx.hpp"
#include "gx_fmt.hpp"
#include "pipeline.hpp"
#include "shader_info.hpp"
#include "../internal.hpp"

#include <absl/container/flat_hash_map.h>
#include <aurora/profiling.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

extern "C" {
int g_spmDrawDump = 0;
int g_spmBBoxArmed = 0;

// Horizon draw-path timing into the runtime's counter table (runtime/include/hz_perf.h, slots 29..35; the runtime's
// sampler prints them per frame). Elsewhere these compile to nothing.
#if defined(__SWITCH__)
extern "C" volatile unsigned long long g_hzPerf[48];
static inline uint64_t AuroraHzTicks() {
  uint64_t t;
  asm volatile("mrs %0, cntpct_el0" : "=r"(t));  // cntvct_el0 traps at EL0 on Horizon hardware (hz_perf.h)
  return t;
}
#define AURORA_HZ_MARK(var) const uint64_t var = AuroraHzTicks()
#define AURORA_HZ_SPAN(slot, since) (g_hzPerf[slot] += AuroraHzTicks() - (since))
#define AURORA_HZ_ADD(slot, n) (g_hzPerf[slot] += (n))
#else
#define AURORA_HZ_MARK(var) ((void)0)
#define AURORA_HZ_SPAN(slot, since) ((void)0)
#define AURORA_HZ_ADD(slot, n) ((void)0)
#endif
enum : int {
  kAuroraHzDrawTicks = 29, kAuroraHzUnmergedDraws, kAuroraHzMergedDraws, kAuroraHzPipelineTicks, kAuroraHzBindTicks,
  kAuroraHzUniformTicks, kAuroraHzArrayTicks,
};
}
namespace aurora::gx {
GXState::CopyTextureRef* find_copy_texture_for_texobj(const GXTexObj_& obj) noexcept;  // gx.cpp
}

namespace aurora::gx {
// Bumped whenever staged array uploads stop being valid (staging rotation, GXInvalidateVtxCache).
uint32_t g_arrayUploadEpoch = 1;
}

namespace aurora::gx::fifo {
bool g_replayingDisplayList = false;
static Module Log("aurora::gx::fifo");
static unsigned s_drawDiagnosticIndex = 0;

using IndexBuffer = std::vector<u16>;

static u32 prepare_idx_template(IndexBuffer& buf, GXPrimitive prim, u16 vtxCount) {
  size_t writePos = 0;
  if (prim == GX_QUADS) {
    // GX renders a three-vertex remainder as a triangle. One/two are ignored.
    const u32 completeVertices = static_cast<u32>(vtxCount) & ~3u;
    buf.resize((completeVertices / 4u) * 6u + (vtxCount % 4u == 3u ? 3u : 0u));

    for (u32 v = 0; v < completeVertices; v += 4) {
      const u16 idx0 = v;
      const u16 idx1 = static_cast<u16>(v + 1);
      const u16 idx2 = static_cast<u16>(v + 2);
      const u16 idx3 = static_cast<u16>(v + 3);
      buf[writePos++] = idx0;
      buf[writePos++] = idx1;
      buf[writePos++] = idx2;
      buf[writePos++] = idx2;
      buf[writePos++] = idx3;
      buf[writePos++] = idx0;
    }
    if (vtxCount % 4u == 3u) {
      buf[writePos++] = static_cast<u16>(completeVertices);
      buf[writePos++] = static_cast<u16>(completeVertices + 1u);
      buf[writePos++] = static_cast<u16>(completeVertices + 2u);
    }
  } else if (prim == GX_TRIANGLES) {
    const u32 completeVertices = (static_cast<u32>(vtxCount) / 3u) * 3u;
    buf.resize(completeVertices);
    for (u32 v = 0; v < completeVertices; ++v) {
      buf[writePos++] = v;
    }
  } else if (prim == GX_TRIANGLEFAN) {
    const u32 indexCount = vtxCount < 3 ? 0u : (static_cast<u32>(vtxCount) - 2u) * 3u;
    buf.resize(indexCount);
    for (u32 v = 0; indexCount != 0 && v < vtxCount; ++v) {
      if (v < 3) {
        buf[writePos++] = v;
        continue;
      }
      buf[writePos++] = 0;
      buf[writePos++] = static_cast<u16>(v - 1);
      buf[writePos++] = v;
    }
  } else if (prim == GX_TRIANGLESTRIP) {
    const u32 indexCount = vtxCount < 3 ? 0u : (static_cast<u32>(vtxCount) - 2u) * 3u;
    buf.resize(indexCount);
    for (u32 v = 0; indexCount != 0 && v < vtxCount; ++v) {
      if (v < 3) {
        buf[writePos++] = v;
        continue;
      }
      if ((v & 1) == 0) {
        buf[writePos++] = static_cast<u16>(v - 2);
        buf[writePos++] = static_cast<u16>(v - 1);
      } else {
        buf[writePos++] = static_cast<u16>(v - 1);
        buf[writePos++] = static_cast<u16>(v - 2);
      }
      buf[writePos++] = v;
    }
  } else if (prim == GX_LINES || prim == GX_LINESTRIP || prim == GX_POINTS) {
    buf = {0, 1, 3, 3, 2, 0};
    writePos = 6;
  } else
    UNLIKELY FATAL("unsupported primitive type {}", static_cast<u32>(prim));
  CHECK(writePos == buf.size(), "index template size mismatch ({} != {})", writePos, buf.size());
  return static_cast<u32>(writePos);
}

// Empty/incomplete draws consume FIFO bytes but cannot produce a primitive.
static bool has_complete_primitive(GXPrimitive prim, u16 count) {
  if (prim == GX_POINTS) return count >= 1;
  if (prim == GX_LINES || prim == GX_LINESTRIP) return count >= 2;
  return count >= 3;
}

// GX FIFO opcodes - use CP_ prefix to avoid clashing with GXCommandList.h macros
static constexpr u8 CP_CMD_NOP = GX_NOP;
static constexpr u8 CP_CMD_LOAD_CP_REG = GX_LOAD_CP_REG;
static constexpr u8 CP_CMD_LOAD_XF_REG = GX_LOAD_XF_REG;
static constexpr u8 CP_CMD_LOAD_INDX_A = GX_LOAD_INDX_A;
static constexpr u8 CP_CMD_LOAD_INDX_B = GX_LOAD_INDX_B;
static constexpr u8 CP_CMD_LOAD_INDX_C = GX_LOAD_INDX_C;
static constexpr u8 CP_CMD_LOAD_INDX_D = GX_LOAD_INDX_D;
static constexpr u8 CP_CMD_CALL_DL = GX_CMD_CALL_DL;
static constexpr u8 CP_CMD_INVAL_VTX = GX_CMD_INVL_VC;
static constexpr u8 CP_CMD_LOAD_BP_REG = GX_LOAD_BP_REG & GX_OPCODE_MASK;

// Primitive type mask
static constexpr u8 CP_OPCODE_MASK = GX_OPCODE_MASK;
static constexpr u8 CP_VAT_MASK = GX_VAT_MASK;
static constexpr u8 CP_PRIMITIVE_START = 0x80;
static constexpr u8 CP_PRIMITIVE_END = 0xBF;

// Read helpers for big/little endian
#if _MSC_VER
template<typename T>
__forceinline // Yes, this was necessary.
inline T unaligned_load(const T* ptr) {
  return *static_cast<const __unaligned T*>(ptr);
}
#else
template<typename T>
inline T unaligned_load(const T* ptr) {
  T copy;
  memcpy(&copy, ptr, sizeof(T));
  return copy;
}
#endif

static inline u16 read_u16(const u8* ptr, bool bigEndian) {
  const u16 val = unaligned_load(reinterpret_cast<const u16*>(ptr));
  if (bigEndian) {
    return bswap(val);
  }
  return val;
}

static inline u32 read_u32(const u8* ptr, bool bigEndian) {
  const u32 val = unaligned_load(reinterpret_cast<const u32*>(ptr));
  if (bigEndian) {
    return bswap(val);
  }
  return val;
}

static bool is_draw_cmd(u8 cmd) {
  return cmd >= CP_PRIMITIVE_START && cmd <= CP_PRIMITIVE_END;
}

static GXPrimitive primitive_from_draw_cmd(u8 cmd) {
  switch (cmd & CP_OPCODE_MASK) {
  case GX_DRAW_QUADS:
  case 0x88:
    return GX_QUADS;
  case GX_DRAW_TRIANGLES:
    return GX_TRIANGLES;
  case GX_DRAW_TRIANGLE_STRIP:
    return GX_TRIANGLESTRIP;
  case GX_DRAW_TRIANGLE_FAN:
    return GX_TRIANGLEFAN;
  case GX_DRAW_LINES:
    return GX_LINES;
  case GX_DRAW_LINE_STRIP:
    return GX_LINESTRIP;
  case GX_DRAW_POINTS:
    return GX_POINTS;
  default:
    UNLIKELY FATAL("unsupported primitive command 0x{:02X}", cmd);
  }
}




static u32 bp_get(u32 reg, u32 size, u32 shift);
static inline f32 read_f32(const u8* ptr, bool bigEndian);

static GXPixelFmt decode_pixel_fmt(u32 peCtrl, u32 cmode1) {
  switch (bp_get(peCtrl, 3, 0)) {
  case 0:
    return GX_PF_RGB8_Z24;
  case 1:
    return GX_PF_RGBA6_Z24;
  case 2:
    return GX_PF_RGB565_Z16;
  case 3:
    return GX_PF_Z24;
  case 4:
    switch (bp_get(cmode1, 2, 9)) {
    case 0:
      return GX_PF_Y8;
    case 1:
      return GX_PF_U8;
    case 2:
      return GX_PF_V8;
    default:
      Log.warn("command_processor: unsupported cmode1 pixel subtype {}", bp_get(cmode1, 2, 9));
      return GX_PF_Y8;
    }
  case 5:
    return GX_PF_YUV420;
  default:
    Log.warn("command_processor: unsupported PE pixel format {}", bp_get(peCtrl, 3, 0));
    return GX_PF_RGB8_Z24;
  }
}

static inline u64 read_u64(const u8* ptr, bool bigEndian) {
  u64 loaded;
  // Unaligned-safe load
  memcpy(&loaded, ptr, sizeof(u64));

  if (bigEndian) {
    return bswap(loaded);
  }

  return loaded;
}

struct TexBpRegMapping {
  u8 texMapId;
  enum class Kind : uint8_t { Mode0, Mode1, Image0, Image1, Image2, Image3, Tlut } kind;
};

static std::optional<TexBpRegMapping> decode_tex_bp_reg(u32 regId) noexcept {
  if ((regId >= 0x80u && regId <= 0x9Bu) || (regId >= 0xA0u && regId <= 0xBBu)) {
    const u32 bank = regId >= 0xA0u ? 4u : 0u;
    const u32 off = regId - (bank ? 0xA0u : 0x80u);
    return TexBpRegMapping{
        .texMapId = static_cast<u8>(bank + (off & 3u)),
        .kind = static_cast<TexBpRegMapping::Kind>(off >> 2),
    };
  }
  return std::nullopt;
}

// Helper to convert packed RGBA8 to Vec4<float>
static Vec4<float> unpack_color(u32 packed) {
  return {
      static_cast<float>(packed >> 24 & 0xFF) / 255.f,
      static_cast<float>(packed >> 16 & 0xFF) / 255.f,
      static_cast<float>(packed >> 8 & 0xFF) / 255.f,
      static_cast<float>(packed & 0xFF) / 255.f,
  };
}

static inline f32 read_f32(const u8* ptr, bool bigEndian) {
  u32 bits = read_u32(ptr, bigEndian);
  f32 val;
  std::memcpy(&val, &bits, sizeof(val));
  return val;
}

// N words to floats, as read_f32 reads each (the same bits), with N fixed: the byte swaps vectorize (a skinned model's
// indexed matrix loads copy thousands of 12-word matrices a frame).
template <u32 N>
static inline void read_f32_words(f32* dst, const u8* src, bool bigEndian) {
  u32 words[N];
  std::memcpy(words, src, sizeof(words));
  if (bigEndian) {
    for (u32& w : words) w = bswap(w);
  }
  std::memcpy(dst, words, sizeof(words));
}

// Marks draw state dirty *and* invalidates the resolved-pipeline memo.
static inline void mark_pipeline_state_dirty() noexcept {
  g_gxState.stateDirty = true;
  g_gxState.pipelineStateGeneration = next_gx_state_epoch();
}

// Rejects a malformed XF write in release builds.
#define XF_REQUIRE(cond, msg, ...)                                                                                     \
  do {                                                                                                                 \
    if (!(cond)) UNLIKELY {                                                                                            \
      CHECK(cond, msg, ##__VA_ARGS__);                                                                                  \
      Log.warn(msg, ##__VA_ARGS__);                                                                                     \
      return true;                                                                                                     \
    }                                                                                                                  \
  } while (0)

static void flush_zfreeze_draws_if_pending() noexcept;

static bool copy_xf_data(u32 addr, const u8* data, u32 len, bool bigEndian) {
  if (addr < 0x78) {
    // Position matrices (0x0000 - 0x0077)
    u32 mtxIdx = addr / 12;
    u32 startOffset = addr % 12;
    // We only support full writes to matrices
    XF_REQUIRE(mtxIdx < MaxPnMtx, "XF: PosMtx copy oob; mtxIdx={}", mtxIdx);
    XF_REQUIRE(startOffset == 0 && len == 12, "XF: PosMtx sub-copy unsupported: offs={}, len={}", startOffset, len);
    flush_zfreeze_draws_if_pending();  // snapshot any pending draws before mutating position matrices
    auto& mtx = g_gxState.pnMtx[mtxIdx].pos;
    f32* flat = reinterpret_cast<f32*>(&mtx);
    read_f32_words<12>(flat, data, bigEndian);  // len == 12
    g_gxState.stateDirty = true;
    return true;
  } else if (addr < 0x0F0) {
    // Texture matrices (0x078-0x0EF)
    u32 texBase = addr - 0x078;
    u32 mtxIdx = texBase / 12;
    u32 startOffset = texBase % 12;
    XF_REQUIRE(mtxIdx < MaxTexMtx, "XF TexMtx copy oob; mtxIdx={}", mtxIdx);
    XF_REQUIRE(startOffset == 0 && (len == 8 || len == 12), "XF TexMtx sub-copy unsupported: offs={}, len={}",
               startOffset, len);

    // Determine if 2x4 or 3x4 from count
    auto& mtx = g_gxState.texMtxs[mtxIdx];
    f32* flat = reinterpret_cast<f32*>(&mtx);
    if (len == 12) {
      read_f32_words<12>(flat, data, bigEndian);
    } else {
      read_f32_words<8>(flat, data, bigEndian);  // len == 8
    }
    g_gxState.stateDirty = true;
    return true;
  } else if (addr >= 0x400 && addr < 0x45A) {
    // Normal matrices (0x400-0x459)
    u32 nrmBase = addr - 0x400;
    u32 mtxIdx = nrmBase / 9;
    u32 startOffset = nrmBase % 9;
    // We only support full writes to matrices
    XF_REQUIRE(mtxIdx < MaxPnMtx, "XF: NrmMtx copy oob; mtxIdx={}", mtxIdx);
    XF_REQUIRE(startOffset == 0 && len == 9, "XF: NrmMtx sub-copy unsupported: offs={}, len={}", startOffset, len);
    auto& mtx = g_gxState.pnMtx[mtxIdx].nrm;
    f32* flat = reinterpret_cast<f32*>(&mtx);
    f32 words[9];  // len == 9: rows of 3 into the 3x4 rows
    read_f32_words<9>(words, data, bigEndian);
    for (u32 row = 0; row < 3; ++row) {
      for (u32 col = 0; col < 3; ++col) {
        flat[row * 4 + col] = words[row * 3 + col];
      }
    }
    g_gxState.stateDirty = true;
    return true;
  } else if (addr >= 0x500 && addr < 0x5F0) {
    // Post-transform texture matrices (0x500-0x5EF)
    u32 ptBase = addr - 0x500;
    u32 mtxIdx = ptBase / 12;
    u32 startOffset = ptBase % 12;
    XF_REQUIRE(mtxIdx < MaxPTTexMtx, "XF: PTTexMtx copy oob; mtxIdx={}", mtxIdx);
    XF_REQUIRE(startOffset == 0 && len == 12, "XF: PTTexMtx sub-copy unsupported: offs={}, len={}", startOffset, len);
    auto& mtx = g_gxState.ptTexMtxs[mtxIdx];
    f32* flat = reinterpret_cast<f32*>(&mtx);
    read_f32_words<12>(flat, data, bigEndian);  // startOffset == 0, len == 12
    g_gxState.stateDirty = true;
    return true;
  } else if (addr >= 0x600 && addr < 0x680) {
    // Lights (0x600-0x67F) - 8 lights, 16 values each
    u32 lightBase = addr - 0x600;
    u32 lightIdx = lightBase / 0x10;
    u32 startOffset = lightBase % 0x10;
    XF_REQUIRE(lightIdx < GX::MaxLights, "XF: Light copy oob; lightIdx={}", lightIdx);
    XF_REQUIRE(startOffset + len <= 0x10,
               "XF: Light copy that crosses across light boundaries unsupported: offs={}, len={}", startOffset, len);
    auto& light = g_gxState.lights[lightIdx];
    for (u32 i = 0; i < len; i++) {
      u32 field = startOffset + i;
      f32 val = read_f32(data + i * 4, bigEndian);
      u32 ival = read_u32(data + i * 4, bigEndian);
      switch (field) {
      case 3: // Color (packed u32)
        light.color = unpack_color(ival);
        break;
      case 4:
        light.cosAtt[0] = val;
        break; // a0
      case 5:
        light.cosAtt[1] = val;
        break; // a1
      case 6:
        light.cosAtt[2] = val;
        break; // a2
      case 7:
        light.distAtt[0] = val;
        break; // k0
      case 8:
        light.distAtt[1] = val;
        break; // k1
      case 9:
        light.distAtt[2] = val;
        break; // k2
      case 10:
        light.pos[0] = val;
        break; // px
      case 11:
        light.pos[1] = val;
        break; // py
      case 12:
        light.pos[2] = val;
        break; // pz
      case 13:
        light.dir[0] = val;
        break; // nx
      case 14:
        light.dir[1] = val;
        break; // ny
      case 15:
        light.dir[2] = val;
        break; // nz
      default:
        break; // padding (0-2)
      }
    }
    g_gxState.preparedLightsDirtyMask |= static_cast<u8>(1u << lightIdx);
    g_gxState.stateDirty = true;
    return true;
  }
  return false;
}

static void apply_xf_viewport() {
  const auto& vp = g_gxState.xfViewport;
  const f32 sx = vp[0];
  const f32 sy = vp[1];
  const f32 sz = vp[2];
  const f32 ox = vp[3];
  const f32 oy = vp[4];
  const f32 oz = vp[5];
  const f32 width = sx * 2.0f;
  const f32 height = -sy * 2.0f;
  constexpr f32 z24Scale = 16777216.0f;

  set_logical_viewport({
      .left = ox - 342.0f - width / 2.0f,
      .top = oy - 342.0f - height / 2.0f,
      .width = width,
      .height = height,
      .znear = (oz - sz) / z24Scale,
      .zfar = oz / z24Scale,
  });
}

// NSMBW: the screen's aspect while the game's view is widened past 16:9 (0 = off). See below.
std::atomic<float> g_widePerspectiveAspect{0.0f};
static float g_spmProjWiden = 1.f;  // the horizontal factor the current projection was widened by
float g_spmScreenWiden = 1.f;        // the same for the last screen-sized 16:9 view (texture copies use it)

static void apply_xf_projection() {
  flush_zfreeze_draws_if_pending();  // snapshot any pending draws before mutating g_spmProjWiden
  const auto& raw = g_gxState.xfProjection;
  auto& proj = g_gxState.proj;
  proj = {};
  // NSMBW: on a screen wider than 16:9 the picture fills it, so a camera set up for 16:9 would be
  // stretched sideways. Re-derive its horizontal scale from the screen's aspect instead: the same
  // vertical view, more to the sides (Hor+), around the same centre. Cameras already set up wider
  // are left alone. That covers the perspective ones (world map, title) and the orthographic one
  // the levels are drawn with; small orthographic views (render-to-texture work) are skipped.
  float widen = 1.0f;
  const float wide = g_widePerspectiveAspect.load(std::memory_order_relaxed);
  if (wide > 0.0f && raw[0] != 0.0f && raw[2] != 0.0f) {
    const float aspect = raw[2] / raw[0];
    // Screen-sized = drawn into (about) the whole EFB; smaller viewports are render-to-texture work. The ortho
    // height can't tell: SPM zooms its 2D camera in by shrinking it, which then went unwidened and stretched.
    const auto& vp = g_gxState.xfViewport;
    const bool screenSized = vp[0] * 2.0f >= 600.0f && -vp[1] * 2.0f >= 440.0f;
    // Brawl: the character and stage selects use a 1.65 camera (their layouts for 16:9), so the range starts there;
    // below it they stretched across an ultrawide screen.
    if (aspect > 1.62f && aspect < 1.88f && screenSized) {
      widen = aspect / wide;
      g_spmScreenWiden = widen;
    }
  } else if (wide <= 0.0f) {
    g_spmScreenWiden = 1.0f;
  }
  g_spmProjWiden = widen;
  {
    // BRAWL_LOG_PROJ: each distinct projection shape once (type, aspect, viewport, widened or not).
    static const bool logProj = std::getenv("BRAWL_LOG_PROJ") != nullptr;
    if (logProj && raw[0] != 0.0f) {
      static std::set<std::tuple<int, int, int, int, int>> seen;
      const auto& vp = g_gxState.xfViewport;
      const auto key = std::make_tuple(int(g_gxState.projType), int(raw[2] / raw[0] * 100.0f), int(vp[0] * 2.0f),
                                       int(-vp[1] * 2.0f), int(raw[1] * 1000.0f));
      if (seen.insert(key).second) {
        std::fprintf(stderr, "[proj] type %d aspect %.3f vp %.0fx%.0f off %.3f widen %.3f\n", int(g_gxState.projType),
                     raw[2] / raw[0], vp[0] * 2.0f, -vp[1] * 2.0f, raw[1], widen);
      }
    }
  }
  proj.m0[0] = raw[0] * widen;
  proj.m1[1] = raw[2];
  proj.m2[2] = raw[4];
  proj.m2[3] = raw[5];

  if (g_gxState.projType == GX_ORTHOGRAPHIC) {
    proj.m0[3] = raw[1] * widen;
    proj.m1[3] = raw[3];
    proj.m3[3] = 1.0f;
  } else {
    proj.m0[2] = raw[1] * widen;
    proj.m1[2] = raw[3];
    proj.m3[2] = -1.0f;
  }

  g_gxState.stateDirty = true;
}

// Forward declarations for register handlers
static void handle_bp(u32 value, bool bigEndian);
static void handle_cp(u8 addr, u32 value, bool bigEndian);
static void handle_xf(const u8* data, u32& pos, u32 size, bool bigEndian);
static bool handle_draw(u8 cmd, const u8* data, u32& pos, u32 size, bool bigEndian);
static bool handle_aurora(const u8* data, u32& pos, u32 size, bool bigEndian);
static u32 vtx_size_pure(GXVtxFmt fmt);
static bool submit_compiled_draw_list_guest(std::unique_lock<std::recursive_mutex>& gpuLock, const u8* data, u32 size);

// NSMBW: time spent decoding GX commands (and waiting for the renderer lock first), and draws
// decoded, for the runtime's NSMBW_LOG_FPS breakdown.
std::atomic<uint64_t> g_statLockNanos{0};
std::atomic<uint64_t> g_statProcessTotalNanos{0};  // never reset: slow-frame breakdowns and AuroraTakeGxStats take deltas
// Draws decoded, never reset either (AuroraTakeGxStats takes deltas). Only the decoding thread adds to it, and one at a
// time (the GX thread, or a producer decoding a batch in place, ordered by the hand-off ring; inline decoding is the
// producer's alone), so a relaxed load and store: no atomic read-modify-write per process() call (a locked add on
// x86, an LL/SC loop on the Switch's cores). Reads may see a total a flush behind.
std::atomic<uint64_t> g_statDrawsTotal{0};
thread_local int t_statDepth = 0;  // only the outermost of nested process()/raw draws counts
// Draws counted since the last flush into g_statDrawsTotal: a plain add per draw, flushed by ~ProcessTimer, which
// every draw path runs under.
thread_local uint64_t t_pendingDraws = 0;
// The zfreeze reference's draws recorded since the last flush (update_zfreeze_reference), and the flush. A run of
// draws ends at any other command and where its vertex bytes go away (ZFreezeRunEnd).
static u32 s_zFreezeDrawCount = 0;
static void flush_zfreeze_draws() noexcept;
struct ZFreezeRunEnd {
  ~ZFreezeRunEnd() {
    if (s_zFreezeDrawCount != 0)
      flush_zfreeze_draws();
  }
};
// Timed only with AURORA_GX_STATS set, on every platform: two clock reads per outermost call cost ~3% of
// Brawl's game thread (~20k process() calls a frame), so neither Windows nor NSMBW_LOG_FPS (which the
// measurement harness sets for its fps lines) turns it on. Without it the slow-frame log and the fps
// line show 0 ms for GX time and lock wait. Read at first use: on Android the runtime sets variables from
// properties after startup.
static bool StatTiming() {
  static const bool on = std::getenv("AURORA_GX_STATS") != nullptr;
  return on;
}
struct ProcessTimer {
  std::chrono::steady_clock::time_point start{};
  ProcessTimer() {
    if (StatTiming() && t_statDepth++ == 0) {
      start = std::chrono::steady_clock::now();
    }
  }
  ~ProcessTimer() {
    if (t_pendingDraws != 0) {
      g_statDrawsTotal.store(g_statDrawsTotal.load(std::memory_order_relaxed) + t_pendingDraws,
                             std::memory_order_relaxed);
      t_pendingDraws = 0;
    }
    if (StatTiming() && --t_statDepth == 0) {
      const auto elapsed =
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
      g_statProcessTotalNanos.fetch_add(elapsed, std::memory_order_relaxed);
    }
  }
};

// NSMBW debugging: NSMBW_MERGE_SUSPECTS logs register writes that changed a value but left the state
// clean, when a draw then merged into the previous one (state that a merged draw would not see).
static bool MergeSuspectsOn() {
  static const bool on = std::getenv("NSMBW_MERGE_SUSPECTS") != nullptr;
  return on;
}
static std::vector<u32> g_mergeSuspects;  // kind << 16 | register
static void note_write(u32 kind, u32 reg, u32 value, bool wasDirty) {
  static std::array<u32, 3 * 0x10000> shadow{};
  static std::array<bool, 3 * 0x10000> valid{};
  const u32 key = kind * 0x10000 + (reg & 0xFFFF);
  const bool changed = !valid[key] || shadow[key] != value;
  shadow[key] = value;
  valid[key] = true;
  if (!wasDirty && changed && !g_gxState.stateDirty) {
    g_mergeSuspects.push_back(kind << 16 | (reg & 0xFFFF));
  }
}

// handle_load_indx's cold paths, out of line so that its common path keeps a small frame: a load whose source array
// does not hold it (logged), and the NSMBW_MERGE_SUSPECTS diagnostic's load.
[[gnu::noinline, gnu::cold]] static void log_invalid_indexed_xf_load(u32 arrayType, u32 srcArrayIdx, u32 stride,
                                                                    u32 byteOffset, u32 byteCount, u32 size,
                                                                    u16 dstAddr) {
  static u32 invalidIndexedXfLogCount = 0;
  if (invalidIndexedXfLogCount < 16) {
    Log.warn("Skipping indexed XF load with invalid source array: array={} idx={} stride={} offset={} bytes={} "
             "size={} dst=0x{:04X}",
             arrayType, srcArrayIdx, stride, byteOffset, byteCount, size, dstAddr);
    ++invalidIndexedXfLogCount;
  }
}
[[gnu::noinline, gnu::cold]] static void load_indx_merge_suspects(u16 dstAddr, const u8* srcData, u16 len,
                                                                 u32 byteCount, bool bigEndian) {
  const bool wasDirtyIndx = g_gxState.stateDirty;
  u32 hash = 2166136261u;
  for (u32 i = 0; i < byteCount; ++i) hash = (hash ^ srcData[i]) * 16777619u;
  // Kind 2 (XF) by destination address, as a direct XF write would be.
  copy_xf_data(dstAddr, srcData, len, bigEndian);
  note_write(2, 0x8000 | dstAddr, hash, wasDirtyIndx);
}

// An indexed XF load (GX_LOAD_INDX_A..D, opcode): the matrix or light the value's index selects in the corresponding
// array, copied to its XF address. process() and the compiled draw lists (submit_compiled_draw_list) share it.
static void handle_load_indx(u8 opcode, u32 value, bool bigEndian) {
  const u32 arrayType = GX_POS_MTX_ARRAY + ((opcode - CP_CMD_LOAD_INDX_A) / 0x08);
  const u32 srcArrayIdx = value >> 16;
  const u16 len = static_cast<u16>(((value >> 12) & 0x0f) + 1);
  const u16 dstAddr = static_cast<u16>(value & 0x0fff);
  auto const& array = g_gxState.arrays[arrayType];
  const u32 byteOffset = srcArrayIdx * array.stride;
  const u32 byteCount = static_cast<u32>(len) * 4u;
  if (array.data == nullptr || array.stride == 0 || byteOffset + byteCount > array.size) UNLIKELY {
    log_invalid_indexed_xf_load(arrayType, srcArrayIdx, array.stride, byteOffset, byteCount, array.size, dstAddr);
    return;
  }
  u8* srcData = ((u8*)array.data) + byteOffset;
  if (MergeSuspectsOn()) UNLIKELY {
    load_indx_merge_suspects(dstAddr, srcData, len, byteCount, bigEndian);
    return;
  }
  if (!copy_xf_data(dstAddr, srcData, len, bigEndian)) {
#ifndef NDEBUG
    Log.debug("Unimplemented indexed XF load (opcode 0x{:02X}, dstAddr=0x{:04X})", opcode, dstAddr);
#endif
  }
}

// With the GX thread on, decoded state is its alone: decoding on any other thread is a missed hand-off (as
// GXApplyBPReg was). Logged, a few times, by where it happened.
static void note_decode_off_gx_thread(const char* where) {
  static std::atomic<int> logged{0};
  if (logged.fetch_add(1, std::memory_order_relaxed) < 8)
    std::fprintf(stderr, "[aurora] [gxthread] decoded state written off the GX thread: %s\n", where);
}

static void split_staging_releasing_lock(std::unique_lock<std::recursive_mutex>& gpuLock) {
  const bool held = gpuLock.owns_lock();
  if (held) gpuLock.unlock();
  {
    const worker::BatchLockRelease release;
    gfx::split_staging_batch();
  }
  if (held) gpuLock.lock();
}

static uint32_t process_internal(std::unique_lock<std::recursive_mutex>& gpuLock, const u8* data, u32 size,
                                 bool bigEndian, bool streaming, u32 dlDepth, bool& stagingFull) {
  stagingFull = false;
  const ZFreezeRunEnd zfreezeRunEnd;  // the recorded draws point into `data`, which outlives only this call
  u32 pos = 0;

  while (pos < size) {
    const u32 commandStart = pos;
    u8 cmd = data[pos++];
    u8 opcode = cmd & CP_OPCODE_MASK;
    // Log.warn("Processing opcode {:02x} at pos {} (size {})", opcode, pos - 1, size);
    // Only flush pending zfreeze draws before commands that can mutate vertex/matrix/projection/zFreeze state;
    // texture, TEV, blend, and indirect BP writes and INDX B/C/D loads do not affect captured vertex positions.
    if (s_zFreezeDrawCount != 0 && opcode != CP_CMD_NOP && !is_draw_cmd(cmd) &&
        opcode != CP_CMD_LOAD_INDX_B && opcode != CP_CMD_LOAD_INDX_C && opcode != CP_CMD_LOAD_INDX_D &&
        (opcode != CP_CMD_LOAD_BP_REG || (pos < size && data[pos] == 0x00u))) UNLIKELY {
      flush_zfreeze_draws();
    }

    switch (opcode) {
    case CP_CMD_NOP:
      continue;

    case CP_CMD_LOAD_BP_REG: {
      if (streaming && pos + 4 > size) UNLIKELY {
        return commandStart;
      }
      CHECK(pos + 4 <= size, "BP reg read overrun");
      if (pos + 4 > size) UNLIKELY return size;
      u32 value = read_u32(data + pos, bigEndian);
      pos += 4;
      const bool wasDirty = g_gxState.stateDirty;
      handle_bp(value, bigEndian);
      if (MergeSuspectsOn()) note_write(0, value >> 24, value & 0xFFFFFF, wasDirty);
      break;
    }

    case CP_CMD_LOAD_CP_REG: {
      if (streaming && pos + 5 > size) UNLIKELY {
        return commandStart;
      }
      CHECK(pos + 5 <= size, "CP reg read overrun");
      if (pos + 5 > size) UNLIKELY return size;
      u8 addr = data[pos++];
      u32 value = read_u32(data + pos, bigEndian);
      pos += 4;
      const bool wasDirty = g_gxState.stateDirty;
      handle_cp(addr, value, bigEndian);
      if (MergeSuspectsOn()) note_write(1, addr, value, wasDirty);
      break;
    }

    case CP_CMD_LOAD_XF_REG: {
      if (streaming) {
        if (pos + 4 > size) UNLIKELY return commandStart;
        const u32 header = read_u32(data + pos, bigEndian);
        const u32 count = ((header >> 16) & 0xFFFF) + 1;
        if (size - pos < 4u + count * 4u) UNLIKELY return commandStart;
      }
      const bool wasDirty = g_gxState.stateDirty;
      const u32 start = pos;
      handle_xf(data, pos, size, bigEndian);
      if (MergeSuspectsOn() && start + 4 <= size) {
        const u32 header = read_u32(data + start, bigEndian);
        u32 hash = 2166136261u;
        for (u32 i = start + 4; i < pos; ++i) hash = (hash ^ data[i]) * 16777619u;
        note_write(2, header & 0xFFFF, hash, wasDirty);
      }
      break;
    }

    case CP_CMD_LOAD_INDX_A:
    case CP_CMD_LOAD_INDX_B:
    case CP_CMD_LOAD_INDX_C:
    case CP_CMD_LOAD_INDX_D: {
      ZoneScopedN("LOAD_INDX");
      if (streaming && pos + 4 > size) UNLIKELY {
        return commandStart;
      }
      CHECK(pos + 4 <= size, "indexed XF read overrun");
      if (pos + 4 > size) UNLIKELY return size;
      const u32 value = read_u32(data + pos, bigEndian);
      pos += 4;
      handle_load_indx(opcode, value, bigEndian);
      break;
    }

    case CP_CMD_CALL_DL: {
      // Call display list: 8 bytes (physical address + byte size)
      if (streaming && pos + 8 > size) UNLIKELY {
        return commandStart;
      }
      CHECK(pos + 8 <= size, "call DL read overrun");
      if (pos + 8 > size) UNLIKELY return size;
      const u32 dlAddr = read_u32(data + pos, bigEndian);
      const u32 dlSize = read_u32(data + pos + 4, bigEndian);
      pos += 8;
      if (dlDepth >= 8 || dlSize == 0) UNLIKELY {
        break;
      }
      const auto slice = aurora::resolve_guest_phys(dlAddr);
      if (slice.ptr == nullptr || slice.remaining == 0) UNLIKELY {
        static u32 invalidDlLogCount = 0;
        if (invalidDlLogCount++ < 16) {
          Log.warn("Ignoring GX_CMD_CALL_DL with unmapped address 0x{:08X} (size {})", dlAddr, dlSize);
        }
        break;
      }
      const u32 clampedSize = std::min<u32>(dlSize, slice.remaining);
      struct ReplayScope {
        bool prev = g_replayingDisplayList;
        ReplayScope() { g_replayingDisplayList = true; }
        ~ReplayScope() { g_replayingDisplayList = prev; }
      } replayScope;
      if (submit_compiled_draw_list_guest(gpuLock, slice.ptr, clampedSize)) {
        break;
      }
      u32 dlOff = 0;
      while (dlOff < clampedSize) {
        bool dlStagingFull = false;
        const u32 consumed =
            process_internal(gpuLock, slice.ptr + dlOff, clampedSize - dlOff, true, false, dlDepth + 1, dlStagingFull);
        dlOff += consumed;
        if (dlOff < clampedSize) {
          if (dlStagingFull) {
            split_staging_releasing_lock(gpuLock);
            continue;
          }
          break;
        }
      }
      break;
    }

    case CP_CMD_INVAL_VTX: {
      // GXInvalidateVtxCache tells the GPU that CPU-written indexed vertex arrays must be observed by subsequent draws.
      ++g_arrayUploadEpoch;
      for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
        g_gxState.arrays[i].cachedRange = {};
        g_gxState.arrays[i].uploadedSize = 0;
      }
      // A merged draw retains its previous array uploads. Force a new draw so
      // handle_draw_unmerged observes the invalidation and uploads fresh data.
      // Pipeline configuration itself did not change.
      g_gxState.stateDirty = true;
      break;
    }

    case GX_LOAD_AURORA: {
      if (!handle_aurora(data, pos, size, bigEndian)) {
        return size;
      }
      break;
    }

    default:
      // Draw commands occupy the full 0x80-0xBF range.
      if (is_draw_cmd(cmd)) {
        if (streaming) {
          if (pos + 2 > size) UNLIKELY return commandStart;
          const u16 vtxCount = read_u16(data + pos, bigEndian);
          const auto fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
          const u32 vtxSize = g_gxState.lastVtxFmt == fmt ? g_gxState.lastVtxSize : vtx_size_pure(fmt);
          const u64 needBytes = 2ull + static_cast<u64>(vtxCount) * vtxSize;
          if (static_cast<u64>(size - pos) < needBytes) UNLIKELY return commandStart;
        }
        try {
          if (!handle_draw(cmd, data, pos, size, bigEndian)) return size;
        } catch (const gfx::StagingBatchFull&) {
          stagingFull = true;
          return commandStart;
        }
      } else {
        static u32 unknownLogCount = 0;
        if (unknownLogCount < 16) {
          // Hex dump surrounding bytes for debugging
          u32 dumpStart = (pos > 17) ? pos - 17 : 0;
          u32 dumpEnd = (pos + 16 < size) ? pos + 16 : size;
          std::string hex;
          for (u32 i = dumpStart; i < dumpEnd; i++) {
            if (i == pos - 1)
              hex += fmt::format("[{:02x}]", data[i]);
            else
              hex += fmt::format(" {:02x}", data[i]);
          }
          Log.warn("  hex dump (pos {}-{}):{}", dumpStart, dumpEnd - 1, hex);
          Log.warn("command_processor: unknown opcode 0x{:02X} at pos {}", cmd, pos - 1);
          ++unknownLogCount;
        }
      }
      break;
    }
  }
  return size;
}

static void acquire_gpu_lock_timed(std::unique_lock<std::recursive_mutex>& gpuLock) {
  if (!worker::holds_batch_lock() && !gpuLock.try_lock()) {
    const auto lockStart = StatTiming() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    gpuLock.lock();
    if (StatTiming()) {
      g_statLockNanos.fetch_add(
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - lockStart).count(),
          std::memory_order_relaxed);
    }
  }
}

uint32_t process(const u8* data, u32 size, bool bigEndian) {
  ZoneScoped;
  if (worker::enabled() && !worker::on_gx_thread()) UNLIKELY {
    note_decode_off_gx_thread("process");
  }
  ProcessTimer timer;
  // Everything decoded here mutates renderer state (GX state, the recorded command lists and the mapped staging buffers), so take the renderer GPU mutex once for the whole drain rather than once per draw command.
  // Only a contended acquire is timed: process() runs ~20k times a frame in SPM gn3_12, and two clock reads per call cost ~0.8 ms.
  // The GX thread holds it across its whole batch already (worker::holds_batch_lock): no recursive re-lock per call.
  std::unique_lock gpuLock(aurora::renderer_gpu_mutex(), std::defer_lock);
  acquire_gpu_lock_timed(gpuLock);
  bool stagingFull = false;
  return process_internal(gpuLock, data, size, bigEndian, false, 0, stagingFull);
}

static std::vector<u8> s_streamCarry;

void reset_stream_carry() noexcept { s_streamCarry.clear(); }

void process_stream(const u8* data, u32 size) {
  ZoneScoped;
  if (data == nullptr || size == 0) {
    return;
  }
  if (worker::enabled() && !worker::on_gx_thread()) UNLIKELY {
    note_decode_off_gx_thread("process_stream");
  }
  ProcessTimer timer;
  std::unique_lock gpuLock(aurora::renderer_gpu_mutex(), std::defer_lock);
  acquire_gpu_lock_timed(gpuLock);
  auto drain_stream_buffer = [&](const u8* buf, u32 len) -> u32 {
    u32 off = 0;
    while (off < len) {
      bool stagingFull = false;
      const u32 consumed = process_internal(gpuLock, buf + off, len - off, true, true, 0, stagingFull);
      off += consumed;
      if (off < len) {
        if (stagingFull) {
          split_staging_releasing_lock(gpuLock);
          continue;
        }
        break;
      }
    }
    return off;
  };
  if (s_streamCarry.empty()) {
    const u32 off = drain_stream_buffer(data, size);
    if (off < size) UNLIKELY {
      s_streamCarry.assign(data + off, data + size);
    }
    return;
  }
  // Fast path: finish just the single split command in s_streamCarry, then decode the rest of `data` in-place
  // instead of copying the entire incoming 2-8 KiB chunk into s_streamCarry on every chunk boundary.
  auto fixed_carry_packet_size = [&](u32 availTotal) -> u32 {
    const u8 op = s_streamCarry[0] & CP_OPCODE_MASK;
    switch (op) {
    case CP_CMD_LOAD_BP_REG: return 5u;
    case CP_CMD_LOAD_CP_REG: return 6u;
    case CP_CMD_LOAD_INDX_A:
    case CP_CMD_LOAD_INDX_B:
    case CP_CMD_LOAD_INDX_C:
    case CP_CMD_LOAD_INDX_D: return 5u;
    case CP_CMD_CALL_DL: return 9u;
    case CP_CMD_LOAD_XF_REG: {
      if (availTotal < 5u) return 0u;
      u8 hdr[5];
      const u32 have = static_cast<u32>(s_streamCarry.size());
      const u32 fromCarry = std::min(have, 5u);
      std::memcpy(hdr, s_streamCarry.data(), fromCarry);
      if (fromCarry < 5u) std::memcpy(hdr + fromCarry, data, 5u - fromCarry);
      const u32 count = static_cast<u32>(read_u16(hdr + 1, true)) + 1u;
      return 5u + count * 4u;
    }
    default:
      return 0u;
    }
  };
  const u32 carrySize = static_cast<u32>(s_streamCarry.size());
  const u32 pktSize = fixed_carry_packet_size(carrySize + size);
  if (pktSize > carrySize && pktSize - carrySize <= size) {
    const u32 take = pktSize - carrySize;
    s_streamCarry.insert(s_streamCarry.end(), data, data + take);
    const u32 off = drain_stream_buffer(s_streamCarry.data(), pktSize);
    if (off >= pktSize) {
      s_streamCarry.clear();
      if (take < size) {
        const u32 rem = size - take;
        const u32 remOff = drain_stream_buffer(data + take, rem);
        if (remOff < rem) UNLIKELY {
          s_streamCarry.assign(data + take + remOff, data + size);
        }
      }
      return;
    }
    if (off > 0) {
      s_streamCarry.erase(s_streamCarry.begin(), s_streamCarry.begin() + off);
    }
    data += take;
    size -= take;
    if (size == 0) return;
  }
  s_streamCarry.insert(s_streamCarry.end(), data, data + size);
  const u32 total = static_cast<u32>(s_streamCarry.size());
  const u32 off = drain_stream_buffer(s_streamCarry.data(), total);
  if (off >= total) {
    s_streamCarry.clear();
  } else if (off > 0) {
    s_streamCarry.erase(s_streamCarry.begin(), s_streamCarry.begin() + off);
  }
}

// Helper to extract bit fields from a 32-bit register
inline static u32 bp_get(u32 reg, u32 size, u32 shift) { return reg >> shift & (1u << size) - 1; }

static u8 normal_frac_bits(GXCompType type) {
  switch (type) {
  case GX_U8:
    return 7;
  case GX_S8:
    return 6;
  case GX_U16:
    return 15;
  case GX_S16:
    return 14;
  default:
    return 0;
  }
}

static void refresh_copy_filter_flags() {
  bool aa = false;
  for (const auto& sample : g_gxState.copyFilterSamplePattern) {
    aa |= sample[0] != 6 || sample[1] != 6;
  }
  g_gxState.copyFilterAa = aa;

  static constexpr std::array<u8, 7> DefaultVFilter{0, 0, 21, 22, 21, 0, 0};
  bool vf = false;
  for (size_t i = 0; i < DefaultVFilter.size(); ++i) {
    vf |= g_gxState.copyFilterVFilter[i] != DefaultVFilter[i];
  }
  g_gxState.copyFilterVf = vf;
}

// BP register handler - decodes BP (RAS/pixel engine) register writes and updates g_gxState
static void handle_bp(u32 value, bool bigEndian) {
  u32 regId = (value >> 24) & 0xFF;
  // Mask off the register ID from the value for field extraction
  // (the regId is stored in bits 24-31, data is in bits 0-23)

  if (regId == 0xFE) {
    g_gxState.bpRegCache[regId] = value & 0x00FFFFFF;
    return;
  } else {
    const u32 ssMask = g_gxState.bpRegCache[0xFE];
    // A preceding 0xFE write is rare; the common path only has to prove the mask is already wide open.
    if (ssMask != 0x00FFFFFF) UNLIKELY {
      g_gxState.bpRegCache[0xFE] = 0x00FFFFFF;
    }
    const u32 merged = (g_gxState.bpRegCache[regId] & ~ssMask) | (value & ssMask);
    value = (regId << 24) | (merged & 0x00FFFFFF);
    const bool isTriggerReg =
        regId == 0x65 || regId == 0x66 || regId == 0x52 || regId == 0x45 || regId == 0x47 || regId == 0x48;
    if (!isTriggerReg && g_gxState.bpRegCache[regId] == value) return;
    g_gxState.bpRegCache[regId] = value;
  }
  // TEV color combiner stages (0xC0, 0xC2, 0xC4, ... 0xDE)
  if (regId >= 0xC0 && regId <= 0xDE && (regId & 1) == 0) {
    u32 stage = (regId - 0xC0) / 2;
    if (stage < MaxTevStages) {
      auto& s = g_gxState.tevStages[stage];
      s.colorPass.d = static_cast<GXTevColorArg>(bp_get(value, 4, 0));
      s.colorPass.c = static_cast<GXTevColorArg>(bp_get(value, 4, 4));
      s.colorPass.b = static_cast<GXTevColorArg>(bp_get(value, 4, 8));
      s.colorPass.a = static_cast<GXTevColorArg>(bp_get(value, 4, 12));
      s.colorOp.clamp = bp_get(value, 1, 19) != 0;
      s.colorOp.outReg = static_cast<GXTevRegID>(bp_get(value, 2, 22));
      if (bp_get(value, 2, 16) == 3) {
        // Bias==3 means compare mode: reconstruct GXTevOp enum (8 + 3-bit hw value)
        u32 hwOp = bp_get(value, 1, 18) | (bp_get(value, 2, 20) << 1);
        s.colorOp.op = static_cast<GXTevOp>(hwOp + 8);
        s.colorOp.bias = GX_TB_ZERO;
        s.colorOp.scale = GX_CS_SCALE_1;
      } else {
        // Normal mode: bit18 is op (0=ADD, 1=SUB), bits16-17 is bias, bits20-21 is scale
        s.colorOp.op = static_cast<GXTevOp>(bp_get(value, 1, 18));
        s.colorOp.bias = static_cast<GXTevBias>(bp_get(value, 2, 16));
        s.colorOp.scale = static_cast<GXTevScale>(bp_get(value, 2, 20));
      }
      mark_pipeline_state_dirty();
    }
    return;
  }

  // TEV alpha combiner stages (0xC1, 0xC3, 0xC5, ... 0xDF)
  if (regId >= 0xC1 && regId <= 0xDF && (regId & 1) == 1) {
    u32 stage = (regId - 0xC1) / 2;
    if (stage < MaxTevStages) {
      auto& s = g_gxState.tevStages[stage];
      s.tevSwapRas = static_cast<GXTevSwapSel>(bp_get(value, 2, 0));
      s.tevSwapTex = static_cast<GXTevSwapSel>(bp_get(value, 2, 2));
      s.alphaPass.d = static_cast<GXTevAlphaArg>(bp_get(value, 3, 4));
      s.alphaPass.c = static_cast<GXTevAlphaArg>(bp_get(value, 3, 7));
      s.alphaPass.b = static_cast<GXTevAlphaArg>(bp_get(value, 3, 10));
      s.alphaPass.a = static_cast<GXTevAlphaArg>(bp_get(value, 3, 13));
      s.alphaOp.clamp = bp_get(value, 1, 19) != 0;
      s.alphaOp.outReg = static_cast<GXTevRegID>(bp_get(value, 2, 22));
      if (bp_get(value, 2, 16) == 3) {
        u32 hwOp = bp_get(value, 1, 18) | (bp_get(value, 2, 20) << 1);
        s.alphaOp.op = static_cast<GXTevOp>(hwOp + 8);
        s.alphaOp.bias = GX_TB_ZERO;
        s.alphaOp.scale = GX_CS_SCALE_1;
      } else {
        s.alphaOp.op = static_cast<GXTevOp>(bp_get(value, 1, 18));
        s.alphaOp.bias = static_cast<GXTevBias>(bp_get(value, 2, 16));
        s.alphaOp.scale = static_cast<GXTevScale>(bp_get(value, 2, 20));
      }
      mark_pipeline_state_dirty();
    }
    return;
  }

  switch (regId) {
  // genMode (0x00)
  case 0x00: {
    g_gxState.numTexGens = bp_get(value, 4, 0);
    g_gxState.numChans = bp_get(value, 3, 4);
    // genMode owns the same numTexGens/numChans that XF 0x3F/0x09 decode, so the XF cache can no longer vouch for those two slots.
    g_gxState.invalidateXfReg(0x3F);
    g_gxState.invalidateXfReg(0x09);
    g_gxState.numTevStages = bp_get(value, 4, 10) + 1;
    static const bool noZFreeze = std::getenv("SPM_NO_ZFREEZE") != nullptr;  // diagnostic A/B for coplanar mode
    // Display lists switch coplanar too: SPM's hedge and fence materials turn it off inside their lists. Ignoring those
    // writes kept the hedges frozen to the ground's depth plane, hidden behind walls in 3D (2-2, issue #32), and hid
    // Mario in coplanar scenes. SPM_ZFREEZE_KEEP_DL=1 restores the old behaviour for comparison.
    static const bool keepDlZFreeze = std::getenv("SPM_ZFREEZE_KEEP_DL") != nullptr;
    if (!g_replayingDisplayList || !keepDlZFreeze) g_gxState.zFreeze = !noZFreeze && bp_get(value, 1, 19) != 0;
    else  // keep the cached register honest so the game's own coplanar-off write is not deduplicated away
      g_gxState.bpRegCache[0x00] = (g_gxState.bpRegCache[0x00] & ~(1u << 19)) | (u32(g_gxState.zFreeze) << 19);
    u32 hwCull = bp_get(value, 2, 14);
    { static int n = 0; if (g_spmDrawDump && n++ < 400) Log.warn("[spmgen] genmode {:#08x} hwcull {} texgens {} tev {}", value & 0xFFFFFF, hwCull, bp_get(value, 4, 0), bp_get(value, 4, 10) + 1); }
    // Swap front/back to match GX convention
    switch (hwCull) {
    case GX_CULL_FRONT:
      g_gxState.cullMode = GX_CULL_BACK;
      break;
    case GX_CULL_BACK:
      g_gxState.cullMode = GX_CULL_FRONT;
      break;
    default:
      g_gxState.cullMode = static_cast<GXCullMode>(hwCull);
      break;
    }
    g_gxState.numIndStages = bp_get(value, 3, 16);
    mark_pipeline_state_dirty();
    break;
  }

  // Display copy sample pattern (0x01-0x04), six 4-bit samples per BP reg.
  case 0x01:
  case 0x02:
  case 0x03:
  case 0x04: {
    const size_t first = static_cast<size_t>(regId - 0x01) * 6;
    for (size_t i = 0; i < 6; ++i) {
      const size_t sample = first + i;
      g_gxState.copyFilterSamplePattern[sample / 2][sample % 2] = static_cast<u8>(bp_get(value, 4, i * 4));
    }
    refresh_copy_filter_flags();
    break;
  }

  // Indirect texture mask (0x0F).
  case 0x0F:
    g_gxState.indTexMask = static_cast<u8>(value & 0xFF);
    g_gxState.stateDirty = true;
    break;

  // TEV indirect stages (0x10-0x1F)
  case 0x10:
  case 0x11:
  case 0x12:
  case 0x13:
  case 0x14:
  case 0x15:
  case 0x16:
  case 0x17:
  case 0x18:
  case 0x19:
  case 0x1A:
  case 0x1B:
  case 0x1C:
  case 0x1D:
  case 0x1E:
  case 0x1F: {
    u32 stage = regId - 0x10;
    if (stage < MaxTevStages) {
      auto& s = g_gxState.tevStages[stage];
      s.indTexStage = static_cast<GXIndTexStageID>(bp_get(value, 2, 0));
      s.indTexFormat = static_cast<GXIndTexFormat>(bp_get(value, 2, 2));
      s.indTexBiasSel = static_cast<GXIndTexBiasSel>(bp_get(value, 3, 4));
      s.indTexAlphaSel = static_cast<GXIndTexAlphaSel>(bp_get(value, 2, 7));
      s.indTexMtxId = static_cast<GXIndTexMtxID>(bp_get(value, 4, 9));
      s.indTexWrapS = static_cast<GXIndTexWrap>(bp_get(value, 3, 13));
      s.indTexWrapT = static_cast<GXIndTexWrap>(bp_get(value, 3, 16));
      s.indTexUseOrigLOD = bp_get(value, 1, 19) != 0;
      s.indTexAddPrev = bp_get(value, 1, 20) != 0;
      mark_pipeline_state_dirty();
    }
    break;
  }

  // Scissor registers (0x20, 0x21)
  case 0x20:
  case 0x21: {
    const u32 scis0 = g_gxState.bpRegCache[0x20];
    const u32 scis1 = g_gxState.bpRegCache[0x21];
    const int32_t tp = static_cast<int32_t>(bp_get(scis0, 11, 0)) - 342;
    const int32_t lf = static_cast<int32_t>(bp_get(scis0, 11, 12)) - 342;
    const int32_t bm = static_cast<int32_t>(bp_get(scis1, 11, 0)) - 342;
    const int32_t rt = static_cast<int32_t>(bp_get(scis1, 11, 12)) - 342;
    const int32_t wd = std::max(rt - lf + 1, 0);
    const int32_t ht = std::max(bm - tp + 1, 0);
    set_logical_scissor({lf, tp, wd, ht});
    break;
  }

  // Line/point size (0x22)
  case 0x22: {
    g_gxState.lineWidth = static_cast<u8>(bp_get(value, 8, 0));
    g_gxState.pointSize = static_cast<u8>(bp_get(value, 8, 8));
    g_gxState.lineTexOffset = static_cast<GXTexOffset>(bp_get(value, 3, 16));
    g_gxState.pointTexOffset = static_cast<GXTexOffset>(bp_get(value, 3, 19));
    g_gxState.lineHalfAspect = bp_get(value, 1, 22) != 0;
    g_gxState.stateDirty = true;
    break;
  }

  // Indirect texture scale (0x25, 0x26)
  case 0x25: {
    if (MaxIndStages > 0) {
      g_gxState.indStages[0].scaleS = static_cast<GXIndTexScale>(bp_get(value, 4, 0));
      g_gxState.indStages[0].scaleT = static_cast<GXIndTexScale>(bp_get(value, 4, 4));
    }
    if (MaxIndStages > 1) {
      g_gxState.indStages[1].scaleS = static_cast<GXIndTexScale>(bp_get(value, 4, 8));
      g_gxState.indStages[1].scaleT = static_cast<GXIndTexScale>(bp_get(value, 4, 12));
    }
    mark_pipeline_state_dirty();
    break;
  }
  case 0x26: {
    if (MaxIndStages > 2) {
      g_gxState.indStages[2].scaleS = static_cast<GXIndTexScale>(bp_get(value, 4, 0));
      g_gxState.indStages[2].scaleT = static_cast<GXIndTexScale>(bp_get(value, 4, 4));
    }
    if (MaxIndStages > 3) {
      g_gxState.indStages[3].scaleS = static_cast<GXIndTexScale>(bp_get(value, 4, 8));
      g_gxState.indStages[3].scaleT = static_cast<GXIndTexScale>(bp_get(value, 4, 12));
    }
    mark_pipeline_state_dirty();
    break;
  }

  // Indirect texture reference (0x27)
  case 0x27: {
    for (u32 i = 0; i < MaxIndStages; i++) {
      g_gxState.indStages[i].texMapId = static_cast<GXTexMapID>(bp_get(value, 3, i * 6));
      g_gxState.indStages[i].texCoordId = static_cast<GXTexCoordID>(bp_get(value, 3, i * 6 + 3));
    }
    mark_pipeline_state_dirty();
    break;
  }

  // TEV order / tref (0x28-0x2F) - 2 stages per register
  case 0x28:
  case 0x29:
  case 0x2A:
  case 0x2B:
  case 0x2C:
  case 0x2D:
  case 0x2E:
  case 0x2F: {
    u32 idx = regId - 0x28;
    u32 stage0 = idx * 2;
    u32 stage1 = idx * 2 + 1;
    { static int n = 0; if (g_spmDrawDump && n++ < 300) Log.warn("[spmtref] bp {:#x} = {:#08x} (st{} map {} coord {} en {} | st{} map {} coord {} en {})", regId, value & 0xFFFFFF, stage0, bp_get(value, 3, 0), bp_get(value, 3, 3), bp_get(value, 1, 6), stage1, bp_get(value, 3, 12), bp_get(value, 3, 15), bp_get(value, 1, 18)); }

    // Channel ID reverse mapping from hardware to GX
    static const GXChannelID r2c[] = {GX_COLOR0A0, GX_COLOR1A1,   GX_COLOR0A0,    GX_COLOR1A1,
                                      GX_COLOR0A0, GX_ALPHA_BUMP, GX_ALPHA_BUMPN, GX_COLOR_ZERO};

    if (stage0 < MaxTevStages) {
      auto& s = g_gxState.tevStages[stage0];
      s.texMapId = static_cast<GXTexMapID>(bp_get(value, 3, 0));
      s.texCoordId = static_cast<GXTexCoordID>(bp_get(value, 3, 3));
      // bit 6 = tex enable
      if (!bp_get(value, 1, 6)) {
        s.texMapId = GX_TEXMAP_NULL;
      }
      u32 chanHw = bp_get(value, 3, 7);
      s.channelId = (chanHw < 8) ? r2c[chanHw] : GX_COLOR_NULL;
    }
    if (stage1 < MaxTevStages) {
      auto& s = g_gxState.tevStages[stage1];
      s.texMapId = static_cast<GXTexMapID>(bp_get(value, 3, 12));
      s.texCoordId = static_cast<GXTexCoordID>(bp_get(value, 3, 15));
      if (!bp_get(value, 1, 18)) {
        s.texMapId = GX_TEXMAP_NULL;
      }
      u32 chanHw = bp_get(value, 3, 19);
      s.channelId = (chanHw < 8) ? r2c[chanHw] : GX_COLOR_NULL;
    }
    mark_pipeline_state_dirty();
    break;
  }

  // Z mode (0x40)
  case 0x40: {
    g_gxState.depthCompare = bp_get(value, 1, 0) != 0;
    g_gxState.depthFunc = static_cast<GXCompare>(bp_get(value, 3, 1));
    g_gxState.depthUpdate = bp_get(value, 1, 4) != 0;
    mark_pipeline_state_dirty();
    break;
  }

  // Blend mode / cmode0 (0x41)
  case 0x41: {
    bool blendEn = bp_get(value, 1, 0) != 0;
    bool logicEn = bp_get(value, 1, 1) != 0;
    bool dither = bp_get(value, 1, 2) != 0;
    g_gxState.colorUpdate = bp_get(value, 1, 3) != 0;
    g_gxState.alphaUpdate = bp_get(value, 1, 4) != 0;
    g_gxState.blendFacDst = static_cast<GXBlendFactor>(bp_get(value, 3, 5));
    g_gxState.blendFacSrc = static_cast<GXBlendFactor>(bp_get(value, 3, 8));
    bool subtract = bp_get(value, 1, 11) != 0;
    g_gxState.blendOp = static_cast<GXLogicOp>(bp_get(value, 4, 12));

    if (subtract) {
      g_gxState.blendMode = GX_BM_SUBTRACT;
    } else if (blendEn) {
      g_gxState.blendMode = GX_BM_BLEND;
    } else if (logicEn) {
      g_gxState.blendMode = GX_BM_LOGIC;
    } else {
      g_gxState.blendMode = GX_BM_NONE;
    }
    mark_pipeline_state_dirty();
    break;
  }

  // Dst alpha / cmode1 (0x42)
  case 0x42: {
    u8 alpha = bp_get(value, 8, 0);
    bool enabled = bp_get(value, 1, 8) != 0;
    g_gxState.dstAlpha = enabled ? alpha : UINT32_MAX;
    g_gxState.pixelFmt = decode_pixel_fmt(g_gxState.bpRegCache[0x43], value);
    mark_pipeline_state_dirty();
    break;
  }

  // PE control (0x43) - pixel format, z format, zcomp location
  case 0x43: {
    g_gxState.pixelFmt = decode_pixel_fmt(value, g_gxState.bpRegCache[0x42]);
    g_gxState.zFmt = static_cast<GXZFmt16>(bp_get(value, 3, 3));
    g_gxState.zCompLocBeforeTex = bp_get(value, 1, 6) != 0;
    mark_pipeline_state_dirty();
    break;
  }
  case 0x44:
    g_gxState.fieldMask = value & 0x3u;
    break;

  // Bounding box clear/update registers (0x55, 0x56)
  case 0x55:
  case 0x56: {
    const u32 offset = (regId & 2u);
    g_gxState.boundingBox[offset] = static_cast<u16>(value & 0x3ffu);
    g_gxState.boundingBox[offset + 1] = static_cast<u16>((value >> 10) & 0x3ffu);
    break;
  }
  case 0x58:
    g_gxState.revBits = value & 0x00FFFFFFu;
    break;

  // Scissor box offset (0x59)
  case 0x59: {
    g_gxState.scissorOffsetX = static_cast<s32>(((value & 0x3ffu) << 1) - 0x156u);
    g_gxState.scissorOffsetY = static_cast<s32>(((value & 0xffc00u) >> 9) - 0x156u);
    set_logical_scissor(g_gxState.logicalScissor);
    break;
  }

  // TLUT load address / execute (0x64, 0x65) and texture cache invalidate (0x66)
  case 0x64:
    break;
  case 0x65: {
    const u32 tmemOff = bp_get(value, 10, 0);
    const u32 lineCount = bp_get(value, 11, 10);
    if (tmemOff < MaxTluts) {
      auto& slot = g_gxState.loadedTluts[tmemOff];
      slot.loadTlut0 = g_gxState.bpRegCache[0x64];
      slot.numEntries = static_cast<u16>(bp_get(value, 10, 10) + 1);
    }
    const u32 srcPhys = (g_gxState.bpRegCache[0x64] & 0x00FFFFFFu) << 5;
    if (srcPhys != 0 && lineCount != 0) {
      const auto slice = aurora::resolve_guest_phys(srcPhys);
      if (slice.ptr != nullptr) {
        auto& tmemSlot = g_gxState.tmemTluts[tmemOff];
        tmemSlot.data = slice.ptr;
        tmemSlot.numEntries = static_cast<u16>(std::min<u32>(lineCount * 16u, slice.remaining / 2u));
        ++tmemSlot.revision;
        if (tmemSlot.revision == 0) tmemSlot.revision = 1;
        ++g_gxState.tlutLoadRevision;
        if (g_gxState.tlutLoadRevision == 0) g_gxState.tlutLoadRevision = 1;
        g_gxState.texMapDirtyMask = 0xFFu;
        g_gxState.stateDirty = true;
      }
    }
    break;
  }
  case 0x66:
    invalidate_static_texture_cache();
    break;
  case 0x68:
    g_gxState.fieldMode = value & 0x1u;
    break;

  // Alpha compare (0xF3)
  case 0xF3: {
    g_gxState.alphaCompare.ref0 = bp_get(value, 8, 0);
    g_gxState.alphaCompare.ref1 = bp_get(value, 8, 8);
    g_gxState.alphaCompare.comp0 = static_cast<GXCompare>(bp_get(value, 3, 16));
    g_gxState.alphaCompare.comp1 = static_cast<GXCompare>(bp_get(value, 3, 19));
    g_gxState.alphaCompare.op = static_cast<GXAlphaOp>(bp_get(value, 2, 22));
    mark_pipeline_state_dirty();
    break;
  }

  // TEV K color/alpha select (0xF6-0xFD)
  case 0xF6:
  case 0xF7:
  case 0xF8:
  case 0xF9:
  case 0xFA:
  case 0xFB:
  case 0xFC:
  case 0xFD: {
    u32 kselIdx = regId - 0xF6;
    // Swap table entries (packed into pairs of ksel registers)
    if (kselIdx < MaxTevSwap * 2) {
      u32 swapIdx = kselIdx / 2;
      if (kselIdx & 1) {
        g_gxState.tevSwapTable[swapIdx].blue = static_cast<GXTevColorChan>(bp_get(value, 2, 0));
        g_gxState.tevSwapTable[swapIdx].alpha = static_cast<GXTevColorChan>(bp_get(value, 2, 2));
      } else {
        g_gxState.tevSwapTable[swapIdx].red = static_cast<GXTevColorChan>(bp_get(value, 2, 0));
        g_gxState.tevSwapTable[swapIdx].green = static_cast<GXTevColorChan>(bp_get(value, 2, 2));
      }
    }
    // K color/alpha selection for 2 stages per register
    u32 stage0 = kselIdx * 2;
    u32 stage1 = kselIdx * 2 + 1;
    if (stage0 < MaxTevStages) {
      g_gxState.tevStages[stage0].kcSel = static_cast<GXTevKColorSel>(bp_get(value, 5, 4));
      g_gxState.tevStages[stage0].kaSel = static_cast<GXTevKAlphaSel>(bp_get(value, 5, 9));
    }
    if (stage1 < MaxTevStages) {
      g_gxState.tevStages[stage1].kcSel = static_cast<GXTevKColorSel>(bp_get(value, 5, 14));
      g_gxState.tevStages[stage1].kaSel = static_cast<GXTevKAlphaSel>(bp_get(value, 5, 19));
    }
    mark_pipeline_state_dirty();
    break;
  }

  // Fog A/B parameters (0xEE-0xF0)
  // FOG0 (0xEE): A parameter - sign(1)|exp(8)|mantissa(11) partial IEEE 754 float
  case 0xEE: {
    g_gxState.fog.fog0Raw = value;
    u32 a_mant = bp_get(value, 11, 0);
    u32 a_exp = bp_get(value, 8, 11);
    u32 a_sign = bp_get(value, 1, 19);
    u32 a_bits = (a_sign << 31) | (a_exp << 23) | (a_mant << 12);
    std::memcpy(&g_gxState.fog.aRaw, &a_bits, sizeof(g_gxState.fog.aRaw));
    u32 b_s = g_gxState.fog.fog2Raw & 0x1F;
    g_gxState.fog.a = std::ldexp(g_gxState.fog.aRaw, static_cast<int>(b_s));
    g_gxState.stateDirty = true;
    break;
  }
  // FOG1 (0xEF): B mantissa (24-bit)
  case 0xEF: {
    g_gxState.fog.fog1Raw = value;
    g_gxState.fog.bMagnitude = bp_get(value, 24, 0);
    u32 b_s = g_gxState.fog.fog2Raw & 0x1F;
    float B_mant = static_cast<float>(g_gxState.fog.bMagnitude) / 8388638.0f;
    g_gxState.fog.b = std::ldexp(B_mant, static_cast<int>(b_s) - 1);
    g_gxState.stateDirty = true;
    break;
  }
  // FOG2 (0xF0): B shift/exponent (5-bit)
  case 0xF0: {
    g_gxState.fog.fog2Raw = value;
    u32 b_s = bp_get(value, 5, 0);
    g_gxState.fog.bShift = b_s;
    u32 a_mant = bp_get(g_gxState.fog.fog0Raw, 11, 0);
    u32 a_exp = bp_get(g_gxState.fog.fog0Raw, 8, 11);
    u32 a_sign = bp_get(g_gxState.fog.fog0Raw, 1, 19);
    u32 a_bits = (a_sign << 31) | (a_exp << 23) | (a_mant << 12);
    std::memcpy(&g_gxState.fog.aRaw, &a_bits, sizeof(g_gxState.fog.aRaw));
    g_gxState.fog.a = std::ldexp(g_gxState.fog.aRaw, static_cast<int>(b_s));
    g_gxState.fog.bMagnitude = bp_get(g_gxState.fog.fog1Raw, 24, 0);
    float B_mant = static_cast<float>(g_gxState.fog.bMagnitude) / 8388638.0f;
    g_gxState.fog.b = std::ldexp(B_mant, static_cast<int>(b_s) - 1);
    g_gxState.stateDirty = true;
    break;
  }

  // Fog type + C parameter from FOG3 (0xF1)
  case 0xF1: {
    const u32 fogFunc = bp_get(value, 3, 21);
    const u32 fogProj = bp_get(value, 1, 20);
    const GXFogType prevFogType = g_gxState.fog.type;
    GXFogType fogType = static_cast<GXFogType>(fogFunc | (fogProj << 3));
    g_gxState.fog.type = fogType;
    // Decode C parameter (same partial float encoding as A)
    u32 c_mant = bp_get(value, 11, 0);
    u32 c_exp = bp_get(value, 8, 11);
    u32 c_sign = bp_get(value, 1, 19);
    u32 c_bits = (c_sign << 31) | (c_exp << 23) | (c_mant << 12);
    std::memcpy(&g_gxState.fog.c, &c_bits, sizeof(g_gxState.fog.c));
    if (fogType != prevFogType) {
      mark_pipeline_state_dirty();
    } else {
      g_gxState.stateDirty = true;
    }
    break;
  }

  // Fog color from FOGCLR (0xF2)
  case 0xF2: {
    u8 b = bp_get(value, 8, 0);
    u8 g = bp_get(value, 8, 8);
    u8 r = bp_get(value, 8, 16);
    g_gxState.fog.color = {
        static_cast<float>(r) / 255.f,
        static_cast<float>(g) / 255.f,
        static_cast<float>(b) / 255.f,
        1.f,
    };
    g_gxState.stateDirty = true;
    break;
  }

  // TEV and K color registers (0xE0-0xE7): even are RA, odd are BG.
  // Bit 23 selects a K color register over a TEV color register.
  case 0xE0:
  case 0xE1:
  case 0xE2:
  case 0xE3:
  case 0xE4:
  case 0xE5:
  case 0xE6:
  case 0xE7: {
    u32 idx = (regId - 0xE0) / 2;
    bool isRA = (regId & 1) == 0;
    bool isKColor = bp_get(value, 1, 23) != 0;
    { static int n = 0; if (g_spmDrawDump && n++ < 200) Log.warn("[spmkreg] bp {:#x} = {:#08x} k {} idx {} {}", regId, value & 0xFFFFFF, isKColor, idx, isRA ? "RA" : "BG"); }

    if (isKColor) {
      // K color register (8-bit components)
      if (idx < GX_MAX_KCOLOR) {
        auto& kc = g_gxState.kcolors[idx];
        if (isRA) {
          kc[0] = static_cast<float>(bp_get(value, 8, 0)) / 255.f;  // R
          kc[3] = static_cast<float>(bp_get(value, 8, 12)) / 255.f; // A
        } else {
          kc[2] = static_cast<float>(bp_get(value, 8, 0)) / 255.f;  // B
          kc[1] = static_cast<float>(bp_get(value, 8, 12)) / 255.f; // G
        }
        g_gxState.stateDirty = true;
      }
    } else {
      // TEV color register (11-bit signed components)
      if (idx < MaxTevRegs) {
        auto& cr = g_gxState.colorRegs[idx];
        if (isRA) {
          // 11-bit signed: sign-extend from 11 bits
          s32 r = bp_get(value, 11, 0);
          if (r & 0x400)
            r |= ~0x7FF; // sign extend
          s32 a = bp_get(value, 11, 12);
          if (a & 0x400)
            a |= ~0x7FF;
          cr[0] = static_cast<float>(r) / 255.f;
          cr[3] = static_cast<float>(a) / 255.f;
        } else {
          s32 b = bp_get(value, 11, 0);
          if (b & 0x400)
            b |= ~0x7FF;
          s32 g = bp_get(value, 11, 12);
          if (g & 0x400)
            g |= ~0x7FF;
          cr[2] = static_cast<float>(b) / 255.f;
          cr[1] = static_cast<float>(g) / 255.f;
        }
        g_gxState.stateDirty = true;
      }
    }
    break;
  }

  // Indirect texture matrices (0x06-0x0E), three consecutive registers per 3x2 matrix:
  // matrix 0 at 0x06, matrix 1 at 0x09, matrix 2 at 0x0C.
  case 0x06:
  case 0x07:
  case 0x08:
  case 0x09:
  case 0x0A:
  case 0x0B:
  case 0x0C:
  case 0x0D:
  case 0x0E: {
    u32 idx = (regId - 0x06) / 3;    // matrix index (0-2)
    u32 column = (regId - 0x06) % 3; // column index (0-2)
    auto& info = g_gxState.indTexMtxs[idx];

    // Decode one packed matrix column: [m[0][column], m[1][column]].
    s32 col0 = bp_get(value, 11, 0);
    if (col0 & 0x400)
      col0 |= ~0x7FF; // sign-extend from 11 bits
    s32 col1 = bp_get(value, 11, 11);
    if (col1 & 0x400)
      col1 |= ~0x7FF;

    auto& packedColumn = column == 0 ? info.mtx.m0 : (column == 1 ? info.mtx.m1 : info.mtx.m2);
    packedColumn.x = static_cast<float>(col0) / 1024.0f;
    packedColumn.y = static_cast<float>(col1) / 1024.0f;
    info.rawMantissa[column][0] = col0;
    info.rawMantissa[column][1] = col1;

    // Accumulate the indirect matrix scale exponent. The SDK writes two bits per column, but the
    // hardware ignores the third column's top bit, leaving 5 bits for adjScale = scaleExp + 17.
    u32 scaleBits = bp_get(value, 2, 22);
    u32 shift = column * 2;
    if (column == 2) {
      info.adjScaleRaw = (info.adjScaleRaw & ~(1u << shift)) | ((scaleBits & 1u) << shift);
    } else {
      info.adjScaleRaw = (info.adjScaleRaw & ~(3u << shift)) | (scaleBits << shift);
    }
    info.scaleExp = static_cast<s8>(info.adjScaleRaw) - 17;

    g_gxState.stateDirty = true;
    break;
  }

  // SU texture coordinate scale registers (0x30-0x3F): even (suTs0) carry S-axis scale, bias, cyl
  // wrap and line/point offset; odd (suTs1) carry the T-axis equivalents.
  case 0x30:
  case 0x31:
  case 0x32:
  case 0x33:
  case 0x34:
  case 0x35:
  case 0x36:
  case 0x37:
  case 0x38:
  case 0x39:
  case 0x3A:
  case 0x3B:
  case 0x3C:
  case 0x3D:
  case 0x3E:
  case 0x3F: {
    u32 coordIdx = (regId - 0x30) / 2;
    bool isT = (regId & 1) != 0;
    auto& tcs = g_gxState.texCoordScales[coordIdx];
    if (isT) {
      tcs.scaleT = static_cast<u16>(bp_get(value, 16, 0));
      tcs.biasT = bp_get(value, 1, 16) != 0;
      tcs.cylWrapT = bp_get(value, 1, 17) != 0;
    } else {
      tcs.scaleS = static_cast<u16>(bp_get(value, 16, 0));
      tcs.biasS = bp_get(value, 1, 16) != 0;
      tcs.cylWrapS = bp_get(value, 1, 17) != 0;
      tcs.lineOffset = bp_get(value, 1, 18) != 0;
      tcs.pointOffset = bp_get(value, 1, 19) != 0;
    }
    g_gxState.stateDirty = true;
    break;
  }

  // Copy clear color (0x4F-0x50) and depth (0x51)
  case 0x49: {
    g_gxState.dispCopySrc.x = static_cast<int32_t>(bp_get(value, 10, 0));
    g_gxState.dispCopySrc.y = static_cast<int32_t>(bp_get(value, 10, 10));
    break;
  }
  case 0x4A: {
    g_gxState.dispCopySrc.width = static_cast<int32_t>(bp_get(value, 10, 0) + 1u);
    g_gxState.dispCopySrc.height = static_cast<int32_t>(bp_get(value, 10, 10) + 1u);
    break;
  }
  case 0x4B: {
    g_gxState.copyDstPhys = (value & 0x00FFFFFFu) << 5;
    break;
  }
  case 0x4D: {
    g_gxState.copyDstStride = static_cast<u16>(bp_get(value, 10, 0));
    g_gxState.dispCopyDstWidth = static_cast<u16>(((bp_get(value, 10, 0) << 5) + 31u) >> 1);
    break;
  }
  case 0x4E: {
    const u32 iScale = bp_get(value, 9, 0);
    if (iScale != 0) {
      g_gxState.dispCopyYScale = 256.f / static_cast<float>(iScale);
    }
    break;
  }
  case 0x4F: {
    u8 r = bp_get(value, 8, 0);
    u8 a = bp_get(value, 8, 8);
    g_gxState.clearColor[0] = static_cast<float>(r) / 255.f;
    g_gxState.clearColor[3] = static_cast<float>(a) / 255.f;
    g_gxState.stateDirty = true;
    break;
  }
  case 0x50: {
    u8 b = bp_get(value, 8, 0);
    u8 g = bp_get(value, 8, 8);
    g_gxState.clearColor[2] = static_cast<float>(b) / 255.f;
    g_gxState.clearColor[1] = static_cast<float>(g) / 255.f;
    g_gxState.stateDirty = true;
    break;
  }
  case 0x51: {
    g_gxState.clearDepth = bp_get(value, 24, 0);
    g_gxState.stateDirty = true;
    break;
  }
  case 0xF4: {
    g_gxState.zTextureBias = value & 0x00FFFFFFu;
    mark_pipeline_state_dirty();
    break;
  }
  case 0xF5: {
    g_gxState.zTextureFmt = static_cast<u8>(bp_get(value, 2, 0));
    g_gxState.zTextureOp = static_cast<GXZTexOp>(bp_get(value, 2, 2));
    mark_pipeline_state_dirty();
    break;
  }
  case 0x52: {
    g_gxState.copyClamp = static_cast<GXFBClamp>(bp_get(value, 2, 0));
    g_gxState.texCopyFmt = static_cast<GXTexFmt>(bp_get(value, 4, 3));
    g_gxState.dispCopyGamma = static_cast<GXGamma>(bp_get(value, 2, 7));
    g_gxState.texCopyHalfScale = bp_get(value, 1, 9) != 0;
    g_gxState.dispCopyFrame2Field = bp_get(value, 2, 12);
    break;
  }
  case 0x53: {
    g_gxState.copyFilterVFilter[0] = static_cast<u8>(bp_get(value, 6, 0));
    g_gxState.copyFilterVFilter[1] = static_cast<u8>(bp_get(value, 6, 6));
    g_gxState.copyFilterVFilter[2] = static_cast<u8>(bp_get(value, 6, 12));
    g_gxState.copyFilterVFilter[3] = static_cast<u8>(bp_get(value, 6, 18));
    refresh_copy_filter_flags();
    break;
  }
  case 0x54: {
    g_gxState.copyFilterVFilter[4] = static_cast<u8>(bp_get(value, 6, 0));
    g_gxState.copyFilterVFilter[5] = static_cast<u8>(bp_get(value, 6, 6));
    g_gxState.copyFilterVFilter[6] = static_cast<u8>(bp_get(value, 6, 12));
    refresh_copy_filter_flags();
    break;
  }
  case 0xE8:
  case 0xE9:
  case 0xEA:
  case 0xEB:
  case 0xEC:
  case 0xED: {
    const u32 slot = regId - 0xE8;
    const u32 prev = g_gxState.fogRange[slot];
    const u32 next = value & 0x00FFFFFFu;
    g_gxState.fogRange[slot] = next;
    // Only fogRange[0] bit 10 (range adjust enable) feeds PipelineConfig.
    if (slot == 0 && ((prev ^ next) & (1u << 10)) != 0) {
      mark_pipeline_state_dirty();
    } else {
      g_gxState.stateDirty = true;
    }
    break;
  }

  default:
    if (const auto mapping = decode_tex_bp_reg(regId); mapping.has_value()) {
      auto& slot = g_gxState.loadedTextures[mapping->texMapId];
      auto update_hw_mips_flag = [](GXTexObj_& obj) {
        const u32 mf = bp_get(obj.mode0, 3, 5) & 3u;
        if (mf == 1u || mf == 2u || bp_get(obj.mode1, 8, 8) != 0u) {
          obj.flags |= 1u;
        } else {
          obj.flags &= ~1u;
        }
      };
      bool changed = false;
      switch (mapping->kind) {
      case TexBpRegMapping::Kind::Mode0:
        changed = slot.mode0 != value;
        if (changed) {
          slot.mode0 = value;
          if (slot.texObjId == 0) {
            update_hw_mips_flag(slot);
          }
        }
        break;
      case TexBpRegMapping::Kind::Mode1:
        changed = slot.mode1 != value;
        if (changed) {
          slot.mode1 = value;
          if (slot.texObjId == 0) {
            update_hw_mips_flag(slot);
          }
        }
        break;
      case TexBpRegMapping::Kind::Image0:
        changed = slot.image0 != value;
        if (changed) {
          slot.image0 = value;
          slot.mWidth = 0;
          slot.mHeight = 0;
          slot.mFormat = gfx::InvalidTextureFormat;
        }
        break;
      case TexBpRegMapping::Kind::Image3: {
        const u32 phys = (value & 0x00FFFFFFu) << 5;
        if (phys != 0) {
          const auto slice = aurora::resolve_guest_phys(phys);
          if (slice.ptr != nullptr) {
            const bool wasHw = (slot.texObjId == 0);
            changed = slot.image3 != value || slot.data != slice.ptr || !wasHw ||
                      slot.mWidth != 0 || slot.mHeight != 0 || slot.mFormat != gfx::InvalidTextureFormat;
            slot.image3 = value;
            slot.data = slice.ptr;
            slot.mWidth = 0;
            slot.mHeight = 0;
            slot.mFormat = gfx::InvalidTextureFormat;
            slot.texObjId = 0;
            slot.texDataVersion = 0;
            slot.set_no_cache(false);
            update_hw_mips_flag(slot);
            break;
          }
        }
        changed = slot.image3 != value;
        if (changed) {
          slot.image3 = value;
        }
        break;
      }
      case TexBpRegMapping::Kind::Tlut:
        if (slot.texObjId == 0) {
          const auto hwTlut = static_cast<GXTlut>(0x80000000u | (value & 0x0FFFu));
          changed = slot.tlut != hwTlut;
          if (changed) {
            slot.tlut = hwTlut;
          }
        }
        break;
      case TexBpRegMapping::Kind::Image1:
      case TexBpRegMapping::Kind::Image2:
        // GXTexRegion regs
        break;
      }
      if (changed) {
        g_gxState.texMapDirtyMask |= static_cast<u8>(1u << mapping->texMapId);
        g_gxState.stateDirty = true;
      }
    } else {
#ifndef NDEBUG
      Log.debug("Unhandled BP register 0x{:02X} (value 0x{:06X})", regId, value & 0xFFFFFF);
#endif
    }
    break;
  }
}

void apply_bp_word(u32 word) {
  if (worker::enabled() && !worker::on_gx_thread()) UNLIKELY {
    note_decode_off_gx_thread("BP register");
  }
  const bool wasDirty = g_gxState.stateDirty;
  handle_bp(word, true);
  if (MergeSuspectsOn()) note_write(0, 0x100 | (word >> 24), word & 0x00FFFFFFu, wasDirty);
}

// The runtime's gather-pipe parser and display-list interpreter hand BP writes here instead of through the FIFO.
// They are decoded state: with the GX thread on they are queued in order (decoding one here, on the producer, changed
// the state under draws the GX thread had not decoded yet: Brawl's HUD and fighters drew with later textures, TEV
// colours and texture modes).
extern "C" void GXApplyBPReg(u8 reg, u32 value) {
  const u32 word = (static_cast<u32>(reg) << 24) | (value & 0x00FFFFFFu);
  if (worker::producer()) {
    worker::submit_bp(word);
    return;
  }
  apply_bp_word(word);
}

static bool cacheable_cp_register(u8 addr) {
  return addr == 0x30 || addr == 0x40 || addr == 0x50 || addr == 0x60 || (addr >= 0x70 && addr <= 0x97);
}

static std::array<u32, 0x100> s_cpRegisterCache{};
static std::array<bool, 0x100> s_cpRegisterCacheValid{};

void reset_cp_register_cache() {
  s_cpRegisterCache.fill(0);
  s_cpRegisterCacheValid.fill(false);
}

static bool cp_register_write_unchanged(u8 addr, u32 value) {
  if (!cacheable_cp_register(addr)) return false;

  if (s_cpRegisterCacheValid[addr] && s_cpRegisterCache[addr] == value) {
    return true;
  }
  s_cpRegisterCacheValid[addr] = true;
  s_cpRegisterCache[addr] = value;
  return false;
}

// CP register handler - decodes CP register writes and updates g_gxState
static void handle_cp(u8 addr, u32 value, bool bigEndian) {
  if (cp_register_write_unchanged(addr, value)) return;

  switch (addr) {
  // VCD low (0x50)
  case 0x50: {
    auto& vd = g_gxState.vtxDesc;
    auto& svd = g_gxState.sourceVtxDesc;
    vd[GX_VA_PNMTXIDX] = static_cast<GXAttrType>(bp_get(value, 1, 0));
    vd[GX_VA_TEX0MTXIDX] = static_cast<GXAttrType>(bp_get(value, 1, 1));
    vd[GX_VA_TEX1MTXIDX] = static_cast<GXAttrType>(bp_get(value, 1, 2));
    vd[GX_VA_TEX2MTXIDX] = static_cast<GXAttrType>(bp_get(value, 1, 3));
    vd[GX_VA_TEX3MTXIDX] = static_cast<GXAttrType>(bp_get(value, 1, 4));
    vd[GX_VA_TEX4MTXIDX] = static_cast<GXAttrType>(bp_get(value, 1, 5));
    vd[GX_VA_TEX5MTXIDX] = static_cast<GXAttrType>(bp_get(value, 1, 6));
    vd[GX_VA_TEX6MTXIDX] = static_cast<GXAttrType>(bp_get(value, 1, 7));
    vd[GX_VA_TEX7MTXIDX] = static_cast<GXAttrType>(bp_get(value, 1, 8));
    vd[GX_VA_POS] = static_cast<GXAttrType>(bp_get(value, 2, 9));
    vd[GX_VA_NRM] = static_cast<GXAttrType>(bp_get(value, 2, 11));
    vd[GX_VA_CLR0] = static_cast<GXAttrType>(bp_get(value, 2, 13));
    vd[GX_VA_CLR1] = static_cast<GXAttrType>(bp_get(value, 2, 15));
    for (int attr = GX_VA_PNMTXIDX; attr <= GX_VA_CLR1; ++attr) {
      svd[attr] = vd[attr];
    }
    mark_pipeline_state_dirty();
    g_gxState.clearVtxSizeCache();
    break;
  }

  // VCD high (0x60)
  case 0x60: {
    auto& vd = g_gxState.vtxDesc;
    auto& svd = g_gxState.sourceVtxDesc;
    vd[GX_VA_TEX0] = static_cast<GXAttrType>(bp_get(value, 2, 0));
    vd[GX_VA_TEX1] = static_cast<GXAttrType>(bp_get(value, 2, 2));
    vd[GX_VA_TEX2] = static_cast<GXAttrType>(bp_get(value, 2, 4));
    vd[GX_VA_TEX3] = static_cast<GXAttrType>(bp_get(value, 2, 6));
    vd[GX_VA_TEX4] = static_cast<GXAttrType>(bp_get(value, 2, 8));
    vd[GX_VA_TEX5] = static_cast<GXAttrType>(bp_get(value, 2, 10));
    vd[GX_VA_TEX6] = static_cast<GXAttrType>(bp_get(value, 2, 12));
    vd[GX_VA_TEX7] = static_cast<GXAttrType>(bp_get(value, 2, 14));
    for (int attr = GX_VA_TEX0; attr <= GX_VA_TEX7; ++attr) {
      svd[attr] = vd[attr];
    }
    mark_pipeline_state_dirty();
    g_gxState.clearVtxSizeCache();
    break;
  }

  // Matrix index A (0x30)
  case 0x30: {
    g_gxState.currentPnMtx = bp_get(value, 6, 0) / 3;
    bool tcgChanged = false;
    for (u32 i = 0; i < 4 && i < MaxTexCoord; i++) {
      auto texMtx = static_cast<GXTexMtx>(bp_get(value, 6, 6 + i * 6));
      assert(texMtx >= 0 && texMtx <= GXTexMtx::GX_IDENTITY);
      if (g_gxState.tcgs[i].mtx != texMtx) {
        g_gxState.tcgs[i].mtx = texMtx;
        tcgChanged = true;
      }
    }
    // Same matrix indices as XF 0x18: keep XF cache in sync so GXSetCurrentMtx's paired XF 0x18 write deduplicates.
    g_gxState.storeXfReg(0x18, value);
    if (tcgChanged) {
      mark_pipeline_state_dirty();
    } else {
      g_gxState.stateDirty = true;
    }
    break;
  }

  // Matrix index B (0x40)
  case 0x40: {
    bool tcgChanged = false;
    for (u32 i = 0; i < 4 && (i + 4) < MaxTexCoord; i++) {
      auto texMtx = static_cast<GXTexMtx>(bp_get(value, 6, i * 6));
      assert(texMtx >= 0 && texMtx <= GXTexMtx::GX_IDENTITY);
      if (g_gxState.tcgs[i + 4].mtx != texMtx) {
        g_gxState.tcgs[i + 4].mtx = texMtx;
        tcgChanged = true;
      }
    }
    g_gxState.storeXfReg(0x19, value);
    if (tcgChanged) {
      mark_pipeline_state_dirty();
    } else {
      g_gxState.stateDirty = true;
    }
    break;
  }

  default:
    // VAT A registers (0x70-0x77)
    if (addr >= 0x70 && addr <= 0x77) {
      u32 fmt = addr - 0x70;
      auto& vf = g_gxState.vtxFmts[fmt];
      vf.attrs[GX_VA_POS].cnt = static_cast<GXCompCnt>(bp_get(value, 1, 0));
      vf.attrs[GX_VA_POS].type = static_cast<GXCompType>(bp_get(value, 3, 1));
      vf.attrs[GX_VA_POS].frac = static_cast<u8>(bp_get(value, 5, 4));
      vf.attrs[GX_VA_NRM].type = static_cast<GXCompType>(bp_get(value, 3, 10));
      if (bp_get(value, 1, 31) != 0) {
        vf.attrs[GX_VA_NRM].cnt = GX_NRM_NBT3;
      } else {
        vf.attrs[GX_VA_NRM].cnt = bp_get(value, 1, 9) != 0 ? GX_NRM_NBT : GX_NRM_XYZ;
      }
      vf.attrs[GX_VA_NRM].frac = normal_frac_bits(vf.attrs[GX_VA_NRM].type);
      vf.attrs[GX_VA_CLR0].cnt = static_cast<GXCompCnt>(bp_get(value, 1, 13));
      vf.attrs[GX_VA_CLR0].type = static_cast<GXCompType>(bp_get(value, 3, 14));
      vf.attrs[GX_VA_CLR0].frac = 0;
      vf.attrs[GX_VA_CLR1].cnt = static_cast<GXCompCnt>(bp_get(value, 1, 17));
      vf.attrs[GX_VA_CLR1].type = static_cast<GXCompType>(bp_get(value, 3, 18));
      vf.attrs[GX_VA_CLR1].frac = 0;
      vf.attrs[GX_VA_TEX0].cnt = static_cast<GXCompCnt>(bp_get(value, 1, 21));
      vf.attrs[GX_VA_TEX0].type = static_cast<GXCompType>(bp_get(value, 3, 22));
      vf.attrs[GX_VA_TEX0].frac = static_cast<u8>(bp_get(value, 5, 25));
      mark_pipeline_state_dirty();
      g_gxState.clearVtxSizeCache();
    }
    // VAT B registers (0x80-0x87)
    else if (addr >= 0x80 && addr <= 0x87) {
      u32 fmt = addr - 0x80;
      auto& vf = g_gxState.vtxFmts[fmt];
      vf.attrs[GX_VA_TEX1].cnt = static_cast<GXCompCnt>(bp_get(value, 1, 0));
      vf.attrs[GX_VA_TEX1].type = static_cast<GXCompType>(bp_get(value, 3, 1));
      vf.attrs[GX_VA_TEX1].frac = static_cast<u8>(bp_get(value, 5, 4));
      vf.attrs[GX_VA_TEX2].cnt = static_cast<GXCompCnt>(bp_get(value, 1, 9));
      vf.attrs[GX_VA_TEX2].type = static_cast<GXCompType>(bp_get(value, 3, 10));
      vf.attrs[GX_VA_TEX2].frac = static_cast<u8>(bp_get(value, 5, 13));
      vf.attrs[GX_VA_TEX3].cnt = static_cast<GXCompCnt>(bp_get(value, 1, 18));
      vf.attrs[GX_VA_TEX3].type = static_cast<GXCompType>(bp_get(value, 3, 19));
      vf.attrs[GX_VA_TEX3].frac = static_cast<u8>(bp_get(value, 5, 22));
      vf.attrs[GX_VA_TEX4].cnt = static_cast<GXCompCnt>(bp_get(value, 1, 27));
      vf.attrs[GX_VA_TEX4].type = static_cast<GXCompType>(bp_get(value, 3, 28));
      // TEX4 frac is in VAT C
      mark_pipeline_state_dirty();
      g_gxState.clearVtxSizeCache();
    }
    // VAT C registers (0x90-0x97)
    else if (addr >= 0x90 && addr <= 0x97) {
      u32 fmt = addr - 0x90;
      auto& vf = g_gxState.vtxFmts[fmt];
      vf.attrs[GX_VA_TEX4].frac = static_cast<u8>(bp_get(value, 5, 0));
      vf.attrs[GX_VA_TEX5].cnt = static_cast<GXCompCnt>(bp_get(value, 1, 5));
      vf.attrs[GX_VA_TEX5].type = static_cast<GXCompType>(bp_get(value, 3, 6));
      vf.attrs[GX_VA_TEX5].frac = static_cast<u8>(bp_get(value, 5, 9));
      vf.attrs[GX_VA_TEX6].cnt = static_cast<GXCompCnt>(bp_get(value, 1, 14));
      vf.attrs[GX_VA_TEX6].type = static_cast<GXCompType>(bp_get(value, 3, 15));
      vf.attrs[GX_VA_TEX6].frac = static_cast<u8>(bp_get(value, 5, 18));
      vf.attrs[GX_VA_TEX7].cnt = static_cast<GXCompCnt>(bp_get(value, 1, 23));
      vf.attrs[GX_VA_TEX7].type = static_cast<GXCompType>(bp_get(value, 3, 24));
      vf.attrs[GX_VA_TEX7].frac = static_cast<u8>(bp_get(value, 5, 27));
      mark_pipeline_state_dirty();
      g_gxState.clearVtxSizeCache();
    }
    // Array base addresses (0xA0-0xAF)
    else if (addr >= 0xA0 && addr <= 0xAF) {
      const u32 attrIdx = addr - 0xA0 + GX_VA_POS;
      if (attrIdx < GX_VA_MAX_ATTR) {
        const auto slice = aurora::resolve_guest_phys(value);
        auto& array = g_gxState.arrays[attrIdx];
        void* const newData = const_cast<u8*>(slice.ptr);
        const bool leChanged = array.le != false;
        if (array.data != newData || !array.guestSized || leChanged) {
          array.data = newData;
          array.size = slice.remaining;
          array.le = false;
          array.guestSized = true;
          array.uploadedSize = 0;
          array.cachedRange = {};
          if (leChanged) {
            mark_pipeline_state_dirty();
          } else {
            g_gxState.stateDirty = true;
          }
        }
      }
    }
    // Array strides (0xB0-0xBF)
    else if (addr >= 0xB0 && addr <= 0xBF) {
      u32 attrIdx = addr - 0xB0 + GX_VA_POS;
      if (attrIdx < GX_VA_MAX_ATTR) {
        auto& array = g_gxState.arrays[attrIdx];
        const auto newStride = static_cast<u8>(value);
        if (array.stride != newStride) {
          array.stride = newStride;
          array.cachedRange = {};
          array.uploadedSize = 0;
          mark_pipeline_state_dirty();
        }
      }
    }
    break;
  }
}

// XF register handler - decodes XF (transform unit) register writes and updates g_gxState
static void handle_xf(const u8* data, u32& pos, u32 size, bool bigEndian) {
  // These bounds must hold in release too: CHECK() is a no-op under NDEBUG, so relying on it alone let a truncated guest display list read past `data`.
  if (pos > size || size - pos < 4) UNLIKELY {
      CHECK(false, "XF header read overrun");
      pos = size;
      return;
    }
  u32 header = read_u32(data + pos, bigEndian);
  pos += 4;

  u32 count = ((header >> 16) & 0xFFFF) + 1;
  u32 addr = header & 0xFFFF;
  u32 dataBytes = count * 4;
  // Log.warn("  xf: addr {:04x} count {} dataBytes {} pos {} -> {}", addr, count, dataBytes, pos, pos + dataBytes);
  if (size - pos < dataBytes) UNLIKELY {
      CHECK(false, "XF data read overrun: need {} bytes at pos {}", dataBytes, pos);
      pos = size;
      return;
    }

  const u8* xfData = data + pos;

  if (copy_xf_data(addr, xfData, count, bigEndian)) {
    // copy_xf_data handled everything.
  } else if (addr >= 0x1000) {
    // XF registers (0x1000+)
    u32 xfAddr = addr - 0x1000;
    bool viewportUpdated = false;
    bool projectionUpdated = false;
    for (u32 i = 0; i < count; i++) {
      u32 reg = xfAddr + i;
      u32 val = read_u32(xfData + i * 4, bigEndian);

      // Skip register writes that decode to state we already hold.
      const bool cacheable = reg < g_gxState.xfRegCache.size();
      const bool unchanged = cacheable && g_gxState.xfRegMatches(reg, val);
      if (cacheable) g_gxState.storeXfReg(reg, val);
      // Viewport (0x1A-0x1F) and projection (0x20-0x26) keep their unconditional apply below; only the banks that already had skip semantics and the TexGen bank drop out here.
      if (unchanged && (reg <= 0x19 || reg >= 0x3F)) continue;

      switch (reg) {
      case 0x00:
        g_gxState.xfError = val;
        break;
      case 0x08:
        // XF vertex specs (numColors, numNormals, numTexCoords) - informational
        break;
      case 0x09:
        // numChans
        g_gxState.numChans = val;
        g_gxState.stateDirty = true;
        break;
      case 0x0A:
        // Ambient color 0
        g_gxState.colorChannelState[GX_COLOR0].ambColor = unpack_color(val);
        g_gxState.colorChannelState[GX_ALPHA0].ambColor = unpack_color(val);
        g_gxState.stateDirty = true;
        break;
      case 0x0B:
        // Ambient color 1
        g_gxState.colorChannelState[GX_COLOR1].ambColor = unpack_color(val);
        g_gxState.colorChannelState[GX_ALPHA1].ambColor = unpack_color(val);
        g_gxState.stateDirty = true;
        break;
      case 0x0C:
        // Material color 0
        g_gxState.colorChannelState[GX_COLOR0].matColor = unpack_color(val);
        g_gxState.colorChannelState[GX_ALPHA0].matColor = unpack_color(val);
        g_gxState.stateDirty = true;
        break;
      case 0x0D:
        // Material color 1
        g_gxState.colorChannelState[GX_COLOR1].matColor = unpack_color(val);
        g_gxState.colorChannelState[GX_ALPHA1].matColor = unpack_color(val);
        g_gxState.stateDirty = true;
        break;
      case 0x0E:
      case 0x0F:
      case 0x10:
      case 0x11: {
        // Channel control registers
        u32 chanId = reg - 0x0E;
        { static int n = 0; if (g_spmDrawDump && n++ < 120) Log.warn("[spmchan] xf chanctrl {} = {:#x}", chanId, val); }
        if (chanId < MaxColorChannels) {
          auto& chan = g_gxState.colorChannelConfig[chanId];
          const ColorChannelConfig prev = chan;
          chan.matSrc = static_cast<GXColorSrc>(bp_get(val, 1, 0));
          chan.lightingEnabled = bp_get(val, 1, 1) != 0;
          u32 lightsLo = bp_get(val, 4, 2);
          chan.ambSrc = static_cast<GXColorSrc>(bp_get(val, 1, 6));
          chan.diffFn = static_cast<GXDiffuseFn>(bp_get(val, 2, 7));
          u32 lightsHi = bp_get(val, 4, 11);
          switch (bp_get(val, 2, 9)) {
          case 1:
            chan.attnFn = GX_AF_SPEC;
            break;
          case 3:
            chan.attnFn = GX_AF_SPOT;
            break;
          case 0:
          case 2:
          default:
            chan.attnFn = GX_AF_NONE;
            break;
          }
          u32 lightMask = lightsLo | (lightsHi << 4);
          g_gxState.colorChannelState[chanId].lightMask = GX::LightMask{lightMask};
          if (chan != prev) {
            mark_pipeline_state_dirty();
          } else {
            g_gxState.stateDirty = true;
          }
        }
        break;
      }
      case 0x12:
        g_gxState.dualTex = val;
        mark_pipeline_state_dirty();
        break;
      case 0x18: {
        // Matrix index A: PnMtx + TexCoord0-3 matrix indices
        g_gxState.currentPnMtx = bp_get(val, 6, 0) / 3;
        bool tcgChanged = false;
        for (u32 i = 0; i < 4 && i < MaxTexCoord; i++) {
          auto texMtx = static_cast<GXTexMtx>(bp_get(val, 6, 6 + i * 6));
          assert(texMtx >= 0 && texMtx <= GXTexMtx::GX_IDENTITY);
          if (g_gxState.tcgs[i].mtx != texMtx) {
            g_gxState.tcgs[i].mtx = texMtx;
            tcgChanged = true;
          }
        }
        if (tcgChanged) {
          mark_pipeline_state_dirty();
        } else {
          g_gxState.stateDirty = true;
        }
        break;
      }
      case 0x19: {
        // Matrix index B: TexCoord4-7 matrix indices
        bool tcgChanged = false;
        for (u32 i = 0; i < 4 && (i + 4) < MaxTexCoord; i++) {
          const auto texMtx = static_cast<GXTexMtx>(bp_get(val, 6, i * 6));
          if (g_gxState.tcgs[i + 4].mtx != texMtx) {
            g_gxState.tcgs[i + 4].mtx = texMtx;
            tcgChanged = true;
          }
        }
        if (tcgChanged) {
          mark_pipeline_state_dirty();
        } else {
          g_gxState.stateDirty = true;
        }
        break;
      }
      case 0x1A:
      case 0x1B:
      case 0x1C:
      case 0x1D:
      case 0x1E:
      case 0x1F: {
        // Viewport: sx, sy, sz, ox, oy, oz at XF 0x101A-0x101F
        const u32 vpOff = reg - 0x1A;
        g_gxState.xfViewport[vpOff] = read_f32(xfData + i * 4, bigEndian);
        viewportUpdated = true;
        break;
      }
      case 0x20:
      case 0x21:
      case 0x22:
      case 0x23:
      case 0x24:
      case 0x25:
      case 0x26: {
        // Projection: 6 params + type at XF 0x1020-0x1026
        const u32 projOff = reg - 0x20;
        flush_zfreeze_draws_if_pending();  // snapshot any pending draws before mutating projection
        if (projOff < g_gxState.xfProjection.size()) {
          g_gxState.xfProjection[projOff] = read_f32(xfData + i * 4, bigEndian);
        } else {
          g_gxState.projType = static_cast<GXProjectionType>(val);
        }
        projectionUpdated = true;
        break;
      }
      case 0x3F:
        // numTexGens
        g_gxState.numTexGens = val;
        mark_pipeline_state_dirty();
        break;
      default:
        // TexGen config (0x40-0x4F) and post-transform (0x50-0x5F)
        if (reg >= 0x40 && reg <= 0x4F) {
          u32 tcIdx = reg - 0x40;
          if (tcIdx < MaxTexCoord) {
            auto& tcg = g_gxState.tcgs[tcIdx];
            bool proj = bp_get(val, 1, 1) != 0;
            u32 form = bp_get(val, 1, 2);
            u32 tgType = bp_get(val, 3, 4);
            u32 srcRow = bp_get(val, 5, 7);
            tcg.inputFormAB11 = form == 0;

            if (tgType == 0) {
              tcg.type = proj ? GX_TG_MTX3x4 : GX_TG_MTX2x4;
            } else if (tgType == 1) {
              // Bump mapping
              tcg.type = static_cast<GXTexGenType>(bp_get(val, 3, 15) + 2);
            } else if (tgType == 2 || tgType == 3) {
              tcg.type = GX_TG_SRTG;
            }

            // Decode source from row
            static const GXTexGenSrc rowToSrc[] = {GX_TG_POS,  GX_TG_NRM,  GX_TG_COLOR0, GX_TG_BINRM, GX_TG_TANGENT,
                                                   GX_TG_TEX0, GX_TG_TEX1, GX_TG_TEX2,   GX_TG_TEX3,  GX_TG_TEX4,
                                                   GX_TG_TEX5, GX_TG_TEX6, GX_TG_TEX7};
            if (srcRow < 13) {
              tcg.src = rowToSrc[srcRow];
            }
            mark_pipeline_state_dirty();
          }
        } else if (reg >= 0x50 && reg <= 0x5F) {
          u32 tcIdx = reg - 0x50;
          if (tcIdx < MaxTexCoord) {
            g_gxState.tcgs[tcIdx].postMtx = static_cast<GXPTTexMtx>(bp_get(val, 6, 0) + 64);
            g_gxState.tcgs[tcIdx].normalize = bp_get(val, 1, 8) != 0;
            mark_pipeline_state_dirty();
          }
        } else {
#ifndef NDEBUG
          Log.debug("Unhandled XF register 0x{:04X} (value 0x{:08X})", reg, val);
#endif
        }
        break;
      }
    }
    if (viewportUpdated) {
      apply_xf_viewport();
    }
    if (projectionUpdated || viewportUpdated) {  // the widening depends on both
      apply_xf_projection();
    }
  }

  pos += dataBytes;
}

static void handle_draw_overrun(u8 cmd, u16 vtxCount, u32 vtxSize, u32 totalVtxBytes, const u8* data, const u32& pos,
                                u32 size) {
  static u32 truncatedDrawLogCount = 0;
  if (truncatedDrawLogCount >= 64) {
    if (truncatedDrawLogCount == 64) {
      Log.warn("suppressing further truncated draw diagnostics");
    }
    ++truncatedDrawLogCount;
    return;
  }
  ++truncatedDrawLogCount;

  // Hex dump around the draw command for debugging
  u32 cmdPos = pos - 2 - 1; // opcode byte position (before vtxCount and pos++)
  u32 dumpStart = 0;
  u32 dumpEnd = std::min(size, 256u);
  std::string hex;
  for (u32 i = dumpStart; i < dumpEnd; i++) {
    if (i == cmdPos)
      hex += fmt::format("[{:02x}]", data[i]);
    else
      hex += fmt::format(" {:02x}", data[i]);
  }
  Log.warn("  hex dump around truncated draw cmd (pos {}-{}):{}", dumpStart, dumpEnd - 1, hex);
  const auto fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  Log.warn("  truncated draw cmd=0x{:02X} fmt={} vtxCount={} vtxSize={} desc pn={} pos={} nrm={} clr0={} clr1={} "
            "tex0={} tex1={} tex2={} tex3={} tex4={} tex5={} tex6={} tex7={}",
            cmd, static_cast<u32>(fmt), vtxCount, vtxSize, g_gxState.vtxDesc[GX_VA_PNMTXIDX],
            g_gxState.vtxDesc[GX_VA_POS], g_gxState.vtxDesc[GX_VA_NRM], g_gxState.vtxDesc[GX_VA_CLR0],
            g_gxState.vtxDesc[GX_VA_CLR1], g_gxState.vtxDesc[GX_VA_TEX0], g_gxState.vtxDesc[GX_VA_TEX1],
            g_gxState.vtxDesc[GX_VA_TEX2], g_gxState.vtxDesc[GX_VA_TEX3], g_gxState.vtxDesc[GX_VA_TEX4],
            g_gxState.vtxDesc[GX_VA_TEX5], g_gxState.vtxDesc[GX_VA_TEX6], g_gxState.vtxDesc[GX_VA_TEX7]);
  Log.warn("  fmt {} attrs pos({},{}) nrm({},{}) clr0({},{}) tex0({},{}) tex1({},{})",
            static_cast<u32>(fmt), static_cast<u32>(vtxFmt.attrs[GX_VA_POS].cnt),
            static_cast<u32>(vtxFmt.attrs[GX_VA_POS].type), static_cast<u32>(vtxFmt.attrs[GX_VA_NRM].cnt),
            static_cast<u32>(vtxFmt.attrs[GX_VA_NRM].type), static_cast<u32>(vtxFmt.attrs[GX_VA_CLR0].cnt),
            static_cast<u32>(vtxFmt.attrs[GX_VA_CLR0].type), static_cast<u32>(vtxFmt.attrs[GX_VA_TEX0].cnt),
            static_cast<u32>(vtxFmt.attrs[GX_VA_TEX0].type), static_cast<u32>(vtxFmt.attrs[GX_VA_TEX1].cnt),
            static_cast<u32>(vtxFmt.attrs[GX_VA_TEX1].type));
  Log.warn("stopping FIFO decode at truncated draw: need {} bytes at pos {}, have {}", totalVtxBytes, pos, size);
}

// Draw command handler - parses vertices inline and caches results
static u32 calculate_last_vtx_size(GXVtxFmt fmt) {
  u32 vtxSize = 0;
  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto attr = static_cast<GXAttr>(i);
    const auto& attrFmt = vtxFmt.attrs[i];
    switch (g_gxState.vtxDesc[i]) {
    case GX_NONE:
      break;
    case GX_DIRECT: {
      vtxSize += comp_type_size(attr, attrFmt.type) * comp_cnt_count(attr, attrFmt.cnt);
      break;
    }
    case GX_INDEX8:
      vtxSize += (attr == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3) ? 3 : 1;
      break;
    case GX_INDEX16:
      vtxSize += (attr == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3) ? 6 : 2;
      break;
    }
    if (i == GX_VA_POS - 1) {
      g_gxState.lastVtxMatrixPrefix = static_cast<u16>(vtxSize);  // every attribute before POS is a matrix index
    }
  }

  g_gxState.lastVtxFmt = fmt;
  g_gxState.lastVtxSize = vtxSize;
  // The format is selected by the draw opcode, without a register write.
  // Even equal-stride formats may decode bytes differently, so do not merge
  // into a draw using the previous format's shader and uniform layout.
  g_gxState.stateDirty = true;

  return vtxSize;
}

static void handle_draw_unmerged(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount,
                                 gfx::Range vertRange, uint16_t usedPnMtxMask,
                                 HashType matrixTopologySignature,
                                 HashType geometrySignature, bool interpolationIdentityActive);

// The per-draw geometry signature, matrix-usage mask and draw-identity hashes exist purely to feed frame interpolation (build_uniform consumes them only after its `frame_interpolation_fps() == 0` early-out).
static inline bool frame_interpolation_identity_needed() noexcept {
  // SPM draws its levels with an orthographic camera, so orthographic draws interpolate too (the
  // perspective-only gate was for NSMBW, whose orthographic draws are only HUD).
  return frame_interpolation_active();
}

static uint32_t matrix_index_prefix_size(GXVtxFmt fmt) noexcept {
  // Cached with the vertex size, and invalidated with it (clearVtxSizeCache), for the format the last draw used.
  if (g_gxState.lastVtxFmt == fmt) LIKELY {
    return g_gxState.lastVtxMatrixPrefix;
  }
  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  uint32_t size = 0;
  for (int i = GX_VA_PNMTXIDX; i < GX_VA_POS; ++i) {
    const auto attr = static_cast<GXAttr>(i);
    switch (g_gxState.vtxDesc[i]) {
    case GX_NONE:
      break;
    case GX_DIRECT:
      size += comp_type_size(attr, vtxFmt.attrs[i].type) *
              comp_cnt_count(attr, vtxFmt.attrs[i].cnt);
      break;
    case GX_INDEX8:
      ++size;
      break;
    case GX_INDEX16:
      size += 2;
      break;
    }
  }
  return size;
}

static HashType draw_geometry_signature(GXVtxFmt fmt, const uint8_t* vertices,
                                        uint16_t vtxCount, uint32_t vtxStride) noexcept {
  Hasher hasher;
  hasher.update(vtxCount);
  hasher.update(vtxStride);

  // Matrix-index bytes select an instance's current XF palette slots, so they are deliberately excluded from mesh identity.
  const uint32_t matrixPrefix = std::min(matrix_index_prefix_size(fmt), vtxStride);
  if (matrixPrefix == 0) {
    // Most draws have no direct matrix-index prefix.
    hasher.update(vertices, static_cast<size_t>(vtxCount) * vtxStride);
  } else {
    for (uint16_t vertex = 0; vertex < vtxCount; ++vertex) {
      hasher.update(vertices + static_cast<size_t>(vertex) * vtxStride + matrixPrefix,
                    vtxStride - matrixPrefix);
    }
  }

  // Identical index streams can address different vertex arrays.
  for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
    if (g_gxState.vtxDesc[i] != GX_INDEX8 && g_gxState.vtxDesc[i] != GX_INDEX16) {
      continue;
    }
    const auto& array = g_gxState.arrays[i];
    const auto attribute = static_cast<uint32_t>(i);
    const auto source = reinterpret_cast<uintptr_t>(array.data);
    hasher.update(attribute);
    hasher.update(source);
    hasher.update(array.stride);
  }
  return static_cast<HashType>(hasher.digest());
}

struct PnMtxUsage {
  uint16_t mask = 0;
  HashType topologySignature = 0;
};

// Slot mask only.
static uint16_t pn_mtx_mask(const uint8_t* vertices, uint16_t vtxCount,
                            uint32_t vtxStride) noexcept {
  if (g_gxState.vtxDesc[GX_VA_PNMTXIDX] != GX_DIRECT) {
    return static_cast<uint16_t>(1u << std::min<uint32_t>(g_gxState.currentPnMtx, MaxPnMtx - 1));
  }
  uint16_t mask = 0;
  for (uint16_t vertex = 0; vertex < vtxCount; ++vertex) {
    const uint32_t matrixIndex = vertices[static_cast<size_t>(vertex) * vtxStride] / 3u;
    if (matrixIndex < MaxPnMtx) {
      mask |= static_cast<uint16_t>(1u << matrixIndex);
    }
  }
  return mask;
}

static PnMtxUsage pn_mtx_usage(const uint8_t* vertices, uint16_t vtxCount,
                               uint32_t vtxStride) noexcept {
  if (g_gxState.vtxDesc[GX_VA_PNMTXIDX] != GX_DIRECT) {
    const uint32_t matrixIndex = std::min<uint32_t>(g_gxState.currentPnMtx, MaxPnMtx - 1);
    return {
        .mask = static_cast<uint16_t>(1u << matrixIndex),
        // There is no vertex matrix-index topology in this path.
        .topologySignature = 0,
    };
  }

  Hasher topologyHasher;
  topologyHasher.update(vtxCount);
  uint16_t mask = 0;
  for (uint16_t vertex = 0; vertex < vtxCount; ++vertex) {
    // GX matrix-index attributes precede every other vertex attribute and are always one byte.
    const uint8_t rawMatrixIndex = vertices[static_cast<size_t>(vertex) * vtxStride];
    topologyHasher.update(rawMatrixIndex);
    const uint32_t matrixIndex = rawMatrixIndex / 3u;
    if (matrixIndex < MaxPnMtx) {
      mask |= static_cast<uint16_t>(1u << matrixIndex);
    }
  }
  return {
      .mask = mask,
      .topologySignature = static_cast<HashType>(topologyHasher.digest()),
  };
}

// Whether the most recent unmerged draw recorded an interpolation snapshot, so a draw merged into it knows there is a snapshot to extend.
static bool s_lastDrawRecordedInterpolation = false;

struct CachedIndexTemplate {
  bool valid = false;
  GXPrimitive prim = static_cast<GXPrimitive>(0);
  u16 vtxCount = 0;
  u32 indexCount = 0;
  IndexBuffer indices{};
};

static const CachedIndexTemplate& cached_index_template(GXPrimitive prim, u16 vtxCount) {
  // Topology expansion is immutable for a primitive/count pair.
  constexpr size_t CacheSize = 256;
  static std::array<CachedIndexTemplate, CacheSize> cache{};
  const u32 key = (static_cast<u32>(underlying(prim)) << 16) | vtxCount;
  auto& entry = cache[(key ^ (key >> 9)) & (CacheSize - 1)];
  if (entry.valid && entry.prim == prim && entry.vtxCount == vtxCount) LIKELY {
    return entry;
  }

  entry.valid = true;
  entry.prim = prim;
  entry.vtxCount = vtxCount;
  entry.indexCount = prepare_idx_template(entry.indices, prim, vtxCount);
  return entry;
}

struct CachedPipelineState {
  gfx::PipelineRef ref = 0;
  HashType configHash = 0;
  // Carried here so the draw can be recorded without keeping the PipelineConfig that produced it alive; it is the only field of the config the draw itself still needs.
  u32 dstAlpha = UINT32_MAX;
  ShaderInfo shaderInfo{};
};

// Every config reaching cached_pipeline_state comes from populate_pipeline_config over a fresh PipelineConfig{}, which
// writes tevStages[0, tevStageCount) and leaves the later stages default-constructed. Two such configs are byte-equal
// iff their tails (tevStageCount onwards) and used prefixes are, so hash and compare only those: ~1 KB instead of
// ~2.9 KB for SPM's 1-3 stage materials. Unseeded because XXH3's seeded long path rebuilds its 192-byte secret on
// every call; configHash never leaves this process.
static constexpr size_t kPipelineStagesOffset = offsetof(PipelineConfig, shaderConfig) + offsetof(ShaderConfig, tevStages);
static constexpr size_t kPipelineTailOffset = offsetof(PipelineConfig, shaderConfig) + offsetof(ShaderConfig, tevStageCount);
static_assert(kPipelineStagesOffset + MaxTevStages * sizeof(TevStage) == kPipelineTailOffset,
              "only unused TEV stages may sit between the used prefix and the tail");

static size_t pipeline_config_prefix_bytes(const PipelineConfig& config) {
  return kPipelineStagesOffset + std::min<size_t>(config.shaderConfig.tevStageCount, MaxTevStages) * sizeof(TevStage);
}

static HashType pipeline_config_hash(const PipelineConfig& config) {
  const auto* bytes = reinterpret_cast<const u8*>(&config);
  return hash_combine(xxh3_hash_s(bytes, pipeline_config_prefix_bytes(config)),
                      xxh3_hash_s(bytes + kPipelineTailOffset, sizeof(PipelineConfig) - kPipelineTailOffset));
}

static bool same_pipeline_config(const PipelineConfig& lhs, const PipelineConfig& rhs) {
  const auto* a = reinterpret_cast<const u8*>(&lhs);
  const auto* b = reinterpret_cast<const u8*>(&rhs);
  // The tail holds tevStageCount, so once it matches both prefixes have the same length.
  const bool same =
      std::memcmp(a + kPipelineTailOffset, b + kPipelineTailOffset, sizeof(PipelineConfig) - kPipelineTailOffset) == 0 &&
      std::memcmp(a, b, pipeline_config_prefix_bytes(lhs)) == 0;
#ifndef NDEBUG
  CHECK(!same || std::memcmp(a, b, sizeof(PipelineConfig)) == 0, "pipeline config differs in an unused TEV stage");
#endif
  return same;
}

static const CachedPipelineState& cached_pipeline_state(const PipelineConfig& config) {
  constexpr size_t CacheSize = 1024;
  struct Entry {
    bool valid = false;
    PipelineConfig config{};
    CachedPipelineState state{};
  };
  static std::array<Entry, CacheSize> cache{};

  const HashType hash = pipeline_config_hash(config);
  auto& entry = cache[hash & (CacheSize - 1)];
  if (entry.valid && entry.state.configHash == hash && same_pipeline_config(entry.config, config)) LIKELY {
    return entry.state;
  }

  entry.valid = true;
  entry.config = config;
  entry.state = {
      .ref = gfx::pipeline_ref(config),
      .configHash = hash,
      .dstAlpha = config.dstAlpha,
      .shaderInfo = build_shader_info(config.shaderConfig),
  };
  return entry.state;
}

// Resolving a pipeline the long way costs a ~2.7KB zero-init, a full populate_pipeline_config, an XXH3 over the whole config and a memcmp against the hash-indexed slot -- roughly 11KB of memory traffic for a result that is almost always identical to the previous draw's.
static const CachedPipelineState& resolve_pipeline_state(GXPrimitive prim, GXVtxFmt fmt) {
  struct Memo {
    const CachedPipelineState* state = nullptr;
    u32 generation = 0;
    u32 sampleCount = 0;
    GXPrimitive prim = static_cast<GXPrimitive>(0);
    GXVtxFmt fmt = static_cast<GXVtxFmt>(0);
  };
  static Memo memo{};

  const u32 sampleCount = gfx::get_sample_count();
  const u32 generation = g_gxState.pipelineStateGeneration;
  if (memo.state != nullptr && memo.generation == generation && memo.sampleCount == sampleCount &&
      memo.prim == prim && memo.fmt == fmt) LIKELY {
    return *memo.state;
  }

  PipelineConfig config{};
  populate_pipeline_config(config, prim, fmt);
  // cached_pipeline_state hands back a reference into a fixed direct-mapped table, so the address stays valid; the entry it points at can only be rewritten by another call to that function, and every such call goes through this miss path and replaces the memo in the same breath.
  const CachedPipelineState& state = cached_pipeline_state(config);
  memo = Memo{
      .state = &state,
      .generation = generation,
      .sampleCount = sampleCount,
      .prim = prim,
      .fmt = fmt,
  };
  return state;
}


// SPM bring-up diagnostic: runtime sets g_spmDrawDump during the drawdump frame.
static void spm_log_draw_extent(u8 prim, GXVtxFmt fmt, const u8* verts, u32 count, u32 vtxSize, bool be);
static void spm_dump_draw_logged(const char* path, u8 prim, u32 fmt, u32 count, u32 vtxSize, const u8* v, bool be);
// SPM diagnostic (g_spmDrawDump): each draw of the dump frame. The check is inline: every draw calls this, and the
// logging body's frame setup cost ~1.5% of the GX thread even when the dump was off.
static inline void spm_dump_draw(const char* path, u8 prim, u32 fmt, u32 count, u32 vtxSize, const u8* v, bool be) {
  if (g_spmDrawDump) UNLIKELY {
    spm_dump_draw_logged(path, prim, fmt, count, vtxSize, v, be);
  }
}
[[gnu::noinline, gnu::cold]] static void spm_dump_draw_logged(const char* path, u8 prim, u32 fmt, u32 count,
                                                             u32 vtxSize, const u8* v, bool be) {
  static int n = 0;
  if (!g_spmDrawDump || n++ > 6000) return;
  spm_log_draw_extent(prim, static_cast<GXVtxFmt>(fmt), v, count, vtxSize, be);
  float pm[16];
  std::memcpy(pm, &g_gxState.proj, sizeof(pm));
  const u32 mi = g_gxState.currentPnMtx / 3u;
  float mv[12] = {};
  if (mi < MaxPnMtx) std::memcpy(mv, &g_gxState.pnMtx[mi].pos, sizeof(mv));
  const auto& vp = g_gxState.renderViewport;
  float pos[3] = {};
  const u32 pre = matrix_index_prefix_size(static_cast<GXVtxFmt>(fmt));
  const bool posF32 = g_gxState.vtxDesc[GX_VA_POS] == GX_DIRECT && g_gxState.vtxFmts[fmt].attrs[GX_VA_POS].type == GX_F32;
  if (v && posF32 && vtxSize >= pre + 12) {
    for (int i = 0; i < 3; ++i) {
      u32 w;
      std::memcpy(&w, v + pre + i * 4, 4);
      if (be) w = (w >> 24) | ((w >> 8) & 0xFF00) | ((w << 8) & 0xFF0000) | (w << 24);
      std::memcpy(&pos[i], &w, 4);
    }
  }
  {
    static int arrLogged = 0;
    if (arrLogged < 30 && prim == 0x98) {
      ++arrLogged;
      for (const GXAttr at : {GX_VA_POS, GX_VA_NRM, GX_VA_CLR0, GX_VA_TEX0}) {
        const auto& ar = g_gxState.arrays[at];
        const auto& af = g_gxState.vtxFmts[fmt].attrs[at];
        char hex[3 * 16 + 1] = {};
        if (ar.data != nullptr && ar.size >= 16) {
          for (int i = 0; i < 16; ++i) std::snprintf(hex + i * 3, 4, "%02x ", static_cast<const u8*>(ar.data)[i]);
        }
        Log.warn("[spmarr] attr {} desc {} fmt cnt {} type {} frac {} array size {} stride {} le {} first16 {}", static_cast<int>(at),
                 static_cast<int>(g_gxState.vtxDesc[at]), static_cast<int>(af.cnt), static_cast<int>(af.type), static_cast<int>(af.frac), ar.size,
                 static_cast<int>(ar.stride), ar.le, hex);
      }
    }
  }
  {
    static int clipLogged = 0;
    const auto& pa = g_gxState.arrays[GX_VA_POS];
    const auto& pf = g_gxState.vtxFmts[fmt].attrs[GX_VA_POS];
    if (clipLogged < 6000 && prim == 0x98 && v && pa.data != nullptr && g_gxState.vtxDesc[GX_VA_POS] == GX_INDEX16 &&
        pf.type == GX_S16 && vtxSize >= pre + 2) {
      ++clipLogged;
      float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f, z0 = 1e9f, z1 = -1e9f;
      int oobN = 0;
      float lv[8][4] = {};
      u32 li[8] = {};
      for (u32 k = 0; k < count && k < 64; ++k) {
        const u8* ip = v + pre + k * vtxSize;
        u32 idx = be ? ((u32(ip[0]) << 8) | ip[1]) : ((u32(ip[1]) << 8) | ip[0]);
        if ((idx + 1u) * pa.stride > pa.size) { ++oobN; continue; }
        const u8* ep = static_cast<const u8*>(pa.data) + idx * pa.stride;
        float lp[3];
        for (int c = 0; c < 3; ++c) {
          s16 sv = pa.le ? s16(ep[c * 2] | (ep[c * 2 + 1] << 8)) : s16((ep[c * 2] << 8) | ep[c * 2 + 1]);
          lp[c] = float(sv) / float(1 << pf.frac);
        }
        float vv[3];
        for (int r = 0; r < 3; ++r) vv[r] = mv[r * 4] * lp[0] + mv[r * 4 + 1] * lp[1] + mv[r * 4 + 2] * lp[2] + mv[r * 4 + 3];
        const float cw = pm[12] * vv[0] + pm[13] * vv[1] + pm[14] * vv[2] + pm[15];
        const float cx = (pm[0] * vv[0] + pm[1] * vv[1] + pm[2] * vv[2] + pm[3]) / cw;
        const float cy = (pm[4] * vv[0] + pm[5] * vv[1] + pm[6] * vv[2] + pm[7]) / cw;
        const float cz = (pm[8] * vv[0] + pm[9] * vv[1] + pm[10] * vv[2] + pm[11]) / cw;
        x0 = std::min(x0, cx); x1 = std::max(x1, cx); y0 = std::min(y0, cy); y1 = std::max(y1, cy);
        z0 = std::min(z0, cz); z1 = std::max(z1, cz);
        lv[k & 7][0] = cx; lv[k & 7][1] = cy; lv[k & 7][2] = cz; lv[k & 7][3] = cw; li[k & 7] = idx;
      }
      if (x1 - x0 > 0.5f && y1 - y0 > 0.3f) {  // wall-sized: log each vertex (index, ndc, clip w) and cull mode
        static int bigLogged = 0;
        for (u32 k = 0; k < count && k < 8 && bigLogged < 400; ++k, ++bigLogged)
          Log.warn("[spmbig] v{} idx {} ndc {:.3f} {:.3f} {:.4f} w {:.2f} cull {} n {}", k, li[k], lv[k][0], lv[k][1], lv[k][2], lv[k][3],
                   (int)g_gxState.cullMode, count);
      }
      {  // per-draw state, to compare the missing wall with furniture that renders
        static int stLogged = 0;
        const auto& rv = g_gxState.renderViewport;
        const auto& rs = g_gxState.renderScissor;
        resolve_zfreeze_plane();
        if (stLogged++ < 6000)
          Log.warn("[spmst] {} be {} frz {} {:.4f},{:.4f},{:.4f},{} cu {} au {} zc {} zf {} zu {} blend {} lop {} pn {} vp {:.0f},{:.0f} {:.0f}x{:.0f} z {:.2f}-{:.2f} sc {},{} {}x{} chans {} tg {} tev {} bbox {:.2f},{:.2f}..{:.2f},{:.2f} oz {:.7f}..{:.7f}",
                   path, be, g_gxState.zFreeze, g_gxState.zFreezePlane.x(), g_gxState.zFreezePlane.y(), g_gxState.zFreezePlane.z(), g_gxState.zFreezePlane.w(), g_gxState.colorUpdate, g_gxState.alphaUpdate, g_gxState.depthCompare, (int)g_gxState.depthFunc, g_gxState.depthUpdate, (int)g_gxState.blendMode,
                   (int)g_gxState.blendOp, g_gxState.currentPnMtx, rv.left, rv.top, rv.width, rv.height, rv.znear, rv.zfar, rs.x, rs.y,
                   rs.width, rs.height, g_gxState.numChans, g_gxState.numTexGens, g_gxState.numTevStages, x0, y0, x1, y1, z0, z1);
      }
      const auto& to = g_gxState.loadedTextures[0];
      unsigned sum = 0, nz = 0;
      if (to.data != nullptr) for (int i = 0; i < 64; ++i) { u8 bb = static_cast<const u8*>(to.data)[i]; sum += bb; nz += bb != 0; }
      {
        static std::set<const void*> dumped;
        if (to.data != nullptr && to.format() == 14 && dumped.size() < 40 && dumped.insert(to.data).second) {
          char fn[128];
          std::snprintf(fn, sizeof(fn), "spmtex_%02zu_%ux%u_m%u.bin", dumped.size(), to.width(), to.height(), (unsigned)((to.mode0 >> 4) & 7));
          if (FILE* fp = std::fopen(fn, "wb")) { std::fwrite(to.data, 1, size_t(to.width()) * to.height() / 2 * 4 / 3 + 64, fp); std::fclose(fp); }
          Log.warn("[spmtexdump] {} mode0 {:08x} mode1 {:08x} image0 {:08x}", fn, to.mode0, to.mode1, to.image0);
        }
      }
      Log.warn("[spmq] n {} oob {} ndc {:.3f} {:.3f} {:.3f} {:.3f} z {:.4f} {:.4f} tex {} {}x{} f{} sum {} nz {} tlut {} zu {}", count, oobN, x0, y0, x1, y1, z0, z1,
               to.data, to.width(), to.height(), to.format(), sum, nz, (int)to.tlut, g_gxState.depthUpdate);
    }
  }
  static int tev98Logged = 0;
  const bool log98 = prim == 0x98 && tev98Logged < 4 && (++tev98Logged, true);
  if (log98) {
    const auto& ac = g_gxState.alphaCompare;
    Log.warn("[spmtex] alpha comp0 {} ref0 {} op {} comp1 {} ref1 {} blend {} src {} dst {}", (int)ac.comp0, ac.ref0, (int)ac.op, (int)ac.comp1,
             ac.ref1, (int)g_gxState.blendMode, (int)g_gxState.blendFacSrc, (int)g_gxState.blendFacDst);
    for (int m = 0; m < 2; ++m) {
      const auto& to = g_gxState.loadedTextures[m];
      char hex[3 * 16 + 1] = {};
      if (to.data != nullptr) for (int i = 0; i < 16; ++i) std::snprintf(hex + i * 3, 4, "%02x ", static_cast<const u8*>(to.data)[i]);
      Log.warn("[spmtex] map{} {}x{} fmt {} data {} wrap {} {} tlut {} first16 {}", m, to.width(), to.height(), to.format(), to.data,
               (int)to.wrap_s(), (int)to.wrap_t(), (int)to.tlut, hex);
    }
  }
  if ((prim & 0xF8) == 0x80 || log98) {
    if ((prim & 0xF8) == 0x80) {
      const auto& to = g_gxState.loadedTextures[0];
      float c0[4], c1[4];
      std::memcpy(c0, &g_gxState.colorRegs[1], sizeof(c0));
      std::memcpy(c1, &g_gxState.colorRegs[2], sizeof(c1));
      Log.warn("[spmquadtex] map0 {} {}x{} fmt {} copy {} c0 {:.2f},{:.2f},{:.2f},{:.2f} c1 {:.2f},{:.2f},{:.2f},{:.2f}", to.data, to.width(),
               to.height(), to.format(), find_copy_texture_for_texobj(to) != nullptr, c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2], c1[3]);
      static std::set<const void*> dumped;  // the quad's CMPR texture, for decoding offline
      if (to.data != nullptr && to.format() == 14 && to.width() >= 256 && dumped.size() < 8 && dumped.insert(to.data).second) {
        char fn[128];
        std::snprintf(fn, sizeof(fn), "spmquad_%02zu_%ux%u.bin", dumped.size(), to.width(), to.height());
        if (FILE* fp = std::fopen(fn, "wb")) { std::fwrite(to.data, 1, size_t(to.width()) * to.height() / 2, fp); std::fclose(fp); }
      }
    }
    for (u32 i = 0; i < g_gxState.numTevStages && i < 4; ++i) {
      const auto& t = g_gxState.tevStages[i];
      Log.warn("[spmtev] st{} c {} {} {} {} op {} out {} cl {} sc {} | a {} {} {} {} op {} out {} | kc {} ka {} map {} coord {} chan {}", i,
               (int)t.colorPass.a, (int)t.colorPass.b, (int)t.colorPass.c, (int)t.colorPass.d, (int)t.colorOp.op,
               (int)t.colorOp.outReg, t.colorOp.clamp, (int)t.colorOp.scale, (int)t.alphaPass.a, (int)t.alphaPass.b,
               (int)t.alphaPass.c, (int)t.alphaPass.d, (int)t.alphaOp.op, (int)t.alphaOp.outReg, (int)t.kcSel, (int)t.kaSel,
               (int)t.texMapId, (int)t.texCoordId, (int)t.channelId);
    }
    float c[4][4], k[4][4], mat[4], amb[4];
    std::memcpy(c, &g_gxState.colorRegs, sizeof(c));
    std::memcpy(k, &g_gxState.kcolors, sizeof(k));
    std::memcpy(mat, &g_gxState.colorChannelState[0].matColor, sizeof(mat));
    std::memcpy(amb, &g_gxState.colorChannelState[0].ambColor, sizeof(amb));
    const auto& cc = g_gxState.colorChannelConfig[0];
    Log.warn("[spmtev] regs prev {:.2f},{:.2f},{:.2f},{:.2f} r0 {:.2f},{:.2f},{:.2f},{:.2f} r1 {:.2f},{:.2f},{:.2f},{:.2f} r2 {:.2f},{:.2f},{:.2f},{:.2f} "
             "k0 {:.2f},{:.2f},{:.2f},{:.2f} k1 {:.2f},{:.2f},{:.2f},{:.2f} mat {:.2f},{:.2f},{:.2f},{:.2f} amb {:.2f},{:.2f},{:.2f},{:.2f} "
             "chan0 mat {} amb {} lit {}",
             c[0][0], c[0][1], c[0][2], c[0][3], c[1][0], c[1][1], c[1][2], c[1][3], c[2][0], c[2][1], c[2][2], c[2][3], c[3][0],
             c[3][1], c[3][2], c[3][3], k[0][0], k[0][1], k[0][2], k[0][3], k[1][0], k[1][1], k[1][2], k[1][3], mat[0], mat[1], mat[2],
             mat[3], amb[0], amb[1], amb[2], amb[3], (int)cc.matSrc, (int)cc.ambSrc, cc.lightingEnabled);
  }
}


// SPM: GX's bounding box is filled by the rasterizer, which Aurora has no readback for. SPM reads it
// after drawing offscreen objects (paper-flip effects, offscreen map objects, character extension
// textures) to know what to copy, so while it is armed (GXClearBoundingBox until GXReadBoundingBox)
// project every drawn position on the CPU with the raw XF projection/viewport, as the GPU would.
static float spm_bbox_comp(const u8* p, GXCompType t, u8 frac, bool be) {
  auto rd16 = [&](const u8* q) { return be ? u16((q[0] << 8) | q[1]) : u16(q[0] | (q[1] << 8)); };
  const float scale = 1.f / float(1u << (frac & 31));
  switch (t) {
  case GX_U8: return p[0] * scale;
  case GX_S8: return s8(p[0]) * scale;
  case GX_U16: return rd16(p) * scale;
  case GX_S16: return s16(rd16(p)) * scale;
  default: {
    u32 w;
    std::memcpy(&w, p, 4);
    if (be) w = (w >> 24) | ((w >> 8) & 0xFF00) | ((w << 8) & 0xFF0000) | (w << 24);
    float f;
    std::memcpy(&f, &w, 4);
    return f;
  }
  }
}
static void spm_bbox_accumulate(GXVtxFmt fmt, const u8* verts, u32 count, u32 vtxSize, bool be) {
  if (!g_spmBBoxArmed || !verts || vtxSize == 0) return;
  const auto& pf = g_gxState.vtxFmts[fmt].attrs[GX_VA_POS];
  const GXAttrType pd = g_gxState.vtxDesc[GX_VA_POS];
  if (pd == GX_NONE) return;
  const u32 compSize = (pf.type == GX_F32) ? 4u : (pf.type >= GX_U16 ? 2u : 1u);
  const u32 comps = pf.cnt == GX_POS_XY ? 2u : 3u;
  const u32 pre = matrix_index_prefix_size(fmt);
  const bool hasPnIdx = g_gxState.vtxDesc[GX_VA_PNMTXIDX] == GX_DIRECT;
  const auto& arr = g_gxState.arrays[GX_VA_POS];
  const auto& P = g_gxState.xfProjection;
  const auto& V = g_gxState.xfViewport;
  for (u32 i = 0; i < count; ++i) {
    const u8* v = verts + i * vtxSize;
    const u8* pp = v + pre;
    if (pd == GX_INDEX8 || pd == GX_INDEX16) {
      const u32 idx = pd == GX_INDEX8 ? pp[0] : (be ? u32((pp[0] << 8) | pp[1]) : u32(pp[0] | (pp[1] << 8)));
      if (!arr.data || u64(idx) * arr.stride + comps * compSize > arr.size) continue;
      pp = static_cast<const u8*>(arr.data) + idx * arr.stride;
    }
    const bool cbe = (pd == GX_DIRECT) ? be : !arr.le;
    float pos[3] = {0.f, 0.f, 0.f};
    for (u32 c = 0; c < comps; ++c) pos[c] = spm_bbox_comp(pp + c * compSize, pf.type, pf.frac, cbe);
    const u32 mi = (hasPnIdx ? v[0] : g_gxState.currentPnMtx) / 3u;
    if (mi >= MaxPnMtx) continue;
    float m[12];
    std::memcpy(m, &g_gxState.pnMtx[mi].pos, sizeof(m));
    const float vx = m[0] * pos[0] + m[1] * pos[1] + m[2] * pos[2] + m[3];
    const float vy = m[4] * pos[0] + m[5] * pos[1] + m[6] * pos[2] + m[7];
    const float vz = m[8] * pos[0] + m[9] * pos[1] + m[10] * pos[2] + m[11];
    float nx, ny;
    if (g_gxState.projType == GX_PERSPECTIVE) {
      const float w = -vz;
      if (w <= 1e-6f) continue;
      nx = (P[0] * vx + P[1] * vz) / w;
      ny = (P[2] * vy + P[3] * vz) / w;
    } else {
      nx = P[0] * vx + P[1];
      ny = P[2] * vy + P[3];
    }
    nx = std::clamp(nx, -1.f, 1.f);
    ny = std::clamp(ny, -1.f, 1.f);
    const float sx = nx * V[0] + V[3] - 342.f;
    const float sy = ny * V[1] + V[4] - 342.f;
    const u16 x = u16(std::clamp(sx, 0.f, 1023.f));
    const u16 y = u16(std::clamp(sy, 0.f, 1023.f));
    auto& bb = g_gxState.boundingBox;  // left, right, top, bottom
    bb[0] = std::min(bb[0], x);
    bb[1] = std::max(bb[1], x);
    bb[2] = std::min(bb[2], y);
    bb[3] = std::max(bb[3], y);
  }
}

// SPM diagnostic: every draw's extent in the game's own NDC (raw XF projection, unclamped, so |x| > 1
// is outside the game's 16:9 view) during the dump frame. Same vertex walk as spm_bbox_accumulate.
// Extent of a draw in the game's own NDC (raw XF projection, unclamped); false when it has no position.
static bool spm_draw_ndc_extent(GXVtxFmt fmt, const u8* verts, u32 count, u32 vtxSize, bool be, float out[4]) {
  const auto& pf = g_gxState.vtxFmts[fmt].attrs[GX_VA_POS];
  const GXAttrType pd = g_gxState.vtxDesc[GX_VA_POS];
  if (!verts || vtxSize == 0 || pd == GX_NONE) return false;
  const u32 compSize = (pf.type == GX_F32) ? 4u : (pf.type >= GX_U16 ? 2u : 1u);
  const u32 comps = pf.cnt == GX_POS_XY ? 2u : 3u;
  const u32 pre = matrix_index_prefix_size(fmt);
  const bool hasPnIdx = g_gxState.vtxDesc[GX_VA_PNMTXIDX] == GX_DIRECT;
  const auto& arr = g_gxState.arrays[GX_VA_POS];
  const auto& P = g_gxState.xfProjection;
  float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f, z0 = 1e9f, z1 = -1e9f;
  float mb[6] = {1e9f, 1e9f, 1e9f, -1e9f, -1e9f, -1e9f};  // model-space bbox, logged below
  float tri[3][2] = {};
  for (u32 i = 0; i < count && i < 64; ++i) {
    const u8* v = verts + i * vtxSize;
    const u8* pp = v + pre;
    if (pd == GX_INDEX8 || pd == GX_INDEX16) {
      const u32 idx = pd == GX_INDEX8 ? pp[0] : (be ? u32((pp[0] << 8) | pp[1]) : u32(pp[0] | (pp[1] << 8)));
      if (!arr.data || u64(idx) * arr.stride + comps * compSize > arr.size) continue;
      pp = static_cast<const u8*>(arr.data) + idx * arr.stride;
    }
    const bool cbe = (pd == GX_DIRECT) ? be : !arr.le;
    float pos[3] = {0.f, 0.f, 0.f};
    for (u32 c = 0; c < comps; ++c) pos[c] = spm_bbox_comp(pp + c * compSize, pf.type, pf.frac, cbe);
    for (int c = 0; c < 3; ++c) { mb[c] = std::min(mb[c], pos[c]); mb[c + 3] = std::max(mb[c + 3], pos[c]); }
    const u32 mi = (hasPnIdx ? v[0] : g_gxState.currentPnMtx) / 3u;
    if (mi >= MaxPnMtx) continue;
    float m[12];
    std::memcpy(m, &g_gxState.pnMtx[mi].pos, sizeof(m));
    const float vx = m[0] * pos[0] + m[1] * pos[1] + m[2] * pos[2] + m[3];
    const float vy = m[4] * pos[0] + m[5] * pos[1] + m[6] * pos[2] + m[7];
    const float vz = m[8] * pos[0] + m[9] * pos[1] + m[10] * pos[2] + m[11];
    if (i == 0 && g_spmDrawDump) {
      static int mlog = 0;
      if (mlog++ < 6000)
        Log.warn("[spmmtx] pn{} [{:.3f} {:.3f} {:.3f} {:.2f} | {:.3f} {:.3f} {:.3f} {:.2f} | {:.3f} {:.3f} {:.3f} {:.2f}] frac {} type {}", mi, m[0], m[1],
                 m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], pf.frac, (int)pf.type);
    }
    float nx, ny, nz;
    if (g_gxState.projType == GX_PERSPECTIVE) {
      const float w = -vz;
      if (w <= 1e-6f) continue;
      nx = (P[0] * vx + P[1] * vz) / w;
      ny = (P[2] * vy + P[3] * vz) / w;
      nz = (P[4] * vz + P[5]) / w;
    } else {
      nx = P[0] * vx + P[1];
      ny = P[2] * vy + P[3];
      nz = P[4] * vz + P[5];
    }
    x0 = std::min(x0, nx); x1 = std::max(x1, nx); y0 = std::min(y0, ny); y1 = std::max(y1, ny);
    z0 = std::min(z0, nz); z1 = std::max(z1, nz);
    if (i < 3) { tri[i][0] = nx; tri[i][1] = ny; }
  }
  out[0] = x0; out[1] = y0; out[2] = x1; out[3] = y1; out[4] = z0; out[5] = z1; out[6] = hasPnIdx ? 1.f : 0.f;
  if (g_spmDrawDump) {
    static int blog = 0;
    // signed area of the first triangle in the game's NDC (y up): >0 = counter-clockwise
    const float area = (tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1]) - (tri[2][0] - tri[0][0]) * (tri[1][1] - tri[0][1]);
    if (blog++ < 6000)
      Log.warn("[spmmodel] {:.1f} {:.1f} {:.1f} .. {:.1f} {:.1f} {:.1f} | tri0 area {:.5f} cull {} proj y {:.4f} P {:.5f} {:.3f} {:.5f} {:.3f} {:.6f} {:.4f} vp {:.1f} {:.1f} {:.1f} {:.1f} {:.1f} {:.1f}",
               mb[0], mb[1], mb[2], mb[3], mb[4], mb[5], area, (int)g_gxState.cullMode, P[2], P[0], P[1], P[2], P[3], P[4], P[5],
               g_gxState.xfViewport[0], g_gxState.xfViewport[1], g_gxState.xfViewport[2], g_gxState.xfViewport[3], g_gxState.xfViewport[4],
               g_gxState.xfViewport[5]);
  }
  return x0 <= x1;
}

// GX coplanar ("zfreeze"): the depth plane of the last triangle of a draw made with zfreeze off, in the game's NDC
// with x scaled into the widened projection the GPU uses. Frozen draws take their depth from it (shader.cpp).
//
// The plane is read only by a draw made with zfreeze on (pipeline config, build_uniform), yet every other draw
// replaces it, so solving it per draw (three vertex transforms, ~14,000 draws a frame in a match) was mostly
// wasted, and so was capturing its inputs per draw. A draw only records where its vertices are
// (update_zfreeze_reference); when its run of draws ends (any other command, or the end of the call whose bytes
// they point into: ZFreezeRunEnd) or resolve_zfreeze_plane() is called, the recorded draws are captured and solved
// newest first, and the first one that solves is the plane: what solving each draw in order would have left, since
// a draw whose solve fails keeps the previous plane. Nothing a capture reads (the vertex bytes and position array,
// the vertex format and descriptor, the matrix index) changes within a run of draws, and nothing a solve reads (the
// position matrices, the XF projection, g_spmProjWiden) changes without resolving first (copy_xf_data, handle_xf's
// projection registers, apply_xf_projection), so capturing and solving at the run's end is exact. Compiled lists
// solve their runs newest first at once (zfreeze_reference_solved).
struct ZFreezeVertexInputs {
  u8 pos[12];  // the position components as stored: the vertex's own bytes, or its entry in the position array
  bool cbe;
  u32 mi;  // g_gxState.pnMtx index
};
struct ZFreezeCapture {
  GXCompType type;
  u8 frac;
  u32 compSize;
  u32 comps;
  ZFreezeVertexInputs v[3];
};
// A recorded draw: where its vertices are, until its run of draws ends.
struct ZFreezeDraw {
  const u8* verts;
  u32 count;
  u32 vtxSize;
  GXPrimitive prim;
  GXVtxFmt fmt;
  bool be;
};
static constexpr u32 kZFreezeMaxPending = 32;
static std::array<ZFreezeDraw, kZFreezeMaxPending> s_zFreezeDraws;

// Deferred raw snapshots: capturing vertex bytes + transform/projection avoids running float
// transforms and plane solves on the ~100% of draws where zFreeze is never enabled.
struct ZFreezeSnapshot {
  ZFreezeCapture cap;
  std::array<Mat3x4<float>, 3> posMtx;
  u8 mtxCount = 0;
  GXProjectionType projType = GX_PERSPECTIVE;
  std::array<float, 6> xfProj{};
  float widen = 1.f;
};
static constexpr u32 kZFreezeSnapshotCap = 16;
static std::array<ZFreezeSnapshot, kZFreezeSnapshotCap> s_zFreezeSnapshots;
static u32 s_zFreezeSnapshotHead = 0;
static u32 s_zFreezeSnapshotCount = 0;

// The input half of the former gx_vertex_ndc: everything it read from GX state, copied.
static bool zfreeze_capture_vertex(u32 prefix, const u8* v, bool be, const ZFreezeCapture& c, ZFreezeVertexInputs& out) {
  const GXAttrType pd = g_gxState.vtxDesc[GX_VA_POS];
  const u32 compSize = c.compSize;
  const u32 comps = c.comps;
  const u8* pp = v + prefix;
  const auto& arr = g_gxState.arrays[GX_VA_POS];
  if (pd == GX_INDEX8 || pd == GX_INDEX16) {
    const u32 idx = pd == GX_INDEX8 ? pp[0] : (be ? u32((pp[0] << 8) | pp[1]) : u32(pp[0] | (pp[1] << 8)));
    if (!arr.data || u64(idx) * arr.stride + comps * compSize > arr.size) return false;
    pp = static_cast<const u8*>(arr.data) + idx * arr.stride;
  }
  out.cbe = (pd == GX_DIRECT) ? be : !arr.le;
  // comps * compSize bytes, as fixed-size copies (a variable-length memcpy is a libc call per vertex)
  switch (comps * compSize) {
  case 12: std::memcpy(out.pos, pp, 12); break;
  case 8: std::memcpy(out.pos, pp, 8); break;
  case 6: std::memcpy(out.pos, pp, 6); break;
  case 4: std::memcpy(out.pos, pp, 4); break;
  case 3: std::memcpy(out.pos, pp, 3); break;
  default: std::memcpy(out.pos, pp, 2); break;  // two one-byte components
  }
  const u32 mi = (g_gxState.vtxDesc[GX_VA_PNMTXIDX] == GX_DIRECT ? v[0] : g_gxState.currentPnMtx) / 3u;
  if (mi >= MaxPnMtx) return false;
  out.mi = mi;
  return true;
}

static void push_zfreeze_snapshot(const ZFreezeCapture& cap) noexcept {
  auto& snap = s_zFreezeSnapshots[s_zFreezeSnapshotHead & (kZFreezeSnapshotCap - 1)];
  snap.cap = cap;
  const u32 m0 = cap.v[0].mi;
  if (m0 == cap.v[1].mi && m0 == cap.v[2].mi) {
    snap.posMtx[0] = g_gxState.pnMtx[m0].pos;
    snap.cap.v[0].mi = 0;
    snap.cap.v[1].mi = 0;
    snap.cap.v[2].mi = 0;
    snap.mtxCount = 1;
  } else {
    snap.posMtx[0] = g_gxState.pnMtx[cap.v[0].mi].pos;
    snap.posMtx[1] = g_gxState.pnMtx[cap.v[1].mi].pos;
    snap.posMtx[2] = g_gxState.pnMtx[cap.v[2].mi].pos;
    snap.cap.v[0].mi = 0;
    snap.cap.v[1].mi = 1;
    snap.cap.v[2].mi = 2;
    snap.mtxCount = 3;
  }
  snap.projType = g_gxState.projType;
  snap.xfProj = g_gxState.xfProjection;
  snap.widen = g_spmProjWiden;
  ++s_zFreezeSnapshotHead;
  if (s_zFreezeSnapshotCount < kZFreezeSnapshotCap) ++s_zFreezeSnapshotCount;
}

// The arithmetic half of the former gx_vertex_ndc, unchanged, on the captured snapshot.
static bool zfreeze_vertex_ndc(const ZFreezeSnapshot& snap, const ZFreezeVertexInputs& in, float out[3]) {
  const auto& c = snap.cap;
  const u32 compSize = c.compSize;
  const u32 comps = c.comps;
  const u8* pp = in.pos;
  float pos[3] = {0.f, 0.f, 0.f};
  for (u32 k = 0; k < comps; ++k) pos[k] = spm_bbox_comp(pp + k * compSize, c.type, c.frac, in.cbe);
  const float* m = reinterpret_cast<const float*>(&snap.posMtx[in.mi]);
  const float vx = m[0] * pos[0] + m[1] * pos[1] + m[2] * pos[2] + m[3];
  const float vy = m[4] * pos[0] + m[5] * pos[1] + m[6] * pos[2] + m[7];
  const float vz = m[8] * pos[0] + m[9] * pos[1] + m[10] * pos[2] + m[11];
  const auto& P = snap.xfProj;
  if (snap.projType == GX_PERSPECTIVE) {
    const float w = -vz;
    if (w <= 1e-6f) return false;
    out[0] = (P[0] * vx + P[1] * vz) / w;
    out[1] = (P[2] * vy + P[3] * vz) / w;
    out[2] = (P[4] * vz + P[5]) / w;
  } else {
    out[0] = P[0] * vx + P[1];
    out[1] = P[2] * vy + P[3];
    out[2] = P[4] * vz + P[5];
  }
  out[0] *= snap.widen;
  return true;
}

// The former tail of update_zfreeze_reference: false where it returned without touching the plane.
static bool zfreeze_solve(const ZFreezeSnapshot& snap) {
  float a[3], b[3], c[3];
  if (!zfreeze_vertex_ndc(snap, snap.cap.v[0], a) || !zfreeze_vertex_ndc(snap, snap.cap.v[1], b) ||
      !zfreeze_vertex_ndc(snap, snap.cap.v[2], c))
    return false;
  const float det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
  if (std::fabs(det) < 1e-12f) return false;  // edge-on triangle: keep the previous plane
  const float A = ((b[2] - a[2]) * (c[1] - a[1]) - (c[2] - a[2]) * (b[1] - a[1])) / det;
  const float B = ((b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2])) / det;
  g_gxState.zFreezePlane = {A, B, a[2] - A * a[0] - B * a[1], 1.f};
  return true;
}

// The draw's last triangle (false: none, as for lines and points, which never set the reference).
static bool zfreeze_last_triangle(GXPrimitive prim, u32 count, u32& i0, u32& i1, u32& i2) {
  switch (prim) {
  case GX_TRIANGLES: {
    const u32 n = count - count % 3;
    if (n < 3) return false;
    i0 = n - 3; i1 = n - 2; i2 = n - 1;
  } return true;
  case GX_TRIANGLESTRIP:
    if (count < 3) return false;
    i0 = count - 3; i1 = count - 2; i2 = count - 1;
    return true;
  case GX_TRIANGLEFAN:
    if (count < 3) return false;
    i0 = 0; i1 = count - 2; i2 = count - 1;
    return true;
  case GX_QUADS: {
    const u32 n = count - count % 4;
    if (n < 4) return false;
    i0 = n - 4; i1 = n - 2; i2 = n - 1;
  } return true;
  default:
    return false;
  }
}

// The capture of one triangle's inputs: false where the eager solve would have stopped (the plane stays as it was).
static bool zfreeze_capture_triangle(ZFreezeCapture& cap, GXVtxFmt fmt, const u8* verts, u32 vtxSize, bool be, u32 i0,
                                     u32 i1, u32 i2) {
  const auto& pf = g_gxState.vtxFmts[fmt].attrs[GX_VA_POS];
  cap.type = pf.type;
  cap.frac = pf.frac;
  cap.compSize = (pf.type == GX_F32) ? 4u : (pf.type >= GX_U16 ? 2u : 1u);
  cap.comps = pf.cnt == GX_POS_XY ? 2u : 3u;
  const u32 prefix = matrix_index_prefix_size(fmt);
  return zfreeze_capture_vertex(prefix, verts + i0 * vtxSize, be, cap, cap.v[0]) &&
         zfreeze_capture_vertex(prefix, verts + i1 * vtxSize, be, cap, cap.v[1]) &&
         zfreeze_capture_vertex(prefix, verts + i2 * vtxSize, be, cap, cap.v[2]);
}

// The capture of a recorded draw: false where the plane is left as it was.
static bool capture_zfreeze_draw(const ZFreezeDraw& draw, ZFreezeCapture& cap) {
  u32 i0, i1, i2;  // the draw's last triangle
  if (!zfreeze_last_triangle(draw.prim, draw.count, i0, i1, i2)) return false;
  if (!draw.verts) return false;
  if (g_gxState.vtxDesc[GX_VA_POS] == GX_NONE) return false;
  return zfreeze_capture_triangle(cap, draw.fmt, draw.verts, draw.vtxSize, draw.be, i0, i1, i2);
}

// Snapshot the newest valid draw(s) from the pending run without running any float plane solves.
static void flush_zfreeze_draws() noexcept {
  u32 captured = 0;
  ZFreezeCapture caps[2];
  while (s_zFreezeDrawCount != 0 && captured < 2u) {
    if (capture_zfreeze_draw(s_zFreezeDraws[--s_zFreezeDrawCount], caps[captured])) {
      ++captured;
    }
  }
  s_zFreezeDrawCount = 0;
  // Push oldest-to-newest so resolve_zfreeze_plane() tries the newest first.
  for (u32 k = captured; k-- > 0;) {
    push_zfreeze_snapshot(caps[k]);
  }
}

static inline void flush_zfreeze_draws_if_pending() noexcept {
  if (s_zFreezeDrawCount != 0) UNLIKELY {
    flush_zfreeze_draws();
  }
}

// A draw made with zfreeze off: recorded, and captured only if no later draw of its run replaces it.
static void update_zfreeze_reference(GXPrimitive prim, GXVtxFmt fmt, const u8* verts, u32 count, u32 vtxSize, bool be) {
  if (s_zFreezeDrawCount == kZFreezeMaxPending) flush_zfreeze_draws();
  s_zFreezeDraws[s_zFreezeDrawCount++] = {verts, count, vtxSize, prim, fmt, be};
}

// Capture a compiled strip's last triangle into the deferred snapshot ring without solving.
static bool zfreeze_reference_captured(GXPrimitive prim, GXVtxFmt fmt, const u8* verts, u32 count, u32 vtxSize,
                                       bool be) {
  u32 i0, i1, i2;
  if (!zfreeze_last_triangle(prim, count, i0, i1, i2) || !verts || g_gxState.vtxDesc[GX_VA_POS] == GX_NONE)
    return false;
  ZFreezeCapture cap;
  if (!zfreeze_capture_triangle(cap, fmt, verts, vtxSize, be, i0, i1, i2)) return false;
  push_zfreeze_snapshot(cap);
  s_zFreezeDrawCount = 0;
  return true;
}

static void spm_log_draw_extent(u8 prim, GXVtxFmt fmt, const u8* verts, u32 count, u32 vtxSize, bool be) {
  static int logged = 0;
  float e[7];
  if (logged++ > 6000 || !spm_draw_ndc_extent(fmt, verts, count, vtxSize, be, e)) return;
  const float x0 = e[0], y0 = e[1], x1 = e[2], y1 = e[3];
  const std::string depth = fmt::format(" z {:.4f} {:.4f} pn {} cur {}", e[4], e[5], (int)e[6], g_gxState.currentPnMtx);
  const auto& to = g_gxState.loadedTextures[0];
  std::string tev;
  for (u32 i = 0; i < g_gxState.numTevStages && i < 4; ++i) {
    const auto& st = g_gxState.tevStages[i];
    tev += fmt::format(" st{} c {} {} {} {} op {} out {} a {} {} {} {} map {} chan {} k {}", i, (int)st.colorPass.a, (int)st.colorPass.b,
                       (int)st.colorPass.c, (int)st.colorPass.d, (int)st.colorOp.op, (int)st.colorOp.outReg, (int)st.alphaPass.a,
                       (int)st.alphaPass.b, (int)st.alphaPass.c, (int)st.alphaPass.d, (int)st.texMapId, (int)st.channelId, (int)st.kcSel);
  }
  const auto& cc = g_gxState.colorChannelConfig[0];
  {
    const auto& tg = g_gxState.tcgs[0];
    Log.warn("[spmtcg] tg {} type {} src {} mtx {} norm {} post {} | indStages {} ind0 map {} coord {}", g_gxState.numTexGens, (int)tg.type,
             (int)tg.src, (int)tg.mtx, tg.normalize, (int)tg.postMtx, g_gxState.numIndStages, (int)g_gxState.indStages[0].texMapId,
             (int)g_gxState.indStages[0].texCoordId);
  }
  if (g_gxState.tevStages[0].colorPass.d == GX_CC_RASC && g_gxState.tevStages[0].texMapId == GX_TEXMAP_NULL &&
      (g_gxState.vtxDesc[GX_VA_CLR0] == GX_INDEX8 || g_gxState.vtxDesc[GX_VA_CLR0] == GX_INDEX16)) {
    // untextured, vertex-coloured draw: the first vertex's colour as the game stored it
    u32 off = 0;
    bool indexedOnly = true;
    for (int a = GX_VA_PNMTXIDX; a < GX_VA_CLR0; ++a) {
      const GXAttrType t = g_gxState.vtxDesc[a];
      if (t == GX_INDEX8) off += 1;
      else if (t == GX_INDEX16) off += 2;
      else if (t == GX_DIRECT) { if (a < GX_VA_POS) off += 1; else indexedOnly = false; }
    }
    const auto& ca = g_gxState.arrays[GX_VA_CLR0];
    if (indexedOnly && ca.data != nullptr && off + 2 <= vtxSize) {
      const u8* ip = verts + off;
      const u32 idx = g_gxState.vtxDesc[GX_VA_CLR0] == GX_INDEX8 ? ip[0] : (be ? u32((ip[0] << 8) | ip[1]) : u32(ip[0] | (ip[1] << 8)));
      const u8* cp = static_cast<const u8*>(ca.data) + idx * ca.stride;
      float k[4], c0[4], mat[4];
      std::memcpy(k, &g_gxState.kcolors[0], sizeof(k));
      std::memcpy(c0, &g_gxState.colorRegs[1], sizeof(c0));
      std::memcpy(mat, &g_gxState.colorChannelState[0].matColor, sizeof(mat));
      u32 white = 0, entries = std::min<u32>(ca.stride ? ca.size / ca.stride : 0, 4000);
      for (u32 e = 0; e < entries; ++e) {
        const u8* q = static_cast<const u8*>(ca.data) + e * ca.stride;
        white += q[0] == 0xff && q[1] == 0xff && q[2] == 0xff;
      }
      if (cp[0] == 0xff && cp[1] == 0xff && cp[2] == 0xff) {  // white: show the table head and the raw vertices
        static int rawLogged = 0;
        if (rawLogged++ < 6) {
          std::string tbl, raw;
          for (u32 e = 0; e < 8 && (e + 1) * ca.stride <= ca.size + 24; ++e) {
            const u8* q = static_cast<const u8*>(ca.data) + e * ca.stride;
            tbl += fmt::format("{:02x}{:02x}{:02x}{:02x} ", q[0], q[1], q[2], q[3]);
          }
          for (u32 b = 0; b < vtxSize * std::min<u32>(count, 4); ++b) raw += fmt::format("{:02x}{}", verts[b], (b + 1) % vtxSize == 0 ? " | " : " ");
          Log.warn("[spmraw] desc p{} n{} c{} t{} vsz {} off {} table[0..7] {} verts {}", (int)g_gxState.vtxDesc[GX_VA_POS],
                   (int)g_gxState.vtxDesc[GX_VA_NRM], (int)g_gxState.vtxDesc[GX_VA_CLR0], (int)g_gxState.vtxDesc[GX_VA_TEX0], vtxSize,
                   off, tbl, raw);
        }
      }
      Log.warn("[spmclr] clr0 idx {} stride {} le {} bytes {:02x} {:02x} {:02x} {:02x} | arr {} size {} white {}/{} pos {} | k0 {:.2f},{:.2f},{:.2f},{:.2f} c0 {:.2f},{:.2f},{:.2f},{:.2f} mat {:.2f},{:.2f},{:.2f},{:.2f}",
               idx, ca.stride, ca.le, cp[0], cp[1], cp[2], cp[3], ca.data, ca.size, white, entries, g_gxState.arrays[GX_VA_POS].data,
               k[0], k[1], k[2], k[3], c0[0], c0[1], c0[2], c0[3], mat[0], mat[1], mat[2], mat[3]);
    }
  }
  Log.warn("[spmext] draw {} prim {:#x} fmt {} n {} ndc {:.3f} {:.3f} .. {:.3f} {:.3f}{} proj {} tex {}x{} f{} blend {} src {} dst {} zc {} tev {}{} chan0 mat {} amb {} lit {} clr0 desc {} type {} ac {} {} {} {}",
           s_drawDiagnosticIndex, prim, (int)fmt, count, x0, y0, x1, y1, depth, (int)g_gxState.projType, to.width(), to.height(), to.format(),
           (int)g_gxState.blendMode, (int)g_gxState.blendFacSrc, (int)g_gxState.blendFacDst, g_gxState.depthCompare,
           g_gxState.numTevStages, tev, (int)cc.matSrc, (int)cc.ambSrc, cc.lightingEnabled, (int)g_gxState.vtxDesc[GX_VA_CLR0],
           (int)g_gxState.vtxFmts[fmt].attrs[GX_VA_CLR0].type, (int)g_gxState.alphaCompare.comp0, g_gxState.alphaCompare.ref0,
           (int)g_gxState.alphaCompare.comp1, g_gxState.alphaCompare.ref1);
}

static inline u32 indexed_attr_elem_size(GXAttr attr, const VtxAttrFmt& attrFmt) noexcept {
  const u32 count =
      (attr == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3) ? 3u : static_cast<u32>(comp_cnt_count(attr, attrFmt.cnt));
  return static_cast<u32>(comp_type_size(attr, attrFmt.type)) * count;
}

struct StagedArray {
  gfx::Range range;
  u32 size = 0;
  u32 epoch = 0;
  u32 highWater = 0;
};
static absl::flat_hash_map<const void*, StagedArray> s_stagedArrays;

static inline u32 array_upload_size(const AttrArray& array) noexcept {
  return array.guestSized ? array.uploadedSize : array.size;
}

// Resolve an already-staged upload for `array` in the current epoch (updating both cachedRange and
// uploadedSize so later strips with higher indices don't spuriously miss and break draw merging),
// or return the upload byte count needed if it must be pushed into staging.
static u32 resolve_or_demand_staged_array(AttrArray& array) noexcept {
  if (array.cachedRange.size > 0) return 0u;
  const u32 minNeed = array_upload_size(array);
  if (array.data == nullptr || minNeed == 0) return 0u;
  if (const auto it = s_stagedArrays.find(array.data); it != s_stagedArrays.end()) {
    if (it->second.epoch == g_arrayUploadEpoch && it->second.size >= minNeed) {
      array.cachedRange = it->second.range;
      if (array.guestSized && it->second.size > array.uploadedSize) {
        array.uploadedSize = it->second.size;
      }
      return 0u;
    }
    if (array.guestSized && it->second.highWater > minNeed) {
      return std::min<u32>(array.size, it->second.highWater);
    }
  }
  return minNeed;
}

static void scan_guest_indexed_array_bounds(GXVtxFmt fmt, const u8* vertices, u32 vtxCount, u32 vtxSize,
                                            bool bigEndian) noexcept {
  if (vertices == nullptr || vtxCount == 0 || vtxSize == 0) return;
  u16 guestMask = 0;
  for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
    const auto t = g_gxState.vtxDesc[i];
    if ((t == GX_INDEX8 || t == GX_INDEX16) && g_gxState.arrays[i].guestSized) {
      guestMask |= static_cast<u16>(1u << (i - GX_VA_POS));
    }
  }
  if (guestMask == 0) return;

  struct ActiveAttr {
    u8 attr;
    u8 offset;
    u8 indexCount;
    bool is16;
  };
  ActiveAttr active[MaxIndexAttr];
  u32 activeCount = 0;
  u32 off = 0;
  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto attr = static_cast<GXAttr>(i);
    const auto& af = vtxFmt.attrs[i];
    const auto t = g_gxState.vtxDesc[i];
    u32 sz = 0;
    switch (t) {
    case GX_NONE:
      break;
    case GX_DIRECT:
      sz = static_cast<u32>(comp_type_size(attr, af.type)) * comp_cnt_count(attr, af.cnt);
      break;
    case GX_INDEX8:
    case GX_INDEX16: {
      const bool is16 = (t == GX_INDEX16);
      const u8 idxCnt = (attr == GX_VA_NRM && af.cnt == GX_NRM_NBT3) ? 3 : 1;
      sz = idxCnt * (is16 ? 2u : 1u);
      if (i >= GX_VA_POS && (guestMask & (1u << (i - GX_VA_POS))) != 0) {
        active[activeCount++] = {static_cast<u8>(i), static_cast<u8>(off), idxCnt, is16};
      }
      break;
    }
    }
    off += sz;
  }
  if (activeCount == 0) return;

  u16 maxIdx[MaxIndexAttr]{};
  for (u32 v = 0; v < vtxCount; ++v) {
    const u8* vp = vertices + static_cast<size_t>(v) * vtxSize;
    for (u32 k = 0; k < activeCount; ++k) {
      const u8* p = vp + active[k].offset;
      for (u8 c = 0; c < active[k].indexCount; ++c) {
        u16 idx;
        if (active[k].is16) {
          idx = read_u16(p + c * 2, bigEndian);
        } else {
          idx = p[c];
        }
        if (idx > maxIdx[k]) maxIdx[k] = idx;
      }
    }
  }
  for (u32 k = 0; k < activeCount; ++k) {
    const int i = active[k].attr;
    auto& array = g_gxState.arrays[i];
    if (array.data == nullptr) continue;
    const u32 elemBytes = indexed_attr_elem_size(static_cast<GXAttr>(i), vtxFmt.attrs[i]);
    const u64 need = static_cast<u64>(maxIdx[k]) * array.stride + std::max<u32>(array.stride, elemBytes);
    const u32 uploadBytes = static_cast<u32>(std::min<u64>(need, array.size));
    if (uploadBytes > array.uploadedSize) {
      array.uploadedSize = uploadBytes;
      array.cachedRange = {};
      g_gxState.stateDirty = true;
    }
  }
}

static bool admit_draw(GXPrimitive prim, GXVtxFmt fmt, u16 count, uint32_t vertexBytes, bool merged = false,
                       const CachedIndexTemplate* knownTemplate = nullptr) {
  const auto& indexTemplate = knownTemplate != nullptr ? *knownTemplate : cached_index_template(prim, count);
  gfx::StagingSizes demand{vertexBytes, 0, indexTemplate.indices.size() * sizeof(u16), 0};
  if (merged) return gfx::staging_has_space(demand);
  const auto& info = resolve_pipeline_state(prim, fmt).shaderInfo;
  demand[1] = gfx::staging_uniform_bytes(info.uniformSize);
  if (frame_interpolation_identity_needed() && frame_interpolation_replay_safe())
    demand[1] *= 1 + MaxStagedSamples;
  for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
    if (g_gxState.vtxDesc[i] == GX_INDEX8 || g_gxState.vtxDesc[i] == GX_INDEX16) {
      const u32 uploadSize = resolve_or_demand_staged_array(g_gxState.arrays[i]);
      if (uploadSize > 0) demand[3] += gfx::staging_storage_bytes(uploadSize);
    }
  }
  return gfx::staging_has_space(demand);
}

bool submit_raw_draw(GXPrimitive prim, GXVtxFmt fmt, const uint8_t* vertices, uint16_t vtxCount,
                     uint32_t vertexBytes) {
  ZoneScoped;
  if (vertices == nullptr || vtxCount == 0 || vertexBytes == 0) {
    return false;
  }

  if (__gx->dirtyState != 0) UNLIKELY {
    __GXSetDirtyState();
  }

  // Raw bridge draws consume live decoded GX state that is also maintained by the HLE producer.
  drain();
  // With the GX thread on, decoded state is its: the draw goes into its queue, after everything before it.
  if (worker::producer()) {
    worker::submit_raw_draw(static_cast<uint8_t>(prim), static_cast<uint8_t>(fmt), vertices, vtxCount, vertexBytes);
    return true;
  }
  return submit_raw_draw_decoded(prim, fmt, vertices, vtxCount, vertexBytes);
}

bool submit_raw_draw_decoded(GXPrimitive prim, GXVtxFmt fmt, const uint8_t* vertices, uint16_t vtxCount,
                             uint32_t vertexBytes) {
  if (worker::enabled() && !worker::on_gx_thread()) UNLIKELY {
    note_decode_off_gx_thread("raw draw");
  }
  ProcessTimer timer;
  ++t_pendingDraws;  // flushed into g_statDraws by ~ProcessTimer
  const ZFreezeRunEnd zfreezeRunEnd;  // the recorded draw points into `vertices`, which outlives only this call

  u32 vtxSize;
  if (g_gxState.lastVtxFmt == fmt) LIKELY {
    vtxSize = g_gxState.lastVtxSize;
  } else UNLIKELY {
    vtxSize = calculate_last_vtx_size(fmt);
  }

  const u32 expectedVertexBytes = static_cast<u32>(vtxCount) * vtxSize;
  if (expectedVertexBytes == 0 || expectedVertexBytes != vertexBytes) {
    static uint32_t rawVertexSizeMismatchCount = 0;
    if (rawVertexSizeMismatchCount++ < 64) {
      Log.warn("raw draw vertex-size mismatch prim={} fmt={} count={} cached_stride={} expected={} supplied={}",
               static_cast<uint32_t>(prim), static_cast<uint32_t>(fmt), vtxCount, vtxSize,
               expectedVertexBytes, vertexBytes);
    }
    return false;
  }

  ++s_drawDiagnosticIndex;
  spm_dump_draw("raw", static_cast<u8>(prim | fmt), fmt, vtxCount, vtxSize, vertices, false);
  if (g_spmBBoxArmed) spm_bbox_accumulate(fmt, vertices, vtxCount, vtxSize, true);  // the flag test it starts with
  if (!has_complete_primitive(prim, vtxCount)) return true;
  if (!g_gxState.zFreeze) update_zfreeze_reference(prim, fmt, vertices, vtxCount, vtxSize, true);

  // This entry point bypasses process(), so it owns the renderer lock itself (unless the GX thread's batch holds it).
  std::unique_lock gpuLock(aurora::renderer_gpu_mutex(), std::defer_lock);
  if (!worker::holds_batch_lock()) gpuLock.lock();
  if (!admit_draw(prim, fmt, vtxCount, vertexBytes)) {
    const bool held = gpuLock.owns_lock();
    if (held) gpuLock.unlock();
    gfx::split_staging_batch();
    if (held) gpuLock.lock();
    if (!admit_draw(prim, fmt, vtxCount, vertexBytes))
      throw gfx::StagingCapacityError("Raw draw does not fit after capacity submission");
  }
  const gfx::Range vertRange = gfx::push_verts(vertices, vertexBytes);
  const bool interpolationIdentityActive = frame_interpolation_identity_needed();
  const PnMtxUsage matrixUsage = interpolationIdentityActive
                                     ? pn_mtx_usage(vertices, vtxCount, vtxSize)
                                     : PnMtxUsage{};
  handle_draw_unmerged(prim, fmt, vtxCount, vertRange,
                       matrixUsage.mask, matrixUsage.topologySignature,
                       interpolationIdentityActive ? draw_geometry_signature(fmt, vertices, vtxCount, vtxSize) : 0,
                       interpolationIdentityActive);
  return true;
}

// The draw dump (AURORA_DRAW_DUMP, below): the frame the request was decoded in, UINT32_MAX when none is armed. Every
// draw asks draw_dump_active(), so its test of this is inline and only an armed dump takes the call.
static u32 s_drawDumpArmFrame = UINT32_MAX;
// AURORA_DRAW_HASH=<file> (diagnostic): every draw's dump line (below) of every frame is hashed instead of written, and
// <file> gets one line per frame: the frame, its draw count, the hash of its lines in order and their sum. Two runs of
// one replay compare frame by frame what reached the renderer, at a fraction of a full dump's size.
static FILE* const s_drawHashFile = [] {
  const char* v = std::getenv("AURORA_DRAW_HASH");
  return v != nullptr && v[0] != '\0' ? std::fopen(v, "w") : nullptr;
}();
static bool draw_dump_active_armed() noexcept;
static inline bool draw_dump_active() noexcept {
  return (s_drawDumpArmFrame != UINT32_MAX && draw_dump_active_armed()) || s_drawHashFile != nullptr;
}
static void dump_draw(char kind, GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, const gfx::Range& vertRange,
                      const CachedPipelineState* pipelineState, const BindGroupRanges* ranges,
                      const gfx::Range* uniformRange);

static bool handle_draw(u8 cmd, const u8* data, u32& pos, u32 size, bool bigEndian) {
  ZoneScoped;
#if defined(__SWITCH__)
  struct AuroraDrawSpan {
    uint64_t t0 = AuroraHzTicks();
    ~AuroraDrawSpan() { AURORA_HZ_SPAN(kAuroraHzDrawTicks, t0); }
  } auroraDrawSpan;
#endif
  ++t_pendingDraws;  // flushed into g_statDraws by ~ProcessTimer
  GXVtxFmt fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
  GXPrimitive prim = primitive_from_draw_cmd(cmd);

  if (pos + 2 > size) {
    return false;
  }
  u16 vtxCount = read_u16(data + pos, bigEndian);
  pos += 2;

  u32 vtxSize;
  if (g_gxState.lastVtxFmt == fmt) LIKELY {
    vtxSize = g_gxState.lastVtxSize;
  } else UNLIKELY {
    vtxSize = calculate_last_vtx_size(fmt);
  }

  u32 totalVtxBytes = vtxCount * vtxSize;
  if (pos + totalVtxBytes > size) UNLIKELY {
    handle_draw_overrun(cmd, vtxCount, vtxSize, totalVtxBytes, data, pos, size);
    return false;
  }


  ++s_drawDiagnosticIndex;
  spm_dump_draw("fifo", cmd, fmt, vtxCount, vtxSize, data + pos, bigEndian);
  if (g_spmBBoxArmed) spm_bbox_accumulate(fmt, data + pos, vtxCount, vtxSize, bigEndian);  // the flag test it starts with
  if (!has_complete_primitive(prim, vtxCount)) {
    pos += totalVtxBytes;
    return true;
  }
  scan_guest_indexed_array_bounds(fmt, data + pos, vtxCount, vtxSize, bigEndian);
  if (!g_gxState.zFreeze) update_zfreeze_reference(prim, fmt, data + pos, vtxCount, vtxSize, bigEndian);
  // SPM: with the view widened past 16:9, a quad covering the game's whole 16:9 view (backdrop colour,
  // sky, fade curtains) is drawn unwidened so it covers the whole screen instead of leaving the
  // margins black; the camera widening still applies to everything else.
  bool fullScreenQuad = false;
  if (g_spmProjWiden != 1.f && prim == GX_QUADS && vtxCount == 4) {
    float e[7];
    // Only quads that match the view sideways (fills, curtains, cards); bigger ones (close-up sprites) keep the widening.
    fullScreenQuad = spm_draw_ndc_extent(fmt, data + pos, vtxCount, vtxSize, bigEndian, e) && e[0] <= -0.99f &&
                     e[1] <= -0.99f && e[2] >= 0.99f && e[3] >= 0.99f && e[0] >= -1.05f && e[2] <= 1.05f;
    if (fullScreenQuad) g_gxState.stateDirty = true;  // its projection differs from its neighbours': never merge
  }

  DrawData* mergeTarget = nullptr;
  // NSMBW debugging: NSMBW_NO_MERGE turns draw merging off.
  static const int noMergeMode = [] {
    const char* v = std::getenv("NSMBW_NO_MERGE");
    return v == nullptr ? 0 : std::atoi(v);
  }();
  // 1: never merge; 2: not while drawing into the EFB below line 456 (light textures, tile frames);
  // 3: only there.
  const bool scratch =
      noMergeMode >= 2 && g_gxState.xfViewport[4] - 342.0f + g_gxState.xfViewport[1] > 455.0f;
  const bool noMerge = noMergeMode == 1 || (noMergeMode == 2 && scratch) || (noMergeMode == 3 && !scratch);
  // Decide admission before allocating anything. The merged path needs only
  // vertices and indices; it must not resolve pipelines or upload arrays.
  // Try to merge with previous draw call
  if (!g_gxState.stateDirty && !noMerge) LIKELY {
    auto* lastDraw = gfx::get_last_draw_command<DrawData>();
    // Expanded lines/points have different vertex interpretation even with one instance.
    // Triangle-list output has no restart index; index 65535 is usable.
    // Overflow would address earlier vertices instead of the appended geometry.
    if (lastDraw != nullptr && prim != GX_LINES && prim != GX_LINESTRIP && prim != GX_POINTS &&
        !lastDraw->expandedPrimitive && lastDraw->instanceCount == 1 &&
        uint64_t(lastDraw->vtxCount) +
            vtxCount <= 65536u) LIKELY {
      mergeTarget = lastDraw;
    }
  }
  if (MergeSuspectsOn()) {
    if (mergeTarget != nullptr && !g_mergeSuspects.empty()) {
      static absl::flat_hash_set<u32> logged;
      for (const u32 code : g_mergeSuspects) {
        if (logged.size() < 200 && logged.insert(code).second) {
          static const char* const kKinds[] = {"BP", "CP", "XF"};
          std::fprintf(stderr, "[mergesuspect] %s 0x%X changed without dirtying, then a draw merged\n",
                       kKinds[code >> 16], code & 0xFFFF);
        }
      }
    }
    g_mergeSuspects.clear();
  }
  // A merged draw looks its index template up once, for admission and for the indices it appends (nothing between
  // the two touches the template cache).
  const CachedIndexTemplate* mergeTemplate = mergeTarget != nullptr ? &cached_index_template(prim, vtxCount) : nullptr;
  if (!admit_draw(prim, fmt, vtxCount, totalVtxBytes, mergeTarget != nullptr, mergeTemplate))
    throw gfx::StagingBatchFull{};
  const uint8_t* vertices = data + pos;
  gfx::Range vertRange = gfx::push_verts(vertices, totalVtxBytes);
  pos += totalVtxBytes;
  if (auto* lastDraw = mergeTarget) {
      const auto& indexTemplate = *mergeTemplate;
      const u32 numIndices = indexTemplate.indexCount;
      // offset_index_template + push_indices, written straight into the index staging.
      const gfx::Range idxRange = gfx::push_offset_indices(indexTemplate.indices.data(), indexTemplate.indices.size(),
                                                           static_cast<u16>(lastDraw->vtxCount));
      CHECK(lastDraw->vertRange.offset + lastDraw->vertRange.size == vertRange.offset,
            "Non-consecutive vertex ranges ({} < {})", lastDraw->vertRange.offset + lastDraw->vertRange.size,
            vertRange.offset);
      CHECK(lastDraw->idxRange.offset + lastDraw->idxRange.size == idxRange.offset,
            "Non-consecutive index ranges ({} < {})", lastDraw->idxRange.offset + lastDraw->idxRange.size,
            idxRange.offset);
      lastDraw->vertRange.size += vertRange.size;
      lastDraw->idxRange.size += idxRange.size;
      lastDraw->vtxCount += vtxCount;
      lastDraw->indexCount += numIndices;
      if (draw_dump_active()) UNLIKELY {
        dump_draw('M', prim, fmt, vtxCount, vertRange, nullptr, nullptr, nullptr);
      }
      ++gfx::g_mergedDrawCallCount;
      AURORA_HZ_ADD(kAuroraHzMergedDraws, 1);
      // This primitive now renders through the draw we merged into, so its palette slots belong to that draw's interpolation snapshot as well.
      if (s_lastDrawRecordedInterpolation) UNLIKELY {
        extend_interpolation_draw(pn_mtx_mask(vertices, vtxCount, vtxSize));
      }
      return true;
  }

  const bool interpolationIdentityActive = frame_interpolation_identity_needed();
  const PnMtxUsage matrixUsage = interpolationIdentityActive
                                     ? pn_mtx_usage(vertices, vtxCount, vtxSize)
                                     : PnMtxUsage{};
  const Mat4x4<float> widenedProj = g_gxState.proj;
  if (fullScreenQuad) {
    const auto& raw = g_gxState.xfProjection;
    g_gxState.proj.m0[0] = raw[0];
    (g_gxState.projType == GX_ORTHOGRAPHIC ? g_gxState.proj.m0[3] : g_gxState.proj.m0[2]) = raw[1];
  }
  handle_draw_unmerged(prim, fmt, vtxCount, vertRange,
                       matrixUsage.mask, matrixUsage.topologySignature,
                       interpolationIdentityActive ? draw_geometry_signature(fmt, vertices, vtxCount, vtxSize) : 0,
                       interpolationIdentityActive);
  if (fullScreenQuad) {
    g_gxState.proj = widenedProj;
    g_gxState.stateDirty = true;
  }
  return true;
}

// AURORA_DRAW_DUMP=<dir> (diagnostic): aurora_request_draw_dump(name) writes every draw of the next whole frame the
// decoder starts to <dir>/<name>, one line per draw: what it draws (primitive, format, vertex count, vertex bytes), how
// (pipeline config, uniform bytes without their staging offsets, the staged indexed arrays' bytes, viewport and
// scissor) and with which textures (the source texture's and palette's bytes, size and format; the bound GPU
// texture's size, format and the bytes it was created from). Two runs dumped at the same point compare draw by draw
// wherever their decoding ran. The request goes through the GX thread's queue, so both modes arm at the same command.
// AURORA_DRAW_DUMP_FRAMES=<k> (default 1): the next k frames, each to its own file, <name> for the first and
// <name>.<i> for the i-th after it (runs whose clocks differ by a frame or two still share frames to compare).
namespace {
FILE* s_drawDumpFile = nullptr;
// s_drawDumpArmFrame (above draw_dump_active): the frame the request was decoded in: the ones after it are dumped
u32 s_drawDumpFileFrame = UINT32_MAX; // the frame s_drawDumpFile holds
u32 s_drawDumpIndex = 0;
std::string s_drawDumpName;
} // namespace

// draw_dump_active() with a dump armed (s_drawDumpArmFrame set).
static bool draw_dump_active_armed() noexcept {
  const u32 frame = gfx::current_frame();
  if (frame == s_drawDumpArmFrame) {
    return false;
  }
  static const u32 frames = [] {
    const char* v = std::getenv("AURORA_DRAW_DUMP_FRAMES");
    const long n = v != nullptr ? std::atol(v) : 1;
    return static_cast<u32>(n < 1 ? 1 : n);
  }();
  if (s_drawDumpFile != nullptr && s_drawDumpFileFrame != frame) {
    std::fclose(s_drawDumpFile);
    s_drawDumpFile = nullptr;
  }
  const u32 offset = frame - s_drawDumpArmFrame - 1;
  if (offset < frames) {
    if (s_drawDumpFile == nullptr) {
      const char* dir = std::getenv("AURORA_DRAW_DUMP");
      std::string path = std::string(dir != nullptr && dir[0] != '\0' ? dir : ".") + "/" + s_drawDumpName;
      if (offset != 0) path += "." + std::to_string(offset);
      s_drawDumpFile = std::fopen(path.c_str(), "w");
      s_drawDumpFileFrame = frame;
      s_drawDumpIndex = 0;
      if (s_drawDumpFile == nullptr) {
        s_drawDumpArmFrame = UINT32_MAX;
        return false;
      }
    }
    return true;
  }
  s_drawDumpArmFrame = UINT32_MAX;
  return false;
}

static u64 dump_digest(const void* data, size_t size) noexcept {
  return data != nullptr && size != 0 ? static_cast<u64>(xxh3_hash_s(data, size)) : 0;
}

// One line of the draw dump (only while draw_dump_active()). A merged draw (kind 'M') adds vertices to the previous
// line's draw: only its own shape and vertex bytes are written.
static void dump_draw(char kind, GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, const gfx::Range& vertRange,
                      const CachedPipelineState* pipelineState, const BindGroupRanges* ranges,
                      const gfx::Range* uniformRange) {
  char line[4096];
  int n = std::snprintf(line, sizeof(line), "%u %c p%02x f%u n%u v%016llx", s_drawDumpIndex++, kind,
                        static_cast<u32>(prim), static_cast<u32>(fmt), vtxCount,
                        static_cast<unsigned long long>(dump_digest(gfx::staged_bytes(0, vertRange), vertRange.size)));
  const auto append = [&](const char* format, auto... args) {
    if (n >= 0 && n < static_cast<int>(sizeof(line))) {
      n += std::snprintf(line + n, sizeof(line) - n, format, args...);
    }
  };
  if (pipelineState != nullptr) {
    // Uniforms: bytes 0-3 are the draw's vertex offset and 32.. its arrays' offsets in this frame's staging.
    u64 uniformDigest = 0;
    if (const u8* u = uniformRange != nullptr ? gfx::staged_bytes(1, *uniformRange) : nullptr) {
      const size_t skipEnd = 32 + 4 * MaxIndexAttr;
      uniformDigest = dump_digest(u + 4, 28);
      if (uniformRange->size > skipEnd) {
        uniformDigest = hash_combine(uniformDigest, dump_digest(u + skipEnd, uniformRange->size - skipEnd));
      }
    }
    const auto& vp = g_gxState.renderViewport;
    const auto& sc = g_gxState.renderScissor;
    append(" P%016llx U%016llx vp%.2f,%.2f,%.2f,%.2f,%.4f,%.4f sc%d,%d,%d,%d",
           static_cast<unsigned long long>(pipelineState->configHash), static_cast<unsigned long long>(uniformDigest),
           vp.left, vp.top, vp.width, vp.height, vp.znear, vp.zfar, sc.x, sc.y, sc.width, sc.height);
    if (g_gxState.zFreeze) {
      // A coplanar draw: its depth comes from the zfreeze reference plane (in its uniforms, so in U too).
      const auto& p = g_gxState.zFreezePlane;
      append(" zf%.6g,%.6g,%.6g,%.0f", p.x(), p.y(), p.z(), p.w());
    }
    for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
      if (ranges != nullptr && (g_gxState.vtxDesc[i] == GX_INDEX8 || g_gxState.vtxDesc[i] == GX_INDEX16)) {
        const auto& range = ranges->vaRanges[i - GX_VA_POS];
        append(" a%d:%016llx", i, static_cast<unsigned long long>(dump_digest(gfx::staged_bytes(3, range), range.size)));
      }
    }
    const auto& info = pipelineState->shaderInfo;
    for (u32 i = 0; i < MaxTextures; ++i) {
      if (!info.sampledTextures.test(i) && !info.sampledIndTextures.test(i)) {
        continue;
      }
      const GXTexObj_& obj = g_gxState.loadedTextures[i];
      u64 sourceDigest = 0;
      if (obj.data != nullptr && obj.width() <= 1024 && obj.height() <= 1024 && obj.format() < 0x40) {
        const u32 size = GXGetTexBufferSize(static_cast<u16>(obj.width()), static_cast<u16>(obj.height()), obj.format(),
                                            obj.has_mips(), obj.has_mips() ? static_cast<u8>(obj.mip_count() - 1) : 0);
        sourceDigest = dump_digest(obj.data, size);
      }
      u64 paletteDigest = 0;
      if (is_palette_format(obj.format())) {
        const u32 rawTlut = static_cast<u32>(obj.tlut);
        if ((rawTlut & 0x80000000u) != 0) {
          const auto& tlut = g_gxState.tmemTluts[rawTlut & 0x3FFu];
          paletteDigest = dump_digest(tlut.data, static_cast<size_t>(tlut.numEntries) * 2);
        } else if (rawTlut < MaxTluts) {
          const auto& tlut = g_gxState.loadedTluts[rawTlut];
          paletteDigest = dump_digest(tlut.data, static_cast<size_t>(tlut.numEntries) * 2);
        }
      }
      const auto& bound = g_gxState.textures[i];
      append(" t%u:%016llx,%ux%u,f%u,m%u,pal%016llx", i, static_cast<unsigned long long>(sourceDigest), obj.width(),
             obj.height(), obj.format(), obj.mip_count(), static_cast<unsigned long long>(paletteDigest));
      if (bound.ref) {
        append("=gpu%ux%u,f%u,d%016llx,r%u,s%08x/%08x", bound.ref->size.width, bound.ref->size.height,
               bound.ref->gxFormat, static_cast<unsigned long long>(bound.ref->debugDigest),
               bound.ref->isReplacement ? 1u : 0u, bound.texObj.mode0 & 0x00FFFFFFu, bound.texObj.mode1 & 0x00FFFFFFu);
      } else {
        append("=none");
      }
    }
  }
  append("\n");
  if (s_drawHashFile != nullptr) {
    static u32 hashFrame = UINT32_MAX;
    static u32 hashDraws = 0;
    static u64 hash = 0;
    static u64 sum = 0;
    const u32 frame = gfx::current_frame();
    if (frame != hashFrame) {
      if (hashFrame != UINT32_MAX) {
        std::fprintf(s_drawHashFile, "%u %u %016llx %016llx\n", hashFrame, hashDraws, static_cast<unsigned long long>(hash),
                     static_cast<unsigned long long>(sum));
        std::fflush(s_drawHashFile);
      }
      hashFrame = frame;
      hashDraws = 0;
      hash = 0;
      sum = 0;
    }
    // The line without its leading index (the draw count of the frame so far): hashed in order, and summed (the sum
    // does not see the order: draws whose order varies from run to run, as some do, still compare).
    const char* body = std::strchr(line, ' ');
    const u64 digest = dump_digest(body, std::strlen(body));
    hash = hash_combine(hash, digest);
    sum += digest;
    ++hashDraws;
    // AURORA_DRAW_HASH_LINES=<first>:<last>: those frames' lines are written too (to find what differs).
    static const std::pair<u32, u32> lines = [] {
      const char* v = std::getenv("AURORA_DRAW_HASH_LINES");
      unsigned a = 1, b = 0;
      if (v != nullptr) std::sscanf(v, "%u:%u", &a, &b);
      return std::pair<u32, u32>{a, b};
    }();
    if (frame >= lines.first && frame <= lines.second) std::fprintf(s_drawHashFile, "  %u%s", frame, body);
    if (s_drawDumpArmFrame == UINT32_MAX || s_drawDumpFile == nullptr || !draw_dump_active_armed()) {
      return;
    }
  }
  std::fputs(line, s_drawDumpFile);
  std::fflush(s_drawDumpFile);  // the run may end in _Exit, which drops stdio buffers
}

void arm_draw_dump(std::string name) {
  if (s_drawDumpFile != nullptr) {
    std::fclose(s_drawDumpFile);
    s_drawDumpFile = nullptr;
  }
  s_drawDumpFileFrame = UINT32_MAX;
  s_drawDumpName = std::move(name);
  s_drawDumpArmFrame = gfx::current_frame();
}

static void handle_draw_unmerged(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount,
                                 gfx::Range vertRange, uint16_t usedPnMtxMask,
                                 HashType matrixTopologySignature,
                                 HashType geometrySignature, bool interpolationIdentityActive) {
  ZoneScoped;
  // GX_CULL_ALL rasterizes nothing on hardware - no color, no depth.
  if (g_gxState.cullMode == GX_CULL_ALL && prim != GX_LINES && prim != GX_LINESTRIP && prim != GX_POINTS)
      UNLIKELY {
    // Leave stateDirty alone: the next draw re-resolving its pipeline is the safe direction, and nothing about this draw reached the GPU.
    return;
  }
  // SPM diagnostic (env SPM_FLAT_TEST): map-tile class (fmt0 strips, CMPR map0) drawn 1 = flat white, 2 = flat white over
  // everything (no depth), 3 = texture colour only, 4 = every draw flat white, 5 = every non-quad draw flat white (quads = backdrop/HUD), 6 = depth-tested quads white, 7 = 2 + culling off, 10 = 7 + fixed z -0.95. Shows whether missing walls/floors rasterize at all.
  static const int flatTest = [] { const char* e = std::getenv("SPM_FLAT_TEST"); return e ? std::atoi(e) : 0; }();
  struct FlatSave { TevStage st0; u8 numTev; AlphaCompare ac; GXBlendMode bm; bool dc, du; GXCullMode cull; Mat4x4<float> proj; };
  std::optional<FlatSave> flatSave;
  if (flatTest == 8) for (auto& a : g_gxState.arrays) a.cachedRange = {};  // 8 = re-upload vertex arrays every draw
  // 16 = skip untextured vertex-colour draws with no texgen (are they a silhouette pass that hides the textured ground?)
  if (flatTest == 16 && g_gxState.tevStages[0].texMapId == GX_TEXMAP_NULL && g_gxState.tevStages[0].colorPass.d == GX_CC_RASC &&
      g_gxState.numTexGens == 0) {
    g_gxState.stateDirty = true;
    return;
  }
  // 17 = cull the FRONT of untextured vertex-colour draws with no texgen (paper back faces?) instead of the back
  if (flatTest == 17 && g_gxState.tevStages[0].texMapId == GX_TEXMAP_NULL && g_gxState.tevStages[0].colorPass.d == GX_CC_RASC &&
      g_gxState.numTexGens == 0 && g_gxState.cullMode == GX_CULL_BACK) {
    flatSave = FlatSave{g_gxState.tevStages[0], g_gxState.numTevStages, g_gxState.alphaCompare, g_gxState.blendMode,
                        g_gxState.depthCompare, g_gxState.depthUpdate, g_gxState.cullMode, g_gxState.proj};
    g_gxState.cullMode = GX_CULL_FRONT;
    g_gxState.pipelineStateGeneration = next_gx_state_epoch();
  }
  // 15 = untextured vertex-colour draws that still have a texture loaded and a texgen: sample it (tex * vertex colour)
  if (flatTest == 15 && g_gxState.tevStages[0].texMapId == GX_TEXMAP_NULL && g_gxState.tevStages[0].colorPass.d == GX_CC_RASC &&
      g_gxState.loadedTextures[0].data != nullptr && g_gxState.numTexGens >= 1) {
    flatSave = FlatSave{g_gxState.tevStages[0], g_gxState.numTevStages, g_gxState.alphaCompare, g_gxState.blendMode,
                        g_gxState.depthCompare, g_gxState.depthUpdate, g_gxState.cullMode, g_gxState.proj};
    auto& st = g_gxState.tevStages[0];
    st.texMapId = GX_TEXMAP0;
    st.texCoordId = GX_TEXCOORD0;
    st.colorPass = {GX_CC_ZERO, GX_CC_TEXC, GX_CC_RASC, GX_CC_ZERO};
    g_gxState.pipelineStateGeneration = next_gx_state_epoch();
  }
  if (flatTest == 4 || (flatTest == 5 && prim != GX_QUADS) || (flatTest == 6 && prim == GX_QUADS && g_gxState.depthCompare) ||
      (flatTest != 0 && prim == GX_TRIANGLESTRIP && fmt == GX_VTXFMT0 && g_gxState.loadedTextures[0].format() == GX_TF_CMPR)) {
    flatSave = FlatSave{g_gxState.tevStages[0], g_gxState.numTevStages, g_gxState.alphaCompare, g_gxState.blendMode,
                        g_gxState.depthCompare, g_gxState.depthUpdate, g_gxState.cullMode, g_gxState.proj};
    auto& st = g_gxState.tevStages[0];
    st.colorPass = flatTest == 3 ? decltype(st.colorPass){GX_CC_ZERO, GX_CC_TEXC, GX_CC_ONE, GX_CC_ZERO}
                                 : decltype(st.colorPass){GX_CC_ZERO, GX_CC_ZERO, GX_CC_ZERO, GX_CC_ONE};
    st.alphaPass = {GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO, GX_CA_KONST};
    st.kaSel = GX_TEV_KASEL_1;
    st.colorOp = {};
    st.alphaOp = {};
    g_gxState.numTevStages = 1;
    g_gxState.alphaCompare = {};
    g_gxState.blendMode = GX_BM_NONE;
    if (flatTest == 2 || flatTest == 7 || flatTest == 10) g_gxState.depthCompare = g_gxState.depthUpdate = false;
    if (flatTest == 7 || flatTest == 10) g_gxState.cullMode = GX_CULL_NONE;
    if (flatTest == 10) for (int i = 0; i < 4; ++i) g_gxState.proj.m2.m[i] = i == 3 ? -0.95f * g_gxState.proj.m3.m[3] : 0.f;  // fixed depth, near side
    g_gxState.pipelineStateGeneration = next_gx_state_epoch();
  }
  // Callers hold the renderer GPU mutex for the whole drain (process() and submit_raw_draw); taking it again per draw only cost a recursive re-entry.
  const auto& indexTemplate = cached_index_template(prim, vtxCount);
  const u32 numIndices = indexTemplate.indexCount;
  const gfx::Range idxRange = gfx::push_indices(ArrayRef<u16>{
      indexTemplate.indices.data(), indexTemplate.indices.size()});

  // Build pipeline, bind groups, and push draw command
  AURORA_HZ_ADD(kAuroraHzUnmergedDraws, 1);
  AURORA_HZ_MARK(hzArrays);
  BindGroupRanges ranges{};
  for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
    if (g_gxState.vtxDesc[i] != GX_INDEX8 && g_gxState.vtxDesc[i] != GX_INDEX16) {
      continue;
    }
    auto& array = g_gxState.arrays[i];
    if (array.cachedRange.size > 0) {
      ranges.vaRanges[i - GX_VA_POS] = array.cachedRange;
    } else {
      // SPM / Brawl re-bind the same shared MDL0 arrays per sub-mesh with lazily discovered max indices.
      // Reuse this staging epoch's upload when it already covers the requested size, update array.uploadedSize
      // to match the staged extent so subsequent draws don't spuriously dirty state and break draw merging,
      // and remember the per-address high-water extent across epochs to avoid O(N^2) prefix re-uploads.
      if (s_stagedArrays.size() > 4096) UNLIKELY {
        absl::erase_if(s_stagedArrays, [](const auto& entry) { return entry.second.epoch != g_arrayUploadEpoch; });
      }
      const u32 minNeed = array_upload_size(array);
      gfx::Range range{};
      if (array.data != nullptr && minNeed > 0) {
        auto it = s_stagedArrays.find(array.data);
        if (it != s_stagedArrays.end() && it->second.epoch == g_arrayUploadEpoch && it->second.size >= minNeed) {
          range = it->second.range;
          if (array.guestSized && it->second.size > array.uploadedSize) {
            array.uploadedSize = it->second.size;
          }
        } else {
          u32 prevHighWater = (it != s_stagedArrays.end()) ? it->second.highWater : 0u;
          u32 uploadSize = minNeed;
          if (array.guestSized) {
            u32 speculative = std::max(minNeed, prevHighWater);
            if (it != s_stagedArrays.end() && it->second.epoch == g_arrayUploadEpoch && it->second.size > 0) {
              // Growing mid-epoch: double geometrically to prevent O(N^2) prefix uploads.
              speculative = std::max(speculative, it->second.size * 2u);
            }
            speculative = std::max(minNeed, std::min<u32>(speculative, 512u * 1024u));
            uploadSize = std::min<u32>(array.size, speculative);
          }
          range = gfx::push_storage(static_cast<const uint8_t*>(array.data), uploadSize);
          const u32 nextHighWater = std::min<u32>(std::max(prevHighWater, uploadSize), 256u * 1024u);
          s_stagedArrays[array.data] = StagedArray{range, uploadSize, g_arrayUploadEpoch, nextHighWater};
          if (array.guestSized) {
            array.uploadedSize = uploadSize;
          }
        }
      }
      ranges.vaRanges[i - GX_VA_POS] = range;
      array.cachedRange = range;
    }
  }

  AURORA_HZ_SPAN(kAuroraHzArrayTicks, hzArrays);
  AURORA_HZ_MARK(hzPipeline);
  const auto& pipelineState = resolve_pipeline_state(prim, fmt);
  const auto& info = pipelineState.shaderInfo;
  AURORA_HZ_SPAN(kAuroraHzPipelineTicks, hzPipeline);

  AURORA_HZ_MARK(hzBind);
  resolve_sampled_textures(info);

  const auto bindGroups = build_bind_groups(info);
  AURORA_HZ_SPAN(kAuroraHzBindTicks, hzBind);

  const auto pipeline = pipelineState.ref;

  // Draw-identity hashing only feeds frame interpolation, and only for perspective draws: build_uniform reads the identity exclusively past its `!perspective || frame_interpolation_fps() == 0` early-out.
  FrameInterpolationDrawIdentity drawIdentity{};
  if (interpolationIdentityActive) UNLIKELY {
    const HashType drawShape = static_cast<HashType>(vtxCount) |
                               (static_cast<HashType>(underlying(prim)) << 16) |
                               (static_cast<HashType>(underlying(fmt)) << 24);
    const HashType pipelineDrawSignature = xxh3_hash(pipelineState.configHash, drawShape);
    const HashType textureSignature = xxh3_hash(bindGroups.textureBindGroup);
    const HashType materialAndTopology =
        xxh3_hash(matrixTopologySignature,
                  xxh3_hash(bindGroups.textureBindGroup, pipelineDrawSignature));
    drawIdentity = FrameInterpolationDrawIdentity{
        .combined = xxh3_hash(geometrySignature, materialAndTopology),
        .pipeline = pipelineDrawSignature,
        .texture = textureSignature,
        .matrixTopology = matrixTopologySignature,
    };
  }
  AURORA_HZ_MARK(hzUniform);
  const auto uniformRanges =
      build_uniform(info, vertRange.offset, ranges, drawIdentity, interpolationIdentityActive,
                    usedPnMtxMask);
  AURORA_HZ_SPAN(kAuroraHzUniformTicks, hzUniform);
  s_lastDrawRecordedInterpolation = interpolationIdentityActive;

  uint32_t instanceCount = 1;
  if (prim == GX_LINES) {
    instanceCount = vtxCount / 2;
  } else if (prim == GX_LINESTRIP) {
    instanceCount = vtxCount - 1;
  } else if (prim == GX_POINTS) {
    instanceCount = vtxCount;
  }
  gfx::push_draw_command(DrawData{
      .pipeline = pipeline,
      .vertRange = vertRange,
      .idxRange = idxRange,
      .uniformRange = uniformRanges.current,
      .interpolatedUniformRanges = uniformRanges.interpolated,
      .vtxCount = vtxCount,
      .indexCount = numIndices,
      .instanceCount = instanceCount,
      .expandedPrimitive = prim == GX_LINES || prim == GX_LINESTRIP || prim == GX_POINTS,
      .bindGroups = bindGroups,
      .dstAlpha = pipelineState.dstAlpha,
  });
  if (draw_dump_active()) UNLIKELY {
    dump_draw('U', prim, fmt, vtxCount, vertRange, &pipelineState, &ranges, &uniformRanges.current);
  }
  g_gxState.stateDirty = false;
  if (flatSave) {
    g_gxState.tevStages[0] = flatSave->st0;
    g_gxState.numTevStages = flatSave->numTev;
    g_gxState.alphaCompare = flatSave->ac;
    g_gxState.blendMode = flatSave->bm;
    g_gxState.depthCompare = flatSave->dc;
    g_gxState.depthUpdate = flatSave->du;
    g_gxState.cullMode = flatSave->cull;
    g_gxState.proj = flatSave->proj;
    g_gxState.pipelineStateGeneration = next_gx_state_epoch();
    g_gxState.stateDirty = true;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Compiled draw lists, for guest display lists (CP_CMD_CALL_DL):
// a model shape's primitive display list holds draw commands and, for a skinned (envelope) shape, groups of indexed XF
// loads (its matrix palette) between them. process() handles each command by itself (handle_draw: vertex size,
// zfreeze capture, merge test, a vertex push and an index push). Compiled, the list is runs: a group of loads, then
// the draws after it, which go into one draw command (a load dirties the state, so a run's first draw opens one; a
// rigid list is one run without loads, which may join the previous draw). Each run's loads go through the same code as
// process()'s; its draws' work is done once: the vertices in one push, the index templates, pre-offset, in another;
// the zfreeze reference plane as process()'s per-draw captures would leave it (only the newest that solves counts:
// found newest first, solved at once); the counters as process() makes them. A run that does not fit the staging
// batch, or would take the draw command it joins past 65536 vertices, goes draw by draw (submit_compiled_strip), as
// process() splits it. Anything it does not reproduce exactly (diagnostics, interpolation, CULL_ALL, lines or points,
// more than one vertex format, other commands) is left to process(). Entries are keyed by list address and validated
// against guest write generations; clear_compiled_draw_lists drops them all (the runtime calls it on a scene change).
// ---------------------------------------------------------------------------------------------------------------
namespace {
struct CompiledStrip {
  GXPrimitive prim;
  u16 count;
  bool complete;
  u32 offset;  // into vertices (complete strips)
};
struct CompiledRun {
  u32 firstLoad = 0, numLoads = 0;    // into loads
  u32 firstStrip = 0, numStrips = 0;  // into strips
  u32 vtxOffset = 0, vtxBytes = 0;    // its complete strips' vertices, in vertices
  u32 idxOffset = 0, idxEntries = 0;  // their index templates, offset from the run's first vertex, in indices
  u32 totalVerts = 0, completeStrips = 0;
  u32 indexCount = 0;  // sum of the templates' index counts
  GXPrimitive firstPrim = GX_TRIANGLES;  // its first complete strip
  u16 firstCount = 0;
  u32 firstIndexCount = 0, firstIndexEntries = 0;
};
struct CompiledDrawList {
  u64 fineGen = aurora::kGuestWriteUntracked;
  u64 vtxLayoutHash = 0;
  u32 size = 0;
  u32 vtxSize = 0;  // the layout it was compiled for
  bool ok = false;
  bool hasNonDrawCmd = false;
  GXVtxFmt fmt = GX_VTXFMT0;
  bool hasQuad4 = false;
  u16 sawIdxMask = 0;
  std::array<u16, MaxIndexAttr> maxIdx{};
  std::array<u8, MaxIndexAttr> elemBytes{};
  u32 completeStrips = 0;  // over all runs
  std::vector<std::pair<u8, u32>> loads;  // indexed XF loads: opcode, value
  std::vector<CompiledRun> runs;
  std::vector<CompiledStrip> strips;
  std::vector<u8> vertices;
  std::vector<u16> indices;
};
absl::flat_hash_map<const u8*, CompiledDrawList> s_compiledLists;
} // namespace

// The native path's scene changes (runtime g3d_native.cpp): compiled lists of the models a scene unloaded are dropped.
// clear_compiled_draw_lists may run on any thread (the runtime calls it from the game's scene reports); the map belongs
// to the decoding thread (inline, or the GX thread), which drops it at its next submit. On the GX thread that may be
// ahead of lists submitted before the clear: they recompile from their bytes, which gives the same form.
static std::atomic<u32> s_compiledListClears{0};
static u32 s_compiledListClearsSeen = 0;
void clear_compiled_draw_lists() noexcept { s_compiledListClears.fetch_add(1, std::memory_order_relaxed); }

// calculate_last_vtx_size's size, without its effects (it also selects the format and dirties the state).
static u32 vtx_size_pure(GXVtxFmt fmt) {
  u32 vtxSize = 0;
  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto attr = static_cast<GXAttr>(i);
    const auto& attrFmt = vtxFmt.attrs[i];
    switch (g_gxState.vtxDesc[i]) {
    case GX_NONE:
      break;
    case GX_DIRECT:
      vtxSize += comp_type_size(attr, attrFmt.type) * comp_cnt_count(attr, attrFmt.cnt);
      break;
    case GX_INDEX8:
      vtxSize += (attr == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3) ? 3 : 1;
      break;
    case GX_INDEX16:
      vtxSize += (attr == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3) ? 6 : 2;
      break;
    }
  }
  return vtxSize;
}

static u64 vtx_layout_hash(GXVtxFmt fmt) noexcept {
  const u8 bit = static_cast<u8>(1u << static_cast<u32>(fmt));
  if ((g_gxState.cachedVtxLayoutMask & bit) != 0) LIKELY {
    return g_gxState.cachedVtxLayoutHash[fmt];
  }
  u64 h = 14695981039346656037ull;
  const auto mix = [&](u64 v) { h = (h ^ v) * 1099511628211ull; };
  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto t = static_cast<u32>(g_gxState.vtxDesc[i]);
    if (t == GX_NONE) {
      mix(0);
      continue;
    }
    const auto& af = vtxFmt.attrs[i];
    mix(t | (static_cast<u64>(af.cnt) << 4) | (static_cast<u64>(af.type) << 12) | (static_cast<u64>(af.frac) << 20));
  }
  g_gxState.cachedVtxLayoutHash[fmt] = h;
  g_gxState.cachedVtxLayoutMask |= bit;
  return h;
}

static void compile_draw_list(CompiledDrawList& c, const u8* data, u32 size, u64 fineGen) {
  c = CompiledDrawList{};
  c.fineGen = fineGen;
  c.size = size;
  c.runs.emplace_back();

  struct ActiveIdxAttr {
    u8 attrSlot;  // 0..11 (attr - GX_VA_POS)
    u8 offset;
    u8 indexCount;
    bool is16;
  };
  ActiveIdxAttr activeIdx[MaxIndexAttr];
  u32 activeIdxCount = 0;

  bool first = true;
  u32 pos = 0;
  while (pos < size) {
    const u8 cmd = data[pos++];
    if (cmd == CP_CMD_NOP) continue;
    const u8 opcode = cmd & CP_OPCODE_MASK;
    if (opcode == CP_CMD_LOAD_INDX_A || opcode == CP_CMD_LOAD_INDX_B || opcode == CP_CMD_LOAD_INDX_C ||
        opcode == CP_CMD_LOAD_INDX_D) {
      if (pos + 4 > size) return;
      if (c.runs.back().numStrips != 0) {  // loads after draws: a new run
        CompiledRun next;
        next.firstLoad = static_cast<u32>(c.loads.size());
        next.firstStrip = static_cast<u32>(c.strips.size());
        next.vtxOffset = static_cast<u32>(c.vertices.size());
        next.idxOffset = static_cast<u32>(c.indices.size());
        c.runs.push_back(next);
      }
      c.loads.emplace_back(opcode, read_u32(data + pos, true));
      ++c.runs.back().numLoads;
      pos += 4;
      continue;
    }
    if (!is_draw_cmd(cmd)) {
      c.hasNonDrawCmd = true;
      return;
    }
    const auto fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
    const GXPrimitive prim = primitive_from_draw_cmd(cmd);
    if (prim == GX_LINES || prim == GX_LINESTRIP || prim == GX_POINTS) {
      c.hasNonDrawCmd = true;
      return;
    }
    if (first) {
      c.fmt = fmt;
      c.vtxSize = vtx_size_pure(fmt);
      c.vtxLayoutHash = vtx_layout_hash(fmt);
      u32 off = 0;
      const auto& vtxFmt = g_gxState.vtxFmts[fmt];
      for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
        const auto attr = static_cast<GXAttr>(i);
        const auto& af = vtxFmt.attrs[i];
        const auto t = g_gxState.vtxDesc[i];
        u32 sz = 0;
        switch (t) {
        case GX_NONE:
          break;
        case GX_DIRECT:
          sz = static_cast<u32>(comp_type_size(attr, af.type)) * comp_cnt_count(attr, af.cnt);
          break;
        case GX_INDEX8:
        case GX_INDEX16: {
          const bool is16 = (t == GX_INDEX16);
          const u8 idxCnt = (attr == GX_VA_NRM && af.cnt == GX_NRM_NBT3) ? 3 : 1;
          sz = idxCnt * (is16 ? 2u : 1u);
          if (i >= GX_VA_POS) {
            const u8 slot = static_cast<u8>(i - GX_VA_POS);
            activeIdx[activeIdxCount++] = {slot, static_cast<u8>(off), idxCnt, is16};
            c.elemBytes[slot] = static_cast<u8>(indexed_attr_elem_size(attr, af));
          }
          break;
        }
        }
        off += sz;
      }
      first = false;
    } else if (fmt != c.fmt) {
      c.hasNonDrawCmd = true;
      return;
    }
    if (pos + 2 > size) return;
    const u16 count = read_u16(data + pos, true);
    pos += 2;
    const u32 bytes = u32(count) * c.vtxSize;
    if (c.vtxSize == 0 || pos + bytes > size) return;
    CompiledRun& run = c.runs.back();
    CompiledStrip strip{prim, count, has_complete_primitive(prim, count), 0};
    if (strip.complete) {
      strip.offset = static_cast<u32>(c.vertices.size());
      const u8* const stripVerts = data + pos;
      c.vertices.insert(c.vertices.end(), stripVerts, stripVerts + bytes);
      if (activeIdxCount > 0) {
        for (u32 v = 0; v < count; ++v) {
          const u8* vp = stripVerts + static_cast<size_t>(v) * c.vtxSize;
          for (u32 k = 0; k < activeIdxCount; ++k) {
            const u8* p = vp + activeIdx[k].offset;
            const u8 slot = activeIdx[k].attrSlot;
            c.sawIdxMask |= static_cast<u16>(1u << slot);
            for (u8 ic = 0; ic < activeIdx[k].indexCount; ++ic) {
              const u16 idx = activeIdx[k].is16 ? read_u16(p + ic * 2, true) : p[ic];
              if (idx > c.maxIdx[slot]) c.maxIdx[slot] = idx;
            }
          }
        }
      }
      const auto& tmpl = cached_index_template(prim, count);
      if (run.completeStrips == 0) {
        run.firstPrim = prim;
        run.firstCount = count;
        run.firstIndexCount = tmpl.indexCount;
        run.firstIndexEntries = static_cast<u32>(tmpl.indices.size());
      }
      if (run.totalVerts + count > 65536) return;
      for (const u16 index : tmpl.indices) c.indices.push_back(static_cast<u16>(index + run.totalVerts));
      run.totalVerts += count;
      run.indexCount += tmpl.indexCount;
      run.vtxBytes += bytes;
      run.idxEntries += static_cast<u32>(tmpl.indices.size());
      ++run.completeStrips;
      ++c.completeStrips;
      if (prim == GX_QUADS && count == 4) c.hasQuad4 = true;
    }
    c.strips.push_back(strip);
    ++run.numStrips;
    pos += bytes;
  }
  c.ok = !first;
}

static void ensure_compiled_guest_array_extents(const CompiledDrawList& c, GXVtxFmt /*fmt*/) noexcept {
  if (c.sawIdxMask == 0) return;
  for (u32 k = 0; k < MaxIndexAttr; ++k) {
    if ((c.sawIdxMask & (1u << k)) == 0) continue;
    const int i = GX_VA_POS + static_cast<int>(k);
    auto& array = g_gxState.arrays[i];
    if (!array.guestSized || array.data == nullptr) continue;
    const u32 elemBytes = c.elemBytes[k];
    const u64 need = static_cast<u64>(c.maxIdx[k]) * array.stride + std::max<u32>(array.stride, elemBytes);
    const u32 uploadBytes = static_cast<u32>(std::min<u64>(need, array.size));
    if (uploadBytes > array.uploadedSize) {
      array.uploadedSize = uploadBytes;
      array.cachedRange = {};
      g_gxState.stateDirty = true;
    }
  }
}

// One complete strip, as handle_draw submits it after its zfreeze capture (the compiled path's rare case: a run that
// does not fit the staging batch, or would push the draw it joins past 65536 vertices, where process() opens a new
// draw mid-run). The renderer lock is held (gpuLock) and released only to split a full staging batch, as process()'s
// caller does.
static void submit_compiled_strip(std::unique_lock<std::recursive_mutex>& gpuLock, const CompiledDrawList& c,
                                  GXPrimitive prim, GXVtxFmt fmt, const u8* vertices, u16 count, u32 vtxSize) {
  const u32 bytes = u32(count) * vtxSize;
  const auto& tmpl = cached_index_template(prim, count);
  auto mergeTarget = [&]() -> DrawData* {
    if (g_gxState.stateDirty) return nullptr;
    auto* lastDraw = gfx::get_last_draw_command<DrawData>();
    if (lastDraw == nullptr || lastDraw->expandedPrimitive || lastDraw->instanceCount != 1 ||
        u64(lastDraw->vtxCount) + count > 65536u)
      return nullptr;
    return lastDraw;
  };
  DrawData* last = mergeTarget();
  if (!admit_draw(prim, fmt, count, bytes, last != nullptr, last != nullptr ? &tmpl : nullptr)) {
    split_staging_releasing_lock(gpuLock);
    ensure_compiled_guest_array_extents(c, fmt);
    last = mergeTarget();
    if (!admit_draw(prim, fmt, count, bytes, last != nullptr, last != nullptr ? &tmpl : nullptr))
      throw gfx::StagingCapacityError("Compiled draw does not fit after capacity submission");
  }
  const gfx::Range vertRange = gfx::push_verts(vertices, bytes);
  if (last != nullptr) {
    const gfx::Range idxRange = gfx::push_offset_indices(tmpl.indices.data(), tmpl.indices.size(),
                                                         static_cast<u16>(last->vtxCount));
    last->vertRange.size += vertRange.size;
    last->idxRange.size += idxRange.size;
    last->vtxCount += count;
    last->indexCount += tmpl.indexCount;
    if (draw_dump_active()) UNLIKELY {
      dump_draw('M', prim, fmt, count, vertRange, nullptr, nullptr, nullptr);
    }
    ++gfx::g_mergedDrawCallCount;
    AURORA_HZ_ADD(kAuroraHzMergedDraws, 1);
  } else {
    handle_draw_unmerged(prim, fmt, count, vertRange, 0, 0, 0, false);
  }
}

static bool compiled_draw_lists_disabled() noexcept {
  static const bool off = std::getenv("NSMBW_NO_MERGE") != nullptr || std::getenv("SPM_FLAT_TEST") != nullptr ||
                          std::getenv("AURORA_NO_COMPILED_DRAWS") != nullptr;
  return off || MergeSuspectsOn() || g_spmDrawDump || g_spmBBoxArmed || frame_interpolation_identity_needed() ||
         s_lastDrawRecordedInterpolation || g_gxState.cullMode == GX_CULL_ALL;
}

static void execute_compiled_draw_list(std::unique_lock<std::recursive_mutex>& gpuLock, const CompiledDrawList& c) {
  // handle_draw's first steps for the first draw: the format's vertex size (selecting the format dirties the state).
  const GXVtxFmt fmt = c.fmt;
  const u32 vtxSize = g_gxState.lastVtxFmt == fmt ? g_gxState.lastVtxSize : calculate_last_vtx_size(fmt);
  ensure_compiled_guest_array_extents(c, fmt);
  // Run by run, as process() would decode the list: the run's indexed XF loads (a skinned shape's matrix palette; each
  // dirties the state, so the run's first draw opens a new draw command), then its draws: the first merges into the
  // last draw command or opens one, the others merge into that.
  for (const CompiledRun& run : c.runs) {
    for (u32 i = 0; i < run.numLoads; ++i) {
      const auto& [opcode, value] = c.loads[run.firstLoad + i];
      handle_load_indx(opcode, value, true);
    }
    if (run.numStrips == 0) continue;
    t_pendingDraws += run.numStrips;
    s_drawDiagnosticIndex += run.numStrips;
    if (run.completeStrips == 0) continue;
    const u8* const runVertices = c.vertices.data() + run.vtxOffset;
    // The run's zfreeze captures: nothing a solve reads (matrices, projection, widening) changes between its draws,
    // so of their captures only the newest that solves would count; it is found newest first and solved now.
    if (!g_gxState.zFreeze) {
      for (u32 s = run.numStrips; s-- > 0;) {
        const CompiledStrip& strip = c.strips[run.firstStrip + s];
        if (strip.complete && zfreeze_reference_captured(strip.prim, fmt, c.vertices.data() + strip.offset, strip.count,
                                                         vtxSize, true))
          break;
      }
    }
    DrawData* last = nullptr;
    if (!g_gxState.stateDirty) {
      auto* lastDraw = gfx::get_last_draw_command<DrawData>();
      if (lastDraw != nullptr && !lastDraw->expandedPrimitive && lastDraw->instanceCount == 1) last = lastDraw;
    }
    // The fast path needs every draw of the run where process() would put it (into `last`, or into the first draw's new
    // command) and room for all of it; otherwise the run goes draw by draw, splitting the batch where it fills up.
    bool fast = (last != nullptr ? u64(last->vtxCount) : 0) + run.totalVerts <= 65536u;
    if (fast) {
      gfx::StagingSizes demand{run.vtxBytes, 0, run.idxEntries * sizeof(u16), 0};
      if (last == nullptr) {
        demand[1] = gfx::staging_uniform_bytes(resolve_pipeline_state(run.firstPrim, fmt).shaderInfo.uniformSize);
        for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
          if (g_gxState.vtxDesc[i] == GX_INDEX8 || g_gxState.vtxDesc[i] == GX_INDEX16) {
            const u32 uploadSize = resolve_or_demand_staged_array(g_gxState.arrays[i]);
            if (uploadSize > 0) demand[3] += gfx::staging_storage_bytes(uploadSize);
          }
        }
      }
      fast = gfx::staging_has_space(demand);
    }
    if (!fast) {
      for (u32 s = 0; s < run.numStrips; ++s) {
        const CompiledStrip& strip = c.strips[run.firstStrip + s];
        if (strip.complete)
          submit_compiled_strip(gpuLock, c, strip.prim, fmt, c.vertices.data() + strip.offset, strip.count, vtxSize);
      }
      continue;
    }
    const gfx::Range vertRange = gfx::push_verts(runVertices, run.vtxBytes);
    u32 mergedDraws = run.completeStrips;
    const u16* restIndices = c.indices.data() + run.idxOffset;
    size_t restEntries = run.idxEntries;
    u32 restVerts = run.totalVerts, restIndexCount = run.indexCount;
    u16 base = 0;
    const bool openedHere = last == nullptr;
    if (last == nullptr) {
      // The first draw opens a draw command, as handle_draw_unmerged makes it; the others merge into it.
      handle_draw_unmerged(run.firstPrim, fmt, run.firstCount,
                           gfx::Range{vertRange.offset, u32(run.firstCount) * vtxSize}, 0, 0, 0, false);
      last = gfx::get_last_draw_command<DrawData>();
      CHECK(last != nullptr, "compiled draw list: no draw command");
      --mergedDraws;
      restIndices += run.firstIndexEntries;
      restEntries -= run.firstIndexEntries;
      restVerts -= run.firstCount;
      restIndexCount -= run.firstIndexCount;
      last->vertRange.size += vertRange.size - u32(run.firstCount) * vtxSize;
    } else {
      base = static_cast<u16>(last->vtxCount);
      CHECK(last->vertRange.offset + last->vertRange.size == vertRange.offset,
            "Non-consecutive vertex ranges ({} < {})", last->vertRange.offset + last->vertRange.size, vertRange.offset);
      last->vertRange.size += vertRange.size;
    }
    if (restEntries != 0) {
      const gfx::Range idxRange = gfx::push_offset_indices(restIndices, restEntries, base);
      CHECK(last->idxRange.offset + last->idxRange.size == idxRange.offset, "Non-consecutive index ranges ({} < {})",
            last->idxRange.offset + last->idxRange.size, idxRange.offset);
      last->idxRange.size += idxRange.size;
    }
    last->vtxCount += restVerts;
    last->indexCount += restIndexCount;
    // The draw dump's lines as process() writes them: one per complete draw (the one that opened the command here was
    // written by handle_draw_unmerged), so a compiled list dumps like a decoded one.
    if (draw_dump_active()) UNLIKELY {
      bool skipFirst = openedHere;
      for (u32 s = 0; s < run.numStrips; ++s) {
        const CompiledStrip& strip = c.strips[run.firstStrip + s];
        if (!strip.complete) continue;
        if (skipFirst) {
          skipFirst = false;
          continue;
        }
        dump_draw('M', strip.prim, fmt, strip.count,
                  gfx::Range{vertRange.offset + (strip.offset - run.vtxOffset), static_cast<u32>(strip.count) * vtxSize},
                  nullptr, nullptr, nullptr);
      }
    }
    gfx::g_mergedDrawCallCount += mergedDraws;
    AURORA_HZ_ADD(kAuroraHzMergedDraws, mergedDraws);
  }
}

static bool submit_compiled_draw_list_guest(std::unique_lock<std::recursive_mutex>& gpuLock, const u8* data, u32 size) {
  if (size == 0 || compiled_draw_lists_disabled()) return false;
  // Material/register display lists start with BP/XF/CP commands (0x61, 0x10, 0x08); reject in O(1) before
  // touching the fine write-generation table or hashing into s_compiledLists.
  const u8 firstCmd = data[0];
  if (firstCmd != CP_CMD_NOP && !is_draw_cmd(firstCmd)) {
    const u8 op = firstCmd & CP_OPCODE_MASK;
    if (op != CP_CMD_LOAD_INDX_A && op != CP_CMD_LOAD_INDX_B && op != CP_CMD_LOAD_INDX_C && op != CP_CMD_LOAD_INDX_D) {
      return false;
    }
  }
  const u64 fineGen = aurora::guest_write_fine_generation(data, size);
  if (fineGen == aurora::kGuestWriteUntracked) return false;
  if (const u32 clears = s_compiledListClears.load(std::memory_order_relaxed); clears != s_compiledListClearsSeen) {
    s_compiledLists.clear();
    s_stagedArrays.clear();
    s_compiledListClearsSeen = clears;
  }
  if (s_compiledLists.size() > 8192) UNLIKELY {
    s_compiledLists.clear();
  }
  auto& c = s_compiledLists[data];
  if (c.fineGen == fineGen && c.size == size) {
    if (c.hasNonDrawCmd) return false;
    if (!c.ok || c.vtxLayoutHash != vtx_layout_hash(c.fmt)) {
      compile_draw_list(c, data, size, fineGen);
    }
  } else {
    compile_draw_list(c, data, size, fineGen);
  }
  if (!c.ok || c.completeStrips == 0 || (c.hasQuad4 && g_spmProjWiden != 1.f)) return false;
  execute_compiled_draw_list(gpuLock, c);
  return true;
}

std::string read_string(const u8* data, u32& pos, u32 size, bool bigEndian) {
  CHECK(pos + 2 <= size, "Aurora string length read overrun");
  const u16 length = read_u16(data + pos, bigEndian);
  pos += 2;

  CHECK(pos + length <= size, "Aurora string read overrun");
  std::string str(reinterpret_cast<const char*>(data) + pos, length);
  pos += length;
  return str;
}

bool handle_aurora(const u8* data, u32& pos, u32 size, bool bigEndian) {
  ZoneScoped;
  if (pos + 2 > size) {
    return false;
  }
  u16 subCmd = read_u16(data + pos, bigEndian);
  pos += 2;

  // Setting of vertex array bases.
  if (subCmd == GX_LOAD_AURORA_VIEWPORT_RENDER) {
    CHECK(pos + 24 <= size, "GX_LOAD_AURORA_VIEWPORT_RENDER read overrun");
    const f32 left = read_f32(data + pos, bigEndian);
    pos += 4;
    const f32 top = read_f32(data + pos, bigEndian);
    pos += 4;
    const f32 width = read_f32(data + pos, bigEndian);
    pos += 4;
    const f32 height = read_f32(data + pos, bigEndian);
    pos += 4;
    const f32 nearZ = read_f32(data + pos, bigEndian);
    pos += 4;
    const f32 farZ = read_f32(data + pos, bigEndian);
    pos += 4;
    set_render_viewport({
        .left = left,
        .top = top,
        .width = width,
        .height = height,
        .znear = nearZ,
        .zfar = farZ,
    });
  } else if (subCmd == GX_LOAD_AURORA_SCISSOR_RENDER) {
    CHECK(pos + 16 <= size, "GX_LOAD_AURORA_SCISSOR_RENDER read overrun");
    const int32_t left = static_cast<int32_t>(read_u32(data + pos, bigEndian));
    pos += 4;
    const int32_t top = static_cast<int32_t>(read_u32(data + pos, bigEndian));
    pos += 4;
    const int32_t width = static_cast<int32_t>(read_u32(data + pos, bigEndian));
    pos += 4;
    const int32_t height = static_cast<int32_t>(read_u32(data + pos, bigEndian));
    pos += 4;
    set_render_scissor({left, top, width, height});
  } else if (subCmd >= GX_LOAD_AURORA_ARRAYBASE && subCmd <= (GX_LOAD_AURORA_ARRAYBASE | 0x0f)) {
    CHECK(pos + 13 <= size, "GX_LOAD_AURORA_ARRAYBASE read overrun");
    u32 attrIdx = subCmd - GX_LOAD_AURORA_ARRAYBASE + GX_VA_POS;

    u64 arrayAddr = read_u64(data + pos, bigEndian);
    pos += 8;
    u32 arraySize = read_u32(data + pos, bigEndian);
    pos += 4;
    bool le = data[pos] == 1;
    pos += 1;

    auto& array = g_gxState.arrays[attrIdx];
    const auto newData = reinterpret_cast<void*>(arrayAddr);
    if (array.data != newData || array.size != arraySize || array.le != le || array.guestSized) {
      array.data = newData;
      array.size = arraySize;
      array.le = le;
      array.guestSized = false;
      array.uploadedSize = 0;
      // Only drop the cached upload when the backing array actually changes.
      array.cachedRange = {};
      mark_pipeline_state_dirty();
    }
  } else if (subCmd == GX_LOAD_AURORA_TEXOBJ) {
    CHECK(pos + 34 <= size, "GX_LOAD_AURORA_TEXOBJ read overrun");
    const auto texMapId = data[pos];
    pos += 1;
    CHECK(texMapId < MaxTextures, "invalid texture map id {}", texMapId);
    auto& slot = g_gxState.loadedTextures[texMapId];
    GXTexObj_ next = slot;
    next.data = reinterpret_cast<const void*>(read_u64(data + pos, bigEndian));
    pos += 8;
    next.mWidth = read_u32(data + pos, bigEndian);
    pos += 4;
    next.mHeight = read_u32(data + pos, bigEndian);
    pos += 4;
    next.mFormat = static_cast<GXTexFmt>(read_u32(data + pos, bigEndian));
    pos += 4;
    next.tlut = static_cast<GXTlut>(read_u32(data + pos, bigEndian));
    pos += 4;
    if (data[pos] != 0) {
      next.flags |= 1u;
    } else {
      next.flags &= ~1u;
    }
    pos += 1;
    next.texObjId = read_u32(data + pos, bigEndian);
    pos += 4;
    next.texDataVersion = read_u32(data + pos, bigEndian);
    pos += 4;
    next.set_no_cache(false); // Reset no-cache flag
    const bool changed = slot.data != next.data || slot.mWidth != next.mWidth || slot.mHeight != next.mHeight ||
                         slot.mFormat != next.mFormat || slot.tlut != next.tlut || slot.flags != next.flags ||
                         slot.texObjId != next.texObjId || slot.texDataVersion != next.texDataVersion;
    slot = next;
    if (changed) {
      g_gxState.texMapDirtyMask |= static_cast<u8>(1u << texMapId);
      g_gxState.stateDirty = true;
    }
  } else if (subCmd == GX_LOAD_AURORA_TLUT) {
    CHECK(pos + 23 <= size, "GX_LOAD_AURORA_TLUT read overrun");
    const auto idx = data[pos];
    pos += 1;
    CHECK(idx < MaxTluts, "invalid tlut slot {}", idx);
    auto& slot = g_gxState.loadedTluts[idx];
    slot.data = reinterpret_cast<const void*>(read_u64(data + pos, bigEndian));
    pos += 8;
    slot.format = static_cast<GXTlutFmt>(read_u32(data + pos, bigEndian));
    pos += 4;
    slot.numEntries = read_u16(data + pos, bigEndian);
    pos += 2;
    slot.tlutObjId = read_u32(data + pos, bigEndian);
    pos += 4;
    slot.tlutDataVersion = read_u32(data + pos, bigEndian);
    pos += 4;
    slot.set_no_cache(false); // Reset no-cache flag
    ++g_gxState.tlutLoadRevision;
    if (g_gxState.tlutLoadRevision == 0) g_gxState.tlutLoadRevision = 1;
    g_gxState.texMapDirtyMask = 0xFFu;
    g_gxState.stateDirty = true;
  } else if (subCmd == GX_LOAD_AURORA_DESTROY_TEXOBJ) {
    CHECK(pos + 4 <= size, "GX_LOAD_AURORA_DESTROY_TEXOBJ read overrun");
    evict_texture_object(read_u32(data + pos, bigEndian));
    pos += 4;
  } else if (subCmd == GX_LOAD_AURORA_DESTROY_TLUT) {
    CHECK(pos + 4 <= size, "GX_LOAD_AURORA_DESTROY_TLUT read overrun");
    evict_tlut_object(read_u32(data + pos, bigEndian));
    pos += 4;
  } else if (subCmd == GX_LOAD_AURORA_DESTROY_COPY_TEX) {
    CHECK(pos + 8 <= size, "GX_LOAD_AURORA_DESTROY_COPY_TEX read overrun");
    evict_copy_texture(reinterpret_cast<const void*>(read_u64(data + pos, bigEndian)));
    pos += 8;
  } else if (subCmd == GX_LOAD_AURORA_INVALIDATE_TEX_ALL) {
    invalidate_static_texture_cache();
  } else if (subCmd == GX_LOAD_AURORA_DEBUG_GROUP_PUSH) {
    auto label = read_string(data, pos, size, bigEndian);
    gfx::push_debug_group(std::move(label));
  } else if (subCmd == GX_LOAD_AURORA_DEBUG_GROUP_POP) {
    aurora_pop_debug_group();
  } else if (subCmd == GX_LOAD_AURORA_DEBUG_MARKER_INSERT) {
    auto label = read_string(data, pos, size, bigEndian);
    gfx::insert_debug_marker(std::move(label));
  }

  else {
    static u32 unknownAuroraLogCount = 0;
    if (unknownAuroraLogCount < 16) {
      Log.warn("Unknown Aurora subcommand: {:04X}; stopping FIFO decode", subCmd);
      ++unknownAuroraLogCount;
    }
    return false;
  }
  return true;
}

} // namespace aurora::gx::fifo

void aurora::gx::resolve_zfreeze_plane() noexcept {
  using namespace aurora::gx::fifo;
  // Snapshot any live run first, then walk deferred snapshots newest-first until one solves.
  if (s_zFreezeDrawCount != 0)
    flush_zfreeze_draws();
  for (u32 k = 0; k < s_zFreezeSnapshotCount; ++k) {
    const u32 idx = (s_zFreezeSnapshotHead - 1u - k) & (kZFreezeSnapshotCap - 1u);
    if (zfreeze_solve(s_zFreezeSnapshots[idx])) {
      break;
    }
  }
  s_zFreezeSnapshotCount = 0;
}

// NSMBW: widen 16:9 perspective cameras to `aspect` (the screen's, when wider than 16:9; 0 = off).
extern std::atomic<uint64_t> g_statCopies, g_statCopyCreates;
extern "C" void AuroraTakeCopyStats(uint64_t* copies, uint64_t* creates) {
  *copies = g_statCopies.exchange(0, std::memory_order_relaxed);
  *creates = g_statCopyCreates.exchange(0, std::memory_order_relaxed);
}

extern "C" uint64_t AuroraGxProcessNanosTotal() {
  return aurora::gx::fifo::g_statProcessTotalNanos.load(std::memory_order_relaxed);
}

extern "C" void AuroraTakeGxStats(uint64_t* processNanos, uint64_t* lockNanos, uint64_t* draws) {
  static uint64_t s_takenProcessNanos = 0;  // single caller: the VI present path
  const uint64_t total = aurora::gx::fifo::g_statProcessTotalNanos.load(std::memory_order_relaxed);
  *processNanos = total - s_takenProcessNanos;
  s_takenProcessNanos = total;
  *lockNanos = aurora::gx::fifo::g_statLockNanos.exchange(0, std::memory_order_relaxed);
  static uint64_t s_takenDraws = 0;  // single caller, as above
  const uint64_t drawsTotal = aurora::gx::fifo::g_statDrawsTotal.load(std::memory_order_relaxed);
  *draws = drawsTotal - s_takenDraws;
  s_takenDraws = drawsTotal;
}

extern "C" void AuroraSetWidePerspectiveAspect(float aspect) {
  aurora::gx::fifo::g_widePerspectiveAspect.store(aspect, std::memory_order_relaxed);
}

// Decoded vertex descriptor/format state, so the runtime can mirror changes a host display list made.
extern "C" void aurora_spm_vtx_state(uint8_t* desc26, uint8_t* fmt8x26x3) {
  using namespace aurora::gx;  // defined outside the namespace for C linkage
  for (int a = 0; a < 26 && a < int(MaxVtxAttr); ++a) desc26[a] = static_cast<uint8_t>(g_gxState.vtxDesc[a]);
  for (int f = 0; f < 8; ++f)
    for (int a = 0; a < 26 && a < int(MaxVtxAttr); ++a) {
      const auto& af = g_gxState.vtxFmts[f].attrs[a];
      uint8_t* o = fmt8x26x3 + (f * 26 + a) * 3;
      o[0] = static_cast<uint8_t>(af.cnt);
      o[1] = static_cast<uint8_t>(af.type);
      o[2] = af.frac;
    }
}

// AURORA_DRAW_DUMP: dump the next whole frame's draws to <AURORA_DRAW_DUMP>/<name> (see dump_draw). Queued like any
// decoded-state change, so with the GX thread on it arms at the same point in the command stream as inline.
extern "C" void aurora_request_draw_dump(const char* name) {
  std::string fileName = name != nullptr ? name : "drawdump.txt";
  aurora::gx::worker::run_ordered([fileName] { aurora::gx::fifo::arm_draw_dump(fileName); });
}
