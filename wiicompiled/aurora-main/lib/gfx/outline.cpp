#include "outline.hpp"

#include <algorithm>
#include <atomic>

namespace aurora::gfx::outline {
namespace {
// Width is relative to picture height; the UI selects Off, Thin or Thick.
std::atomic<float> g_width{0.0f}; // 0: off
std::atomic<uint32_t> g_hullEpoch{1};
std::atomic<float> g_painterly{1.0f};

} // namespace

bool hulls_on() noexcept { return g_width.load(std::memory_order_relaxed) > 0.0f; }

uint32_t hull_epoch() noexcept { return g_hullEpoch.load(std::memory_order_acquire); }

void set_style(float widthFraction, float painterly) noexcept {
  const bool wasOn = hulls_on();
  g_width.store(widthFraction > 0.0f ? std::clamp(widthFraction, 0.0005f, 0.05f) : 0.0f, std::memory_order_relaxed);
  if (hulls_on() != wasOn) {
    g_hullEpoch.fetch_add(1, std::memory_order_acq_rel); // the draws pick their shells up, or drop them, at once
  }
  g_painterly.store(std::clamp(painterly, 0.0f, 1.0f), std::memory_order_relaxed);
}

void render_hull(const gx::DrawData& data, const PassContext& ctx, gx::DrawEncodeState& state, bool requireReady,
                 const Range* uniformOverride) {
  // Slot 1 in both shader stages: width/swell/depth/brightness, tint, shape, then zoom response.
  const float uniforms[16]{
      g_width.load(std::memory_order_relaxed),
      g_painterly.load(std::memory_order_relaxed),
      5.0f,
      0.3f,
      0.62f,
      0.36f,
      0.28f,
      0.3f, // warm tint and its share of the model's colour
      1.4f,
      0.15f,
      0.7f,
      0.5f, // saturation, noise scale, swell, zoom exponent
      60.0f,
      2.0f,
      0.0f,
      0.0f, // reference view height, ink power, padding
  };
  SDL_PushGPUVertexUniformData(ctx.cmd, 1, uniforms, sizeof(uniforms));
  SDL_PushGPUFragmentUniformData(ctx.cmd, 1, uniforms, sizeof(uniforms));
  gx::DrawData hull = data;
  hull.pipeline = data.hullPipeline;
  hull.hullPipeline = 0;
  gx::render(hull, ctx, state, requireReady, uniformOverride);
}
} // namespace aurora::gfx::outline
