#pragma once

#include "../gx/pipeline.hpp"

namespace aurora::gfx::outline {
using gx::PipelineConfig;

inline bool opaque_draw(const PipelineConfig& config) noexcept {
  return config.shaderConfig.lineMode == 0 && config.blendMode == GX_BM_NONE && config.colorUpdate;
}

// Geometry eligibility is separate from fighter ownership, which is recorded on each draw. Under 3DS outlines the
// result is the draw's outline image pipeline (ShaderConfig::outlineImage): the body as drawn, culled as it is, with its
// edge colour written to the image instead of its own. outline::composite draws the outline from that image, so the
// profile's edge mode only chooses how the composite blends (render_hull packs it per draw), not this pipeline.
inline std::optional<PipelineConfig> pipeline_config(const PipelineConfig& config, bool threeDS = false) {
  const auto& shader = config.shaderConfig;
  if (shader.lineMode != 0 || (!threeDS && shader.attrs[GX_VA_PNMTXIDX].attrType == GX_NONE) ||
      shader.attrs[GX_VA_NRM].attrType == GX_NONE || shader.zTexture != 0 || config.cullMode == GX_CULL_ALL ||
      (!threeDS && (config.blendMode != GX_BM_NONE || !config.depthUpdate || !config.depthCompare)) ||
      !config.colorUpdate) {
    return std::nullopt;
  }
  PipelineConfig hull = config;
  hull.shaderConfig.outlineHull = threeDS ? 2 : 1;
  // A shell is unlit, so Anime, Polygonal or Minimal shading would change nothing in it but its pipeline key, and an Invisible
  // character keeps its outline. Wireframe stays: its shell is drawn as lines like its body.
  if (hull.shaderConfig.shading != static_cast<uint8_t>(gx::ShadingMode::Wireframe))
    hull.shaderConfig.shading = static_cast<uint8_t>(gx::ShadingMode::Normal);
  if (threeDS) {
    hull.shaderConfig.outlineImage = 1;
    hull.msaaSamples = 1; // the outline image has one sample
    hull.depthCompare = true;
    hull.depthFunc = GX_LEQUAL;
    hull.depthUpdate = true;
    hull.blendMode = GX_BM_NONE;
    hull.colorUpdate = true;
    hull.alphaUpdate = true;
    hull.dstAlpha = UINT32_MAX;
    return hull;
  }
  hull.cullMode = config.cullMode == GX_CULL_FRONT ? GX_CULL_BACK : GX_CULL_FRONT;
  return hull;
}

} // namespace aurora::gfx::outline
