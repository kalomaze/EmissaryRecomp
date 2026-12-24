#pragma once

#include "common.hpp"
#include "../gx/frame_interpolation.hpp"

namespace aurora::gfx::outline {
struct DrawState {
  float distance = 0.0f;
  uint32_t profile = 0;
  Range normals{};
  Range worldNormals{};
  std::array<Range, gx::MaxStagedSamples> interpolatedNormals{};
  uint32_t worldValid = 0;
  bool opaque = false;
  bool metal = false;
  bool flatMaterial = false;
  bool teamBattle = false;
  // The kind of outline DrawData::hullPipeline draws: the 3DS outline image draw (its vertex stage samples the draw's
  // textures) or the classic shell. Fixed when the draw is recorded; outline::render_hull draws by it, not by the option's current value.
  bool threeDS = false;
  std::array<float, 4> depthScale{0.f, 0.f, 1.f, 1.f};
};
} // namespace aurora::gfx::outline
