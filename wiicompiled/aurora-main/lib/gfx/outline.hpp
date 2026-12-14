#pragma once

// Experimental Smash-for-3DS outlines. An opaque skinned mesh is drawn again, expanded along its normals with
// opposite culling and colour-derived dark ink. The shell's depth is behind the model, leaving its rim visible.
#include "../gx/pipeline.hpp"

namespace aurora::gfx::outline {
void set_style(float widthFraction, float painterly) noexcept;
bool hulls_on() noexcept;
uint32_t hull_epoch() noexcept;
void render_hull(const gx::DrawData& data, const PassContext& ctx, gx::DrawEncodeState& state, bool requireReady,
                 const Range* uniformOverride);
} // namespace aurora::gfx::outline
