#pragma once

// Character outlines. Classic: an opaque skinned mesh of a playable character (the draws the game marks with
// GXSetOutlineScope) is drawn again, expanded along its normals with opposite culling and colour-derived dark ink, its
// depth behind the model, leaving its rim visible. Smash for 3DS: drawn on screen around the character at a fixed
// width (outline_pass.hpp).
#include "../gx/pipeline.hpp"

namespace aurora::gfx::outline {
void set_style(float widthFraction, float painterly) noexcept;
OutlineStyle current_style() noexcept;
bool style_change_pending() noexcept;
void apply_pending_style() noexcept;
bool hulls_on() noexcept;
uint32_t hull_epoch() noexcept;
void render_hull(const gx::DrawData& data, const PassContext& ctx, gx::DrawEncodeState& state, bool requireReady,
                 const Range* uniformOverride);
} // namespace aurora::gfx::outline
