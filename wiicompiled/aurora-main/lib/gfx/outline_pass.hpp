#pragma once

#include "outline_state.hpp"

// The 3DS outline, drawn at a fixed width on screen. The 3DS shell (a copy of the model pushed out along its normals)
// grew and shrank with the angle the model is seen from: thin from the front, heavy from the side and back. Instead,
// before a render pass, its outlined draws are drawn again (DrawData::hullPipeline, ShaderConfig::outlineImage) into
// an outline image: each pixel the edge colour the shell would have had there, how its profile blends it and its
// width, and a depth of its own. Where the pass's last outlined draw is done, composite() draws around what that image
// covers, on the pass, each pixel the edge of the nearest covered pixel within that one's width.
namespace aurora::gfx::outline {

// The image's alpha: the blend in its top two bits, the width in 1/WidthSteps of a 3DS pixel in the rest.
enum CompositeBlend : uint32_t {
  CompositeMultiply = 0,    // modes 0 and 4: the colour under it times the edge
  CompositeOpaque = 1,      // modes 2 and 3 (each 3DS profile's alpha is 1)
  CompositeTranslucent = 2, // metal's mode 5: blended at its alpha, MetalAlpha, from a premultiplied colour
  CompositeAdd = 3,         // mode 1
};
inline constexpr float WidthSteps = 15.f;
inline constexpr float MetalAlpha = 220.f / 255.f;
// How far in front of the step before it a covered pixel is an edge (composite): a share of its depth.
inline constexpr float JumpShare = 0.11f / 12.f;

struct ImageTargets {
  gpu::Texture color; // RGBA8: the edge colour and the alpha above; clear where there is no outlined draw
  gpu::Texture depth; // its depth, sampled by composite()
};

// The outline images for a render target of this size (kept between frames).
const ImageTargets& image_targets(uint32_t width, uint32_t height);

// How a draw's outline is composited, and its width in 3DS pixels (render_hull's): the width option times the profile's
// size at the draw's distance, as far as the shell's push reached on screen.
struct EdgeSetting {
  CompositeBlend blend;
  float width;
};
EdgeSetting edge_setting(const gx::DrawData& draw, const OutlineStyle& style) noexcept;

// Draws the outline over the pass (`ctx`) from its images, for each blend in `blends` (a mask of 1 << CompositeBlend).
// `maxWidth` is the widest of the pass's outlines, in 3DS pixels. Leaves the pass's pipeline, viewport, scissor and
// fragment samplers changed: the caller restores them.
void composite(const PassContext& ctx, const ImageTargets& targets, SDL_GPUSampleCount samples,
               SDL_GPUTextureFormat depthFormat, uint32_t blends, float maxWidth);

} // namespace aurora::gfx::outline
