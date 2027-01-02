#pragma once

// aurora's GPU layer: SDL_GPU, used directly. Objects are shared owners of SDL_GPU handles; SDL defers
// the real release until submitted work is done with an object, so dropping the last reference while a
// frame in flight still uses it is safe.

#include <aurora/aurora.h>
#include <aurora/math.hpp>

#include <SDL3/SDL_gpu.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct SDL_Window;

namespace aurora::gpu {
extern SDL_GPUDevice* g_device;
// Which device the objects below were made on. A lost device is replaced by a new one (recover_lost_device in
// aurora.cpp); an object of an older device still held somewhere is not released on the new one (its handle means
// nothing there, and destroying the old device freed it with everything else).
extern std::atomic<uint32_t> g_deviceGeneration;

struct TextureObject {
  uint32_t generation = g_deviceGeneration.load(std::memory_order_relaxed);
  SDL_GPUTexture* handle = nullptr;
  SDL_GPUTextureFormat format = SDL_GPU_TEXTUREFORMAT_INVALID;
  SDL_GPUTextureUsageFlags usage = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t layers = 1;
  uint32_t mips = 1;
  SDL_GPUSampleCount samples = SDL_GPU_SAMPLECOUNT_1;
  ~TextureObject();
};
using Texture = std::shared_ptr<TextureObject>;

struct SamplerObject {
  uint32_t generation = g_deviceGeneration.load(std::memory_order_relaxed);
  SDL_GPUSampler* handle = nullptr;
  ~SamplerObject();
};
using Sampler = std::shared_ptr<SamplerObject>;

struct BufferObject {
  uint32_t generation = g_deviceGeneration.load(std::memory_order_relaxed);
  SDL_GPUBuffer* handle = nullptr;
  SDL_GPUBufferUsageFlags usage = 0;
  uint32_t size = 0;
  ~BufferObject();
};
using Buffer = std::shared_ptr<BufferObject>;

struct TransferBufferObject {
  uint32_t generation = g_deviceGeneration.load(std::memory_order_relaxed);
  SDL_GPUTransferBuffer* handle = nullptr;
  uint32_t size = 0;
  bool upload = true;
  ~TransferBufferObject();
};
using TransferBuffer = std::shared_ptr<TransferBufferObject>;

struct ShaderObject {
  uint32_t generation = g_deviceGeneration.load(std::memory_order_relaxed);
  SDL_GPUShader* handle = nullptr;
  ~ShaderObject();
};
using Shader = std::shared_ptr<ShaderObject>;

struct GraphicsPipelineObject {
  uint32_t generation = g_deviceGeneration.load(std::memory_order_relaxed);
  SDL_GPUGraphicsPipeline* handle = nullptr;
  ~GraphicsPipelineObject();
};
using GraphicsPipeline = std::shared_ptr<GraphicsPipelineObject>;

struct ComputePipelineObject {
  uint32_t generation = g_deviceGeneration.load(std::memory_order_relaxed);
  SDL_GPUComputePipeline* handle = nullptr;
  ~ComputePipelineObject();
};
using ComputePipeline = std::shared_ptr<ComputePipelineObject>;

// The `props` label is attached where SDL supports debug names. Null on failure (logged).
Texture create_texture(const SDL_GPUTextureCreateInfo& info, const char* label);
Texture create_texture_2d(uint32_t width, uint32_t height, SDL_GPUTextureFormat format, SDL_GPUTextureUsageFlags usage,
                          const char* label, uint32_t mips = 1, SDL_GPUSampleCount samples = SDL_GPU_SAMPLECOUNT_1);
Sampler create_sampler(const SDL_GPUSamplerCreateInfo& info);
Buffer create_buffer(SDL_GPUBufferUsageFlags usage, uint32_t size, const char* label);
TransferBuffer create_transfer_buffer(bool upload, uint32_t size);
GraphicsPipeline create_graphics_pipeline(const SDL_GPUGraphicsPipelineCreateInfo& info, const char* label);

SDL_GPUSampleCount sample_count(uint32_t samples) noexcept;
uint32_t sample_count_value(SDL_GPUSampleCount samples) noexcept;
// Bytes per block and block width/height (1 for uncompressed formats).
uint32_t format_block_bytes(SDL_GPUTextureFormat format) noexcept;
uint32_t format_block_size(SDL_GPUTextureFormat format) noexcept;
bool is_depth_format(SDL_GPUTextureFormat format) noexcept;

// A command buffer and the copy pass open on it, if any. Copies open the copy pass on demand; beginning
// a render or compute pass ends it. Not thread-safe: one thread records into an encoder.
class Encoder {
public:
  Encoder();  // acquires a command buffer
  explicit Encoder(SDL_GPUCommandBuffer* cmd) noexcept : m_cmd(cmd) {}
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;
  Encoder(Encoder&& rhs) noexcept;
  Encoder& operator=(Encoder&& rhs) noexcept;
  ~Encoder();  // submits if still open

  [[nodiscard]] SDL_GPUCommandBuffer* cmd() const noexcept { return m_cmd; }
  explicit operator bool() const noexcept { return m_cmd != nullptr; }

  SDL_GPUCopyPass* copy_pass();
  void end_copy_pass();
  SDL_GPURenderPass* begin_render_pass(const SDL_GPUColorTargetInfo* colors, uint32_t colorCount,
                                       const SDL_GPUDepthStencilTargetInfo* depth);
  SDL_GPUComputePass* begin_compute_pass(const SDL_GPUStorageTextureReadWriteBinding* textures, uint32_t textureCount,
                                         const SDL_GPUStorageBufferReadWriteBinding* buffers, uint32_t bufferCount);

  void submit();
  // Submits and returns a fence the caller releases with SDL_ReleaseGPUFence.
  SDL_GPUFence* submit_with_fence();
  void cancel();

private:
  SDL_GPUCommandBuffer* m_cmd = nullptr;
  SDL_GPUCopyPass* m_copy = nullptr;
};

// SDL_GPU's Vulkan backend frees finished command buffers, and everything they used (cycled transfer and uniform
// buffers, descriptor sets, pending destroys), only when a submitted command buffer asked for a swapchain image, or
// in SDL_WaitForGPUFences / SDL_WaitForGPUIdle. The presenter notes each frame it asks for one; a frame that ends
// without one (the window minimized, or every present skipped) retires finished work through a fence instead.
void note_swapchain_requested() noexcept;
void retire_finished_work_without_present();

// Copies recorded on an encoder's copy pass. Texture regions are mip 0, layer 0 unless given.
void copy_texture_to_texture(Encoder& enc, const TextureObject& src, uint32_t srcX, uint32_t srcY,
                             const TextureObject& dst, uint32_t dstX, uint32_t dstY, uint32_t width, uint32_t height,
                             uint32_t srcMip = 0, uint32_t dstMip = 0);
void upload_to_buffer(Encoder& enc, const TransferBufferObject& src, uint32_t srcOffset, const BufferObject& dst,
                      uint32_t dstOffset, uint32_t size);
// `pixelsPerRow`/`rowsPerLayer` describe the source layout in texels (blocks are expanded: give texel counts).
void upload_to_texture(Encoder& enc, const TransferBufferObject& src, uint32_t srcOffset, uint32_t pixelsPerRow,
                       uint32_t rowsPerLayer, const TextureObject& dst, uint32_t x, uint32_t y, uint32_t width,
                       uint32_t height, uint32_t mip = 0, uint32_t layer = 0);
void download_from_texture(Encoder& enc, const TextureObject& src, uint32_t x, uint32_t y, uint32_t width,
                           uint32_t height, const TransferBufferObject& dst, uint32_t dstOffset,
                           uint32_t pixelsPerRow = 0);
void download_from_buffer(Encoder& enc, const BufferObject& src, uint32_t srcOffset, const TransferBufferObject& dst,
                          uint32_t dstOffset, uint32_t size);

// Immediate uploads: their own command buffer, submitted before returning (ordered before later submits).
void write_buffer(const BufferObject& dst, uint32_t offset, const void* data, uint32_t size);
void write_texture(const TextureObject& dst, uint32_t x, uint32_t y, uint32_t width, uint32_t height, uint32_t mip,
                   uint32_t layer, const void* data, uint32_t bytesPerRow, uint32_t rowsPerLayer);

// Apple only (0 elsewhere): command buffers the GPU failed after they were submitted, and uploads that never got that
// far, so far. iOS fails them when the device is out of memory; a texture whose upload was in one holds whatever its
// memory held before.
uint64_t failed_command_buffers() noexcept;
// Counts a texture or upload that could not be made, so that its user tries it again (FailedUploadWatch). False where
// that isn't watched (not Apple).
bool note_failed_upload() noexcept;
// One per user of uploaded textures, asked each frame. Once something failed, take() gives the SDL_GetTicks() since
// which uploads may be lost: that user makes the textures it uploaded from then on again, and keeps the older ones,
// which are good (making them again would need more of the memory that is short). At once the first time; while it
// keeps failing, the next waits 1 s and then twice as long each time, up to 8 s: longer than a replaced texture is
// kept by the bind group cache, so they don't pile up.
struct FailedUploadWatch {
  uint64_t seen = 0;
  uint64_t cleanTicks = 0;  // nothing had failed since the last look
  uint64_t lastTicks = 0;
  uint64_t waitMs = 0;
  std::optional<uint64_t> take(const char* who) noexcept;
};

struct GraphicsConfig {
  SDL_GPUTextureFormat surfaceFormat = SDL_GPU_TEXTUREFORMAT_INVALID;
  SDL_GPUPresentMode presentMode = SDL_GPU_PRESENTMODE_VSYNC;
  uint32_t surfaceWidth = 0;
  uint32_t surfaceHeight = 0;
  SDL_GPUTextureFormat depthFormat = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
  uint32_t msaaSamples = 1;
  uint16_t textureAnisotropy = 1;
  uint32_t maxTextureDimension2D = 16384;
};
struct TextureWithSampler {
  Texture texture;
  Sampler sampler;
};
struct PresentSource {
  Texture texture;
  Sampler sampler;
};
struct Viewport {
  float left;
  float top;
  float width;
  float height;
  float znear;
  float zfar;

  bool operator==(const Viewport& rhs) const {
    return left == rhs.left && top == rhs.top && width == rhs.width && height == rhs.height && znear == rhs.znear &&
           zfar == rhs.zfar;
  }
  bool operator!=(const Viewport& rhs) const { return !(*this == rhs); }
};

extern GraphicsConfig g_graphicsConfig;
extern TextureWithSampler g_frameBuffer;
extern TextureWithSampler g_frameBufferResolved;
extern TextureWithSampler g_depthBuffer;
extern GraphicsPipeline g_CopyPipeline;
extern bool g_bcTexturesSupported;
// Vertex fetch written for drivers that miscompile aurora's storage-buffer vertex pulling (Adreno:
// skinned models' texture coordinates and normals come out scrambled). See gx/shader.cpp.
extern bool g_safeVertexFetch;
// Shader diagnostics from AURORA_GFX_FLAGS (gx/shader.cpp apply_shader_debug).
enum ShaderDebug : uint32_t {
  ShaderDebugNoTextures = 1u << 0,
  ShaderDebugTexCoords = 1u << 1,
  ShaderDebugDumpSource = 1u << 2,
};
extern uint32_t g_shaderDebug;
// The device's name, for AuroraInfo.gpuName.
const char* adapter_name() noexcept;
// An integrated GPU (a laptop or mini PC's, sharing the CPU's memory).
bool adapter_integrated() noexcept;
const char* backend_name() noexcept;

bool initialize(AuroraBackend backend);
// Vulkan: writes the pipeline cache's data to UserData/Cache/vulkan_pipeline_cache_<vendor>_<device>.bin when it grew since the last
// save (gpu.cpp, "the Vulkan pipeline cache file"). Any thread but while the device is made or let go; false: nothing
// written (another backend, no new pipelines, a lost device, a failed write).
bool save_pipeline_cache() noexcept;
// Waits for a save under way on another thread.
void finish_pipeline_cache_save() noexcept;
// ---- a lost device ----
// A device the driver has taken away (VK_ERROR_DEVICE_LOST, DXGI_ERROR_DEVICE_REMOVED: a driver reset, a GPU fault, a
// crash in the driver or in something hooked into it). Noted by whichever thread sees it first; the game thread then
// rebuilds every GPU object on a new device at its next frame (recover_lost_device in aurora.cpp).
bool device_lost() noexcept;
// What the driver says about the fault (VK_EXT_device_fault, where the driver has it) and the DLLs loaded into the
// game that are neither Windows' nor the game's own (overlays, capture hooks), logged: call it before shutdown().
void log_device_lost_details() noexcept;
// The backend of the device in use.
AuroraBackend current_backend() noexcept;
// Gives up on the device: closes the game the way its window's close button does, with the lost device as the
// reason (aurora_quit_reason).
void close_for_lost_device(const char* why) noexcept;
// True, and the game closes: the error of an SDL call says the GPU stopped answering (Vulkan).
bool stopped_answering(const char* error) noexcept;
bool closing_for_lost_device() noexcept;
// The window claimed for the device's swapchain, or null while there is none.
SDL_Window* swapchain_window() noexcept;
bool has_surface() noexcept;
void shutdown();
void fail_if_device_lost() noexcept;
void release_surface() noexcept;
bool refresh_surface(bool recreate = true);
// NSMBW: V-Sync on or off; the change is applied by take_vsync_change at a frame boundary.
void request_vsync(bool enabled) noexcept;
bool vsync_enabled() noexcept;
// Applies a pending V-Sync change; true when the swapchain parameters must be set again.
bool take_vsync_change() noexcept;
bool vsync_change_pending() noexcept;
// Multisampling of the EFB (1, 2, 4 or 8 samples): request_msaa takes effect at the next frame boundary, where
// take_target_change applies it together with the outline depth format and rebuilds the render targets.
void request_msaa(uint32_t samples) noexcept;
bool msaa_change_pending() noexcept;
bool take_target_change() noexcept;
// The sample count asked for (request_msaa or the config), before the device's clamp.
uint32_t requested_msaa() noexcept;
// Anisotropic filtering for the game's mipmapped, linearly filtered textures (1 = off, up to 16); read per draw.
void set_texture_anisotropy(uint16_t value) noexcept;
uint16_t texture_anisotropy() noexcept;
// Display-only adjustments of the game picture in the present pass (draw_present_picture). Sharpening 0..1
// (contrast-adaptive); brightness, contrast and vibrance 1 = as the game draws it.
// crt: the CRT filter (draw_present_picture's CRT pipeline), 0 off, 1 a consumer TV on the Wii's AV cable, 2 a studio
// monitor on component, 3 Locals Mode (draw_locals, the TV filter until its scene is set); it takes the place of
// sharpening.
struct PictureAdjust {
  float sharpening = 0.f;
  float brightness = 1.f;
  float contrast = 1.f;
  float vibrance = 1.f;
  uint32_t crt = 0;
  bool neutral() const noexcept {
    return sharpening <= 0.f && brightness == 1.f && contrast == 1.f && vibrance == 1.f && crt == 0;
  }
};
void set_picture_adjust(const PictureAdjust& adjust) noexcept;
PictureAdjust picture_adjust() noexcept;
// Locals Mode (crt 3): a room seen from a player's seat, the game on its CRT. `room` RGBA8 (sRGB colour, alpha the
// TV glass's coverage), `light` RGBA8 (sRGB: the light a white screen throws on the room), `glass` RGBA8 (the glass's
// own UVs per pixel: u = R*256+G, v = B*256+A over 65535, v up); all three frame the same 16:9 picture. Copied; the
// GPU textures are made on the next present. Null `room` drops the scene. Without one, crt 3 draws as crt 1.
void set_locals_scene(const uint8_t* room, uint32_t roomWidth, uint32_t roomHeight, const uint8_t* light,
                      uint32_t lightWidth, uint32_t lightHeight, const uint8_t* glass, uint32_t glassWidth,
                      uint32_t glassHeight) noexcept;
// Uploads the scene if it changed (or the device is new): call outside any pass, before the present's render pass.
// True when Locals Mode is on and its scene is ready to draw.
bool prepare_locals(Encoder& encoder);
// Draws Locals Mode over the whole bound target (`width` x `height` pixels), the game's picture (`pictureAspect`,
// width over height, as it would show on the screen) on the TV's glass.
void draw_locals(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const Texture& source, const Sampler& sampler,
                 float width, float height, float pictureAspect);
// The device's memory in bytes (its largest device-local heap) and whether it is an integrated GPU, from Vulkan's
// own description of the device in use (0 / false when it could not be read).
uint64_t adapter_memory_bytes() noexcept;
void apply_present_mode() noexcept;
void resize_swapchain(uint32_t width, uint32_t height, uint32_t native_width, uint32_t native_height,
                      bool force = false);
TextureWithSampler create_render_texture(uint32_t width, uint32_t height, bool multisampled);
const TextureWithSampler& present_source() noexcept;
PresentSource current_present_source() noexcept;
void set_present_source_override(Texture texture, Sampler sampler) noexcept;
void clear_present_source_override() noexcept;
// Draws `source` over the bound target with the XFB copy pipeline (a full-screen triangle).
void draw_copy(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const Texture& source, const Sampler& sampler);
// draw_copy with the picture adjustments applied, over a viewport `width` x `height` pixels big (the
// sharpening's pixel spacing). Plain draw_copy while they are neutral.
void draw_present_picture(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const Texture& source,
                          const Sampler& sampler, float width, float height);
Viewport calculate_present_viewport(uint32_t surface_width, uint32_t surface_height, uint32_t content_width,
                                    uint32_t content_height) noexcept;
Viewport calculate_present_viewport_for_aspect(uint32_t surface_width, uint32_t surface_height,
                                               float content_aspect) noexcept;

void cache_shutdown();
} // namespace aurora::gpu
