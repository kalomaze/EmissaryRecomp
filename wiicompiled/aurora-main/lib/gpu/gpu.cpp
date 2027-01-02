#include "gpu.hpp"
#include "shader.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cwctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <aurora/aurora.h>
#include <aurora/gfx.h>
#include <aurora/render_size_limits.hpp>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_timer.h>
#include <SDL3/SDL_vulkan.h>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

#include "../fs_helper.hpp"
#include "../gfx/common.hpp"
#include "../gfx/outline_state.hpp"
#include "../internal.hpp"
#include "../system_info.hpp"
#include "../window.hpp"
#include "../dolphin/vi/vi_internal.hpp"

namespace aurora::gx {
void clear_display_copy_cache() noexcept;
} // namespace aurora::gx

namespace aurora {
extern std::atomic<bool> g_presentWaitsForRefresh;  // aurora.cpp
} // namespace aurora

namespace aurora::gpu {
static Module Log("aurora::gpu");

SDL_GPUDevice* g_device = nullptr;
std::atomic<uint32_t> g_deviceGeneration{1};
GraphicsConfig g_graphicsConfig;
TextureWithSampler g_frameBuffer;
TextureWithSampler g_frameBufferResolved;
TextureWithSampler g_depthBuffer;
GraphicsPipeline g_CopyPipeline;
GraphicsPipeline g_PicturePipeline;  // draw_present_picture: the copy with the picture adjustments
GraphicsPipeline g_CrtPipeline;      // draw_present_picture with a CRT filter on (PictureAdjust::crt)
GraphicsPipeline g_LocalsPipeline;   // draw_locals: Locals Mode (PictureAdjust::crt 3)
bool g_bcTexturesSupported = false;
bool g_safeVertexFetch = false;
uint32_t g_shaderDebug = 0;

static SDL_Window* g_window = nullptr;  // claimed for the device's swapchain
static std::string g_adapterName;
static std::string g_backendName;
static std::atomic_bool g_initialized{false};
static Texture g_presentOverrideTexture;
static Sampler g_presentOverrideSampler;

// ---- a lost device ----

// A device is lost when the driver takes it away: a reset after the GPU stopped answering (Windows' TDR), a fault on
// the GPU (a read or write where nothing is mapped), or a crash in the driver or in an overlay hooked into it. Every
// object made on it is gone with it, and Vulkan does not give it back: a new device has to be made, and everything on
// it again. None of the game's own state is on the GPU (aurora makes its textures, buffers and pipelines from guest
// memory and the pipeline cache), so the game thread does that at its next frame (recover_lost_device in aurora.cpp)
// and the game goes on after a pause.
//
// Until then a command buffer that fails to submit is never retired: SDL_GPU keeps everything it used (cycled transfer
// and uniform buffers, descriptor sets) bound to it for good, so each later frame allocates new ones. Left alone, the
// process grew by about 2.5 GB a second to over 40 GB before the driver crashed it (Brawl Online board: "WHY are the
// emissary agent runs eating 22 GIGABYTES OF RAM"). A failed texture is as good a sign as a failed submit: it can come
// first (bug report #354: the presenter was 455 ms in a swapchain acquire, so the frame worker made a new presentation
// image, and that failed before any submit did).
static std::atomic<uint32_t> g_failedSubmitsInARow{0};
static std::atomic<uint32_t> g_lostGeneration{0};  // the generation whose device was lost; 0: none
static std::atomic<bool> g_quitForLostDevice{false};
static std::atomic<bool> g_testDeviceLost{false};  // AURORA_TEST_DEVICE_LOST_AFTER_SUBMITS has fired on this device

static bool names_lost_device(const char* error) {
  const std::string_view text = error != nullptr ? error : "";
  return text.find("DEVICE_LOST") != std::string_view::npos || text.find("DEVICE_REMOVED") != std::string_view::npos ||
         text.find("DEVICE_HUNG") != std::string_view::npos || text.find("DEVICE_RESET") != std::string_view::npos;
}

static void note_device_lost(const char* what, uint32_t count) {
  const uint32_t generation = g_deviceGeneration.load(std::memory_order_acquire);
  if (g_lostGeneration.exchange(generation, std::memory_order_acq_rel) == generation) {
    return;
  }
  Log.error("The graphics device is gone ({} {}): a new one is made at the next frame", count, what);
}

bool device_lost() noexcept {
  return g_lostGeneration.load(std::memory_order_acquire) == g_deviceGeneration.load(std::memory_order_acquire);
}

bool closing_for_lost_device() noexcept { return g_quitForLostDevice.load(std::memory_order_acquire); }

void close_for_lost_device(const char* why) noexcept {
  if (g_quitForLostDevice.exchange(true)) {
    return;
  }
  Log.error("The graphics device is gone and does not come back ({}): closing the game", why);
  SDL_Event quit{};
  quit.type = SDL_EVENT_QUIT;
  SDL_PushEvent(&quit);
}

// SDL's Vulkan waits give up on a GPU that finished nothing for 10 s without the driver reporting a lost device
// (AuroraSDL3Patches.cmake, "Vulkan GPU that stops answering"; Brawl Online bug report #1245). The stuck device can't
// be taken away or safely destroyed, so there is no new one: the game saves and closes. True: that is the error.
bool stopped_answering(const char* error) noexcept {
  if (error == nullptr || std::string_view(error).find("the GPU stopped answering") == std::string_view::npos) {
    return false;
  }
  close_for_lost_device("Vulkan: the GPU stopped answering");
  return true;
}

// ---- object lifetimes ----

TextureObject::~TextureObject() {
  if (handle != nullptr && g_device != nullptr && generation == g_deviceGeneration.load(std::memory_order_relaxed)) {
    SDL_ReleaseGPUTexture(g_device, handle);
  }
}
SamplerObject::~SamplerObject() {
  if (handle != nullptr && g_device != nullptr && generation == g_deviceGeneration.load(std::memory_order_relaxed)) {
    SDL_ReleaseGPUSampler(g_device, handle);
  }
}
BufferObject::~BufferObject() {
  if (handle != nullptr && g_device != nullptr && generation == g_deviceGeneration.load(std::memory_order_relaxed)) {
    SDL_ReleaseGPUBuffer(g_device, handle);
  }
}
TransferBufferObject::~TransferBufferObject() {
  if (handle != nullptr && g_device != nullptr && generation == g_deviceGeneration.load(std::memory_order_relaxed)) {
    SDL_ReleaseGPUTransferBuffer(g_device, handle);
  }
}
ShaderObject::~ShaderObject() {
  if (handle != nullptr && g_device != nullptr && generation == g_deviceGeneration.load(std::memory_order_relaxed)) {
    SDL_ReleaseGPUShader(g_device, handle);
  }
}
GraphicsPipelineObject::~GraphicsPipelineObject() {
  if (handle != nullptr && g_device != nullptr && generation == g_deviceGeneration.load(std::memory_order_relaxed)) {
    SDL_ReleaseGPUGraphicsPipeline(g_device, handle);
  }
}
ComputePipelineObject::~ComputePipelineObject() {
  if (handle != nullptr && g_device != nullptr && generation == g_deviceGeneration.load(std::memory_order_relaxed)) {
    SDL_ReleaseGPUComputePipeline(g_device, handle);
  }
}

Texture create_texture(const SDL_GPUTextureCreateInfo& info, const char* label) {
  SDL_GPUTextureCreateInfo createInfo = info;
  SDL_PropertiesID props = 0;
  if (label != nullptr) {
    props = SDL_CreateProperties();
    SDL_SetStringProperty(props, SDL_PROP_GPU_TEXTURE_CREATE_NAME_STRING, label);
    createInfo.props = props;
  }
  SDL_GPUTexture* handle = nullptr;
  if (g_testDeviceLost.load(std::memory_order_relaxed)) {
    SDL_SetError("vkQueueSubmit VK_ERROR_DEVICE_LOST (AURORA_TEST_DEVICE_LOST_AFTER_SUBMITS)");
  } else {
    handle = SDL_CreateGPUTexture(g_device, &createInfo);
  }
  if (props != 0) {
    SDL_DestroyProperties(props);
  }
  if (handle == nullptr) {
    const char* error = SDL_GetError();
    Log.error("Failed to create texture {} ({}x{}, format {}): {}", label ? label : "", info.width, info.height,
              static_cast<int>(info.format), error);
    if (names_lost_device(error)) {
      note_device_lost("failed texture", 1);
    }
    return nullptr;
  }
  auto texture = std::make_shared<TextureObject>();
  texture->handle = handle;
  texture->format = info.format;
  texture->usage = info.usage;
  texture->width = info.width;
  texture->height = info.height;
  texture->layers = info.layer_count_or_depth;
  texture->mips = info.num_levels;
  texture->samples = info.sample_count;
  return texture;
}

Texture create_texture_2d(uint32_t width, uint32_t height, SDL_GPUTextureFormat format, SDL_GPUTextureUsageFlags usage,
                          const char* label, uint32_t mips, SDL_GPUSampleCount samples) {
  const SDL_GPUTextureCreateInfo info{
      .type = SDL_GPU_TEXTURETYPE_2D,
      .format = format,
      .usage = usage,
      .width = width,
      .height = height,
      .layer_count_or_depth = 1,
      .num_levels = mips,
      .sample_count = samples,
  };
  return create_texture(info, label);
}

Sampler create_sampler(const SDL_GPUSamplerCreateInfo& info) {
  SDL_GPUSampler* handle = SDL_CreateGPUSampler(g_device, &info);
  if (handle == nullptr) {
    Log.error("Failed to create sampler: {}", SDL_GetError());
    return nullptr;
  }
  auto sampler = std::make_shared<SamplerObject>();
  sampler->handle = handle;
  return sampler;
}

Buffer create_buffer(SDL_GPUBufferUsageFlags usage, uint32_t size, const char* label) {
  SDL_GPUBufferCreateInfo info{.usage = usage, .size = size};
  SDL_PropertiesID props = 0;
  if (label != nullptr) {
    props = SDL_CreateProperties();
    SDL_SetStringProperty(props, SDL_PROP_GPU_BUFFER_CREATE_NAME_STRING, label);
    info.props = props;
  }
  SDL_GPUBuffer* handle = SDL_CreateGPUBuffer(g_device, &info);
  if (props != 0) {
    SDL_DestroyProperties(props);
  }
  if (handle == nullptr) {
    Log.error("Failed to create buffer {} ({} bytes): {}", label ? label : "", size, SDL_GetError());
    return nullptr;
  }
  auto buffer = std::make_shared<BufferObject>();
  buffer->handle = handle;
  buffer->usage = usage;
  buffer->size = size;
  return buffer;
}

TransferBuffer create_transfer_buffer(bool upload, uint32_t size) {
  const SDL_GPUTransferBufferCreateInfo info{
      .usage = upload ? SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD : SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD,
      .size = size,
  };
  SDL_GPUTransferBuffer* handle = SDL_CreateGPUTransferBuffer(g_device, &info);
  if (handle == nullptr) {
    Log.error("Failed to create transfer buffer ({} bytes): {}", size, SDL_GetError());
    return nullptr;
  }
  auto buffer = std::make_shared<TransferBufferObject>();
  buffer->handle = handle;
  buffer->size = size;
  buffer->upload = upload;
  return buffer;
}

GraphicsPipeline create_graphics_pipeline(const SDL_GPUGraphicsPipelineCreateInfo& info, const char* label) {
  SDL_GPUGraphicsPipelineCreateInfo createInfo = info;
  SDL_PropertiesID props = 0;
  if (label != nullptr) {
    props = SDL_CreateProperties();
    SDL_SetStringProperty(props, SDL_PROP_GPU_GRAPHICSPIPELINE_CREATE_NAME_STRING, label);
    createInfo.props = props;
  }
  SDL_GPUGraphicsPipeline* handle = SDL_CreateGPUGraphicsPipeline(g_device, &createInfo);
  if (props != 0) {
    SDL_DestroyProperties(props);
  }
  if (handle == nullptr) {
    const char* error = SDL_GetError();
    Log.error("Failed to create pipeline {}: {}", label ? label : "", error);
    if (names_lost_device(error)) {
      note_device_lost("failed pipeline", 1);
    }
    return nullptr;
  }
  auto pipeline = std::make_shared<GraphicsPipelineObject>();
  pipeline->handle = handle;
  return pipeline;
}

SDL_GPUSampleCount sample_count(uint32_t samples) noexcept {
  switch (samples) {
  case 2:
    return SDL_GPU_SAMPLECOUNT_2;
  case 4:
    return SDL_GPU_SAMPLECOUNT_4;
  case 8:
    return SDL_GPU_SAMPLECOUNT_8;
  default:
    return SDL_GPU_SAMPLECOUNT_1;
  }
}

uint32_t sample_count_value(SDL_GPUSampleCount samples) noexcept {
  switch (samples) {
  case SDL_GPU_SAMPLECOUNT_2:
    return 2;
  case SDL_GPU_SAMPLECOUNT_4:
    return 4;
  case SDL_GPU_SAMPLECOUNT_8:
    return 8;
  default:
    return 1;
  }
}

uint32_t format_block_size(SDL_GPUTextureFormat format) noexcept {
  switch (format) {
  case SDL_GPU_TEXTUREFORMAT_BC1_RGBA_UNORM:
  case SDL_GPU_TEXTUREFORMAT_BC2_RGBA_UNORM:
  case SDL_GPU_TEXTUREFORMAT_BC3_RGBA_UNORM:
  case SDL_GPU_TEXTUREFORMAT_BC4_R_UNORM:
  case SDL_GPU_TEXTUREFORMAT_BC5_RG_UNORM:
  case SDL_GPU_TEXTUREFORMAT_BC6H_RGB_FLOAT:
  case SDL_GPU_TEXTUREFORMAT_BC6H_RGB_UFLOAT:
  case SDL_GPU_TEXTUREFORMAT_BC7_RGBA_UNORM:
  case SDL_GPU_TEXTUREFORMAT_BC1_RGBA_UNORM_SRGB:
  case SDL_GPU_TEXTUREFORMAT_BC2_RGBA_UNORM_SRGB:
  case SDL_GPU_TEXTUREFORMAT_BC3_RGBA_UNORM_SRGB:
  case SDL_GPU_TEXTUREFORMAT_BC7_RGBA_UNORM_SRGB:
    return 4;
  default:
    return 1;
  }
}

uint32_t format_block_bytes(SDL_GPUTextureFormat format) noexcept {
  switch (format) {
  case SDL_GPU_TEXTUREFORMAT_BC1_RGBA_UNORM:
  case SDL_GPU_TEXTUREFORMAT_BC1_RGBA_UNORM_SRGB:
  case SDL_GPU_TEXTUREFORMAT_BC4_R_UNORM:
    return 8;
  case SDL_GPU_TEXTUREFORMAT_BC2_RGBA_UNORM:
  case SDL_GPU_TEXTUREFORMAT_BC3_RGBA_UNORM:
  case SDL_GPU_TEXTUREFORMAT_BC5_RG_UNORM:
  case SDL_GPU_TEXTUREFORMAT_BC6H_RGB_FLOAT:
  case SDL_GPU_TEXTUREFORMAT_BC6H_RGB_UFLOAT:
  case SDL_GPU_TEXTUREFORMAT_BC7_RGBA_UNORM:
  case SDL_GPU_TEXTUREFORMAT_BC2_RGBA_UNORM_SRGB:
  case SDL_GPU_TEXTUREFORMAT_BC3_RGBA_UNORM_SRGB:
  case SDL_GPU_TEXTUREFORMAT_BC7_RGBA_UNORM_SRGB:
    return 16;
  default:
    return SDL_GPUTextureFormatTexelBlockSize(format);
  }
}

bool is_depth_format(SDL_GPUTextureFormat format) noexcept {
  switch (format) {
  case SDL_GPU_TEXTUREFORMAT_D16_UNORM:
  case SDL_GPU_TEXTUREFORMAT_D24_UNORM:
  case SDL_GPU_TEXTUREFORMAT_D32_FLOAT:
  case SDL_GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT:
  case SDL_GPU_TEXTUREFORMAT_D32_FLOAT_S8_UINT:
    return true;
  default:
    return false;
  }
}

// ---- encoder ----

Encoder::Encoder() : m_cmd(SDL_AcquireGPUCommandBuffer(g_device)) {
  if (m_cmd == nullptr) {
    Log.error("Failed to acquire a command buffer: {}", SDL_GetError());
  }
}

Encoder::Encoder(Encoder&& rhs) noexcept : m_cmd(rhs.m_cmd), m_copy(rhs.m_copy) {
  rhs.m_cmd = nullptr;
  rhs.m_copy = nullptr;
}

Encoder& Encoder::operator=(Encoder&& rhs) noexcept {
  if (this != &rhs) {
    submit();
    m_cmd = rhs.m_cmd;
    m_copy = rhs.m_copy;
    rhs.m_cmd = nullptr;
    rhs.m_copy = nullptr;
  }
  return *this;
}

Encoder::~Encoder() { submit(); }

SDL_GPUCopyPass* Encoder::copy_pass() {
  if (m_copy == nullptr && m_cmd != nullptr) {
    m_copy = SDL_BeginGPUCopyPass(m_cmd);
  }
  return m_copy;
}

void Encoder::end_copy_pass() {
  if (m_copy != nullptr) {
    SDL_EndGPUCopyPass(m_copy);
    m_copy = nullptr;
  }
}

SDL_GPURenderPass* Encoder::begin_render_pass(const SDL_GPUColorTargetInfo* colors, uint32_t colorCount,
                                              const SDL_GPUDepthStencilTargetInfo* depth) {
  end_copy_pass();
  return SDL_BeginGPURenderPass(m_cmd, colors, colorCount, depth);
}

SDL_GPUComputePass* Encoder::begin_compute_pass(const SDL_GPUStorageTextureReadWriteBinding* textures,
                                                uint32_t textureCount,
                                                const SDL_GPUStorageBufferReadWriteBinding* buffers,
                                                uint32_t bufferCount) {
  end_copy_pass();
  return SDL_BeginGPUComputePass(m_cmd, textures, textureCount, buffers, bufferCount);
}

static void note_submit_result(bool ok) {
  if (ok) {
    g_failedSubmitsInARow.store(0, std::memory_order_relaxed);
    return;
  }
  const char* error = SDL_GetError();
  if (stopped_answering(error)) {
    return;  // each later submit fails too, until the game has closed
  }
  Log.error("Failed to submit a command buffer: {}", error);
  const uint32_t inARow = g_failedSubmitsInARow.fetch_add(1, std::memory_order_relaxed) + 1;
  if (names_lost_device(error) || inARow >= 120) {
    note_device_lost("failed submits in a row", inARow);
  }
  // The game thread makes a new device at its next frame. If that never comes (the game stuck elsewhere), the failed
  // submits must not pile up (about 2.5 GB a second): give up as before.
  if (inARow >= 3000) {
    close_for_lost_device("no new device after 3000 failed submits");
  }
}

// Test hook: AURORA_TEST_DEVICE_LOST_AFTER_SUBMITS=N reports every submit after the Nth as failed with
// VK_ERROR_DEVICE_LOST, the way a driver reset does, without resetting the GPU every other program shares. From then
// on textures fail to create too (create_texture), as they do on a lost device. It does so on each of the first
// AURORA_TEST_DEVICE_LOST_TIMES devices (default 1): the new device made after a loss counts its own N submits.
static bool test_device_lost(SDL_GPUCommandBuffer* cmd) {
  static const uint64_t after = [] {
    const char* value = std::getenv("AURORA_TEST_DEVICE_LOST_AFTER_SUBMITS");
    return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
  }();
  static const uint32_t times = [] {
    const char* value = std::getenv("AURORA_TEST_DEVICE_LOST_TIMES");
    return value != nullptr ? static_cast<uint32_t>(std::strtoul(value, nullptr, 10)) : 1u;
  }();
  static std::atomic<uint64_t> submits{0};
  static std::atomic<uint32_t> counting{1};  // the device generation `submits` counts for
  const uint32_t generation = g_deviceGeneration.load(std::memory_order_relaxed);
  if (after == 0 || generation > times) {
    return false;
  }
  if (counting.exchange(generation, std::memory_order_relaxed) != generation) {
    submits.store(0, std::memory_order_relaxed);
  }
  if (submits.fetch_add(1, std::memory_order_relaxed) < after) {
    return false;
  }
  g_testDeviceLost.store(true, std::memory_order_relaxed);
  // Submitted all the same (only reported as failed): SDL may not cancel a command buffer that acquired a swapchain
  // image, and its Direct3D 12 backend then keeps that image, so the window takes no other swapchain.
  SDL_SubmitGPUCommandBuffer(cmd);
  SDL_SetError("vkQueueSubmit VK_ERROR_DEVICE_LOST (AURORA_TEST_DEVICE_LOST_AFTER_SUBMITS)");
  return true;
}

void Encoder::submit() {
  if (m_cmd == nullptr) {
    return;
  }
  end_copy_pass();
  note_submit_result(!test_device_lost(m_cmd) && SDL_SubmitGPUCommandBuffer(m_cmd));
  m_cmd = nullptr;
}

SDL_GPUFence* Encoder::submit_with_fence() {
  if (m_cmd == nullptr) {
    return nullptr;
  }
  end_copy_pass();
  SDL_GPUFence* fence = test_device_lost(m_cmd) ? nullptr : SDL_SubmitGPUCommandBufferAndAcquireFence(m_cmd);
  note_submit_result(fence != nullptr);
  m_cmd = nullptr;
  return fence;
}

void Encoder::cancel() {
  if (m_cmd == nullptr) {
    return;
  }
  end_copy_pass();
  SDL_CancelGPUCommandBuffer(m_cmd);
  m_cmd = nullptr;
}

// Minimized on Windows, the presenter asks for no swapchain image (the client area is 0x0), so SDL's Vulkan
// backend retired nothing: about 37 MB a game frame stayed bound to finished command buffers (2.2 GB a second;
// 33 GB in 20 s), the frame worker's staging maps waited longer each frame (the game fell to 30-50 fps and its
// music stuttered), and after 15-20 s the driver lost the device (NVIDIA event 153) and crashed the game in
// nvoglv64.dll (Brawl Online board: "my prod recomp just crashed. also the music stutters when the game is in the
// background").
static std::atomic<uint64_t> g_swapchainRequests{0};

void note_swapchain_requested() noexcept { g_swapchainRequests.fetch_add(1, std::memory_order_relaxed); }

void retire_finished_work_without_present() {
  // Frame worker only. The fence is the previous such frame's: waiting for it costs nothing unless the GPU is a
  // whole frame behind, and the wait is what retires every finished command buffer.
  static SDL_GPUFence* s_fence = nullptr;
  static uint64_t s_requestsSeen = 0;
  static uint32_t s_fenceGeneration = 0;
  if (s_fenceGeneration != g_deviceGeneration.load(std::memory_order_relaxed)) {
    s_fence = nullptr;  // an old device's, gone with it (recover_lost_device)
    s_fenceGeneration = g_deviceGeneration.load(std::memory_order_relaxed);
  }
  const uint64_t requests = g_swapchainRequests.load(std::memory_order_relaxed);
  if (requests != s_requestsSeen) {
    s_requestsSeen = requests;
    // A fence goes back to SDL's pool when it is released, and the next submit resets it and signals it again: one
    // released before the GPU got to it was reset while still pending (VUID-vkResetFences-pFences-01123). The newer
    // submit then counted as finished when the older one signaled, and SDL gave its uniform and transfer buffers to
    // other work while the GPU still read them (the driver's fault report: "invalid write at 0x0"). A rollback's re-run
    // frames are never presented, and frame interpolation drops frames a GPU that is behind can't show, so this ran
    // all the time just when the GPU was several frames behind: the graphics device was lost a few seconds into
    // online matches, on Vulkan and Direct3D 12 alike (Brawl Online bug reports #354 #364 #365 #369, all since
    // v0.7.1). Released only once it has signaled; until then the next call checks it again.
    if (s_fence != nullptr && SDL_QueryGPUFence(g_device, s_fence)) {
      SDL_ReleaseGPUFence(g_device, s_fence);
      s_fence = nullptr;
    }
    return;
  }
  if (s_fence != nullptr) {
    SDL_WaitForGPUFences(g_device, true, &s_fence, 1);
    SDL_ReleaseGPUFence(g_device, s_fence);
    s_fence = nullptr;
  }
  Encoder encoder;
  s_fence = encoder.submit_with_fence();
}

void copy_texture_to_texture(Encoder& enc, const TextureObject& src, uint32_t srcX, uint32_t srcY,
                             const TextureObject& dst, uint32_t dstX, uint32_t dstY, uint32_t width, uint32_t height,
                             uint32_t srcMip, uint32_t dstMip) {
  const SDL_GPUTextureLocation from{.texture = src.handle, .mip_level = srcMip, .x = srcX, .y = srcY};
  const SDL_GPUTextureLocation to{.texture = dst.handle, .mip_level = dstMip, .x = dstX, .y = dstY};
  SDL_CopyGPUTextureToTexture(enc.copy_pass(), &from, &to, width, height, 1, false);
}

void upload_to_buffer(Encoder& enc, const TransferBufferObject& src, uint32_t srcOffset, const BufferObject& dst,
                      uint32_t dstOffset, uint32_t size) {
  const SDL_GPUTransferBufferLocation from{.transfer_buffer = src.handle, .offset = srcOffset};
  const SDL_GPUBufferRegion to{.buffer = dst.handle, .offset = dstOffset, .size = size};
  SDL_UploadToGPUBuffer(enc.copy_pass(), &from, &to, false);
}

void upload_to_texture(Encoder& enc, const TransferBufferObject& src, uint32_t srcOffset, uint32_t pixelsPerRow,
                       uint32_t rowsPerLayer, const TextureObject& dst, uint32_t x, uint32_t y, uint32_t width,
                       uint32_t height, uint32_t mip, uint32_t layer) {
  const SDL_GPUTextureTransferInfo from{
      .transfer_buffer = src.handle,
      .offset = srcOffset,
      .pixels_per_row = pixelsPerRow,
      .rows_per_layer = rowsPerLayer,
  };
  const SDL_GPUTextureRegion to{
      .texture = dst.handle,
      .mip_level = mip,
      .layer = layer,
      .x = x,
      .y = y,
      .w = width,
      .h = height,
      .d = 1,
  };
  SDL_UploadToGPUTexture(enc.copy_pass(), &from, &to, false);
}

void download_from_texture(Encoder& enc, const TextureObject& src, uint32_t x, uint32_t y, uint32_t width,
                           uint32_t height, const TransferBufferObject& dst, uint32_t dstOffset,
                           uint32_t pixelsPerRow) {
  const SDL_GPUTextureRegion from{
      .texture = src.handle,
      .x = x,
      .y = y,
      .w = width,
      .h = height,
      .d = 1,
  };
  const SDL_GPUTextureTransferInfo to{
      .transfer_buffer = dst.handle,
      .offset = dstOffset,
      .pixels_per_row = pixelsPerRow,
      .rows_per_layer = 0,
  };
  SDL_DownloadFromGPUTexture(enc.copy_pass(), &from, &to);
}

void download_from_buffer(Encoder& enc, const BufferObject& src, uint32_t srcOffset, const TransferBufferObject& dst,
                          uint32_t dstOffset, uint32_t size) {
  const SDL_GPUBufferRegion from{.buffer = src.handle, .offset = srcOffset, .size = size};
  const SDL_GPUTransferBufferLocation to{.transfer_buffer = dst.handle, .offset = dstOffset};
  SDL_DownloadFromGPUBuffer(enc.copy_pass(), &from, &to);
}

// Map fails on a lost device (Direct3D 12 maps on each call): nothing to write then (bug report #369).
static void* map_upload_buffer(const TransferBufferObject& staging) {
  void* mapped = SDL_MapGPUTransferBuffer(g_device, staging.handle, false);
  if (mapped == nullptr) {
    const char* error = SDL_GetError();
    Log.error("Failed to map an upload buffer: {}", error);
    if (names_lost_device(error)) {
      note_device_lost("failed buffer maps", 1);
    }
  }
  return mapped;
}

void write_buffer(const BufferObject& dst, uint32_t offset, const void* data, uint32_t size) {
  if (size == 0) {
    return;
  }
  auto staging = create_transfer_buffer(true, size);
  if (!staging) {
    return;
  }
  void* mapped = map_upload_buffer(*staging);
  if (mapped == nullptr) {
    return;
  }
  std::memcpy(mapped, data, size);
  SDL_UnmapGPUTransferBuffer(g_device, staging->handle);
  Encoder enc;
  upload_to_buffer(enc, *staging, 0, dst, offset, size);
  enc.submit();
}

#if defined(__APPLE__)
constexpr const char* kFailedCommandBuffers = "WiiCompiled.metal.failed_command_buffers";  // AuroraSDL3Patches.cmake
static std::atomic<uint64_t> g_failedUploads{0};  // note_failed_upload

uint64_t failed_command_buffers() noexcept {
  return static_cast<uint64_t>(SDL_GetNumberProperty(SDL_GetGlobalProperties(), kFailedCommandBuffers, 0)) +
         g_failedUploads.load(std::memory_order_relaxed);
}

bool note_failed_upload() noexcept {
  g_failedUploads.fetch_add(1, std::memory_order_relaxed);
  return true;
}

// Test hook: AURORA_TEST_LOSE_UPLOADS=N loses every Nth texture upload, as a command buffer iOS fails for want of
// memory does: the texture keeps what its memory held, and failed_command_buffers counts it. The first
// AURORA_TEST_LOSE_UPLOADS_TIMES (default 50) only.
static bool test_lose_upload() {
  static const auto number = [](const char* name, uint64_t otherwise) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::strtoull(value, nullptr, 10) : otherwise;
  };
  static const uint64_t every = number("AURORA_TEST_LOSE_UPLOADS", 0);
  static const uint64_t times = number("AURORA_TEST_LOSE_UPLOADS_TIMES", 50);
  static std::atomic<uint64_t> uploads{0};
  static std::atomic<uint64_t> lost{0};
  if (every == 0 || lost.load(std::memory_order_relaxed) >= times ||
      (uploads.fetch_add(1, std::memory_order_relaxed) + 1) % every != 0) {
    return false;
  }
  lost.fetch_add(1, std::memory_order_relaxed);
  return note_failed_upload();
}
#else
uint64_t failed_command_buffers() noexcept { return 0; }
bool note_failed_upload() noexcept { return false; }
static bool test_lose_upload() { return false; }
#endif

std::optional<uint64_t> FailedUploadWatch::take(const char* who) noexcept {
  const uint64_t failed = failed_command_buffers();
  const uint64_t now = SDL_GetTicks();
  if (failed == seen) {
    cleanTicks = now;
    return std::nullopt;
  }
  if (now - lastTicks < waitMs) {
    return std::nullopt;
  }
  waitMs = waitMs == 0 || now - lastTicks > 10000 ? 1000 : std::min<uint64_t>(waitMs * 2, 8000);
  // A command buffer may fail some time after it was submitted (a GPU that hangs is given a few seconds).
  constexpr uint64_t kInFlightMs = 3000;
  const uint64_t since = cleanTicks > kInFlightMs ? cleanTicks - kInFlightMs : 0;
#if defined(__APPLE__) && TARGET_OS_IPHONE
  Log.warn("{} GPU command buffers or uploads failed ({} MB left for the app): {} of the last {} ms made again",
           failed - seen, os_proc_available_memory() / (1024 * 1024), who, now - since);
#else
  Log.warn("{} GPU command buffers or uploads failed: {} of the last {} ms made again", failed - seen, who, now - since);
#endif
  seen = failed;
  lastTicks = now;
  cleanTicks = now;
  return since;
}

void write_texture(const TextureObject& dst, uint32_t x, uint32_t y, uint32_t width, uint32_t height, uint32_t mip,
                   uint32_t layer, const void* data, uint32_t bytesPerRow, uint32_t rowsPerLayer) {
  const uint32_t size = bytesPerRow * rowsPerLayer;
  if (size == 0 || test_lose_upload()) {
    return;
  }
  auto staging = create_transfer_buffer(true, size);
  if (!staging) {
    note_failed_upload();
    return;
  }
  void* mapped = map_upload_buffer(*staging);
  if (mapped == nullptr) {
    note_failed_upload();
    return;
  }
  std::memcpy(mapped, data, size);
  SDL_UnmapGPUTransferBuffer(g_device, staging->handle);
  const uint32_t block = format_block_size(dst.format);
  const uint32_t pixelsPerRow = bytesPerRow / format_block_bytes(dst.format) * block;
  Encoder enc;
  upload_to_texture(enc, *staging, 0, pixelsPerRow, rowsPerLayer * block, dst, x, y, width, height, mip, layer);
  enc.submit();
}

// ---- configuration ----

static std::vector<std::string> g_gfxFlags;

static bool gfx_flag(std::string_view flag) {
  return std::find(g_gfxFlags.begin(), g_gfxFlags.end(), flag) != g_gfxFlags.end();
}

// AURORA_GFX_FLAGS: comma-separated graphics debugging switches.
//   nobc       do not use BC texture compression
//   safefetch / nosafefetch   force the GPU compatibility vertex fetch on or off
//   notex      every texture samples as grey (is it geometry or texturing?)
//   uvvis      texture samples show their coordinates instead
//   dumpshaders  write every generated GX shader to <cache>/shaders
//   debug      create the device with SDL's GPU debug mode (backend validation)
//   immediate  require immediate presentation (diagnose swapchain contention)
//   dxc        Direct3D 12: DXIL from dxcompiler.dll beside the program instead of DXBC from d3dcompiler_47
static void load_gfx_flags() {
  g_gfxFlags.clear();
  const char* env = std::getenv("AURORA_GFX_FLAGS");
  if (env == nullptr) {
    return;
  }
  std::string_view rest{env};
  while (!rest.empty()) {
    const auto comma = rest.find(',');
    auto item = rest.substr(0, comma);
    while (!item.empty() && item.front() == ' ') item.remove_prefix(1);
    while (!item.empty() && item.back() == ' ') item.remove_suffix(1);
    if (!item.empty()) {
      g_gfxFlags.emplace_back(item);
    }
    rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
  }
}

static bool contains_ignore_case(std::string_view haystack, std::string_view needle) {
  if (needle.size() > haystack.size()) {
    return false;
  }
  for (size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
    size_t j = 0;
    while (j < needle.size() && std::tolower(static_cast<unsigned char>(haystack[i + j])) ==
                                    std::tolower(static_cast<unsigned char>(needle[j]))) {
      ++j;
    }
    if (j == needle.size()) {
      return true;
    }
  }
  return false;
}

// Qualcomm's Adreno drivers miscompile aurora's vertex pulling on some driver versions, and every Android
// GPU runs a vendor driver that games rarely exercise this way, so phones get the safe path.
static void choose_gpu_compat() {
  const bool qualcomm = contains_ignore_case(g_adapterName, "adreno") || contains_ignore_case(g_adapterName, "qualcomm");
#if defined(__ANDROID__)
  constexpr bool mobile = true;
#else
  constexpr bool mobile = false;
#endif
  const char* reason = nullptr;
  if (gfx_flag("nosafefetch")) {
    g_safeVertexFetch = false;
    reason = "off (debug flag)";
  } else if (gfx_flag("safefetch")) {
    g_safeVertexFetch = true;
    reason = "on (debug flag)";
  } else if (g_config.gpuCompat == AURORA_GPU_COMPAT_ON) {
    g_safeVertexFetch = true;
    reason = "on (setting)";
  } else if (g_config.gpuCompat == AURORA_GPU_COMPAT_OFF) {
    g_safeVertexFetch = false;
    reason = "off (setting)";
  } else {
    g_safeVertexFetch = qualcomm || mobile;
    reason = qualcomm ? "on (auto: Qualcomm Adreno)" : mobile ? "on (auto: mobile GPU)" : "off (auto)";
  }
  g_shaderDebug = (gfx_flag("notex") ? ShaderDebugNoTextures : 0u) |
                  (gfx_flag("uvvis") ? ShaderDebugTexCoords : 0u) |
                  (gfx_flag("dumpshaders") ? ShaderDebugDumpSource : 0u);
  Log.info("GPU compatibility vertex fetch {} on {}", reason, g_adapterName);
}

const char* adapter_name() noexcept { return g_adapterName.c_str(); }

namespace {
// What Vulkan says about the device in use: its type (integrated or not) and its memory. SDL_GPU passes on
// neither, so a separate instance reads them, matched to the device by name. Only the leading fields of
// VkPhysicalDeviceProperties and VkPhysicalDeviceMemoryProperties are read, at their fixed offsets (Vulkan 1.0
// ABI), so no Vulkan headers are needed.
struct VulkanDeviceFacts {
  bool read = false;
  bool integrated = false;
  uint64_t memoryBytes = 0;
};
VulkanDeviceFacts g_deviceFacts;

VulkanDeviceFacts read_vulkan_device_facts(const std::string& name) {
  VulkanDeviceFacts facts;
#if !defined(__APPLE__)
  if (name.empty() || !SDL_Vulkan_LoadLibrary(nullptr)) {
    return facts;
  }
  using PFN_GetInstanceProcAddr = void* (*)(void*, const char*);
  const auto getInstanceProc = reinterpret_cast<PFN_GetInstanceProcAddr>(SDL_Vulkan_GetVkGetInstanceProcAddr());
  using PFN_CreateInstance = int32_t (*)(const void*, const void*, void**);
  using PFN_DestroyInstance = void (*)(void*, const void*);
  using PFN_EnumerateDevices = int32_t (*)(void*, uint32_t*, void**);
  using PFN_GetDeviceInfo = void (*)(void*, void*);
  const auto createInstance =
      getInstanceProc ? reinterpret_cast<PFN_CreateInstance>(getInstanceProc(nullptr, "vkCreateInstance")) : nullptr;
  if (createInstance != nullptr) {
    struct {
      uint32_t sType = 1;  // VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
      const void* pNext = nullptr;
      uint32_t flags = 0;
      const void* pApplicationInfo = nullptr;
      uint32_t enabledLayerCount = 0;
      const char* const* ppEnabledLayerNames = nullptr;
      uint32_t enabledExtensionCount = 0;
      const char* const* ppEnabledExtensionNames = nullptr;
    } createInfo;
    void* instance = nullptr;
    if (createInstance(&createInfo, nullptr, &instance) == 0 && instance != nullptr) {
      const auto destroy = reinterpret_cast<PFN_DestroyInstance>(getInstanceProc(instance, "vkDestroyInstance"));
      const auto enumerate =
          reinterpret_cast<PFN_EnumerateDevices>(getInstanceProc(instance, "vkEnumeratePhysicalDevices"));
      const auto properties =
          reinterpret_cast<PFN_GetDeviceInfo>(getInstanceProc(instance, "vkGetPhysicalDeviceProperties"));
      const auto memory =
          reinterpret_cast<PFN_GetDeviceInfo>(getInstanceProc(instance, "vkGetPhysicalDeviceMemoryProperties"));
      uint32_t count = 0;
      if (enumerate != nullptr && properties != nullptr && memory != nullptr &&
          enumerate(instance, &count, nullptr) == 0 && count > 0) {
        std::vector<void*> devices(count);
        if (enumerate(instance, &count, devices.data()) >= 0) {
          for (uint32_t i = 0; i < count; ++i) {
            // VkPhysicalDeviceProperties: apiVersion, driverVersion, vendorID, deviceID, deviceType, deviceName[256].
            alignas(16) unsigned char props[2048]{};
            properties(devices[i], props);
            uint32_t type = 0;
            std::memcpy(&type, props + 16, sizeof(type));
            const char* deviceName = reinterpret_cast<const char*>(props + 20);
            if (std::string_view(deviceName, strnlen(deviceName, 256)) != name) {
              continue;
            }
            // VkPhysicalDeviceMemoryProperties: memoryTypeCount, memoryTypes[32] (8 bytes each), memoryHeapCount,
            // then memoryHeaps[16] at 264 (VkDeviceSize size, flags: 16 bytes each).
            alignas(16) unsigned char mem[1024]{};
            memory(devices[i], mem);
            uint32_t heapCount = 0;
            std::memcpy(&heapCount, mem + 260, sizeof(heapCount));
            for (uint32_t h = 0; h < std::min<uint32_t>(heapCount, 16); ++h) {
              uint64_t size = 0;
              uint32_t flags = 0;
              std::memcpy(&size, mem + 264 + h * 16, sizeof(size));
              std::memcpy(&flags, mem + 264 + h * 16 + 8, sizeof(flags));
              if ((flags & 1u) != 0) {  // VK_MEMORY_HEAP_DEVICE_LOCAL_BIT
                facts.memoryBytes = std::max(facts.memoryBytes, size);
              }
            }
            facts.integrated = type == 1;  // VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
            facts.read = true;
            break;
          }
        }
      }
      if (destroy != nullptr) {
        destroy(instance, nullptr);
      }
    }
  }
  SDL_Vulkan_UnloadLibrary();
#else
  (void)name;
#endif
  return facts;
}

// Direct3D 12's device, from DXGI's list of adapters, matched by the name SDL_GPU gives (the adapter's
// description). DXGI has no device type: an adapter with at most 512 MiB of its own memory is a processor's
// graphics (Intel's report 128 MiB, AMD's 512 at most). The memory is the adapter's own, as Vulkan's device-local
// heap is for a graphics card.
VulkanDeviceFacts read_dxgi_device_facts(const std::string& name) {
  VulkanDeviceFacts facts;
#if defined(_WIN32)
  facts.read = system_info::dxgi_adapter_memory(name, facts.memoryBytes);
  facts.integrated = facts.read && facts.memoryBytes <= (uint64_t{512} << 20);
#else
  (void)name;
#endif
  return facts;
}
} // namespace

bool adapter_integrated() noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
  return true;  // Apple silicon: one memory for CPU and GPU
#else
  return g_deviceFacts.integrated;
#endif
}

uint64_t adapter_memory_bytes() noexcept { return g_deviceFacts.memoryBytes; }

const char* backend_name() noexcept { return g_backendName.c_str(); }

namespace {
struct RenderTargetSize {
  uint32_t width;
  uint32_t height;
};

RenderTargetSize clamp_render_target_size(uint32_t width, uint32_t height) noexcept {
  const uint32_t maxDimension = g_graphicsConfig.maxTextureDimension2D;
  if (width == 0 || height == 0 || maxDimension == 0 || (width <= maxDimension && height <= maxDimension)) {
    return {width, height};
  }
  // Keep the requested aspect while fitting both axes inside the maximum 2D texture size.
  if (width > maxDimension) {
    height = std::max(1u, static_cast<uint32_t>((static_cast<uint64_t>(height) * maxDimension) / width));
    width = maxDimension;
  }
  if (height > maxDimension) {
    width = std::max(1u, static_cast<uint32_t>((static_cast<uint64_t>(width) * maxDimension) / height));
    height = maxDimension;
  }
  return {width, height};
}

RenderTargetSize clamp_frame_buffer_size(uint32_t width, uint32_t height) noexcept {
  const auto adapterClamped = clamp_render_target_size(width, height);
  const auto budgeted = render_size_limits::fit_framebuffer_to_budget(adapterClamped.width, adapterClamped.height,
                                                                      g_graphicsConfig.maxTextureDimension2D);
  return {budgeted.width, budgeted.height};
}

// NSMBW: V-Sync is a setting, off by default. Off, the guest paces itself and presents never wait
// (Immediate, else Mailbox). On, the runtime runs the game's VI clock at a whole fraction of the display's
// refresh (runtime/src/hle/vi.cpp), so presents land one per k vblanks and never queue up.
std::atomic<bool> g_vsyncEnabled{false};
std::atomic<int> g_vsyncRequest{-1};

SDL_GPUPresentMode best_present_mode() {
  const auto supports = [](SDL_GPUPresentMode mode) {
    return g_window != nullptr && SDL_WindowSupportsGPUPresentMode(g_device, g_window, mode);
  };
  if (gfx_flag("immediate")) {
    ASSERT(!g_vsyncEnabled.load(std::memory_order_acquire), "Immediate presentation requires V-Sync off");
    ASSERT(supports(SDL_GPU_PRESENTMODE_IMMEDIATE), "Swapchain does not support requested Immediate presentation");
    return SDL_GPU_PRESENTMODE_IMMEDIATE;
  }
  if (g_vsyncEnabled.load(std::memory_order_acquire)) {
    // Mailbox: no tearing, and a frame waiting for the screen is replaced by a newer one instead of queueing behind
    // it, so a hitch's catch-up frames never pile up as delay (Fifo's queue holds up to the swapchain's images).
    // AURORA_GFX_FLAGS=fifo keeps Fifo (measurements).
    // Not under gamescope (SteamOS Game Mode, a Steam Machine or Deck): its WSI layer reports Mailbox to the
    // compositor as an async present, which tears like Immediate whenever Steam's Allow Tearing is on (wlserver.cpp
    // wlserver_surface_is_async); only Fifo waits for vblank there (Brawl Online bug #748: V-Sync on still tore on
    // a 60 Hz TV). The layer is active only when GAMESCOPE_WAYLAND_DISPLAY is set.
    static const bool underGamescope = [] {
      const char* display = std::getenv("GAMESCOPE_WAYLAND_DISPLAY");
      const bool set = display != nullptr && display[0] != '\0';
      if (set) Log.info("V-Sync: Fifo under gamescope (its Mailbox tears)");
      return set;
    }();
    if (!gfx_flag("fifo") && !underGamescope && supports(SDL_GPU_PRESENTMODE_MAILBOX)) {
      return SDL_GPU_PRESENTMODE_MAILBOX;
    }
    return SDL_GPU_PRESENTMODE_VSYNC;
  }
  if (supports(SDL_GPU_PRESENTMODE_IMMEDIATE)) {
    return SDL_GPU_PRESENTMODE_IMMEDIATE;
  }
  if (supports(SDL_GPU_PRESENTMODE_MAILBOX)) {
    return SDL_GPU_PRESENTMODE_MAILBOX;
  }
  Log.warn("Swapchain supports neither Immediate nor Mailbox; presentation is capped at the display refresh rate.");
  return SDL_GPU_PRESENTMODE_VSYNC;
}

Sampler linear_clamp_sampler() {
  constexpr SDL_GPUSamplerCreateInfo info{
      .min_filter = SDL_GPU_FILTER_LINEAR,
      .mag_filter = SDL_GPU_FILTER_LINEAR,
      .mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_LINEAR,
      .address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
      .address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
      .address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
      .min_lod = 0.f,
      .max_lod = 1000.f,
  };
  return create_sampler(info);
}
} // namespace

TextureWithSampler create_render_texture(uint32_t width, uint32_t height, bool multisampled) {
  const auto size = clamp_render_target_size(width, height);
  if (width == 0 || height == 0) {
    Log.fatal("Invalid render texture size! {}x{}, multisampled {}", width, height, multisampled);
  }
  const uint32_t samples = multisampled ? g_graphicsConfig.msaaSamples : 1;
  // SDL_GPU cannot sample a multisampled texture; it is resolved into a single-sampled one first.
  const SDL_GPUTextureUsageFlags usage =
      SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | (samples == 1 ? SDL_GPU_TEXTUREUSAGE_SAMPLER : 0);
  return {
      .texture = create_texture_2d(size.width, size.height, g_graphicsConfig.surfaceFormat, usage, "Render texture", 1,
                                   sample_count(samples)),
      .sampler = linear_clamp_sampler(),
  };
}

static TextureWithSampler create_depth_texture(uint32_t width, uint32_t height) {
  const auto size = clamp_render_target_size(width, height);
  const uint32_t samples = g_graphicsConfig.msaaSamples;
  const SDL_GPUTextureUsageFlags usage =
      SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET | (samples == 1 ? SDL_GPU_TEXTUREUSAGE_SAMPLER : 0);
  return {
      .texture = create_texture_2d(size.width, size.height, g_graphicsConfig.depthFormat, usage, "Depth texture", 1,
                                   sample_count(samples)),
      .sampler = linear_clamp_sampler(),
  };
}

const TextureWithSampler& present_source() noexcept {
  return g_graphicsConfig.msaaSamples > 1 ? g_frameBufferResolved : g_frameBuffer;
}

PresentSource current_present_source() noexcept {
  if (g_presentOverrideTexture) {
    return {.texture = g_presentOverrideTexture, .sampler = g_presentOverrideSampler};
  }
  return {.texture = present_source().texture, .sampler = present_source().sampler};
}

void set_present_source_override(Texture texture, Sampler sampler) noexcept {
  g_presentOverrideTexture = std::move(texture);
  g_presentOverrideSampler = std::move(sampler);
}

void clear_present_source_override() noexcept {
  g_presentOverrideTexture = {};
  g_presentOverrideSampler = {};
}

Viewport calculate_present_viewport_for_aspect(uint32_t surface_width, uint32_t surface_height,
                                               float content_aspect) noexcept {
  if (surface_width == 0 || surface_height == 0 || !(content_aspect > 0.f)) {
    return {};
  }
  uint32_t viewport_width = surface_width;
  uint32_t viewport_height = std::min<uint32_t>(
      surface_height, std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(static_cast<double>(viewport_width) *
                                                                               static_cast<double>(1.f / content_aspect)))));
  if (viewport_height == surface_height) {
    viewport_width = std::min<uint32_t>(
        surface_width, std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(static_cast<double>(viewport_height) *
                                                                                static_cast<double>(content_aspect)))));
  }
  return {
      .left = static_cast<float>((surface_width - viewport_width) / 2),
      .top = static_cast<float>((surface_height - viewport_height) / 2),
      .width = static_cast<float>(viewport_width),
      .height = static_cast<float>(viewport_height),
      .znear = 0.f,
      .zfar = 1.f,
  };
}

Viewport calculate_present_viewport(uint32_t surface_width, uint32_t surface_height, uint32_t content_width,
                                    uint32_t content_height) noexcept {
  if (content_width == 0 || content_height == 0) {
    return {};
  }
  return calculate_present_viewport_for_aspect(surface_width, surface_height,
                                               static_cast<float>(content_width) / static_cast<float>(content_height));
}

// EFB -> XFB copy: a full-screen triangle sampling the source.
static void create_copy_pipeline() {
  shader::Interface vs{.stage = SDL_GPU_SHADERSTAGE_VERTEX, .varyings = {{"vec2", "uv"}}};
  constexpr std::string_view vsBody = R"(
  vec2 p = vidx == 0u ? vec2(-1.0, 1.0) : (vidx == 1u ? vec2(-1.0, -3.0) : vec2(3.0, 1.0));
  vec2 uv = vidx == 0u ? vec2(0.0, 0.0) : (vidx == 1u ? vec2(0.0, 2.0) : vec2(2.0, 0.0));
  out_pos = vec4(p, 0.0, 1.0);
  vout.uv = uv;)";
  shader::Interface fs{
      .stage = SDL_GPU_SHADERSTAGE_FRAGMENT,
      .textures = {{"efb_texture"}},
      .varyings = {{"vec2", "uv"}},
  };
  constexpr std::string_view fsBody = R"(
  vec4 color = SAMPLE(efb_texture, vin.uv);
  out_color = vec4(color.rgb, 1.0);)";
  const auto vertex = shader::create(vs, {}, vsBody, "XFB copy vertex");
  const auto fragment = shader::create(fs, {}, fsBody, "XFB copy fragment");
  if (!vertex || !fragment) {
    return;
  }
  const SDL_GPUColorTargetDescription colorTarget{.format = g_graphicsConfig.surfaceFormat};
  const SDL_GPUGraphicsPipelineCreateInfo info{
      .vertex_shader = vertex->handle,
      .fragment_shader = fragment->handle,
      .primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST,
      .rasterizer_state = {.fill_mode = SDL_GPU_FILLMODE_FILL, .cull_mode = SDL_GPU_CULLMODE_NONE},
      .target_info = {.color_target_descriptions = &colorTarget, .num_color_targets = 1},
  };
  g_CopyPipeline = create_graphics_pipeline(info, "XFB copy pipeline");

  // The same copy with the player's picture adjustments: contrast-adaptive sharpening over the four nearest
  // neighbours (on the coarser of the picture's and the screen's pixel grids), then brightness, contrast and
  // vibrance (saturation that lifts dull colours more than vivid ones), in the game's own gamma space.
  shader::Interface pictureFs{
      .stage = SDL_GPU_SHADERSTAGE_FRAGMENT,
      .uniforms = {{"adjust", "vec4 params; vec4 texel;"}},
      .textures = {{"efb_texture"}},
      .varyings = {{"vec2", "uv"}},
  };
  constexpr std::string_view pictureBody = R"(
  vec3 e = SAMPLE(efb_texture, vin.uv).rgb;
  vec3 color = e;
  float sharpening = adjust.params.x;
  if (sharpening > 0.0) {
    vec2 dx = vec2(adjust.texel.x, 0.0);
    vec2 dy = vec2(0.0, adjust.texel.y);
    vec3 b = SAMPLE(efb_texture, vin.uv - dy).rgb;
    vec3 d = SAMPLE(efb_texture, vin.uv - dx).rgb;
    vec3 f = SAMPLE(efb_texture, vin.uv + dx).rgb;
    vec3 h = SAMPLE(efb_texture, vin.uv + dy).rgb;
    vec3 mn = min(min(min(b, d), min(e, f)), h);
    vec3 mx = max(max(max(b, d), max(e, f)), h);
    vec3 amp = sqrt(clamp(min(mn, vec3(1.0) - mx) / max(mx, vec3(0.0001)), vec3(0.0), vec3(1.0)));
    vec3 w = amp * (-1.0 / mix(8.0, 5.0, sharpening));
    color = clamp((b * w + d * w + f * w + h * w + e) / (vec3(1.0) + 4.0 * w), vec3(0.0), vec3(1.0));
  }
  color = color * adjust.params.y;
  color = (color - vec3(0.5)) * adjust.params.z + vec3(0.5);
  float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
  float saturation = clamp(max(color.r, max(color.g, color.b)) - min(color.r, min(color.g, color.b)), 0.0, 1.0);
  float vibrance = adjust.params.w - 1.0;
  float amount = sel(1.0 + vibrance * (1.0 - saturation), 1.0 + vibrance, vibrance < 0.0);
  color = mix(vec3(luma), color, amount);
  out_color = vec4(clamp(color, vec3(0.0), vec3(1.0)), 1.0);)";
  const auto pictureFragment = shader::create(pictureFs, {}, pictureBody, "Picture adjust fragment");
  if (!pictureFragment) {
    return;
  }
  SDL_GPUGraphicsPipelineCreateInfo pictureInfo = info;
  pictureInfo.fragment_shader = pictureFragment->handle;
  g_PicturePipeline = create_graphics_pipeline(pictureInfo, "Picture adjust pipeline");

  // The CRT filter: the picture as a cathode-ray tube would show it, in one pass at the screen's own pixels. The
  // same steps as the CRT shaders thought closest to a real tube (crt-guest-advanced, CRT-Royale, Sony Megatron,
  // Lottes), in the order the signal meets them:
  //  1. The video signal's bandwidth, in the game's gamma space (the cable carries the gamma-encoded picture): each
  //     scan line is the picture filtered across, luma and chroma (YIQ) apart. Mode 1, a consumer TV on the Wii's
  //     own AV cable (composite, 480i): luma a little soft, colour much softer (its colour bleed). Mode 2, a studio
  //     monitor (PVM) on component, 480p: sharp, the same for every channel.
  //  2. The tube's gamma (2.4) to light.
  //  3. The electron beam: each line a Gaussian whose width grows with its brightness (brighter lines bloom into
  //     the dark gap, darker ones stay thin), its light kept (energy-normalized), so a flat field stays as bright.
  //     On the TV the beam is wide (480i's fields interleave: lines barely show); on the monitor the gaps show.
  //  4. The phosphor mask at the screen's pixels: a slot mask on the TV, an aperture grille on the monitor; RGB
  //     triads 3 pixels wide on a picture 1300 pixels tall or more, magenta/green pairs 2 wide below that. The
  //     light the mask takes is given back (a boost by its mean) and what passes white spills into the other
  //     channels, as a bright phosphor glows over its neighbours.
  //  5. The TV's glass: gently curved, rounded corners, a little darker toward them. The monitor stays flat.
  //  6. The screen's gamma (2.2) back, then the player's brightness, contrast and vibrance (sharpening is off).
  // The number of scan lines is the game's own (480; fewer when it renders below 480 lines); on a screen with
  // under 3 pixels a line, thin lines would beat against the pixel rows, so the beam stays wider there.
  shader::Interface crtFs{
      .stage = SDL_GPU_SHADERSTAGE_FRAGMENT,
      .uniforms = {{"crt", "vec4 mode; vec4 view; vec4 adjust;"}},
      .textures = {{"efb_texture"}},
      .varyings = {{"vec2", "uv"}},
  };
  constexpr std::string_view crtBody = R"(
  bool tv = crt.mode.x < 1.5;
  float lines = crt.mode.y;
  float cols = crt.mode.z;
  vec2 view = crt.view.xy;
  vec2 texel = crt.view.zw;
  vec2 uv = vin.uv;
  float edge = 1.0;
  if (tv) {
    vec2 c = uv * 2.0 - vec2(1.0);
    c = c * (vec2(1.0) + vec2(0.030, 0.045) * c.yx * c.yx);
    uv = c * 0.5 + vec2(0.5);
    vec2 hv = view * 0.5;
    float radius = 0.035 * view.y;
    vec2 q = abs(c) * hv - (hv - vec2(radius));
    float dist = length(max(q, vec2(0.0))) - radius;
    float v = dot(c * c, vec2(0.5));
    edge = clamp(0.5 - dist, 0.0, 1.0) * (1.0 - 0.18 * v * v);
  }
  float y = uv.y * lines - 0.5;
  float base = floor(y);
  float f = y - base;
  float dx = 1.0 / cols;
  float sub = 0.25 / lines;
  float sigY = sel(0.35, 0.60, tv);
  float sigC = sel(0.35, 1.70, tv);
  float reach = sel(1.0, 3.0, tv);
  float density = view.y / lines;
  float sMax = sel(0.34, 0.60, tv);
  float sMin = mix(sMax, sel(0.18, 0.42, tv), clamp((density - 1.5) / 1.5, 0.0, 1.0));
  vec3 light = vec3(0.0);
  for (int j = 0; j < 2; j++) {
    float vy = clamp((base + float(j) + 0.5) / lines, 0.5 * texel.y, 1.0 - 0.5 * texel.y);
    float accY = 0.0;
    vec2 accC = vec2(0.0);
    float wy = 0.0;
    float wc = 0.0;
    for (int k = -3; k <= 3; k++) {
      float t = float(k);
      if (abs(t) > reach) {
        continue;
      }
      float gy = exp2(-0.7213 * t * t / (sigY * sigY));
      float gc = exp2(-0.7213 * t * t / (sigC * sigC));
      float px = clamp(uv.x + t * dx, 0.5 * texel.x, 1.0 - 0.5 * texel.x);
      vec3 s = 0.5 * (SAMPLE(efb_texture, vec2(px, max(vy - sub, 0.5 * texel.y))).rgb +
                      SAMPLE(efb_texture, vec2(px, min(vy + sub, 1.0 - 0.5 * texel.y))).rgb);
      accY = accY + gy * dot(s, vec3(0.299, 0.587, 0.114));
      accC = accC + gc * vec2(dot(s, vec3(0.596, -0.274, -0.322)), dot(s, vec3(0.211, -0.523, 0.312)));
      wy = wy + gy;
      wc = wc + gc;
    }
    float lum = accY / wy;
    vec2 iq = accC / wc;
    vec3 rgb = vec3(lum + 0.956 * iq.x + 0.621 * iq.y, lum - 0.272 * iq.x - 0.647 * iq.y,
                    lum - 1.106 * iq.x + 1.703 * iq.y);
    vec3 lin = pow(clamp(rgb, vec3(0.0), vec3(1.0)), vec3(2.4));
    float d = sel(f, 1.0 - f, j == 1);
    vec3 sigma = mix(vec3(sMin), vec3(sMax), sqrt(lin));
    light = light + lin * exp2(vec3(-0.7213 * d * d) / (sigma * sigma)) / (sigma * 2.5066);
  }
  float px = floor(frag_pos.x);
  float py = floor(frag_pos.y);
  bool fine = view.y < 1300.0;
  float period = sel(3.0, 2.0, fine);
  float phase = px - period * floor(px / period);
  vec3 pattern = sel(sel(sel(vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 0.0), phase < 1.5), vec3(1.0, 0.0, 0.0), phase < 0.5),
                     sel(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 1.0), phase < 0.5), fine);
  float patternMean = sel(1.0 / 3.0, 0.5, fine);
  if (tv) {
    float rows = sel(4.0, 3.0, fine);
    float triad = floor(px / period);
    float shift = (triad - 2.0 * floor(triad * 0.5)) * floor(rows * 0.5);
    float row = (py + shift) - rows * floor((py + shift) / rows);
    pattern = sel(pattern, vec3(0.0), row < 0.5);
    patternMean = patternMean * (rows - 1.0) / rows;
  }
  float strength = sel(0.45, 0.30, tv);
  vec3 m = mix(vec3(1.0), pattern, strength);
  vec3 color = light * m / mix(1.0, patternMean, strength);
  vec3 over = max(color - vec3(1.0), vec3(0.0));
  color = min(color, vec3(1.0));
  color = min(color + vec3(0.2 * (over.r + over.g + over.b)), vec3(1.0));
  color = pow(color, vec3(1.0 / 2.2)) * edge;
  color = color * crt.adjust.x;
  color = (color - vec3(0.5)) * crt.adjust.y + vec3(0.5);
  float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
  float saturation = clamp(max(color.r, max(color.g, color.b)) - min(color.r, min(color.g, color.b)), 0.0, 1.0);
  float vibrance = crt.adjust.z - 1.0;
  float amount = sel(1.0 + vibrance * (1.0 - saturation), 1.0 + vibrance, vibrance < 0.0);
  color = mix(vec3(luma), color, amount);
  out_color = vec4(clamp(color, vec3(0.0), vec3(1.0)), 1.0);)";
  const auto crtFragment = shader::create(crtFs, {}, crtBody, "CRT filter fragment");
  if (!crtFragment) {
    return;
  }
  SDL_GPUGraphicsPipelineCreateInfo crtInfo = info;
  crtInfo.fragment_shader = crtFragment->handle;
  g_CrtPipeline = create_graphics_pipeline(crtInfo, "CRT filter pipeline");

  // Locals Mode: a still of a room (rendered offline) with the game on its CRT, in one pass over the whole window,
  // in linear light. The window's pixel -> the still through a homography (cover fit plus the seat's slight sway, a
  // camera turning in place), so the room, the glass's coverage, the screen's light on the room and the glass's own
  // UVs all move together. The room gets the light a white screen throws on it times the picture's mean colour; on
  // the glass, the picture as the TV filter's consumer set shows it (the AV cable's bandwidth, the beam, no phosphor
  // mask: the screen is a few hundred pixels tall here, a mask would only beat against them), with a little
  // halation (an even glow of the picture's mean), added to the glass's own reflections. Film grain last, a trace.
  shader::Interface localsFs{
      .stage = SDL_GPU_SHADERSTAGE_FRAGMENT,
      .uniforms = {{"locals", "vec4 h0; vec4 h1; vec4 h2; vec4 pic; vec4 look; vec4 src; vec4 adjust;"}},
      .textures = {{"efb_texture"}, {"room_texture"}, {"light_texture"}, {"glass_texture"}},
      .varyings = {{"vec2", "uv"}},
  };
  constexpr std::string_view localsHelpers = R"(
float srgb_encode(float c) { return sel(1.055 * pow(max(c, 0.0031308), 1.0 / 2.4) - 0.055, c * 12.92, c < 0.0031308); }
)";
  constexpr std::string_view localsBody = R"(
  vec3 sp = vec3(vin.uv, 1.0);
  vec2 s = vec2(dot(locals.h0.xyz, sp), dot(locals.h1.xyz, sp)) / dot(locals.h2.xyz, sp);
  vec4 room = SAMPLE(room_texture, s);
  vec3 spill = SAMPLE(light_texture, s).rgb;
  vec4 glass = SAMPLE(glass_texture, s);
  // The glass's reflections as rendered (a dark tube) veil a lit picture more than a camera sees them: half.
  vec3 col = room.rgb * (1.0 - 0.3 * room.a);
  vec2 texel = locals.src.xy;
  // The picture's mean colour (linear, 12 taps): the light it throws on the room, and its glow inside the glass.
  vec3 mean = vec3(0.0);
  if (max(spill.r, max(spill.g, spill.b)) > 0.0002 || room.a > 0.002) {
    for (int i = 0; i < 4; i++) {
      for (int j = 0; j < 3; j++) {
        vec3 g = SAMPLE_LEVEL(efb_texture, vec2((float(i) + 0.5) * 0.25, (float(j) + 0.5) / 3.0), 0.0).rgb;
        mean = mean + g * g;
      }
    }
    mean = mean / 12.0;
    col = col + spill * (1.0 - room.a) * mean * locals.look.x;  // the room, not the glass that lights it
  }
  if (room.a > 0.002) {
    float lines = locals.pic.z;
    float cols = locals.pic.w;
    vec2 uv = vec2((glass.x - 0.5) * locals.pic.x + 0.5, (0.5 - glass.y) * locals.pic.y + 0.5);
    vec2 inner = (vec2(0.5) - abs(uv - vec2(0.5))) * vec2(cols, lines);
    float inside = clamp(min(inner.x, inner.y) + 0.5, 0.0, 1.0);
    float y = uv.y * lines - 0.5;
    float base = floor(y);
    float f = y - base;
    float dx = 1.0 / cols;
    float density = locals.src.z;
    float sMax = 0.60;
    float sMin = mix(sMax, 0.42, clamp((density - 1.5) / 1.5, 0.0, 1.0));
    vec3 light = vec3(0.0);
    for (int j = 0; j < 2; j++) {
      float vy = clamp((base + float(j) + 0.5) / lines, 0.5 * texel.y, 1.0 - 0.5 * texel.y);
      float accY = 0.0;
      vec2 accC = vec2(0.0);
      float wy = 0.0;
      float wc = 0.0;
      for (int k = -3; k <= 3; k++) {
        float t = float(k);
        float gy = exp2(-0.7213 * t * t / 0.36);
        float gc = exp2(-0.7213 * t * t / 2.89);
        float px = clamp(uv.x + t * dx, 0.5 * texel.x, 1.0 - 0.5 * texel.x);
        vec3 c = SAMPLE_LEVEL(efb_texture, vec2(px, vy), 0.0).rgb;
        accY = accY + gy * dot(c, vec3(0.299, 0.587, 0.114));
        accC = accC + gc * vec2(dot(c, vec3(0.596, -0.274, -0.322)), dot(c, vec3(0.211, -0.523, 0.312)));
        wy = wy + gy;
        wc = wc + gc;
      }
      float lum = accY / wy;
      vec2 iq = accC / wc;
      vec3 rgb = vec3(lum + 0.956 * iq.x + 0.621 * iq.y, lum - 0.272 * iq.x - 0.647 * iq.y,
                      lum - 1.106 * iq.x + 1.703 * iq.y);
      rgb = clamp(rgb, vec3(0.0), vec3(1.0)) * locals.adjust.x;
      rgb = (rgb - vec3(0.5)) * locals.adjust.y + vec3(0.5);
      float luma = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
      float saturation = clamp(max(rgb.r, max(rgb.g, rgb.b)) - min(rgb.r, min(rgb.g, rgb.b)), 0.0, 1.0);
      float vibrance = locals.adjust.z - 1.0;
      rgb = mix(vec3(luma), rgb, sel(1.0 + vibrance * (1.0 - saturation), 1.0 + vibrance, vibrance < 0.0));
      vec3 lin = pow(clamp(rgb, vec3(0.0), vec3(1.0)), vec3(2.4));
      float d = sel(f, 1.0 - f, j == 1);
      vec3 sigma = mix(vec3(sMin), vec3(sMax), sqrt(lin));
      light = light + lin * exp2(vec3(-0.7213 * d * d) / (sigma * sigma)) / (sigma * 2.5066);
    }
    // Halation: the light the glass scatters, as an even glow of the picture's mean (point taps around the pixel
    // would draw faint copies of the picture on a dark screen).
    col = col + room.a * inside * (light + mean * 0.048) * locals.look.y;
  }
  vec2 p = floor(frag_pos.xy) + vec2(locals.look.w * 5.588238, locals.look.w * 3.123451);
  float n = fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
  vec3 enc = vec3(srgb_encode(col.r), srgb_encode(col.g), srgb_encode(col.b));
  enc = enc + vec3((n - 0.5) * locals.look.z);
  out_color = vec4(clamp(enc, vec3(0.0), vec3(1.0)), 1.0);)";
  const auto localsFragment = shader::create(localsFs, localsHelpers, localsBody, "Locals Mode fragment");
  if (!localsFragment) {
    return;
  }
  SDL_GPUGraphicsPipelineCreateInfo localsInfo = info;
  localsInfo.fragment_shader = localsFragment->handle;
  g_LocalsPipeline = create_graphics_pipeline(localsInfo, "Locals Mode pipeline");
}

void draw_copy(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const Texture& source, const Sampler& sampler) {
  (void)cmd;
  if (!g_CopyPipeline || !source || !sampler) {
    return;
  }
  SDL_BindGPUGraphicsPipeline(pass, g_CopyPipeline->handle);
  const SDL_GPUTextureSamplerBinding binding{.texture = source->handle, .sampler = sampler->handle};
  SDL_BindGPUFragmentSamplers(pass, 0, &binding, 1);
  SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
}

void draw_present_picture(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const Texture& source,
                          const Sampler& sampler, float width, float height) {
  const PictureAdjust adjust = picture_adjust();
  if (adjust.neutral() || !g_PicturePipeline || !source || !sampler || width < 1.f || height < 1.f) {
    draw_copy(cmd, pass, source, sampler);
    return;
  }
  if (adjust.crt != 0 && g_CrtPipeline) {
    const float sourceWidth = static_cast<float>(std::max<uint32_t>(source->width, 1));
    const float sourceHeight = static_cast<float>(std::max<uint32_t>(source->height, 1));
    const float lines = std::min(sourceHeight, 480.f);
    struct {
      float mode[4];
      float view[4];
      float adjust[4];
    } crt{
        {adjust.crt == 2 ? 2.f : 1.f, lines, lines * sourceWidth / sourceHeight, 0.f},
        {width, height, 1.f / sourceWidth, 1.f / sourceHeight},
        {adjust.brightness, adjust.contrast, adjust.vibrance, 0.f},
    };
    SDL_BindGPUGraphicsPipeline(pass, g_CrtPipeline->handle);
    SDL_PushGPUFragmentUniformData(cmd, 0, &crt, sizeof(crt));
    const SDL_GPUTextureSamplerBinding binding{.texture = source->handle, .sampler = sampler->handle};
    SDL_BindGPUFragmentSamplers(pass, 0, &binding, 1);
    SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
    return;
  }
  struct {
    float params[4];
    float texel[4];
  } uniforms{
      {std::clamp(adjust.sharpening, 0.f, 1.f), adjust.brightness, adjust.contrast, adjust.vibrance},
      {1.f / std::min(width, static_cast<float>(source->width)),
       1.f / std::min(height, static_cast<float>(source->height)), 0.f, 0.f},
  };
  SDL_BindGPUGraphicsPipeline(pass, g_PicturePipeline->handle);
  SDL_PushGPUFragmentUniformData(cmd, 0, &uniforms, sizeof(uniforms));
  const SDL_GPUTextureSamplerBinding binding{.texture = source->handle, .sampler = sampler->handle};
  SDL_BindGPUFragmentSamplers(pass, 0, &binding, 1);
  SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
}

// Locals Mode's scene: the CPU copy (kept for a new device after a lost one) and its GPU textures.
namespace {
struct LocalsScene {
  std::vector<uint8_t> room;   // RGBA8
  std::vector<uint8_t> light;  // RGBA8
  std::vector<uint8_t> glass;  // RGBA8, UVs packed in 16 bits each
  uint32_t roomWidth = 0, roomHeight = 0, lightWidth = 0, lightHeight = 0, glassWidth = 0, glassHeight = 0;
  float glassRows = 0.f;  // the share of the still's rows the glass covers (its on-screen height)
  uint64_t version = 0;
};
std::mutex g_localsMutex;
std::shared_ptr<const LocalsScene> g_localsScene;
uint64_t g_localsVersion = 0;
// Presenter-thread only.
Texture g_localsRoom, g_localsLight, g_localsGlass;
Sampler g_localsSampler;
uint64_t g_localsUploaded = 0;     // the scene version tried on this device (0 none)
uint32_t g_localsGeneration = 0;   // the device it was tried on
float g_localsGlassRows = 0.f;

void release_locals_textures() {
  g_localsRoom = {};
  g_localsLight = {};
  g_localsGlass = {};
  g_localsSampler = {};
  g_localsUploaded = 0;
}

uint16_t half_from_unit(float v) {
  // [0, 1] to an IEEE half (for the RG16F fallback): normal halves only, no rounding subtleties needed here.
  if (v <= 0.f) {
    return 0;
  }
  uint32_t bits = 0;
  std::memcpy(&bits, &v, 4);
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFF) - 127 + 15;
  if (exponent <= 0) {
    return 0;
  }
  return static_cast<uint16_t>((exponent << 10) | ((bits >> 13) & 0x3FF));
}

Texture upload_locals_texture(Encoder& encoder, const void* data, uint32_t width, uint32_t height,
                              SDL_GPUTextureFormat format, uint32_t bytesPerPixel, uint32_t mips, const char* label) {
  SDL_GPUTextureUsageFlags usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
  if (mips > 1) {
    usage |= SDL_GPU_TEXTUREUSAGE_COLOR_TARGET;
  }
  Texture texture = create_texture_2d(width, height, format, usage, label, mips);
  const uint32_t size = width * height * bytesPerPixel;
  TransferBuffer transfer = texture ? create_transfer_buffer(true, size) : nullptr;
  if (!transfer) {
    return nullptr;
  }
  void* mapped = SDL_MapGPUTransferBuffer(g_device, transfer->handle, false);
  if (mapped == nullptr) {
    Log.error("Locals Mode: could not map an upload buffer: {}", SDL_GetError());
    return nullptr;
  }
  std::memcpy(mapped, data, size);
  SDL_UnmapGPUTransferBuffer(g_device, transfer->handle);
  upload_to_texture(encoder, *transfer, 0, width, height, *texture, 0, 0, width, height);
  return texture;
}
} // namespace

void set_locals_scene(const uint8_t* room, uint32_t roomWidth, uint32_t roomHeight, const uint8_t* light,
                      uint32_t lightWidth, uint32_t lightHeight, const uint8_t* glass, uint32_t glassWidth,
                      uint32_t glassHeight) noexcept {
  std::shared_ptr<LocalsScene> scene;
  if (room != nullptr && light != nullptr && glass != nullptr && roomWidth && roomHeight && lightWidth &&
      lightHeight && glassWidth && glassHeight) {
    scene = std::make_shared<LocalsScene>();
    scene->room.assign(room, room + size_t(roomWidth) * roomHeight * 4);
    scene->light.assign(light, light + size_t(lightWidth) * lightHeight * 4);
    scene->glass.assign(glass, glass + size_t(glassWidth) * glassHeight * 4);
    scene->roomWidth = roomWidth;
    scene->roomHeight = roomHeight;
    scene->lightWidth = lightWidth;
    scene->lightHeight = lightHeight;
    scene->glassWidth = glassWidth;
    scene->glassHeight = glassHeight;
    uint32_t rows = 0;
    for (uint32_t y = 0; y < roomHeight; ++y) {
      const uint8_t* row = room + size_t(y) * roomWidth * 4;
      for (uint32_t x = 0; x < roomWidth; ++x) {
        if (row[x * 4 + 3] >= 128) {
          ++rows;
          break;
        }
      }
    }
    scene->glassRows = static_cast<float>(rows) / static_cast<float>(roomHeight);
  }
  std::lock_guard lock(g_localsMutex);
  if (scene) {
    scene->version = ++g_localsVersion;
  }
  g_localsScene = std::move(scene);
}

bool prepare_locals(Encoder& encoder) {
  std::shared_ptr<const LocalsScene> scene;
  if (picture_adjust().crt == 3 && g_LocalsPipeline) {
    std::lock_guard lock(g_localsMutex);
    scene = g_localsScene;
  }
  if (!scene) {
    if (g_localsRoom || g_localsUploaded != 0) {
      release_locals_textures();  // the mode is off: its ~40 MB of textures go
    }
    return false;
  }
  const uint32_t generation = g_deviceGeneration.load(std::memory_order_relaxed);
  static FailedUploadWatch failedUploads;
  static uint64_t uploadedTicks = 0;
  if (const auto since = failedUploads.take("Locals Mode's textures"); since && uploadedTicks >= *since) {
    g_localsUploaded = 0;
  }
  if (g_localsUploaded == scene->version && g_localsGeneration == generation) {
    return g_localsRoom && g_localsLight && g_localsGlass && g_localsSampler;
  }
  release_locals_textures();
  g_localsUploaded = scene->version;  // one try per scene and device: a failure is logged once, then crt 1 shows
  g_localsGeneration = generation;
  uploadedTicks = SDL_GetTicks();
  uint32_t mips = 1;
  while ((std::max(scene->roomWidth, scene->roomHeight) >> mips) != 0) {
    ++mips;
  }
  g_localsRoom = upload_locals_texture(encoder, scene->room.data(), scene->roomWidth, scene->roomHeight,
                                       SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB, 4, mips, "Locals room");
  g_localsLight = upload_locals_texture(encoder, scene->light.data(), scene->lightWidth, scene->lightHeight,
                                        SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB, 4, 1, "Locals screen light");
  // The glass's UVs as two 16-bit channels, filtered (RG16 unorm; RG16 float where that can't be sampled).
  const bool unorm = SDL_GPUTextureSupportsFormat(g_device, SDL_GPU_TEXTUREFORMAT_R16G16_UNORM,
                                                  SDL_GPU_TEXTURETYPE_2D, SDL_GPU_TEXTUREUSAGE_SAMPLER);
  std::vector<uint16_t> uv(size_t(scene->glassWidth) * scene->glassHeight * 2);
  for (size_t i = 0; i < uv.size() / 2; ++i) {
    const uint8_t* p = &scene->glass[i * 4];
    const uint16_t u = static_cast<uint16_t>((p[0] << 8) | p[1]);
    const uint16_t v = static_cast<uint16_t>((p[2] << 8) | p[3]);
    uv[i * 2] = unorm ? u : half_from_unit(u / 65535.f);
    uv[i * 2 + 1] = unorm ? v : half_from_unit(v / 65535.f);
  }
  g_localsGlass = upload_locals_texture(encoder, uv.data(), scene->glassWidth, scene->glassHeight,
                                        unorm ? SDL_GPU_TEXTUREFORMAT_R16G16_UNORM : SDL_GPU_TEXTUREFORMAT_R16G16_FLOAT,
                                        4, 1, "Locals glass UVs");
  if (!g_localsRoom || !g_localsLight || !g_localsGlass) {
    Log.error("Locals Mode: the scene's textures could not be made; the TV filter shows instead");
    g_localsRoom = {};
    g_localsLight = {};
    g_localsGlass = {};
    return false;
  }
  encoder.end_copy_pass();
  SDL_GenerateMipmapsForGPUTexture(encoder.cmd(), g_localsRoom->handle);
  g_localsSampler = linear_clamp_sampler();
  g_localsGlassRows = scene->glassRows;
  Log.info("Locals Mode: scene {}x{} uploaded ({} mips, glass UVs {})", scene->roomWidth, scene->roomHeight, mips,
           unorm ? "RG16" : "RG16F");
  return g_localsSampler != nullptr;
}

void draw_locals(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const Texture& source, const Sampler& sampler,
                 float width, float height, float pictureAspect) {
  if (!g_LocalsPipeline || !g_localsRoom || !g_localsLight || !g_localsGlass || !g_localsSampler || !source ||
      !sampler || width < 1.f || height < 1.f) {
    return;
  }
  const PictureAdjust adjust = picture_adjust();
  // The still's camera: a 16:9 frame whose half height is tan(kTanV) (a long lens, as from a seat a couple of metres
  // back); the window shows it at the window's shape (cover fit) and 1.5% in, the margin the sway turns in, the crop
  // kept round the TV (a little right of and below the still's middle) so an ultrawide window keeps its controls.
  constexpr float kTanV = 0.10540f;
  const float sceneAspect = static_cast<float>(g_localsRoom->width) / static_cast<float>(g_localsRoom->height);
  const float tanH = kTanV * sceneAspect;
  const float windowAspect = width / height;
  float spanX = windowAspect < sceneAspect ? windowAspect / sceneAspect : 1.f;
  float spanY = windowAspect < sceneAspect ? 1.f : sceneAspect / windowAspect;
  spanX *= 0.985f;
  spanY *= 0.985f;
  // The sway: a head held still, never quite. Slow incommensurate sines, a few hundredths of a degree.
  const double t = static_cast<double>(SDL_GetTicksNS()) * 1e-9;
  const float deg = 3.14159265f / 180.f;
  const float yaw = deg * static_cast<float>(0.030 * std::sin(t * 0.37) + 0.018 * std::sin(t * 0.91 + 1.3) +
                                             0.008 * std::sin(t * 2.3 + 0.4));
  const float pitch = deg * static_cast<float>(0.024 * std::sin(t * 0.29 + 2.1) + 0.014 * std::sin(t * 0.77 + 0.2) +
                                               0.006 * std::sin(t * 1.9 + 2.7));
  const float roll = deg * static_cast<float>(0.035 * std::sin(t * 0.23 + 0.8) + 0.012 * std::sin(t * 0.61));
  // window uv -> still uv (A), -> camera ray (B), turned (R), -> still uv (C): H = C R B A.
  const float originX = std::clamp(0.56f - 0.5f * spanX, 0.f, 1.f - spanX);
  const float originY = std::clamp(0.56f - 0.5f * spanY, 0.f, 1.f - spanY);
  const float A[9] = {spanX, 0.f, originX, 0.f, spanY, originY, 0.f, 0.f, 1.f};
  const float B[9] = {2.f * tanH, 0.f, -tanH, 0.f, -2.f * kTanV, kTanV, 0.f, 0.f, 1.f};
  const float cy = std::cos(yaw), sy = std::sin(yaw), cx = std::cos(pitch), sx = std::sin(pitch), cz = std::cos(roll),
              sz = std::sin(roll);
  const float Ry[9] = {cy, 0.f, sy, 0.f, 1.f, 0.f, -sy, 0.f, cy};
  const float Rx[9] = {1.f, 0.f, 0.f, 0.f, cx, -sx, 0.f, sx, cx};
  const float Rz[9] = {cz, -sz, 0.f, sz, cz, 0.f, 0.f, 0.f, 1.f};
  const float C[9] = {0.5f / tanH, 0.f, 0.5f, 0.f, -0.5f / kTanV, 0.5f, 0.f, 0.f, 1.f};
  const auto mul = [](const float* a, const float* b, float* out) {
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
      }
    }
  };
  float m0[9], m1[9], m2[9], m3[9], h[9];
  mul(B, A, m0);
  mul(Rz, m0, m1);
  mul(Rx, m1, m2);
  mul(Ry, m2, m3);
  mul(C, m3, h);
  // The picture on the 4:3 glass: a wider picture letterboxed, a narrower one pillarboxed, overscanned as a real set
  // is (the raster runs a little past the glass the bezel leaves showing, whose UVs are about 0.04..0.96).
  constexpr float kGlass = 4.f / 3.f;
  constexpr float kPictureSpan = 1.0f;
  const float aspect = pictureAspect > 0.1f ? pictureAspect : kGlass;
  const float picW = kPictureSpan * (aspect > kGlass ? 1.f : aspect / kGlass);
  const float picH = kPictureSpan * (aspect > kGlass ? kGlass / aspect : 1.f);
  const float sourceWidth = static_cast<float>(std::max<uint32_t>(source->width, 1));
  const float sourceHeight = static_cast<float>(std::max<uint32_t>(source->height, 1));
  const float lines = std::min(sourceHeight, 480.f);
  const float density = g_localsGlassRows * height / spanY * picH / lines;
  struct {
    float h0[4], h1[4], h2[4], pic[4], look[4], src[4], adjust[4];
  } u{
      {h[0], h[1], h[2], 0.f},
      {h[3], h[4], h[5], 0.f},
      {h[6], h[7], h[8], 0.f},
      {1.f / picW, 1.f / picH, lines, lines * aspect},
      {2.2f, 1.15f, 0.010f, static_cast<float>(std::fmod(t * 60.0, 1024.0))},
      {1.f / sourceWidth, 1.f / sourceHeight, density, 0.f},
      {adjust.brightness, adjust.contrast, adjust.vibrance, 0.f},
  };
  SDL_BindGPUGraphicsPipeline(pass, g_LocalsPipeline->handle);
  SDL_PushGPUFragmentUniformData(cmd, 0, &u, sizeof(u));
  const SDL_GPUTextureSamplerBinding bindings[4] = {
      {.texture = source->handle, .sampler = sampler->handle},
      {.texture = g_localsRoom->handle, .sampler = g_localsSampler->handle},
      {.texture = g_localsLight->handle, .sampler = g_localsSampler->handle},
      {.texture = g_localsGlass->handle, .sampler = g_localsSampler->handle},
  };
  SDL_BindGPUFragmentSamplers(pass, 0, bindings, 4);
  SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
}

static const char* sdl_driver(AuroraBackend backend) {
  switch (backend) {
  case BACKEND_METAL:
    return "metal";
  case BACKEND_VULKAN:
    return "vulkan";
  case BACKEND_D3D12:
    return "direct3d12";
  default:
    return nullptr;
  }
}

static bool claim_window() {
  SDL_Window* window = window::get_sdl_window();
  if (window == nullptr) {
    Log.error("Failed to claim the window: no window");
    return false;
  }
  if (g_window == window) {
    return true;
  }
  release_surface();
  // A window that just had a Direct3D 12 swapchain (a new device after a lost one) can refuse the next one for a
  // moment: DXGI answers "Access is denied" while the old one is not all gone. Give it a second.
  // Test hook: AURORA_TEST_VULKAN_SWAPCHAIN_FAILS=1 answers every Vulkan swapchain as an overlay layer's did in bug
  // report #425 (VK_ERROR_INITIALIZATION_FAILED): Automatic must go on to Direct3D 12.
  static const bool s_testVulkanSwapchainFails = [] {
    const char* value = std::getenv("AURORA_TEST_VULKAN_SWAPCHAIN_FAILS");
    return value != nullptr && value[0] == '1';
  }();
  for (int attempt = 0;; ++attempt) {
    if (s_testVulkanSwapchainFails && g_backendName == "vulkan") {
      SDL_SetError("vkCreateSwapchainKHR VK_ERROR_INITIALIZATION_FAILED (AURORA_TEST_VULKAN_SWAPCHAIN_FAILS)");
    } else if (SDL_ClaimWindowForGPUDevice(g_device, window)) {
      break;
    }
    const std::string error = SDL_GetError();
    if (attempt >= 20 || g_backendName != "direct3d12") {
      Log.error("Failed to claim the window for the GPU device: {}", error);
      return false;
    }
    if (attempt == 0) {
      Log.warn("Failed to claim the window for the GPU device ({}): trying again", error);
    }
    SDL_Delay(50);
  }
  g_window = window;
  return true;
}

void apply_present_mode() noexcept {
  if (g_window == nullptr) {
    return;
  }
  g_graphicsConfig.presentMode = best_present_mode();
  g_presentWaitsForRefresh.store(g_graphicsConfig.presentMode == SDL_GPU_PRESENTMODE_VSYNC, std::memory_order_release);
  if (!SDL_SetGPUSwapchainParameters(g_device, g_window, SDL_GPU_SWAPCHAINCOMPOSITION_SDR,
                                     g_graphicsConfig.presentMode)) {
    Log.warn("Failed to set the present mode: {}", SDL_GetError());
  }
}

namespace {
std::atomic<uint32_t> g_msaaRequest{0};  // a sample count waiting for the next frame boundary; 0 = none
std::atomic<uint16_t> g_textureAnisotropy{16};
std::mutex g_pictureAdjustMutex;
PictureAdjust g_pictureAdjust;

uint32_t normalized_msaa(uint32_t samples) noexcept {
  return samples >= 8 ? 8 : samples >= 4 ? 4 : samples >= 2 ? 2 : 1;
}

SDL_GPUTextureFormat depth_format(bool stencil) {
  if (!stencil)
    return SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
  return SDL_GPUTextureSupportsFormat(g_device, SDL_GPU_TEXTUREFORMAT_D32_FLOAT_S8_UINT, SDL_GPU_TEXTURETYPE_2D,
                                      SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER)
             ? SDL_GPU_TEXTUREFORMAT_D32_FLOAT_S8_UINT
             : SDL_GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT;
}

// The largest count up to `samples` that both the color and the depth target take.
uint32_t supported_msaa(uint32_t samples) noexcept {
  samples = normalized_msaa(samples);
  while (samples > 1 && !(SDL_GPUTextureSupportsSampleCount(g_device, g_graphicsConfig.surfaceFormat,
                                                            sample_count(samples)) &&
                          SDL_GPUTextureSupportsSampleCount(g_device, g_graphicsConfig.depthFormat,
                                                            sample_count(samples)))) {
    samples /= 2;
  }
  return samples;
}
} // namespace

void request_msaa(uint32_t samples) noexcept {
  samples = normalized_msaa(samples);
  g_config.msaa = samples;
  if (g_initialized.load(std::memory_order_acquire)) {
    g_msaaRequest.store(samples, std::memory_order_release);
  }
}

bool msaa_change_pending() noexcept { return g_msaaRequest.load(std::memory_order_acquire) != 0; }

uint32_t requested_msaa() noexcept { return normalized_msaa(g_config.msaa); }

bool take_target_change() noexcept {
  gfx::outline::apply_pending_style();
  const bool stencil = gfx::outline::three_ds_on();
  const bool depthChanged = stencil != (g_graphicsConfig.depthFormat != SDL_GPU_TEXTUREFORMAT_D32_FLOAT);
  const uint32_t request = g_msaaRequest.exchange(0, std::memory_order_acq_rel);
  if (!depthChanged && request == 0)
    return false;
  if (depthChanged)
    g_graphicsConfig.depthFormat = depth_format(stencil);
  const uint32_t requested = request ? request : requested_msaa();
  const uint32_t samples = supported_msaa(requested);
  if (!depthChanged && samples == g_graphicsConfig.msaaSamples) {
    return false;
  }
  Log.info("MSAA {}x (asked for {}x), stencil {}", samples, requested, stencil);
  g_graphicsConfig.msaaSamples = samples;
  // New targets at the new count, at today's sizes; recorded passes keep the old ones alive until they are done.
  gx::clear_display_copy_cache();
  gfx::clear_caches();
  clear_present_source_override();
  if (g_frameBuffer.texture) {
    const uint32_t width = g_frameBuffer.texture->width;
    const uint32_t height = g_frameBuffer.texture->height;
    g_frameBuffer = create_render_texture(width, height, true);
    g_frameBufferResolved = create_render_texture(width, height, false);
    g_depthBuffer = create_depth_texture(width, height);
  }
  return true;
}

void set_texture_anisotropy(uint16_t value) noexcept {
  value = std::clamp<uint16_t>(value, 1, 16);
  g_config.maxTextureAnisotropy = value;
  g_textureAnisotropy.store(value, std::memory_order_relaxed);
}

uint16_t texture_anisotropy() noexcept { return g_textureAnisotropy.load(std::memory_order_relaxed); }

void set_picture_adjust(const PictureAdjust& adjust) noexcept {
  std::lock_guard lock(g_pictureAdjustMutex);
  g_pictureAdjust = adjust;
}

PictureAdjust picture_adjust() noexcept {
  std::lock_guard lock(g_pictureAdjustMutex);
  return g_pictureAdjust;
}

// ---- why a device was lost ----

// VK_EXT_device_fault (Vulkan, AuroraSDL3Patches.cmake enables it where the device has it): after a loss the driver
// can say what faulted (a read, write or execute at an address no memory backs, and the vendor's own fault codes).
// No Vulkan headers here: the few structures needed are declared as the Vulkan 1.3 headers lay them out.
namespace {
struct VkDeviceFaultCounts {
  uint32_t sType = 1000341001;  // VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT
  void* pNext = nullptr;
  uint32_t addressInfoCount = 0;
  uint32_t vendorInfoCount = 0;
  uint64_t vendorBinarySize = 0;
};
struct VkDeviceFaultAddressInfo {
  uint32_t addressType = 0;
  uint64_t reportedAddress = 0;
  uint64_t addressPrecision = 0;
};
struct VkDeviceFaultVendorInfo {
  char description[256] = {};
  uint64_t vendorFaultCode = 0;
  uint64_t vendorFaultData = 0;
};
struct VkDeviceFaultInfo {
  uint32_t sType = 1000341002;  // VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT
  void* pNext = nullptr;
  char description[256] = {};
  VkDeviceFaultAddressInfo* pAddressInfos = nullptr;
  VkDeviceFaultVendorInfo* pVendorInfos = nullptr;
  void* pVendorBinaryData = nullptr;
};
static_assert(sizeof(VkDeviceFaultAddressInfo) == 24 && sizeof(VkDeviceFaultVendorInfo) == 272);
using PFN_GetDeviceFaultInfo = int32_t (*)(void* device, VkDeviceFaultCounts* counts, VkDeviceFaultInfo* info);

struct DeviceFaultQuery {
  void* device = nullptr;
  PFN_GetDeviceFaultInfo get = nullptr;
};
DeviceFaultQuery g_deviceFault;

const char* fault_address_type(uint32_t type) noexcept {
  switch (type) {
  case 1: return "invalid read";
  case 2: return "invalid write";
  case 3: return "invalid execute";
  case 4: return "instruction pointer (unknown)";
  case 5: return "instruction pointer (invalid)";
  case 6: return "instruction pointer (fault)";
  default: return "none";
  }
}
} // namespace

static void read_device_fault_support(SDL_PropertiesID props) {
  g_deviceFault = {};
  if (g_backendName != "vulkan") {
    return;
  }
  const bool robust = SDL_GetBooleanProperty(props, "WiiCompiled.vulkan.robust_buffer_access", false);
  const bool fault = SDL_GetBooleanProperty(props, "WiiCompiled.vulkan.device_fault", false);
  void* instance = SDL_GetPointerProperty(props, "WiiCompiled.vulkan.instance", nullptr);
  void* device = SDL_GetPointerProperty(props, "WiiCompiled.vulkan.device", nullptr);
  Log.info("Vulkan robust buffer access {}, device fault reports {}", robust ? "on" : "off",
           fault ? "on" : "not on this device");
  if (!fault || instance == nullptr || device == nullptr) {
    return;
  }
  using PFN_GetInstanceProcAddr = void* (*)(void*, const char*);
  using PFN_GetDeviceProcAddr = void* (*)(void*, const char*);
  const auto getInstanceProc = reinterpret_cast<PFN_GetInstanceProcAddr>(SDL_Vulkan_GetVkGetInstanceProcAddr());
  const auto getDeviceProc = getInstanceProc != nullptr ? reinterpret_cast<PFN_GetDeviceProcAddr>(
                                                              getInstanceProc(instance, "vkGetDeviceProcAddr"))
                                                        : nullptr;
  if (getDeviceProc == nullptr) {
    return;
  }
  g_deviceFault.device = device;
  g_deviceFault.get = reinterpret_cast<PFN_GetDeviceFaultInfo>(getDeviceProc(device, "vkGetDeviceFaultInfoEXT"));
}

static void log_device_fault() noexcept {
  if (g_deviceFault.get == nullptr) {
    if (g_backendName == "vulkan") {
      Log.error("Device fault: the driver gives no fault report (no VK_EXT_device_fault)");
    }
    return;
  }
  VkDeviceFaultCounts counts;
  const int32_t first = g_deviceFault.get(g_deviceFault.device, &counts, nullptr);
  if (first < 0) {
    Log.error("Device fault: no report (vkGetDeviceFaultInfoEXT {})", first);
    return;
  }
  std::vector<VkDeviceFaultAddressInfo> addresses(std::min<uint32_t>(counts.addressInfoCount, 64));
  std::vector<VkDeviceFaultVendorInfo> vendor(std::min<uint32_t>(counts.vendorInfoCount, 64));
  counts.addressInfoCount = static_cast<uint32_t>(addresses.size());
  counts.vendorInfoCount = static_cast<uint32_t>(vendor.size());
  counts.vendorBinarySize = 0;  // the vendor's binary dump is not read
  VkDeviceFaultInfo info;
  info.pAddressInfos = addresses.empty() ? nullptr : addresses.data();
  info.pVendorInfos = vendor.empty() ? nullptr : vendor.data();
  const int32_t result = g_deviceFault.get(g_deviceFault.device, &counts, &info);
  if (result < 0) {
    Log.error("Device fault: no report (vkGetDeviceFaultInfoEXT {})", result);
    return;
  }
  Log.error("Device fault: \"{}\" ({} addresses, {} vendor records)",
            std::string_view(info.description, strnlen(info.description, sizeof(info.description))),
            counts.addressInfoCount, counts.vendorInfoCount);
  for (uint32_t i = 0; i < counts.addressInfoCount && i < addresses.size(); ++i) {
    const auto& a = addresses[i];
    Log.error("Device fault: {} at 0x{:x} (+-0x{:x})", fault_address_type(a.addressType), a.reportedAddress,
              a.addressPrecision);
  }
  for (uint32_t i = 0; i < counts.vendorInfoCount && i < vendor.size(); ++i) {
    const auto& v = vendor[i];
    Log.error("Device fault: vendor \"{}\" code 0x{:x} data 0x{:x}",
              std::string_view(v.description, strnlen(v.description, sizeof(v.description))), v.vendorFaultCode,
              v.vendorFaultData);
  }
}

// The DLLs in the game that are neither Windows' nor the game's own: overlays and capture programs hook into the
// game's graphics this way (OBS, Overwolf, RivaTuner, Medal, Discord, Steam, TikTok LIVE Studio were all seen in
// device-lost reports), and a crash in one of them takes the device with it.
static void log_foreign_modules(const char* when) noexcept {
#if defined(_WIN32)
  HMODULE modules[1024];
  DWORD needed = 0;
  if (!EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &needed)) {
    return;
  }
  wchar_t windowsDir[MAX_PATH]{};
  const UINT windowsLength = GetWindowsDirectoryW(windowsDir, MAX_PATH);
  wchar_t exePath[MAX_PATH]{};
  const DWORD exeLength = GetModuleFileNameW(nullptr, exePath, MAX_PATH);
  std::wstring_view exeDir(exePath, exeLength);
  exeDir = exeDir.substr(0, exeDir.find_last_of(L"\\/") + 1);
  const auto startsWith = [](std::wstring_view path, std::wstring_view prefix) {
    if (prefix.empty() || path.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
      if (towlower(path[i]) != towlower(prefix[i])) return false;
    }
    return true;
  };
  std::string list;
  size_t count = 0;
  for (DWORD i = 0; i < std::min<DWORD>(needed / sizeof(HMODULE), 1024); ++i) {
    wchar_t path[MAX_PATH]{};
    const DWORD length = GetModuleFileNameW(modules[i], path, MAX_PATH);
    const std::wstring_view view(path, length);
    if (length == 0 || startsWith(view, std::wstring_view(windowsDir, windowsLength)) || startsWith(view, exeDir)) {
      continue;
    }
    const int bytes = WideCharToMultiByte(CP_UTF8, 0, path, static_cast<int>(length), nullptr, 0, nullptr, nullptr);
    std::string utf8(static_cast<size_t>(std::max(bytes, 0)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, path, static_cast<int>(length), utf8.data(), bytes, nullptr, nullptr);
    list += count++ == 0 ? "" : "; ";
    list += utf8;
    // Its load address: a crash report's instruction address inside [base, base + size) names the DLL.
    char base[24];
    std::snprintf(base, sizeof(base), " @0x%llx",
                  static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(modules[i])));
    list += base;
  }
  Log.info("Other programs' DLLs in the game {}: {}", when, count == 0 ? std::string("none") : list);
#else
  (void)when;
#endif
}

// ---- the Vulkan pipeline cache file ----

// SDL_GPU's Vulkan pipelines go through a VkPipelineCache seeded from
// UserData/Cache/vulkan_pipeline_cache_<vendor>_<device>.bin, a file for each GPU
// (AuroraSDL3Patches.cmake, "Vulkan pipeline cache"), and its data is saved there again as pipelines are built
// (gfx/pipeline_cache.cpp: the cache writer thread, once enough new ones are built and the build queue is empty, now and
// then during a long queue, and at the end: aurora_save_pipeline_cache when the window closes).
// Without it a start was quick only while the driver's own disk cache still held this game's pipelines: on Brawl
// Online bug report #646 (Ubuntu, NVIDIA RTX A5000) every start built its ~3,900 cached pipelines at 60-120 ms each.
// No Vulkan headers here (see VK_EXT_device_fault): the cache is a non-dispatchable handle, a pointer on 64-bit.
// AURORA_GFX_FLAGS=novkcache: no cache, as before (A/B).
namespace {
using PFN_GetPipelineCacheData = int32_t (*)(void* device, void* cache, size_t* size, void* data);
constexpr int32_t VkSuccess = 0;
struct VulkanPipelineCacheFile {
  void* device = nullptr;
  void* cache = nullptr;
  PFN_GetPipelineCacheData get = nullptr;
  std::string path;
  size_t savedBytes = 0;
  size_t limit = 0;  // a larger file would not be read again: not written
};
std::mutex g_vkPipelineCacheMutex;
VulkanPipelineCacheFile g_vkPipelineCache;
std::string g_vkPipelineCachePath;
} // namespace

static void read_vulkan_pipeline_cache(SDL_PropertiesID props) {
  std::lock_guard lock{g_vkPipelineCacheMutex};
  g_vkPipelineCache = {};
  if (g_backendName != "vulkan") {
    return;
  }
  const char* status = SDL_GetStringProperty(props, "WiiCompiled.vulkan.pipeline_cache_status", nullptr);
  void* cache = SDL_GetPointerProperty(props, "WiiCompiled.vulkan.pipeline_cache", nullptr);
  void* instance = SDL_GetPointerProperty(props, "WiiCompiled.vulkan.instance", nullptr);
  void* device = SDL_GetPointerProperty(props, "WiiCompiled.vulkan.device", nullptr);
  if (status == nullptr || g_vkPipelineCachePath.empty()) {
    Log.info("Vulkan pipeline cache: off");
    return;
  }
  const auto loaded = static_cast<size_t>(
      std::max<Sint64>(SDL_GetNumberProperty(props, "WiiCompiled.vulkan.pipeline_cache_loaded", 0), 0));
  if (cache == nullptr) {
    Log.warn("Vulkan pipeline cache: none ({})", status);
    return;
  }
  std::string path = SDL_GetStringProperty(props, "WiiCompiled.vulkan.pipeline_cache_path", g_vkPipelineCachePath.c_str());
  if (SDL_GetBooleanProperty(props, "WiiCompiled.vulkan.pipeline_cache_older_file", false)) {
    // This GPU's file from before each GPU had its own: it takes the new name.
    std::error_code error;
    std::filesystem::rename(fs_path_from_string(g_vkPipelineCachePath), fs_path_from_string(path), error);
    if (error) {
      Log.warn("Vulkan pipeline cache: could not rename {}: {}", g_vkPipelineCachePath, error.message());
    }
  }
  if (loaded > 0) {
    Log.info("Vulkan pipeline cache: {:.1f} MiB from {}", loaded / 1048576.0, path);
  } else {
    Log.info("Vulkan pipeline cache: starts empty ({})", status);
  }
  using PFN_GetInstanceProcAddr = void* (*)(void*, const char*);
  using PFN_GetDeviceProcAddr = void* (*)(void*, const char*);
  const auto getInstanceProc = reinterpret_cast<PFN_GetInstanceProcAddr>(SDL_Vulkan_GetVkGetInstanceProcAddr());
  const auto getDeviceProc = getInstanceProc != nullptr && instance != nullptr
                                 ? reinterpret_cast<PFN_GetDeviceProcAddr>(getInstanceProc(instance, "vkGetDeviceProcAddr"))
                                 : nullptr;
  if (getDeviceProc == nullptr || device == nullptr) {
    return;
  }
  g_vkPipelineCache = {
      .device = device,
      .cache = cache,
      .get = reinterpret_cast<PFN_GetPipelineCacheData>(getDeviceProc(device, "vkGetPipelineCacheData")),
      .path = std::move(path),
      .savedBytes = loaded,
      .limit = static_cast<size_t>(
          std::max<Sint64>(SDL_GetNumberProperty(props, "WiiCompiled.vulkan.pipeline_cache_limit", 0), 0)),
  };
}

void finish_pipeline_cache_save() noexcept { std::lock_guard lock{g_vkPipelineCacheMutex}; }

bool save_pipeline_cache() noexcept {
  std::lock_guard lock{g_vkPipelineCacheMutex};
  auto& cache = g_vkPipelineCache;
  if (cache.get == nullptr || device_lost() || closing_for_lost_device()) {
    return false;
  }
  const auto started = std::chrono::steady_clock::now();
  size_t size = 0;
  if (cache.get(cache.device, cache.cache, &size, nullptr) != VkSuccess || size == 0 || size == cache.savedBytes) {
    return false;
  }
  if (cache.limit != 0 && size > cache.limit) {
    Log.warn("Vulkan pipeline cache: not saved, {:.1f} MiB is over the limit of {} MiB", size / 1048576.0,
             cache.limit >> 20);
    cache.savedBytes = size;  // said once per size
    return false;
  }
  constexpr size_t HeaderSize = 24;  // "WCVKPC1\0", CRC-32 of the data, 4 zero bytes, the data's size (64 bits)
  const std::string temp = cache.path + ".tmp";
  long long driverMs = 0;
  try {
    std::vector<uint8_t> file(HeaderSize + size);
    // VK_INCOMPLETE (5): it grew since the size was read; the next save has it.
    if (cache.get(cache.device, cache.cache, &size, file.data() + HeaderSize) != VkSuccess) {
      return false;
    }
    file.resize(HeaderSize + size);
    driverMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count();
    const uint32_t crc = SDL_crc32(0, file.data() + HeaderSize, size);
    const uint64_t size64 = size;
    std::memcpy(file.data(), "WCVKPC1", 8);
    std::memcpy(file.data() + 8, &crc, 4);
    std::memset(file.data() + 12, 0, 4);
    std::memcpy(file.data() + 16, &size64, 8);
    std::FILE* out = fs_fopen(temp, "wb");
    if (out == nullptr) {
      Log.warn("Vulkan pipeline cache: could not write {}", temp);
      return false;
    }
    const bool written = std::fwrite(file.data(), file.size(), 1, out) == 1;
    if (std::fclose(out) != 0 || !written) {
      Log.warn("Vulkan pipeline cache: could not write {}", temp);
      std::error_code ignored;
      std::filesystem::remove(fs_path_from_string(temp), ignored);
      return false;
    }
    std::error_code error;
    std::filesystem::rename(fs_path_from_string(temp), fs_path_from_string(cache.path), error);
    if (error) {
      Log.warn("Vulkan pipeline cache: could not replace {}: {}", cache.path, error.message());
      std::error_code ignored;
      std::filesystem::remove(fs_path_from_string(temp), ignored);
      return false;
    }
  } catch (const std::exception& e) {
    Log.warn("Vulkan pipeline cache: not saved: {}", e.what());
    return false;
  }
  cache.savedBytes = size;
  const auto took =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count();
  Log.info("Vulkan pipeline cache: saved {:.1f} MiB in {} ms ({} ms of it the driver's)", size / 1048576.0, took,
           driverMs);
  return true;
}

#if defined(_WIN32)
// d3d12.dll and dxgi.dll stay loaded for the whole run. SDL's D3D12 driver frees d3d12.dll when its device goes
// (D3D12_DestroyDevice) and loads it again for the next (D3D12_PrepareDriver, then the device). A lost device whose
// objects are still held keeps D3D12Core.dll loaded, and D3D12Core keeps pointers into the d3d12.dll it was loaded
// with; when the new d3d12.dll lands at another address (something took the old one meanwhile), the next
// D3D12CreateDevice calls through them and the game crashes while it makes the new device (Brawl Online bug report
// #675: an NVIDIA reset, then c0000005 in D3D12Core under SDL's D3D12_PrepareDriver, twice). One extra reference of
// our own, never freed, keeps both images where they are.
static void keep_d3d12_loaded() noexcept {
  static const bool kept = [] {
    LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return true;
  }();
  (void)kept;
}
#endif

bool initialize(AuroraBackend auroraBackend) {
  load_gfx_flags();
#if defined(_WIN32)
  keep_d3d12_loaded();
#endif
  const char* driver = sdl_driver(auroraBackend);
  if (auroraBackend != BACKEND_AUTO && driver == nullptr) {
    Log.error("Backend {} is not available on SDL_GPU", static_cast<int>(auroraBackend));
    return false;
  }
  // GX shaders are generated at run time, so the device must take a language aurora can compile now:
  // MSL (Metal compiles it) or SPIR-V (glslang, lib/gpu/shader.cpp), and on Windows DXBC or DXIL (that SPIR-V
  // through SPIRV-Cross and d3dcompiler_47 or DXC, lib/gpu/shader_d3d12.cpp) for Direct3D 12.
#if defined(AURORA_GPU_D3D12_SHADERS)
  constexpr SDL_GPUShaderFormat formats = SDL_GPU_SHADERFORMAT_MSL | SDL_GPU_SHADERFORMAT_SPIRV |
                                          SDL_GPU_SHADERFORMAT_DXBC | SDL_GPU_SHADERFORMAT_DXIL;
#else
  constexpr SDL_GPUShaderFormat formats = SDL_GPU_SHADERFORMAT_MSL | SDL_GPU_SHADERFORMAT_SPIRV;
#endif
  if (g_device == nullptr) {
    // Vulkan bounds-checks buffer reads only with robustBufferAccess, which SDL leaves off (AuroraSDL3Patches.cmake
    // turns it on where the device has it). AURORA_GFX_FLAGS=norobust: off, to compare.
    SDL_SetHint("WiiCompiled.vulkan.robust_buffer_access", gfx_flag("norobust") ? "0" : "1");
    g_vkPipelineCachePath = g_config.pipelineCachePath != nullptr && !gfx_flag("novkcache")
                                ? fs_path_to_string(fs_path_from_string(g_config.pipelineCachePath) /
                                                    "vulkan_pipeline_cache.bin")
                                : std::string();
    SDL_SetHint("WiiCompiled.vulkan.pipeline_cache_file", g_vkPipelineCachePath.c_str());
    g_device = SDL_CreateGPUDevice(formats, gfx_flag("debug"), driver);
    if (g_device == nullptr) {
      Log.error("Failed to create the SDL_GPU device ({}): {}", driver ? driver : "any", SDL_GetError());
      return false;
    }
  }
  g_failedSubmitsInARow.store(0, std::memory_order_relaxed);
  g_testDeviceLost.store(false, std::memory_order_relaxed);
  g_backendName = SDL_GetGPUDeviceDriver(g_device);
  const SDL_PropertiesID props = SDL_GetGPUDeviceProperties(g_device);
  const char* name = SDL_GetStringProperty(props, SDL_PROP_GPU_DEVICE_NAME_STRING, nullptr);
  g_adapterName = name != nullptr ? name : g_backendName;
  Log.info("Graphics device: {} on {}", g_adapterName, g_backendName);
  if (const char* version = SDL_GetStringProperty(props, SDL_PROP_GPU_DEVICE_DRIVER_VERSION_STRING, nullptr)) {
    const char* info = SDL_GetStringProperty(props, SDL_PROP_GPU_DEVICE_DRIVER_INFO_STRING, nullptr);
    Log.info("Graphics driver: {}{}{}", version, info != nullptr ? ", " : "", info != nullptr ? info : "");
  }
  read_device_fault_support(props);
  read_vulkan_pipeline_cache(props);
  log_foreign_modules("now");
  if (g_backendName == "vulkan" || g_backendName == "direct3d12") {
    g_deviceFacts = g_backendName == "vulkan" ? read_vulkan_device_facts(g_adapterName)
                                              : read_dxgi_device_facts(g_adapterName);
    if (g_deviceFacts.read) {
      Log.info("Graphics device: {} GPU, {} MiB of memory", g_deviceFacts.integrated ? "integrated" : "discrete",
               g_deviceFacts.memoryBytes >> 20);
    }
  }
  choose_gpu_compat();

  {
    window::SurfaceLock surfaceLock;
    if (!claim_window()) {
      return false;
    }
  }
  g_bcTexturesSupported = !gfx_flag("nobc") &&
                          SDL_GPUTextureSupportsFormat(g_device, SDL_GPU_TEXTUREFORMAT_BC1_RGBA_UNORM,
                                                       SDL_GPU_TEXTURETYPE_2D, SDL_GPU_TEXTUREUSAGE_SAMPLER) &&
                          SDL_GPUTextureSupportsFormat(g_device, SDL_GPU_TEXTUREFORMAT_BC7_RGBA_UNORM,
                                                       SDL_GPU_TEXTURETYPE_2D, SDL_GPU_TEXTUREUSAGE_SAMPLER);
  const auto size = window::get_window_size();
  // The saved outlines, set before the start (aurora.h): the boot prewarm builds for the depth format they draw with.
  gfx::outline::apply_pending_style();
  g_graphicsConfig = GraphicsConfig{
      .surfaceFormat = SDL_GetGPUSwapchainTextureFormat(g_device, g_window),
      .surfaceWidth = size.native_fb_width,
      .surfaceHeight = size.native_fb_height,
      .depthFormat = depth_format(gfx::outline::three_ds_on()),
      .msaaSamples = g_config.msaa,
      .textureAnisotropy = g_config.maxTextureAnisotropy,
      .maxTextureDimension2D = 16384,
  };
  g_graphicsConfig.msaaSamples = supported_msaa(g_config.msaa);
  // A new device after a loss keeps what the options menu set since the start.
  static bool s_anisotropySet = false;
  set_texture_anisotropy(s_anisotropySet ? texture_anisotropy() : g_config.maxTextureAnisotropy);
  s_anisotropySet = true;
  g_graphicsConfig.textureAnisotropy = texture_anisotropy();
  apply_present_mode();
  Log.info("Swapchain format {}, present mode {}, MSAA {}x", static_cast<int>(g_graphicsConfig.surfaceFormat),
           static_cast<int>(g_graphicsConfig.presentMode), g_graphicsConfig.msaaSamples);
  create_copy_pipeline();
  {
    window::SurfaceLock surfaceLock;
    resize_swapchain(size.fb_width, size.fb_height, size.native_fb_width, size.native_fb_height, true);
  }
  g_initialized.store(true, std::memory_order_release);
  return true;
}

void fail_if_device_lost() noexcept {}

void shutdown() {
  g_initialized.store(false, std::memory_order_release);
  if (g_device != nullptr) {
    SDL_WaitForGPUIdle(g_device);
  }
  g_CopyPipeline = {};
  g_PicturePipeline = {};
  g_CrtPipeline = {};
  g_LocalsPipeline = {};
  release_locals_textures();
  g_frameBuffer = {};
  g_frameBufferResolved = {};
  g_depthBuffer = {};
  clear_present_source_override();
  release_surface();
  {
    std::lock_guard lock{g_vkPipelineCacheMutex};
    g_vkPipelineCache = {};
  }
  if (g_device != nullptr) {
    SDL_DestroyGPUDevice(g_device);
    g_device = nullptr;
  }
  g_deviceFault = {};
  // Whatever of the old device is still held now belongs to no device (gpu.hpp, g_deviceGeneration).
  g_deviceGeneration.fetch_add(1, std::memory_order_acq_rel);
}

AuroraBackend current_backend() noexcept {
  if (g_backendName == "vulkan") return BACKEND_VULKAN;
  if (g_backendName == "direct3d12") return BACKEND_D3D12;
  if (g_backendName == "metal") return BACKEND_METAL;
  return BACKEND_AUTO;
}

void log_device_lost_details() noexcept {
  log_device_fault();
  log_foreign_modules("when the device was lost");
}

void release_surface() noexcept {
  if (g_window != nullptr && g_device != nullptr) {
    SDL_WaitForGPUIdle(g_device);
    SDL_ReleaseWindowFromGPUDevice(g_device, g_window);
  }
  g_window = nullptr;
}

bool refresh_surface(bool recreate) {
  if (g_device == nullptr) {
    return false;
  }
  if (closing_for_lost_device()) {
    return false;  // destroying the swapchain may wait for the GPU that stopped answering
  }
  if (!window::is_presentable()) {
    release_surface();
    return false;
  }
  if (recreate) {
    release_surface();
  }
  if (!claim_window()) {
    return false;
  }
  apply_present_mode();
  uint32_t width = g_graphicsConfig.surfaceWidth;
  uint32_t height = g_graphicsConfig.surfaceHeight;
  uint32_t native_width = width;
  uint32_t native_height = height;
  if (window::get_sdl_window() != nullptr) {
    const auto size = window::get_window_size();
    width = size.fb_width;
    height = size.fb_height;
    native_width = size.native_fb_width;
    native_height = size.native_fb_height;
  }
  if (width != 0 && height != 0) {
    resize_swapchain(width, height, native_width, native_height, true);
  }
  return true;
}

bool has_surface() noexcept { return g_window != nullptr; }

SDL_Window* swapchain_window() noexcept { return g_window; }

void request_vsync(bool enabled) noexcept {
  if (!g_initialized.load(std::memory_order_acquire)) {
    g_vsyncEnabled.store(enabled, std::memory_order_release);  // the first configuration picks it up
    return;
  }
  g_vsyncRequest.store(enabled ? 1 : 0, std::memory_order_release);
}

bool vsync_enabled() noexcept { return g_vsyncEnabled.load(std::memory_order_acquire); }

bool vsync_change_pending() noexcept { return g_vsyncRequest.load(std::memory_order_acquire) >= 0; }

bool take_vsync_change() noexcept {
  const int request = g_vsyncRequest.exchange(-1, std::memory_order_acq_rel);
  if (request < 0) {
    return false;
  }
  g_vsyncEnabled.store(request == 1, std::memory_order_release);
  if (g_window == nullptr) {
    return false;
  }
  const auto mode = best_present_mode();
  if (mode == g_graphicsConfig.presentMode) {
    return false;
  }
  Log.info("Present mode {} (V-Sync {})", static_cast<int>(mode), request == 1 ? "on" : "off");
  return true;
}

void resize_swapchain(uint32_t width, uint32_t height, uint32_t native_width, uint32_t native_height, bool force) {
  if (g_window == nullptr || g_device == nullptr || width == 0 || height == 0 || native_height == 0 ||
      native_width == 0) {
    return;
  }

  uint32_t render_width = width;
  uint32_t render_height = height;
  const auto [efbWidth, efbHeight] = vi::configured_fb_size();
  // A line target sizes the render target exactly, including below 1x; otherwise the EFB workspace is the floor.
  if (efbWidth != 0 && efbHeight != 0 && !window::frame_buffer_line_target()) {
    render_width = std::max(render_width, efbWidth);
    render_height = std::max(render_height, efbHeight);
  }

  const auto requestedRenderSize = RenderTargetSize{render_width, render_height};
  const auto clampedRenderSize = clamp_frame_buffer_size(render_width, render_height);
  render_width = clampedRenderSize.width;
  render_height = clampedRenderSize.height;
  if (requestedRenderSize.width != render_width || requestedRenderSize.height != render_height) {
    Log.warn("Render target {}x{} exceeds the safe framebuffer budget (max {}, practical max {} / {} pixels); "
             "clamping to {}x{}",
             requestedRenderSize.width, requestedRenderSize.height, g_graphicsConfig.maxTextureDimension2D,
             render_size_limits::kMaxFramebufferDimension, render_size_limits::kMaxFramebufferPixels, render_width,
             render_height);
  }

  const uint32_t currentWidth = g_frameBuffer.texture ? g_frameBuffer.texture->width : 0;
  const uint32_t currentHeight = g_frameBuffer.texture ? g_frameBuffer.texture->height : 0;
  const bool sizeChanged = g_graphicsConfig.surfaceWidth != native_width ||
                           g_graphicsConfig.surfaceHeight != native_height || currentWidth != render_width ||
                           currentHeight != render_height;
  if (!force && !sizeChanged) {
    return;
  }
  if (sizeChanged) {
    gx::clear_display_copy_cache();
    gfx::clear_caches();
    clear_present_source_override();
    Log.info("Render target {}x{} for a {}x{} surface", render_width, render_height, native_width, native_height);
  }
  // The swapchain follows the window's size by itself; aurora only tracks it.
  g_graphicsConfig.surfaceWidth = native_width;
  g_graphicsConfig.surfaceHeight = native_height;
  if (!sizeChanged) {
    return;
  }
  g_frameBuffer = create_render_texture(render_width, render_height, true);
  g_frameBufferResolved = create_render_texture(render_width, render_height, false);
  g_depthBuffer = create_depth_texture(render_width, render_height);
}

void cache_shutdown() {}
} // namespace aurora::gpu
