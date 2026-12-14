#include <aurora/aurora.h>

#ifdef AURORA_ENABLE_GX
#include "gfx/common.hpp"
#include "gfx/efb_ram_copy.hpp"
#include "gfx/pipeline_cache.hpp"
#include "gfx/texture_replacement.hpp"
#include "gx/gx.hpp"
#include "gx/fifo.hpp"
#include "gx/frame_interpolation.hpp"
#include "gx/shader_info.hpp"
#include "imgui.hpp"
#include "gpu/gpu.hpp"
#endif

#include "input.hpp"
#include "internal.hpp"
#include "window.hpp"

#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_thread.h>
#include <magic_enum.hpp>

#include "system_info.hpp"
#include "aurora/profiling.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include <atomic>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "gx/gx_worker.hpp"

#ifdef AURORA_ENABLE_GX
namespace aurora::gx {
// Producer pacing feedback for the adaptive slot count, defined in lib/gx/shader_info.cpp;
// declared here so the C entry point at the bottom of this file can forward to it.
void report_producer_paced(bool paced) noexcept;
void report_presentation_health(uint32_t reasons) noexcept;
} // namespace aurora::gx
#endif

namespace aurora {
AuroraConfig g_config;
uint32_t g_sdlCustomEventsStart;
char g_gameName[4];
std::atomic<AuroraFrameWorkerWaitCallback> g_frameWorkerWaitCallback{nullptr};
// Time the producer (any thread but the frame worker and the GX thread) spent blocked waiting for the frame worker.
std::atomic<uint64_t> g_producerFrameWorkerWaitNanos{0};
// Presentation schedule for the frame being sealed, set by the producer. Jobs carry absolute
// deadlines derived from it, so the presenter cannot drift. Zero means present when ready.
std::atomic<uint64_t> g_presentScheduleBaseNanos{0};
std::atomic<uint64_t> g_presentScheduleIntervalNanos{0};
// aurora_set_seal_present_schedule: the base is the frame's ready time, not a retrace boundary.
std::atomic<bool> g_presentScheduleSealAnchored{false};
// aurora_set_paced_present_schedule: when the frame being sealed was due on the producer's schedule (0: not paced).
std::atomic<uint64_t> g_presentScheduleDueNanos{0};
// aurora_set_display_variable_refresh: 1 the screen follows the frames, 0 a fixed refresh rate, -1 unknown.
std::atomic<int> g_displayVariableRefresh{-1};
std::atomic<uint64_t> g_interpEncodeNanos{0};
std::atomic<uint64_t> g_interpEncodedFrames{0};
std::atomic<uint64_t> g_supersededJobs{0};
std::atomic<uint64_t> g_frameLatencyNanos{0};
std::atomic<uint64_t> g_frameLatencyCount{0};
std::atomic<uint64_t> g_frameLatencyMaxNanos{0};
// The refresh period of the screen the window is on (window.cpp note_display_refresh), 0 when unknown.
std::atomic<uint64_t> g_displayPeriodNanos{0};
// The swapchain's present mode blocks each present until a refresh (Fifo); gpu.cpp apply_present_mode sets it.
std::atomic<bool> g_presentWaitsForRefresh{false};

void note_display_refresh(float hz) noexcept {
  g_displayPeriodNanos.store(hz > 1.0f ? static_cast<uint64_t>(1e9 / hz) : 0, std::memory_order_release);
}
std::atomic<bool> g_metalfxRequested{false};
std::atomic<bool> g_metalfxSupported{false};
std::atomic<AuroraMetalFXStatus> g_metalfxStatus{AURORA_METALFX_DISABLED};

namespace {
Module Log("aurora");

std::atomic<uint32_t> g_captureFrame{UINT32_MAX};
std::string g_captureOutputPath;

using PresentClock = std::chrono::steady_clock;

struct PresentTimingSample {
  PresentClock::time_point presentedAt{};
  std::chrono::nanoseconds interval{};
  // Slot carried a copy of the native image instead of replayed interpolation, so the present
  // counts toward the rate but shows no new motion.
  bool duplicated = false;
};

std::mutex g_presentTimingMutex;
std::array<PresentTimingSample, 512> g_presentTimingSamples{};
size_t g_presentTimingWriteIndex = 0;
size_t g_presentTimingSampleCount = 0;
std::optional<PresentClock::time_point> g_lastSuccessfulPresent;
uint64_t g_totalPresentCount = 0;

void wait_until_precise(PresentClock::time_point deadline) noexcept {
  // Busy-spin tail covering the waitable timer's wakeup jitter. 150 us was not enough in
  // practice; 400 us absorbs the observed overshoot, about 1.6 ms of one core at 240 Hz.
  constexpr auto kSpinWindow = std::chrono::microseconds(400);
  auto now = PresentClock::now();
  if (now >= deadline) {
    return;
  }

  const auto timerDeadline = deadline - now > kSpinWindow ? deadline - kSpinWindow : deadline;
#if defined(_WIN32)
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
  struct HighResolutionTimer {
    HANDLE handle = ::CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                             TIMER_MODIFY_STATE | SYNCHRONIZE);
    ~HighResolutionTimer() {
      if (handle != nullptr) {
        ::CloseHandle(handle);
      }
    }
  };
  static thread_local HighResolutionTimer timer;
  if (timer.handle != nullptr && timerDeadline > now) {
    const auto remaining100ns =
        std::chrono::duration_cast<std::chrono::duration<int64_t, std::ratio<1, 10000000>>>(
            timerDeadline - now);
    LARGE_INTEGER due{};
    due.QuadPart = -std::max<int64_t>(remaining100ns.count(), 1);
    if (::SetWaitableTimerEx(timer.handle, &due, 0, nullptr, nullptr, nullptr, 0) != FALSE) {
      ::WaitForSingleObject(timer.handle, INFINITE);
    }
  } else
#endif
  {
    std::this_thread::sleep_until(timerDeadline);
  }

  while (PresentClock::now() < deadline) {
#if defined(_WIN32)
    YieldProcessor();
#else
    std::this_thread::yield();
#endif
  }
}

void record_successful_present(bool, uint32_t,
                               std::chrono::nanoseconds,
                               std::chrono::nanoseconds,
                               std::chrono::nanoseconds,
                               std::chrono::nanoseconds,
                               std::chrono::nanoseconds,
                               std::chrono::nanoseconds, bool duplicated,
                               uint32_t, std::chrono::nanoseconds) noexcept {
  const auto now = PresentClock::now();
  std::chrono::nanoseconds interval{};
  {
    std::lock_guard lock(g_presentTimingMutex);
    if (g_lastSuccessfulPresent) {
      interval = std::chrono::duration_cast<std::chrono::nanoseconds>(now - *g_lastSuccessfulPresent);
    }
    g_lastSuccessfulPresent = now;
    g_presentTimingSamples[g_presentTimingWriteIndex] = {
        .presentedAt = now,
        .interval = interval,
        .duplicated = duplicated,
    };
    g_presentTimingWriteIndex = (g_presentTimingWriteIndex + 1) % g_presentTimingSamples.size();
    g_presentTimingSampleCount = std::min(g_presentTimingSampleCount + 1, g_presentTimingSamples.size());
    ++g_totalPresentCount;
  }
}

AuroraPresentTiming snapshot_present_timing() noexcept {
  constexpr auto kWindow = std::chrono::seconds(1);
  const auto cutoff = PresentClock::now() - kWindow;
  std::vector<double> milliseconds;
  uint64_t totalPresentCount = 0;
  size_t newMotionSamples = 0;
  {
    std::lock_guard lock(g_presentTimingMutex);
    totalPresentCount = g_totalPresentCount;
    milliseconds.reserve(g_presentTimingSampleCount);
    for (size_t i = 0; i < g_presentTimingSampleCount; ++i) {
      const auto& sample = g_presentTimingSamples[i];
      if (sample.presentedAt >= cutoff && sample.interval.count() > 0) {
        milliseconds.push_back(
            std::chrono::duration<double, std::milli>(sample.interval).count());
        if (!sample.duplicated) {
          ++newMotionSamples;
        }
      }
    }
  }

  AuroraPresentTiming result{
      .totalPresentCount = totalPresentCount,
      .sampleCount = static_cast<uint32_t>(milliseconds.size()),
  };
  if (milliseconds.empty()) {
    return result;
  }

  double totalMilliseconds = 0.0;
  for (const double value : milliseconds) {
    totalMilliseconds += value;
  }
  result.averageFrameTimeMs = totalMilliseconds / static_cast<double>(milliseconds.size());
  result.framesPerSecond = result.averageFrameTimeMs > 0.0 ? 1000.0 / result.averageFrameTimeMs : 0.0;
  // Duplicated presentation slots keep the presented cadence but carry no new
  // motion; scale them out so this reads as the rate the eye actually sees.
  result.effectiveFramesPerSecond =
      result.framesPerSecond *
      (static_cast<double>(newMotionSamples) / static_cast<double>(milliseconds.size()));
  for (const double value : milliseconds) {
    const double difference = value - result.averageFrameTimeMs;
    result.jitterMs += difference * difference;
  }
  result.jitterMs = std::sqrt(result.jitterMs / static_cast<double>(milliseconds.size()));
  std::sort(milliseconds.begin(), milliseconds.end());
  result.p95FrameTimeMs =
      milliseconds[static_cast<size_t>(std::floor(static_cast<double>(milliseconds.size() - 1) * 0.95))];
  return result;
}

// ImGui draw data lives in the shared context, so starting the next ImGui frame destroys draw
// lists the sealed slots still replay. That is why ImGui callers wait for DONE, not SEALED.
enum class ImGuiFramePolicy {
  // Start ImGui's next frame as part of renderer preparation, as the
  // synchronous path always has.
  Immediate,
  // Leave it unstarted; the caller owes an imgui::new_frame() once it has
  // finished replaying this frame's draw data.
  Deferred,
};

bool begin_frame_impl(bool pumpEvents, ImGuiFramePolicy imguiPolicy = ImGuiFramePolicy::Immediate,
                      bool* imguiNewFrameOwed = nullptr) noexcept;
bool begin_frame_render_state_impl(ImGuiFramePolicy imguiPolicy, bool* imguiNewFrameOwed) noexcept;
void end_frame_impl(bool pumpEvents, bool drainFifo, bool present = true);

// The two publication points of a frame-worker cycle, cleared together under `mutex`. Sealed:
// producer-shared renderer state is free again. Done: slots encoded, presented, ImGui restarted.
enum class FrameWorkerPhase {
  Sealed,
  Done,
};

struct FrameWorkerState {
  std::mutex mutex;
  std::condition_variable cv;
  std::thread thread;
  std::thread::id threadId{};
  bool started = false;
  bool stop = false;
  bool jobPending = false;
  // Readiness is polled thousands of times per frame, so these flags double as a publication
  // barrier. `sealed` is released before `ready`, and both are cleared under `mutex`.
  std::atomic_bool sealed{true};
  std::atomic_bool ready{true};
  bool framePrepared = false;
  bool prepareAllowed = false;
  bool present = true;  // the pending job's frame is presented (false: aurora_end_frame_unpresented)
};

FrameWorkerState g_frameWorker;

bool frame_worker_requested() noexcept {
#ifdef AURORA_ENABLE_GX
  static const bool enabled = [] {
#if defined(__APPLE__)
    // ImGui's SDL backend may raise an SDL window from ImGui::NewFrame(). On
    // macOS that reaches AppKit, whose window operations are main-thread-only;
    // doing it on the frame worker terminates the process with EXC_BREAKPOINT.
    // Keep all SDL/ImGui work on the calling thread until the worker no longer
    // owns frame preparation on Apple platforms.
    return false;
#endif
#if defined(_WIN32)
    // RenderDoc's D3D12 layer is injected before Aurora starts and needs device and command
    // ownership on one thread, so keep frame submission synchronous there.
    if (::GetModuleHandleW(L"renderdoc.dll") != nullptr) {
      return false;
    }
#endif
    return true;
  }();
#if defined(_WIN32)
  static const bool renderDocLoaded = ::GetModuleHandleW(L"renderdoc.dll") != nullptr;
  if (renderDocLoaded) {
    static const bool logged = [] {
      Log.info("Disabled asynchronous frame submission worker for RenderDoc capture");
      return true;
    }();
    (void)logged;
  }
#endif
  return enabled;
#else
  return false;
#endif
}

#ifdef AURORA_ENABLE_GX
// Returns false when a stop request was observed mid-cycle.
bool run_frame_worker_cycle(gfx::SealedFrame& sealedFrame) noexcept;
#endif

void frame_worker_main() noexcept {
  {
    std::lock_guard lock(g_frameWorker.mutex);
    g_frameWorker.threadId = std::this_thread::get_id();
  }

#ifdef AURORA_ENABLE_GX
  // Owned by the worker for its whole lifetime so the sealed pass vector and
  // its pooled command lists keep their capacity across frames.
  gfx::SealedFrame sealedFrame;
#endif

  for (;;) {
    {
      std::unique_lock lock(g_frameWorker.mutex);
      g_frameWorker.cv.wait(lock, [] { return g_frameWorker.stop || g_frameWorker.jobPending; });
      if (g_frameWorker.stop) {
        break;
      }
      g_frameWorker.jobPending = false;
    }

    // The CPU already decoded the sealed frame at its GX boundary; the worker only owns
    // encode/submit/present, so it never touches the producer's next FIFO buffer.
#ifdef AURORA_ENABLE_GX
    if (!run_frame_worker_cycle(sealedFrame)) {
      break;
    }
#endif
  }

  // A stop request can unblock either wait above mid-cycle, so release both phases before
  // stop_frame_worker() joins.
  {
    std::lock_guard lock(g_frameWorker.mutex);
    g_frameWorker.sealed.store(true, std::memory_order_release);
    g_frameWorker.ready.store(true, std::memory_order_release);
  }
  g_frameWorker.cv.notify_all();
}

void ensure_frame_worker_started() noexcept {
  if (!frame_worker_requested()) {
    return;
  }
  std::lock_guard lock(g_frameWorker.mutex);
  if (g_frameWorker.started) {
    return;
  }
  g_frameWorker.stop = false;
  g_frameWorker.jobPending = false;
  g_frameWorker.sealed.store(true, std::memory_order_release);
  g_frameWorker.ready.store(true, std::memory_order_release);
  g_frameWorker.prepareAllowed = false;
  g_frameWorker.started = true;
  g_frameWorker.thread = std::thread(frame_worker_main);
  Log.info("Enabled bounded asynchronous frame submission worker");
}

bool frame_worker_phase_reached(FrameWorkerPhase phase) noexcept {
  return phase == FrameWorkerPhase::Sealed ? g_frameWorker.sealed.load(std::memory_order_acquire)
                                           : g_frameWorker.ready.load(std::memory_order_acquire);
}

bool wait_for_frame_worker_private_for(FrameWorkerPhase phase, std::chrono::microseconds timeout) noexcept;

void wait_for_frame_worker_private(FrameWorkerPhase phase) noexcept {
  constexpr auto kWaitServiceInterval = std::chrono::milliseconds(1);
  while (!wait_for_frame_worker_private_for(phase, kWaitServiceInterval)) {
  }
}

bool wait_for_frame_worker_private_for(FrameWorkerPhase phase, std::chrono::microseconds timeout) noexcept {
  // Each phase's state is published before its flag is set, which keeps the common
  // display-list path out of the worker control mutex.
  if (frame_worker_phase_reached(phase)) {
    return true;
  }

  std::unique_lock lock(g_frameWorker.mutex);
  if (!g_frameWorker.started || g_frameWorker.threadId == std::this_thread::get_id()) {
    return true;
  }
  if (timeout <= std::chrono::microseconds::zero()) {
    return frame_worker_phase_reached(phase);
  }

  const auto waitStart = std::chrono::steady_clock::now();
  const bool reached =
      g_frameWorker.cv.wait_for(lock, timeout, [phase] { return frame_worker_phase_reached(phase); });
  if (!gx::worker::on_gx_thread()) {
    // The producer's frame time spent blocked on the frame worker (aurora_take_frame_worker_wait_nanos).
    g_producerFrameWorkerWaitNanos.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                 std::chrono::steady_clock::now() - waitStart)
                                                 .count()),
                                             std::memory_order_relaxed);
  }
  if (reached) {
    return true;
  }

  lock.unlock();
  // Both phases service the guest's alarm/retrace pump identically; the
  // producer must keep its own timing alive however long it waits.
  run_frame_worker_wait_callback();
  return false;
}

void stop_frame_worker() noexcept {
  {
    std::lock_guard lock(g_frameWorker.mutex);
    if (!g_frameWorker.started) {
      return;
    }
    g_frameWorker.stop = true;
    g_frameWorker.prepareAllowed = true;
  }
  g_frameWorker.cv.notify_all();
  if (g_frameWorker.thread.joinable()) {
    g_frameWorker.thread.join();
  }
  std::lock_guard lock(g_frameWorker.mutex);
  g_frameWorker.started = false;
  g_frameWorker.threadId = {};
  g_frameWorker.framePrepared = false;
}

uint32_t align_to(uint32_t value, uint32_t alignment) noexcept {
  return (value + alignment - 1) & ~(alignment - 1);
}

void append_u16(std::ofstream& out, uint16_t value) {
  const char bytes[] = {static_cast<char>(value), static_cast<char>(value >> 8)};
  out.write(bytes, sizeof(bytes));
}

void append_u32(std::ofstream& out, uint32_t value) {
  const char bytes[] = {static_cast<char>(value), static_cast<char>(value >> 8),
                        static_cast<char>(value >> 16), static_cast<char>(value >> 24)};
  out.write(bytes, sizeof(bytes));
}

bool write_bmp(const char* path, const uint8_t* pixels, uint32_t width, uint32_t height,
               uint32_t bytesPerRow, bool bgra) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return false;
  constexpr uint32_t pixelOffset = 14 + 40;
  const uint32_t imageSize = width * height * 4;
  out.write("BM", 2);
  append_u32(out, pixelOffset + imageSize);
  append_u16(out, 0);
  append_u16(out, 0);
  append_u32(out, pixelOffset);
  append_u32(out, 40);
  append_u32(out, width);
  append_u32(out, height);
  append_u16(out, 1);
  append_u16(out, 32);
  append_u32(out, 0);
  append_u32(out, imageSize);
  append_u32(out, 2835);
  append_u32(out, 2835);
  append_u32(out, 0);
  append_u32(out, 0);
  std::vector<uint8_t> row(width * 4);
  for (uint32_t y = height; y-- > 0;) {
    const auto* source = pixels + static_cast<size_t>(y) * bytesPerRow;
    if (bgra) {
      out.write(reinterpret_cast<const char*>(source), row.size());
    } else {
      for (uint32_t x = 0; x < width; ++x) {
        row[x * 4 + 0] = source[x * 4 + 2];
        row[x * 4 + 1] = source[x * 4 + 1];
        row[x * 4 + 2] = source[x * 4 + 0];
        row[x * 4 + 3] = source[x * 4 + 3];
      }
      out.write(reinterpret_cast<const char*>(row.data()), row.size());
    }
  }
  return out.good();
}

#ifdef AURORA_ENABLE_GX
// GPU
using gpu::g_device;
std::recursive_mutex g_rendererGpuMutex;
std::mutex g_queueSubmitMutex;
// Surface ownership, held apart from the renderer mutex: a presentation slot touches the surface,
// its image and the queue, nothing recorded. Lock order is surface then renderer.
std::mutex g_surfaceMutex;
std::atomic<bool> g_surfaceReconfigurePending{false};
std::atomic<bool> g_surfaceRecreatePending{false};

void request_surface_reconfigure() noexcept {
  g_surfaceReconfigurePending.store(true, std::memory_order_release);
}

void request_surface_recreate() noexcept {
  g_surfaceRecreatePending.store(true, std::memory_order_release);
  g_surfaceReconfigurePending.store(true, std::memory_order_release);
}

struct PendingFrameCapture {
  gpu::TransferBuffer buffer;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t bytesPerRow = 0;
  uint64_t bufferSize = 0;
  bool bgra = false;
  std::string path;
};

std::optional<PendingFrameCapture> encode_frame_capture(gpu::Encoder& encoder, const gpu::PresentSource& source) {
  const uint32_t requestedFrame = g_captureFrame.load(std::memory_order_acquire);
  const uint32_t currentFrame = gfx::current_frame();
  if (requestedFrame == UINT32_MAX || currentFrame < requestedFrame) return std::nullopt;
  g_captureFrame.store(UINT32_MAX, std::memory_order_release);  // the first frame at or after the requested one
  if (!source.texture || source.texture->width == 0 || source.texture->height == 0) {
    Log.error("Frame {} capture has no present-source texture", currentFrame);
    return std::nullopt;
  }
  const auto format = source.texture->format;
  const bool bgra = format == SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM || format == SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM_SRGB;
  const bool rgba = format == SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM || format == SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB;
  if (!bgra && !rgba) {
    Log.error("Frame {} capture does not support texture format {}", currentFrame, static_cast<int>(format));
    return std::nullopt;
  }
  const uint32_t width = source.texture->width;
  const uint32_t height = source.texture->height;
  const uint32_t bytesPerRow = width * 4;
  const uint64_t bufferSize = static_cast<uint64_t>(bytesPerRow) * height;
  auto buffer = gpu::create_transfer_buffer(false, static_cast<uint32_t>(bufferSize));
  if (!buffer) {
    return std::nullopt;
  }
  gpu::download_from_texture(encoder, *source.texture, 0, 0, width, height, *buffer, 0, width);
  return PendingFrameCapture{
      .buffer = std::move(buffer),
      .width = width,
      .height = height,
      .bytesPerRow = bytesPerRow,
      .bufferSize = bufferSize,
      .bgra = bgra,
      .path = g_captureOutputPath,
  };
}

void complete_frame_capture(PendingFrameCapture& capture) {
  // A debugging aid: the capture's command buffer was submitted with the frame, so wait for the GPU.
  SDL_WaitForGPUIdle(g_device);
  const auto* pixels = static_cast<const uint8_t*>(SDL_MapGPUTransferBuffer(g_device, capture.buffer->handle, false));
  if (pixels == nullptr) {
    Log.error("Frame capture readback failed: {}", SDL_GetError());
    return;
  }
  if (write_bmp(capture.path.c_str(), pixels, capture.width, capture.height, capture.bytesPerRow, capture.bgra)) {
    Log.info("Captured rendered frame to '{}' ({}x{})", capture.path, capture.width, capture.height);
  } else {
    Log.error("Failed to write rendered frame capture to '{}'", capture.path);
  }
  SDL_UnmapGPUTransferBuffer(g_device, capture.buffer->handle);
}
#endif

// AuroraBackend is an anonymous C typedef enum, which magic_enum cannot
// reflect under this toolchain -- name it by hand for diagnostics.
constexpr const char* backend_name(AuroraBackend backend) noexcept {
  switch (backend) {
  case BACKEND_AUTO:
    return "Auto";
  case BACKEND_D3D11:
    return "D3D11";
  case BACKEND_D3D12:
    return "D3D12";
  case BACKEND_METAL:
    return "Metal";
  case BACKEND_VULKAN:
    return "Vulkan";
  case BACKEND_OPENGL:
    return "OpenGL";
  case BACKEND_OPENGLES:
    return "OpenGLES";
  case BACKEND_WEBGPU:
    return "WebGPU";
  case BACKEND_NULL:
    return "Null";
  }
  return "Unknown";
}

#ifdef AURORA_ENABLE_GX
// The SDL_GPU drivers per platform, most preferred first. Windows: Vulkan, which every release since v0.7.0 played on
// and which builds a new shader ~10x faster (Direct3D 12 compiles HLSL first, until shader_d3d12.cpp has it cached);
// Direct3D 12 for a PC whose Vulkan can't start (no driver, older Intel graphics, Windows on ARM).
constexpr std::array PreferredBackendOrder{
#if defined(__APPLE__)
    BACKEND_METAL,
#elif defined(_WIN32)
    BACKEND_VULKAN,
    BACKEND_D3D12,
#else
    BACKEND_VULKAN,
#endif
};
#else
constexpr std::array<AuroraBackend, 0> PreferredBackendOrder{};
#endif

bool g_initialFrame = false;

// Where Automatic's choice after Vulkan losses is kept: one line, "direct3d12", in the user folder.
std::string automatic_backend_file() {
  return std::string(g_config.userPath != nullptr ? g_config.userPath : "") + "/automatic-graphics-api.txt";
}

bool automatic_prefers_d3d12() {
#if defined(_WIN32) && defined(AURORA_ENABLE_GX)
  std::ifstream in(automatic_backend_file());
  std::string word;
  return static_cast<bool>(in >> word) && word == "direct3d12";
#else
  return false;
#endif
}

void remember_automatic_d3d12() {
  std::ofstream out(automatic_backend_file(), std::ios::trunc);
  out << "direct3d12\n";
}

// A Vulkan start that closes the game instead of failing (bug report #514: exit 1 at every start while it made the
// window's swapchain, likely in an overlay's Vulkan layer; #425's fallback to Direct3D 12 sees only a failed start).
// Automatic writes this file, the process id in it, before it starts Vulkan, and removes it at the first picture
// shown; a start that finds it from a process no longer running knows Vulkan took the game down there.
std::atomic_bool g_vulkanStartMarked{false};

std::string vulkan_start_file() {
  return std::string(g_config.userPath != nullptr ? g_config.userPath : "") + "/vulkan-start.txt";
}

#if defined(_WIN32) && defined(AURORA_ENABLE_GX)
// The file is there and the process that wrote it is gone (an empty file counts: written as it died). A process still
// running is another window of the game starting now (a replay beside the game), not a crash.
bool vulkan_start_died_before() {
  std::ifstream in(vulkan_start_file());
  if (!in) {
    return false;
  }
  unsigned long pid = 0;
  if (!(in >> pid) || pid == 0 || pid == GetCurrentProcessId()) {
    return true;
  }
  HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
  if (process == nullptr) {
    return true;
  }
  DWORD exitCode = 0;
  const bool running = GetExitCodeProcess(process, &exitCode) && exitCode == STILL_ACTIVE;
  CloseHandle(process);
  return !running;
}

void mark_vulkan_start() {
  std::ofstream out(vulkan_start_file(), std::ios::trunc);
  out << GetCurrentProcessId() << "\n";
  out.flush();
  g_vulkanStartMarked.store(true, std::memory_order_release);
}
#endif

void clear_vulkan_start_mark() {
  if (g_vulkanStartMarked.exchange(false, std::memory_order_acq_rel)) {
    std::remove(vulkan_start_file().c_str());
  }
}


AuroraInfo initialize(int argc, char* argv[], const AuroraConfig& config) noexcept {
  g_config = config;
  Log.info("Aurora initializing");
  log_system_information();
  if (g_config.appName == nullptr) {
    g_config.appName = "Aurora";
  } else {
    g_config.appName = strdup(g_config.appName);
  }
  if (g_config.userPath == nullptr) {
    g_config.userPath = SDL_GetPrefPath(nullptr, g_config.appName);
  } else {
    g_config.userPath = strdup(g_config.userPath);
  }
  if (g_config.cachePath == nullptr) {
    g_config.cachePath = SDL_GetPrefPath(nullptr, g_config.appName);
  } else {
    g_config.cachePath = strdup(g_config.cachePath);
  }
  if (g_config.resourcesPath == nullptr) {
    g_config.resourcesPath = SDL_GetBasePath();
  } else {
    g_config.resourcesPath = strdup(g_config.resourcesPath);
  }
  if (g_config.pipelineCachePath == nullptr) {
    g_config.pipelineCachePath = g_config.cachePath;
  } else {
    g_config.pipelineCachePath = strdup(g_config.pipelineCachePath);
  }
  if (g_config.msaa == 0) {
    g_config.msaa = 1;
  }
  if (g_config.maxTextureAnisotropy == 0) {
    g_config.maxTextureAnisotropy = 16;
  }
  ASSERT(window::initialize(), "Error initializing window");

  g_sdlCustomEventsStart = SDL_RegisterEvents(2);
  ASSERT(g_sdlCustomEventsStart, "Failed to allocate user events: {}", SDL_GetError());
  ASSERT(window::initialize_event_watch(), "Error initializing SDL event watch");

#ifdef AURORA_ENABLE_GX
  /* Attempt to create a window using the calling application's desired backend */
  const AuroraBackend requestedBackend = config.desiredBackend;
  AuroraBackend selectedBackend = requestedBackend;
  bool windowCreated = false;
  std::string firstGraphicsError;
  const auto rememberGraphicsError = [&] {
    if (firstGraphicsError.empty() && SDL_GetError()[0] != '\0') {
      firstGraphicsError = SDL_GetError();
    }
  };
  if (selectedBackend != BACKEND_AUTO) {
    Log.info("Requested graphics backend: {}", backend_name(selectedBackend));
    if (window::create_window(selectedBackend)) {
      if (gpu::initialize(selectedBackend)) {
        windowCreated = true;
      } else {
        rememberGraphicsError();
        gpu::shutdown();
        window::destroy_window();
      }
    } else {
      rememberGraphicsError();
      Log.error("Failed to create a window for backend {}: {}", backend_name(selectedBackend),
                SDL_GetError());
    }
    if (!windowCreated) {
      /* An explicitly requested backend that cannot be brought up falls back to the BACKEND_AUTO
       * search instead of aborting, and the substitution is always reported. */
      Log.error("Requested graphics backend {} is unavailable on this system; "
                "falling back to automatic selection",
                backend_name(requestedBackend));
    }
  }

  if (!windowCreated) {
    std::vector<AuroraBackend> order(PreferredBackendOrder.begin(), PreferredBackendOrder.end());
#if defined(_WIN32)
    if (requestedBackend == BACKEND_AUTO && vulkan_start_died_before()) {
      std::remove(vulkan_start_file().c_str());
      remember_automatic_d3d12();
      Log.error("Vulkan closed the game before its first picture last time (likely an overlay's Vulkan "
                "layer): Automatic picks Direct3D 12 first on this PC from now on ({})",
                automatic_backend_file());
    }
#endif
    if (requestedBackend == BACKEND_AUTO && automatic_prefers_d3d12()) {
      Log.info("Automatic graphics backend: Direct3D 12 first (Vulkan failed on this PC before; {})",
               automatic_backend_file());
      std::stable_partition(order.begin(), order.end(), [](AuroraBackend b) { return b == BACKEND_D3D12; });
    }
    // The backend asked for by name already failed above: not again (a second Vulkan swapchain after a failed one is
    // where a broken overlay layer made the Vulkan loader abort the game, bug report #425).
    if (requestedBackend != BACKEND_AUTO) {
      std::erase(order, requestedBackend);
    }
    bool vulkanFailed = false;
    for (const auto backendType : order) {
      selectedBackend = backendType;
#if defined(_WIN32)
      if (requestedBackend == BACKEND_AUTO && backendType == BACKEND_VULKAN) {
        mark_vulkan_start();
      }
#endif
      if (!window::create_window(selectedBackend)) {
        rememberGraphicsError();
        vulkanFailed = vulkanFailed || backendType == BACKEND_VULKAN;
        clear_vulkan_start_mark();
        continue;
      }
#if defined(_WIN32)
      // Test hook: AURORA_TEST_VULKAN_START_CRASHES=1 makes Automatic's Vulkan start crash as an overlay's layer did in
      // bug report #514 (an access violation, exit 1): the next start must go to Direct3D 12.
      if (backendType == BACKEND_VULKAN && g_vulkanStartMarked.load(std::memory_order_acquire)) {
        const char* crash = std::getenv("AURORA_TEST_VULKAN_START_CRASHES");
        if (crash != nullptr && crash[0] == '1') {
          volatile int* volatile nowhere = nullptr;
          *nowhere = 514;
        }
      }
#endif
      if (gpu::initialize(selectedBackend)) {
        windowCreated = true;
        break;
      } else {
        rememberGraphicsError();
        clear_vulkan_start_mark();
        vulkanFailed = vulkanFailed || backendType == BACKEND_VULKAN;
        // The failed device goes with its window. Kept, it was the device the next backend's gpu::initialize took
        // (it makes one only when there is none): Direct3D 12 was never tried, the same Vulkan device claimed the
        // new window, and with RivaTuner/Overwolf/FPS Monitor's Vulkan layers in the game that second swapchain
        // made the Vulkan loader abort (0xc0000409, bug report #425: "vkCreateSwapchainKHR Terminator: device
        // handle").
        gpu::shutdown();
        window::destroy_window();
      }
    }
#if defined(_WIN32)
    // Vulkan gave no picture in the window and Direct3D 12 did: Automatic starts on Direct3D 12 on this PC from now
    // on, as after two Vulkan device losses, so no later start goes through the failing Vulkan swapchain again.
    if (windowCreated && vulkanFailed && requestedBackend == BACKEND_AUTO && selectedBackend == BACKEND_D3D12) {
      remember_automatic_d3d12();
      Log.error("Vulkan could not start here ({}): this run is on Direct3D 12, and Automatic picks it first on this "
                "PC from now on ({})",
                firstGraphicsError, automatic_backend_file());
    }
#endif
  }

  if (!windowCreated) {
    if (firstGraphicsError.empty()) firstGraphicsError = "No supported graphics backend is available";
    SDL_SetError("%s", firstGraphicsError.c_str());
    Log.error("Graphics initialization failed: {}", firstGraphicsError);
    return {
        .initializationStatus = AURORA_INITIALIZATION_GRAPHICS_UNAVAILABLE,
        .initializationError = SDL_GetError(),
    };
  }
  if (requestedBackend != BACKEND_AUTO && selectedBackend != requestedBackend) {
    Log.error("Graphics backend fallback in effect: video.graphics_api requested {}, "
              "running on {}",
              backend_name(requestedBackend), backend_name(selectedBackend));
  }

#else
  AuroraBackend selectedBackend = BACKEND_NULL;
  ASSERT(window::create_window(BACKEND_NULL), "Error creating window: {}", SDL_GetError());
  ASSERT(window::create_renderer(), "Failed to initialize SDL renderer: {}", SDL_GetError());
#endif

  window::show_window();

#ifdef AURORA_ENABLE_GX
  gfx::initialize();

  g_metalfxSupported.store(false);
  g_metalfxStatus.store(AURORA_METALFX_UNSUPPORTED);

  imgui::create_context();
#endif
  const auto size = window::get_window_size();
  Log.info("Using framebuffer size {}x{} scale {}", size.fb_width, size.fb_height, size.scale);
#ifdef AURORA_ENABLE_GX
  if (g_config.imGuiInitCallback != nullptr) {
    g_config.imGuiInitCallback(&size);
  }
  imgui::initialize();
#endif

  g_initialFrame = true;
  g_config.desiredBackend = selectedBackend;
  return {
      .backend = selectedBackend,
      .userPath = g_config.userPath,
      .cachePath = g_config.cachePath,
      .window = window::get_sdl_window(),
      .windowSize = size,
#ifdef AURORA_ENABLE_GX
      .gpuName = gpu::adapter_name(),
      .gpuCompatActive = gpu::g_safeVertexFetch,
      .gpuIntegrated = gpu::adapter_integrated(),
      .gpuMemoryBytes = gpu::adapter_memory_bytes(),
#endif
  };
}

#ifdef AURORA_ENABLE_GX
struct PresentationImage {
  gpu::TextureWithSampler texture;
};

struct PresentationJob {
  std::shared_ptr<PresentationImage> image;
  uint32_t logicalFrame = 0;
  // Absolute deadline on PresentClock stamped by the producer's schedule.
  // Default (epoch) means "present as soon as ready" (no software pacing).
  PresentClock::time_point presentAt{};
  bool interpolated = false;
  // Slot carries a copy of the native image rather than a replayed interpolation. It counts as a
  // present but not toward effectiveFramesPerSecond.
  bool duplicated = false;
  // Whole display periods the group slid forward at encode time (late group).
  uint32_t slidPeriods = 0;
  // The sealed frame (gx::sealed_frame_sequence) and this job's place in its group: 0 is the frame itself, k its
  // k-th inserted frame in Predict (the glide starts from the last one shown).
  uint64_t sequence = 0;
  uint32_t slot = 0;
  // When the frame was ready, on the frame's own image only (frame latency diagnostics).
  PresentClock::time_point readyAt{};
  // An inserted frame kept a refresh after the previous present (presenter_main). False when the frame's slots come
  // faster than the screen refreshes (240 on 144 Hz): then each goes out at its own time and the screen keeps the
  // newest, since spacing them a refresh apart would push every later slot off its own time.
  bool spaced = true;
  // Pacing stats (aurora_take_pacing_stats): where in game time the picture is (game frames presented, the inserted
  // frames at their fraction of one), and whether it is a game frame's own image.
  double position = 0;
  bool frameImage = false;
  bool alone = false;  // a game frame's own image with no inserted frames after it
};

// Presentation cadence (aurora_take_pacing_stats): the presents of the current window (presenter thread) and their
// counters; read and reset by the producer.
struct PacingPresent {
  int64_t ns;
  double position;
  bool frameImage;
};
std::mutex g_pacingMutex;
std::vector<PacingPresent> g_pacingPresents;
PresentClock::time_point g_pacingWindowStart = PresentClock::now();
uint64_t g_pacingFramesAlone = 0, g_pacingLateSlots = 0, g_pacingHolds = 0;
double g_pacingHoldMsSum = 0, g_pacingHoldMsMax = 0;
std::atomic<uint64_t> g_queueDroppedJobs{0};
// For the inserted-frame controller in a paced producer (end_frame): inserted frames presented late since its last
// look.
std::atomic<uint64_t> g_lateSlotsForController{0};
// How far past its hold target (PresentHold::until) the last paced frame's image was ready (frame worker thread).
std::atomic<int64_t> g_heldFrameLateNanos{0};
// Game frames presented, for PresentationJob::position (frame worker thread).
uint64_t g_presentedGameFrames = 0;

void pacing_note_present(PresentClock::time_point at, const PresentationJob& job, bool late) {
  // AURORA_PRESENT_LOG=<file> (measurements): one line per present, its steady-clock nanoseconds (QPC-based, to
  // join with PresentMon's present times), slot in its game frame, the frame's slot count and its game position.
  static FILE* const s_log = [] {
    const char* path = std::getenv("AURORA_PRESENT_LOG");
    FILE* f = path != nullptr && *path ? std::fopen(path, "w") : nullptr;
    if (f != nullptr) std::setvbuf(f, nullptr, _IOFBF, 1 << 16);
    return f;
  }();
  if (s_log != nullptr) {
    std::fprintf(s_log, "%lld %u %d %.4f %d\n", static_cast<long long>(at.time_since_epoch().count()), job.slot,
                 job.frameImage ? 1 : 0, job.position, late ? 1 : 0);
    static unsigned s_lines = 0;
    if (++s_lines % 256 == 0) std::fflush(s_log);
  }
  std::lock_guard lock(g_pacingMutex);
  if (g_pacingPresents.size() < 4096) {
    g_pacingPresents.push_back({at.time_since_epoch().count(), job.position, job.frameImage});
  }
  if (job.alone) ++g_pacingFramesAlone;
  if (late) ++g_pacingLateSlots;
}

void pacing_note_hold(double ms) {
  std::lock_guard lock(g_pacingMutex);
  ++g_pacingHolds;
  g_pacingHoldMsSum += ms;
  g_pacingHoldMsMax = (std::max)(g_pacingHoldMsMax, ms);
}

// The present hold (aurora_set_paced_present_schedule), as Dolphin's PresentStats::HoldOffsetMs/PresentHoldUntil: a
// window of the last 120 frames' arrivals (ms after their due times), their 99th percentile less those a whole game
// frame or more past the window's median (stalls), at most 8 ms of hold. Frame worker thread.
// The 99th, not Dolphin's 95th: a frame whose rollback starts at its boundary (the other player's input came in the
// last few ms of the pacing wait, as at ~65 ms ping) is ~2-6 ms late. Such frames came ~2 a second in a prod match
// (3% of frames), under the 95th's 6 of 120, so the hold skipped them and each was shown late. With the 99th (3 of
// 120) paired matches had less uneven motion in 8 of 8 (1.2-1.4% vs 1.6-1.8%) for 0.35-0.8 ms more hold on average
// (docs/frame-pacing.md).
struct PresentHold {
  static constexpr size_t Window = 120;
  static constexpr size_t MinSamples = 20;
  static constexpr double MaxHoldMs = 8.0;
  static constexpr double StallMs = 1000.0 * 1001.0 / 60000.0;
  std::array<double, Window> arrivals{};
  size_t count = 0;

  std::optional<double> offset_ms() const {
    const size_t n = (std::min)(count, Window);
    if (n < MinSamples) return std::nullopt;
    std::array<double, Window> kept;
    std::copy(arrivals.begin(), arrivals.begin() + n, kept.begin());
    std::nth_element(kept.begin(), kept.begin() + n / 2, kept.begin() + n);
    const double line = kept[n / 2] + StallMs;
    size_t m = 0;
    for (size_t i = 0; i < n; ++i) {
      if (arrivals[i] < line) kept[m++] = arrivals[i];
    }
    if (m < MinSamples) return std::nullopt;
    // AURORA_PRESENT_HOLD_PERCENTILE (A/B runs): the percentile of the arrivals held to (99; 95 = Dolphin's).
    static const double quantile = [] {
      const char* v = std::getenv("AURORA_PRESENT_HOLD_PERCENTILE");
      const double p = v != nullptr ? std::atof(v) : 99.0;
      return std::clamp(p, 1.0, 100.0) / 100.0;
    }();
    const auto nth = kept.begin() + static_cast<ptrdiff_t>(quantile * static_cast<double>(m - 1));
    std::nth_element(kept.begin(), nth, kept.begin() + m);
    return *nth;
  }

  // When to show the frame that is ready `now` and was due at `dueNanos` (0: not paced, shown at once).
  PresentClock::time_point until(uint64_t dueNanos, PresentClock::time_point now) {
    // Not on macOS: there the frames present on the producer's own thread (publish_presentations), so a hold would
    // hold the game itself, past its slack when long (Dolphin caps its hold at the CPU's sleep for that reason).
    // AURORA_PRESENT_HOLD=1 turns it on there for measurements, =0 off elsewhere (A/B runs).
    static const bool enabled = [] {
      const char* v = std::getenv("AURORA_PRESENT_HOLD");
#if defined(__APPLE__)
      return v != nullptr && std::strcmp(v, "0") != 0;
#else
      return v == nullptr || std::strcmp(v, "0") != 0;
#endif
    }();
    if (!enabled || dueNanos == 0) {
      count = 0;
      return now;
    }
    const PresentClock::time_point due{std::chrono::nanoseconds{dueNanos}};
    const double arrival = std::chrono::duration<double, std::milli>(now - due).count();
    PresentClock::time_point held = now;
    if (const auto offset = offset_ms()) {
      const auto target = due + std::chrono::duration_cast<PresentClock::duration>(
                                    std::chrono::duration<double, std::milli>(*offset));
      // AURORA_PRESENT_HOLD_MAX_MS (A/B runs): the longest hold (8 ms, as Dolphin's).
      static const double maxHoldMs = [] {
        const char* v = std::getenv("AURORA_PRESENT_HOLD_MAX_MS");
        return v != nullptr ? std::atof(v) : MaxHoldMs;
      }();
      const auto cap = now + std::chrono::duration_cast<PresentClock::duration>(
                                 std::chrono::duration<double, std::milli>(maxHoldMs));
      held = std::clamp(target, now, cap);
      g_heldFrameLateNanos.store(std::chrono::duration_cast<std::chrono::nanoseconds>(now - target).count(),
                                 std::memory_order_relaxed);
    }
    arrivals[count++ % Window] = arrival;
    if (held > now) pacing_note_hold(std::chrono::duration<double, std::milli>(held - now).count());
    return held;
  }
};
PresentHold g_presentHold;

std::array<std::vector<std::shared_ptr<PresentationImage>>, gx::MaxInterpolatedFrames + 1>
    g_presentationImagePools;

std::shared_ptr<PresentationImage> acquire_presentation_image(size_t slot, uint32_t width,
                                                              uint32_t height) {
  auto& pool = g_presentationImagePools.at(slot);
  // A use count of one means only the pool holds the image, so no job can be reading it. Idle
  // images from an older surface size are dropped here instead of leaking for the run.
  for (auto it = pool.begin(); it != pool.end();) {
    const auto& image = *it;
    if (image->texture.texture && image->texture.texture->width == width && image->texture.texture->height == height) {
      if (image.use_count() == 1) {
        return image;
      }
      ++it;
      continue;
    }
    if (image.use_count() == 1) {
      it = pool.erase(it);
    } else {
      ++it;
    }
  }

  auto image = std::make_shared<PresentationImage>();
  image->texture = gpu::create_render_texture(width, height, false);
  if (image->texture.texture) {
    pool.emplace_back(image);
  }
  return image;
}

// NSMBW V-Sync: how long the last presentation waited to acquire a swapchain image. A long wait
// means the flip queue is backed up (frames queued while V-Sync was switched on); with the game's
// clock locked to the display that backlog never drains by itself, so the presenter drops a frame.
std::atomic<int64_t> g_lastAcquireNanos{0};
// When the presenter last called present (presenter thread only).
PresentClock::time_point g_lastPresentCall{};

bool present_presentation_job(const PresentationJob& job) {
  ZoneScoped;
  const auto submissionStarted = PresentClock::now();
  // Keep the threshold far above compositor and scheduling jitter. The timings below separate a
  // real surface stall from a bad deadline, and only the former needs a rebuild.
  constexpr auto kSurfaceStallThreshold = std::chrono::milliseconds(250);
  std::chrono::nanoseconds surfaceLockDuration{};
  std::chrono::nanoseconds acquireDuration{};
  std::chrono::nanoseconds encodeDuration{};
  std::chrono::nanoseconds finishDuration{};
  std::chrono::nanoseconds submitDuration{};
  std::chrono::nanoseconds scheduleWaitDuration{};
  std::chrono::nanoseconds presentDuration{};
  bool presented = false;
  bool swapchainBusy = false;
  if (g_surfaceReconfigurePending.load(std::memory_order_acquire) ||
      window::native_resize_pending() || !window::is_presentable()) {
    return false;
  }
  std::chrono::nanoseconds lateBy{};
  if (job.presentAt != PresentClock::time_point{}) {
    // How expired the deadline already is at dequeue. Positive values mean the
    // slot cannot be paced and fires immediately, which is a burst symptom.
    lateBy = std::chrono::duration_cast<std::chrono::nanoseconds>(PresentClock::now() -
                                                                  job.presentAt);
  }
  {
    window::SurfaceLock surfaceLock;
    // Acquire, encode, submit and present are one unit against a configured swapchain, so the
    // surface lock covers all of them. The renderer mutex is deliberately not taken.
    const auto surfaceLockStarted = PresentClock::now();
    std::unique_lock surfaceOwnership(g_surfaceMutex);
    surfaceLockDuration = std::chrono::duration_cast<std::chrono::nanoseconds>(
        PresentClock::now() - surfaceLockStarted);
    // Surface contention is waiting, not encoding, so keep it out of the encode timing where a
    // reconfigure would look like GPU command recording.
    const auto workStarted = PresentClock::now();
    bool surfaceSizeChanged = window::native_resize_pending();
    if (!surfaceSizeChanged &&
        !g_surfaceReconfigurePending.load(std::memory_order_acquire) &&
        window::is_presentable() && gpu::has_surface()) {
      // native_window_size_matches compares the OS client size with the configured swapchain, which is
      // what native_fb_* reports. One window query instead of SDL's per-call ones.
      surfaceSizeChanged = !window::native_window_size_matches(gpu::g_graphicsConfig.surfaceWidth,
                                                              gpu::g_graphicsConfig.surfaceHeight);
    }
    if (!surfaceSizeChanged && window::is_presentable() && gpu::has_surface()) {
      // SDL_GPU presents a swapchain image when the command buffer that acquired it is submitted, so
      // the schedule wait sits between encoding (or the acquire, when the image is busy) and the submit.
      gpu::Encoder encoder;
      SDL_GPUTexture* swapchainTexture = nullptr;
      uint32_t swapchainWidth = 0;
      uint32_t swapchainHeight = 0;
      const auto acquireStarted = PresentClock::now();
#if defined(__APPLE__)
      // Metal presents on the producer thread, so waiting for an in-flight fence stalls the game. With too
      // many frames in flight SDL returns true and a null texture: drop the copy, keep the frame's pacing,
      // and submit the empty buffer.
      const bool acquireOk = encoder && SDL_AcquireGPUSwapchainTexture(
                                            encoder.cmd(), gpu::swapchain_window(), &swapchainTexture,
                                            &swapchainWidth, &swapchainHeight);
#else
      const bool acquireOk = encoder && SDL_WaitAndAcquireGPUSwapchainTexture(
                                            encoder.cmd(), gpu::swapchain_window(), &swapchainTexture,
                                            &swapchainWidth, &swapchainHeight);
#endif
      if (encoder) {
        gpu::note_swapchain_requested();  // its submit below retires finished work (retire_finished_work_without_present)
      }
      acquireDuration =
          std::chrono::duration_cast<std::chrono::nanoseconds>(PresentClock::now() - acquireStarted);
      g_lastAcquireNanos.store(acquireDuration.count(), std::memory_order_relaxed);
      if (!acquireOk) {
        Log.warn("Swapchain image acquisition failed: {}", SDL_GetError());
        request_surface_reconfigure();
      }
      // Pace the present itself, not the whole unit, so acquire/encode variance stays out of the cadence.
      const auto pace = [&] {
        if (job.presentAt == PresentClock::time_point{}) return;
        const auto scheduleWaitStarted = PresentClock::now();
        wait_until_precise(job.presentAt);
        scheduleWaitDuration = std::chrono::duration_cast<std::chrono::nanoseconds>(
            PresentClock::now() - scheduleWaitStarted);
      };
      if (swapchainTexture != nullptr) {
        const SDL_GPUColorTargetInfo colorTarget{
            .texture = swapchainTexture,
            .clear_color = SDL_FColor{0.f, 0.f, 0.f, 1.f},
            .load_op = SDL_GPU_LOADOP_CLEAR,
            .store_op = SDL_GPU_STOREOP_STORE,
        };
        SDL_GPURenderPass* pass = encoder.begin_render_pass(&colorTarget, 1, nullptr);
        const SDL_GPUViewport viewport{0.f, 0.f, static_cast<float>(swapchainWidth),
                                       static_cast<float>(swapchainHeight), 0.f, 1.f};
        SDL_SetGPUViewport(pass, &viewport);
        gpu::draw_copy(encoder.cmd(), pass, job.image->texture.texture, job.image->texture.sampler);
        SDL_EndGPURenderPass(pass);
        encodeDuration = std::chrono::duration_cast<std::chrono::nanoseconds>(
            PresentClock::now() - workStarted - acquireDuration);
        pace();
        const auto presentStarted = PresentClock::now();
        g_lastPresentCall = presentStarted;
        {
          std::lock_guard submitLock(g_queueSubmitMutex);
          encoder.submit();
        }
        presentDuration = std::chrono::duration_cast<std::chrono::nanoseconds>(
            PresentClock::now() - presentStarted);
        presented = true;
        clear_vulkan_start_mark();  // Vulkan's start got as far as a picture: not one that crashed (#514)
        gx::note_presented_slot(job.sequence, job.slot);
        {
          // Late: over 2 ms past its time. An inserted frame of a frame whose slots come faster than the screen
          // refreshes (180 on 144 Hz: job.spaced false) may also wait up to a refresh for a swapchain image in its
          // acquire (V-Sync with Mailbox in exclusive fullscreen: the image a newer present replaced comes back at the
          // next refresh). That is the screen taking its pictures at its own pace, as it does above its refresh, not
          // a machine behind; counted, it had the controller drop such a frame's slots (180 -> 120 on 144 Hz, bug
          // #465). Later than a refresh and 2 ms still counts (a GPU behind holds the acquire longer).
          std::chrono::nanoseconds lateAfter = std::chrono::milliseconds(2);
          if (!job.spaced) {
            lateAfter += std::chrono::nanoseconds(
                static_cast<int64_t>(g_displayPeriodNanos.load(std::memory_order_acquire)));
          }
          const bool late = job.interpolated && job.presentAt != PresentClock::time_point{} &&
                            presentStarted - job.presentAt > lateAfter;
          if (late) g_lateSlotsForController.fetch_add(1, std::memory_order_relaxed);
          pacing_note_present(presentStarted, job, late);
        }
        if (job.readyAt != PresentClock::time_point{}) {
          const uint64_t latency = static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(presentStarted - job.readyAt).count());
          g_frameLatencyNanos.fetch_add(latency, std::memory_order_relaxed);
          g_frameLatencyCount.fetch_add(1, std::memory_order_relaxed);
          uint64_t largest = g_frameLatencyMaxNanos.load(std::memory_order_relaxed);
          while (latency > largest &&
                 !g_frameLatencyMaxNanos.compare_exchange_weak(largest, latency, std::memory_order_relaxed)) {
          }
        }
        record_successful_present(
            job.interpolated, job.logicalFrame, acquireDuration, encodeDuration,
            finishDuration, submitDuration, presentDuration,
            std::chrono::duration_cast<std::chrono::nanoseconds>(PresentClock::now() -
                                                                 submissionStarted),
            job.duplicated, job.slidPeriods, lateBy);
      } else {
        // No image (minimized, occluded, or the GPU still busy); keep the cadence, then submit.
        swapchainBusy = acquireOk;
        pace();
        std::lock_guard submitLock(g_queueSubmitMutex);
        encoder.submit();
      }
    }
  }
  const auto totalDuration =
      std::chrono::duration_cast<std::chrono::nanoseconds>(PresentClock::now() - submissionStarted);
  constexpr int kStallRebuildThreshold = 3;
  constexpr auto kStallRebuildCooldown = std::chrono::seconds(5);
  static int s_consecutiveStalledPresents = 0;
  static PresentClock::time_point s_lastStallRebuild{};
  if (totalDuration >= kSurfaceStallThreshold) {
    const auto surfaceWorkDuration =
        acquireDuration + encodeDuration + finishDuration + submitDuration + presentDuration;
    const bool surfaceStalled = surfaceWorkDuration >= kSurfaceStallThreshold;
    bool rebuildRequested = false;
    if (surfaceStalled) {
      ++s_consecutiveStalledPresents;
      const auto now = PresentClock::now();
      if (s_consecutiveStalledPresents >= kStallRebuildThreshold &&
          (s_lastStallRebuild == PresentClock::time_point{} ||
           now - s_lastStallRebuild >= kStallRebuildCooldown)) {
        s_lastStallRebuild = now;
        s_consecutiveStalledPresents = 0;
        rebuildRequested = true;
      }
    } else {
      s_consecutiveStalledPresents = 0;
    }
    Log.warn("Presentation job took {:.1f} ms (surface lock {:.1f}, acquire {:.1f}, encode {:.1f}, "
             "finish {:.1f}, submit {:.1f}, schedule wait {:.1f}, present {:.1f}){}",
             std::chrono::duration<double, std::milli>(totalDuration).count(),
             std::chrono::duration<double, std::milli>(surfaceLockDuration).count(),
             std::chrono::duration<double, std::milli>(acquireDuration).count(),
             std::chrono::duration<double, std::milli>(encodeDuration).count(),
             std::chrono::duration<double, std::milli>(finishDuration).count(),
             std::chrono::duration<double, std::milli>(submitDuration).count(),
             std::chrono::duration<double, std::milli>(scheduleWaitDuration).count(),
             std::chrono::duration<double, std::milli>(presentDuration).count(),
             rebuildRequested ? "; rebuilding the surface" : "");
    if (rebuildRequested) {
      request_surface_reconfigure();
    }
  } else {
    s_consecutiveStalledPresents = 0;
    // Shorter hitches than the stall warning, which still cost a 60 Hz frame: logged (at most 30 a
    // minute) so dropped frames on a player's machine show where the presenter lost the time.
    static PresentClock::time_point s_hitchWindow{};
    static int s_hitchesLogged = 0;
    const auto hitchNow = PresentClock::now();
    if (hitchNow - s_hitchWindow > std::chrono::minutes(1)) {
      s_hitchWindow = hitchNow;
      s_hitchesLogged = 0;
    }
    // The schedule wait is the pacing itself, not lost time.
    const auto workDuration = totalDuration - scheduleWaitDuration;
    if ((workDuration >= std::chrono::milliseconds(12) || lateBy >= std::chrono::milliseconds(8) ||
         (!presented && !swapchainBusy)) &&
        s_hitchesLogged++ < 30) {
      Log.info("Presentation hitch: {:.1f} ms{} (late at dequeue {:.1f}, acquire {:.1f}, encode {:.1f}, submit "
               "{:.1f}, schedule wait {:.1f}, present {:.1f})",
               std::chrono::duration<double, std::milli>(totalDuration).count(), presented ? "" : ", not presented",
               std::chrono::duration<double, std::milli>(lateBy).count(),
               std::chrono::duration<double, std::milli>(acquireDuration).count(),
               std::chrono::duration<double, std::milli>(encodeDuration).count(),
               std::chrono::duration<double, std::milli>(submitDuration).count(),
               std::chrono::duration<double, std::milli>(scheduleWaitDuration).count(),
               std::chrono::duration<double, std::milli>(presentDuration).count());
    }
  }
  return presented;
}

struct PresenterState {
  std::mutex mutex;
  std::condition_variable cv;
  std::thread thread;
  std::deque<PresentationJob> jobs;
  bool started = false;
  bool stop = false;
  bool presenting = false;
};

PresenterState g_presenter;
std::atomic<bool> g_presenterStarted{false};

void presenter_main() noexcept {
  if (!SDL_SetCurrentThreadPriority(SDL_THREAD_PRIORITY_HIGH)) {
    Log.warn("Could not raise the asynchronous presenter thread priority: {}", SDL_GetError());
  }
  for (;;) {
    PresentationJob job;
    {
      std::unique_lock lock(g_presenter.mutex);
      g_presenter.cv.wait(lock, [] { return g_presenter.stop || !g_presenter.jobs.empty(); });
      if (g_presenter.stop && g_presenter.jobs.empty()) {
        break;
      }
      job = std::move(g_presenter.jobs.front());
      g_presenter.jobs.pop_front();
      // V-Sync only, never for an inserted (interpolated) slot: drop this frame when the swapchain
      // is backed up, or when it is already late and a newer one waits. A slow scene with no
      // backlog presents every frame, late or not.
      if (gpu::vsync_enabled() && !job.interpolated && job.presentAt != PresentClock::time_point{}) {
        constexpr auto kBacklog = std::chrono::milliseconds(8);
        const bool backedUp = g_lastAcquireNanos.exchange(0, std::memory_order_relaxed) >
                              std::chrono::duration_cast<std::chrono::nanoseconds>(kBacklog).count();
        const bool lateWithNewer = !g_presenter.jobs.empty() && PresentClock::now() - job.presentAt > kBacklog;
        if (backedUp || lateWithNewer) {
          lock.unlock();
          g_presenter.cv.notify_all();  // wait_for_presenter_idle may be waiting for the queue to empty
          continue;
        }
      }
      // An inserted frame presented less than a refresh after the previous present is often never shown: the
      // compositor keeps the newer one, and when the previous one was the game's own frame, the screen shows the
      // guess instead of the frame (PresentMon, 240 Hz: 3-3.9 ms after the previous present, 41% never displayed;
      // 4.25 ms or more, under 2%). So it waits for a refresh after the previous present; the game's own frames
      // never wait. Exactly a refresh, not a refresh and 3% (as before 2026-11-27): at 240 on a 240 Hz screen the
      // inserted frames come a refresh apart anyway (16.683 ms / 4 = 4.171 ms), and the 3% pushed each one later than
      // the one before, so the last came ~3.8 ms before the next frame's own image and was often never shown (paired
      // online matches: uneven motion 5.1-5.9% of pictures with +3%, 2.4-2.8% without).
      if (job.interpolated && job.spaced && job.presentAt != PresentClock::time_point{} &&
          g_lastPresentCall != PresentClock::time_point{}) {
        const uint64_t period = g_displayPeriodNanos.load(std::memory_order_acquire);
        if (period != 0) {
          // AURORA_SLOT_SPACING_PERMILLE (A/B runs): the spacing in thousandths of a refresh (1030: the old +3%).
          static const uint64_t permille = [] {
            const char* v = std::getenv("AURORA_SLOT_SPACING_PERMILLE");
            return v != nullptr ? static_cast<uint64_t>(std::atoll(v)) : uint64_t{1000};
          }();
          const auto earliest = g_lastPresentCall + std::chrono::nanoseconds{period * permille / 1000};
          if (job.presentAt < earliest) {
            job.presentAt = earliest;
          }
        }
      }
      g_presenter.presenting = true;
      // A job due later waits here, where a newer frame's job can still overtake it: a newer frame whose first
      // image is due no later than this one makes it obsolete (an inserted frame of a frame the game has already
      // passed, which would put the picture back in time and, queued, behind every later frame).
      if (job.presentAt != PresentClock::time_point{} && job.sequence != 0) {
        const auto superseded = [&job] {
          for (const auto& queued : g_presenter.jobs) {
            if (queued.sequence > job.sequence &&
                (queued.presentAt == PresentClock::time_point{} || queued.presentAt <= job.presentAt)) {
              return true;
            }
          }
          return false;
        };
        constexpr auto kPrecisionWindow = std::chrono::milliseconds(1);
        g_presenter.cv.wait_until(lock, job.presentAt - kPrecisionWindow,
                                  [&] { return g_presenter.stop || superseded(); });
        if (superseded()) {
          g_supersededJobs.fetch_add(1, std::memory_order_relaxed);
          g_presenter.presenting = false;
          lock.unlock();
          g_presenter.cv.notify_all();
          continue;
        }
      }
    }
    g_presenter.cv.notify_all();

    present_presentation_job(job);

    {
      std::lock_guard lock(g_presenter.mutex);
      g_presenter.presenting = false;
    }
    g_presenter.cv.notify_all();
  }
}

void ensure_presenter_started() {
  std::lock_guard lock(g_presenter.mutex);
  if (g_presenter.started) {
    return;
  }
  g_presenter.stop = false;
  g_presenter.presenting = false;
  g_presenter.thread = std::thread(presenter_main);
  g_presenter.started = true;
  g_presenterStarted.store(true, std::memory_order_release);
  Log.info("Enabled bounded asynchronous presentation worker");
}

void wait_for_presenter_idle() noexcept {
  if (!g_presenterStarted.load(std::memory_order_acquire)) {
    return;
  }
  std::unique_lock lock(g_presenter.mutex);
  g_presenter.cv.wait(
      lock, [] { return g_presenter.jobs.empty() && !g_presenter.presenting; });
}

void enqueue_presentations(std::vector<PresentationJob>&& jobs) {
  ensure_presenter_started();
  // Scale the bound with the group being handed over: a 240 Hz frame enqueues four jobs at once,
  // and a bound sized for two groups blocked the frame worker on a draining one.
  const size_t maximumQueuedJobs =
      (std::max)(static_cast<size_t>(2 * (gx::MaxInterpolatedFrames + 1)), 3 * jobs.size());
  std::unique_lock lock(g_presenter.mutex);
  if (g_presenter.stop) {
    return;
  }
  if (g_presenter.jobs.size() + jobs.size() > maximumQueuedJobs) {
    // Presentation is a real-time stream, not a lossless queue: waiting for room couples the guest
    // and audio clocks to a blocked Present(). Keep the newest group and drop obsolete images.
    const size_t dropped = g_presenter.jobs.size();
    g_presenter.jobs.clear();
    g_queueDroppedJobs.fetch_add(dropped, std::memory_order_relaxed);
    if (dropped != 0) {
      // A stuck Present can keep replacement mode active for a while.  Aggregate
      // the warning instead of turning a driver stall into a log flood.
      static size_t droppedSinceWarning = 0;
      static PresentClock::time_point lastWarning{};
      droppedSinceWarning += dropped;
      const auto now = PresentClock::now();
      if (lastWarning == PresentClock::time_point{} || now - lastWarning >= std::chrono::seconds(1)) {
        Log.warn("Presenter fell behind; dropped {} stale presentation jobs", droppedSinceWarning);
        droppedSinceWarning = 0;
        lastWarning = now;
      }
    }
  }
  if (!jobs.empty() && jobs.front().sequence != 0) {
    const auto firstAt = jobs.front().presentAt == PresentClock::time_point{} ? PresentClock::now()
                                                                            : jobs.front().presentAt;
    const uint64_t sequence = jobs.front().sequence;
    const size_t before = g_presenter.jobs.size();
    std::erase_if(g_presenter.jobs, [&](const PresentationJob& queued) {
      return queued.sequence != 0 && queued.sequence < sequence &&
             queued.presentAt != PresentClock::time_point{} && queued.presentAt >= firstAt;
    });
    g_supersededJobs.fetch_add(before - g_presenter.jobs.size(), std::memory_order_relaxed);
  }
  for (auto& job : jobs) {
    g_presenter.jobs.emplace_back(std::move(job));
  }
  lock.unlock();
  g_presenter.cv.notify_all();
}

void stop_presenter() noexcept {
  if (!g_presenterStarted.load(std::memory_order_acquire)) {
    return;
  }
  {
    std::lock_guard lock(g_presenter.mutex);
    g_presenter.stop = true;
  }
  g_presenter.cv.notify_all();
  if (g_presenter.thread.joinable()) {
    g_presenter.thread.join();
  }
  {
    std::lock_guard lock(g_presenter.mutex);
    g_presenter.jobs.clear();
    g_presenter.started = false;
    g_presenter.presenting = false;
  }
  g_presenterStarted.store(false, std::memory_order_release);
}

// ---- a lost device (gpu::device_lost) ----

std::atomic<uint32_t> g_deviceRecoveries{0};
constexpr uint32_t kMaxDeviceRecoveries = 3;

// On the game thread at the start of a frame, with the GX thread synced: everything made on the lost device is let go
// and made again on a new one, as the program's start makes it (gpu::initialize, gfx::initialize, ImGui's objects).
// The GX state the game set (its loaded texture and TLUT objects among it) stays; the frames in flight are dropped.
// The game goes on after a pause: the pipelines come back from the pipeline cache (on Vulkan the driver's own cache
// keeps them quick). Each loss is logged with what the driver says about it. At most kMaxDeviceRecoveries times a
// run; on Windows a second loss on Vulkan moves to Direct3D 12 (and Automatic picks it first on this PC from then on).
// False: the game is closing instead (gpu::close_for_lost_device).
bool recover_lost_device() noexcept {
  const auto started = std::chrono::steady_clock::now();
  const AuroraBackend lostOn = gpu::current_backend();
  gpu::log_device_lost_details();
  const uint32_t recoveries = g_deviceRecoveries.load(std::memory_order_acquire);
  if (recoveries >= kMaxDeviceRecoveries) {
    gpu::close_for_lost_device("lost again after 3 new devices");
    return false;
  }
  AuroraBackend next = lostOn;
#if defined(_WIN32) && defined(AURORA_GPU_D3D12_SHADERS)
  if (lostOn == BACKEND_VULKAN && recoveries >= 1) {
    next = BACKEND_D3D12;
  }
#endif
  Log.error("Making a new graphics device on {} (loss {} of at most {} new devices)", backend_name(next),
            recoveries + 1, kMaxDeviceRecoveries);

  // Nothing else may touch the device: the frame worker and the presenter stop (made again by the next frame), the
  // pipeline compilers stop in gfx::shutdown.
  stop_frame_worker();
  stop_presenter();
  bool ok = false;
  {
    window::SurfaceLock surfaceLock;
    std::lock_guard surfaceOwnership(g_surfaceMutex);
    std::lock_guard gpuLock(g_rendererGpuMutex);
    g_presentationImagePools = {};
    imgui::release_device_objects();
    const auto loadedTextures = gx::g_gxState.loadedTextures;
    const auto loadedTluts = gx::g_gxState.loadedTluts;
    gfx::shutdown();
    gpu::shutdown();
    ok = gpu::initialize(next);
#if defined(_WIN32) && defined(AURORA_GPU_D3D12_SHADERS)
    // The other API when this one gives no device (or no swapchain on the window).
    if (!ok && (next == BACKEND_VULKAN || next == BACKEND_D3D12)) {
      const AuroraBackend other = next == BACKEND_VULKAN ? BACKEND_D3D12 : BACKEND_VULKAN;
      Log.error("No graphics device on {}: trying {}", backend_name(next), backend_name(other));
      gpu::shutdown();
      next = other;
      ok = gpu::initialize(next);
    }
#endif
    if (ok) {
      gfx::initialize();
      gx::g_gxState.loadedTextures = loadedTextures;
      gx::g_gxState.loadedTluts = loadedTluts;
      imgui::restore_device_objects();
    }
  }
  if (!ok) {
    gpu::close_for_lost_device("no new device could be made");
    return false;
  }
  g_config.desiredBackend = gpu::current_backend();
  gx::mark_frame_discontinuous();
  if (lostOn == BACKEND_VULKAN && g_config.desiredBackend == BACKEND_D3D12) {
    remember_automatic_d3d12();
    Log.error("Vulkan lost the device twice: this run goes on on Direct3D 12, and Automatic picks it first on this PC "
              "from now on ({})", automatic_backend_file());
  }
  g_deviceRecoveries.fetch_add(1, std::memory_order_acq_rel);
  Log.error("New graphics device on {} in {} ms; the game goes on", backend_name(g_config.desiredBackend),
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count());
  return true;
}

// `presentSource` is latched in the seal prologue: by the time this encodes, the producer's next
// gfx::begin_frame() may already have cleared the display-copy override.
void encode_presentation_snapshot(gpu::Encoder& encoder, const gpu::PresentSource& presentSource,
                                  const PresentationImage& image, bool includeImGui) {
  ZoneScoped;
  // No texture: it failed to create (a lost device, which closes the game). The presenter's draw_copy skips it.
  if (!image.texture.texture || !presentSource.texture) {
    return;
  }
  const auto& target = *image.texture.texture;
  auto viewport = gpu::calculate_present_viewport(target.width, target.height, presentSource.texture->width,
                                                  presentSource.texture->height);
  float presentAspect = 0.f;
  if (window::get_present_aspect_ratio(presentAspect)) {
    viewport = gpu::calculate_present_viewport_for_aspect(target.width, target.height, presentAspect);
  }
  // Locals Mode draws the whole target (the room around the TV); its scene uploads before any render pass.
  const bool locals = gpu::prepare_locals(encoder);
  if (includeImGui) {
    // The ImGui backend uploads its vertex data in a copy pass of its own, before the render pass.
    encoder.end_copy_pass();
    imgui::prepare(encoder.cmd());
  }
  const SDL_GPUColorTargetInfo colorTarget{
      .texture = target.handle,
      .clear_color = SDL_FColor{0.f, 0.f, 0.f, 0.f},
      .load_op = SDL_GPU_LOADOP_CLEAR,
      .store_op = SDL_GPU_STOREOP_STORE,
  };
  SDL_GPURenderPass* pass = encoder.begin_render_pass(&colorTarget, 1, nullptr);
  const SDL_GPUViewport gameViewport{viewport.left, viewport.top, viewport.width, viewport.height,
                                     viewport.znear, viewport.zfar};
  if (locals) {
    const SDL_GPUViewport fullViewport{0.f, 0.f, static_cast<float>(target.width), static_cast<float>(target.height),
                                       0.f, 1.f};
    SDL_SetGPUViewport(pass, &fullViewport);
    gpu::draw_locals(encoder.cmd(), pass, presentSource.texture, presentSource.sampler,
                     static_cast<float>(target.width), static_cast<float>(target.height),
                     viewport.height > 0.f ? viewport.width / viewport.height : 0.f);
  } else {
    SDL_SetGPUViewport(pass, &gameViewport);
    gpu::draw_present_picture(encoder.cmd(), pass, presentSource.texture, presentSource.sampler, viewport.width,
                              viewport.height);
  }
  if (includeImGui) {
    const SDL_GPUViewport fullViewport{0.f, 0.f, static_cast<float>(target.width), static_cast<float>(target.height),
                                       0.f, 1.f};
    SDL_SetGPUViewport(pass, &fullViewport);
    imgui::render(encoder.cmd(), pass);
  }
  SDL_EndGPURenderPass(pass);
}
#endif

void shutdown() noexcept {
  gx::worker::stop();
  stop_frame_worker();
#ifdef AURORA_ENABLE_GX
  stop_presenter();
  g_presentationImagePools = {};
  g_metalfxRequested.store(false);
  g_metalfxSupported.store(false);
  g_metalfxStatus.store(AURORA_METALFX_DISABLED);
  imgui::shutdown();
  gfx::shutdown();
  gpu::shutdown();
#endif
  input::shutdown();
  window::shutdown();
}

const AuroraEvent* update() noexcept {
  ZoneScoped;
  if (g_initialFrame) {
    g_initialFrame = false;
    input::initialize();
  }
  return window::poll_events();
}

bool begin_frame_impl(bool pumpEvents, ImGuiFramePolicy imguiPolicy, bool* imguiNewFrameOwed) noexcept {
  ZoneScoped;
#ifdef AURORA_ENABLE_GX
  gpu::fail_if_device_lost();
  if (pumpEvents) {
    window::pump_events();
  }
  const bool surfaceReconfigurePending =
      g_surfaceReconfigurePending.load(std::memory_order_acquire);
  const bool surfaceMutationRequired =
      surfaceReconfigurePending || gpu::vsync_change_pending() || gpu::msaa_change_pending() ||
      !window::is_presentable() || !gpu::has_surface() ||
      window::native_resize_pending() ||
      !window::native_window_size_matches(
          gpu::g_graphicsConfig.surfaceWidth,
          gpu::g_graphicsConfig.surfaceHeight);
  if (surfaceMutationRequired) {
    wait_for_presenter_idle();
    window::SurfaceLock surfaceLock;
    // Reconfiguring invalidates any image the presenter holds, so take the surface exclusively; a
    // drained queue does not stop a later job. Order is surface before renderer everywhere.
    std::lock_guard surfaceOwnership(g_surfaceMutex);
    std::lock_guard gpuLock(g_rendererGpuMutex);
    // Surface configuration belongs to the render thread; the SDL thread must not reconfigure Dawn
    // while this worker is acquiring or presenting.
    if (!window::is_presentable()) {
      gpu::release_surface();
      return false;
    }
    if (window::is_paused()) {
      return false;
    }
    const bool consumeSurfaceReconfigure =
        g_surfaceReconfigurePending.exchange(false, std::memory_order_acq_rel);
    const bool consumeSurfaceRecreate =
        g_surfaceRecreatePending.exchange(false, std::memory_order_acq_rel);
    if (!gpu::has_surface() || consumeSurfaceReconfigure) {
      // Reconfigure in place unless the surface was actually lost. See
      // g_surfaceRecreatePending for why destroying a live surface here is fatal
      // while a capture overlay is attached.
      gpu::refresh_surface(consumeSurfaceRecreate);
      if (!gpu::has_surface()) {
        return false;
      }
    }
    if (window::native_resize_pending() ||
        !window::native_window_size_matches(gpu::g_graphicsConfig.surfaceWidth,
                                            gpu::g_graphicsConfig.surfaceHeight)) {
      window::sync_frame_buffer_size();
    }
    // A V-Sync change reconfigures the swapchain at this same ordered frame boundary.
    if (gpu::take_vsync_change()) {
      gpu::apply_present_mode();  // the swapchain's own mode: resize_swapchain only tracks the window's size
      const auto size = window::get_window_size();
      gpu::resize_swapchain(size.fb_width, size.fb_height, size.native_fb_width, size.native_fb_height, true);
    }
    // So does an anti-aliasing change: new render targets, and the cached pipelines at the new sample count.
    if (gpu::take_msaa_change()) {
      gfx::prewarm_for_sample_count(gpu::g_graphicsConfig.msaaSamples);
    }
  } else if (window::is_paused()) {
    return false;
  }

  return begin_frame_render_state_impl(imguiPolicy, imguiNewFrameOwed);
#else
  (void)imguiPolicy;
  (void)imguiNewFrameOwed;
  return true;
#endif
}

bool begin_frame_render_state_impl(ImGuiFramePolicy imguiPolicy, bool* imguiNewFrameOwed) noexcept {
#ifdef AURORA_ENABLE_GX
  std::lock_guard gpuLock(g_rendererGpuMutex);
  // Note the debt before gfx::begin_frame() can fail: the synchronous path always started the
  // ImGui frame here, and the runtime's retry loop depends on that pairing.
  if (imguiPolicy == ImGuiFramePolicy::Immediate) {
    imgui::new_frame(window::get_window_size());
  } else if (imguiNewFrameOwed != nullptr) {
    *imguiNewFrameOwed = true;
  }
  if (!gfx::begin_frame()) {
    return false;
  }
#else
  (void)imguiPolicy;
  (void)imguiNewFrameOwed;
#endif
  return true;
}

#ifdef AURORA_ENABLE_GX
// Everything the mutex-free encode phase needs, latched while the renderer GPU mutex is held.
// None of it may be re-read from a global later; the producer has already begun the next frame.
struct SealedFrameContext {
  std::optional<gpu::Encoder> encoder; // slot 0's encoder; already holds the staging copies
  gpu::PresentSource presentSource{};
  uint64_t scheduleBaseNanos = 0;
  uint64_t scheduleIntervalNanos = 0;
  uint32_t interpolatedFrameCount = 0;
  uint32_t snapshotWidth = 1;
  uint32_t snapshotHeight = 1;
  uint32_t logicalFrame = 0;
  bool interpolationActive = false;
  bool replayInterpolatedFrames = false;
  bool present = true;  // false: render and submit only (aurora_end_frame_unpresented)
  bool sealAnchored = false;  // aurora_set_seal_present_schedule
  uint64_t dueNanos = 0;      // aurora_set_paced_present_schedule: when the frame was due (0: not paced)
  bool predicts = false;      // Predict, with inserted frames to show
  bool arrivalGlide = false;  // Predict: the first image is the arrival replay (gx::predict_arrival_glide)
  uint64_t sequence = 0;
  PresentClock::time_point readyAt{};
  // Milliseconds of each seal stage, for the slow-frame log: async EFB downloads, staging upload and rotation
  // (gfx::end_frame), ImGui draw data, and detaching the recorded passes.
  double sealEfbMs = 0, sealStagingMs = 0, sealImguiMs = 0, sealPassesMs = 0;
};

// Phase 1: everything that touches producer-shared renderer state. Needs g_rendererGpuMutex and
// a FIFO already drained into the recorded pass list.
void seal_frame_locked(gfx::SealedFrame& sealedFrame, SealedFrameContext& ctx) {
  ZoneScopedN("Seal frame");
  const auto readyAt = PresentClock::now();
  using SealClock = std::chrono::steady_clock;
  const auto msSince = [](SealClock::time_point t) {
    return std::chrono::duration<double, std::milli>(SealClock::now() - t).count();
  };
  auto mark = SealClock::now();
  ctx.encoder.emplace();
  // Probe-sized CPU-consumed copies read back asynchronously. Their downscale blits push uniforms,
  // so prepare them while the producer's staging buffers are still mapped.
  gfx::efb_ram::seal_async_downloads();
  ctx.sealEfbMs = msSince(mark);
  mark = SealClock::now();
  gfx::end_frame(*ctx.encoder);
  ctx.sealStagingMs = msSince(mark);
  gfx::g_stats.presentedFrameCount = 0;
  gfx::g_stats.interpolatedFrameCount = 0;
  // Latched before the producer's next gfx::begin_frame() calls
  // gx::begin_frame_interpolation(), which resets both of these.
  ctx.interpolatedFrameCount = gx::interpolated_frame_count();
  ctx.interpolationActive = ctx.interpolatedFrameCount != 0;
  ctx.replayInterpolatedFrames = ctx.interpolationActive && gx::frame_interpolation_replay_safe();
  ctx.scheduleBaseNanos = g_presentScheduleBaseNanos.load(std::memory_order_acquire);
  ctx.scheduleIntervalNanos = g_presentScheduleIntervalNanos.load(std::memory_order_acquire);
  ctx.sealAnchored = g_presentScheduleSealAnchored.load(std::memory_order_acquire);
  ctx.dueNanos = ctx.sealAnchored ? g_presentScheduleDueNanos.load(std::memory_order_acquire) : 0;
  ctx.sequence = gx::sealed_frame_sequence();
  ctx.readyAt = readyAt;
  // Predict without a replayable stream would only repeat the frame: it shows the frame alone.
  ctx.predicts = ctx.interpolationActive && gx::sealed_frame_predicts();
  if (ctx.predicts && !ctx.replayInterpolatedFrames) {
    ctx.predicts = false;
    ctx.interpolationActive = false;
    ctx.interpolatedFrameCount = 0;
  }
  ctx.arrivalGlide = ctx.predicts && gx::predict_arrival_glide();
  const auto windowSize = window::get_window_size();
  ctx.snapshotWidth = (std::max)(windowSize.native_fb_width, 1u);
  ctx.snapshotHeight = (std::max)(windowSize.native_fb_height, 1u);
  ctx.logicalFrame = gfx::current_frame();
  // Latched before gpu::clear_present_source_override() in the producer's
  // next gfx::begin_frame().
  ctx.presentSource = gpu::current_present_source();
  // ImGui draw lists are built once per frame and replayed by each slot's ImGui pass, which is why
  // the next ImGui frame cannot start until the encode phase is done.
  mark = SealClock::now();
  imgui::render_frame_data();
  ctx.sealImguiMs = msSince(mark);
  // Drop the sealed frame's lazy RAM-readback requests while the producer is still excluded; it
  // starts registering the next frame's as soon as SEALED is published.
  mark = SealClock::now();
  gfx::efb_ram::cancel();
  // Detach the recorded passes. From here the producer's list is empty and the
  // encode phase reads only worker-private state.
  gfx::seal_frame(sealedFrame);
  gfx::expire_bind_group_cache();
  ctx.sealPassesMs = msSince(mark);
}

// Phase 2: encode every presentation slot. Reads only `ctx` and the sealed passes, so it runs
// without the renderer GPU mutex while the producer records the next frame.
void publish_presentations(std::vector<PresentationJob>&& presentationJobs, bool interpolationActive);

std::vector<PresentationJob> encode_sealed_frame_impl(gfx::SealedFrame& sealedFrame, SealedFrameContext& ctx);

std::vector<PresentationJob> encode_sealed_frame(gfx::SealedFrame& sealedFrame, SealedFrameContext& ctx) {
  const auto start = PresentClock::now();
  auto jobs = encode_sealed_frame_impl(sealedFrame, ctx);
  gpu::retire_finished_work_without_present();
  if (ctx.interpolationActive) {
    g_interpEncodeNanos.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      PresentClock::now() - start).count()),
                                  std::memory_order_relaxed);
    g_interpEncodedFrames.fetch_add(1, std::memory_order_relaxed);
  }
  return jobs;
}

std::vector<PresentationJob> encode_sealed_frame_impl(gfx::SealedFrame& sealedFrame, SealedFrameContext& ctx) {
  ZoneScopedN("Encode sealed frame");
  auto encoder = std::move(*ctx.encoder);
  ctx.encoder.reset();
  // Absolute slot deadlines: slot k of jobCount presents at base + k * interval / jobCount. With
  // interpolation off, pace to the boundary that just passed plus 6.5 ms; late frames free-run.
  constexpr uint64_t kNativePresentOffsetNanos = 6'500'000;
  const uint32_t presentationJobCount = ctx.interpolatedFrameCount + 1;
  // Slots no closer than a refresh (5% slack: 240 on a 239.76 Hz screen still counts) keep the presenter's spacing.
  const bool slotsSpaced = [&] {
    const uint64_t period = g_displayPeriodNanos.load(std::memory_order_acquire);
    const uint64_t interval = ctx.scheduleIntervalNanos != 0 ? ctx.scheduleIntervalNanos : 16'683'350;
    return period == 0 || interval * 105 / 100 / presentationJobCount >= period;
  }();
  // Seal-anchored (aurora_set_seal_present_schedule): Interpolate's slots start a lead after the frame was ready
  // (the time to encode them, AURORA_INTERP_LEAD_US, 3 ms by default) and end with the frame itself.
  static const uint64_t kSealLeadNanos = [] {
    const char* v = std::getenv("AURORA_INTERP_LEAD_US");
    return static_cast<uint64_t>(v != nullptr ? std::atoll(v) : 3000) * 1000u;
  }();
  const auto slotPresentDeadline = [&](uint32_t slot) -> PresentClock::time_point {
    if (ctx.scheduleBaseNanos == 0 || ctx.scheduleIntervalNanos == 0) {
      return {};
    }
    if (ctx.sealAnchored) {
      if (!ctx.interpolationActive) {
        return {};
      }
      return PresentClock::time_point{std::chrono::nanoseconds{
          ctx.scheduleBaseNanos + kSealLeadNanos +
          (ctx.scheduleIntervalNanos * static_cast<uint64_t>(slot)) / presentationJobCount}};
    }
    if (!ctx.interpolationActive) {
      return PresentClock::time_point{std::chrono::nanoseconds{
          ctx.scheduleBaseNanos - ctx.scheduleIntervalNanos + kNativePresentOffsetNanos}};
    }
    const uint64_t offsetNanos =
        (ctx.scheduleIntervalNanos * static_cast<uint64_t>(slot)) / presentationJobCount;
    return PresentClock::time_point{std::chrono::nanoseconds{ctx.scheduleBaseNanos + offsetNanos}};
  };
  std::vector<PresentationJob> presentationJobs;
  presentationJobs.reserve(presentationJobCount);

  // Each slot is submitted as soon as it is encoded, so the GPU starts slot 0 while slot 1 is still
  // recording. Queue order preserves the ordering the single batched buffer gave.
  const auto submitEncodedSlot = [&](gpu::Encoder& target) {
    std::lock_guard submitLock(g_queueSubmitMutex);
    target.submit();
  };
  if (!ctx.present) {
    // The frame's passes and readbacks, exactly as below, without a presentation slot. after_submit retires the
    // depth-peek and EFB-readback slots (skipping it leaves them full and stalls the producer).
    gfx::render(sealedFrame, encoder, -1, true);
    gfx::efb_ram::encode_async_downloads(encoder);
    submitEncodedSlot(encoder);
    gfx::after_submit();
    gfx::g_stats.presentedFrameCount = 0;
    gfx::g_stats.interpolatedFrameCount = 0;
    return presentationJobs;
  }
  const double gameFrame = static_cast<double>(++g_presentedGameFrames);

  if (ctx.predicts) {
    // Predict: the frame itself first, published the moment it is encoded, then its inserted frames. The native
    // render keeps every side effect the game can see (depth peeks, EFB readbacks) on the game's own frame; it
    // only leaves its passes alive for the replays, which recycle them at the end.
    const uint32_t n = ctx.interpolatedFrameCount;
    constexpr uint64_t kFieldNanos = 16'683'350;  // NTSC, 59.94 Hz
    const uint64_t interval = ctx.scheduleIntervalNanos != 0 ? ctx.scheduleIntervalNanos : kFieldNanos;
    // When the frame shows, and the origin of its inserted frames' times. Seal-anchored: at once, from when it
    // was ready. Retrace-paced: as a frame without inserted slots (6.5 ms after the boundary it was made for),
    // or at once when that has passed. No schedule: at once, from now.
    PresentClock::time_point frameAt{};
    PresentClock::time_point origin = PresentClock::now();
    if (ctx.sealAnchored && ctx.scheduleBaseNanos != 0) {
      origin = PresentClock::time_point{std::chrono::nanoseconds{ctx.scheduleBaseNanos}};
    } else if (ctx.scheduleBaseNanos != 0 && ctx.scheduleIntervalNanos != 0) {
      frameAt = PresentClock::time_point{std::chrono::nanoseconds{
          ctx.scheduleBaseNanos - ctx.scheduleIntervalNanos + kNativePresentOffsetNanos}};
      origin = (std::max)(origin, frameAt);
    }
    gfx::render(sealedFrame, encoder, -1, true, false);
    gfx::efb_ram::encode_async_downloads(encoder);
    if (ctx.arrivalGlide) {
      // The arrival copy: the frame with each gliding draw still at its glide offset (gx::finalize_frame_interpolation).
      gfx::render(sealedFrame, encoder, static_cast<int32_t>(n), false, false);
    }
    auto frameImage = acquire_presentation_image(n, ctx.snapshotWidth, ctx.snapshotHeight);
    encode_presentation_snapshot(encoder, ctx.presentSource, *frameImage, true);
    auto capture = encode_frame_capture(encoder, ctx.presentSource);
    std::vector<PresentationJob> first;
    first.push_back({
        .image = std::move(frameImage),
        .logicalFrame = ctx.logicalFrame,
        .presentAt = frameAt,
        .interpolated = false,
        .sequence = ctx.sequence,
        .slot = 0,
        .readyAt = ctx.readyAt,
        .position = gameFrame,
        .frameImage = true,
    });
    submitEncodedSlot(encoder);
    // The present hold: a paced frame's image waits for its due time plus the recent frames' lateness, and its
    // inserted frames follow from there, so the pictures keep their spacing whatever the frame cost.
    if (ctx.sealAnchored && ctx.dueNanos != 0) {
      const auto now = PresentClock::now();
      const auto held = g_presentHold.until(ctx.dueNanos, now);
      origin = held;
      if (held > now) first.front().presentAt = held;
    } else {
      g_presentHold.until(0, PresentClock::now());
    }
    if (capture.has_value()) {
      complete_frame_capture(*capture);
    }
    publish_presentations(std::move(first), true);
    for (uint32_t k = 0; k < n; ++k) {
      encoder = gpu::Encoder{};
      gfx::render(sealedFrame, encoder, static_cast<int32_t>(k), false, false);
      auto image = acquire_presentation_image(k, ctx.snapshotWidth, ctx.snapshotHeight);
      encode_presentation_snapshot(encoder, ctx.presentSource, *image, true);
      presentationJobs.push_back({
          .image = std::move(image),
          .logicalFrame = ctx.logicalFrame,
          .presentAt = origin + std::chrono::nanoseconds{(interval * (k + 1)) / (n + 1)},
          .interpolated = true,
          .sequence = ctx.sequence,
          .slot = k + 1,
          .spaced = slotsSpaced,
          .position = gameFrame + static_cast<double>(k + 1) / static_cast<double>(n + 1),
      });
      submitEncodedSlot(encoder);
    }
    gfx::recycle_sealed_passes(sealedFrame);
    gfx::after_submit();
    gfx::g_stats.presentedFrameCount = n + 1;
    gfx::g_stats.interpolatedFrameCount = n;
    return presentationJobs;
  }

  // The present hold for a paced frame with Interpolate's slots: they start their lead after the frame's due time plus
  // the recent frames' lateness, not after the moment it was ready, so each frame's group keeps a field from the last
  // whatever the frame cost (on a G-Sync / FreeSync screen each gap is a refresh's length: uneven gaps flicker, bug
  // report #428).
  if (ctx.sealAnchored && ctx.interpolationActive && ctx.dueNanos != 0) {
    const auto held = g_presentHold.until(ctx.dueNanos, PresentClock::now());
    ctx.scheduleBaseNanos = (std::max)(
        ctx.scheduleBaseNanos,
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(held.time_since_epoch()).count()));
  }

  if (ctx.replayInterpolatedFrames) {
    for (uint32_t interpolatedFrame = 0; interpolatedFrame < ctx.interpolatedFrameCount;
         ++interpolatedFrame) {
      gfx::render(sealedFrame, encoder, static_cast<int32_t>(interpolatedFrame), false);
      auto image =
          acquire_presentation_image(interpolatedFrame, ctx.snapshotWidth, ctx.snapshotHeight);
      encode_presentation_snapshot(encoder, ctx.presentSource, *image, true);
      presentationJobs.push_back({
          .image = std::move(image),
          .logicalFrame = ctx.logicalFrame,
          .presentAt = slotPresentDeadline(interpolatedFrame),
          .interpolated = true,
          .sequence = ctx.sequence,
          .spaced = slotsSpaced,
          .position = gameFrame - 1.0 + static_cast<double>(interpolatedFrame + 1) /
                                            static_cast<double>(ctx.interpolatedFrameCount + 1),
      });
      submitEncodedSlot(encoder);
      encoder = gpu::Encoder{};
    }
  }

  // A demanded CPU-visible EFB readback submits a prefix of the frame, so replaying the resumed
  // stream would mutate an already-rendered EFB. Render once, then duplicate into the slots.
  gfx::render(sealedFrame, encoder, -1, true);
  // The copy targets now hold this frame's resolves, so queue their readbacks on the same encoder;
  // completion is harvested in gfx::after_submit, never waited on here.
  gfx::efb_ram::encode_async_downloads(encoder);
  if (!ctx.replayInterpolatedFrames) {
    for (uint32_t interpolatedFrame = 0; interpolatedFrame < ctx.interpolatedFrameCount;
         ++interpolatedFrame) {
      auto image =
          acquire_presentation_image(interpolatedFrame, ctx.snapshotWidth, ctx.snapshotHeight);
      encode_presentation_snapshot(encoder, ctx.presentSource, *image, true);
      presentationJobs.push_back({
          .image = std::move(image),
          .logicalFrame = ctx.logicalFrame,
          .presentAt = slotPresentDeadline(interpolatedFrame),
          .interpolated = true,
          .duplicated = true,
          .sequence = ctx.sequence,
          .spaced = slotsSpaced,
      });
      submitEncodedSlot(encoder);
      encoder = gpu::Encoder{};
    }
  }
  auto finalImage =
      acquire_presentation_image(ctx.interpolatedFrameCount, ctx.snapshotWidth, ctx.snapshotHeight);
  encode_presentation_snapshot(encoder, ctx.presentSource, *finalImage, true);
  // AURORA_CAPTURE_PRESENTED=1 (test captures): the picture as presented, window-sized with the picture adjustments
  // and the menus, instead of the game's own frame.
  static const bool capturePresented = std::getenv("AURORA_CAPTURE_PRESENTED") != nullptr;
  auto pendingFrameCapture = encode_frame_capture(
      encoder, capturePresented ? gpu::PresentSource{.texture = finalImage->texture.texture,
                                                     .sampler = finalImage->texture.sampler}
                                : ctx.presentSource);
  presentationJobs.push_back({
      .image = std::move(finalImage),
      .logicalFrame = ctx.logicalFrame,
      .presentAt = slotPresentDeadline(ctx.interpolatedFrameCount),
      .interpolated = false,
      .sequence = ctx.sequence,
      .readyAt = ctx.readyAt,
      .position = gameFrame,
      .frameImage = true,
      .alone = ctx.interpolatedFrameCount == 0,
  });
  submitEncodedSlot(encoder);
  // The present hold for a paced frame without inserted frames (frame interpolation off, or none this frame): the
  // frame's image at its due time plus the recent frames' lateness. (Interpolate's slots keep their seal-anchored lead.)
  if (ctx.sealAnchored && !ctx.interpolationActive && ctx.dueNanos != 0) {
    const auto now = PresentClock::now();
    const auto held = g_presentHold.until(ctx.dueNanos, now);
    if (held > now) presentationJobs.back().presentAt = held;
  } else if (!ctx.interpolationActive) {
    g_presentHold.until(0, PresentClock::now());
  }

  // A group that finished encoding past its anchor slides forward by whole display periods, never
  // per slot. The cursor keeps two groups off one anchor, which bursts then holds for a period.
  static PresentClock::time_point s_lastGroupAnchor{};
  if (!ctx.sealAnchored && ctx.interpolationActive && ctx.scheduleIntervalNanos != 0 && !presentationJobs.empty() &&
      presentationJobs.front().presentAt != PresentClock::time_point{}) {
    const std::chrono::nanoseconds interval{static_cast<int64_t>(ctx.scheduleIntervalNanos)};
    auto anchor = presentationJobs.front().presentAt;
    const auto now = PresentClock::now();
    if (now > anchor) {
      const auto behind = std::chrono::duration_cast<std::chrono::nanoseconds>(now - anchor);
      const uint64_t periods =
          static_cast<uint64_t>(behind.count()) / ctx.scheduleIntervalNanos + 1u;
      anchor += std::chrono::nanoseconds{static_cast<int64_t>(periods * ctx.scheduleIntervalNanos)};
    }
    if (s_lastGroupAnchor != PresentClock::time_point{} && anchor <= s_lastGroupAnchor) {
      anchor = s_lastGroupAnchor + interval;
    }
    const auto shift =
        std::chrono::duration_cast<std::chrono::nanoseconds>(anchor - presentationJobs.front().presentAt);
    if (shift.count() > 0) {
      const uint32_t slidPeriods = static_cast<uint32_t>(
          (static_cast<uint64_t>(shift.count()) + ctx.scheduleIntervalNanos - 1u) /
          ctx.scheduleIntervalNanos);
      for (auto& job : presentationJobs) {
        job.presentAt += shift;
        job.slidPeriods = slidPeriods;
      }
    }
    s_lastGroupAnchor = anchor;
  } else {
    // No schedule (interpolation off, boot/black presents): the grid is gone,
    // so the cursor must not constrain the next scheduled group.
    s_lastGroupAnchor = {};
  }

  if (pendingFrameCapture.has_value()) {
    complete_frame_capture(*pendingFrameCapture);
  }
  gfx::after_submit();
  gfx::g_stats.presentedFrameCount = static_cast<uint32_t>(presentationJobs.size());
  gfx::g_stats.interpolatedFrameCount = ctx.interpolatedFrameCount;
  return presentationJobs;
}

// Phase 3: hand the encoded group to whoever owns presentation.
void publish_presentations(std::vector<PresentationJob>&& presentationJobs, bool interpolationActive) {
#if defined(__APPLE__)
  (void)interpolationActive;
  // Presenting reaches SDL/AppKit, whose window operations must stay on the
  // main thread. Interpolation normally starts the presenter worker, so keep
  // its jobs synchronous on Apple platforms.
  for (const auto& job : presentationJobs) {
    present_presentation_job(job);
  }
#else
  // Keep presentation on the presenter whenever the async frame worker runs, even with
  // interpolation off, so every mode shares one surface/resize path. RenderDoc keeps the sync path.
  if (frame_worker_requested() || interpolationActive ||
      g_presenterStarted.load(std::memory_order_acquire)) {
    enqueue_presentations(std::move(presentationJobs));
  } else {
    for (const auto& job : presentationJobs) {
      present_presentation_job(job);
    }
  }
#endif
}

void record_frame_telemetry() {
  TracyPlotConfig("aurora: lastVertSize", tracy::PlotFormatType::Memory, false, true, 0);
  TracyPlotConfig("aurora: lastUniformSize", tracy::PlotFormatType::Memory, false, true, 0);
  TracyPlotConfig("aurora: lastIndexSize", tracy::PlotFormatType::Memory, false, true, 0);
  TracyPlotConfig("aurora: lastStorageSize", tracy::PlotFormatType::Memory, false, true, 0);
  TracyPlotConfig("aurora: lastTextureUploadSize", tracy::PlotFormatType::Memory, false, true, 0);

  TracyPlot("aurora: queuedPipelines", static_cast<int64_t>(gfx::g_stats.queuedPipelines));
  TracyPlot("aurora: createdPipelines", static_cast<int64_t>(gfx::g_stats.createdPipelines));
  TracyPlot("aurora: drawCallCount", static_cast<int64_t>(gfx::g_stats.drawCallCount));
  TracyPlot("aurora: mergedDrawCallCount", static_cast<int64_t>(gfx::g_stats.mergedDrawCallCount));
  TracyPlot("aurora: lastVertSize", static_cast<int64_t>(gfx::g_stats.lastVertSize));
  TracyPlot("aurora: lastUniformSize", static_cast<int64_t>(gfx::g_stats.lastUniformSize));
  TracyPlot("aurora: lastIndexSize", static_cast<int64_t>(gfx::g_stats.lastIndexSize));
  TracyPlot("aurora: lastStorageSize", static_cast<int64_t>(gfx::g_stats.lastStorageSize));
  TracyPlot("aurora: lastTextureUploadSize", static_cast<int64_t>(gfx::g_stats.lastTextureUploadSize));
  TracyPlot("aurora: frameIndex", static_cast<int64_t>(gfx::current_frame()));
#if defined(TRACY_ENABLE) && defined(_WIN32)
  const auto fileTimeValue = [](const FILETIME& value) noexcept {
    ULARGE_INTEGER result{};
    result.LowPart = value.dwLowDateTime;
    result.HighPart = value.dwHighDateTime;
    return result.QuadPart;
  };
  FILETIME creation{}, exit{}, processKernel{}, processUser{}, threadKernel{}, threadUser{};
  const bool processTimesAvailable =
      GetProcessTimes(GetCurrentProcess(), &creation, &exit, &processKernel, &processUser) != FALSE;
  const bool threadTimesAvailable =
      GetThreadTimes(GetCurrentThread(), &creation, &exit, &threadKernel, &threadUser) != FALSE;
  const uint64_t processCpu100ns =
      processTimesAvailable ? fileTimeValue(processKernel) + fileTimeValue(processUser) : 0;
  const uint64_t threadCpu100ns =
      threadTimesAvailable ? fileTimeValue(threadKernel) + fileTimeValue(threadUser) : 0;
  static uint64_t previousProcessCpu100ns = processCpu100ns;
  static uint64_t previousThreadCpu100ns = threadCpu100ns;
  TracyPlot("aurora: processCpuUsPerFrame",
            static_cast<int64_t>((processCpu100ns - previousProcessCpu100ns) / 10));
  TracyPlot("aurora: mainThreadCpuUsPerFrame",
            static_cast<int64_t>((threadCpu100ns - previousThreadCpu100ns) / 10));
  previousProcessCpu100ns = processCpu100ns;
  previousThreadCpu100ns = threadCpu100ns;
#endif
  FrameMarkNamed("Aurora frame");
}

// One complete frame-worker cycle. The scene encode only leaves the renderer mutex when
// interpolation actually inserts slots; otherwise both phases publish together.
bool run_frame_worker_cycle(gfx::SealedFrame& sealedFrame) noexcept {
  ZoneScopedN("Frame worker cycle");
  gpu::fail_if_device_lost();
  SealedFrameContext ctx;
  {
    std::lock_guard lock(g_frameWorker.mutex);
    ctx.present = g_frameWorker.present;
  }
  std::vector<PresentationJob> presentationJobs;
  bool overlapEncode = false;
  // Stage times of a cycle, logged when it runs long (the producer waits on it in GXDrawDone).
  using WorkerClock = std::chrono::steady_clock;
  const auto cycleStart = WorkerClock::now();
  WorkerClock::time_point sealed{}, encoded{};
  {
    std::lock_guard gpuLock(g_rendererGpuMutex);
    seal_frame_locked(sealedFrame, ctx);
    sealed = WorkerClock::now();
    // With the GX thread on (gx_worker.hpp), encode after preparing the next frame and outside the renderer lock, as
    // with frame interpolation: otherwise the GX thread cannot decode the next frame until this one is encoded.
    // The same order is the default without either (AURORA_OVERLAP_ENCODE=0: encode in the lock, before SEALED). The
    // producer's first FIFO drain of a frame waits for SEALED (fifo.cpp), which an in-lock encode delays by the whole
    // encode: ~400 us every frame in Brawl Training. Overlapped: game-thread critical path -11% mean, -13% p99 there
    // (pacing spin off), game work +2%.
    static const bool overlapRequested = [] {
      const char* v = std::getenv("AURORA_OVERLAP_ENCODE");
      return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    overlapEncode = ctx.interpolationActive || gx::worker::enabled() || overlapRequested;
    if (!overlapEncode) {
      presentationJobs = encode_sealed_frame(sealedFrame, ctx);
    }
    encoded = WorkerClock::now();
  }
  if (!overlapEncode) {
    publish_presentations(std::move(presentationJobs), ctx.interpolationActive);
  }
  const auto published = WorkerClock::now();

  {
    std::unique_lock lock(g_frameWorker.mutex);
    g_frameWorker.cv.wait(lock, [] { return g_frameWorker.stop || g_frameWorker.prepareAllowed; });
    if (g_frameWorker.stop) {
      return false;
    }
    g_frameWorker.prepareAllowed = false;
  }

  // Preparing the next frame belongs to the SEALED phase: without a fresh pass 0 and mapped
  // staging buffers the producer's drain has nowhere to put its commands.
  bool imguiNewFrameOwed = false;
  const auto prepareStart = WorkerClock::now();
  const bool prepared = begin_frame_impl(
      false, overlapEncode ? ImGuiFramePolicy::Deferred : ImGuiFramePolicy::Immediate,
      &imguiNewFrameOwed);
  {
    const auto prepareEnd = WorkerClock::now();
    const auto msOf = [](WorkerClock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
    const double busy = msOf(published - cycleStart) + msOf(prepareEnd - prepareStart);
    static WorkerClock::time_point s_window{};
    static int s_logged = 0;
    if (prepareEnd - s_window > std::chrono::minutes(1)) {
      s_window = prepareEnd;
      s_logged = 0;
    }
    if (busy >= 16.7 && s_logged++ < 30) {
      Log.info("Slow render frame: {:.1f} ms (seal {:.1f} [efb {:.1f} staging {:.1f} (unmap {:.1f} copy {:.1f} map {:.1f}) "
               "imgui {:.1f} passes {:.1f}], encode {:.1f}, publish {:.1f}, prepare next {:.1f}; {} pipelines queued)",
               busy, msOf(sealed - cycleStart), ctx.sealEfbMs, ctx.sealStagingMs, gfx::g_lastStagingUnmapMs,
               gfx::g_lastStagingCopyMs, gfx::g_lastStagingMapMs, ctx.sealImguiMs, ctx.sealPassesMs,
               msOf(encoded - sealed), msOf(published - encoded), msOf(prepareEnd - prepareStart),
               gfx::g_stats.queuedPipelines);
    }
  }

  {
    std::lock_guard lock(g_frameWorker.mutex);
    g_frameWorker.framePrepared = prepared;
    g_frameWorker.sealed.store(true, std::memory_order_release);
    if (!overlapEncode) {
      g_frameWorker.ready.store(true, std::memory_order_release);
    }
  }
  g_frameWorker.cv.notify_all();

  if (overlapEncode) {
    // Mutex-free: the producer drains and records the next frame in parallel, taking the renderer
    // mutex per drain, and this phase never takes it.
    presentationJobs = encode_sealed_frame(sealedFrame, ctx);
    publish_presentations(std::move(presentationJobs), ctx.interpolationActive);
    if (imguiNewFrameOwed) {
      // Safe only now: every slot has replayed this frame's ImGui draw lists.
      std::lock_guard gpuLock(g_rendererGpuMutex);
      imgui::new_frame(window::get_window_size());
    }
    {
      std::lock_guard lock(g_frameWorker.mutex);
      g_frameWorker.ready.store(true, std::memory_order_release);
    }
    g_frameWorker.cv.notify_all();
  }

  record_frame_telemetry();
  return true;
}
#endif

// Synchronous frame submission: seal, encode and present inline on the calling thread. Used when
// the frame worker is disabled (RenderDoc captures) and on the boot path.
void end_frame_impl(bool pumpEvents, bool drainFifo, bool present) {
  ZoneScoped;
#ifdef AURORA_ENABLE_GX
  gpu::fail_if_device_lost();
  if (pumpEvents) {
    window::pump_events();
  }
  gfx::SealedFrame sealedFrame;
  SealedFrameContext ctx;
  ctx.present = present;
  std::vector<PresentationJob> presentationJobs;
  if (drainFifo) gx::fifo::drain();
  gx::worker::sync();  // the GX thread has decoded everything this frame submitted
  gx::worker::note_frame();
  {
    std::lock_guard gpuLock(g_rendererGpuMutex);
    seal_frame_locked(sealedFrame, ctx);
    presentationJobs = encode_sealed_frame(sealedFrame, ctx);
  }
  publish_presentations(std::move(presentationJobs), ctx.interpolationActive);
  record_frame_telemetry();
#else
  (void)pumpEvents;
  (void)drainFifo;
  (void)present;
#endif
}

bool begin_frame() noexcept {
#ifdef AURORA_ENABLE_GX
  // The asynchronous fast path below can return a logically prepared frame
  // without entering begin_frame_impl(), so loss must be checked before it.
  gpu::fail_if_device_lost();
#endif
  // end_frame already synced; anything submitted since must still land in the frame it was meant for.
  gx::worker::sync();
#ifdef AURORA_ENABLE_GX
  if (gpu::device_lost() && !gpu::closing_for_lost_device() && !recover_lost_device()) {
    return false;
  }
  if (gpu::closing_for_lost_device()) {
    return false;
  }
#endif
  if (!frame_worker_requested()) {
    return begin_frame_impl(true);
  }

  ensure_frame_worker_started();
  // SDL needs event pumping on the window-owning producer thread, and the worker passes
  // pumpEvents=false, so keep it here even when the fast path returns early.
  window::pump_events();
  bool waitForSurfacePreparation = false;
#ifdef AURORA_ENABLE_GX
  // A surface mutation can legitimately fail preparation, and optimistic success would let GX/ImGui
  // record into a frame that was never begun, so join this path and return its real result.
  waitForSurfacePreparation =
      !window::is_presentable() || !gpu::has_surface() ||
      window::native_resize_pending() || window::is_paused() ||
      !window::native_window_size_matches(
          gpu::g_graphicsConfig.surfaceWidth,
          gpu::g_graphicsConfig.surfaceHeight);
#endif
  bool workerPreparationPending = false;
  {
    std::lock_guard lock(g_frameWorker.mutex);
    // The runtime begins right after an asynchronous end, so treat the worker's pending begin as an
    // active frame unless a resize needs the real preparation result.
    if (!g_frameWorker.ready.load(std::memory_order_acquire)) {
      g_frameWorker.prepareAllowed = true;
      g_frameWorker.cv.notify_one();
      if (!waitForSurfacePreparation) {
        return true;
      }
      workerPreparationPending = true;
    } else if (g_frameWorker.framePrepared) {
      return true;
    }
  }

  if (workerPreparationPending) {
    // DONE, not SEALED: this only runs while the window is changing and the caller is about to act on
    // the surface, so keep the resize path fully serialized.
    wait_for_frame_worker_private(FrameWorkerPhase::Done);
    std::lock_guard lock(g_frameWorker.mutex);
    return g_frameWorker.framePrepared;
  }

  {
    std::lock_guard lock(g_frameWorker.mutex);
    if (g_frameWorker.framePrepared) {
      return true;
    }
  }

  const bool prepared = begin_frame_impl(false);
  {
    std::lock_guard lock(g_frameWorker.mutex);
    g_frameWorker.framePrepared = prepared;
  }
  return prepared;
}

void end_frame(bool present = true) {
#ifdef AURORA_ENABLE_GX
  gpu::fail_if_device_lost();
#endif
  if (!frame_worker_requested()) {
    end_frame_impl(true, true, present);
    return;
  }

  ensure_frame_worker_started();
  // DONE: this seals another frame, which means reusing the worker's encoder
  // state and its SealedFrame. The previous cycle must be completely finished.
  const auto workerWaitStart = PresentClock::now();
  wait_for_frame_worker_private(FrameWorkerPhase::Done);
#ifdef AURORA_ENABLE_GX
  {
    // The inserted-frame controller of a paced producer (aurora_set_paced_present_schedule), one look per presented
    // frame: the frames since the last one waited this long for the frame worker (a rollback's re-runs, right after a
    // frame whose inserted frames were still encoding), and the presenter's lateness meanwhile.
    static std::chrono::nanoseconds s_workerWaited{};
    static uint64_t s_lastSuperseded = 0, s_lastDropped = 0;
    s_workerWaited += std::chrono::duration_cast<std::chrono::nanoseconds>(PresentClock::now() - workerWaitStart);
    // AURORA_PACING_CONTROLLER=0 (A/B runs): a paced producer's inserted frames stay at the configured count.
    static const bool controllerOn = [] {
      const char* v = std::getenv("AURORA_PACING_CONTROLLER");
      return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    if (present && controllerOn && g_presentScheduleDueNanos.load(std::memory_order_acquire) != 0) {
      static const auto kWaitBudget = std::chrono::microseconds([] {
        const char* v = std::getenv("AURORA_PACING_WAIT_US");
        return v != nullptr ? std::atoll(v) : 2000;
      }());
      const uint64_t superseded = g_supersededJobs.load(std::memory_order_relaxed);
      const uint64_t dropped = g_queueDroppedJobs.load(std::memory_order_relaxed);
      // What made the frame miss (bits, gx::report_presentation_health): its own image came over 2 ms past its hold
      // and the producer had waited for the frame worker (the previous frame's inserted frames still encoding), an
      // inserted frame presented late, inserted frames dropped for a newer frame, the presenter's queue overflowing.
      uint32_t reasons = 0;
      if (g_heldFrameLateNanos.exchange(0, std::memory_order_relaxed) > 2'000'000 && s_workerWaited > kWaitBudget / 2) {
        reasons |= 1;
      }
      if (g_lateSlotsForController.exchange(0, std::memory_order_relaxed) != 0) reasons |= 2;
      if (superseded != s_lastSuperseded) reasons |= 4;
      if (dropped != s_lastDropped) reasons |= 8;
      s_lastSuperseded = superseded;
      s_lastDropped = dropped;
      gx::report_presentation_health(reasons);
    }
    if (present) s_workerWaited = {};
  }
#endif

  // Seal all current GX work on the CPU while the renderer is known ready.
  // Later FIFO writes belong exclusively to the next frame.
  gx::fifo::drain();
  gx::worker::sync();  // the GX thread has decoded everything this frame submitted
  gx::worker::note_frame();
  {
    std::lock_guard lock(g_frameWorker.mutex);
    g_frameWorker.framePrepared = false;
    g_frameWorker.sealed.store(false, std::memory_order_release);
    g_frameWorker.ready.store(false, std::memory_order_release);
    g_frameWorker.jobPending = true;
    g_frameWorker.prepareAllowed = false;
    g_frameWorker.present = present;
  }
  g_frameWorker.cv.notify_one();
}
} // namespace

void run_frame_worker_wait_callback() noexcept {
  // The pump runs guest code: never on the GX thread, whose producer pumps from its own sync() wait.
  if (gx::worker::on_gx_thread()) {
    return;
  }
  if (const auto callback = g_frameWorkerWaitCallback.load(std::memory_order_acquire)) {
    callback();
  }
}

void wait_for_frame_worker() noexcept { wait_for_frame_worker_private(FrameWorkerPhase::Done); }
std::chrono::nanoseconds wait_for_frame_worker_sealed() noexcept {
  if (g_frameWorker.sealed.load(std::memory_order_acquire)) {
    return std::chrono::nanoseconds::zero();
  }
  const auto started = std::chrono::steady_clock::now();
  wait_for_frame_worker_private(FrameWorkerPhase::Sealed);
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started);
}
bool frame_worker_sealed() noexcept { return g_frameWorker.sealed.load(std::memory_order_acquire); }
bool wait_for_frame_worker_for(std::chrono::microseconds timeout) noexcept {
  return wait_for_frame_worker_private_for(FrameWorkerPhase::Done, timeout);
}
std::recursive_mutex& renderer_gpu_mutex() noexcept { return g_rendererGpuMutex; }
void submit_staging_commands(gpu::Encoder&& commands) {
  std::lock_guard submitLock(g_queueSubmitMutex);
  commands.submit();
}
} // namespace aurora

// C API bindings
AuroraInfo aurora_initialize(int argc, char* argv[], const AuroraConfig* config) {
  return aurora::initialize(argc, argv, *config);
}
void aurora_shutdown() { aurora::shutdown(); }
const AuroraEvent* aurora_update() { return aurora::update(); }
bool aurora_begin_frame() { return aurora::begin_frame(); }
void aurora_end_frame() { aurora::end_frame(); }
void aurora_end_frame_unpresented() { aurora::end_frame(false); }
void aurora_set_frame_worker_wait_callback(AuroraFrameWorkerWaitCallback callback) {
  aurora::g_frameWorkerWaitCallback.store(callback, std::memory_order_release);
}
void aurora_wait_for_frame_worker() { aurora::wait_for_frame_worker(); }
// Wait until the GX thread has decoded everything submitted so far (gx_worker.hpp); no-op when it is off. For runtime
// code about to reuse memory it handed to GX by pointer.
extern "C" void aurora_gx_sync() { aurora::gx::worker::sync(); }
// An ordering point, not a wait: everything recorded so far is decoded before anything recorded after (drained; with
// the GX thread on, handed to it in order). What GXDrawDone does for a copy that only needs FIFO order, without
// waiting for the GX thread: copies are queued behind the draws they read.
extern "C" void aurora_gx_order_point() {
  aurora::gx::fifo::drain();
  aurora::gx::worker::flush();
}
// The guest's GXFlush (gx_worker.hpp flush_point): the work submitted so far goes to the GX thread now.
extern "C" void aurora_gx_flush_point() { aurora::gx::worker::flush_point(); }
// Time the calling (producer) thread spent blocked waiting for the GX thread since the last call, in nanoseconds.
extern "C" uint64_t aurora_gx_take_sync_wait_nanos() { return aurora::gx::worker::take_sync_wait_nanos(); }
// Time the producer spent blocked waiting for the frame worker since the last call, in nanoseconds.
extern "C" uint64_t aurora_take_frame_worker_wait_nanos() {
  return aurora::g_producerFrameWorkerWaitNanos.exchange(0, std::memory_order_relaxed);
}
bool aurora_wait_for_frame_worker_for(uint32_t timeoutMicros) {
  return aurora::wait_for_frame_worker_for(std::chrono::microseconds(timeoutMicros));
}
void aurora_set_seal_present_schedule(uint64_t readyNanos, uint64_t intervalNanos) {
  aurora::g_presentScheduleDueNanos.store(0, std::memory_order_release);
  aurora::g_presentScheduleBaseNanos.store(readyNanos, std::memory_order_release);
  aurora::g_presentScheduleIntervalNanos.store(intervalNanos, std::memory_order_release);
  aurora::g_presentScheduleSealAnchored.store(true, std::memory_order_release);
}
void aurora_set_paced_present_schedule(uint64_t dueNanos, uint64_t intervalNanos) {
  aurora::g_presentScheduleDueNanos.store(dueNanos, std::memory_order_release);
  aurora::g_presentScheduleBaseNanos.store(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               aurora::PresentClock::now().time_since_epoch()).count()),
                                           std::memory_order_release);
  aurora::g_presentScheduleIntervalNanos.store(intervalNanos, std::memory_order_release);
  aurora::g_presentScheduleSealAnchored.store(true, std::memory_order_release);
}
void aurora_set_display_variable_refresh(int state) {
  aurora::g_displayVariableRefresh.store(state, std::memory_order_release);
}
void aurora_take_pacing_stats(AuroraPacingStats* stats) {
  if (stats == nullptr) return;
  *stats = AuroraPacingStats{};
  std::vector<aurora::PacingPresent> presents;
  const auto now = aurora::PresentClock::now();
  {
    std::lock_guard lock(aurora::g_pacingMutex);
    presents.swap(aurora::g_pacingPresents);
    stats->seconds = std::chrono::duration<double>(now - aurora::g_pacingWindowStart).count();
    aurora::g_pacingWindowStart = now;
    stats->framesAlone = std::exchange(aurora::g_pacingFramesAlone, 0);
    stats->lateSlots = std::exchange(aurora::g_pacingLateSlots, 0);
    stats->holds = std::exchange(aurora::g_pacingHolds, 0);
    stats->holdMsSum = std::exchange(aurora::g_pacingHoldMsSum, 0.0);
    stats->holdMsMax = std::exchange(aurora::g_pacingHoldMsMax, 0.0);
  }
  static uint64_t lastSuperseded = 0, lastDropped = 0;
  const uint64_t superseded = aurora::g_supersededJobs.load(std::memory_order_relaxed);
  const uint64_t dropped = aurora::g_queueDroppedJobs.load(std::memory_order_relaxed);
  stats->superseded = superseded - lastSuperseded;
  stats->queueDrops = dropped - lastDropped;
  lastSuperseded = superseded;
  lastDropped = dropped;
  stats->presents = presents.size();
  // The game frames' own images, one to the next.
  constexpr double kFrameMs = 1000.0 * 1001.0 / 60000.0;
  double sum = 0, sq = 0;
  int64_t previous = 0;
  for (const auto& p : presents) {
    if (!p.frameImage) continue;
    ++stats->frames;
    if (previous != 0) {
      const double ms = static_cast<double>(p.ns - previous) / 1e6;
      if (ms < 100.0) {
        sum += ms;
        sq += ms * ms;
        stats->frameIntervalMaxMs = (std::max)(stats->frameIntervalMaxMs, ms);
        if (std::abs(ms - kFrameMs) > 2.0) ++stats->frameIntervalsOff;
      }
    }
    previous = p.ns;
  }
  const double intervals = stats->frames > 1 ? static_cast<double>(stats->frames - 1) : 0.0;
  if (intervals > 0) {
    stats->frameIntervalMs = sum / intervals;
    stats->frameIntervalSdMs = std::sqrt((std::max)(0.0, sq / intervals - stats->frameIntervalMs * stats->frameIntervalMs));
  }
  // The modelled screen: each refresh shows the newest picture presented before it. A picture's motion is even when
  // what the next one shows moved on by about its time on screen at the game's speed.
  const uint64_t period = aurora::g_displayPeriodNanos.load(std::memory_order_acquire);
  const double periodNs = period != 0 ? static_cast<double>(period) : 1e9 / 240.0;
  stats->refreshHz = 1e9 / periodNs;
  const double perRefresh = periodNs / (kFrameMs * 1e6);  // game frames a refresh
  if (presents.size() >= 8) {
    double shown = 0, pictures = 0, uneven = 0;
    for (int phase = 0; phase < 4; ++phase) {
      const double start = static_cast<double>(presents.front().ns) + periodNs * (1.0 + phase / 4.0);
      const double end = static_cast<double>(presents.back().ns);
      size_t at = 0;
      size_t current = SIZE_MAX;
      int64_t runs = 0;
      size_t runPicture = SIZE_MAX;
      for (double b = start; b <= end; b += periodNs) {
        while (at + 1 < presents.size() && static_cast<double>(presents[at + 1].ns) <= b) ++at;
        if (at != current) {
          if (runPicture != SIZE_MAX && runs > 0) {
            const double moved = presents[at].position - presents[runPicture].position;
            const double expected = static_cast<double>(runs) * perRefresh;
            if (moved > 0 && moved < 8.0) {
              pictures += 1;
              if (std::abs(moved / expected - 1.0) > 0.3) uneven += 1;
            }
          }
          shown += 1;
          current = at;
          runPicture = at;
          runs = 0;
        }
        ++runs;
      }
    }
    stats->shownPerSecond = stats->seconds > 0 ? shown / 4.0 / stats->seconds : 0.0;
    stats->unevenShare = pictures > 0 ? uneven / pictures : 0.0;
  }
}
void aurora_set_present_schedule(uint64_t baseNanos, uint64_t intervalNanos) {
  aurora::g_presentScheduleDueNanos.store(0, std::memory_order_release);
  aurora::g_presentScheduleSealAnchored.store(false, std::memory_order_release);
  aurora::g_presentScheduleBaseNanos.store(baseNanos, std::memory_order_release);
  aurora::g_presentScheduleIntervalNanos.store(intervalNanos, std::memory_order_release);
}
void aurora_report_producer_paced(bool paced) {
#ifdef AURORA_ENABLE_GX
  aurora::gx::report_producer_paced(paced);
#else
  (void)paced;
#endif
}
void aurora_get_frame_interpolation_diagnostics(AuroraFrameInterpolationDiagnostics* diagnostics) {
  if (diagnostics != nullptr) {
    aurora::gx::get_frame_interpolation_diagnostics(*diagnostics);
    diagnostics->encodeNanos = aurora::g_interpEncodeNanos.load(std::memory_order_relaxed);
    diagnostics->encodedFrames = aurora::g_interpEncodedFrames.load(std::memory_order_relaxed);
    diagnostics->supersededJobs = aurora::g_supersededJobs.load(std::memory_order_relaxed);
    diagnostics->frameLatencyNanos = aurora::g_frameLatencyNanos.load(std::memory_order_relaxed);
    diagnostics->frameLatencyCount = aurora::g_frameLatencyCount.load(std::memory_order_relaxed);
    diagnostics->frameLatencyMaxNanos = aurora::g_frameLatencyMaxNanos.load(std::memory_order_relaxed);
  }
}

void aurora_get_present_timing(AuroraPresentTiming* timing) {
  if (timing != nullptr) {
    *timing = aurora::snapshot_present_timing();
  }
}
void aurora_set_vsync(bool enabled) { aurora::gpu::request_vsync(enabled); }
bool aurora_get_vsync() { return aurora::gpu::vsync_enabled(); }
void aurora_set_msaa(uint32_t samples) { aurora::gpu::request_msaa(samples); }
uint32_t aurora_get_msaa() { return aurora::gpu::g_graphicsConfig.msaaSamples; }
void aurora_set_texture_anisotropy(uint32_t maxAnisotropy) {
  aurora::gpu::set_texture_anisotropy(static_cast<uint16_t>(std::min<uint32_t>(maxAnisotropy, 16)));
}
uint32_t aurora_get_texture_anisotropy() { return aurora::gpu::texture_anisotropy(); }
void aurora_set_picture_adjustments(float sharpening, float brightness, float contrast, float vibrance) {
  aurora::gpu::PictureAdjust adjust = aurora::gpu::picture_adjust();
  adjust.sharpening = sharpening;
  adjust.brightness = brightness;
  adjust.contrast = contrast;
  adjust.vibrance = vibrance;
  aurora::gpu::set_picture_adjust(adjust);
}
void aurora_set_crt_filter(uint32_t mode) {
  aurora::gpu::PictureAdjust adjust = aurora::gpu::picture_adjust();
  adjust.crt = mode <= 3 ? mode : 0;
  aurora::gpu::set_picture_adjust(adjust);
}
void aurora_set_locals_scene(const uint8_t* room, uint32_t roomWidth, uint32_t roomHeight, const uint8_t* light,
                             uint32_t lightWidth, uint32_t lightHeight, const uint8_t* glass, uint32_t glassWidth,
                             uint32_t glassHeight) {
  aurora::gpu::set_locals_scene(room, roomWidth, roomHeight, light, lightWidth, lightHeight, glass, glassWidth,
                                glassHeight);
}
namespace aurora::gx { extern std::atomic<bool> g_pacingExempt; }
void aurora_set_frame_pacing_exempt(bool exempt) { aurora::gx::g_pacingExempt.store(exempt, std::memory_order_release); }

void aurora_set_frame_interpolation_mode(uint32_t mode) {
#ifdef AURORA_ENABLE_GX
  aurora::gx::set_frame_interpolation_mode(mode);
#else
  (void)mode;
#endif
}
uint32_t aurora_get_frame_interpolation_mode() {
#ifdef AURORA_ENABLE_GX
  return aurora::gx::frame_interpolation_mode();
#else
  return 0;
#endif
}
void aurora_mark_frame_discontinuous() {
#ifdef AURORA_ENABLE_GX
  aurora::gx::mark_frame_discontinuous();
#endif
}
void aurora_set_frame_interpolation_fps(uint32_t targetFps) {
#ifdef AURORA_ENABLE_GX
  aurora::gx::set_frame_interpolation_fps(targetFps);
#else
  (void)targetFps;
#endif
}
uint32_t aurora_get_frame_interpolation_fps() {
#ifdef AURORA_ENABLE_GX
  return aurora::gx::frame_interpolation_fps();
#else
  return 0;
#endif
}
void aurora_request_frame_capture(uint32_t frame, const char* outputPath) {
  aurora::g_captureOutputPath = outputPath != nullptr ? outputPath : "frame_capture.bmp";
  aurora::g_captureFrame.store(frame, std::memory_order_release);
}
void aurora_set_button_icon_style(int style) {
#ifdef AURORA_ENABLE_GX
  aurora::gfx::texture_replacement::set_button_icon_style(style);
#endif
}
int aurora_button_icon_style() {
#ifdef AURORA_ENABLE_GX
  return aurora::gfx::texture_replacement::button_icon_style();
#else
  return -1;
#endif
}
bool aurora_button_icon_marker(int id) {
#ifdef AURORA_ENABLE_GX
  if (id <= 0 || id >= 8) return false;
  const uint32_t seen = aurora::gx::g_spmMarkerFrames[id].load(std::memory_order_relaxed);
  return seen != 0 && aurora::gfx::current_frame() + 1 - seen <= 3;
#else
  return false;
#endif
}
bool aurora_flush_efb_copies_to_ram() {
#ifdef AURORA_ENABLE_GX
  if (!aurora::gfx::efb_ram::has_pending()) {
    return true;
  }
  // This finalizes the frame still being recorded, on the producer thread, so join the whole cycle
  // first: the encode phase owns the previous passes, EFB targets and image pool.
  aurora::wait_for_frame_worker();
  // The renderer is about to submit a prefix of the active frame. Its resumed
  // suffix cannot safely be replayed against the same mutable EFB resources.
  aurora::gx::mark_frame_interpolation_replay_unsafe();
  aurora::gx::fifo::drain();
  aurora::gx::worker::sync();  // a readback: every submitted draw and copy decoded first
  if (!aurora::gfx::efb_ram::prepare_downloads()) return false;
  aurora::gpu::Encoder encoder;
  aurora::gfx::end_batch(encoder);
  aurora::gfx::render(encoder);
  aurora::gfx::efb_ram::encode_downloads(encoder);
  {
    std::lock_guard submitLock(aurora::g_queueSubmitMutex);
    encoder.submit();
  }
  const bool copied = aurora::gfx::efb_ram::complete_downloads();
  aurora::gfx::after_submit();
  const bool resumed = aurora::gfx::resume_frame();
  return copied && resumed;
#else
  return true;
#endif
}
bool aurora_flush_efb_copy_to_ram(void* dest) {
#ifdef AURORA_ENABLE_GX
  // has_pending walks the pending-copy vectors, which the GX thread appends to (schedule, under this lock) and the
  // frame worker clears: unlocked, a walk during a reallocating push_back can pair the old begin with the new end.
  bool pending = false;
  if (dest != nullptr) {
    std::lock_guard gpuLock(aurora::renderer_gpu_mutex());
    pending = aurora::gfx::efb_ram::has_pending(dest);
  }
  if (!pending) {
    return false;
  }

  // See aurora_flush_efb_copies_to_ram: this encodes the in-progress frame on
  // the producer thread, so the worker's overlapped encode has to be finished.
  aurora::wait_for_frame_worker();
  // Preserve the requested output cadence by duplicating the completed native
  // image instead of replaying this split frame.
  aurora::gx::mark_frame_interpolation_replay_unsafe();
  aurora::gx::fifo::drain();
  aurora::gx::worker::sync();  // a readback: every submitted draw and copy decoded first
  if (!aurora::gfx::efb_ram::prepare_downloads(dest)) return false;
  aurora::gpu::Encoder encoder;
  aurora::gfx::end_batch(encoder);
  aurora::gfx::render(encoder);
  aurora::gfx::efb_ram::encode_downloads(encoder, dest);
  {
    std::lock_guard submitLock(aurora::g_queueSubmitMutex);
    encoder.submit();
  }
  const bool copied = aurora::gfx::efb_ram::complete_downloads();
  aurora::gfx::after_submit();
  const bool resumed = aurora::gfx::resume_frame();
  return copied && resumed;
#else
  (void)dest;
  return true;
#endif
}
bool aurora_read_display_copy(uint8_t* rgba, uint32_t width, uint32_t height) {
#ifdef AURORA_ENABLE_GX
  // The last finished display copy (the frame on screen), read back once and scaled to width x height RGBA:
  // what a game that reads its XFB with the CPU sees (Brawl's Classic score screen picture).
  aurora::wait_for_frame_worker();
  // The GX thread reassigns displayCopyTexture (copy_disp_decoded): it must be idle before this copies the
  // shared_ptr, or the copy can tear the pointer/control block (as the other readbacks: drain, then sync).
  aurora::gx::fifo::drain();
  aurora::gx::worker::sync();
  const auto texture = aurora::gx::g_gxState.displayCopyTexture;
  if (!texture || rgba == nullptr || width == 0 || height == 0) return false;
  const auto format = texture->format;
  const bool bgra = format == SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM || format == SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM_SRGB;
  const bool rgba8 = format == SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM || format == SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB;
  if (!bgra && !rgba8 || !texture->texture) return false;
  const uint32_t srcW = texture->size.width, srcH = texture->size.height;
  const uint32_t bytesPerRow = srcW * 4;
  const uint64_t bufferSize = static_cast<uint64_t>(bytesPerRow) * srcH;
  auto buffer = aurora::gpu::create_transfer_buffer(false, static_cast<uint32_t>(bufferSize));
  if (!buffer) return false;
  SDL_GPUFence* fence = nullptr;
  {
    aurora::gpu::Encoder encoder;
    aurora::gpu::download_from_texture(encoder, *texture->texture, 0, 0, srcW, srcH, *buffer, 0, srcW);
    std::lock_guard submitLock(aurora::g_queueSubmitMutex);
    fence = encoder.submit_with_fence();
  }
  if (fence == nullptr) return false;
  SDL_WaitForGPUFences(aurora::gpu::g_device, true, &fence, 1);
  SDL_ReleaseGPUFence(aurora::gpu::g_device, fence);
  const auto* pixels =
      static_cast<const uint8_t*>(SDL_MapGPUTransferBuffer(aurora::gpu::g_device, buffer->handle, false));
  if (pixels == nullptr) return false;
  for (uint32_t y = 0; y < height; ++y) {
    const uint8_t* row = pixels + static_cast<size_t>((y * 2 + 1) * srcH / (height * 2)) * bytesPerRow;
    for (uint32_t x = 0; x < width; ++x) {
      const uint8_t* p = row + static_cast<size_t>((x * 2 + 1) * srcW / (width * 2)) * 4;
      uint8_t* out = rgba + (static_cast<size_t>(y) * width + x) * 4;
      out[0] = bgra ? p[2] : p[0];
      out[1] = p[1];
      out[2] = bgra ? p[0] : p[2];
      out[3] = 255;
    }
  }
  SDL_UnmapGPUTransferBuffer(aurora::gpu::g_device, buffer->handle);
  return true;
#else
  (void)rgba;
  (void)width;
  (void)height;
  return false;
#endif
}
AuroraBackend aurora_get_backend() { return aurora::g_config.desiredBackend; }
uint32_t aurora_get_device_recoveries() {
#ifdef AURORA_ENABLE_GX
  return aurora::g_deviceRecoveries.load(std::memory_order_acquire);
#else
  return 0;
#endif
}
bool aurora_closing_for_lost_device() {
#ifdef AURORA_ENABLE_GX
  return aurora::gpu::closing_for_lost_device();
#else
  return false;
#endif
}
const AuroraBackend* aurora_get_available_backends(size_t* count) {
  if (count != nullptr) {
    *count = aurora::PreferredBackendOrder.size();
  }
  return aurora::PreferredBackendOrder.data();
}
void aurora_set_log_level(AuroraLogLevel level) { aurora::g_config.logLevel = level; }
void aurora_set_pause_on_focus_lost(bool value) { aurora::g_config.pauseOnFocusLost = value; }
void aurora_set_disable_copy_filter(bool disabled) { aurora::g_config.disableCopyFilter = disabled; }
bool aurora_get_disable_copy_filter() { return aurora::g_config.disableCopyFilter; }
void aurora_set_background_input(bool value) {
  aurora::g_config.allowJoystickBackgroundEvents = value;
  aurora::window::set_background_input(value);
}
void aurora_set_display_mode(AuroraDisplayMode mode) { aurora::window::set_display_mode(mode); }
AuroraDisplayMode aurora_get_display_mode() { return aurora::window::get_display_mode(); }
int aurora_get_display_count() { return aurora::window::get_display_count(); }
int aurora_get_window_display() { return aurora::window::get_window_display(); }
const char* aurora_get_display_name(int index) { return aurora::window::get_display_name(index); }
void aurora_move_to_display(int index) { aurora::window::move_to_display(index); }
bool aurora_window_place_on_current_display(bool hasPosition, int32_t x, int32_t y, uint32_t w, uint32_t h,
                                            int32_t* outX, int32_t* outY) {
  return aurora::window::window_place_on_current_display(hasPosition, x, y, w, h, outX, outY);
}
void aurora_set_metalfx_spatial(bool enabled) { aurora::g_metalfxRequested.store(enabled); }
bool aurora_get_metalfx_spatial() { return aurora::g_metalfxRequested.load(); }
bool aurora_is_metalfx_spatial_supported() { return aurora::g_metalfxSupported.load(); }
AuroraMetalFXStatus aurora_get_metalfx_status() { return aurora::g_metalfxStatus.load(); }
