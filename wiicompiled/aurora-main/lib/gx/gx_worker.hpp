#pragma once

#include <cstdint>
#include <functional>
#include <utility>

// The GX thread: decodes the game's GX command stream on its own core while the game thread runs ahead, the way the
// Wii's GPU command processor consumed the FIFO alongside the CPU (Dolphin's dual-core mode). The game observes GPU
// results only at sync points - draw done, EFB/display readbacks, copies, frame boundaries - where sync() waits for
// everything submitted so far.
//
// On with AURORA_GX_THREAD=1 (default). Off (AURORA_GX_THREAD=0): decoding stays inline on the game thread.
namespace aurora::gx::worker {

bool enabled() noexcept;
bool on_gx_thread() noexcept;

#ifndef AURORA_TLS_CONSTINIT
#if defined(__clang__)
#define AURORA_TLS_CONSTINIT [[clang::require_constant_initialization]]
#elif defined(__GNUC__) && __GNUC__ >= 10
#define AURORA_TLS_CONSTINIT __constinit
#else
#define AURORA_TLS_CONSTINIT
#endif
#endif
namespace detail {
extern bool g_enabled;
AURORA_TLS_CONSTINIT extern thread_local bool t_onGx;
} // namespace detail

inline bool producer() noexcept { return detail::g_enabled && !detail::t_onGx; }
void flush() noexcept;

void start();
void stop() noexcept;

// Producer side. Bytes are copied into the open batch.
void submit_fifo(const uint8_t* data, uint32_t size);
// Raw big-endian Wii guest FIFO bytes (may split packets across chunks; decoded via fifo::process_stream).
void submit_guest_fifo(const uint8_t* data, uint32_t size);
void submit_display_list(const uint8_t* data, uint32_t size, bool bigEndian);
void submit_raw_draw(uint8_t prim, uint8_t fmt, const uint8_t* vertices, uint16_t vtxCount, uint32_t vertexBytes);
void submit_call(std::function<void()> fn);
void submit_bp(uint32_t word);
void submit_source_vtx_desc(uint8_t attr, uint8_t type);

template <class F>
void run_ordered(F&& fn) {
  if (producer()) {
    submit_call(std::function<void()>(std::forward<F>(fn)));
  } else {
    fn();
  }
}

bool holds_batch_lock() noexcept;

class BatchLockRelease {
public:
  BatchLockRelease() noexcept;
  ~BatchLockRelease();
  BatchLockRelease(const BatchLockRelease&) = delete;
  BatchLockRelease& operator=(const BatchLockRelease&) = delete;

private:
  bool m_released = false;
};

void sync(const char* why = __builtin_FUNCTION()) noexcept;
void note_frame() noexcept;
void flush_point() noexcept;
uint64_t take_sync_wait_nanos() noexcept;

} // namespace aurora::gx::worker
