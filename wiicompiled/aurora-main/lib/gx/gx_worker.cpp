#include "gx_worker.hpp"

#include "command_processor.hpp"
#include "fifo.hpp"
#include "gx.hpp"
#include "../gfx/common.hpp"
#include "../internal.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#endif

namespace aurora::gx::fifo {
// GXDispList.cpp: decode a display list's bytes, resuming after a staging split, as GXCallDisplayList does.
void process_display_list_bytes(const uint8_t* data, uint32_t nbytes, bool bigEndian);
} // namespace aurora::gx::fifo

namespace aurora::gx::worker {
namespace {
enum class Kind : uint8_t {
  Fifo,
  GuestFifo,
  DisplayList,
  RawDraw,
  Call,
  Bp,
  SourceVtxDesc,
};
struct Item {
  Kind kind;
  bool bigEndian;
  uint8_t prim;     // RawDraw
  uint8_t fmt;      // RawDraw
  uint16_t vtxCount; // RawDraw
  uint32_t offset;  // Call: index into Batch::calls; Bp: register word; SourceVtxDesc: attr << 8 | type
  uint32_t size;
};
} // namespace

// One hand-off: raw FIFO chunks, display lists, and ordered calls decoded in submission order.
struct Batch {
  std::vector<uint8_t> bytes;
  std::vector<Item> items;
  std::vector<std::function<void()>> calls;
  void clear() noexcept {
    bytes.clear();
    items.clear();
    calls.clear();
  }
};

namespace detail {
bool g_enabled = false;
AURORA_TLS_CONSTINIT thread_local bool t_onGx = false;
} // namespace detail

namespace {

using detail::g_enabled;
using detail::t_onGx;
std::thread g_thread;

constexpr uint64_t kRingSize = 256;
constexpr uint64_t kFreeSize = 16;
std::array<Batch*, kRingSize> g_ring{};
std::array<Batch*, kFreeSize> g_freeRing{};

struct alignas(64) ProducerShared {
  std::atomic<uint64_t> ringHead{0};
  std::atomic<uint64_t> freeTail{0};
  std::atomic<uint32_t> wake{0};
  std::atomic<uint32_t> syncWaiting{0};
};
struct alignas(64) GxShared {
  std::atomic<uint64_t> ringTail{0};
  std::atomic<uint64_t> freeHead{0};
};
struct alignas(64) GxParkState {
  std::atomic<uint32_t> parked{0};
  std::atomic<bool> idle{true};
};
ProducerShared g_producer;
GxShared g_gx;
GxParkState g_park;
uint64_t g_seenTail = 0;
uint64_t g_seenFreeHead = 0;
std::atomic<bool> g_stop{false};
std::mutex g_doneMutex;
std::condition_variable g_doneCv;
std::atomic<uint64_t> g_syncWaitNanos{0};
std::atomic<uint64_t> g_sealWaitNanos{0};
std::atomic<uint64_t> g_busyNanos{0};
thread_local std::unique_ptr<Batch> g_open;

// Raw hardware guest FIFO frames are ~25 KB; flush at 8 KiB while busy and 2 KiB when idle to keep aurora-gx fed.
constexpr size_t kFlushBytes = 8 * 1024;
constexpr size_t kEarlyFlushBytes = 2 * 1024;

std::unique_ptr<Batch> new_batch() {
  auto batch = std::make_unique<Batch>();
  batch->bytes.reserve(64 * 1024);
  batch->items.reserve(256);
  return batch;
}

const bool g_oldSync = [] {
  const char* v = std::getenv("AURORA_GX_OLD_SYNC");
  return v != nullptr && v[0] == '1';
}();
const bool g_flushHandoff = !g_oldSync && [] {
  const char* v = std::getenv("AURORA_GXFLUSH_HANDOFF");
  return v == nullptr || v[0] != '0';
}();
uint64_t g_inlineSyncs = 0;

std::unique_ptr<Batch> take_free() {
  const uint64_t tail = g_producer.freeTail.load(std::memory_order_relaxed);
  if (tail == g_seenFreeHead)
    g_seenFreeHead = g_gx.freeHead.load(std::memory_order_acquire);
  if (tail != g_seenFreeHead) {
    Batch* batch = g_freeRing[tail % kFreeSize];
    g_producer.freeTail.store(tail + 1, std::memory_order_release);
    return std::unique_ptr<Batch>(batch);
  }
  return new_batch();
}

void return_spent(Batch* batch) {
  const uint64_t head = g_gx.freeHead.load(std::memory_order_relaxed);
  if (head - g_producer.freeTail.load(std::memory_order_acquire) < kFreeSize) {
    g_freeRing[head % kFreeSize] = batch;
    g_gx.freeHead.store(head + 1, std::memory_order_release);
  } else {
    delete batch;
  }
}

constexpr uint64_t kAllSubmitted = UINT64_MAX;
void wait_for_completed(uint64_t target, uint64_t* waitNanos) {
  const auto reached = [target] {
    const uint64_t want = target == kAllSubmitted ? g_producer.ringHead.load(std::memory_order_relaxed) : target;
    return g_gx.ringTail.load(std::memory_order_seq_cst) >= want;
  };
  if (reached())
    return;
  std::unique_lock lock(g_doneMutex);
  g_producer.syncWaiting.store(1, std::memory_order_seq_cst);
  while (!reached()) {
    const auto waitStart = std::chrono::steady_clock::now();
    const bool done = g_doneCv.wait_for(lock, std::chrono::milliseconds(1), reached);
    const auto waited = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - waitStart).count());
    g_syncWaitNanos.fetch_add(waited, std::memory_order_relaxed);
    if (waitNanos != nullptr)
      *waitNanos += waited;
    if (!done) {
      g_producer.syncWaiting.store(0, std::memory_order_relaxed);
      lock.unlock();
      aurora::run_frame_worker_wait_callback();
      lock.lock();
      g_producer.syncWaiting.store(1, std::memory_order_seq_cst);
    }
  }
  g_producer.syncWaiting.store(0, std::memory_order_relaxed);
}

void decode_fifo(const uint8_t* data, uint32_t size) {
  uint32_t consumed = 0;
  bool retried = false;
  while (consumed < size) {
    const auto count = fifo::process(data + consumed, size - consumed, true);
    if (count == 0 && retried)
      throw gfx::StagingCapacityError("FIFO draw does not fit after capacity submission");
    consumed += count;
    if (consumed == size)
      break;
    gfx::split_staging_batch();
    retried = true;
  }
}

thread_local std::unique_lock<std::recursive_mutex>* t_batchLock = nullptr;

void run_batch(Batch& batch) {
  std::unique_lock batchLock(aurora::renderer_gpu_mutex(), std::defer_lock);
  t_batchLock = &batchLock;
  struct ClearBatchLock {
    ~ClearBatchLock() { t_batchLock = nullptr; }
  } clearBatchLock;

  for (const Item& item : batch.items) {
    if (!aurora::frame_worker_sealed()) {
      if (batchLock.owns_lock())
        batchLock.unlock();
      g_sealWaitNanos.fetch_add(aurora::wait_for_frame_worker_sealed().count(), std::memory_order_relaxed);
    }
    if (!batchLock.owns_lock())
      batchLock.lock();
    const uint8_t* data = batch.bytes.data() + item.offset;
    try {
      if (item.kind == Kind::Call) {
        batch.calls[item.offset]();
      } else if (item.kind == Kind::Bp) {
        fifo::apply_bp_word(item.offset);
      } else if (item.kind == Kind::SourceVtxDesc) {
        g_gxState.sourceVtxDesc[item.offset >> 8] = static_cast<GXAttrType>(item.offset & 0xFFu);
      } else if (item.kind == Kind::Fifo) {
        decode_fifo(data, item.size);
      } else if (item.kind == Kind::GuestFifo) {
        fifo::process_stream(data, item.size);
      } else if (item.kind == Kind::DisplayList) {
        fifo::process_display_list_bytes(data, item.size, item.bigEndian);
      } else {
        fifo::submit_raw_draw_decoded(static_cast<GXPrimitive>(item.prim), static_cast<GXVtxFmt>(item.fmt), data,
                                      item.vtxCount, item.size);
      }
    } catch (const std::exception& e) {
      static int logged = 0;
      if (logged++ < 20)
        std::fprintf(stderr, "[aurora] [gxthread] decode failed: %s\n", e.what());
    }
  }
}

void thread_main() {
  t_onGx = true;
#if defined(__linux__)
  pthread_setname_np(pthread_self(), "aurora-gx");
#endif
  for (;;) {
    const uint64_t tail = g_gx.ringTail.load(std::memory_order_relaxed);
    if (tail == g_producer.ringHead.load(std::memory_order_acquire)) {
      if (g_stop.load(std::memory_order_acquire))
        return;
      g_park.idle.store(true, std::memory_order_release);
      const uint32_t wake = g_producer.wake.load(std::memory_order_seq_cst);
      g_park.parked.store(1, std::memory_order_seq_cst);
      if (tail == g_producer.ringHead.load(std::memory_order_seq_cst) && !g_stop.load(std::memory_order_seq_cst))
        g_producer.wake.wait(wake, std::memory_order_seq_cst);
      g_park.parked.store(0, std::memory_order_relaxed);
      continue;
    }
    if (g_park.idle.load(std::memory_order_relaxed))
      g_park.idle.store(false, std::memory_order_release);
    Batch* batch = g_ring[tail % kRingSize];
    const auto busyStart = std::chrono::steady_clock::now();
    run_batch(*batch);
    g_busyNanos.fetch_add(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - busyStart).count(),
        std::memory_order_relaxed);
    batch->clear();
    return_spent(batch);
    g_gx.ringTail.store(tail + 1, std::memory_order_seq_cst);
    if (g_producer.syncWaiting.load(std::memory_order_seq_cst) != 0) {
      { std::lock_guard lock(g_doneMutex); }
      g_doneCv.notify_all();
    }
  }
}

Batch& open_batch() {
  if (!g_open)
    g_open = take_free();
  return *g_open;
}

void flush_if_full(const Batch& batch) {
  const size_t work = batch.bytes.size();
  if (work >= kFlushBytes || (work >= kEarlyFlushBytes && g_park.idle.load(std::memory_order_acquire))) {
    flush();
  }
}

void append(Kind kind, const uint8_t* data, uint32_t size, bool bigEndian, uint8_t prim = 0, uint8_t fmt = 0,
            uint16_t vtxCount = 0) {
  if (size == 0)
    return;
  Batch& batch = open_batch();
  const auto offset = static_cast<uint32_t>(batch.bytes.size());
  batch.bytes.insert(batch.bytes.end(), data, data + size);
  Item* last = batch.items.empty() ? nullptr : &batch.items.back();
  if ((kind == Kind::Fifo || kind == Kind::GuestFifo) && last != nullptr && last->kind == kind &&
      last->offset + last->size == offset) {
    last->size += size;
  } else {
    batch.items.push_back({kind, bigEndian, prim, fmt, vtxCount, offset, size});
  }
  flush_if_full(batch);
}

uint64_t g_syncs = 0, g_flushes = 0, g_bytes = 0, g_frames = 0;
struct SyncReason {
  const char* why;
  uint64_t count;
  uint64_t waitNanos;
};
std::array<SyncReason, 32> g_syncReasons{};

SyncReason* note_sync_reason(const char* why) {
  for (auto& reason : g_syncReasons) {
    if (reason.why == why || reason.why == nullptr) {
      reason.why = why;
      ++reason.count;
      return &reason;
    }
  }
  return nullptr;
}
} // namespace

bool enabled() noexcept { return g_enabled; }
bool on_gx_thread() noexcept { return t_onGx; }
bool holds_batch_lock() noexcept { return t_batchLock != nullptr && t_batchLock->owns_lock(); }

BatchLockRelease::BatchLockRelease() noexcept {
  if (t_batchLock != nullptr && t_batchLock->owns_lock()) {
    t_batchLock->unlock();
    m_released = true;
  }
}
BatchLockRelease::~BatchLockRelease() {
  if (m_released)
    t_batchLock->lock();
}

void start() {
  if (g_enabled)
    return;
  const char* env = std::getenv("AURORA_GX_THREAD");
  if (env != nullptr && std::strcmp(env, "0") == 0)
    return;
  g_thread = std::thread(thread_main);
  g_enabled = true;
  std::fprintf(stderr, "[aurora] [gxthread] GX decoding runs on its own thread\n");
}

void stop() noexcept {
  if (!g_enabled)
    return;
  sync();
  g_stop.store(true, std::memory_order_seq_cst);
  g_producer.wake.fetch_add(1, std::memory_order_seq_cst);
  g_producer.wake.notify_one();
  if (g_thread.joinable())
    g_thread.join();
  g_enabled = false;
}

void submit_fifo(const uint8_t* data, uint32_t size) { append(Kind::Fifo, data, size, true); }

void submit_guest_fifo(const uint8_t* data, uint32_t size) { append(Kind::GuestFifo, data, size, true); }

void submit_display_list(const uint8_t* data, uint32_t size, bool bigEndian) {
  append(Kind::DisplayList, data, size, bigEndian);
}

void submit_raw_draw(uint8_t prim, uint8_t fmt, const uint8_t* vertices, uint16_t vtxCount, uint32_t vertexBytes) {
  append(Kind::RawDraw, vertices, vertexBytes, true, prim, fmt, vtxCount);
}

void submit_call(std::function<void()> fn) {
  fifo::drain();
  Batch& batch = open_batch();
  batch.items.push_back({Kind::Call, false, 0, 0, 0, static_cast<uint32_t>(batch.calls.size()), 0});
  batch.calls.push_back(std::move(fn));
}

void submit_bp(uint32_t word) {
  Batch& batch = open_batch();
  batch.items.push_back({Kind::Bp, false, 0, 0, 0, word, 0});
}

void submit_source_vtx_desc(uint8_t attr, uint8_t type) {
  Batch& batch = open_batch();
  batch.items.push_back({Kind::SourceVtxDesc, false, 0, 0, 0, static_cast<uint32_t>(attr) << 8 | type, 0});
}

void flush() noexcept {
  if (!g_open || g_open->items.empty())
    return;
  g_bytes += g_open->bytes.size();
  ++g_flushes;
  const uint64_t head = g_producer.ringHead.load(std::memory_order_relaxed);
  if (head - g_seenTail >= kRingSize) UNLIKELY {
    g_seenTail = g_gx.ringTail.load(std::memory_order_acquire);
    if (head - g_seenTail >= kRingSize) {
      wait_for_completed(head - kRingSize + 1, nullptr);
      g_seenTail = g_gx.ringTail.load(std::memory_order_acquire);
    }
  }
  g_ring[head % kRingSize] = g_open.release();
  g_producer.ringHead.store(head + 1, std::memory_order_seq_cst);
  if (g_park.parked.load(std::memory_order_seq_cst) != 0) {
    g_producer.wake.fetch_add(1, std::memory_order_seq_cst);
    g_producer.wake.notify_one();
  }
  static const bool syncEvery = [] {
    const char* v = std::getenv("AURORA_GX_SYNC_EVERY");
    return v != nullptr && v[0] == '1';
  }();
  static thread_local bool t_inSyncEvery = false;
  if (syncEvery && !t_inSyncEvery) {
    t_inSyncEvery = true;
    sync("sync_every");
    t_inSyncEvery = false;
  }
}

constexpr size_t kInlineSyncBytes = 8 * 1024;
static bool sync_inline() noexcept {
  if (g_oldSync || !g_open || g_open->items.empty() || g_open->bytes.size() > kInlineSyncBytes)
    return false;
  if (g_gx.ringTail.load(std::memory_order_acquire) != g_producer.ringHead.load(std::memory_order_relaxed))
    return false;
  t_onGx = true;
  run_batch(*g_open);
  t_onGx = false;
  g_open->clear();
  ++g_inlineSyncs;
  return true;
}

void sync(const char* why) noexcept {
  if (!producer())
    return;
  ++g_syncs;
  SyncReason* reason = note_sync_reason(why);
  if (sync_inline())
    return;
  flush();
  wait_for_completed(kAllSubmitted, reason != nullptr ? &reason->waitNanos : nullptr);
}

void flush_point() noexcept {
  if (!g_flushHandoff || !producer())
    return;
  fifo::drain();
  flush();
}

uint64_t take_sync_wait_nanos() noexcept { return g_syncWaitNanos.exchange(0, std::memory_order_relaxed); }

void note_frame() noexcept {
  if (!g_enabled || ++g_frames % 600 != 0)
    return;
  std::string reasons;
  for (auto& reason : g_syncReasons) {
    if (reason.why != nullptr && reason.count != 0) {
      char part[128];
      std::snprintf(part, sizeof(part), " %s %.1f (%.3f ms)", reason.why, reason.count / 600.0,
                    reason.waitNanos / 600.0 / 1e6);
      reasons += part;
    }
    reason.count = 0;
    reason.waitNanos = 0;
  }
  std::fprintf(stderr,
               "[aurora] [gxthread] per frame: %.1f syncs (%.1f decoded in place), %.1f hand-offs, %.1f KB; "
               "GX thread busy %.3f ms, waiting for seal %.3f ms; syncs by caller (wait):%s\n",
               g_syncs / 600.0, g_inlineSyncs / 600.0, g_flushes / 600.0, g_bytes / 600.0 / 1024.0,
               g_busyNanos.exchange(0) / 600.0 / 1e6, g_sealWaitNanos.exchange(0) / 600.0 / 1e6, reasons.c_str());
  g_syncs = g_flushes = g_bytes = g_inlineSyncs = 0;
}

} // namespace aurora::gx::worker

extern "C" void aurora_submit_guest_fifo(const uint8_t* data, uint32_t size) {
  if (data == nullptr || size == 0) {
    return;
  }
  if (aurora::gx::fifo::get_buffer_size() != 0) {
    aurora::gx::fifo::drain();
  }
  if (aurora::gx::worker::producer()) {
    aurora::gx::worker::submit_guest_fifo(data, size);
    return;
  }
  const auto waited = aurora::wait_for_frame_worker_sealed();
  (void)waited;
  aurora::gx::fifo::process_stream(data, size);
}

extern "C" void aurora_flush_guest_fifo() {
  aurora::gx::worker::flush_point();
}
