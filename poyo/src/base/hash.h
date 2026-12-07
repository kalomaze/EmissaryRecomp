// Poyo base: a small, fast, deterministic 64-bit hash for content keys (region content hashes, disk-cache keys).
//
// Construction (wyhash-style "multiply-fold"): the state absorbs 64-bit words one at a time with
//   state = Fold(state ^ word, kMul0)          Fold(a, b) = low64(a * b) ^ high64(a * b)  (64x64 -> 128 product)
// and Finish() folds in the number of words and a final avalanche, so sequences of different lengths differ and
// every input bit reaches every output bit. It is not cryptographic; it is a key for caches that also compare the
// words they decoded when it matters. The result is the same on every host (pure integer arithmetic, explicit
// little-endian reads for byte input), so on-disk keys are portable.
#pragma once

#include <cstddef>
#include <cstdint>

namespace poyo {

class Hasher {
public:
    explicit Hasher(uint64_t seed = 0) noexcept : state_(seed ^ kSeedMix) {}
    void Add64(uint64_t v) noexcept {
        state_ = Fold(state_ ^ v, kMul0);
        ++count_;
    }
    void Add32(uint32_t v) noexcept { Add64(uint64_t{v}); }
    // Bytes in groups of 8 (little-endian), the tail zero-padded and tagged with its length.
    void AddBytes(const void* data, size_t size) noexcept;
    uint64_t Finish() const noexcept;

    static uint64_t Fold(uint64_t a, uint64_t b) noexcept {
        const unsigned __int128 p = static_cast<unsigned __int128>(a) * b;
        return static_cast<uint64_t>(p) ^ static_cast<uint64_t>(p >> 64);
    }

private:
    static constexpr uint64_t kSeedMix = 0xA0761D6478BD642Full;
    static constexpr uint64_t kMul0 = 0xE7037ED1A0B428DBull;
    static constexpr uint64_t kMul1 = 0x8EBC6AF09C88C6E3ull;
    uint64_t state_;
    uint64_t count_ = 0;
};

// One-shot hash of a byte range.
uint64_t Hash64(const void* data, size_t size, uint64_t seed = 0) noexcept;

}  // namespace poyo
