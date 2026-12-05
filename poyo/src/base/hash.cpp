#include "base/hash.h"

namespace poyo {

void Hasher::AddBytes(const void* data, size_t size) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    while (size >= 8) {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= uint64_t{p[i]} << (8 * i);  // little-endian on every host
        Add64(v);
        p += 8;
        size -= 8;
    }
    // The tail's length goes into the word, so "ab" and "ab\0" differ.
    uint64_t v = uint64_t{size} << 56;
    for (size_t i = 0; i < size; ++i) v |= uint64_t{p[i]} << (8 * i);
    Add64(v);
}

uint64_t Hasher::Finish() const noexcept {
    // Length first, then an avalanche: two folds with distinct constants spread every state bit over the result.
    const uint64_t h = Fold(state_ ^ kMul1, count_ ^ kSeedMix);
    return Fold(h ^ (h >> 29), kMul0) ^ h;
}

uint64_t Hash64(const void* data, size_t size, uint64_t seed) noexcept {
    Hasher h(seed);
    h.AddBytes(data, size);
    return h.Finish();
}

}  // namespace poyo
