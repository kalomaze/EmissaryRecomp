// Poyo runtime: a small open-addressing hash map from u32 keys to u32 values (linear probing, tombstones, power-of
// two capacity). Keys 0xFFFFFFFF and 0xFFFFFFFE are reserved (canonical guest pcs never reach them). Not thread-safe:
// the runtime guards it with its mutex.
#pragma once

#include <cstdint>
#include <vector>

namespace poyo::rt {

class FlatMap {
public:
    static constexpr uint32_t kNone = 0xFFFFFFFFu;

    uint32_t Find(uint32_t key) const noexcept {
        if (slots_.empty()) return kNone;
        const uint32_t mask = static_cast<uint32_t>(slots_.size() - 1);
        for (uint32_t i = Hash(key) & mask;; i = (i + 1) & mask) {
            const Slot& s = slots_[i];
            if (s.key == key) return s.value;
            if (s.key == kEmpty) return kNone;
        }
    }

    void Set(uint32_t key, uint32_t value) noexcept {
        if ((used_ + 1) * 4 >= slots_.size() * 3) Grow();
        const uint32_t mask = static_cast<uint32_t>(slots_.size() - 1);
        uint32_t tomb = kNone;
        for (uint32_t i = Hash(key) & mask;; i = (i + 1) & mask) {
            Slot& s = slots_[i];
            if (s.key == key) {
                s.value = value;
                return;
            }
            if (s.key == kTomb && tomb == kNone) tomb = i;
            if (s.key == kEmpty) {
                if (tomb != kNone) {
                    slots_[tomb] = {key, value};
                } else {
                    s = {key, value};
                    ++used_;
                }
                ++size_;
                return;
            }
        }
    }

    bool Erase(uint32_t key) noexcept {
        if (slots_.empty()) return false;
        const uint32_t mask = static_cast<uint32_t>(slots_.size() - 1);
        for (uint32_t i = Hash(key) & mask;; i = (i + 1) & mask) {
            Slot& s = slots_[i];
            if (s.key == key) {
                s.key = kTomb;
                --size_;
                return true;
            }
            if (s.key == kEmpty) return false;
        }
    }

    void Clear() noexcept {
        slots_.assign(slots_.size(), Slot{});
        used_ = size_ = 0;
    }
    uint32_t size() const noexcept { return size_; }

    // f(key, value) for every entry.
    template <typename F>
    void ForEach(F&& f) const {
        for (const Slot& s : slots_)
            if (s.key != kEmpty && s.key != kTomb) f(s.key, s.value);
    }

private:
    static constexpr uint32_t kEmpty = 0xFFFFFFFFu;
    static constexpr uint32_t kTomb = 0xFFFFFFFEu;
    struct Slot {
        uint32_t key = kEmpty;
        uint32_t value = 0;
    };
    static uint32_t Hash(uint32_t k) noexcept {
        k ^= k >> 16;
        k *= 0x7FEB352Du;
        k ^= k >> 15;
        k *= 0x846CA68Bu;
        k ^= k >> 16;
        return k;
    }
    void Grow() noexcept {
        std::vector<Slot> old;
        old.swap(slots_);
        slots_.assign(old.empty() ? 64 : (size_ * 4 >= old.size() ? old.size() * 2 : old.size()), Slot{});
        used_ = size_ = 0;
        for (const Slot& s : old)
            if (s.key != kEmpty && s.key != kTomb) Set(s.key, s.value);
    }

    std::vector<Slot> slots_;
    uint32_t used_ = 0;  // live + tombstones
    uint32_t size_ = 0;  // live
};

}  // namespace poyo::rt
