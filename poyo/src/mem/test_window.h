// A plain reservation of the whole layout (src/mem/layout.h) for unit tests that need a Bus but not the real guest
// memory (no MEM1 aliasing, every page of every bank plain RAM, policy bytes all zero). Not for production use.
#pragma once

#include "mem/bus.h"

namespace poyo {

class TestWindow {
public:
    TestWindow();
    ~TestWindow();
    TestWindow(const TestWindow&) = delete;
    TestWindow& operator=(const TestWindow&) = delete;

    Bus& bus() noexcept { return bus_; }
    uint8_t* base() const noexcept { return bus_.base; }
    // Writes guest bytes directly (no dirty marks, no policy): test setup.
    void Poke32(uint32_t address, uint32_t value) noexcept;
    void PokeBytes(uint32_t address, const void* bytes, uint32_t size) noexcept;

private:
    void* reservation_ = nullptr;
    Bus bus_{};
};

}  // namespace poyo
