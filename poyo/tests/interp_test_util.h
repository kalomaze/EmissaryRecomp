// Helpers for the reference interpreter tests: a CPU (State + TestWindow), instruction encoders built on
// isa::Encode, and assembling small programs into guest memory.
#pragma once

#include "harness.h"
#include "ppc_enc.h"

#include "interp/interp.h"
#include "isa/cr.h"
#include "mem/test_window.h"
#include "poyo/state.h"

#include <initializer_list>

namespace interp_test {

using namespace poyo_test::ppc;
using poyo::ir::ExitReason;

inline constexpr uint32_t kPc = 0x80001000u;

struct Cpu {
    poyo::TestWindow win;
    poyo::State s{};

    poyo::Bus& bus() { return win.bus(); }
    ExitReason Exec(uint32_t word, uint32_t pc = kPc) { return poyo::interp::Execute(s, win.bus(), pc, word); }
    // Writes a program at `at` (big-endian words) and points the pc at it.
    void Load(uint32_t at, std::initializer_list<uint32_t> words) {
        uint32_t a = at;
        for (uint32_t w : words) {
            win.Poke32(a, w);
            a += 4;
        }
        s.pc = at;
    }
    uint32_t Read32(uint32_t a) { return poyo::BusRead32(win.bus(), a); }
    uint8_t Read8(uint32_t a) { return poyo::BusRead8(win.bus(), a); }
    void Write32(uint32_t a, uint32_t v) { win.Poke32(a, v); }
    uint32_t Cr(uint32_t field) const { return poyo::isa::CrvNibble(s.cr[field]); }
    void SetCr(uint32_t field, uint32_t nibble) { s.cr[field] = poyo::isa::CrvFromNibble(nibble); }
    uint32_t PackedCr() const { return poyo::isa::CrvPack(s.cr); }
};

}  // namespace interp_test
