// Poyo reference interpreter: helpers shared by its translation units (not part of the interpreter's API).
#pragma once

#include "interp/interp.h"
#include "isa/cr.h"
#include "isa/decode.h"

#include <cstdint>

namespace poyo::interp::detail {

POYO_FORCE_INLINE bool XerSo(const State& s) noexcept { return (s.xerSoOv & kXerSo) != 0; }

// XER[OV] = ov, and XER[SO] |= ov (Dolphin's PowerPCState::SetXER_OV).
POYO_FORCE_INLINE void SetOv(State& s, bool ov) noexcept {
    s.xerSoOv = static_cast<uint8_t>((s.xerSoOv & ~kXerOv) | (ov ? (kXerOv | kXerSo) : 0));
}

// CR0 from a result: the sign-extended result (Jit64's ComputeRC; XER[SO] is not copied, see isa/cr.h).
POYO_FORCE_INLINE void RecordCr0(State& s, uint32_t value) noexcept {
    s.cr[0] = isa::CrvCompare(static_cast<int32_t>(value), 0);
}

POYO_FORCE_INLINE void SetCrField(State& s, uint32_t field, uint32_t nibble) noexcept {
    s.cr[field & 7u] = isa::CrvFromNibble(nibble);
}

// Loads, stores, cache-line operations (interp_mem.cpp).
void ExecMemory(State& s, const Bus& bus, uint32_t word, isa::Opcode op) noexcept;
// Floating-point arithmetic, moves, compares and FPSCR instructions (interp_fp.cpp).
void ExecFloat(State& s, uint32_t word, isa::Opcode op) noexcept;

}  // namespace poyo::interp::detail
