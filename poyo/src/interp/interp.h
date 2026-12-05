// Poyo reference interpreter: executes guest instructions one at a time on a State and a Bus. It is the executable
// specification (checked against Brawl Online's Dolphin by tools/dolphin_oracle) and the fallback compiled code uses
// for any instruction without native lowering (ir::Op::Interp). Speed is not a goal; exactness and clarity are.
#pragma once

#include "ir/ir.h"
#include "mem/bus.h"
#include "poyo/state.h"

#include <cstdint>

namespace poyo::interp {

// Executes the instruction `word` as if it sat at `pc`: updates the registers, guest memory and s.pc (pc + 4, or the
// branch target). Returns ExitReason::None, or why control must leave to the embedder (s.pc is then as documented for
// that reason in ir.h). The host floating-point environment must match s.fpscr (isa/fpenv.h); instructions that
// write FPSCR update the host environment themselves.
ir::ExitReason Execute(State& s, const Bus& bus, uint32_t pc, uint32_t word) noexcept;

// Fetches the word at s.pc from guest memory and executes it. A pc outside the fetchable range (guest_map.h
// IsFetchable: [0x80000000, 0xA0000000)) executes nothing and returns ExitReason::Invalid with s.pc unchanged.
ir::ExitReason Step(State& s, const Bus& bus) noexcept;

// Steps until s.pc == stopPc, an exit, or `maxInstructions` executed. Returns the exit reason (None when it stopped at
// stopPc or ran out); `executed` (optional) receives the count.
ir::ExitReason Run(State& s, const Bus& bus, uint32_t stopPc, uint64_t maxInstructions,
                   uint64_t* executed = nullptr) noexcept;

}  // namespace poyo::interp
