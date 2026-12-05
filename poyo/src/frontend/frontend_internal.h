// Poyo frontend internals shared by region discovery (frontend.cpp) and instruction lowering (lower.cpp).
#pragma once

#include "frontend/frontend.h"
#include "ir/builder.h"
#include "isa/decode.h"

#include <cstdint>

namespace poyo::frontend::detail {

// How an instruction affects the region's control flow (from its word alone).
enum class Flow : uint8_t {
    Normal,        // falls through to pc + 4 (traps that may be taken, `bl pc+4` included)
    CondBranch,    // direct conditional branch, no link: target or pc + 4
    CondIndirect,  // conditional bclr / bcctr without link: leaves through LR / CTR or falls through
    Call,          // unconditional call (bl, bcl always, blrl, bctrl): continuation at pc + 4
    CondCall,      // conditional call: a call block or pc + 4
    Jump,          // unconditional direct branch without link
    End,           // never continues in the region: blr, bctr, sc, rfi, always-taken trap, invalid
};

struct FlowInfo {
    Flow kind = Flow::Normal;
    uint32_t target = 0;  // direct branches and direct calls
};

FlowInfo Classify(isa::Opcode op, uint32_t word, uint32_t pc, bool mapLowBranchesToMem1 = false) noexcept;

// A trap whose TO field makes it taken for every operand pair.
bool TrapAlways(uint32_t to) noexcept;

// True when the lowering of this instruction is an Op::Interp fallback (the single source of truth for
// LowersNatively and the lowering itself). Only meaningful for Flow::Normal instructions (and rfi).
bool NeedsInterp(isa::Opcode op, uint32_t word) noexcept;

// Lowers one Flow::Normal instruction into the builder's current block. A conditional trap ends the current block
// with a Branch and leaves the builder in a fresh (sealed) block holding the rest. Interp fallbacks are counted.
void LowerNormal(ir::Builder& b, uint32_t pc, uint32_t word, isa::Opcode op, RegionStats* stats);

// Emits the BO / BI condition of a bc / bclr / bcctr (the CTR decrement when BO asks for it and `ctr` allows it).
// Returns kNoValue when the branch is always taken; otherwise the condition, taken when it equals !invert.
struct Cond {
    ir::ValueId v = ir::kNoValue;
    bool invert = false;
};
Cond EmitBranchCond(ir::Builder& b, uint32_t word, bool ctr);

void CountInterp(RegionStats* stats, isa::Opcode op) noexcept;

}  // namespace poyo::frontend::detail
