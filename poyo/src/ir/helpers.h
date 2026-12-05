// Runtime helpers that IR code calls with Op::CallHelper. Every helper has one C signature (HelperFn) so backends
// call them all the same way; the IR interpreter calls the same functions, so compiled code and the IR spec agree.
//
// CallHelper encoding: imm = HelperId | (helper immediate << 32); arguments in a, b, c (the leading ones, kNoValue
// for unused). Arguments and results are integers (I32 zero-extended, or I64); no helper takes or returns FP values.
// Keep the set small: anything rare goes through Op::Interp instead.
#pragma once

#include "ir/ir.h"
#include "mem/bus.h"
#include "poyo/state.h"

#include <cstdint>

namespace poyo::ir {

enum class HelperId : uint16_t {
    MfTbl,  // () -> I32: low word of the time base (bus.timebase)
    MfTbu,  // () -> I32: high word of the time base
    MfSpr,  // (imm = SPR number) -> I32: State::spr[n] (SPRs without a dedicated State field or side effects)
    MtSpr,  // (imm = SPR number, a: I32) -> none: State::spr[n] = a
    // mfspr / mftb of TBL (268) or TBU (269), exactly as the interpreter's mfspr: one time-base read written whole
    // into State::spr[268] / spr[269], then the requested half returned. (imm = 268 or 269) -> I32
    MfTb,
    Count
};

// imm = the helper immediate (CallHelper imm >> 32). The result is zero-extended I32 or I64 per the signature, 0 when
// the helper has none.
using HelperFn = uint64_t (*)(State& s, const Bus& bus, uint32_t imm, uint64_t a, uint64_t b, uint64_t c) noexcept;

struct HelperInfo {
    const char* name;
    HelperFn fn;
    Type result;          // Type::None when the helper returns nothing
    uint8_t numArgs;
    Type args[3];         // I32 or I64
    uint8_t instFlags;    // kFlagSideEffect / kFlagBarrier the builder puts on the CallHelper
};

const HelperInfo& GetHelperInfo(HelperId id);
inline HelperId HelperOf(const Inst& inst) { return static_cast<HelperId>(inst.imm & 0xFFFF); }
inline uint32_t HelperImm(const Inst& inst) { return static_cast<uint32_t>(inst.imm >> 32); }

}  // namespace poyo::ir
