// Pure integer / CR / bit-move semantics of IR ops on raw operand bits. The IR interpreter and constant folding both
// call this, so a folded constant is what execution would have produced. I32 operands and results are the low 32
// bits (results are zero-extended), I64 and F64 use all 64.
#pragma once

#include "ir/ir.h"

#include <cstdint>

namespace poyo::ir {

// True for the ops EvalPure handles: integer arithmetic and logic, carries / overflows, CR ops, Select, ZExt, Trunc,
// BitsToF64, F64ToBits and the constants. No memory, FP arithmetic or State.
bool IsPureScalar(Op op);

// Result bits of `op` (IsPureScalar(op) must hold).
uint64_t EvalPure(Op op, uint64_t a, uint64_t b, uint64_t c, uint64_t imm);

}  // namespace poyo::ir
