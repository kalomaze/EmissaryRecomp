// Structural and SSA checks of a Function. Returns true when well formed; otherwise false with a readable message
// ("block3 v17 (Add): operand v9 does not dominate its use") in *error (optional).
//
// Checked: block 0 is the barrier-entry region entry without predecessors; every block ends with exactly one
// terminator and has no other; block ids in terminators are valid; predecessor lists equal the terminators' edges
// (as multisets); barrier-entry blocks other than 0 have exactly one predecessor, a Call / CallIndirect naming them as
// continuation, and every call continuation is barrier-entry; each value is placed in at most one block; phis only
// at block starts with one argument per predecessor and none in barrier-entry blocks; operand counts and types per
// op (helpers.h for CallHelper); result types per op; op-inherent flags present on the instruction; every use
// dominated by its definition (phi arguments: by the end of the predecessor); no value live into a call continuation
// (nothing crosses a Call); kFlagFusedCmp markers consistent with their definition. Unreachable blocks get the
// structural checks only.
#pragma once

#include "ir/ir.h"

#include <string>

namespace poyo::ir {

bool Verify(const Function& f, std::string* error = nullptr);

}  // namespace poyo::ir
