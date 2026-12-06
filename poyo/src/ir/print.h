// Textual dump of a Function, for debugging and golden tests. The format is stable:
//
//   func entry=0x80001000
//   block0 pc=0x80001000 barrier-entry preds=[]
//     v0:i32 = LoadReg r3
//     v1:i32 = ConstI32 0x10
//     v2:i32 = Add v0, v1
//     StoreReg r3, v2
//     Exit 0x80001010
//   block1 pc=0x80001010 preds=[block0, block2]
//     v5:i32 = Phi [block0: v2, block2: v7]
//     Branch v9, block2, block3 !fused
//   code [0x80001000, 0x80001010)
//
// Values print as v<id>:<type> (i32 i64 f64 v128); immediates in hex, except shift amounts, CR bit numbers and block
// ids; flags as suffixes (!se for side effects on ops that do not always have them, !barrier, !fused).
#pragma once

#include "ir/ir.h"

#include <string>

namespace poyo::ir {

std::string Print(const Function& f);
std::string PrintInst(const Function& f, ValueId v);
const char* TypeName(Type t);

}  // namespace poyo::ir
