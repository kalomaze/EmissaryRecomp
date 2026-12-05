// Shared helpers for the IR tests: RNG / state utilities, register-file definitions, IR inspection helpers, a random
// well-formed Function generator (through the Builder) and drivers that run functions with fake Interp / callee
// semantics.
#pragma once

#include "harness.h"
#include "state_test_util.h"

#include "ir/builder.h"
#include "ir/ir.h"
#include "ir/ir_interp.h"
#include "ir/print.h"
#include "ir/regalloc.h"
#include "ir/verify.h"
#include "mem/test_window.h"
#include "poyo/state.h"

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace poyo_test_ir {

using Rng = poyo_test::Rng;
using poyo_test::SameState;

// Guest memory the generated functions use: [kMemBase, kMemBase + kMemSize).
inline constexpr uint32_t kMemBase = 0x80010000u;
inline constexpr uint32_t kMemSize = 0x1000u;

// Register files matching the host backends (spill area: jit_abi.h kSpillBytes).
inline constexpr uint32_t kSpillBytes = 1136;

inline uint64_t RegBits(std::initializer_list<uint8_t> ids) {
    uint64_t m = 0;
    for (uint8_t i : ids) m |= uint64_t{1} << i;
    return m;
}

inline void SetTiedIntOps(poyo::ir::TargetRegs& t) {
    using poyo::ir::Op;
    for (Op op : {Op::Add, Op::Sub, Op::And, Op::Or, Op::Xor, Op::Mul, Op::Nand, Op::Nor, Op::Eqv, Op::Shl, Op::Shr,
                  Op::Sar, Op::ShlI, Op::ShrI, Op::SarI, Op::RotlI, Op::Rotl, Op::Neg, Op::Not, Op::Extsb, Op::Extsh,
                  Op::Cntlz, Op::MulHS, Op::MulHU})
        t.tiedOps[static_cast<size_t>(op)] = true;
}

// x86-64 SysV-like: rsp, rbx (context), r15 (memory base), rax / rcx (scratch) pinned; xmm0 / xmm1 scratch.
inline poyo::ir::TargetRegs X64Regs() {
    poyo::ir::TargetRegs t;
    t.intRegs = {5, 12, 13, 14, 2, 6, 7, 8, 9, 10, 11};
    t.intCallerSaved = RegBits({0, 1, 2, 6, 7, 8, 9, 10, 11});
    for (uint8_t i = 2; i < 16; ++i) t.vecRegs.push_back(i);
    t.vecCallerSaved = 0xFFFF;
    t.spillBytes = kSpillBytes;
    SetTiedIntOps(t);
    return t;
}

// AArch64-like: x16 / x17 scratch, x18 platform, x25-x28 pinned, x29 / x30 / sp. v8-v15 keep only 64 bits across
// calls: caller-saved for V128 values.
inline poyo::ir::TargetRegs A64Regs() {
    poyo::ir::TargetRegs t;
    for (uint8_t i = 19; i <= 24; ++i) t.intRegs.push_back(i);
    for (uint8_t i = 0; i <= 15; ++i) t.intRegs.push_back(i);
    t.intCallerSaved = 0x3FFFF;
    for (uint8_t i = 0; i < 30; ++i) t.vecRegs.push_back(i);
    t.vecCallerSaved = 0xFFFFFFFFull;
    t.spillBytes = kSpillBytes;
    SetTiedIntOps(t);
    return t;
}

inline uint32_t CountOp(const poyo::ir::Function& f, poyo::ir::BlockId b, poyo::ir::Op op, int64_t imm = -1) {
    uint32_t n = 0;
    for (poyo::ir::ValueId v : f.blocks[b].insts)
        if (f.insts[v].op == op && (imm < 0 || f.insts[v].imm == static_cast<uint64_t>(imm))) ++n;
    return n;
}

inline uint32_t CountOp(const poyo::ir::Function& f, poyo::ir::Op op, int64_t imm = -1) {
    uint32_t n = 0;
    for (poyo::ir::BlockId b = 0; b < f.blocks.size(); ++b) n += CountOp(f, b, op, imm);
    return n;
}

inline uint32_t CountOpGuarded(const poyo::ir::Function& f, poyo::ir::Op op, bool guarded) {
    uint32_t n = 0;
    for (const poyo::ir::Block& b : f.blocks)
        for (poyo::ir::ValueId v : b.insts)
            n += (f.insts[v].op == op && ((f.insts[v].flags & poyo::ir::kFlagGuarded) != 0) == guarded);
    return n;
}

inline bool VerifyOk(const poyo::ir::Function& f, const char* what = nullptr) {
    std::string err;
    if (poyo::ir::Verify(f, &err)) return true;
    if (what)
        std::fprintf(stderr, "%s: verify: %s\n%s", what, err.c_str(), poyo::ir::Print(f).c_str());
    else
        std::fprintf(stderr, "verify: %s\n%s", err.c_str(), poyo::ir::Print(f).c_str());
    return false;
}

void RandomState(poyo::State& s, Rng& rng);
void RandomMemory(poyo::TestWindow& w, Rng& rng);
bool SameMemory(poyo::TestWindow& a, poyo::TestWindow& b, std::string* diff);

// A fake Op::Interp: a deterministic function of State and the word (changes r5, r6, cr1, ctr... so barrier flushing
// and reloading matter).
poyo::ir::ExitReason FakeInterp(poyo::State& s, const poyo::Bus& bus, uint32_t pc, uint32_t word) noexcept;
// A fake callee for Call / CallIndirect: a deterministic function of State and the target.
void FakeCallee(poyo::State& s, uint32_t target);

// Runs f from its entry; Interp uses FakeInterp, calls run FakeCallee and resume at the continuation.
poyo::ir::IrResult RunFake(const poyo::ir::Function& f, poyo::State& s, const poyo::Bus& bus,
                             const poyo::ir::IrInterpOptions* base = nullptr);

struct GenOptions {
    uint32_t maxDepth = 3;
    uint32_t maxOpsPerBlock = 10;
    bool calls = true;
    bool barriers = true;
    bool fp = true;
    bool memory = true;
    bool storeBursts = true;  // runs of stores around one base (what ir::CoalesceStores groups)
};
poyo::ir::Function RandomFunction(Rng& rng, const GenOptions& opt = {});

// Functions whose stores ir::CoalesceStores groups (already grouped, minMembers 2, verified): `shape` <
// kGroupedStoreShapes. Bases come from r3 (r4 for a second base) as given, so a test chooses aligned, unaligned,
// page-crossing, mirrored or wrapping addresses; values from r5..r8, cr1 and constants. Shapes: a word run, a stwu
// prologue chain, mixed sizes / unaligned offsets / reversed / constant values with a load in between, 64 words
// (4 dirty bytes), two interleaved bases, constant addresses across a page, 512 bytes (8 dirty bytes), 300 bytes
// (5 dirty bytes).
inline constexpr int kGroupedStoreShapes = 8;
poyo::ir::Function GroupedStoreFunction(int shape);

// One random-state differential run: original vs transformed, `runs` states. Returns false with a description.
bool SameBehaviour(const poyo::ir::Function& a, const poyo::ir::Function& b, uint64_t seed, int runs,
                   std::string* diff, const poyo::ir::IrInterpOptions* optionsB = nullptr);

}  // namespace poyo_test_ir
