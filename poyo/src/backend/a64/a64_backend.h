// Poyo AArch64 backend: register assignment and the test-facing factory. The machine contract is
// src/runtime/jit_abi.h; this header adds what is private to the AArch64 code generator.
//
// Registers (x = general, v = SIMD&FP):
//   pinned (jit_abi.h)   x25 TBL, x26 CODE, x27 CTX, x28 MEM
//   pinned (backend)     x23 POL = MEM + layout::kPolicyOffset, x24 DIRTY = MEM + layout::kDirtyOffset: the store
//                        fast path indexes both with a register offset (they are beyond any add/ldr immediate from
//                        MEM). Set by the trampoline; compiled code and stubs never change them.
//   never touched        x18 (platform), x29 (frame pointer: the trampoline's frame record stays valid)
//   frames               x30, sp (jit_abi.h "Frames"); x16 / x17 in the dispatch / call / return sequences
//   per-instruction      x12, x13, x14, x16, x17 (operands in spill / remat locations, results to spill, temps)
//   scratch              v27, v28, v29, v30 (FSel / PsSel read three spilled operands and write a fourth)
//   edge scratch         x15, v31 (regalloc.h LocKind::Scratch)
//   allocatable          x19-x22 (callee-saved: survive C calls), x0-x11; v0-v26 (all caller-saved for the
//                        allocator: AAPCS64 keeps only the low 64 bits of v8-v15)
//   NPC                  w0 at every dispatch (jit_abi.h)
#pragma once

#include "backend/backend.h"
#include "backend/a64/a64_emitter.h"

#include <cstdint>
#include <memory>

namespace poyo::a64 {

inline constexpr R kTbl = 25, kCode = 26, kCtx = 27, kMem = 28, kPol = 23, kDirty = 24;
inline constexpr R kNpc = 0;
inline constexpr R kIntScratch[] = {16, 17, 14, 13, 12};
inline constexpr uint32_t kNumIntScratch = sizeof(kIntScratch) / sizeof(kIntScratch[0]);
inline constexpr V kVecScratch[] = {28, 29, 30, 27};
inline constexpr uint32_t kNumVecScratch = sizeof(kVecScratch) / sizeof(kVecScratch[0]);
inline constexpr R kIntEdge = 15;
inline constexpr V kVecEdge = 31;

struct A64Options {
    // Op::Interp's callee (tests substitute a fake interpreter); default PoyoThunkInterp.
    uint32_t (*interp)(State* s, uint32_t pc, uint32_t word) noexcept = nullptr;
    // Emit every label branch in its long form (tests the far-branch path; also chosen automatically when a region
    // does not fit the short ranges).
    bool farBranches = false;
};

std::unique_ptr<backend::Backend> CreateA64Backend(const A64Options& options) noexcept;

}  // namespace poyo::a64
