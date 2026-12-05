// IR passes. Each one is optional, preserves the IR interpreter's results (tests run functions before and after on
// random states), keeps the Function verifiable, and returns whether it changed anything. Removed instructions stay
// in Function::insts but leave their blocks (ValueIds stay stable).
#pragma once

#include "ir/ir.h"

namespace poyo::ir {

// Drops instructions whose value is unused and that have no side effect (kFlagSideEffect / kFlagBarrier /
// terminators), phis included (dead phi cycles too).
bool EliminateDeadCode(Function& f);

// Constant folding (eval.h semantics, so folded == executed) and integer algebraic simplification: x+0, x-x, x*1,
// x*0, x&0, x&~0, x|0, x^x, shifts by constants -> immediate forms, Select on a constant, Trunc(ZExt(x)),
// Adde/CarryAdde/OvAdde with a zero carry -> the two-operand forms, CrWithSo(x, 0); commutative ops get a constant
// operand on the right; Branch on a constant -> Jump (the dropped edge leaves the target's preds and phis).
bool FoldConstants(Function& f);

// Removes blocks unreachable from block 0 and renumbers the rest (block 0 stays 0; order kept). Edges from removed
// blocks leave their successors' preds and phis.
bool RemoveUnreachableBlocks(Function& f);

// Trivial phis (all arguments the same value or the phi itself, single-predecessor blocks) are replaced by that
// value.
bool CleanupPhis(Function& f);

// Within a block, between barriers: a LoadReg of a register whose State value is known (an earlier StoreReg or LoadReg
// of it) becomes that value; a StoreReg of the value State already holds is dropped.
bool ForwardRegLoads(Function& f);

// Within a block: a StoreReg overwritten by a later StoreReg of the same register before anything can read State
// (LoadReg of it, a barrier, the block's end) is dropped. Stores before exits and barriers are kept.
bool EliminateDeadStores(Function& f);

// Clean values (analysis.h StateValues): State's copy of a register is often known to hold an SSA value already,
// typically a LoadReg of it or a phi merging such loads (a call continuation reloads every register it reads, so joins
// after calls merge different LoadRegs of the same register, and the Builder makes a phi for each one modified
// anywhere in the region). Using StateValues:
// - a StoreReg R, x where State already holds x is dropped (exits and barriers no longer store unchanged registers);
// - a phi w with SV(R, start of its block) == w for some R is replaced by a new LoadReg R at the block start, after
//   the phis: by the StateValues invariant it reads exactly w's value, and the phi's arguments no longer need to live
//   to the end of every predecessor.
// Returns whether it changed anything (dead phis and loads are left to EliminateDeadCode).
bool EliminateCleanValues(Function& f);

// Lane algebra (src/ir/lanes.cpp): bit-exact identities of the FPR lane ops (Ps0(InsertPs0(x, r)) = r,
// Ps0 / Ps1 of Dup / MakePair, InsertPs0 of InsertPs0 / Dup / MakePair, MakePair(Ps0 x, Ps1 x) = x, F64ToBits /
// BitsToF64 round trips) and CSE of identical lane ops in dominating blocks, so chains of double / single FP
// instructions pass F64 values instead of rebuilding the FPR pair after every instruction. Replaced values leave
// their blocks; values left unused are EliminateDeadCode's.
bool SimplifyLanes(Function& f);

// Fusion analyses: sets kFlagFusedCmp (ir.h) on each Branch whose condition is a single-use CrBit of a CmpS / CmpU,
// all in the Branch's block, and on that CrBit; sets kFlagFusedAddr on each I32 Add used only as the address of plain
// loads / stores. Clears stale markers first. Run it last: other passes keep but do not maintain the markers.
void FuseCompareBranches(Function& f);

// Lazy endian-neutral byte-swapping: finds Load32 / Load16 SSA components whose every use is endian-neutral
// (raw copies to Store32 / Store16, equality-only CmpS / CmpU with constants or peers, and bitwise ops / Select
// over constants or peers) and rewrites them to LoadRev* / StoreRev* with pre-swapped immediates.
bool OptimizeEndianNeutral(Function& f);

// Memory-range coalescing of store checks (ir.h StoreGuard / GStore*). Within a block, between instructions that end
// a store group (ir.h BreaksStoreGroup), plain stores whose addresses are one SSA root plus constants (through
// Add / Sub with a constant: `stwu` chains and `stmw` normalize to one root) are clustered: members sorted by offset,
// a new cluster when the next member starts 64 bytes or more past the cluster's bytes so far (so every 64-byte block
// of the range holds a member byte) or the range would exceed kMaxGuardSpan. Each cluster of at least `minMembers`
// stores gets one StoreGuard before its first store and its stores become GStores in place (same order, same values).
// Other stores (other roots, Dcbz, paired stores) may sit between members: they can invalidate code but never add a
// store-policy byte. Stores to constant addresses in the MMIO window are never grouped (their guard would always fail,
// and gather-pipe stores must stay plain stores: jit_abi.h). Run before FuseCompareBranches; the address Adds it frees
// are left to EliminateDeadCode.
bool CoalesceStores(Function& f, uint32_t minMembers = 3);

// Single-block host-pointer reuse for loads (ir.h LoadGuard / GLoad*): between barriers of a block (including across
// stores, since GLoad* stays in place), groups plain loads sharing one SSA base within kMaxLoadGuardSpan under one
// branchless LoadGuard host pointer (GuestMemory maps a 64 KiB read-only mirror of MEM1 at base + 1 GiB).
bool CoalesceLoads(Function& f, uint32_t minMembers = 2);

// 64-bit pairing of adjacent 32-bit grouped stores (ConstI32 + ConstI32 -> GStore64/GStoreRev64, and adjacent
// single-use GLoadRev32 + GLoadRev32 -> GLoadRev64 + GStoreRev64 raw copies).
bool PairMemoryOps(Function& f);

// Lowers float (type == 0) PsqLoadK / PsqStoreK into PsqUnpackF64/32 + Load64/32 and PsqPackF64/32 + Store64/32 so
// their memory accesses participate in ForwardGuestMemory, CoalesceStores, CoalesceLoads, and PairMemoryOps.
bool LowerFloatPsqK(Function& f);

// Intra-block guest-memory redundant load elimination (all roots, 32 MiB MEM1-mirror-safe non-aliasing) and
// store-to-load forwarding for provably-RAM constant addresses.
bool ForwardGuestMemory(Function& f);

// Validity checks (ir.h RegionValid): a RegionValid that nothing before it could have failed becomes the constant 1
// (FoldConstants and RemoveUnreachableBlocks then drop the check's exit). A forward must-analysis: the region is
// known valid at its entry, at call continuations (the backend checked the validity byte on return) and after a
// RegionValid; any instruction that may write guest memory or run arbitrary code (stores, Dcbz, Icbi, DcbFlush, paired
// stores, CallHelper, Interp, barriers) ends that knowledge. (Another thread's invalidation is noticed at the next
// check that remains, as a loop without calls notices it at its exit.) A poll (imm bit 0) is folded only when, in
// addition, a poll ran on every path since the last retreating edge of the RPO (so every cycle keeps one: a loop
// whose calls were inlined still sees a stop request once per iteration).
bool ElideValidityChecks(Function& f);

// Splits every edge from a block with two successors into a block with phis and several predecessors, by a new block
// holding only a Jump (pc of the target), so phi moves have a place of their own. Required before regalloc.h.
bool SplitCriticalEdges(Function& f);

// Rewrites every operand and phi argument through `map` (kNoValue = keep, with path compression) and drops replaced
// values from their blocks.
void ApplyValueMap(Function& f, std::vector<ValueId>& map);

// Core O(N) simplification loop (ElideValidityChecks, fixed-point fold/lanes/unreachable/phis/reg-loads/dead-stores/DCE,
// and clean-value elimination), without memory passes or compare-branch fusion.
void RunCorePasses(Function& f);

// The default pipeline: RunCorePasses, then memory passes (OptimizeEndianNeutral / ForwardGuestMemory / CoalesceStores /
// CoalesceLoads / PairMemoryOps), then FuseCompareBranches. Does not split critical edges.
void RunDefaultPasses(Function& f);

}  // namespace poyo::ir
