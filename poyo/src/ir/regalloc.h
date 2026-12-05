// Register allocation: linear scan over SSA values (Poletto & Sarkar style: one location per value for its whole
// lifetime, no splitting), parameterized by the host's register file. A value that gets no register lives in its guest
// register's State field when that is safe (StateRemat, "State homes"), else in a spill slot.
//
// Input: a verified Function, optionally with fusion markers (FuseCompareBranches). Critical edges need no splitting:
// phi moves belong to an edge and run only when that edge is taken (see "Edge moves").
//
// Output, per value, one Location:
//   Int / Vec   a host register id (the backend's own numbering, from TargetRegs). Class by type: I32 and I64 -> Int,
//               F64 and V128 -> Vec.
//   Spill       `slot` = byte offset into the spill area (the backend maps it to State::scratch plus its own base).
//               8 bytes for I32 / I64 / F64 (an I32 occupies the low 4 bytes; the value is written whole, so the
//               backend may use a 4- or 8-byte access consistently), 16 bytes, 16-aligned, for V128.
//   Remat       a constant (ConstI32 / ConstI64 / ConstF64) with no register: emit nothing at its definition and
//               materialize it at each use (an immediate, or into a scratch register). Constants always get Remat.
//   StateRemat  the value lives in State's own field of guest register `slot` (an ir::Reg of the value's type, never
//               one of the 1-byte XER registers), its "State home": read the field (RegStateOffset / RegStateSize, the
//               same width as a spill slot of the type) at each use, as a memory operand where the instruction allows.
//               Two kinds:
//               - a LoadReg of register `slot` whose value the field still holds at every use: emit nothing at the
//                 LoadReg. Chosen when no StoreReg of the register and no barrier can execute between the LoadReg and
//                 any use (analysis.h StateValues), so spilling it costs nothing.
//               - any other value (a computed value, a phi): it is spilled to its register's field instead of a spill
//                 slot (never a GQR's: a GQR StoreReg also runs the runtime's GQR table check, jit_abi.h). The instruction is emitted and writes its result there (as for Spill); a phi's edge moves
//                 write it there. Chosen for values that get no host register when the field is dead from the value's
//                 definition to the next StoreReg of the register (nothing reads it as the program's State: no LoadReg,
//                 barrier or region exit), nothing else writes it while the value is live, and the value is usually
//                 the one that StoreReg stores, which then needs no code. It needs no spill slot, so the guest register
//                 file itself is spill space: regions whose live values exceed the spill area allocate anyway.
//   None        the value needs no code: unused and free of side effects (dead, or a CrBit fused into its Branch).
//               An instruction with a side effect and an unused result is still emitted; its result is discarded.
//
// Backend contract:
// - Emit the reachable blocks in `order`. Skip Phi instructions (edge moves implement them) and instructions whose
//   result is None or Remat, or a LoadReg whose result is StateRemat, and which have no side effect (kFlagSideEffect /
//   kFlagBarrier / terminator).
// - Operands in Spill, Remat or StateRemat locations are loaded into backend scratch registers at the use (or used as
//   memory / immediate operands); a result whose location is Spill or StateRemat is computed into a scratch register
//   and stored (to the slot, or to the register's State field). An instruction has at most 3 value operands, so 3
//   scratch registers per class are always enough (fewer with memory / immediate operands). Scratch registers are
//   whatever the backend left out of TargetRegs.
// - A StoreReg of register R whose value is StateRemat in R needs no code (the checker proved the field holds it).
// - Compiled code must not read guest register fields of State (ir::Reg) except through LoadReg, barriers and region
//   exits, and must not write them except through StoreReg, barriers and the allocation's own StateRemat writes:
//   between a StateRemat write and the StoreReg that ends it the field holds an allocation temporary, not the
//   program's register (helpers.h: non-barrier helpers touch only SPRs that are not ir::Reg).
// - A result never shares a register with any operand of the same instruction (the allocator never assigns the
//   result's register to a value read by that instruction), so the backend may write the result before reading the
//   last operand. Except for TargetRegs::tiedOps: there the result may share operand `a`'s register (when `a` dies
//   there; another operand may be the same value as `a`, so in the same register).
// - Instructions for which TargetRegs::IsCall() holds (default: CallHelper, Interp) clobber the caller-saved
//   registers: no value lives in a caller-saved register across one. Other instructions the backend implements with a
//   call (FP helpers, store slow paths) must save what they clobber: `liveAcross[v]` lists the registers holding values
//   live across instruction v (not v's operands that die at v, not v's result).
// - Edge moves: for an edge (block `from`, successor index `succ` as Successors() orders them) the moves in
//   `moves[first .. first + count)` run in order when control takes that edge, after the terminator has read its
//   operands. For a Jump, emit them before the jump; for a Branch, on the taken side's path (a stub per edge with moves).
//   No call edge ever has moves. A move's source or destination may be StateRemat (State's field of that register).
//   A Move between two memory locations needs a backend temporary; a move from or to
//   LocKind::Scratch means the backend's dedicated edge-scratch register of the move's class (used only to break
//   cycles; it is never live outside one edge's move sequence, and never needed by a memory-to-memory move's
//   temporary, which must be a different register).
// - Fused addresses (ir.h kFlagFusedAddr): the Add has location None; its two operands are live (in their locations)
//   at every load / store using it, which computes the address itself.
// - Fused compares (ir.h kFlagFusedCmp): the CrBit has location None; the CmpS/CmpU's operands are guaranteed live
//   (in their locations) at the Branch, so the backend can compare them there. The CmpS/CmpU itself is None unless it
//   has other uses.
#pragma once

#include "ir/ir.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace poyo::ir {

enum class RegClass : uint8_t { Int, Vec };
RegClass ClassOf(Type t);

// The host register file as the allocator sees it. Notes for the backends:
// - AArch64: v8-v15 keep only their low 64 bits across calls, so list them as caller-saved (V128 values would lose
//   ps1); x19-x28 are fully callee-saved. Win64: xmm6-xmm15 are callee-saved (whole 128 bits), SysV: none.
// - Callee-saved registers the allocation uses (Allocation::used) are the backend's to save in its prologue.
// - spillBytes: the part of State::scratch the backend gives to spill slots. Large regions with many simultaneously
//   live values that have no State home could exceed it; Allocate then fails and the frontend should compile a smaller
//   region (none of main.dol's regions does since State homes).
struct TargetRegs {
    // Allocatable registers in preference order (ids < 64, the backend's numbering). Everything pinned by the runtime
    // (context, memory base, stack pointer) and the backend's scratch registers must be left out.
    std::vector<uint8_t> intRegs;
    std::vector<uint8_t> vecRegs;
    uint64_t intCallerSaved = 0;  // bit per id: clobbered by calls
    uint64_t vecCallerSaved = 0;
    uint32_t spillBytes = 256;    // capacity of the spill area; allocation fails beyond it
    // Ops that clobber the caller-saved registers (see IsCall). Defaults: CallHelper and Interp.
    std::array<bool, static_cast<size_t>(Op::Count)> callOps{};
    // Ops whose result may take the register of operand `a` when `a` dies at the instruction (a "tied" operand: on
    // x86-64 `op a, b` instead of `mov r, a; op r, b`). Only for ops the backend emits by reading `a` (and every
    // other operand, which may be the same value as `a`) before anything writes the result. Default: none.
    std::array<bool, static_cast<size_t>(Op::Count)> tiedOps{};
    // Per-op clobbered registers (bit per reg id). An interval overlapping instruction `v` (start <= pos[v] <= end,
    // i.e. live across `v`, an operand of `v`, or `v`'s result) may not be assigned any register in its clobber mask.
    std::array<uint64_t, static_cast<size_t>(Op::Count)> clobberInt{};
    std::array<uint64_t, static_cast<size_t>(Op::Count)> clobberVec{};

    TargetRegs();
    bool IsCall(Op op) const { return callOps[static_cast<size_t>(op)]; }
    bool IsTied(Op op) const { return tiedOps[static_cast<size_t>(op)]; }
};

enum class LocKind : uint8_t { None, Int, Vec, Spill, Remat, Scratch, StateRemat };
struct Location {
    LocKind kind = LocKind::None;
    uint8_t reg = 0;    // Int / Vec / Scratch (unused for Scratch)
    uint32_t slot = 0;  // Spill: byte offset; StateRemat: the ir::Reg
    bool operator==(const Location& o) const {
        if (kind != o.kind) return false;
        if (kind == LocKind::Int || kind == LocKind::Vec) return reg == o.reg;
        if (kind == LocKind::Spill || kind == LocKind::StateRemat) return slot == o.slot;
        return kind == LocKind::Scratch;
    }
};
// Whether a location is in memory the backend can address directly (spill slot or State field).
inline bool IsMemLoc(LocKind k) { return k == LocKind::Spill || k == LocKind::StateRemat; }

struct Move {
    Location from;   // Remat: the constant is `value`
    Location to;
    Type type;       // the value's type (decides the class and width)
    ValueId value;   // the value moved (the phi's argument), for Remat sources and diagnostics
};

struct RegMask {
    uint64_t intRegs = 0;
    uint64_t vecRegs = 0;
};

struct EdgeMoves {
    BlockId from;
    uint32_t succ;   // successor index (Successors order)
    BlockId to;
    uint32_t first;  // into Allocation::moves
    uint32_t count;
    RegMask live;    // registers live across the edge or read/written by its moves (not free as edge scratch)
};

struct Allocation {
    std::vector<BlockId> order;      // reachable blocks in emission order (block 0 first)
    std::vector<Location> loc;       // per ValueId (None for unplaced values and those without a result)
    std::vector<Move> moves;
    std::vector<EdgeMoves> edges;    // only edges with at least one move
    std::vector<RegMask> liveAcross; // per ValueId (instructions in blocks)
    uint32_t spillBytesUsed = 0;
    RegMask used;                    // every register assigned to some value (callee-saved ones need saving)

    // The moves of edge (from, succ), or nullptr / count 0.
    const EdgeMoves* FindEdge(BlockId from, uint32_t succ) const;
};

// Allocates. Returns false with a message (spill area too small, too few registers) in *error (optional).
bool Allocate(const Function& f, const TargetRegs& target, Allocation& out, std::string* error = nullptr);

// Validates an allocation by symbolic execution over the CFG: tracks which value each register / spill slot / the
// edge scratch / State register field holds (meeting over predecessors to a fixed point), clobbers caller-saved
// registers at call ops, and checks that every emitted instruction finds its operands (fused branches: the compare's
// operands) in their locations, that results do not overwrite their own operands' registers, that edge moves leave
// every phi's argument in the phi's location and that Remat is used only for constants. State fields are tracked like
// registers (LoadReg records the value read, StoreReg the value written, StateRemat results and moves their value,
// barriers forget everything), plus a "dirty" bit per field set by the allocation's own writes and cleared by
// StoreReg: whatever reads a field as the program's State (a used LoadReg, a barrier, an instruction leaving the
// region) must find it clean, so the program never observes a State home. Independent of the allocator's own
// liveness.
bool CheckAllocation(const Function& f, const TargetRegs& target, const Allocation& a, std::string* error = nullptr);

}  // namespace poyo::ir
