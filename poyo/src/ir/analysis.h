// CFG and value analyses shared by the verifier, the passes and the register allocator.
#pragma once

#include "ir/ir.h"

#include <bit>
#include <cstdint>
#include <vector>

namespace poyo::ir {

// Reverse post-order of the blocks reachable from block 0 (block 0 first).
std::vector<BlockId> ReversePostOrder(const Function& f);

// Loop-aware reverse post-order for code layout: keeps natural loop bodies contiguous and pushes non-loop cold exit
// blocks (HostExit / Exit / Return) after continuing blocks while preserving the strict RPO dominator-before-use order.
std::vector<BlockId> ComputeBlockOrder(const Function& f);

// Immediate dominators (Cooper, Harvey, Kennedy). idom[0] == 0; unreachable blocks get kNoBlock.
struct Dominators {
    std::vector<BlockId> idom;
    std::vector<uint32_t> rpoIndex;  // position in RPO, ~0u when unreachable
    bool Reachable(BlockId b) const { return idom[b] != kNoBlock; }
    bool Dominates(BlockId a, BlockId b) const;  // reflexive; false when either is unreachable
};
Dominators ComputeDominators(const Function& f);

// Which block holds each value and where (kNoBlock / ~0u when the value is not placed in any block).
struct Placement {
    std::vector<BlockId> block;
    std::vector<uint32_t> index;
};
Placement ComputePlacement(const Function& f);

// Calls fn(ValueId) for every value operand of inst `v`, Phi arguments included.
template <typename Fn>
void ForEachUse(const Function& f, ValueId v, Fn&& fn) {
    const Inst& inst = f.insts[v];
    if (inst.op == Op::Phi) {
        for (uint32_t i = 0; i < inst.a; ++i) fn(f.phiArgs[inst.imm + i]);
        return;
    }
    ValueId ops[3];
    const uint32_t n = ValueOperands(inst, ops);
    for (uint32_t i = 0; i < n; ++i) fn(ops[i]);
}

// Number of uses of each value by instructions placed in blocks (Phi arguments count once per edge).
std::vector<uint32_t> UseCounts(const Function& f);

// The index of `pred` in block b's predecessor list (the first match), or ~0u.
uint32_t PredIndex(const Function& f, BlockId b, BlockId pred);

// A dense bit set over values.
struct BitSet {
    std::vector<uint64_t> words;
    void Resize(uint32_t n) { words.assign((n + 63) / 64, 0); }
    bool Test(uint32_t i) const { return (words[i >> 6] >> (i & 63)) & 1; }
    void Set(uint32_t i) { words[i >> 6] |= uint64_t{1} << (i & 63); }
    void Clear(uint32_t i) { words[i >> 6] &= ~(uint64_t{1} << (i & 63)); }
    bool Any() const;
    template <typename Fn>
    void ForEach(Fn&& fn) const {
        for (uint32_t w = 0; w < words.size(); ++w)
            for (uint64_t bits = words[w]; bits; bits &= bits - 1)
                fn(w * 64 + static_cast<uint32_t>(std::countr_zero(bits)));
    }
};

// Block-level SSA liveness. A Phi's arguments are live out of the corresponding predecessor (not live into the Phi's
// block); a Phi is defined at its block's start. Unreachable blocks are ignored (empty sets). `operands` (optional)
// replaces ValueOperands for non-Phi instructions: the register allocator uses it to model fused compares and
// instructions that emit no code. `ignore` (optional, per value): instructions whose uses do not count (phis
// included).
using OperandsFn = uint32_t (*)(const Function& f, ValueId v, ValueId out[3], const void* ctx);
struct Liveness {
    uint32_t words = 0;
    std::vector<uint64_t> inWords;
    std::vector<uint64_t> outWords;

    template <typename Fn>
    void ForEachIn(BlockId b, Fn&& fn) const {
        if (words == 0) return;
        const uint64_t* row = inWords.data() + static_cast<size_t>(b) * words;
        for (uint32_t w = 0; w < words; ++w)
            for (uint64_t bits = row[w]; bits; bits &= bits - 1)
                fn(w * 64 + static_cast<uint32_t>(std::countr_zero(bits)));
    }
    template <typename Fn>
    void ForEachOut(BlockId b, Fn&& fn) const {
        if (words == 0) return;
        const uint64_t* row = outWords.data() + static_cast<size_t>(b) * words;
        for (uint32_t w = 0; w < words; ++w)
            for (uint64_t bits = row[w]; bits; bits &= bits - 1)
                fn(w * 64 + static_cast<uint32_t>(std::countr_zero(bits)));
    }
};
Liveness ComputeLiveness(const Function& f, OperandsFn operands = nullptr, const void* ctx = nullptr,
                         const std::vector<uint8_t>* ignore = nullptr);

// Single-precision provenance (src/ir/lanes.cpp): per value, bit 0 = ps0 (an F64 value's only lane), bit 1 = ps1,
// set when that lane is certainly a double whose low 29 fraction bits are zero (a single widened exactly: lfs, psq_l,
// any result rounded to single, constants of that form, and bit copies / lane moves / phis of such lanes). For such
// a frC, Force25Bit (fp.h) is the identity, which is Jit64's round_rhs skip for "known single" registers; backends
// may omit the rounding there. Nothing else may be inferred from it (a single may still be a single denormal or a
// signaling NaN, so a later rounding to single is not the identity).
std::vector<uint8_t> SingleLanes(const Function& f);

// What State holds. For each register R and program point P, "State value" SV(R, P) is an SSA value known to equal
// State's copy of R whenever execution is at P (its most recent evaluation), or kNoValue when nothing is known.
//
// Facts it rests on (ir.h): State's copy of a register changes only at StoreReg of it and at barrier instructions
// (kFlagBarrier); no other instruction, terminator or edge writes a register's State field (non-barrier helpers
// touch only SPRs that are not ir::Reg, helpers.h). Transfer of one instruction (StateTransfer):
//   LoadReg R -> v            SV(R) = v                   (v was just read from State)
//   StoreReg R, x             SV(R) = x                   (State now holds x; for the 1-byte registers XerCa /
//                                                          XerSoOv / XerByteCount only when SV(R) already was x,
//                                                          since StoreReg keeps the low byte and x may be wider)
//   barrier                   SV = unknown for every register
// At a block start (StateValues::in): unknown for barrier-entry and unreachable blocks; otherwise either a value w
// with SV(R, end of p) == w for every reachable predecessor p, or a phi of the block whose argument for each
// reachable predecessor p equals SV(R, end of p) (the phi then takes State's value on every edge). The solver
// iterates optimistically (loops) and then checks every claim against these local rules, dropping the ones that
// fail until all hold, so the result is sound for any verified Function, not only for what the Builder makes:
// by induction over executed instructions, each claim holds whenever its point is reached.
struct StateValues {
    static constexpr uint8_t kUntouched = 0xFF;
    uint32_t nregs = 0;
    uint8_t slotOf[kRegCount] = {};  // reg -> compact slot [0, nregs), or kUntouched
    uint8_t regOf[kRegCount] = {};   // compact slot -> reg
    std::vector<ValueId> in;         // [block * nregs + slot]

    ValueId In(BlockId b, Reg r) const {
        const uint8_t slot = slotOf[static_cast<uint32_t>(r)];
        return slot == kUntouched ? kNoValue : in[static_cast<size_t>(b) * nregs + slot];
    }
    ValueId* InRow(BlockId b) { return in.data() + static_cast<size_t>(b) * nregs; }
    const ValueId* InRow(BlockId b) const { return in.data() + static_cast<size_t>(b) * nregs; }
};
StateValues ComputeStateValues(const Function& f);
// Applies instruction v to sv (kRegCount entries).
void StateTransfer(const Function& f, ValueId v, ValueId* sv);
// Applies instruction v to compact sv (StateValues::nregs entries, indexed by StateValues::slotOf).
void StateTransferCompact(const Function& f, ValueId v, const StateValues& sv, ValueId* known);

}  // namespace poyo::ir
