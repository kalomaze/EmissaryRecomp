// Builder: how the frontend writes a Function. It turns guest-register reads and writes (Get / Set) into SSA values
// and phis on the fly (Braun et al., "Simple and Efficient Construction of SSA Form", CC 2013: sealed / unsealed
// blocks, trivial-phi removal) and inserts every LoadReg and StoreReg the IR's rules require.
//
// Usage:
//   Builder b(entryPc);                    // block 0: the region entry (barrierEntry, sealed, current)
//   BlockId loop = b.NewBlock(pc);         // a normal block, unsealed until Seal(loop)
//   b.NoteCode(pc);                        // for every decoded instruction word (Function::code)
//   ValueId x = b.Add(b.Get(GprReg(3)), b.ConstI32(1));
//   b.Set(GprReg(3), x);
//   b.Jump(loop); b.SetInsertBlock(loop); ... b.Seal(loop);   // seal once every predecessor's terminator exists
//   BlockId cont = b.Call(target, retPc);  // ends the block; `cont` is the continuation (barrierEntry, sealed)
//   b.SetInsertBlock(cont); ...
//   Function f = b.Finish();
//
// Rules the builder implements (ir.h):
// - Blocks with barrierEntry (block 0, call continuations) read registers from State: the first Get of a register
//   in such a block (with no Set before it) emits a LoadReg at the block's start.
// - Barrier instructions (Interp, barrier helpers, anything emitted with kFlagBarrier): the builder stores every
//   register the region may have changed right before the barrier, and Gets after it in the same block reload
//   (LoadReg right after the barrier).
// - Region-leaving terminators (Exit, ExitIndirect, Return, Call, CallIndirect, HostExit): StoreReg of every register
//   the region may have changed, right before the terminator. "May have changed" is the set of registers Set
//   anywhere in the function, known only at Finish(), so these StoreRegs are inserted by Finish(). A StoreReg whose
//   value is a LoadReg of the same register with no barrier in between is skipped (the value already is in State).
// - Barrier-entry blocks can only be the entry (no predecessors) or a call continuation (exactly the Call as
//   predecessor). To make code after a call also reachable by a branch, end the continuation with Jump to a normal
//   block. No value may be used across a Call (the continuation starts with nothing; Get reloads).
// - Branch(c, t, t) becomes Jump(t).
// Contract violations (emitting into a terminated block, adding a predecessor to a sealed block...) are fatal.
#pragma once

#include "ir/helpers.h"
#include "ir/ir.h"

#include <array>
#include <cstdint>
#include <vector>

namespace poyo::ir {

class Builder {
public:
    explicit Builder(uint32_t entryPc);
    void Reserve(size_t instHint, size_t blockHint = 0);

    // --- blocks
    BlockId Entry() const { return 0; }
    BlockId NewBlock(uint32_t pc);
    void SetInsertBlock(BlockId b);
    BlockId InsertBlock() const { return cur_; }
    bool IsTerminated(BlockId b) const;
    void Seal(BlockId b);  // every predecessor of b is known (their terminators are emitted)
    bool IsSealed(BlockId b) const { return blocks_[b].sealed; }
    void NoteCode(uint32_t pc);  // pc of a decoded instruction word (coalesced into Function::code)

    // --- guest registers
    ValueId Get(Reg r);
    void Set(Reg r, ValueId v);  // v must have RegType(r)

    // --- generic emission (the typed helpers below all go through this). Flags from the op's metadata are added.
    ValueId Emit(Op op, Type type, ValueId a = kNoValue, ValueId b = kNoValue, ValueId c = kNoValue,
                 uint64_t imm = 0, uint8_t flags = 0);
    Type TypeOf(ValueId v) const { return f_.insts[v].type; }
    const Function& function() const { return f_; }

    // --- constants
    ValueId ConstI32(uint32_t k);
    ValueId ConstI64(uint64_t k);
    ValueId ConstF64(double k);
    ValueId ConstF64Bits(uint64_t bits);

    // --- integer
    ValueId Add(ValueId a, ValueId b);
    ValueId Sub(ValueId a, ValueId b);
    ValueId Mul(ValueId a, ValueId b);
    ValueId MulHS(ValueId a, ValueId b);
    ValueId MulHU(ValueId a, ValueId b);
    ValueId DivS(ValueId a, ValueId b);
    ValueId DivU(ValueId a, ValueId b);
    ValueId And(ValueId a, ValueId b);
    ValueId Or(ValueId a, ValueId b);
    ValueId Xor(ValueId a, ValueId b);
    ValueId AndC(ValueId a, ValueId b);
    ValueId OrC(ValueId a, ValueId b);
    ValueId Nand(ValueId a, ValueId b);
    ValueId Nor(ValueId a, ValueId b);
    ValueId Eqv(ValueId a, ValueId b);
    ValueId Shl(ValueId a, ValueId b);
    ValueId Shr(ValueId a, ValueId b);
    ValueId Sar(ValueId a, ValueId b);
    ValueId ShlI(ValueId a, uint32_t sh);
    ValueId ShrI(ValueId a, uint32_t sh);
    ValueId SarI(ValueId a, uint32_t sh);
    ValueId RotlI(ValueId a, uint32_t sh);
    ValueId Rotl(ValueId a, ValueId b);
    ValueId Ubfx(ValueId a, uint32_t lsb, uint32_t width);
    ValueId Bfi(ValueId dst, ValueId src, uint32_t lsb, uint32_t width);
    ValueId Cntlz(ValueId a);
    ValueId Extsb(ValueId a);
    ValueId Extsh(ValueId a);
    ValueId Neg(ValueId a);
    ValueId Not(ValueId a);
    ValueId Adde(ValueId a, ValueId b, ValueId carry);
    ValueId CarryAdd(ValueId a, ValueId b);
    ValueId CarryAdde(ValueId a, ValueId b, ValueId carry);
    ValueId CarrySar(ValueId a, ValueId b);
    ValueId CarrySarI(ValueId a, uint32_t sh);
    ValueId OvAdd(ValueId a, ValueId b);
    ValueId OvAdde(ValueId a, ValueId b, ValueId carry);
    ValueId OvSub(ValueId a, ValueId b);
    ValueId OvMul(ValueId a, ValueId b);
    ValueId OvDivS(ValueId a, ValueId b);
    ValueId OvDivU(ValueId a, ValueId b);

    // --- condition register
    ValueId CmpS(ValueId a, ValueId b);
    ValueId CmpU(ValueId a, ValueId b);
    ValueId CrWithSo(ValueId crv, ValueId so);
    ValueId CrBit(ValueId crv, uint32_t bit);  // 0 LT, 1 GT, 2 EQ, 3 SO
    ValueId CrFromNibble(ValueId nibble);
    ValueId CrNibble(ValueId crv);
    ValueId CrSetBit(ValueId crv, uint32_t bit, ValueId value);

    // --- moves between types
    ValueId Select(ValueId cond, ValueId ifTrue, ValueId ifFalse);
    ValueId ZExt(ValueId a);
    ValueId Trunc(ValueId a);
    ValueId BitsToF64(ValueId a);
    ValueId F64ToBits(ValueId a);

    // --- memory
    ValueId Load8(ValueId addr);
    ValueId Load16(ValueId addr);
    ValueId Load16S(ValueId addr);
    ValueId Load32(ValueId addr);
    ValueId Load64(ValueId addr);
    ValueId LoadRev16(ValueId addr);
    ValueId LoadRev32(ValueId addr);
    void Store8(ValueId addr, ValueId v);
    void Store16(ValueId addr, ValueId v);
    void Store32(ValueId addr, ValueId v);
    void Store64(ValueId addr, ValueId v);
    void StoreRev16(ValueId addr, ValueId v);
    void StoreRev32(ValueId addr, ValueId v);
    void Dcbz(ValueId addr);
    void Icbi(ValueId addr);
    void DcbFlush(ValueId addr);
    ValueId SingleToDouble(ValueId bits);
    ValueId DoubleToSingle(ValueId d);
    ValueId PsqLoad(ValueId addr, ValueId gqr, bool w);
    void PsqStore(ValueId addr, ValueId v, ValueId gqr, bool w);
    ValueId PsqLoadK(ValueId addr, bool w, uint32_t type, uint32_t scale);
    void PsqStoreK(ValueId addr, ValueId v, bool w, uint32_t type, uint32_t scale);

    // --- floating point (F64) and paired single (V128); fused forms take (a, c, b) as the guest names them
    ValueId FAdd(ValueId a, ValueId b);
    ValueId FSub(ValueId a, ValueId b);
    ValueId FMul(ValueId a, ValueId c);
    ValueId FDiv(ValueId a, ValueId b);
    ValueId FAddS(ValueId a, ValueId b);
    ValueId FSubS(ValueId a, ValueId b);
    ValueId FMulS(ValueId a, ValueId c);
    ValueId FDivS(ValueId a, ValueId b);
    ValueId FMadd(ValueId a, ValueId c, ValueId b);
    ValueId FMsub(ValueId a, ValueId c, ValueId b);
    ValueId FNmadd(ValueId a, ValueId c, ValueId b);
    ValueId FNmsub(ValueId a, ValueId c, ValueId b);
    ValueId FMaddS(ValueId a, ValueId c, ValueId b);
    ValueId FMsubS(ValueId a, ValueId c, ValueId b);
    ValueId FNmaddS(ValueId a, ValueId c, ValueId b);
    ValueId FNmsubS(ValueId a, ValueId c, ValueId b);
    ValueId FNeg(ValueId b);
    ValueId FAbs(ValueId b);
    ValueId FNabs(ValueId b);
    ValueId FSel(ValueId a, ValueId c, ValueId b);
    ValueId FRsp(ValueId b);
    ValueId FRes(ValueId b);
    ValueId FRsqrte(ValueId b);
    ValueId FCtiw(ValueId b);
    ValueId FCtiwz(ValueId b);
    ValueId CmpF(ValueId a, ValueId b);
    // Any paired-single op by Op (PsAdd .. PsCmp1): operands as ir.h lists them, kNoValue for unused.
    ValueId Ps(Op op, ValueId a, ValueId b = kNoValue, ValueId c = kNoValue);
    ValueId Ps0(ValueId v);
    ValueId Ps1(ValueId v);
    ValueId InsertPs0(ValueId v, ValueId d);
    ValueId Dup(ValueId d);
    ValueId MakePair(ValueId ps0, ValueId ps1);
    void SyncFpEnv(ValueId fpscr);

    // --- runtime
    // Calls a helper (helpers.h); flags (side effect / barrier) come from the helper's table entry. Returns the
    // result value, or kNoValue for helpers without one.
    ValueId CallHelper(HelperId id, uint32_t helperImm = 0, ValueId a = kNoValue, ValueId b = kNoValue,
                       ValueId c = kNoValue);
    void Interp(uint32_t pc, uint32_t word);  // a barrier

    // --- terminators (end the current block; set a new insert block before emitting more)
    void Jump(BlockId target);
    void Branch(ValueId cond, BlockId ifTrue, BlockId ifFalse);
    void Exit(uint32_t pc);
    void ExitIndirect(ValueId pc);
    void Return(ValueId pc);
    BlockId Call(uint32_t target, uint32_t retPc);        // returns the continuation block (pc = retPc)
    BlockId CallIndirect(ValueId target, uint32_t retPc); // returns the continuation block
    void HostExit(ExitReason reason, uint32_t pc);

    // Seals every block not yet sealed, inserts the StoreRegs before exits and barriers, drops removed phis, rewrites
    // operands and packs phi arguments. The Builder is spent afterwards.
    Function Finish();

private:
    using RegArray = std::array<ValueId, kRegCount>;
    struct BlockState {
        bool sealed = false;
        bool hasBarrier = false;         // a barrier was emitted in this block
        bool visiting = false;           // EntryValue is recursing through this single-predecessor block
        ValueId lastBarrier = kNoValue;  // the most recent barrier inst (lazy LoadRegs go right after it)
        RegArray currentDef;             // per Reg: value at the end of what is built so far (kNoValue: unknown)
        RegArray entryDef;               // per Reg: value at block entry (memo)
        std::vector<std::pair<Reg, ValueId>> incompletePhis;
    };
    struct FlushPoint {
        BlockId block;
        ValueId at;             // the barrier or terminator the StoreRegs go before
        bool terminator;
        bool barrierBefore;     // the block had an earlier barrier
        uint32_t snapshotIdx;   // index into barrierSnapshots_ (barriers only)
    };
    struct PhiState {
        Reg reg;
        BlockId block;
        std::vector<ValueId> args;
        std::vector<ValueId> users;  // phis that use this phi
        bool complete = false;       // every predecessor's argument is in `args`
        bool removed = false;
    };

    ValueId NewInst(Op op, Type type, ValueId a, ValueId b, ValueId c, uint64_t imm, uint8_t flags);
    void Append(ValueId v);
    void InsertAt(BlockId b, uint32_t index, ValueId v);
    uint32_t IndexOf(BlockId b, ValueId v) const;
    void AddPred(BlockId target, BlockId pred);
    void Terminate(ValueId term);
    void Flush(ValueId at, bool terminator);
    ValueId Resolve(ValueId v);

    ValueId ReadVariable(Reg r, BlockId b);
    ValueId EntryValue(Reg r, BlockId b);
    ValueId LoadAtStart(Reg r, BlockId b);
    ValueId LoadAfterBarrier(Reg r, BlockId b);
    ValueId NewPhi(Reg r, BlockId b);
    ValueId AddPhiOperands(ValueId phi);
    ValueId TryRemoveTrivialPhi(ValueId phi);

    Function f_;
    std::vector<BlockState> blocks_;
    std::vector<FlushPoint> flushes_;
    std::vector<RegArray> barrierSnapshots_;
    std::vector<PhiState> phis_;       // indexed by Inst::imm of Phi insts while building
    std::vector<ValueId> forward_;     // per value: replacement (removed phis), kNoValue if none
    std::array<uint8_t, kRegCount> modified_{};  // per Reg: Set somewhere
    std::vector<uint32_t> modifiedRegs_;         // compact list of modified Reg indices
    std::vector<uint32_t> codeWords_;  // NoteCode pcs
    BlockId cur_ = 0;
    bool finished_ = false;
};

}  // namespace poyo::ir
