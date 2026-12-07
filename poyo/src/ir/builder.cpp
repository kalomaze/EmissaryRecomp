#include "ir/builder.h"

#include "base/base.h"

#include <algorithm>

namespace poyo::ir {

Builder::Builder(uint32_t entryPc) {
    f_.entryPc = entryPc;
    modified_.fill(0);
    modifiedRegs_.reserve(24);
    NewBlock(entryPc);
    f_.blocks[0].barrierEntry = true;
    blocks_[0].sealed = true;
    cur_ = 0;
}

void Builder::Reserve(size_t instHint, size_t blockHint) {
    if (instHint > 0) {
        f_.insts.reserve(instHint);
        forward_.reserve(instHint);
    }
    if (blockHint > 0) {
        f_.blocks.reserve(blockHint);
        blocks_.reserve(blockHint);
    }
}

BlockId Builder::NewBlock(uint32_t pc) {
    if (finished_) Fatal("ir::Builder: used after Finish");
    const BlockId id = static_cast<BlockId>(f_.blocks.size());
    f_.blocks.emplace_back();
    f_.blocks.back().pc = pc;
    blocks_.emplace_back();
    BlockState& st = blocks_.back();
    st.currentDef.fill(kNoValue);
    st.entryDef.fill(kNoValue);
    return id;
}

void Builder::SetInsertBlock(BlockId b) {
    if (b >= f_.blocks.size()) Fatal("ir::Builder: no block %u", b);
    cur_ = b;
}

bool Builder::IsTerminated(BlockId b) const {
    const auto& insts = f_.blocks[b].insts;
    return !insts.empty() && IsTerminator(f_.insts[insts.back()].op);
}

void Builder::Seal(BlockId b) {
    BlockState& st = blocks_[b];
    if (st.sealed) return;
    // Sealed first: reads of this block's entry during the operand walk then build complete phis directly.
    st.sealed = true;
    std::vector<std::pair<Reg, ValueId>> pending = std::move(st.incompletePhis);
    blocks_[b].incompletePhis.clear();
    for (const auto& [reg, phi] : pending) AddPhiOperands(phi);
}

void Builder::NoteCode(uint32_t pc) { codeWords_.push_back(pc & ~3u); }

// --- registers

ValueId Builder::Get(Reg r) {
    if (IsTerminated(cur_)) Fatal("ir::Builder: Get in terminated block %u", cur_);
    return ReadVariable(r, cur_);
}

void Builder::Set(Reg r, ValueId v) {
    if (v >= f_.insts.size()) Fatal("ir::Builder: Set(%s) of no value", RegName(r));
    if (f_.insts[v].type != RegType(r)) Fatal("ir::Builder: Set(%s) with a value of the wrong type", RegName(r));
    const uint32_t ri = static_cast<uint32_t>(r);
    blocks_[cur_].currentDef[ri] = v;
    if (!modified_[ri]) {
        modified_[ri] = 1;
        modifiedRegs_.push_back(ri);
    }
}

ValueId Builder::Resolve(ValueId v) {
    ValueId root = v;
    while (root < forward_.size() && forward_[root] != kNoValue) root = forward_[root];
    while (v != root && v < forward_.size() && forward_[v] != kNoValue) {
        const ValueId next = forward_[v];
        forward_[v] = root;
        v = next;
    }
    return root;
}

ValueId Builder::ReadVariable(Reg r, BlockId b) {
    const uint32_t ri = static_cast<uint32_t>(r);
    ValueId v = blocks_[b].currentDef[ri];
    if (v != kNoValue) {
        v = Resolve(v);
        blocks_[b].currentDef[ri] = v;
        return v;
    }
    v = blocks_[b].hasBarrier ? LoadAfterBarrier(r, b) : EntryValue(r, b);
    blocks_[b].currentDef[ri] = v;
    return v;
}

ValueId Builder::EntryValue(Reg r, BlockId b) {
    const uint32_t ri = static_cast<uint32_t>(r);
    ValueId v = blocks_[b].entryDef[ri];
    if (v != kNoValue) {
        v = Resolve(v);
        blocks_[b].entryDef[ri] = v;
        return v;
    }
    const Block& block = f_.blocks[b];
    if (block.barrierEntry) {
        v = LoadAtStart(r, b);
    } else if (!blocks_[b].sealed) {
        v = NewPhi(r, b);
        blocks_[b].incompletePhis.emplace_back(r, v);
    } else if (block.preds.empty()) {
        v = LoadAtStart(r, b);  // unreachable block: any value is fine, State's is the natural one
    } else if (block.preds.size() == 1) {
        if (blocks_[b].visiting) {
            // Re-entered: the walk went around a cycle back here. Break it with a phi (memoized before its operand
            // is read), which is trivial and removed once the operand is known. Without this, a cycle made only of
            // single-predecessor blocks (unreachable code) would recurse forever.
            v = NewPhi(r, b);
            blocks_[b].entryDef[ri] = v;
            v = AddPhiOperands(v);
        } else {
            blocks_[b].visiting = true;
            v = ReadVariable(r, block.preds[0]);
            blocks_[b].visiting = false;
            if (blocks_[b].entryDef[ri] != kNoValue) v = Resolve(blocks_[b].entryDef[ri]);  // set by a re-entry
        }
    } else {
        v = NewPhi(r, b);
        blocks_[b].entryDef[ri] = v;  // before the operands: breaks cycles through loops
        v = AddPhiOperands(v);
    }
    blocks_[b].entryDef[ri] = v;
    return v;
}

ValueId Builder::LoadAtStart(Reg r, BlockId b) {
    const ValueId v = NewInst(Op::LoadReg, RegType(r), kNoValue, kNoValue, kNoValue, static_cast<uint32_t>(r), 0);
    // After the phis and the earlier entry loads, so loads appear in the order they were first needed.
    uint32_t i = 0;
    const auto& insts = f_.blocks[b].insts;
    while (i < insts.size() && (f_.insts[insts[i]].op == Op::Phi || f_.insts[insts[i]].op == Op::LoadReg)) ++i;
    InsertAt(b, i, v);
    return v;
}

ValueId Builder::LoadAfterBarrier(Reg r, BlockId b) {
    const ValueId v = NewInst(Op::LoadReg, RegType(r), kNoValue, kNoValue, kNoValue, static_cast<uint32_t>(r), 0);
    uint32_t i = IndexOf(b, blocks_[b].lastBarrier) + 1;
    const auto& insts = f_.blocks[b].insts;
    while (i < insts.size() && f_.insts[insts[i]].op == Op::LoadReg) ++i;
    InsertAt(b, i, v);
    return v;
}

ValueId Builder::NewPhi(Reg r, BlockId b) {
    const ValueId v = NewInst(Op::Phi, RegType(r), kNoValue, kNoValue, kNoValue, phis_.size(), 0);
    PhiState ps;
    ps.reg = r;
    ps.block = b;
    phis_.push_back(std::move(ps));
    uint32_t i = 0;
    const auto& insts = f_.blocks[b].insts;
    while (i < insts.size() && f_.insts[insts[i]].op == Op::Phi) ++i;
    InsertAt(b, i, v);
    return v;
}

ValueId Builder::AddPhiOperands(ValueId phi) {
    const uint32_t pi = static_cast<uint32_t>(f_.insts[phi].imm);
    const Reg r = phis_[pi].reg;
    const BlockId b = phis_[pi].block;
    // preds is stable here: the block is sealed. phis_ may grow during the reads, so index it each time.
    const std::vector<BlockId> preds = f_.blocks[b].preds;
    for (BlockId p : preds) {
        const ValueId v = ReadVariable(r, p);
        phis_[pi].args.push_back(v);
        if (f_.insts[v].op == Op::Phi && v != phi) phis_[f_.insts[v].imm].users.push_back(phi);
    }
    phis_[pi].complete = true;
    return TryRemoveTrivialPhi(phi);
}

ValueId Builder::TryRemoveTrivialPhi(ValueId phi) {
    const uint32_t pi = static_cast<uint32_t>(f_.insts[phi].imm);
    if (phis_[pi].removed) return Resolve(phi);
    // A phi whose arguments are still being collected (a read during its own AddPhiOperands can reach it through
    // the users of a phi removed meanwhile) or not collected yet (incomplete, unsealed block) is not trivial: its
    // remaining predecessors may bring other values.
    if (!phis_[pi].complete) return phi;
    ValueId same = kNoValue;
    for (ValueId op : phis_[pi].args) {
        op = Resolve(op);
        if (op == same || op == phi) continue;
        if (same != kNoValue) return phi;  // merges at least two values: not trivial
        same = op;
    }
    const BlockId b = phis_[pi].block;
    phis_[pi].removed = true;
    if (same == kNoValue) {
        // Only reachable through itself (an unreachable loop): State's value stands in for "undefined".
        same = NewInst(Op::LoadReg, RegType(phis_[pi].reg), kNoValue, kNoValue, kNoValue,
                       static_cast<uint32_t>(phis_[pi].reg), 0);
        uint32_t i = 0;
        const auto& insts = f_.blocks[b].insts;
        while (i < insts.size() && f_.insts[insts[i]].op == Op::Phi) ++i;
        InsertAt(b, i, same);
    }
    forward_[phi] = same;
    const std::vector<ValueId> users = phis_[pi].users;
    if (f_.insts[same].op == Op::Phi) {
        auto& su = phis_[f_.insts[same].imm].users;
        su.insert(su.end(), users.begin(), users.end());
    }
    for (ValueId u : users) {
        u = Resolve(u);
        if (u != phi && f_.insts[u].op == Op::Phi && !phis_[f_.insts[u].imm].removed) TryRemoveTrivialPhi(u);
    }
    return Resolve(same);
}

// --- emission

ValueId Builder::NewInst(Op op, Type type, ValueId a, ValueId b, ValueId c, uint64_t imm, uint8_t flags) {
    Inst inst;
    inst.op = op;
    inst.type = type;
    inst.flags = flags;
    inst.a = a;
    inst.b = b;
    inst.c = c;
    inst.imm = imm;
    f_.insts.push_back(inst);
    forward_.push_back(kNoValue);
    return static_cast<ValueId>(f_.insts.size() - 1);
}

void Builder::Append(ValueId v) {
    if (IsTerminated(cur_)) Fatal("ir::Builder: %s emitted into terminated block %u", OpName(f_.insts[v].op), cur_);
    f_.blocks[cur_].insts.push_back(v);
}

void Builder::InsertAt(BlockId b, uint32_t index, ValueId v) {
    auto& insts = f_.blocks[b].insts;
    insts.insert(insts.begin() + index, v);
}

uint32_t Builder::IndexOf(BlockId b, ValueId v) const {
    const auto& insts = f_.blocks[b].insts;
    for (uint32_t i = 0; i < insts.size(); ++i)
        if (insts[i] == v) return i;
    Fatal("ir::Builder: v%u not in block %u", v, b);
}

ValueId Builder::Emit(Op op, Type type, ValueId a, ValueId b, ValueId c, uint64_t imm, uint8_t flags) {
    if (finished_) Fatal("ir::Builder: used after Finish");
    const OpInfo& info = GetOpInfo(op);
    if (info.flags & kOpTerminator) Fatal("ir::Builder: use the terminator helpers for %s", info.name);
    switch (info.resultRule) {
        case ResultRule::None: type = Type::None; break;
        case ResultRule::Fixed: type = info.result; break;
        case ResultRule::Reg: type = RegType(static_cast<Reg>(imm)); break;
        case ResultRule::Any: break;
    }
    if (info.flags & kOpSideEffect) flags |= kFlagSideEffect;
    if (info.flags & kOpBarrier) flags |= kFlagBarrier;
    const ValueId v = NewInst(op, type, a, b, c, imm, flags);
    Append(v);
    if (flags & kFlagBarrier) {
        BlockState& st = blocks_[cur_];
        Flush(v, false);
        st.hasBarrier = true;
        st.lastBarrier = v;
        std::fill(st.currentDef.begin(), st.currentDef.end(), kNoValue);
    }
    return v;
}

void Builder::Flush(ValueId at, bool terminator) {
    FlushPoint fp;
    fp.block = cur_;
    fp.at = at;
    fp.terminator = terminator;
    fp.barrierBefore = blocks_[cur_].hasBarrier;
    fp.snapshotIdx = 0;
    if (!terminator) {
        fp.snapshotIdx = static_cast<uint32_t>(barrierSnapshots_.size());
        barrierSnapshots_.push_back(blocks_[cur_].currentDef);
    }
    flushes_.push_back(fp);
}

ValueId Builder::ConstI32(uint32_t k) { return Emit(Op::ConstI32, Type::I32, kNoValue, kNoValue, kNoValue, k); }
ValueId Builder::ConstI64(uint64_t k) { return Emit(Op::ConstI64, Type::I64, kNoValue, kNoValue, kNoValue, k); }
ValueId Builder::ConstF64(double k) { return ConstF64Bits(BitCast<uint64_t>(k)); }
ValueId Builder::ConstF64Bits(uint64_t bits) {
    return Emit(Op::ConstF64, Type::F64, kNoValue, kNoValue, kNoValue, bits);
}

#define POYO_BIN(name) \
    ValueId Builder::name(ValueId a, ValueId b) { return Emit(Op::name, Type::None, a, b); }
#define POYO_UN(name) \
    ValueId Builder::name(ValueId a) { return Emit(Op::name, Type::None, a); }
#define POYO_TRI(name) \
    ValueId Builder::name(ValueId a, ValueId b, ValueId c) { return Emit(Op::name, Type::None, a, b, c); }
#define POYO_IMM(name) \
    ValueId Builder::name(ValueId a, uint32_t k) { return Emit(Op::name, Type::None, a, kNoValue, kNoValue, k); }
#define POYO_STORE(name) \
    void Builder::name(ValueId addr, ValueId v) { Emit(Op::name, Type::None, addr, v); }

POYO_BIN(Add) POYO_BIN(Sub) POYO_BIN(Mul) POYO_BIN(MulHS) POYO_BIN(MulHU) POYO_BIN(DivS) POYO_BIN(DivU)
POYO_BIN(And) POYO_BIN(Or) POYO_BIN(Xor) POYO_BIN(AndC) POYO_BIN(OrC) POYO_BIN(Nand) POYO_BIN(Nor) POYO_BIN(Eqv)
POYO_BIN(Shl) POYO_BIN(Shr) POYO_BIN(Sar) POYO_BIN(Rotl)
POYO_IMM(ShlI) POYO_IMM(ShrI) POYO_IMM(SarI) POYO_IMM(RotlI) POYO_IMM(CarrySarI)
POYO_UN(Cntlz) POYO_UN(Extsb) POYO_UN(Extsh) POYO_UN(Neg) POYO_UN(Not)
POYO_TRI(Adde) POYO_TRI(CarryAdde) POYO_TRI(OvAdde)
POYO_BIN(CarryAdd) POYO_BIN(CarrySar) POYO_BIN(OvAdd) POYO_BIN(OvSub) POYO_BIN(OvMul) POYO_BIN(OvDivS)
POYO_BIN(OvDivU)
POYO_BIN(CmpS) POYO_BIN(CmpU) POYO_BIN(CrWithSo) POYO_IMM(CrBit) POYO_UN(CrFromNibble) POYO_UN(CrNibble)
POYO_UN(ZExt) POYO_UN(Trunc) POYO_UN(BitsToF64) POYO_UN(F64ToBits)
POYO_UN(Load8) POYO_UN(Load16) POYO_UN(Load16S) POYO_UN(Load32) POYO_UN(Load64) POYO_UN(LoadRev16)
POYO_UN(LoadRev32)
POYO_STORE(Store8) POYO_STORE(Store16) POYO_STORE(Store32) POYO_STORE(Store64) POYO_STORE(StoreRev16)
POYO_STORE(StoreRev32)
POYO_UN(SingleToDouble) POYO_UN(DoubleToSingle)
POYO_BIN(FAdd) POYO_BIN(FSub) POYO_BIN(FMul) POYO_BIN(FDiv) POYO_BIN(FAddS) POYO_BIN(FSubS) POYO_BIN(FMulS)
POYO_BIN(FDivS)
POYO_TRI(FMadd) POYO_TRI(FMsub) POYO_TRI(FNmadd) POYO_TRI(FNmsub) POYO_TRI(FMaddS) POYO_TRI(FMsubS)
POYO_TRI(FNmaddS) POYO_TRI(FNmsubS) POYO_TRI(FSel)
POYO_UN(FNeg) POYO_UN(FAbs) POYO_UN(FNabs) POYO_UN(FRsp) POYO_UN(FRes) POYO_UN(FRsqrte) POYO_UN(FCtiw)
POYO_UN(FCtiwz)
POYO_BIN(CmpF)
POYO_UN(Ps0) POYO_UN(Ps1) POYO_BIN(InsertPs0) POYO_UN(Dup) POYO_BIN(MakePair)

#undef POYO_BIN
#undef POYO_UN
#undef POYO_TRI
#undef POYO_IMM
#undef POYO_STORE

ValueId Builder::Ubfx(ValueId a, uint32_t lsb, uint32_t width) {
    return Emit(Op::Ubfx, Type::I32, a, kNoValue, kNoValue, (lsb & 31u) | ((width & 31u) << 8));
}
ValueId Builder::Bfi(ValueId dst, ValueId src, uint32_t lsb, uint32_t width) {
    return Emit(Op::Bfi, Type::I32, dst, src, kNoValue, (lsb & 31u) | ((width & 31u) << 8));
}
ValueId Builder::CrSetBit(ValueId crv, uint32_t bit, ValueId value) {
    return Emit(Op::CrSetBit, Type::None, crv, value, kNoValue, bit);
}
ValueId Builder::Select(ValueId cond, ValueId ifTrue, ValueId ifFalse) {
    return Emit(Op::Select, f_.insts[ifTrue].type, cond, ifTrue, ifFalse);
}
void Builder::Dcbz(ValueId addr) { Emit(Op::Dcbz, Type::None, addr); }
void Builder::Icbi(ValueId addr) { Emit(Op::Icbi, Type::None, addr); }
void Builder::DcbFlush(ValueId addr) { Emit(Op::DcbFlush, Type::None, addr); }
ValueId Builder::PsqLoad(ValueId addr, ValueId gqr, bool w) {
    return Emit(Op::PsqLoad, Type::None, addr, gqr, kNoValue, w ? 1 : 0);
}
void Builder::PsqStore(ValueId addr, ValueId v, ValueId gqr, bool w) {
    Emit(Op::PsqStore, Type::None, addr, v, gqr, w ? 1 : 0);
}
ValueId Builder::PsqLoadK(ValueId addr, bool w, uint32_t type, uint32_t scale) {
    return Emit(Op::PsqLoadK, Type::None, addr, kNoValue, kNoValue,
                (w ? 1u : 0u) | ((type & 7u) << 1) | ((scale & 0x3Fu) << 4));
}
void Builder::PsqStoreK(ValueId addr, ValueId v, bool w, uint32_t type, uint32_t scale) {
    Emit(Op::PsqStoreK, Type::None, addr, v, kNoValue, (w ? 1u : 0u) | ((type & 7u) << 1) | ((scale & 0x3Fu) << 4));
}
ValueId Builder::Ps(Op op, ValueId a, ValueId b, ValueId c) { return Emit(op, Type::None, a, b, c); }
void Builder::SyncFpEnv(ValueId fpscr) { Emit(Op::SyncFpEnv, Type::None, fpscr); }

ValueId Builder::CallHelper(HelperId id, uint32_t helperImm, ValueId a, ValueId b, ValueId c) {
    const HelperInfo& h = GetHelperInfo(id);
    const ValueId v = Emit(Op::CallHelper, h.result, a, b, c,
                           static_cast<uint64_t>(id) | (static_cast<uint64_t>(helperImm) << 32), h.instFlags);
    return h.result == Type::None ? kNoValue : v;
}

void Builder::Interp(uint32_t pc, uint32_t word) {
    Emit(Op::Interp, Type::None, kNoValue, kNoValue, kNoValue, pc | (static_cast<uint64_t>(word) << 32));
}

// --- terminators

void Builder::AddPred(BlockId target, BlockId pred) {
    if (target >= f_.blocks.size()) Fatal("ir::Builder: branch to no block %u", target);
    if (blocks_[target].sealed) Fatal("ir::Builder: new predecessor for sealed block %u", target);
    f_.blocks[target].preds.push_back(pred);
}

void Builder::Terminate(ValueId term) {
    Append(term);
    const Inst& t = f_.insts[term];
    if (GetOpInfo(t.op).flags & kOpLeavesRegion) Flush(term, true);
    BlockId succ[2];
    const uint32_t n = Successors(f_, cur_, succ);
    for (uint32_t i = 0; i < n; ++i) {
        if (f_.blocks[succ[i]].barrierEntry && t.op != Op::Call && t.op != Op::CallIndirect)
            Fatal("ir::Builder: block %u is barrier-entry; only its call may reach it", succ[i]);
        AddPred(succ[i], cur_);
    }
}

void Builder::Jump(BlockId target) {
    Terminate(NewInst(Op::Jump, Type::None, kNoValue, kNoValue, kNoValue, target, kFlagSideEffect));
}

void Builder::Branch(ValueId cond, BlockId ifTrue, BlockId ifFalse) {
    if (ifTrue == ifFalse) {
        Jump(ifTrue);
        return;
    }
    Terminate(NewInst(Op::Branch, Type::None, cond, kNoValue, kNoValue,
                      ifTrue | (static_cast<uint64_t>(ifFalse) << 32), kFlagSideEffect));
}

void Builder::Exit(uint32_t pc) {
    Terminate(NewInst(Op::Exit, Type::None, kNoValue, kNoValue, kNoValue, pc, kFlagSideEffect));
}

void Builder::ExitIndirect(ValueId pc) {
    Terminate(NewInst(Op::ExitIndirect, Type::None, pc, kNoValue, kNoValue, 0, kFlagSideEffect));
}

void Builder::Return(ValueId pc) {
    Terminate(NewInst(Op::Return, Type::None, pc, kNoValue, kNoValue, 0, kFlagSideEffect));
}

BlockId Builder::Call(uint32_t target, uint32_t retPc) {
    const BlockId cont = NewBlock(retPc);
    f_.blocks[cont].barrierEntry = true;
    Terminate(NewInst(Op::Call, Type::None, cont, kNoValue, kNoValue,
                      target | (static_cast<uint64_t>(retPc) << 32), kFlagSideEffect));
    Seal(cont);
    return cont;
}

BlockId Builder::CallIndirect(ValueId target, uint32_t retPc) {
    const BlockId cont = NewBlock(retPc);
    f_.blocks[cont].barrierEntry = true;
    Terminate(NewInst(Op::CallIndirect, Type::None, target, cont, kNoValue, retPc, kFlagSideEffect));
    Seal(cont);
    return cont;
}

void Builder::HostExit(ExitReason reason, uint32_t pc) {
    Terminate(NewInst(Op::HostExit, Type::None, kNoValue, kNoValue, kNoValue,
                      static_cast<uint64_t>(reason) | (static_cast<uint64_t>(pc) << 32), kFlagSideEffect));
}

// --- finish

Function Builder::Finish() {
    if (finished_) Fatal("ir::Builder: Finish called twice");
    for (BlockId b = 0; b < blocks_.size(); ++b) Seal(b);

    // StoreRegs before every barrier and region-leaving terminator, for every register Set anywhere.
    // Sort modifiedRegs_ so StoreRegs appear in deterministic ascending Reg order (matching the prior 0..kRegCount scan).
    std::sort(modifiedRegs_.begin(), modifiedRegs_.end());
    std::vector<ValueId> stores;
    stores.reserve(modifiedRegs_.size());
    for (const FlushPoint& fp : flushes_) {
        stores.clear();
        for (uint32_t ri : modifiedRegs_) {
            const Reg r = static_cast<Reg>(ri);
            ValueId v;
            if (fp.terminator) {
                // Not Set since State was last complete (block start of a barrier-entry block, or the last barrier):
                // State already holds it; reading would only materialize a LoadReg to compare against.
                const BlockState& st = blocks_[fp.block];
                if (st.currentDef[ri] == kNoValue && (st.hasBarrier || f_.blocks[fp.block].barrierEntry)) continue;
                v = ReadVariable(r, fp.block);
            } else {
                const ValueId snapVal = barrierSnapshots_[fp.snapshotIdx][ri];
                if (snapVal != kNoValue) {
                    v = Resolve(snapVal);
                } else if (fp.barrierBefore || f_.blocks[fp.block].barrierEntry) {
                    continue;  // not changed since State was last complete
                } else {
                    v = EntryValue(r, fp.block);
                }
            }
            const Inst& vi = f_.insts[v];
            if (vi.op == Op::LoadReg && vi.imm == ri) continue;  // the value already is State's
            stores.push_back(NewInst(Op::StoreReg, Type::None, v, kNoValue, kNoValue, ri, kFlagSideEffect));
        }
        if (stores.empty()) continue;
        auto& insts = f_.blocks[fp.block].insts;
        const uint32_t at = (fp.terminator && !insts.empty() && insts.back() == fp.at)
                                ? static_cast<uint32_t>(insts.size() - 1)
                                : IndexOf(fp.block, fp.at);
        insts.insert(insts.begin() + at, stores.begin(), stores.end());
    }

    // Drop removed phis, resolve every operand, pack phi arguments.
    for (Block& block : f_.blocks) {
        std::erase_if(block.insts, [&](ValueId v) {
            const Inst& inst = f_.insts[v];
            return inst.op == Op::Phi && phis_[inst.imm].removed;
        });
    }
    for (ValueId v = 0; v < f_.insts.size(); ++v) {
        Inst& inst = f_.insts[v];
        if (inst.op == Op::Phi) continue;
        const OpInfo& info = GetOpInfo(inst.op);
        ValueId* fields[3] = {&inst.a, &inst.b, &inst.c};
        if (inst.op == Op::CallHelper) {
            for (ValueId* p : fields)
                if (*p != kNoValue) *p = Resolve(*p);
            continue;
        }
        for (uint32_t i = 0; i < info.numOperands; ++i)
            if (info.operands[i] != OperandKind::Block && *fields[i] != kNoValue) *fields[i] = Resolve(*fields[i]);
    }
    for (ValueId v = 0; v < f_.insts.size(); ++v) {
        Inst& inst = f_.insts[v];
        if (inst.op != Op::Phi) continue;
        PhiState& ps = phis_[inst.imm];
        if (ps.removed) {
            inst.a = 0;
            inst.imm = 0;
            continue;
        }
        inst.imm = f_.phiArgs.size();
        inst.a = static_cast<uint32_t>(ps.args.size());
        for (ValueId arg : ps.args) f_.phiArgs.push_back(Resolve(arg));
    }

    std::sort(codeWords_.begin(), codeWords_.end());
    codeWords_.erase(std::unique(codeWords_.begin(), codeWords_.end()), codeWords_.end());
    for (uint32_t pc : codeWords_) {
        if (!f_.code.empty() && f_.code.back().end == pc)
            f_.code.back().end = pc + 4;
        else
            f_.code.push_back(CodeRange{pc, pc + 4});
    }
    finished_ = true;
    return std::move(f_);
}

}  // namespace poyo::ir
