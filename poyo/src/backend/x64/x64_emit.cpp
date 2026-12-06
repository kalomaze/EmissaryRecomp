// Poyo x86-64 backend: region emission (operands, edge moves, C calls, control flow, integer, CR and memory ops).
// Register conventions: all 13 non-fixed GPRs (excluding rsp, rbx=CTX, r15=MEM) and all 16 XMMs are allocatable;
// instruction temporaries are acquired dynamically via TakeI()/TakeV() from free registers (spilling to State's
// kTempIntDisp / kTempVecDisp scratch slots only when every register is live). I32 values are kept zero-extended
// in 64-bit registers.
#include "backend/x64/x64_internal.h"

#include "backend/common/thunks.h"
#include "ir/eval.h"
#include "ir/helpers.h"
#include "isa/cr.h"
#include "mem/guest_map.h"
#include "mem/layout.h"

#include <bit>
#include <cinttypes>
#include <cstdio>

namespace poyo::backend::x64 {

using namespace regs;
using namespace poyo::ir;

namespace {

constexpr int32_t kPolicy = static_cast<int32_t>(layout::kPolicyOffset);
constexpr int32_t kDirty = static_cast<int32_t>(layout::kDirtyOffset);
constexpr uint32_t kMask = layout::kWindowMask;

bool HasEffect(const Inst& inst) {
    return (inst.flags & (kFlagSideEffect | kFlagBarrier)) || (GetOpInfo(inst.op).flags & kOpSideEffect) ||
           IsTerminator(inst.op);
}

bool FitsS32(uint64_t v) { return static_cast<int64_t>(v) == static_cast<int64_t>(static_cast<int32_t>(v)); }

const Reg64 kArgRegsSysV[6] = {rdi, rsi, rdx, rcx, r8, r9};
const Reg64 kArgRegsWin[4] = {rcx, rdx, r8, r9};

}  // namespace

void Jcc(CodeWriter& g, int cc, const Label& l, BranchHint lt = BranchHint::Auto) {
    g.jcc(static_cast<uint8_t>(cc), l, lt);
}

void Emitter::JccCold(int cc, const Label& l) {
    g.jcc(static_cast<uint8_t>(cc), l, BranchHint::Near);
    const uint32_t next = Pos();
    hotToCold_.push_back({next - 4, next});
}

void Emitter::JmpCold(const Label& l) {
    g.jmp(l, BranchHint::Near);
    const uint32_t next = Pos();
    hotToCold_.push_back({next - 4, next});
}

void Emitter::JccHot(int cc, const Label& l) {
    g.jcc(static_cast<uint8_t>(cc), l, BranchHint::Near);
    const uint32_t next = Pos();
    coldToHot_.push_back({next - 4, next});
}

void Emitter::JmpHot(const Label& l) {
    g.jmp(l, BranchHint::Near);
    const uint32_t next = Pos();
    coldToHot_.push_back({next - 4, next});
}

// ---------------------------------------------------------------------------------------------------------------
// Operands

Emitter::Src Emitter::Get(ValueId v) const {
    const Location& l = a_.loc[v];
    Src s{SrcKind::Imm, 0, 0, 0};
    switch (l.kind) {
        case LocKind::Int:
        case LocKind::Vec: s.kind = SrcKind::Reg; s.reg = l.reg; break;
        case LocKind::Spill:
        case LocKind::StateRemat: s.kind = SrcKind::Mem; s.disp = MemDisp(l); break;
        case LocKind::Remat:
            s.kind = SrcKind::Imm;
            s.imm = f_.insts[v].imm;
            if (f_.insts[v].type == Type::I32) s.imm &= 0xFFFFFFFFu;
            break;
        default: Fatal("x64: value %%%u used without a location", v);
    }
    return s;
}

int32_t Emitter::MemDisp(const Location& l) {
    if (l.kind == LocKind::StateRemat) return Disp(RegStateOffset(static_cast<Reg>(l.slot)));
    return kSpillDisp + static_cast<int32_t>(l.slot);
}

Address Emitter::CtxAddr(int32_t d, int bits) {
    switch (bits) {
        case 8: return byte[rbx + d];
        case 16: return word[rbx + d];
        case 32: return dword[rbx + d];
        case 64: return qword[rbx + d];
        default: return xword[rbx + d];
    }
}

void Emitter::LoadI(const Reg64& dst, ValueId v) {
    const Src s = Get(v);
    const bool wide = TypeOf(v) == Type::I64 || TypeOf(v) == Type::F64;
    switch (s.kind) {
        case SrcKind::Reg:
            if (s.reg == dst.getIdx()) return;
            if (wide) g.mov(dst, R64(s.reg));
            else g.mov(dst.cvt32(), R32(s.reg));
            break;
        case SrcKind::Mem:
            if (wide) g.mov(dst, CtxAddr(s.disp, 64));
            else g.mov(dst.cvt32(), CtxAddr(s.disp, 32));
            break;
        case SrcKind::Imm:
            if (wide) g.mov(dst, s.imm);
            else g.mov(dst.cvt32(), static_cast<uint32_t>(s.imm));
            break;
    }
}

Reg64 Emitter::InReg(ValueId v) {
    const Location& l = a_.loc[v];
    if (l.kind == LocKind::Int) return R64(l.reg);
    const Reg64 t = TakeI();
    LoadI(t, v);
    return t;
}

Reg64 Emitter::Res(ValueId v) {
    const Location& l = a_.loc[v];
    return l.kind == LocKind::Int ? R64(l.reg) : TakeI();
}

void Emitter::Done(ValueId v, const Reg64& r) {
    const Location& l = a_.loc[v];
    const bool wide = TypeOf(v) == Type::I64;
    if (IsMemLoc(l.kind)) {  // a spill slot or the value's State home
        if (wide) g.mov(CtxAddr(MemDisp(l), 64), r);
        else g.mov(CtxAddr(MemDisp(l), 32), r.cvt32());
    } else if (l.kind == LocKind::Int && l.reg != r.getIdx()) {
        if (wide) g.mov(R64(l.reg), r);
        else g.mov(R32(l.reg), r.cvt32());
    }
}

void Emitter::AluOp(Alu op, const Reg64& dst64, int bits, ValueId src) {
    const Src s = Get(src);
    const Gpr d = bits == 64 ? Gpr(dst64) : Gpr(dst64.cvt32());
    auto apply = [&](const Rm& o) {
        switch (op) {
            case Alu::Add: g.add(d, o); break;
            case Alu::Sub: g.sub(d, o); break;
            case Alu::And: g.and_(d, o); break;
            case Alu::Or: g.or_(d, o); break;
            case Alu::Xor: g.xor_(d, o); break;
            case Alu::Cmp: g.cmp(d, o); break;
            case Alu::Imul: g.imul(d, o); break;
            case Alu::Test: g.test(d, Gpr{o.reg, o.bits}); break;
        }
    };
    if (s.kind == SrcKind::Reg) {
        if (bits == 64) apply(R64(s.reg));
        else apply(R32(s.reg));
        return;
    }
    if (s.kind == SrcKind::Mem && op != Alu::Test) {
        apply(CtxAddr(s.disp, bits));
        return;
    }
    if (s.kind == SrcKind::Imm && (bits == 32 || FitsS32(s.imm))) {
        const uint32_t imm = static_cast<uint32_t>(s.imm);
        if (op == Alu::Cmp && imm == 0) {  // same flags as cmp r, 0 for every condition the backend tests
            g.test(d, d);
            return;
        }
        switch (op) {
            case Alu::Add: g.add(d, imm); return;
            case Alu::Sub: g.sub(d, imm); return;
            case Alu::And: g.and_(d, imm); return;
            case Alu::Or: g.or_(d, imm); return;
            case Alu::Xor: g.xor_(d, imm); return;
            case Alu::Cmp: g.cmp(d, imm); return;
            case Alu::Imul: g.imul(d, d, static_cast<int32_t>(imm)); return;
            case Alu::Test: g.test(d, imm); return;
        }
    }
    const Reg64 temp = TakeI();
    LoadI(temp, src);
    if (bits == 64) apply(temp);
    else apply(temp.cvt32());
}

void Emitter::CmpZero(ValueId v, int bits) {
    const Src s = Get(v);
    if (s.kind == SrcKind::Reg) {
        if (bits == 64) g.test(R64(s.reg), R64(s.reg));
        else g.test(R32(s.reg), R32(s.reg));
    } else if (s.kind == SrcKind::Mem) {
        g.cmp(CtxAddr(s.disp, bits), 0);
    } else {
        const Reg64 t = TakeI();
        LoadI(t, v);
        if (bits == 64) g.test(t, t);
        else g.test(t.cvt32(), t.cvt32());
    }
}

// --- dynamic temporaries (int + vector)

void Emitter::BeginInstTemps(ValueId v, BlockId b) {
    uint32_t liveI = 0, liveV = 0;
    if (v < a_.liveAcross.size()) {
        liveI = static_cast<uint32_t>(a_.liveAcross[v].intRegs);
        liveV = static_cast<uint32_t>(a_.liveAcross[v].vecRegs);
    }
    uint32_t protI = 0, protV = 0;
    auto markTo = [&](ValueId u, uint32_t& mi, uint32_t& mv) {
        if (u >= a_.loc.size()) return;
        const Location& l = a_.loc[u];
        if (l.kind == LocKind::Int) mi |= 1u << l.reg;
        else if (l.kind == LocKind::Vec) mv |= 1u << l.reg;
    };
    auto mark = [&](ValueId u) { markTo(u, protI, protV); };
    mark(v);
    const Inst& in = f_.insts[v];
    if (in.op == Op::Branch) {
        // Phi arguments on outgoing edges have interval.end == pos[Branch] (so they are not in liveAcross[Branch]),
        // yet must survive the branch compare into EmitEdge / the successor's phis.
        const BlockId succs[2] = {static_cast<BlockId>(in.imm & 0xFFFFFFFFu), static_cast<BlockId>(in.imm >> 32)};
        for (BlockId s : succs) {
            const auto& preds = f_.blocks[s].preds;
            uint32_t k = ~0u;
            for (uint32_t pi = 0; pi < preds.size(); ++pi) {
                if (preds[pi] == b) {
                    k = pi;
                    break;
                }
            }
            if (k == ~0u) continue;
            for (ValueId pv : f_.blocks[s].insts) {
                const Inst& phi = f_.insts[pv];
                if (phi.op != Op::Phi) break;
                if (a_.loc[pv].kind == LocKind::None) continue;
                markTo(f_.phiArgs[phi.imm + k], liveI, liveV);
            }
        }
    }
    if (in.op == Op::Branch && (in.flags & kFlagFusedCmp) && f_.insts[in.a].op == Op::CrBit) {
        const Inst& cmp = f_.insts[f_.insts[in.a].a];
        if ((cmp.op == Op::CmpS || cmp.op == Op::CmpU) && (f_.insts[cmp.a].flags & kFlagFusedCmp) &&
            f_.insts[cmp.a].op == Op::And) {
            mark(f_.insts[cmp.a].a);
            mark(f_.insts[cmp.a].b);
        } else {
            mark(cmp.a);
            mark(cmp.b);
        }
    } else if (in.op == Op::Branch && (in.flags & kFlagFusedCmp) && f_.insts[in.a].op == Op::RegionValid) {
        // no value operands
    } else if (IsPlainMemoryOp(in) && (f_.insts[in.a].flags & kFlagFusedAddr) && f_.insts[in.a].op == Op::Add) {
        const Inst& add = f_.insts[in.a];
        mark(add.a);
        mark(add.b);
        if (IsStoreOp(in.op)) mark(in.b);
    } else {
        ValueId ops[3];
        const uint32_t n = ValueOperands(in, ops);
        for (uint32_t i = 0; i < n; ++i) mark(ops[i]);
    }
    const uint32_t clobI = static_cast<uint32_t>(t_.clobberInt[static_cast<size_t>(in.op)]);
    const uint32_t clobV = static_cast<uint32_t>(t_.clobberVec[static_cast<size_t>(in.op)]);
    for (int r = 0; r < 16; ++r)
        if (deferredVecRef_[r]) liveV |= 1u << r;
    if (v < fusedStoreVal_.size() && fusedStoreVal_[v] != kNoValue) mark(f_.insts[fusedStoreVal_[v]].a);
    iProtect_ = protI | clobI;
    iFree_ = kAllocIntMask & ~(liveI | iProtect_);
    iTaken_ = 0;
    iSavedCount_ = 0;
    vProtect_ = protV | clobV;
    vFree_ = 0xFFFFu & ~(liveV | vProtect_);
    vTaken_ = 0;
    vSavedCount_ = 0;
}

void Emitter::RestoreInstTemps() {
    for (uint32_t i = iSavedCount_; i-- > 0;)
        g.mov(R64(iSaved_[i]), CtxAddr(kTempIntDisp + static_cast<int32_t>(8 * i), 64));
    for (uint32_t i = vSavedCount_; i-- > 0;)
        g.movups(X(vSaved_[i]), CtxAddr(kTempVecDisp + static_cast<int32_t>(16 * i), 128));
    iSavedCount_ = 0;
    vSavedCount_ = 0;
}

Reg64 Emitter::TakeI() {
    static constexpr int kOrder[13] = {kRax, kRcx, kRdx, kR11, kR10, kR9, kR8, kRdi, kRsi, kR14, kR13, kR12, kRbp};
    for (int id : kOrder) {
        if (iFree_ & (1u << id)) {
            iFree_ &= ~(1u << id);
            iTaken_ |= 1u << id;
            return R64(id);
        }
    }
    const uint32_t avail = kAllocIntMask & ~(iProtect_ | iTaken_);
    for (int id : kOrder) {
        if (avail & (1u << id)) {
            if (iSavedCount_ >= 4) Fatal("x64: out of integer temp spill slots");
            g.mov(CtxAddr(kTempIntDisp + static_cast<int32_t>(8 * iSavedCount_), 64), R64(id));
            iSaved_[iSavedCount_++] = static_cast<uint8_t>(id);
            iTaken_ |= 1u << id;
            return R64(id);
        }
    }
    Fatal("x64: out of integer temporaries");
}

Xmm Emitter::TakeV() {
    static constexpr int kOrder[16] = {0, 1, 2, 15, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
    for (int id : kOrder) {
        if (vFree_ & (1u << id)) {
            vFree_ &= ~(1u << id);
            vTaken_ |= 1u << id;
            return X(id);
        }
    }
    const uint32_t avail = 0xFFFFu & ~(vProtect_ | vTaken_);
    for (int id : kOrder) {
        if (avail & (1u << id)) {
            if (vSavedCount_ >= 4) Fatal("x64: out of vector temp spill slots");
            g.movups(CtxAddr(kTempVecDisp + static_cast<int32_t>(16 * vSavedCount_), 128), X(id));
            vSaved_[vSavedCount_++] = static_cast<uint8_t>(id);
            vTaken_ |= 1u << id;
            return X(id);
        }
    }
    Fatal("x64: out of vector temporaries");
}

Emitter::ColdSave Emitter::BeginColdSave(ValueId at, uint64_t clobberInt, uint64_t clobberVec, uint64_t excludeInt,
                                         uint64_t excludeVec) {
    ColdSave cs;
    if (at < a_.liveAcross.size()) {
        cs.intSaved = a_.liveAcross[at].intRegs & clobberInt & ~excludeInt;
        cs.vecSaved = a_.liveAcross[at].vecRegs & clobberVec & ~excludeVec;
    }
    const uint32_t nInt = static_cast<uint32_t>(std::popcount(cs.intSaved));
    const uint32_t nVec = static_cast<uint32_t>(std::popcount(cs.vecSaved));
    if (nInt == 0 && nVec == 0) return cs;
    for (int r = 0; r < 16; ++r)
        if ((cs.intSaved >> r) & 1) g.push(R64(r));
    const uint32_t pad = (nInt & 1u) ? 8u : 0u;
    cs.frame = 16u * nVec + pad;
    if (cs.frame) g.sub(rsp, cs.frame);
    uint32_t off = 0;
    for (int r = 0; r < 16; ++r)
        if ((cs.vecSaved >> r) & 1) {
            g.movups(xword[rsp + off], X(r));
            off += 16;
        }
    return cs;
}

void Emitter::EndColdSave(const ColdSave& cs) {
    if (cs.intSaved == 0 && cs.vecSaved == 0) return;
    uint32_t off = 0;
    for (int r = 0; r < 16; ++r)
        if ((cs.vecSaved >> r) & 1) {
            g.movups(X(r), xword[rsp + off]);
            off += 16;
        }
    if (cs.frame) g.add(rsp, cs.frame);
    for (int r = 16; r-- > 0;)
        if ((cs.intSaved >> r) & 1) g.pop(R64(r));
}

void Emitter::MaterializeF64(const Xmm& dst, uint64_t bits) {
    if (bits == 0) {
        g.xorps(dst, dst);
        return;
    }
    if (bits == 0x3FF0000000000000ull) {
        ConstOp(kConstOne, [&](const Address& a) { g.movsd(dst, a); });
        return;
    }
    const uint32_t savedBefore = iSavedCount_;
    const Reg64 t = TakeI();
    g.mov(t, bits);
    g.movq(dst, t);
    iTaken_ &= ~(1u << t.getIdx());
    if (iSavedCount_ > savedBefore) {
        --iSavedCount_;
        g.mov(t, CtxAddr(kTempIntDisp + static_cast<int32_t>(8 * iSavedCount_), 64));
    } else {
        iFree_ |= 1u << t.getIdx();
    }
}

void Emitter::LoadV(const Xmm& dst, ValueId v) {
    const Src s = Get(v);
    switch (s.kind) {
        case SrcKind::Reg:
            if (s.reg != dst.getIdx()) g.movapd(dst, X(s.reg));
            break;
        case SrcKind::Mem:
            if (TypeOf(v) == Type::V128) g.movups(dst, CtxAddr(s.disp, 128));
            else g.movsd(dst, CtxAddr(s.disp, 64));
            break;
        case SrcKind::Imm: MaterializeF64(dst, s.imm); break;
    }
}

Xmm Emitter::VReg(ValueId v) {
    const Location& l = a_.loc[v];
    if (l.kind == LocKind::Vec) return X(l.reg);
    const Xmm t = TakeV();
    LoadV(t, v);
    return t;
}

Xmm Emitter::VCopy(ValueId v) {
    const Xmm t = TakeV();
    LoadV(t, v);
    return t;
}

Emitter::VOperand Emitter::VRm(ValueId v) {
    const Src s = Get(v);
    if (s.kind == SrcKind::Reg) return X(s.reg);
    if (s.kind == SrcKind::Mem) return CtxAddr(s.disp, TypeOf(v) == Type::V128 ? 128 : 64);
    const Xmm t = TakeV();
    MaterializeF64(t, s.imm);
    return t;
}

Xmm Emitter::VRes(ValueId v) {
    const Location& l = a_.loc[v];
    if (l.kind == LocKind::Vec) return X(l.reg);
    return TakeV();
}

void Emitter::VDone(ValueId v, const Xmm& x) {
    const Location& l = a_.loc[v];
    if (IsMemLoc(l.kind)) {  // a spill slot or the value's State home
        if (TypeOf(v) == Type::V128) g.movups(CtxAddr(MemDisp(l), 128), x);
        else g.movsd(CtxAddr(MemDisp(l), 64), x);
    } else if (l.kind == LocKind::Vec && l.reg != x.getIdx()) {
        g.movapd(X(l.reg), x);
    }
}

Address Emitter::ConstAddr() { return ptr[rip]; }

void Emitter::ConstOp(uint32_t off, const std::function<void(const Address&)>& emit) {
    emit(xword[rip]);
    FixData(ConstData(off));
}

// ---------------------------------------------------------------------------------------------------------------
// Edge moves

void Emitter::EmitMove(const Move& m, int scratchInt, int tmpInt, int scratchVec, int tmpVec) {
    const bool vec = ClassOf(m.type) == RegClass::Vec;
    const bool wide = m.type == Type::I64;
    const int scratchReg = vec ? scratchVec : scratchInt;
    const bool fromScratch = m.from.kind == LocKind::Scratch;
    const bool toScratch = m.to.kind == LocKind::Scratch;
    const bool fromReg = m.from.kind == LocKind::Int || m.from.kind == LocKind::Vec || (fromScratch && scratchReg >= 0);
    const bool toReg = m.to.kind == LocKind::Int || m.to.kind == LocKind::Vec || (toScratch && scratchReg >= 0);
    const bool fromMem = IsMemLoc(m.from.kind) || (fromScratch && scratchReg < 0);
    const bool toMem = IsMemLoc(m.to.kind) || (toScratch && scratchReg < 0);
    auto regOf = [&](const Location& l) -> int { return l.kind == LocKind::Scratch ? scratchReg : l.reg; };
    auto dispOf = [&](const Location& l) -> int32_t {
        if (l.kind == LocKind::Scratch) return vec ? kTempVecDisp : kTempIntDisp;
        return MemDisp(l);
    };
    const uint64_t imm = m.from.kind == LocKind::Remat
                             ? (m.type == Type::I32 ? (f_.insts[m.value].imm & 0xFFFFFFFFu) : f_.insts[m.value].imm)
                             : 0;
    // Helper: run body with a free GPR (using tmpInt if available, else temporarily saving rax to kTempIntDisp + 8).
    auto withTmpI = [&](auto&& body) {
        if (tmpInt >= 0) {
            body(R64(tmpInt));
        } else {
            g.mov(CtxAddr(kTempIntDisp + 8, 64), rax);
            body(rax);
            g.mov(rax, CtxAddr(kTempIntDisp + 8, 64));
        }
    };
    auto withTmpV = [&](auto&& body) {
        if (tmpVec >= 0) {
            body(X(tmpVec));
        } else {
            g.movups(CtxAddr(kTempVecDisp + 16, 128), xmm0);
            body(xmm0);
            g.movups(xmm0, CtxAddr(kTempVecDisp + 16, 128));
        }
    };
    if (!vec) {
        if (toReg) {
            const int d = regOf(m.to);
            if (fromReg) {
                const int s = regOf(m.from);
                if (s != d) {
                    if (wide) g.mov(R64(d), R64(s));
                    else g.mov(R32(d), R32(s));
                }
            } else if (fromMem) {
                if (wide) g.mov(R64(d), CtxAddr(dispOf(m.from), 64));
                else g.mov(R32(d), CtxAddr(dispOf(m.from), 32));
            } else {
                if (wide) g.mov(R64(d), imm);
                else g.mov(R32(d), static_cast<uint32_t>(imm));
            }
            return;
        }
        // to a spill slot, a State home, or the memory fallback scratch
        const Address dst = CtxAddr(dispOf(m.to), wide ? 64 : 32);
        if (fromReg) {
            if (wide) g.mov(dst, R64(regOf(m.from)));
            else g.mov(dst, R32(regOf(m.from)));
        } else if (fromMem) {
            if (m.from == m.to) return;
            const int32_t sd = dispOf(m.from);
            withTmpI([&](const Reg64& t) {
                if (wide) {
                    g.mov(t, CtxAddr(sd, 64));
                    g.mov(dst, t);
                } else {
                    g.mov(t.cvt32(), CtxAddr(sd, 32));
                    g.mov(dst, t.cvt32());
                }
            });
        } else if (!wide || FitsS32(imm)) {
            g.mov(dst, wide ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(imm))) : imm);
        } else {
            withTmpI([&](const Reg64& t) {
                g.mov(t, imm);
                g.mov(dst, t);
            });
        }
        return;
    }
    const bool v128 = m.type == Type::V128;
    if (toReg) {
        const Xmm d = X(regOf(m.to));
        if (fromReg) {
            if (regOf(m.from) != d.getIdx()) g.movapd(d, X(regOf(m.from)));
        } else if (fromMem) {
            if (v128) g.movups(d, CtxAddr(dispOf(m.from), 128));
            else g.movsd(d, CtxAddr(dispOf(m.from), 64));
        } else if (imm == 0) {
            g.xorps(d, d);
        } else {
            withTmpI([&](const Reg64& t) {
                g.mov(t, imm);
                g.movq(d, t);
            });
        }
        return;
    }
    (void)toMem;
    const Address dst = CtxAddr(dispOf(m.to), v128 ? 128 : 64);
    if (fromReg) {
        if (v128) g.movups(dst, X(regOf(m.from)));
        else g.movsd(dst, X(regOf(m.from)));
    } else if (fromMem) {
        if (m.from == m.to) return;
        const int32_t sd = dispOf(m.from);
        if (v128) {
            withTmpV([&](const Xmm& t) {
                g.movups(t, CtxAddr(sd, 128));
                g.movups(dst, t);
            });
        } else {
            withTmpI([&](const Reg64& t) {
                g.mov(t, CtxAddr(sd, 64));
                g.mov(dst, t);
            });
        }
    } else {
        withTmpI([&](const Reg64& t) {
            g.mov(t, imm);
            g.mov(dst, t);
        });
    }
}

void Emitter::EmitEdge(BlockId from, uint32_t succ) {
    const EdgeMoves* e = a_.FindEdge(from, succ);
    if (!e) return;
    const uint32_t before = Pos();
    uint32_t freeI = kAllocIntMask & ~static_cast<uint32_t>(e->live.intRegs);
    uint32_t freeV = 0xFFFFu & ~static_cast<uint32_t>(e->live.vecRegs);
    auto pickFrom = [](uint32_t& mask, const int* order, int n) -> int {
        for (int i = 0; i < n; ++i) {
            if (mask & (1u << order[i])) {
                mask &= ~(1u << order[i]);
                return order[i];
            }
        }
        return -1;
    };
    static constexpr int kIntOrd[13] = {kR11, kRax, kRcx, kRdx, kR10, kR9, kR8, kRdi, kRsi, kR14, kR13, kR12, kRbp};
    static constexpr int kVecOrd[16] = {15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
    const int scratchI = pickFrom(freeI, kIntOrd, 13);
    const int tmpI = pickFrom(freeI, kIntOrd, 13);
    const int scratchV = pickFrom(freeV, kVecOrd, 16);
    const int tmpV = pickFrom(freeV, kVecOrd, 16);
    for (uint32_t i = 0; i < e->count; ++i) EmitMove(a_.moves[e->first + i], scratchI, tmpI, scratchV, tmpV);
    // Counted apart from the terminator that emits them (subtracted back there by the caller's measurement).
    if (cfg_.byteStats) {
        (*cfg_.byteStats)[kStatEdgeMoves] += Pos() - before;
        edgeBytes_ += Pos() - before;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// C calls. Frame: [rsp, +argArea) shadow space and stack arguments (Win64), then the saved caller-saved registers.

Emitter::CallFrame Emitter::BeginCall(ValueId at, bool save, uint32_t stackArgs) {
    CallFrame fr;
    if (save && at < a_.liveAcross.size()) {
        fr.intSaved = a_.liveAcross[at].intRegs & t_.intCallerSaved;
        fr.vecSaved = a_.liveAcross[at].vecRegs & t_.vecCallerSaved;
    }
    const uint32_t argArea = kShadowBytes + 8 * stackArgs;
    const uint32_t nInt = static_cast<uint32_t>(std::popcount(fr.intSaved));
    const uint32_t nVec = static_cast<uint32_t>(std::popcount(fr.vecSaved));
    fr.saveBase = static_cast<uint32_t>(AlignUp(argArea, 16));
    fr.bytes = static_cast<uint32_t>(AlignUp(fr.saveBase + 16 * nVec + 8 * nInt, 16));
    if (fr.bytes) g.sub(rsp, fr.bytes);
    uint32_t off = fr.saveBase;
    for (int r = 0; r < 16; ++r)
        if ((fr.vecSaved >> r) & 1) {
            g.movups(xword[rsp + off], X(r));
            off += 16;
        }
    for (int r = 0; r < 16; ++r)
        if ((fr.intSaved >> r) & 1) {
            g.mov(qword[rsp + off], R64(r));
            off += 8;
        }
    return fr;
}

void Emitter::EndCall(const CallFrame& fr) {
    uint32_t off = fr.saveBase;
    for (int r = 0; r < 16; ++r)
        if ((fr.vecSaved >> r) & 1) {
            g.movups(X(r), xword[rsp + off]);
            off += 16;
        }
    for (int r = 0; r < 16; ++r)
        if ((fr.intSaved >> r) & 1) {
            g.mov(R64(r), qword[rsp + off]);
            off += 8;
        }
    if (fr.bytes) g.add(rsp, fr.bytes);
}

void Emitter::SetIntArgs(const Arg* args, uint32_t n, const CallFrame& fr) {
    const uint32_t nRegs = kWin64 ? 4 : 6;
    auto argReg = [&](uint32_t i) { return kWin64 ? kArgRegsWin[i] : kArgRegsSysV[i]; };
    auto emitOne = [&](const Reg64& dst, const Arg& a, int srcOverride) {
        switch (a.kind) {
            case ArgKind::Value:
                if (srcOverride >= 0) {
                    if (TypeOf(a.v) == Type::I64) g.mov(dst, R64(srcOverride));
                    else g.mov(dst.cvt32(), R32(srcOverride));
                } else {
                    LoadI(dst, a.v);
                }
                break;
            case ArgKind::State: g.lea(dst, ptr[rbx - abi::kCtxBiasX64]); break;
            case ArgKind::ThunkArea: g.lea(dst, ptr[rbx + kThunkArgsDisp + static_cast<int32_t>(a.imm)]); break;
            case ArgKind::Imm: g.mov(dst, a.imm); break;
        }
    };
    // Collect register-arg sources so stack-arg / cycle temporaries never clobber a pending source.
    uint32_t srcMask = 0;
    for (uint32_t i = 0; i < n && i < nRegs; ++i) {
        if (args[i].kind == ArgKind::Value) {
            const Location& l = a_.loc[args[i].v];
            if (l.kind == LocKind::Int) srcMask |= 1u << l.reg;
        }
    }
    auto pickCallerScratch = [&](uint32_t avoid) -> int {
        static constexpr int kPref[3] = {kR11, kRax, kR10};
        for (int r : kPref)
            if (!(avoid & (1u << r))) return r;
        for (uint32_t m = static_cast<uint32_t>(t_.intCallerSaved) & ~avoid; m; m &= m - 1)
            return std::countr_zero(m);
        return -1;
    };
    // Stack arguments first (they only read sources).
    for (uint32_t i = nRegs; i < n; ++i) {
        const int tmp = pickCallerScratch(srcMask);
        if (tmp >= 0) {
            emitOne(R64(tmp), args[i], -1);
            g.mov(qword[rsp + kShadowBytes + 8 * (i - nRegs)], R64(tmp));
        } else {
            g.mov(CtxAddr(kTempIntDisp, 64), rax);
            emitOne(rax, args[i], -1);
            g.mov(qword[rsp + kShadowBytes + 8 * (i - nRegs)], rax);
            g.mov(rax, CtxAddr(kTempIntDisp, 64));
        }
    }
    (void)fr;
    struct Pending {
        int dst;
        const Arg* arg;
        int src;  // source register for a Value in a register, else -1
    };
    Pending pend[6];
    uint32_t np = 0;
    for (uint32_t i = 0; i < n && i < nRegs; ++i) {
        int src = -1;
        if (args[i].kind == ArgKind::Value) {
            const Location& l = a_.loc[args[i].v];
            if (l.kind == LocKind::Int) src = l.reg;
        }
        pend[np++] = Pending{argReg(i).getIdx(), &args[i], src};
    }
    while (np) {
        uint32_t pick = np;
        for (uint32_t i = 0; i < np && pick == np; ++i) {
            bool blocked = false;
            for (uint32_t j = 0; j < np; ++j)
                if (j != i && pend[j].src == pend[i].dst) blocked = true;
            if (!blocked) pick = i;
        }
        if (pick == np) {
            // A cycle of register moves: park one source in a free caller-saved scratch register.
            uint32_t busy = 0;
            for (uint32_t j = 0; j < np; ++j) {
                if (pend[j].src >= 0) busy |= 1u << pend[j].src;
                busy |= 1u << pend[j].dst;
            }
            const int tmp = pickCallerScratch(busy);
            const int s = pend[0].src;
            if (tmp >= 0) {
                g.mov(R64(tmp), R64(s));
                for (uint32_t j = 0; j < np; ++j)
                    if (pend[j].src == s) pend[j].src = tmp;
            } else {
                // Every caller-saved reg is part of pending moves; use a swap on the cycle edge directly.
                const int d = pend[0].dst;
                g.xchg(R64(s), R64(d));
                for (uint32_t j = 0; j < np; ++j) {
                    if (pend[j].src == s) pend[j].src = d;
                    else if (pend[j].src == d) pend[j].src = s;
                }
            }
            continue;
        }
        const Pending p = pend[pick];
        if (!(p.src == p.dst)) emitOne(R64(p.dst), *p.arg, p.src);
        else if (p.arg->kind == ArgKind::Value && TypeOf(p.arg->v) != Type::I64) g.mov(R32(p.dst), R32(p.dst));
        pend[pick] = pend[--np];
    }
}

void Emitter::CallThunkF64(ValueId v, const Xmm& out) {
    const Inst& in = f_.insts[v];
    const OpInfo& info = GetOpInfo(in.op);
    const CallFrame fr = BeginCall(v, !t_.IsCall(in.op), 0);
    const ValueId ops[3] = {in.a, in.b, in.c};
    // Parallel copy ops[0..numOperands-1] into xmm0..xmm(n-1). BeginCall already saved live caller-saved XMMs & rax.
    struct VPend {
        int dst;
        ValueId val;
        int src;
    };
    VPend pend[3];
    uint32_t np = 0;
    for (uint32_t k = 0; k < info.numOperands; ++k) {
        const Src s = Get(ops[k]);
        pend[np++] = {static_cast<int>(k), ops[k], s.kind == SrcKind::Reg ? static_cast<int>(s.reg) : -1};
    }
    while (np) {
        uint32_t pick = np;
        for (uint32_t i = 0; i < np && pick == np; ++i) {
            bool blocked = false;
            for (uint32_t j = 0; j < np; ++j)
                if (j != i && pend[j].src == pend[i].dst) blocked = true;
            if (!blocked) pick = i;
        }
        if (pick == np) {
            // Break cycle using a caller-saved XMM (xmm3..xmm5 are caller-saved on both SysV and Win64).
            uint32_t busy = 0;
            for (uint32_t j = 0; j < np; ++j) {
                if (pend[j].src >= 0) busy |= 1u << pend[j].src;
                busy |= 1u << pend[j].dst;
            }
            int tmp = 3;
            while (busy & (1u << tmp)) ++tmp;
            const int s = pend[0].src;
            g.movapd(X(tmp), X(s));
            for (uint32_t j = 0; j < np; ++j)
                if (pend[j].src == s) pend[j].src = tmp;
            continue;
        }
        const VPend p = pend[pick];
        if (p.src >= 0) {
            if (p.src != p.dst) g.movapd(X(p.dst), X(p.src));
        } else {
            const Src s = Get(p.val);
            if (s.kind == SrcKind::Mem) {
                g.movsd(X(p.dst), CtxAddr(s.disp, 64));
            } else if (s.imm == 0) {
                g.xorps(X(p.dst), X(p.dst));
            } else {
                g.mov(rax, s.imm);
                g.movq(X(p.dst), rax);
            }
        }
        pend[pick] = pend[--np];
    }
    const F64Thunk fn = F64ThunkFor(in.op);
    CallAbs(reinterpret_cast<const void*>(fn));
    if ((fr.vecSaved >> out.getIdx()) & 1) {
        g.movsd(qword[rbx + kThunkArgsDisp + 48], xmm0);
        EndCall(fr);
        g.movsd(out, qword[rbx + kThunkArgsDisp + 48]);
    } else {
        if (out.getIdx() != 0) g.movapd(out, xmm0);
        EndCall(fr);
    }
}

void Emitter::CallThunkPair(ValueId v, const Xmm& out) {
    const Inst& in = f_.insts[v];
    const OpInfo& info = GetOpInfo(in.op);
    const ValueId ops[3] = {in.a, in.b, in.c};
    const CallFrame fr = BeginCall(v, !t_.IsCall(in.op), 0);
    // Copy register operands first so using xmm0 for memory/imm operands cannot clobber a later operand in xmm0.
    for (uint32_t k = 0; k < info.numOperands; ++k) {
        const Src s = Get(ops[k]);
        if (s.kind == SrcKind::Reg) g.movups(xword[rbx + kThunkArgsDisp + static_cast<int32_t>(16 * k)], X(s.reg));
    }
    for (uint32_t k = 0; k < info.numOperands; ++k) {
        const Src s = Get(ops[k]);
        if (s.kind == SrcKind::Reg) continue;
        const Address dst = xword[rbx + kThunkArgsDisp + static_cast<int32_t>(16 * k)];
        if (s.kind == SrcKind::Mem) {
            g.movups(xmm0, CtxAddr(s.disp, 128));
            g.movups(dst, xmm0);
        } else {
            if (s.imm == 0) g.xorps(xmm0, xmm0);
            else {
                g.mov(rax, s.imm);
                g.movq(xmm0, rax);
            }
            g.movups(dst, xmm0);
        }
    }
    const Arg args[4] = {{ArgKind::ThunkArea, kNoValue, 48}, {ArgKind::ThunkArea, kNoValue, 0},
                         {ArgKind::ThunkArea, kNoValue, 16}, {ArgKind::ThunkArea, kNoValue, 32}};
    SetIntArgs(args, 4, fr);
    const PairThunk fn = PairThunkFor(in.op);
    CallAbs(reinterpret_cast<const void*>(fn));
    EndCall(fr);
    g.movups(out, xword[rbx + kThunkArgsDisp + 48]);
}

// ---------------------------------------------------------------------------------------------------------------
// Control flow

void Emitter::JumpTo(BlockId target, BlockId next) {
    if (target != next) g.jmp(labels_[target]);
}

void Emitter::HostExit(uint32_t reason, uint32_t pc) {
    g.mov(qword[rbx + SlotDisp(abi::kSlotExitReason)], reason);
    g.mov(dword[rbx + Disp(offsetof(State, pc))], pc);
    g.mov(eax, abi::kStatusHostExit);
    JmpCode(env_.stubs.exitStub);
}

void Emitter::EmitBranch(ValueId v, BlockId b, BlockId next) {
    const Inst& in = f_.insts[v];
    const BlockId t = static_cast<BlockId>(in.imm & 0xFFFFFFFFu), fl = static_cast<BlockId>(in.imm >> 32);
    auto staticEdge = [&](bool taken) {
        EmitEdge(b, taken ? 0 : 1);
        JumpTo(taken ? t : fl, next);
    };
    const EdgeMoves* mt = a_.FindEdge(b, 0);
    const EdgeMoves* mf = a_.FindEdge(b, 1);
    auto edgeStub = [&](uint32_t succ, BlockId target) -> Label& {
        Label& stub = NewLabel();
        HotStub([this, &stub, b, succ, target] {
            g.L(stub);
            EmitEdge(b, succ);
            g.jmp(labels_[target]);
        });
        return stub;
    };
    // Fused RegionValid -> Branch: test validity byte (and dispatch entry for poll) directly without materializing a GPR.
    if ((in.flags & kFlagFusedCmp) && f_.insts[in.a].op == Op::RegionValid) {
        const bool poll = (f_.insts[in.a].imm & 1) != 0;
        if (!poll) {
            g.cmp(byte[rip], 0);
            FixData(env_.validityData, 1);
            RestoreInstTemps();
            if (t == next && !mt && t != fl) {
                Jcc(g, kE, mf ? edgeStub(1, fl) : labels_[fl]);
                return;
            }
            if (mt && !mf && t != fl) {
                Jcc(g, kE, labels_[fl]);
                EmitEdge(b, 0);
                JumpTo(t, next);
                return;
            }
            Jcc(g, kNe, mt ? edgeStub(0, t) : labels_[t]);
            EmitEdge(b, 1);
            JumpTo(fl, next);
            return;
        }
        // Poll: jump to fl on either validity == 0 or dispatch entry == 0; fall through to t.
        Label& flTarget = mf ? edgeStub(1, fl) : labels_[fl];
        g.cmp(byte[rip], 0);
        FixData(env_.validityData, 1);
        g.je(flTarget);
        g.cmp(dword[r15 + static_cast<int32_t>(static_cast<int64_t>(f_.entryPc & 0x3FFFFFFCu) +
                                               layout::kDispatchOffset)],
              0);
        g.je(flTarget);
        RestoreInstTemps();
        EmitEdge(b, 0);
        JumpTo(t, next);
        return;
    }

    int cc = kNe;
    bool fpEq = false;  // CmpF/PsCmp EQ: requires ZF=1 && PF=0 (unordered sets ZF=1, PF=1)
    if ((in.flags & kFlagFusedCmp) && f_.insts[in.a].op == Op::CrBit) {
        const Inst& bit = f_.insts[in.a];
        const Inst& cmp = f_.insts[bit.a];
        const uint32_t crBit = static_cast<uint32_t>(bit.imm & 3);
        if (cmp.op == Op::CmpF || cmp.op == Op::PsCmp0 || cmp.op == Op::PsCmp1) {
            const bool hi = cmp.op == Op::PsCmp1;
            // For LT (bit 0), swap operands so ucomisd(b, a) sets CF=0 && ZF=0 (kA) iff a < b && ordered.
            const bool swapOp = crBit == 0;
            const ValueId lhsV = swapOp ? cmp.b : cmp.a;
            const ValueId rhsV = swapOp ? cmp.a : cmp.b;
            Xmm lhs = Xmm(0);
            {
                const Src s = Get(lhsV);
                if (s.kind == SrcKind::Reg && !hi) {
                    lhs = X(s.reg);
                } else if (s.kind == SrcKind::Reg) {
                    lhs = TakeV();
                    g.movhlps(lhs, X(s.reg));
                } else if (s.kind == SrcKind::Mem) {
                    lhs = TakeV();
                    g.movsd(lhs, CtxAddr(s.disp + (hi ? 8 : 0), 64));
                } else {
                    lhs = TakeV();
                    MaterializeF64(lhs, s.imm);
                }
            }
            const Src sr = Get(rhsV);
            if (sr.kind == SrcKind::Reg && !hi) {
                g.ucomisd(lhs, X(sr.reg));
            } else if (sr.kind == SrcKind::Reg) {
                const Xmm rt = TakeV();
                g.movhlps(rt, X(sr.reg));
                g.ucomisd(lhs, rt);
            } else if (sr.kind == SrcKind::Mem) {
                g.ucomisd(lhs, CtxAddr(sr.disp + (hi ? 8 : 0), 64));
            } else {
                const Xmm rt = TakeV();
                MaterializeF64(rt, sr.imm);
                g.ucomisd(lhs, rt);
            }
            switch (crBit) {
                case 0: cc = kA; break;  // swapped: b > a && ordered
                case 1: cc = kA; break;  // a > b && ordered
                case 2:
                    cc = kE;
                    fpEq = true;
                    break;
                default: cc = kP; break;  // unordered (SO)
            }
        } else if ((f_.insts[cmp.a].flags & kFlagFusedCmp) && f_.insts[cmp.a].op == Op::And) {
            const Inst& an = f_.insts[cmp.a];
            const Src sa = Get(an.a), sb = Get(an.b);
            if (sa.kind == SrcKind::Imm && sb.kind == SrcKind::Imm) {
                staticEdge(((sa.imm & sb.imm) & 0xFFFFFFFFu) == 0);
                return;
            }
            if (sa.kind == SrcKind::Reg) {
                if (sb.kind == SrcKind::Reg) g.test(R32(sa.reg), R32(sb.reg));
                else if (sb.kind == SrcKind::Imm) g.test(R32(sa.reg), static_cast<uint32_t>(sb.imm));
                else g.test(CtxAddr(sb.disp, 32), R32(sa.reg));
            } else if (sb.kind == SrcKind::Reg) {
                if (sa.kind == SrcKind::Imm) g.test(R32(sb.reg), static_cast<uint32_t>(sa.imm));
                else g.test(CtxAddr(sa.disp, 32), R32(sb.reg));
            } else if (sa.kind == SrcKind::Mem && sb.kind == SrcKind::Imm) {
                g.test(CtxAddr(sa.disp, 32), static_cast<uint32_t>(sb.imm));
            } else if (sb.kind == SrcKind::Mem && sa.kind == SrcKind::Imm) {
                g.test(CtxAddr(sb.disp, 32), static_cast<uint32_t>(sa.imm));
            } else {
                const Reg64 tr = TakeI();
                LoadI(tr, an.a);
                g.test(CtxAddr(sb.disp, 32), tr.cvt32());
            }
            cc = kE;
        } else {
            const Src sa = Get(cmp.a), sb = Get(cmp.b);
            if (sa.kind == SrcKind::Imm && sb.kind == SrcKind::Imm) {
                const uint64_t crv = EvalPure(cmp.op, sa.imm, sb.imm, 0, 0);
                staticEdge(EvalPure(Op::CrBit, crv, 0, 0, bit.imm) != 0);
                return;
            }
            const bool sgn = cmp.op == Op::CmpS;
            if (sa.kind == SrcKind::Reg) {
                AluOp(Alu::Cmp, R64(sa.reg), 32, cmp.b);
            } else if (sa.kind == SrcKind::Mem && sb.kind != SrcKind::Mem) {
                if (sb.kind == SrcKind::Reg) g.cmp(CtxAddr(sa.disp, 32), R32(sb.reg));
                else g.cmp(CtxAddr(sa.disp, 32), static_cast<uint32_t>(sb.imm));
            } else {
                const Reg64 tr = TakeI();
                LoadI(tr, cmp.a);
                AluOp(Alu::Cmp, tr, 32, cmp.b);
            }
            switch (crBit) {
                case 0: cc = sgn ? kL : kB; break;
                case 1: cc = sgn ? kG : kA; break;
                case 2: cc = kE; break;
                default: cc = sgn ? kL : kB; break;  // SO of a compare is its sign (cr.h)
            }
        }
    } else {
        const Src s = Get(in.a);
        if (s.kind == SrcKind::Imm) {
            staticEdge(static_cast<uint32_t>(s.imm) != 0);
            return;
        }
        CmpZero(in.a, 32);
        cc = kNe;
    }
    RestoreInstTemps();  // mov reg, mem / movups preserves EFLAGS
    if (fpEq) {
        if (t == next && !mt && t != fl) {
            Label& flTarget = mf ? edgeStub(1, fl) : labels_[fl];
            g.jp(flTarget);
            g.jne(flTarget);
            return;
        }
        if (mt && !mf && t != fl) {
            g.jp(labels_[fl]);
            g.jne(labels_[fl]);
            EmitEdge(b, 0);
            JumpTo(t, next);
            return;
        }
        Label& skip = NewLabel();
        g.jp(skip);
        g.je(mt ? edgeStub(0, t) : labels_[t]);
        g.L(skip);
        EmitEdge(b, 1);
        JumpTo(fl, next);
        return;
    }
    if (t == next && !mt && t != fl) {
        Jcc(g, cc ^ 1, mf ? edgeStub(1, fl) : labels_[fl]);
        return;
    }
    if (mt && !mf && t != fl) {
        // Only the taken edge has moves: invert, so they run inline on the fall-through path instead of in a cold
        // stub that jumps back (saves the stub's jump, and a jump to fl unless fl comes next).
        Jcc(g, cc ^ 1, labels_[fl]);
        EmitEdge(b, 0);
        JumpTo(t, next);
        return;
    }
    Jcc(g, cc, mt ? edgeStub(0, t) : labels_[t]);
    EmitEdge(b, 1);
    JumpTo(fl, next);
}

void Emitter::LoadTargetEax(ValueId v) {
    LoadI(rax, v);
    if (!WordAligned(f_, v)) g.and_(eax, ~3u);  // NPC is word aligned at every dispatch (jit_abi.h)
}

void Emitter::EmitCallTerm(ValueId v, BlockId next) {
    const Inst& in = f_.insts[v];
    const bool indirect = in.op == Op::CallIndirect;
    const uint32_t target = static_cast<uint32_t>(in.imm);
    const uint32_t retPc = indirect ? static_cast<uint32_t>(in.imm) : static_cast<uint32_t>(in.imm >> 32);
    const BlockId cont = indirect ? in.b : in.a;
    if (!indirect && !guest::IsFetchable(target)) {
        // A call to a pc that cannot be fetched (LR is already stored): the fetch exit, decided now (jit_abi.h).
        HostExit(static_cast<uint32_t>(ExitReason::Invalid), target);
        return;
    }
    Label& stale = NewLabel();
    // NPC = the target first, so the depth-guard reset / compile stub / hook stub see the called pc in eax.
    if (indirect) LoadTargetEax(in.a);
    else g.mov(eax, target);
    if (!stackCheckedAtEntry_) {
        g.cmp(rsp, qword[rbx + SlotDisp(abi::kSlotStackLimit)]);
        JccCode(kBe, Helper(kStubReset));
    }
    if (indirect) {
        TableTargetEax();
        g.push(retPc);
        g.call(rdx);
    } else if (env_.linkSlot != nullptr) {
        const uint32_t canon = guest::Canonical(target);
        const uint32_t slot = env_.linkSlot(env_.linkSlotUser, canon);
        if (slot == ExecMemory::kNoSpace) {
            failed_ = true;
            error_ = "x64: data arena full";
            return;
        }
        g.push(retPc);
        g.call(qword[rip]);
        const uint32_t nextPos = Pos();
        const uint32_t field = nextPos - 4;
        fixups.push_back({field, nextPos, true, slot, inCold});
        relocs.push_back({field, canon, RelocKind::LinkSlotRel32, inCold, 4});
    } else {
        g.mov(ecx, dword[r15 + static_cast<int32_t>(static_cast<int64_t>(target & 0x3FFFFFFCu) +
                                                     layout::kDispatchOffset)]);
        LeaCode(rdx, 0);
        g.add(rdx, rcx);
        g.push(retPc);
        g.call(rdx);
    }
    g.cmp(byte[rip], 0);
    FixData(env_.validityData, 1);
    JccCold(kE, stale);
    JumpTo(cont, next);
    Cold([this, &stale, retPc] {
        g.L(stale);
        g.mov(eax, retPc);
        JmpCode(Helper(kStubDispatch));
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Instructions

void Emitter::EmitInst(ValueId v, BlockId b, BlockId next) {
    const Inst& in = f_.insts[v];
    BeginInstTemps(v, b);
    switch (in.op) {
        case Op::ConstI32:
        case Op::ConstI64: {
            const Reg64 r = Res(v);
            if (in.type == Type::I64) g.mov(r, in.imm);
            else g.mov(r.cvt32(), static_cast<uint32_t>(in.imm));
            Done(v, r);
            return;
        }
        case Op::ConstF64: {
            const Xmm w = VRes(v);
            MaterializeF64(w, in.imm);
            VDone(v, w);
            return;
        }
        case Op::LoadReg: {
            const Reg reg = static_cast<Reg>(in.imm);
            const int32_t d = Disp(RegStateOffset(reg));
            const uint32_t size = RegStateSize(reg);
            if (size == 16) {
                const Xmm w = VRes(v);
                g.movups(w, xword[rbx + d]);
                VDone(v, w);
                return;
            }
            const Reg64 r = Res(v);
            if (size == 1) g.movzx(r.cvt32(), byte[rbx + d]);
            else if (size == 4) g.mov(r.cvt32(), dword[rbx + d]);
            else g.mov(r, qword[rbx + d]);
            Done(v, r);
            return;
        }
        case Op::StoreReg: {
            const Reg reg = static_cast<Reg>(in.imm);
            if (const uint32_t gn = static_cast<uint32_t>(reg) - static_cast<uint32_t>(Reg::Gqr0); gn < 8) {
                EmitGqrStore(v, gn);  // the store plus the GQR table check (jit_abi.h)
                return;
            }
            if (reg == GprReg(2) || reg == GprReg(13)) {
                EmitGqrStore(v, reg == GprReg(2) ? 8u : 9u);  // SDA base table check
                return;
            }
            const int32_t d = Disp(RegStateOffset(reg));
            const uint32_t size = RegStateSize(reg);
            // A value homed in this register's field is already there (regalloc.h StateRemat).
            if (a_.loc[in.a].kind == LocKind::StateRemat && a_.loc[in.a].slot == in.imm) return;
            const Src s = Get(in.a);
            if (size == 16) {
                if (s.kind == SrcKind::Reg) {
                    g.movups(xword[rbx + d], X(s.reg));
                } else {
                    const Xmm t = TakeV();
                    LoadV(t, in.a);
                    g.movups(xword[rbx + d], t);
                }
                return;
            }
            if (s.kind == SrcKind::Imm) {
                if (size == 1) g.mov(byte[rbx + d], static_cast<uint32_t>(s.imm & 0xFF));
                else if (size == 4) g.mov(dword[rbx + d], static_cast<uint32_t>(s.imm));
                else if (FitsS32(s.imm)) g.mov(qword[rbx + d], static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(s.imm))));
                else {
                    const Reg64 t = TakeI();
                    g.mov(t, s.imm);
                    g.mov(qword[rbx + d], t);
                }
                return;
            }
            const Reg64 r = InReg(in.a);
            if (size == 1) g.mov(byte[rbx + d], R8(r.getIdx()));
            else if (size == 4) g.mov(dword[rbx + d], r.cvt32());
            else g.mov(qword[rbx + d], r);
            return;
        }
        case Op::Select: EmitSelect(v); return;
        case Op::ZExt:
        case Op::Trunc: {
            const Reg64 r = Res(v);
            const Src s = Get(in.a);
            if (s.kind == SrcKind::Reg) g.mov(r.cvt32(), R32(s.reg));
            else if (s.kind == SrcKind::Mem) g.mov(r.cvt32(), CtxAddr(s.disp, 32));
            else g.mov(r.cvt32(), static_cast<uint32_t>(s.imm));
            Done(v, r);
            return;
        }
        case Op::BitsToF64: {
            const Xmm w = VRes(v);
            const Src s = Get(in.a);
            if (s.kind == SrcKind::Reg) g.movq(w, R64(s.reg));
            else if (s.kind == SrcKind::Mem) g.movsd(w, CtxAddr(s.disp, 64));
            else MaterializeF64(w, s.imm);
            VDone(v, w);
            return;
        }
        case Op::F64ToBits: {
            const Reg64 r = Res(v);
            const Src s = Get(in.a);
            if (s.kind == SrcKind::Reg) g.movq(r, X(s.reg));
            else if (s.kind == SrcKind::Mem) g.mov(r, CtxAddr(s.disp, 64));
            else g.mov(r, s.imm);
            Done(v, r);
            return;
        }
        case Op::Load8: case Op::Load16: case Op::Load16S: case Op::Load32: case Op::Load64:
        case Op::LoadRev16: case Op::LoadRev32: case Op::LoadRev64:
            if (in.flags & kFlagGuarded) EmitGLoad(v);
            else EmitLoad(v);
            return;
        case Op::Store8: case Op::Store16: case Op::Store32: case Op::Store64: case Op::StoreRev16:
        case Op::StoreRev32: case Op::StoreRev64:
            if (in.flags & kFlagGuarded) EmitGStore(v);
            else EmitStore(v);
            return;
        case Op::Dcbz: EmitDcbz(v); return;
        case Op::StoreGuard: EmitStoreGuard(v); return;
        case Op::LoadGuard: EmitLoadGuard(v); return;
        case Op::RegionValid: {  // the validity byte (as a call's return checks it); a poll: and the region's entry
            const Reg64 r = Res(v);
            if (!(in.imm & 1)) {
                g.movzx(r.cvt32(), byte[rip]);
                FixData(env_.validityData);
            } else {  // still published (RequestStop unpublishes every entry, as invalidation does this region's)
                Label& done = NewLabel();
                g.xor_(r.cvt32(), r.cvt32());
                g.cmp(byte[rip], 0);
                FixData(env_.validityData, 1);
                g.je(done);
                g.cmp(dword[r15 + static_cast<int32_t>(static_cast<int64_t>(f_.entryPc & 0x3FFFFFFCu) +
                                                       layout::kDispatchOffset)],
                      0);
                g.setne(R8(r.getIdx()));
                g.L(done);
            }
            Done(v, r);
            return;
        }
        case Op::Icbi:
        case Op::DcbFlush: {
            Label& cold = NewLabel();
            Label& done = NewLabel();
            const Reg64 t = TakeI();
            Canon(t.cvt32(), in.a, kMask);
            g.shr(t.cvt32(), 12);
            g.test(byte[r15 + t + kPolicy], layout::kPolicyCode);
            JccCold(kNe, cold);
            g.L(done);
            Cold([this, &cold, &done, v] {
                const Inst& ci = f_.insts[v];
                g.L(cold);
                const CallFrame fr = BeginCall(v, !t_.IsCall(ci.op), 0);
                const Arg args[2] = {{ArgKind::State}, {ArgKind::Value, ci.a}};
                SetIntArgs(args, 2, fr);
                CallAbs(reinterpret_cast<const void*>(&PoyoThunkInvalidate));
                EndCall(fr);
                JmpHot(done);
            });
            return;
        }
        case Op::PsqLoadK:
        case Op::PsqLoad: EmitPsqLoadNative(v); return;  // x64_emit_psq.cpp
        case Op::PsqStoreK:
        case Op::PsqStore: EmitPsqStoreNative(v); return;
        case Op::PsqUnpackF64:
        case Op::PsqUnpackF32: EmitPsqUnpack(v); return;
        case Op::PsqPackF64:
        case Op::PsqPackF32: EmitPsqPack(v); return;
        case Op::SyncFpEnv: {
            const CallFrame fr = BeginCall(v, !t_.IsCall(in.op), 0);
            const Arg args[1] = {{ArgKind::Value, in.a}};
            SetIntArgs(args, 1, fr);
            CallAbs(reinterpret_cast<const void*>(&PoyoThunkSyncFpEnv));
            EndCall(fr);
            return;
        }
        case Op::CallHelper: EmitHelper(v); return;
        case Op::Interp: EmitInterp(v); return;
        case Op::Jump:
            EmitEdge(b, 0);
            JumpTo(static_cast<BlockId>(in.imm), next);
            return;
        case Op::Branch: EmitBranch(v, b, next); return;
        case Op::Exit:
            if (guest::IsFetchable(static_cast<uint32_t>(in.imm)))
                DispatchStatic(static_cast<uint32_t>(in.imm));
            else  // the fetch exit, decided now (jit_abi.h)
                HostExit(static_cast<uint32_t>(ExitReason::Invalid), static_cast<uint32_t>(in.imm));
            return;
        case Op::ExitIndirect:
            LoadTargetEax(in.a);
            DispatchEax();
            return;
        case Op::Return:
            LoadTargetEax(in.a);
            g.cmp(eax, dword[rsp + 8]);
            JccCode(kNe, Helper(kStubDispatch));  // mismatch: dispatch on LR (the stale frame stays)
            g.ret(8);
            return;
        case Op::Call:
        case Op::CallIndirect: EmitCallTerm(v, next); return;
        case Op::HostExit: HostExit(static_cast<uint32_t>(in.imm & 0xFF), static_cast<uint32_t>(in.imm >> 32)); return;
        default: break;
    }
    if (EmitInt(v)) return;
    if (EmitFp(v)) return;
    failed_ = true;
    char buf[96];
    std::snprintf(buf, sizeof buf, "x64: unsupported op %s", OpName(in.op));
    error_ = buf;
}

void Emitter::EmitSelect(ValueId v) {
    const Inst& in = f_.insts[v];
    const Src c = Get(in.a);
    if (ClassOf(in.type) == RegClass::Int) {
        const bool wide = in.type == Type::I64;
        const Reg64 r = Res(v);
        if (c.kind == SrcKind::Imm) {
            LoadI(r, static_cast<uint32_t>(c.imm) ? in.b : in.c);
            Done(v, r);
            return;
        }
        LoadI(r, in.c);
        const Src sb = Get(in.b);
        const Reg64 t = sb.kind == SrcKind::Imm ? TakeI() : rax;  // take before CmpZero so mov doesn't matter
        CmpZero(in.a, 32);
        if (sb.kind == SrcKind::Reg) {
            if (wide) g.cmovnz(r, R64(sb.reg));
            else g.cmovnz(r.cvt32(), R32(sb.reg));
        } else if (sb.kind == SrcKind::Mem) {
            if (wide) g.cmovnz(r, CtxAddr(sb.disp, 64));
            else g.cmovnz(r.cvt32(), CtxAddr(sb.disp, 32));
        } else {
            // Flags are live: materialize without touching them (mov does not change flags).
            if (wide) g.mov(t, sb.imm);
            else g.mov(t.cvt32(), static_cast<uint32_t>(sb.imm));
            if (wide) g.cmovnz(r, t);
            else g.cmovnz(r.cvt32(), t.cvt32());
        }
        Done(v, r);
        return;
    }
    const Xmm w = VRes(v);
    if (c.kind == SrcKind::Imm) {
        LoadV(w, static_cast<uint32_t>(c.imm) ? in.b : in.c);
        VDone(v, w);
        return;
    }
    Label& useC = NewLabel();
    Label& done = NewLabel();
    CmpZero(in.a, 32);
    g.jz(useC, CodeWriter::T_SHORT);
    LoadV(w, in.b);
    g.jmp(done, CodeWriter::T_SHORT);
    g.L(useC);
    LoadV(w, in.c);
    g.L(done);
    VDone(v, w);
}

void Emitter::EmitHelper(ValueId v) {
    const Inst& in = f_.insts[v];
    const uint32_t stackArgs = kWin64 ? 1 : 0;
    const CallFrame fr = BeginCall(v, !t_.IsCall(in.op), stackArgs);
    Arg args[5] = {{ArgKind::State}, {ArgKind::Imm, kNoValue, in.imm}, {ArgKind::Imm}, {ArgKind::Imm}, {ArgKind::Imm}};
    const ValueId ops[3] = {in.a, in.b, in.c};
    for (int k = 0; k < 3; ++k)
        if (ops[k] != kNoValue) args[2 + k] = Arg{ArgKind::Value, ops[k]};
    SetIntArgs(args, 5, fr);
    CallAbs(reinterpret_cast<const void*>(&PoyoThunkHelper));
    const Location& l = a_.loc[v];
    if (in.type != Type::None) {
        if (IsMemLoc(l.kind)) {
            if (in.type == Type::I64) g.mov(CtxAddr(MemDisp(l), 64), rax);
            else g.mov(CtxAddr(MemDisp(l), 32), eax);
            EndCall(fr);
        } else {
            if (l.kind == LocKind::Int) {
                if (in.type == Type::I64) {
                    if (l.reg != 0) g.mov(R64(l.reg), rax);
                } else {
                    g.mov(R32(l.reg), eax);
                }
            }
            EndCall(fr);
        }
    } else {
        EndCall(fr);
    }
}

void Emitter::EmitInterp(ValueId v) {
    const Inst& in = f_.insts[v];
    const CallFrame fr = BeginCall(v, !t_.IsCall(in.op), 0);
    const Arg args[3] = {{ArgKind::State},
                         {ArgKind::Imm, kNoValue, in.imm & 0xFFFFFFFFu},
                         {ArgKind::Imm, kNoValue, in.imm >> 32}};
    SetIntArgs(args, 3, fr);
    const void* fn = cfg_.interpThunk ? reinterpret_cast<const void*>(cfg_.interpThunk)
                                      : reinterpret_cast<const void*>(&PoyoThunkInterp);
    CallAbs(fn);
    g.test(eax, eax);
    JccCode(kNe, Helper(kStubInterpExit));
    EndCall(fr);
}

// ---------------------------------------------------------------------------------------------------------------
// Integer ops

bool Emitter::EmitInt(ValueId v) {
    const Inst& in = f_.insts[v];
    const CpuFeatures& cpu = cfg_.features;
    auto simpleBin = [&](Alu op) {
        const Reg64 r = Res(v);
        LoadI(r, in.a);
        AluOp(op, r, 32, in.b);
        Done(v, r);
    };
    auto notResult = [&](const Reg64& r) { g.not_(r.cvt32()); };
    auto flagResult = [&](const Reg64& r, int cc) {
        // r = (cc) ? 1 : 0 from the current flags
        switch (cc) {
            case kB: g.setb(R8(r.getIdx())); break;
            case kO: g.seto(R8(r.getIdx())); break;
            case kE: g.sete(R8(r.getIdx())); break;
            case kNe: g.setne(R8(r.getIdx())); break;
            case kG: g.setg(R8(r.getIdx())); break;
            default: Fatal("x64: flagResult cc");
        }
        g.movzx(r.cvt32(), R8(r.getIdx()));
    };
    switch (in.op) {
        case Op::Add: simpleBin(Alu::Add); return true;
        case Op::Sub: simpleBin(Alu::Sub); return true;
        case Op::And: {
            // movzx r32, r8/r16 is shorter than mov+and when masking to 8 or 16 bits.
            const Src sb = Get(in.b);
            if (sb.kind == SrcKind::Imm && (sb.imm == 0xFFu || sb.imm == 0xFFFFu)) {
                const Src sa = Get(in.a);
                const Reg64 r = Res(v);
                if (sa.kind == SrcKind::Reg) {
                    if (sb.imm == 0xFFu) g.movzx(r.cvt32(), R8(sa.reg));
                    else g.movzx(r.cvt32(), R16(sa.reg));
                    Done(v, r);
                    return true;
                }
                if (sa.kind == SrcKind::Mem) {
                    g.movzx(r.cvt32(), CtxAddr(sa.disp, sb.imm == 0xFFu ? 8 : 16));
                    Done(v, r);
                    return true;
                }
            }
            simpleBin(Alu::And);
            return true;
        }
        case Op::Or: simpleBin(Alu::Or); return true;
        case Op::Xor: simpleBin(Alu::Xor); return true;
        case Op::Mul: simpleBin(Alu::Imul); return true;
        case Op::Nand: {
            const Reg64 r = Res(v);
            LoadI(r, in.a);
            AluOp(Alu::And, r, 32, in.b);
            notResult(r);
            Done(v, r);
            return true;
        }
        case Op::Nor: {
            const Reg64 r = Res(v);
            LoadI(r, in.a);
            AluOp(Alu::Or, r, 32, in.b);
            notResult(r);
            Done(v, r);
            return true;
        }
        case Op::Eqv: {
            const Reg64 r = Res(v);
            LoadI(r, in.a);
            AluOp(Alu::Xor, r, 32, in.b);
            notResult(r);
            Done(v, r);
            return true;
        }
        case Op::AndC:
        case Op::OrC: {
            const Reg64 r = Res(v);
            if (in.op == Op::AndC && cpu.bmi1) {
                const Reg64 bReg = InReg(in.b);
                const Src sa = Get(in.a);
                if (sa.kind == SrcKind::Reg) g.andn(r.cvt32(), bReg.cvt32(), R32(sa.reg));
                else if (sa.kind == SrcKind::Mem) g.andn(r.cvt32(), bReg.cvt32(), CtxAddr(sa.disp, 32));
                else {
                    const Reg64 t = TakeI();
                    LoadI(t, in.a);
                    g.andn(r.cvt32(), bReg.cvt32(), t.cvt32());
                }
            } else {
                LoadI(r, in.b);
                notResult(r);
                AluOp(in.op == Op::AndC ? Alu::And : Alu::Or, r, 32, in.a);
            }
            Done(v, r);
            return true;
        }
        case Op::MulHS:
        case Op::MulHU: {
            const Reg64 r = Res(v);
            const Reg64 t = TakeI();
            const Src sb = Get(in.b);
            if (in.op == Op::MulHS) {
                const Src sa = Get(in.a);
                if (sa.kind == SrcKind::Reg) g.movsxd(r, R32(sa.reg));
                else if (sa.kind == SrcKind::Mem) g.movsxd(r, CtxAddr(sa.disp, 32));
                else g.mov(r, static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(sa.imm))));
                if (sb.kind == SrcKind::Reg) g.movsxd(t, R32(sb.reg));
                else if (sb.kind == SrcKind::Mem) g.movsxd(t, CtxAddr(sb.disp, 32));
                else g.mov(t, static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(sb.imm))));
            } else {
                LoadI(r, in.a);
                LoadI(t, in.b);
            }
            g.imul(r, t);
            g.shr(r, 32);
            Done(v, r);
            return true;
        }
        case Op::DivS:
        case Op::DivU: {
            Label& ovf = NewLabel();
            Label& done = NewLabel();
            LoadI(rax, in.a);
            LoadI(rcx, in.b);
            g.test(ecx, ecx);
            g.jz(ovf, CodeWriter::T_SHORT);
            if (in.op == Op::DivS) {
                Label& ok = NewLabel();
                g.cmp(ecx, -1);
                g.jne(ok, CodeWriter::T_SHORT);
                g.cmp(eax, 0x80000000u);
                g.je(ovf, CodeWriter::T_SHORT);
                g.L(ok);
                g.cdq();
                g.idiv(ecx);
                g.jmp(done, CodeWriter::T_SHORT);
                g.L(ovf);
                g.sar(eax, 31);
            } else {
                g.xor_(edx, edx);
                g.div(ecx);
                g.jmp(done, CodeWriter::T_SHORT);
                g.L(ovf);
                g.xor_(eax, eax);
            }
            g.L(done);
            Done(v, rax);
            return true;
        }
        case Op::Shl:
        case Op::Shr:
        case Op::Sar: {
            const Reg64 r = Res(v);
            if (cpu.bmi2) {
                const Reg64 cnt = InReg(in.b);
                const Src sa = Get(in.a);
                if (in.op == Op::Sar) {
                    if (sa.kind == SrcKind::Reg) g.movsxd(r, R32(sa.reg));
                    else if (sa.kind == SrcKind::Mem) g.movsxd(r, CtxAddr(sa.disp, 32));
                    else g.mov(r, static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(sa.imm))));
                    g.sarx(r, r, cnt);
                    g.mov(r.cvt32(), r.cvt32());
                } else {
                    const Reg64 src = InReg(in.a);
                    if (in.op == Op::Shl) {
                        g.shlx(r, src, cnt);
                        g.mov(r.cvt32(), r.cvt32());
                    } else {
                        g.shrx(r, src, cnt);
                    }
                }
            } else {
                LoadI(rcx, in.b);
                if (in.op == Op::Sar) {
                    const Src sa = Get(in.a);
                    if (sa.kind == SrcKind::Reg) g.movsxd(r, R32(sa.reg));
                    else if (sa.kind == SrcKind::Mem) g.movsxd(r, CtxAddr(sa.disp, 32));
                    else g.mov(r, static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(sa.imm))));
                    g.sar(r, cl);
                    g.mov(r.cvt32(), r.cvt32());
                } else {
                    LoadI(r, in.a);
                    if (in.op == Op::Shl) {
                        g.shl(r, cl);
                        g.mov(r.cvt32(), r.cvt32());
                    } else {
                        g.shr(r, cl);
                    }
                }
            }
            Done(v, r);
            return true;
        }
        case Op::ShlI:
        case Op::ShrI:
        case Op::SarI:
        case Op::RotlI: {
            const Reg64 r = Res(v);
            const uint8_t n = static_cast<uint8_t>(in.imm & 31);
            if (in.op == Op::RotlI && cpu.bmi2 && n) {
                const Src sa = Get(in.a);
                if (sa.kind == SrcKind::Reg) g.rorx(r.cvt32(), R32(sa.reg), static_cast<uint8_t>(32 - n));
                else if (sa.kind == SrcKind::Mem) g.rorx(r.cvt32(), CtxAddr(sa.disp, 32), static_cast<uint8_t>(32 - n));
                else g.mov(r.cvt32(), std::rotl(static_cast<uint32_t>(sa.imm), n));
                Done(v, r);
                return true;
            }
            LoadI(r, in.a);
            if (n) {
                switch (in.op) {
                    case Op::ShlI: g.shl(r.cvt32(), n); break;
                    case Op::ShrI: g.shr(r.cvt32(), n); break;
                    case Op::SarI: g.sar(r.cvt32(), n); break;
                    default: g.rol(r.cvt32(), n); break;
                }
            }
            Done(v, r);
            return true;
        }
        case Op::Rotl: {
            const Reg64 r = Res(v);
            LoadI(rcx, in.b);
            LoadI(r, in.a);
            g.rol(r.cvt32(), cl);
            Done(v, r);
            return true;
        }
        case Op::Ubfx: {
            const Reg64 r = Res(v);
            const uint8_t lsb = static_cast<uint8_t>(in.imm & 31u);
            const uint8_t width = static_cast<uint8_t>((in.imm >> 8) & 31u);
            LoadI(r, in.a);
            if (lsb) g.shr(r.cvt32(), lsb);
            if (width == 8) g.movzx(r.cvt32(), R8(r.getIdx()));
            else if (width == 16) g.movzx(r.cvt32(), R16(r.getIdx()));
            else g.and_(r.cvt32(), (1u << width) - 1u);
            Done(v, r);
            return true;
        }
        case Op::Bfi: {
            const Reg64 r = Res(v);
            const uint8_t lsb = static_cast<uint8_t>(in.imm & 31u);
            const uint8_t width = static_cast<uint8_t>((in.imm >> 8) & 31u);
            const uint32_t lowMask = (1u << width) - 1u;
            const uint32_t mask = lowMask << lsb;
            const Src sb = Get(in.b);
            if (sb.kind == SrcKind::Imm) {
                LoadI(r, in.a);
                g.and_(r.cvt32(), ~mask);
                const uint32_t ins = (static_cast<uint32_t>(sb.imm) << lsb) & mask;
                if (ins) g.or_(r.cvt32(), ins);
            } else {
                // Read in.b into t BEFORE modifying r (handles in.a == in.b cleanly).
                const Reg64 t = TakeI();
                LoadI(t, in.b);
                LoadI(r, in.a);
                g.and_(r.cvt32(), ~mask);
                if (width == 8) g.movzx(t.cvt32(), R8(t.getIdx()));
                else if (width == 16) g.movzx(t.cvt32(), R16(t.getIdx()));
                else g.and_(t.cvt32(), lowMask);
                if (lsb) g.shl(t.cvt32(), lsb);
                g.or_(r.cvt32(), t.cvt32());
            }
            Done(v, r);
            return true;
        }
        case Op::Cntlz: {
            const Reg64 r = Res(v);
            const Src sa = Get(in.a);
            if (sa.kind == SrcKind::Imm) {
                g.mov(r.cvt32(), static_cast<uint32_t>(std::countl_zero(static_cast<uint32_t>(sa.imm))));
            } else if (cpu.lzcnt) {
                if (sa.kind == SrcKind::Reg) g.lzcnt(r.cvt32(), R32(sa.reg));
                else g.lzcnt(r.cvt32(), CtxAddr(sa.disp, 32));
            } else {
                const Reg64 t = TakeI();
                if (sa.kind == SrcKind::Reg) g.bsr(r.cvt32(), R32(sa.reg));
                else g.bsr(r.cvt32(), CtxAddr(sa.disp, 32));
                g.mov(t.cvt32(), 63);
                g.cmovz(r.cvt32(), t.cvt32());
                g.xor_(r.cvt32(), 31);
            }
            Done(v, r);
            return true;
        }
        case Op::Extsb:
        case Op::Extsh: {
            const Reg64 r = Res(v);
            const Src sa = Get(in.a);
            const bool b8 = in.op == Op::Extsb;
            if (sa.kind == SrcKind::Reg) {
                if (b8) g.movsx(r.cvt32(), R8(sa.reg));
                else g.movsx(r.cvt32(), R16(sa.reg));
            } else if (sa.kind == SrcKind::Mem) {
                g.movsx(r.cvt32(), CtxAddr(sa.disp, b8 ? 8 : 16));
            } else {
                const uint32_t x = b8 ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(sa.imm)))
                                      : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(sa.imm)));
                g.mov(r.cvt32(), x);
            }
            Done(v, r);
            return true;
        }
        case Op::Neg:
        case Op::Not: {
            const Reg64 r = Res(v);
            LoadI(r, in.a);
            if (in.op == Op::Neg) g.neg(r.cvt32());
            else g.not_(r.cvt32());
            Done(v, r);
            return true;
        }
        case Op::Adde: {
            const Reg64 r = Res(v);
            LoadI(r, in.a);
            AluOp(Alu::Add, r, 32, in.b);
            AluOp(Alu::Add, r, 32, in.c);
            Done(v, r);
            return true;
        }
        case Op::CarryAdd:
        case Op::OvAdd:
        case Op::OvSub:
        case Op::OvMul: {
            const Reg64 r = Res(v);
            LoadI(r, in.a);
            const Alu op = in.op == Op::OvSub ? Alu::Sub : in.op == Op::OvMul ? Alu::Imul : Alu::Add;
            AluOp(op, r, 32, in.b);
            flagResult(r, in.op == Op::CarryAdd ? kB : kO);
            Done(v, r);
            return true;
        }
        case Op::CarryAdde: {
            const Reg64 r = Res(v);
            const Reg64 t = TakeI();
            LoadI(r, in.a);
            LoadI(t, in.b);
            g.add(r, t);
            LoadI(t, in.c);
            g.add(r, t);
            g.shr(r, 32);
            g.and_(r.cvt32(), 1);
            Done(v, r);
            return true;
        }
        case Op::OvAdde: {
            const Reg64 r = Res(v);
            const Reg64 t = TakeI();
            const Src sa = Get(in.a), sb = Get(in.b);
            auto sext = [&](const Reg64& d, const Src& s) {
                if (s.kind == SrcKind::Reg) g.movsxd(d, R32(s.reg));
                else if (s.kind == SrcKind::Mem) g.movsxd(d, CtxAddr(s.disp, 32));
                else g.mov(d, static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(s.imm))));
            };
            sext(r, sa);
            sext(t, sb);
            g.add(r, t);
            LoadI(t, in.c);
            g.add(r, t);
            g.movsxd(t, r.cvt32());
            g.cmp(t, r);
            flagResult(r, kNe);
            Done(v, r);
            return true;
        }
        case Op::CarrySar:
        case Op::CarrySarI: {
            // CA = a < 0 && (a & ((1 << amount) - 1)) != 0, amount = b & 63 (>= 32: every bit shifted out).
            const Reg64 r = Res(v);
            if (in.op == Op::CarrySar) {
                LoadI(rcx, in.b);
                g.mov(r.cvt32(), 1);
                g.shl(r, cl);
                g.sub(r, 1);
            } else {
                g.mov(r.cvt32(), static_cast<uint32_t>((uint64_t{1} << (in.imm & 31)) - 1));
            }
            AluOp(Alu::And, r, 32, in.a);
            g.neg(r.cvt32());
            g.sbb(r.cvt32(), r.cvt32());
            g.neg(r.cvt32());
            const Reg64 t = TakeI();
            LoadI(t, in.a);
            g.shr(t.cvt32(), 31);
            g.and_(r.cvt32(), t.cvt32());
            Done(v, r);
            return true;
        }
        case Op::OvDivS: {
            const Reg64 r = Res(v);
            const Reg64 t1 = TakeI(), t2 = TakeI();
            LoadI(t1, in.a);
            g.xor_(t1.cvt32(), 0x80000000u);
            LoadI(t2, in.b);
            g.not_(t2.cvt32());
            g.or_(t1.cvt32(), t2.cvt32());  // 0 iff a == INT_MIN && b == -1
            g.sete(R8(t1.getIdx()));
            CmpZero(in.b, 32);
            g.sete(R8(t2.getIdx()));
            g.or_(R8(t1.getIdx()), R8(t2.getIdx()));
            g.movzx(r.cvt32(), R8(t1.getIdx()));
            Done(v, r);
            return true;
        }
        case Op::OvDivU: {
            const Reg64 r = Res(v);
            const Reg64 t = TakeI();
            CmpZero(in.b, 32);
            g.sete(R8(t.getIdx()));
            g.movzx(r.cvt32(), R8(t.getIdx()));
            Done(v, r);
            return true;
        }
        case Op::CmpS:
        case Op::CmpU:
        case Op::CrWithSo:
        case Op::CrBit:
        case Op::CrFromNibble:
        case Op::CrNibble:
        case Op::CrSetBit:
            EmitCr(v);
            return true;
        default: return false;
    }
}

// dst = CrvNibble(src) (src a crv in a register; t a temp; dst, src and t distinct).
void Emitter::Nibble(const Reg32& dst, const Reg64& src, const Reg64& t) {
    g.xor_(dst, dst);
    g.test(src, src);
    g.setg(R8(dst.getIdx()));
    g.shl(dst, 2);  // GT
    g.xor_(t.cvt32(), t.cvt32());
    g.test(src.cvt32(), src.cvt32());
    g.sete(R8(t.getIdx()));
    g.lea(dst, ptr[dst.cvt64() + t * 2]);  // EQ
    g.mov(t, src);
    g.shr(t, 62);
    g.and_(t.cvt32(), 1);
    g.lea(dst, ptr[dst.cvt64() + t * 8]);  // LT
    g.mov(t, src);
    g.shr(t, 59);
    g.and_(t.cvt32(), 1);
    g.or_(dst, t.cvt32());  // SO
}

void Emitter::EmitCr(ValueId v) {
    const Inst& in = f_.insts[v];
    switch (in.op) {
        case Op::CmpS:
        case Op::CmpU: {
            const Reg64 r = Res(v);
            const Src sa = Get(in.a), sb = Get(in.b);
            if (in.op == Op::CmpS) {
                if (sa.kind == SrcKind::Reg) g.movsxd(r, R32(sa.reg));
                else if (sa.kind == SrcKind::Mem) g.movsxd(r, CtxAddr(sa.disp, 32));
                else g.mov(r, static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(sa.imm))));
                if (sb.kind == SrcKind::Reg) {
                    const Reg64 t = TakeI();
                    g.movsxd(t, R32(sb.reg));
                    g.sub(r, t);
                } else if (sb.kind == SrcKind::Mem) {
                    const Reg64 t = TakeI();
                    g.movsxd(t, CtxAddr(sb.disp, 32));
                    g.sub(r, t);
                } else if (static_cast<uint32_t>(sb.imm) != 0) {
                    g.sub(r, static_cast<uint32_t>(sb.imm));  // imm32 sign-extended: (int64)(int32)b
                }
            } else {
                LoadI(r, in.a);
                if (sb.kind == SrcKind::Imm && sb.imm < 0x80000000u) {
                    if (sb.imm) g.sub(r, static_cast<uint32_t>(sb.imm));
                } else {
                    const Reg64 t = TakeI();
                    LoadI(t, in.b);
                    g.sub(r, t);
                }
            }
            Done(v, r);
            return;
        }
        case Op::CrBit: {
            const Reg64 r = Res(v);
            const uint32_t bit = static_cast<uint32_t>(in.imm & 3);
            const Src sa = Get(in.a);
            if (sa.kind == SrcKind::Imm) {
                g.mov(r.cvt32(), static_cast<uint32_t>(EvalPure(Op::CrBit, sa.imm, 0, 0, bit)));
            } else if (bit == 1 || bit == 2) {
                g.xor_(r.cvt32(), r.cvt32());
                CmpZero(in.a, bit == 1 ? 64 : 32);
                if (bit == 1) g.setg(R8(r.getIdx()));
                else g.sete(R8(r.getIdx()));
            } else {
                LoadI(r, in.a);
                g.shr(r, bit == 0 ? 62 : 59);
                g.and_(r.cvt32(), 1);
            }
            Done(v, r);
            return;
        }
        case Op::CrNibble: {
            const Reg64 r = Res(v);
            const Reg64 src = InReg(in.a);
            const Reg64 t = TakeI();
            Nibble(r.cvt32(), src, t);
            Done(v, r);
            return;
        }
        case Op::CrFromNibble: {
            const Reg64 r = Res(v);
            const Reg64 t1 = TakeI(), t2 = TakeI();
            LoadI(t1, in.a);
            g.and_(t1.cvt32(), 15);
            LeaData(t2, ConstData(kConstCrvTable));
            g.mov(r, qword[t2 + t1 * 8]);
            Done(v, r);
            return;
        }
        case Op::CrWithSo: {
            const Reg64 r = Res(v);
            const Src sb = Get(in.b);
            if (sb.kind == SrcKind::Imm && sb.imm == 0) {
                LoadI(r, in.a);
                Done(v, r);
                return;
            }
            const Reg64 src = InReg(in.a);
            const Reg64 t1 = TakeI(), t2 = TakeI();
            Nibble(t1.cvt32(), src, t2);
            g.or_(t1.cvt32(), 1);
            LeaData(t2, ConstData(kConstCrvTable));
            g.mov(r, qword[t2 + t1 * 8]);
            if (sb.kind != SrcKind::Imm) {
                CmpZero(in.b, 32);
                g.cmovz(r, src);
            }
            Done(v, r);
            return;
        }
        case Op::CrSetBit: {
            const Reg64 r = Res(v);
            const uint32_t bit = static_cast<uint32_t>(in.imm & 3);
            const uint32_t mask = 8u >> bit;
            const Reg64 src = InReg(in.a);
            const Reg64 t1 = TakeI(), t2 = TakeI();
            Nibble(t1.cvt32(), src, t2);
            g.and_(t1.cvt32(), ~mask & 15u);
            const Src sb = Get(in.b);
            if (sb.kind == SrcKind::Imm) {
                if (static_cast<uint32_t>(sb.imm)) g.or_(t1.cvt32(), mask);
            } else {
                CmpZero(in.b, 32);
                g.setne(R8(t2.getIdx()));
                g.movzx(t2.cvt32(), R8(t2.getIdx()));
                if (3 - bit) g.shl(t2.cvt32(), static_cast<uint8_t>(3 - bit));
                g.or_(t1.cvt32(), t2.cvt32());
            }
            LeaData(t2, ConstData(kConstCrvTable));
            g.mov(r, qword[t2 + t1 * 8]);
            Done(v, r);
            return;
        }
        default: Fatal("x64: EmitCr %s", OpName(in.op));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Memory

bool Emitter::FusedAddr(ValueId a) const {
    const Inst& in = f_.insts[a];
    return (in.flags & kFlagFusedAddr) && in.op == Op::Add && a_.loc[a].kind == LocKind::None;
}

Emitter::Src Emitter::AddrSrc(ValueId a) const {
    if (!FusedAddr(a)) return Get(a);
    const Src x = Get(f_.insts[a].a), y = Get(f_.insts[a].b);
    if (x.kind == SrcKind::Imm && y.kind == SrcKind::Imm) return Src{SrcKind::Imm, 0, 0, (x.imm + y.imm) & 0xFFFFFFFFu};
    return Src{SrcKind::Reg, 0, 0, 0};  // computed at the use (LoadAddr); not a constant
}

// dst = the guest address `a` (a fused Add is computed here; uses no temporary besides dst).
void Emitter::LoadAddr(const Reg64& dst, ValueId a) {
    if (!FusedAddr(a)) {
        LoadI(dst, a);
        return;
    }
    const Inst& add = f_.insts[a];
    const Src x = Get(add.a), y = Get(add.b);
    const Reg32 d = dst.cvt32();
    if (x.kind == SrcKind::Reg && y.kind == SrcKind::Reg) {
        g.lea(d, ptr[R64(x.reg) + R64(y.reg)]);
    } else if (x.kind == SrcKind::Reg && y.kind == SrcKind::Imm) {
        g.lea(d, ptr[R64(x.reg) + static_cast<int32_t>(static_cast<uint32_t>(y.imm))]);
    } else if (x.kind == SrcKind::Imm && y.kind == SrcKind::Reg) {
        g.lea(d, ptr[R64(y.reg) + static_cast<int32_t>(static_cast<uint32_t>(x.imm))]);
    } else if (x.kind == SrcKind::Imm && y.kind == SrcKind::Imm) {
        g.mov(d, static_cast<uint32_t>(x.imm + y.imm));
    } else if (y.kind == SrcKind::Mem) {
        LoadI(dst, add.a);
        AluOp(Alu::Add, dst, 32, add.b);
    } else {
        LoadI(dst, add.b);
        AluOp(Alu::Add, dst, 32, add.a);
    }
}

void Emitter::Canon(const Reg32& dst, ValueId addr, uint32_t mask) {
    LoadAddr(dst.cvt64(), addr);
    g.and_(dst, mask);
}

void Emitter::EmitLoad(ValueId v) {
    const Inst& in = f_.insts[v];
    const Src sa = AddrSrc(in.a);
    const Reg64 r = Res(v);
    if (sa.kind == SrcKind::Imm) {
        EmitLoadFrom(in.op, r, r15 + static_cast<int32_t>(sa.imm & kMask));
    } else {
        // Prefer eax for the canonical address when free: `and eax, kMask` uses the 5-byte short form and avoids REX
        // prefixes when r is an extended register. Otherwise Load* is not tied, so r holds the address directly.
        const Reg64 addr = (iFree_ & (1u << kRax)) ? rax : r;
        Canon(addr.cvt32(), in.a, kMask);
        EmitLoadFrom(in.op, r, r15 + addr);
    }
    Done(v, r);
}

void Emitter::EmitLoadFrom(Op op, const Reg64& r, const RegExp& at) {
    const CpuFeatures& cpu = cfg_.features;
    const Reg32 r32 = r.cvt32();
    switch (op) {
        case Op::Load8: g.movzx(r32, byte[at]); break;
        case Op::Load16:
            g.movzx(r32, word[at]);
            g.rol(R16(r.getIdx()), 8);
            break;
        case Op::Load16S:
            if (cpu.movbe) {
                g.movbe(R16(r.getIdx()), word[at]);
            } else {
                g.movzx(r32, word[at]);
                g.rol(R16(r.getIdx()), 8);
            }
            g.movsx(r32, R16(r.getIdx()));
            break;
        case Op::Load32:
            if (cpu.movbe) {
                g.movbe(r32, dword[at]);
            } else {
                g.mov(r32, dword[at]);
                g.bswap(r32);
            }
            break;
        case Op::Load64:
            if (cpu.movbe) {
                g.movbe(r, qword[at]);
            } else {
                g.mov(r, qword[at]);
                g.bswap(r);
            }
            break;
        case Op::LoadRev16: g.movzx(r32, word[at]); break;
        case Op::LoadRev32: g.mov(r32, dword[at]); break;
        case Op::LoadRev64: g.mov(r, qword[at]); break;
        default: Fatal("x64: EmitLoadFrom");
    }
}

void Emitter::EmitLoadGuard(ValueId v) {
    // GuestMemory maps a 64 KiB read-only mirror of MEM1[0..64 KiB) right at r15 + 1 GiB (layout.h), so any load
    // starting at a canonical address <= 0x3FFFFFFF with offset < kMaxLoadGuardSpan wraps seamlessly without branching.
    const Inst& in = f_.insts[v];
    const int32_t lo = GuardLo(in);
    const Reg64 r = Res(v);
    const Src sb = Get(in.a);
    if (sb.kind == SrcKind::Imm) {
        const uint32_t first = (static_cast<uint32_t>(sb.imm) + static_cast<uint32_t>(lo)) & kMask;
        g.lea(r, ptr[r15 + static_cast<int32_t>(first)]);
        Done(v, r);
        return;
    }
    if (sb.kind == SrcKind::Reg) {
        if (lo) g.lea(r.cvt32(), ptr[R64(sb.reg) + lo]);
        else g.mov(r.cvt32(), R32(sb.reg));
    } else {
        g.mov(r.cvt32(), CtxAddr(sb.disp, 32));
        if (lo) g.add(r.cvt32(), lo);
    }
    g.and_(r.cvt32(), kMask);
    g.add(r, r15);
    Done(v, r);
}

void Emitter::EmitGLoad(ValueId v) {
    const Inst& in = f_.insts[v];
    const int32_t rel = static_cast<int32_t>(in.imm);
    const Reg64 r = Res(v);
    const Reg64 t = InReg(in.a);
    EmitLoadFrom(in.op, r, t + rel);
    Done(v, r);
}

// The store itself: `sv` (a value of `size` bytes, or prepared in a temp) written big-endian (byte-reversed forms:
// as is) at `at` (`tmp` is used as a temporary when needed).
void Emitter::WriteStoreValue(const RegExp& at, const Src& sv, uint32_t size, bool swap, const Reg64& tmp) {
    const CpuFeatures& cpu = cfg_.features;
    const int tid = tmp.getIdx();
    auto mem = [&](int bits) {
        switch (bits) {
            case 8: return byte[at];
            case 16: return word[at];
            case 32: return dword[at];
            default: return qword[at];
        }
    };
    if (sv.kind == SrcKind::Imm) {
        uint64_t x = sv.imm;
        switch (size) {
            case 1: g.mov(mem(8), static_cast<uint32_t>(x & 0xFF)); break;
            case 2: g.mov(mem(16), static_cast<uint32_t>(swap ? Bswap16(static_cast<uint16_t>(x)) : (x & 0xFFFF))); break;
            case 4: g.mov(mem(32), static_cast<uint32_t>(swap ? Bswap32(static_cast<uint32_t>(x)) : x)); break;
            default:
                if (swap) x = Bswap64(x);
                if (FitsS32(x)) {
                    g.mov(mem(64), static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(x))));
                } else {
                    g.mov(tmp, x);
                    g.mov(mem(64), tmp);
                }
                break;
        }
    } else {
        // Value register: its own (if allocated) or `tmp` loaded from memory.
        int vr;
        if (sv.kind == SrcKind::Reg) {
            vr = sv.reg;
        } else {
            vr = tid;
            if (size == 1) g.movzx(tmp.cvt32(), CtxAddr(sv.disp, 8));
            else if (size == 2) g.movzx(tmp.cvt32(), CtxAddr(sv.disp, 16));
            else if (size == 4) g.mov(tmp.cvt32(), CtxAddr(sv.disp, 32));
            else g.mov(tmp, CtxAddr(sv.disp, 64));
        }
        if (size == 1) {
            g.mov(mem(8), R8(vr));
        } else if (!swap) {
            if (size == 2) g.mov(mem(16), R16(vr));
            else if (size == 4) g.mov(mem(32), R32(vr));
            else g.mov(mem(64), R64(vr));
        } else if (cpu.movbe) {
            if (size == 2) g.movbe(mem(16), R16(vr));
            else if (size == 4) g.movbe(mem(32), R32(vr));
            else g.movbe(mem(64), R64(vr));
        } else {
            if (vr != tid) {
                if (size == 8) g.mov(tmp, R64(vr));
                else g.mov(tmp.cvt32(), R32(vr));
            }
            if (size == 2) {
                g.rol(R16(tid), 8);
                g.mov(mem(16), R16(tid));
            } else if (size == 4) {
                g.bswap(tmp.cvt32());
                g.mov(mem(32), tmp.cvt32());
            } else {
                g.bswap(tmp);
                g.mov(mem(64), tmp);
            }
        }
    }
}

void Emitter::EmitPshufbConst(const Xmm& dst, const Xmm& src, uint32_t constOff) {
    if (cfg_.features.avx) {
        ConstOp(constOff, [&](const Address& m) { g.vpshufb(dst, src, m); });
    } else {
        if (dst.getIdx() != src.getIdx()) g.movdqa(dst, src);
        ConstOp(constOff, [&](const Address& m) { g.pshufb(dst, m); });
    }
}

void Emitter::EmitPsqLoadFloatW0(const Xmm& dst, const Address& m64) {
    if (cfg_.features.avx) {
        g.vmovq(dst, m64);
        EmitPshufbConst(dst, dst, kConstSwap32x4);
        g.vcvtps2pd(dst, dst);
    } else {
        g.movq(dst, m64);
        EmitPshufbConst(dst, dst, kConstSwap32x4);
        g.cvtps2pd(dst, dst);
    }
}

void Emitter::EmitSwap32x4Copy(const Xmm& tmp, const Address& dst, const Address& src, const Xmm* mask) {
    if (cfg_.features.avx) {
        g.vmovdqu(tmp, src);
        if (mask) g.vpshufb(tmp, tmp, *mask);
        else EmitPshufbConst(tmp, tmp, kConstSwap32x4);
        g.vmovdqu(dst, tmp);
    } else {
        g.movdqu(tmp, src);
        if (mask) g.pshufb(tmp, *mask);
        else EmitPshufbConst(tmp, tmp, kConstSwap32x4);
        g.movdqu(dst, tmp);
    }
}

void Emitter::WriteFusedStoreValue(const RegExp& at, ValueId fv, const Xmm& t) {
    const Inst& fin = f_.insts[fv];
    const Src sx = Get(fin.a);
    const bool avx = cfg_.features.avx;
    if (fin.op == Op::PsqPackF64) {
        if (avx) g.vcvtpd2ps(t, VRm(fin.a));
        else g.cvtpd2ps(t, VRm(fin.a));
        EmitPshufbConst(t, t, kConstSwap32x4);
        if (avx) g.vmovq(qword[at], t);
        else g.movq(qword[at], t);
    } else if (fin.op == Op::F64ToBits) {
        if (sx.kind == SrcKind::Reg) {
            EmitPshufbConst(t, X(sx.reg), kConstSwap64x2);
        } else {
            if (avx) g.vmovq(t, CtxAddr(sx.disp, 64));
            else g.movq(t, CtxAddr(sx.disp, 64));
            EmitPshufbConst(t, t, kConstSwap64x2);
        }
        if (avx) g.vmovq(qword[at], t);
        else g.movq(qword[at], t);
    } else {
        // DoubleToSingle (kFlagNoSnan): round double -> single, byte-swap 32 bits, store 4 bytes.
        if (avx) {
            if (sx.kind == SrcKind::Reg) {
                g.vcvtsd2ss(t, X(sx.reg), X(sx.reg));
            } else {
                g.vxorpd(t, t, t);
                g.vcvtsd2ss(t, t, CtxAddr(sx.disp, 64));
            }
        } else {
            g.xorps(t, t);
            if (sx.kind == SrcKind::Reg) g.cvtsd2ss(t, X(sx.reg));
            else g.cvtsd2ss(t, CtxAddr(sx.disp, 64));
        }
        EmitPshufbConst(t, t, kConstSwap32x4);
        if (avx) g.vmovd(dword[at], t);
        else g.movd(dword[at], t);
    }
}

void Emitter::LoadFusedStoreValToRax(ValueId fv) {
    const Inst& fin = f_.insts[fv];
    const Src sx = Get(fin.a);
    if (fin.op == Op::F64ToBits) {
        if (sx.kind == SrcKind::Reg) g.movq(rax, X(sx.reg));
        else g.mov(rax, CtxAddr(sx.disp, 64));
        return;
    }
    g.sub(rsp, 16);
    g.movups(xword[rsp], xmm0);
    if (fin.op == Op::PsqPackF64) {
        if (sx.kind == SrcKind::Reg) g.cvtpd2ps(xmm0, X(sx.reg));
        else g.cvtpd2ps(xmm0, CtxAddr(sx.disp, 128));
        g.movq(rax, xmm0);
        g.rol(rax, 32);
    } else {
        if (sx.kind == SrcKind::Reg) g.cvtsd2ss(xmm0, X(sx.reg));
        else g.cvtsd2ss(xmm0, CtxAddr(sx.disp, 64));
        g.movd(eax, xmm0);
    }
    g.movups(xmm0, xword[rsp]);
    g.add(rsp, 16);
}

void Emitter::ScanBlockFusions(BlockId b) {
    if (!cfg_.features.ssse3) return;
    const auto& binsts = f_.blocks[b].insts;
    const size_t n = binsts.size();
    for (size_t i = 0; i < n; ++i) {
        const ValueId v = binsts[i];
        const Inst& in = f_.insts[v];
        const bool isPack64 = in.op == Op::PsqPackF64 || in.op == Op::F64ToBits;
        const bool isD2S = in.op == Op::DoubleToSingle && (in.flags & kFlagNoSnan);
        if (!isPack64 && !isD2S) continue;
        if (v >= useCount_.size() || useCount_[v] != 1) continue;
        if (a_.loc[v].kind == LocKind::StateRemat) continue;
        const ValueId x = in.a;
        const Src sx = Get(x);
        if (sx.kind == SrcKind::Imm) continue;
        const Op wantStore = isPack64 ? Op::Store64 : Op::Store32;
        const bool needsMxcsr = in.op == Op::PsqPackF64 || isD2S;
        const Location& lx = a_.loc[x];
        const int32_t xDisp = (lx.kind == LocKind::Spill || lx.kind == LocKind::StateRemat) ? MemDisp(lx) : 0;
        const int32_t xBytes = TypeOf(x) == Type::V128 ? 16 : 8;
        for (size_t j = i + 1; j < n; ++j) {
            const ValueId u = binsts[j];
            const Inst& uin = f_.insts[u];
            if (uin.op == wantStore && uin.b == v && uin.a != v) {
                if (!IsGuardedStore(uin)) {
                    const Src sa = AddrSrc(uin.a);
                    if (sa.kind == SrcKind::Imm && IsGatherPipeStore(env_.gatherPipe, static_cast<uint32_t>(sa.imm)))
                        break;
                }
                fusedStoreVal_[u] = v;
                skipDef_[v] = 1;
                break;
            }
            // Reject if `u` could alter MXCSR (for rounding ops) or overwrite `x`'s location.
            const uint8_t ufl = GetOpInfo(uin.op).flags;
            const bool isCallOrBarrier =
                (ufl & (kOpBarrier | kOpTerminator)) != 0 || (uin.flags & kFlagBarrier) != 0 ||
                uin.op == Op::Call || uin.op == Op::CallIndirect || uin.op == Op::CallHelper ||
                uin.op == Op::Interp || uin.op == Op::SyncFpEnv;
            if (needsMxcsr) {
                if (isCallOrBarrier || (uin.op == Op::StoreReg && uin.imm == static_cast<uint64_t>(Reg::Fpscr))) break;
            }
            if (lx.kind == LocKind::Vec) {
                if (isCallOrBarrier) break;
                // Ops that may invoke a C++ thunk or cold helper clobbering caller-saved XMMs without seeing
                // deferredVecRef_ (cold lambdas emit after the block loop).
                switch (uin.op) {
                case Op::Dcbz:
                case Op::Icbi:
                case Op::DcbFlush:
                case Op::FRes:
                case Op::FRsqrte:
                case Op::PsRes:
                case Op::PsRsqrte:
                case Op::FMadd:
                case Op::FMsub:
                case Op::FNmadd:
                case Op::FNmsub:
                case Op::FMaddS:
                case Op::FMsubS:
                case Op::FNmaddS:
                case Op::FNmsubS:
                case Op::PsMadd:
                case Op::PsMadds0:
                case Op::PsMadds1:
                case Op::PsMsub:
                case Op::PsNmadd:
                case Op::PsNmsub:
                case Op::PsqLoad:
                case Op::PsqStore:
                    j = n;  // break out of scan loop
                    continue;
                default:
                    break;
                }
                if (a_.loc[u].kind == LocKind::Vec && a_.loc[u].reg == lx.reg) break;
                if (t_.clobberVec[static_cast<size_t>(uin.op)] & (uint64_t{1} << lx.reg)) break;
            } else if (lx.kind == LocKind::Spill || lx.kind == LocKind::StateRemat) {
                if (lx.kind == LocKind::StateRemat && isCallOrBarrier) break;
                if (uin.op == Op::StoreReg && lx.kind == LocKind::StateRemat) {
                    const Reg r = static_cast<Reg>(uin.imm);
                    const int32_t rDisp = Disp(RegStateOffset(r));
                    const Type rt = RegType(r);
                    const int32_t rBytes = rt == Type::V128 ? 16 : (rt == Type::I64 ? 8 : 4);
                    if (rDisp < xDisp + xBytes && xDisp < rDisp + rBytes) break;
                }
                const Location& lu = a_.loc[u];
                if (lu.kind == lx.kind) {
                    const int32_t uDisp = MemDisp(lu);
                    const int32_t uBytes = TypeOf(u) == Type::V128 ? 16 : 8;
                    if (uDisp < xDisp + xBytes && xDisp < uDisp + uBytes) break;
                }
            }
        }
    }
}

bool Emitter::TryEmitFusedLoadFp(ValueId loadV, ValueId fpV, BlockId b) {
    const Inst& lin = f_.insts[loadV];
    const Inst& fin = f_.insts[fpV];
    const bool ok64 = lin.op == Op::Load64 && (fin.op == Op::PsqUnpackF64 || fin.op == Op::BitsToF64);
    const bool ok32 = lin.op == Op::Load32 && fin.op == Op::SingleToDouble && (fin.flags & kFlagNoSnan);
    if (!ok64 && !ok32) return false;
    if (fin.a != loadV) return false;
    BeginInstTemps(loadV, b);
    if (a_.loc[fpV].kind == LocKind::Vec) {
        const uint32_t bit = 1u << a_.loc[fpV].reg;
        vProtect_ |= bit;
        vFree_ &= ~bit;
    }
    const Xmm w = VRes(fpV);
    const bool avx = cfg_.features.avx;
    auto emitFrom = [&](const RegExp& at) {
        if (fin.op == Op::PsqUnpackF64) {
            EmitPsqLoadFloatW0(w, qword[at]);
        } else if (fin.op == Op::BitsToF64) {
            if (avx) g.vmovq(w, qword[at]);
            else g.movq(w, qword[at]);
            EmitPshufbConst(w, w, kConstSwap64x2);
        } else {
            if (avx) g.vmovd(w, dword[at]);
            else g.movd(w, dword[at]);
            EmitPshufbConst(w, w, kConstSwap32x4);
            if (avx) g.vcvtss2sd(w, w, w);
            else g.cvtss2sd(w, w);
        }
    };
    if (IsGuardedLoad(lin)) {
        const Reg64 tok = InReg(lin.a);
        emitFrom(tok + static_cast<int32_t>(lin.imm));
    } else {
        const Src sa = AddrSrc(lin.a);
        if (sa.kind == SrcKind::Imm) {
            emitFrom(r15 + static_cast<int32_t>(sa.imm & kMask));
        } else {
            const Reg64 addr = (iFree_ & (1u << kRax)) ? rax : TakeI();
            Canon(addr.cvt32(), lin.a, kMask);
            emitFrom(r15 + addr);
        }
    }
    VDone(fpV, w);
    RestoreInstTemps();
    return true;
}

void Emitter::CallStoreStubCold(ValueId v, uint32_t size, bool swap, int prepReg, int32_t gstoreRel, bool isGStore) {
    const Inst& si = f_.insts[v];
    const ColdSave cs = BeginColdSave(v, kClassicIntTemps, 0);
    auto loadAddrToR11 = [&] {
        if (isGStore) {
            LoadI(r11, si.a);
            g.add(r11d, gstoreRel);
        } else {
            LoadAddr(r11, si.a);
        }
    };
    auto bswapRax = [&] {
        if (size == 2) g.rol(ax, 8);
        else if (size == 4) g.bswap(eax);
        else g.bswap(rax);
    };
    const ValueId fusedV = (prepReg < 0 && v < fusedStoreVal_.size()) ? fusedStoreVal_[v] : kNoValue;
    auto loadValToRax = [&] {
        if (fusedV != kNoValue) {
            LoadFusedStoreValToRax(fusedV);
            return;
        }
        if (prepReg >= 0) {
            if (prepReg != kRax) g.mov(rax, R64(prepReg));
            return;
        }
        const Src svv = Get(si.b);
        if (svv.kind == SrcKind::Imm) {
            uint64_t x = svv.imm;
            if (size < 8) x &= (uint64_t{1} << (8 * size)) - 1;
            if (!swap)
                x = size == 2 ? Bswap16(static_cast<uint16_t>(x))
                              : size == 4 ? Bswap32(static_cast<uint32_t>(x)) : Bswap64(x);
            if (size == 8) g.mov(rax, x);
            else g.mov(eax, static_cast<uint32_t>(x));
        } else {
            LoadI(rax, si.b);
            if (!swap) bswapRax();
        }
    };
    const int valSrcReg = fusedV != kNoValue ? -1
                                             : (prepReg >= 0 ? prepReg
                                                             : (Get(si.b).kind == SrcKind::Reg
                                                                    ? static_cast<int>(Get(si.b).reg)
                                                                    : -1));
    if (valSrcReg != kR11) {
        loadAddrToR11();
        loadValToRax();
    } else {
        uint32_t addrMask = 0;
        auto markAddr = [&](ValueId u) {
            if (u < a_.loc.size() && a_.loc[u].kind == LocKind::Int) addrMask |= 1u << a_.loc[u].reg;
        };
        if (!isGStore && FusedAddr(si.a)) {
            markAddr(f_.insts[si.a].a);
            markAddr(f_.insts[si.a].b);
        } else {
            markAddr(si.a);
        }
        if (!(addrMask & (1u << kRax))) {
            loadValToRax();
            loadAddrToR11();
        } else {
            // addr reads at most two regs (one of which is rax), so at least one of {rcx, rdx} is free.
            const int tmp = (addrMask & (1u << kRcx)) ? kRdx : kRcx;
            if (size == 8 || prepReg >= 0) g.mov(R64(tmp), r11);
            else g.mov(R32(tmp), r11d);
            loadAddrToR11();
            if (size == 8 || prepReg >= 0) g.mov(rax, R64(tmp));
            else g.mov(eax, R32(tmp));
            if (prepReg < 0 && !swap) bswapRax();
        }
    }
    const HelperStub stub = size == 1 ? kStubStore1 : size == 2 ? kStubStore2 : size == 4 ? kStubStore4 : kStubStore8;
    CallCode(Helper(stub));
    EndColdSave(cs);
}

// Stores. Inline: the common case only, a naturally aligned store (so inside one 64-byte block and one page) to a page
// whose policy byte is 0: canonical address, policy test, byte-swapped store, one dirty mark. Everything else (policy
// set, a misaligned store) goes to the shared store stub, which performs the complete store (PoyoThunkStore = bus.h
// BusWriteBytes).
void Emitter::EmitStore(ValueId v, uint32_t prepSize, int prepReg) {
    const Inst& in = f_.insts[v];
    uint32_t size = prepSize;
    bool swap = true;
    if (!prepSize) switch (in.op) {
        case Op::Store8: size = 1; break;
        case Op::Store16: size = 2; break;
        case Op::Store32: size = 4; break;
        case Op::Store64: size = 8; break;
        case Op::StoreRev16: size = 2; swap = false; break;
        case Op::StoreRev32: size = 4; swap = false; break;
        case Op::StoreRev64: size = 8; swap = false; break;
        default: Fatal("x64: EmitStore");
    }
    const ValueId fusedV = (!prepSize && v < fusedStoreVal_.size()) ? fusedStoreVal_[v] : kNoValue;
    const Src sa = AddrSrc(in.a);
    const Src sv = prepSize ? Src{SrcKind::Reg, static_cast<uint8_t>(prepReg), 0, 0} : Get(in.b);
    Label& slow = NewLabel();
    Label& done = NewLabel();
    const bool constAddr = sa.kind == SrcKind::Imm;
    const uint64_t imm64 = swap ? Bswap64(sv.imm) : sv.imm;
    const bool needValTmp =
        fusedV == kNoValue &&
        (sv.kind == SrcKind::Mem || (sv.kind == SrcKind::Reg && !cfg_.features.movbe && swap && size > 1) ||
         (sv.kind == SrcKind::Imm && size == 8 && !FitsS32(imm64)));
    const auto slowPath = [this, &slow, &done, v, size, swap, prepReg] {
        g.L(slow);
        CallStoreStubCold(v, size, swap, prepReg, 0, false);
        JmpHot(done);
    };
    if (constAddr && IsGatherPipeStore(env_.gatherPipe, static_cast<uint32_t>(sa.imm))) {
        // The write-gather pipe (jit_abi.h): append the bytes to the activation's buffer. Full, or no buffer: the slow
        // path, where the runtime drains and appends (so the bytes keep their order either way).
        const Reg64 tCur = TakeI();
        const Reg64 tVal = needValTmp ? TakeI() : rcx;
        g.mov(tCur, qword[rbx + SlotDisp(abi::kSlotPipeCursor)]);
        g.cmp(tCur, qword[rbx + SlotDisp(abi::kSlotPipeLimit)]);
        JccCold(kA, slow);
        WriteStoreValue(tCur, sv, size, swap, tVal);
        g.add(qword[rbx + SlotDisp(abi::kSlotPipeCursor)], static_cast<int32_t>(size));
        g.L(done);
        Cold(slowPath);
        return;
    }
    const Xmm tv = fusedV != kNoValue ? TakeV() : xmm0;
    uint32_t cFirst = 0;
    Reg64 tAddr = rax;
    Reg64 tTmp = rcx;
    if (constAddr) {
        if (needValTmp) tTmp = TakeI();
        cFirst = static_cast<uint32_t>(sa.imm) & kMask;
        const uint32_t cLast = static_cast<uint32_t>(sa.imm + size - 1) & kMask;
        if (cLast < cFirst || (cFirst >> 6) != (cLast >> 6)) {
            JmpCold(slow);
        } else {
            g.cmp(byte[r15 + kPolicy + static_cast<int32_t>(cFirst >> 12)], 0);
            JccCold(kNe, slow);
        }
    } else {
        tAddr = TakeI();
        tTmp = TakeI();
        Canon(tAddr.cvt32(), in.a, kMask);
        if (size == 8) {
            // Stay inside one 64-byte dirty block (and page, and window): keeps 4-byte-aligned psq_st / stfd on the
            // inline fast path instead of calling kStubStore8.
            g.mov(tTmp.cvt32(), tAddr.cvt32());
            g.and_(tTmp.cvt32(), 63);
            g.cmp(tTmp.cvt32(), 56);
            JccCold(kA, slow);
        } else if (size > 1) {
            // A naturally aligned store stays inside its 64-byte block (and page, and the window); anything else is
            // rare and takes the general path.
            g.test(R8(tAddr.getIdx()), static_cast<uint8_t>(size - 1));
            JccCold(kNe, slow);
        }
        g.mov(tTmp.cvt32(), tAddr.cvt32());
        g.shr(tTmp.cvt32(), 12);
        g.cmp(byte[r15 + tTmp + kPolicy], 0);
        JccCold(kNe, slow);
    }
    if (fusedV != kNoValue) {
        if (constAddr) WriteFusedStoreValue(r15 + static_cast<int32_t>(cFirst), fusedV, tv);
        else WriteFusedStoreValue(r15 + tAddr, fusedV, tv);
    } else if (constAddr) {
        WriteStoreValue(r15 + static_cast<int32_t>(cFirst), sv, size, swap, tTmp);
    } else {
        WriteStoreValue(r15 + tAddr, sv, size, swap, tTmp);
    }
    // The dirty mark of the (one) 64-byte block.
    if (constAddr) {
        g.mov(byte[r15 + kDirty + static_cast<int32_t>(cFirst >> 6)], 1);
    } else {
        g.shr(tAddr.cvt32(), 6);
        g.mov(byte[r15 + tAddr + kDirty], 1);
    }
    g.L(done);
    Cold(slowPath);
}

// psq_l with a known float GQR half: the big-endian singles widened by CVTPS2PD (exact, a signaling NaN quieted:
// isa::PsqLoadValue); W=1: ps1 = 1.0.
void Emitter::EmitPsqLoadFloat(ValueId v) {
    const Inst& in = f_.insts[v];
    const bool w = in.imm & 1;
    const Src sa = Get(in.a);
    const Xmm x = VRes(v);
    if (!w && cfg_.features.ssse3) {
        const Reg64 t = sa.kind == SrcKind::Imm ? rax : TakeI();
        if (sa.kind != SrcKind::Imm) Canon(t.cvt32(), in.a, kMask);
        const int32_t c = static_cast<int32_t>(sa.imm & kMask);
        EmitPsqLoadFloatW0(x, sa.kind == SrcKind::Imm ? qword[r15 + c] : qword[r15 + t]);
        VDone(v, x);
        return;
    }
    const Reg64 t = TakeI();
    if (sa.kind != SrcKind::Imm) Canon(t.cvt32(), in.a, kMask);
    const int32_t c = static_cast<int32_t>(sa.imm & kMask);
    const Address m64 = sa.kind == SrcKind::Imm ? qword[r15 + c] : qword[r15 + t];
    const Address m32 = sa.kind == SrcKind::Imm ? dword[r15 + c] : dword[r15 + t];
    if (!w) {
        if (cfg_.features.movbe) {
            g.movbe(t, m64);
        } else {
            g.mov(t, m64);
            g.bswap(t);
        }
        g.rol(t, 32);  // the first single in the low half
        g.movq(x, t);
        g.cvtps2pd(x, x);
    } else {
        if (cfg_.features.movbe) {
            g.movbe(t.cvt32(), m32);
        } else {
            g.mov(t.cvt32(), m32);
            g.bswap(t.cvt32());
        }
        g.movd(x, t.cvt32());
        g.cvtss2sd(x, x);
        ConstOp(kConstOne, [&](const Address& a) { g.unpcklpd(x, a); });
    }
    VDone(v, x);
}

// psq_st with a known float GQR half: CVTPD2PS (W=1: CVTSD2SS) under the guest MXCSR, stored big-endian through the
// normal store path (isa::PsqStoreValue).
void Emitter::EmitPsqStoreFloat(ValueId v) {
    const Inst& in = f_.insts[v];
    const bool w = in.imm & 1;
    const Xmm t = TakeV();
    const Reg64 tv = TakeI();
    if (!w) {
        g.cvtpd2ps(t, VRm(in.b));
        g.movq(tv, t);
        g.rol(tv, 32);  // big-endian order: the first single in the high half of the 8-byte value
        EmitStore(v, 8, tv.getIdx());
    } else {
        g.cvtsd2ss(t, VReg(in.b));
        g.movd(tv.cvt32(), t);
        EmitStore(v, 4, tv.getIdx());
    }
}

void Emitter::EmitDcbz(ValueId v) {
    const Inst& in = f_.insts[v];
    const Src sa = Get(in.a);
    Label& slow = NewLabel();
    Label& done = NewLabel();
    const Xmm z = TakeV();
    if (sa.kind == SrcKind::Imm) {
        const uint32_t c = static_cast<uint32_t>(sa.imm) & 0x3FFFFFE0u;
        g.cmp(byte[r15 + kPolicy + static_cast<int32_t>(c >> 12)], 0);
        JccCold(kNe, slow);
        g.xorps(z, z);
        g.movups(xword[r15 + static_cast<int32_t>(c)], z);
        g.movups(xword[r15 + static_cast<int32_t>(c + 16)], z);
        g.mov(byte[r15 + kDirty + static_cast<int32_t>(c >> 6)], 1);
    } else {
        const Reg64 tAddr = TakeI(), tPol = TakeI();
        Canon(tAddr.cvt32(), in.a, 0x3FFFFFE0u);
        g.mov(tPol.cvt32(), tAddr.cvt32());
        g.shr(tPol.cvt32(), 12);
        g.cmp(byte[r15 + tPol + kPolicy], 0);
        JccCold(kNe, slow);
        g.xorps(z, z);
        g.movups(xword[r15 + tAddr], z);
        g.movups(xword[r15 + tAddr + 16], z);
        g.shr(tAddr.cvt32(), 6);
        g.mov(byte[r15 + tAddr + kDirty], 1);
    }
    g.L(done);
    Cold([this, &slow, &done, v] {
        g.L(slow);
        const CallFrame fr = BeginCall(v, true, 0);
        const Arg args[2] = {{ArgKind::State}, {ArgKind::Value, f_.insts[v].a}};
        SetIntArgs(args, 2, fr);
        CallAbs(reinterpret_cast<const void*>(&PoyoThunkDcbz));
        EndCall(fr);
        JmpHot(done);
    });
}

// Grouped stores (ir.h StoreGuard / GStore*). The token is the host address of the range's first byte when the whole
// range may take the fast path (no wrap at the window's end, both pages' policy bytes 0; the range's dirty bytes are
// set here), else bit 63 set over the guest address of the first byte (every member then takes the complete store).
// A member is then `test token; js slow; store [token + offset]`.

// Sets the dirty bytes of the blocks [first >> 6, last >> 6] of a range of `span` bytes: ceil(span / 64) bytes from
// first >> 6 (all inside the range's blocks) plus last >> 6. `firstBlock` / `lastBlock` address the two bytes.
void Emitter::MarkDirtyRange(const RegExp& firstBlock, const RegExp& lastBlock, uint32_t span) {
    const uint32_t m = (span + 63) / 64;
    switch (m) {
        case 1: g.mov(byte[firstBlock], 1); break;
        case 2: g.mov(word[firstBlock], 0x0101); break;
        case 3:
            g.mov(word[firstBlock], 0x0101);
            g.mov(word[firstBlock + 1], 0x0101);
            break;
        case 4: g.mov(dword[firstBlock], 0x01010101); break;
        default:
            g.mov(dword[firstBlock], 0x01010101);
            g.mov(dword[firstBlock + static_cast<int32_t>(m - 4)], 0x01010101);
            break;
    }
    if (span > 1) g.mov(byte[lastBlock], 1);
}

void Emitter::EmitStoreGuard(ValueId v) {
    const Inst& in = f_.insts[v];
    const uint32_t span = GuardSpan(in);
    const int32_t lo = GuardLo(in);
    const Reg64 r = Res(v);
    Label& fail = NewLabel();
    Label& done = NewLabel();
    const Src sb = Get(in.a);
    if (sb.kind == SrcKind::Imm) {
        const uint32_t first = (static_cast<uint32_t>(sb.imm) + static_cast<uint32_t>(lo)) & kMask;
        const uint32_t last = first + span - 1;
        if (last > kMask) {
            JmpCold(fail);
        } else {
            const int32_t p0 = kPolicy + static_cast<int32_t>(first >> 12), p1 = kPolicy + static_cast<int32_t>(last >> 12);
            if (p0 == p1) {
                g.cmp(byte[r15 + p0], 0);
            } else {
                g.movzx(r.cvt32(), byte[r15 + p0]);
                g.or_(R8(r.getIdx()), byte[r15 + p1]);
            }
            JccCold(kNe, fail);
            MarkDirtyRange(r15 + kDirty + static_cast<int32_t>(first >> 6), r15 + kDirty + static_cast<int32_t>(last >> 6),
                           span);
            g.lea(r, ptr[r15 + static_cast<int32_t>(first)]);
        }
    } else {
        // StoreGuard is not tied, so r is distinct from in.a and can serve as a scratch before the final lea.
        const Reg64 tFirst = TakeI(), tLast = TakeI(), tPol = TakeI();
        if (sb.kind == SrcKind::Reg) {
            g.lea(tFirst.cvt32(), ptr[R64(sb.reg) + lo]);
        } else {
            g.mov(tFirst.cvt32(), CtxAddr(sb.disp, 32));
            if (lo) g.add(tFirst.cvt32(), lo);
        }
        g.and_(tFirst.cvt32(), kMask);                                    // first byte, canonical
        g.lea(tLast.cvt32(), ptr[tFirst + static_cast<int32_t>(span - 1)]);  // last byte: past kMask on wrap
        g.cmp(tLast.cvt32(), kMask);
        JccCold(kA, fail);
        g.mov(tPol.cvt32(), tFirst.cvt32());
        g.shr(tPol.cvt32(), 12);
        g.mov(r.cvt32(), tLast.cvt32());
        g.shr(r.cvt32(), 12);
        g.movzx(tPol.cvt32(), byte[r15 + tPol + kPolicy]);
        g.or_(R8(tPol.getIdx()), byte[r15 + r + kPolicy]);
        JccCold(kNe, fail);
        g.mov(tPol.cvt32(), tFirst.cvt32());
        g.shr(tPol.cvt32(), 6);
        g.shr(tLast.cvt32(), 6);
        MarkDirtyRange(r15 + tPol + kDirty, r15 + tLast + kDirty, span);
        g.lea(r, ptr[r15 + tFirst]);
    }
    g.L(done);
    Done(v, r);
    Cold([this, &fail, &done, v, r, lo] {
        const Inst& gi = f_.insts[v];
        g.L(fail);
        const Src s = Get(gi.a);
        if (s.kind == SrcKind::Imm) {
            g.mov(r, (uint64_t{1} << 63) | ((static_cast<uint32_t>(s.imm) + static_cast<uint32_t>(lo)) & 0xFFFFFFFFu));
        } else {
            LoadI(r, gi.a);
            if (lo) g.add(r.cvt32(), lo);
            g.bts(r, 63);
        }
        JmpHot(done);
    });
}

void Emitter::EmitGStore(ValueId v) {
    const Inst& in = f_.insts[v];
    const uint32_t size = StoreBytes(in.op);
    const bool swap = in.op != Op::StoreRev16 && in.op != Op::StoreRev32 && in.op != Op::StoreRev64;
    const int32_t rel = static_cast<int32_t>(in.imm);
    Label& slow = NewLabel();
    Label& done = NewLabel();
    const ValueId fusedV = v < fusedStoreVal_.size() ? fusedStoreVal_[v] : kNoValue;
    const Src sv = Get(in.b);
    const uint64_t imm64 = swap ? Bswap64(sv.imm) : sv.imm;
    const bool needValTmp =
        fusedV == kNoValue &&
        (sv.kind == SrcKind::Mem || (sv.kind == SrcKind::Reg && !cfg_.features.movbe && swap && size > 1) ||
         (sv.kind == SrcKind::Imm && size == 8 && !FitsS32(imm64)));
    const Reg64 t = InReg(in.a);
    const Reg64 tVal = needValTmp ? TakeI() : rcx;
    const Xmm tv = fusedV != kNoValue ? TakeV() : xmm0;
    g.test(t, t);
    JccCold(kS, slow);
    if (fusedV != kNoValue) {
        WriteFusedStoreValue(t + rel, fusedV, tv);
    } else {
        WriteStoreValue(t + rel, sv, size, swap, tVal);
    }
    g.L(done);
    Cold([this, &slow, &done, v, size, swap, rel] {
        g.L(slow);
        CallStoreStubCold(v, size, swap, -1, rel, true);
        JmpHot(done);
    });
}

void Emitter::EmitGStoreRun(BlockId b, ValueId tok, const ValueId* run, uint32_t len) {
    const int tokReg = a_.loc[tok].reg;
    const Reg64 t = R64(tokReg);
    Label& slow = NewLabel();
    Label& done = NewLabel();
    g.test(t, t);
    JccCold(kS, slow);
    const bool ssse3 = cfg_.features.ssse3;
    const bool avx = cfg_.features.avx;
    auto isFused = [&](ValueId sv) { return sv < fusedStoreVal_.size() && fusedStoreVal_[sv] != kNoValue; };
    auto matchMem32x4 = [&](uint32_t idx, int32_t& rel0, int32_t& disp0) -> bool {
        if (!ssse3 || idx + 4 > len) return false;
        const ValueId v0 = run[idx];
        const Inst& i0 = f_.insts[v0];
        if (i0.op != Op::Store32 || isFused(v0)) return false;
        const Src s0 = Get(i0.b);
        if (s0.kind != SrcKind::Mem) return false;
        rel0 = static_cast<int32_t>(i0.imm);
        disp0 = s0.disp;
        for (uint32_t j = 1; j < 4; ++j) {
            const ValueId vj = run[idx + j];
            const Inst& ij = f_.insts[vj];
            if (ij.op != Op::Store32 || isFused(vj)) return false;
            if (static_cast<int32_t>(ij.imm) != rel0 + static_cast<int32_t>(4 * j)) return false;
            const Src sj = Get(ij.b);
            if (sj.kind != SrcKind::Mem || sj.disp != disp0 + static_cast<int32_t>(4 * j)) return false;
        }
        return true;
    };
    for (uint32_t k = 0; k < len;) {
        // SSSE3/AVX 16-byte contiguous State::gpr / CTX memory store batch (_savegpr / stmw).
        int32_t rel0 = 0, disp0 = 0;
        if (matchMem32x4(k, rel0, disp0)) {
            uint32_t chunks = 1;
            int32_t rTmp = 0, dTmp = 0;
            while (matchMem32x4(k + 4 * chunks, rTmp, dTmp)) ++chunks;
            BeginInstTemps(run[k], b);
            const Xmm xv = TakeV();
            const bool hoistMask = chunks >= 2 && vFree_ != 0;
            Xmm xm = Xmm(0);
            if (hoistMask) {
                xm = TakeV();
                if (avx) ConstOp(kConstSwap32x4, [&](const Address& m) { g.vmovdqu(xm, m); });
                else ConstOp(kConstSwap32x4, [&](const Address& m) { g.movdqu(xm, m); });
            }
            for (uint32_t c = 0; c < chunks; ++c) {
                matchMem32x4(k + 4 * c, rTmp, dTmp);
                EmitSwap32x4Copy(xv, xword[t + rTmp], CtxAddr(dTmp, 128), hoistMask ? &xm : nullptr);
            }
            RestoreInstTemps();
            k += 4 * chunks;
            continue;
        }
        const ValueId v = run[k];
        const Inst& in = f_.insts[v];
        const uint32_t size = StoreBytes(in.op);
        const bool swap = in.op != Op::StoreRev16 && in.op != Op::StoreRev32 && in.op != Op::StoreRev64;
        const int32_t rel = static_cast<int32_t>(in.imm);
        const ValueId fusedV = v < fusedStoreVal_.size() ? fusedStoreVal_[v] : kNoValue;
        BeginInstTemps(v, b);
        if (fusedV != kNoValue) {
            const Xmm tv = TakeV();
            WriteFusedStoreValue(t + rel, fusedV, tv);
        } else {
            const Src sv = Get(in.b);
            const uint64_t imm64 = swap ? Bswap64(sv.imm) : sv.imm;
            const bool needValTmp =
                sv.kind == SrcKind::Mem || (sv.kind == SrcKind::Reg && !cfg_.features.movbe && swap && size > 1) ||
                (sv.kind == SrcKind::Imm && size == 8 && !FitsS32(imm64));
            const Reg64 tVal = needValTmp ? TakeI() : rcx;
            WriteStoreValue(t + rel, sv, size, swap, tVal);
        }
        RestoreInstTemps();
        ++k;
    }
    g.L(done);
    std::vector<ValueId> members(run, run + len);
    Cold([this, &slow, &done, tokReg, members = std::move(members)] {
        g.L(slow);
        uint64_t runOps = uint64_t{1} << tokReg;
        for (ValueId v : members) {
            if (v < fusedStoreVal_.size() && fusedStoreVal_[v] != kNoValue) continue;
            const ValueId bv = f_.insts[v].b;
            if (bv < a_.loc.size() && a_.loc[bv].kind == LocKind::Int) runOps |= uint64_t{1} << a_.loc[bv].reg;
        }
        const ValueId last = members.back();
        const uint64_t liveEnd = last < a_.liveAcross.size() ? a_.liveAcross[last].intRegs : 0u;
        const uint64_t saveInt = (liveEnd | runOps) & kClassicIntTemps;
        const uint32_t nInt = static_cast<uint32_t>(std::popcount(saveInt));
        uint32_t slotIdx[16] = {};
        uint32_t idx = 0;
        for (int r = 0; r < 16; ++r) {
            if ((saveInt >> r) & 1) {
                g.push(R64(r));
                slotIdx[r] = idx++;
            }
        }
        const uint32_t pad = (nInt & 1u) ? 8u : 0u;
        if (pad) g.sub(rsp, pad);
        auto savedOff = [&](int r) -> int32_t {
            return static_cast<int32_t>(pad + 8u * (nInt - 1u - slotIdx[r]));
        };
        for (ValueId v : members) {
            const Inst& si = f_.insts[v];
            const uint32_t size = StoreBytes(si.op);
            const bool swap = si.op != Op::StoreRev16 && si.op != Op::StoreRev32 && si.op != Op::StoreRev64;
            const int32_t rel = static_cast<int32_t>(si.imm);
            if ((saveInt >> tokReg) & 1) g.mov(r11d, dword[rsp + savedOff(tokReg)]);
            else g.mov(r11d, R32(tokReg));
            if (rel) g.add(r11d, rel);
            const ValueId fusedV = v < fusedStoreVal_.size() ? fusedStoreVal_[v] : kNoValue;
            if (fusedV != kNoValue) {
                LoadFusedStoreValToRax(fusedV);
            } else {
                const Src svv = Get(si.b);
                if (svv.kind == SrcKind::Imm) {
                    uint64_t x = svv.imm;
                    if (size < 8) x &= (uint64_t{1} << (8 * size)) - 1;
                    if (!swap)
                        x = size == 2 ? Bswap16(static_cast<uint16_t>(x))
                                      : size == 4 ? Bswap32(static_cast<uint32_t>(x)) : Bswap64(x);
                    if (size == 8) g.mov(rax, x);
                    else g.mov(eax, static_cast<uint32_t>(x));
                } else {
                    if (svv.kind == SrcKind::Reg && ((saveInt >> svv.reg) & 1)) {
                        if (size == 8) g.mov(rax, qword[rsp + savedOff(svv.reg)]);
                        else g.mov(eax, dword[rsp + savedOff(svv.reg)]);
                    } else {
                        LoadI(rax, si.b);
                    }
                    if (!swap) {
                        if (size == 2) g.rol(ax, 8);
                        else if (size == 4) g.bswap(eax);
                        else g.bswap(rax);
                    }
                }
            }
            const HelperStub stub =
                size == 1 ? kStubStore1 : size == 2 ? kStubStore2 : size == 4 ? kStubStore4 : kStubStore8;
            CallCode(Helper(stub));
        }
        if (pad) g.add(rsp, pad);
        for (int r = 16; r-- > 0;)
            if ((saveInt >> r) & 1) g.pop(R64(r));
        JmpHot(done);
    });
}

// ---------------------------------------------------------------------------------------------------------------

bool Emitter::Run(std::string* error) {
    g.setDefaultJmpNEAR(true);
    labels_.resize(f_.blocks.size());
    const std::vector<BlockId>& order = a_.order;
    if (cfg_.features.ssse3) {
        useCount_.assign(f_.insts.size(), 0);
        fusedStoreVal_.assign(f_.insts.size(), kNoValue);
        skipDef_.assign(f_.insts.size(), 0);
        for (BlockId b : order) {
            const auto& bi = f_.blocks[b].insts;
            const size_t np = f_.blocks[b].preds.size();
            for (ValueId v : bi) {
                const Inst& in = f_.insts[v];
                if (in.op == Op::Phi) {
                    if (a_.loc[v].kind == LocKind::None) continue;
                    for (size_t pi = 0; pi < np; ++pi) {
                        const ValueId a = f_.phiArgs[in.imm + pi];
                        if (a < useCount_.size()) ++useCount_[a];
                    }
                    continue;
                }
                ValueId ops[3];
                const uint32_t n = ValueOperands(in, ops);
                for (uint32_t k = 0; k < n; ++k)
                    if (ops[k] < useCount_.size()) ++useCount_[ops[k]];
            }
        }
    }
    // Check host stack headroom once at region entry when the region has >= 2 call sites, amortizing per-call checks.
    if (!env_.isOriginal && guest::IsFetchable(f_.entryPc)) {
        uint32_t callSites = 0;
        for (BlockId b : order) {
            const auto& bi = f_.blocks[b].insts;
            if (bi.empty()) continue;
            const Inst& term = f_.insts[bi.back()];
            if (term.op == Op::CallIndirect ||
                (term.op == Op::Call && guest::IsFetchable(static_cast<uint32_t>(term.imm))))
                ++callSites;
        }
        if (callSites >= 2) {
            stackCheckedAtEntry_ = true;
            curOp_ = Op::Call;
            const uint32_t before = Pos();
            Label& coldReset = NewLabel();
            g.cmp(rsp, qword[rbx + SlotDisp(abi::kSlotStackLimit)]);
            JccCold(kBe, coldReset);
            if (cfg_.byteStats) (*cfg_.byteStats)[static_cast<size_t>(Op::Call)] += Pos() - before;
            Cold([this, &coldReset] {
                g.L(coldReset);
                g.mov(eax, f_.entryPc);
                JmpCode(Helper(kStubReset));
            });
        }
    }
    auto isZeroEmit = [&](ValueId ev) -> bool {
        const Inst& ein = f_.insts[ev];
        if (ein.op == Op::Phi) return true;
        if (ev < skipDef_.size() && skipDef_[ev]) return true;
        if (!HasEffect(ein)) {
            const LocKind k = a_.loc[ev].kind;
            if (k == LocKind::None || k == LocKind::Remat) return true;
            if (k == LocKind::StateRemat && ein.op == Op::LoadReg) return true;
        }
        return false;
    };
    auto releaseFusedStore = [&](ValueId sv) {
        if (sv < fusedStoreVal_.size() && fusedStoreVal_[sv] != kNoValue) {
            const ValueId x = f_.insts[fusedStoreVal_[sv]].a;
            if (a_.loc[x].kind == LocKind::Vec) --deferredVecRef_[a_.loc[x].reg];
        }
    };
    for (size_t i = 0; i < order.size() && !failed_; ++i) {
        const BlockId b = order[i];
        const BlockId next = i + 1 < order.size() ? order[i + 1] : kNoBlock;
        std::memset(deferredVecRef_, 0, sizeof deferredVecRef_);
        ScanBlockFusions(b);
        g.L(labels_[b]);
        const auto& binsts = f_.blocks[b].insts;
        for (size_t ii = 0; ii < binsts.size() && !failed_; ++ii) {
            const ValueId v = binsts[ii];
            const Inst& in = f_.insts[v];
            if (in.op == Op::Phi) continue;
            if (v < skipDef_.size() && skipDef_[v]) {
                const ValueId x = in.a;
                if (a_.loc[x].kind == LocKind::Vec) ++deferredVecRef_[a_.loc[x].reg];
                continue;
            }
            if (!HasEffect(in)) {
                const LocKind k = a_.loc[v].kind;
                if (k == LocKind::None || k == LocKind::Remat) continue;
                if (k == LocKind::StateRemat && in.op == Op::LoadReg) continue;  // State already holds it
            }
            // SSSE3/AVX 16-byte contiguous guarded Load32 -> State::gpr batch (_restgpr / lmw).
            if (cfg_.features.ssse3 && IsGuardedLoad(in) && in.op == Op::Load32 && a_.loc[in.a].kind == LocKind::Int &&
                a_.loc[v].kind == LocKind::StateRemat && ii + 4 <= binsts.size()) {
                const int32_t rel0 = static_cast<int32_t>(in.imm);
                const int32_t disp0 = MemDisp(a_.loc[v]);
                bool ok = true;
                for (size_t j = 1; j < 4; ++j) {
                    const ValueId ev = binsts[ii + j];
                    const Inst& ein = f_.insts[ev];
                    if (!IsGuardedLoad(ein) || ein.op != Op::Load32 || ein.a != in.a ||
                        static_cast<int32_t>(ein.imm) != rel0 + static_cast<int32_t>(4 * j) ||
                        a_.loc[ev].kind != LocKind::StateRemat ||
                        MemDisp(a_.loc[ev]) != disp0 + static_cast<int32_t>(4 * j)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    const uint32_t before = Pos();
                    edgeBytes_ = 0;
                    curOp_ = Op::Load32;
                    BeginInstTemps(v, b);
                    for (size_t j = 1; j < 4; ++j) {
                        const ValueId ev = binsts[ii + j];
                        if (ev < a_.liveAcross.size()) {
                            const uint32_t lv = static_cast<uint32_t>(a_.liveAcross[ev].vecRegs);
                            // Keep live XMMs out of the free pool so TakeV prefers unused XMMs, but do NOT
                            // set vProtect_ — spilling a live XMM across this integer-only Load32 batch is safe.
                            vFree_ &= ~lv;
                        }
                    }
                    const Reg64 tok = R64(a_.loc[in.a].reg);
                    const Xmm xv = TakeV();
                    EmitSwap32x4Copy(xv, CtxAddr(disp0, 128), xword[tok + rel0]);
                    RestoreInstTemps();
                    if (cfg_.byteStats) (*cfg_.byteStats)[static_cast<size_t>(Op::Load32)] += Pos() - before - edgeBytes_;
                    ii += 3;
                    continue;
                }
            }
            auto deferSkipped = [&](size_t from, size_t to) {
                for (size_t s = from; s < to; ++s) {
                    const ValueId sv = binsts[s];
                    if (sv < skipDef_.size() && skipDef_[sv]) {
                        const ValueId x = f_.insts[sv].a;
                        if (a_.loc[x].kind == LocKind::Vec) ++deferredVecRef_[a_.loc[x].reg];
                    }
                }
            };
            // SSSE3/AVX fused single-use Load64 -> PsqUnpackF64 / BitsToF64 or Load32 -> SingleToDouble(nosnan).
            if (cfg_.features.ssse3 && (in.op == Op::Load64 || in.op == Op::Load32) && v < useCount_.size() &&
                useCount_[v] == 1 && a_.loc[v].kind != LocKind::StateRemat) {
                size_t jj = ii + 1;
                while (jj < binsts.size() && isZeroEmit(binsts[jj])) ++jj;
                if (jj < binsts.size()) {
                    const ValueId u = binsts[jj];
                    const Inst& uin = f_.insts[u];
                    const bool ok =
                        (in.op == Op::Load64 && (uin.op == Op::PsqUnpackF64 || uin.op == Op::BitsToF64) && uin.a == v) ||
                        (in.op == Op::Load32 && uin.op == Op::SingleToDouble && (uin.flags & kFlagNoSnan) && uin.a == v);
                    if (ok) {
                        deferSkipped(ii + 1, jj);
                        const uint32_t before = Pos();
                        edgeBytes_ = 0;
                        curOp_ = uin.op;
                        TryEmitFusedLoadFp(v, u, b);
                        if (cfg_.byteStats) (*cfg_.byteStats)[static_cast<size_t>(uin.op)] += Pos() - before - edgeBytes_;
                        ii = jj;
                        continue;
                    }
                }
            }
            // Coalesced consecutive guarded Store* run sharing one StoreGuard token: one test+js covers the whole run.
            // Skip zero-emission instructions (Remat constants, dead ops, fused store defs) between stores.
            if (IsGuardedStore(in) && a_.loc[in.a].kind == LocKind::Int) {
                std::vector<ValueId> srun;
                srun.push_back(v);
                size_t end = ii + 1;
                size_t lastStoreEnd = end;
                while (end < binsts.size()) {
                    const ValueId ev = binsts[end];
                    const Inst& ein = f_.insts[ev];
                    if (IsGuardedStore(ein) && ein.a == in.a) {
                        srun.push_back(ev);
                        ++end;
                        lastStoreEnd = end;
                    } else if (isZeroEmit(ev)) {
                        ++end;
                    } else {
                        break;
                    }
                }
                if (srun.size() >= 2) {
                    deferSkipped(ii + 1, lastStoreEnd);
                    const uint32_t before = Pos();
                    edgeBytes_ = 0;
                    curOp_ = in.op;
                    EmitGStoreRun(b, in.a, srun.data(), static_cast<uint32_t>(srun.size()));
                    for (ValueId sv : srun) releaseFusedStore(sv);
                    if (cfg_.byteStats) (*cfg_.byteStats)[static_cast<size_t>(in.op)] += Pos() - before - edgeBytes_;
                    ii = lastStoreEnd - 1;
                    continue;
                }
            }
            const uint32_t before = Pos();
            edgeBytes_ = 0;
            curOp_ = in.op;
            EmitInst(v, b, next);
            RestoreInstTemps();
            releaseFusedStore(v);
            if (cfg_.byteStats) (*cfg_.byteStats)[static_cast<size_t>(in.op)] += Pos() - before - edgeBytes_;
        }
    }
    for (size_t i = 0; i < hotStubs_.size() && !failed_; ++i) {
        const uint32_t before = Pos();
        hotStubs_[i]();
        if (cfg_.byteStats) (*cfg_.byteStats)[kStatColdBase + static_cast<size_t>(hotStubOp_[i])] += Pos() - before;
    }
    hotSize_ = Pos();
    inCold = true;
    for (size_t i = 0; i < cold_.size() && !failed_; ++i) {
        const uint32_t before = Pos();
        cold_[i]();
        if (cfg_.byteStats) (*cfg_.byteStats)[kStatColdBase + static_cast<size_t>(coldOp_[i])] += Pos() - before;
    }
    inCold = false;
    if (failed_) {
        if (error) *error = error_;
        return false;
    }
    return true;
}

}  // namespace poyo::backend::x64
