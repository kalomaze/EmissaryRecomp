#include "ir/verify.h"

#include "ir/analysis.h"
#include "ir/helpers.h"
#include "ir/print.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>

namespace poyo::ir {
namespace {

struct Checker {
    const Function& f;
    std::string* error;
    bool ok = true;

    bool Fail(const char* fmt, ...) __attribute__((format(printf, 2, 3))) {
        if (ok && error) {
            char buf[512];
            va_list ap;
            va_start(ap, fmt);
            std::vsnprintf(buf, sizeof buf, fmt, ap);
            va_end(ap);
            *error = buf;
        }
        ok = false;
        return false;
    }
};

bool TypeMatches(OperandKind k, Type operand, const Inst& inst) {
    switch (k) {
        case OperandKind::None: return false;
        case OperandKind::I32: return operand == Type::I32;
        case OperandKind::I64: return operand == Type::I64;
        case OperandKind::F64: return operand == Type::F64;
        case OperandKind::V128: return operand == Type::V128;
        case OperandKind::Same: return operand == inst.type;
        case OperandKind::Reg: return inst.imm < kRegCount && operand == RegType(static_cast<Reg>(inst.imm));
        case OperandKind::Block: return true;
    }
    return false;
}

}  // namespace

bool Verify(const Function& f, std::string* error) {
    Checker c{f, error};
    const uint32_t nb = static_cast<uint32_t>(f.blocks.size());
    const uint32_t nv = static_cast<uint32_t>(f.insts.size());
    if (nb == 0) return c.Fail("no blocks");
    if (!f.blocks[0].barrierEntry) return c.Fail("block0 is not barrier-entry");
    if (!f.blocks[0].preds.empty()) return c.Fail("block0 (the region entry) has predecessors");

    // Placement and block shape.
    std::vector<BlockId> where(nv, kNoBlock);
    std::vector<uint32_t> index(nv, ~0u);
    for (BlockId b = 0; b < nb; ++b) {
        const Block& block = f.blocks[b];
        if (block.insts.empty()) return c.Fail("block%u is empty", b);
        for (uint32_t i = 0; i < block.insts.size(); ++i) {
            const ValueId v = block.insts[i];
            if (v >= nv) return c.Fail("block%u holds v%u, out of range", b, v);
            if (where[v] != kNoBlock) return c.Fail("v%u is placed twice (block%u and block%u)", v, where[v], b);
            where[v] = b;
            index[v] = i;
            const bool last = i + 1 == block.insts.size();
            const bool term = IsTerminator(f.insts[v].op);
            if (last && !term) return c.Fail("block%u does not end with a terminator", b);
            if (!last && term) return c.Fail("block%u v%u: terminator %s before the end", b, v, OpName(f.insts[v].op));
        }
    }

    // Edges: successor ids, predecessor multisets, barrier-entry rules.
    std::vector<std::vector<BlockId>> edgesInto(nb);
    for (BlockId b = 0; b < nb; ++b) {
        const Inst& t = f.insts[f.blocks[b].insts.back()];
        if (t.op == Op::Jump && t.imm >= nb) return c.Fail("block%u: Jump to block%u, out of range", b, uint32_t(t.imm));
        if (t.op == Op::Branch && ((t.imm & 0xFFFFFFFFu) >= nb || (t.imm >> 32) >= nb))
            return c.Fail("block%u: Branch target out of range", b);
        if (t.op == Op::Call && t.a >= nb) return c.Fail("block%u: Call continuation out of range", b);
        if (t.op == Op::CallIndirect && t.b >= nb) return c.Fail("block%u: CallIndirect continuation out of range", b);
        BlockId succ[2];
        const uint32_t ns = Successors(f, b, succ);
        for (uint32_t i = 0; i < ns; ++i) {
            edgesInto[succ[i]].push_back(b);
            const bool isCall = t.op == Op::Call || t.op == Op::CallIndirect;
            if (isCall && !f.blocks[succ[i]].barrierEntry)
                return c.Fail("block%u: call continuation block%u is not barrier-entry", b, succ[i]);
            if (!isCall && f.blocks[succ[i]].barrierEntry)
                return c.Fail("block%u: %s reaches barrier-entry block%u", b, OpName(t.op), succ[i]);
        }
    }
    for (BlockId b = 0; b < nb; ++b) {
        std::vector<BlockId> want = edgesInto[b];
        std::vector<BlockId> have = f.blocks[b].preds;
        std::sort(want.begin(), want.end());
        std::sort(have.begin(), have.end());
        if (want != have) return c.Fail("block%u: predecessor list does not match the terminators' edges", b);
        if (b != 0 && f.blocks[b].barrierEntry && f.blocks[b].preds.size() != 1)
            return c.Fail("block%u: barrier-entry block with %zu predecessors", b, f.blocks[b].preds.size());
    }

    // Per-instruction checks.
    for (BlockId b = 0; b < nb; ++b) {
        const Block& block = f.blocks[b];
        bool phiZone = true;
        for (ValueId v : block.insts) {
            const Inst& inst = f.insts[v];
            const OpInfo& info = GetOpInfo(inst.op);
            if (inst.op >= Op::Count) return c.Fail("block%u v%u: bad op", b, v);
            if (inst.op == Op::Phi) {
                if (!phiZone) return c.Fail("block%u v%u: Phi after a non-phi instruction", b, v);
                if (block.barrierEntry) return c.Fail("block%u v%u: Phi in a barrier-entry block", b, v);
                if (inst.a != block.preds.size())
                    return c.Fail("block%u v%u: Phi has %u arguments for %zu predecessors", b, v, inst.a,
                                  block.preds.size());
                if (inst.imm + inst.a > f.phiArgs.size()) return c.Fail("block%u v%u: Phi arguments out of range", b, v);
                if (inst.type == Type::None) return c.Fail("block%u v%u: Phi without a type", b, v);
                for (uint32_t i = 0; i < inst.a; ++i) {
                    const ValueId arg = f.phiArgs[inst.imm + i];
                    if (arg >= nv || where[arg] == kNoBlock)
                        return c.Fail("block%u v%u: Phi argument %u (v%u) is not a placed value", b, v, i, arg);
                    if (f.insts[arg].type != inst.type)
                        return c.Fail("block%u v%u: Phi argument v%u has type %s, want %s", b, v, arg,
                                      TypeName(f.insts[arg].type), TypeName(inst.type));
                }
                continue;
            }
            phiZone = false;

            // Flags inherent to the op.
            if ((info.flags & kOpSideEffect) && !(inst.flags & kFlagSideEffect))
                return c.Fail("block%u v%u (%s): missing the side-effect flag", b, v, info.name);
            if ((info.flags & kOpBarrier) && !(inst.flags & kFlagBarrier))
                return c.Fail("block%u v%u (%s): missing the barrier flag", b, v, info.name);

            // Operands.
            if (inst.op == Op::CallHelper) {
                const HelperId id = HelperOf(inst);
                if (static_cast<uint32_t>(id) >= static_cast<uint32_t>(HelperId::Count))
                    return c.Fail("block%u v%u: unknown helper %u", b, v, static_cast<uint32_t>(id));
                const HelperInfo& h = GetHelperInfo(id);
                const ValueId args[3] = {inst.a, inst.b, inst.c};
                for (uint32_t i = 0; i < 3; ++i) {
                    if (i < h.numArgs) {
                        if (args[i] >= nv || where[args[i]] == kNoBlock)
                            return c.Fail("block%u v%u (%s): argument %u is not a placed value", b, v, h.name, i);
                        if (f.insts[args[i]].type != h.args[i])
                            return c.Fail("block%u v%u (%s): argument %u has the wrong type", b, v, h.name, i);
                    } else if (args[i] != kNoValue) {
                        return c.Fail("block%u v%u (%s): too many arguments", b, v, h.name);
                    }
                }
                if (inst.type != h.result) return c.Fail("block%u v%u (%s): wrong result type", b, v, h.name);
                if ((h.instFlags & ~inst.flags) & (kFlagSideEffect | kFlagBarrier))
                    return c.Fail("block%u v%u (%s): missing the helper's flags", b, v, h.name);
            } else {
                const ValueId fields[3] = {inst.a, inst.b, inst.c};
                for (uint32_t i = 0; i < 3; ++i) {
                    const OperandKind k = info.operands[i];
                    if (i >= info.numOperands) {
                        if (fields[i] != kNoValue && inst.op != Op::Phi)
                            return c.Fail("block%u v%u (%s): operand %u set but unused by the op", b, v, info.name, i);
                        continue;
                    }
                    if (k == OperandKind::Block) continue;
                    const ValueId u = fields[i];
                    if (u >= nv || where[u] == kNoBlock)
                        return c.Fail("block%u v%u (%s): operand %u (v%u) is not a placed value", b, v, info.name, i, u);
                    const OperandKind expected =
                        (i == 0 && (inst.flags & kFlagGuarded) && (IsLoadOp(inst.op) || IsStoreOp(inst.op)))
                            ? OperandKind::I64
                            : k;
                    if (!TypeMatches(expected, f.insts[u].type, inst))
                        return c.Fail("block%u v%u (%s): operand %u (v%u) has type %s", b, v, info.name, i, u,
                                      TypeName(f.insts[u].type));
                }
                // Result type.
                switch (info.resultRule) {
                    case ResultRule::None:
                        if (inst.type != Type::None) return c.Fail("block%u v%u (%s): has a result type", b, v, info.name);
                        break;
                    case ResultRule::Fixed:
                        if (inst.type != info.result)
                            return c.Fail("block%u v%u (%s): result type %s, want %s", b, v, info.name,
                                          TypeName(inst.type), TypeName(info.result));
                        break;
                    case ResultRule::Reg:
                        if (inst.imm >= kRegCount || inst.type != RegType(static_cast<Reg>(inst.imm)))
                            return c.Fail("block%u v%u (%s): result type does not match the register", b, v, info.name);
                        break;
                    case ResultRule::Any:
                        if (inst.op == Op::Select && inst.type != f.insts[inst.b].type)
                            return c.Fail("block%u v%u (Select): result type differs from its operands", b, v);
                        break;
                }
            }
            // Immediates.
            switch (inst.op) {
                case Op::LoadReg:
                case Op::StoreReg:
                    if (inst.imm >= kRegCount) return c.Fail("block%u v%u: register %llu out of range", b, v,
                                                             static_cast<unsigned long long>(inst.imm));
                    break;
                case Op::ShlI: case Op::ShrI: case Op::SarI: case Op::RotlI: case Op::CarrySarI:
                    if (inst.imm > 31) return c.Fail("block%u v%u (%s): shift %llu > 31", b, v, info.name,
                                                     static_cast<unsigned long long>(inst.imm));
                    break;
                case Op::CrBit:
                case Op::CrSetBit:
                    if (inst.imm > 3) return c.Fail("block%u v%u (%s): CR bit %llu > 3", b, v, info.name,
                                                    static_cast<unsigned long long>(inst.imm));
                    break;
                case Op::Ubfx:
                case Op::Bfi: {
                    const uint64_t lsb = inst.imm & 0xFFu;
                    const uint64_t width = (inst.imm >> 8) & 0xFFu;
                    if ((inst.imm >> 16) != 0 || width < 1 || width > 31 || lsb + width > 32)
                        return c.Fail("block%u v%u (%s): bad bitfield lsb=%llu width=%llu", b, v, info.name,
                                      static_cast<unsigned long long>(lsb), static_cast<unsigned long long>(width));
                    break;
                }
                default: break;
            }
        }
    }
    if (!c.ok) return false;

    // Dominance of uses (reachable blocks only; a use in a reachable block of a value in an unreachable one fails).
    const Dominators dom = ComputeDominators(f);
    for (BlockId b = 0; b < nb; ++b) {
        if (!dom.Reachable(b)) continue;
        const Block& block = f.blocks[b];
        for (uint32_t i = 0; i < block.insts.size(); ++i) {
            const ValueId v = block.insts[i];
            const Inst& inst = f.insts[v];
            if (inst.op == Op::Phi) {
                for (uint32_t k = 0; k < inst.a; ++k) {
                    const ValueId arg = f.phiArgs[inst.imm + k];
                    const BlockId p = block.preds[k];
                    if (!dom.Reachable(p)) continue;
                    if (!dom.Dominates(where[arg], p))
                        return c.Fail("block%u v%u (Phi): argument v%u does not dominate the end of block%u", b, v,
                                      arg, p);
                }
                continue;
            }
            bool bad = false;
            ForEachUse(f, v, [&](ValueId u) {
                if (bad) return;
                const BlockId d = where[u];
                if (d == b ? index[u] >= i : !dom.Dominates(d, b)) bad = true;
                if (bad) c.Fail("block%u v%u (%s): operand v%u does not dominate its use", b, v, OpName(inst.op), u);
            });
            if (bad) return false;
        }
    }

    // Nothing lives across a call: no value is live into a barrier-entry block.
    const Liveness live = ComputeLiveness(f);
    for (BlockId b = 0; b < nb; ++b) {
        if (!f.blocks[b].barrierEntry || !dom.Reachable(b)) continue;
        bool any = false;
        ValueId first = kNoValue;
        live.ForEachIn(b, [&](uint32_t v) {
            if (!any) first = v;
            any = true;
        });
        if (any) return c.Fail("block%u: v%u is live into a barrier-entry block (used across a call)", b, first);
    }

    // Fusion markers.
    const std::vector<uint32_t> uses = UseCounts(f);
    for (BlockId b = 0; b < nb; ++b) {
        for (ValueId v : f.blocks[b].insts) {
            const Inst& inst = f.insts[v];
            if (inst.flags & kFlagFusedAddr) {
                if (inst.op != Op::Add || inst.type != Type::I32)
                    return c.Fail("block%u v%u (%s): address fusion flag on an op other than Add", b, v, OpName(inst.op));
            }
            if ((inst.flags & kFlagNoSnan) && inst.op != Op::SingleToDouble && inst.op != Op::DoubleToSingle)
                return c.Fail("block%u v%u (%s): kFlagNoSnan on an op other than SingleToDouble/DoubleToSingle", b, v,
                              OpName(inst.op));
            if ((inst.flags & kFlagGuarded) && !IsLoadOp(inst.op) && !IsStoreOp(inst.op))
                return c.Fail("block%u v%u (%s): kFlagGuarded on an op other than Load*/Store*", b, v,
                              OpName(inst.op));
            if (!(inst.flags & kFlagFusedCmp)) continue;
            if (inst.op == Op::Branch) {
                const Inst& cond = f.insts[inst.a];
                if (cond.op == Op::RegionValid) {
                    if (!(cond.flags & kFlagFusedCmp) || uses[inst.a] != 1 || where[inst.a] != b)
                        return c.Fail("block%u v%u: fused Branch whose RegionValid is not fused single-use in block", b,
                                      v);
                    for (uint32_t k = index[inst.a] + 1; k + 1 < f.blocks[b].insts.size(); ++k) {
                        const Inst& mid = f.insts[f.blocks[b].insts[k]];
                        if ((mid.flags & (kFlagSideEffect | kFlagBarrier)) ||
                            (GetOpInfo(mid.op).flags & (kOpSideEffect | kOpBarrier)))
                            return c.Fail("block%u v%u: side effect between fused RegionValid and Branch", b, v);
                    }
                } else {
                    if (cond.op != Op::CrBit || !(cond.flags & kFlagFusedCmp) || uses[inst.a] != 1 ||
                        where[inst.a] != b)
                        return c.Fail("block%u v%u: fused Branch whose condition is not a fused single-use CrBit", b, v);
                    const Inst& cmp = f.insts[cond.a];
                    const bool okCmp = cmp.op == Op::CmpS || cmp.op == Op::CmpU || cmp.op == Op::CmpF ||
                                       cmp.op == Op::PsCmp0 || cmp.op == Op::PsCmp1;
                    if (!okCmp || where[cond.a] != b)
                        return c.Fail("block%u v%u: fused Branch whose CrBit does not read a compare in the block", b,
                                      v);
                    if (GetOpInfo(cmp.op).flags & kOpFloat) {
                        for (uint32_t k = index[cond.a] + 1; k + 1 < f.blocks[b].insts.size(); ++k) {
                            if (ModifiesFpEnv(f.insts[f.blocks[b].insts[k]]))
                                return c.Fail("block%u v%u: FP-env change between fused FP compare and Branch", b, v);
                        }
                    }
                }
            } else if (inst.op == Op::CrBit || inst.op == Op::RegionValid) {
                const Inst& t = f.insts[f.blocks[b].insts.back()];
                if (t.op != Op::Branch || t.a != v || !(t.flags & kFlagFusedCmp) || uses[v] != 1)
                    return c.Fail("block%u v%u: fused %s not consumed by a fused Branch", b, v, OpName(inst.op));
            } else if (inst.op == Op::And) {
                const Inst& t = f.insts[f.blocks[b].insts.back()];
                if (t.op != Op::Branch || !(t.flags & kFlagFusedCmp) || f.insts[t.a].op != Op::CrBit ||
                    (f.insts[t.a].imm & 3) != 2 || uses[v] != 1)
                    return c.Fail("block%u v%u: fused And not consumed by a fused EQ Branch", b, v);
                const ValueId cmpV = f.insts[t.a].a;
                const Inst& cmp = f.insts[cmpV];
                if ((cmp.op != Op::CmpS && cmp.op != Op::CmpU) || uses[cmpV] != 1 || cmp.a != v ||
                    f.insts[cmp.b].op != Op::ConstI32 || (f.insts[cmp.b].imm & 0xFFFFFFFFu) != 0)
                    return c.Fail("block%u v%u: fused And not consumed by a single-use compare-with-zero", b, v);
            } else {
                return c.Fail("block%u v%u (%s): fusion flag on an op that cannot fuse", b, v, OpName(inst.op));
            }
        }
    }
    // Fused addresses: every use is a plain load / store's address (and not also its stored value).
    for (BlockId b = 0; b < nb; ++b)
        for (ValueId v : f.blocks[b].insts) {
            const Inst& inst = f.insts[v];
            bool bad = false;
            ForEachUse(f, v, [&](ValueId u) {
                if (u < f.insts.size() && (f.insts[u].flags & kFlagFusedAddr) &&
                    (!IsPlainMemoryOp(inst) || inst.a != u || (IsStoreOp(inst.op) && inst.b == u)))
                    bad = true;
            });
            if (bad) return c.Fail("block%u v%u (%s): uses a fused address other than as its address", b, v, OpName(inst.op));
        }
    // Guarded stores / loads (ir.h): a guard token is read only by guarded accesses placed after it in its block,
    // within the guard's range, and for StoreGuard with nothing in between that ends a store group.
    for (BlockId b = 0; b < nb; ++b) {
        const Block& block = f.blocks[b];
        for (uint32_t i = 0; i < block.insts.size(); ++i) {
            const ValueId v = block.insts[i];
            const Inst& inst = f.insts[v];
            if (inst.op == Op::StoreGuard && (GuardSpan(inst) == 0 || GuardSpan(inst) > kMaxGuardSpan))
                return c.Fail("block%u v%u (StoreGuard): span %u out of range", b, v, GuardSpan(inst));
            if (inst.op == Op::LoadGuard && (GuardSpan(inst) == 0 || GuardSpan(inst) > kMaxLoadGuardSpan))
                return c.Fail("block%u v%u (LoadGuard): span %u out of range", b, v, GuardSpan(inst));
            bool badStoreTok = false, badLoadTok = false;
            ForEachUse(f, v, [&](ValueId u) {
                if (u < nv && f.insts[u].op == Op::StoreGuard && (!IsGuardedStore(inst) || inst.a != u || inst.b == u))
                    badStoreTok = true;
                if (u < nv && f.insts[u].op == Op::LoadGuard && (!IsGuardedLoad(inst) || inst.a != u))
                    badLoadTok = true;
            });
            if (badStoreTok)
                return c.Fail("block%u v%u (%s): uses a StoreGuard token other than as a guarded Store's", b, v,
                              OpName(inst.op));
            if (badLoadTok)
                return c.Fail("block%u v%u (%s): uses a LoadGuard token other than as a guarded Load's", b, v,
                              OpName(inst.op));
            if (IsGuardedStore(inst)) {
                const ValueId g = inst.a;
                if (f.insts[g].op != Op::StoreGuard || where[g] != b || index[g] >= i)
                    return c.Fail("block%u v%u (%s): its guard is not an earlier StoreGuard of the block", b, v,
                                  OpName(inst.op));
                const uint32_t span = GuardSpan(f.insts[g]);
                const uint32_t bytes = StoreBytes(inst.op);
                if (inst.imm > span || bytes > span - inst.imm)
                    return c.Fail("block%u v%u (%s): bytes outside the guard's range", b, v, OpName(inst.op));
                for (uint32_t k = index[g] + 1; k < i; ++k)
                    if (BreaksStoreGroup(f.insts[block.insts[k]]))
                        return c.Fail("block%u v%u (%s): v%u between it and its guard ends the group", b, v,
                                      OpName(inst.op), block.insts[k]);
            }
            if (IsGuardedLoad(inst)) {
                const ValueId g = inst.a;
                if (f.insts[g].op != Op::LoadGuard || where[g] != b || index[g] >= i)
                    return c.Fail("block%u v%u (%s): its guard is not an earlier LoadGuard of the block", b, v,
                                  OpName(inst.op));
                const uint32_t span = GuardSpan(f.insts[g]);
                const uint32_t bytes = LoadBytes(inst.op);
                if (inst.imm > span || bytes > span - inst.imm)
                    return c.Fail("block%u v%u (%s): bytes outside the load guard's range", b, v, OpName(inst.op));
            }
        }
    }
    return c.ok;
}

}  // namespace poyo::ir
