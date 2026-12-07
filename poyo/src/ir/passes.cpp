#include "ir/passes.h"

#include "base/base.h"
#include "ir/analysis.h"
#include "ir/eval.h"
#include "isa/fp.h"
#include "mem/guest_map.h"

#include <algorithm>

namespace poyo::ir {
namespace {

// Value replacement: map[v] = w means every use of v becomes w (chains resolved).
struct Replacer {
    std::vector<ValueId> map;
    size_t size = 0;
    bool any = false;
    explicit Replacer(const Function& f) : size(f.insts.size()) {}
    void Reset(size_t n) {
        size = n;
        if (any) {
            map.assign(n, kNoValue);
            any = false;
        }
    }
    ValueId Get(ValueId v) {
        if (!any || v >= map.size()) return v;
        if (map[v] == kNoValue) return v;
        ValueId r = map[v];
        while (r < map.size() && map[r] != kNoValue) r = map[r];
        while (v != r && map[v] != kNoValue) {
            const ValueId next = map[v];
            map[v] = r;
            v = next;
        }
        return r;
    }
    void Replace(ValueId v, ValueId with) {
        if (Get(with) != v) {
            if (!any) {
                if (map.size() < size) map.assign(size, kNoValue);
                else std::fill(map.begin(), map.end(), kNoValue);
            }
            if (v >= map.size()) map.resize(v + 1, kNoValue);
            map[v] = with;
            any = true;
        }
    }
};

// Flat CSR use-list: 2 allocations total instead of nv heap-allocated inner vectors.
struct FlatUses {
    std::vector<uint32_t> off;
    std::vector<ValueId> edges;
    void Build(const Function& f) {
        const uint32_t nv = static_cast<uint32_t>(f.insts.size());
        off.assign(nv + 1, 0);
        for (const Block& b : f.blocks) {
            for (ValueId v : b.insts) {
                const Inst& in = f.insts[v];
                if (in.op == Op::Phi) {
                    for (uint32_t k = 0; k < in.a; ++k) ++off[f.phiArgs[in.imm + k] + 1];
                } else {
                    ValueId ops[3];
                    const uint32_t n = ValueOperands(in, ops);
                    for (uint32_t k = 0; k < n; ++k) ++off[ops[k] + 1];
                }
            }
        }
        for (uint32_t i = 0; i < nv; ++i) off[i + 1] += off[i];
        edges.resize(off[nv]);
        std::vector<uint32_t> cur(off.begin(), off.begin() + nv);
        for (const Block& b : f.blocks) {
            for (ValueId v : b.insts) {
                const Inst& in = f.insts[v];
                if (in.op == Op::Phi) {
                    for (uint32_t k = 0; k < in.a; ++k) {
                        const ValueId u = f.phiArgs[in.imm + k];
                        edges[cur[u]++] = v;
                    }
                } else {
                    ValueId ops[3];
                    const uint32_t n = ValueOperands(in, ops);
                    for (uint32_t k = 0; k < n; ++k) {
                        const ValueId u = ops[k];
                        edges[cur[u]++] = v;
                    }
                }
            }
        }
    }
    bool empty(ValueId v) const noexcept { return off[v] == off[v + 1]; }
    std::span<const ValueId> operator[](ValueId v) const noexcept {
        return {edges.data() + off[v], off[v + 1] - off[v]};
    }
};

inline void RewriteOperands(Inst& inst, Replacer& r) {
    if (!r.any || inst.op == Op::Phi) return;
    if (inst.op == Op::CallHelper) {
        if (inst.a != kNoValue) inst.a = r.Get(inst.a);
        if (inst.b != kNoValue) inst.b = r.Get(inst.b);
        if (inst.c != kNoValue) inst.c = r.Get(inst.c);
        return;
    }
    const OpInfo& info = GetOpInfo(inst.op);
    const uint8_t n = info.numOperands;
    if (n >= 1 && info.operands[0] != OperandKind::Block && inst.a != kNoValue) inst.a = r.Get(inst.a);
    if (n >= 2 && info.operands[1] != OperandKind::Block && inst.b != kNoValue) inst.b = r.Get(inst.b);
    if (n >= 3 && info.operands[2] != OperandKind::Block && inst.c != kNoValue) inst.c = r.Get(inst.c);
}

// Rewrites every operand and phi argument through r and drops replaced values from their blocks.
void ApplyReplacements(Function& f, Replacer& r) {
    if (!r.any) return;
    for (Block& block : f.blocks) {
        std::erase_if(block.insts, [&](ValueId v) { return v < r.map.size() && r.map[v] != kNoValue; });
        for (ValueId v : block.insts) RewriteOperands(f.insts[v], r);
    }
    for (ValueId& arg : f.phiArgs) arg = r.Get(arg);
}

bool IsConst(const Inst& i) { return i.op == Op::ConstI32 || i.op == Op::ConstI64 || i.op == Op::ConstF64; }

void MakeConst(Inst& inst, uint64_t bits) {
    inst.op = inst.type == Type::I64 ? Op::ConstI64 : inst.type == Type::F64 ? Op::ConstF64 : Op::ConstI32;
    inst.imm = inst.type == Type::I32 ? (bits & 0xFFFFFFFFu) : bits;
    inst.a = inst.b = inst.c = kNoValue;
    inst.flags = 0;
}

// Removes pred index k from block b: the pred entry and every phi's argument k.
void RemovePredAt(Function& f, BlockId b, uint32_t k) {
    Block& block = f.blocks[b];
    for (ValueId v : block.insts) {
        Inst& inst = f.insts[v];
        if (inst.op != Op::Phi) break;
        const uint64_t start = inst.imm;
        for (uint32_t i = k; i + 1 < inst.a; ++i) f.phiArgs[start + i] = f.phiArgs[start + i + 1];
        --inst.a;
    }
    block.preds.erase(block.preds.begin() + k);
}

}  // namespace

bool EliminateDeadCode(Function& f) {
    const uint32_t nv = static_cast<uint32_t>(f.insts.size());
    std::vector<uint8_t> live(nv, 0);
    std::vector<ValueId> work;
    work.reserve(nv);
    size_t totalPlaced = 0;
    for (const Block& block : f.blocks) {
        totalPlaced += block.insts.size();
        for (ValueId v : block.insts) {
            const Inst& inst = f.insts[v];
            if ((inst.flags & (kFlagSideEffect | kFlagBarrier)) ||
                (GetOpInfo(inst.op).flags & (kOpSideEffect | kOpTerminator))) {
                live[v] = 1;
                work.push_back(v);
            }
        }
    }
    size_t liveCount = work.size();
    auto mark = [&](ValueId u) {
        if (u < nv && !live[u]) {
            live[u] = 1;
            ++liveCount;
            work.push_back(u);
        }
    };
    while (!work.empty()) {
        const ValueId v = work.back();
        work.pop_back();
        const Inst& inst = f.insts[v];
        if (inst.op == Op::Phi) {
            for (uint32_t k = 0; k < inst.a; ++k) mark(f.phiArgs[inst.imm + k]);
        } else if (inst.op == Op::CallHelper) {
            if (inst.a != kNoValue) mark(inst.a);
            if (inst.b != kNoValue) mark(inst.b);
            if (inst.c != kNoValue) mark(inst.c);
        } else {
            const OpInfo& info = GetOpInfo(inst.op);
            const uint8_t n = info.numOperands;
            if (n >= 1 && info.operands[0] != OperandKind::Block) mark(inst.a);
            if (n >= 2 && info.operands[1] != OperandKind::Block) mark(inst.b);
            if (n >= 3 && info.operands[2] != OperandKind::Block) mark(inst.c);
        }
    }
    if (liveCount == totalPlaced) return false;
    bool changed = false;
    for (Block& block : f.blocks) {
        const size_t before = block.insts.size();
        std::erase_if(block.insts, [&](ValueId v) { return !live[v]; });
        changed |= block.insts.size() != before;
    }
    return changed;
}

bool FoldConstants(Function& f) {
    bool changedAny = false;
    Replacer r(f);
    std::vector<BlockId> rpo;
    const bool singleBlock = f.blocks.size() == 1;
    if (!singleBlock) rpo = ReversePostOrder(f);
    const BlockId zero = 0;
    bool cfgChanged = false;
    for (int round = 0; round < 8; ++round) {
        bool changed = false;
        r.Reset(f.insts.size());
        if (cfgChanged) {
            rpo = ReversePostOrder(f);
            cfgChanged = false;
        }
        const BlockId* blkData = (singleBlock && rpo.empty()) ? &zero : rpo.data();
        const size_t blkCount = (singleBlock && rpo.empty()) ? 1 : rpo.size();
        for (size_t bi = 0; bi < blkCount; ++bi) {
            const BlockId b = blkData[bi];
            for (ValueId v : f.blocks[b].insts) {
                Inst& inst = f.insts[v];
                if (inst.op == Op::Phi || (r.any && v < r.map.size() && r.map[v] != kNoValue)) continue;
                RewriteOperands(inst, r);
                const Op op = inst.op;
                auto isC = [&](ValueId x) { return x != kNoValue && IsConst(f.insts[x]); };
                auto cval = [&](ValueId x) { return f.insts[x].imm; };
                auto replaceWith = [&](ValueId x) {
                    r.Replace(v, x);
                    changed = true;
                };
                auto toConst = [&](uint64_t bits) {
                    MakeConst(inst, bits);
                    changed = true;
                };

                if (op == Op::Branch) {
                    if (!isC(inst.a)) continue;
                    cfgChanged = true;
                    const BlockId t = static_cast<BlockId>(inst.imm), e = static_cast<BlockId>(inst.imm >> 32);
                    const bool cond = static_cast<uint32_t>(cval(inst.a)) != 0;
                    const BlockId keep = cond ? t : e, drop = cond ? e : t;
                    inst.op = Op::Jump;
                    inst.a = kNoValue;
                    inst.imm = keep;
                    inst.flags = kFlagSideEffect;
                    // Remove one edge b -> drop (when both arms were the same block, b is listed twice there).
                    const auto& dp = f.blocks[drop].preds;
                    uint32_t k = ~0u;
                    for (uint32_t i = static_cast<uint32_t>(dp.size()); i-- > 0;)
                        if (dp[i] == b) {
                            k = i;
                            break;
                        }
                    if (k != ~0u) RemovePredAt(f, drop, k);
                    changed = true;
                    continue;
                }
                if (op == Op::DoubleToSingle) {
                    const Inst& src = f.insts[inst.a];
                    if (src.op == Op::SingleToDouble) {
                        // ConvertToSingle(ConvertToDouble(x)) === x bit-for-bit for all 2^32 u32 inputs
                        // (including denormals, -0.0, infinities, QNaN, and SNaN).
                        replaceWith(src.a);
                        continue;
                    }
                    if (src.op == Op::ConstF64) {
                        toConst(isa::ConvertToSingle(BitCast<double>(src.imm)));
                        continue;
                    }
                } else if (op == Op::SingleToDouble && f.insts[inst.a].op == Op::ConstI32) {
                    toConst(BitCast<uint64_t>(isa::ConvertToDouble(static_cast<uint32_t>(f.insts[inst.a].imm))));
                    continue;
                }
                if (!IsPureScalar(op) || IsConst(inst) || inst.type == Type::V128) continue;

                // Commutative integer ops: constant on the right.
                if ((GetOpInfo(op).flags & kOpCommutative) && GetOpInfo(op).numOperands == 2 && isC(inst.a) &&
                    !isC(inst.b)) {
                    std::swap(inst.a, inst.b);
                    changed = true;
                }
                ValueId ops[3];
                const uint32_t n = ValueOperands(inst, ops);
                bool allConst = true;
                for (uint32_t i = 0; i < n; ++i) allConst &= isC(ops[i]);
                if (allConst) {
                    toConst(EvalPure(op, n > 0 ? cval(ops[0]) : 0, n > 1 ? cval(ops[1]) : 0, n > 2 ? cval(ops[2]) : 0,
                                     inst.imm));
                    continue;
                }
                const ValueId a = inst.a, bb = inst.b;
                const bool bc = n > 1 && isC(bb);
                const uint32_t bk = bc ? static_cast<uint32_t>(cval(bb)) : 0;
                switch (op) {
                    case Op::Add:
                    case Op::Or:
                    case Op::Xor:
                        if (bc && bk == 0) replaceWith(a);
                        else if (op == Op::Or && bc && bk == 0xFFFFFFFFu) toConst(0xFFFFFFFFu);
                        else if (op == Op::Or && a == bb) replaceWith(a);
                        else if (op == Op::Xor && a == bb) toConst(0);
                        break;
                    case Op::Sub:
                        if (bc && bk == 0) replaceWith(a);
                        else if (a == bb) toConst(0);
                        break;
                    case Op::Mul:
                        if (bc && bk == 1) replaceWith(a);
                        else if (bc && bk == 0) toConst(0);
                        break;
                    case Op::And:
                        if (bc && bk == 0) toConst(0);
                        else if (bc && bk == 0xFFFFFFFFu) replaceWith(a);
                        else if (a == bb) replaceWith(a);
                        break;
                    case Op::Shl:
                    case Op::Shr:
                    case Op::Sar:
                    case Op::Rotl:
                        if (!bc) break;
                        if (op != Op::Rotl && (bk & 0x20)) {
                            if (op == Op::Sar) {
                                inst.op = Op::SarI;
                                inst.imm = 31;
                                inst.b = kNoValue;
                                changed = true;
                            } else {
                                toConst(0);
                            }
                        } else if ((bk & 31) == 0) {
                            replaceWith(a);
                        } else {
                            inst.op = op == Op::Shl ? Op::ShlI : op == Op::Shr ? Op::ShrI : op == Op::Sar ? Op::SarI
                                                                                                         : Op::RotlI;
                            inst.imm = bk & 31;
                            inst.b = kNoValue;
                            changed = true;
                        }
                        break;
                    case Op::ShlI:
                    case Op::ShrI:
                    case Op::SarI:
                    case Op::RotlI:
                        if ((inst.imm & 31) == 0) replaceWith(a);
                        break;
                    case Op::Select:
                        if (isC(a)) replaceWith(static_cast<uint32_t>(cval(a)) ? inst.b : inst.c);
                        else if (inst.b == inst.c) replaceWith(inst.b);
                        break;
                    case Op::Trunc:
                        if (f.insts[a].op == Op::ZExt) replaceWith(f.insts[a].a);
                        break;
                    case Op::CarryAdd:
                    case Op::OvAdd:
                        if (bc && bk == 0) toConst(0);
                        break;
                    case Op::Adde:
                    case Op::CarryAdde:
                    case Op::OvAdde:
                        if (isC(inst.c) && static_cast<uint32_t>(cval(inst.c)) == 0) {
                            inst.op = op == Op::Adde ? Op::Add : op == Op::CarryAdde ? Op::CarryAdd : Op::OvAdd;
                            inst.c = kNoValue;
                            changed = true;
                        }
                        break;
                    case Op::CrWithSo:
                        if (bc && bk == 0) replaceWith(a);
                        break;
                    default: break;
                }
            }
        }
        ApplyReplacements(f, r);
        changedAny |= changed;
        if (!changed) break;
    }
    return changedAny;
}

bool RemoveUnreachableBlocks(Function& f) {
    const std::vector<BlockId> rpo = ReversePostOrder(f);
    if (rpo.size() == f.blocks.size()) return false;
    const uint32_t nb = static_cast<uint32_t>(f.blocks.size());
    std::vector<uint8_t> reach(nb, 0);
    for (BlockId b : rpo) reach[b] = 1;
    // Edges from unreachable blocks leave their (reachable) successors.
    for (BlockId b = 0; b < nb; ++b) {
        if (!reach[b]) continue;
        for (uint32_t k = static_cast<uint32_t>(f.blocks[b].preds.size()); k-- > 0;)
            if (!reach[f.blocks[b].preds[k]]) RemovePredAt(f, b, k);
    }
    std::vector<BlockId> newId(nb, kNoBlock);
    std::vector<Block> blocks;
    for (BlockId b = 0; b < nb; ++b) {
        if (!reach[b]) continue;
        newId[b] = static_cast<BlockId>(blocks.size());
        blocks.push_back(std::move(f.blocks[b]));
    }
    for (Block& block : blocks) {
        for (BlockId& p : block.preds) p = newId[p];
        Inst& t = f.insts[block.insts.back()];
        switch (t.op) {
            case Op::Jump: t.imm = newId[t.imm]; break;
            case Op::Branch:
                t.imm = newId[t.imm & 0xFFFFFFFFu] | (static_cast<uint64_t>(newId[t.imm >> 32]) << 32);
                break;
            case Op::Call: t.a = newId[t.a]; break;
            case Op::CallIndirect: t.b = newId[t.b]; break;
            default: break;
        }
    }
    f.blocks = std::move(blocks);
    return true;
}

bool CleanupPhis(Function& f) {
    bool changedAny = false;
    while (true) {
        bool changed = false;
        Replacer r(f);
        for (const Block& block : f.blocks) {
            for (ValueId v : block.insts) {
                const Inst& inst = f.insts[v];
                if (inst.op != Op::Phi) break;
                ValueId same = kNoValue;
                bool trivial = true;
                for (uint32_t i = 0; i < inst.a; ++i) {
                    const ValueId arg = r.Get(f.phiArgs[inst.imm + i]);
                    if (arg == v || arg == same) continue;
                    if (same != kNoValue) {
                        trivial = false;
                        break;
                    }
                    same = arg;
                }
                if (trivial && same != kNoValue) {
                    r.Replace(v, same);
                    changed = true;
                }
            }
        }
        if (!changed) break;
        ApplyReplacements(f, r);
        changedAny = true;
    }
    return changedAny;
}

bool ForwardRegLoads(Function& f) {
    bool changed = false;
    Replacer r(f);
    std::vector<ValueId> known(kRegCount, kNoValue);
    for (Block& block : f.blocks) {
        std::fill(known.begin(), known.end(), kNoValue);
        std::vector<ValueId> drop;
        for (ValueId v : block.insts) {
            Inst& inst = f.insts[v];
            RewriteOperands(inst, r);
            if (inst.flags & kFlagBarrier) {
                std::fill(known.begin(), known.end(), kNoValue);
                continue;
            }
            if (inst.op == Op::LoadReg) {
                ValueId& k = known[inst.imm];
                if (k != kNoValue) {
                    r.Replace(v, k);
                    changed = true;
                } else {
                    k = v;
                }
            } else if (inst.op == Op::StoreReg) {
                ValueId& k = known[inst.imm];
                if (k == inst.a) {
                    drop.push_back(v);
                    changed = true;
                } else if (RegStateSize(static_cast<Reg>(inst.imm)) == 1) {
                    // 1-byte State slots truncate on store and zero-extend on load; never forward raw I32 directly.
                    k = kNoValue;
                } else {
                    k = inst.a;
                }
            }
        }
        if (!drop.empty())
            std::erase_if(block.insts, [&](ValueId v) { return std::find(drop.begin(), drop.end(), v) != drop.end(); });
    }
    ApplyReplacements(f, r);
    return changed;
}

bool EliminateDeadStores(Function& f) {
    bool changed = false;
    std::vector<ValueId> pending(kRegCount, kNoValue);
    for (Block& block : f.blocks) {
        std::fill(pending.begin(), pending.end(), kNoValue);
        std::vector<ValueId> drop;
        for (ValueId v : block.insts) {
            const Inst& inst = f.insts[v];
            if (inst.flags & kFlagBarrier) {
                std::fill(pending.begin(), pending.end(), kNoValue);
            } else if (inst.op == Op::LoadReg) {
                pending[inst.imm] = kNoValue;
            } else if (inst.op == Op::StoreReg) {
                if (pending[inst.imm] != kNoValue) {
                    drop.push_back(pending[inst.imm]);
                    changed = true;
                }
                pending[inst.imm] = v;
            }
        }
        if (!drop.empty())
            std::erase_if(block.insts, [&](ValueId v) { return std::find(drop.begin(), drop.end(), v) != drop.end(); });
    }
    return changed;
}

bool EliminateCleanValues(Function& f) {
    const uint32_t nb = static_cast<uint32_t>(f.blocks.size());
    if (nb == 0) return false;
    if (nb == 1) {
        // Single block: block 0 starts with unknown state and has no phis replaced from incoming state.
        ValueId known[kRegCount];
        std::fill_n(known, kRegCount, kNoValue);
        auto& insts = f.blocks[0].insts;
        size_t out = 0;
        bool changed = false;
        for (size_t i = 0; i < insts.size(); ++i) {
            const ValueId v = insts[i];
            const Inst& inst = f.insts[v];
            if (inst.op == Op::StoreReg && known[inst.imm] != kNoValue && known[inst.imm] == inst.a) {
                changed = true;
                continue;
            }
            StateTransfer(f, v, known);
            insts[out++] = v;
        }
        insts.resize(out);
        return changed;
    }
    const StateValues sv = ComputeStateValues(f);
    if (sv.nregs == 0) return false;
    const std::vector<BlockId> rpo = ReversePostOrder(f);
    bool changed = false;
    Replacer r(f);
    // Phis State already holds become loads.
    for (BlockId b : rpo) {
        if (f.blocks[b].barrierEntry) continue;
        const ValueId* in = sv.InRow(b);
        std::vector<ValueId> loads;
        for (uint32_t s = 0; s < sv.nregs; ++s) {
            const ValueId w = in[s];
            if (w == kNoValue || f.insts[w].op != Op::Phi || (r.any && w < r.map.size() && r.map[w] != kNoValue))
                continue;
            bool own = false;
            for (ValueId v : f.blocks[b].insts) {
                if (f.insts[v].op != Op::Phi) break;
                if (v == w) own = true;
            }
            if (!own) continue;
            const uint32_t reg = sv.regOf[s];
            Inst load;
            load.op = Op::LoadReg;
            load.type = RegType(static_cast<Reg>(reg));
            load.imm = reg;
            if (load.type != f.insts[w].type) continue;
            f.insts.push_back(load);
            const ValueId l = static_cast<ValueId>(f.insts.size() - 1);
            r.size = f.insts.size();
            r.Replace(w, l);
            loads.push_back(l);
        }
        if (loads.empty()) continue;
        auto& insts = f.blocks[b].insts;
        uint32_t i = 0;
        while (i < insts.size() && f.insts[insts[i]].op == Op::Phi) ++i;
        insts.insert(insts.begin() + i, loads.begin(), loads.end());
        changed = true;
    }
    // Stores of what State already holds.
    ValueId known[kRegCount];
    for (BlockId b : rpo) {
        const ValueId* in = sv.InRow(b);
        for (uint32_t s = 0; s < sv.nregs; ++s) known[s] = in[s] == kNoValue ? kNoValue : r.Get(in[s]);
        auto& insts = f.blocks[b].insts;
        size_t out = 0;
        for (size_t i = 0; i < insts.size(); ++i) {
            const ValueId v = insts[i];
            const Inst& inst = f.insts[v];
            if (inst.op == Op::StoreReg) {
                const uint8_t s = sv.slotOf[inst.imm];
                if (s != StateValues::kUntouched && known[s] != kNoValue && known[s] == r.Get(inst.a)) {
                    changed = true;
                    continue;
                }
            }
            StateTransferCompact(f, v, sv, known);
            if (inst.op == Op::StoreReg) {
                const uint8_t s = sv.slotOf[inst.imm];
                if (s != StateValues::kUntouched && known[s] != kNoValue) known[s] = r.Get(known[s]);
            }
            insts[out++] = v;
        }
        insts.resize(out);
    }
    ApplyReplacements(f, r);
    return changed;
}

void FuseCompareBranches(Function& f) {
    bool anyS2D = false, anyD2S = false, anyAdd = false;
    for (const Block& block : f.blocks)
        for (ValueId v : block.insts) {
            Inst& in = f.insts[v];
            in.flags &= static_cast<uint8_t>(~(kFlagFusedCmp | kFlagFusedAddr | kFlagNoSnan));
            if (in.op == Op::SingleToDouble) anyS2D = true;
            else if (in.op == Op::DoubleToSingle) anyD2S = true;
            else if (in.op == Op::Add && in.type == Type::I32) anyAdd = true;
        }
    const std::vector<uint32_t> uses = UseCounts(f);
    // NaN-oblivious SingleToDouble: if every use (transitively through lane/sign/select/phi ops) quiets NaNs or only
    // inspects NaN-ness, plain cvtss2sd / fcvt without the signaling-NaN check is bit-exact.
    if (anyS2D) {
        bool anyUsedS2D = false;
        for (const Block& block : f.blocks)
            for (ValueId v : block.insts)
                if (f.insts[v].op == Op::SingleToDouble && uses[v] > 0) {
                    anyUsedS2D = true;
                    break;
                }
        if (anyUsedS2D) {
            const uint32_t nv = static_cast<uint32_t>(f.insts.size());
            FlatUses useList;
            useList.Build(f);
            auto isQuietSink = [](const Inst& u, ValueId x) -> bool {
                switch (u.op) {
                    case Op::FAdd: case Op::FSub: case Op::FMul: case Op::FDiv:
                    case Op::FAddS: case Op::FSubS: case Op::FMulS: case Op::FDivS:
                    case Op::FMadd: case Op::FMsub: case Op::FNmadd: case Op::FNmsub:
                    case Op::FMaddS: case Op::FMsubS: case Op::FNmaddS: case Op::FNmsubS:
                    case Op::FRsp: case Op::FCtiw: case Op::FCtiwz: case Op::CmpF:
                    case Op::PsAdd: case Op::PsSub: case Op::PsMul: case Op::PsDiv:
                    case Op::PsMadd: case Op::PsMsub: case Op::PsNmadd: case Op::PsNmsub:
                    case Op::PsMuls0: case Op::PsMuls1: case Op::PsMadds0: case Op::PsMadds1:
                    case Op::PsSum0: case Op::PsSum1: case Op::PsCmp0: case Op::PsCmp1:
                        return true;
                    case Op::PsqStore: case Op::PsqStoreK:
                        return u.b == x && u.a != x && u.c != x;
                    case Op::PsqPackF64: case Op::PsqPackF32:
                        return true;
                    case Op::FSel: case Op::PsSel:
                        return u.a == x && u.b != x && u.c != x;
                    default:
                        return false;
                }
            };
            auto isPassthrough = [](const Inst& u, ValueId x) -> bool {
                switch (u.op) {
                    case Op::Dup: case Op::MakePair: case Op::InsertPs0: case Op::Ps0: case Op::Ps1:
                    case Op::FNeg: case Op::FAbs: case Op::FNabs:
                    case Op::PsNeg: case Op::PsAbs: case Op::PsNabs:
                    case Op::Phi:
                        return true;
                    case Op::Select:
                        return u.a != x;
                    default:
                        return false;
                }
            };
            std::vector<uint8_t> seen(nv, 0);
            std::vector<ValueId> work, touched;
            for (const Block& block : f.blocks) {
                for (ValueId v : block.insts) {
                    if (f.insts[v].op != Op::SingleToDouble || uses[v] == 0) continue;
                    work.clear();
                    touched.clear();
                    seen[v] = 1;
                    work.push_back(v);
                    touched.push_back(v);
                    bool ok = true;
                    while (!work.empty() && ok) {
                        const ValueId x = work.back();
                        work.pop_back();
                        for (ValueId u : useList[x]) {
                            const Inst& ui = f.insts[u];
                            if (isQuietSink(ui, x)) continue;
                            if (isPassthrough(ui, x)) {
                                if (!seen[u]) {
                                    seen[u] = 1;
                                    work.push_back(u);
                                    touched.push_back(u);
                                }
                                continue;
                            }
                            ok = false;
                            break;
                        }
                    }
                    for (ValueId x : touched) seen[x] = 0;
                    if (ok) f.insts[v].flags |= kFlagNoSnan;
                }
            }
        }
    }
    // Single-exact DoubleToSingle (stfs): if the operand was produced in the same basic block (with no intervening
    // FP-env change) by a single-precision op that already rounded to float32 under the active MXCSR/FPCR (and quieted
    // NaNs), cvtsd2ss + movd / fcvt + fmov produces the exact bits of isa::ConvertToSingle without branch or cold stub.
    if (anyD2S) {
        auto isSingleExactProducer = [](Op op) noexcept -> bool {
            switch (op) {
                case Op::FAddS: case Op::FSubS: case Op::FMulS: case Op::FDivS:
                case Op::FMaddS: case Op::FMsubS: case Op::FNmaddS: case Op::FNmsubS:
                case Op::FRsp:
                case Op::PsAdd: case Op::PsSub: case Op::PsMul: case Op::PsDiv:
                case Op::PsMadd: case Op::PsMsub: case Op::PsNmadd: case Op::PsNmsub:
                case Op::PsMuls0: case Op::PsMuls1: case Op::PsMadds0: case Op::PsMadds1:
                case Op::PsSum0: case Op::PsSum1:
                    return true;
                default:
                    return false;
            }
        };
        auto changesFpEnv = [](const Inst& in) noexcept -> bool {
            return in.op == Op::SyncFpEnv || in.op == Op::Call || in.op == Op::CallIndirect ||
                   in.op == Op::Interp || in.op == Op::CallHelper || (in.flags & kFlagBarrier) ||
                   (GetOpInfo(in.op).flags & kOpBarrier);
        };
        std::vector<uint32_t> singleEpoch(f.insts.size(), 0);
        uint32_t epoch = 1;
        for (const Block& block : f.blocks) {
            ++epoch;
            for (ValueId v : block.insts) {
                const Inst& in = f.insts[v];
                if (changesFpEnv(in)) {
                    ++epoch;
                    continue;
                }
                if (isSingleExactProducer(in.op)) {
                    singleEpoch[v] = epoch;
                } else if (in.op == Op::FAbs || in.op == Op::FNeg || in.op == Op::FNabs || in.op == Op::Dup ||
                           in.op == Op::Ps0 || in.op == Op::Ps1 || in.op == Op::PsAbs || in.op == Op::PsNeg ||
                           in.op == Op::PsNabs) {
                    if (singleEpoch[in.a] == epoch) singleEpoch[v] = epoch;
                } else if (in.op == Op::InsertPs0 || in.op == Op::PsMerge00 || in.op == Op::PsMerge01 ||
                           in.op == Op::PsMerge10 || in.op == Op::PsMerge11) {
                    if (singleEpoch[in.a] == epoch && singleEpoch[in.b] == epoch) singleEpoch[v] = epoch;
                } else if (in.op == Op::FSel) {
                    if (singleEpoch[in.b] == epoch && singleEpoch[in.c] == epoch) singleEpoch[v] = epoch;
                } else if (in.op == Op::DoubleToSingle) {
                    if (singleEpoch[in.a] == epoch) f.insts[v].flags |= kFlagNoSnan;
                }
            }
        }
    }
    // Addresses: an Add whose every use is a plain load / store's address operand.
    if (anyAdd) {
        std::vector<uint32_t> addrUses(f.insts.size(), 0);
        for (const Block& block : f.blocks)
            for (ValueId v : block.insts) {
                const Inst& inst = f.insts[v];
                if (IsPlainMemoryOp(inst) && inst.a < f.insts.size() && (!IsStoreOp(inst.op) || inst.b != inst.a))
                    ++addrUses[inst.a];
            }
        for (const Block& block : f.blocks)
            for (ValueId v : block.insts) {
                Inst& inst = f.insts[v];
                if (inst.op == Op::Add && inst.type == Type::I32 && uses[v] > 0 && addrUses[v] == uses[v])
                    inst.flags |= kFlagFusedAddr;
            }
    }
    for (const Block& block : f.blocks) {
        Inst& t = f.insts[block.insts.back()];
        if (t.op != Op::Branch) continue;
        const ValueId cond = t.a;
        if (f.insts[cond].op == Op::RegionValid && uses[cond] == 1) {
            size_t rvPos = block.insts.size();
            for (size_t k = 0; k + 1 < block.insts.size(); ++k)
                if (block.insts[k] == cond) {
                    rvPos = k;
                    break;
                }
            if (rvPos < block.insts.size()) {
                bool clean = true;
                for (size_t k = rvPos + 1; k + 1 < block.insts.size(); ++k) {
                    const Inst& mid = f.insts[block.insts[k]];
                    if ((mid.flags & (kFlagSideEffect | kFlagBarrier)) ||
                        (GetOpInfo(mid.op).flags & (kOpSideEffect | kOpBarrier))) {
                        clean = false;
                        break;
                    }
                }
                if (clean) {
                    t.flags |= kFlagFusedCmp;
                    f.insts[cond].flags |= kFlagFusedCmp;
                    continue;
                }
            }
        }
        const ValueId bit = cond;
        if (f.insts[bit].op != Op::CrBit || uses[bit] != 1) continue;
        const ValueId cmp = f.insts[bit].a;
        const Op cop = f.insts[cmp].op;
        if (cop != Op::CmpS && cop != Op::CmpU && cop != Op::CmpF && cop != Op::PsCmp0 && cop != Op::PsCmp1) continue;
        size_t bitPos = block.insts.size(), cmpPos = block.insts.size();
        for (size_t k = 0; k + 1 < block.insts.size(); ++k) {
            if (block.insts[k] == bit) bitPos = k;
            if (block.insts[k] == cmp) cmpPos = k;
        }
        if (bitPos >= block.insts.size() || cmpPos >= block.insts.size()) continue;
        // FP compares depend on the host FP environment (MXCSR/FPCR): never fuse past an intervening FP-env change.
        if (GetOpInfo(cop).flags & kOpFloat) {
            bool fpClean = true;
            for (size_t k = cmpPos + 1; k + 1 < block.insts.size(); ++k) {
                if (ModifiesFpEnv(f.insts[block.insts[k]])) {
                    fpClean = false;
                    break;
                }
            }
            if (!fpClean) continue;
        }
        t.flags |= kFlagFusedCmp;
        f.insts[bit].flags |= kFlagFusedCmp;
        // And(x, y) -> CmpS/CmpU(res, 0) -> CrBit(EQ) -> Branch fuses into a single test+jz/jnz.
        if ((cop == Op::CmpS || cop == Op::CmpU) && (f.insts[bit].imm & 3) == 2 && uses[cmp] == 1) {
            const ValueId ca = f.insts[cmp].a, cb = f.insts[cmp].b;
            if (f.insts[cb].op == Op::ConstI32 && (f.insts[cb].imm & 0xFFFFFFFFu) == 0 &&
                f.insts[ca].op == Op::And && uses[ca] == 1) {
                bool andHere = false;
                for (ValueId x : block.insts)
                    if (x == ca) {
                        andHere = true;
                        break;
                    }
                if (andHere) f.insts[ca].flags |= kFlagFusedCmp;
            }
        }
    }
}

namespace {

// A guest address as root + offset (mod 2^32), through Add / Sub with a constant operand. Constant addresses share
// the root kConstRoot.
constexpr ValueId kConstRoot = kNoValue - 1;
struct RootOffset {
    ValueId root;
    uint32_t off;
};

RootOffset ResolveAddress(const Function& f, ValueId a) {
    uint32_t off = 0;
    for (int depth = 0; depth < 32; ++depth) {
        const Inst& in = f.insts[a];
        if (in.op == Op::ConstI32) return {kConstRoot, off + static_cast<uint32_t>(in.imm)};
        if (in.op != Op::Add && in.op != Op::Sub) break;
        if (f.insts[in.b].op == Op::ConstI32) {
            const uint32_t k = static_cast<uint32_t>(f.insts[in.b].imm);
            off += in.op == Op::Add ? k : 0u - k;
            a = in.a;
        } else if (in.op == Op::Add && f.insts[in.a].op == Op::ConstI32) {
            off += static_cast<uint32_t>(f.insts[in.a].imm);
            a = in.b;
        } else {
            break;
        }
    }
    return {a, off};
}

struct StoreMember {
    uint32_t pos;   // index in the block
    ValueId v;
    int64_t rel;    // offset from the group's first store (exact mod 2^32: |rel| < 2^31)
    uint32_t size;
};
struct StoreGroup {
    ValueId root;
    uint32_t off0;  // the first store's offset from root
    std::vector<StoreMember> members;
};
struct GuardAt {
    uint32_t pos;   // inserted before the instruction at this block index
    ValueId guard;
};

// Turns the clusters of one group into guards + GStores.
void EmitClusters(Function& f, const StoreGroup& g, uint32_t minMembers, std::vector<GuardAt>& guards) {
    if (g.members.size() < minMembers) return;
    std::vector<uint32_t> order(g.members.size());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](uint32_t x, uint32_t y) { return g.members[x].rel < g.members[y].rel; });
    size_t start = 0;
    while (start < order.size()) {
        const StoreMember& m0 = g.members[order[start]];
        int64_t lo = m0.rel, hi = m0.rel + m0.size;
        size_t end = start + 1;
        while (end < order.size()) {
            const StoreMember& m = g.members[order[end]];
            const int64_t nhi = std::max<int64_t>(hi, m.rel + m.size);
            if (m.rel >= hi + 64 || nhi - lo > kMaxGuardSpan) break;
            hi = nhi;
            ++end;
        }
        if (end - start >= minMembers) {
            // The guard goes before the cluster's first store in program order, on that store's address base.
            uint32_t first = order[start];
            for (size_t k = start; k < end; ++k)
                if (g.members[order[k]].pos < g.members[first].pos) first = order[k];
            const Inst& fs = f.insts[g.members[first].v];
            ValueId base = fs.a;
            const Inst& fa = f.insts[fs.a];
            if (fa.op == Op::Add && f.insts[fa.b].op == Op::ConstI32) base = fa.a;
            else if (fa.op == Op::Add && f.insts[fa.a].op == Op::ConstI32) base = fa.b;
            const uint32_t baseOff = ResolveAddress(f, base).off;
            const uint32_t loAbs = g.off0 + static_cast<uint32_t>(lo);
            Inst guard;
            guard.op = Op::StoreGuard;
            guard.type = Type::I64;
            guard.a = base;
            guard.imm = static_cast<uint64_t>(loAbs - baseOff) | (static_cast<uint64_t>(hi - lo) << 32);
            f.insts.push_back(guard);
            const ValueId gv = static_cast<ValueId>(f.insts.size() - 1);
            guards.push_back({g.members[first].pos, gv});
            for (size_t k = start; k < end; ++k) {
                const StoreMember& m = g.members[order[k]];
                Inst& st = f.insts[m.v];
                st.a = gv;
                st.imm = static_cast<uint64_t>(m.rel - lo);
                st.flags = kFlagSideEffect | kFlagGuarded;
            }
        }
        start = end;
    }
}

}  // namespace

bool CoalesceStores(Function& f, uint32_t minMembers) {
    if (minMembers < 2) minMembers = 2;
    bool changed = false;
    std::vector<StoreGroup> open;
    std::vector<GuardAt> guards;
    for (Block& block : f.blocks) {
        open.clear();
        guards.clear();
        auto closeAll = [&] {
            for (const StoreGroup& g : open) EmitClusters(f, g, minMembers, guards);
            open.clear();
        };
        for (uint32_t i = 0; i < block.insts.size(); ++i) {
            const Inst& inst = f.insts[block.insts[i]];
            if (BreaksStoreGroup(inst)) {
                closeAll();
                continue;
            }
            if (!IsStoreOp(inst.op) || (inst.flags & kFlagGuarded)) continue;
            const RootOffset ro = ResolveAddress(f, inst.a);
            // Constant addresses in the MMIO window stay single stores: a guard there always fails (policy slow), and a
            // store to the write-gather pipe must stay a plain store at a constant address, which the backends append
            // to the pipe buffer inline (jit_abi.h "Write-gather pipe").
            if (ro.root == kConstRoot && guest::IsMmio(ro.off)) continue;
            StoreGroup* g = nullptr;
            for (StoreGroup& x : open)
                if (x.root == ro.root) g = &x;
            if (!g) {
                open.push_back(StoreGroup{ro.root, ro.off, {}});
                g = &open.back();
            }
            const int64_t rel = static_cast<int32_t>(ro.off - g->off0);
            g->members.push_back({i, block.insts[i], rel, StoreBytes(inst.op)});
        }
        closeAll();
        if (guards.empty()) continue;
        std::sort(guards.begin(), guards.end(), [](const GuardAt& x, const GuardAt& y) { return x.pos < y.pos; });
        std::vector<ValueId> insts;
        insts.reserve(block.insts.size() + guards.size());
        size_t k = 0;
        for (uint32_t i = 0; i < block.insts.size(); ++i) {
            while (k < guards.size() && guards[k].pos == i) insts.push_back(guards[k++].guard);
            insts.push_back(block.insts[i]);
        }
        block.insts = std::move(insts);
        // Cluster GStore* sharing the same StoreGuard token by hoisting up to 4 intervening pure ALU/FP ops (e.g.,
        // stwu's Add(r1, -frame) or stfs's DoubleToSingle) above the first GStore* in the run. Because GStore* is
        // Void and never alters registers/FP env, moving pure non-memory ops above it is SSA- and memory-order-safe
        // and lets both PairMemoryOps and backend EmitGStoreRun fuse the stores into one test+js + cold path.
        auto isHoistablePure = [](const Inst& x) noexcept -> bool {
            if (x.op == Op::Phi || x.op == Op::LoadReg || x.op == Op::RegionValid || x.op == Op::StoreGuard ||
                x.op == Op::LoadGuard)
                return false;
            if (x.flags & (kFlagSideEffect | kFlagBarrier)) return false;
            const uint8_t fl = GetOpInfo(x.op).flags;
            return !(fl & (kOpSideEffect | kOpBarrier | kOpMemory | kOpTerminator));
        };
        auto isZeroCostPure = [](Op op) noexcept -> bool {
            return op == Op::ConstI32 || op == Op::ConstI64 || op == Op::ConstF64 || op == Op::Ps0 ||
                   op == Op::Ps1 || op == Op::F64ToBits || op == Op::BitsToF64;
        };
        std::vector<ValueId> clustered;
        clustered.reserve(block.insts.size());
        std::vector<ValueId> stores;
        std::vector<ValueId> pures;
        for (size_t i = 0; i < block.insts.size();) {
            const ValueId v = block.insts[i];
            const Inst& in = f.insts[v];
            if (!IsGuardedStore(in)) {
                clustered.push_back(v);
                ++i;
                continue;
            }
            const ValueId tok = in.a;
            stores.clear();
            pures.clear();
            stores.push_back(v);
            size_t j = i + 1;
            size_t lastStorePos = i;
            size_t puresAtLastStore = 0;
            size_t heavyPures = 0;
            while (j < block.insts.size()) {
                const ValueId w = block.insts[j];
                const Inst& win = f.insts[w];
                if (IsGuardedStore(win) && win.a == tok) {
                    stores.push_back(w);
                    lastStorePos = j;
                    puresAtLastStore = pures.size();
                    ++j;
                } else if (isHoistablePure(win) && pures.size() < 24 && (isZeroCostPure(win.op) || heavyPures < 8)) {
                    if (!isZeroCostPure(win.op)) ++heavyPures;
                    pures.push_back(w);
                    ++j;
                } else {
                    break;
                }
            }
            if (puresAtLastStore > 0) {
                for (size_t p = 0; p < puresAtLastStore; ++p) clustered.push_back(pures[p]);
                for (ValueId s : stores) clustered.push_back(s);
                i = lastStorePos + 1;
            } else {
                clustered.push_back(v);
                ++i;
            }
        }
        block.insts = std::move(clustered);
        changed = true;
    }
    return changed;
}

namespace {

bool MayInvalidate(const Inst& in) {
    if (in.flags & kFlagBarrier) return true;
    if (in.op == Op::CallHelper || in.op == Op::Interp) return true;
    const uint8_t fl = GetOpInfo(in.op).flags;
    return (fl & kOpMemory) && (fl & kOpSideEffect) && !IsTerminator(in.op);  // writes guest memory
}

}  // namespace

bool ElideValidityChecks(Function& f) {
    const uint32_t nb = static_cast<uint32_t>(f.blocks.size());
    bool any = false;
    for (const Block& block : f.blocks)
        for (ValueId v : block.insts) any |= f.insts[v].op == Op::RegionValid;
    if (!any) return false;
    const std::vector<BlockId> rpo = ReversePostOrder(f);
    std::vector<uint8_t> reach(nb, 0), out(nb, 1);  // out: known valid at the block's end (optimistic start)
    for (BlockId b : rpo) reach[b] = 1;
    auto in = [&](BlockId b) -> uint8_t {
        if (f.blocks[b].barrierEntry) return 1;  // the region's entry or a call continuation
        uint8_t k = 1;
        for (BlockId p : f.blocks[b].preds)
            if (reach[p]) k &= out[p];
        return k;
    };
    auto transfer = [&](const Inst& inst, uint8_t k) -> uint8_t {
        if (inst.op == Op::RegionValid) return 1;
        return MayInvalidate(inst) ? 0 : k;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (BlockId b : rpo) {
            uint8_t k = in(b);
            for (ValueId v : f.blocks[b].insts) k = transfer(f.insts[v], k);
            if (k != out[b]) {
                out[b] = k;
                changed = true;
            }
        }
    }
    // Polled: a poll ran since the last retreating edge on every path (an acyclic problem once retreating edges, which
    // every cycle contains, reset it: one pass in RPO).
    const Dominators dom = ComputeDominators(f);
    std::vector<uint8_t> polledOut(nb, 0);
    bool changed = false;
    for (BlockId b : rpo) {
        uint8_t k = in(b);
        uint8_t polled = 1;
        for (BlockId p : f.blocks[b].preds)
            if (reach[p]) polled &= dom.rpoIndex[p] < dom.rpoIndex[b] ? polledOut[p] : 0;
        for (ValueId v : f.blocks[b].insts) {
            Inst& inst = f.insts[v];
            if (inst.op == Op::RegionValid) {
                const bool poll = inst.imm & 1;
                if (k && (!poll || polled)) {
                    MakeConst(inst, 1);
                    changed = true;
                } else {
                    if (poll && polled) {
                        inst.imm = 0;
                        changed = true;
                    }
                    polled |= poll;
                }
                k = 1;
                continue;
            }
            k = transfer(inst, k);
        }
        polledOut[b] = polled;
    }
    return changed;
}

bool SplitCriticalEdges(Function& f) {
    bool changed = false;
    const uint32_t nb = static_cast<uint32_t>(f.blocks.size());
    for (BlockId b = 0; b < nb; ++b) {
        if (f.insts[f.blocks[b].insts.back()].op != Op::Branch) continue;
        for (int side = 0; side < 2; ++side) {
            const uint64_t timm = f.insts[f.blocks[b].insts.back()].imm;
            const BlockId s = side == 0 ? static_cast<BlockId>(timm) : static_cast<BlockId>(timm >> 32);
            if (f.blocks[s].preds.size() < 2) continue;
            if (f.insts[f.blocks[s].insts.front()].op != Op::Phi) continue;
            const BlockId n = static_cast<BlockId>(f.blocks.size());
            Inst jump;
            jump.op = Op::Jump;
            jump.type = Type::None;
            jump.flags = kFlagSideEffect;
            jump.imm = s;
            f.insts.push_back(jump);
            Block nbk;
            nbk.pc = f.blocks[s].pc;
            nbk.insts.push_back(static_cast<ValueId>(f.insts.size() - 1));
            nbk.preds.push_back(b);
            f.blocks.push_back(std::move(nbk));
            const uint32_t k = PredIndex(f, s, b);
            f.blocks[s].preds[k] = n;
            Inst& t = f.insts[f.blocks[b].insts.back()];
            t.imm = side == 0 ? (n | (t.imm & 0xFFFFFFFF00000000ull)) : ((t.imm & 0xFFFFFFFFu) | (uint64_t{n} << 32));
            changed = true;
        }
    }
    return changed;
}

bool OptimizeEndianNeutral(Function& f) {
    bool anySeed = false;
    for (const Block& b : f.blocks) {
        for (ValueId v : b.insts) {
            const Op op = f.insts[v].op;
            if (op == Op::Load32 || op == Op::Load16) {
                anySeed = true;
                break;
            }
        }
        if (anySeed) break;
    }
    if (!anySeed) return false;

    const uint32_t nv = static_cast<uint32_t>(f.insts.size());
    FlatUses uses;
    uses.Build(f);

    std::vector<uint8_t> visited(nv, 0);
    std::vector<uint8_t> inComp(nv, 0);
    std::vector<ValueId> comp, work, storeSinks, cmpSinks;
    std::vector<std::pair<ValueId, ValueId>> inserts;
    bool changed = false;

    auto makeConstBefore = [&](ValueId user, uint32_t k) -> ValueId {
        Inst c;
        c.op = Op::ConstI32;
        c.type = Type::I32;
        c.imm = k;
        f.insts.push_back(c);
        const ValueId id = static_cast<ValueId>(f.insts.size() - 1);
        inserts.emplace_back(user, id);
        return id;
    };

    for (const Block& b : f.blocks) {
        for (ValueId seed : b.insts) {
            const Op sop = f.insts[seed].op;
            if (sop != Op::Load32 && sop != Op::Load16) continue;
            if (visited[seed] || uses.empty(seed)) continue;
            const uint32_t width = sop == Op::Load32 ? 32u : 16u;

            comp.clear();
            work.clear();
            storeSinks.clear();
            cmpSinks.clear();
            bool valid = true;

            auto fitsWidth = [&](Op op, uint64_t imm) -> bool {
                if (width == 32u) return true;
                if (op == Op::And) return true;  // upper 16 bits of Load16 / LoadRev16 are always 0
                return (imm >> 16) == 0;
            };
            auto isAllowedBitwise = [&](Op op) -> bool {
                if (op == Op::And || op == Op::Or || op == Op::Xor) return true;
                if (width == 32u && (op == Op::Not || op == Op::AndC || op == Op::OrC || op == Op::Nand ||
                                     op == Op::Nor || op == Op::Eqv))
                    return true;
                return false;
            };

            auto tryAdd = [&](auto& self, ValueId x) -> bool {
                if (inComp[x]) return true;
                if (visited[x]) return false;
                const Inst& xi = f.insts[x];
                if (xi.op == (width == 32u ? Op::Load32 : Op::Load16)) {
                    inComp[x] = 1;
                    comp.push_back(x);
                    work.push_back(x);
                    return true;
                }
                if (isAllowedBitwise(xi.op)) {
                    inComp[x] = 1;
                    comp.push_back(x);
                    work.push_back(x);
                    const uint32_t n = GetOpInfo(xi.op).numOperands;
                    const ValueId opnds[2] = {xi.a, xi.b};
                    for (uint32_t i = 0; i < n; ++i) {
                        const ValueId o = opnds[i];
                        if (f.insts[o].op == Op::ConstI32) {
                            if (!fitsWidth(xi.op, f.insts[o].imm)) return false;
                        } else if (!self(self, o)) {
                            return false;
                        }
                    }
                    return true;
                }
                if (xi.op == Op::Select && xi.type == Type::I32) {
                    inComp[x] = 1;
                    comp.push_back(x);
                    work.push_back(x);
                    for (ValueId o : {xi.b, xi.c}) {
                        if (f.insts[o].op == Op::ConstI32) {
                            if (!fitsWidth(xi.op, f.insts[o].imm)) return false;
                        } else if (!self(self, o)) {
                            return false;
                        }
                    }
                    return true;
                }
                return false;
            };

            valid = tryAdd(tryAdd, seed);
            while (!work.empty() && valid) {
                const ValueId x = work.back();
                work.pop_back();
                for (ValueId u : uses[x]) {
                    const Inst& ui = f.insts[u];
                    const bool isStore = width == 32u ? (ui.op == Op::Store32) : (ui.op == Op::Store16);
                    if (isStore) {
                        if (ui.b == x && ui.a != x) {
                            storeSinks.push_back(u);
                            continue;
                        }
                        valid = false;
                        break;
                    }
                    if (ui.op == Op::CmpS || ui.op == Op::CmpU) {
                        if (uses.empty(u)) {
                            valid = false;
                            break;
                        }
                        bool eqOnly = true;
                        for (ValueId cu : uses[u]) {
                            const Inst& cui = f.insts[cu];
                            if (!(cui.op == Op::CrBit && (cui.imm & 3) == 2)) {
                                eqOnly = false;
                                break;
                            }
                        }
                        if (!eqOnly) {
                            valid = false;
                            break;
                        }
                        const ValueId other = ui.a == x ? ui.b : ui.a;
                        if (other != x) {
                            if (f.insts[other].op == Op::ConstI32) {
                                if (!fitsWidth(ui.op, f.insts[other].imm)) {
                                    valid = false;
                                    break;
                                }
                            } else if (!tryAdd(tryAdd, other)) {
                                valid = false;
                                break;
                            }
                        }
                        cmpSinks.push_back(u);
                        continue;
                    }
                    if (ui.op == Op::Select && ui.a != x && (ui.b == x || ui.c == x)) {
                        if (!tryAdd(tryAdd, u)) {
                            valid = false;
                            break;
                        }
                        continue;
                    }
                    if (isAllowedBitwise(ui.op)) {
                        if (!tryAdd(tryAdd, u)) {
                            valid = false;
                            break;
                        }
                        continue;
                    }
                    valid = false;
                    break;
                }
            }

            for (ValueId x : comp) {
                inComp[x] = 0;
                visited[x] = 1;
            }
            if (!valid) continue;

            auto swapVal = [&](uint64_t imm) -> uint32_t {
                const uint32_t k = static_cast<uint32_t>(imm);
                return width == 32u ? Bswap32(k) : static_cast<uint32_t>(Bswap16(static_cast<uint16_t>(k & 0xFFFFu)));
            };

            for (ValueId x : comp) {
                const Op op = f.insts[x].op;
                if (op == Op::Load32) {
                    f.insts[x].op = Op::LoadRev32;
                } else if (op == Op::Load16) {
                    f.insts[x].op = Op::LoadRev16;
                } else if (op == Op::Select) {
                    const ValueId b = f.insts[x].b;
                    if (f.insts[b].op == Op::ConstI32) {
                        const ValueId cid = makeConstBefore(x, swapVal(f.insts[b].imm));
                        f.insts[x].b = cid;
                    }
                    const ValueId c = f.insts[x].c;
                    if (f.insts[c].op == Op::ConstI32) {
                        const ValueId cid = makeConstBefore(x, swapVal(f.insts[c].imm));
                        f.insts[x].c = cid;
                    }
                } else {
                    const uint32_t n = GetOpInfo(op).numOperands;
                    if (n >= 1) {
                        const ValueId a = f.insts[x].a;
                        if (f.insts[a].op == Op::ConstI32) {
                            const ValueId cid = makeConstBefore(x, swapVal(f.insts[a].imm));
                            f.insts[x].a = cid;
                        }
                    }
                    if (n >= 2) {
                        const ValueId b = f.insts[x].b;
                        if (f.insts[b].op == Op::ConstI32) {
                            const ValueId cid = makeConstBefore(x, swapVal(f.insts[b].imm));
                            f.insts[x].b = cid;
                        }
                    }
                }
            }
            std::sort(storeSinks.begin(), storeSinks.end());
            storeSinks.erase(std::unique(storeSinks.begin(), storeSinks.end()), storeSinks.end());
            for (ValueId u : storeSinks) {
                Inst& ui = f.insts[u];
                if (ui.op == Op::Store32) ui.op = Op::StoreRev32;
                else if (ui.op == Op::Store16) ui.op = Op::StoreRev16;
            }
            std::sort(cmpSinks.begin(), cmpSinks.end());
            cmpSinks.erase(std::unique(cmpSinks.begin(), cmpSinks.end()), cmpSinks.end());
            for (ValueId u : cmpSinks) {
                const ValueId a = f.insts[u].a;
                if (f.insts[a].op == Op::ConstI32) {
                    const ValueId cid = makeConstBefore(u, swapVal(f.insts[a].imm));
                    f.insts[u].a = cid;
                }
                const ValueId b = f.insts[u].b;
                if (f.insts[b].op == Op::ConstI32) {
                    const ValueId cid = makeConstBefore(u, swapVal(f.insts[b].imm));
                    f.insts[u].b = cid;
                }
            }
            changed = true;
        }
    }

    if (!inserts.empty()) {
        std::vector<uint8_t> hasInsert(nv, 0);
        for (const auto& [u, _] : inserts)
            if (u < nv) hasInsert[u] = 1;
        for (Block& b : f.blocks) {
            bool any = false;
            for (ValueId v : b.insts)
                if (v < nv && hasInsert[v]) {
                    any = true;
                    break;
                }
            if (!any) continue;
            std::vector<ValueId> out;
            out.reserve(b.insts.size() + inserts.size());
            for (ValueId v : b.insts) {
                if (v < nv && hasInsert[v]) {
                    for (const auto& [u, c] : inserts)
                        if (u == v) out.push_back(c);
                }
                out.push_back(v);
            }
            b.insts = std::move(out);
        }
    }
    return changed;
}

bool CoalesceLoads(Function& f, uint32_t minMembers) {
    if (minMembers < 2) minMembers = 2;
    auto breaksSegment = [](const Inst& inst) {
        return (inst.flags & kFlagBarrier) || IsTerminator(inst.op) || inst.op == Op::CallHelper ||
               inst.op == Op::Interp;
    };

    struct LoadMember {
        uint32_t pos;
        ValueId v;
        int64_t rel;
        uint32_t size;
    };
    struct LoadGroup {
        ValueId root;
        uint32_t off0;
        std::vector<LoadMember> members;
    };
    struct GuardInsert {
        uint32_t pos;
        ValueId guard;
    };

    bool changed = false;
    std::vector<LoadGroup> open;
    std::vector<GuardInsert> inserts;
    for (Block& block : f.blocks) {
        open.clear();
        inserts.clear();
        auto flushOpen = [&] {
            for (const LoadGroup& g : open) {
                if (g.members.size() < minMembers) continue;
                size_t start = 0;
                while (start < g.members.size()) {
                    int64_t lo = g.members[start].rel;
                    int64_t hi = lo + g.members[start].size;
                    size_t end = start + 1;
                    while (end < g.members.size() && end - start < 16) {
                        const LoadMember& m = g.members[end];
                        if (m.pos - g.members[end - 1].pos > 24) break;
                        const int64_t nlo = std::min(lo, m.rel);
                        const int64_t nhi = std::max(hi, m.rel + m.size);
                        if (nhi - nlo > kMaxLoadGuardSpan) break;
                        lo = nlo;
                        hi = nhi;
                        ++end;
                    }
                    if (end - start >= minMembers) {
                        const uint32_t guardLo = g.off0 + static_cast<uint32_t>(lo);
                        Inst guard;
                        guard.op = Op::LoadGuard;
                        guard.type = Type::I64;
                        guard.a = g.root;
                        guard.imm = static_cast<uint64_t>(guardLo) | (static_cast<uint64_t>(hi - lo) << 32);
                        f.insts.push_back(guard);
                        const ValueId gv = static_cast<ValueId>(f.insts.size() - 1);
                        // Place LoadGuard right before its first member; every guarded Load* stays in place so stores in
                        // between observe exact program order.
                        for (size_t k = start; k < end; ++k) {
                            const LoadMember& m = g.members[k];
                            Inst& ld = f.insts[m.v];
                            ld.a = gv;
                            ld.imm = static_cast<uint64_t>(m.rel - lo);
                            ld.flags = kFlagGuarded;
                        }
                        inserts.push_back({g.members[start].pos, gv});
                    }
                    start = end;
                }
            }
            open.clear();
        };

        for (uint32_t i = 0; i < block.insts.size(); ++i) {
            const Inst& inst = f.insts[block.insts[i]];
            if (breaksSegment(inst)) {
                flushOpen();
                continue;
            }
            if (!IsLoadOp(inst.op) || (inst.flags & kFlagGuarded)) continue;
            const RootOffset ro = ResolveAddress(f, inst.a);
            if (ro.root == kConstRoot) continue;
            LoadGroup* g = nullptr;
            for (LoadGroup& x : open)
                if (x.root == ro.root) g = &x;
            if (!g) {
                open.push_back(LoadGroup{ro.root, ro.off, {}});
                g = &open.back();
            }
            const int64_t rel = static_cast<int32_t>(ro.off - g->off0);
            g->members.push_back({i, block.insts[i], rel, LoadBytes(inst.op)});
        }
        flushOpen();
        if (inserts.empty()) continue;
        std::sort(inserts.begin(), inserts.end(),
                  [](const GuardInsert& x, const GuardInsert& y) { return x.pos < y.pos; });
        std::vector<ValueId> out;
        out.reserve(block.insts.size() + inserts.size());
        size_t ci = 0;
        for (uint32_t i = 0; i < block.insts.size(); ++i) {
            while (ci < inserts.size() && inserts[ci].pos == i) out.push_back(inserts[ci++].guard);
            out.push_back(block.insts[i]);
        }
        block.insts = std::move(out);
        changed = true;
    }
    return changed;
}

bool PairMemoryOps(Function& f) {
    auto isGuardedStore32 = [](const Inst& in) {
        return (in.flags & kFlagGuarded) && (in.op == Op::Store32 || in.op == Op::StoreRev32);
    };
    bool anyCandidate = false;
    for (const Block& b : f.blocks) {
        if (b.insts.size() < 2) continue;
        for (ValueId v : b.insts) {
            if (isGuardedStore32(f.insts[v])) {
                anyCandidate = true;
                break;
            }
        }
        if (anyCandidate) break;
    }
    if (!anyCandidate) return false;

    const uint32_t nv = static_cast<uint32_t>(f.insts.size());
    std::vector<uint32_t> useCount(nv, 0);
    for (const Block& b : f.blocks) {
        for (ValueId v : b.insts) {
            const Inst& in = f.insts[v];
            if (in.op == Op::Phi) {
                for (uint32_t k = 0; k < in.a; ++k) ++useCount[f.phiArgs[in.imm + k]];
            } else {
                ValueId ops[3];
                const uint32_t n = ValueOperands(in, ops);
                for (uint32_t k = 0; k < n; ++k) ++useCount[ops[k]];
            }
        }
    }

    bool changed = false;
    std::vector<uint8_t> removed;
    std::vector<std::pair<size_t, ValueId>> inserts;
    std::vector<size_t> run;
    for (Block& b : f.blocks) {
        const size_t n = b.insts.size();
        if (n < 2) continue;
        bool blkHasStore = false;
        for (ValueId v : b.insts) {
            if (isGuardedStore32(f.insts[v])) {
                blkHasStore = true;
                break;
            }
        }
        if (!blkHasStore) continue;
        removed.assign(n, 0);
        inserts.clear();

        // Scan runs of guarded Store* sharing one StoreGuard token (skipping pure non-memory ops like ConstI32).
        auto isPureNonMem = [](Op op) {
            return !IsTerminator(op) && !(GetOpInfo(op).flags & (kOpMemory | kOpSideEffect | kOpBarrier));
        };
        size_t i = 0;
        while (i < n) {
            const ValueId v0 = b.insts[i];
            if (!IsGuardedStore(f.insts[v0])) {
                ++i;
                continue;
            }
            const ValueId tok = f.insts[v0].a;
            run.clear();
            run.push_back(i);
            size_t end = i + 1;
            while (end < n) {
                const Inst& ein = f.insts[b.insts[end]];
                if (IsGuardedStore(ein) && ein.a == tok) {
                    run.push_back(end);
                    ++end;
                } else if (isPureNonMem(ein.op)) {
                    ++end;
                } else {
                    break;
                }
            }

            // Within `run`, look for adjacent-offset guarded Store32/StoreRev32 pairs with no overlapping store between.
            for (size_t rp = 0; rp < run.size(); ++rp) {
                const size_t p = run[rp];
                if (removed[p]) continue;
                const ValueId svA = b.insts[p];
                const Op opA = f.insts[svA].op;
                if (opA != Op::Store32 && opA != Op::StoreRev32) continue;
                const uint64_t relA = f.insts[svA].imm;

                // Find the next store in run[rp+1..] at relA + 4 or relA - 4 without an intervening overlap.
                size_t match = n;
                bool aIsLow = true;
                for (size_t rq = rp + 1; rq < run.size(); ++rq) {
                    const size_t q = run[rq];
                    if (removed[q]) continue;
                    const ValueId svB = b.insts[q];
                    const Op opB = f.insts[svB].op;
                    const uint64_t relB = f.insts[svB].imm;
                    const uint32_t szB = StoreBytes(opB);
                    if (opB == opA && (relB == relA + 4 || relA == relB + 4)) {
                        // Verify no store in run(rp, rq) overlaps the partner's 4 bytes either.
                        const uint64_t loRel = relB == relA + 4 ? relA : relB;
                        bool overlap = false;
                        for (size_t rr = rp + 1; rr < rq; ++rr) {
                            const size_t r = run[rr];
                            if (removed[r]) continue;
                            const uint64_t relR = f.insts[b.insts[r]].imm;
                            const uint32_t szR = StoreBytes(f.insts[b.insts[r]].op);
                            if (relR < loRel + 8 && relR + szR > loRel) {
                                overlap = true;
                                break;
                            }
                        }
                        if (!overlap) {
                            match = q;
                            aIsLow = (relB == relA + 4);
                        }
                        break;
                    }
                    // If an intervening store touches [relA, relA+4), stop searching for svA.
                    if (relB < relA + 4 && relB + szB > relA) break;
                }
                if (match == n) continue;

                const size_t loIdx = aIsLow ? p : match;
                const size_t hiIdx = aIsLow ? match : p;
                const ValueId svLo = b.insts[loIdx];
                const ValueId svHi = b.insts[hiIdx];
                const uint64_t loRel = f.insts[svLo].imm;
                const ValueId valLo = f.insts[svLo].b;
                const ValueId valHi = f.insts[svHi].b;

                // Case 1: ConstI32 + ConstI32 -> guarded Store64 / StoreRev64.
                if (f.insts[valLo].op == Op::ConstI32 && f.insts[valHi].op == Op::ConstI32) {
                    const uint32_t kLo = static_cast<uint32_t>(f.insts[valLo].imm);
                    const uint32_t kHi = static_cast<uint32_t>(f.insts[valHi].imm);
                    Inst c64;
                    c64.op = Op::ConstI64;
                    c64.type = Type::I64;
                    c64.imm = opA == Op::Store32 ? ((uint64_t{kLo} << 32) | kHi) : (uint64_t{kLo} | (uint64_t{kHi} << 32));
                    f.insts.push_back(c64);
                    const ValueId cid = static_cast<ValueId>(f.insts.size() - 1);
                    // Keep the store at `p` (removing `match`); place ConstI64 right before `p`.
                    Inst& keep = f.insts[svA];
                    keep.op = opA == Op::Store32 ? Op::Store64 : Op::StoreRev64;
                    keep.b = cid;
                    keep.imm = loRel;
                    inserts.emplace_back(p, cid);
                    removed[match] = 1;
                    changed = true;
                    continue;
                }

                // Case 2: guarded LoadRev32(lg, s_rel) + LoadRev32(lg, s_rel + 4) -> guarded LoadRev64 + StoreRev64.
                if (opA == Op::StoreRev32 && valLo < nv && valHi < nv && useCount[valLo] == 1 &&
                    useCount[valHi] == 1 && IsGuardedLoad(f.insts[valLo]) && IsGuardedLoad(f.insts[valHi]) &&
                    f.insts[valLo].op == Op::LoadRev32 && f.insts[valHi].op == Op::LoadRev32 &&
                    f.insts[valLo].a == f.insts[valHi].a && f.insts[valHi].imm == f.insts[valLo].imm + 4) {
                    // Locate both loads in this block and verify no memory write / barrier sits between them.
                    size_t loadLoIdx = n, loadHiIdx = n;
                    for (size_t k = 0; k < i; ++k) {
                        if (b.insts[k] == valLo) loadLoIdx = k;
                        else if (b.insts[k] == valHi) loadHiIdx = k;
                    }
                    bool cleanBetween = loadLoIdx < n && loadHiIdx < n && !removed[loadLoIdx] && !removed[loadHiIdx];
                    if (cleanBetween) {
                        const size_t loK = std::min(loadLoIdx, loadHiIdx);
                        const size_t hiK = std::max(loadLoIdx, loadHiIdx);
                        for (size_t k = loK + 1; k < hiK; ++k) {
                            const Inst& mid = f.insts[b.insts[k]];
                            const uint8_t fl = GetOpInfo(mid.op).flags;
                            if ((mid.flags & kFlagBarrier) || mid.op == Op::CallHelper || mid.op == Op::Interp ||
                                ((fl & kOpMemory) && (fl & kOpSideEffect))) {
                                cleanBetween = false;
                                break;
                            }
                        }
                    }
                    if (cleanBetween) {
                        Inst& lKeep = f.insts[valLo];
                        lKeep.op = Op::LoadRev64;
                        lKeep.type = Type::I64;
                        removed[loadHiIdx] = 1;
                        Inst& sKeep = f.insts[svA];
                        sKeep.op = Op::StoreRev64;
                        sKeep.b = valLo;
                        sKeep.imm = loRel;
                        removed[match] = 1;
                        changed = true;
                    }
                }
            }
            i = end;
        }

        bool any = !inserts.empty();
        if (!any) {
            for (size_t k = 0; k < n; ++k)
                if (removed[k]) {
                    any = true;
                    break;
                }
        }
        if (!any) continue;
        std::vector<ValueId> out;
        out.reserve(n + inserts.size());
        for (size_t k = 0; k < n; ++k) {
            for (const auto& [pos, c] : inserts)
                if (pos == k) out.push_back(c);
            if (!removed[k]) out.push_back(b.insts[k]);
        }
        b.insts = std::move(out);
    }
    return changed;
}

bool LowerFloatPsqK(Function& f) {
    bool changed = false;
    for (Block& b : f.blocks) {
        bool blockChanged = false;
        for (ValueId v : b.insts) {
            const Inst& in = f.insts[v];
            if ((in.op == Op::PsqLoadK || in.op == Op::PsqStoreK) && (((in.imm >> 1) & 7u) == 0)) {
                blockChanged = true;
                break;
            }
        }
        if (!blockChanged) continue;
        std::vector<ValueId> out;
        out.reserve(b.insts.size() + 8);
        for (ValueId v : b.insts) {
            const Inst copy = f.insts[v];
            if (copy.op == Op::PsqLoadK && (((copy.imm >> 1) & 7u) == 0)) {
                const bool w = (copy.imm & 1u) != 0;
                Inst ld;
                ld.op = w ? Op::Load32 : Op::Load64;
                ld.type = w ? Type::I32 : Type::I64;
                ld.flags = 0;
                ld.a = copy.a;
                f.insts.push_back(ld);
                const ValueId ldId = static_cast<ValueId>(f.insts.size() - 1);
                Inst& unpack = f.insts[v];
                unpack.op = w ? Op::PsqUnpackF32 : Op::PsqUnpackF64;
                unpack.type = Type::V128;
                unpack.flags = 0;
                unpack.a = ldId;
                unpack.b = kNoValue;
                unpack.c = kNoValue;
                unpack.imm = 0;
                out.push_back(ldId);
                out.push_back(v);
                changed = true;
                continue;
            }
            if (copy.op == Op::PsqStoreK && (((copy.imm >> 1) & 7u) == 0)) {
                const bool w = (copy.imm & 1u) != 0;
                Inst pack;
                pack.op = w ? Op::PsqPackF32 : Op::PsqPackF64;
                pack.type = w ? Type::I32 : Type::I64;
                pack.flags = 0;
                pack.a = copy.b;
                f.insts.push_back(pack);
                const ValueId packId = static_cast<ValueId>(f.insts.size() - 1);
                Inst& st = f.insts[v];
                st.op = w ? Op::Store32 : Op::Store64;
                st.type = Type::None;
                st.flags = kFlagSideEffect;
                st.a = copy.a;
                st.b = packId;
                st.c = kNoValue;
                st.imm = 0;
                out.push_back(packId);
                out.push_back(v);
                changed = true;
                continue;
            }
            out.push_back(v);
        }
        b.insts = std::move(out);
    }
    return changed;
}

bool ForwardGuestMemory(Function& f) {
    auto forwardLoadOpForStore = [](Op op) -> Op {
        switch (op) {
            case Op::Store32: return Op::Load32;
            case Op::StoreRev32: return Op::LoadRev32;
            case Op::Store64: return Op::Load64;
            case Op::StoreRev64: return Op::LoadRev64;
            default: return Op::Count;
        }
    };
    struct MemAddr {
        ValueId root = kNoValue;
        uint32_t off = 0;
        uint32_t size = 0;
        bool canonConst = false;
        bool constRam = false;
    };
    Replacer repl(f);
    auto resolveMem = [&](ValueId addrVal, uint32_t extraOff, uint32_t size) -> MemAddr {
        addrVal = repl.Get(addrVal);
        RootOffset ro = ResolveAddress(f, addrVal);
        if (ro.root != kConstRoot) ro.root = repl.Get(ro.root);
        ro.off += extraOff;
        MemAddr m{ro.root, ro.off, size, false, false};
        if (ro.root == kConstRoot) {
            const uint32_t win = ro.off & layout::kWindowMask;
            const guest::Span sp = guest::SpanAt(win);
            if ((sp.ram || sp.mmio) && uint64_t{win} + size <= sp.end) {
                m.off = sp.canonical + (win - sp.start);
                m.canonConst = true;
                m.constRam = sp.ram;
            }
        }
        return m;
    };
    auto provablyDisjoint = [](const MemAddr& a, const MemAddr& b) -> bool {
        if (a.root != b.root) return false;
        if (a.canonConst && b.canonConst) {
            return uint64_t{a.off} + a.size <= b.off || uint64_t{b.off} + b.size <= a.off;
        }
        constexpr uint32_t kStride = layout::kMem1.size;  // 32 MiB (also divides the 1 GiB window)
        const uint32_t d = (b.off - a.off) & (kStride - 1u);
        return d >= a.size && (kStride - d) >= b.size;
    };
    struct Entry {
        MemAddr addr;
        Op loadOp;
        ValueId val;
    };
    std::vector<Entry> known;
    known.reserve(64);
    bool changed = false;

    for (const Block& b : f.blocks) {
        known.clear();
        for (ValueId v : b.insts) {
            const Inst& in = f.insts[v];
            if ((in.flags & kFlagBarrier) || in.op == Op::CallHelper || in.op == Op::Interp || in.op == Op::Dcbz ||
                in.op == Op::PsqStore || in.op == Op::PsqStoreK) {
                known.clear();
                continue;
            }
            if (IsLoadOp(in.op)) {
                const uint32_t sz = LoadBytes(in.op);
                MemAddr m;
                if (in.flags & kFlagGuarded) {
                    const Inst& g = f.insts[in.a];
                    m = resolveMem(g.a, static_cast<uint32_t>(GuardLo(g)) + static_cast<uint32_t>(in.imm), sz);
                } else {
                    m = resolveMem(in.a, 0, sz);
                }
                bool hit = false;
                for (const Entry& e : known) {
                    if (e.loadOp == in.op && e.addr.root == m.root && e.addr.off == m.off &&
                        e.addr.canonConst == m.canonConst) {
                        repl.Replace(v, e.val);
                        changed = true;
                        hit = true;
                        break;
                    }
                }
                if (!hit) {
                    if (known.size() >= 64) known.erase(known.begin());
                    known.push_back(Entry{m, in.op, v});
                }
                continue;
            }
            if (IsStoreOp(in.op)) {
                const uint32_t ssz = StoreBytes(in.op);
                MemAddr m;
                if (in.flags & kFlagGuarded) {
                    const Inst& g = f.insts[in.a];
                    m = resolveMem(g.a, static_cast<uint32_t>(GuardLo(g)) + static_cast<uint32_t>(in.imm), ssz);
                } else {
                    m = resolveMem(in.a, 0, ssz);
                }
                if (m.root == kConstRoot && !m.constRam) {
                    // A constant non-RAM store (MMIO / slowStore) can update other MMIO registers or DMA into RAM.
                    known.clear();
                } else {
                    size_t kept = 0;
                    for (size_t k = 0; k < known.size(); ++k) {
                        if (provablyDisjoint(known[k].addr, m)) known[kept++] = known[k];
                    }
                    known.resize(kept);
                }
                // Store-to-load forwarding is sound for provably-RAM constant addresses (no unbacked drops / MMIO).
                if (m.constRam) {
                    const Op fwdOp = forwardLoadOpForStore(in.op);
                    if (fwdOp != Op::Count) {
                        const ValueId sv = repl.Get(in.b);
                        if (known.size() >= 64) known.erase(known.begin());
                        known.push_back(Entry{m, fwdOp, sv});
                    }
                }
                continue;
            }
        }
    }
    if (changed) ApplyReplacements(f, repl);
    return changed;
}

void ApplyValueMap(Function& f, std::vector<ValueId>& map) {
    Replacer r(f);
    r.map = std::move(map);
    r.any = true;
    ApplyReplacements(f, r);
    map = std::move(r.map);
}

void RunCorePasses(Function& f) {
    ElideValidityChecks(f);
    for (int i = 0; i < 8; ++i) {
        bool changed = false;
        changed |= FoldConstants(f);
        changed |= RemoveUnreachableBlocks(f);
        changed |= CleanupPhis(f);
        changed |= ForwardRegLoads(f);
        EliminateDeadCode(f);
        changed |= EliminateDeadStores(f);
        changed |= SimplifyLanes(f);
        if (!changed) break;
    }
    if (EliminateCleanValues(f)) {
        EliminateDeadCode(f);
        bool c = false;
        c |= FoldConstants(f);
        c |= SimplifyLanes(f);
        c |= CleanupPhis(f);
        c |= EliminateDeadStores(f);
        if (c) EliminateDeadCode(f);
    }
}

void RunDefaultPasses(Function& f) {
    RunCorePasses(f);
    if (OptimizeEndianNeutral(f)) EliminateDeadCode(f);
    if (ForwardGuestMemory(f)) EliminateDeadCode(f);
    if (CoalesceStores(f)) EliminateDeadCode(f);
    if (CoalesceLoads(f)) EliminateDeadCode(f);
    if (PairMemoryOps(f)) EliminateDeadCode(f);
    FuseCompareBranches(f);
}

}  // namespace poyo::ir
