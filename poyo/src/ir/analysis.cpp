#include "ir/analysis.h"

#include <algorithm>

namespace poyo::ir {

std::vector<BlockId> ReversePostOrder(const Function& f) {
    const uint32_t n = static_cast<uint32_t>(f.blocks.size());
    std::vector<BlockId> post;
    if (n == 0) return post;
    post.reserve(n);
    std::vector<uint8_t> state(n, 0);  // 0 unvisited, 1 on stack, 2 done
    struct Frame {
        BlockId b;
        uint32_t next;
        uint32_t count;
        BlockId succ[2];
    };
    std::vector<Frame> stack;
    auto push = [&](BlockId b) {
        Frame fr{b, 0, 0, {kNoBlock, kNoBlock}};
        fr.count = Successors(f, b, fr.succ);
        state[b] = 1;
        stack.push_back(fr);
    };
    push(0);
    while (!stack.empty()) {
        Frame& top = stack.back();
        if (top.next < top.count) {
            const BlockId s = top.succ[top.next++];
            if (s < n && state[s] == 0) push(s);
            continue;
        }
        state[top.b] = 2;
        post.push_back(top.b);
        stack.pop_back();
    }
    return std::vector<BlockId>(post.rbegin(), post.rend());
}

std::vector<BlockId> ComputeBlockOrder(const Function& f) {
    const uint32_t n = static_cast<uint32_t>(f.blocks.size());
    if (n <= 2) return ReversePostOrder(f);
    const Dominators dom = ComputeDominators(f);
    // Compute natural loop nesting depth for each block via backedges (u -> h where h dominates u).
    std::vector<uint16_t> loopDepth(n, 0);
    std::vector<uint8_t> inLoop(n, 0);
    std::vector<BlockId> work;
    for (BlockId u = 0; u < n; ++u) {
        if (!dom.Reachable(u)) continue;
        BlockId succ[2];
        const uint32_t ns = Successors(f, u, succ);
        for (uint32_t k = 0; k < ns; ++k) {
            const BlockId h = succ[k];
            if (h >= n || !dom.Dominates(h, u)) continue;
            work.clear();
            inLoop[h] = 1;
            ++loopDepth[h];
            if (u != h && !inLoop[u]) {
                inLoop[u] = 1;
                ++loopDepth[u];
                work.push_back(u);
            }
            while (!work.empty()) {
                const BlockId x = work.back();
                work.pop_back();
                for (BlockId p : f.blocks[x].preds) {
                    if (p < n && dom.Reachable(p) && !inLoop[p]) {
                        inLoop[p] = 1;
                        ++loopDepth[p];
                        work.push_back(p);
                    }
                }
            }
            // Clear only touched markers (loop headers are few).
            std::fill(inLoop.begin(), inLoop.end(), 0);
        }
    }
    // Cold exit score: blocks outside loops ending in HostExit / Exit / ExitIndirect / Return go later in layout.
    auto priority = [&](BlockId b) -> int {
        const Op top = f.insts[f.blocks[b].insts.back()].op;
        int score = static_cast<int>(loopDepth[b]) * 4;
        if (loopDepth[b] == 0) {
            if (top == Op::HostExit) score -= 3;
            else if (top == Op::Exit || top == Op::ExitIndirect || top == Op::Return) score -= 2;
        }
        return score;
    };
    std::vector<BlockId> post;
    post.reserve(n);
    std::vector<uint8_t> state(n, 0);
    struct Frame {
        BlockId b;
        uint32_t next;
        uint32_t count;
        BlockId succ[2];
    };
    std::vector<Frame> stack;
    auto push = [&](BlockId b) {
        Frame fr{b, 0, 0, {kNoBlock, kNoBlock}};
        fr.count = Successors(f, b, fr.succ);
        // In reversed postorder, the successor explored LAST lands immediately after `b`.
        // Explore lower-priority (cold / loop-exit) successor FIRST so hotter / in-loop successor falls through!
        if (fr.count == 2 && priority(fr.succ[0]) > priority(fr.succ[1])) std::swap(fr.succ[0], fr.succ[1]);
        state[b] = 1;
        stack.push_back(fr);
    };
    push(0);
    while (!stack.empty()) {
        Frame& top = stack.back();
        if (top.next < top.count) {
            const BlockId s = top.succ[top.next++];
            if (s < n && state[s] == 0) push(s);
            continue;
        }
        state[top.b] = 2;
        post.push_back(top.b);
        stack.pop_back();
    }
    return std::vector<BlockId>(post.rbegin(), post.rend());
}

bool Dominators::Dominates(BlockId a, BlockId b) const {
    if (!Reachable(a) || !Reachable(b)) return false;
    while (true) {
        if (a == b) return true;
        if (b == 0) return false;
        // Walking up from b only meets blocks earlier in RPO; stop once past a.
        if (rpoIndex[b] < rpoIndex[a]) return false;
        b = idom[b];
    }
}

Dominators ComputeDominators(const Function& f) {
    const uint32_t n = static_cast<uint32_t>(f.blocks.size());
    Dominators d;
    d.idom.assign(n, kNoBlock);
    d.rpoIndex.assign(n, ~0u);
    if (n == 0) return d;
    const std::vector<BlockId> rpo = ReversePostOrder(f);
    for (uint32_t i = 0; i < rpo.size(); ++i) d.rpoIndex[rpo[i]] = i;
    d.idom[0] = 0;
    auto intersect = [&](BlockId a, BlockId b) {
        while (a != b) {
            while (d.rpoIndex[a] > d.rpoIndex[b]) a = d.idom[a];
            while (d.rpoIndex[b] > d.rpoIndex[a]) b = d.idom[b];
        }
        return a;
    };
    bool changed = true;
    while (changed) {
        changed = false;
        for (uint32_t i = 1; i < rpo.size(); ++i) {
            const BlockId b = rpo[i];
            BlockId newIdom = kNoBlock;
            for (BlockId p : f.blocks[b].preds) {
                if (p >= n || d.rpoIndex[p] == ~0u || d.idom[p] == kNoBlock) continue;
                newIdom = newIdom == kNoBlock ? p : intersect(p, newIdom);
            }
            if (newIdom != kNoBlock && d.idom[b] != newIdom) {
                d.idom[b] = newIdom;
                changed = true;
            }
        }
    }
    return d;
}

Placement ComputePlacement(const Function& f) {
    Placement p;
    p.block.assign(f.insts.size(), kNoBlock);
    p.index.assign(f.insts.size(), ~0u);
    for (BlockId b = 0; b < f.blocks.size(); ++b) {
        const auto& insts = f.blocks[b].insts;
        for (uint32_t i = 0; i < insts.size(); ++i) {
            if (insts[i] >= f.insts.size()) continue;
            p.block[insts[i]] = b;
            p.index[insts[i]] = i;
        }
    }
    return p;
}

std::vector<uint32_t> UseCounts(const Function& f) {
    std::vector<uint32_t> counts(f.insts.size(), 0);
    for (const Block& block : f.blocks)
        for (ValueId v : block.insts)
            ForEachUse(f, v, [&](ValueId u) {
                if (u < counts.size()) ++counts[u];
            });
    return counts;
}

uint32_t PredIndex(const Function& f, BlockId b, BlockId pred) {
    const auto& preds = f.blocks[b].preds;
    for (uint32_t i = 0; i < preds.size(); ++i)
        if (preds[i] == pred) return i;
    return ~0u;
}

bool BitSet::Any() const {
    for (uint64_t w : words)
        if (w) return true;
    return false;
}

Liveness ComputeLiveness(const Function& f, OperandsFn operands, const void* ctx,
                         const std::vector<uint8_t>* ignore) {
    const uint32_t nb = static_cast<uint32_t>(f.blocks.size());
    const uint32_t nv = static_cast<uint32_t>(f.insts.size());
    Liveness live;
    if (nb == 0 || nv == 0) return live;
    if (nb == 1) {
        BlockId succ[2];
        const uint32_t ns = Successors(f, 0, succ);
        bool selfLoop = false;
        for (uint32_t s = 0; s < ns; ++s)
            if (succ[s] == 0) selfLoop = true;
        if (!selfLoop) return live;  // single acyclic block has empty liveIn and liveOut
    }

    const uint32_t words = static_cast<uint32_t>((nv + 63) / 64);
    const size_t stride = words;
    const size_t plane = static_cast<size_t>(nb) * stride;
    live.words = words;
    live.inWords.assign(plane, 0);
    live.outWords.assign(plane, 0);

    // Single contiguous buffer for use, def, phiOut (3 allocations total instead of 5 * nb).
    std::vector<uint64_t> tmp(plane * 3, 0);
    uint64_t* const useBuf = tmp.data();
    uint64_t* const defBuf = tmp.data() + plane;
    uint64_t* const phiBuf = tmp.data() + plane * 2;

    const std::vector<BlockId> rpo = ReversePostOrder(f);
    std::vector<uint32_t> rpoPos(nb, ~0u);
    for (uint32_t i = 0; i < rpo.size(); ++i) rpoPos[rpo[i]] = i;

    bool hasBackEdge = false;
    for (BlockId b : rpo) {
        uint64_t* const useRow = useBuf + static_cast<size_t>(b) * stride;
        uint64_t* const defRow = defBuf + static_cast<size_t>(b) * stride;
        const Block& block = f.blocks[b];
        for (ValueId v : block.insts) {
            const Inst& inst = f.insts[v];
            if (inst.op != Op::Phi && !(ignore && (*ignore)[v])) {
                ValueId ops[3];
                const uint32_t n = operands ? operands(f, v, ops, ctx) : ValueOperands(inst, ops);
                for (uint32_t i = 0; i < n; ++i) {
                    const ValueId u = ops[i];
                    if (u < nv && !((defRow[u >> 6] >> (u & 63)) & 1)) useRow[u >> 6] |= uint64_t{1} << (u & 63);
                }
            }
            defRow[v >> 6] |= uint64_t{1} << (v & 63);
        }
        for (ValueId v : block.insts) {
            const Inst& inst = f.insts[v];
            if (inst.op != Op::Phi) break;
            if (ignore && (*ignore)[v]) continue;
            for (uint32_t k = 0; k < inst.a && k < block.preds.size(); ++k) {
                const BlockId p = block.preds[k];
                const ValueId arg = f.phiArgs[inst.imm + k];
                if (p < nb && rpoPos[p] != ~0u && arg < nv)
                    phiBuf[static_cast<size_t>(p) * stride + (arg >> 6)] |= uint64_t{1} << (arg & 63);
            }
        }
        if (!hasBackEdge) {
            BlockId succ[2];
            const uint32_t ns = Successors(f, b, succ);
            const uint32_t bp = rpoPos[b];
            for (uint32_t s = 0; s < ns; ++s)
                if (succ[s] < nb && rpoPos[succ[s]] <= bp) hasBackEdge = true;
        }
    }

    uint64_t* const inBuf = live.inWords.data();
    uint64_t* const outBuf = live.outWords.data();
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t i = static_cast<uint32_t>(rpo.size()); i-- > 0;) {
            const BlockId b = rpo[i];
            BlockId succ[2];
            const uint32_t ns = Successors(f, b, succ);
            const size_t off = static_cast<size_t>(b) * stride;
            uint64_t* const outRow = outBuf + off;
            uint64_t* const inRow = inBuf + off;
            const uint64_t* const useRow = useBuf + off;
            const uint64_t* const defRow = defBuf + off;
            const uint64_t* const phiRow = phiBuf + off;
            if (ns == 0) {
                for (uint32_t w = 0; w < words; ++w) {
                    const uint64_t o = phiRow[w];
                    outRow[w] = o;
                    const uint64_t in = useRow[w] | (o & ~defRow[w]);
                    if (in != inRow[w]) {
                        inRow[w] = in;
                        changed = true;
                    }
                }
            } else if (ns == 1 && succ[0] < nb) {
                const uint64_t* const s0 = inBuf + static_cast<size_t>(succ[0]) * stride;
                for (uint32_t w = 0; w < words; ++w) {
                    const uint64_t o = phiRow[w] | s0[w];
                    outRow[w] = o;
                    const uint64_t in = useRow[w] | (o & ~defRow[w]);
                    if (in != inRow[w]) {
                        inRow[w] = in;
                        changed = true;
                    }
                }
            } else {
                for (uint32_t w = 0; w < words; ++w) {
                    uint64_t o = phiRow[w];
                    for (uint32_t s = 0; s < ns; ++s)
                        if (succ[s] < nb) o |= inBuf[static_cast<size_t>(succ[s]) * stride + w];
                    outRow[w] = o;
                    const uint64_t in = useRow[w] | (o & ~defRow[w]);
                    if (in != inRow[w]) {
                        inRow[w] = in;
                        changed = true;
                    }
                }
            }
        }
        if (!hasBackEdge) break;  // DAG: one reverse-RPO pass is already the exact fixed point
    }
    return live;
}

// --- State values

void StateTransfer(const Function& f, ValueId v, ValueId* sv) {
    const Inst& inst = f.insts[v];
    if (inst.flags & kFlagBarrier) {
        for (uint32_t r = 0; r < kRegCount; ++r) sv[r] = kNoValue;
        return;
    }
    if (inst.op == Op::LoadReg) {
        sv[inst.imm] = v;
    } else if (inst.op == Op::StoreReg) {
        ValueId& k = sv[inst.imm];
        if (k != inst.a) k = RegStateSize(static_cast<Reg>(inst.imm)) == 1 ? kNoValue : inst.a;
    }
}

void StateTransferCompact(const Function& f, ValueId v, const StateValues& sv, ValueId* known) {
    const Inst& inst = f.insts[v];
    if (inst.flags & kFlagBarrier) {
        std::fill_n(known, sv.nregs, kNoValue);
        return;
    }
    if (inst.op == Op::LoadReg) {
        const uint8_t s = sv.slotOf[inst.imm];
        if (s != StateValues::kUntouched) known[s] = v;
    } else if (inst.op == Op::StoreReg) {
        const uint8_t s = sv.slotOf[inst.imm];
        if (s != StateValues::kUntouched) {
            ValueId& k = known[s];
            if (k != inst.a) k = RegStateSize(static_cast<Reg>(inst.imm)) == 1 ? kNoValue : inst.a;
        }
    }
}

namespace {

constexpr ValueId kSvTop = ~1u;  // optimistic "not reached yet" (only while solving)

// Per block and register: what the block does to State's copy of the register, as seen from its end.
enum : ValueId { kSvPass = ~2u };  // the block leaves it as it found it (otherwise: a value, or kNoValue)

}  // namespace

StateValues ComputeStateValues(const Function& f) {
    const uint32_t nb = static_cast<uint32_t>(f.blocks.size());
    StateValues sv;
    std::fill_n(sv.slotOf, kRegCount, StateValues::kUntouched);
    if (nb <= 1) return sv;
    const std::vector<BlockId> rpo = ReversePostOrder(f);
    std::vector<uint32_t> rpoPos(nb, ~0u);
    for (uint32_t i = 0; i < rpo.size(); ++i) rpoPos[rpo[i]] = i;

    // First pass: collect touched registers (typically 6-16 out of kRegCount=92), last barrier per block, phis, and
    // back-edges. Allocating gen and sv.in with stride nregs instead of kRegCount shrinks working set ~10x.
    std::vector<uint32_t> startAfterBarrier(nb, 0);
    std::vector<uint8_t> blockBarrier(nb, 0);
    bool anyPhi = false;
    bool hasBackEdge = false;
    for (BlockId b : rpo) {
        const auto& insts = f.blocks[b].insts;
        if (!insts.empty() && f.insts[insts[0]].op == Op::Phi) anyPhi = true;
        uint32_t startIdx = 0;
        for (uint32_t i = 0; i < insts.size(); ++i) {
            const Inst& inst = f.insts[insts[i]];
            if (inst.flags & kFlagBarrier) {
                blockBarrier[b] = 1;
                startIdx = i + 1;
            } else if (inst.op == Op::LoadReg || inst.op == Op::StoreReg) {
                if (sv.slotOf[inst.imm] == StateValues::kUntouched) {
                    const uint8_t s = static_cast<uint8_t>(sv.nregs++);
                    sv.slotOf[inst.imm] = s;
                    sv.regOf[s] = static_cast<uint8_t>(inst.imm);
                }
            }
        }
        startAfterBarrier[b] = startIdx;
        if (!hasBackEdge) {
            BlockId succ[2];
            const uint32_t ns = Successors(f, b, succ);
            const uint32_t bp = rpoPos[b];
            for (uint32_t s = 0; s < ns; ++s)
                if (succ[s] < nb && rpoPos[succ[s]] <= bp) hasBackEdge = true;
        }
    }
    const uint32_t nregs = sv.nregs;
    if (nregs == 0) return sv;

    sv.in.assign(static_cast<size_t>(nb) * nregs, kNoValue);
    std::vector<ValueId> gen(static_cast<size_t>(nb) * nregs, kSvPass);
    for (BlockId b : rpo) {
        const auto& insts = f.blocks[b].insts;
        ValueId* const g = gen.data() + static_cast<size_t>(b) * nregs;
        for (uint32_t i = startAfterBarrier[b]; i < insts.size(); ++i) {
            const ValueId v = insts[i];
            const Inst& inst = f.insts[v];
            if (inst.op == Op::LoadReg) {
                g[sv.slotOf[inst.imm]] = v;
            } else if (inst.op == Op::StoreReg) {
                ValueId& k = g[sv.slotOf[inst.imm]];
                if (k != inst.a) k = RegStateSize(static_cast<Reg>(inst.imm)) == 1 ? kNoValue : inst.a;
            }
        }
    }

    auto out = [&](BlockId p, uint32_t slot) {
        const ValueId g = gen[static_cast<size_t>(p) * nregs + slot];
        if (g != kSvPass) return g;
        return blockBarrier[p] ? kNoValue : sv.in[static_cast<size_t>(p) * nregs + slot];
    };
    if (hasBackEdge) {
        for (BlockId b : rpo)
            if (b != 0 && !f.blocks[b].barrierEntry) std::fill_n(sv.InRow(b), nregs, kSvTop);
    }

    const uint32_t nv = static_cast<uint32_t>(f.insts.size());
    std::vector<BlockId> phiBlock;
    std::vector<uint32_t> nphiOf;
    bool anyShortPhi = false;
    if (anyPhi) {
        phiBlock.assign(nv, kNoBlock);
        nphiOf.assign(nb, 0);
        for (BlockId b : rpo) {
            const Block& block = f.blocks[b];
            uint32_t nphi = 0;
            for (ValueId v : block.insts) {
                if (f.insts[v].op != Op::Phi) break;
                phiBlock[v] = b;
                if (f.insts[v].a < block.preds.size()) anyShortPhi = true;
                ++nphi;
            }
            nphiOf[b] = nphi;
        }
    }
    struct ArgPhi {
        ValueId arg;
        uint32_t index;
        ValueId phi;
        bool operator<(const ArgPhi& o) const { return arg != o.arg ? arg < o.arg : index < o.index; }
    };
    // Build sorted (arg -> phi) lookup tables lazily, only for blocks with many phis that actually need phi-matching.
    std::vector<uint32_t> lazyOff;
    std::vector<ArgPhi> lazyTable;
    auto PlacedIn = [&](BlockId b, ValueId w) { return anyPhi && w < nv && phiBlock[w] == b; };
    auto meet = [&](BlockId b, uint32_t slot) -> ValueId {
        const Block& block = f.blocks[b];
        ValueId common = kSvTop;
        bool same = true;
        for (BlockId p : block.preds) {
            if (rpoPos[p] == ~0u) continue;
            const ValueId o = out(p, slot);
            if (o == kSvTop) continue;
            if (o == kNoValue) return kNoValue;
            if (common == kSvTop) common = o;
            else if (common != o) same = false;
        }
        if (common == kSvTop) return hasBackEdge ? common : kNoValue;
        if (same && !(f.insts[common].op == Op::Phi && PlacedIn(b, common))) return common;
        if (!anyPhi) return kNoValue;
        const uint32_t nphi = nphiOf[b];
        if (nphi == 0) return kNoValue;
        const uint32_t np = static_cast<uint32_t>(block.preds.size());
        auto matches = [&](ValueId v) {
            const Inst& phi = f.insts[v];
            for (uint32_t k = 0; k < np && k < phi.a; ++k) {
                const BlockId p = block.preds[k];
                if (rpoPos[p] == ~0u) continue;
                const ValueId o = out(p, slot);
                if (o != kSvTop && o != f.phiArgs[phi.imm + k]) return false;
            }
            return true;
        };
        if (nphi <= 16) {
            for (uint32_t i = 0; i < nphi; ++i)
                if (matches(block.insts[i])) return block.insts[i];
            return kNoValue;
        }
        uint32_t k0 = 0;
        ValueId o0 = kSvTop;
        for (; k0 < np; ++k0) {
            const BlockId p = block.preds[k0];
            if (rpoPos[p] == ~0u) continue;
            o0 = out(p, slot);
            if (o0 != kSvTop) break;
        }
        if (k0 == np) return kNoValue;
        if (lazyOff.empty()) lazyOff.assign(nb, ~0u);
        if (lazyOff[b] == ~0u) {
            lazyOff[b] = static_cast<uint32_t>(lazyTable.size());
            for (uint32_t k = 0; k < np; ++k) {
                const size_t first = lazyTable.size();
                for (uint32_t i = 0; i < nphi; ++i) {
                    const Inst& phi = f.insts[block.insts[i]];
                    lazyTable.push_back(ArgPhi{k < phi.a ? f.phiArgs[phi.imm + k] : kNoValue, i, block.insts[i]});
                }
                std::sort(lazyTable.begin() + static_cast<ptrdiff_t>(first), lazyTable.end());
            }
        }
        const ArgPhi* table = lazyTable.data() + lazyOff[b] + static_cast<size_t>(k0) * nphi;
        const ArgPhi* lo = std::lower_bound(table, table + nphi, ArgPhi{o0, 0, 0});
        ValueId best = kNoValue;
        uint32_t bestIndex = ~0u;
        for (const ArgPhi* it = lo; it != table + nphi && it->arg == o0; ++it)
            if (matches(it->phi)) {
                best = it->phi;
                bestIndex = it->index;
                break;
            }
        if (anyShortPhi) {
            for (const ArgPhi* it = std::lower_bound(table, table + nphi, ArgPhi{kNoValue, 0, 0});
                 it != table + nphi && it->index < bestIndex; ++it)
                if (matches(it->phi)) {
                    best = it->phi;
                    break;
                }
        }
        return best;
    };

    if (!hasBackEdge && !anyShortPhi) {
        for (BlockId b : rpo) {
            if (b == 0 || f.blocks[b].barrierEntry) continue;
            ValueId* in = sv.InRow(b);
            for (uint32_t s = 0; s < nregs; ++s) in[s] = meet(b, s);
        }
        return sv;
    }

    std::vector<uint8_t> dirty(nb, 1);
    auto touchSuccessors = [&](BlockId b) {
        BlockId succ[2];
        const uint32_t ns = Successors(f, b, succ);
        for (uint32_t si = 0; si < ns; ++si) dirty[succ[si]] = 1;
    };
    for (int round = 0; round < 16; ++round) {
        bool changed = false;
        for (BlockId b : rpo) {
            if (b == 0 || f.blocks[b].barrierEntry || !dirty[b]) continue;
            dirty[b] = 0;
            ValueId* in = sv.InRow(b);
            bool rowChanged = false;
            for (uint32_t s = 0; s < nregs; ++s) {
                const ValueId m = meet(b, s);
                if (m != in[s]) {
                    in[s] = m;
                    rowChanged = true;
                }
            }
            if (rowChanged) {
                changed = true;
                touchSuccessors(b);
            }
        }
        if (!changed) break;
    }
    auto holds = [&](BlockId b, uint32_t slot, ValueId w) {
        const Block& block = f.blocks[b];
        const bool isPhi = f.insts[w].op == Op::Phi && PlacedIn(b, w);
        for (uint32_t k = 0; k < block.preds.size(); ++k) {
            const BlockId p = block.preds[k];
            if (rpoPos[p] == ~0u) continue;
            const ValueId o = out(p, slot);
            if (o == kNoValue || o == kSvTop) return false;
            if (isPhi ? (k >= f.insts[w].a || f.phiArgs[f.insts[w].imm + k] != o) : o != w) return false;
        }
        return true;
    };
    for (BlockId b : rpo) {
        ValueId* in = sv.InRow(b);
        for (uint32_t s = 0; s < nregs; ++s)
            if (in[s] == kSvTop) in[s] = kNoValue;
    }
    std::fill(dirty.begin(), dirty.end(), 1);
    for (bool changed = true; changed;) {
        changed = false;
        for (BlockId b : rpo) {
            if (b == 0 || f.blocks[b].barrierEntry || !dirty[b]) continue;
            dirty[b] = 0;
            ValueId* in = sv.InRow(b);
            bool rowChanged = false;
            for (uint32_t s = 0; s < nregs; ++s) {
                if (in[s] == kNoValue || holds(b, s, in[s])) continue;
                in[s] = kNoValue;
                rowChanged = true;
            }
            if (rowChanged) {
                changed = true;
                touchSuccessors(b);
            }
        }
    }
    return sv;
}

}  // namespace poyo::ir
