#include "ir/regalloc.h"

#include "ir/analysis.h"
#include "ir/print.h"

#include <algorithm>
#include <bit>
#include <cstdarg>
#include <cstdio>

namespace poyo::ir {

RegClass ClassOf(Type t) { return (t == Type::F64 || t == Type::V128) ? RegClass::Vec : RegClass::Int; }

TargetRegs::TargetRegs() {
    callOps[static_cast<size_t>(Op::CallHelper)] = true;
    callOps[static_cast<size_t>(Op::Interp)] = true;
}

const EdgeMoves* Allocation::FindEdge(BlockId from, uint32_t succ) const {
    for (const EdgeMoves& e : edges)
        if (e.from == from && e.succ == succ) return &e;
    return nullptr;
}

namespace {

bool HasEffect(const Inst& inst) {
    return (inst.flags & (kFlagSideEffect | kFlagBarrier)) || (GetOpInfo(inst.op).flags & kOpSideEffect) ||
           IsTerminator(inst.op);
}

bool FusedBranch(const Function& f, const Inst& inst) {
    if (inst.op != Op::Branch || !(inst.flags & kFlagFusedCmp)) return false;
    const Op cop = f.insts[inst.a].op;
    return cop == Op::CrBit || cop == Op::RegionValid;
}

// The operands an instruction's code reads: a fused Branch reads its compare's (or And's) operands, not the CrBit (or
// nothing for RegionValid); a load / store with a fused address reads the Add's operands, not the Add.
uint32_t EffectiveOperands(const Function& f, ValueId v, ValueId out[3]) {
    const Inst& inst = f.insts[v];
    if (FusedBranch(f, inst)) {
        if (f.insts[inst.a].op == Op::RegionValid) return 0;
        const Inst& cmp = f.insts[f.insts[inst.a].a];
        if ((cmp.op == Op::CmpS || cmp.op == Op::CmpU) && (f.insts[cmp.a].flags & kFlagFusedCmp) &&
            f.insts[cmp.a].op == Op::And) {
            const Inst& an = f.insts[cmp.a];
            out[0] = an.a;
            out[1] = an.b;
            return 2;
        }
        out[0] = cmp.a;
        out[1] = cmp.b;
        return 2;
    }
    if (IsPlainMemoryOp(inst) && (f.insts[inst.a].flags & kFlagFusedAddr) && f.insts[inst.a].op == Op::Add) {
        const Inst& add = f.insts[inst.a];
        out[0] = add.a;
        out[1] = add.b;
        if (IsStoreOp(inst.op)) {
            out[2] = inst.b;
            return 3;
        }
        return 2;
    }
    return ValueOperands(inst, out);
}

uint32_t EffectiveOperandsFn(const Function& f, ValueId v, ValueId out[3], const void*) {
    return EffectiveOperands(f, v, out);
}

// Which instructions produce code: side effects and terminators, and whatever they (transitively) read.
std::vector<uint8_t> EmittedSet(const Function& f, const std::vector<BlockId>& order) {
    std::vector<uint8_t> emitted(f.insts.size(), 0);
    std::vector<ValueId> work;
    for (BlockId b : order)
        for (ValueId v : f.blocks[b].insts)
            if (HasEffect(f.insts[v])) {
                emitted[v] = 1;
                work.push_back(v);
            }
    auto mark = [&](ValueId u) {
        if (u < emitted.size() && !emitted[u]) {
            emitted[u] = 1;
            work.push_back(u);
        }
    };
    while (!work.empty()) {
        const ValueId v = work.back();
        work.pop_back();
        const Inst& inst = f.insts[v];
        if (inst.op == Op::Phi) {
            for (uint32_t i = 0; i < inst.a; ++i) mark(f.phiArgs[inst.imm + i]);
            continue;
        }
        ValueId ops[3];
        const uint32_t n = EffectiveOperands(f, v, ops);
        for (uint32_t i = 0; i < n; ++i) mark(ops[i]);
    }
    return emitted;
}

bool StateRematReg(Reg r) { return RegStateSize(r) != 1; }

// LoadReg values whose register field in State holds them at every emitted use (analysis.h StateValues): the value
// can live in State (LocKind::StateRemat).
std::vector<uint8_t> StateResident(const Function& f, const std::vector<BlockId>& order,
                                   const std::vector<uint8_t>& emitted) {
    const uint32_t nv = static_cast<uint32_t>(f.insts.size());
    std::vector<uint8_t> ok(nv, 0);
    bool any = false;
    for (BlockId b : order)
        for (ValueId v : f.blocks[b].insts) {
            const Inst& inst = f.insts[v];
            if (inst.op == Op::LoadReg && emitted[v] && StateRematReg(static_cast<Reg>(inst.imm))) ok[v] = any = true;
        }
    if (!any) return ok;
    ValueId known[kRegCount];
    auto check = [&](ValueId u) {
        if (u < nv && ok[u] && known[f.insts[u].imm] != u) ok[u] = 0;
    };
    if (f.blocks.size() == 1) {
        std::fill_n(known, kRegCount, kNoValue);
        const Block& blk = f.blocks[0];
        for (ValueId v : blk.insts) {
            if (f.insts[v].op != Op::Phi && emitted[v]) {
                ValueId ops[3];
                const uint32_t n = EffectiveOperands(f, v, ops);
                for (uint32_t i = 0; i < n; ++i) check(ops[i]);
            }
            StateTransfer(f, v, known);
        }
        // Check self-loop phi args if block 0 loops back to itself.
        const uint32_t k = PredIndex(f, 0, 0);
        if (k != ~0u) {
            for (ValueId v : blk.insts) {
                const Inst& phi = f.insts[v];
                if (phi.op != Op::Phi) break;
                if (emitted[v] && k < phi.a) check(f.phiArgs[phi.imm + k]);
            }
        }
        return ok;
    }
    const StateValues sv = ComputeStateValues(f);
    if (sv.nregs == 0) {
        std::fill(ok.begin(), ok.end(), 0);
        return ok;
    }
    auto checkCompact = [&](ValueId u) {
        if (u < nv && ok[u]) {
            const uint8_t s = sv.slotOf[f.insts[u].imm];
            if (s == StateValues::kUntouched || known[s] != u) ok[u] = 0;
        }
    };
    for (BlockId b : order) {
        const ValueId* in = sv.InRow(b);
        std::copy(in, in + sv.nregs, known);
        for (ValueId v : f.blocks[b].insts) {
            if (f.insts[v].op != Op::Phi && emitted[v]) {
                ValueId ops[3];
                const uint32_t n = EffectiveOperands(f, v, ops);
                for (uint32_t i = 0; i < n; ++i) checkCompact(ops[i]);
            }
            StateTransferCompact(f, v, sv, known);
        }
        // Phi arguments are read by the edge moves, after the terminator.
        BlockId succ[2];
        const uint32_t ns = Successors(f, b, succ);
        for (uint32_t si = 0; si < ns; ++si) {
            const Block& s = f.blocks[succ[si]];
            const uint32_t k = PredIndex(f, succ[si], b);
            if (k == ~0u) continue;
            for (ValueId v : s.insts) {
                const Inst& phi = f.insts[v];
                if (phi.op != Op::Phi) break;
                if (emitted[v] && k < phi.a) checkCompact(f.phiArgs[phi.imm + k]);
            }
        }
    }
    return ok;
}

constexpr uint32_t kNoHome = ~0u;

// Whether a value of type t can live in State's field of register r (same type, a full-width field).
bool HomeFits(uint32_t r, Type t) {
    return r < kRegCount && StateRematReg(static_cast<Reg>(r)) && RegType(static_cast<Reg>(r)) == t;
}
// Whether the allocation may also write such a value there. Not the GQRs or tracked SDA bases (r2, r13): their
// StoreReg does more than store (the runtime's table check, jit_abi.h), so it must keep its code, and the runtime may
// look at their fields.
bool WritableHome(uint32_t r, Type t) {
    return HomeFits(r, t) && !(r >= static_cast<uint32_t>(Reg::Gqr0) && r < static_cast<uint32_t>(Reg::Gqr0) + 8) &&
           r != static_cast<uint32_t>(GprReg(2)) && r != static_cast<uint32_t>(GprReg(13));
}

bool ReadsAllState(const Inst& inst) {
    return (inst.flags & kFlagBarrier) || (GetOpInfo(inst.op).flags & (kOpBarrier | kOpLeavesRegion));
}

// State homes (regalloc.h, LocKind::StateRemat): which values may live in their guest register's State field when
// they get no host register. A value v of register R qualifies when
//   (a) right after v's definition, State's copy of R is dead: every path reaches a StoreReg of R before anything
//       reads that field (an emitted LoadReg of R, a barrier, an instruction that leaves the region), so writing v
//       there changes nothing the program can observe; and
//   (b) nothing writes the field while v is live (a StoreReg of R with another value, a barrier).
// Two values given the same home must not interfere: neither may be written there (its definition; a phi's edge
// moves) while the other is live. LoadRegs write nothing, so two LoadRegs never conflict (StateValues already
// proves each of them). `conflicts` lists the interfering pairs with the same candidate; the linear scan checks
// them when it gives out homes (HomeTable). The candidate register comes from the program: the register a LoadReg
// read, else the first StoreReg of the value; phis and their arguments share candidates, so a phi and its incoming
// values homed together need no edge moves.
struct HomeInfo {
    std::vector<uint32_t> reg;                         // per value, kNoHome when it has no usable home
    std::vector<std::pair<ValueId, ValueId>> conflicts;
};

HomeInfo HomeCandidates(const Function& f, const std::vector<BlockId>& order, const std::vector<uint8_t>& emitted,
                        const Liveness& live) {
    const uint32_t nv = static_cast<uint32_t>(f.insts.size());
    HomeInfo info;
    std::vector<uint32_t>& home = info.reg;
    home.assign(nv, kNoHome);
    bool any = false;
    for (BlockId b : order)
        for (ValueId v : f.blocks[b].insts) {
            const Inst& inst = f.insts[v];
            if (!emitted[v]) continue;
            if (inst.op == Op::LoadReg) {
                if (HomeFits(static_cast<uint32_t>(inst.imm), inst.type)) home[v] = static_cast<uint32_t>(inst.imm);
            } else if (inst.op == Op::StoreReg && inst.a < nv && home[inst.a] == kNoHome &&
                       !IsConstOp(f.insts[inst.a].op) &&
                       WritableHome(static_cast<uint32_t>(inst.imm), f.insts[inst.a].type)) {
                home[inst.a] = static_cast<uint32_t>(inst.imm);
                any = true;
            }
        }
    if (!any) return info;
    for (int round = 0; round < 2; ++round)
        for (BlockId b : order)
            for (ValueId v : f.blocks[b].insts) {
                const Inst& phi = f.insts[v];
                if (phi.op != Op::Phi) break;
                if (!emitted[v]) continue;
                for (uint32_t k = 0; k < phi.a && home[v] == kNoHome; ++k) {
                    const uint32_t h = home[f.phiArgs[phi.imm + k]];
                    if (h != kNoHome && WritableHome(h, phi.type)) home[v] = h;
                }
                if (home[v] == kNoHome) continue;
                for (uint32_t k = 0; k < phi.a; ++k) {
                    const ValueId arg = f.phiArgs[phi.imm + k];
                    if (home[arg] == kNoHome && !IsConstOp(f.insts[arg].op) && f.insts[arg].type == phi.type)
                        home[arg] = home[v];
                }
            }

    // (a): backward "some path reads State's field of R before a StoreReg of R" per register, at block ends.
    const uint32_t nb = static_cast<uint32_t>(f.blocks.size());
    constexpr uint32_t kW = (kRegCount + 63) / 64;
    struct Bits {
        uint64_t w[kW] = {};
    };
    auto transfer = [&](ValueId v, Bits& need) {
        const Inst& inst = f.insts[v];
        if (inst.op == Op::Phi) return;
        if (ReadsAllState(inst)) {
            for (uint32_t i = 0; i < kW; ++i) need.w[i] = ~uint64_t{0};
        } else if (inst.op == Op::StoreReg && StateRematReg(static_cast<Reg>(inst.imm))) {
            need.w[inst.imm / 64] &= ~(uint64_t{1} << (inst.imm % 64));
        } else if (inst.op == Op::LoadReg && emitted[v]) {
            need.w[inst.imm / 64] |= uint64_t{1} << (inst.imm % 64);
        }
    };
    // Block summaries (needIn = gen | (needOut & ~kill)), then a fixed point over blocks only.
    std::vector<Bits> gen(nb), kill(nb), needIn(nb), needOut(nb);
    std::vector<uint32_t> orderPos(nb, ~0u);
    for (uint32_t i = 0; i < order.size(); ++i) orderPos[order[i]] = i;
    bool hasBackEdge = false;
    for (BlockId b : order) {
        Bits g, k;
        const std::vector<ValueId>& insts = f.blocks[b].insts;
        for (size_t j = insts.size(); j-- > 0;) {
            const ValueId v = insts[j];
            const Inst& inst = f.insts[v];
            if (inst.op == Op::Phi) break;
            if (ReadsAllState(inst)) {
                for (uint32_t w = 0; w < kW; ++w) g.w[w] = ~uint64_t{0}, k.w[w] = 0;
            } else if (inst.op == Op::StoreReg && StateRematReg(static_cast<Reg>(inst.imm))) {
                g.w[inst.imm / 64] &= ~(uint64_t{1} << (inst.imm % 64));
                k.w[inst.imm / 64] |= uint64_t{1} << (inst.imm % 64);
            } else if (inst.op == Op::LoadReg && emitted[v]) {
                g.w[inst.imm / 64] |= uint64_t{1} << (inst.imm % 64);
                k.w[inst.imm / 64] &= ~(uint64_t{1} << (inst.imm % 64));
            }
        }
        gen[b] = g;
        kill[b] = k;
        needIn[b] = g;
        if (!hasBackEdge) {
            BlockId succ[2];
            const uint32_t ns = Successors(f, b, succ);
            const uint32_t bp = orderPos[b];
            for (uint32_t si = 0; si < ns; ++si)
                if (succ[si] < nb && orderPos[succ[si]] <= bp) hasBackEdge = true;
        }
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t i = static_cast<uint32_t>(order.size()); i-- > 0;) {
            const BlockId b = order[i];
            Bits n;
            BlockId succ[2];
            const uint32_t ns = Successors(f, b, succ);
            for (uint32_t si = 0; si < ns; ++si)
                for (uint32_t w = 0; w < kW; ++w) n.w[w] |= needIn[succ[si]].w[w];
            needOut[b] = n;
            for (uint32_t w = 0; w < kW; ++w) {
                const uint64_t in = gen[b].w[w] | (n.w[w] & ~kill[b].w[w]);
                if (in != needIn[b].w[w]) {
                    needIn[b].w[w] = in;
                    changed = true;
                }
            }
        }
        if (!hasBackEdge) break;
    }
    auto needs = [](const Bits& n, uint32_t r) { return (n.w[r / 64] >> (r % 64)) & 1; };
    // Walk each block backward with both the State need and the live values: drop candidates whose field is needed
    // right after their definition (a) or written while they are live (b), and record interfering pairs. LoadRegs
    // keep their candidate: whether one may live in State is StateValues' call (StateResident), and the pairs it is
    // part of must stay recorded. The live candidates of each register are kept in an intrusive doubly-linked list
    // indexed by ValueId (zero per-register heap allocations).
    BitSet cur;
    ValueId headBy[kRegCount];
    std::fill_n(headBy, kRegCount, kNoValue);
    std::vector<ValueId> prevLive(nv, kNoValue);
    std::vector<ValueId> nextLive(nv, kNoValue);
    std::vector<uint32_t> listed(nv, kNoHome);  // the register list a live candidate sits in
    uint32_t touched[kRegCount];
    uint8_t isTouched[kRegCount] = {};
    uint32_t nTouched = 0;
    auto makeLive = [&](ValueId u) {
        if (cur.Test(u)) return;
        cur.Set(u);
        const uint32_t r = home[u];
        if (r == kNoHome) return;
        const ValueId h = headBy[r];
        if (!isTouched[r]) {
            isTouched[r] = 1;
            touched[nTouched++] = r;
        }
        if (h != kNoValue) prevLive[h] = u;
        prevLive[u] = kNoValue;
        nextLive[u] = h;
        headBy[r] = u;
        listed[u] = r;
    };
    auto makeDead = [&](ValueId u) {
        if (!cur.Test(u)) return;
        cur.Clear(u);
        const uint32_t r = listed[u];
        if (r == kNoHome) return;
        const ValueId pr = prevLive[u];
        const ValueId nx = nextLive[u];
        if (pr != kNoValue) nextLive[pr] = nx;
        else headBy[r] = nx;
        if (nx != kNoValue) prevLive[nx] = pr;
        listed[u] = kNoHome;
    };
    auto conflictsWithLive = [&](ValueId v) {
        const uint32_t r = home[v];
        const bool loadReg = f.insts[v].op == Op::LoadReg;
        for (ValueId u = headBy[r]; u != kNoValue; u = nextLive[u])
            if (u != v && home[u] == r && !(loadReg && f.insts[u].op == Op::LoadReg)) info.conflicts.emplace_back(v, u);
    };
    cur.Resize(nv);
    for (BlockId b : order) {
        for (uint32_t ti = 0; ti < nTouched; ++ti) {
            const uint32_t r = touched[ti];
            for (ValueId u = headBy[r]; u != kNoValue; u = nextLive[u]) listed[u] = kNoHome;
            headBy[r] = kNoValue;
            isTouched[r] = 0;
        }
        nTouched = 0;
        std::fill(cur.words.begin(), cur.words.end(), 0);
        live.ForEachOut(b, [&](uint32_t u) { makeLive(u); });
        Bits n = needOut[b];
        const std::vector<ValueId>& insts = f.blocks[b].insts;
        for (size_t j = insts.size(); j-- > 0;) {
            const ValueId v = insts[j];
            const Inst& inst = f.insts[v];
            if (inst.op == Op::Phi) {
                if (home[v] != kNoHome && needs(needIn[b], home[v])) home[v] = kNoHome;
                // Written on entry: interferes with what is live into the block, the block's other live phis
                // included (both are live here once the block has been walked; phis come first, so this is final).
                if (home[v] != kNoHome) conflictsWithLive(v);
                continue;
            }
            if (home[v] != kNoHome && inst.op != Op::LoadReg && needs(n, home[v])) home[v] = kNoHome;
            transfer(v, n);
            if (!emitted[v]) continue;
            if (home[v] != kNoHome) conflictsWithLive(v);
            if (inst.op == Op::StoreReg && StateRematReg(static_cast<Reg>(inst.imm))) {
                const uint32_t r = static_cast<uint32_t>(inst.imm);
                for (ValueId u = headBy[r]; u != kNoValue; u = nextLive[u])
                    if (home[u] == r && u != inst.a && f.insts[u].op != Op::LoadReg) home[u] = kNoHome;
            } else if (inst.flags & kFlagBarrier) {
                cur.ForEach([&](uint32_t u) {
                    if (u != v && f.insts[u].op != Op::LoadReg) home[u] = kNoHome;
                });
            }
            makeDead(v);
            ValueId ops[3];
            const uint32_t k = EffectiveOperands(f, v, ops);
            for (uint32_t i = 0; i < k; ++i)
                if (ops[i] < nv) makeLive(ops[i]);
        }
    }
    return info;
}

// Which values hold their State home so far, and who interferes with whom (HomeInfo::conflicts as adjacency).
struct HomeTable {
    std::vector<uint8_t> held;
    std::vector<uint32_t> first;  // CSR over `partner`
    std::vector<ValueId> partner;
    explicit HomeTable(uint32_t nv) : held(nv, 0), first(nv + 1, 0) {}
    void SetConflicts(const HomeInfo& info) {
        const uint32_t nv = static_cast<uint32_t>(held.size());
        for (const auto& [a, b] : info.conflicts) ++first[a + 1], ++first[b + 1];
        for (uint32_t v = 0; v < nv; ++v) first[v + 1] += first[v];
        partner.resize(first[nv]);
        std::vector<uint32_t> fill(first.begin(), first.end() - 1);
        for (const auto& [a, b] : info.conflicts) partner[fill[a]++] = b, partner[fill[b]++] = a;
    }
    bool Take(ValueId v) {
        for (uint32_t i = first[v]; i < first[v + 1]; ++i)
            if (held[partner[i]]) return false;
        held[v] = 1;
        return true;
    }
};

struct Interval {
    ValueId v;
    uint32_t start;
    uint32_t end;
    RegClass cls;
    bool isConst;
    bool inState;  // a LoadReg State keeps holding at every use: evicting it costs nothing (LocKind::StateRemat)
    bool needCallee;
    uint64_t forbidden = 0;  // per-op clobbered registers overlapping [start, end]
    bool hasReg = false;
    uint8_t reg = 0;
    bool spilled = false;   // gets a spill slot
    bool stateLoc = false;  // gets LocKind::StateRemat
    uint32_t home = ~0u;    // the register whose State field may hold it instead of a spill slot (kNoHome: none)
};

struct Failer {
    std::string* error;
    bool Fail(const char* fmt, ...) __attribute__((format(printf, 2, 3))) {
        if (error) {
            char buf[512];
            va_list ap;
            va_start(ap, fmt);
            std::vsnprintf(buf, sizeof buf, fmt, ap);
            va_end(ap);
            *error = buf;
        }
        return false;
    }
};

// Sequentializes the parallel copy `pending` (each destination once), breaking cycles through LocKind::Scratch.
void Sequentialize(std::vector<Move> pending, std::vector<Move>& out) {
    while (!pending.empty()) {
        bool progress = false;
        for (size_t i = 0; i < pending.size(); ++i) {
            bool blocked = false;
            for (size_t j = 0; j < pending.size(); ++j)
                if (j != i && pending[j].from == pending[i].to) {
                    blocked = true;
                    break;
                }
            if (blocked) continue;
            out.push_back(pending[i]);
            pending.erase(pending.begin() + static_cast<ptrdiff_t>(i));
            progress = true;
            break;
        }
        if (progress) continue;
        // Every remaining destination is still read: a cycle. Park the content of one destination in Scratch.
        const Location d = pending[0].to;
        size_t reader = 0;
        for (size_t j = 0; j < pending.size(); ++j)
            if (pending[j].from == d) reader = j;
        Move park;
        park.from = d;
        park.to = Location{LocKind::Scratch, 0, 0};
        park.type = pending[reader].type;
        park.value = pending[reader].value;
        out.push_back(park);
        for (Move& m : pending)
            if (m.from == d) m.from = park.to;
    }
}

}  // namespace


bool Allocate(const Function& f, const TargetRegs& target, Allocation& out, std::string* error) {
    Failer fail{error};
    const uint32_t nv = static_cast<uint32_t>(f.insts.size());
    out = Allocation{};
    out.order = ComputeBlockOrder(f);
    out.loc.assign(nv, Location{});
    out.liveAcross.assign(nv, RegMask{});

    const std::vector<uint8_t> emitted = EmittedSet(f, out.order);
    std::vector<uint8_t> ignore(nv, 0);
    for (ValueId v = 0; v < nv; ++v) ignore[v] = !emitted[v];
    const Liveness live = ComputeLiveness(f, &EffectiveOperandsFn, nullptr, &ignore);

    // Positions: a block's phis at its start, its instructions at even positions after it.
    const uint32_t nb = static_cast<uint32_t>(f.blocks.size());
    std::vector<uint32_t> blockStart(nb, 0), blockEnd(nb, 0);
    std::vector<uint8_t> reachable(nb, 0);
    for (BlockId b : out.order) reachable[b] = 1;
    std::vector<uint32_t> pos(nv, 0);
    std::vector<ValueId> linear;  // non-phi instructions in order
    linear.reserve(nv);
    std::vector<uint32_t> callPos;
    struct ClobberAt {
        uint32_t pos;
        uint64_t mask;
    };
    std::vector<ClobberAt> clobbers[2];
    uint32_t p = 0;
    for (BlockId b : out.order) {
        p += 2;
        blockStart[b] = p;
        for (ValueId v : f.blocks[b].insts) {
            if (f.insts[v].op == Op::Phi) {
                pos[v] = blockStart[b];
                continue;
            }
            p += 2;
            pos[v] = p;
            linear.push_back(v);
            if (emitted[v]) {
                const Op op = f.insts[v].op;
                if (target.IsCall(op)) callPos.push_back(p);
                const uint64_t ci = target.clobberInt[static_cast<size_t>(op)];
                const uint64_t cv = target.clobberVec[static_cast<size_t>(op)];
                if (ci) clobbers[0].push_back({p, ci});
                if (cv) clobbers[1].push_back({p, cv});
            }
        }
        blockEnd[b] = p;
    }

    // Intervals: [definition, last use], widened to cover every block the value is live in or out of.
    std::vector<uint32_t> start(nv, ~0u), end(nv, 0);
    std::vector<uint32_t> uses(nv, 0);
    auto use = [&](ValueId u, uint32_t at) {
        end[u] = std::max(end[u], at);
        ++uses[u];
    };
    for (BlockId b : out.order) {
        const Block& block = f.blocks[b];
        for (ValueId v : block.insts) {
            if (!emitted[v]) continue;
            start[v] = pos[v];
            const Inst& inst = f.insts[v];
            if (inst.op == Op::Phi) {
                for (uint32_t k = 0; k < inst.a; ++k) {
                    const BlockId pred = block.preds[k];
                    // Unreachable predecessors never take the edge.
                    if (reachable[pred]) use(f.phiArgs[inst.imm + k], blockEnd[pred]);
                }
                continue;
            }
            ValueId ops[3];
            const uint32_t n = EffectiveOperands(f, v, ops);
            for (uint32_t i = 0; i < n; ++i) use(ops[i], pos[v]);
        }
        live.ForEachIn(b, [&](uint32_t v) { end[v] = std::max(end[v], blockStart[b]); });
        live.ForEachOut(b, [&](uint32_t v) { end[v] = std::max(end[v], blockEnd[b]); });
    }

    const std::vector<uint8_t> inState = StateResident(f, out.order, emitted);
    // Loops as position spans (a back edge to an earlier block in the order covers everything between).
    std::vector<std::pair<uint32_t, uint32_t>> loops;
    {
        std::vector<uint32_t> rank(nb, ~0u);
        for (uint32_t i = 0; i < out.order.size(); ++i) rank[out.order[i]] = i;
        for (BlockId b : out.order) {
            BlockId succ[2];
            const uint32_t ns = Successors(f, b, succ);
            for (uint32_t si = 0; si < ns; ++si)
                if (rank[succ[si]] <= rank[b]) loops.emplace_back(blockStart[succ[si]], blockEnd[b]);
        }
    }
    // A use inside a loop the definition is not in (a register would avoid a load per iteration).
    auto loopUse = [&](uint32_t def, uint32_t at) {
        for (const auto& [lo, hi] : loops)
            if (lo <= at && at <= hi && !(lo <= def && def <= hi)) return true;
        return false;
    };

    std::vector<Interval> intervals;
    intervals.reserve(nv);
    uint32_t maxStart = 0;
    for (ValueId v = 0; v < nv; ++v) {
        if (!emitted[v] || uses[v] == 0 || f.insts[v].type == Type::None || start[v] == ~0u) continue;
        Interval iv;
        iv.v = v;
        iv.start = start[v];
        iv.end = end[v];
        if (iv.start > maxStart) maxStart = iv.start;
        iv.cls = ClassOf(f.insts[v].type);
        iv.isConst = IsConstOp(f.insts[v].op);
        iv.inState = inState[v] != 0;
        // A LoadReg's own field already holds it (no write); for it, homing is the StateValues proof (inState).
        if (f.insts[v].op == Op::LoadReg && iv.inState) iv.home = static_cast<uint32_t>(f.insts[v].imm);
        const auto it = std::upper_bound(callPos.begin(), callPos.end(), iv.start);
        iv.needCallee = it != callPos.end() && *it < iv.end;
        const auto& cl = clobbers[static_cast<int>(iv.cls)];
        if (!cl.empty()) {
            auto cit = std::lower_bound(cl.begin(), cl.end(), iv.start,
                                        [](const ClobberAt& c, uint32_t s) { return c.pos < s; });
            for (; cit != cl.end() && cit->pos <= iv.end; ++cit) iv.forbidden |= cit->mask;
        }
        intervals.push_back(iv);
    }
    if (intervals.size() > 1) {
        // Stable O(N) counting sort by `start`: since `intervals` is built in ascending `v` order, this yields the
        // exact (start, v) order without O(N log N) comparisons.
        std::vector<uint32_t> bucket(static_cast<size_t>(maxStart) + 2, 0);
        for (const Interval& iv : intervals) ++bucket[iv.start + 1];
        for (size_t i = 0; i <= maxStart; ++i) bucket[i + 1] += bucket[i];
        std::vector<Interval> sorted(intervals.size());
        for (const Interval& iv : intervals) sorted[bucket[iv.start]++] = iv;
        intervals.swap(sorted);
    }

    // Hints: a phi prefers an argument's register, a phi argument the phi's.
    std::vector<ValueId> phiOfArg(nv, kNoValue);
    for (BlockId b : out.order)
        for (ValueId v : f.blocks[b].insts) {
            const Inst& inst = f.insts[v];
            if (inst.op != Op::Phi) break;
            for (uint32_t k = 0; k < inst.a; ++k) {
                const ValueId arg = f.phiArgs[inst.imm + k];
                if (phiOfArg[arg] == kNoValue) phiOfArg[arg] = v;
            }
        }
    std::vector<int32_t> intervalOf(nv, -1);
    for (size_t i = 0; i < intervals.size(); ++i) intervalOf[intervals[i].v] = static_cast<int32_t>(i);
    // Affinity groups: phis and their arguments, transitively (union-find). A member prefers the register the group
    // got last, so chains of phis through joins and loops tend to stay in one register (no edge moves).
    std::vector<ValueId> group(nv);
    for (ValueId v = 0; v < nv; ++v) group[v] = v;
    auto find = [&](ValueId v) {
        while (group[v] != v) v = group[v] = group[group[v]];
        return v;
    };
    for (BlockId b : out.order)
        for (ValueId v : f.blocks[b].insts) {
            const Inst& inst = f.insts[v];
            if (inst.op != Op::Phi) break;
            for (uint32_t k = 0; k < inst.a; ++k) {
                const ValueId arg = f.phiArgs[inst.imm + k];
                if (arg < nv && !IsConstOp(f.insts[arg].op)) group[find(arg)] = find(v);
            }
        }
    std::vector<int16_t> groupReg(nv, -1);

    int32_t owner[2][64];
    for (int i = 0; i < 64; ++i) owner[0][i] = owner[1][i] = -1;
    std::vector<int32_t> active;  // intervals holding a register
    active.reserve(32);
    // Homes for values other than LoadRegs are worked out on the first eviction that could use one (most regions
    // never evict anything).
    HomeInfo homeInfo;
    HomeTable homes(nv);
    bool homesKnown = false;
    // An interval that gets no register lives in its State home when it has one and no other holder overlaps it
    // (LoadRegs: free, no code at all; other values: a store at the definition, as a spill, but no slot, and the
    // StoreReg of the value to that register needs no code), else in a spill slot.
    auto knowHomes = [&] {
        if (homesKnown) return;
        homeInfo = HomeCandidates(f, out.order, emitted, live);
        homes.SetConflicts(homeInfo);
        homesKnown = true;
    };
    auto evict = [&](Interval& x) {
        if (f.insts[x.v].op != Op::LoadReg && !x.isConst) {
            knowHomes();
            x.home = homeInfo.reg[x.v];
        }
        if (x.home != kNoHome && homes.Take(x.v)) x.stateLoc = true;
        else x.spilled = true;
    };
    auto callerSaved = [&](RegClass c, uint8_t r) {
        return ((c == RegClass::Int ? target.intCallerSaved : target.vecCallerSaved) >> r) & 1;
    };
    auto regsOf = [&](RegClass c) -> const std::vector<uint8_t>& {
        return c == RegClass::Int ? target.intRegs : target.vecRegs;
    };
    for (size_t ii = 0; ii < intervals.size(); ++ii) {
        Interval& cur = intervals[ii];
        // Expire intervals that ended before this one starts.
        for (size_t j = 0; j < active.size();) {
            Interval& a = intervals[active[j]];
            if (a.end < cur.start) {
                owner[static_cast<int>(a.cls)][a.reg] = -1;
                active[j] = active.back();
                active.pop_back();
            } else {
                ++j;
            }
        }
        // Constants never hold a register: every backend folds them as immediates or materializes them into a
        // scratch register at the use, which costs no more than the move a register copy would need.
        if (cur.isConst) continue;
        // A State-resident load read once is read at its use (often as a memory operand): no register, no code at
        // the LoadReg. Unless that use is in a loop the load is not in.
        if (cur.inState && uses[cur.v] == 1 && !loopUse(cur.start, cur.end) && homes.Take(cur.v)) {
            cur.stateLoc = true;
            continue;
        }
        const int c = static_cast<int>(cur.cls);
        auto acceptable = [&](uint8_t r) {
            return (!cur.needCallee || !callerSaved(cur.cls, r)) && !((cur.forbidden >> r) & 1);
        };
        int chosen = -1;
        // Hint.
        ValueId hintFrom = kNoValue;
        const Inst& ci = f.insts[cur.v];
        if (ci.op == Op::Phi) {
            for (uint32_t k = 0; k < ci.a && hintFrom == kNoValue; ++k) {
                const int32_t ai = intervalOf[f.phiArgs[ci.imm + k]];
                if (ai >= 0 && intervals[ai].hasReg && intervals[ai].cls == cur.cls) hintFrom = intervals[ai].v;
            }
        } else if (phiOfArg[cur.v] != kNoValue) {
            const int32_t pi = intervalOf[phiOfArg[cur.v]];
            if (pi >= 0 && intervals[pi].hasReg && intervals[pi].cls == cur.cls) hintFrom = intervals[pi].v;
        }
        if (hintFrom != kNoValue) {
            const uint8_t r = intervals[intervalOf[hintFrom]].reg;
            if (owner[c][r] == -1 && acceptable(r)) chosen = r;
        }
        // A tied operand (TargetRegs::tiedOps) that dies here: take its register, unless the hint found a free one
        // (a phi's register, which on a loop's back edge is usually the tied operand's own anyway).
        if (chosen < 0 && target.IsTied(ci.op) && ci.a < nv && intervalOf[ci.a] >= 0) {
            Interval& a = intervals[intervalOf[ci.a]];
            if (a.hasReg && a.cls == cur.cls && a.end == cur.start && owner[c][a.reg] == intervalOf[ci.a] &&
                acceptable(a.reg)) {
                owner[c][a.reg] = -1;  // expires now rather than at the next interval
                active.erase(std::find(active.begin(), active.end(), intervalOf[ci.a]));
                chosen = a.reg;
            }
        }
        if (chosen < 0 && ci.op == Op::Phi) {  // another argument's register that is free
            for (uint32_t k = 0; k < ci.a && chosen < 0; ++k) {
                const int32_t ai = intervalOf[f.phiArgs[ci.imm + k]];
                if (ai < 0 || !intervals[ai].hasReg || intervals[ai].cls != cur.cls) continue;
                const uint8_t r = intervals[ai].reg;
                if (owner[c][r] == -1 && acceptable(r)) chosen = r;
            }
        }
        if (chosen < 0) {
            const int16_t r = groupReg[find(cur.v)];
            if (r >= 0 && owner[c][r] == -1 && acceptable(static_cast<uint8_t>(r))) chosen = r;
        }
        if (chosen < 0)
            for (uint8_t r : regsOf(cur.cls))
                if (r < 64 && owner[c][r] == -1 && acceptable(r)) {
                    chosen = r;
                    break;
                }
        if (chosen >= 0) {
            groupReg[find(cur.v)] = static_cast<int16_t>(chosen);
            cur.hasReg = true;
            cur.reg = static_cast<uint8_t>(chosen);
            owner[c][chosen] = static_cast<int32_t>(ii);
            active.push_back(static_cast<int32_t>(ii));
            continue;
        }
        // No register free: evict the cheapest of the active intervals and this one. A State-resident load costs
        // nothing to evict (no store; its uses read State); otherwise the one ending last (Poletto & Sarkar).
        // (Values only ever StoreReg'd are not treated as free too: homing one stores at its definition, which may
        // sit in a loop whose StoreReg is outside it; measured 11-15% slower on tan / atan2 / mtSinCosf.)
        auto cheaper = [&](const Interval& a, const Interval& b) {
            if (a.inState != b.inState) return a.inState;
            return a.end > b.end;
        };
        int victim = -1;
        for (int32_t ai : active) {
            const Interval& a = intervals[ai];
            if (a.cls != cur.cls || !acceptable(a.reg)) continue;
            if (victim < 0 || cheaper(a, intervals[victim])) victim = ai;
        }
        if (victim >= 0 && cheaper(intervals[victim], cur)) {
            Interval& v = intervals[victim];
            cur.hasReg = true;
            cur.reg = v.reg;
            owner[c][v.reg] = static_cast<int32_t>(ii);
            v.hasReg = false;
            evict(v);
            std::replace(active.begin(), active.end(), victim, static_cast<int32_t>(ii));
        } else {
            evict(cur);
        }
    }

    // Spill slots: a second linear scan over the spilled intervals; 8- and 16-byte slots come from separate pools
    // so that a slot never partially overlaps another (edge moves compare slots by offset).
    std::vector<size_t> spilled;
    for (size_t i = 0; i < intervals.size(); ++i)
        if (intervals[i].spilled) spilled.push_back(i);
    std::vector<uint32_t> free8, free16;
    std::vector<std::pair<uint32_t, uint32_t>> activeSlots;  // (end, slot | size bit)
    uint32_t top = 0;
    for (size_t si : spilled) {
        Interval& iv = intervals[si];
        for (size_t j = 0; j < activeSlots.size();) {
            if (activeSlots[j].first < iv.start) {
                const uint32_t s = activeSlots[j].second;
                (s & 1 ? free16 : free8).push_back(s & ~1u);
                activeSlots[j] = activeSlots.back();
                activeSlots.pop_back();
            } else {
                ++j;
            }
        }
        const bool wide = f.insts[iv.v].type == Type::V128;
        uint32_t slot;
        auto& pool = wide ? free16 : free8;
        if (!pool.empty()) {
            slot = pool.back();
            pool.pop_back();
        } else {
            if (wide) top = (top + 15) & ~15u;
            slot = top;
            top += wide ? 16 : 8;
        }
        activeSlots.emplace_back(iv.end, slot | (wide ? 1u : 0u));
        out.loc[iv.v] = Location{LocKind::Spill, 0, slot};
    }
    out.spillBytesUsed = top;
    if (top > target.spillBytes)
        return fail.Fail("spill area too small: %u bytes needed, %u available", top, target.spillBytes);

    for (const Interval& iv : intervals) {
        if (iv.hasReg) {
            out.loc[iv.v] = Location{iv.cls == RegClass::Int ? LocKind::Int : LocKind::Vec, iv.reg, 0};
            (iv.cls == RegClass::Int ? out.used.intRegs : out.used.vecRegs) |= uint64_t{1} << iv.reg;
        } else if (iv.stateLoc) {
            out.loc[iv.v] = Location{LocKind::StateRemat, 0, iv.home};
        } else if (!iv.spilled) {
            out.loc[iv.v] = Location{LocKind::Remat, 0, 0};
        }
    }

    // Registers live across each instruction: an interval covers the instructions strictly inside (start, end).
    // A register's holders never overlap, so toggling its bit where each holder's span begins and ends and then
    // taking prefix XORs over the instructions gives every mask in one pass.
    {
        const size_t n = linear.size();
        std::vector<uint32_t> firstAt(p / 2 + 2, static_cast<uint32_t>(n));  // first instruction at position >= 2i
        for (size_t i = n; i-- > 0;) firstAt[pos[linear[i]] / 2] = static_cast<uint32_t>(i);
        for (size_t i = firstAt.size() - 1; i-- > 0;) firstAt[i] = std::min(firstAt[i], firstAt[i + 1]);
        std::vector<RegMask> toggle(n + 1);
        for (const Interval& iv : intervals) {
            if (!iv.hasReg) continue;
            const uint64_t bit = uint64_t{1} << iv.reg;
            const uint32_t from = firstAt[iv.start / 2 + 1];                 // first position > start
            const uint32_t to = firstAt[std::min<size_t>((iv.end + 1) / 2, firstAt.size() - 1)];  // first >= end
            if (from >= to) continue;
            uint64_t RegMask::*m = iv.cls == RegClass::Int ? &RegMask::intRegs : &RegMask::vecRegs;
            toggle[from].*m ^= bit;
            toggle[to].*m ^= bit;
        }
        RegMask cur;
        for (size_t i = 0; i < n; ++i) {
            cur.intRegs ^= toggle[i].intRegs;
            cur.vecRegs ^= toggle[i].vecRegs;
            out.liveAcross[linear[i]] = cur;
        }
    }

    // Edge moves for phis.
    for (BlockId b : out.order) {
        BlockId succ[2];
        const uint32_t ns = Successors(f, b, succ);
        for (uint32_t si = 0; si < ns; ++si) {
            const Block& s = f.blocks[succ[si]];
            // The pred index of this edge: the si-th occurrence ordering does not matter for a duplicate pred (both
            // arms carry the same values), so the first match is used.
            const uint32_t k = PredIndex(f, succ[si], b);
            std::vector<Move> pending;
            RegMask edgeLive;
            auto markLoc = [&](const Location& l) {
                if (l.kind == LocKind::Int) edgeLive.intRegs |= uint64_t{1} << l.reg;
                else if (l.kind == LocKind::Vec) edgeLive.vecRegs |= uint64_t{1} << l.reg;
            };
            for (ValueId v : s.insts) {
                const Inst& phi = f.insts[v];
                if (phi.op != Op::Phi) break;
                const Location to = out.loc[v];
                if (to.kind == LocKind::None) continue;
                const ValueId arg = f.phiArgs[phi.imm + k];
                const Location from = out.loc[arg];
                markLoc(to);
                markLoc(from);
                if (from == to) continue;
                pending.push_back(Move{from, to, phi.type, arg});
            }
            if (pending.empty()) continue;
            live.ForEachIn(succ[si], [&](uint32_t v) { markLoc(out.loc[v]); });
            EdgeMoves e;
            e.from = b;
            e.succ = si;
            e.to = succ[si];
            e.first = static_cast<uint32_t>(out.moves.size());
            e.live = edgeLive;
            Sequentialize(std::move(pending), out.moves);
            e.count = static_cast<uint32_t>(out.moves.size()) - e.first;
            out.edges.push_back(e);
        }
    }
    return true;
}

// --- checker

namespace {

constexpr ValueId kUnknown = ~0u;
constexpr ValueId kTop = ~1u;

// [0,64) int regs, [64,128) vec regs, 128, 129 scratch int/vec, then State's register fields (one per ir::Reg: the
// value the field holds), then one "dirty" cell per register field, then 8-byte spill slots.
//
// Dirty cells: kClean when the field holds what the program itself would have put there (its own LoadReg / StoreReg /
// barrier history), kUnknown (dirty) after the allocation wrote a value homed there (LocKind::StateRemat). The meet
// (equal, else kUnknown) makes dirty win. Everything that reads State's fields as the program means them (a LoadReg
// whose value is used, a barrier, an instruction leaving the region) requires its fields clean; a StoreReg makes its
// field clean again. So the program observes exactly the State values it would without homes.
constexpr uint32_t kStateCell = 130;
constexpr uint32_t kDirtyCell = kStateCell + kRegCount;
constexpr uint32_t kSlotCell = kDirtyCell + kRegCount;
constexpr ValueId kClean = 0;
struct SymState {
    std::vector<ValueId> cells;
};

struct Sim {
    const Function& f;
    const TargetRegs& target;
    const Allocation& a;
    Failer fail;
    uint32_t slots;
    bool checking = false;
    bool ok = true;

    bool Fail(const char* fmt, ...) __attribute__((format(printf, 2, 3))) {
        if (!checking) return false;
        if (ok && fail.error) {
            char buf[512];
            va_list ap;
            va_start(ap, fmt);
            std::vsnprintf(buf, sizeof buf, fmt, ap);
            va_end(ap);
            *fail.error = buf;
        }
        ok = false;
        return false;
    }

    uint32_t Cell(const Location& l, Type t, int half = 0) const {
        switch (l.kind) {
            case LocKind::Int: return l.reg;
            case LocKind::Vec: return 64u + l.reg;
            case LocKind::Scratch: return ClassOf(t) == RegClass::Int ? 128u : 129u;
            case LocKind::Spill: return kSlotCell + l.slot / 8 + static_cast<uint32_t>(half);
            case LocKind::StateRemat: return l.slot < kRegCount ? kStateCell + l.slot : ~0u;
            default: return ~0u;
        }
    }
    bool Holds(const SymState& s, const Location& l, ValueId v) const {
        const Type t = f.insts[v].type;
        if (l.kind == LocKind::Remat) return IsConstOp(f.insts[v].op);
        const uint32_t c = Cell(l, t);
        if (c >= s.cells.size()) return false;
        if (s.cells[c] != v) return false;
        if (l.kind == LocKind::Spill && t == Type::V128) return c + 1 < s.cells.size() && s.cells[c + 1] == v;
        return true;
    }
    void Write(SymState& s, const Location& l, Type t, ValueId v) const {
        const uint32_t c = Cell(l, t);
        if (c >= s.cells.size()) return;
        s.cells[c] = v;
        if (l.kind == LocKind::StateRemat) s.cells[kDirtyCell + l.slot] = kUnknown;
        if (l.kind == LocKind::Spill && t == Type::V128 && c + 1 < s.cells.size()) s.cells[c + 1] = v;
    }
    ValueId Read(const SymState& s, const Location& l, Type t) const {
        const uint32_t c = Cell(l, t);
        return c < s.cells.size() ? s.cells[c] : kUnknown;
    }

    bool Emitted(ValueId v) const {
        const Inst& inst = f.insts[v];
        if (HasEffect(inst)) return true;
        const LocKind k = a.loc[v].kind;
        return k == LocKind::Int || k == LocKind::Vec || k == LocKind::Spill ||
               (k == LocKind::StateRemat && inst.op != Op::LoadReg);
    }
    // Whether instruction v writes its result to a location (a LoadReg homed in its own field writes nothing).
    bool WritesResult(ValueId v) const {
        const LocKind k = a.loc[v].kind;
        return k == LocKind::Int || k == LocKind::Vec || k == LocKind::Spill ||
               (k == LocKind::StateRemat && f.insts[v].op != Op::LoadReg);
    }
    void RequireClean(const SymState& s, ValueId v, uint32_t r) {
        if (s.cells[kDirtyCell + r] != kClean)
            Fail("v%u (%s): reads State's %s while it holds a value homed there", v, OpName(f.insts[v].op),
                 RegName(static_cast<Reg>(r)));
    }

    void CheckOperand(const SymState& s, ValueId user, ValueId u) {
        const Location& l = a.loc[u];
        if (l.kind == LocKind::None || l.kind == LocKind::Scratch)
            Fail("v%u (%s): operand v%u has no location", user, OpName(f.insts[user].op), u);
        else if (!Holds(s, l, u))
            Fail("v%u (%s): operand v%u is not in its location", user, OpName(f.insts[user].op), u);
    }

    // State's register fields: what LoadReg reads and StoreReg writes; barriers may change any of them. Applies to
    // every instruction, emitted or not (a LoadReg without code still names what State holds).
    // Program reads of State (dirty cells): checked before the instruction's effects.
    void StateEffect(SymState& s, ValueId v) {
        const Inst& inst = f.insts[v];
        if (inst.op == Op::LoadReg && inst.imm < kRegCount) {
            // A LoadReg nobody uses reads nothing; one with a location (code, or a StateRemat value read at its
            // uses) must see the program's own value.
            if (a.loc[v].kind != LocKind::None) RequireClean(s, v, static_cast<uint32_t>(inst.imm));
            else if (s.cells[kDirtyCell + inst.imm] != kClean) return;
        }
        if (inst.flags & kFlagBarrier || GetOpInfo(inst.op).flags & kOpLeavesRegion)
            for (uint32_t r = 0; r < kRegCount; ++r) RequireClean(s, v, r);
        if (inst.flags & kFlagBarrier) {
            for (uint32_t r = 0; r < kRegCount; ++r) s.cells[kStateCell + r] = kUnknown;
        } else if (inst.op == Op::LoadReg && inst.imm < kRegCount) {
            s.cells[kStateCell + inst.imm] = v;
        } else if (inst.op == Op::StoreReg && inst.imm < kRegCount) {
            ValueId& c = s.cells[kStateCell + inst.imm];
            if (c != inst.a) c = RegStateSize(static_cast<Reg>(inst.imm)) == 1 ? kUnknown : inst.a;
            s.cells[kDirtyCell + inst.imm] = kClean;
        }
    }

    // Runs block b's instructions on s (phis already applied).
    void RunBlock(BlockId b, SymState& s) {
        for (ValueId v : f.blocks[b].insts) {
            const Inst& inst = f.insts[v];
            if (inst.op == Op::Phi) continue;
            if (!Emitted(v)) {
                StateEffect(s, v);
                continue;
            }
            ValueId ops[3];
            const uint32_t n = EffectiveOperands(f, v, ops);
            for (uint32_t i = 0; i < n; ++i) CheckOperand(s, v, ops[i]);
            if (target.IsCall(inst.op)) {
                for (uint32_t r = 0; r < 64; ++r) {
                    if ((target.intCallerSaved >> r) & 1) s.cells[r] = kUnknown;
                    if ((target.vecCallerSaved >> r) & 1) s.cells[64 + r] = kUnknown;
                }
            }
            const uint64_t ci = target.clobberInt[static_cast<size_t>(inst.op)];
            const uint64_t cv = target.clobberVec[static_cast<size_t>(inst.op)];
            if (ci || cv) {
                for (uint32_t i = 0; i < n; ++i) {
                    const Location& ol = a.loc[ops[i]];
                    if (ol.kind == LocKind::Int && ((ci >> ol.reg) & 1))
                        Fail("v%u (%s): operand v%u in clobbered int reg %u", v, OpName(inst.op), ops[i], ol.reg);
                    if (ol.kind == LocKind::Vec && ((cv >> ol.reg) & 1))
                        Fail("v%u (%s): operand v%u in clobbered vec reg %u", v, OpName(inst.op), ops[i], ol.reg);
                }
                for (uint64_t m = ci; m; m &= m - 1) s.cells[std::countr_zero(m)] = kUnknown;
                for (uint64_t m = cv; m; m &= m - 1) s.cells[64 + std::countr_zero(m)] = kUnknown;
            }
            StateEffect(s, v);
            const Location& l = a.loc[v];
            if (WritesResult(v)) {
                if (l.kind == LocKind::Int && ((ci >> l.reg) & 1))
                    Fail("v%u (%s): result in clobbered int reg %u", v, OpName(inst.op), l.reg);
                if (l.kind == LocKind::Vec && ((cv >> l.reg) & 1))
                    Fail("v%u (%s): result in clobbered vec reg %u", v, OpName(inst.op), l.reg);
                for (uint32_t i = 0; i < n; ++i)
                    if ((l.kind == LocKind::Int || l.kind == LocKind::Vec) && a.loc[ops[i]] == l &&
                        !(target.IsTied(inst.op) && ops[i] == inst.a))
                        Fail("v%u (%s): result shares a register with operand v%u", v, OpName(inst.op), ops[i]);
                Write(s, l, inst.type, v);
            } else if (l.kind == LocKind::Remat && !IsConstOp(inst.op)) {
                Fail("v%u (%s): Remat location for a non-constant", v, OpName(inst.op));
            }
        }
    }

    // State on entry to succ via edge (b, si) from b's exit state.
    SymState Edge(BlockId b, uint32_t si, BlockId succ, const SymState& exit) {
        SymState s = exit;
        if (const EdgeMoves* e = a.FindEdge(b, si)) {
            for (uint32_t i = 0; i < e->count; ++i) {
                const Move& m = a.moves[e->first + i];
                ValueId v;
                if (m.to.kind == LocKind::Remat)
                    Fail("edge block%u->block%u: move into a rematerialized location", b, succ);
                if (m.from.kind == LocKind::Remat) {
                    v = m.value;
                    if (!IsConstOp(f.insts[v].op)) Fail("edge block%u->block%u: Remat move of non-constant v%u", b, succ, v);
                } else if (m.from.kind == LocKind::StateRemat) {
                    v = m.value;
                    if (!Holds(s, m.from, v))
                        Fail("edge block%u->block%u: State no longer holds v%u for its move", b, succ, v);
                } else {
                    v = Read(s, m.from, m.type);
                    if (v != m.value) Fail("edge block%u->block%u: move source does not hold v%u", b, succ, m.value);
                }
                Write(s, m.to, m.type, v);
            }
        }
        const uint32_t k = PredIndex(f, succ, b);
        std::vector<std::pair<ValueId, Location>> phis;
        for (ValueId v : f.blocks[succ].insts) {
            const Inst& phi = f.insts[v];
            if (phi.op != Op::Phi) break;
            const Location& l = a.loc[v];
            if (l.kind == LocKind::None) continue;
            const ValueId arg = f.phiArgs[phi.imm + k];
            if (l.kind == LocKind::Remat)
                Fail("phi v%u has a rematerialized location", v);
            else if (!Holds(s, l, arg))
                Fail("edge block%u->block%u: phi v%u's location does not hold its argument v%u", b, succ, v, arg);
            phis.emplace_back(v, l);
        }
        // Renaming the argument to the phi changes no memory: keep the dirty cells as the moves left them.
        for (const auto& [v, l] : phis) {
            if (l.kind == LocKind::StateRemat) s.cells[kStateCell + l.slot] = v;
            else Write(s, l, f.insts[v].type, v);
        }
        return s;
    }
};

}  // namespace

bool CheckAllocation(const Function& f, const TargetRegs& target, const Allocation& a, std::string* error) {
    Failer fail{error};
    const uint32_t nv = static_cast<uint32_t>(f.insts.size());
    if (a.loc.size() != nv) return fail.Fail("allocation is for another function (%zu locations)", a.loc.size());
    // Location sanity.
    for (ValueId v = 0; v < nv; ++v) {
        const Location& l = a.loc[v];
        const Type t = f.insts[v].type;
        if (l.kind == LocKind::Int || l.kind == LocKind::Vec) {
            if (t == Type::None) return fail.Fail("v%u has no result but a register", v);
            const bool wantInt = ClassOf(t) == RegClass::Int;
            if ((l.kind == LocKind::Int) != wantInt) return fail.Fail("v%u: register of the wrong class", v);
            const auto& regs = wantInt ? target.intRegs : target.vecRegs;
            if (std::find(regs.begin(), regs.end(), l.reg) == regs.end())
                return fail.Fail("v%u: register %u is not allocatable", v, l.reg);
        } else if (l.kind == LocKind::Spill) {
            const uint32_t size = t == Type::V128 ? 16 : 8;
            if (l.slot % size != 0 || l.slot + size > a.spillBytesUsed || a.spillBytesUsed > target.spillBytes)
                return fail.Fail("v%u: bad spill slot %u", v, l.slot);
        } else if (l.kind == LocKind::Remat) {
            if (!IsConstOp(f.insts[v].op)) return fail.Fail("v%u: Remat for a non-constant", v);
        } else if (l.kind == LocKind::StateRemat) {
            const Inst& inst = f.insts[v];
            if (inst.op == Op::LoadReg ? (inst.imm != l.slot || !HomeFits(l.slot, t)) : !WritableHome(l.slot, t))
                return fail.Fail("v%u: StateRemat in a field that cannot hold it (or a LoadReg of another register)", v);
        } else if (l.kind == LocKind::Scratch) {
            return fail.Fail("v%u: Scratch is not a value location", v);
        }
    }
    for (const EdgeMoves& e : a.edges) {
        BlockId succ[2];
        const uint32_t ns = Successors(f, e.from, succ);
        if (e.succ >= ns || succ[e.succ] != e.to) return fail.Fail("edge moves on a non-edge block%u->block%u", e.from, e.to);
        const Op t = f.insts[f.blocks[e.from].insts.back()].op;
        if (t == Op::Call || t == Op::CallIndirect) return fail.Fail("edge moves on a call edge from block%u", e.from);
    }

    Sim sim{f, target, a, fail, a.spillBytesUsed / 8 + 2};
    const uint32_t cells = kSlotCell + sim.slots;
    const uint32_t nb = static_cast<uint32_t>(f.blocks.size());
    std::vector<SymState> in(nb);
    std::vector<uint8_t> visited(nb, 0), queued(nb, 0);
    for (auto& s : in) s.cells.assign(cells, kTop);
    // Region entry and call continuations: State is the program's own (the call checked it clean on the way out).
    auto entryState = [&](SymState& s) {
        s.cells.assign(cells, kUnknown);
        std::fill(s.cells.begin() + kDirtyCell, s.cells.begin() + kDirtyCell + kRegCount, kClean);
    };
    entryState(in[0]);
    for (BlockId b = 0; b < nb; ++b)
        if (f.blocks[b].barrierEntry) entryState(in[b]);
    std::vector<BlockId> work{0};
    queued[0] = 1;
    // Fixed point without checks (the meet only loses information, so checks run once on the final states).
    while (!work.empty()) {
        const BlockId b = work.back();
        work.pop_back();
        queued[b] = 0;
        visited[b] = 1;
        SymState s = in[b];
        sim.RunBlock(b, s);
        BlockId succ[2];
        const uint32_t ns = Successors(f, b, succ);
        for (uint32_t si = 0; si < ns; ++si) {
            const BlockId t = succ[si];
            if (f.blocks[t].barrierEntry) {
                if (!visited[t] && !queued[t]) {
                    work.push_back(t);
                    queued[t] = 1;
                }
                continue;  // nothing survives a call: its entry state stays unknown
            }
            const SymState e = sim.Edge(b, si, t, s);
            bool changed = false;
            for (uint32_t c = 0; c < cells; ++c) {
                const ValueId old = in[t].cells[c];
                const ValueId nw = old == kTop ? e.cells[c] : (old == e.cells[c] ? old : kUnknown);
                if (nw != old) {
                    in[t].cells[c] = nw;
                    changed = true;
                }
            }
            if ((changed || !visited[t]) && !queued[t]) {
                work.push_back(t);
                queued[t] = 1;
            }
        }
    }
    sim.checking = true;
    for (BlockId b : a.order) {
        SymState s = in[b];
        sim.RunBlock(b, s);
        BlockId succ[2];
        const uint32_t ns = Successors(f, b, succ);
        for (uint32_t si = 0; si < ns; ++si)
            if (!f.blocks[succ[si]].barrierEntry) sim.Edge(b, si, succ[si], s);
        if (!sim.ok) return false;
    }
    return sim.ok;
}

}  // namespace poyo::ir
