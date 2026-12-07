// SimplifyLanes (passes.h): lane algebra and dominator-scoped CSE of the bit-move ops that connect FPRs (V128 pairs)
// with the F64 values the scalar FP ops consume.
//
// Why: the frontend reads a double operand as Ps0(F(r)) and writes a double result as InsertPs0(F(rd), x) (ps1 kept),
// a single result as Dup(x). In a chain like fdlibm's polynomial (fmul / fadd on the previous result) every link was
// "extract the low lane of the pair just built, compute, insert into a copy of the old pair": on x86-64 a movapd per
// Ps0 and a movapd + movsd per InsertPs0 around every arithmetic instruction. With these identities the chain is plain
// F64 values and one InsertPs0 remains where the pair is really needed (a StoreReg, a phi, a paired op).
//
// Every rewrite is a bit-for-bit identity of the ops' definitions (ir_interp.cpp: Ps0 = lo, Ps1 = hi, InsertPs0 =
// {b.lo, a.hi}, Dup = {a, a}, MakePair = {a, b}; BitsToF64 / F64ToBits reinterpret), so no rounding mode, NaN or FTZ
// question arises. FP arithmetic is never CSEd: it reads the MXCSR, which an mtfsf between two copies may change.
#include "ir/analysis.h"
#include "ir/passes.h"

namespace poyo::ir {
namespace {

bool IsLaneOp(Op op) {
    return op == Op::Ps0 || op == Op::Ps1 || op == Op::InsertPs0 || op == Op::Dup || op == Op::MakePair ||
           op == Op::BitsToF64 || op == Op::F64ToBits;
}

struct Key {
    Op op = Op::Count;
    ValueId a = kNoValue, b = kNoValue;
    bool operator==(const Key& o) const { return op == o.op && a == o.a && b == o.b; }
};

inline uint32_t HashKey(const Key& k) noexcept {
    uint64_t h = (static_cast<uint64_t>(k.op) * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(k.a) << 20) ^ k.b;
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    return static_cast<uint32_t>(h ^ (h >> 33));
}

// Flat open-addressed table mapping Key -> head of intrusive ValueId chain (zero per-entry heap allocations).
struct LaneCseTable {
    struct Slot {
        Key key;
        ValueId head = kNoValue;
    };
    std::vector<Slot> slots;
    std::vector<ValueId> next;
    uint32_t mask = 0;
    uint32_t count = 0;

    void Init(uint32_t nv, uint32_t expected) {
        uint32_t cap = 32;
        while (cap < expected * 2u) cap <<= 1;
        slots.assign(cap, Slot{});
        next.assign(nv, kNoValue);
        mask = cap - 1;
        count = 0;
    }

    void Grow() {
        std::vector<Slot> old = std::move(slots);
        const uint32_t cap = static_cast<uint32_t>(old.size()) * 2u;
        slots.assign(cap, Slot{});
        mask = cap - 1;
        for (const Slot& s : old) {
            if (s.head == kNoValue) continue;
            for (uint32_t i = HashKey(s.key) & mask;; i = (i + 1) & mask) {
                if (slots[i].head == kNoValue) {
                    slots[i] = s;
                    break;
                }
            }
        }
    }

    Slot& FindOrInsert(const Key& k) {
        if ((count + 1) * 2u > slots.size()) Grow();
        for (uint32_t i = HashKey(k) & mask;; i = (i + 1) & mask) {
            if (slots[i].head == kNoValue) {
                slots[i].key = k;
                ++count;
                return slots[i];
            }
            if (slots[i].key == k) return slots[i];
        }
    }
};

// Calls fn(ValueId&) on every value-operand field of a non-Phi instruction (passes.cpp RewriteOperands' rule).
template <typename Fn>
void ForEachValueField(Inst& in, Fn&& fn) {
    ValueId* fields[3] = {&in.a, &in.b, &in.c};
    if (in.op == Op::CallHelper) {
        for (ValueId* p : fields)
            if (*p != kNoValue) fn(*p);
        return;
    }
    const OpInfo& info = GetOpInfo(in.op);
    for (uint32_t i = 0; i < info.numOperands; ++i)
        if (info.operands[i] != OperandKind::Block && *fields[i] != kNoValue) fn(*fields[i]);
}

}  // namespace

bool SimplifyLanes(Function& f) {
    uint32_t laneCount = 0;
    for (const Block& b : f.blocks)
        for (ValueId v : b.insts)
            if (IsLaneOp(f.insts[v].op)) ++laneCount;
    if (laneCount == 0) return false;

    const uint32_t nv = static_cast<uint32_t>(f.insts.size());
    std::vector<ValueId> repl(nv, kNoValue);
    bool anyRepl = false;
    auto get = [&](ValueId v) {
        if (!anyRepl) return v;
        while (v != kNoValue && v < repl.size() && repl[v] != kNoValue) v = repl[v];
        return v;
    };
    const bool singleBlock = f.blocks.size() == 1;
    std::vector<BlockId> rpo;
    Dominators dom;
    std::vector<BlockId> blockOf;
    if (!singleBlock) {
        rpo = ReversePostOrder(f);
        dom = ComputeDominators(f);
        blockOf.assign(nv, kNoBlock);
    }
    const BlockId zero = 0;
    const BlockId* blkData = singleBlock ? &zero : rpo.data();
    const size_t blkCount = singleBlock ? 1 : rpo.size();
    LaneCseTable seen;
    seen.Init(nv, laneCount);
    bool changed = false;

    for (size_t bi = 0; bi < blkCount; ++bi) {
        const BlockId bl = blkData[bi];
        for (ValueId v : f.blocks[bl].insts) {
            Inst& in = f.insts[v];
            if (!singleBlock) blockOf[v] = bl;
            if (in.op == Op::Phi) continue;
            // Operands through the replacements made so far (defs dominate uses, and RPO visits defs first).
            if (anyRepl) ForEachValueField(in, [&](ValueId& p) { p = get(p); });
            if (!IsLaneOp(in.op)) continue;
            auto replace = [&](ValueId with) {
                repl[v] = with;
                anyRepl = true;
                changed = true;
            };
            auto def = [&](ValueId x) -> const Inst& { return f.insts[x]; };

            bool done = false;
            for (int guard = 0; guard < 8 && !done; ++guard) {
                bool again = false;
                switch (in.op) {
                    case Op::Ps0: {
                        const Inst& x = def(in.a);
                        if (x.op == Op::InsertPs0) replace(x.b), done = true;
                        else if (x.op == Op::Dup || x.op == Op::MakePair) replace(x.a), done = true;
                        break;
                    }
                    case Op::Ps1: {
                        const Inst& x = def(in.a);
                        if (x.op == Op::Dup) replace(x.a), done = true;
                        else if (x.op == Op::MakePair) replace(x.b), done = true;
                        else if (x.op == Op::InsertPs0) in.a = x.a, again = changed = true;
                        break;
                    }
                    case Op::InsertPs0: {
                        const Inst& x = def(in.a);
                        const Inst& r = def(in.b);
                        if (r.op == Op::Ps0 && r.a == in.a) {
                            replace(in.a), done = true;
                        } else if (x.op == Op::InsertPs0) {
                            in.a = x.a, again = changed = true;
                        } else if (x.op == Op::Dup || x.op == Op::MakePair) {
                            // {r, hi(x)}: hi of Dup(y) is y, of MakePair(y, z) is z.
                            const ValueId hi = x.op == Op::Dup ? x.a : x.b;
                            in.op = Op::MakePair;
                            in.a = in.b;
                            in.b = hi;
                            again = changed = true;
                        }
                        break;
                    }
                    case Op::MakePair: {
                        const Inst& lo = def(in.a);
                        const Inst& hi = def(in.b);
                        if (lo.op == Op::Ps0 && hi.op == Op::Ps1 && lo.a == hi.a) {
                            replace(lo.a), done = true;
                        } else if (in.a == in.b) {
                            in.op = Op::Dup;
                            in.b = kNoValue;
                            again = changed = true;
                        }
                        break;
                    }
                    case Op::BitsToF64:
                        if (def(in.a).op == Op::F64ToBits) replace(def(in.a).a), done = true;
                        break;
                    case Op::F64ToBits:
                        if (def(in.a).op == Op::BitsToF64) replace(def(in.a).a), done = true;
                        break;
                    default: break;
                }
                if (!again) break;
            }
            if (repl[v] != kNoValue) continue;

            // CSE: an identical lane op whose block dominates this one (an earlier one in this block included).
            LaneCseTable::Slot& slot = seen.FindOrInsert(Key{in.op, in.a, in.b});
            ValueId found = kNoValue;
            if (singleBlock) {
                found = slot.head;
            } else {
                for (ValueId w = slot.head; w != kNoValue; w = seen.next[w]) {
                    if (dom.Dominates(blockOf[w], bl)) {
                        found = w;
                        break;
                    }
                }
            }
            if (found != kNoValue) {
                replace(found);
            } else {
                seen.next[v] = slot.head;
                slot.head = v;
            }
        }
    }
    if (!changed) return false;
    for (Block& block : f.blocks) {
        std::erase_if(block.insts, [&](ValueId v) { return repl[v] != kNoValue; });
        for (ValueId v : block.insts)
            if (f.insts[v].op != Op::Phi) ForEachValueField(f.insts[v], [&](ValueId& p) { p = get(p); });
    }
    for (ValueId& arg : f.phiArgs) arg = get(arg);
    return true;
}

}  // namespace poyo::ir

namespace poyo::ir {

std::vector<uint8_t> SingleLanes(const Function& f) {
    constexpr uint8_t kHi = 2, kBoth = 3;
    std::vector<uint8_t> s(f.insts.size(), 0);
    const std::vector<BlockId> rpo = ReversePostOrder(f);
    // Optimistic for phis (loops), then iterated down to the fixed point; every other rule is monotone.
    for (BlockId b : rpo)
        for (ValueId v : f.blocks[b].insts)
            if (f.insts[v].op == Op::Phi) s[v] = kBoth;
    auto lane = [&](ValueId x, bool hi) -> uint8_t { return (s[x] >> (hi ? 1 : 0)) & 1; };
    for (bool changed = true; changed;) {
        changed = false;
        for (BlockId b : rpo) {
            for (ValueId v : f.blocks[b].insts) {
                const Inst& in = f.insts[v];
                uint8_t r = 0;
                switch (in.op) {
                    case Op::ConstF64: r = (in.imm & 0x1FFFFFFFull) == 0 ? kBoth : 0; break;
                    case Op::SingleToDouble: case Op::PsqLoad: case Op::PsqLoadK:
                    case Op::PsqUnpackF64: case Op::PsqUnpackF32:
                    case Op::FAddS: case Op::FSubS: case Op::FMulS: case Op::FDivS: case Op::FMaddS:
                    case Op::FMsubS: case Op::FNmaddS: case Op::FNmsubS: case Op::FRsp:
                    case Op::PsAdd: case Op::PsSub: case Op::PsMul: case Op::PsDiv: case Op::PsMadd:
                    case Op::PsMsub: case Op::PsNmadd: case Op::PsNmsub: case Op::PsMadds0: case Op::PsMadds1:
                    case Op::PsMuls0: case Op::PsMuls1: case Op::PsSum0: case Op::PsSum1: case Op::PsRes:
                    case Op::PsRsqrte:
                        r = kBoth;
                        break;
                    case Op::FNeg: case Op::FAbs: case Op::FNabs: case Op::PsNeg: case Op::PsAbs: case Op::PsNabs:
                        r = s[in.a];
                        break;
                    case Op::FRes:
                        // Every non-NaN output of isa::FRes is an exact single; NaNs return Quiet(a), preserving low 29 bits.
                        r = lane(in.a, false);
                        break;
                    case Op::FSel: case Op::PsSel: case Op::Select: r = s[in.b] & s[in.c]; break;  // bits copied
                    case Op::Ps0: r = lane(in.a, false); break;
                    case Op::Ps1: r = lane(in.a, true); break;
                    case Op::InsertPs0: r = static_cast<uint8_t>(lane(in.b, false) | (s[in.a] & kHi)); break;
                    case Op::Dup: r = lane(in.a, false) ? kBoth : 0; break;
                    case Op::MakePair: r = static_cast<uint8_t>(lane(in.a, false) | (lane(in.b, false) << 1)); break;
                    case Op::PsMerge00: r = static_cast<uint8_t>(lane(in.a, false) | (lane(in.b, false) << 1)); break;
                    case Op::PsMerge01: r = static_cast<uint8_t>(lane(in.a, false) | (lane(in.b, true) << 1)); break;
                    case Op::PsMerge10: r = static_cast<uint8_t>(lane(in.a, true) | (lane(in.b, false) << 1)); break;
                    case Op::PsMerge11: r = static_cast<uint8_t>(lane(in.a, true) | (lane(in.b, true) << 1)); break;
                    case Op::Phi: {
                        r = kBoth;
                        for (uint32_t i = 0; i < in.a; ++i) r &= s[f.phiArgs[in.imm + i]];
                        break;
                    }
                    default: break;
                }
                if (r != s[v]) {
                    s[v] = r;
                    changed = true;
                }
            }
        }
    }
    return s;
}

}  // namespace poyo::ir
