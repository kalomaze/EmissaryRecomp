// SPDX-License-Identifier: GPL-2.0-or-later
// Poyo frontend: region discovery and the region-level lowering (control flow, block structure, sealing). The
// per-instruction lowering is in lower.cpp.
//
// Two phases:
//   1. Discovery decodes straight-line runs from a FIFO of leader pcs (the entry first). A run goes on through
//      ordinary instructions, conditional branches (whose targets are queued as leaders) and calls (their
//      continuation pc + 4 becomes a leader), and stops at an unconditional transfer, a terminator, a pc already
//      decoded (always a leader: a run only ever reaches decoded code at another run's start) or the instruction cap.
//      Leaders are capped at maxBlocks: an edge to a pc that did not become a decoded leader is an Exit. Everything
//      depends only on entryPc, the words and the options, so the content hash covers the region's meaning.
//   2. Lowering visits the decoded leaders in address order. Each leader is one Builder block (the region entry is
//      block 0 unless something branches back to it; a call continuation with no other predecessor is the Call's
//      own continuation block). Predecessor counts are computed from the discovered code first, with the same edge
//      rules the lowering uses, so every leader block is sealed as soon as its last incoming edge is emitted.
#include "frontend/frontend.h"

#include "frontend/frontend_internal.h"
#include "mem/guest_map.h"

#include <algorithm>
#include <vector>

namespace poyo::frontend {

using isa::Opcode;
using namespace ir;
using namespace detail;

static_assert(kStatOpcodes >= isa::kOpcodeCount);

namespace detail {

FlowInfo Classify(Opcode op, uint32_t word, uint32_t pc, bool mapLowBranchesToMem1) noexcept {
    switch (op) {
        case Opcode::Invalid:
        case Opcode::Sc:
        case Opcode::Rfi: return {Flow::End, 0};
        case Opcode::Tw:
        case Opcode::Twi: return {TrapAlways(isa::To(word)) ? Flow::End : Flow::Normal, 0};
        case Opcode::B:
        case Opcode::Bc:
        case Opcode::Bclr:
        case Opcode::Bcctr: {
            const isa::BranchInfo bi = isa::AnalyzeBranch(word, pc);
            uint32_t target = bi.target;
            if (mapLowBranchesToMem1 && !bi.indirect && target < layout::kMem1.size) target |= guest::kFetchBase;
            if (bi.link) {
                // `bl pc+4` / `bcl 20,31,pc+4` read the pc into LR: no call, the code goes on.
                if (!bi.indirect && target == pc + 4) return {Flow::Normal, 0};
                return {bi.conditional ? Flow::CondCall : Flow::Call, target};
            }
            if (bi.indirect) return {bi.conditional ? Flow::CondIndirect : Flow::End, 0};
            return {bi.conditional ? Flow::CondBranch : Flow::Jump, target};
        }
        default: return {Flow::Normal, 0};
    }
}

}  // namespace detail

namespace {

constexpr uint32_t kNotDecoded = ~0u;
constexpr uint32_t kEmptyPc = 1;  // unaligned: never a key

// pc -> per-pc facts, open addressing (regions are a few thousand words; a std::unordered_map would allocate per
// node on the compile path).
struct Slot {
    uint32_t pc = kEmptyPc;
    uint32_t index = kNotDecoded;  // into Region::insns
    BlockId block = kNoBlock;      // lowering: the leader's block
    uint32_t expected = 0;         // lowering: incoming edges
    uint32_t emitted = 0;
    bool leader = false;
    bool contOnly = false;         // a call continuation with no other predecessor (the Call's continuation block)
    uint32_t site = kNotDecoded;   // a `bl` inlined in place: its index in RegionBuilder::inlines_
};

class PcMap {
public:
    explicit PcMap(uint32_t initialCap = 64) {
        uint32_t cap = 64;
        while (cap < initialCap) cap <<= 1;
        slots_.resize(cap);
        mask_ = cap - 1;
    }
    Slot* Find(uint32_t pc) {
        for (uint32_t i = Hash(pc);; i = (i + 1) & mask_) {
            Slot& s = slots_[i];
            if (s.pc == pc) return &s;
            if (s.pc == kEmptyPc) return nullptr;
        }
    }
    Slot& Insert(uint32_t pc) {
        if ((count_ + 1) * 2 > slots_.size()) Grow();
        for (uint32_t i = Hash(pc);; i = (i + 1) & mask_) {
            Slot& s = slots_[i];
            if (s.pc == pc) return s;
            if (s.pc == kEmptyPc) {
                s.pc = pc;
                ++count_;
                return s;
            }
        }
    }

private:
    void Grow() {
        std::vector<Slot> old = std::move(slots_);
        const uint32_t newCap = static_cast<uint32_t>(old.size()) * 2u;
        slots_.assign(newCap, Slot{});
        mask_ = newCap - 1;
        for (const Slot& s : old) {
            if (s.pc == kEmptyPc) continue;
            for (uint32_t i = Hash(s.pc);; i = (i + 1) & mask_) {
                if (slots_[i].pc == kEmptyPc) {
                    slots_[i] = s;
                    break;
                }
            }
        }
    }
    uint32_t Hash(uint32_t pc) const { return ((pc >> 2) * 0x9E3779B1u >> 7) & mask_; }
    std::vector<Slot> slots_;
    uint32_t mask_ = 0;
    uint32_t count_ = 0;
};

struct Insn {
    uint32_t pc;
    uint32_t word;
    Opcode op;
    FlowInfo flow;
};

// Small-leaf inlining (frontend.h): one decoded callee word of an inlined `bl`, and the call site.
struct CalleeInsn {
    Insn in;
    bool leader = false;
    BlockId block = kNoBlock;  // lowering
    uint32_t expected = 0;     // lowering: incoming edges
    uint32_t emitted = 0;
};
struct InlineSite {
    uint32_t callPc;
    uint32_t target;
    uint32_t first, count;  // RegionBuilder::callee_[first, first + count), ascending pc
    uint32_t returns;       // edges to the continuation (each blr and taken conditional blr)
    bool tail = false;      // true: tail `b` leaf (blr emits Return directly; LR not written at entry)
};

// Whether a callee word allows leaf inlining: control flow that stays in the callee or returns through blr, nothing
// that leaves compiled code. Non-tail (`bl`) leaf inlining forbids writing LR so every blr provably returns to `cont`;
// tail (`b`) inlining emits Return(LR) dynamically so `mtlr` (e.g. `_restgpr_*_x`) is safe.
bool InlinableInsn(const Insn& in, bool tail) {
    switch (in.flow.kind) {
        case Flow::Normal:
            if (isa::Has(in.op, isa::kOpBranch)) return false;            // `bl pc+4`: writes LR
            if (in.op == Opcode::Tw || in.op == Opcode::Twi) return false;  // may trap (HostExit)
            if (!tail && in.op == Opcode::Mtspr && isa::Spr(in.word) == spr::kLr) return false;
            return !NeedsInterp(in.op, in.word);                          // an Interp may leave the region
        case Flow::CondBranch:
        case Flow::Jump: return true;
        case Flow::CondIndirect:  // conditional bclr / bcctr without link: blr only
        case Flow::End: return in.op == Opcode::Bclr;
        default: return false;  // Call, CondCall
    }
}

class RegionBuilder {
public:
    RegionBuilder(const Bus& bus, uint32_t entry, const RegionOptions& opt, RegionStats* stats)
        : bus_(bus), entry_(entry), opt_(opt), stats_(stats), map_(128), b_(entry), hookedEntry_(Hooked(entry)) {}

    // Discovery only (DiscoverRegion): the same decoded words and ranges as Build.
    void Shape(RegionShape& out) {
        Discover();
        std::vector<std::pair<uint32_t, uint32_t>> sorted;
        sorted.reserve(insns_.size());
        for (const Insn& in : insns_) sorted.push_back({in.pc & ~3u, in.word});
        for (const CalleeInsn& c : callee_) sorted.push_back({c.in.pc & ~3u, c.in.word});
        std::sort(sorted.begin(), sorted.end());
        // An inlined callee may also be decoded as region code (or inlined twice): one entry per pc, as the Builder's
        // NoteCode coalescing (the same bus read the same word).
        sorted.erase(std::unique(sorted.begin(), sorted.end(),
                                 [](const auto& x, const auto& y) { return x.first == y.first; }),
                     sorted.end());
        out.code.clear();
        out.words.clear();
        out.words.reserve(sorted.size());
        for (const auto& [pc, word] : sorted) {  // as Builder::Finish coalesces NoteCode pcs
            if (!out.code.empty() && out.code.back().end == pc)
                out.code.back().end = pc + 4;
            else
                out.code.push_back(CodeRange{pc, pc + 4});
            out.words.push_back(word);
        }
        out.inlinedCalls.clear();
        for (const InlineSite& site : inlines_) out.inlinedCalls.push_back(site.callPc);
    }

    Function Build() {
        Discover();
        CountEdges();
        b_.Reserve((insns_.size() + callee_.size()) * 4u, leaderCount_ + 4u);
        Lower();
        Function f = b_.Finish();
        if (stats_) {
            stats_->instructions = static_cast<uint32_t>(insns_.size());
            stats_->leaders = leaderCount_;
            stats_->blocks = static_cast<uint32_t>(f.blocks.size());
        }
        return f;
    }

private:
    // ---- discovery
    bool MarkLeader(uint32_t pc) {
        Slot& s = map_.Insert(pc);
        if (s.leader) return true;
        if (leaderCount_ >= opt_.maxBlocks) return false;
        s.leader = true;
        ++leaderCount_;
        return true;
    }
    void AddTarget(uint32_t pc) {
        Slot* s = map_.Find(pc);
        if (s && s->leader) return;  // queued or decoded already
        if (MarkLeader(pc)) queue_.push_back(pc);
    }

    void Discover() {
        MarkLeader(entry_);
        queue_.push_back(entry_);
        for (size_t head = 0; head < queue_.size(); ++head) {
            uint32_t pc = queue_[head];
            for (;;) {
                Slot& s = map_.Insert(pc);
                if (s.index != kNotDecoded) break;
                if (insns_.size() + callee_.size() >= opt_.maxInstructions) break;
                if (pc != entry_ && Hooked(pc)) break;  // a hook boundary: edges to pc stay Exits (frontend.h)
                // Never decode what cannot be fetched (guest_map.h IsFetchable): an edge there stays an Exit, which
                // the IR makes an Invalid exit at that pc (a branch to another view, a run past 0x9FFFFFFF).
                if (!guest::IsFetchable(pc)) break;
                const uint32_t word = BusRead32(bus_, pc);
                const Opcode op = isa::Decode(word);
                const Insn in{pc, word, op, Classify(op, word, pc, opt_.mapLowBranchesToMem1)};
                s.index = static_cast<uint32_t>(insns_.size());
                insns_.push_back(in);
                bool next = false;
                switch (in.flow.kind) {
                    case Flow::Normal: next = true; break;
                    case Flow::CondBranch:
                        AddTarget(in.flow.target);
                        next = MarkLeader(pc + 4);
                        break;
                    case Flow::Call:
                        if (const uint32_t site = TryInline(in, false); site != kNotDecoded) map_.Find(pc)->site = site;
                        next = MarkLeader(pc + 4);
                        break;
                    case Flow::CondIndirect:
                    case Flow::CondCall: next = MarkLeader(pc + 4); break;
                    case Flow::Jump:
                        if (IdleJump(in)) break;  // leaves the region (LowerInsn)
                        if (in.flow.target - entry_ < opt_.followWindow) {
                            AddTarget(in.flow.target);
                        } else if (opt_.followWindow > 0) {
                            if (const uint32_t site = TryInline(in, true); site != kNotDecoded)
                                map_.Find(pc)->site = site;
                        }
                        break;
                    case Flow::End: break;
                }
                if (!next) break;
                pc += 4;
            }
        }
    }

    // ---- small-leaf inlining (discovery: TryInline; lowering: LowerInline)
    // Index of the new InlineSite for the `bl` (or tail `b`) `call`, or kNotDecoded when its target is not inlinable.
    uint32_t TryInline(const Insn& call, bool tail) {
        const uint32_t limit = opt_.inlineMaxInstructions;
        if (limit == 0 || call.op != Opcode::B) return kNotDecoded;
        // Straight-line branchless leaves (e.g. _savegpr_14..31 / _restgpr_14..31) get extra headroom
        // (up to 24 at default limit 16) without bloating callers with multi-block callees.
        const uint32_t straightLimit = limit == 16 ? 24 : limit;
        const uint32_t target = call.flow.target;
        if (target == entry_) return kNotDecoded;  // recursion into the region itself
        if (opt_.inlineSites &&
            std::find(opt_.inlineSites->begin(), opt_.inlineSites->end(), call.pc) == opt_.inlineSites->end())
            return kNotDecoded;  // decided by an earlier discovery: no probing (frontend.h)
        std::vector<CalleeInsn> body;
        std::vector<uint32_t> leaders;
        leaders.push_back(target);
        auto decoded = [&](uint32_t pc) {
            for (const CalleeInsn& c : body)
                if (c.in.pc == pc) return true;
            return false;
        };
        auto leader = [&](uint32_t pc) {
            if (std::find(leaders.begin(), leaders.end(), pc) == leaders.end()) leaders.push_back(pc);
        };
        uint32_t returns = 0;
        bool straightLine = true;
        for (size_t head = 0; head < leaders.size(); ++head) {
            for (uint32_t pc = leaders[head];; pc += 4) {
                if (decoded(pc)) break;
                const uint32_t cap = straightLine ? straightLimit : limit;
                if (body.size() >= cap) return kNotDecoded;
                if (Hooked(pc)) return kNotDecoded;  // a mid-function hook inside the callee
                if (!guest::IsFetchable(pc)) return kNotDecoded;
                const uint32_t word = BusRead32(bus_, pc);
                const Opcode op = isa::Decode(word);
                const Insn in{pc, word, op, Classify(op, word, pc, opt_.mapLowBranchesToMem1)};
                if (!InlinableInsn(in, tail)) return kNotDecoded;
                if (tail && in.flow.kind != Flow::Normal && in.flow.kind != Flow::End) return kNotDecoded;
                body.push_back(CalleeInsn{in});
                bool next = false;
                switch (in.flow.kind) {
                    case Flow::Normal: next = true; break;
                    case Flow::CondBranch:
                        straightLine = false;
                        if (body.size() > limit) return kNotDecoded;
                        leader(in.flow.target);
                        leader(pc + 4);
                        next = true;
                        break;
                    case Flow::CondIndirect:  // conditional blr
                        straightLine = false;
                        if (body.size() > limit) return kNotDecoded;
                        ++returns;
                        leader(pc + 4);
                        next = true;
                        break;
                    case Flow::Jump:
                        straightLine = false;
                        if (body.size() > limit || IdleJump(in)) return kNotDecoded;
                        leader(in.flow.target);
                        break;
                    default: ++returns; break;  // blr
                }
                if (!next) break;
            }
        }
        if (returns == 0 || insns_.size() + callee_.size() + body.size() > opt_.maxInstructions) return kNotDecoded;
        for (CalleeInsn& c : body) c.leader = std::find(leaders.begin(), leaders.end(), c.in.pc) != leaders.end();
        std::sort(body.begin(), body.end(), [](const CalleeInsn& x, const CalleeInsn& y) { return x.in.pc < y.in.pc; });
        const uint32_t first = static_cast<uint32_t>(callee_.size());
        const uint32_t count = static_cast<uint32_t>(body.size());
        callee_.insert(callee_.end(), body.begin(), body.end());
        const uint32_t mySite = static_cast<uint32_t>(inlines_.size());
        inlines_.push_back(InlineSite{call.pc, target, first, count, returns, tail});
        return mySite;
    }

    bool Hooked(uint32_t pc) const { return opt_.isHooked && opt_.isHooked(opt_.hookUser, pc); }

    // ---- edges (the same rules in CountEdges and Lower)
    bool IsDecoded(uint32_t pc) {
        const Slot* s = map_.Find(pc);
        return s && s->index != kNotDecoded;
    }
    Slot* BlockSlot(uint32_t pc) {  // the slot of a decoded leader, else nullptr (an edge to pc is an Exit)
        Slot* s = map_.Find(pc);
        return s && s->leader && s->index != kNotDecoded ? s : nullptr;
    }
    // The block an edge to pc jumps to: a decoded leader, except a hooked entry (the RunOriginal region of a hooked
    // pc), whose incoming edges leave through dispatch so the hook fires again.
    Slot* EdgeSlot(uint32_t pc) { return pc == entry_ && hookedEntry_ ? nullptr : BlockSlot(pc); }
    void CountEdge(uint32_t pc) {
        if (Slot* s = EdgeSlot(pc)) ++s->expected;
    }

    void CountEdges() {
        for (const Insn& in : insns_) {
            const uint32_t next = in.pc + 4;
            switch (in.flow.kind) {
                case Flow::Normal: CountEdge(next); break;  // a decoded non-leader next is the same block
                case Flow::CondBranch:
                    CountEdge(in.flow.target);
                    if (in.flow.target != next) CountEdge(next);
                    break;
                case Flow::CondIndirect: CountEdge(next); break;
                case Flow::CondCall:  // the branch's fall-through edge and the continuation's Jump
                    CountEdge(next);
                    CountEdge(next);
                    break;
                case Flow::Jump:
                    if (map_.Find(in.pc)->site == kNotDecoded && !IdleJump(in)) CountEdge(in.flow.target);
                    break;
                case Flow::Call:
                case Flow::End: break;
            }
        }
        // Unconditional calls last: their continuation is the Call's own block unless something else reaches it.
        for (const Insn& in : insns_) {
            if (in.flow.kind != Flow::Call) continue;
            Slot* s = EdgeSlot(in.pc + 4);
            if (!s) continue;
            if (map_.Find(in.pc)->site != kNotDecoded) {
                ++s->expected;  // the inlined callee's return block
                continue;
            }
            if (s->expected == 0 && in.pc + 4 != entry_)
                s->contOnly = true;
            else
                ++s->expected;
        }
        if (Slot* e = BlockSlot(entry_); e && e->expected > 0) ++e->expected;  // block 0's Jump
    }

    // ---- lowering
    void NoteEdge(uint32_t pc) {
        Slot* s = BlockSlot(pc);
        if (++s->emitted == s->expected) b_.Seal(s->block);
    }
    // With RegionOptions::idleExit, an unconditional branch to itself leaves as ExitReason::Idle at its own pc: nothing
    // but an interrupt can change what the guest does there.
    static bool IdleJumpOf(const RegionOptions& o, const Insn& in) {
        return o.idleExit && in.flow.kind == Flow::Jump && in.flow.target == in.pc;
    }
    bool IdleJump(const Insn& in) const { return IdleJumpOf(opt_, in); }
    // With RegionOptions::fpUnavailable, the first floating-point instruction of a block (and the first after anything
    // that may write MSR) is preceded by a check of MSR[FP]: clear, the region leaves as ExitReason::FpUnavailable at
    // that instruction, not executed, so the embedder can take the exception the hardware would.
    void FpCheck(uint32_t pc, Opcode op) {
        if (!opt_.fpUnavailable) return;
        const uint64_t flags = isa::Flags(op);
        if ((flags & isa::kOpFloat) && !fpKnownOn_) {
            const ValueId on = b_.And(b_.Get(Reg::Msr), b_.ConstI32(0x2000u));
            const BlockId ok = b_.NewBlock(pc), off = b_.NewBlock(pc);
            b_.Branch(on, ok, off);
            b_.Seal(ok);
            b_.Seal(off);
            b_.SetInsertBlock(off);
            b_.HostExit(ExitReason::FpUnavailable, pc);
            b_.SetInsertBlock(ok);
            fpKnownOn_ = true;
        }
    }
    void AfterNormal(Opcode op) {
        if (isa::Flags(op) & isa::kOpMsr) fpKnownOn_ = false;
    }
    // With RegionOptions::pollLoops, a branch back to a block of this region (a loop) polls for a stop request on the
    // way (ir.h RegionValid with the poll bit), as a dispatch would: otherwise a loop that waits for an interrupt's
    // side effect never lets the embedder deliver one.
    bool Backward(uint32_t pc) const { return opt_.pollLoops && pc <= curPc_; }
    void PollThen(BlockId target, uint32_t pc) {
        const BlockId p = NewInternalBlock(pc);
        b_.Jump(p);
        b_.Seal(p);
        b_.SetInsertBlock(p);
        CheckValid(target, pc, true);
    }
    // Jump to pc's block, or Exit(pc).
    void Goto(uint32_t pc) {
        if (Slot* s = EdgeSlot(pc)) {
            if (Backward(pc)) PollThen(s->block, pc);
            else b_.Jump(s->block);
            NoteEdge(pc);
        } else {
            b_.Exit(pc);
        }
    }
    struct Edge {
        BlockId block;
        uint32_t pc;
        bool exit;
        bool poll = false;
    };
    Edge MakeEdge(uint32_t pc) {
        if (Slot* s = EdgeSlot(pc)) {
            if (Backward(pc)) return {b_.NewBlock(pc), pc, false, true};
            return {s->block, pc, false};
        }
        return {b_.NewBlock(pc), pc, true};
    }
    void Complete(const Edge& e) {
        if (e.poll) {
            b_.Seal(e.block);
            b_.SetInsertBlock(e.block);
            CheckValid(EdgeSlot(e.pc)->block, e.pc, true);
            NoteEdge(e.pc);
            return;
        }
        if (!e.exit) {
            NoteEdge(e.pc);
            return;
        }
        b_.Seal(e.block);
        b_.SetInsertBlock(e.block);
        b_.Exit(e.pc);
    }
    void BranchTo(const Cond& c, BlockId taken, BlockId notTaken) {
        if (c.invert)
            b_.Branch(c.v, notTaken, taken);
        else
            b_.Branch(c.v, taken, notTaken);
    }
    BlockId NewInternalBlock(uint32_t pc) {  // one predecessor; the caller seals it once that edge exists
        return b_.NewBlock(pc);
    }

    // After a Call / CallIndirect ended the current block with continuation `cont` (pc + 4 = next).
    void AfterCall(BlockId cont, uint32_t next) {
        Slot* s = EdgeSlot(next);
        if (s && s->contOnly) {
            s->block = cont;
            return;
        }
        b_.SetInsertBlock(cont);
        Goto(next);
    }

    ValueId IndirectTarget(Opcode op) {
        return b_.And(b_.Get(op == Opcode::Bclr ? Reg::Lr : Reg::Ctr), b_.ConstI32(~3u));
    }

    // Emits a call from the current block (LR written after an indirect target is read, as interp's bclrl).
    BlockId EmitCall(const Insn& in) {
        const uint32_t next = in.pc + 4;
        if (in.op == Opcode::B || in.op == Opcode::Bc) {
            b_.Set(Reg::Lr, b_.ConstI32(next));
            return b_.Call(in.flow.target, next);
        }
        const ValueId target = IndirectTarget(in.op);
        b_.Set(Reg::Lr, b_.ConstI32(next));
        return b_.CallIndirect(target, next);
    }

    // Lowers one instruction; returns false when it ended the flow of the current leader block.
    bool LowerInsn(const Insn& in) {
        const uint32_t next = in.pc + 4;
        curPc_ = in.pc;
        switch (in.flow.kind) {
            case Flow::Normal:
                if (in.op == Opcode::B || in.op == Opcode::Bc) {  // linking branch to pc + 4: LR only
                    const Cond c = in.op == Opcode::Bc ? EmitBranchCond(b_, in.word, true) : Cond{};
                    const ValueId pc4 = b_.ConstI32(next);
                    if (c.v == kNoValue) {
                        b_.Set(Reg::Lr, pc4);
                    } else {
                        const ValueId lr = b_.Get(Reg::Lr);
                        b_.Set(Reg::Lr, c.invert ? b_.Select(c.v, lr, pc4) : b_.Select(c.v, pc4, lr));
                    }
                    return true;
                }
                FpCheck(in.pc, in.op);
                LowerNormal(b_, in.pc, in.word, in.op, stats_);
                AfterNormal(in.op);
                return true;
            case Flow::CondBranch: {
                const Cond c = EmitBranchCond(b_, in.word, true);
                if (in.flow.target == next) {
                    Goto(next);
                    return false;
                }
                const Edge t = MakeEdge(in.flow.target), f = MakeEdge(next);
                BranchTo(c, t.block, f.block);
                Complete(t);
                Complete(f);
                return false;
            }
            case Flow::CondIndirect: {
                const Cond c = EmitBranchCond(b_, in.word, in.op == Opcode::Bclr);
                const BlockId leave = NewInternalBlock(in.pc);
                const Edge f = MakeEdge(next);
                BranchTo(c, leave, f.block);
                b_.Seal(leave);
                b_.SetInsertBlock(leave);
                if (in.op == Opcode::Bclr)
                    b_.Return(IndirectTarget(in.op));
                else
                    b_.ExitIndirect(IndirectTarget(in.op));
                Complete(f);
                return false;
            }
            case Flow::Call:
                if (const uint32_t site = map_.Find(in.pc)->site; site != kNotDecoded) {
                    LowerInline(site, next);
                    return false;
                }
                AfterCall(EmitCall(in), next);
                return false;
            case Flow::CondCall: {
                const Cond c = EmitBranchCond(b_, in.word, in.op != Opcode::Bcctr);
                const BlockId call = NewInternalBlock(in.pc);
                const Edge f = MakeEdge(next);
                BranchTo(c, call, f.block);
                b_.Seal(call);
                b_.SetInsertBlock(call);
                b_.SetInsertBlock(EmitCall(in));
                Goto(next);
                Complete(f);
                return false;
            }
            case Flow::Jump:
                if (IdleJump(in)) {
                    b_.HostExit(ExitReason::Idle, in.pc);
                    return false;
                }
                if (const uint32_t site = map_.Find(in.pc)->site; site != kNotDecoded) {
                    LowerInline(site, 0);
                    return false;
                }
                Goto(in.flow.target);
                return false;
            case Flow::End:
                switch (in.op) {
                    case Opcode::Bclr: b_.Return(IndirectTarget(in.op)); break;
                    case Opcode::Bcctr: b_.ExitIndirect(IndirectTarget(in.op)); break;
                    case Opcode::Sc: b_.HostExit(ExitReason::Syscall, next); break;
                    case Opcode::Rfi:
                        // The interpreter performs the MSR / SRR0 work and reports ExitReason::Rfi with
                        // State::pc = SRR0; control leaves at the Interp, the HostExit after it is never reached.
                        b_.Interp(in.pc, in.word);
                        CountInterp(stats_, in.op);
                        b_.HostExit(ExitReason::Rfi, in.pc);
                        break;
                    case Opcode::Tw:
                    case Opcode::Twi: b_.HostExit(ExitReason::Trap, in.pc); break;
                    default: b_.HostExit(ExitReason::Invalid, in.pc); break;
                }
                return false;
        }
        return false;
    }

    // A validity check (ir.h RegionValid; poll: also a stop poll) in the current block: continues in `ok`, or leaves
    // to `pc`.
    void CheckValid(BlockId ok, uint32_t pc, bool poll) {
        const BlockId stale = b_.NewBlock(pc);
        b_.Branch(b_.Emit(Op::RegionValid, Type::I32, kNoValue, kNoValue, kNoValue, poll ? 1 : 0), ok, stale);
        b_.Seal(stale);
        b_.SetInsertBlock(stale);
        b_.Exit(pc);
    }

    // The `bl` of `site` from the current block. A real call dispatches to the callee's current code and, on return,
    // checks that the caller is still valid; inlined, the same two checks bracket the copy: before it (code since the
    // region's entry may have rewritten the callee, or a stop was requested, which a dispatch would have seen: leave
    // to the bl, which dispatches afresh) and after it (the callee may have rewritten this region: leave to the
    // continuation). ElideValidityChecks folds the ones nothing could fail (no store or helper since the region was
    // last known valid), keeping a poll on every loop. Then LR = cont, the callee's blocks, and every
    // blr jumps to the return block, which checks and continues at cont's block (or exits to cont).
    void LowerInline(uint32_t siteIdx, uint32_t cont) {
        const InlineSite site = inlines_[siteIdx];
        if (stats_) {
            ++stats_->inlinedCalls;
            stats_->inlinedWords += site.count;
        }
        CalleeInsn* const body = &callee_[site.first];
        CalleeInsn* const end = body + site.count;
        auto find = [&](uint32_t pc) -> CalleeInsn* {
            CalleeInsn* c = std::lower_bound(body, end, pc, [](const CalleeInsn& x, uint32_t p) { return x.in.pc < p; });
            if (c == end || c->in.pc != pc) Fatal("frontend: inlined callee has no word at %08x", pc);
            return c;
        };
        for (CalleeInsn* c = body; c != end; ++c) c->expected = c->emitted = 0;
        for (CalleeInsn* c = body; c != end; ++c) {
            const uint32_t pc = c->in.pc;
            switch (c->in.flow.kind) {
                case Flow::Normal:
                    if (CalleeInsn* n = find(pc + 4); n->leader) ++n->expected;
                    break;
                case Flow::CondBranch:
                    ++find(c->in.flow.target)->expected;
                    if (c->in.flow.target != pc + 4) ++find(pc + 4)->expected;
                    break;
                case Flow::CondIndirect: ++find(pc + 4)->expected; break;
                case Flow::Jump: ++find(c->in.flow.target)->expected; break;
                default: break;
            }
        }
        auto note = [&](CalleeInsn* t) {
            if (++t->emitted == t->expected) b_.Seal(t->block);
        };
        auto go = [&](CalleeInsn* t) {
            b_.Jump(t->block);
            note(t);
        };
        const BlockId ret = site.tail ? kNoBlock : b_.NewBlock(cont);
        uint32_t retEmitted = 0;
        auto toRet = [&] {
            if (!site.tail && ++retEmitted == site.returns) b_.Seal(ret);
        };

        const BlockId start = b_.NewBlock(site.target);
        CheckValid(start, site.callPc, true);  // also where a stop request is seen (a real call/jump dispatched)
        b_.Seal(start);
        b_.SetInsertBlock(start);
        if (!site.tail) b_.Set(Reg::Lr, b_.ConstI32(cont));
        CalleeInsn* entry = find(site.target);
        const bool entryHere = entry->expected == 0;  // nothing branches back to the entry: it continues `start`
        if (entryHere) entry->block = start;
        else ++entry->expected;  // the Jump from `start`
        for (CalleeInsn* c = body; c != end; ++c)
            if (c->leader && !(c == entry && entryHere)) c->block = b_.NewBlock(c->in.pc);
        if (!entryHere) go(entry);
        for (CalleeInsn* l = body; l != end; ++l) {
            if (!l->leader) continue;
            b_.SetInsertBlock(l->block);
            fpKnownOn_ = false;
            for (CalleeInsn* c = l;;) {
                const Insn& in = c->in;
                const uint32_t pc = in.pc;
                bool more = false;
                switch (in.flow.kind) {
                    case Flow::Normal:
                        FpCheck(pc, in.op);
                        LowerNormal(b_, pc, in.word, in.op, stats_);
                        AfterNormal(in.op);
                        more = true;
                        break;
                    case Flow::CondBranch: {
                        const Cond cond = EmitBranchCond(b_, in.word, true);
                        CalleeInsn* t = find(in.flow.target);
                        CalleeInsn* f = find(pc + 4);
                        if (t == f) {
                            go(t);
                            break;
                        }
                        BranchTo(cond, t->block, f->block);
                        note(t);
                        note(f);
                        break;
                    }
                    case Flow::CondIndirect: {  // conditional blr: taken returns
                        const Cond cond = EmitBranchCond(b_, in.word, true);
                        CalleeInsn* f = find(pc + 4);
                        if (site.tail) {
                            const BlockId leave = NewInternalBlock(pc);
                            BranchTo(cond, leave, f->block);
                            b_.Seal(leave);
                            b_.SetInsertBlock(leave);
                            b_.Return(IndirectTarget(Opcode::Bclr));
                        } else {
                            BranchTo(cond, ret, f->block);
                            toRet();
                        }
                        note(f);
                        break;
                    }
                    case Flow::Jump: go(find(in.flow.target)); break;
                    default:  // blr
                        if (site.tail) {
                            b_.Return(IndirectTarget(Opcode::Bclr));
                        } else {
                            b_.Jump(ret);
                            toRet();
                        }
                        break;
                }
                if (!more) break;
                c = find(pc + 4);
                if (c->leader) {
                    go(c);
                    break;
                }
            }
        }
        if (!site.tail) {
            b_.SetInsertBlock(ret);
            const Edge e = MakeEdge(cont);
            CheckValid(e.block, cont, false);
            Complete(e);
        }
    }

    void Lower() {
        for (const Insn& in : insns_) b_.NoteCode(in.pc);
        for (const CalleeInsn& c : callee_) b_.NoteCode(c.in.pc);

        std::vector<uint32_t> leaders;
        leaders.reserve(leaderCount_);
        for (const Insn& in : insns_)
            if (BlockSlot(in.pc)) leaders.push_back(in.pc);
        std::sort(leaders.begin(), leaders.end());

        Slot* entry = BlockSlot(entry_);
        if (!entry) {  // nothing decoded (maxInstructions == 0)
            b_.Exit(entry_);
            return;
        }
        for (uint32_t pc : leaders) {
            Slot* s = BlockSlot(pc);
            if (s == entry && s->expected == 0)
                s->block = b_.Entry();
            else if (!s->contOnly)
                s->block = b_.NewBlock(pc);
        }
        if (entry->block != b_.Entry()) {
            b_.Jump(entry->block);
            NoteEdge(entry_);
        }

        for (uint32_t leader : leaders) {
            Slot* s = BlockSlot(leader);
            if (s->block == kNoBlock) Fatal("frontend: leader %08x has no block", leader);
            b_.SetInsertBlock(s->block);
            fpKnownOn_ = false;
            uint32_t pc = leader;
            for (;;) {
                const Insn& in = insns_[map_.Find(pc)->index];
                if (!LowerInsn(in)) break;
                pc += 4;
                if (BlockSlot(pc)) {
                    Goto(pc);
                    break;
                }
                if (!IsDecoded(pc)) {
                    b_.Exit(pc);  // instruction cap
                    break;
                }
            }
        }
    }

    const Bus& bus_;
    const uint32_t entry_;
    const RegionOptions opt_;
    RegionStats* stats_;
    PcMap map_;
    std::vector<Insn> insns_;
    std::vector<uint32_t> queue_;
    uint32_t leaderCount_ = 0;
    std::vector<CalleeInsn> callee_;     // the inlined callees' words, site by site
    std::vector<InlineSite> inlines_;
    Builder b_;
    const bool hookedEntry_;  // entry_ is hooked: this is its RunOriginal region
    uint32_t curPc_ = 0;      // the instruction LowerInsn is lowering (Backward)
    bool fpKnownOn_ = false;  // MSR[FP] checked set since this block began (FpCheck)
};

}  // namespace

bool BuildRegion(const Bus& bus, uint32_t entryPc, const RegionOptions& options, Function& out, std::string* error,
                 RegionStats* stats) {
    if (entryPc & 3u) {
        if (error) *error = "frontend: unaligned entry pc";
        return false;
    }
    if (stats) *stats = RegionStats{};
    RegionBuilder rb(bus, entryPc, options, stats);
    out = rb.Build();
    return true;
}

bool DiscoverRegion(const Bus& bus, uint32_t entryPc, const RegionOptions& options, RegionShape& out,
                    std::string* error) {
    if (entryPc & 3u) {
        if (error) *error = "frontend: unaligned entry pc";
        return false;
    }
    RegionBuilder rb(bus, entryPc, options, nullptr);
    rb.Shape(out);
    return true;
}

bool LowersNatively(uint32_t word) {
    const Opcode op = isa::Decode(word);
    if (op == Opcode::Rfi) return false;
    if (Classify(op, word, 0).kind != Flow::Normal || isa::Has(op, isa::kOpBranch)) return true;
    return !NeedsInterp(op, word);
}

}  // namespace poyo::frontend
