// Unified IR optimization pipeline (pipeline.h): baseline simplification, GQR/SDA specialization,
// interprocedural dead-on-call StoreReg elimination, software byte-swap folding, and post-specialization cleanup.
#include "ir/pipeline.h"

#include "ir/analysis.h"
#include "ir/passes.h"
#include "isa/decode.h"
#include "mem/guest_map.h"
#include "poyo/state.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace poyo::ir {

// ---------------------------------------------------------------------------------------------------------------
// Software 16/32-bit byte-swap idiom recognition (byte-lane provenance tracking)

bool FoldBswapLoads(Function& f) {
    const uint32_t nv = static_cast<uint32_t>(f.insts.size());
    if (nv == 0) return false;
    bool hasLoad = false, hasOr = false;
    for (const Block& b : f.blocks) {
        for (ValueId v : b.insts) {
            const Op op = f.insts[v].op;
            if (op == Op::Or) hasOr = true;
            else if (op == Op::Load32 || op == Op::Load16) hasLoad = true;
            if (hasLoad && hasOr) break;
        }
        if (hasLoad && hasOr) break;
    }
    if (!hasLoad || !hasOr) return false;

    enum class LaneKind : uint8_t { Unknown = 0, Zero = 1, Byte = 2 };
    struct Lane {
        LaneKind kind = LaneKind::Unknown;
        ValueId src = kNoValue;
        uint8_t idx = 0;
    };
    struct Bytes {
        Lane b[4];
        bool tracked = false;
    };

    auto zeroBytes = []() -> Bytes {
        Bytes r;
        r.tracked = true;
        for (int i = 0; i < 4; ++i) r.b[i].kind = LaneKind::Zero;
        return r;
    };

    const std::vector<BlockId> rpo = ReversePostOrder(f);
    std::vector<Bytes> info(nv);
    std::vector<BlockId> defBlock(nv, kNoBlock);
    std::vector<std::pair<ValueId, ValueId>> swaps;  // (bswapVal, srcLoadVal)

    for (BlockId b : rpo) {
        for (ValueId v : f.blocks[b].insts) {
            defBlock[v] = b;
            const Inst& in = f.insts[v];
            if (in.type != Type::I32) continue;
            if (in.op == Op::Load32) {
                Bytes r;
                r.tracked = true;
                for (uint8_t i = 0; i < 4; ++i) r.b[i] = {LaneKind::Byte, v, i};
                info[v] = r;
                continue;
            }
            if (in.op == Op::Load16) {
                Bytes r = zeroBytes();
                r.b[0] = {LaneKind::Byte, v, 0};
                r.b[1] = {LaneKind::Byte, v, 1};
                info[v] = r;
                continue;
            }
            if (in.op == Op::ConstI32 && in.imm == 0) {
                info[v] = zeroBytes();
                continue;
            }
            Bytes out;
            bool ok = false;
            if (in.op == Op::ShlI && info[in.a].tracked && (in.imm & 7u) == 0 && in.imm <= 24) {
                const int s = static_cast<int>(in.imm / 8);
                out = zeroBytes();
                for (int i = s; i < 4; ++i) out.b[i] = info[in.a].b[i - s];
                ok = true;
            } else if (in.op == Op::ShrI && info[in.a].tracked && (in.imm & 7u) == 0 && in.imm <= 24) {
                const int s = static_cast<int>(in.imm / 8);
                out = zeroBytes();
                for (int i = 0; i + s < 4; ++i) out.b[i] = info[in.a].b[i + s];
                ok = true;
            } else if (in.op == Op::RotlI && info[in.a].tracked && (in.imm & 7u) == 0) {
                const int s = static_cast<int>((in.imm / 8) & 3);
                out.tracked = true;
                for (int i = 0; i < 4; ++i) out.b[i] = info[in.a].b[(i - s + 4) & 3];
                ok = true;
            } else if (in.op == Op::And) {
                ValueId x = kNoValue;
                uint32_t mask = 0;
                if (f.insts[in.b].op == Op::ConstI32 && info[in.a].tracked) {
                    x = in.a;
                    mask = static_cast<uint32_t>(f.insts[in.b].imm);
                } else if (f.insts[in.a].op == Op::ConstI32 && info[in.b].tracked) {
                    x = in.b;
                    mask = static_cast<uint32_t>(f.insts[in.a].imm);
                }
                if (x != kNoValue) {
                    bool byteAligned = true;
                    out = info[x];
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t m = (mask >> (8 * i)) & 0xFFu;
                        if (m == 0)
                            out.b[i] = {LaneKind::Zero, kNoValue, 0};
                        else if (m != 0xFFu)
                            byteAligned = false;
                    }
                    ok = byteAligned;
                }
            } else if (in.op == Op::Ubfx && info[in.a].tracked) {
                const uint32_t lsb = static_cast<uint32_t>(in.imm & 31u);
                const uint32_t width = static_cast<uint32_t>((in.imm >> 8) & 63u);
                if ((lsb & 7u) == 0 && (width & 7u) == 0 && lsb + width <= 32) {
                    const int s = static_cast<int>(lsb / 8);
                    const int w = static_cast<int>(width / 8);
                    out = zeroBytes();
                    for (int i = 0; i < w; ++i) out.b[i] = info[in.a].b[s + i];
                    ok = true;
                }
            } else if (in.op == Op::Bfi && info[in.a].tracked && info[in.b].tracked) {
                const uint32_t lsb = static_cast<uint32_t>(in.imm & 31u);
                const uint32_t width = static_cast<uint32_t>((in.imm >> 8) & 63u);
                if ((lsb & 7u) == 0 && (width & 7u) == 0 && lsb + width <= 32) {
                    const int s = static_cast<int>(lsb / 8);
                    const int w = static_cast<int>(width / 8);
                    out = info[in.a];
                    for (int i = 0; i < w; ++i) out.b[s + i] = info[in.b].b[i];
                    ok = true;
                }
            } else if ((in.op == Op::Or || in.op == Op::Xor) && info[in.a].tracked && info[in.b].tracked) {
                out.tracked = true;
                ok = true;
                for (int i = 0; i < 4; ++i) {
                    const Lane& la = info[in.a].b[i];
                    const Lane& lb = info[in.b].b[i];
                    if (la.kind == LaneKind::Zero)
                        out.b[i] = lb;
                    else if (lb.kind == LaneKind::Zero)
                        out.b[i] = la;
                    else
                        ok = false;
                }
            }
            if (!ok) continue;
            info[v] = out;

            // Check for full 32-bit byte-swap of a single Load32.
            if (out.b[0].kind == LaneKind::Byte && out.b[1].kind == LaneKind::Byte &&
                out.b[2].kind == LaneKind::Byte && out.b[3].kind == LaneKind::Byte) {
                const ValueId src = out.b[0].src;
                if (out.b[1].src == src && out.b[2].src == src && out.b[3].src == src &&
                    out.b[0].idx == 3 && out.b[1].idx == 2 && out.b[2].idx == 1 && out.b[3].idx == 0) {
                    if (f.insts[src].op == Op::Load32) swaps.push_back({v, src});
                }
            }
            // Check for 16-bit byte-swap of a single Load16.
            if (out.b[0].kind == LaneKind::Byte && out.b[1].kind == LaneKind::Byte &&
                out.b[2].kind == LaneKind::Zero && out.b[3].kind == LaneKind::Zero) {
                const ValueId src = out.b[0].src;
                if (out.b[1].src == src && out.b[0].idx == 1 && out.b[1].idx == 0) {
                    if (f.insts[src].op == Op::Load16) swaps.push_back({v, src});
                }
            }
        }
    }

    if (swaps.empty()) return false;

    // Only replace a load with LoadRev* when every use of the source load is part of a recognized byte-swap,
    // so we never duplicate a guest memory load (preserving single-load consistency under concurrent DMA).
    std::vector<uint32_t> useCount(nv, 0);
    for (const Block& blk : f.blocks) {
        for (ValueId v : blk.insts) {
            const Inst& in = f.insts[v];
            if (in.op == Op::Phi) {
                for (uint32_t k = 0; k < in.a; ++k) {
                    const ValueId pv = f.phiArgs[static_cast<size_t>(in.imm) + k];
                    if (pv < nv) ++useCount[pv];
                }
            } else {
                ValueId ops[3];
                const uint32_t nops = ValueOperands(in, ops);
                for (uint32_t k = 0; k < nops; ++k)
                    if (ops[k] < nv) ++useCount[ops[k]];
            }
        }
    }
    std::unordered_map<ValueId, uint32_t> swapUsesPerSrc;
    for (const auto& [swapVal, src] : swaps) {
        // Each 16-bit bswap uses src twice (shl + shr), each 32-bit bswap uses src 4 times; skip if src has extra uses.
        const uint32_t expectedUses = (f.insts[src].op == Op::Load32) ? 4u : 2u;
        swapUsesPerSrc[src] += expectedUses;
    }

    // Emit one LoadRev* right next to each source load and map the swapped value to it.
    std::unordered_map<ValueId, ValueId> revForSrc;
    std::vector<ValueId> repl(nv, kNoValue);
    bool foldedAny = false;

    for (const auto& [swapVal, src] : swaps) {
        if (useCount[src] != swapUsesPerSrc[src]) continue;
        ValueId revId = kNoValue;
        auto it = revForSrc.find(src);
        if (it != revForSrc.end()) {
            revId = it->second;
        } else {
            Inst rev = f.insts[src];
            switch (rev.op) {
                case Op::Load32: rev.op = Op::LoadRev32; break;
                case Op::Load16: rev.op = Op::LoadRev16; break;
                default: continue;
            }
            revId = static_cast<ValueId>(f.insts.size());
            f.insts.push_back(rev);
            repl.push_back(kNoValue);
            auto& insts = f.blocks[defBlock[src]].insts;
            auto pos = std::find(insts.begin(), insts.end(), src);
            if (pos != insts.end()) insts.insert(pos + 1, revId);
            revForSrc[src] = revId;
        }
        repl[swapVal] = revId;
        foldedAny = true;
    }

    if (!foldedAny) return false;
    ApplyValueMap(f, repl);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Interprocedural dead-on-call StoreReg elimination

uint32_t EliminateDeadCallStores(Function& f, ReadGuestWordFn readWord, void* readUser, IsHookedPcFn isHooked,
                                 void* hookUser) noexcept {
    if (!readWord) return 0;

    struct CalleeKills {
        uint32_t gprMask = 0;  // GPRs unconditionally written before read
        uint32_t fprMask = 0;  // full-pair FPRs unconditionally written before read
        uint8_t crMask = 0;    // CR fields 0..7 unconditionally written before read
        bool ctr = false;
        uint32_t gprEnd[32] = {};
        uint32_t fprEnd[32] = {};
        uint32_t crEnd[8] = {};
        uint32_t ctrEnd = 0;
    };

    std::unordered_map<uint32_t, CalleeKills> cache;
    const auto analyze = [&](uint32_t target) -> const CalleeKills& {
        auto it = cache.find(target);
        if (it != cache.end()) return it->second;
        CalleeKills k;
        if (!guest::IsFetchable(target) || (target & 3u) != 0) return cache.emplace(target, k).first->second;
        uint32_t readGpr = 0, readFpr = 0;
        bool readCtr = false;
        constexpr uint64_t kStopMask = isa::kOpBranch | isa::kOpEndsRegion | isa::kOpTrap | isa::kOpMultiple |
                                       isa::kOpPrivileged | isa::kOpMsr | isa::kOpReadsCr | isa::kOpWritesCrBit |
                                       isa::kOpWritesCrAll | isa::kOpInvalidate | isa::kOpZeroLine | isa::kOpReadsXer |
                                       isa::kOpWritesXer | isa::kOpReservation | isa::kOpWritesFpscr;
        for (uint32_t step = 0; step < 16; ++step) {
            const uint32_t pc = target + step * 4u;
            if (!guest::IsFetchable(pc)) break;
            if (isHooked && isHooked(hookUser, pc)) break;
            uint32_t w = 0;
            if (!readWord(readUser, pc, &w)) break;
            const isa::Opcode op = isa::Decode(w);
            if (op == isa::Opcode::Invalid || op == isa::Opcode::Eciwx) break;
            const uint64_t fl = isa::Info(op).flags;
            if (fl & kStopMask) break;
            if (fl & isa::kOpSpr) {
                if (op != isa::Opcode::Mfspr && op != isa::Opcode::Mtspr) break;
                const uint32_t sprNum = isa::Spr(w);
                if (sprNum != spr::kLr && sprNum != spr::kCtr) break;
            }
            // Scalar/paired FP record forms (e.g. fadds.) can skip writing frD on enabled FP exceptions.
            if ((fl & isa::kOpFloat) && (fl & isa::kOpRc) && isa::Rc(w)) break;
            // Reads first.
            if (fl & isa::kOpInA) readGpr |= 1u << isa::Ra(w);
            if ((fl & isa::kOpInA0) && isa::Ra(w) != 0) readGpr |= 1u << isa::Ra(w);
            if (fl & isa::kOpInB) readGpr |= 1u << isa::Rb(w);
            if (fl & isa::kOpInS) readGpr |= 1u << isa::Rs(w);
            if (fl & isa::kOpInFA) readFpr |= 1u << isa::Fra(w);
            if (fl & isa::kOpInFB) readFpr |= 1u << isa::Frb(w);
            if (fl & isa::kOpInFC) readFpr |= 1u << isa::Frc(w);
            if (fl & isa::kOpInFS) readFpr |= 1u << isa::Frs(w);
            if (op == isa::Opcode::Mfspr && isa::Spr(w) == spr::kCtr) readCtr = true;
            // Unconditional writes of registers not yet read.
            const uint32_t endPc = pc + 4u;
            auto killGpr = [&](uint32_t r) {
                if (!(readGpr & (1u << r)) && !(k.gprMask & (1u << r))) {
                    k.gprMask |= 1u << r;
                    k.gprEnd[r] = endPc;
                }
            };
            auto killFpr = [&](uint32_t fr) {
                if (!(readFpr & (1u << fr)) && !(k.fprMask & (1u << fr))) {
                    k.fprMask |= 1u << fr;
                    k.fprEnd[fr] = endPc;
                }
            };
            auto killCr = [&](uint32_t c) {
                if (!(k.crMask & (1u << c))) {
                    k.crMask |= static_cast<uint8_t>(1u << c);
                    k.crEnd[c] = endPc;
                }
            };
            if (fl & isa::kOpOutD) killGpr(isa::Rd(w));
            if (fl & isa::kOpOutA) killGpr(isa::Ra(w));
            if ((fl & isa::kOpOutFD) && !(fl & isa::kOpKeepsPs1)) killFpr(isa::Frd(w));
            if (fl & isa::kOpSetsCr0) killCr(0);
            if ((fl & isa::kOpRc) && isa::Rc(w)) killCr((fl & isa::kOpFloat) ? 1u : 0u);
            if (fl & isa::kOpWritesCrf) killCr(isa::CrfD(w));
            if (op == isa::Opcode::Mtspr && isa::Spr(w) == spr::kCtr && !readCtr && !k.ctr) {
                k.ctr = true;
                k.ctrEnd = endPc;
            }
        }
        return cache.emplace(target, k).first->second;
    };

    uint32_t eliminated = 0;
    for (Block& blk : f.blocks) {
        if (blk.insts.size() < 2) continue;
        const Inst& term = f.insts[blk.insts.back()];
        if (term.op != Op::Call && term.op != Op::Exit) continue;
        const uint32_t target = static_cast<uint32_t>(term.imm);
        const CalleeKills& kills = analyze(target);
        if (kills.gprMask == 0 && kills.fprMask == 0 && kills.crMask == 0 && !kills.ctr) continue;

        uint32_t maxEnd = 0;
        std::vector<bool> drop(blk.insts.size(), false);
        bool anyDrop = false;
        for (size_t i = blk.insts.size() - 1; i-- > 0;) {
            const ValueId v = blk.insts[i];
            const Inst& in = f.insts[v];
            if (in.op == Op::StoreReg) {
                const Reg reg = static_cast<Reg>(in.imm);
                // Never drop GQR or SDA stores (they emit runtime specialization guards).
                if (IsTrackedSpecialReg(reg)) continue;
                uint32_t needEnd = 0;
                const uint32_t gprIdx = static_cast<uint32_t>(reg) - static_cast<uint32_t>(GprReg(0));
                const uint32_t fprIdx = static_cast<uint32_t>(reg) - static_cast<uint32_t>(FprReg(0));
                const uint32_t crIdx = static_cast<uint32_t>(reg) - static_cast<uint32_t>(CrReg(0));
                if (gprIdx < 32u && (kills.gprMask & (1u << gprIdx))) {
                    needEnd = kills.gprEnd[gprIdx];
                } else if (fprIdx < 32u && (kills.fprMask & (1u << fprIdx))) {
                    needEnd = kills.fprEnd[fprIdx];
                } else if (crIdx < 8u && (kills.crMask & (1u << crIdx))) {
                    needEnd = kills.crEnd[crIdx];
                } else if (reg == Reg::Ctr && kills.ctr) {
                    needEnd = kills.ctrEnd;
                }
                if (needEnd != 0) {
                    drop[i] = true;
                    anyDrop = true;
                    if (needEnd > maxEnd) maxEnd = needEnd;
                    ++eliminated;
                }
                continue;
            }
            // Stop at any instruction that might read State or have side effects.
            if (in.op == Op::LoadReg || (in.flags & (kFlagSideEffect | kFlagBarrier)) ||
                (GetOpInfo(in.op).flags & kOpSideEffect))
                break;
        }
        if (anyDrop) {
            size_t w = 0;
            for (size_t i = 0; i < blk.insts.size(); ++i)
                if (!drop[i]) blk.insts[w++] = blk.insts[i];
            blk.insts.resize(w);
        }
        if (maxEnd > target) MergeCodeRange(f.code, target, maxEnd);
    }
    return eliminated;
}

// ---------------------------------------------------------------------------------------------------------------
// Unified pipeline driver

PipelineResult RunPipeline(Function& f, const PipelineContext& ctx) {
    PipelineResult res;

    // 1. O(N) core simplification (before GQR/SDA specialization and memory passes) so dead/clean LoadRegs are gone.
    RunCorePasses(f);

    // 2. Scan raw GQR and SDA references before specialization so runtime can track unspecialized regions.
    bool anyPsq = false;
    for (const Block& b : f.blocks) {
        for (ValueId v : b.insts) {
            const Inst& in = f.insts[v];
            if (in.op == Op::PsqLoad || in.op == Op::PsqStore) {
                anyPsq = true;
            } else if (in.op == Op::LoadReg) {
                const Reg reg = static_cast<Reg>(in.imm);
                if (IsGqrReg(reg)) {
                    const uint32_t g = static_cast<uint32_t>(reg) - static_cast<uint32_t>(Reg::Gqr0);
                    res.rawGqrMask |= static_cast<uint8_t>(1u << g);
                } else if (reg == GprReg(2)) {
                    res.rawSdaMask |= 1u;
                } else if (reg == GprReg(13)) {
                    res.rawSdaMask |= 2u;
                }
            }
        }
    }

    // 3. GQR / SDA specialization and interprocedural dead-on-call StoreReg elimination.
    if (anyPsq) {
        res.gqrSpecialized = SpecializeGqr(f, ctx.gqr);
        if (res.gqrSpecialized != 0) (void)LowerFloatPsqK(f);
    }
    if (res.rawSdaMask != 0) res.sdaSpecialized = SpecializeSda(f, ctx.sda);
    if (ctx.readWord) {
        res.deadCallStores = EliminateDeadCallStores(f, ctx.readWord, ctx.readUser, ctx.isHooked, ctx.hookUser);
    }

    // 4. Lightweight post-specialization cleanup (only the passes specialization can unlock).
    if (res.gqrSpecialized != 0 || res.sdaSpecialized != 0) {
        bool c = false;
        c |= FoldConstants(f);
        if (res.gqrSpecialized != 0) c |= SimplifyLanes(f);
        EliminateDeadCode(f);
        if (c) {
            if (FoldConstants(f)) EliminateDeadCode(f);
        }
    } else if (res.deadCallStores != 0) {
        EliminateDeadCode(f);
    }
    // 5. Software byte-swap recognition, memory passes (once, after specialization), and compare-branch fusion.
    if (FoldBswapLoads(f)) EliminateDeadCode(f);
    if (OptimizeEndianNeutral(f)) EliminateDeadCode(f);
    if (ForwardGuestMemory(f)) EliminateDeadCode(f);
    if (CoalesceStores(f, 3)) EliminateDeadCode(f);
    if (CoalesceLoads(f, 2)) EliminateDeadCode(f);
    if (PairMemoryOps(f)) EliminateDeadCode(f);
    FuseCompareBranches(f);

    return res;
}

}  // namespace poyo::ir
