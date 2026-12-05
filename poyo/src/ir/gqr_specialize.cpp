// GQR specialization (gqr_specialize.h).
#include "ir/gqr_specialize.h"

#include "base/base.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace poyo::ir {

uint32_t SpecializeGqr(Function& f, const GqrAssumption& assume) {
    const uint32_t g0 = static_cast<uint32_t>(Reg::Gqr0);
    auto gqrOf = [&](const Inst& in) -> int {
        const uint32_t r = static_cast<uint32_t>(in.imm);
        return r >= g0 && r < g0 + 8 ? static_cast<int>(r - g0) : -1;
    };
    // GQRs the region writes, and the LoadRegs that read State's value at an entry or call continuation.
    uint8_t written = 0;
    bool any = false;
    std::vector<uint8_t> entryLike(f.insts.size(), 0);
    for (const Block& blk : f.blocks) {
        bool clean = blk.barrierEntry;
        for (ValueId v : blk.insts) {
            const Inst& in = f.insts[v];
            if (in.op == Op::StoreReg) {
                if (const int n = gqrOf(in); n >= 0) written |= static_cast<uint8_t>(1u << n);
            } else if (in.op == Op::LoadReg) {
                if (gqrOf(in) >= 0) entryLike[v] = clean;
            } else if (in.op == Op::PsqLoad || in.op == Op::PsqStore) {
                any = true;
            }
            if ((in.flags & kFlagBarrier) || (GetOpInfo(in.op).flags & kOpBarrier)) clean = false;
        }
    }
    f.gqrMask = 0;
    for (uint32_t& x : f.gqrAssumed) x = 0;
    if (!any) return 0;
    uint32_t rewritten = 0;
    for (const Block& blk : f.blocks) {
        for (ValueId v : blk.insts) {
            Inst& in = f.insts[v];
            if (in.op != Op::PsqLoad && in.op != Op::PsqStore) continue;
            const bool load = in.op == Op::PsqLoad;
            const ValueId g = load ? in.b : in.c;
            const Inst& gi = f.insts[g];
            uint32_t value;
            if (gi.op == Op::ConstI32) {
                value = static_cast<uint32_t>(gi.imm);
            } else if (gi.op == Op::LoadReg && gqrOf(gi) >= 0) {
                const int n = gqrOf(gi);
                const uint8_t bit = static_cast<uint8_t>(1u << n);
                if (!(assume.usable & bit) || ((written & bit) && !entryLike[g])) continue;
                value = assume.value[n];
                f.gqrMask |= bit;
                f.gqrAssumed[n] = value;
            } else {
                continue;  // a phi or a computed value: the GQR is dynamic here
            }
            const bool w = (in.imm & 1) != 0;
            in.imm = PsqKImm(value, load, w);
            if (load) {
                in.op = Op::PsqLoadK;
                in.b = kNoValue;
            } else {
                in.op = Op::PsqStoreK;
                in.c = kNoValue;
            }
            ++rewritten;
        }
    }
    return rewritten;
}

void MergeCodeRange(std::vector<CodeRange>& ranges, uint32_t start, uint32_t end) {
    start &= ~3u;
    if (end > 0xFFFFFFFCu) return;
    end = (end + 3u) & ~3u;
    if (end <= start) return;
    ranges.push_back({start, end});
    std::sort(ranges.begin(), ranges.end(),
              [](const CodeRange& a, const CodeRange& b) { return a.start < b.start; });
    size_t out = 0;
    for (size_t i = 0; i < ranges.size(); ++i) {
        if (out > 0 && ranges[i].start <= ranges[out - 1].end) {
            if (ranges[i].end > ranges[out - 1].end) ranges[out - 1].end = ranges[i].end;
        } else {
            ranges[out++] = ranges[i];
        }
    }
    ranges.resize(out);
}

uint32_t SpecializeSda(Function& f, const SdaAssumption& assume) {
    auto sdaOf = [](const Inst& in) -> int {
        const auto r = static_cast<Reg>(in.imm);
        if (r == GprReg(2)) return 0;
        if (r == GprReg(13)) return 1;
        return -1;
    };
    f.sdaMask = 0;
    f.sdaAssumed[0] = 0;
    f.sdaAssumed[1] = 0;
    if (assume.usable == 0) return 0;

    uint8_t written = 0;
    std::vector<uint8_t> entryLike(f.insts.size(), 0);
    for (const Block& blk : f.blocks) {
        uint8_t cleanMask = blk.barrierEntry ? 3u : 0u;
        for (ValueId v : blk.insts) {
            const Inst& in = f.insts[v];
            if (in.op == Op::StoreReg) {
                if (const int n = sdaOf(in); n >= 0) {
                    const uint8_t bit = static_cast<uint8_t>(1u << n);
                    written |= bit;
                    cleanMask &= static_cast<uint8_t>(~bit);
                }
            } else if (in.op == Op::LoadReg) {
                if (const int n = sdaOf(in); n >= 0) entryLike[v] = (cleanMask >> n) & 1u;
            } else if (in.op == Op::Interp) {
                // Op::Interp (e.g. lwarx, lswx, mfspr, mfsr, eciwx) may write State::gpr[2/13] directly.
                written |= 3u;
            }
            if ((in.flags & kFlagBarrier) || (GetOpInfo(in.op).flags & kOpBarrier)) cleanMask = 0;
        }
    }

    uint32_t rewritten = 0;
    for (const Block& blk : f.blocks) {
        for (ValueId v : blk.insts) {
            Inst& in = f.insts[v];
            if (in.op != Op::LoadReg) continue;
            const int n = sdaOf(in);
            if (n < 0) continue;
            const uint8_t bit = static_cast<uint8_t>(1u << n);
            if (!(assume.usable & bit) || ((written & bit) && !entryLike[v])) continue;
            in.op = Op::ConstI32;
            in.type = Type::I32;
            in.flags = 0;
            in.a = in.b = in.c = kNoValue;
            in.imm = assume.value[n];
            f.sdaMask |= bit;
            f.sdaAssumed[n] = assume.value[n];
            ++rewritten;
        }
    }
    return rewritten;
}

uint32_t FoldReadOnlySda2(Function& f, FoldReadFn readBytes, void* user) {
    if (!readBytes || !(f.sdaMask & 1u)) return 0;
    const uint32_t r2 = f.sdaAssumed[0];
    if (r2 == 0) return 0;

    // Collect constant-address stores so we never fold a word that the region itself writes.
    // If the region contains any dynamic/guarded/PSQ/dcbz/Interp store, bail out to avoid same-region aliasing.
    struct Span {
        uint64_t lo, hi;
    };
    std::vector<Span> constStores;
    for (const Block& blk : f.blocks) {
        for (ValueId v : blk.insts) {
            const Inst& in = f.insts[v];
            if (in.op == Op::Dcbz || in.op == Op::PsqStore || in.op == Op::PsqStoreK || in.op == Op::Interp) return 0;
            const uint32_t sz = StoreBytes(in.op);
            if (sz == 0) continue;
            if (!IsGuardedStore(in) && in.a != kNoValue && f.insts[in.a].op == Op::ConstI32) {
                const uint64_t addr = static_cast<uint32_t>(f.insts[in.a].imm);
                constStores.push_back({addr, addr + sz});
            } else {
                return 0;
            }
        }
    }

    auto overlapsConstStore = [&](uint32_t addr, uint32_t sz) -> bool {
        const uint64_t a64 = addr;
        const uint64_t end64 = a64 + sz;
        for (const Span& s : constStores) {
            if (a64 < s.hi && s.lo < end64) return true;
        }
        return false;
    };

    uint32_t folded = 0;
    for (const Block& blk : f.blocks) {
        for (ValueId v : blk.insts) {
            Inst& in = f.insts[v];
            if (IsGuardedLoad(in)) continue;
            const uint32_t sz = LoadBytes(in.op);
            if (sz == 0 || in.a == kNoValue || f.insts[in.a].op != Op::ConstI32) continue;
            const uint32_t addr = static_cast<uint32_t>(f.insts[in.a].imm);
            // Must lie inside the PPC signed 16-bit .sdata2 window [r2 - 0x8000, r2 + 0x8000) without wrap.
            const int32_t rel = static_cast<int32_t>(addr - r2);
            if (rel < -0x8000 || rel + static_cast<int32_t>(sz) > 0x8000) continue;
            if (addr + sz < addr) continue;
            if (overlapsConstStore(addr, sz)) continue;
            // If r13 (_SDA_BASE_, writable) is also known and distinct from r2, avoid its 4 KiB pages.
            if ((f.sdaMask & 2u) && f.sdaAssumed[1] != r2) {
                const uint64_t r13 = f.sdaAssumed[1];
                const uint64_t sdaLo = (r13 > 0x8000ull ? r13 - 0x8000ull : 0ull) & ~0xFFFull;
                const uint64_t sdaHi = (r13 + 0x8000ull + 0xFFFull) & ~0xFFFull;
                const uint64_t a64 = addr;
                if (a64 < sdaHi && sdaLo < a64 + sz) continue;
            }
            uint8_t raw[8] = {};
            if (!readBytes(user, addr, raw, sz)) continue;

            uint64_t val = 0;
            switch (in.op) {
                case Op::Load8: val = raw[0]; break;
                case Op::Load16: val = (uint32_t{raw[0]} << 8) | raw[1]; break;
                case Op::Load16S:
                    val = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>((uint32_t{raw[0]} << 8) | raw[1])));
                    break;
                case Op::LoadRev16: val = (uint32_t{raw[1]} << 8) | raw[0]; break;
                case Op::Load32:
                    val = (uint32_t{raw[0]} << 24) | (uint32_t{raw[1]} << 16) | (uint32_t{raw[2]} << 8) | raw[3];
                    break;
                case Op::LoadRev32:
                    val = (uint32_t{raw[3]} << 24) | (uint32_t{raw[2]} << 16) | (uint32_t{raw[1]} << 8) | raw[0];
                    break;
                case Op::Load64:
                    for (int i = 0; i < 8; ++i) val = (val << 8) | raw[i];
                    break;
                case Op::LoadRev64:
                    for (int i = 7; i >= 0; --i) val = (val << 8) | raw[i];
                    break;
                default: continue;
            }

            in.op = (in.type == Type::I64) ? Op::ConstI64 : Op::ConstI32;
            in.flags = 0;
            in.a = in.b = in.c = kNoValue;
            in.imm = val;
            MergeCodeRange(f.code, addr, addr + sz);
            ++folded;
        }
    }
    return folded;
}

}  // namespace poyo::ir
