// Poyo runtime: in-process relocation and guest-word validation for staged precompiled regions (portable.h).
#include "runtime/portable.h"

#include "base/base.h"
#include "base/hash.h"
#include "mem/guest_map.h"

#include <cstring>

namespace poyo::rt {
namespace {

uint32_t Get32(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
void Put32(uint8_t* p, uint32_t v) noexcept { std::memcpy(p, &v, 4); }

constexpr uint32_t kAdrpMask = (3u << 29) | (0x7FFFFu << 5);
constexpr uint32_t kImm12Mask = 0xFFFu << 10;
constexpr uint32_t kImm26Mask = 0x03FFFFFFu;

bool Fail(std::string* why, const char* text) noexcept {
    if (why) *why = text;
    return false;
}

#if POYO_HOST_X64
constexpr bool kX64 = true;
#else
constexpr bool kX64 = false;
#endif

bool ResolveDataOffset(uint32_t symbol, uint32_t scratchValidity, const Placement& at, uint32_t& out) noexcept {
    if (symbol == scratchValidity) {
        out = at.validity;
        return true;
    }
    if (symbol >= at.stubs.constData && symbol < at.stubs.dataEnd) {
        out = symbol;
        return true;
    }
    return false;
}

bool Apply(uint8_t* hotBytes, uint32_t hotSize, uint8_t* coldBytes, uint32_t coldSize, const StagedCode& code,
           const Placement& at, uint32_t hotOffset, uint32_t coldOffset, std::string* why, bool* full) noexcept {
    const ExecMemory& ex = *at.exec;
    const int64_t rx = static_cast<int64_t>(reinterpret_cast<intptr_t>(ex.codeBase()));
    const int64_t data = static_cast<int64_t>(reinterpret_cast<intptr_t>(ex.dataBase()));

    const auto patchRel32 = [&](uint8_t* bytes, uint32_t size, uint32_t bufOffset, const backend::Reloc& r,
                                int64_t target) noexcept -> bool {
        if (!kX64) return Fail(why, "x86-64 relocation on another host");
        if (r.nextDelta < 4 || r.offset > size || size - r.offset < r.nextDelta)
            return Fail(why, "rel32 relocation out of the code");
        const int64_t d = target - (rx + bufOffset + r.offset + r.nextDelta);
        if (d != static_cast<int32_t>(d)) return Fail(why, "rel32 out of reach");
        Put32(bytes + r.offset, static_cast<uint32_t>(static_cast<int32_t>(d)));
        return true;
    };

    for (const backend::Reloc& r : code.relocs) {
        if (r.cold && coldSize == 0) return Fail(why, "cold relocation without cold bytes");
        uint8_t* bytes = r.cold ? coldBytes : hotBytes;
        const uint32_t size = r.cold ? coldSize : hotSize;
        const uint32_t offset = r.cold ? coldOffset : hotOffset;
        switch (r.kind) {
            case backend::RelocKind::CodeArenaRel32:
                if (r.symbol >= at.stubs.end) return Fail(why, "stub target past the stubs");
                if (!patchRel32(bytes, size, offset, r, rx + r.symbol)) return false;
                break;
            case backend::RelocKind::DataArenaRel32: {
                uint32_t dataOff = 0;
                if (!ResolveDataOffset(r.symbol, code.scratchValidity, at, dataOff))
                    return Fail(why, "data reference outside constants / validity");
                if (!patchRel32(bytes, size, offset, r, data + dataOff)) return false;
                break;
            }
            case backend::RelocKind::LinkSlotRel32: {
                if (!at.linkSlot) return Fail(why, "link slot callback missing");
                if (r.symbol >= layout::kWindowSize || (r.symbol & 3u) != 0 || guest::Canonical(r.symbol) != r.symbol)
                    return Fail(why, "bad link slot target");
                const uint32_t slot = at.linkSlot(at.linkSlotUser, r.symbol);
                if (slot == ExecMemory::kNoSpace) {
                    if (full) *full = true;
                    return Fail(why, "data arena full");
                }
                if (!patchRel32(bytes, size, offset, r, data + slot)) return false;
                break;
            }
            case backend::RelocKind::HotToColdRel32:
                if (r.cold || coldSize == 0 || r.symbol > coldSize) return Fail(why, "cold target out of cold bytes");
                if (!patchRel32(hotBytes, hotSize, hotOffset, r, rx + coldOffset + r.symbol)) return false;
                break;
            case backend::RelocKind::ColdToHotRel32:
                if (!r.cold || coldSize == 0 || r.symbol > hotSize) return Fail(why, "hot target out of hot bytes");
                if (!patchRel32(coldBytes, coldSize, coldOffset, r, rx + hotOffset + r.symbol)) return false;
                break;
            case backend::RelocKind::A64Adrp: {
                if (kX64) return Fail(why, "AArch64 relocation on another host");
                if ((r.offset & 3u) || r.offset > size || size - r.offset < 8)
                    return Fail(why, "AArch64 adrp relocation out of bounds");
                uint32_t dataOff = 0;
                if (!ResolveDataOffset(r.symbol, code.scratchValidity, at, dataOff))
                    return Fail(why, "data reference outside constants / validity");
                const int64_t target = data + dataOff;
                const int64_t here = rx + offset + r.offset;
                const int64_t pages = (target >> 12) - (here >> 12);
                if (pages < -(int64_t{1} << 20) || pages >= (int64_t{1} << 20)) return Fail(why, "adrp out of reach");
                const uint32_t v = static_cast<uint32_t>(pages);
                uint8_t* f = bytes + r.offset;
                Put32(f, (Get32(f) & ~kAdrpMask) | ((v & 3u) << 29) | (((v >> 2) & 0x7FFFFu) << 5));
                Put32(f + 4, (Get32(f + 4) & ~kImm12Mask) | (static_cast<uint32_t>(target & 0xFFF) << 10));
                break;
            }
            case backend::RelocKind::A64Branch26: {
                if (kX64) return Fail(why, "AArch64 relocation on another host");
                if ((r.offset & 3u) || r.offset > size || size - r.offset < 4)
                    return Fail(why, "AArch64 branch relocation out of bounds");
                if (r.symbol >= at.stubs.end) return Fail(why, "branch target past the stubs");
                const int64_t target = rx + r.symbol;
                const int64_t here = rx + offset + r.offset;
                const int64_t delta = target - here;
                if ((delta & 3) || delta < -(int64_t{1} << 27) || delta >= (int64_t{1} << 27))
                    return Fail(why, "branch out of reach");
                uint8_t* f = bytes + r.offset;
                Put32(f, (Get32(f) & ~kImm26Mask) | (static_cast<uint32_t>(delta >> 2) & kImm26Mask));
                break;
            }
            case backend::RelocKind::A64LinkSlotAdrp: {
                if (kX64) return Fail(why, "AArch64 relocation on another host");
                if ((r.offset & 3u) || r.offset > size || size - r.offset < 8)
                    return Fail(why, "AArch64 link-slot adrp relocation out of bounds");
                if (!at.linkSlot) return Fail(why, "link slot callback missing");
                if (r.symbol >= layout::kWindowSize || (r.symbol & 3u) != 0 || guest::Canonical(r.symbol) != r.symbol)
                    return Fail(why, "bad link slot target");
                const uint32_t slot = at.linkSlot(at.linkSlotUser, r.symbol);
                if (slot == ExecMemory::kNoSpace) {
                    if (full) *full = true;
                    return Fail(why, "data arena full");
                }
                if ((slot & 7u) != 0) return Fail(why, "AArch64 link slot misaligned");
                const int64_t target = data + slot;
                const int64_t here = rx + offset + r.offset;
                const int64_t pages = (target >> 12) - (here >> 12);
                if (pages < -(int64_t{1} << 20) || pages >= (int64_t{1} << 20)) return Fail(why, "adrp out of reach");
                const uint32_t v = static_cast<uint32_t>(pages);
                uint8_t* f = bytes + r.offset;
                Put32(f, (Get32(f) & ~kAdrpMask) | ((v & 3u) << 29) | (((v >> 2) & 0x7FFFFu) << 5));
                Put32(f + 4, (Get32(f + 4) & ~kImm12Mask) | (static_cast<uint32_t>((target & 0xFFF) >> 3) << 10));
                break;
            }
            case backend::RelocKind::A64HotToColdB26: {
                if (kX64) return Fail(why, "AArch64 relocation on another host");
                if (r.cold || coldSize == 0 || r.symbol > coldSize || (r.symbol & 3u))
                    return Fail(why, "cold target out of cold bytes");
                if ((r.offset & 3u) || r.offset > hotSize || hotSize - r.offset < 4)
                    return Fail(why, "AArch64 hot-to-cold branch out of bounds");
                const int64_t delta = (rx + coldOffset + r.symbol) - (rx + hotOffset + r.offset);
                if ((delta & 3) || delta < -(int64_t{1} << 27) || delta >= (int64_t{1} << 27))
                    return Fail(why, "hot-to-cold branch out of reach");
                uint8_t* f = hotBytes + r.offset;
                Put32(f, (Get32(f) & ~kImm26Mask) | (static_cast<uint32_t>(delta >> 2) & kImm26Mask));
                break;
            }
            case backend::RelocKind::A64ColdToHotB26: {
                if (kX64) return Fail(why, "AArch64 relocation on another host");
                if (!r.cold || coldSize == 0 || r.symbol > hotSize || (r.symbol & 3u))
                    return Fail(why, "hot target out of hot bytes");
                if ((r.offset & 3u) || r.offset > coldSize || coldSize - r.offset < 4)
                    return Fail(why, "AArch64 cold-to-hot branch out of bounds");
                const int64_t delta = (rx + hotOffset + r.symbol) - (rx + coldOffset + r.offset);
                if ((delta & 3) || delta < -(int64_t{1} << 27) || delta >= (int64_t{1} << 27))
                    return Fail(why, "cold-to-hot branch out of reach");
                uint8_t* f = coldBytes + r.offset;
                Put32(f, (Get32(f) & ~kImm26Mask) | (static_cast<uint32_t>(delta >> 2) & kImm26Mask));
                break;
            }
            default: return Fail(why, "unknown relocation kind");
        }
    }
    return true;
}

}  // namespace

bool Place(const StagedCode& code, const Placement& at, uint32_t* offset, bool* full, std::string* why,
           uint32_t* coldOffset) noexcept {
    *full = false;
    const uint32_t size = static_cast<uint32_t>(code.bytes.size());
    const uint32_t coldSize = static_cast<uint32_t>(code.coldBytes.size());
    if (size == 0) return Fail(why, "empty code");
    ExecMemory& ex = *at.exec;
    const uint32_t off = ex.AllocCode(size, 16);
    if (off == ExecMemory::kNoSpace) {
        *full = true;
        return Fail(why, "code arena full");
    }
    uint32_t coldOff = 0;
    if (coldSize > 0) {
        coldOff = ex.AllocCold(coldSize, 16);
        if (coldOff == ExecMemory::kNoSpace) {
            *full = true;
            return Fail(why, "cold code arena full");
        }
    }
    // Copy and patch directly in the writable arena view (zero temporary heap allocations). Nothing can jump here
    // until pcMap_/dispatch_ are updated; a failed patch restores write-protect and leaves the bytes unpublished.
    ex.BeginWrite();
    uint8_t* hotDst = ex.Writable(off);
    std::memcpy(hotDst, code.bytes.data(), size);
    uint8_t* coldDst = coldSize > 0 ? ex.Writable(coldOff) : nullptr;
    if (coldSize > 0) std::memcpy(coldDst, code.coldBytes.data(), coldSize);
    if (!Apply(hotDst, size, coldDst, coldSize, code, at, off, coldOff, why, full)) {
        ex.EndWrite();
        return false;
    }
    ex.Publish(off, size);
    if (coldSize > 0) ex.Publish(coldOff, coldSize);
    *offset = off;
    if (coldOffset) *coldOffset = coldOff;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Guest code validation hashes

Hash128 HashRecordWords128(const Bus& bus, const std::vector<ir::CodeRange>& code) noexcept {
    Hasher h1(0), h2(kRecordHashSeed2);
    for (const ir::CodeRange& c : code) {
        for (uint32_t a = c.start; a != c.end; a += 4) {
            const uint32_t w = BusRead32(bus, a);
            h1.Add32(w);
            h2.Add32(w);
        }
    }
    return {h1.Finish(), h2.Finish()};
}

Hash128 HashHostWords128(const std::vector<uint32_t>& words) noexcept {
    Hasher h1(0), h2(kRecordHashSeed2);
    for (uint32_t w : words) {
        h1.Add32(w);
        h2.Add32(w);
    }
    return {h1.Finish(), h2.Finish()};
}

bool RecordMatches(const Bus& bus, const RegionRecord& r) noexcept {
    if (r.code.empty()) return false;
    bool entry = false;
    for (const ir::CodeRange& c : r.code) entry |= r.entryPc >= c.start && r.entryPc < c.end;
    if (!entry) return false;
    const Hash128 h = HashRecordWords128(bus, r.code);
    return h.h1 == r.codeHash && h.h2 == r.codeHash2;
}

}  // namespace poyo::rt
