// GQR specialization: quantized loads / stores (PsqLoad / PsqStore, whose GQR operand is a run-time value) become
// PsqLoadK / PsqStoreK (type and scale in the instruction) when the GQR's value is known at compile time, so the
// backends emit straight-line native code instead of a dispatch on the GQR.
//
// Two sources of a known value:
//   - an in-region constant (`li` / `lis` + `ori` then `mtspr GQRn`): always exact, no assumption;
//   - a LoadReg of GQRn (State's value) the runtime vouches for: the region then *assumes* State::gqr[n] equals the
//     runtime's current value and records that in Function::gqrMask / gqrAssumed. The runtime keeps the promise by
//     dropping the region whenever GQRn changes (runtime/gqr.cpp): compiled `mtspr GQRn` (its StoreReg of GQRn checks
//     the value against the runtime's table and calls into the runtime on a difference), the embedder writing State
//     (checked on every entry into compiled code and after every hook), IR stand-ins (same entry check). A region on
//     the host stack sees that through its validity byte when its call returns.
// So a LoadReg is only assumed where State's GQRn cannot have changed since the region was entered or its last call
// returned without the runtime noticing: a LoadReg at the start of a barrier-entry block (region entry, call
// continuation) before any barrier, or any LoadReg of a GQR the region never writes (no StoreReg of it). A LoadReg
// after a barrier in a region that writes GQRn is not (the region's own StoreReg before the barrier may have changed
// it, and nothing re-checks the validity byte after a barrier): those stay dynamic.
#pragma once

#include "ir/ir.h"

#include <cstdint>

namespace poyo::ir {

struct GqrAssumption {
    uint8_t usable = 0;      // bit n: value[n] may be assumed for State::gqr[n]
    uint32_t value[8] = {};
};

// Rewrites the eligible PsqLoad / PsqStore in place (their GQR operand left to dead-code elimination), sets
// f.gqrMask / f.gqrAssumed to the assumptions used (gqrMask may be 0: only constants, or nothing to do) and returns
// how many instructions it rewrote.
uint32_t SpecializeGqr(Function& f, const GqrAssumption& assume);

// The PsqLoadK / PsqStoreK immediate for a GQR value: (W) | (type << 1) | (scale << 4) from its load half (bits 16-18,
// 24-29) or store half (bits 0-2, 8-13).
constexpr uint64_t PsqKImm(uint32_t gqr, bool load, bool w) {
    const uint32_t half = load ? gqr >> 16 : gqr;
    return (w ? 1u : 0u) | ((half & 7u) << 1) | (((half >> 8) & 0x3Fu) << 4);
}

// Small-data-area base register specialization: bit 0 = r2 (_SDA2_BASE_), bit 1 = r13 (_SDA_BASE_).
// Tracked by the runtime with the exact same soundness invariant as GQRs (table check on StoreReg of r2/r13,
// entry/hook sync, region invalidation on change).
struct SdaAssumption {
    uint8_t usable = 0;      // bit 0: r2, bit 1: r13
    uint32_t value[2] = {};  // value[0] = r2, value[1] = r13
};

// Replaces entry-like LoadReg(Gpr2) / LoadReg(Gpr13) with ConstI32 when `assume` vouches for them, setting
// f.sdaMask / f.sdaAssumed to the assumptions actually used. Returns the number of LoadRegs specialized.
uint32_t SpecializeSda(Function& f, const SdaAssumption& assume);

// Constant-folds loads from constant guest RAM addresses within the PPC .sdata2 window [r2 - 0x8000, r2 + 0x8000)
// when r2 is assumed (f.sdaMask & 1), the addressed RAM is clean (no dirty bytes on the touched 4 KiB page(s) and not
// marked forbidden by `isPageForbidden`), and the folded word range is appended to `f.code` (sorted, non-overlapping,
// coalesced) so the runtime protects those words with kPolicyCode + codeMap + RecordMatches.
// `readBytes(user, guestAddr, dst, size)` reads `size` guest bytes (big-endian RAM) and returns true if all bytes lie
// in clean foldable RAM. Returns the number of loads folded.
using FoldReadFn = bool (*)(void* user, uint32_t guestAddr, uint8_t* dst, uint32_t size) noexcept;
uint32_t FoldReadOnlySda2(Function& f, FoldReadFn readBytes, void* user);

// Inserts word-aligned [start, end) into `ranges`, keeping it sorted, non-overlapping, and coalesced.
void MergeCodeRange(std::vector<CodeRange>& ranges, uint32_t start, uint32_t end);

}  // namespace poyo::ir
