// Unified IR optimization pipeline shared by Runtime on-demand compilation, background Precompile workers,
// and CLI tools (poyo_dump) so every entry point runs the exact same pass sequence and specialization order.
#pragma once

#include "ir/gqr_specialize.h"
#include "ir/ir.h"

#include <cstdint>

namespace poyo::ir {

// Reads one big-endian guest instruction word (already byte-swapped to host endianness) at `addr`.
using ReadGuestWordFn = bool (*)(void* user, uint32_t addr, uint32_t* outWord) noexcept;
using IsHookedPcFn = bool (*)(void* user, uint32_t pc);

struct PipelineContext {
    GqrAssumption gqr;
    SdaAssumption sda;
    ReadGuestWordFn readWord = nullptr;
    void* readUser = nullptr;
    IsHookedPcFn isHooked = nullptr;
    void* hookUser = nullptr;
};

struct PipelineResult {
    uint8_t rawGqrMask = 0;         // GQRs referenced by PsqLoad/PsqStore before specialization
    uint8_t rawSdaMask = 0;         // SDA regs (bit 0 = r2, bit 1 = r13) loaded before specialization
    uint32_t gqrSpecialized = 0;    // PsqLoad/PsqStore ops specialized to PsqLoadK/PsqStoreK
    uint32_t sdaSpecialized = 0;    // LoadReg(r2/r13) ops replaced with constants
    uint32_t deadCallStores = 0;    // StoreReg ops dropped by interprocedural dead-on-call DSE
};

// Recognizes 32-bit and 16-bit software byte-swap sequences built from Load32/GLoad32/Load16/GLoad16 and replaces
// them with LoadRev32/GLoadRev32/LoadRev16/GLoadRev16 at the source load's program point.
bool FoldBswapLoads(Function& f);

// Interprocedural dead-on-call StoreReg elimination: inspects the straight-line entry prefix (up to 16 instructions)
// of each unhooked direct Call/Exit target and drops caller StoreReg ops for registers unconditionally written before
// read by the callee. Merges the relied-upon target prefix range into `f.code` so code patches or hooks invalidate `f`.
uint32_t EliminateDeadCallStores(Function& f, ReadGuestWordFn readWord, void* readUser, IsHookedPcFn isHooked = nullptr,
                                 void* hookUser = nullptr) noexcept;

// Runs the full IR optimization pipeline, ending with FuseCompareBranches.
// Does not verify `f`; callers in Debug builds call ir::Verify(f).
PipelineResult RunPipeline(Function& f, const PipelineContext& ctx = {});

}  // namespace poyo::ir
