// Poyo AArch64 backend internals: the region compiler and the stub emitter (a64_compile.cpp, a64_stubs.cpp).
#pragma once

#include "backend/a64/a64_backend.h"
#include "backend/a64/a64_emitter.h"

#include <string>
#include <vector>

namespace poyo::a64 {

// Shared helper stubs (StubOffsets::helpers[...]).
enum HelperStub : uint32_t {
    // bl, w16 = the guest address, x17 = the value in host order (its low 1 / 2 / 4 / 8 bytes stored big-endian): a
    // complete store (PoyoThunkStore: both pages' policy, slow path, dirty marks). Preserves x0-x11, x19-x29 and
    // v0-v31 (whole); clobbers x12-x17, x30 and the flags.
    kStubStore1,
    kStubStore2,
    kStubStore4,
    kStubStore8,
    // bl, w16 = n: PoyoRtGqrWrite(state, n) (jit_abi.h "GQR table"); preserves what the store helper preserves.
    kStubGqrWrite,
    // Quantized loads / stores whose GQR is only known at run time (a64_psq_stubs.cpp), W=0 and W=1. Clobber x12-x17,
    // v27-v31 and the flags (x30: the bl); every allocatable register survives.
    //   load:  bl, w16 = canonical address, w17 = the GQR value -> v31 = the pair
    //   store: bl, w16 = guest address, w17 = the GQR value, v31 = the pair (the complete store, slow paths too)
    kStubPsqLoad0,
    kStubPsqLoad1,
    kStubPsqStore0,
    kStubPsqStore1,
    // b / br, w0 = a pc outside the fetchable range (jit_abi.h "fetch exit"): leave as HostExit Invalid at it.
    kStubFetchExit,
    // b / br, w0 = NPC: reset SP from kSlotResetSp, reload x30, then dispatch w0 (shared depth-guard reset tail).
    kStubReset,
    // b / br, w0 = NPC: reload x30 from [sp, #8] and dispatch w0 (shared return-mismatch / stale-call tail).
    kStubDispatch,
    // b / br, w0 = u32 exit reason: store reason into kSlotExitReason and exit to host as kStatusHostExit.
    kStubInterpExit,
    // bl, w16 = NaN/Inf single bits -> x16 = double bits (ConvertToDouble preserving sNaN). Clobbers x16, x17, x30.
    kStubSingleNaN,
    // bl, x16 = double bits, w17 = biased exp in [874, 896] -> w16 = single bits (denormalizing shift).
    // Clobbers x12, x14, x16, x17, x30.
    kStubDoubleToSingle,
    kStubCount
};
static_assert(kStubCount <= 16);

// Offsets inside the backend's data-arena constant block ([StubOffsets::constData, dataEnd)).
inline constexpr uint32_t kConstGqrTable = 0;        // 64 B (8 x {value, mask})
inline constexpr uint32_t kConstSdaTable = 64;       // 16 B (2 x {value, mask})
inline constexpr uint32_t kConstBit27 = 80;          // 16 B ({0x8000000, 0x8000000})
inline constexpr uint32_t kConstMaskF0 = 96;         // 16 B ({0xFFFFFFFFF0000000, 0xFFFFFFFFF0000000})
inline constexpr uint32_t kConstSignMask = 112;      // 16 B ({0x8000000000000000, 0x8000000000000000})
inline constexpr uint32_t kConstCrvTable = 128;      // 128 B (16 x int64_t isa::kCrvTable)
inline constexpr uint32_t kConstFrsqrteTable = 256;  // 256 B (32 x ApproxTableEntry)
inline constexpr uint32_t kConstFresTable = 512;     // 256 B (32 x ApproxTableEntry)
inline constexpr uint32_t kConstTotalBytes = 768;

// A position in emitted code that depends on where the code lands.
struct Patch {
    enum Kind : uint8_t {
        Adrp,          // ADRP at pos, LDRB / ADD with the low 12 bits at pos + 4; target = data arena + aux
        LinkSlotAdrp,  // ADRP at pos, LDR_X with (lo12 >> 3) at pos + 4; target = data arena + slot, reloc symbol = aux (canon)
        StubB26,       // B / BL at pos to code-arena offset aux
        HotToColdB26,  // B at pos (in hot code) to cold offset aux
        ColdToHotB26,  // B at pos (in cold code) to hot offset aux
    };
    Kind kind;
    uint32_t pos;
    uint32_t aux;
    bool cold = false;
    uint32_t slot = 0;  // LinkSlotAdrp: data-arena offset allocated by env.linkSlot
};

struct RegionCode {
    Emitter e;
    Emitter cold;
    std::vector<Patch> patches;
    bool rangeError = false;
};

// Emits one region into out.e (positions relative to its first word). `far`: long forms for every label branch.
bool CompileRegion(const ir::Function& f, const ir::Allocation& a, const backend::RegionEnv& env,
                   const A64Options& options, uint64_t codeCapacity, bool far, RegionCode& out, std::string* error);

// Emits the stubs (jit_abi.h order, compile stub first) into `e` as if placed at code-arena offset 0.
bool EmitStubCode(const backend::RuntimeSymbols& symbols, Emitter& e, backend::StubOffsets& out, std::string* error);
// The kStubPsq* helpers (a64_psq_stubs.cpp), appended at e's position; out.helpers[kStubStore*] must be set.
void EmitPsqStubs(Emitter& e, backend::StubOffsets& out);

}  // namespace poyo::a64
