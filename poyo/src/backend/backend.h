// Poyo: the interface between the runtime and a native backend (x86-64: backend/x64, AArch64: backend/a64).
// The machine-level contract (pinned registers, frames, transfers, stubs) is src/runtime/jit_abi.h; the calls compiled
// code makes are backend/common/thunks.h. A backend is stateless apart from its configuration: Compile may run on
// any thread (one at a time per ExecMemory).
#pragma once

#include "ir/ir.h"
#include "ir/regalloc.h"
#include "mem/exec_memory.h"
#include "mem/layout.h"
#include "poyo/state.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace poyo::backend {

// Addresses of the runtime's C entry points, so backend tests can substitute their own (defaults: jit_abi.h).
struct RuntimeSymbols {
    uint32_t (*lookup)(State* s, uint32_t pc) noexcept = nullptr;  // PoyoRtLookup
    uint32_t (*hook)(State* s, uint32_t pc) noexcept = nullptr;    // PoyoRtHook (0 = guest return, else an offset)
    // PoyoRtHookFallback: cold fallback for a direct leaf-hook trampoline whose callback returned non-Return.
    uint32_t (*hookFallback)(State* s, uint32_t pc, uint32_t hookResult) noexcept = nullptr;
    // PoyoRtGqrWrite: a compiled StoreReg of GQRn wrote a value the GQR table says the runtime must hear about
    // (jit_abi.h "GQR table"). Null: the stubs skip the call (backend tests without a runtime).
    void (*gqrWrite)(State* s, uint32_t n) noexcept = nullptr;
    // Write-gather pipe guest address (EngineOptions::gatherPipeAddress; 0: none): shared store stubs append
    // computed-address stores matching this canonical address directly to the activation's pipe buffer.
    uint32_t gatherPipe = 0;
    // True for runtime engines (false for standalone backend unit tests that count slow-store callbacks): shared store
    // stubs return immediately without calling PoyoThunkStore when a store on a kPolicyCode-only RAM page matches RAM.
    bool skipUnchangedCodeStores = false;
};

// Offsets of the stubs EmitStubs wrote (jit_abi.h "Stubs"). compileStub is always 0.
struct StubOffsets {
    uint32_t compileStub = 0;
    uint32_t exitStub = 0;
    uint32_t sentinelStub = 0;
    uint32_t hookStub = 0;
    uint32_t hookMismatch = 0;     // inside hookStub: LR mismatch dispatch tail (used by direct leaf-hook stubs)
    uint32_t hookGo = 0;           // inside hookStub: nonzero offset continuation tail (used by direct leaf-hook stubs)
    uint32_t leafHookFallback = 0; // permanent fallback stub (< end) for leaf hooks returning non-Return
    uint32_t staleReturnStub = 0;  // where the runtime points rewritten host-return slots (jit_abi.h "Reclamation")
    uint32_t trampoline = 0;  // `uint32_t (*)(State*, uint8_t* mem, uint32_t entryOffset)` at Executable(trampoline)
    uint32_t end = 0;         // first byte after the stubs (ExecMemory::Reset(end) keeps them)
    // Exact sub-ranges around C++ calls in the stubs & trampoline (for host unwind tables: Win64 .pdata / ELF .eh_frame).
    uint32_t compileCallBegin = 0, compileCallEnd = 0;
    uint32_t hookCallBegin = 0, hookCallEnd = 0;
    uint32_t leafFallbackCallBegin = 0, leafFallbackCallEnd = 0;
    uint32_t storeCallBegin = 0, storeCallEnd = 0;
    uint32_t gqrCallBegin = 0, gqrCallEnd = 0;
    uint32_t helperFrameBytes = 0;
    uint32_t trampCallBegin = 0, trampEnd = 0;
    // Data arena: the backend's read-only constants (tables, masks; no data lives in code pages), allocated by
    // EmitStubs at [constData, dataEnd). Compile addresses them through RegionEnv::stubs; ResetData(dataEnd) keeps them.
    uint32_t constData = 0;
    uint32_t dataEnd = 0;
    // Backend-private helper stubs that compiled regions call or jump to on cold paths (shared store / FP fix-up /
    // dispatch tails, so each region does not carry its own copy). Code-arena offsets below `end`; meaning per
    // backend (x64: x64_internal.h HelperStub).
    uint32_t helpers[16] = {};
    // Data arena: the GQR table (jit_abi.h "GQR table"), inside [constData, dataEnd) so regions reach it like a
    // constant; unlike the constants the runtime rewrites it while code runs.
    uint32_t gqrTable = 0;
    // Data arena: the SDA base table (r2 at +0, r13 at +8; 2 x {u32 value, u32 mask}), same contract as gqrTable.
    uint32_t sdaTable = 0;
};

// What the runtime supplies for one region.
struct RegionEnv {
    ExecMemory* exec = nullptr;
    StubOffsets stubs;
    uint32_t validityData = 0;  // data-arena offset of the region's validity byte (nonzero = valid)
    // Guest address of the write-gather pipe (EngineOptions::gatherPipeAddress; 0: none): stores to it at a constant
    // address append to the pipe buffer inline (jit_abi.h "Write-gather pipe").
    uint32_t gatherPipe = 0;
    // Target code-arena capacity the emitted code must be valid for (0 = exec->codeCapacity()). Backends that choose
    // branch forms by arena size (AArch64: direct B/BL to stubs only for <= 128 MiB) consult this instead of
    // exec->codeCapacity(), so precompile workers can compile into small scratch arenas and still produce code valid
    // for relocation into the larger engine arena.
    uint64_t targetArenaCapacity = 0;
    // True for RunOriginal regions (a prologue stack-reset must not re-dispatch the hooked entry pc).
    bool isOriginal = false;
    // Per-target data-arena uint64_t link slot for direct calls (returns data-arena offset or ExecMemory::kNoSpace).
    // Null in standalone backend tests without a runtime (falls back to dispatch-table lookup).
    uint32_t (*linkSlot)(void* user, uint32_t canon) noexcept = nullptr;
    void* linkSlotUser = nullptr;
};

// Whether a store to constant guest address `address` is a gather-pipe store under `gatherPipe` (any view).
constexpr bool IsGatherPipeStore(uint32_t gatherPipe, uint32_t address) {
    return gatherPipe != 0 && ((address ^ gatherPipe) & layout::kWindowMask) == 0;
}

// Whether v is provably word aligned: a constant with its low two bits clear, or an And with one (the frontend's
// indirect targets, `& ~3`). Dispatch needs an aligned NPC (jit_abi.h), so a backend masks any other target.
inline bool WordAligned(const ir::Function& f, ir::ValueId v) {
    const auto aligned = [&](ir::ValueId c) {
        return c != ir::kNoValue && f.insts[c].op == ir::Op::ConstI32 && (f.insts[c].imm & 3) == 0;
    };
    const ir::Inst& in = f.insts[v];
    return aligned(v) || (in.op == ir::Op::And && (aligned(in.a) || aligned(in.b)));
}

// A position-dependent reference inside emitted code, for in-process relocation from a worker's scratch arena into the
// engine arena.
enum class RelocKind : uint8_t {
    CodeArenaRel32,  // a 32-bit field holding (code arena base + symbol - next), x86-64 RIP-relative
    DataArenaRel32,  // a 32-bit field relative to a data-arena address (validity byte or constant)
    LinkSlotRel32,   // a 32-bit field relative to the per-target data-arena uint64_t link slot (`symbol` = canonical pc)
    HotToColdRel32,  // a 32-bit RIP-relative branch in hot code targeting `symbol` bytes into cold code
    ColdToHotRel32,  // a 32-bit RIP-relative branch in cold code targeting `symbol` bytes into hot code
    A64Adrp,         // an AArch64 ADRP + ADD/LDRB pair targeting data-arena offset `symbol`
    A64Branch26,     // an AArch64 B/BL targeting code-arena offset `symbol`
    A64LinkSlotAdrp, // an AArch64 ADRP + LDR_X pair targeting per-target data-arena uint64_t link slot (`symbol` = canon)
    A64HotToColdB26, // an AArch64 B in hot code targeting `symbol` bytes into cold code
    A64ColdToHotB26, // an AArch64 B in cold code targeting `symbol` bytes into hot code
};
struct Reloc {
    uint32_t offset;        // from the start of the region's hot (cold == false) or cold (cold == true) code
    uint32_t symbol;        // meaning per kind (stub offset, data offset, canonical pc, hot/cold byte offset)
    RelocKind kind;
    bool cold = false;
    uint8_t nextDelta = 4;  // x64 RIP-relative: bytes from `offset` to the next instruction (4 + immBytes)
};

struct CompiledCode {
    uint32_t offset = 0;      // code-arena offset of the region's hot entry (the dispatch-table value)
    uint32_t size = 0;
    uint32_t coldOffset = 0;  // code-arena offset of the region's cold stubs (0 when coldSize == 0)
    uint32_t coldSize = 0;
    std::vector<Reloc> relocs;
};

class Backend {
public:
    virtual ~Backend() = default;
    // Registers the allocator may use (and how many spill bytes: jit_abi.h kSpillBytes).
    virtual const ir::TargetRegs& Target() const noexcept = 0;
    // Writes the stubs at the start of an empty (or just Reset) code arena; the compile stub must land at offset 0.
    virtual bool EmitStubs(ExecMemory& exec, const RuntimeSymbols& symbols, StubOffsets& out,
                           std::string* error) noexcept = 0;
    // Compiles a verified, allocated Function into the arena (allocating its own space; publishing it with
    // ExecMemory::Publish). Fails (false + error) only on arena exhaustion or an unsupported construct.
    virtual bool Compile(const ir::Function& f, const ir::Allocation& alloc, const RegionEnv& env, CompiledCode& out,
                         std::string* error) noexcept = 0;
    // Optional per-leaf-hook fast trampoline in `exec` (0 = not supported or arena full; caller falls back to
    // stubs.hookStub). Calls `fn(State&, user)` directly without entering Runtime::HookFromCode.
    virtual uint32_t EmitLeafHookStub(ExecMemory& exec, const StubOffsets& stubs, const void* fn, void* user,
                                      uint32_t pipeEmptyDelta, uint32_t* leafCursor = nullptr, uint32_t leafLimit = 0,
                                      uint32_t* outSize = nullptr) noexcept {
        (void)exec;
        (void)stubs;
        (void)fn;
        (void)user;
        (void)pipeEmptyDelta;
        (void)leafCursor;
        (void)leafLimit;
        (void)outSize;
        return 0;
    }
    // Name of backend-private helper stub `index` (for perf maps; null if unused).
    virtual const char* HelperStubName(size_t index) const noexcept {
        (void)index;
        return nullptr;
    }
};

std::unique_ptr<Backend> CreateX64Backend() noexcept;  // CPU features detected at run time (CPUID)
std::unique_ptr<Backend> CreateA64Backend() noexcept;

}  // namespace poyo::backend
