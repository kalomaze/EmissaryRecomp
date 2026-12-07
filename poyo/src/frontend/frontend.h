// Poyo frontend: region discovery and PPC -> IR lowering. The runtime's compile pipeline is
//   BuildRegion -> ir::RunDefaultPasses -> ir::FuseCompareBranches -> ir::Allocate(backend.Target()) -> backend.Compile
// and the IR interpreter runs the same Function when no native backend is available.
//
// Region shape (deterministic: a function of entryPc, the words read and the options only):
//   - From entryPc, straight-line code is followed through conditional branches (their targets are queued) and calls
//     (bl / bcl / blrl / bctrl and conditional forms end an IR block with Call / CallIndirect; the continuation at
//     pc + 4 stays in the region). An unconditional non-linking `b` (or `bc` always) is followed when its target lies
//     in [entryPc, entryPc + followWindow).
//   - `blr` -> Return(LR & ~3), `bctr` -> ExitIndirect(CTR & ~3) (conditional forms branch to a block holding them),
//     `sc` -> HostExit(Syscall, pc + 4), `rfi` -> Interp (the interpreter's exit, State::pc = SRR0), a trap that is
//     always taken -> HostExit(Trap, pc) (conditional traps branch to one), an undecodable word -> HostExit(Invalid).
//   - Block leaders are capped at maxBlocks and decoded words at maxInstructions; an edge to a pc that is not a
//     decoded leader leaves with Exit(pc). Any edge to a decoded leader is a Jump (loops), whatever kind of branch it
//     came from. `bl` to pc + 4 (the "get pc" idiom) only writes LR.
//   - A pc that cannot be fetched (mem/guest_map.h IsFetchable: outside [0x80000000, 0xA0000000)) is never decoded,
//     the entry included: edges to it are Exits, which the IR defines as Invalid exits at that pc (ir.h terminators).
//   - Small-leaf inlining: a `bl target` whose target is a small leaf (at most inlineMaxInstructions words, reached
//     from target through straight-line code and direct branches, ending in blr / conditional blr; no call, no write
//     of LR, no bctr, no instruction that leaves compiled code (sc, rfi, traps, invalid words, Interp fallbacks), and
//     not hooked) is lowered in place: LR = the return address (guest-visible), the callee's code, its blr a jump to
//     the continuation (LR provably still holds it). The callee's words join the region's code ranges (a store to
//     them invalidates the caller). The region's own entry is never inlined (recursion). The region's shape then
//     depends on entryPc, the words, the options and which callees are hooked; a region built while a callee was not
//     hooked must be dropped when a hook is set there (the runtime invalidates the hooked word, which the code map
//     covers) and is not installed from staging while one is (Runtime::InstallLocked).
//   - Hook boundaries: a hooked pc other than entryPc is never decoded, so every edge to it (fall-through, branch,
//     call continuation) is an Exit and the hook fires through dispatch; a callee containing a hooked word is not
//     inlined. When entryPc itself is hooked (the region the runtime runs for HookResult::RunOriginal) its words are
//     decoded but every edge back to entryPc is an Exit too (the hook fires again). So the shape also depends on
//     which decoded pcs are hooked: SetHook drops the regions that decoded the word (code map), and the runtime never
//     installs a staged region whose words include a hooked pc.
// Instructions without native lowering become Op::Interp (one instruction in the reference interpreter).
#pragma once

#include "ir/ir.h"
#include "mem/bus.h"

#include <cstdint>
#include <string>
#include <vector>

namespace poyo::frontend {

struct RegionOptions {
    uint32_t maxInstructions = 4096;  // decoded words per region; beyond it the region exits to the next pc
    uint32_t maxBlocks = 512;         // block leaders (IR blocks for conditional exits / traps / calls come on top)
    uint32_t followWindow = 0x10000;  // an unconditional non-linking `b` is followed into the region when its target
                                      // lies within [entryPc, entryPc + followWindow); otherwise it is an Exit
    uint32_t inlineMaxInstructions = 16;  // inlining: callee words at most (0: no inlining; straight-line leaves allow headroom)
    bool mapLowBranchesToMem1 = false;    // alias direct branches targeting [0, MEM1) into 0x80000000.. (Wii IBAT1 mod code)
    bool pollLoops = false;               // every branch back into the region polls for a stop (EngineOptions::pollLoops)
    bool idleExit = false;                // a branch to itself exits as ExitReason::Idle (EngineOptions::idleExit)
    bool fpUnavailable = false;           // FP instructions check MSR[FP] (EngineOptions::fpUnavailable)
    // Whether a hook is registered at pc: a region boundary, never inlined (see "Hook boundaries"). Null: no hooks.
    // Called during BuildRegion / DiscoverRegion only (the runtime calls them under its lock, or with a private copy of
    // the hook set).
    bool (*isHooked)(void* user, uint32_t pc) = nullptr;
    void* hookUser = nullptr;
    // Set: inline exactly at these call pcs (RegionShape::inlinedCalls of an earlier DiscoverRegion of the same words,
    // e.g. taken under a lock), without probing any other callee or consulting isHooked. A build from a snapshot of
    // the region's words only (precompile workers) then reads nothing else.
    const std::vector<uint32_t>* inlineSites = nullptr;
};

// Debug statistics of one BuildRegion (optional out-parameter).
inline constexpr uint32_t kStatOpcodes = 256;  // >= isa::kOpcodeCount (static_assert in the implementation)
struct RegionStats {
    uint32_t instructions = 0;     // decoded words
    uint32_t leaders = 0;          // block leaders (guest-level blocks)
    uint32_t blocks = 0;           // IR blocks in the Function
    uint32_t interpFallbacks = 0;  // Op::Interp emitted
    uint32_t inlinedCalls = 0;     // `bl`s lowered in place (small-leaf inlining)
    uint32_t inlinedWords = 0;     // callee words they added
    uint32_t interpByOpcode[kStatOpcodes] = {};  // indexed by isa::Opcode
};

// Reads guest code through `bus` (never writes), discovers the region at `entryPc` and lowers it. An undecodable
// word becomes HostExit(Invalid). Returns false only if no region can be built at all (entryPc unaligned).
bool BuildRegion(const Bus& bus, uint32_t entryPc, const RegionOptions& options, ir::Function& out,
                 std::string* error = nullptr, RegionStats* stats = nullptr);

// The shape of a region without its lowering (used by precompile workers to snapshot guest code under mutex_):
// exactly the Function::code ranges that BuildRegion would produce for the same bus contents, entryPc and options,
// plus the words it decoded (range by range, ascending pc).
struct RegionShape {
    std::vector<ir::CodeRange> code;
    std::vector<uint32_t> words;
    std::vector<uint32_t> inlinedCalls;  // pcs of the `bl`s inlined (RegionOptions::inlineSites)
};
bool DiscoverRegion(const Bus& bus, uint32_t entryPc, const RegionOptions& options, RegionShape& out,
                    std::string* error = nullptr);

// Whether `word` is lowered to native IR (false: it becomes an Op::Interp fallback). Branches, sc, traps and invalid
// words count as native (they are control flow); rfi is an Interp fallback.
bool LowersNatively(uint32_t word);

}  // namespace poyo::frontend
