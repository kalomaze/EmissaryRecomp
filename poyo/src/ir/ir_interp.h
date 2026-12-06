// IR interpreter: executes a Function on a State and a Bus. It is the executable meaning of the IR: frontend tests
// compare it with the reference interpreter, backend tests compare native code with it.
//
// Semantics: integer / CR ops as eval.h; memory through bus.h (Dcbz: 32 zero bytes at a & ~31 in one BusWriteBytes;
// Icbi / DcbFlush: bus.invalidate(a & ~31, 32)); FP and paired-single ops call the src/isa/fp.h functions (the host
// FP environment must match State::fpscr on entry, isa/fpenv.h; SyncFpEnv applies a new FPSCR); CallHelper calls the
// helpers.h function; Interp runs interp::Execute (or the hook in the options) and leaves as HostExit when it
// reports an exit reason. Every exit writes its destination to State::pc. A transfer (Exit*, Return, Call*) to a pc
// outside the fetchable range (mem/guest_map.h IsFetchable) is a HostExit with ExitReason::Invalid at that pc.
#pragma once

#include "ir/ir.h"
#include "mem/bus.h"
#include "poyo/state.h"

#include <cstdint>

namespace poyo::ir {

enum class IrExitKind : uint8_t {
    Exit,          // static target
    ExitIndirect,  // computed target
    Return,        // blr: target = the returned-to pc
    Call,          // target = callee, retPc, cont = continuation block (resume there once the callee returned)
    CallIndirect,
    HostExit,      // reason, target = pc
    StepLimit,     // IrInterpOptions::maxSteps instructions executed without leaving (State is mid-region)
};

struct IrResult {
    IrExitKind kind = IrExitKind::Exit;
    ExitReason reason = ExitReason::None;
    uint32_t target = 0;
    uint32_t retPc = 0;
    BlockId cont = kNoBlock;
    uint64_t steps = 0;  // IR instructions executed
};

using InterpHook = ExitReason (*)(State& s, const Bus& bus, uint32_t pc, uint32_t word) noexcept;

struct Allocation;
struct TargetRegs;

struct IrInterpOptions {
    InterpHook interp = nullptr;          // Op::Interp; nullptr = interp::Execute
    uint64_t maxSteps = uint64_t{1} << 26;
    // "Allocated" mode (regalloc.h): every value lives in its Location (simulated host registers and spill area,
    // poisoned on entry), instructions are skipped exactly as the backend contract says, phis run as the edge moves,
    // call ops poison the caller-saved registers and fused branches recompute their compare from its operands. Results
    // equal to the plain mode show the allocation (and the backend contract) preserve the semantics.
    const Allocation* allocation = nullptr;
    const TargetRegs* target = nullptr;   // required with `allocation`
    // Debugging: called on entry to every block (after its phis are assigned).
    void (*onBlock)(void* user, const Function& f, BlockId b, const State& s) = nullptr;
    void* onBlockUser = nullptr;
    // Op::RegionValid: whether the running region is still valid (poll: and no stop was requested). Null: always.
    bool (*valid)(void* user, bool poll) = nullptr;
    void* validUser = nullptr;
};

// Runs f starting at `start` (block 0 or a call continuation: a barrier-entry block, since only there does
// execution not depend on values computed earlier) until the region is left.
IrResult RunIr(const Function& f, State& s, const Bus& bus, BlockId start = 0, const IrInterpOptions& options = {});

// Runs f from its entry; on Call / CallIndirect sets State::pc to the callee and runs the reference interpreter until
// State::pc equals the return address (at most maxCalleeInstructions; then returns the call result), then resumes f at
// the continuation. Returns the first non-call exit (or StepLimit / an interpreter exit as HostExit).
IrResult RunIrWithCalls(const Function& f, State& s, const Bus& bus, uint64_t maxCalleeInstructions = 1u << 22,
                        const IrInterpOptions& options = {});

}  // namespace poyo::ir
