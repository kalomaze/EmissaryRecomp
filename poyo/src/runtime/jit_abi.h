// Poyo: the ABI between compiled code, the backends' runtime stubs and the C++ runtime. Both backends implement it
// exactly; the runtime relies on nothing else. Read DESIGN.md "Execution model" first.
//
// ---------------------------------------------------------------------------------------------------------------
// Pinned host registers (never allocated, valid everywhere in compiled code and stubs):
//
//   x86-64:   rbx = CTX  = (uint8_t*)&State + kCtxBias (0x80: GPRs at [rbx-0x80..], CR/LR/CTR/... with disp8)
//             r15 = MEM  = layout base (guest window at [r15 + canon], dispatch table at [r15 + canon - 1 GiB],
//                          policy / dirty / code map at [r15 + layout::k*Offset + ...])
//             rsp        = host stack, 16-byte aligned inside compiled code (see "Frames")
//   AArch64:  x27 = CTX  = &State (kCtxBias 0: unsigned scaled immediates reach the whole State)
//             x28 = MEM  = layout base
//             x25 = TBL  = MEM - 1 GiB (dispatch table base: entry for canonical c at [x25 + c], u32)
//             x26 = CODE = code arena RX base (dispatch targets are CODE + offset)
//             x18 never touched (platform register on macOS / Windows), x29 frame pointer kept valid for unwinders
//             and profilers (compiled code never changes it), x30 / sp as in "Frames".
//             (The AArch64 backend also pins x23 / x24 to the store-policy / dirty-map bases, set by its trampoline;
//             private to that backend: backend/a64/a64_backend.h.)
//
// NPC, the "next pc" register at every transfer through the dispatch table: x86-64 eax, AArch64 w0. It holds the
// guest pc being dispatched to (the compile / hook / sentinel stubs read it), always word aligned: the frontend masks
// indirect targets (`& ~3`), backends mask a target they cannot prove aligned, and the hook stub masks State::lr.
//
// ---------------------------------------------------------------------------------------------------------------
// Transfers. Every transfer of control between regions goes through the dispatch table, with every guest register
// in State (the IR stores them before every region-leaving terminator) and no host register live except NPC:
//
//   dispatch(pc):  NPC = pc; c = pc ^ 0x80000000; if c >= 0x20000000 (unsigned) leave as a fetch exit (below);
//                  off = u32 table[c]; target = CODE + off, then `jmp target` (an exit) or a guest call (below). off 0
//                  is the compile stub. For a fetchable pc c is its window offset, the canonical pc of every view.
//   fetch exit:    only [0x80000000, 0xA0000000) is fetchable (guest_map.h IsFetchable, Dolphin's boot IBATs); a
//                  dispatch anywhere else leaves compiled code as a HostExit with ExitReason::Invalid and State::pc =
//                  NPC (a backend helper stub: exit reason, State::pc, status kStatusHostExit, exit stub). A direct
//                  transfer (Exit / Call with a constant target) to such a pc is that HostExit at compile time.
//                  x86-64: lea ecx, [rax - 0x80000000]; cmp ecx, 0x20000000; jae fetch_exit.
//                  AArch64: eor w16, w0, #0x80000000; tst w16, #0xE0000000; b.ne fetch_exit.
//
// Frames (the host return stack mirrors guest calls, Dolphin's BLR optimization). Inside compiled code the host stack
// is a sequence of 16-byte guest frames, each { guest return pc (u32 in the low half of the first 8 bytes), host
// return address }:
//   x86-64 call:   cmp rsp, [CTX + kStackLimit]; jbe reset_call   (cold, see below)
//                  push imm32 retpc (sign-extended; only the low 32 bits are compared)
//                  call target                                    (frame = [rsp] host return, [rsp+8] retpc)
//          return: cmp eax(LR), dword [rsp+8]; jne mismatch; ret 8
//   AArch64 call:  ldr x16, [CTX, #kStackLimit]; cmp sp, x16; b.ls reset_call
//                  str x17(retpc), [sp, #-16]!; blr target        (frame = [sp] retpc, [sp+8] host return)
//          entry:  every region and every stub that may be entered by a call starts with `str x30, [sp, #8]`
//          return: ldp x17, x30, [sp]; cmp w17, wLR; b.ne mismatch; add sp, sp, #16; ret
//          x30 invariant: at every transfer x30 holds the current frame's host return address (reload it with
//          `ldr x30, [sp, #8]` before an exit if the region made a call since its entry).
//   mismatch:      dispatch(LR) as an exit (the stale frame stays; the depth guard eventually resets it).
//   reset_call:    sp = [CTX + kResetSp] (the bottom guest frame, the trampoline's sentinel frame), then dispatch(target)
//                  as an exit. The callee's return will mismatch and dispatch to its LR (= retpc): correct, slower.
//   After a call returns into the caller (the continuation block), the caller checks its validity byte
//   (data arena, RegionEnv::validityData): 0 means the region was invalidated while it was on the stack, so it
//   dispatches to the return pc instead of continuing.
//
// ---------------------------------------------------------------------------------------------------------------
// Stubs each backend emits once into the code arena (EmitStubs), in this order, the compile stub at offset 0:
//   compile stub   (offset 0) entered by jump or call with NPC = pc: stores sp to [CTX + kSlotFrameSp] (after
//                  AArch64's entry store of x30), calls PoyoRtLookup(state, pc), which returns the code offset to
//                  continue at (compiling if needed), and jumps there with the stack exactly as found and NPC = pc
//                  again (AArch64: x30 reloaded from [sp, #8], never kept in a register across the call: the runtime
//                  may rewrite that slot, see "Reclamation"); when the offset is the exit stub's, it jumps there with
//                  the status register = kStatusStop instead. Never returns.
//   exit stub      leaves compiled code: sp = [CTX + kExitSp], restore the trampoline's callee-saved registers, return
//                  from the trampoline with the status in the return register (x86-64 eax, AArch64 w0).
//   sentinel stub  dispatch target of kSentinelPc (the runtime points the table entry at it): exit with kStatusReturned.
//   hook stub      dispatch target of every hooked pc, entered by jump or call with NPC = pc: stores sp to
//                  [CTX + kSlotFrameSp] as the compile stub does, calls PoyoRtHook(state, pc). Result 0 = do a guest
//                  return (the `return` sequence above with LR from State, frame and host return read from memory);
//                  otherwise a code offset to continue at, exactly as the compile stub continues: stack as found,
//                  NPC = State::pc (the runtime sets it), AArch64 x30 reloaded from [sp, #8], and the exit stub's
//                  offset means status kStatusStop (the runtime records why: hook exit, stop, IR fallback).
//   stale-return stub  StubOffsets::staleReturnStub: entered by a guest return's `ret` (frame popped, NPC = the return
//                  pc) through a host-return slot the runtime rewrote (see "Reclamation"); does what a continuation
//                  does when its validity byte reads 0: dispatch(NPC) as an exit (AArch64: x30 = [sp, #8] first).
//   trampoline     `uint32_t enter(State* s, uint8_t* mem, uint32_t entryOffset)` with the host C calling convention
//                  (SysV / Win64 / AAPCS64): saves the callee-saved registers (Win64: xmm6-15 too), sets the pinned
//                  registers, stores [CTX + kExitSp], makes the sentinel frame (retpc kSentinelPc) with a host call
//                  into CODE + entryOffset, stores [CTX + kResetSp] = sp of that frame as the callee sees it. A
//                  matching return to the sentinel lands back in the trampoline, which returns kStatusReturned.
//                  The host floating-point environment is set by the C++ caller (isa::FpEnvScope), not here.
//                  The runtime enters the trampoline only at region code (never at a stub), so NPC at that call is
//                  unspecified (x86-64 loads State::pc, which the runtime sets to the entry pc).
//
// ---------------------------------------------------------------------------------------------------------------
// Reclamation (code memory reuse while compiled frames exist on host stacks, also suspended ones: a guest fiber
// switched away inside a hook keeps its frames on its own host stack).
//   Frame invariant: between a trampoline's sentinel frame (sp = [CTX + kResetSp] as the trampoline left it) and the
//   topmost guest frame, a compiled activation's host stack holds only 16-byte guest frames (Frames above), so it is
//   walkable: kFrameHostReturn is the host-return slot's offset in a frame.
//   C++ boundaries: PoyoRtLookup (compile stub) and PoyoRtHook (hook stub) are the only calls from compiled code into
//   the runtime at which code memory may be reused or the guest may switch fibers. Their stubs store the topmost
//   frame's sp in [CTX + kSlotFrameSp] first; while the runtime is inside them (and inside the hook they run) that
//   activation's frames are not touched by its thread, and every host-return slot is read back from memory after
//   the call (x86-64 `ret` reads it; AArch64 stubs reload x30 from [sp, #8], so nothing holds a stale copy in a
//   register that a later `str x30, [sp, #8]` would write back).
//   Reuse: the runtime first brings every activation of every host thread to a boundary (or out of compiled code):
//   a stop request that threads honour at their next boundary, with acquire / release ordering through the engine
//   lock. Then, for every activation, it rewrites each host-return slot in [topmost sp, sentinel sp) that points into
//   region code (code arena offsets >= StubOffsets::end) to the stale-return stub, and resets the arenas. A frame
//   whose region was dropped thus returns through dispatch, as if its validity byte had read 0. Stubs (and the
//   trampoline's return in the sentinel frame) stay valid across resets. Other C++ calls from compiled code (thunks,
//   store helpers and the embedder's store handler behind them, GQR writes) are not boundaries: nothing may reuse code
//   memory or switch fibers inside them.
//
// ---------------------------------------------------------------------------------------------------------------
// Calls from compiled code into C++ (host C calling convention; Win64 needs 32 bytes of shadow space and the
// 16-byte alignment). All are noexcept; none unwinds through compiled frames. Arguments are passed as documented in
// backend/thunks.h; the runtime pointer and the Bus are found through State scratch slots (below).
//
// ---------------------------------------------------------------------------------------------------------------
// GQR table (StubOffsets::gqrTable, data arena, 8 entries of {u32 value, u32 mask}, entry n at +8n). Regions may be
// compiled assuming GQR values (ir/gqr_specialize.h); the runtime keeps entry n = {the value it assumes for GQRn,
// 0xFFFFFFFF} while it tracks GQRn, {any, 0} otherwise. Every StoreReg of GQRn in compiled code, after storing value v
// to State, tests ((v ^ value) & mask) != 0 and then calls PoyoRtGqrWrite(state, n) (through a backend helper stub
// that preserves every allocatable register), which drops the regions that assumed the old value before the region
// goes on (its own later reads of GQRn are SSA values; a continuation after a call re-checks its validity byte).
//
// Write-gather pipe (EngineOptions::gatherPipeAddress, RegionEnv::gatherPipe): a store whose guest address is a
// compile-time constant equal to the pipe's (canonically) appends inline to the activation's pipe buffer, through two
// State scratch slots the runtime sets at every Run / Call entry (and restores after a nested one):
//   kSlotPipeCursor  host address of the buffer's next free byte;
//   kSlotPipeLimit   the last cursor value at which 8 more bytes still fit (buffer end - 8).
//   append(n bytes): if cursor > limit (unsigned) take the store's ordinary slow path (the store helper; the runtime
//                    drains the buffer there when the bytes do not fit, and routes the store into it); else write the
//                    big-endian bytes at cursor (host memory, any alignment) and cursor += n.
// With no buffer (feature off) the runtime keeps cursor = 1 > limit = 0, so the inline path always defers. The slots
// are State-relative, so compiled code holds no address of them (records stay portable) and every State, hence every
// host thread, has its own. Every other store to the pipe reaches the runtime's slow path, which appends to the same
// buffer: the bytes keep program order whichever path each store took.
//
// State::scratch layout (u64 slots; byte offset from &State = offsetof(State, scratch) + 8 * slot):
#pragma once

#include "mem/guest_map.h"
#include "poyo/state.h"

#include <cstddef>
#include <cstdint>

namespace poyo::abi {

inline constexpr int32_t kCtxBiasX64 = 0x80;
inline constexpr int32_t kCtxBiasA64 = 0;

enum ScratchSlot : uint32_t {
    kSlotRuntime = 0,     // the runtime's per-activation context (rt::Entry*, opaque to compiled code)
    kSlotBus = 1,         // const Bus*
    kSlotExitSp = 2,      // host sp the exit stub restores (set by the trampoline)
    kSlotResetSp = 3,     // host sp of the sentinel frame (depth-guard reset)
    kSlotStackLimit = 4,  // a guest call with sp <= this resets the host return stack
    kSlotExitReason = 5,  // ir::ExitReason of a HostExit (low 8 bits)
    kSlotFlags = 6,       // bit 0: the current region was invalidated by its own store (informational)
    kSlotFrameSp = 7,     // sp of the topmost guest frame, stored by the compile / hook stub before calling the runtime
    kSlotThunkArgs = 8,   // 8 slots (64 bytes): Pair arguments / result of FP thunks (thunks.h)
    kSlotPipeCursor = 16, // gather pipe: next free byte of the activation's buffer (see "Write-gather pipe")
    kSlotPipeLimit = 17,  // gather pipe: buffer end - 8 (cursor > limit: take the slow path)
    kSlotTempInt = 18,    // 4 slots (32 bytes): x64 dynamic temp / edge-scratch spill slots when all GPRs are live
    kSlotTempVec = 22,    // 8 slots (64 bytes, 16-aligned): x64 dynamic temp / edge-scratch spill slots for XMMs
    kSlotSpill = 30,      // spill area to the end of scratch (16-aligned)
};
inline constexpr uint32_t kScratchSlots = sizeof(State::scratch) / 8;
inline constexpr uint32_t kSpillBytes = (kScratchSlots - kSlotSpill) * 8;

constexpr uint32_t ScratchOffset(uint32_t slot) { return static_cast<uint32_t>(offsetof(State, scratch)) + 8 * slot; }

// Exit statuses returned by the trampoline.
inline constexpr uint32_t kStatusReturned = 0;   // the guest returned to the sentinel (a completed Call)
inline constexpr uint32_t kStatusHostExit = 1;   // ir::ExitReason in kSlotExitReason, State::pc as documented in ir.h
inline constexpr uint32_t kStatusStop = 3;       // the runtime asked to leave (PoyoRtLookup / PoyoRtHook returned the
                                                 // exit stub; the runtime knows why: stop, hook exit, IR fallback ...)

// Offset of the host-return slot in a guest frame ("Frames"): x86-64 [sp] host return, [sp + 8] retpc; AArch64 [sp]
// retpc, [sp + 8] host return.
inline constexpr uint32_t kFrameHostReturnX64 = 0;
inline constexpr uint32_t kFrameHostReturnA64 = 8;
inline constexpr uint32_t kFrameBytes = 16;

// A guest address that is never code: the return address of the trampoline's frame. Its table entry is the sentinel
// stub. It is fetchable (so a dispatch to it reaches its table entry like any other, with no special case on the
// fetch-exit path) and its canonical address 0x1FFFFFFC (layout::kSentinelOffset) is backed by no bank.
inline constexpr uint32_t kSentinelPc = guest::kFetchBase + layout::kSentinelOffset;
static_assert(kSentinelPc == 0x9FFFFFFCu && guest::IsFetchable(kSentinelPc) && !guest::IsRam(kSentinelPc));

}  // namespace poyo::abi

// The runtime's C entry points that stubs and compiled code call (defined in src/runtime; backend unit tests may
// provide their own through backend::RuntimeSymbols instead of linking the runtime).
extern "C" {
// Code offset to continue at for guest pc `pc` (compiles on demand; the exit stub's offset to stop).
uint32_t PoyoRtLookup(poyo::State* s, uint32_t pc) noexcept;
// Runs the hook registered at `pc`. 0: do a guest return; otherwise the code offset to continue at with
// NPC = State::pc (the exit stub's offset to leave).
uint32_t PoyoRtHook(poyo::State* s, uint32_t pc) noexcept;
// Cold fallback for a direct leaf-hook trampoline whose callback returned a non-Return HookResult.
uint32_t PoyoRtHookFallback(poyo::State* s, uint32_t pc, uint32_t hookResult) noexcept;
// State::gqr[n] was just written with a value the GQR table flags (see "GQR table"). Returns to the caller.
void PoyoRtGqrWrite(poyo::State* s, uint32_t n) noexcept;
}
