// Poyo AArch64 backend: the runtime stubs of jit_abi.h ("Stubs"), emitted once at code-arena offset 0.
#include "backend/a64/a64_compile.h"

#include "backend/common/thunks.h"

#include "mem/guest_map.h"
#include "mem/layout.h"
#include "runtime/jit_abi.h"

#include <cstddef>

namespace poyo::a64 {
namespace {

constexpr uint32_t kOffExitSp = abi::ScratchOffset(abi::kSlotExitSp);
constexpr uint32_t kOffResetSp = abi::ScratchOffset(abi::kSlotResetSp);
constexpr uint32_t kOffLr = static_cast<uint32_t>(offsetof(State, lr));
constexpr uint32_t kOffPc = static_cast<uint32_t>(offsetof(State, pc));
constexpr uint32_t kOffFrameSp = abi::ScratchOffset(abi::kSlotFrameSp);
constexpr uint32_t kOffExitReason = abi::ScratchOffset(abi::kSlotExitReason);
constexpr uint32_t kOffPipeCursor = abi::ScratchOffset(abi::kSlotPipeCursor);
constexpr uint32_t kOffPipeLimit = abi::ScratchOffset(abi::kSlotPipeLimit);
// The trampoline's frame: x29/x30 at 0, x19..x28 at 16..95, d8..d15 at 96..159.
constexpr uint32_t kFrame = 160;

void Dispatch(Emitter& e, Label fetchExit) {
    // w16 = w0 ^ 0x80000000: top 3 bits clear iff w0 is fetchable (guest_map.h IsFetchable), and then its window
    // offset (w0 is word aligned: jit_abi.h NPC).
    e.EorImm(false, 16, kNpc, guest::kFetchBase);
    e.TstImm(false, 16, ~uint32_t{guest::kFetchSize - 1});
    e.BCond(Cond::NE, fetchExit);
    e.LdStReg(LS::LDR_W, 16, kTbl, 16);
    e.AddReg(true, 16, kCode, 16);
    e.Br(16);
}

}  // namespace

bool EmitStubCode(const backend::RuntimeSymbols& symbols, Emitter& e, backend::StubOffsets& out, std::string* error) {
    if (!symbols.lookup || !symbols.hook) {
        if (error) *error = "a64: RuntimeSymbols.lookup and .hook are required";
        return false;
    }
    e.Clear();
    const Label exitStub = e.NewLabel(), arenaStart = e.NewLabel(), fetchExit = e.NewLabel();
    e.Bind(arenaStart);

    // ---- compile stub (offset 0): NPC = pc; continue at PoyoRtLookup(state, pc) with the stack as found.
    out.compileStub = e.Pos();
    {
        e.LdSt(LS::STR_X, 30, SP, 8);  // may be entered by a guest call
        e.MovSp(16, SP);                // the topmost guest frame (jit_abi.h "Reclamation")
        e.LdSt(LS::STR_X, 16, kCtx, kOffFrameSp);
        e.Mov(false, 19, kNpc);         // x19: callee-saved, nothing is live at a dispatch
        e.Mov(true, 0, kCtx);
        e.Mov(false, 1, 19);
        e.MovImm64Fixed(16, reinterpret_cast<uint64_t>(symbols.lookup));
        e.Blr(16);
        e.LdSt(LS::LDR_X, 30, SP, 8);  // the frame's host return (x30 invariant)
        e.AddExt(true, 16, kCode, 0, Ext::UXTW);
        e.Mov(false, kNpc, 19);
        e.Adr(17, exitStub);
        e.CmpReg(true, 16, 17);
        const Label go = e.NewLabel();
        e.BCond(Cond::NE, go);
        e.Movz(false, kNpc, abi::kStatusStop);  // the runtime asked to stop
        e.Bind(go);
        e.Br(16);
    }

    // ---- exit stub: back to the trampoline's caller with the status in w0.
    out.exitStub = e.Pos();
    e.Bind(exitStub);
    {
        e.LdSt(LS::LDR_X, 16, kCtx, kOffExitSp);
        e.MovSp(SP, 16);
        e.LdStPair(LSP::LDP_X, 19, 20, SP, 16);
        e.LdStPair(LSP::LDP_X, 21, 22, SP, 32);
        e.LdStPair(LSP::LDP_X, 23, 24, SP, 48);
        e.LdStPair(LSP::LDP_X, 25, 26, SP, 64);
        e.LdStPair(LSP::LDP_X, 27, 28, SP, 80);
        e.LdStPair(LSP::LDP_D, 8, 9, SP, 96);
        e.LdStPair(LSP::LDP_D, 10, 11, SP, 112);
        e.LdStPair(LSP::LDP_D, 12, 13, SP, 128);
        e.LdStPair(LSP::LDP_D, 14, 15, SP, 144);
        e.LdStPair(LSP::LDP_X, 29, 30, SP, kFrame, Index::Post);
        e.Ret();
    }

    // ---- sentinel stub: the dispatch target of kSentinelPc.
    out.sentinelStub = e.Pos();
    e.Movz(false, 0, abi::kStatusReturned);
    e.B(exitStub);

    // ---- hook stub: PoyoRtHook(state, pc); 0 = guest return with LR from State, else continue at that offset with
    // NPC = State::pc (the exit stub's: status kStatusStop).
    out.hookStub = e.Pos();
    {
        e.LdSt(LS::STR_X, 30, SP, 8);
        e.MovSp(16, SP);
        e.LdSt(LS::STR_X, 16, kCtx, kOffFrameSp);
        e.Mov(false, 19, kNpc);
        e.Mov(true, 0, kCtx);
        e.Mov(false, 1, 19);
        e.MovImm64Fixed(16, reinterpret_cast<uint64_t>(symbols.hook));
        e.Blr(16);
        const Label go = e.NewLabel();
        e.Cbnz(false, 0, go);
        e.LdSt(LS::LDR_W, kNpc, kCtx, kOffLr);
        e.AndImm(false, kNpc, kNpc, ~uint32_t{3});  // the hook may leave any LR; NPC is word aligned (jit_abi.h)
        e.LdStPair(LSP::LDP_X, 17, 30, SP, 0);
        e.CmpReg(false, 17, kNpc);
        const Label mismatch = e.NewLabel();
        e.BCond(Cond::NE, mismatch);
        e.AddImm(true, SP, SP, 16);
        e.Ret();
        e.Bind(mismatch);
        out.hookMismatch = e.Pos();
        Dispatch(e, fetchExit);  // x30 = the frame's host return (loaded by the ldp)
        // Permanent fallback tail (< stubs.end) for direct leaf-hook trampolines whose callback returned non-Return.
        // Entered via branch from EmitLeafHookStub with w0 = hookResult (uint8_t), w19 = guest pc, and [sp, #8] = x30.
        if (symbols.hookFallback) {
            out.leafHookFallback = e.Pos();
            e.MovSp(16, SP);
            e.LdSt(LS::STR_X, 16, kCtx, kOffFrameSp);
            e.Mov(false, 2, 0);
            e.Mov(false, 1, 19);
            e.Mov(true, 0, kCtx);
            e.MovImm64Fixed(16, reinterpret_cast<uint64_t>(symbols.hookFallback));
            e.Blr(16);
            // Fall through directly into `go` with w0 = target offset (or exitStub).
        }
        e.Bind(go);
        out.hookGo = e.Pos();
        e.LdSt(LS::LDR_X, 30, SP, 8);  // the frame's host return, from memory (x30 invariant)
        e.AddExt(true, 16, kCode, 0, Ext::UXTW);
        e.LdSt(LS::LDR_W, kNpc, kCtx, kOffPc);
        e.Adr(17, exitStub);
        e.CmpReg(true, 16, 17);
        const Label jump = e.NewLabel();
        e.BCond(Cond::NE, jump);
        e.Movz(false, kNpc, abi::kStatusStop);
        e.Bind(jump);
        e.Br(16);
    }

    // ---- stale-return stub: entered by a guest return's `ret` with NPC = the return pc (jit_abi.h "Reclamation").
    out.staleReturnStub = e.Pos();
    e.LdSt(LS::LDR_X, 30, SP, 8);
    Dispatch(e, fetchExit);

    // ---- trampoline: uint32_t enter(State* s, uint8_t* mem, uint32_t entryOffset)
    out.trampoline = e.Pos();
    {
        e.LdStPair(LSP::STP_X, 29, 30, SP, -static_cast<int32_t>(kFrame), Index::Pre);
        e.MovSp(29, SP);
        e.LdStPair(LSP::STP_X, 19, 20, SP, 16);
        e.LdStPair(LSP::STP_X, 21, 22, SP, 32);
        e.LdStPair(LSP::STP_X, 23, 24, SP, 48);
        e.LdStPair(LSP::STP_X, 25, 26, SP, 64);
        e.LdStPair(LSP::STP_X, 27, 28, SP, 80);
        e.LdStPair(LSP::STP_D, 8, 9, SP, 96);
        e.LdStPair(LSP::STP_D, 10, 11, SP, 112);
        e.LdStPair(LSP::STP_D, 12, 13, SP, 128);
        e.LdStPair(LSP::STP_D, 14, 15, SP, 144);
        e.Mov(true, kCtx, 0);
        e.Mov(true, kMem, 1);
        e.MovImm64(16, layout::kWindowSize);
        e.SubReg(true, kTbl, kMem, 16);
        e.Adr(kCode, arenaStart);
        e.MovImm64(16, static_cast<uint64_t>(layout::kPolicyOffset));
        e.AddReg(true, kPol, kMem, 16);
        e.MovImm64(16, static_cast<uint64_t>(layout::kDirtyOffset));
        e.AddReg(true, kDirty, kMem, 16);
        e.MovSp(16, SP);
        e.LdSt(LS::STR_X, 16, kCtx, kOffExitSp);
        e.MovImm32(17, abi::kSentinelPc);
        e.LdStPre(LS::STR_X, 17, SP, -16);  // the sentinel frame
        e.MovSp(16, SP);
        e.LdSt(LS::STR_X, 16, kCtx, kOffResetSp);
        e.AddExt(true, 16, kCode, 2, Ext::UXTW);
        out.trampCallBegin = e.Pos();
        e.Blr(16);
        // A matching return to the sentinel frame (sp is the exit sp again).
        e.Movz(false, 0, abi::kStatusReturned);
        e.B(exitStub);
        out.trampEnd = e.Pos();
    }
    // ---- store helper (HelperStub kStubStore*): fast paths before register saves (computed gather-pipe,
    // misaligned plain-RAM within one 4 KiB page, and unchanged stores on kPolicyCode-only pages), else saves every
    // allocatable register (x0-x11, x30, v0-v27) and calls PoyoThunkStore.
    {
        const Label body = e.NewLabel();
        const uint32_t pipeCanon = symbols.gatherPipe ? (symbols.gatherPipe & layout::kWindowMask) : 0;
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t size = 1u << i;
            out.helpers[kStubStore1 + i] = e.Pos();
            const Label slowThis = e.NewLabel();
            if (symbols.gatherPipe != 0 || size > 1 || symbols.skipUnchangedCodeStores) {
                e.AndImm(false, 12, 16, layout::kWindowMask);
            }
            // 1. Computed-address write-gather pipe store: append big-endian bytes inline if buffer has room.
            if (symbols.gatherPipe != 0) {
                const Label notPipe = e.NewLabel();
                e.MovImm32(13, pipeCanon);
                e.CmpReg(false, 12, 13);
                e.BCond(Cond::NE, notPipe);
                e.LdSt(LS::LDR_X, 13, kCtx, kOffPipeCursor);
                e.LdSt(LS::LDR_X, 14, kCtx, kOffPipeLimit);
                e.CmpReg(true, 13, 14);
                e.BCond(Cond::HI, slowThis);
                switch (size) {
                    case 1: e.LdSt(LS::STRB, 17, 13, 0); break;
                    case 2:
                        e.Rev16(false, 14, 17);
                        e.LdSt(LS::STRH, 14, 13, 0);
                        break;
                    case 4:
                        e.Rev(false, 14, 17);
                        e.LdSt(LS::STR_W, 14, 13, 0);
                        break;
                    default:
                        e.Rev(true, 14, 17);
                        e.LdSt(LS::STR_X, 14, 13, 0);
                        break;
                }
                e.AddImm(true, 13, 13, size);
                e.LdSt(LS::STR_X, 13, kCtx, kOffPipeCursor);
                e.Ret();
                e.Bind(notPipe);
            }
            // 2. Misaligned plain-RAM store (size > 1, policy == 0, inside one 4 KiB page): hardware unaligned store +
            //    2 dirty bytes (covers 64-byte block crossing).
            if (size > 1) {
                const Label notMisaligned = e.NewLabel();
                e.AndImm(false, 13, 12, 0xFFFu);
                e.CmpImm(false, 13, 4096u - size);
                e.BCond(Cond::HI, notMisaligned);
                e.LsrImm(false, 13, 12, layout::kPolicyShift);
                e.LdStReg(LS::LDRB, 14, kPol, 13);
                e.Cbnz(false, 14, notMisaligned);
                switch (size) {
                    case 2:
                        e.Rev16(false, 14, 17);
                        e.LdStReg(LS::STRH, 14, kMem, 12);
                        break;
                    case 4:
                        e.Rev(false, 14, 17);
                        e.LdStReg(LS::STR_W, 14, kMem, 12);
                        break;
                    default:
                        e.Rev(true, 14, 17);
                        e.LdStReg(LS::STR_X, 14, kMem, 12);
                        break;
                }
                e.AddImm(false, 13, 12, size - 1);
                e.LsrImm(false, 12, 12, layout::kDirtyShift);
                e.LsrImm(false, 13, 13, layout::kDirtyShift);
                e.Movz(false, 14, 1);
                e.LdStReg(LS::STRB, 14, kDirty, 12);
                e.LdStReg(LS::STRB, 14, kDirty, 13);
                e.Ret();
                e.Bind(notMisaligned);
            }
            // 3. Unchanged RAM store on a kPolicyCode-only page (Gecko codehandlers rewriting identical patches):
            //    return immediately without saving registers or acquiring the runtime lock.
            if (symbols.skipUnchangedCodeStores) {
                if (size > 1) {
                    e.AndImm(false, 13, 12, 0xFFFu);
                    e.CmpImm(false, 13, 4096u - size);
                    e.BCond(Cond::HI, slowThis);
                }
                e.LsrImm(false, 13, 12, layout::kPolicyShift);
                e.LdStReg(LS::LDRB, 14, kPol, 13);
                e.CmpImm(false, 14, layout::kPolicyCode);
                e.BCond(Cond::NE, slowThis);
                switch (size) {
                    case 1:
                        e.LdStReg(LS::LDRB, 14, kMem, 12);
                        e.Uxtb(13, 17);
                        e.CmpReg(false, 14, 13);
                        break;
                    case 2:
                        e.LdStReg(LS::LDRH, 14, kMem, 12);
                        e.Rev16(false, 13, 17);
                        e.Uxth(13, 13);
                        e.CmpReg(false, 14, 13);
                        break;
                    case 4:
                        e.LdStReg(LS::LDR_W, 14, kMem, 12);
                        e.Rev(false, 13, 17);
                        e.CmpReg(false, 14, 13);
                        break;
                    default:
                        e.LdStReg(LS::LDR_X, 14, kMem, 12);
                        e.Rev(true, 13, 17);
                        e.CmpReg(true, 14, 13);
                        break;
                }
                e.BCond(Cond::NE, slowThis);
                e.Ret();
            }
            e.Bind(slowThis);
            e.Movz(false, 15, size);
            if (i != 3) e.B(body);
        }
        e.Bind(body);
        constexpr uint32_t kInts = 112;              // x0-x11, x30 (13 slots, 16-aligned)
        constexpr uint32_t kVecSaved = 28;           // v0-v27 (v28-v31 are unallocatable scratch/edge regs)
        constexpr uint32_t kSize = kInts + kVecSaved * 16;
        out.helperFrameBytes = kSize;
        e.SubImm(true, SP, SP, kSize);
        for (uint32_t r = 0; r < 12; r += 2) e.LdStPair(LSP::STP_X, r, r + 1, SP, static_cast<int32_t>(8 * r));
        e.LdSt(LS::STR_X, 30, SP, 96);
        out.storeCallBegin = e.Pos();
        for (uint32_t v = 0; v < kVecSaved; v += 2)
            e.LdStPair(LSP::STP_Q, v, v + 1, SP, static_cast<int32_t>(kInts + 16 * v));
        e.Mov(true, 0, kCtx);
        e.Mov(false, 1, 16);
        e.Mov(true, 2, 17);
        e.Mov(false, 3, 15);
        e.MovImm64Fixed(16, reinterpret_cast<uint64_t>(&PoyoThunkStore));
        e.Blr(16);
        for (uint32_t v = 0; v < kVecSaved; v += 2)
            e.LdStPair(LSP::LDP_Q, v, v + 1, SP, static_cast<int32_t>(kInts + 16 * v));
        for (uint32_t r = 0; r < 12; r += 2) e.LdStPair(LSP::LDP_X, r, r + 1, SP, static_cast<int32_t>(8 * r));
        e.LdSt(LS::LDR_X, 30, SP, 96);
        out.storeCallEnd = e.Pos();
        e.AddImm(true, SP, SP, kSize);
        e.Ret();

        // GQR write (w16 = n): PoyoRtGqrWrite(state, n), saving what the store helper saves.
        out.helpers[kStubGqrWrite] = e.Pos();
        if (symbols.gqrWrite) {
            e.SubImm(true, SP, SP, kSize);
            for (uint32_t r = 0; r < 12; r += 2) e.LdStPair(LSP::STP_X, r, r + 1, SP, static_cast<int32_t>(8 * r));
            e.LdSt(LS::STR_X, 30, SP, 96);
            out.gqrCallBegin = e.Pos();
            for (uint32_t v = 0; v < kVecSaved; v += 2)
                e.LdStPair(LSP::STP_Q, v, v + 1, SP, static_cast<int32_t>(kInts + 16 * v));
            e.Mov(true, 0, kCtx);
            e.Mov(false, 1, 16);
            e.MovImm64Fixed(16, reinterpret_cast<uint64_t>(symbols.gqrWrite));
            e.Blr(16);
            for (uint32_t v = 0; v < kVecSaved; v += 2)
                e.LdStPair(LSP::LDP_Q, v, v + 1, SP, static_cast<int32_t>(kInts + 16 * v));
            for (uint32_t r = 0; r < 12; r += 2) e.LdStPair(LSP::LDP_X, r, r + 1, SP, static_cast<int32_t>(8 * r));
            e.LdSt(LS::LDR_X, 30, SP, 96);
            out.gqrCallEnd = e.Pos();
            e.AddImm(true, SP, SP, kSize);
        }
        e.Ret();

        // The fetch exit (jit_abi.h): a dispatch to an unfetchable pc leaves as HostExit Invalid with State::pc = it.
        out.helpers[kStubFetchExit] = e.Pos();
        e.Bind(fetchExit);
        e.LdSt(LS::STR_W, kNpc, kCtx, kOffPc);
        e.MovImm32(16, static_cast<uint32_t>(ir::ExitReason::Invalid));
        e.LdSt(LS::STR_X, 16, kCtx, kOffExitReason);
        e.Movz(false, 0, abi::kStatusHostExit);
        e.B(exitStub);

        // Shared depth-guard reset tail: reset SP from kSlotResetSp, then fall through to kStubDispatch.
        out.helpers[kStubReset] = e.Pos();
        e.LdSt(LS::LDR_X, 16, kCtx, kOffResetSp);
        e.MovSp(SP, 16);

        // Shared dispatch tail: reload x30 from the current frame and dispatch NPC in w0.
        out.helpers[kStubDispatch] = e.Pos();
        e.LdSt(LS::LDR_X, 30, SP, 8);
        Dispatch(e, fetchExit);

        // Shared Op::Interp exit tail: w0 = u32 exit reason -> kSlotExitReason, exit as kStatusHostExit.
        out.helpers[kStubInterpExit] = e.Pos();
        e.Mov(false, 0, 0);
        e.LdSt(LS::STR_X, 0, kCtx, kOffExitReason);
        e.Movz(false, 0, abi::kStatusHostExit);
        e.B(exitStub);

        // ConvertToDouble of a NaN/Inf single (w16 -> x16): sign and bit 30 to bits 63-62, bits 61-59 set,
        // bits 29-0 to bits 58-29. Preserves signaling NaN bit; touches only x16, x17, x30.
        out.helpers[kStubSingleNaN] = e.Pos();
        e.Ubfiz(true, 17, 16, 29, 30);
        e.AndImm(false, 16, 16, 0xC0000000u);
        e.OrrReg(true, 16, 17, 16, Shift::LSL, 32);
        e.OrrImm(true, 16, 16, 0x3800000000000000ull);
        e.Ret();

        // ConvertToSingle for biased exponents in [874, 896] (denormalizing shift):
        // x16 = double bits, w17 = biased exp -> w16 = single bits. Touches only x12, x14, x16, x17, x30.
        out.helpers[kStubDoubleToSingle] = e.Pos();
        e.Ubfx(true, 14, 16, 21, 31);
        e.OrrImm(false, 14, 14, 0x80000000u);
        e.Movz(false, 12, 905);
        e.SubReg(false, 17, 12, 17);
        e.Lsrv(false, 14, 14, 17);
        e.LsrImm(true, 16, 16, 32);
        e.AndImm(false, 16, 16, 0x80000000u);
        e.OrrReg(false, 16, 16, 14);
        e.Ret();
    }
    EmitPsqStubs(e, out);  // a64_psq_stubs.cpp

    out.end = e.Pos();
    if (!e.Finish() || !e.ok()) {
        if (error) *error = e.error() ? e.error() : "a64: stub emission failed";
        return false;
    }
    return true;
}

}  // namespace poyo::a64
