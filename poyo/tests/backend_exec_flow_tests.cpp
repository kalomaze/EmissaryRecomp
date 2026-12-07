// Host backend: control flow and the runtime ABI (jit_abi.h): edge-move cycles, calls between compiled regions
// (frames, returns, the LR mismatch path, the depth-guard reset under a tiny stack limit, the continuation validity
// byte), the hook stub, host exits, interpreter exits, the sentinel, entering through the compile stub, x64
// relocation rebasing, and AArch64 far-branch retry.
#include "harness.h"
#include "backend_exec_support.h"
#include "ir_test_support.h"

#include "ir/builder.h"
#include "ir/passes.h"
#include "ir/print.h"
#include "mem/layout.h"
#include "runtime/jit_abi.h"

#include <cstring>
#include <string>

using namespace poyo;
using namespace poyo::ir;
using namespace poyo_exec;
using poyo_test_ir::Rng;

namespace {

constexpr uint32_t kA = 0x80001000u, kB = 0x80003000u, kExitPc = 0x80002000u;

Function Compiled(Builder& b) {
    Function f = b.Finish();
    RunDefaultPasses(f);
    return f;
}

// A: r3 += 1; lr = A+8; call B; (cont) r4 = r3 * 2; exit.
Function BuildCaller(uint32_t target, bool indirect) {
    Builder b(kA);
    b.NoteCode(kA);
    b.Set(GprReg(3), b.Add(b.Get(GprReg(3)), b.ConstI32(1)));
    b.Set(Reg::Lr, b.ConstI32(kA + 8));
    const BlockId cont = indirect ? b.CallIndirect(b.Get(GprReg(9)), kA + 8) : b.Call(target, kA + 8);
    b.SetInsertBlock(cont);
    b.Set(GprReg(4), b.Mul(b.Get(GprReg(3)), b.ConstI32(2)));
    b.Exit(kExitPc);
    return Compiled(b);
}

// B: r3 += 100; (optionally lr = other); return lr.
Function BuildCallee(uint32_t newLr) {
    Builder b(kB);
    b.NoteCode(kB);
    b.Set(GprReg(3), b.Add(b.Get(GprReg(3)), b.ConstI32(100)));
    if (newLr) b.Set(Reg::Lr, b.ConstI32(newLr));
    b.Return(b.Get(Reg::Lr));
    return Compiled(b);
}

uint32_t MustCompile(Harness& h, const Function& f, const TargetRegs& t) {
    uint32_t off = 0;
    std::string err;
    if (!h.Compile(f, t, &off, &err)) {
        CHECK_MSG(false, "compile: %s\n%s", err.c_str(), Print(f).c_str());
        return 0;
    }
    return off;
}

struct CallPair {
    Harness h;
    uint32_t caller = 0, callee = 0;
    bool Setup(bool indirect = false, uint32_t newLr = 0) {
        if (!h.ok()) return false;
        h.stopOnUnknown = true;
        caller = MustCompile(h, BuildCaller(kB, indirect), h.target());
        callee = MustCompile(h, BuildCallee(newLr), h.target());
        if (!caller || !callee) return false;
        h.ClearRegions();
        h.Register(kB, callee);
        return true;
    }
};

}  // namespace

TEST(backend_call_between_regions) {
    CallPair p;
    for (int indirect = 0; indirect < 2; ++indirect) {
        REQUIRE(p.Setup(indirect != 0));
        State s{};
        s.gpr[3] = 5;
        s.gpr[9] = kB;
        p.h.lookupCount.clear();
        const RunResult r = p.h.Enter(s, p.caller);
        CHECK_EQ(r.status, abi::kStatusStop);
        CHECK_EQ(s.pc, kExitPc);
        CHECK_EQ(s.gpr[3], 106u);
        CHECK_EQ(s.gpr[4], 212u);
        CHECK_EQ(p.h.lookupCount[kB & 0x3FFFFFFCu], 1u);
    }
}

TEST(backend_return_mismatch) {
    CallPair p;
    REQUIRE(p.Setup(false, 0x80005000u));
    State s{};
    s.gpr[3] = 5;
    const RunResult r = p.h.Enter(s, p.caller);
    CHECK_EQ(r.status, abi::kStatusStop);
    CHECK_EQ(s.pc, 0x80005000u);  // dispatched to LR, the stale frame dropped by the exit stub
    CHECK_EQ(s.gpr[3], 106u);
    CHECK_EQ(s.gpr[4], 0u);
}

TEST(backend_depth_guard_reset) {
    CallPair p;
    REQUIRE(p.Setup());
    State s{};
    s.gpr[3] = 5;
    s.scratch[abi::kSlotStackLimit] = ~uint64_t{0};  // every call resets the host stack
    const RunResult r = p.h.Enter(s, p.caller);
    // The call became a jump; B's return mismatches the sentinel frame and dispatches to the return pc.
    CHECK_EQ(r.status, abi::kStatusStop);
    CHECK_EQ(s.pc, kA + 8);
    CHECK_EQ(s.gpr[3], 106u);
    CHECK_EQ(s.gpr[4], 0u);
}

// Deep recursion through the host return stack, with and without a stack limit that forces resets mid-way; the
// continuation region at the return pc picks up after a reset, so the result is the same.
TEST(backend_recursion_with_resets) {
    constexpr uint32_t kP = 0x80008000u, kE = 0x80009000u;
    auto cont = [](Builder& b) {
        b.Set(GprReg(5), b.Add(b.Get(GprReg(5)), b.ConstI32(1)));
        const ValueId r6 = b.Sub(b.Get(GprReg(6)), b.ConstI32(1));
        b.Set(GprReg(6), r6);
        const BlockId done = b.NewBlock(kP + 0x40), ret = b.NewBlock(kP + 0x44);
        b.Branch(b.CrBit(b.CmpU(r6, b.ConstI32(0)), 2), done, ret);
        b.Seal(done);
        b.Seal(ret);
        b.SetInsertBlock(done);
        b.Exit(kE);
        b.SetInsertBlock(ret);
        b.Return(b.Get(Reg::Lr));
    };
    Builder rb(kP);
    rb.NoteCode(kP);
    const ValueId c = rb.Sub(rb.Get(Reg::Ctr), rb.ConstI32(1));
    rb.Set(Reg::Ctr, c);
    const BlockId leaf = rb.NewBlock(kP + 4), deeper = rb.NewBlock(kP + 8);
    rb.Branch(rb.CrBit(rb.CmpU(c, rb.ConstI32(0)), 2), leaf, deeper);
    rb.Seal(leaf);
    rb.Seal(deeper);
    rb.SetInsertBlock(leaf);
    rb.Return(rb.Get(Reg::Lr));
    rb.SetInsertBlock(deeper);
    rb.Set(Reg::Lr, rb.ConstI32(kP + 8));
    const BlockId k = rb.Call(kP, kP + 8);
    rb.SetInsertBlock(k);
    cont(rb);
    const Function r = Compiled(rb);
    Builder kb(kP + 8);
    kb.NoteCode(kP + 8);
    cont(kb);
    const Function kf = Compiled(kb);

    Harness h;
    REQUIRE(h.ok());
    h.stopOnUnknown = true;
    const uint32_t ro = MustCompile(h, r, h.target());
    const uint32_t ko = MustCompile(h, kf, h.target());
    h.Register(kP, ro);
    h.Register(kP + 8, ko);
    constexpr uint32_t kN = 3000;
    for (int limited = 0; limited < 2; ++limited) {
        State s{};
        s.ctr = kN;
        s.gpr[6] = kN - 1;
        s.lr = 0x80000100u;
        // The host stack pointer (ASan moves locals to a fake stack, so not the address of a local).
        const uintptr_t sp = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
        s.scratch[abi::kSlotStackLimit] = limited ? sp - 4096 : 0;
        h.lookupCount.clear();
        const RunResult res = h.Enter(s, ro);
        CHECK_EQ(res.status, abi::kStatusStop);
        CHECK_EQ(s.pc, kE);
        CHECK_EQ(s.gpr[5], kN - 1);
        CHECK_EQ(s.gpr[6], 0u);
        CHECK_EQ(s.ctr, 0u);
        if (limited) CHECK(h.lookupCount[(kP + 8) & 0x3FFFFFFCu] > 0);  // resets happened
        else CHECK_EQ(h.lookupCount[(kP + 8) & 0x3FFFFFFCu], 0u);
    }
}

TEST(backend_stale_continuation) {
    CallPair p;
    REQUIRE(p.Setup());
    State s{};
    s.gpr[3] = 5;
    p.h.validity() = 0;  // the caller was invalidated while on the stack
    const RunResult r = p.h.Enter(s, p.caller);
    p.h.validity() = 1;
    CHECK_EQ(r.status, abi::kStatusStop);
    CHECK_EQ(s.pc, kA + 8);
    CHECK_EQ(s.gpr[3], 106u);
    CHECK_EQ(s.gpr[4], 0u);
}

namespace {
Harness* g_hookHarness = nullptr;
uint32_t g_hookTarget = 0;  // HookContinues: the code offset to continue at
uint32_t HookAdds(State* s, uint32_t pc) noexcept {
    s->gpr[7] += pc & 0xFFFF;
    return 0;
}
uint32_t HookLeaves(State* s, uint32_t pc) noexcept {
    s->gpr[7] = 0xDEAD;
    return g_hookHarness->stubs().exitStub;  // continue at the exit stub: leave with kStatusStop
}
uint32_t HookContinues(State* s, uint32_t pc) noexcept {
    s->pc = kB;  // NPC for the code continued at
    return g_hookTarget;
}
// Points the topmost frame's host return (the caller's continuation) at the stale-return stub, as a reclamation
// does, then returns like blr: the return must dispatch to the return pc instead of running the continuation.
uint32_t HookStales(State* s, uint32_t pc) noexcept {
    (void)pc;
    const uintptr_t sp = static_cast<uintptr_t>(s->scratch[abi::kSlotFrameSp]);
    const uintptr_t stale = reinterpret_cast<uintptr_t>(g_hookHarness->exec().codeBase()) +
                            g_hookHarness->stubs().staleReturnStub;
#if POYO_HOST_X64
    constexpr uint32_t kFrameHostReturn = abi::kFrameHostReturnX64;
#else
    constexpr uint32_t kFrameHostReturn = abi::kFrameHostReturnA64;
#endif
    std::memcpy(reinterpret_cast<void*>(sp + kFrameHostReturn), &stale, 8);
    s->gpr[7] = 0x57A1E;
    return 0;
}
}  // namespace

TEST(backend_hooks) {
    Harness h;
    REQUIRE(h.ok());
    h.stopOnUnknown = true;
    const uint32_t a = MustCompile(h, BuildCaller(kB, false), h.target());
    h.hooks[kB & 0x3FFFFFFCu] = 1;
    {
        h.hookFn = &HookAdds;
        State s{};
        s.gpr[3] = 5;
        const RunResult r = h.Enter(s, a);
        CHECK_EQ(r.status, abi::kStatusStop);
        CHECK_EQ(s.pc, kExitPc);  // the hook returned like blr and the continuation ran
        CHECK_EQ(s.gpr[7], kB & 0xFFFFu);
        CHECK_EQ(s.gpr[4], 12u);
        CHECK(!h.hookPcs.empty() && h.hookPcs.back() == kB);
    }
    {
        g_hookHarness = &h;
        h.hookFn = &HookLeaves;
        State s{};
        s.gpr[3] = 5;
        const RunResult r = h.Enter(s, a);
        CHECK_EQ(r.status, abi::kStatusStop);
        CHECK_EQ(s.gpr[7], 0xDEADu);
        CHECK_EQ(s.gpr[4], 0u);
    }
    {
        // Continuing at code (HookResult::ContinueAt / RunOriginal): the callee runs in the call's frame and its
        // return reaches the caller's continuation.
        g_hookTarget = MustCompile(h, BuildCallee(0), h.target());
        h.hookFn = &HookContinues;
        State s{};
        s.gpr[3] = 5;
        const RunResult r = h.Enter(s, a);
        CHECK_EQ(r.status, abi::kStatusStop);
        CHECK_EQ(s.pc, kExitPc);
        CHECK_EQ(s.gpr[3], 106u);
        CHECK_EQ(s.gpr[4], 212u);
    }
    {
        // A host-return slot rewritten at the boundary: the continuation does not run, the return pc is dispatched.
        h.hookFn = &HookStales;
        State s{};
        s.gpr[3] = 5;
        const RunResult r = h.Enter(s, a);
        CHECK_EQ(r.status, abi::kStatusStop);
        CHECK_EQ(s.pc, kA + 8);
        CHECK_EQ(s.gpr[7], 0x57A1Eu);
        CHECK_EQ(s.gpr[4], 0u);
    }
    {
        // Reached by a jump (an exit), the hook's return goes to LR: a mismatch with the sentinel frame.
        h.hookFn = &HookAdds;
        Builder b(kA);
        b.NoteCode(kA);
        b.Exit(kB);
        const uint32_t e = MustCompile(h, Compiled(b), h.target());
        State s{};
        s.lr = 0x80006000u;
        const RunResult r = h.Enter(s, e);
        CHECK_EQ(r.status, abi::kStatusStop);
        CHECK_EQ(s.pc, 0x80006000u);
    }
    h.hooks.clear();
}

TEST(backend_sentinel_and_compile_stub_entry) {
    Harness h;
    REQUIRE(h.ok());
    h.stopOnUnknown = true;
    const uint32_t b = MustCompile(h, BuildCallee(0), h.target());
    h.Register(kB, b);
    {
        // Entered straight from the trampoline with LR = the sentinel pc: a matching return.
        State s{};
        s.lr = abi::kSentinelPc;
        const RunResult r = h.Enter(s, b);
        CHECK_EQ(r.status, abi::kStatusReturned);
        CHECK_EQ(s.gpr[3], 100u);
    }
#if POYO_HOST_X64
    {
        // Entering at the compile stub dispatches State::pc (x86-64 trampoline loads State::pc into NPC).
        State s{};
        s.pc = kB;
        s.lr = abi::kSentinelPc;
        const RunResult r = h.Enter(s, h.stubs().compileStub);
        CHECK_EQ(r.status, abi::kStatusReturned);
        CHECK_EQ(s.gpr[3], 100u);
    }
#endif
    {
        // The sentinel stub as a dispatch target (what the runtime installs for kSentinelPc).
        h.Register(abi::kSentinelPc, h.stubs().sentinelStub);
        State s{};
        Builder eb(kA);
        eb.NoteCode(kA);
        eb.Exit(abi::kSentinelPc);
        const uint32_t m = MustCompile(h, Compiled(eb), h.target());
        const RunResult r = h.Enter(s, m);
        CHECK_EQ(r.status, abi::kStatusReturned);
    }
}

namespace {
uint32_t InterpLeaves(State* s, uint32_t pc, uint32_t word) noexcept {
    s->gpr[8] = word;
    if (word == 0x4C000064u) {  // rfi
        s->pc = 0x00001234u;
        return static_cast<uint32_t>(ExitReason::Rfi);
    }
    s->pc = pc + 4;
    return 0;
}
}  // namespace

TEST(backend_host_and_interp_exits) {
    BackendOptions o;
    o.interpThunk = &InterpLeaves;
    Harness h(o);
    REQUIRE(h.ok());
    h.stopOnUnknown = true;
    for (int vi = 0; vi < 2; ++vi) {
        const TargetRegs t = vi ? Limited(h.target(), 0, 0) : h.target();
        Builder b(kA);
        b.NoteCode(kA);
        const ValueId x = b.Add(b.Get(GprReg(3)), b.ConstI32(7));
        b.Interp(kA + 4, 0x60000000u);  // nop: continues
        b.Set(GprReg(4), x);
        b.Interp(kA + 8, 0x4C000064u);  // leaves
        b.Set(GprReg(5), b.ConstI32(99));
        b.HostExit(ExitReason::Trap, kA + 12);
        const uint32_t off = MustCompile(h, Compiled(b), t);
        State s{};
        s.gpr[3] = 1;
        const RunResult r = h.Enter(s, off);
        CHECK_EQ(r.status, abi::kStatusHostExit);
        CHECK_EQ(r.reason, static_cast<uint32_t>(ExitReason::Rfi));
        CHECK_EQ(s.pc, 0x1234u);
        CHECK_EQ(s.gpr[4], 8u);
        CHECK_EQ(s.gpr[5], 0u);
        CHECK_EQ(s.gpr[8], 0x4C000064u);

        Builder b2(kA);
        b2.NoteCode(kA);
        b2.Set(GprReg(5), b2.ConstI32(99));
        b2.HostExit(ExitReason::Trap, kA + 12);
        const uint32_t off2 = MustCompile(h, Compiled(b2), t);
        State s2{};
        const RunResult r2 = h.Enter(s2, off2);
        CHECK_EQ(r2.status, abi::kStatusHostExit);
        CHECK_EQ(r2.reason, static_cast<uint32_t>(ExitReason::Trap));
        CHECK_EQ(s2.pc, kA + 12);
        CHECK_EQ(s2.gpr[5], 99u);
    }
}

// Edge-move cycles: a loop that rotates three GPRs and swaps two FPRs each iteration, so the back edge's phi moves
// form cycles (broken through the edge-scratch registers), under every register budget.
TEST(backend_edge_move_cycles) {
    Harness h;
    REQUIRE(h.ok());
    Builder b(kA);
    b.NoteCode(kA);
    b.Set(Reg::Ctr, b.ConstI32(5));
    const BlockId loop = b.NewBlock(kA + 4), out = b.NewBlock(kA + 8);
    b.Jump(loop);
    b.SetInsertBlock(loop);
    const ValueId r3 = b.Get(GprReg(3)), r4 = b.Get(GprReg(4)), r5 = b.Get(GprReg(5));
    const ValueId f1 = b.Get(FprReg(1)), f2 = b.Get(FprReg(2));
    b.Set(GprReg(3), r4);
    b.Set(GprReg(4), r5);
    b.Set(GprReg(5), r3);
    b.Set(FprReg(1), f2);
    b.Set(FprReg(2), f1);
    const ValueId c = b.Sub(b.Get(Reg::Ctr), b.ConstI32(1));
    b.Set(Reg::Ctr, c);
    b.Branch(b.CrBit(b.CmpU(c, b.ConstI32(0)), 2), out, loop);
    b.Seal(loop);
    b.Seal(out);
    b.SetInsertBlock(out);
    b.Exit(kExitPc);
    const Function f = Compiled(b);
    Rng rng(poyo_test::Seed() + 77);
    bool sawScratch = false;
    for (uint32_t n = 0; n <= 9; ++n) {
        const TargetRegs t = Limited(h.target(), n, n);
        uint32_t off;
        std::string err;
        Allocation a;
        REQUIRE(h.Compile(f, t, &off, &err, &a));
        for (const Move& m : a.moves) sawScratch |= m.to.kind == LocKind::Scratch;
        for (int run = 0; run < 20; ++run) {
            State s;
            poyo_test_ir::RandomState(s, rng);
            std::string diff;
            if (!h.DifferentialCompiled(f, off, s, &diff)) {
                CHECK_MSG(false, "regs %u: %s\n%s", n, diff.c_str(), Print(f).c_str());
                return;
            }
        }
    }
    CHECK(sawScratch);
}

#if POYO_HOST_X64
// Compiled code moved elsewhere in the arena and patched from its Reloc list behaves the same (in-process
// precompile rebasing: a rel32 to a fixed target changes by minus the displacement; absolute thunk addresses stay).
TEST(x64_relocations_rebase) {
    Harness h;
    REQUIRE(h.ok());
    h.stopOnUnknown = true;
    const Function fa = BuildCaller(kB, false);
    const uint32_t b = MustCompile(h, BuildCallee(0), h.target());
    h.Register(kB, b);
    Allocation alloc;
    std::string err;
    REQUIRE(Allocate(fa, h.target(), alloc, &err));
    backend::RegionEnv env;
    env.exec = &h.exec();
    env.stubs = h.stubs();
    env.validityData = static_cast<uint32_t>(&h.validity() - h.exec().dataBase());
    backend::CompiledCode code;
    REQUIRE(h.backend().Compile(fa, alloc, env, code, &err));
    CHECK(!code.relocs.empty());
    const uint32_t moved = h.exec().AllocCode(code.size + 8192, 16) + 4096 + 48;
    const int64_t hotDelta = static_cast<int64_t>(moved) - static_cast<int64_t>(code.offset);
    uint32_t movedCold = 0;
    int64_t coldDelta = 0;
    if (code.coldSize > 0) {
        movedCold = h.exec().AllocCold(code.coldSize + 4096, 16) + 2048 + 32;
        coldDelta = static_cast<int64_t>(movedCold) - static_cast<int64_t>(code.coldOffset);
    }
    h.exec().BeginWrite();
    uint8_t* wHot = h.exec().Writable(moved);
    std::memcpy(wHot, h.exec().Executable(code.offset), code.size);
    uint8_t* wCold = code.coldSize > 0 ? h.exec().Writable(movedCold) : nullptr;
    if (code.coldSize > 0) std::memcpy(wCold, h.exec().Executable(code.coldOffset), code.coldSize);
    for (const backend::Reloc& r : code.relocs) {
        uint8_t* w = r.cold ? wCold : wHot;
        int64_t adjust = 0;
        if (r.kind == backend::RelocKind::CodeArenaRel32 || r.kind == backend::RelocKind::DataArenaRel32 ||
            r.kind == backend::RelocKind::LinkSlotRel32) {
            adjust = -(r.cold ? coldDelta : hotDelta);
        } else if (r.kind == backend::RelocKind::HotToColdRel32) {
            adjust = coldDelta - hotDelta;
        } else if (r.kind == backend::RelocKind::ColdToHotRel32) {
            adjust = hotDelta - coldDelta;
        } else {
            continue;
        }
        int32_t d;
        std::memcpy(&d, w + r.offset, 4);
        d = static_cast<int32_t>(d + adjust);
        std::memcpy(w + r.offset, &d, 4);
    }
    h.exec().Publish(moved, code.size);
    if (code.coldSize > 0) h.exec().Publish(movedCold, code.coldSize);
    for (uint32_t entry : {code.offset, moved}) {
        State s{};
        s.gpr[3] = 5;
        const RunResult r = h.Enter(s, entry);
        CHECK_EQ(r.status, abi::kStatusStop);
        CHECK_EQ(s.pc, kExitPc);
        CHECK_EQ(s.gpr[4], 212u);
    }
}
#endif

#if POYO_HOST_A64
// More than 1 MiB of code between a store's policy test and its cold slow path: the short conditional branch cannot
// reach, so Compile retries with long forms automatically.
TEST(a64_far_branch_retry) {
    Harness h;
    REQUIRE(h.ok());
    Builder b(kA);
    b.NoteCode(kA);
    b.Store32(b.Add(b.And(b.Get(GprReg(3)), b.ConstI32(0xFFC)), b.ConstI32(poyo_test_ir::kMemBase)), b.Get(GprReg(4)));
    ValueId x = b.Get(GprReg(5));
    for (uint32_t i = 0; i < 280000; ++i) x = b.Xor(x, b.ConstI32(1u << (i & 31)));
    b.Set(GprReg(6), x);
    b.Exit(kExitPc);
    const Function f = b.Finish();
    const uint32_t before = h.exec().codeUsed();
    uint32_t off = 0;
    std::string err;
    REQUIRE(h.Compile(f, h.target(), &off, &err));
    CHECK(h.exec().codeUsed() - before > (1u << 20));
    Rng rng(4);
    for (int config : {0, 1}) {
        if (config) {
            h.nat().SetPolicy(poyo_test_ir::kMemBase, 0x2000, layout::kPolicyCode);
            h.ref().SetPolicy(poyo_test_ir::kMemBase, 0x2000, layout::kPolicyCode);
        }
        State s;
        poyo_test_ir::RandomState(s, rng);
        std::string diff;
        CHECK_MSG(h.DifferentialCompiled(f, off, s, &diff, rng.Next() | 1), "far retry config %d: %s", config,
                  diff.c_str());
        CHECK_EQ(h.natSlowStores, config ? 1u : 0u);
        if (config) {
            h.nat().ClearPolicy(poyo_test_ir::kMemBase, 0x2000, layout::kPolicyCode);
            h.ref().ClearPolicy(poyo_test_ir::kMemBase, 0x2000, layout::kPolicyCode);
        }
    }
}
#endif

// ir::Op::RegionValid (the checks around inlined calls): the validity byte, and for a poll also the region's own
// dispatch entry (RequestStop unpublishes every entry). Built without passes (ElideValidityChecks would fold a check
// at the region's entry), under full and no registers.
TEST(backend_region_valid_checks) {
    Harness h;
    REQUIRE(h.ok());
    h.stopOnUnknown = true;
    for (uint32_t poll = 0; poll < 2; ++poll) {
        Builder b(kA);
        b.NoteCode(kA);
        const BlockId ok = b.NewBlock(kA + 4), stale = b.NewBlock(kA + 8);
        b.Branch(b.Emit(Op::RegionValid, Type::I32, kNoValue, kNoValue, kNoValue, poll), ok, stale);
        b.Seal(ok);
        b.Seal(stale);
        b.SetInsertBlock(ok);
        b.Set(GprReg(3), b.ConstI32(1));
        b.Exit(kExitPc);
        b.SetInsertBlock(stale);
        b.Set(GprReg(3), b.ConstI32(2));
        b.Exit(kExitPc + 4);
        const Function f = b.Finish();
        for (const TargetRegs& t : {h.target(), Limited(h.target(), 0, 0)}) {
            const uint32_t off = MustCompile(h, f, t);
            for (int valid = 0; valid < 2; ++valid)
                for (int published = 0; published < 2; ++published) {
                    PublishOffset(h.nat().DispatchEntry(kA), published ? off : 0);
                    h.validity() = static_cast<uint8_t>(valid);
                    State s{};
                    const RunResult r = h.Enter(s, off);
                    const bool want = valid && (!poll || published);
                    CHECK_EQ(r.status, abi::kStatusStop);
                    CHECK_MSG(s.gpr[3] == (want ? 1u : 2u) && s.pc == (want ? kExitPc : kExitPc + 4),
                              "poll %u valid %d published %d: r3 %u pc %08x", poll, valid, published, s.gpr[3], s.pc);
                }
        }
    }
    h.validity() = 1;
    PublishOffset(h.nat().DispatchEntry(kA), 0);
}
