// Frontend region shape: discovery rules (fall-through, conditional targets, followWindow, loops back to the entry,
// call continuations, caps, invalid words, sc / rfi / traps), determinism of the content hash, Function::code, the
// native / Interp-fallback classification, and base/hash.h.
#include "harness.h"
#include "frontend_test_util.h"

#include "base/hash.h"
#include "ir/helpers.h"
#include "ir/passes.h"
#include "ir/print.h"
#include "ir/verify.h"
#include "mem/test_window.h"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace poyo;
using namespace poyo::ir;
using namespace fe_test;
using namespace fe_test::enc;
using isa::Opcode;
using poyo_test_ir::CountOp;

namespace {

constexpr uint32_t kBase = 0x80003000u;

struct Built {
    Function f;
    frontend::RegionStats stats;
};

Built BuildAt(const std::vector<uint32_t>& words, uint32_t entry = kBase, frontend::RegionOptions opt = {}) {
    static TestWindow* w = new TestWindow();
    for (uint32_t i = 0; i < 0x400; ++i) w->Poke32(kBase + 4 * i, 0);
    for (size_t i = 0; i < words.size(); ++i) w->Poke32(kBase + 4 * static_cast<uint32_t>(i), words[i]);
    Built b;
    std::string err;
    if (!frontend::BuildRegion(w->bus(), entry, opt, b.f, &err, &b.stats)) Fatal("BuildRegion: %s", err.c_str());
    if (!Verify(b.f, &err)) {
        std::fprintf(stderr, "%s", Print(b.f).c_str());
        Fatal("Verify: %s", err.c_str());
    }
    return b;
}

// Terminators of every block, as (op, imm).
std::vector<std::pair<Op, uint64_t>> Terminators(const Function& f) {
    std::vector<std::pair<Op, uint64_t>> t;
    for (const Block& b : f.blocks)
        if (!b.insts.empty()) t.push_back({f.insts[b.insts.back()].op, f.insts[b.insts.back()].imm});
    return t;
}
uint32_t Count(const Function& f, Op op) {
    uint32_t n = 0;
    for (const auto& t : Terminators(f)) n += t.first == op;
    return n;
}
bool HasExitTo(const Function& f, uint32_t pc) {
    for (const auto& t : Terminators(f))
        if (t.first == Op::Exit && static_cast<uint32_t>(t.second) == pc) return true;
    return false;
}

}  // namespace

TEST(frontend_shape_straight_line_return) {
    const Built b = BuildAt({Li(3, 1), D(Opcode::Addi, 3, 3, 2), kBlr, Li(3, 9)});
    CHECK_EQ(b.stats.instructions, 3u);  // nothing after blr
    CHECK_EQ(b.f.blocks.size(), 1u);
    CHECK_EQ(Count(b.f, Op::Return), 1u);
    REQUIRE(b.f.code.size() == 1);
    CHECK_EQ(b.f.code[0].start, kBase);
    CHECK_EQ(b.f.code[0].end, kBase + 12);
}

TEST(frontend_shape_conditional_forward) {
    // cmpwi; beq +8; li; li; blr  -> blocks: entry(branch), li, join
    const Built b = BuildAt({Cmpi(0, 3, 0), Bc(12, 2, 12), Li(4, 1), Li(5, 1), kBlr});
    CHECK_EQ(b.stats.leaders, 3u);
    CHECK_EQ(Count(b.f, Op::Branch), 1u);
    CHECK_EQ(Count(b.f, Op::Return), 1u);
    CHECK_EQ(Count(b.f, Op::Exit), 0u);
}

TEST(frontend_shape_loop_back_edge_is_a_jump) {
    // li; loop: addi; bdnz loop; blr
    const Built b = BuildAt({Li(3, 0), D(Opcode::Addi, 3, 3, 1), Bc(16, 0, -4), kBlr});
    CHECK_EQ(Count(b.f, Op::Exit), 0u);
    CHECK_EQ(Count(b.f, Op::Branch), 1u);
    CHECK(CountOp(b.f, Op::Phi) >= 1);  // r3 and ctr flow around the loop
}

TEST(frontend_shape_entry_is_a_loop_header) {
    // entry: addi; bdnz entry; blr  -> block 0 jumps to the header block
    const Built b = BuildAt({D(Opcode::Addi, 3, 3, 1), Bc(16, 0, -4), kBlr});
    CHECK(b.f.blocks[0].preds.empty());
    CHECK_EQ(b.f.insts[b.f.blocks[0].insts.back()].op, Op::Jump);
    CHECK_EQ(Count(b.f, Op::Exit), 0u);
}

TEST(frontend_shape_follow_window) {
    // b +12 (forward, followed); 2 skipped words; li; blr
    const std::vector<uint32_t> code = {B(12), 0, 0, Li(3, 1), kBlr};
    const Built followed = BuildAt(code);
    CHECK_EQ(followed.stats.instructions, 3u);
    CHECK(!HasExitTo(followed.f, kBase + 12));
    frontend::RegionOptions noFollow;
    noFollow.followWindow = 0;
    const Built exited = BuildAt(code, kBase, noFollow);
    CHECK_EQ(exited.stats.instructions, 1u);
    CHECK(HasExitTo(exited.f, kBase + 12));
    // A backward `b` before the entry is outside the window: an exit.
    const Built back = BuildAt({kNop, B(-4)}, kBase + 4);
    CHECK(HasExitTo(back.f, kBase));
    // ... but a backward `b` to a pc already in the region is a jump (the entry is in the window here).
    const Built loop = BuildAt({Li(3, 1), B(-4)});
    CHECK_EQ(Count(loop.f, Op::Exit), 0u);
}

TEST(frontend_shape_poll_loops) {
    // li; loop: addi; bdnz loop; blr  -> with pollLoops the back edge goes through a stop poll (RegionValid, poll bit)
    const std::vector<uint32_t> code = {Li(3, 0), D(Opcode::Addi, 3, 3, 1), Bc(16, 0, -4), kBlr};
    frontend::RegionOptions poll;
    poll.pollLoops = true;
    const Built p = BuildAt(code, kBase, poll);
    CHECK_EQ(CountOp(p.f, Op::RegionValid), 1u);
    CHECK(HasExitTo(p.f, kBase + 4));  // a stop leaves at the loop header
    CHECK_EQ(CountOp(BuildAt(code).f, Op::RegionValid), 0u);  // off by default
}

TEST(frontend_shape_idle_exit) {
    // li; b .  -> with idleExit the self-branch leaves as HostExit(Idle) at its own pc; off, it is a loop
    const std::vector<uint32_t> code = {Li(3, 1), B(0)};
    frontend::RegionOptions idle;
    idle.idleExit = true;
    const Built i = BuildAt(code, kBase, idle);
    bool found = false;
    for (const auto& t : Terminators(i.f))
        found |= t.first == Op::HostExit && (t.second & 0xFF) == static_cast<uint64_t>(ExitReason::Idle) &&
                 (t.second >> 32) == kBase + 4;
    CHECK(found);
    CHECK_EQ(Count(BuildAt(code).f, Op::HostExit), 0u);
}

TEST(frontend_shape_fp_unavailable) {
    // lfd; fadd; blr  -> with fpUnavailable one MSR[FP] check before the first FP instruction of the block
    const std::vector<uint32_t> code = {D(Opcode::Lfd, 1, 3, 0), AForm(Opcode::Fadd, 2, 1, 1, 0), kBlr};
    frontend::RegionOptions fp;
    fp.fpUnavailable = true;
    const Built f = BuildAt(code, kBase, fp);
    uint32_t checks = 0;
    for (const auto& t : Terminators(f.f))
        checks += t.first == Op::HostExit && (t.second & 0xFF) == static_cast<uint64_t>(ExitReason::FpUnavailable) &&
                  (t.second >> 32) == kBase;
    CHECK_EQ(checks, 1u);
    CHECK_EQ(Count(BuildAt(code).f, Op::HostExit), 0u);
}

TEST(frontend_shape_call_continuation) {
    // bl far; li; blr  -> Call with a barrier-entry continuation holding the rest
    const Built b = BuildAt({B(0x1000, true), Li(3, 1), kBlr});
    CHECK_EQ(Count(b.f, Op::Call), 1u);
    CHECK_EQ(b.f.blocks.size(), 2u);
    CHECK(b.f.blocks[1].barrierEntry);
    CHECK_EQ(Count(b.f, Op::Return), 1u);
    // The continuation is also a branch target: it jumps to a normal block.
    const Built j = BuildAt({Cmpi(0, 3, 0), Bc(12, 2, 8), B(0x1000, true), Li(3, 1), kBlr});
    CHECK_EQ(Count(j.f, Op::Call), 1u);
    bool contJumps = false;
    for (const Block& blk : j.f.blocks)
        if (blk.barrierEntry && &blk != &j.f.blocks[0])
            contJumps = j.f.insts[blk.insts.back()].op == Op::Jump;
    CHECK(contJumps);
    // bctrl / blrl are CallIndirect; `bl pc+4` is not a call.
    CHECK_EQ(Count(BuildAt({kBctrl, kBlr}).f, Op::CallIndirect), 1u);
    CHECK_EQ(Count(BuildAt({Bclr(20, 0, true), kBlr}).f, Op::CallIndirect), 1u);
    const Built pc4 = BuildAt({B(4, true), Mfspr(3, 8), kBlr});
    CHECK_EQ(Count(pc4.f, Op::Call), 0u);
    CHECK_EQ(pc4.f.blocks.size(), 1u);
}

TEST(frontend_shape_conditional_exits) {
    // beqlr; bnectr; beqctrl; li; blr
    const Built b = BuildAt({Bclr(12, 2), Bcctr(4, 2), Bcctr(12, 2, true), Li(3, 1), kBlr});
    CHECK_EQ(Count(b.f, Op::Return), 2u);
    CHECK_EQ(Count(b.f, Op::ExitIndirect), 1u);
    CHECK_EQ(Count(b.f, Op::CallIndirect), 1u);
}

TEST(frontend_shape_caps) {
    std::vector<uint32_t> code(20, D(Opcode::Addi, 3, 3, 1));
    code.push_back(kBlr);
    frontend::RegionOptions o;
    o.maxInstructions = 5;
    const Built b = BuildAt(code, kBase, o);
    CHECK_EQ(b.stats.instructions, 5u);
    CHECK(HasExitTo(b.f, kBase + 20));
    o.maxInstructions = 0;
    const Built none = BuildAt(code, kBase, o);
    CHECK(HasExitTo(none.f, kBase));
    // maxBlocks: conditional targets beyond the cap leave the region.
    frontend::RegionOptions ob;
    ob.maxBlocks = 1;
    const Built c = BuildAt({Cmpi(0, 3, 0), Bc(12, 2, 12), Li(4, 1), Li(5, 1), kBlr}, kBase, ob);
    CHECK_EQ(c.stats.leaders, 1u);
    CHECK(HasExitTo(c.f, kBase + 8));
    CHECK(HasExitTo(c.f, kBase + 16));
}

TEST(frontend_shape_host_exits) {
    const Built inv = BuildAt({Li(3, 1), 0});
    bool invalid = false;
    for (const auto& t : Terminators(inv.f))
        invalid |= t.first == Op::HostExit && (t.second & 0xFF) == static_cast<uint64_t>(ExitReason::Invalid) &&
                   (t.second >> 32) == kBase + 4;
    CHECK(invalid);
    const Built sc = BuildAt({D(Opcode::Sc, 0, 0, 2), Li(3, 1)});
    CHECK_EQ(sc.stats.instructions, 1u);
    CHECK_EQ(sc.f.insts[sc.f.blocks[0].insts.back()].imm >> 32, kBase + 4);
    const Built rfi = BuildAt({X(Opcode::Rfi, 0, 0, 0)});
    CHECK_EQ(CountOp(rfi.f, Op::Interp), 1u);
    CHECK_EQ(rfi.stats.interpFallbacks, 1u);
    CHECK_EQ(rfi.stats.interpByOpcode[static_cast<uint32_t>(Opcode::Rfi)], 1u);
    const Built trap = BuildAt({D(Opcode::Twi, 4, 3, 5), Li(3, 1), kBlr});  // conditional: a branch to a HostExit
    CHECK_EQ(Count(trap.f, Op::HostExit), 1u);
    CHECK_EQ(Count(trap.f, Op::Return), 1u);
    const Built always = BuildAt({X(Opcode::Tw, 31, 3, 4), Li(3, 1)});
    CHECK_EQ(always.stats.instructions, 1u);
}

TEST(frontend_shape_deterministic) {
    const std::vector<uint32_t> code = {Cmpi(0, 3, 0), Bc(12, 2, 12), Li(4, 1), Li(5, 1), kBlr, Li(6, 6)};
    const Built a = BuildAt(code), b = BuildAt(code);
    CHECK(Print(a.f) == Print(b.f));
    std::vector<uint32_t> after = code;
    after[5] = Li(6, 7);  // not decoded (after blr): same region
    CHECK(Print(BuildAt(after).f) == Print(a.f));
}

TEST(frontend_shape_unaligned_entry) {
    TestWindow w;
    Function f;
    std::string err;
    CHECK(!frontend::BuildRegion(w.bus(), kBase + 2, {}, f, &err));
    CHECK(!err.empty());
}

TEST(frontend_native_and_fallback_list) {
    // Native: everything common in game code.
    const uint32_t native[] = {
        Li(3, 1), X(Opcode::Add, 3, 4, 5, true, true), Rlwinm(3, 4, 5, 0, 26, true), Mfcr(3), Mtcrf(0xFF, 3),
        Mfspr(3, 8), Mtspr(9, 3), Mfspr(3, 914), Mtspr(272, 3), X(Opcode::Mftb, 3, 12, 8), Mfspr(3, 1010),
        X(Opcode::Mcrxr, 0, 0, 0), X(Opcode::Mfmsr, 3, 0, 0), X(Opcode::Mtmsr, 3, 0, 0), D(Opcode::Lmw, 26, 1, 8),
        D(Opcode::Stmw, 26, 1, 8), X(Opcode::Lswi, 3, 4, 7), X(Opcode::Dcbz, 0, 3, 4), X(Opcode::Icbi, 0, 3, 4),
        isa::Encode(Opcode::PsqL) | (1u << 21) | (3u << 16), isa::Encode(Opcode::Fadd) | (1u << 21),
        isa::Encode(Opcode::Fres), isa::Encode(Opcode::Fmr) | 1u, isa::Encode(Opcode::Mtfsf) | (0xFFu << 17),
        isa::Encode(Opcode::Mcrfs), kBlr, kBctrl, D(Opcode::Twi, 4, 3, 0), D(Opcode::Sc, 0, 0, 2), 0u};
    for (uint32_t w : native) CHECK_MSG(frontend::LowersNatively(w), "%08x should lower natively", w);
    const uint32_t interp[] = {X(Opcode::Rfi, 0, 0, 0), X(Opcode::Lwarx, 3, 4, 5), X(Opcode::Stwcx, 3, 4, 5, true),
                               X(Opcode::Lswx, 3, 4, 5), X(Opcode::Stswi, 3, 4, 7), Mfspr(3, 1), Mtspr(1, 3),
                               Mfspr(3, 26), Mtspr(spr::kHid0, 3), Mtspr(spr::kDec, 3), X(Opcode::Mfsr, 3, 1, 0),
                               isa::Encode(Opcode::Mffs), isa::Encode(Opcode::Fadd) | 1u,
                               isa::Encode(Opcode::PsqL) | (1u << 21), X(Opcode::Eciwx, 3, 4, 5)};
    for (uint32_t w : interp) CHECK_MSG(!frontend::LowersNatively(w), "%08x should be an Interp fallback", w);

    // The full list (for the report): opcodes whose canonical word (all fields 0, Rc = 0) is a fallback.
    std::string list;
    for (uint32_t i = 1; i < isa::kOpcodeCount; ++i) {
        const Opcode op = static_cast<Opcode>(i);
        if (!frontend::LowersNatively(isa::Encode(op) | (3u << 16))) {
            list += isa::Mnemonic(op);
            list += ' ';
        }
    }
    std::fprintf(stderr, "frontend Interp fallbacks (rA = 3, Rc = 0): %s\n", list.c_str());
}

TEST(base_hash) {
    // Stable across hosts and builds: fixed values.
    constexpr char text[] = "Poyo";
    constexpr size_t kLen = sizeof(text) - 1;
    const uint64_t h1 = Hash64(text, kLen);
    const uint64_t h2 = Hash64(text, kLen);
    CHECK_EQ(h1, h2);
    CHECK(Hash64(text, kLen - 1) != h1);
    CHECK(Hash64(text, kLen, 1) != h1);
    const uint8_t zeros[9] = {};
    CHECK(Hash64(zeros, 8) != Hash64(zeros, 9));
    CHECK(Hash64(zeros, 0) != Hash64(zeros, 1));
    Hasher a, b;
    a.Add64(1);
    a.Add64(2);
    b.Add64(2);
    b.Add64(1);
    CHECK(a.Finish() != b.Finish());  // order matters
    // Avalanche: one flipped input bit changes about half the output bits.
    Rng rng(poyo_test::Seed());
    uint64_t totalFlips = 0, samples = 0;
    for (int t = 0; t < 2000; ++t) {
        const uint64_t v = rng.Next();
        const int bit = static_cast<int>(rng.Below(64));
        Hasher x, y;
        x.Add64(v);
        y.Add64(v ^ (uint64_t{1} << bit));
        totalFlips += static_cast<uint64_t>(__builtin_popcountll(x.Finish() ^ y.Finish()));
        ++samples;
    }
    const double mean = static_cast<double>(totalFlips) / static_cast<double>(samples);
    CHECK_MSG(mean > 28.0 && mean < 36.0, "mean flipped bits %.2f", mean);
    std::fprintf(stderr, "base_hash: Hash64(\"Poyo\") = %016llx, avalanche mean %.2f bits\n",
                 static_cast<unsigned long long>(h1), mean);
}

// MfTb helper: one time-base read written whole into spr[268] / spr[269], the requested half returned.
TEST(frontend_helpers_timebase) {
    using namespace poyo::ir;
    auto state = std::make_unique<State>();
    TestWindow w;
    struct Clock {
        static uint64_t Tb(void*) noexcept { return 0x123456789ABCDEF0ull; }
    };
    w.bus().timebase = &Clock::Tb;
    const HelperInfo& tb = GetHelperInfo(HelperId::MfTb);
    CHECK_EQ(tb.fn(*state, w.bus(), spr::kTbl, 0, 0, 0), 0x9ABCDEF0u);
    CHECK_EQ(tb.fn(*state, w.bus(), spr::kTbu, 0, 0, 0), 0x12345678u);
    CHECK_EQ(state->spr[spr::kTbl], 0x9ABCDEF0u);
    CHECK_EQ(state->spr[spr::kTbu], 0x12345678u);
    w.bus().timebase = nullptr;
}

// ---------------------------------------------------------------------------------------------------------------
// Small-leaf inlining

namespace {

frontend::RegionOptions InlineOpts(uint32_t limit = 32) {
    frontend::RegionOptions o;
    o.inlineMaxInstructions = limit;
    return o;
}

// Main code at kBase, a callee at kBase + 0x100 (word index 64).
std::vector<uint32_t> WithCallee(std::vector<uint32_t> main, const std::vector<uint32_t>& callee) {
    main.resize(64, 0);
    main.insert(main.end(), callee.begin(), callee.end());
    return main;
}

bool Covers(const Function& f, uint32_t pc) {
    for (const CodeRange& c : f.code)
        if (pc >= c.start && pc < c.end) return true;
    return false;
}

// Runs `words` (at 0x80003000; the main code ends at word `mainWords`, an invalid word) in the reference
// interpreter and through compiled regions (every mode) with `opt`, over a few random states with r3 = each of `r3s`.
bool InlineDiff(const char* name, const std::vector<uint32_t>& words, uint32_t mainWords,
                const frontend::RegionOptions& opt, std::initializer_list<uint32_t> r3s) {
    static Differ* d = new Differ();
    Rng rng(poyo_test::Seed() ^ 0x1717);
    for (uint32_t r3 : r3s) {
        Program p;
        p.name = name;
        p.entry = kBase;
        p.options = opt;
        for (size_t i = 0; i < words.size(); ++i)
            if (i != mainWords) p.words.push_back({kBase + 4 * static_cast<uint32_t>(i), words[i]});
        p.end = kBase + 4 * mainWords;
        for (uint32_t& g : p.init.gpr) g = rng.U32();
        p.init.gpr[3] = r3;
        p.init.gpr[4] = kData1 + 0x100;
        p.init.lr = p.end;
        p.init.ctr = 3;
        std::string diff;
        if (!d->Run(p, &diff)) {
            CHECK_MSG(false, "%s r3=%u: %s", name, r3, diff.c_str());
            return false;
        }
    }
    return true;
}

}  // namespace

TEST(frontend_inline_small_leaf) {
    // bl leaf; mflr r4; addi r3,r3,5; <end>   leaf: addi r3,r3,1; blr
    const std::vector<uint32_t> words = WithCallee({B(0x100, true), Mfspr(4, 8), D(Opcode::Addi, 3, 3, 5), 0},
                                                   {D(Opcode::Addi, 3, 3, 1), kBlr});
    const Built b = BuildAt(words, kBase, InlineOpts());
    CHECK_EQ(Count(b.f, Op::Call), 0u);
    CHECK_EQ(b.stats.inlinedCalls, 1u);
    CHECK_EQ(b.stats.inlinedWords, 2u);
    CHECK(Covers(b.f, kBase + 0x100) && Covers(b.f, kBase + 0x104));  // the callee's words are the region's code
    CHECK_EQ(CountOp(b.f, Op::RegionValid), 2u);                      // before and after the copy
    Function g = b.f;
    RunDefaultPasses(g);
    std::string err;
    CHECK(Verify(g, &err));
    CHECK_EQ(CountOp(g, Op::RegionValid), 0u);  // nothing can invalidate here: both checks fold away
    // LR = the return address (mflr reads it), r3 + 6.
    CHECK(InlineDiff("leaf", words, 3, InlineOpts(), {0, 7, 0xFFFFFFFFu}));
    // Without inlining: a Call.
    CHECK_EQ(Count(BuildAt(words, kBase, InlineOpts(0)).f, Op::Call), 1u);
}

TEST(frontend_inline_rules) {
    const uint32_t kMtlr = Mtspr(8, 5), kSc = 0x44000002u;
    struct Case {
        const char* name;
        std::vector<uint32_t> callee;
        bool inlined;
    };
    std::vector<uint32_t> big(40, kNop);
    big.push_back(kBlr);
    const Case cases[] = {
        {"plain", {Li(3, 1), kBlr}, true},
        {"mtlr", {kMtlr, kBlr}, false},                                   // writes LR
        {"bl pc+4", {B(4, true), Mfspr(3, 8), kBlr}, false},              // writes LR
        {"calls", {B(0x40, true), kBlr}, false},                          // not a leaf
        {"bctr", {kBctr}, false},
        {"sc", {kSc, kBlr}, false},                                       // leaves compiled code
        {"trap", {X(Opcode::Tw, 4, 3, 3), kBlr}, false},                  // may trap
        {"rfi", {0x4C000064u}, false},
        {"invalid", {0}, false},
        {"interp", {X(Opcode::Lwarx, 3, 0, 4), kBlr}, false},            // an Interp fallback
        {"too big", big, false},
        {"no return", {Li(3, 1), B(0, false)}, false},                    // b . : never returns
        {"loop and conditional blr", {Cmpi(0, 3, 0), Bclr(12, 2), D(Opcode::Addi, 3, 3, -1), B(-12)}, true},
        {"bdnz", {D(Opcode::Addi, 3, 3, 2), Bc(16, 0, -4), kBlr}, true},
        {"mflr", {Mfspr(3, 8), kBlr}, true},                             // reads LR = the return address
    };
    for (const Case& c : cases) {
        const std::vector<uint32_t> words = WithCallee({B(0x100, true), D(Opcode::Addi, 3, 3, 5), 0}, c.callee);
        const Built b = BuildAt(words, kBase, InlineOpts());
        CHECK_MSG((b.stats.inlinedCalls == 1) == c.inlined, "%s: inlined %u", c.name, b.stats.inlinedCalls);
        CHECK_MSG((Count(b.f, Op::Call) == 0) == c.inlined, "%s: calls %u", c.name, Count(b.f, Op::Call));
        if (c.inlined) CHECK(InlineDiff(c.name, words, 2, InlineOpts(), {0, 1, 5}));
    }
    // The size limit is an option.
    {
        const std::vector<uint32_t> words = WithCallee({B(0x100, true), 0}, big);
        CHECK_EQ(BuildAt(words, kBase, InlineOpts(41)).stats.inlinedCalls, 1u);
        CHECK_EQ(BuildAt(words, kBase, InlineOpts(40)).stats.inlinedCalls, 0u);
    }
    // A call to the region's own entry is never inlined (recursion).
    CHECK_EQ(BuildAt({Cmpi(0, 3, 0), Bclr(12, 2), D(Opcode::Addi, 3, 3, -1), B(-12, true), kBlr}, kBase, InlineOpts())
                 .stats.inlinedCalls,
             0u);
    // A hooked callee is never inlined (its hook must run when it is called).
    {
        const std::vector<uint32_t> words = WithCallee({B(0x100, true), 0}, {Li(3, 1), kBlr});
        frontend::RegionOptions o = InlineOpts();
        static uint32_t hooked = 0;
        o.isHooked = [](void*, uint32_t pc) { return pc == hooked; };
        hooked = kBase + 0x100;
        const Built h = BuildAt(words, kBase, o);
        CHECK_EQ(h.stats.inlinedCalls, 0u);
        CHECK_EQ(Count(h.f, Op::Call), 1u);
        hooked = kBase + 0x200;  // a different pc: inlined
        CHECK_EQ(BuildAt(words, kBase, o).stats.inlinedCalls, 1u);
    }
    // Calls inside a loop: one poll per iteration survives the passes (a stop request is still seen).
    {
        const std::vector<uint32_t> words =
            WithCallee({B(0x100, true), B(0xFC, true), B(0xF8, true), Bc(16, 0, -12), 0}, {D(Opcode::Addi, 3, 3, 1), kBlr});
        const Built b = BuildAt(words, kBase, InlineOpts());
        CHECK_EQ(b.stats.inlinedCalls, 3u);
        Function g = b.f;
        RunDefaultPasses(g);
        uint32_t polls = 0;
        for (const Block& blk : g.blocks)
            for (ValueId v : blk.insts) polls += g.insts[v].op == Op::RegionValid && (g.insts[v].imm & 1);
        CHECK_EQ(polls, 1u);
        CHECK(InlineDiff("loop of calls", words, 4, InlineOpts(), {0, 3}));
    }
}

TEST(frontend_inline_shape) {
    const std::vector<uint32_t> main = {B(0x100, true), D(Opcode::Addi, 3, 3, 5), kBlr};
    const std::vector<uint32_t> words = WithCallee(main, {D(Opcode::Addi, 3, 3, 1), kBlr});
    const Built a = BuildAt(words, kBase, InlineOpts());
    // Discovery alone gives the same ranges and the callee's words.
    static TestWindow* w = new TestWindow();
    for (size_t i = 0; i < words.size(); ++i) w->Poke32(kBase + 4 * static_cast<uint32_t>(i), words[i]);
    frontend::RegionShape shape;
    REQUIRE(frontend::DiscoverRegion(w->bus(), kBase, InlineOpts(), shape));
    REQUIRE(shape.code.size() == a.f.code.size());
    for (size_t i = 0; i < shape.code.size(); ++i)
        CHECK(shape.code[i].start == a.f.code[i].start && shape.code[i].end == a.f.code[i].end);
    CHECK_EQ(shape.words.size(), 5u);
    // A callee also decoded as region code (here the region runs into it): one entry per pc in the shape.
    //   0: bl 12   4: addi r5,r5,1   8: b 12   12: addi r3,r3,1   16: blr
    const std::vector<uint32_t> overlap = {B(12, true), D(Opcode::Addi, 5, 5, 1), B(4), D(Opcode::Addi, 3, 3, 1), kBlr};
    const Built o = BuildAt(overlap, kBase, InlineOpts());
    CHECK_EQ(o.stats.inlinedCalls, 1u);
    for (size_t i = 0; i < overlap.size(); ++i) w->Poke32(kBase + 4 * static_cast<uint32_t>(i), overlap[i]);
    REQUIRE(frontend::DiscoverRegion(w->bus(), kBase, InlineOpts(), shape));
    REQUIRE(shape.code.size() == 1u);
    CHECK(shape.code[0].start == kBase && shape.code[0].end == kBase + 20);
    CHECK_EQ(shape.words.size(), 5u);
    CHECK(InlineDiff("overlap", overlap, 5, InlineOpts(), {0, 9}));
}

TEST(frontend_inline_tail_leaf) {
    // Tail `b` outside followWindow to a straight-line _restgpr-style leaf (including mtlr + blr) inlines and matches
    // the reference interpreter.
    std::vector<uint32_t> words = {D(Opcode::Addi, 3, 3, 2), B(0x100, false), 0};
    words.resize(64, 0);
    words.push_back(D(Opcode::Addi, 3, 3, 5));
    words.push_back(Mtspr(8, 3));  // mtlr r3 (allowed in tail leaves!)
    words.push_back(kBlr);
    frontend::RegionOptions opt = InlineOpts();
    opt.followWindow = 0x80;  // target at +0x100 is outside followWindow -> triggers tail-leaf inlining
    const Built b = BuildAt(words, kBase, opt);
    CHECK_EQ(b.stats.inlinedCalls, 1u);
    CHECK_EQ(Count(b.f, Op::Return), 1u);
    CHECK(!HasExitTo(b.f, kBase + 0x100));
    // Verify execution against reference interpreter with a valid return target in r3 (shifted by -7).
    CHECK(InlineDiff("tail_leaf", words, 2, opt, {kBase + 8 - 7}));
}
