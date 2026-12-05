// Frontend differential tests on random structured programs: a main function with a prologue / epilogue
// (stmw / lmw, LR saved on a stack), nested diamonds and triangles, bdnz loops and GPR-counted loops (with breaks),
// direct, conditional and indirect calls to small leaf functions placed elsewhere (some calling each other through
// a stack frame, some returning early with beqlr), computed jumps (bctr), mfcr / mtcrf, CR logic, integer, memory,
// floating-point and paired-single work, and a few Interp-fallback instructions. Each program runs in the reference
// interpreter and in compiled regions (plain and allocated IR interpretation); State and memory must be identical.
// Count: POYO_FRONTEND_PROGRAMS (default 10000); seed: POYO_TEST_SEED.
#include "harness.h"
#include "frontend_test_util.h"

#include "isa/cr.h"

#include <cstdio>
#include <string>

using namespace poyo;
using namespace fe_test;
using namespace fe_test::enc;
using isa::Opcode;

namespace {

constexpr uint32_t kMain = 0x80003000u;
constexpr uint32_t kEnd = 0x80004FF0u;
constexpr uint32_t kLeafBase = 0x80005000u;
constexpr uint32_t kLeafStride = 0x400u;
constexpr uint32_t kLeaves = 4;

// A tiny assembler with labels.
struct Asm {
    uint32_t base;
    std::vector<uint32_t> code;
    std::vector<int64_t> labels;
    struct Fix {
        size_t at;
        int label;
        int kind;  // 0 bc (14-bit), 1 b (24-bit), 2 lis hi, 3 ori lo
    };
    std::vector<Fix> fixes;

    explicit Asm(uint32_t b) : base(b) {}
    uint32_t Pc() const { return base + 4 * static_cast<uint32_t>(code.size()); }
    void Emit(uint32_t w) { code.push_back(w); }
    int Label() {
        labels.push_back(-1);
        return static_cast<int>(labels.size() - 1);
    }
    void Bind(int l) { labels[l] = Pc(); }
    void Bc(uint32_t bo, uint32_t bi, int l, bool lk = false) {
        fixes.push_back({code.size(), l, 0});
        Emit(enc::Bc(bo, bi, 0, lk));
    }
    void B(int l, bool lk = false) {
        fixes.push_back({code.size(), l, 1});
        Emit(enc::B(0, lk));
    }
    void LoadAddress(uint32_t reg, int l) {  // lis reg, hi; ori reg, reg, lo
        fixes.push_back({code.size(), l, 2});
        Emit(Lis(reg, 0));
        fixes.push_back({code.size(), l, 3});
        Emit(Ori(reg, reg, 0));
    }
    void Resolve() {
        for (const Fix& f : fixes) {
            const uint32_t target = static_cast<uint32_t>(labels[f.label]);
            const uint32_t pc = base + 4 * static_cast<uint32_t>(f.at);
            const uint32_t disp = target - pc;
            uint32_t& w = code[f.at];
            switch (f.kind) {
                case 0: w |= disp & 0xFFFCu; break;
                case 1: w |= disp & 0x03FFFFFCu; break;
                case 2: w |= target >> 16; break;
                default: w |= target & 0xFFFFu; break;
            }
        }
    }
};

struct Gen {
    Rng& rng;
    Asm a;
    bool leaf;
    uint32_t leafIndex = 0;
    int epilogue = -1;
    uint32_t gprLoopDepth = 0;  // r29, r28 are loop counters
    uint32_t budget = 0;        // statements left

    Gen(Rng& r, uint32_t base, bool isLeaf) : rng(r), a(base), leaf(isLeaf) {}

    uint32_t R() { return 3 + rng.Below(10); }  // r3..r12
    uint32_t Fr() { return rng.Below(8); }
    uint32_t Crf() { return rng.Below(8); }

    void Alu() {
        const uint32_t d = R(), x = R(), y = R();
        const bool rc = rng.Chance(25), oe = rng.Chance(15);
        const int32_t simm = rng.Chance(50) ? static_cast<int32_t>(rng.Below(64)) - 32
                                            : static_cast<int32_t>(static_cast<int16_t>(rng.U32()));
        static const Opcode kXo[] = {Opcode::Add, Opcode::Addc, Opcode::Adde, Opcode::Subf, Opcode::Subfc,
                                     Opcode::Subfe, Opcode::Mullw, Opcode::Divw, Opcode::Divwu, Opcode::Mulhw,
                                     Opcode::Mulhwu};
        static const Opcode kXo1[] = {Opcode::Addme, Opcode::Addze, Opcode::Subfme, Opcode::Subfze, Opcode::Neg};
        static const Opcode kLog[] = {Opcode::And, Opcode::Andc, Opcode::Or, Opcode::Orc, Opcode::Nor,
                                      Opcode::Nand, Opcode::Eqv, Opcode::Xor, Opcode::Slw, Opcode::Srw,
                                      Opcode::Sraw};
        static const Opcode kUn[] = {Opcode::Cntlzw, Opcode::Extsb, Opcode::Extsh};
        static const Opcode kImm[] = {Opcode::Addi, Opcode::Addis, Opcode::Addic, Opcode::AddicRc, Opcode::Subfic,
                                      Opcode::Mulli};
        static const Opcode kUimm[] = {Opcode::Ori, Opcode::Oris, Opcode::Xori, Opcode::Xoris, Opcode::AndiRc,
                                       Opcode::AndisRc};
        static const Opcode kCr[] = {Opcode::Crand, Opcode::Crandc, Opcode::Creqv, Opcode::Crnand, Opcode::Crnor,
                                     Opcode::Cror, Opcode::Crorc, Opcode::Crxor};
        switch (rng.Below(20)) {
            case 0:
            case 1: {
                const Opcode op = kXo[rng.Below(sizeof kXo / sizeof kXo[0])];
                const bool hasOe = op != Opcode::Mulhw && op != Opcode::Mulhwu;
                a.Emit(X(op, d, x, y, rc, oe && hasOe));
                break;
            }
            case 2: a.Emit(X(kXo1[rng.Below(5)], d, x, 0, rc, oe)); break;
            case 3:
            case 4: {  // logical: rA, rS, rB
                const Opcode op = kLog[rng.Below(sizeof kLog / sizeof kLog[0])];
                a.Emit(X(op, x, d, rng.Chance(20) ? x : y, rc));
                break;
            }
            case 5: a.Emit(X(kUn[rng.Below(3)], x, d, 0, rc)); break;
            case 6: a.Emit(D(kImm[rng.Below(6)], d, rng.Chance(20) ? 0 : x, simm)); break;
            case 7: a.Emit(D(kUimm[rng.Below(6)], x, d, static_cast<int32_t>(rng.U32() & 0xFFFFu))); break;
            case 8: a.Emit(Rlwinm(d, x, rng.Below(32), rng.Below(32), rng.Below(32), rc)); break;
            case 9: {
                const Opcode op = rng.Chance(50) ? Opcode::Rlwimi : Opcode::Rlwnm;
                const uint32_t shOrRb = rng.Below(32);
                a.Emit(isa::Encode(op) | (x << 21) | (d << 16) | ((op == Opcode::Rlwnm ? y : shOrRb) << 11) |
                       (rng.Below(32) << 6) | (rng.Below(32) << 1) | (rc ? 1u : 0u));
                break;
            }
            case 10: a.Emit(X(Opcode::Srawi, x, d, rng.Below(32), rc)); break;
            case 11:
                switch (rng.Below(4)) {
                    case 0: a.Emit(Cmp(Crf(), x, y)); break;
                    case 1: a.Emit(Cmp(Crf(), x, y, true)); break;
                    case 2: a.Emit(Cmpi(Crf(), x, simm)); break;
                    default: a.Emit(Cmpli(Crf(), x, rng.U32() & 0xFFFFu)); break;
                }
                break;
            case 12: a.Emit(CrOp(kCr[rng.Below(8)], rng.Below(32), rng.Below(32), rng.Below(32))); break;
            case 13: a.Emit(X(Opcode::Mcrf, Crf() << 2, Crf() << 2, 0)); break;
            case 14:
                if (rng.Chance(50))
                    a.Emit(Mfcr(d));
                else
                    a.Emit(Mtcrf(rng.U32() & 0xFFu, x));
                break;
            case 15: {  // SPRs: mflr, mfctr, GQR, SPRG, time base, msr, XER
                switch (rng.Below(9)) {
                    case 0: a.Emit(Mfspr(d, 8)); break;
                    case 1: a.Emit(Mfspr(d, 9)); break;
                    case 2: a.Emit(Mfspr(d, 912 + rng.Below(8))); break;
                    case 3: a.Emit(Mtspr(912 + rng.Below(8), x)); break;
                    case 4: a.Emit(Mtspr(272 + rng.Below(4), x)); break;
                    case 5: a.Emit(Mfspr(d, 272 + rng.Below(4))); break;
                    case 6: a.Emit(X(Opcode::Mftb, d, 12 + rng.Below(2), 8)); break;
                    case 7: a.Emit(rng.Chance(50) ? Mfspr(d, 1) : Mtspr(1, x)); break;  // XER: Interp fallback
                    default: a.Emit(X(Opcode::Mcrxr, Crf() << 2, 0, 0)); break;
                }
                break;
            }
            case 16:
            case 17:
            case 18: Memory(); break;
            default: Float(); break;
        }
    }

    // Loads and stores relative to r30 (data window 1) / r31 (data window 2), or indexed with an r12 offset.
    void Memory() {
        const uint32_t base = rng.Chance(70) ? 30 : 31;
        const uint32_t d = R();
        static const Opcode kD[] = {Opcode::Lwz, Opcode::Lbz, Opcode::Lhz, Opcode::Lha, Opcode::Stw, Opcode::Stb,
                                    Opcode::Sth};
        static const Opcode kX[] = {Opcode::Lwzx, Opcode::Lbzx, Opcode::Lhzx, Opcode::Lhax, Opcode::Stwx,
                                    Opcode::Stbx, Opcode::Sthx, Opcode::Lwbrx, Opcode::Stwbrx, Opcode::Lhbrx};
        const int32_t off = static_cast<int32_t>(rng.Below(0x7F0));
        switch (rng.Below(6)) {
            case 0:
            case 1: a.Emit(D(kD[rng.Below(7)], d, base, off)); break;
            case 2: {
                const uint32_t idx = 12;
                a.Emit(Li(idx, off));
                a.Emit(X(kX[rng.Below(10)], idx == d ? 11 : d, base, idx));
                break;
            }
            case 3: {  // update forms through r27 (a pointer that walks forward in the window)
                static const Opcode kU[] = {Opcode::Lwzu, Opcode::Stwu, Opcode::Lbzu, Opcode::Sthu};
                a.Emit(D(kU[rng.Below(4)], d, 27, static_cast<int32_t>(rng.Below(8))));
                break;
            }
            case 4: {  // FP memory
                static const Opcode kF[] = {Opcode::Lfs, Opcode::Lfd, Opcode::Stfs, Opcode::Stfd};
                a.Emit(D(kF[rng.Below(4)], Fr(), base, off & ~7));
                break;
            }
            default: {  // quantized
                const bool st = rng.Chance(40);
                a.Emit(isa::Encode(st ? Opcode::PsqSt : Opcode::PsqL) | (Fr() << 21) | (base << 16) |
                       (rng.Below(2) << 15) | (rng.Below(8) << 12) | (static_cast<uint32_t>(off) & 0x7F8u));
                break;
            }
        }
    }

    void Float() {
        const uint32_t d = Fr(), x = Fr(), y = Fr(), z = Fr();
        static const Opcode kA[] = {Opcode::Fadd, Opcode::Fsub, Opcode::Fdiv, Opcode::Fadds, Opcode::Fsubs,
                                    Opcode::Fdivs, Opcode::PsAdd, Opcode::PsSub, Opcode::PsDiv, Opcode::PsMerge01,
                                    Opcode::PsMerge10};
        static const Opcode kC[] = {Opcode::Fmul, Opcode::Fmuls, Opcode::PsMul, Opcode::PsMuls0, Opcode::PsMuls1};
        static const Opcode kM[] = {Opcode::Fmadd, Opcode::Fmsub, Opcode::Fnmadd, Opcode::Fnmsubs, Opcode::Fmadds,
                                    Opcode::PsMadd, Opcode::PsNmsub, Opcode::PsSum0, Opcode::PsMadds1,
                                    Opcode::Fsel, Opcode::PsSel};
        static const Opcode kB[] = {Opcode::Fneg, Opcode::Fabs, Opcode::Fmr, Opcode::Frsp, Opcode::Fctiwz,
                                    Opcode::Fres, Opcode::Frsqrte, Opcode::PsNeg, Opcode::PsMr, Opcode::PsRes};
        const bool rc = rng.Chance(4);
        switch (rng.Below(5)) {
            case 0: a.Emit(isa::Encode(kA[rng.Below(11)]) | (d << 21) | (x << 16) | (y << 11) | rc); break;
            case 1: a.Emit(isa::Encode(kC[rng.Below(5)]) | (d << 21) | (x << 16) | (z << 6) | rc); break;
            case 2:
                a.Emit(isa::Encode(kM[rng.Below(11)]) | (d << 21) | (x << 16) | (y << 11) | (z << 6) | rc);
                break;
            case 3: a.Emit(isa::Encode(kB[rng.Below(10)]) | (d << 21) | (y << 11) | rc); break;
            default:
                a.Emit(isa::Encode(rng.Chance(70) ? Opcode::Fcmpu : Opcode::PsCmpo0) | (Crf() << 23) | (x << 16) |
                       (y << 11));
                break;
        }
    }

    // A condition on a CR bit, usually right after a compare (fusion candidates).
    void BranchOn(int label, bool lk = false) {
        uint32_t crf = Crf();
        if (rng.Chance(70)) {
            if (rng.Chance(50))
                a.Emit(Cmp(crf, R(), R(), rng.Chance(30)));
            else
                a.Emit(Cmpi(crf, R(), static_cast<int32_t>(rng.Below(16)) - 4));
        }
        const uint32_t bo = rng.Chance(50) ? 12u : 4u;  // branch if true / false
        a.Bc(bo, crf * 4 + rng.Below(rng.Chance(80) ? 3 : 4), label, lk);
    }

    void Statements(uint32_t depth, bool inCtrLoop) {
        const uint32_t n = 1 + rng.Below(5);
        for (uint32_t i = 0; i < n && budget > 0; ++i) {
            --budget;  // before recursing: nested statements spend from the same budget
            Statement(depth, inCtrLoop);
        }
    }

    void Statement(uint32_t depth, bool inCtrLoop) {
        const uint32_t k = rng.Below(depth >= 3 ? 4 : 16);
        if (k < 4) {
            const uint32_t ops = 1 + rng.Below(6);
            for (uint32_t j = 0; j < ops; ++j) Alu();
            return;
        }
        switch (k) {
            case 4:
            case 5: {  // diamond
                const int els = a.Label(), done = a.Label();
                BranchOn(els);
                Statements(depth + 1, inCtrLoop);
                a.B(done);
                a.Bind(els);
                Statements(depth + 1, inCtrLoop);
                a.Bind(done);
                return;
            }
            case 6: {  // triangle
                const int skip = a.Label();
                BranchOn(skip);
                Statements(depth + 1, inCtrLoop);
                a.Bind(skip);
                return;
            }
            case 7: {  // bdnz loop (no calls or bctr inside: they use CTR)
                if (inCtrLoop) return;
                a.Emit(Li(12, 1 + static_cast<int32_t>(rng.Below(4))));
                a.Emit(Mtspr(9, 12));
                const int top = a.Label();
                a.Bind(top);
                Statements(depth + 1, true);
                a.Bc(16, 0, top);  // bdnz
                return;
            }
            case 8: {  // GPR-counted loop, sometimes with a break
                if (gprLoopDepth >= 2) return;
                const uint32_t counter = 29 - gprLoopDepth;
                ++gprLoopDepth;
                a.Emit(Li(counter, 1 + static_cast<int32_t>(rng.Below(3))));
                const int top = a.Label(), out = a.Label();
                a.Bind(top);
                Statements(depth + 1, inCtrLoop);
                if (rng.Chance(30)) BranchOn(out);
                a.Emit(D(Opcode::AddicRc, counter, counter, -1));
                a.Bc(4, 2, top);  // bne
                a.Bind(out);
                --gprLoopDepth;
                return;
            }
            case 9:
            case 10: {  // calls
                // Not inside bdnz loops (leaves clobber CTR); leaves only call higher leaves.
                if (inCtrLoop || (leaf && leafIndex + 1 >= kLeaves)) return;
                const uint32_t first = leaf ? leafIndex + 1 : 0;
                const uint32_t callee = first + rng.Below(kLeaves - first);
                const uint32_t target = kLeafBase + callee * kLeafStride;
                const uint32_t sel = rng.Below(10);
                if (sel < 5) {
                    a.Emit(enc::B(static_cast<int32_t>(target - a.Pc()), true));  // bl
                } else if (sel < 7) {  // conditional call: bcl to the leaf through a nearby trampoline
                    const int tramp = a.Label(), done = a.Label();
                    BranchOn(tramp, true);
                    a.B(done);
                    a.Bind(tramp);
                    a.Emit(enc::B(static_cast<int32_t>(target - a.Pc()), false));  // tail jump: returns to bcl+4
                    a.Bind(done);
                } else if (sel < 9) {  // bctrl
                    a.Emit(Lis(12, target >> 16));
                    a.Emit(Ori(12, 12, target & 0xFFFFu));
                    a.Emit(Mtspr(9, 12));
                    a.Emit(kBctrl);
                } else {  // blrl
                    a.Emit(Mfspr(11, 8));
                    a.Emit(Lis(12, target >> 16));
                    a.Emit(Ori(12, 12, target & 0xFFFFu));
                    a.Emit(Mtspr(8, 12));
                    a.Emit(Bclr(20, 0, true));
                    a.Emit(Mtspr(8, 11));
                }
                return;
            }
            case 11: {  // early exit / early return
                if (leaf) {
                    return;  // a leaf with a frame must unwind it first (frameless leaves do use beqlr)
                } else if (epilogue >= 0 && gprLoopDepth == 0) {
                    BranchOn(epilogue);
                }
                return;
            }
            case 12: {  // computed jump: bctr to one of two labels
                if (inCtrLoop) return;
                const int l1 = a.Label(), l2 = a.Label(), done = a.Label();
                const int pick = rng.Chance(50) ? l1 : l2;
                a.LoadAddress(12, pick);
                a.Emit(Mtspr(9, 12));
                a.Emit(kBctr);
                a.Bind(l1);
                Statements(depth + 1, inCtrLoop);
                a.B(done);
                a.Bind(l2);
                Statements(depth + 1, inCtrLoop);
                a.Bind(done);
                return;
            }
            case 13: {  // the "get pc" idiom
                a.Emit(Bc(20, 31, 4, true));  // LR is restored from the stack frame before the return
                a.Emit(Mfspr(R(), 8));
                return;
            }
            case 14: {  // rare instructions (Interp fallbacks) and traps that are rarely taken
                switch (rng.Below(5)) {
                    case 0:
                        a.Emit(X(Opcode::Lwarx, R(), 30, 0));
                        a.Emit(X(Opcode::Stwcx, R(), 30, 0, true));
                        break;
                    case 1: a.Emit(isa::Encode(Opcode::Mffs) | (Fr() << 21)); break;
                    case 2: a.Emit(D(Opcode::Twi, 0x04, R(), 0x1234)); break;
                    case 3: a.Emit(Mfspr(R(), 26)); break;
                    default: a.Emit(X(Opcode::Lswi, 3 + rng.Below(6), 30, 1 + rng.Below(12))); break;
                }
                return;
            }
            default: {  // CR shuffles feeding a branch
                a.Emit(Mfcr(R()));
                a.Emit(CrOp(Opcode::Crxor, rng.Below(32), rng.Below(32), rng.Below(32)));
                const int skip = a.Label();
                a.Bc(rng.Chance(50) ? 12u : 4u, rng.Below(32), skip);
                Alu();
                a.Bind(skip);
                a.Emit(Mtcrf(rng.U32() & 0xFFu, R()));
                return;
            }
        }
    }
};

// Leaf k: straight code, maybe a diamond, a loop, an early beqlr, a call to a higher leaf through a stack frame.
std::vector<uint32_t> MakeLeaf(Rng& rng, uint32_t k) {
    Gen g(rng, kLeafBase + k * kLeafStride, true);
    g.leafIndex = k;
    const bool frame = k + 1 < kLeaves && rng.Chance(50);
    if (frame) {  // mflr r0; stwu r1,-16(r1); stw r0,20(r1)
        g.a.Emit(Mfspr(0, 8));
        g.a.Emit(D(Opcode::Stwu, 1, 1, -16));
        g.a.Emit(D(Opcode::Stw, 0, 1, 20));
    }
    g.budget = 2 + rng.Below(6);
    if (frame) {
        g.Statements(1, false);
    } else {
        // Without a frame a leaf must not call (LR) nor run the "get pc" idiom: only plain statements.
        for (uint32_t i = 0; i < g.budget; ++i) {
            switch (rng.Below(5)) {
                case 0: {
                    const int skip = g.a.Label();
                    g.BranchOn(skip);
                    g.Alu();
                    g.a.Bind(skip);
                    break;
                }
                case 1:
                    g.a.Emit(Cmpi(0, g.R(), static_cast<int32_t>(rng.Below(8))));
                    g.a.Emit(Bclr(12, 2));  // beqlr
                    break;
                case 2: {
                    g.a.Emit(Li(12, 1 + static_cast<int32_t>(rng.Below(3))));
                    g.a.Emit(Mtspr(9, 12));
                    const int top = g.a.Label();
                    g.a.Bind(top);
                    g.Alu();
                    g.a.Bc(16, 0, top);
                    break;
                }
                default: g.Alu(); break;
            }
        }
    }
    if (frame) {  // lwz r0,20(r1); addi r1,r1,16; mtlr r0
        g.a.Emit(D(Opcode::Lwz, 0, 1, 20));
        g.a.Emit(D(Opcode::Addi, 1, 1, 16));
        g.a.Emit(Mtspr(8, 0));
    }
    g.a.Emit(kBlr);
    g.a.Resolve();
    return g.a.code;
}

Program MakeProgram(Rng& rng, uint32_t index) {
    Program p;
    p.name = "cfg#" + std::to_string(index);
    p.entry = kMain;
    p.end = kEnd;
    Gen g(rng, kMain, false);
    Asm& a = g.a;
    g.epilogue = a.Label();
    // Prologue: mflr r0; stw r0,4(r1); stwu r1,-64(r1); stmw r27,32(r1); addi r27,r30,0x200
    a.Emit(Mfspr(0, 8));
    a.Emit(D(Opcode::Stw, 0, 1, 4));
    a.Emit(D(Opcode::Stwu, 1, 1, -64));
    a.Emit(D(Opcode::Stmw, 27, 1, 32));
    a.Emit(D(Opcode::Addi, 27, 30, 0x200));
    g.budget = 4 + rng.Below(28);
    while (g.budget > 0) g.Statements(0, false);
    a.Bind(g.epilogue);
    // Epilogue: lmw r27,32(r1); addi r1,r1,64; lwz r0,4(r1); mtlr r0; blr
    a.Emit(D(Opcode::Lmw, 27, 1, 32));
    a.Emit(D(Opcode::Addi, 1, 1, 64));
    a.Emit(D(Opcode::Lwz, 0, 1, 4));
    a.Emit(Mtspr(8, 0));
    a.Emit(kBlr);
    a.Resolve();
    for (size_t i = 0; i < a.code.size(); ++i) p.words.push_back({kMain + 4 * static_cast<uint32_t>(i), a.code[i]});
    for (uint32_t k = 0; k < kLeaves; ++k) {
        const std::vector<uint32_t> leaf = MakeLeaf(rng, k);
        for (size_t i = 0; i < leaf.size(); ++i)
            p.words.push_back({kLeafBase + k * kLeafStride + 4 * static_cast<uint32_t>(i), leaf[i]});
    }

    RandomState(p.init, rng);
    p.init.gpr[1] = kData1 + 0x8000;
    p.init.gpr[30] = kData1;
    p.init.gpr[31] = kData2;
    p.init.lr = kEnd;
    p.init.ctr = rng.U32();
    p.init.fpscr = rng.Chance(20) ? rng.Below(8) : 0;
    for (MemBlock m : {MemBlock{kData1, {}}, MemBlock{kData2, {}}}) {
        m.bytes.resize(0x1000);
        for (uint8_t& b : m.bytes) b = static_cast<uint8_t>(rng.Next());
        p.mem.push_back(m);
    }
    // Some programs compile with tiny caps or no `b` following: every exit path of the region builder.
    if (rng.Chance(15)) {
        p.options.maxInstructions = 2 + rng.Below(40);
        p.options.maxBlocks = 1 + rng.Below(12);
    }
    if (rng.Chance(10)) p.options.followWindow = rng.Chance(50) ? 0 : 0x40;
    p.maxInstructions = 1000000;
    return p;
}

}  // namespace

TEST(frontend_cfg_random_programs) {
    const uint64_t count = EnvCount("POYO_FRONTEND_PROGRAMS", 10000);
    Rng rng(poyo_test::Seed() ^ 0xCF6CF6);
    Differ d;
    uint64_t failures = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const Program p = MakeProgram(rng, static_cast<uint32_t>(i));
        std::string diff;
        if (!d.Run(p, &diff)) {
            CHECK_MSG(false, "%s", diff.c_str());
            if (++failures >= 10) break;
        }
    }
    const DiffStats& st = d.stats();
    std::fprintf(stderr,
                 "frontend cfg: %llu programs, %llu compared, %llu skipped, %llu regions, %llu reference "
                 "instructions, %llu interp fallbacks\n",
                 static_cast<unsigned long long>(st.programs), static_cast<unsigned long long>(st.compared),
                 static_cast<unsigned long long>(st.skipped), static_cast<unsigned long long>(st.regions),
                 static_cast<unsigned long long>(st.refInstructions),
                 static_cast<unsigned long long>(st.interpFallbacks));
    CHECK(st.skipped * 20 <= st.programs);  // generated programs terminate
}
