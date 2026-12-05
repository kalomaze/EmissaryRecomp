// Frontend differential tests on instruction families: the Dolphin oracle's case generator (tools/dolphin_oracle,
// dependency-free) plus directed programs for what it does not generate (system registers, traps, sc / rfi, the
// reservation, string ops, cache ops, psq with rA = 0, linking branch corner cases). Every case runs in the reference
// interpreter and in compiled regions (plain and allocated IR interpretation); State and memory must be identical.
#include "harness.h"
#include "frontend_test_util.h"

#include "case_gen.h"

#include <cstdio>
#include <string>

using namespace poyo;
using namespace fe_test;
using isa::Opcode;

namespace {

void RunFamilies(uint64_t seed, uint32_t count, bool smallCaps) {
    Differ d;
    uint64_t failures = 0;
    for (oracle::gen::Family fam : oracle::gen::AllFamilies()) {
        oracle::gen::GenOptions o;
        o.seed = seed + static_cast<uint64_t>(fam) * 1000003u;
        o.count = count;
        std::vector<oracle::Case> cases = oracle::gen::Generate(fam, o);
        const uint64_t before = d.stats().compared;
        uint32_t i = 0;
        for (const oracle::Case& c : cases) {
            Program p = FromCase(c);
            if (smallCaps) {  // tiny regions: every cap and exit path in the same programs
                p.options.maxInstructions = 1 + (i % 5);
                p.options.maxBlocks = 1 + (i % 3);
                p.options.followWindow = (i & 1) ? 0 : 0x10000;
            }
            ++i;
            std::string diff;
            if (!d.Run(p, &diff)) {
                ++failures;
                CHECK_MSG(false, "case %u: %s", c.id, diff.c_str());
                if (failures > 20) return;
            }
        }
        std::fprintf(stderr, "  %-14s %5zu cases, %5llu compared\n", oracle::gen::FamilyName(fam), cases.size(),
                     static_cast<unsigned long long>(d.stats().compared - before));
    }
    const DiffStats& st = d.stats();
    std::fprintf(stderr,
                 "frontend families%s: %llu programs, %llu compared, %llu skipped (reference timeout), %llu regions, "
                 "%llu reference instructions, %llu interp fallbacks\n",
                 smallCaps ? " (small caps)" : "", static_cast<unsigned long long>(st.programs),
                 static_cast<unsigned long long>(st.compared), static_cast<unsigned long long>(st.skipped),
                 static_cast<unsigned long long>(st.regions), static_cast<unsigned long long>(st.refInstructions),
                 static_cast<unsigned long long>(st.interpFallbacks));
}

}  // namespace

TEST(frontend_diff_case_gen_families) {
    RunFamilies(poyo_test::Seed(), static_cast<uint32_t>(EnvCount("POYO_FRONTEND_CASES", 300)), false);
}

TEST(frontend_diff_case_gen_small_regions) {
    RunFamilies(poyo_test::Seed() ^ 0x5555, static_cast<uint32_t>(EnvCount("POYO_FRONTEND_CASES", 300) / 3 + 1), true);
}

// ---- directed programs

namespace {

using namespace enc;

// One program: `code` at 0x80003000 on a random state with r4 = a data pointer, r5 = a small index, both data
// windows filled with random bytes.
Program Directed(const char* name, const std::vector<uint32_t>& code, Rng& rng) {
    Program p;
    p.name = name;
    p.entry = 0x80003000u;
    for (size_t i = 0; i < code.size(); ++i) p.words.push_back({p.entry + 4 * static_cast<uint32_t>(i), code[i]});
    p.end = p.entry + 4 * static_cast<uint32_t>(code.size());
    RandomState(p.init, rng);
    p.init.gpr[4] = kData1 + 0x100 + 4 * rng.Below(64);
    p.init.gpr[5] = 4 * rng.Below(32);
    p.init.gpr[6] = kData2 + 0x200 + rng.Below(256);
    p.init.lr = p.end;
    p.init.ctr = 1 + rng.Below(4);
    p.init.srr0 = p.end;
    p.init.srr1 = rng.U32();
    p.init.spr[272] = rng.U32();
    for (MemBlock m : {MemBlock{kData1, {}}, MemBlock{kData2, {}}}) {
        m.bytes.resize(0x800);
        for (uint8_t& b : m.bytes) b = static_cast<uint8_t>(rng.Next());
        p.mem.push_back(m);
    }
    return p;
}

uint32_t F3(Opcode op, uint32_t d, uint32_t a, uint32_t b) { return E(op) | (d << 21) | (a << 16) | (b << 11); }

}  // namespace

TEST(frontend_diff_directed) {
    Differ d;
    Rng rng(poyo_test::Seed() ^ 0xD1EC7ED);
    struct Item {
        const char* name;
        std::vector<uint32_t> code;
    };
    const uint32_t mtsprSrr1 = Mtspr(spr::kSrr1, 3);
    const std::vector<Item> items = {
        {"mfspr/mtspr lr ctr gqr sprg", {Mfspr(3, 8), Mfspr(7, 9), Mfspr(8, 914), Mtspr(915, 3), Mtspr(272, 7),
                                         Mfspr(9, 272), Mtspr(9, 8), Mtspr(8, 9)}},
        {"mfspr xer srr / mtspr xer srr", {Mfspr(3, 1), Mtspr(1, 7), Mfspr(8, 26), mtsprSrr1, Mfspr(9, 27)}},
        {"mftb tbl tbu", {X(Opcode::Mftb, 3, 12, 8), X(Opcode::Mftb, 7, 13, 8), Mfspr(8, 268)}},
        {"mfspr mirrors", {Mfspr(3, 937), Mfspr(7, 1010), Mtspr(953, 8), Mfspr(9, 937), Mtspr(1010, 10),
                           Mfspr(11, 1010)}},
        {"mtspr side effects", {Mtspr(spr::kHid0, 3), Mtspr(spr::kHid2, 7), Mtspr(spr::kHid1, 8),
                                Mtspr(spr::kPvr, 9), Mtspr(spr::kDec, 10), Mfspr(11, spr::kHid0)}},
        {"mfmsr mtmsr", {X(Opcode::Mfmsr, 3, 0, 0), D(Opcode::Ori, 3, 3, 0x8000), X(Opcode::Mtmsr, 3, 0, 0),
                         X(Opcode::Mfmsr, 7, 0, 0)}},
        {"mfsr mtsr", {X(Opcode::Mtsr, 3, 5, 0), X(Opcode::Mfsr, 7, 5, 0), X(Opcode::Mtsrin, 8, 0, 9),
                       X(Opcode::Mfsrin, 10, 0, 9)}},
        {"mcrxr", {X(Opcode::Mcrxr, 3 << 2, 0, 0), D(Opcode::Addic, 7, 3, -1), X(Opcode::Mcrxr, 7 << 2, 0, 0)}},
        {"twi never / maybe", {D(Opcode::Twi, 0, 3, 5), D(Opcode::Twi, 0x10, 3, -1), D(Opcode::Twi, 0x02, 7, 3),
                               X(Opcode::Tw, 0x05, 3, 7), X(Opcode::Tw, 0x18, 8, 9)}},
        {"trap always", {Li(3, 1), X(Opcode::Tw, 31, 3, 3), Li(3, 2)}},
        {"twi eq", {Li(3, 7), D(Opcode::Twi, 4, 3, 7), Li(3, 9)}},
        {"sc", {Li(3, 1), D(Opcode::Sc, 0, 0, 2), Li(3, 2)}},
        {"rfi", {Li(3, 1), X(Opcode::Rfi, 0, 0, 0), Li(3, 2)}},
        {"lwarx stwcx", {X(Opcode::Lwarx, 3, 4, 5), D(Opcode::Addi, 3, 3, 1), X(Opcode::Stwcx, 3, 4, 5, true),
                         X(Opcode::Stwcx, 3, 4, 5, true), X(Opcode::Lwzx, 7, 4, 5)}},
        {"lswi stswi", {X(Opcode::Lswi, 7, 4, 7), X(Opcode::Lswi, 12, 4, 0), X(Opcode::Lswi, 29, 4, 13),
                        X(Opcode::Stswi, 7, 6, 5), X(Opcode::Lswi, 3, 6, 1), X(Opcode::Lswi, 8, 6, 2),
                        X(Opcode::Lswi, 9, 6, 3)}},
        {"lswx stswx", {X(Opcode::Lswx, 7, 4, 5), X(Opcode::Stswx, 9, 6, 5)}},
        {"lmw stmw", {D(Opcode::Stmw, 24, 4, 8), D(Opcode::Lmw, 26, 6, -4), D(Opcode::Lmw, 3, 4, 0),
                      D(Opcode::Stmw, 30, 6, 16)}},
        {"lmw over base", {D(Opcode::Lmw, 4, 4, 0)}},
        {"dcbz icbi dcbf", {X(Opcode::Dcbz, 0, 4, 5), X(Opcode::DcbzL, 0, 6, 5), X(Opcode::Icbi, 0, 4, 5),
                            X(Opcode::Dcbf, 0, 4, 0), X(Opcode::Dcbst, 0, 6, 5), X(Opcode::Dcbi, 0, 4, 5),
                            X(Opcode::Dcbt, 0, 4, 5), X(Opcode::Sync, 0, 0, 0), 0x4C00012Cu /*isync*/}},
        {"update forms rA = rD", {D(Opcode::Lwzu, 4, 4, 8), D(Opcode::Lbzu, 6, 6, 1), X(Opcode::Lhzux, 4, 4, 5),
                                  D(Opcode::Stwu, 4, 4, 4), X(Opcode::Stbux, 6, 6, 5)}},
        {"byte reversed", {X(Opcode::Lwbrx, 3, 4, 5), X(Opcode::Lhbrx, 7, 4, 5), X(Opcode::Stwbrx, 7, 6, 5),
                           X(Opcode::Sthbrx, 3, 6, 0)}},
        {"eciwx ecowx", {X(Opcode::Eciwx, 3, 4, 5), X(Opcode::Ecowx, 7, 6, 5)}},
        {"psq rA=0", {PsqD(Opcode::PsqL, 1, 0, 0x100, 0, 2), PsqD(Opcode::PsqSt, 2, 0, 0x200, 1, 3),
                      PsqX(Opcode::PsqLx, 3, 0, 4, 0, 1), PsqX(Opcode::PsqStx, 4, 0, 6, 1, 5)}},
        {"psq forms", {PsqD(Opcode::PsqL, 1, 4, 8, 0, 2), PsqD(Opcode::PsqLu, 2, 4, 16, 1, 3),
                       PsqD(Opcode::PsqSt, 1, 6, -8, 0, 4), PsqD(Opcode::PsqStu, 2, 6, 24, 1, 5),
                       PsqX(Opcode::PsqLx, 3, 4, 5, 0, 6), PsqX(Opcode::PsqLux, 5, 4, 5, 1, 7),
                       PsqX(Opcode::PsqStx, 3, 6, 5, 0, 0), PsqX(Opcode::PsqStux, 5, 6, 5, 1, 1)}},
        {"rlwinm. quirk", {Rlwinm(3, 7, 0, 31, 0, true), Rlwinm(8, 7, 4, 28, 3, true), Rlwinm(9, 7, 8, 24, 7, true),
                           Rlwinm(10, 7, 24, 8, 31, true), Rlwinm(11, 7, 16, 16, 15, true)}},
        {"rlwinm forms", {Rlwinm(3, 7, 4, 0, 27), Rlwinm(8, 7, 28, 4, 31), Rlwinm(9, 7, 0, 16, 31),
                          Rlwinm(10, 7, 5, 0, 31), Rlwinm(11, 7, 8, 16, 23), Rlwinm(12, 7, 29, 0, 2)}},
        {"srawi 0, record forms", {X(Opcode::Srawi, 7, 3, 0, true), X(Opcode::Srawi, 8, 9, 31, true),
                                   X(Opcode::Sraw, 7, 10, 5, true)}},
        {"bl pc+4", {B(4, true), Mfspr(3, 8), Bc(20, 31, 4, true), Mfspr(7, 8), Bc(12, 2, 4, true), Mfspr(8, 8),
                     Bc(16, 0, 4, true), Mfspr(9, 8)}},
        {"bcl conditional", {Bc(12, 1, 12, true), Li(3, 1), B(12), Li(7, 2), kBlr, Li(8, 3)}},
        {"bdnz to self", {Li(3, 0), Bc(16, 0, 0), Li(7, 1)}},
        {"bc to next", {Bc(12, 2, 4), Bc(16, 0, 4), Li(3, 1)}},
        {"conditional bclr", {D(Opcode::Addi, 3, 0, 0), Cmpi(0, 7, 0), Bclr(12, 2), Li(3, 5), Bclr(4, 2), Li(8, 1)}},
        {"bdnzlr bdzlr", {Bclr(16, 0), Li(3, 1), Bclr(18, 0), Li(7, 1)}},
        // Calls to a two-word function at 0x80003018 (li r7,2; blr) that return to a `b` over it.
        {"bctrl", {Lis(9, 0x8000), Ori(9, 9, 0x3018), Mtspr(9, 9), kBctrl, Li(3, 1), B(12), Li(7, 2), kBlr}},
        {"bcctr conditional", {Lis(9, 0x8000), Ori(9, 9, 0x3018), Mtspr(9, 9), Bcctr(12, 2), Li(3, 7), Li(8, 9)}},
        {"bclrl", {Lis(9, 0x8000), Ori(9, 9, 0x3018), Mtspr(8, 9), Bclr(20, 0, true), Li(3, 1), B(12), Li(7, 2),
                   kBlr}},
        {"conditional bclrl", {Lis(9, 0x8000), Ori(9, 9, 0x3018), Mtspr(8, 9), Bclr(12, 2, true), Li(3, 1), B(12),
                               Li(7, 2), kBlr}},
        {"conditional bcctrl", {Lis(9, 0x8000), Ori(9, 9, 0x3018), Mtspr(9, 9), Bcctr(4, 1, true), Li(3, 1), B(12),
                                Li(7, 2), kBlr}},
        {"bdnz bcl", {Bc(16, 0, 12, true), Li(3, 1), B(12), Li(7, 2), kBlr, Li(8, 3)}},
        {"mtfs* sequence", {E(Opcode::Mtfsfi) | (6u << 23) | (1u << 12), E(Opcode::Mtfsb1) | (31u << 21),
                            E(Opcode::Mtfsb0) | (2u << 21), E(Opcode::Mtfsfi) | (7u << 23) | (3u << 12),
                            E(Opcode::Mcrfs) | (1u << 23) | (6u << 18), E(Opcode::Mtfsf) | (0xFFu << 17),
                            E(Opcode::Mtfsb1) | (3u << 21), E(Opcode::Mtfsb0) | (1u << 21),
                            E(Opcode::Mtfsf) | (0x81u << 17) | (2u << 11), E(Opcode::Mcrfs) | (0u << 18)}},
        {"mffs Rc forms", {E(Opcode::Mffs), E(Opcode::Mffs) | (5u << 21) | 1u, F3(Opcode::Fadd, 1, 2, 3) | 1u,
                           F3(Opcode::Fmr, 4, 0, 1) | 1u, F3(Opcode::Fadds, 6, 2, 3) | 1u,
                           F3(Opcode::PsMerge01, 7, 1, 2) | 1u, E(Opcode::Mtfsb1) | (20u << 21) | 1u}},
        {"fres frsqrte ps_res", {F3(Opcode::Fres, 1, 0, 1), F3(Opcode::Frsqrte, 2, 0, 1), F3(Opcode::PsRes, 3, 0, 2),
                                 F3(Opcode::PsRsqrte, 4, 0, 2), F3(Opcode::Fres, 5, 0, 0)}},
    };
    const uint64_t reps = EnvCount("POYO_FRONTEND_DIRECTED", 40);
    for (const Item& it : items) {
        for (uint64_t r = 0; r < reps; ++r) {
            Program p = Directed(it.name, it.code, rng);
            if (r & 1) {
                p.options.maxInstructions = 1 + static_cast<uint32_t>(r % 4);
                p.options.maxBlocks = 1 + static_cast<uint32_t>(r % 3);
            }
            if (r % 3 == 2) {  // FPSCR with a rounding mode and NI
                p.init.fpscr = rng.Below(8);
            }
            std::string diff;
            if (!d.Run(p, &diff)) {
                CHECK_MSG(false, "%s", diff.c_str());
                break;
            }
        }
    }
    std::fprintf(stderr, "frontend directed: %llu programs, %llu compared, %llu skipped\n",
                 static_cast<unsigned long long>(d.stats().programs),
                 static_cast<unsigned long long>(d.stats().compared),
                 static_cast<unsigned long long>(d.stats().skipped));
}
