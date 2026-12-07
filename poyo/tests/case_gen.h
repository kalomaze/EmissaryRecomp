// SPDX-License-Identifier: GPL-2.0-or-later
//
// Poyo test case generator: random and directed PowerPC 750CL instruction sequences per instruction family.
// Deterministic: the same (family, count, seed) gives the same cases on every host.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace oracle {

inline constexpr uint32_t kDefaultStart = 0x80003000;
inline constexpr uint32_t kDataBase = 0x80100000;
inline constexpr uint32_t kDefaultMsr = 0x00002032;

struct RegState {
    uint32_t gpr[32];
    uint32_t cr;
    uint32_t lr;
    uint32_t ctr;
    uint32_t xer;
    uint32_t fpscr;
    uint32_t msr;
    uint32_t gqr[8];
    uint64_t fpr[32][2];  // [i][0] = ps0 bits, [i][1] = ps1 bits
};

struct MemInit {
    uint32_t address = 0;
    std::vector<uint8_t> bytes;
};

struct MemRange {
    uint32_t address = 0;
    uint32_t length = 0;
};

struct Case {
    uint32_t id = 0;
    std::string name;
    uint32_t start = kDefaultStart;
    uint32_t maxInstructions = 0;
    RegState init{};
    std::vector<uint32_t> code;
    std::vector<MemInit> memInit;
    std::vector<MemRange> memRead;

    uint32_t EndPc() const { return start + 4u * static_cast<uint32_t>(code.size()); }
    uint32_t MaxInstructions() const { return maxInstructions != 0 ? maxInstructions : 100000u; }
};

namespace gen {

enum class Family : uint32_t {
    IntArith,     // add/sub/neg/mul/div with carries, overflow (OE) and record forms, logical, extsb/h, cntlzw
    IntSpecial,   // directed: XO / logical ops over special integer pairs
    Rotate,       // rlwinm / rlwnm / rlwimi / slw / srw / sraw / srawi (+ record)
    CompareCr,    // cmp / cmpl / cmpi / cmpli, CR logic, mcrf, mcrxr, mfcr, mtcrf, mtxer/mfxer
    Branch,       // b / bl / bc (all BO forms, CTR), bclr / bcctr (+ LK), loops with bdnz
    LoadStore,    // integer loads / stores incl. update, indexed, byte-reversed, string, multiple, dcbz
    FpLoadStore,  // lfs / lfd / stfs / stfd (+u, x), stfiwx with special values
    FpDouble,     // fadd fsub fmul fdiv fmadd fmsub fnmadd fnmsub fneg fabs fnabs fmr (+ record)
    FpSingle,     // fadds ... fnmadds, frsp
    FpSpecial,    // directed: double / single / paired arithmetic over special values
    FpRounding,   // directed: tie and near-tie values through frsp / single ops under all RN, NI on/off
    FpEstimate,   // fres, frsqrte, ps_res, ps_rsqrte
    FpConvert,    // fctiw, fctiwz (+ stfiwx), frsp
    FpCompare,    // fcmpu, fcmpo, fsel, ps_cmpu0/1, ps_cmpo0/1, ps_sel
    Fpscr,        // mffs, mtfsf, mtfsfi, mtfsb0, mtfsb1, mcrfs, with arithmetic after them
    Paired,       // ps_* arithmetic, merges, sums, muls/madds
    Quantized,    // psq_l / psq_lu / psq_lx / psq_lux / psq_st / psq_stu / psq_stx / psq_stux, all GQR types / scales
    Mixed,        // random mixes of the non-memory families (register allocation pressure)
    Count
};

const char* FamilyName(Family f);
std::vector<Family> AllFamilies();

struct GenOptions {
    uint64_t seed = 1;
    uint32_t count = 200;
    uint32_t start = kDefaultStart;
};

std::vector<Case> Generate(Family f, const GenOptions& opts);

}  // namespace gen
}  // namespace oracle
