// Poyo: the Gekko / Broadway instruction decoder.
//
// Decoding follows Dolphin's tables (Source/Core/Core/PowerPC/PPCTables.cpp) exactly: the primary opcode, then for
// primary 4 / 19 / 31 / 63 the 10-bit extended opcode (bits 21..30), for 59 the 5-bit one (bits 26..30); A-form
// entries of tables 4 and 63 match every value of the bits above their 5-bit opcode, the psq_*x entries of table 4
// every value of the bits above their 6-bit opcode. Reserved instruction bits are never checked (Dolphin does not),
// so every word Dolphin executes decodes here to the same instruction, and every word Dolphin rejects is Invalid.
//
// One Opcode per instruction; the OE (overflow-enable) and Rc (record) bits are not part of the opcode: `addo.` is
// Opcode::Add with Oe(word) and Rc(word) set (Info(op).flags says whether the bit means anything). The primary
// opcodes that always record (addic., andi., andis.) and stwcx. have their own Opcodes.
//
// Everything a frontend needs to lower an instruction without re-decoding is here: field extractors (constexpr,
// named after the PowerPC manual's fields), per-opcode flags (control flow, memory access and size, register
// operands read and written, CR / XER / FPSCR effects) and AnalyzeBranch.
#pragma once

#include <cstddef>
#include <cstdint>

namespace poyo::isa {

// --- per-opcode flags (OpInfo::flags)
inline constexpr uint64_t kOpBranch = 1ull << 0;          // b, bc, bclr, bcctr (a call when Lk(word))
inline constexpr uint64_t kOpIndirect = 1ull << 1;        // the target comes from LR (bclr) or CTR (bcctr)
inline constexpr uint64_t kOpEndsRegion = 1ull << 2;      // always leaves to the embedder: sc, rfi (and Invalid)
inline constexpr uint64_t kOpTrap = 1ull << 3;            // tw / twi: may leave (ExitReason::Trap)
inline constexpr uint64_t kOpLoad = 1ull << 4;            // reads guest memory
inline constexpr uint64_t kOpStore = 1ull << 5;           // writes guest memory
inline constexpr uint64_t kOpIndexed = 1ull << 6;         // EA = (rA|0) + rB (else (rA|0) + displacement)
inline constexpr uint64_t kOpUpdate = 1ull << 7;          // writes the EA back to rA
inline constexpr uint64_t kOpSignExtend = 1ull << 8;      // lha, lhau, lhax, lhaux
inline constexpr uint64_t kOpByteReverse = 1ull << 9;     // lwbrx, lhbrx, stwbrx, sthbrx
inline constexpr uint64_t kOpFloat = 1ull << 10;          // reads or writes FPRs
inline constexpr uint64_t kOpPaired = 1ull << 11;         // paired single: both lanes are operands / results
inline constexpr uint64_t kOpQuantized = 1ull << 12;      // psq_*: access size and conversion from a GQR
inline constexpr uint64_t kOpMultiple = 1ull << 13;       // lmw, stmw, lswi, lswx, stswi, stswx: several GPRs
inline constexpr uint64_t kOpInvalidate = 1ull << 14;     // icbi, dcbst, dcbf, dcbi: Bus::invalidate(EA & ~31, 32)
inline constexpr uint64_t kOpRc = 1ull << 15;             // Rc(word) set: writes CR0 (integer) or CR1 (float)
inline constexpr uint64_t kOpSetsCr0 = 1ull << 16;        // always writes CR0 (addic., andi., andis., stwcx.)
inline constexpr uint64_t kOpOe = 1ull << 17;             // Oe(word) set: writes XER[OV], may set XER[SO]
inline constexpr uint64_t kOpReadsCa = 1ull << 18;        // reads XER[CA]
inline constexpr uint64_t kOpWritesCa = 1ull << 19;       // writes XER[CA]
inline constexpr uint64_t kOpWritesCrf = 1ull << 20;      // writes CR field CrfD(word)
inline constexpr uint64_t kOpWritesCrBit = 1ull << 21;    // writes CR bit CrbD(word) (CR logic)
inline constexpr uint64_t kOpReadsCr = 1ull << 22;        // reads CR bits / fields (bc*, CR logic, mcrf, mfcr)
inline constexpr uint64_t kOpWritesCrAll = 1ull << 23;    // mtcrf: writes the fields Crm(word) selects
inline constexpr uint64_t kOpPrivileged = 1ull << 24;     // supervisor-level (MSR[PR]=1 would raise a program exc.)
inline constexpr uint64_t kOpReadsFpscr = 1ull << 25;
inline constexpr uint64_t kOpWritesFpscr = 1ull << 26;    // changes FPSCR (and so the host FP environment)
inline constexpr uint64_t kOpSpr = 1ull << 27;            // mfspr, mtspr, mftb
inline constexpr uint64_t kOpNoEffect = 1ull << 28;       // no architectural effect here (sync, isync, dcbt, ...)
inline constexpr uint64_t kOpSingle = 1ull << 29;         // scalar result rounded to single, written to ps0 and ps1
inline constexpr uint64_t kOpReservation = 1ull << 30;    // lwarx / stwcx.: State::reserve, reserveAddress
inline constexpr uint64_t kOpReadsXer = 1ull << 31;       // reads XER beyond CA/SO (lswx/stswx byte count, mcrxr)
inline constexpr uint64_t kOpWritesXer = 1ull << 32;      // writes XER as a whole (mcrxr clears SO/OV/CA)
inline constexpr uint64_t kOpMsr = 1ull << 33;            // reads or writes MSR (mfmsr, mtmsr, rfi)
inline constexpr uint64_t kOpZeroLine = 1ull << 34;       // dcbz, dcbz_l: zeroes the 32-byte line at EA & ~31
// Register operands. GPR fields: D = bits 6..10 (rD or rS), A = bits 11..15, B = bits 16..20.
inline constexpr uint64_t kOpInA = 1ull << 40;   // reads rA (r0 is r0)
inline constexpr uint64_t kOpInA0 = 1ull << 41;  // reads rA, or the value 0 when the field is 0
inline constexpr uint64_t kOpInB = 1ull << 42;   // reads rB
inline constexpr uint64_t kOpInS = 1ull << 43;   // reads the D field as rS
inline constexpr uint64_t kOpOutD = 1ull << 44;  // writes rD
inline constexpr uint64_t kOpOutA = 1ull << 45;  // writes rA
inline constexpr uint64_t kOpInFA = 1ull << 46;  // reads frA (bits 11..15)
inline constexpr uint64_t kOpInFB = 1ull << 47;  // reads frB (bits 16..20)
inline constexpr uint64_t kOpInFC = 1ull << 48;  // reads frC (bits 21..25)
inline constexpr uint64_t kOpInFS = 1ull << 49;  // reads frS (bits 6..10, stores)
inline constexpr uint64_t kOpOutFD = 1ull << 50; // writes frD (bits 6..10)
inline constexpr uint64_t kOpKeepsPs1 = 1ull << 51;  // writes frD's ps0 only: ps1 keeps its old value

// Operand layout, for the disassembler (and a hint for tools).
enum class Form : uint8_t {
    None,       // no operands
    DASimm,     // rD, rA, SIMM
    ASUimm,     // rA, rS, UIMM
    CmpImm,     // crfD, rA, SIMM / UIMM
    Cmp,        // crfD, rA, rB
    DAB,        // rD, rA, rB
    DA,         // rD, rA
    ASB,        // rA, rS, rB
    AS,         // rA, rS
    ASSh,       // rA, rS, SH
    Rlwinm,     // rA, rS, SH, MB, ME
    Rlwnm,      // rA, rS, rB, MB, ME
    MemD,       // rD/rS, d(rA)
    MemX,       // rD/rS, rA, rB
    FMemD,      // frD/frS, d(rA)
    FMemX,      // frD/frS, rA, rB
    PsqD,       // frD/frS, d(rA), W, I
    PsqX,       // frD/frS, rA, rB, W, I
    StringImm,  // rD/rS, rA, NB
    AB,         // rA, rB
    BranchI,    // target
    BranchC,    // BO, BI, target
    BranchR,    // BO, BI (bclr / bcctr)
    CrLogic,    // crbD, crbA, crbB
    CrfCrf,     // crfD, crfS
    Crf,        // crfD
    Tw,         // TO, rA, rB
    Twi,        // TO, rA, SIMM
    Mfspr,      // rD, SPR
    Mtspr,      // SPR, rS
    Mftb,       // rD, TBR
    D,          // rD
    S,          // rS
    Mtcrf,      // CRM, rS
    Mfsr,       // rD, SR
    Mtsr,       // SR, rS
    Mfsrin,     // rD, rB
    Mtsrin,     // rS, rB
    Bonly,      // rB
    FDAB,       // frD, frA, frB
    FDAC,       // frD, frA, frC
    FDACB,      // frD, frA, frC, frB
    FDB,        // frD, frB
    FCmp,       // crfD, frA, frB
    FD,         // frD
    Mtfsf,      // FM, frB
    Mtfsfi,     // crfD, IMM
    Mtfsb,      // crbD
};

// How a table entry matches the extended opcode (decode tables, Encode).
enum class XoKind : uint8_t {
    None,   // primary opcode alone
    X10,    // the 10-bit extended opcode exactly
    X10Oe,  // the 10-bit extended opcode with OE (bit 21) either value
    X5,     // a 5-bit extended opcode (bits 26..30), bits 21..25 any value (A-form)
    X6,     // a 6-bit extended opcode (bits 25..30), bits 21..24 any value (psq_*x)
};

// The instruction table: X(Name, mnemonic, Form, flags, memory size in bytes (0: variable or none), primary, xo,
// XoKind). Order is the enum order; Invalid is 0.
#define POYO_PPC_OPCODES(X)                                                                                         \
    X(Invalid, "(invalid)", None, kOpEndsRegion, 0, 0, 0, None)                                                     \
    /* primary opcodes */                                                                                           \
    X(Twi, "twi", Twi, kOpTrap | kOpInA, 0, 3, 0, None)                                                             \
    X(Mulli, "mulli", DASimm, kOpInA | kOpOutD, 0, 7, 0, None)                                                      \
    X(Subfic, "subfic", DASimm, kOpInA | kOpOutD | kOpWritesCa, 0, 8, 0, None)                                      \
    X(Cmpli, "cmpli", CmpImm, kOpInA | kOpWritesCrf, 0, 10, 0, None)                                                \
    X(Cmpi, "cmpi", CmpImm, kOpInA | kOpWritesCrf, 0, 11, 0, None)                                                  \
    X(Addic, "addic", DASimm, kOpInA | kOpOutD | kOpWritesCa, 0, 12, 0, None)                                       \
    X(AddicRc, "addic.", DASimm, kOpInA | kOpOutD | kOpWritesCa | kOpSetsCr0, 0, 13, 0, None)                       \
    X(Addi, "addi", DASimm, kOpInA0 | kOpOutD, 0, 14, 0, None)                                                      \
    X(Addis, "addis", DASimm, kOpInA0 | kOpOutD, 0, 15, 0, None)                                                    \
    X(Bc, "bc", BranchC, kOpBranch | kOpReadsCr, 0, 16, 0, None)                                                    \
    X(Sc, "sc", None, kOpEndsRegion, 0, 17, 0, None)                                                                \
    X(B, "b", BranchI, kOpBranch, 0, 18, 0, None)                                                                   \
    X(Rlwimi, "rlwimi", Rlwinm, kOpInS | kOpInA | kOpOutA | kOpRc, 0, 20, 0, None)                                  \
    X(Rlwinm, "rlwinm", Rlwinm, kOpInS | kOpOutA | kOpRc, 0, 21, 0, None)                                           \
    X(Rlwnm, "rlwnm", Rlwnm, kOpInS | kOpInB | kOpOutA | kOpRc, 0, 23, 0, None)                                     \
    X(Ori, "ori", ASUimm, kOpInS | kOpOutA, 0, 24, 0, None)                                                         \
    X(Oris, "oris", ASUimm, kOpInS | kOpOutA, 0, 25, 0, None)                                                       \
    X(Xori, "xori", ASUimm, kOpInS | kOpOutA, 0, 26, 0, None)                                                       \
    X(Xoris, "xoris", ASUimm, kOpInS | kOpOutA, 0, 27, 0, None)                                                     \
    X(AndiRc, "andi.", ASUimm, kOpInS | kOpOutA | kOpSetsCr0, 0, 28, 0, None)                                       \
    X(AndisRc, "andis.", ASUimm, kOpInS | kOpOutA | kOpSetsCr0, 0, 29, 0, None)                                     \
    X(Lwz, "lwz", MemD, kOpLoad | kOpInA0 | kOpOutD, 4, 32, 0, None)                                                \
    X(Lwzu, "lwzu", MemD, kOpLoad | kOpUpdate | kOpInA | kOpOutA | kOpOutD, 4, 33, 0, None)                         \
    X(Lbz, "lbz", MemD, kOpLoad | kOpInA0 | kOpOutD, 1, 34, 0, None)                                                \
    X(Lbzu, "lbzu", MemD, kOpLoad | kOpUpdate | kOpInA | kOpOutA | kOpOutD, 1, 35, 0, None)                         \
    X(Stw, "stw", MemD, kOpStore | kOpInA0 | kOpInS, 4, 36, 0, None)                                                \
    X(Stwu, "stwu", MemD, kOpStore | kOpUpdate | kOpInA | kOpInS | kOpOutA, 4, 37, 0, None)                         \
    X(Stb, "stb", MemD, kOpStore | kOpInA0 | kOpInS, 1, 38, 0, None)                                                \
    X(Stbu, "stbu", MemD, kOpStore | kOpUpdate | kOpInA | kOpInS | kOpOutA, 1, 39, 0, None)                         \
    X(Lhz, "lhz", MemD, kOpLoad | kOpInA0 | kOpOutD, 2, 40, 0, None)                                                \
    X(Lhzu, "lhzu", MemD, kOpLoad | kOpUpdate | kOpInA | kOpOutA | kOpOutD, 2, 41, 0, None)                         \
    X(Lha, "lha", MemD, kOpLoad | kOpSignExtend | kOpInA0 | kOpOutD, 2, 42, 0, None)                                \
    X(Lhau, "lhau", MemD, kOpLoad | kOpSignExtend | kOpUpdate | kOpInA | kOpOutA | kOpOutD, 2, 43, 0, None)         \
    X(Sth, "sth", MemD, kOpStore | kOpInA0 | kOpInS, 2, 44, 0, None)                                                \
    X(Sthu, "sthu", MemD, kOpStore | kOpUpdate | kOpInA | kOpInS | kOpOutA, 2, 45, 0, None)                         \
    X(Lmw, "lmw", MemD, kOpLoad | kOpMultiple | kOpInA0, 0, 46, 0, None)                                            \
    X(Stmw, "stmw", MemD, kOpStore | kOpMultiple | kOpInA0, 0, 47, 0, None)                                         \
    X(Lfs, "lfs", FMemD, kOpLoad | kOpFloat | kOpInA0 | kOpOutFD, 4, 48, 0, None)                                   \
    X(Lfsu, "lfsu", FMemD, kOpLoad | kOpFloat | kOpUpdate | kOpInA | kOpOutA | kOpOutFD, 4, 49, 0, None)            \
    X(Lfd, "lfd", FMemD, kOpLoad | kOpFloat | kOpInA0 | kOpOutFD | kOpKeepsPs1, 8, 50, 0, None)                     \
    X(Lfdu, "lfdu", FMemD, kOpLoad | kOpFloat | kOpUpdate | kOpInA | kOpOutA | kOpOutFD | kOpKeepsPs1, 8, 51, 0,     \
      None)                                                                                                         \
    X(Stfs, "stfs", FMemD, kOpStore | kOpFloat | kOpInA0 | kOpInFS, 4, 52, 0, None)                                 \
    X(Stfsu, "stfsu", FMemD, kOpStore | kOpFloat | kOpUpdate | kOpInA | kOpInFS | kOpOutA, 4, 53, 0, None)          \
    X(Stfd, "stfd", FMemD, kOpStore | kOpFloat | kOpInA0 | kOpInFS, 8, 54, 0, None)                                 \
    X(Stfdu, "stfdu", FMemD, kOpStore | kOpFloat | kOpUpdate | kOpInA | kOpInFS | kOpOutA, 8, 55, 0, None)          \
    X(PsqL, "psq_l", PsqD, kOpLoad | kOpFloat | kOpPaired | kOpQuantized | kOpInA0 | kOpOutFD, 0, 56, 0, None)      \
    X(PsqLu, "psq_lu", PsqD,                                                                                        \
      kOpLoad | kOpFloat | kOpPaired | kOpQuantized | kOpUpdate | kOpInA | kOpOutA | kOpOutFD, 0, 57, 0, None)      \
    X(PsqSt, "psq_st", PsqD, kOpStore | kOpFloat | kOpPaired | kOpQuantized | kOpInA0 | kOpInFS, 0, 60, 0, None)    \
    X(PsqStu, "psq_stu", PsqD,                                                                                      \
      kOpStore | kOpFloat | kOpPaired | kOpQuantized | kOpUpdate | kOpInA | kOpInFS | kOpOutA, 0, 61, 0, None)      \
    /* table 4: paired singles */                                                                                   \
    X(PsCmpu0, "ps_cmpu0", FCmp, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpWritesCrf, 0, 4, 0, X10)             \
    X(PsCmpo0, "ps_cmpo0", FCmp, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpWritesCrf, 0, 4, 32, X10)            \
    X(PsNeg, "ps_neg", FDB, kOpFloat | kOpPaired | kOpInFB | kOpOutFD | kOpRc, 0, 4, 40, X10)                       \
    X(PsCmpu1, "ps_cmpu1", FCmp, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpWritesCrf, 0, 4, 64, X10)            \
    X(PsMr, "ps_mr", FDB, kOpFloat | kOpPaired | kOpInFB | kOpOutFD | kOpRc, 0, 4, 72, X10)                         \
    X(PsCmpo1, "ps_cmpo1", FCmp, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpWritesCrf, 0, 4, 96, X10)            \
    X(PsNabs, "ps_nabs", FDB, kOpFloat | kOpPaired | kOpInFB | kOpOutFD | kOpRc, 0, 4, 136, X10)                    \
    X(PsAbs, "ps_abs", FDB, kOpFloat | kOpPaired | kOpInFB | kOpOutFD | kOpRc, 0, 4, 264, X10)                      \
    X(PsMerge00, "ps_merge00", FDAB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpOutFD | kOpRc, 0, 4, 528, X10)   \
    X(PsMerge01, "ps_merge01", FDAB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpOutFD | kOpRc, 0, 4, 560, X10)   \
    X(PsMerge10, "ps_merge10", FDAB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpOutFD | kOpRc, 0, 4, 592, X10)   \
    X(PsMerge11, "ps_merge11", FDAB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpOutFD | kOpRc, 0, 4, 624, X10)   \
    X(DcbzL, "dcbz_l", AB, kOpStore | kOpZeroLine | kOpIndexed | kOpInA0 | kOpInB, 32, 4, 1014, X10)                \
    X(PsSum0, "ps_sum0", FDACB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpRc, 0, 4, 10, X5) \
    X(PsSum1, "ps_sum1", FDACB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpRc, 0, 4, 11, X5) \
    X(PsMuls0, "ps_muls0", FDAC, kOpFloat | kOpPaired | kOpInFA | kOpInFC | kOpOutFD | kOpRc, 0, 4, 12, X5)         \
    X(PsMuls1, "ps_muls1", FDAC, kOpFloat | kOpPaired | kOpInFA | kOpInFC | kOpOutFD | kOpRc, 0, 4, 13, X5)         \
    X(PsMadds0, "ps_madds0", FDACB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpRc, 0, 4,    \
      14, X5)                                                                                                       \
    X(PsMadds1, "ps_madds1", FDACB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpRc, 0, 4,    \
      15, X5)                                                                                                       \
    X(PsDiv, "ps_div", FDAB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpOutFD | kOpRc, 0, 4, 18, X5)             \
    X(PsSub, "ps_sub", FDAB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpOutFD | kOpRc, 0, 4, 20, X5)             \
    X(PsAdd, "ps_add", FDAB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpOutFD | kOpRc, 0, 4, 21, X5)             \
    X(PsSel, "ps_sel", FDACB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpRc, 0, 4, 23, X5)   \
    X(PsRes, "ps_res", FDB, kOpFloat | kOpPaired | kOpInFB | kOpOutFD | kOpRc, 0, 4, 24, X5)                        \
    X(PsMul, "ps_mul", FDAC, kOpFloat | kOpPaired | kOpInFA | kOpInFC | kOpOutFD | kOpRc, 0, 4, 25, X5)             \
    X(PsRsqrte, "ps_rsqrte", FDB, kOpFloat | kOpPaired | kOpInFB | kOpOutFD | kOpRc, 0, 4, 26, X5)                  \
    X(PsMsub, "ps_msub", FDACB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpRc, 0, 4, 28, X5) \
    X(PsMadd, "ps_madd", FDACB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpRc, 0, 4, 29, X5) \
    X(PsNmsub, "ps_nmsub", FDACB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpRc, 0, 4, 30,  \
      X5)                                                                                                           \
    X(PsNmadd, "ps_nmadd", FDACB, kOpFloat | kOpPaired | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpRc, 0, 4, 31,  \
      X5)                                                                                                           \
    X(PsqLx, "psq_lx", PsqX, kOpLoad | kOpFloat | kOpPaired | kOpQuantized | kOpIndexed | kOpInA0 | kOpInB |        \
      kOpOutFD, 0, 4, 6, X6)                                                                                        \
    X(PsqStx, "psq_stx", PsqX, kOpStore | kOpFloat | kOpPaired | kOpQuantized | kOpIndexed | kOpInA0 | kOpInB |     \
      kOpInFS, 0, 4, 7, X6)                                                                                         \
    X(PsqLux, "psq_lux", PsqX, kOpLoad | kOpFloat | kOpPaired | kOpQuantized | kOpIndexed | kOpUpdate | kOpInA |    \
      kOpInB | kOpOutA | kOpOutFD, 0, 4, 38, X6)                                                                    \
    X(PsqStux, "psq_stux", PsqX, kOpStore | kOpFloat | kOpPaired | kOpQuantized | kOpIndexed | kOpUpdate | kOpInA | \
      kOpInB | kOpInFS | kOpOutA, 0, 4, 39, X6)                                                                     \
    /* table 19 */                                                                                                  \
    X(Mcrf, "mcrf", CrfCrf, kOpReadsCr | kOpWritesCrf, 0, 19, 0, X10)                                               \
    X(Bclr, "bclr", BranchR, kOpBranch | kOpIndirect | kOpReadsCr, 0, 19, 16, X10)                                  \
    X(Crnor, "crnor", CrLogic, kOpReadsCr | kOpWritesCrBit, 0, 19, 33, X10)                                         \
    X(Rfi, "rfi", None, kOpEndsRegion | kOpPrivileged | kOpMsr, 0, 19, 50, X10)                                     \
    X(Crandc, "crandc", CrLogic, kOpReadsCr | kOpWritesCrBit, 0, 19, 129, X10)                                      \
    X(Isync, "isync", None, kOpNoEffect, 0, 19, 150, X10)                                                           \
    X(Crxor, "crxor", CrLogic, kOpReadsCr | kOpWritesCrBit, 0, 19, 193, X10)                                        \
    X(Crnand, "crnand", CrLogic, kOpReadsCr | kOpWritesCrBit, 0, 19, 225, X10)                                      \
    X(Crand, "crand", CrLogic, kOpReadsCr | kOpWritesCrBit, 0, 19, 257, X10)                                        \
    X(Creqv, "creqv", CrLogic, kOpReadsCr | kOpWritesCrBit, 0, 19, 289, X10)                                        \
    X(Crorc, "crorc", CrLogic, kOpReadsCr | kOpWritesCrBit, 0, 19, 417, X10)                                        \
    X(Cror, "cror", CrLogic, kOpReadsCr | kOpWritesCrBit, 0, 19, 449, X10)                                          \
    X(Bcctr, "bcctr", BranchR, kOpBranch | kOpIndirect | kOpReadsCr, 0, 19, 528, X10)                               \
    /* table 31 */                                                                                                  \
    X(Cmp, "cmp", Cmp, kOpInA | kOpInB | kOpWritesCrf, 0, 31, 0, X10)                                               \
    X(Tw, "tw", Tw, kOpTrap | kOpInA | kOpInB, 0, 31, 4, X10)                                                       \
    X(Subfc, "subfc", DAB, kOpInA | kOpInB | kOpOutD | kOpWritesCa | kOpRc | kOpOe, 0, 31, 8, X10Oe)                \
    X(Addc, "addc", DAB, kOpInA | kOpInB | kOpOutD | kOpWritesCa | kOpRc | kOpOe, 0, 31, 10, X10Oe)                 \
    X(Mulhwu, "mulhwu", DAB, kOpInA | kOpInB | kOpOutD | kOpRc, 0, 31, 11, X10)                                     \
    X(Mfcr, "mfcr", D, kOpReadsCr | kOpOutD, 0, 31, 19, X10)                                                        \
    X(Lwarx, "lwarx", MemX, kOpLoad | kOpReservation | kOpIndexed | kOpInA0 | kOpInB | kOpOutD, 4, 31, 20, X10)     \
    X(Lwzx, "lwzx", MemX, kOpLoad | kOpIndexed | kOpInA0 | kOpInB | kOpOutD, 4, 31, 23, X10)                        \
    X(Slw, "slw", ASB, kOpInS | kOpInB | kOpOutA | kOpRc, 0, 31, 24, X10)                                           \
    X(Cntlzw, "cntlzw", AS, kOpInS | kOpOutA | kOpRc, 0, 31, 26, X10)                                               \
    X(And, "and", ASB, kOpInS | kOpInB | kOpOutA | kOpRc, 0, 31, 28, X10)                                           \
    X(Cmpl, "cmpl", Cmp, kOpInA | kOpInB | kOpWritesCrf, 0, 31, 32, X10)                                            \
    X(Subf, "subf", DAB, kOpInA | kOpInB | kOpOutD | kOpRc | kOpOe, 0, 31, 40, X10Oe)                               \
    X(Dcbst, "dcbst", AB, kOpInvalidate | kOpIndexed | kOpInA0 | kOpInB, 32, 31, 54, X10)                           \
    X(Lwzux, "lwzux", MemX, kOpLoad | kOpIndexed | kOpUpdate | kOpInA | kOpInB | kOpOutA | kOpOutD, 4, 31, 55, X10) \
    X(Andc, "andc", ASB, kOpInS | kOpInB | kOpOutA | kOpRc, 0, 31, 60, X10)                                         \
    X(Mulhw, "mulhw", DAB, kOpInA | kOpInB | kOpOutD | kOpRc, 0, 31, 75, X10)                                       \
    X(Mfmsr, "mfmsr", D, kOpPrivileged | kOpMsr | kOpOutD, 0, 31, 83, X10)                                          \
    X(Dcbf, "dcbf", AB, kOpInvalidate | kOpIndexed | kOpInA0 | kOpInB, 32, 31, 86, X10)                             \
    X(Lbzx, "lbzx", MemX, kOpLoad | kOpIndexed | kOpInA0 | kOpInB | kOpOutD, 1, 31, 87, X10)                        \
    X(Neg, "neg", DA, kOpInA | kOpOutD | kOpRc | kOpOe, 0, 31, 104, X10Oe)                                          \
    X(Lbzux, "lbzux", MemX, kOpLoad | kOpIndexed | kOpUpdate | kOpInA | kOpInB | kOpOutA | kOpOutD, 1, 31, 119,     \
      X10)                                                                                                          \
    X(Nor, "nor", ASB, kOpInS | kOpInB | kOpOutA | kOpRc, 0, 31, 124, X10)                                          \
    X(Subfe, "subfe", DAB, kOpInA | kOpInB | kOpOutD | kOpReadsCa | kOpWritesCa | kOpRc | kOpOe, 0, 31, 136, X10Oe) \
    X(Adde, "adde", DAB, kOpInA | kOpInB | kOpOutD | kOpReadsCa | kOpWritesCa | kOpRc | kOpOe, 0, 31, 138, X10Oe)   \
    X(Mtcrf, "mtcrf", Mtcrf, kOpInS | kOpReadsCr | kOpWritesCrAll, 0, 31, 144, X10)                                 \
    X(Mtmsr, "mtmsr", S, kOpPrivileged | kOpMsr | kOpInS, 0, 31, 146, X10)                                          \
    X(Stwcx, "stwcx.", MemX, kOpStore | kOpReservation | kOpIndexed | kOpInA0 | kOpInB | kOpInS | kOpSetsCr0, 4,    \
      31, 150, X10)                                                                                                 \
    X(Stwx, "stwx", MemX, kOpStore | kOpIndexed | kOpInA0 | kOpInB | kOpInS, 4, 31, 151, X10)                       \
    X(Stwux, "stwux", MemX, kOpStore | kOpIndexed | kOpUpdate | kOpInA | kOpInB | kOpInS | kOpOutA, 4, 31, 183,     \
      X10)                                                                                                          \
    X(Subfze, "subfze", DA, kOpInA | kOpOutD | kOpReadsCa | kOpWritesCa | kOpRc | kOpOe, 0, 31, 200, X10Oe)         \
    X(Addze, "addze", DA, kOpInA | kOpOutD | kOpReadsCa | kOpWritesCa | kOpRc | kOpOe, 0, 31, 202, X10Oe)           \
    X(Mtsr, "mtsr", Mtsr, kOpPrivileged | kOpInS, 0, 31, 210, X10)                                                  \
    X(Stbx, "stbx", MemX, kOpStore | kOpIndexed | kOpInA0 | kOpInB | kOpInS, 1, 31, 215, X10)                       \
    X(Subfme, "subfme", DA, kOpInA | kOpOutD | kOpReadsCa | kOpWritesCa | kOpRc | kOpOe, 0, 31, 232, X10Oe)         \
    X(Addme, "addme", DA, kOpInA | kOpOutD | kOpReadsCa | kOpWritesCa | kOpRc | kOpOe, 0, 31, 234, X10Oe)           \
    X(Mullw, "mullw", DAB, kOpInA | kOpInB | kOpOutD | kOpRc | kOpOe, 0, 31, 235, X10Oe)                            \
    X(Mtsrin, "mtsrin", Mtsrin, kOpPrivileged | kOpInS | kOpInB, 0, 31, 242, X10)                                   \
    X(Dcbtst, "dcbtst", AB, kOpNoEffect, 0, 31, 246, X10)                                                           \
    X(Stbux, "stbux", MemX, kOpStore | kOpIndexed | kOpUpdate | kOpInA | kOpInB | kOpInS | kOpOutA, 1, 31, 247,     \
      X10)                                                                                                          \
    X(Add, "add", DAB, kOpInA | kOpInB | kOpOutD | kOpRc | kOpOe, 0, 31, 266, X10Oe)                                \
    X(Dcbt, "dcbt", AB, kOpNoEffect, 0, 31, 278, X10)                                                               \
    X(Lhzx, "lhzx", MemX, kOpLoad | kOpIndexed | kOpInA0 | kOpInB | kOpOutD, 2, 31, 279, X10)                       \
    X(Eqv, "eqv", ASB, kOpInS | kOpInB | kOpOutA | kOpRc, 0, 31, 284, X10)                                          \
    X(Tlbie, "tlbie", Bonly, kOpPrivileged | kOpNoEffect | kOpInB, 0, 31, 306, X10)                                 \
    X(Eciwx, "eciwx", MemX, kOpLoad | kOpIndexed | kOpInA0 | kOpInB | kOpOutD, 4, 31, 310, X10)                     \
    X(Lhzux, "lhzux", MemX, kOpLoad | kOpIndexed | kOpUpdate | kOpInA | kOpInB | kOpOutA | kOpOutD, 2, 31, 311,     \
      X10)                                                                                                          \
    X(Xor, "xor", ASB, kOpInS | kOpInB | kOpOutA | kOpRc, 0, 31, 316, X10)                                          \
    X(Mfspr, "mfspr", Mfspr, kOpSpr | kOpOutD, 0, 31, 339, X10)                                                     \
    X(Lhax, "lhax", MemX, kOpLoad | kOpSignExtend | kOpIndexed | kOpInA0 | kOpInB | kOpOutD, 2, 31, 343, X10)       \
    X(Mftb, "mftb", Mftb, kOpSpr | kOpOutD, 0, 31, 371, X10)                                                        \
    X(Lhaux, "lhaux", MemX, kOpLoad | kOpSignExtend | kOpIndexed | kOpUpdate | kOpInA | kOpInB | kOpOutA | kOpOutD, \
      2, 31, 375, X10)                                                                                              \
    X(Sthx, "sthx", MemX, kOpStore | kOpIndexed | kOpInA0 | kOpInB | kOpInS, 2, 31, 407, X10)                       \
    X(Orc, "orc", ASB, kOpInS | kOpInB | kOpOutA | kOpRc, 0, 31, 412, X10)                                          \
    X(Ecowx, "ecowx", MemX, kOpStore | kOpIndexed | kOpInA0 | kOpInB | kOpInS, 4, 31, 438, X10)                     \
    X(Sthux, "sthux", MemX, kOpStore | kOpIndexed | kOpUpdate | kOpInA | kOpInB | kOpInS | kOpOutA, 2, 31, 439,     \
      X10)                                                                                                          \
    X(Or, "or", ASB, kOpInS | kOpInB | kOpOutA | kOpRc, 0, 31, 444, X10)                                            \
    X(Divwu, "divwu", DAB, kOpInA | kOpInB | kOpOutD | kOpRc | kOpOe, 0, 31, 459, X10Oe)                            \
    X(Mtspr, "mtspr", Mtspr, kOpSpr | kOpInS, 0, 31, 467, X10)                                                      \
    X(Dcbi, "dcbi", AB, kOpInvalidate | kOpPrivileged | kOpIndexed | kOpInA0 | kOpInB, 32, 31, 470, X10)            \
    X(Nand, "nand", ASB, kOpInS | kOpInB | kOpOutA | kOpRc, 0, 31, 476, X10)                                        \
    X(Divw, "divw", DAB, kOpInA | kOpInB | kOpOutD | kOpRc | kOpOe, 0, 31, 491, X10Oe)                              \
    X(Mcrxr, "mcrxr", Crf, kOpWritesCrf | kOpReadsCa | kOpWritesCa | kOpReadsXer | kOpWritesXer, 0, 31, 512, X10)   \
    X(Lswx, "lswx", MemX, kOpLoad | kOpMultiple | kOpIndexed | kOpReadsXer | kOpInA0 | kOpInB, 0, 31, 533, X10)     \
    X(Lwbrx, "lwbrx", MemX, kOpLoad | kOpByteReverse | kOpIndexed | kOpInA0 | kOpInB | kOpOutD, 4, 31, 534, X10)    \
    X(Lfsx, "lfsx", FMemX, kOpLoad | kOpFloat | kOpIndexed | kOpInA0 | kOpInB | kOpOutFD, 4, 31, 535, X10)          \
    X(Srw, "srw", ASB, kOpInS | kOpInB | kOpOutA | kOpRc, 0, 31, 536, X10)                                          \
    X(Tlbsync, "tlbsync", None, kOpPrivileged | kOpNoEffect, 0, 31, 566, X10)                                       \
    X(Lfsux, "lfsux", FMemX, kOpLoad | kOpFloat | kOpIndexed | kOpUpdate | kOpInA | kOpInB | kOpOutA | kOpOutFD, 4,  \
      31, 567, X10)                                                                                                 \
    X(Mfsr, "mfsr", Mfsr, kOpPrivileged | kOpOutD, 0, 31, 595, X10)                                                 \
    X(Lswi, "lswi", StringImm, kOpLoad | kOpMultiple | kOpInA0, 0, 31, 597, X10)                                    \
    X(Sync, "sync", None, kOpNoEffect, 0, 31, 598, X10)                                                             \
    X(Lfdx, "lfdx", FMemX, kOpLoad | kOpFloat | kOpIndexed | kOpInA0 | kOpInB | kOpOutFD | kOpKeepsPs1, 8, 31, 599, \
      X10)                                                                                                          \
    X(Lfdux, "lfdux", FMemX, kOpLoad | kOpFloat | kOpIndexed | kOpUpdate | kOpInA | kOpInB | kOpOutA | kOpOutFD |   \
      kOpKeepsPs1, 8, 31, 631, X10)                                                                                 \
    X(Mfsrin, "mfsrin", Mfsrin, kOpPrivileged | kOpInB | kOpOutD, 0, 31, 659, X10)                                  \
    X(Stswx, "stswx", MemX, kOpStore | kOpMultiple | kOpIndexed | kOpReadsXer | kOpInA0 | kOpInB, 0, 31, 661, X10)  \
    X(Stwbrx, "stwbrx", MemX, kOpStore | kOpByteReverse | kOpIndexed | kOpInA0 | kOpInB | kOpInS, 4, 31, 662, X10)  \
    X(Stfsx, "stfsx", FMemX, kOpStore | kOpFloat | kOpIndexed | kOpInA0 | kOpInB | kOpInFS, 4, 31, 663, X10)        \
    X(Stfsux, "stfsux", FMemX, kOpStore | kOpFloat | kOpIndexed | kOpUpdate | kOpInA | kOpInB | kOpInFS | kOpOutA,  \
      4, 31, 695, X10)                                                                                              \
    X(Stswi, "stswi", StringImm, kOpStore | kOpMultiple | kOpInA0, 0, 31, 725, X10)                                 \
    X(Stfdx, "stfdx", FMemX, kOpStore | kOpFloat | kOpIndexed | kOpInA0 | kOpInB | kOpInFS, 8, 31, 727, X10)        \
    X(Dcba, "dcba", AB, kOpNoEffect, 0, 31, 758, X10)                                                               \
    X(Stfdux, "stfdux", FMemX, kOpStore | kOpFloat | kOpIndexed | kOpUpdate | kOpInA | kOpInB | kOpInFS | kOpOutA,  \
      8, 31, 759, X10)                                                                                              \
    X(Lhbrx, "lhbrx", MemX, kOpLoad | kOpByteReverse | kOpIndexed | kOpInA0 | kOpInB | kOpOutD, 2, 31, 790, X10)    \
    X(Sraw, "sraw", ASB, kOpInS | kOpInB | kOpOutA | kOpWritesCa | kOpRc, 0, 31, 792, X10)                          \
    X(Srawi, "srawi", ASSh, kOpInS | kOpOutA | kOpWritesCa | kOpRc, 0, 31, 824, X10)                                \
    X(Eieio, "eieio", None, kOpNoEffect, 0, 31, 854, X10)                                                           \
    X(Sthbrx, "sthbrx", MemX, kOpStore | kOpByteReverse | kOpIndexed | kOpInA0 | kOpInB | kOpInS, 2, 31, 918, X10)  \
    X(Extsh, "extsh", AS, kOpInS | kOpOutA | kOpRc, 0, 31, 922, X10)                                                \
    X(Extsb, "extsb", AS, kOpInS | kOpOutA | kOpRc, 0, 31, 954, X10)                                                \
    X(Icbi, "icbi", AB, kOpInvalidate | kOpIndexed | kOpInA0 | kOpInB, 32, 31, 982, X10)                            \
    X(Stfiwx, "stfiwx", FMemX, kOpStore | kOpFloat | kOpIndexed | kOpInA0 | kOpInB | kOpInFS, 4, 31, 983, X10)      \
    X(Dcbz, "dcbz", AB, kOpStore | kOpZeroLine | kOpIndexed | kOpInA0 | kOpInB, 32, 31, 1014, X10)                  \
    /* table 59: single-precision scalar */                                                                         \
    X(Fdivs, "fdivs", FDAB, kOpFloat | kOpSingle | kOpInFA | kOpInFB | kOpOutFD | kOpRc, 0, 59, 18, X5)             \
    X(Fsubs, "fsubs", FDAB, kOpFloat | kOpSingle | kOpInFA | kOpInFB | kOpOutFD | kOpRc, 0, 59, 20, X5)             \
    X(Fadds, "fadds", FDAB, kOpFloat | kOpSingle | kOpInFA | kOpInFB | kOpOutFD | kOpRc, 0, 59, 21, X5)             \
    X(Fres, "fres", FDB, kOpFloat | kOpSingle | kOpInFB | kOpOutFD | kOpRc, 0, 59, 24, X5)                          \
    X(Fmuls, "fmuls", FDAC, kOpFloat | kOpSingle | kOpInFA | kOpInFC | kOpOutFD | kOpRc, 0, 59, 25, X5)             \
    X(Fmsubs, "fmsubs", FDACB, kOpFloat | kOpSingle | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpRc, 0, 59, 28,    \
      X5)                                                                                                           \
    X(Fmadds, "fmadds", FDACB, kOpFloat | kOpSingle | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpRc, 0, 59, 29,    \
      X5)                                                                                                           \
    X(Fnmsubs, "fnmsubs", FDACB, kOpFloat | kOpSingle | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpRc, 0, 59, 30,  \
      X5)                                                                                                           \
    X(Fnmadds, "fnmadds", FDACB, kOpFloat | kOpSingle | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpRc, 0, 59, 31,  \
      X5)                                                                                                           \
    /* table 63: double-precision scalar and FPSCR */                                                               \
    X(Fcmpu, "fcmpu", FCmp, kOpFloat | kOpInFA | kOpInFB | kOpWritesCrf, 0, 63, 0, X10)                             \
    X(Frsp, "frsp", FDB, kOpFloat | kOpSingle | kOpInFB | kOpOutFD | kOpRc, 0, 63, 12, X10)                         \
    X(Fctiw, "fctiw", FDB, kOpFloat | kOpInFB | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 14, X10)                     \
    X(Fctiwz, "fctiwz", FDB, kOpFloat | kOpInFB | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 15, X10)                   \
    X(Fcmpo, "fcmpo", FCmp, kOpFloat | kOpInFA | kOpInFB | kOpWritesCrf, 0, 63, 32, X10)                            \
    X(Mtfsb1, "mtfsb1", Mtfsb, kOpFloat | kOpReadsFpscr | kOpWritesFpscr | kOpRc, 0, 63, 38, X10)                   \
    X(Fneg, "fneg", FDB, kOpFloat | kOpInFB | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 40, X10)                       \
    X(Mcrfs, "mcrfs", CrfCrf, kOpFloat | kOpReadsFpscr | kOpWritesFpscr | kOpWritesCrf, 0, 63, 64, X10)             \
    X(Mtfsb0, "mtfsb0", Mtfsb, kOpFloat | kOpReadsFpscr | kOpWritesFpscr | kOpRc, 0, 63, 70, X10)                   \
    X(Fmr, "fmr", FDB, kOpFloat | kOpInFB | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 72, X10)                         \
    X(Mtfsfi, "mtfsfi", Mtfsfi, kOpFloat | kOpReadsFpscr | kOpWritesFpscr | kOpRc, 0, 63, 134, X10)                 \
    X(Fnabs, "fnabs", FDB, kOpFloat | kOpInFB | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 136, X10)                    \
    X(Fabs, "fabs", FDB, kOpFloat | kOpInFB | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 264, X10)                      \
    X(Mffs, "mffs", FD, kOpFloat | kOpReadsFpscr | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 583, X10)                 \
    X(Mtfsf, "mtfsf", Mtfsf, kOpFloat | kOpInFB | kOpReadsFpscr | kOpWritesFpscr | kOpRc, 0, 63, 711, X10)          \
    X(Fdiv, "fdiv", FDAB, kOpFloat | kOpInFA | kOpInFB | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 18, X5)             \
    X(Fsub, "fsub", FDAB, kOpFloat | kOpInFA | kOpInFB | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 20, X5)             \
    X(Fadd, "fadd", FDAB, kOpFloat | kOpInFA | kOpInFB | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 21, X5)             \
    X(Fsel, "fsel", FDACB, kOpFloat | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 23, X5)   \
    X(Fmul, "fmul", FDAC, kOpFloat | kOpInFA | kOpInFC | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 25, X5)             \
    X(Frsqrte, "frsqrte", FDB, kOpFloat | kOpInFB | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 26, X5)                  \
    X(Fmsub, "fmsub", FDACB, kOpFloat | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 28, X5) \
    X(Fmadd, "fmadd", FDACB, kOpFloat | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 29, X5) \
    X(Fnmsub, "fnmsub", FDACB, kOpFloat | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 30,  \
      X5)                                                                                                           \
    X(Fnmadd, "fnmadd", FDACB, kOpFloat | kOpInFA | kOpInFB | kOpInFC | kOpOutFD | kOpKeepsPs1 | kOpRc, 0, 63, 31,  \
      X5)

enum class Opcode : uint16_t {
#define POYO_X(name, mn, form, flags, size, primary, xo, kind) name,
    POYO_PPC_OPCODES(POYO_X)
#undef POYO_X
        Count
};
inline constexpr size_t kOpcodeCount = static_cast<size_t>(Opcode::Count);

struct OpInfo {
    const char* mnemonic;  // base mnemonic (no "o" / "." suffix)
    uint64_t flags;        // kOp*
    Form form;
    uint8_t memSize;  // bytes accessed (1, 2, 4, 8; 32 for the cache-line ops); 0: none or variable (string /
                      // multiple: from the word and XER; psq_*: isa::PsqLoadSize of the GQR type)
    uint8_t primary;  // primary opcode
    XoKind xoKind;
    uint16_t xo;  // extended opcode (meaning per xoKind)
};

inline constexpr OpInfo kOpInfo[kOpcodeCount] = {
#define POYO_X(name, mn, form, flags, size, primary, xo, kind) \
    {mn, flags, Form::form, size, primary, XoKind::kind, xo},
    POYO_PPC_OPCODES(POYO_X)
#undef POYO_X
};

constexpr const OpInfo& Info(Opcode op) noexcept { return kOpInfo[static_cast<size_t>(op)]; }
constexpr uint64_t Flags(Opcode op) noexcept { return Info(op).flags; }
constexpr bool Has(Opcode op, uint64_t flag) noexcept { return (Info(op).flags & flag) != 0; }
constexpr const char* Mnemonic(Opcode op) noexcept { return Info(op).mnemonic; }

// The instruction a word encodes (Invalid when Dolphin has no entry for it).
Opcode Decode(uint32_t word) noexcept;

// The canonical word of an opcode: primary and extended opcode, every other bit 0 (Invalid: 0). Tests and tools
// build instructions from it by OR-ing fields in.
constexpr uint32_t Encode(Opcode op) noexcept {
    const OpInfo& i = Info(op);
    if (op == Opcode::Invalid) return 0;
    uint32_t w = uint32_t{i.primary} << 26;
    if (i.xoKind != XoKind::None) w |= uint32_t{i.xo} << 1;
    return w;
}

// --- field extractors. Bit numbers below are the PowerPC manual's (bit 0 = MSB).
constexpr uint32_t Primary(uint32_t w) noexcept { return w >> 26; }
constexpr uint32_t Subop10(uint32_t w) noexcept { return (w >> 1) & 0x3FFu; }  // bits 21..30
constexpr uint32_t Subop5(uint32_t w) noexcept { return (w >> 1) & 0x1Fu; }    // bits 26..30
constexpr uint32_t Subop6(uint32_t w) noexcept { return (w >> 1) & 0x3Fu; }    // bits 25..30
// GPR / FPR fields.
constexpr uint32_t Rd(uint32_t w) noexcept { return (w >> 21) & 31u; }  // bits 6..10
constexpr uint32_t Rs(uint32_t w) noexcept { return (w >> 21) & 31u; }  // same field as rD
constexpr uint32_t Ra(uint32_t w) noexcept { return (w >> 16) & 31u; }  // bits 11..15
constexpr uint32_t Rb(uint32_t w) noexcept { return (w >> 11) & 31u; }  // bits 16..20
constexpr uint32_t Frd(uint32_t w) noexcept { return Rd(w); }
constexpr uint32_t Frs(uint32_t w) noexcept { return Rd(w); }
constexpr uint32_t Fra(uint32_t w) noexcept { return Ra(w); }
constexpr uint32_t Frb(uint32_t w) noexcept { return Rb(w); }
constexpr uint32_t Frc(uint32_t w) noexcept { return (w >> 6) & 31u; }  // bits 21..25
// Bits.
constexpr bool Rc(uint32_t w) noexcept { return (w & 1u) != 0; }          // bit 31: record
constexpr bool Lk(uint32_t w) noexcept { return (w & 1u) != 0; }          // bit 31: link
constexpr bool Aa(uint32_t w) noexcept { return (w & 2u) != 0; }          // bit 30: absolute
constexpr bool Oe(uint32_t w) noexcept { return (w & 0x400u) != 0; }      // bit 21: overflow enable
// Immediates.
constexpr int32_t Simm(uint32_t w) noexcept { return static_cast<int16_t>(w & 0xFFFFu); }
constexpr uint32_t Uimm(uint32_t w) noexcept { return w & 0xFFFFu; }
// Rotates and shifts.
constexpr uint32_t Sh(uint32_t w) noexcept { return (w >> 11) & 31u; }  // bits 16..20
constexpr uint32_t Mb(uint32_t w) noexcept { return (w >> 6) & 31u; }   // bits 21..25
constexpr uint32_t Me(uint32_t w) noexcept { return (w >> 1) & 31u; }   // bits 26..30
// Branches.
constexpr uint32_t Bo(uint32_t w) noexcept { return (w >> 21) & 31u; }
constexpr uint32_t Bi(uint32_t w) noexcept { return (w >> 16) & 31u; }
constexpr int32_t Bd(uint32_t w) noexcept { return static_cast<int16_t>(w & 0xFFFCu); }  // byte displacement
constexpr int32_t Li(uint32_t w) noexcept {  // byte displacement, sign-extended from 26 bits
    return static_cast<int32_t>((w & 0x03FFFFFCu) << 6) >> 6;
}
// BO bits (Dolphin's BO_* names in Gekko.h).
inline constexpr uint32_t kBoBranchIfCtr0 = 0x02;      // with decrement: branch when CTR == 0 (else != 0)
inline constexpr uint32_t kBoDontDecrement = 0x04;     // no CTR decrement / test
inline constexpr uint32_t kBoBranchIfTrue = 0x08;      // condition sense
inline constexpr uint32_t kBoDontCheckCondition = 0x10;
// CR and trap fields.
constexpr uint32_t CrfD(uint32_t w) noexcept { return (w >> 23) & 7u; }   // bits 6..8
constexpr uint32_t CrfS(uint32_t w) noexcept { return (w >> 18) & 7u; }   // bits 11..13
constexpr uint32_t CrbD(uint32_t w) noexcept { return (w >> 21) & 31u; }  // bits 6..10
constexpr uint32_t CrbA(uint32_t w) noexcept { return (w >> 16) & 31u; }  // bits 11..15
constexpr uint32_t CrbB(uint32_t w) noexcept { return (w >> 11) & 31u; }  // bits 16..20
constexpr uint32_t Crm(uint32_t w) noexcept { return (w >> 12) & 0xFFu; } // bits 12..19
constexpr uint32_t To(uint32_t w) noexcept { return (w >> 21) & 31u; }
constexpr bool L(uint32_t w) noexcept { return (w & 0x00200000u) != 0; }  // cmp* bit 10 (64-bit compares; ignored)
// FPSCR fields.
constexpr uint32_t Fm(uint32_t w) noexcept { return (w >> 17) & 0xFFu; }     // mtfsf, bits 7..14
constexpr uint32_t FpImm(uint32_t w) noexcept { return (w >> 12) & 0xFu; }  // mtfsfi IMM, bits 16..19
// SPRs: the field holds the two 5-bit halves swapped; these return the architectural number.
constexpr uint32_t Spr(uint32_t w) noexcept { return ((w >> 16) & 0x1Fu) | (((w >> 11) & 0x1Fu) << 5); }
constexpr uint32_t Tbr(uint32_t w) noexcept { return Spr(w); }
constexpr uint32_t SprField(uint32_t n) noexcept { return ((n & 0x1Fu) << 16) | (((n >> 5) & 0x1Fu) << 11); }
constexpr uint32_t Sr(uint32_t w) noexcept { return (w >> 16) & 0xFu; }  // mfsr / mtsr, bits 12..15
constexpr uint32_t Nb(uint32_t w) noexcept { return (w >> 11) & 31u; }  // lswi / stswi byte count (0 = 32)
// Paired-single quantized loads / stores. D-form: W bit 16, I bits 17..19, d bits 20..31 (signed 12-bit);
// X-form: W bit 21, I bits 22..24.
constexpr bool PsqW(uint32_t w) noexcept { return (w & 0x8000u) != 0; }
constexpr uint32_t PsqI(uint32_t w) noexcept { return (w >> 12) & 7u; }
constexpr int32_t PsqD(uint32_t w) noexcept { return static_cast<int32_t>(w << 20) >> 20; }
constexpr bool PsqWx(uint32_t w) noexcept { return (w & 0x400u) != 0; }
constexpr uint32_t PsqIx(uint32_t w) noexcept { return (w >> 7) & 7u; }

// rlwinm / rlwimi / rlwnm mask (Dolphin's MakeRotationMask): bits MB..ME set, wrapping when MB > ME.
constexpr uint32_t RotMask(uint32_t mb, uint32_t me) noexcept {
    const uint32_t mask = (0xFFFFFFFFu >> mb) ^ (0x7FFFFFFFu >> me);
    return me < mb ? ~mask : mask;
}

// CR logic opcode -> isa::CrvLogic's op number (-1 for anything else).
constexpr int CrLogicOp(Opcode op) noexcept {
    switch (op) {
        case Opcode::Crnor: return 0;
        case Opcode::Crandc: return 1;
        case Opcode::Crxor: return 2;
        case Opcode::Crnand: return 3;
        case Opcode::Crand: return 4;
        case Opcode::Creqv: return 5;
        case Opcode::Crorc: return 6;
        case Opcode::Cror: return 7;
        default: return -1;
    }
}

// What a branch does, from its word alone (no register values).
struct BranchInfo {
    bool isBranch = false;     // b, bc, bclr, bcctr
    bool conditional = false;  // may fall through (CR test and/or CTR test)
    bool decrementsCtr = false;
    bool link = false;          // writes LR = pc + 4 when taken (a call)
    bool indirect = false;      // target from LR (bclr) or CTR (bcctr) at execution
    bool fromLr = false;        // indirect through LR (bclr), else CTR
    uint32_t target = 0;        // direct branches: the target address
};
BranchInfo AnalyzeBranch(uint32_t word, uint32_t pc) noexcept;

// Disassembles `word` as if at `pc` into buf (always NUL-terminated when size > 0). Returns the length written.
size_t Disassemble(uint32_t word, uint32_t pc, char* buf, size_t size) noexcept;

}  // namespace poyo::isa
