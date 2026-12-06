// SPDX-License-Identifier: GPL-2.0-or-later
//
// Poyo test case generator. See case_gen.h.
//
// Determinism: only integer arithmetic (poyo_test::Rng, bit-level construction of doubles), so a
// (family, count, seed) triple produces the same cases on every host and compiler.

#include "case_gen.h"

#include "harness.h"
#include "ppc_enc.h"

#include <cstdint>
#include <string>
#include <vector>

namespace oracle::gen {
namespace {

namespace isa = poyo::isa;
namespace ppc = poyo_test::ppc;
using isa::Has;
using isa::Opcode;

struct Rng : poyo_test::Rng {
    using poyo_test::Rng::Rng;
    int Range(int lo, int hi) { return lo + static_cast<int>(Below(static_cast<uint32_t>(hi - lo + 1))); }
    template <typename T, size_t N>
    const T& Pick(const T (&a)[N]) {
        return a[Below(static_cast<uint32_t>(N))];
    }
};

// ---- Value tables ---------------------------------------------------------------------------------

constexpr uint64_t kSpecialDoubles[] = {
    0x0000000000000000ull,  // +0
    0x8000000000000000ull,  // -0
    0x0000000000000001ull,  // min double denormal
    0x800FFFFFFFFFFFFFull,  // -max double denormal
    0x0010000000000000ull,  // min double normal
    0x3FF0000000000000ull,  // 1
    0xBFF0000000000000ull,  // -1
    0x3FF8000000000000ull,  // 1.5
    0x4000000000000000ull,  // 2
    0x3FE0000000000000ull,  // 0.5
    0xBFE0000000000000ull,  // -0.5
    0x4004000000000000ull,  // 2.5
    0x400921FB54442D18ull,  // pi
    0x7FEFFFFFFFFFFFFFull,  // max double
    0x7FF0000000000000ull,  // +inf
    0xFFF0000000000000ull,  // -inf
    0x7FF8000000000000ull,  // QNaN
    0xFFF8000000000000ull,  // -QNaN (x86 default NaN)
    0x7FF8000000000123ull,  // QNaN, low payload (lost by single conversion)
    0x7FF0000000000001ull,  // SNaN, low payload
    0xFFF4000000000000ull,  // -SNaN, high payload
    0x7FF00000F0000000ull,  // SNaN, payload in the single-visible bits
    0x47EFFFFFE0000000ull,  // FLT_MAX
    0x47EFFFFFF0000000ull,  // FLT_MAX + half ulp (tie)
    0x47EFFFFFEFFFFFFFull,  // just below that tie
    0x3810000000000000ull,  // FLT_MIN 2^-126
    0x380FFFFFC0000000ull,  // max single denormal
    0x36A0000000000000ull,  // 2^-149 min single denormal
    0x3690000000000000ull,  // 2^-150 (tie between 0 and min denormal)
    0x3FF0000010000000ull,  // 1 + half single ulp (tie, rounds to even = down)
    0x3FF0000030000000ull,  // 1 + 1.5 single ulp (tie, rounds up)
    0x41DFFFFFFFC00000ull,  // 2^31 - 1
    0x41E0000000000000ull,  // 2^31
    0xC1E0000000000000ull,  // -2^31
    0xC1E0000000200000ull,  // -2^31 - 1
};

constexpr uint32_t kSpecialInts[] = {
    0x00000000, 0x00000001, 0x00000002, 0xFFFFFFFF, 0xFFFFFFFE, 0x7FFFFFFF, 0x80000000,
    0x80000001, 0x0000FFFF, 0x00008000, 0x00007FFF, 0xFFFF8000, 0x0000001F, 0x00000020,
    0x0000003F, 0x12345678, 0xDEADBEEF, 0x00010000,
};

// Single bit patterns for memory (lfs, psq_l type 0).
constexpr uint32_t kSpecialFloats[] = {
    0x00000000, 0x80000000, 0x00000001, 0x807FFFFF, 0x00800000, 0x3F800000, 0xBF800000, 0x3FC00000,
    0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7FC00123, 0x7F800001, 0xFFA00000,
    0x40490FDB, 0x4B000000, 0x4F000000, 0xCF000000,
};

// Single-representable values built at bit level (no host FP).
uint64_t SingleNormalAsDouble(uint32_t sign, int exp, uint32_t mant23) {
    return (static_cast<uint64_t>(sign) << 63) | (static_cast<uint64_t>(exp + 1023) << 52) |
           (static_cast<uint64_t>(mant23 & 0x7FFFFFu) << 29);
}
uint64_t SingleDenormAsDouble(uint32_t sign, uint32_t m) {  // m in [1, 2^23): value m * 2^-149
    m &= 0x7FFFFFu;
    if (m == 0) m = 1;
    int p = 31;
    while (!(m & (1u << p))) --p;
    const uint64_t mant = (static_cast<uint64_t>(m) - (1ull << p)) << (52 - p);
    return (static_cast<uint64_t>(sign) << 63) | (static_cast<uint64_t>(p - 149 + 1023) << 52) | mant;
}
uint64_t PowerOfTwo(int e, uint32_t sign = 0) {
    return (static_cast<uint64_t>(sign) << 63) | (static_cast<uint64_t>(e + 1023) << 52);
}

uint64_t RandomDouble(Rng& r, bool singleish = false) {
    switch (r.Below(singleish ? 10 : 12)) {
    case 0:
    case 1: return r.Pick(kSpecialDoubles);
    case 2:
    case 3: {  // single-representable normal around 1
        const uint32_t sg = r.Below(2);
        const int e = r.Range(-12, 12);
        return SingleNormalAsDouble(sg, e, r.U32());
    }
    case 4: {
        const uint32_t sg = r.Below(2);
        const int e = r.Range(-126, 127);
        return SingleNormalAsDouble(sg, e, r.U32());
    }
    case 5: {
        const uint32_t sg = r.Below(2);
        return SingleDenormAsDouble(sg, r.U32());
    }
    case 6: {  // single tie / near tie (low double bits = half single ulp +- small)
        const uint32_t sg = r.Below(2);
        const int e = r.Range(-20, 20);
        const uint64_t v = SingleNormalAsDouble(sg, e, r.U32());
        uint64_t low = 1ull << 28;
        const uint32_t t = r.Below(3);
        if (t == 1) low -= 1 + r.Below(4);
        if (t == 2) low += 1 + r.Below(4);
        return v | low;
    }
    case 7: {  // small integers (fctiw, compares)
        const int64_t i = static_cast<int64_t>(r.Below(2001)) - 1000;
        if (i == 0) return 0;
        const uint64_t a = static_cast<uint64_t>(i < 0 ? -i : i);
        int p = 63;
        while (!(a & (1ull << p))) --p;
        const uint64_t mant = (a - (1ull << p)) << (52 - p);
        return (static_cast<uint64_t>(i < 0) << 63) | (static_cast<uint64_t>(p + 1023) << 52) | mant;
    }
    case 8: {  // x.5 values (fctiw ties)
        const uint32_t n = r.Below(64);
        const uint64_t a2 = 2ull * n + 1;  // (2n + 1) / 2
        int p = 63;
        while (!(a2 & (1ull << p))) --p;
        const uint64_t mant = (a2 - (1ull << p)) << (52 - p);
        return (static_cast<uint64_t>(r.Below(2)) << 63) | (static_cast<uint64_t>(p - 1 + 1023) << 52) | mant;
    }
    case 9: {
        const uint32_t sg = r.Below(2);
        const int e = r.Range(100, 127);
        return SingleNormalAsDouble(sg, e, r.U32());
    }
    case 10: {  // double normal, wide
        const uint64_t sg = r.Below(2);
        const uint64_t e = static_cast<uint64_t>(r.Range(1023 - 200, 1023 + 200));
        return (sg << 63) | (e << 52) | (r.Next() & 0xFFFFFFFFFFFFFull);
    }
    default: return r.Next();  // anything (NaN payloads, double denormals, huge)
    }
}

uint32_t RandomInt(Rng& r) {
    switch (r.Below(5)) {
    case 0:
    case 1: return r.Pick(kSpecialInts);
    case 2: return r.Below(64);
    case 3: return static_cast<uint32_t>(-static_cast<int32_t>(r.Below(64)));
    default: return r.U32();
    }
}

uint32_t RandomGqr(Rng& r) {
    static constexpr uint32_t kTypes[] = {0, 4, 5, 6, 7};
    const uint32_t st = r.Pick(kTypes), ld = r.Pick(kTypes);
    const uint32_t sts = r.Chance(30) ? 0 : r.Below(64), lds = r.Chance(30) ? 0 : r.Below(64);
    return st | (sts << 8) | (ld << 16) | (lds << 24);
}

uint32_t RandomFpscr(Rng& r) {
    uint32_t f = r.Below(4);         // RN
    if (r.Chance(25)) f |= 1u << 2;  // NI
    if (r.Chance(30)) {
        // Sticky exception bits (FX, OX, UX, ZX, XX, VX*), FR / FI / FPRF.
        f |= r.U32() & 0x9FF80700u;
        f |= r.U32() & 0x0007F000u;
        if ((f & 0x01F80700u) != 0) f |= 1u << 29;
    }
    return f;
}

// ---- Instruction tables & encoders ----------------------------------------------------------------

constexpr Opcode kXoOps[] = {
    Opcode::Add,    Opcode::Addc,   Opcode::Adde,  Opcode::Addme,  Opcode::Addze, Opcode::Subf,
    Opcode::Subfc,  Opcode::Subfe,  Opcode::Subfme, Opcode::Subfze, Opcode::Neg,  Opcode::Mullw,
    Opcode::Mulhw,  Opcode::Mulhwu, Opcode::Divw,  Opcode::Divwu,
};
constexpr Opcode kLogOps[] = {
    Opcode::And,  Opcode::Andc, Opcode::Or,    Opcode::Orc,   Opcode::Xor,    Opcode::Nand,
    Opcode::Nor,  Opcode::Eqv,  Opcode::Extsb, Opcode::Extsh, Opcode::Cntlzw,
};
constexpr Opcode kDoubleOps[] = {
    Opcode::Fadd, Opcode::Fsub, Opcode::Fmul, Opcode::Fdiv, Opcode::Fmadd, Opcode::Fmsub, Opcode::Fnmadd, Opcode::Fnmsub,
};
constexpr Opcode kSingleOps[] = {
    Opcode::Fadds, Opcode::Fsubs, Opcode::Fmuls, Opcode::Fdivs, Opcode::Fmadds, Opcode::Fmsubs, Opcode::Fnmadds,
    Opcode::Fnmsubs,
};
constexpr Opcode kPairedOps[] = {
    Opcode::PsAdd,    Opcode::PsSub,    Opcode::PsMul,    Opcode::PsDiv,    Opcode::PsMadd,
    Opcode::PsMsub,   Opcode::PsNmadd,  Opcode::PsNmsub,  Opcode::PsSum0,   Opcode::PsSum1,
    Opcode::PsMuls0,  Opcode::PsMuls1,  Opcode::PsMadds0, Opcode::PsMadds1,
};
constexpr Opcode kEstimateOps[] = {Opcode::Fres, Opcode::Frsqrte, Opcode::PsRes, Opcode::PsRsqrte};
constexpr Opcode kUnaryOps[] = {
    Opcode::Fneg,  Opcode::Fabs,   Opcode::Fnabs, Opcode::Fmr,   Opcode::Frsp, Opcode::Fctiw,
    Opcode::Fctiwz, Opcode::PsNeg, Opcode::PsAbs, Opcode::PsNabs, Opcode::PsMr,
};
constexpr Opcode kMergeOps[] = {Opcode::PsMerge00, Opcode::PsMerge01, Opcode::PsMerge10, Opcode::PsMerge11};

uint32_t XoEnc(Opcode op, uint32_t d, uint32_t a, uint32_t b, bool oe, bool rc) {
    return ppc::XForm(op, d, a, Has(op, isa::kOpInB) ? b : 0u, rc, oe);
}
uint32_t LogEnc(Opcode op, uint32_t dstA, uint32_t srcS, uint32_t srcB, bool rc) {
    return ppc::XForm(op, srcS, dstA, Has(op, isa::kOpInB) ? srcB : 0u, rc);
}
uint32_t FpEnc(Opcode op, uint32_t d, uint32_t a, uint32_t b, uint32_t c, bool rc) {
    return ppc::AForm(op, d, Has(op, isa::kOpInFA) ? a : 0u, Has(op, isa::kOpInFB) ? b : 0u,
                      Has(op, isa::kOpInFC) ? c : 0u, rc);
}

// Golden-ratio-ish stride coprime to `total` so any prefix of `(offset + step * stride) % total` spreads evenly.
size_t CoprimeStride(size_t total) {
    if (total <= 1) return 1;
    size_t s = (total * 618u) / 1000u;
    if (s == 0) s = 1;
    auto gcd = [](size_t a, size_t b) {
        while (b) {
            const size_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    };
    while (gcd(s, total) != 1) ++s;
    return s % total;
}

// ---- Case assembly --------------------------------------------------------------------------------

struct Builder {
    Rng& r;
    const GenOptions& o;
    Family fam;
    uint32_t nextId;
    std::vector<Case> out;

    Case New() {
        Case c;
        c.id = nextId++;
        c.start = o.start;
        RegState& s = c.init;
        for (auto& g : s.gpr) g = RandomInt(r);
        s.cr = r.U32();
        s.lr = r.U32() & ~3u;
        s.ctr = r.U32();
        s.xer = r.U32() & 0xE0000000u;
        s.xer |= r.Below(128);
        s.fpscr = RandomFpscr(r);
        s.msr = kDefaultMsr;
        for (auto& q : s.gqr) q = RandomGqr(r);
        for (auto& f : s.fpr) {
            f[0] = RandomDouble(r);
            f[1] = RandomDouble(r, true);
        }
        return c;
    }

    void Finish(Case& c, std::vector<uint32_t> code) {
        std::string name = FamilyName(fam);
        name += ":";
        char buf[96];
        for (size_t i = 0; i < code.size(); ++i) {
            name += i ? " ; " : " ";
            isa::Disassemble(code[i], c.start + 4u * static_cast<uint32_t>(i), buf, sizeof buf);
            name += buf;
        }
        c.name = std::move(name);
        c.code = std::move(code);
        out.push_back(std::move(c));
    }
};

uint32_t Gpr(Rng& r) {  // r0 and r3..r10 (r0 reads as 0 in addi / loads)
    const uint32_t k = r.Below(9);
    return k == 0 ? 0u : k + 2u;
}
uint32_t GprD(Rng& r) { return 3u + r.Below(8); }
uint32_t Fpr(Rng& r) { return r.Below(8); }

// Four FPR numbers and a record bit, drawn in a fixed order (argument evaluation order is unspecified).
struct F4 {
    uint32_t d, a, b, c;
    bool rc;
    explicit F4(Rng& r) {
        d = Fpr(r);
        a = Fpr(r);
        b = Fpr(r);
        c = Fpr(r);
        rc = r.Chance(20);
    }
};

uint32_t InsnCount(Rng& r) { return r.Chance(50) ? 1u : 2u + r.Below(5); }

// ---- Families ------------------------------------------------------------------------------------

uint32_t RandomIntArith(Rng& r) {
    const uint32_t k = r.Below(10);
    if (k < 5) {
        const Opcode op = r.Pick(kXoOps);
        const uint32_t d = GprD(r), a = Gpr(r), b = Gpr(r);
        const bool oe = r.Chance(40), rc = r.Chance(40);
        return XoEnc(op, d, a, b, oe, rc);
    }
    if (k < 7) {
        const Opcode op = r.Pick(kLogOps);
        const uint32_t d = GprD(r), a = Gpr(r), b = Gpr(r);
        return LogEnc(op, d, a, b, r.Chance(40));
    }
    const uint32_t d = GprD(r), a = Gpr(r);
    const uint16_t imm = static_cast<uint16_t>(r.Chance(50) ? RandomInt(r) : r.U32());
    static constexpr Opcode kArithImm[] = {Opcode::Addi, Opcode::Addis, Opcode::Addic, Opcode::AddicRc, Opcode::Subfic,
                                           Opcode::Mulli};
    static constexpr Opcode kLogImm[] = {Opcode::AndiRc, Opcode::AndisRc, Opcode::Ori,
                                         Opcode::Oris,   Opcode::Xori,    Opcode::Xoris};
    const uint32_t which = r.Below(12);
    if (which < 6) return ppc::DForm(kArithImm[which], d, a, static_cast<int16_t>(imm));
    return ppc::DForm(kLogImm[which - 6], a, d, static_cast<int32_t>(imm));
}

uint32_t RandomRotate(Rng& r) {
    const uint32_t a = GprD(r), s = Gpr(r), b = Gpr(r);
    const bool rc = r.Chance(40);
    const uint32_t sh = r.Below(32), mb = r.Below(32), me = r.Below(32);
    switch (r.Below(7)) {
    case 0: return ppc::MForm(Opcode::Rlwinm, a, s, sh, mb, me, rc);
    case 1: return ppc::MForm(Opcode::Rlwnm, a, s, b, mb, me, rc);
    case 2: return ppc::MForm(Opcode::Rlwimi, a, s, sh, mb, me, rc);
    case 3: return ppc::XForm(Opcode::Slw, s, a, b, rc);
    case 4: return ppc::XForm(Opcode::Srw, s, a, b, rc);
    case 5: return ppc::XForm(Opcode::Sraw, s, a, b, rc);
    default: return ppc::XForm(Opcode::Srawi, s, a, sh, rc);
    }
}

uint32_t RandomCompareCr(Rng& r) {
    const uint32_t crf = r.Below(8);
    const uint32_t a = Gpr(r), b = Gpr(r), d = GprD(r);
    switch (r.Below(12)) {
    case 0: return ppc::Cmp(Opcode::Cmp, crf, a, b);
    case 1: return ppc::Cmp(Opcode::Cmpl, crf, a, b);
    case 2: return ppc::Cmpi(crf, a, static_cast<int16_t>(RandomInt(r)));
    case 3: return ppc::Cmpli(crf, a, static_cast<uint16_t>(RandomInt(r)));
    case 4:
    case 5: {
        static constexpr Opcode kCrOps[] = {Opcode::Crand, Opcode::Crandc, Opcode::Creqv, Opcode::Crnand,
                                            Opcode::Crnor, Opcode::Cror,   Opcode::Crorc, Opcode::Crxor};
        const Opcode op = r.Pick(kCrOps);
        const uint32_t bd = r.Below(32), ba = r.Below(32), bb = r.Below(32);
        return ppc::CrOp(op, bd, ba, bb);
    }
    case 6: return ppc::E(Opcode::Mcrf) | (crf << 23) | (r.Below(8) << 18);
    case 7: return ppc::E(Opcode::Mcrxr) | (crf << 23);
    case 8: return ppc::Mfcr(d);
    case 9: return ppc::Mtcrf(r.Below(256), b);
    case 10: return ppc::Mtspr(1, b);
    default: return ppc::Mfspr(d, 1);
    }
}

// Branch family: whole small programs.
void GenBranchCase(Builder& B) {
    Rng& r = B.r;
    Case c = B.New();
    std::vector<uint32_t> code;
    static constexpr uint32_t kArchBo[] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                                           13, 14, 15, 16, 17, 18, 19, 20, 24, 25, 26, 27, 28};
    const uint32_t bo = r.Chance(80) ? r.Pick(kArchBo) : r.Below(32);
    const uint32_t bi = r.Below(32);
    const bool lk = r.Chance(30);
    switch (r.Below(7)) {
    case 0: {  // conditional skip forward
        if (r.Chance(50)) code.push_back(RandomCompareCr(r));
        code.push_back(ppc::Bc(bo, bi, 8, lk));
        code.push_back(ppc::DForm(Opcode::Addi, 3, 3, 1));
        code.push_back(ppc::DForm(Opcode::Addi, 4, 4, 1));
        if (r.Chance(30)) c.init.ctr = r.Below(3);  // CTR near zero
        break;
    }
    case 1: {  // loop with a decrementing bc (CTR small so it ends)
        static constexpr uint32_t kDecBo[] = {16, 17, 0, 8, 24, 25};
        const uint32_t dbo = r.Pick(kDecBo);
        c.init.ctr = 1 + r.Below(6);
        code.push_back(ppc::Li(3, 0));
        code.push_back(ppc::DForm(Opcode::Addi, 3, 3, 1));
        code.push_back(ppc::Bc(dbo, bi, -4, false));
        code.push_back(ppc::DForm(Opcode::Addi, 4, 3, 0));
        break;
    }
    case 2: {  // bclr to a target inside the window
        if (r.Chance(50)) code.push_back(RandomCompareCr(r));
        const uint32_t base = static_cast<uint32_t>(code.size());
        code.push_back(ppc::Bclr(bo, bi, lk));
        code.push_back(ppc::DForm(Opcode::Addi, 3, 3, 1));
        code.push_back(ppc::DForm(Opcode::Addi, 4, 4, 1));
        c.init.lr = c.start + 4u * (base + 2u);
        if (r.Chance(30)) c.init.ctr = r.Below(3);
        break;
    }
    case 3: {  // bcctr (BO must not decrement)
        const uint32_t cbo = bo | 4u;
        if (r.Chance(50)) code.push_back(RandomCompareCr(r));
        const uint32_t base = static_cast<uint32_t>(code.size());
        code.push_back(ppc::Bcctr(cbo, bi, lk));
        code.push_back(ppc::DForm(Opcode::Addi, 3, 3, 1));
        code.push_back(ppc::DForm(Opcode::Addi, 4, 4, 1));
        c.init.ctr = c.start + 4u * (base + 2u);
        break;
    }
    case 4: {  // bl / blr subroutine (BLR optimization)
        code = {
            ppc::B(12, true),                   // 0: bl sub
            ppc::DForm(Opcode::Addi, 3, 3, 1),  // 1
            ppc::B(12, false),                  // 2: b end
            ppc::DForm(Opcode::Addi, 4, 4, 1),  // 3: sub
            ppc::kBlr,                          // 4: blr
        };
        break;
    }
    case 5: {  // nested calls with mflr / mtlr
        code = {
            ppc::B(20, true),                   // 0: bl sub1 (5)
            ppc::DForm(Opcode::Addi, 3, 3, 1),  // 1
            ppc::B(40, false),                  // 2: b end (12)
            ppc::DForm(Opcode::Addi, 5, 5, 1),  // 3: sub2
            ppc::kBlr,                          // 4: blr
            ppc::Mfspr(6, 8),                   // 5: sub1: mflr r6
            ppc::B(-12, true),                  // 6: bl sub2 (3)
            ppc::Mtspr(8, 6),                   // 7: mtlr r6
            ppc::DForm(Opcode::Addi, 4, 4, 1),  // 8
            ppc::kBlr,                          // 9: blr
            ppc::DForm(Opcode::Addi, 7, 7, 1),  // 10 (unreached)
            ppc::DForm(Opcode::Addi, 7, 7, 2),  // 11 (unreached)
        };
        break;
    }
    default: {  // bdnz-family loop with compare inside
        static constexpr uint32_t kLoopBo[] = {0, 2, 8, 10, 16, 18};
        c.init.ctr = 1 + r.Below(5);
        const uint32_t lbo = r.Pick(kLoopBo);
        const uint32_t lbi = r.Below(4);
        code = {
            ppc::Li(3, 0),
            ppc::DForm(Opcode::Addi, 3, 3, 3),
            ppc::Cmpi(0, 3, 9),
            ppc::Bc(lbo, lbi, -8, false),
            ppc::DForm(Opcode::Addi, 4, 3, 0),
        };
        break;
    }
    }
    c.maxInstructions = 2000;
    B.Finish(c, std::move(code));
}

// Memory families share a data window at kDataBase: r4 = base, r5 = small index.
constexpr uint32_t kWin = 0x800;  // initialised / dumped bytes
void SetupDataWindow(Rng& r, Case& c, bool fpData, bool misalign) {
    MemInit m;
    m.address = kDataBase;
    m.bytes.resize(kWin);
    for (uint32_t i = 0; i < kWin; i += 4) {
        uint32_t v = r.U32();
        if (fpData) {
            if ((i & 7) == 0 && r.Chance(50)) {
                const uint64_t d = RandomDouble(r);
                for (uint32_t k = 0; k < 8; ++k) m.bytes[i + k] = static_cast<uint8_t>(d >> (56 - 8 * k));
                i += 4;
                continue;
            }
            if (r.Chance(50)) v = r.Pick(kSpecialFloats);
            else if (r.Chance(50)) {
                const uint64_t d = RandomDouble(r, true);  // a single, as float bits (exact)
                const uint32_t exp = static_cast<uint32_t>((d >> 52) & 0x7FFu);
                if (exp >= 1023 - 126 && exp <= 1023 + 127)
                    v = (static_cast<uint32_t>(d >> 63) << 31) | ((exp - 1023 + 127) << 23) |
                        static_cast<uint32_t>((d >> 29) & 0x7FFFFFu);
            }
        }
        for (uint32_t k = 0; k < 4; ++k) m.bytes[i + k] = static_cast<uint8_t>(v >> (24 - 8 * k));
    }
    c.memInit.push_back(std::move(m));
    c.memRead.push_back({kDataBase, kWin});
    const uint32_t view = r.Below(10) == 0 ? 0xC0000000u : 0x80000000u;  // cached / uncached view of the same bytes
    const uint32_t off = r.Below(16) * 4u;
    const uint32_t mis = (misalign && r.Chance(20)) ? r.Below(4) : 0u;
    c.init.gpr[4] = (kDataBase & 0x3FFFFFFFu) + view + 0x400u + off + mis;
    c.init.gpr[5] = static_cast<uint32_t>(r.Range(-0x40, 0x40));
    if (!misalign && !r.Chance(5)) c.init.gpr[5] &= ~3u;
    c.init.xer = (c.init.xer & ~0x7Fu) | r.Below(25);  // lswx / stswx byte count: stay clear of r4 / r5
}

// `mis` is the misalignment of r4: string / multiple / FP accesses compensate it in most cases
// (Dolphin's Interpreter raises an alignment exception for unaligned lmw / stmw / FP accesses,
// Jit64 does not; a few unaligned ones stay in to catalogue that).
uint32_t RandomLoadStore(Rng& r, uint32_t mis) {
    static constexpr Opcode kDforms[] = {
        Opcode::Lwz,  Opcode::Lwzu, Opcode::Lbz, Opcode::Lbzu, Opcode::Stw, Opcode::Stwu, Opcode::Stb,
        Opcode::Stbu, Opcode::Lhz,  Opcode::Lhzu, Opcode::Lha, Opcode::Lhau, Opcode::Sth, Opcode::Sthu,
    };
    static constexpr Opcode kXforms[] = {
        Opcode::Lwzx,  Opcode::Lwzux, Opcode::Lbzx,  Opcode::Lbzux, Opcode::Stwx,   Opcode::Stwux,
        Opcode::Stbx,  Opcode::Stbux, Opcode::Lhzx,  Opcode::Lhzux, Opcode::Lhax,   Opcode::Lhaux,
        Opcode::Sthx,  Opcode::Sthux, Opcode::Lwbrx, Opcode::Lhbrx, Opcode::Stwbrx, Opcode::Sthbrx,
    };
    const uint32_t d = r.Chance(80) ? 6u + r.Below(7) : (r.Below(2) ? 3u : 0u);
    const uint32_t k = r.Below(20);
    if (k < 8) {
        const Opcode op = r.Pick(kDforms);
        const bool upd = Has(op, isa::kOpUpdate);
        const int32_t off = upd ? r.Range(-0x40, 0x40) : r.Range(-0x100, 0x100);
        if (!upd && !r.Chance(90)) return ppc::Li(d, static_cast<int32_t>(r.Below(100)));  // rA=0 would address 0: skip
        return ppc::DForm(op, d, 4, off);
    }
    if (k < 16) return ppc::XForm(r.Pick(kXforms), d, 4, 5);
    switch (r.Below(6)) {
    case 0:
    case 1: {
        const uint32_t reg = 20u + r.Below(12);
        int32_t off = r.Range(-0x80, 0x80) & ~3;
        if (!r.Chance(5)) off -= static_cast<int32_t>(mis);
        return ppc::DForm(r.Below(2) ? Opcode::Lmw : Opcode::Stmw, reg, 4, off);
    }
    case 2: {
        const uint32_t rd = 20u + r.Below(5), nb = r.Below(32);
        return ppc::XForm(Opcode::Lswi, rd, 4, nb);
    }
    case 3: {
        const uint32_t rs = 20u + r.Below(5), nb = r.Below(32);
        return ppc::XForm(Opcode::Stswi, rs, 4, nb);
    }
    case 4: {
        const uint32_t reg = 20u + r.Below(5);
        return ppc::XForm(r.Chance(50) ? Opcode::Lswx : Opcode::Stswx, reg, 4, 5);
    }
    default: return ppc::XForm(Opcode::Dcbz, 0, 4, 5);
    }
}

uint32_t RandomFpLoadStore(Rng& r, uint32_t mis) {
    static constexpr Opcode kDforms[] = {Opcode::Lfs,  Opcode::Lfsu,  Opcode::Lfd,  Opcode::Lfdu,
                                         Opcode::Stfs, Opcode::Stfsu, Opcode::Stfd, Opcode::Stfdu};
    static constexpr Opcode kXforms[] = {Opcode::Lfsx,  Opcode::Lfsux,  Opcode::Lfdx,  Opcode::Lfdux, Opcode::Stfsx,
                                         Opcode::Stfsux, Opcode::Stfdx, Opcode::Stfdux, Opcode::Stfiwx};
    const uint32_t f = Fpr(r);
    if (r.Chance(60)) {
        const Opcode op = r.Pick(kDforms);
        int32_t off = Has(op, isa::kOpUpdate) ? r.Range(-0x40, 0x40) : r.Range(-0x100, 0x100);
        if (!r.Chance(5)) off = (off & ~3) - static_cast<int32_t>(mis);
        return ppc::DForm(op, f, 4, off);
    }
    return ppc::XForm(r.Pick(kXforms), f, 4, 5);
}

uint32_t RandomFpDouble(Rng& r) {
    const bool rc = r.Chance(25);
    const Opcode op = r.Chance(75) ? r.Pick(kDoubleOps) : kUnaryOps[r.Below(4)];
    const F4 f(r);
    return FpEnc(op, f.d, f.a, f.b, f.c, rc);
}
uint32_t RandomFpSingle(Rng& r) {
    const bool rc = r.Chance(25);
    const Opcode op = r.Chance(85) ? r.Pick(kSingleOps) : Opcode::Frsp;
    const F4 f(r);
    return FpEnc(op, f.d, f.a, f.b, f.c, rc);
}
uint32_t RandomPaired(Rng& r) {
    const bool rc = r.Chance(15);
    const uint32_t k = r.Below(10);
    Opcode op;
    if (k < 6) op = r.Pick(kPairedOps);
    else if (k < 8) op = r.Pick(kMergeOps);
    else if (k < 9) op = kUnaryOps[7 + r.Below(4)];
    else if (r.Chance(50)) op = Opcode::PsSel;
    else op = kEstimateOps[2 + r.Below(2)];
    const F4 f(r);
    return FpEnc(op, f.d, f.a, f.b, f.c, rc);
}
uint32_t RandomEstimate(Rng& r) {
    const Opcode op = r.Pick(kEstimateOps);
    const F4 f(r);
    return FpEnc(op, f.d, 0, f.b, 0, r.Chance(20));
}
uint32_t RandomConvert(Rng& r) {
    const uint32_t k = r.Below(10);
    const F4 f(r);
    const Opcode op = k < 4 ? Opcode::Fctiw : k < 8 ? Opcode::Fctiwz : Opcode::Frsp;
    return FpEnc(op, f.d, 0, f.b, 0, r.Chance(20));
}
uint32_t RandomCompareFp(Rng& r) {
    const uint32_t crf = r.Below(8);
    const uint32_t a = Fpr(r), b = Fpr(r);
    static constexpr Opcode kCmps[] = {Opcode::Fcmpu,   Opcode::Fcmpo,   Opcode::PsCmpu0,
                                       Opcode::PsCmpu1, Opcode::PsCmpo0, Opcode::PsCmpo1};
    const uint32_t k = r.Below(8);
    if (k < 6) return ppc::E(kCmps[k]) | (crf << 23) | (a << 16) | (b << 11);
    const F4 f(r);
    return FpEnc(k == 6 ? Opcode::Fsel : Opcode::PsSel, f.d, a, b, f.c, f.rc);
}
uint32_t RandomFpscrOp(Rng& r) {
    const bool rc = r.Chance(20);
    switch (r.Below(6)) {
    case 0: return ppc::XForm(Opcode::Mffs, Fpr(r), 0, 0, rc);
    case 1: {
        const uint32_t fm = r.Chance(30) ? 0xFFu : r.Below(256);
        return ppc::E(Opcode::Mtfsf) | (fm << 17) | (Fpr(r) << 11) | (rc ? 1u : 0u);
    }
    case 2: {
        const uint32_t crf = r.Below(8), imm = r.Below(16);
        return ppc::E(Opcode::Mtfsfi) | (crf << 23) | (imm << 12) | (rc ? 1u : 0u);
    }
    case 3: return ppc::XForm(Opcode::Mtfsb0, r.Below(32), 0, 0, rc);
    case 4: return ppc::XForm(Opcode::Mtfsb1, r.Below(32), 0, 0, rc);
    default: {
        const uint32_t d = r.Below(8), s = r.Below(8);
        return ppc::E(Opcode::Mcrfs) | (d << 23) | (s << 18);
    }
    }
}
uint32_t RandomQuant(Rng& r) {
    const uint32_t f = Fpr(r);
    const uint32_t w = r.Chance(30) ? 1u : 0u, i = r.Below(8);
    const uint32_t k = r.Below(8);
    if (k < 4) {
        static constexpr Opcode kD[] = {Opcode::PsqL, Opcode::PsqLu, Opcode::PsqSt, Opcode::PsqStu};
        return ppc::PsqD(kD[k], f, 4, r.Range(-0x80, 0x80), w, i);
    }
    static constexpr Opcode kX[] = {Opcode::PsqLx, Opcode::PsqStx, Opcode::PsqLux, Opcode::PsqStux};
    return ppc::PsqX(kX[k - 4], f, 4, 5, w, i);
}

// Values for quantized stores: within / outside every integer type's range, fractions, NaN, inf.
uint64_t QuantValue(Rng& r) {
    static constexpr int kInts[] = {0,   1,     -1,    127,    128,   -128,  -129, 255,
                                    256, 32767, 32768, -32768, -32769, 65535, 65536};
    switch (r.Below(4)) {
    case 0: {
        const int v = r.Pick(kInts);
        if (v == 0) return r.Chance(50) ? 0ull : 0x8000000000000000ull;
        const uint64_t a = static_cast<uint64_t>(v < 0 ? -v : v);
        int p = 63;
        while (!(a & (1ull << p))) --p;
        uint64_t bits = (static_cast<uint64_t>(v < 0) << 63) | (static_cast<uint64_t>(p + 1023) << 52) |
                        ((a - (1ull << p)) << (52 - p));
        if (r.Chance(40)) bits |= 1ull << (51 - p);  // + 0.5 ulp-ish fraction
        return bits;
    }
    case 1: {
        const uint32_t sg = r.Below(2);
        const int e = r.Range(-10, 17);
        return SingleNormalAsDouble(sg, e, r.U32());
    }
    default: return RandomDouble(r, true);
    }
}

void SingleInsnCases(Builder& B, uint32_t n, uint32_t (*gen)(Rng&), bool singleishFpr = false) {
    for (uint32_t i = 0; i < n; ++i) {
        Case c = B.New();
        if (singleishFpr)
            for (auto& f : c.init.fpr) f[0] = RandomDouble(B.r, true);
        std::vector<uint32_t> code;
        const uint32_t cnt = InsnCount(B.r);
        code.reserve(cnt);
        for (uint32_t k = 0; k < cnt; ++k) code.push_back(gen(B.r));
        B.Finish(c, std::move(code));
    }
}

// Directed: integer XO / logical ops over pairs of special ints, round-robin across all ops with a coprime
// stride so every opcode runs and samples evenly across kSpecialInts within `cap` (or exhaustively when cap == 0).
void GenIntSpecial(Builder& B, uint32_t cap) {
    constexpr size_t n = sizeof(kSpecialInts) / sizeof(kSpecialInts[0]);
    struct Entry {
        Opcode op;
        bool isLog;
        size_t total;
    };
    std::vector<Entry> ops;
    for (Opcode op : kXoOps) ops.push_back({op, false, Has(op, isa::kOpInB) ? n * n : n});
    for (Opcode op : kLogOps) ops.push_back({op, true, Has(op, isa::kOpInB) ? n * n : n});
    const size_t stride2 = CoprimeStride(n * n), stride1 = CoprimeStride(n);

    for (size_t step = 0;; ++step) {
        bool any = false;
        for (size_t opIdx = 0; opIdx < ops.size(); ++opIdx) {
            const Entry& e = ops[opIdx];
            if (step >= e.total) continue;
            any = true;
            if (cap && B.out.size() >= cap) return;
            const size_t stride = e.total == n * n ? stride2 : stride1;
            const size_t idx = (opIdx * 13u + step * stride) % e.total;
            const size_t i = e.total == n * n ? idx / n : idx;
            const size_t j = e.total == n * n ? idx % n : 0;
            Case c = B.New();
            c.init.gpr[3] = kSpecialInts[i];
            c.init.gpr[4] = kSpecialInts[j];
            const bool oe = !e.isLog && Has(e.op, isa::kOpOe) && B.r.Chance(50);
            const bool rc = B.r.Chance(50);
            const uint32_t w = e.isLog ? LogEnc(e.op, 5, 3, 4, rc) : XoEnc(e.op, 5, 3, 4, oe, rc);
            B.Finish(c, {w});
        }
        if (!any) return;
    }
}

// Directed: FP arithmetic over pairs of special values, round-robin across all double/single/paired/estimate/unary ops.
void GenFpSpecial(Builder& B, uint32_t cap) {
    constexpr size_t n = sizeof(kSpecialDoubles) / sizeof(kSpecialDoubles[0]);
    auto setPair = [&](Case& c, size_t i, size_t j, bool paired) {
        c.init.fpr[1][0] = kSpecialDoubles[i];
        c.init.fpr[2][0] = kSpecialDoubles[j];
        c.init.fpr[3][0] = B.r.Pick(kSpecialDoubles);
        if (paired) {
            c.init.fpr[1][1] = kSpecialDoubles[(i + 7) % n];
            c.init.fpr[2][1] = kSpecialDoubles[(j + 11) % n];
            c.init.fpr[3][1] = B.r.Pick(kSpecialDoubles);
        }
    };
    struct Entry {
        Opcode op;
        bool unary;
        size_t total;
    };
    std::vector<Entry> ops;
    for (Opcode op : kDoubleOps) ops.push_back({op, false, n * n});
    for (Opcode op : kSingleOps) ops.push_back({op, false, n * n});
    for (Opcode op : kPairedOps) ops.push_back({op, false, n * n});
    for (Opcode op : kEstimateOps) ops.push_back({op, true, n * 4});
    for (Opcode op : kUnaryOps) ops.push_back({op, true, n * 4});
    const size_t strideBin = CoprimeStride(n * n), strideUn = CoprimeStride(n * 4);

    for (size_t step = 0;; ++step) {
        bool any = false;
        for (size_t opIdx = 0; opIdx < ops.size(); ++opIdx) {
            const Entry& e = ops[opIdx];
            if (step >= e.total) continue;
            any = true;
            if (cap && B.out.size() >= cap) return;
            const bool paired = Has(e.op, isa::kOpPaired);
            Case c = B.New();
            uint32_t w;
            if (!e.unary) {
                const size_t idx = (opIdx * 17u + step * strideBin) % e.total;
                setPair(c, idx / n, idx % n, paired);
                // f1 = a, f2 = b or c (multiplicand), f3 = addend of fused ops
                const uint32_t fb = Has(e.op, isa::kOpInFC) ? 3u : 2u;
                w = FpEnc(e.op, 5, 1, fb, 2, B.r.Chance(20));
            } else {
                const size_t idx = (opIdx * 11u + step * strideUn) % e.total;
                const size_t i = idx / 4;
                const uint32_t rn = static_cast<uint32_t>(idx & 3u);
                setPair(c, i, (i + 3) % n, paired);
                c.init.fpscr = (c.init.fpscr & ~3u) | rn;
                w = FpEnc(e.op, 5, 0, 1, 0, B.r.Chance(20));
            }
            B.Finish(c, {w});
        }
        if (!any) return;
    }
}

// Directed: single rounding of ties / near ties under every RN and NI, and fused single ops whose
// exact result is a tie that double rounding would break (the error-free tie test).
// Both parts split `cap` evenly and stride across all exponents, rounding modes, and fused opcodes.
void GenFpRounding(Builder& B, uint32_t cap) {
    Rng& r = B.r;
    auto mk = [&](uint32_t rn, bool ni) {
        Case c = B.New();
        c.init.fpscr = rn | (ni ? 4u : 0u);
        return c;
    };
    const uint32_t cap1 = cap ? (cap + 1u) / 2u : 0u;

    // 1. Tie values through frsp, fadds x+0, fmuls x*1, ps_add, fmadds x*1+0, ps_madd.
    std::vector<uint64_t> ties;
    for (int e : {0, -1, 5, -20, 100, 127, -126, -127, -130, -149, -150})
        for (uint64_t low : {1ull << 28, (1ull << 28) - 1, (1ull << 28) + 1, 3ull << 28}) {
            const uint32_t m = r.U32() & 0x7FFFFEu;
            for (uint32_t odd : {0u, 1u}) ties.push_back(SingleNormalAsDouble(r.Below(2), e, m | odd) | low);
        }
    const uint64_t one = PowerOfTwo(0), zero = 0;
    const size_t total1 = ties.size() * 8u;
    const size_t stride1 = CoprimeStride(total1);
    for (size_t step = 0; step < total1; ++step) {
        if (cap1 && B.out.size() >= cap1) break;
        const size_t idx = (step * stride1) % total1;
        const uint64_t x = ties[idx / 8u];
        const uint32_t rn = static_cast<uint32_t>((idx >> 1) & 3u);
        const bool ni = (idx & 1u) != 0;
        Case c = mk(rn, ni);
        c.init.fpr[1][0] = x;
        c.init.fpr[1][1] = ties[r.Below(static_cast<uint32_t>(ties.size()))];
        c.init.fpr[2][0] = one;
        c.init.fpr[2][1] = one;
        c.init.fpr[3][0] = zero;
        c.init.fpr[3][1] = 0x8000000000000000ull;
        uint32_t w;
        switch (step % 6u) {
        case 0: w = FpEnc(Opcode::Frsp, 5, 0, 1, 0, false); break;
        case 1: w = FpEnc(Opcode::Fadds, 5, 1, 3, 0, false); break;
        case 2: w = FpEnc(Opcode::Fmuls, 5, 1, 0, 2, false); break;
        case 3: w = FpEnc(Opcode::PsAdd, 5, 1, 3, 0, false); break;
        case 4: w = FpEnc(Opcode::Fmadds, 5, 1, 3, 2, false); break;
        default: w = FpEnc(Opcode::PsMadd, 5, 1, 3, 2, false); break;
        }
        B.Finish(c, {w});
    }

    // 2. Fused single ops: a, c with 13-bit odd significands (1.xxx with 12 fraction bits) whose product
    //    has exactly 25 significant bits, i.e. is an exact single tie, plus a tiny addend (lost when the
    //    product is rounded to double first).
    static constexpr Opcode kFused[] = {
        Opcode::Fmadds,  Opcode::Fmsubs,   Opcode::Fnmadds,  Opcode::Fnmsubs, Opcode::Fmuls,
        Opcode::PsMul,   Opcode::PsMadd,   Opcode::PsMsub,   Opcode::PsNmadd, Opcode::PsNmsub,
        Opcode::PsMuls0, Opcode::PsMuls1,  Opcode::PsMadds0, Opcode::PsMadds1,
    };
    constexpr size_t nFused = sizeof(kFused) / sizeof(kFused[0]);
    const uint32_t part2Limit = cap ? cap : static_cast<uint32_t>(B.out.size()) + 1600u;
    for (uint32_t t = 0; B.out.size() < part2Limit; ++t) {
        uint32_t i = 0, j = 0;
        do {
            i = 2u * r.Below(2048) + 1u;
            j = 2u * r.Below(2048) + 1u;
        } while (static_cast<uint64_t>(4096u + i) * (4096u + j) >= (1ull << 25));
        const int ea = r.Range(-8, 8), ec = r.Range(-8, 8);
        const uint64_t a = (static_cast<uint64_t>(r.Below(2)) << 63) | (static_cast<uint64_t>(ea + 1023) << 52) |
                           (static_cast<uint64_t>(i) << 40);
        const uint64_t cc = (static_cast<uint64_t>(r.Below(2)) << 63) | (static_cast<uint64_t>(ec + 1023) << 52) |
                            (static_cast<uint64_t>(j) << 40);
        const int k = r.Range(25, 90);
        const uint64_t b =
            r.Chance(10) ? (r.Chance(50) ? 0ull : 0x8000000000000000ull) : PowerOfTwo(ea + ec - k, r.Below(2));
        const Opcode op = kFused[t % nFused];
        const uint32_t rn = static_cast<uint32_t>((t + t / nFused) & 3u);
        Case c = mk(rn, r.Chance(20));
        c.init.fpr[1][0] = a;
        c.init.fpr[2][0] = cc;
        c.init.fpr[3][0] = b;
        c.init.fpr[1][1] = cc;
        c.init.fpr[2][1] = a;
        c.init.fpr[3][1] = b ^ 0x8000000000000000ull;
        B.Finish(c, {FpEnc(op, 5, 1, 3, 2, false)});
    }
}

uint32_t RandomMixed(Rng& r) {
    switch (r.Below(8)) {
    case 0: return RandomIntArith(r);
    case 1: return RandomRotate(r);
    case 2: return RandomCompareCr(r);
    case 3: return RandomFpDouble(r);
    case 4: return RandomFpSingle(r);
    case 5:
    case 6: return RandomPaired(r);
    default: return RandomCompareFp(r);
    }
}

}  // namespace

const char* FamilyName(Family f) {
    switch (f) {
    case Family::IntArith: return "int_arith";
    case Family::IntSpecial: return "int_special";
    case Family::Rotate: return "rotate";
    case Family::CompareCr: return "compare_cr";
    case Family::Branch: return "branch";
    case Family::LoadStore: return "load_store";
    case Family::FpLoadStore: return "fp_load_store";
    case Family::FpDouble: return "fp_double";
    case Family::FpSingle: return "fp_single";
    case Family::FpSpecial: return "fp_special";
    case Family::FpRounding: return "fp_rounding";
    case Family::FpEstimate: return "fp_estimate";
    case Family::FpConvert: return "fp_convert";
    case Family::FpCompare: return "fp_compare";
    case Family::Fpscr: return "fpscr";
    case Family::Paired: return "paired";
    case Family::Quantized: return "quantized";
    case Family::Mixed: return "mixed";
    case Family::Count: break;
    }
    return "?";
}

std::vector<Family> AllFamilies() {
    std::vector<Family> v;
    for (uint32_t i = 0; i < static_cast<uint32_t>(Family::Count); ++i) v.push_back(static_cast<Family>(i));
    return v;
}

std::vector<Case> Generate(Family f, const GenOptions& o) {
    Rng r(o.seed * 0x100000001B3ull + static_cast<uint64_t>(f) * 0x9E3779B97F4A7C15ull + 17);
    Builder B{r, o, f, 0, {}};
    const uint32_t n = o.count;
    switch (f) {
    case Family::IntArith: SingleInsnCases(B, n, RandomIntArith); break;
    case Family::IntSpecial: GenIntSpecial(B, n); break;
    case Family::Rotate: SingleInsnCases(B, n, RandomRotate); break;
    case Family::CompareCr: SingleInsnCases(B, n, RandomCompareCr); break;
    case Family::Branch:
        for (uint32_t i = 0; i < n; ++i) GenBranchCase(B);
        break;
    case Family::LoadStore:
    case Family::FpLoadStore:
        for (uint32_t i = 0; i < n; ++i) {
            Case c = B.New();
            SetupDataWindow(r, c, f == Family::FpLoadStore, f == Family::LoadStore);
            const uint32_t mis = c.init.gpr[4] & 3u;
            std::vector<uint32_t> code;
            const uint32_t cnt = InsnCount(r);
            code.reserve(cnt);
            for (uint32_t k = 0; k < cnt; ++k)
                code.push_back(f == Family::LoadStore ? RandomLoadStore(r, mis) : RandomFpLoadStore(r, mis));
            B.Finish(c, std::move(code));
        }
        break;
    case Family::FpDouble: SingleInsnCases(B, n, RandomFpDouble); break;
    case Family::FpSingle: SingleInsnCases(B, n, RandomFpSingle); break;
    case Family::FpSpecial: GenFpSpecial(B, n); break;
    case Family::FpRounding: GenFpRounding(B, n); break;
    case Family::FpEstimate: SingleInsnCases(B, n, RandomEstimate); break;
    case Family::FpConvert:
        for (uint32_t i = 0; i < n; ++i) {
            Case c = B.New();
            std::vector<uint32_t> code;
            const uint32_t cnt = InsnCount(r);
            for (uint32_t k = 0; k < cnt; ++k) code.push_back(RandomConvert(r));
            if (r.Chance(40)) {  // stfiwx the integer result
                SetupDataWindow(r, c, false, false);
                code.push_back(ppc::XForm(Opcode::Stfiwx, Fpr(r), 4, 5));
            }
            B.Finish(c, std::move(code));
        }
        break;
    case Family::FpCompare: SingleInsnCases(B, n, RandomCompareFp); break;
    case Family::Fpscr:
        for (uint32_t i = 0; i < n; ++i) {
            Case c = B.New();
            // FPR low words become FPSCR images for mtfsf: keep enables mostly off.
            for (auto& fr : c.init.fpr)
                if (r.Chance(50)) {
                    const uint32_t lo = r.U32();
                    const uint32_t keep = r.Chance(80) ? ~0xF8u : ~0u;
                    fr[0] = (fr[0] & 0xFFFFFFFF00000000ull) | (lo & keep);
                }
            std::vector<uint32_t> code;
            const uint32_t cnt = 1u + r.Below(4);
            for (uint32_t k = 0; k < cnt; ++k) code.push_back(r.Chance(70) ? RandomFpscrOp(r) : RandomFpSingle(r));
            B.Finish(c, std::move(code));
        }
        break;
    case Family::Paired: SingleInsnCases(B, n, RandomPaired, true); break;
    case Family::Quantized:
        for (uint32_t i = 0; i < n; ++i) {
            Case c = B.New();
            SetupDataWindow(r, c, true, false);
            for (auto& fr : c.init.fpr) {
                fr[0] = QuantValue(r);
                fr[1] = QuantValue(r);
            }
            std::vector<uint32_t> code;
            const uint32_t cnt = InsnCount(r);
            for (uint32_t k = 0; k < cnt; ++k) code.push_back(RandomQuant(r));
            B.Finish(c, std::move(code));
        }
        break;
    case Family::Mixed:
        for (uint32_t i = 0; i < n; ++i) {
            Case c = B.New();
            std::vector<uint32_t> code;
            const uint32_t cnt = 4u + r.Below(12);
            for (uint32_t k = 0; k < cnt; ++k) code.push_back(RandomMixed(r));
            B.Finish(c, std::move(code));
        }
        break;
    case Family::Count: break;
    }
    return std::move(B.out);
}

}  // namespace oracle::gen
