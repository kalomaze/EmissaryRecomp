// SPDX-License-Identifier: GPL-2.0-or-later
// Poyo frontend: lowering of every non-control-flow instruction to IR. The reference interpreter (src/interp) is the
// specification; each case below computes exactly what its interpreter case computes, in the same order where the
// order is visible (update forms write rD before rA; results are computed from the old register values).
#include "frontend/frontend_internal.h"

#include "isa/cr.h"
#include "poyo/state.h"

#include <bit>

namespace poyo::frontend::detail {

using isa::Opcode;
using namespace ir;

namespace {

// Gekko.h FPSCRExceptionFlag (as interp_fp.cpp).
constexpr uint32_t kFx = 1u << 31, kFex = 1u << 30, kVx = 1u << 29, kOx = 1u << 28, kUx = 1u << 27, kZx = 1u << 26,
                   kXx = 1u << 25, kVxSnan = 1u << 24, kVxIsi = 1u << 23, kVxIdi = 1u << 22, kVxZdz = 1u << 21,
                   kVxImz = 1u << 20, kVxVc = 1u << 19, kVxSoft = 1u << 10, kVxSqrt = 1u << 9, kVxCvi = 1u << 8,
                   kVe = 1u << 7, kOe = 1u << 6, kUe = 1u << 5, kZe = 1u << 4, kXe = 1u << 3;
constexpr uint32_t kVxAny = kVxSnan | kVxIsi | kVxIdi | kVxZdz | kVxImz | kVxVc | kVxSoft | kVxSqrt | kVxCvi;
constexpr uint32_t kAnyX = kOx | kUx | kZx | kXx | kVxAny;
constexpr uint32_t kAnyE = kVe | kOe | kUe | kZe | kXe;
// FPSCR bits that drive the host FP environment (RN, NI): a write that cannot change them needs no SyncFpEnv.
constexpr uint32_t kFpEnvBits = 0x7u;

// SPRs whose mfspr the interpreter computes from something other than State::spr[n] / an IR register, or whose
// mtspr has side effects (interp.cpp ReadSpr / WriteSpr), or which the embedder owns (DEC, WPAR, DMA).
bool SprReadNeedsInterp(uint32_t n) noexcept {
    return n == spr::kXer || n == spr::kSrr0 || n == spr::kSrr1 || n == spr::kDec;
}
bool SprWriteNeedsInterp(uint32_t n) noexcept {
    switch (n) {
        case spr::kXer: case spr::kSrr0: case spr::kSrr1: case spr::kTblW: case spr::kTbuW: case spr::kPvr:
        case spr::kHid0: case spr::kHid1: case spr::kHid2: case spr::kDmaU: case spr::kDmaL: case spr::kWpar:
        case spr::kDec:
            return true;
        default: return false;
    }
}

bool IsGqr(uint32_t n) noexcept { return n >= spr::kGqr0 && n < spr::kGqr0 + 8; }

// Floating-point instructions whose record form is the plain operation plus CR1 (interp_fp.cpp ExecRecordForm
// returns false for them): bit moves.
bool IsFpBitMove(Opcode op) noexcept {
    switch (op) {
        case Opcode::Fsel: case Opcode::Fneg: case Opcode::Fabs: case Opcode::Fnabs: case Opcode::Fmr:
        case Opcode::PsMr: case Opcode::PsNeg: case Opcode::PsAbs: case Opcode::PsNabs: case Opcode::PsSel:
        case Opcode::PsMerge00: case Opcode::PsMerge01: case Opcode::PsMerge10: case Opcode::PsMerge11:
            return true;
        default: return false;
    }
}

bool IsPsq(Opcode op) noexcept {
    switch (op) {
        case Opcode::PsqL: case Opcode::PsqLu: case Opcode::PsqSt: case Opcode::PsqStu: case Opcode::PsqLx:
        case Opcode::PsqLux: case Opcode::PsqStx: case Opcode::PsqStux:
            return true;
        default: return false;
    }
}

struct Lower {
    Builder& b;
    RegionStats* stats;
    uint32_t pc, w;
    Opcode op;
    uint64_t flags;

    ValueId K(uint32_t v) { return b.ConstI32(v); }
    ValueId G(uint32_t r) { return b.Get(GprReg(r)); }
    ValueId G0(uint32_t r) { return r ? G(r) : K(0); }
    void SG(uint32_t r, ValueId v) { b.Set(GprReg(r), v); }
    ValueId F(uint32_t r) { return b.Get(FprReg(r)); }
    void SF(uint32_t r, ValueId v) { b.Set(FprReg(r), v); }
    ValueId P0(uint32_t r) { return b.Ps0(F(r)); }
    ValueId AddImm(ValueId v, uint32_t d) { return d ? b.Add(v, K(d)) : v; }
    bool Rc() const { return (flags & isa::kOpRc) != 0 && isa::Rc(w); }
    bool Oe() const { return (flags & isa::kOpOe) != 0 && isa::Oe(w); }
    uint32_t Rd() const { return isa::Rd(w); }
    uint32_t Ra() const { return isa::Ra(w); }
    uint32_t Rb() const { return isa::Rb(w); }

    void Record(ValueId v) { b.Set(CrReg(0), b.CmpS(v, K(0))); }
    // XER[OV] = ov and XER[SO] |= ov (interp SetOv): the byte keeps its other bits.
    void SetOv(ValueId ov) {
        const ValueId soov = b.Get(Reg::XerSoOv);
        b.Set(Reg::XerSoOv, b.Or(b.And(soov, K(0xFEu)), b.Or(ov, b.ShlI(ov, 1))));
    }
    void Fallback() {
        b.Interp(pc, w);
        CountInterp(stats, op);
    }
    // v != 0 as 0/1.
    ValueId NonZero(ValueId v) { return b.Xor(b.CrBit(b.CmpU(v, K(0)), 2), K(1)); }

    // ---- integer
    // XO-form results: rD, then CA, OV and CR0 as the instruction asks (interp AddForm).
    void Xo(ValueId r, ValueId ca, ValueId ov) {
        SG(Rd(), r);
        if (ca != kNoValue) b.Set(Reg::XerCa, ca);
        if (Oe()) SetOv(ov);
        if (Rc()) Record(r);
    }
    // rD = x + y + c with c = XER[CA] (adde / addme / addze / subfe / subfme / subfze).
    void AddExtended(ValueId x, ValueId y) {
        const ValueId c = b.Get(Reg::XerCa);
        const ValueId ov = Oe() ? b.OvAdde(x, y, c) : kNoValue;
        Xo(b.Adde(x, y, c), b.CarryAdde(x, y, c), ov);
    }
    void Logical(ValueId v) {
        SG(Ra(), v);
        if (Rc()) Record(v);
    }

    // rlwinm's value with the cheapest equal form (shift, mask, or both).
    ValueId RotateMask(ValueId s, uint32_t sh, uint32_t mask) {
        if (mask == 0xFFFFFFFFu) return sh ? b.RotlI(s, sh) : s;
        if (sh == 0) return b.And(s, K(mask));
        const uint32_t shlMask = 0xFFFFFFFFu << sh;          // bits a left shift keeps
        const uint32_t shrMask = 0xFFFFFFFFu >> (32u - sh);  // bits a right shift by 32 - sh keeps
        if ((mask & ~shlMask) == 0) {
            const ValueId v = b.ShlI(s, sh);
            return mask == shlMask ? v : b.And(v, K(mask));
        }
        if ((mask & ~shrMask) == 0) {
            const uint32_t lsb = 32u - sh;
            if (mask == shrMask) return b.ShrI(s, lsb);
            if (mask != 0 && (mask & (mask + 1u)) == 0)
                return b.Ubfx(s, lsb, static_cast<uint32_t>(std::popcount(mask)));
            return b.And(b.ShrI(s, lsb), K(mask));
        }
        return b.And(b.RotlI(s, sh), K(mask));
    }

    // ---- memory
    // Effective address of a D- or X-form access, update forms included (interp_mem.cpp Ea).
    ValueId Ea() {
        if (flags & isa::kOpIndexed) {
            if (flags & isa::kOpUpdate) return b.Add(G(Ra()), G(Rb()));
            return Ra() ? b.Add(G(Ra()), G(Rb())) : G(Rb());
        }
        const uint32_t d = static_cast<uint32_t>(isa::Simm(w));
        if (flags & isa::kOpUpdate) return AddImm(G(Ra()), d);
        return Ra() ? AddImm(G(Ra()), d) : K(d);
    }
    void Update(ValueId ea) {
        if (flags & isa::kOpUpdate) SG(Ra(), ea);
    }

    // ---- condition register
    ValueId CrBitOf(uint32_t bi) { return b.CrBit(b.Get(CrReg(bi >> 2)), bi & 3u); }

    // ---- FPSCR (interp_fp.cpp WithSummary): VX and FEX recomputed from the exception and enable bits.
    ValueId WithSummary(ValueId f) {
        const ValueId f1 = b.And(f, K(~(kVx | kFex)));
        const ValueId vx = NonZero(b.And(f1, K(kVxAny)));
        const ValueId f2 = b.Or(f1, b.ShlI(vx, 29));
        const ValueId fex = NonZero(b.And(b.ShrI(f2, 22), b.And(f2, K(kAnyE))));
        return b.Or(f2, b.ShlI(fex, 30));
    }
    void SetFpscr(ValueId f, uint32_t changedMask) {
        b.Set(Reg::Fpscr, f);
        if (changedMask & kFpEnvBits) b.SyncFpEnv(f);
    }
    // Set FX | flag in fpscr when cond (0/1) is 1 and `flag` (1u << bit) is clear.
    ValueId SetFpscrEx(ValueId fpscr, ValueId cond, uint32_t flag, uint32_t bit) {
        const ValueId trigger = b.AndC(cond, b.ShrI(fpscr, bit));
        return b.Select(trigger, b.Or(fpscr, K(kFx | flag)), fpscr);
    }
    void UpdateCr1() { b.Set(CrReg(1), b.CrFromNibble(b.ShrI(b.Get(Reg::Fpscr), 28))); }

    void Trap(ValueId a, ValueId bv) {
        const uint32_t to = isa::To(w);
        if (to == 0) return;  // never taken
        if (TrapAlways(to)) Fatal("frontend: an always-taken trap is Flow::End, not lowered in a block");
        ValueId cond = kNoValue;
        auto any = [&](ValueId bit) { cond = cond == kNoValue ? bit : b.Or(cond, bit); };
        if (to & 0x1Cu) {
            const ValueId s = b.CmpS(a, bv);
            if (to & 0x10u) any(b.CrBit(s, 0));
            if (to & 0x08u) any(b.CrBit(s, 1));
            if (to & 0x04u) any(b.CrBit(s, 2));
        }
        if (to & 0x03u) {
            const ValueId u = b.CmpU(a, bv);
            if (to & 0x02u) any(b.CrBit(u, 0));
            if (to & 0x01u) any(b.CrBit(u, 1));
        }
        const BlockId trap = b.NewBlock(pc), rest = b.NewBlock(pc + 4);
        b.Branch(cond, trap, rest);
        b.Seal(trap);
        b.Seal(rest);
        b.SetInsertBlock(trap);
        b.HostExit(ExitReason::Trap, pc);
        b.SetInsertBlock(rest);
    }

    void Run();
    void Integer();
    void Memory();
    void Float();
    void FpscrOp();
};

void Lower::Integer() {
    const uint32_t rd = Rd(), ra = Ra(), rb = Rb();
    const uint32_t simm = static_cast<uint32_t>(isa::Simm(w)), uimm = isa::Uimm(w);
    switch (op) {
        // --- immediates
        case Opcode::Addi: SG(rd, ra ? AddImm(G(ra), simm) : K(simm)); return;
        case Opcode::Addis: SG(rd, ra ? AddImm(G(ra), simm << 16) : K(simm << 16)); return;
        case Opcode::Addic:
        case Opcode::AddicRc: {
            const ValueId a = G(ra), k = K(simm);
            const ValueId r = b.Add(a, k);
            const ValueId ca = b.CarryAdd(a, k);
            SG(rd, r);
            b.Set(Reg::XerCa, ca);
            if (op == Opcode::AddicRc) Record(r);
            return;
        }
        case Opcode::Subfic: {  // rD = SIMM - rA, CA = carry of ~rA + SIMM + 1
            const ValueId a = G(ra), k = K(simm);
            const ValueId r = b.Sub(k, a);
            const ValueId ca = b.CarryAdde(b.Not(a), k, K(1));
            SG(rd, r);
            b.Set(Reg::XerCa, ca);
            return;
        }
        case Opcode::Mulli: SG(rd, b.Mul(G(ra), K(simm))); return;
        case Opcode::Cmpi: b.Set(CrReg(isa::CrfD(w)), b.CmpS(G(ra), K(simm))); return;
        case Opcode::Cmpli: b.Set(CrReg(isa::CrfD(w)), b.CmpU(G(ra), K(uimm))); return;
        case Opcode::Ori:
        case Opcode::Oris:
        case Opcode::Xori:
        case Opcode::Xoris: {
            const uint32_t k = (op == Opcode::Oris || op == Opcode::Xoris) ? uimm << 16 : uimm;
            if (k == 0) {
                if (rd != ra) SG(ra, G(rd));  // nop (ori 0,0,0) / mr
                return;
            }
            SG(ra, (op == Opcode::Ori || op == Opcode::Oris) ? b.Or(G(rd), K(k)) : b.Xor(G(rd), K(k)));
            return;
        }
        case Opcode::AndiRc:  // always record (kOpSetsCr0)
        case Opcode::AndisRc: {
            const ValueId v = b.And(G(rd), K(op == Opcode::AndiRc ? uimm : uimm << 16));
            SG(ra, v);
            Record(v);
            return;
        }
        case Opcode::Twi: Trap(G(ra), K(simm)); return;
        case Opcode::Tw: Trap(G(ra), G(rb)); return;

        // --- rotates
        case Opcode::Rlwimi: {
            const uint32_t sh = isa::Sh(w), mb = isa::Mb(w), me = isa::Me(w);
            const uint32_t mask = isa::RotMask(mb, me);
            if (mask == 0xFFFFFFFFu) {
                Logical(sh ? b.RotlI(G(rd), sh) : G(rd));
                return;
            }
            if (mb <= me) {
                const uint32_t lsb = 31u - me, width = me - mb + 1u;
                const uint32_t adj = (sh - lsb) & 31u;
                const ValueId src = adj ? b.RotlI(G(rd), adj) : G(rd);
                Logical(b.Bfi(G(ra), src, lsb, width));
                return;
            }
            const ValueId rot = sh ? b.RotlI(G(rd), sh) : G(rd);
            Logical(b.Or(b.And(G(ra), K(~mask)), b.And(rot, K(mask))));
            return;
        }
        case Opcode::Rlwinm: {
            const uint32_t sh = isa::Sh(w), mb = isa::Mb(w), me = isa::Me(w);
            const uint32_t mask = isa::RotMask(mb, me);
            const ValueId v = RotateMask(G(rd), sh, mask);
            SG(ra, v);
            if (Rc()) {
                // Jit64's rlwinm. quirk (interp.cpp): a wrapping mask stores CR0 zero-extended unless the pre-rotate
                // mask is 0xFF / 0xFFFF.
                const uint32_t prerotate = (mask >> sh) | (mask << ((32u - sh) & 31u));
                if (mb > me && prerotate != 0xFFu && prerotate != 0xFFFFu)
                    b.Set(CrReg(0), b.ZExt(v));
                else
                    Record(v);
            }
            return;
        }
        case Opcode::Rlwnm: {
            const uint32_t mask = isa::RotMask(isa::Mb(w), isa::Me(w));
            const ValueId rot = b.Rotl(G(rd), G(rb));
            Logical(mask == 0xFFFFFFFFu ? rot : b.And(rot, K(mask)));
            return;
        }

        // --- XO-form arithmetic
        case Opcode::Add: {
            const ValueId a = G(ra), c = G(rb);
            Xo(b.Add(a, c), kNoValue, Oe() ? b.OvAdd(a, c) : kNoValue);
            return;
        }
        case Opcode::Addc: {
            const ValueId a = G(ra), c = G(rb);
            Xo(b.Add(a, c), b.CarryAdd(a, c), Oe() ? b.OvAdd(a, c) : kNoValue);
            return;
        }
        case Opcode::Adde: AddExtended(G(ra), G(rb)); return;
        case Opcode::Addme: AddExtended(G(ra), K(0xFFFFFFFFu)); return;
        case Opcode::Addze: AddExtended(G(ra), K(0)); return;
        case Opcode::Subf: {
            const ValueId a = G(ra), c = G(rb);
            // ~a + b + 1 == b - a; its overflow is b - a's (interp AddOverflow is exact for x + y + 1).
            Xo(b.Sub(c, a), kNoValue, Oe() ? b.OvSub(c, a) : kNoValue);
            return;
        }
        case Opcode::Subfc: {
            const ValueId a = G(ra), c = G(rb);
            Xo(b.Sub(c, a), b.CarryAdde(b.Not(a), c, K(1)), Oe() ? b.OvSub(c, a) : kNoValue);
            return;
        }
        case Opcode::Subfe: AddExtended(b.Not(G(ra)), G(rb)); return;
        case Opcode::Subfme: AddExtended(b.Not(G(ra)), K(0xFFFFFFFFu)); return;
        case Opcode::Subfze: AddExtended(b.Not(G(ra)), K(0)); return;
        case Opcode::Neg: {
            const ValueId a = G(ra);
            Xo(b.Neg(a), kNoValue, Oe() ? b.OvSub(K(0), a) : kNoValue);
            return;
        }
        case Opcode::Mullw: {
            const ValueId a = G(ra), c = G(rb);
            Xo(b.Mul(a, c), kNoValue, Oe() ? b.OvMul(a, c) : kNoValue);
            return;
        }
        case Opcode::Mulhw: Xo(b.MulHS(G(ra), G(rb)), kNoValue, kNoValue); return;
        case Opcode::Mulhwu: Xo(b.MulHU(G(ra), G(rb)), kNoValue, kNoValue); return;
        case Opcode::Divw: {
            const ValueId a = G(ra), c = G(rb);
            Xo(b.DivS(a, c), kNoValue, Oe() ? b.OvDivS(a, c) : kNoValue);
            return;
        }
        case Opcode::Divwu: {
            const ValueId a = G(ra), c = G(rb);
            Xo(b.DivU(a, c), kNoValue, Oe() ? b.OvDivU(a, c) : kNoValue);
            return;
        }

        // --- logical, shifts, counts
        case Opcode::And: Logical(rd == rb ? G(rd) : b.And(G(rd), G(rb))); return;
        case Opcode::Andc: Logical(b.AndC(G(rd), G(rb))); return;
        case Opcode::Or: Logical(rd == rb ? G(rd) : b.Or(G(rd), G(rb))); return;  // mr
        case Opcode::Orc: Logical(b.OrC(G(rd), G(rb))); return;
        case Opcode::Nor: Logical(rd == rb ? b.Not(G(rd)) : b.Nor(G(rd), G(rb))); return;  // not
        case Opcode::Nand: Logical(b.Nand(G(rd), G(rb))); return;
        case Opcode::Eqv: Logical(b.Eqv(G(rd), G(rb))); return;
        case Opcode::Xor: Logical(b.Xor(G(rd), G(rb))); return;
        case Opcode::Cntlzw: Logical(b.Cntlz(G(rd))); return;
        case Opcode::Extsb: Logical(b.Extsb(G(rd))); return;
        case Opcode::Extsh: Logical(b.Extsh(G(rd))); return;
        case Opcode::Slw: Logical(b.Shl(G(rd), G(rb))); return;
        case Opcode::Srw: Logical(b.Shr(G(rd), G(rb))); return;
        case Opcode::Sraw: {
            const ValueId s = G(rd), n = G(rb);
            const ValueId ca = b.CarrySar(s, n);
            const ValueId r = b.Sar(s, n);
            b.Set(Reg::XerCa, ca);
            Logical(r);
            return;
        }
        case Opcode::Srawi: {
            const uint32_t sh = isa::Sh(w);
            const ValueId s = G(rd);
            const ValueId ca = sh ? b.CarrySarI(s, sh) : K(0);
            const ValueId r = sh ? b.SarI(s, sh) : s;
            b.Set(Reg::XerCa, ca);
            Logical(r);
            return;
        }
        case Opcode::Cmp: b.Set(CrReg(isa::CrfD(w)), b.CmpS(G(ra), G(rb))); return;
        case Opcode::Cmpl: b.Set(CrReg(isa::CrfD(w)), b.CmpU(G(ra), G(rb))); return;

        // --- condition register
        case Opcode::Crand:
        case Opcode::Crandc:
        case Opcode::Creqv:
        case Opcode::Crnand:
        case Opcode::Crnor:
        case Opcode::Cror:
        case Opcode::Crorc:
        case Opcode::Crxor: {
            const uint32_t ba = isa::CrbA(w), bb = isa::CrbB(w), bd = isa::CrbD(w);
            ValueId v;
            if (ba == bb && (op == Opcode::Crxor || op == Opcode::Creqv || op == Opcode::Crandc ||
                             op == Opcode::Crorc)) {
                v = K((op == Opcode::Creqv || op == Opcode::Crorc) ? 1u : 0u);  // crclr / crset
            } else {
                const ValueId x = CrBitOf(ba);
                const ValueId y = ba == bb ? x : CrBitOf(bb);
                const ValueId one = K(1);
                switch (op) {
                    case Opcode::Crnor: v = b.Xor(b.Or(x, y), one); break;
                    case Opcode::Crandc: v = b.AndC(x, y); break;
                    case Opcode::Crxor: v = b.Xor(x, y); break;
                    case Opcode::Crnand: v = b.Xor(b.And(x, y), one); break;
                    case Opcode::Crand: v = b.And(x, y); break;
                    case Opcode::Creqv: v = b.Xor(b.Xor(x, y), one); break;
                    case Opcode::Crorc: v = b.Or(x, b.Xor(y, one)); break;
                    default: v = b.Or(x, y); break;  // cror
                }
            }
            const Reg field = CrReg(bd >> 2);
            b.Set(field, b.CrSetBit(b.Get(field), bd & 3u, v));
            return;
        }
        case Opcode::Mcrf: b.Set(CrReg(isa::CrfD(w)), b.Get(CrReg(isa::CrfS(w)))); return;
        case Opcode::Mfcr: {
            ValueId v = kNoValue;
            for (uint32_t f = 0; f < 8; ++f) {
                ValueId n = b.CrNibble(b.Get(CrReg(f)));
                if (f != 7) n = b.ShlI(n, (7u - f) * 4u);
                v = v == kNoValue ? n : b.Or(v, n);
            }
            SG(rd, v);
            return;
        }
        case Opcode::Mtcrf: {
            const uint32_t crm = isa::Crm(w);
            if (crm == 0) return;
            const ValueId s = G(rd);
            for (uint32_t f = 0; f < 8; ++f) {
                if (((crm >> (7u - f)) & 1u) == 0) continue;
                const uint32_t sh = (7u - f) * 4u;
                ValueId n = sh ? b.ShrI(s, sh) : s;
                if (sh != 28) n = b.And(n, K(0xFu));
                b.Set(CrReg(f), b.CrFromNibble(n));
            }
            return;
        }
        case Opcode::Mcrxr: {  // CR field = [SO OV CA 0], then those XER bits clear
            const ValueId soov = b.Get(Reg::XerSoOv), ca = b.Get(Reg::XerCa);
            const ValueId nibble = b.Or(b.ShlI(b.And(soov, K(kXerSo)), 2),
                                        b.Or(b.ShlI(b.And(soov, K(kXerOv)), 2), b.ShlI(b.And(ca, K(1)), 1)));
            b.Set(CrReg(isa::CrfD(w)), b.CrFromNibble(nibble));
            b.Set(Reg::XerCa, K(0));
            b.Set(Reg::XerSoOv, K(0));
            return;
        }

        // --- system registers
        case Opcode::Mfspr:
        case Opcode::Mftb: {
            const uint32_t n = isa::Spr(w);
            ValueId v;
            if (n == spr::kLr) v = b.Get(Reg::Lr);
            else if (n == spr::kCtr) v = b.Get(Reg::Ctr);
            else if (IsGqr(n)) v = b.Get(GqrReg(n - spr::kGqr0));
            else if (n == spr::kTbl || n == spr::kTbu) v = b.CallHelper(HelperId::MfTb, n);
            else if (n == 937) v = b.CallHelper(HelperId::MfSpr, 953);  // UPMCn mirror PMCn
            else if (n == 938) v = b.CallHelper(HelperId::MfSpr, 954);
            else if (n == 941) v = b.CallHelper(HelperId::MfSpr, 957);
            else if (n == 942) v = b.CallHelper(HelperId::MfSpr, 958);
            else if (n == 1010) v = b.And(b.CallHelper(HelperId::MfSpr, 1010), K(~1u));  // IABR reads TE clear
            else v = b.CallHelper(HelperId::MfSpr, n & 1023u);
            SG(rd, v);
            return;
        }
        case Opcode::Mtspr: {
            const uint32_t n = isa::Spr(w);
            const ValueId v = G(rd);
            if (n == spr::kLr) b.Set(Reg::Lr, v);
            else if (n == spr::kCtr) b.Set(Reg::Ctr, v);
            else if (IsGqr(n)) b.Set(GqrReg(n - spr::kGqr0), v);
            else b.CallHelper(HelperId::MtSpr, n & 1023u, v);
            return;
        }
        case Opcode::Mfmsr: SG(rd, b.Get(Reg::Msr)); return;
        case Opcode::Mtmsr: b.Set(Reg::Msr, G(rd)); return;

        // No architectural effect (interp.cpp).
        case Opcode::Isync:
        case Opcode::Sync:
        case Opcode::Eieio:
        case Opcode::Dcbt:
        case Opcode::Dcbtst:
        case Opcode::Dcba:
        case Opcode::Tlbie:
        case Opcode::Tlbsync: return;

        default: Fallback(); return;
    }
}

void Lower::Memory() {
    const uint32_t rd = Rd(), ra = Ra();
    switch (op) {
        case Opcode::Lbz: case Opcode::Lbzu: case Opcode::Lbzx: case Opcode::Lbzux:
        case Opcode::Lhz: case Opcode::Lhzu: case Opcode::Lhzx: case Opcode::Lhzux:
        case Opcode::Lha: case Opcode::Lhau: case Opcode::Lhax: case Opcode::Lhaux:
        case Opcode::Lwz: case Opcode::Lwzu: case Opcode::Lwzx: case Opcode::Lwzux:
        case Opcode::Lhbrx: case Opcode::Lwbrx: {
            const ValueId ea = Ea();
            ValueId v;
            switch (isa::Info(op).memSize) {
                case 1: v = b.Load8(ea); break;
                case 2:
                    v = (flags & isa::kOpSignExtend) ? b.Load16S(ea)
                        : (flags & isa::kOpByteReverse) ? b.LoadRev16(ea) : b.Load16(ea);
                    break;
                default: v = (flags & isa::kOpByteReverse) ? b.LoadRev32(ea) : b.Load32(ea); break;
            }
            SG(rd, v);
            Update(ea);
            return;
        }
        case Opcode::Stb: case Opcode::Stbu: case Opcode::Stbx: case Opcode::Stbux:
        case Opcode::Sth: case Opcode::Sthu: case Opcode::Sthx: case Opcode::Sthux:
        case Opcode::Stw: case Opcode::Stwu: case Opcode::Stwx: case Opcode::Stwux:
        case Opcode::Sthbrx: case Opcode::Stwbrx: {
            const ValueId ea = Ea();
            const ValueId v = G(rd);
            switch (isa::Info(op).memSize) {
                case 1: b.Store8(ea, v); break;
                case 2:
                    if (flags & isa::kOpByteReverse) b.StoreRev16(ea, v);
                    else b.Store16(ea, v);
                    break;
                default:
                    if (flags & isa::kOpByteReverse) b.StoreRev32(ea, v);
                    else b.Store32(ea, v);
                    break;
            }
            Update(ea);
            return;
        }
        case Opcode::Lmw: {  // EA computed once; an rA inside rD..r31 is loaded like the others
            const ValueId ea = Ea();
            for (uint32_t i = rd; i <= 31; ++i) SG(i, b.Load32(AddImm(ea, (i - rd) * 4u)));
            return;
        }
        case Opcode::Stmw: {
            const ValueId ea = Ea();
            for (uint32_t i = rd; i <= 31; ++i) b.Store32(AddImm(ea, (i - rd) * 4u), G(i));
            return;
        }
        case Opcode::Lswi: {  // interp LoadString: n bytes into rD, rD+1, ... (wrapping), each register zero-filled
            const uint32_t nb = isa::Nb(w);
            const uint32_t n = nb == 0 ? 32u : nb;
            const ValueId ea = G0(ra);
            for (uint32_t off = 0; off < n; off += 4) {
                const uint32_t rem = n - off < 4 ? n - off : 4u;
                const ValueId a = AddImm(ea, off);
                ValueId v;
                switch (rem) {
                    case 4: v = b.Load32(a); break;
                    case 3: v = b.Or(b.ShlI(b.Load16(a), 16), b.ShlI(b.Load8(AddImm(ea, off + 2)), 8)); break;
                    case 2: v = b.ShlI(b.Load16(a), 16); break;
                    default: v = b.ShlI(b.Load8(a), 24); break;
                }
                SG((rd + off / 4u) & 31u, v);
            }
            return;
        }
        case Opcode::Dcbz:
        case Opcode::DcbzL: b.Dcbz(Ea()); return;
        case Opcode::Icbi: b.Icbi(Ea()); return;
        case Opcode::Dcbst:
        case Opcode::Dcbf:
        case Opcode::Dcbi: b.DcbFlush(Ea()); return;

        // --- floating-point loads and stores
        case Opcode::Lfs: case Opcode::Lfsu: case Opcode::Lfsx: case Opcode::Lfsux: {
            const ValueId ea = Ea();
            SF(rd, b.Dup(b.SingleToDouble(b.Load32(ea))));
            Update(ea);
            return;
        }
        case Opcode::Lfd: case Opcode::Lfdu: case Opcode::Lfdx: case Opcode::Lfdux: {
            const ValueId ea = Ea();
            SF(rd, b.InsertPs0(F(rd), b.BitsToF64(b.Load64(ea))));
            Update(ea);
            return;
        }
        case Opcode::Stfs: case Opcode::Stfsu: case Opcode::Stfsx: case Opcode::Stfsux: {
            const ValueId ea = Ea();
            b.Store32(ea, b.DoubleToSingle(P0(rd)));
            Update(ea);
            return;
        }
        case Opcode::Stfd: case Opcode::Stfdu: case Opcode::Stfdx: case Opcode::Stfdux: {
            const ValueId ea = Ea();
            b.Store64(ea, b.F64ToBits(P0(rd)));
            Update(ea);
            return;
        }
        case Opcode::Stfiwx: b.Store32(Ea(), b.Trunc(b.F64ToBits(P0(rd)))); return;

        // --- quantized (rA = 0 is an Interp fallback, see NeedsInterp)
        case Opcode::PsqL:
        case Opcode::PsqLu:
        case Opcode::PsqSt:
        case Opcode::PsqStu: {
            const ValueId ea = AddImm(G(ra), static_cast<uint32_t>(isa::PsqD(w)));
            const ValueId gqr = b.Get(GqrReg(isa::PsqI(w)));
            if (op == Opcode::PsqL || op == Opcode::PsqLu)
                SF(rd, b.PsqLoad(ea, gqr, isa::PsqW(w)));
            else
                b.PsqStore(ea, F(rd), gqr, isa::PsqW(w));
            if (op == Opcode::PsqLu || op == Opcode::PsqStu) SG(ra, ea);
            return;
        }
        case Opcode::PsqLx:
        case Opcode::PsqLux:
        case Opcode::PsqStx:
        case Opcode::PsqStux: {
            const ValueId ea = b.Add(G(ra), G(Rb()));
            const ValueId gqr = b.Get(GqrReg(isa::PsqIx(w)));
            if (op == Opcode::PsqLx || op == Opcode::PsqLux)
                SF(rd, b.PsqLoad(ea, gqr, isa::PsqWx(w)));
            else
                b.PsqStore(ea, F(rd), gqr, isa::PsqWx(w));
            if (op == Opcode::PsqLux || op == Opcode::PsqStux) SG(ra, ea);
            return;
        }

        default: Fallback(); return;
    }
}

void Lower::FpscrOp() {
    switch (op) {
        case Opcode::Mtfsb0: {  // Jit64::mtfsb0x
            const uint32_t mask = 0x80000000u >> isa::CrbD(w);
            if (mask == kFex || mask == kVx) return;
            ValueId f = b.And(b.Get(Reg::Fpscr), K(~mask));
            if (mask & (kAnyX | kAnyE)) f = WithSummary(f);
            SetFpscr(f, mask);
            return;
        }
        case Opcode::Mtfsb1: {  // Jit64::mtfsb1x
            const uint32_t mask = 0x80000000u >> isa::CrbD(w);
            if (mask == kFex || mask == kVx) return;
            const ValueId old = b.Get(Reg::Fpscr);
            ValueId f = b.Or(old, K(mask));
            if (mask & kAnyX) {  // FX when the exception bit was clear
                const ValueId wasClear = b.Xor(b.ShrI(b.And(old, K(mask)), 31u - isa::CrbD(w)), K(1));
                f = b.Or(f, b.ShlI(wasClear, 31));
            }
            if (mask & (kAnyX | kAnyE)) f = WithSummary(f);
            SetFpscr(f, mask);
            return;
        }
        case Opcode::Mtfsfi: {  // Jit64::mtfsfix
            const uint32_t field = isa::CrfD(w);
            const uint32_t mask = 0xF0000000u >> (4u * field);
            const uint32_t imm = isa::FpImm(w) << (28u - 4u * field);
            ValueId f = b.And(b.Get(Reg::Fpscr), K(~mask));
            if (imm) f = b.Or(f, K(imm));
            if (mask & (kFex | kVx | kAnyX | kAnyE)) f = WithSummary(f);
            SetFpscr(f, mask);
            return;
        }
        case Opcode::Mtfsf: {  // Jit64::mtfsfx
            const uint32_t fm = isa::Fm(w);
            uint32_t mask = 0;
            for (uint32_t i = 0; i < 8; ++i)
                if (fm & (1u << i)) mask |= 0xFu << (i * 4u);
            if (mask == 0) {  // nothing written; the value equals the old one (summaries untouched)
                return;
            }
            const ValueId value = b.Trunc(b.F64ToBits(P0(Rb())));
            ValueId f;
            if (mask == 0xFFFFFFFFu) {
                f = value;
            } else {
                f = b.Or(b.And(b.Get(Reg::Fpscr), K(~mask)), b.And(value, K(mask)));
            }
            if (mask & (kFex | kVx | kAnyX | kAnyE)) f = WithSummary(f);
            SetFpscr(f, mask);
            return;
        }
        case Opcode::Mcrfs: {  // CR field = FPSCR field, then the exception bits read (FX, sticky X bits) clear
            const uint32_t shift = 4u * (7u - isa::CrfS(w));
            const ValueId old = b.Get(Reg::Fpscr);
            ValueId n = shift ? b.ShrI(old, shift) : old;
            if (shift != 28) n = b.And(n, K(0xFu));
            b.Set(CrReg(isa::CrfD(w)), b.CrFromNibble(n));
            const uint32_t mask = (0xFu << shift) & (kFx | kAnyX);
            if (mask != 0) SetFpscr(WithSummary(b.And(old, K(~mask))), mask);
            return;
        }
        default: Fallback(); return;
    }
}

void Lower::Float() {
    const uint32_t fd = isa::Frd(w), fa = isa::Fra(w), fb = isa::Frb(w), fc = isa::Frc(w);
    if (Rc() && !IsFpBitMove(op)) {
        Fallback();  // Dolphin's Interpreter semantics with full FPSCR updates (NeedsInterp agrees)
        return;
    }
    // Scalar double result: ps0 replaced, ps1 kept. Single result: both lanes.
    auto dbl = [&](ValueId r) { SF(fd, b.InsertPs0(F(fd), r)); };
    auto sgl = [&](ValueId r) { SF(fd, b.Dup(r)); };
    switch (op) {
        case Opcode::Fadd: dbl(b.FAdd(P0(fa), P0(fb))); break;
        case Opcode::Fsub: dbl(b.FSub(P0(fa), P0(fb))); break;
        case Opcode::Fmul: dbl(b.FMul(P0(fa), P0(fc))); break;
        case Opcode::Fdiv: dbl(b.FDiv(P0(fa), P0(fb))); break;
        case Opcode::Fmadd: dbl(b.FMadd(P0(fa), P0(fc), P0(fb))); break;
        case Opcode::Fmsub: dbl(b.FMsub(P0(fa), P0(fc), P0(fb))); break;
        case Opcode::Fnmadd: dbl(b.FNmadd(P0(fa), P0(fc), P0(fb))); break;
        case Opcode::Fnmsub: dbl(b.FNmsub(P0(fa), P0(fc), P0(fb))); break;
        case Opcode::Fsel: dbl(b.FSel(P0(fa), P0(fc), P0(fb))); break;
        case Opcode::Fctiw: dbl(b.FCtiw(P0(fb))); break;
        case Opcode::Fctiwz: dbl(b.FCtiwz(P0(fb))); break;
        case Opcode::Fneg: dbl(b.FNeg(P0(fb))); break;
        case Opcode::Fabs: dbl(b.FAbs(P0(fb))); break;
        case Opcode::Fnabs: dbl(b.FNabs(P0(fb))); break;
        case Opcode::Fmr:
            if (fd != fb) dbl(P0(fb));
            break;
        case Opcode::Frsqrte: {  // Jit64's GenFrsqrte also sets FX|ZX (+-0) / FX|VXSQRT (negative finite or -inf)
            const ValueId x = P0(fb);
            const ValueId c = b.CmpF(x, b.ConstF64Bits(0));
            ValueId f = SetFpscrEx(b.Get(Reg::Fpscr), b.CrBit(c, 2), kZx, 26);
            f = SetFpscrEx(f, b.CrBit(c, 0), kVxSqrt, 9);
            dbl(b.FRsqrte(x));
            b.Set(Reg::Fpscr, f);  // exception bits only: the host environment is unchanged
            break;
        }
        case Opcode::Fadds: sgl(b.FAddS(P0(fa), P0(fb))); break;
        case Opcode::Fsubs: sgl(b.FSubS(P0(fa), P0(fb))); break;
        case Opcode::Fmuls: sgl(b.FMulS(P0(fa), P0(fc))); break;
        case Opcode::Fdivs: sgl(b.FDivS(P0(fa), P0(fb))); break;
        case Opcode::Fmadds: sgl(b.FMaddS(P0(fa), P0(fc), P0(fb))); break;
        case Opcode::Fmsubs: sgl(b.FMsubS(P0(fa), P0(fc), P0(fb))); break;
        case Opcode::Fnmadds: sgl(b.FNmaddS(P0(fa), P0(fc), P0(fb))); break;
        case Opcode::Fnmsubs: sgl(b.FNmsubS(P0(fa), P0(fc), P0(fb))); break;
        case Opcode::Frsp: sgl(b.FRsp(P0(fb))); break;
        case Opcode::Fres: {  // Jit64's GenFres also sets FX|ZX on +0.0 (not -0.0)
            const ValueId r = b.FRes(P0(fb));
            sgl(r);
            // isa::FRes(x) == +inf iff Bits(x) == 0 (+0.0); -0.0 -> -inf, every other value is finite or NaN.
            const ValueId isPosZero = b.CrBit(b.CmpF(r, b.ConstF64Bits(0x7FF0000000000000ull)), 2);
            b.Set(Reg::Fpscr, SetFpscrEx(b.Get(Reg::Fpscr), isPosZero, kZx, 26));
            break;
        }
        case Opcode::Fcmpu:
        case Opcode::Fcmpo: b.Set(CrReg(isa::CrfD(w)), b.CmpF(P0(fa), P0(fb))); break;
        case Opcode::PsCmpu0:
        case Opcode::PsCmpo0: b.Set(CrReg(isa::CrfD(w)), b.Ps(Op::PsCmp0, F(fa), F(fb))); break;
        case Opcode::PsCmpu1:
        case Opcode::PsCmpo1: b.Set(CrReg(isa::CrfD(w)), b.Ps(Op::PsCmp1, F(fa), F(fb))); break;

        // --- paired single
        case Opcode::PsAdd: SF(fd, b.Ps(Op::PsAdd, F(fa), F(fb))); break;
        case Opcode::PsSub: SF(fd, b.Ps(Op::PsSub, F(fa), F(fb))); break;
        case Opcode::PsMul: SF(fd, b.Ps(Op::PsMul, F(fa), F(fc))); break;
        case Opcode::PsDiv: SF(fd, b.Ps(Op::PsDiv, F(fa), F(fb))); break;
        case Opcode::PsMadd: SF(fd, b.Ps(Op::PsMadd, F(fa), F(fc), F(fb))); break;
        case Opcode::PsMsub: SF(fd, b.Ps(Op::PsMsub, F(fa), F(fc), F(fb))); break;
        case Opcode::PsNmadd: SF(fd, b.Ps(Op::PsNmadd, F(fa), F(fc), F(fb))); break;
        case Opcode::PsNmsub: SF(fd, b.Ps(Op::PsNmsub, F(fa), F(fc), F(fb))); break;
        case Opcode::PsMadds0: SF(fd, b.Ps(Op::PsMadds0, F(fa), F(fc), F(fb))); break;
        case Opcode::PsMadds1: SF(fd, b.Ps(Op::PsMadds1, F(fa), F(fc), F(fb))); break;
        case Opcode::PsMuls0: SF(fd, b.Ps(Op::PsMuls0, F(fa), F(fc))); break;
        case Opcode::PsMuls1: SF(fd, b.Ps(Op::PsMuls1, F(fa), F(fc))); break;
        case Opcode::PsSum0: SF(fd, b.Ps(Op::PsSum0, F(fa), F(fc), F(fb))); break;
        case Opcode::PsSum1: SF(fd, b.Ps(Op::PsSum1, F(fa), F(fc), F(fb))); break;
        case Opcode::PsSel: SF(fd, b.Ps(Op::PsSel, F(fa), F(fc), F(fb))); break;
        case Opcode::PsRes: {
            const ValueId r = b.Ps(Op::PsRes, F(fb));
            SF(fd, r);
            // ToSingle(FRes(x)) == +inf iff Bits(x) == 0 (+0.0) in every rounding mode.
            const ValueId pinf = b.ConstF64Bits(0x7FF0000000000000ull);
            const ValueId z0 = b.CrBit(b.CmpF(b.Ps0(r), pinf), 2);
            const ValueId z1 = b.CrBit(b.CmpF(b.Ps1(r), pinf), 2);
            b.Set(Reg::Fpscr, SetFpscrEx(b.Get(Reg::Fpscr), b.Or(z0, z1), kZx, 26));
            break;
        }
        case Opcode::PsRsqrte: {
            const ValueId pb = F(fb);
            const ValueId zero = b.ConstF64Bits(0);
            const ValueId c0 = b.CmpF(b.Ps0(pb), zero);
            const ValueId c1 = b.CmpF(b.Ps1(pb), zero);
            ValueId f = SetFpscrEx(b.Get(Reg::Fpscr), b.Or(b.CrBit(c0, 2), b.CrBit(c1, 2)), kZx, 26);
            f = SetFpscrEx(f, b.Or(b.CrBit(c0, 0), b.CrBit(c1, 0)), kVxSqrt, 9);
            SF(fd, b.Ps(Op::PsRsqrte, pb));
            b.Set(Reg::Fpscr, f);
            break;
        }
        case Opcode::PsNeg: SF(fd, b.Ps(Op::PsNeg, F(fb))); break;
        case Opcode::PsAbs: SF(fd, b.Ps(Op::PsAbs, F(fb))); break;
        case Opcode::PsNabs: SF(fd, b.Ps(Op::PsNabs, F(fb))); break;
        case Opcode::PsMr:
            if (fd != fb) SF(fd, F(fb));
            break;
        case Opcode::PsMerge00: SF(fd, b.Ps(Op::PsMerge00, F(fa), F(fb))); break;
        case Opcode::PsMerge01: SF(fd, b.Ps(Op::PsMerge01, F(fa), F(fb))); break;
        case Opcode::PsMerge10: SF(fd, b.Ps(Op::PsMerge10, F(fa), F(fb))); break;
        case Opcode::PsMerge11: SF(fd, b.Ps(Op::PsMerge11, F(fa), F(fb))); break;

        case Opcode::Mtfsb0:
        case Opcode::Mtfsb1:
        case Opcode::Mtfsfi:
        case Opcode::Mtfsf:
        case Opcode::Mcrfs: FpscrOp(); return;
        default: Fallback(); return;
    }
    if (Rc()) UpdateCr1();  // bit moves only (arithmetic record forms fell back above)
}

void Lower::Run() {
    if (NeedsInterp(op, w)) {
        Fallback();
        return;
    }
    if (flags & (isa::kOpLoad | isa::kOpStore | isa::kOpInvalidate)) {
        Memory();
        return;
    }
    if (flags & isa::kOpFloat) {
        Float();
        return;
    }
    Integer();
}

}  // namespace

bool TrapAlways(uint32_t to) noexcept {
    // Signed <, >, == cover every pair, and so do unsigned <, >, ==.
    return (to & 0x1Cu) == 0x1Cu || (to & 0x07u) == 0x07u;
}

bool NeedsInterp(Opcode op, uint32_t word) noexcept {
    const uint64_t flags = isa::Flags(op);
    switch (op) {
        case Opcode::Rfi:
        case Opcode::Lwarx:
        case Opcode::Stwcx:   // copies XER[SO] and tests the reservation (State::reserve*, not IR registers)
        case Opcode::Lswx:
        case Opcode::Stswx:   // byte count from XER at run time
        case Opcode::Stswi:   // aligned read-merge-write words (interp StoreString)
        case Opcode::Eciwx:
        case Opcode::Ecowx:
        case Opcode::Mfsr:
        case Opcode::Mtsr:
        case Opcode::Mfsrin:
        case Opcode::Mtsrin:
        case Opcode::Mffs:    // ps0 = 0xFFF80000'00000000 | FPSCR needs a 64-bit OR the IR does not have
            return true;
        case Opcode::Mfspr:
        case Opcode::Mftb: return SprReadNeedsInterp(isa::Spr(word));
        case Opcode::Mtspr: return SprWriteNeedsInterp(isa::Spr(word));
        default: break;
    }
    // psq_* with rA = 0 run Dolphin's Interpreter conversions (interp_mem.cpp QuantizedLoad / QuantizedStore).
    if (IsPsq(op) && isa::Ra(word) == 0) return true;
    // Floating-point record forms other than bit moves: Dolphin's Interpreter with its FPSCR logic.
    if ((flags & isa::kOpFloat) && (flags & isa::kOpRc) && isa::Rc(word) && !IsFpBitMove(op)) return true;
    return false;
}

void CountInterp(RegionStats* stats, Opcode op) noexcept {
    if (!stats) return;
    ++stats->interpFallbacks;
    ++stats->interpByOpcode[static_cast<uint32_t>(op)];
}

void LowerNormal(Builder& b, uint32_t pc, uint32_t word, Opcode op, RegionStats* stats) {
    Lower l{b, stats, pc, word, op, isa::Flags(op)};
    l.Run();
}

Cond EmitBranchCond(Builder& b, uint32_t word, bool ctr) {
    const uint32_t bo = isa::Bo(word), bi = isa::Bi(word);
    ValueId ctrCond = kNoValue, crCond = kNoValue;
    bool ctrInvert = false, crInvert = false;
    if (ctr && (bo & isa::kBoDontDecrement) == 0) {  // CTR is decremented before the test
        const ValueId c = b.Sub(b.Get(Reg::Ctr), b.ConstI32(1));
        b.Set(Reg::Ctr, c);
        ctrCond = b.CrBit(b.CmpU(c, b.ConstI32(0)), 2);  // CTR == 0
        ctrInvert = (bo & isa::kBoBranchIfCtr0) == 0;
    }
    if ((bo & isa::kBoDontCheckCondition) == 0) {
        crCond = b.CrBit(b.Get(CrReg(bi >> 2)), bi & 3u);
        crInvert = (bo & isa::kBoBranchIfTrue) == 0;
    }
    if (ctrCond != kNoValue && crCond != kNoValue) {
        const ValueId one = b.ConstI32(1);
        const ValueId x = ctrInvert ? b.Xor(ctrCond, one) : ctrCond;
        const ValueId y = crInvert ? b.Xor(crCond, one) : crCond;
        return {b.And(x, y), false};
    }
    if (ctrCond != kNoValue) return {ctrCond, ctrInvert};
    if (crCond != kNoValue) return {crCond, crInvert};
    return {};
}

}  // namespace poyo::frontend::detail
