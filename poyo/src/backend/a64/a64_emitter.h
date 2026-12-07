// Poyo: a minimal AArch64 instruction encoder (no third-party code). Portable C++: it only produces 32-bit words,
// so its byte-exact tests (tests/backend_a64_encoder_tests.cpp, reference words from clang's assembler) run on every
// host.
//
// Conventions:
//   - registers are plain numbers: R (general, 0..30; 31 means ZR or SP as the instruction defines it) and V (SIMD&FP,
//     0..31); `x` selects the 64-bit form (X registers, sf = 1), otherwise the 32-bit (W) form;
//   - an operand that does not fit its field marks the emitter bad (ok() == false, error() says why) and emits a BRK,
//     so the backend fails the compilation instead of producing wrong code;
//   - branches to Labels are fixed up in Finish(); a target out of the instruction's range makes Finish() fail
//     (the backend then recompiles with far branches: InvertedBranchOver + B).
#pragma once

#include <cstdint>
#include <vector>

namespace poyo::a64 {

using R = uint8_t;
using V = uint8_t;
inline constexpr R ZR = 31;
inline constexpr R SP = 31;

enum class Cond : uint8_t { EQ, NE, HS, LO, MI, PL, VS, VC, HI, LS, GE, LT, GT, LE, AL, NV };
constexpr Cond Invert(Cond c) { return static_cast<Cond>(static_cast<uint8_t>(c) ^ 1u); }
enum class Shift : uint8_t { LSL, LSR, ASR, ROR };
enum class Ext : uint8_t { UXTB, UXTH, UXTW, UXTX, SXTB, SXTH, SXTW, SXTX };

// Load / store forms. Scale (bytes per immediate unit) follows the access size.
enum class LS : uint8_t {
    STRB, LDRB, LDRSB_W, LDRSB_X,
    STRH, LDRH, LDRSH_W, LDRSH_X,
    STR_W, LDR_W, LDRSW,
    STR_X, LDR_X,
    STR_S, LDR_S, STR_D, LDR_D, STR_Q, LDR_Q,
};
// Pair forms.
enum class LSP : uint8_t { STP_W, LDP_W, STP_X, LDP_X, STP_S, LDP_S, STP_D, LDP_D, STP_Q, LDP_Q };
enum class Index : uint8_t { Offset, Pre, Post };

// FP scalar size.
enum class FSize : uint8_t { S, D };

struct Label {
    uint32_t id = ~0u;
    bool valid() const { return id != ~0u; }
};

class Emitter {
public:
    Emitter() = default;

    // ---- buffer
    const std::vector<uint32_t>& words() const noexcept { return code_; }
    std::vector<uint32_t>& words() noexcept { return code_; }
    uint32_t Pos() const noexcept { return static_cast<uint32_t>(code_.size() * 4); }  // bytes
    void Emit(uint32_t word) { code_.push_back(word); }
    void Patch(uint32_t bytePos, uint32_t word) { code_[bytePos / 4] = word; }
    bool ok() const noexcept { return error_ == nullptr; }
    const char* error() const noexcept { return error_; }
    void Clear();

    // ---- labels
    Label NewLabel();
    void Bind(Label l);
    bool IsBound(Label l) const { return labelPos_[l.id] != kUnbound; }
    uint32_t LabelPos(Label l) const { return labelPos_[l.id]; }
    // Resolves every label reference. False (with error()) on an unbound label or a target out of range.
    bool Finish();
    // True if Finish() failed only because a branch was out of range (so far branches would help).
    bool rangeError() const noexcept { return rangeError_; }

    // ---- integer arithmetic
    void AddImm(bool x, R d, R n, uint32_t imm12, bool lsl12 = false);   // d, n may be SP
    void AddsImm(bool x, R d, R n, uint32_t imm12, bool lsl12 = false);  // n may be SP
    void SubImm(bool x, R d, R n, uint32_t imm12, bool lsl12 = false);
    void SubsImm(bool x, R d, R n, uint32_t imm12, bool lsl12 = false);
    void CmpImm(bool x, R n, uint32_t imm12, bool lsl12 = false) { SubsImm(x, ZR, n, imm12, lsl12); }
    void CmnImm(bool x, R n, uint32_t imm12, bool lsl12 = false) { AddsImm(x, ZR, n, imm12, lsl12); }
    // Encodable as an add/sub immediate (12 bits, optionally shifted by 12)?
    static bool IsAddImm(uint64_t v) { return v < 0x1000u || ((v & 0xFFFu) == 0 && v < 0x1000000u); }
    // d = n + imm or n - imm when |imm| fits one add/sub immediate; false otherwise (nothing emitted).
    bool TryAddImm(bool x, R d, R n, int64_t imm);

    void AddReg(bool x, R d, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0);
    void AddsReg(bool x, R d, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0);
    void SubReg(bool x, R d, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0);
    void SubsReg(bool x, R d, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0);
    void CmpReg(bool x, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0) { SubsReg(x, ZR, n, m, s, amount); }
    void CmnReg(bool x, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0) { AddsReg(x, ZR, n, m, s, amount); }
    void Neg(bool x, R d, R m) { SubReg(x, d, ZR, m); }
    // Extended register forms (n may be SP; with SP the "LSL" alias is UXTX / UXTW).
    void AddExt(bool x, R d, R n, R m, Ext e, uint32_t amount = 0);
    void AddsExt(bool x, R d, R n, R m, Ext e, uint32_t amount = 0);
    void SubExt(bool x, R d, R n, R m, Ext e, uint32_t amount = 0);
    void SubsExt(bool x, R d, R n, R m, Ext e, uint32_t amount = 0);
    void CmpExt(bool x, R n, R m, Ext e, uint32_t amount = 0) { SubsExt(x, ZR, n, m, e, amount); }
    void Adc(bool x, R d, R n, R m);
    void Adcs(bool x, R d, R n, R m);
    void Sbc(bool x, R d, R n, R m);
    void Sbcs(bool x, R d, R n, R m);

    // ---- logical
    // Bitmask immediate encoding (N:immr:imms in bits 12:6:0) for a 32- or 64-bit operand; false if not encodable.
    static bool EncodeLogicalImm(uint64_t imm, bool x, uint32_t* nImmrImms);
    void AndImm(bool x, R d, R n, uint64_t imm);   // d may be SP
    void OrrImm(bool x, R d, R n, uint64_t imm);   // d may be SP
    void EorImm(bool x, R d, R n, uint64_t imm);   // d may be SP
    void AndsImm(bool x, R d, R n, uint64_t imm);
    void TstImm(bool x, R n, uint64_t imm) { AndsImm(x, ZR, n, imm); }
    void AndReg(bool x, R d, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0);
    void BicReg(bool x, R d, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0);
    void OrrReg(bool x, R d, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0);
    void OrnReg(bool x, R d, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0);
    void EorReg(bool x, R d, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0);
    void EonReg(bool x, R d, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0);
    void AndsReg(bool x, R d, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0);
    void BicsReg(bool x, R d, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0);
    void TstReg(bool x, R n, R m, Shift s = Shift::LSL, uint32_t amount = 0) { AndsReg(x, ZR, n, m, s, amount); }
    void Mov(bool x, R d, R m) { OrrReg(x, d, ZR, m); }  // register move (not SP)
    void MovSp(R d, R n) { AddImm(true, d, n, 0); }       // to / from SP
    void Mvn(bool x, R d, R m) { OrnReg(x, d, ZR, m); }

    // ---- move wide
    void Movz(bool x, R d, uint16_t imm, uint32_t hw = 0);
    void Movn(bool x, R d, uint16_t imm, uint32_t hw = 0);
    void Movk(bool x, R d, uint16_t imm, uint32_t hw = 0);
    void MovImm32(R d, uint32_t v);  // shortest movz / movn / orr / movz+movk sequence (W form)
    void MovImm64(R d, uint64_t v);  // shortest sequence (X form)
    void MovImm64Fixed(R d, uint64_t v);  // always movz + 3 movk (patchable: relocations)

    // ---- bitfield / shifts
    void Sbfm(bool x, R d, R n, uint32_t immr, uint32_t imms);
    void Bfm(bool x, R d, R n, uint32_t immr, uint32_t imms);
    void Ubfm(bool x, R d, R n, uint32_t immr, uint32_t imms);
    void Extr(bool x, R d, R n, R m, uint32_t lsb);
    void LslImm(bool x, R d, R n, uint32_t sh);
    void LsrImm(bool x, R d, R n, uint32_t sh);
    void AsrImm(bool x, R d, R n, uint32_t sh);
    void RorImm(bool x, R d, R n, uint32_t sh) { Extr(x, d, n, n, sh); }
    void Ubfx(bool x, R d, R n, uint32_t lsb, uint32_t width);
    void Sbfx(bool x, R d, R n, uint32_t lsb, uint32_t width);
    void Bfi(bool x, R d, R n, uint32_t lsb, uint32_t width);
    void Bfxil(bool x, R d, R n, uint32_t lsb, uint32_t width);
    void Ubfiz(bool x, R d, R n, uint32_t lsb, uint32_t width);
    void Sxtb(bool x, R d, R n) { Sbfm(x, d, n, 0, 7); }
    void Sxth(bool x, R d, R n) { Sbfm(x, d, n, 0, 15); }
    void Sxtw(R d, R n) { Sbfm(true, d, n, 0, 31); }
    void Uxtb(R d, R n) { Ubfm(false, d, n, 0, 7); }
    void Uxth(R d, R n) { Ubfm(false, d, n, 0, 15); }
    void Lslv(bool x, R d, R n, R m);
    void Lsrv(bool x, R d, R n, R m);
    void Asrv(bool x, R d, R n, R m);
    void Rorv(bool x, R d, R n, R m);

    // ---- multiply / divide
    void Madd(bool x, R d, R n, R m, R a);
    void Msub(bool x, R d, R n, R m, R a);
    void Mul(bool x, R d, R n, R m) { Madd(x, d, n, m, ZR); }
    void Mneg(bool x, R d, R n, R m) { Msub(x, d, n, m, ZR); }
    void Smaddl(R d, R n, R m, R a);
    void Umaddl(R d, R n, R m, R a);
    void Smull(R d, R n, R m) { Smaddl(d, n, m, ZR); }
    void Umull(R d, R n, R m) { Umaddl(d, n, m, ZR); }
    void Smulh(R d, R n, R m);
    void Umulh(R d, R n, R m);
    void Sdiv(bool x, R d, R n, R m);
    void Udiv(bool x, R d, R n, R m);

    // ---- one-source
    void Clz(bool x, R d, R n);
    void Cls(bool x, R d, R n);
    void Rbit(bool x, R d, R n);
    void Rev(bool x, R d, R n);    // whole register byte reverse
    void Rev16(bool x, R d, R n);
    void Rev32(R d, R n);          // X form only

    // ---- conditional
    void Csel(bool x, R d, R n, R m, Cond c);
    void Csinc(bool x, R d, R n, R m, Cond c);
    void Csinv(bool x, R d, R n, R m, Cond c);
    void Csneg(bool x, R d, R n, R m, Cond c);
    void Cset(bool x, R d, Cond c) { Csinc(x, d, ZR, ZR, Invert(c)); }
    void Csetm(bool x, R d, Cond c) { Csinv(x, d, ZR, ZR, Invert(c)); }
    void Cinc(bool x, R d, R n, Cond c) { Csinc(x, d, n, n, Invert(c)); }
    void CcmpImm(bool x, R n, uint32_t imm5, uint32_t nzcv, Cond c);
    void CcmnImm(bool x, R n, uint32_t imm5, uint32_t nzcv, Cond c);
    void CcmpReg(bool x, R n, R m, uint32_t nzcv, Cond c);
    void CcmnReg(bool x, R n, R m, uint32_t nzcv, Cond c);

    // ---- loads / stores (rt is a general register for the integer forms, a V register for S / D / Q)
    void LdSt(LS op, uint8_t rt, R n, uint32_t byteOffset);  // scaled unsigned imm12 (offset a multiple of the size)
    void LdStUnscaled(LS op, uint8_t rt, R n, int32_t offset);  // ldur / stur (-256..255)
    void LdStPre(LS op, uint8_t rt, R n, int32_t offset);       // [n, #off]!
    void LdStPost(LS op, uint8_t rt, R n, int32_t offset);      // [n], #off
    // [n, m, ext #(shift ? log2(size) : 0)]; ext UXTX means LSL. ext must be UXTW, UXTX, SXTW or SXTX.
    void LdStReg(LS op, uint8_t rt, R n, R m, Ext e = Ext::UXTX, bool shift = false);
    // Any offset: imm12 scaled, else unscaled imm9; false if neither fits (nothing emitted).
    bool TryLdStOffset(LS op, uint8_t rt, R n, int64_t offset);
    void LdStPair(LSP op, uint8_t t1, uint8_t t2, R n, int32_t offset, Index idx = Index::Offset);
    void Ldar(bool x, R t, R n);
    void Stlr(bool x, R t, R n);
    static uint32_t LSScaleLog2(LS op);

    // ---- branches
    void B(Label l);
    void Bl(Label l);
    void BCond(Cond c, Label l);
    void Cbz(bool x, R t, Label l);
    void Cbnz(bool x, R t, Label l);
    void Tbz(R t, uint32_t bit, Label l);
    void Tbnz(R t, uint32_t bit, Label l);
    void Adr(R d, Label l);
    // Raw relative forms (offset in bytes from this instruction); out-of-range marks the emitter bad.
    void BRel(int64_t offset);
    void BlRel(int64_t offset);
    void BCondRel(Cond c, int64_t offset);
    void AdrRel(R d, int64_t offset);
    void Adrp(R d, int64_t pageDelta);  // pageDelta in 4 KiB pages
    void Br(R n);
    void Blr(R n);
    void Ret(R n = 30);
    static bool BRelInRange(int64_t offset) { return (offset & 3) == 0 && offset >= -(int64_t{1} << 27) && offset < (int64_t{1} << 27); }

    // ---- floating point (scalar)
    void FmovReg(FSize s, V d, V n);
    void FmovToGpr(FSize s, R d, V n);    // fmov wd, sn / fmov xd, dn
    void FmovFromGpr(FSize s, V d, R n);  // fmov sd, wn / fmov dd, xn
    void FmovToGprHigh(R d, V n);         // fmov xd, vn.d[1]
    void FmovFromGprHigh(V d, R n);       // fmov vd.d[1], xn
    void Fadd(FSize s, V d, V n, V m);
    void Fsub(FSize s, V d, V n, V m);
    void Fmul(FSize s, V d, V n, V m);
    void Fdiv(FSize s, V d, V n, V m);
    void Fnmul(FSize s, V d, V n, V m);
    void Fmax(FSize s, V d, V n, V m);
    void Fmin(FSize s, V d, V n, V m);
    void Fmadd(FSize s, V d, V n, V m, V a);
    void Fmsub(FSize s, V d, V n, V m, V a);
    void Fnmadd(FSize s, V d, V n, V m, V a);
    void Fnmsub(FSize s, V d, V n, V m, V a);
    void Fneg(FSize s, V d, V n);
    void Fabs(FSize s, V d, V n);
    void Fsqrt(FSize s, V d, V n);
    void Frinti(FSize s, V d, V n);  // round to integral in current FPCR rounding mode
    void FcvtDS(V d, V n);  // fcvt dd, sn
    void FcvtSD(V d, V n);  // fcvt sd, dn
    void Fcmp(FSize s, V n, V m);
    void FcmpZero(FSize s, V n);
    void Fcmpe(FSize s, V n, V m);
    void Fcsel(FSize s, V d, V n, V m, Cond c);
    void Fcvtzs(bool x, FSize s, R d, V n);
    void Fcvtzu(bool x, FSize s, R d, V n);
    void Scvtf(bool x, FSize s, V d, R n);
    void Ucvtf(bool x, FSize s, V d, R n);
    void FmovImm(FSize s, V d, uint8_t imm8);

    // ---- SIMD (the forms the backend needs: whole-register moves, 64-bit lanes, 2D arithmetic)
    void MovV(V d, V n);                           // mov vd.16b, vn.16b
    void InsD(V d, uint32_t di, V n, uint32_t ni);  // mov vd.d[di], vn.d[ni]
    void InsDFromGpr(V d, uint32_t di, R n);        // mov vd.d[di], xn
    void UmovD(R d, V n, uint32_t i);               // mov xd, vn.d[i]
    void DupD(V d, V n, uint32_t i);                // dup vd.2d, vn.d[i]
    void DupDScalar(V d, V n, uint32_t i);          // mov dd, vn.d[i]
    void DupDFromGpr(V d, R n);                     // dup vd.2d, xn
    void Zip1D(V d, V n, V m);
    void Zip2D(V d, V n, V m);
    void Ext16B(V d, V n, V m, uint32_t imm4);
    void And16B(V d, V n, V m);
    void Orr16B(V d, V n, V m);
    void Eor16B(V d, V n, V m);
    void Bsl16B(V d, V n, V m);
    void Bit16B(V d, V n, V m);
    void Bif16B(V d, V n, V m);
    void Fadd2D(V d, V n, V m);
    void Fsub2D(V d, V n, V m);
    void Fmul2D(V d, V n, V m);
    void Fdiv2D(V d, V n, V m);
    void Fneg2D(V d, V n);
    void Fabs2D(V d, V n);
    void Fcmge2DZero(V d, V n);
    void Fcmeq2D(V d, V n, V m);
    void Fcvtl2D(V d, V n);  // fcvtl vd.2d, vn.2s
    void Fcvtn2S(V d, V n);  // fcvtn vd.2s, vn.2d
    void Movi2DZero(V d);    // movi vd.2d, #0
    void Fmla2D(V d, V n, V m);
    void Fmls2D(V d, V n, V m);
    void Add2D(V d, V n, V m);
    void Shl2D(V d, V n, uint32_t shift);
    void Cmeq2D(V d, V n, V m);
    void Bic16B(V d, V n, V m);
    void Uminv4S(V d, V n);
    void Umaxv4S(V d, V n);
    void Rev32_8B(V d, V n);
    void Rev32_16B(V d, V n);
    void Rev64_8B(V d, V n);
    void Rev64_16B(V d, V n);
    void Rev16_8B(V d, V n);
    void Ext8B(V d, V n, V m, uint32_t imm3);
    void Fmul2S(V d, V n, V m);
    void Fcvtzs2S(V d, V n);
    void Scvtf2D(V d, V n);
    void Smin2S(V d, V n, V m);
    void Smax2S(V d, V n, V m);
    void Fcmeq2S(V d, V n, V m);
    void Dup2SFromGpr(V d, R n);
    void Dup2S(V d, V n, uint32_t i);
    void Uxtl8H(V d, V n);
    void Sxtl8H(V d, V n);
    void Uxtl4S(V d, V n);
    void Sxtl4S(V d, V n);
    void Uxtl2D(V d, V n);
    void Sxtl2D(V d, V n);
    void Sqxtn4H(V d, V n);
    void Sqxtun4H(V d, V n);
    void Sqxtn8B(V d, V n);
    void Sqxtun8B(V d, V n);

    // ---- system
    void MrsFpcr(R t);
    void MsrFpcr(R t);
    void MrsFpsr(R t);
    void MsrFpsr(R t);
    void Dmb(uint32_t crm);  // 0xB = ish
    void Dsb(uint32_t crm);
    void Isb();
    void Brk(uint16_t imm);
    void Nop();

private:
    enum class Fix : uint8_t { B26, Imm19, Imm14, Adr21 };
    struct Fixup {
        uint32_t pos;    // byte position of the instruction
        uint32_t label;
        Fix kind;
    };
    static constexpr uint32_t kUnbound = ~0u;

    void Bad(const char* why);
    void AddSubImm(uint32_t base, bool x, R d, R n, uint32_t imm12, bool lsl12);
    void AddSubShifted(uint32_t base, bool x, R d, R n, R m, Shift s, uint32_t amount);
    void AddSubExt(uint32_t base, bool x, R d, R n, R m, Ext e, uint32_t amount);
    void LogicalImm(uint32_t base, bool x, R d, R n, uint64_t imm);
    void LogicalReg(uint32_t base, bool x, R d, R n, R m, Shift s, uint32_t amount);
    void Wide(uint32_t base, bool x, R d, uint16_t imm, uint32_t hw);
    void Bitfield(uint32_t base, bool x, R d, R n, uint32_t immr, uint32_t imms);
    void DataProc2(uint32_t opcode, bool x, R d, R n, R m);
    void DataProc1(uint32_t opcode, bool x, R d, R n);
    void CondSel(uint32_t base, bool x, R d, R n, R m, Cond c);
    void CondCmp(uint32_t base, bool x, R n, uint32_t rmOrImm, uint32_t nzcv, Cond c, bool imm);
    void LdStIdx(LS op, uint8_t rt, R n, int32_t offset, uint32_t idxBits);
    void Fp2(uint32_t opcode, FSize s, V d, V n, V m);
    void Fp1(uint32_t opcode, FSize s, V d, V n);
    void Fp3(uint32_t base, FSize s, V d, V n, V m, V a);
    void FpInt(uint32_t base, bool x, FSize s, uint32_t d, uint32_t n);
    void Vec3(uint32_t base, V d, V n, V m) { Emit(base | (uint32_t{m} << 16) | (uint32_t{n} << 5) | d); }
    void Vec2(uint32_t base, V d, V n) { Emit(base | (uint32_t{n} << 5) | d); }
    void LabelRef(Fix kind, Label l, uint32_t word);

    std::vector<uint32_t> code_;
    std::vector<uint32_t> labelPos_;
    std::vector<Fixup> fixups_;
    const char* error_ = nullptr;
    bool rangeError_ = false;
};

}  // namespace poyo::a64
