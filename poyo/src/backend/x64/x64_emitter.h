// Poyo x86-64 native code writer: a TPDE-style growing TextWriter plus a minimal, zero-dependency x86-64 instruction
// encoder covering the exact legacy, SSE2/4.1, AVX/AVX2, FMA3, and BMI1/2 subset emitted by Poyo's x64 backend.
// Symmetric with src/backend/a64/a64_emitter.h; verified against GNU as / objdump by poyo_backend_x64_encoder_tests.
#pragma once

#include "base/base.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace poyo::backend::x64 {

inline constexpr uint8_t kNoReg = 0xFFu;

// ---------------------------------------------------------------------------------------------------------------
// Value-type register and memory operands (zero virtuals, zero slicing, zero heap allocations).

struct Reg8;
struct Reg16;
struct Reg32;
struct Reg64;

struct Reg8 {
    uint8_t id = 0;
    constexpr explicit Reg8(uint8_t idx = 0) noexcept : id(idx) {}
    constexpr uint8_t getIdx() const noexcept { return id; }
    constexpr bool operator==(Reg8 o) const noexcept { return id == o.id; }
    constexpr bool operator!=(Reg8 o) const noexcept { return id != o.id; }
};

struct Reg16 {
    uint8_t id = 0;
    constexpr explicit Reg16(uint8_t idx = 0) noexcept : id(idx) {}
    constexpr uint8_t getIdx() const noexcept { return id; }
    constexpr bool operator==(Reg16 o) const noexcept { return id == o.id; }
    constexpr bool operator!=(Reg16 o) const noexcept { return id != o.id; }
};

struct Reg32 {
    uint8_t id = 0;
    constexpr explicit Reg32(uint8_t idx = 0) noexcept : id(idx) {}
    constexpr uint8_t getIdx() const noexcept { return id; }
    constexpr Reg64 cvt64() const noexcept;
    constexpr Reg16 cvt16() const noexcept { return Reg16(id); }
    constexpr Reg8 cvt8() const noexcept { return Reg8(id); }
    constexpr bool operator==(Reg32 o) const noexcept { return id == o.id; }
    constexpr bool operator!=(Reg32 o) const noexcept { return id != o.id; }
};

struct Reg64 {
    uint8_t id = 0;
    constexpr explicit Reg64(uint8_t idx = 0) noexcept : id(idx) {}
    constexpr uint8_t getIdx() const noexcept { return id; }
    constexpr Reg32 cvt32() const noexcept { return Reg32(id); }
    constexpr Reg16 cvt16() const noexcept { return Reg16(id); }
    constexpr Reg8 cvt8() const noexcept { return Reg8(id); }
    constexpr bool operator==(Reg64 o) const noexcept { return id == o.id; }
    constexpr bool operator!=(Reg64 o) const noexcept { return id != o.id; }
};

constexpr Reg64 Reg32::cvt64() const noexcept { return Reg64(id); }

struct Xmm {
    uint8_t id = 0;
    constexpr explicit Xmm(uint8_t idx = 0) noexcept : id(idx) {}
    constexpr uint8_t getIdx() const noexcept { return id; }
    constexpr bool operator==(Xmm o) const noexcept { return id == o.id; }
    constexpr bool operator!=(Xmm o) const noexcept { return id != o.id; }
};

// Sized general-purpose register (for width-parametric helpers such as AluOp).
struct Gpr {
    uint8_t id = 0;
    uint8_t bits = 64;
    constexpr Gpr() noexcept = default;
    constexpr Gpr(uint8_t idx, uint8_t b) noexcept : id(idx), bits(b) {}
    constexpr Gpr(Reg8 r) noexcept : id(r.id), bits(8) {}
    constexpr Gpr(Reg16 r) noexcept : id(r.id), bits(16) {}
    constexpr Gpr(Reg32 r) noexcept : id(r.id), bits(32) {}
    constexpr Gpr(Reg64 r) noexcept : id(r.id), bits(64) {}
    constexpr uint8_t getIdx() const noexcept { return id; }
};

struct RipTag {};

struct RegExp {
    uint8_t base = kNoReg;
    uint8_t index = kNoReg;
    uint8_t scale = 1;
    bool isRip = false;
    int32_t disp = 0;

    constexpr RegExp() noexcept = default;
    constexpr RegExp(Reg64 r) noexcept : base(r.id) {}
    constexpr RegExp(RipTag) noexcept : isRip(true) {}
};

namespace detail {
constexpr int32_t AddDisp(int32_t a, int64_t b) noexcept {
    return static_cast<int32_t>(static_cast<uint32_t>(a) + static_cast<uint32_t>(b));
}
constexpr int32_t SubDisp(int32_t a, int64_t b) noexcept {
    return static_cast<int32_t>(static_cast<uint32_t>(a) - static_cast<uint32_t>(b));
}
}  // namespace detail

constexpr RegExp operator*(Reg64 r, int scale) noexcept {
    RegExp e;
    e.index = r.id;
    e.scale = static_cast<uint8_t>(scale);
    return e;
}
constexpr RegExp operator*(int scale, Reg64 r) noexcept { return r * scale; }

constexpr RegExp operator+(RegExp a, int64_t d) noexcept {
    a.disp = detail::AddDisp(a.disp, d);
    return a;
}
constexpr RegExp operator-(RegExp a, int64_t d) noexcept {
    a.disp = detail::SubDisp(a.disp, d);
    return a;
}
constexpr RegExp operator+(Reg64 r, int64_t d) noexcept { return RegExp(r) + d; }
constexpr RegExp operator-(Reg64 r, int64_t d) noexcept { return RegExp(r) - d; }
constexpr RegExp operator+(RipTag, int64_t d) noexcept { return RegExp(RipTag{}) + d; }
constexpr RegExp operator-(RipTag, int64_t d) noexcept { return RegExp(RipTag{}) - d; }

constexpr RegExp operator+(RegExp a, RegExp b) noexcept {
    RegExp out = a;
    out.disp = detail::AddDisp(a.disp, b.disp);
    out.isRip = a.isRip || b.isRip;
    if (b.base != kNoReg) {
        if (out.base == kNoReg) {
            out.base = b.base;
        } else {
            out.index = b.base;
            out.scale = 1;
        }
    }
    if (b.index != kNoReg) {
        out.index = b.index;
        out.scale = b.scale;
    }
    return out;
}
constexpr RegExp operator+(Reg64 a, Reg64 b) noexcept { return RegExp(a) + RegExp(b); }
constexpr RegExp operator+(Reg64 a, RegExp b) noexcept { return RegExp(a) + b; }
constexpr RegExp operator+(RegExp a, Reg64 b) noexcept { return a + RegExp(b); }

struct Mem {
    RegExp ea;
    uint8_t bits = 0;  // 0 = unsized (ptr[]), else 8 / 16 / 32 / 64 / 128
};

struct MemProxy {
    uint8_t bits = 0;
    constexpr Mem operator[](RegExp ea) const noexcept { return {ea, bits}; }
};

// Register-or-memory operand (implicitly constructed from any register or Mem; no slicing).
struct Rm {
    bool isMem = false;
    uint8_t reg = 0;
    uint8_t bits = 0;
    Mem mem{};

    constexpr Rm() noexcept = default;
    constexpr Rm(Reg8 r) noexcept : isMem(false), reg(r.id), bits(8) {}
    constexpr Rm(Reg16 r) noexcept : isMem(false), reg(r.id), bits(16) {}
    constexpr Rm(Reg32 r) noexcept : isMem(false), reg(r.id), bits(32) {}
    constexpr Rm(Reg64 r) noexcept : isMem(false), reg(r.id), bits(64) {}
    constexpr Rm(Gpr r) noexcept : isMem(false), reg(r.id), bits(r.bits) {}
    constexpr Rm(Xmm x) noexcept : isMem(false), reg(x.id), bits(128) {}
    constexpr Rm(Mem m) noexcept : isMem(true), reg(0), bits(m.bits), mem(m) {}
};

namespace regs {
inline constexpr Reg64 rax{0}, rcx{1}, rdx{2}, rbx{3}, rsp{4}, rbp{5}, rsi{6}, rdi{7},
    r8{8}, r9{9}, r10{10}, r11{11}, r12{12}, r13{13}, r14{14}, r15{15};
inline constexpr Reg32 eax{0}, ecx{1}, edx{2}, ebx{3}, esp{4}, ebp{5}, esi{6}, edi{7},
    r8d{8}, r9d{9}, r10d{10}, r11d{11}, r12d{12}, r13d{13}, r14d{14}, r15d{15};
inline constexpr Reg16 ax{0}, cx{1}, dx{2}, bx{3}, sp{4}, bp{5}, si{6}, di{7},
    r8w{8}, r9w{9}, r10w{10}, r11w{11}, r12w{12}, r13w{13}, r14w{14}, r15w{15};
inline constexpr Reg8 al{0}, cl{1}, dl{2}, bl{3}, spl{4}, bpl{5}, sil{6}, dil{7},
    r8b{8}, r9b{9}, r10b{10}, r11b{11}, r12b{12}, r13b{13}, r14b{14}, r15b{15};
inline constexpr Xmm xmm0{0}, xmm1{1}, xmm2{2}, xmm3{3}, xmm4{4}, xmm5{5}, xmm6{6}, xmm7{7},
    xmm8{8}, xmm9{9}, xmm10{10}, xmm11{11}, xmm12{12}, xmm13{13}, xmm14{14}, xmm15{15};
inline constexpr RipTag rip{};
inline constexpr MemProxy ptr{0}, byte{8}, word{16}, dword{32}, qword{64}, xword{128};
}  // namespace regs

// ---------------------------------------------------------------------------------------------------------------
// TPDE-style hot-cursor TextWriter: unchecked pointer writes after a single Ensure(n) check, growing seamlessly
// without retry loops or global error state.

class TextWriter {
public:
    explicit TextWriter(size_t initialCap = 4096) noexcept {
        buf_.resize(initialCap < 64 ? 64 : initialCap);
        cur_ = buf_.data();
        end_ = buf_.data() + buf_.size();
    }

    POYO_FORCE_INLINE void Ensure(size_t n = 16) noexcept {
        if (POYO_UNLIKELY(static_cast<size_t>(end_ - cur_) < n)) Grow(n);
    }
    POYO_FORCE_INLINE void U8(uint8_t v) noexcept { *cur_++ = v; }
    POYO_FORCE_INLINE void U16(uint16_t v) noexcept {
        std::memcpy(cur_, &v, 2);
        cur_ += 2;
    }
    POYO_FORCE_INLINE void U32(uint32_t v) noexcept {
        std::memcpy(cur_, &v, 4);
        cur_ += 4;
    }
    POYO_FORCE_INLINE void U64(uint64_t v) noexcept {
        std::memcpy(cur_, &v, 8);
        cur_ += 8;
    }
    POYO_FORCE_INLINE void Patch8(uint32_t off, uint8_t v) noexcept { buf_[off] = v; }
    POYO_FORCE_INLINE void Patch32(uint32_t off, uint32_t v) noexcept { std::memcpy(buf_.data() + off, &v, 4); }

    uint32_t size() const noexcept { return static_cast<uint32_t>(cur_ - buf_.data()); }
    uint8_t* data() noexcept { return buf_.data(); }
    const uint8_t* data() const noexcept { return buf_.data(); }

private:
    void Grow(size_t need) noexcept;

    std::vector<uint8_t> buf_;
    uint8_t* cur_ = nullptr;
    uint8_t* end_ = nullptr;
};

// ---------------------------------------------------------------------------------------------------------------
// Flat label handle + minimal x86-64 CodeWriter.

struct Label {
    static constexpr uint32_t kUnassigned = 0xFFFFFFFFu;
    mutable uint32_t id = kUnassigned;
    Label() noexcept = default;
    Label(const Label&) = delete;
    Label& operator=(const Label&) = delete;
    Label(Label&&) noexcept = default;
    Label& operator=(Label&&) noexcept = default;
};

enum class BranchHint : uint8_t { Auto, Short, Near };

// x86 condition code nibbles (low 4 bits of Jcc / CMOVcc / SETcc opcodes).
enum Cc : uint8_t {
    kO = 0, kNo = 1, kB = 2, kAe = 3, kE = 4, kNe = 5, kBe = 6, kA = 7,
    kS = 8, kNs = 9, kP = 10, kNp = 11, kL = 12, kGe = 13, kLe = 14, kG = 15,
};

class CodeWriter {
public:
    static constexpr BranchHint T_AUTO = BranchHint::Auto;
    static constexpr BranchHint T_SHORT = BranchHint::Short;
    static constexpr BranchHint T_NEAR = BranchHint::Near;

    explicit CodeWriter(size_t initialCap = 4096) noexcept : tw_(initialCap) {}

    void setDefaultJmpNEAR(bool v) noexcept { defaultNear_ = v; }
    uint32_t getSize() const noexcept { return tw_.size(); }
    uint8_t* data() noexcept { return tw_.data(); }
    const uint8_t* data() const noexcept { return tw_.data(); }
    bool ok() const noexcept { return !failed_ && unboundUses_ == 0; }

    // Raw bytes.
    void db(uint8_t v) noexcept { tw_.Ensure(1); tw_.U8(v); }
    void dd(uint32_t v) noexcept { tw_.Ensure(4); tw_.U32(v); }
    void dq(uint64_t v) noexcept { tw_.Ensure(8); tw_.U64(v); }

    // Labels & branches.
    void L(const Label& l) noexcept;
    void jmp(const Label& l, BranchHint hint = BranchHint::Auto) noexcept;
    void jmp(const Rm& rm) noexcept;
    void jcc(uint8_t cc, const Label& l, BranchHint hint = BranchHint::Auto) noexcept;
    void jo(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kO, l, h); }
    void jno(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kNo, l, h); }
    void jb(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kB, l, h); }
    void jae(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kAe, l, h); }
    void je(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kE, l, h); }
    void jz(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kE, l, h); }
    void jne(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kNe, l, h); }
    void jnz(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kNe, l, h); }
    void jbe(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kBe, l, h); }
    void ja(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kA, l, h); }
    void js(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kS, l, h); }
    void jns(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kNs, l, h); }
    void jp(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kP, l, h); }
    void jnp(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kNp, l, h); }
    void jl(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kL, l, h); }
    void jge(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kGe, l, h); }
    void jle(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kLe, l, h); }
    void jg(const Label& l, BranchHint h = BranchHint::Auto) noexcept { jcc(kG, l, h); }
    void call(const Rm& rm) noexcept;
    void ret() noexcept { db(0xC3); }
    void ret(uint16_t imm) noexcept { tw_.Ensure(3); tw_.U8(0xC2); tw_.U16(imm); }

    // Stack & data movement.
    void push(Reg64 r) noexcept;
    void push(uint32_t imm) noexcept;
    void pop(Reg64 r) noexcept;
    void mov(Gpr dst, const Rm& src) noexcept;
    void mov(Mem dst, Gpr src) noexcept;
    void mov(Reg8 dst, uint64_t imm) noexcept;
    void mov(Reg16 dst, uint64_t imm) noexcept;
    void mov(Reg32 dst, uint64_t imm) noexcept;
    void mov(Reg64 dst, uint64_t imm) noexcept;
    void mov(Mem dst, uint64_t imm) noexcept;
    void lea(Reg64 dst, Mem src) noexcept;
    void lea(Reg32 dst, Mem src) noexcept;
    void movzx(Gpr dst, const Rm& src) noexcept;
    void movsx(Gpr dst, const Rm& src) noexcept;
    void movsxd(Reg64 dst, const Rm& src) noexcept;
    void movbe(Gpr dst, Mem src) noexcept;
    void movbe(Mem dst, Gpr src) noexcept;
    void xchg(Reg64 a, Reg64 b) noexcept;
    void bswap(Reg32 r) noexcept;
    void bswap(Reg64 r) noexcept;

    // Integer ALU.
    void add(Gpr dst, const Rm& src) noexcept { EmitAlu(0, dst, src); }
    void add(Mem dst, Gpr src) noexcept { EmitAluMemReg(0, dst, src); }
    void add(const Rm& dst, uint64_t imm) noexcept { EmitAluImm(0, dst, imm); }
    void or_(Gpr dst, const Rm& src) noexcept { EmitAlu(1, dst, src); }
    void or_(Mem dst, Gpr src) noexcept { EmitAluMemReg(1, dst, src); }
    void or_(const Rm& dst, uint64_t imm) noexcept { EmitAluImm(1, dst, imm); }
    void sbb(Gpr dst, const Rm& src) noexcept { EmitAlu(3, dst, src); }
    void and_(Gpr dst, const Rm& src) noexcept { EmitAlu(4, dst, src); }
    void and_(Mem dst, Gpr src) noexcept { EmitAluMemReg(4, dst, src); }
    void and_(const Rm& dst, uint64_t imm) noexcept { EmitAluImm(4, dst, imm); }
    void sub(Gpr dst, const Rm& src) noexcept { EmitAlu(5, dst, src); }
    void sub(Mem dst, Gpr src) noexcept { EmitAluMemReg(5, dst, src); }
    void sub(const Rm& dst, uint64_t imm) noexcept { EmitAluImm(5, dst, imm); }
    void xor_(Gpr dst, const Rm& src) noexcept { EmitAlu(6, dst, src); }
    void xor_(Mem dst, Gpr src) noexcept { EmitAluMemReg(6, dst, src); }
    void xor_(const Rm& dst, uint64_t imm) noexcept { EmitAluImm(6, dst, imm); }
    void cmp(Gpr dst, const Rm& src) noexcept { EmitAlu(7, dst, src); }
    void cmp(Mem dst, Gpr src) noexcept { EmitAluMemReg(7, dst, src); }
    void cmp(const Rm& dst, uint64_t imm) noexcept { EmitAluImm(7, dst, imm); }
    void test(const Rm& dst, Gpr src) noexcept;
    void test(const Rm& dst, uint64_t imm) noexcept;
    void neg(Gpr r) noexcept { EmitUnaryF7(3, r); }
    void not_(Gpr r) noexcept { EmitUnaryF7(2, r); }
    void div(Gpr r) noexcept { EmitUnaryF7(6, r); }
    void idiv(Gpr r) noexcept { EmitUnaryF7(7, r); }
    void cdq() noexcept { db(0x99); }
    void imul(Gpr dst, const Rm& src) noexcept;
    void imul(Gpr dst, const Rm& src, int32_t imm) noexcept;

    // Shifts, rotates, bit ops, BMI1/2.
    void rol(Gpr dst, Reg8 clReg) noexcept { (void)clReg; EmitShiftCl(0, dst); }
    void rol(Gpr dst, uint8_t imm) noexcept { EmitShiftImm(0, dst, imm); }
    void shl(Gpr dst, Reg8 clReg) noexcept { (void)clReg; EmitShiftCl(4, dst); }
    void shl(Gpr dst, uint8_t imm) noexcept { EmitShiftImm(4, dst, imm); }
    void shr(Gpr dst, Reg8 clReg) noexcept { (void)clReg; EmitShiftCl(5, dst); }
    void shr(Gpr dst, uint8_t imm) noexcept { EmitShiftImm(5, dst, imm); }
    void sar(Gpr dst, Reg8 clReg) noexcept { (void)clReg; EmitShiftCl(7, dst); }
    void sar(Gpr dst, uint8_t imm) noexcept { EmitShiftImm(7, dst, imm); }
    void bts(Gpr dst, uint8_t imm) noexcept;
    void bsr(Gpr dst, const Rm& src) noexcept;
    void lzcnt(Gpr dst, const Rm& src) noexcept;
    void andn(Gpr dst, Gpr src1, const Rm& src2) noexcept;
    void shlx(Gpr dst, const Rm& src, Gpr cnt) noexcept;
    void shrx(Gpr dst, const Rm& src, Gpr cnt) noexcept;
    void sarx(Gpr dst, const Rm& src, Gpr cnt) noexcept;
    void rorx(Gpr dst, const Rm& src, uint8_t imm) noexcept;

    // Conditional moves & byte sets.
    void cmovcc(uint8_t cc, Gpr dst, const Rm& src) noexcept;
    void cmovb(Gpr d, const Rm& s) noexcept { cmovcc(kB, d, s); }
    void cmovz(Gpr d, const Rm& s) noexcept { cmovcc(kE, d, s); }
    void cmovnz(Gpr d, const Rm& s) noexcept { cmovcc(kNe, d, s); }
    void cmova(Gpr d, const Rm& s) noexcept { cmovcc(kA, d, s); }
    void cmovp(Gpr d, const Rm& s) noexcept { cmovcc(kP, d, s); }
    void setcc(uint8_t cc, Reg8 dst) noexcept;
    void seto(Reg8 d) noexcept { setcc(kO, d); }
    void setb(Reg8 d) noexcept { setcc(kB, d); }
    void sete(Reg8 d) noexcept { setcc(kE, d); }
    void setne(Reg8 d) noexcept { setcc(kNe, d); }
    void setg(Reg8 d) noexcept { setcc(kG, d); }

    // Legacy SSE2 / SSE3 / SSSE3 / SSE4.1 (128-bit XMM & scalar).
    void movsd(Xmm d, const Rm& s) noexcept { EmitSse(0xF2, 0x10, d.id, s); }
    void movsd(Mem d, Xmm s) noexcept { EmitSse(0xF2, 0x11, s.id, d); }
    void movaps(Xmm d, const Rm& s) noexcept { EmitSse(0x00, 0x28, d.id, s); }
    void movaps(Mem d, Xmm s) noexcept { EmitSse(0x00, 0x29, s.id, d); }
    void movapd(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x28, d.id, s); }
    void movapd(Mem d, Xmm s) noexcept { EmitSse(0x66, 0x29, s.id, d); }
    void movups(Xmm d, const Rm& s) noexcept { EmitSse(0x00, 0x10, d.id, s); }
    void movups(Mem d, Xmm s) noexcept { EmitSse(0x00, 0x11, s.id, d); }
    void movdqa(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x6F, d.id, s); }
    void movdqa(Mem d, Xmm s) noexcept { EmitSse(0x66, 0x7F, s.id, d); }
    void movdqu(Xmm d, const Rm& s) noexcept { EmitSse(0xF3, 0x6F, d.id, s); }
    void movdqu(Mem d, Xmm s) noexcept { EmitSse(0xF3, 0x7F, s.id, d); }
    void movddup(Xmm d, const Rm& s) noexcept { EmitSse(0xF2, 0x12, d.id, s); }
    void movhlps(Xmm d, Xmm s) noexcept { EmitSse(0x00, 0x12, d.id, s); }
    void movhpd(Xmm d, Mem s) noexcept { EmitSse(0x66, 0x16, d.id, s); }
    void movhpd(Mem d, Xmm s) noexcept { EmitSse(0x66, 0x17, s.id, d); }
    void movlpd(Xmm d, Mem s) noexcept { EmitSse(0x66, 0x12, d.id, s); }
    void movlpd(Mem d, Xmm s) noexcept { EmitSse(0x66, 0x13, s.id, d); }
    void movd(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x6E, d.id, s); }
    void movd(Reg32 d, Xmm s) noexcept { EmitSse(0x66, 0x7E, s.id, d); }
    void movd(Mem d, Xmm s) noexcept { EmitSse(0x66, 0x7E, s.id, d); }
    void movq(Xmm d, Reg64 s) noexcept { EmitSse(0x66, 0x6E, d.id, s, /*w=*/true); }
    void movq(Reg64 d, Xmm s) noexcept { EmitSse(0x66, 0x7E, s.id, d, /*w=*/true); }
    void movq(Xmm d, Xmm s) noexcept { EmitSse(0xF3, 0x7E, d.id, s); }
    void movq(Xmm d, Mem s) noexcept { EmitSse(0xF3, 0x7E, d.id, s); }
    void movq(Mem d, Xmm s) noexcept { EmitSse(0x66, 0xD6, s.id, d); }

    void addsd(Xmm d, const Rm& s) noexcept { EmitSse(0xF2, 0x58, d.id, s); }
    void addpd(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x58, d.id, s); }
    void subsd(Xmm d, const Rm& s) noexcept { EmitSse(0xF2, 0x5C, d.id, s); }
    void subpd(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x5C, d.id, s); }
    void mulsd(Xmm d, const Rm& s) noexcept { EmitSse(0xF2, 0x59, d.id, s); }
    void mulpd(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x59, d.id, s); }
    void mulss(Xmm d, const Rm& s) noexcept { EmitSse(0xF3, 0x59, d.id, s); }
    void mulps(Xmm d, const Rm& s) noexcept { EmitSse(0x00, 0x59, d.id, s); }
    void divsd(Xmm d, const Rm& s) noexcept { EmitSse(0xF2, 0x5E, d.id, s); }
    void divpd(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x5E, d.id, s); }
    void minsd(Xmm d, const Rm& s) noexcept { EmitSse(0xF2, 0x5D, d.id, s); }
    void minss(Xmm d, const Rm& s) noexcept { EmitSse(0xF3, 0x5D, d.id, s); }
    void minps(Xmm d, const Rm& s) noexcept { EmitSse(0x00, 0x5D, d.id, s); }
    void maxss(Xmm d, const Rm& s) noexcept { EmitSse(0xF3, 0x5F, d.id, s); }
    void ucomisd(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x2E, d.id, s); }
    void andpd(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x54, d.id, s); }
    void orpd(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x56, d.id, s); }
    void xorpd(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x57, d.id, s); }
    void xorps(Xmm d, const Rm& s) noexcept { EmitSse(0x00, 0x57, d.id, s); }
    void pand(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0xDB, d.id, s); }
    void pxor(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0xEF, d.id, s); }
    void paddq(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0xD4, d.id, s); }
    void pcmpgtd(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x66, d.id, s); }
    void packssdw(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x6B, d.id, s); }
    void packusdw(Xmm d, const Rm& s) noexcept { EmitSse38(0x66, 0x2B, d.id, s); }  // SSE4.1
    void packsswb(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x63, d.id, s); }
    void packuswb(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x67, d.id, s); }
    void pshufb(Xmm d, const Rm& s) noexcept { EmitSse38(0x66, 0x00, d.id, s); }  // SSSE3
    void unpcklpd(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x14, d.id, s); }
    void unpckhpd(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x15, d.id, s); }
    void shufpd(Xmm d, const Rm& s, uint8_t imm) noexcept { EmitSseImm(0x66, 0xC6, d.id, s, imm); }
    void shufps(Xmm d, const Rm& s, uint8_t imm) noexcept { EmitSseImm(0x00, 0xC6, d.id, s, imm); }
    void pshufd(Xmm d, const Rm& s, uint8_t imm) noexcept { EmitSseImm(0x66, 0x70, d.id, s, imm); }
    void pshuflw(Xmm d, const Rm& s, uint8_t imm) noexcept { EmitSseImm(0xF2, 0x70, d.id, s, imm); }
    void cmplesd(Xmm d, const Rm& s) noexcept { EmitSseImm(0xF2, 0xC2, d.id, s, 2); }
    void cmplepd(Xmm d, const Rm& s) noexcept { EmitSseImm(0x66, 0xC2, d.id, s, 2); }
    void cvtpd2ps(Xmm d, const Rm& s) noexcept { EmitSse(0x66, 0x5A, d.id, s); }
    void cvtps2pd(Xmm d, const Rm& s) noexcept { EmitSse(0x00, 0x5A, d.id, s); }
    void cvtsd2ss(Xmm d, const Rm& s) noexcept { EmitSse(0xF2, 0x5A, d.id, s); }
    void cvtss2sd(Xmm d, const Rm& s) noexcept { EmitSse(0xF3, 0x5A, d.id, s); }
    void cvtsi2sd(Xmm d, Reg32 s) noexcept { EmitSse(0xF2, 0x2A, d.id, s); }
    void cvtsi2sd(Xmm d, Reg64 s) noexcept { EmitSse(0xF2, 0x2A, d.id, s, /*w=*/true); }
    void cvtsd2si(Reg32 d, const Rm& s) noexcept { EmitSse(0xF2, 0x2D, d.id, s); }
    void cvttsd2si(Reg32 d, const Rm& s) noexcept { EmitSse(0xF2, 0x2C, d.id, s); }
    void cvttss2si(Reg32 d, const Rm& s) noexcept { EmitSse(0xF3, 0x2C, d.id, s); }
    void cvttps2dq(Xmm d, const Rm& s) noexcept { EmitSse(0xF3, 0x5B, d.id, s); }

    // VEX-encoded AVX / AVX2 / FMA3 (128-bit XMM & scalar).
    void vmovsd(Xmm d, Xmm s1, Xmm s2) noexcept { EmitVex(kPpF2, kMap0F, false, s1.id, 0x10, d.id, s2); }
    void vmovdqu(Xmm d, const Rm& s) noexcept { EmitVex(kPpF3, kMap0F, false, 0, 0x6F, d.id, s); }
    void vmovdqu(Mem d, Xmm s) noexcept { EmitVex(kPpF3, kMap0F, false, 0, 0x7F, s.id, d); }
    void vmovd(Xmm d, const Rm& s) noexcept { EmitVex(kPp66, kMap0F, false, 0, 0x6E, d.id, s); }
    void vmovd(Mem d, Xmm s) noexcept { EmitVex(kPp66, kMap0F, false, 0, 0x7E, s.id, d); }
    void vmovq(Xmm d, Mem s) noexcept { EmitVex(kPpF3, kMap0F, false, 0, 0x7E, d.id, s); }
    void vmovq(Mem d, Xmm s) noexcept { EmitVex(kPp66, kMap0F, false, 0, 0xD6, s.id, d); }
    void vmovddup(Xmm d, const Rm& s) noexcept { EmitVex(kPpF2, kMap0F, false, 0, 0x12, d.id, s); }
    void vmovlpd(Xmm d, Xmm s1, Mem s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0x12, d.id, s2); }
    void vmovhpd(Xmm d, Xmm s1, Mem s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0x16, d.id, s2); }
    void vmovmskpd(Reg32 d, Xmm s) noexcept { EmitVex(kPp66, kMap0F, false, 0, 0x50, d.id, s); }
    void vmovmskps(Reg32 d, Xmm s) noexcept { EmitVex(kPpNone, kMap0F, false, 0, 0x50, d.id, s); }
    void vaddsd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPpF2, kMap0F, false, s1.id, 0x58, d.id, s2); }
    void vaddpd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0x58, d.id, s2); }
    void vsubsd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPpF2, kMap0F, false, s1.id, 0x5C, d.id, s2); }
    void vsubpd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0x5C, d.id, s2); }
    void vmulsd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPpF2, kMap0F, false, s1.id, 0x59, d.id, s2); }
    void vmulpd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0x59, d.id, s2); }
    void vdivsd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPpF2, kMap0F, false, s1.id, 0x5E, d.id, s2); }
    void vdivpd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0x5E, d.id, s2); }
    void vandpd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0x54, d.id, s2); }
    void vorpd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0x56, d.id, s2); }
    void vxorpd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0x57, d.id, s2); }
    void vpand(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0xDB, d.id, s2); }
    void vpor(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0xEB, d.id, s2); }
    void vpxor(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0xEF, d.id, s2); }
    void vpaddq(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0xD4, d.id, s2); }
    void vpcmpeqd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0x76, d.id, s2); }
    void vpcmpeqq(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, false, s1.id, 0x29, d.id, s2); }
    void vpcmpgtq(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, false, s1.id, 0x37, d.id, s2); }
    void vpshufb(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, false, s1.id, 0x00, d.id, s2); }
    void vpackusdw(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, false, s1.id, 0x2B, d.id, s2); }
    void vptest(Xmm d, const Rm& s) noexcept { EmitVex(kPp66, kMap0F38, false, 0, 0x17, d.id, s); }
    void vpsllq(Xmm d, Xmm s, uint8_t imm) noexcept { EmitVexImm(kPp66, kMap0F, false, d.id, 0x73, 6, s, imm); }
    void vpsrlq(Xmm d, Xmm s, uint8_t imm) noexcept { EmitVexImm(kPp66, kMap0F, false, d.id, 0x73, 2, s, imm); }
    void vunpcklpd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0x14, d.id, s2); }
    void vunpckhpd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F, false, s1.id, 0x15, d.id, s2); }
    void vshufpd(Xmm d, Xmm s1, const Rm& s2, uint8_t imm) noexcept {
        EmitVexImm(kPp66, kMap0F, false, s1.id, 0xC6, d.id, s2, imm);
    }
    void vblendvpd(Xmm d, Xmm s1, const Rm& s2, Xmm mask) noexcept {
        EmitVexImm(kPp66, kMap0F3A, false, s1.id, 0x4B, d.id, s2, static_cast<uint8_t>(mask.id << 4));
    }
    void vcmplesd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVexImm(kPpF2, kMap0F, false, s1.id, 0xC2, d.id, s2, 2); }
    void vcmplepd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVexImm(kPp66, kMap0F, false, s1.id, 0xC2, d.id, s2, 2); }
    void vcmpunordpd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVexImm(kPp66, kMap0F, false, s1.id, 0xC2, d.id, s2, 3); }
    void vcmpneqpd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVexImm(kPp66, kMap0F, false, s1.id, 0xC2, d.id, s2, 4); }
    void vcvtpd2ps(Xmm d, const Rm& s) noexcept { EmitVex(kPp66, kMap0F, false, 0, 0x5A, d.id, s); }
    void vcvtps2pd(Xmm d, const Rm& s) noexcept { EmitVex(kPpNone, kMap0F, false, 0, 0x5A, d.id, s); }
    void vcvtsd2ss(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPpF2, kMap0F, false, s1.id, 0x5A, d.id, s2); }
    void vcvtss2sd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPpF3, kMap0F, false, s1.id, 0x5A, d.id, s2); }
    void vfmadd132pd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, true, s1.id, 0x98, d.id, s2); }
    void vfmadd132sd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, true, s1.id, 0x99, d.id, s2); }
    void vfmadd213pd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, true, s1.id, 0xA8, d.id, s2); }
    void vfmadd213sd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, true, s1.id, 0xA9, d.id, s2); }
    void vfmsub132pd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, true, s1.id, 0x9A, d.id, s2); }
    void vfmsub132sd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, true, s1.id, 0x9B, d.id, s2); }
    void vfmsub213pd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, true, s1.id, 0xAA, d.id, s2); }
    void vfmsub213sd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, true, s1.id, 0xAB, d.id, s2); }
    void vfmsub231pd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, true, s1.id, 0xBA, d.id, s2); }
    void vfmsub231sd(Xmm d, Xmm s1, const Rm& s2) noexcept { EmitVex(kPp66, kMap0F38, true, s1.id, 0xBB, d.id, s2); }

private:
    static constexpr uint8_t kPpNone = 0, kPp66 = 1, kPpF3 = 2, kPpF2 = 3;
    static constexpr uint8_t kMap0F = 1, kMap0F38 = 2, kMap0F3A = 3;
    static constexpr uint32_t kUnbound = 0xFFFFFFFFu;
    static constexpr uint32_t kNoPatch = 0xFFFFFFFFu;

    struct LabelEntry {
        uint32_t boundOffset = kUnbound;
        uint32_t firstPatch = kNoPatch;
    };
    struct PatchEntry {
        uint32_t dispOffset = 0;  // offset of rel8/rel32 field
        uint32_t nextOffset = 0;  // offset of next instruction
        uint32_t nextPatch = kNoPatch;
        bool isShort = false;
    };

    uint32_t EnsureLabel(const Label& l) noexcept;
    void EmitRex(bool w, uint8_t reg, const Rm& rm, bool forceRex = false) noexcept;
    void EmitModRm(uint8_t reg, const Rm& rm) noexcept;
    void EmitAlu(uint8_t opIdx, Gpr dst, const Rm& src) noexcept;
    void EmitAluMemReg(uint8_t opIdx, Mem dst, Gpr src) noexcept;
    void EmitAluImm(uint8_t opIdx, const Rm& dst, uint64_t imm) noexcept;
    void EmitUnaryF7(uint8_t digit, Gpr r) noexcept;
    void EmitShiftCl(uint8_t digit, Gpr dst) noexcept;
    void EmitShiftImm(uint8_t digit, Gpr dst, uint8_t imm) noexcept;
    void EmitSse(uint8_t prefix, uint8_t op, uint8_t reg, const Rm& rm, bool w = false) noexcept;
    void EmitSse38(uint8_t prefix, uint8_t op, uint8_t reg, const Rm& rm) noexcept;
    void EmitSseImm(uint8_t prefix, uint8_t op, uint8_t reg, const Rm& rm, uint8_t imm) noexcept;
    void EmitVex(uint8_t pp, uint8_t map, bool w, uint8_t vvvv, uint8_t op, uint8_t reg, const Rm& rm) noexcept;
    void EmitVexImm(uint8_t pp, uint8_t map, bool w, uint8_t vvvv, uint8_t op, uint8_t reg, const Rm& rm,
                    uint8_t imm) noexcept;

    TextWriter tw_;
    std::vector<LabelEntry> labels_;
    std::vector<PatchEntry> patches_;
    uint32_t unboundUses_ = 0;
    bool defaultNear_ = false;
    bool failed_ = false;
};

}  // namespace poyo::backend::x64
