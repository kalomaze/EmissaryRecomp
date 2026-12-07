#include "ir/eval.h"

#include "isa/cr.h"

#include <bit>

namespace poyo::ir {

bool IsPureScalar(Op op) {
    switch (op) {
        case Op::ConstI32: case Op::ConstI64: case Op::ConstF64:
        case Op::Add: case Op::Sub: case Op::Mul: case Op::MulHS: case Op::MulHU: case Op::DivS: case Op::DivU:
        case Op::And: case Op::Or: case Op::Xor: case Op::AndC: case Op::OrC: case Op::Nand: case Op::Nor:
        case Op::Eqv: case Op::Shl: case Op::Shr: case Op::Sar: case Op::ShlI: case Op::ShrI: case Op::SarI:
        case Op::RotlI: case Op::Rotl: case Op::Ubfx: case Op::Bfi:
        case Op::Cntlz: case Op::Extsb: case Op::Extsh: case Op::Neg: case Op::Not:
        case Op::Adde: case Op::CarryAdd: case Op::CarryAdde: case Op::CarrySar: case Op::CarrySarI:
        case Op::OvAdd: case Op::OvAdde: case Op::OvSub: case Op::OvMul: case Op::OvDivS: case Op::OvDivU:
        case Op::CmpS: case Op::CmpU: case Op::CrWithSo: case Op::CrBit: case Op::CrFromNibble: case Op::CrNibble:
        case Op::CrSetBit: case Op::Select: case Op::ZExt: case Op::Trunc: case Op::BitsToF64: case Op::F64ToBits:
            return true;
        default: return false;
    }
}

namespace {

// sraw / srawi carry: the source is negative and a one bit was shifted out (Dolphin's Interpreter srawx/srawix).
uint32_t SarCarry(uint32_t a, uint32_t amount) {
    if (amount & 0x20) return (a >> 31) & 1u;
    amount &= 31;
    return (static_cast<int32_t>(a) < 0 && amount > 0 && (a << (32 - amount)) != 0) ? 1u : 0u;
}

uint32_t Sar(uint32_t a, uint32_t amount) {
    if (amount & 0x20) return static_cast<int32_t>(a) < 0 ? 0xFFFFFFFFu : 0u;
    return static_cast<uint32_t>(static_cast<int32_t>(a) >> (amount & 31));
}

bool DivSOverflow(uint32_t a, uint32_t b) { return b == 0 || (a == 0x80000000u && b == 0xFFFFFFFFu); }

}  // namespace

uint64_t EvalPure(Op op, uint64_t a64, uint64_t b64, uint64_t c64, uint64_t imm) {
    const uint32_t a = static_cast<uint32_t>(a64), b = static_cast<uint32_t>(b64), c = static_cast<uint32_t>(c64);
    const int32_t sa = static_cast<int32_t>(a), sb = static_cast<int32_t>(b);
    switch (op) {
        case Op::ConstI32: return static_cast<uint32_t>(imm);
        case Op::ConstI64:
        case Op::ConstF64: return imm;
        case Op::Add: return a + b;
        case Op::Sub: return a - b;
        case Op::Mul: return a * b;
        case Op::MulHS: return static_cast<uint32_t>(static_cast<uint64_t>(int64_t{sa} * int64_t{sb}) >> 32);
        case Op::MulHU: return static_cast<uint32_t>((uint64_t{a} * uint64_t{b}) >> 32);
        // Dolphin's divwx / divwux: on overflow the result is 0, or -1 for a negative dividend (divw).
        case Op::DivS:
            if (DivSOverflow(a, b)) return sa < 0 ? 0xFFFFFFFFu : 0u;
            return static_cast<uint32_t>(sa / sb);
        case Op::DivU: return b == 0 ? 0u : a / b;
        case Op::And: return a & b;
        case Op::Or: return a | b;
        case Op::Xor: return a ^ b;
        case Op::AndC: return a & ~b;
        case Op::OrC: return static_cast<uint32_t>(a | ~b);
        case Op::Nand: return static_cast<uint32_t>(~(a & b));
        case Op::Nor: return static_cast<uint32_t>(~(a | b));
        case Op::Eqv: return static_cast<uint32_t>(~(a ^ b));
        case Op::Shl: return (b & 0x20) ? 0u : a << (b & 31);
        case Op::Shr: return (b & 0x20) ? 0u : a >> (b & 31);
        case Op::Sar: return Sar(a, b);
        case Op::ShlI: return a << (imm & 31);
        case Op::ShrI: return a >> (imm & 31);
        case Op::SarI: return static_cast<uint32_t>(sa >> (imm & 31));
        case Op::RotlI: return std::rotl(a, static_cast<int>(imm & 31));
        case Op::Rotl: return std::rotl(a, static_cast<int>(b & 31));
        case Op::Ubfx: {
            const uint32_t lsb = static_cast<uint32_t>(imm & 31u);
            const uint32_t width = static_cast<uint32_t>((imm >> 8) & 31u);
            return (a >> lsb) & ((1u << width) - 1u);
        }
        case Op::Bfi: {
            const uint32_t lsb = static_cast<uint32_t>(imm & 31u);
            const uint32_t width = static_cast<uint32_t>((imm >> 8) & 31u);
            const uint32_t mask = ((1u << width) - 1u) << lsb;
            return (a & ~mask) | ((b << lsb) & mask);
        }
        case Op::Cntlz: return static_cast<uint32_t>(std::countl_zero(a));
        case Op::Extsb: return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(a)));
        case Op::Extsh: return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(a)));
        case Op::Neg: return 0u - a;
        case Op::Not: return static_cast<uint32_t>(~a);
        case Op::Adde: return a + b + c;
        case Op::CarryAdd: return (a + b) < a ? 1u : 0u;
        case Op::CarryAdde: return ((uint64_t{a} + b + c) >> 32) & 1u;
        case Op::CarrySar: return SarCarry(a, b);
        case Op::CarrySarI: return SarCarry(a, static_cast<uint32_t>(imm & 31));
        case Op::OvAdd: {
            const int64_t r = int64_t{sa} + sb;
            return (r < INT32_MIN || r > INT32_MAX) ? 1u : 0u;
        }
        case Op::OvAdde: {
            const int64_t r = int64_t{sa} + sb + int64_t{c};
            return (r < INT32_MIN || r > INT32_MAX) ? 1u : 0u;
        }
        case Op::OvSub: {
            const int64_t r = int64_t{sa} - sb;
            return (r < INT32_MIN || r > INT32_MAX) ? 1u : 0u;
        }
        case Op::OvMul: {
            const int64_t r = int64_t{sa} * sb;
            return (r < INT32_MIN || r > INT32_MAX) ? 1u : 0u;
        }
        case Op::OvDivS: return DivSOverflow(a, b) ? 1u : 0u;
        case Op::OvDivU: return b == 0 ? 1u : 0u;
        case Op::CmpS: return static_cast<uint64_t>(int64_t{sa} - int64_t{sb});
        case Op::CmpU: return uint64_t{a} - uint64_t{b};
        case Op::CrWithSo: return b ? static_cast<uint64_t>(isa::CrvFromNibble(isa::CrvNibble(static_cast<int64_t>(a64)) | 1u)) : a64;
        case Op::CrBit: return isa::CrvBit(static_cast<int64_t>(a64), static_cast<uint32_t>(imm & 3)) ? 1u : 0u;
        case Op::CrFromNibble: return static_cast<uint64_t>(isa::CrvFromNibble(a));
        case Op::CrNibble: return isa::CrvNibble(static_cast<int64_t>(a64));
        case Op::CrSetBit:
            return static_cast<uint64_t>(isa::CrvWithBit(static_cast<int64_t>(a64), static_cast<uint32_t>(imm & 3), b != 0));
        case Op::Select: return a ? b64 : c64;
        case Op::ZExt: return a;
        case Op::Trunc: return a;
        case Op::BitsToF64:
        case Op::F64ToBits: return a64;
        default: return 0;
    }
}

}  // namespace poyo::ir
