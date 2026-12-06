// IR metadata: register types and storage, op names and operand/result rules, successors.
#include "ir/ir.h"

#include "poyo/state.h"

#include <array>
#include <cstddef>

namespace poyo::ir {

Type RegType(Reg r) {
    const uint32_t n = static_cast<uint32_t>(r);
    if (n < 32) return Type::I32;
    if (n < 40) return Type::I64;
    if (n < 72) return Type::V128;
    return Type::I32;
}

uint32_t RegStateOffset(Reg r) {
    const uint32_t n = static_cast<uint32_t>(r);
    if (n < 32) return static_cast<uint32_t>(offsetof(State, gpr) + 4 * n);
    if (n < 40) return static_cast<uint32_t>(offsetof(State, cr) + 8 * (n - 32));
    if (n < 72) return static_cast<uint32_t>(offsetof(State, fpr) + 16 * (n - 40));
    const uint32_t g0 = static_cast<uint32_t>(Reg::Gqr0);
    if (n >= g0 && n < g0 + 8) return static_cast<uint32_t>(offsetof(State, gqr) + 4 * (n - g0));
    switch (r) {
        case Reg::Lr: return offsetof(State, lr);
        case Reg::Ctr: return offsetof(State, ctr);
        case Reg::XerCa: return offsetof(State, xerCa);
        case Reg::XerSoOv: return offsetof(State, xerSoOv);
        case Reg::XerByteCount: return offsetof(State, xerByteCount);
        case Reg::Fpscr: return offsetof(State, fpscr);
        case Reg::Msr: return offsetof(State, msr);
        default: break;
    }
    return 0;
}

bool BreaksStoreGroup(const Inst& inst) {
    // Helpers and the interpreter may do anything (an MMIO store, a cache flush); code invalidation is fine in itself
    // (it never adds a policy byte) but Icbi / DcbFlush may end the region, as terminators do.
    return (inst.flags & kFlagBarrier) || inst.op == Op::CallHelper || inst.op == Op::Interp || inst.op == Op::Icbi ||
           inst.op == Op::DcbFlush || IsTerminator(inst.op);
}

uint32_t StoreBytes(Op op) {
    switch (op) {
        case Op::Store8: return 1;
        case Op::Store16: case Op::StoreRev16: return 2;
        case Op::Store32: case Op::StoreRev32: return 4;
        case Op::Store64: case Op::StoreRev64: return 8;
        default: return 0;
    }
}

uint32_t LoadBytes(Op op) {
    switch (op) {
        case Op::Load8: return 1;
        case Op::Load16: case Op::Load16S: case Op::LoadRev16: return 2;
        case Op::Load32: case Op::LoadRev32: return 4;
        case Op::Load64: case Op::LoadRev64: return 8;
        default: return 0;
    }
}

uint32_t RegStateSize(Reg r) {
    const uint32_t n = static_cast<uint32_t>(r);
    if (n < 32) return 4;
    if (n < 40) return 8;
    if (n < 72) return 16;
    if (r == Reg::XerCa || r == Reg::XerSoOv || r == Reg::XerByteCount) return 1;
    return 4;
}

const char* RegName(Reg r) {
    static const char* const kGpr[32] = {"r0",  "r1",  "r2",  "r3",  "r4",  "r5",  "r6",  "r7",  "r8",  "r9",  "r10",
                                         "r11", "r12", "r13", "r14", "r15", "r16", "r17", "r18", "r19", "r20", "r21",
                                         "r22", "r23", "r24", "r25", "r26", "r27", "r28", "r29", "r30", "r31"};
    static const char* const kCr[8] = {"cr0", "cr1", "cr2", "cr3", "cr4", "cr5", "cr6", "cr7"};
    static const char* const kFpr[32] = {"f0",  "f1",  "f2",  "f3",  "f4",  "f5",  "f6",  "f7",  "f8",  "f9",  "f10",
                                         "f11", "f12", "f13", "f14", "f15", "f16", "f17", "f18", "f19", "f20", "f21",
                                         "f22", "f23", "f24", "f25", "f26", "f27", "f28", "f29", "f30", "f31"};
    static const char* const kGqr[8] = {"gqr0", "gqr1", "gqr2", "gqr3", "gqr4", "gqr5", "gqr6", "gqr7"};
    const uint32_t n = static_cast<uint32_t>(r);
    if (n < 32) return kGpr[n];
    if (n < 40) return kCr[n - 32];
    if (n < 72) return kFpr[n - 40];
    const uint32_t g0 = static_cast<uint32_t>(Reg::Gqr0);
    if (n >= g0 && n < g0 + 8) return kGqr[n - g0];
    switch (r) {
        case Reg::Lr: return "lr";
        case Reg::Ctr: return "ctr";
        case Reg::XerCa: return "xer.ca";
        case Reg::XerSoOv: return "xer.soov";
        case Reg::XerByteCount: return "xer.bc";
        case Reg::Fpscr: return "fpscr";
        case Reg::Msr: return "msr";
        default: break;
    }
    return "?";
}

namespace {

using K = OperandKind;
using R = ResultRule;

constexpr OpInfo Make(const char* name, R rule, Type result, uint8_t flags, std::initializer_list<K> ops = {}) {
    OpInfo info{name, 0, {K::None, K::None, K::None}, rule, result, flags};
    for (K k : ops) info.operands[info.numOperands++] = k;
    return info;
}
constexpr OpInfo I32Bin(const char* n, uint8_t f = 0) { return Make(n, R::Fixed, Type::I32, f, {K::I32, K::I32}); }
constexpr OpInfo I32Un(const char* n) { return Make(n, R::Fixed, Type::I32, 0, {K::I32}); }
constexpr OpInfo I32Tri(const char* n, uint8_t f = 0) {
    return Make(n, R::Fixed, Type::I32, f, {K::I32, K::I32, K::I32});
}
constexpr OpInfo F2(const char* n) { return Make(n, R::Fixed, Type::F64, kOpFloat, {K::F64, K::F64}); }
constexpr OpInfo F3(const char* n) { return Make(n, R::Fixed, Type::F64, kOpFloat, {K::F64, K::F64, K::F64}); }
constexpr OpInfo F1(const char* n, uint8_t f = kOpFloat) { return Make(n, R::Fixed, Type::F64, f, {K::F64}); }
constexpr OpInfo P2(const char* n, uint8_t f = kOpFloat) {
    return Make(n, R::Fixed, Type::V128, f, {K::V128, K::V128});
}
constexpr OpInfo P3(const char* n) { return Make(n, R::Fixed, Type::V128, kOpFloat, {K::V128, K::V128, K::V128}); }
constexpr OpInfo P1(const char* n, uint8_t f = kOpFloat) { return Make(n, R::Fixed, Type::V128, f, {K::V128}); }
constexpr OpInfo Load(const char* n, Type t) { return Make(n, R::Fixed, t, kOpMemory, {K::I32}); }
constexpr OpInfo Store(const char* n, K v) { return Make(n, R::None, Type::None, kOpSideEffect | kOpMemory, {K::I32, v}); }
constexpr uint8_t kTerm = kOpTerminator | kOpSideEffect;
constexpr uint8_t kLeave = kOpTerminator | kOpSideEffect | kOpLeavesRegion;

constexpr OpInfo Info(Op op) {
    switch (op) {
        case Op::ConstI32: return Make("ConstI32", R::Fixed, Type::I32, 0);
        case Op::ConstI64: return Make("ConstI64", R::Fixed, Type::I64, 0);
        case Op::ConstF64: return Make("ConstF64", R::Fixed, Type::F64, 0);
        case Op::Phi: return Make("Phi", R::Any, Type::None, 0);
        case Op::LoadReg: return Make("LoadReg", R::Reg, Type::None, 0);
        case Op::StoreReg: return Make("StoreReg", R::None, Type::None, kOpSideEffect, {K::Reg});
        case Op::Add: return I32Bin("Add", kOpCommutative);
        case Op::Sub: return I32Bin("Sub");
        case Op::Mul: return I32Bin("Mul", kOpCommutative);
        case Op::MulHS: return I32Bin("MulHS", kOpCommutative);
        case Op::MulHU: return I32Bin("MulHU", kOpCommutative);
        case Op::DivS: return I32Bin("DivS");
        case Op::DivU: return I32Bin("DivU");
        case Op::And: return I32Bin("And", kOpCommutative);
        case Op::Or: return I32Bin("Or", kOpCommutative);
        case Op::Xor: return I32Bin("Xor", kOpCommutative);
        case Op::AndC: return I32Bin("AndC");
        case Op::OrC: return I32Bin("OrC");
        case Op::Nand: return I32Bin("Nand", kOpCommutative);
        case Op::Nor: return I32Bin("Nor", kOpCommutative);
        case Op::Eqv: return I32Bin("Eqv", kOpCommutative);
        case Op::Shl: return I32Bin("Shl");
        case Op::Shr: return I32Bin("Shr");
        case Op::Sar: return I32Bin("Sar");
        case Op::ShlI: return I32Un("ShlI");
        case Op::ShrI: return I32Un("ShrI");
        case Op::SarI: return I32Un("SarI");
        case Op::RotlI: return I32Un("RotlI");
        case Op::Rotl: return I32Bin("Rotl");
        case Op::Ubfx: return I32Un("Ubfx");
        case Op::Bfi: return I32Bin("Bfi");
        case Op::Cntlz: return I32Un("Cntlz");
        case Op::Extsb: return I32Un("Extsb");
        case Op::Extsh: return I32Un("Extsh");
        case Op::Neg: return I32Un("Neg");
        case Op::Not: return I32Un("Not");
        case Op::Adde: return I32Tri("Adde");
        case Op::CarryAdd: return I32Bin("CarryAdd", kOpCommutative);
        case Op::CarryAdde: return I32Tri("CarryAdde");
        case Op::CarrySar: return I32Bin("CarrySar");
        case Op::CarrySarI: return I32Un("CarrySarI");
        case Op::OvAdd: return I32Bin("OvAdd", kOpCommutative);
        case Op::OvAdde: return I32Tri("OvAdde");
        case Op::OvSub: return I32Bin("OvSub");
        case Op::OvMul: return I32Bin("OvMul", kOpCommutative);
        case Op::OvDivS: return I32Bin("OvDivS");
        case Op::OvDivU: return I32Bin("OvDivU");
        case Op::CmpS: return Make("CmpS", R::Fixed, Type::I64, 0, {K::I32, K::I32});
        case Op::CmpU: return Make("CmpU", R::Fixed, Type::I64, 0, {K::I32, K::I32});
        case Op::CrWithSo: return Make("CrWithSo", R::Fixed, Type::I64, 0, {K::I64, K::I32});
        case Op::CrBit: return Make("CrBit", R::Fixed, Type::I32, 0, {K::I64});
        case Op::CrFromNibble: return Make("CrFromNibble", R::Fixed, Type::I64, 0, {K::I32});
        case Op::CrNibble: return Make("CrNibble", R::Fixed, Type::I32, 0, {K::I64});
        case Op::CrSetBit: return Make("CrSetBit", R::Fixed, Type::I64, 0, {K::I64, K::I32});
        case Op::Select: return Make("Select", R::Any, Type::None, 0, {K::I32, K::Same, K::Same});
        case Op::ZExt: return Make("ZExt", R::Fixed, Type::I64, 0, {K::I32});
        case Op::Trunc: return Make("Trunc", R::Fixed, Type::I32, 0, {K::I64});
        case Op::BitsToF64: return Make("BitsToF64", R::Fixed, Type::F64, 0, {K::I64});
        case Op::F64ToBits: return Make("F64ToBits", R::Fixed, Type::I64, 0, {K::F64});
        case Op::Load8: return Load("Load8", Type::I32);
        case Op::Load16: return Load("Load16", Type::I32);
        case Op::Load16S: return Load("Load16S", Type::I32);
        case Op::Load32: return Load("Load32", Type::I32);
        case Op::Load64: return Load("Load64", Type::I64);
        case Op::LoadRev16: return Load("LoadRev16", Type::I32);
        case Op::LoadRev32: return Load("LoadRev32", Type::I32);
        case Op::LoadRev64: return Load("LoadRev64", Type::I64);
        case Op::Store8: return Store("Store8", K::I32);
        case Op::Store16: return Store("Store16", K::I32);
        case Op::Store32: return Store("Store32", K::I32);
        case Op::Store64: return Store("Store64", K::I64);
        case Op::StoreRev16: return Store("StoreRev16", K::I32);
        case Op::StoreRev32: return Store("StoreRev32", K::I32);
        case Op::StoreRev64: return Store("StoreRev64", K::I64);
        case Op::Dcbz: return Make("Dcbz", R::None, Type::None, kOpSideEffect | kOpMemory, {K::I32});
        case Op::Icbi: return Make("Icbi", R::None, Type::None, kOpSideEffect | kOpMemory, {K::I32});
        case Op::DcbFlush: return Make("DcbFlush", R::None, Type::None, kOpSideEffect | kOpMemory, {K::I32});
        case Op::RegionValid: return Make("RegionValid", R::Fixed, Type::I32, 0);
        case Op::StoreGuard: return Make("StoreGuard", R::Fixed, Type::I64, kOpMemory, {K::I32});
        case Op::LoadGuard: return Make("LoadGuard", R::Fixed, Type::I64, kOpMemory, {K::I32});
        case Op::SingleToDouble: return Make("SingleToDouble", R::Fixed, Type::F64, kOpFloat, {K::I32});
        case Op::DoubleToSingle: return Make("DoubleToSingle", R::Fixed, Type::I32, kOpFloat, {K::F64});
        case Op::PsqLoad: return Make("PsqLoad", R::Fixed, Type::V128, kOpMemory | kOpFloat, {K::I32, K::I32});
        case Op::PsqStore:
            return Make("PsqStore", R::None, Type::None, kOpSideEffect | kOpMemory | kOpFloat, {K::I32, K::V128, K::I32});
        case Op::PsqLoadK: return Make("PsqLoadK", R::Fixed, Type::V128, kOpMemory | kOpFloat, {K::I32});
        case Op::PsqStoreK:
            return Make("PsqStoreK", R::None, Type::None, kOpSideEffect | kOpMemory | kOpFloat, {K::I32, K::V128});
        case Op::PsqUnpackF64: return Make("PsqUnpackF64", R::Fixed, Type::V128, kOpFloat, {K::I64});
        case Op::PsqUnpackF32: return Make("PsqUnpackF32", R::Fixed, Type::V128, kOpFloat, {K::I32});
        case Op::PsqPackF64: return Make("PsqPackF64", R::Fixed, Type::I64, kOpFloat, {K::V128});
        case Op::PsqPackF32: return Make("PsqPackF32", R::Fixed, Type::I32, kOpFloat, {K::V128});
        case Op::FAdd: return F2("FAdd");
        case Op::FSub: return F2("FSub");
        case Op::FMul: return F2("FMul");
        case Op::FDiv: return F2("FDiv");
        case Op::FAddS: return F2("FAddS");
        case Op::FSubS: return F2("FSubS");
        case Op::FMulS: return F2("FMulS");
        case Op::FDivS: return F2("FDivS");
        case Op::FMadd: return F3("FMadd");
        case Op::FMsub: return F3("FMsub");
        case Op::FNmadd: return F3("FNmadd");
        case Op::FNmsub: return F3("FNmsub");
        case Op::FMaddS: return F3("FMaddS");
        case Op::FMsubS: return F3("FMsubS");
        case Op::FNmaddS: return F3("FNmaddS");
        case Op::FNmsubS: return F3("FNmsubS");
        case Op::FNeg: return F1("FNeg", 0);
        case Op::FAbs: return F1("FAbs", 0);
        case Op::FNabs: return F1("FNabs", 0);
        case Op::FSel: return F3("FSel");
        case Op::FRsp: return F1("FRsp");
        case Op::FRes: return F1("FRes");
        case Op::FRsqrte: return F1("FRsqrte");
        case Op::FCtiw: return F1("FCtiw");
        case Op::FCtiwz: return F1("FCtiwz");
        case Op::CmpF: return Make("CmpF", R::Fixed, Type::I64, kOpFloat, {K::F64, K::F64});
        case Op::PsAdd: return P2("PsAdd");
        case Op::PsSub: return P2("PsSub");
        case Op::PsMul: return P2("PsMul");
        case Op::PsDiv: return P2("PsDiv");
        case Op::PsMadd: return P3("PsMadd");
        case Op::PsMsub: return P3("PsMsub");
        case Op::PsNmadd: return P3("PsNmadd");
        case Op::PsNmsub: return P3("PsNmsub");
        case Op::PsMadds0: return P3("PsMadds0");
        case Op::PsMadds1: return P3("PsMadds1");
        case Op::PsMuls0: return P2("PsMuls0");
        case Op::PsMuls1: return P2("PsMuls1");
        case Op::PsSum0: return P3("PsSum0");
        case Op::PsSum1: return P3("PsSum1");
        case Op::PsSel: return P3("PsSel");
        case Op::PsRes: return P1("PsRes");
        case Op::PsRsqrte: return P1("PsRsqrte");
        case Op::PsNeg: return P1("PsNeg", 0);
        case Op::PsAbs: return P1("PsAbs", 0);
        case Op::PsNabs: return P1("PsNabs", 0);
        case Op::PsMerge00: return P2("PsMerge00", 0);
        case Op::PsMerge01: return P2("PsMerge01", 0);
        case Op::PsMerge10: return P2("PsMerge10", 0);
        case Op::PsMerge11: return P2("PsMerge11", 0);
        case Op::PsCmp0: return Make("PsCmp0", R::Fixed, Type::I64, kOpFloat, {K::V128, K::V128});
        case Op::PsCmp1: return Make("PsCmp1", R::Fixed, Type::I64, kOpFloat, {K::V128, K::V128});
        case Op::Ps0: return Make("Ps0", R::Fixed, Type::F64, 0, {K::V128});
        case Op::Ps1: return Make("Ps1", R::Fixed, Type::F64, 0, {K::V128});
        case Op::InsertPs0: return Make("InsertPs0", R::Fixed, Type::V128, 0, {K::V128, K::F64});
        case Op::Dup: return Make("Dup", R::Fixed, Type::V128, 0, {K::F64});
        case Op::MakePair: return Make("MakePair", R::Fixed, Type::V128, 0, {K::F64, K::F64});
        case Op::SyncFpEnv: return Make("SyncFpEnv", R::None, Type::None, kOpSideEffect | kOpFloat, {K::I32});
        // CallHelper's operands follow the helper's signature; the verifier checks them against helpers.h.
        case Op::CallHelper: return Make("CallHelper", R::Any, Type::None, kOpSideEffect);
        case Op::Interp: return Make("Interp", R::None, Type::None, kOpSideEffect | kOpBarrier);
        case Op::Jump: return Make("Jump", R::None, Type::None, kTerm);
        case Op::Branch: return Make("Branch", R::None, Type::None, kTerm, {K::I32});
        case Op::Exit: return Make("Exit", R::None, Type::None, kLeave);
        case Op::ExitIndirect: return Make("ExitIndirect", R::None, Type::None, kLeave, {K::I32});
        case Op::Return: return Make("Return", R::None, Type::None, kLeave, {K::I32});
        case Op::Call: return Make("Call", R::None, Type::None, kLeave, {K::Block});
        case Op::CallIndirect: return Make("CallIndirect", R::None, Type::None, kLeave, {K::I32, K::Block});
        case Op::HostExit: return Make("HostExit", R::None, Type::None, kLeave);
        case Op::Count: break;
    }
    return Make("?", R::None, Type::None, 0);
}

constexpr uint32_t kOpCount = static_cast<uint32_t>(Op::Count);

constexpr std::array<OpInfo, kOpCount + 1> BuildTable() {
    std::array<OpInfo, kOpCount + 1> t{};
    for (uint32_t i = 0; i <= kOpCount; ++i) t[i] = Info(static_cast<Op>(i));
    return t;
}

}  // namespace

const std::array<OpInfo, static_cast<uint32_t>(Op::Count) + 1> kOpInfoTable = BuildTable();

}  // namespace poyo::ir
