#include "backend/common/thunks.h"

#include "interp/interp.h"
#include "ir/helpers.h"
#include "isa/fpenv.h"
#include "mem/bus.h"
#include "runtime/jit_abi.h"

namespace poyo::backend {
namespace {

const Bus& BusOf(const State* s) noexcept { return *reinterpret_cast<const Bus*>(s->scratch[abi::kSlotBus]); }

double TFAdd(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FAdd(a, b); }
double TFSub(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FSub(a, b); }
double TFMul(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FMul(a, b); }
double TFDiv(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FDiv(a, b); }
double TFAddS(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FAddS(a, b); }
double TFSubS(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FSubS(a, b); }
double TFMulS(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FMulS(a, b); }
double TFDivS(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FDivS(a, b); }
double TFMadd(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FMadd(a, b, c); }
double TFMsub(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FMsub(a, b, c); }
double TFNmadd(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FNmadd(a, b, c); }
double TFNmsub(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FNmsub(a, b, c); }
double TFMaddS(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FMaddS(a, b, c); }
double TFMsubS(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FMsubS(a, b, c); }
double TFNmaddS(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FNmaddS(a, b, c); }
double TFNmsubS(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FNmsubS(a, b, c); }
double TFRsp(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FRsp(a); }
double TFRes(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FRes(a); }
double TFRsqrte(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FRsqrte(a); }
double TFCtiw(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FCtiw(a); }
double TFCtiwz(double a, double b, double c) noexcept { (void)a; (void)b; (void)c; return isa::FCtiwz(a); }
void TPsAdd(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsAdd(*a, *b); }
void TPsSub(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsSub(*a, *b); }
void TPsMul(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsMul(*a, *b); }
void TPsDiv(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsDiv(*a, *b); }
void TPsMadd(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsMadd(*a, *b, *c); }
void TPsMsub(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsMsub(*a, *b, *c); }
void TPsNmadd(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsNmadd(*a, *b, *c); }
void TPsNmsub(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsNmsub(*a, *b, *c); }
void TPsMadds0(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsMadds0(*a, *b, *c); }
void TPsMadds1(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsMadds1(*a, *b, *c); }
void TPsMuls0(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsMuls0(*a, *b); }
void TPsMuls1(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsMuls1(*a, *b); }
void TPsSum0(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsSum0(*a, *b, *c); }
void TPsSum1(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsSum1(*a, *b, *c); }
void TPsRes(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsRes(*a); }
void TPsRsqrte(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept { (void)a; (void)b; (void)c; *out = isa::PsRsqrte(*a); }

}  // namespace

F64Thunk F64ThunkFor(ir::Op op) noexcept {
    switch (op) {
        case ir::Op::FAdd: return &TFAdd;
        case ir::Op::FSub: return &TFSub;
        case ir::Op::FMul: return &TFMul;
        case ir::Op::FDiv: return &TFDiv;
        case ir::Op::FAddS: return &TFAddS;
        case ir::Op::FSubS: return &TFSubS;
        case ir::Op::FMulS: return &TFMulS;
        case ir::Op::FDivS: return &TFDivS;
        case ir::Op::FMadd: return &TFMadd;
        case ir::Op::FMsub: return &TFMsub;
        case ir::Op::FNmadd: return &TFNmadd;
        case ir::Op::FNmsub: return &TFNmsub;
        case ir::Op::FMaddS: return &TFMaddS;
        case ir::Op::FMsubS: return &TFMsubS;
        case ir::Op::FNmaddS: return &TFNmaddS;
        case ir::Op::FNmsubS: return &TFNmsubS;
        case ir::Op::FRsp: return &TFRsp;
        case ir::Op::FRes: return &TFRes;
        case ir::Op::FRsqrte: return &TFRsqrte;
        case ir::Op::FCtiw: return &TFCtiw;
        case ir::Op::FCtiwz: return &TFCtiwz;
        default: return nullptr;
    }
}

PairThunk PairThunkFor(ir::Op op) noexcept {
    switch (op) {
        case ir::Op::PsAdd: return &TPsAdd;
        case ir::Op::PsSub: return &TPsSub;
        case ir::Op::PsMul: return &TPsMul;
        case ir::Op::PsDiv: return &TPsDiv;
        case ir::Op::PsMadd: return &TPsMadd;
        case ir::Op::PsMsub: return &TPsMsub;
        case ir::Op::PsNmadd: return &TPsNmadd;
        case ir::Op::PsNmsub: return &TPsNmsub;
        case ir::Op::PsMadds0: return &TPsMadds0;
        case ir::Op::PsMadds1: return &TPsMadds1;
        case ir::Op::PsMuls0: return &TPsMuls0;
        case ir::Op::PsMuls1: return &TPsMuls1;
        case ir::Op::PsSum0: return &TPsSum0;
        case ir::Op::PsSum1: return &TPsSum1;
        case ir::Op::PsRes: return &TPsRes;
        case ir::Op::PsRsqrte: return &TPsRsqrte;
        default: return nullptr;
    }
}

}  // namespace poyo::backend

using poyo::Bus;
using poyo::State;
using poyo::backend::BusOf;

extern "C" {

double PoyoThunkSingleToDouble(uint32_t bits) noexcept { return poyo::isa::ConvertToDouble(bits); }
uint32_t PoyoThunkDoubleToSingle(double value) noexcept { return poyo::isa::ConvertToSingle(value); }

// GQR halves: the store half is bits 0-2 (type) and 8-13 (scale). Known (K) forms carry (W) | (type << 1) | (scale << 4).
void PoyoThunkPsqStore(State* s, const poyo::isa::Pair* value, uint32_t addr, uint32_t gqr, uint32_t imm,
                       uint32_t known) noexcept {
    const bool w = (imm & 1u) != 0;
    const uint32_t type = known ? (imm >> 1) & 7u : gqr & 7u;
    const uint32_t scale = known ? (imm >> 4) & 63u : (gqr >> 8) & 63u;
    uint8_t bytes[8];
    const uint32_t size = poyo::isa::PsqStoreValue(bytes, *value, type, scale, w);
    if (size) poyo::BusWriteBytes(BusOf(s), addr, bytes, size);
}

uint64_t PoyoThunkPsqPackF64(const poyo::isa::Pair* value) noexcept {
    uint8_t bytes[8] = {};
    poyo::isa::PsqStoreValue(bytes, *value, 0, 0, false);
    uint64_t r = 0;
    for (uint32_t i = 0; i < 8; ++i) r = (r << 8) | bytes[i];
    return r;
}

uint32_t PoyoThunkPsqPackF32(const poyo::isa::Pair* value) noexcept {
    uint8_t bytes[4] = {};
    poyo::isa::PsqStoreValue(bytes, *value, 0, 0, true);
    uint32_t r = 0;
    for (uint32_t i = 0; i < 4; ++i) r = (r << 8) | bytes[i];
    return r;
}

void PoyoThunkStore(State* s, uint32_t addr, uint64_t value, uint32_t size) noexcept {
    if (size == 0 || size > 8) return;
    uint8_t bytes[8];
    for (uint32_t i = 0; i < size; ++i) bytes[i] = static_cast<uint8_t>(value >> (8 * (size - 1 - i)));
    poyo::BusWriteBytes(BusOf(s), addr, bytes, size);
}

void PoyoThunkDcbz(State* s, uint32_t addr) noexcept {
    static constexpr uint8_t kZero[32] = {};
    poyo::BusWriteBytes(BusOf(s), addr & ~31u, kZero, 32);
}

void PoyoThunkInvalidate(State* s, uint32_t addr) noexcept {
    const Bus& bus = BusOf(s);
    if (bus.invalidate) bus.invalidate(bus.user, addr & ~31u, 32);
}

uint32_t PoyoThunkInterp(State* s, uint32_t pc, uint32_t word) noexcept {
    return static_cast<uint32_t>(poyo::interp::Execute(*s, BusOf(s), pc, word));
}

uint64_t PoyoThunkHelper(State* s, uint64_t inst, uint64_t a, uint64_t b, uint64_t c) noexcept {
    const auto id = static_cast<poyo::ir::HelperId>(inst & 0xFFFF);
    const poyo::ir::HelperInfo& h = poyo::ir::GetHelperInfo(id);
    return h.fn ? h.fn(*s, BusOf(s), static_cast<uint32_t>(inst >> 32), a, b, c) : 0;
}

void PoyoThunkSyncFpEnv(uint32_t fpscr) noexcept { poyo::isa::ApplyFpscr(fpscr); }

}  // extern "C"
