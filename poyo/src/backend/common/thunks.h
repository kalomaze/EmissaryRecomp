// Poyo: C-ABI entry points that compiled code calls for IR operations a backend implements as a call or cold fallback
// (FP arithmetic cold paths / estimates, quantized stores, store slow paths, cache ops, interpreter fallback, helpers).
// One signature per kind, identical on every host, so a backend's call glue is a handful of patterns:
//
//   F64 ops (FAdd ... FCtiwz, FRsp, FRes, FRsqrte):
//       double fn(double a, double b, double c)          a, b, c in the first three FP argument registers
//                                                        (SysV xmm0-2, Win64 xmm0-2, AAPCS64 d0-d2); unused ones
//                                                        are ignored. Operand order is the IR's (a, b, c).
//   V128 ops (Ps*):
//       void fn(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c)
//                                                        pointers into State::scratch's thunk area (jit_abi.h
//                                                        kSlotThunkArgs: a at +0, b at +16, c at +32, out at +48),
//                                                        unused ones may be anything.
//   everything else: the extern "C" functions below.
// Every thunk is noexcept and touches nothing but its arguments, State, guest memory through the State's Bus
// (jit_abi.h kSlotBus) and the host FP environment where documented. They follow the host C ABI's caller-saved
// rules: the backend saves what it needs (ir::Allocation::liveAcross).
#pragma once

#include "ir/ir.h"
#include "isa/fp.h"
#include "poyo/state.h"

#include <cstdint>

namespace poyo::backend {

using F64Thunk = double (*)(double a, double b, double c) noexcept;
using PairThunk = void (*)(isa::Pair* out, const isa::Pair* a, const isa::Pair* b, const isa::Pair* c) noexcept;

F64Thunk F64ThunkFor(ir::Op op) noexcept;    // nullptr unless op has an F64 thunk
PairThunk PairThunkFor(ir::Op op) noexcept;  // nullptr unless op has a V128 Ps* thunk

}  // namespace poyo::backend

extern "C" {
double PoyoThunkSingleToDouble(uint32_t bits) noexcept;   // Op::SingleToDouble
uint32_t PoyoThunkDoubleToSingle(double value) noexcept;  // Op::DoubleToSingle
// Op::PsqStore / Op::PsqStoreK (known != 0: type/scale from imm). Goes through the Bus (policy, dirty marks).
void PoyoThunkPsqStore(poyo::State* s, const poyo::isa::Pair* value, uint32_t addr, uint32_t gqr, uint32_t imm,
                       uint32_t known) noexcept;
// Lowered float PsqStoreK cold-path conversions (Op::PsqPackF*).
uint64_t PoyoThunkPsqPackF64(const poyo::isa::Pair* value) noexcept;
uint32_t PoyoThunkPsqPackF32(const poyo::isa::Pair* value) noexcept;
// Any store, exactly as bus.h BusWriteBytes (policy of both ends' pages, slow path, dirty marks of every 64-byte block):
// the general case behind a backend's inline fast path for stores within one 64-byte block of a policy-0 page.
void PoyoThunkStore(poyo::State* s, uint32_t addr, uint64_t value, uint32_t size) noexcept;
void PoyoThunkDcbz(poyo::State* s, uint32_t addr) noexcept;        // Op::Dcbz
void PoyoThunkInvalidate(poyo::State* s, uint32_t addr) noexcept;  // Op::Icbi / Op::DcbFlush
// Op::Interp: runs one instruction in the reference interpreter; returns its ir::ExitReason (0 = continue).
uint32_t PoyoThunkInterp(poyo::State* s, uint32_t pc, uint32_t word) noexcept;
// Op::CallHelper: `inst` = the CallHelper's imm (HelperId | helper imm << 32).
uint64_t PoyoThunkHelper(poyo::State* s, uint64_t inst, uint64_t a, uint64_t b, uint64_t c) noexcept;
void PoyoThunkSyncFpEnv(uint32_t fpscr) noexcept;  // Op::SyncFpEnv
}
