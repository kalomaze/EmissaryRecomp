// Poyo x86-64 backend: configuration beyond backend::CreateX64Backend() (which uses HostCpuFeatures() and the real
// thunks). Tests use it to force CPU features off (so every baseline path runs on any machine) and to substitute the
// interpreter fallback.
#pragma once

#include "backend/backend.h"
#include "base/cpu_features.h"

#include <memory>

namespace poyo::backend {

struct X64Options {
    CpuFeatures features = HostCpuFeatures();  // instructions the emitter may use (masked by what the host has)
    // Op::Interp's entry point (nullptr: PoyoThunkInterp). Same signature and contract.
    uint32_t (*interpThunk)(State* s, uint32_t pc, uint32_t word) noexcept = nullptr;
    // Code-size accounting (tools): when set, Compile adds the bytes each instruction's inline code takes to
    // (*byteStats)[op] (jumps to the next block included in the terminator's), its cold paths to
    // [kStatColdBase + op], and edge moves to [kStatEdgeMoves]. Not thread-safe; tools only.
    uint64_t (*byteStats)[2 * static_cast<size_t>(ir::Op::Count) + 2] = nullptr;
};
inline constexpr size_t kStatEdgeMoves = static_cast<size_t>(ir::Op::Count);
inline constexpr size_t kStatColdBase = static_cast<size_t>(ir::Op::Count) + 1;
inline constexpr size_t kStatCount = 2 * static_cast<size_t>(ir::Op::Count) + 2;

std::unique_ptr<Backend> CreateX64Backend(const X64Options& options) noexcept;

// Register numbering of the x86-64 backend (TargetRegs ids): integer ids are the x86 GPR numbers (rax 0, rcx 1, rdx 2,
// rbx 3, rsp 4, rbp 5, rsi 6, rdi 7, r8..r15 8..15), vector ids the xmm numbers.
namespace x64 {
inline constexpr uint8_t kRax = 0, kRcx = 1, kRdx = 2, kRbx = 3, kRsp = 4, kRbp = 5, kRsi = 6, kRdi = 7, kR8 = 8,
                         kR9 = 9, kR10 = 10, kR11 = 11, kR12 = 12, kR13 = 13, kR14 = 14, kR15 = 15;
}  // namespace x64

}  // namespace poyo::backend
