// Poyo: the host floating-point environment mirrors the guest FPSCR, as Dolphin does: FPSCR[RN] -> the host rounding
// mode, FPSCR[NI] -> flush-to-zero of results. Everything in isa/fp.h assumes it.
//   x86-64:  MXCSR = 0x1F80 (exceptions masked) | RC | FTZ, exactly Dolphin's (x64FPURoundMode.cpp SetSIMDMode,
//            Jit64's s_fpscr_to_mxcsr). No DAZ: Dolphin never sets it, so denormal inputs are used as they are.
//   AArch64: FPCR.RMode from RN; the FZ bit of these values is virtual (a thread-local read by isa/fp.cpp, which
//            applies x86's FTZ in software): the hardware FZ stays clear because AArch64's FZ also flushes inputs
//            and decides tininess before rounding, unlike x86. AH/FIZ (FEAT_AFP) stay clear. Compiled AArch64 code
//            that does FP arithmetic itself must apply the same software flush under NI (fp_internal.h).
#pragma once

#include "base/base.h"

#include <cstdint>
#if POYO_HOST_X64
#include <xmmintrin.h>
#endif

namespace poyo::isa {

// Architectural FPSCR bit masks shared by the interpreter and frontend.
namespace fpscr {
inline constexpr uint32_t kFx = 1u << 31, kFex = 1u << 30, kVx = 1u << 29, kOx = 1u << 28, kUx = 1u << 27,
                          kZx = 1u << 26, kXx = 1u << 25, kVxsnan = 1u << 24, kVxisi = 1u << 23, kVxidi = 1u << 22,
                          kVxzdz = 1u << 21, kVximz = 1u << 20, kVxvc = 1u << 19, kFr = 1u << 18, kFi = 1u << 17,
                          kVxsoft = 1u << 10, kVxsqrt = 1u << 9, kVxcvi = 1u << 8, kVe = 1u << 7, kOe = 1u << 6,
                          kUe = 1u << 5, kZe = 1u << 4, kXe = 1u << 3, kNi = 1u << 2, kRnMask = 3u;
inline constexpr uint32_t kAnyVx = kVxsnan | kVxisi | kVxidi | kVxzdz | kVximz | kVxvc | kVxsoft | kVxsqrt | kVxcvi;
inline constexpr uint32_t kAnyE = kVe | kOe | kUe | kZe | kXe;
inline constexpr uint32_t kFprfMask = 0x1F000u;
inline constexpr uint32_t kZeroMask = ~(1u << 11);  // bit 20 (reserved) is always 0
}  // namespace fpscr

#if POYO_HOST_X64

inline uint32_t GetHostFpControl() noexcept { return _mm_getcsr(); }
inline void SetHostFpControl(uint32_t value) noexcept { _mm_setcsr(value); }
inline uint32_t HostFpControlFor(uint32_t fpscr, uint32_t current) noexcept {
    // FPSCR[RN] 0 nearest, 1 zero, 2 +inf, 3 -inf -> MXCSR.RC 00 nearest, 11 zero, 10 up, 01 down.
    static constexpr uint32_t kRc[4] = {0u << 13, 3u << 13, 2u << 13, 1u << 13};
    return (current & 0x3Fu) | 0x1F80u | kRc[fpscr & 3u] | ((fpscr & 4u) ? 0x8000u : 0u);
}
inline void ApplyFpscr(uint32_t fpscr) noexcept {
    const uint32_t cur = GetHostFpControl();
    const uint32_t want = HostFpControlFor(fpscr, cur);
    if (want != cur) SetHostFpControl(want);
}

#else

uint32_t GetHostFpControl() noexcept;            // MXCSR / FPCR (low 32 bits)
void SetHostFpControl(uint32_t value) noexcept;  // raw
uint32_t HostFpControlFor(uint32_t fpscr, uint32_t current) noexcept;  // `current` with RN and NI from fpscr
void ApplyFpscr(uint32_t fpscr) noexcept;        // SetHostFpControl(HostFpControlFor(fpscr, GetHostFpControl()))

#endif

// Applies a guest FPSCR for a scope and restores the host's own environment after.
class FpEnvScope {
public:
    explicit FpEnvScope(uint32_t fpscr) noexcept : saved_(GetHostFpControl()) {
        const uint32_t want = HostFpControlFor(fpscr, saved_);
        if (want != saved_) SetHostFpControl(want);
    }
    ~FpEnvScope() {
        if (GetHostFpControl() != saved_) SetHostFpControl(saved_);
    }
    FpEnvScope(const FpEnvScope&) = delete;
    FpEnvScope& operator=(const FpEnvScope&) = delete;

private:
    uint32_t saved_;
};

}  // namespace poyo::isa
