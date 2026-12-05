// Poyo: the host floating-point environment for the guest FPSCR (fpenv.h).
//
// x86-64: Dolphin's own mapping (Common::FPU::SetSIMDMode in x64FPURoundMode.cpp and Jit64's s_fpscr_to_mxcsr in
// Jit_SystemRegisters.cpp): MXCSR = every exception masked (0x1F80) | RC from FPSCR[RN] | FTZ (bit 15) if FPSCR[NI].
// Dolphin sets no DAZ: denormal inputs are used as they are, only results are flushed. The sticky flags (bits 0-5)
// are kept from `current`; nothing reads them.
//
// AArch64: FPCR.RMode (bits 22-23) from FPSCR[RN]; FPCR.FZ is *never* set in the hardware. The FZ bit of the value
// these functions exchange is virtual: it is kept in a thread-local that isa/fp.cpp reads to apply x86's
// flush-to-zero in software (fp_internal.h says why AArch64's FZ cannot stand in for it: it flushes denormal inputs
// and decides tininess before rounding). AH and FIZ (FEAT_AFP) stay clear. Compiled AArch64 code must follow the
// same rule: FP results under NI need the same software flush (or a call into isa/fp.h).
#include "isa/fpenv.h"

#include "base/base.h"
#include "isa/fp_internal.h"

#if POYO_HOST_X64
#include <xmmintrin.h>
#endif

namespace poyo::isa {

#if !POYO_HOST_X64

namespace fpi {
thread_local bool t_virtualFtz = false;
}

namespace {
constexpr uint32_t kFz = 1u << 24, kAh = 1u << 1, kFiz = 1u << 0, kRMode = 3u << 22;
uint64_t ReadFpcr() noexcept {
    uint64_t v;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(v));
    return v;
}
}  // namespace

uint32_t GetHostFpControl() noexcept {
    return (static_cast<uint32_t>(ReadFpcr()) & ~kFz) | (fpi::t_virtualFtz ? kFz : 0u);
}

void SetHostFpControl(uint32_t value) noexcept {
    fpi::t_virtualFtz = (value & kFz) != 0;
    const uint64_t old = ReadFpcr();
    // Only the low 32 bits are defined; keep the upper half as it is.
    const uint64_t want = (old & ~uint64_t{0xFFFFFFFFu}) | (value & ~(kFz | kAh | kFiz));
    if (want != old) __asm__ __volatile__("msr fpcr, %0" : : "r"(want));
}

uint32_t HostFpControlFor(uint32_t fpscr, uint32_t current) noexcept {
    // FPSCR[RN] 0 nearest, 1 zero, 2 +inf, 3 -inf -> FPCR.RMode 00 RN, 11 RZ, 01 RP, 10 RM.
    static constexpr uint32_t kRm[4] = {0u << 22, 3u << 22, 1u << 22, 2u << 22};
    return (current & ~(kRMode | kFz | kAh | kFiz)) | kRm[fpscr & 3u] | ((fpscr & 4u) ? kFz : 0u);
}

void ApplyFpscr(uint32_t fpscr) noexcept {
    const uint32_t cur = GetHostFpControl();
    const uint32_t want = HostFpControlFor(fpscr, cur);
    if (want != cur) SetHostFpControl(want);
}

#endif

}  // namespace poyo::isa
