// Poyo: run-time host CPU feature detection. The engine is one binary per architecture (x86-64 baseline: SSE2);
// emitters pick newer instructions only when these flags say the CPU (and, for AVX state, the OS) supports them.
// Every flag can be forced off so the baseline paths are testable on any machine:
//   - POYO_CPU_DISABLE environment variable: a comma-separated list of feature names (as FeatureName prints them,
//     e.g. "movbe,lzcnt") or "all";
//   - or pass a masked copy of HostCpuFeatures() to whoever takes a CpuFeatures (backend options).
// AArch64: nothing is reported (the struct stays all false) for now.
#pragma once

#include <cstdint>

namespace poyo {

struct CpuFeatures {
    bool sse3 = false;
    bool ssse3 = false;
    bool sse41 = false;
    bool sse42 = false;
    bool popcnt = false;
    bool lzcnt = false;  // ABM
    bool bmi1 = false;
    bool bmi2 = false;
    bool movbe = false;
    bool avx = false;   // CPUID AVX and the OS saves YMM state (OSXSAVE + XCR0[2:1])
    bool avx2 = false;  // implies avx
    bool fma3 = false;  // implies avx
};

enum class CpuFeature : uint8_t { Sse3, Ssse3, Sse41, Sse42, Popcnt, Lzcnt, Bmi1, Bmi2, Movbe, Avx, Avx2, Fma3, Count };

const char* FeatureName(CpuFeature f) noexcept;
bool HasFeature(const CpuFeatures& c, CpuFeature f) noexcept;
void SetFeature(CpuFeatures& c, CpuFeature f, bool on) noexcept;

// What CPUID (and XGETBV) report, ignoring POYO_CPU_DISABLE.
CpuFeatures DetectCpuFeatures() noexcept;
// DetectCpuFeatures() minus what POYO_CPU_DISABLE names (computed once, thread-safe).
const CpuFeatures& HostCpuFeatures() noexcept;
// Applies a POYO_CPU_DISABLE-style list to `c` (dependent features follow: no AVX means no AVX2 / FMA3).
CpuFeatures MaskCpuFeatures(CpuFeatures c, const char* disableList) noexcept;

}  // namespace poyo
