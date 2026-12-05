#pragma once
// Native nw4r g3d draw path (hle/g3d_native.cpp): verification recorder and rollback draw suppression.
//
// G3D_NATIVE=2 checks every native DrawResMdlDirectly call against the translated one in the same frame:
// the native path runs first with the recorder suppressing GX FIFO writes, then the translated function
// runs for real while recorded. The recorded FIFO byte streams and guest G3DState must be identical.
#include <cstdint>

namespace g3dn {

enum RecTag : uint8_t {
    kRecFifo = 1, // raw hardware GX FIFO bytes
};

#ifndef MKW_TLS_CONSTINIT
#if defined(__clang__)
#define MKW_TLS_CONSTINIT [[clang::require_constant_initialization]]
#elif defined(__GNUC__) && __GNUC__ >= 10
#define MKW_TLS_CONSTINIT __constinit
#else
#define MKW_TLS_CONSTINIT
#endif
#endif

// Rollback's light advances (brawl_rollback.cpp): while set, a native DrawResMdlDirectly call leaves the
// guest memory a draw would (Z sorts, std::sort's pivot generator, G3DState's PosNrm array) without
// emitting GX commands.
void SetDrawSuppressed(bool suppressed);

MKW_TLS_CONSTINIT extern thread_local bool g_recOn;       // recording
MKW_TLS_CONSTINIT extern thread_local bool g_recSuppress; // ... and outermost FIFO writes return without effect
MKW_TLS_CONSTINIT extern thread_local int g_recDepth;
void RecEvent(uint8_t tag, const void* payload, uint32_t bytes);

struct HleRec {
    bool counted = false;
    bool skip = false;
    HleRec(uint8_t tag, const void* payload, uint32_t bytes) {
        if (__builtin_expect(g_recOn, 0)) {
            counted = true;
            if (g_recDepth++ == 0) {
                RecEvent(tag, payload, bytes);
                skip = g_recSuppress;
            }
        }
    }
    ~HleRec() {
        if (counted) --g_recDepth;
    }
    HleRec(const HleRec&) = delete;
    HleRec& operator=(const HleRec&) = delete;
};

} // namespace g3dn
