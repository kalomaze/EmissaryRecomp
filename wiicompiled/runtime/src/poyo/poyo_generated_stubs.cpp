// MKW_POYO: what the runtime links from the translation, without one (poyo_bridge.h).
//
// The translator's tables (the guest code guards, the inlined-leaf list, the code variants, the float ABI table) are
// empty: Poyo compiles what guest memory holds, so nothing is guarded, varied or specialized at build time.
//
// The translated functions the runtime calls by name (a native's fallback to the original code, func_X_body; the
// guest functions some natives call directly) run the guest code at that address on Poyo. A name with a native
// registered at its address still runs the guest code: the hook lets that one call through (CallGuestOriginal).
#include "abi_bridge.h"
#include "guest_code_patch.h"
#include "guest_float_abi.h"
#include "poyo_bridge.h"

extern "C" {
extern const uint32_t g_mkwGuardedFunctionCount = 0;
extern const uint32_t g_mkwGuardedFunctionStarts[1] = {0};
__attribute__((visibility("hidden"))) uint8_t g_mkwGuestCodePatched[1] = {0};
extern const uint32_t g_mkwInlinedLeafCount = 0;
extern const uint32_t g_mkwInlinedLeaves[1] = {0};
extern const uint32_t g_mkwCodeVariantCount = 0;
extern const MkwCodeVariant g_mkwCodeVariants[1] = {};
extern const uint32_t g_mkwCodeVariantGuards[1] = {0};
extern const uint32_t g_mkwCodeVariantWords[1] = {0};
extern const uint32_t g_mkwCodeVariantRegionCount = 0;
extern const uint32_t g_mkwCodeVariantRegions[1] = {0};
extern const uint32_t g_mkwGuestFloatAbiCount = 0;
extern const MkwGuestFloatAbi g_mkwGuestFloatAbi[1] = {};
}

#define MKW_POYO_GUEST_FUNCTION(symbol, address) \
    extern "C" void symbol(CpuContext* ctx) { PoyoBridge::CallGuestOriginal(address, ctx ? ctx : &GetPersistentCpuContext()); }

#define MKW_POYO_NATIVE_WRAPPER(symbol, address, nativeFn) \
    extern "C" void nativeFn(CpuContext* ctx); \
    extern "C" void symbol(CpuContext* ctx) { \
        CpuContext* const c = ctx ? ctx : &GetPersistentCpuContext(); \
        if (PoyoBridge::NativeBodyEnabled(address) && PoyoBridge::NativeCodeIntact(address)) { \
            nativeFn(c); \
            return; \
        } \
        PoyoBridge::CallGuestOriginal(address, c); \
    }

MKW_POYO_GUEST_FUNCTION(func_800018A8_body, 0x800018A8u)
MKW_POYO_GUEST_FUNCTION(func_80001E88, 0x80001E88u)
MKW_POYO_GUEST_FUNCTION(func_80004338_body, 0x80004338u)
MKW_POYO_GUEST_FUNCTION(func_80004388_body, 0x80004388u)
MKW_POYO_GUEST_FUNCTION(func_8002DC74, 0x8002DC74u)
MKW_POYO_GUEST_FUNCTION(func_8002DC74_body, 0x8002DC74u)
MKW_POYO_GUEST_FUNCTION(func_8002E578_body, 0x8002E578u)
MKW_POYO_GUEST_FUNCTION(func_8003E6DC_body, 0x8003E6DCu)
MKW_POYO_NATIVE_WRAPPER(func_8015D8BC, 0x8015D8BCu, G3dCalc_LCStoreBlocks)
MKW_POYO_GUEST_FUNCTION(func_8015D8BC_body, 0x8015D8BCu)
extern "C" bool G3dCalc_PoyoToMtx33(uint32_t dst, uint32_t src, uint32_t gqr0);
extern "C" void func_80162798(CpuContext* ctx) {
    CpuContext* const c = ctx ? ctx : &GetPersistentCpuContext();
    if (PoyoBridge::NativeBodyEnabled(0x80162798u) && PoyoBridge::NativeCodeIntact(0x80162798u) &&
        G3dCalc_PoyoToMtx33(c->gpr[3], c->gpr[4], c->gqr[0]))
        return;
    PoyoBridge::CallGuestOriginal(0x80162798u, c);
}
MKW_POYO_GUEST_FUNCTION(func_801627CC, 0x801627CCu)
MKW_POYO_GUEST_FUNCTION(func_80162C04_body, 0x80162C04u)
MKW_POYO_GUEST_FUNCTION(func_8018ECCC, 0x8018ECCCu)
MKW_POYO_GUEST_FUNCTION(func_8018EDF8, 0x8018EDF8u)
MKW_POYO_GUEST_FUNCTION(func_80194140_body, 0x80194140u)
MKW_POYO_GUEST_FUNCTION(func_8019426C_body, 0x8019426Cu)
MKW_POYO_GUEST_FUNCTION(func_801943DC_body, 0x801943DCu)
MKW_POYO_GUEST_FUNCTION(func_801A04EC, 0x801A04ECu)
MKW_POYO_GUEST_FUNCTION(func_801A093C, 0x801A093Cu)
MKW_POYO_GUEST_FUNCTION(func_801A0DD8_body, 0x801A0DD8u)
MKW_POYO_GUEST_FUNCTION(func_801A0E7C, 0x801A0E7Cu)
MKW_POYO_GUEST_FUNCTION(func_801A3D68_body, 0x801A3D68u)
MKW_POYO_GUEST_FUNCTION(func_801A5414_body, 0x801A5414u)
MKW_POYO_GUEST_FUNCTION(func_801A6378, 0x801A6378u)
MKW_POYO_GUEST_FUNCTION(func_801A64B0_body, 0x801A64B0u)
MKW_POYO_GUEST_FUNCTION(func_801A6778, 0x801A6778u)
MKW_POYO_GUEST_FUNCTION(func_801A7DBC_body, 0x801A7DBCu)
MKW_POYO_GUEST_FUNCTION(func_801A7FC8_body, 0x801A7FC8u)
MKW_POYO_GUEST_FUNCTION(func_801A81D4, 0x801A81D4u)
MKW_POYO_GUEST_FUNCTION(func_801B6708_body, 0x801B6708u)
MKW_POYO_GUEST_FUNCTION(func_801D66A8, 0x801D66A8u)
// LCQueueWait (0x801D7AE4): locked-cache DMA is synchronous on Poyo, so the queue length is always 0.
extern "C" void func_801D7AE4(CpuContext* ctx) {
    CpuContext* const c = ctx ? ctx : &GetPersistentCpuContext();
    if (PoyoBridge::NativeBodyEnabled(0x801D7AE4u) && PoyoBridge::NativeCodeIntact(0x801D7AE4u)) {
        c->gpr[3] = 0;
        return;
    }
    PoyoBridge::CallGuestOriginal(0x801D7AE4u, c);
}
MKW_POYO_GUEST_FUNCTION(func_801D8034, 0x801D8034u)
MKW_POYO_GUEST_FUNCTION(func_801DD6A4, 0x801DD6A4u)
MKW_POYO_GUEST_FUNCTION(func_801DD964, 0x801DD964u)
MKW_POYO_GUEST_FUNCTION(func_801E0480, 0x801E0480u)
MKW_POYO_GUEST_FUNCTION(func_801E1BB8, 0x801E1BB8u)
extern "C" bool BrawlMtx_PoyoPSMTXIdentity(uint32_t dstAddr, uint32_t gqr0);
extern "C" void func_801EC158(CpuContext* ctx) {
    CpuContext* const c = ctx ? ctx : &GetPersistentCpuContext();
    if (PoyoBridge::NativeBodyEnabled(0x801EC158u) && PoyoBridge::NativeCodeIntact(0x801EC158u) &&
        BrawlMtx_PoyoPSMTXIdentity(c->gpr[3], c->gqr[0]))
        return;
    PoyoBridge::CallGuestOriginal(0x801EC158u, c);
}
extern "C" bool BrawlMtx_PoyoPSMTXCopy(uint32_t srcAddr, uint32_t dstAddr, uint32_t gqr0);
extern "C" bool BrawlMtx_PoyoPSMTXConcat(uint32_t aAddr, uint32_t bAddr, uint32_t abAddr, uint32_t gqr0);
extern "C" bool BrawlMtx_PoyoPSMTXConcatArray(uint32_t aAddr, uint32_t srcAddr, uint32_t dstAddr, uint32_t count,
                                              uint32_t r13, uint32_t gqr0);
extern "C" bool BrawlMtx_PoyoPSMTXInverse(uint32_t srcAddr, uint32_t invAddr, uint32_t gqr0, uint32_t* outR3);
extern "C" void func_801EC184(CpuContext* ctx) {
    CpuContext* const c = ctx ? ctx : &GetPersistentCpuContext();
    if (PoyoBridge::NativeBodyEnabled(0x801EC184u) && PoyoBridge::NativeCodeIntact(0x801EC184u) &&
        BrawlMtx_PoyoPSMTXCopy(c->gpr[3], c->gpr[4], c->gqr[0]))
        return;
    PoyoBridge::CallGuestOriginal(0x801EC184u, c);
}
MKW_POYO_GUEST_FUNCTION(func_801EC184_body, 0x801EC184u)
extern "C" void func_801EC1B8(CpuContext* ctx) {
    CpuContext* const c = ctx ? ctx : &GetPersistentCpuContext();
    if (PoyoBridge::NativeBodyEnabled(0x801EC1B8u) && PoyoBridge::NativeCodeIntact(0x801EC1B8u) &&
        BrawlMtx_PoyoPSMTXConcat(c->gpr[3], c->gpr[4], c->gpr[5], c->gqr[0]))
        return;
    PoyoBridge::CallGuestOriginal(0x801EC1B8u, c);
}
MKW_POYO_GUEST_FUNCTION(func_801EC1B8_body, 0x801EC1B8u)
extern "C" void func_801EC284(CpuContext* ctx) {
    CpuContext* const c = ctx ? ctx : &GetPersistentCpuContext();
    if (PoyoBridge::NativeBodyEnabled(0x801EC284u) && PoyoBridge::NativeCodeIntact(0x801EC284u) &&
        BrawlMtx_PoyoPSMTXConcatArray(c->gpr[3], c->gpr[4], c->gpr[5], c->gpr[6], c->gpr[13], c->gqr[0]))
        return;
    PoyoBridge::CallGuestOriginal(0x801EC284u, c);
}
MKW_POYO_GUEST_FUNCTION(func_801EC284_body, 0x801EC284u)
extern "C" void func_801EC41C(CpuContext* ctx) {
    CpuContext* const c = ctx ? ctx : &GetPersistentCpuContext();
    uint32_t r3 = 0;
    if (PoyoBridge::NativeBodyEnabled(0x801EC41Cu) && PoyoBridge::NativeCodeIntact(0x801EC41Cu) &&
        BrawlMtx_PoyoPSMTXInverse(c->gpr[3], c->gpr[4], c->gqr[0], &r3)) {
        c->gpr[3] = r3;
        return;
    }
    PoyoBridge::CallGuestOriginal(0x801EC41Cu, c);
}
MKW_POYO_GUEST_FUNCTION(func_801EC41C_body, 0x801EC41Cu)
MKW_POYO_GUEST_FUNCTION(func_801EC514, 0x801EC514u)
MKW_POYO_GUEST_FUNCTION(func_801ECBF0_body, 0x801ECBF0u)
MKW_POYO_GUEST_FUNCTION(func_801FF764_body, 0x801FF764u)
MKW_POYO_GUEST_FUNCTION(func_801FFE28_body, 0x801FFE28u)
MKW_POYO_GUEST_FUNCTION(func_801FFE8C_body, 0x801FFE8Cu)
MKW_POYO_GUEST_FUNCTION(func_801FFEF0_body, 0x801FFEF0u)
MKW_POYO_GUEST_FUNCTION(func_80202620_body, 0x80202620u)
MKW_POYO_GUEST_FUNCTION(func_80202684_body, 0x80202684u)
MKW_POYO_GUEST_FUNCTION(func_802026A8_body, 0x802026A8u)
MKW_POYO_GUEST_FUNCTION(func_80202798_body, 0x80202798u)
MKW_POYO_GUEST_FUNCTION(func_80202934_body, 0x80202934u)
MKW_POYO_GUEST_FUNCTION(func_80202A04_body, 0x80202A04u)
MKW_POYO_GUEST_FUNCTION(func_80202A58, 0x80202A58u)
MKW_POYO_GUEST_FUNCTION(func_80202A58_body, 0x80202A58u)
MKW_POYO_GUEST_FUNCTION(func_8020365C_body, 0x8020365Cu)
MKW_POYO_GUEST_FUNCTION(func_8020385C_body, 0x8020385Cu)
MKW_POYO_GUEST_FUNCTION(func_80203980_body, 0x80203980u)
MKW_POYO_GUEST_FUNCTION(func_80203A10, 0x80203A10u)
MKW_POYO_GUEST_FUNCTION(func_80203A10_body, 0x80203A10u)
MKW_POYO_GUEST_FUNCTION(func_80284DB0_body, 0x80284DB0u)
MKW_POYO_GUEST_FUNCTION(func_80284F2C_body, 0x80284F2Cu)
MKW_POYO_GUEST_FUNCTION(func_80284FEC_body, 0x80284FECu)
MKW_POYO_GUEST_FUNCTION(func_8028526C_body, 0x8028526Cu)
MKW_POYO_GUEST_FUNCTION(func_802855F0_body, 0x802855F0u)
MKW_POYO_GUEST_FUNCTION(func_8032EB5C_body, 0x8032EB5Cu)
MKW_POYO_GUEST_FUNCTION(func_803F6150, 0x803F6150u)
MKW_POYO_GUEST_FUNCTION(func_80400AB8, 0x80400AB8u)
MKW_POYO_GUEST_FUNCTION(func_80400B48_body, 0x80400B48u)
