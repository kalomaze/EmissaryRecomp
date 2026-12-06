// isa/fp: the cross-host golden digest. Every function of fp.h runs over a deterministic input sweep (generated with
// integer operations and default-environment arithmetic only, so every host sees the same inputs) in all four rounding
// modes with NI off and on; the result bits are hashed into one 64-bit value per function. The expected values below
// were generated on x86-64 (where the hardware is the ground truth's own); the AArch64 (qemu) and Windows (wine) runs
// must reproduce them bit for bit. That is the proof of host independence.
//
// To regenerate after an intended semantic change: POYO_FP_DIGEST_PRINT=1 poyo_isa_fp_tests FpDigest on x86-64,
// paste the printed table, and say in the change why the bits moved.
#include "isa_fp_test_util.h"

#include "isa/fp.h"

#include <cstdlib>
#include <vector>

using namespace fptest;
using namespace poyo::isa;
namespace fpi = poyo::isa::fpi;

namespace {

constexpr int kPerMode = 2048;  // evaluations per function and FPSCR mode: 8 * 2048 * ~115 functions ~ 1.9M

struct In {
    double a, b, c;
    Pair pa, pb, pc;
    uint32_t extra;  // FPSCR bits beyond RN/NI for the Rc forms
    uint8_t bytes[8];  // quantized loads: the memory; bytes 5-7 also pick w, scale and type
    Pair q;            // quantized stores: the register
};

Pair AnyPair(Rng& r) {
    if (r.Below(4) == 0) {
        const double v = AnyDouble(r);
        return {v, v};
    }
    return {AnyDouble(r), AnyDouble(r)};
}

In MakeInput(Rng& r) {
    In in{};
    if (r.Below(3) == 0) {
        FmaInputs(r, in.a, in.c, in.b);  // multiplicands a, c; addend b
    } else {
        in.a = AnyDouble(r);
        in.b = AnyDouble(r);
        in.c = AnyDouble(r);
    }
    in.pa = r.Below(4) ? AnyPair(r) : Pair{in.a, in.c};
    in.pb = r.Below(4) ? AnyPair(r) : Pair{in.b, in.a};
    in.pc = r.Below(4) ? AnyPair(r) : Pair{in.c, in.b};
    if (r.Below(3) == 0) {  // fused-op triples per lane too
        FmaInputs(r, in.pa.ps0, in.pc.ps0, in.pb.ps0);
        FmaInputs(r, in.pa.ps1, in.pc.ps1, in.pb.ps1);
    }
    static constexpr uint32_t kExtra[] = {0u,          1u << 7,  1u << 4,  1u << 26,           (1u << 24) | (1u << 31),
                                          3u << 17,    0xF8u,    1u << 25, (1u << 9) | (1u << 8), 0xFFFFFFF8u};
    in.extra = kExtra[r.Below(10)];
    const uint64_t raw = r.Next();
    for (int i = 0; i < 8; ++i) in.bytes[i] = static_cast<uint8_t>(raw >> (8 * i));
    if (r.Below(4) == 0) std::memcpy(in.bytes, &kSpecials[r.Below(kNumSpecials)], 8);  // NaN/inf/denormal floats
    in.q = in.pa;
    if (r.Below(2))  // values in and around the integer types' ranges, fractional
        in.q = {static_cast<double>(static_cast<int32_t>(r.Below(512)) - 256) * 0.37,
                static_cast<double>(static_cast<int32_t>(r.Below(90000)) - 30000) / 7.0};
    return in;
}

struct Hash {
    uint64_t h = 0x243F6A8885A308D3ull;
    void Add(uint64_t v) {
        h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 29;
    }
    void Add(double d) { Add(Bits(d)); }
    void Add(Pair p) {
        Add(p.ps0);
        Add(p.ps1);
    }
    void Add(FpRc r) {
        Add(r.write ? Bits(r.value) : uint64_t{0xDEAD});
        Add(static_cast<uint64_t>(r.fpscr) | (uint64_t{r.write} << 32));
    }
    void Add(PsRc r) {
        Add(r.value);
        Add(static_cast<uint64_t>(r.fpscr));
    }
};

using Fn = void (*)(Hash&, const In&, uint32_t fpscr);

uint64_t CanonNan(double d) { return fpi::IsNan(d) ? 0x7FF8000000000000ull : Bits(d); }

struct Case {
    const char* name;
    uint64_t expected;
    Fn fn;
};

#define C(name, expected, expr) \
    {#name, expected, [](Hash& h, const In& x, uint32_t f) { (void)x; (void)f; h.Add(expr); }}
// The quantized ops: type from extra's low 3 bits (0, 4-7 mostly; 1-3 sometimes), scale 0..63, w.
inline uint32_t QType(const In& x) {
    static constexpr uint32_t kTypes[8] = {0, 4, 5, 6, 7, 0, 4, 2};
    return kTypes[x.bytes[7] & 7u];
}
inline uint32_t QScale(const In& x) { return x.bytes[6] & 63u; }
inline bool QW(const In& x) { return (x.bytes[5] & 1u) != 0; }

void QStore(Hash& h, const In& x, bool interp) {
    uint8_t m[8] = {0xA5, 0xA5, 0xA5, 0xA5, 0xA5, 0xA5, 0xA5, 0xA5};
    const Pair v = x.q;
    const uint32_t n = interp ? PsqStoreValueInterp(m, v, QType(x), QScale(x), QW(x))
                              : PsqStoreValue(m, v, QType(x), QScale(x), QW(x));
    uint64_t bits;
    std::memcpy(&bits, m, 8);
    h.Add(bits);
    h.Add(static_cast<uint64_t>(n));
}

// Expected digests generated on x86-64 (see the top of the file).
const Case kCases[] = {
    C(ConvertToDouble, 0xf41a632205891b21ull, ConvertToDouble(static_cast<uint32_t>(Bits(x.a) ^ (Bits(x.a) >> 32)))),
    C(ConvertToSingle, 0x96d616de05369893ull, static_cast<uint64_t>(ConvertToSingle(x.a))),
    C(ConvertToSingleFtz, 0xc5b92b55ca23cd98ull, static_cast<uint64_t>(ConvertToSingleFtz(x.a))),
    C(FAdd, 0x4f5ed2095fed2017ull, FAdd(x.a, x.b)),
    C(FSub, 0x0124f0e0129e6cd0ull, FSub(x.a, x.b)),
    C(FMul, 0x7239635ef3ea0212ull, FMul(x.a, x.c)),
    C(FDiv, 0x03072adbd5911c51ull, FDiv(x.a, x.b)),
    C(FMadd, 0xcf368bcd3b2c386full, FMadd(x.a, x.c, x.b)),
    C(FMsub, 0x20dddbe902d9f4a6ull, FMsub(x.a, x.c, x.b)),
    C(FNmadd, 0x704ee5c69322baddull, FNmadd(x.a, x.c, x.b)),
    C(FNmsub, 0x7781b41951577807ull, FNmsub(x.a, x.c, x.b)),
    C(FAddS, 0x528f818a47ae36bcull, FAddS(x.a, x.b)),
    C(FSubS, 0x9b7c9d7fb7990ad0ull, FSubS(x.a, x.b)),
    C(FMulS, 0x5a9eb359ddea37b0ull, FMulS(x.a, x.c)),
    C(FDivS, 0x00c6bb88746d8b03ull, FDivS(x.a, x.b)),
    C(FMaddS, 0x4ce31d93dfd6c9adull, FMaddS(x.a, x.c, x.b)),
    C(FMsubS, 0x617d6e362fadc417ull, FMsubS(x.a, x.c, x.b)),
    C(FNmaddS, 0x0c229e68a9393f7dull, FNmaddS(x.a, x.c, x.b)),
    C(FNmsubS, 0x6bafc6006c88f461ull, FNmsubS(x.a, x.c, x.b)),
    C(FRsp, 0x472f4f948e7747b1ull, FRsp(x.a)),
    C(FRes, 0x6ac202e46671e51dull, FRes(x.a)),
    C(FRsqrte, 0xa9ef03f3b3c16f84ull, FRsqrte(x.a)),
    C(FSel, 0x06c52d2af12bef73ull, FSel(x.a, x.c, x.b)),
    C(FNeg, 0x344f87743d8ca2efull, FNeg(x.a)),
    C(FAbs, 0x67b5fcbc428e6573ull, FAbs(x.a)),
    C(FNabs, 0xb1cf489e5716c2a1ull, FNabs(x.a)),
    C(FCtiw, 0xf48ea137a49d17c4ull, FCtiw(x.a)),
    C(FCtiwz, 0x88e4a2678b5a0aa2ull, FCtiwz(x.a)),
    C(CmpF, 0x68fbc595b5cfc411ull, static_cast<uint64_t>(CmpF(x.a, x.b))),
    C(FResFpscr, 0xdb5e41e9a2ce28a5ull, static_cast<uint64_t>(FResFpscr(x.a, f | x.extra))),
    C(FRsqrteFpscr, 0xefaae5ce7c8cfc22ull, static_cast<uint64_t>(FRsqrteFpscr(x.a, f | x.extra))),
    C(PsAdd, 0xb85a760340337305ull, PsAdd(x.pa, x.pb)),
    C(PsSub, 0x4e71a4eb751a72f4ull, PsSub(x.pa, x.pb)),
    C(PsMul, 0x64b8f3cdd81d26f6ull, PsMul(x.pa, x.pc)),
    C(PsDiv, 0xb9dbe97eb98068d3ull, PsDiv(x.pa, x.pb)),
    C(PsMadd, 0x9321045336e6a4b0ull, PsMadd(x.pa, x.pc, x.pb)),
    C(PsMsub, 0x1b4f3d7f9aeadc99ull, PsMsub(x.pa, x.pc, x.pb)),
    C(PsNmadd, 0xe5e51bfaecd177daull, PsNmadd(x.pa, x.pc, x.pb)),
    C(PsNmsub, 0xf6c59d2e18530efaull, PsNmsub(x.pa, x.pc, x.pb)),
    C(PsMadds0, 0x19d8f80417560d17ull, PsMadds0(x.pa, x.pc, x.pb)),
    C(PsMadds1, 0xf65fe83c228e8d62ull, PsMadds1(x.pa, x.pc, x.pb)),
    C(PsMuls0, 0x1148ea6580b52888ull, PsMuls0(x.pa, x.pc)),
    C(PsMuls1, 0xdd82d4ce1cbbd12full, PsMuls1(x.pa, x.pc)),
    C(PsSum0, 0x981ba084ccde1e4cull, PsSum0(x.pa, x.pc, x.pb)),
    C(PsSum1, 0x3f24652e57f6d817ull, PsSum1(x.pa, x.pc, x.pb)),
    C(PsSel, 0x9c40f484c6de4e21ull, PsSel(x.pa, x.pc, x.pb)),
    C(PsRes, 0x33b0098dd1ee43e8ull, PsRes(x.pb)),
    C(PsRsqrte, 0x8e236553b04cc24aull, PsRsqrte(x.pb)),
    C(PsNeg, 0xc52f065431a31668ull, PsNeg(x.pb)),
    C(PsAbs, 0x75f364616ec501cdull, PsAbs(x.pb)),
    C(PsNabs, 0x92780d76e5146d8dull, PsNabs(x.pb)),
    C(PsMerge00, 0x68685464ef3c198aull, PsMerge00(x.pa, x.pb)),
    C(PsMerge01, 0x4e79c947d76ccd3bull, PsMerge01(x.pa, x.pb)),
    C(PsMerge10, 0x754f1b70d18f932bull, PsMerge10(x.pa, x.pb)),
    C(PsMerge11, 0x921b662d5d2ff2a4ull, PsMerge11(x.pa, x.pb)),
    C(PsCmp0, 0xffedd1ac122cec18ull, static_cast<uint64_t>(PsCmp0(x.pa, x.pb))),
    C(PsCmp1, 0x756506cb0998f525ull, static_cast<uint64_t>(PsCmp1(x.pa, x.pb))),
    C(PsResFpscr, 0x1a02b9481db0886aull, static_cast<uint64_t>(PsResFpscr(x.pb, f | x.extra))),
    C(PsRsqrteFpscr, 0xae2037df165fb51eull, static_cast<uint64_t>(PsRsqrteFpscr(x.pb, f | x.extra))),
    C(PsqLoadSize, 0x3fa60f8d64b5d705ull, static_cast<uint64_t>(PsqLoadSize(x.bytes[7] & 7u, QW(x)))),
    C(PsqLoadValue, 0xc171add16fcd2b17ull, PsqLoadValue(x.bytes, QType(x), QScale(x), QW(x))),
    C(PsqLoadValueInterp, 0x9ca979d5384879d5ull, PsqLoadValueInterp(x.bytes, QType(x), QScale(x), QW(x))),
    {"PsqStoreValue", 0xbc85a7e2e4d6704aull, [](Hash& h, const In& x, uint32_t) { QStore(h, x, false); }},
    {"PsqStoreValueInterp", 0x8ea4a66a8342328aull, [](Hash& h, const In& x, uint32_t) { QStore(h, x, true); }},
    C(FAddRc, 0x8c85fc8ecc4da39full, FAddRc(x.a, x.b, f | x.extra)),
    C(FSubRc, 0xe8ad0dfde6053d8full, FSubRc(x.a, x.b, f | x.extra)),
    C(FMulRc, 0xc52567142b03b6d7ull, FMulRc(x.a, x.c, f | x.extra)),
    C(FDivRc, 0xe2ea75a4f07dae88ull, FDivRc(x.a, x.b, f | x.extra)),
    C(FMaddRc, 0x73449912ae0f9dc7ull, FMaddRc(x.a, x.c, x.b, f | x.extra)),
    C(FMsubRc, 0x6e0c4aace4265c67ull, FMsubRc(x.a, x.c, x.b, f | x.extra)),
    C(FNmaddRc, 0xb69842c645463bebull, FNmaddRc(x.a, x.c, x.b, f | x.extra)),
    C(FNmsubRc, 0xf271a28f2576131bull, FNmsubRc(x.a, x.c, x.b, f | x.extra)),
    C(FAddSRc, 0xadca8bec4084ed84ull, FAddSRc(x.a, x.b, f | x.extra)),
    C(FSubSRc, 0x8ec74558b4d8b098ull, FSubSRc(x.a, x.b, f | x.extra)),
    C(FMulSRc, 0x508bcac33126f529ull, FMulSRc(x.a, x.c, f | x.extra)),
    C(FDivSRc, 0x89d5f3d84cd72df5ull, FDivSRc(x.a, x.b, f | x.extra)),
    C(FMaddSRc, 0xa306cb820b87ac4full, FMaddSRc(x.a, x.c, x.b, f | x.extra)),
    C(FMsubSRc, 0xa739ffa2fcc9cae8ull, FMsubSRc(x.a, x.c, x.b, f | x.extra)),
    C(FNmaddSRc, 0x313140612acbcc59ull, FNmaddSRc(x.a, x.c, x.b, f | x.extra)),
    C(FNmsubSRc, 0x1bcd3d176180caefull, FNmsubSRc(x.a, x.c, x.b, f | x.extra)),
    C(FRspRc, 0x8b2edb3129f28180ull, FRspRc(x.a, f | x.extra)),
    C(FResRc, 0x5f006020cb7fa518ull, FResRc(x.a, f | x.extra)),
    C(FRsqrteRc, 0xae8b6ee79c2153d1ull, FRsqrteRc(x.a, f | x.extra)),
    C(FCtiwRc, 0x58b8f4cbe95f0cd9ull, FCtiwRc(x.a, f | x.extra)),
    C(FCtiwzRc, 0xb3d492b3fdc883dfull, FCtiwzRc(x.a, f | x.extra)),
    C(PsAddRc, 0x0bd750b341291c2cull, PsAddRc(x.pa, x.pb, f | x.extra)),
    C(PsSubRc, 0x390c342bd49beb3eull, PsSubRc(x.pa, x.pb, f | x.extra)),
    C(PsMulRc, 0xff24270143bbdc61ull, PsMulRc(x.pa, x.pc, f | x.extra)),
    C(PsDivRc, 0x91e24fa56d005d3eull, PsDivRc(x.pa, x.pb, f | x.extra)),
    C(PsMaddRc, 0xa4d0addf3195a2d4ull, PsMaddRc(x.pa, x.pc, x.pb, f | x.extra)),
    C(PsMsubRc, 0x9af1af9a83ab258cull, PsMsubRc(x.pa, x.pc, x.pb, f | x.extra)),
    C(PsNmaddRc, 0xc75bb28ffa3acc49ull, PsNmaddRc(x.pa, x.pc, x.pb, f | x.extra)),
    C(PsNmsubRc, 0x6f8b0abd5daf193cull, PsNmsubRc(x.pa, x.pc, x.pb, f | x.extra)),
    C(PsMadds0Rc, 0x69c98eba274f6893ull, PsMadds0Rc(x.pa, x.pc, x.pb, f | x.extra)),
    C(PsMadds1Rc, 0xbfb5312230c35ef9ull, PsMadds1Rc(x.pa, x.pc, x.pb, f | x.extra)),
    C(PsMuls0Rc, 0xe3111cb74bd23d2aull, PsMuls0Rc(x.pa, x.pc, f | x.extra)),
    C(PsMuls1Rc, 0x66470b6fa0a79982ull, PsMuls1Rc(x.pa, x.pc, f | x.extra)),
    C(PsSum0Rc, 0x5fd286f45e61af8bull, PsSum0Rc(x.pa, x.pc, x.pb, f | x.extra)),
    C(PsSum1Rc, 0x32b1ce614f1e65c3ull, PsSum1Rc(x.pa, x.pc, x.pb, f | x.extra)),
    C(PsResRc, 0x245f0e1e63a2c02aull, PsResRc(x.pb, f | x.extra)),
    C(PsRsqrteRc, 0x770a95f022c172cfull, PsRsqrteRc(x.pb, f | x.extra)),
    C(Force25Bit, 0x5149c25f2b81e677ull, Force25Bit(x.c)),
    C(ClassifyDouble, 0xfefb974813f786f0ull, static_cast<uint64_t>(ClassifyDouble(x.a))),
    C(ClassifyFloat, 0x89043d178c457242ull, static_cast<uint64_t>(ClassifyFloat(Flt(static_cast<uint32_t>(Bits(x.a)))))),
    // The internal x86 building blocks, under the same environment (their NaN results are unspecified: any NaN).
    C(SseFma, 0x7f2e6dffcfe573beull, CanonNan(fpi::SseFma(x.a, x.c, x.b))),
    C(SoftFma, 0x13e205c481e5e759ull, fpi::SoftFma(x.a, x.c, x.b, (Bits(x.b) >> 7) & 3u, (Bits(x.b) >> 9) & 1u)),
    C(SseCvtSdSs, 0xc6552de48a192aadull, CanonNan(static_cast<double>(fpi::SseCvtSdSs(x.a)))),
    C(SseMulSs, 0x989bf3c9838df563ull,
      CanonNan(static_cast<double>(fpi::SseMulSs(Flt(static_cast<uint32_t>(Bits(x.a) >> 32)),
                                                 Flt(static_cast<uint32_t>(Bits(x.c) >> 32)))))),
};
#undef C

}  // namespace

TEST(FpDigest) {
    const bool print = std::getenv("POYO_FP_DIGEST_PRINT") != nullptr;
    std::vector<In> inputs(kPerMode);
    int mismatches = 0;
    for (const Case& k : kCases) {
        // Seeded by the name, not the seed of the run: the digest must not depend on POYO_TEST_SEED.
        uint64_t seed = 0xCBF29CE484222325ull;
        for (const char* p = k.name; *p; ++p) seed = (seed ^ static_cast<uint8_t>(*p)) * 0x100000001B3ull;
        Rng r(seed);
        Hash h;
        for (uint32_t mode = 0; mode < 8; ++mode) {
            for (In& in : inputs) in = MakeInput(r);  // default environment
            FpEnvScope env(mode);
            for (const In& in : inputs) k.fn(h, in, mode);
        }
        if (print) std::printf("    /* %s */ 0x%016llxull,\n", k.name, static_cast<unsigned long long>(h.h));
        if (k.expected != h.h) {
            ++mismatches;
            if (!print)
                CHECK_MSG(false, "%s: digest 0x%016llx, expected 0x%016llx", k.name,
                          static_cast<unsigned long long>(h.h), static_cast<unsigned long long>(k.expected));
        }
    }
    if (print) CHECK(true);
    else CHECK_EQ(mismatches, 0);
}
