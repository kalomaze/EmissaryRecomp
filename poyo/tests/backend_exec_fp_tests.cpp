// Host backend: floating-point and paired-single ops, native and thunk paths, against the IR interpreter
// (isa/fp.h). Every op: special values x special values (x a third operand), random values, constructed
// single-precision madd ties, in all 4 rounding modes with NI off and on, operands in registers / spill slots /
// constants, across all backend configurations.
// POYO_BACKEND_FP_SCALE (or POYO_X64_FP_SCALE, default 1) multiplies the random case counts.
#include "harness.h"
#include "backend_exec_support.h"
#include "ir_test_support.h"

#include "ir/builder.h"
#include "ir/ir_interp.h"
#include "ir/print.h"
#include "isa/fp.h"
#include "isa/fpenv.h"
#include "mem/layout.h"
#include "runtime/jit_abi.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace poyo;
using namespace poyo::ir;
using namespace poyo_exec;
using poyo_test_ir::Rng;

namespace {

// Leading kNCoreSpecial entries cover every boundary class (zeroes, subnormals, fres exponent edges, +-1, +-DBL_MAX,
// infinities, QNaN/SNaN including bits 28..27 set for Force25Bit rounding); the remainder add single/double rounding
// and int32 conversion boundaries.
constexpr uint32_t kNCoreSpecial = 24;
const uint64_t kSpecial[] = {
    0x0000000000000000ull, 0x8000000000000000ull, 0x0000000000000001ull, 0x8000000000000001ull,
    0x000FFFFFFFFFFFFFull, 0x800FFFFFFFFFFFFFull, 0x0010000000000000ull, 0x8010000000000000ull,
    0x37E0000000000000ull, 0x37F0000000000000ull, 0x47CFFFFFFFFFFFFFull, 0x47D0000000000000ull,  // fres exp 894..1149
    0x3FF0000000000000ull, 0xBFF0000000000000ull, 0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull,
    0x7FF0000000000000ull, 0xFFF0000000000000ull, 0x7FF8000000000000ull, 0xFFF8000000000000ull,
    0x7FF0000000000001ull, 0xFFF0000000000001ull, 0x7FF8000018000000ull, 0xFFF0000018000000ull,
    // Additional rounding / single-limit / int32-limit specials
    0x3FF8000000000000ull, 0xC004000000000000ull, 0x3FE0000000000000ull, 0xBFE0000000000000ull,
    0xFFF4000000000000ull, 0x7FFFFFFFFFFFFFFFull, 0x7FF8000000000123ull, 0xFFF0000020000001ull,
    0x3FF0000010000000ull, 0x3FF0000010000001ull, 0x3FF000000FFFFFFFull, 0xBFF0000030000000ull,
    0x47EFFFFFE0000000ull, 0x47EFFFFFF0000000ull, 0xC7EFFFFFF0000000ull, 0x3810000000000000ull,
    0x380FFFFFC0000000ull, 0x36A0000000000000ull, 0x3690000000000000ull, 0xB6A8000000000000ull,
    0x3800000000000000ull, 0x41DFFFFFFFC00000ull, 0x41E0000000000000ull, 0xC1E0000000000000ull,
    0xC1E0000000200000ull, 0xC1E00000001FFFFFull, 0x4330000000000000ull, 0x4330000000000001ull,
    0x4004000000000000ull, 0x3FF0000008000000ull, 0x3FF0000018000000ull, 0x0008000000000000ull,
    0x3CB0000000000000ull,
};
constexpr uint32_t kNSpecial = sizeof kSpecial / sizeof kSpecial[0];

uint64_t g_checks = 0;

uint64_t Scale() {
    const uint64_t v = poyo_test::EnvU64("POYO_BACKEND_FP_SCALE", poyo_test::EnvU64("POYO_X64_FP_SCALE", 1));
    return v ? v : 1;
}

uint64_t B(double d) { return BitCast<uint64_t>(d); }

uint64_t RandomF64(Rng& rng) {
    switch (rng.Below(8)) {
        case 0: return kSpecial[rng.Below(kNSpecial)];
        case 1: return rng.Next();
        case 2: {  // a single-precision value
            const float f = BitCast<float>(static_cast<uint32_t>(rng.Next()));
            return B(static_cast<double>(f));
        }
        case 3: return B(static_cast<double>(static_cast<int32_t>(rng.Next())) / static_cast<double>(1 + rng.Below(1000)));
        case 4: return (rng.Next() & 0x800FFFFFFFFFFFFFull) | (uint64_t{0x3F0 + rng.Below(32)} << 52);  // near 1
        case 5: return (rng.Next() & 0x800FFFFFFFFFFFFFull) | (uint64_t{0x370 + rng.Below(40)} << 52);  // single tiny
        case 6: return (rng.Next() & ~uint64_t{0x1FFFFFFF}) | 0x10000000;  // single tie
        default: return (rng.Next() & 0x800FFFFFFFFFFFFFull) | (uint64_t{rng.Below(3)} << 52);  // double tiny
    }
}

enum class K : uint8_t { F, V, I, L };  // F64, V128, I32, I64

struct FpSpec {
    Op op;
    K result;
    uint8_t n;
    K ops[3];
};

std::vector<FpSpec> Specs() {
    std::vector<FpSpec> v;
    for (Op op : {Op::FAdd, Op::FSub, Op::FMul, Op::FDiv, Op::FAddS, Op::FSubS, Op::FMulS, Op::FDivS})
        v.push_back({op, K::F, 2, {K::F, K::F}});
    for (Op op : {Op::FMadd, Op::FMsub, Op::FNmadd, Op::FNmsub, Op::FMaddS, Op::FMsubS, Op::FNmaddS, Op::FNmsubS,
                  Op::FSel})
        v.push_back({op, K::F, 3, {K::F, K::F, K::F}});
    for (Op op : {Op::FNeg, Op::FAbs, Op::FNabs, Op::FRsp, Op::FRes, Op::FRsqrte, Op::FCtiw, Op::FCtiwz})
        v.push_back({op, K::F, 1, {K::F}});
    v.push_back({Op::CmpF, K::L, 2, {K::F, K::F}});
    for (Op op : {Op::PsAdd, Op::PsSub, Op::PsMul, Op::PsDiv, Op::PsMuls0, Op::PsMuls1, Op::PsMerge00, Op::PsMerge01,
                  Op::PsMerge10, Op::PsMerge11})
        v.push_back({op, K::V, 2, {K::V, K::V}});
    for (Op op : {Op::PsMadd, Op::PsMsub, Op::PsNmadd, Op::PsNmsub, Op::PsMadds0, Op::PsMadds1, Op::PsSum0,
                  Op::PsSum1, Op::PsSel})
        v.push_back({op, K::V, 3, {K::V, K::V, K::V}});
    for (Op op : {Op::PsRes, Op::PsRsqrte, Op::PsNeg, Op::PsAbs, Op::PsNabs}) v.push_back({op, K::V, 1, {K::V}});
    v.push_back({Op::PsCmp0, K::L, 2, {K::V, K::V}});
    v.push_back({Op::PsCmp1, K::L, 2, {K::V, K::V}});
    v.push_back({Op::Ps0, K::F, 1, {K::V}});
    v.push_back({Op::Ps1, K::F, 1, {K::V}});
    v.push_back({Op::InsertPs0, K::V, 2, {K::V, K::F}});
    v.push_back({Op::Dup, K::V, 1, {K::F}});
    v.push_back({Op::MakePair, K::V, 2, {K::F, K::F}});
    v.push_back({Op::SingleToDouble, K::F, 1, {K::I}});
    v.push_back({Op::DoubleToSingle, K::I, 1, {K::F}});
    v.push_back({Op::BitsToF64, K::F, 1, {K::L}});
    v.push_back({Op::F64ToBits, K::L, 1, {K::F}});
    v.push_back({Op::Select, K::F, 3, {K::I, K::F, K::F}});
    v.push_back({Op::Select, K::V, 3, {K::I, K::V, K::V}});
    return v;
}

Type TypeOfK(K k) { return k == K::F ? Type::F64 : k == K::V ? Type::V128 : k == K::I ? Type::I32 : Type::I64; }

// Operand k: F64 from f(1+k).ps0, V128 from f(1+k), I32 from r(3+k), I64 from cr(3+k); or a constant.
Function Build(const FpSpec& sp, uint32_t constMask, const uint64_t consts[3]) {
    Builder b(0x80001000u);
    b.NoteCode(0x80001000u);
    ValueId ops[3] = {kNoValue, kNoValue, kNoValue};
    for (uint32_t k = 0; k < sp.n; ++k) {
        const bool c = (constMask >> k) & 1;
        switch (sp.ops[k]) {
            case K::F: ops[k] = c ? b.ConstF64Bits(consts[k]) : b.Ps0(b.Get(FprReg(1 + k))); break;
            case K::V: ops[k] = b.Get(FprReg(1 + k)); break;
            case K::I: ops[k] = c ? b.ConstI32(static_cast<uint32_t>(consts[k])) : b.Get(GprReg(3 + k)); break;
            case K::L: ops[k] = c ? b.ConstI64(consts[k]) : b.Get(CrReg(3 + k)); break;
        }
    }
    const ValueId r = b.Emit(sp.op, TypeOfK(sp.result), ops[0], ops[1], ops[2]);
    switch (sp.result) {
        case K::F: b.Set(FprReg(4), b.InsertPs0(b.Get(FprReg(4)), r)); break;
        case K::V: b.Set(FprReg(4), r); break;
        case K::I: b.Set(GprReg(6), r); break;
        case K::L: b.Set(CrReg(2), r); break;
    }
    b.Exit(0x80002000u);
    return b.Finish();
}

// Reference vs native on one state when no guest memory is touched.
bool DiffNoMem(Harness& h, const Function& f, uint32_t offset, const State& s, std::string* diff,
               State* outRef = nullptr) {
    State sr = s, sn = s;
    {
        isa::FpEnvScope env(sr.fpscr);
        RunIr(f, sr, h.refBus());
    }
    const RunResult rn = h.Enter(sn, offset);
    if (outRef) *outRef = sr;
    if (rn.status != abi::kStatusStop || sn.pc != sr.pc) {
        if (diff) *diff = "exit differs";
        return false;
    }
    return poyo_test_ir::SameState(sn, sr, diff);
}

void SetOperand(State& s, K k, uint32_t i, uint64_t lo, uint64_t hi) {
    switch (k) {
        case K::F: s.fpr[1 + i].ps0 = lo; s.fpr[1 + i].ps1 = hi; break;
        case K::V: s.fpr[1 + i].ps0 = lo; s.fpr[1 + i].ps1 = hi; break;
        case K::I: s.gpr[3 + i] = static_cast<uint32_t>(lo); break;
        case K::L: s.cr[3 + i] = static_cast<int64_t>(lo); break;
    }
}

uint64_t RandomOperand(K k, Rng& rng) {
    if (k == K::I) {
        switch (rng.Below(4)) {
            case 0: return static_cast<uint32_t>(kSpecial[rng.Below(kNSpecial)] >> 32);
            case 1: return 0x7F800000u | (rng.Next() & 0x807FFFFFu);  // single inf / NaN
            case 2: return rng.Next() & 0x807FFFFFu;                   // single denormal
            default: return static_cast<uint32_t>(rng.Next());
        }
    }
    if (k == K::L) return rng.Chance(50) ? kSpecial[rng.Below(kNSpecial)] : rng.Next();
    return RandomF64(rng);
}

// Constructed single madd ties: a*c25 + b lands on a single-precision even tie with a nonzero error.
void TieOperands(Rng& rng, uint64_t& a, uint64_t& c, uint64_t& b) {
    a = (rng.Next() & 0x800FFFFFE0000000ull) | 0x10000000ull | (uint64_t{0x3F0 + rng.Below(30)} << 52);
    c = rng.Chance(50) ? 0x3FF0000000000000ull : 0xBFF0000000000000ull;
    const uint64_t tinyExp = ((a >> 52) & 0x7FF) - 60 - rng.Below(200);
    b = (rng.Next() & 0x800FFFFFFFFFFFFFull) | (tinyExp << 52);
    if (rng.Chance(10)) b = rng.Chance(50) ? 0 : 0x8000000000000000ull;
}

bool RunSpec(Harness& h, const FpSpec& sp, const char* fsName, uint64_t seed) {
    Rng rng(seed);
    const uint64_t scale = Scale();
    const TargetRegs full = h.target();
    const TargetRegs variants[2] = {full, Limited(full, 0, 0)};
    const bool fused = sp.op == Op::FMaddS || sp.op == Op::FMsubS || sp.op == Op::FNmaddS || sp.op == Op::FNmsubS ||
                       sp.op == Op::PsMadd || sp.op == Op::PsMsub || sp.op == Op::PsNmadd || sp.op == Op::PsNmsub ||
                       sp.op == Op::PsMadds0 || sp.op == Op::PsMadds1;
    State base;
    poyo_test_ir::RandomState(base, rng);
    for (uint32_t mask = 0; mask < (1u << sp.n); ++mask) {
        // Constants only for scalar operand kinds.
        bool okMask = true;
        for (uint32_t k = 0; k < sp.n; ++k)
            if (((mask >> k) & 1) && sp.ops[k] == K::V) okMask = false;
        if (!okMask) continue;
        const uint32_t constTuples = mask ? 6 : 1;
        for (uint32_t ct = 0; ct < constTuples; ++ct) {
            uint64_t consts[3];
            for (uint32_t k = 0; k < sp.n; ++k) consts[k] = RandomOperand(sp.ops[k], rng);
            const Function f = Build(sp, mask, consts);
            for (int vi = 0; vi < 2; ++vi) {
                uint32_t offset;
                std::string err;
                if (!h.Compile(f, variants[vi], &offset, &err)) {
                    CHECK_MSG(false, "%s %s: %s\n%s", fsName, OpName(sp.op), err.c_str(), Print(f).c_str());
                    return false;
                }
                for (uint32_t env = 0; env < 8; ++env) {
                    State s = base;
                    s.fpscr = (env & 3) | ((env & 4) ? 4u : 0u);
                    auto check = [&](const char* what) {
                        ++g_checks;
                        std::string diff;
                        if (DiffNoMem(h, f, offset, s, &diff)) return true;
                        CHECK_MSG(false,
                                  "%s %s %s mask %u variant %d fpscr %x: f1 %016llx:%016llx f2 %016llx:%016llx f3 "
                                  "%016llx:%016llx r3 %08x cr3 %016llx: %s\n%s",
                                  fsName, OpName(sp.op), what, mask, vi, s.fpscr,
                                  (unsigned long long)s.fpr[1].ps0, (unsigned long long)s.fpr[1].ps1,
                                  (unsigned long long)s.fpr[2].ps0, (unsigned long long)s.fpr[2].ps1,
                                  (unsigned long long)s.fpr[3].ps0, (unsigned long long)s.fpr[3].ps1, s.gpr[3],
                                  (unsigned long long)s.cr[3], diff.c_str(), Print(f).c_str());
                        return false;
                    };
                    if (mask == 0 && vi == 0) {
                        // Special x special (x a random third operand), lanes swapped for ps1.
                        const uint32_t n1 = kNSpecial, n2 = sp.n >= 2 ? kNSpecial : 1;
                        for (uint32_t i = 0; i < n1; ++i)
                            for (uint32_t j = 0; j < n2; ++j) {
                                const uint64_t x[3] = {kSpecial[i], kSpecial[j], RandomOperand(K::F, rng)};
                                for (uint32_t k = 0; k < sp.n; ++k) {
                                    uint64_t lo = x[k], hi = x[(k + 1) % 3];
                                    if (sp.ops[k] == K::I) lo = static_cast<uint32_t>(x[k] >> 32) ^ (x[k] & 1);
                                    SetOperand(s, sp.ops[k], k, lo, hi);
                                }
                                if (!check("special")) return false;
                            }
                    }
#if POYO_HOST_X64
                    const uint32_t randomRuns = static_cast<uint32_t>((mask == 0 && vi == 0 ? 300 : 40) * scale);
#else
                    const uint32_t randomRuns = static_cast<uint32_t>((mask == 0 && vi == 0 ? 80 : 15) * scale);
#endif
                    for (uint32_t run = 0; run < randomRuns; ++run) {
                        for (uint32_t k = 0; k < sp.n; ++k)
                            SetOperand(s, sp.ops[k], k, RandomOperand(sp.ops[k], rng), RandomOperand(sp.ops[k], rng));
                        if (sp.op == Op::Select && rng.Chance(50)) s.gpr[3] = rng.Below(2);
                        if (fused && run % 3 == 0 && mask == 0) {
                            uint64_t a, c, b;
                            TieOperands(rng, a, c, b);
                            SetOperand(s, K::V, 0, a, rng.Chance(50) ? a : RandomF64(rng));
                            SetOperand(s, K::V, 1, c, c);
                            SetOperand(s, K::V, 2, b, rng.Chance(50) ? b : RandomF64(rng));
                        }
                        if (!check("random")) return false;
                    }
                }
            }
            h.MaybeReset();
        }
    }
    return true;
}

void RunAll(const BackendOptions& o, const char* name) {
    Harness h(o);
    REQUIRE(h.ok());
    uint64_t seed = poyo_test::Seed() + 1000;
    g_checks = 0;
    for (const FpSpec& sp : Specs())
        if (!RunSpec(h, sp, name, ++seed)) return;
    std::printf("backend fp %s: %llu cases\n", name, static_cast<unsigned long long>(g_checks));
}

}  // namespace

TEST(backend_fp_ops) {
    for (const BackendConfig& cfg : BackendConfigs()) RunAll(cfg.options, cfg.name);
}

// SyncFpEnv in the middle of a region changes the rounding of what follows (both sides).
TEST(backend_sync_fp_env) {
    Harness h;
    REQUIRE(h.ok());
    Rng rng(poyo_test::Seed() + 5);
    Builder b(0x80001000u);
    b.NoteCode(0x80001000u);
    const ValueId x = b.FAddS(b.Ps0(b.Get(FprReg(1))), b.Ps0(b.Get(FprReg(2))));
    b.SyncFpEnv(b.Get(GprReg(3)));
    const ValueId y = b.FAddS(b.Ps0(b.Get(FprReg(1))), b.Ps0(b.Get(FprReg(2))));
    b.Set(FprReg(4), b.MakePair(x, y));
    b.Exit(0x80002000u);
    const Function f = b.Finish();
    uint32_t offset;
    std::string err;
    REQUIRE(h.Compile(f, h.target(), &offset, &err));
    for (int run = 0; run < 2000; ++run) {
        State s;
        poyo_test_ir::RandomState(s, rng);
        s.fpscr = rng.Below(8);
        s.gpr[3] = rng.Below(8);
        s.fpr[1].ps0 = RandomF64(rng);
        s.fpr[2].ps0 = RandomF64(rng);
        std::string diff;
        if (!DiffNoMem(h, f, offset, s, &diff)) {
            CHECK_MSG(false, "run %d: %s", run, diff.c_str());
            return;
        }
    }
}

// Native quantized loads / stores against the IR interpreter (isa::PsqLoadValue / PsqStoreValue):
// every type (the illegal 1-3 included) x every scale x W, with a known GQR (PsqLoadK / PsqStoreK) and a run-time one
// (PsqLoad / PsqStore: the inline float path and the kStubPsq* stubs), register values on each (type, scale)'s
// boundaries plus specials, every rounding mode with NI off and on, aligned / misaligned / slow-path (policy) stores,
// operands in registers and spilled.
namespace {

int Scale6(uint32_t scale) {
    return (scale & 0x20u) ? static_cast<int>(scale & 0x3Fu) - 64 : static_cast<int>(scale & 0x3Fu);
}

// 2^e as a double (|e| < 1000).
double Pow2(int e) { return BitCast<double>(static_cast<uint64_t>(1023 + e) << 52); }

// A register value for a store of (type, scale): mostly k * 2^-scale near an integer boundary (so 2^scale * the single
// lands on n, n +- tiny, n + 0.5 ...), with low bits that the double -> single rounding sees.
uint64_t PsqStoreValue(Rng& rng, uint32_t scale) {
    const int s = Scale6(scale);
    switch (rng.Below(10)) {
        case 0: return kSpecial[rng.Below(kNSpecial)];
        case 1: return rng.Next();
        case 2: return (rng.Next() & 0x800FFFFFFFFFFFFFull) | (uint64_t{0x360 + rng.Below(0x30)} << 52);  // tiny singles
        default: {
            static const int32_t kAround[] = {0, 1, -1, 127, 128, -128, -129, 255, 256, 32767, 32768, -32768, -32769,
                                              65535, 65536, 70000, -70000, 2147483647, -2147483647 - 1};
            const double base = rng.Chance(50) ? static_cast<double>(kAround[rng.Below(sizeof kAround / 4)])
                                               : static_cast<double>(static_cast<int32_t>(rng.Below(140000)) - 70000);
            static const double kFrac[] = {0.0, 0.5, -0.5, 0.25, 0.75, 0.9999999, -0.9999999, 0.49999997, 1e-9};
            const double v = (base + kFrac[rng.Below(sizeof kFrac / sizeof kFrac[0])]) * Pow2(-s);
            uint64_t b = B(v);
            if (rng.Chance(50)) b ^= rng.Next() & 0x1FFFFFFFull;  // below single precision: the rounding decides
            if (rng.Chance(10)) b ^= 0x8000000000000000ull;
            return b;
        }
    }
}

// A big-endian guest word for loads: singles of every class, or plain integers.
uint32_t PsqLoadWord(Rng& rng) {
    static const uint32_t kSingles[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x807FFFFFu, 0x00800000u, 0x3F800000u,
                                        0xBF800000u, 0x7F7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00001u,
                                        0x7F800001u, 0xFFBFFFFFu, 0x7FA00000u, 0x00007FFFu, 0x0000FF80u, 0x80FF7F01u};
    if (rng.Chance(30)) return kSingles[rng.Below(sizeof kSingles / 4)];
    return rng.U32();
}

void PsqExhaustive(const BackendOptions& o, const char* name, uint32_t runsPerFn) {
    Harness h(o);
    REQUIRE(h.ok());
    Rng rng(poyo_test::Seed() + 0x5051);
    uint64_t runs = 0;
    int failures = 0;
    for (int form = 0; form < 4 && failures < 5; ++form) {
        const bool load = form < 2, known = (form & 1) != 0;
        for (uint32_t w = 0; w < 2; ++w) {
            for (uint32_t type = 0; type < 8; ++type) {
                for (uint32_t scale = 0; scale < 64 && failures < 5; ++scale) {
                    Builder b(0x80001000u);
                    b.NoteCode(0x80001000u);
                    const ValueId addr = b.Get(GprReg(3));
                    if (load) {
                        const ValueId x = known ? b.PsqLoadK(addr, w, type, scale) : b.PsqLoad(addr, b.Get(Reg::Gqr0), w);
                        b.Set(FprReg(4), x);
                    } else if (known) {
                        b.PsqStoreK(addr, b.Get(FprReg(1)), w, type, scale);
                    } else {
                        b.PsqStore(addr, b.Get(FprReg(1)), b.Get(Reg::Gqr0), w);
                    }
                    b.Exit(0x80002000u);
                    const Function f = b.Finish();
                    for (int vi = 0; vi < 2 && failures < 5; ++vi) {
                        const TargetRegs t = vi ? Limited(h.target(), 0, 0) : h.target();
                        uint32_t off = 0;
                        std::string err;
                        if (!h.Compile(f, t, &off, &err)) {
                            CHECK_MSG(false, "%s: compile: %s", name, err.c_str());
                            ++failures;
                            continue;
                        }
                        for (uint32_t run = 0; run < runsPerFn; ++run) {
                            State s;
                            poyo_test_ir::RandomState(s, rng);
                            s.fpscr = rng.Below(8);
                            const uint32_t a = poyo_test_ir::kMemBase + (rng.Chance(25) ? 8 * rng.Below(0x1F0)
                                                                                         : rng.Below(0xF80));
                            s.gpr[3] = a;
                            const uint32_t half = type | (scale << 8);
                            const uint32_t other = static_cast<uint32_t>(rng.Next()) & 0x3F07u;
                            s.gqr[0] = load ? (half << 16) | other : half | (other << 16);
                            s.fpr[1].ps0 = PsqStoreValue(rng, scale);
                            s.fpr[1].ps1 = PsqStoreValue(rng, scale);
                            h.RandomizeMemory(rng.Next() | 1);
                            uint8_t words[8];
                            for (int k = 0; k < 2; ++k) {
                                const uint32_t wd = PsqLoadWord(rng);
                                for (int i = 0; i < 4; ++i) words[4 * k + i] = static_cast<uint8_t>(wd >> (24 - 8 * i));
                            }
                            h.nat().Write(a, words, 8);
                            h.ref().Write(a, words, 8);
                            const bool slow = !load && rng.Chance(20);
                            if (slow) {
                                h.nat().SetPolicy(poyo_test_ir::kMemBase, 0x2000, layout::kPolicyCode);
                                h.ref().SetPolicy(poyo_test_ir::kMemBase, 0x2000, layout::kPolicyCode);
                            }
                            std::string diff;
                            const bool same = h.DifferentialCompiled(f, off, s, &diff, 0);
                            if (slow) {
                                h.nat().ClearPolicy(poyo_test_ir::kMemBase, 0x2000, layout::kPolicyCode);
                                h.ref().ClearPolicy(poyo_test_ir::kMemBase, 0x2000, layout::kPolicyCode);
                            }
                            ++runs;
                            if (!same) {
                                CHECK_MSG(false,
                                          "%s: %s%s w %u type %u scale %u fpscr %u addr %08x ps %016" PRIx64
                                          " %016" PRIx64 "%s%s: %s",
                                          name, load ? "load" : "store", known ? "K" : "", w, type, scale, s.fpscr, a,
                                          s.fpr[1].ps0, s.fpr[1].ps1, slow ? " (slow)" : "", vi ? " (spilled)" : "",
                                          diff.c_str());
                                ++failures;
                                break;
                            }
                        }
                    }
                    h.MaybeReset();
                }
            }
        }
    }
    std::printf("  %s: %" PRIu64 " runs\n", name, runs);
}
}  // namespace

TEST(backend_psq_native_exhaustive) {
#if POYO_HOST_X64
    const uint32_t n = static_cast<uint32_t>(12 * Scale());
#else
    const uint32_t n = static_cast<uint32_t>(3 * Scale());
#endif
    for (const BackendConfig& cfg : BackendConfigs()) PsqExhaustive(cfg.options, cfg.name, n);
}

// frC with single-precision provenance (ir::SingleLanes): the multiplies and fused ops skip Force25Bit for the lanes
// that are already single (x64_emit_fp.cpp) and must still equal the IR interpreter, which always applies it. frC is
// built from single bits in r3 / r4 (lfs's SingleToDouble: specials, denormals, NaNs, ties) so that both lanes,
// only ps0 or only ps1 are single; a and b are FPRs (random, specials, constructed ties with frC = +-1.0). Every
// rounding mode, NI off and on, operands in registers and spilled; host features and SSE2 only.
namespace {
uint32_t RandomSingleBits(Rng& rng) {
    switch (rng.Below(6)) {
        case 0: return 0x7F800000u | (rng.Next() & 0x807FFFFFu);  // inf / NaN (signaling included)
        case 1: return rng.Next() & 0x807FFFFFu;                   // denormal / zero
        case 2: return rng.Chance(50) ? 0x3F800000u : 0xBF800000u;  // +-1.0 (tie construction)
        case 3: return (rng.Next() & 0x807FFFFFu) | ((0x70u + rng.Below(32)) << 23);  // near 1
        default: return static_cast<uint32_t>(rng.Next());
    }
}

void SingleProvenance(const BackendOptions& o, const char* name) {
    Harness h(o);
    REQUIRE(h.ok());
    Rng rng(poyo_test::Seed() + 21);
    const Op scalarOps[] = {Op::FMulS, Op::FMaddS, Op::FMsubS, Op::FNmaddS, Op::FNmsubS};
    const Op pairOps[] = {Op::PsMul,  Op::PsMuls0, Op::PsMuls1, Op::PsMadd,   Op::PsMsub,
                          Op::PsNmadd, Op::PsNmsub, Op::PsMadds0, Op::PsMadds1};
    uint64_t checks = 0;
    for (int scalar = 1; scalar >= 0; --scalar) {
        const Op* ops = scalar ? scalarOps : pairOps;
        const uint32_t nOps = scalar ? 5 : 9;
        for (uint32_t oi = 0; oi < nOps; ++oi) {
            const Op op = ops[oi];
            const bool fused = op != Op::FMulS && op != Op::PsMul && op != Op::PsMuls0 && op != Op::PsMuls1;
            for (int shape = 0; shape < (scalar ? 1 : 3); ++shape) {  // pair frC: both lanes / ps0 / ps1 single
                Builder b(0x80001000u);
                b.NoteCode(0x80001000u);
                const ValueId s0 = b.SingleToDouble(b.Get(GprReg(3)));
                const ValueId s1 = b.SingleToDouble(b.Get(GprReg(4)));
                ValueId c;
                if (scalar) c = s0;
                else if (shape == 0) c = b.MakePair(s0, s1);
                else if (shape == 1) c = b.InsertPs0(b.Get(FprReg(2)), s0);
                else c = b.MakePair(b.Ps0(b.Get(FprReg(2))), s1);
                const ValueId fa = scalar ? b.Ps0(b.Get(FprReg(1))) : b.Get(FprReg(1));
                const ValueId fb = scalar ? b.Ps0(b.Get(FprReg(3))) : b.Get(FprReg(3));
                const ValueId r = b.Emit(op, scalar ? Type::F64 : Type::V128, fa, c, fused ? fb : kNoValue);
                b.Set(FprReg(4), scalar ? b.Dup(r) : r);
                b.Exit(0x80002000u);
                const Function f = b.Finish();
                for (int vi = 0; vi < 2; ++vi) {
                    const TargetRegs t = vi ? Limited(h.target(), 0, 0) : h.target();
                    uint32_t offset;
                    std::string err;
                    if (!h.Compile(f, t, &offset, &err)) {
                        CHECK_MSG(false, "%s %s: %s", name, OpName(op), err.c_str());
                        return;
                    }
#if POYO_HOST_X64
                    constexpr int kProvRuns = 1500;
#else
                    constexpr int kProvRuns = 400;
#endif
                    for (int run = 0; run < kProvRuns; ++run) {
                        State s;
                        poyo_test_ir::RandomState(s, rng);
                        s.fpscr = rng.Below(8);
                        s.gpr[3] = RandomSingleBits(rng);
                        s.gpr[4] = RandomSingleBits(rng);
                        for (int k = 1; k <= 3; ++k) {
                            s.fpr[k].ps0 = RandomF64(rng);
                            s.fpr[k].ps1 = RandomF64(rng);
                        }
                        if (fused && run % 3 == 0) {  // a*1.0 + b on a single even tie, error nonzero (or zero)
                            uint64_t a, c1, bb;
                            TieOperands(rng, a, c1, bb);
                            const uint32_t one = (c1 >> 63) ? 0xBF800000u : 0x3F800000u;
                            s.gpr[3] = s.gpr[4] = one;
                            s.fpr[2].ps0 = s.fpr[2].ps1 = c1;
                            s.fpr[1].ps0 = a;
                            s.fpr[3].ps0 = bb;
                            if (rng.Chance(50)) s.fpr[1].ps1 = a, s.fpr[3].ps1 = bb;
                        }
                        ++checks;
                        std::string diff;
                        if (!DiffNoMem(h, f, offset, s, &diff)) {
                            CHECK_MSG(false, "%s %s shape %d variant %d fpscr %x r3 %08x r4 %08x f1 %016llx:%016llx "
                                      "f2 %016llx:%016llx f3 %016llx:%016llx: %s\n%s",
                                      name, OpName(op), shape, vi, s.fpscr, s.gpr[3], s.gpr[4],
                                      (unsigned long long)s.fpr[1].ps0, (unsigned long long)s.fpr[1].ps1,
                                      (unsigned long long)s.fpr[2].ps0, (unsigned long long)s.fpr[2].ps1,
                                      (unsigned long long)s.fpr[3].ps0, (unsigned long long)s.fpr[3].ps1,
                                      diff.c_str(), Print(f).c_str());
                            return;
                        }
                    }
                }
                h.MaybeReset();
            }
        }
    }
    std::printf("backend fp single provenance %s: %llu cases\n", name, static_cast<unsigned long long>(checks));
}
}  // namespace

TEST(backend_fp_single_provenance) {
    for (const BackendConfig& cfg : BackendConfigs()) SingleProvenance(cfg.options, cfg.name);
}

// Directed tests for:
// 1. Pure-IR FPSCR exception updates for fres / frsqrte / ps_res / ps_rsqrte (matching lower.cpp) across every input
//    class (+0, -0, +-subnormal, +-normal, +-inf, +-QNaN, +-SNaN, fres exponent boundaries 894/895/1148/1149), every
//    initial FX/ZX/VXSQRT combination, every rounding mode and NI=0/1.
// 2. SingleLanes(Op::FRes): single-provenance input skips Force25Bit safely, while double-provenance NaN with nonzero
//    low 29 bits must NOT skip Force25Bit.
// 3. DoubleToSingle fast-path exponent boundaries (0 / +-0.0, double subnormals, 873, 874, 896, 897, 2047).
// 4. AVX 3-op NaN operand order, vblendvpd FSel/PsSel boundaries, and vfmadd213/vfmsub213 with spilled addend `b`.
namespace {

void DirectedFpBoundaries(const BackendOptions& o, const char* name) {
    Harness h(o);
    REQUIRE(h.ok());
    constexpr uint32_t kFx = 1u << 31, kZx = 1u << 26, kVxSqrt = 1u << 9;
    const uint32_t kFpscrFlags[] = {0, kFx, kZx, kVxSqrt, kFx | kZx, kFx | kVxSqrt, kZx | kVxSqrt, kFx | kZx | kVxSqrt};

    auto setFpscrEx = [](Builder& b, ValueId fpscr, ValueId cond, uint32_t flag, uint32_t bit) {
        const ValueId trig = b.AndC(cond, b.ShrI(fpscr, bit));
        return b.Select(trig, b.Or(fpscr, b.ConstI32(kFx | flag)), fpscr);
    };

    // 1. Estimate FPSCR pure-IR lowering (scalar fres, frsqrte; paired ps_res, ps_rsqrte)
    for (int kind = 0; kind < 4; ++kind) {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        const ValueId fpscr = b.Get(Reg::Fpscr);
        if (kind == 0) {  // fres
            const ValueId r = b.FRes(b.Ps0(b.Get(FprReg(1))));
            b.Set(FprReg(2), b.Dup(r));
            const ValueId z = b.CrBit(b.CmpF(r, b.ConstF64Bits(0x7FF0000000000000ull)), 2);
            b.Set(Reg::Fpscr, setFpscrEx(b, fpscr, z, kZx, 26));
        } else if (kind == 1) {  // frsqrte
            const ValueId x = b.Ps0(b.Get(FprReg(1)));
            const ValueId c = b.CmpF(x, b.ConstF64Bits(0));
            ValueId nf = setFpscrEx(b, fpscr, b.CrBit(c, 2), kZx, 26);
            nf = setFpscrEx(b, nf, b.CrBit(c, 0), kVxSqrt, 9);
            b.Set(FprReg(2), b.InsertPs0(b.Get(FprReg(2)), b.FRsqrte(x)));
            b.Set(Reg::Fpscr, nf);
        } else if (kind == 2) {  // ps_res
            const ValueId r = b.Ps(Op::PsRes, b.Get(FprReg(1)));
            b.Set(FprReg(2), r);
            const ValueId pinf = b.ConstF64Bits(0x7FF0000000000000ull);
            const ValueId z = b.Or(b.CrBit(b.CmpF(b.Ps0(r), pinf), 2), b.CrBit(b.CmpF(b.Ps1(r), pinf), 2));
            b.Set(Reg::Fpscr, setFpscrEx(b, fpscr, z, kZx, 26));
        } else {  // ps_rsqrte
            const ValueId pb = b.Get(FprReg(1));
            const ValueId zero = b.ConstF64Bits(0);
            const ValueId c0 = b.CmpF(b.Ps0(pb), zero);
            const ValueId c1 = b.CmpF(b.Ps1(pb), zero);
            ValueId nf = setFpscrEx(b, fpscr, b.Or(b.CrBit(c0, 2), b.CrBit(c1, 2)), kZx, 26);
            nf = setFpscrEx(b, nf, b.Or(b.CrBit(c0, 0), b.CrBit(c1, 0)), kVxSqrt, 9);
            b.Set(FprReg(2), b.Ps(Op::PsRsqrte, pb));
            b.Set(Reg::Fpscr, nf);
        }
        b.Exit(0x80002000u);
        const Function f = b.Finish();
        uint32_t offset;
        std::string err;
        if (!h.Compile(f, h.target(), &offset, &err)) {
            CHECK_MSG(false, "%s kind %d: %s", name, kind, err.c_str());
            return;
        }

        for (uint32_t rm = 0; rm < 8; ++rm) {
            for (uint32_t fl : kFpscrFlags) {
                const uint32_t initFpscr = fl | rm;
                for (uint32_t i = 0; i < kNCoreSpecial; ++i) {
                    const uint32_t jLimit = kind >= 2 ? kNCoreSpecial : 1;
                    for (uint32_t j = 0; j < jLimit; ++j) {
                        State s{};
                        s.fpscr = initFpscr;
                        s.fpr[1].ps0 = kSpecial[i];
                        s.fpr[1].ps1 = kind >= 2 ? kSpecial[j] : 0x3FF0000000000000ull;
                        s.fpr[2].ps0 = 0x123456789ABCDEF0ull;
                        s.fpr[2].ps1 = 0xFEDCBA9876543210ull;
                        const double d0 = BitCast<double>(s.fpr[1].ps0);
                        const double d1 = BitCast<double>(s.fpr[1].ps1);
                        const uint32_t wantFpscr = kind == 0   ? isa::FResFpscr(d0, initFpscr)
                                                   : kind == 1 ? isa::FRsqrteFpscr(d0, initFpscr)
                                                   : kind == 2 ? isa::PsResFpscr({d0, d1}, initFpscr)
                                                               : isa::PsRsqrteFpscr({d0, d1}, initFpscr);
                        State sr;
                        std::string diff;
                        CHECK_MSG(DiffNoMem(h, f, offset, s, &diff, &sr), "%s kind %d: %s", name, kind, diff.c_str());
                        CHECK_EQ(sr.fpscr, wantFpscr);
                    }
                }
            }
        }
        h.MaybeReset();
    }

    // 2. SingleLanes(Op::FRes): double-provenance NaN with bits 28..27 set must NOT skip Force25Bit in FMulS / PsMul.
    for (int singleSrc = 0; singleSrc < 2; ++singleSrc) {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        const ValueId src = singleSrc ? b.SingleToDouble(b.Get(GprReg(3))) : b.Ps0(b.Get(FprReg(1)));
        const ValueId est = b.FRes(src);
        const ValueId r = b.FMulS(b.Ps0(b.Get(FprReg(2))), est);
        b.Set(FprReg(4), b.Dup(r));
        b.Exit(0x80002000u);
        const Function f = b.Finish();
        uint32_t offset;
        std::string err;
        if (!h.Compile(f, h.target(), &offset, &err)) {
            CHECK_MSG(false, "%s fres-mul: %s", name, err.c_str());
            return;
        }
        for (uint32_t i = 0; i < kNCoreSpecial; ++i) {
            const uint64_t x = kSpecial[i];
            for (uint32_t rm = 0; rm < 8; ++rm) {
                State s{};
                s.fpscr = rm;
                s.gpr[3] = static_cast<uint32_t>(x >> 32);
                s.fpr[1].ps0 = x;
                s.fpr[2].ps0 = 0x3FF0000000000000ull;  // 1.0 (non-NaN so frC's NaN wins)
                std::string diff;
                CHECK_MSG(DiffNoMem(h, f, offset, s, &diff), "%s fres-mul: %s", name, diff.c_str());
            }
        }
        h.MaybeReset();
    }

    // 3. DoubleToSingle fast-path exponent boundaries: 0 (+-0, subnormal), 873, 874, 896, 897, 2047 (inf/SNaN/QNaN).
    {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        b.Set(GprReg(3), b.DoubleToSingle(b.Ps0(b.Get(FprReg(1)))));
        b.Exit(0x80002000u);
        const Function f = b.Finish();
        uint32_t offset;
        std::string err;
        if (!h.Compile(f, h.target(), &offset, &err)) {
            CHECK_MSG(false, "%s d2s: %s", name, err.c_str());
            return;
        }
        const uint64_t exps[] = {0, 1, 872, 873, 874, 875, 895, 896, 897, 1023, 1150, 2047};
        const uint64_t fracs[] = {0, 1, 0x0000000020000000ull, 0x0007FFFFFFFFFFFFull, 0x0008000000000000ull,
                                  0x000FFFFFFFFFFFFFull};
        for (uint64_t sign : {uint64_t{0}, uint64_t{1} << 63}) {
            for (uint64_t exp : exps) {
                for (uint64_t frac : fracs) {
                    const uint64_t bits = sign | (exp << 52) | frac;
                    for (uint32_t rm = 0; rm < 8; ++rm) {
                        State s{};
                        s.fpscr = rm;
                        s.fpr[1].ps0 = bits;
                        std::string diff;
                        CHECK_MSG(DiffNoMem(h, f, offset, s, &diff), "%s d2s: %s", name, diff.c_str());
                    }
                }
            }
        }
        h.MaybeReset();
    }

    // 4. EmitFma vfmadd213/vfmsub213 path: register `a`, spilled/StateRemat addend `b` (f3 lives in StateRemat when
    //    only 2 vec regs are available), across ties, NaN operand precedence, all rounding modes and NI=0/1.
    for (Op op : {Op::FMadd, Op::FMsub, Op::FNmadd, Op::FNmsub, Op::FMaddS, Op::FMsubS, Op::FNmaddS, Op::FNmsubS,
                  Op::PsMadd, Op::PsMsub, Op::PsNmadd, Op::PsNmsub}) {
        const bool packed = op >= Op::PsMadd;
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        const ValueId a = packed ? b.Get(FprReg(1)) : b.Ps0(b.Get(FprReg(1)));
        const ValueId c = packed ? b.Get(FprReg(2)) : b.Ps0(b.Get(FprReg(2)));
        const ValueId bb = packed ? b.Get(FprReg(3)) : b.Ps0(b.Get(FprReg(3)));
        const ValueId r = b.Emit(op, packed ? Type::V128 : Type::F64, a, c, bb);
        b.Set(FprReg(4), packed ? r : b.Dup(r));
        b.Exit(0x80002000u);
        const Function f = b.Finish();
        // Force `a` into a register while `b` (3rd live vec) spills to StateRemat -> exercises vfmadd213/vfmsub213.
        const TargetRegs lim = Limited(h.target(), 4, 2);
        uint32_t offset;
        std::string err;
        if (!h.Compile(f, lim, &offset, &err)) {
            CHECK_MSG(false, "%s fma213 %s: %s", name, OpName(op), err.c_str());
            return;
        }
        Rng rng(poyo_test::Seed() + 99 + static_cast<uint32_t>(op));
        for (int run = 0; run < 200; ++run) {
            State s{};
            s.fpscr = static_cast<uint32_t>(run & 7);
            if (run % 2 == 0) {
                uint64_t va, vc, vb;
                TieOperands(rng, va, vc, vb);
                s.fpr[1].ps0 = s.fpr[1].ps1 = va;
                s.fpr[2].ps0 = s.fpr[2].ps1 = vc;
                s.fpr[3].ps0 = s.fpr[3].ps1 = vb;
            } else {
                for (int k = 1; k <= 3; ++k) {
                    s.fpr[k].ps0 = kSpecial[rng.Below(kNCoreSpecial)];
                    s.fpr[k].ps1 = kSpecial[rng.Below(kNCoreSpecial)];
                }
            }
            std::string diff;
            CHECK_MSG(DiffNoMem(h, f, offset, s, &diff), "%s fma213 %s: %s", name, OpName(op), diff.c_str());
        }
        h.MaybeReset();
    }
}

}  // namespace

TEST(backend_fp_estimate_fpscr_and_boundaries) {
    for (const BackendConfig& cfg : BackendConfigs()) DirectedFpBoundaries(cfg.options, cfg.name);
}

// Regression test: keep 13 GPRs live across ops that may touch scratch / call-clobbered registers
// (FMulS force25Scalar, FCtiw/FCtiwz, PsqLoadK W=1 scale=0, PsqLoad/PsqStore cold stubs, Store32 cold stub, Interp).
TEST(backend_fp_psq_all_regs_live) {
    auto run = [](const BackendOptions& o, const char* name) {
        Harness h(o);
        REQUIRE(h.ok());
        h.RandomizeMemory(0x12345u);
        const uint32_t loadAddr = 0x80010000u;
        const uint32_t storeAddr = 0x80020000u;
        h.nat().SetPolicy(storeAddr, 4096, 1);
        h.ref().SetPolicy(storeAddr, 4096, 1);

        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        ValueId live[13];
        for (int i = 0; i < 13; ++i) live[i] = b.Get(GprReg(3 + i));

        // 1. FMulS with non-single RHS (triggers force25Scalar)
        const ValueId f1 = b.Ps0(b.Get(FprReg(1)));
        const ValueId f2 = b.Ps0(b.Get(FprReg(2)));
        const ValueId fm = b.FMulS(f1, f2);
        // 2. FCtiw and FCtiwz
        const ValueId c0 = b.Emit(Op::FCtiw, Type::F64, fm);
        const ValueId c1 = b.Emit(Op::FCtiwz, Type::F64, f2);
        b.Set(FprReg(3), b.Dup(c0));
        b.Set(FprReg(4), b.Dup(c1));
        // 3. PsqLoadK W=1, scale=0, type=u16
        const ValueId plk = b.PsqLoadK(live[0], 1, 5, 0);
        b.Set(FprReg(5), plk);
        // 4. PsqLoad dynamic quantized (GQR in live[1])
        const ValueId pld = b.PsqLoad(live[0], live[1], 1);
        b.Set(FprReg(6), pld);
        // 5. PsqStore dynamic quantized to policy-marked page (hits cold PsqStore stub -> kStubStore*)
        b.PsqStore(live[2], plk, live[1], 1);
        // 6. Store32 to policy-marked page using live[12] (lands in r11/rax/rcx/rdx)
        b.Store32(live[2], live[12]);
        // 7. Interp (non-zero live rax must not clobber the return status check before EndCall)
        b.Interp(0x80001000u, 0x60000000u);

        // Write every live GPR back to r16..r28 so all 13 remain live across every instruction above.
        for (int i = 0; i < 13; ++i) b.Set(GprReg(16 + i), live[i]);
        b.Exit(0x80002000u);

        const Function f = b.Finish();
        State s{};
        s.gpr[3] = loadAddr;
        s.gpr[4] = (5u << 16) | 5u;  // load/store type = u16, scale = 0
        s.gpr[5] = storeAddr;
        for (int i = 3; i < 13; ++i) s.gpr[3 + i] = 0xA5000000u + static_cast<uint32_t>(i * 0x11111u);
        s.fpr[1].ps0 = BitCast<uint64_t>(3.141592653589793);
        s.fpr[2].ps0 = BitCast<uint64_t>(2.718281828459045);

        std::string diff;
        CHECK_MSG(h.Differential(f, h.target(), s, &diff), "%s: %s", name, diff.c_str());
    };
    for (const BackendConfig& cfg : BackendConfigs()) run(cfg.options, cfg.name);
}

TEST(backend_fp_psq_pack_unpack_boundaries) {
    auto run = [](const BackendOptions& o, const char* name) {
        Harness h(o);
        REQUIRE(h.ok());
        // Lowered float PsqLoadK / PsqStoreK ops across normal, denormal, smallest-normal, +/-0, Inf, SNaN, QNaN,
        // and all 8 (NI, RN) FPSCR combinations.
        const uint64_t doubles[] = {
            0x0000000000000000ull, 0x8000000000000000ull,  // +0, -0
            0x3FF0000000000000ull, 0xBFF0000000000000ull,  // +1, -1
            0x380FFFFFE0000000ull, 0x3810000000000000ull,  // just below / at smallest normal single (2^-126)
            0x36A0000000000000ull, 0xB6A0000000000000ull,  // smallest positive/negative single subnormal (2^-149)
            0x7FF0000000000000ull, 0xFFF0000000000000ull,  // +Inf, -Inf
            0x7FF0000000000001ull, 0x7FF8000000000001ull,  // SNaN, QNaN
        };
        const uint32_t singles[] = {
            0x00000000u, 0x80000000u, 0x3F800000u, 0xBF800000u,
            0x00000001u, 0x007FFFFFu, 0x00800000u, 0x7F800000u,
            0x7F800001u, 0x7FC00001u, 0xFF800001u,
        };
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        b.SyncFpEnv(b.Get(Reg::Fpscr));
        const ValueId p1 = b.Get(FprReg(1));
        const ValueId packed64 = b.Emit(Op::PsqPackF64, Type::I64, p1);
        const ValueId packed32 = b.Emit(Op::PsqPackF32, Type::I32, p1);
        b.Store64(b.ConstI32(0x80010000u), packed64);
        b.Store32(b.ConstI32(0x80010008u), packed32);
        const ValueId raw64 = b.Load64(b.ConstI32(0x80010010u));
        const ValueId raw32 = b.Load32(b.ConstI32(0x80010018u));
        b.Set(FprReg(2), b.Emit(Op::PsqUnpackF64, Type::V128, raw64));
        b.Set(FprReg(3), b.Emit(Op::PsqUnpackF32, Type::V128, raw32));
        b.Exit(0x80002000u);
        const Function f = b.Finish();
        uint32_t offset = 0;
        std::string err;
        REQUIRE(h.Compile(f, h.target(), &offset, &err));

        for (uint32_t fpscr = 0; fpscr < 8; ++fpscr) {
            for (size_t i = 0; i < std::size(doubles); ++i) {
                State s{};
                s.fpscr = fpscr;
                s.fpr[1].ps0 = doubles[i];
                s.fpr[1].ps1 = doubles[(i + 3) % std::size(doubles)];
                const uint32_t s0 = Bswap32(singles[i % std::size(singles)]);
                const uint32_t s1 = Bswap32(singles[(i + 5) % std::size(singles)]);
                h.nat().Write(0x80010010u, &s0, 4);
                h.nat().Write(0x80010014u, &s1, 4);
                h.nat().Write(0x80010018u, &s0, 4);
                h.ref().Write(0x80010010u, &s0, 4);
                h.ref().Write(0x80010014u, &s1, 4);
                h.ref().Write(0x80010018u, &s0, 4);
                std::string diff;
                CHECK_MSG(h.DifferentialCompiled(f, offset, s, &diff), "%s fpscr=%u i=%zu: %s", name, fpscr, i,
                          diff.c_str());
            }
        }
    };
    for (const BackendConfig& cfg : BackendConfigs()) run(cfg.options, cfg.name);
}
