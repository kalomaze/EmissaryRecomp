// Host backend: every integer / CR / memory IR op, compiled alone (operands from guest registers or constants,
// under full, scarce and no registers so operands and results land in registers, spill slots and immediates), run
// natively and compared with the IR interpreter over operand tables, across all backend configurations.
#include "harness.h"
#include "backend_exec_support.h"
#include "ir_test_support.h"

#include "ir/builder.h"
#include "ir/passes.h"
#include "ir/print.h"
#include "isa/cr.h"
#include "mem/layout.h"
#include "runtime/jit_abi.h"

#include <bit>
#include <string>
#include <vector>

using namespace poyo;
using namespace poyo::ir;
using namespace poyo_exec;
using poyo_test_ir::Rng;

namespace {

const uint32_t kI32[] = {0,          1,          2,          3,          5,          31,         32,
                         33,         63,         64,         0x7F,       0x80,       0xFF,       0xFFFF,
                         0x8000,     0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFF8000, 0xFFFFFF80,
                         0x12345678, 0x80000001};
constexpr uint32_t kNI32 = sizeof kI32 / sizeof kI32[0];

uint64_t Crv(Rng& rng) {
    switch (rng.Below(4)) {
        case 0: return static_cast<uint64_t>(isa::CrvFromNibble(rng.Below(16)));
        case 1: return static_cast<uint64_t>(int64_t{static_cast<int32_t>(kI32[rng.Below(kNI32)])} -
                                             int64_t{static_cast<int32_t>(kI32[rng.Below(kNI32)])});
        case 2: return uint64_t{kI32[rng.Below(kNI32)]} - uint64_t{kI32[rng.Below(kNI32)]};
        default: return rng.Next();
    }
}

struct OpSpec {
    Op op;
    Type result;
    uint8_t n;
    Type types[3];
    std::vector<uint64_t> imms;
};

std::vector<OpSpec> IntSpecs() {
    const Type I = Type::I32, L = Type::I64;
    std::vector<OpSpec> v;
    for (Op op : {Op::Add, Op::Sub, Op::Mul, Op::MulHS, Op::MulHU, Op::DivS, Op::DivU, Op::And, Op::Or, Op::Xor,
                  Op::AndC, Op::OrC, Op::Nand, Op::Nor, Op::Eqv, Op::Shl, Op::Shr, Op::Sar, Op::Rotl,
                  Op::CarryAdd, Op::CarrySar, Op::OvAdd, Op::OvSub, Op::OvMul, Op::OvDivS, Op::OvDivU})
        v.push_back({op, I, 2, {I, I}, {0}});
    for (Op op : {Op::ShlI, Op::ShrI, Op::SarI, Op::RotlI, Op::CarrySarI})
        v.push_back({op, I, 1, {I}, {0, 1, 7, 16, 31}});
    for (Op op : {Op::Cntlz, Op::Extsb, Op::Extsh, Op::Neg, Op::Not}) v.push_back({op, I, 1, {I}, {0}});
    for (Op op : {Op::Adde, Op::CarryAdde, Op::OvAdde}) v.push_back({op, I, 3, {I, I, I}, {0}});
    v.push_back({Op::CmpS, L, 2, {I, I}, {0}});
    v.push_back({Op::CmpU, L, 2, {I, I}, {0}});
    v.push_back({Op::CrWithSo, L, 2, {L, I}, {0}});
    v.push_back({Op::CrBit, I, 1, {L}, {0, 1, 2, 3}});
    v.push_back({Op::CrFromNibble, L, 1, {I}, {0}});
    v.push_back({Op::CrNibble, I, 1, {L}, {0}});
    v.push_back({Op::CrSetBit, L, 2, {L, I}, {0, 1, 2, 3}});
    v.push_back({Op::Select, I, 3, {I, I, I}, {0}});
    v.push_back({Op::Select, L, 3, {I, L, L}, {0}});
    v.push_back({Op::ZExt, L, 1, {I}, {0}});
    v.push_back({Op::Trunc, I, 1, {L}, {0}});
    return v;
}

Reg OperandReg(Type t, uint32_t k) { return t == Type::I32 ? GprReg(3 + k) : CrReg(3 + k); }

Function BuildOp(const OpSpec& sp, uint64_t imm, uint32_t constMask, const uint64_t consts[3]) {
    Builder b(0x80001000u);
    b.NoteCode(0x80001000u);
    ValueId ops[3] = {kNoValue, kNoValue, kNoValue};
    for (uint32_t k = 0; k < sp.n; ++k) {
        if ((constMask >> k) & 1)
            ops[k] = sp.types[k] == Type::I32 ? b.ConstI32(static_cast<uint32_t>(consts[k])) : b.ConstI64(consts[k]);
        else
            ops[k] = b.Get(OperandReg(sp.types[k], k));
    }
    const ValueId r = b.Emit(sp.op, sp.result, ops[0], ops[1], ops[2], imm);
    if (sp.result == Type::I32) b.Set(GprReg(6), r);
    else b.Set(CrReg(2), r);
    b.Exit(0x80002000u);
    return b.Finish();
}

uint64_t OperandValue(Type t, Rng& rng, uint32_t index, uint32_t k) {
    if (t == Type::I32) return index < kNI32 ? kI32[index] : static_cast<uint32_t>(rng.Next());
    (void)k;
    return Crv(rng);
}

void SetOperand(State& s, Type t, uint32_t k, uint64_t v) {
    if (t == Type::I32) s.gpr[3 + k] = static_cast<uint32_t>(v);
    else s.cr[3 + k] = static_cast<int64_t>(v);
}

// Runs one op over the matrix. Returns false after the first mismatch (reported).
bool RunOp(Harness& h, const OpSpec& sp, const char* fsName, uint64_t seed, bool reduced) {
    Rng rng(seed);
    const TargetRegs full = h.target();
    const TargetRegs variants[3] = {full, Limited(full, 0, 0), Limited(full, 1, 1)};
    const char* vnames[3] = {"full", "none", "one"};
    for (uint64_t imm : sp.imms) {
        for (uint32_t mask = 0; mask < (1u << sp.n); ++mask) {
            const uint32_t constTuples = mask ? 4 : 1;
            for (uint32_t ct = 0; ct < constTuples; ++ct) {
                uint64_t consts[3] = {};
                for (uint32_t k = 0; k < sp.n; ++k)
                    consts[k] = sp.types[k] == Type::I32 ? (rng.Chance(70) ? kI32[rng.Below(kNI32)]
                                                                            : static_cast<uint32_t>(rng.Next()))
                                                         : Crv(rng);
                const Function f = BuildOp(sp, imm, mask, consts);
                for (int vi = 0; vi < 3; ++vi) {
                    uint32_t offset;
                    std::string err;
                    if (!h.Compile(f, variants[vi], &offset, &err)) {
                        CHECK_MSG(false, "%s %s imm %llu mask %u (%s): %s", fsName, OpName(sp.op),
                                  static_cast<unsigned long long>(imm), mask, vnames[vi], err.c_str());
                        return false;
                    }
                    // Inputs: the full table product for the variable operands (first two), else random.
                    uint32_t runs = mask ? 60 : (sp.n == 1 ? kNI32 + 64 : (kNI32 + 4) * (kNI32 + 4));
                    if (reduced) runs = mask ? 8 : (sp.n == 1 ? kNI32 + 8 : 120);
                    for (uint32_t run = 0; run < runs; ++run) {
                        State s;
                        poyo_test_ir::RandomState(s, rng);
                        uint32_t i0 = run % (kNI32 + 4), i1 = run / (kNI32 + 4);
                        for (uint32_t k = 0; k < sp.n; ++k) {
                            uint32_t idx = k == 0 ? i0 : k == 1 ? i1 : rng.Below(kNI32 + 4);
                            if (mask) idx = rng.Below(kNI32 + 8);
                            SetOperand(s, sp.types[k], k, OperandValue(sp.types[k], rng, idx, k));
                        }
                        // carries: mostly 0/1
                        if ((sp.op == Op::Adde || sp.op == Op::CarryAdde || sp.op == Op::OvAdde) && rng.Chance(70))
                            s.gpr[5] = rng.Below(2);
                        std::string diff;
                        if (!h.DifferentialCompiled(f, offset, s, &diff)) {
                            CHECK_MSG(false, "%s %s imm %llu mask %u (%s) a=0x%llx b=0x%llx c=0x%llx: %s\n%s", fsName,
                                      OpName(sp.op), static_cast<unsigned long long>(imm), mask, vnames[vi],
                                      static_cast<unsigned long long>(sp.types[0] == Type::I32 ? s.gpr[3] : s.cr[3]),
                                      static_cast<unsigned long long>(sp.types[1] == Type::I32 ? s.gpr[4] : s.cr[4]),
                                      static_cast<unsigned long long>(s.gpr[5]), diff.c_str(), Print(f).c_str());
                            return false;
                        }
                    }
                }
                h.MaybeReset();
            }
        }
    }
    return true;
}

}  // namespace

TEST(backend_int_ops) {
    // Primary configs: the full matrix; each optional feature alone off (x64): a reduced one.
    int set = 0;
    for (const BackendConfig& cfg : BackendConfigs(true)) {
        Harness h(cfg.options);
        REQUIRE(h.ok());
        uint64_t seed = poyo_test::Seed();
        for (const OpSpec& sp : IntSpecs())
            if (!RunOp(h, sp, cfg.name, ++seed, set >= 2)) return;
        ++set;
    }
}

// --- memory ops

namespace {

const uint32_t kOffsets[] = {0, 1, 2, 3, 4, 7, 0x3C, 0x3D, 0x3E, 0x3F, 0x40, 0x41, 0x7FC, 0xFF8, 0xFF9, 0xFFA, 0xFFB,
                             0xFFC, 0xFFD, 0xFFE, 0xFFF, 0x1000, 0x1001, 0x1FF8};

Function BuildMem(Op op, uint32_t constMask, uint32_t addrConst, uint64_t valConst) {
    Builder b(0x80001000u);
    b.NoteCode(0x80001000u);
    const ValueId a = (constMask & 1) ? b.ConstI32(addrConst) : b.Get(GprReg(3));
    const bool wide = op == Op::Store64 || op == Op::Load64;
    switch (op) {
        case Op::Load8: case Op::Load16: case Op::Load16S: case Op::Load32: case Op::LoadRev16: case Op::LoadRev32:
            b.Set(GprReg(6), b.Emit(op, Type::I32, a));
            break;
        case Op::Load64: b.Set(CrReg(2), b.Emit(op, Type::I64, a)); break;
        case Op::Dcbz: case Op::Icbi: case Op::DcbFlush: b.Emit(op, Type::None, a); break;
        default: {
            const ValueId v = (constMask & 2) ? (wide ? b.ConstI64(valConst) : b.ConstI32(static_cast<uint32_t>(valConst)))
                                              : (wide ? b.Get(CrReg(3)) : b.Get(GprReg(4)));
            b.Emit(op, Type::None, a, v);
            break;
        }
    }
    b.Exit(0x80002000u);
    return b.Finish();
}

bool RunMem(Harness& h, Op op, const char* fsName, uint64_t seed, bool policy) {
    Rng rng(seed);
    const TargetRegs full = h.target();
    const TargetRegs variants[3] = {full, Limited(full, 0, 0), Limited(full, 1, 1)};
    const bool isStore = op != Op::Load8 && op != Op::Load16 && op != Op::Load16S && op != Op::Load32 &&
                         op != Op::Load64 && op != Op::LoadRev16 && op != Op::LoadRev32;
    const uint32_t nMasks = isStore && op != Op::Dcbz && op != Op::Icbi && op != Op::DcbFlush ? 4 : 2;
    if (policy) {  // the page after kMemBase's goes to the slow path
        h.nat().SetPolicy(poyo_test_ir::kMemBase + 0x1000, 0x1000, layout::kPolicySlow);
        h.ref().SetPolicy(poyo_test_ir::kMemBase + 0x1000, 0x1000, layout::kPolicySlow);
    }
    bool ok = true;
    for (uint32_t mask = 0; mask < nMasks && ok; ++mask) {
        for (uint32_t ci = 0; ci < (mask ? 8u : 1u) && ok; ++ci) {
            const uint32_t addrConst = poyo_test_ir::kMemBase + kOffsets[rng.Below(sizeof kOffsets / 4)];
            const uint64_t valConst = rng.Chance(50) ? kI32[rng.Below(kNI32)] : rng.Next();
            const Function f = BuildMem(op, mask, addrConst, valConst);
            for (int vi = 0; vi < 3 && ok; ++vi) {
                uint32_t offset;
                std::string err;
                if (!h.Compile(f, variants[vi], &offset, &err)) {
                    CHECK_MSG(false, "%s %s: %s", fsName, OpName(op), err.c_str());
                    ok = false;
                    break;
                }
                for (uint32_t run = 0; run < 48 && ok; ++run) {
                    State s;
                    poyo_test_ir::RandomState(s, rng);
                    s.gpr[3] = poyo_test_ir::kMemBase + kOffsets[run % (sizeof kOffsets / 4)];
                    if (rng.Chance(20)) s.gpr[3] = (s.gpr[3] & 0x3FFFFFFF) | (rng.Chance(50) ? 0xC0000000u : 0);
                    s.gpr[4] = rng.Chance(50) ? kI32[rng.Below(kNI32)] : static_cast<uint32_t>(rng.Next());
                    s.cr[3] = static_cast<int64_t>(rng.Next());
                    std::string diff;
                    if (!h.DifferentialCompiled(f, offset, s, &diff, rng.Next() | 1)) {
                        CHECK_MSG(false, "%s %s%s mask %u variant %d addr 0x%08x: %s\n%s", fsName, OpName(op),
                                  policy ? " (policy)" : "", mask, vi, (mask & 1) ? addrConst : s.gpr[3],
                                  diff.c_str(), Print(f).c_str());
                        ok = false;
                    }
                }
            }
            h.MaybeReset();
        }
    }
    if (policy) {
        h.nat().ClearPolicy(poyo_test_ir::kMemBase + 0x1000, 0x1000, layout::kPolicySlow);
        h.ref().ClearPolicy(poyo_test_ir::kMemBase + 0x1000, 0x1000, layout::kPolicySlow);
    }
    return ok;
}

}  // namespace

TEST(backend_memory_ops) {
    for (const BackendConfig& cfg : BackendConfigs()) {
        Harness h(cfg.options);
        REQUIRE(h.ok());
        uint64_t seed = poyo_test::Seed() + 100;
        for (Op op : {Op::Load8, Op::Load16, Op::Load16S, Op::Load32, Op::Load64, Op::LoadRev16, Op::LoadRev32,
                      Op::Store8, Op::Store16, Op::Store32, Op::Store64, Op::StoreRev16, Op::StoreRev32, Op::Dcbz,
                      Op::Icbi, Op::DcbFlush})
            for (bool policy : {false, true})
                if (!RunMem(h, op, cfg.name, ++seed, policy)) return;
    }
}

// A store crossing the window's end wraps (last < first): must take the slow path, even with a zero policy byte on
// the last page (forced here; real non-RAM pages always have kPolicySlow).
TEST(backend_store_at_window_end) {
    Harness h;
    REQUIRE(h.ok());
    Rng rng(poyo_test::Seed() + 555);
    uint8_t* policy[2] = {h.nat().PolicyMap() + 0x3FFFF, h.ref().PolicyMap() + 0x3FFFF};
    const uint8_t saved = *policy[0];
    for (int config = 0; config < 2; ++config) {
        *policy[0] = *policy[1] = config ? 0 : saved;
        for (Op op : {Op::Store16, Op::Store32, Op::Store64}) {
            const Function f = BuildMem(op, 0, 0, 0);
            uint32_t offset = 0;
            std::string err;
            REQUIRE(h.Compile(f, h.target(), &offset, &err));
            const uint32_t size = op == Op::Store16 ? 2 : op == Op::Store32 ? 4 : 8;
            std::vector<uint32_t> addrs;
            for (uint32_t k = 1; k < size; ++k) addrs.push_back(0xC0000000u - k);  // wraps
            addrs.push_back(0x40000000u - size + 1);                               // physical view: wraps too
            if (config == 0) {
                addrs.push_back(0xBFFFF000u);
                addrs.push_back(0xBFFFEFFEu);
            }
            for (uint32_t a : addrs) {
                if (config == 1 && ((a & layout::kWindowMask) + size - 1) <= layout::kWindowMask) continue;
                State s;
                poyo_test_ir::RandomState(s, rng);
                s.gpr[3] = a;
                s.gpr[4] = 0xA1B2C3D4u;
                s.cr[3] = 0x1122334455667788ll;
                std::string diff;
                if (!h.DifferentialCompiled(f, offset, s, &diff, rng.Next() | 1)) {
                    *policy[0] = *policy[1] = saved;
                    CHECK_MSG(false, "%s at %08x: %s", OpName(op), a, diff.c_str());
                    return;
                }
                CHECK_MSG(h.natSlowStores == 1u, "%s at %08x: %u slow stores", OpName(op), a, h.natSlowStores);
            }
        }
    }
    *policy[0] = *policy[1] = saved;
}

// CallHelper (MfSpr / MtSpr / MfTbl / MfTbu) with operands and results in every location.
TEST(backend_call_helper) {
    Harness h;
    REQUIRE(h.ok());
    Rng rng(poyo_test::Seed() + 7);
    for (int vi = 0; vi < 3; ++vi) {
        const TargetRegs t = vi == 0 ? h.target() : Limited(h.target(), static_cast<uint32_t>(vi - 1), 1);
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        const ValueId keep = b.Add(b.Get(GprReg(3)), b.Get(GprReg(4)));  // lives across the calls
        b.CallHelper(HelperId::MtSpr, 272, b.Get(GprReg(5)));
        const ValueId x = b.CallHelper(HelperId::MfSpr, 273);
        const ValueId tbl = b.CallHelper(HelperId::MfTbl, 0);
        const ValueId tbu = b.CallHelper(HelperId::MfTbu, 0);
        b.Set(GprReg(6), b.Xor(b.Xor(x, keep), b.Add(tbl, tbu)));
        b.Set(GprReg(7), b.CallHelper(HelperId::MfSpr, 272));
        b.Exit(0x80002000u);
        const Function f = b.Finish();
        for (int run = 0; run < 50; ++run) {
            State s;
            poyo_test_ir::RandomState(s, rng);
            s.spr[273] = static_cast<uint32_t>(rng.Next());
            std::string diff;
            if (!h.Differential(f, t, s, &diff)) {
                CHECK_MSG(false, "variant %d: %s\n%s", vi, diff.c_str(), Print(f).c_str());
                return;
            }
        }
    }
}

// Grouped stores (ir.h StoreGuard / GStore*): native == IR interpreter for bases aligned, unaligned, crossing 64-byte
// blocks and pages, in MEM1's mirrors and the other views, and wrapping at the window's end, with policy bytes on
// either page, under register pressure. Slow-path stores must reach the Bus in the same order with the same bytes as the reference's
// plain stores (when a guard fails every member takes the complete store, in program order).
namespace {

struct LoggedStore {
    uint32_t address, size;
    uint8_t first;
};
std::vector<LoggedStore> g_natLog, g_refLog;

void LoggingSlowStore(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
    auto* u = static_cast<Harness::BusUser*>(user);
    (u->native ? g_natLog : g_refLog).push_back({address, size, bytes[0]});
    if (u->native) ++u->h->natSlowStores;
    else ++u->h->refSlowStores;
    GuestMemory::SlowStoreRaw(u->m, address, bytes, size);
}

}  // namespace

TEST(backend_grouped_stores) {
    for (const BackendConfig& cfg : BackendConfigs()) {
        Harness h(cfg.options);
        REQUIRE(h.ok());
        auto* const natSlow = h.natBus().slowStore;
        auto* const refSlow = h.refBus().slowStore;
        h.natBus().slowStore = h.refBus().slowStore = &LoggingSlowStore;
        Rng rng(poyo_test::Seed() + 4242);
        const uint32_t kB = poyo_test_ir::kMemBase;
        const uint32_t bases[] = {kB + 0x100,        kB + 0x101,          kB + 0x102,  kB + 0x103,  kB + 0x13E,
                                  kB + 0xF00,        kB + 0xFF0,          kB + 0xFFD,  kB + 0xFFE,  kB + 0x40,
                                  kB + 0x02000F80u,  kB & 0x3FFFFFFFu,    (kB & 0x3FFFFFFFu) | 0xC0000000u,
                                  0xFFFFFFF0u,       0xFFFFFFFCu,         0x3FFFFFF8u, 0xBFFFFF00u};
        const TargetRegs full = h.target();
        const TargetRegs variants[3] = {full, Limited(full, 2, 2), Limited(full, 0, 0)};
        int failures = 0;
        for (int shape = 0; shape < poyo_test_ir::kGroupedStoreShapes && !failures; ++shape) {
            const Function f = poyo_test_ir::GroupedStoreFunction(shape);
            for (int vi = 0; vi < 3 && !failures; ++vi) {
                uint32_t offset;
                std::string err;
                if (!h.Compile(f, variants[vi], &offset, &err)) {
                    CHECK_MSG(false, "%s shape %d variant %d: %s", cfg.name, shape, vi, err.c_str());
                    ++failures;
                    break;
                }
                for (int config = 0; config < 3 && !failures; ++config) {
                    for (GuestMemory* m : {&h.nat(), &h.ref()}) {
                        if (config == 1) m->SetPolicy(kB, 0x1000, layout::kPolicyCode);
                        if (config == 2) m->SetPolicy(kB + 0x1000, 0x1000, layout::kPolicySlow);
                    }
                    for (uint32_t base : bases) {
                        State s;
                        poyo_test_ir::RandomState(s, rng);
                        s.gpr[3] = base;
                        s.gpr[4] = kB + 0x800 + (base & 3);
                        g_natLog.clear();
                        g_refLog.clear();
                        std::string diff;
                        bool ok = h.DifferentialCompiled(f, offset, s, &diff, rng.Next() | 1);
                        if (ok && g_natLog.size() != g_refLog.size()) {
                            ok = false;
                            diff = "slow-store logs differ in length";
                        }
                        for (size_t k = 0; ok && k < g_natLog.size(); ++k)
                            if (g_natLog[k].address != g_refLog[k].address || g_natLog[k].size != g_refLog[k].size ||
                                g_natLog[k].first != g_refLog[k].first) {
                                ok = false;
                                diff = "slow store " + std::to_string(k) + " differs";
                            }
                        if (!ok) {
                            CHECK_MSG(false, "%s shape %d variant %d policy %d base 0x%08x: %s\n%s", cfg.name, shape, vi,
                                      config, base, diff.c_str(), Print(f).c_str());
                            ++failures;
                            break;
                        }
                    }
                    for (GuestMemory* m : {&h.nat(), &h.ref()})
                        m->ClearPolicy(kB, 0x2000, layout::kPolicyCode | layout::kPolicySlow);
                }
                h.MaybeReset();
            }
        }
        h.natBus().slowStore = natSlow;
        h.refBus().slowStore = refSlow;
    }
}

TEST(backend_tier1_ops_and_grouped_loads) {
    Harness h;
    REQUIRE(h.ok());
    Rng rng(poyo_test::Seed() + 7331);
    const TargetRegs full = h.target();
    const TargetRegs variants[2] = {full, Limited(full, 0, 0)};

    // 1. Ubfx and Bfi across byte/halfword/general bitfield geometries + And(0xFF/0xFFFF) movzx lowering.
    {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        const ValueId r3 = b.Get(GprReg(3));
        const ValueId r4 = b.Get(GprReg(4));
        const std::pair<uint32_t, uint32_t> fields[] = {{0, 1}, {0, 8}, {0, 16}, {8, 8}, {16, 16}, {31, 1}, {5, 19}, {1, 31}};
        ValueId acc = b.And(r3, b.ConstI32(0xFFu));
        acc = b.Xor(acc, b.And(r4, b.ConstI32(0xFFFFu)));
        ValueId dst = r4;
        for (auto [lsb, width] : fields) {
            const ValueId ex = b.Ubfx(r3, lsb, width);
            acc = b.Xor(acc, ex);
            dst = b.Bfi(dst, ex, lsb, width);
        }
        b.Set(GprReg(5), acc);
        b.Set(GprReg(6), dst);
        b.Exit(0x80002000u);
        const Function f = b.Finish();
        for (const TargetRegs& t : variants) {
            for (int run = 0; run < 40; ++run) {
                State s;
                poyo_test_ir::RandomState(s, rng);
                std::string diff;
                if (!h.Differential(f, t, s, &diff)) {
                    CHECK_MSG(false, "ubfx/bfi: %s\n%s", diff.c_str(), Print(f).c_str());
                    return;
                }
            }
        }
    }

    // 2. LoadGuard + GLoad* (including GLoadRev64) + GStore64/GStoreRev64 across normal, unaligned, page-crossing,
    //    and 0x3FFFFFFC/0xFFFFFFFC window wraparound addresses!
    {
        Builder b(0x80001000u);
        b.NoteCode(0x80001000u);
        const ValueId src = b.Get(GprReg(3));
        const ValueId dst = b.Get(GprReg(4));
        const ValueId w0 = b.Load32(src);
        const ValueId w1 = b.Load32(b.Add(src, b.ConstI32(4)));
        const ValueId w2 = b.Load16(b.Add(src, b.ConstI32(8)));
        const ValueId w3 = b.Load16S(b.Add(src, b.ConstI32(10)));
        const ValueId w4 = b.Load8(b.Add(src, b.ConstI32(12)));
        const ValueId w5 = b.Load64(b.Add(src, b.ConstI32(16)));
        b.Set(GprReg(5), b.Xor(b.Add(w2, w3), b.Add(w4, b.Trunc(w5))));
        b.Store32(dst, w0);
        b.Store32(b.Add(dst, b.ConstI32(4)), w1);
        b.Store32(b.Add(dst, b.ConstI32(8)), b.ConstI32(0x11223344u));
        b.Store32(b.Add(dst, b.ConstI32(12)), b.ConstI32(0x55667788u));
        b.Exit(0x80002000u);
        Function f = b.Finish();
        ir::RunDefaultPasses(f);
        CHECK_EQ(poyo_test_ir::CountOp(f, Op::LoadGuard), 1u);
        CHECK_EQ(poyo_test_ir::CountOpGuarded(f, Op::LoadRev64, true), 1u);
        CHECK_EQ(poyo_test_ir::CountOpGuarded(f, Op::StoreRev64, true), 1u);
        CHECK_EQ(poyo_test_ir::CountOpGuarded(f, Op::Store64, true), 1u);

        const uint32_t kB = poyo_test_ir::kMemBase;
        const uint32_t srcBases[] = {kB + 0x100, kB + 0x101, kB + 0xFF8, 0x3FFFFFF8u, 0x3FFFFFFCu, 0xFFFFFFFCu};
        const uint32_t dstBases[] = {kB + 0x200, kB + 0x203, kB + 0xFF8, 0x3FFFFFF8u};
        for (const TargetRegs& t : variants) {
            for (uint32_t sb : srcBases) {
                for (uint32_t db : dstBases) {
                    State s;
                    poyo_test_ir::RandomState(s, rng);
                    s.gpr[3] = sb;
                    s.gpr[4] = db;
                    std::string diff;
                    if (!h.Differential(f, t, s, &diff, rng.Next() | 1)) {
                        CHECK_MSG(false, "grouped loads/stores src=0x%08x dst=0x%08x: %s\n%s", sb, db, diff.c_str(),
                                  Print(f).c_str());
                        return;
                    }
                }
            }
        }
    }

    // 3. Fused CmpF/PsCmp1 branches (all 4 CR bits incl. EQ/LT/GT/UN on NaN and +-0.0), And->CmpS(0) test branch,
    //    and NaN-oblivious SingleToDouble on SNaN inputs.
    {
        const uint64_t vals[] = {0x0000000000000000ull, 0x8000000000000000ull, 0x3FF0000000000000ull,
                                 0xBFF0000000000000ull, 0x7FF8000000000001ull, 0x7FF0000000000001ull};
        for (uint32_t crBit = 0; crBit < 4; ++crBit) {
            Builder b(0x80001000u);
            b.NoteCode(0x80001000u);
            const BlockId bt = b.NewBlock(0x80001004u), bf = b.NewBlock(0x80001008u);
            const ValueId s0 = b.SingleToDouble(b.Get(GprReg(3)));  // NaN-oblivious: flows into FAddS -> CmpF
            const ValueId a = b.FAddS(s0, b.Ps0(b.Get(FprReg(1))));
            const ValueId cmp = b.CmpF(a, b.Ps0(b.Get(FprReg(2))));
            b.Branch(b.CrBit(cmp, crBit), bt, bf);
            b.Seal(bt);
            b.Seal(bf);
            b.SetInsertBlock(bt);
            b.Set(GprReg(5), b.ConstI32(11));
            b.Exit(0x80002000u);
            b.SetInsertBlock(bf);
            b.Set(GprReg(5), b.ConstI32(22));
            b.Exit(0x80002004u);
            Function f = b.Finish();
            ir::RunDefaultPasses(f);
            for (const TargetRegs& t : variants) {
                for (uint64_t va : vals) {
                    for (uint64_t vb : vals) {
                        State s{};
                        s.gpr[3] = (va == 0x7FF0000000000001ull) ? 0x7F800001u : 0x3F800000u;
                        s.fpr[1].ps0 = va;
                        s.fpr[2].ps0 = vb;
                        std::string diff;
                        if (!h.Differential(f, t, s, &diff)) {
                            CHECK_MSG(false, "fused CmpF bit=%u: %s\n%s", crBit, diff.c_str(), Print(f).c_str());
                            return;
                        }
                    }
                }
            }
        }
    }
}
