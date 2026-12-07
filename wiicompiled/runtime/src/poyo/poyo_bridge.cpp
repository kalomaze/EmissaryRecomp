// MKW_POYO: the runtime on Poyo (poyo_bridge.h). The engine, the guest threads' States, the register copies
// between a State and the natives' CpuContext, the natives as hooks, the main loop's mid-function hooks, the MMIO
// store path, and the boot image.
#include "poyo_bridge.h"

#include "abi_bridge.h"
#include "axfx_async.h"
#include "brawl_dirty_memory.h"
#include "brawl_online_core.h"
#include "brawl_online_ipc.h"
#include "brawl_rollback.h"
#include "det_clock.h"
#include "fault_report.h"
#include "hle/gx/gx_internal.h"
#include "memory.h"
#include "memory_access.h"
#include "runtime_config.h"
#include "runtime_log.h"
#include "system_bridge.h"

#include "isa/cr.h"
#include "loader/loader.h"
#include "mem/guest_memory.h"
#include "mem/layout.h"
#include "poyo/engine.h"
#include "poyo/state.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

extern "C" void GX_HLE_FIFO_Write32(uint32_t val);
extern "C" void GX_HLE_FIFO_Write16(uint16_t val);
extern "C" void GX_HLE_FIFO_Write8(uint8_t val);
extern "C" void GX_HLE_FIFO_WriteBurst(const uint8_t* data, uint32_t sizeBytes);
extern "C" void BrawlGecko_CodeHandler(CpuContext* ctx);
extern "C" bool BrawlMtx_PoyoPSMTXCopy(uint32_t srcAddr, uint32_t dstAddr, uint32_t gqr0);
extern "C" bool BrawlMtx_PoyoPSMTXConcat(uint32_t aAddr, uint32_t bAddr, uint32_t abAddr, uint32_t gqr0);
extern "C" bool BrawlMtx_PoyoPSMTXConcatArray(uint32_t aAddr, uint32_t srcAddr, uint32_t dstAddr, uint32_t count,
                                              uint32_t r13, uint32_t gqr0);
extern "C" bool BrawlMtx_PoyoPSMTXInverse(uint32_t srcAddr, uint32_t invAddr, uint32_t gqr0, uint32_t* outR3);
extern "C" bool PoyoTryLockMutex(uint32_t mutexPtr);
extern "C" bool PoyoTryUnlockMutex(uint32_t mutexPtr);
extern "C" void G3dCalc_CalcSkinning(CpuContext* ctx);
extern "C" void G3dCalc_CalcViewLC(CpuContext* ctx);
extern "C" bool G3dCalc_PoyoKeyFVS32(uint32_t r2, uint32_t track, double frame, const uint32_t* gqr, double* outF1);
extern "C" bool G3dCalc_PoyoKeyFVS48(uint32_t r2, uint32_t track, double frame, const uint32_t* gqr, double* outF1);
extern "C" bool G3dCalc_PoyoKeyFVS96(uint32_t r2, uint32_t track, double frame, const uint32_t* gqr, double* outF1);
extern "C" bool G3dCalc_PoyoCameraMtx(uint32_t handle, uint32_t out, uint32_t gqr0, uint32_t* outR3);
extern "C" bool G3dCalc_TryMtx44Copy(CpuContext* ctx);
extern "C" bool G3dCalc_TryLightSettingCopy(CpuContext* ctx);
extern "C" bool G3dCalc_TryMemcpy(CpuContext* ctx);
extern "C" bool G3dCalc_TryEnvTexMtx(CpuContext* ctx);
extern "C" bool GameNat_TryQsFromMatrix(CpuContext* ctx);
extern "C" bool GameNat_TryQsSetMul(CpuContext* ctx);
extern "C" bool GameNat_TryQsToMatrix(CpuContext* ctx);
extern "C" bool GameNat_TrySyncModelSpace(CpuContext* ctx);
extern "C" bool GameNat_TryIeeeSqrt(CpuContext* ctx);
extern "C" bool GameNat_TryQsSetInverse(CpuContext* ctx);
extern "C" bool GameNat_TryQsMulInverseMul(CpuContext* ctx);
extern "C" bool GameNat_TryMtScale(CpuContext* ctx);
void BrawlModulesFixKnownModBugs(uint32_t header);  // hle/brawl_modules.cpp

static_assert(MemoryInline::kLeanPolicyOffset == poyo::layout::kPolicyOffset, "memory_access.h: Poyo's policy map");
static_assert(MemoryInline::kLeanDirtyOffset == poyo::layout::kDirtyOffset, "memory_access.h: Poyo's dirty map");
static_assert(MemoryInline::kLeanPolicyShift == poyo::layout::kPolicyShift);
static_assert(poyo::layout::kPolicyCode == 2u, "brawl_dirty_memory.h assumes kPolicyCode == 2");
static_assert(PoyoBridge::kArchStateBytes == offsetof(poyo::State, scratch));

namespace PoyoBridge {
namespace {

using poyo::State;

std::unique_ptr<poyo::Engine> g_engine;
poyo::GuestMemory* g_memory = nullptr;

uint32_t EnvU32(const char* name, uint32_t fallback) {
    const char* text = std::getenv(name);
    return text != nullptr && *text != '\0' ? static_cast<uint32_t>(std::strtoul(text, nullptr, 0)) : fallback;
}

[[noreturn]] void Fatal(const std::string& what, const char* artifactReason = "poyo_fatal",
                        const uint32_t* targetPc = nullptr) {
    std::fprintf(stderr, "[poyo] fatal: %s\n", what.c_str());
    std::fflush(stderr);
    RuntimeCrash::WriteCrashArtifacts(artifactReason, what, targetPc);
    ShowRuntimeFatalPopup("Poyo", what);
    MarkFatalErrorReported();
    SetRuntimeExitCode(EXIT_FAILURE);
    std::_Exit(EXIT_FAILURE);
}

// ---- States
// Each fiber / thread State is wrapped in FiberContext so cooperative guest fibers carry their own hook-nesting and
// bypass/wrap flags across SwitchToThread (preventing fiber-to-fiber bleed and OSExitThread leaks) with zero hook overhead.
struct FiberContext {
    State state;
    uint32_t hookDepth = 0;
    uint32_t bypass = 0;
    uint32_t wrapping = 0;
};
static_assert(offsetof(FiberContext, state) == 0);

std::unique_ptr<FiberContext> NewOwnedState() {
    auto fc = std::make_unique<FiberContext>();
    fc->state.msr = 0x0000B032u;  // what the boot leaves: FP, ME, IR/DR on (no guest code reads it before OSInit)
    return fc;
}

// The State the running guest thread's registers live in: its fiber's (fiber_manager.cpp), the innermost hook's
// (a native's guest calls use the registers that hook handed over), or the host thread's own (RAII-owned so
// exiting host threads never leak their State).
thread_local std::unique_ptr<FiberContext> t_threadState;
thread_local State* t_current = nullptr;
thread_local uint32_t t_hookDepth = 0;
thread_local uint32_t t_bypass = 0;
thread_local uint32_t t_wrapping = 0;
thread_local uint64_t t_guestCallEpoch = 0;
thread_local uint32_t t_inNonReentrant = 0;

struct NonReentrantScope {
    NonReentrantScope() noexcept { ++t_inNonReentrant; }
    ~NonReentrantScope() noexcept { --t_inNonReentrant; }
};

State* Current() {
    if (t_current == nullptr) {
        if (!t_threadState) t_threadState = NewOwnedState();
        t_current = &t_threadState->state;  // this host thread's (the main thread before any fiber, a callback thread)
    }
    return t_current;
}

// States for calls with a register file of their own (CallGuest with a context that is not the persistent one),
// reused by depth and freed automatically when the host thread exits.
thread_local std::vector<std::unique_ptr<FiberContext>> t_tempStates;
thread_local size_t t_tempDepth = 0;

// ---- registers
void ToContext(const State& s, CpuContext& c) {
    std::memcpy(c.gpr, s.gpr, sizeof c.gpr);
    for (int i = 0; i < 8; ++i) c.crv[i] = PpcCrvFromNibble(poyo::isa::CrvNibble(s.cr[i]));
    c.lr = s.lr;
    c.ctr = s.ctr;
    c.xer = poyo::GetXer(s);
    c.fpscr = s.fpscr;
    c.pc = s.pc;
    for (int i = 0; i < 32; ++i) c.fpr[i].raw = s.fpr[i].ps0;
    std::memcpy(c.gqr, s.gqr, sizeof c.gqr);
    c.hid0 = s.spr[poyo::spr::kHid0];
    c.hid1 = s.spr[poyo::spr::kHid1];
    c.hid2 = s.spr[poyo::spr::kHid2];
    c.srr0 = s.srr0;
    c.srr1 = s.srr1;
    c.msr = s.msr;
}

// What the context changed goes to the State; what it could not hold (ps1, the exact CR value of an unchanged field)
// stays. `Fresh`: a State with nothing of its own yet (ps1 = ps0, as a single-precision load leaves it).
// `SavedCrv`: fast variant used by ~HookScope that skips the 8-field CR decode whenever `c.crv` was untouched since
// ToContext (which set entryCrv[i] = PpcCrvFromNibble(CrvNibble(s.cr[i]))).
template <bool Fresh, bool SavedCrv>
void FromContextImpl(const CpuContext& c, State& s, const uint64_t* entryCrv = nullptr) {
    std::memcpy(s.gpr, c.gpr, sizeof s.gpr);
    if constexpr (SavedCrv) {
        if (std::memcmp(c.crv, entryCrv, 8 * sizeof(uint64_t)) != 0) [[unlikely]] {
            for (int i = 0; i < 8; ++i) {
                if (c.crv[i] == entryCrv[i]) continue;
                const uint32_t nibble = PpcCrvNibble(c.crv[i]);
                if (nibble != poyo::isa::CrvNibble(s.cr[i])) s.cr[i] = poyo::isa::CrvFromNibble(nibble);
            }
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            const uint32_t nibble = PpcCrvNibble(c.crv[i]);
            if constexpr (Fresh) {
                s.cr[i] = poyo::isa::CrvFromNibble(nibble);
            } else {
                if (nibble != poyo::isa::CrvNibble(s.cr[i])) s.cr[i] = poyo::isa::CrvFromNibble(nibble);
            }
        }
    }
    s.lr = c.lr;
    s.ctr = c.ctr;
    if constexpr (Fresh) {
        poyo::SetXer(s, c.xer);
    } else if (c.xer != poyo::GetXer(s)) [[unlikely]] {
        poyo::SetXer(s, c.xer);
    }
    s.fpscr = c.fpscr;
    for (int i = 0; i < 32; ++i) {
        if constexpr (Fresh) {
            s.fpr[i].ps0 = s.fpr[i].ps1 = c.fpr[i].raw;
        } else {
            s.fpr[i].ps0 = c.fpr[i].raw;
        }
    }
    std::memcpy(s.gqr, c.gqr, sizeof s.gqr);
    s.spr[poyo::spr::kHid0] = c.hid0;
    s.spr[poyo::spr::kHid1] = c.hid1;
    s.spr[poyo::spr::kHid2] = c.hid2;
    s.srr0 = c.srr0;
    s.srr1 = c.srr1;
    s.msr = c.msr;
}

inline void FromContextWithSavedCrv(const CpuContext& c, State& s, const uint64_t (&entryCrv)[8]) {
    FromContextImpl<false, true>(c, s, entryCrv);
}

inline void FromContext(const CpuContext& c, State& s, bool fresh) {
    if (fresh) FromContextImpl<true, false>(c, s);
    else FromContextImpl<false, false>(c, s);
}

const char* ExitName(poyo::ExitKind kind) {
    switch (kind) {
    case poyo::ExitKind::Returned: return "returned";
    case poyo::ExitKind::Syscall: return "sc";
    case poyo::ExitKind::Rfi: return "rfi";
    case poyo::ExitKind::Trap: return "trap";
    case poyo::ExitKind::Invalid: return "invalid instruction";
    case poyo::ExitKind::HookExit: return "hook exit";
    case poyo::ExitKind::Stopped: return "stopped";
    case poyo::ExitKind::Idle: return "idle";                      // EngineOptions::idleExit (not used here)
    case poyo::ExitKind::FpUnavailable: return "fp unavailable";  // EngineOptions::fpUnavailable (not used here)
    }
    return "?";
}

thread_local bool t_deferCodeInv = false;
thread_local std::vector<std::pair<uint32_t, uint32_t>> t_deferredInv;

void FlushDeferredInvalidations() noexcept {
    if (t_deferredInv.empty() || !g_engine) return;
    if (t_deferredInv.size() > 1) {
        std::sort(t_deferredInv.begin(), t_deferredInv.end());
        size_t w = 0;
        for (size_t i = 0; i < t_deferredInv.size(); ++i) {
            const uint32_t addr = t_deferredInv[i].first;
            const uint64_t end = uint64_t{addr} + t_deferredInv[i].second;
            if (w > 0) {
                const uint32_t prevAddr = t_deferredInv[w - 1].first;
                const uint64_t prevEnd = uint64_t{prevAddr} + t_deferredInv[w - 1].second;
                if (addr <= prevEnd) {
                    if (end > prevEnd) t_deferredInv[w - 1].second = static_cast<uint32_t>(end - prevAddr);
                    continue;
                }
            }
            t_deferredInv[w++] = t_deferredInv[i];
        }
        t_deferredInv.resize(w);
    }
    for (const auto& [addr, sz] : t_deferredInv) g_engine->InvalidateIfChanged(addr, sz);
    t_deferredInv.clear();
}

// Runs from `pc` until the activation ends; `call`: as a function call (lr = the engine's sentinel). An `sc` (the
// SDK's PPCHalt/OSSystemCall paths) goes on after the instruction, as the runtime's OSSystemCall helper did.
poyo::RunResult Drive(State& s, uint32_t pc, bool call) {
    FlushDeferredInvalidations();
    poyo::RunResult r = call ? g_engine->Call(s, pc) : g_engine->Run(s, pc);
    while (r.kind == poyo::ExitKind::Syscall) {
        s.gpr[3] = 0;
        r = g_engine->Run(s, s.pc);
    }
    return r;
}

[[noreturn]] void GuestExitFatal(const State& s, uint32_t entry, poyo::ExitKind kind) {
    // Sync live Poyo registers into the persistent CpuContext so SystemBridge / crash_poyo_exit.txt see exact state.
    CpuContext& cpu = GetPersistentCpuContext();
    ToContext(s, cpu);
    g_currentCpuContext = &cpu;
    std::ostringstream oss;
    oss << std::hex << std::uppercase << std::setfill('0')
        << "guest code entered at 0x" << std::setw(8) << entry << " stopped (" << ExitName(kind) << ") at pc 0x"
        << std::setw(8) << s.pc << " (lr 0x" << std::setw(8) << s.lr << ", r1 0x" << std::setw(8) << s.gpr[1]
        << ", r3 0x" << std::setw(8) << s.gpr[3] << ")\n";
    FormatGuestBacktrace(oss, &s);
    const std::string text = oss.str();
    const uint32_t badPc = s.pc;
    Fatal(text, "poyo_exit", kind == poyo::ExitKind::Invalid ? &badPc : nullptr);
}

// ---- natives
// The flags the interpreter's main-loop hooks read (ppc_interpreter.cpp RunFlagsOnce).
struct LoopFlags {
    bool coreEnabled = false, rollbackEnabled = false;
};
const LoopFlags& Flags() {
    static const LoopFlags flags = [] {
        LoopFlags f;
        f.coreEnabled = BrawlOnlineCore::Enabled();
        f.rollbackEnabled = std::getenv("BRAWL_ROLLBACK_INPUT") != nullptr ||
                            std::getenv("BRAWL_ONLINE_IPC") != nullptr || f.coreEnabled;
        return f;
    }();
    return flags;
}

// Mirror guest FPSCR[NI] into the runtime's thread-local mirror (ppc_isa_fpenv.h) without disturbing host MXCSR's
// DAZ bit (Poyo already keeps host MXCSR FTZ/RN synced to State::fpscr on x86-64).
inline void SyncHostNiMirror(uint32_t fpscr) noexcept {
    const bool ni = (fpscr & 0x4u) != 0;
    if (g_mkwHostNiActive != ni) {
        g_mkwHostNiActive = ni;
        g_mkwNiFlushThreshold = ni ? kMkwNiFlushThreshold : 0.0;
    }
}

// The hook's registers in the persistent context (where every native runs), the native, and what it changed back.
// The innermost hook's State is the one a native's own guest calls run on (CallGuest).
// Only nested hooks (t_hookDepth > 0) save/restore the 1,200-byte persistent CpuContext; outermost hooks skip it.
struct HookScope {
    State& s;
    State* previous;
    CpuContext* prevCtx;
    bool nested;
    CpuContext saved;
    uint64_t entryCrv[8];
    uint64_t entryCallEpoch;
    explicit HookScope(State& state)
        : s(state),
          previous(t_current),
          prevCtx(g_currentCpuContext),
          nested(t_hookDepth++ > 0),
          entryCallEpoch(t_guestCallEpoch) {
        CpuContext& cpu = GetPersistentCpuContext();
        if (nested) [[unlikely]] saved = cpu;
        t_current = &s;
        g_currentCpuContext = &cpu;
        ToContext(s, cpu);
        std::memcpy(entryCrv, cpu.crv, sizeof entryCrv);
        SyncHostNiMirror(s.fpscr);
    }
    ~HookScope() {
        // Fast CR skip is sound only when no nested CallGuest mutated s.cr directly during this hook.
        if (t_guestCallEpoch == entryCallEpoch) [[likely]] {
            FromContextWithSavedCrv(GetPersistentCpuContext(), s, entryCrv);
        } else {
            FromContext(GetPersistentCpuContext(), s, false);
        }
        if (nested) [[unlikely]] GetPersistentCpuContext() = saved;
        --t_hookDepth;
        g_currentCpuContext = prevCtx;
        t_current = previous;
        if (previous) SyncHostNiMirror(previous->fpscr);
    }
};

// Pristine main.dol code guard table for hooked native bodies and their inlined callees: captures exact pristine
// function spans at LoadBootImage(), then refreshes cached `intact` flags after GeckoHandlerHook / WriteCode /
// main.dol HostWrote so hot leaf hooks pay a single byte load while any mod/Gecko patch falls back to guest code.
struct PristineSection {
    uint32_t address = 0;
    uint32_t size = 0;
    std::vector<uint8_t> bytes;
};
struct CodeGuard {
    uint32_t address = 0;
    uint32_t size = 0;
    std::vector<uint8_t> pristine;
    // Fail-closed: remains 0 unless the address was captured from pristine main.dol text and verified intact.
    std::atomic<uint8_t> intact{0};
    bool loggedPatch = false;
};
std::vector<PristineSection> g_pristineText;
std::vector<uint32_t> g_dolEntries;
std::vector<poyo::loader::CodeSpan> g_dolTextSpans;
std::vector<uint32_t> g_bootPrecompileEntries;
std::vector<std::unique_ptr<CodeGuard>> g_codeGuards;
constexpr size_t kGuardTableSize = 128;  // power of 2, >> ~25 registered guards
struct GuardLookupSlot {
    uint32_t address = 0;
    const std::atomic<uint8_t>* intact = nullptr;
};
std::array<GuardLookupSlot, kGuardTableSize> g_guardTable{};
std::atomic<uint64_t> g_codeGuardGen{1};
std::atomic<uint64_t> g_codeGuardCheckedGen{0};
std::mutex g_codeGuardMu;
uint64_t g_textMin = UINT64_MAX;
uint64_t g_textMax = 0;

bool g_mtxBodiesOn = false;
bool g_g3dCalcBodiesOn = false;
bool g_nativeBodiesOn = false;

CodeGuard* RegisterCodeGuard(uint32_t address) {
    for (auto& g : g_codeGuards) {
        if (g->address == address) return g.get();
    }
    auto g = std::make_unique<CodeGuard>();
    g->address = address;
    for (const auto& sec : g_pristineText) {
        if (address >= sec.address && address < sec.address + sec.size) {
            const uint32_t off = address - sec.address;
            uint32_t end = sec.address + sec.size;
            auto it = std::upper_bound(g_dolEntries.begin(), g_dolEntries.end(), address);
            if (it != g_dolEntries.end() && *it < end) end = *it;
            uint32_t len = end - address;
            if (len < 4) len = std::min<uint32_t>(4, sec.size - off);
            if (len > 4096) len = 4096;
            g->size = len;
            g->pristine.assign(sec.bytes.begin() + off, sec.bytes.begin() + off + len);
            break;
        }
    }
    CodeGuard* ptr = g.get();
    g_codeGuards.push_back(std::move(g));
    size_t slot = ((address >> 2) * 0x9E3779B1u) & (kGuardTableSize - 1u);
    for (size_t probe = 0; probe < kGuardTableSize; ++probe) {
        auto& s = g_guardTable[(slot + probe) & (kGuardTableSize - 1u)];
        if (s.address == 0 || s.address == address) {
            s.address = address;
            s.intact = &ptr->intact;
            break;
        }
    }
    return ptr;
}

void RefreshCodeGuardsNow() {
    if (!g_memory || g_codeGuards.empty()) return;
    std::lock_guard<std::mutex> lock(g_codeGuardMu);
    const uint64_t gen = g_codeGuardGen.load(std::memory_order_acquire);
    if (g_codeGuardCheckedGen.load(std::memory_order_relaxed) == gen) return;
    const uint8_t* const base = g_memory->base();
    for (auto& g : g_codeGuards) {
        if (g->size == 0) continue;
        const uint32_t canon = g->address & MemoryInline::kLeanMask;
        const bool same = std::memcmp(base + canon, g->pristine.data(), g->size) == 0;
        g->intact.store(same ? 1 : 0, std::memory_order_release);
        if (!same && !g->loggedPatch) {
            g->loggedPatch = true;
            uint32_t firstDiff = 0;
            while (firstDiff < g->size && base[canon + firstDiff] == g->pristine[firstDiff]) ++firstDiff;
            RT_LOGF(RT_TAG_RUNTIME,
                    "[poyo] native body 0x%08X patched in guest RAM (%u bytes, first diff +0x%X), using guest code\n",
                    g->address, g->size, firstDiff);
        }
    }
    g_codeGuardCheckedGen.store(gen, std::memory_order_release);
}

inline void EnsureCodeGuardsFresh() {
    if (g_codeGuardCheckedGen.load(std::memory_order_acquire) != g_codeGuardGen.load(std::memory_order_acquire))
        [[unlikely]] {
        RefreshCodeGuardsNow();
    }
}

inline uint32_t CanonicalMemOffset(uint32_t address) noexcept {
    const uint32_t o = address & MemoryInline::kLeanMask;
    return o < poyo::layout::kMem1.viewBytes ? (o & (poyo::layout::kMem1.size - 1u)) : o;
}

bool NotePossibleCodePatch(uint32_t address, uint32_t size) {
    if (size == 0 || g_textMin >= g_textMax) return false;
    // Canonicalize into [0, 1 GiB) with MEM1 mirrors folded to [0, 32 MiB) so cached (0x80..), uncached (0xC0..),
    // physical (0x00..), canonical, and MEM1 alias addresses all match main.dol's canonical text range.
    const uint64_t lo = CanonicalMemOffset(address);
    const uint64_t hi = lo + uint64_t{size};
    const bool wrapsMem1 = lo < poyo::layout::kMem1.size && hi > poyo::layout::kMem1.size;
    if (wrapsMem1 || (hi > g_textMin && lo < g_textMax)) {
        g_codeGuardGen.fetch_add(1, std::memory_order_acq_rel);
        return true;
    }
    return false;
}

// CallGuestOriginal's target (t_bypass is declared with FiberContext TLS above).

// Optional hook call counter (BRAWL_POYO_HOOK_STATS=1): prints top 35 native hooks to stderr.
struct NativeHookBinding {
    const TranslatedFunctionInfo* info = nullptr;
    std::atomic<uint64_t> calls{0};
    bool countEnabled = false;
};
std::vector<std::unique_ptr<NativeHookBinding>> g_nativeBindings;

struct HookStats {
    bool enabled = false;
    std::atomic<uint64_t> total{0};
    std::mutex mu;
    std::vector<const NativeHookBinding*> entries;
    HookStats() { enabled = EnvU32("BRAWL_POYO_HOOK_STATS", 0) != 0; }
    static HookStats& Instance() {
        static HookStats s;
        return s;
    }
    static void Dump() {
        auto& self = Instance();
        std::lock_guard<std::mutex> lock(self.mu);
        struct Row {
            const TranslatedFunctionInfo* info;
            uint64_t calls;
        };
        std::vector<Row> sorted;
        sorted.reserve(self.entries.size());
        uint64_t sum = 0;
        for (const NativeHookBinding* b : self.entries) {
            const uint64_t c = b->calls.load(std::memory_order_relaxed);
            sum += c;
            sorted.push_back({b->info, c});
        }
        std::sort(sorted.begin(), sorted.end(), [](const Row& a, const Row& b) { return a.calls > b.calls; });
        std::fprintf(stderr, "[poyo] hook stats: %llu total NativeHook calls\n", (unsigned long long)sum);
        for (size_t i = 0; i < sorted.size() && i < 35; ++i) {
            if (sorted[i].calls == 0) break;
            std::fprintf(stderr, "  %6.2f%%  %10llu  0x%08X  %s\n",
                         sum ? 100.0 * sorted[i].calls / sum : 0.0,
                         (unsigned long long)sorted[i].calls, sorted[i].info->address, sorted[i].info->name);
        }
    }
};

poyo::HookResult FastDisableInterrupts(State& s, void*) noexcept {
    s.gpr[3] = static_cast<uint32_t>(OS__DisableInterrupts_HLE());
    return poyo::HookResult::Return;
}
poyo::HookResult FastEnableInterrupts(State& s, void*) noexcept {
    s.gpr[3] = static_cast<uint32_t>(OS__EnableInterrupts_HLE());
    return poyo::HookResult::Return;
}
poyo::HookResult FastRestoreInterrupts(State& s, void*) noexcept {
    s.gpr[3] = static_cast<uint32_t>(OS__RestoreInterrupts_HLE(static_cast<int32_t>(s.gpr[3])));
    return poyo::HookResult::Return;
}

template <bool (*TryFn)(uint32_t), uint32_t SlowPc>
poyo::HookResult FastLeafMutexHook(State& s, void*) noexcept {
    if (TryFn(s.gpr[3])) [[likely]] return poyo::HookResult::Return;
    s.pc = SlowPc;  // rare contended / waiter slow path -> non-leaf FastSlowMutexHook
    return poyo::HookResult::ContinueAt;
}

// Contended / waiter slow paths for OSLockMutex_HLE / OSUnlockMutex_HLE: route through HookScope so fiber switches
// inside OSSleepThread_HLE / OSWakeupThread_HLE see the real persistent CpuContext (never a zeroed stack copy).
template <void (*SlowFn)(CpuContext*)>
poyo::HookResult FastSlowMutexHook(State& s, void*) noexcept {
    try {
        HookScope scope(s);
        SlowFn(&GetPersistentCpuContext());
    } catch (const std::exception& e) {
        Fatal(std::string("OSMutex_HLE threw: ") + e.what());
    } catch (...) {
        Fatal("OSMutex_HLE threw");
    }
    return poyo::HookResult::Return;
}

// Fast leaf hook for pure typed C HLE functions (GX state/draw/DL, DC cache ops, OSGetTime): copies only volatile
// argument registers (r1 for >8 stack args, r3..r10, and for FP-taking functions f1..f8) and writes back r3:r4 (/ f1).
// Never touches GetPersistentCpuContext(), CR/XER/GQR/SPRs or non-volatile registers.
bool PureLeafUsesFp(uint32_t a) noexcept {
    switch (a) {
    case 0x801F421Cu:  // GX__SetFog_HLE
    case 0x801F2B44u:  // GX__InitTexObjLOD_HLE
    case 0x801F5448u:  // GX__SetViewportJitter_HLE
    case 0x801F5484u:  // GX__SetViewport_HLE
    case 0x801F19E8u:  // GX__SetDispCopyYScale_HLE
    case 0x801F17B8u:  // GX__GetYScaleFactor_HLE
        return true;
    default:
        return false;
    }
}

template <bool HasFp>
poyo::HookResult FastLeafTypedHook(State& s, void* user) noexcept {
    NonReentrantScope nonReentrant;
    const auto* info = static_cast<const TranslatedFunctionInfo*>(user);
    CpuContext cpu;  // pure AbiTrampoline leaf only reads gpr[1], gpr[3..10] (and fpr[1..8] if HasFp)
    cpu.gpr[1] = s.gpr[1];
    std::memcpy(&cpu.gpr[3], &s.gpr[3], 8 * sizeof(uint32_t));
    if constexpr (HasFp) {
        for (int i = 1; i <= 8; ++i) cpu.fpr[i].raw = s.fpr[i].ps0;
    }
    try {
        info->rawCpuInvoker(&cpu);
    } catch (const std::exception& e) {
        Fatal(std::string("native ") + info->name + " threw: " + e.what());
    } catch (...) {
        Fatal(std::string("native ") + info->name + " threw");
    }
    s.gpr[3] = cpu.gpr[3];
    s.gpr[4] = cpu.gpr[4];
    if constexpr (HasFp) {
        if (s.fpr[1].ps0 != cpu.fpr[1].raw) s.fpr[1].ps0 = cpu.fpr[1].raw;
    }
    return poyo::HookResult::Return;
}

void FlushBootPrecompileIfReady();

poyo::HookResult GeckoHandlerHook(State& s, void*) noexcept {
    if (t_bypass == 0x800018A8u) {
        t_bypass = 0;
        return poyo::HookResult::RunOriginal;
    }
    const bool prevDefer = t_deferCodeInv;
    t_deferCodeInv = true;
    try {
        HookScope scope(s);
        BrawlGecko_CodeHandler(&GetPersistentCpuContext());
    } catch (const std::exception& e) {
        t_deferCodeInv = prevDefer;
        FlushDeferredInvalidations();
        Fatal(std::string("BrawlGecko_CodeHandler threw: ") + e.what());
    } catch (...) {
        t_deferCodeInv = prevDefer;
        FlushDeferredInvalidations();
        Fatal("BrawlGecko_CodeHandler threw");
    }
    t_deferCodeInv = prevDefer;
    FlushDeferredInvalidations();
    g_codeGuardGen.fetch_add(1, std::memory_order_acq_rel);
    RefreshCodeGuardsNow();
    // Kick off boot AOT as soon as __init_registers / OSInit have set r2, r13, and GQR2..7 (well before the first
    // frame loop or OSLink), so main.dol compiles in parallel with boot instead of waiting for LoopPass.
    if (s.gpr[2] != 0 && s.gpr[13] != 0) FlushBootPrecompileIfReady();
    return poyo::HookResult::Return;
}

// AfterPrologue=true (0x801A64B4): Syringe/PPOnline wraps 0x801A64B0, runs the displaced `stwu r1, -0x50(r1)` in its
// trampoline, and jumps to 0x801A64B4; restoring r1 preserves PPOnline's projection hook while running natively.
template <uint32_t Addr, bool AfterPrologue>
poyo::HookResult G3dNativeHook(State& s, void* user) noexcept {
    if (t_bypass == Addr) {
        t_bypass = 0;
        return poyo::HookResult::RunOriginal;
    }
    const auto* guard = static_cast<const CodeGuard*>(user);
    EnsureCodeGuardsFresh();
    if ((guard && guard->intact.load(std::memory_order_acquire) == 0) || g_mkwNativeHook[0] == nullptr)
        return poyo::HookResult::RunOriginal;
    const uint32_t spAfterStwu = s.gpr[1];
    if constexpr (AfterPrologue) s.gpr[1] = spAfterStwu + 0x50u;
    bool handled = false;
    try {
        HookScope scope(s);
        handled = g_mkwNativeHook[0](&GetPersistentCpuContext());
    } catch (const std::exception& e) {
        Fatal(std::string("DrawResMdlDirectlyHook threw: ") + e.what());
    } catch (...) {
        Fatal("DrawResMdlDirectlyHook threw");
    }
    if (handled) return poyo::HookResult::Return;
    if constexpr (AfterPrologue) s.gpr[1] = spAfterStwu;
    return poyo::HookResult::RunOriginal;
}

struct BodyHookBinding {
    uint32_t address = 0;
    const CodeGuard* guard = nullptr;
    void (*fn)(CpuContext*) = nullptr;
    bool (*tryFn)(CpuContext*) = nullptr;
    bool returnsR3 = false;
    bool returnsF1 = false;
    bool returnsCr0 = false;
};
std::vector<std::unique_ptr<BodyHookBinding>> g_bodyBindings;

poyo::HookResult GuardedNativeBodyHook(State& s, void* user) noexcept {
    const auto* b = static_cast<const BodyHookBinding*>(user);
    if (t_bypass == b->address) {
        t_bypass = 0;
        return poyo::HookResult::RunOriginal;
    }
    EnsureCodeGuardsFresh();
    if (b->guard && b->guard->intact.load(std::memory_order_acquire) == 0) return poyo::HookResult::RunOriginal;
    try {
        HookScope scope(s);
        b->fn(&GetPersistentCpuContext());
    } catch (const std::exception& e) {
        Fatal(std::string("native body threw: ") + e.what());
    } catch (...) {
        Fatal("native body threw");
    }
    return poyo::HookResult::Return;
}

// Direct State-only leaf hooks for the hottest pure math bodies (no CpuContext on stack).
inline bool DirectGuardBlocked(const CodeGuard* guard, uint32_t addr) noexcept {
    if (t_bypass == addr) [[unlikely]] {
        t_bypass = 0;
        return true;
    }
    EnsureCodeGuardsFresh();
    return !guard || guard->intact.load(std::memory_order_acquire) == 0;
}
poyo::HookResult DirectMtxCopyHook(State& s, void* user) noexcept {
    if (DirectGuardBlocked(static_cast<const CodeGuard*>(user), 0x801EC184u)) [[unlikely]]
        return poyo::HookResult::RunOriginal;
    return BrawlMtx_PoyoPSMTXCopy(s.gpr[3], s.gpr[4], s.gqr[0]) ? poyo::HookResult::Return
                                                                : poyo::HookResult::RunOriginal;
}
poyo::HookResult DirectMtxConcatHook(State& s, void* user) noexcept {
    if (DirectGuardBlocked(static_cast<const CodeGuard*>(user), 0x801EC1B8u)) [[unlikely]]
        return poyo::HookResult::RunOriginal;
    return BrawlMtx_PoyoPSMTXConcat(s.gpr[3], s.gpr[4], s.gpr[5], s.gqr[0]) ? poyo::HookResult::Return
                                                                            : poyo::HookResult::RunOriginal;
}
poyo::HookResult DirectMtxConcatArrayHook(State& s, void* user) noexcept {
    if (DirectGuardBlocked(static_cast<const CodeGuard*>(user), 0x801EC284u)) [[unlikely]]
        return poyo::HookResult::RunOriginal;
    return BrawlMtx_PoyoPSMTXConcatArray(s.gpr[3], s.gpr[4], s.gpr[5], s.gpr[6], s.gpr[13], s.gqr[0])
               ? poyo::HookResult::Return
               : poyo::HookResult::RunOriginal;
}
poyo::HookResult DirectMtxInverseHook(State& s, void* user) noexcept {
    if (DirectGuardBlocked(static_cast<const CodeGuard*>(user), 0x801EC41Cu)) [[unlikely]]
        return poyo::HookResult::RunOriginal;
    uint32_t r3 = 0;
    if (!BrawlMtx_PoyoPSMTXInverse(s.gpr[3], s.gpr[4], s.gqr[0], &r3)) return poyo::HookResult::RunOriginal;
    s.gpr[3] = r3;
    return poyo::HookResult::Return;
}

template <uint32_t Addr, bool (*Fn)(uint32_t, uint32_t, double, const uint32_t*, double*)>
poyo::HookResult DirectKeyFVSHook(State& s, void* user) noexcept {
    if (DirectGuardBlocked(static_cast<const CodeGuard*>(user), Addr)) [[unlikely]]
        return poyo::HookResult::RunOriginal;
    SyncHostNiMirror(s.fpscr);
    double outF1 = 0.0;
    double frame;
    std::memcpy(&frame, &s.fpr[1].ps0, sizeof frame);
    if (!Fn(s.gpr[2], s.gpr[3], frame, s.gqr, &outF1)) return poyo::HookResult::RunOriginal;
    uint64_t bits;
    std::memcpy(&bits, &outF1, sizeof bits);
    s.fpr[1].ps0 = s.fpr[1].ps1 = bits;
    return poyo::HookResult::Return;
}

poyo::HookResult DirectCameraMtxHook(State& s, void* user) noexcept {
    if (DirectGuardBlocked(static_cast<const CodeGuard*>(user), 0x801A7DBCu)) [[unlikely]]
        return poyo::HookResult::RunOriginal;
    uint32_t r3 = s.gpr[3];
    if (!G3dCalc_PoyoCameraMtx(s.gpr[3], s.gpr[4], s.gqr[0], &r3)) return poyo::HookResult::RunOriginal;
    s.gpr[3] = r3;
    return poyo::HookResult::Return;
}

poyo::HookResult LeafG3dHook(State& s, void* user) noexcept {
    const auto* b = static_cast<const BodyHookBinding*>(user);
    if (t_bypass == b->address) {
        t_bypass = 0;
        return poyo::HookResult::RunOriginal;
    }
    EnsureCodeGuardsFresh();
    if (b->guard && b->guard->intact.load(std::memory_order_acquire) == 0) return poyo::HookResult::RunOriginal;
    SyncHostNiMirror(s.fpscr);
    CpuContext cpu;
    cpu.gpr[0] = s.gpr[0];
    cpu.gpr[1] = s.gpr[1];
    cpu.gpr[2] = s.gpr[2];
    cpu.gpr[3] = s.gpr[3];
    cpu.gpr[4] = s.gpr[4];
    cpu.gpr[5] = s.gpr[5];
    cpu.gpr[6] = s.gpr[6];
    std::memcpy(&cpu.gpr[27], &s.gpr[27], 5 * sizeof(uint32_t));
    cpu.crv[0] = 0;
    cpu.lr = s.lr;
    cpu.xer = poyo::GetXer(s);
    cpu.gqr[0] = s.gqr[0];
    if (!b->tryFn(&cpu)) return poyo::HookResult::RunOriginal;
    s.gpr[3] = cpu.gpr[3];
    s.gpr[4] = cpu.gpr[4];
    if (b->returnsCr0) {
        s.gpr[0] = cpu.gpr[0];
        s.gpr[5] = cpu.gpr[5];
        s.gpr[6] = cpu.gpr[6];
        s.cr[0] = poyo::isa::CrvFromNibble(PpcCrvNibble(cpu.crv[0]));
        poyo::SetXer(s, cpu.xer);
    }
    return poyo::HookResult::Return;
}

poyo::HookResult LeafGameMathHook(State& s, void* user) noexcept {
    const auto* b = static_cast<const BodyHookBinding*>(user);
    if (DirectGuardBlocked(b->guard, b->address)) [[unlikely]] return poyo::HookResult::RunOriginal;
    SyncHostNiMirror(s.fpscr);
    CpuContext cpu;
    cpu.gpr[1] = s.gpr[1];
    cpu.gpr[2] = s.gpr[2];
    cpu.gpr[3] = s.gpr[3];
    cpu.gpr[4] = s.gpr[4];
    cpu.gpr[5] = s.gpr[5];
    cpu.fpr[1].raw = s.fpr[1].ps0;
    cpu.fpr[2].raw = s.fpr[2].ps0;
    cpu.crv[0] = 0;
    cpu.fpscr = s.fpscr;
    cpu.xer = poyo::GetXer(s);
    cpu.gqr[0] = s.gqr[0];
    if (!b->tryFn(&cpu)) return poyo::HookResult::RunOriginal;
    if (b->returnsR3) s.gpr[3] = cpu.gpr[3];
    if (b->returnsF1) s.fpr[1].ps0 = cpu.fpr[1].raw;
    if (b->returnsCr0) {
        s.cr[0] = poyo::isa::CrvFromNibble(PpcCrvNibble(cpu.crv[0]));
        poyo::SetXer(s, cpu.xer);
    }
    return poyo::HookResult::Return;
}

poyo::HookResult LeafAxfxJoinHook(State&, void*) noexcept {
    NonReentrantScope nonReentrant;
    AxfxAsync::EffectsChanged();
    return poyo::HookResult::RunOriginal;
}

bool IsPureLeafTypedNative(const TranslatedFunctionInfo* info) {
    const uint32_t a = info->address;
    // Excluded GX functions that can call guest callbacks (including __GXSetDirtyState via InvokeIndirectCpu),
    // wake threads, present frames, service deferred VI/alarm callbacks (GX__Begin_HLE 0x801F1088), or initialize GX/PE.
    if (a == 0x801F0D2Cu || a == 0x801F0A30u || a == 0x801ED908u || a == 0x801F0DACu || a == 0x801F0530u ||
        a == 0x801F1D24u || a == 0x801F1088u || a == 0x801F08D8u || a == 0x801F4D50u)
        return false;
    // Pure GX state / draw / display-list HLE functions.
    if (std::strncmp(info->name, "GX__", 4) == 0 || std::strncmp(info->name, "__GX__", 6) == 0) return true;
    // Pure cache-maintenance and time helpers (DCStoreRange_HLE 0x801D7718 excluded because FillScreenPicture reads
    // TryGetCpuContext()->lr).
    if (a == 0x801D76BCu || a == 0x801D76E8u || a == 0x801D7748u || a == 0x801D7774u ||
        a == 0x801D7950u || a == 0x801D7974u || a == 0x801D7998u || a == 0x801D7A38u || a == 0x801E1B34u)
        return true;
    return false;
}

poyo::HookResult NativeHook(State& s, void* user) noexcept {
    auto* bind = static_cast<NativeHookBinding*>(user);
    const TranslatedFunctionInfo* info = bind->info;
    if (bind->countEnabled) {
        bind->calls.fetch_add(1, std::memory_order_relaxed);
        const uint64_t n = HookStats::Instance().total.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((n & 0xFFFFFu) == 0) HookStats::Dump();
    }
    if (t_bypass != 0 && t_bypass == info->address) {
        t_bypass = 0;
        return poyo::HookResult::RunOriginal;
    }
    static const uint32_t trace = EnvU32("BRAWL_POYO_TRACE_HOOKS", 0);
    static std::atomic<uint32_t> traced{0};
    if (trace != 0 && traced.fetch_add(1, std::memory_order_relaxed) < trace)
        std::fprintf(stderr, "[poyo] native %s (0x%08X) lr 0x%08X r1 0x%08X r3 0x%08X state %p\n", info->name,
                     info->address, s.lr, s.gpr[1], s.gpr[3], static_cast<void*>(&s));
    const uint32_t lrBefore = s.lr;
    try {
        HookScope scope(s);
        CpuContext* const cpu = &GetPersistentCpuContext();
        TryDispatchResolvedCpuTarget(info, cpu);
    } catch (const std::exception& e) {
        char text[512];
        std::snprintf(text, sizeof text, "native %s (0x%08X) threw: %s", info->name, info->address, e.what());
        Fatal(text);
    } catch (...) {
        Fatal(std::string("native ") + info->name + " threw");
    }
    if (trace != 0 && s.lr != lrBefore)
        std::fprintf(stderr, "[poyo] native %s returned with lr 0x%08X (called with 0x%08X) state %p\n", info->name,
                     s.lr, lrBefore, static_cast<void*>(&s));
    return poyo::HookResult::Return;
}

// The main loop's mid-function hooks (ppc_interpreter.cpp RunLoop, where the interpreter runs them for the
// translation): the rollback loop's top and end, the core's frame end, its pacing writes, its sound hooks. Each
// thread's depth of loop passes (only the game thread runs them).
thread_local unsigned t_loopDepth = 0;

bool g_bootPrecompileArmed = false;

// Compact sequential executed-PC profile (~50-100 KB, pure guest PCs — no native machine code).
// Persists first-execution order as relocation-invariant (moduleId, offset) pairs so subsequent launches precompile
// the ~11k actually-executed functions first (in execution order) without HDD seek cliffs or engine-version churn.
struct HotProfile {
    struct Entry {
        uint32_t moduleId;
        uint32_t offset;
    };
    struct RelSpan {
        uint32_t id;
        uint32_t base;
        uint32_t end;
    };
    static constexpr uint32_t kMagic = 0x31465250u;  // "PRF1"
    static constexpr uint32_t kVersion = 1u;
    static constexpr uint32_t kMaxEntries = 250000u;

    std::mutex mu;
    bool enabled = false;
    std::filesystem::path path;
    std::vector<Entry> all;
    std::unordered_set<uint64_t> seen;
    std::unordered_map<uint32_t, std::vector<uint32_t>> loadedByModule;
    std::vector<RelSpan> linkedRels;

    std::mutex writeMu;
    std::condition_variable writeCv;
    std::vector<Entry> pendingWrite;
    bool hasPending = false;
    bool stopWriter = false;
    std::thread writer;

    static uint64_t Key(uint32_t modId, uint32_t off) noexcept {
        return (static_cast<uint64_t>(modId) << 32) | off;
    }

    ~HotProfile() { Shutdown(); }

    void Shutdown() {
        {
            std::lock_guard<std::mutex> lock(writeMu);
            stopWriter = true;
        }
        writeCv.notify_all();
        if (writer.joinable()) writer.join();
    }

    void Load(const std::filesystem::path& filePath) {
        std::lock_guard<std::mutex> lock(mu);
        path = filePath;
        enabled = true;
        std::ifstream in(filePath, std::ios::binary | std::ios::ate);
        if (!in) return;
        const std::streamoff sz = in.tellg();
        if (sz < 16 || (sz - 16) % 8 != 0) return;
        in.seekg(0, std::ios::beg);
        uint32_t hdr[4] = {};
        if (!in.read(reinterpret_cast<char*>(hdr), sizeof hdr)) return;
        if (hdr[0] != kMagic || hdr[1] != kVersion || hdr[2] > kMaxEntries) return;
        const uint32_t count = hdr[2];
        if (static_cast<uint64_t>(sz) != 16ull + uint64_t{count} * 8ull) return;
        std::vector<Entry> entries(count);
        if (count != 0 && !in.read(reinterpret_cast<char*>(entries.data()), count * sizeof(Entry))) return;
        all.reserve(count);
        seen.reserve(count * 2u);
        for (const Entry& e : entries) {
            if ((e.offset & 3u) != 0) continue;
            if (!seen.insert(Key(e.moduleId, e.offset)).second) continue;
            all.push_back(e);
            loadedByModule[e.moduleId].push_back(e.offset);
        }
        RT_LOGF(RT_TAG_RUNTIME, "[poyo] loaded hot-PC profile: %zu entries across %zu module(s) from %s\n",
                all.size(), loadedByModule.size(), RuntimeConfigFile::PathToUtf8(filePath).c_str());
    }

    void RegisterRel(uint32_t id, uint32_t base, uint32_t end) {
        if (end <= base) return;
        std::lock_guard<std::mutex> lock(mu);
        linkedRels.erase(std::remove_if(linkedRels.begin(), linkedRels.end(),
                                        [&](const RelSpan& s) {
                                            return s.id == id || (s.base < end && base < s.end);
                                        }),
                         linkedRels.end());
        linkedRels.push_back({id, base, end});
    }

    std::vector<uint32_t> EntriesForModule(uint32_t id, uint32_t base, uint32_t end) {
        std::vector<uint32_t> out;
        std::lock_guard<std::mutex> lock(mu);
        auto it = loadedByModule.find(id);
        if (it == loadedByModule.end()) return out;
        out.reserve(it->second.size());
        for (uint32_t off : it->second) {
            if (id == 0) {
                out.push_back(off);
            } else if (off < end - base) {
                out.push_back(base + off);
            }
        }
        return out;
    }

    bool RecordExecuted(const std::vector<uint32_t>& pcs) {
        if (pcs.empty()) return false;
        std::lock_guard<std::mutex> lock(mu);
        if (!enabled || all.size() >= kMaxEntries) return false;
        bool added = false;
        for (uint32_t pc : pcs) {
            if ((pc & 3u) != 0) continue;
            uint32_t modId = 0;
            uint32_t off = pc;
            for (const RelSpan& r : linkedRels) {
                if (pc >= r.base && pc < r.end) {
                    modId = r.id;
                    off = pc - r.base;
                    break;
                }
            }
            if (seen.insert(Key(modId, off)).second) {
                all.push_back({modId, off});
                added = true;
                if (all.size() >= kMaxEntries) break;
            }
        }
        return added;
    }

    static void WriteFileAtomic(const std::filesystem::path& dst, const std::vector<Entry>& data) {
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
        if (ec) return;
        const auto tmp = dst.parent_path() / (dst.filename().string() + ".tmp");
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) return;
            const uint32_t hdr[4] = {kMagic, kVersion, static_cast<uint32_t>(data.size()), 0u};
            out.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
            if (!data.empty())
                out.write(reinterpret_cast<const char*>(data.data()),
                          static_cast<std::streamsize>(data.size() * sizeof(Entry)));
            if (!out) return;
        }
#if defined(_WIN32)
        if (!::MoveFileExW(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            std::error_code rmEc;
            std::filesystem::remove(tmp, rmEc);
        }
#else
        std::filesystem::rename(tmp, dst, ec);
        if (ec) {
            std::error_code rmEc;
            std::filesystem::remove(tmp, rmEc);
        }
#endif
    }

    void SaveAsync() {
        std::vector<Entry> snap;
        std::filesystem::path dst;
        {
            std::lock_guard<std::mutex> lock(mu);
            if (!enabled || path.empty() || all.empty()) return;
            snap = all;
            dst = path;
        }
        std::lock_guard<std::mutex> wlock(writeMu);
        if (stopWriter) return;
        pendingWrite = std::move(snap);
        hasPending = true;
        if (!writer.joinable()) {
            writer = std::thread([this, dst] {
                std::unique_lock<std::mutex> lk(writeMu);
                for (;;) {
                    writeCv.wait(lk, [&] { return stopWriter || hasPending; });
                    if (!hasPending && stopWriter) break;
                    std::vector<Entry> batch = std::move(pendingWrite);
                    hasPending = false;
                    lk.unlock();
                    WriteFileAtomic(dst, batch);
                    lk.lock();
                    if (stopWriter && !hasPending) break;
                }
            });
        }
        writeCv.notify_one();
    }

    void FlushNow() {
        if (!g_engine) return;
        std::vector<uint32_t> pcs;
        if (g_engine->DrainExecutedPcs(pcs) != 0 && RecordExecuted(pcs)) SaveAsync();
        Shutdown();
    }
};

HotProfile g_hotProfile;
uint32_t g_profileDrainTicks = 0;

void FlushBootPrecompileIfReady() {
    if (!g_bootPrecompileArmed || !g_engine || g_bootPrecompileEntries.empty()) return;
    g_bootPrecompileArmed = false;
    if (EnvU32("BRAWL_POYO_PRECOMPILE", 1) != 0 && EnvU32("BRAWL_POYO_PRECOMPILE_DOL", 1) != 0) {
        const std::vector<uint32_t> hot = g_hotProfile.EntriesForModule(0, 0, 0);
        // Once trained, skip queuing ~13k dead main.dol cold entries on Run 2+ so background workers finish before
        // gameplay starts instead of contending with rollback frames (opt-in via BRAWL_POYO_PRECOMPILE_COLD=1).
        const bool coldAlso = hot.empty() || EnvU32("BRAWL_POYO_PRECOMPILE_COLD", 0) != 0;
        if (coldAlso) {
            g_engine->Precompile(g_bootPrecompileEntries.data(), g_bootPrecompileEntries.size());
        }
        if (!hot.empty()) {
            g_engine->Precompile(hot.data(), hot.size(), /*highPriority=*/true);
        }
        RT_LOGF(RT_TAG_RUNTIME, "[poyo] queued boot AOT: %zu hot + %zu cold entries\n",
                hot.size(), coldAlso ? g_bootPrecompileEntries.size() : 0u);
    }
    g_bootPrecompileEntries.clear();
    g_bootPrecompileEntries.shrink_to_fit();
}

void TickHotProfile() {
    if (++g_profileDrainTicks < 15u) return;
    g_profileDrainTicks = 0;
    if (g_engine && g_hotProfile.enabled) {
        std::vector<uint32_t> pcs;
        if (g_engine->DrainExecutedPcs(pcs) != 0 && g_hotProfile.RecordExecuted(pcs)) g_hotProfile.SaveAsync();
    }
}

// One pass of the loop body (0x800171B4 to the loop end hook, which leaves the activation) on the hook's State.
void LoopPass(CpuContext* ctx) {
    FlushBootPrecompileIfReady();
    TickHotProfile();
    State& s = *Current();
    FromContext(*ctx, s, false);
    ++t_loopDepth;
    const poyo::RunResult r = Drive(s, 0x800171B4u, false);
    --t_loopDepth;
    if (r.kind != poyo::ExitKind::HookExit) GuestExitFatal(s, 0x800171B4u, r.kind);
    ToContext(s, *ctx);
}

poyo::HookResult LoopHook(State& s, void* user) noexcept {
    const uint32_t pc = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(user));
    const LoopFlags& flags = Flags();
    try {
        switch (pc) {
        case 0x80949BC0u:
            {
                HookScope scope(s);
                BrawlOnline::Stage();
            }
            return poyo::HookResult::RunOriginal;
        case 0x809435F0u:
            {
                HookScope scope(s);
                BrawlRollback::SeedCrossplayStage();
            }
            return poyo::HookResult::RunOriginal;
        case 0x800171B4u:
            if (t_loopDepth == 0) {
                FlushBootPrecompileIfReady();
                if (!flags.rollbackEnabled) TickHotProfile();
            }
            if (!flags.rollbackEnabled || t_loopDepth != 0) return poyo::HookResult::RunOriginal;
            {
                HookScope scope(s);
                BrawlRollback::RunLoop(&GetPersistentCpuContext(), &LoopPass);
            }
            s.pc = 0x800171B4u;  // the loop top again: the next frame (the interpreter's `continue`)
            return poyo::HookResult::ContinueAt;
        case 0x80017504u:
            if (!flags.coreEnabled || t_loopDepth == 0) return poyo::HookResult::RunOriginal;
            {
                bool done = false;
                {
                    HookScope scope(s);
                    done = BrawlOnlineCore::FrameEnd(&GetPersistentCpuContext());
                }
                if (!done) return poyo::HookResult::RunOriginal;
                s.pc = 0x80017508u;
                return poyo::HookResult::ContinueAt;
            }
        case 0x80017508u:
            if (t_loopDepth == 0) return poyo::HookResult::RunOriginal;
            if (flags.coreEnabled) {
                HookScope scope(s);
                BrawlOnlineCore::LoopEnd(&GetPersistentCpuContext());
            }
            return poyo::HookResult::Exit;  // the pass is done (LoopPass)
        case 0x800172D0u:
            if (t_loopDepth != 0 && BrawlRollback::DrivesLoop()) s.gpr[20] = 1;
            return poyo::HookResult::RunOriginal;
        case 0x8001730Cu:
            if (t_loopDepth != 0 && BrawlRollback::DrivesLoop()) {
                s.gpr[20] = 1;
                Memory::Write32(s.gpr[23] + 0xFC, Memory::Read16(s.gpr[23] + 0xF8));
            }
            return poyo::HookResult::RunOriginal;
        case 0x801C9AACu:
        case 0x801C9B54u:
        case 0x801C9BFCu:
        case 0x801C9C70u:
        case 0x801BC684u: {
            if (!flags.coreEnabled) return poyo::HookResult::RunOriginal;
            uint32_t to = pc;
            {
                HookScope scope(s);
                to = BrawlOnlineCore::SoundHook(&GetPersistentCpuContext(), pc);
            }
            if (to == pc) return poyo::HookResult::RunOriginal;
            s.pc = to;  // a pc in the function, or BasicSound::Stop's return address (its caller)
            return poyo::HookResult::ContinueAt;
        }
        default:
            return poyo::HookResult::RunOriginal;
        }
    } catch (const std::exception& e) {
        char text[256];
        std::snprintf(text, sizeof text, "main-loop hook at 0x%08X threw: %s", pc, e.what());
        Fatal(text);
    } catch (...) {
        Fatal("main-loop hook threw");
    }
}

void PrecompileLinkedModule(uint32_t header) {
    if (EnvU32("BRAWL_POYO_PRECOMPILE", 1) == 0) return;
    poyo::loader::RelModule rel;
    std::string error;
    if (!poyo::loader::ReadLinkedRel(*g_memory, header, rel, &error)) {
        RT_LOGF(RT_TAG_OS, "[poyo] ReadLinkedRel(0x%08X) failed: %s\n", header, error.c_str());
        return;
    }
    const std::vector<poyo::loader::CodeSpan> relText = poyo::loader::RelTextSpans(rel);
    uint32_t relBase = 0xFFFFFFFFu, relEnd = 0;
    for (const auto& sp : relText) {
        if (sp.start < relBase) relBase = sp.start;
        if (sp.end > relEnd) relEnd = sp.end;
    }
    if (relBase < relEnd) g_hotProfile.RegisterRel(rel.id, relBase, relEnd);
    const std::vector<uint32_t> hot = relBase < relEnd ? g_hotProfile.EntriesForModule(rel.id, relBase, relEnd)
                                                       : std::vector<uint32_t>{};

    std::vector<poyo::loader::CodeSpan> allText = relText;
    allText.insert(allText.end(), g_dolTextSpans.begin(), g_dolTextSpans.end());
    std::vector<uint32_t> entries = poyo::loader::RelFunctionEntries(*g_memory, rel);
    // Also discover cross-module bl calls and vtable/callback pointers targeting main.dol or this module's text.
    poyo::loader::FindCallTargets(*g_memory, relText, allText, entries);
    poyo::loader::FindDataCodePointers(*g_memory, poyo::loader::RelDataSpans(rel), allText, entries);

    // Unseen modules (hot.empty(), e.g. first launch or a newly picked fighter/stage) precompile in full. Once a
    // module has entries in hot_pcs.bin, precompile only its executed hot set so workers finish completely before
    // active match/rollback gameplay starts (opt-in cold backfill via BRAWL_POYO_PRECOMPILE_COLD=1).
    const bool coldAlso = hot.empty() || EnvU32("BRAWL_POYO_PRECOMPILE_COLD", 0) != 0;
    if (coldAlso && !entries.empty()) {
        g_engine->Precompile(entries.data(), entries.size());
    }
    if (!hot.empty()) {
        // Giant resident modules (e.g. sora_melee.rel) execute an early init/menu prefix right after OSLink and the
        // rest much later; push the first 256 entries as an urgent small batch and append the remainder FIFO so
        // subsequent small menu/fighter/stage modules can still preempt to the front.
        constexpr size_t kGiantHotPrefix = 256;
        if (hot.size() > 1024u) {
            g_engine->Precompile(hot.data() + kGiantHotPrefix, hot.size() - kGiantHotPrefix, /*highPriority=*/true);
            g_engine->Precompile(hot.data(), kGiantHotPrefix, /*highPriority=*/true);
        } else {
            g_engine->Precompile(hot.data(), hot.size(), /*highPriority=*/true);
        }
    }
    RT_LOGF(RT_TAG_OS, "[poyo] REL module %u linked in place at 0x%08X: %zu hot + %zu cold entries queued\n",
            rel.id, header, hot.size(), coldAlso ? entries.size() : 0u);
}

// Calls the main loop body makes that the interpreter wraps (ppc_interpreter.cpp Call): the pad thread's update
// (0x80029438: then BrawlRollback::AnchorPads), plus OSLink/OSLinkFixed (0x801DDC44/0x801DDC4C) so the game's own
// linker links .rel modules in place and we apply known mod fixes and queue AOT compilation for the module.
// The hook runs the original function in a nested call (the hook fires again there and lets it through) and acts
// after it returns.
// Re-entry guard for WrapHook (t_wrapping is declared with FiberContext TLS above).
poyo::HookResult WrapHook(State& s, void* user) noexcept {
    const uint32_t pc = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(user));
    if (t_wrapping == pc) return poyo::HookResult::RunOriginal;
    const uint32_t lr = s.lr;
    const uint32_t arg3 = s.gpr[3];
    const uint32_t outer = t_wrapping;
    t_wrapping = pc;
    const poyo::RunResult r = Drive(s, pc, true);
    t_wrapping = outer;
    if (r.kind != poyo::ExitKind::Returned) GuestExitFatal(s, pc, r.kind);
    s.lr = lr;
    try {
        if (pc == 0x80029438u) {
            HookScope scope(s);
            BrawlRollback::AnchorPads();
        } else if ((pc == 0x801DDC44u || pc == 0x801DDC4Cu) && s.gpr[3] != 0) {
            BrawlModulesFixKnownModBugs(arg3);
            PrecompileLinkedModule(arg3);
        }
    } catch (const std::exception& e) {
        Fatal(std::string("wrap hook threw: ") + e.what());
    } catch (...) {
        Fatal("wrap hook threw");
    }
    return poyo::HookResult::Return;
}

// ---- memory
// The write-gather pipe (EngineOptions::gatherPipeAddress, BRAWL_POYO_PIPE=0 turns it off): Poyo hands every run of
// pipe stores over at once, at the pipe's own address; the FIFO parser takes any run as the bytes one by one.
constexpr uint32_t kGatherPipe = 0xCC008000u;
bool g_pipe = false;

void MmioStore(void*, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
    NonReentrantScope nonReentrant;
    if (g_pipe && address == kGatherPipe) {
        try {
            GX_HLE_FIFO_WriteBurst(bytes, size);
        } catch (const std::exception& e) {
            Fatal(std::string("GX FIFO write threw: ") + e.what());
        } catch (...) {
            Fatal("GX FIFO write threw");
        }
        return;
    }
    if (MemoryInline::IsGpuFifoAddress(address)) {
        try {
            switch (size) {
            case 1: GX_HLE_FIFO_Write8(bytes[0]); return;
            case 2: GX_HLE_FIFO_Write16(static_cast<uint16_t>(bytes[0] << 8 | bytes[1])); return;
            case 4:
                GX_HLE_FIFO_Write32(uint32_t{bytes[0]} << 24 | uint32_t{bytes[1]} << 16 | uint32_t{bytes[2]} << 8 |
                                    bytes[3]);
                return;
            default: GX_HLE_FIFO_WriteBurst(bytes, size); return;
            }
        } catch (const std::exception& e) {
            Fatal(std::string("GX FIFO write threw: ") + e.what());
        } catch (...) {
            Fatal("GX FIFO write threw");
        }
    }
    // Every device but the gather pipe is an HLE function: a store anywhere else in the window is a guest bug or a
    // missing hook. Dropped, reported once per 4 KiB page.
    static std::mutex mutex;
    static std::vector<uint32_t> reported;
    std::lock_guard<std::mutex> lock(mutex);
    if (std::find(reported.begin(), reported.end(), address >> 12) == reported.end() && reported.size() < 64) {
        reported.push_back(address >> 12);
        RT_LOGF(RT_TAG_MEMORY, "[poyo] MMIO store of %u byte(s) at 0x%08X dropped (no device model)\n", size, address);
    }
}

void DmaWrite(void*, uint32_t address, uint32_t size) noexcept {
    NonReentrantScope nonReentrant;
    try {
        GxNotifyGuestRamDmaWrite(address, size);
    } catch (const std::exception& e) {
        Fatal(std::string("GX DMA write notify threw: ") + e.what());
    } catch (...) {
        Fatal("GX DMA write notify threw");
    }
}

// mftb / mftbu (the engine does not say which): the deterministic clock's guest read, which steps it, as the
// runtime's PPC_Mftb does; the steady clock outside deterministic mode.
uint64_t Timebase(void*) noexcept {
    return DetClock::Enabled() ? DetClock::ReadForGuest() : (uint64_t{PPC_Mftbu()} << 32 | PPC_Mftb());
}

std::vector<uint8_t> ReadFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}

}  // namespace

void Initialize() {
    if (g_engine) return;
    poyo::EngineOptions options;
    options.jit = EnvU32("BRAWL_POYO_JIT", 1) != 0;
    options.compileThreads = EnvU32("BRAWL_POYO_COMPILE_THREADS", 0);
    g_pipe = EnvU32("BRAWL_POYO_PIPE", 1) != 0;
    options.gatherPipeAddress = g_pipe ? kGatherPipe : 0;
    options.mapLowBranchesToMem1 = true;
    options.precompileTruncatedExits = true;
    const auto cacheDir = RuntimeConfigFile::ApplicationDataDirectory() / "Cache" / "poyo";
    if (EnvU32("BRAWL_POYO_HOT_PROFILE", 1) != 0) {
        g_hotProfile.Load(cacheDir / "hot_pcs.bin");
        std::atexit([] { g_hotProfile.FlushNow(); });
    }
    std::string error;
    g_engine = poyo::Engine::Create(options, &error);
    if (!g_engine) Fatal("could not create the engine: " + error);
    g_memory = &g_engine->memory();
    g_engine->SetStoreHandler(&MmioStore, nullptr);
    g_engine->SetDmaWriteHandler(&DmaWrite, nullptr);
    g_engine->SetTimebase(&Timebase, nullptr);
    // Poyo manages code invalidation directly (no interpreter block cache): keep rollback mark saves/restores from
    // bumping markEpoch on every frame, which otherwise forces GeckoPlan::Classify + sort on every rollback update.
    BrawlDirtyMemory::consumingMarks = [](uint32_t) {};
    BrawlDirtyMemory::restoredMarks = [](uint32_t) {};
    RT_LOGF(RT_TAG_RUNTIME, "[poyo] engine up: %s\n", options.jit ? "native code" : "IR interpreter");
}

bool Initialized() { return g_engine != nullptr; }

uint8_t* Base() {
    if (!g_engine) Initialize();
    return g_memory->base();
}

uint32_t LoadBootImage() {
    const auto dolPath = RuntimeConfigFile::ResolvedDvdRoot() / "sys" / "main.dol";
    const std::vector<uint8_t> dol = ReadFile(dolPath);
    poyo::loader::DolImage image;
    std::string error;
    if (dol.empty() || !poyo::loader::ParseDol(dol.data(), dol.size(), image, &error))
        Fatal("could not read " + RuntimeConfigFile::PathToUtf8(dolPath) + (error.empty() ? "" : ": " + error));
    poyo::loader::LoadDol(*g_engine, dol.data(), image);
    BrawlDirtyMemory::Mark(0x80000000u, 0x01800000u);  // whatever rollback later compares, the image is new
    std::vector<uint32_t> entries = poyo::loader::DolFunctionEntries(*g_memory, image);

    // Snapshot pristine main.dol text sections + sorted function entries for NativeCodeIntact() guards.
    g_pristineText.clear();
    g_textMin = UINT64_MAX;
    g_textMax = 0;
    for (const auto& sec : image.sections) {
        if (!sec.text || sec.size == 0) continue;
        PristineSection ps;
        ps.address = sec.address;
        ps.size = sec.size;
        ps.bytes.assign(dol.data() + sec.fileOffset, dol.data() + sec.fileOffset + sec.size);
        const uint64_t canonStart = CanonicalMemOffset(sec.address);
        g_textMin = std::min(g_textMin, canonStart);
        g_textMax = std::max(g_textMax, canonStart + uint64_t{sec.size});
        g_pristineText.push_back(std::move(ps));
    }
    g_dolTextSpans = poyo::loader::DolTextSpans(image);
    g_dolEntries = entries;
    BrawlDirtyMemory::guardedCodeMin = g_textMin < g_textMax ? static_cast<uint32_t>(g_textMin) : UINT32_MAX;
    BrawlDirtyMemory::guardedCodeMax = g_textMin < g_textMax ? static_cast<uint32_t>(g_textMax) : 0u;
    std::sort(g_dolEntries.begin(), g_dolEntries.end());
    g_dolEntries.erase(std::unique(g_dolEntries.begin(), g_dolEntries.end()), g_dolEntries.end());
    // Also queue vtable / callback / jump-table code pointers from main.dol's data sections for AOT compilation
    // (kept out of g_dolEntries so NativeCodeIntact function boundaries remain exact).
    poyo::loader::FindDataCodePointers(*g_memory, poyo::loader::DolDataSpans(image), g_dolTextSpans, entries);

    // The Gecko code handler Project+'s loader installs (projects/brawl/gecko/README.md), always present as the
    // translation had it: its entry is 0x800018A8.
    const auto exeDir = RuntimeConfigFile::ExecutableDirectory();
    const auto handlerPath = (exeDir ? *exeDir : std::filesystem::path()) / "Sys" / "Gecko" / "codehandler.bin";
    const std::vector<uint8_t> handler = ReadFile(handlerPath);
    if (handler.empty() || handler.size() > 0x2000)
        Fatal("could not read the Gecko code handler " + RuntimeConfigFile::PathToUtf8(handlerPath));
    g_engine->Write(0x80001800u, handler.data(), static_cast<uint32_t>(handler.size()));
    entries.push_back(0x800018A8u);

    g_bootPrecompileEntries = std::move(entries);
    RT_LOGF(RT_TAG_RUNTIME, "[poyo] main.dol: %zu sections, entry 0x%08X, %zu function entries ready for AOT\n",
            image.sections.size(), image.entry, g_bootPrecompileEntries.size());
    return image.entry;
}

void StartPrecompile() {
    // Defer queuing main.dol until the first LoopPass so __init_registers / OSInit have already set r2, r13, and
    // GQR0..7 (otherwise early workers compile unspecialized regions that are immediately discarded).
    g_bootPrecompileArmed = true;
}

void PrecompileEntries(const uint32_t* pcs, size_t count) {
    if (!pcs || count == 0 || !g_engine || EnvU32("BRAWL_POYO_PRECOMPILE", 1) == 0) return;
    if (g_bootPrecompileArmed) {
        g_bootPrecompileEntries.insert(g_bootPrecompileEntries.end(), pcs, pcs + count);
        return;
    }
    g_engine->Precompile(pcs, count);
}

void InstallHooks() {
    // The game links its own modules (OSLink/OSLinkFixed as on the console): the translation's pre-linked homes
    // (hle/brawl_modules.cpp) do not exist here. PPCSync (0x801D50A0) is a 2-word `sync; blr` leaf that Poyo
    // inlines directly into callers when left unhooked.
    static constexpr uint32_t kGuestOwned[] = {0x801DDC44u, 0x801DDC4Cu, 0x801D50A0u};
    size_t natives = 0;
    auto& hstats = HookStats::Instance();
    // Hold any prior bindings until every hook pointer in g_engine has been overwritten (prevents UAF on re-install).
    auto oldNativeBindings = std::move(g_nativeBindings);
    auto oldBodyBindings = std::move(g_bodyBindings);
    auto oldCodeGuards = std::move(g_codeGuards);
    g_guardTable.fill({});
    {
        std::lock_guard<std::mutex> lock(hstats.mu);
        hstats.entries.clear();
    }
    for (const TranslatedFunctionInfo* info : TranslatedFunctionRegistry::PublishedWinners()) {
        if (info->kind != FunctionKind::Native || info->rawCpuInvoker == nullptr) continue;
        if (std::find(std::begin(kGuestOwned), std::end(kGuestOwned), info->address) != std::end(kGuestOwned)) continue;
        switch (info->address) {
        case 0x801DCF10u: g_engine->SetLeafHook(info->address, &FastDisableInterrupts, nullptr); ++natives; continue;
        case 0x801DCF24u: g_engine->SetLeafHook(info->address, &FastEnableInterrupts, nullptr); ++natives; continue;
        case 0x801DCF38u: g_engine->SetLeafHook(info->address, &FastRestoreInterrupts, nullptr); ++natives; continue;
        case 0x801DEBB4u:
            g_engine->SetLeafHook(0x801DEBB4u, &FastLeafMutexHook<&PoyoTryLockMutex, 0x801DEBB8u>, nullptr);
            g_engine->SetHook(0x801DEBB8u, &FastSlowMutexHook<&OSLockMutex_HLE>, nullptr);
            ++natives;
            continue;
        case 0x801DEC90u:
            g_engine->SetLeafHook(0x801DEC90u, &FastLeafMutexHook<&PoyoTryUnlockMutex, 0x801DEC94u>, nullptr);
            g_engine->SetHook(0x801DEC94u, &FastSlowMutexHook<&OSUnlockMutex_HLE>, nullptr);
            ++natives;
            continue;
        default: break;
        }
        if (IsPureLeafTypedNative(info)) {
            g_engine->SetLeafHook(info->address,
                                  PureLeafUsesFp(info->address) ? &FastLeafTypedHook<true> : &FastLeafTypedHook<false>,
                                  const_cast<TranslatedFunctionInfo*>(info));
            ++natives;
            continue;
        }
        auto bind = std::make_unique<NativeHookBinding>();
        bind->info = info;
        if (hstats.enabled) {
            bind->countEnabled = true;
            std::lock_guard<std::mutex> lock(hstats.mu);
            hstats.entries.push_back(bind.get());
        }
        void* userPtr = bind.get();
        g_nativeBindings.push_back(std::move(bind));
        g_engine->SetHook(info->address, &NativeHook, userPtr);
        ++natives;
    }
    static constexpr uint32_t kLoopPcs[] = {0x80949BC0u, 0x809435F0u, 0x800171B4u, 0x80017508u, 0x800172D0u,
                                            0x8001730Cu, 0x80017504u, 0x801C9AACu, 0x801C9B54u, 0x801C9BFCu,
                                            0x801C9C70u, 0x801BC684u};
    for (const uint32_t pc : kLoopPcs) {
        g_engine->SetHook(pc, &LoopHook, reinterpret_cast<void*>(static_cast<uintptr_t>(pc)));
    }
    static constexpr uint32_t kWrapPcs[] = {0x80029438u, 0x801DDC44u, 0x801DDC4Cu};
    for (const uint32_t pc : kWrapPcs) {
        g_engine->SetHook(pc, &WrapHook, reinterpret_cast<void*>(static_cast<uintptr_t>(pc)));
    }
    size_t bodyHooks = 0;
    g_mtxBodiesOn = false;
    g_g3dCalcBodiesOn = false;
    g_nativeBodiesOn = false;
    if (EnvU32("BRAWL_POYO_NATIVE_BODIES", 1) != 0) {
        g_nativeBodiesOn = true;
        // Register guards for inlined callees checked by g3d_calc.cpp (CalleeUnpatched) and C++ direct wrappers.
        for (const uint32_t addr :
             {0x8018EDF8u, 0x80162798u, 0x801EC184u, 0x801EC158u, 0x8019DFACu, 0x8015D8BCu, 0x801D7AE4u}) {
            RegisterCodeGuard(addr);
        }
        const bool hookSmall = EnvU32("BRAWL_POYO_HOOK_SMALL", 1) != 0;
        auto addBody = [&](uint32_t addr, void (*fn)(CpuContext*)) {
            auto b = std::make_unique<BodyHookBinding>();
            b->address = addr;
            b->guard = RegisterCodeGuard(addr);
            b->fn = fn;
            void* ptr = b.get();
            g_bodyBindings.push_back(std::move(b));
            g_engine->SetHook(addr, &GuardedNativeBodyHook, ptr);
            ++bodyHooks;
        };
        auto addLeaf = [&](uint32_t addr, poyo::HookFn hookFn, bool (*tryFn)(CpuContext*), bool r3 = false,
                           bool f1 = false, bool cr0 = false) {
            auto b = std::make_unique<BodyHookBinding>();
            b->address = addr;
            b->guard = RegisterCodeGuard(addr);
            b->tryFn = tryFn;
            b->returnsR3 = r3;
            b->returnsF1 = f1;
            b->returnsCr0 = cr0;
            void* ptr = b.get();
            g_bodyBindings.push_back(std::move(b));
            g_engine->SetLeafHook(addr, hookFn, ptr);
            ++bodyHooks;
        };
        if (EnvU32("BRAWL_POYO_GECKO_NATIVE", 1) != 0) {
            g_engine->SetHook(0x800018A8u, &GeckoHandlerHook, nullptr);
            ++bodyHooks;
        }
        if (EnvU32("BRAWL_POYO_G3D_NATIVE", 1) != 0) {
            g_engine->SetHook(0x801A64B0u, &G3dNativeHook<0x801A64B0u, false>, RegisterCodeGuard(0x801A64B0u));
            g_engine->SetHook(0x801A64B4u, &G3dNativeHook<0x801A64B4u, true>, RegisterCodeGuard(0x801A64B4u));
            bodyHooks += 2;
        }
        if (EnvU32("BRAWL_POYO_MTX_NATIVE", 1) != 0) {
            g_mtxBodiesOn = true;
            if (hookSmall) {
                g_engine->SetLeafHook(0x801EC184u, &DirectMtxCopyHook, RegisterCodeGuard(0x801EC184u));
                ++bodyHooks;
            }
            g_engine->SetLeafHook(0x801EC1B8u, &DirectMtxConcatHook, RegisterCodeGuard(0x801EC1B8u));
            g_engine->SetLeafHook(0x801EC284u, &DirectMtxConcatArrayHook, RegisterCodeGuard(0x801EC284u));
            g_engine->SetLeafHook(0x801EC41Cu, &DirectMtxInverseHook, RegisterCodeGuard(0x801EC41Cu));
            bodyHooks += 3;
        }
        if (EnvU32("BRAWL_POYO_G3D_CALC", 1) != 0) {
            g_g3dCalcBodiesOn = true;
            addBody(0x801A5414u, &G3dCalc_CalcSkinning);
            addBody(0x801A3D68u, &G3dCalc_CalcViewLC);
            if (hookSmall) {
                g_engine->SetLeafHook(0x801A7DBCu, &DirectCameraMtxHook, RegisterCodeGuard(0x801A7DBCu));
                ++bodyHooks;
            }
            g_engine->SetLeafHook(0x801943DCu, &DirectKeyFVSHook<0x801943DCu, &G3dCalc_PoyoKeyFVS32>,
                                  RegisterCodeGuard(0x801943DCu));
            g_engine->SetLeafHook(0x8019426Cu, &DirectKeyFVSHook<0x8019426Cu, &G3dCalc_PoyoKeyFVS48>,
                                  RegisterCodeGuard(0x8019426Cu));
            g_engine->SetLeafHook(0x80194140u, &DirectKeyFVSHook<0x80194140u, &G3dCalc_PoyoKeyFVS96>,
                                  RegisterCodeGuard(0x80194140u));
            bodyHooks += 3;
            if (hookSmall) addLeaf(0x80162C04u, &LeafG3dHook, &G3dCalc_TryMtx44Copy);
            addLeaf(0x801B6708u, &LeafG3dHook, &G3dCalc_TryLightSettingCopy);
            if (hookSmall) addLeaf(0x80004338u, &LeafG3dHook, &G3dCalc_TryMemcpy, false, false, /*cr0=*/true);
            if (hookSmall) addLeaf(0x801A7FC8u, &LeafG3dHook, &G3dCalc_TryEnvTexMtx);
        }
        if (EnvU32("BRAWL_POYO_GAME_NATIVES", 1) != 0) {
            addLeaf(0x80284F2Cu, &LeafGameMathHook, &GameNat_TryQsFromMatrix, /*r3=*/true, false, /*cr0=*/true);
            addLeaf(0x8028526Cu, &LeafGameMathHook, &GameNat_TryQsSetMul);
            addLeaf(0x80284DB0u, &LeafGameMathHook, &GameNat_TryQsToMatrix);
            addLeaf(0x8032EB5Cu, &LeafGameMathHook, &GameNat_TrySyncModelSpace);
            if (hookSmall) addLeaf(0x80400B48u, &LeafGameMathHook, &GameNat_TryIeeeSqrt, false, /*f1=*/true);
            addLeaf(0x80284FECu, &LeafGameMathHook, &GameNat_TryQsSetInverse);
            addLeaf(0x802855F0u, &LeafGameMathHook, &GameNat_TryQsMulInverseMul);
            addLeaf(0x8003E6DCu, &LeafGameMathHook, &GameNat_TryMtScale);
        }
        if (AxfxAsyncEnabled()) {
            static constexpr uint32_t kAxfxJoinPcs[] = {
                0x80202620u, 0x80202684u, 0x802026A8u, 0x80202798u, 0x80202934u, 0x80202A04u, 0x8020365Cu,
                0x8020385Cu, 0x80203980u, 0x801FFE28u, 0x801FFE8Cu, 0x801FFEF0u, 0x801FF764u,
            };
            for (const uint32_t pc : kAxfxJoinPcs) {
                g_engine->SetLeafHook(pc, &LeafAxfxJoinHook, nullptr);
                ++bodyHooks;
            }
        }
        g_codeGuardGen.fetch_add(1, std::memory_order_acq_rel);
        RefreshCodeGuardsNow();
    }
    RT_LOGF(RT_TAG_RUNTIME, "[poyo] %zu natives, %zu native bodies, and %zu main-loop/wrap hooks set\n", natives,
            bodyHooks, std::size(kLoopPcs) + std::size(kWrapPcs));
}

void CallGuest(uint32_t target, CpuContext* ctx) {
    State* s = nullptr;
    State* prevCurrent = t_current;
    const bool own = ctx != &GetPersistentCpuContext();
    if (own) {
        if (t_tempDepth == t_tempStates.size()) t_tempStates.push_back(NewOwnedState());
        s = &t_tempStates[t_tempDepth++]->state;
        t_current = s;
    } else {
        s = Current();
    }
    ++t_guestCallEpoch;
    FromContext(*ctx, *s, own);
    const uint32_t lr = ctx->lr;
    const poyo::RunResult r = Drive(*s, target, true);
    if (r.kind != poyo::ExitKind::Returned) GuestExitFatal(*s, target, r.kind);
    s->lr = lr;  // as the guest function's blr leaves it: the caller's link register
    ToContext(*s, *ctx);
    if (own) {
        t_current = prevCurrent;
        --t_tempDepth;
    }
}

void CallGuestOriginal(uint32_t target, CpuContext* ctx) {
    const uint32_t outer = t_bypass;
    t_bypass = target;
    CallGuest(target, ctx);
    t_bypass = outer;
}

thread_local bool t_inWriteCode = false;

void HostWrote(uint32_t address, uint32_t size) {
    if (t_inWriteCode) return;
    if (NotePossibleCodePatch(address, size)) RefreshCodeGuardsNow();
    if (g_engine && size != 0 && g_memory->AnyPolicy(address, size, poyo::layout::kPolicyCode))
        g_engine->InvalidateRange(address, size);
}

void IcInvalidate(uint32_t address, uint32_t size) {
    if (NotePossibleCodePatch(address, size)) RefreshCodeGuardsNow();
    if (g_engine && size != 0 && g_memory->AnyPolicy(address, size, poyo::layout::kPolicyCode))
        g_engine->InvalidateIfChanged(address, size);
}

void WriteCode(uint32_t address, const void* data, uint32_t size) {
    if (!g_engine || size == 0) return;
    // Fast path: when no Precompile workers are active and none of the touched 4 KiB pages hold compiled Poyo code,
    // write directly to guest RAM without acquiring Poyo's engine mutex or queuing a deferred invalidation.
    const bool precompiling = g_engine->IsPrecompiling();
    const bool touchesCode = g_memory->AnyPolicy(address, size, poyo::layout::kPolicyCode);
    if (!touchesCode && !precompiling) {
        g_memory->Write(address, data, size);
    } else {
        // When precompile workers are idle, skip no-op writes into code pages (e.g. Gecko codes rewriting unchanged
        // instructions every frame): avoids engine mutex, deferred invalidation, and HashCodeRanges re-hashing.
        if (!precompiling && size <= 64u) {
            uint8_t cur[64];
            g_memory->Read(address, cur, size);
            if (std::memcmp(cur, data, size) == 0) return;
        }
        if (t_deferCodeInv) {
            t_deferredInv.emplace_back(address, size);
            g_engine->WriteDeferred(address, data, size);
        } else {
            g_engine->Write(address, data, size);
        }
    }
    if (NotePossibleCodePatch(address, size) && !t_deferCodeInv) RefreshCodeGuardsNow();
    const bool prev = t_inWriteCode;
    t_inWriteCode = true;
    BrawlDirtyMemory::Mark(address, size);
    t_inWriteCode = prev;
}

bool NativeCodeIntact(uint32_t address) {
    EnsureCodeGuardsFresh();
    const size_t slot = ((address >> 2) * 0x9E3779B1u) & (kGuardTableSize - 1u);
    for (size_t probe = 0; probe < kGuardTableSize; ++probe) {
        const auto& s = g_guardTable[(slot + probe) & (kGuardTableSize - 1u)];
        if (s.address == address) return s.intact->load(std::memory_order_acquire) != 0;
        if (s.address == 0) return false;
    }
    return false;
}

bool NativeBodyEnabled(uint32_t address) {
    switch (address) {
    case 0x801EC158u:
    case 0x801EC184u:
    case 0x801EC1B8u:
    case 0x801EC284u:
    case 0x801EC41Cu: return g_mtxBodiesOn;
    case 0x8015D8BCu:
    case 0x80162798u: return g_g3dCalcBodiesOn;
    case 0x801D7AE4u: return g_nativeBodiesOn;
    default: return false;
    }
}

bool AxfxAsyncEnabled() {
    static const bool enabled =
        EnvU32("BRAWL_POYO_NATIVE_BODIES", 1) != 0 && EnvU32("BRAWL_POYO_AXFX_ASYNC", 1) != 0;
    return enabled;
}

bool InNonReentrantCall() noexcept { return t_inNonReentrant != 0; }

void* NewFiberState() { return &NewOwnedState().release()->state; }
void FreeFiberState(void* state) {
    if (!state) return;
    auto* fc = reinterpret_cast<FiberContext*>(state);
    if (g_engine) g_engine->AbandonState(fc->state);
    delete fc;
}
void* CurrentState() { return t_current; }
void SetCurrentState(void* state) {
    if (t_current) {
        auto* out = reinterpret_cast<FiberContext*>(t_current);
        out->hookDepth = t_hookDepth;
        out->bypass = t_bypass;
        out->wrapping = t_wrapping;
    }
    t_current = static_cast<State*>(state);
    if (t_current) {
        auto* in = reinterpret_cast<FiberContext*>(t_current);
        t_hookDepth = in->hookDepth;
        t_bypass = in->bypass;
        t_wrapping = in->wrapping;
    } else {
        t_hookDepth = 0;
        t_bypass = 0;
        t_wrapping = 0;
    }
}

void SaveArchState(void* out) { std::memcpy(out, Current(), kArchStateBytes); }
void LoadArchState(const void* in) { std::memcpy(static_cast<void*>(Current()), in, kArchStateBytes); }

void LogStats(const char* when) {
    if (!g_engine) return;
    const poyo::CompileStats st = g_engine->GetCompileStats();
    RT_LOGF(RT_TAG_RUNTIME,
            "[poyo] %s: %llu regions compiled (%llu ahead of time)\n",
            when, (unsigned long long)st.compiled, (unsigned long long)st.precompiled);
}

namespace {

// Async-signal-safe bounded string builder for FormatHostCode / FormatHostMemory.
struct SmallBuf {
    char* data;
    size_t cap;
    size_t len = 0;
    void Put(const char* s) noexcept {
        if (!s || cap == 0) return;
        while (*s && len + 1 < cap) data[len++] = *s++;
        data[len] = '\0';
    }
    void PutHex(uint64_t v, unsigned minDigits) noexcept {
        Put("0x");
        unsigned digits = minDigits;
        uint64_t t = v >> (4 * (digits > 16 ? 16 : digits));
        while (t != 0 && digits < 16) {
            t >>= 4;
            ++digits;
        }
        for (unsigned i = digits; i != 0; --i) {
            if (len + 1 >= cap) break;
            data[len++] = "0123456789ABCDEF"[(v >> ((i - 1) * 4)) & 15u];
        }
        if (cap > 0) data[len] = '\0';
    }
};

bool ReadBackedGuest32(uint32_t guestAddr, uint32_t& out) noexcept {
    if (!g_memory || (guestAddr & 3u) != 0) return false;
    const uint32_t off = guestAddr & poyo::layout::kWindowMask;
    const bool inMem1 = off < poyo::layout::kMem1.size - 3u;
    const bool inMem2 = off >= poyo::layout::kMem2.windowOffset &&
                        off < poyo::layout::kMem2.windowOffset + poyo::layout::kMem2.size - 3u;
    if (!inMem1 && !inMem2) return false;
    uint32_t raw = 0;
    std::memcpy(&raw, g_memory->base() + off, 4);
    out = __builtin_bswap32(raw);
    return true;
}

}  // namespace

bool FormatHostCode(uintptr_t hostPc, char* buf, size_t size) noexcept {
    if (!buf || size == 0) return false;
    buf[0] = '\0';
    if (!g_engine) return false;
    poyo::CodeLocation loc;
    if (!g_engine->DescribeHostCode(hostPc, loc)) return false;
    SmallBuf sb{buf, size};
    switch (loc.kind) {
    case poyo::CodeKind::Stub:
        sb.Put(loc.name ? loc.name : "poyo_stub");
        sb.Put("+");
        sb.PutHex(loc.offset, 1);
        return true;
    case poyo::CodeKind::Region: sb.Put("poyo "); break;
    case poyo::CodeKind::RegionCold: sb.Put("poyo_cold "); break;
    case poyo::CodeKind::RegionOriginal: sb.Put("poyo_orig "); break;
    case poyo::CodeKind::LeafHook: sb.Put("poyo_leaf "); break;
    default: return false;
    }
    sb.PutHex(loc.entryPc, 8);
    sb.Put("+");
    sb.PutHex(loc.offset, 1);
    return true;
}

bool FormatHostMemory(uintptr_t hostAddr, char* buf, size_t size) noexcept {
    if (!buf || size == 0) return false;
    buf[0] = '\0';
    if (!g_engine) return false;
    poyo::GuestMemLocation loc;
    if (!g_engine->DescribeHostMemory(hostAddr, loc)) return false;
    SmallBuf sb{buf, size};
    switch (loc.zone) {
    case poyo::MemZone::GuestRam: sb.Put("guest RAM "); break;
    case poyo::MemZone::GuestMmio: sb.Put("guest MMIO "); break;
    case poyo::MemZone::GuestWindow: sb.Put("guest unbacked "); break;
    case poyo::MemZone::PolicyMap: sb.Put("guest policy page "); break;
    case poyo::MemZone::DirtyMap: sb.Put("guest dirty block "); break;
    case poyo::MemZone::DispatchTable: sb.Put("guest dispatch "); break;
    case poyo::MemZone::CodeMap: sb.Put("guest code map "); break;
    default: return false;
    }
    sb.PutHex(loc.guestAddress, 8);
    return true;
}

void WriteCrashSummaryAsyncSafe(uintptr_t hostPc, uintptr_t hostSp, uintptr_t hostRbx, uintptr_t faultAddr) noexcept {
    if (!g_engine) return;
    poyo::CodeLocation loc{};
    const bool inPoyo = hostPc != 0 && g_engine->DescribeHostCode(hostPc, loc);
    char codeDesc[96]{};
    if (inPoyo) FormatHostCode(hostPc, codeDesc, sizeof codeDesc);
    char memDesc[96]{};
    const bool inGuestMem = faultAddr != 0 && FormatHostMemory(faultAddr, memDesc, sizeof memDesc);

    if (inPoyo || inGuestMem) {
        FaultReport::Message msg;
        msg.Text("[poyo] crash:");
        if (inPoyo) msg.Text(" at ").Text(codeDesc);
        if (inGuestMem) msg.Text(" target ").Text(memDesc);
        msg.Write();
    }

    // Prefer the pinned x86-64 CTX register (rbx - 0x80) only inside JIT regions (never during trampoline prologue/epilogue).
    const bool inRegion = inPoyo && (loc.kind == poyo::CodeKind::Region || loc.kind == poyo::CodeKind::RegionCold ||
                                     loc.kind == poyo::CodeKind::RegionOriginal);
    const State* s = nullptr;
#if defined(__x86_64__) || defined(_M_X64)
    if (inRegion && hostRbx > 0x10000u && (hostRbx & 7u) == 0) {
        s = reinterpret_cast<const State*>(hostRbx - 0x80u);
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (inRegion && hostRbx > 0x10000u && (hostRbx & 7u) == 0) {
        s = reinterpret_cast<const State*>(hostRbx);
    }
#else
    (void)hostRbx;
#endif
    if (!s) s = t_current;
    if (!s) return;

    {
        FaultReport::Message msg;
        msg.Text("[poyo] guest pc=").Hex(s->pc)
           .Text(" lr=").Hex(s->lr)
           .Text(" ctr=").Hex(s->ctr)
           .Text(" r1=").Hex(s->gpr[1])
           .Text(" r2=").Hex(s->gpr[2])
           .Text(" r13=").Hex(s->gpr[13]);
        msg.Write();
    }
    for (int base = 0; base < 32; base += 8) {
        FaultReport::Message msg;
        msg.Text("[poyo]  r").Decimal(static_cast<uint64_t>(base)).Text(":");
        for (int i = 0; i < 8; ++i) msg.Text(" ").Hex(s->gpr[base + i]);
        msg.Write();
    }

    poyo::GuestFrame frames[24]{};
    // Only pass live hostSp when faulting inside a JIT region (stubs/leaf hooks have their own frames on RSP).
    const size_t nFrames = g_engine->WalkGuestFrames(*s, inRegion ? hostSp : 0, frames, 24);
    for (size_t base = 0; base < nFrames; base += 8) {
        FaultReport::Message msg;
        msg.Text(base == 0 ? "[poyo] guest frames:" : "[poyo]              ");
        const size_t end = base + 8 < nFrames ? base + 8 : nFrames;
        for (size_t i = base; i < end; ++i) {
            msg.Text(i ? " <- " : " ").Hex(frames[i].returnPc);
            if (frames[i].callerEntryPc != 0) msg.Text("(in ").Hex(frames[i].callerEntryPc).Text(")");
        }
        msg.Write();
    }

    // Walk PowerPC EABI back-chain (0(r1) -> 4(sp)) directly from backed MEM1/MEM2 (bounds + cycle + wrap guarded).
    uint32_t sp = s->gpr[1];
    uint32_t nextSp = 0;
    if (ReadBackedGuest32(sp, nextSp) && nextSp > sp && nextSp <= 0xFFFFFFFBu) {
        FaultReport::Message msg;
        msg.Text("[poyo] guest backchain:");
        for (int depth = 0; depth < 16 && nextSp > sp && nextSp <= 0xFFFFFFFBu; ++depth) {
            uint32_t savedLr = 0;
            if (!ReadBackedGuest32(nextSp + 4u, savedLr)) break;
            msg.Text(depth ? " <- " : " ").Hex(savedLr);
            sp = nextSp;
            if (!ReadBackedGuest32(sp, nextSp)) break;
        }
        msg.Write();
    }
}

bool SnapshotCurrentCpu(CpuContext& out) noexcept {
    if (!t_current) return false;
    ToContext(*t_current, out);
    return true;
}

void FormatGuestBacktrace(std::ostream& os, const void* statePtr) noexcept {
    const State* s = statePtr ? static_cast<const State*>(statePtr) : t_current;
    if (!s) return;
    auto fmtPc = [&](uint32_t pc) {
        os << "0x" << std::hex << std::uppercase << std::setw(8) << std::setfill('0') << pc << std::dec
           << std::nouppercase;
        if (const auto* info = TranslatedFunctionRegistry::FindByAddressPtr(pc)) {
            if (info->name && info->name[0] != '\0') os << " (" << info->name << ")";
        }
    };
    if (g_engine) {
        poyo::GuestFrame frames[32]{};
        const size_t n = g_engine->WalkGuestFrames(*s, 0, frames, 32);
        if (n > 0) {
            os << "[poyo] guest call stack (host return frames):\n";
            for (size_t i = 0; i < n; ++i) {
                os << "  #" << std::setw(2) << std::setfill(' ') << i << " ret ";
                fmtPc(frames[i].returnPc);
                if (frames[i].callerEntryPc != 0) {
                    os << "  [region ";
                    fmtPc(frames[i].callerEntryPc);
                    os << "]";
                }
                os << "\n";
            }
        }
    }
    uint32_t sp = s->gpr[1];
    uint32_t nextSp = 0;
    if (ReadBackedGuest32(sp, nextSp) && nextSp > sp && nextSp <= 0xFFFFFFFBu) {
        os << "[poyo] guest EABI backchain (r1=0x" << std::hex << std::uppercase << std::setw(8) << std::setfill('0')
           << sp << std::dec << std::nouppercase << "):\n";
        for (int depth = 0; depth < 24 && nextSp > sp && nextSp <= 0xFFFFFFFBu; ++depth) {
            uint32_t savedLr = 0;
            if (!ReadBackedGuest32(nextSp + 4u, savedLr)) break;
            os << "  #" << std::setw(2) << std::setfill(' ') << depth << " sp=0x" << std::hex << std::uppercase
               << std::setw(8) << std::setfill('0') << nextSp << " lr=";
            fmtPc(savedLr);
            os << "\n";
            sp = nextSp;
            if (!ReadBackedGuest32(sp, nextSp)) break;
        }
    }
    auto dumpWords = [&](const char* label, uint32_t center) {
        if ((center & 3u) != 0) return;
        uint32_t probe = 0;
        if (!ReadBackedGuest32(center, probe)) return;
        os << "[poyo] guest words around " << label << " (0x" << std::hex << std::uppercase << std::setw(8)
           << std::setfill('0') << center << "):";
        for (int off = -8; off <= 8; off += 4) {
            uint32_t w = 0;
            if (ReadBackedGuest32(center + static_cast<uint32_t>(off), w)) {
                os << (off == 0 ? " [" : " ") << std::setw(8) << std::setfill('0') << w << (off == 0 ? "]" : "");
            }
        }
        os << std::dec << std::nouppercase << "\n";
    };
    dumpWords("pc", s->pc);
    if (s->lr != s->pc) dumpWords("lr", s->lr);
}

}  // namespace PoyoBridge

namespace BrawlDirtyMemory {
void PoyoCodeWritten(uint32_t canonical, size_t size) {
    PoyoBridge::HostWrote(canonical, static_cast<uint32_t>(size));
}
void PoyoCodeRestored(uint32_t canonical, size_t size) {
    PoyoBridge::IcInvalidate(canonical, static_cast<uint32_t>(size));
}
}  // namespace BrawlDirtyMemory
