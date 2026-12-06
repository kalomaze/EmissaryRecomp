// Shared harness for the host-backend execution tests (x86-64 and AArch64): real guest memory (one for native code,
// one for the IR interpreter reference), an executable arena with the backend's stubs, test runtime symbols, and a
// differential runner that compiles an IR Function, runs it natively through the trampoline and compares State, guest
// memory and the dirty map with the IR interpreter (src/ir/ir_interp.h) on the same inputs.
//
// Native calls: the test lookup returns a registered region's offset for its pc, else the "fake stub": entered by a
// guest call it runs poyo_test_ir::FakeCallee and returns like the IR tests' fake callee; entered by a jump (an exit:
// the top frame is the trampoline's sentinel frame) it stores the pc and stops (kStatusStop).
#pragma once

#include "backend/backend.h"
#include "base/base.h"
#include "base/cpu_features.h"
#include "ir/ir.h"
#include "ir/ir_interp.h"
#include "ir/regalloc.h"
#include "mem/exec_memory.h"
#include "mem/guest_memory.h"
#include "poyo/state.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace poyo_exec {

using poyo::State;

// The guest range tests touch and compare (memory + dirty map): kMemBase - 0x1000 .. kMemBase + 0x2000.
inline constexpr uint32_t kCmpBase = 0x8000F000u;
inline constexpr uint32_t kCmpSize = 0x3000u;

struct BackendOptions {
    poyo::CpuFeatures features = poyo::HostCpuFeatures();  // x86-64 only
    bool farBranches = false;                              // AArch64 only
    uint32_t (*interpThunk)(State* s, uint32_t pc, uint32_t word) noexcept = nullptr;
};

struct BackendConfig {
    const char* name;
    BackendOptions options;
};

struct RunResult {
    uint32_t status = 0;      // trampoline status (native) / the equivalent for the reference
    uint32_t pc = 0;          // State::pc after
    uint32_t reason = 0;      // HostExit reason
};

class Harness {
public:
    // options.interpThunk defaults to FakeInterpThunk (the IR tests' FakeInterp, as RunFake uses).
    explicit Harness(const BackendOptions& options = {});
    ~Harness();
    bool ok() const { return ok_; }
    const std::string& error() const { return error_; }

    poyo::backend::Backend& backend() { return *backend_; }
    const poyo::ir::TargetRegs& target() const { return backend_->Target(); }
    poyo::GuestMemory& nat() { return *nat_; }
    poyo::GuestMemory& ref() { return *ref_; }
    poyo::Bus& natBus() { return natBus_; }
    poyo::Bus& refBus() { return refBus_; }
    poyo::ExecMemory& exec() { return *exec_; }
    const poyo::backend::StubOffsets& stubs() const { return stubs_; }
    uint8_t& validity() { return *exec_->Data(validity_); }

    // Allocates (with `t`, a subset of the backend's registers or the backend's own) and compiles. On failure returns
    // false with a message.
    bool Compile(const poyo::ir::Function& f, const poyo::ir::TargetRegs& t, uint32_t* offset,
                 std::string* error, poyo::ir::Allocation* allocOut = nullptr);
    void Register(uint32_t pc, uint32_t offset) { regions_[pc & 0x3FFFFFFCu] = offset; }
    void ClearRegions() { regions_.clear(); }
    // Drops compiled regions (keeps the stubs and the fake stub) when the arena is more than half full.
    void MaybeReset();

    // Native run from code offset `entry` (State::scratch bus / stack limit set here unless already set by the test).
    RunResult Enter(State& s, uint32_t entry);

    // Same random memory in both (words over the compared range), dirty maps cleared.
    void RandomizeMemory(uint64_t seed);
    // Compares memory bytes and dirty bytes of the compared range.
    bool SameMemory(std::string* diff);

    // Compiles f with `t`, runs it natively and through the IR interpreter (RunFake semantics: FakeInterp,
    // FakeCallee) on `init` under its FPSCR, and compares. memory: randomize from seed first when nonzero.
    bool Differential(const poyo::ir::Function& f, const poyo::ir::TargetRegs& t, const State& init,
                      std::string* diff, uint64_t memorySeed = 0);
    // The same with a function already compiled at `offset`.
    bool DifferentialCompiled(const poyo::ir::Function& f, uint32_t offset, const State& init,
                              std::string* diff, uint64_t memorySeed = 0);

    // Slow-store calls seen by each side's Bus (the recording slowStore performs the store too).
    uint32_t natSlowStores = 0, refSlowStores = 0;
    // Hook behaviour for the hook stub: returns the status (0 = guest return). Default: 0.
    uint32_t (*hookFn)(State* s, uint32_t pc) noexcept = nullptr;
    std::unordered_map<uint32_t, uint32_t> lookupCount;  // canonical pc -> lookups
    // Unknown pcs: false = the fake stub (FakeCallee on a call, stop on a jump); true = the exit stub (kStatusStop,
    // State::pc = the pc), i.e. the compile stub's stop path.
    bool stopOnUnknown = false;
    std::vector<uint32_t> hookPcs;
    std::unordered_map<uint32_t, uint32_t> hooks;  // pc -> use the hook stub

    struct BusUser {
        Harness* h;
        poyo::GuestMemory* m;
        bool native;
    };

private:
    friend uint32_t TestLookup(State* s, uint32_t pc) noexcept;
    friend uint32_t TestHook(State* s, uint32_t pc) noexcept;
    bool EmitFakeStub();

    bool ok_ = false;
    std::string error_;
    std::unique_ptr<poyo::GuestMemory> nat_, ref_;
    poyo::Bus natBus_{}, refBus_{};
    BusUser userNat_{}, userRef_{};
    std::unique_ptr<poyo::ExecMemory> exec_;
    std::unique_ptr<poyo::backend::Backend> backend_;
    poyo::backend::StubOffsets stubs_{};
    uint32_t validity_ = 0;
    uint32_t fakeStub_ = 0;
    uint32_t keep_ = 0;
    std::unordered_map<uint32_t, uint32_t> regions_;
};

// TargetRegs variants for register pressure: the backend's registers limited to the first nInt / nVec (0 = every
// non-constant value spilled, constants rematerialized).
poyo::ir::TargetRegs Limited(const poyo::ir::TargetRegs& full, uint32_t nInt, uint32_t nVec);

// Backend configurations every test runs:
//   x86-64: host features, baseline SSE2, and optionally each optional host feature alone off.
//   AArch64: default, and optionally far-branch mode (`includeFar`).
std::vector<BackendConfig> BackendConfigs(bool eachOff = false, bool includeFar = false);

uint32_t FakeInterpThunk(State* s, uint32_t pc, uint32_t word) noexcept;

}  // namespace poyo_exec
