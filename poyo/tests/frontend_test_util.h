// Frontend test support: a tiny PPC assembler, program setup, and the differential runner that executes a program in
// the reference interpreter and in compiled regions (BuildRegion -> Verify -> passes -> Verify -> the IR interpreter,
// plain and in allocated mode for an x86-64-like and an AArch64-like register file) and compares State and memory.
#pragma once

#include "case_gen.h"
#include "harness.h"
#include "ir_test_support.h"
#include "ppc_enc.h"
#include "state_test_util.h"

#include "frontend/frontend.h"
#include "ir/ir.h"
#include "ir/regalloc.h"
#include "isa/decode.h"
#include "mem/guest_memory.h"
#include "poyo/state.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace fe_test {

using Rng = poyo_test::Rng;
inline void RandomState(poyo::State& s, Rng& rng) { poyo_test::FillRandomState(s, rng); }
using poyo_test::SameState;
using poyo_test_ir::A64Regs;
using poyo_test_ir::kSpillBytes;
using poyo_test_ir::SetTiedIntOps;
using poyo_test_ir::X64Regs;

// Env var as a count (or the default).
inline uint64_t EnvCount(const char* name, uint64_t fallback) { return poyo_test::EnvU64(name, fallback); }

// --- encoders (forwarded from shared ppc_enc.h)
namespace enc {
using namespace poyo_test::ppc;
constexpr uint32_t D(Opcode op, uint32_t rd, uint32_t ra, int32_t simm) { return DForm(op, rd, ra, simm); }
constexpr uint32_t X(Opcode op, uint32_t rd, uint32_t ra, uint32_t rb, bool rc = false, bool oe = false) {
    return XForm(op, rd, ra, rb, rc, oe);
}
constexpr uint32_t Cmp(uint32_t crf, uint32_t ra, uint32_t rb, bool logical = false) {
    return CmpReg(crf, ra, rb, logical);
}
inline constexpr uint32_t kBctr = 0x4E800420u;
inline constexpr uint32_t kBctrl = 0x4E800421u;
}  // namespace enc

struct MemBlock {
    uint32_t address;
    std::vector<uint8_t> bytes;
};

// A program: words placed anywhere, memory images, an initial state, an entry and an end pc (the end pc's word is
// forced to 0, an invalid word, so compiled code leaves exactly where the reference interpreter stops).
struct Program {
    std::string name;
    uint32_t entry = 0x80003000u;
    uint32_t end = 0;
    std::vector<std::pair<uint32_t, uint32_t>> words;  // (address, word)
    std::vector<MemBlock> mem;
    poyo::State init{};
    uint64_t maxInstructions = 200000;
    poyo::frontend::RegionOptions options{};
    std::vector<std::pair<uint32_t, uint32_t>> compare;  // extra (address, size) ranges compared after the run
    bool dataWindows = true;  // zero / compare kData1 and kData2 (off for programs running over a loaded image)
};

// The data windows every program may use (zeroed before each run, compared after it).
inline constexpr uint32_t kData1 = 0x80100000u, kData2 = 0x90100000u, kDataSize = 0x10000u;

struct DiffStats {
    uint64_t programs = 0, compared = 0, skipped = 0;
    uint64_t regions = 0, refInstructions = 0, interpFallbacks = 0;
    uint64_t allocFailures = 0;   // regions run plain in the allocated modes because Allocate failed
    uint64_t selfModifying = 0;   // skipped: stores into protected code
};

class Differ {
public:
    Differ();
    // Runs `p` in the reference interpreter, then in compiled regions in every mode. Returns false (and a
    // description) on any difference or pipeline failure. Programs the reference does not finish within
    // maxInstructions are skipped (counted in stats().skipped).
    bool Run(const Program& p, std::string* diff);
    const DiffStats& stats() const { return stats_; }
    // Writes bytes into both memories once (a loaded executable the programs run over).
    // Every run then starts from exactly that image: blocks stores dirtied are restored (GuestMemory's dirty map).
    void LoadImage(uint32_t address, const uint8_t* bytes, uint32_t size);
    // Stores into [address, address + size) during compiled runs make the program "self-modifying": it is skipped
    // (the tests do not model invalidation; the runtime does).
    void ProtectCode(uint32_t address, uint32_t size);
    // Makes the guard after the guest window readable in both memories (POSIX only; returns false elsewhere), so a
    // multi-byte access to the window's last bytes reads zeros instead of faulting. Real code run on synthetic inputs
    // computes such addresses.
    bool ReadableWindowEnd();
    bool allocatedModes = true;

private:
    struct Compiled {
        poyo::ir::Function f;
        poyo::ir::Allocation alloc[2];
        bool allocated[2] = {false, false};
    };
    void Setup(poyo::GuestMemory& m, const Program& p);
    void RestoreImage(poyo::GuestMemory& m);
    // After a failure: runs the program region by region (plain mode), advancing the reference interpreter to each
    // region's exit pc and comparing State there; describes the first region whose exit state differs.
    std::string Lockstep(const Program& p);
    static void SlowStore(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept;
    bool codeWritten_ = false;
    std::vector<uint8_t> pristine_;  // MEM1 as loaded (image mode); MEM2 is restored to zero
    const Compiled* Compile(const Program& p, uint32_t pc, std::string* err);
    bool RunEngine(const Program& p, poyo::State& s, int mode, poyo::ir::ExitReason& reason, std::string* err);

    std::unique_ptr<poyo::GuestMemory> ref_, eng_;
    poyo::Bus refBus_{}, engBus_{};
    poyo::ir::TargetRegs targets_[2];
    std::unordered_map<uint32_t, std::unique_ptr<Compiled>> cache_;
    std::vector<std::pair<uint32_t, uint32_t>> lastRanges_;
    DiffStats stats_;
};

// Converts a generated oracle::Case into a runnable Program.
Program FromCase(const oracle::Case& c);

// Builds a synthetic main.dol differential Program at `pc` with random stack/scratch inputs.
Program MakeDolProgram(uint32_t pc, Rng& rng, uint64_t maxInstructions = 20000, const char* name = nullptr);

}  // namespace fe_test
