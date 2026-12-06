// Poyo AArch64 backend: backend::Backend over the region compiler (a64_compile.cpp) and the stubs (a64_stubs.cpp):
// placement in the code arena, position-dependent patches, W^X publication.
#include "backend/a64/a64_backend.h"

#include "backend/a64/a64_compile.h"
#include "isa/cr.h"
#include "isa/fp.h"
#include "runtime/jit_abi.h"

#include <cstring>

namespace poyo::a64 {
namespace {

class A64Backend final : public backend::Backend {
public:
    explicit A64Backend(const A64Options& options) noexcept : options_(options) {
        for (uint8_t r = 19; r <= 22; ++r) target_.intRegs.push_back(r);
        for (uint8_t r = 0; r <= 11; ++r) target_.intRegs.push_back(r);
        target_.intCallerSaved = 0x3FFFFull;  // x0-x17
        for (uint8_t r = 0; r <= 26; ++r) target_.vecRegs.push_back(r);
        target_.vecCallerSaved = 0xFFFFFFFFull;  // v8-v15 keep only 64 bits: caller-saved for V128 values
        target_.spillBytes = abi::kSpillBytes;
        // Integer ops whose first instruction reads every operand (later ones only the result or temporaries): the
        // result may reuse a dying `a`'s register (regalloc.h tiedOps), so loop updates need no edge move.
        for (ir::Op op : {ir::Op::Add, ir::Op::Sub, ir::Op::Mul, ir::Op::MulHS, ir::Op::MulHU, ir::Op::And, ir::Op::Or,
                          ir::Op::Xor, ir::Op::AndC, ir::Op::OrC, ir::Op::Nand, ir::Op::Nor, ir::Op::Eqv, ir::Op::Shl,
                          ir::Op::Shr, ir::Op::Sar, ir::Op::ShlI, ir::Op::ShrI, ir::Op::SarI, ir::Op::RotlI,
                          ir::Op::Rotl, ir::Op::Ubfx, ir::Op::Bfi, ir::Op::Cntlz, ir::Op::Extsb, ir::Op::Extsh,
                          ir::Op::Neg, ir::Op::Not,
                          ir::Op::FNeg, ir::Op::FAbs, ir::Op::FNabs, ir::Op::PsNeg, ir::Op::PsAbs, ir::Op::PsNabs,
                          ir::Op::Ps0, ir::Op::Ps1, ir::Op::Dup, ir::Op::InsertPs0, ir::Op::PsMerge00, ir::Op::PsMerge01,
                          ir::Op::PsMerge10, ir::Op::PsMerge11, ir::Op::MakePair, ir::Op::FCtiw, ir::Op::FCtiwz})
            target_.tiedOps[static_cast<size_t>(op)] = true;
    }

    const ir::TargetRegs& Target() const noexcept override { return target_; }

    bool EmitStubs(ExecMemory& exec, const backend::RuntimeSymbols& symbols, backend::StubOffsets& out,
                   std::string* error) noexcept override {
        Emitter e;
        backend::StubOffsets offsets;
        if (!EmitStubCode(symbols, e, offsets, error)) return false;
        const uint32_t size = static_cast<uint32_t>(e.words().size() * 4);
        const uint32_t at = exec.AllocCode(size, 16);
        if (at != 0) {
            if (error) *error = at == ExecMemory::kNoSpace ? "a64: code arena full" : "a64: stubs must be the first code";
            return false;
        }
        exec.BeginWrite();
        std::memcpy(exec.Writable(0), e.words().data(), size);
        exec.Publish(0, size);
        // The backend's data: GQR table (64 B), SDA base table (16 B), and read-only FP/CR constants.
        const uint32_t table = exec.AllocData(kConstTotalBytes, 64);
        if (table == ExecMemory::kNoSpace) {
            if (error) *error = "a64: data arena full";
            return false;
        }
        uint8_t* const d = exec.Data(table);
        std::memset(d, 0, kConstTotalBytes);
        const auto putPair64 = [&](uint32_t off, uint64_t v) {
            const uint64_t pair[2] = {v, v};
            std::memcpy(d + off, pair, sizeof pair);
        };
        putPair64(kConstBit27, 0x8000000ull);
        putPair64(kConstMaskF0, 0xFFFFFFFFF0000000ull);
        putPair64(kConstSignMask, 0x8000000000000000ull);
        static_assert(sizeof(isa::kCrvTable) == 128);
        std::memcpy(d + kConstCrvTable, isa::kCrvTable, sizeof(isa::kCrvTable));
        static_assert(sizeof(isa::kFrsqrteTable) == 256);
        std::memcpy(d + kConstFrsqrteTable, isa::kFrsqrteTable, sizeof(isa::kFrsqrteTable));
        static_assert(sizeof(isa::kFresTable) == 256);
        std::memcpy(d + kConstFresTable, isa::kFresTable, sizeof(isa::kFresTable));
        offsets.constData = table;
        offsets.gqrTable = table + kConstGqrTable;
        offsets.sdaTable = table + kConstSdaTable;
        offsets.dataEnd = exec.dataUsed();
        out = offsets;
        return true;
    }

    bool Compile(const ir::Function& f, const ir::Allocation& alloc, const backend::RegionEnv& env,
                 backend::CompiledCode& out, std::string* error) noexcept override {
        if (!env.exec || alloc.order.empty() || alloc.order[0] != 0) {
            if (error) *error = "a64: no ExecMemory or no entry block";
            return false;
        }
        if (alloc.spillBytesUsed > abi::kSpillBytes) {
            if (error) *error = "a64: allocation needs more spill bytes than State::scratch has";
            return false;
        }
        ExecMemory& exec = *env.exec;
        const uint64_t targetCapacity = env.targetArenaCapacity ? env.targetArenaCapacity : exec.codeCapacity();
        RegionCode rc;
        bool far = options_.farBranches;
        if (!CompileRegion(f, alloc, env, options_, targetCapacity, far, rc, error)) {
            if (far || !rc.rangeError) return false;
            far = true;  // a label branch did not reach: long forms everywhere
            if (!CompileRegion(f, alloc, env, options_, targetCapacity, far, rc, error)) return false;
        }
        std::vector<uint32_t>& hotWords = rc.e.words();
        std::vector<uint32_t>& coldWords = rc.cold.words();
        const uint32_t hotSize = static_cast<uint32_t>(hotWords.size() * 4);
        const uint32_t coldSize = static_cast<uint32_t>(coldWords.size() * 4);
        const uint32_t hotOff = exec.AllocCode(hotSize, 16);
        if (hotOff == ExecMemory::kNoSpace) {
            if (error) *error = "a64: code arena full";
            return false;
        }
        uint32_t coldOff = 0;
        if (coldSize > 0) {
            coldOff = exec.AllocCold(coldSize, 16);
            if (coldOff == ExecMemory::kNoSpace) {
                if (error) *error = "a64: cold code arena full";
                return false;
            }
        }
        const uint64_t hotBase = reinterpret_cast<uint64_t>(exec.Executable(hotOff));
        const uint64_t coldBase = coldSize > 0 ? reinterpret_cast<uint64_t>(exec.Executable(coldOff)) : 0;
        out.relocs.clear();
        out.relocs.reserve(rc.patches.size());
        for (const Patch& p : rc.patches) {
            std::vector<uint32_t>& words = p.cold ? coldWords : hotWords;
            const uint32_t bufOff = p.cold ? coldOff : hotOff;
            const uint64_t base = p.cold ? coldBase : hotBase;
            uint32_t& w = words[p.pos / 4];
            switch (p.kind) {
                case Patch::Adrp: {
                    const uint64_t target = reinterpret_cast<uint64_t>(exec.Data(p.aux));
                    const int64_t pages = static_cast<int64_t>(target >> 12) - static_cast<int64_t>((base + p.pos) >> 12);
                    if (pages < -(int64_t{1} << 20) || pages >= (int64_t{1} << 20)) {
                        if (error) *error = "a64: data arena out of ADRP reach";
                        return false;
                    }
                    const uint32_t v = static_cast<uint32_t>(pages);
                    w |= ((v & 3u) << 29) | (((v >> 2) & 0x7FFFFu) << 5);
                    words[p.pos / 4 + 1] |= static_cast<uint32_t>(target & 0xFFFu) << 10;  // ldrb / add: unscaled imm12
                    out.relocs.push_back(backend::Reloc{p.pos, p.aux, backend::RelocKind::A64Adrp, p.cold});
                    break;
                }
                case Patch::LinkSlotAdrp: {
                    const uint64_t target = reinterpret_cast<uint64_t>(exec.Data(p.slot));
                    const int64_t pages = static_cast<int64_t>(target >> 12) - static_cast<int64_t>((base + p.pos) >> 12);
                    if (pages < -(int64_t{1} << 20) || pages >= (int64_t{1} << 20)) {
                        if (error) *error = "a64: link slot out of ADRP reach";
                        return false;
                    }
                    const uint32_t v = static_cast<uint32_t>(pages);
                    w |= ((v & 3u) << 29) | (((v >> 2) & 0x7FFFFu) << 5);
                    words[p.pos / 4 + 1] |= static_cast<uint32_t>((target & 0xFFFu) >> 3) << 10;  // ldr x: scaled by 8
                    out.relocs.push_back(backend::Reloc{p.pos, p.aux, backend::RelocKind::A64LinkSlotAdrp, p.cold});
                    break;
                }
                case Patch::StubB26: {
                    const int64_t delta = static_cast<int64_t>(p.aux) - static_cast<int64_t>(bufOff) - p.pos;
                    if (!Emitter::BRelInRange(delta)) {
                        if (error) *error = "a64: stub out of branch reach";
                        return false;
                    }
                    w |= static_cast<uint32_t>(delta >> 2) & 0x03FFFFFFu;
                    out.relocs.push_back(backend::Reloc{p.pos, p.aux, backend::RelocKind::A64Branch26, p.cold});
                    break;
                }
                case Patch::HotToColdB26: {
                    const int64_t delta = static_cast<int64_t>(coldOff + p.aux) - static_cast<int64_t>(hotOff + p.pos);
                    if (!Emitter::BRelInRange(delta)) {
                        if (error) *error = "a64: hot-to-cold branch out of reach";
                        return false;
                    }
                    w |= static_cast<uint32_t>(delta >> 2) & 0x03FFFFFFu;
                    out.relocs.push_back(backend::Reloc{p.pos, p.aux, backend::RelocKind::A64HotToColdB26, false});
                    break;
                }
                case Patch::ColdToHotB26: {
                    const int64_t delta = static_cast<int64_t>(hotOff + p.aux) - static_cast<int64_t>(coldOff + p.pos);
                    if (!Emitter::BRelInRange(delta)) {
                        if (error) *error = "a64: cold-to-hot branch out of reach";
                        return false;
                    }
                    w |= static_cast<uint32_t>(delta >> 2) & 0x03FFFFFFu;
                    out.relocs.push_back(backend::Reloc{p.pos, p.aux, backend::RelocKind::A64ColdToHotB26, true});
                    break;
                }
            }
        }
        exec.BeginWrite();
        std::memcpy(exec.Writable(hotOff), hotWords.data(), hotSize);
        if (coldSize > 0) std::memcpy(exec.Writable(coldOff), coldWords.data(), coldSize);
        exec.Publish(hotOff, hotSize);
        if (coldSize > 0) exec.Publish(coldOff, coldSize);
        out.offset = hotOff;
        out.size = hotSize;
        out.coldOffset = coldOff;
        out.coldSize = coldSize;
        return true;
    }

    uint32_t EmitLeafHookStub(ExecMemory& exec, const backend::StubOffsets& stubs, const void* fn, void* user,
                              uint32_t pipeEmptyDelta, uint32_t* leafCursor = nullptr, uint32_t leafLimit = 0,
                              uint32_t* outSize = nullptr) noexcept override {
        if (!fn || stubs.leafHookFallback == 0) return 0;
        constexpr uint32_t kOffPc = static_cast<uint32_t>(offsetof(State, pc));
        constexpr uint32_t kOffLr = static_cast<uint32_t>(offsetof(State, lr));
        constexpr uint32_t kOffPipeCursor = abi::ScratchOffset(abi::kSlotPipeCursor);
        constexpr uint32_t kOffPipeLimit = abi::ScratchOffset(abi::kSlotPipeLimit);

        Emitter e;
        // Entered by guest call or jump with w0 = kNpc = guest pc. Save x30 into the frame first (jit_abi.h).
        e.LdSt(LS::STR_X, 30, SP, 8);
        auto jumpToStub = [&](uint32_t stubOff) {
            e.MovImm32(16, stubOff);
            e.AddReg(true, 16, kCode, 16);
            e.Br(16);
        };
        if (pipeEmptyDelta != 0) {
            const Label pipeOk = e.NewLabel();
            e.LdSt(LS::LDR_X, 16, kCtx, kOffPipeLimit);
            e.LdSt(LS::LDR_X, 17, kCtx, kOffPipeCursor);
            e.SubReg(true, 16, 16, 17);
            e.MovImm32(17, pipeEmptyDelta);
            e.CmpReg(true, 16, 17);
            e.BCond(Cond::EQ, pipeOk);
            jumpToStub(stubs.hookStub);
            e.Bind(pipeOk);
        }
        e.Mov(false, 19, kNpc);  // callee-saved guest pc for leafHookFallback
        e.LdSt(LS::STR_W, kNpc, kCtx, kOffPc);
        e.Mov(true, 0, kCtx);
        e.MovImm64(1, reinterpret_cast<uint64_t>(user));
        e.MovImm64(16, reinterpret_cast<uint64_t>(fn));
        e.Blr(16);
        e.Uxtb(0, 0);
        const Label retFast = e.NewLabel();
        e.Cbz(false, 0, retFast);
        jumpToStub(stubs.leafHookFallback);

        e.Bind(retFast);
        e.LdSt(LS::LDR_W, kNpc, kCtx, kOffLr);
        e.AndImm(false, kNpc, kNpc, ~uint32_t{3});
        e.LdStPair(LSP::LDP_X, 17, 30, SP, 0);
        e.CmpReg(false, 17, kNpc);
        const Label match = e.NewLabel();
        e.BCond(Cond::EQ, match);
        jumpToStub(stubs.hookMismatch);

        e.Bind(match);
        e.AddImm(true, SP, SP, 16);
        e.Ret();

        if (!e.Finish() || !e.ok()) return 0;
        const uint32_t size = static_cast<uint32_t>(e.words().size() * 4);
        uint32_t off = ExecMemory::kNoSpace;
        if (leafCursor && leafLimit > *leafCursor) {
            const uint32_t aligned = (*leafCursor + 15u) & ~15u;
            if (aligned <= leafLimit && size <= leafLimit - aligned) {
                off = aligned;
                *leafCursor = aligned + size;
            } else {
                return 0;
            }
        } else {
            off = exec.AllocCode(size, 16);
            if (off == ExecMemory::kNoSpace) return 0;
        }
        if (outSize) *outSize = size;
        exec.BeginWrite();
        std::memcpy(exec.Writable(off), e.words().data(), size);
        exec.Publish(off, size);
        return off;
    }

    const char* HelperStubName(size_t index) const noexcept override {
        static constexpr const char* kNames[kStubCount] = {
            "poyo_stub_store1",          "poyo_stub_store2",    "poyo_stub_store4",   "poyo_stub_store8",
            "poyo_stub_gqr_write",       "poyo_stub_psq_ld0",   "poyo_stub_psq_ld1",  "poyo_stub_psq_st0",
            "poyo_stub_psq_st1",         "poyo_stub_fetch_exit", "poyo_stub_reset",   "poyo_stub_dispatch",
            "poyo_stub_interp_exit",     "poyo_stub_single_nan", "poyo_stub_d2s",
        };
        return index < kStubCount ? kNames[index] : nullptr;
    }

private:
    A64Options options_;
    ir::TargetRegs target_;
};

}  // namespace

std::unique_ptr<backend::Backend> CreateA64Backend(const A64Options& options) noexcept {
    return std::make_unique<A64Backend>(options);
}

}  // namespace poyo::a64

namespace poyo::backend {
std::unique_ptr<Backend> CreateA64Backend() noexcept { return a64::CreateA64Backend(a64::A64Options{}); }
}  // namespace poyo::backend
