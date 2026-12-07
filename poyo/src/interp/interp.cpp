// SPDX-License-Identifier: GPL-2.0-or-later
// Poyo reference interpreter: dispatch, integer, condition register, branch and system instructions.
//
// The semantics are those of Brawl Online's Dolphin (brawlonline-test-all/dolphin, Source/Core/Core/PowerPC/
// Interpreter/*.cpp, Copyright 2008 Dolphin Emulator Project, GPL-2.0-or-later), ported function by function; each
// case names the Dolphin function it follows. Where Dolphin's Jit64 (what P+ sessions run) computes a different result
// than its interpreter, the comment says so and this file follows Jit64.
//
// Not modelled (no exception delivery exists in this engine; Wii games run in supervisor mode with translation on):
// program exceptions for privileged instructions with MSR[PR]=1, alignment exceptions (Jit64 has none either:
// fastmem), DSI, the FP-enabled exception after mtmsr / FPSCR writes, the decrementer.
#include "interp/interp_internal.h"
#include "mem/guest_map.h"

#include <bit>

namespace poyo::interp {

using isa::Opcode;
using namespace detail;

namespace {

constexpr uint32_t Rotl(uint32_t v, uint32_t n) noexcept {
    n &= 31u;
    return n == 0 ? v : (v << n) | (v >> (32u - n));
}

// Interpreter::Helper_Carry's question, asked exactly: does x + y + c carry out of 32 bits? Dolphin's interpreter
// gets addme / subfme with CA=1 wrong (Helper_Carry(a, carry - 1) drops the carry of 0xFFFFFFFF + 1); Jit64
// (Jit64::arithXex, an x86 ADC) gives the true carry, which is what this returns for every form.
constexpr bool CarryOut(uint32_t x, uint32_t y, uint32_t c) noexcept {
    return ((uint64_t{x} + uint64_t{y} + uint64_t{c}) >> 32) != 0;
}

// Interpreter_Integer.cpp HasAddOverflowed: x and y of one sign, the result of the other. Exact for x + y + c with
// c in {0, 1} (the subtract forms pass ~rA as x).
constexpr bool AddOverflow(uint32_t x, uint32_t y, uint32_t result) noexcept {
    return (((x ^ result) & (y ^ result)) >> 31) != 0;
}

// tw / twi condition (Interpreter::tw / twi).
constexpr bool TrapTaken(uint32_t to, int32_t a, int32_t b) noexcept {
    return (a < b && (to & 0x10u)) || (a > b && (to & 0x08u)) || (a == b && (to & 0x04u)) ||
           (static_cast<uint32_t>(a) < static_cast<uint32_t>(b) && (to & 0x02u)) ||
           (static_cast<uint32_t>(a) > static_cast<uint32_t>(b) && (to & 0x01u));
}

// The X/XO-form add family: rD = x + y + c with CA / OV / CR0 as the instruction asks.
POYO_FORCE_INLINE void AddForm(State& s, uint32_t w, uint32_t x, uint32_t y, uint32_t c, bool writesCa) noexcept {
    const uint32_t result = x + y + c;
    s.gpr[isa::Rd(w)] = result;
    if (writesCa) s.xerCa = CarryOut(x, y, c) ? 1 : 0;
    if (isa::Oe(w)) SetOv(s, AddOverflow(x, y, result));
    if (isa::Rc(w)) RecordCr0(s, result);
}

POYO_FORCE_INLINE void LogicalResult(State& s, uint32_t w, uint32_t value) noexcept {
    s.gpr[isa::Ra(w)] = value;
    if (isa::Rc(w)) RecordCr0(s, value);
}

uint64_t ReadTimebase(const Bus& bus) noexcept { return bus.timebase ? bus.timebase(bus.user) : 0; }

// Interpreter::mfspr. SPRs with a dedicated State field read it; the rest read State::spr.
uint32_t ReadSpr(State& s, const Bus& bus, uint32_t n) noexcept {
    switch (n) {
        case spr::kXer: return GetXer(s);
        case spr::kLr: return s.lr;
        case spr::kCtr: return s.ctr;
        case spr::kSrr0: return s.srr0;
        case spr::kSrr1: return s.srr1;
        case spr::kTbl:
        case spr::kTbu: {
            // Dolphin writes the whole fake time base into TL / TU, then reads the requested half.
            const uint64_t tb = ReadTimebase(bus);
            s.spr[spr::kTbl] = static_cast<uint32_t>(tb);
            s.spr[spr::kTbu] = static_cast<uint32_t>(tb >> 32);
            return s.spr[n];
        }
        case 937: return s.spr[953];   // UPMC1 mirrors PMC1
        case 938: return s.spr[954];   // UPMC2
        case 941: return s.spr[957];   // UPMC3
        case 942: return s.spr[958];   // UPMC4
        case 1010: return s.spr[n] & ~1u;  // IABR reads back with TE clear
        case spr::kDec: {
            uint32_t v = 0;
            if (bus.sprRead && bus.sprRead(bus.user, n, &v)) return s.spr[n] = v;
            return s.spr[n];
        }
        default:
            if (n >= spr::kGqr0 && n < spr::kGqr0 + 8) return s.gqr[n - spr::kGqr0];
            // WPAR is the embedder's (Dolphin derives its bit 0 from the gather pipe); here it reads as stored. DEC
            // asks the embedder (above) and reads as stored without a handler.
            return s.spr[n & 1023u];
    }
}

// Locked-cache DMA (Interpreter::mtspr SPR_DMAL -> MMU::DMA_MemoryToLC / DMA_LCToMemory), instantaneous like
// Dolphin's. The locked cache sits at guest 0xE0000000 (window offset 0x20000000), wrapping at 256 KiB. Only RAM is
// handled (Dolphin's EFB and MMIO cases are for addresses no Wii game DMAs to).
void LockedCacheDma(State& s, const Bus& bus) noexcept {
    const uint32_t dmau = s.spr[spr::kDmaU];
    const uint32_t dmal = s.spr[spr::kDmaL];
    if ((dmal & 0x2u) != 0) {  // DMA_T
        const uint32_t memAddress = dmau & ~31u;
        const uint32_t cacheAddress = dmal & ~31u;
        uint32_t blocks = ((dmau & 0x1Fu) << 2) | ((dmal >> 2) & 3u);
        if (blocks == 0) blocks = 128;
        const bool toCache = (dmal & 0x10u) != 0;  // DMA_LD
        const uint32_t total = blocks * 32u;
        const uint32_t cacheOff = cacheAddress & 0x3FFFFu;
        const uint32_t memCanon = guest::Canonical(memAddress);
        const bool memInMem1 = memCanon < layout::kMem1.size && total <= layout::kMem1.size - memCanon;
        const bool memInMem2 = memCanon >= layout::kMem2.windowOffset &&
                               memCanon < layout::kMem2.windowOffset + layout::kMem2.size &&
                               total <= (layout::kMem2.windowOffset + layout::kMem2.size) - memCanon;
        bool fast = bus.base != nullptr && (memInMem1 || memInMem2) && cacheOff + total <= layout::kLockedCache.size;
        const uint32_t dstCanon = toCache ? (layout::kLockedCache.windowOffset + cacheOff) : memCanon;
        const uint32_t srcCanon = toCache ? memCanon : (layout::kLockedCache.windowOffset + cacheOff);
        if (fast) {
            const uint8_t* policy = bus.Policy();
            for (uint32_t p = dstCanon >> layout::kPolicyShift, last = (dstCanon + total - 1) >> layout::kPolicyShift;
                 p <= last; ++p) {
                if (__atomic_load_n(&policy[p], __ATOMIC_RELAXED) != 0) {
                    fast = false;
                    break;
                }
            }
        }
        if (fast) {
            std::memcpy(bus.base + dstCanon, bus.base + srcCanon, total);
            uint8_t* dirty = bus.Dirty();
            const uint32_t first = dstCanon >> layout::kDirtyShift;
            const uint32_t last = (dstCanon + total - 1) >> layout::kDirtyShift;
            std::memset(dirty + first, 1, last - first + 1);
        } else {
            for (uint32_t i = 0; i < blocks; ++i) {
                const uint32_t lc = 0xE0000000u | ((cacheAddress + i * 32u) & 0x3FFFFu);
                const uint32_t mem = memAddress + i * 32u;
                uint8_t line[32];
                const uint32_t from = toCache ? mem : lc;
                for (uint32_t b = 0; b < 32; ++b) line[b] = BusRead8(bus, from + b);
                BusWriteBytes(bus, toCache ? lc : mem, line, 32);
            }
        }
        if (!toCache && bus.dmaWrite != nullptr) {
            bus.dmaWrite(bus.user, memAddress, total);
        }
    }
    s.spr[spr::kDmaL] = dmal & ~0x2u;  // DMA_T clears: the transfer is done
}

// Interpreter::mtspr (and Jit64::mtspr, which agrees for the SPRs it compiles).
void WriteSpr(State& s, const Bus& bus, uint32_t n, uint32_t value) noexcept {
    switch (n) {
        case spr::kXer: SetXer(s, value); return;
        case spr::kLr: s.lr = value; return;
        case spr::kCtr: s.ctr = value; return;
        case spr::kSrr0: s.srr0 = value; return;
        case spr::kSrr1: s.srr1 = value; return;
        default: break;
    }
    if (n >= spr::kGqr0 && n < spr::kGqr0 + 8) {
        s.gqr[n - spr::kGqr0] = value;
        return;
    }
    n &= 1023u;
    const uint32_t old = s.spr[n];
    s.spr[n] = value;
    switch (n) {
        // TL / TU: Dolphin stores the value and complains (read-only); TL_W / TU_W also write TL / TU and tell the
        // embedder (Bus::sprWrite), whose clock the time base is; so does DEC.
        case spr::kTblW: s.spr[spr::kTbl] = value; if (bus.sprWrite) bus.sprWrite(bus.user, n, value); break;
        case spr::kTbuW: s.spr[spr::kTbu] = value; if (bus.sprWrite) bus.sprWrite(bus.user, n, value); break;
        case spr::kDec: if (bus.sprWrite) bus.sprWrite(bus.user, n, value); break;
        case spr::kPvr: s.spr[n] = old; break;                       // read-only
        case spr::kHid0: s.spr[n] = value & ~(1u << 11); break;      // ICFI reads back clear (icache flash invalidate:
                                                                     // a no-op with write tracking)
        case spr::kHid1: s.spr[n] = value & 0xF8000000u; break;      // only bits 0..4 are writable
        case spr::kHid2: s.spr[n] = (value & 0xF0FF0000u) | (old & 0x0F000000u); break;  // DMAQL is read-only
        case spr::kDmaL: LockedCacheDma(s, bus); break;
        default: break;
    }
}

ir::ExitReason ExecuteOne(State& s, const Bus& bus, uint32_t pc, uint32_t w) noexcept {
    const Opcode op = isa::Decode(w);
    const uint64_t flags = isa::Flags(op);
    s.pc = pc + 4;

    if ((flags & (isa::kOpLoad | isa::kOpStore | isa::kOpInvalidate)) != 0) {
        ExecMemory(s, bus, w, op);
        return ir::ExitReason::None;
    }
    if ((flags & isa::kOpFloat) != 0) {
        ExecFloat(s, w, op);
        return ir::ExitReason::None;
    }

    const uint32_t rd = isa::Rd(w), ra = isa::Ra(w), rb = isa::Rb(w);
    uint32_t* const r = s.gpr;
    switch (op) {
        case Opcode::Invalid:
            s.pc = pc;
            return ir::ExitReason::Invalid;

        // --- integer immediate (Interpreter_Integer.cpp)
        case Opcode::Addi: r[rd] = (ra ? r[ra] : 0u) + static_cast<uint32_t>(isa::Simm(w)); break;
        case Opcode::Addis: r[rd] = (ra ? r[ra] : 0u) + (static_cast<uint32_t>(isa::Simm(w)) << 16); break;
        case Opcode::Addic:
        case Opcode::AddicRc: {  // Interpreter::addic / addic_rc
            const uint32_t a = r[ra], imm = static_cast<uint32_t>(isa::Simm(w));
            r[rd] = a + imm;
            s.xerCa = CarryOut(a, imm, 0) ? 1 : 0;
            if (op == Opcode::AddicRc) RecordCr0(s, r[rd]);
            break;
        }
        case Opcode::Subfic: {  // Interpreter::subfic: rD = SIMM - rA, CA = carry of ~rA + SIMM + 1
            const uint32_t a = r[ra], imm = static_cast<uint32_t>(isa::Simm(w));
            r[rd] = imm - a;
            s.xerCa = CarryOut(~a, imm, 1) ? 1 : 0;
            break;
        }
        case Opcode::Mulli:
            r[rd] = static_cast<uint32_t>(static_cast<int64_t>(static_cast<int32_t>(r[ra])) * isa::Simm(w));
            break;
        case Opcode::Cmpi:
            s.cr[isa::CrfD(w)] = isa::CrvCompare(static_cast<int32_t>(r[ra]), isa::Simm(w));
            break;
        case Opcode::Cmpli: s.cr[isa::CrfD(w)] = isa::CrvCompare(r[ra], isa::Uimm(w)); break;
        case Opcode::Ori: r[ra] = r[rd] | isa::Uimm(w); break;
        case Opcode::Oris: r[ra] = r[rd] | (isa::Uimm(w) << 16); break;
        case Opcode::Xori: r[ra] = r[rd] ^ isa::Uimm(w); break;
        case Opcode::Xoris: r[ra] = r[rd] ^ (isa::Uimm(w) << 16); break;
        case Opcode::AndiRc:
            r[ra] = r[rd] & isa::Uimm(w);
            RecordCr0(s, r[ra]);
            break;
        case Opcode::AndisRc:
            r[ra] = r[rd] & (isa::Uimm(w) << 16);
            RecordCr0(s, r[ra]);
            break;
        case Opcode::Twi:
            if (TrapTaken(isa::To(w), static_cast<int32_t>(r[ra]), isa::Simm(w))) {
                s.pc = pc;
                return ir::ExitReason::Trap;
            }
            break;

        // --- rotates (Interpreter::rlwimix / rlwinmx / rlwnmx)
        case Opcode::Rlwimi: {
            const uint32_t mask = isa::RotMask(isa::Mb(w), isa::Me(w));
            LogicalResult(s, w, (r[ra] & ~mask) | (Rotl(r[rd], isa::Sh(w)) & mask));
            break;
        }
        case Opcode::Rlwinm: {
            const uint32_t mask = isa::RotMask(isa::Mb(w), isa::Me(w));
            const uint32_t value = Rotl(r[rd], isa::Sh(w)) & mask;
            LogicalResult(s, w, value);
            // Jit64::rlwinmx stores CR0 without sign extension (needs_sext = MB == 0) on its general path, which a
            // wrapping mask (MB > ME, so bit 0 set with MB != 0) takes unless the pre-rotate mask is 0xFF / 0xFFFF:
            // a negative result reads GT, not LT. (A bc merged with it still branches on the sign; not modelled.)
            const uint32_t prerotate = (mask >> isa::Sh(w)) | (mask << ((32u - isa::Sh(w)) & 31u));
            if (isa::Rc(w) && isa::Mb(w) > isa::Me(w) && prerotate != 0xFFu && prerotate != 0xFFFFu)
                s.cr[0] = static_cast<int64_t>(uint64_t{value});
            break;
        }
        case Opcode::Rlwnm:
            LogicalResult(s, w, Rotl(r[rd], r[rb] & 31u) & isa::RotMask(isa::Mb(w), isa::Me(w)));
            break;

        // --- XO-form arithmetic (Interpreter::addx ... subfzex)
        case Opcode::Add: AddForm(s, w, r[ra], r[rb], 0, false); break;
        case Opcode::Addc: AddForm(s, w, r[ra], r[rb], 0, true); break;
        case Opcode::Adde: AddForm(s, w, r[ra], r[rb], s.xerCa, true); break;
        case Opcode::Addme: AddForm(s, w, r[ra], 0xFFFFFFFFu, s.xerCa, true); break;
        case Opcode::Addze: AddForm(s, w, r[ra], 0, s.xerCa, true); break;
        case Opcode::Subf: AddForm(s, w, ~r[ra], r[rb], 1, false); break;
        case Opcode::Subfc: AddForm(s, w, ~r[ra], r[rb], 1, true); break;
        case Opcode::Subfe: AddForm(s, w, ~r[ra], r[rb], s.xerCa, true); break;
        case Opcode::Subfme: AddForm(s, w, ~r[ra], 0xFFFFFFFFu, s.xerCa, true); break;
        case Opcode::Subfze: AddForm(s, w, ~r[ra], 0, s.xerCa, true); break;
        case Opcode::Neg: {  // Interpreter::negx
            const uint32_t a = r[ra];
            r[rd] = ~a + 1u;
            if (isa::Oe(w)) SetOv(s, a == 0x80000000u);
            if (isa::Rc(w)) RecordCr0(s, r[rd]);
            break;
        }
        case Opcode::Mullw: {  // Interpreter::mullwx
            const int64_t result = int64_t{static_cast<int32_t>(r[ra])} * int64_t{static_cast<int32_t>(r[rb])};
            r[rd] = static_cast<uint32_t>(result);
            if (isa::Oe(w)) SetOv(s, result < -0x80000000LL || result > 0x7FFFFFFFLL);
            if (isa::Rc(w)) RecordCr0(s, r[rd]);
            break;
        }
        case Opcode::Mulhw: {  // Interpreter::mulhwx
            const int64_t p = int64_t{static_cast<int32_t>(r[ra])} * int64_t{static_cast<int32_t>(r[rb])};
            r[rd] = static_cast<uint32_t>(static_cast<uint64_t>(p) >> 32);
            if (isa::Rc(w)) RecordCr0(s, r[rd]);
            break;
        }
        case Opcode::Mulhwu: {  // Interpreter::mulhwux
            r[rd] = static_cast<uint32_t>((uint64_t{r[ra]} * uint64_t{r[rb]}) >> 32);
            if (isa::Rc(w)) RecordCr0(s, r[rd]);
            break;
        }
        case Opcode::Divw: {  // Interpreter::divwx (Jit64::divwx agrees: SAR 31 of the dividend on overflow)
            const int32_t a = static_cast<int32_t>(r[ra]), b = static_cast<int32_t>(r[rb]);
            const bool overflow = b == 0 || (static_cast<uint32_t>(a) == 0x80000000u && b == -1);
            r[rd] = overflow ? (a < 0 ? 0xFFFFFFFFu : 0u) : static_cast<uint32_t>(a / b);
            if (isa::Oe(w)) SetOv(s, overflow);
            if (isa::Rc(w)) RecordCr0(s, r[rd]);
            break;
        }
        case Opcode::Divwu: {  // Interpreter::divwux
            const uint32_t a = r[ra], b = r[rb];
            r[rd] = b == 0 ? 0u : a / b;
            if (isa::Oe(w)) SetOv(s, b == 0);
            if (isa::Rc(w)) RecordCr0(s, r[rd]);
            break;
        }

        // --- logical, shifts, counts (Interpreter::andx ... srwx)
        case Opcode::And: LogicalResult(s, w, r[rd] & r[rb]); break;
        case Opcode::Andc: LogicalResult(s, w, r[rd] & ~r[rb]); break;
        case Opcode::Or: LogicalResult(s, w, r[rd] | r[rb]); break;
        case Opcode::Orc: LogicalResult(s, w, r[rd] | ~r[rb]); break;
        case Opcode::Nor: LogicalResult(s, w, ~(r[rd] | r[rb])); break;
        case Opcode::Nand: LogicalResult(s, w, ~(r[rd] & r[rb])); break;
        case Opcode::Eqv: LogicalResult(s, w, ~(r[rd] ^ r[rb])); break;
        case Opcode::Xor: LogicalResult(s, w, r[rd] ^ r[rb]); break;
        case Opcode::Cntlzw: LogicalResult(s, w, static_cast<uint32_t>(std::countl_zero(r[rd]))); break;
        case Opcode::Extsb:
            LogicalResult(s, w, static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(r[rd]))));
            break;
        case Opcode::Extsh:
            LogicalResult(s, w, static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(r[rd]))));
            break;
        case Opcode::Slw: {
            const uint32_t n = r[rb];
            LogicalResult(s, w, (n & 0x20u) ? 0u : r[rd] << (n & 31u));
            break;
        }
        case Opcode::Srw: {
            const uint32_t n = r[rb];
            LogicalResult(s, w, (n & 0x20u) ? 0u : r[rd] >> (n & 31u));
            break;
        }
        case Opcode::Sraw: {  // Interpreter::srawx: amounts 32..63 give all sign bits, CA = sign
            const uint32_t n = r[rb];
            const int32_t v = static_cast<int32_t>(r[rd]);
            uint32_t result;
            if (n & 0x20u) {
                result = v < 0 ? 0xFFFFFFFFu : 0u;
                s.xerCa = v < 0 ? 1 : 0;
            } else {
                const uint32_t sh = n & 31u;
                result = static_cast<uint32_t>(v >> sh);
                s.xerCa = (v < 0 && sh > 0 && (static_cast<uint32_t>(v) << (32u - sh)) != 0) ? 1 : 0;
            }
            LogicalResult(s, w, result);
            break;
        }
        case Opcode::Srawi: {  // Interpreter::srawix: CA = negative and a 1 bit shifted out
            const uint32_t sh = isa::Sh(w);
            const int32_t v = static_cast<int32_t>(r[rd]);
            s.xerCa = (v < 0 && sh > 0 && (static_cast<uint32_t>(v) << (32u - sh)) != 0) ? 1 : 0;
            LogicalResult(s, w, static_cast<uint32_t>(v >> sh));
            break;
        }
        case Opcode::Cmp:
            s.cr[isa::CrfD(w)] =
                isa::CrvCompare(static_cast<int32_t>(r[ra]), static_cast<int32_t>(r[rb]));
            break;
        case Opcode::Cmpl: s.cr[isa::CrfD(w)] = isa::CrvCompare(r[ra], r[rb]); break;
        case Opcode::Tw:
            if (TrapTaken(isa::To(w), static_cast<int32_t>(r[ra]), static_cast<int32_t>(r[rb]))) {
                s.pc = pc;
                return ir::ExitReason::Trap;
            }
            break;

        // --- condition register (Interpreter_SystemRegisters.cpp)
        case Opcode::Crand:
        case Opcode::Crandc:
        case Opcode::Creqv:
        case Opcode::Crnand:
        case Opcode::Crnor:
        case Opcode::Cror:
        case Opcode::Crorc:
        case Opcode::Crxor: {
            const bool a = isa::CrvGetBit(s.cr, isa::CrbA(w));
            const bool b = isa::CrvGetBit(s.cr, isa::CrbB(w));
            isa::CrvSetBit(s.cr, isa::CrbD(w), isa::CrvLogic(static_cast<uint32_t>(isa::CrLogicOp(op)), a, b));
            break;
        }
        case Opcode::Mcrf: s.cr[isa::CrfD(w)] = s.cr[isa::CrfS(w)]; break;  // the field value moves as is
        case Opcode::Mfcr: r[rd] = isa::CrvPack(s.cr); break;
        case Opcode::Mtcrf: {  // Interpreter::mtcrf: CRM bit 7 selects cr0
            const uint32_t crm = isa::Crm(w), v = r[rd];
            for (uint32_t f = 0; f < 8; ++f)
                if ((crm >> (7u - f)) & 1u) SetCrField(s, f, v >> ((7u - f) * 4u));
            break;
        }
        case Opcode::Mcrxr: {  // Interpreter::mcrxr: the field is [SO OV CA 0], then those XER bits clear
            SetCrField(s, isa::CrfD(w), GetXer(s) >> 28);
            s.xerCa = 0;
            s.xerSoOv = 0;
            break;
        }

        // --- branches (Interpreter_Branch.cpp)
        case Opcode::B: {  // Interpreter::bx
            if (isa::Lk(w)) s.lr = pc + 4;
            s.pc = static_cast<uint32_t>(isa::Li(w)) + (isa::Aa(w) ? 0u : pc);
            break;
        }
        case Opcode::Bc: {  // Interpreter::bcx
            const uint32_t bo = isa::Bo(w);
            if ((bo & isa::kBoDontDecrement) == 0) --s.ctr;
            const bool counter =
                (bo & isa::kBoDontDecrement) != 0 || ((s.ctr != 0) != ((bo & isa::kBoBranchIfCtr0) != 0));
            const bool condition = (bo & isa::kBoDontCheckCondition) != 0 ||
                                   isa::CrvGetBit(s.cr, isa::Bi(w)) == ((bo & isa::kBoBranchIfTrue) != 0);
            if (counter && condition) {
                if (isa::Lk(w)) s.lr = pc + 4;
                s.pc = static_cast<uint32_t>(isa::Bd(w)) + (isa::Aa(w) ? 0u : pc);
            }
            break;
        }
        case Opcode::Bclr: {  // Interpreter::bclrx: the target is read before LR is written
            const uint32_t bo = isa::Bo(w);
            if ((bo & isa::kBoDontDecrement) == 0) --s.ctr;
            const bool counter =
                (bo & isa::kBoDontDecrement) != 0 || ((s.ctr != 0) != ((bo & isa::kBoBranchIfCtr0) != 0));
            const bool condition = (bo & isa::kBoDontCheckCondition) != 0 ||
                                   isa::CrvGetBit(s.cr, isa::Bi(w)) == ((bo & isa::kBoBranchIfTrue) != 0);
            if (counter && condition) {
                s.pc = s.lr & ~3u;
                if (isa::Lk(w)) s.lr = pc + 4;
            }
            break;
        }
        case Opcode::Bcctr: {  // Interpreter::bcctrx (and Jit64::bcctrx): CTR is neither decremented nor tested
            const uint32_t bo = isa::Bo(w);
            const bool condition = (bo & isa::kBoDontCheckCondition) != 0 ||
                                   isa::CrvGetBit(s.cr, isa::Bi(w)) == ((bo & isa::kBoBranchIfTrue) != 0);
            if (condition) {
                s.pc = s.ctr & ~3u;
                if (isa::Lk(w)) s.lr = pc + 4;
            }
            break;
        }

        // --- system
        case Opcode::Sc: return ir::ExitReason::Syscall;  // s.pc = pc + 4 (Interpreter::sc raises EXCEPTION_SYSCALL)
        case Opcode::Rfi: {
            // Interpreter::rfi / Jit64::rfi: MSR takes SRR1's saved bits (Broadway saves more than the architecture
            // names), MSR[13] clears. Dolphin resumes at SRR0 as is; the low two bits are masked here as the
            // architecture does (rfi's NIA is SRR0[0..29] || 0b00); they are never set in practice.
            constexpr uint32_t kMask = 0x87C0FFFFu;
            s.msr = ((s.msr & ~kMask) | (s.srr1 & kMask)) & 0xFFFBFFFFu;
            s.pc = s.srr0 & ~3u;
            return ir::ExitReason::Rfi;
        }
        case Opcode::Mfmsr: r[rd] = s.msr; break;
        case Opcode::Mtmsr: s.msr = r[rd]; break;  // Dolphin then checks exceptions: the embedder's job
        case Opcode::Mfsr: r[rd] = s.sr[isa::Sr(w)]; break;
        case Opcode::Mtsr: s.sr[isa::Sr(w)] = r[rd]; break;
        case Opcode::Mfsrin: r[rd] = s.sr[(r[rb] >> 28) & 0xFu]; break;
        case Opcode::Mtsrin: s.sr[(r[rb] >> 28) & 0xFu] = r[rd]; break;
        case Opcode::Mfspr:
        case Opcode::Mftb:  // Interpreter::mftb is mfspr (the TBR field is encoded like SPR)
            r[rd] = ReadSpr(s, bus, isa::Spr(w));
            break;
        case Opcode::Mtspr: WriteSpr(s, bus, isa::Spr(w), r[rd]); break;

        // No architectural effect here: isync / sync / eieio order nothing in a sequential interpreter, dcbt /
        // dcbtst / dcba are hints, tlbie / tlbsync have no TLB to act on.
        case Opcode::Isync:
        case Opcode::Sync:
        case Opcode::Eieio:
        case Opcode::Dcbt:
        case Opcode::Dcbtst:
        case Opcode::Dcba:
        case Opcode::Tlbie:
        case Opcode::Tlbsync: break;

        default:
            // Every other opcode is a memory or floating-point one, dispatched above.
            s.pc = pc;
            return ir::ExitReason::Invalid;
    }
    return ir::ExitReason::None;
}

}  // namespace

ir::ExitReason Execute(State& s, const Bus& bus, uint32_t pc, uint32_t word) noexcept {
    return ExecuteOne(s, bus, pc, word);
}

ir::ExitReason Step(State& s, const Bus& bus) noexcept {
    const uint32_t pc = s.pc;
    // Instruction fetch outside [0x80000000, 0xA0000000) (guest_map.h IsFetchable): where Dolphin's boot IBATs map
    // nothing an ISI would follow; here it is an Invalid exit at that pc, nothing executed.
    if (!guest::IsFetchable(pc)) return ir::ExitReason::Invalid;
    return ExecuteOne(s, bus, pc, BusRead32(bus, pc));
}

ir::ExitReason Run(State& s, const Bus& bus, uint32_t stopPc, uint64_t maxInstructions, uint64_t* executed) noexcept {
    uint64_t n = 0;
    ir::ExitReason reason = ir::ExitReason::None;
    while (n < maxInstructions && s.pc != stopPc) {
        reason = Step(s, bus);
        ++n;
        if (reason != ir::ExitReason::None) break;
    }
    if (executed) *executed = n;
    return reason;
}

}  // namespace poyo::interp
