// SPDX-License-Identifier: GPL-2.0-or-later
// Poyo reference interpreter: loads, stores, string / multiple transfers, the reservation pair and cache-line
// operations. Ported from Dolphin's Interpreter_LoadStore.cpp and Interpreter_LoadStorePaired.cpp (Copyright 2008
// Dolphin Emulator Project, GPL-2.0-or-later); each case names the function it follows.
//
// Every access goes through the Bus (big-endian, masked into the window; stores take the store-policy slow path and
// set dirty marks), so the interpreter and compiled code see one memory model. No alignment or DSI exceptions
// (Jit64's fastmem has none either). Update forms write rD before rA, as Dolphin does, so the invalid forms rA = rD
// leave the address in rA; rA = 0 in an update form uses r0's value (Helper_Get_EA_U), not the literal 0.
#include "interp/interp_internal.h"
#include "isa/fp.h"

namespace poyo::interp::detail {

using isa::Opcode;

namespace {

POYO_FORCE_INLINE uint32_t EaD(const State& s, uint32_t w) noexcept {  // Helper_Get_EA
    const uint32_t ra = isa::Ra(w);
    return (ra ? s.gpr[ra] : 0u) + static_cast<uint32_t>(isa::Simm(w));
}
POYO_FORCE_INLINE uint32_t EaDU(const State& s, uint32_t w) noexcept {  // Helper_Get_EA_U
    return s.gpr[isa::Ra(w)] + static_cast<uint32_t>(isa::Simm(w));
}
POYO_FORCE_INLINE uint32_t EaX(const State& s, uint32_t w) noexcept {  // Helper_Get_EA_X
    const uint32_t ra = isa::Ra(w);
    return (ra ? s.gpr[ra] : 0u) + s.gpr[isa::Rb(w)];
}
POYO_FORCE_INLINE uint32_t EaXU(const State& s, uint32_t w) noexcept {  // Helper_Get_EA_UX
    return s.gpr[isa::Ra(w)] + s.gpr[isa::Rb(w)];
}

// The effective address of any D/X-form load or store, update forms included.
POYO_FORCE_INLINE uint32_t Ea(const State& s, uint32_t w, uint64_t flags) noexcept {
    if (flags & isa::kOpIndexed) return (flags & isa::kOpUpdate) ? EaXU(s, w) : EaX(s, w);
    return (flags & isa::kOpUpdate) ? EaDU(s, w) : EaD(s, w);
}

POYO_FORCE_INLINE uint64_t Bits(double d) noexcept { return BitCast<uint64_t>(d); }
POYO_FORCE_INLINE double Value(uint64_t bits) noexcept { return BitCast<double>(bits); }

// Interpreter::lswi / lswx: n bytes into rD, rD+1, ... (wrapping at r31), each register zeroed when its first byte
// arrives; no register is touched when n is 0 (hardware-confirmed in Dolphin's comment). rA in the range is
// overwritten like any other register (Dolphin does not skip it).
void LoadString(State& s, const Bus& bus, uint32_t ea, uint32_t n, uint32_t rd) noexcept {
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t reg = (rd + (i >> 2)) & 31u;
        const uint32_t shift = 24u - ((i & 3u) << 3);
        if ((i & 3u) == 0) s.gpr[reg] = 0;
        s.gpr[reg] |= uint32_t{BusRead8(bus, ea + i)} << shift;
    }
}

// Interpreter::Helper_StoreString (stswi / stswx): only aligned word writes, merging the bytes around a misaligned
// start or end with what memory holds, exactly as Dolphin does it (its MMU would widen sub-word uncached writes).
void StoreString(State& s, const Bus& bus, uint32_t ea, uint32_t n, uint32_t r) noexcept {
    if (n == 0) return;
    const uint32_t misalignBytes = ea & 3u;
    const uint32_t misalignBits = misalignBytes * 8u;
    uint32_t address = ea & ~3u;
    uint64_t value = 0;
    if (misalignBytes != 0) {
        value = uint64_t{BusRead32(bus, address)} << misalignBits;
        value &= 0xFFFFFFFF00000000ull;
        n += misalignBytes;
    }
    while (n >= 4) {
        value |= s.gpr[r];
        BusWrite32(bus, address, static_cast<uint32_t>(value >> misalignBits));
        value <<= 32;
        address += 4;
        n -= 4;
        r = (r + 1) & 31u;
    }
    if (n != 0) {
        if (n > misalignBytes) {
            value |= s.gpr[r];
            value <<= (n - misalignBytes) * 8u;
        } else {
            value >>= (misalignBytes - n) * 8u;
        }
        value &= 0xFFFFFFFF00000000ull;
        // A 32-bit shift in Dolphin (Read<u32> << n*8): the bytes beyond the word fall off.
        value |= static_cast<uint32_t>(BusRead32(bus, address) << (n * 8u));
        BusWrite32(bus, address, static_cast<uint32_t>(value >> (n * 8u)));
    }
}

// psq_l / psq_lu / psq_lx / psq_lux (Interpreter Helper_Dequantize): the GQR's load half picks type and scale. Jit64
// hands every psq_* with rA = 0 to the Interpreter (Jit64::psq_lXX / psq_stXX FALLBACK_IF(!a)), whose conversions
// differ (isa::PsqLoadValueInterp / PsqStoreValueInterp): `interp` selects those.
void QuantizedLoad(State& s, const Bus& bus, uint32_t ea, uint32_t gqrIndex, bool w, uint32_t fd,
                   bool interp) noexcept {
    const uint32_t gqr = s.gqr[gqrIndex & 7u];
    const uint32_t type = (gqr >> 16) & 7u;
    const uint32_t scale = (gqr >> 24) & 0x3Fu;
    uint8_t bytes[8] = {};
    uint32_t size = isa::PsqLoadSize(type, w);
    if (size > sizeof bytes) size = sizeof bytes;
    for (uint32_t i = 0; i < size; ++i) bytes[i] = BusRead8(bus, ea + i);
    const isa::Pair p =
        interp ? isa::PsqLoadValueInterp(bytes, type, scale, w) : isa::PsqLoadValue(bytes, type, scale, w);
    s.fpr[fd].ps0 = Bits(p.ps0);
    s.fpr[fd].ps1 = Bits(p.ps1);
}

// psq_st / psq_stu / psq_stx / psq_stux (Interpreter Helper_Quantize): the GQR's store half picks type and scale.
void QuantizedStore(State& s, const Bus& bus, uint32_t ea, uint32_t gqrIndex, bool w, uint32_t fs,
                    bool interp) noexcept {
    const uint32_t gqr = s.gqr[gqrIndex & 7u];
    const uint32_t type = gqr & 7u;
    const uint32_t scale = (gqr >> 8) & 0x3Fu;
    uint8_t bytes[8] = {};
    const isa::Pair value{Value(s.fpr[fs].ps0), Value(s.fpr[fs].ps1)};
    const uint32_t size = interp ? isa::PsqStoreValueInterp(bytes, value, type, scale, w)
                                 : isa::PsqStoreValue(bytes, value, type, scale, w);
    if (size != 0) BusWriteBytes(bus, ea, bytes, size > sizeof bytes ? sizeof bytes : size);
}

}  // namespace

void ExecMemory(State& s, const Bus& bus, uint32_t w, Opcode op) noexcept {
    const uint64_t flags = isa::Flags(op);
    const uint32_t rd = isa::Rd(w), ra = isa::Ra(w);
    uint32_t* const r = s.gpr;

    switch (op) {
        // --- integer loads: lbz, lhz, lha, lwz and their u / x / ux forms, byte-reversed loads
        case Opcode::Lbz:
        case Opcode::Lbzu:
        case Opcode::Lbzx:
        case Opcode::Lbzux:
        case Opcode::Lhz:
        case Opcode::Lhzu:
        case Opcode::Lhzx:
        case Opcode::Lhzux:
        case Opcode::Lha:
        case Opcode::Lhau:
        case Opcode::Lhax:
        case Opcode::Lhaux:
        case Opcode::Lwz:
        case Opcode::Lwzu:
        case Opcode::Lwzx:
        case Opcode::Lwzux:
        case Opcode::Lhbrx:
        case Opcode::Lwbrx: {
            const uint32_t ea = Ea(s, w, flags);
            uint32_t v;
            switch (isa::Info(op).memSize) {
                case 1: v = BusRead8(bus, ea); break;
                case 2: {
                    const uint16_t h = BusRead16(bus, ea);
                    if (flags & isa::kOpSignExtend)
                        v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(h)));
                    else if (flags & isa::kOpByteReverse)
                        v = Bswap16(h);
                    else
                        v = h;
                    break;
                }
                default: {
                    const uint32_t x = BusRead32(bus, ea);
                    v = (flags & isa::kOpByteReverse) ? Bswap32(x) : x;
                    break;
                }
            }
            r[rd] = v;
            if (flags & isa::kOpUpdate) r[ra] = ea;
            break;
        }

        // --- integer stores
        case Opcode::Stb:
        case Opcode::Stbu:
        case Opcode::Stbx:
        case Opcode::Stbux:
        case Opcode::Sth:
        case Opcode::Sthu:
        case Opcode::Sthx:
        case Opcode::Sthux:
        case Opcode::Stw:
        case Opcode::Stwu:
        case Opcode::Stwx:
        case Opcode::Stwux:
        case Opcode::Sthbrx:
        case Opcode::Stwbrx: {
            const uint32_t ea = Ea(s, w, flags);
            const uint32_t v = r[rd];
            switch (isa::Info(op).memSize) {
                case 1: BusWrite8(bus, ea, static_cast<uint8_t>(v)); break;
                case 2: {
                    const uint16_t h = static_cast<uint16_t>(v);
                    BusWrite16(bus, ea, (flags & isa::kOpByteReverse) ? Bswap16(h) : h);
                    break;
                }
                default: BusWrite32(bus, ea, (flags & isa::kOpByteReverse) ? Bswap32(v) : v); break;
            }
            if (flags & isa::kOpUpdate) r[ra] = ea;
            break;
        }

        // --- multiple and string (Interpreter::lmw / stmw / lswi / lswx / stswi / stswx)
        case Opcode::Lmw: {
            // The EA is computed once: an rA inside rD..r31 is loaded like the others and does not move the base.
            const uint32_t ea = EaD(s, w);
            for (uint32_t i = rd; i <= 31; ++i) r[i] = BusRead32(bus, ea + (i - rd) * 4u);
            break;
        }
        case Opcode::Stmw: {
            const uint32_t ea = EaD(s, w);
            for (uint32_t i = rd; i <= 31; ++i) BusWrite32(bus, ea + (i - rd) * 4u, r[i]);
            break;
        }
        case Opcode::Lswi: {
            const uint32_t nb = isa::Nb(w);
            LoadString(s, bus, ra ? r[ra] : 0u, nb == 0 ? 32u : nb, rd);
            break;
        }
        case Opcode::Lswx: LoadString(s, bus, EaX(s, w), s.xerByteCount & 0x7Fu, rd); break;
        case Opcode::Stswi: {
            const uint32_t nb = isa::Nb(w);
            StoreString(s, bus, ra ? r[ra] : 0u, nb == 0 ? 32u : nb, rd);
            break;
        }
        case Opcode::Stswx: StoreString(s, bus, EaX(s, w), s.xerByteCount & 0x7Fu, rd); break;

        // --- reservation (Interpreter::lwarx / stwcxd)
        case Opcode::Lwarx: {
            const uint32_t ea = EaX(s, w);
            r[rd] = BusRead32(bus, ea);
            s.reserve = 1;
            s.reserveAddress = ea;
            break;
        }
        case Opcode::Stwcx: {
            // Succeeds when the reservation is held for this address: store, drop the reservation, CR0 = EQ | SO.
            // A failure leaves the reservation as it is (Dolphin's behaviour) and CR0 = SO.
            const uint32_t ea = EaX(s, w);
            if (s.reserve && ea == s.reserveAddress) {
                BusWrite32(bus, ea, r[rd]);
                s.reserve = 0;
                SetCrField(s, 0, isa::kCrEq | (XerSo(s) ? isa::kCrSo : 0u));
            } else {
                SetCrField(s, 0, XerSo(s) ? isa::kCrSo : 0u);
            }
            break;
        }

        // --- external control (Interpreter::eciwx / ecowx): only with EAR[E] set (Dolphin raises a DSI otherwise,
        // which this engine does not deliver; the access is skipped).
        case Opcode::Eciwx:
            if (s.spr[spr::kEar] & 0x80000000u) r[rd] = BusRead32(bus, EaX(s, w));
            break;
        case Opcode::Ecowx:
            if (s.spr[spr::kEar] & 0x80000000u) BusWrite32(bus, EaX(s, w), r[rd]);
            break;

        // --- cache lines
        case Opcode::Dcbz:
        case Opcode::DcbzL: {
            // Interpreter::dcbz / dcbz_l -> MMU::ClearDCacheLine: 32 zero bytes at EA & ~31, through the Bus (so
            // dirty marks and the code-page slow path apply). dcbz_l zeroes the line in the locked cache on hardware
            // without a memory write-back; Dolphin (without dcache emulation) clears memory at EA, so does this. The
            // HID0[DCE] / HID2[LCE] checks and the optional low-MEM1 hack (off by default) are not modelled.
            static constexpr uint8_t kZero[32] = {};
            BusWriteBytes(bus, EaX(s, w) & ~31u, kZero, 32);
            break;
        }
        case Opcode::Icbi:
        case Opcode::Dcbst:
        case Opcode::Dcbf:
        case Opcode::Dcbi:
            // Interpreter::icbi invalidates the line in the JIT; dcbst / dcbf / dcbi do the same with the dcache off
            // ("a heuristic to compensate for the lack of precise L1 icache emulation"). Memory is unchanged.
            if (bus.invalidate) bus.invalidate(bus.user, EaX(s, w) & ~31u, 32);
            break;

        // --- floating-point loads (Interpreter::lfs ... lfdux): lfs widens the single and fills both lanes; lfd
        // replaces ps0 and keeps ps1.
        case Opcode::Lfs:
        case Opcode::Lfsu:
        case Opcode::Lfsx:
        case Opcode::Lfsux: {
            const uint32_t ea = Ea(s, w, flags);
            const uint64_t v = Bits(isa::ConvertToDouble(BusRead32(bus, ea)));
            s.fpr[rd].ps0 = v;
            s.fpr[rd].ps1 = v;
            if (flags & isa::kOpUpdate) r[ra] = ea;
            break;
        }
        case Opcode::Lfd:
        case Opcode::Lfdu:
        case Opcode::Lfdx:
        case Opcode::Lfdux: {
            const uint32_t ea = Ea(s, w, flags);
            s.fpr[rd].ps0 = BusRead64(bus, ea);
            if (flags & isa::kOpUpdate) r[ra] = ea;
            break;
        }

        // --- floating-point stores (Interpreter::stfs ... stfiwx): ps0 only.
        case Opcode::Stfs:
        case Opcode::Stfsu:
        case Opcode::Stfsx:
        case Opcode::Stfsux: {
            const uint32_t ea = Ea(s, w, flags);
            BusWrite32(bus, ea, isa::ConvertToSingle(Value(s.fpr[rd].ps0)));
            if (flags & isa::kOpUpdate) r[ra] = ea;
            break;
        }
        case Opcode::Stfd:
        case Opcode::Stfdu:
        case Opcode::Stfdx:
        case Opcode::Stfdux: {
            const uint32_t ea = Ea(s, w, flags);
            BusWrite64(bus, ea, s.fpr[rd].ps0);
            if (flags & isa::kOpUpdate) r[ra] = ea;
            break;
        }
        case Opcode::Stfiwx: BusWrite32(bus, EaX(s, w), static_cast<uint32_t>(s.fpr[rd].ps0)); break;

        // --- quantized paired singles (Interpreter::psq_l ... psq_stux). EA: (rA|0) + d12 or (rA|0) + rB; the
        // update forms use rA as is. HID2[LSQE] is not checked (games enable it at boot).
        case Opcode::PsqL: {
            const uint32_t ea = (ra ? r[ra] : 0u) + static_cast<uint32_t>(isa::PsqD(w));
            QuantizedLoad(s, bus, ea, isa::PsqI(w), isa::PsqW(w), rd, ra == 0);
            break;
        }
        case Opcode::PsqLu: {
            const uint32_t ea = r[ra] + static_cast<uint32_t>(isa::PsqD(w));
            QuantizedLoad(s, bus, ea, isa::PsqI(w), isa::PsqW(w), rd, ra == 0);
            r[ra] = ea;
            break;
        }
        case Opcode::PsqSt: {
            const uint32_t ea = (ra ? r[ra] : 0u) + static_cast<uint32_t>(isa::PsqD(w));
            QuantizedStore(s, bus, ea, isa::PsqI(w), isa::PsqW(w), rd, ra == 0);
            break;
        }
        case Opcode::PsqStu: {
            const uint32_t ea = r[ra] + static_cast<uint32_t>(isa::PsqD(w));
            QuantizedStore(s, bus, ea, isa::PsqI(w), isa::PsqW(w), rd, ra == 0);
            r[ra] = ea;
            break;
        }
        case Opcode::PsqLx: QuantizedLoad(s, bus, EaX(s, w), isa::PsqIx(w), isa::PsqWx(w), rd, ra == 0); break;
        case Opcode::PsqLux: {
            const uint32_t ea = EaXU(s, w);
            QuantizedLoad(s, bus, ea, isa::PsqIx(w), isa::PsqWx(w), rd, ra == 0);
            r[ra] = ea;
            break;
        }
        case Opcode::PsqStx: QuantizedStore(s, bus, EaX(s, w), isa::PsqIx(w), isa::PsqWx(w), rd, ra == 0); break;
        case Opcode::PsqStux: {
            const uint32_t ea = EaXU(s, w);
            QuantizedStore(s, bus, ea, isa::PsqIx(w), isa::PsqWx(w), rd, ra == 0);
            r[ra] = ea;
            break;
        }

        default: break;  // not a memory instruction (ExecuteOne dispatches by flags)
    }
}

}  // namespace poyo::interp::detail
