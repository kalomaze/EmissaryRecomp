#pragma once
// Project+'s Gecko codes in the SDK's SI response handling (fn_801E6C38, which PADRead reaches through SI), for the
// PADRead that replaces the SDK's (hle/input/pad.cpp): the SDK's SI path never runs here, so a C2 code hooked into
// it never ran either. On Dolphin they rewrite each controller's response word before PADRead hands the status to
// the game:
// - 0x801E6D24, "Hold Start to Pause" (with "Allow Pausing When Set to Off", 0x800505C8, which writes 2 to
//   0x80584084 in a match whose pause is off): while that word is 2, START reaches the game only once it has been
//   held 50 frames (a timer per channel at 0x80584080 + 8 * chan; 0 again when START is up or the game is
//   paused). Brawl Online's Ranked has no pause because its plugin sets those timers back to 0 every match frame;
//   without the code a START press paused a recomp at once, in Ranked and in every match whose pause is off.
// - 0x801E6D1C, "Debug Start Input" (P+'s debug mode, 0x80583FFE bit 0): outside the debug mode, a START press
//   sets the halfword at 0x805A8A0A to 4 when it is not 0. In it, START never reaches the game (it is the debug
//   pause's button) and X + D-pad Up is START instead.
// - 0x801E6CD8, "Debug On the Fly Character Switcher": in the debug mode, B + D-pad Left / Right (by 10 with A
//   held) steps the character of the match setup's players on that port through the list at 0x80583FB0.
// They are emulated as written, only while guest memory holds the code (the code handler's branch at the hooked
// instruction, to a payload identical to P+'s), so another codeset, or the code switched off, changes nothing.
//
// The SDK also keeps each channel's last response in its input buffer (0x804DE4B0, 8 bytes a channel), and P+'s
// "Debug Controls" reads the buttons there (L + R + D-pad Down, START's debug pause, Z's frame advance...): with
// the buffer never written, the debug mode saw no input at all. PADRead writes it as SIGetResponse would, in the
// format PADRead asks for (analog mode 3) and with the bit Dolphin's controller always sets (0x0080).

#include "brawl_dirty_memory.h"
#include "memory.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <dolphin/pad.h>

namespace PplusSiCodes {

inline uint32_t BranchTarget(uint32_t at) {
    const uint32_t w = Memory::Read32(at);
    if ((w & 0xFC000003u) != 0x48000000u) return 0;
    uint32_t off = w & 0x03FFFFFCu;
    if (off & 0x02000000u) off |= 0xFC000000u;
    return at + off;
}

template <size_t N>
constexpr std::array<uint8_t, N * 4> ToBigEndianBytes(const uint32_t (&words)[N]) {
    std::array<uint8_t, N * 4> out{};
    for (size_t i = 0; i < N; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>(words[i] >> 24);
        out[i * 4 + 1] = static_cast<uint8_t>(words[i] >> 16);
        out[i * 4 + 2] = static_cast<uint8_t>(words[i] >> 8);
        out[i * 4 + 3] = static_cast<uint8_t>(words[i]);
    }
    return out;
}

template <size_t N>
inline bool Applied(uint32_t at, const std::array<uint8_t, N>& payloadBe) {
    const uint32_t target = BranchTarget(at);
    if (target < 0x80000000u || target > 0x81800000u - static_cast<uint32_t>(N)) return false;
#if MKW_LEAN_MEMORY
    const void* host = MemoryInline::LeanHost(target);
#else
    const void* host = Memory::GetPointer(target, static_cast<uint32_t>(N));
#endif
    return std::memcmp(host, payloadBe.data(), N) == 0;
}

// The payloads up to their last instruction (the handler's branch back follows).
inline constexpr uint32_t kHoldStartToPause[] = {
    0x3D608058, 0x616B4080, 0x818B0004, 0x2C0C0002, 0x40820048, 0x818DBCB0, 0x818C0018, 0x818C003C,
    0x2C0C0001, 0x4182002C, 0x540C00C7, 0x41820024, 0x7D8B202E, 0x2C0C0032, 0x40800020, 0x398C0001,
    0x7D8B212E, 0x3D801000, 0x7C0C0050, 0x4800000C, 0x39800000, 0x7D8B212E, 0x901E0000};
inline constexpr uint32_t kDebugStart[] = {
    0x7C03202E, 0x3CC08058, 0x60C63FFE, 0xA0A60000, 0x54A507FF, 0x3CC0805B, 0x60C68A0A, 0xA0A60000,
    0x40820010, 0x540700C7, 0x41A20038, 0x48000024, 0x3CE01000, 0x7CE738F8, 0x7C003839, 0x74070408,
    0x3D000408, 0x7C074000, 0x40A20018, 0x64001000, 0x2C050000, 0x41A2000C, 0x38A00004, 0xB0A60000};

inline constexpr uint32_t kCharacterSwitcher[] = {
    0x9421FFD8, 0xBF010008, 0x7D44402E, 0x7CC4412E, 0x7D4A50F8, 0x7D4A3039, 0x3FE08058, 0x63FF3FFE,
    0xA3DF0000, 0x57DE07FF, 0x41A200C4, 0x54DF018D, 0x41A200BC, 0x555F03DF, 0x41A2000C, 0x3B40FFFF,
    0x48000010, 0x555F039D, 0x41A200A4, 0x3B400001, 0x54DF01CF, 0x41A20008, 0x1F5A000A, 0x3F608058,
    0x637B3FB0, 0x3F009018, 0x63180F5C, 0x3BE00000, 0x3BFF0001, 0x2C1F0008, 0x41820074, 0x8F98005C,
    0x2C1C003E, 0x4182FFEC, 0x8BD80007, 0x3BDEFFFF, 0x7C1EE800, 0x4082FFDC, 0x3BC00000, 0x7F3BF0AE,
    0x7C19E000, 0x40A20038, 0x7FDED214, 0x2C1E002C, 0x41A00008, 0x3BDEFFD4, 0x2C1E0000, 0x40A00008,
    0x3BDE002C, 0x7F3BF0AE, 0x9B380000, 0x3B200000, 0x9B380005, 0x9B380006, 0x4BFFFF98, 0x3BDE0001,
    0x2C1E002C, 0x41A2FF8C, 0x4BFFFFB4, 0xBB010008, 0x38210028};

inline constexpr auto kHoldStartToPauseBe = ToBigEndianBytes(kHoldStartToPause);
inline constexpr auto kDebugStartBe = ToBigEndianBytes(kDebugStart);
inline constexpr auto kCharacterSwitcherBe = ToBigEndianBytes(kCharacterSwitcher);

constexpr uint32_t kInputBuffer = 0x804DE4B0u;  // the SDK's SI input buffer: two words per channel
constexpr uint32_t kCharacterList = 0x80583FB0u;  // 0x2C character ids
constexpr uint32_t kSetupPlayers = 0x90180FB8u;  // the match setup's players, 0x5C apart: id, ..., port + 1 at +7
constexpr uint32_t kHoldTimers = 0x80584080u;  // u32 per channel, 8 bytes apart; the word at +4
constexpr uint32_t kDebugFlags = 0x80583FFEu;
constexpr uint32_t kStartFlag = 0x805A8A0Au;
constexpr uint32_t kPauseState = 0x805A4420u - 0x4350u;  // r13 - 0x4350: the pause's state, +0x18, +0x3C = 1 paused

inline bool Paused() {
    const uint32_t p = Memory::Read32(kPauseState);
    if (p < 0x80000000u || p >= 0x81800000u) return false;
    const uint32_t q = Memory::Read32(p + 0x18);
    return q >= 0x80000000u && q < 0x81800000u && Memory::Read32(q + 0x3C) == 1;
}

inline void Write32(uint32_t addr, uint32_t v) {
    BrawlDirtyMemory::Mark(addr, 4);
    Memory::Write32(addr, v);
}

inline void Write8(uint32_t addr, uint8_t v) {
    if (Memory::Read8(addr) == v) return;
    BrawlDirtyMemory::Mark(addr, 1);
    Memory::Write8(addr, v);
}

inline void SwitchCharacter(uint32_t chan, int step) {
    for (uint32_t i = 0; i < 7; ++i) {
        const uint32_t player = kSetupPlayers + 0x5Cu * i;
        const uint8_t id = Memory::Read8(player);
        if (id == 0x3E || uint32_t(Memory::Read8(player + 7)) - 1 != chan) continue;
        for (int at = 0; at < 0x2C; ++at) {
            if (Memory::Read8(kCharacterList + uint32_t(at)) != id) continue;
            at += step;
            if (at >= 0x2C) at -= 0x2C;
            if (at < 0) at += 0x2C;
            Write8(player, Memory::Read8(kCharacterList + uint32_t(at)));
            Write8(player + 5, 0);
            Write8(player + 6, 0);
            break;
        }
    }
}

// Every channel's status as the SDK's PADRead would have it after those codes; the order is theirs.
inline void Apply(PADStatus* statuses) {
    const bool switcher = Applied(0x801E6CD8u, kCharacterSwitcherBe);
    const bool debugStart = Applied(0x801E6D1Cu, kDebugStartBe);
    const bool hold = Applied(0x801E6D24u, kHoldStartToPauseBe);
    for (uint32_t chan = 0; chan < PAD_CHANMAX; ++chan) {
        PADStatus& s = statuses[chan];
        if (s.err != PAD_ERR_NONE) continue;
        // The response SIGetResponse would have copied in, and 0x801E6CD8's code on its way.
        const uint32_t hi = uint32_t(uint16_t(s.button | 0x0080u)) << 16 | uint32_t(uint8_t(s.stickX + 128)) << 8 |
                            uint32_t(uint8_t(s.stickY + 128));
        const uint32_t lo = uint32_t(uint8_t(s.substickX + 128)) << 24 | uint32_t(uint8_t(s.substickY + 128)) << 16 |
                            uint32_t(s.triggerLeft) << 8 | uint32_t(s.triggerRight);
        const uint32_t buffer = kInputBuffer + 8 * chan;
        const uint32_t pressed = ~Memory::Read32(buffer) & hi;
        if (Memory::Read32(buffer) != hi) Write32(buffer, hi);
        if (Memory::Read32(buffer + 4) != lo) Write32(buffer + 4, lo);
        if (switcher && (Memory::Read16(kDebugFlags) & 1) != 0 && (hi & 0x02000000u) != 0) {
            const int step = (pressed & 0x00010000u) != 0 ? -1 : (pressed & 0x00020000u) != 0 ? 1 : 0;
            if (step != 0) SwitchCharacter(chan, (hi & 0x01000000u) != 0 ? step * 10 : step);
        }
    }
    if (!debugStart && !hold) return;
    for (uint32_t chan = 0; chan < PAD_CHANMAX; ++chan) {
        PADStatus& s = statuses[chan];
        const bool connected = s.err == PAD_ERR_NONE;
        bool start = connected && (s.button & PAD_BUTTON_START) != 0;
        if (debugStart && connected) {
            if ((Memory::Read16(kDebugFlags) & 1) != 0) {
                start = (s.button & (PAD_BUTTON_X | PAD_BUTTON_UP)) == (PAD_BUTTON_X | PAD_BUTTON_UP);
                s.button = uint16_t(start ? s.button | PAD_BUTTON_START : s.button & ~PAD_BUTTON_START);
            }
            if (start && Memory::Read16(kStartFlag) != 0) {
                BrawlDirtyMemory::Mark(kStartFlag, 2);
                Memory::Write16(kStartFlag, 4);
            }
        }
        if (!hold || Memory::Read32(kHoldTimers + 4) != 2) continue;
        const uint32_t timer = kHoldTimers + 8 * chan;
        if (Paused() || !start) {
            Write32(timer, 0);
            continue;
        }
        const uint32_t t = Memory::Read32(timer);
        if (t >= 50) continue;
        Write32(timer, t + 1);
        s.button = uint16_t(s.button & ~PAD_BUTTON_START);
    }
}

}  // namespace PplusSiCodes
