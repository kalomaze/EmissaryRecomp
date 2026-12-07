// SPDX-License-Identifier: GPL-2.0-or-later
//
// gc_host I/O: DI (disc reads, inquiry, status), SI (four standard controllers driven by a script) and EXI (the IPL
// device's SRAM, RTC and UART; no memory cards).
#include "machine.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <ctime>

namespace gc {

// ------------------------------------------------------------------------------------------------- DI

void Machine::DiWrite(uint32_t off, uint32_t v) {
    switch (off) {
        case 0x00: {  // DISR: masks; DEINT / TCINT / BRKINT write 1 to clear
            const uint32_t disr = R32(0x6000);
            W32(0x6000, (disr & ~(v & 0x54u) & ~0x2Bu) | (v & 0x2Bu));
            DiInterrupts();
            return;
        }
        case 0x04: {  // DICVR: the cover is closed; CVRINT write 1 to clear
            const uint32_t c = R32(0x6004);
            W32(0x6004, ((c & ~(v & 4u) & ~2u) | (v & 2u)) & ~1u);
            DiInterrupts();
            return;
        }
        case 0x1C:  // DICR: TSTART runs the command at once
            W32(0x601C, v);
            if (v & 1) DiCommand();
            return;
        default: W32(0x6000 + off, v); return;
    }
}

void Machine::DiInterrupts() {
    const uint32_t s = R32(0x6000), c = R32(0x6004);
    SetCause(INT_DI, ((s & 0x10) && (s & 0x08)) || ((s & 0x04) && (s & 0x02)) || ((s & 0x40) && (s & 0x20)) ||
                         ((c & 4) && (c & 2)));
}

void Machine::DiCommand() {
    const uint32_t c0 = R32(0x6008), c1 = R32(0x600C);
    uint32_t mar = R32(0x6014) & 0x03FFFFE0u, len = R32(0x6018);
    std::vector<uint8_t> buf;
    switch (c0 >> 24) {
        case 0xA8: {  // read (subcommand 0x40: the disc ID, 32 bytes at 0)
            const bool id = (c0 & 0xFF) == 0x40;
            buf.resize(id ? 0x20 : len);
            disc_.Read(id ? 0 : uint64_t{c1} << 2, buf.data(), buf.size());
            break;
        }
        case 0x12:  // inquiry: drive revision 0x0002, device 0x0000, release date 2002-04-02
            buf.assign(0x20, 0);
            buf[1] = 0x02; buf[4] = 0x20; buf[5] = 0x02; buf[6] = 0x04; buf[7] = 0x02;
            break;
        case 0xE0: case 0xE2: W32(0x6020, 0); break;            // error / audio stream status: none
        case 0xAB: case 0xE1: case 0xE3: case 0xE4: break;      // seek, audio stream, stop motor, audio buffer
        default: Log("[di] unhandled command %08x %08x\n", c0, c1); break;
    }
    if (!buf.empty() && len) {
        const uint32_t n = std::min<uint32_t>(len, static_cast<uint32_t>(buf.size()));
        RamWrite(mar, buf.data(), n);
        W32(0x6014, mar + n);
        W32(0x6018, len - n);
    }
    W32(0x601C, R32(0x601C) & ~1u);
    W32(0x6000, R32(0x6000) | 0x10u);  // TCINT
    DiInterrupts();
}

// ------------------------------------------------------------------------------------------------- SI

// At each XFB copy: every port's buttons and stick for the next frame, from the script.
void Machine::PadFrame(uint64_t frame) {
    for (int c = 0; c < 4; ++c) {
        padButtons_[c] = 0;
        padStick_[c][0] = padStick_[c][1] = 0x80;
    }
    for (const PadStep& s : padScript)
        if (frame >= s.frame && frame < s.frame + s.frames) {
            padButtons_[s.port] |= s.buttons;
            if (s.x >= 0) {
                padStick_[s.port][0] = uint8_t(s.x);
                padStick_[s.port][1] = uint8_t(s.y);
            }
        }
    SiFillPads();
}

// A standard controller's poll response (analog mode 3): buttons | PAD_USE_ORIGIN, stick X, stick Y; C stick
// centred, triggers released.
void Machine::PadWords(int port, uint32_t* hi, uint32_t* lo) const {
    *hi = padStick_[port][1] | (uint32_t(padStick_[port][0]) << 8) | (uint32_t(padButtons_[port] | 0x0080u) << 16);
    *lo = 0x80800000u;
}

// Polling results are always fresh (SISR RDST on every channel): PADRead reads the input buffers whenever it likes.
void Machine::SiFillPads() {
    for (int c = 0; c < 4; ++c) {
        uint32_t hi, lo;
        PadWords(c, &hi, &lo);
        W32(0x6400 + c * 12 + 4, hi);
        W32(0x6400 + c * 12 + 8, lo);
    }
    W32(0x6438, 0x20202020u);
}

void Machine::SiWrite(uint32_t off, uint32_t v) {
    if (off >= 0x80 && off < 0x100) {  // the communication buffer
        W32(0x6400 + off, v);
        return;
    }
    switch (off) {
        case 0x34: {  // SICOMCSR: TCINT / RDSTINT write 1 to clear; TSTART runs the transfer at once
            uint32_t csr = (R32(0x6434) & ~(v & 0x90000000u)) & 0x90000000u;
            csr |= v & 0x6FFFFFFEu;
            if (v & 1) {
                SiTransfer((v >> 1) & 3u, (v >> 16) & 0x7Fu);
                csr |= 0x80000000u;
            }
            W32(0x6434, csr);
            SetCause(INT_SI, ((csr >> 31) & (csr >> 30) & 1u) || ((csr >> 28) & (csr >> 27) & 1u));
            return;
        }
        case 0x38: W32(0x6438, 0x20202020u); return;  // SISR: errors cleared, data fresh
        default: W32(0x6400 + off, v); return;        // output buffers, SIPOLL, SIEXILK
    }
}

// A command through the communication buffer to a standard controller, answered in place.
void Machine::SiTransfer(uint32_t chan, uint32_t outLen) {
    uint8_t* io = Mm(0x6480);
    const uint8_t cmd = outLen ? io[0] : 0;
    uint8_t resp[10] = {};
    uint32_t n = 0;
    switch (cmd) {
        case 0x00: case 0xFF:  // ID / reset: a standard controller
            resp[0] = 0x09;
            n = 3;
            break;
        case 0x40: {  // direct poll
            uint32_t hi, lo;
            PadWords(int(chan), &hi, &lo);
            for (int i = 0; i < 4; ++i) {
                resp[i] = uint8_t(hi >> (24 - 8 * i));
                resp[4 + i] = uint8_t(lo >> (24 - 8 * i));
            }
            n = 8;
            break;
        }
        case 0x41: case 0x42:  // origin / recalibrate: sticks centred, triggers released
            std::memset(resp + 2, 0x80, 4);
            n = 10;
            break;
        default: Log("[si] unhandled command %02x\n", cmd); break;
    }
    std::memcpy(io, resp, n);
}

// ------------------------------------------------------------------------------------------------- EXI

void Machine::SramInit() {
    // Dolphin's default SRAM (Sram.cpp): checksums, flags (stereo, set-up done), the memory card flash IDs.
    static const uint8_t s[0x40] = {
        0x00, 0x2C, 0xFF, 0xD0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x2C,
        'D', 'O', 'L', 'P', 'H', 'I', 'N', 'S', 'L', 'O', 'T', 'A', 'D', 'O', 'L', 'P', 'H', 'I', 'N', 'S', 'L',
        'O', 'T', 'B', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x6E, 0x6D, 0, 0, 0, 0};
    std::memcpy(sram_ + 4, s, sizeof s);
}

// One byte through the IPL device (channel 0, device 1), as Dolphin's CEXIIPL: a 4-byte command (bit 31 write,
// address in bits 6..30), then data: the ROM (fonts; not present here), the RTC + SRAM, the UART (OSReport).
uint8_t Machine::IplByte(ExiChan& c, uint8_t data) {
    if (c.cmdBytes < 4) {
        c.cmd = (c.cmd << 8) | data;
        if (++c.cmdBytes == 4) {  // the RTC: seconds since 2000-01-01
            const uint32_t rtc = static_cast<uint32_t>(std::time(nullptr) - 946684800);
            for (int i = 0; i < 4; ++i) sram_[i] = uint8_t(rtc >> (24 - 8 * i));
        }
        return 0xFF;
    }
    const bool write = c.cmd >> 31;
    const uint32_t addr = (c.cmd >> 6) & 0x1FFFFFFu;
    if (addr >= 0x800000 && addr < 0x800000 + sizeof sram_) {
        const uint32_t i = addr - 0x800000 + c.cursor++;
        if (i < sizeof sram_) {
            if (write) sram_[i] = data;
            else return sram_[i];
        }
    } else if (addr >= 0x800400 && addr < 0x800450 && write) {
        if (data == '\r' || data == '\n') {
            if (!uart_.empty()) std::fprintf(stderr, "[OSReport] %s\n", uart_.c_str());
            uart_.clear();
        } else if (data) {
            uart_ += char(data);
        }
    }
    return 0;
}

void Machine::ExiWrite(uint32_t off, uint32_t v) {
    const uint32_t ch = off / 0x14, reg = off % 0x14, base = 0x6800 + ch * 0x14;
    if (ch > 2) {
        W32(0x6800 + off, v);
        return;
    }
    ExiChan& c = exi_[ch];
    switch (reg) {
        case 0x00: {  // CSR: EXIINT / TCINT / EXTINT write 1 to clear; masks, clock, chip select
            uint32_t csr = c.csr & ~(v & 0x80Au);
            csr = (csr & 0x80Au) | (v & ~0x80Au & 0x3FF5u);
            const uint32_t sel = (csr >> 7) & 7;
            const int cs = sel ? std::countr_zero(sel) : -1;
            if (cs != c.cs) {
                c.cs = cs;
                c.cmdBytes = 0;
                c.cmd = 0;
                c.cursor = 0;
            }
            c.csr = csr;
            W32(base, csr & ~0x1000u);  // EXT clear: the memory card slots are empty
            ExiInterrupts();
            return;
        }
        case 0x0C: {  // CR: TSTART runs the transfer at once (DMA or up to 4 immediate bytes)
            W32(base + 0x0C, v);
            if (!(v & 1)) return;
            const uint32_t rw = (v >> 2) & 3;  // 0 read, 1 write, 2 read-write
            const bool ipl = ch == 0 && c.cs == 1;
            if (v & 2) {
                const uint32_t mar = R32(base + 4) & 0x03FFFFE0u, len = R32(base + 8);
                std::vector<uint8_t> b(len);
                if (rw == 1) RamRead(mar, b.data(), len);
                for (uint32_t i = 0; i < len; ++i) b[i] = ipl ? IplByte(c, b[i]) : 0xFF;
                if (rw == 0) RamWrite(mar, b.data(), len);
            } else {
                const uint32_t n = ((v >> 4) & 3) + 1, data = R32(base + 0x10);
                uint32_t out = 0;
                for (uint32_t i = 0; i < n; ++i) {
                    const uint8_t r = ipl ? IplByte(c, uint8_t(data >> (24 - 8 * i))) : 0xFF;
                    out |= uint32_t(r) << (24 - 8 * i);
                }
                if (rw != 1) W32(base + 0x10, out);
            }
            W32(base + 0x0C, v & ~1u);
            c.csr |= 0x8u;  // TCINT
            W32(base, c.csr & ~0x1000u);
            ExiInterrupts();
            return;
        }
        default: W32(base + reg, v); return;
    }
}

void Machine::ExiInterrupts() {
    bool on = false;
    for (const ExiChan& c : exi_)
        on |= ((c.csr >> 3) & (c.csr >> 2) & 1u) || ((c.csr >> 1) & c.csr & 1u) || ((c.csr >> 11) & (c.csr >> 10) & 1u);
    SetCause(INT_EXI, on);
}

}  // namespace gc
