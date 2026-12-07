// SPDX-License-Identifier: GPL-2.0-or-later
//
// gc_host video: VI (beam position and display interrupts, from wall time), CP / PE (status, draw done, tokens) and
// the GX FIFO (CPU FIFO in RAM, walked by GxFifo).
#include "machine.h"

#include <algorithm>

namespace gc {

using namespace std::chrono;

uint32_t Machine::ViHlw() {  // half-line width, HTR0's low bits (in pixel clocks)
    const uint32_t v = R16(0x2006) & 0x1FF;
    return v ? v : 429;
}

// Half-lines in a frame, from the vertical timing registers as Dolphin computes them (both fields); 1050 (NTSC
// 480i) until the game has programmed them.
uint32_t Machine::ViHalflines() {
    const uint32_t vtr = R16(0x2000), equ = vtr & 0xF, acv = (vtr >> 4) & 0x3FF;
    const uint32_t vto = R32(0x200C), vte = R32(0x2010);
    const uint32_t odd = 3 * equ + (vto & 0x3FF) + 2 * acv + ((vto >> 16) & 0x3FF);
    const uint32_t even = 3 * equ + (vte & 0x3FF) + 2 * acv + ((vte >> 16) & 0x3FF);
    return equ && acv ? odd + even : 1050;
}

double Machine::ViHalflineSeconds() { return ViHlw() / ((R16(0x206C) & 1) ? 27.0e6 : 13.5e6); }

// The beam (DPV / DPH) and the display interrupts (DI0..DI3) for every half-line crossed since the last update.
void Machine::ViUpdate() {
    const uint32_t total = ViHalflines(), hlw = ViHlw();
    const double pos = duration<double>(Clock::now() - t0_).count() / ViHalflineSeconds();
    const uint64_t abs = static_cast<uint64_t>(pos);
    const uint32_t hl = static_cast<uint32_t>(abs % total);
    W16(0x202C, uint16_t(1 + hl / 2));
    W16(0x202E, uint16_t(1 + ((hl & 1) ? hlw : 0) + uint32_t((pos - double(abs)) * hlw)));
    if (viLastHalfline_ == 0 || abs - viLastHalfline_ > total) viLastHalfline_ = abs > 0 ? abs - 1 : 0;
    bool raised = false;
    for (uint64_t h = viLastHalfline_ + 1; h <= abs; ++h) {
        const uint32_t line = static_cast<uint32_t>(h % total);
        for (uint32_t& di : viDi_) {
            const uint32_t vct = (di >> 16) & 0x7FF, hct = di & 0x7FF;
            if (vct && 1 + line / 2 == vct && (line & 1) == (hct > hlw ? 1u : 0u)) {
                di |= 0x80000000u;
                raised = true;
            }
        }
    }
    viLastHalfline_ = abs;
    if (raised)
        for (int i = 0; i < 4; ++i) W32(0x2030 + 4 * i, viDi_[i]);
    ViInterrupts();
}

void Machine::ViInterrupts() {
    bool on = false;
    for (const uint32_t di : viDi_) on |= (di & 0x80000000u) && (di & 0x10000000u);  // status and enable
    SetCause(INT_VI, on);
}

void Machine::ViWrite16(uint32_t off, uint16_t v) {
    if (off >= 0x30 && off < 0x40) {  // DIn: writing its status bit 0 acknowledges the interrupt
        const int i = (off - 0x30) / 4;
        uint32_t r = viDi_[i];
        if (off & 2) r = (r & 0xFFFF0000u) | v;
        else r = (r & 0x8000FFFFu & ((v & 0x8000) ? 0xFFFFFFFFu : 0x7FFFFFFFu)) | (uint32_t(v & 0x7FFF) << 16);
        viDi_[i] = r;
        W32(0x2030 + 4 * i, r);
        ViInterrupts();
        return;
    }
    W16(0x2000 + off, v);
}

void Machine::CpWrite16(uint32_t off, uint16_t v) {
    W16(off, v);
    if (off == 0x00 || off == 0x02) W16(0x0000, 0x0014);  // status: GP read and command idle, no overflow
}

void Machine::PeInterrupts() {
    const uint16_t c = R16(0x100A);
    SetCause(INT_PE_TOKEN, (c & 4) && (c & 1));
    SetCause(INT_PE_FINISH, (c & 8) && (c & 2));
}

void Machine::PeWrite16(uint32_t off, uint16_t v) {
    if (off == 0x0A) {  // PE_CTRL: enables; token / finish status write 1 to clear
        const uint16_t c = R16(0x100A);
        W16(0x100A, uint16_t((c & 0xC & ~(v & 0xC)) | (v & 0x3)));
        PeInterrupts();
        return;
    }
    W16(0x1000 + off, v);
}

// BP writes from the FIFO walk (no lock held): PE state is this thread's, the interrupt causes are shared with the
// timer thread.
void Machine::PeBp(uint8_t reg, uint32_t v) {
    if (reg == 0x45) {  // draw done
        W16(0x100A, uint16_t(R16(0x100A) | 0x8));
        std::lock_guard l(mu_);
        PeInterrupts();
    } else if (reg == 0x47 || reg == 0x48) {  // token, token with interrupt
        W16(0x100E, uint16_t(v & 0xFFFF));
        if (reg == 0x48) {
            W16(0x100A, uint16_t(R16(0x100A) | 0x4));
            std::lock_guard l(mu_);
            PeInterrupts();
        }
    }
}

void Machine::BpThunk(void* user, uint8_t reg, uint32_t v, bool) {
    auto* m = static_cast<Machine*>(user);
    m->PeBp(reg, v);
    if (reg == 0x52 && (v & (1u << 14))) m->PadFrame(m->fifo_.xfbCopies + 1);  // an XFB copy: the next frame's input
}

// Gather-pipe bytes: into RAM at the CPU FIFO's write pointer, as the PI does, then walked. The GPU here consumes them
// at once, so the CP's read pointer follows the write pointer and the FIFO never fills.
void Machine::FifoWrite(const uint8_t* bytes, uint32_t size) {
    uint32_t w = piFifoWptr_;
    const bool ring = piFifoEnd_ > piFifoBase_;
    for (uint32_t i = 0; i < size;) {
        const uint32_t n = std::min(ring && piFifoEnd_ > w ? piFifoEnd_ - w : size - i, size - i);
        if (ring) RamWrite(w, bytes + i, n);
        w += n;
        i += n;
        if (ring && w >= piFifoEnd_) w = piFifoBase_;
    }
    piFifoWptr_ = w;
    W32(0x3014, w);
    W16(0x0034, uint16_t(w)); W16(0x0036, uint16_t(w >> 16));  // CP write pointer
    W16(0x0038, uint16_t(w)); W16(0x003A, uint16_t(w >> 16));  // CP read pointer
    W16(0x0030, 0); W16(0x0032, 0);                            // read-write distance
    fifo_.Push(bytes, size);
}

}  // namespace gc
