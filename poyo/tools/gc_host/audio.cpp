// SPDX-License-Identifier: GPL-2.0-or-later
//
// gc_host audio: AI (the stream sample counter), the DSP's mailboxes and the microcode protocols the CPU side waits
// on (the ROM's boot handshake, the IPL's init microcode, AX's command lists; no mixing), ARAM DMA and audio DMA
// timing. Mail protocols as Dolphin's DSP HLE (ROM.cpp, INIT.cpp, AX.cpp).
#include "machine.h"

#include <algorithm>

namespace gc {

using namespace std::chrono;

// ------------------------------------------------------------------------------------------------- AI

// AISCNT counts stream samples while PSTAT is set: 48 kHz, or 32 kHz with AISFR.
uint32_t Machine::AiCount(Clock::time_point now) {
    if (!aiPlaying_) return aiBase_;
    const double rate = (R32(0x6C00) & 2) ? 32000.0 : 48000.0;
    return aiBase_ + static_cast<uint32_t>(duration<double>(now - aiSince_).count() * rate);
}

void Machine::AiWrite(uint32_t off, uint32_t v) {
    const auto now = Clock::now();
    if (off == 0x00) {  // AICR: AIINT write 1 to clear, SCRESET zeroes the counter
        uint32_t cr = R32(0x6C00);
        const uint32_t count = AiCount(now);
        cr = (cr & ~(v & 0x08u) & 0x08u) | (v & 0x77u);
        aiBase_ = (v & 0x20) ? 0 : count;
        aiSince_ = now;
        aiPlaying_ = cr & 1;
        // The SDK's AIInit (__AI_SRC_INIT) times single counter edges with interrupts off and retries until they
        // fall in the hardware's window: for a few ms after each AICR write the timer keeps AISCNT current
        // continuously instead of every 250 us.
        aiFineUntil_ = now + milliseconds(3);
        timerCv_.notify_all();
        W32(0x6C08, aiBase_);
        W32(0x6C00, cr & ~0x20u);
        SetCause(INT_AI, (cr >> 3) & (cr >> 2) & 1u);
        return;
    }
    if (off == 0x08) {
        aiBase_ = v;
        aiSince_ = now;
    }
    W32(0x6C00 + off, v);
}

void Machine::AiTimer(Clock::time_point now) {
    if (!aiPlaying_) return;
    const uint32_t prev = R32(0x6C08), count = AiCount(now), it = R32(0x6C0C);
    W32(0x6C08, count);
    const uint32_t cr = R32(0x6C00);
    if ((cr & 0x10) && it && prev < it && count >= it) {  // AIINTVLD: an interrupt when the counter passes AIIT
        W32(0x6C00, cr | 0x08);
        SetCause(INT_AI, (cr >> 2) & 1u);
    }
}

// ------------------------------------------------------------------------------------------------- DSP mailboxes

// DSP -> CPU: the queue's front, valid bit set, while the DSP runs. On hardware reading the low half pops the mail;
// guest loads here read Poyo's backing without side effects, so a mail is taken as read when the CPU next writes a
// mail to the DSP (DspMail). Both the ROM's boot handshake and AX's command-list exchange alternate that way.
void Machine::DspShowMail() {
    const bool valid = !toCpu_.empty() && !(dspcr_ & 4);
    if (valid) lastMail_ = toCpu_.front();
    W16(0x5004, uint16_t(((lastMail_ >> 16) & 0x7FFF) | (valid ? 0x8000 : 0)));
    W16(0x5006, uint16_t(lastMail_));
}

void Machine::DspPush(uint32_t mail, bool irq) {
    toCpu_.push_back(mail);
    if (irq) {
        dspcr_ |= 0x80;
        DspInterrupts();
    }
    DspShowMail();
}

void Machine::DspPop() {
    if (!toCpu_.empty()) toCpu_.pop_front();
    DspShowMail();
}

void Machine::DspInterrupts() {
    W16(0x500A, dspcr_);
    SetCause(INT_DSP, ((dspcr_ >> 1) & dspcr_ & (0x80 | 0x20 | 0x08)) != 0);  // DSP, ARAM, AID with their masks
}

void Machine::SetUcode(Ucode u) {
    ucode_ = u;
    toCpu_.clear();
    axState_ = 0;
    romNext_ = 0;
    if (u == Ucode::Rom) DspPush(0x8071FEED, false);       // the ROM, ready for a boot task
    else if (u == Ucode::Init) DspPush(0x80544348, false);  // the IPL's init microcode
    else DspPush(0xDCD10000, true);                          // AX: DSP_INIT
    Log("[dsp] microcode %s\n", u == Ucode::Rom ? "ROM" : u == Ucode::Init ? "INIT" : "AX");
}

// Dolphin's microcode hash (Common/Hash.cpp HashEctor), to name what a game boots.
static uint32_t HashEctor(const uint8_t* p, uint32_t len) {
    uint32_t crc = 0;
    for (uint32_t i = 0; i < len; ++i) {
        crc ^= p[i];
        crc = (crc << 3) | (crc >> 29);
    }
    return crc;
}

void Machine::DspMail(uint32_t mail) {
    DspPop();  // the CPU answering: it has read the mail it was shown
    switch (ucode_) {
        case Ucode::Rom:
            if (romNext_ == 0) {  // a boot task's mails come in (0x80F3xxxx, value) pairs
                if ((mail & 0xFFFF0000u) == 0x80F30000u) romNext_ = mail;
                else DspPush(0xFEEE0000u | (mail & 0xFFFF), false);
                return;
            }
            if (romNext_ == 0x80F3A001u) romRam_ = mail;
            else if (romNext_ == 0x80F3A002u) romLen_ = mail & 0xFFFF;
            else if (romNext_ == 0x80F3D001u) {  // the start pc: the task runs
                std::vector<uint8_t> code(romLen_);
                RamRead(romRam_, code.data(), romLen_);
                std::fprintf(stderr, "[dsp] boot task: %u bytes from %08x, hash %08x (run as AX)\n", romLen_, romRam_,
                             HashEctor(code.data(), romLen_));
                SetUcode(Ucode::Ax);
                return;
            }
            romNext_ = 0;
            return;
        case Ucode::Init: return;
        case Ucode::Ax:
            if (axState_ == 0) {  // 0xBABExxxx: a command list's size; its address follows
                if ((mail & 0xFFFF0000u) == 0xBABE0000u) axState_ = 1;
                else Log("[dsp] AX: unexpected mail %08x\n", mail);
            } else if (axState_ == 1) {
                ++axLists_;
                DspPush(0xDCD10002u, true);  // DSP_YIELD: the list is done (not mixed)
                axState_ = 2;
            } else {
                switch (mail | 0xCDD10000u) {
                    case 0xCDD10000u: DspPush(0xDCD10001u, true); axState_ = 0; break;  // resume: DSP_RESUME
                    case 0xCDD10001u: case 0xCDD10002u: SetUcode(Ucode::Rom); break;     // new microcode / reset
                    default: axState_ = 0; break;                                        // continue
                }
            }
            return;
    }
}

// ------------------------------------------------------------------------------------------------- DSP registers

void Machine::DspWrite16(uint32_t off, uint16_t v) {
    switch (off) {
        case 0x00: cpuMailHi_ = v; W16(0x5000, 0); return;  // CPU -> DSP: taken at once, never shown pending
        case 0x02:
            W16(0x5002, v);
            DspMail((uint32_t(cpuMailHi_) << 16) | v);
            return;
        case 0x0A: {  // DSPCR: AID / ARAM / DSP interrupts write 1 to clear; reset; init
            const uint16_t old = dspcr_;
            uint16_t n = (dspcr_ & 0x0A8) & ~(v & 0x0A8);
            n |= v & (0x001 | 0x002 | 0x004 | 0x010 | 0x040 | 0x100 | 0x400 | 0x800);
            if (v & 1) {  // reset: back to the ROM
                SetUcode(Ucode::Rom);
                n &= ~1u;
                aidOn_ = false;
            }
            if ((old & 0x800) && !(v & 0x800)) {  // DSPInit cleared: the init microcode, DSPInitCode for a moment
                SetUcode(Ucode::Init);
                n |= 0x400;
                initCodeClearTb_ = Tb() + 130;
            }
            dspcr_ = n;
            DspShowMail();
            DspInterrupts();
            return;
        }
        case 0x16: W16(0x5016, uint16_t(v | 1)); return;  // AR_MODE: bit 0 reads 1 (ARAM ready)
        case 0x2A: {  // ARAM DMA count, low half: the transfer (done at once)
            W16(0x502A, v);
            const uint32_t mm = R32(0x5020) & 0x03FFFFE0u, ar = R32(0x5024) & 0x03FFFFE0u, cnt = R32(0x5028);
            const uint32_t n = cnt & 0x03FFFFE0u;
            if (ar < aram_.size()) {
                const uint32_t m = std::min<uint32_t>(n, static_cast<uint32_t>(aram_.size()) - ar);
                if (cnt >> 31) RamWrite(mm, aram_.data() + ar, m);  // ARAM -> main memory
                else RamRead(mm, aram_.data() + ar, m);
            }
            W32(0x5028, cnt & 0x80000000u);
            dspcr_ |= 0x20;
            DspInterrupts();
            return;
        }
        case 0x36: {  // audio DMA: enable and block count (32 bytes = 8 stereo samples each)
            W16(0x5036, v);
            const bool was = aidOn_;
            aidOn_ = v & 0x8000;
            aidBlocks_ = v & 0x7FFF;
            if (aidOn_ && !was) {
                aidNext_ = Clock::now() + microseconds(50);
                timerCv_.notify_all();
            }
            W16(0x503A, uint16_t(aidBlocks_ ? aidBlocks_ - 1 : 0));
            return;
        }
        default: W16(0x5000 + off, v); return;
    }
}

void Machine::DspTimer(Clock::time_point now) {
    if ((dspcr_ & 0x400) && Tb() >= initCodeClearTb_) {
        dspcr_ &= ~0x400;
        W16(0x500A, dspcr_);
    }
    if (aidOn_ && now >= aidNext_) {  // a buffer played: 250 us per block (4 kHz, Dolphin's rate)
        dspcr_ |= 0x08;
        DspInterrupts();
        aidNext_ = now + microseconds(250) * std::max<uint32_t>(aidBlocks_, 1);
    }
}

}  // namespace gc
