// SPDX-License-Identifier: GPL-2.0-or-later
//
// gc_host core: boot, the CPU thread (Poyo's exits, exception delivery), the timer thread, MMIO store dispatch.
#include "machine.h"

#include <algorithm>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>

namespace gc {

using namespace std::chrono;

bool g_verbose = false;

void Log(const char* fmt, ...) {
    if (!g_verbose) return;
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
}

// ------------------------------------------------------------------------------------------------- disc

bool Disc::Open(const char* path) {
    f_ = std::fopen(path, "rb");
    return f_ != nullptr;
}

Disc::~Disc() {
    if (f_) std::fclose(f_);
}

bool Disc::Read(uint64_t offset, void* dst, size_t size) {
    std::lock_guard l(mu_);
#if defined(_WIN32)
    if (_fseeki64(f_, static_cast<long long>(offset), SEEK_SET) != 0) return false;
#else
    if (fseeko(f_, static_cast<off_t>(offset), SEEK_SET) != 0) return false;
#endif
    return std::fread(dst, 1, size, f_) == size;
}

uint32_t Disc::Read32(uint64_t offset) {
    uint8_t b[4] = {};
    Read(offset, b, 4);
    return Be32(b);
}

// ------------------------------------------------------------------------------------------------- time, memory

constexpr double kTbHz = 40500000.0;  // the time base runs at a quarter of the 162 MHz bus

uint64_t Machine::Tb() const {
    return tbPreset_ + static_cast<uint64_t>(duration<double>(Clock::now() - t0_).count() * kTbHz);
}

void Machine::RamWrite(uint32_t phys, const void* src, uint32_t size) {
    eng_->Write(0x80000000u | (phys & 0x01FFFFFFu), src, size);  // invalidates compiled code it overwrites
}
void Machine::RamRead(uint32_t phys, void* dst, uint32_t size) { mem_->Read(0x80000000u | (phys & 0x01FFFFFFu), dst, size); }
uint32_t Machine::Ram32(uint32_t phys) {
    uint8_t b[4];
    RamRead(phys, b, 4);
    return Be32(b);
}
void Machine::RamW32(uint32_t phys, uint32_t v) {
    const uint8_t b[4] = {uint8_t(v >> 24), uint8_t(v >> 16), uint8_t(v >> 8), uint8_t(v)};
    RamWrite(phys, b, 4);
}

// ------------------------------------------------------------------------------------------------- PI, exceptions

void Machine::SetCause(uint32_t bit, bool on) {
    if (on) piCause_ |= bit;
    else piCause_ &= ~bit;
    W32(0x3000, piCause_);
    const bool pending = (piCause_ & piMask_) != 0;
    if (pending && !irqPending_.exchange(true)) eng_->RequestStop();
    if (!pending) irqPending_ = false;
}

void Machine::PiWrite(uint32_t off, uint32_t v) {
    switch (off) {
        case 0x00: piCause_ &= ~v; SetCause(0, false); break;  // INTSR: write 1 to acknowledge
        case 0x04: piMask_ = v; W32(0x3004, v); SetCause(0, false); break;
        case 0x0C: piFifoBase_ = v & 0x03FFFFE0u; W32(0x300C, v); break;
        case 0x10: piFifoEnd_ = v & 0x03FFFFE0u; W32(0x3010, v); break;
        case 0x14: piFifoWptr_ = v & 0x03FFFFE0u; W32(0x3014, v); break;
        default: W32(0x3000 + off, v); break;
    }
}

// Exception entry as the 750CL takes it: SRR0 = the instruction to resume at, SRR1 = MSR's saved bits, MSR with EE,
// PR, FP, the trace / FP exception modes, IR and DR cleared. The handler runs at its physical vector; Poyo fetches
// only from the cached view, so it runs there at 0x80000000 | vector (the same memory).
void Machine::Exception(uint32_t vector, uint32_t srr1Extra) {
    st_.srr0 = st_.pc;
    st_.srr1 = (st_.msr & 0x87C0FFFFu) | srr1Extra;
    st_.msr &= ~0x04EF36u;
    st_.pc = 0x80000000u | vector;
    ++exceptions_[(vector >> 8) & 15];
}

void Machine::CheckInterrupts() {
    if (!(st_.msr & 0x8000u)) return;  // MSR[EE]
    std::lock_guard l(mu_);
    if (piCause_ & piMask_) {
        Exception(0x500);
        return;
    }
    if (decPending_) {
        decPending_ = false;
        Exception(0x900);
    }
}

// ------------------------------------------------------------------------------------------------- DEC, time base

bool Machine::SprRead(void* user, uint32_t spr, uint32_t* value) noexcept {
    auto* m = static_cast<Machine*>(user);
    if (spr != poyo::spr::kDec) return false;
    std::lock_guard l(m->mu_);
    *value = m->DecNow();
    return true;
}

void Machine::SprWrite(void* user, uint32_t spr, uint32_t value) noexcept {
    auto* m = static_cast<Machine*>(user);
    std::lock_guard l(m->mu_);
    if (spr == poyo::spr::kDec) {
        const uint32_t old = m->DecNow();
        m->decValue_ = value;
        m->decTb_ = m->Tb();
        if (!(old & 0x80000000u) && (value & 0x80000000u)) m->decPending_ = true;  // written negative: at once
        m->decArmed_ = !(value & 0x80000000u);
        m->timerCv_.notify_all();
    } else if (spr == poyo::spr::kTblW || spr == poyo::spr::kTbuW) {
        // The OS sets the time base at boot (OSSetTime): the clock continues from the value written.
        uint64_t tb = m->Tb();
        if (spr == poyo::spr::kTblW) tb = (tb & 0xFFFFFFFF00000000ull) | value;
        else tb = (tb & 0xFFFFFFFFull) | (uint64_t{value} << 32);
        m->tbPreset_ += tb - m->Tb();
    }
}

uint64_t Machine::TimebaseThunk(void* user) noexcept { return static_cast<Machine*>(user)->Tb(); }

// ------------------------------------------------------------------------------------------------- MMIO stores

void Machine::Note(uint32_t address, uint32_t size, uint64_t v) {
    char k[32];
    std::snprintf(k, sizeof k, "%08x/%u", address, size);
    if (unhandled_.emplace(k, v).second) Log("[mmio] write %s = %llx\n", k, static_cast<unsigned long long>(v));
}

void Machine::StoreThunk(void* user, uint32_t address, const uint8_t* bytes, uint32_t size) noexcept {
    static_cast<Machine*>(user)->Store(address, bytes, size);
}

// A guest store into the MMIO window. Registers are written into Poyo's backing (what guest loads read); a device
// with side effects acts on the write. The CP / PE / VI / DSP / MI blocks are 16-bit registers, the others 32-bit;
// wider or narrower stores are split or merged as the bus does.
void Machine::Store(uint32_t address, const uint8_t* bytes, uint32_t size) {
    const uint32_t a = 0xCC000000u | (address & 0x00FFFFFFu);
    // The FIFO touches only this thread's state (the PE handler locks for its interrupts).
    if ((a & 0xFFFFF000u) == 0xCC008000u) {
        FifoWrite(bytes, size);
        return;
    }
    std::lock_guard l(mu_);
    if (size == 32) return;  // dcbz
    uint64_t v = 0;
    for (uint32_t i = 0; i < size; ++i) v = (v << 8) | bytes[i];
    const uint32_t off = a & 0xFFFFu;
    auto w16 = [&](uint32_t o, uint16_t x) {
        switch (o & 0xF000) {
            case 0x0000: CpWrite16(o, x); break;
            case 0x1000: PeWrite16(o & 0xFFF, x); break;
            case 0x2000: ViWrite16(o & 0xFFF, x); break;
            case 0x4000: W16(o, x); break;  // memory interface: no model needed
            case 0x5000: DspWrite16(o & 0xFFF, x); break;
            default: Note(0xCC000000u | o, 2, x); break;
        }
    };
    auto w32 = [&](uint32_t o, uint32_t x) {
        if (o >= 0x3000 && o < 0x3100) PiWrite(o - 0x3000, x);
        else if (o >= 0x6000 && o < 0x6040) DiWrite(o - 0x6000, x);
        else if (o >= 0x6400 && o < 0x6500) SiWrite(o - 0x6400, x);
        else if (o >= 0x6800 && o < 0x6840) ExiWrite(o - 0x6800, x);
        else if (o >= 0x6C00 && o < 0x6C20) AiWrite(o - 0x6C00, x);
        else Note(0xCC000000u | o, 4, x);
    };
    const bool is16 = off < 0x3000 || (off & 0xF000) == 0x4000 || (off & 0xF000) == 0x5000;
    if (is16) {
        if (size == 2) w16(off, uint16_t(v));
        else if (size == 4) { w16(off, uint16_t(v >> 16)); w16(off + 2, uint16_t(v)); }
        else if (size == 8) { for (uint32_t i = 0; i < 4; ++i) w16(off + 2 * i, uint16_t(v >> (48 - 16 * i))); }
        else if (size == 1) {
            uint16_t cur = R16(off & ~1u);
            cur = (off & 1) ? uint16_t((cur & 0xFF00) | uint8_t(v)) : uint16_t((cur & 0xFF) | (v << 8));
            w16(off & ~1u, cur);
        }
    } else {
        if (size == 4) w32(off, uint32_t(v));
        else if (size == 8) { w32(off, uint32_t(v >> 32)); w32(off + 4, uint32_t(v)); }
        else {
            const uint32_t cur = R32(off & ~3u);
            const uint32_t shift = (4 - size - (off & 3)) * 8, mask = (size == 1 ? 0xFFu : 0xFFFFu) << shift;
            w32(off & ~3u, (cur & ~mask) | ((uint32_t(v) << shift) & mask));
        }
    }
}

// ------------------------------------------------------------------------------------------------- timer thread

void Machine::TimerLoop() {
    std::unique_lock l(mu_);
    auto nextTick = Clock::now(), nextIrqStop = nextTick;
    while (!quit_) {
        const auto now = Clock::now();
        ViUpdate();
        DspTimer(now);
        AiTimer(now);
        if (decArmed_ && Tb() >= decTb_ + decValue_ + 1) {
            decArmed_ = false;
            decPending_ = true;
        }
        // A stop drops every published dispatch entry (Engine::RequestStop): ask for one while an interrupt is
        // pending, at most every 0.5 ms, and every 100 ms for the status line. (State::msr is not current while
        // compiled code runs, so whether the guest has MSR[EE] set is only known once it has stopped.)
        const bool pending = decPending_ || irqPending_;
        if ((pending && now >= nextIrqStop) || now >= nextTick) {
            eng_->RequestStop();
            nextIrqStop = now + microseconds(500);
            if (now >= nextTick) nextTick = now + milliseconds(100);
        }
        if (aiPlaying_ && now < aiFineUntil_) {  // AISCNT edges the guest may be timing (AiWrite): keep it current
            l.unlock();
            std::this_thread::yield();
            l.lock();
        } else {
            timerCv_.wait_for(l, microseconds(250));
        }
    }
}

// ------------------------------------------------------------------------------------------------- boot

bool Machine::Init(const char* discPath, const Options& options) {
    opt_ = options;
    if (!disc_.Open(discPath)) {
        std::fprintf(stderr, "cannot open %s\n", discPath);
        return false;
    }
    char id[7] = {};
    disc_.Read(0, id, 6);
    uint8_t magic[4] = {};
    disc_.Read(0x1C, magic, 4);
    if (Be32(magic) != 0xC2339F3Du) {
        std::fprintf(stderr, "%s: not a GameCube disc image\n", discPath);
        return false;
    }
    poyo::EngineOptions o;
    o.jit = !opt_.ir;
    o.gatherPipeAddress = 0xCC008000u;
    o.pollLoops = true;       // interrupts are delivered between runs: a loop waiting for one must be stoppable
    o.idleExit = true;        // and an idle loop waits for the next one instead of spinning
    o.fpUnavailable = true;   // the OS switches FPU state lazily, on the FP unavailable exception
    std::string err;
    eng_ = poyo::Engine::Create(o, &err);
    if (!eng_) {
        std::fprintf(stderr, "engine: %s\n", err.c_str());
        return false;
    }
    mem_ = &eng_->memory();
    eng_->SetStoreHandler(&StoreThunk, this);
    eng_->SetTimebase(&TimebaseThunk, this);
    eng_->SetSprHandler(&SprRead, &SprWrite, this);
    fifo_.onBp = &BpThunk;
    fifo_.onBpUser = this;
    fifo_.ram = mem_->base();  // MEM1 at the guest window's start
    fifo_.ramMask = 0x01FFFFFFu;
    if (!opt_.dffPath.empty()) fifo_.RecordDff(opt_.dffPath, opt_.dffFrom, opt_.dffCount, id);
    SramInit();
    W16(0x500A, dspcr_);
    W16(0x5016, 1);  // AR_MODE: ARAM ready
    W16(0x0000, 0x0014);  // CP status: GP read and command idle
    SiFillPads();
    std::fprintf(stderr, "[boot] disc %s\n", id);
    return true;
}

// As Dolphin's BS2 emulation (Boot_BS2Emu.cpp): the low-memory globals the IPL leaves, then the disc's own apploader
// loads the DOL and the FST.
bool Machine::Boot() {
    uint8_t hdr[0x20];
    disc_.Read(0, hdr, sizeof hdr);
    RamWrite(0, hdr, sizeof hdr);            // disc ID
    RamW32(0x20, 0x0D15EA5E);                // booted from the IPL
    RamW32(0x28, 0x01800000);                // 24 MiB
    RamW32(0x2C, 0x10000006);                // console type: latest devkit (OSReport goes to the EXI UART)
    RamW32(0xCC, 0);                         // NTSC
    RamW32(0xD0, 0x01000000);                // 16 MiB ARAM
    RamW32(0xF8, 0x09A7EC80);                // bus clock
    RamW32(0xFC, 0x1CF7C580);                // CPU clock
    RamW32(0x300, 0x4C000064);               // default DSI, FP unavailable and system call handlers: rfi
    RamW32(0x800, 0x4C000064);
    RamW32(0xC00, 0x4C000064);
    tbPreset_ = static_cast<uint64_t>(std::time(nullptr) - 946684800) * 40500000ull;  // since 2000-01-01
    t0_ = Clock::now();
    RamW32(0x30D8, uint32_t(tbPreset_ >> 32));
    RamW32(0x30DC, uint32_t(tbPreset_));
    st_.msr = 0x2032;                        // FP | IR | DR | RI
    st_.spr[poyo::spr::kHid0] = 0x0011C464;
    st_.spr[poyo::spr::kHid2] = 0xE0000000;  // paired singles, write gather, quantized loads
    st_.gpr[1] = 0x81566550;
    st_.gpr[2] = 0x81465CC0;
    st_.gpr[13] = 0x81465320;

    // The apploader (disc 0x2440): its entry returns init, main (one disc read requested per call) and close.
    const uint32_t entry = disc_.Read32(0x2450), size = disc_.Read32(0x2454), trailer = disc_.Read32(0x2458);
    std::vector<uint8_t> al(size + trailer);
    disc_.Read(0x2460, al.data(), al.size());
    RamWrite(0x01200000, al.data(), static_cast<uint32_t>(al.size()));
    auto call = [&](uint32_t pc) {
        poyo::RunResult r = eng_->Call(st_, pc);
        while (r.kind == poyo::ExitKind::Syscall || r.kind == poyo::ExitKind::Rfi)  // the BS2 vectors are bare rfi
            r = eng_->Run(st_, st_.pc);
        if (r.kind != poyo::ExitKind::Returned) {
            std::fprintf(stderr, "[boot] apploader call %08x: exit %d at %08x\n", pc, int(r.kind), st_.pc);
            return false;
        }
        return true;
    };
    st_.gpr[3] = 0x80003100;
    st_.gpr[4] = 0x80003104;
    st_.gpr[5] = 0x80003108;
    if (!call(entry)) return false;
    const uint32_t init = Ram32(0x3100), mainFn = Ram32(0x3104), close = Ram32(0x3108);
    RamW32(0x01300000, 0x4E800020);  // the report callback the apploader is given: blr
    st_.gpr[3] = 0x81300000;
    if (!call(init)) return false;
    for (;;) {
        st_.gpr[3] = 0x81300004;
        st_.gpr[4] = 0x81300008;
        st_.gpr[5] = 0x8130000C;
        if (!call(mainFn)) return false;
        if (st_.gpr[3] == 0) break;
        const uint32_t ram = Ram32(0x01300004), len = Ram32(0x01300008), off = Ram32(0x0130000C);
        std::vector<uint8_t> b(len);
        disc_.Read(off, b.data(), len);
        RamWrite(ram, b.data(), len);
        Log("[boot] apploader read %08x -> %08x (%u bytes)\n", off, ram, len);
    }
    if (!call(close)) return false;
    st_.pc = st_.gpr[3];
    std::fprintf(stderr, "[boot] entry %08x\n", st_.pc);
    return true;
}

// ------------------------------------------------------------------------------------------------- CPU thread

void Machine::Report(Clock::time_point now) {
    static double lastT = 0, lastIdle = 0;
    static uint64_t lastFrames = 0, lastDraws = 0, lastExt = 0, lastLists = 0;
    const double t = duration<double>(now - t0_).count(), dt = t - lastT;
    const uint64_t frames = fifo_.xfbCopies - lastFrames;
    std::fprintf(stderr, "[t=%5.1f] %3llu fps, busy %5.2f ms/frame | interrupts %4.0f/s, %llu draws/frame | AX lists %3.0f/s\n", t,
                 static_cast<unsigned long long>(frames / std::max(dt, 1e-9) + 0.5),
                 frames ? ((dt - (idleSeconds_ - lastIdle)) * 1000.0 / double(frames)) : 0.0,
                 double(exceptions_[5] - lastExt) / dt, static_cast<unsigned long long>(frames ? (fifo_.draws - lastDraws) / frames : 0),
                 double(axLists_ - lastLists) / dt);
    lastT = t;
    lastIdle = idleSeconds_;
    lastFrames = fifo_.xfbCopies;
    lastDraws = fifo_.draws;
    lastExt = exceptions_[5];
    lastLists = axLists_;
}

// The OS's thread list (__OSActiveThreadQueue at 0x800000DC; OSThread: context srr0 0x198, lr 0x84, r1 0x4,
// state 0x2C8, priority 0x2D0, queue 0x2DC, next 0x2FC: the retail SDK's layout) with a short stack walk each.
void Machine::DumpThreads() {
    uint32_t t = Ram32(0xDC);
    std::fprintf(stderr, "[threads] current %08x\n", Ram32(0xE4));
    for (int n = 0; t >= 0x80000000u && t < 0x81800000u && n < 32; ++n) {
        uint8_t s[2];
        RamRead(t + 0x2C8, s, 2);
        std::fprintf(stderr, "  %08x state %u prio %u srr0 %08x lr %08x queue %08x  stack:", t, (s[0] << 8) | s[1],
                     Ram32(t + 0x2D0), Ram32(t + 0x198), Ram32(t + 0x84), Ram32(t + 0x2DC));
        uint32_t fp = Ram32(t + 0x4);
        for (int k = 0; k < 8 && fp >= 0x80000000u && fp < 0x81800000u; ++k) {
            fp = Ram32(fp);
            if (fp < 0x80000000u || fp >= 0x81800000u) break;
            std::fprintf(stderr, " %08x", Ram32(fp + 4));
        }
        std::fprintf(stderr, "\n");
        t = Ram32(t + 0x2FC);
    }
}

int Machine::Run() {
    std::thread timer([this] { TimerLoop(); });
    const auto end = opt_.seconds > 0 ? Clock::now() + duration_cast<Clock::duration>(duration<double>(opt_.seconds))
                                      : Clock::time_point::max();
    auto nextReport = Clock::now() + seconds(1);
    int rc = 0;
    for (;;) {
        const poyo::RunResult r = eng_->Run(st_, st_.pc);
        switch (r.kind) {
            case poyo::ExitKind::Stopped: break;  // a pending interrupt, or the status tick
            case poyo::ExitKind::Idle: {  // a guest idle loop (`b .`): wait for an interrupt it can take
                const auto a = Clock::now();
                std::unique_lock l(mu_);
                while (!quit_ && !(piCause_ & piMask_) && !decPending_ && Clock::now() < end)
                    timerCv_.wait_for(l, microseconds(100));
                idleSeconds_ += duration<double>(Clock::now() - a).count();
                break;
            }
            case poyo::ExitKind::Syscall: Exception(0xC00); break;
            case poyo::ExitKind::Rfi: break;  // the interpreter restored MSR; state.pc = SRR0
            case poyo::ExitKind::FpUnavailable: Exception(0x800); break;  // the OS's lazy FPU switch
            case poyo::ExitKind::Trap: Exception(0x700, 0x00020000u); break;
            case poyo::ExitKind::Invalid:
                if (st_.pc < 0x01800000u) {  // real-mode code jumped to a physical address: the same memory
                    st_.pc |= 0x80000000u;
                    break;
                }
                std::fprintf(stderr, "[cpu] invalid instruction at %08x (lr %08x, msr %08x)\n", st_.pc, st_.lr, st_.msr);
                rc = 2;
                break;
            default:
                std::fprintf(stderr, "[cpu] unexpected exit %d at %08x\n", int(r.kind), st_.pc);
                rc = 3;
                break;
        }
        if (rc) break;
        CheckInterrupts();
        const auto now = Clock::now();
        if (now >= nextReport) {
            Report(now);
            nextReport = now + seconds(1);
        }
        if (now >= end) break;
    }
    quit_ = true;
    timerCv_.notify_all();
    timer.join();
    if (opt_.dumpThreads) DumpThreads();
    return rc;
}

}  // namespace gc
