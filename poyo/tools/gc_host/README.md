# gc_host

Boots a GameCube disc on Poyo with the hardware emulated at the register level. The game's own code runs unmodified,
SDK included (OS, DVD, VI, PAD, AX, GX); nothing is replaced with a native. That makes it the general path for games
Emissary has no per-game support for, and an end-to-end test of Poyo on code that was never translated.

It does not render yet: it walks the GX command stream for what the CPU side waits on (draw done, tokens) and can
record frames as a Dolphin FIFO log, which `aurora_dff_runner` (Aurora's headless FIFO renderer) draws.

## Usage

```
gc_host <disc.iso> [--seconds N] [--pads FILE] [--dff out.dff FROM COUNT] [--ir] [--dump-threads] [--verbose]
```

- `--pads FILE`: a controller script, one step per line: `FRAME PORT BUTTONS FRAMES [X Y]`. From the FRAME-th XFB
  copy, for FRAMES frames, port PORT (0-3) holds BUTTONS (`A,B,X,Y,START,Z,R,L,DUP,DDOWN,DLEFT,DRIGHT` joined by
  commas, or `-`) and, with X Y, its main stick (0-255, 128 centred). Lines starting with `#` are comments.
- `--dff out.dff FROM COUNT`: records frames FROM to FROM+COUNT-1. Then `aurora_dff_runner out.dff --out-dir DIR`
  writes them as PNGs.
- `--ir`: Poyo's IR interpreter instead of native code (to tell a code generation bug from a host bug).
- `--dump-threads`: the OS thread list (retail SDK layout) at exit, for a game that stops making progress.

Once a second it prints frames per second, busy time per frame (wall time not spent in an idle exit), interrupts per
second, GX draws per frame and AX command lists per second. `OSReport` output arrives on the IPL UART and is printed.

## How it works

**Boot.** As Dolphin's BS2 emulation: the low-memory globals the IPL leaves (disc ID, memory size, clocks, console type
devkit so `OSReport` reaches the UART, default exception vectors), then the disc's own apploader, run on Poyo, loads
the DOL and the FST.

**CPU.** One guest thread of execution on one host thread. The host delivers exceptions between Poyo's exits:

| Poyo exit | gc_host |
|---|---|
| `Syscall` | system call exception (0xC00) |
| `FpUnavailable` | FP unavailable exception (0x800): the OS's lazy FPU switch |
| `Trap` | program exception (0x700) |
| `Rfi` | continue at SRR0 (the interpreter restored MSR) |
| `Idle` (`b .`) | sleep until an interrupt is pending |
| `Stopped` | take the pending external interrupt (0x500) or decrementer (0x900) if MSR[EE] |
| `Invalid` below 24 MiB | real-mode code jumped to a physical address: continue at its cached alias |

Exception handlers run at their physical vectors; Poyo fetches from the cached view, so they run at 0x80000000 + vector
(the same memory). Loads and stores at physical addresses reach MEM1 through Poyo's guest window.

**Engine options and hooks it relies on** (all off or unset by default, so Emissary's runtime is unaffected):

- `SetStoreHandler` with the GX write-gather pipe: every MMIO store, the FIFO in runs.
- `SetTimebase`: the time base from wall time (40.5 MHz).
- `SetSprHandler`: DEC reads and writes (the decrementer is scheduled from them), time-base writes.
- `EngineOptions::pollLoops`: a loop polls for `RequestStop`, so a guest loop waiting for an interrupt's side effect
  can be stopped and the interrupt delivered.
- `EngineOptions::idleExit`: a branch to itself exits instead of spinning.
- `EngineOptions::fpUnavailable`: a floating-point instruction with MSR[FP] clear exits before it runs. The OS saves
  FPU registers lazily and an interrupt callback that uses the FPU depends on this to keep the interrupted thread's
  registers.
- `RequestStop`: the timer thread's way to get an interrupt delivered.

**Devices.** Registers live in Poyo's MMIO backing, which guest loads read directly; the store handler applies writes
and their side effects. A timer thread advances what moves with time.

| Device | Modelled |
|---|---|
| PI | interrupt cause and mask, the CPU FIFO's base / end / write pointer |
| VI | beam position (DPV / DPH) and display interrupts from wall time and the game's timing registers |
| DI | reads (with the disc ID subcommand), inquiry, seek / stream / motor commands as no-ops, completion interrupt |
| SI | four standard controllers (ID, origin, direct polls, polled input buffers always fresh), from the pad script |
| EXI | the IPL device: RTC, SRAM (Dolphin's defaults), UART; the memory card slots are empty |
| AI | the stream sample counter (AISCNT) and its interrupt |
| DSP | mailboxes, the ROM's boot handshake, the IPL init microcode, AX's command-list protocol (lists are acknowledged, not mixed), audio DMA interrupts every 250 us per block |
| ARAM | 16 MiB, DMA both ways |
| CP / PE | status, draw done and token interrupts; the FIFO is consumed at once |
| GX | walked (`gx_fifo.cpp`): vertex formats to size draws, BP state, TMEM loads (TLUT, preload), display lists in place |

Approximations worth knowing when a game misbehaves:

- Time is wall time, not cycle counted: runs are not deterministic.
- Reading the DSP's mailbox has no side effect here (Poyo's MMIO loads read backing), so a DSP mail is taken as read
  when the CPU next writes a mail to the DSP. The ROM handshake and AX alternate that way.
- The SDK's `AIInit` times single sample-counter edges with interrupts off; the timer keeps AISCNT continuously
  current for 3 ms after each AI control write so those measurements land in the hardware's window.
- A stop drops every published dispatch entry, so the timer asks for one at most every 0.5 ms while an interrupt is
  pending (and every 100 ms for the status line).
- EFB copies and EFB peeks have no effect (nothing renders): copies leave RAM unchanged, peeks read zero.

## Status

- **Sonic Riders Tournament Edition 3.0** (`GXSRTE`): boots, menus, plays a 4-player race at 60 fps; its frames
  render correctly through `aurora_dff_runner`. Busy time in the race is about 3-4 ms per frame.
- **Sonic Gems Collection** (`G2XE8P`, a build that starts Sonic the Fighters): boots through the SDK (OS, DVD, AI
  calibration, AX), reaches its SEGA logo at 60 fps with interrupts and AX running, but does not get past it, and the
  logo's frames render untextured. Not understood yet; the missing EFB copy / peek results are the first suspect.

Not done: rendering live (Aurora's hardware GPU backend), AX mixing (the game is silent), memory cards, the IPL ROM's
fonts, PAL / progressive timing beyond what the VI registers give, DVD audio streaming, Wii titles.
