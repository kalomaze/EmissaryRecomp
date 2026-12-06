# Poyo design

Poyo is a clean-slate PowerPC 750CL (Broadway) recompilation engine: one pipeline (PPC -> SSA IR -> passes ->
register allocation -> native code) used both ahead of time (background `Precompile` of `main.dol`, `.rel` modules
and Gecko-patched code into RAM-staged relocatable records) and just in time (whatever is not staged yet). It replaces
three things in `wiicompiled/`: the C#->C++ transpiler's generated game code, the build-time P+ code variants, and the
block-only PoyoJIT. This file records the design, every decision with its evidence, deviations from the starting brief,
and benchmark numbers. Newest decisions are appended to the log at the end.

## Contracts (non-negotiable)

| | |
|---|---|
| Hosts | x86-64 (Linux, Windows) and AArch64 (macOS Apple Silicon, Linux) are equal targets. One binary per architecture; x86-64 newer instructions only behind run-time CPUID checks (baseline `-march=x86-64`). |
| W^X | No page is ever writable and executable at once. Linux/Windows: the code arena is one shared object mapped twice (RX view executed, RW view written). macOS: `MAP_JIT` + per-thread `pthread_jit_write_protect_np` + `sys_icache_invalidate`. No mutable data in code pages: link targets, inline caches, region validity flags live in a separate data arena. Code is immutable once published. 16 KiB host pages are assumed everywhere (all granules are multiples of 64 KiB, page size is queried, never hard-coded). |
| Game bytes | Zero C++ game-code emission, zero embedded retail bytes, and zero compiled machine code cached on disk. Code is lifted from guest memory at run time; the embedder optionally persists only a ~84 KB relocation-invariant hot-PC offset profile (`hot_pcs.bin`). Tests that want `main.dol` read it from `Disc/` at run time and skip without it. |
| Bit exactness | Results equal Brawl Online's Dolphin (`brawlonline-test-all/dolphin`, Jit64 on an FMA3 host, P+ session settings: FPRF off, AccurateNaNs off) for every non-NaN result, on both hosts. NaN results: see "NaN policy". |
| Concurrency | Cross-thread invalidation is data-race free under the AArch64 memory model (`std::atomic`, release on publish / acquire on observe); TSan-clean. |
| Mods / rollback | No build-time knowledge of any mod. Code changes are found by write tracking (store policy + code map), not by trusting software to `icbi`. Rollback saves / loads use a 64-byte dirty map; targets ~0.04 ms save / ~0.10 ms load. Performance target: beat EmissaryRecomp v0.7.7 (4.15 ms per distance-4 rollback update) and Dolphin (4.96 ms). |
| Hygiene | C++20, Clang + Ninja + lld, `-Wall -Wextra -Werror`, no exceptions / RTTI in the engine, explicit source lists, ASan/UBSan/TSan presets, skinny headers. |

## Layout of the tree

```
poyo/
  CMakeLists.txt  CMakePresets.json  cmake/ (toolchains, zig wrappers, target helpers)
  include/poyo/   public API: state.h (guest State), engine.h (Engine)
  src/base/         attributes, hashing, CPU feature detection
  src/isa/          decoder and the exact semantics of every instruction (integer, CR, FP, paired single, quantized)
  src/interp/       reference interpreter (the executable spec; also the fallback for any instruction)
  src/mem/          address-space layout, guest memory window, executable memory, dirty map
  src/ir/           IR, SSA builder, verifier, IR interpreter, unified pipeline/passes, register allocation
  src/frontend/     region discovery and PPC -> IR lowering
  src/backend/x64/  x86-64 emitter (own TPDE-style TextWriter + CodeWriter, zero third-party deps)
  src/backend/a64/  AArch64 emitter (own encoder)
  src/runtime/      engine: lock-free dispatch, code cache, invalidation, hooks, two-lane Precompile & staged reloc
  src/loader/       DOL / REL parsing and entry/data-pointer discovery
  tests/            harness and module tests (27 x64 suites, 26 a64 suites)
  tools/            poyo_dump IR/codegen inspector
```

Build: `cmake --preset x64 && cmake --build --preset x64 && ctest --preset x64` (also `x64-asan`, `x64-tsan`,
`a64-linux` (zig + user-mode qemu), `win64` (llvm-mingw + wine), `a64-macos` (compile/link only)). Build trees go to
`build/poyo/<preset>`.

## Guest state

`include/poyo/state.h`: one 64-byte-aligned struct with fixed offsets (static_asserts). GPRs, then the eight CR
fields in Dolphin's 64-bit "crv" encoding (a compare is a subtraction; LT bit 62, GT value > 0, EQ low word 0, SO bit 59
!= bit 62, exact SO as in `wiicompiled`), LR, CTR, PC, XER split (CA byte, SO/OV byte, string count), FPSCR, MSR, GQRs,
the lwarx reservation; then the FPRs as Dolphin's pairs of doubles (`ps0`, `ps1`, 16 bytes each), then cold SPRs and a
per-thread scratch area for compiled code (spill slots, host stack bookkeeping). No form tags: the representation is
Dolphin's, so Dolphin's semantics transfer one to one (wiicompiled's packed-float pairs needed `Frame::form[]`).

## Memory

`src/mem/layout.h` is the contract. One host reservation, addressed by compiled code relative to a pinned base
register (no globals, so no `g_leanBase` ODR problem: every piece of code receives the base):

- dispatch table at `base - 1 GiB`: a u32 per guest word, code-arena offset of the compiled entry; 0 means the compile
  stub, so untouched zero pages need no initialisation;
- guest window `[base, base + 1 GiB)`: guest address `a` at `base + (a & 0x3FFFFFFF)`; cached, uncached and physical
  views fold onto the same bytes by the mask; MEM1's four 32 MiB copies are OS-level aliases of one shared object
  (`memfd`/`shm` + `MAP_FIXED` on POSIX, section views on Windows), so the P+ online read of `0x8348B5C8` sees MEM1;
- guard, store policy (u8 per 4 KiB page), dirty map (u8 per 64 bytes), code map (bit per word), all reachable with a
  32-bit displacement from `base`.

A guest store is: mask, policy byte test (nonzero -> out-of-line slow path), byte-swapped store, dirty byte
(`dirty[a >> 6] = 1`, and the last byte's block when the access may cross 64 bytes). Loads are mask + load + swap.
Non-RAM in the window reads as zero; stores to it go through the slow path (policy `kPolicySlow`). The MMIO window
(guest 0xCC000000-0xCDFFFFFF, canonical 0x0C000000 + 32 MiB) is backed memory the embedder writes register values
into (`GuestMemory::MmioHost`): loads there are plain loads; stores take the slow path to the embedder's
`Engine::SetStoreHandler` callback with the big-endian bytes and never land in the backing.

### Invalidation

Write tracking, not `icbi` trust. A 4 KiB page holding compiled code gets `kPolicyCode`; a store there takes the slow
path, which tests the code map (one bit per decoded word) and invalidates only the regions that decoded the written
words. A variable living inside a code page but never decoded (P+'s `0x807824D4`, the word after its hook) costs a slow
path call and nothing else. `icbi`, `dcbst`/`dcbf`/`dcbi` also invalidate (Dolphin's heuristic). Host-side writes (DVD
DMA, HLE copies, snapshot restores of changed blocks) call `InvalidateRange`. Invalidating a region: its dispatch-table
entry goes back to 0 (release store), its validity byte in the data arena to 0, it leaves the page lists. Code memory is
reclaimed whole (a full arena, or Flush) at a C++ boundary of compiled code: every activation of every thread is
brought to a boundary (a stop handshake), every host-return slot of their guest frames that points into region code,
suspended fibers' included, is pointed at a stale-return stub that dispatches like a failed validity check, then the
arenas reset (jit_abi.h "Reclamation").

Why not Dolphin's `icbi`-only model: Dolphin's own behaviour when software forgets to flush depends on its JIT cache
history (and its emulated icache), so nobody can be bit-exact with that; executing what memory holds is the one
history-free semantics, it is what `wiicompiled` ships (and syncs with Dolphin on the 50-replay corpus), and the cost
lands only on stores to code pages.

## Execution model

- **Regions.** The compilation unit is a region: from an entry pc, follow conditional branches and short unconditional
  branches, treat `bl`/`bctrl`/`blrl` as calls whose continuation stays in the region, stop at `blr`/`bctr`/`rfi`/`sc`,
  invalid words, a size cap. The shape depends only on the entry pc, the words, options, and hook boundaries.
- **Calls use the host return stack** (Dolphin's BLR optimization): a guest call pushes the guest return address and
  makes a host `call` through the dispatch table; `blr` compares LR with the pushed value and `ret`s when equal, else
  dispatches on LR. A depth guard resets the host stack. After a call returns, the caller re-checks its validity byte.
  No value is held in a host register across a call: the continuation reloads guest registers lazily.
- **Inside a region** guest registers are SSA values allocated to host registers by linear scan; they meet State only at
  the entry, after calls, at barriers (interpreter fallback, full-state helpers) and at exits (only registers the region
  may have changed are stored).
- **Exits** jump through the dispatch table (target pc in a fixed register for the compile stub); code stays immutable.
- **Hooks**: an embedder registers a host function for a guest pc (HLE); its dispatch entry is a stub that calls it.
  The function's result says what follows: return like `blr`, continue at `state.pc`, run the original guest code at
  the pc (a separate region keyed by the pc in a side table, never published; its branches back to the pc fire the
  hook again), or leave the Run / Call. A hooked pc is a region boundary: discovery never decodes it (except as the
  entry of that original-code region), so a fall-through or in-region branch to it exits to dispatch and fires the
  hook; SetHook drops the regions that decoded the word.
- **Fallback**: any instruction without IR lowering becomes `Interp` (one instruction in the reference interpreter).
- **No C++ exception or longjmp crosses compiled frames**: everything compiled code calls is `noexcept`.

### NaN policy (deviation from "bit-exact NaNs", with evidence)

Brawl Online's Jit64 with AccurateNaNs off does not produce a deterministic NaN: `fp_arith` marks add and mul
`reversible` and swaps the host operands depending on which register the allocator already holds
(`Jit_FloatingPoint.cpp`, `fp_arith`), and x86 returns the first operand's NaN. The same guest instruction can give a
different NaN payload depending on surrounding code. JitArm64 picks NaNs by yet other rules. So no engine can match
Dolphin's NaN payloads bit for bit; games that stay in sync across Dolphin's two JITs cannot depend on them. Poyo
defines one rule and gives the same bits on both hosts: a NaN result is the x86 SSE result of the operation with the
guest operands in their architectural order (first operand's NaN quieted, else the second's, else the x86 default NaN
`0xFFF8000000000000`), which is free on x86-64 and is a never-taken check plus a cold fix-up on AArch64.

## IR

`src/ir/ir.h` is the contract: typed SSA (I32, I64 for CR fields and raw words, F64, V128 for a whole FPR) in a CFG.
Every FP / paired-single op means exactly the matching function in `src/isa/` (the backends may call that function or
emit code proven equal by tests). Guest registers become values through the builder (Braun-style on-the-fly SSA). The
IR interpreter executes a Function directly and is what frontend tests compare against the reference interpreter and
what backend tests compare against.

Passes (each must measurably pay or it goes): dead-code / redundant StoreReg elimination, constant folding, GQR
specialization (guarded), single-precision provenance, CR liveness and compare-branch fusion, memory-range coalescing
of dirty marks and policy checks, small-leaf inlining.

## Verification

- Every module has tests; all run on x64 (native, ASan/UBSan, TSan), AArch64 (QEMU) and Win64 (Wine).
- `src/interp` was validated against Brawl Online's Dolphin Jit64 and interpreter (now retired after 0-diff parity was
  reached and frozen into cross-host FP digests and directed/randomized suites) for every instruction, over
  special-value tables and random states.
- Frontend: IR interpreter == reference interpreter on directed and random programs. Backends: native == IR interpreter.
- Whole-engine differential: random and real code (`main.dol` functions run on synthetic inputs) under the interpreter and
  the compiled engine; guest memory and State equal.
- End-to-end replay verification: `ab.py check` on headless Brawl / Project+ ranked replays matches Dolphin per-frame
  checksums bit-for-bit (`valid 1/1`).

## Milestones

1. Foundation: build, toolchains, state, memory window, executable memory, decoder, exact semantics, reference
   interpreter, Dolphin oracle verification.
2. IR, builder, IR interpreter, frontend, x86-64 and AArch64 backends, differential tests.
3. Runtime: lock-free dispatch, invalidation, hooks, threads, background `Precompile`, DOL/REL lifting; benchmarks.
4. Integration into `wiicompiled/` and the rollback / tail-latency benchmarks.

## Decision log

- 2026-11-30: **Toolchains.** Native clang 22 + lld; AArch64 via `zig c++ -target aarch64-linux-musl` (static) run under
  user-mode `qemu-aarch64-static` (extracted from the Fedora package into `build/toolchains/qemu`, no root);
  Windows via the repo's llvm-mingw under wine; macOS arm64 compile/link only via zig. zig's linker crashes on CMake's
  `--dependency-file`, so the zig toolchains set `CMAKE_LINK_DEPENDS_USE_LINKER OFF`.
- 2026-11-30: **Ground truth is Brawl Online's Dolphin**, not upstream Dolphin and not `wiicompiled`'s helpers: its Jit64
  carries cross-play fixes (ps1 kept after double results, exact single-precision madd with an error-free tie test,
  lazy FPRF) that define what the other machines compute.
- 2026-11-30: **FPR representation = Dolphin's (two doubles)**, so no form tracking exists anywhere.
- 2026-11-30: **Dispatch table entries are u32 code-arena offsets** (0 = compile stub). An 8-byte pointer table would
  need either pre-filling (hundreds of MiB resident) or a null test; offsets need neither and halve the table.
- 2026-11-30: **Code is immutable after publication; links go through the dispatch table** (one load + indirect jump).
  Patching direct jumps would put cross-thread code modification (and AArch64 cache maintenance on other cores) on the
  invalidation path. Revisit only if profiles show the table load matters.
- 2026-11-30: **Dirty map is a byte map**, not a bit map: a store marks with one byte store, no read-modify-write.
- 2026-11-30: **Store policy at 4 KiB, code map at word granularity** (the `lean-store-policy-4k` lesson: 64 KiB policy
  sent module data stores near code to the slow path).
- 2026-11-30: **Dolphin oracle exists** (`tools/dolphin_oracle`): Brawl Online's real Jit64 and Interpreter, linked from
  the CI build tree (verified to match the source: objects newer than every source), run batches of generated cases
  at ~120k cases/s (Jit64). `tools/oracle_diff` replays the same cases on Poyo's interpreter.
- 2026-11-30: **CR encoding = Dolphin's exactly** (SO is bit 59; a compare / record form stores the 64-bit difference
  and never copies XER[SO], so a negative result reads LT|SO). The brief's "exact SO" (from `wiicompiled`) differed
  from Jit64 after every negative compare (6,597 of 92,454 oracle cases); Brawl's OS saves CR into RAM with `mfcr`, so
  that difference can reach checksummed memory. stwcx. is the one CR write that copies XER[SO] (Jit64 falls back to
  the interpreter there).
- 2026-11-30: **Jit64 quirks reproduced where deterministic**: `rlwinm.` with a wrapping mask stores CR0 zero-extended
  (reads GT for a negative result) unless the pre-rotate mask is 0xFF/0xFFFF; fnmadds/ps_nmadd negate before the single
  rounding (differs from Dolphin's interpreter in directed rounding modes); `fctiw` upper word 0xFFF80000 always;
  `mtfsb0.` keeps a set reserved bit 0x800. **Not reproducible** (Jit64 output depends on its register cache or
  constant propagation, so it differs from itself between blocks): NaN payload order (`reversible`), `mffs` ps1
  leftovers, a merged `bc` after the rlwinm. quirk, the subfco./subfze. constant-zero carry bug, CR flags-locked
  asserts. Oracle status after this: 92,454 cases, 830 differ, every one in these classes or the next.
- 2026-11-30: **Uncached-view sub-word stores not emulated.** Dolphin writes a byte / halfword / unaligned store through
  a 0xC/0xD view as the 32-bit register value repeated over 8 aligned bytes (the oracle's 352 remaining memory diffs).
  Real hardware garbles such stores too, so games do not make them; Poyo folds the views (one mask) and keeps
  plain stores. Revisit only if a desync is traced to it (it would cost a 2 GiB window or a top-bits test per store).
- 2026-11-30: **No DAZ.** Dolphin sets only FTZ from FPSCR[NI] (`SetSIMDMode`, Jit64's FPSCR-to-MXCSR table);
  `wiicompiled` set FTZ|DAZ, which treats denormal inputs as zero, a difference from Dolphin.
- 2026-11-30: **AArch64 NI is virtual.** FPCR.FZ flushes inputs and judges tininess before rounding, both unlike x86's
  FTZ (measured under qemu); AArch64 keeps FZ clear, holds NI in a thread-local, and the FP semantics apply x86's
  after-rounding flush in a cold fix-up (tested on x86 against real FTZ: 200k cases x 4 rounding modes per op). Native
  AArch64 FP code must apply the same fix-up under NI.
- 2026-11-30: **Own exact FMA everywhere it is not hardware.** mingw's `fma` is not correctly rounded (wrong zero sign
  on total underflow) and glibc's software path ignores FTZ; Poyo uses VFMADD when CPUID has FMA3, else an exact
  128-bit integer FMA honouring the rounding mode and FTZ; AArch64 uses its FMADD. Cross-host digest over 108
  functions x ~1.8M evaluations x 4 rounding modes x NI on/off matches on x64, a64 and win64.
- 2026-11-30: **Snapshots: shadow image + before-images**, not the reference's base image + latest-copy links: no copy
  on eviction, no per-granule link table, unchanged dirty granules are not saved. Distance-4 update with a realistic
  working set (2,000 granules/frame, 85% rewritten each frame): save 0.027 ms, restore 0.043-0.048 ms; 5,000:
  0.043 / 0.08-0.09 ms. Empty dirty-map scan 0.014 ms (SIMD) vs 0.045 scalar.
- 2026-11-30: **MEM1's dirty bytes are aliased too** (the dirty map slice of MEM1 is four views of one object), so a
  store through any mirror marks the canonical byte and snapshots scan MEM1 once. Store-policy bytes are not aliased
  (8 KiB per copy is below a 16 KiB page); SetPolicy updates all copies.
- 2026-11-30: **State::scratch grew to 160 slots** (spill area 1,152 bytes) after the IR's first allocator showed 448
  bytes is tight for big regions.
- 2026-11-30: **Frontend.** Discovery decodes straight-line runs from a FIFO of leaders (through conditional branches
  and calls; `b` followed inside `followWindow`); any edge to a decoded leader is a Jump, anything else an Exit;
  leaders are capped at `maxBlocks`, words at `maxInstructions`. Predecessor counts are computed from the discovered
  code first so each block is sealed as soon as its last edge exists. `bl pc+4` only writes LR (no call frame for the
  get-pc idiom). Interp fallbacks: rfi, lwarx/stwcx., lswx/stswx/stswi, eciwx/ecowx, mfsr/mtsr(in), mffs (needs a
  64-bit OR), mfspr/mtspr of XER/SRR0/SRR1 and side-effect SPRs (HID0-2, DMA, DEC, WPAR, PVR, TB writes), psq_* with
  rA = 0, FP record forms other than bit moves: 0.016% of main.dol's decoded words. Proof: IR interpreter (plain and
  allocated, x64-like and AArch64-like) == reference interpreter on the oracle's case families, directed programs,
  10k random structured programs per run and every main.dol function that returns within 20k instructions on
  synthetic inputs (8,719 functions, 3.4M instructions). main.dol: 9,247 regions build in 33 us each (414 ns per
  word). Open: 19 regions exceed the 1,152-byte spill area because joins carry a phi for every register modified
  anywhere in the region (unchanged LoadReg values), live to the next exit's StoreReg.
- 2026-11-30: **First code-size measurement** (poyo_dump --stats, x64, all 9,226 main.dol regions): 70.75 host bytes per
  guest instruction, 19 allocation failures. Causes found in the dumps: guest registers loaded at the region entry and
  spilled at once (long live ranges, weak spill choice), constants in registers instead of immediates, phis and exit
  stores for registers whose value is just State's own. Wave 3 attacks these (clean-value analysis, LoadReg
  rematerialization from State, constants as immediates, better spill choice).

- 2026-11-30: **First benchmark against Dolphin Jit64** (`tools/bench/run_bench.sh`; 30 workloads, 23 main.dol
  functions plus 7 synthetic kernels, ~10M guest instructions each; warm median of 15 runs, pinned to one physical
  core; tree snapshot before the codegen-quality wave landed). Geometric mean **1.26x Dolphin's time**. Every workload is
  bit-identical across Dolphin Jit64, Poyo native, IR and interpreter (registers, output buffer, stack top, all
  writable main.dol data); instruction counts equal Dolphin's interpreter. Poyo wins 1.5-2.8x where a loop stays
  in one region (strlen 0.36x, strstr 0.45x, sqrt 0.47x, memcpy 0.66x, LZ 0.64x) and loses on: psq_l/psq_st as
  generic C++ calls with every live XMM spilled around them (PSMTXCopy 21.6x, PSMTXConcat 10.1x, PSMTXInverse 3.8x);
  ~12-instruction stores with no coalescing of policy/dirty checks (memset 1.71x); the call path (LR store, depth
  check, table call, validity byte, callee reloads: syn_call_leaf 2.24x, fib 1.54x, tan 2.35x); missing immediate
  operands; lfs through a C++ conversion; compilation ~2x Dolphin's on region-heavy code (sprintf cold 5.9-9.2 ms vs
  2.8-4.8). IR mode is ~4x slower than the reference interpreter (fallback only). Oracle families against the
  compiled engine: native == IR == interpreter on all 274,908 cases; the Dolphin differences are all in the known
  classes plus one new one (a `bc` on an SO bit straight after a compare: Jit64 merges the pair and reads SO from
  the flags, not from the CR value it stored; 3 cases, not reproducible from the CR value alone).

- 2026-11-30: **Codegen-quality wave** (all main.dol regions, poyo_dump --stats): x64 70.75 -> 38.16 bytes per guest
  instruction, a64 71.09 -> 48.11; allocation failures 20/16 -> 5/4. Constants are always rematerialized (never get a
  register); `EliminateCleanValues` drops StoreRegs of values State already holds and turns clean phis into LoadRegs;
  `StateRemat` locations read a clean LoadReg's State field at each use (x86 memory operands); shared cold stubs on
  x64 (misaligned / policy stores, FP fix-ups, depth-guard reset, stale continuation, return mismatch, interpreter
  exit) cut cold bytes 21.9 -> 6.4 per guest instruction; the inline store path handles only naturally aligned
  stores to policy-0 pages (everything else goes through a register-saving stub to `PoyoThunkStore` = BusWriteBytes);
  an Add used only as addresses is fused into the access.
- 2026-11-30: **State homes and edge moves.** Values without a host register live in their own guest register's State
  field when that field is dead from the definition to the next StoreReg (no used LoadReg, barrier or region exit reads
  it), nothing else writes it while the value is live, and values sharing a field don't interfere. Their StoreReg needs
  no code; a phi homed with its arguments has no edge moves. GQRs excluded (their StoreReg runs the GQR check).
  CheckAllocation tracks a dirty bit per State field so the program never observes a home. State::scratch did not
  grow: main.dol's allocation failures are 0 on both targets (largest spill use 416 of 1,152 bytes). Also phi affinity
  groups, tied first operands per target (`TargetRegs::tiedOps`), and conditional branches inverted so that a taken
  edge's moves run inline. Measured and rejected (TPDE-inspired ideas included): loop-contiguous block order (+0.02
  bytes/insn), treating StoreReg-only values as free to evict (-0.09 bytes/insn but 9-15% slower on tan / atan2 /
  mtSinCosf / PSMTXConcat: stores move into loops), replacing bitset liveness (2.6% of compile time), spill-slot
  padding reuse (no region needs it). Evaluated, not done: 4 more allocatable GPRs + 4 XMMs (reserved as scratch)
  would cut memory-resident values 42%, ~0.5 bytes/insn, but need per-instruction clobber sets in every x64 emitter.
  Result vs the tree before: x64 34.99 -> 32.75 bytes/insn (edge moves 2.52 -> 1.31), a64 46.35 -> 45.75; whole
  compile pipeline -11% instructions. Benchmark on a loaded machine: roughly 0.89x Dolphin's time (to be re-measured
  quietly).

- 2026-11-30: **Disk cache + AOT (src/runtime/{portable,disk_cache,cache_io,precompile}.cpp, src/loader).** Records are
  portable regions: code with every position-dependent field zeroed plus relocations by meaning (Stub offset, own
  Validity byte, backend Const, host Symbol = index into a runtime-built table of thunks.h / jit_abi.h entry points,
  found by value, so backend symbol numbering does not matter); MakePortable re-applies them and requires the original
  bytes back. Anything else (other data refs, unknown absolute values) = not portable, never stored. Directory per
  host + fingerprint {format, frontend version, engine module size+mtime (any rebuild retires the cache), State /
  jit_abi / layout constants, symbol-table shape, StubOffsets incl. helpers, backend constants bytes, code-arena
  capacity (a64 picks branch forms by it), CPU feature mask}. Files: append-only `pack` (checksummed frames), `index`
  (rewritten via index.tmp + atomic rename), `lock` (flock / LockFileEx; shared to load, exclusive to append; the
  writer truncates a torn tail first). Key = entry pc; records carry their decoded words, and use = word comparison
  with memory under the engine lock (equal words => discovery reproduces the region, so no rediscovery on load;
  DiscoverRegion only breaks ties between several records for one pc, and checks a compile's words). Precompile
  workers: discovery + a byte snapshot of the region's span under the engine lock, build from the snapshot without
  it, compile into a private scratch ExecMemory (same stubs and capacity), install like a disk record. Engine::Write
  added: host writes under the engine lock (race-free with workers; GuestMemory::Write + InvalidateRange is not).
  main.dol (x64, 9,247 regions): cold Precompile 1.87 s on 1 thread, 0.26 s on 16; cache 36.6 MiB; warm load 30 ms
  (3.2 us/region, 62x faster than compiling); first execution of 20 functions 1.60 ms cold vs 0.56 ms warm.

- 2026-11-30: **Native quantized loads / stores, GQR specialization.** psq_l / psq_st were C++ thunk calls with every
  live vector register spilled around them (PSMTXCopy 22x Dolphin). Now native on x86-64 and AArch64, equal to
  `isa::PsqLoadValue` / `PsqStoreValue` bit for bit: integer loads convert and multiply by 2^-s in double (exact);
  integer stores do CVTSD2SS / FCVT, MULSS, saturating truncation and a clamp, NaN giving the type's minimum (W=1) or
  maximum (W=0) as Jit64; float loads / stores are CVTPS2PD / CVTPD2PS (AArch64 FCVTL / FCVTN with FPCR.DN clear; a
  tiny or smallest-normal single goes to the thunk for the virtual NI); types 1-3 read and write nothing. An IR pass
  after the default passes (`ir/gqr_specialize.h`) makes known-GQR forms from in-region constants and from GQR reads
  at a region entry or call continuation (or any read of a GQR the region never writes), recording the assumed values
  in the Function. The runtime (`runtime/gqr.cpp`) keeps the assumed values and an 8-entry GQR table in the data arena;
  compiled code checks the table on every store of a GQR to State (the builder emits these before every call, barrier
  and exit, so `mtspr` lowering is unchanged: deviation from the plan) and calls `PoyoRtGqrWrite` through a
  register-preserving stub on a change; State is compared on every entry from C++ and after every hook (embedder
  writes, rollback restores). A change drops the regions that assumed the old value (frames on the host stack see
  their validity byte). Thrash guard: a GQR becomes dynamic after 8 changes, or at once when it changes while another
  activation is running (one shared assumption is only sound when concurrent States agree). Dynamic GQRs: inline
  float case plus shared stubs that dispatch on the GQR without spilling. Disk records carry the assumptions (record
  flag, folded into the request hash) and are used only while they hold. Bench (ms, same Dolphin run, this change off
  -> on; Dolphin in parentheses): PSMTXCopy 47.10 -> 1.67 (2.13), PSMTXConcat 27.09 -> 5.21 (2.76),
  PSMTXConcatArray16 28.39 -> 4.52 (4.46), PSMTXInverse 19.92 -> 8.84 (5.36), tan 5.69 -> 3.99 (2.52), syn_paired
  11.91 -> 10.42 (10.90). psq code 1.65 -> 0.58 bytes per guest instruction specialized (0.78 dynamic). Geometric mean
  over the 30 workloads with all of this wave's changes: 0.811x Dolphin's time (loaded machine; was 1.26x). What
  remains on PSMTXConcat / PSMTXInverse is the exact ps_madds checks (NaN, tie, Force25).

- 2026-11-30: **Instruction fetch only from 0x80000000-0x9FFFFFFF.** Regions are keyed by canonical pc but compute
  absolute pcs (LR from `bl`, branch targets, exit pcs) with the view bits of the pc they were compiled for, so one
  region reached through two views (0x0 / 0x8 / 0xC) gave the second the first's view bits (found by the main.dol e2e
  test: a null-pointer jump reached 0x00000000 and reused the region compiled for 0x80000000). Dolphin's boot sets
  IBAT0 = 0x80000000 and IBAT4 = 0x90000000 (256 MiB each, Boot_BS2Emu.cpp); a fetch anywhere else takes an ISI.
  Poyo makes any fetch outside `[0x80000000, 0xA0000000)` (`guest::IsFetchable`, `kFrontendVersion = 3`) an Invalid
  exit at that pc (no ISI emulation; the embedder may raise one) across the reference interpreter, IR interpreter,
  frontend discovery/inlining, runtime lookup/precompile, and every compiled dispatch (`lea ecx, [rax - 0x80000000];
  cmp ecx, 0x20000000; jae kStubFetchExit` on x86-64; `eor w16, w0, #0x80000000; tst w16, #0xE0000000; b.ne
  kStubFetchExit` on AArch64; direct `Exit`/`Call` targets checked at compile time). `kSentinelPc` moved to
  `0x9FFFFFFC` (`layout::kSentinelOffset = 0x1FFFFFFC`, fetchable and unbacked, no special case on the dispatch path).
  Verified across all 9,247 `main.dol` functions on both x86-64 and AArch64 (8,686 compared, 0 diffs); indirect-branch
  workloads remain flat (`syn_call_leaf` 0.27x Dolphin, `syn_fib15` 1.33x, `sprintf_int` 0.79x). Guest IBAT writes are
  not modelled (Brawl + Project+ boot and pass all 3 ranked replay checksums under this mapping).

- 2026-11-30: **Store-check coalescing and small-leaf inlining.** *Stores:* `CoalesceStores` (in `RunDefaultPasses`)
  groups a block's plain stores sharing one SSA root plus constant offsets (through Add/Sub of constants, so `stwu`
  chains and `stmw` share a root), clustered by offset, split at a 64-byte gap or a 512-byte span, at least 3 members.
  Each cluster gets one `StoreGuard` producing a token: the host address of the range when it is all RAM with zero
  policy bytes and does not wrap at the window end (its dirty bytes are set there), else bit 63 set over the guest
  address. Members become `GStore*` (`test; js; store [token+off]` on x64, `tbnz #63; str [token, #off]` on
  AArch64); a failed guard sends every member through the complete store in program order, so invalidation is exactly
  as before, and unaligned members are fast too. Unrelated stores may sit between members (they never add a policy
  byte); helpers, Interp, icbi/dcbf, barriers and terminators end a group (verifier-checked). *Inlining:* a `bl` to a
  leaf of at most 16 words (no call, no LR write, no bctr, no sc/rfi/trap/invalid/Interp fallback, no hooked word) is
  lowered in place: LR = return address, every blr jumps to the continuation; the callee's words join the code ranges
  and content hash (kFrontendVersion 2); precompile workers repeat discovery's decisions (`RegionOptions::inlineSites`).
  Deviation: a new op `RegionValid` brackets each inlined call where a real call would have dispatched and checked
  validity, and the check before it also polls RequestStop; `ElideValidityChecks` drops checks with no store or helper
  since the region was last known valid, keeping one poll per cycle (without them a callee patched within one
  activation ran stale and a loop whose calls were inlined ignored RequestStop). SetHook drops regions that decoded a
  newly hooked word (re-setting the same hook every frame costs nothing); cached records containing a hooked pc are
  rejected. Limit 16 by measurement (x64 host bytes +9% at 16, +21% at 32, no benchmark gain from 32). Same core and
  snapshot, off -> on: memset_4k 2.84 -> 1.39 ms (0.67x Dolphin), syn_call_leaf 4.92 -> 0.60 ms (0.28x), syn_fib15
  2.93 -> 2.66 (1.34x), sprintf_int -11%. Code size x64 35.24 -> 32.79 bytes/insn, a64 48.06 -> 44.57. Geometric
  mean over 30 workloads, tree before this wave -> after: 1.223x -> 0.852x Dolphin (shared, loaded machine). No
  call-path change (no safe win: the cost is the State stores / reloads the transfer contract requires). Not done:
  one guard per loop (memset's guard is ~40% of its unrolled body; needs trip-count analysis).

- 2026-11-30: **Embedding features: MMIO store handler, hook results and boundaries, reclamation under suspended
  fibers.** MMIO window = canonical 0x0C000000 + 32 MiB (guest 0xCC000000-0xCDFFFFFF incl. 0xCD800000, as wiicompiled
  backs), private memory with `kPolicySlow` pages; loads are plain; every store path already funnels into
  `Runtime::SlowStore`, which hands MMIO stores (no lock) to `Engine::SetStoreHandler`; Poyo never writes the backing,
  the embedder writes register values via `GuestMemory::MmioHost`. Cost 6.7-7.4 ns per compiled store (RAM 0.16 ns).
  `HookFn` returns `HookResult` {Return, ContinueAt, RunOriginal, Exit}; the hook stub returns 0 (guest return) or a
  code offset continued with NPC = State::pc. Hooked pcs are region boundaries (never decoded except as the entry of
  their RunOriginal region, whose back edges exit so the hook fires again; side table, never published or persisted);
  `InstallLocked` rejects records whose ranges hold a hooked pc (binary search over the sorted hook list). Hook cost
  16.5 ns vs 1.7 ns for a guest call (x64; the engine lock is taken twice). Reclamation: an activation registry; stubs
  record the topmost frame sp (kSlotFrameSp) at the only two C++ boundaries (PoyoRtLookup, PoyoRtHook; AArch64 stubs
  reload x30 from the frame); a reclaim drops every region, waits on the engine lock's condition variable until no
  activation runs compiled code, points every host-return slot into region code (suspended fibers' stacks included)
  at a stale-return stub that dispatches like a failed validity byte, then resets the arenas; IR regions are
  refcounted for suspended IR loops. Pause 0.5 / 0.8 / 1.3-2.2 us for 1 / 16 / 64 suspended activations of 33 frames
  (x64); verified with ucontext, Windows fibers and a hand-written aarch64 switch (musl has no ucontext), nested
  activations, stale frames under newer ones, and a 4-thread handshake under TSan. Designed, not built: a gather-pipe
  fast path (pipe address in EngineOptions, {cursor, limit} in the constants area, inline append for constant-address
  stores; Brawl's vertex writes would otherwise cost ~0.4-1 ms per drawn frame at ~7 ns each).

- 2026-11-30: **Write-gather pipe (EngineOptions::gatherPipeAddress).** Stores whose guest address is a compile-time
  constant equal to the pipe's (canonically; any size; stfs / stfd / psq_st after their conversions) append inline to
  a 4 KiB buffer owned by the activation (its rt::Entry), through State scratch slots `kSlotPipeCursor` /
  `kSlotPipeLimit` (`cursor > limit` takes the ordinary slow path; the spill area now starts at slot 18, 1,136 bytes).
  State slots rather than the constants area: no address in the code (records stay portable), one per State (host
  threads never share a buffer), one `ldr` on AArch64. Every other pipe store (computed address, full buffer,
  run-time-GQR psq stubs, interpreter fallbacks, dcbz) reaches `Runtime::SlowStore`, which appends to the same buffer
  with an exact-fit rule, so all modes give identical bytes and runs. Delivery: the existing StoreHandler, one call
  per run (address = the configured pipe address, size up to 4096). Ordering: pending bytes are delivered before
  Poyo calls the embedder (handler for any other MMIO store, hook, time base) and before Run / Call returns; nested
  activations save / restore the slots; fibers switch only inside hooks, so a suspended fiber never holds pending
  bytes. Only the exact address is buffered (Brawl uses only it). CoalesceStores skips constant-MMIO stores. The pipe
  address is in the cache fingerprint. Cost (x64): constant-address stw 8.25 -> 0.34 ns, stfs 8.43 -> 0.72 ns, vertex
  (3 x stfs + stw) 33.7 -> 2.24 ns; computed-address pipe stores unchanged (~8.6 ns; next step if Brawl's FIFO base
  is reloaded after calls: a pipe test in the shared store stubs).

- 2026-11-30: **FP hot-path optimization: lane simplification, single-precision provenance, inline FMA tie fixup,
  pure-IR estimate FPSCR, and x64 AVX 3-op emission.** *Lane algebra:* `SimplifyLanes` (`src/ir/lanes.cpp`, in
  `RunDefaultPasses`) eliminates redundant `Ps0`/`Ps1`/`InsertPs0`/`MakePair`/`Dup`/`BitsToF64`/`F64ToBits` chains
  and CSEs lane moves by dominance; `InsertPs0` into a matching `StateRemat` emits one 8-byte `movsd`/`str` instead
  of a 16-byte load-insert-store. *Single provenance:* `SingleLanes` (`src/ir/lanes.cpp`) tracks lanes known to have
  zero low 29 fraction bits (`SingleToDouble`, `PsqLoad*`, single/paired ops, sign/select/lane ops, and `FRes` when
  its input is single-provenance so double-NaN payloads are preserved), skipping `Force25Bit` on known-single `frC`
  in x64 and AArch64. *FMA:* x64 `EmitFma` loads `c` into the destination (`vfmadd132`/`vfmsub132`, or
  `vfmadd213`/`vfmsub213` when `b` is in memory and `a` in a register), merges the NaN and single-tie cold checks
  into one `vpand`/`vpcmpeqd`/`vptest` test, and executes `MaddTie` inline (`EmitFmaTie`) on the cold path (calling
  the thunk only on NaN). *Estimate FPSCR:* `fres`/`frsqrte`/`ps_res`/`ps_rsqrte` lower their `FX|ZX`/`FX|VXSQRT`
  updates purely in IR (`src/frontend/lower.cpp`) using `CmpF` (`r == +inf` iff `Bits(x) == 0` for `fres`/`ps_res`;
  `x` vs `0.0` for `frsqrte`/`ps_rsqrte`), `AndC`, and `Select` instead of `CallHelper`, eliminating call-clobber
  spills on both backends. *x64 FP polish:* three-operand VEX forms when `cpu.avx` is present (and 3-op `vblendvpd`
  for `FSel`/`PsSel`), RIP-relative `kConstCrvTable` loads in `EmitCmpF` (-21 B/compare), and `(exp - 874) <= 22` in
  `EmitDoubleToSingle` so `+-0.0` stays on the inline fast path. Quiet 30-workload benchmark (`run_bench.sh`):
  **0.710x Dolphin Jit64** geometric mean (was 0.852x; `sin`/`cos` 0.91x, `atan2` 0.89x, `mtSinCosf` 0.96x, `tan`
  1.03x, `PSMTXInverse` 1.07x, `PSMTXConcat` 1.14x, `PSMTXConcatArray16` 0.67x, `syn_fp_double` 0.68x,
  `syn_fp_single` 0.79x, `syn_paired` 0.89x; all 30 match). Verified on x64 (32/32), x64-asan (32/32), x64-tsan
  (32/32), a64-linux/QEMU (28/28), win64/Wine (31/31), and `oracle_diff --engine all` (0/77,454 + 0/30 exact diffs);
  `poyo_dump --stats 2000` 32.96 B/insn (x64) and 46.78 B/insn (a64).

- 2026-11-30: **GQR specialization under suspended fibers (`src/runtime/gqr.cpp`, `drive.cpp`).** Previously
  `!SoloLocked()` (`active_ != 1`) promoted a GQR to dynamic on any change whenever another activation existed—so with
  `wiicompiled`'s fibers suspended inside hooks, every GQR became dynamic immediately. Soundness only requires that
  activations currently executing compiled code (`a.inCode == true`, counted in `running_`) agree with `gqr_.value[n]`
  for every specialized GQRn: suspended fibers (`inCode == false`) cannot execute compiled code without first passing
  through `DriveLookup`, `LookupFromCode`, or `HookFromCode`. `GqrSyncLocked` now runs under the same `mutex_` hold
  as `FindOrBuildLocked` and `EnterCodeLocked` (and again after any `ReclaimWorldLocked` that dropped the lock),
  closing the TOCTOU window between syncing and entering compiled code; `GqrChangedLocked` promotes a GQR to dynamic
  immediately only when `otherRunning` is true (`running_ > 0` on sync, `running_ > 1` on `PoyoRtGqrWrite`), or after
  `kGqrThrashLimit` (8) changes. Verified with two host fibers alternating through hooks with different GQR2, shared
  GQR3, and a one-time GQR4 change while suspended (exact results; GQR3/GQR4 stay specialized and GQR2 stays
  specialized until the thrash limit, then stops invalidating) plus a TSan-clean concurrent two-thread disagreement
  test.

- 2026-11-30: **Precompile worker arenas and Windows lazy commit (`precompile.cpp`, `backend.h`, `a64_backend.cpp`,
  `vm_win.cpp`, `exec_memory.cpp`).** Workers previously allocated a private `ExecMemory` with the engine's full code
  capacity (256 MiB x up to 16 workers = 4.02 GiB pagefile commit on Windows) only because AArch64 picks stub branch
  forms from arena capacity (`<= 128 MiB`). `RegionEnv::targetArenaCapacity` decouples them: workers now compile one
  region at a time into a reusable 4 MiB code / 256 KiB data scratch arena (reset before every compile) while passing
  `exec_->codeCapacity()` so portable records remain byte-identical (`RuntimeCacheDol_PlacementInvariance` passes on
  x64, win64, and a64). On Windows, `ExecMemory` now creates its dual-mapped code section with `SEC_RESERVE` and its
  data arena with `MEM_RESERVE`, committing 64 KiB granules on demand in `AllocCode` (`rw_` as `PAGE_READWRITE`,
  `rx_` as `PAGE_EXECUTE_READ`, W^X preserved) and `AllocData` (`PAGE_READWRITE`). Engine + 16-worker `ExecMemory`
  Windows commit charge drops from 4,400 MiB (4.30 GiB) to ~2.1 MiB at startup (~43 MiB peak with all of `main.dol`
  installed; verified via `VirtualQuery` under Wine).

- 2026-11-30: **Milestone 4 first bring-up (`build/worktrees/poyo-m4`, branch `poyo-m4`, CMake `MKW_POYO`).**
  Seams 1-9 implemented behind `MKW_POYO` (zero translated shards, zero embedded retail bytes): boots `main.dol` +
  Gecko `codehandler.bin` + Project+ `RSBE01.gct` (12,801 lines), links Syriinge `sy_core` and all `.rel` modules in
  place via guest `OSLink`/`OSLinkFixed` with post-link AOT `Precompile`, adopts Poyo `GuestMemory` + gather pipe
  (`0xCC008000` -> `GX_HLE_FIFO_WriteBurst`), per-fiber `State`, and rollback architectural state sync. Passes all 3
  Project+ ranked replays with Dolphin-matching per-frame checksums at rollback distance 4 (`ab.py ab --rounds 2`,
  6/6 valid, frames `[600, 2400)`): `poyo` 18.006 ms/update (`shown` 5.499, `resim` 4.056, `save` 0.051, `load` 0.100)
  vs Dolphin 5.256 ms/update (`shown` 1.845, `resim` 1.044, `save` 0.040, `load` 0.095). `save`/`load` match Dolphin;
  the `shown`/`resim` gap (despite Poyo's 0.710x raw CPU speed) is the next profiling target (Seam 10: native hook
  `HookScope` `CpuContext` copying, engine lock on hook dispatch, and hot native bodies).

- 2026-11-30: **M4 profiling & runtime hot-path fixes (18.01 -> 5.31 ms/update, parity with Dolphin on pure guest
  code).** `perf` on the main game thread during steady-state gameplay (`frames [600, 2400)`) revealed JIT code
  (`memfd:poyo`) was only 25% of CPU time while ~65% was a continuous per-frame invalidation/recompilation storm
  triggered by Project+'s Gecko codehandler (`codehandler.bin`) rewriting unchanged patches + `dcbst`/`icbi` into code
  pages and rollback restoring unchanged code blocks. Fixes landed across Poyo and `poyo-m4`:
  1. *Compare-before-invalidate & hash-verified `icbi`/`dcbst`/`dcbf`* (`runtime.cpp`, `guest_memory.cpp`,
     `brawl_dirty_memory.h`, `brawl_online_core.cpp`, `brawl_rollback.cpp`): `SlowStore` and `Runtime::Write` compare
     written bytes against RAM under `mutex_` and skip invalidation (and unchanged `SlowStore` writes) when identical;
     `Region::codeHash` lets guest `icbi`/`dcbst`/`dcbf` (`InvalidateEntry`/`InvalidateRuntime`) skip `KillLocked` when
     a region's bytes still match (public `Engine::InvalidateRange` stays unconditional); rollback's `RestoreBytes`
     skips `PoyoCodeWritten` when restored code-page bytes are unchanged; fast `GqrSyncLocked` and skip-unchanged
     `ApplyFpscr` -> `8175b1` **17.40 -> 6.34 ms/update** (2.75x).
  2. *`LockedCacheDma` bulk memcpy + x64 `kStubStore1-8` fast paths + inline `ApplyFpscr`* (`interp.cpp`,
     `x64_backend.cpp`, `backend.h`, `fpenv.h`): `LockedCacheDma` replaces 32-byte/1-byte loops with one `memcpy` +
     `memset` on contiguous plain RAM/LC; x64 `kStubStore1-8` inline computed-address gather-pipe appends, misaligned
     plain-RAM stores with exact `[first, last]` dirty marks, and unchanged `kPolicyCode`-only RAM stores before saving
     any caller-saved registers -> `8175b1` **6.34 -> 5.50 -> 5.20 ms/update**.
  3. *Lock-free `HookFromCode` + `Engine::SetLeafHook` + lightweight M4 hooks* (`engine.h`, `runtime.h`, `runtime.cpp`,
     `drive.cpp`, `gqr.cpp`, `poyo_bridge.cpp`): immutable `HookSnapshot` + Dekker `running_`/`reclaiming_` (`seq_cst`)
     + seqlock GQR mirror eliminate both `mutex_` locks on steady-state hooks; `Engine::SetLeafHook` skips the
     `running_` RMWs, FPSCR reload and GQR check for pure leaf C hooks (used for pure `GX__*`, `DC*`, `OS__GetTime`,
     `OSDisable/Enable/RestoreInterrupts` with `FastLeafTypedHook` copying only volatile arg regs); `FastLockMutex` /
     `FastUnlockMutex` skip `HookScope`'s 1,200-byte context save; `PPCSync` unhooked so guest `sync; blr` inlines ->
     `8175b1` **5.20 -> 4.89 ms/update** (`memfd:poyo` now 67.4% of main thread).
  Verified across `x64` (32/32), `win64`, `a64-linux`, `x64-asan`, and `x64-tsan` (0 data races). Quiet 2-round,
  3-replay A/B (`ab.py ab --rounds 2 --id poyo-m4-opt1`, 6/6 valid matching Dolphin checksums): `poyo` **5.313
  ms/update** (`shown` 1.878, `resim` 1.063, `save` 0.036, `load` 0.077) vs Dolphin **5.192 ms/update** (`shown` 1.821,
  `resim` 1.031, `save` 0.039, `load` 0.094) — `+2.27%` (95% CI `-0.33%` to `+4.94%`, `load` `-19.32%` wins 6/6),
  with zero game-native bodies (`gecko_handler`, `g3d_calc`, `mtx`, `game_natives`, `axfx_native`) wired yet.
- **M4 native bodies, x64 direct leaf-hook trampolines, and `v0.7.8` rebase -> 4.104 ms/update (20.3% faster than
  Dolphin, within 6.31% of static recomp Emissary):**
  1. *Poyo engine (`include/poyo/engine.h`, `src/backend/backend.h`, `src/backend/x64/x64_backend.cpp`,
     `src/runtime/{jit_abi.h,runtime.h,runtime.cpp,drive.cpp,precompile.cpp}`)*: extended `Engine::SetLeafHook` to
     handle `HookResult::RunOriginal` / `ContinueAt` / `Exit` fallbacks and added x64 direct per-hook leaf trampolines
     (`EmitLeafHookStub`, ~64 B published directly into the dispatch table: pipe-empty check, `movzx eax, al`, `ret 8`,
     cold `PoyoRtHookFallback`), eliminating `PoyoRtHook` / `HookFromCode` / `HookSnapshot` lookup on every leaf hook.
  2. *M4 native bodies & fast paths (`poyo-m4`, commit `27f73ef`, rebased cleanly onto `origin/master` `v0.7.8`
     `a1c311c`)*: registered no-op `BrawlDirtyMemory::consumingMarks`/`restoredMarks` (eliminating per-frame
     `GeckoPlan::Classify` storms); fixed `HookScope` stale-FPSCR and removed outer 2,400-byte persistent `CpuContext`
     save/restore; added pristine `main.dol` `CodeGuard` (`NativeCodeIntact`) + guarded after-prologue hook at
     `0x801A64B4` (`DrawResMdlDirectly`, preserving Syringe/`PPOnline/local_aspect.cpp` at `0x801A64B0`); wired
     `mtx.cpp`, `g3d_calc.cpp`, `game_natives.cpp`, and `axfx_native.cpp` (`AXFX_ASYNC=1` + 13 `AxfxJoin_*` leaf hooks);
     added `State`-only zero-dead-stack entry points (`BrawlMtx_PoyoPSMTX*`, `G3dCalc_PoyoKeyFVS{32,48}` with branchless
     host-float FMA `PoyoHermite`, `G3dCalc_PoyoToMtx33`, `SkipDeadStack()` for float `game_natives`, direct C++
     `LCQueueWait`, and `SetLeafHook` uncontended `PoyoTryLockMutex`/`PoyoTryUnlockMutex`).
  3. *Verification*: all 5 Poyo presets built and passed (`fix-x64` 32/32, `fix-x64-asan` 32/32, `fix-x64-tsan` 32/32
     with 0 races, `fix-a64-linux` 28/28 under QEMU, `fix-win64` clean cross-build). Quiet interleaved 2-round, 3-replay
     3-way A/B on `v0.7.8` (`ab.py ab --rounds 2 --id poyo-m4-v078-vs-static`, 6/6 valid matching Dolphin checksums per
     config):
     - **Static recomp Emissary (`v0.7.8`, `6f9a0f98fce8`)**: **3.859 ms/update** (`8175b1` 3.580, `9cd3ce` 3.960,
       `a71263` 4.038; `shown` 1.494, `resim` 0.719, `save` 0.032, `load` 0.055)
     - **Poyo (`poyo-m4`, `27f73ef`)**: **4.104 ms/update** (`8175b1` 3.813, `9cd3ce` 4.118, `a71263` 4.381;
       `shown` 1.467, `resim` 0.751, `save` 0.031, `load` 0.236) — **+6.31%** vs static (+4.09% to +8.57%, 95% CI),
       **-20.3%** vs Dolphin; `shown_frame` is **-1.65%** vs static (wins 4/6) and 74% of the +0.245 ms gap is in `load`
       (`0.236` vs `0.055 ms`, waiting in `SnapshotRestore`'s `aurora_gx_sync()` on async `DrawResMdlDirectlyHook`).
     - **Dolphin**: **5.148 ms/update** (`8175b1` 4.771, `9cd3ce` 5.249, `a71263` 5.423; `shown` 1.809, `resim` 1.023,
       `save` 0.039, `load` 0.092) — +33.37% vs static.
  4. *Load-regression fix (`c90f9d3`) & apples-to-apples re-profile*: `ApplyFifoPacketsDirect` (`gx_fifo.cpp:1147`) and
     `GX_HLE_FIFO_WritePackets_G3D` (`gx_fifo.cpp:1282`) were missing `GX_HLE_NoteDrawSyncToken(bpWord)`, so Poyo's
     burst gather-pipe flushes never saw `0xFFE0` and `GX_HLE_FrameEndFlush` (early present) never fired — leaving
     deferred `DrawResMdlDirectly` jobs to drain inside `SnapshotRestore`'s `aurora_gx_sync()`. Adding
     `GX_HLE_NoteDrawSyncToken` (and moving `GX__Flush_HLE`/`GX__CopyDisp_HLE` out of `IsPureLeafTypedNative`) fixed
     `load` immediately (`aurora_gx_sync` wait `0.000 ms`). Quiet 2-round, 3-replay A/B (`poyo-m4-v078-loadfix`, 6/6
     valid each):
     - **Static (`v0.7.8`)**: **3.976 ms/update** (`shown` 1.557, `resim` 0.732, `save` 0.034, `load` 0.059)
     - **Poyo (`G3D_NATIVE_ASYNC=0`)**: **4.322 ms/update** (`shown` 1.759, `resim` 0.783, `save` 0.033, `load`
       **0.057**, `-2.30%` wins 4/6) — **+8.70%** vs static (95% CI `+5.72%` to `+11.76%`), beating `G3D_NATIVE_ASYNC=2`
       (**4.457 ms**, `+11.98%`, `load` **0.058**, `-1.87%` wins 5/6) on 6/6 runs once early present syncs at frame end.
     - *Main-thread `perf` profile (`8175b1`, 15,099 `cycles:u` samples)*: `memfd:poyo` 61.2%, `poyo_rt` 5.27%,
       `gx_aurora` 3.81%, `rollback` 3.36%, `gecko_handler` 1.90%, `g3d_calc` 1.24%, `mtx` 0.72%, `g3d_native` 0.70%.
       Top Poyo-specific targets: non-leaf hooks (`HookFromCode` 0.58% + `Runtime::Enter` 0.43% + `FromContextT`
       0.32% + `DriveNative` 0.23% + `NativeCodeIntact` 0.15% = 1.71%, led by `G3dCalc_CameraMtx` at 246.7 calls/frame),
       generic `FastLeafTypedHook` + `AbiTrampoline` (0.81%), `Op::Icbi`/`DcbFlush` -> `InvalidateLocked` + `Hash64`
       (0.60%), thunked `isa::FRsqrte` (0.34% + caller-saved JIT spills), and `PsqLoadValueInterp` (0.14%).

## Milestone 4 plan: running all of Brawl under Poyo inside `wiicompiled/` (from a full map of its seams)

Today's coupling: 120,362 translated functions in 620 shards (573 MB of C++); 183k direct calls, 93k indirect-call
sites and 32k indirect jumps through per-site caches; ~350 HLE natives in one registry (typed, args from r3-r10 /
f1-f8); all guest threads share one `CpuContext` copied in and out at fiber switches (switches happen inside HLE
calls, 8 MiB host stacks); lean memory with the same canonical layout as Poyo (mask 0x3FFFFFFF, MEM1 x4 aliases,
MEM2 at 0x10000000, LC at 0x20000000) but with its policy/dirty tables inside the window; 126 `.rel` modules
translated ahead and pre-linked at fixed homes; main-loop hooks in the interpreter for rollback, pacing and sound.

Seams, least to most invasive:
1. Guest-call funnel: `InvokeIndirectCpu` / `InvokeIndirectJump` / `RunUntranslatedOrFail` call Engine::Call / Run;
   the 83 named `func_X` externs forward there; the ~14 "is it translated?" callback checks become "is it guest RAM?".
2. Native registry -> Poyo hooks: one generic thunk (State -> CpuContext, CpuContextScope, rawCpuInvoker, copy back
   changed fields, catch everything since hooks are noexcept).
3. Register sync: CR through nibbles (write back only changed fields), XER pack/unpack, FPR ps0 <-> `fpr[i].d` with
   change-only write-back (keeps ps1), hid0/1/2 <-> spr[].
4. Memory: Poyo's GuestMemory owns the window; `g_leanBase`, `leanBlocks` (same byte-per-64-B format, aliased MEM1
   slice) re-pointed; wiicompiled's in-window policy tables become pointers or Poyo's policy map;
   `BrawlDirtyMemory::Mark` (host writes, DVD DMA) also calls InvalidateRange.
5. Code changes: drop GuestCodePatch / write traps / code variants (Poyo's write tracking replaces them).
6. Modules: the game's own OSLink links `.rel`s in place (Dolphin-identical); AOT precompile after OSLink.
7. Boot image: a DOL loader + `codehandler.bin` instead of the generated embedded data sections (zero retail bytes).
8. Mid-function hooks (rollback loop top / frame end, pacing, sound) and wrappers around 0x80017618 / 0x8002A210 /
   0x80029438.
9. Threads: a State per GuestFiber; save states (host-stack copies + longjmp) are incompatible with compiled frames.
10. Native bodies (mtx, g3d_calc, axfx, game natives, Gecko handler) rewritten against State: performance only.

Poyo additions this needs (before the first boot): a public MMIO store/load callback (game code writes the GX FIFO
at 0xCC008000 inline); hook results "continue at state.pc" and "run the original code", and hooked pcs as region
boundaries (a hook must fire when reached by a branch inside a region, not only by a dispatch); code reclamation that
works while suspended fibers hold compiled frames (today the arena resets only when no Run/Call is active anywhere).
First boot (title and menus, no online/rollback/mods): ~15-20 files, ~1,000-1,300 lines, mostly a new
`src/poyo_bridge.{h,cpp}` behind a `MKW_POYO` CMake option that skips the shards. Then hooks (unblocks the online
core, rollback and the benchmark: ~10 s per replay run, valid only when replay checksums match).

- **Dragoon (Tier 2), security hardening & architectural polish**:
  1. *Dragoon (Tier 2 optimizing compiler)*: renamed the Tier 2 pipeline (`src/ir/dragoon.{h,cpp}`, `Tier::Dragoon`,
     `ExecMemory::AllocDragoon`, `EngineOptions::dragoon`) after the Kirby Air Ride machine, and
     unified Baseline and Dragoon behind a single `ir::RunPipeline` (`src/ir/pipeline.{h,cpp}`) shared by on-demand
     compiles, background `Precompile` workers, and `poyo_dump --dragoon`. Dragoon adds SDA
     (`r2`/`r13`) constant specialization + `.sdata2` load folding, interprocedural dead-on-call `StoreReg` elimination,
     software byte-swap recognition, dominator-tree GVN, natural-loop LICM, cross-block guest memory forwarding, loop-
     aware block layout, and contiguous 2 MiB-aligned hugepage zone placement (`ExecMemory::AllocDragoon`), cutting
     Brawl `8175b1` rollback update latency from ~4.32 ms down to ~3.2 ms (beating static recompilation by ~20%).
  2. *Security hardening*: tightened W^X (`vm::SetJitWritable`), added strict bounds / overflow checks in `portable.cpp`,
     `disk_cache.cpp`, `dol.cpp`, `rel.cpp`, `snapshot.cpp` (rejecting aliased MEM1 ranges), and `verify.cpp`; enforced
     x86-64/AArch64 fetch-range and stack-limit checks before entry promotion calls; replaced `POYO_CPU_DISABLE`
     bypassing duplicate CPUID in `fp_sse.cpp` with `HostCpuFeatures()`.
  3. *Project rename & cleanliness*: renamed `PoyoPC` -> `Poyo` (`poyo/`, `include/poyo/`, `namespace poyo`,
     `POYO_PERF_MAP`, `memfd:poyo`, `POYOPAK1`/`POYOIDX1`, `MKW_POYO`). Fixed Dragoon promotion immediate dispatch
     publication (`InstallDragoonLocked`), stale Baseline revival after SDA initialization (`SdaChangedLocked` /
     `ReviveLocked`), FP-environment compare-branch fusion guards, `Op::CallHelper` operand remapping in Dragoon passes,
     and AArch64 perf-map stub naming (`Backend::HelperStubName`).
  4. *Zero third-party dependencies (`x64_emitter`)*: replaced vendored `third_party/xbyak/` (~9.1k lines) with a
     Poyo-native ~790-line TPDE-style growing `TextWriter` + minimal x86-64 `CodeWriter` (`src/backend/x64/x64_emitter.{h,cpp}`),
     eliminating the 8-attempt buffer-retry loop, thread-local `Xbyak::GetError()` state, `Xbyak::LabelManager` hash
     maps, and `Xbyak::Operand` slicing hazards; verified 249/249 instruction/addressing cases bit-for-bit against
     GNU `as` (`poyo_backend_x64_encoder_tests`).

- 2026-12-01..02: **Single-tier collapse, cleanup, and unified execution tests (`1998c30`..`5ec8c4a`):**
  1. Collapsed Baseline and Dragoon into a single optimizing tier (`ir::RunPipeline` everywhere; dropped countdown
     promotion, `Tier::Dragoon`, `AllocDragoon`, `InstallDragoonLocked`, unused `SnapshotStore`, `fpThunksOnly`,
     standalone bench tools, and the Dolphin oracle after 0-diff parity was locked in).
  2. Merged `GLoad`/`GStore` via `kFlagGuarded`, unified the x86-64 and AArch64 backend execution suites into shared
     `backend_exec_{ops,fp,flow,fuzz}_tests.cpp` (-1,851 LoC), and added `EngineOptions::mapLowBranchesToMem1` so Wii
     IBAT1 mods (Project+, Cobalt, BrawlEx) targeting `[0, 32 MiB)` with `ba`/`bla`/`bca` work natively.

- 2026-12-02: **Tail-latency elimination, complete `DiskCache` removal, Windows polish & test deduplication (`f7a7d3f`..`5c239e1`):**
  1. *Lock-free dispatch & compiler speedups (`f7a7d3f`)*: split `activations_` onto `activeMu_`, added lock-free
     `DriveLookup`, prioritized foreground threads over background workers (`fgWaiters_` + brief contention backoff),
     reused worker `Snapshot` buffers, flattened IR `Builder`/`Liveness`/`StateValues`/`RegAlloc`/`LaneCse`, and added
     `DolDataSpans`/`RelDataSpans`/`FindDataCodePointers` + 4-arg `FindCallTargets`. `main.dol` single-threaded
     precompile dropped to **1.45 s** (**156.6 µs/region**, **338.5 ms** across 16 threads).
  2. *Why `DiskCache` was removed (`04f169c`)*: benchmarking 60 fps paced gameplay (Cobalt 1.34 & Project+) under 4-core,
     2-core, and simulated HDD I/O showed that multi-megabyte on-disk machine-code caches hurt HDD/cold-OS-cache tail
     latency, risked cross-version staleness, and added ~3,000 lines of serialization/ASLR machinery — whereas Poyo's
     in-RAM compiler (~157 µs/region) paired with a tiny **~84 KB** relocation-invariant hot-PC profile
     (`Cache/poyo/hot_pcs.bin`), two-lane hot/cold `Precompile` with small-batch preemption, 128-bit hash-validated
     RAM staging, Gecko C2/04 branch precompile, and truncated-exit precompile (`precompileTruncatedExits`) matches or
     beats warm disk caches on both SSDs and HDDs with zero code cached on disk. Deleted `cache_io.{h,cpp}`,
     `disk_cache.{h,cpp}`, `HostSymbols`, `RelocKind::Abs64` (`kSym*` / `a64::Sym`), `MakePortable` + round-trip
     self-check, `PortableReloc`/`PKind`/`PClass`, `CompileStats::unportable` (+ `statsMu_`), and frontend
     `contentHash`/`kFrontendVersion` (**-2,748 net LoC** in `poyo/`). `Place()` now relocates `backend::Reloc`
     directly from worker scratch arenas into the engine arena.
  3. *Steady-state & Windows tail-latency polish (`5094c69`)*: defaulted cold-entry precompile off for already-profiled
     modules (`BRAWL_POYO_PRECOMPILE_COLD=0`), scaled default workers conservatively via `clamp(avail/4, 1, 4)`
     (respecting `sched_getaffinity` / `GetProcessAffinityMask`), skipped `WriteDeferred` on non-code writes, added
     non-executable `ExecMemory::CreateScratch()` for workers (eliminating Windows worker `FlushInstructionCache`
     syscalls and macOS `MAP_JIT` toggles), raised Windows arena commit chunks to 1 MiB code / 256 KiB data, replaced
     sub-ms `sleep_for` on `_WIN32` with `yield()`, made `Place()` relocate in-place with single-pass 128-bit
     `RecordMatches` (`0.60 -> 0.34 µs/region`), and switched Windows `HotProfile` writes to atomic `MoveFileExW`.
  4. *Test deduplication (`5c239e1`)*: unified `ppc_enc.h`, `state_test_util.h`, `test_fiber.h`, `dol_test_util.h`, and
     `poyo_test::{Rng, EnvU64}`, deleted legacy `oracle_protocol.h` + 4 benchmark-only tests + subsumed tests + 4 dead
     `HelperId`s, and fixed truncated directed sweeps in `case_gen.cpp` (**-2,392 net LoC**; `x64` ctest **27/27** in
     `3.77s`, `x64-asan` **27/27**, `x64-tsan` **27/27**, `a64-linux`/QEMU **26/26**, `win64` `-Werror` + 10/10 `.exe`
     suites under Wine 11.0).
  5. *Final verified numbers*:
     - **Project+ `8175b1` (`ab.py check`):** **`2.965 ms/update`** (`shown` 1.084 ms, `resim` 0.573 ms, `save` 0.025 ms,
       `load` 0.040 ms, `valid 1/1`) — **-9.6%** faster than static recompilation (`3.280 ms/update`).
     - **Project+ Fox vs. Falco @ Battlefield (`cobalt_bench.py`, warm profile):** **`2.851 ms/update`** (`shown`
       1.082 ms, `resim` 0.534 ms, `0` desyncs) vs. Static `3.503 ms/update` (**-18.6% update, -14.7% resim**).
     - **60 fps paced tail latency (Run 2, ~84 KB `hot_pcs.bin`, 4c + HDD sim):** Cobalt `scMelee` 36.8–38.0 ms game
       (33.0 ms HDD), Project+ `scMelee` 31.6 ms game (31.9 ms HDD), `0` audio skips.
