# Poyo

**Poyo** is a clean-slate, bit-exact PowerPC 750CL (Broadway) recompilation engine written in C++20 for x86-64 (Linux, Windows) and AArch64 (macOS Apple Silicon, Linux).

It powers both background ahead-of-time lifting (`Precompile` into RAM-staged relocatable records) and on-demand just-in-time compilation through a single optimizing SSA IR pipeline — with no machine-code disk cache required.

## Architecture

```
Guest PPC words (0x80000000..0x9FFFFFFF)
   │
   ▼  src/frontend/      Region discovery (inlining, hook boundaries) & PPC → SSA IR
   ▼  src/ir/pipeline    Unified optimizing IR pipeline (O(N) simplify, GQR & SDA r2/r13 specialization,
                         .sdata2 folding, interprocedural dead-call-store DSE, bswap folding,
                         memory forwarding/coalescing, loop-aware layout, branch fusion)
   ▼  src/ir/regalloc    Linear-scan allocator with State-homed rematerialization & edge moves
   ▼  src/backend/{x64,a64}  Native machine-code emission (hugepage-advised hot/cold split)
   ▼  src/runtime/       Lock-free dispatch, write-tracked invalidation, stop-the-world reclaim,
                         lock-free HLE hooks, gather-pipe buffering, two-lane background Precompile
```

### Core Guarantees

- **Strict W^X**: No page is ever writable and executable simultaneously. Linux and Windows map a single shared memory object twice (RX execution view + RW write view); macOS uses `MAP_JIT` with per-thread `pthread_jit_write_protect_np` and `sys_icache_invalidate`. Compiled code is immutable once published; all mutable metadata (validity flags, link slots) lives in a separate data arena.
- **Bit-exactness**: Matches Brawl Online's Dolphin (`Jit64`, FMA3, paired-single & quantized load/store semantics) across x86-64 and AArch64, with a standalone reference interpreter (`src/interp/`).
- **Write-tracked self-modifying code & mods**: Code pages are marked in a flat store-policy table (`kPolicyCode`). Stores to code pages check a per-word code bitmap and invalidate only overlapping regions — no reliance on guest `icbi` and zero build-time mod knowledge.
- **Inline dirty tracking**: A 64-byte-granule dirty bitmap (`GuestMemory::DirtyMap`) tracks RAM writes inline in compiled code for sub-100 µs embedder rollback saves/restores.
- **Zero exceptions / RTTI, race-free concurrency**: Built with `-Wall -Wextra -Werror -fno-exceptions -fno-rtti`, verified under ASan/UBSan and TSan.

## Directory Layout

| Path | Role |
|---|---|
| `include/poyo/` | Public embedding API (`state.h`, `engine.h`) |
| `src/base/` | Host detection, endianness, hashing, CPU feature probes |
| `src/isa/` | PowerPC 750CL decoder and exact instruction/FP/PSQ semantics |
| `src/interp/` | Reference interpreter (executable specification & fallback) |
| `src/mem/` | Guest memory window, W^X `ExecMemory`, inline dirty bitmap |
| `src/ir/` | SSA IR, verifier, IR interpreter, simplification passes, unified `pipeline.*`, register allocator |
| `src/frontend/` | Region discovery and PPC-to-IR lowering |
| `src/backend/{common,x64,a64}/` | Shared runtime thunks, native x86-64 (`TextWriter` + `CodeWriter`) and AArch64 encoders |
| `src/runtime/` | `Engine` runtime, lock-free dispatch, GQR/SDA tracking, HLE hooks, two-lane `Precompile` workers & in-RAM staged relocation |
| `src/loader/` | DOL / REL parsing and entry discovery |
| `tests/` | Unit, differential, fuzz, multithreaded, and reclaim test suites |
| `tools/` | `poyo_dump` IR/codegen inspector |

## Building & Testing

Requires Clang, Ninja, lld, and CMake 3.24+. All build directories live outside the source tree in `../build/poyo/<preset>`.

```bash
# Native x86-64 (Release + debug symbols)
cmake --preset x64 && cmake --build --preset x64 -j && ctest --preset x64 --output-on-failure -j

# Sanitizers
cmake --preset x64-asan && cmake --build --preset x64-asan -j && ctest --preset x64-asan --output-on-failure -j
cmake --preset x64-tsan && cmake --build --preset x64-tsan -j && ctest --preset x64-tsan --output-on-failure -j

# Cross-compiled AArch64 Linux (tested under QEMU) & Windows x86-64
cmake --preset a64-linux && cmake --build --preset a64-linux -j && ctest --preset a64-linux --output-on-failure -j
cmake --preset win64 && cmake --build --preset win64 -j
```

## Embedding

Link against `poyo_runtime` (and optionally `poyo_loader`), include `poyo/engine.h`, configure `poyo::EngineOptions`, and drive execution per guest thread/fiber via `Engine::Call` / `Engine::Run`:

```cpp
#include "poyo/engine.h"

poyo::EngineOptions opts;
opts.gatherPipeAddress = 0xCC008000u;  // optional write-gather pipe (e.g. GX FIFO)
opts.compileThreads = 2;               // optional background precompilation workers (0 = auto 1..4)

std::string error;
auto engine = poyo::Engine::Create(opts, &error);
```

See [DESIGN.md](DESIGN.md) for the full design rationale, memory map, ABI specification, and benchmark history.
