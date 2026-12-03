# Android

The game as an Android app (`wiicompiled/android`, package `net.brawlonline.emissary`): SDL's activity
running `libmain.so` (the translated game, the runtime, SDL and Brawl Online's core in one library),
arm64-v8a for phones and x86_64 for the emulator.

## Building

    powershell -ExecutionPolicy Bypass -File tools\android\build.ps1 [-Abi arm64-v8a|x86_64] [-Install] [-SkipNative]

Needs the Windows host toolchain (`toolchain\env.ps1`), an extracted disc in `Disc\DATA`, and the Android
SDK with NDK 29 and JDK 17. Brawl Online's core is fetched at `brawl_online.lock`'s commit into
`build\brawl-online-android` and `tools\android\brawl-online-core-android.patch` is applied to it (the
`android` platform, logcat, a stand-in for Dolphin's AndroidCommon.h; the same changes are in brawlonline.net's
`core/`, so once the lock names a core that has them the patch is dropped). `tools\android\run.ps1` starts
the app and collects its logs and a screenshot.

## Playing

The setup screen ("Emissary setup") imports the disc (.iso/.ciso/.wbfs) and an SD card image. Offline, any
Project+ card plays as on a PC (its `RSBE01.GCT`).

From a PC over USB debugging, without root:

    powershell -ExecutionPolicy Bypass -File tools\android\device.ps1 [-Serial <id>] [-Install] [-Account launcher|<user.json>]

installs the APK and streams the extracted disc (`Disc\DATA`), the online card, NetplaySave and an account into
the app's internal storage (`files/data`, through `adb exec-in run-as`: files adb pushes to the external folder
stay the shell's and the game can't read them). Once `files/data` exists the app and the runtime use it instead
of the external folder. `build.ps1 -ApkAbis arm64-v8a` makes a phone-only APK (about half the size; a copy of
each APK is kept as `build\apk\emissary-<abis>.apk`).

Speed: `tools\android\perf.ps1 [-Serial <id>] [-Seconds 120] [-Name <label>] [-NoRestart]` turns on the runtime's
fps log (`setprop debug.nsmbw.logfps 1`), runs, and writes `build\logs\perf-<label>.md`: fps per 2 s window,
game-thread ms per frame (16.7 is the budget), worst frames, the device's temperature and thermal status before
and after, and from an online match the core log's session and `recomp display:` lines.

## The launcher

The app opens on Brawl Online's launcher, the desktop one's UI (brawlonline.net `launcher/`, `npm run build:android`
on the KittenBrix fork's `android-launcher` branch, design in its `launcher/ANDROID.md`), in a WebView
(`LauncherActivity`). `build.ps1` copies the bundle into `assets/launcher` from `-LauncherBundle`,
`BRAWL_LAUNCHER_ANDROID`, or `..\bo-android-platform\launcher\release\android` when built; an APK without it
starts the game as before. Sign-in, Play (queues, rooms), friends and chat, spectating, replays and their
highlights, match history, bug reports and settings work as on the desktop. Play without Project+ set up opens the
setup screen.

- `LauncherBridge` answers what the page asks the desktop's main process for; the desktop's own main-process code that
  needs only files and HTTP runs in the page. The app gives it HTTP to `*.brawlonline.net` (`LauncherHttp`, streamed:
  the accounts server sends no CORS headers), files inside the app's folders (`LauncherFiles`), and the game
  (`LauncherGame`: the play key, starting `GameActivity`, a playback with `BRAWL_ONLINE_REPLAY_COMM`, the logs zip).
- `GameActivity` runs in its own process (`:game`): quitting the game from its menu ends it and the launcher is
  shown again, which the launcher hears as the game closing.
- The launcher's settings are `files/launcher-settings.json` (what was changed), its sessions
  `files/launcher/sessions.json`; the game's `[Online]` settings follow them (input delay defaults to 3 frames).
- "Emissary setup" (the setup screen) imports the disc and downloads Project+ (or imports a card); without a disc the
  launcher opens it, and its Done goes back to the launcher.
- Endpoints the app does not answer yet are logged to `files/launcher-unhandled.txt` (and logcat, tag
  `BrawlOnlineLauncher`, which also has the page's console). A debuggable build's page can be driven with
  `tools/android/launcher_eval.mjs` over `adb forward tcp:9223 localabstract:webview_devtools_remote_<pid>`.

## Brawl Online

What the desktop launcher does before it starts a recomp for Play (brawlonline.net
`launcher/src/dolphin/emissary/launch.ts`), the app does at each start (`Online.java`) when "Play online" is on
and it has:

| | From | On the device |
|---|---|---|
| The online SD card: P+ with Brawl Online's plugin (`/Project+/pf/plugins/PPOnline.rel`) | the launcher's `netplay\pponline-sd\sd.raw` | `files/sd.raw` (+ `sd.raw.online`), opened read-only (`BRAWL_SD_VOLATILE_WRITES=1`) |
| Its netplay codes, `/Project+/NETPLAY.GCT` + `gc.txt` | the card | `files/Codes`, taken off the card at each start (offline: `RSBE01.GCT`) |
| The Brawl save template (P+'s `Sys/NetplaySave`) | the launcher's `netplay\User\NetplaySave` | `files/NetplaySave`, copied fresh into `files/NAND` at each online start; the player's own saves wait in `files/NAND.offline` |
| The core's User folder: `Config/Dolphin.ini` `[Online]`, `Online/user.json` (uid, play key, connect code) | signing in on the setup screen (the accounts API's `POST /v1/auth/login`, whose answer carries user.json; the session is ended again), or the launcher's | `files/User` (`BRAWL_ONLINE_CORE`) |

The launch environment goes to the runtime by `Os.setenv` and by `files/launch.env` (read in `SDL_main`):
under ARM translation (an arm64 build on an x86_64 device) `Os.setenv` never reaches the translated library.

**Without a PC**, the setup screen's "Download Project+ with Brawl Online" (`ProjectPlusDownload`) does what the
desktop launcher's first Play does: from P+'s own release (the launcher's pinned v3.2.1 zip, 1.85 GB) it takes only
`user/Wii/sd.raw` and `Sys/NetplaySave/`, with HTTP ranges, inflating the card as it arrives (no copy of the zip;
a dropped connection goes on from where it stopped). The zip's directory is checked against its pinned sha256 and
each file against its CRC-32 there. Then Brawl Online's plugin is written onto the card (`Fat32Image.writeFile`,
a long name and a short one, both FATs, FSInfo's free count). The plugin is in the APK (`assets/plugins`:
`build.ps1 -Plugins <folder with PPOnline.rel and PPOnline.json>`, `BRAWL_ONLINE_PLUGINS`, or
`..\bo-android-platform\launcher\release\plugins` after its `npm run stage:plugin`; an installed launcher's
`resources\plugins` works too), checked against its manifest; without it the button is not shown. It needs about
2 GB free.

From a PC with the launcher (signed in, having played online once), `tools\android\online.ps1 [-Account]`
pushes all of it over adb. The setup screen can also import the online card and the NetplaySave folder.

**Versions.** The core reports `appVersion` = the lock's (the Brawl Online release of the core it was built
from) and `platform` = `android`, `engine` = `emissary`. mm holds an `android` build to the newest recomp
release that has an `-Android.apk` download (that release's `manifest.json` `brawlOnline`), or to
`latest-emissary-android.yml` when one is published; until then, as any platform without a feed (the
oldest launcher feed at or above its version: a build of the current release's core plays, an older one is
told to update). Game reports, speed checks and logs show the platform and engine as for the desktop builds.

Not done: touch controls (a controller or keyboard plays), and an APK in the releases (CI).

## Performance and rollback (2026-11-28)

Measured on a Pixel 7 (Tensor G2, Android 17) with today's Galaxy-vs-desktop replay through the rollback benchmark's
probe (`tools/rollback_bench`), every frame rolled back 4 (`PPR_UNIFIED_BENCH_REPLAY=4`, unthrottled). The core logs a
`gprb frame cost` line every 600 frames (`files/data/User/Logs/dolphin.log`).

| build | re-run frame | shown frame | state load |
|---|---|---|---|
| flat memory (before) | 13.4 ms | 16.0 ms | 6.4 ms |
| lean memory | 11.6 ms | 16-18 ms | 6.4 ms |
| lean memory + P+ code variants | 7.9-8.6 ms | 11.6-13.0 ms | 2.9-5.2 ms |

A desktop re-run frame is ~1.7 ms. The interpreter's remaining time with variants is ~1.1 ms a frame (an interpreter profile: `MKW_INTERP_PROFILE`, which now
also builds for arm64): about half in Brawl Online's plugin (0x817C...), the rest in P+'s fighter and stage modules
loaded into heaps. Without variants, P+'s patched functions run in the interpreter (~1,900 calls and
290K guest instructions a frame); with them, 22 calls. Saves stay under 0.7 ms. Most of a load is
`aurora_gx_sync` (waiting for the GX thread to finish the frame just shown); the restore itself is ~1 ms
(`BRAWL_SNAPSHOT_TIMING=1` splits it). Skipping re-run frames' draws in aurora did not shorten that wait.

An online Direct on the final build (Pixel 7 vs Dolphin on the same LAN, 23 ms round trip, input delay 1): 59.9-60 fps,
rollbacks on 0.2-1.3% of frames (depth 1, now and then 2), ~15 ms a rollback, no desync. Android's online input delay
defaults to 3 frames, which makes them rarer still.

What the build does:

- **Lean memory** (`-DMKW_FLAT_MEMORY=OFF -DMKW_LEAN_MEMORY=ON`, stated in `build.ps1`): upstream's default; a build
  folder configured before it stays on flat memory unless told. Also halves the APK (563 -> 283 MB).
- **P+ code variants** (`build.ps1 -CodeVariants <spec.txt>`, or `EMISSARY_CODE_VARIANTS`): see below. Without a spec
  the build works, only slower.
- **Light re-runs** (Android's default): every rollback re-run hides the scene's layers and shadows, the last one too
  (the core's `ResimHide`, extended by `brawl-online-core-android.patch`: `PPR_GPRB_RESIM_HIDE_LAST`), and draws no
  models (`g3dn::SetDrawSuppressed`, `BRAWL_RESIM_LIGHT`). The frame after a rollback shows the last real frame's
  picture again (`VI_HLE_BeginLightResim` keeps the display copy), so a correction shows one frame later. Online on the
  Pixel 7: a re-run frame 10.2-11.9 -> ~7 ms, a one-frame rollback ~14.5 -> ~10.5 ms, 0 desyncs over a full game.
  `BRAWL_RESIM_LIGHT=0` and `PPR_GPRB_RESIM_HIDE_LAST=0` draw the last re-run in full again.
- **Performance hints** (`src/android_perf_hint.cpp`, Android 13+): each presented frame reports the game thread's work
  (less the pacing's sleeps) against 16.7 ms, so the kernel raises the clock from the first heavy frame (a rollback)
  instead of a few frames later. `BRAWL_PERF_HINT=0` turns it off, `=log` logs what it reports.

### Making the code-variant spec on a phone

The spec is Project+'s code as it sits in memory: it stays out of this repository (keep it under `build/`). On a
build without variants, with the app set up (`device.ps1`) and a Brawl Online replay pushed to the app's files:

1. `files/data/bench/comm.json`: `{"commandId": "vdump", "replay": "<app files>/data/bench/r.brep"}`.
2. `files/data/debug.env`: `BRAWL_ONLINE_REPLAY_COMM=<that comm.json>`, `BRAWL_PAD_SCRIPT=nosuchscene+99999:A`,
   `BRAWL_DUMP_ON_SCENE=scMelee:80001800-80003000,80550000-80566000,80566000-80580000,80004000-80406500,80673F00-80B85000,81050000-81070000:<app files>/data/vdump/pp`.
3. Start the app; when `comm.json.status.json` says `"at_end": true`, pull `vdump/pp_*.bin` and the run's
   `Logs/<run>/console.log`.
4. `python wiicompiled/projects/brawl/tools/gen_variant_spec.py build/source/wiicompiled <dumps>/pp <out> --patched-log
   console.log` (against the translated source of a build without variants), then build with
   `-CodeVariants <out>/spec.txt`.

A new P+ card or plugin leaves the variants whose code changed to the interpreter until the spec is made again.

### Measuring on a device

`build.ps1 -BenchProbe` puts the benchmark's probe in the core (inert unless `PPR_UNIFIED_BENCH_OUTPUT` is set); a
replay played through `BRAWL_ONLINE_REPLAY_COMM` with `BRAWL_UNTHROTTLED=1`, `PPR_GPRB_NO_FRAME_COST=1`,
`PPR_UNIFIED_BENCH_REPLAY=<distance>`, `PPR_UNIFIED_BENCH_REGION_SET=gp-v29` and `PPR_UNIFIED_BENCH_OUTPUT=<csv>` runs
as a sync test (every frame rolled back, desyncs reported). A build without `-BenchProbe` takes the probe out again.

### Tests on a device

`tools/android/test.ps1 [-Serial <adb serial>]` builds the runtime's CTest tests for arm64 and runs them over adb. On the
Galaxy S24 Ultra 23 of 24 pass; the paired-single reserved-encoding test runs as a CMake script and is skipped.
`mkw_save_states_tests` fails: after a save state loads, the locked cache is not restored and the stack protector
fires. On Android, guest fiber stacks are carved out of the host thread's own stack (host_context.cpp), so restoring
saved fiber stacks writes over live host frames. This is the manual quick save feature; rollback uses the snapshot
store, whose tests pass.

### Galaxy S24 Ultra: render encoding (no bottleneck once the debug layer is gone)

Measured again with the debug settings cleared and the layer file deleted (same replay, `AURORA_FRAME_WORKER_STATS=1`):
the frame worker's encode is 5.1 ms a frame on Samsung's driver and 11.1 ms on Turnip, and the replay holds 60 FPS on
both (it was 35 and 50 ms with the layer). Samsung's driver is the faster one; Turnip stays the option for the
rendering bugs it was added for.

**Correction (later the same day): these Galaxy numbers were taken with the Khronos validation layer loaded.** The
global GPU debug settings from the CSS-icon investigation (`enable_gpu_debug_layers`, `gpu_debug_app`,
`gpu_debug_layers`) were still set, so every launch ran the layer: a simpleperf profile of the frame worker spent 57% in
`libVkLayer_khronos_validation.so` and most of another 31% in libc on its behalf; the driver was 6.5%, the game 5%.
Clear them (`adb shell settings delete global enable_gpu_debug_layers`, and the same for `gpu_debug_app` and
`gpu_debug_layers`) before measuring; deleting the layer file alone makes the app abort at start (HWUI cannot create its
Vulkan instance with a requested layer missing). The measurements below stand only as with-the-layer figures.

With the layer loaded (the history): with `AURORA_FRAME_WORKER_STATS=1`, aurora's frame worker logs its stages. On the Galaxy, recording a Brawl frame's
Vulkan commands (about 9,500 draws) takes 35 ms on the stock driver and 45-50 ms on Turnip, so the game runs at
20-27 FPS whatever the game code costs; the GPU is about a third busy. The Pixel 7 plays the same replay at 60 FPS. The
Galaxy also caps its clocks (cpu7, a 3.4 GHz Cortex-X4, at 1.9-2.3 GHz, and seen at 902 MHz under this load).
SDL's uniform buffers are 1 MiB on Android (AuroraSDL3Patches.cmake; a new descriptor set every ~13 draws before):
-10% encode on Turnip, -3% on the stock driver. Declaring the app a game (`android:appCategory`) did not help.
A CPU profile of the frame worker (simpleperf, run from `adb shell` with `--app`, after `setprop
security.perf_harden 0`) is what showed the layer.

