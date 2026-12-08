# Mobile handoff: EmissaryRecomp on Android (done, verified) and iOS/iPadOS (next)

Written 2026-11-27 for an agent starting on a Mac with no history of this work. It says what exists, what was
verified, how the pieces fit, and what to do next. Read it whole before changing anything; `docs/android.md`
is the Android reference it builds on.

## 1. What this is

**EmissaryRecomp** is a static recompilation of Super Smash Bros. Brawl (Wii, RSBE01): the game's PowerPC code
translated to C++ ahead of time, linked with a runtime that emulates the Wii's SDK (HLE) and **aurora**, which
draws Wii GX through SDL_GPU (Vulkan, D3D12, **Metal**). There is no JIT. It plays **Project+ (P+)** from a
P+ SD card image, and online it links **Brawl Online's core** in-process: the same online code the Brawl Online
Dolphin build has (matchmaking client, accounts, rollback "gprb", chat, reports).

**Brawl Online** (brawlonline.net) is the service: a desktop launcher (Electron), a Dolphin fork, the core,
and servers (`accounts` HTTP API, `mm` matchmaking over UDP 43113, Postgres). Prod: `https://brawlonline.net`,
`mm.brawlonline.net:43113`.

Goal of this line of work: play Brawl Online's P+ online from phones and tablets, against desktop players,
at full speed. Android works (emulator-verified, on prod). Next: measure real phones; port to iPadOS.

## 2. Repositories and branches

| Repo | Upstream | This work |
|---|---|---|
| EmissaryRecomp | `kalomaze/EmissaryRecomp` | KittenBrix fork, branch `android` (on top of upstream master v0.7.5, `71a0240`) |
| brawlonline.net | `sarahkittyy/brawlonline.net` | KittenBrix fork, branch `android-platform` (off upstream main): only the Android core/mm changes |

Clone on the Mac:

```sh
git clone -b android https://github.com/KittenBrix/EmissaryRecomp.git emissary
git clone -b android-platform https://github.com/KittenBrix/brawlonline.net.git brawlonline.net
git -C emissary remote add upstream https://github.com/kalomaze/EmissaryRecomp.git
git -C brawlonline.net remote add upstream https://github.com/sarahkittyy/brawlonline.net.git
```

Never commit: the Brawl disc or anything extracted from it, SD card images (`sd.raw`), `user.json` (it holds a
play key), chat identity keys, account passwords. The user copies their own disc image to the Mac.

## 3. How a build plays online (shared by every platform)

- The runtime finds the core's **User folder** in `BRAWL_ONLINE_CORE` (Dolphin's User layout):
  `Config/Dolphin.ini` (`[Online]` settings), `Config/Logger.ini`, `Online/user.json` (`uid`, `playKey`,
  `connectCode`, `displayName`, `latestVersion`), `Logs/dolphin.log`, `Replays/`.
- What the desktop launcher does before starting a recomp online (brawlonline.net
  `launcher/src/dolphin/emissary/launch.ts`), and so every mobile front end must do too:
  - use the **online SD card** (`netplay/pponline-sd/sd.raw`: P+ plus `/Project+/pf/plugins/PPOnline.rel`), opened
    read-only (`BRAWL_SD_VOLATILE_WRITES=1`);
  - install the codes from the card's `/Project+/NETPLAY.GCT` + `/Project+/gc.txt` (offline: `RSBE01.GCT`);
  - copy the **NetplaySave** template fresh into the NAND at each online start (the player's own saves set aside);
  - widescreen on (`[video] widescreen=true` in `Config.toml`); logging settings in `Logger.ini`.
- **Account / keys.** `POST /v1/auth/login {email,password}` answers `{sessionToken, user:{..., userJson}}`;
  `userJson` is what goes to `Online/user.json` (null until the email is verified and a connect code chosen:
  `POST /v1/me/netplay {codeStart}`, `POST /v1/me/accept-rules {num}`, then `GET /v1/me/user-json`). The play
  key is derived server-side and doesn't depend on the session, so the app logs the session out again. The chat
  identity key is per install (never copied between devices).
- **Version matching.** The core sends `appVersion` (the `brawl_online.lock` `appVersion`, now **0.2.14**),
  `platform` and engine `emissary` in mm's `hello`. mm refuses an outdated build ("Close Emissary and update to
  vX"): a recomp is held to the latest EmissaryRecomp GitHub release's `manifest.json` `brawlOnline` for each
  platform whose release has a download for it. **Prod moves when upstream releases**: on 2026-11-27 v0.7.4
  (0.2.13) was refused within hours of v0.7.5 (0.2.14). Before testing online, fetch upstream, merge the newest
  release into `android`, rebuild.
- **Platform names** (core `User.h` `APP_PLATFORM`). Desktop: `win`, `mac`, `linux`, `linux-arm64`. This work
  adds `android` and teaches mm (`server/crates/mm/src/versions.rs`) to hold `android` to the newest recomp release
  with an `-Android.apk` asset (or a `latest-emissary-android.yml` feed). iOS needs the same: today an iOS build
  would report `mac` (the `#elif defined(__APPLE__)` comes first), so add a `TARGET_OS_IOS` (TargetConditionals.h)
  branch *before* it giving `ios`, and an `ios` entry in mm's `EMISSARY_FEEDS`/`EMISSARY_ASSETS`.
  Until mm has one, a platform without a feed is accepted at the current core's version, so testing works first.
- **Direct matches without the launcher.** Each game reads `<User>/Online/join-room.json`
  (`{"version":1,"id":"<uuid>","kind":"direct","connectCode":"ABCD#123","createdAt":"<UTC ISO, under 3 min old>"}`):
  it goes to the Direct character select with that code. Write one on each side naming the other's code; pick a
  character, START, both search, mm pairs them. Answers appear in `Online/game-status.json`.

## 4. Android: state (all on branch `android`)

Code:
- `wiicompiled/android/` - the app (package `net.brawlonline.emissary`, SDL's activity, `libmain.so`).
  `SetupActivity` imports the disc (.iso/.ciso/.wbfs, extracted on the device), an SD card, Brawl Online sign-in
  (email/password -> user.json), a NetplaySave folder, a "Play online" switch. `Online.java` does what launch.ts
  does at each start and writes `launch.env`, which `SDL_main` (`runtime/src/main.cpp`) reads (under ARM
  translation `Os.setenv` never reaches native code).
- Data folder: the app's external files folder, or internal storage `files/data` once that exists
  (`GameActivity.dataDir`, `host_platform.cpp AndroidAppDirectory`): `tools/android/device.ps1` fills the
  internal one with `adb exec-in run-as` on phones without root.
- `runtime/src/host_context.cpp`: on Android x86_64, fiber stacks come from the SDL thread's 512 MB stack (an
  arena), or ART aborts on JNI calls with "StackOverflowError: stack size 513MB".
- Brawl Online's core is fetched at the lock's commit into `build/brawl-online-android` and
  `tools/android/brawl-online-core-android.patch` is applied (platform `android`, logcat, an AndroidCommon.h
  stand-in, `BRAWL_ONLINE_SYS_DIR` so Dolphin's FileUtil finds `Sys/`). The same changes are on brawlonline.net
  `android-platform`; once upstream has them and the lock names that commit, the patch goes away.

Scripts (Windows, PowerShell; paths default to the original PC: `D:\WinPrograms\Android` for SDK/NDK 29/JDK 17):
- `tools/android/build.ps1 [-Abi arm64-v8a|x86_64] [-ApkAbis arm64-v8a] [-Install] [-SkipNative]`
- `tools/android/device.ps1 [-Serial id] [-Install] [-Account launcher|<user.json>]` - real device setup, no root.
- `tools/android/run.ps1 [-Serial id] [-Seconds n]` - start, screenshot, console + core logs.
- `tools/android/perf.ps1 [-Serial id] [-Seconds n] [-Name x] [-NoRestart]` - speed summary (fps windows, game ms,
  thermal), from the runtime's fps log (`setprop debug.nsmbw.logfps 1`).
- `tools/android/online.ps1 [-Account]` - emulator/rooted only (adb root to hand files over).

Verified (2026-11-27), x86_64 emulator on the original PC, against **prod**:
- boots to Brawl Online's ONLINE menu, logs in, mm `hello` accepted (`Rooms: online`, appVersion 0.2.14,
  platform android).
- **Cross-play Direct match**: desktop Brawl Online Dolphin 0.2.14 vs the Android build, two prod accounts.
  Paired, connected P2P, stage select together, one game to game set: same end frame (1853), **0 desyncs**, same
  result both sides, both "Ranked: game reported", match in `/v1/me/matches`. (Ran ~40% of real time: rollback
  holds both to the emulator's speed.) The emulator needed network overrides (its NAT): `adb emu redir add
  udp:2636:2636`, Android `Dolphin.ini [Online]` `ForceNetplayPort=True NetplayPort=2636 ForceLanIP=True
  LanIP=127.0.0.1/32`, desktop `-C Dolphin.Online.ForceNetplayPort=True ... LanIP=10.0.2.2/32`. Real devices on
  the PC's Wi-Fi need none of it.

**Real phone (2026-11-27): Pixel 7** (Tensor G2, Mali-G710, Android 17 / API 37), arm64 APK, set up with
`device.ps1` (disc 3.5 min over USB), on the PC's Wi-Fi, against prod:
- Menus: locked 60 fps (42 of 43 two-second windows at 59.8-60), no thermal change.
- Direct vs the desktop Dolphin over the LAN (no network overrides: mm gave each the other's LAN address; connected
  in 8 ms), 50 s to game set with inputs changing on both sides: 2956 frames at 58.9/s, **0 desyncs**, game reported.
  Pixel side: 117 rollbacks (4.0%, avg depth 1.5), rollback cost avg 24 ms (max 195 ms), 2 s windows mostly 59.8-60
  with dips to 49-56 around rollbacks. So a frame plus a rollback doesn't fit in 16.7 ms on this phone: playable, but
  rollbacks show as hitches. Making a rollback cheaper (or fewer, with a frame more input delay) is the speed work.
- Found and fixed: Mali GPUs lack Vulkan `shaderClipDistance`, which SDL_GPU requires by default, so the game quit
  at start ("SDL_HINT_GPU_DRIVER vulkan unsupported!"). aurora `lib/gpu/gpu.cpp` now creates the device with
  `SDL_PROP_GPU_DEVICE_CREATE_FEATURE_CLIP_DISTANCE_BOOLEAN` false on Android (its shaders never use clip distances).
  The iPad uses Metal, so this doesn't apply there.
- The phone must be unlocked with the screen on (the game gets no surface otherwise): `adb shell svc power stayon usb`.

**Options menu on Android (2026-11-27, built, partly verified).** The runtime's options menu (an ImGui overlay drawn like
the game's menus: Graphics, Audio, Controls with per-port bindings, vibration, the controller mapping wizard) works on
a phone: Escape opened it on the Pixel 7 and a tap opened the CONTROLS tab (touch reaches ImGui as SDL's
touch-to-mouse). A controller opens it with Home, Back+Start, or START held 1 s outside a fight (settings_menu.inc
PollMenuButton; untested on a phone: no controller was paired). A phone has no Escape/F10, so the system **Back**
(button or gesture) now does what Escape does (settings_overlay.cpp HandleEvents, menu_kit.h ReadNav AppBack,
the wizard's cancel). On Android 13+ Back is a predictive-back callback, not a key: GameActivity registers an
OnBackInvokedCallback that sends SDL KEYCODE_BACK, and the manifest opts in (`android:enableOnBackInvokedCallback`);
`SDL_ANDROID_TRAP_BACK_BUTTON=1` keeps SDL from finishing the activity. On the Pixel 7 the callback was seen firing
("system Back: sent to the game as AC_BACK"); the native half was rebuilt after a compile error, and the device was
unplugged before that build was tried. On Android the footer shows TAP/BACK, and Graphics hides the Display row.

**Galaxy S24 Ultra** (SM-S928U, Snapdragon 8 Gen 3 / SM8650, Adreno 750, Android 16), 2026-11-27:
- Menus: a steady 60 fps (44 of 44 two-second windows at 59.9), no thermal change.
- Direct vs the desktop Dolphin over the LAN: 27 s to game set at 59.7 frames/s, 0 desyncs, frame pacing sd 3.3 ms
  (Pixel 7: 5.4); this side never rolled back in that game, so its rollback cost is still unmeasured.
- Back opens and closes the options menu (verified here). A KEYCODE_BACK sent from the back callback never reached
  the menu (cause not found); the callback sends Escape, which works.
- Vulkan 1.1 instance on Android (aurora gpu.cpp): aurora's shaders are SPIR-V 1.3, which a Vulkan 1.0 instance (SDL's
  default) doesn't allow; the Khronos validation layer (VUID-VkShaderModuleCreateInfo-pCode-08737) is clean since.
- FPS counter on by default on Android (`[video] show_fps`; the options menu still turns it off).
- **Character select icons on Adreno: FIXED on the stock driver (2026-11-28).** Cause: Qualcomm's compiler (driver
  512.762) miscompiles the vertex shader's integer `n / 3u` that turns a per-vertex matrix index (GX PNMTXIDX, a byte
  offset in 3-row units) into an array index, so the icon quads (drawn with per-vertex matrices) got no position. The raw
  byte was right (3), a constant `postex_mtx[1]` drew them, `(n * 43691u) >> 17u` (exact for n < 98304) draws them:
  gx/shader.cpp now emits that for PNMTXIDX and TEXnMTXIDX on every platform. Found with `AURORA_SHADER_OVERRIDE=<dir>`
  (a `<config hash>.vs.body` / `.fs.body` there replaces that shader's body; `AURORA_SHADER_DUMP` writes the bodies),
  which turns each experiment into an edit and a relaunch. Earlier conclusions that the texture reads were at fault were
  wrong: the quads never reached the screen. Turnip stays as an option (below).
- Before the fix: **Character select icons on Adreno: Qualcomm's driver bug; Turnip draws them (2026-11-28).** Further diagnostics
  showed the textures correct on the GPU (readback after upload and seconds later), bound by the icon draws, and the
  geometry fine, but every texture-derived value in the icon shader (hash e1f92c2e17d63ddf) comes out 0, even with another
  draw's known-good texture swapped in. On Mesa Turnip (v26.0.0 R8) the icons draw. Fix shipped as an option:
  Settings > Graphics > **GPU driver: SYSTEM / TURNIP (MESA)** (`[video] gpu_driver`), shown on Adreno GPUs only. The APK
  bundles Turnip and libadrenotools' hook libraries in `assets/runtime/gpu_drivers/turnip/` (build.ps1 downloads a pinned,
  hash-checked build); runtime main.cpp sets `AURORA_VULKAN_DRIVER` to it, and aurora (`gpu::load_custom_vulkan_driver`)
  opens it with libadrenotools before the window, handing the loader to SDL (AuroraSDL3Patches.cmake). If loading fails it
  falls back to the system driver. Still open: a workaround on the stock driver (bisect the icon shader; suspect the TEV's
  float-to-0..255 conversion of texture results), Turnip performance over a full match.
  The AURORA_* switches this investigation added (READBACK_TEX, ICON_STATE, ICON_SWAP, LOG_TEX_SLOTS, PALETTE_MAGENTA,
  WRAP, SHADER_OVERRIDE, GLSL_EXTRA, UPLOAD_WAIT, the texsize/fetchuv/lod0 flags, ...) were taken out once the fix landed;
  they are in the branch's history (before the PR's cleanup commit) if a driver needs them again.
- Earlier: **Open bug: the character select's icons don't draw on Adreno**. Narrowed on 2026-11-27 with the validation layer
  (clean, synchronization validation too), aurora's debug switches and new diagnostics: the icons are 43 static
  palette textures (64x64 GX C8, CPU-converted to RGBA8 in gx.cpp, 80-99% opaque on the CPU: `AURORA_LOG_PALETTE_TEX=1`);
  their quads draw with the right UVs (`notex`, `uvvis`), but sampling them returns alpha 0 (shown with
  `AURORA_GLSL_EXTRA=#undef SAMPLE_BIAS\n#define SAMPLE_BIAS(t, uv, b) vec4(texture(t, (uv)).aaa, 1.0)`), also when
  they are re-made every frame (`SPM_TEX_NOCACHE=1`), with the GPU idle after each upload (`AURORA_UPLOAD_WAIT=1`), without
  the LOD bias, without merging or compiled draws, at 3x resolution. The two EFB copies on that screen are the
  full-screen frame (`NSMBW_LOG_COPIES=<frame>`), not the icons. So: what the draw binds is not what was uploaded, or
  the upload into these textures yields nothing on Adreno. Next: an Android GPU Inspector frame capture of the
  character select (which image the icon draws bind, and its contents), or a readback of one palette texture after
  its upload. The ordinary static textures (same `write_texture` path) draw fine.
  The validation layer on a device: push Khronos's android-binaries libVkLayer_khronos_validation.so, `run-as ... cp`
  it into the app's data dir, `settings put global enable_gpu_debug_layers 1`, `gpu_debug_app <package>`,
  `gpu_debug_layers VK_LAYER_KHRONOS_validation`; messages are in logcat (tag VALIDATION).
- Earlier notes on the bug: the character select's icons don't draw on Adreno (the grid's slots are empty; the big portrait of
  the hovered fighter draws; the Pixel 7's Mali draws them all). Not data: the SD reads of menu2/sc_selcharacter*.pac
  succeed. Not BC textures (aurora decodes GX CMPR to RGBA; BC is only for HD packs), not safe vertex fetch
  (`nosafefetch`), not the FIFO path (`fifo`); `immediate` crashes on Adreno. Next: find the icons' GX texture
  format and TEV setup (harness on the desktop build: the CSS draws), dump the shaders (`AURORA_GFX_FLAGS=dumpshaders`)
  and capture a frame with Android GPU Inspector on the Galaxy. iPads (Metal) won't share it, but check there too.
- Developer variables on a device: `files/data/debug.env` (NAME=value lines) is added to launch.env at each start
  (Online.java), e.g. `AURORA_GFX_FLAGS=...`; device.ps1-style: push to /data/local/tmp, `run-as ... cp`.

Not yet: the S24 Ultra's numbers; on-device creation of the online card (the app
takes the launcher's card); touch controls (controller/keyboard only); an APK in upstream releases (CI).

## 5. Next steps

### A. Real Android devices (from the Windows PC, where the Android toolchain is)

Devices: Galaxy S24 Ultra (Snapdragon 8 Gen 3, Adreno 750), Pixel 7 (done, section 4). Before testing: verify the
Back-opens-the-menu build (section 4) on a device, and pair a Bluetooth controller to test the Controls tab and the
mapping wizard.
1. Developer options -> USB debugging; plug in; accept the prompt. Same Wi-Fi as the PC.
2. `tools\android\device.ps1 -Install -Account <user.json>` (one device at a time, or `-Serial`). The second prod
   test account is the user's; get its user.json from them, or sign in on the setup screen.
3. Offline speed: `tools\android\perf.ps1 -Name s24-menus -Seconds 90`, then a local match (`-NoRestart` once
   in it). Target: 60 fps windows, game thread well under 16.7 ms, no thermal throttling over 10 minutes.
4. Online: Direct vs the desktop (section 3's join-room.json, or by hand), `perf.ps1 -NoRestart` during it; the
   core log's `gprb: session ended ... rollbacks, desyncs` and `recomp display:` lines. Then phone vs phone.
5. Pixel 7 is the lower bound measured so far (section 4).

### B. iPadOS / iOS port (on the Mac)

The iPad mini (2026) is Apple silicon with Metal. The desktop macOS build already works (Apple silicon,
`tools/release-macos.sh`, `build.cmake`, aurora on Metal), so iOS starts from it. No JIT is needed (static
recompilation), which is what makes iOS feasible at all.

Start:
0. Tools: Xcode (with iOS SDK), CMake 3.25+, Ninja, Python 3.12+. An Apple developer account: a free one signs
   for 7 days on the user's own device; the paid one ($99/yr) for TestFlight.
1. Build the **macOS** program first, exactly as a release does, to prove the toolchain and the disc:
   `tools/release-macos.sh <repo> <extracted disc DATA> <out> <jobs> <tag> <commit>` (or `cmake -DGAME=<DATA>
   -DBUILD_DIR=build -DJOBS=8 -DBRAWL_ONLINE=lock -P build.cmake`). Extract the disc with `tools/disc-extract` /
   `extract.cmake` (see README). Run it, play offline, then online (it needs `BRAWL_ONLINE_CORE` set up as in
   section 3; the Brawl Online launcher for macOS does that on a desktop).
2. Read how Android was added and mirror it for iOS: `tools/android/build.ps1` (configure of
   `wiicompiled/runtime` with the NDK toolchain, `ANDROID_*`, `AURORA_SDL3_PROVIDER=vendor`,
   `BRAWL_ONLINE_ROOT`, `BRAWL_ONLINE_APP_VERSION`), `#if defined(__ANDROID__)` blocks in `runtime/src`
   (`main.cpp` SDL_main, `host_platform.cpp` paths, `host_context.cpp` fibers), and the app shell.
3. iOS build: CMake with `-DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_ARCHITECTURES=arm64
   -DCMAKE_OSX_DEPLOYMENT_TARGET=17.0` (Xcode generator, or Ninja + manual bundle), SDL3 built for iOS (vendor),
   aurora's Metal backend. The product is an `.app` with `SDL_main` (SDL provides UIKit's app delegate).
4. Platform code (`#if TARGET_OS_IOS`): data folder = the app's Documents (expose to the Files app with
   `UIFileSharingEnabled` + `LSSupportsOpeningDocumentsInPlace`, so the disc, the online card and NetplaySave can be
   copied in from a Mac or the Files app); `Sys/` from the bundle; no `fork`/`exec`; the launcher steps of section 3
   done in-process at start (read the card with the runtime's FAT32 reader, as `Online.java` does with
   `Fat32Image.java`).
5. Memory: the game maps guest RAM (MEM1/MEM2) and Android uses `memfd_create`; iOS has no memfd and limits
   address space and memory per app. Check the runtime's guest-memory setup on Apple (macOS path) and plan for the
   `com.apple.developer.kernel.increased-memory-limit` and `...extended-virtual-addressing` entitlements (the paid
   account). The fiber stacks (libco or ucontext on Apple) must be valid; the x86_64-Android stack-arena issue is
   ART-specific.
6. Brawl Online: core `User.h` `APP_PLATFORM "ios"` (on brawlonline.net `android-platform` next to `android`),
   build the core for iOS (its `core/standalone` CMake; the Android patch shows the kinds of changes), mm feed entry
   for `ios`. Sign-in: the same accounts API as Android's SetupActivity (`POST /v1/auth/login`).
7. Controllers: iPadOS supports MFi/Xbox/PlayStation pads through SDL's GameController; that's the first input.
   The options menu (Controls tab: bindings, mapping wizard) opens from a controller with Home (iPadOS may keep the
   Home/guide button for itself: then Back+Start, or START held 1 s) and works by touch (ImGui gets SDL's
   touch-to-mouse; verified on Android). iPadOS has no Back button: give touch-only players a way to open the menu,
   e.g. a two- or three-finger tap or a small corner button, routed to the same code as Escape/AC_BACK in
   settings_overlay.cpp HandleEvents. On Android the footer hints are `#if defined(__ANDROID__)` (settings_menu.inc
   FooterDraw) and the Display row is hidden: do the same for iOS. Touch controls for playing are a later project.
8. Measure as on Android: the runtime's `NSMBW_LOG_FPS=1` (set it in the scheme's environment) gives the
   `fps ...: game ... ms` line every 2 s.

## 6. Gotchas learned

- Gradle must run with stdin from NUL on Windows (it stops when it can't tell whether stdin is a console).
- Changing `wiicompiled/runtime/src` rebuilds a lot (allow 15+ minutes a ABI); `-SkipNative` for Java-only work.
- `build.ps1` stages only the built ABI's `jniLibs`: rebuild both ABIs or an APK ships a stale one.
- Files adb pushes to the app's external folder belong to the shell; on the emulator `online.ps1` fixes owner and
  SELinux label as root, on phones `device.ps1` uses internal storage instead.
- `run-as` can't reach external storage (SELinux), only the app's internal storage.
- Under ARM translation (arm64 APK on an x86_64 emulator) `Os.setenv` doesn't reach native code: `launch.env`.
- Two copies of one account online kick each other ("Signed in from another game."); Direct refuses your own code.
  A cross-play test needs two accounts.
- mm sees two devices behind one public IP and hands them each other's LAN address (Slippi's rule). A desktop whose
  launcher has "Network for online games" set to a virtual adapter (`[Online] ForceLanIP = True`, `LanIP =
  172.x.x.x/20`) advertises that address and can't be reached from a phone on the same Wi-Fi: turn it off.
- Mali GPUs (most Pixels, Exynos/MediaTek phones) lack Vulkan shaderClipDistance; SDL_GPU must be told it isn't
  needed (aurora gpu.cpp, Android only).
- `build.ps1` failing at the native step still leaves the previous `libmain.so` staged: check the build's exit code
  (or that a new string is in the library) before installing; a `-SkipNative` APK after a failed native build ships
  the old library.
- `adb exec-in run-as ... cat > file` with a large stdin (a 2 GB card, a tar of the disc) stalls over USB on real
  phones: device.ps1 pushes to /data/local/tmp and copies with `run-as cp`.
- The native build compiles a copy of the sources in `build/source` (synced by the translate step).
- `runtime/src/main.cpp`'s Android SDL_main has no SDL headers: set SDL hints there with `setenv` (SDL reads a hint
  from the environment variable of the same name).
