#pragma once
// Brawl Online's core in-process (brawlonline.net core/, docs/design/brawl-online-core.md §10).
//
// Two halves meet here, in plain types only: the core side (brawl_online_core_side.cpp, built with
// the core's headers and Dolphin's Common) and the runtime side (brawl_online_core.cpp, built with
// the runtime's). The core's headers and the runtime's cannot share a file (both have a `Memory`).

#include <cstddef>
#include <cstdint>

namespace BrawlOnlineBridge {

// ---- The runtime, for the core (runtime side) --------------------------------------------------
// Guest RAM: a host pointer for [addr, addr + size), or nullptr unless it is all RAM.
uint8_t* GuestPointer(uint32_t addr, uint32_t size);
uint8_t* Mem1();
uint32_t Mem1Size();
uint8_t* Mem2();
uint32_t Mem2Size();
// A host write into guest RAM (the snapshots' write tracking must see it).
void MarkDirty(uint32_t addr, uint32_t size);

// The CPU at the hook being run (the main loop's).
uint32_t Gpr(int index);
void SetGpr(int index, uint32_t value);
void SetLr(uint32_t value);
// Keeps or puts back every register under `key` (the session's saved registers around its calls).
void SaveRegs(const void* key);
void RestoreRegs(const void* key);

// The deterministic clock (the guest's time base, 60.75 MHz) and its pacing.
uint64_t TimeBase();
void SetResimulating(bool active);
void ResetPacing();
// Time sync and frame pacing (det_clock.h; the core's Engine time calls, as Dolphin's CoreTiming throttle does them).
// Times are std::chrono::steady_clock nanoseconds since its epoch (one clock in the process).
void SetSpeed(double factor);
void AdvancePacing(int64_t ns);
void BeginBurst();
void SetLoadWait(bool waiting);
bool ScheduledHostTime(int64_t* steady_ns);
void SleepUntilNs(int64_t steady_ns);  // the pacing's precise sleep (DetClock::SleepUntilPrecise)
int64_t TakeMaxBehindNs();
// The match's frame pacing on or off; `lead`: a pacing wait may end early by CorePacedSleepLeadNs().
void SetPresentPacing(bool on, bool lead);
// The pacing's counters since SetPresentPacing(true), one line (logged at the match's end).
void PacingReport(char* out, size_t size);
// The boot's fast-forward (DetClock::SetBootFastForward).
void SetBootFastForward(bool on, uint64_t until_ticks);
// The audio clock's waits for rollback re-runs and the fast playbacks' mute (the core's Engine::SetRollbackAudioWaits,
// AddRollbackAudioPause, SetPlaybackMuted; hle_stubs.h Audio_HLE_SetRollbackWaits). SetLoadWait holds the audio too.
void SetAudioWaits(bool wait);
void AddAudioPause(int64_t ticks);
// Muted or not; unmuting returns the seconds of output dropped while it was muted.
double SetAudioMuted(bool muted);
// The audio's counters since SetPresentPacing(true), one line (logged with PacingReport's).
void AudioReport(char* out, size_t size);
// The display cadence since SetPresentPacing(true), one line (logged with PacingReport's).
void DisplayReport(char* out, size_t size);

// Snapshots of guest RAM in the runtime's delta store (SnapshotStore + WriteWatch), driven by the
// core's ring: the ranges (sorted by physical address, not overlapping), then saves and restores
// by key (each save's key above the newest kept; a restore drops the newer ones).
void SnapshotRegions(const uint32_t* addrs, const uint32_t* sizes, size_t count);
void SnapshotSave(int key);
void SnapshotRestore(int key);

struct Pad {
    bool connected;
    uint16_t button;
    int8_t stickX, stickY, substickX, substickY;
    uint8_t triggerL, triggerR;
};
Pad LocalPad(int chan);

void ScreenMessage(const char* text, uint32_t ms, uint32_t argb);
void StopGame();
// The width over height the game's picture is shown at (DisplaySettings::PictureAspect; 0 = not known yet).
float DrawAspect();
// The current scene's name (SaveStates::SceneName; "" for none) into `out`.
bool SceneName(char* out, size_t size);
// The SD card image the game plays from (SdCard::PlainImagePath; "" for none), into `out` (NUL-terminated): the
// core reads P+'s Special Versus box from it (Online/SpecialAssets.h). False when there is none or it is too long.
bool SdCardImage(char* out, size_t size);
// SdCard::OverlayStamp of the card at `card`, into `out` ("" without skins).
void SdCardStamp(const char* card, char* out, size_t size);
// The folder of the Brawl save the game plays with (the NAND's title/00010000/52534245/data), into `out`: a game
// switch's snapshot holds the save the game read at its boot, so one made before the save changed is not used.
bool BrawlSaveDir(char* out, size_t size);
// The game's thread stands still at the loop top (a replay paused or buffering: the core's
// Engine::WhileStandingStill, about 30 times a second): the window's events, the controllers read
// for LeaveButtonsHeld, and the last frame presented again with the UI drawn over it.
void StandStill();
// START or B held on a local controller (a Wii Remote's B or +) as last read (FrameInput::SampleLocal: every
// retrace, and while the game stands still; within the last 250 ms, else false): any thread.
bool LeaveButtonsHeld();
// For the core's loop watch (Engine::StallReport), from its network thread while the game's thread
// has not run a session frame for a second or more: the guest clock and which guest context runs.
void StallReport(char* out, size_t size);
// Engine::ProfileDelayFrames: the frames added to the delay an automatic profile picks. One while the early present
// (gx_copy.cpp) and loop-top pacing (det_clock.h) are on: together they show a frame's picture a frame sooner than
// Dolphin does, so a frame more of delay feels as Dolphin's delay does, with fewer rollbacks.
int ProfileDelayFrames();
// Engine::SetFrameEndPresent (the core, when a game starts and ends): DetClock::SetFrameEndPresent.
void SetFrameEndPresent(bool on);

// The game switch (game_switch.h; Brawl Online's docs/design/game-switch.md), for the harness: a snapshot of the machine
// at the main loop's top written to `path`; one read into memory for a later load; and a load: the build whose SD card
// image is `card` and boot file `boot` (each empty: the snapshot's own) into the running game. Each carried out at the
// next loop top (or at once while held there); false with `error` set when it could not be done (a load that fails
// leaves the game as it was). `wait_passes` (0: ~3 s of them): how many loop-top passes a load waits for the game's
// threads to be where the snapshot's are (the core's switch asks for more: the game is leaving its training room).
// Whether this build can make and load game-switch snapshots (ProgramIdentity is available on this platform).
bool SwitchSupported();
bool SwitchSave(const char* path, char* error, size_t size);
bool SwitchPrepare(const char* path, char* error, size_t size);
// Drops what SwitchPrepare read of `path`.
void SwitchForget(const char* path);
struct SwitchTimings {
    double read_ms, wait_ms, check_ms, load_ms, total_ms;  // reading the file (0 prepared), reaching the loop top, the
                                                            // threads' check, the load, all of it
};
bool SwitchLoad(const char* card, const char* path, const char* boot, SwitchTimings* timings, char* error, size_t size,
                int wait_passes = 0);
// The harness's hold: the game waits at its loop top (its window still answered); passes run while held, then held
// again. False: not reached within the time.
bool HoldAtLoopTop(bool hold, int timeout_ms);
bool AdvanceHeld(uint64_t passes, int timeout_ms);
bool HeldAtLoopTop();

// ---- The core, for the runtime (core side) -----------------------------------------------------
// A game switch loaded another build (game_switch.h), on the game's thread before the pass runs: what the core keeps of
// the running build is forgotten as at a boot (its key, the plugin's block, the card's Special Versus assets), the
// online connection kept.
void CoreGameSwitched(const char* card, const char* boot);

// What the loop does after the core's loop-top hook.
enum class Action : int { Normal, Continue, Skip, Call };

// Start-up and shutdown: the user folder (Dolphin's layout: Config/Dolphin.ini, Online/...) and a
// replay comm file (Dolphin's --replay-comm, empty for none).
void CoreStart(const char* user_dir, const char* replay_comm);
void CoreShutdown();

// The main loop's hooks (Dolphin's HLE_Misc Brawlback hooks, same addresses).
Action CoreLoopTop(uint32_t* call_target);   // 0x800171B4; Call: run call_target, then again
bool CoreFrameEnd();                         // 0x80017504; true: done, on at 0x80017508
void CoreLoopEnd();                          // 0x80017508
bool CoreDrivesLoop();                       // the pacing pcs 0x800172D0 and 0x8001730C
bool CorePlayback();                         // a replay or a spectated game is armed or plays
bool CoreInSession();                        // a match's network session (connecting .. its set's end) or a playback
// The local controller in-game port `chan`'s motor command goes to (-1: none) and the route's generation (it
// changed: stop every motor). Online only the player's own port rumbles, on their controller (Gprb::MotorPadOf).
int CoreMotorPad(int chan, uint32_t* generation);
void CoreStageCreate();                      // __ct__7stMelee 0x809435F0
void CoreStageFile();                        // the stage file's load (0x80949BC0 / 0x80949C20)
void CorePadRead();                          // after the pad thread's read of the controllers
// The four ports' reads the game gets for the frame a retrace starts (FrameInput::Latch): the core takes them as
// Dolphin's SI reads (Gprb::EngineHostPadRead: their instant on the schedule, the host decode; in a rollback's
// re-run the reads latched before it, which replace `pads`). The game's thread.
void CoreHostPadsRead(Pad* pads);
// Input suggestions (the core's Gprb::Suggest): the GameCube port whose controller to look at now between the
// game's reads, or -1 (none would be used); a look at it, `pad`, made from `start_ns` to `end_ns` (steady clock).
int CoreSuggestChannel();
int64_t CoreSuggestPeriodNs();
void CoreSuggestSample(int chan, const Pad& pad, int64_t start_ns, int64_t end_ns);
// The input sampler thread's (brawl_online_core.cpp): the port to look at now, or -1 (no match runs with a GameCube
// port of this player's; needs no other player to take suggestions), and its look. The core keeps these as the
// controller's past as well: a read of the game's that comes behind schedule takes the state of its due instant
// from them (Gprb::Suggest::ThreadSample). False from CoreSuggestThread: a core without it (the game thread's looks
// go on as before).
bool CoreSuggestThread();
int CoreSuggestThreadChannel();
void CoreSuggestThreadSample(int chan, const Pad& pad, int64_t start_ns, int64_t end_ns);
void CorePadThreadUpdated();                 // the pad thread's loop, after P+'s code (0x8002BA84)
// A presented frame (its copy from `copy_ns` to `done_ns`, steady clock): the input trace's P line for the picture the
// core tagged at the pass's loop top (PPR_GPRB_INPUT_TRACE; Dolphin's PresentStats writes it there). own_picture: the
// picture is the pass's own frame (the runtime's early present at the frame end), not the one the core tagged (the
// frame before, which the pass's display copy copies).
void CoreTracePresent(int64_t copy_ns, int64_t done_ns, bool own_picture);

// Brawl Online's test harness (BRAWL_ONLINE_HARNESS_PORT, brawl_online_harness.cpp): every poll of the
// local controllers, its pads (pad_set, pad_script) replace them.
void CoreHarnessStart();
// Winsock references for the whole run (a WSACleanup too many elsewhere closes every socket).
void CoreHoldWinsock();
void CoreWatchExit();
void CoreWatchCrashes();
// The game's window "Not responding" for 8 s: the stuck thread's stack to the logs and a minidump (Windows).
void CoreWatchHangs();
// BRAWL_ONLINE_PROFILE: sample the calling thread (the game loop's).
void CoreProfileStart();
// The calling thread is the game loop's; its native stack from any thread (for the loop watch).
void CoreNoteGameThread();
void CoreGameThreadStack(char* out, size_t size);
// The guest CPU of this thread (pc, lr, ctr, GPRs) to stderr: for crash reports.
void DumpGuestCpu();
bool CoreHarnessActive();
void CoreHarnessPads(Pad* pads);
// The harness's pads now without counting a poll (a look between the game's reads).
void CoreHarnessPeekPads(Pad* pads);

// The paced wait's lead (the core's PacedSleepLead): how long the coming rollback's re-run will take, 0 for none.
int64_t CorePacedSleepLeadNs();

// The sound hooks (the core's Gprb::Session::OnSoundAlloc / OnSoundAttached / OnSoundStop, Dolphin's HLE_Misc).
enum class SoundAlloc : int { Proceed, NoChannel, Reattach };
SoundAlloc CoreSoundAlloc(uint32_t sound_id, uint32_t handle, uint32_t* sound);
void CoreSoundAttached(uint32_t handle, uint32_t sound, uint32_t sound_id);
bool CoreSoundStop(uint32_t sound);

// Brawl Online's in-game UI (brawl_online_ui.cpp, core/ui), in the runtime's ImGui frame: each
// presented frame, `top` the height the runtime's bar covers, `top_right_bottom` the bottom edge of
// its FPS box (or of the bar); whether the UI has the keyboard.
void CoreUiDraw(float top, float top_right_bottom);
bool CoreUiBlocksInput();
// A key pressed (an SDL_Scancode) while a replay or a watched game plays: Dolphin's replay hotkeys. True: it was one.
bool CoreUiPlaybackKey(int scancode);
// At the core's start (CoreStart, core side): the UI's hooks, before the first message.
void CoreUiStart();

// Dolphin's controls (core side, brawl_online_dolphin_controls.cpp): the controllers as set up in
// Dolphin's Controllers settings (the user folder's Config/GCPadNew.ini and Dolphin.ini's SIDevice0-3),
// read with Dolphin's own input code (brawlonline.net core/standalone, BrawlOnline/DolphinPads.h).
// Load once the window exists (`window`: its HWND, for DInput's keyboard); active when GCPadNew.ini is there.
bool DolphinControlsLoad(const char* user_dir, void* window);
bool DolphinControlsActive();
// Dolphin's SIDevice for GameCube port `port` (6 standard controller, 12 GameCube adapter, 0 none).
int DolphinControlsSiDevice(int port);
// The four ports as Dolphin would read them now (only SIDevice 6 ports are filled), and each port's
// SIDevice. Reloads what Dolphin's window saved (checked once a second). The game's thread.
void DolphinControlsRead(bool window_has_focus, Pad* pads, int* si_devices);
// The same as a look between the game's reads (input suggestions): the devices read now, on Dolphin's input channel
// for suggestions (a mouse's motion stays the game's reads'), nothing loaded again.
void DolphinControlsPeek(bool window_has_focus, Pad* pads, int* si_devices);
// The port's Rumble/Motor (Dolphin's GCPad::SetOutput), 0 or 1.
void DolphinControlsRumble(int port, double strength);
// The chat box has the keyboard: Dolphin's keyboard and mouse inputs read 0 meanwhile (Dolphin's own
// ciface::Core::SetKeyboardMouseBlocked, which OnlineChatUI's hook sets in Dolphin), controllers play on.
void DolphinControlsBlockKeyboardMouse(bool blocked);
// The runtime's B0XX keys play a port: Dolphin's keyboard and mouse inputs read 0 too, whatever the chat box does.
void DolphinControlsRestKeyboardMouse(bool rest);
// The port is a standard controller whose device is the keyboard and mouse.
bool DolphinControlsKeyboardPort(int port);
// Dolphin's controls name this keyboard key (Dolphin's name, "ESCAPE") in a binding: it plays the game.
bool DolphinControlsUseKey(const char* key);
// The port's device line ("SDL/0/Nintendo Switch Pro Controller"), empty when Dolphin's controls are off.
void DolphinControlsDevice(int port, char* out, size_t size);
// Dolphin's Controllers window over the game (BRAWL_ONLINE_DOLPHIN: the netplay Dolphin's exe, as the
// launcher's own "configure controllers" starts it): known, open now, open it (false if it could not).
bool DolphinControllersAvailable();
bool DolphinControllersShowing();
bool DolphinControllersOpen();

}  // namespace BrawlOnlineBridge
