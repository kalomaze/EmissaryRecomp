#pragma once

// Locals Mode, the CRT filter's fourth setting: the game on the CRT of a room at a local tournament, the room a still
// rendered offline (Sys/Resources/locals_*.jpg/.png, drawn by aurora's Locals pass) with a crowd playing behind it
// (Sys/Resources/locals_crowd.ogg, looped on an audio stream of its own). While it is on, the game renders 480 lines at
// 4:3 (DisplaySettings::SetLocalsOverride); the player's own resolution and shape stay saved and come back after.
namespace LocalsMode {

// Idempotent: on loads the room and starts the crowd, off drops both and gives the display settings back.
void SetEnabled(bool on);
bool Enabled();
// The crowd's volume, 0..1, under the master volume and Mute.
void SetCrowdVolume(float volume);

} // namespace LocalsMode
