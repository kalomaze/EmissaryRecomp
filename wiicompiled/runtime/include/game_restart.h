#pragma once

// Starts the game again in a fresh process (the options menu's "Restart the game", after a change that needs it).
namespace GameRestart {

// Writes the SD card back into UserData/SD, then replaces this process with a new one. Does not return.
[[noreturn]] void Restart();

} // namespace GameRestart
