// The Android app's on-screen GameCube controller (touch_pad.h).
#include "touch_pad.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>

#include "runtime_config.h"

#if defined(__ANDROID__)
#include <jni.h>
#endif

namespace {

// Each part is one word, so a read never sees half of a stick: the buttons (16 bits), the four stick bytes in
// g_sticks, the triggers in g_triggers. Written by the app's UI thread, read by the game's.
std::atomic<bool> g_enabled{false};
std::atomic<uint32_t> g_buttons{0};
std::atomic<uint32_t> g_sticks{0};    // stickX, stickY, substickX, substickY as s8, low byte first
std::atomic<uint32_t> g_triggers{0};  // left, right
// The settings' control device is "touch" (RuntimeConfigFile::TouchControlsSelected): read once, then the menu sets it.
std::atomic<bool> g_selected{true};
std::once_flag g_selectedRead;

bool Selected() {
    std::call_once(g_selectedRead, [] { g_selected.store(RuntimeConfigFile::TouchControlsSelected(), std::memory_order_release); });
    return g_selected.load(std::memory_order_acquire);
}

int8_t Byte(uint32_t word, int index) {
    return static_cast<int8_t>((word >> (index * 8)) & 0xFF);
}

uint32_t PackS8(int a, int b, int c, int d) {
    const auto clamp = [](int v) { return static_cast<uint32_t>(static_cast<uint8_t>(std::clamp(v, -127, 127))); };
    return clamp(a) | (clamp(b) << 8) | (clamp(c) << 16) | (clamp(d) << 24);
}

}  // namespace

namespace TouchPad {

bool IsSelected() { return Selected(); }

void SetSelected(bool touch) {
    Selected();  // the file's value first, so it never overwrites this one
    g_selected.store(touch, std::memory_order_release);
    RuntimeConfigFile::SetTouchControlsSelected(touch);
}

void Apply(PADStatus* statuses) {
    if (!g_enabled.load(std::memory_order_acquire) || !Selected()) return;
    PADStatus& port = statuses[0];
    const uint16_t buttons = static_cast<uint16_t>(g_buttons.load(std::memory_order_acquire));
    const uint32_t sticks = g_sticks.load(std::memory_order_acquire);
    const uint32_t triggers = g_triggers.load(std::memory_order_acquire);
    if (port.err != PAD_ERR_NONE) {
        // No controller on port 1: the touch controller is it.
        port = {};
        port.err = PAD_ERR_NONE;
    }
    port.button |= buttons;
    // A stick the player touches wins over the controller's; one at rest leaves the controller's as it is.
    if (Byte(sticks, 0) != 0 || Byte(sticks, 1) != 0) {
        port.stickX = Byte(sticks, 0);
        port.stickY = Byte(sticks, 1);
    }
    if (Byte(sticks, 2) != 0 || Byte(sticks, 3) != 0) {
        port.substickX = Byte(sticks, 2);
        port.substickY = Byte(sticks, 3);
    }
    port.triggerLeft = std::max<uint8_t>(port.triggerLeft, static_cast<uint8_t>(triggers & 0xFF));
    port.triggerRight = std::max<uint8_t>(port.triggerRight, static_cast<uint8_t>((triggers >> 8) & 0xFF));
}

}  // namespace TouchPad

#if defined(__ANDROID__)
extern "C" {

JNIEXPORT void JNICALL Java_net_brawlonline_emissary_TouchControls_nativeSetEnabled(JNIEnv*, jclass, jboolean enabled) {
    if (!enabled) {
        g_buttons.store(0, std::memory_order_release);
        g_sticks.store(0, std::memory_order_release);
        g_triggers.store(0, std::memory_order_release);
    }
    g_enabled.store(enabled != JNI_FALSE, std::memory_order_release);
}

// The app asks a few times a second, so the menu's choice shows and hides the controls at once.
JNIEXPORT jboolean JNICALL Java_net_brawlonline_emissary_TouchControls_nativeSelected(JNIEnv*, jclass) {
    return Selected() ? JNI_TRUE : JNI_FALSE;
}

// buttons: PAD_BUTTON_* / PAD_TRIGGER_* bits. Sticks: -127..127, up and right positive (the GameCube's). Triggers:
// 0..255.
JNIEXPORT void JNICALL Java_net_brawlonline_emissary_TouchControls_nativeSetPad(JNIEnv*, jclass, jint buttons,
                                                                                 jint stickX, jint stickY,
                                                                                 jint substickX, jint substickY,
                                                                                 jint triggerLeft, jint triggerRight) {
    g_sticks.store(PackS8(stickX, stickY, substickX, substickY), std::memory_order_release);
    g_triggers.store(static_cast<uint32_t>(std::clamp(triggerLeft, 0, 255)) |
                         (static_cast<uint32_t>(std::clamp(triggerRight, 0, 255)) << 8),
                     std::memory_order_release);
    g_buttons.store(static_cast<uint32_t>(buttons) & 0xFFFF, std::memory_order_release);
}

}  // extern "C"
#endif
