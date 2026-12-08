#pragma once

#include <dolphin/pad.h>

// The Android app's on-screen GameCube controller (TouchControls.java): A B X Y Z L R, Start, the D-pad and
// the control and C stick regions. The app sets its state over JNI whenever a touch changes it; every read of
// the local pads (pad.cpp's ReadLocalPads and PAD_HLE_PeekLocalPads) then plays it on port 1, over whatever a
// controller there holds. Off (the control device is not touch, or not Android), it changes nothing.
namespace TouchPad {

void Apply(PADStatus* statuses);

// The settings' "Control device": touch (the on-screen controls, the default) or a controller (Config.toml
// [controller] control_device). Not touch, the app shows no controls and Apply changes nothing.
bool IsSelected();
void SetSelected(bool touch);

}  // namespace TouchPad
