// Brawl Online's in-game UI in EmissaryRecomp (brawl_online_bridge.h): brawlonline.net core/ui, the
// same code Dolphin draws its on-screen messages, chat window and replay overlay with, drawn here in
// the runtime's ImGui frame (aurora's ImGui, Dolphin's version) with Dolphin's fonts and style.
// The chat key is Dolphin's setting ([Online] ChatKey in Dolphin.ini, a Dolphin input expression:
// keyboard keys by their Windows names, controller buttons by Dolphin's), "T" when unset.

#include "brawl_online_bridge.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

#include <imgui.h>
#include <SDL3/SDL_gamepad.h>
#include <SDL3/SDL_keyboard.h>
#include <SDL3/SDL_mouse.h>

#include <aurora/aurora.h>
#include <aurora/imgui.h>
#include <dolphin/pad.h>

#include "BrawlOnline/Config/OnlineSettings.h"
#include "BrawlOnline/Rollback/GameplaySession.h"
#include "BrawlOnline/UI/Hooks.h"
#include "BrawlOnline/UI/InputDisplayUI.h"
#include "BrawlOnline/UI/OnScreenDisplay.h"
#include "BrawlOnline/UI/OnlineChatUI.h"
#include "BrawlOnline/UI/ReplayOverlayUI.h"
#include "BrawlOnline/UI/Style.h"
#include "Core/Rollback/ReplayPlayback.h"
#include "audio_backend.h"
#include "Common/CommonPaths.h"
#include "Common/Config/Config.h"
#include "Common/FileUtil.h"
#include "Common/Logging/Log.h"
#include "Common/WorkQueueThread.h"
#include "input_expr.h"

extern "C" uint8_t* aurora_load_png_rgba(const char* path, uint32_t* width, uint32_t* height);

namespace settings_overlay {
void NotifyStrapInputAccepted() noexcept;  // runtime/include/settings_overlay.h (the runtime's headers stay out)
}

namespace B = BrawlOnlineBridge;
namespace UI = BrawlOnline::UI;
namespace ChatUI = VideoCommon::OnlineChatUI;

namespace {

// Dolphin's settings the UI follows (Core/Config/MainSettings.cpp: the same keys and defaults).
const Config::Info<bool> OSD_MESSAGES{{Config::System::Main, "Interface", "OnScreenDisplayMessages"}, true};
const Config::Info<int> OSD_FONT_SIZE{{Config::System::Main, "Settings", "OSDFontSize"}, UI::DEFAULT_FONT_SIZE};

bool s_drawn = false;
UI::Fonts s_fonts;

// ---- The chat key ---------------------------------------------------------------------------------
std::string s_key_text;
InputExpr::Expression s_key;
bool s_key_was_down = false;

// Dolphin's keyboard names on Windows (DirectInput's, InputCommon DInput/NamedKeys.h) that SDL names
// differently; letters, digits and F1-F15 are the same in both.
const std::unordered_map<std::string_view, SDL_Scancode>& KeyNames() {
    static const std::unordered_map<std::string_view, SDL_Scancode> names = {
        {"UP", SDL_SCANCODE_UP}, {"DOWN", SDL_SCANCODE_DOWN}, {"LEFT", SDL_SCANCODE_LEFT},
        {"RIGHT", SDL_SCANCODE_RIGHT}, {"ADD", SDL_SCANCODE_KP_PLUS}, {"APOSTROPHE", SDL_SCANCODE_APOSTROPHE},
        {"APPS", SDL_SCANCODE_APPLICATION}, {"BACK", SDL_SCANCODE_BACKSPACE}, {"BACKSLASH", SDL_SCANCODE_BACKSLASH},
        {"CAPITAL", SDL_SCANCODE_CAPSLOCK}, {"COMMA", SDL_SCANCODE_COMMA}, {"DECIMAL", SDL_SCANCODE_KP_PERIOD},
        {"DELETE", SDL_SCANCODE_DELETE}, {"DIVIDE", SDL_SCANCODE_KP_DIVIDE}, {"EQUALS", SDL_SCANCODE_EQUALS},
        {"ESCAPE", SDL_SCANCODE_ESCAPE}, {"GRAVE", SDL_SCANCODE_GRAVE}, {"HOME", SDL_SCANCODE_HOME},
        {"END", SDL_SCANCODE_END}, {"INSERT", SDL_SCANCODE_INSERT}, {"MINUS", SDL_SCANCODE_MINUS},
        {"MULTIPLY", SDL_SCANCODE_KP_MULTIPLY}, {"NUMLOCK", SDL_SCANCODE_NUMLOCKCLEAR},
        {"NUMPAD0", SDL_SCANCODE_KP_0}, {"NUMPAD1", SDL_SCANCODE_KP_1}, {"NUMPAD2", SDL_SCANCODE_KP_2},
        {"NUMPAD3", SDL_SCANCODE_KP_3}, {"NUMPAD4", SDL_SCANCODE_KP_4}, {"NUMPAD5", SDL_SCANCODE_KP_5},
        {"NUMPAD6", SDL_SCANCODE_KP_6}, {"NUMPAD7", SDL_SCANCODE_KP_7}, {"NUMPAD8", SDL_SCANCODE_KP_8},
        {"NUMPAD9", SDL_SCANCODE_KP_9}, {"NUMPADENTER", SDL_SCANCODE_KP_ENTER},
        {"NUMPADEQUALS", SDL_SCANCODE_KP_EQUALS}, {"NUMPADCOMMA", SDL_SCANCODE_KP_COMMA},
        {"OEM_102", SDL_SCANCODE_NONUSBACKSLASH}, {"PAUSE", SDL_SCANCODE_PAUSE}, {"PERIOD", SDL_SCANCODE_PERIOD},
        {"PRIOR", SDL_SCANCODE_PAGEUP}, {"NEXT", SDL_SCANCODE_PAGEDOWN}, {"RETURN", SDL_SCANCODE_RETURN},
        {"LBRACKET", SDL_SCANCODE_LEFTBRACKET}, {"RBRACKET", SDL_SCANCODE_RIGHTBRACKET},
        {"LCONTROL", SDL_SCANCODE_LCTRL}, {"RCONTROL", SDL_SCANCODE_RCTRL}, {"LMENU", SDL_SCANCODE_LALT},
        {"RMENU", SDL_SCANCODE_RALT}, {"LSHIFT", SDL_SCANCODE_LSHIFT}, {"RSHIFT", SDL_SCANCODE_RSHIFT},
        {"LWIN", SDL_SCANCODE_LGUI}, {"RWIN", SDL_SCANCODE_RGUI}, {"SCROLL", SDL_SCANCODE_SCROLLLOCK},
        {"SEMICOLON", SDL_SCANCODE_SEMICOLON}, {"SLASH", SDL_SCANCODE_SLASH}, {"SPACE", SDL_SCANCODE_SPACE},
        {"SUBTRACT", SDL_SCANCODE_KP_MINUS}, {"SYSRQ", SDL_SCANCODE_PRINTSCREEN}, {"TAB", SDL_SCANCODE_TAB},
    };
    return names;
}

// Dolphin's controller button names (XInput's and SDL's) on SDL's buttons, as the runtime's own
// controller expressions read them (input_bindings.cpp).
const std::unordered_map<std::string_view, SDL_GamepadButton>& ButtonNames() {
    static const std::unordered_map<std::string_view, SDL_GamepadButton> names = {
        {"Button A", SDL_GAMEPAD_BUTTON_SOUTH}, {"Button B", SDL_GAMEPAD_BUTTON_EAST},
        {"Button X", SDL_GAMEPAD_BUTTON_WEST}, {"Button Y", SDL_GAMEPAD_BUTTON_NORTH},
        {"Button S", SDL_GAMEPAD_BUTTON_SOUTH}, {"Button E", SDL_GAMEPAD_BUTTON_EAST},
        {"Button W", SDL_GAMEPAD_BUTTON_WEST}, {"Button N", SDL_GAMEPAD_BUTTON_NORTH},
        {"Shoulder L", SDL_GAMEPAD_BUTTON_LEFT_SHOULDER}, {"Shoulder R", SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER},
        {"Thumb L", SDL_GAMEPAD_BUTTON_LEFT_STICK}, {"Thumb R", SDL_GAMEPAD_BUTTON_RIGHT_STICK},
        {"Start", SDL_GAMEPAD_BUTTON_START}, {"Back", SDL_GAMEPAD_BUTTON_BACK}, {"Guide", SDL_GAMEPAD_BUTTON_GUIDE},
        {"Pad N", SDL_GAMEPAD_BUTTON_DPAD_UP}, {"Pad S", SDL_GAMEPAD_BUTTON_DPAD_DOWN},
        {"Pad W", SDL_GAMEPAD_BUTTON_DPAD_LEFT}, {"Pad E", SDL_GAMEPAD_BUTTON_DPAD_RIGHT},
    };
    return names;
}

// One input of the expression: `DInput/0/Keyboard Mouse:T`, `T`, `XInput/0/Gamepad:Button A`...
double ReadInput(const std::string& qualified) {
    const std::string_view name = std::string_view(qualified).substr(qualified.rfind(':') + 1);
    if (const auto b = ButtonNames().find(name); b != ButtonNames().end()) {
        for (u32 index = 0; index < 4; ++index)
            if (SDL_Gamepad* pad = PADGetSDLGamepadForIndex(index); pad && SDL_GetGamepadButton(pad, b->second))
                return 1.0;
        return 0.0;
    }
    SDL_Scancode code = SDL_SCANCODE_UNKNOWN;
    if (const auto k = KeyNames().find(name); k != KeyNames().end())
        code = k->second;
    else
        code = SDL_GetScancodeFromName(std::string(name).c_str());  // A-Z, 0-9, F1-F15, SDL's names
    int count = 0;
    const bool* keys = SDL_GetKeyboardState(&count);
    return code != SDL_SCANCODE_UNKNOWN && code < count && keys[code] && SDL_GetKeyboardFocus() ? 1.0 : 0.0;
}

// The "Activate NetPlay Chat" binding, as Dolphin's HotkeyManager: the launcher's [Online] ChatKey,
// else Dolphin's default T. A press opens the box (never while it has the keyboard: then it is text).
void PollChatKey() {
    std::string text = Config::Get(Config::ONLINE_CHAT_KEY);
    if (text.empty()) text = "T";
    if (text != s_key_text) {
        s_key_text = text;
        std::string error;
        if (!InputExpr::Expression::Parse(text, s_key, error)) {
            WARN_LOG_FMT(BRAWLBACK, "chat key {}: {}", text, error);
            s_key = InputExpr::Expression();
        }
        ChatUI::SetChatKey(text);
        s_key_was_down = true;  // not a press until it is let go
    }
    if (s_key.Empty()) return;
    const bool down = s_key.Evaluate(ReadInput) > InputExpr::kConditionThreshold;
    if (down && !s_key_was_down && !ChatUI::IsTyping()) ChatUI::Activate();
    s_key_was_down = down;
}

void Start() {
    // No ImGui gamepad navigation (aurora turns it on): with the chat box focused, holding a
    // GameCube controller's B (SDL's west button, ImGui's gamepad Menu) opened ImGui's window
    // list, a dark box in the middle of the screen, and the stick moved the chat window. The
    // runtime's menus read controllers themselves (MenuKit::ReadNav); in Dolphin ImGui never
    // sees a controller.
    ImGui::GetIO().ConfigFlags &= ~ImGuiConfigFlags_NavEnableGamepad;
    // Dolphin's: the OSD font a player put in User/Load, else the one in Sys/Resources (copied
    // beside the executable).
    const std::string resources = File::GetSysDirectory() + RESOURCES_DIR DIR_SEP;
    s_fonts = UI::AddFonts(ImGui::GetIO().Fonts, File::GetUserPath(D_LOAD_IDX) + "OSD_Font.ttf", resources, false);
    ChatUI::SetFont(s_fonts.chat);
    VideoCommon::ReplayOverlayUI::SetFont(s_fonts.chat);
    ChatUI::InstallClipboard();
    INFO_LOG_FMT(BRAWLBACK, "UI fonts from {}: OSD {}, chat {}", resources, s_fonts.osd != nullptr,
                 s_fonts.chat != nullptr);
}

}  // namespace

namespace {
// A picture handed to ImGui (aurora keeps it for good): the game switch's card's.
class AuroraImage final : public UI::IconTexture {
public:
    AuroraImage(ImTextureID id, uint32_t w, uint32_t h) : m_id(id), m_w(w), m_h(h) {}
    u64 Id() const override { return static_cast<u64>(m_id); }
    float Width() const override { return static_cast<float>(m_w); }
    float Height() const override { return static_cast<float>(m_h); }

private:
    ImTextureID m_id;
    uint32_t m_w, m_h;
};

// A PNG as an ImGui texture, once per file for the process (aurora never frees its images).
std::unique_ptr<UI::IconTexture> PngImage(const std::string& path) {
    struct Made {
        ImTextureID id;
        uint32_t w, h;
    };
    static std::unordered_map<std::string, Made> s_made;
    auto it = s_made.find(path);
    if (it == s_made.end()) {
        uint32_t w = 0, h = 0;
        uint8_t* rgba = aurora_load_png_rgba(path.c_str(), &w, &h);
        if (!rgba) return nullptr;
        const ImTextureID id = w && h ? aurora_imgui_add_texture(w, h, rgba) : ImTextureID{};
        std::free(rgba);
        if (!w || !h) return nullptr;
        it = s_made.emplace(path, Made{id, w, h}).first;
    }
    return std::make_unique<AuroraImage>(it->second.id, it->second.w, it->second.h);
}
}  // namespace

namespace BrawlOnlineBridge {

// At the core's start (before any message): messages are logged as before, and drawn.
void CoreUiStart() {
    UI::Hooks hooks;
    // A game switch's card: the game's picture (the launcher's PNG), and Emissary's mask in its
    // corner while it waits (tools/make_emissary_title.py, in Sys/Resources).
    hooks.make_image = [](const std::string& path) { return PngImage(path); };
    hooks.card_mark = File::GetSysDirectory() + RESOURCES_DIR DIR_SEP "emissary_mask.png";
    // The splash between two watched games: the whole emblem, as Dolphin's (the mask alone is black on its dark
    // purple). A core from before the splash (brawl_online.lock) has no such hook.
    [](auto& h) {
        if constexpr (requires { h.splash_mark; })
            h.splash_mark = File::GetSysDirectory() + RESOURCES_DIR DIR_SEP "emissary-emblem.png";
    }(hooks);
    hooks.show_messages = [] { return Config::Get(OSD_MESSAGES); };
    // The click that focuses the window does not pause a replay (the overlay's).
    hooks.window_focused = [] { return aurora_window_focused(); };
    // The chat box has the keyboard: Dolphin's controls' keyboard and mouse rest (OnlineChatUI calls it every frame).
    hooks.block_keyboard_mouse = [](bool blocked) { DolphinControlsBlockKeyboardMouse(blocked); };
    hooks.message_added = [](std::string_view text, u32 ms, u32 argb) {
        const std::string t(text);
        INFO_LOG_FMT(BRAWLBACK, "[screen] {}", t);
        B::ScreenMessage(t.c_str(), ms, argb);
    };
    UI::SetHooks(std::move(hooks));
}

void CoreUiDraw(float top, float top_right_bottom) {
    if (!s_drawn) {
        s_drawn = true;
        Start();
    }
    PollChatKey();
    // A replay or a watched game (the launcher's playback, BRAWL_ONLINE_REPLAY_COMM): nobody presses
    // A on the title card, which would cover it the whole time.
    if (Gprb::Session::GetPlaybackInfo().active) settings_overlay::NotifyStrapInputAccepted();
    // A cell of the launcher's Multiview (docs/design/multiview.md): the window where the launcher puts it, without a
    // frame, and its sound only while it is in focus (whatever Background Audio says).
    {
        static u64 s_window_seq = 0;
        static u64 s_window_raise = 0;
        const auto place = Gprb::Replay::Playback::GetWindowPlacement();
        if (place.seq != s_window_seq) {
            s_window_seq = place.seq;
            const bool raise = place.raise != s_window_raise;
            s_window_raise = place.raise;
            if (place.set) {
                INFO_LOG_FMT(BRAWLBACK, "Multiview: the window at {},{} {}x{}{}{}", place.x, place.y, place.width,
                             place.height, place.multiview ? ", no frame" : "", raise ? ", raised" : "");
                aurora_place_window(place.x, place.y, static_cast<uint32_t>(place.width),
                                    static_cast<uint32_t>(place.height), place.multiview, raise);
            }
            AudioBackend::Instance().SetAlwaysSilentUnfocused(place.multiview);
        }
    }

    // Dolphin's ImGui coordinates are the backbuffer's pixels, its scale the screen's DPI scale. The
    // runtime's are the window's coordinates, its framebuffer scale (pixels per coordinate) applied
    // when drawn: points on a Retina Mac (2 x 2 pixels each, the screen's scale already), pixels on
    // Windows, where a 4K screen at 200 % drew the ping, the chat and a replay's controls at half
    // Dolphin's size (bug report #798). So the scale is the screen's over the framebuffer's: 2 there,
    // 1 on a Mac, as Dolphin's is on each; and it stands in for the framebuffer scale while this draws
    // (the OSD's margins read it). The runtime's own style and font come back after.
    ImGuiIO& io = ImGui::GetIO();
    const ImVec2 framebuffer_scale = io.DisplayFramebufferScale;
    const float pixels_per_coordinate = framebuffer_scale.x > 0.0f ? framebuffer_scale.x : 1.0f;
    const float scale = std::clamp(aurora_get_display_scale() / pixels_per_coordinate, 1.0f, 4.0f);
    io.DisplayFramebufferScale = ImVec2(scale, scale);
    const ImGuiStyle runtime_style = ImGui::GetStyle();
    ImGuiStyle& style = ImGui::GetStyle();
    UI::SetStyle(style, scale);
    style.FontSizeBase = static_cast<float>(std::clamp(Config::Get(OSD_FONT_SIZE), 6, 64));
    ImGui::PushFont(s_fonts.osd, style.FontSizeBase);

    // The runtime's FPS box is in the top-right corner: the top-left one is free.
    ChatUI::SetTopLeftBoxRight(0.0f);
    UI::InputDisplay::Display(scale);  // under the windows (the background draw list)
    ChatUI::Display(scale);
    VideoCommon::ReplayOverlayUI::SetTopRightBoxBottom(top_right_bottom);  // the clips' cards go under the FPS box
    VideoCommon::ReplayOverlayUI::Display(scale);  // while a replay or a spectated game plays
    // A graphics device the driver took away and aurora made again (aurora_get_device_recoveries): the pause, and the
    // models missing for a moment while their pipelines come back, have a reason on the screen.
    static uint32_t s_recoveriesShown = 0;
    static AuroraBackend s_backendShown = aurora_get_backend();
    if (const uint32_t recoveries = aurora_get_device_recoveries(); recoveries != s_recoveriesShown) {
        s_recoveriesShown = recoveries;
        const AuroraBackend backend = aurora_get_backend();
        const bool movedToD3D12 = backend == BACKEND_D3D12 && s_backendShown != BACKEND_D3D12;
        s_backendShown = backend;
        OSD::AddMessage(movedToD3D12 ? "Graphics driver reset: now on Direct3D 12" : "Graphics driver reset: recovered",
                        OSD::Duration::VERY_LONG, OSD::Color::YELLOW);
    }
    OSD::DrawMessages(std::max(top, ChatUI::CornerBarBottom()));
    OSD::DrawGameSwitchCard();  // over everything: a game switch's black card

    ImGui::PopFont();
    style = runtime_style;
    io.DisplayFramebufferScale = framebuffer_scale;
}

bool CoreUiBlocksInput() { return ChatUI::IsTyping(); }

// Dolphin's replay hotkeys at their defaults (Core/HotkeyManager.cpp, DolphinQt/HotkeyScheduler.cpp): the overlay's
// tooltips name them ("Pause (Space)", "Go live (End)").
bool CoreUiPlaybackKey(int scancode) {
    using Gprb::Session::PlaybackCommand;
    if (!Gprb::Session::IsPlayback()) return false;
    PlaybackCommand command;
    double arg = 0;
    switch (scancode) {
    case SDL_SCANCODE_SPACE: command = PlaybackCommand::TogglePause; break;
    case SDL_SCANCODE_LEFT: command = PlaybackCommand::Jump; arg = -5; break;
    case SDL_SCANCODE_RIGHT: command = PlaybackCommand::Jump; arg = 5; break;
    case SDL_SCANCODE_COMMA: command = PlaybackCommand::StepBack; break;
    case SDL_SCANCODE_PERIOD: command = PlaybackCommand::StepForward; break;
    case SDL_SCANCODE_MINUS: command = PlaybackCommand::Slower; break;
    case SDL_SCANCODE_EQUALS: command = PlaybackCommand::Faster; break;
    case SDL_SCANCODE_END: command = PlaybackCommand::GoLive; break;
    case SDL_SCANCODE_H: VideoCommon::ReplayOverlayUI::ToggleHidden(); return true;
    default: return false;
    }
    // Not on this thread, which draws: it must never wait on the session's lock (as the overlay's own buttons,
    // core/ui ReplayOverlayUI.cpp Send). Never joined, for the same reason.
    static auto* const worker = new Common::AsyncWorkThread("Replay keys");
    worker->Push([command, arg] { Gprb::Session::PlaybackControl(command, arg); });
    return true;
}

}  // namespace BrawlOnlineBridge
