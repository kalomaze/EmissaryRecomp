#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>  // hzs: std::getenv (HZS_VANILLA)
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <toml.hpp>
#include "platform/host_platform.h"

struct RuntimeUserConfig {
    std::optional<bool> widescreen;
    std::optional<bool> forceAspect169;
    std::optional<int32_t> aspectMode;  // 0 original 4:3, 1 16:9, 2 fill the window (DisplaySettings)
    std::optional<std::string> language;  // [game] language: en fr de es it (the Wii system language SCGetLanguage reports)
    std::optional<int32_t> gpuCompat;  // 0 auto (by graphics adapter), 1 on, 2 off (AuroraGpuCompat)
    std::optional<int32_t> windowPosX;
    std::optional<int32_t> windowPosY;
    std::optional<uint32_t> windowWidth;
    std::optional<uint32_t> windowHeight;
    std::optional<float> resolutionMultiplier;
    std::optional<std::string> graphicsApi;
    std::optional<std::string> displayMode;
    std::optional<uint32_t> frameInterpolationFps;
    std::optional<std::string> frameInterpolationMode;  // [video] frame_interpolation_mode: predict | interpolate
    std::optional<bool> metalFxSpatialUpscaling;
    std::optional<bool> skipUnreadyPipelines;
    std::optional<bool> disableCopyFilter;
    std::optional<int32_t> outlines; // [video] outlines: 0 off, 1 thin, 2 thick
    std::optional<bool> textureReplacements;
    std::optional<bool> textureDumps;
    std::optional<bool> showFps;
    std::optional<bool> firstTimeSettingsShown;  // [video] first_time_settings_shown: the first start's settings box was closed
    std::optional<bool> spinningCoins;  // NSMBW: [video] spinning_coins, animated tiles
    std::optional<bool> frameGraph;     // NSMBW: [video] frame_graph, frame times under the FPS counter
    std::optional<bool> vsync;          // NSMBW: [video] vsync, presents wait for the display (Windows)
    // [video] vsync = "auto" (or no key): V-Sync off, except on a G-Sync/FreeSync screen the frames would outrun.
    bool vsyncAuto = true;
    std::optional<uint32_t> msaa;         // [video] msaa: 1 (off), 2, 4 or 8 samples
    std::optional<uint32_t> anisotropy;   // [video] anisotropy: 1 (off), 2, 4, 8 or 16
    std::optional<int32_t> sharpening;    // [video] sharpening: 0-100 (percent), display only
    std::optional<int32_t> brightness;    // [video] brightness, contrast, vibrance: -50..50, 0 = as the game draws it
    std::optional<int32_t> contrast;
    std::optional<int32_t> vibrance;
    std::optional<uint32_t> crt;          // [video] crt = "off", "tv", "pvm" or "locals": the CRT filter, display only
    std::optional<uint32_t> disabledPostProcessingPaths;
    std::optional<float> audioVolume;
    std::optional<float> audioCrowdVolume;  // [audio] crowd_volume: Locals Mode's crowd, 0..1
    std::optional<float> audioMusicVolume;
    std::optional<float> audioSoundEffectsVolume;
    std::optional<float> audioUiVolume;
    std::optional<float> audioVoicesVolume;
    std::optional<bool> audioMuted;
    std::optional<bool> audioMixWorker;
    std::optional<bool> attenuateMusicWhenMediaPlays;
    // Real Wii Remotes (with or without Nunchuk / Classic Controller) and Wii U Pro
    // Controllers paired over Bluetooth, driven by SDL's HIDAPI Wii driver. The driver
    // is opt-in on SDL's side, so this decides whether the runtime turns it on.
    std::optional<bool> wiiRemotes;
    // Keep re-enumerating Bluetooth HID devices while no Wii controller is connected
    // (Dolphin's "continuous scanning"), so a remote that dropped or was switched on
    // after launch shows up without restarting.
    std::optional<bool> wiiContinuousScan;
    // Accelerometer zero-point correction for the Bluetooth Wii Remote, in g and in
    // SDL's sensor frame (x right, y out of the button face, z towards the user).
    // SDL's Wii driver falls back to a nominal zero point when its read of the
    // remote's calibration block times out (common over Bluetooth), so this is
    // measured in the overlay with the remote at rest.
    std::optional<double> wiiAccelOffsetX;
    std::optional<double> wiiAccelOffsetY;
    std::optional<double> wiiAccelOffsetZ;
    // Debugging aid: append every KPAD sample of the Bluetooth remote (raw and
    // corrected accelerometer, buttons) to wii_accel_trace.csv next to Config.toml.
    std::optional<bool> wiiAccelTrace;
    std::optional<bool> networkEnabled;
    std::optional<std::string> sdCodes;
    std::optional<int64_t> fastForwardSpeed;  // [gameplay] fast_forward_speed: 2-4, F8's speed
    std::optional<bool> fastMenus;            // [gameplay] fast_menus: menus, loading and saving run fast
    std::optional<std::string> onlineName;
    std::optional<std::string> onlineServer;  // [online] server: the online server's "host[:port]"  // [online] name: this player's name in rooms  // [mods] sd_codes: the SD folder whose codes load; "vanilla" = no mods
    std::optional<bool> discordPresenceEnabled;
    // Discord application ID for rich presence.
    std::optional<std::string> discordClientId;
    std::optional<std::string> nandRoot;
    std::optional<std::string> dvdRoot;
    std::vector<std::string> overlayRoots;
    // Controller mappings use Wii/GameCube button names as keys and up to two
    // comma-separated SDL-style physical button names ("south", or
    // "dpad_up,left_shoulder") as values; pressing either bound button counts.
    std::array<std::optional<std::string>, 12> controllerButtons;
    std::optional<bool> rumbleEnabled;
    std::optional<int32_t> muteHotkey;
    std::map<std::string, std::string> controllerExpressions;
    // NSMBW: [keyboard] action = "comma-separated SDL scancode names" (keybinds.h).
    std::map<std::string, std::string> keyboardBindings;
    std::map<std::string, std::string> gamepadBindings;  // [gamepad]: type + per-action overrides
};

namespace RuntimeConfigFile {

// Narrow path strings are UTF-8 everywhere in the runtime; string() and the
// char path constructor would use the ANSI codepage on Windows, which drops
// characters the codepage cannot represent.
inline std::string PathToUtf8(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

inline std::filesystem::path PathFromUtf8(std::string_view text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

inline constexpr const char* kConfigFileName = "Config.toml";
inline constexpr const char* kApplicationDirectoryName = "WiiCompiled";

// Portable layout. A directory holding kPortableMarkerFileName is a portable root; every piece of
// runtime user state (Config.toml, NAND, Cache, Logs) lives in <root>/UserData instead of
// %LOCALAPPDATA%. The marker is searched for from the executable's directory upwards, which is what
// makes an installation survive being moved or carried on removable media.
inline constexpr const char* kPortableMarkerFileName = "portable.txt";
inline constexpr const char* kPortableUserDataDirectoryName = "UserData";

// The installed layout puts products two levels below the root (<root>/Install/Base/game.exe). The
// bound is deliberately small so an unrelated marker far up a drive can never capture an ordinary
// installation.
inline constexpr int kPortableSearchDepth = 4;

inline std::string Trim(std::string_view text) {
    size_t begin = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin]))) {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    return std::string(text.substr(begin, end - begin));
}

inline std::string RemoveComment(std::string_view line) {
    bool inSingle = false;
    bool inDouble = false;
    bool escaped = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (inDouble && ch == '\\' && !escaped) {
            escaped = true;
            continue;
        }
        if (ch == '\'' && !inDouble) {
            inSingle = !inSingle;
        } else if (ch == '"' && !inSingle && !escaped) {
            inDouble = !inDouble;
        } else if (ch == '#' && !inSingle && !inDouble) {
            return std::string(line.substr(0, i));
        }
        escaped = false;
    }
    return std::string(line);
}

inline bool IsSupportedResolutionMultiplier(float value) {
    static constexpr std::array values{0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 2.25f, 3.0f, 4.0f, 4.5f, 6.0f, 8.0f};
    return std::find(values.begin(), values.end(), value) != values.end();
}

// Must stay in step with the backend table in main.cpp, which is what actually
// maps these to AuroraBackend.
inline bool IsSupportedGraphicsApi(std::string_view value) {
#if defined(__APPLE__)
    static constexpr std::array<std::string_view, 2> values{"auto", "metal"};
#elif defined(_WIN32)
    static constexpr std::array<std::string_view, 3> values{"auto", "d3d12", "vulkan"};
#else  // only vulkan elsewhere
    static constexpr std::array<std::string_view, 2> values{"auto", "vulkan"};
#endif
    return std::find(values.begin(), values.end(), value) != values.end();
}

inline bool IsSupportedDisplayMode(std::string_view value) {
    static constexpr std::array<std::string_view, 3> values{
        "windowed", "borderless", "exclusive",
    };
    return std::find(values.begin(), values.end(), value) != values.end();
}

inline bool IsSupportedFrameInterpolationFps(uint32_t value) {
    return value == 0 || value == 120 || value == 180 || value == 240;
}

inline std::optional<std::filesystem::path> ExecutableDirectory() {
    return RuntimePlatform::ExecutableDirectory();
}

// The portable root this executable lives under, or nullopt for a normal installation. The answer
// cannot change while the process runs, so it is resolved exactly once: every user-state path
// derives from it and they must not disagree with each other.
inline const std::optional<std::filesystem::path>& PortableRootDirectory() {
    static const std::optional<std::filesystem::path> root = []() -> std::optional<std::filesystem::path> {
        const auto executableDirectory = ExecutableDirectory();
        if (!executableDirectory) {
            return std::nullopt;
        }
        std::filesystem::path current = *executableDirectory;
        for (int level = 0; level <= kPortableSearchDepth; ++level) {
            std::error_code ec;
            if (std::filesystem::is_regular_file(current / kPortableMarkerFileName, ec)) {
                return current;
            }
            const auto parent = current.parent_path();
            if (parent.empty() || parent == current) {
                break;
            }
            current = parent;
        }
        return std::nullopt;
    }();
    return root;
}

inline std::filesystem::path ApplicationDataDirectory() {
    if (const auto& portableRoot = PortableRootDirectory()) {
        return *portableRoot / kPortableUserDataDirectoryName;
    }
    return RuntimePlatform::ApplicationDataDirectory(kApplicationDirectoryName);
}

inline std::filesystem::path ResolveConfigPath() {
    return ApplicationDataDirectory() / kConfigFileName;
}

inline void EnsureConfigFile() {
    const std::filesystem::path path = ResolveConfigPath();
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec || std::filesystem::exists(path, ec)) {
        return;
    }

    std::ofstream output(path);
    if (!output) {
        return;
    }
    // Brawl Recompiled defaults: borderless 1080p (2.25 x 480 lines; 4.5 = 4K, 0 = the screen's own size), the
    // game's own 16:9 mode, HD textures on. Frame interpolation stays off until it is verified on Brawl.
    output << "# Brawl Recompiled user configuration\n"
              "# paths.dvd_root is your Super Smash Bros. Brawl (USA, RSBE01) extracted to a DATA folder, or the\n"
              "# disc image itself (.iso, .ciso, .wbfs, .gcz, .wia, .rvz); the launcher's Game disc page fills it in.\n\n"
              "[video]\n"
              "widescreen = true\n"
              "force_16_9 = false\n"
              "# render height = 480 x resolution_multiplier: 1.5 = 720p, 2.25 = 1080p, 4.5 = 4K, 0 = screen size.\n"
              "# Left out, with msaa and anisotropy: the first start sets them for the GPU (a quality preset)\n"
              "# resolution_multiplier = 2.25\n"
              "# 0 (off), 120 or 180\n"
              "frame_interpolation_fps = 0\n"
              "# wait for the display when presenting: no screen tearing. \"auto\": off, except on a G-Sync or\n"
              "# FreeSync screen when the frames would come as fast as its refresh\n"
              "vsync = \"auto\"\n"
              "# 0 = original 4:3, 1 = 16:9, 2 = fill the screen, 3 = cinematic 2.39:1\n"
              "aspect_mode = 1\n"
              "display_mode = \"borderless\"\n"
              "graphics_api = \"auto\"\n"
              "skip_unready_pipelines = true\n"
              "disable_copy_filter = true\n"
              "show_fps = false\n"
              "# Dolphin-style custom textures. When enabled, the renderer indexes\n"
              "# texture_replacements/ next to this file at startup and substitutes\n"
              "# any tex1_<W>x<H>_<hash>[_<tlut hash>]_<format>.dds or .png it finds\n"
              "# there for the matching game texture. texture_dumps writes every\n"
              "# unmatched texture to Cache/texture_dumps under the name a\n"
              "# replacement would need. Both are read once, at startup.\n"
              "texture_replacements = true\n"
              "texture_dumps = false\n\n"
              "[audio]\n"
              "volume = 1.0\n"
              "music_volume = 1.0\n"
              "sound_effects_volume = 1.0\n"
              "ui_volume = 1.0\n"
              "voices_volume = 1.0\n"
              "muted = false\n"
              "attenuate_music_when_media_plays = false\n"
              "# Runs the AX/DSP voice mix on its own thread, joined before the\n"
              "# guest can observe it. Set to false to mix inline on the guest\n"
              "# thread exactly as the runtime did before.\n"
              "mix_worker = true\n\n"
              "[network]\n"
              "enabled = true\n\n"
              "[discord]\n"
              "# Rich Presence talks only to a locally-running Discord client.\n"
              "enabled = true\n"
              "# client_id = \"123456789012345678\"\n\n"
              "[paths]\n"
              "# dvd_root = \"D:\\\\Games\\\\SuperSmashBrosBrawl\\\\DATA\"\n"
              "# dvd_root = \"D:\\\\Games\\\\SuperSmashBrosBrawl.rvz\"\n"
              "# nand_root = \"D:\\\\WiiNand\"\n"
              "# overlay_roots = [\"D:\\\\BrawlMods\"]\n";
}

// A missing section or key, or a value of another type, is nullopt. Checked rather than caught: most
// settings are absent from a given file, and a throw per absent key is not free.
template <typename T>
inline std::optional<T> FindConfigValue(
    const toml::value& document, std::string_view section, std::string_view key) {
    if (!document.is_table() || !document.contains(std::string(section))) {
        return std::nullopt;
    }
    const toml::value& table = document.at(std::string(section));
    if (!table.is_table() || !table.contains(std::string(key))) {
        return std::nullopt;
    }
    const toml::value& value = table.at(std::string(key));
    if constexpr (std::is_same_v<T, bool>) {
        if (value.is_boolean()) return value.as_boolean();
    } else if constexpr (std::is_same_v<T, double>) {
        if (value.is_floating()) return value.as_floating();
    } else if constexpr (std::is_same_v<T, int64_t>) {
        if (value.is_integer()) return static_cast<int64_t>(value.as_integer());
    } else if constexpr (std::is_same_v<T, std::string>) {
        if (value.is_string()) return value.as_string();
    } else if constexpr (std::is_same_v<T, std::vector<std::string>>) {
        if (!value.is_array()) return std::nullopt;
        std::vector<std::string> strings;
        for (const toml::value& element : value.as_array()) {
            if (!element.is_string()) return std::nullopt;
            strings.push_back(element.as_string());
        }
        return strings;
    } else {
        static_assert(sizeof(T) == 0, "FindConfigValue: add a checked read for this type");
    }
    return std::nullopt;
}

inline std::optional<uint32_t> FindConfigUint(
    const toml::value& document, std::string_view section, std::string_view key) {
    const auto value = FindConfigValue<int64_t>(document, section, key);
    if (!value || *value < 0 || static_cast<uint64_t>(*value) > UINT32_MAX) {
        return std::nullopt;
    }
    return static_cast<uint32_t>(*value);
}

inline std::optional<int32_t> FindConfigInt(
    const toml::value& document, std::string_view section, std::string_view key) {
    const auto value = FindConfigValue<int64_t>(document, section, key);
    if (!value || *value < INT32_MIN || *value > INT32_MAX) {
        return std::nullopt;
    }
    return static_cast<int32_t>(*value);
}

inline std::optional<float> FindConfigFloat(
    const toml::value& document, std::string_view section, std::string_view key) {
    std::optional<double> value = FindConfigValue<double>(document, section, key);
    if (!value) {
        if (const auto integer = FindConfigValue<int64_t>(document, section, key)) {
            value = static_cast<double>(*integer);
        }
    }
    if (!value || !std::isfinite(*value) ||
        *value < -static_cast<double>(std::numeric_limits<float>::max()) ||
        *value > static_cast<double>(std::numeric_limits<float>::max())) {
        return std::nullopt;
    }
    return static_cast<float>(*value);
}

inline void AppendOverlayRoots(RuntimeUserConfig& config, const std::string& roots) {
    size_t begin = 0;
    while (begin < roots.size()) {
        const size_t end = roots.find(';', begin);
        std::string root = Trim(std::string_view(roots).substr(begin, end - begin));
        if (!root.empty()) {
            config.overlayRoots.push_back(std::move(root));
        }
        if (end == std::string::npos) {
            break;
        }
        begin = end + 1;
    }
}

// Reads every supported setting out of a parsed Config.toml document.
inline RuntimeUserConfig ParseConfigDocument(const toml::value& document) {
    RuntimeUserConfig config;

    static constexpr std::array<std::string_view, 12> buttonKeys = {
        "a", "b", "x", "y", "start", "z", "l", "r", "up", "down", "left", "right",
    };
    for (size_t index = 0; index < buttonKeys.size(); ++index) {
        config.controllerButtons[index] =
            FindConfigValue<std::string>(document, "controller", buttonKeys[index]);
    }

    config.rumbleEnabled = FindConfigValue<bool>(document, "controller", "rumble");
    if (auto value = FindConfigInt(document, "audio", "mute_key")) {
        config.muteHotkey = *value;
    }

    if (const auto* section = document.contains("controller") ? &document.at("controller") : nullptr;
        section != nullptr && section->is_table()) {
        for (const auto& [key, value] : section->as_table()) {
            if (key.rfind("expr_", 0) == 0 && value.is_string()) {
                config.controllerExpressions[key] = value.as_string();
            }
        }
    }

    if (const auto* section = document.contains("keyboard") ? &document.at("keyboard") : nullptr;
        section != nullptr && section->is_table()) {
        for (const auto& [key, value] : section->as_table()) {
            if (value.is_string()) {
                config.keyboardBindings[key] = value.as_string();
            }
        }
    }
    if (const auto* section = document.contains("gamepad") ? &document.at("gamepad") : nullptr;
        section != nullptr && section->is_table()) {
        for (const auto& [key, value] : section->as_table()) {
            if (value.is_string()) {
                config.gamepadBindings[key] = value.as_string();
            }
        }
    }

    config.language = FindConfigValue<std::string>(document, "game", "language");
    config.widescreen = FindConfigValue<bool>(document, "video", "widescreen");
    config.forceAspect169 = FindConfigValue<bool>(document, "video", "force_16_9");
    if (auto value = FindConfigInt(document, "video", "aspect_mode"); value && *value >= 0 && *value <= 3) {
        config.aspectMode = *value;
    }
    if (auto value = FindConfigInt(document, "video", "gpu_compat"); value && *value >= 0 && *value <= 2) {
        config.gpuCompat = *value;
    }
    config.windowPosX = FindConfigInt(document, "video", "window_x");
    config.windowPosY = FindConfigInt(document, "video", "window_y");
    if (auto value = FindConfigUint(document, "video", "window_width"); value && *value != 0) {
        config.windowWidth = *value;
    }
    if (auto value = FindConfigUint(document, "video", "window_height"); value && *value != 0) {
        config.windowHeight = *value;
    }
    if (auto value = FindConfigFloat(document, "video", "resolution_multiplier");
        value && IsSupportedResolutionMultiplier(*value)) {
        config.resolutionMultiplier = *value;
    }
    if (auto value = FindConfigValue<std::string>(document, "video", "graphics_api")) {
        if (IsSupportedGraphicsApi(*value)) {
            config.graphicsApi = *value;
        } else {
            std::cerr << "[runtime] Unknown video.graphics_api=\"" << *value
                      << "\", using the automatic backend" << std::endl;
        }
    }
    if (auto value = FindConfigValue<std::string>(document, "video", "display_mode");
        value && IsSupportedDisplayMode(*value)) {
        config.displayMode = *value;
    }
    if (auto value = FindConfigUint(document, "video", "frame_interpolation_fps")) {
        if (IsSupportedFrameInterpolationFps(*value)) {
            config.frameInterpolationFps = *value;
        }
    }
    if (auto value = FindConfigValue<std::string>(document, "video", "frame_interpolation_mode");
        value && (*value == "interpolate" || *value == "predict")) {
        config.frameInterpolationMode = *value;
    }
    config.metalFxSpatialUpscaling =
        FindConfigValue<bool>(document, "video", "metalfx_spatial_upscaling");
    config.skipUnreadyPipelines = FindConfigValue<bool>(document, "video", "skip_unready_pipelines");
    config.disableCopyFilter = FindConfigValue<bool>(document, "video", "disable_copy_filter");
    config.outlines = FindConfigInt(document, "video", "outlines");
    config.showFps = FindConfigValue<bool>(document, "video", "show_fps");
    config.firstTimeSettingsShown = FindConfigValue<bool>(document, "video", "first_time_settings_shown");
    config.spinningCoins = FindConfigValue<bool>(document, "video", "spinning_coins");
    config.frameGraph = FindConfigValue<bool>(document, "video", "frame_graph");
    config.vsync = FindConfigValue<bool>(document, "video", "vsync");
    config.vsyncAuto = !config.vsync.has_value();
    if (auto value = FindConfigUint(document, "video", "msaa");
        value && (*value == 1 || *value == 2 || *value == 4 || *value == 8)) {
        config.msaa = *value;
    }
    if (auto value = FindConfigUint(document, "video", "anisotropy");
        value && (*value == 1 || *value == 2 || *value == 4 || *value == 8 || *value == 16)) {
        config.anisotropy = *value;
    }
    if (auto value = FindConfigInt(document, "video", "sharpening"); value && *value >= 0 && *value <= 100) {
        config.sharpening = *value;
    }
    const auto readAdjust = [&](std::string_view key) -> std::optional<int32_t> {
        auto value = FindConfigInt(document, "video", key);
        return value && *value >= -50 && *value <= 50 ? value : std::nullopt;
    };
    config.brightness = readAdjust("brightness");
    config.contrast = readAdjust("contrast");
    config.vibrance = readAdjust("vibrance");
    if (auto value = FindConfigValue<std::string>(document, "video", "crt")) {
        if (*value == "off") config.crt = 0u;
        else if (*value == "tv") config.crt = 1u;
        else if (*value == "pvm") config.crt = 2u;
        else if (*value == "locals") config.crt = 3u;
    }
    config.textureReplacements = FindConfigValue<bool>(document, "video", "texture_replacements");
    config.textureDumps = FindConfigValue<bool>(document, "video", "texture_dumps");
    if (auto value = FindConfigUint(document, "video", "disabled_post_processing_paths");
        value && (*value & ~0x10u) == 0) {
        config.disabledPostProcessingPaths = *value & 0x10u;
    }

    auto readVolume = [&](std::string_view key) -> std::optional<float> {
        auto value = FindConfigFloat(document, "audio", key);
        return value && *value >= 0.0f && *value <= 1.0f ? value : std::nullopt;
    };
    config.audioVolume = readVolume("volume");
    config.audioMusicVolume = readVolume("music_volume");
    config.audioSoundEffectsVolume = readVolume("sound_effects_volume");
    config.audioUiVolume = readVolume("ui_volume");
    config.audioVoicesVolume = readVolume("voices_volume");
    config.audioCrowdVolume = readVolume("crowd_volume");
    config.audioMuted = FindConfigValue<bool>(document, "audio", "muted");
    config.audioMixWorker = FindConfigValue<bool>(document, "audio", "mix_worker");
    config.attenuateMusicWhenMediaPlays =
        FindConfigValue<bool>(document, "audio", "attenuate_music_when_media_plays");
    config.wiiRemotes = FindConfigValue<bool>(document, "controller", "wii_remotes");
    config.wiiContinuousScan = FindConfigValue<bool>(document, "controller", "wii_continuous_scan");
    config.wiiAccelOffsetX = FindConfigValue<double>(document, "controller", "wii_accel_offset_x");
    config.wiiAccelOffsetY = FindConfigValue<double>(document, "controller", "wii_accel_offset_y");
    config.wiiAccelOffsetZ = FindConfigValue<double>(document, "controller", "wii_accel_offset_z");
    config.wiiAccelTrace = FindConfigValue<bool>(document, "controller", "wii_accel_trace");
    config.networkEnabled = FindConfigValue<bool>(document, "network", "enabled");
    config.sdCodes = FindConfigValue<std::string>(document, "mods", "sd_codes");
    config.fastForwardSpeed = FindConfigValue<int64_t>(document, "gameplay", "fast_forward_speed");
    config.fastMenus = FindConfigValue<bool>(document, "gameplay", "fast_menus");
    config.onlineName = FindConfigValue<std::string>(document, "online", "name");
    config.onlineServer = FindConfigValue<std::string>(document, "online", "server");
    config.discordPresenceEnabled = FindConfigValue<bool>(document, "discord", "enabled");
    config.discordClientId = FindConfigValue<std::string>(document, "discord", "client_id");

    config.nandRoot = FindConfigValue<std::string>(document, "paths", "nand_root");
    config.dvdRoot = FindConfigValue<std::string>(document, "paths", "dvd_root");
    if (auto roots = FindConfigValue<std::vector<std::string>>(document, "paths", "overlay_roots")) {
        for (auto& root : *roots) {
            root = Trim(root);
            if (!root.empty()) {
                config.overlayRoots.push_back(std::move(root));
            }
        }
    } else if (auto roots = FindConfigValue<std::string>(document, "paths", "overlay_roots")) {
        AppendOverlayRoots(config, *roots);
    }

    return config;
}

// NUL bytes are never TOML, and a file whose write was cut short (the PC went off, or Windows wrote
// the file's new length but not its bytes) can begin with hundreds of them. WriteSetting keeps every
// line it read, so once there they stayed: every start then failed to parse, lost every setting and
// asked for the game again (Brawl Online bug report #592). Leaving them out keeps what follows.
inline size_t RemoveNulBytes(std::string& text) {
    const size_t before = text.size();
    text.erase(std::remove(text.begin(), text.end(), '\0'), text.end());
    return before - text.size();
}

inline RuntimeUserConfig ParseConfig(std::istream& input, std::string sourceName = "Config.toml") {
    std::string text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    if (const size_t nuls = RemoveNulBytes(text)) {
        std::cerr << "[runtime-config] " << sourceName << ": left out " << nuls
                  << " NUL byte(s) (a write cut short)" << std::endl;
    }
    // A UTF-8 byte order mark (some editors add one) is not TOML: skip it rather than lose every setting.
    if (text.size() >= 3 && text.compare(0, 3, "\xEF\xBB\xBF") == 0) {
        text.erase(0, 3);
    }
    std::istringstream cleaned(text, std::ios::binary);
    try {
        return ParseConfigDocument(toml::parse(cleaned, std::move(sourceName)));
    } catch (const std::exception& exception) {
        std::cerr << "[runtime-config] Invalid TOML; using built-in defaults: "
                  << exception.what() << std::endl;
        return {};
    }
}

inline RuntimeUserConfig LoadConfigFile() {
    EnsureConfigFile();
    std::ifstream file(ResolveConfigPath(), std::ios::binary);
    return file ? ParseConfig(file, PathToUtf8(ResolveConfigPath())) : RuntimeUserConfig{};
}

inline const RuntimeUserConfig& Get() {
    static RuntimeUserConfig config = LoadConfigFile();
    return config;
}

inline RuntimeUserConfig& Mutable() {
    return const_cast<RuntimeUserConfig&>(Get());
}

inline constexpr std::array<std::string_view, 12> kControllerButtonKeys = {
    "a", "b", "x", "y", "start", "z", "l", "r", "up", "down", "left", "right",
};

inline const std::optional<std::string>& ControllerButton(size_t index) {
    static const std::optional<std::string> empty;
    return index < Get().controllerButtons.size() ? Get().controllerButtons[index] : empty;
}

// Update one TOML value without discarding comments, unrelated settings, or
// user-specific paths. This is used by the in-game F10 settings bar.
inline bool WriteSetting(std::string_view section, std::string_view key, std::string_view value) {
    const auto path = ResolveConfigPath();
    std::ifstream input(path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(input, line)) {
        // A run of NUL bytes (ParseConfig's RemoveNulBytes) is not written back: the file heals.
        RemoveNulBytes(line);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(std::move(line));
    }
    while (!lines.empty() && Trim(lines.front()).empty()) {
        lines.erase(lines.begin());
    }

    const std::string normalizedSection = Trim(section);
    const std::string normalizedKey = Trim(key);
    size_t sectionStart = lines.size();
    size_t sectionEnd = lines.size();
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string trimmed = Trim(RemoveComment(lines[i]));
        if (trimmed.size() >= 2 && trimmed.front() == '[' && trimmed.back() == ']') {
            const std::string found = Trim(std::string_view(trimmed).substr(1, trimmed.size() - 2));
            if (sectionStart != lines.size()) {
                sectionEnd = i;
                break;
            }
            if (found == normalizedSection) {
                sectionStart = i;
            }
        }
    }

    const std::string replacement = normalizedKey + " = " + std::string(value);
    if (sectionStart == lines.size()) {
        if (!lines.empty() && !lines.back().empty()) {
            lines.emplace_back();
        }
        lines.emplace_back("[" + normalizedSection + "]");
        lines.push_back(replacement);
    } else {
        bool replaced = false;
        for (size_t i = sectionStart + 1; i < sectionEnd; ++i) {
            const std::string uncommented = Trim(RemoveComment(lines[i]));
            const size_t equals = uncommented.find('=');
            if (equals != std::string::npos && Trim(std::string_view(uncommented).substr(0, equals)) == normalizedKey) {
                lines[i] = replacement;
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            // Append after the section's last real line rather than after the blank line that
            // separates it from the next header: this file is edited by hand and by the host
            // installer as well, and a key parked below the separator reads as if it belonged to
            // the next section. The host configuration writer
            // applies exactly this rule.
            size_t insertAt = sectionEnd;
            while (insertAt > sectionStart + 1 && Trim(lines[insertAt - 1]).empty()) {
                --insertAt;
            }
            lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(insertAt), replacement);
        }
    }

    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    // The whole file to a temporary one, then over the old one: a write cut short leaves the old file
    // or the new one, never a truncated file of NUL bytes (bug report #592). A rename refused (another
    // program holds the file) falls back to writing it in place, as before.
    auto writeLines = [&lines](const std::filesystem::path& to) {
        std::ofstream output(to, std::ios::trunc);
        for (const auto& outputLine : lines) {
            output << outputLine << '\n';
        }
        output.flush();
        return static_cast<bool>(output);
    };
    std::filesystem::path temporary = path;
    temporary += ".tmp";
    if (writeLines(temporary)) {
        std::filesystem::rename(temporary, path, ec);
        if (!ec) {
            return true;
        }
    }
    std::filesystem::remove(temporary, ec);
    if (!writeLines(path)) {
        std::cerr << "[runtime-config] Unable to write " << PathToUtf8(path) << std::endl;
        return false;
    }
    return true;
}

inline std::string FormatString(std::string_view value) {
    return toml::format(toml::value(std::string(value)));
}

inline std::string OnlineServer(std::string fallback) {
    return Get().onlineServer.value_or(std::move(fallback));
}

inline std::string OnlineName() {
    return Get().onlineName.value_or("");
}

inline bool SetOnlineName(const std::string& name) {
    Mutable().onlineName = name;
    std::string quoted = "\"";
    for (char c : name) {
        if (c != '"' && c != '\\' && static_cast<unsigned char>(c) >= 0x20) quoted += c;
    }
    return WriteSetting("online", "name", quoted + "\"");
}

inline bool SetResolutionMultiplier(float value) {
    Mutable().resolutionMultiplier = value;
    std::ostringstream formatted;
    formatted << value;
    return WriteSetting("video", "resolution_multiplier", formatted.str());
}

inline bool SetWindowSize(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) {
        return false;
    }
    Mutable().windowWidth = width;
    Mutable().windowHeight = height;
    const bool wroteWidth = WriteSetting("video", "window_width", std::to_string(width));
    const bool wroteHeight = WriteSetting("video", "window_height", std::to_string(height));
    return wroteWidth && wroteHeight;
}

inline bool SetWindowPosition(int32_t x, int32_t y) {
    Mutable().windowPosX = x;
    Mutable().windowPosY = y;
    const bool wroteX = WriteSetting("video", "window_x", std::to_string(x));
    const bool wroteY = WriteSetting("video", "window_y", std::to_string(y));
    return wroteX && wroteY;
}

inline bool SetFrameInterpolationFps(uint32_t value) {
    if (!IsSupportedFrameInterpolationFps(value)) {
        return false;
    }
    Mutable().frameInterpolationFps = value;
    return WriteSetting("video", "frame_interpolation_fps", std::to_string(value));
}

inline bool SetMetalFxSpatialUpscaling(bool value) {
    Mutable().metalFxSpatialUpscaling = value;
    return WriteSetting("video", "metalfx_spatial_upscaling", value ? "true" : "false");
}

inline bool SetFrameInterpolationMode(std::string value) {
    if (value != "interpolate" && value != "predict") {
        return false;
    }
    Mutable().frameInterpolationMode = value;
    return WriteSetting("video", "frame_interpolation_mode", FormatString(value));
}

inline bool SetDisplayMode(std::string value) {
    if (!IsSupportedDisplayMode(value)) {
        return false;
    }
    Mutable().displayMode = value;
    return WriteSetting("video", "display_mode", FormatString(value));
}

inline bool SetSkipUnreadyPipelines(bool value) {
    Mutable().skipUnreadyPipelines = value;
    return WriteSetting("video", "skip_unready_pipelines", value ? "true" : "false");
}

inline bool SetOutlines(int32_t value) {
    value = std::clamp<int32_t>(value, 0, 2);
    Mutable().outlines = value;
    return WriteSetting("video", "outlines", std::to_string(value));
}

inline bool SetDisableCopyFilter(bool value) {
    Mutable().disableCopyFilter = value;
    return WriteSetting("video", "disable_copy_filter", value ? "true" : "false");
}

inline bool SpinningCoins(bool fallback = true) {
    return Get().spinningCoins.value_or(fallback);
}

inline bool SetSpinningCoins(bool value) {
    Mutable().spinningCoins = value;
    return WriteSetting("video", "spinning_coins", value ? "true" : "false");
}

inline bool FrameGraph(bool fallback = false) {
    return Get().frameGraph.value_or(fallback);
}

inline bool SetFrameGraph(bool value) {
    Mutable().frameGraph = value;
    return WriteSetting("video", "frame_graph", value ? "true" : "false");
}

inline bool VSync(bool fallback = false) {
    return Get().vsync.value_or(fallback);
}

inline bool SetVSync(bool value) {
    Mutable().vsync = value;
    Mutable().vsyncAuto = false;
    return WriteSetting("video", "vsync", value ? "true" : "false");
}

// V-Sync left to the runtime: on, except on a screen that follows the frames.
inline bool VSyncAuto() {
    return Get().vsyncAuto;
}

inline bool SetVSyncAuto() {
    Mutable().vsync.reset();
    Mutable().vsyncAuto = true;
    return WriteSetting("video", "vsync", "\"auto\"");
}

inline uint32_t Msaa(uint32_t fallback = 1) {
    return Get().msaa.value_or(fallback);
}

inline bool SetMsaa(uint32_t value) {
    Mutable().msaa = value;
    return WriteSetting("video", "msaa", std::to_string(value));
}

inline uint32_t Anisotropy(uint32_t fallback = 1) {
    return Get().anisotropy.value_or(fallback);
}

inline bool SetAnisotropy(uint32_t value) {
    Mutable().anisotropy = value;
    return WriteSetting("video", "anisotropy", std::to_string(value));
}

// Picture adjustments (display only): sharpening 0-100, the others -50..50 with 0 = as the game draws it.
inline int32_t Sharpening(int32_t fallback = 0) { return Get().sharpening.value_or(fallback); }
inline int32_t Brightness(int32_t fallback = 0) { return Get().brightness.value_or(fallback); }
inline int32_t Contrast(int32_t fallback = 0) { return Get().contrast.value_or(fallback); }
inline int32_t Vibrance(int32_t fallback = 0) { return Get().vibrance.value_or(fallback); }

inline bool SetSharpening(int32_t value) {
    Mutable().sharpening = value;
    return WriteSetting("video", "sharpening", std::to_string(value));
}

inline bool SetBrightness(int32_t value) {
    Mutable().brightness = value;
    return WriteSetting("video", "brightness", std::to_string(value));
}

inline bool SetContrast(int32_t value) {
    Mutable().contrast = value;
    return WriteSetting("video", "contrast", std::to_string(value));
}

inline bool SetVibrance(int32_t value) {
    Mutable().vibrance = value;
    return WriteSetting("video", "vibrance", std::to_string(value));
}

// The CRT filter (display only): 0 off, 1 a consumer TV, 2 a studio monitor (PVM), 3 Locals Mode (the TV in a room).
inline uint32_t Crt(uint32_t fallback = 0) { return Get().crt.value_or(fallback); }
inline bool SetCrt(uint32_t value) {
    static constexpr const char* kNames[] = {"off", "tv", "pvm", "locals"};
    value = value <= 3 ? value : 0;
    Mutable().crt = value;
    return WriteSetting("video", "crt", FormatString(kNames[value]));
}

// Whether the player (or an earlier start) has chosen how the game looks: no resolution, anti-aliasing or
// texture filtering in Config.toml means a first start, whose quality preset the runtime picks by GPU.
inline bool HasQualitySettings() {
    const auto& config = Get();
    return config.resolutionMultiplier.has_value() || config.msaa.has_value() || config.anisotropy.has_value();
}

// Brawl Online's first start asks for the main video settings once (settings_menu.inc FirstTimeSettings); closing
// that box writes this, so it never comes again.
inline bool FirstTimeSettingsShown() { return Get().firstTimeSettingsShown.value_or(false); }
inline bool SetFirstTimeSettingsShown() {
    Mutable().firstTimeSettingsShown = true;
    return WriteSetting("video", "first_time_settings_shown", "true");
}

inline bool SetShowFps(bool value) {
    Mutable().showFps = value;
    return WriteSetting("video", "show_fps", value ? "true" : "false");
}

inline bool SetDisabledPostProcessingPaths(uint32_t value) {
    Mutable().disabledPostProcessingPaths = value;
    std::ostringstream formatted;
    formatted << "0x" << std::hex << std::uppercase << value;
    return WriteSetting("video", "disabled_post_processing_paths", formatted.str());
}

inline bool SetControllerButton(size_t index, std::string value) {
    if (index >= kControllerButtonKeys.size()) {
        return false;
    }
    Mutable().controllerButtons[index] = value;
    return WriteSetting("controller", kControllerButtonKeys[index], FormatString(value));
}

inline std::string ControllerExpression(const std::string& key) {
    const auto it = Get().controllerExpressions.find(key);
    return it == Get().controllerExpressions.end() ? std::string() : it->second;
}

inline bool SetControllerExpression(const std::string& key, const std::string& value) {
    Mutable().controllerExpressions[key] = value;
    return WriteSetting("controller", key, FormatString(value));
}

// Config.toml [gamepad] (written by the launcher's Controls page); "" when the key is absent.
inline std::string GamepadBinding(const std::string& key) {
    const auto it = Get().gamepadBindings.find(key);
    return it == Get().gamepadBindings.end() ? std::string() : it->second;
}

inline std::string KeyboardBinding(const std::string& key) {
    const auto it = Get().keyboardBindings.find(key);
    return it == Get().keyboardBindings.end() ? std::string() : it->second;
}

inline bool SetKeyboardBinding(const std::string& key, const std::string& value) {
    Mutable().keyboardBindings[key] = value;
    return WriteSetting("keyboard", key, FormatString(value));
}

inline bool RumbleEnabled(bool fallback = true) {
    return Get().rumbleEnabled.value_or(fallback);
}

inline bool SetRumbleEnabled(bool value) {
    Mutable().rumbleEnabled = value;
    return WriteSetting("controller", "rumble", value ? "true" : "false");
}

inline int32_t MuteHotkey(int32_t fallback) {
    return Get().muteHotkey.value_or(fallback);
}

inline bool SetMuteHotkey(int32_t value) {
    Mutable().muteHotkey = value;
    return WriteSetting("audio", "mute_key", std::to_string(value));
}

inline bool SetAudioVolume(float value) {
    value = std::clamp(value, 0.0f, 1.0f);
    Mutable().audioVolume = value;
    std::ostringstream formatted;
    formatted << value;
    return WriteSetting("audio", "volume", formatted.str());
}

inline bool SetCrowdVolume(float value) {
    value = std::clamp(value, 0.0f, 1.0f);
    Mutable().audioCrowdVolume = value;
    std::ostringstream formatted;
    formatted << value;
    return WriteSetting("audio", "crowd_volume", formatted.str());
}

inline bool SetMusicVolume(float value) {
    value = std::clamp(value, 0.0f, 1.0f);
    Mutable().audioMusicVolume = value;
    std::ostringstream formatted;
    formatted << value;
    return WriteSetting("audio", "music_volume", formatted.str());
}

inline bool SetSoundEffectsVolume(float value) {
    value = std::clamp(value, 0.0f, 1.0f);
    Mutable().audioSoundEffectsVolume = value;
    std::ostringstream formatted;
    formatted << value;
    return WriteSetting("audio", "sound_effects_volume", formatted.str());
}

inline bool SetUiVolume(float value) {
    value = std::clamp(value, 0.0f, 1.0f);
    Mutable().audioUiVolume = value;
    std::ostringstream formatted;
    formatted << value;
    return WriteSetting("audio", "ui_volume", formatted.str());
}

inline bool SetVoicesVolume(float value) {
    value = std::clamp(value, 0.0f, 1.0f);
    Mutable().audioVoicesVolume = value;
    std::ostringstream formatted;
    formatted << value;
    return WriteSetting("audio", "voices_volume", formatted.str());
}

inline bool SetAudioMuted(bool value) {
    Mutable().audioMuted = value;
    return WriteSetting("audio", "muted", value ? "true" : "false");
}

inline bool SetAudioMixWorker(bool value) {
    Mutable().audioMixWorker = value;
    return WriteSetting("audio", "mix_worker", value ? "true" : "false");
}

inline bool SetAttenuateMusicWhenMediaPlays(bool value) {
    Mutable().attenuateMusicWhenMediaPlays = value;
    return WriteSetting("audio", "attenuate_music_when_media_plays", value ? "true" : "false");
}

inline bool WidescreenEnabled(bool fallback = false) {
    return Get().widescreen.value_or(fallback);
}

inline bool ForceAspect169Enabled(bool fallback = false) {
    return Get().forceAspect169.value_or(fallback);
}

// SC language code the game sees (SCGetLanguage): 0 jp, 1 en, 2 de, 3 fr, 4 es, 5 it, 6 nl. The PAL disc picks its
// msg/ folder from it; the USA disc only has English.
inline uint32_t Language() {
    static constexpr const char* kCodes[] = {"jp", "en", "de", "fr", "es", "it", "nl"};
    const std::string value = Get().language.value_or("en");
    for (uint32_t i = 0; i < 7; ++i) {
        if (value == kCodes[i]) return i;
    }
    return 1;
}

// Display aspect (DisplaySettings): 0 original 4:3, 1 16:9, 2 fill the window or screen, 3 cinematic 2.39:1.
inline int32_t AspectMode(int32_t fallback) {
    return Get().aspectMode.value_or(fallback);
}

inline bool SetGraphicsApi(const std::string& value) {
    if (!IsSupportedGraphicsApi(value)) return false;
    Mutable().graphicsApi = value;
    return WriteSetting("video", "graphics_api", FormatString(value));
}

inline int32_t GpuCompat() {
    return Get().gpuCompat.value_or(0);
}

inline bool SetGpuCompat(int32_t value) {
    Mutable().gpuCompat = value;
    return WriteSetting("video", "gpu_compat", std::to_string(value));
}

inline bool SetAspectMode(int32_t value) {
    Mutable().aspectMode = value;
    return WriteSetting("video", "aspect_mode", std::to_string(value));
}

inline bool SetForceAspect169(bool value) {
    Mutable().forceAspect169 = value;
    return WriteSetting("video", "force_16_9", value ? "true" : "false");
}

inline bool WindowPosition(int32_t& x, int32_t& y) {
    if (!Get().windowPosX || !Get().windowPosY) {
        return false;
    }
    x = *Get().windowPosX;
    y = *Get().windowPosY;
    return true;
}

inline uint32_t WindowWidth(uint32_t fallback) {
    return Get().windowWidth.value_or(fallback);
}

inline uint32_t WindowHeight(uint32_t fallback) {
    return Get().windowHeight.value_or(fallback);
}

inline float ResolutionMultiplier(float fallback = 1.0f) {
    return std::max(0.0f, Get().resolutionMultiplier.value_or(fallback));
}

inline bool MetalFxSpatialUpscaling(bool fallback = false) {
    return Get().metalFxSpatialUpscaling.value_or(fallback);
}

inline float AudioVolume(float fallback = 1.0f) {
    return std::clamp(Get().audioVolume.value_or(fallback), 0.0f, 1.0f);
}

// Locals Mode's crowd track, 0..1 (the master volume and Mute over it).
inline float CrowdVolume(float fallback = 1.0f) {
    return std::clamp(Get().audioCrowdVolume.value_or(fallback), 0.0f, 1.0f);
}

inline float MusicVolume(float fallback = 1.0f) {
    return std::clamp(Get().audioMusicVolume.value_or(fallback), 0.0f, 1.0f);
}

inline float SoundEffectsVolume(float fallback = 1.0f) {
    return std::clamp(Get().audioSoundEffectsVolume.value_or(fallback), 0.0f, 1.0f);
}

inline float UiVolume(float fallback = 1.0f) {
    return std::clamp(Get().audioUiVolume.value_or(fallback), 0.0f, 1.0f);
}

inline float VoicesVolume(float fallback = 1.0f) {
    return std::clamp(Get().audioVoicesVolume.value_or(fallback), 0.0f, 1.0f);
}

inline bool AudioMuted(bool fallback = false) {
    return Get().audioMuted.value_or(fallback);
}

// Off-thread AX/DSP mix. Default on; false restores the fully synchronous mix.
inline bool AudioMixWorkerEnabled(bool fallback = true) {
    return Get().audioMixWorker.value_or(fallback);
}

// Whether background music should duck automatically for other media playback.
inline bool AttenuateMusicWhenMediaPlays(bool fallback = false) {
    return Get().attenuateMusicWhenMediaPlays.value_or(fallback);
}

// Bluetooth Wii Remotes / Wii U Pro Controllers. Read once before SDL's joystick
// subsystem comes up, so a change only takes effect on the next launch.
inline bool WiiRemotesEnabled(bool fallback = true) {
    return Get().wiiRemotes.value_or(fallback);
}

// Persists the Bluetooth Wii Remote driver switch.
inline bool SetWiiRemotesEnabled(bool value) {
    Mutable().wiiRemotes = value;
    return WriteSetting("controller", "wii_remotes", value ? "true" : "false");
}

// Whether to keep rescanning Bluetooth while no Wii controller is connected.
inline bool WiiContinuousScanEnabled(bool fallback = false) {
    return Get().wiiContinuousScan.value_or(fallback);
}

// Persists the continuous scanning switch.
inline bool SetWiiContinuousScanEnabled(bool value) {
    Mutable().wiiContinuousScan = value;
    return WriteSetting("controller", "wii_continuous_scan", value ? "true" : "false");
}

// Wii Remote accelerometer zero-point correction (g, SDL sensor frame); all zero
// when the remote has not been calibrated.
inline std::array<double, 3> WiiAccelOffset() {
    const RuntimeUserConfig& config = Get();
    return {config.wiiAccelOffsetX.value_or(0.0), config.wiiAccelOffsetY.value_or(0.0),
            config.wiiAccelOffsetZ.value_or(0.0)};
}

// Whether to write the per-frame accelerometer trace (off unless asked for).
inline bool WiiAccelTraceEnabled(bool fallback = false) {
    return Get().wiiAccelTrace.value_or(fallback);
}

// True while a non-zero correction is stored ("Clear calibration" writes zeros).
inline bool HasWiiAccelOffset() {
    const std::array<double, 3> offset = WiiAccelOffset();
    return offset[0] != 0.0 || offset[1] != 0.0 || offset[2] != 0.0;
}

// Persists the accelerometer correction measured by the overlay's calibration.
inline bool SetWiiAccelOffset(const std::array<double, 3>& offset) {
    Mutable().wiiAccelOffsetX = offset[0];
    Mutable().wiiAccelOffsetY = offset[1];
    Mutable().wiiAccelOffsetZ = offset[2];
    bool ok = true;
    const char* keys[3] = {"wii_accel_offset_x", "wii_accel_offset_y", "wii_accel_offset_z"};
    for (size_t i = 0; i < 3; ++i) {
        // Always a float literal, so a whole-number offset does not come back as a TOML integer.
        std::ostringstream formatted;
        formatted << std::fixed << std::setprecision(4) << offset[i];
        ok = WriteSetting("controller", keys[i], formatted.str()) && ok;
    }
    return ok;
}

// How frame interpolation makes its frames: true = predict (ahead of the newest game frame), false = interpolate.
inline bool FrameInterpolationPredict(bool fallback = true) {
    const auto& mode = Get().frameInterpolationMode;
    return mode ? *mode == "predict" : fallback;
}

// Target frame rate for frame interpolation, or 0 to disable it.
inline uint32_t FrameInterpolationFps(uint32_t fallback = 0) {
    return Get().frameInterpolationFps.value_or(fallback);
}

// Whether to skip draws whose graphics pipeline has not finished compiling yet.
inline bool SkipUnreadyPipelines(bool fallback = true) {
    return Get().skipUnreadyPipelines.value_or(fallback);
}

// Experimental Smash-for-3DS outlines. Off by default; changing the choice takes effect immediately.
inline int32_t Outlines(int32_t fallback = 0) {
    return std::clamp<int32_t>(Get().outlines.value_or(fallback), 0, 2);
}

inline bool DisableCopyFilter(bool fallback = true) {
    return Get().disableCopyFilter.value_or(fallback);
}

inline bool ShowFps(bool fallback = true) {
    return Get().showFps.value_or(fallback);
}

inline bool TextureReplacements(bool fallback = true) {
    return Get().textureReplacements.value_or(fallback);
}

// Dumping only produces the names a replacement would need, so main.cpp
// gates it on TextureReplacements() as well.
inline bool TextureDumps(bool fallback = false) {
    return Get().textureDumps.value_or(fallback);
}

inline uint32_t DisabledPostProcessingPaths(uint32_t fallback = 0) {
    return Get().disabledPostProcessingPaths.value_or(fallback) & 0x10u;
}

inline std::string GraphicsApi(std::string fallback = "auto") {
    return Get().graphicsApi.value_or(std::move(fallback));
}

inline std::string DisplayMode(std::string fallback = "borderless") {
    return Get().displayMode.value_or(std::move(fallback));
}

inline std::string ModsSdCodes() {
    return Get().sdCodes.value_or("");
}

inline bool SetModsSdCodes(const std::string& value) {
    Mutable().sdCodes = value;
    return WriteSetting("mods", "sd_codes", FormatString(value));
}

inline int FastForwardSpeed() { return static_cast<int>(std::clamp<int64_t>(Get().fastForwardSpeed.value_or(3), 2, 4)); }
inline bool SetFastForwardSpeed(int value) {
    Mutable().fastForwardSpeed = value;
    return WriteSetting("gameplay", "fast_forward_speed", std::to_string(value));
}
inline bool FastMenus() { return Get().fastMenus.value_or(true); }
inline bool SetFastMenus(bool value) {
    Mutable().fastMenus = value;
    return WriteSetting("gameplay", "fast_menus", value ? "true" : "false");
}
// The launcher's "Vanilla (no mods)": no codes and no SD card, whatever UserData/SD holds.
inline bool ModsVanilla() {
    return ModsSdCodes() == "vanilla" || std::getenv("HZS_VANILLA") != nullptr;  // hzs: ZR at launch
}

inline bool NetworkEnabled(bool fallback = true) {
    return Get().networkEnabled.value_or(fallback);
}

inline std::string NandRoot(std::string fallback = "") {
    return Get().nandRoot.value_or(std::move(fallback));
}

inline std::string DvdRoot(std::string fallback = "") {
    return Get().dvdRoot.value_or(std::move(fallback));
}

// The one resolver for configured paths. A relative value means the same thing
// everywhere it can be configured: relative to the config file that named it,
// never to the process working directory (docs/WHEELWIZARD_CONTRACT.md).
inline std::filesystem::path ResolveRelativeTo(const std::filesystem::path& base,
                                               const std::string& value) {
    std::filesystem::path path = PathFromUtf8(value);
    if (path.is_relative()) {
        path = base / path;
    }
    return path.lexically_normal();
}

inline std::filesystem::path ResolveRelativeToConfig(const std::string& value) {
    return ResolveRelativeTo(ResolveConfigPath().parent_path(), value);
}

// The extracted DATA directory. Empty when nothing is configured.
inline std::filesystem::path ResolvedDvdRoot() {
    const std::string configured = DvdRoot();
    return configured.empty() ? std::filesystem::path{} : ResolveRelativeToConfig(configured);
}

// NSMBW: a game folder for this run only, not saved (a "game" folder beside the program, so each
// install plays its own game while they all share the application data directory).
inline void UseDvdRootForThisRun(const std::filesystem::path& path) {
    Mutable().dvdRoot = PathToUtf8(path);
}

// The game folder the player picked at first start (GameFolder::EnsureConfigured).
inline bool SetDvdRoot(const std::filesystem::path& path) {
    const std::string value = PathToUtf8(path);
    Mutable().dvdRoot = value;
    return WriteSetting("paths", "dvd_root", FormatString(value));
}

inline bool DiscordPresenceEnabled(bool fallback = true) {
#if defined(MKW_BRAWL_ONLINE_CORE)
    // Brawl Online's build: the Brawl Online launcher shows the player's Discord activity, so the
    // runtime shows none of its own (its basic presence and the game's /dev/dolphin requests).
    (void)fallback;
    return false;
#else
    return Get().discordPresenceEnabled.value_or(fallback);
#endif
}

inline std::string DiscordClientId(std::string fallback = "1543984562369990706") {
    return Get().discordClientId.value_or(std::move(fallback));
}

inline const std::vector<std::string>& OverlayRoots() {
    return Get().overlayRoots;
}

inline void LogLoadedConfig() {
    static const bool logged = [] {
        const auto& config = Get();
        const auto configPath = ResolveConfigPath();
        std::cout << "[runtime-config] " << PathToUtf8(configPath);
        if (!std::filesystem::exists(configPath)) {
            std::cout << " not found; using built-in defaults";
        } else {
            std::cout << " loaded";
            if (config.widescreen) {
                std::cout << " widescreen=" << (*config.widescreen ? "true" : "false");
            }
            if (config.windowWidth || config.windowHeight) {
                std::cout << " window=" << config.windowWidth.value_or(0) << "x"
                          << config.windowHeight.value_or(0);
            }
            if (config.resolutionMultiplier) {
                std::cout << " resolution_multiplier=" << *config.resolutionMultiplier;
            }
            if (config.dvdRoot) {
                std::cout << " dvd_root=" << *config.dvdRoot;
            }
            if (config.graphicsApi) {
                std::cout << " graphics_api=" << *config.graphicsApi;
            }
            if (config.frameInterpolationFps) {
                std::cout << " frame_interpolation_fps=" << *config.frameInterpolationFps;
            }
            if (config.skipUnreadyPipelines) {
                std::cout << " skip_unready_pipelines=" << (*config.skipUnreadyPipelines ? "true" : "false");
            }
            if (config.outlines) {
                std::cout << " outlines=" << *config.outlines;
            }
            if (config.disableCopyFilter) {
                std::cout << " disable_copy_filter=" << (*config.disableCopyFilter ? "true" : "false");
            }
            if (config.showFps) {
                std::cout << " show_fps=" << (*config.showFps ? "true" : "false");
            }
            if (config.textureReplacements) {
                std::cout << " texture_replacements=" << (*config.textureReplacements ? "true" : "false");
            }
            if (config.textureDumps) {
                std::cout << " texture_dumps=" << (*config.textureDumps ? "true" : "false");
            }
            if (config.audioVolume) {
                std::cout << " audio_volume=" << *config.audioVolume;
            }
            if (config.audioMuted) {
                std::cout << " audio_muted=" << (*config.audioMuted ? "true" : "false");
            }
            if (config.networkEnabled) {
                std::cout << " network_enabled=" << (*config.networkEnabled ? "true" : "false");
            }
            if (config.discordPresenceEnabled) {
                std::cout << " discord_enabled=" << (*config.discordPresenceEnabled ? "true" : "false");
            }
            if (config.nandRoot) {
                std::cout << " nand_root=" << *config.nandRoot;
            }
        }
        std::cout << std::endl;
        return true;
    }();
    (void)logged;
}

} // namespace RuntimeConfigFile
