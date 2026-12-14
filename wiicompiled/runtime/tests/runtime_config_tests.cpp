#include "runtime_config.h"

#include <iostream>
#include <sstream>

namespace {
bool Require(bool value, const char* message) {
    if (!value) {
        std::cerr << message << '\n';
        return false;
    }
    return true;
}
} // namespace

int main() {
    {
        std::istringstream input("[video]\nmetalfx_spatial_upscaling = true\n");
        const RuntimeUserConfig config = RuntimeConfigFile::ParseConfig(input, "enabled.toml");
        if (!Require(config.metalFxSpatialUpscaling == std::optional<bool>{true},
                     "valid MetalFX setting was not loaded")) return 1;
    }
    {
        std::istringstream input("[video]\nmetalfx_spatial_upscaling = false\n");
        const RuntimeUserConfig config = RuntimeConfigFile::ParseConfig(input, "disabled.toml");
        if (!Require(config.metalFxSpatialUpscaling == std::optional<bool>{false},
                     "false MetalFX setting was not loaded")) return 1;
    }
    {
        std::istringstream input("[video]\nmetalfx_spatial_upscaling = \"yes\"\n");
        const RuntimeUserConfig config = RuntimeConfigFile::ParseConfig(input, "invalid.toml");
        if (!Require(!config.metalFxSpatialUpscaling, "invalid MetalFX setting was accepted")) return 1;
    }
    for (const char* value : {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "1e100"}) {
        std::istringstream input(std::string("[audio]\nvolume = ") + value + "\n");
        const auto document = toml::parse(input, "nonfinite.toml");
        if (!Require(!RuntimeConfigFile::FindConfigFloat(document, "audio", "volume"),
                     "non-finite or overflowing float setting was accepted")) return 1;
    }
    {
        std::istringstream input("[audio]\nvolume = 0.5\n");
        const auto config = RuntimeConfigFile::ParseConfig(input, "volume.toml");
        if (!Require(config.audioVolume == std::optional<float>{0.5f},
                     "valid audio volume was not loaded")) return 1;
    }
    {
        // Bug report #592: a Config.toml that begins with a run of NUL bytes (a write cut short), then
        // the settings, as WriteSetting left it (CRLF on Windows).
        std::string text(548, '\0');
        text += "\r\n\r\n[paths]\r\ndvd_root = \"E:\\\\Roms\\\\Brawl.iso\"\r\n\r\n[video]\r\nresolution_multiplier = 3\r\n"
                "\r\n[audio]\r\nvolume = 0.34\r\n";
        std::istringstream input(text);
        const auto config = RuntimeConfigFile::ParseConfig(input, "nul.toml");
        if (!Require(config.dvdRoot == std::optional<std::string>{"E:\\Roms\\Brawl.iso"},
                     "dvd_root after NUL bytes was not loaded")) return 1;
        if (!Require(config.audioVolume == std::optional<float>{0.34f},
                     "audio volume after NUL bytes was not loaded")) return 1;
    }
    {
        std::istringstream input(std::string("\xEF\xBB\xBF[audio]\nvolume = 0.25\n"));
        const auto config = RuntimeConfigFile::ParseConfig(input, "bom.toml");
        if (!Require(config.audioVolume == std::optional<float>{0.25f},
                     "audio volume after a byte order mark was not loaded")) return 1;
    }
    for (const int mode : {0, 1, 2}) {
        std::istringstream input("[video]\noutlines = " + std::to_string(mode) + "\n");
        const auto config = RuntimeConfigFile::ParseConfig(input, "outlines.toml");
        if (!Require(config.outlines == std::optional<int32_t>{mode}, "outline choice was not loaded")) return 1;
    }
    for (const char* value : {"true", "1.5", "\"thick\""}) {
        std::istringstream input(std::string("[video]\noutlines = ") + value + "\n");
        const auto config = RuntimeConfigFile::ParseConfig(input, "invalid-outlines.toml");
        if (!Require(!config.outlines, "non-integer outline choice was accepted")) return 1;
    }
    {
        std::istringstream input("[video]\nresolution_multiplier = 2\n");
        const auto config = RuntimeConfigFile::ParseConfig(input, "without-outlines.toml");
        if (!Require(!config.outlines, "older configs must not enable outlines")) return 1;
    }
    return 0;
}
