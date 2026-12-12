// locals_mode.cpp - Locals Mode (locals_mode.h): the room's pictures handed to aurora, the crowd on its own audio
// stream, and the display override while it is on.

#include "locals_mode.h"

#include "audio_backend.h"
#include "display_settings.h"
#include "runtime_config.h"
#include "runtime_log.h"

#include <aurora/gfx.h>
#include <SDL3/SDL_audio.h>
#include <SDL3/SDL_init.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#define STB_VORBIS_HEADER_ONLY
#define STB_VORBIS_NO_STDIO
#define STB_VORBIS_NO_PUSHDATA_API
#include "../third_party/stb_vorbis/stb_vorbis.c"

extern "C" uint8_t* aurora_load_png_rgba(const char* path, uint32_t* width, uint32_t* height);

namespace LocalsMode {
namespace {

// The crowd: the whole file loops (it fades out at its end and in at its start, so the loop is the fade). Decoded on
// SDL's audio thread as it asks, in float, the gain (crowd volume x master volume, 0 muted) ramped over each block.
struct Crowd {
    std::vector<unsigned char> file;
    stb_vorbis* decoder = nullptr;
    SDL_AudioStream* stream = nullptr;
    int channels = 2;
    std::vector<float> block;
    float gain = 0.0f;  // the gain the last block ended at (audio thread)
};

std::mutex g_mutex;
bool g_enabled = false;
std::atomic<float> g_crowdVolume{1.0f};
Crowd* g_crowd = nullptr;  // while on (StopCrowd frees it after SDL stops calling it)

std::filesystem::path ResourcePath(const char* file) {
    const auto base = RuntimeConfigFile::ExecutableDirectory();
    return (base ? *base : std::filesystem::path{}) / "Sys" / "Resources" / file;
}

void SDLCALL FeedCrowd(void* userdata, SDL_AudioStream* stream, int additional, int) {
    Crowd* crowd = static_cast<Crowd*>(userdata);
    const float target = g_crowdVolume.load(std::memory_order_relaxed) * AudioBackend::Instance().OutputGain();
    const int channels = crowd->channels;
    while (additional > 0) {
        const int frames = std::min(additional / static_cast<int>(sizeof(float) * channels) + 1, 2048);
        crowd->block.resize(static_cast<size_t>(frames) * channels);
        int got = stb_vorbis_get_samples_float_interleaved(crowd->decoder, channels, crowd->block.data(),
                                                           frames * channels);
        if (got <= 0) {
            if (!stb_vorbis_seek_start(crowd->decoder)) return;
            got = stb_vorbis_get_samples_float_interleaved(crowd->decoder, channels, crowd->block.data(),
                                                           frames * channels);
            if (got <= 0) return;
        }
        const float start = crowd->gain;
        for (int i = 0; i < got; ++i) {
            const float g = start + (target - start) * (static_cast<float>(i + 1) / static_cast<float>(got));
            for (int c = 0; c < channels; ++c) crowd->block[static_cast<size_t>(i) * channels + c] *= g;
        }
        crowd->gain = target;
        const int bytes = got * channels * static_cast<int>(sizeof(float));
        SDL_PutAudioStreamData(stream, crowd->block.data(), bytes);
        additional -= bytes;
    }
}

void StartCrowd() {
    const auto path = ResourcePath("locals_crowd.ogg");
    std::ifstream in(path, std::ios::binary);
    std::vector<unsigned char> file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (file.empty()) {
        RT_LOGF(RT_TAG_AUDIO, "Locals Mode: no crowd (%s missing)\n", RuntimeConfigFile::PathToUtf8(path).c_str());
        return;
    }
    auto* crowd = new Crowd;
    crowd->file = std::move(file);
    int error = 0;
    crowd->decoder = stb_vorbis_open_memory(crowd->file.data(), static_cast<int>(crowd->file.size()), &error, nullptr);
    if (!crowd->decoder) {
        RT_LOGF(RT_TAG_AUDIO, "Locals Mode: the crowd track could not be read (stb_vorbis error %d)\n", error);
        delete crowd;
        return;
    }
    const stb_vorbis_info info = stb_vorbis_get_info(crowd->decoder);
    crowd->channels = std::clamp(info.channels, 1, 2);
    if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
        RT_LOGF(RT_TAG_AUDIO, "Locals Mode: no audio for the crowd: %s\n", SDL_GetError());
        stb_vorbis_close(crowd->decoder);
        delete crowd;
        return;
    }
    SDL_AudioSpec spec{};
    spec.format = SDL_AUDIO_F32;
    spec.channels = crowd->channels;
    spec.freq = static_cast<int>(info.sample_rate);
    crowd->stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, FeedCrowd, crowd);
    if (!crowd->stream) {
        RT_LOGF(RT_TAG_AUDIO, "Locals Mode: the crowd's audio stream could not open: %s\n", SDL_GetError());
        stb_vorbis_close(crowd->decoder);
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
        delete crowd;
        return;
    }
    SDL_ResumeAudioStreamDevice(crowd->stream);
    g_crowd = crowd;
    RT_LOGF(RT_TAG_AUDIO, "Locals Mode: crowd playing (%u Hz, %d ch, %.0f s loop, volume %.0f%%)\n", info.sample_rate,
            crowd->channels, static_cast<double>(stb_vorbis_stream_length_in_seconds(crowd->decoder)),
            static_cast<double>(g_crowdVolume.load() * 100.0f));
}

void StopCrowd() {
    if (!g_crowd) return;
    // SDL calls FeedCrowd with the stream's lock held; destroying the stream waits for it, after which nothing reads
    // the decoder.
    SDL_DestroyAudioStream(g_crowd->stream);
    stb_vorbis_close(g_crowd->decoder);
    SDL_QuitSubSystem(SDL_INIT_AUDIO);
    delete g_crowd;
    g_crowd = nullptr;
}

bool LoadScene() {
    struct Picture {
        const char* file;
        uint8_t* rgba = nullptr;
        uint32_t w = 0, h = 0;
    } room{"locals_room.png"}, light{"locals_light.png"}, glass{"locals_glass.png"};
    bool ok = true;
    for (Picture* p : {&room, &light, &glass}) {
        const std::string path = RuntimeConfigFile::PathToUtf8(ResourcePath(p->file));
        p->rgba = aurora_load_png_rgba(path.c_str(), &p->w, &p->h);
        if (!p->rgba) {
            RT_LOGF(RT_TAG_CONFIG, "Locals Mode: %s missing or unreadable; the TV filter shows instead\n", path.c_str());
            ok = false;
        }
    }
    if (ok) {
        aurora_set_locals_scene(room.rgba, room.w, room.h, light.rgba, light.w, light.h, glass.rgba, glass.w, glass.h);
    }
    for (Picture* p : {&room, &light, &glass}) std::free(p->rgba);
    return ok;
}

} // namespace

void SetEnabled(bool on) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (on == g_enabled) return;
    g_enabled = on;
    DisplaySettings::SetLocalsOverride(on);
    if (on) {
        g_crowdVolume.store(RuntimeConfigFile::CrowdVolume(1.0f));
        const bool scene = LoadScene();
        StartCrowd();
        RT_LOGF(RT_TAG_CONFIG, "Locals Mode on: 480 lines at 4:3 while it is on%s\n", scene ? "" : " (no room: TV filter)");
    } else {
        StopCrowd();
        aurora_set_locals_scene(nullptr, 0, 0, nullptr, 0, 0, nullptr, 0, 0);
        RT_LOGF(RT_TAG_CONFIG, "Locals Mode off: the player's resolution and shape back\n");
    }
}

bool Enabled() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_enabled;
}

void SetCrowdVolume(float volume) {
    g_crowdVolume.store(std::clamp(volume, 0.0f, 1.0f));
}

} // namespace LocalsMode
