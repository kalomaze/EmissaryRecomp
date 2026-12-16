// Extract the code a build translates from a disc image: sys/main.dol and files/module.
// The image is read through the runtime's own DiscImage reader; no emulator or external tool.
#include "disc/disc_fs.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::string utf8(const fs::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

static int run(const fs::path& image, const fs::path& out) {
    DiscImage::OpenError error = DiscImage::OpenError::None;
    std::string message;
    const auto disc = DiscImage::FileSystem::Open(image, &error, &message);
    if (!disc) {
        std::cerr << utf8(image) << ": " << DiscImage::OpenErrorName(error) << ": " << message << '\n';
        return 1;
    }
    if (disc->GameId() != "RSBE01") {
        std::cerr << utf8(image) << ": not Super Smash Bros. Brawl (RSBE01)\n";
        return 1;
    }
    const auto write = [&](const DiscImage::DiscFile& file, const fs::path& path) {
        std::vector<uint8_t> bytes;
        if (!disc->ReadAll(file, bytes)) {
            std::cerr << "cannot read " << file.path << '\n';
            return false;
        }
        const fs::path destination = out / path;
        std::error_code ec;
        fs::create_directories(destination.parent_path(), ec);
        std::ofstream stream(destination, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        stream.close();
        if (!stream) {
            std::cerr << "cannot write " << utf8(destination) << '\n';
            return false;
        }
        return true;
    };
    const DiscImage::DiscFile* dol = disc->Find("sys/main.dol");
    if (dol == nullptr) {
        std::cerr << "no sys/main.dol\n";
        return 1;
    }
    if (!write(*dol, "sys/main.dol")) return 1;
    bool modules = false;
    for (const DiscImage::DiscFile& file : disc->Files()) {
        std::string path = file.path;
        std::transform(path.begin(), path.end(), path.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (path.rfind("files/module/", 0) == 0) {
            if (!write(file, fs::path("files/module") / fs::path(file.path).filename())) return 1;
            modules = true;
        }
    }
    if (!modules) {
        std::cerr << "no files/module\n";
        return 1;
    }
    return 0;
}

#if defined(_WIN32)
int wmain(int argc, wchar_t** argv) {
    if (argc != 3) {
        std::cerr << "usage: disc-extract-code IMAGE OUTPUT_DIRECTORY\n";
        return 2;
    }
    return run(argv[1], argv[2]);
}
#else
int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: disc-extract-code IMAGE OUTPUT_DIRECTORY\n";
        return 2;
    }
    return run(argv[1], argv[2]);
}
#endif
