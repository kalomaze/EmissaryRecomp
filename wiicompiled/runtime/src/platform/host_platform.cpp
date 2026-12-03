#include "platform/host_platform.h"

#include <cstdlib>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shlobj.h>
#else
#include <unistd.h>
#endif

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <pwd.h>
#endif

#if defined(__ANDROID__)
#include <fstream>
#include <string>
#endif

namespace RuntimePlatform {

#if defined(__ANDROID__)
namespace {
// The app's directories when WIICOMPILED_RUNTIME_DIR / WIICOMPILED_DATA_DIR don't reach this
// library: under a native bridge (an arm64 build on an x86_64 device, through Android's ARM
// translation) the translated code has its own copy of the environment, which the activity's
// Os.setenv never changes. The package name (the process name, /proc/self/cmdline) gives the same
// directories Context.getFilesDir() and getExternalFilesDir(null) return for user 0.
std::string AndroidPackageName() {
    std::ifstream cmdline("/proc/self/cmdline", std::ios::binary);
    std::string name;
    std::getline(cmdline, name, '\0');
    if (const auto colon = name.find(':'); colon != std::string::npos) {
        name.resize(colon);  // a ":process" suffix
    }
    return name;
}

std::filesystem::path AndroidAppDirectory(const char* variable, bool external) {
    if (const char* directory = std::getenv(variable); directory && *directory) {
        return std::filesystem::path(directory);
    }
    const std::string package = AndroidPackageName();
    if (package.empty()) {
        return {};
    }
    const std::filesystem::path internal = std::filesystem::path("/data/user/0") / package / "files";
    if (!external) {
        return internal / "runtime";
    }
    // The app keeps its data in internal storage (files/data) once that folder exists: what
    // tools/android/device.ps1 fills over `adb exec-in run-as` on a phone without root, where files
    // adb pushes to the external folder stay the shell's (GameActivity.dataDir, the same rule).
    std::error_code ec;
    if (std::filesystem::is_directory(internal / "data", ec)) {
        return internal / "data";
    }
    return std::filesystem::path("/storage/emulated/0/Android/data") / package / "files";
}
}  // namespace
#endif

std::optional<std::filesystem::path> ExecutablePath() noexcept {
#if defined(_WIN32)
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0) {
            return std::nullopt;
        }
        if (length < buffer.size() - 1) {
            buffer.resize(length);
            return std::filesystem::path(buffer);
        }
        buffer.resize(buffer.size() * 2);
    }
#elif defined(__APPLE__)
    uint32_t size = 0;
    if (_NSGetExecutablePath(nullptr, &size) != -1 || size == 0) {
        return std::nullopt;
    }
    std::string path(size, '\0');
    if (_NSGetExecutablePath(path.data(), &size) != 0) {
        return std::nullopt;
    }
    path.resize(std::char_traits<char>::length(path.c_str()));
    std::error_code ec;
    const auto resolved = std::filesystem::weakly_canonical(path, ec);
    return ec ? std::filesystem::path(path) : resolved;
#elif defined(__ANDROID__)
    return std::nullopt;  // The game is a library inside an APK.
#elif defined(__linux__)
    // readlink does not NUL-terminate and may truncate; grow until the path fits.
    std::string buffer(256, '\0');
    for (;;) {
        const ssize_t length = readlink("/proc/self/exe", buffer.data(), buffer.size());
        if (length < 0) {
            return std::nullopt;
        }
        if (static_cast<size_t>(length) < buffer.size()) {
            buffer.resize(static_cast<size_t>(length));
            return std::filesystem::path(buffer);
        }
        buffer.resize(buffer.size() * 2);
    }
#else
    return std::nullopt;
#endif
}

std::optional<std::filesystem::path> ExecutableDirectory() noexcept {
#if defined(__SWITCH__)
    // An NRO has no directory of its own to read from: the files a desktop build keeps beside its
    // executable (DSP ROM, pipeline cache, Wii bootstrap NAND, CA bundle) go in the game's SD card
    // folder, with its Config.toml.
    return std::filesystem::path("sdmc:/WiiCompiled");
#elif defined(__ANDROID__)
    // The game is a library inside an APK, so there is no executable directory. The app unpacks
    // the files a desktop build keeps beside its executable (DSP ROM, pipeline cache, Wii
    // bootstrap NAND, CA bundle) and names that directory before SDL starts the game.
    if (auto directory = AndroidAppDirectory("WIICOMPILED_RUNTIME_DIR", false); !directory.empty()) {
        return directory;
    }
    return std::nullopt;
#else
    if (const auto executable = ExecutablePath()) {
#if defined(__APPLE__)
        // A macOS app's program is <X>.app/Contents/MacOS/<name> (Brawl Online's releases ship Emissary.app, so the
        // Dock, the menu bar and Cmd-Tab name and show the game): its files (DSP ROM, Sys/, the Wii bootstrap NAND,
        // portable.txt) are beside the bundle, as they are beside the program on Windows and Linux.
        const std::filesystem::path macos = executable->parent_path();
        const std::filesystem::path contents = macos.parent_path();
        if (macos.filename() == "MacOS" && contents.filename() == "Contents" &&
            contents.parent_path().extension() == ".app") {
            return contents.parent_path().parent_path();
        }
#endif
        return executable->parent_path();
    }
    return std::nullopt;
#endif
}

std::filesystem::path ApplicationDataDirectory(std::string_view applicationName) {
#if defined(_WIN32)
    PWSTR rawPath = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, KF_FLAG_CREATE, nullptr, &rawPath)) && rawPath) {
        const std::filesystem::path directory = std::filesystem::path(rawPath) / applicationName;
        CoTaskMemFree(rawPath);
        return directory;
    }
#elif defined(__APPLE__)
    if (const char* home = std::getenv("HOME"); home && *home) {
        return std::filesystem::path(home) / "Library" / "Application Support" / applicationName;
    }
    if (const passwd* user = getpwuid(getuid()); user && user->pw_dir && *user->pw_dir) {
        return std::filesystem::path(user->pw_dir) / "Library" / "Application Support" / applicationName;
    }
#elif defined(__ANDROID__)
    // The app's own storage (its external files directory, which a PC can reach over USB) already
    // belongs to this game alone, so it is used as-is rather than gaining an application subfolder.
    (void)applicationName;
    if (auto directory = AndroidAppDirectory("WIICOMPILED_DATA_DIR", true); !directory.empty()) {
        return directory;
    }
#else
    if (const char* xdgDataHome = std::getenv("XDG_DATA_HOME"); xdgDataHome && *xdgDataHome) {
        return std::filesystem::path(xdgDataHome) / applicationName;
    }
    if (const char* home = std::getenv("HOME"); home && *home) {
        return std::filesystem::path(home) / ".local" / "share" / applicationName;
    }
#endif
    return std::filesystem::current_path() / applicationName;
}

std::filesystem::path LogDirectory(std::string_view applicationName) {
    return ApplicationDataDirectory(applicationName) / "Logs";
}

uint64_t CurrentProcessId() noexcept {
#if defined(_WIN32)
    return static_cast<uint64_t>(::GetCurrentProcessId());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

} // namespace RuntimePlatform
