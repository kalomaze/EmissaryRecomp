#include "game_restart.h"

#include "runtime_log.h"
#include "platform/host_platform.h"

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if !defined(_WIN32) && !defined(__ANDROID__)
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__) && __has_include(<linux/close_range.h>)
#include <linux/close_range.h>
#include <sys/syscall.h>
#endif
void RuntimeShutdownProcessTranscript();  // main.cpp
#endif

#if defined(__ANDROID__)
namespace AndroidBridge {
bool RestartGame();
}
#endif

namespace SdCard { void Shutdown(); }  // hle/storage/sd_card.h

namespace GameRestart {
namespace {

[[noreturn]] void RestartProcess() {
#if !defined(__ANDROID__)
    const auto exe = RuntimePlatform::ExecutablePath();
    if (!exe) {
        RT_LOGF(RT_TAG_RUNTIME, "restart: could not resolve the executable for restart\n");
        std::_Exit(EXIT_FAILURE);
    }
#endif
#if defined(_WIN32)
    std::wstring command = L"\"" + exe->native() + L"\"";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (CreateProcessW(exe->c_str(), command.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    } else {
        RT_LOGF(RT_TAG_RUNTIME, "restart: could not start the game again (error %lu)\n", GetLastError());
        std::_Exit(EXIT_FAILURE);
    }
    TerminateProcess(GetCurrentProcess(), 0);
#elif defined(__ANDROID__)
    if (!AndroidBridge::RestartGame()) {
        RT_LOGF(RT_TAG_RUNTIME, "restart: Android activity restart failed\n");
        std::_Exit(EXIT_FAILURE);
    }
#else
    // Restore console output before replacing this process.
    RuntimeShutdownProcessTranscript();
    bool descriptorsReady = false;
#if defined(SYS_close_range) && defined(CLOSE_RANGE_UNSHARE) && defined(CLOSE_RANGE_CLOEXEC)
    // Isolate this thread's descriptor table so concurrent opens cannot leak through exec.
    if (syscall(SYS_close_range, 3u, ~0u, CLOSE_RANGE_UNSHARE | CLOSE_RANGE_CLOEXEC) == 0) {
        descriptorsReady = true;
    } else if (errno != ENOSYS && errno != EINVAL) {
        RT_LOGF(RT_TAG_RUNTIME, "restart: could not isolate restart descriptors: %s\n", std::strerror(errno));
        std::_Exit(EXIT_FAILURE);
    }
#endif
    if (!descriptorsReady) {
        // Older kernels and other POSIX hosts: use the reported limit, not a guessed cutoff.
        // This scan still requires quiescent descriptor creation and an unchanged descriptor limit.
        const long descriptorLimit = sysconf(_SC_OPEN_MAX);
        if (descriptorLimit < 0) {
            RT_LOGF(RT_TAG_RUNTIME, "restart: could not determine descriptor limit for restart\n");
            std::_Exit(EXIT_FAILURE);
        }
        for (int64_t fd = 3; fd < descriptorLimit && fd <= INT_MAX; ++fd) {
            const int flags = fcntl(static_cast<int>(fd), F_GETFD);
            if (flags < 0 && errno == EBADF) continue;
            if (flags < 0 && errno == EINTR) { --fd; continue; }
            if (flags >= 0 && ((flags & FD_CLOEXEC) != 0 ||
                              fcntl(static_cast<int>(fd), F_SETFD, flags | FD_CLOEXEC) == 0)) continue;
            if (errno == EBADF) continue;  // Another thread closed it between calls.
            if (errno == EINTR) { --fd; continue; }
            RT_LOGF(RT_TAG_RUNTIME, "restart: could not mark descriptor %lld close-on-exec: %s\n",
                    static_cast<long long>(fd), std::strerror(errno));
            std::_Exit(EXIT_FAILURE);
        }
    }
    char* argv[] = {const_cast<char*>(exe->c_str()), nullptr};
    execv(exe->c_str(), argv);
    RT_LOGF(RT_TAG_RUNTIME, "restart: could not start the game again: %s\n", std::strerror(errno));
    std::_Exit(EXIT_FAILURE);
#endif
    std::_Exit(0);
}

} // namespace

void Restart() {
    SdCard::Shutdown();  // what the game wrote on the SD card goes back into UserData/SD first
    RestartProcess();
}

} // namespace GameRestart
