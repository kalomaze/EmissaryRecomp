// Helpers shared by the mem tests: a deterministic RNG and "does this access fault" probes (POSIX: in a forked child;
// elsewhere unsupported).
#pragma once

#include "harness.h"

#include <cstdint>

#if !defined(_WIN32)
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <csignal>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#endif

namespace mem_test {

using Rng = poyo_test::Rng;

enum class Probe { Ok, Faulted, Unsupported };

// Runs fn() in a forked child: Faulted if it died of SIGSEGV / SIGBUS, Ok if it exited normally.
template <typename F>
Probe RunsWithoutFault(F&& fn) {
#if defined(_WIN32)
    (void)fn;
    return Probe::Unsupported;
#else
    const pid_t pid = fork();
    if (pid < 0) return Probe::Unsupported;
    if (pid == 0) {
        // Die of the signal itself: no sanitizer report, no core file (qemu-user writes a guest core unless
        // RLIMIT_CORE is 0; the host's core handler skips non-dumpable processes).
        const struct rlimit noCore = {0, 0};
        setrlimit(RLIMIT_CORE, &noCore);
#if defined(__linux__)
        prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
#endif
        struct sigaction dfl = {};
        dfl.sa_handler = SIG_DFL;
        sigaction(SIGSEGV, &dfl, nullptr);
        sigaction(SIGBUS, &dfl, nullptr);
        fn();
        _exit(0);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) return Probe::Unsupported;
    if (WIFSIGNALED(status) && (WTERMSIG(status) == SIGSEGV || WTERMSIG(status) == SIGBUS)) return Probe::Faulted;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0 ? Probe::Ok : Probe::Unsupported;
#endif
}

}  // namespace mem_test
