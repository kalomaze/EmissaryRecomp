#include "base/base.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

namespace poyo {

void Fatal(const char* fmt, ...) noexcept {
    std::va_list args;
    va_start(args, fmt);
    std::fputs("[poyo] fatal: ", stderr);
    std::vfprintf(stderr, fmt, args);
    std::fputc('\n', stderr);
    va_end(args);
    std::fflush(stderr);
    std::abort();
}

}  // namespace poyo
