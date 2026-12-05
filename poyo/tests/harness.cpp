#include "harness.h"

#include <cstdlib>

namespace poyo_test {
namespace {
Case* g_head = nullptr;
Case** g_tail = &g_head;
bool g_failed = false;
int g_failures = 0;
}  // namespace

void Register(Case* c) {
    *g_tail = c;
    g_tail = &c->next;
}

void Fail(const char* file, int line, const char* expr, const char* detail) {
    g_failed = true;
    if (++g_failures <= 200)
        std::fprintf(stderr, "%s:%d: CHECK failed: %s%s%s\n", file, line, expr, detail ? "  -- " : "",
                     detail ? detail : "");
}

bool CurrentFailed() { return g_failed; }

uint64_t Seed() {
    const char* s = std::getenv("POYO_TEST_SEED");
    return s ? std::strtoull(s, nullptr, 0) : 0x9E3779B97F4A7C15ull;
}

}  // namespace poyo_test

int main(int argc, char** argv) {
    using namespace poyo_test;
    const char* filter = argc > 1 ? argv[1] : nullptr;
    int run = 0, failed = 0;
    for (Case* c = g_head; c; c = c->next) {
        if (filter && !std::strstr(c->name, filter)) continue;
        g_failed = false;
        c->fn();
        ++run;
        if (g_failed) {
            ++failed;
            std::fprintf(stderr, "[FAIL] %s\n", c->name);
        }
    }
    std::fprintf(stderr, "%d tests, %d failed\n", run, failed);
    return failed ? 1 : 0;
}
