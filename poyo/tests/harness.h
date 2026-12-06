// Poyo's test harness: no dependencies. A test is a function registered by TEST(name); CHECK* report and continue,
// REQUIRE* report and end the test. The executable runs every test (or those whose name contains argv[1]) and
// returns nonzero if any failed.
#pragma once

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace poyo_test {

using Fn = void (*)();
struct Case {
    const char* name;
    Fn fn;
    Case* next;
};
void Register(Case* c);
void Fail(const char* file, int line, const char* expr, const char* detail);
bool CurrentFailed();
uint64_t Seed();  // POYO_TEST_SEED or a fixed default: random tests are reproducible

inline uint64_t EnvU64(const char* name, uint64_t fallback) {
    const char* s = std::getenv(name);
    return s && *s ? std::strtoull(s, nullptr, 0) : fallback;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t Next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint32_t U32() { return static_cast<uint32_t>(Next() >> 32); }
    uint32_t Below(uint32_t n) { return U32() % n; }
    bool Chance(uint32_t pct) { return Below(100) < pct; }
};

struct Registrar {
    explicit Registrar(Case* c) { Register(c); }
};

struct AbortTest {};

}  // namespace poyo_test

#define POYO_CAT2(a, b) a##b
#define POYO_CAT(a, b) POYO_CAT2(a, b)
#define TEST(name)                                                                              \
    static void POYO_CAT(poyo_test_fn_, name)();                                                \
    static ::poyo_test::Case POYO_CAT(poyo_test_case_, name){#name, &POYO_CAT(poyo_test_fn_, name), nullptr}; \
    static ::poyo_test::Registrar POYO_CAT(poyo_test_reg_, name){&POYO_CAT(poyo_test_case_, name)};          \
    static void POYO_CAT(poyo_test_fn_, name)()

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (!(expr)) ::poyo_test::Fail(__FILE__, __LINE__, #expr, nullptr);      \
    } while (0)

#define REQUIRE(expr)                                                            \
    do {                                                                         \
        if (!(expr)) {                                                           \
            ::poyo_test::Fail(__FILE__, __LINE__, #expr, nullptr);               \
            return;                                                              \
        }                                                                        \
    } while (0)

// Integer equality with both values printed (as unsigned 64-bit hex).
#define CHECK_EQ(a, b)                                                                                   \
    do {                                                                                                 \
        const auto poyo_a_ = (a);                                                                        \
        const auto poyo_b_ = (b);                                                                        \
        if (!(poyo_a_ == poyo_b_)) {                                                                     \
            char poyo_buf_[96];                                                                          \
            std::snprintf(poyo_buf_, sizeof poyo_buf_, "0x%" PRIx64 " != 0x%" PRIx64,                   \
                          static_cast<uint64_t>(poyo_a_), static_cast<uint64_t>(poyo_b_));               \
            ::poyo_test::Fail(__FILE__, __LINE__, #a " == " #b, poyo_buf_);                              \
        }                                                                                                \
    } while (0)

#define CHECK_MSG(expr, ...)                                                     \
    do {                                                                         \
        if (!(expr)) {                                                           \
            char poyo_buf_[512];                                                 \
            std::snprintf(poyo_buf_, sizeof poyo_buf_, __VA_ARGS__);             \
            ::poyo_test::Fail(__FILE__, __LINE__, #expr, poyo_buf_);             \
        }                                                                        \
    } while (0)
