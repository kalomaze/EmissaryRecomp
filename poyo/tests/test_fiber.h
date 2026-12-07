// Cross-platform host fiber helper for runtime fiber tests (Win32 Fibers, glibc ucontext, AArch64 inline asm,
// with ASan and TSan fiber annotations). Include in at most one translation unit per test executable.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__GLIBC__)
#include <ucontext.h>
#endif

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define POYO_TEST_FIBER_ASAN 1
#endif
#if __has_feature(thread_sanitizer)
#define POYO_TEST_FIBER_TSAN 1
#endif
#endif
#if defined(POYO_TEST_FIBER_ASAN)
#include <sanitizer/common_interface_defs.h>
#endif
#if defined(POYO_TEST_FIBER_TSAN)
#include <sanitizer/tsan_interface.h>
#endif

#if !defined(_WIN32) && !defined(__GLIBC__)
#if defined(__aarch64__)
extern "C" void poyo_test_fiber_switch(void** saveSp, void* loadSp);
extern "C" void poyo_test_fiber_entry();
#if defined(__APPLE__)
#define POYO_TEST_FIBER_SYM(s) "_" #s
#define POYO_TEST_FIBER_TYPE(s)
#else
#define POYO_TEST_FIBER_SYM(s) #s
#define POYO_TEST_FIBER_TYPE(s) ".type " #s ", %function\n"
#endif
asm(
    ".text\n"
    ".balign 16\n"
    ".global " POYO_TEST_FIBER_SYM(poyo_test_fiber_switch) "\n"
    POYO_TEST_FIBER_TYPE(poyo_test_fiber_switch)
    POYO_TEST_FIBER_SYM(poyo_test_fiber_switch) ":\n"
    "    sub sp, sp, #160\n"
    "    stp x19, x20, [sp, #0]\n"
    "    stp x21, x22, [sp, #16]\n"
    "    stp x23, x24, [sp, #32]\n"
    "    stp x25, x26, [sp, #48]\n"
    "    stp x27, x28, [sp, #64]\n"
    "    stp x29, x30, [sp, #80]\n"
    "    stp d8, d9, [sp, #96]\n"
    "    stp d10, d11, [sp, #112]\n"
    "    stp d12, d13, [sp, #128]\n"
    "    stp d14, d15, [sp, #144]\n"
    "    mov x2, sp\n"
    "    str x2, [x0]\n"
    "    mov sp, x1\n"
    "    ldp x19, x20, [sp, #0]\n"
    "    ldp x21, x22, [sp, #16]\n"
    "    ldp x23, x24, [sp, #32]\n"
    "    ldp x25, x26, [sp, #48]\n"
    "    ldp x27, x28, [sp, #64]\n"
    "    ldp x29, x30, [sp, #80]\n"
    "    ldp d8, d9, [sp, #96]\n"
    "    ldp d10, d11, [sp, #112]\n"
    "    ldp d12, d13, [sp, #128]\n"
    "    ldp d14, d15, [sp, #144]\n"
    "    add sp, sp, #160\n"
    "    ret\n"
    ".global " POYO_TEST_FIBER_SYM(poyo_test_fiber_entry) "\n"
    POYO_TEST_FIBER_TYPE(poyo_test_fiber_entry)
    POYO_TEST_FIBER_SYM(poyo_test_fiber_entry) ":\n"
    "    mov x0, x20\n"
    "    blr x19\n"
    "    brk #0\n"
);
#undef POYO_TEST_FIBER_SYM
#undef POYO_TEST_FIBER_TYPE
#define POYO_TEST_FIBER_ASM 1
#else
#error "no fiber implementation for this host"
#endif
#endif

namespace poyo_test {

struct Fiber {
#if defined(_WIN32)
    void* handle = nullptr;
#elif defined(POYO_TEST_FIBER_ASM)
    void* sp = nullptr;
#else
    ucontext_t ctx;
#endif
    void (*fn)(void*) = nullptr;
    void* arg = nullptr;
    std::unique_ptr<uint8_t[]> stack;
    size_t stackBytes = 0;
#if defined(POYO_TEST_FIBER_ASAN)
    void* fake = nullptr;
    const void* bottom = nullptr;
    size_t size = 0;
#endif
#if defined(POYO_TEST_FIBER_TSAN)
    void* tsan = nullptr;
#endif
};

inline Fiber* g_curFiber = nullptr;
inline Fiber* g_prevFiber = nullptr;

#if defined(_WIN32)
inline void WINAPI FiberMain(void* p) {
    Fiber* f = static_cast<Fiber*>(p);
    f->fn(f->arg);
    std::abort();
}
#elif !defined(POYO_TEST_FIBER_ASM)
inline void FiberMain(unsigned lo, unsigned hi) {
    Fiber* f = reinterpret_cast<Fiber*>((static_cast<uintptr_t>(hi) << 32) | lo);
#if defined(POYO_TEST_FIBER_ASAN)
    __sanitizer_finish_switch_fiber(nullptr, &g_prevFiber->bottom, &g_prevFiber->size);
#endif
    f->fn(f->arg);
    std::abort();
}
#else
inline void FiberMainAsm(void* p) {
    Fiber* f = static_cast<Fiber*>(p);
    f->fn(f->arg);
    std::abort();
}
#endif

inline void InitMainFiber(Fiber& f) {
#if defined(_WIN32)
    f.handle = ConvertThreadToFiber(nullptr);
    if (!f.handle) f.handle = GetCurrentFiber();
#endif
#if defined(POYO_TEST_FIBER_TSAN)
    f.tsan = __tsan_get_current_fiber();
#endif
    g_curFiber = &f;
}

inline void MakeFiber(Fiber& f, void (*fn)(void*), void* arg, size_t stackBytes = 4u << 20) {
    f.fn = fn;
    f.arg = arg;
    f.stackBytes = stackBytes;
#if defined(_WIN32)
    f.handle = CreateFiber(stackBytes, &FiberMain, &f);
#else
    f.stack.reset(new uint8_t[stackBytes]);
#if defined(POYO_TEST_FIBER_ASM)
    uintptr_t top = (reinterpret_cast<uintptr_t>(f.stack.get()) + stackBytes) & ~uintptr_t{15};
    top -= 160;
    auto* frame = reinterpret_cast<uint64_t*>(top);
    std::memset(frame, 0, 160);
    frame[0] = reinterpret_cast<uint64_t>(&FiberMainAsm);
    frame[1] = reinterpret_cast<uint64_t>(&f);
    frame[11] = reinterpret_cast<uint64_t>(&poyo_test_fiber_entry);
    f.sp = reinterpret_cast<void*>(top);
#else
    getcontext(&f.ctx);
    f.ctx.uc_stack.ss_sp = f.stack.get();
    f.ctx.uc_stack.ss_size = stackBytes;
    f.ctx.uc_link = nullptr;
    const uintptr_t p = reinterpret_cast<uintptr_t>(&f);
    makecontext(&f.ctx, reinterpret_cast<void (*)()>(&FiberMain), 2, static_cast<unsigned>(p),
                static_cast<unsigned>(p >> 32));
#endif
#endif
#if defined(POYO_TEST_FIBER_ASAN)
    f.bottom = f.stack.get();
    f.size = stackBytes;
#endif
#if defined(POYO_TEST_FIBER_TSAN)
    f.tsan = __tsan_create_fiber(0);
#endif
}

inline void DestroyFiber(Fiber& f) {
#if defined(_WIN32)
    if (f.handle) DeleteFiber(f.handle);
    f.handle = nullptr;
#endif
#if defined(POYO_TEST_FIBER_TSAN)
    if (f.tsan) __tsan_destroy_fiber(f.tsan);
    f.tsan = nullptr;
#endif
}

inline void SwitchFiber(Fiber& to) {
    Fiber* from = g_curFiber;
    g_curFiber = &to;
    g_prevFiber = from;
#if defined(POYO_TEST_FIBER_TSAN)
    __tsan_switch_to_fiber(to.tsan, 0);
#endif
#if defined(POYO_TEST_FIBER_ASAN)
    __sanitizer_start_switch_fiber(&from->fake, to.bottom, to.size);
#endif
#if defined(_WIN32)
    SwitchToFiber(to.handle);
#elif defined(POYO_TEST_FIBER_ASM)
    poyo_test_fiber_switch(&from->sp, to.sp);
#else
    swapcontext(&from->ctx, &to.ctx);
#endif
#if defined(POYO_TEST_FIBER_ASAN)
    Fiber* by = g_prevFiber;
    __sanitizer_finish_switch_fiber(from->fake, &by->bottom, &by->size);
#endif
}

}  // namespace poyo_test
