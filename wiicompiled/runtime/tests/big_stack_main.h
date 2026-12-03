// big_stack_main.h - MKW_TEST_MAIN: a test's main, run on a thread with the stack the game's thread has where guest
// fibers need one.
//
// On Android, HostContext carves guest fiber stacks out of the calling thread's own stack (host_context.cpp: ART treats
// a stack pointer outside the Java thread's bounds as an overflow), and the app's SDL thread is made with 512 MB for it.
// A test executable's main thread has a few MB, too little for that arena, so there the test body runs on a thread of
// its own with a large stack. Elsewhere MKW_TEST_MAIN is plain main().
#pragma once

#if defined(__ANDROID__)
#include <pthread.h>

namespace mkw_test {
inline int (*g_body)() = nullptr;
inline int g_result = 1;
inline void* RunBody(void*) {
    g_result = g_body();
    return nullptr;
}
inline int RunOnBigStack(int (*body)()) {
    g_body = body;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, size_t{256} << 20);
    pthread_t thread;
    if (pthread_create(&thread, &attr, RunBody, nullptr) != 0) return 1;
    pthread_join(thread, nullptr);
    pthread_attr_destroy(&attr);
    return g_result;
}
}  // namespace mkw_test

#define MKW_TEST_MAIN                                                         \
    static int MkwTestMain();                                                 \
    int main() { return mkw_test::RunOnBigStack(MkwTestMain); }               \
    static int MkwTestMain()
#else
#define MKW_TEST_MAIN int main()
#endif
