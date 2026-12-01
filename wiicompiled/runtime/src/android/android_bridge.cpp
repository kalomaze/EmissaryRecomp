// Android activity restart hook for the game restart (game_restart.cpp).
#if defined(__ANDROID__)

#include <SDL3/SDL_system.h>
#include <jni.h>

#include <chrono>
#include <thread>

namespace AndroidBridge {

// Restart the game: ask the activity to start it again in a fresh process (GameActivity
// .restartForSession), then park this thread until Android ends the process.
bool RestartGame() {
    auto* env = static_cast<JNIEnv*>(SDL_GetAndroidJNIEnv());
    if (env == nullptr) return false;
    auto activity = static_cast<jobject>(SDL_GetAndroidActivity());
    if (activity == nullptr) {
        if (env->ExceptionCheck()) env->ExceptionDescribe();
        return false;
    }
    jclass type = env->GetObjectClass(activity);
    jmethodID restart = type != nullptr ? env->GetMethodID(type, "restartForSession", "()V") : nullptr;
    if (restart != nullptr) env->CallVoidMethod(activity, restart);
    if (type != nullptr) env->DeleteLocalRef(type);
    env->DeleteLocalRef(activity);
    if (env->ExceptionCheck()) {
        env->ExceptionDescribe();
        return false;
    }
    if (restart == nullptr) return false;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
}

} // namespace AndroidBridge

#endif // __ANDROID__
