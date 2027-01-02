# Source-level fixes applied to the vendored SDL3 tree before it is built.
#
# Each patch is an exact string replacement, checked and idempotent: a tree that
# already carries the fix is left alone, a tree where the anchor text is missing
# (a different SDL version) stops the configure with a clear message instead of
# silently building without the fix.
#
# Used two ways:
#   - included by AuroraSDL3Provider.cmake, which calls aurora_sdl3_apply_patches()
#     on a pre-provided source tree (FETCHCONTENT_SOURCE_DIR_SDL);
#   - run as `cmake -DSDL_SOURCE_DIR=<dir> -P AuroraSDL3Patches.cmake` from the
#     FetchContent PATCH_COMMAND for a freshly extracted tarball.

function(_aurora_sdl3_replace file description old new)
  file(READ "${file}" _content)
  string(FIND "${_content}" "${new}" _already)
  if (NOT _already EQUAL -1)
    return()
  endif ()
  string(FIND "${_content}" "${old}" _anchor)
  if (_anchor EQUAL -1)
    message(FATAL_ERROR "aurora: SDL3 patch '${description}' does not apply to ${file}; "
      "the vendored SDL version changed, review AuroraSDL3Patches.cmake")
  endif ()
  string(REPLACE "${old}" "${new}" _content "${_content}")
  file(WRITE "${file}" "${_content}")
  message(STATUS "aurora: SDL3 patch applied: ${description}")
endfunction()

# A change to a patch below for a tree an earlier version of it patched (the build folders keep their patched source:
# AuroraSDL3Provider.cmake applies the patches to it again at each configure, and each is skipped where its new text
# is). Done where the earlier version's text is, nothing elsewhere: a fresh tree gets the change from the patch itself.
function(_aurora_sdl3_update file description old new)
  file(READ "${file}" _content)
  string(FIND "${_content}" "${new}" _already)
  string(FIND "${_content}" "${old}" _anchor)
  if (NOT _already EQUAL -1 OR _anchor EQUAL -1)
    return()
  endif ()
  string(REPLACE "${old}" "${new}" _content "${_content}")
  file(WRITE "${file}" "${_content}")
  message(STATUS "aurora: SDL3 patch updated: ${description}")
endfunction()

function(aurora_sdl3_apply_patches sdl_source_dir)
  set(_wii "${sdl_source_dir}/src/joystick/hidapi/SDL_hidapi_wii.c")
  if (NOT EXISTS "${_wii}")
    message(FATAL_ERROR "aurora: SDL3 source tree at ${sdl_source_dir} has no SDL_hidapi_wii.c")
  endif ()

  # Wii Remote: rebuild the joystick in place after an extension change.
  #
  # When a Nunchuk or Classic Controller is plugged in or pulled out, the driver
  # flags the joystick as disconnected so it can come back with the new name and
  # capabilities. But the HID device stays open, and HIDAPI only removes a
  # joystick-less device once its handle is closed, so nothing ever re-creates
  # the joystick: the remote is gone for good until the application toggles the
  # driver hint (which closes and re-opens the Bluetooth HID handle, something
  # some Windows Bluetooth stacks answer by dropping the link). Instead, when the
  # device has no joystick, probe the extension again (two bounded attempts, at
  # most once a second) and connect a new joystick on the still-open handle.
  _aurora_sdl3_replace("${_wii}" "Wii Remote in-place reconnect (context field)"
[==[    Uint64 m_ulNextMotionPlusCheck;
    bool m_bDisconnected;
]==]
[==[    Uint64 m_ulNextMotionPlusCheck;
    bool m_bDisconnected;
    Uint64 m_ulNextReconnect; /* WiiCompiled: see HIDAPI_DriverWii_UpdateDevice */
]==])
  _aurora_sdl3_replace("${_wii}" "Wii Remote in-place reconnect (bounded extension probe)"
[==[static EWiiExtensionControllerType ReadExtensionControllerType(SDL_HIDAPI_Device *device)
{
    SDL_DriverWii_Context *ctx = (SDL_DriverWii_Context *)device->context;
    EWiiExtensionControllerType eExtensionControllerType = k_eWiiExtensionControllerType_Unknown;
    const int MAX_ATTEMPTS = 20;
    int attempts = 0;
]==]
[==[static EWiiExtensionControllerType ReadExtensionControllerTypeAttempts(SDL_HIDAPI_Device *device, int MAX_ATTEMPTS)
{
    SDL_DriverWii_Context *ctx = (SDL_DriverWii_Context *)device->context;
    EWiiExtensionControllerType eExtensionControllerType = k_eWiiExtensionControllerType_Unknown;
    int attempts = 0;
]==])
  _aurora_sdl3_replace("${_wii}" "Wii Remote in-place reconnect (probe wrapper)"
[==[static void UpdateDeviceIdentity(SDL_HIDAPI_Device *device)
{
]==]
[==[static EWiiExtensionControllerType ReadExtensionControllerType(SDL_HIDAPI_Device *device)
{
    return ReadExtensionControllerTypeAttempts(device, 20);
}

static void UpdateDeviceIdentity(SDL_HIDAPI_Device *device)
{
]==])
  _aurora_sdl3_replace("${_wii}" "Wii Remote in-place reconnect (UpdateDevice)"
[==[    if (device->num_joysticks > 0) {
        joystick = SDL_GetJoystickFromID(device->joysticks[0]);
    } else {
        return false;
    }

    now = SDL_GetTicks();
]==]
[==[    if (device->num_joysticks > 0) {
        joystick = SDL_GetJoystickFromID(device->joysticks[0]);
    } else {
        /* WiiCompiled: the joystick was dropped (extension plugged or unplugged,
         * or a failed read) but the HID device is still open, and the device
         * list only removes a joystick-less device once its handle is closed.
         * Rebuild the joystick in place, so an extension change behaves like it
         * does on the console: the remote never goes away, it just changes
         * type. If the remote does not answer, keep the device and retry. */
        now = SDL_GetTicks();
        if (ctx->m_ulNextReconnect != 0 && now < ctx->m_ulNextReconnect) {
            return false;
        }
        ctx->m_ulNextReconnect = now + 1000;
        {
            EWiiExtensionControllerType type = ReadExtensionControllerTypeAttempts(device, 2);
            if (type == k_eWiiExtensionControllerType_Unknown) {
                return false;
            }
            ctx->m_bDisconnected = false;
            ctx->m_ulLastInput = now;
            ctx->m_ulNextReconnect = 0;
            ctx->m_eExtensionControllerType = type;
            UpdateDeviceIdentity(device);
            SDL_LogDebug(SDL_LOG_CATEGORY_INPUT, "HIDAPI Wii: Reconnected joystick as %s", device->name);
            return HIDAPI_JoystickConnected(device, NULL);
        }
    }

    now = SDL_GetTicks();
]==])

  # Horizon (libnx homebrew): newlib's pthreads and POSIX clocks. Every other subsystem falls
  # back to SDL's dummy driver; the runtime polls libnx's pads into a virtual gamepad itself.
  _aurora_sdl3_replace("${sdl_source_dir}/CMakeLists.txt" "Horizon platform"
[==[elseif(N3DS)
  sdl_glob_sources("${SDL3_SOURCE_DIR}/src/main/n3ds/*.c")
]==]
[==[elseif(NINTENDO_SWITCH)
  set(SDL_THREAD_PTHREAD 1)
  set(SDL_THREAD_PTHREAD_RECURSIVE_MUTEX 1)
  sdl_glob_sources("${SDL3_SOURCE_DIR}/src/thread/pthread/*.c")
  set(HAVE_SDL_THREADS TRUE)
  set(SDL_TIMER_UNIX 1)
  sdl_glob_sources("${SDL3_SOURCE_DIR}/src/timer/unix/*.c")
  set(HAVE_SDL_TIMERS TRUE)
  set(SDL_TIME_UNIX 1)
  sdl_glob_sources("${SDL3_SOURCE_DIR}/src/time/unix/*.c")
  set(HAVE_SDL_TIME TRUE)
  set(SDL_FSOPS_POSIX 1)
  sdl_sources("${SDL3_SOURCE_DIR}/src/filesystem/posix/SDL_sysfsops.c")
  set(HAVE_SDL_FSOPS TRUE)
  # Vulkan through the dummy video driver (src/video/dummy/SDL_horizonvulkan.c), which also builds SDL_GPU's Vulkan backend.
  set(SDL_VIDEO_VULKAN 1)
  set(HAVE_VULKAN TRUE)
  sdl_sources("${SDL3_SOURCE_DIR}/src/video/dummy/SDL_horizonvulkan.c")
elseif(N3DS)
  sdl_glob_sources("${SDL3_SOURCE_DIR}/src/main/n3ds/*.c")
]==])
  _aurora_sdl3_replace("${sdl_source_dir}/src/dynapi/SDL_dynapi.h" "Horizon: no dynamic API"
[==[#elif defined(SDL_PLATFORM_3DS)
#define SDL_DYNAMIC_API 0 // devkitARM doesn't support dynamic linking
]==]
[==[#elif defined(SDL_PLATFORM_3DS)
#define SDL_DYNAMIC_API 0 // devkitARM doesn't support dynamic linking
#elif defined(__SWITCH__)
#define SDL_DYNAMIC_API 0 // devkitA64 doesn't support dynamic linking
]==])
  # newlib's struct tm has no tm_gmtoff; Horizon's libc runs in UTC.
  _aurora_sdl3_replace("${sdl_source_dir}/src/time/unix/SDL_systime.c" "Horizon: no tm_gmtoff"
[==[#if (_POSIX_VERSION >= 202405L) || (!defined(sun) && !defined(__sun))
        dt->utc_offset = (int)tm->tm_gmtoff;]==]
[==[#if defined(__SWITCH__)
        dt->utc_offset = 0;
#elif (_POSIX_VERSION >= 202405L) || (!defined(sun) && !defined(__sun))
        dt->utc_offset = (int)tm->tm_gmtoff;]==])
  # Horizon: Vulkan for the dummy video driver, from cmake/sdl-horizon.
  file(COPY_FILE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/sdl-horizon/SDL_horizonvulkan.c"
       "${sdl_source_dir}/src/video/dummy/SDL_horizonvulkan.c" ONLY_IF_DIFFERENT)
  _aurora_sdl3_replace("${sdl_source_dir}/src/video/dummy/SDL_nullvideo.c" "Horizon: Vulkan on the dummy driver"
[==[    device->free = DUMMY_DeleteDevice;
]==]
[==[    device->free = DUMMY_DeleteDevice;
#if defined(__SWITCH__) && defined(SDL_VIDEO_VULKAN)
    {
        extern void HORIZON_SetupVulkan(SDL_VideoDevice *device);  // SDL_horizonvulkan.c
        HORIZON_SetupVulkan(device);
    }
#endif
]==])
  # Horizon: the dummy display is the VI layer, not a fake 1024x768 desktop. With the fake mode the window ends up
  # 1024x768 and the compositor stretches that 4:3 swapchain onto the 16:9 screen.
  _aurora_sdl3_replace("${sdl_source_dir}/src/video/dummy/SDL_nullvideo.c" "Horizon: display mode is the VI layer"
[==[    mode.w = 1024;
    mode.h = 768;
]==]
[==[    mode.w = 1024;
    mode.h = 768;
#if defined(__SWITCH__)
    {
        extern void HORIZON_DisplaySize(int *w, int *h);  // SDL_horizonvulkan.c
        HORIZON_DisplaySize(&mode.w, &mode.h);
    }
#endif
]==])
  # SDL_GPU skips Vulkan drivers that report no conformance version; on Horizon the one driver, Mesa NVK,
  # reports none, so that would leave no device at all.
  _aurora_sdl3_replace("${sdl_source_dir}/src/gpu/vulkan/SDL_gpu_vulkan.c" "Horizon: accept NVK"
[==[    if (!isConformant) {
        return 0;
    }
]==]
[==[#if !defined(__SWITCH__)
    if (!isConformant) {
        return 0;
    }
#else
    (void)isConformant;
#endif
]==])
  # The dummy filesystem's fallback would collide with the POSIX file operations' getcwd one.
  _aurora_sdl3_replace("${sdl_source_dir}/src/filesystem/dummy/SDL_sysfilesystem.c" "Horizon: POSIX current directory"
[==[char *SDL_SYS_GetCurrentDirectory(void)
{
    const char *base = SDL_GetBasePath();
    if (!base) {
        return NULL;
    }

    return SDL_strdup(base);
}
]==]
[==[#ifndef SDL_FSOPS_POSIX
char *SDL_SYS_GetCurrentDirectory(void)
{
    const char *base = SDL_GetBasePath();
    if (!base) {
        return NULL;
    }

    return SDL_strdup(base);
}
#endif
]==])
  # libnx's pthreads have no scheduling policies (newlib declares the functions; nothing defines them).
  _aurora_sdl3_replace("${sdl_source_dir}/src/thread/pthread/SDL_systhread.c" "Horizon: no pthread scheduling"
[==[bool SDL_SYS_SetThreadPriority(SDL_ThreadPriority priority)
{
#ifdef SDL_PLATFORM_RISCOS]==]
[==[bool SDL_SYS_SetThreadPriority(SDL_ThreadPriority priority)
{
#if defined(SDL_PLATFORM_RISCOS) || defined(__SWITCH__)]==])

  # Vulkan: no memory defragmentation while another thread records a command buffer.
  #
  # VULKAN_Submit defragments: it moves buffers and textures to new memory and re-points their containers, uniform
  # buffers included (uniformBufferForDefrag->buffer). It only skips allocations with pending transfers; render-pass
  # use pins nothing (VULKAN_INTERNAL_TrackBuffer counts the buffer, not its allocation). Aurora's presenter submits
  # (and so defragments) while its frame worker records the next frame on another command buffer, so the frame
  # worker can push uniforms or bind through a pointer that is being replaced (ThreadSanitizer: DefragmentMemory on
  # the presenter against PushUniformData, BindIndexBuffer, BindGraphicsDescriptorSets, FetchFramebuffer on the frame
  # worker). x86 sees the new buffer's fields before its pointer; ARM need not, which fits crashes seen only on the
  # Switch and on Apple-silicon Ryujinx (NULL in VULKAN_INTERNAL_AcquireUniformBufferFromPool). Count the command
  # buffers being recorded, gate new ones, and defragment only while the submitting one is the only one, from any
  # submit rather than only swapchain submits (those overlap recording most of the time, and allocations marked for
  # defrag stay out of service until it runs).
  set(_vk "${sdl_source_dir}/src/gpu/vulkan/SDL_gpu_vulkan.c")
  _aurora_sdl3_replace("${_vk}" "Vulkan defrag gate (renderer fields)"
[==[    // We don't want transfer commands to block each other,
    // but we want all transfers to block during defrag.
    SDL_RWLock *defragLock;
]==]
[==[    // We don't want transfer commands to block each other,
    // but we want all transfers to block during defrag.
    SDL_RWLock *defragLock;

    // WiiCompiled: command buffers acquired and not yet submitted or cancelled, and the gate VULKAN_Submit holds
    // while it defragments so that none starts meanwhile (see its defragmentation).
    SDL_Mutex *defragGate;
    SDL_AtomicInt recordingCommandBuffers;
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan defrag gate (create)"
[==[    renderer->acquireCommandBufferLock = SDL_CreateMutex();
]==]
[==[    renderer->acquireCommandBufferLock = SDL_CreateMutex();
    renderer->defragGate = SDL_CreateMutex();
    SDL_SetAtomicInt(&renderer->recordingCommandBuffers, 0);
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan defrag gate (destroy)"
[==[    SDL_DestroyMutex(renderer->acquireCommandBufferLock);
]==]
[==[    SDL_DestroyMutex(renderer->acquireCommandBufferLock);
    SDL_DestroyMutex(renderer->defragGate);
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan defrag gate (acquire)"
[==[    SDL_UnlockMutex(renderer->acquireCommandBufferLock);

    commandBuffer->descriptorSetCache = descriptorSetCache;
]==]
[==[    SDL_UnlockMutex(renderer->acquireCommandBufferLock);

    // WiiCompiled: recording from here until submitted or cancelled; never starts while a submit defragments.
    SDL_LockMutex(renderer->defragGate);
    (void)SDL_AtomicIncRef(&renderer->recordingCommandBuffers);
    SDL_UnlockMutex(renderer->defragGate);

    commandBuffer->descriptorSetCache = descriptorSetCache;
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan defrag gate (submitted)"
[==[static void VULKAN_INTERNAL_ReleaseCommandBuffer(VulkanCommandBuffer *vulkanCommandBuffer)
{
    VulkanRenderer *renderer = vulkanCommandBuffer->renderer;
]==]
[==[static void VULKAN_INTERNAL_ReleaseCommandBuffer(VulkanCommandBuffer *vulkanCommandBuffer)
{
    VulkanRenderer *renderer = vulkanCommandBuffer->renderer;

    (void)SDL_AtomicDecRef(&renderer->recordingCommandBuffers);  // WiiCompiled: submitted, no longer recording
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan defrag gate (cancelled)"
[==[    vulkanCommandBuffer->autoReleaseFence = false;
    SDL_LockMutex(renderer->submitLock);
    VULKAN_INTERNAL_CleanCommandBuffer(renderer, vulkanCommandBuffer, true);
    SDL_UnlockMutex(renderer->submitLock);
]==]
[==[    vulkanCommandBuffer->autoReleaseFence = false;
    SDL_LockMutex(renderer->submitLock);
    VULKAN_INTERNAL_CleanCommandBuffer(renderer, vulkanCommandBuffer, true);
    SDL_UnlockMutex(renderer->submitLock);
    (void)SDL_AtomicDecRef(&renderer->recordingCommandBuffers);  // WiiCompiled: cancelled, no longer recording
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan defrag gate (defragment alone)"
[==[    if (performCleanups &&
        renderer->allocationsToDefragCount > 0 &&
        !renderer->defragInProgress) {
        if (!VULKAN_INTERNAL_DefragmentMemory(renderer, vulkanCommandBuffer))
        {
            SDL_LogError(SDL_LOG_CATEGORY_GPU, "%s", "Failed to defragment memory, likely OOM!");
        }
    }
]==]
[==[    // WiiCompiled: only while this is the one command buffer being recorded, with the gate held so none starts
    // meanwhile (defragmentation re-points buffers another thread's recording may be using), and from any submit.
    if (renderer->allocationsToDefragCount > 0 &&
        !renderer->defragInProgress) {
        SDL_LockMutex(renderer->defragGate);
        if (SDL_GetAtomicInt(&renderer->recordingCommandBuffers) <= 1) {
            if (!VULKAN_INTERNAL_DefragmentMemory(renderer, vulkanCommandBuffer))
            {
                SDL_LogError(SDL_LOG_CATEGORY_GPU, "%s", "Failed to defragment memory, likely OOM!");
            }
        }
        SDL_UnlockMutex(renderer->defragGate);
    }
]==])

  # Vulkan, a GPU that stops answering (Brawl Online bug report #1245: an RX 9070 XT whose driver stopped finishing
  # work in three matches, with no driver reset after it; each time the game froze for good, once for 2.5 hours).
  # In all three hang dumps the presenter (VULKAN_WaitAndAcquireSwapchainTexture) and the frame worker waited in
  # VULKAN_WaitForFences, vkWaitForFences without a time limit, and the game thread waited for the frame worker.
  # Direct3D 12 has had a limit since bug report #849 (below). The wait now goes 100 ms at a time, and after 100 of
  # them (10 s of waiting, counted in waits so a PC that sleeps through one is not taken for a stopped GPU) the
  # renderer is marked: every later wait and submit fails at once. Vulkan can't take a device away from itself as
  # Direct3D 12 can (ID3D12Device5::RemoveDevice), and destroying one with work pending may wait for that same work,
  # so aurora closes the game on this error (gpu.cpp, stopped_answering) and makes no new device.
  # VULKAN_Wait waits for the submitted work the same way before vkDeviceWaitIdle, which has no limit of its own.
  # vkAcquireNextImageKHR stays without a limit: a compositor may hold a hidden window's image for as long as it likes.
  # Test hook: WIICOMPILED_TEST_VULKAN_HANG_AT_WAIT=N makes every fence wait from the process's Nth on see a GPU that
  # finishes nothing.
  _aurora_sdl3_replace("${_vk}" "Vulkan GPU that stops answering (renderer field)"
[==[    SDL_Mutex *defragGate;
    SDL_AtomicInt recordingCommandBuffers;
]==]
[==[    SDL_Mutex *defragGate;
    SDL_AtomicInt recordingCommandBuffers;

    SDL_AtomicInt wiiGpuStopped; // WiiCompiled: VULKAN_INTERNAL_WiiWaitForFences gave up on the GPU
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan GPU that stops answering (create)"
[==[    SDL_SetAtomicInt(&renderer->recordingCommandBuffers, 0);
]==]
[==[    SDL_SetAtomicInt(&renderer->recordingCommandBuffers, 0);
    SDL_SetAtomicInt(&renderer->wiiGpuStopped, 0);
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan GPU that stops answering (fence wait)"
[==[static bool VULKAN_WaitForFences(
    SDL_GPURenderer *driverData,
    bool waitAll,
    SDL_GPUFence *const *fences,
    Uint32 numFences)
{
]==]
[==[/* WiiCompiled (AuroraSDL3Patches.cmake, Brawl Online bug report #1245): a fence wait that a GPU which stopped
   answering can't hold for good. Aurora looks for this text. */
#define VULKAN_WII_GPU_STOPPED "vkWaitForFences: the GPU stopped answering"
#define VULKAN_WII_WAIT_SLICE_NS 100000000ull
#define VULKAN_WII_WAIT_SLICES 100

/* Test hook: WIICOMPILED_TEST_VULKAN_HANG_AT_WAIT=N */
static bool VULKAN_INTERNAL_WiiTestHang(void)
{
    static SDL_AtomicInt waits;
    const char *value = SDL_getenv("WIICOMPILED_TEST_VULKAN_HANG_AT_WAIT");
    const int at = value != NULL ? SDL_atoi(value) : 0;
    const int wait = at > 0 ? SDL_AddAtomicInt(&waits, 1) + 1 : 0;
    if (at > 0 && wait == at) {
        SDL_LogError(SDL_LOG_CATEGORY_GPU, "WIICOMPILED_TEST_VULKAN_HANG_AT_WAIT: from this fence wait on the GPU finishes nothing");
    }
    return at > 0 && wait >= at;
}

/* False with the error set: the wait failed, or the GPU stopped (then wiiGpuStopped is set for good). */
static bool VULKAN_INTERNAL_WiiWaitForFences(
    VulkanRenderer *renderer,
    const VkFence *fences,
    Uint32 count,
    bool waitAll)
{
    const bool testHang = VULKAN_INTERNAL_WiiTestHang();
    for (Uint32 slice = 0; slice < VULKAN_WII_WAIT_SLICES; slice += 1) {
        VkResult result = VK_TIMEOUT;
        if (SDL_GetAtomicInt(&renderer->wiiGpuStopped) != 0) {
            return SDL_SetError("%s", VULKAN_WII_GPU_STOPPED);
        }
        if (testHang) {
            SDL_Delay((Uint32)(VULKAN_WII_WAIT_SLICE_NS / 1000000));
        } else {
            result = renderer->vkWaitForFences(renderer->logicalDevice, count, fences, waitAll, VULKAN_WII_WAIT_SLICE_NS);
        }
        if (result == VK_SUCCESS) {
            return true;
        }
        if (result != VK_TIMEOUT) {
            CHECK_VULKAN_ERROR_AND_RETURN(result, vkWaitForFences, false);
        }
    }
    if (SDL_CompareAndSwapAtomicInt(&renderer->wiiGpuStopped, 0, 1)) {
        SDL_LogError(SDL_LOG_CATEGORY_GPU, "Vulkan: the GPU finished nothing in 10000 ms of waiting, and the driver reports no lost device");
    }
    return SDL_SetError("%s", VULKAN_WII_GPU_STOPPED);
}

static bool VULKAN_WaitForFences(
    SDL_GPURenderer *driverData,
    bool waitAll,
    SDL_GPUFence *const *fences,
    Uint32 numFences)
{
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan GPU that stops answering (bounded fence wait)"
[==[    result = renderer->vkWaitForFences(
        renderer->logicalDevice,
        numFences,
        vkFences,
        waitAll,
        SDL_MAX_UINT64);

    CHECK_VULKAN_ERROR_AND_RETURN(result, vkWaitForFences, false);

    SDL_stack_free(vkFences);
]==]
[==[    /* WiiCompiled: AuroraSDL3Patches.cmake (bug report #1245) */
    const bool wiiWaited = VULKAN_INTERNAL_WiiWaitForFences(renderer, vkFences, numFences, waitAll);

    SDL_stack_free(vkFences);

    if (!wiiWaited) {
        return false;
    }
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan GPU that stops answering (device wait)"
[==[    SDL_LockMutex(renderer->submitLock);

    result = renderer->vkDeviceWaitIdle(renderer->logicalDevice);
]==]
[==[    SDL_LockMutex(renderer->submitLock);

    /* WiiCompiled: AuroraSDL3Patches.cmake (bug report #1245), vkDeviceWaitIdle has no time limit. Any other failure
       is left to it to report. */
    for (i = 0; i < renderer->submittedCommandBufferCount; i += 1) {
        if (!VULKAN_INTERNAL_WiiWaitForFences(renderer, &renderer->submittedCommandBuffers[i]->inFlightFence->fence, 1, true)) {
            break;
        }
    }
    if (SDL_GetAtomicInt(&renderer->wiiGpuStopped) != 0) {
        SDL_UnlockMutex(renderer->submitLock);
        return SDL_SetError("%s", VULKAN_WII_GPU_STOPPED);
    }

    result = renderer->vkDeviceWaitIdle(renderer->logicalDevice);
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan GPU that stops answering (submit)"
[==[        renderer->claimedWindowCount == 0;

    SDL_LockMutex(renderer->submitLock);

    // FIXME: Can this just be permanent?
]==]
[==[        renderer->claimedWindowCount == 0;

    if (SDL_GetAtomicInt(&renderer->wiiGpuStopped) != 0) { /* WiiCompiled: AuroraSDL3Patches.cmake (bug report #1245) */
        return SDL_SetError("%s", VULKAN_WII_GPU_STOPPED);
    }

    SDL_LockMutex(renderer->submitLock);

    // FIXME: Can this just be permanent?
]==])

  # macOS: open libusb devices without detaching the kernel's driver first. The GameCube adapter (WUP-028) is a HID
  # interface that macOS's HID driver holds; libusb can detach it only with root or a device-access entitlement
  # (LIBUSB_ERROR_ACCESS), and hidapi gave the device up on that failure, so no controller on the adapter ever showed.
  # Claiming the interface with the driver still attached works on macOS (the adapter's reports read normally).
  _aurora_sdl3_replace("${sdl_source_dir}/src/hidapi/libusb/hid.c" "libusb: no kernel driver detach on macOS"
[==[#ifndef __FreeBSD__
#define DETACH_KERNEL_DRIVER
#endif]==]
[==[#if !defined(__FreeBSD__) && !defined(__APPLE__) /* WiiCompiled: see AuroraSDL3Patches.cmake */
#define DETACH_KERNEL_DRIVER
#endif]==])

  # GameCube adapter: its controllers keep the port of the socket they are in, as in Dolphin.
  #
  # The adapter's driver gives each controller its socket's player index, but the XInput driver gives its own (XInput
  # pad 0: index 0), and SDL moves whoever holds an index to a free one when a driver hands it out again. XInput pads
  # are found after the adapter, so with any XInput pad there (a real one, or a virtual one from a remapping program)
  # the controller in socket 1 became port 2 (Brawl Online bug report #1130: port 2 was set to a standard controller in
  # Dolphin's Controllers, so the GameCube controller did nothing). Another controller now takes a free port instead.
  _aurora_sdl3_replace("${sdl_source_dir}/src/joystick/SDL_joystick.c" "GameCube adapter: a socket's port is its own"
[==[    if (player_index >= 0) {
        SDL_SetJoystickIDForPlayerIndex(player_index, instance_id);
    }

    SDL_UpdateJoystickNameForID(instance_id);
]==]
[==[    if (player_index >= 0) {
        /* WiiCompiled: a GameCube adapter's controller keeps its socket's index, AuroraSDL3Patches.cmake */
        const SDL_JoystickID holder = SDL_GetJoystickIDForPlayerIndex(player_index);
        if (holder != 0 && holder != instance_id &&
            SDL_GetJoystickVendorForID(holder) == 0x057e && SDL_GetJoystickProductForID(holder) == 0x0337 &&
            !(SDL_GetJoystickVendorForID(instance_id) == 0x057e && SDL_GetJoystickProductForID(instance_id) == 0x0337)) {
            player_index = SDL_FindFreePlayerIndex();
        }
        SDL_SetJoystickIDForPlayerIndex(player_index, instance_id);
    }

    SDL_UpdateJoystickNameForID(instance_id);
]==])

  # GameCube adapter (WUP-028, and adapters in its Wii U mode): every stick and trigger byte as the controller sent it.
  # SDL stretched each axis from the range it had seen (at first 128 +-88) to the whole Sint16 range, so a byte of
  # 128+80 read as 128+116, and aurora's dead zone then took out everything under about 21 on each axis: a box
  # controller's modifier coordinates (and a stick's small values) reached the game unlike on Dolphin, which passes
  # the bytes through (Brawl Online board: "modifiers don't seem to work on emissary ... the coordinates are not the
  # same"). Now an axis is (byte - 128) * 256, the same for the triggers, and the joystick says so in its properties
  # ("WiiCompiled.gamecube.raw_axes"), where aurora's PADRead looks before it takes the bytes back (pad.cpp).
  set(_gc "${sdl_source_dir}/src/joystick/hidapi/SDL_hidapi_gamecube.c")
  _aurora_sdl3_replace("${_gc}" "GameCube adapter: raw axes"
[==[    axis_value = (Sint16)HIDAPI_RemapVal(curSlot[off], ctx->min_axis[i * SDL_GAMEPAD_AXIS_COUNT + axis], ctx->max_axis[i * SDL_GAMEPAD_AXIS_COUNT + axis], SDL_MIN_SINT16, SDL_MAX_SINT16); \]==]
[==[    axis_value = (Sint16)(((int)curSlot[off] - 128) * 256); /* WiiCompiled: the byte as is, AuroraSDL3Patches.cmake */ \]==])
  _aurora_sdl3_replace("${_gc}" "GameCube adapter: raw axes (property)"
[==[            joystick->nbuttons = 12;
            joystick->naxes = SDL_GAMEPAD_AXIS_COUNT;
            if (ctx->wireless[i]) {]==]
[==[            joystick->nbuttons = 12;
            joystick->naxes = SDL_GAMEPAD_AXIS_COUNT;
            if (!ctx->pc_mode) { /* WiiCompiled: axes are (byte - 128) * 256, AuroraSDL3Patches.cmake */
                SDL_SetBooleanProperty(SDL_GetJoystickProperties(joystick), "WiiCompiled.gamecube.raw_axes", true);
            }
            if (ctx->wireless[i]) {]==])

  # GameCube adapter: a wired controller rumbles whatever the adapter says of its second USB plug. SDL rumbled only while
  # the port's status byte had 0x04 (that plug's power), and neither tried nor logged anything without it. Some adapters
  # that do run the motors never set it (Brawl Online bug report #977: status 0x10, rumble in Dolphin, none here).
  # Dolphin sends the command to every wired controller (GCAdapter.cpp, Output). Without the bit a stop is Dolphin's too,
  # the plain 0: the brake (2) is only known to work on adapters that set it. rumbleAllowed: 0 no, 1 without the bit, 2 with.
  _aurora_sdl3_replace("${_gc}" "GameCube adapter: rumble without the second plug's status bit"
[==[ctx->rumbleAllowed[i] = (curSlot[0] & 0x04) && !ctx->wireless[i];]==]
[==[ctx->rumbleAllowed[i] = ctx->wireless[i] ? 0 : (curSlot[0] & 0x04) ? 2 : 1; /* WiiCompiled: AuroraSDL3Patches.cmake */]==])
  _aurora_sdl3_replace("${_gc}" "GameCube adapter: plain stop without the second plug's status bit"
[==[                    val = 2; // if both frequencies are 0 we want to do a hard stop]==]
[==[                    val = ctx->rumbleAllowed[i] == 2 ? 2 : 0; // hard stop; WiiCompiled: AuroraSDL3Patches.cmake]==])

  # Vulkan, a lost device (Brawl Online bug report #365 and the other device-lost reports, all NVIDIA on Vulkan):
  # - robustBufferAccess on wherever the device has it: a shader's read past the end of a bound buffer (aurora pulls
  #   vertices out of storage buffers, with indices the game's display lists give) reads zeros instead of faulting the
  #   GPU, which a driver answers by taking the device away. Direct3D 11 and 12 always check buffer views this way.
  #   The hint "WiiCompiled.vulkan.robust_buffer_access" = 0 turns it off (aurora's AURORA_GFX_FLAGS=norobust).
  # - VK_EXT_device_fault where the device has it (optional, as VK_KHR_driver_properties): after a loss, the driver
  #   can say what faulted and where (aurora gpu.cpp log_device_lost_details).
  # - The instance and device handles, and whether each of those is on, in the device's properties
  #   ("WiiCompiled.vulkan.*"), for aurora's own calls.
  _aurora_sdl3_replace("${_vk}" "Vulkan device fault (extension field)"
[==[    // Only required for decoding HDR ASTC textures
    Uint8 EXT_texture_compression_astc_hdr;
} VulkanExtensions;]==]
[==[    // Only required for decoding HDR ASTC textures
    Uint8 EXT_texture_compression_astc_hdr;
    // WiiCompiled: what faulted when the device is lost (AuroraSDL3Patches.cmake)
    Uint8 EXT_device_fault;
} VulkanExtensions;]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan device fault (extension check)"
[==[else CHECK(MSFT_layered_driver) else CHECK(EXT_texture_compression_astc_hdr)
]==]
[==[else CHECK(MSFT_layered_driver) else CHECK(EXT_texture_compression_astc_hdr) else CHECK(EXT_device_fault)
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan device fault (extension count)"
[==[        supports->EXT_texture_compression_astc_hdr);]==]
[==[        supports->EXT_texture_compression_astc_hdr +
        supports->EXT_device_fault);]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan device fault (extension list)"
[==[    CHECK(EXT_texture_compression_astc_hdr)
#undef CHECK]==]
[==[    CHECK(EXT_texture_compression_astc_hdr)
    CHECK(EXT_device_fault)
#undef CHECK]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan robust buffer access"
[==[    if (haveDeviceFeatures.multiDrawIndirect) {
        features->desiredVulkan10DeviceFeatures.multiDrawIndirect = VK_TRUE;
        renderer->supportsMultiDrawIndirect = true;
    }
]==]
[==[    if (haveDeviceFeatures.multiDrawIndirect) {
        features->desiredVulkan10DeviceFeatures.multiDrawIndirect = VK_TRUE;
        renderer->supportsMultiDrawIndirect = true;
    }

    /* WiiCompiled: out-of-bounds buffer reads give zeros instead of a GPU fault (AuroraSDL3Patches.cmake) */
    if (haveDeviceFeatures.robustBufferAccess &&
        SDL_GetHintBoolean("WiiCompiled.vulkan.robust_buffer_access", true)) {
        features->desiredVulkan10DeviceFeatures.robustBufferAccess = VK_TRUE;
    }
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan device fault (feature)"
[==[    vulkanResult = renderer->vkCreateDevice(
        renderer->physicalDevice,
        &deviceCreateInfo,
        NULL,
        &renderer->logicalDevice);]==]
[==[    VkPhysicalDeviceFaultFeaturesEXT wiiDeviceFault; /* WiiCompiled: AuroraSDL3Patches.cmake */
    if (renderer->supports.EXT_device_fault) {
        SDL_zero(wiiDeviceFault);
        wiiDeviceFault.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
        wiiDeviceFault.pNext = (void *)deviceCreateInfo.pNext;
        wiiDeviceFault.deviceFault = VK_TRUE;
        deviceCreateInfo.pNext = &wiiDeviceFault;
    }

    vulkanResult = renderer->vkCreateDevice(
        renderer->physicalDevice,
        &deviceCreateInfo,
        NULL,
        &renderer->logicalDevice);]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan handles in the device's properties"
[==[    if (!VULKAN_INTERNAL_CreateLogicalDevice(renderer, &features)) {
        SET_STRING_ERROR("Failed to create logical device!");
        SDL_free(renderer);
        SDL_Vulkan_UnloadLibrary();
        return NULL;
    }
]==]
[==[    if (!VULKAN_INTERNAL_CreateLogicalDevice(renderer, &features)) {
        SET_STRING_ERROR("Failed to create logical device!");
        SDL_free(renderer);
        SDL_Vulkan_UnloadLibrary();
        return NULL;
    }
    /* WiiCompiled: AuroraSDL3Patches.cmake */
    SDL_SetPointerProperty(renderer->props, "WiiCompiled.vulkan.instance", (void *)renderer->instance);
    SDL_SetPointerProperty(renderer->props, "WiiCompiled.vulkan.device", (void *)renderer->logicalDevice);
    SDL_SetBooleanProperty(renderer->props, "WiiCompiled.vulkan.device_fault", renderer->supports.EXT_device_fault != 0);
    SDL_SetBooleanProperty(renderer->props, "WiiCompiled.vulkan.robust_buffer_access",
                           features.desiredVulkan10DeviceFeatures.robustBufferAccess == VK_TRUE);
]==])

  # Direct3D 12, a removed device (Brawl Online bug report #369: an RTX 3060 Ti that Vulkan's recovery had moved to
  # D3D12 crashed three times in SDL at the driver's next reset, with exit code 1, and no recovery happened):
  # - A uniform buffer is mapped each time a command buffer takes one, and Map fails on a removed device, so
  #   D3D12_INTERNAL_AcquireUniformBufferFromPool gives NULL, which PushUniformData (read 0x8, writeOffset) and
  #   BindGraphicsResources (read 0x0, ->buffer) then read through on the frame worker. Without a uniform buffer a
  #   push does nothing and a bind leaves the slot alone: the device is gone and its commands are thrown away anyway.
  # - A failed Present set no error, so aurora logged "Failed to submit a command buffer: " and never knew the device
  #   was gone. It sets one now, and every error whose HRESULT is a device removal (DEVICE_REMOVED/HUNG/RESET,
  #   DRIVER_INTERNAL_ERROR) ends in "[DXGI_ERROR_DEVICE_REMOVED]": SDL replaces DEVICE_REMOVED by the removal
  #   reason, and its system text does not say that the device is gone. Aurora's names_lost_device looks for it.
  # - A command list that fails to close returned from D3D12_Submit still holding submitLock: every later submit
  #   waited for good.
  # - Test hook: WIICOMPILED_TEST_D3D12_REMOVE_DEVICE_AFTER_SUBMITS=N removes the device for real at the Nth submit
  #   (ID3D12Device5::RemoveDevice, which takes it away from this process only, as a driver reset does to all).
  set(_d3d12 "${sdl_source_dir}/src/gpu/d3d12/SDL_gpu_d3d12.c")
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (error names it)"
[==[    if (res == DXGI_ERROR_DEVICE_REMOVED) {
        if (renderer->device) {]==]
[==[    /* WiiCompiled: AuroraSDL3Patches.cmake */
    const char *wiiRemoved = "";
    if (res == (HRESULT)0x887A0005L || res == (HRESULT)0x887A0006L || res == (HRESULT)0x887A0007L ||
        res == (HRESULT)0x887A0020L) {
        wiiRemoved = " [DXGI_ERROR_DEVICE_REMOVED]";
    }

    if (res == DXGI_ERROR_DEVICE_REMOVED) {
        if (renderer->device) {]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (error names it, code only)"
[==[        SDL_SetError("%s! Error Code: " HRESULT_FMT, msg, res);]==]
[==[        SDL_SetError("%s! Error Code: " HRESULT_FMT "%s", msg, res, wiiRemoved);]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (error names it, with text)"
[==[    SDL_SetError("%s! Error Code: %s " HRESULT_FMT, msg, wszMsgBuff, res);]==]
[==[    SDL_SetError("%s! Error Code: %s " HRESULT_FMT "%s", msg, wszMsgBuff, res, wiiRemoved);]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (present error)"
[==[        res = IDXGISwapChain_Present(
            windowData->swapchain,
            syncInterval,
            presentFlags);
        if (FAILED(res)) {
            result = false;
        }]==]
[==[        res = IDXGISwapChain_Present(
            windowData->swapchain,
            syncInterval,
            presentFlags);
        if (FAILED(res)) {
            D3D12_INTERNAL_SetError(renderer, "Failed to present", res); /* WiiCompiled: AuroraSDL3Patches.cmake */
            result = false;
        }]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (close unlocks)"
[==[    res = ID3D12GraphicsCommandList_Close(d3d12CommandBuffer->graphicsCommandList);
    CHECK_D3D12_ERROR_AND_RETURN("Failed to close command list!", false);

    res = ID3D12GraphicsCommandList_QueryInterface(]==]
[==[    res = ID3D12GraphicsCommandList_Close(d3d12CommandBuffer->graphicsCommandList);
    if (FAILED(res)) { /* WiiCompiled: AuroraSDL3Patches.cmake */
        SDL_UnlockMutex(renderer->submitLock);
        CHECK_D3D12_ERROR_AND_RETURN("Failed to close command list!", false);
    }

    res = ID3D12GraphicsCommandList_QueryInterface(]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (push without a uniform buffer)"
[==[        SDL_LogError(SDL_LOG_CATEGORY_GPU, "Unrecognized shader stage!");
        return;
    }

    blockSize =]==]
[==[        SDL_LogError(SDL_LOG_CATEGORY_GPU, "Unrecognized shader stage!");
        return;
    }

    if (uniformBuffer == NULL) { /* WiiCompiled: Map failed (a removed device), AuroraSDL3Patches.cmake */
        return;
    }

    blockSize =]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (no next uniform buffer)"
[==[        uniformBuffer = D3D12_INTERNAL_AcquireUniformBufferFromPool(commandBuffer);

        uniformBuffer->drawOffset = 0;]==]
[==[        uniformBuffer = D3D12_INTERNAL_AcquireUniformBufferFromPool(commandBuffer);
        if (uniformBuffer == NULL) { /* WiiCompiled: AuroraSDL3Patches.cmake */
            if (shaderStage == SDL_GPU_SHADERSTAGE_VERTEX) {
                commandBuffer->vertexUniformBuffers[slotIndex] = NULL;
            } else if (shaderStage == SDL_GPU_SHADERSTAGE_FRAGMENT) {
                commandBuffer->fragmentUniformBuffers[slotIndex] = NULL;
            } else if (shaderStage == SDL_GPU_SHADERSTAGE_COMPUTE) {
                commandBuffer->computeUniformBuffers[slotIndex] = NULL;
            }
            return;
        }

        uniformBuffer->drawOffset = 0;]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (vertex uniform bind)"
[==[            if (graphicsPipeline->header.num_vertex_uniform_buffers > i) {]==]
[==[            if (graphicsPipeline->header.num_vertex_uniform_buffers > i &&
                commandBuffer->vertexUniformBuffers[i] != NULL) { /* WiiCompiled */]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (fragment uniform bind)"
[==[            if (graphicsPipeline->header.num_fragment_uniform_buffers > i) {]==]
[==[            if (graphicsPipeline->header.num_fragment_uniform_buffers > i &&
                commandBuffer->fragmentUniformBuffers[i] != NULL) { /* WiiCompiled */]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (compute uniform bind)"
[==[            if (computePipeline->header.numUniformBuffers > i) {]==]
[==[            if (computePipeline->header.numUniformBuffers > i &&
                commandBuffer->computeUniformBuffers[i] != NULL) { /* WiiCompiled */]==])
  # Direct3D 12, a removed device, descriptor heaps (Brawl Online bug report #467: a GTX 1650 on Direct3D 12 crashed
  # with exit code 1 at an NVIDIA driver reset, read 0x0 in BindGraphicsResources from aurora's clear draw on the
  # frame worker). A command buffer takes its shader-visible descriptor heaps from a pool, and makes a new one when the
  # pool is empty (more command buffers in flight than before, as after a 158 ms present stall); CreateDescriptorHeap
  # fails on a removed device, so SetGPUDescriptorHeaps read ->handle through NULL. Now a missing heap leaves the
  # command buffer with none: writing descriptors does nothing, and a draw or dispatch without heaps is not recorded.
  # The failed creation set the "[DXGI_ERROR_DEVICE_REMOVED]" error, and the submit that follows fails, which is how
  # aurora learns the device is gone and rebuilds it.
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (no descriptor heaps)"
[==[    commandBuffer->gpuDescriptorHeaps[0] = viewHeap;
    commandBuffer->gpuDescriptorHeaps[1] = samplerHeap;

    heaps[0] = viewHeap->handle;]==]
[==[    if (viewHeap == NULL || samplerHeap == NULL) { /* WiiCompiled: a removed device, AuroraSDL3Patches.cmake */
        commandBuffer->gpuDescriptorHeaps[0] = NULL;
        commandBuffer->gpuDescriptorHeaps[1] = NULL;
        return;
    }

    commandBuffer->gpuDescriptorHeaps[0] = viewHeap;
    commandBuffer->gpuDescriptorHeaps[1] = samplerHeap;

    heaps[0] = viewHeap->handle;]==])
  # Its first test also takes new heaps when the whole table does not fit (index + count > max), the descriptor heap
  # fix further down. That used to be a patch of its own that rewrote this one's text, so a tree patched once no longer
  # held this patch's text and the next configure stopped; build folders patched that way are moved to the text here.
  _aurora_sdl3_update("${_d3d12}" "D3D12 descriptor heap: a table never runs past its end"
[==[    if (commandBuffer->gpuDescriptorHeaps[heapType] == NULL || /* WiiCompiled */
        commandBuffer->gpuDescriptorHeaps[heapType]->currentDescriptorIndex >= commandBuffer->gpuDescriptorHeaps[heapType]->maxDescriptors) {]==]
[==[    if (commandBuffer->gpuDescriptorHeaps[heapType] == NULL || /* WiiCompiled: the whole table fits, AuroraSDL3Patches.cmake */
        commandBuffer->gpuDescriptorHeaps[heapType]->currentDescriptorIndex + resourceHandleCount > commandBuffer->gpuDescriptorHeaps[heapType]->maxDescriptors) {]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (descriptor write without a heap)"
[==[    if (commandBuffer->gpuDescriptorHeaps[heapType]->currentDescriptorIndex >= commandBuffer->gpuDescriptorHeaps[heapType]->maxDescriptors) {
        D3D12_INTERNAL_SetGPUDescriptorHeaps(commandBuffer);
    }

    heap = commandBuffer->gpuDescriptorHeaps[heapType];
]==]
[==[    if (commandBuffer->gpuDescriptorHeaps[heapType] == NULL || /* WiiCompiled: the whole table fits, AuroraSDL3Patches.cmake */
        commandBuffer->gpuDescriptorHeaps[heapType]->currentDescriptorIndex + resourceHandleCount > commandBuffer->gpuDescriptorHeaps[heapType]->maxDescriptors) {
        D3D12_INTERNAL_SetGPUDescriptorHeaps(commandBuffer);
    }

    heap = commandBuffer->gpuDescriptorHeaps[heapType];
    if (heap == NULL) { /* WiiCompiled: a removed device, AuroraSDL3Patches.cmake */
        gpuBaseDescriptor->ptr = 0;
        return;
    }
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (bind waits for descriptor heaps)"
[==[    /* Acquire GPU descriptor heaps if we haven't yet */
    if (commandBuffer->gpuDescriptorHeaps[0] == NULL) {
        D3D12_INTERNAL_SetGPUDescriptorHeaps(commandBuffer);
    }
]==]
[==[    /* Acquire GPU descriptor heaps if we haven't yet */
    if (commandBuffer->gpuDescriptorHeaps[0] == NULL) {
        D3D12_INTERNAL_SetGPUDescriptorHeaps(commandBuffer);
        if (commandBuffer->gpuDescriptorHeaps[0] == NULL) { /* WiiCompiled: keeps the bind flags for a later try */
            return;
        }
    }
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (no draw without descriptor heaps)"
[==[    D3D12_INTERNAL_BindGraphicsResources(d3d12CommandBuffer);
]==]
[==[    D3D12_INTERNAL_BindGraphicsResources(d3d12CommandBuffer);
    if (d3d12CommandBuffer->gpuDescriptorHeaps[0] == NULL) { /* WiiCompiled: a removed device */
        return;
    }
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (no dispatch without descriptor heaps)"
[==[    D3D12_INTERNAL_BindComputeResources(d3d12CommandBuffer);
]==]
[==[    D3D12_INTERNAL_BindComputeResources(d3d12CommandBuffer);
    if (d3d12CommandBuffer->gpuDescriptorHeaps[0] == NULL) { /* WiiCompiled: a removed device */
        return;
    }
]==])
  # Direct3D 12, a full shader-visible descriptor heap (Brawl Online bug report #883, SMOL#641, and #750, BURN#595:
  # both an RX 9070 XT on Direct3D 12, every crash exit code 1 with c0000005 WRITING 16 bytes at a page start in
  # amdxc64.dll, from ID3D12Device::CopyDescriptorsSimple in D3D12_INTERNAL_WriteGPUDescriptors, on the frame worker
  # recording a draw). A command buffer writes each draw's descriptor tables one after the other into its two heaps
  # (65536 views, 2048 samplers) and takes new heaps once one is full. SDL checked only that the heap's next index was
  # not past its end, not that the whole table fits, so a table started near the end ran past it: the sampler heap is
  # 2048 x 16 bytes = 32 KiB on AMD, ending on a page boundary, and the descriptor that should have gone at index 2048
  # was copied into the next page (unmapped: the crash; mapped: another heap's descriptors overwritten, and the draw's
  # table read past its heap on the GPU). GX draws bind 0 to 8 samplers each, so a busy frame fills the sampler heap and
  # ends it at any index. Upstream SDL (main, 2026-12) has the same check.
  #
  # Now a draw first checks that all the tables it is about to write fit in both heaps. If one does not, it takes new
  # heaps before writing any, and writes every table again (a table set before the switch points into the old heaps,
  # which the command list no longer reads from). WriteGPUDescriptors itself also takes new heaps when the table does
  # not fit (in the "descriptor write without a heap" patch above), so no write can go past a heap's end (compute:
  # depth_peek's dispatches rely on that alone).
  _aurora_sdl3_replace("${_d3d12}" "D3D12 descriptor heap: a draw's tables all fit, or all go to new heaps"
[==[    D3D12_CPU_DESCRIPTOR_HANDLE cpuHandles[MAX_TEXTURE_SAMPLERS_PER_STAGE];
    D3D12_GPU_DESCRIPTOR_HANDLE gpuDescriptorHandle;
    D3D12_VERTEX_BUFFER_VIEW vertexBufferViews[MAX_VERTEX_BUFFERS];
]==]
[==[    D3D12_CPU_DESCRIPTOR_HANDLE cpuHandles[MAX_TEXTURE_SAMPLERS_PER_STAGE];
    D3D12_GPU_DESCRIPTOR_HANDLE gpuDescriptorHandle;
    D3D12_VERTEX_BUFFER_VIEW vertexBufferViews[MAX_VERTEX_BUFFERS];

    { /* WiiCompiled: room in both heaps for every table this draw writes, AuroraSDL3Patches.cmake */
        Uint32 views = 0;
        Uint32 samplers = 0;
        D3D12DescriptorHeap *viewHeap = commandBuffer->gpuDescriptorHeaps[D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV];
        D3D12DescriptorHeap *samplerHeap = commandBuffer->gpuDescriptorHeaps[D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER];
        if (commandBuffer->needVertexSamplerBind) {
            views += graphicsPipeline->header.num_vertex_samplers;
            samplers += graphicsPipeline->header.num_vertex_samplers;
        }
        if (commandBuffer->needVertexStorageTextureBind) {
            views += graphicsPipeline->header.num_vertex_storage_textures;
        }
        if (commandBuffer->needVertexStorageBufferBind) {
            views += graphicsPipeline->header.num_vertex_storage_buffers;
        }
        if (commandBuffer->needFragmentSamplerBind) {
            views += graphicsPipeline->header.num_fragment_samplers;
            samplers += graphicsPipeline->header.num_fragment_samplers;
        }
        if (commandBuffer->needFragmentStorageTextureBind) {
            views += graphicsPipeline->header.num_fragment_storage_textures;
        }
        if (commandBuffer->needFragmentStorageBufferBind) {
            views += graphicsPipeline->header.num_fragment_storage_buffers;
        }
        if (viewHeap == NULL || samplerHeap == NULL ||
            viewHeap->currentDescriptorIndex + views > viewHeap->maxDescriptors ||
            samplerHeap->currentDescriptorIndex + samplers > samplerHeap->maxDescriptors) {
            D3D12_INTERNAL_SetGPUDescriptorHeaps(commandBuffer);
            if (commandBuffer->gpuDescriptorHeaps[0] == NULL) { /* a removed device: keeps the bind flags */
                return;
            }
            commandBuffer->needVertexSamplerBind = true;
            commandBuffer->needVertexStorageTextureBind = true;
            commandBuffer->needVertexStorageBufferBind = true;
            commandBuffer->needFragmentSamplerBind = true;
            commandBuffer->needFragmentStorageTextureBind = true;
            commandBuffer->needFragmentStorageBufferBind = true;
        }
    }
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 removed device (test hook)"
[==[static bool D3D12_Submit(
    SDL_GPUCommandBuffer *commandBuffer)
{
    D3D12CommandBuffer *d3d12CommandBuffer = (D3D12CommandBuffer *)commandBuffer;
    D3D12Renderer *renderer = d3d12CommandBuffer->renderer;
    ID3D12CommandList *commandLists[1];
    HRESULT res;

    SDL_LockMutex(renderer->submitLock);
]==]
[==[/* WiiCompiled test hook (AuroraSDL3Patches.cmake): WIICOMPILED_TEST_D3D12_REMOVE_DEVICE_AFTER_SUBMITS=N removes
   the device at the process's Nth submit, once. Called with submitLock held. */
static void D3D12_INTERNAL_WiiTestRemoveDevice(D3D12Renderer *renderer)
{
    static const IID wiiIIDDevice5 = { 0x8b4f173b, 0x2fea, 0x4b80, { 0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d } };
    static Sint64 after = -1;
    static Sint64 submits = 0;
    if (after < 0) {
        const char *value = SDL_getenv("WIICOMPILED_TEST_D3D12_REMOVE_DEVICE_AFTER_SUBMITS");
        after = value != NULL ? SDL_strtoll(value, NULL, 10) : 0;
    }
    if (after <= 0 || ++submits != after) {
        return;
    }
    ID3D12Device5 *device5 = NULL;
    if (SUCCEEDED(ID3D12Device_QueryInterface(renderer->device, &wiiIIDDevice5, (void **)&device5))) {
        SDL_LogWarn(SDL_LOG_CATEGORY_GPU, "WIICOMPILED_TEST_D3D12_REMOVE_DEVICE_AFTER_SUBMITS: removing the device");
        ID3D12Device5_RemoveDevice(device5);
        ID3D12Device5_Release(device5);
    }
}

static bool D3D12_Submit(
    SDL_GPUCommandBuffer *commandBuffer)
{
    D3D12CommandBuffer *d3d12CommandBuffer = (D3D12CommandBuffer *)commandBuffer;
    D3D12Renderer *renderer = d3d12CommandBuffer->renderer;
    ID3D12CommandList *commandLists[1];
    HRESULT res;

    SDL_LockMutex(renderer->submitLock);
    D3D12_INTERNAL_WiiTestRemoveDevice(renderer);
]==])

  # Direct3D 12, a new device after a driver reset (Brawl Online bug report #684: an RTX 4070 whose driver reset in
  # matches went on on Vulkan every time, never on Direct3D 12, and the game later froze in NVIDIA's Vulkan present).
  # A process gets one D3D12 device per adapter, and a device stays alive while any object made on it does: while one
  # is, D3D12CreateDevice on that adapter fails with DXGI_ERROR_DEVICE_REMOVED, which D3D12_PrepareDriver reports as
  # "direct3d12 unsupported". D3D12_DestroyDevice destroyed only its pools. The textures, buffers, samplers and
  # pipelines the app still held stayed, and so did whatever was queued for destruction: D3D12_Wait gives up on a
  # removed device before it cleans the submitted command buffers, so their objects' reference counts never come
  # down, and the queues are freed without their objects being destroyed. A fence the app never gave back stayed too.
  # SDL now keeps a table of every D3D12 object it makes (one renderer at a time, as aurora makes them), and
  # destroying the device destroys whatever of it is still in the table. On a removed device the command buffers still
  # out are cleaned first (an allocator or list reset that fails because the device is gone no longer stops it), so
  # their uniform buffers, descriptor heaps and fences go back to the pools that are destroyed next.
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (live table)"
[==[static void D3D12_INTERNAL_ReleaseStagingDescriptorHandle(
    D3D12StagingDescriptor *cpuDescriptor)
{]==]
[==[/* WiiCompiled (AuroraSDL3Patches.cmake): every D3D12 object SDL made and has not destroyed, so that destroying the
   device destroys them all (a removed device stays alive while any of its objects does, and D3D12CreateDevice then
   fails on its adapter). One renderer at a time. */
typedef enum D3D12WiiLiveKind
{
    D3D12_WII_LIVE_TEXTURE = 1,
    D3D12_WII_LIVE_BUFFER,
    D3D12_WII_LIVE_SAMPLER,
    D3D12_WII_LIVE_GRAPHICS_PIPELINE,
    D3D12_WII_LIVE_COMPUTE_PIPELINE,
    D3D12_WII_LIVE_COMMAND_BUFFER,
    D3D12_WII_LIVE_FENCE,
    D3D12_WII_LIVE_DESCRIPTOR_HEAP,
    D3D12_WII_LIVE_KIND_COUNT
} D3D12WiiLiveKind;

static SDL_HashTable *d3d12WiiLive = NULL; /* made with the renderer (D3D12_CreateDevice), destroyed with it */

static void D3D12_INTERNAL_WiiLive(const void *object, D3D12WiiLiveKind kind)
{
    if (object != NULL && d3d12WiiLive != NULL) {
        SDL_InsertIntoHashTable(d3d12WiiLive, object, (const void *)(uintptr_t)kind, true);
    }
}

static void D3D12_INTERNAL_WiiGone(const void *object)
{
    if (object != NULL && d3d12WiiLive != NULL) {
        SDL_RemoveFromHashTable(d3d12WiiLive, object);
    }
}

typedef struct D3D12WiiLiveItem
{
    void *object;
    D3D12WiiLiveKind kind;
} D3D12WiiLiveItem;

typedef struct D3D12WiiLiveList
{
    D3D12WiiLiveItem *items;
    Uint32 count;
    Uint32 capacity;
} D3D12WiiLiveList;

static bool SDLCALL D3D12_INTERNAL_WiiCollectLive(void *userdata, const SDL_HashTable *table, const void *key, const void *value)
{
    D3D12WiiLiveList *list = (D3D12WiiLiveList *)userdata;
    (void)table;
    if (list->count == list->capacity) {
        const Uint32 capacity = list->capacity != 0 ? list->capacity * 2 : 256;
        D3D12WiiLiveItem *items = (D3D12WiiLiveItem *)SDL_realloc(list->items, capacity * sizeof(D3D12WiiLiveItem));
        if (items == NULL) {
            return false;
        }
        list->items = items;
        list->capacity = capacity;
    }
    list->items[list->count].object = (void *)key;
    list->items[list->count].kind = (D3D12WiiLiveKind)(uintptr_t)value;
    list->count += 1;
    return true;
}

/* A copy of the table (destroying an object changes it). Free items with SDL_free. */
static D3D12WiiLiveList D3D12_INTERNAL_WiiLiveObjects(void)
{
    D3D12WiiLiveList list;
    SDL_zero(list);
    if (d3d12WiiLive != NULL) {
        SDL_IterateHashTable(d3d12WiiLive, D3D12_INTERNAL_WiiCollectLive, &list);
    }
    return list;
}

static void D3D12_INTERNAL_WiiFreeHeldObjects(D3D12Renderer *renderer);
static void D3D12_INTERNAL_WiiFreeLeftovers(D3D12Renderer *renderer);

static void D3D12_INTERNAL_ReleaseStagingDescriptorHandle(
    D3D12StagingDescriptor *cpuDescriptor)
{]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (buffer gone)"
[==[static void D3D12_INTERNAL_DestroyBuffer(
    D3D12Buffer *buffer)
{
    if (!buffer) {
        return;
    }
]==]
[==[static void D3D12_INTERNAL_DestroyBuffer(
    D3D12Buffer *buffer)
{
    if (!buffer) {
        return;
    }
    D3D12_INTERNAL_WiiGone(buffer); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (texture gone)"
[==[static void D3D12_INTERNAL_DestroyTexture(
    D3D12Texture *texture)
{
    if (!texture) {
        return;
    }
]==]
[==[static void D3D12_INTERNAL_DestroyTexture(
    D3D12Texture *texture)
{
    if (!texture) {
        return;
    }
    D3D12_INTERNAL_WiiGone(texture); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (sampler gone)"
[==[static void D3D12_INTERNAL_DestroySampler(
    D3D12Sampler *sampler)
{
]==]
[==[static void D3D12_INTERNAL_DestroySampler(
    D3D12Sampler *sampler)
{
    D3D12_INTERNAL_WiiGone(sampler); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (graphics pipeline gone)"
[==[static void D3D12_INTERNAL_DestroyGraphicsPipeline(
    D3D12GraphicsPipeline *graphicsPipeline)
{
]==]
[==[static void D3D12_INTERNAL_DestroyGraphicsPipeline(
    D3D12GraphicsPipeline *graphicsPipeline)
{
    D3D12_INTERNAL_WiiGone(graphicsPipeline); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (compute pipeline gone)"
[==[static void D3D12_INTERNAL_DestroyComputePipeline(
    D3D12ComputePipeline *computePipeline)
{
]==]
[==[static void D3D12_INTERNAL_DestroyComputePipeline(
    D3D12ComputePipeline *computePipeline)
{
    D3D12_INTERNAL_WiiGone(computePipeline); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (descriptor heap gone)"
[==[static void D3D12_INTERNAL_DestroyDescriptorHeap(D3D12DescriptorHeap *descriptorHeap)
{
    if (!descriptorHeap) {
        return;
    }
]==]
[==[static void D3D12_INTERNAL_DestroyDescriptorHeap(D3D12DescriptorHeap *descriptorHeap)
{
    if (!descriptorHeap) {
        return;
    }
    D3D12_INTERNAL_WiiGone(descriptorHeap); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (command buffer gone)"
[==[static void D3D12_INTERNAL_DestroyCommandBuffer(D3D12CommandBuffer *commandBuffer)
{
    if (!commandBuffer) {
        return;
    }
]==]
[==[static void D3D12_INTERNAL_DestroyCommandBuffer(D3D12CommandBuffer *commandBuffer)
{
    if (!commandBuffer) {
        return;
    }
    D3D12_INTERNAL_WiiGone(commandBuffer); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (fence gone)"
[==[static void D3D12_INTERNAL_DestroyFence(D3D12Fence *fence)
{
    if (!fence) {
        return;
    }
]==]
[==[static void D3D12_INTERNAL_DestroyFence(D3D12Fence *fence)
{
    if (!fence) {
        return;
    }
    D3D12_INTERNAL_WiiGone(fence); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (renderer start)"
[==[static void D3D12_INTERNAL_DestroyRenderer(D3D12Renderer *renderer)
{
    // Release uniform buffers
]==]
[==[static void D3D12_INTERNAL_DestroyRenderer(D3D12Renderer *renderer)
{
    D3D12_INTERNAL_WiiFreeHeldObjects(renderer); /* WiiCompiled: AuroraSDL3Patches.cmake */

    // Release uniform buffers
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (renderer leftovers)"
[==[    // Clean up allocations
    SDL_free(renderer->availableCommandBuffers);
]==]
[==[    D3D12_INTERNAL_WiiFreeLeftovers(renderer); /* WiiCompiled: AuroraSDL3Patches.cmake */

    // Clean up allocations
    SDL_free(renderer->availableCommandBuffers);
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (descriptor heap made)"
[==[    heap->handle = handle;
    heap->heapType = type;
]==]
[==[    heap->handle = handle;
    heap->heapType = type;
    D3D12_INTERNAL_WiiLive(heap, D3D12_WII_LIVE_DESCRIPTOR_HEAP); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (compute pipeline made)"
[==[    SDL_SetAtomicInt(&computePipeline->referenceCount, 0);
]==]
[==[    SDL_SetAtomicInt(&computePipeline->referenceCount, 0);
    D3D12_INTERNAL_WiiLive(computePipeline, D3D12_WII_LIVE_COMPUTE_PIPELINE); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (graphics pipeline made)"
[==[    SDL_SetAtomicInt(&pipeline->referenceCount, 0);

    if (renderer->debug_mode && SDL_HasProperty(createinfo->props, SDL_PROP_GPU_GRAPHICSPIPELINE_CREATE_NAME_STRING)) {]==]
[==[    SDL_SetAtomicInt(&pipeline->referenceCount, 0);
    D3D12_INTERNAL_WiiLive(pipeline, D3D12_WII_LIVE_GRAPHICS_PIPELINE); /* WiiCompiled: AuroraSDL3Patches.cmake */

    if (renderer->debug_mode && SDL_HasProperty(createinfo->props, SDL_PROP_GPU_GRAPHICSPIPELINE_CREATE_NAME_STRING)) {]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (sampler made)"
[==[    sampler->createInfo = *createinfo;
    SDL_SetAtomicInt(&sampler->referenceCount, 0);
]==]
[==[    sampler->createInfo = *createinfo;
    SDL_SetAtomicInt(&sampler->referenceCount, 0);
    D3D12_INTERNAL_WiiLive(sampler, D3D12_WII_LIVE_SAMPLER); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (texture made)"
[==[    texture->resource = handle;

    // Create the SRV if applicable
]==]
[==[    texture->resource = handle;
    D3D12_INTERNAL_WiiLive(texture, D3D12_WII_LIVE_TEXTURE); /* WiiCompiled: AuroraSDL3Patches.cmake */

    // Create the SRV if applicable
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (buffer made)"
[==[    buffer->handle = handle;
    SDL_SetAtomicInt(&buffer->referenceCount, 0);
]==]
[==[    buffer->handle = handle;
    SDL_SetAtomicInt(&buffer->referenceCount, 0);
    D3D12_INTERNAL_WiiLive(buffer, D3D12_WII_LIVE_BUFFER); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (fence made)"
[==[        fence->handle = handle;
        fence->event = CreateEvent(NULL, FALSE, FALSE, NULL);
]==]
[==[        fence->handle = handle;
        fence->event = CreateEvent(NULL, FALSE, FALSE, NULL);
        D3D12_INTERNAL_WiiLive(fence, D3D12_WII_LIVE_FENCE); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (command buffer made)"
[==[    commandBuffer->renderer = renderer;
    commandBuffer->inFlightFence = NULL;
]==]
[==[    commandBuffer->renderer = renderer;
    commandBuffer->inFlightFence = NULL;
    D3D12_INTERNAL_WiiLive(commandBuffer, D3D12_WII_LIVE_COMMAND_BUFFER); /* WiiCompiled: AuroraSDL3Patches.cmake */
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (table made)"
[==[    renderer = (D3D12Renderer *)SDL_calloc(1, sizeof(D3D12Renderer));
]==]
[==[    renderer = (D3D12Renderer *)SDL_calloc(1, sizeof(D3D12Renderer));
    if (d3d12WiiLive == NULL) { /* WiiCompiled: AuroraSDL3Patches.cmake */
        d3d12WiiLive = SDL_CreateHashTable(1024, true, SDL_HashPointer, SDL_KeyMatchPointer, NULL, NULL);
    }
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (clean on a removed device, allocator)"
[==[    res = ID3D12CommandAllocator_Reset(commandBuffer->commandAllocator);
    CHECK_D3D12_ERROR_AND_RETURN("Could not reset command allocator", false);
]==]
[==[    res = ID3D12CommandAllocator_Reset(commandBuffer->commandAllocator);
    if (FAILED(res) && SUCCEEDED(ID3D12Device_GetDeviceRemovedReason(renderer->device))) {
        /* WiiCompiled: on a removed device the command buffer is cleaned all the same (AuroraSDL3Patches.cmake) */
        CHECK_D3D12_ERROR_AND_RETURN("Could not reset command allocator", false);
    }
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (clean on a removed device, list)"
[==[        commandBuffer->commandAllocator,
        NULL);
    CHECK_D3D12_ERROR_AND_RETURN("Could not reset command list", false);
]==]
[==[        commandBuffer->commandAllocator,
        NULL);
    if (FAILED(res) && SUCCEEDED(ID3D12Device_GetDeviceRemovedReason(renderer->device))) {
        /* WiiCompiled: on a removed device the command buffer is cleaned all the same (AuroraSDL3Patches.cmake) */
        CHECK_D3D12_ERROR_AND_RETURN("Could not reset command list", false);
    }
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (sweeps)"
[==[static bool D3D12_WaitForFences(
    SDL_GPURenderer *driverData,]==]
[==[/* WiiCompiled (AuroraSDL3Patches.cmake): first thing in D3D12_INTERNAL_DestroyRenderer, while the pools are there.
   The command buffers still out (submitted ones a removed device never finished, since D3D12_Wait gives up on it,
   and taken ones never submitted) are cleaned as finished ones: their uniform buffers, descriptor heaps and fences go
   back to their pools and their objects' reference counts come down. Nothing runs on the device any more. Then the
   queued destroys happen, and whatever is still alive (the app's own textures, buffers, samplers and pipelines) is
   destroyed. The uniform buffers stay for their pool's loop. */
static void D3D12_INTERNAL_WiiFreeHeldObjects(D3D12Renderer *renderer)
{
    const bool removed = renderer->device != NULL && FAILED(ID3D12Device_GetDeviceRemovedReason(renderer->device));
    Uint32 cleaned = 0;
    Uint32 freed[D3D12_WII_LIVE_KIND_COUNT];
    SDL_zeroa(freed);

    D3D12WiiLiveList list = D3D12_INTERNAL_WiiLiveObjects();
    for (Uint32 i = 0; i < list.count; i += 1) {
        if (list.items[i].kind != D3D12_WII_LIVE_COMMAND_BUFFER) {
            continue;
        }
        D3D12CommandBuffer *commandBuffer = (D3D12CommandBuffer *)list.items[i].object;
        bool available = false;
        for (Uint32 j = 0; j < renderer->availableCommandBufferCount; j += 1) {
            if (renderer->availableCommandBuffers[j] == commandBuffer) {
                available = true;
                break;
            }
        }
        if (available) {
            continue;
        }
        if (commandBuffer->inFlightFence == NULL) {
            commandBuffer->autoReleaseFence = false; /* taken, never submitted: it has no fence yet */
        }
        D3D12_INTERNAL_CleanCommandBuffer(renderer, commandBuffer, true);
        cleaned += 1;
    }
    renderer->submittedCommandBufferCount = 0;
    SDL_free(list.items);

    D3D12_INTERNAL_PerformPendingDestroys(renderer);

    list = D3D12_INTERNAL_WiiLiveObjects();
    for (Uint32 i = 0; i < list.count; i += 1) {
        void *object = list.items[i].object;
        const D3D12WiiLiveKind kind = list.items[i].kind;
        switch (kind) {
        case D3D12_WII_LIVE_TEXTURE:
            D3D12_INTERNAL_DestroyTexture((D3D12Texture *)object);
            break;
        case D3D12_WII_LIVE_BUFFER: {
            bool uniform = false;
            for (Uint32 j = 0; j < renderer->uniformBufferPoolCount; j += 1) {
                if (renderer->uniformBufferPool[j]->buffer == object) {
                    uniform = true;
                    break;
                }
            }
            if (uniform) {
                continue;
            }
            D3D12_INTERNAL_DestroyBuffer((D3D12Buffer *)object);
            break;
        }
        case D3D12_WII_LIVE_SAMPLER:
            D3D12_INTERNAL_DestroySampler((D3D12Sampler *)object);
            break;
        case D3D12_WII_LIVE_GRAPHICS_PIPELINE:
            D3D12_INTERNAL_DestroyGraphicsPipeline((D3D12GraphicsPipeline *)object);
            break;
        case D3D12_WII_LIVE_COMPUTE_PIPELINE:
            D3D12_INTERNAL_DestroyComputePipeline((D3D12ComputePipeline *)object);
            break;
        default:
            continue;
        }
        freed[kind] += 1;
    }
    SDL_free(list.items);

    if (removed) {
        SDL_LogError(SDL_LOG_CATEGORY_GPU,
                     "D3D12: the removed device goes with all its objects: %u command buffers cleaned; destroyed %u "
                     "textures, %u buffers, %u samplers, %u graphics and %u compute pipelines still held",
                     (unsigned)cleaned, (unsigned)freed[D3D12_WII_LIVE_TEXTURE], (unsigned)freed[D3D12_WII_LIVE_BUFFER],
                     (unsigned)freed[D3D12_WII_LIVE_SAMPLER], (unsigned)freed[D3D12_WII_LIVE_GRAPHICS_PIPELINE],
                     (unsigned)freed[D3D12_WII_LIVE_COMPUTE_PIPELINE]);
    }
}

/* WiiCompiled (AuroraSDL3Patches.cmake): in D3D12_INTERNAL_DestroyRenderer after the pools, before the device goes.
   Fences the app never gave back (and any command buffer or descriptor heap no pool had) are destroyed; then the
   table goes. */
static void D3D12_INTERNAL_WiiFreeLeftovers(D3D12Renderer *renderer)
{
    const bool removed = renderer->device != NULL && FAILED(ID3D12Device_GetDeviceRemovedReason(renderer->device));
    Uint32 freed[D3D12_WII_LIVE_KIND_COUNT];
    SDL_zeroa(freed);
    D3D12WiiLiveList list = D3D12_INTERNAL_WiiLiveObjects();
    for (Uint32 i = 0; i < list.count; i += 1) {
        void *object = list.items[i].object;
        const D3D12WiiLiveKind kind = list.items[i].kind;
        switch (kind) {
        case D3D12_WII_LIVE_FENCE:
            D3D12_INTERNAL_DestroyFence((D3D12Fence *)object);
            break;
        case D3D12_WII_LIVE_COMMAND_BUFFER:
            D3D12_INTERNAL_DestroyCommandBuffer((D3D12CommandBuffer *)object);
            break;
        case D3D12_WII_LIVE_DESCRIPTOR_HEAP:
            D3D12_INTERNAL_DestroyDescriptorHeap((D3D12DescriptorHeap *)object);
            break;
        default:
            break;
        }
        if (kind < D3D12_WII_LIVE_KIND_COUNT) {
            freed[kind] += 1;
        }
    }
    SDL_free(list.items);
    if (removed) {
        const Uint32 other = freed[D3D12_WII_LIVE_TEXTURE] + freed[D3D12_WII_LIVE_BUFFER] +
                             freed[D3D12_WII_LIVE_SAMPLER] + freed[D3D12_WII_LIVE_GRAPHICS_PIPELINE] +
                             freed[D3D12_WII_LIVE_COMPUTE_PIPELINE];
        SDL_LogError(SDL_LOG_CATEGORY_GPU,
                     "D3D12: destroyed %u fences, %u command buffers and %u descriptor heaps no pool had%s",
                     (unsigned)freed[D3D12_WII_LIVE_FENCE], (unsigned)freed[D3D12_WII_LIVE_COMMAND_BUFFER],
                     (unsigned)freed[D3D12_WII_LIVE_DESCRIPTOR_HEAP],
                     other != 0 ? "; other objects are still alive, so a new D3D12 device may fail" : "");
    }
    SDL_DestroyHashTable(d3d12WiiLive);
    d3d12WiiLive = NULL;
}

static bool D3D12_WaitForFences(
    SDL_GPURenderer *driverData,]==])

  # Test hook for the above: WIICOMPILED_TEST_D3D12_WAIT_GIVES_UP=1 makes D3D12_Wait give up on a removed device
  # before it cleans anything, as it does when a fence can't be made or waited for on one. With
  # WIICOMPILED_TEST_D3D12_REMOVE_DEVICE_AFTER_SUBMITS alone the wait finishes after RemoveDevice and cleans up, so
  # the next D3D12 device comes either way; with both, SDL without the patches above says "direct3d12 unsupported"
  # and the new device is a Vulkan one, as in #684's driver resets.
  _aurora_sdl3_replace("${_d3d12}" "D3D12 device destroy frees everything (test hook)"
[==[static bool D3D12_Wait(
    SDL_GPURenderer *driverData)
{
    D3D12Renderer *renderer = (D3D12Renderer *)driverData;
]==]
[==[static bool D3D12_Wait(
    SDL_GPURenderer *driverData)
{
    D3D12Renderer *renderer = (D3D12Renderer *)driverData;
    /* WiiCompiled test hook (AuroraSDL3Patches.cmake) */
    if (SDL_getenv("WIICOMPILED_TEST_D3D12_WAIT_GIVES_UP") != NULL &&
        FAILED(ID3D12Device_GetDeviceRemovedReason(renderer->device))) {
        return false;
    }
]==])

  # Direct3D 12, a GPU that stops answering (Brawl Online bug report #849: an RTX 3080 on Direct3D 12 whose NVIDIA
  # driver reset three times, each in a game; each time the game froze for good, the PC with it for a few seconds).
  # In all three hang dumps the presenter waited in D3D12_WaitAndAcquireSwapchainTexture > D3D12_WaitForFences for
  # the frame in flight, WaitForMultipleObjects with INFINITE and submitLock held; the frame worker waited for
  # submitLock and the game thread for the frame worker. Nothing logged after the reset for the two minutes before the
  # report was sent: the wait never returned, so no removed-device error ever reached aurora and its new device
  # (section 20) never came. The waits now go 100 ms at a time. After each, a removed device ends the wait (an error
  # that names it, so aurora makes a new device), and a fence that is done although its event never came ends it too.
  # After 100 such waits (10 s of waiting: Windows resets a GPU that answers nothing for 2 s) the device is removed
  # here (ID3D12Device5::RemoveDevice, this process only), which is the loss aurora already recovers from. Counted in
  # waits, not on the clock, so a PC that sleeps through a wait does not lose its device for it.
  # Also: a fence event that can't be set (a removed device) returned from D3D12_WaitForFences and D3D12_Wait still
  # holding submitLock, so the next submit would have waited for good.
  # Test hook: WIICOMPILED_TEST_D3D12_HANG_AT_WAIT=N makes the Nth fence wait of the process see a GPU that finishes
  # nothing, which our own GPU can't be made to do without resetting the PC's driver for every program.
  _aurora_sdl3_replace("${_d3d12}" "D3D12 GPU that stops answering (bounded fence wait)"
[==[static bool D3D12_Wait(
    SDL_GPURenderer *driverData)
{
]==]
[==[/* WiiCompiled (AuroraSDL3Patches.cmake, Brawl Online bug report #849): a fence wait that a GPU which stopped
   answering can't hold for good. Called with submitLock held. */
#define D3D12_WII_WAIT_DEVICE_GONE ((DWORD)0xFFFFFFFE)
#define D3D12_WII_WAIT_SLICE_MS 100
#define D3D12_WII_WAIT_SLICES 100

static void D3D12_INTERNAL_WiiRemoveDevice(D3D12Renderer *renderer)
{
    static const IID wiiIIDDevice5 = { 0x8b4f173b, 0x2fea, 0x4b80, { 0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d } };
    ID3D12Device5 *device5 = NULL;
    if (SUCCEEDED(ID3D12Device_QueryInterface(renderer->device, &wiiIIDDevice5, (void **)&device5))) {
        ID3D12Device5_RemoveDevice(device5);
        ID3D12Device5_Release(device5);
    }
}

static bool D3D12_INTERNAL_WiiFencesDone(D3D12Fence *const *fences, Uint32 count, bool waitAll)
{
    Uint32 done = 0;
    for (Uint32 i = 0; i < count; i += 1) {
        if (ID3D12Fence_GetCompletedValue(fences[i]->handle) == D3D12_FENCE_SIGNAL_VALUE) {
            done += 1;
        }
    }
    return waitAll ? done == count : done > 0;
}

/* Test hook: WIICOMPILED_TEST_D3D12_HANG_AT_WAIT=N makes the process's Nth fence wait see a GPU that finishes nothing
   (no event, no fence done) until the device is removed, once. */
static bool D3D12_INTERNAL_WiiTestHang(void)
{
    static Sint64 at = -1;
    static Sint64 waits = 0;
    if (at < 0) {
        const char *value = SDL_getenv("WIICOMPILED_TEST_D3D12_HANG_AT_WAIT");
        at = value != NULL ? SDL_strtoll(value, NULL, 10) : 0;
    }
    if (at <= 0 || ++waits != at) {
        return false;
    }
    SDL_LogError(SDL_LOG_CATEGORY_GPU, "WIICOMPILED_TEST_D3D12_HANG_AT_WAIT: this fence wait sees a GPU that finishes nothing");
    return true;
}

static DWORD D3D12_INTERNAL_WiiWaitForFenceEvents(
    D3D12Renderer *renderer,
    D3D12Fence *const *fences,
    const HANDLE *events,
    Uint32 count,
    bool waitAll)
{
    const bool testHang = D3D12_INTERNAL_WiiTestHang();
    for (Uint32 slice = 1;; slice += 1) {
        DWORD result = WAIT_TIMEOUT;
        if (testHang) {
            Sleep(D3D12_WII_WAIT_SLICE_MS);
        } else {
            result = WaitForMultipleObjects(count, events, waitAll, D3D12_WII_WAIT_SLICE_MS);
        }
        if (result != WAIT_TIMEOUT) {
            return result;
        }
        const HRESULT reason = ID3D12Device_GetDeviceRemovedReason(renderer->device);
        if (FAILED(reason)) {
            SDL_LogError(SDL_LOG_CATEGORY_GPU, "D3D12: the device was removed (" HRESULT_FMT ") while waiting for the GPU (%u ms)",
                         reason, (unsigned)(slice * D3D12_WII_WAIT_SLICE_MS));
            return D3D12_WII_WAIT_DEVICE_GONE;
        }
        if (!testHang && D3D12_INTERNAL_WiiFencesDone(fences, count, waitAll)) {
            return WAIT_OBJECT_0; /* done, but its event never came */
        }
        if (slice >= D3D12_WII_WAIT_SLICES) {
            SDL_LogError(SDL_LOG_CATEGORY_GPU,
                         "D3D12: the GPU finished nothing in %u ms of waiting and the device was not removed: removing it, so that a new one is made",
                         (unsigned)(slice * D3D12_WII_WAIT_SLICE_MS));
            D3D12_INTERNAL_WiiRemoveDevice(renderer);
            return D3D12_WII_WAIT_DEVICE_GONE;
        }
    }
}

static bool D3D12_Wait(
    SDL_GPURenderer *driverData)
{
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 GPU that stops answering (device wait)"
[==[            res = ID3D12Fence_SetEventOnCompletion(
                fence->handle,
                D3D12_FENCE_SIGNAL_VALUE,
                fence->event);
            CHECK_D3D12_ERROR_AND_RETURN("Setting fence event failed", false);

            DWORD waitResult = WaitForSingleObject(fence->event, INFINITE);
            if (waitResult == WAIT_FAILED) {
                SDL_UnlockMutex(renderer->submitLock);
                SET_STRING_ERROR_AND_RETURN("Wait failed", false); // TODO: is there a better way to report this?
            }
]==]
[==[            res = ID3D12Fence_SetEventOnCompletion(
                fence->handle,
                D3D12_FENCE_SIGNAL_VALUE,
                fence->event);
            if (FAILED(res)) { /* WiiCompiled: AuroraSDL3Patches.cmake */
                SDL_UnlockMutex(renderer->submitLock);
                CHECK_D3D12_ERROR_AND_RETURN("Setting fence event failed", false);
            }

            /* WiiCompiled: AuroraSDL3Patches.cmake (bug report #849) */
            DWORD waitResult = D3D12_INTERNAL_WiiWaitForFenceEvents(renderer, &fence, &fence->event, 1, true);
            if (waitResult == WAIT_FAILED) {
                SDL_UnlockMutex(renderer->submitLock);
                SET_STRING_ERROR_AND_RETURN("Wait failed", false); // TODO: is there a better way to report this?
            }
            if (waitResult == D3D12_WII_WAIT_DEVICE_GONE) {
                SDL_UnlockMutex(renderer->submitLock);
                D3D12_INTERNAL_SetError(renderer, "Waiting for the GPU", DXGI_ERROR_DEVICE_REMOVED);
                return false;
            }
]==])
  _aurora_sdl3_replace("${_d3d12}" "D3D12 GPU that stops answering (fence wait)"
[==[        res = ID3D12Fence_SetEventOnCompletion(
            fence->handle,
            D3D12_FENCE_SIGNAL_VALUE,
            fence->event);
        CHECK_D3D12_ERROR_AND_RETURN("Setting fence event failed", false);

        events[i] = fence->event;
    }

    DWORD waitResult = WaitForMultipleObjects(
        numFences,
        events,
        waitAll,
        INFINITE);

    if (waitResult == WAIT_FAILED) {
        SDL_UnlockMutex(renderer->submitLock);
        SET_STRING_ERROR_AND_RETURN("Wait failed", false); // TODO: is there a better way to report this?
    }
]==]
[==[        res = ID3D12Fence_SetEventOnCompletion(
            fence->handle,
            D3D12_FENCE_SIGNAL_VALUE,
            fence->event);
        if (FAILED(res)) { /* WiiCompiled: AuroraSDL3Patches.cmake */
            SDL_stack_free(events);
            SDL_UnlockMutex(renderer->submitLock);
            CHECK_D3D12_ERROR_AND_RETURN("Setting fence event failed", false);
        }

        events[i] = fence->event;
    }

    /* WiiCompiled: AuroraSDL3Patches.cmake (bug report #849) */
    DWORD waitResult = D3D12_INTERNAL_WiiWaitForFenceEvents(
        renderer,
        (D3D12Fence *const *)fences,
        events,
        numFences,
        waitAll);

    if (waitResult == WAIT_FAILED) {
        SDL_stack_free(events);
        SDL_UnlockMutex(renderer->submitLock);
        SET_STRING_ERROR_AND_RETURN("Wait failed", false); // TODO: is there a better way to report this?
    }
    if (waitResult == D3D12_WII_WAIT_DEVICE_GONE) {
        SDL_stack_free(events);
        SDL_UnlockMutex(renderer->submitLock);
        D3D12_INTERNAL_SetError(renderer, "Waiting for a fence", DXGI_ERROR_DEVICE_REMOVED);
        return false;
    }
]==])

  # Bug report #510 (see the controller detection thread's patches below): a tree those patches made before the
  # first detection's DirectInput list came from the thread (EmissaryRecomp v0.7.13 and older build folders) is
  # brought to their present text here, piece by piece.
  set(_jc "${sdl_source_dir}/src/joystick/SDL_joystick_c.h")
  set(_wj "${sdl_source_dir}/src/joystick/windows/SDL_windowsjoystick.c")
  _aurora_sdl3_update("${_jc}" "Windows: first DirectInput list waited for at most 3 s (declarations)"
[==[extern bool SDL_JoystickEnumTakeDInput(const SDL_DINPUT_Found **found, int *count, bool *ok);
]==]
[==[extern bool SDL_JoystickEnumTakeDInput(const SDL_DINPUT_Found **found, int *count, bool *ok);
extern bool SDL_JoystickEnumDInputLate(void);
]==])
  _aurora_sdl3_update("${_wj}" "Windows: first DirectInput list waited for at most 3 s (comment)"
[==[   list was not applied waits for the next update). Started at the first update after the drivers' own first
   detection, which stays synchronous. */
]==]
[==[   list was not applied waits for the next update). Started by WINDOWS_JoystickInit's first detection, which waits
   for the thread's first DirectInput list at most SDL_JOYSTICK_ENUM_FIRST_WAIT_MS (a HID device that never answers
   DirectInput held the window 11-21 s there: bug report #510; a list that comes later is applied by an update, as
   after a device change), or at the first update when that did not start it. HIDAPI's own first detection stays
   synchronous. */
#define SDL_JOYSTICK_ENUM_FIRST_WAIT_MS 3000
]==])
  _aurora_sdl3_update("${_wj}" "Windows: first DirectInput list waited for at most 3 s (state)"
[==[static SDL_Condition *s_enum_cond = NULL;
static SDL_Thread *s_enum_thread = NULL;
]==]
[==[static SDL_Condition *s_enum_cond = NULL;
static SDL_Condition *s_enum_done = NULL; /* a list was published (s_enum_lock) */
static SDL_Thread *s_enum_thread = NULL;
]==])
  _aurora_sdl3_update("${_wj}" "Windows: first DirectInput list waited for at most 3 s (late flag)"
[==[static bool s_enum_want_hid = false;
]==]
[==[static bool s_enum_want_hid = false;
static bool s_enum_first_late = false; /* the first DirectInput list was not waited for and has not come (s_enum_lock) */
]==])
  _aurora_sdl3_update("${_wj}" "Windows: first DirectInput list waited for at most 3 s (published)"
[==[            SDL_JoystickEnumFreeBatch(s_enum_published);
            s_enum_published = batch;
        }
]==]
[==[            SDL_JoystickEnumFreeBatch(s_enum_published);
            s_enum_published = batch;
            s_enum_first_late = false;
            SDL_BroadcastCondition(s_enum_done);
        }
]==])
  _aurora_sdl3_update("${_wj}" "Windows: first DirectInput list waited for at most 3 s (start)"
[==[void SDL_JoystickEnumBeginUpdate(void)
{
    if (!s_enum_started) {
        if (s_enum_tried) {
            return;
        }
        s_enum_tried = true;
        if (!SDL_GetHintBoolean("SDL_JOYSTICK_ENUM_THREAD", true)) {
            return;
        }
        s_enum_lock = SDL_CreateMutex();
        s_enum_cond = SDL_CreateCondition();
        if (s_enum_lock && s_enum_cond) {
            s_enum_quit = false;
            s_enum_requested = false;
            s_enum_thread = SDL_CreateThread(SDL_JoystickEnumThread, "SDL device enum", NULL);
        }
        if (!s_enum_thread) {
            SDL_DestroyCondition(s_enum_cond);
            SDL_DestroyMutex(s_enum_lock);
            s_enum_cond = NULL;
            s_enum_lock = NULL;
            return;
        }
        s_enum_started = true;
    }
]==]
[==[/* Starts the enumeration thread, once (not with SDL_JOYSTICK_ENUM_THREAD=0). */
static void SDL_JoystickEnumStart(void)
{
    if (s_enum_started || s_enum_tried) {
        return;
    }
    s_enum_tried = true;
    if (!SDL_GetHintBoolean("SDL_JOYSTICK_ENUM_THREAD", true)) {
        return;
    }
    s_enum_lock = SDL_CreateMutex();
    s_enum_cond = SDL_CreateCondition();
    s_enum_done = SDL_CreateCondition();
    if (s_enum_lock && s_enum_cond && s_enum_done) {
        s_enum_quit = false;
        s_enum_requested = false;
        s_enum_thread = SDL_CreateThread(SDL_JoystickEnumThread, "SDL device enum", NULL);
    }
    if (!s_enum_thread) {
        SDL_DestroyCondition(s_enum_done);
        SDL_DestroyCondition(s_enum_cond);
        SDL_DestroyMutex(s_enum_lock);
        s_enum_done = NULL;
        s_enum_cond = NULL;
        s_enum_lock = NULL;
        return;
    }
    s_enum_started = true;
}

/* WINDOWS_JoystickInit's first detection: starts the thread and asks it for DirectInput's list alone (HIDAPI made
   its own already), waiting for it at most SDL_JOYSTICK_ENUM_FIRST_WAIT_MS. The list when it came in time (the caller
   frees it), else NULL: an update applies it once it is there. */
static SDL_JoystickEnumBatch *SDL_JoystickEnumFirst(void)
{
    SDL_JoystickEnumBatch *batch = NULL;
    Uint64 deadline;

    SDL_JoystickEnumStart();
    if (!s_enum_started) {
        return NULL;
    }
    deadline = SDL_GetTicks() + SDL_JOYSTICK_ENUM_FIRST_WAIT_MS;
    SDL_LockMutex(s_enum_lock);
    s_enum_requested = true;
    s_enum_want_hid = false;
    SDL_SignalCondition(s_enum_cond);
    while (!s_enum_published) {
        const Uint64 now = SDL_GetTicks();
        if (now >= deadline) {
            break;
        }
        SDL_WaitConditionTimeout(s_enum_done, s_enum_lock, (Sint32)(deadline - now));
    }
    batch = s_enum_published;
    s_enum_published = NULL;
    s_enum_first_late = !batch;
    SDL_UnlockMutex(s_enum_lock);
    if (!batch) {
        SDL_LogWarn(SDL_LOG_CATEGORY_INPUT,
                    "DirectInput did not list its game controllers in %d ms (a device that does not answer?): "
                    "they come once it does",
                    SDL_JOYSTICK_ENUM_FIRST_WAIT_MS);
    }
    return batch;
}

void SDL_JoystickEnumBeginUpdate(void)
{
    if (!s_enum_started) {
        SDL_JoystickEnumStart();
        if (!s_enum_started) {
            return;
        }
    }
]==])
  _aurora_sdl3_update("${_wj}" "Windows: first DirectInput list waited for at most 3 s (late)"
[==[void SDL_JoystickEnumQuit(void)
{
]==]
[==[/* Whether the first DirectInput list is still to come (SDL_JoystickEnumFirst gave up waiting): DirectInput is busy
   with a device that does not answer, holding dinput8's lock, which any other DirectInput call waits for. */
bool SDL_JoystickEnumDInputLate(void)
{
    bool late = false;

    if (s_enum_started) {
        SDL_LockMutex(s_enum_lock);
        late = s_enum_first_late;
        SDL_UnlockMutex(s_enum_lock);
    }
    return late;
}

void SDL_JoystickEnumQuit(void)
{
]==])
  _aurora_sdl3_update("${_wj}" "Windows: first DirectInput list waited for at most 3 s (quit)"
[==[        SDL_DestroyCondition(s_enum_cond);
        SDL_DestroyMutex(s_enum_lock);
        s_enum_cond = NULL;
        s_enum_lock = NULL;
        s_enum_started = false;
]==]
[==[        SDL_DestroyCondition(s_enum_done);
        SDL_DestroyCondition(s_enum_cond);
        SDL_DestroyMutex(s_enum_lock);
        s_enum_done = NULL;
        s_enum_cond = NULL;
        s_enum_lock = NULL;
        s_enum_started = false;
        s_enum_first_late = false;
]==])
  _aurora_sdl3_update("${_wj}" "Windows: first DirectInput list waited for at most 3 s (first detection)"
[==[    const bool enum_async = SDL_JoystickEnumAsync();

    if (enum_async) {
]==]
[==[    bool enum_async = SDL_JoystickEnumAsync();
    SDL_JoystickEnumBatch *enum_first = NULL;
    bool enum_skip = false; /* the first detection, without DirectInput's list in time */

    if (!enum_async && !s_enum_tried && WindowsDeviceChanged()) {
        /* WiiCompiled: the first detection (WINDOWS_JoystickInit) takes DirectInput's list from the enumeration
           thread, waiting for it at most SDL_JOYSTICK_ENUM_FIRST_WAIT_MS; without one by then, the joysticks are made
           without DirectInput's, and an update adds them once the list is there. */
        enum_first = SDL_JoystickEnumFirst();
        enum_async = SDL_JoystickEnumAsync();
        if (enum_async) {
            s_lastDeviceChange = WIN_GetLastDeviceNotification();
            if (enum_first) {
                enum_found = enum_first->dinput;
                enum_count = enum_first->dinput_count;
                enum_ok = enum_first->dinput_ok;
            } else {
                enum_skip = true;
            }
        }
    } else if (enum_async) {
]==])
  _aurora_sdl3_update("${_wj}" "Windows: first DirectInput list waited for at most 3 s (first list applied)"
[==[    if (enum_async && enum_ok) {
        SDL_DINPUT_JoystickDetectFound(&pCurList, enum_found, enum_count);
    } else
#endif
    SDL_DINPUT_JoystickDetect(&pCurList);
]==]
[==[    if (enum_async && enum_ok) {
        SDL_DINPUT_JoystickDetectFound(&pCurList, enum_found, enum_count);
    } else if (!enum_skip)
#endif
    SDL_DINPUT_JoystickDetect(&pCurList);
#ifdef SDL_JOYSTICK_ENUM_THREAD
    SDL_JoystickEnumFreeBatch(enum_first); /* (the first detection's list, applied) */
#endif
]==])

  # Windows: controller detection on a thread of its own. A device plugged in or out (any device interface: the
  # HIDAPI discovery window listens to all of them) made SDL_UpdateJoysticks, which the event pump runs, list every
  # HID and USB device (HIDAPI's hid and libusb backends) and every DirectInput game controller on the pumping thread
  # with the joysticks locked: 150-400 ms each time, two or three times per plug (DirectInput's EnumDevices most of
  # it, libusb's USB scan ~40 ms), and much longer while Windows installs a device. In the game that thread is the
  # game's (EmissaryRecomp froze 22-24 s while a controller was plugged in and out, hang watch stacks in SDL3 ->
  # SETUPAPI -> cfgmgr32 and DINPUT8 -> hid.dll). Now, after the first (synchronous) detection, the lists are made on
  # an enumeration thread, and SDL_UpdateJoysticks applies the newest finished pair: HIDAPI's list first, then
  # DirectInput's, in the same update, as before. XInput's slots are still read in the update. The thread keeps a
  # DirectInput object of its own. SDL_JOYSTICK_ENUM_THREAD=0 (hint or environment) keeps the old behaviour.
  # The first detection's DirectInput list (WINDOWS_JoystickInit) comes from that thread too, waited for at most
  # 3 s: a HID device that never answers DirectInput's questions (hid.dll -> DeviceIoControl) held the game's window
  # 11-21 s at every start (bug report #510, hang watch stack SDL_InitJoysticks -> WINDOWS_JoystickInit ->
  # SDL_DINPUT_JoystickDetect -> DINPUT8 -> hid.dll, on every EmissaryRecomp start of that PC, the playback ones
  # too). A list that comes later is applied as a plugged-in controller's is. Dolphin's own DirectInput has the same
  # 3 s limit (Brawl Online b5e1df4e, bug report #141).
  set(_jc "${sdl_source_dir}/src/joystick/SDL_joystick_c.h")
  _aurora_sdl3_replace("${_jc}" "Windows: controller detection thread (declarations)"
[==[extern void SDL_FreeVIDPIDList(SDL_vidpid_list *list);
]==]
[==[extern void SDL_FreeVIDPIDList(SDL_vidpid_list *list);

/* WiiCompiled: Windows controller detection on a thread of its own (SDL_windowsjoystick.c,
   AuroraSDL3Patches.cmake). */
#if defined(SDL_PLATFORM_WIN32) && defined(SDL_JOYSTICK_DINPUT) && defined(SDL_JOYSTICK_HIDAPI)
#define SDL_JOYSTICK_ENUM_THREAD 1
struct SDL_hid_device_info;
typedef struct SDL_DINPUT_Found SDL_DINPUT_Found;
extern bool SDL_JoystickEnumAsync(void);
extern void SDL_JoystickEnumRequest(void);
extern void SDL_JoystickEnumBeginUpdate(void);
extern void SDL_JoystickEnumEndUpdate(void);
extern bool SDL_JoystickEnumTakeHID(struct SDL_hid_device_info **devs);
extern bool SDL_JoystickEnumTakeDInput(const SDL_DINPUT_Found **found, int *count, bool *ok);
extern bool SDL_JoystickEnumDInputLate(void);
extern void SDL_JoystickEnumQuit(void);
#endif
]==])

  set(_joy "${sdl_source_dir}/src/joystick/SDL_joystick.c")
  _aurora_sdl3_replace("${_joy}" "Windows: controller detection thread (update)"
[==[       dangling hardware data from removed devices can be free'd
     */
    for (i = 0; i < SDL_arraysize(SDL_joystick_drivers); ++i) {
        SDL_joystick_drivers[i]->Detect();
    }
]==]
[==[       dangling hardware data from removed devices can be free'd
     */
#ifdef SDL_JOYSTICK_ENUM_THREAD
    SDL_JoystickEnumBeginUpdate(); /* WiiCompiled: the newest lists from the enumeration thread */
#endif
    for (i = 0; i < SDL_arraysize(SDL_joystick_drivers); ++i) {
        SDL_joystick_drivers[i]->Detect();
    }
#ifdef SDL_JOYSTICK_ENUM_THREAD
    SDL_JoystickEnumEndUpdate();
#endif
]==])
  _aurora_sdl3_replace("${_joy}" "Windows: controller detection thread (quit)"
[==[    // Quit drivers in reverse order to avoid breaking dependencies between drivers
]==]
[==[#ifdef SDL_JOYSTICK_ENUM_THREAD
    SDL_JoystickEnumQuit(); /* WiiCompiled: before the drivers it enumerates for */
#endif

    // Quit drivers in reverse order to avoid breaking dependencies between drivers
]==])

  set(_hj "${sdl_source_dir}/src/joystick/hidapi/SDL_hidapijoystick.c")
  _aurora_sdl3_replace("${_hj}" "Windows: controller detection thread (HIDAPI list)"
[==[    // Prepare the existing device list
    for (device = SDL_HIDAPI_devices; device; device = device->next) {
        if (device->children) {
            continue;
        }
        device->seen = false;
    }

    // Enumerate the devices
    if (SDL_HIDAPI_numdrivers > 0) {
        devs = SDL_hid_enumerate(0, 0);
]==]
[==[#ifdef SDL_JOYSTICK_ENUM_THREAD
    /* WiiCompiled: once the enumeration thread runs, the list is the one it made (AuroraSDL3Patches.cmake); in an
       update without a new one the devices stay as they are. */
    struct SDL_hid_device_info *enum_devs = NULL;
    const bool enum_async = initialized && SDL_JoystickEnumAsync();
    if (enum_async && !SDL_JoystickEnumTakeHID(&enum_devs)) {
        SDL_UnlockJoysticks();
        return;
    }
#endif

    // Prepare the existing device list
    for (device = SDL_HIDAPI_devices; device; device = device->next) {
        if (device->children) {
            continue;
        }
        device->seen = false;
    }

    // Enumerate the devices
    if (SDL_HIDAPI_numdrivers > 0) {
#ifdef SDL_JOYSTICK_ENUM_THREAD
        devs = enum_async ? enum_devs : SDL_hid_enumerate(0, 0);
        enum_devs = NULL;
#else
        devs = SDL_hid_enumerate(0, 0);
#endif
]==])
  _aurora_sdl3_replace("${_hj}" "Windows: controller detection thread (HIDAPI list unused)"
[==[    // Remove any devices that weren't seen or have been disconnected due to read errors
check_removed:
]==]
[==[#ifdef SDL_JOYSTICK_ENUM_THREAD
    SDL_hid_free_enumeration(enum_devs); /* WiiCompiled: a list no driver wanted */
#endif

    // Remove any devices that weren't seen or have been disconnected due to read errors
check_removed:
]==])
  _aurora_sdl3_replace("${_hj}" "Windows: controller detection thread (HIDAPI detect)"
[==[static void HIDAPI_JoystickDetect(void)
{
    if (HIDAPI_StartUpdatingDevices()) {
        Uint32 count = SDL_hid_device_change_count();
        if (SDL_HIDAPI_change_count != count) {
]==]
[==[#ifdef SDL_JOYSTICK_ENUM_THREAD
/* WiiCompiled: whether the enumeration thread should list HID devices (AuroraSDL3Patches.cmake). */
bool HIDAPI_JoystickEnumWantsList(void)
{
    return initialized;
}
#endif

static void HIDAPI_JoystickDetect(void)
{
    if (HIDAPI_StartUpdatingDevices()) {
        Uint32 count = SDL_hid_device_change_count();
#ifdef SDL_JOYSTICK_ENUM_THREAD
        if (initialized && SDL_JoystickEnumAsync()) {
            /* WiiCompiled: a change asks the enumeration thread for a list; a finished list is applied here. */
            if (SDL_HIDAPI_change_count != count) {
                SDL_HIDAPI_change_count = count;
                SDL_JoystickEnumRequest();
            }
            HIDAPI_UpdateDeviceList();
            HIDAPI_FinishUpdatingDevices();
            return;
        }
#endif
        if (SDL_HIDAPI_change_count != count) {
]==])

  set(_dj "${sdl_source_dir}/src/joystick/windows/SDL_dinputjoystick.c")
  _aurora_sdl3_replace("${_dj}" "Windows: controller detection thread (DirectInput list)"
[==[void SDL_DINPUT_JoystickDetect(JoyStick_DeviceData **pContext)
{
    if (!dinput) {
        return;
    }

    IDirectInput8_EnumDevices(dinput, DI8DEVCLASS_GAMECTRL, EnumJoystickDetectCallback, pContext, DIEDFL_ATTACHEDONLY);
}
]==]
[==[void SDL_DINPUT_JoystickDetect(JoyStick_DeviceData **pContext)
{
    if (!dinput) {
        return;
    }

    IDirectInput8_EnumDevices(dinput, DI8DEVCLASS_GAMECTRL, EnumJoystickDetectCallback, pContext, DIEDFL_ATTACHEDONLY);
}

#ifdef SDL_JOYSTICK_ENUM_THREAD
/* WiiCompiled (AuroraSDL3Patches.cmake): EnumJoystickDetectCallback in two halves. The enumeration thread asks
   DirectInput for the attached game controllers and their path, VID/PID and name (SDL_DINPUT_JoystickGather, with a
   DirectInput object of the thread's own); the update makes the joysticks of that list as the callback did
   (SDL_DINPUT_JoystickDetectFound). */
struct SDL_DINPUT_Found
{
    DIDEVICEINSTANCE instance;
    char *path;
    Uint16 vendor;
    Uint16 product;
    char *name; /* DIPROP_PRODUCTNAME, NULL if it could not be read */
};

typedef struct
{
    SDL_DINPUT_Found *found;
    int count;
    int capacity;
} SDL_DINPUT_GatherData;

static LPDIRECTINPUT8 gather_dinput = NULL;

static BOOL CALLBACK EnumJoystickGatherCallback(LPCDIDEVICEINSTANCE pDeviceInstance, LPVOID pContext)
{
    SDL_DINPUT_GatherData *data = (SDL_DINPUT_GatherData *)pContext;
    LPDIRECTINPUTDEVICE8 device = NULL;
    SDL_DINPUT_Found found;
    DIPROPSTRING dipstr;

    if (!(pDeviceInstance->dwDevType & DIDEVTYPE_HID)) {
        return DIENUM_CONTINUE;
    }
    if (FAILED(IDirectInput8_CreateDevice(gather_dinput, &pDeviceInstance->guidInstance, &device, NULL))) {
        return DIENUM_CONTINUE;
    }
    SDL_zero(found);
    if (QueryDevicePath(device, &found.path) && QueryDeviceInfo(device, &found.vendor, &found.product)) {
        dipstr.diph.dwSize = sizeof(dipstr);
        dipstr.diph.dwHeaderSize = sizeof(dipstr.diph);
        dipstr.diph.dwObj = 0;
        dipstr.diph.dwHow = DIPH_DEVICE;
        if (SUCCEEDED(IDirectInputDevice8_GetProperty(device, DIPROP_PRODUCTNAME, &dipstr.diph))) {
            found.name = WIN_StringToUTF8W(dipstr.wsz);
        }
        if (data->count == data->capacity) {
            const int capacity = data->capacity ? data->capacity * 2 : 8;
            SDL_DINPUT_Found *grown = (SDL_DINPUT_Found *)SDL_realloc(data->found, capacity * sizeof(*grown));
            if (grown) {
                data->found = grown;
                data->capacity = capacity;
            }
        }
        if (data->count < data->capacity) {
            SDL_memcpy(&found.instance, pDeviceInstance, sizeof(DIDEVICEINSTANCE));
            data->found[data->count++] = found;
            found.path = NULL;
            found.name = NULL;
        }
    }
    SDL_free(found.path);
    SDL_free(found.name);
    IDirectInputDevice8_Release(device);
    return DIENUM_CONTINUE;
}

/* The enumeration thread. False if DirectInput could not list the devices. */
bool SDL_DINPUT_JoystickGather(SDL_DINPUT_Found **found, int *count)
{
    SDL_DINPUT_GatherData data;
    HRESULT result;

    *found = NULL;
    *count = 0;
    if (!dinput) {
        return true; /* DirectInput is off */
    }
    if (!gather_dinput) {
        result = CoCreateInstance(&CLSID_DirectInput8, NULL, CLSCTX_INPROC_SERVER, &IID_IDirectInput8, (LPVOID *)&gather_dinput);
        if (FAILED(result)) {
            gather_dinput = NULL;
            return false;
        }
        result = IDirectInput8_Initialize(gather_dinput, GetModuleHandle(NULL), DIRECTINPUT_VERSION);
        if (FAILED(result)) {
            IDirectInput8_Release(gather_dinput);
            gather_dinput = NULL;
            return false;
        }
    }
    SDL_zero(data);
    result = IDirectInput8_EnumDevices(gather_dinput, DI8DEVCLASS_GAMECTRL, EnumJoystickGatherCallback, &data, DIEDFL_ATTACHEDONLY);
    *found = data.found;
    *count = data.count;
    return SUCCEEDED(result);
}

/* The enumeration thread, as it ends. */
void SDL_DINPUT_JoystickGatherDone(void)
{
    if (gather_dinput) {
        IDirectInput8_Release(gather_dinput);
        gather_dinput = NULL;
    }
}

void SDL_DINPUT_FreeFound(SDL_DINPUT_Found *found, int count)
{
    int i;

    for (i = 0; i < count; ++i) {
        SDL_free(found[i].path);
        SDL_free(found[i].name);
    }
    SDL_free(found);
}

static void DetectFoundJoystick(JoyStick_DeviceData **pContext, const SDL_DINPUT_Found *found)
{
    JoyStick_DeviceData *pNewJoystick = NULL;
    JoyStick_DeviceData *pPrevJoystick = NULL;
    const Uint16 vendor = found->vendor;
    const Uint16 product = found->product;
    const Uint16 version = 0;
    const char *hidPath = found->path;
    char *manufacturer_string = NULL;
    char *product_string = NULL;

    /* QueryDeviceName */
#ifdef SDL_JOYSTICK_HIDAPI
    manufacturer_string = HIDAPI_GetDeviceManufacturerName(vendor, product);
    product_string = HIDAPI_GetDeviceProductName(vendor, product);
#endif
    if (!product_string) {
        SDL_free(manufacturer_string);
        manufacturer_string = NULL;
        if (!found->name) {
            goto done;
        }
        product_string = SDL_strdup(found->name);
        if (!product_string) {
            goto done;
        }
    }

    if (SDL_IsXInputDevice(vendor, product, hidPath) ||
        SDL_ShouldIgnoreJoystick(vendor, product, version, product_string) ||
        SDL_JoystickHandledByAnotherDriver(&SDL_WINDOWS_JoystickDriver, vendor, product, version, product_string)) {
        goto done;
    }

    pNewJoystick = *pContext;
    while (pNewJoystick) {
        // update GUIDs of joysticks with matching paths, in case they're not open yet
        if (SDL_strcmp(pNewJoystick->path, hidPath) == 0) {
            // if we are replacing the front of the list then update it
            if (pNewJoystick == *pContext) {
                *pContext = pNewJoystick->pNext;
            } else if (pPrevJoystick) {
                pPrevJoystick->pNext = pNewJoystick->pNext;
            }

            // Update with new guid/etc, if it has changed
            SDL_memcpy(&pNewJoystick->dxdevice, &found->instance, sizeof(DIDEVICEINSTANCE));

            pNewJoystick->pNext = SYS_Joystick;
            SYS_Joystick = pNewJoystick;
            goto done;
        }

        pPrevJoystick = pNewJoystick;
        pNewJoystick = pNewJoystick->pNext;
    }

    pNewJoystick = (JoyStick_DeviceData *)SDL_calloc(1, sizeof(JoyStick_DeviceData));
    if (!pNewJoystick) {
        goto done;
    }

    pNewJoystick->steam_virtual_gamepad_slot = GetSteamVirtualGamepadSlot(vendor, product, hidPath);
    SDL_strlcpy(pNewJoystick->path, hidPath, SDL_arraysize(pNewJoystick->path));
    SDL_memcpy(&pNewJoystick->dxdevice, &found->instance, sizeof(DIDEVICEINSTANCE));

    pNewJoystick->joystickname = SDL_CreateJoystickName(vendor, product, manufacturer_string, product_string);
    if (!pNewJoystick->joystickname) {
        SDL_free(pNewJoystick);
        goto done;
    }

    if (vendor && product) {
        pNewJoystick->guid = SDL_CreateJoystickGUID(SDL_HARDWARE_BUS_USB, vendor, product, version, manufacturer_string, product_string, 0, 0);
    } else {
        pNewJoystick->guid = SDL_CreateJoystickGUID(SDL_HARDWARE_BUS_BLUETOOTH, vendor, product, version, manufacturer_string, product_string, 0, 0);
    }

    WINDOWS_AddJoystickDevice(pNewJoystick);

done:
    SDL_free(manufacturer_string);
    SDL_free(product_string);
}

/* The update: SDL_DINPUT_JoystickDetect over the enumeration thread's list. */
void SDL_DINPUT_JoystickDetectFound(JoyStick_DeviceData **pContext, const SDL_DINPUT_Found *found, int count)
{
    int i;

    for (i = 0; i < count; ++i) {
        DetectFoundJoystick(pContext, &found[i]);
    }
}
#endif // SDL_JOYSTICK_ENUM_THREAD
]==])

  set(_wj "${sdl_source_dir}/src/joystick/windows/SDL_windowsjoystick.c")
  _aurora_sdl3_replace("${_wj}" "Windows: controller detection thread (thread)"
[==[// detect any new joysticks being inserted into the system
void WINDOWS_JoystickDetect(void)
{
    JoyStick_DeviceData *pCurList = NULL;

    // only enum the devices if the joystick thread told us something changed
    if (!WindowsDeviceChanged()) {
        return; // thread hasn't signaled, nothing to do right now.
    }
]==]
[==[#ifdef SDL_JOYSTICK_ENUM_THREAD
/* WiiCompiled (AuroraSDL3Patches.cmake): the enumeration thread. A device change asks it for HIDAPI's list (when
   HIDAPI is in use) and DirectInput's; SDL_UpdateJoysticks takes the newest finished pair at its detection step,
   HIDAPI_JoystickDetect applies the first and WINDOWS_JoystickDetect the second, in that order (a pair whose HIDAPI
   list was not applied waits for the next update). Started by WINDOWS_JoystickInit's first detection, which waits
   for the thread's first DirectInput list at most SDL_JOYSTICK_ENUM_FIRST_WAIT_MS (a HID device that never answers
   DirectInput held the window 11-21 s there: bug report #510; a list that comes later is applied by an update, as
   after a device change), or at the first update when that did not start it. HIDAPI's own first detection stays
   synchronous. */
#define SDL_JOYSTICK_ENUM_FIRST_WAIT_MS 3000
extern bool SDL_DINPUT_JoystickGather(SDL_DINPUT_Found **found, int *count);
extern void SDL_DINPUT_JoystickGatherDone(void);
extern void SDL_DINPUT_FreeFound(SDL_DINPUT_Found *found, int count);
extern void SDL_DINPUT_JoystickDetectFound(JoyStick_DeviceData **pContext, const SDL_DINPUT_Found *found, int count);
extern bool HIDAPI_JoystickEnumWantsList(void);

typedef struct SDL_JoystickEnumBatch
{
    bool has_hid;
    struct SDL_hid_device_info *hid;
    bool dinput_ok;
    SDL_DINPUT_Found *dinput;
    int dinput_count;
} SDL_JoystickEnumBatch;

static SDL_Mutex *s_enum_lock = NULL;
static SDL_Condition *s_enum_cond = NULL;
static SDL_Condition *s_enum_done = NULL; /* a list was published (s_enum_lock) */
static SDL_Thread *s_enum_thread = NULL;
static bool s_enum_tried = false;
static bool s_enum_started = false;
static bool s_enum_quit = false;
static bool s_enum_requested = false;
static bool s_enum_want_hid = false;
static bool s_enum_first_late = false; /* the first DirectInput list was not waited for and has not come (s_enum_lock) */
static SDL_JoystickEnumBatch *s_enum_published = NULL; /* finished, not taken yet (s_enum_lock) */
static SDL_JoystickEnumBatch *s_enum_current = NULL;   /* being applied (joysticks locked) */
static bool s_enum_hid_taken = false;
static bool s_enum_dinput_taken = false;

static void SDL_JoystickEnumFreeBatch(SDL_JoystickEnumBatch *batch)
{
    if (batch) {
        SDL_hid_free_enumeration(batch->hid);
        SDL_DINPUT_FreeFound(batch->dinput, batch->dinput_count);
        SDL_free(batch);
    }
}

static int SDLCALL SDL_JoystickEnumThread(void *unused)
{
    const bool coinitialized = SUCCEEDED(WIN_CoInitialize());

    SDL_LockMutex(s_enum_lock);
    for (;;) {
        SDL_JoystickEnumBatch *batch;
        bool want_hid;

        while (!s_enum_requested && !s_enum_quit) {
            SDL_WaitCondition(s_enum_cond, s_enum_lock);
        }
        if (s_enum_quit) {
            break;
        }
        s_enum_requested = false;
        want_hid = s_enum_want_hid;
        SDL_UnlockMutex(s_enum_lock);

        batch = (SDL_JoystickEnumBatch *)SDL_calloc(1, sizeof(*batch));
        if (batch) {
            if (want_hid) {
                batch->has_hid = true;
                batch->hid = SDL_hid_enumerate(0, 0);
            }
            batch->dinput_ok = SDL_DINPUT_JoystickGather(&batch->dinput, &batch->dinput_count);
        }

        SDL_LockMutex(s_enum_lock);
        if (batch) {
            SDL_JoystickEnumFreeBatch(s_enum_published);
            s_enum_published = batch;
            s_enum_first_late = false;
            SDL_BroadcastCondition(s_enum_done);
        }
    }
    SDL_UnlockMutex(s_enum_lock);

    SDL_DINPUT_JoystickGatherDone();
    if (coinitialized) {
        WIN_CoUninitialize();
    }
    return 0;
}

bool SDL_JoystickEnumAsync(void)
{
    return s_enum_started;
}

void SDL_JoystickEnumRequest(void)
{
    if (!s_enum_started) {
        return;
    }
    SDL_LockMutex(s_enum_lock);
    s_enum_requested = true;
    s_enum_want_hid = HIDAPI_JoystickEnumWantsList();
    SDL_SignalCondition(s_enum_cond);
    SDL_UnlockMutex(s_enum_lock);
}

/* Starts the enumeration thread, once (not with SDL_JOYSTICK_ENUM_THREAD=0). */
static void SDL_JoystickEnumStart(void)
{
    if (s_enum_started || s_enum_tried) {
        return;
    }
    s_enum_tried = true;
    if (!SDL_GetHintBoolean("SDL_JOYSTICK_ENUM_THREAD", true)) {
        return;
    }
    s_enum_lock = SDL_CreateMutex();
    s_enum_cond = SDL_CreateCondition();
    s_enum_done = SDL_CreateCondition();
    if (s_enum_lock && s_enum_cond && s_enum_done) {
        s_enum_quit = false;
        s_enum_requested = false;
        s_enum_thread = SDL_CreateThread(SDL_JoystickEnumThread, "SDL device enum", NULL);
    }
    if (!s_enum_thread) {
        SDL_DestroyCondition(s_enum_done);
        SDL_DestroyCondition(s_enum_cond);
        SDL_DestroyMutex(s_enum_lock);
        s_enum_done = NULL;
        s_enum_cond = NULL;
        s_enum_lock = NULL;
        return;
    }
    s_enum_started = true;
}

/* WINDOWS_JoystickInit's first detection: starts the thread and asks it for DirectInput's list alone (HIDAPI made
   its own already), waiting for it at most SDL_JOYSTICK_ENUM_FIRST_WAIT_MS. The list when it came in time (the caller
   frees it), else NULL: an update applies it once it is there. */
static SDL_JoystickEnumBatch *SDL_JoystickEnumFirst(void)
{
    SDL_JoystickEnumBatch *batch = NULL;
    Uint64 deadline;

    SDL_JoystickEnumStart();
    if (!s_enum_started) {
        return NULL;
    }
    deadline = SDL_GetTicks() + SDL_JOYSTICK_ENUM_FIRST_WAIT_MS;
    SDL_LockMutex(s_enum_lock);
    s_enum_requested = true;
    s_enum_want_hid = false;
    SDL_SignalCondition(s_enum_cond);
    while (!s_enum_published) {
        const Uint64 now = SDL_GetTicks();
        if (now >= deadline) {
            break;
        }
        SDL_WaitConditionTimeout(s_enum_done, s_enum_lock, (Sint32)(deadline - now));
    }
    batch = s_enum_published;
    s_enum_published = NULL;
    s_enum_first_late = !batch;
    SDL_UnlockMutex(s_enum_lock);
    if (!batch) {
        SDL_LogWarn(SDL_LOG_CATEGORY_INPUT,
                    "DirectInput did not list its game controllers in %d ms (a device that does not answer?): "
                    "they come once it does",
                    SDL_JOYSTICK_ENUM_FIRST_WAIT_MS);
    }
    return batch;
}

void SDL_JoystickEnumBeginUpdate(void)
{
    if (!s_enum_started) {
        SDL_JoystickEnumStart();
        if (!s_enum_started) {
            return;
        }
    }

    SDL_LockMutex(s_enum_lock);
    if (s_enum_published) {
        SDL_JoystickEnumFreeBatch(s_enum_current); /* one never applied whole, replaced by a newer one */
        s_enum_current = s_enum_published;
        s_enum_published = NULL;
        s_enum_hid_taken = false;
        s_enum_dinput_taken = false;
    }
    SDL_UnlockMutex(s_enum_lock);
}

void SDL_JoystickEnumEndUpdate(void)
{
    if (s_enum_current && (s_enum_hid_taken || !s_enum_current->has_hid) && s_enum_dinput_taken) {
        SDL_JoystickEnumFreeBatch(s_enum_current);
        s_enum_current = NULL;
    }
}

bool SDL_JoystickEnumTakeHID(struct SDL_hid_device_info **devs)
{
    *devs = NULL;
    if (!s_enum_current || !s_enum_current->has_hid || s_enum_hid_taken) {
        return false;
    }
    *devs = s_enum_current->hid;
    s_enum_current->hid = NULL;
    s_enum_hid_taken = true;
    return true;
}

bool SDL_JoystickEnumTakeDInput(const SDL_DINPUT_Found **found, int *count, bool *ok)
{
    if (!s_enum_current || s_enum_dinput_taken || (s_enum_current->has_hid && !s_enum_hid_taken)) {
        return false;
    }
    *found = s_enum_current->dinput;
    *count = s_enum_current->dinput_count;
    *ok = s_enum_current->dinput_ok;
    s_enum_dinput_taken = true;
    return true;
}

/* Whether the first DirectInput list is still to come (SDL_JoystickEnumFirst gave up waiting): DirectInput is busy
   with a device that does not answer, holding dinput8's lock, which any other DirectInput call waits for. */
bool SDL_JoystickEnumDInputLate(void)
{
    bool late = false;

    if (s_enum_started) {
        SDL_LockMutex(s_enum_lock);
        late = s_enum_first_late;
        SDL_UnlockMutex(s_enum_lock);
    }
    return late;
}

void SDL_JoystickEnumQuit(void)
{
    if (s_enum_started) {
        SDL_LockMutex(s_enum_lock);
        s_enum_quit = true;
        SDL_SignalCondition(s_enum_cond);
        SDL_UnlockMutex(s_enum_lock);
        SDL_WaitThread(s_enum_thread, NULL);
        s_enum_thread = NULL;
        SDL_JoystickEnumFreeBatch(s_enum_published);
        s_enum_published = NULL;
        SDL_JoystickEnumFreeBatch(s_enum_current);
        s_enum_current = NULL;
        SDL_DestroyCondition(s_enum_done);
        SDL_DestroyCondition(s_enum_cond);
        SDL_DestroyMutex(s_enum_lock);
        s_enum_done = NULL;
        s_enum_cond = NULL;
        s_enum_lock = NULL;
        s_enum_started = false;
        s_enum_first_late = false;
    }
    s_enum_tried = false;
}
#endif // SDL_JOYSTICK_ENUM_THREAD

// detect any new joysticks being inserted into the system
void WINDOWS_JoystickDetect(void)
{
    JoyStick_DeviceData *pCurList = NULL;
#ifdef SDL_JOYSTICK_ENUM_THREAD
    const SDL_DINPUT_Found *enum_found = NULL;
    int enum_count = 0;
    bool enum_ok = false;
    bool enum_async = SDL_JoystickEnumAsync();
    SDL_JoystickEnumBatch *enum_first = NULL;
    bool enum_skip = false; /* the first detection, without DirectInput's list in time */

    if (!enum_async && !s_enum_tried && WindowsDeviceChanged()) {
        /* WiiCompiled: the first detection (WINDOWS_JoystickInit) takes DirectInput's list from the enumeration
           thread, waiting for it at most SDL_JOYSTICK_ENUM_FIRST_WAIT_MS; without one by then, the joysticks are made
           without DirectInput's, and an update adds them once the list is there. */
        enum_first = SDL_JoystickEnumFirst();
        enum_async = SDL_JoystickEnumAsync();
        if (enum_async) {
            s_lastDeviceChange = WIN_GetLastDeviceNotification();
            if (enum_first) {
                enum_found = enum_first->dinput;
                enum_count = enum_first->dinput_count;
                enum_ok = enum_first->dinput_ok;
            } else {
                enum_skip = true;
            }
        }
    } else if (enum_async) {
        /* WiiCompiled: a change asks the enumeration thread for the lists; the joysticks are made again once a
           finished one is there. */
        if (WindowsDeviceChanged()) {
            s_lastDeviceChange = WIN_GetLastDeviceNotification();
            SDL_JoystickEnumRequest();
        }
        if (!SDL_JoystickEnumTakeDInput(&enum_found, &enum_count, &enum_ok)) {
            return;
        }
    } else
#endif
    // only enum the devices if the joystick thread told us something changed
    if (!WindowsDeviceChanged()) {
        return; // thread hasn't signaled, nothing to do right now.
    }
]==])
  _aurora_sdl3_replace("${_wj}" "Windows: controller detection thread (DirectInput list applied)"
[==[    s_lastDeviceChange = WIN_GetLastDeviceNotification();

    pCurList = SYS_Joystick;
    SYS_Joystick = NULL;

    // Look for DirectInput joysticks, wheels, head trackers, gamepads, etc..
    SDL_DINPUT_JoystickDetect(&pCurList);
]==]
[==[#ifdef SDL_JOYSTICK_ENUM_THREAD
    if (!enum_async)
#endif
    s_lastDeviceChange = WIN_GetLastDeviceNotification();

    pCurList = SYS_Joystick;
    SYS_Joystick = NULL;

    // Look for DirectInput joysticks, wheels, head trackers, gamepads, etc..
#ifdef SDL_JOYSTICK_ENUM_THREAD
    if (enum_async && enum_ok) {
        SDL_DINPUT_JoystickDetectFound(&pCurList, enum_found, enum_count);
    } else if (!enum_skip)
#endif
    SDL_DINPUT_JoystickDetect(&pCurList);
#ifdef SDL_JOYSTICK_ENUM_THREAD
    SDL_JoystickEnumFreeBatch(enum_first); /* (the first detection's list, applied) */
#endif
]==])

  # GameCube adapter: waited for while another program has it. The adapter answers one program at a time (WinUSB, and
  # libusb's claim elsewhere), and SDL opened a device only when it first saw it: with Brawl Online's launcher in
  # controller mode, or Dolphin, still holding the adapter then, the game had no GameCube controllers until it was
  # started again or the adapter plugged in again. Now a thread tries it once a second (its open lists the USB devices,
  # ~40 ms, too long for the thread that pumps events) and the next update takes the opened device. The thread is there
  # only while an adapter is waited for. Dolphin does the same every 500 ms.
  set(_hj "${sdl_source_dir}/src/joystick/hidapi/SDL_hidapijoystick.c")
  _aurora_sdl3_replace("${_hj}" "GameCube adapter waited for (thread)"
[==[static void HIDAPI_SetupDeviceDriver(SDL_HIDAPI_Device *device, bool *removed) SDL_NO_THREAD_SAFETY_ANALYSIS // We unlock]==]
[==[/* WiiCompiled (AuroraSDL3Patches.cmake): a GameCube adapter another program has is tried again until it is free. */
#ifdef SDL_JOYSTICK_HIDAPI_GAMECUBE
#define HIDAPI_WAIT_RETRY_MS 1000
static struct
{
    SDL_Thread *thread;
    SDL_Semaphore *quit;
    char *path;
    SDL_hid_device *dev; /* read once the thread has ended */
} s_wait; /* joysticks locked */

static int SDLCALL HIDAPI_WaitThread(void *unused)
{
    while (!SDL_WaitSemaphoreTimeout(s_wait.quit, HIDAPI_WAIT_RETRY_MS)) {
        s_wait.dev = SDL_hid_open_path(s_wait.path);
        if (s_wait.dev) {
            break;
        }
    }
    return 0;
}

/* Ends the wait (an open in progress is waited for), and closes a device it got that nothing took. */
static void HIDAPI_StopWaiting(void)
{
    if (s_wait.thread) {
        SDL_SignalSemaphore(s_wait.quit);
        SDL_WaitThread(s_wait.thread, NULL);
        SDL_DestroySemaphore(s_wait.quit);
        SDL_free(s_wait.path);
        if (s_wait.dev) {
            SDL_hid_close(s_wait.dev);
        }
        SDL_zero(s_wait);
    }
}

/* The device the wait opened for this path, else NULL. */
static SDL_hid_device *HIDAPI_TakeWaited(const char *path)
{
    SDL_hid_device *dev = NULL;
    if (s_wait.thread && SDL_GetThreadState(s_wait.thread) == SDL_THREAD_COMPLETE && SDL_strcmp(s_wait.path, path) == 0) {
        dev = s_wait.dev;
        s_wait.dev = NULL;
        HIDAPI_StopWaiting();
    }
    return dev;
}

static void HIDAPI_SetupDeviceDriver(SDL_HIDAPI_Device *device, bool *removed);

/* Every update: starts a wait for an adapter that could not be opened, sets up the one a wait opened. */
static void HIDAPI_UpdateWaiting(void)
{
    SDL_HIDAPI_Device *device;
    bool removed;

    for (device = SDL_HIDAPI_devices; device; device = device->next) {
        if (!device->dev && !device->driver && !device->broken && SDL_HIDAPI_DriverGameCube.enabled &&
            SDL_HIDAPI_DriverGameCube.IsSupportedDevice(device, device->name, device->type, device->vendor_id, device->product_id, device->version, device->interface_number, device->interface_class, device->interface_subclass, device->interface_protocol)) {
            break;
        }
    }
    if (s_wait.thread) {
        const bool same = device && SDL_strcmp(s_wait.path, device->path) == 0;
        if (SDL_GetThreadState(s_wait.thread) != SDL_THREAD_COMPLETE) {
            if (!same) {
                SDL_SignalSemaphore(s_wait.quit); /* unplugged meanwhile */
            }
            return;
        }
        if (same) {
            SDL_LogWarn(SDL_LOG_CATEGORY_INPUT, "GameCube adapter: free now, opened");
            HIDAPI_SetupDeviceDriver(device, &removed);
        }
        HIDAPI_StopWaiting();
    } else if (device && HIDAPI_GetDeviceDriver(device)) {
        SDL_LogWarn(SDL_LOG_CATEGORY_INPUT, "GameCube adapter: could not be opened (another program has it?), tried again every second");
        s_wait.path = SDL_strdup(device->path);
        s_wait.quit = SDL_CreateSemaphore(0);
        if (s_wait.path && s_wait.quit) {
            s_wait.thread = SDL_CreateThread(HIDAPI_WaitThread, "SDL adapter wait", NULL);
        }
        if (!s_wait.thread) {
            SDL_DestroySemaphore(s_wait.quit);
            SDL_free(s_wait.path);
            SDL_zero(s_wait);
        }
    }
}
#endif // SDL_JOYSTICK_HIDAPI_GAMECUBE

static void HIDAPI_SetupDeviceDriver(SDL_HIDAPI_Device *device, bool *removed) SDL_NO_THREAD_SAFETY_ANALYSIS // We unlock]==])
  _aurora_sdl3_replace("${_hj}" "GameCube adapter waited for (opened device taken)"
[==[            // Wait a little bit for the device to initialize
            SDL_Delay(10);

            dev = SDL_hid_open_path(device->path);

            if (dev == NULL) {]==]
[==[#ifdef SDL_JOYSTICK_HIDAPI_GAMECUBE
            dev = HIDAPI_TakeWaited(device->path); /* WiiCompiled */
#else
            dev = NULL;
#endif
            if (dev == NULL) {
                // Wait a little bit for the device to initialize
                SDL_Delay(10);

                dev = SDL_hid_open_path(device->path);
            }

            if (dev == NULL) {]==])
  _aurora_sdl3_replace("${_hj}" "GameCube adapter waited for (update)"
[==[    // Prepare the existing device list
    if (HIDAPI_StartUpdatingDevices()) {
        for (device = SDL_HIDAPI_devices; device; device = device->next) {]==]
[==[    // Prepare the existing device list
    if (HIDAPI_StartUpdatingDevices()) {
#ifdef SDL_JOYSTICK_HIDAPI_GAMECUBE
        HIDAPI_UpdateWaiting(); /* WiiCompiled */
#endif
        for (device = SDL_HIDAPI_devices; device; device = device->next) {]==])
  _aurora_sdl3_replace("${_hj}" "GameCube adapter waited for (quit)"
[==[    SDL_HIDAPI_QuitRumble();

    while (SDL_HIDAPI_devices) {]==]
[==[    SDL_HIDAPI_QuitRumble();

#ifdef SDL_JOYSTICK_HIDAPI_GAMECUBE
    HIDAPI_StopWaiting(); /* WiiCompiled */
#endif

    while (SDL_HIDAPI_devices) {]==])

  # The haptic subsystem's DirectInput (aurora initializes it with the joysticks) lists the force feedback devices
  # with DirectInput too, right after the joysticks' first detection: while that detection's DirectInput list is still
  # to come, it would wait for the same device (dinput8's lock) as long as the window did before. It starts without
  # DirectInput then, as with SDL_JOYSTICK_DIRECTINPUT=0 (controllers rumble through their joystick drivers, not this).
  set(_dh "${sdl_source_dir}/src/haptic/windows/SDL_dinputhaptic.c")
  _aurora_sdl3_replace("${_dh}" "Windows: haptics without DirectInput while its first joystick list is late"
[==[    if (!SDL_GetHintBoolean(SDL_HINT_JOYSTICK_DIRECTINPUT, true)) {
        // In some environments, IDirectInput8_Initialize / _EnumDevices can take a minute even with no controllers.
        return true;
    }

    ret = WIN_CoInitialize();
]==]
[==[    if (!SDL_GetHintBoolean(SDL_HINT_JOYSTICK_DIRECTINPUT, true)) {
        // In some environments, IDirectInput8_Initialize / _EnumDevices can take a minute even with no controllers.
        return true;
    }

#ifdef SDL_JOYSTICK_ENUM_THREAD
    if (SDL_JoystickEnumDInputLate()) {
        /* WiiCompiled (AuroraSDL3Patches.cmake): DirectInput is stuck on a device that does not answer (the
           joysticks' first list is late); its calls would wait for it. */
        SDL_LogWarn(SDL_LOG_CATEGORY_INPUT, "Haptic: DirectInput is busy with a device that does not answer: "
                                            "force feedback devices through DirectInput are off");
        return true;
    }
#endif

    ret = WIN_CoInitialize();
]==])

  # Vulkan: pipelines go through a VkPipelineCache kept in a file (Brawl Online bug report #646, 2026-12-12: on Ubuntu
  # with an NVIDIA RTX A5000, every start built its ~3,900 cached pipelines at 60-120 ms each, 18-35 s of shader
  # compiling, as if nothing had ever been built before). SDL passed no pipeline cache, so a start was quick only
  # while the driver's own disk cache still held this game's shaders; that cache is shared with every other program
  # and Dolphin, has its own size limit and is the driver's to keep or drop. Dolphin keeps its own VkPipelineCache for
  # the same reason. Aurora names the file in the hint "WiiCompiled.vulkan.pipeline_cache_file" before the device is
  # made (no hint or an empty one: no cache, as before), and saves the cache's data into it itself
  # (vkGetPipelineCacheData through the handle in "WiiCompiled.vulkan.pipeline_cache"). The file is a 24-byte header
  # (magic "WCVKPC1", CRC-32 of the data, its size) and the driver's data; data from another GPU or driver version
  # (its Vulkan header names the vendor, device and pipelineCacheUUID), a torn or damaged file, or one over
  # 1.5 GiB (512 MiB on Android) is left out and the cache starts empty. The file is the hint's name with the GPU's
  # vendor and device ids, "WiiCompiled.vulkan.pipeline_cache_path": with one file for all, a laptop that started once
  # on its other GPU had lost the first one's pipelines (Brawl Online bug report #1248), and Intel's driver needs over
  # 70 KB a pipeline, 542 MiB for 7,400, which was written at every start and never read. A file without ids, of an
  # older version, is read when the GPU has none of its own; "..._older_file" says it is this GPU's, to be renamed. "WiiCompiled.vulkan.pipeline_cache_loaded" is the bytes it started from,
  # "WiiCompiled.vulkan.pipeline_cache_status" why it started empty.
  _aurora_sdl3_replace("${_vk}" "Vulkan pipeline cache (renderer field)"
[==[    VkPhysicalDeviceDriverPropertiesKHR physicalDeviceDriverProperties;
    VkDevice logicalDevice;
]==]
[==[    VkPhysicalDeviceDriverPropertiesKHR physicalDeviceDriverProperties;
    VkDevice logicalDevice;
    VkPipelineCache wiiPipelineCache; /* WiiCompiled: AuroraSDL3Patches.cmake, Vulkan pipeline cache */
]==])
  # A tree patched before the cache was one file per GPU (bug report #1248): its text is brought up to the patch's below.
  _aurora_sdl3_update("${_vk}" "Vulkan pipeline cache (a file per GPU, 1 of 4)"
[==[            size_t fileSize = 0;
            Uint8 *file = (Uint8 *)SDL_LoadFile(cachePath, &fileSize);
            const Uint8 *seed = NULL;
            size_t seedSize = 0;
            const char *status = "loaded";
            const VkPhysicalDeviceProperties *gpu = &renderer->physicalDeviceProperties.properties;
]==]
[==[            const VkPhysicalDeviceProperties *gpu = &renderer->physicalDeviceProperties.properties;
#ifdef SDL_PLATFORM_ANDROID
            const Uint64 maxSize = (Uint64)512 << 20;
#else
            const Uint64 maxSize = (Uint64)1536 << 20;
#endif
            /* "<name>_<vendor>_<device>.bin": a PC with two GPUs keeps both. A file of an older version has no ids. */
            char *ownPath = NULL;
            const size_t pathLength = SDL_strlen(cachePath);
            const int stem = (int)(pathLength > 4 && SDL_strcmp(cachePath + pathLength - 4, ".bin") == 0 ? pathLength - 4 : pathLength);
            if (SDL_asprintf(&ownPath, "%.*s_%04x_%04x.bin", stem, cachePath, (unsigned)gpu->vendorID, (unsigned)gpu->deviceID) < 0) {
                ownPath = NULL;
            }
            size_t fileSize = 0;
            Uint8 *file = ownPath != NULL ? (Uint8 *)SDL_LoadFile(ownPath, &fileSize) : NULL;
            bool olderFile = false;
            if (file == NULL) {
                file = (Uint8 *)SDL_LoadFile(cachePath, &fileSize);
                olderFile = file != NULL;
            }
            bool olderFileIsOurs = false;
            const Uint8 *seed = NULL;
            size_t seedSize = 0;
            const char *status = "loaded";
]==])
  _aurora_sdl3_update("${_vk}" "Vulkan pipeline cache (a file per GPU, 2 of 4)"
[==[                } else if (size > ((Uint64)512 << 20)) {
                    status = "over 512 MiB";
]==]
[==[                } else if (size > maxSize) {
                    status = "over the size limit";
]==])
  _aurora_sdl3_update("${_vk}" "Vulkan pipeline cache (a file per GPU, 3 of 4)"
[==[                    SDL_memcpy(header, file + 24, sizeof(header));
                    if (header[0] < 32]==]
[==[                    SDL_memcpy(header, file + 24, sizeof(header));
                    olderFileIsOurs = olderFile && header[2] == gpu->vendorID && header[3] == gpu->deviceID;
                    if (header[0] < 32]==])
  _aurora_sdl3_update("${_vk}" "Vulkan pipeline cache (a file per GPU, 4 of 4)"
[==[            SDL_free(file);
            SDL_SetPointerProperty(renderer->props, "WiiCompiled.vulkan.pipeline_cache",
]==]
[==[            SDL_free(file);
            SDL_SetStringProperty(renderer->props, "WiiCompiled.vulkan.pipeline_cache_path", ownPath != NULL ? ownPath : cachePath);
            SDL_SetBooleanProperty(renderer->props, "WiiCompiled.vulkan.pipeline_cache_older_file", olderFileIsOurs && ownPath != NULL);
            SDL_SetNumberProperty(renderer->props, "WiiCompiled.vulkan.pipeline_cache_limit", (Sint64)maxSize);
            SDL_free(ownPath);
            SDL_SetPointerProperty(renderer->props, "WiiCompiled.vulkan.pipeline_cache",
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan pipeline cache (create)"
[==[    // FIXME: just move this into this function
    result = (SDL_GPUDevice *)SDL_calloc(1, sizeof(SDL_GPUDevice));
    ASSIGN_DRIVER(VULKAN)
]==]
[==[    /* WiiCompiled: the pipeline cache, seeded from its file (AuroraSDL3Patches.cmake, Vulkan pipeline cache) */
    renderer->wiiPipelineCache = VK_NULL_HANDLE;
    {
        const char *cachePath = SDL_GetHint("WiiCompiled.vulkan.pipeline_cache_file");
        if (cachePath != NULL && cachePath[0] != '\0') {
            const VkPhysicalDeviceProperties *gpu = &renderer->physicalDeviceProperties.properties;
#ifdef SDL_PLATFORM_ANDROID
            const Uint64 maxSize = (Uint64)512 << 20;
#else
            const Uint64 maxSize = (Uint64)1536 << 20;
#endif
            /* "<name>_<vendor>_<device>.bin": a PC with two GPUs keeps both. A file of an older version has no ids. */
            char *ownPath = NULL;
            const size_t pathLength = SDL_strlen(cachePath);
            const int stem = (int)(pathLength > 4 && SDL_strcmp(cachePath + pathLength - 4, ".bin") == 0 ? pathLength - 4 : pathLength);
            if (SDL_asprintf(&ownPath, "%.*s_%04x_%04x.bin", stem, cachePath, (unsigned)gpu->vendorID, (unsigned)gpu->deviceID) < 0) {
                ownPath = NULL;
            }
            size_t fileSize = 0;
            Uint8 *file = ownPath != NULL ? (Uint8 *)SDL_LoadFile(ownPath, &fileSize) : NULL;
            bool olderFile = false;
            if (file == NULL) {
                file = (Uint8 *)SDL_LoadFile(cachePath, &fileSize);
                olderFile = file != NULL;
            }
            bool olderFileIsOurs = false;
            const Uint8 *seed = NULL;
            size_t seedSize = 0;
            const char *status = "loaded";
            if (file == NULL) {
                status = "no file yet";
            } else if (fileSize < 24 || SDL_memcmp(file, "WCVKPC1", 8) != 0) {
                status = "not a pipeline cache file";
            } else {
                Uint32 crc, header[4];
                Uint64 size;
                SDL_memcpy(&crc, file + 8, 4);
                SDL_memcpy(&size, file + 16, 8);
                if (size != fileSize - 24) {
                    status = "torn file (size)";
                } else if (size > maxSize) {
                    status = "over the size limit";
                } else if (SDL_crc32(0, file + 24, (size_t)size) != crc) {
                    status = "damaged file (CRC)";
                } else if (size < 32) {
                    status = "no Vulkan header";
                } else {
                    SDL_memcpy(header, file + 24, sizeof(header));
                    olderFileIsOurs = olderFile && header[2] == gpu->vendorID && header[3] == gpu->deviceID;
                    if (header[0] < 32 || header[0] > size || header[1] != VK_PIPELINE_CACHE_HEADER_VERSION_ONE) {
                        status = "unknown Vulkan header";
                    } else if (header[2] != gpu->vendorID || header[3] != gpu->deviceID ||
                               SDL_memcmp(file + 24 + 16, gpu->pipelineCacheUUID, VK_UUID_SIZE) != 0) {
                        status = "another GPU or driver version";
                    } else {
                        seed = file + 24;
                        seedSize = (size_t)size;
                    }
                }
            }
            VkPipelineCacheCreateInfo cacheInfo;
            SDL_zero(cacheInfo);
            cacheInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
            cacheInfo.initialDataSize = seedSize;
            cacheInfo.pInitialData = seed;
            VkResult cacheResult = renderer->vkCreatePipelineCache(renderer->logicalDevice, &cacheInfo, NULL,
                                                                   &renderer->wiiPipelineCache);
            if (cacheResult != VK_SUCCESS && seedSize != 0) {
                status = "the driver refused its data";
                seedSize = 0;
                cacheInfo.initialDataSize = 0;
                cacheInfo.pInitialData = NULL;
                cacheResult = renderer->vkCreatePipelineCache(renderer->logicalDevice, &cacheInfo, NULL,
                                                              &renderer->wiiPipelineCache);
            }
            if (cacheResult != VK_SUCCESS) {
                status = "vkCreatePipelineCache failed";
                renderer->wiiPipelineCache = VK_NULL_HANDLE;
            }
            SDL_free(file);
            SDL_SetStringProperty(renderer->props, "WiiCompiled.vulkan.pipeline_cache_path", ownPath != NULL ? ownPath : cachePath);
            SDL_SetBooleanProperty(renderer->props, "WiiCompiled.vulkan.pipeline_cache_older_file", olderFileIsOurs && ownPath != NULL);
            SDL_SetNumberProperty(renderer->props, "WiiCompiled.vulkan.pipeline_cache_limit", (Sint64)maxSize);
            SDL_free(ownPath);
            SDL_SetPointerProperty(renderer->props, "WiiCompiled.vulkan.pipeline_cache",
                                   (void *)renderer->wiiPipelineCache);
            SDL_SetNumberProperty(renderer->props, "WiiCompiled.vulkan.pipeline_cache_loaded", (Sint64)seedSize);
            SDL_SetStringProperty(renderer->props, "WiiCompiled.vulkan.pipeline_cache_status", status);
        }
    }

    // FIXME: just move this into this function
    result = (SDL_GPUDevice *)SDL_calloc(1, sizeof(SDL_GPUDevice));
    ASSIGN_DRIVER(VULKAN)
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan pipeline cache (graphics pipelines)"
[==[    // TODO: enable pipeline caching
    vulkanResult = renderer->vkCreateGraphicsPipelines(
        renderer->logicalDevice,
        VK_NULL_HANDLE,
]==]
[==[    vulkanResult = renderer->vkCreateGraphicsPipelines(
        renderer->logicalDevice,
        renderer->wiiPipelineCache, /* WiiCompiled: AuroraSDL3Patches.cmake, Vulkan pipeline cache */
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan pipeline cache (compute pipelines)"
[==[    vulkanResult = renderer->vkCreateComputePipelines(
        renderer->logicalDevice,
        (VkPipelineCache)VK_NULL_HANDLE,
]==]
[==[    vulkanResult = renderer->vkCreateComputePipelines(
        renderer->logicalDevice,
        renderer->wiiPipelineCache, /* WiiCompiled: AuroraSDL3Patches.cmake, Vulkan pipeline cache */
]==])
  _aurora_sdl3_replace("${_vk}" "Vulkan pipeline cache (destroy)"
[==[    renderer->vkDestroyDevice(renderer->logicalDevice, NULL);
    renderer->vkDestroyInstance(renderer->instance, NULL);
]==]
[==[    if (renderer->wiiPipelineCache != VK_NULL_HANDLE) { /* WiiCompiled: AuroraSDL3Patches.cmake */
        renderer->vkDestroyPipelineCache(renderer->logicalDevice, renderer->wiiPipelineCache, NULL);
    }
    renderer->vkDestroyDevice(renderer->logicalDevice, NULL);
    renderer->vkDestroyInstance(renderer->instance, NULL);
]==])

  # Metal: a command buffer can fail after it was submitted (iOS out of GPU memory, or the app in the background).
  # SDL took it as done: an upload in it never happened and nothing said so. Counted in a global property, which
  # gpu.cpp's failed_command_buffers reads, and logged (the first 32 and then every 256th).
  set(_metal "${sdl_source_dir}/src/gpu/metal/SDL_gpu_metal.m")
  _aurora_sdl3_replace("${_metal}" "Metal failed command buffers are reported"
[==[        [metalCommandBuffer->handle addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
          SDL_AtomicIncRef(&metalCommandBuffer->fence->complete);
]==]
[==[        [metalCommandBuffer->handle addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
          if (buffer.status == MTLCommandBufferStatusError) { /* WiiCompiled: AuroraSDL3Patches.cmake */
              static SDL_AtomicInt wiiFailed;
              const int failed = SDL_AddAtomicInt(&wiiFailed, 1) + 1;
              SDL_SetNumberProperty(SDL_GetGlobalProperties(), "WiiCompiled.metal.failed_command_buffers", failed);
              if (failed <= 32 || failed % 256 == 0) {
                  const char *wiiWhy = buffer.error.localizedDescription.UTF8String;
                  SDL_LogError(SDL_LOG_CATEGORY_GPU, "Metal command buffer failed (%d so far, code %ld): %s", failed,
                               (long)buffer.error.code, wiiWhy ? wiiWhy : "no reason given");
              }
          }
          SDL_AtomicIncRef(&metalCommandBuffer->fence->complete);
]==])
endfunction()

# Script mode (FetchContent PATCH_COMMAND).
if (CMAKE_SCRIPT_MODE_FILE AND DEFINED SDL_SOURCE_DIR)
  aurora_sdl3_apply_patches("${SDL_SOURCE_DIR}")
endif ()
