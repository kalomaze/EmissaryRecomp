# Brawl runtime and translated-code build targets.

set(DATA_INIT_FILE "${MKW_RUNTIME_SOURCE_DIR}/../generated/data_sections_init.cpp")
set(DATA_INIT_BLOB_ASM "${MKW_RUNTIME_SOURCE_DIR}/../generated/data_sections_init_blobs.S")
# MKW_POYO: no translation; main.dol is read from the disc at run time (src/poyo/poyo_bridge.cpp).
if(EXISTS "${DATA_INIT_FILE}" AND NOT MKW_POYO)
    list(APPEND SOURCES "${DATA_INIT_FILE}")
endif()
# Crash-report symbolization table emitted by generate-data-init. The stub
# (deliberately outside the globbed src/ tree so it is never picked up twice)
# keeps link succeeding when the generated table has not been produced yet.
set(GUEST_SYMBOL_TABLE_FILE "${MKW_RUNTIME_SOURCE_DIR}/../generated/guest_symbol_table.cpp")
if(EXISTS "${GUEST_SYMBOL_TABLE_FILE}" AND NOT MKW_POYO)
    list(APPEND SOURCES "${GUEST_SYMBOL_TABLE_FILE}")
else()
    list(APPEND SOURCES "${MKW_RUNTIME_SOURCE_DIR}/cmake/guest_symbol_table_stub.cpp")
endif()
if(EXISTS "${DATA_INIT_BLOB_ASM}" AND NOT MKW_POYO)
    enable_language(ASM)
    set_source_files_properties("${DATA_INIT_BLOB_ASM}" PROPERTIES LANGUAGE ASM SKIP_UNITY_BUILD_INCLUSION ON)
    list(APPEND SOURCES "${DATA_INIT_BLOB_ASM}")
endif()
list(REMOVE_DUPLICATES SOURCES)

if(MKW_PLATFORM_MACOS)
    find_library(MKW_IOKIT_FRAMEWORK IOKit REQUIRED)
    find_library(MKW_COREFOUNDATION_FRAMEWORK CoreFoundation REQUIRED)
    find_library(MKW_COREAUDIO_FRAMEWORK CoreAudio REQUIRED)
endif()

function(mkw_apply_common_compile_options target)
    # Runtime code relies on NaN/Inf checks; retain standard floating-point semantics.
    target_compile_options(${target} PRIVATE -pipe)
endfunction()

function(mkw_apply_translated_compile_options target)
    target_compile_options(${target} PRIVATE
        "$<$<CONFIG:Release>:-O2>" ${MKW_TRANSLATED_PPC_FP_OPTIONS} -fno-slp-vectorize -w -pipe)
endfunction()

function(mkw_configure_object_target target)
    if(MKW_POYO)  # generated/RuntimeConfig.h (CMakeLists.txt), before the workspace root
        target_include_directories(${target} PRIVATE "${CMAKE_BINARY_DIR}/poyo-config")
    endif()
    target_include_directories(${target} PRIVATE
        "${MKW_RUNTIME_SOURCE_DIR}/include"
        "${MKW_RUNTIME_SOURCE_DIR}/src"
        # Workspace root, so translator output is spelled "generated/<x>.h"
        # instead of a ../ chain whose depth depends on the includer.
        "${MKW_RUNTIME_SOURCE_DIR}/.."
        "${MKW_RUNTIME_SOURCE_DIR}/../aurora-main/include")
    target_compile_definitions(${target} PRIVATE
        TARGET_PC)
    set_target_properties(${target} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
endfunction()

# Translated shard TUs are the memory-hungry compiles; everything else in the build is
# comparatively small. A dedicated Ninja job pool caps how many of them run at once so the
# global parallelism can use every core for the cheap TUs without the memory ceiling being a
# guess. The pool depth is per-machine (derived from installed RAM by LocalBuild.ps1) and is
# deliberately not part of the canonical flag set: it changes scheduling, never output bytes.
if(MKW_TRANSLATED_COMPILE_JOBS GREATER 0)
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS "mkw_translated=${MKW_TRANSLATED_COMPILE_JOBS}")
endif()

function(mkw_bound_translated_compiles target)
    if(MKW_TRANSLATED_COMPILE_JOBS GREATER 0)
        set_property(TARGET ${target} PROPERTY JOB_POOL_COMPILE mkw_translated)
    endif()
endfunction()

function(mkw_configure_translated_target target)
    mkw_configure_object_target(${target})
    mkw_apply_translated_compile_options(${target})
    mkw_bound_translated_compiles(${target})
endfunction()

add_library(mkw_runtime_common OBJECT ${SOURCES})
# Brawl Online's GekkoNet (brawlonline.net dolphin/Source/Core/Core/Brawlback/include/gekkonet, without
# ASIO): rollback has to run the same GekkoNet as the Dolphin client it plays against.
set(NO_ASIO_BUILD ON CACHE BOOL "Use application transport" FORCE)
add_subdirectory("${MKW_RUNTIME_SOURCE_DIR}/third_party/gekkonet/GekkoLib" "${CMAKE_CURRENT_BINARY_DIR}/gekkonet")
target_include_directories(GekkoNet PRIVATE "${MKW_RUNTIME_SOURCE_DIR}/third_party/gekkonet_compat")
target_link_libraries(mkw_runtime_common PRIVATE GekkoNet)

# Brawl Online's core in-process (BRAWL_ONLINE_ROOT: a checkout of brawlonline.net with core/ and the
# dolphin/ parts it builds from; docs/design/brawl-online-core.md §10). It replaces the online
# companion, mmclient and the control socket. The core side of the bridge builds with the core's
# headers (C++23) in its own library; the runtime side (src/brawl_online_core.cpp) with the runtime's.
set(BRAWL_ONLINE_ROOT "" CACHE PATH "A brawlonline.net checkout (core/, dolphin/) to build Brawl Online's core from")
if(BRAWL_ONLINE_ROOT)
    set(BRAWL_ONLINE_GEKKONET_TARGET GekkoNet CACHE STRING "" FORCE)
    # Its in-game UI too (core/ui: on-screen messages, chat, the replay overlay), drawn with aurora's
    # ImGui (Dolphin's version) in the runtime's ImGui frame (brawl_online/brawl_online_ui.cpp).
    set(BRAWL_ONLINE_UI ON CACHE BOOL "" FORCE)
    # Dolphin's controls (brawl_online/brawl_online_dolphin_controls.cpp): Dolphin's input code over
    # Dolphin's Windows devices and the runtime's SDL gamepads (a core from before it has none).
    set(BRAWL_ONLINE_SDL3_TARGET "${AURORA_SDL3_TARGET}" CACHE STRING "" FORCE)
    add_subdirectory("${BRAWL_ONLINE_ROOT}/core/standalone" "${CMAKE_CURRENT_BINARY_DIR}/brawl-online-core" EXCLUDE_FROM_ALL)
    add_library(mkw_brawl_online_core STATIC "${MKW_RUNTIME_SOURCE_DIR}/brawl_online/brawl_online_core_side.cpp"
        "${MKW_RUNTIME_SOURCE_DIR}/brawl_online/brawl_online_harness.cpp"
        "${MKW_RUNTIME_SOURCE_DIR}/brawl_online/brawl_online_ui.cpp"
        "${MKW_RUNTIME_SOURCE_DIR}/brawl_online/brawl_online_dolphin_controls.cpp")
    target_include_directories(mkw_brawl_online_core PRIVATE "${MKW_RUNTIME_SOURCE_DIR}/include")
    target_link_libraries(mkw_brawl_online_core PUBLIC brawl_online_core_standalone brawl_online_ui
        PRIVATE ${AURORA_SDL3_TARGET} aurora::pad ZLIB::ZLIB)
    if(TARGET brawl_online_dolphin_input)
        target_link_libraries(mkw_brawl_online_core PRIVATE brawl_online_dolphin_input)
        target_compile_definitions(mkw_brawl_online_core PRIVATE MKW_DOLPHIN_CONTROLS=1)
    endif()
    target_compile_definitions(mkw_runtime_common PRIVATE MKW_BRAWL_ONLINE_CORE=1)
    # The release this build is (tools/build.py --release-version, VERSION + tag), which the core logs; empty: "dev".
    set(MKW_RELEASE_VERSION "" CACHE STRING "The EmissaryRecomp release of this build (v0.7.0); empty for a dev build")
    if(MKW_RELEASE_VERSION)
        target_compile_definitions(mkw_brawl_online_core PRIVATE MKW_RELEASE_VERSION="${MKW_RELEASE_VERSION}")
    endif()
    set(MKW_BRAWL_ONLINE_SYS "${BRAWL_ONLINE_ROOT}/dolphin/Data/Sys/Rollback")
    # The UI's fonts (Dolphin's Sys/Resources: the OSD's and the chat's) and the title card's art.
    set(MKW_BRAWL_ONLINE_FONTS
        "${BRAWL_ONLINE_ROOT}/dolphin/Data/Sys/Resources/OSD_Font.ttf"
        "${BRAWL_ONLINE_ROOT}/dolphin/Data/Sys/Resources/NotoSans-Regular.ttf"
        "${BRAWL_ONLINE_ROOT}/dolphin/Data/Sys/Resources/NotoSansJP-Regular.ttf"
        # The options menu's titles, buttons and values (netplay/menu_kit.h; OFL, THIRD-PARTY-NOTICES.md).
        "${MKW_RUNTIME_SOURCE_DIR}/assets/brawl_online/BarlowCondensed-BlackItalic.ttf"
        "${MKW_RUNTIME_SOURCE_DIR}/assets/brawl_online/BarlowCondensed-SemiBold.ttf"
        "${MKW_RUNTIME_SOURCE_DIR}/assets/brawl_online/BarlowCondensed-OFL.txt"
        # Emissary's title card (tools/make_emissary_title.py).
        "${MKW_RUNTIME_SOURCE_DIR}/assets/brawl_online/emissary_mask.png"
        "${MKW_RUNTIME_SOURCE_DIR}/assets/brawl_online/emissary_wordmark.png"
        # Emissary's icon, for the window on Linux (tools/make_emissary_icon.py).
        "${MKW_RUNTIME_SOURCE_DIR}/assets/icon/emissary.png")
endif()
mkw_configure_object_target(mkw_runtime_common)
target_compile_features(mkw_runtime_common PRIVATE cxx_std_20)
target_compile_definitions(mkw_runtime_common PRIVATE
    SDL_MAIN_HANDLED
    _DISABLE_STRING_ANNOTATION _DISABLE_VECTOR_ANNOTATION)
target_link_libraries(mkw_runtime_common PRIVATE
    aurora::gx aurora::pad aurora::si aurora::vi aurora::mtx)
if(MKW_JIT)
    # src/jit is part of SOURCES (CMakeLists.txt); every product takes its objects from this library.
    target_include_directories(mkw_runtime_common SYSTEM PRIVATE "${MKW_JIT_XBYAK_DIR}")
endif()
target_link_libraries(mkw_runtime_common PRIVATE mkw_platform mkw::pugixml mkw::toml11 mkw::cryptopp mkw::mbedtls mkw::fatfs
    mkw::disc)
# Save states compress their snapshots with zstd (aurora's pipeline cache brings it in).
if(TARGET libzstd_static)
    target_link_libraries(mkw_runtime_common PRIVATE libzstd_static)
    target_compile_definitions(mkw_runtime_common PRIVATE SAVE_STATES_ZSTD)
endif()
if(MKW_PLATFORM_WINDOWS)
    # ole32/uuid: the first-start game folder picker (game_folder.cpp).
    target_link_libraries(mkw_runtime_common PRIVATE shell32 windowsapp ole32 uuid)
elseif(MKW_PLATFORM_LINUX)
    # ${CMAKE_DL_LIBS} for music_attenuation.cpp's dlopen of libdbus-1 (MPRIS
    # media monitoring).
    target_link_libraries(mkw_runtime_common PRIVATE ${CMAKE_DL_LIBS})
elseif(MKW_PLATFORM_ANDROID)
    target_link_libraries(mkw_runtime_common PRIVATE android log ${CMAKE_DL_LIBS})
endif()

if(MKW_PLATFORM_MACOS)
    # CoreAudio framework is required for automatic music muting on macOS.
    target_link_libraries(mkw_runtime_common PRIVATE "${MKW_COREAUDIO_FRAMEWORK}")
endif()
if(TARGET mkw::libco)
    target_link_libraries(mkw_runtime_common PRIVATE mkw::libco)
endif()

if(MKW_CPPWINRT_INCLUDE_DIR)
    if(NOT EXISTS "${MKW_CPPWINRT_INCLUDE_DIR}/winrt/base.h")
        message(FATAL_ERROR
            "MKW_CPPWINRT_INCLUDE_DIR does not contain winrt/base.h: ${MKW_CPPWINRT_INCLUDE_DIR}")
    endif()
    target_include_directories(mkw_runtime_common PRIVATE "${MKW_CPPWINRT_INCLUDE_DIR}")
    target_compile_definitions(mkw_runtime_common PRIVATE MKW_HAVE_CPPWINRT=1)
elseif(MKW_PLATFORM_WINDOWS)
    message(WARNING "No C++/WinRT headers (MKW_CPPWINRT_INCLUDE_DIR): the option to mute game music while other "
                    "media plays is built without media detection and reports it as unavailable.")
endif()

# Keep runtime unity units small and semantically related. The old generated-TU
# batch size put all 57 native runtime sources into one memory-heavy compiler job.
foreach(source IN LISTS SOURCES)
    get_filename_component(source_name "${source}" NAME_WE)
    string(REPLACE "\\" "/" source_normalized "${source}")
    if(source_normalized MATCHES "/hle/gx/")
        set(runtime_group "gx_bridge")
    elseif(source_name MATCHES "network|socket|dns|dwc|ios")
        set(runtime_group "network_ios")
    elseif(source_name MATCHES "os_|system|memory|fiber|scheduler")
        set(runtime_group "guest_system")
    elseif(source_name MATCHES "debug|trace|prof")
        set(runtime_group "diagnostics")
    else()
        string(SHA256 source_hash "${source_name}")
        string(SUBSTRING "${source_hash}" 0 4 source_hash_prefix)
        math(EXPR runtime_bucket "0x${source_hash_prefix} % 8")
        set(runtime_group "runtime_${runtime_bucket}")
    endif()
    set_source_files_properties("${source}" PROPERTIES UNITY_GROUP "${runtime_group}")
endforeach()
# PPC semantic sources are excluded from unity/PCH and configured in CMakeLists.txt.
set_target_properties(mkw_runtime_common PROPERTIES UNITY_BUILD ON UNITY_BUILD_MODE GROUP)
target_precompile_headers(mkw_runtime_common PRIVATE "${MKW_RUNTIME_SOURCE_DIR}/include/mkw_pch.h")
mkw_apply_common_compile_options(mkw_runtime_common)

# Host ISA guard. This object keeps baseline x86-64 and checks the selected
# instruction floor before optimized product code executes. AArch64 has no equivalent optional ISA
# floor to probe: NEON/FMA are architectural requirements.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
    add_library(mkw_cpu_baseline OBJECT "${MKW_CPU_BASELINE_SOURCE}")
    target_compile_features(mkw_cpu_baseline PRIVATE cxx_std_17)
    set_target_properties(mkw_cpu_baseline PROPERTIES UNITY_BUILD OFF)
    if(MKW_HOST_ISA STREQUAL "v1")
        target_compile_definitions(mkw_cpu_baseline PRIVATE MKW_HOST_ISA_V1)
    elseif(MKW_HOST_ISA STREQUAL "v2")
        target_compile_definitions(mkw_cpu_baseline PRIVATE MKW_HOST_ISA_V2)
    endif()
    if(BRAWL_ONLINE_ROOT)
        # Its message box says Emissary in Brawl Online's build.
        target_compile_definitions(mkw_cpu_baseline PRIVATE MKW_BRAWL_ONLINE_CORE=1)
    endif()
endif()

if(MKW_POYO)
    # The bridge to Poyo (src/poyo): the runtime's headers and Poyo's (whose src/ is on its include path), no
    # unity batch, no precompiled header.
    add_library(mkw_poyo_bridge OBJECT ${MKW_POYO_SOURCES})
    mkw_configure_object_target(mkw_poyo_bridge)
    target_compile_features(mkw_poyo_bridge PRIVATE cxx_std_20)
    set_target_properties(mkw_poyo_bridge PROPERTIES UNITY_BUILD OFF CXX_STANDARD 20)
    target_link_libraries(mkw_poyo_bridge PRIVATE poyo_runtime poyo_loader mkw_platform mkw::toml11 aurora::gx)
    mkw_apply_common_compile_options(mkw_poyo_bridge)
    if(BRAWL_ONLINE_ROOT)
        target_compile_definitions(mkw_poyo_bridge PRIVATE MKW_BRAWL_ONLINE_CORE=1)
    endif()
    add_library(mkw_base_shared INTERFACE)
else()
if(NOT MKW_BASE_COMMON_SHARDS)
    message(FATAL_ERROR "Translator build graph contains no shared base shards")
endif()

add_library(mkw_base_shared STATIC ${MKW_BASE_COMMON_SHARDS})
mkw_configure_translated_target(mkw_base_shared)
target_precompile_headers(mkw_base_shared PRIVATE "${MKW_RUNTIME_SOURCE_DIR}/include/mkw_pch.h")
endif()



function(mkw_configure_product target)
    # Expansion gate, before any other post-link step: the static host instructions per translated guest instruction
    # against MKW_MAX_EXPANSION (cmake/expansion_gate.py). It reports by default. The static ratio is not a speed
    # measure: outlining guest operations (MKW_OUTLINE_GUEST_OPS) met 4:1 while the game thread ran ~11% more cycles
    # per frame, so the per-frame cycle measurement (nf-measure.sh PFRAME=1) decides changes, not this number.
    # MKW_ENFORCE_EXPANSION_GATE=ON: a product build over the cap fails and its binary is deleted.
    set(MKW_MAX_EXPANSION "4.0" CACHE STRING "Maximum host instructions per translated guest instruction")
    option(MKW_ENFORCE_EXPANSION_GATE "Fail the product build and delete the binary over MKW_MAX_EXPANSION" OFF)
    # MKW_TEST_BINARY: a separately named verification binary (WiiCompiled-test); the gate never enforces there.
    option(MKW_TEST_BINARY "Build WiiCompiled-test with the expansion gate in report-only mode" OFF)
    if(MKW_TEST_BINARY)
        set(mkw_gate_mode "report")
        set_target_properties(${target} PROPERTIES OUTPUT_NAME "${target}-test")
    elseif(MKW_ENFORCE_EXPANSION_GATE)
        set(mkw_gate_mode "enforce")
    else()
        set(mkw_gate_mode "report")
    endif()
    if(MKW_PLATFORM_SWITCH)  # first: CMake finds the host's objdump as CMAKE_OBJDUMP, which cannot read AArch64
        set(mkw_gate_objdump "${DEVKITPRO}/devkitA64/bin/aarch64-none-elf-objdump")
    elseif(CMAKE_OBJDUMP)
        set(mkw_gate_objdump "${CMAKE_OBJDUMP}")
    else()
        set(mkw_gate_objdump "objdump")
    endif()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    if(MKW_POYO)
        # Nothing translated, no expansion gate. The bridge, Poyo, and the Gecko code handler Poyo runs (data
        # read at start-up: Sys/Gecko/codehandler.bin beside the executable).
        target_sources(${target} PRIVATE $<TARGET_OBJECTS:mkw_poyo_bridge>)
        target_link_libraries(${target} PRIVATE poyo_runtime poyo_loader)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${target}>/Sys/Gecko"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${MKW_RUNTIME_SOURCE_DIR}/../projects/brawl/gecko/codehandler.bin"
                "$<TARGET_FILE_DIR:${target}>/Sys/Gecko/codehandler.bin"
            VERBATIM)
    else()
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND "${Python3_EXECUTABLE}" "${MKW_RUNTIME_SOURCE_DIR}/cmake/expansion_gate.py" "$<TARGET_FILE:${target}>"
                "${MKW_RUNTIME_SOURCE_DIR}/../generated/base_translation_output.json" "${mkw_gate_objdump}"
                "${MKW_MAX_EXPANSION}" "${mkw_gate_mode}"
        VERBATIM)
    endif()
    target_link_libraries(${target} PRIVATE GekkoNet)
    if(TARGET mkw_brawl_online_core)
        # Brawl Online's core and its region sets (Dolphin's Data/Sys/Rollback) beside the executable.
        # Link only: the core's own compile settings (UNICODE, C++23...) stay out of the runtime's.
        target_link_libraries(${target} PRIVATE $<LINK_ONLY:mkw_brawl_online_core>)
        if(WIN32)
            # The game's main thread runs the core's hooks too.
            target_link_options(${target} PRIVATE -Wl,--stack,16777216)
            target_link_libraries(${target} PRIVATE dbghelp)
            target_link_options(${target} PRIVATE "-Wl,-Map,$<TARGET_FILE_DIR:${target}>/${target}.map")
        endif()
        add_custom_command(TARGET ${target} POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${MKW_BRAWL_ONLINE_SYS}" "$<TARGET_FILE_DIR:${target}>/Sys/Rollback")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${target}>/Sys/Resources"
            COMMAND ${CMAKE_COMMAND} -E copy ${MKW_BRAWL_ONLINE_FONTS} "$<TARGET_FILE_DIR:${target}>/Sys/Resources")
    endif()
    target_sources(${target} PRIVATE $<TARGET_OBJECTS:mkw_runtime_common>)
    # Startup CPU check. Must stay a separate object library so it keeps the
    # plain baseline ISA independently of the selected product instruction floor.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
        target_sources(${target} PRIVATE $<TARGET_OBJECTS:mkw_cpu_baseline>)
    endif()
    target_include_directories(${target} PRIVATE
        "${MKW_RUNTIME_SOURCE_DIR}/include"
        "${MKW_RUNTIME_SOURCE_DIR}/src"
        # Workspace root, so translator output is spelled "generated/<x>.h"
        # instead of a ../ chain whose depth depends on the includer.
        "${MKW_RUNTIME_SOURCE_DIR}/.."
        "${MKW_RUNTIME_SOURCE_DIR}/../aurora-main/include")
    target_compile_definitions(${target} PRIVATE
        SDL_MAIN_HANDLED _DISABLE_STRING_ANNOTATION _DISABLE_VECTOR_ANNOTATION TARGET_PC)
    target_compile_features(${target} PRIVATE cxx_std_20)
    mkw_apply_common_compile_options(${target})
    # The dispatch-table and registration shards compile inside the product target itself and
    # include the same fat translated headers; bound them by the same pool.
    mkw_bound_translated_compiles(${target})
    target_link_libraries(${target} PRIVATE
        mkw_platform mkw_base_shared mkw::pugixml mkw::toml11 mkw::cryptopp mkw::mbedtls mkw::fatfs mkw::disc)

    target_link_libraries(${target} PRIVATE
        aurora::gx aurora::pad aurora::si aurora::vi aurora::mtx)
    if(MKW_PLATFORM_MACOS)
        target_link_libraries(${target} PRIVATE
            "${MKW_IOKIT_FRAMEWORK}" "${MKW_COREFOUNDATION_FRAMEWORK}" "${MKW_COREAUDIO_FRAMEWORK}"
            "-framework CoreVideo" "-framework CoreGraphics")  # src/display_timing_macos.cpp
        target_link_options(${target} PRIVATE
            "LINKER:-U,_OBJC_CLASS_$_MTLLogStateDescriptor")
        # Weak references to what a build may leave out (ELF makes them null by itself; ld64 wants
        # each named): the linker script's symbol, the PGO runtime, and EABI translations that only
        # a MKW_EABI_REGS (vanilla) translation has.
        foreach(weak_symbol IN ITEMS __executable_start __llvm_profile_write_file
                func_8002E44C_eabi func_8002EB88_eabi func_801A81D4_eabi func_801D7AE4_eabi
                func_80282CD4_eabi func_80283524_eabi func_80285A6C_eabi func_803F6150_eabi)
            target_link_options(${target} PRIVATE "LINKER:-U,_${weak_symbol}")
        endforeach()
    endif()
    if(EXISTS "${MKW_AURORA_DIR}/cmake/AuroraCopyRuntimeDLLs.cmake")
        include("${MKW_AURORA_DIR}/cmake/AuroraCopyRuntimeDLLs.cmake")
        aurora_copy_runtime_dlls(${target})
    endif()

    if(MKW_PLATFORM_WINDOWS)
        target_link_libraries(${target} PRIVATE
            dbghelp user32 winmm ws2_32 iphlpapi secur32 crypt32 windowsapp winhttp)

        set_target_properties(${target} PROPERTIES WIN32_EXECUTABLE TRUE)
    elseif(MKW_PLATFORM_LINUX OR MKW_PLATFORM_MACOS_X86_64)
        target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
        if(TARGET mkw::libco)
            target_link_libraries(${target} PRIVATE mkw::libco)
        endif()
    elseif(MKW_PLATFORM_ANDROID)
        # The same object-library gap as above: the product link needs the libraries the runtime
        # objects call into. SDL's Android activity loads the product as libmain.so and runs its
        # exported SDL_main (runtime/src/main.cpp). 16 KiB pages keep it loadable on Android 15+
        # devices that use them.
        target_link_libraries(${target} PRIVATE android log ${CMAKE_DL_LIBS})
        target_link_options(${target} PRIVATE "LINKER:-z,max-page-size=16384" "LINKER:--no-undefined")
        set_target_properties(${target} PROPERTIES OUTPUT_NAME main)
    elseif(MKW_PLATFORM_SWITCH)
        # No loader on Horizon: Dawn calls Mesa NVK's Vulkan entry points directly.
        set(MKW_HORIZON_VULKAN_LIBRARY "" CACHE FILEPATH "Mesa NVK for Horizon, static (libvulkan.a)")
        if(NOT EXISTS "${MKW_HORIZON_VULKAN_LIBRARY}")
            message(FATAL_ERROR "Set MKW_HORIZON_VULKAN_LIBRARY to Mesa NVK's static libvulkan.a for Horizon")
        endif()
        target_link_libraries(${target} PRIVATE "${MKW_HORIZON_VULKAN_LIBRARY}" zstd z expat)
        # NVK's ICD entry point is only referenced by Dawn, which links after it.
        target_link_options(${target} PRIVATE "LINKER:-u,vk_icdGetInstanceProcAddr"
            # platform/horizon.c logs every static initializer and these calls, on entry and return
            "LINKER:--wrap=__libc_init_array" "LINKER:--wrap=fopen" "LINKER:--wrap=open" "LINKER:--wrap=opendir"
            "LINKER:--wrap=readdir" "LINKER:--wrap=stat" "LINKER:--wrap=mkdir" "LINKER:--wrap=rename"
            "LINKER:--wrap=unlink" "LINKER:--wrap=pthread_create" "LINKER:--wrap=pthread_join"
            "LINKER:--wrap=pthread_cond_wait" "LINKER:--wrap=nanosleep" "LINKER:--wrap=exit"
            "LINKER:--wrap=abort" "LINKER:--wrap=__cxa_throw" "LINKER:--wrap=__emutls_get_address"
            # Native thread_local: each new thread sets its thread pointer before its entry runs
            "LINKER:--wrap=threadCreate")
        # An object, not part of a library: SDL and imgui reference it from later on the link line.
        target_sources(${target} PRIVATE "${MKW_RUNTIME_SOURCE_DIR}/src/platform/horizon.c")
        set_source_files_properties("${MKW_RUNTIME_SOURCE_DIR}/src/platform/horizon.c" PROPERTIES
            SKIP_PRECOMPILE_HEADERS ON SKIP_UNITY_BUILD_INCLUSION ON  # C, not the C++ precompiled header
            COMPILE_OPTIONS "-fexceptions;-funwind-tables")  # C++ exceptions unwind through its __cxa_throw wrapper
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${Python3_EXECUTABLE}" "${MKW_RUNTIME_SOURCE_DIR}/cmake/horizon_nop_chkfeat.py" "$<TARGET_FILE:${target}>"
            COMMAND "${HORIZON_NACPTOOL}" --create WiiCompiled WiiCompiled 1.0 "$<TARGET_FILE_DIR:${target}>/${target}.nacp"
            COMMAND "${HORIZON_ELF2NRO}" "$<TARGET_FILE:${target}>" "$<TARGET_FILE_DIR:${target}>/${target}.nro"
                    "--nacp=$<TARGET_FILE_DIR:${target}>/${target}.nacp"
            VERBATIM)
    endif()
    if(MKW_PLATFORM_WINDOWS)
        foreach(runtime_dll libc++.dll libunwind.dll)
            execute_process(
                COMMAND "${CMAKE_CXX_COMPILER}" "--print-file-name=${runtime_dll}"
                OUTPUT_VARIABLE runtime_dll_path
                OUTPUT_STRIP_TRAILING_WHITESPACE)
            if(NOT EXISTS "${runtime_dll_path}")
                get_filename_component(mkw_compiler_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
                set(runtime_dll_path "${mkw_compiler_bin}/${runtime_dll}")
            endif()
            if(NOT EXISTS "${runtime_dll_path}")
                message(FATAL_ERROR "llvm-mingw runtime DLL not found: ${runtime_dll}")
            endif()
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${runtime_dll_path}" $<TARGET_FILE_DIR:${target}>)
        endforeach()
    endif()

    set(MKW_WII_BOOTSTRAP_SOURCE_DIR "${MKW_RUNTIME_SOURCE_DIR}/assets/wii")
    if(NOT EXISTS "${MKW_WII_BOOTSTRAP_SOURCE_DIR}/shared2/wc24")
        message(FATAL_ERROR "Missing Wii first-run bootstrap payload: ${MKW_WII_BOOTSTRAP_SOURCE_DIR}")
    endif()
    add_custom_command(TARGET ${target} POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${MKW_WII_BOOTSTRAP_SOURCE_DIR}" "$<TARGET_FILE_DIR:${target}>/wii_bootstrap")

    set(MKW_DSP_COEFFICIENT_ROM "${MKW_RUNTIME_SOURCE_DIR}/assets/dsp/dsp_coef.bin")
    if(NOT EXISTS "${MKW_DSP_COEFFICIENT_ROM}")
        message(FATAL_ERROR "Missing Wii DSP coefficient ROM: ${MKW_DSP_COEFFICIENT_ROM}")
    endif()
    file(SHA256 "${MKW_DSP_COEFFICIENT_ROM}" MKW_DSP_COEFFICIENT_ROM_SHA256)
    if(NOT MKW_DSP_COEFFICIENT_ROM_SHA256 STREQUAL
       "d7741279c2e8ec5c5fb318f8fbdd6de6bf583520d288e836a5383233a4238179")
        message(FATAL_ERROR "Wii DSP coefficient ROM hash mismatch: ${MKW_DSP_COEFFICIENT_ROM_SHA256}")
    endif()
    add_custom_command(TARGET ${target} POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${MKW_DSP_COEFFICIENT_ROM}" "$<TARGET_FILE_DIR:${target}>/dsp_coef.bin")

    # Non-Windows TLS (runtime/src/hle/net/network_ssl.cpp's mbed TLS path) needs a trusted root
    # CA bundle to verify server certificates against - Windows gets this for free from the OS via
    # Schannel, mbed TLS does not ship one itself. Not SHA256-pinned like the DSP ROM above: unlike
    # a fixed hardware ROM, this bundle is expected to be refreshed periodically as CAs rotate.
    # Windows gets its trust store from Schannel, so only the platforms that actually build the
    # mbed TLS path need the bundle beside the executable.
    if(NOT MKW_PLATFORM_WINDOWS)
        set(MKW_CA_CERTIFICATE_BUNDLE "${MKW_RUNTIME_SOURCE_DIR}/assets/certs/cacert.pem")
        if(NOT EXISTS "${MKW_CA_CERTIFICATE_BUNDLE}")
            message(FATAL_ERROR "Missing TLS root CA bundle: ${MKW_CA_CERTIFICATE_BUNDLE}")
        endif()
        add_custom_command(TARGET ${target} POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${MKW_CA_CERTIFICATE_BUNDLE}" "$<TARGET_FILE_DIR:${target}>/cacert.pem")
    endif()
endfunction()

# MKW_ENGINE_MODULE (Windows): the engine is a DLL named MKW_ENGINE_MODULE_NAME exporting SDL_main, like the Android
# libmain.so, and WiiCompiled.exe is the small loader in src/product/engine_loader.cpp that selects the engine's CPU variant.
option(MKW_ENGINE_MODULE "Build the engine as a DLL plus the loader executable" OFF)
set(MKW_ENGINE_MODULE_NAME "engine_usa" CACHE STRING "Output name of the engine module DLL")
if(MKW_PLATFORM_ANDROID OR (MKW_PLATFORM_WINDOWS AND MKW_ENGINE_MODULE))
    add_library(WiiCompiled SHARED ${MKW_BASE_REGISTRATION_SOURCES})
else()
    add_executable(WiiCompiled ${MKW_BASE_REGISTRATION_SOURCES})
endif()
mkw_configure_product(WiiCompiled)
if(MKW_PLATFORM_WINDOWS AND MKW_ENGINE_MODULE)
    set_target_properties(WiiCompiled PROPERTIES OUTPUT_NAME "${MKW_ENGINE_MODULE_NAME}" PREFIX "")
    target_compile_definitions(mkw_runtime_common PRIVATE MKW_ENGINE_MODULE)  # main.cpp exports SDL_main instead of main
    add_executable(WiiCompiledLoader "${MKW_RUNTIME_SOURCE_DIR}/src/product/engine_loader.cpp")
    target_compile_features(WiiCompiledLoader PRIVATE cxx_std_20)
    set_target_properties(WiiCompiledLoader PROPERTIES OUTPUT_NAME WiiCompiled WIN32_EXECUTABLE TRUE)
    target_link_libraries(WiiCompiledLoader PRIVATE user32 shell32)
    add_dependencies(WiiCompiled WiiCompiledLoader)  # building the engine also builds the program that starts it
endif()
target_precompile_headers(WiiCompiled PRIVATE
    "${MKW_RUNTIME_SOURCE_DIR}/include/mkw_pch.h")
if(MKW_PLATFORM_WINDOWS)
    # The app icon (tools/make_icon.py: the Smash Ball; Brawl Online's build: tools/make_emissary_icon.py, the
    # Emissary mask): Explorer, the taskbar and, through SDL's default of the executable's first icon, the game window.
    enable_language(RC)
    set(MKW_APP_VERSION_RC "")
    if(BRAWL_ONLINE_ROOT)
        file(TO_CMAKE_PATH "${MKW_RUNTIME_SOURCE_DIR}/assets/icon/emissary.ico" MKW_APP_ICON)
        # The name Windows shows for the program (Task Manager, the taskbar's menus): Emissary, not WiiCompiled.exe.
        string(CONCAT MKW_APP_VERSION_RC
            "1 VERSIONINFO\nFILEVERSION 0,0,0,0\nPRODUCTVERSION 0,0,0,0\nFILEOS 0x40004\nFILETYPE 0x1\nBEGIN\n"
            "  BLOCK \"StringFileInfo\"\n  BEGIN\n    BLOCK \"040904B0\"\n    BEGIN\n"
            # Each string ends in \0 itself: llvm-rc (llvm-mingw's) writes none, and Windows then reads them as empty.
            "      VALUE \"FileDescription\", \"Emissary\\0\"\n"
            "      VALUE \"ProductName\", \"EmissaryRecomp\\0\"\n"
            "      VALUE \"ProductVersion\", \"${MKW_RELEASE_VERSION}\\0\"\n"
            "      VALUE \"LegalCopyright\", \"GPLv3: EmissaryRecomp by kalomaze, BrawlRecompiled by JosiahG, WiiCompiled by patchzyy\\0\"\n"
            "    END\n  END\n  BLOCK \"VarFileInfo\"\n  BEGIN\n    VALUE \"Translation\", 0x409, 1200\n  END\nEND\n")
    else()
        file(TO_CMAKE_PATH "${MKW_RUNTIME_SOURCE_DIR}/assets/icon/brawl.ico" MKW_APP_ICON)
    endif()
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/app_icon.rc" "1 ICON \"${MKW_APP_ICON}\"\n${MKW_APP_VERSION_RC}")
    target_sources(WiiCompiled PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/app_icon.rc")
    if(TARGET WiiCompiledLoader)
        target_sources(WiiCompiledLoader PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/app_icon.rc")
    endif()
endif()

add_custom_target(mkw_release DEPENDS WiiCompiled)

set(MKW_ALL_BUILD_TARGETS
    mkw_runtime_common WiiCompiled)
if(MKW_POYO)
    list(APPEND MKW_ALL_BUILD_TARGETS mkw_poyo_bridge)
else()
    list(APPEND MKW_ALL_BUILD_TARGETS mkw_base_shared)
endif()
foreach(target IN LISTS MKW_ALL_BUILD_TARGETS)
    if(TARGET ${target} AND MKW_BASELINE_ARCH_FLAG)
        target_compile_options(${target} PRIVATE ${MKW_BASELINE_ARCH_FLAG})
    endif()
endforeach()
