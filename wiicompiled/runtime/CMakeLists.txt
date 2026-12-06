cmake_minimum_required(VERSION 3.25)

# Dawn's pinned macOS artifacts target 12.0. Set the same floor before project()
# initializes the Apple toolchain so direct developer CMake invocations cannot
# accidentally inherit the running SDK's deployment version. This cache entry
# is harmless on non-Apple platforms and remains overridable by a caller.
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "12.0" CACHE STRING
        "Minimum macOS version supported by WiiCompiled" FORCE)
endif()
project(mkw_recompiled)

if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$" OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "WiiCompiled requires a 64-bit Clang toolchain")
endif()

if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    list(LENGTH CMAKE_OSX_ARCHITECTURES MKW_OSX_ARCHITECTURE_COUNT)
    if(MKW_OSX_ARCHITECTURE_COUNT GREATER 1)
        message(FATAL_ERROR
            "WiiCompiled supports one macOS architecture per build directory; "
            "configure separate arm64 and x86_64 build directories")
    endif()
    list(GET CMAKE_OSX_ARCHITECTURES 0 _mkw_osx_arch)
    set(CMAKE_SYSTEM_PROCESSOR "${_mkw_osx_arch}" CACHE STRING "Target processor architecture" FORCE)
    set(CMAKE_SYSTEM_PROCESSOR "${_mkw_osx_arch}")
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(MKW_TARGET_ARM64 TRUE)
endif()

if(WIN32 AND MINGW AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
    set(MKW_PLATFORM_WINDOWS TRUE)
elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64|arm64|ARM64)$")
    set(MKW_PLATFORM_MACOS TRUE)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
        set(MKW_PLATFORM_MACOS_X86_64 TRUE)
    else()
        set(MKW_PLATFORM_MACOS_ARM64 TRUE)
    endif()
elseif(NINTENDO_SWITCH AND MKW_TARGET_ARM64)
    # Cross-built with cmake/Horizon.cmake. The game is an NRO; see cmake/PublicProducts.cmake.
    set(MKW_PLATFORM_SWITCH TRUE)
elseif(ANDROID AND CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a")
    # Cross-built with the NDK. The game is a shared library (libmain.so) that SDL's Android
    # activity loads; see cmake/PublicProducts.cmake.
    set(MKW_PLATFORM_ANDROID TRUE)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64|aarch64|arm64|ARM64)$")
    set(MKW_PLATFORM_LINUX TRUE)
else()
    message(FATAL_ERROR
        "WiiCompiled supports 64-bit LLVM-MinGW Clang on Windows, native Linux x86_64/aarch64, "
        "Apple Clang on macOS x86_64/arm64, or the NDK for Android arm64-v8a")
endif()

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()

# Keep the explicit x86 ISA contract checked by mkw_cpu_baseline. On ARM,
# the toolchain chooses the target CPU; do not assume it matches the build host.
set(MKW_HOST_ISA "v3" CACHE STRING "x86_64 floor: v1 (SSE2), v2 (SSE4.2/POPCNT), or v3 (AVX2/FMA, default)")
set_property(CACHE MKW_HOST_ISA PROPERTY STRINGS v1 v2 v3)
if(NOT MKW_HOST_ISA MATCHES "^(v1|v2|v3)$")
    message(FATAL_ERROR "MKW_HOST_ISA must be v1, v2, or v3")
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
    if(MKW_HOST_ISA STREQUAL "v1")
        set(MKW_BASELINE_ARCH_FLAG -march=x86-64)
    elseif(MKW_HOST_ISA STREQUAL "v3")
        # -mno-vzeroupper: guest operations are preserve_all calls (MKW_OUTLINE_GUEST_OPS, isa/ppc_isa_config.h),
        # whose callers keep YMM registers live across them; a vzeroupper before such a callee's ret (Clang emits
        # one once its YMM saves dirty the upper halves) would zero those values.
        set(MKW_BASELINE_ARCH_FLAG -march=x86-64-v3 -mno-vzeroupper)
    else()
        set(MKW_BASELINE_ARCH_FLAG -march=x86-64-${MKW_HOST_ISA})
    endif()
else()
    set(MKW_BASELINE_ARCH_FLAG "")
endif()

option(MKW_FLAT_MEMORY "Use fixed-address 4 GiB mapping and OS page protections for guest accesses" OFF)
if(MKW_PLATFORM_SWITCH AND MKW_FLAT_MEMORY)
    # Horizon has no fixed-address mappings or page-fault handlers for user code.
    set(MKW_FLAT_MEMORY OFF CACHE BOOL "Use fixed-address 4 GiB mapping and OS page protections for guest accesses" FORCE)
endif()

# MKW_LEAN_MEMORY (include/memory_access.h): every guest access goes to one masked 1 GiB window, with no page table
# and no fault handler. The default everywhere: src/memory.cpp reserves the window (src/lean_window.cpp) and backs only
# the guest regions and the runtime's tables in it, MEM1's mirrors as views of MEM1 (Horizon: src/platform/horizon.c,
# where they stay separate memory). An explicit flat-memory build (-DMKW_FLAT_MEMORY=ON) defaults it off.
if(MKW_FLAT_MEMORY)
    set(MKW_LEAN_MEMORY_DEFAULT OFF)
else()
    set(MKW_LEAN_MEMORY_DEFAULT ON)
endif()
option(MKW_LEAN_MEMORY "Use one masked 1 GiB window for guest memory (needs MKW_FLAT_MEMORY=OFF)" ${MKW_LEAN_MEMORY_DEFAULT})
if(MKW_LEAN_MEMORY AND MKW_FLAT_MEMORY)
    message(FATAL_ERROR "MKW_LEAN_MEMORY replaces MKW_FLAT_MEMORY: configure with -DMKW_FLAT_MEMORY=OFF")
endif()

# MKW_POYO (src/poyo, poyo_bridge.h): every guest function runs on Poyo (a separate PowerPC AOT + JIT engine, read
# from POYO_DIR) instead of the translator's generated C++: nothing is translated, main.dol and the Gecko code handler
# are loaded from files at start-up, the HLE natives are Poyo hooks. x86-64 Linux with lean memory only. It replaces
# the run-time compiler below (MKW_JIT), the guest code guards and the code variants.
option(MKW_POYO "Run guest code on Poyo instead of translated shards" OFF)
set(POYO_DIR "${CMAKE_CURRENT_LIST_DIR}/../../poyo" CACHE PATH "The Poyo source tree (MKW_POYO)")
if(MKW_POYO)
    if(NOT MKW_LEAN_MEMORY OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux"
            OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
        message(FATAL_ERROR "MKW_POYO needs an x86-64 Linux host with MKW_LEAN_MEMORY=ON")
    endif()
    if(NOT EXISTS "${POYO_DIR}/include/poyo/engine.h")
        message(FATAL_ERROR "MKW_POYO: no Poyo at POYO_DIR=${POYO_DIR}")
    endif()
    set(MKW_JIT OFF CACHE BOOL "Compile untranslated guest code to host code at run time" FORCE)
endif()

# MKW_JIT (src/jit, docs/jit-design.md): guest code with no translation (Gecko code, plugins, patched functions) is
# compiled to host code at run time instead of interpreted. x86-64 on Linux and Windows, with lean memory (the compiled
# code addresses guest memory through the window base). BRAWL_JIT=0 turns it off at run time, -DMKW_JIT=OFF at build
# time.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$" AND (MKW_PLATFORM_WINDOWS OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
        AND MKW_LEAN_MEMORY)
    set(MKW_JIT_DEFAULT ON)
    set(MKW_JIT_SUPPORTED TRUE)
else()
    set(MKW_JIT_DEFAULT OFF)
    set(MKW_JIT_SUPPORTED FALSE)
endif()
option(MKW_JIT "Compile untranslated guest code to host code at run time" ${MKW_JIT_DEFAULT})
if(MKW_JIT AND NOT MKW_JIT_SUPPORTED)
    message(FATAL_ERROR "MKW_JIT needs an x86-64 host running Linux or Windows, with MKW_LEAN_MEMORY=ON "
                        "(here: ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}, MKW_LEAN_MEMORY=${MKW_LEAN_MEMORY}). "
                        "Configure with -DMKW_JIT=OFF.")
endif()
if(MKW_JIT)
    set(MKW_JIT_XBYAK_DIR "${CMAKE_CURRENT_LIST_DIR}/third_party/xbyak")
    file(GLOB MKW_JIT_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/src/jit/*.cpp")
    # The compiler's sources include xbyak, whose headers don't mix with the Wii SDK's macros: no unity batch, no
    # precompiled header.
    set_source_files_properties(${MKW_JIT_SOURCES} PROPERTIES
        SKIP_UNITY_BUILD_INCLUSION ON
        SKIP_PRECOMPILE_HEADERS ON)
else()
    set(MKW_JIT_SOURCES)
endif()

# MKW_LEAN_DIRTY_MARKS (include/brawl_dirty_memory.h): OFF drops rollback's per-store dirty marks. Only for builds that
# never run rollback: the vanilla EABI translation (its rollback hooks need the mod-patched, interpreted main loop).
# Rollback aborts if asked to track writes in such a build. -2.8% game-thread instructions on vanilla Training.
option(MKW_LEAN_DIRTY_MARKS "Mark rollback's dirty map at every guest store (lean memory)" ON)
# MKW_HZ_PERF_HOT_COUNTERS (include/hz_perf.h): Horizon's per-call counters (each FIFO write, HLE thunk, indirect call
# and display list). OFF for timing builds; the per-frame phases and counts stay.
option(MKW_HZ_PERF_HOT_COUNTERS "Horizon per-call perf counters" ON)
# MKW_FAST_FLOAT (include/isa/ppc_isa_float.h): host float instructions for single-precision loads, stores and
# arithmetic instead of bit-exact Gekko emulation. NOT bit-exact with hardware or Dolphin (subnormals, NaN payloads,
# fmuls' 25-bit C rounding, stfs of non-single values); builds made the same way agree with each other. Vanilla
# Training: -1.45M game-thread instructions/frame (-17.5%), gameplay hash identical over the match, MEM2
# differs. Default OFF.
option(MKW_FAST_FLOAT "Host float instructions instead of bit-exact Gekko float emulation" OFF)
# MKW_ACCURATE_NANS (include/isa/ppc_isa_float.h): Gekko's NaN results (operand order, positive default NaN), as
# Dolphin's AccurateNaNs. OFF, the default, keeps the host's NaN, as the Dolphin Brawl Online plays Project+ with
# (AccurateNaNs off): no NaN check after each float and paired-single operation.
option(MKW_ACCURATE_NANS "Gekko's NaN results instead of the host's (Dolphin's AccurateNaNs)" OFF)

option(MKW_BUILD_PRODUCTS "Build translated WiiCompiled product targets" ON)
option(MKW_BUILD_PSQ_TESTS "Build focused PSQ ISA tests" OFF)

# Profile-guided code layout (MKW_PGO_PROFILE etc.). Directory-scoped compile options, included before any target and
# before aurora-main's add_subdirectory(), so the runtime, Aurora, the third-party libraries and the translated shards
# are all built against the same profile.
include("${CMAKE_CURRENT_LIST_DIR}/cmake/Layout.cmake")

# Preprocessor definitions that belong to this project's own code (the runtime,
# the translated shards and the product glue) and to nothing else. They are
# applied directory-scoped, immediately after the aurora add_subdirectory() call,
# so every target created afterwards (mkw_runtime_common, the translated shard
# libraries and the products in cmake/PublicProducts.cmake) inherits them while
# aurora-main and its third-party tree stay unaffected.
set(MKW_PROJECT_COMPILE_DEFINITIONS NOMINMAX MKW_FLAT_MEMORY=$<BOOL:${MKW_FLAT_MEMORY}>)
if(MKW_LEAN_MEMORY)
    list(APPEND MKW_PROJECT_COMPILE_DEFINITIONS MKW_LEAN_MEMORY=1)
endif()
if(MKW_JIT)
    list(APPEND MKW_PROJECT_COMPILE_DEFINITIONS MKW_JIT=1)
endif()
if(NOT MKW_LEAN_DIRTY_MARKS)
    list(APPEND MKW_PROJECT_COMPILE_DEFINITIONS MKW_LEAN_DIRTY_MARKS=0)
endif()
if(NOT MKW_HZ_PERF_HOT_COUNTERS)
    list(APPEND MKW_PROJECT_COMPILE_DEFINITIONS MKW_HZ_PERF_HOT=0)
endif()
if(MKW_FAST_FLOAT)
    list(APPEND MKW_PROJECT_COMPILE_DEFINITIONS MKW_FAST_FLOAT=1)
endif()
if(MKW_ACCURATE_NANS)
    list(APPEND MKW_PROJECT_COMPILE_DEFINITIONS MKW_ACCURATE_NANS=1)
endif()
if(MKW_POYO)
    list(APPEND MKW_PROJECT_COMPILE_DEFINITIONS MKW_POYO=1)
endif()

set(CMAKE_CXX_STANDARD 17)

# Declared before the vendored libraries so the third-party block below can
# branch on it and so cmake/NativePrebuilt.cmake is included after the names it
# must provide are known.
set(MKW_NATIVE_PREBUILT_DIR "" CACHE PATH
    "Precompiled aurora/third-party package to link instead of building aurora-main")
# Maintainer-only counterpart: describe the configured aurora build so the
# package can be harvested from it.
set(MKW_NATIVE_PREBUILT_EXPORT_DIR "" CACHE PATH
    "Maintainer-only: write a description of the configured aurora build here")

# The two Crypto++ configuration macros are load-bearing for ABI: they shape the
# structs and inline code the headers generate, so a first-party TU including
# <cryptopp/...> must see exactly what the archive was compiled with. Both the
# from-source target below and the prebuilt import in cmake/NativePrebuilt.cmake
# consume this one definition.
set(MKW_CRYPTOPP_INTERFACE_DEFINITIONS CRYPTOPP_DISABLE_ASM CRYPTOPP_NO_GLOBAL_BYTE)

# Riivolution XML is parsed with pugixml, matching the parser used by Dolphin.
# The four upstream files from v1.15 (ee86beb30e4973f5feffe3ce63bfa4fbadf72f38)
# are vendored so builds remain usable with FETCHCONTENT_FULLY_DISCONNECTED.
add_library(mkw_pugixml STATIC third_party/pugixml/pugixml.cpp)
add_library(mkw::pugixml ALIAS mkw_pugixml)
target_include_directories(mkw_pugixml PUBLIC third_party/pugixml)
target_compile_features(mkw_pugixml PUBLIC cxx_std_17)
set_target_properties(mkw_pugixml PROPERTIES UNITY_BUILD OFF)

# FatFs (ChaN, R0.16, 1-clause BSD) builds the virtual SD card image from UserData/SD and copies the game's
# writes back (src/hle/storage/sd_card.cpp). Vendored unchanged except for ffconf.h.
add_library(mkw_fatfs STATIC third_party/fatfs/ff.c third_party/fatfs/ffunicode.c)
add_library(mkw::fatfs ALIAS mkw_fatfs)
target_include_directories(mkw_fatfs PUBLIC third_party/fatfs)
set_target_properties(mkw_fatfs PROPERTIES UNITY_BUILD OFF)

# POSIX x86-64 guest-fiber scheduling (runtime/src/host_context.cpp) needs a symmetric
# stackful-coroutine primitive to stand in for Win32 Fibers. libco's co_switch() transfers
# directly to any other created coroutine, matching SwitchToFiber's semantics exactly (unlike
# asymmetric resume/yield coroutine libraries, which would need every call site restructured).
# Vendored from upstream (higan-emu/libco @ e18e09d, 2019-10-16, ISC license; valgrind.h is
# separately BSD-style licensed, see third_party/libco/LICENSE). Windows keeps native Fibers;
# AArch64 uses the shared assembly backend, avoiding executable data mappings.
if((MKW_PLATFORM_LINUX AND NOT MKW_TARGET_ARM64) OR MKW_PLATFORM_MACOS_X86_64)
    add_library(mkw_libco STATIC third_party/libco/libco.c)
    add_library(mkw::libco ALIAS mkw_libco)
    target_include_directories(mkw_libco PUBLIC third_party/libco)
    set_target_properties(mkw_libco PROPERTIES UNITY_BUILD OFF)
endif()

# Runtime configuration is real TOML, parsed by toml11 rather than a project-
# specific line parser. Keep it header-only and vendored so disconnected release
# builds have exactly the same parser as developer builds.
add_library(mkw_toml11 INTERFACE)
add_library(mkw::toml11 ALIAS mkw_toml11)
target_include_directories(mkw_toml11 SYSTEM INTERFACE third_party/toml11)
target_compile_features(mkw_toml11 INTERFACE cxx_std_17)

# Wii ES signatures use the standard binary-field sect233r1 curve. Crypto++
# supplies that curve, SHA-1, ECDSA and an OS-seeded CSPRNG. The complete 8.9.0
# source distribution is vendored. Assembly and algorithm-specific SIMD units
# are disabled to keep the library portable and independent of the runtime's
# x86-64-v3 policy; the static linker retains only the algorithms we reference.
#
# Build the dependency closure of SHA-1, sect233r1 ECDSA and AutoSeededRandomPool.
# Keep upstream sources intact, but do not compile unrelated ciphers and hashes.
# This list also feeds native prebuilt exports; SIMD/assembly remain disabled.
if(NOT MKW_NATIVE_PREBUILT_DIR)
    set(MKW_CRYPTOPP_SOURCES
        algparam.cpp allocate.cpp asn.cpp basecode.cpp cpu.cpp cryptlib.cpp dll.cpp
        ec2n.cpp ecp.cpp filters.cpp fips140.cpp gf2n.cpp gfpcrypt.cpp hex.cpp
        hmac.cpp hrtimer.cpp integer.cpp iterhash.cpp misc.cpp modes.cpp mqueue.cpp
        nbtheory.cpp oaep.cpp osrng.cpp primetab.cpp pubkey.cpp queue.cpp randpool.cpp
        rdtables.cpp rijndael.cpp rng.cpp sha.cpp)
    list(TRANSFORM MKW_CRYPTOPP_SOURCES PREPEND "${CMAKE_CURRENT_LIST_DIR}/third_party/cryptopp/")
    add_library(mkw_cryptopp STATIC ${MKW_CRYPTOPP_SOURCES})
    add_library(mkw::cryptopp ALIAS mkw_cryptopp)
    target_include_directories(mkw_cryptopp SYSTEM PUBLIC third_party)
    target_compile_features(mkw_cryptopp PUBLIC cxx_std_17)
    target_compile_definitions(mkw_cryptopp PUBLIC ${MKW_CRYPTOPP_INTERFACE_DEFINITIONS})
    target_compile_options(mkw_cryptopp PRIVATE -w)
    set_target_properties(mkw_cryptopp PROPERTIES UNITY_BUILD OFF)
    if(MKW_PLATFORM_ANDROID)
        # On Android Crypto++ asks the NDK's cpufeatures helper which ARM extensions exist.
        set(MKW_NDK_CPUFEATURES_DIR "${ANDROID_NDK}/sources/android/cpufeatures")
        target_sources(mkw_cryptopp PRIVATE "${MKW_NDK_CPUFEATURES_DIR}/cpu-features.c")
        target_include_directories(mkw_cryptopp PRIVATE "${MKW_NDK_CPUFEATURES_DIR}")
    endif()
endif()

# TLS for non-Windows guest network HLE (runtime/src/hle/net/network_ssl.cpp) - the Windows path
# uses Schannel (a Windows-only OS API), which has no equivalent on Linux/Android, so this project
# needs its own TLS library there. mbed TLS was chosen over OpenSSL specifically because it cross-
# compiles cleanly for Android with nothing beyond a plain C toolchain (no perl/asm build-script
# dependency the way OpenSSL's build has), matching how this project already prefers toolchain-
# simple libraries (see Crypto++ above, similarly stripped of ASM/SIMD for portability).
# The from-source build fetches a pinned upstream tarball with a checked SHA-256.
# The Linux native prebuilt package instead ships its compiled archives and headers.
# Bump both values in cmake/MbedTLSPin.cmake when updating; the hash comes from
# upstream's signed `mbedtls-<version>-sha256sum.txt` release asset.
#
# The alias exists on every platform so the link lines in cmake/PublicProducts.cmake stay
# platform-independent, but it is only populated where network_ssl.cpp actually compiles the mbed
# TLS path (`#ifndef _WIN32`). Windows keeps Schannel and must not fetch anything: its builds run
# with FETCHCONTENT_FULLY_DISCONNECTED=ON against the offline dependency set prepared by
# Launcher/Prepare-Dependencies.ps1, so an unconditional fetch would fail a clean configure there
# and would also add a dependency Windows never links.
add_library(mkw_mbedtls INTERFACE)
add_library(mkw::mbedtls ALIAS mkw_mbedtls)
if(NOT MKW_PLATFORM_WINDOWS)
    include("${CMAKE_CURRENT_LIST_DIR}/cmake/MbedTLSPin.cmake")
    if(NOT MKW_NATIVE_PREBUILT_DIR)
        include(FetchContent)
        FetchContent_Declare(mkw_mbedtls_upstream
            URL "https://github.com/Mbed-TLS/mbedtls/releases/download/mbedtls-${MKW_MBEDTLS_VERSION}/mbedtls-${MKW_MBEDTLS_VERSION}.tar.bz2"
            URL_HASH SHA256=${MKW_MBEDTLS_SHA256}
            DOWNLOAD_EXTRACT_TIMESTAMP FALSE
        )
        # Subproject mode already disables testing and codegen; it still enables programs.
        set(ENABLE_PROGRAMS OFF CACHE BOOL "" FORCE)
        set(ENABLE_TESTING OFF CACHE BOOL "" FORCE)
        set(MBEDTLS_FATAL_WARNINGS OFF CACHE BOOL "" FORCE)
        set(DISABLE_PACKAGE_CONFIG_AND_INSTALL ON CACHE BOOL "" FORCE)
        if(MKW_PLATFORM_SWITCH)
            set(MBEDTLS_USER_CONFIG_FILE "${CMAKE_CURRENT_LIST_DIR}/cmake/mbedtls-horizon.h" CACHE FILEPATH "" FORCE)
        endif()
        FetchContent_MakeAvailable(mkw_mbedtls_upstream)
        if(MKW_PLATFORM_SWITCH)
            # libnx's sockets and newlib's clocks are the POSIX ones Mbed TLS's Unix paths use.
            foreach(target mbedcrypto mbedx509 mbedtls)
                target_compile_definitions(${target} PRIVATE __unix__=1)
            endforeach()
        endif()
        target_link_libraries(mkw_mbedtls INTERFACE MbedTLS::mbedtls MbedTLS::mbedx509 MbedTLS::mbedcrypto)
    endif()
endif()

set(MKW_TRANSLATED_COMPILE_JOBS 0 CACHE STRING
    "Cap on concurrently compiling translated shard TUs via a Ninja job pool (0 = uncapped). \
Scheduling only - never affects output bytes, so it is deliberately outside the canonical flag fingerprint.")
set(MKW_CPPWINRT_INCLUDE_DIR "" CACHE PATH "Optional self-contained C++/WinRT include directory")

# Precompiled aurora + third-party package (see launcher/Prepare-NativePrebuilt.ps1).
# Empty - the default - keeps the from-source behaviour every developer build
# uses. When set, aurora-main, its extern/ tree and the vendored Crypto++ are
# not compiled at all; imported targets with the same names are wired up from
# the package instead, so this project's own code compiles and links exactly
# as before.
set(MKW_AURORA_DIR "${CMAKE_CURRENT_LIST_DIR}/../aurora-main")

# The translator's explicit float casts are PPC single-precision rounding points.
# Fast-math may erase them and change guest-visible integer conversions.
set(MKW_TRANSLATED_PPC_FP_OPTIONS -fno-fast-math -ffp-contract=off)

# kpad.cpp derives the accelerometer values the game reads (magnitude, speed, acc_vertical) in
# native float math; network play needs them bit-identical on x86 and ARM, as the translated
# code is. axfx_native.cpp replays the AXFX reverb/delay callbacks' Broadway float operations; game_natives.cpp
# replays Havok's matrix decomposition in host single precision (each FMA is written out, never contracted).
set(MKW_PPC_SEMANTIC_RUNTIME_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/src/ppc_helpers.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/fpu_helpers.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/ppc_quantized.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/guest_ops_outlined.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/hle/input/kpad.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/hle/audio/axfx_native.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/hle/game_natives.cpp")
set_source_files_properties(${MKW_PPC_SEMANTIC_RUNTIME_SOURCES} PROPERTIES
    SKIP_UNITY_BUILD_INCLUSION ON
    SKIP_PRECOMPILE_HEADERS ON
    COMPILE_OPTIONS "${MKW_TRANSLATED_PPC_FP_OPTIONS}")
# game_natives.cpp checks the host FP exception flags after each native: an auto-vectorized operation computes lanes
# the original never does (a 4-lane divide padded with 0 raised divide-by-zero on every call), so it stays scalar.
set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/src/hle/game_natives.cpp" APPEND PROPERTY
    COMPILE_OPTIONS -fno-slp-vectorize -fno-vectorize)
# The run-time compiler's float code (src/jit) is checked against the interpreter's results bit for bit, and calls the same
# inline functions: the same exact-float options, whatever the target.
if(MKW_JIT)
    set_property(SOURCE ${MKW_JIT_SOURCES} APPEND PROPERTY COMPILE_OPTIONS "${MKW_TRANSLATED_PPC_FP_OPTIONS}")
endif()
# Match the optimization policy of the translated callers as well as their FP policy. guest_ops_outlined.cpp holds
# operations translated code used to inline (MKW_OUTLINE_GUEST_OPS): the same options keep them bit-identical.
set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/src/ppc_quantized.cpp" "${CMAKE_CURRENT_LIST_DIR}/src/guest_ops_outlined.cpp"
    APPEND PROPERTY COMPILE_OPTIONS "$<$<CONFIG:Release>:-O2>" -fno-slp-vectorize)

# ----------------------------------------------------------------------
# Third-party: aurora-main (provides SDL3 + GPU backends)
# ----------------------------------------------------------------------
if(MKW_NATIVE_PREBUILT_DIR)
    # Precompiled aurora + third-party archives. The source trees are still
    # present (the runtime includes aurora headers directly), they are simply
    # not compiled here.
    include("${CMAKE_CURRENT_LIST_DIR}/cmake/NativePrebuilt.cmake")
else()
    if(NOT EXISTS ${MKW_AURORA_DIR}/CMakeLists.txt)
        message(FATAL_ERROR "Requested aurora-main but ${MKW_AURORA_DIR} is missing")
    endif()
    set(DAWN_ENABLE_D3D11 OFF CACHE BOOL "" FORCE)
    if(MKW_PLATFORM_WINDOWS)
        set(DAWN_ENABLE_D3D12 ON CACHE BOOL "" FORCE)
        set(DAWN_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
        set(DAWN_ENABLE_METAL OFF CACHE BOOL "" FORCE)
        set(TINT_BUILD_HLSL_WRITER ON CACHE BOOL "" FORCE)
    elseif(MKW_PLATFORM_MACOS)
        set(DAWN_ENABLE_D3D12 OFF CACHE BOOL "" FORCE)
        set(DAWN_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
        set(DAWN_ENABLE_METAL ON CACHE BOOL "" FORCE)
        set(TINT_BUILD_HLSL_WRITER OFF CACHE BOOL "" FORCE)
    else()
        set(DAWN_ENABLE_D3D12 OFF CACHE BOOL "" FORCE)
        set(DAWN_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
        set(DAWN_ENABLE_METAL OFF CACHE BOOL "" FORCE)
        set(TINT_BUILD_HLSL_WRITER OFF CACHE BOOL "" FORCE)
    endif()
    set(DAWN_BUILD_SAMPLES OFF CACHE BOOL "" FORCE)
    set(DAWN_BUILD_TESTS OFF CACHE BOOL "" FORCE)

    # Provide a tiny stub for DXProgrammableCapture when the SDK/PIX headers are
    # missing (common on MinGW). Dawn only includes the header; no symbols are
    # referenced when PIX isn't present.
    if(MKW_PLATFORM_WINDOWS)
        set(MKW_DX_STUB_DIR "${CMAKE_BINARY_DIR}/aurora_dx_stubs")
        if(NOT EXISTS "${MKW_DX_STUB_DIR}/DXProgrammableCapture.h")
            file(MAKE_DIRECTORY ${MKW_DX_STUB_DIR})
            file(WRITE "${MKW_DX_STUB_DIR}/DXProgrammableCapture.h"
"#pragma once\n// Stubbed PIX capture header for Dawn; no functionality when PIX isn't present.\n")
        endif()
    endif()
    # Deliberately NOT injected project-wide. Only a from-source Dawn build ever
    # includes DXProgrammableCapture.h, and this tree consumes Dawn as a prebuilt
    # package (AURORA_DAWN_PROVIDER=package), so the old
    # include_directories()/add_compile_options(-I...) pair only added a dead
    # -I to every one of the ~500 third-party and runtime compile lines. The
    # aurora_* targets that do want it get it from the
    # target_include_directories() call further down; a from-source Dawn build
    # should add it to the Dawn targets the same way.

    # Keep SDL3 lean when aurora is enabled.
    set(SDL_SHARED OFF CACHE BOOL "" FORCE)
    set(SDL_STATIC ON CACHE BOOL "" FORCE)
    set(SDL_TEST OFF CACHE BOOL "" FORCE)

    # MinGW/WSL can choke on SDL precompiled headers; disable PCH for aurora/SDL.
    set(CMAKE_DISABLE_PRECOMPILE_HEADERS ON)
    # Isolate aurora build products to a subdirectory under the main build dir.
    add_subdirectory(${MKW_AURORA_DIR} ${CMAKE_BINARY_DIR}/aurora-build EXCLUDE_FROM_ALL)
    set(CMAKE_DISABLE_PRECOMPILE_HEADERS OFF)

    # Keep upstream Aurora split: several sources intentionally use file-local
    # names that collide under this repo's aggressive unity build settings.
    set(AURORA_TARGETS aurora_core aurora_gx aurora_pad aurora_si aurora_mtx aurora_vi)
    foreach(t ${AURORA_TARGETS})
        if(TARGET ${t})
            set_target_properties(${t} PROPERTIES UNITY_BUILD OFF)
            target_compile_options(${t} PRIVATE -pipe)
            if(MKW_PLATFORM_WINDOWS)
                target_include_directories(${t} PRIVATE ${MKW_DX_STUB_DIR})
            endif()
            # Aurora's own sources include Windows headers and call std::min/max;
            # they relied on the old project-wide NOMINMAX that no longer leaks
            # into this subtree, so the define is applied per target here.
            target_compile_definitions(${t} PRIVATE NOMINMAX)
        endif()
    endforeach()

    if(MKW_NATIVE_PREBUILT_EXPORT_DIR)
        include("${CMAKE_CURRENT_LIST_DIR}/cmake/NativePrebuiltExport.cmake")
    endif()
endif()

# Poyo's libraries (poyo_runtime, poyo_loader and what they pull in), with its own flags and before the project's
# definitions, like aurora-main.
if(MKW_POYO)
    set(POYO_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(POYO_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    add_subdirectory("${POYO_DIR}" "${CMAKE_BINARY_DIR}/poyo" EXCLUDE_FROM_ALL)
endif()

# Everything from here down is this project's own code, so this is where the
# project definitions enter the directory scope. A directory-scoped definition
# seeds the COMPILE_DEFINITIONS of targets as they are created, which means:
#   * aurora-main and its third-party tree were added above -> unaffected;
#   * mkw_runtime_common, the translated shard libraries and the products in
#     cmake/PublicProducts.cmake are all created below (that file is include()d,
#     not add_subdirectory()d, so it shares this directory scope) -> they pick
#     the definitions up exactly as before.
if(MKW_PROJECT_COMPILE_DEFINITIONS)
    add_compile_definitions(${MKW_PROJECT_COMPILE_DEFINITIONS})
endif()

# Runtime sources. CONFIGURE_DEPENDS costs one glob re-check per build (measured
# at ~55 ms across the 100+ globs this build already re-verifies for SDL), and it
# buys correctness: without it, a newly added src/*.cpp that is not referenced by
# a registration file is silently never compiled and never errors. The stale-glob
# failure mode is worth far more than the milliseconds.
file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS "src/*.cpp")
# The lean window base's one writable definition (memory_access.h): every other source declares it const, so it must
# not share a unity batch or the precompiled header with them.
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/src/lean_base.cpp" PROPERTIES
    SKIP_UNITY_BUILD_INCLUSION ON
    SKIP_PRECOMPILE_HEADERS ON)
# macOS's display timing (V-Sync's display lock) includes CoreVideo, whose headers don't mix with the Wii SDK's.
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/src/display_timing_macos.cpp" PROPERTIES
    SKIP_UNITY_BUILD_INCLUSION ON
    SKIP_PRECOMPILE_HEADERS ON)
if(NOT MKW_JIT)
    file(GLOB MKW_JIT_UNUSED_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/src/jit/*.cpp")
    list(REMOVE_ITEM SOURCES ${MKW_JIT_UNUSED_SOURCES})
endif()
if(NOT MKW_FLAT_MEMORY)
    list(REMOVE_ITEM SOURCES "${CMAKE_CURRENT_LIST_DIR}/src/guest_flat_memory.cpp")
endif()
# The Poyo bridge (src/poyo) includes Poyo's headers, which share directory names with the runtime's (isa/): its own
# object library (cmake/PublicProducts.cmake), never part of mkw_runtime_common.
file(GLOB MKW_POYO_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/src/poyo/*.cpp")
list(REMOVE_ITEM SOURCES ${MKW_POYO_SOURCES})
if(MKW_TARGET_ARM64)
    enable_language(ASM)
    set(MKW_CONTEXT_ASM "${CMAKE_CURRENT_LIST_DIR}/src/platform/aarch64/co_switch.S")
    list(APPEND SOURCES "${MKW_CONTEXT_ASM}")
endif()
# Disc images (src/disc): the game's data read straight from an .iso/.wbfs/.ciso/.gcz/.wia/.rvz. Its own
# library so the tests link it without the runtime. RVZ's zstd comes from the decoder-only amalgamation of
# zstd 1.5.8 vendored in third_party/zstd (BSD; generated with upstream's build/single_file_libs), so
# disconnected builds have it too; Horizon links the system libzstd its Vulkan driver already needs.
file(GLOB MKW_DISC_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/src/disc/*.cpp")
list(REMOVE_ITEM SOURCES ${MKW_DISC_SOURCES})
add_library(mkw_disc STATIC ${MKW_DISC_SOURCES})
add_library(mkw::disc ALIAS mkw_disc)
target_include_directories(mkw_disc PUBLIC "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(mkw_disc PUBLIC cxx_std_17)
target_link_libraries(mkw_disc PRIVATE mkw::cryptopp)
target_compile_definitions(mkw_disc PRIVATE DISC_HAVE_ZSTD)
set_target_properties(mkw_disc PROPERTIES UNITY_BUILD OFF)
if(TARGET libzstd_static)
    target_link_libraries(mkw_disc PRIVATE libzstd_static)
elseif(MKW_PLATFORM_SWITCH)
    target_link_libraries(mkw_disc PRIVATE zstd)
else()
    add_library(mkw_zstd_decompress STATIC third_party/zstd/zstddeclib.c)
    target_include_directories(mkw_zstd_decompress PUBLIC third_party/zstd)
    set_target_properties(mkw_zstd_decompress PROPERTIES UNITY_BUILD OFF)
    if(NOT MSVC)
        target_compile_options(mkw_zstd_decompress PRIVATE -w)
    endif()
    target_link_libraries(mkw_disc PRIVATE mkw_zstd_decompress)
endif()
# GCZ is zlib; aurora brings zlib in.
if(TARGET ZLIB::ZLIB)
    target_link_libraries(mkw_disc PRIVATE ZLIB::ZLIB)
    target_compile_definitions(mkw_disc PRIVATE DISC_HAVE_ZLIB)
endif()

set(MKW_PLATFORM_SOURCE "${CMAKE_CURRENT_LIST_DIR}/src/platform/host_platform.cpp")
# The region-module loader is its own executable (cmake/PublicProducts.cmake, MKW_ENGINE_MODULE), not runtime code.
list(REMOVE_ITEM SOURCES "${CMAKE_CURRENT_LIST_DIR}/src/product/engine_loader.cpp")
# The host ISA guard is the one translation unit that must not receive the
# x86-64-v3 flags, so it gets its own object library instead of riding along in
# mkw_runtime_common. See cmake/PublicProducts.cmake and the file's own header.
set(MKW_CPU_BASELINE_SOURCE "${CMAKE_CURRENT_LIST_DIR}/src/host_cpu_baseline.cpp")
list(REMOVE_ITEM SOURCES
     ${MKW_CPU_BASELINE_SOURCE} ${MKW_PLATFORM_SOURCE})

# This deliberately small library contains host services that are safe to
# validate before guest memory and fiber work makes a full runtime build viable.
add_library(mkw_platform STATIC "${MKW_PLATFORM_SOURCE}")
target_include_directories(mkw_platform PUBLIC "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(mkw_platform PUBLIC cxx_std_17)
set_target_properties(mkw_platform PROPERTIES UNITY_BUILD OFF)

# Keep these independent from Aurora's BUILD_TESTING option: they validate the
# project's host-platform contracts, not Aurora's third-party test suite.
enable_testing()
if(MKW_BUILD_PSQ_TESTS)
    foreach(psq_test IN ITEMS helpers scalar_store scalar_store_lean)
        set(psq_source "${psq_test}")
        set(psq_lean 0)
        if(psq_test STREQUAL "scalar_store_lean")
            set(psq_source scalar_store)
            set(psq_lean 1)
        endif()
        set(psq_target "mkw_psq_${psq_test}_tests")
        add_executable(${psq_target}
            "${CMAKE_CURRENT_LIST_DIR}/tests/psq_${psq_source}_tests.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/src/ppc_quantized.cpp")
        target_include_directories(${psq_target} PRIVATE
            "${CMAKE_CURRENT_LIST_DIR}/tests/psq_memory"
            "${CMAKE_CURRENT_LIST_DIR}/include/isa"
            "${CMAKE_CURRENT_LIST_DIR}/include")
        target_compile_features(${psq_target} PRIVATE cxx_std_17)
        target_compile_definitions(${psq_target} PRIVATE MKW_LEAN_MEMORY=${psq_lean})
        target_compile_options(${psq_target} PRIVATE
            "$<$<CONFIG:Release>:-O2>" ${MKW_TRANSLATED_PPC_FP_OPTIONS} -fno-slp-vectorize)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
            target_compile_options(${psq_target} PRIVATE ${MKW_BASELINE_ARCH_FLAG})
        endif()
        set_target_properties(${psq_target} PROPERTIES UNITY_BUILD OFF)
        add_test(NAME ${psq_target} COMMAND ${psq_target})
    endforeach()
    add_test(NAME mkw_psq_reserved_tests COMMAND "${CMAKE_COMMAND}"
        "-DPSQ_TEST_EXECUTABLE=$<TARGET_FILE:mkw_psq_helpers_tests>"
        "-DPSQ_TEST_EMULATOR=$<TARGET_PROPERTY:mkw_psq_helpers_tests,CROSSCOMPILING_EMULATOR>"
        -P "${CMAKE_CURRENT_LIST_DIR}/tests/psq_reserved_tests.cmake")
endif()

add_executable(mkw_cr_logical_tests EXCLUDE_FROM_ALL "${CMAKE_CURRENT_LIST_DIR}/tests/cr_logical_tests.cpp")
target_include_directories(mkw_cr_logical_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(mkw_cr_logical_tests PRIVATE cxx_std_17)
add_test(NAME mkw_cr_logical_tests COMMAND mkw_cr_logical_tests)

add_executable(mkw_cr_field_tests EXCLUDE_FROM_ALL "${CMAKE_CURRENT_LIST_DIR}/tests/cr_field_tests.cpp")
target_include_directories(mkw_cr_field_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(mkw_cr_field_tests PRIVATE cxx_std_20)
add_test(NAME mkw_cr_field_tests COMMAND mkw_cr_field_tests)

# Where a mod's copy of a module holds the disc's functions (include/module_function_match.h, bug report #440).
add_executable(mkw_module_function_match_tests EXCLUDE_FROM_ALL "${CMAKE_CURRENT_LIST_DIR}/tests/module_function_match_tests.cpp")
target_include_directories(mkw_module_function_match_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(mkw_module_function_match_tests PRIVATE cxx_std_20)
add_test(NAME mkw_module_function_match_tests COMMAND mkw_module_function_match_tests)

# DetClock's frame pacing (src/det_clock.cpp): where a match's frames wait for real time. Sleeps for ~0.2 s.
add_executable(mkw_det_clock_tests EXCLUDE_FROM_ALL "${CMAKE_CURRENT_LIST_DIR}/tests/det_clock_tests.cpp")
target_include_directories(mkw_det_clock_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(mkw_det_clock_tests PRIVATE cxx_std_20)
add_test(NAME mkw_det_clock_tests COMMAND mkw_det_clock_tests)
set_tests_properties(mkw_det_clock_tests PROPERTIES TIMEOUT 30)

option(MKW_BUILD_SNAPSHOT_TESTS "Build snapshot reference-image tests" OFF)
if(MKW_BUILD_SNAPSHOT_TESTS)
    add_executable(mkw_snapshot_store_tests tests/snapshot_store_tests.cpp)
    target_include_directories(mkw_snapshot_store_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
    target_compile_features(mkw_snapshot_store_tests PRIVATE cxx_std_20)
    target_compile_options(mkw_snapshot_store_tests PRIVATE -UNDEBUG)
    add_test(NAME mkw_snapshot_store_tests COMMAND mkw_snapshot_store_tests)
endif()

option(MKW_BUILD_INTERPRETER_TESTS "Build CPU-only interpreter regression tests" OFF)
if(MKW_BUILD_INTERPRETER_TESTS)
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/interpreter-test-config/generated/RuntimeConfig.h"
        CONTENT "#pragma once\n#include <cstdint>\nnamespace RuntimeConfig { inline constexpr uint32_t SDA1_BASE = 0, SDA2_BASE = 0; }\n")
    # What the targets that compile src/ppc_interpreter.cpp share: the runtime sources and stubs, the definitions, the
    # include directories and the options. With MKW_JIT, the compiler's sources and xbyak too.
    function(mkw_configure_interpreter_test target)
        target_sources(${target} PRIVATE
            tests/interpreter_test_support.cpp
            src/abi_bridge.cpp src/fpu_helpers.cpp src/memory.cpp src/lean_base.cpp src/lean_window.cpp
            src/ppc_helpers.cpp src/ppc_quantized.cpp src/ppc_interpreter.cpp src/ppc_interpreter_diag.cpp src/det_clock.cpp)
        if(MKW_FLAT_MEMORY)
            target_sources(${target} PRIVATE src/guest_flat_memory.cpp)
        endif()
        target_compile_definitions(${target} PRIVATE
            MKW_LEAN_MEMORY=$<BOOL:${MKW_LEAN_MEMORY}> MKW_FLAT_MEMORY=$<BOOL:${MKW_FLAT_MEMORY}>)
        target_include_directories(${target} PRIVATE
            "${CMAKE_CURRENT_BINARY_DIR}/interpreter-test-config"
            "${CMAKE_CURRENT_LIST_DIR}/include" "${CMAKE_CURRENT_LIST_DIR}/..")
        if(MKW_JIT)
            target_sources(${target} PRIVATE ${MKW_JIT_SOURCES})
            target_compile_definitions(${target} PRIVATE MKW_JIT=1)
            target_include_directories(${target} SYSTEM PRIVATE "${MKW_JIT_XBYAK_DIR}")
        endif()
        target_compile_features(${target} PRIVATE cxx_std_20)
        target_compile_options(${target} PRIVATE
            -UNDEBUG ${MKW_TRANSLATED_PPC_FP_OPTIONS} -ffunction-sections -fdata-sections)
        # The engine's own floor (MKW_HOST_ISA): with -DMKW_HOST_ISA=v2 these test the code the older CPUs' engine runs, the
        # run-time compiler's paths without FMA, BMI2 and LZCNT included.
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
            target_compile_options(${target} PRIVATE ${MKW_BASELINE_ARCH_FLAG})
        endif()
        if(WIN32)
            target_link_libraries(${target} PRIVATE dbghelp)  # memory.cpp's symbol lookup for fatal reports
        endif()
        if(APPLE)
            target_link_options(${target} PRIVATE -Wl,-dead_strip)
        else()
            target_link_options(${target} PRIVATE -Wl,--gc-sections)
        endif()
        set_target_properties(${target} PROPERTIES UNITY_BUILD OFF)
    endfunction()

    add_executable(mkw_interpreter_call_forms_tests tests/interpreter_call_forms_tests.cpp)
    mkw_configure_interpreter_test(mkw_interpreter_call_forms_tests)
    add_test(NAME mkw_interpreter_call_forms_tests COMMAND mkw_interpreter_call_forms_tests)
    foreach(interp_mode IN ITEMS cached classic verify)
        add_test(NAME mkw_interpreter_${interp_mode}_online_tests COMMAND mkw_interpreter_call_forms_tests)
        set_tests_properties(mkw_interpreter_${interp_mode}_online_tests PROPERTIES
            ENVIRONMENT "BRAWL_TEST_ONLINE_CORE=1;BRAWL_INTERP=${interp_mode}")
    endforeach()
    if(MKW_JIT)
        # The same tests with the run-time compiler off: the interpreter alone stays correct.
        add_test(NAME mkw_interpreter_nojit_tests COMMAND mkw_interpreter_call_forms_tests)
        set_tests_properties(mkw_interpreter_nojit_tests PROPERTIES ENVIRONMENT "BRAWL_JIT=0")
    endif()

    # Each op of the run-time compiler against the interpreter, on the same sources as the interpreter tests.
    if(MKW_JIT AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/tests/jit_differential_tests.cpp")
        add_executable(mkw_jit_differential_tests tests/jit_differential_tests.cpp)
        mkw_configure_interpreter_test(mkw_jit_differential_tests)
        add_test(NAME mkw_jit_differential_tests COMMAND mkw_jit_differential_tests)
        add_test(NAME mkw_jit_differential_interp_tests COMMAND mkw_jit_differential_tests)
        set_tests_properties(mkw_jit_differential_interp_tests PROPERTIES ENVIRONMENT "BRAWL_JIT=0")
        add_test(NAME mkw_jit_differential_jit_tests COMMAND mkw_jit_differential_tests)
        # guarded code (and everything else) with the stores' policy test in line, not the store view's faults
        add_test(NAME mkw_jit_differential_policy_tests COMMAND mkw_jit_differential_tests)
        set_tests_properties(mkw_jit_differential_policy_tests PROPERTIES ENVIRONMENT "BRAWL_LEAN_STORE_VIEW=0")
        # every line tested (BRAWL_JIT_GUARD=0: no guarded code; the guarded stages expect none)
        add_test(NAME mkw_jit_differential_noguard_tests COMMAND mkw_jit_differential_tests)
        set_tests_properties(mkw_jit_differential_noguard_tests PROPERTIES ENVIRONMENT "BRAWL_JIT_GUARD=0")
        # the window alone: loads mask their address, stores test the policy in line
        add_test(NAME mkw_jit_differential_noalias_tests COMMAND mkw_jit_differential_tests)
        set_tests_properties(mkw_jit_differential_noalias_tests PROPERTIES ENVIRONMENT "BRAWL_LEAN_ALIAS=0")
        if(WIN32)  # Windows without the function tables: no direct calls, host calls between blocks or inline ways
            add_test(NAME mkw_jit_differential_nodirect_tests COMMAND mkw_jit_differential_tests)
            set_tests_properties(mkw_jit_differential_nodirect_tests PROPERTIES ENVIRONMENT "BRAWL_JIT_DIRECT_CALLS=0")
        endif()
    endif()

    # The floating point group of the run-time compiler against the classic interpreter, over edge values, forms, aliases and
    # random bit patterns; the same again with every arithmetic kind forced to call its helper.
    if(MKW_JIT AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/tests/jit_fp_tests.cpp")
        add_executable(mkw_jit_fp_tests tests/jit_fp_tests.cpp)
        mkw_configure_interpreter_test(mkw_jit_fp_tests)
        add_test(NAME mkw_jit_fp_tests COMMAND mkw_jit_fp_tests)
        add_test(NAME mkw_jit_fp_helper_tests COMMAND mkw_jit_fp_tests)
        set_tests_properties(mkw_jit_fp_helper_tests PROPERTIES ENVIRONMENT "BRAWL_JIT_FP_HELPERS=1")
    endif()

    # The run-time compiler's core: links, retiring, replaced blocks, the code limit.
    if(MKW_JIT AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/tests/jit_int_tests.cpp")
        add_executable(mkw_jit_int_tests tests/jit_int_tests.cpp)
        mkw_configure_interpreter_test(mkw_jit_int_tests)
        add_test(NAME mkw_jit_int_tests COMMAND mkw_jit_int_tests)
    endif()
    if(MKW_JIT AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/tests/jit_mem_tests.cpp")
        add_executable(mkw_jit_mem_tests tests/jit_mem_tests.cpp)
        mkw_configure_interpreter_test(mkw_jit_mem_tests)
        add_test(NAME mkw_jit_mem_tests COMMAND mkw_jit_mem_tests)
        # the stores without the store view (as on hosts without it): the policy tested in line, groups' range tests
        add_test(NAME mkw_jit_mem_policy_tests COMMAND mkw_jit_mem_tests)
        set_tests_properties(mkw_jit_mem_policy_tests PROPERTIES ENVIRONMENT "BRAWL_LEAN_STORE_VIEW=0")
    endif()
    if(MKW_JIT AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/tests/jit_branch_tests.cpp")
        add_executable(mkw_jit_branch_tests tests/jit_branch_tests.cpp)
        mkw_configure_interpreter_test(mkw_jit_branch_tests)
        add_test(NAME mkw_jit_branch_tests COMMAND mkw_jit_branch_tests)
        # the same programs entered through jit_enter_direct (as the game enters patched code), so calls between patched
        # functions take subcall frames; again with code space far from the executable and the other bookkeeping switches
        add_test(NAME mkw_jit_branch_direct_tests COMMAND mkw_jit_branch_tests)
        set_tests_properties(mkw_jit_branch_direct_tests PROPERTIES ENVIRONMENT "JIT_BRANCH_DIRECT=1")
        add_test(NAME mkw_jit_branch_direct_far_tests COMMAND mkw_jit_branch_tests)
        set_tests_properties(mkw_jit_branch_direct_far_tests PROPERTIES
            ENVIRONMENT "JIT_BRANCH_DIRECT=1;BRAWL_JIT_FAR_JUMPS=1;BRAWL_JIT_FAR_MEMORY=1;BRAWL_JIT_EXEC_MEM=1;BRAWL_JIT_BLOCK_PC=1")
        # without guarded code (BRAWL_JIT_GUARD=0): the guarded host-call stages expect none, plain and entered directly
        add_test(NAME mkw_jit_branch_noguard_tests COMMAND mkw_jit_branch_tests)
        set_tests_properties(mkw_jit_branch_noguard_tests PROPERTIES ENVIRONMENT "BRAWL_JIT_GUARD=0")
        add_test(NAME mkw_jit_branch_direct_noguard_tests COMMAND mkw_jit_branch_tests)
        set_tests_properties(mkw_jit_branch_direct_noguard_tests PROPERTIES ENVIRONMENT "JIT_BRANCH_DIRECT=1;BRAWL_JIT_GUARD=0")
        if(WIN32)  # Windows without the function tables (BRAWL_JIT_DIRECT_CALLS=0)
            add_test(NAME mkw_jit_branch_nodirect_tests COMMAND mkw_jit_branch_tests)
            set_tests_properties(mkw_jit_branch_nodirect_tests PROPERTIES ENVIRONMENT "BRAWL_JIT_DIRECT_CALLS=0")
            add_test(NAME mkw_jit_branch_direct_nodirect_tests COMMAND mkw_jit_branch_tests)
            set_tests_properties(mkw_jit_branch_direct_nodirect_tests PROPERTIES ENVIRONMENT "JIT_BRANCH_DIRECT=1;BRAWL_JIT_DIRECT_CALLS=0")
        endif()
    endif()
    if(MKW_JIT AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/tests/jit_quality_tests.cpp")
        add_executable(mkw_jit_quality_tests tests/jit_quality_tests.cpp)
        mkw_configure_interpreter_test(mkw_jit_quality_tests)
        add_test(NAME mkw_jit_quality_tests COMMAND mkw_jit_quality_tests)
        add_test(NAME mkw_jit_quality_far_tests COMMAND mkw_jit_quality_tests)
        set_tests_properties(mkw_jit_quality_far_tests PROPERTIES ENVIRONMENT "BRAWL_JIT_FAR_JUMPS=1")
    endif()
    if(MKW_JIT AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/tests/jit_generic_tests.cpp")
        add_executable(mkw_jit_generic_tests tests/jit_generic_tests.cpp)
        mkw_configure_interpreter_test(mkw_jit_generic_tests)
        add_test(NAME mkw_jit_generic_tests COMMAND mkw_jit_generic_tests)
        add_test(NAME mkw_jit_generic_fallback_tests COMMAND mkw_jit_generic_tests)
        set_tests_properties(mkw_jit_generic_fallback_tests PROPERTIES ENVIRONMENT "BRAWL_JIT_GENERIC=0")
    endif()
    if(MKW_JIT AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/tests/jit_forms_tests.cpp")
        add_executable(mkw_jit_forms_tests tests/jit_forms_tests.cpp)
        mkw_configure_interpreter_test(mkw_jit_forms_tests)
        add_test(NAME mkw_jit_forms_tests COMMAND mkw_jit_forms_tests)
        add_test(NAME mkw_jit_forms_helper_tests COMMAND mkw_jit_forms_tests)
        set_tests_properties(mkw_jit_forms_helper_tests PROPERTIES ENVIRONMENT "BRAWL_JIT_FP_HELPERS=1")
        add_test(NAME mkw_jit_forms_fallback_tests COMMAND mkw_jit_forms_tests)
        set_tests_properties(mkw_jit_forms_fallback_tests PROPERTIES ENVIRONMENT "BRAWL_JIT_FALLBACK=fp,mem")
    endif()
    if(MKW_JIT AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/tests/jit_stale_tests.cpp")
        add_executable(mkw_jit_stale_tests tests/jit_stale_tests.cpp)
        mkw_configure_interpreter_test(mkw_jit_stale_tests)
        add_test(NAME mkw_jit_stale_tests COMMAND mkw_jit_stale_tests)
    endif()
    # The Gecko code handler's native body (src/hle/gecko_handler.cpp) against the handler binary run by the interpreter,
    # over hand-written and random code lists, game writes and rollback events; the same with the write plan's
    # self-check on.
    if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/tests/gecko_handler_tests.cpp")
        add_executable(mkw_gecko_handler_tests tests/gecko_handler_tests.cpp src/hle/gecko_handler.cpp)
        mkw_configure_interpreter_test(mkw_gecko_handler_tests)
        target_include_directories(mkw_gecko_handler_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src/hle")
        target_compile_definitions(mkw_gecko_handler_tests PRIVATE
            "GECKO_TEST_HANDLER_BIN=\"${CMAKE_CURRENT_LIST_DIR}/../projects/brawl/gecko/codehandler.bin\"")
        target_link_libraries(mkw_gecko_handler_tests PRIVATE Threads::Threads)
        add_test(NAME mkw_gecko_handler_tests COMMAND mkw_gecko_handler_tests)
        add_test(NAME mkw_gecko_handler_verify_tests COMMAND mkw_gecko_handler_tests)
        set_tests_properties(mkw_gecko_handler_verify_tests PROPERTIES ENVIRONMENT "BRAWL_GECKO_PLAN_VERIFY=1")
        add_test(NAME mkw_gecko_handler_inject_tests COMMAND mkw_gecko_handler_tests)
        set_tests_properties(mkw_gecko_handler_inject_tests PROPERTIES ENVIRONMENT "GECKO_TEST_INJECT=1" WILL_FAIL TRUE)
        set_tests_properties(mkw_gecko_handler_tests mkw_gecko_handler_verify_tests PROPERTIES TIMEOUT 300)
    endif()
    if(MKW_JIT AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/tests/jit_quality_tests.cpp")
        add_test(NAME mkw_jit_quality_bookkeeping_tests COMMAND mkw_jit_quality_tests)
        set_tests_properties(mkw_jit_quality_bookkeeping_tests PROPERTIES
            ENVIRONMENT "BRAWL_JIT_EXEC_MEM=1;BRAWL_JIT_BLOCK_PC=1;BRAWL_JIT_NO_FUSED_FLAGS=1")
    endif()
    if(MKW_JIT AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/tests/jit_core_tests.cpp")
        add_executable(mkw_jit_core_tests tests/jit_core_tests.cpp)
        mkw_configure_interpreter_test(mkw_jit_core_tests)
        add_test(NAME mkw_jit_core_tests COMMAND mkw_jit_core_tests)
    endif()

    # The memory map (include/guest_memory_map.h, Memory::Init) against Dolphin's decode, page by page, and MEM1's
    # mirrors and tail in use, on the same runtime sources and stubs as the interpreter tests.
    add_executable(mkw_guest_memory_map_tests tests/guest_memory_map_tests.cpp)
    mkw_configure_interpreter_test(mkw_guest_memory_map_tests)
    target_link_libraries(mkw_guest_memory_map_tests PRIVATE Threads::Threads)
    add_test(NAME mkw_guest_memory_map_tests COMMAND mkw_guest_memory_map_tests)
    set_tests_properties(mkw_guest_memory_map_tests PROPERTIES TIMEOUT 300)
endif()

# Executable memory for the run-time compiler, and xbyak emitting into it. Needs no interpreter.
if(MKW_JIT)
    add_executable(mkw_jit_exec_memory_tests tests/jit_exec_memory_tests.cpp src/jit/jit_exec_memory.cpp)
    target_include_directories(mkw_jit_exec_memory_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
    target_include_directories(mkw_jit_exec_memory_tests SYSTEM PRIVATE "${MKW_JIT_XBYAK_DIR}")
    target_compile_definitions(mkw_jit_exec_memory_tests PRIVATE MKW_JIT=1)
    target_compile_features(mkw_jit_exec_memory_tests PRIVATE cxx_std_20)
    target_compile_options(mkw_jit_exec_memory_tests PRIVATE -UNDEBUG)
    find_package(Threads REQUIRED)
    target_link_libraries(mkw_jit_exec_memory_tests PRIVATE Threads::Threads)
    set_target_properties(mkw_jit_exec_memory_tests PROPERTIES UNITY_BUILD OFF)
    add_test(NAME mkw_jit_exec_memory_tests COMMAND mkw_jit_exec_memory_tests)
    # the code chunks advised for huge pages (off by default)
    add_test(NAME mkw_jit_exec_memory_huge_tests COMMAND mkw_jit_exec_memory_tests)
    set_tests_properties(mkw_jit_exec_memory_huge_tests PROPERTIES ENVIRONMENT "BRAWL_JIT_HUGEPAGES=1")
endif()

add_executable(mkw_platform_paths_tests "${CMAKE_CURRENT_LIST_DIR}/tests/platform_paths_tests.cpp")
target_link_libraries(mkw_platform_paths_tests PRIVATE mkw_platform)
target_compile_features(mkw_platform_paths_tests PRIVATE cxx_std_17)
add_test(NAME mkw_platform_paths_tests COMMAND mkw_platform_paths_tests)

add_executable(mkw_disc_image_tests "${CMAKE_CURRENT_LIST_DIR}/tests/disc_image_tests.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/dvd_root.cpp")
target_link_libraries(mkw_disc_image_tests PRIVATE mkw::disc mkw::cryptopp)
target_compile_features(mkw_disc_image_tests PRIVATE cxx_std_20)
if(TARGET ZLIB::ZLIB)
    target_link_libraries(mkw_disc_image_tests PRIVATE ZLIB::ZLIB)
    target_compile_definitions(mkw_disc_image_tests PRIVATE DISC_HAVE_ZLIB)
endif()
add_test(NAME mkw_disc_image_tests COMMAND mkw_disc_image_tests)
# Checks a real image against its extraction (needs a game, so not a test): mkw_disc_image_compare <DATA> <image>...
add_executable(mkw_disc_image_compare EXCLUDE_FROM_ALL "${CMAKE_CURRENT_LIST_DIR}/tests/disc_image_compare.cpp")
target_link_libraries(mkw_disc_image_compare PRIVATE mkw::disc)
if(MINGW)
    # Its entry point is wmain (Unicode paths), which MinGW links only with -municode.
    target_link_options(mkw_disc_image_compare PRIVATE -municode)
endif()
target_compile_features(mkw_disc_image_compare PRIVATE cxx_std_20)

add_executable(mkw_runtime_config_tests "${CMAKE_CURRENT_LIST_DIR}/tests/runtime_config_tests.cpp")
target_include_directories(mkw_runtime_config_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/include"
    "${CMAKE_CURRENT_LIST_DIR}/third_party/toml11")
target_compile_features(mkw_runtime_config_tests PRIVATE cxx_std_20)
add_test(NAME mkw_runtime_config_tests COMMAND mkw_runtime_config_tests)

add_executable(mkw_nand_save_tests "${CMAKE_CURRENT_LIST_DIR}/tests/nand_save_tests.cpp")
target_include_directories(mkw_nand_save_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(mkw_nand_save_tests PRIVATE cxx_std_17)
add_test(NAME mkw_nand_save_tests COMMAND mkw_nand_save_tests)

add_executable(mkw_save_key_tests "${CMAKE_CURRENT_LIST_DIR}/tests/save_key_tests.cpp")
target_include_directories(mkw_save_key_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(mkw_save_key_tests PRIVATE cxx_std_17)
add_test(NAME mkw_save_key_tests COMMAND mkw_save_key_tests)

add_executable(mkw_nand_settings_tests "${CMAKE_CURRENT_LIST_DIR}/tests/nand_settings_tests.cpp")
find_package(Threads REQUIRED)
target_link_libraries(mkw_nand_settings_tests PRIVATE Threads::Threads)
target_include_directories(mkw_nand_settings_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(mkw_nand_settings_tests PRIVATE cxx_std_17)
add_test(NAME mkw_nand_settings_tests COMMAND mkw_nand_settings_tests)

add_executable(mkw_sc_serial_tests "${CMAKE_CURRENT_LIST_DIR}/tests/sc_serial_tests.cpp")
target_include_directories(mkw_sc_serial_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(mkw_sc_serial_tests PRIVATE cxx_std_17)
add_test(NAME mkw_sc_serial_tests COMMAND mkw_sc_serial_tests)

# The input expression engine is self-contained, so it can be exercised without
# linking the runtime or SDL.
add_executable(mkw_input_expr_tests
    "${CMAKE_CURRENT_LIST_DIR}/tests/test_expr.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/input_expr.cpp")
target_include_directories(mkw_input_expr_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(mkw_input_expr_tests PRIVATE cxx_std_17)
add_test(NAME mkw_input_expr_tests COMMAND mkw_input_expr_tests)

# The B0XX keyboard layout's evaluator (aurora's pad/b0xx.cpp) is plain C++ without SDL: compiled here alone against
# HayBox's Project M values.
add_executable(mkw_b0xx_keyboard_tests
    "${CMAKE_CURRENT_LIST_DIR}/tests/b0xx_keyboard_tests.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../aurora-main/lib/dolphin/pad/b0xx.cpp")
target_include_directories(mkw_b0xx_keyboard_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../aurora-main/include")
target_compile_definitions(mkw_b0xx_keyboard_tests PRIVATE TARGET_PC)
target_compile_features(mkw_b0xx_keyboard_tests PRIVATE cxx_std_17)
add_test(NAME mkw_b0xx_keyboard_tests COMMAND mkw_b0xx_keyboard_tests)

# Test the same context backend linked into the runtime on each target.
add_executable(mkw_host_context_tests
    "${CMAKE_CURRENT_LIST_DIR}/tests/host_context_tests.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/host_context.cpp"
    ${MKW_CONTEXT_ASM})
target_include_directories(mkw_host_context_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(mkw_host_context_tests PRIVATE cxx_std_17)
if(TARGET mkw::libco)
    target_link_libraries(mkw_host_context_tests PRIVATE mkw::libco)
endif()
add_test(NAME mkw_host_context_tests COMMAND mkw_host_context_tests)

# Exercise RAM, CPU and host-stack restoration without a disc or renderer.
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/save-state-test-config/generated/RuntimeConfig.h"
    CONTENT "#pragma once\n#include <cstdint>\nnamespace RuntimeConfig { inline constexpr uint32_t SDA1_BASE = 0; }\n")
add_executable(mkw_save_states_tests
    "${CMAKE_CURRENT_LIST_DIR}/tests/save_states_tests.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/save_states.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/host_context.cpp"
    ${MKW_CONTEXT_ASM})
target_include_directories(mkw_save_states_tests PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/save-state-test-config"
    "${CMAKE_CURRENT_LIST_DIR}/include" "${CMAKE_CURRENT_LIST_DIR}/src")
target_compile_features(mkw_save_states_tests PRIVATE cxx_std_20)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
    target_compile_options(mkw_save_states_tests PRIVATE ${MKW_BASELINE_ARCH_FLAG})
endif()
if(TARGET mkw::libco)
    target_link_libraries(mkw_save_states_tests PRIVATE mkw::libco)
endif()
if(TARGET libzstd_static)
    target_link_libraries(mkw_save_states_tests PRIVATE libzstd_static)
    target_compile_definitions(mkw_save_states_tests PRIVATE SAVE_STATES_ZSTD)
endif()
add_test(NAME mkw_save_states_tests COMMAND mkw_save_states_tests)
set_tests_properties(mkw_save_states_tests PROPERTIES TIMEOUT 30)

if(MKW_TARGET_ARM64)
    add_executable(mkw_aarch64_context_abi_tests
        "${CMAKE_CURRENT_LIST_DIR}/tests/aarch64_context_abi_tests.cpp"
        ${MKW_CONTEXT_ASM})
    target_compile_features(mkw_aarch64_context_abi_tests PRIVATE cxx_std_17)
    add_test(NAME mkw_aarch64_context_abi_tests COMMAND mkw_aarch64_context_abi_tests)
endif()

if(UNIX AND NOT MKW_LEAN_MEMORY)  # flat memory's fault handling (they build with MKW_FLAT_MEMORY=1)
    foreach(target IN ITEMS mkw_memory_fault_report_tests mkw_mod_fault_report_tests)
        add_executable(${target} "${CMAKE_CURRENT_LIST_DIR}/tests/fault_report_tests.cpp")
        target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
        target_compile_features(${target} PRIVATE cxx_std_20)
        target_compile_definitions(${target} PRIVATE MKW_FLAT_MEMORY=1)
        target_link_libraries(${target} PRIVATE Threads::Threads)
        add_test(NAME ${target} COMMAND ${target})
        set_tests_properties(${target} PROPERTIES TIMEOUT 15)
    endforeach()
    target_compile_definitions(mkw_mod_fault_report_tests PRIVATE TEST_MOD_FAULT_REPORT=1)
    target_link_libraries(mkw_mod_fault_report_tests PRIVATE mkw::toml11)

    add_executable(mkw_guest_flat_memory_tests
        "${CMAKE_CURRENT_LIST_DIR}/tests/guest_flat_memory_tests.cpp")
    target_include_directories(mkw_guest_flat_memory_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
    target_compile_features(mkw_guest_flat_memory_tests PRIVATE cxx_std_20)
    target_compile_definitions(mkw_guest_flat_memory_tests PRIVATE MKW_FLAT_MEMORY=1)
    target_link_libraries(mkw_guest_flat_memory_tests PRIVATE Threads::Threads)
    add_test(NAME mkw_guest_flat_memory_tests COMMAND mkw_guest_flat_memory_tests)
    set_tests_properties(mkw_guest_flat_memory_tests PROPERTIES TIMEOUT 30)
endif()

if(UNIX)
    add_executable(mkw_host_fault_context_tests "${CMAKE_CURRENT_LIST_DIR}/tests/host_fault_context_tests.cpp")
    target_include_directories(mkw_host_fault_context_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
    target_compile_features(mkw_host_fault_context_tests PRIVATE cxx_std_20)
    add_test(NAME mkw_host_fault_context_tests COMMAND mkw_host_fault_context_tests)
    set_tests_properties(mkw_host_fault_context_tests PROPERTIES TIMEOUT 30)

    # The lean window's OS calls (src/lean_window.cpp) with MEM1's mirror layout; the second variant takes the shared memory
    # object (or temporary file) macOS uses instead of memfd.
    foreach(target IN ITEMS mkw_lean_window_tests mkw_lean_window_file_tests)
        add_executable(${target} "${CMAKE_CURRENT_LIST_DIR}/tests/lean_window_tests.cpp")
        target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
        target_compile_features(${target} PRIVATE cxx_std_20)
        add_test(NAME ${target} COMMAND ${target})
        set_tests_properties(${target} PROPERTIES TIMEOUT 30)
    endforeach()
    target_compile_definitions(mkw_lean_window_file_tests PRIVATE MKW_LEAN_WINDOW_NO_MEMFD=1)

endif()
if(WIN32)
    # The same on Windows (placeholders and section views, the aliased view's layout included).
    add_executable(mkw_lean_window_tests "${CMAKE_CURRENT_LIST_DIR}/tests/lean_window_tests.cpp")
    target_include_directories(mkw_lean_window_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
    target_compile_features(mkw_lean_window_tests PRIVATE cxx_std_20)
    add_test(NAME mkw_lean_window_tests COMMAND mkw_lean_window_tests)
    set_tests_properties(mkw_lean_window_tests PROPERTIES TIMEOUT 30)
endif()
if(UNIX)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT MKW_PLATFORM_ANDROID)
        # The executable's text on 2 MiB pages (src/platform/huge_text.cpp); the test carries a text filler to remap.
        add_executable(mkw_huge_text_tests "${CMAKE_CURRENT_LIST_DIR}/tests/huge_text_tests.cpp")
        target_include_directories(mkw_huge_text_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
        target_compile_features(mkw_huge_text_tests PRIVATE cxx_std_20)
        add_test(NAME mkw_huge_text_tests COMMAND mkw_huge_text_tests)
        set_tests_properties(mkw_huge_text_tests PROPERTIES TIMEOUT 60)
    endif()

    add_executable(mkw_executable_range_tests "${CMAKE_CURRENT_LIST_DIR}/tests/executable_range_tests.cpp")
    target_include_directories(mkw_executable_range_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
    target_compile_features(mkw_executable_range_tests PRIVATE cxx_std_20)
    target_link_libraries(mkw_executable_range_tests PRIVATE Threads::Threads mkw::toml11)
    add_test(NAME mkw_executable_range_tests COMMAND mkw_executable_range_tests)
    set_tests_properties(mkw_executable_range_tests PROPERTIES TIMEOUT 30)
endif()

if(MKW_PLATFORM_MACOS)
    add_executable(mkw_macos_external_audio_tests
        "${CMAKE_CURRENT_LIST_DIR}/tests/macos_external_audio_tests.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/src/external_audio_macos.cpp")
    target_include_directories(mkw_macos_external_audio_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/include")
    target_compile_features(mkw_macos_external_audio_tests PRIVATE cxx_std_17)
    add_test(NAME mkw_macos_external_audio_tests COMMAND mkw_macos_external_audio_tests)
endif()

# The translator emits the complete, content-addressed source graph. Consuming
# this one manifest keeps configure independent of the 28k generated function
# files and of per-function source files.
if(MKW_BUILD_PRODUCTS AND MKW_POYO)
    # Nothing translated: the game's small-data bases (generated/RuntimeConfig.h, the translator's otherwise) come from
    # main.dol's linker (the values the translator reads from projects/brawl/recomp.yml).
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/poyo-config/generated/RuntimeConfig.h" CONTENT
"#pragma once\n#include <cstdint>\nnamespace RuntimeConfig {\ninline constexpr uint32_t SDA1_BASE = 0x805A4420u;\ninline constexpr uint32_t SDA2_BASE = 0x805A9320u;\n}\n")
    set(MKW_BASE_COMMON_SHARDS)
    set(MKW_BASE_REGISTRATION_SOURCES)
    set(MKW_RUNTIME_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}")
    include("${CMAKE_CURRENT_LIST_DIR}/cmake/PublicProducts.cmake")
elseif(MKW_BUILD_PRODUCTS)
    set(MKW_TRANSLATED_SHARD_MANIFEST
        "${CMAKE_CURRENT_LIST_DIR}/../generated/build_shards/shards.cmake"
        CACHE FILEPATH "Translator-owned aggregate shard manifest")
    # The prebuilt export only needs the aurora/third-party closure configured above, so a
    # packaging machine without a translation stops here instead of failing.
    if(MKW_NATIVE_PREBUILT_EXPORT_DIR AND NOT EXISTS "${MKW_TRANSLATED_SHARD_MANIFEST}")
        message(STATUS "No translator shard manifest; configuring the native prebuilt export only")
        return()
    endif()
    if(NOT EXISTS "${MKW_TRANSLATED_SHARD_MANIFEST}")
        message(FATAL_ERROR
            "Missing translator-owned shard manifest: ${MKW_TRANSLATED_SHARD_MANIFEST}. "
            "Run Translator.Cli emit-build-shards first; see translator/README.md.")
    endif()
    include("${MKW_TRANSLATED_SHARD_MANIFEST}")
    message(STATUS
        "Translator graph: ${MKW_SHARED_BASE_FUNCTION_COUNT}/${MKW_BASE_FUNCTION_COUNT} translated functions")

    set(MKW_RUNTIME_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}")
    include("${CMAKE_CURRENT_LIST_DIR}/cmake/PublicProducts.cmake")
else()
    if(MKW_PLATFORM_MACOS)
        # Compile-only audit of native runtime sources. It deliberately avoids
        # translated products until their host dependencies are portable.
        # These sources depend on generated/RuntimeConfig.h, which is emitted for
        # a particular game by the translator and is intentionally unavailable
        # in this platform-only configuration.
        set(MKW_MACOS_NATIVE_AUDIT_SOURCES ${SOURCES})
        list(REMOVE_ITEM MKW_MACOS_NATIVE_AUDIT_SOURCES
            "${CMAKE_CURRENT_LIST_DIR}/src/abi_bridge.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/src/hle/os/os_alarm.cpp")
        add_library(mkw_macos_native_compile OBJECT ${MKW_MACOS_NATIVE_AUDIT_SOURCES})
        target_include_directories(mkw_macos_native_compile PRIVATE
            "${CMAKE_CURRENT_LIST_DIR}/include" "${CMAKE_CURRENT_LIST_DIR}/src"
            "${CMAKE_CURRENT_LIST_DIR}/.." "${CMAKE_CURRENT_LIST_DIR}/../aurora-main/include")
        target_compile_features(mkw_macos_native_compile PRIVATE cxx_std_20)
        target_compile_definitions(mkw_macos_native_compile PRIVATE SDL_MAIN_HANDLED TARGET_PC)
        target_link_libraries(mkw_macos_native_compile PRIVATE
            aurora::gx aurora::pad aurora::si aurora::vi aurora::mtx
            mkw::pugixml mkw::toml11 mkw::cryptopp mkw::mbedtls mkw::disc)
        if(MKW_PLATFORM_MACOS_X86_64)
            target_link_libraries(mkw_macos_native_compile PRIVATE mkw::libco)
            # Exercise the same ISA and FMA implementation as the product.
            target_compile_options(mkw_macos_native_compile PRIVATE ${MKW_BASELINE_ARCH_FLAG})
        endif()
        set_target_properties(mkw_macos_native_compile PROPERTIES UNITY_BUILD OFF)
    endif()
    add_custom_target(mkw_platform_paths_check DEPENDS mkw_platform)
    message(STATUS "Translated product targets disabled (MKW_BUILD_PRODUCTS=OFF)")
endif()
