# AArch64 macOS, compile and link only (zig ships the Darwin headers): proves the MAP_JIT / pthread_jit_write_protect_np
# paths build. There is no way to run these binaries here.
set(CMAKE_SYSTEM_NAME Darwin)
set(CMAKE_SYSTEM_PROCESSOR arm64)
set(CMAKE_C_COMPILER ${CMAKE_CURRENT_LIST_DIR}/bin/zig-a64-macos-cc)
set(CMAKE_CXX_COMPILER ${CMAKE_CURRENT_LIST_DIR}/bin/zig-a64-macos-c++)
set(CMAKE_ASM_COMPILER ${CMAKE_CURRENT_LIST_DIR}/bin/zig-a64-macos-cc)
set(CMAKE_AR ${CMAKE_CURRENT_LIST_DIR}/bin/zig-ar CACHE FILEPATH "")
set(CMAKE_RANLIB ${CMAKE_CURRENT_LIST_DIR}/bin/zig-ranlib CACHE FILEPATH "")
set(CMAKE_OSX_ARCHITECTURES "" CACHE STRING "")
set(CMAKE_OSX_SYSROOT "" CACHE STRING "")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)  # zig's linker crashes on --dependency-file
