# AArch64 Linux (static musl) with zig as the cross compiler; tests run under user-mode qemu.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER ${CMAKE_CURRENT_LIST_DIR}/bin/zig-a64-linux-cc)
set(CMAKE_CXX_COMPILER ${CMAKE_CURRENT_LIST_DIR}/bin/zig-a64-linux-c++)
set(CMAKE_ASM_COMPILER ${CMAKE_CURRENT_LIST_DIR}/bin/zig-a64-linux-cc)
set(CMAKE_AR ${CMAKE_CURRENT_LIST_DIR}/bin/zig-ar CACHE FILEPATH "")
set(CMAKE_RANLIB ${CMAKE_CURRENT_LIST_DIR}/bin/zig-ranlib CACHE FILEPATH "")
set(POYO_QEMU_AARCH64 "${CMAKE_CURRENT_LIST_DIR}/../../build/toolchains/qemu/usr/bin/qemu-aarch64-static"
    CACHE FILEPATH "user-mode qemu for running AArch64 tests")
# -cpu max: every optional AArch64 feature (LSE, FHM, AFP...); 16 KiB pages are exercised by the page-size tests.
set(CMAKE_CROSSCOMPILING_EMULATOR ${POYO_QEMU_AARCH64};-cpu;max)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)  # zig's linker crashes on --dependency-file
