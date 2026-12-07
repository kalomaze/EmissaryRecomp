# gc_host: a GameCube disc booted on Poyo with the hardware emulated at the register level (README.md).
add_executable(gc_host main.cpp machine.cpp video.cpp io.cpp audio.cpp gx_fifo.cpp)
poyo_defaults(gc_host)
find_package(Threads REQUIRED)
target_link_libraries(gc_host PRIVATE poyo_runtime poyo_mem poyo_base Threads::Threads)

if(POYO_BUILD_TESTS)
  poyo_test(gc_host_gx_fifo_tests SOURCES gx_fifo_tests.cpp gx_fifo.cpp)
  target_include_directories(gc_host_gx_fifo_tests PRIVATE ${POYO_ROOT}/tests ${CMAKE_CURRENT_SOURCE_DIR})
endif()
