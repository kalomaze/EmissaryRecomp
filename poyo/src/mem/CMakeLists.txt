# Guest memory, executable memory, and dirty tracking. Explicit source lists, no globbing.
if(WIN32)
  set(POYO_MEM_PLATFORM_SOURCES vm_win.cpp)
else()
  set(POYO_MEM_PLATFORM_SOURCES vm_posix.cpp)
endif()
poyo_library(poyo_mem SOURCES
  test_window.cpp
  guest_memory.cpp
  exec_memory.cpp
  ${POYO_MEM_PLATFORM_SOURCES}
DEPS poyo_base)

if(POYO_BUILD_TESTS)
  find_package(Threads REQUIRED)
  poyo_test(poyo_mem_guest_tests SOURCES ${POYO_ROOT}/tests/mem_guest_tests.cpp DEPS poyo_mem)
  poyo_test(poyo_mem_exec_tests SOURCES ${POYO_ROOT}/tests/mem_exec_tests.cpp DEPS poyo_mem Threads::Threads)
endif()
