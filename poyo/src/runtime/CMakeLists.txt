# runtime: the Engine (dispatch, code cache, invalidation, hooks). Explicit source lists.
# With -DPOYO_RUNTIME_NATIVE=OFF, the engine runs in IR-interpreter mode only.
option(POYO_RUNTIME_NATIVE "Link the host's native backend into the runtime when it is available" ON)
set(POYO_RUNTIME_BACKEND "")
if(POYO_RUNTIME_NATIVE)
  if(POYO_HOST_X64 AND TARGET poyo_backend_x64)
    set(POYO_RUNTIME_BACKEND poyo_backend_x64)
  elseif(POYO_HOST_A64 AND TARGET poyo_backend_a64)
    set(POYO_RUNTIME_BACKEND poyo_backend_a64)
  endif()
endif()

find_package(Threads REQUIRED)
poyo_library(poyo_runtime SOURCES
  runtime.cpp
  drive.cpp
  portable.cpp
  precompile.cpp
  gqr.cpp
DEPS Threads::Threads poyo_frontend poyo_backend_common poyo_ir poyo_interp poyo_isa poyo_mem poyo_base ${POYO_RUNTIME_BACKEND})
if(POYO_RUNTIME_BACKEND)
  target_compile_definitions(poyo_runtime PRIVATE POYO_RT_HAVE_BACKEND=1)
  message(STATUS "Poyo runtime: native backend ${POYO_RUNTIME_BACKEND}")
else()
  message(STATUS "Poyo runtime: no native backend for this host yet (IR-interpreter mode only)")
endif()

if(POYO_BUILD_TESTS)
  poyo_test(poyo_runtime_tests SOURCES
    ${POYO_ROOT}/tests/runtime_engine_tests.cpp
    ${POYO_ROOT}/tests/runtime_gqr_tests.cpp
    ${POYO_ROOT}/tests/runtime_test_util.cpp
  DEPS poyo_runtime poyo_interp poyo_mem Threads::Threads)
  poyo_test(poyo_runtime_mt_tests SOURCES
    ${POYO_ROOT}/tests/runtime_mt_tests.cpp
    ${POYO_ROOT}/tests/runtime_test_util.cpp
  DEPS poyo_runtime poyo_interp poyo_mem Threads::Threads)
  # Precompile on main.dol (the loader target is defined after this directory; target names resolve at generate time).
  poyo_test(poyo_runtime_cache_dol_tests SOURCES
    ${POYO_ROOT}/tests/runtime_cache_dol_tests.cpp
    ${POYO_ROOT}/tests/runtime_test_util.cpp
  DEPS poyo_runtime poyo_loader poyo_interp poyo_mem Threads::Threads)
  target_compile_definitions(poyo_runtime_cache_dol_tests PRIVATE POYO_DISC_DIR="${POYO_ROOT}/../Disc")
  # Embedding features: hook results and boundaries, the MMIO store handler and the write-gather pipe, reclamation
  # under suspended fibers.
  poyo_test(poyo_runtime_hook_tests SOURCES
    ${POYO_ROOT}/tests/runtime_hook_tests.cpp
    ${POYO_ROOT}/tests/runtime_mmio_tests.cpp
    ${POYO_ROOT}/tests/runtime_pipe_tests.cpp
    ${POYO_ROOT}/tests/runtime_test_util.cpp
  DEPS poyo_runtime poyo_interp poyo_mem Threads::Threads)
  poyo_test(poyo_runtime_reclaim_tests SOURCES
    ${POYO_ROOT}/tests/runtime_reclaim_tests.cpp
    ${POYO_ROOT}/tests/runtime_test_util.cpp
  DEPS poyo_runtime poyo_interp poyo_mem Threads::Threads)
endif()
