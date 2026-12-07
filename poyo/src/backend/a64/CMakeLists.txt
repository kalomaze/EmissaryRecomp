# AArch64 backend: its own encoder (portable C++, byte tests on every host) and the code generator. The library
# builds on every host; only an AArch64 host can execute what it emits (execution tests: POYO_HOST_A64).
poyo_library(poyo_backend_a64 SOURCES
  a64_emitter.cpp
  a64_compile.cpp
  a64_stubs.cpp
  a64_psq_stubs.cpp
  a64_backend.cpp
DEPS poyo_backend_common poyo_ir poyo_interp poyo_mem poyo_isa)

if(POYO_BUILD_TESTS)
  poyo_test(poyo_backend_a64_encoder_tests SOURCES
    ${POYO_ROOT}/tests/backend_a64_encoder_tests.cpp
  DEPS poyo_backend_a64)
  if(POYO_HOST_A64)
    set(POYO_EXEC_TEST_SUPPORT
      ${POYO_ROOT}/tests/backend_exec_support.cpp
      ${POYO_ROOT}/tests/ir_test_support.cpp)
    foreach(shard IN ITEMS ops fp flow fuzz)
      poyo_test(poyo_backend_a64_${shard}_tests SOURCES
        ${POYO_ROOT}/tests/backend_exec_${shard}_tests.cpp
        ${POYO_EXEC_TEST_SUPPORT}
      DEPS poyo_backend_a64 poyo_ir poyo_interp poyo_mem poyo_isa)
    endforeach()
  endif()
endif()

# End to end (real PPC programs through the frontend), when the frontend is part of the build.
if(POYO_BUILD_TESTS AND POYO_HOST_A64 AND TARGET poyo_frontend)
  poyo_test(poyo_backend_a64_e2e_tests SOURCES
    ${POYO_ROOT}/tests/backend_a64_e2e_tests.cpp
    ${POYO_ROOT}/tests/frontend_test_util.cpp
    ${POYO_ROOT}/tests/case_gen.cpp
  DEPS poyo_backend_a64 poyo_frontend poyo_interp poyo_mem poyo_isa poyo_loader)
endif()
if(TARGET poyo_backend_a64_e2e_tests)
  target_compile_definitions(poyo_backend_a64_e2e_tests PRIVATE POYO_DISC_DIR="${POYO_ROOT}/../Disc")
endif()
