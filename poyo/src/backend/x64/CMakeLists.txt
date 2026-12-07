# x86-64 backend (Poyo's native TextWriter + CodeWriter in x64_emitter.{h,cpp}; zero third-party dependencies).
if(NOT POYO_HOST_X64)
  return()
endif()

poyo_library(poyo_backend_x64 SOURCES
  x64_emitter.cpp
  x64_asm.cpp
  x64_emit.cpp
  x64_emit_fp.cpp
  x64_emit_psq.cpp
  x64_backend.cpp
DEPS poyo_backend_common poyo_ir poyo_mem poyo_isa poyo_base)

if(POYO_BUILD_TESTS)
  poyo_test(poyo_backend_x64_encoder_tests SOURCES
    ${POYO_ROOT}/tests/backend_x64_encoder_tests.cpp
  DEPS poyo_backend_x64)
  set(POYO_EXEC_TEST_SUPPORT
    ${POYO_ROOT}/tests/backend_exec_support.cpp
    ${POYO_ROOT}/tests/ir_test_support.cpp)
  foreach(shard IN ITEMS ops fp flow fuzz)
    poyo_test(poyo_backend_x64_${shard}_tests SOURCES
      ${POYO_ROOT}/tests/backend_exec_${shard}_tests.cpp
      ${POYO_EXEC_TEST_SUPPORT}
    DEPS poyo_backend_x64)
  endforeach()
endif()

# End to end through the frontend (families, small regions, and Brawl's main.dol functions, natively vs the reference
# interpreter). POSIX only (it makes the guard page readable with mprotect).
if(POYO_BUILD_TESTS AND TARGET poyo_frontend AND NOT WIN32)
  poyo_test(poyo_backend_x64_dol_tests SOURCES
    ${POYO_ROOT}/tests/backend_a64_e2e_tests.cpp
    ${POYO_ROOT}/tests/frontend_test_util.cpp
    ${POYO_ROOT}/tests/case_gen.cpp
  DEPS poyo_backend_x64 poyo_frontend poyo_interp poyo_mem poyo_isa poyo_loader)
  target_compile_definitions(poyo_backend_x64_dol_tests PRIVATE POYO_E2E_X64 POYO_DISC_DIR="${POYO_ROOT}/../Disc")
endif()
