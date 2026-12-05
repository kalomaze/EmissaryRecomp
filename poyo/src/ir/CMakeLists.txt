# IR, builder, verifier, IR interpreter, passes, register allocation (owned by the IR work).
poyo_library(poyo_ir SOURCES
  ir.cpp
  helpers.cpp
  analysis.cpp
  builder.cpp
  print.cpp
  verify.cpp
  eval.cpp
  ir_interp.cpp
  passes.cpp
  pipeline.cpp
  regalloc.cpp
  gqr_specialize.cpp
  lanes.cpp
DEPS poyo_isa poyo_mem poyo_interp)

if(POYO_BUILD_TESTS)
  poyo_test(poyo_ir_core_tests SOURCES
    ${POYO_ROOT}/tests/ir_builder_tests.cpp
    ${POYO_ROOT}/tests/ir_verify_tests.cpp
    ${POYO_ROOT}/tests/ir_test_support.cpp
  DEPS poyo_ir)
  poyo_test(poyo_ir_interp_tests SOURCES
    ${POYO_ROOT}/tests/ir_interp_tests.cpp
    ${POYO_ROOT}/tests/ir_test_support.cpp
  DEPS poyo_ir poyo_mem)
  poyo_test(poyo_ir_passes_tests SOURCES
    ${POYO_ROOT}/tests/ir_passes_tests.cpp
    ${POYO_ROOT}/tests/ir_test_support.cpp
  DEPS poyo_ir poyo_mem)
  poyo_test(poyo_ir_regalloc_tests SOURCES
    ${POYO_ROOT}/tests/ir_regalloc_tests.cpp
    ${POYO_ROOT}/tests/ir_test_support.cpp
  DEPS poyo_ir poyo_mem)
  poyo_test(poyo_ir_fuzz_tests SOURCES
    ${POYO_ROOT}/tests/ir_fuzz_tests.cpp
    ${POYO_ROOT}/tests/ir_test_support.cpp
  DEPS poyo_ir poyo_mem)
endif()
