# Reference interpreter (owned by the decoder / integer semantics work).
poyo_library(poyo_interp SOURCES
  interp.cpp
  interp_mem.cpp
  interp_fp.cpp
DEPS poyo_isa poyo_mem)

if(POYO_BUILD_TESTS)
  poyo_test(poyo_interp_tests SOURCES
    ${POYO_ROOT}/tests/interp_tests.cpp
    ${POYO_ROOT}/tests/interp_mem_tests.cpp
    ${POYO_ROOT}/tests/interp_fp_tests.cpp
  DEPS poyo_interp poyo_mem poyo_isa)
endif()
