# frontend: region discovery and PPC -> IR lowering (explicit source lists, no globbing).
poyo_library(poyo_frontend SOURCES
  frontend.cpp
  lower.cpp
DEPS poyo_ir poyo_isa poyo_interp poyo_mem poyo_base)

if(POYO_BUILD_TESTS)
  set(POYO_FE_TEST_SUPPORT ${POYO_ROOT}/tests/frontend_test_util.cpp)
  poyo_test(poyo_frontend_diff_tests SOURCES
    ${POYO_ROOT}/tests/frontend_diff_tests.cpp
    ${POYO_FE_TEST_SUPPORT}
    ${POYO_ROOT}/tests/case_gen.cpp
  DEPS poyo_frontend)
endif()
if(POYO_BUILD_TESTS)
  poyo_test(poyo_frontend_cfg_tests SOURCES
    ${POYO_ROOT}/tests/frontend_cfg_tests.cpp
    ${POYO_FE_TEST_SUPPORT}
  DEPS poyo_frontend)
endif()
if(POYO_BUILD_TESTS)
  poyo_test(poyo_frontend_shape_tests SOURCES
    ${POYO_ROOT}/tests/frontend_shape_tests.cpp
    ${POYO_FE_TEST_SUPPORT}
  DEPS poyo_frontend)
endif()
if(POYO_BUILD_TESTS)
  poyo_test(poyo_frontend_dol_tests SOURCES
    ${POYO_ROOT}/tests/frontend_dol_tests.cpp
    ${POYO_FE_TEST_SUPPORT}
  DEPS poyo_frontend poyo_loader)
  target_compile_definitions(poyo_frontend_dol_tests PRIVATE POYO_DISC_DIR="${POYO_ROOT}/../Disc")
endif()
