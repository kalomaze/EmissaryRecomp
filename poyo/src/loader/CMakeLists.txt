# loader: DOL / REL parsing, symbol maps and function-entry discovery for ahead-of-time compilation
# (explicit source lists, no globbing).
poyo_library(poyo_loader SOURCES
  dol.cpp
  rel.cpp
  entries.cpp
DEPS poyo_mem poyo_isa poyo_base)

if(POYO_BUILD_TESTS)
  poyo_test(poyo_loader_tests SOURCES
    ${POYO_ROOT}/tests/loader_tests.cpp
  DEPS poyo_loader poyo_runtime poyo_mem)
  target_compile_definitions(poyo_loader_tests PRIVATE POYO_DISC_DIR="${POYO_ROOT}/../Disc")
endif()
