# Owned by the decoder / integer semantics work. Paths relative to src/isa.
list(APPEND POYO_ISA_INT_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/decode.cpp
)

function(poyo_isa_tests)
  poyo_test(poyo_isa_decode_tests SOURCES ${POYO_ROOT}/tests/isa_decode_tests.cpp DEPS poyo_isa)
endfunction()
