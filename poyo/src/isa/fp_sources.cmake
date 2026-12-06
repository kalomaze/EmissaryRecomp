# Owned by the floating-point semantics work. Paths relative to src/isa.
list(APPEND POYO_ISA_FP_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/fp.cpp          # scalar ops, fctiw, compares (Jit64 Jit_FloatingPoint.cpp)
  ${CMAKE_CURRENT_LIST_DIR}/fp_paired.cpp   # paired single (Jit_FloatingPoint.cpp OPCD 4, Jit_Paired.cpp)
  ${CMAKE_CURRENT_LIST_DIR}/fp_quant.cpp    # psq_l / psq_st (Jit_LoadStorePaired.cpp, Jit64AsmCommon.cpp)
  ${CMAKE_CURRENT_LIST_DIR}/fp_interp.cpp   # Rc=1 forms (Dolphin's Interpreter)
  ${CMAKE_CURRENT_LIST_DIR}/fp_tables.cpp   # fres / frsqrte tables, conversions (Dolphin FloatUtils, FPUtils)
  ${CMAKE_CURRENT_LIST_DIR}/fp_sse.cpp      # x86 SSE semantics on both hosts: NaN pick, SoftFma, AArch64 FTZ
  ${CMAKE_CURRENT_LIST_DIR}/fpenv.cpp       # host FP environment from FPSCR
)

function(poyo_isa_fp_tests)
  poyo_test(poyo_isa_fp_tests
    SOURCES ${POYO_ROOT}/tests/isa_fp_tests.cpp ${POYO_ROOT}/tests/isa_fp_soft_tests.cpp
            ${POYO_ROOT}/tests/isa_fp_digest_tests.cpp
    DEPS poyo_isa)
endfunction()
