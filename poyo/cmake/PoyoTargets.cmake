# Shared target defaults and the two helpers every module uses:
#   poyo_library(<name> SOURCES <files...> [DEPS <targets...>])
#   poyo_test(<name> SOURCES <files...> [DEPS <targets...>])   (registered with ctest; cross builds run it through
#                                                                CMAKE_CROSSCOMPILING_EMULATOR: qemu / wine)

set(POYO_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

function(poyo_defaults target)
  target_compile_features(${target} PUBLIC cxx_std_20)
  target_include_directories(${target} PUBLIC ${POYO_ROOT}/include ${POYO_ROOT}/src)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wno-unused-parameter -fno-exceptions -fno-rtti
                                           -fno-strict-aliasing)
  if(POYO_WERROR)
    target_compile_options(${target} PRIVATE -Werror)
  endif()
  if(POYO_SANITIZE)
    target_compile_options(${target} PUBLIC -fsanitize=${POYO_SANITIZE} -fno-omit-frame-pointer
                                            -fno-sanitize-recover=all)
    target_link_options(${target} PUBLIC -fsanitize=${POYO_SANITIZE})
  endif()
  # Bit-exact floating point: no contraction of a*b+c into an FMA, no fast-math reassociation, IEEE semantics.
  target_compile_options(${target} PRIVATE -ffp-contract=off -fno-fast-math)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    # One binary per architecture: baseline x86-64 (SSE2). Newer instructions only behind run-time CPUID checks.
    target_compile_options(${target} PRIVATE -march=x86-64 -mtune=generic)
  endif()
endfunction()

function(poyo_library name)
  cmake_parse_arguments(ARG "" "" "SOURCES;DEPS" ${ARGN})
  add_library(${name} STATIC ${ARG_SOURCES})
  poyo_defaults(${name})
  if(ARG_DEPS)
    target_link_libraries(${name} PUBLIC ${ARG_DEPS})
  endif()
endfunction()

function(poyo_test name)
  cmake_parse_arguments(ARG "" "" "SOURCES;DEPS" ${ARGN})
  add_executable(${name} ${ARG_SOURCES} ${POYO_ROOT}/tests/harness.cpp)
  poyo_defaults(${name})
  target_link_libraries(${name} PRIVATE ${ARG_DEPS})
  if(WIN32)
    target_link_options(${name} PRIVATE -static)
  endif()
  add_test(NAME ${name} COMMAND ${name})
endfunction()
