# Native backends. Both are always compiled (the AArch64 encoder is portable C++ and its byte-level tests run on any
# host); only the host's backend can execute what it emits.
add_subdirectory(common)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/x64/CMakeLists.txt)
  add_subdirectory(x64)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/a64/CMakeLists.txt)
  add_subdirectory(a64)
endif()
