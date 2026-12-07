cmake_minimum_required(VERSION 3.25)
# Run from any directory: cmake -DDISC=/path/to/brawl.iso -P /path/to/build.cmake builds from a disc image and plays
# it (the image stays where it is); without -DDISC it builds from the extracted disc in Disc/DATA, or -DGAME=<folder>.
find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
set(args --cmake "${CMAKE_COMMAND}")
# build.py's own options: -DJOBS=2 -> --jobs=2. -DBRAWL_ONLINE=lock links Brawl Online's online core at brawl_online.lock
# (off: the standalone game, the default; or a brawlonline.net checkout), -DRELEASE_VERSION=v0.7.0 names the release.
foreach(var BUILD_DIR GAME DISC EXTRACT JOBS CODE_VARIANTS BRAWL_ONLINE BRAWL_ONLINE_DIR RELEASE_VERSION)
    if(DEFINED ${var})
        string(TOLOWER "${var}" option)
        string(REPLACE "_" "-" option "${option}")
        list(APPEND args "--${option}=${${var}}")
    endif()
endforeach()
foreach(var CMAKE_BUILD_TYPE MKW_HOST_ISA MKW_FLAT_MEMORY MKW_LEAN_MEMORY MKW_POYO POYO_DIR)  # the native configure's, like -DNATIVE_ARGS="-DA=1;-DB=2"
    if(DEFINED ${var})
        list(APPEND NATIVE_ARGS "-D${var}=${${var}}")
    endif()
endforeach()
foreach(arg IN LISTS NATIVE_ARGS)
    list(APPEND args "--native-arg=${arg}")
endforeach()
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/tools/build.py" ${args}
    RESULT_VARIABLE result)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "Build failed (${result}); see the step output above.")
endif()
