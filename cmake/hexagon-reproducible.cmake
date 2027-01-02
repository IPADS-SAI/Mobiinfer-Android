# Shared by the chat skel project and ImageGen's separate DSP ExternalProject.
include("${CMAKE_CURRENT_LIST_DIR}/reproducible-paths.cmake")
mobiinfer_reproducible_paths(
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." "${CMAKE_BINARY_DIR}"
    "${HEXAGON_SDK_ROOT}" "${HEXAGON_TOOLS_ROOT}")
add_link_options(-Wl,--build-id=sha1)

if (NOT Python3_EXECUTABLE)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
endif()

# Clang serializes the input path as source_filename, which contributes to
# the ThinLTO module hash. Prefix maps leave that field alone. Make the input
# relative to the build directory before ccache or any other launcher sees it.
set(_hexagon_relative_source "${CMAKE_CURRENT_LIST_DIR}/hexagon-relative-source.py")
foreach(lang IN ITEMS C CXX)
    list(PREPEND CMAKE_${lang}_COMPILER_LAUNCHER
        "${Python3_EXECUTABLE}" "${_hexagon_relative_source}")
endforeach()
