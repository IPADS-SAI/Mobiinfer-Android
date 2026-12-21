# imagegen — thin text-to-image wrapper over upstream stable-diffusion.cpp
# plus patches/sdcpp (MOSS-Image on Qualcomm Hexagon / HTP).
#
# This is a STANDALONE CMake project, deliberately separate from the top-level
# llama.cpp-omni build tree. stable-diffusion.cpp uses its own (patched) ggml
# with the ggml-hexagon backend, whose CMake targets (ggml, ggml-base, ggml-cpu,
# ggml-hexagon, ...) collide with llama.cpp-omni's. Building here with its own
# source/binary dir keeps the two ggml copies isolated; the resulting
# libimagegen.so is loaded next to the llama one at runtime.
#
# Typical invocation (driven from Android gradle, see build.gradle.kts):
#   cmake -S tools/imagegen -B <build> \
#         -DCMAKE_TOOLCHAIN_FILE=<ndk>/android.toolchain.cmake \
#         -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 \
#         [-DSDCPP_SOURCE_DIR=<verified prepared src dir>] \
#         -DHEXAGON_SDK_ROOT=... -DHEXAGON_TOOLS_ROOT=...
#
cmake_minimum_required(VERSION 3.16)
project(imagegen CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(ANDROID AND (ANDROID_ABI STREQUAL "arm64-v8a" OR ANDROID_ABI STREQUAL "x86_64"))
    # Android 15+/16+ 16 KB ELF page-size alignment for libimagegen.so & libstable-diffusion.so.
    add_link_options(-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384)
endif()

set(IMAGEGEN_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
get_filename_component(IMAGEGEN_REPO_ROOT "${IMAGEGEN_REPO_ROOT}" ABSOLUTE)
set(IMAGEGEN_SOURCE_CACHE_DIR "${CMAKE_BINARY_DIR}/imagegen-source"
    CACHE PATH "Output cache directory for prepare-sdcpp")

set(SDCPP_SOURCE_KEY "external")
set(SDCPP_SOURCE_TREE "external")
set(SDCPP_COMMIT "external")
set(SDCPP_GGML_COMMIT "external")

if(NOT SDCPP_SOURCE_DIR)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/prepare-sdcpp"
                "--repo-root" "${IMAGEGEN_REPO_ROOT}"
                "--out-dir" "${IMAGEGEN_SOURCE_CACHE_DIR}"
                "--format" "env"
        RESULT_VARIABLE _sdcpp_prep_rc
        OUTPUT_VARIABLE _sdcpp_prep_out
        ERROR_VARIABLE  _sdcpp_prep_err
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT _sdcpp_prep_rc EQUAL 0)
        message(FATAL_ERROR
            "prepare-sdcpp failed (exit ${_sdcpp_prep_rc}):\n${_sdcpp_prep_err}")
    endif()
    string(REPLACE "\n" ";" _sdcpp_prep_lines "${_sdcpp_prep_out}")
    foreach(_line IN LISTS _sdcpp_prep_lines)
        if(_line MATCHES "^SDCPP_SOURCE_DIR=(.*)$")
            set(SDCPP_SOURCE_DIR "${CMAKE_MATCH_1}")
        elseif(_line MATCHES "^SDCPP_SOURCE_KEY=(.*)$")
            set(SDCPP_SOURCE_KEY "${CMAKE_MATCH_1}")
        elseif(_line MATCHES "^SDCPP_SOURCE_TREE=(.*)$")
            set(SDCPP_SOURCE_TREE "${CMAKE_MATCH_1}")
        elseif(_line MATCHES "^SDCPP_COMMIT=(.*)$")
            set(SDCPP_COMMIT "${CMAKE_MATCH_1}")
        elseif(_line MATCHES "^SDCPP_GGML_COMMIT=(.*)$")
            set(SDCPP_GGML_COMMIT "${CMAKE_MATCH_1}")
        endif()
    endforeach()
else()
    get_filename_component(SDCPP_SOURCE_DIR "${SDCPP_SOURCE_DIR}" ABSOLUTE)
    # If caller passed a prepared <source-key>/src directory, read sibling READY provenance.
    get_filename_component(_sdcpp_parent "${SDCPP_SOURCE_DIR}" DIRECTORY)
    if(EXISTS "${_sdcpp_parent}/READY")
        file(READ "${_sdcpp_parent}/READY" _ready_json)
        if(_ready_json MATCHES "\"source_key\"[ \t\r\n]*:[ \t\r\n]*\"([^\"]+)\"")
            set(SDCPP_SOURCE_KEY "${CMAKE_MATCH_1}")
        endif()
        if(_ready_json MATCHES "\"source_tree\"[ \t\r\n]*:[ \t\r\n]*\"([^\"]+)\"")
            set(SDCPP_SOURCE_TREE "${CMAKE_MATCH_1}")
        endif()
        if(_ready_json MATCHES "\"sd_commit\"[ \t\r\n]*:[ \t\r\n]*\"([^\"]+)\"")
            set(SDCPP_COMMIT "${CMAKE_MATCH_1}")
        endif()
        if(_ready_json MATCHES "\"ggml_commit\"[ \t\r\n]*:[ \t\r\n]*\"([^\"]+)\"")
            set(SDCPP_GGML_COMMIT "${CMAKE_MATCH_1}")
        endif()
    endif()
endif()

if(NOT EXISTS "${SDCPP_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "Prepared stable-diffusion.cpp tree not found at ${SDCPP_SOURCE_DIR}. "
        "Initialize third_party/stable-diffusion.cpp (and its ggml submodule) "
        "or pass -DSDCPP_SOURCE_DIR=<verified-path>.")
endif()
if(NOT EXISTS "${SDCPP_SOURCE_DIR}/ggml/CMakeLists.txt")
    message(FATAL_ERROR
        "Image ggml source tree not found at ${SDCPP_SOURCE_DIR}/ggml.")
endif()
message(STATUS "imagegen: using stable-diffusion.cpp source at ${SDCPP_SOURCE_DIR} "
               "(key=${SDCPP_SOURCE_KEY} tree=${SDCPP_SOURCE_TREE} "
               "sd=${SDCPP_COMMIT} ggml=${SDCPP_GGML_COMMIT})")

# Build stable-diffusion.cpp (and its own ggml + ggml-hexagon) as a shared
# library so the wrapper can link against it while both ggml copies stay in
# separate .so files.
set(SD_BUILD_SHARED_LIBS      ON  CACHE BOOL "" FORCE)
set(SD_BUILD_SHARED_GGML_LIB  OFF CACHE BOOL "" FORCE)
set(SD_BUILD_EXAMPLES         OFF CACHE BOOL "" FORCE)
set(SD_BUILD_SERVER           OFF CACHE BOOL "" FORCE)
set(SD_WEBP                   OFF CACHE BOOL "" FORCE)
set(SD_WEBM                   OFF CACHE BOOL "" FORCE)
set(SD_GGML_SOURCE_DIR "${SDCPP_SOURCE_DIR}/ggml" CACHE PATH "" FORCE)

# Hexagon backend (HTP/NPU). Requires HEXAGON_SDK_ROOT/HEXAGON_TOOLS_ROOT in
# the environment; the skels (v73/v75/v79/v81/v85) are built by ExternalProject.
if(ANDROID)
    set(GGML_HEXAGON ON CACHE BOOL "" FORCE)
    set(GGML_HEXAGON_HTP_BUILD_TYPE Release CACHE STRING "" FORCE)
    set(GGML_HEXAGON_HTP_DEBUG OFF CACHE BOOL "" FORCE)
endif()

# Prevent stable-diffusion.cpp's CMakeLists.txt from running `git rev-parse`
# and walking up into the enclosing Mobiinfer-Android repository.
set(_prev_git_ceiling "$ENV{GIT_CEILING_DIRECTORIES}")
get_filename_component(_sdcpp_parent_dir "${SDCPP_SOURCE_DIR}" DIRECTORY)
set(ENV{GIT_CEILING_DIRECTORIES} "${SDCPP_SOURCE_DIR}:${_sdcpp_parent_dir}")
add_subdirectory("${SDCPP_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/sdcpp" EXCLUDE_FROM_ALL)
set(ENV{GIT_CEILING_DIRECTORIES} "${_prev_git_ceiling}")

set(IMAGEGEN_SOURCES imagegen.cpp imagegen.h)

# When building for the Android app, also compile the JNI bridge into the same
# .so so Kotlin only has to load "imagegen".
set(IMAGEGEN_JNI_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../Android-App/MobiInfer-Android/app/src/main/cpp")
if(ANDROID AND EXISTS "${IMAGEGEN_JNI_DIR}/image_jni.cpp")
    list(APPEND IMAGEGEN_SOURCES "${IMAGEGEN_JNI_DIR}/image_jni.cpp")
    message(STATUS "imagegen: including JNI bridge from ${IMAGEGEN_JNI_DIR}")
endif()

add_library(imagegen SHARED ${IMAGEGEN_SOURCES})
target_include_directories(imagegen PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${SDCPP_SOURCE_DIR}/include"
    # src/ holds the internal headers (core/util.h): the progress callback is
    # shared by weight loading and denoising, and only the internal flag can
    # tell them apart.
    "${SDCPP_SOURCE_DIR}/src"
    "${SDCPP_SOURCE_DIR}/thirdparty")
target_compile_definitions(imagegen PRIVATE
    IMAGEGEN_SDCPP_SOURCE_KEY="${SDCPP_SOURCE_KEY}"
    IMAGEGEN_SDCPP_SOURCE_TREE="${SDCPP_SOURCE_TREE}"
    IMAGEGEN_SDCPP_COMMIT="${SDCPP_COMMIT}"
    IMAGEGEN_SDCPP_GGML_COMMIT="${SDCPP_GGML_COMMIT}")
target_link_libraries(imagegen PRIVATE stable-diffusion)

if(ANDROID)
    target_link_libraries(imagegen PRIVATE log)
endif()

set_target_properties(imagegen PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
