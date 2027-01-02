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
include(CTest)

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

# Re-run preparation on incremental builds when the pinned inputs change.
set(_patch_dir "${IMAGEGEN_REPO_ROOT}/patches/sdcpp")
set(_prepare "${CMAKE_CURRENT_SOURCE_DIR}/prepare-sdcpp")
file(GLOB_RECURSE _patch_inputs CONFIGURE_DEPENDS "${_patch_dir}/*")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_prepare}" "${_patch_dir}/source.lock" ${_patch_inputs})

find_package(Python3 REQUIRED COMPONENTS Interpreter)
if(SDCPP_SOURCE_DIR)
    get_filename_component(_requested_src "${SDCPP_SOURCE_DIR}" REALPATH)
    get_filename_component(_export_dir "${_requested_src}" DIRECTORY)
    if(NOT _requested_src STREQUAL "${_export_dir}/src")
        message(FATAL_ERROR "SDCPP_SOURCE_DIR must point to a prepared export's src directory")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_export_dir}/READY")
    set(_prepare_args --verify-export "${_export_dir}")
else()
    set(_prepare_args --out-dir "${IMAGEGEN_SOURCE_CACHE_DIR}")
endif()

execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${_prepare}" --repo-root "${IMAGEGEN_REPO_ROOT}"
            ${_prepare_args} --format env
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
    if(_line MATCHES "^(SDCPP_SOURCE_DIR|SDCPP_SOURCE_KEY|SDCPP_SOURCE_TREE|SDCPP_COMMIT|SDCPP_GGML_COMMIT)=(.*)$")
        set("${CMAKE_MATCH_1}" "${CMAKE_MATCH_2}")
    endif()
endforeach()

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
    include("${IMAGEGEN_REPO_ROOT}/cmake/reproducible-paths.cmake")
    mobiinfer_android_reproducible_build("${IMAGEGEN_REPO_ROOT}" "${SDCPP_SOURCE_DIR}")
    # The DSP skels use a separate toolchain and do not inherit these options.
    set(MOBIINFER_IMAGEGEN_HTP_PROJECT_INCLUDE "${IMAGEGEN_REPO_ROOT}/cmake/hexagon-reproducible.cmake")
    set(GGML_HEXAGON ON CACHE BOOL "" FORCE)
    set(GGML_HEXAGON_HTP_BUILD_TYPE Release CACHE STRING "" FORCE)
    set(GGML_HEXAGON_HTP_DEBUG OFF CACHE BOOL "" FORCE)
    if(ANDROID_ABI STREQUAL "arm64-v8a")
        # Avoid bare armv8-a fallback for CPU text-encoder / VAE ops on Android arm64.
        # armv8.2-a+dotprod+fp16 is supported on all Snapdragon HTP devices (v73+/SD855+)
        # without requiring i8mm, while keeping standalone builds fully offline-reproducible.
        # Runtime execution is guarded by imagegen_check_cpu_support() (getauxval AT_HWCAP)
        # in imagegen_init_v2() and ImageEngine. Callers targeting legacy ARMv8.0 CPUs may
        # explicitly opt out via -DGGML_CPU_ARM_ARCH="" or -DGGML_CPU_ARM_ARCH=armv8-a.
        set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
        set(GGML_LLAMAFILE ON CACHE BOOL "" FORCE)
        if(NOT DEFINED GGML_CPU_ARM_ARCH)
            set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16" CACHE STRING "" FORCE)
        endif()
    endif()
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
    IMAGEGEN_CPU_ARM_ARCH="${GGML_CPU_ARM_ARCH}"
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

if(ANDROID)
    add_executable(test-imagegen-conv EXCLUDE_FROM_ALL test_imagegen_conv.cpp)
    target_link_libraries(test-imagegen-conv PRIVATE ggml ggml-hexagon log)
endif()

if(NOT ANDROID AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_wan_vae_conv2d.cpp" AND TARGET ggml)
    add_executable(test-wan-vae-conv2d EXCLUDE_FROM_ALL test_wan_vae_conv2d.cpp)
    target_compile_definitions(test-wan-vae-conv2d PRIVATE GGML_MAX_NAME=160)
    target_include_directories(test-wan-vae-conv2d PRIVATE
        "${SDCPP_SOURCE_DIR}/include"
        "${SDCPP_SOURCE_DIR}/src"
        "${SDCPP_SOURCE_DIR}/src/core"
        "${SDCPP_SOURCE_DIR}/thirdparty")
    target_link_libraries(test-wan-vae-conv2d PRIVATE stable-diffusion ggml)
endif()

if(NOT ANDROID AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_image_policy.cpp")
    add_executable(test-image-policy EXCLUDE_FROM_ALL test_image_policy.cpp)
    target_include_directories(test-image-policy PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_features(test-image-policy PRIVATE cxx_std_17)
    target_compile_definitions(test-image-policy PRIVATE IMAGEGEN_TEST_PUBLIC_ABI=1)
    target_link_libraries(test-image-policy PRIVATE imagegen)
endif()

if(NOT ANDROID AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_dsp_error_propagation.cpp" AND TARGET ggml)
    add_executable(test-dsp-error-propagation EXCLUDE_FROM_ALL test_dsp_error_propagation.cpp)
    target_compile_definitions(test-dsp-error-propagation PRIVATE GGML_MAX_NAME=160)
    target_include_directories(test-dsp-error-propagation PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${SDCPP_SOURCE_DIR}/include"
        "${SDCPP_SOURCE_DIR}/src"
        "${SDCPP_SOURCE_DIR}/thirdparty"
        "${SDCPP_SOURCE_DIR}/ggml/include"
        "${SDCPP_SOURCE_DIR}/ggml/src"
        "${SDCPP_SOURCE_DIR}/ggml/src/ggml-hexagon")
    target_link_libraries(test-dsp-error-propagation PRIVATE stable-diffusion ggml)
endif()

if(NOT ANDROID AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_krea2_fusion.cpp" AND TARGET ggml)
    add_executable(test-krea2-fusion EXCLUDE_FROM_ALL test_krea2_fusion.cpp)
    target_compile_definitions(test-krea2-fusion PRIVATE GGML_MAX_NAME=160)
    target_include_directories(test-krea2-fusion PRIVATE
        "${SDCPP_SOURCE_DIR}/include"
        "${SDCPP_SOURCE_DIR}/src"
        "${SDCPP_SOURCE_DIR}/src/core"
        "${SDCPP_SOURCE_DIR}/ggml/src"
        "${SDCPP_SOURCE_DIR}/ggml/src/ggml-hexagon"
        "${SDCPP_SOURCE_DIR}/ggml/src/ggml-hexagon/htp"
        "${SDCPP_SOURCE_DIR}/thirdparty")
    target_link_libraries(test-krea2-fusion PRIVATE stable-diffusion ggml)
    add_test(NAME test-krea2-fusion COMMAND test-krea2-fusion)
endif()

if(NOT ANDROID AND TARGET ggml)
    add_executable(test-dit-galloc EXCLUDE_FROM_ALL test_dit_galloc.cpp)
    target_compile_features(test-dit-galloc PRIVATE cxx_std_17)
    target_compile_definitions(test-dit-galloc PRIVATE GGML_MAX_NAME=160)
    target_include_directories(test-dit-galloc PRIVATE "${SDCPP_SOURCE_DIR}/ggml/src")
    target_link_libraries(test-dit-galloc PRIVATE ggml)
    add_test(NAME test-dit-galloc COMMAND test-dit-galloc)
endif()

if(NOT ANDROID AND TARGET ggml)
    add_executable(test-h3-dit-qk-chain EXCLUDE_FROM_ALL test_h3_dit_qk_chain_match.cpp)
    target_compile_definitions(test-h3-dit-qk-chain PRIVATE GGML_MAX_NAME=160)
    target_include_directories(test-h3-dit-qk-chain PRIVATE
        "${SDCPP_SOURCE_DIR}/include"
        "${SDCPP_SOURCE_DIR}/src"
        "${SDCPP_SOURCE_DIR}/src/core"
        "${SDCPP_SOURCE_DIR}/thirdparty"
        "${SDCPP_SOURCE_DIR}/ggml/src"
        "${SDCPP_SOURCE_DIR}/ggml/src/ggml-hexagon")
    target_link_libraries(test-h3-dit-qk-chain PRIVATE stable-diffusion ggml)
    add_test(NAME test-h3-dit-qk-chain COMMAND test-h3-dit-qk-chain)

    if(BUILD_TESTING AND EXISTS "$ENV{HEXAGON_TOOLS_ROOT}/Tools/bin/hexagon-sim")
        add_test(NAME test-h3-dit-qk-rope-sim
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/run-h3-dit-qk-rope-sim-test.sh"
                --sdcpp-dir "${SDCPP_SOURCE_DIR}" v79)
        add_test(NAME test-h3-dit-lora-mm-add-sim
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/run-h3-d10-lora-mm-add-sim-test.sh"
                --sdcpp-dir "${SDCPP_SOURCE_DIR}" v79)
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_minimax_h3_regression.cpp" AND TARGET ggml)
    add_executable(test-minimax-h3-regression EXCLUDE_FROM_ALL test_minimax_h3_regression.cpp)
    target_compile_definitions(test-minimax-h3-regression PRIVATE GGML_MAX_NAME=160)
    target_compile_features(test-minimax-h3-regression PRIVATE cxx_std_17)
    target_link_libraries(test-minimax-h3-regression PRIVATE ggml)
    if(ANDROID)
        target_link_libraries(test-minimax-h3-regression PRIVATE log)
    else()
        add_test(NAME test-minimax-h3-regression COMMAND test-minimax-h3-regression)
    endif()
endif()
