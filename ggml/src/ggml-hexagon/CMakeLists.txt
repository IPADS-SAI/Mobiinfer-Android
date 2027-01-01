file(TO_CMAKE_PATH "${HEXAGON_SDK_ROOT}"   HEXAGON_SDK_ROOT)
file(TO_CMAKE_PATH "${HEXAGON_TOOLS_ROOT}" HEXAGON_TOOLS_ROOT)

if (NOT IS_DIRECTORY "${HEXAGON_SDK_ROOT}")
    message(FATAL_ERROR "Make sure HEXAGON_SDK_ROOT point to the correct Hexagon SDK installation.")
endif()

if (NOT IS_DIRECTORY "${HEXAGON_TOOLS_ROOT}")
    message("Try to read HEXAGON_TOOLS_ROOT from hexagon_sdk.json")
    file(READ "${HEXAGON_SDK_ROOT}/hexagon_sdk.json" HEXAGON_SDK_CONFIG_PATH)
    string(JSON HEXAGON_TOOLS_PATH GET ${HEXAGON_SDK_CONFIG_PATH} "root" "tools" "info" 0 "path")
    message("Found HEXAGON_TOOLS_PATH: ${HEXAGON_TOOLS_PATH}")
    set(HEXAGON_TOOLS_ROOT "${HEXAGON_SDK_ROOT}/${HEXAGON_TOOLS_PATH}")
    file(TO_CMAKE_PATH "${HEXAGON_TOOLS_ROOT}" HEXAGON_TOOLS_ROOT)
    if (NOT IS_DIRECTORY "${HEXAGON_TOOLS_ROOT}")
        message(FATAL_ERROR "Make sure HEXAGON_TOOLS_ROOT point to the correct Hexagon SDK installation.")
    endif()
endif()

message(STATUS "hexagon: using ${HEXAGON_SDK_ROOT} and ${HEXAGON_TOOLS_ROOT} for building libggml-htp skels")

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)
include(ExternalProject)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

option(GGML_HEXAGON_HTP_DEBUG  "ggml-hexagon: enable HTP debug output" OFF)
set(GGML_HEXAGON_PREBUILT_LIB_DIR "" CACHE STRING
    "ggml-hexagon: Hexagon SDK fastrpc prebuilt lib subdir (empty = toolv19_<dsp>, e.g. android_aarch64 for SDK 6.7)")
set(GGML_HEXAGON_HTP_BUILD_TYPE "Release" CACHE STRING "ggml-hexagon: HTP skel build type (Release, RelWithDebInfo, Debug)")
set(HTP_LTO "full" CACHE STRING "ggml-hexagon: HTP skel LTO mode (full, thin, off)")
set(HTP_LINK_THREADS "4" CACHE STRING "ggml-hexagon: HTP ThinLTO backend job count when supported by the linker")
string(STRIP "${HTP_LTO}" _htp_lto_stripped)
if ("${_htp_lto_stripped}" STREQUAL "")
    set(_htp_lto_mode "full")
else()
    string(TOLOWER "${_htp_lto_stripped}" _htp_lto_mode)
endif()
if (NOT _htp_lto_mode MATCHES "^(full|thin|off)$")
    message(FATAL_ERROR "Invalid HTP_LTO='${HTP_LTO}': expected one of full, thin, off")
endif()
string(STRIP "${HTP_LINK_THREADS}" _htp_link_threads_stripped)
if ("${_htp_link_threads_stripped}" STREQUAL "")
    set(_htp_link_threads "4")
else()
    set(_htp_link_threads "${_htp_link_threads_stripped}")
endif()
if (NOT _htp_link_threads MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "Invalid HTP_LINK_THREADS='${HTP_LINK_THREADS}': expected a positive integer")
endif()
set(GGML_HEXAGON_HTP_CERT  "$ENV{HEXAGON_HTP_CERT}" CACHE PATH "ggml-hexagon: enable HTP library signing using certificate")

add_library(htp_iface OBJECT
    ${CMAKE_CURRENT_BINARY_DIR}/htp_iface_stub.c)

set_target_properties(htp_iface PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(htp_iface PUBLIC
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${HEXAGON_SDK_ROOT}/utils/examples
    ${CMAKE_CURRENT_SOURCE_DIR}/htp
    ${CMAKE_CURRENT_BINARY_DIR})

build_idl(htp/htp_iface.idl htp_iface)

if (CMAKE_SYSTEM_NAME MATCHES Android)
    target_link_options(htp_iface PUBLIC -llog -ldl)
elseif (CMAKE_SYSTEM_NAME MATCHES Windows)
    target_precompile_headers(htp_iface PUBLIC <sal.h>)
else()
    target_link_options(htp_iface PUBLIC -ldl)
endif()

set(TARGET_NAME ggml-hexagon)
ggml_add_backend_library(${TARGET_NAME}
    ggml-hexagon.cpp
    ggml-hexagon-buffer.cpp
    ggml-hexagon-session.cpp
    ggml-hexagon-graph.cpp
    ggml-hexagon-procs.cpp
    ggml-hexagon-internal.h
    ggml-hexagon-sync.h
    ggml-hexagon-config.cpp
    ggml-hexagon-config.h
    ggml-hexagon-graph-cache.h
    htp-bw-controller.h
    ggml-hexagon-elastic.h
    htp-common.h
    htp-kparams.cpp
    htp-kparams-mm.cpp
    htp-kparams-attn.cpp
    htp-kparams-conv.cpp
    htp-kparams-internal.h
    htp-kparams.h
    htp-opnode.cpp
    htp-opnode.h
    htp-fusion.cpp
    htp-fusion-moe.cpp
    htp-fusion-attn.cpp
    htp-fusion-qsa.cpp
    htp-fusion-gdn.cpp
    htp-fusion-internal.h
    htp-fusion.h
    htp-repack.cpp
    htp-repack-kquant-iq.cpp
    htp-repack-internal.h
    htp-repack.h
    htp-drv.cpp
    htp-drv.h
    libdl.h
    ../../include/ggml-hexagon.h)

target_link_libraries(${TARGET_NAME} PRIVATE htp_iface)
target_include_directories(${TARGET_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/htp ${CMAKE_CURRENT_BINARY_DIR})

option(GGML_HEXAGON_ENABLE_TEST_PROCS
    "ggml-hexagon: expose test-only backend procs (raw fastrpc_mmap/slab/fixedva probes)" OFF)
if (LLAMA_BUILD_TESTS OR GGML_HEXAGON_ENABLE_TEST_PROCS)
    target_compile_definitions(${TARGET_NAME} PRIVATE GGML_HEXAGON_ENABLE_TEST_PROCS=1)
endif()

# Build HTP skels
set(HTP_SKELS)
set(HTP_PROJECTS)
function(build_htp_skel V)
    if (GGML_HEXAGON_PREBUILT_LIB_DIR)
        set(_prebuilt_lib_dir "${GGML_HEXAGON_PREBUILT_LIB_DIR}")
    else()
        set(_prebuilt_lib_dir "toolv19_${V}")
    endif()
    set(_htp_ccache_args)
    if ("$ENV{MOBI_NO_CCACHE}" MATCHES "^[ \t]*(1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss])[ \t]*$"
            OR (DEFINED GGML_CCACHE AND NOT GGML_CCACHE))
        list(APPEND _htp_ccache_args
            "-DCMAKE_C_COMPILER_LAUNCHER:STRING="
            "-DCMAKE_CXX_COMPILER_LAUNCHER:STRING=")
    else()
        if (DEFINED CMAKE_C_COMPILER_LAUNCHER)
            string(REPLACE ";" "|" _htp_c_launcher "${CMAKE_C_COMPILER_LAUNCHER}")
            list(APPEND _htp_ccache_args "-DCMAKE_C_COMPILER_LAUNCHER:STRING=${_htp_c_launcher}")
        else()
            list(APPEND _htp_ccache_args "-UCMAKE_C_COMPILER_LAUNCHER")
        endif()
        if (DEFINED CMAKE_CXX_COMPILER_LAUNCHER)
            string(REPLACE ";" "|" _htp_cxx_launcher "${CMAKE_CXX_COMPILER_LAUNCHER}")
            list(APPEND _htp_ccache_args "-DCMAKE_CXX_COMPILER_LAUNCHER:STRING=${_htp_cxx_launcher}")
        else()
            list(APPEND _htp_ccache_args "-UCMAKE_CXX_COMPILER_LAUNCHER")
        endif()
    endif()
    ExternalProject_Add(htp-${V}
        SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/htp BUILD_ALWAYS ON
        LIST_SEPARATOR "|"
        CMAKE_ARGS
            -DCMAKE_BUILD_TYPE=${GGML_HEXAGON_HTP_BUILD_TYPE}
            -DCMAKE_TOOLCHAIN_FILE=${CMAKE_CURRENT_SOURCE_DIR}/htp/cmake-toolchain.cmake
            -DCMAKE_INSTALL_LIBDIR=${CMAKE_CURRENT_BINARY_DIR}
            -DHEXAGON_SDK_ROOT=${HEXAGON_SDK_ROOT}
            -DHEXAGON_TOOLS_ROOT=${HEXAGON_TOOLS_ROOT}
            -DHEXAGON_HTP_DEBUG=${GGML_HEXAGON_HTP_DEBUG}
            "-DHTP_LTO=${_htp_lto_mode}"
            "-DHTP_LINK_THREADS=${_htp_link_threads}"
            -DDSP_VERSION=${V}
            -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
            -DPREBUILT_LIB_DIR=${_prebuilt_lib_dir}
            ${_htp_ccache_args})
    list(APPEND HTP_SKELS ${CMAKE_CURRENT_BINARY_DIR}/libggml-htp-${V}.so)
    list(APPEND HTP_PROJECTS htp-${V})
    set(HTP_SKELS ${HTP_SKELS} PARENT_SCOPE)
    set(HTP_PROJECTS ${HTP_PROJECTS} PARENT_SCOPE)
endfunction()

build_htp_skel(v73)
build_htp_skel(v75)
build_htp_skel(v79)
build_htp_skel(v81)
build_htp_skel(v85)

# Install Hexagon skels required at runtime
install(FILES ${HTP_SKELS} TYPE LIB)

if (CMAKE_SYSTEM_NAME MATCHES Windows AND GGML_HEXAGON_HTP_CERT)
    file(TO_CMAKE_PATH "$ENV{WINDOWS_SDK_BIN}/arm64"      WINSDK_BIN0_ARM64)
    file(TO_CMAKE_PATH "$ENV{WINDOWS_SDK_BIN}/x86"        WINSDK_BIN0_X86)
    file(TO_CMAKE_PATH "$ENV{WindowsSdkVerBinPath}/arm64" WINSDK_BIN1_ARM64)
    file(TO_CMAKE_PATH "$ENV{WindowsSdkVerBinPath}/x86"   WINSDK_BIN1_X86)

    set(WINSDK_PATHS ${WINSDK_BIN0_ARM64} ${WINSDK_BIN0_X86} ${WINSDK_BIN1_ARM64} ${WINSDK_BIN1_X86})

    find_program(INF2CAT  NAMES inf2cat.exe  PATHS ${WINSDK_PATHS} REQUIRED)
    find_program(SIGNTOOL NAMES signtool.exe PATHS ${WINSDK_PATHS} REQUIRED)

    message(STATUS "hexagon: using ${GGML_HEXAGON_HTP_CERT} to sign libggml-htp skels")

    set(LIBGGML_HTP_CAT ${CMAKE_CURRENT_BINARY_DIR}/libggml-htp.cat)
    add_custom_target(libggml-htp-cat
        BYPRODUCTS ${LIBGGML_HTP_CAT}
        DEPENDS libggml-htp.inf ${HTP_PROJECTS}
        COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/libggml-htp.inf ${CMAKE_CURRENT_BINARY_DIR}
        COMMAND ${INF2CAT} /driver:${CMAKE_CURRENT_BINARY_DIR} /os:10_25H2_ARM64
        COMMAND ${SIGNTOOL} sign /fd sha256 /f ${GGML_HEXAGON_HTP_CERT} ${LIBGGML_HTP_CAT}
        COMMENT "generating and signing libggml-htp.cat file"
        VERBATIM
    )

    add_dependencies(${TARGET_NAME} libggml-htp-cat)
    install(FILES ${LIBGGML_HTP_CAT} TYPE LIB)
endif()
