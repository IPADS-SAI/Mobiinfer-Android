cmake_minimum_required(VERSION 3.22.2)
project(ggml-htp C CXX ASM)

# Auto-enable ccache for HTP DSP skel builds unless opted out via MOBI_NO_CCACHE=1
# or overridden by an explicit CMAKE_{C,CXX}_COMPILER_LAUNCHER argument.
if ("$ENV{MOBI_NO_CCACHE}" MATCHES "^[ \t]*(1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss])[ \t]*$")
    set(CMAKE_C_COMPILER_LAUNCHER "")
    set(CMAKE_CXX_COMPILER_LAUNCHER "")
elseif (NOT DEFINED CMAKE_C_COMPILER_LAUNCHER AND NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER)
    set(_HTP_CCACHE_HINTS)
    if (DEFINED ENV{HOME} AND NOT "$ENV{HOME}" STREQUAL "")
        list(APPEND _HTP_CCACHE_HINTS "$ENV{HOME}/.local/bin")
    endif()
    find_program(_HTP_CCACHE NAMES ccache HINTS ${_HTP_CCACHE_HINTS})
    if (_HTP_CCACHE)
        set(CMAKE_C_COMPILER_LAUNCHER "${_HTP_CCACHE}")
        set(CMAKE_CXX_COMPILER_LAUNCHER "${_HTP_CCACHE}")
        message(STATUS "ggml-htp: using ccache launcher (${_HTP_CCACHE}); set MOBI_NO_CCACHE=1 to disable")
    endif()
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../../cmake/hexagon-reproducible.cmake")

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)

include_directories(
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../..
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR})

set(HTP_LIB ggml-htp-${DSP_VERSION})

add_library(${HTP_LIB} SHARED
    main.c
    htp_iface_skel.c
    work-queue.c
    dma-queue.c
    hmx-queue.c
    htp-dcache.c
    matmul-ops.c
    flash-attn-ops.c
    gated-delta-net-ops.c
    binary-ops.c
    unary-ops.c
    sum-rows-ops.c
    softmax-ops.c
    glu-ops.c
    rope-ops.c
    set-rows-ops.c
    get-rows-ops.c
    cpy-ops.c
    gather-rows.c
    repeat-ops.c
    ssm-conv.c
    cumsum-ops.c
    top-k-mask-ops.c
    fill-ops.c
    concat-ops.c
    diag-ops.c
    solve-tri-ops.c
    pad-ops.c
    argsort-ops.c
    im2col-ops.c
    conv2d-ops.c
    roll-ops.c
    pool-ops.c
    upscale-ops.c
    allreduce-ops.c
    dsv4-hc-ops.c
    lightning-indexer-ops.c
    hap-va-probe.c
    slab-registry.c
)

target_compile_definitions(${HTP_LIB} PRIVATE
    $<IF:$<BOOL:${HEXAGON_HTP_DEBUG}>,HTP_DEBUG=1,NDEBUG=1>
    $<IF:$<BOOL:${HEXAGON_HTP_DEBUG}>,FARF_HIGH=1,>)

file(READ "${HEXAGON_SDK_ROOT}/incs/HAP_mem.h" _HTP_HAP_MEM_H)
if (_HTP_HAP_MEM_H MATCHES "HAP_CONFIG_HEAP_RETENTION")
    target_compile_definitions(${HTP_LIB} PRIVATE HTP_HAS_HAP_HEAP_RETENTION=1)
endif()

build_idl(htp_iface.idl ${HTP_LIB})

get_target_property(_htp_sources ${HTP_LIB} SOURCES)
set_property(SOURCE ${_htp_sources} APPEND PROPERTY OBJECT_DEPENDS "${_hexagon_relative_source}")

if (DEFINED ENV{GGML_HTP_MMAP_TRACE} AND NOT "$ENV{GGML_HTP_MMAP_TRACE}" STREQUAL "")
    target_compile_definitions(${HTP_LIB} PRIVATE HTP_MMAP_TRACE="$ENV{GGML_HTP_MMAP_TRACE}")
    message(STATUS "ggml-htp: HTP_MMAP_TRACE=$ENV{GGML_HTP_MMAP_TRACE} (DSP mmap telemetry -> runtime FARF file)")
endif()

if (DEFINED ENV{GGML_HTP_MAX_MMAPS} AND NOT "$ENV{GGML_HTP_MAX_MMAPS}" STREQUAL "")
    target_compile_definitions(${HTP_LIB} PRIVATE HTP_MAX_MMAPS=$ENV{GGML_HTP_MAX_MMAPS})
    message(STATUS "ggml-htp: HTP_MAX_MMAPS=$ENV{GGML_HTP_MAX_MMAPS} (DSP mmap table size experiment)")
endif()
if (DEFINED ENV{GGML_HTP_MMAP_MASK_WORDS} AND NOT "$ENV{GGML_HTP_MMAP_MASK_WORDS}" STREQUAL "")
    target_compile_definitions(${HTP_LIB} PRIVATE HTP_MMAP_MASK_WORDS=$ENV{GGML_HTP_MMAP_MASK_WORDS})
    message(STATUS "ggml-htp: HTP_MMAP_MASK_WORDS=$ENV{GGML_HTP_MMAP_MASK_WORDS}")
endif()

set_target_properties(${HTP_LIB} PROPERTIES EXPORT_COMPILE_COMMANDS ON)

add_custom_command(TARGET ${HTP_LIB} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E echo "Adding SWIV section $<TARGET_FILE_NAME:${HTP_LIB}>"
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/htp-swiv.py -i $<TARGET_FILE:${HTP_LIB}> -o $<TARGET_FILE:${HTP_LIB}>
    VERBATIM)

install(TARGETS ${HTP_LIB})
