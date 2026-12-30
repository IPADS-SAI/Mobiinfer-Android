cmake_minimum_required(VERSION 3.22.1)

project("mobiinfer" VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED true)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED true)

set(CMAKE_C_FLAGS   "${CMAKE_C_FLAGS}"   CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" CACHE STRING "" FORCE)

if(DEFINED ANDROID_ABI)
    message(STATUS "Detected Android ABI: ${ANDROID_ABI}")
    if(ANDROID_ABI STREQUAL "arm64-v8a" OR ANDROID_ABI STREQUAL "x86_64")
        # Android 15+/16+ 16 KB ELF page-size alignment for all 64-bit shared libraries.
        add_link_options(-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384)
    endif()
    if(ANDROID_ABI STREQUAL "arm64-v8a")
        set(GGML_SYSTEM_ARCH "ARM")
        set(GGML_CPU_KLEIDIAI ON)
        set(GGML_OPENMP ON)
    elseif(ANDROID_ABI STREQUAL "x86_64")
        set(GGML_SYSTEM_ARCH "x86")
        set(GGML_CPU_KLEIDIAI OFF)
        set(GGML_OPENMP OFF)
    elseif(ANDROID_ABI STREQUAL "x86")
        set(GGML_SYSTEM_ARCH "x86")
        set(GGML_CPU_KLEIDIAI OFF)
        set(GGML_OPENMP OFF)
    else()
        message(WARNING "Unsupported ABI: ${ANDROID_ABI}, defaulting to generic CPU")
        set(GGML_SYSTEM_ARCH "")
        set(GGML_CPU_KLEIDIAI OFF)
        set(GGML_OPENMP OFF)
    endif()
endif()

# The inference engine lives at the top of the enclosing repository (MobiInfer-Android),
# six levels above this file. No git submodule or symlink is involved.
# Allow override via -DLLAMA_SRC=... if you keep the engine elsewhere.
if(NOT DEFINED LLAMA_SRC)
    set(LLAMA_SRC ${CMAKE_CURRENT_LIST_DIR}/../../../../../../)
endif()
get_filename_component(LLAMA_SRC ${LLAMA_SRC} ABSOLUTE)
if(NOT EXISTS ${LLAMA_SRC}/CMakeLists.txt)
    message(FATAL_ERROR
        "Inference engine (llama.cpp-omni) not found at ${LLAMA_SRC}. "
        "Build from within the MobiInfer-Android repository, or pass -DLLAMA_SRC=<path>.")
endif()
message(STATUS "Using llama.cpp-omni source at: ${LLAMA_SRC}")

if(ANDROID)
    set(_app_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../..")
    include("${_app_repo_root}/cmake/reproducible-paths.cmake")
    mobiinfer_android_reproducible_build("${_app_repo_root}" "${LLAMA_SRC}")
endif()

if(DEFINED MOBIINFER_VULKAN_SDK AND NOT "${MOBIINFER_VULKAN_SDK}" STREQUAL "")
    list(APPEND CMAKE_FIND_ROOT_PATH "${MOBIINFER_VULKAN_SDK}")
endif()

add_subdirectory(${LLAMA_SRC} ${CMAKE_BINARY_DIR}/build-llama)

# Reuse the exact CLI inference core for MoE speculative decoding.
# Reuse the HTTP routes for the app's optional loopback API, without web UI assets.
set(SERVER_CORE ${LLAMA_SRC}/tools/server)
add_library(moe_server_core STATIC
        ${SERVER_CORE}/server-chat.cpp
        ${SERVER_CORE}/server-task.cpp
        ${SERVER_CORE}/server-queue.cpp
        ${SERVER_CORE}/server-common.cpp
        ${SERVER_CORE}/server-context.cpp
        ${SERVER_CORE}/server-context-kvsnap.cpp
        ${SERVER_CORE}/server-context-lifecycle.cpp
        ${SERVER_CORE}/server-context-routes.cpp
        ${SERVER_CORE}/server-context-slot.cpp
        ${SERVER_CORE}/server-context-tasks.cpp
        ${SERVER_CORE}/server-http.cpp
        ${SERVER_CORE}/q4-rs-probe.cpp)
target_compile_definitions(moe_server_core PRIVATE LLAMA_HTTP_NO_UI CPPHTTPLIB_TCP_NODELAY=1)
set_target_properties(moe_server_core PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(moe_server_core PUBLIC ${SERVER_CORE}
        PRIVATE ${LLAMA_SRC} ${LLAMA_SRC}/vendor ${LLAMA_SRC}/common
        ${LLAMA_SRC}/tools/omni ${LLAMA_SRC}/tools/omni/voxcpm2)
target_link_libraries(moe_server_core PRIVATE llama-common omni mtmd voxcpm2_runtime cpp-httplib)

if(NOT DEFINED LLAMA_INSTALL_VERSION)
    set(LLAMA_INSTALL_VERSION "0.0.0")
endif()

# Probe before loading any library that binds the shared libggml-cpu.so SONAME.
add_library(mobi_cpu_probe SHARED cpu_features_jni.cpp)
target_include_directories(mobi_cpu_probe PRIVATE ${LLAMA_SRC})
set_target_properties(mobi_cpu_probe PROPERTIES
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON)
if(NOT APPLE AND NOT WIN32)
    set(_mobi_cpu_probe_map "${CMAKE_CURRENT_LIST_DIR}/mobi_cpu_probe.map")
    target_link_options(mobi_cpu_probe PRIVATE
            -Wl,--exclude-libs,ALL
            "-Wl,--version-script=${_mobi_cpu_probe_map}")
    set_property(TARGET mobi_cpu_probe APPEND PROPERTY LINK_DEPENDS "${_mobi_cpu_probe_map}")
endif()
if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_options(mobi_cpu_probe PRIVATE -march=armv8-a)
endif()

add_library(${CMAKE_PROJECT_NAME} SHARED
        jni_dense_chat.cpp
        jni_dense_helpers.cpp
        jni_dense_lifecycle.cpp
        ${LLAMA_SRC}/src/llama-moe-portable/provider.cpp
        jni_device_probe.cpp
        capability_probe_jni.cpp
        jni_kv_snapshot.cpp
        llama_jni.cpp
        moe_kvsnap.cpp
        moe_local_api.cpp
        moe_pressure_controller.cpp
        moe_probe.cpp
        moe_runtime.cpp
        moe_runtime_session.cpp
        moe_sd_provider.cpp
        omni_jni.cpp
        minicpmo_jni.cpp)
add_dependencies(${CMAKE_PROJECT_NAME} mobi_cpu_probe)

target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE
        GGML_SYSTEM_ARCH=${GGML_SYSTEM_ARCH}
        GGML_CPU_KLEIDIAI=$<BOOL:${GGML_CPU_KLEIDIAI}>
        GGML_OPENMP=$<BOOL:${GGML_OPENMP}>
)

target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE
        ${LLAMA_SRC}
        ${LLAMA_SRC}/common
        ${LLAMA_SRC}/include
        ${LLAMA_SRC}/ggml/include
        ${LLAMA_SRC}/ggml/src
        ${LLAMA_SRC}/ggml/src/ggml-vulkan
        ${LLAMA_SRC}/tools/mtmd
        ${LLAMA_SRC}/tools/omni
        ${LLAMA_SRC}/tools/omni/voxcpm2
        ${LLAMA_SRC}/src
        ${LLAMA_SRC}/src/moe
        # llama-common/peg-parser pulls in <nlohmann/json_fwd.hpp> via chat.h.
        # The vendored nlohmann headers live under llama.cpp-omni/vendor.
        ${LLAMA_SRC}/vendor)

target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE
        llama
        ggml-cpu
        moe_server_core
        mobi_moe_runtime
        llama-common
        omni
        mtmd
        voxcpm2_runtime
        android
        log)

if (GGML_VULKAN)
    include(${LLAMA_SRC}/src/llama-moe-portable/vulkan/portable-vulkan.cmake)
    target_moe_vulkan(${CMAKE_PROJECT_NAME})
endif()

# Export only explicit JNI (JNIEXPORT) and versioned C ABI (mobi_sd_moe_*_v1)
# entry points, and prevent statically linked archives from re-exporting
# internal C++ symbols into libmobiinfer.so's dynamic symbol table.
set_target_properties(${CMAKE_PROJECT_NAME} PROPERTIES
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON)
if(NOT APPLE AND NOT WIN32)
    set(_mobiinfer_map "${CMAKE_CURRENT_LIST_DIR}/mobiinfer.map")
    target_link_options(${CMAKE_PROJECT_NAME} PRIVATE
            -Wl,--exclude-libs,ALL
            "-Wl,--version-script=${_mobiinfer_map}")
    set_property(TARGET ${CMAKE_PROJECT_NAME} APPEND PROPERTY LINK_DEPENDS "${_mobiinfer_map}")
endif()
