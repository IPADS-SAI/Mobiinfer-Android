include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-context.cpp
    server-context-impl.h
    server-context-kvsnap.cpp
    server-context-lifecycle.cpp
    server-context-routes.cpp
    server-context-slot.cpp
    server-context-tasks.cpp
    server-context.h
    q4-rs-probe.cpp
    q4-rs-probe.h
    q4-sha256.h
    server-tools.cpp
    server-tools.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PUBLIC ../mtmd)
target_include_directories(${TARGET} PRIVATE ../omni)
target_include_directories(${TARGET} PRIVATE ../omni/voxcpm2)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(${TARGET} PRIVATE llama-common omni mtmd voxcpm2_runtime ${CMAKE_THREAD_LIBS_INIT})

# llama-omni-server executable (standalone omni HTTP API)

if (LLAMA_OPENSSL)
    find_package(OpenSSL)
endif()

set(TARGET_OMNI llama-omni-server)

add_executable(${TARGET_OMNI}
    server-omni.cpp
    session.h
    session.cpp
    protocol.h
    protocol.cpp
    ws_handler.h
    ws_handler.cpp
)
install(TARGETS ${TARGET_OMNI} RUNTIME)

target_link_libraries(${TARGET_OMNI} PRIVATE omni llama-common cpp-httplib ${CMAKE_THREAD_LIBS_INIT})
if (LLAMA_OPENSSL AND OpenSSL_FOUND)
    target_link_libraries(${TARGET_OMNI} PRIVATE OpenSSL::SSL OpenSSL::Crypto)
    target_compile_definitions(${TARGET_OMNI} PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
endif()
target_compile_features(${TARGET_OMNI} PRIVATE cxx_std_17)
target_include_directories(${TARGET_OMNI} PRIVATE ${CMAKE_SOURCE_DIR})
target_include_directories(${TARGET_OMNI} PRIVATE ${CMAKE_SOURCE_DIR}/vendor/cpp-httplib)
target_include_directories(${TARGET_OMNI} PRIVATE ${CMAKE_SOURCE_DIR}/vendor)

# llama-tts-server executable (standalone VoxCPM2 TTS HTTP API)

set(TARGET_VOXCPM2 llama-tts-server)

add_executable(${TARGET_VOXCPM2} server-voxcpm2.cpp)
install(TARGETS ${TARGET_VOXCPM2} RUNTIME)

target_link_libraries(${TARGET_VOXCPM2} PRIVATE voxcpm2_runtime llama-common cpp-httplib ${CMAKE_THREAD_LIBS_INIT})
if (LLAMA_OPENSSL AND OpenSSL_FOUND)
    target_link_libraries(${TARGET_VOXCPM2} PRIVATE OpenSSL::SSL OpenSSL::Crypto)
    target_compile_definitions(${TARGET_VOXCPM2} PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
endif()
target_compile_features(${TARGET_VOXCPM2} PRIVATE cxx_std_17)
target_include_directories(${TARGET_VOXCPM2} PRIVATE ${CMAKE_SOURCE_DIR})
target_include_directories(${TARGET_VOXCPM2} PRIVATE ${CMAKE_SOURCE_DIR}/vendor/cpp-httplib)
target_include_directories(${TARGET_VOXCPM2} PRIVATE ${CMAKE_SOURCE_DIR}/vendor)

option(LLAMA_BUILD_ANDROID_SERVER "Build the Android loopback OpenAI-compatible llama-server" OFF)
option(LLAMA_SERVER_EMBED_UI "Embed llama-ui web assets into host llama-server" OFF)
if(ANDROID AND LLAMA_BUILD_ANDROID_SERVER)
    add_executable(llama-server server-android.cpp server-http.cpp)
    target_compile_definitions(llama-server PRIVATE LLAMA_HTTP_NO_UI)
    target_include_directories(llama-server PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(llama-server PRIVATE server-context llama-common cpp-httplib Threads::Threads)
    target_compile_features(llama-server PRIVATE cxx_std_17)
elseif(NOT ANDROID)
    set(TARGET_SERVER_IMPL llama-server-impl)

    add_library(${TARGET_SERVER_IMPL} STATIC
        server.cpp
        server-route-registry.cpp
        server-route-registry.h
        server-http.cpp
        server-http.h
        server-models.cpp
        server-models.h
    )
    set_target_properties(${TARGET_SERVER_IMPL} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    if (BUILD_SHARED_LIBS)
        set_target_properties(${TARGET_SERVER_IMPL} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()

    target_include_directories(${TARGET_SERVER_IMPL} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_include_directories(${TARGET_SERVER_IMPL} PRIVATE ../mtmd ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/vendor)
    target_link_libraries(${TARGET_SERVER_IMPL} PUBLIC server-context llama llama-common cpp-httplib ${CMAKE_THREAD_LIBS_INIT})
    if (LLAMA_SERVER_EMBED_UI AND TARGET llama-ui)
        target_link_libraries(${TARGET_SERVER_IMPL} PUBLIC llama-ui)
    else()
        target_compile_definitions(${TARGET_SERVER_IMPL} PRIVATE LLAMA_HTTP_NO_UI)
    endif()
    target_compile_features(${TARGET_SERVER_IMPL} PRIVATE cxx_std_17)

    set(TARGET_SERVER llama-server)
    add_executable(${TARGET_SERVER} main.cpp)
    install(TARGETS ${TARGET_SERVER} RUNTIME)
    target_link_libraries(${TARGET_SERVER} PRIVATE ${TARGET_SERVER_IMPL})
    target_compile_features(${TARGET_SERVER} PRIVATE cxx_std_17)
endif()
