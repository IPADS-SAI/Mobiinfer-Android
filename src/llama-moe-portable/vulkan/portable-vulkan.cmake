# Compile for the Vulkan 1.0 feature set. glslc's C output embeds the words
# in the JNI library, avoiding a second asset tree and runtime file access.
set(_moe_vulkan_dir "${CMAKE_CURRENT_LIST_DIR}")
function(target_moe_vulkan target)
    set(src "${_moe_vulkan_dir}")
    set(out "${CMAKE_CURRENT_BINARY_DIR}/portable-moe-spv-${target}")
    if(NOT Vulkan_GLSLC_EXECUTABLE)
        string(TOLOWER "${CMAKE_HOST_SYSTEM_NAME}" host)
        find_program(Vulkan_GLSLC_EXECUTABLE glslc HINTS
            "${CMAKE_ANDROID_NDK}/shader-tools/${host}-x86_64"
            "${ANDROID_NDK}/shader-tools/${host}-x86_64"
            NO_CMAKE_FIND_ROOT_PATH)
    endif()
    if(NOT Vulkan_GLSLC_EXECUTABLE)
        message(STATUS "Portable MoE Vulkan disabled: glslc unavailable")
        return()
    endif()
    foreach(kernel IN ITEMS packed activate q3k)
        set(source "${src}/${kernel}.comp")
        set(defines "")
        if(kernel STREQUAL "q3k")
            set(source "${src}/packed.comp")
            set(defines -DMOE_Q3_K=1)
        endif()
        set(header "${out}/${kernel}.inc")
        add_custom_command(OUTPUT "${header}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${out}"
            COMMAND "${Vulkan_GLSLC_EXECUTABLE}" -O --target-env=vulkan1.0 -mfmt=c
                    ${defines} "${source}" -o "${header}"
            DEPENDS "${source}" VERBATIM)
        target_sources(${target} PRIVATE "${header}")
    endforeach()
    target_sources(${target} PRIVATE "${src}/device.cpp")
    target_include_directories(${target} PRIVATE "${out}")
    target_compile_definitions(${target} PRIVATE LLAMA_MOE_PORTABLE_VULKAN=1)
    if(TARGET Vulkan::Vulkan)
        target_link_libraries(${target} PRIVATE Vulkan::Vulkan)
    else()
        target_link_libraries(${target} PRIVATE vulkan)
    endif()
endfunction()
