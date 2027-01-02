# Compile Vulkan 1.0 staging kernels and Vulkan 1.2 zero-copy BDA + subgroup
# kernels. glslc's C output embeds the words in the binary, avoiding a second
# asset tree and runtime file access.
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

    set(_moe_kernels
        "packed|packed.comp|vulkan1.0|"
        "q3k|packed.comp|vulkan1.0|-DMOE_Q3_K=1"
        "q4k|packed.comp|vulkan1.0|-DMOE_Q4_K=1"
        "q5k|packed.comp|vulkan1.0|-DMOE_Q5_K=1"
        "q6k|packed.comp|vulkan1.0|-DMOE_Q6_K=1"
        "q40|packed.comp|vulkan1.0|-DMOE_Q4_0=1"
        "packed_bda|packed.comp|vulkan1.2|-DMOE_BDA=1,-DMOE_SUBGROUP=1"
        "q3k_bda|packed.comp|vulkan1.2|-DMOE_Q3_K=1,-DMOE_BDA=1,-DMOE_SUBGROUP=1"
        "q4k_bda|packed.comp|vulkan1.2|-DMOE_Q4_K=1,-DMOE_BDA=1,-DMOE_SUBGROUP=1"
        "q5k_bda|packed.comp|vulkan1.2|-DMOE_Q5_K=1,-DMOE_BDA=1,-DMOE_SUBGROUP=1"
        "q6k_bda|packed.comp|vulkan1.2|-DMOE_Q6_K=1,-DMOE_BDA=1,-DMOE_SUBGROUP=1"
        "q40_bda|packed.comp|vulkan1.2|-DMOE_Q4_0=1,-DMOE_BDA=1,-DMOE_SUBGROUP=1"
        "activate|activate.comp|vulkan1.0|"
        "activate_q80|activate.comp|vulkan1.0|-DMOE_ACT_Q8_0=1"
    )
    foreach(spec IN LISTS _moe_kernels)
        string(REPLACE "|" ";" parts "${spec}")
        list(GET parts 0 kernel)
        list(GET parts 1 comp_file)
        list(GET parts 2 env_ver)
        list(GET parts 3 defines_raw)
        set(source "${src}/${comp_file}")
        set(defines "")
        if(NOT defines_raw STREQUAL "")
            string(REPLACE "," ";" defines "${defines_raw}")
        endif()
        set(header "${out}/${kernel}.inc")
        add_custom_command(OUTPUT "${header}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${out}"
            COMMAND "${Vulkan_GLSLC_EXECUTABLE}" -O "--target-env=${env_ver}" -mfmt=c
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
