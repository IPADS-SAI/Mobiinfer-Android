include_guard(GLOBAL)

function(mobiinfer_reproducible_paths)
    # Clang also forwards the debug map and compilation directory to its
    # integrated assembler (used by the Android NDK for KleidiAI's .S files).
    add_compile_options(-fdebug-compilation-dir=.)
    foreach(root IN LISTS ARGN)
        if(root)
            get_filename_component(absolute "${root}" ABSOLUTE)
            get_filename_component(canonical "${absolute}" REALPATH)
            add_compile_options("-ffile-prefix-map=${absolute}=.")
            if(NOT canonical STREQUAL absolute)
                add_compile_options("-ffile-prefix-map=${canonical}=.")
            endif()
        endif()
    endforeach()
endfunction()

function(mobiinfer_android_reproducible_build source_root)
    mobiinfer_reproducible_paths(
        "${source_root}" "${CMAKE_BINARY_DIR}"
        "${CMAKE_ANDROID_NDK}" "${ANDROID_NDK}" "${CMAKE_SYSROOT}"
        "${HEXAGON_SDK_ROOT}" "${HEXAGON_TOOLS_ROOT}"
        "${MOBIINFER_VULKAN_SDK}" "${Vulkan_INCLUDE_DIR}"
        "${FETCHCONTENT_BASE_DIR}" "${FETCHCONTENT_SOURCE_DIR_KLEIDIAI_DOWNLOAD}"
        ${ARGN})
    # Keep the automatically generated in-tree RUNPATH relative. The Android
    # NDK CMake toolchain already sets -Wl,--build-id=sha1.
    set(CMAKE_BUILD_RPATH_USE_ORIGIN ON PARENT_SCOPE)
endfunction()
