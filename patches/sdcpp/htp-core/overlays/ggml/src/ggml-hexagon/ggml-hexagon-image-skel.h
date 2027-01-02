#pragma once

#include <filesystem>
#include <string>

inline int ggml_hexagon_select_image_skel(int max_arch, const std::filesystem::path & lib_dir) {
    if (lib_dir.empty()) {
        return max_arch;
    }
    for (int arch = max_arch; arch >= 73; --arch) {
        const auto skel = lib_dir / ("libggml-htp-img-v" + std::to_string(arch) + ".so");
        std::error_code ec;
        if (std::filesystem::is_regular_file(skel, ec)) {
            return arch;
        }
    }
    // Keep the FastRPC diagnostic when no candidate is visible to the host.
    return max_arch;
}
