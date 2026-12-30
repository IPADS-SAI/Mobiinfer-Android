#pragma once

#include "android_prop_registry.h"

#include <algorithm>
#include <cctype>
#include <string>

namespace mobiinfer {

// Shared with CapabilityProbePolicy. Evaluate before either process constructs
// its ggml registry. Presence of a disable flag is enough, even when empty.
inline constexpr int kProbeHtp = 1;
inline constexpr int kProbeVulkan = 2;

inline int android_allowed_backends(std::string force, const EnvLookupFn & lookup = android_env_get) {
    std::transform(force.begin(), force.end(), force.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (force == "cpu") return 0;
    int mask = 0;
    if (force != "gpu" && force != "vulkan" && !android_env_is_set("GGML_DISABLE_HEXAGON", lookup)) {
        mask |= kProbeHtp;
    }
    if (!android_env_is_set("GGML_DISABLE_VULKAN", lookup)) mask |= kProbeVulkan;
    return mask;
}

inline int android_allowed_backends() {
    return android_allowed_backends(read_android_force_backend_prop());
}

// Kotlin load codes are independent of RuntimeBackend ordinals and probe bits.
// Narrow candidates for one load only. Unlike android_restrict_backends this
// never changes registration, so a later tiled model can still use Hexagon.
inline constexpr int android_model_backends(int enabled, int requested_backend) {
    switch (requested_backend) {
        case 0: return 0;                        // CPU only
        case 1: return enabled & kProbeVulkan;   // Standard weights, CPU fallback
        case 2: return enabled;                  // Default order, tiled weights require HTP at load
        case 3: return enabled & kProbeHtp;      // HTP without an unapproved Vulkan fallback
        default: return -1;
    }
}

// Registry construction is process-wide. Narrow the policy before loading the
// main library, preserving any existing explicit disable value.
inline int android_restrict_backends(int requested) {
    const int allowed = android_allowed_backends() & requested;
    if (!(allowed & kProbeHtp) && !android_env_is_set("GGML_DISABLE_HEXAGON")) {
        android_set_or_unset_env("GGML_DISABLE_HEXAGON", true, "1");
    }
    if (!(allowed & kProbeVulkan) && !android_env_is_set("GGML_DISABLE_VULKAN")) {
        android_set_or_unset_env("GGML_DISABLE_VULKAN", true, "1");
    }
    if ((!(allowed & kProbeHtp) && !android_env_is_set("GGML_DISABLE_HEXAGON")) ||
        (!(allowed & kProbeVulkan) && !android_env_is_set("GGML_DISABLE_VULKAN"))) return -1;
    return allowed;
}

} // namespace mobiinfer
