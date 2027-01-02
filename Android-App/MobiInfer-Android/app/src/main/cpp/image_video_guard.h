#pragma once

#include "android_image_policy.h"
#include "image_policy.h"
#include "imagegen.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace mobiinfer::image_video {

inline constexpr int32_t kMaxVideoDimension = 4096;
inline constexpr int32_t kMaxVideoFps       = 240;
inline constexpr int32_t kMaxVideoSteps     = 512;
inline constexpr float   kMaxVideoCfg       = 100.0f;

// Validates width, height, frames, and width * height * 3 * frames against both
// size_t and JNI jsize (int32_t) limits without signed or unsigned overflow.
inline bool validate_video_rgb_buffer_bytes(
        int32_t width,
        int32_t height,
        int32_t frames,
        int32_t * out_jsize_bytes = nullptr,
        std::string * err_out = nullptr,
        int64_t max_bytes = std::numeric_limits<int32_t>::max()) {
    if (width <= 0 || height <= 0 || frames <= 0) {
        if (err_out != nullptr) {
            *err_out = "video dimensions and frame count must be positive";
        }
        return false;
    }
    if (width > kMaxVideoDimension || height > kMaxVideoDimension) {
        if (err_out != nullptr) {
            *err_out = "video dimensions exceed maximum 4096x4096";
        }
        return false;
    }
    if (max_bytes <= 0) {
        if (err_out != nullptr) {
            *err_out = "video RGB buffer limit must be positive";
        }
        return false;
    }

    const uint64_t jsize_max = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    const uint64_t size_max  = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    const uint64_t cap       = std::min<uint64_t>(
        static_cast<uint64_t>(max_bytes), std::min<uint64_t>(jsize_max, size_max));

    const uint64_t w = static_cast<uint64_t>(width);
    const uint64_t h = static_cast<uint64_t>(height);
    const uint64_t f = static_cast<uint64_t>(frames);

    if (w > cap / 3u) {
        if (err_out != nullptr) {
            *err_out = "video RGB buffer size exceeds JNI array limit";
        }
        return false;
    }
    const uint64_t row_bytes = w * 3u;
    if (h > cap / row_bytes) {
        if (err_out != nullptr) {
            *err_out = "video RGB buffer size exceeds JNI array limit";
        }
        return false;
    }
    const uint64_t frame_bytes = row_bytes * h;
    if (f > cap / frame_bytes) {
        if (err_out != nullptr) {
            *err_out = "video RGB buffer size exceeds JNI array limit";
        }
        return false;
    }

    const uint64_t total_bytes = frame_bytes * f;
    if (out_jsize_bytes != nullptr) {
        *out_jsize_bytes = static_cast<int32_t>(total_bytes);
    }
    return true;
}

// Validates unsigned audio metadata fields fit in signed 32-bit JNI/Kotlin Ints.
inline bool validate_video_audio_metadata(
        uint32_t sample_rate,
        uint32_t channels,
        std::string * err_out = nullptr) {
    constexpr uint32_t kIntMax = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
    if (sample_rate > kIntMax || channels > kIntMax) {
        if (err_out != nullptr) {
            *err_out = "video audio metadata exceeds JNI int limit";
        }
        return false;
    }
    return true;
}

// Validates interleaved PCM sample count against jsize and float-byte allocation limits.
inline bool validate_video_pcm_samples(
        uint64_t sample_count,
        uint32_t channels,
        int32_t * out_jsize_samples = nullptr,
        std::string * err_out = nullptr,
        int64_t max_samples = std::numeric_limits<int32_t>::max()) {
    if (sample_count == 0u || channels == 0u) {
        if (err_out != nullptr) {
            *err_out = "video PCM sample count and channels must be positive";
        }
        return false;
    }
    if (max_samples <= 0) {
        if (err_out != nullptr) {
            *err_out = "video PCM buffer limit must be positive";
        }
        return false;
    }

    const uint64_t jsize_max = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    const uint64_t alloc_max = static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(float));
    const uint64_t cap       = std::min<uint64_t>(
        static_cast<uint64_t>(max_samples), std::min<uint64_t>(jsize_max, alloc_max));
    const uint64_t ch = static_cast<uint64_t>(channels);
    if (sample_count > cap / ch) {
        if (err_out != nullptr) {
            *err_out = "video PCM sample count exceeds JNI array limit";
        }
        return false;
    }

    if (out_jsize_samples != nullptr) {
        *out_jsize_samples = static_cast<int32_t>(sample_count * ch);
    }
    return true;
}

// Pre-generation input guard: rejects invalid/overflowing dimensions, non-finite
// CFG/sigmas, and out-of-range parameters before invoking native video inference.
inline bool validate_video_gen_request(
        int32_t width,
        int32_t height,
        int32_t frames,
        int32_t fps,
        int32_t steps,
        float cfg,
        const float * sigmas,
        size_t sigmas_count,
        int32_t vae_tile_size,
        int32_t vae_tile_height,
        std::string * err_out = nullptr) {
    if (!validate_video_rgb_buffer_bytes(width, height, frames, nullptr, err_out)) {
        return false;
    }
    if (fps <= 0 || fps > kMaxVideoFps) {
        if (err_out != nullptr) {
            *err_out = "video fps out of range";
        }
        return false;
    }
    if (steps > kMaxVideoSteps) {
        if (err_out != nullptr) {
            *err_out = "video steps exceeds maximum 512";
        }
        return false;
    }
    if (!std::isfinite(cfg) || cfg > kMaxVideoCfg) {
        if (err_out != nullptr) {
            *err_out = "invalid video cfg scale";
        }
        return false;
    }
    if (vae_tile_size < 0 || vae_tile_size > kMaxVideoDimension ||
        vae_tile_height < 0 || vae_tile_height > kMaxVideoDimension) {
        if (err_out != nullptr) {
            *err_out = "invalid video VAE tile dimensions";
        }
        return false;
    }
    if (sigmas_count > 0u) {
        if (sigmas == nullptr) {
            if (err_out != nullptr) {
                *err_out = "video sigmas pointer is null";
            }
            return false;
        }
        for (size_t i = 0; i < sigmas_count; ++i) {
            if (!std::isfinite(sigmas[i])) {
                if (err_out != nullptr) {
                    *err_out = "video sigmas contain non-finite value";
                }
                return false;
            }
        }
    }
    return true;
}

// Configures Android video runtime options through the shared capability policy
// while preserving video direct-conv and optional diagnostic overrides.
// Note: when mbuf_override is accepted, runtime_out.hexagon_mbuf borrows
// mbuf_override.c_str() for the duration of the enclosing init call.
inline bool configure_video_runtime(
        int32_t hexagon_arch,
        int32_t hexagon_status,
        int32_t ram_tier,
        int32_t vmem_tier,
        int32_t policy_flags,
        const std::string & backend,
        const std::string & mbuf_override,
        bool has_oppoll_override,
        int32_t oppoll_override,
        bool has_profile_override,
        int32_t profile_override,
        imagegen_runtime_config_v1 & runtime_out,
        imagegen_policy_resolution_v1 & policy_out,
        std::string & arch_out) {
    if (hexagon_arch <= 0) {
        return false;
    }

    imagegen_capability_config_v1 capability;
    imagegen_capability_config_v1_init(&capability);
    capability.hexagon_arch   = hexagon_arch;
    capability.hexagon_status = static_cast<uint32_t>(hexagon_status);
    capability.ram_tier       = static_cast<uint32_t>(ram_tier);
    capability.vmem_tier      = static_cast<uint32_t>(vmem_tier);
    capability.flags          = static_cast<uint32_t>(policy_flags);

    imagegen_runtime_config_v1 rt_cfg;
    imagegen_runtime_config_v1_init(&rt_cfg);
    rt_cfg.hexagon_conv2d = 1;
    if (has_oppoll_override) {
        rt_cfg.hexagon_oppoll = oppoll_override;
    }
    if (has_profile_override) {
        rt_cfg.hexagon_profile     = profile_override;
        rt_cfg.hexagon_batch_stats = profile_override > 0 ? 1 : 0;
    }

    imagegen_policy_resolution_v1 policy;
    if (!android_image_policy::configure(capability, backend, mbuf_override, rt_cfg, policy)) {
        return false;
    }

    arch_out    = "v" + std::to_string(hexagon_arch);
    runtime_out = rt_cfg;
    policy_out  = policy;
    return true;
}

} // namespace mobiinfer::image_video
