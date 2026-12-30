#pragma once

#include "image_policy.h"

#include <string_view>

namespace android_image_policy {

// The image backend manager emits these errors on the calling thread. Only a
// failed init accompanied by the exact HTP0 diagnostic is attributable to the
// image driver. A model path, prompt, unrelated backend or warning cannot match.
inline bool htp_init_failed(std::string_view trace) {
    constexpr std::string_view failed = "[sdcpp:E] failed to initialize backend 'HTP0' --- ggml_extend_backend.cpp:";
    constexpr std::string_view missing = "[sdcpp:E] backend 'HTP0' was not found --- ggml_extend_backend.cpp:";
    return trace.substr(0, failed.size()) == failed || trace.substr(0, missing.size()) == missing;
}

// Keep explicit smaller allocations under an OEM or pressure limit. Both
// inputs use the sdcpp dynamic,static,total format.
inline bool within_mbuf_cap(const std::string & spec, const std::string & cap) {
    size_t from = 0, cap_from = 0;
    for (int field = 0; field < 3; ++field) {
        const auto end = spec.find(',', from);
        const auto cap_end = cap.find(',', cap_from);
        if ((end == std::string::npos) != (field == 2) ||
            (cap_end == std::string::npos) != (field == 2)) {
            return false;
        }
        const auto size = imagegen_policy::parse_size_token_bytes(spec.substr(from, end - from));
        const auto limit = imagegen_policy::parse_size_token_bytes(cap.substr(cap_from, cap_end - cap_from));
        if (size <= 0 || size > limit) return false;
        if (field < 2) {
            from = end + 1;
            cap_from = cap_end + 1;
        }
    }
    return true;
}

// The first MOSS Q4 encoder segment (~608 MiB) plus the HyperOS safety
// margin (768 MiB) exceeds the v75 mapping cap (1280 MiB). Keep the encoder
// on the CPU and stream one DiT segment at a time without relaxing that cap.
inline void apply_moss_placement(const imagegen_capability_config_v1 & input, imagegen_params & params,
                                 imagegen_runtime_config_v1 & runtime) {
    if (input.hexagon_arch != 75 || !(input.flags & IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP) ||
        !params.diffusion_model_path || !params.backend || params.params_backend ||
        std::string_view(params.backend) != "diffusion=HTP0,te=HTP0,vae=HTP0") return;
    const std::string_view path(params.diffusion_model_path);
    if (path.substr(path.find_last_of('/') + 1) != "moss-turbo8-q4km-f16t.gguf") return;
    params.backend = "diffusion=HTP0,te=cpu,vae=HTP0";
    params.params_backend = "diffusion=disk,te=cpu,vae=HTP0";
    params.disable_prefetch = true;
    // At 768px the DiT needs ~448 MiB of runtime buffers plus a ~325 MiB
    // segment. Without a prefetched segment, reserve 384 MiB within the
    // existing 1280 MiB cap. Keep low-memory and custom limits unchanged.
    if (!(input.flags & IMAGEGEN_CAP_FLAG_LOW_MEMORY_PRESSURE) &&
        runtime.hexagon_mbuf && std::string_view(runtime.hexagon_mbuf) == "256M,512M,1280M" &&
        runtime.capacity_margin_mb == imagegen_policy::kHyperOsCapacityMarginMb) {
        runtime.capacity_margin_mb = 384;
    }
}

// Both Android JNI entry points pass this exact config into imagegen_init_v2.
// An accepted caller override remains borrowed until init returns.
inline bool configure(
        const imagegen_capability_config_v1 & input,
        const std::string & backend,
        const std::string & mbuf_override,
        imagegen_runtime_config_v1 & runtime,
        imagegen_policy_resolution_v1 & policy) {
    imagegen_policy_resolution_v1_init(&policy);
    if (imagegen_resolve_policy_v1(&input, &policy) != IMAGEGEN_POLICY_OK ||
        !policy.allow_hexagon || policy.recommended_htp_sessions == 0 ||
        policy.effective_vmem_tier == IMAGEGEN_VMEM_TIER_NONE) {
        return false;
    }
    // Placement in Android names HTP0 explicitly. Do not infer a second
    // image device from chat's session count or change its registry.
    if (policy.recommended_htp_sessions < 2 && backend.find("HTP1") != std::string::npos) return false;

    const bool limited = input.flags & (IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP |
                                        IMAGEGEN_CAP_FLAG_LOW_MEMORY_PRESSURE);
    const bool use_override = !mbuf_override.empty() &&
        (!limited || within_mbuf_cap(mbuf_override, policy.hexagon_mbuf));
    runtime.hexagon_mbuf = use_override ? mbuf_override.c_str() : nullptr;
    runtime.capacity_margin_mb = 0;
    if (imagegen_apply_capability_config_v1(&input, &runtime, &policy) != IMAGEGEN_POLICY_OK) {
        return false;
    }
    // The Android default keeps the Q4 DiT segments resident. An OEM or
    // memory-pressure margin from the policy always takes precedence.
    if (runtime.capacity_margin_mb <= 0) runtime.capacity_margin_mb = 64;
    if (use_override) {
        const int64_t dyn = imagegen_policy::parse_mbuf_dyn_bytes(mbuf_override);
        if (dyn > 0) policy.mbuf_dyn_bytes = dyn;
    }
    return true;
}

// A later context may request a tighter policy. The original DSP pool sizes
// remain latched until process exit. Never relax either limit on a reload.
inline int tile_ceiling(const imagegen_policy_resolution_v1 & first, const imagegen_policy_resolution_v1 & now) {
    const int a = first.force_vae_tiling ? first.recommended_tile_size : 0;
    const int b = now.force_vae_tiling ? now.recommended_tile_size : 0;
    return a == 0 || b == 0 ? std::max(a, b) : std::min(a, b);
}

inline void limit_vae(
        imagegen_policy::VaeTilingDecision & decision,
        int ceiling, int64_t avail, int64_t latched_dyn,
        int requested_size, float requested_overlap) {
    if (ceiling <= 0) return;
    const int safe = std::min(ceiling, imagegen_policy::select_tiled_geometry_size(avail, latched_dyn));
    if (!decision.enabled) {
        decision.enabled = true;
        decision.tile_overlap = requested_overlap > 0 && requested_overlap <= 0.5f
            ? requested_overlap : imagegen_policy::kDefaultTileOverlap;
        decision.tile_size = requested_size >= 64 && requested_size <= 4096 ? requested_size : safe;
    }
    decision.tile_size = decision.tile_size > 0 ? std::min(decision.tile_size, safe) : safe;
    decision.reason = "image-capability-limit";
}

} // namespace android_image_policy
