#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>
#include <stdexcept>

// mul_mm.comp partitions WM and WN by the matrix shape and stores WARP / TM
// columns at a time. The same shape must also work for the smallest K tile.
static constexpr bool ggml_vk_adreno_coopmat_fits(uint32_t m, uint32_t n, uint32_t k, uint32_t subgroup) {
    const uint32_t wm = subgroup == 8 ? 8 : 32;
    return m && n && k && subgroup && wm % m == 0 && subgroup % m == 0 && 32 % n == 0 && 16 % k == 0;
}

// Dense activations are [K, tokens, ...]. Indexed matmul uses [K, experts, tokens]
// with the expert dimension optionally broadcast to all selected experts.
static constexpr uint64_t ggml_vk_adreno_matmul_work_scale(bool indexed, int64_t ne11, int64_t ne12) {
    return std::max<int64_t>(1, (indexed ? ne12 : ne11) / 8);
}

static constexpr uint32_t ggml_vk_adreno_fa_rows(uint32_t rows, uint32_t subgroup_size, uint32_t hsk, uint32_t hsv) {
    if (subgroup_size == 64) {
        // A low bit of 8 forces D_split <= 2 in the scalar shader.
        return std::min(rows, ((hsk | hsv) & 8u) || std::max(hsk, hsv) > 192 ? 4u : 8u);
    }
    // Preserve the existing register-spill workaround for other Qualcomm GPUs.
    return std::max(hsk, hsv) > 128 ? std::min(rows, 8u) : rows;
}

struct vk_pipeline_failure {};

// Only one shader variant is requested at a time. Keep the already compiled
// path lock-free and publish the handle only after registration succeeds.
template <typename Pipeline, typename Compile, typename Destroy>
static void ggml_vk_require_pipeline(std::recursive_mutex & mutex, Pipeline & p, Compile compile, Destroy destroy) {
    if (p.compiled) {
        return;
    }
    std::lock_guard<std::recursive_mutex> guard(mutex);
    if (p.compiled) {
        return;
    }

    p.needed = true;
    try {
        compile();
        if (!p.pipeline) {
            throw std::runtime_error("missing compute pipeline");
        }
        p.compiled = true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ggml_vulkan: pipeline %s failed: %s\n", p.name.c_str(), e.what());
        destroy();
        p.pipeline = nullptr;
        p.layout = nullptr;
        p.shader_module = nullptr;
        p.needed = false;
        throw vk_pipeline_failure{};
    }
}

// Drop the partial command buffer before synchronizing. The transfer timeline
// wait may have been recorded in that buffer but never submitted. Repeating a
// wait for an already reached timeline value is safe.
template <typename Context>
static void ggml_vk_discard_pipeline_batch(Context & ctx) {
    ctx.compute_ctx.reset();
    if (ctx.device->async_use_transfer_queue && ctx.transfer_semaphore.value > 0) {
        ctx.transfer_semaphore_last_submitted = ctx.transfer_semaphore.value - 1;
        ctx.submit_pending = true;
    }
    ctx.num_additional_fused_ops = 0;
    ctx.fused_ops_write_mask = 0;
}
