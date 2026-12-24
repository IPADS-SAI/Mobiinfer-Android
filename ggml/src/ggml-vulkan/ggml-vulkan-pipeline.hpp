#pragma once

#include <cstdio>
#include <exception>
#include <mutex>
#include <stdexcept>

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
