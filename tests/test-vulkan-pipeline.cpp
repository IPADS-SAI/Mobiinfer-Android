#include "../ggml/src/ggml-vulkan/ggml-vulkan-pipeline.hpp"

#include <atomic>
#include <memory>
#include <string>
#include <thread>

static_assert(!ggml_vk_adreno_coopmat_fits(64, 64, 16, 64), "Adreno 850 first FP16 shape");
static_assert(!ggml_vk_adreno_coopmat_fits(64, 32, 16, 64), "64 rows exceed the small tile");
static_assert(!ggml_vk_adreno_coopmat_fits(64, 16, 16, 64), "narrower N still has 64 rows");
static_assert( ggml_vk_adreno_coopmat_fits(16, 16, 16, 64), "compatible subgroup shape");
static_assert( ggml_vk_adreno_coopmat_fits(8, 16, 16, 8), "small subgroup");
static_assert(!ggml_vk_adreno_coopmat_fits(16, 16, 16, 8), "invalid store stride");
static_assert(!ggml_vk_adreno_coopmat_fits(16, 24, 16, 64), "partial column tile");
static_assert(!ggml_vk_adreno_coopmat_fits(16, 16, 32, 64), "partial K tile");
static_assert(!ggml_vk_adreno_coopmat_fits(0, 16, 16, 64), "empty matrix");

static_assert(ggml_vk_adreno_matmul_work_scale(false, 128, 1) == 16, "dense prompt");
static_assert(ggml_vk_adreno_matmul_work_scale(true, 1, 128) == 16, "broadcast MoE prompt");
static_assert(ggml_vk_adreno_matmul_work_scale(true, 8, 128) == 16, "expanded MoE prompt");
static_assert(ggml_vk_adreno_matmul_work_scale(true, 16, 1) == 1, "MoE decode");
static_assert(ggml_vk_adreno_matmul_work_scale(false, 1, 32) == 1, "dense decode");
static_assert(ggml_vk_adreno_matmul_work_scale(true, 8, 15) == 1, "short prompt");
static_assert(ggml_vk_adreno_matmul_work_scale(true, 8, 16) == 2, "first budget increase");

static_assert(ggml_vk_adreno_fa_rows(16, 64, 128, 128) == 8, "GQA prefill at 1024 keys");
static_assert(ggml_vk_adreno_fa_rows(8, 64, 72, 72) == 4, "narrow D split");
static_assert(ggml_vk_adreno_fa_rows(8, 64, 192, 128) == 8, "asymmetric heads");
static_assert(ggml_vk_adreno_fa_rows(8, 64, 256, 256) == 4, "wide heads");
static_assert(ggml_vk_adreno_fa_rows(1, 64, 128, 128) == 1, "one-row decode");
static_assert(ggml_vk_adreno_fa_rows(16, 32, 128, 128) == 16, "other subgroup sizes");
static_assert(ggml_vk_adreno_fa_rows(16, 32, 256, 256) == 8, "existing Qualcomm limit");

struct mock_pipeline {
    std::string name = "test";
    std::atomic<bool> compiled{false};
    std::atomic<bool> needed{false};
    void * shader_module = nullptr;
    void * layout = nullptr;
    void * pipeline = nullptr;
};

int main() {
    struct mock_device { bool async_use_transfer_queue = true; } device;
    struct mock_context {
        std::shared_ptr<int> compute_ctx = std::make_shared<int>(0);
        mock_device * device = nullptr;
        struct { unsigned value = 7; } transfer_semaphore;
        unsigned transfer_semaphore_last_submitted = 7;
        bool submit_pending = false;
        int num_additional_fused_ops = 2;
        int fused_ops_write_mask = 3;
    } ctx;
    ctx.device = &device;
    ggml_vk_discard_pipeline_batch(ctx);
    if (ctx.compute_ctx || !ctx.submit_pending || ctx.transfer_semaphore_last_submitted >= 7 ||
            ctx.num_additional_fused_ops || ctx.fused_ops_write_mask) {
        return 4;
    }
    ctx.transfer_semaphore.value = ctx.transfer_semaphore_last_submitted = 0;
    ctx.submit_pending = false;
    ggml_vk_discard_pipeline_batch(ctx);
    if (ctx.submit_pending || ctx.transfer_semaphore_last_submitted != 0) {
        return 5;
    }

    mock_pipeline p;
    std::recursive_mutex mutex;
    int releases = 0;
    auto destroy = [&] {
        if (p.layout && p.shader_module) {
            ++releases;
        }
    };

    // Both a thrown driver error and a missing handle must stop dispatch.
    for (int i = 0; i < 2; ++i) {
        try {
            ggml_vk_require_pipeline(mutex, p, [&] {
                p.shader_module = p.layout = &p;
                if (i == 0) {
                    throw std::runtime_error("simulated creation failure");
                }
            }, destroy);
            return 1;
        } catch (const vk_pipeline_failure &) {
            if (p.compiled || p.needed || p.layout || p.shader_module || p.pipeline || releases != i + 1) {
                return 2;
            }
        }
    }

    // A retry can publish exactly once even with two requesting contexts.
    std::atomic<int> builds{0};
    auto request = [&] {
        ggml_vk_require_pipeline(mutex, p, [&] {
            std::lock_guard<std::recursive_mutex> shader_lock(mutex);
            ++builds;
            p.pipeline = &p;
            p.needed = false;
        }, destroy);
    };
    std::thread second(request);
    request();
    second.join();
    request();
    return p.compiled && p.pipeline == &p && builds == 1 && releases == 2 ? 0 : 3;
}
