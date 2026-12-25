#include "../ggml/src/ggml-vulkan/ggml-vulkan-pipeline.hpp"

#include <atomic>
#include <memory>
#include <string>
#include <thread>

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

static int test_error_state_and_recovery() {
    // 1. Recoverable async error flows into graph_compute / checked_sync and resets cleanly.
    vk_error_state st;
    if (st.has_error() || st.is_device_lost()) {
        return 10;
    }
    st.record_async_error("set_tensor_2d_async", "simulated OOM", false);
    if (!st.has_error() || st.is_device_lost()) {
        return 11;
    }
    if (!st.consume_async_error() || st.consume_async_error()) {
        return 12;
    }
    if (!st.consume_for_checked_sync() || st.has_error()) {
        return 13;
    }

    // 2. Recoverable graph failure clears on retry when no pending async error exists.
    st.record_graph_failure("graph_compute", "pipeline failed", false);
    st.clear_stale_sync_error();
    if (st.has_error()) {
        return 14;
    }

    // 3. Pending async error must NOT be cleared by clear_stale_sync_error().
    st.record_async_error("event_record", "simulated error", false);
    st.clear_stale_sync_error();
    if (!st.has_error() || !st.consume_async_error()) {
        return 15;
    }
    (void) st.consume_for_checked_sync();

    // 4. First root error message is preserved and bounded; consume_unreported fires once.
    std::string long_msg(400, 'x');
    st.record_graph_failure("graph_compute", long_msg.c_str(), false);
    if (st.last_error.size() > 256 || !st.consume_unreported() || st.consume_unreported()) {
        return 16;
    }
    const std::string first_err = st.last_error;
    st.record_graph_failure("secondary", "later noise", false);
    if (st.last_error != first_err) {
        return 17;
    }
    (void) st.consume_for_checked_sync();

    // 5. Device loss is sticky across clear_stale_sync_error, consume_async_error, and checked_sync.
    st.record_graph_failure("graph_compute", "ErrorDeviceLost", true);
    st.clear_stale_sync_error();
    if (!st.is_device_lost() || !st.consume_async_error() || !st.consume_for_checked_sync() || !st.is_device_lost()) {
        return 18;
    }

    // 6. ggml_vk_recover_graph_failure: recoverable path discards both compute_ctx & transfer_ctx and runs sync + cleanup.
    struct mock_device { bool async_use_transfer_queue = true; } device;
    struct mock_recovery_ctx {
        std::shared_ptr<int> compute_ctx = std::make_shared<int>(0);
        std::shared_ptr<int> transfer_ctx = std::make_shared<int>(0);
        mock_device * device = nullptr;
        struct { unsigned value = 3; } transfer_semaphore;
        unsigned transfer_semaphore_last_submitted = 3;
        bool submit_pending = true;
        int num_additional_fused_ops = 1;
        int fused_ops_write_mask = 1;
        vk_error_state error_state;
    } rctx;
    rctx.device = &device;

    int sync_calls = 0;
    int cleanup_calls = 0;
    int secondary_calls = 0;
    bool secondary_lost = false;
    ggml_vk_recover_graph_failure(
        rctx,
        [&] { ++sync_calls; },
        [&] { ++cleanup_calls; },
        [&](const char *, bool lost) {
            ++secondary_calls;
            secondary_lost = lost;
        });
    if (rctx.compute_ctx || rctx.transfer_ctx || sync_calls != 1 || cleanup_calls != 1 || secondary_calls != 0) {
        return 19;
    }

    // 7. Secondary native device_lost exception (non-vk_runtime_failure, mirroring vk::DeviceLostError)
    //    inside sync_fn must be classified via is_device_lost_fn BEFORE cleanup_fn runs.
    struct mock_native_device_lost : std::runtime_error {
        mock_native_device_lost() : std::runtime_error("vk::Queue::submit: ErrorDeviceLost") {}
    };
    rctx.compute_ctx = std::make_shared<int>(0);
    rctx.transfer_ctx = std::make_shared<int>(0);
    rctx.submit_pending = true;
    sync_calls = cleanup_calls = secondary_calls = 0;
    secondary_lost = false;
    bool cleanup_saw_device_lost = false;
    ggml_vk_recover_graph_failure(
        rctx,
        [&] {
            ++sync_calls;
            throw mock_native_device_lost();
        },
        [&] {
            ++cleanup_calls;
            cleanup_saw_device_lost = rctx.error_state.is_device_lost();
            throw std::runtime_error("cleanup also threw");
        },
        [](const std::exception & e) noexcept {
            return dynamic_cast<const mock_native_device_lost *>(&e) != nullptr;
        },
        [&](const char *, bool lost) {
            ++secondary_calls;
            secondary_lost = lost;
            if (lost) {
                rctx.error_state.mark_device_lost("recovery", "ErrorDeviceLost");
            }
        });
    if (rctx.compute_ctx || rctx.transfer_ctx || sync_calls != 1 || cleanup_calls != 1 ||
            secondary_calls != 1 || !secondary_lost || !cleanup_saw_device_lost ||
            rctx.submit_pending || !rctx.error_state.is_device_lost()) {
        return 20;
    }

    // 7b. Secondary vk_runtime_failure(device_lost=true) via 4-arg default overload.
    rctx.error_state = vk_error_state{};
    rctx.compute_ctx = std::make_shared<int>(0);
    rctx.transfer_ctx = std::make_shared<int>(0);
    rctx.submit_pending = true;
    sync_calls = cleanup_calls = secondary_calls = 0;
    secondary_lost = false;
    ggml_vk_recover_graph_failure(
        rctx,
        [&] {
            ++sync_calls;
            throw vk_runtime_failure("waitForFences: ErrorDeviceLost", true, -4);
        },
        [&] { ++cleanup_calls; },
        [&](const char *, bool lost) {
            ++secondary_calls;
            secondary_lost = lost;
            if (lost) {
                rctx.error_state.mark_device_lost("recovery", "ErrorDeviceLost");
            }
        });
    if (sync_calls != 1 || cleanup_calls != 1 || secondary_calls != 1 || !secondary_lost ||
            rctx.submit_pending || !rctx.error_state.is_device_lost()) {
        return 23;
    }

    // 8. When device_lost is already latched, recovery skips blocking sync_fn altogether.
    rctx.compute_ctx = std::make_shared<int>(0);
    rctx.transfer_ctx = std::make_shared<int>(0);
    rctx.submit_pending = true;
    sync_calls = cleanup_calls = secondary_calls = 0;
    ggml_vk_recover_graph_failure(
        rctx,
        [&] { ++sync_calls; },
        [&] { ++cleanup_calls; },
        [&](const char *, bool) { ++secondary_calls; });
    if (rctx.compute_ctx || rctx.transfer_ctx || sync_calls != 0 || cleanup_calls != 1 ||
            secondary_calls != 0 || rctx.submit_pending) {
        return 21;
    }

    // 9. Non-std exception in sync_fn is still contained without terminating.
    rctx.error_state = vk_error_state{};
    rctx.submit_pending = true;
    secondary_calls = 0;
    ggml_vk_recover_graph_failure(
        rctx,
        [&] { throw 42; },
        [&] { ++cleanup_calls; },
        [&](const char *, bool lost) {
            ++secondary_calls;
            secondary_lost = lost;
        });
    if (secondary_calls != 1 || secondary_lost || rctx.submit_pending) {
        return 22;
    }

    return 0;
}

static int test_device_error_propagation() {
    vk_device_error_state dev_err;
    vk_error_state ctx1_err;
    vk_error_state ctx2_err;
    uint64_t ctx1_obs = dev_err.initial_observed_epoch();
    uint64_t ctx2_obs = dev_err.initial_observed_epoch();

    // 1. Healthy fast-path reports no error.
    if (dev_err.propagate_to(ctx1_obs, ctx1_err) || ctx1_err.has_error() || dev_err.is_device_lost()) {
        return 30;
    }

    // 2. Non-DeviceLost buffer write failure propagates to all live contexts and
    //    causes checked sync to fail without marking device_lost.
    dev_err.record_error("buffer_set_tensor", "simulated ErrorOutOfDeviceMemory", false);
    if (dev_err.is_device_lost()) {
        return 31;
    }
    if (!dev_err.propagate_to(ctx1_obs, ctx1_err) || !ctx1_err.has_error() || ctx1_err.is_device_lost()) {
        return 32;
    }
    if (ctx1_err.last_error.find("buffer_set_tensor") == std::string::npos ||
            ctx1_err.last_error.find("simulated ErrorOutOfDeviceMemory") == std::string::npos) {
        return 33;
    }
    if (!ctx1_err.consume_for_checked_sync() || ctx1_err.has_error()) {
        return 34;
    }
    // Second checked sync after consumption succeeds (recoverable).
    if (dev_err.propagate_to(ctx1_obs, ctx1_err) || ctx1_err.consume_for_checked_sync()) {
        return 35;
    }
    // Second live context (created before the failure) must still see the same error!
    if (!dev_err.propagate_to(ctx2_obs, ctx2_err) || !ctx2_err.consume_async_error() ||
            !ctx2_err.consume_for_checked_sync()) {
        return 36;
    }

    // 3. Fresh context created AFTER all prior errors were consumed starts clean.
    vk_error_state fresh_err;
    uint64_t fresh_obs = dev_err.initial_observed_epoch();
    if (dev_err.propagate_to(fresh_obs, fresh_err) || fresh_err.has_error()) {
        return 37;
    }

    // 4. Unknown catch(...) failure on buffer read propagates to both graph_compute
    //    and synchronize_checked, and is NOT swallowed by void synchronize.
    dev_err.record_error("buffer_get_tensor_2d", "non-standard exception", false);
    // Simulate a second unconsumed error arriving before sync: first root message is preserved.
    dev_err.record_error("buffer_clear", "later noise", false);
    // Pre-init context created BEFORE anyone consumes this error must still observe it!
    vk_error_state preinit_err;
    uint64_t preinit_obs = dev_err.initial_observed_epoch();
    if (!dev_err.propagate_to(preinit_obs, preinit_err) ||
            preinit_err.last_error.find("buffer_get_tensor_2d") == std::string::npos ||
            !preinit_err.consume_for_checked_sync()) {
        return 38;
    }
    // Simulate void synchronize on ctx1 (pulls error without consuming), followed by checked sync.
    if (!dev_err.propagate_to(ctx1_obs, ctx1_err) || !ctx1_err.has_error()) {
        return 39;
    }
    // Void sync inspects has_error() without clearing; subsequent checked sync MUST fail.
    if (!ctx1_err.consume_for_checked_sync() || ctx1_err.has_error()) {
        return 40;
    }
    // Drain ctx2 as well.
    if (!dev_err.propagate_to(ctx2_obs, ctx2_err) || !ctx2_err.consume_for_checked_sync()) {
        return 41;
    }

    // 5. After consumption, a new recoverable fault records its own root site/detail.
    dev_err.record_error("device_event_synchronize", "VK_TIMEOUT", false);
    if (!dev_err.propagate_to(ctx1_obs, ctx1_err) ||
            ctx1_err.last_error.find("device_event_synchronize") == std::string::npos ||
            ctx1_err.last_error.find("VK_TIMEOUT") == std::string::npos ||
            !ctx1_err.consume_for_checked_sync()) {
        return 42;
    }

    // 6. Sticky device_lost overrides recoverable state, preserves first lost cause,
    //    and propagates stickily to both existing and newly created contexts.
    dev_err.record_error("buffer_set_tensor", "first ErrorDeviceLost", true);
    dev_err.record_error("buffer_get_tensor", "secondary device lost noise", true);
    if (!dev_err.is_device_lost()) {
        return 43;
    }
    if (!dev_err.propagate_to(ctx1_obs, ctx1_err) || !ctx1_err.is_device_lost() ||
            ctx1_err.last_error.find("first ErrorDeviceLost") == std::string::npos ||
            !ctx1_err.consume_for_checked_sync() || !ctx1_err.is_device_lost()) {
        return 44;
    }
    vk_error_state post_lost_err;
    uint64_t post_lost_obs = dev_err.initial_observed_epoch();
    if (!dev_err.propagate_to(post_lost_obs, post_lost_err) || !post_lost_err.is_device_lost() ||
            !post_lost_err.consume_for_checked_sync()) {
        return 45;
    }

    // 7. Concurrent record_error + propagate_to race check (for ASan/UBSan/TSan).
    vk_device_error_state race_dev;
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        for (int i = 0; i < 200; ++i) {
            race_dev.record_error("buffer_set_tensor", "concurrent fault", false);
        }
        stop.store(true, std::memory_order_release);
    });
    std::thread reader([&] {
        vk_error_state local_err;
        uint64_t obs = race_dev.initial_observed_epoch();
        while (!stop.load(std::memory_order_acquire)) {
            if (race_dev.propagate_to(obs, local_err)) {
                (void) local_err.consume_for_checked_sync();
            }
        }
        if (race_dev.propagate_to(obs, local_err)) {
            (void) local_err.consume_for_checked_sync();
        }
    });
    writer.join();
    reader.join();

    return 0;
}

int main() {
    struct mock_device { bool async_use_transfer_queue = true; } device;
    struct mock_context {
        std::shared_ptr<int> compute_ctx = std::make_shared<int>(0);
        std::shared_ptr<int> transfer_ctx = std::make_shared<int>(0);
        mock_device * device = nullptr;
        struct { unsigned value = 7; } transfer_semaphore;
        unsigned transfer_semaphore_last_submitted = 7;
        bool submit_pending = false;
        int num_additional_fused_ops = 2;
        int fused_ops_write_mask = 3;
    } ctx;
    ctx.device = &device;
    ggml_vk_discard_pipeline_batch(ctx);
    if (ctx.compute_ctx || ctx.transfer_ctx || !ctx.submit_pending || ctx.transfer_semaphore_last_submitted >= 7 ||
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
    std::string logged_name;
    std::string logged_msg;
    for (int i = 0; i < 2; ++i) {
        try {
            ggml_vk_require_pipeline(mutex, p, [&] {
                p.shader_module = p.layout = &p;
                if (i == 0) {
                    throw std::runtime_error("simulated creation failure");
                }
            }, [&] {
                destroy();
                if (i == 1) {
                    // Throwing during cleanup must not abort/terminate.
                    throw std::runtime_error("simulated destroy failure");
                }
            }, [&](const std::string & name, const char * msg) {
                logged_name = name;
                logged_msg = msg ? msg : "";
            });
            return 1;
        } catch (const vk_pipeline_failure & e) {
            if (p.compiled || p.needed || p.layout || p.shader_module || p.pipeline || releases != i + 1) {
                return 2;
            }
            if (e.pipeline_name != "test" || logged_name != "test" || logged_msg.empty()) {
                return 6;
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
    if (!(p.compiled && p.pipeline == &p && builds == 1 && releases == 2)) {
        return 3;
    }

    int rc = test_error_state_and_recovery();
    if (rc != 0) {
        return rc;
    }
    return test_device_error_propagation();
}
