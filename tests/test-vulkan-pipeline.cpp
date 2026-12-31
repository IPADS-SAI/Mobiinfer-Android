#include "../ggml/src/ggml-vulkan/ggml-vulkan-pipeline.hpp"

#include <atomic>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef TEST_VULKAN_PIPELINE_CACHE
#include "ggml-cpp.h"
#include "ggml-vulkan.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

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

static_assert(ggml_vk_select_noncoopmat_matmul_tile(true, 16, 150, true, true, true) ==
                  ggml_vk_matmul_tile::medium,
              "ARM Mali narrow long-prefill shape uses medium tile");
static_assert(ggml_vk_select_noncoopmat_matmul_tile(true, 16, 32, true, true, true) ==
                  ggml_vk_matmul_tile::small,
              "ARM Mali short shape keeps small tile");
static_assert(!ggml_vk_use_medium_for_arm_mali_narrow_long_prefill(true, true, 16, 150),
              "coopmat2 keeps the existing selection");
static_assert(ggml_vk_select_noncoopmat_matmul_tile(false, 16, 150, true, true, true) ==
                  ggml_vk_matmul_tile::small,
              "non-ARM keeps the existing selection");

static_assert(ggml_vk_adreno_fast_mm_pad_n(8) == 8, "exact multiple of 8");
static_assert(ggml_vk_adreno_fast_mm_pad_n(9) == 16, "odd N pads up to 16");
static_assert(ggml_vk_adreno_fast_mm_pad_n(512) == 512, "prefill 512");
static_assert(ggml_vk_adreno_fast_mm_tier(16) == 0, "small N uses 4x16 tier");
static_assert(ggml_vk_adreno_fast_mm_tier(32) == 0, "N=32 stays in 4x16 tier");
static_assert(ggml_vk_adreno_fast_mm_tier(64) == 1, "N=64 uses 8x8 tier");
static_assert(ggml_vk_adreno_fast_mm_tier(512) == 2, "N=512 uses 16x8 tier");
static_assert(ggml_vk_adreno_fast_mm_eligible(
                  true, true, true, true, true, true, true,
                  4096, 512, 14336, 256, 1, 1, 1, 1, 4096,
                  33030144ULL, 29360128ULL, 1ULL << 30, 65535, 65535),
              "standard Q4_K prefill is eligible");
static_assert(ggml_vk_adreno_fast_mm_eligible(
                  true, true, true, true, true, true, true,
                  13, 17, 256, 256, 1, 1, 4, 2, 16,
                  1872ULL, 139264ULL, 1ULL << 30, 65535, 65535),
              "odd M/N with padded stride_d and batched broadcast is eligible");
static_assert(!ggml_vk_adreno_fast_mm_eligible(
                  true, true, true, true, true, true, true,
                  4096, 7, 14336, 256, 1, 1, 1, 1, 4096,
                  33030144ULL, 401408ULL, 1ULL << 30, 65535, 65535),
              "N < 8 falls back to standard path");
static_assert(!ggml_vk_adreno_fast_mm_eligible(
                  true, true, false, true, true, true, true,
                  4096, 512, 14336, 256, 1, 1, 1, 1, 4096,
                  33030144ULL, 29360128ULL, 1ULL << 30, 65535, 65535),
              "GGML_PREC_F32 falls back to fp32acc");
static_assert(!ggml_vk_adreno_fast_mm_eligible(
                  true, true, true, true, true, true, true,
                  4096, 512, 130, 4, 1, 1, 1, 1, 4096,
                  1064960ULL, 266240ULL, 1ULL << 30, 65535, 65535),
              "unaligned K for F16 falls back");
static_assert(!ggml_vk_adreno_fast_mm_eligible(
                  true, true, true, true, true, true, true,
                  4096, 512, 14336, 256, 1, 1, 1, 1, 4096,
                  33030144ULL, 29360128ULL, 1024ULL, 65535, 65535),
              "exceeding maxStorageBufferRange falls back cleanly");
static_assert(!ggml_vk_adreno_fast_mm_eligible(
                  true, true, true, true, true, false, true,
                  4096, 512, 14336, 256, 1, 1, 1, 1, 4096,
                  33030144ULL, 29360128ULL, 1ULL << 30, 65535, 65535),
              "non-contiguous src0 falls back cleanly");
static_assert(!ggml_vk_adreno_fast_mm_eligible(
                  true, true, true, true, true, true, true,
                  64, 16, 256, 256, 1, 1, 1, 1, 32,
                  9216ULL, 16384ULL, 1ULL << 30, 65535, 65535),
              "stride_d smaller than M is rejected");
static_assert(!ggml_vk_adreno_fast_mm_eligible(
                  true, true, true, true, true, true, true,
                  64, 16, 256, 256, 1, 1, 1, 1, (1ULL << 29),
                  9216ULL, 16384ULL, UINT64_MAX, 65535, 65535),
              "padded stride_d * N overflowing uint32_t is rejected");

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

    // 9. Non-std exception in sync_fn with unverified pending work must retire
    //    the context and skip cleanup_fn (never resetting an in-use command pool).
    rctx.error_state = vk_error_state{};
    rctx.submit_pending = true;
    cleanup_calls = secondary_calls = 0;
    ggml_vk_recover_graph_failure(
        rctx,
        [&] { throw 42; },
        [&] { ++cleanup_calls; },
        [&](const char *, bool lost) {
            ++secondary_calls;
            secondary_lost = lost;
        });
    if (secondary_calls != 1 || secondary_lost || !rctx.submit_pending ||
            !rctx.error_state.is_context_retired() || rctx.error_state.is_device_lost() ||
            cleanup_calls != 0) {
        return 22;
    }

    // 9b. When sync_fn established completion (cleared submit_pending) before
    //     rethrowing a non-device-lost error, cleanup_fn runs and context stays reusable.
    rctx.error_state = vk_error_state{};
    rctx.submit_pending = true;
    cleanup_calls = secondary_calls = 0;
    ggml_vk_recover_graph_failure(
        rctx,
        [&] {
            rctx.submit_pending = false;
            throw std::runtime_error("fence submit failed, waitIdle succeeded");
        },
        [&] { ++cleanup_calls; },
        [&](const char *, bool lost) {
            ++secondary_calls;
            secondary_lost = lost;
        });
    if (secondary_calls != 1 || secondary_lost || rctx.submit_pending ||
            rctx.error_state.is_context_retired() || cleanup_calls != 1) {
        return 24;
    }

    return 0;
}

static int test_event_record_tx() {
    struct mock_sem { uint64_t value = 0; };
    struct mock_vk_event {
        std::vector<int> events_free;
        std::vector<int> events_submitted;
        int event = 0;
        bool has_event = false;
        mock_sem tl_semaphore{};
    };

    int next_handle = 1;
    std::map<int, int> release_counts;
    auto create_handle = [&]() -> int {
        const int h = next_handle++;
        release_counts[h] = 0;
        return h;
    };
    auto destroy_handle = [&](int h) {
        ++release_counts[h];
    };
    auto free_event_obj = [&](mock_vk_event & ev) {
        for (int h : ev.events_free) {
            destroy_handle(h);
        }
        for (int h : ev.events_submitted) {
            destroy_handle(h);
        }
        if (ev.has_event) {
            destroy_handle(ev.event);
        }
        ev.events_free.clear();
        ev.events_submitted.clear();
        ev.has_event = false;
    };

    // 1. First record fails while growing signal_semaphores: no handle created,
    //    has_event stays false, timeline stays 0 (bounded wait == 0).
    {
        mock_vk_event ev;
        struct throwing_signal_vec {
            [[noreturn]] void reserve(size_t) { throw std::bad_alloc(); }
            void push_back(const mock_sem &) {}
            size_t size() const { return 0; }
        } sigs;
        bool threw = false;
        int created_before = next_handle;
        int published = 0;
        try {
            ggml_vk_record_event_tx(
                ev, sigs, create_handle, destroy_handle,
                [&](int, const mock_sem &) {},
                [&]() noexcept { ++published; });
        } catch (const std::bad_alloc &) {
            threw = true;
        }
        if (!threw || next_handle != created_before || ev.has_event ||
                ev.tl_semaphore.value != 0 || published != 0) {
            return 50;
        }
        free_event_obj(ev);
    }

    // 2. First record fails at submit after createEvent: new handle released once,
    //    has_event stays false, timeline stays 0 (never waits for missing producer).
    {
        mock_vk_event ev;
        std::vector<mock_sem> sigs;
        bool threw = false;
        int published = 0;
        try {
            ggml_vk_record_event_tx(
                ev, sigs, create_handle, destroy_handle,
                [&](int, const mock_sem & sig) {
                    sigs.push_back(sig);
                    throw vk_runtime_failure("submit failed", false, -1);
                },
                [&]() noexcept { ++published; });
        } catch (const vk_runtime_failure &) {
            threw = true;
        }
        if (!threw || ev.has_event || ev.tl_semaphore.value != 0 || published != 0) {
            return 51;
        }
        free_event_obj(ev);
    }

    // 3. Re-record: createEvent throws -> prior handle stays owned ONCE (never
    //    duplicated in events_submitted) and timeline stays at committed producer.
    //    Then submit throws (fresh handle), then re-record succeeds, sync recycles
    //    to events_free, then submit throws on reused handle -> reused handle stays
    //    in events_free, exact 1 release per handle at free.
    {
        mock_vk_event ev;
        std::vector<mock_sem> sigs;
        uint64_t producer_val = 0;
        int published = 0;

        // 3a. Initial successful record -> h1, tl=1.
        ggml_vk_record_event_tx(
            ev, sigs, create_handle, destroy_handle,
            [&](int, const mock_sem & sig) {
                sigs.push_back(sig);
                producer_val = sig.value;
            },
            [&]() noexcept { ++published; });
        if (!ev.has_event || ev.tl_semaphore.value != 1 || producer_val != 1 || published != 1) {
            return 52;
        }
        const int h1 = ev.event;

        // 3b. Re-record fails at createEvent -> h1 NOT duplicated, tl remains 1 == producer_val.
        bool threw = false;
        sigs.clear();
        try {
            ggml_vk_record_event_tx(
                ev, sigs,
                [&]() -> int { throw vk_runtime_failure("createEvent OOM", false, -1); },
                destroy_handle,
                [&](int, const mock_sem &) {},
                [&]() noexcept { ++published; });
        } catch (const vk_runtime_failure &) {
            threw = true;
        }
        if (!threw || !ev.has_event || ev.event != h1 || !ev.events_submitted.empty() ||
                ev.tl_semaphore.value != producer_val || published != 1) {
            return 53;
        }

        // 3c. Re-record fails at submit with new handle h2 -> h2 released immediately once,
        //     h1 remains solely in ev.event, tl remains 1 == producer_val.
        threw = false;
        sigs.clear();
        try {
            ggml_vk_record_event_tx(
                ev, sigs, create_handle, destroy_handle,
                [&](int, const mock_sem & sig) {
                    sigs.push_back(sig);
                    throw vk_runtime_failure("re-record submit failed", false, -1);
                },
                [&]() noexcept { ++published; });
        } catch (const vk_runtime_failure &) {
            threw = true;
        }
        if (!threw || !ev.has_event || ev.event != h1 || !ev.events_submitted.empty() ||
                ev.tl_semaphore.value != producer_val || published != 1) {
            return 54;
        }

        // 3d. Re-record succeeds -> h1 moves to events_submitted, h3 becomes active, tl=2.
        sigs.clear();
        ggml_vk_record_event_tx(
            ev, sigs, create_handle, destroy_handle,
            [&](int, const mock_sem & sig) {
                sigs.push_back(sig);
                producer_val = sig.value;
            },
            [&]() noexcept { ++published; });
        if (!ev.has_event || ev.events_submitted.size() != 1 || ev.events_submitted[0] != h1 ||
                ev.tl_semaphore.value != 2 || producer_val != 2 || published != 2) {
            return 55;
        }
        const int h3 = ev.event;

        // Simulate event_synchronize recycling events_submitted -> events_free.
        ev.events_free.insert(ev.events_free.end(), ev.events_submitted.begin(), ev.events_submitted.end());
        ev.events_submitted.clear();

        // 3e. Re-record reusing h1 from events_free fails at submit -> h1 stays in
        //     events_free (not leaked, not destroyed early), h3 stays active, tl == 2.
        threw = false;
        sigs.clear();
        try {
            ggml_vk_record_event_tx(
                ev, sigs, create_handle, destroy_handle,
                [&](int cand, const mock_sem & sig) {
                    if (cand != h1) {
                        throw std::logic_error("expected free-list reuse");
                    }
                    sigs.push_back(sig);
                    throw vk_runtime_failure("reused submit failed", false, -1);
                },
                [&]() noexcept { ++published; });
        } catch (const vk_runtime_failure &) {
            threw = true;
        }
        if (!threw || ev.event != h3 || ev.events_free.size() != 1 || ev.events_free[0] != h1 ||
                !ev.events_submitted.empty() || ev.tl_semaphore.value != producer_val ||
                release_counts[h1] != 0) {
            return 56;
        }

        free_event_obj(ev);
    }

    // Verify EVERY allocated handle across all sub-cases was released EXACTLY once.
    if (release_counts.empty()) {
        return 57;
    }
    for (const auto & kv : release_counts) {
        if (kv.second != 1) {
            return 58;
        }
    }
    return 0;
}

static int test_complete_pending_submit() {
    struct mock_sync_ctx {
        bool submit_pending = false;
        vk_error_state error_state;
    };
    auto is_lost = [](const std::exception & e) noexcept {
        const auto * rf = dynamic_cast<const vk_runtime_failure *>(&e);
        return rf != nullptr && rf->device_lost;
    };

    // 1. First submit outstanding; ONLY second completion-fence submit fails with
    //    non-DeviceLost; fallback waitIdle establishes completion -> submit_pending
    //    cleared, context NOT retired, original error still rethrown.
    {
        mock_sync_ctx c;
        c.submit_pending = true;
        int wait_idle_calls = 0;
        bool saw_fence_submitted = true;
        int retired_calls = 0;
        int lost_calls = 0;
        bool threw = false;
        try {
            ggml_vk_complete_pending_submit(
                c,
                [&] { throw vk_runtime_failure("2nd fence submit OOM", false, -1); },
                [&] {},
                [&](bool fence_submitted, bool & idle_lost) {
                    ++wait_idle_calls;
                    saw_fence_submitted = fence_submitted;
                    idle_lost = false;
                    return true;
                },
                is_lost,
                [&](const char *) { ++lost_calls; },
                [&](const char * detail) {
                    ++retired_calls;
                    c.error_state.retire_context("synchronize", detail);
                });
        } catch (const vk_runtime_failure &) {
            threw = true;
        }
        if (!threw || wait_idle_calls != 1 || saw_fence_submitted ||
                c.submit_pending || retired_calls != 0 || lost_calls != 0 ||
                c.error_state.is_context_retired()) {
            return 60;
        }
    }

    // 2. First submit outstanding; second submit fails AND fallback waitIdle fails
    //    (non-DeviceLost) -> context is RETIRED, submit_pending stays true (pool
    //    must NOT be reset), device is NOT falsely branded lost.
    {
        mock_sync_ctx c;
        c.submit_pending = true;
        int wait_idle_calls = 0;
        int retired_calls = 0;
        int lost_calls = 0;
        bool threw = false;
        try {
            ggml_vk_complete_pending_submit(
                c,
                [&] { throw vk_runtime_failure("2nd fence submit OOM", false, -1); },
                [&] {},
                [&](bool, bool & idle_lost) {
                    ++wait_idle_calls;
                    idle_lost = false;
                    return false;
                },
                is_lost,
                [&](const char *) { ++lost_calls; },
                [&](const char * detail) {
                    ++retired_calls;
                    c.error_state.retire_context("synchronize", detail);
                });
        } catch (const vk_runtime_failure &) {
            threw = true;
        }
        if (!threw || wait_idle_calls != 1 || !c.submit_pending ||
                retired_calls != 1 || lost_calls != 0 ||
                !c.error_state.is_context_retired() || c.error_state.is_device_lost() ||
                !c.error_state.consume_async_error() || !c.error_state.consume_for_checked_sync()) {
            return 61;
        }
        // Retired state stays sticky across clear_stale_sync_error().
        c.error_state.clear_stale_sync_error();
        if (!c.error_state.is_context_retired() || !c.error_state.is_unusable()) {
            return 62;
        }
    }

    // 3. Second submit succeeds (fence_submitted == true), wait_fence throws
    //    non-DeviceLost -> fallback waitIdle receives fence_submitted == true.
    {
        mock_sync_ctx c;
        c.submit_pending = true;
        bool saw_fence_submitted = false;
        bool threw = false;
        try {
            ggml_vk_complete_pending_submit(
                c,
                [&] {},
                [&] { throw vk_runtime_failure("getFenceStatus error", false, -1); },
                [&](bool fence_submitted, bool & idle_lost) {
                    saw_fence_submitted = fence_submitted;
                    idle_lost = false;
                    return true;
                },
                is_lost,
                [&](const char *) {},
                [&](const char * detail) { c.error_state.retire_context("synchronize", detail); });
        } catch (const vk_runtime_failure &) {
            threw = true;
        }
        if (!threw || !saw_fence_submitted || c.submit_pending || c.error_state.is_context_retired()) {
            return 63;
        }
    }

    // 4. DeviceLost on second submit skips fallback waitIdle and marks device_lost.
    {
        mock_sync_ctx c;
        c.submit_pending = true;
        int wait_idle_calls = 0;
        int lost_calls = 0;
        bool threw = false;
        try {
            ggml_vk_complete_pending_submit(
                c,
                [&] { throw vk_runtime_failure("ErrorDeviceLost", true, -4); },
                [&] {},
                [&](bool, bool &) {
                    ++wait_idle_calls;
                    return false;
                },
                is_lost,
                [&](const char * detail) {
                    ++lost_calls;
                    c.error_state.mark_device_lost("synchronize", detail);
                },
                [&](const char * detail) { c.error_state.retire_context("synchronize", detail); });
        } catch (const vk_runtime_failure &) {
            threw = true;
        }
        if (!threw || wait_idle_calls != 0 || lost_calls != 1 || c.submit_pending ||
                !c.error_state.is_device_lost()) {
            return 64;
        }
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

static int test_adreno_fast_mm_eligibility() {
    const uint64_t gib = 1ULL << 30;
    // Narrow M <= 32, long N > 32 (regression guard for narrow long-prefill shapes)
    if (!ggml_vk_adreno_fast_mm_eligible(
            true, true, true, true, true, true, true,
            16, 150, 256, 256, 1, 1, 1, 1, 16,
            2304ULL, 153600ULL, gib, 65535, 65535)) {
        return 70;
    }
    // Single-row M = 1, odd N = 9
    if (!ggml_vk_adreno_fast_mm_eligible(
            true, true, true, true, true, true, true,
            1, 9, 32, 32, 1, 1, 1, 1, 1,
            18ULL, 1152ULL, gib, 65535, 65535)) {
        return 71;
    }
    // Tier boundary checks
    if (ggml_vk_adreno_fast_mm_tier(8) != 0 ||
        ggml_vk_adreno_fast_mm_tier(32) != 0 ||
        ggml_vk_adreno_fast_mm_tier(33) != 1 ||
        ggml_vk_adreno_fast_mm_tier(64) != 1 ||
        ggml_vk_adreno_fast_mm_tier(65) != 2 ||
        ggml_vk_adreno_fast_mm_tier(2048) != 2) {
        return 72;
    }
    // N_pad alignment checks across odd/even values
    for (uint32_t n = 1; n <= 72; ++n) {
        const uint32_t padded = ggml_vk_adreno_fast_mm_pad_n(n);
        if (padded < n || (padded % 8u) != 0u || padded - n >= 8u) {
            return 73;
        }
    }
    // Reject disabled / no-fp16 / unsupported type / unsupported src1 / non-contiguous src1
    if (ggml_vk_adreno_fast_mm_eligible(false, true, true, true, true, true, true, 64, 64, 256, 256, 1, 1, 1, 1, 64, 9216, 65536, gib, 65535, 65535) ||
        ggml_vk_adreno_fast_mm_eligible(true, false, true, true, true, true, true, 64, 64, 256, 256, 1, 1, 1, 1, 64, 9216, 65536, gib, 65535, 65535) ||
        ggml_vk_adreno_fast_mm_eligible(true, true, true, false, true, true, true, 64, 64, 256, 256, 1, 1, 1, 1, 64, 9216, 65536, gib, 65535, 65535) ||
        ggml_vk_adreno_fast_mm_eligible(true, true, true, true, false, true, true, 64, 64, 256, 256, 1, 1, 1, 1, 64, 9216, 65536, gib, 65535, 65535) ||
        ggml_vk_adreno_fast_mm_eligible(true, true, true, true, true, true, false, 64, 64, 256, 256, 1, 1, 1, 1, 64, 9216, 65536, gib, 65535, 65535)) {
        return 74;
    }
    // Reject invalid batch broadcast divisibility
    if (ggml_vk_adreno_fast_mm_eligible(
            true, true, true, true, true, true, true,
            64, 64, 256, 256, 3, 1, 4, 1, 64,
            27648, 262144, gib, 65535, 65535)) {
        return 75;
    }
    // Reject 32-bit B_T index overflow and workgroup count overflow
    if (ggml_vk_adreno_fast_mm_eligible(
            true, true, true, true, true, true, true,
            64, 65536, 262144, 256, 1, 1, 2, 1, 64,
            9216, 65536, UINT64_MAX, 65535, 65535) ||
        ggml_vk_adreno_fast_mm_eligible(
            true, true, true, true, true, true, true,
            4096, 512, 14336, 256, 1, 1, 1, 1, 4096,
            33030144, 29360128, gib, 2, 65535)) {
        return 76;
    }
    // Reject padded stride_d 32-bit overflow (stride_d > UINT32_MAX, stride_d*N, stride_batch_d*batch, or D > max_range)
    if (ggml_vk_adreno_fast_mm_eligible(
            true, true, true, true, true, true, true,
            64, 16, 256, 256, 1, 1, 1, 1, (uint64_t)UINT32_MAX + 1ULL,
            9216, 16384, UINT64_MAX, 65535, 65535) ||
        ggml_vk_adreno_fast_mm_eligible(
            true, true, true, true, true, true, true,
            64, 16, 256, 256, 1, 1, 2, 1, (1ULL << 28),
            9216, 32768, UINT64_MAX, 65535, 65535) ||
        ggml_vk_adreno_fast_mm_eligible(
            true, true, true, true, true, true, true,
            64, 16, 256, 256, 1, 1, 1, 1, 1024,
            9216, 16384, 32768ULL, 65535, 65535)) {
        return 78;
    }
    // Reject src1 32-bit vec4 index overflow ((src1_span_bytes >> 3) > UINT32_MAX)
    if (ggml_vk_adreno_fast_mm_eligible(
            true, true, true, true, true, true, true,
            64, 16, 256, 256, 1, 1, 1, 1, 64,
            9216, (uint64_t(UINT32_MAX) + 1ULL) << 3u, UINT64_MAX, 65535, 65535)) {
        return 79;
    }
    // Verify accumulation mode selection across default, GGML_PREC_F32, and opt-in FP32 env override
    if (ggml_vk_adreno_fast_mm_select_mode(true,  false, false) != ggml_vk_adreno_fast_mm_mode::f16_acc ||
        ggml_vk_adreno_fast_mm_select_mode(true,  true,  false) != ggml_vk_adreno_fast_mm_mode::f16_acc ||
        ggml_vk_adreno_fast_mm_select_mode(true,  false, true)  != ggml_vk_adreno_fast_mm_mode::f32_acc ||
        ggml_vk_adreno_fast_mm_select_mode(true,  true,  true)  != ggml_vk_adreno_fast_mm_mode::f32_acc ||
        ggml_vk_adreno_fast_mm_select_mode(false, true,  false) != ggml_vk_adreno_fast_mm_mode::f32_acc ||
        ggml_vk_adreno_fast_mm_select_mode(false, true,  true)  != ggml_vk_adreno_fast_mm_mode::f32_acc ||
        ggml_vk_adreno_fast_mm_select_mode(false, false, false) != ggml_vk_adreno_fast_mm_mode::none ||
        ggml_vk_adreno_fast_mm_select_mode(false, false, true)  != ggml_vk_adreno_fast_mm_mode::none) {
        return 80;
    }
    return 0;
}

#ifdef TEST_VULKAN_PIPELINE_CACHE
namespace fs = std::filesystem;

static std::atomic<bool> cache_loaded{false};

static void record_cache_load(ggml_log_level level, const char * text, void *) {
    if (std::strstr(text, "loaded persistent pipeline cache")) {
        cache_loaded = true;
    }
    if (level >= GGML_LOG_LEVEL_WARN) {
        std::fputs(text, stderr);
    }
}

static fs::path find_cache_file(const fs::path & directory) {
    fs::path file;
    for (const auto & entry : fs::directory_iterator(directory)) {
        const auto name = entry.path().filename().string();
        if (name.find(".tmp.") != std::string::npos) {
            return {};
        }
        if (name.compare(0, 8, "vkpc-v1-") == 0 && entry.path().extension() == ".bin") {
            if (!file.empty()) {
                return {};
            }
            file = entry.path();
        }
    }
    return file;
}

static int pipeline_cache_child(const char * directory, const char * mode, bool warm) {
    if (setenv("GGML_VK_PIPELINE_CACHE_DIR", directory, 1) ||
            setenv("GGML_VK_PIPELINE_CACHE_BUILD", "test-build-1", 1)) {
        return 1;
    }
    // Device-type auto-selection deliberately skips software-only Vulkan ICDs.
    if (!getenv("GGML_VK_VISIBLE_DEVICES") && setenv("GGML_VK_VISIBLE_DEVICES", "0", 1)) {
        return 1;
    }
    ggml_log_set(record_cache_load, nullptr);
    if (std::strcmp(mode, "retry") == 0) {
        const std::string visible = getenv("GGML_VK_VISIBLE_DEVICES");
        if (setenv("GGML_VK_VISIBLE_DEVICES", "0,2147483647", 1) || ggml_backend_vk_reg() ||
                setenv("GGML_VK_VISIBLE_DEVICES", visible.c_str(), 1)) {
            return 1;
        }
    }

    // Each lane enters the production instance and logical-device init paths.
    std::array<ggml_backend_buffer_type_t, 4> types{};
    std::array<std::thread, types.size()> lanes;
    std::atomic<bool> start{false};
    for (size_t i = 0; i < lanes.size(); ++i) {
        lanes[i] = std::thread([&, i] {
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            types[i] = ggml_backend_vk_buffer_type(0);
        });
    }
    start.store(true, std::memory_order_release);
    for (auto & lane : lanes) {
        lane.join();
    }
    if (!types.front()) {
        const auto reg = ggml_backend_vk_reg();
        if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
            return getenv("GGML_VK_TEST_REQUIRE_DEVICE") ? 1 : 77;
        }
    }
    for (auto type : types) {
        if (!type || type != types.front()) {
            std::fputs("Concurrent Vulkan initialization did not publish one device\n", stderr);
            return 1;
        }
    }
    if (cache_loaded != warm) {
        std::fprintf(stderr, "Unexpected cache load for %s (expected warm=%d)\n", mode, warm);
        return 1;
    }
    if (std::strcmp(mode, "load") == 0 || std::strcmp(mode, "retry") == 0) {
        return 0;
    }

    // Force lazy compute pipeline creation through a real Vulkan dispatch.
    ggml_backend_ptr backend(ggml_backend_vk_init(0));
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * 2 + ggml_graph_overhead(), nullptr, true}));
    if (!backend || !ctx) {
        return 1;
    }
    auto * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 32);
    auto * y = ggml_add(ctx.get(), x, x);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (!buffer) {
        return 1;
    }
    std::array<float, 32> values;
    values.fill(3.0f);
    ggml_backend_tensor_set(x, values.data(), 0, sizeof(values));
    if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) {
        return 1;
    }
    ggml_backend_tensor_get(y, values.data(), 0, sizeof(values));
    if (std::any_of(values.begin(), values.end(), [](float v) { return v != 6.0f; })) {
        return 1;
    }

    if (std::strcmp(mode, "shutdown") == 0) {
        return 0;
    }
    if (std::strcmp(mode, "request") == 0) {
        auto flush = reinterpret_cast<void (*)()>(
            ggml_backend_reg_get_proc_address(ggml_backend_vk_reg(), "ggml_vk_pipeline_cache_request_flush"));
        if (!flush) {
            return 1;
        }
        flush();
    }
    for (int i = 0; i < 200; ++i) {
        if (!find_cache_file(directory).empty()) {
            return 0;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    std::fputs("Pipeline cache was not published while the device was live\n", stderr);
    return 1;
}

static int run_cache_child(const fs::path & directory, const char * mode, bool warm) {
    const char * args[] = {"test-vulkan-pipeline", "--cache-child", directory.c_str(), mode, warm ? "1" : "0", nullptr};
    std::array<char *, 6> argv{};
    std::transform(std::begin(args), std::end(args), argv.begin(), [](const char * arg) {
        return const_cast<char *>(arg);
    });
    pid_t pid;
    if (posix_spawn(&pid, "/proc/self/exe", nullptr, nullptr, argv.data(), environ) != 0) {
        return 1;
    }
    int status;
    pid_t waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    return waited == pid && WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

static std::vector<char> read_cache_file(const fs::path & file) {
    std::ifstream input(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

static void write_cache_file(const fs::path & file, const std::vector<char> & bytes) {
    std::ofstream output;
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.open(file, std::ios::binary);
    output.write(bytes.data(), bytes.size());
    output.close();
}

static int test_persistent_pipeline_cache() {
    auto pattern = (fs::temp_directory_path() / "ggml-vk-cache-XXXXXX").string();
    const char * temp = mkdtemp(pattern.data());
    if (!temp) {
        return 1;
    }
    struct temp_directory {
        fs::path path;
        ~temp_directory() { std::error_code ec; fs::remove_all(path, ec); }
    } directory{temp};

    const int cold = run_cache_child(directory.path, "request", false);
    if (cold != 0) {
        return cold;
    }
    const auto file = find_cache_file(directory.path);
    const auto original = read_cache_file(file);
    if (original.size() < 88 || std::string(original.data(), 8) != "GGVKPC01" ||
            run_cache_child(directory.path, "retry", true) != 0) {
        return 1;
    }

    // The fallback must let actual pipeline creation proceed and replace the bad
    // file at shutdown. A subsequent fresh process verifies the replacement.
    const auto recovered = [&] {
        return run_cache_child(directory.path, "shutdown", false) == 0 &&
               run_cache_child(directory.path, "load", true) == 0;
    };
    auto corrupted = original;
    corrupted[16] ^= 1;  // CRC32 only, leaving the Vulkan blob intact.
    write_cache_file(file, corrupted);
    if (!recovered()) {
        std::fputs("Corrupted cache did not recover\n", stderr);
        return 1;
    }
    // A correct CRC alone does not make a Vulkan header compatible.
    corrupted = original;
    corrupted[56] ^= 1;  // Vulkan header size
    uint32_t crc = 0xffffffffU;
    for (size_t i = 56; i < corrupted.size(); ++i) {
        crc ^= static_cast<uint8_t>(corrupted[i]);
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320U : 0);
        }
    }
    crc ^= 0xffffffffU;
    for (int byte = 0; byte < 4; ++byte) {
        corrupted[16 + byte] = static_cast<char>(crc >> (8 * byte));
    }
    write_cache_file(file, corrupted);
    if (!recovered()) {
        std::fputs("Incompatible Vulkan cache header did not recover\n", stderr);
        return 1;
    }
    fs::resize_file(file, original.size() - 1);
    if (!recovered()) {
        std::fputs("Truncated cache did not recover\n", stderr);
        return 1;
    }
    fs::resize_file(file, 64ull * 1024 * 1024 + 1);
    if (!recovered()) {
        std::fputs("Oversized cache did not recover\n", stderr);
        return 1;
    }
    const auto target = directory.path / "symlink-target";
    fs::rename(file, target);
    fs::create_symlink(target.filename(), file);
    const auto target_contents = read_cache_file(target);
    if (!recovered() || fs::is_symlink(file) || read_cache_file(target) != target_contents) {
        std::fputs("Symlink cache did not recover safely\n", stderr);
        return 1;
    }
    fs::remove(file);
    if (run_cache_child(directory.path, "debounce", false) != 0) {
        return 1;
    }
    std::puts("Vulkan cache passed cold, warm, corruption, truncation, size cap, symlink and concurrent init checks");
    return 0;
}
#endif

int main(int argc, char ** argv) {
#ifdef TEST_VULKAN_PIPELINE_CACHE
    if (argc == 5 && std::strcmp(argv[1], "--cache-child") == 0) {
        return pipeline_cache_child(argv[2], argv[3], argv[4][0] == '1');
    }
#else
    (void) argc;
    (void) argv;
#endif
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
    rc = test_device_error_propagation();
    if (rc != 0) {
        return rc;
    }
    rc = test_event_record_tx();
    if (rc != 0) {
        return rc;
    }
    rc = test_adreno_fast_mm_eligibility();
    if (rc != 0) {
        std::fprintf(stderr, "Adreno matrix multiply eligibility check failed (%d)\n", rc);
        return rc;
    }
    rc = test_complete_pending_submit();
#ifdef TEST_VULKAN_PIPELINE_CACHE
    if (rc == 0) {
        return test_persistent_pipeline_cache();
    }
#endif
    return rc;
}
