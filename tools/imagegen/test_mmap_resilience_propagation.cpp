// Host fault-injection test for PR #548 review items against patched sdcpp:
//   1. DSP mapping failure (HTP_STATUS_MMAP_FAILED) propagated through checked
//      synchronization (ggml_backend_synchronize_checked, ComputeWorkspace,
//      sd_backend_graph_compute_with_eval_callback, and real event-backed
//      parallel ggml_backend_sched — verifying failed event wait skips
//      ggml_backend_tensor_copy() and stale producer events are rejected).
//   2. Direct failing-module attribution (sd_exec_module_* / SdExecModuleScope
//      + finalize_generation_outcome) injecting the EXACT same HTP mapping
//      error during TE, the very first DiT call (before any preview: steps=0,
//      previews=0), and VAE (both pre-sampling encode and post-sampling decode),
//      proving ONLY TE is attributed to module=te.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-hexagon-wait.h"
#include "core/compute_workspace.h"
#include "core/ggml_extend_backend.h"
#include "core/util.h"
#include "image_policy.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg, ...) do {                                              \
    if (!(cond)) {                                                              \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__,     \
                     ##__VA_ARGS__);                                            \
        ++g_fail;                                                               \
    } else {                                                                    \
        ++g_pass;                                                               \
    }                                                                           \
} while (0)

struct MockDspState;

struct MockDspEvent {
    uint32_t       seq          = 0;
    uint64_t       recovery_gen = 0;
    MockDspState * owner        = nullptr;
};

struct MockDspState {
    bool     sync_ok                    = true;
    bool     enable_events              = false;
    bool     expose_checked_event_procs = true;
    bool     event_sync_ok              = true;
    bool     event_wait_ok              = true;
    bool     fail_sync_after_compute    = false;
    uint32_t fence_seq                  = 0;
    uint64_t recovery_gen               = 0;

    int compute_calls               = 0;
    int checked_syncs               = 0;
    int void_syncs                  = 0;
    int copy_set_calls              = 0;
    int event_records               = 0;
    int checked_event_syncs         = 0;
    int checked_event_waits         = 0;
    int stale_event_rejections      = 0;
    int cross_device_wait_submitted = 0;

    void reset_counters() {
        compute_calls               = 0;
        checked_syncs               = 0;
        void_syncs                  = 0;
        copy_set_calls              = 0;
        event_records               = 0;
        checked_event_syncs         = 0;
        checked_event_waits         = 0;
        stale_event_rejections      = 0;
        cross_device_wait_submitted = 0;
    }
};

static const char * mock_buft_name(ggml_backend_buffer_type_t) { return "MockHexAsync"; }
static void   mock_buf_free(ggml_backend_buffer_t buffer) { std::free(buffer->context); }
static void * mock_buf_get_base(ggml_backend_buffer_t buffer) { return buffer->context; }
static void   mock_buf_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (buffer && buffer->buft && buffer->buft->device && buffer->buft->device->context) {
        auto * st = static_cast<MockDspState *>(buffer->buft->device->context);
        ++st->copy_set_calls;
    }
    std::memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}
static void mock_buf_get_tensor(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}
static void mock_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    std::memset(buffer->context, value, buffer->size);
}

static ggml_backend_buffer_i g_mock_buf_i = {
    mock_buf_free, mock_buf_get_base, nullptr, nullptr,
    mock_buf_set_tensor, mock_buf_get_tensor, nullptr, nullptr, nullptr,
    mock_buf_clear, nullptr,
};

static ggml_backend_buffer_t mock_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t alloc_size = ((size > 0 ? size : 1) + 31u) & ~size_t(31u);
    void * mem = std::aligned_alloc(32, alloc_size);
    if (!mem) {
        return nullptr;
    }
    std::memset(mem, 0, alloc_size);
    return ggml_backend_buffer_init(buft, g_mock_buf_i, mem, size);
}
static size_t mock_buft_align(ggml_backend_buffer_type_t) { return 32; }
static bool   mock_buft_is_host(ggml_backend_buffer_type_t) { return false; }

static ggml_backend_buffer_type_i g_mock_buft_i = {
    mock_buft_name, mock_buft_alloc, nullptr, mock_buft_align,
    nullptr, nullptr, nullptr, mock_buft_is_host,
};
static ggml_backend_buffer_type g_mock_buft = { g_mock_buft_i, nullptr, nullptr };

static const char * mock_be_name(ggml_backend_t) { return "MockHexAsync"; }
static void mock_be_free(ggml_backend_t backend) { delete backend; }
static void mock_be_sync(ggml_backend_t backend) {
    auto * st = static_cast<MockDspState *>(backend->context);
    ++st->void_syncs;
}
static bool mock_be_sync_checked(ggml_backend_t backend) {
    auto * st = static_cast<MockDspState *>(backend->context);
    ++st->checked_syncs;
    return st->sync_ok;
}
static ggml_status mock_be_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto * st = static_cast<MockDspState *>(backend->context);
    ++st->compute_calls;
    if (st->fail_sync_after_compute) {
        // Simulate host delayed fastrpc_mmap succeeding (async submit returns
        // SUCCESS), while the DSP's second remap after defrag fails and returns
        // HTP_STATUS_MMAP_FAILED on synchronization.
        st->sync_ok       = false;
        st->event_sync_ok = false;
        return GGML_STATUS_SUCCESS;
    }
    if (st->sync_ok) {
        const int n_nodes = ggml_graph_n_nodes(graph);
        for (int i = 0; i < n_nodes; ++i) {
            ggml_tensor * n = ggml_graph_node(graph, i);
            if (n->op == GGML_OP_ADD && n->data != nullptr) {
                float * dst       = static_cast<float *>(n->data);
                const float * a   = static_cast<const float *>(n->src[0]->data);
                const float * b   = static_cast<const float *>(n->src[1]->data);
                for (int64_t k = 0; k < ggml_nelements(n); ++k) {
                    dst[k] = a[k] + b[k];
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}
static void mock_be_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * st = static_cast<MockDspState *>(backend->context);
    auto * ev = static_cast<MockDspEvent *>(event->context);
    ++st->event_records;
    ev->owner        = st;
    ev->recovery_gen = st->recovery_gen;
    if (!st->sync_ok) {
        ev->seq = 0;
        return;
    }
    if (++st->fence_seq == 0) {
        st->fence_seq = 1;
    }
    ev->seq = st->fence_seq;
}
static bool mock_be_event_wait_checked(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * st = static_cast<MockDspState *>(backend->context);
    auto * ev = static_cast<MockDspEvent *>(event->context);
    ++st->checked_event_waits;
    if (!st->event_wait_ok) {
        st->sync_ok = false;
        return false;
    }
    const bool     prod_err = ev->owner ? !ev->owner->sync_ok : false;
    const uint64_t prod_gen = ev->owner ? ev->owner->recovery_gen : 0;
    const auto     check    = ggml_hexagon_check_event_wait(
        ev->seq, !st->sync_ok, prod_err, ev->recovery_gen, prod_gen);
    if (check == ggml_hexagon_event_wait_status::noop_unrecorded) {
        return true;
    }
    if (check == ggml_hexagon_event_wait_status::stale_producer_event) {
        ++st->stale_event_rejections;
        st->sync_ok = false;
        return false;
    }
    if (check != ggml_hexagon_event_wait_status::ok) {
        st->sync_ok = false;
        return false;
    }
    ++st->cross_device_wait_submitted;
    return true;
}
static void mock_be_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    (void) mock_be_event_wait_checked(backend, event);
}

static ggml_guid_t mock_guid() {
    static ggml_guid g = { 0x54, 0x80, 0x04, 0x12, 0x11, 0x22, 0x33, 0x44,
                           0xaa, 0xbb, 0xcc, 0xdd, 0x01, 0x02, 0x03, 0x04 };
    return &g;
}

static ggml_backend_i g_mock_be_i = {
    mock_be_name, mock_be_free,
    nullptr, nullptr, nullptr, nullptr, nullptr,
    mock_be_sync,
    nullptr, nullptr, nullptr, nullptr,
    mock_be_graph_compute,
    mock_be_event_record, mock_be_event_wait,
    nullptr, nullptr,
};

static const char * mock_dev_name(ggml_backend_dev_t) { return "MockHexAsync0"; }
static const char * mock_dev_desc(ggml_backend_dev_t) { return "Mock Async Hexagon"; }
static void mock_dev_mem(ggml_backend_dev_t, size_t * free_b, size_t * total_b) {
    *free_b = *total_b = 512ULL * 1024 * 1024;
}
static enum ggml_backend_dev_type mock_dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}
static void mock_dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    auto * st = static_cast<MockDspState *>(dev->context);
    std::memset(props, 0, sizeof(*props));
    props->name        = mock_dev_name(dev);
    props->description = mock_dev_desc(dev);
    props->type        = mock_dev_type(dev);
    props->caps.async  = true;
    props->caps.events = st->enable_events;
    mock_dev_mem(dev, &props->memory_free, &props->memory_total);
}
static ggml_backend_t mock_dev_init(ggml_backend_dev_t dev, const char *) {
    return new ggml_backend{ mock_guid(), g_mock_be_i, dev, dev->context };
}
static ggml_backend_buffer_type_t mock_dev_buft(ggml_backend_dev_t) { return &g_mock_buft; }
static bool mock_dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return op->op == GGML_OP_ADD || op->op == GGML_OP_NONE;
}
static bool mock_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == &g_mock_buft;
}
static ggml_backend_event_t mock_dev_event_new(ggml_backend_dev_t dev) {
    auto * st = static_cast<MockDspState *>(dev->context);
    return new ggml_backend_event{ dev, new MockDspEvent{ 0, st->recovery_gen, st } };
}
static void mock_dev_event_free(ggml_backend_dev_t, ggml_backend_event_t event) {
    delete static_cast<MockDspEvent *>(event->context);
    delete event;
}
static bool mock_dev_event_sync_checked(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    auto * st = static_cast<MockDspState *>(dev->context);
    auto * ev = static_cast<MockDspEvent *>(event->context);
    ++st->checked_event_syncs;
    if (!st->sync_ok || !st->event_sync_ok) {
        st->sync_ok = false;
        return false;
    }
    if (ev->seq != 0 && ev->recovery_gen != st->recovery_gen) {
        ++st->stale_event_rejections;
        st->sync_ok = false;
        return false;
    }
    return true;
}
static void mock_dev_event_sync(ggml_backend_dev_t dev, ggml_backend_event_t) {
    auto * st = static_cast<MockDspState *>(dev->context);
    if (!st->event_sync_ok) {
        st->sync_ok = false;
    }
}

static ggml_backend_device_i g_mock_dev_i = {
    mock_dev_name, mock_dev_desc, mock_dev_mem, mock_dev_type, mock_dev_props,
    mock_dev_init, mock_dev_buft, nullptr, nullptr,
    mock_dev_supports_op, mock_dev_supports_buft, nullptr,
    mock_dev_event_new, mock_dev_event_free, mock_dev_event_sync,
};

static const char * mock_reg_name(ggml_backend_reg_t) { return "MockHexAsyncReg"; }
static size_t mock_reg_dev_count(ggml_backend_reg_t) { return 1; }
static ggml_backend_dev_t mock_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    return index == 0 ? static_cast<ggml_backend_dev_t>(reg->context) : nullptr;
}
static void * mock_reg_proc_addr(ggml_backend_reg_t reg, const char * name) {
    auto * dev = static_cast<ggml_backend_dev_t>(reg->context);
    auto * st  = static_cast<MockDspState *>(dev->context);
    if (std::strcmp(name, "ggml_backend_synchronize_checked") == 0) {
        return reinterpret_cast<void *>(mock_be_sync_checked);
    }
    if (st->expose_checked_event_procs) {
        if (std::strcmp(name, "ggml_backend_event_synchronize_checked") == 0) {
            return reinterpret_cast<void *>(mock_dev_event_sync_checked);
        }
        if (std::strcmp(name, "ggml_backend_event_wait_checked") == 0) {
            return reinterpret_cast<void *>(mock_be_event_wait_checked);
        }
    }
    return nullptr;
}

static ggml_backend_reg_i g_mock_reg_i = {
    mock_reg_name, mock_reg_dev_count, mock_reg_dev_get, mock_reg_proc_addr,
};

// Test 1: DSP second-map failure propagated through checked synchronization
//         (async submit returns SUCCESS; failure arrives during sync/event wait).
static void test_dsp_map_failure_checked_sync_propagation() {
    MockDspState state;
    ggml_backend_reg    reg{ GGML_BACKEND_API_VERSION, g_mock_reg_i, nullptr };
    ggml_backend_device dev{ g_mock_dev_i, &reg, &state };
    reg.context        = &dev;
    g_mock_buft.device = &dev;

    ggml_backend_t mock_be = ggml_backend_dev_init(&dev, nullptr);
    ggml_backend_t cpu_be  = sd_backend_cpu_init();
    CHECK(mock_be != nullptr && cpu_be != nullptr, "mock + cpu backends created");

    // 1a. Direct checked sync + eval_callback + ComputeWorkspace::synchronize_checked.
    {
        state = MockDspState{};
        state.fail_sync_after_compute = true;

        ggml_init_params gp = { 512 * 1024, nullptr, true };
        ggml_context * ctx  = ggml_init(gp);
        ggml_tensor * a     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
        ggml_tensor * b     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
        ggml_tensor * add   = ggml_add(ctx, a, b);
        ggml_cgraph * gf    = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, add);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, mock_be);
        CHECK(buf != nullptr, "1a buffer allocated");

        const ggml_status eval_st = sd_backend_graph_compute_with_eval_callback(mock_be, gf, nullptr, nullptr);
        CHECK(eval_st == GGML_STATUS_FAILED,
              "1a async DSP second-map failure propagates as GGML_STATUS_FAILED via checked sync (got %d)",
              (int) eval_st);
        CHECK(state.compute_calls == 1, "1a compute submitted asynchronously once");
        CHECK(state.checked_syncs >= 1, "1a checked_sync invoked (count=%d)", state.checked_syncs);
        CHECK(!sd_backend_synchronize_checked(mock_be), "1a sd_backend_synchronize_checked returns false");

        // Also test with non-null eval_callback: callback(ask=false) MUST NOT receive unwritten output.
        state.sync_ok = true;
        state.fail_sync_after_compute = true;
        state.reset_counters();
        int eval_post_calls = 0;
        auto post_cb = [](ggml_tensor *, bool ask, void * ud) -> bool {
            if (!ask) {
                ++(*static_cast<int *>(ud));
            }
            return true;
        };
        const ggml_status eval_cb_st = sd_backend_graph_compute_with_eval_callback(mock_be, gf, post_cb, &eval_post_calls);
        CHECK(eval_cb_st == GGML_STATUS_FAILED, "1a non-null eval_callback propagates GGML_STATUS_FAILED");
        CHECK(eval_post_calls == 0, "1a eval_callback(ask=false) skipped on failed checked sync");

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 1b. Event-backed parallel scheduler (caps.events=true):
    //     - Failed checked_event_sync on INPUT copy MUST skip copy & compute.
    //     - Stale producer event (recovery_gen bump) MUST be rejected before
    //       submitting cross-device wait or copying.
    {
        state = MockDspState{};
        state.enable_events              = true;
        state.expose_checked_event_procs = true;

        ggml_backend_t backends[2] = { mock_be, cpu_be };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, /*parallel=*/true, false);
        CHECK(sched != nullptr, "1b parallel scheduler created");

        ggml_init_params gp   = { 1024 * 1024, nullptr, true };
        ggml_context * ctx_in = ggml_init(gp);
        ggml_tensor * a       = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_tensor * b       = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_tensor * c       = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors_from_buft(
            ctx_in, ggml_backend_get_default_buffer_type(cpu_be));
        CHECK(in_buf != nullptr, "1b CPU input buffer allocated");

        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * mid  = ggml_sub(ctx, a, b);   // split 0 on CPU
        ggml_tensor * out  = ggml_add(ctx, mid, c); // split 1 on MockHexAsync
        ggml_set_output(out);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_sched_set_tensor_backend(sched, mid, cpu_be);
        ggml_backend_sched_set_tensor_backend(sched, out, mock_be);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf), "1b sched alloc ok");

        std::vector<float> va(16, 10.0f), vb(16, 4.0f), vc(16, 2.0f);
        ggml_backend_tensor_set(a, va.data(), 0, va.size() * sizeof(float));
        ggml_backend_tensor_set(b, vb.data(), 0, vb.size() * sizeof(float));
        ggml_backend_tensor_set(c, vc.data(), 0, vc.size() * sizeof(float));

        // Prime healthy run to record real event seq > 0.
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "1b healthy prime ok");
        CHECK(state.event_records > 0 && state.checked_event_syncs > 0 && state.copy_set_calls > 0,
              "1b healthy event callbacks exercised");

        // Inject DSP map failure on event_sync: copy & compute MUST be skipped.
        state.reset_counters();
        state.event_sync_ok = false;
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_FAILED,
              "1b failed event wait returns GGML_STATUS_FAILED");
        CHECK(state.checked_event_syncs > 0, "1b checked_event_sync called");
        CHECK(state.copy_set_calls == 0, "1b tensor copy skipped after failed event wait");
        CHECK(state.compute_calls == 0, "1b compute skipped after failed event wait");

        // Re-prime healthy and bump recovery_gen -> stale producer event rejected.
        state.sync_ok = true;
        state.event_sync_ok = true;
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "1b re-prime ok");
        state.reset_counters();
        ++state.recovery_gen;
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_FAILED,
              "1b stale producer event returns GGML_STATUS_FAILED");
        CHECK(state.stale_event_rejections > 0, "1b stale producer event rejected");
        CHECK(state.cross_device_wait_submitted == 0, "1b cross-device wait not submitted for stale event");
        CHECK(state.copy_set_calls == 0, "1b copy skipped for stale event");

        ggml_free(ctx);
        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx_in);
        ggml_backend_sched_free(sched);
    }

    // 1c. Multi-split non-event scheduler (MockHexAsync ADD -> CPU SUB):
    //     DSP second-map failure on split 0 MUST abort before CPU split 1 runs.
    {
        state = MockDspState{};
        state.enable_events           = false;
        state.fail_sync_after_compute = true;

        ggml_backend_t backends[2] = { mock_be, cpu_be };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, /*parallel=*/false, false);
        CHECK(sched != nullptr, "1c scheduler created");

        ggml_init_params gp = { 1024 * 1024, nullptr, true };
        ggml_context * ctx_m = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_1d(ctx_m, GGML_TYPE_F32, 16);
        ggml_tensor * b = ggml_new_tensor_1d(ctx_m, GGML_TYPE_F32, 16);
        ggml_backend_buffer_t buf_m = ggml_backend_alloc_ctx_tensors(ctx_m, mock_be);

        ggml_context * ctx_c = ggml_init(gp);
        ggml_tensor * c = ggml_new_tensor_1d(ctx_c, GGML_TYPE_F32, 16);
        ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, cpu_be);

        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * add = ggml_add(ctx, a, b);   // split 0 on MockHexAsync
        ggml_tensor * sub = ggml_sub(ctx, add, c); // split 1 on CPU consuming split 0
        ggml_set_output(sub);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, sub);
        ggml_backend_sched_set_tensor_backend(sched, add, mock_be);
        ggml_backend_sched_set_tensor_backend(sched, sub, cpu_be);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf), "1c sched alloc ok");

        std::vector<float> sentinel(16, 99.0f), out(16, 0.0f);
        ggml_backend_tensor_set(sub, sentinel.data(), 0, sentinel.size() * sizeof(float));

        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_FAILED,
              "1c split 0 DSP map failure propagates GGML_STATUS_FAILED before CPU split 1");
        ggml_backend_tensor_get(sub, out.data(), 0, out.size() * sizeof(float));
        CHECK(out[0] == 99.0f && out[15] == 99.0f,
              "1c CPU split 1 did not overwrite output with unwritten split 0 buffer (got %f)", out[0]);

        ggml_free(ctx);
        ggml_backend_buffer_free(buf_c);
        ggml_free(ctx_c);
        ggml_backend_buffer_free(buf_m);
        ggml_free(ctx_m);
        ggml_backend_sched_free(sched);
    }

    ggml_backend_free(cpu_be);
    ggml_backend_free(mock_be);
}

// Test 2: Direct module attribution across TE, first DiT call (before preview),
//         and VAE using the exact same HTP mapping error.
static void test_direct_failing_module_attribution_te_dit_vae() {
    const std::string kSameError =
        "ggml-hex: HTP0 dspcall : dsp-rsp MMAP-FAILED (DSP buffer mapping failed after defragmentation)";

    auto run_module_failure = [&](sd_exec_module_t mod, bool via_exception, int steps, int previews) {
        sd_exec_module_reset_failure();
        int decode_announcements = 0;
        if (via_exception) {
            try {
                SdExecModuleScope scope(mod);
                throw std::runtime_error(kSameError);
            } catch (const std::exception &) {
            }
        } else {
            SdExecModuleScope scope(mod);
            sd_exec_module_record_failure(mod);
        }
        const sd_exec_module_t failed = sd_exec_module_get_last_failure();
        return imagegen_policy::finalize_generation_outcome(
            /*generated=*/false,
            /*has_result=*/false,
            /*cancel_requested=*/false,
            kSameError,
            steps,
            previews,
            [&]() { ++decode_announcements; },
            sd_exec_module_name(failed));
    };

    // 2a. TE failure (steps=0, previews=0) -> module=te (return-empty & exception).
    for (bool via_exc : { false, true }) {
        const auto res = run_module_failure(SD_EXEC_MODULE_TE, via_exc, 0, 0);
        CHECK(!res.ok, "2a TE failed");
        CHECK(res.failing_module == "te", "2a TE failing_module == te (got %s)", res.failing_module.c_str());
        CHECK(imagegen_policy::extract_failing_module(res.error) == "te",
              "2a TE error tag == te (%s)", res.error.c_str());
    }

    // 2b. First DiT compute failure BEFORE first preview (steps=0, previews=0) -> module=dit.
    for (bool via_exc : { false, true }) {
        const auto res = run_module_failure(SD_EXEC_MODULE_DIT, via_exc, 0, 0);
        CHECK(!res.ok, "2b first DiT failed");
        CHECK(res.failing_module == "dit", "2b first DiT failing_module == dit (got %s)", res.failing_module.c_str());
        CHECK(imagegen_policy::extract_failing_module(res.error) == "dit",
              "2b first DiT error tag == dit even with steps=0, previews=0 (%s)", res.error.c_str());
    }

    // 2c. VAE failure (pre-sampling encode at steps=0, previews=0 AND post-sampling decode) -> module=vae.
    for (bool via_exc : { false, true }) {
        const auto res_pre  = run_module_failure(SD_EXEC_MODULE_VAE, via_exc, 0, 0);
        const auto res_post = run_module_failure(SD_EXEC_MODULE_VAE, via_exc, 8, 8);
        CHECK(imagegen_policy::extract_failing_module(res_pre.error) == "vae",
              "2c pre-sampling VAE encode tag == vae (%s)", res_pre.error.c_str());
        CHECK(imagegen_policy::extract_failing_module(res_post.error) == "vae",
              "2c post-sampling VAE decode tag == vae (%s)", res_post.error.c_str());
    }

    // 2d. First-failure latch: if TE fails, a subsequent outer cleanup does not overwrite it,
    //     and a fresh draw resets cleanly before DiT runs.
    {
        sd_exec_module_reset_failure();
        {
            SdExecModuleScope te_scope(SD_EXEC_MODULE_TE);
            CHECK(sd_exec_module_get_current() == SD_EXEC_MODULE_TE, "2d current == TE");
        }
        CHECK(sd_exec_module_get_current() == SD_EXEC_MODULE_UNKNOWN, "2d scope restored");
        CHECK(sd_exec_module_get_last_failure() == SD_EXEC_MODULE_UNKNOWN, "2d healthy TE left no failure");
        {
            SdExecModuleScope dit_scope(SD_EXEC_MODULE_DIT);
            CHECK(sd_exec_module_get_current() == SD_EXEC_MODULE_DIT, "2d current == DIT");
            sd_exec_module_record_failure(sd_exec_module_get_current());
        }
        CHECK(sd_exec_module_get_last_failure() == SD_EXEC_MODULE_DIT,
              "2d healthy TE followed by first-DiT failure attributes strictly to DIT");
    }
}

}  // namespace

int main() {
    test_dsp_map_failure_checked_sync_propagation();
    test_direct_failing_module_attribution_te_dit_vae();

    if (g_fail != 0) {
        std::fprintf(stderr, "test_mmap_resilience_propagation: %d passed, %d FAILED\n", g_pass, g_fail);
        return 1;
    }
    std::printf("test_mmap_resilience_propagation: all %d checks passed\n", g_pass);
    return 0;
}
