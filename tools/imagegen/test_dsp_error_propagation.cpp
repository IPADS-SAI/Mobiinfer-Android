// Host fault-injection test for patched sdcpp checked-sync, event-backed
// scheduler wait error propagation, and pre-clamp raw VAE finite checks
// (GitHub #436 DSP timeout, checked-sync, and pre-clamp VAE guard).
//
// Proves:
//   1. Direct checked sync helper & single-backend ComputeWorkspace propagate
//      DSP timeout/error failures cleanly.
//   2. Non-event multi-split scheduler (MockAsync -> CPU) aborts BEFORE CPU
//      consumes unwritten output, both with and without eval_callback, and
//      single-split async sync failures return GGML_STATUS_FAILED.
//   3. Event-backed parallel scheduler (caps.events = true, real event
//      callbacks):
//      3a. GGML_TENSOR_FLAG_INPUT host event_synchronize failure skips
//          ggml_backend_tensor_copy() and returns GGML_STATUS_FAILED.
//      3b. Non-input cross-backend sync-copy path: host event_synchronize
//          failure skips ggml_backend_tensor_copy() and returns
//          GGML_STATUS_FAILED.
//      3c. Device-side event_wait rejects stale producer events (recovery_gen
//          mismatch) BEFORE submitting a cross-device wait or copying, and
//          returns GGML_STATUS_FAILED.
//      3d. Zero-input split switch (MockAsync -> CPU) propagates event wait
//          failure and skips the downstream CPU split.
//      3e. Void-event-only backend (without checked_event_* procs, falling
//          back to checked_sync) also skips the copy and propagates
//          GGML_STATUS_FAILED.
//   4. Pre-clamp raw VAE finite check (direct + tiled return paths):
//      4a. Exact #547 OnePlus 13 repro (512x512x3 raw NaN + 511 blue -1.0f)
//          clamps via scale_tensor_to_0_1() to 261,633 white + 511 yellow
//          finite pixels that would bypass post-decode checks, yet
//          VAE::decode() rejects it BEFORE scaling on BOTH direct and tiled
//          paths (aborting tiled decode on the very first bad tile).
//      4b. Tiled decode rejects +Inf on a later tile immediately before
//          finishing remaining tiles.
//      4c. Legitimate near-uniform 512x512 images pass BOTH direct and tiled
//          VAE::decode() and pass validate_generated_image().

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-hexagon-wait.h"
#include "core/compute_workspace.h"
#include "core/ggml_extend_backend.h"
#include "core/probe/backend_probe.h"
#include "model/vae/vae.hpp"
#include "image_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

// Batches k through k+3 have already been submitted when k fails.
struct MockDspResponses {
    struct Response {
        uint64_t seq;
    };

    uint64_t retired = 6;
    uint64_t now_ms = 0;
    int reads = 0;
    bool empty_once = false;
    bool nonfatal_error = false;
    bool fatal_error = false;
    bool inject_fatal = false;

    ggml_hexagon_drain_result drain(bool all, bool nonblocking = false) {
        return ggml_hexagon_drain_opbatch_responses<Response, int>(
            all, /*want_spin=*/false, {},
            [&]() { return retired < 10; },
            [&]() { return fatal_error; },
            [&](bool blocking, uint32_t *, uint32_t * buffers, int *,
                uint32_t size, uint32_t * response_size, Response * rsp) {
                ++reads;
                CHECK(blocking != nonblocking, "DSP response read uses the requested blocking mode");
                if (empty_once) {
                    empty_once = false;
                    return static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK);
                }
                *buffers = 1;
                *response_size = size;
                rsp->seq = retired + 1;
                return 0;
            },
            [&]() { return retired + 1; },
            [&](const Response & rsp, int) {
                retired = rsp.seq;
                if (rsp.seq == 7) {
                    nonfatal_error = !inject_fatal;
                    fatal_error = inject_fatal;
                }
            },
            [&]() { return now_ms; },
            nonblocking);
    }
};

static void test_dsp_response_drain_and_fence_wait() {
    MockDspResponses queue;
    const auto drained = queue.drain(/*all=*/true);
    CHECK(queue.nonfatal_error && !queue.fatal_error, "batch k publishes a recoverable error");
    CHECK(drained.status == ggml_hexagon_drain_status::OK && drained.packets_drained == 4 &&
          queue.retired == 10 && queue.reads == 4, "full drain retires batches k through k+3 after the error");

    queue = {};
    queue.inject_fatal = true;
    const auto fatal_drain = queue.drain(/*all=*/true);
    CHECK(fatal_drain.status == ggml_hexagon_drain_status::FATAL_SESSION &&
          fatal_drain.packets_drained == 1 && queue.retired == 7 && queue.reads == 1,
          "fatal state stops the drain before reading batch k+1");

    queue = {};
    queue.empty_once = true;
    ggml_hexagon_wait_policy policy{};
    policy.spin_check_stride = 1;
    int pauses = 0;
    const auto wait = ggml_hexagon_wait_for_fence(
        policy,
        [&]() { return queue.nonfatal_error || queue.fatal_error; },
        []() { return false; }, // The failed DSP batch never signals its fence.
        [&]() { queue.drain(/*all=*/false, /*nonblocking=*/true); },
        [&](bool) {
            ++pauses;
            // Model a deschedule up to the deadline. A response on the
            // next poll must surface before the watchdog can report 0xc.
            queue.now_ms = policy.wait_timeout_ms;
        },
        [&]() { return queue.now_ms; });
    CHECK(wait == ggml_hexagon_fence_wait_status::SESSION_ERROR &&
          queue.nonfatal_error && !queue.fatal_error, "fence wait surfaces the op error instead of timing out");
    CHECK(pauses == 1 && queue.reads == 2 && queue.retired == 7,
          "the first available error exits the fence wait without waiting for later batches");
    const auto remaining = queue.drain(/*all=*/true);
    CHECK(remaining.status == ggml_hexagon_drain_status::OK && remaining.packets_drained == 3 &&
          queue.retired == 10, "full drain retires outstanding batches after the fence wait returns");
}

struct MockAsyncState;

struct MockAsyncEvent {
    uint32_t         seq          = 0;
    uint64_t         recovery_gen = 0;
    MockAsyncState * owner        = nullptr;
};

struct MockAsyncState {
    bool     sync_ok                    = true;
    bool     fail_sync_once             = false;
    bool     enable_events              = false;
    bool     expose_checked_event_procs = true;
    bool     event_sync_ok              = true;
    bool     event_wait_ok              = true;
    bool     void_event_sync_sets_err   = false;
    bool     fail_event_sync_after_comp = false;
    bool     enable_cpy_tensor_async    = false;
    bool     support_sub                = false;
    ggml_backend_buffer_type * buft     = nullptr;
    uint32_t fence_seq                  = 0;
    uint64_t recovery_gen               = 0;

    int compute_calls               = 0;
    int checked_syncs               = 0;
    int void_syncs                  = 0;
    int copy_set_calls              = 0;
    int cpy_async_calls             = 0;
    int cpy_async_rejected          = 0;
    int event_records               = 0;
    int void_event_syncs            = 0;
    int checked_event_syncs         = 0;
    int void_event_waits            = 0;
    int checked_event_waits         = 0;
    int stale_event_rejections      = 0;
    int cross_device_wait_submitted = 0;

    void reset_counters() {
        compute_calls               = 0;
        checked_syncs               = 0;
        void_syncs                  = 0;
        copy_set_calls              = 0;
        cpy_async_calls             = 0;
        cpy_async_rejected          = 0;
        event_records               = 0;
        void_event_syncs            = 0;
        checked_event_syncs         = 0;
        void_event_waits            = 0;
        checked_event_waits         = 0;
        stale_event_rejections      = 0;
        cross_device_wait_submitted = 0;
    }
};

static const char * mock_buft_name(ggml_backend_buffer_type_t) { return "MockAsync"; }

static void mock_buf_free(ggml_backend_buffer_t buffer) {
    std::free(buffer->context);
}
static void * mock_buf_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}
static void mock_buf_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (buffer && buffer->buft && buffer->buft->device && buffer->buft->device->context) {
        auto * st = static_cast<MockAsyncState *>(buffer->buft->device->context);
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
    /* .free_buffer     = */ mock_buf_free,
    /* .get_base        = */ mock_buf_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ nullptr,
    /* .set_tensor      = */ mock_buf_set_tensor,
    /* .get_tensor      = */ mock_buf_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ mock_buf_clear,
    /* .reset           = */ nullptr,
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
    /* .get_name         = */ mock_buft_name,
    /* .alloc_buffer     = */ mock_buft_alloc,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ mock_buft_align,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ nullptr,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ mock_buft_is_host,
};

static ggml_backend_buffer_type g_mock_buft = {
    /* .iface   = */ g_mock_buft_i,
    /* .device  = */ nullptr,
    /* .context = */ nullptr,
};

static const char * mock_be_name(ggml_backend_t) { return "MockAsync"; }
static void mock_be_free(ggml_backend_t backend) { delete backend; }
static void mock_be_sync(ggml_backend_t backend) {
    auto * st = static_cast<MockAsyncState *>(backend->context);
    ++st->void_syncs;
}
static bool mock_be_sync_checked(ggml_backend_t backend) {
    auto * st = static_cast<MockAsyncState *>(backend->context);
    ++st->checked_syncs;
    if (st->fail_sync_once) {
        st->fail_sync_once = false;
        return false;
    }
    return st->sync_ok;
}
static ggml_status mock_be_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto * st = static_cast<MockAsyncState *>(backend->context);
    ++st->compute_calls;
    if (st->sync_ok) {
        // Fill output with non-zero sentinel only when healthy.
        const int n_nodes = ggml_graph_n_nodes(graph);
        for (int i = 0; i < n_nodes; ++i) {
            ggml_tensor * n = ggml_graph_node(graph, i);
            if ((n->op == GGML_OP_ADD || n->op == GGML_OP_SUB) && n->data != nullptr) {
                float * dst = static_cast<float *>(n->data);
                const float * a = static_cast<const float *>(n->src[0]->data);
                const float * b = static_cast<const float *>(n->src[1]->data);
                for (int64_t k = 0; k < ggml_nelements(n); ++k) {
                    dst[k] = (n->op == GGML_OP_ADD) ? (a[k] + b[k]) : (a[k] - b[k]);
                }
            }
        }
    }
    if (st->fail_event_sync_after_comp) {
        st->event_sync_ok = false;
    }
    // Intentionally return GGML_STATUS_SUCCESS asynchronously (like Hexagon enqueue_op).
    return GGML_STATUS_SUCCESS;
}

static void mock_be_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * st = static_cast<MockAsyncState *>(backend->context);
    auto * ev = static_cast<MockAsyncEvent *>(event->context);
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
    auto * st = static_cast<MockAsyncState *>(backend->context);
    auto * ev = static_cast<MockAsyncEvent *>(event->context);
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
    auto * st = static_cast<MockAsyncState *>(backend->context);
    ++st->void_event_waits;
    (void) mock_be_event_wait_checked(backend, event);
}

static ggml_guid_t mock_guid() {
    static ggml_guid g = { 0x42, 0x21, 0x0c, 0x00, 0xaa, 0xbb, 0xcc, 0xdd,
                           0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80 };
    return &g;
}

static bool mock_be_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst,
                                     const ggml_tensor * src, ggml_tensor * dst) {
    if (!backend_src || !backend_dst ||
        !ggml_guid_matches(backend_src->guid, mock_guid()) ||
        !ggml_guid_matches(backend_dst->guid, mock_guid())) {
        return false;
    }
    auto * src_st = static_cast<MockAsyncState *>(backend_src->context);
    auto * dst_st = static_cast<MockAsyncState *>(backend_dst->context);
    if (!dst_st->enable_cpy_tensor_async) {
        return false;
    }
    // Mirror ggml_backend_hexagon_cpy_tensor_async(): refuse async copy when either
    // session is in error so the scheduler falls back to checked sync and aborts.
    if (!src_st->sync_ok || !dst_st->sync_ok) {
        ++dst_st->cpy_async_rejected;
        return false;
    }
    ++dst_st->cpy_async_calls;
    std::memcpy(dst->data, src->data, ggml_nbytes(src));
    return true;
}

static ggml_backend_i g_mock_be_i = {
    /* .get_name             = */ mock_be_name,
    /* .free                 = */ mock_be_free,
    /* .set_tensor_async     = */ nullptr,
    /* .get_tensor_async     = */ nullptr,
    /* .set_tensor_2d_async  = */ nullptr,
    /* .get_tensor_2d_async  = */ nullptr,
    /* .cpy_tensor_async     = */ mock_be_cpy_tensor_async,
    /* .synchronize          = */ mock_be_sync,
    /* .graph_plan_create    = */ nullptr,
    /* .graph_plan_free      = */ nullptr,
    /* .graph_plan_update    = */ nullptr,
    /* .graph_plan_compute   = */ nullptr,
    /* .graph_compute        = */ mock_be_graph_compute,
    /* .event_record         = */ mock_be_event_record,
    /* .event_wait           = */ mock_be_event_wait,
    /* .graph_optimize       = */ nullptr,
    /* .graph_alloc_deps     = */ nullptr,
};

static const char * mock_dev_name(ggml_backend_dev_t) { return "MockAsync0"; }
static const char * mock_dev_desc(ggml_backend_dev_t) { return "Mock Async Accelerator"; }
static void mock_dev_mem(ggml_backend_dev_t, size_t * free_b, size_t * total_b) {
    *free_b = *total_b = 512ULL * 1024 * 1024;
}
static enum ggml_backend_dev_type mock_dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}
static void mock_dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    auto * st = static_cast<MockAsyncState *>(dev->context);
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
static ggml_backend_buffer_type_t mock_dev_buft(ggml_backend_dev_t dev) {
    auto * st = static_cast<MockAsyncState *>(dev->context);
    return (st && st->buft) ? st->buft : &g_mock_buft;
}
static bool mock_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    auto * st = static_cast<MockAsyncState *>(dev->context);
    if (st && st->support_sub) {
        return op->op == GGML_OP_SUB || op->op == GGML_OP_NONE;
    }
    // Support ADD only so SUB forces a split onto CPU (or a peer async backend).
    return op->op == GGML_OP_ADD || op->op == GGML_OP_NONE;
}
static bool mock_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == mock_dev_buft(dev);
}
static ggml_backend_event_t mock_dev_event_new(ggml_backend_dev_t dev) {
    auto * st = static_cast<MockAsyncState *>(dev->context);
    auto * ev = new MockAsyncEvent{ 0, st->recovery_gen, st };
    return new ggml_backend_event{ dev, ev };
}
static void mock_dev_event_free(ggml_backend_dev_t, ggml_backend_event_t event) {
    delete static_cast<MockAsyncEvent *>(event->context);
    delete event;
}
static bool mock_dev_event_sync_checked(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    auto * st = static_cast<MockAsyncState *>(dev->context);
    auto * ev = static_cast<MockAsyncEvent *>(event->context);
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
    auto * st = static_cast<MockAsyncState *>(dev->context);
    ++st->void_event_syncs;
    if (st->void_event_sync_sets_err || !st->event_sync_ok) {
        st->sync_ok = false;
    }
}

static ggml_backend_device_i g_mock_dev_i = {
    /* .get_name             = */ mock_dev_name,
    /* .get_description      = */ mock_dev_desc,
    /* .get_memory           = */ mock_dev_mem,
    /* .get_type             = */ mock_dev_type,
    /* .get_props            = */ mock_dev_props,
    /* .init_backend         = */ mock_dev_init,
    /* .get_buffer_type      = */ mock_dev_buft,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ mock_dev_supports_op,
    /* .supports_buft        = */ mock_dev_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ mock_dev_event_new,
    /* .event_free           = */ mock_dev_event_free,
    /* .event_synchronize    = */ mock_dev_event_sync,
};

static const char * mock_reg_name(ggml_backend_reg_t) { return "MockAsyncReg"; }
static size_t mock_reg_dev_count(ggml_backend_reg_t) { return 1; }
static ggml_backend_dev_t mock_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    return index == 0 ? static_cast<ggml_backend_dev_t>(reg->context) : nullptr;
}
static void * mock_reg_proc_addr(ggml_backend_reg_t reg, const char * name) {
    auto * dev = static_cast<ggml_backend_dev_t>(reg->context);
    auto * st  = static_cast<MockAsyncState *>(dev->context);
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
    /* .get_name         = */ mock_reg_name,
    /* .get_device_count = */ mock_reg_dev_count,
    /* .get_device       = */ mock_reg_dev_get,
    /* .get_proc_address = */ mock_reg_proc_addr,
};

struct EvalProbe {
    int cpu_sub_seen = 0;
};

static bool eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * probe = static_cast<EvalProbe *>(user_data);
    if (ask) {
        return true;
    }
    if (t->op == GGML_OP_SUB) {
        ++probe->cpu_sub_seen;
    }
    return true;
}

// Synthetic VAE exercising VAE::decode() direct + tiled pre-clamp finite checks.
struct MockRawVAE : public VAE {
    enum class Mode {
        CleanNearUniform,
        MixedNanAndFinite547,
        PosInfOnSecondTile,
    };

    Mode mode          = Mode::CleanNearUniform;
    int  compute_calls = 0;

    MockRawVAE(ggml_backend_t backend, Mode m)
        : VAE(VERSION_SD1, backend), mode(m) {}

    static void apply_scale_to_0_1_for_test(sd::Tensor<float> * t) {
        scale_tensor_to_0_1(t);
    }

    int get_encoder_output_channels(int input_channels) override {
        return input_channels;
    }

    sd::Tensor<float> _compute(const int, const sd::Tensor<float> & z, bool) override {
        ++compute_calls;
        const int64_t scale = get_scale_factor();
        const int64_t out_w = z.shape()[0] * scale;
        const int64_t out_h = z.shape()[1] * scale;
        sd::Tensor<float> out({ out_w, out_h, 3, 1 });
        float * data = out.data();
        const int64_t plane = out_w * out_h;

        if (mode == Mode::CleanNearUniform) {
            // Raw [-1, 1] values mapping to ~240 across almost the whole image,
            // with 511 pixels on the last row differing by ~1 LSB (blue=239).
            std::fill_n(data, out.numel(), 0.88235294f);
            const int64_t count = std::min<int64_t>(511, out_w);
            const int64_t row_off = 2 * plane + (out_h - 1) * out_w;
            for (int64_t x = 0; x < count; ++x) {
                data[row_off + x] = 0.87450980f;
            }
            return out;
        }

        if (mode == Mode::MixedNanAndFinite547) {
            // Exact #547 OnePlus 13 corruption pattern: mostly NaN across RGB,
            // plus 511 finite -1.0f blue samples on the last row. After
            // scale_tensor_to_0_1() clamps NaN->1.0, this becomes 261,633 white
            // + 511 yellow pixels (all finite, non-constant).
            std::fill_n(data, out.numel(), std::numeric_limits<float>::quiet_NaN());
            const int64_t count = std::min<int64_t>(511, out_w);
            const int64_t row_off = 2 * plane + (out_h - 1) * out_w;
            for (int64_t x = 0; x < count; ++x) {
                data[row_off + x] = -1.0f;
            }
            return out;
        }

        // PosInfOnSecondTile: tile 1 is valid finite, tile 2 injects +Inf.
        std::fill_n(data, out.numel(), 0.25f);
        if (compute_calls == 2) {
            data[plane + 7] = std::numeric_limits<float>::infinity();
        }
        return out;
    }

    sd::Tensor<float> vae_output_to_latents(const sd::Tensor<float> & v, std::shared_ptr<RNG>) override { return v; }
    sd::Tensor<float> diffusion_to_vae_latents(const sd::Tensor<float> & l) override { return l; }
    sd::Tensor<float> vae_to_diffusion_latents(const sd::Tensor<float> & l) override { return l; }
    void get_param_tensors(std::map<std::string, ggml_tensor *> &) override {}
    std::string get_desc() override { return "mock_raw_vae"; }
};

static std::vector<uint8_t> sd_tensor_0_1_to_rgb_u8(const sd::Tensor<float> & t) {
    const int64_t w     = t.shape()[0];
    const int64_t h     = t.shape()[1];
    const int64_t plane = w * h;
    const float * src   = t.data();
    std::vector<uint8_t> rgb(static_cast<size_t>(w * h * 3));
    for (int64_t y = 0; y < h; ++y) {
        for (int64_t x = 0; x < w; ++x) {
            const int64_t idx = y * w + x;
            for (int c = 0; c < 3; ++c) {
                const float v = std::max(0.0f, std::min(1.0f, src[c * plane + idx]));
                rgb[static_cast<size_t>(idx * 3 + c)] = static_cast<uint8_t>(std::lround(v * 255.0f));
            }
        }
    }
    return rgb;
}

static void test_event_backed_scheduler(ggml_backend_t mock_be, ggml_backend_t cpu_be, MockAsyncState & state) {
    // 4a. Event-backed parallel scheduler: GGML_TENSOR_FLAG_INPUT host wait
    //     failure MUST skip ggml_backend_tensor_copy() and return FAILED.
    {
        state = MockAsyncState{};
        state.enable_events              = true;
        state.expose_checked_event_procs = true;

        ggml_backend_t backends[2] = { mock_be, cpu_be };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, /*parallel=*/true, false);
        CHECK(sched != nullptr, "event-backed parallel scheduler created (4a)");

        ggml_init_params gp = { 1024 * 1024, nullptr, true };
        ggml_context * ctx_in = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_tensor * b = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_set_input(a);
        ggml_set_input(b);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, cpu_be);
        CHECK(in_buf != nullptr, "4a CPU input buffer allocated");

        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * add = ggml_add(ctx, a, b);
        ggml_set_output(add);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, add);

        ggml_backend_sched_set_tensor_backend(sched, a, cpu_be);
        ggml_backend_sched_set_tensor_backend(sched, b, cpu_be);
        ggml_backend_sched_set_tensor_backend(sched, add, mock_be);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf), "4a sched alloc succeeded");

        std::vector<float> va(16, 2.0f), vb(16, 5.0f), vout(16, 0.0f);
        ggml_backend_tensor_set(a, va.data(), 0, va.size() * sizeof(float));
        ggml_backend_tensor_set(b, vb.data(), 0, vb.size() * sizeof(float));

        // Prime healthy event recording on copy slot 0.
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
              "4a healthy event-backed input-copy compute succeeds");
        CHECK(state.event_records > 0, "4a event_record invoked (records=%d)", state.event_records);
        CHECK(state.checked_event_syncs > 0, "4a checked_event_sync invoked (syncs=%d)", state.checked_event_syncs);
        CHECK(state.copy_set_calls > 0, "4a healthy compute performed input copies (calls=%d)", state.copy_set_calls);
        ggml_backend_tensor_get(add, vout.data(), 0, vout.size() * sizeof(float));
        CHECK(vout[0] == 7.0f && vout[15] == 7.0f, "4a healthy output == 7.0f");

        // Now fail checked_event_sync (simulating Hexagon wait error on INPUT copy).
        state.reset_counters();
        state.event_sync_ok = false;
        const ggml_status fail_st = ggml_backend_sched_graph_compute(sched, gf);
        CHECK(fail_st == GGML_STATUS_FAILED,
              "4a failed event wait on GGML_TENSOR_FLAG_INPUT returns GGML_STATUS_FAILED (got %d)", (int) fail_st);
        CHECK(state.checked_event_syncs > 0,
              "4a checked_event_sync was called (count=%d)", state.checked_event_syncs);
        CHECK(state.copy_set_calls == 0,
              "4a copy MUST be skipped after failed event wait (copy_set_calls=%d)", state.copy_set_calls);
        CHECK(state.compute_calls == 0,
              "4a MockAsync compute MUST NOT run after failed input wait (compute_calls=%d)", state.compute_calls);

        ggml_free(ctx);
        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx_in);
        ggml_backend_sched_free(sched);
    }

    // 4b & 4c. Event-backed parallel scheduler: non-input cross-backend copy
    //          (CPU SUB -> MockAsync ADD):
    //          4b: checked_event_sync failure skips sync-copy & returns FAILED.
    //          4c: stale producer event (recovery_gen bump) is rejected by
    //              event_wait BEFORE cross-device wait / copy & returns FAILED.
    {
        state = MockAsyncState{};
        state.enable_events              = true;
        state.expose_checked_event_procs = true;

        ggml_backend_t backends[2] = { mock_be, cpu_be };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, /*parallel=*/true, false);
        CHECK(sched != nullptr, "event-backed parallel scheduler created (4b/4c)");

        ggml_init_params gp = { 1024 * 1024, nullptr, true };
        ggml_context * ctx_in = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_tensor * b = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_tensor * c = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_backend_buffer_t in_buf_cpu  = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, ggml_backend_get_default_buffer_type(cpu_be));
        CHECK(in_buf_cpu != nullptr, "4b CPU input buffer allocated");

        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * mid = ggml_sub(ctx, a, b);   // split 0 on CPU (non-INPUT intermediate!)
        ggml_tensor * out = ggml_add(ctx, mid, c); // split 1 on MockAsync
        ggml_set_output(out);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_sched_set_tensor_backend(sched, mid, cpu_be);
        ggml_backend_sched_set_tensor_backend(sched, out, mock_be);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf), "4b sched alloc succeeded");
        CHECK(ggml_backend_sched_get_n_splits(sched) == 2,
              "4b graph split into 2 splits (CPU SUB -> MockAsync ADD), got %d",
              ggml_backend_sched_get_n_splits(sched));

        std::vector<float> va(16, 10.0f), vb(16, 4.0f), vc(16, 2.0f), vout(16, 0.0f);
        ggml_backend_tensor_set(a, va.data(), 0, va.size() * sizeof(float));
        ggml_backend_tensor_set(b, vb.data(), 0, vb.size() * sizeof(float));
        ggml_backend_tensor_set(c, vc.data(), 0, vc.size() * sizeof(float));

        // Healthy baseline computes (10 - 4) + 2 = 8 and records event seq > 0.
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
              "4b healthy CPU->MockAsync compute succeeds");
        CHECK(state.event_records > 0, "4b event_record invoked");
        CHECK(state.checked_event_waits > 0, "4b checked_event_wait invoked");
        CHECK(state.checked_event_syncs > 0, "4b checked_event_sync invoked");
        CHECK(state.copy_set_calls > 0, "4b healthy compute copied intermediate tensor");
        ggml_backend_tensor_get(out, vout.data(), 0, vout.size() * sizeof(float));
        CHECK(vout[0] == 8.0f && vout[15] == 8.0f, "4b healthy output == 8.0f");

        // 4b: event_wait succeeds, host event_synchronize fails -> skip copy & return FAILED.
        state.reset_counters();
        state.event_wait_ok = true;
        state.event_sync_ok = false;
        const ggml_status fail_sync_st = ggml_backend_sched_graph_compute(sched, gf);
        CHECK(fail_sync_st == GGML_STATUS_FAILED,
              "4b non-input sync-copy event_synchronize failure returns GGML_STATUS_FAILED (got %d)",
              (int) fail_sync_st);
        CHECK(state.checked_event_syncs > 0,
              "4b checked_event_sync invoked before sync copy (count=%d)", state.checked_event_syncs);
        CHECK(state.copy_set_calls == 0,
              "4b non-input copy MUST be skipped after failed event_synchronize (copy_set_calls=%d)",
              state.copy_set_calls);
        CHECK(state.compute_calls == 0,
              "4b MockAsync compute skipped after failed non-input wait (compute_calls=%d)",
              state.compute_calls);

        // 4c: Restore healthy state, run 1 clean compute to ensure cur_copy's
        //     event has a live recorded seq at recovery_gen=0, then simulate
        //     non-fatal recovery bumping recovery_gen=1 so the recorded event
        //     becomes a stale producer event. Verify event_wait rejects it
        //     BEFORE submitting cross-device wait or copying.
        state.sync_ok       = true;
        state.event_wait_ok = true;
        state.event_sync_ok = true;
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
              "4c healthy re-prime succeeds");

        state.reset_counters();
        ++state.recovery_gen;
        const ggml_status stale_st = ggml_backend_sched_graph_compute(sched, gf);
        CHECK(stale_st == GGML_STATUS_FAILED,
              "4c stale producer event rejected with GGML_STATUS_FAILED (got %d)", (int) stale_st);
        CHECK(state.stale_event_rejections > 0,
              "4c stale producer event rejection triggered (count=%d)", state.stale_event_rejections);
        CHECK(state.cross_device_wait_submitted == 0,
              "4c stale producer event MUST be rejected BEFORE submitting cross-device wait (submitted=%d)",
              state.cross_device_wait_submitted);
        CHECK(state.copy_set_calls == 0,
              "4c copy MUST be skipped after stale producer event rejection (copy_set_calls=%d)",
              state.copy_set_calls);
        CHECK(state.compute_calls == 0,
              "4c MockAsync compute skipped after stale event rejection (compute_calls=%d)",
              state.compute_calls);

        ggml_free(ctx);
        ggml_backend_buffer_free(in_buf_cpu);
        ggml_free(ctx_in);
        ggml_backend_sched_free(sched);
    }

    // 4d. Zero-input split switch (MockAsync ADD -> independent CPU SUB) with
    //     parallel=true events: failed event wait aborts BEFORE CPU split runs.
    {
        state = MockAsyncState{};
        state.enable_events              = true;
        state.expose_checked_event_procs = true;

        ggml_backend_t backends[2] = { mock_be, cpu_be };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, /*parallel=*/true, false);
        CHECK(sched != nullptr, "event-backed parallel scheduler created (4d)");

        ggml_init_params gp = { 1024 * 1024, nullptr, true };
        ggml_context * ctx_m = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_1d(ctx_m, GGML_TYPE_F32, 16);
        ggml_tensor * b = ggml_new_tensor_1d(ctx_m, GGML_TYPE_F32, 16);
        ggml_backend_buffer_t buf_m = ggml_backend_alloc_ctx_tensors(ctx_m, mock_be);

        ggml_context * ctx_c = ggml_init(gp);
        ggml_tensor * x = ggml_new_tensor_1d(ctx_c, GGML_TYPE_F32, 16);
        ggml_tensor * y = ggml_new_tensor_1d(ctx_c, GGML_TYPE_F32, 16);
        ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, cpu_be);
        CHECK(buf_m != nullptr && buf_c != nullptr, "4d input buffers allocated");

        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * add = ggml_add(ctx, a, b); // split 0 on MockAsync
        ggml_tensor * sub = ggml_sub(ctx, x, y); // split 1 on CPU (n_inputs == 0!)
        ggml_set_output(add);
        ggml_set_output(sub);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, add);
        ggml_build_forward_expand(gf, sub);

        ggml_backend_sched_set_tensor_backend(sched, add, mock_be);
        ggml_backend_sched_set_tensor_backend(sched, sub, cpu_be);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf), "4d sched alloc succeeded");
        CHECK(ggml_backend_sched_get_n_splits(sched) == 2,
              "4d graph has 2 independent splits (got %d)", ggml_backend_sched_get_n_splits(sched));

        std::vector<float> va(16, 1.0f), vb(16, 2.0f), vx(16, 9.0f), vy(16, 4.0f), vsub(16, 0.0f);
        ggml_backend_tensor_set(a, va.data(), 0, va.size() * sizeof(float));
        ggml_backend_tensor_set(b, vb.data(), 0, vb.size() * sizeof(float));
        ggml_backend_tensor_set(x, vx.data(), 0, vx.size() * sizeof(float));
        ggml_backend_tensor_set(y, vy.data(), 0, vy.size() * sizeof(float));

        // Healthy baseline writes sub = 5.0f.
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "4d healthy succeeds");
        ggml_backend_tensor_get(sub, vsub.data(), 0, vsub.size() * sizeof(float));
        CHECK(vsub[0] == 5.0f, "4d healthy CPU split output == 5.0f");

        // Trigger event_sync failure after MockAsync split 0 runs -> split switch
        // wait_event_host(prev_backend_id) MUST fail BEFORE CPU split 1 overwrites sentinel.
        std::vector<float> sentinel(16, 77.0f);
        ggml_backend_tensor_set(sub, sentinel.data(), 0, sentinel.size() * sizeof(float));
        state.reset_counters();
        state.fail_event_sync_after_comp = true;
        const ggml_status sw_st = ggml_backend_sched_graph_compute(sched, gf);
        CHECK(sw_st == GGML_STATUS_FAILED,
              "4d zero-input split switch event failure returns GGML_STATUS_FAILED (got %d)", (int) sw_st);
        CHECK(state.checked_event_syncs > 0, "4d checked_event_sync called on split switch");
        ggml_backend_tensor_get(sub, vsub.data(), 0, vsub.size() * sizeof(float));
        CHECK(vsub[0] == 77.0f && vsub[15] == 77.0f,
              "4d CPU split 1 MUST NOT overwrite output after failed split-switch event wait (got %f)",
              vsub[0]);

        ggml_free(ctx);
        ggml_backend_buffer_free(buf_c);
        ggml_free(ctx_c);
        ggml_backend_buffer_free(buf_m);
        ggml_free(ctx_m);
        ggml_backend_sched_free(sched);
    }

    // 4e. Void-event-only fallback (checked_event_* procs NOT registered, only
    //     ggml_backend_synchronize_checked): void event_synchronize failure
    //     MUST still be caught by fallback checked_sync, skip copy, and return
    //     GGML_STATUS_FAILED.
    {
        state = MockAsyncState{};
        state.enable_events              = true;
        state.expose_checked_event_procs = false;

        ggml_backend_t backends[2] = { mock_be, cpu_be };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, /*parallel=*/true, false);
        CHECK(sched != nullptr, "void-event fallback scheduler created (4e)");

        ggml_init_params gp = { 1024 * 1024, nullptr, true };
        ggml_context * ctx_in = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_tensor * b = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_set_input(a);
        ggml_set_input(b);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, cpu_be);
        CHECK(in_buf != nullptr, "4e CPU input buffer allocated");

        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * add = ggml_add(ctx, a, b);
        ggml_set_output(add);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, add);

        ggml_backend_sched_set_tensor_backend(sched, a, cpu_be);
        ggml_backend_sched_set_tensor_backend(sched, b, cpu_be);
        ggml_backend_sched_set_tensor_backend(sched, add, mock_be);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf), "4e sched alloc succeeded");

        std::vector<float> va(16, 3.0f), vb(16, 4.0f);
        ggml_backend_tensor_set(a, va.data(), 0, va.size() * sizeof(float));
        ggml_backend_tensor_set(b, vb.data(), 0, vb.size() * sizeof(float));

        state.reset_counters();
        state.void_event_sync_sets_err = true;
        const ggml_status fb_st = ggml_backend_sched_graph_compute(sched, gf);
        CHECK(fb_st == GGML_STATUS_FAILED,
              "4e void-event fallback catches error and returns GGML_STATUS_FAILED (got %d)", (int) fb_st);
        CHECK(state.void_event_syncs > 0 && state.checked_event_syncs == 0,
              "4e void event_synchronize ran without checked_event_sync (void=%d, checked=%d)",
              state.void_event_syncs, state.checked_event_syncs);
        CHECK(state.checked_syncs > 0, "4e fallback checked_sync ran (count=%d)", state.checked_syncs);
        CHECK(state.copy_set_calls == 0,
              "4e void-event fallback MUST skip copy after failed wait (copy_set_calls=%d)",
              state.copy_set_calls);
        CHECK(state.compute_calls == 0,
              "4e MockAsync compute skipped after void-event failure (compute_calls=%d)",
              state.compute_calls);

        ggml_free(ctx);
        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx_in);
        ggml_backend_sched_free(sched);
    }
}

static void test_pre_clamp_raw_vae_guard(ggml_backend_t cpu_be) {
    // 5a. Demonstrate the exact #547 OnePlus 13 bypass mechanism:
    //     512x512x3 raw tensor with NaN everywhere except 511 blue=-1.0f
    //     pixels on the final row. If scale_tensor_to_0_1() runs first, it
    //     clamps all NaNs to 1.0f -> 261,633 white + 511 yellow finite pixels
    //     that would pass both post-decode finite checks and the exact-constant
    //     RGB guard.
    {
        sd::Tensor<float> raw({ 512, 512, 3, 1 });
        const int64_t plane = 512 * 512;
        std::fill_n(raw.data(), raw.numel(), std::numeric_limits<float>::quiet_NaN());
        for (int64_t x = 0; x < 511; ++x) {
            raw.data()[2 * plane + 511 * 512 + x] = -1.0f;
        }
        MockRawVAE::apply_scale_to_0_1_for_test(&raw);
        bool all_finite_after_clamp = true;
        for (int64_t i = 0; i < raw.numel(); ++i) {
            if (!std::isfinite(raw.data()[i])) {
                all_finite_after_clamp = false;
                break;
            }
        }
        CHECK(all_finite_after_clamp, "5a scale_tensor_to_0_1 clamps NaN to finite 1.0f (confirming #547 bypass)");
        const auto rgb = sd_tensor_0_1_to_rgb_u8(raw);
        int white_px = 0, yellow_px = 0;
        for (size_t p = 0; p < 512u * 512u; ++p) {
            const uint8_t r = rgb[p * 3 + 0];
            const uint8_t g = rgb[p * 3 + 1];
            const uint8_t b = rgb[p * 3 + 2];
            if (r == 255 && g == 255 && b == 255) {
                ++white_px;
            } else if (r == 255 && g == 255 && b == 0) {
                ++yellow_px;
            }
        }
        CHECK(white_px == 261633 && yellow_px == 511,
              "5a clamped #547 fixture reproduces 261,633 white + 511 yellow pixels (got %d white, %d yellow)",
              white_px, yellow_px);
        // And post-decode exact-constant validator alone would accept it:
        CHECK(imagegen_policy::validate_generated_image(rgb.data(), 512, 512, 3).valid,
              "5a confirms post-clamp constant guard alone cannot catch mixed NaN+finite");
    }

    // 5b. Direct VAE::decode() (tiling disabled) rejects #547 raw NaN+finite BEFORE scaling.
    {
        MockRawVAE vae(cpu_be, MockRawVAE::Mode::MixedNanAndFinite547);
        sd::Tensor<float> latent({ 64, 64, 4, 1 });
        sd_tiling_params_t tiling{};
        tiling.enabled = false;
        auto out = vae.decode(/*n_threads=*/1, latent, tiling, false, false, false, /*silent=*/true);
        CHECK(out.empty(), "5b direct VAE::decode rejects mixed NaN + finite raw output before clamp");
        CHECK(vae.compute_calls == 1, "5b direct VAE invoked _compute once (calls=%d)", vae.compute_calls);
    }

    // 5c. Tiled VAE::decode() (2x2 tiles) rejects #547 raw NaN+finite BEFORE blending/scaling
    //     and aborts immediately on tile 1.
    {
        MockRawVAE vae(cpu_be, MockRawVAE::Mode::MixedNanAndFinite547);
        sd::Tensor<float> latent({ 64, 64, 4, 1 });
        sd_tiling_params_t tiling{};
        tiling.enabled        = true;
        tiling.tile_size_w    = 256;
        tiling.tile_size_h    = 256;
        tiling.target_overlap = 0.0f;
        auto out = vae.decode(/*n_threads=*/1, latent, tiling, false, false, false, /*silent=*/true);
        CHECK(out.empty(), "5c tiled VAE::decode rejects mixed NaN + finite raw output before clamp");
        CHECK(vae.compute_calls == 1,
              "5c tiled VAE aborts immediately on first non-finite tile (calls=%d)", vae.compute_calls);
    }

    // 5d. Tiled VAE::decode() rejects +Inf appearing on tile 2 immediately without
    //     processing tiles 3 and 4.
    {
        MockRawVAE vae(cpu_be, MockRawVAE::Mode::PosInfOnSecondTile);
        sd::Tensor<float> latent({ 64, 64, 4, 1 });
        sd_tiling_params_t tiling{};
        tiling.enabled        = true;
        tiling.tile_size_w    = 256;
        tiling.tile_size_h    = 256;
        tiling.target_overlap = 0.0f;
        auto out = vae.decode(/*n_threads=*/1, latent, tiling, false, false, false, /*silent=*/true);
        CHECK(out.empty(), "5d tiled VAE::decode rejects +Inf on tile 2 before clamp");
        CHECK(vae.compute_calls == 2,
              "5d tiled VAE aborts on tile 2 without computing tiles 3-4 (calls=%d)", vae.compute_calls);
    }

    // 5e. Positive test: legitimate near-uniform 512x512 image passes BOTH
    //     direct and tiled VAE::decode() and validate_generated_image().
    {
        MockRawVAE vae_direct(cpu_be, MockRawVAE::Mode::CleanNearUniform);
        sd::Tensor<float> latent({ 64, 64, 4, 1 });
        sd_tiling_params_t direct_tiling{};
        direct_tiling.enabled = false;
        auto out_direct = vae_direct.decode(/*n_threads=*/1, latent, direct_tiling, false, false, false, /*silent=*/true);
        CHECK(!out_direct.empty() && out_direct.shape()[0] == 512 && out_direct.shape()[1] == 512,
              "5e direct VAE::decode accepts legitimate near-uniform 512x512 image");
        if (!out_direct.empty()) {
            const auto rgb = sd_tensor_0_1_to_rgb_u8(out_direct);
            CHECK(imagegen_policy::validate_generated_image(rgb.data(), 512, 512, 3).valid,
                  "5e direct legitimate near-uniform image passes validate_generated_image");
        }

        MockRawVAE vae_tiled(cpu_be, MockRawVAE::Mode::CleanNearUniform);
        sd_tiling_params_t tiled_params{};
        tiled_params.enabled        = true;
        tiled_params.tile_size_w    = 256;
        tiled_params.tile_size_h    = 256;
        tiled_params.target_overlap = 0.25f;
        auto out_tiled = vae_tiled.decode(/*n_threads=*/1, latent, tiled_params, false, false, false, /*silent=*/true);
        CHECK(!out_tiled.empty() && out_tiled.shape()[0] == 512 && out_tiled.shape()[1] == 512,
              "5e tiled VAE::decode accepts legitimate near-uniform 512x512 image");
        CHECK(vae_tiled.compute_calls > 1,
              "5e tiled VAE actually executed multiple tiles (calls=%d)", vae_tiled.compute_calls);
        if (!out_tiled.empty()) {
            const auto rgb = sd_tensor_0_1_to_rgb_u8(out_tiled);
            CHECK(imagegen_policy::validate_generated_image(rgb.data(), 512, 512, 3).valid,
                  "5e tiled legitimate near-uniform image passes validate_generated_image");
        }
    }
}

}  // namespace

int main() {
    test_dsp_response_drain_and_fence_wait();

    MockAsyncState state{};
    ggml_backend_device mock_dev{ g_mock_dev_i, nullptr, &state };
    ggml_backend_reg mock_reg{ GGML_BACKEND_API_VERSION, g_mock_reg_i, &mock_dev };
    mock_dev.reg       = &mock_reg;
    g_mock_buft.device = &mock_dev;

    ggml_backend_t mock_be = ggml_backend_dev_init(&mock_dev, nullptr);
    ggml_backend_t cpu_be  = sd_backend_cpu_init();
    CHECK(mock_be != nullptr && cpu_be != nullptr, "backends initialized");

    // 1. Direct checked sync helper propagates false on DSP failure.
    state.sync_ok = true;
    CHECK(sd_backend_synchronize_checked(mock_be) == true, "checked sync returns true when healthy");
    state.sync_ok = false;
    CHECK(sd_backend_synchronize_checked(mock_be) == false, "checked sync returns false on DSP timeout/error");

    // 2. Single-backend ComputeWorkspace::synchronize_checked() & segment_end() propagate failure.
    {
        sd::ComputeWorkspace ws(mock_be);
        state.sync_ok = false;
        CHECK(ws.synchronize_checked() == false, "single-backend ComputeWorkspace::synchronize_checked returns false");
        state.sync_ok = true;
        CHECK(ws.synchronize_checked() == true, "single-backend ComputeWorkspace::synchronize_checked returns true when healthy");

        // Allocate an active single-backend workspace segment (no scheduler)
        // and verify segment_end(do_sync=true) returns false on sync failure
        // and true on healthy sync.
        ggml_init_params gp = { 1024 * 1024, nullptr, true };
        ggml_context * ctx_in = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_tensor * b = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, mock_be);
        CHECK(in_buf != nullptr, "workspace test input buffer allocated");

        ggml_context * ctx_ws = ggml_init(gp);
        ggml_tensor * sum = ggml_add(ctx_ws, a, b);
        ggml_cgraph * gf_ws = ggml_new_graph(ctx_ws);
        ggml_build_forward_expand(gf_ws, sum);

        const auto no_assign = [](ggml_backend_sched_t, ggml_cgraph *) {};
        CHECK(ws.allocate(gf_ws, no_assign), "single-backend ComputeWorkspace::allocate succeeded");
        CHECK(ws.active() && ws.scheduler() == nullptr, "workspace is active in single-backend mode");

        state.sync_ok = false;
        CHECK(ws.segment_end(/*do_sync=*/true) == false,
              "single-backend ComputeWorkspace::segment_end propagates checked-sync failure");
        CHECK(!ws.active(), "workspace marked inactive after failed segment_end");

        CHECK(ws.allocate(gf_ws, no_assign), "single-backend ComputeWorkspace::allocate second segment succeeded");
        state.sync_ok = true;
        CHECK(ws.segment_end(/*do_sync=*/true) == true,
              "single-backend ComputeWorkspace::segment_end returns true when healthy");
        CHECK(!ws.active(), "workspace marked inactive after healthy segment_end");

        ws.release();
        ggml_free(ctx_ws);
        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx_in);
    }

    // 3. Scheduler multi-split graph (MockAsync ADD -> CPU SUB, non-event mode):
    //    When MockAsync fails during checked sync, scheduler MUST return
    //    GGML_STATUS_FAILED and MUST NOT execute the downstream CPU SUB split.
    {
        state = MockAsyncState{};
        state.enable_events = false;

        ggml_backend_t backends[2] = { mock_be, cpu_be };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);
        CHECK(sched != nullptr, "scheduler created");

        ggml_init_params gp = { 1024 * 1024, nullptr, true };
        ggml_context * ctx_in = ggml_init(gp);
        ggml_tensor * a     = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_tensor * b     = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_tensor * c     = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, mock_be);
        CHECK(in_buf != nullptr, "input tensors allocated on MockAsync");

        ggml_context * ctx  = ggml_init(gp);
        ggml_tensor * add = ggml_add(ctx, a, b);  // runs on MockAsync
        ggml_tensor * out = ggml_sub(ctx, add, c); // forces split onto CPU
        ggml_set_output(out);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_sched_set_tensor_backend(sched, add, mock_be);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf), "sched alloc succeeded");

        std::vector<float> va(16, 2.0f), vb(16, 3.0f), vc(16, 1.0f), vout(16, 0.0f);
        ggml_backend_tensor_set(a, va.data(), 0, va.size() * sizeof(float));
        ggml_backend_tensor_set(b, vb.data(), 0, vb.size() * sizeof(float));
        ggml_backend_tensor_set(c, vc.data(), 0, vc.size() * sizeof(float));

        // 3a. Healthy path computes (2 + 3) - 1 = 4 across 2 splits (MockAsync -> CPU).
        state.sync_ok = true;
        state.compute_calls = 0;
        CHECK(ggml_backend_sched_get_n_splits(sched) == 2,
              "graph split into 2 splits (MockAsync ADD -> CPU SUB), got %d",
              ggml_backend_sched_get_n_splits(sched));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
              "healthy multi-split graph succeeds");
        CHECK(state.compute_calls == 1,
              "MockAsync actually executed split 0 (calls=%d)", state.compute_calls);
        ggml_backend_tensor_get(out, vout.data(), 0, vout.size() * sizeof(float));
        CHECK(vout[0] == 4.0f && vout[15] == 4.0f, "healthy multi-split output == 4.0f");

        // 3b. Production path (no eval_callback): MockAsync times out / fails on sync
        //     -> MUST fail at split-boundary copy_input BEFORE CPU SUB overwrites out.
        std::vector<float> sentinel(16, 99.0f);
        ggml_backend_tensor_set(out, sentinel.data(), 0, sentinel.size() * sizeof(float));
        state.sync_ok = false;
        const int syncs_before = state.checked_syncs;
        const ggml_status fail_no_cb_st = ggml_backend_sched_graph_compute(sched, gf);
        CHECK(fail_no_cb_st == GGML_STATUS_FAILED,
              "production multi-split path propagates GGML_STATUS_FAILED (got %d)", (int) fail_no_cb_st);
        CHECK(state.checked_syncs > syncs_before,
              "checked_sync was actually invoked on MockAsync (delta=%d)",
              state.checked_syncs - syncs_before);
        ggml_backend_tensor_get(out, vout.data(), 0, vout.size() * sizeof(float));
        CHECK(vout[0] == 99.0f && vout[15] == 99.0f,
              "CPU SUB split did NOT overwrite output after MockAsync sync failure (got %f)", vout[0]);

        // 3c. Eval-callback path: MockAsync times out / fails on sync -> MUST return FAILED
        //     and MUST NOT invoke downstream CPU SUB split.
        EvalProbe probe{};
        ggml_backend_sched_set_eval_callback(sched, eval_cb, &probe);
        state.sync_ok = false;
        const ggml_status fail_st = ggml_backend_sched_graph_compute(sched, gf);
        CHECK(fail_st == GGML_STATUS_FAILED,
              "eval_cb multi-split path propagates GGML_STATUS_FAILED (got %d)", (int) fail_st);
        CHECK(probe.cpu_sub_seen == 0,
              "downstream CPU split must NOT consume unwritten failed split output (seen=%d)",
              probe.cpu_sub_seen);

        // 3d. Single-split (no CPU split) graph compute ALSO propagates GGML_STATUS_FAILED
        //     via final ggml_backend_sched_wait_all(sched, true).
        ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
        ggml_backend_sched_reset(sched);
        ggml_cgraph * gf_single = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf_single, add);
        state.sync_ok = true;
        ggml_backend_sched_set_tensor_backend(sched, add, mock_be);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf_single), "single-split alloc succeeded");
        CHECK(ggml_backend_sched_get_n_splits(sched) == 1,
              "single-split graph has 1 split on MockAsync (got %d)",
              ggml_backend_sched_get_n_splits(sched));
        state.sync_ok = false;
        const ggml_status single_st = ggml_backend_sched_graph_compute(sched, gf_single);
        CHECK(single_st == GGML_STATUS_FAILED,
              "single-split async sync failure returns GGML_STATUS_FAILED (got %d)", (int) single_st);

        // 3e. sd_backend_graph_compute_with_eval_callback stops with GGML_STATUS_FAILED
        //     both WITH and WITHOUT an eval callback, and direct ggml_backend_graph_compute
        //     plus BackendProbeGraph::run() propagate async checked-sync failures.
        EvalProbe eval_probe2{};
        const ggml_status cb_st = sd_backend_graph_compute_with_eval_callback(
            mock_be, gf_single, eval_cb, &eval_probe2);
        CHECK(cb_st == GGML_STATUS_FAILED,
              "sd_backend_graph_compute_with_eval_callback propagates sync failure (got %d)", (int) cb_st);

        state.sync_ok = true;
        CHECK(ggml_backend_graph_compute(mock_be, gf_single) == GGML_STATUS_SUCCESS,
              "direct ggml_backend_graph_compute succeeds when healthy");
        CHECK(sd_backend_graph_compute_with_eval_callback(mock_be, gf_single, nullptr, nullptr) == GGML_STATUS_SUCCESS,
              "null-callback sd_backend_graph_compute_with_eval_callback succeeds when healthy");

        state.sync_ok = false;
        CHECK(ggml_backend_graph_compute(mock_be, gf_single) == GGML_STATUS_FAILED,
              "direct ggml_backend_graph_compute propagates async checked-sync failure");
        CHECK(sd_backend_graph_compute_with_eval_callback(mock_be, gf_single, nullptr, nullptr) == GGML_STATUS_FAILED,
              "null-callback sd_backend_graph_compute_with_eval_callback propagates async checked-sync failure");

        {
            BackendProbeGraph probe_graph(mock_be, 128);
            ggml_tensor * pa = ggml_new_tensor_1d(probe_graph.ctx, GGML_TYPE_F32, 16);
            ggml_tensor * pb = ggml_new_tensor_1d(probe_graph.ctx, GGML_TYPE_F32, 16);
            probe_graph.inputs = { pa, pb };
            probe_graph.output = ggml_add(probe_graph.ctx, pa, pb);
            CHECK(probe_graph.supported(), "BackendProbeGraph supported on MockAsync");
            CHECK(probe_graph.allocate(), "BackendProbeGraph allocated on MockAsync");
            CHECK(probe_graph.initialize_f32_inputs(), "BackendProbeGraph inputs initialized");

            state.sync_ok = true;
            const double ok_ms = probe_graph.run();
            CHECK(ok_ms >= 0.0, "BackendProbeGraph::run returns >= 0 ms when healthy (got %.3f)", ok_ms);

            state.sync_ok = false;
            const double fail_ms = probe_graph.run();
            CHECK(fail_ms < 0.0, "BackendProbeGraph::run returns < 0 on async sync failure (got %.3f)", fail_ms);

            // Fail only on the post-compute sync (pre-compute sync passes).
            state.sync_ok = true;
            state.fail_sync_once = false;
            // First verify healthy pre-sync, then fail post-compute via fail_sync_once on 2nd sync:
            // pre-sync passes because fail_sync_once triggers on the first checked_sync.
            state.fail_sync_once = true;
            const double pre_fail_ms = probe_graph.run();
            CHECK(pre_fail_ms < 0.0, "BackendProbeGraph::run returns < 0 on pre-compute sync failure (got %.3f)", pre_fail_ms);
        }

        // 3f. Reallocation path: when alloc_splits pre-realloc checked_sync fails on a
        //     resized graph, ggml_backend_sched_graph_compute MUST return GGML_STATUS_FAILED
        //     rather than misreporting GGML_STATUS_ALLOC_FAILED (both sticky and one-shot).
        {
            ggml_context * ctx_in2 = ggml_init(gp);
            ggml_tensor * a2 = ggml_new_tensor_1d(ctx_in2, GGML_TYPE_F32, 32);
            ggml_tensor * b2 = ggml_new_tensor_1d(ctx_in2, GGML_TYPE_F32, 32);
            ggml_backend_buffer_t in_buf2 = ggml_backend_alloc_ctx_tensors(ctx_in2, mock_be);
            CHECK(in_buf2 != nullptr, "realloc test inputs allocated");

            ggml_context * ctx2 = ggml_init(gp);
            ggml_tensor * add2 = ggml_add(ctx2, a2, b2);
            ggml_cgraph * gf2 = ggml_new_graph(ctx2);
            ggml_build_forward_expand(gf2, add2);

            // Sticky failure during alloc_splits pre-realloc checked sync.
            ggml_backend_sched_reset(sched);
            ggml_backend_sched_set_tensor_backend(sched, add2, mock_be);
            state.sync_ok = false;
            const ggml_status realloc_sticky_st = ggml_backend_sched_graph_compute(sched, gf2);
            CHECK(realloc_sticky_st == GGML_STATUS_FAILED,
                  "realloc pre-sync sticky failure returns GGML_STATUS_FAILED (got %d)",
                  (int) realloc_sticky_st);

            // One-shot failure (alloc_splits checked_sync fails once, subsequent wait_all returns true).
            ggml_backend_sched_reset(sched);
            ggml_backend_sched_set_tensor_backend(sched, add2, mock_be);
            state.sync_ok = true;
            state.fail_sync_once = true;
            const ggml_status realloc_oneshot_st = ggml_backend_sched_graph_compute(sched, gf2);
            CHECK(realloc_oneshot_st == GGML_STATUS_FAILED,
                  "realloc pre-sync one-shot failure returns GGML_STATUS_FAILED (got %d)",
                  (int) realloc_oneshot_st);

            ggml_free(ctx2);
            ggml_backend_buffer_free(in_buf2);
            ggml_free(ctx_in2);
        }

        // 3g. Dual-async peer scenarios:
        //     (i)  Errored producer event_record() zeroes seq; healthy consumer event_wait_checked
        //          MUST reject with false (not treat seq==0 as noop_unrecorded).
        //     (ii) Dual async backends with cpy_tensor_async: errored src rejects cpy_tensor_async,
        //          falls into checked sync, skips host copy, and aborts with GGML_STATUS_FAILED.
        //     (iii) External async input backend (input_backend_id < 0): copy_input invokes
        //           checked sync on the external backend and aborts with GGML_STATUS_FAILED.
        {
            MockAsyncState peer_state{};
            ggml_backend_buffer_type peer_buft = { g_mock_buft_i, nullptr, nullptr };
            peer_state.buft                    = &peer_buft;
            peer_state.support_sub             = true;
            peer_state.enable_events           = true;
            peer_state.enable_cpy_tensor_async = true;

            ggml_backend_device peer_dev{ g_mock_dev_i, nullptr, &peer_state };
            ggml_backend_reg peer_reg{ GGML_BACKEND_API_VERSION, g_mock_reg_i, &peer_dev };
            peer_dev.reg   = &peer_reg;
            peer_buft.device = &peer_dev;

            ggml_backend_t peer_be = ggml_backend_dev_init(&peer_dev, nullptr);
            CHECK(peer_be != nullptr, "peer async backend initialized");

            // (i) Cross-backend event_record (errored producer zeroes seq) -> event_wait_checked
            state = MockAsyncState{};
            state.enable_events = true;
            state.sync_ok = false;
            peer_state.sync_ok = true;
            peer_state.reset_counters();

            ggml_backend_event_t ev = ggml_backend_event_new(mock_be->device);
            CHECK(ev != nullptr, "producer event allocated");
            ggml_backend_event_record(ev, mock_be);
            auto * mock_ev = static_cast<MockAsyncEvent *>(ev->context);
            CHECK(mock_ev->seq == 0u, "errored producer event_record zeroes seq");
            const bool peer_wait_ok = mock_be_event_wait_checked(peer_be, ev);
            CHECK(!peer_wait_ok,
                  "healthy consumer rejects errored producer event even when seq==0");
            CHECK(peer_state.cross_device_wait_submitted == 0,
                  "errored producer seq==0 must not submit cross-device wait");
            CHECK(!peer_state.sync_ok,
                  "consumer session marked in error after rejecting failed producer event");
            ggml_backend_event_free(ev);

            // (ii) Dual-async cpy_tensor_async error gating (MockAsync0 ADD -> MockAsync1 SUB)
            state = MockAsyncState{};
            state.enable_events = false;
            state.sync_ok = true;
            peer_state.sync_ok = true;
            peer_state.enable_events = false;
            peer_state.enable_cpy_tensor_async = true;
            peer_state.reset_counters();

            ggml_backend_t dual_backends[3] = { mock_be, peer_be, cpu_be };
            ggml_backend_sched_t dual_sched = ggml_backend_sched_new(dual_backends, nullptr, 3, 128, false, false);
            CHECK(dual_sched != nullptr, "dual-async scheduler created");

            ggml_context * ctx_d_in = ggml_init(gp);
            ggml_tensor * da = ggml_new_tensor_1d(ctx_d_in, GGML_TYPE_F32, 16);
            ggml_tensor * db = ggml_new_tensor_1d(ctx_d_in, GGML_TYPE_F32, 16);
            ggml_tensor * dc = ggml_new_tensor_1d(ctx_d_in, GGML_TYPE_F32, 16);
            ggml_backend_buffer_t d_in_buf = ggml_backend_alloc_ctx_tensors(ctx_d_in, mock_be);
            CHECK(d_in_buf != nullptr, "dual-async inputs allocated");

            ggml_context * ctx_d = ggml_init(gp);
            ggml_tensor * d_add = ggml_add(ctx_d, da, db);
            ggml_tensor * d_sub = ggml_sub(ctx_d, d_add, dc);
            ggml_set_output(d_sub);
            ggml_cgraph * gf_d = ggml_new_graph(ctx_d);
            ggml_build_forward_expand(gf_d, d_sub);

            ggml_backend_sched_set_tensor_backend(dual_sched, d_add, mock_be);
            ggml_backend_sched_set_tensor_backend(dual_sched, d_sub, peer_be);
            CHECK(ggml_backend_sched_alloc_graph(dual_sched, gf_d), "dual-async alloc succeeded");
            CHECK(ggml_backend_sched_get_n_splits(dual_sched) == 2,
                  "dual-async graph has 2 splits (MockAsync0 -> MockAsync1)");

            ggml_backend_tensor_set(da, va.data(), 0, va.size() * sizeof(float));
            ggml_backend_tensor_set(db, vb.data(), 0, vb.size() * sizeof(float));
            ggml_backend_tensor_set(dc, vc.data(), 0, vc.size() * sizeof(float));

            // Healthy dual-async uses cpy_tensor_async and produces 4.0f.
            peer_state.reset_counters();
            CHECK(ggml_backend_sched_graph_compute(dual_sched, gf_d) == GGML_STATUS_SUCCESS,
                  "healthy dual-async graph succeeds");
            CHECK(peer_state.cpy_async_calls >= 1,
                  "healthy dual-async invoked cpy_tensor_async (calls=%d)", peer_state.cpy_async_calls);
            std::vector<float> vdout(16, 0.0f);
            ggml_backend_tensor_get(d_sub, vdout.data(), 0, vdout.size() * sizeof(float));
            CHECK(vdout[0] == 4.0f && vdout[15] == 4.0f, "healthy dual-async output == 4.0f");

            // Errored producer rejects cpy_tensor_async, fails checked sync, skips host copy & dst split.
            state.sync_ok = false;
            peer_state.sync_ok = true;
            peer_state.reset_counters();
            const int src_syncs_before = state.checked_syncs;
            const ggml_status dual_fail_st = ggml_backend_sched_graph_compute(dual_sched, gf_d);
            CHECK(dual_fail_st == GGML_STATUS_FAILED,
                  "dual-async errored producer aborts with GGML_STATUS_FAILED (got %d)", (int) dual_fail_st);
            CHECK(peer_state.cpy_async_rejected >= 1,
                  "errored producer rejected cpy_tensor_async (rejected=%d)", peer_state.cpy_async_rejected);
            CHECK(state.checked_syncs > src_syncs_before,
                  "scheduler fell back to checked_sync on errored producer");
            CHECK(peer_state.copy_set_calls == 0,
                  "host tensor copy skipped after errored producer sync failure (sets=%d)",
                  peer_state.copy_set_calls);
            CHECK(peer_state.compute_calls == 0,
                  "downstream peer split skipped after producer failure (calls=%d)",
                  peer_state.compute_calls);

            // (iii) Dual-async with errored destination (src healthy, dst errored):
            //       must also abort with GGML_STATUS_FAILED and skip host copy & dst split.
            state.sync_ok = true;
            peer_state.sync_ok = false;
            peer_state.reset_counters();
            const ggml_status dual_dst_fail_st = ggml_backend_sched_graph_compute(dual_sched, gf_d);
            CHECK(dual_dst_fail_st == GGML_STATUS_FAILED,
                  "dual-async errored destination aborts with GGML_STATUS_FAILED (got %d)",
                  (int) dual_dst_fail_st);
            CHECK(peer_state.copy_set_calls == 0 && peer_state.compute_calls == 0,
                  "errored destination skipped copy and downstream split (sets=%d calls=%d)",
                  peer_state.copy_set_calls, peer_state.compute_calls);

            ggml_backend_sched_free(dual_sched);
            ggml_free(ctx_d);
            ggml_backend_buffer_free(d_in_buf);
            ggml_free(ctx_d_in);

            // (iv) Event-backed (parallel=true) dual-async scheduler with cpy_tensor_async:
            //      errored producer rejects cpy_tensor_async, falls into checked_sync,
            //      skips host copy and downstream peer split, returning GGML_STATUS_FAILED.
            state = MockAsyncState{};
            state.enable_events = true;
            state.sync_ok = true;
            peer_state.sync_ok = true;
            peer_state.enable_events = true;
            peer_state.enable_cpy_tensor_async = true;
            peer_state.reset_counters();

            ggml_backend_t par_backends[3] = { mock_be, peer_be, cpu_be };
            ggml_backend_sched_t par_sched = ggml_backend_sched_new(par_backends, nullptr, 3, 128, true, false);
            CHECK(par_sched != nullptr, "parallel dual-async scheduler created");

            ggml_context * ctx_p_in = ggml_init(gp);
            ggml_tensor * pa2 = ggml_new_tensor_1d(ctx_p_in, GGML_TYPE_F32, 16);
            ggml_tensor * pb2 = ggml_new_tensor_1d(ctx_p_in, GGML_TYPE_F32, 16);
            ggml_tensor * pc2 = ggml_new_tensor_1d(ctx_p_in, GGML_TYPE_F32, 16);
            ggml_backend_buffer_t p_in_buf = ggml_backend_alloc_ctx_tensors(ctx_p_in, mock_be);
            CHECK(p_in_buf != nullptr, "parallel dual-async inputs allocated");

            ggml_context * ctx_p = ggml_init(gp);
            ggml_tensor * p_add = ggml_add(ctx_p, pa2, pb2);
            ggml_tensor * p_sub = ggml_sub(ctx_p, p_add, pc2);
            ggml_set_output(p_sub);
            ggml_cgraph * gf_p = ggml_new_graph(ctx_p);
            ggml_build_forward_expand(gf_p, p_sub);

            ggml_backend_sched_set_tensor_backend(par_sched, p_add, mock_be);
            ggml_backend_sched_set_tensor_backend(par_sched, p_sub, peer_be);
            CHECK(ggml_backend_sched_alloc_graph(par_sched, gf_p), "parallel dual-async alloc succeeded");

            state.sync_ok = false;
            const int par_src_syncs_before = state.checked_syncs;
            peer_state.reset_counters();
            const ggml_status par_fail_st = ggml_backend_sched_graph_compute(par_sched, gf_p);
            CHECK(par_fail_st == GGML_STATUS_FAILED,
                  "parallel dual-async errored producer returns GGML_STATUS_FAILED (got %d)",
                  (int) par_fail_st);
            CHECK(peer_state.cpy_async_rejected >= 1 && state.checked_syncs > par_src_syncs_before,
                  "parallel dual-async rejected cpy_tensor_async and ran checked_sync");
            CHECK(peer_state.copy_set_calls == 0 && peer_state.compute_calls == 0,
                  "parallel dual-async skipped copy and downstream split");

            ggml_backend_sched_free(par_sched);
            ggml_free(ctx_p);
            ggml_backend_buffer_free(p_in_buf);
            ggml_free(ctx_p_in);
            ggml_backend_free(peer_be);
        }

        ggml_free(ctx);
        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx_in);
        ggml_backend_sched_free(sched);
    }

    // 4. Event-backed scheduler wait propagation & stale producer event rejection.
    test_event_backed_scheduler(mock_be, cpu_be, state);

    // 5. Pre-clamp raw VAE finite guard (direct & tiled paths, #547 repro & positive tests).
    test_pre_clamp_raw_vae_guard(cpu_be);

    ggml_backend_free(cpu_be);
    ggml_backend_free(mock_be);

    std::printf("test_dsp_error_propagation: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
