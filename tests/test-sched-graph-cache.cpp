// Host unit test for ggml_backend_sched multi-slot graph caching and alloc_gen invalidation.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-impl.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct empty_route_mock_buffer_ctx {
    void * ptr = nullptr;
    size_t size = 0;

    ~empty_route_mock_buffer_ctx() {
        std::free(ptr);
    }
};

static const char * empty_route_mock_buft_name(ggml_backend_buffer_type_t) {
    return "EMPTY_ROUTE_MOCK";
}

static void empty_route_mock_buffer_free(ggml_backend_buffer_t buffer) {
    delete static_cast<empty_route_mock_buffer_ctx *>(buffer->context);
}

static void * empty_route_mock_buffer_base(ggml_backend_buffer_t buffer) {
    return static_cast<empty_route_mock_buffer_ctx *>(buffer->context)->ptr;
}

static void empty_route_mock_buffer_memset(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    if (size > 0) {
        std::memset(static_cast<uint8_t *>(tensor->data) + offset, value, size);
    }
}

static void empty_route_mock_buffer_set(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (size > 0) {
        std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
    }
}

static void empty_route_mock_buffer_get(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (size > 0) {
        std::memcpy(data, static_cast<const uint8_t *>(tensor->data) + offset, size);
    }
}

static ggml_backend_buffer_t empty_route_mock_buffer_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * context = new empty_route_mock_buffer_ctx();
    const size_t alloc_size = size > 0 ? size : 128;
    if (posix_memalign(&context->ptr, 128, alloc_size) != 0) {
        delete context;
        return nullptr;
    }
    context->size = alloc_size;
    std::memset(context->ptr, 0, alloc_size);

    ggml_backend_buffer_i iface{};
    iface.free_buffer   = empty_route_mock_buffer_free;
    iface.get_base      = empty_route_mock_buffer_base;
    iface.memset_tensor = empty_route_mock_buffer_memset;
    iface.set_tensor    = empty_route_mock_buffer_set;
    iface.get_tensor    = empty_route_mock_buffer_get;
    iface.clear         = [](ggml_backend_buffer_t buffer, uint8_t value) {
        auto * context = static_cast<empty_route_mock_buffer_ctx *>(buffer->context);
        std::memset(context->ptr, value, context->size);
    };
    return ggml_backend_buffer_init(buft, iface, context, size);
}

static size_t empty_route_mock_buft_alignment(ggml_backend_buffer_type_t) {
    return 128;
}

static bool empty_route_mock_buft_is_host(ggml_backend_buffer_type_t) {
    return false;
}

static const char * empty_route_mock_device_name(ggml_backend_dev_t) {
    return "EMPTY_ROUTE_MOCK0";
}

static const char * empty_route_mock_device_description(ggml_backend_dev_t) {
    return "Mock backend for empty MUL_MAT_ID routes";
}

static void empty_route_mock_device_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free = 1ULL << 30;
    *total = 1ULL << 30;
}

static enum ggml_backend_dev_type empty_route_mock_device_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void empty_route_mock_device_props(ggml_backend_dev_t device, ggml_backend_dev_props * props) {
    std::memset(props, 0, sizeof(*props));
    props->name = empty_route_mock_device_name(device);
    props->description = empty_route_mock_device_description(device);
    props->type = empty_route_mock_device_type(device);
}

static ggml_backend_buffer_type_t empty_route_mock_device_buft(ggml_backend_dev_t device) {
    return static_cast<ggml_backend_buffer_type_t>(device->context);
}

static bool empty_route_mock_device_supports_op(ggml_backend_dev_t, const ggml_tensor *) {
    return true;
}

static bool empty_route_mock_device_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    return buft == empty_route_mock_device_buft(device);
}

static bool empty_route_mock_device_offload_op(ggml_backend_dev_t, const ggml_tensor *) {
    return true;
}

static const char * empty_route_mock_backend_name(ggml_backend_t) {
    return "EMPTY_ROUTE_MOCK0";
}

static enum ggml_status empty_route_mock_graph_compute(ggml_backend_t, ggml_cgraph *) {
    return GGML_STATUS_SUCCESS;
}

struct empty_route_mock_env {
    ggml_backend_buffer_type buft{};
    ggml_backend_device device{};
    ggml_backend backend{};
    ggml_guid guid{};

    empty_route_mock_env() {
        buft.iface.get_name      = empty_route_mock_buft_name;
        buft.iface.alloc_buffer  = empty_route_mock_buffer_alloc;
        buft.iface.get_alignment = empty_route_mock_buft_alignment;
        buft.iface.is_host       = empty_route_mock_buft_is_host;
        buft.device              = &device;

        device.iface.get_name        = empty_route_mock_device_name;
        device.iface.get_description = empty_route_mock_device_description;
        device.iface.get_memory      = empty_route_mock_device_memory;
        device.iface.get_type        = empty_route_mock_device_type;
        device.iface.get_props       = empty_route_mock_device_props;
        device.iface.get_buffer_type = empty_route_mock_device_buft;
        device.iface.supports_op     = empty_route_mock_device_supports_op;
        device.iface.supports_buft   = empty_route_mock_device_supports_buft;
        device.iface.offload_op      = empty_route_mock_device_offload_op;
        device.context               = &buft;

        guid[0] = 0x45; guid[1] = 0x52; guid[2] = 0x30; guid[3] = 0x31;
        backend.guid                = &guid;
        backend.iface.get_name      = empty_route_mock_backend_name;
        backend.iface.graph_compute = empty_route_mock_graph_compute;
        backend.device              = &device;
    }
};

static bool test_empty_mul_mat_id_route() {
    empty_route_mock_env mock;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        return false;
    }

    ggml_init_params weights_params{ 1024 * 1024, nullptr, true };
    ggml_context * weights_ctx = ggml_init(weights_params);
    ggml_tensor * experts = ggml_new_tensor_3d(weights_ctx, GGML_TYPE_F32, 2, 1, 4);
    ggml_backend_buffer_t weights_buffer = ggml_backend_alloc_ctx_tensors_from_buft(
        weights_ctx, ggml_backend_cpu_buffer_type());
    if (!weights_buffer) {
        ggml_free(weights_ctx);
        ggml_backend_free(cpu);
        return false;
    }
    ggml_backend_buffer_set_usage(weights_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_init_params graph_params{ 1024 * 1024, nullptr, true };
    ggml_context * graph_ctx = ggml_init(graph_params);
    ggml_tensor * activation = ggml_new_tensor_3d(graph_ctx, GGML_TYPE_F32, 2, 1, 1);
    ggml_tensor * ids = ggml_new_tensor_2d(graph_ctx, GGML_TYPE_I32, 0, 1);
    ggml_set_input(activation);
    ggml_set_input(ids);
    ggml_tensor * output = ggml_mul_mat_id(graph_ctx, experts, activation, ids);
    ggml_set_output(output);
    ggml_cgraph * graph = ggml_new_graph(graph_ctx);
    ggml_build_forward_expand(graph, output);

    ggml_backend_t backends[2] = { &mock.backend, cpu };
    ggml_backend_buffer_type_t bufts[2] = { &mock.buft, ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 64, false, true);
    const bool allocated = sched && ggml_backend_sched_alloc_graph(sched, graph);
    const bool offloaded = allocated && ggml_backend_sched_get_tensor_backend(sched, output) == &mock.backend;
    const bool computed = offloaded && ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;

    ggml_backend_sched_free(sched);
    ggml_free(graph_ctx);
    ggml_backend_buffer_free(weights_buffer);
    ggml_free(weights_ctx);
    ggml_backend_free(cpu);
    return computed;
}

struct tiny_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_tensor  * a   = nullptr;
    ggml_tensor  * b   = nullptr;
    ggml_tensor  * out = nullptr;

    void build(int n_rows, int dim) {
        free_all();
        const size_t mem = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        ggml_init_params p{ mem, nullptr, /*no_alloc=*/true };
        ctx = ggml_init(p);
        assert(ctx != nullptr);
        a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, n_rows);
        b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, n_rows);
        ggml_set_input(a);
        ggml_set_input(b);
        ggml_tensor * sum = ggml_add(ctx, a, b);
        out = ggml_scale(ctx, sum, 2.0f);
        ggml_set_output(out);
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
    }

    void free_all() {
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
            gf = nullptr;
            a = b = out = nullptr;
        }
    }

    ~tiny_graph() { free_all(); }
};

static void run_and_verify(ggml_backend_sched_t sched, tiny_graph & g, int n_rows, int dim, float base_val) {
    const size_t n = (size_t) n_rows * (size_t) dim;
    std::vector<float> va(n), vb(n), vo(n);
    for (size_t i = 0; i < n; ++i) {
        va[i] = base_val + (float) i * 0.25f;
        vb[i] = 1.5f - (float) (i % 7) * 0.1f;
    }
    ggml_backend_tensor_set(g.a, va.data(), 0, n * sizeof(float));
    ggml_backend_tensor_set(g.b, vb.data(), 0, n * sizeof(float));
    assert(ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(g.out, vo.data(), 0, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        const float exp = 2.0f * (va[i] + vb[i]);
        assert(std::fabs(vo[i] - exp) < 1e-5f);
    }
}

// Emulate a device which accepted a submission but rejected it when the
// response was read. Do not modify the shared CPU device or its registry.
static void test_sync_failure() {
    auto cpu = ggml_backend_cpu_init();
    assert(cpu);
    auto original = cpu->device;
    auto device = *original;
    auto registry = *device.reg;
    static bool fail_wait = false;
    static std::vector<ggml_backend_t> waits;
    registry.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
        if (std::strcmp(name, "ggml_backend_synchronize_checked") != 0) {
            return nullptr;
        }
        const ggml_backend_synchronize_checked_t wait = [](ggml_backend_t backend) {
            ggml_backend_synchronize(backend);
            waits.push_back(backend);
            return !fail_wait;
        };
        return reinterpret_cast<void *>(wait);
    };
    device.reg = &registry;
    cpu->device = &device;
    auto sched = ggml_backend_sched_new(&cpu, nullptr, 1, 256, false, true);
    tiny_graph g;
    g.build(4, 64);
    assert(ggml_backend_sched_alloc_graph(sched, g.gf));
    run_and_verify(sched, g, 4, 64, 1.0f);
    int delivered = 0;
    const auto count_deliveries = [](ggml_tensor *, bool ask, void * user) {
        if (!ask) {
            ++*static_cast<int *>(user);
        }
        return true;
    };
    ggml_backend_sched_set_eval_callback(sched, count_deliveries, &delivered);
    fail_wait = true;
    assert(ggml_backend_sched_graph_compute_async(sched, g.gf) == GGML_STATUS_FAILED);
    assert(delivered == 0);
    ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
    assert(ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_FAILED);
    // A graph failure can occur before the first scheduler wait. The async
    // caller must see the original error after a checked drain has run.
    const auto compute = cpu->iface.graph_compute;
    cpu->iface.graph_compute = [](ggml_backend_t, ggml_cgraph *) {
        waits.clear();
        return GGML_STATUS_FAILED;
    };
    assert(ggml_backend_sched_graph_compute_async(sched, g.gf) == GGML_STATUS_FAILED);
    assert(waits.size() == 1 && waits.front() == cpu);
    waits.clear();
    ggml_backend_sched_synchronize(sched);
    assert(waits.empty()); // void waits retain the original backend contract
    cpu->iface.graph_compute = compute;
    fail_wait = false;
    run_and_verify(sched, g, 4, 64, 2.0f);
    ggml_backend_sched_free(sched);

    // A single-buffer allocator grows automatically. Use two backends to
    // force the scheduler to synchronize before moving existing buffers.
    auto peer = ggml_backend_cpu_init();
    assert(peer);
    auto peer_device = peer->device;
    peer->device = &device;
    ggml_backend_t backends[] = { cpu, peer };
    sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, true);
    tiny_graph small, large;
    small.build(4, 64);
    large.build(64, 64);
    assert(ggml_backend_sched_alloc_graph(sched, small.gf));
    run_and_verify(sched, small, 4, 64, 3.0f);
    const auto generation = ggml_backend_sched_get_alloc_gen(sched);

    ggml_backend_sched_reset(sched);
    ggml_backend_sched_set_eval_callback(sched, count_deliveries, &delivered);
    static int submissions = 0;
    cpu->iface.graph_compute = peer->iface.graph_compute = [](ggml_backend_t, ggml_cgraph *) {
        ++submissions;
        return GGML_STATUS_FAILED;
    };
    fail_wait = true;
    waits.clear();
    assert(ggml_backend_sched_graph_compute_async(sched, large.gf) == GGML_STATUS_ALLOC_FAILED);
    // First wait rejects growth. Both backends must still be drained.
    assert((waits == std::vector<ggml_backend_t>{cpu, cpu, peer}));
    assert(submissions == 0 && delivered == 0);
    assert(ggml_backend_sched_get_alloc_gen(sched) == generation);
    assert(large.out->data == nullptr);

    // Clear the simulated error and retry the same graph with fresh inputs.
    fail_wait = false;
    cpu->iface.graph_compute = peer->iface.graph_compute = compute;
    ggml_backend_sched_reset(sched);
    assert(ggml_backend_sched_alloc_graph(sched, large.gf));
    assert(ggml_backend_sched_get_alloc_gen(sched) > generation);
    run_and_verify(sched, large, 64, 64, 4.0f);
    assert(delivered > 0);
    ggml_backend_sched_free(sched);
    waits.clear();
    peer->device = peer_device;
    ggml_backend_free(peer);
    cpu->device = original;
    ggml_backend_free(cpu);
}

// Verify direct ggml_backend_graph_compute() uses ggml_backend_synchronize_checked
// when exported and propagates checked-sync failures as GGML_STATUS_FAILED.
static void test_graph_compute_sync_failure() {
    auto cpu = ggml_backend_cpu_init();
    assert(cpu != nullptr);

    tiny_graph g;
    g.build(4, 64);
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    assert(allocr != nullptr);
    assert(ggml_gallocr_alloc_graph(allocr, g.gf));

    const size_t n = 4 * 64;
    std::vector<float> va(n), vb(n), vo(n);
    for (size_t i = 0; i < n; ++i) {
        va[i] = 1.0f + (float) i * 0.125f;
        vb[i] = 0.5f;
    }
    ggml_backend_tensor_set(g.a, va.data(), 0, n * sizeof(float));
    ggml_backend_tensor_set(g.b, vb.data(), 0, n * sizeof(float));

    auto original_device = cpu->device;
    auto original_sync   = cpu->iface.synchronize;
    auto original_comp   = cpu->iface.graph_compute;
    auto device   = *original_device;
    auto registry = *device.reg;

    static bool fail_wait = false;
    static int checked_calls = 0;
    static int void_sync_calls = 0;
    static void (*saved_sync)(ggml_backend_t) = nullptr;
    saved_sync = original_sync;

    cpu->iface.synchronize = [](ggml_backend_t backend) {
        ++void_sync_calls;
        if (saved_sync) {
            saved_sync(backend);
        }
    };
    registry.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
        if (std::strcmp(name, "ggml_backend_synchronize_checked") != 0) {
            return nullptr;
        }
        const ggml_backend_synchronize_checked_t wait = [](ggml_backend_t backend) {
            ++checked_calls;
            if (saved_sync) {
                saved_sync(backend);
            }
            return !fail_wait;
        };
        return reinterpret_cast<void *>(wait);
    };
    device.reg  = &registry;
    cpu->device = &device;

    // 1. Checked sync succeeds -> GGML_STATUS_SUCCESS, void synchronize is bypassed.
    fail_wait = false;
    checked_calls = 0;
    void_sync_calls = 0;
    assert(ggml_backend_graph_compute(cpu, g.gf) == GGML_STATUS_SUCCESS);
    assert(checked_calls == 1);
    assert(void_sync_calls == 0);
    ggml_backend_tensor_get(g.out, vo.data(), 0, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        assert(std::fabs(vo[i] - 2.0f * (va[i] + vb[i])) < 1e-5f);
    }

    // 2. Checked sync fails -> GGML_STATUS_FAILED, void synchronize is NOT used.
    fail_wait = true;
    checked_calls = 0;
    void_sync_calls = 0;
    assert(ggml_backend_graph_compute(cpu, g.gf) == GGML_STATUS_FAILED);
    assert(checked_calls == 1);
    assert(void_sync_calls == 0);

    // 3. Async compute error is preserved while checked sync still drains.
    cpu->iface.graph_compute = [](ggml_backend_t, ggml_cgraph *) {
        return GGML_STATUS_ABORTED;
    };
    checked_calls = 0;
    void_sync_calls = 0;
    assert(ggml_backend_graph_compute(cpu, g.gf) == GGML_STATUS_ABORTED);
    assert(checked_calls == 1);
    assert(void_sync_calls == 0);
    cpu->iface.graph_compute = original_comp;

    // 4. Fallback to void synchronize when registry does not export checked sync or is null.
    registry.iface.get_proc_address = nullptr;
    checked_calls = 0;
    void_sync_calls = 0;
    assert(ggml_backend_graph_compute(cpu, g.gf) == GGML_STATUS_SUCCESS);
    assert(checked_calls == 0);
    assert(void_sync_calls == 1);

    device.reg = nullptr;
    checked_calls = 0;
    void_sync_calls = 0;
    assert(ggml_backend_graph_compute(cpu, g.gf) == GGML_STATUS_SUCCESS);
    assert(checked_calls == 0);
    assert(void_sync_calls == 1);

    cpu->device = nullptr;
    checked_calls = 0;
    void_sync_calls = 0;
    assert(ggml_backend_graph_compute(cpu, g.gf) == GGML_STATUS_SUCCESS);
    assert(checked_calls == 0);
    assert(void_sync_calls == 1);

    // Restore original hooks before freeing.
    cpu->device            = original_device;
    cpu->iface.synchronize = original_sync;
    cpu->iface.graph_compute = original_comp;
    saved_sync = nullptr;
    ggml_gallocr_free(allocr);
    ggml_backend_free(cpu);
}

// When built with GGML_VULKAN=ON, verify the Vulkan registry exports
// ggml_backend_synchronize_checked and executes cleanly on any available device.
static void test_vulkan_reg_checked_sync() {
    ggml_backend_reg_t vk_reg = ggml_backend_reg_by_name("Vulkan");
    if (vk_reg == nullptr) {
        return;
    }
    auto sync_checked = reinterpret_cast<ggml_backend_synchronize_checked_t>(
        ggml_backend_reg_get_proc_address(vk_reg, "ggml_backend_synchronize_checked"));
    assert(sync_checked != nullptr);
    assert(ggml_backend_reg_get_proc_address(vk_reg, "ggml_backend_nonexistent_ext") == nullptr);

    if (ggml_backend_reg_dev_count(vk_reg) == 0) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(vk_reg, 0);
    assert(dev != nullptr);
    ggml_backend_t vk = ggml_backend_dev_init(dev, nullptr);
    assert(vk != nullptr);
    assert(sync_checked(vk));

    tiny_graph g;
    g.build(4, 64);
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(vk));
    assert(allocr != nullptr);
    assert(ggml_gallocr_alloc_graph(allocr, g.gf));

    const size_t n = 4 * 64;
    std::vector<float> va(n), vb(n), vo(n);
    for (size_t i = 0; i < n; ++i) {
        va[i] = 1.0f + (float) i * 0.125f;
        vb[i] = 0.5f;
    }
    ggml_backend_tensor_set(g.a, va.data(), 0, n * sizeof(float));
    ggml_backend_tensor_set(g.b, vb.data(), 0, n * sizeof(float));

    assert(ggml_backend_graph_compute(vk, g.gf) == GGML_STATUS_SUCCESS);
    assert(sync_checked(vk));
    ggml_backend_tensor_get(g.out, vo.data(), 0, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        assert(std::fabs(vo[i] - 2.0f * (va[i] + vb[i])) < 1e-4f);
    }

    // End-to-end fault injection across the Vulkan buffer/backend boundary:
    // verify both non-DeviceLost (mode=1) and catch(...) unknown exceptions (mode=2)
    // from buffer set/get (1D & 2D), memset, and clear propagate to
    // ggml_backend_synchronize_checked() and ggml_backend_graph_compute().
    using vk_inject_buffer_err_t = bool (*)(int);
    auto inject_buffer_err = reinterpret_cast<vk_inject_buffer_err_t>(
        ggml_backend_reg_get_proc_address(vk_reg, "ggml_backend_vk_test_inject_buffer_error_once"));
    assert(inject_buffer_err != nullptr);
    {
        constexpr int kInjectNone           = 0;
        constexpr int kInjectNonDeviceLost  = 1;
        constexpr int kInjectUnknownExcept  = 2;

        assert(!inject_buffer_err(-1));
        assert(!inject_buffer_err(99));
        assert(inject_buffer_err(kInjectNone));

        const size_t row_bytes = 64 * sizeof(float);
        std::vector<float> stale_va(n, -42.0f);
        std::vector<float> vo_sentinel(n, -999.0f);

        // 1. Non-DeviceLost buffer_set_tensor -> checked_sync fails, then recovers.
        assert(inject_buffer_err(kInjectNonDeviceLost));
        ggml_backend_tensor_set(g.a, stale_va.data(), 0, n * sizeof(float));
        assert(!sync_checked(vk));
        assert(sync_checked(vk));

        // 2. Non-DeviceLost buffer_set_tensor -> graph_compute rejects stale weights.
        assert(inject_buffer_err(kInjectNonDeviceLost));
        ggml_backend_tensor_set(g.a, stale_va.data(), 0, n * sizeof(float));
        assert(ggml_backend_graph_compute(vk, g.gf) == GGML_STATUS_FAILED);
        assert(sync_checked(vk));

        // 3. Non-DeviceLost buffer_set_tensor_2d -> checked_sync fails, then recovers.
        assert(inject_buffer_err(kInjectNonDeviceLost));
        ggml_backend_tensor_set_2d(g.a, stale_va.data(), 0, row_bytes, 4, row_bytes, row_bytes);
        assert(!sync_checked(vk));
        assert(sync_checked(vk));

        // 4. Non-DeviceLost buffer_get_tensor -> output stays stale and checked_sync fails.
        std::fill(vo_sentinel.begin(), vo_sentinel.end(), -999.0f);
        assert(inject_buffer_err(kInjectNonDeviceLost));
        ggml_backend_tensor_get(g.out, vo_sentinel.data(), 0, n * sizeof(float));
        assert(vo_sentinel[0] == -999.0f);
        assert(!sync_checked(vk));
        assert(sync_checked(vk));

        // 5. Non-DeviceLost buffer_get_tensor_2d -> checked_sync fails, then recovers.
        assert(inject_buffer_err(kInjectNonDeviceLost));
        ggml_backend_tensor_get_2d(g.out, vo_sentinel.data(), 0, row_bytes, 4, row_bytes, row_bytes);
        assert(!sync_checked(vk));
        assert(sync_checked(vk));

        // 6. Non-DeviceLost buffer_memset_tensor & buffer_clear -> checked_sync fails.
        assert(inject_buffer_err(kInjectNonDeviceLost));
        ggml_backend_tensor_memset(g.a, 0, 0, n * sizeof(float));
        assert(!sync_checked(vk));
        assert(sync_checked(vk));

        assert(inject_buffer_err(kInjectNonDeviceLost));
        ggml_backend_buffer_clear(g.a->buffer, 0);
        assert(!sync_checked(vk));
        assert(sync_checked(vk));

        // 7. catch(...) unknown exception across set/get (1D & 2D), memset, clear,
        //    including void synchronize before checked_sync (must not swallow error).
        assert(inject_buffer_err(kInjectUnknownExcept));
        ggml_backend_tensor_set(g.a, stale_va.data(), 0, n * sizeof(float));
        assert(!sync_checked(vk));
        assert(sync_checked(vk));

        assert(inject_buffer_err(kInjectUnknownExcept));
        ggml_backend_tensor_set_2d(g.a, stale_va.data(), 0, row_bytes, 4, row_bytes, row_bytes);
        assert(!sync_checked(vk));
        assert(sync_checked(vk));

        assert(inject_buffer_err(kInjectUnknownExcept));
        ggml_backend_tensor_get(g.out, vo_sentinel.data(), 0, n * sizeof(float));
        ggml_backend_synchronize(vk); // void sync must preserve pending fault
        assert(!sync_checked(vk));
        assert(sync_checked(vk));

        assert(inject_buffer_err(kInjectUnknownExcept));
        ggml_backend_tensor_get_2d(g.out, vo_sentinel.data(), 0, row_bytes, 4, row_bytes, row_bytes);
        assert(!sync_checked(vk));
        assert(sync_checked(vk));

        assert(inject_buffer_err(kInjectUnknownExcept));
        ggml_backend_tensor_memset(g.a, 0, 0, n * sizeof(float));
        assert(!sync_checked(vk));
        assert(sync_checked(vk));

        assert(inject_buffer_err(kInjectUnknownExcept));
        ggml_backend_buffer_clear(g.a->buffer, 0);
        assert(!sync_checked(vk));
        assert(sync_checked(vk));

        // 8. Cross-context & pre-init propagation: an unconsumed buffer write
        //    failure is detected by both a newly created context and an existing
        //    context, while a fresh context created after consumption starts clean.
        assert(inject_buffer_err(kInjectNonDeviceLost));
        ggml_backend_tensor_set(g.a, stale_va.data(), 0, n * sizeof(float));
        ggml_backend_t vk_preinit = ggml_backend_dev_init(dev, nullptr);
        assert(vk_preinit != nullptr);
        assert(!sync_checked(vk_preinit));
        assert(sync_checked(vk_preinit));
        assert(!sync_checked(vk));
        assert(sync_checked(vk));
        ggml_backend_t vk_fresh = ggml_backend_dev_init(dev, nullptr);
        assert(vk_fresh != nullptr);
        assert(sync_checked(vk_fresh));
        ggml_backend_free(vk_fresh);
        ggml_backend_free(vk_preinit);

        // 9. Healthy recovery after recoverable buffer faults: upload clean data,
        //    compute, checked_sync, and verify exact numerical output.
        ggml_backend_tensor_set(g.a, va.data(), 0, n * sizeof(float));
        ggml_backend_tensor_set(g.b, vb.data(), 0, n * sizeof(float));
        assert(ggml_backend_graph_compute(vk, g.gf) == GGML_STATUS_SUCCESS);
        assert(sync_checked(vk));
        std::fill(vo.begin(), vo.end(), 0.0f);
        ggml_backend_tensor_get(g.out, vo.data(), 0, n * sizeof(float));
        assert(sync_checked(vk));
        for (size_t i = 0; i < n; ++i) {
            assert(std::fabs(vo[i] - 2.0f * (va[i] + vb[i])) < 1e-4f);
        }
    }

    // End-to-end Failure Path #1: event_record transactional publish & ownership.
    // Verify failing createEvent (on re-record), signal_semaphores growth, and submit
    // keep event_synchronize bounded, surface a visible error via checked_sync, and
    // release every VkEvent handle exactly once (0 validation errors / leaks).
    using vk_inject_event_err_t = bool (*)(int);
    auto inject_event_err = reinterpret_cast<vk_inject_event_err_t>(
        ggml_backend_reg_get_proc_address(vk_reg, "ggml_backend_vk_test_inject_event_error_once"));
    assert(inject_event_err != nullptr);
    {
        constexpr int kEventNone           = 0;
        constexpr int kEventFailCreate     = 1;
        constexpr int kEventFailSignalGrow = 2;
        constexpr int kEventFailSubmit     = 3;

        assert(!inject_event_err(-1));
        assert(!inject_event_err(99));
        assert(inject_event_err(kEventNone));

        auto bounded_event_sync = [](ggml_backend_event_t ev) {
            const auto t0 = std::chrono::steady_clock::now();
            ggml_backend_event_synchronize(ev);
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            assert(elapsed_ms < 5000);
        };

        ggml_backend_event_t ev = ggml_backend_event_new(dev);
        if (ev != nullptr) {
            // 1a. First record fails at signal_semaphores grow -> bounded sync, visible error.
            assert(inject_event_err(kEventFailSignalGrow));
            ggml_backend_event_record(ev, vk);
            bounded_event_sync(ev);
            assert(!sync_checked(vk));
            assert(sync_checked(vk));

            // 1b. First record fails at submit -> newly created VkEvent destroyed once, bounded sync.
            assert(inject_event_err(kEventFailSubmit));
            ggml_backend_event_record(ev, vk);
            bounded_event_sync(ev);
            assert(!sync_checked(vk));
            assert(sync_checked(vk));

            // 1c. First record succeeds -> timeline advances to 1.
            ggml_backend_event_record(ev, vk);
            assert(sync_checked(vk));

            // 1d. Re-record fails at createEvent -> previous VkEvent NOT duplicated, bounded sync.
            assert(inject_event_err(kEventFailCreate));
            ggml_backend_event_record(ev, vk);
            bounded_event_sync(ev);
            assert(!sync_checked(vk));
            assert(sync_checked(vk));

            // 1e. Re-record succeeds -> recycles old handle into events_submitted, then sync moves
            //     it to events_free; next re-record reusing from events_free fails at submit.
            ggml_backend_event_record(ev, vk);
            bounded_event_sync(ev);
            assert(sync_checked(vk));

            assert(inject_event_err(kEventFailSubmit));
            ggml_backend_event_record(ev, vk);
            bounded_event_sync(ev);
            assert(!sync_checked(vk));
            assert(sync_checked(vk));

            // 1f. Healthy final record + sync + free (0 double-destroy / leak validation errors).
            ggml_backend_event_record(ev, vk);
            bounded_event_sync(ev);
            assert(sync_checked(vk));
            ggml_backend_event_free(ev);
        }
    }

    // End-to-end Failure Path #2: fail ONLY the second completion-fence submit
    // while the first GPU submission is outstanding.
    using vk_inject_sync_err_t = bool (*)(int);
    auto inject_sync_err = reinterpret_cast<vk_inject_sync_err_t>(
        ggml_backend_reg_get_proc_address(vk_reg, "ggml_backend_vk_test_inject_sync_error_once"));
    assert(inject_sync_err != nullptr);
    {
        constexpr int kSyncNone               = 0;
        constexpr int kSyncFailFenceRecover   = 1;
        constexpr int kSyncFailFenceAndIdle   = 2;

        assert(!inject_sync_err(-1));
        assert(!inject_sync_err(99));
        assert(inject_sync_err(kSyncNone));

        // 2a. First submit outstanding; ONLY second completion-fence submit fails;
        //     fallback waitIdle establishes completion before pool reset.
        ggml_backend_tensor_set(g.a, va.data(), 0, n * sizeof(float));
        ggml_backend_tensor_set(g.b, vb.data(), 0, n * sizeof(float));
        assert(ggml_backend_graph_compute_async(vk, g.gf) == GGML_STATUS_SUCCESS);
        assert(inject_sync_err(kSyncFailFenceRecover));
        assert(!sync_checked(vk));
        assert(sync_checked(vk));
        // Verify the first submit genuinely completed via fallback waitIdle.
        std::fill(vo.begin(), vo.end(), 0.0f);
        ggml_backend_tensor_get(g.out, vo.data(), 0, n * sizeof(float));
        assert(sync_checked(vk));
        for (size_t i = 0; i < n; ++i) {
            assert(std::fabs(vo[i] - 2.0f * (va[i] + vb[i])) < 1e-4f);
        }

        // Pool & mapped buffers are safe to reuse after verified completion.
        ggml_backend_tensor_set(g.a, va.data(), 0, n * sizeof(float));
        ggml_backend_tensor_set(g.b, vb.data(), 0, n * sizeof(float));
        std::fill(vo.begin(), vo.end(), 0.0f);
        assert(ggml_backend_graph_compute(vk, g.gf) == GGML_STATUS_SUCCESS);
        assert(sync_checked(vk));
        ggml_backend_tensor_get(g.out, vo.data(), 0, n * sizeof(float));
        assert(sync_checked(vk));
        for (size_t i = 0; i < n; ++i) {
            assert(std::fabs(vo[i] - 2.0f * (va[i] + vb[i])) < 1e-4f);
        }

        // 2b. First submit outstanding; second submit AND fallback waitIdle fail ->
        //     context is retired without resetting in-use pool; peer context stays healthy.
        ggml_backend_t vk_retire = ggml_backend_dev_init(dev, nullptr);
        assert(vk_retire != nullptr);
        tiny_graph g_ret;
        g_ret.build(4, 64);
        ggml_gallocr_t ret_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(vk_retire));
        assert(ret_allocr != nullptr);
        assert(ggml_gallocr_alloc_graph(ret_allocr, g_ret.gf));
        ggml_backend_tensor_set(g_ret.a, va.data(), 0, n * sizeof(float));
        ggml_backend_tensor_set(g_ret.b, vb.data(), 0, n * sizeof(float));

        assert(ggml_backend_graph_compute_async(vk_retire, g_ret.gf) == GGML_STATUS_SUCCESS);
        assert(inject_sync_err(kSyncFailFenceAndIdle));
        assert(!sync_checked(vk_retire));

        // Retired context must reject subsequent syncs & graph computes stickily.
        assert(!sync_checked(vk_retire));
        assert(ggml_backend_graph_compute(vk_retire, g_ret.gf) == GGML_STATUS_FAILED);
        assert(!sync_checked(vk_retire));

        // Device was NOT falsely branded device_lost: peer context vk still runs cleanly.
        ggml_backend_tensor_set(g.a, va.data(), 0, n * sizeof(float));
        ggml_backend_tensor_set(g.b, vb.data(), 0, n * sizeof(float));
        assert(ggml_backend_graph_compute(vk, g.gf) == GGML_STATUS_SUCCESS);
        assert(sync_checked(vk));
        std::fill(vo.begin(), vo.end(), 0.0f);
        ggml_backend_tensor_get(g.out, vo.data(), 0, n * sizeof(float));
        assert(sync_checked(vk));
        for (size_t i = 0; i < n; ++i) {
            assert(std::fabs(vo[i] - 2.0f * (va[i] + vb[i])) < 1e-4f);
        }

        ggml_backend_free(vk_retire);
        ggml_gallocr_free(ret_allocr);
    }

    ggml_gallocr_free(allocr);
    ggml_backend_free(vk);
}

static void test_parallel_event_sync_checked_failure(bool non_input_b) {
    auto cpu = ggml_backend_cpu_init();
    assert(cpu != nullptr);

    struct mock_event_state {
        int recorded = 0;
        int checked_waits = 0;
        int void_waits = 0;
        int device_waits = 0;
        bool fail_event_wait = false;
        bool fail_non_input_wait = false;
    };
    static mock_event_state ev_state;
    ev_state = {};

    auto orig_dev  = cpu->device;
    auto orig_iface = cpu->iface;
    static ggml_backend_buffer_type custom_buft;
    custom_buft = *ggml_backend_cpu_buffer_type();
    auto dev  = *orig_dev;
    auto reg  = *dev.reg;

    custom_buft.device = &dev;
    dev.iface.get_type = [](ggml_backend_dev_t) -> enum ggml_backend_dev_type {
        return GGML_BACKEND_DEVICE_TYPE_ACCEL;
    };
    dev.iface.get_buffer_type = [](ggml_backend_dev_t) -> ggml_backend_buffer_type_t {
        return &custom_buft;
    };
    dev.iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t buft) -> bool {
        return buft == &custom_buft;
    };
    dev.iface.event_new = [](ggml_backend_dev_t d) -> ggml_backend_event_t {
        auto * ev = new ggml_backend_event { d, &ev_state };
        return ev;
    };
    dev.iface.event_free = [](ggml_backend_dev_t, ggml_backend_event_t ev) {
        delete ev;
    };
    dev.iface.event_synchronize = [](ggml_backend_dev_t, ggml_backend_event_t) {
        ++ev_state.void_waits;
    };
    cpu->iface.event_record = [](ggml_backend_t, ggml_backend_event_t) {
        ++ev_state.recorded;
    };
    cpu->iface.event_wait = [](ggml_backend_t, ggml_backend_event_t) {
        ++ev_state.device_waits;
    };
    cpu->iface.cpy_tensor_async = nullptr;

    reg.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
        if (std::strcmp(name, "ggml_backend_synchronize_checked") == 0) {
            const ggml_backend_synchronize_checked_t fn = [](ggml_backend_t) { return true; };
            return reinterpret_cast<void *>(fn);
        }
        if (std::strcmp(name, "ggml_backend_event_synchronize_checked") == 0) {
            const ggml_backend_event_synchronize_checked_t fn = [](ggml_backend_event_t ev) {
                assert(ev != nullptr && ev->context == &ev_state);
                ++ev_state.checked_waits;
                // Only the non-input path calls event_wait before the host copy.
                if (ev_state.fail_non_input_wait && ev_state.device_waits != 0) {
                    assert(ev_state.checked_waits == 2);
                    return false;
                }
                return !ev_state.fail_event_wait;
            };
            return reinterpret_cast<void *>(fn);
        }
        return nullptr;
    };
    dev.reg = &reg;
    cpu->device = &dev;

    // Two backends with distinct buffer types: peer (CPU) produces inputs for
    // cpu (mock accel). Run the original two-input case and a mixed case
    // where b must use the synchronous copy fallback (no cpy_tensor_async).
    auto peer = ggml_backend_cpu_init();
    assert(peer != nullptr);
    ggml_backend_t backends[2] = { cpu, peer };
    ggml_backend_buffer_type_t bufts[2] = { &custom_buft, ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 256, /*parallel=*/true, /*op_offload=*/true);
    assert(sched != nullptr);
    assert(ggml_backend_sched_get_n_copies(sched) > 1);

    tiny_graph g;
    g.build(4, 64);
    if (non_input_b) {
        g.b->flags &= ~GGML_TENSOR_FLAG_INPUT;
    }
    ggml_backend_sched_set_tensor_backend(sched, g.a, peer);
    ggml_backend_sched_set_tensor_backend(sched, g.b, peer);
    ggml_backend_sched_set_tensor_backend(sched, g.out, cpu);
    assert(ggml_backend_sched_alloc_graph(sched, g.gf));

    const size_t n = 4 * 64;
    std::vector<float> va(n, 1.0f), vb(n, 2.0f), vo(n, 0.0f);
    ggml_backend_tensor_set(g.a, va.data(), 0, n * sizeof(float));
    ggml_backend_tensor_set(g.b, vb.data(), 0, n * sizeof(float));

    // 1. Both copies must use checked_event_sync, never void event_synchronize.
    assert(ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS);
    assert(ev_state.checked_waits == 2);
    assert(ev_state.device_waits == (non_input_b ? 1 : 0));
    assert(ev_state.recorded == 1);
    assert(ev_state.void_waits == 0);
    ggml_backend_tensor_get(g.out, vo.data(), 0, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        assert(std::fabs(vo[i] - 6.0f) < 1e-5f);
    }

    // 2. Fail on a in the original case. In the mixed case let a succeed,
    //    then fail only b's checked event wait, keeping backend sync healthy.
    std::vector<float> va_poison(n, 99.0f), vb_poison(n, 99.0f);
    ggml_backend_tensor_set(g.a, va_poison.data(), 0, n * sizeof(float));
    ggml_backend_tensor_set(g.b, vb_poison.data(), 0, n * sizeof(float));
    ev_state = {};
    ev_state.fail_event_wait = !non_input_b;
    ev_state.fail_non_input_wait = non_input_b;
    assert(ggml_backend_sched_graph_compute_async(sched, g.gf) == GGML_STATUS_FAILED);
    assert(ev_state.recorded == 0);
    assert(ev_state.checked_waits == (non_input_b ? 2 : 1));
    assert(ev_state.device_waits == (non_input_b ? 1 : 0));
    assert(ev_state.void_waits == 0);
    ggml_backend_tensor_get(g.out, vo.data(), 0, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        assert(std::fabs(vo[i] - 6.0f) < 1e-5f);
    }

    // 3. Use fresh values for both inputs so stale copies or a cached output fail the retry.
    std::fill(va.begin(), va.end(), 3.0f);
    std::fill(vb.begin(), vb.end(), 5.0f);
    ggml_backend_tensor_set(g.a, va.data(), 0, n * sizeof(float));
    ggml_backend_tensor_set(g.b, vb.data(), 0, n * sizeof(float));
    ev_state = {};
    assert(ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS);
    assert(ev_state.checked_waits == 2);
    assert(ev_state.device_waits == (non_input_b ? 1 : 0));
    assert(ev_state.recorded == 1);
    assert(ev_state.void_waits == 0);
    ggml_backend_tensor_get(g.out, vo.data(), 0, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        assert(std::fabs(vo[i] - 16.0f) < 1e-5f);
    }

    ggml_backend_sched_free(sched);
    ggml_backend_free(peer);
    cpu->device = orig_dev;
    cpu->iface  = orig_iface;
    ggml_backend_free(cpu);
}


} // namespace

int main() {
    test_sync_failure();
    test_graph_compute_sync_failure();
    test_vulkan_reg_checked_sync();
    test_parallel_event_sync_checked_failure(/*non_input_b=*/false);
    test_parallel_event_sync_checked_failure(/*non_input_b=*/true);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    assert(cpu != nullptr);

    ggml_backend_t backends[1] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, 256, /*parallel=*/false, /*op_offload=*/true);
    assert(sched != nullptr);

    // Reserve worst-case graph (16 rows x 64) so smaller decode graphs never reallocate buffers.
    tiny_graph g_reserve;
    g_reserve.build(16, 64);
    assert(ggml_backend_sched_reserve(sched, g_reserve.gf));
    const uint64_t gen_after_reserve = ggml_backend_sched_get_alloc_gen(sched);
    assert(gen_after_reserve >= 1);

    // Build and allocate two decode graphs into two distinct slots:
    //   slot A (currently in sched): 4 rows x 64
    //   slot B (stored in slot_b):   7 rows x 64
    tiny_graph g4, g7;
    g4.build(4, 64);
    ggml_backend_sched_reset(sched);
    assert(ggml_backend_sched_alloc_graph(sched, g4.gf));
    const uint64_t gen4 = ggml_backend_sched_get_alloc_gen(sched);
    assert(gen4 == gen_after_reserve);

    ggml_backend_sched_graph_slot_t slot_b = ggml_backend_sched_slot_new(sched, 1024 * 1024);
    assert(slot_b != nullptr);

    // Swap slot_b into sched, build/alloc g7
    ggml_backend_sched_slot_swap(sched, slot_b);
    g7.build(7, 64);
    ggml_backend_sched_reset(sched);
    assert(ggml_backend_sched_alloc_graph(sched, g7.gf));
    const uint64_t gen7 = ggml_backend_sched_get_alloc_gen(sched);
    assert(gen7 == gen_after_reserve);

    // Alternate executing g7 and g4 multiple times via O(1) slot_swap without reallocating!
    for (int iter = 0; iter < 5; ++iter) {
        run_and_verify(sched, g7, 7, 64, 10.0f + (float) iter);
        ggml_backend_sched_slot_swap(sched, slot_b);
        run_and_verify(sched, g4, 4, 64, -3.0f + (float) iter);
        ggml_backend_sched_slot_swap(sched, slot_b);
    }
    assert(ggml_backend_sched_get_alloc_gen(sched) == gen_after_reserve);

    // Force a larger graph (64 rows x 64) that triggers buffer reallocation -> alloc_gen MUST bump!
    // First swap slot A back into sched so sched owns its original context_buffer.
    ggml_backend_sched_slot_swap(sched, slot_b);
    tiny_graph g64;
    g64.build(64, 64);
    ggml_backend_sched_reset(sched);
    assert(ggml_backend_sched_alloc_graph(sched, g64.gf));
    const uint64_t gen64 = ggml_backend_sched_get_alloc_gen(sched);
    assert(gen64 > gen_after_reserve);
    run_and_verify(sched, g64, 64, 64, 1.0f);

    ggml_backend_sched_slot_free(slot_b);
    ggml_backend_sched_free(sched);

    // Also verify parallel=true (n_copies=2, dual-HTP pipeline_parallel mode) slot swapping.
    {
        ggml_backend_sched_t psched = ggml_backend_sched_new(backends, nullptr, 1, 256, /*parallel=*/true, /*op_offload=*/true);
        assert(psched != nullptr);
        assert(ggml_backend_sched_get_n_copies(psched) > 1);

        tiny_graph pg_res;
        pg_res.build(16, 64);
        assert(ggml_backend_sched_reserve(psched, pg_res.gf));
        const uint64_t pgen = ggml_backend_sched_get_alloc_gen(psched);

        tiny_graph pg3, pg6;
        pg3.build(3, 64);
        ggml_backend_sched_reset(psched);
        assert(ggml_backend_sched_alloc_graph(psched, pg3.gf));

        ggml_backend_sched_graph_slot_t pslot = ggml_backend_sched_slot_new(psched, 4u * 1024u * 1024u * (size_t) ggml_backend_sched_get_n_copies(psched));
        assert(pslot != nullptr);
        ggml_backend_sched_slot_swap(psched, pslot);

        pg6.build(6, 64);
        ggml_backend_sched_reset(psched);
        assert(ggml_backend_sched_alloc_graph(psched, pg6.gf));
        assert(ggml_backend_sched_get_alloc_gen(psched) == pgen);

        for (int iter = 0; iter < 4; ++iter) {
            run_and_verify(psched, pg6, 6, 64, 5.0f + (float) iter);
            ggml_backend_sched_synchronize(psched);
            ggml_backend_sched_slot_swap(psched, pslot);
            run_and_verify(psched, pg3, 3, 64, -1.0f + (float) iter);
            ggml_backend_sched_synchronize(psched);
            ggml_backend_sched_slot_swap(psched, pslot);
        }
        ggml_backend_sched_synchronize(psched);
        ggml_backend_sched_slot_swap(psched, pslot);
        ggml_backend_sched_slot_free(pslot);
        const uint64_t pgen_before_recreate = ggml_backend_sched_get_alloc_gen(psched);
        ggml_backend_sched_free(psched);

        // Verify process-global monotonic alloc_gen across recreated sched instances
        // (simulating shrink_elastic_compute() recreating sched without generation collision).
        ggml_backend_sched_t sched_reborn = ggml_backend_sched_new(backends, nullptr, 1, 256, /*parallel=*/false, /*op_offload=*/true);
        assert(sched_reborn != nullptr);
        const uint64_t gen_reborn_init = ggml_backend_sched_get_alloc_gen(sched_reborn);
        assert(gen_reborn_init > pgen_before_recreate);
        assert(gen_reborn_init > gen64);

        tiny_graph gr;
        gr.build(4, 64);
        assert(ggml_backend_sched_reserve(sched_reborn, gr.gf));
        const uint64_t gen_reborn_res = ggml_backend_sched_get_alloc_gen(sched_reborn);
        assert(gen_reborn_res >= gen_reborn_init);
        ggml_backend_sched_reset(sched_reborn);
        assert(ggml_backend_sched_alloc_graph(sched_reborn, gr.gf));
        run_and_verify(sched_reborn, gr, 4, 64, 2.0f);
        ggml_backend_sched_free(sched_reborn);
    }

    ggml_backend_free(cpu);

    // Verify that cb_eval sub-views receive deterministic, non-zero bit-63 UIDs
    // across repeated runs of cached graph slots (enabling backend graph-cache hits).
    {
        struct uid_spy_state {
            enum ggml_status (*orig_compute)(ggml_backend_t, struct ggml_cgraph *) = nullptr;
            std::vector<uint64_t> uids;
        };
        static uid_spy_state spy;

        ggml_backend_t spy_cpu = ggml_backend_cpu_init();
        assert(spy_cpu != nullptr);
        spy.orig_compute = spy_cpu->iface.graph_compute;
        spy_cpu->iface.graph_compute = [](ggml_backend_t backend, struct ggml_cgraph * cgraph) -> enum ggml_status {
            spy.uids.push_back(cgraph->uid);
            return spy.orig_compute(backend, cgraph);
        };

        ggml_backend_t spy_backends[1] = { spy_cpu };
        ggml_backend_sched_t csched = ggml_backend_sched_new(spy_backends, nullptr, 1, 256, /*parallel=*/false, /*op_offload=*/true);
        assert(csched != nullptr);

        tiny_graph g_res;
        g_res.build(16, 64);
        assert(ggml_backend_sched_reserve(csched, g_res.gf));

        tiny_graph ga, gb;
        ga.build(4, 64);
        ggml_backend_sched_reset(csched);
        assert(ggml_backend_sched_alloc_graph(csched, ga.gf));

        ggml_backend_sched_graph_slot_t slot_gb = ggml_backend_sched_slot_new(csched, 1024 * 1024);
        assert(slot_gb != nullptr);
        ggml_backend_sched_slot_swap(csched, slot_gb);
        gb.build(6, 64);
        ggml_backend_sched_reset(csched);
        assert(ggml_backend_sched_alloc_graph(csched, gb.gf));

        // Force per-node sub-views (ADD and SCALE split into two sub-views).
        // Returning true when ask==false tells the scheduler to continue executing.
        auto per_node_cb = [](struct ggml_tensor *, bool, void *) -> bool {
            return true;
        };
        ggml_backend_sched_set_eval_callback(csched, per_node_cb, nullptr);

        spy.uids.clear();
        run_and_verify(csched, gb, 6, 64, 1.0f);
        const std::vector<uint64_t> gb_run1 = spy.uids;
        assert(gb_run1.size() == 2);
        assert((gb_run1[0] & (UINT64_C(1) << 63)) != 0);
        assert((gb_run1[1] & (UINT64_C(1) << 63)) != 0);
        assert(gb_run1[0] != gb_run1[1]);

        // Re-running the same slot must yield identical sub-view UIDs.
        spy.uids.clear();
        run_and_verify(csched, gb, 6, 64, 2.0f);
        assert(spy.uids == gb_run1);

        // Swapping to slot A must yield distinct sub-view UIDs, and swapping back
        // to slot B must reproduce gb_run1.
        ggml_backend_sched_slot_swap(csched, slot_gb);
        spy.uids.clear();
        run_and_verify(csched, ga, 4, 64, 3.0f);
        const std::vector<uint64_t> ga_run1 = spy.uids;
        assert(ga_run1.size() == 2);
        assert((ga_run1[0] & (UINT64_C(1) << 63)) != 0);
        assert(ga_run1[0] != gb_run1[0]);
        assert(ga_run1[1] != gb_run1[1]);

        ggml_backend_sched_slot_swap(csched, slot_gb);
        spy.uids.clear();
        run_and_verify(csched, gb, 6, 64, 4.0f);
        assert(spy.uids == gb_run1);

        // Full-split callback (ask=false -> single view [0..n_nodes-1]) keeps original UID (bit 63 clear).
        auto full_split_cb = [](struct ggml_tensor *, bool, void *) -> bool {
            return false;
        };
        ggml_backend_sched_set_eval_callback(csched, full_split_cb, nullptr);
        spy.uids.clear();
        run_and_verify(csched, gb, 6, 64, 5.0f);
        assert(spy.uids.size() == 1);
        assert(spy.uids[0] != 0);
        assert((spy.uids[0] & (UINT64_C(1) << 63)) == 0);

        ggml_backend_sched_slot_swap(csched, slot_gb);
        ggml_backend_sched_slot_free(slot_gb);
        ggml_backend_sched_free(csched);

        // Regression: verify pre-diffusing split->graph.uid prevents linear XOR
        // cancellation collisions such as (uid=2, j0=0, j1=251) vs (uid=3, j0=0, j1=250).
        {
            assert((2ULL ^ 251ULL) == (3ULL ^ 250ULL));
            const uint64_t u2_251 = ggml_graph_subview_uid(2, 0, 251);
            const uint64_t u3_250 = ggml_graph_subview_uid(3, 0, 250);
            assert((u2_251 & (UINT64_C(1) << 63)) != 0);
            assert((u3_250 & (UINT64_C(1) << 63)) != 0);
            assert(u2_251 != u3_250);

            // End-to-end scheduler check on two real allocated splits whose raw XOR
            // (full_uid ^ j1) matches identically.
            struct chain_graph {
                ggml_context * ctx = nullptr;
                ggml_cgraph  * gf  = nullptr;
                ggml_tensor  * in  = nullptr;
                std::vector<ggml_tensor *> nodes;
                void build(int n_ops) {
                    const size_t mem = ggml_tensor_overhead() * (size_t) (n_ops + 32) + ggml_graph_overhead_custom(512, false);
                    ggml_init_params p{ mem, nullptr, /*no_alloc=*/true };
                    ctx = ggml_init(p);
                    assert(ctx != nullptr);
                    in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
                    ggml_set_input(in);
                    ggml_tensor * cur = in;
                    nodes.reserve(n_ops);
                    for (int i = 0; i < n_ops; ++i) {
                        cur = ggml_scale(ctx, cur, 1.0f);
                        nodes.push_back(cur);
                    }
                    ggml_set_output(cur);
                    gf = ggml_new_graph_custom(ctx, 512, false);
                    ggml_build_forward_expand(gf, cur);
                    assert(ggml_graph_n_nodes(gf) == n_ops);
                }
                ~chain_graph() { if (ctx) ggml_free(ctx); }
            };

            ggml_backend_sched_t col_sched = ggml_backend_sched_new(spy_backends, nullptr, 1, 512, /*parallel=*/false, /*op_offload=*/true);
            assert(col_sched != nullptr);

            chain_graph cg[2];
            cg[0].build(256);
            cg[1].build(256);

            uint64_t full_uids[2] = { 0, 0 };
            const float zeros[4] = { 0, 0, 0, 0 };
            auto stop_at_cb = [](struct ggml_tensor * t, bool ask, void * ud) -> bool {
                if (!ask) return true;
                return t == static_cast<struct ggml_tensor *>(ud);
            };

            // Allocate cg[0] in slot 0 and cg[1] in a second slot so both stay live.
            ggml_backend_sched_reset(col_sched);
            assert(ggml_backend_sched_alloc_graph(col_sched, cg[0].gf));
            ggml_backend_tensor_set(cg[0].in, zeros, 0, sizeof(zeros));
            ggml_backend_sched_set_eval_callback(col_sched, full_split_cb, nullptr);
            spy.uids.clear();
            assert(ggml_backend_sched_graph_compute(col_sched, cg[0].gf) == GGML_STATUS_SUCCESS);
            assert(spy.uids.size() == 1);
            full_uids[0] = spy.uids[0];

            ggml_backend_sched_graph_slot_t slot1 = ggml_backend_sched_slot_new(col_sched, 1024 * 1024);
            assert(slot1 != nullptr);
            ggml_backend_sched_slot_swap(col_sched, slot1);
            ggml_backend_sched_reset(col_sched);
            assert(ggml_backend_sched_alloc_graph(col_sched, cg[1].gf));
            ggml_backend_tensor_set(cg[1].in, zeros, 0, sizeof(zeros));
            ggml_backend_sched_set_eval_callback(col_sched, full_split_cb, nullptr);
            spy.uids.clear();
            assert(ggml_backend_sched_graph_compute(col_sched, cg[1].gf) == GGML_STATUS_SUCCESS);
            assert(spy.uids.size() == 1);
            full_uids[1] = spy.uids[0];

            // Choose j1_a = 251 and j1_b such that (full_uids[0] ^ j1_a) == (full_uids[1] ^ j1_b).
            const int j1_a = 251;
            const int j1_b = (int) (251ULL ^ full_uids[0] ^ full_uids[1]);
            assert(j1_b >= 0 && j1_b < 255);
            assert((full_uids[0] ^ (uint64_t) j1_a) == (full_uids[1] ^ (uint64_t) j1_b));

            // Run cg[1] sliced at [0..j1_b]
            ggml_backend_sched_set_eval_callback(col_sched, stop_at_cb, cg[1].nodes[j1_b]);
            spy.uids.clear();
            assert(ggml_backend_sched_graph_compute(col_sched, cg[1].gf) == GGML_STATUS_SUCCESS);
            assert(spy.uids.size() == 2);
            const uint64_t sv_b = spy.uids[0];
            assert(sv_b == ggml_graph_subview_uid(full_uids[1], 0, j1_b));

            // Swap back to cg[0] and run sliced at [0..j1_a]
            ggml_backend_sched_slot_swap(col_sched, slot1);
            ggml_backend_sched_set_eval_callback(col_sched, stop_at_cb, cg[0].nodes[j1_a]);
            spy.uids.clear();
            assert(ggml_backend_sched_graph_compute(col_sched, cg[0].gf) == GGML_STATUS_SUCCESS);
            assert(spy.uids.size() == 2);
            const uint64_t sv_a = spy.uids[0];
            assert(sv_a == ggml_graph_subview_uid(full_uids[0], 0, j1_a));
            assert(sv_a != sv_b);

            ggml_backend_sched_slot_free(slot1);
            ggml_backend_sched_free(col_sched);
        }

        spy_cpu->iface.graph_compute = spy.orig_compute;
        ggml_backend_free(spy_cpu);
    }

    assert(test_empty_mul_mat_id_route());
    std::printf("[PASS] empty MUL_MAT_ID route does not scan past the expert bitset\n");

    std::printf("[PASS] test_sched_graph_cache (multi-slot swap serial & parallel, bit-exact alternating eval, global monotonic alloc_gen, cb_eval sub-view UID stability)\n");
    return 0;
}
