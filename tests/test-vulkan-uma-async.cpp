// Run once with default settings, then in a fresh process with
// GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1. GGML does not expose the selected queues.
#include "ggml-cpp.h"
#include "ggml-vulkan.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static constexpr float guard = -65536.0f;
static constexpr int passes = 8;

static int run(ggml_backend_t backend, size_t n, int repeats, bool pinned) {
    constexpr size_t nodes = 32;
    const size_t bytes = n * sizeof(float);
    ggml_context_ptr ctx(ggml_init({nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false),
                                    nullptr, true}));
    if (!ctx) return 2;
    auto * graph = ggml_new_graph_custom(ctx.get(), nodes, false);
    auto * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    auto * spare = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    auto * y = x;
    // Every ADD reads x. Overwriting x before the final dispatch changes y.
    for (int i = 0; i < passes; ++i) {
        y = ggml_add(ctx.get(), y, x);
        if (!ggml_backend_supports_op(backend, y)) return 77;
    }
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr device(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!device || ggml_backend_buffer_get_type(device.get()) != ggml_backend_get_default_buffer_type(backend)) {
        std::fprintf(stderr, "Device tensor allocation failed\n");
        return 2;
    }

    // Only the data arguments of get/set use host memory. x, y and spare stay on Vulkan.
    ggml_backend_buffer_ptr host;
    std::vector<float> pageable;
    float * src;
    if (pinned) {
        const auto type = ggml_backend_vk_host_buffer_type();
        host.reset(ggml_backend_buft_alloc_buffer(type, 2 * bytes));
        if (!host || ggml_backend_buffer_get_type(host.get()) != type || !ggml_backend_buffer_is_host(host.get())) {
            std::fprintf(stderr, "SKIP Vulkan pinned allocation unavailable or fell back to CPU\n");
            return 77;
        }
        src = static_cast<float *>(ggml_backend_buffer_get_base(host.get()));
    } else {
        pageable.resize(2 * n);
        src = pageable.data();
    }
    if (!src) return 2;
    float * dst = src + n;
    std::vector<float> input(n), computed(n), actual(n), expected(n), plain(n);
    const char * mode = pinned ? "pinned" : "pageable";
    std::printf("RUN host=%s bytes=%zu repeats=%d tensor=%s\n", mode, bytes, repeats,
                ggml_backend_buffer_name(device.get()));

    enum Test { idle, raw, war, waw, set_get, get_set, mixed, strided };
    const char * names[] = {"idle-set-get", "compute-get", "compute-set-input", "compute-set-output",
                            "compute-spare-set-get", "compute-get-set", "compute-set-pageable-get", "compute-2d"};
    int checks = 0, errors = 0;
    for (int r = 0; r < repeats; ++r) {
        for (size_t i = 0; i < n; ++i) {
            input[i] = float(1 + (i + 13 * r) % 1021);
            computed[i] = input[i] * (passes + 1);
            src[i] = -float(1 + (7 * i + 19 * r) % 1009);
        }
        for (Test test : {idle, raw, war, waw, set_get, get_set, mixed, strided}) {
            if (test == mixed && !pinned) continue;
            std::fill_n(dst, n, guard);
            std::fill_n(plain.data(), n, guard);
            ggml_backend_tensor_set(x, input.data(), 0, bytes);
            ggml_backend_tensor_set(y, plain.data(), 0, bytes);
            ggml_backend_tensor_set(spare, plain.data(), 0, bytes);
            if (test != idle && ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
                ggml_backend_synchronize(backend);
                std::fprintf(stderr, "GPU graph failed in %s\n", names[test]);
                return 2;
            }

            constexpr size_t width = 16, tensor_step = 32, host_step = 24, offset = 4;
            const size_t rows = std::min<size_t>(128, n / tensor_step);
            switch (test) {
                case idle:
                case set_get:
                case mixed:
                    ggml_backend_tensor_set_async(backend, spare, src, 0, bytes);
                    ggml_backend_tensor_get_async(backend, spare, test == mixed ? plain.data() : dst, 0, bytes);
                    break;
                case raw:
                case get_set:
                    ggml_backend_tensor_get_async(backend, y, dst, 0, bytes);
                    if (test == get_set) ggml_backend_tensor_set_async(backend, y, src, 0, bytes);
                    break;
                case war:
                case waw:
                    ggml_backend_tensor_set_async(backend, test == war ? x : y, src, 0, bytes);
                    break;
                case strided:
                    ggml_backend_tensor_set_2d_async(backend, y, src, offset * sizeof(float), width * sizeof(float),
                                                     rows, tensor_step * sizeof(float), host_step * sizeof(float));
                    ggml_backend_tensor_get_2d_async(backend, y, dst, offset * sizeof(float), width * sizeof(float),
                                                     rows, tensor_step * sizeof(float), host_step * sizeof(float));
                    break;
            }
            ggml_backend_synchronize(backend);

            auto check = [&](const char * which, const float * got, const float * want) {
                ++checks;
                for (size_t i = 0; i < n; ++i) {
                    if (got[i] != want[i]) {
                        if (errors++ < 12) {
                            std::fprintf(stderr, "FAIL %s host=%s bytes=%zu round=%d %s[%zu] got=%g expected=%g\n",
                                         names[test], mode, bytes, r, which, i, got[i], want[i]);
                        }
                        break;
                    }
                }
            };
            if (test == idle || test == set_get || test == mixed) {
                check("download", test == mixed ? plain.data() : dst, src);
                ggml_backend_tensor_get(spare, actual.data(), 0, bytes);
                check("spare", actual.data(), src);
            }
            if (test == idle) continue;
            if (test == raw || test == get_set) check("download", dst, computed.data());
            if (test == war) {
                ggml_backend_tensor_get(x, actual.data(), 0, bytes);
                check("input", actual.data(), src);
            }
            expected = computed;
            if (test == strided) {
                for (size_t row = 0; row < rows; ++row) {
                    std::copy_n(src + row * host_step, width, expected.data() + offset + row * tensor_step);
                    std::copy_n(src + row * host_step, width, plain.data() + row * host_step);
                }
                check("strided-download-and-guards", dst, plain.data());
            }
            ggml_backend_tensor_get(y, actual.data(), 0, bytes);
            check("output", actual.data(), (test == waw || test == get_set) ? src : expected.data());
        }
    }
    std::printf("%s host=%s bytes=%zu checks=%d failed=%d\n", errors ? "FAIL" : "PASS", mode, bytes, checks, errors);
    return errors ? 1 : 0;
}

static bool test_copy_types(ggml_backend_t backend) {
    constexpr size_t nodes = 32;
    ggml_context_ptr ctx(ggml_init({nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false),
                                    nullptr, true}));
    if (!ctx) return false;
    auto * graph = ggml_new_graph_custom(ctx.get(), nodes, false);

    auto * i64 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 32);
    auto * i64_dst = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 32);
    auto * f64 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F64, 32);
    auto * i8 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 32);
    auto * f16 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, 32);
    auto * bf16 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_BF16, 32);
    auto * mxfp4 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_MXFP4, 32);
    auto * q4 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, 32, 4);
    auto * q4_strided = ggml_view_2d(ctx.get(), q4, 32, 2, 2 * q4->nb[1], 0);
    ggml_tensor * rejected[] = {
        ggml_cpy(ctx.get(), i64, i64_dst),
        ggml_cont(ctx.get(), i64),
        ggml_dup(ctx.get(), i64),
        ggml_dup(ctx.get(), f64),
        ggml_dup(ctx.get(), i8),
        ggml_cpy(ctx.get(), f16, bf16),
        ggml_dup(ctx.get(), mxfp4),
        ggml_cont(ctx.get(), q4_strided),
    };
    auto * f32 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 32);
    auto * f32_copy = ggml_dup(ctx.get(), f32);
    auto * f16_copy = ggml_cpy(ctx.get(), f32, f16);
    auto * q4_copy = ggml_dup(ctx.get(), q4);

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) return false;

    for (auto * op : rejected) {
        if (ggml_backend_supports_op(backend, op)) {
            std::fprintf(stderr, "Vulkan unexpectedly admitted %s %s -> %s\n", ggml_op_name(op->op),
                         ggml_type_name(op->src[0]->type), ggml_type_name(op->type));
            return false;
        }
        ggml_graph_clear(graph);
        ggml_build_forward_expand(graph, op);
        if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_FAILED) {
            std::fprintf(stderr, "Vulkan direct %s %s -> %s did not return GGML_STATUS_FAILED\n",
                         ggml_op_name(op->op), ggml_type_name(op->src[0]->type), ggml_type_name(op->type));
            return false;
        }
    }

    for (auto * op : {f32_copy, f16_copy, q4_copy}) {
        if (!ggml_backend_supports_op(backend, op)) {
            std::fprintf(stderr, "Vulkan rejected supported %s %s -> %s\n", ggml_op_name(op->op),
                         ggml_type_name(op->src[0]->type), ggml_type_name(op->type));
            return false;
        }
    }

    float input[32], output[32];
    for (size_t i = 0; i < 32; ++i) {
        input[i] = float(i) - 16.0f;
    }
    ggml_backend_tensor_set(f32, input, 0, sizeof(input));
    ggml_graph_clear(graph);
    ggml_build_forward_expand(graph, f32_copy);
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "Vulkan F32 copy failed after a rejected graph\n");
        return false;
    }
    ggml_backend_tensor_get(f32_copy, output, 0, sizeof(output));
    if (!std::equal(input, input + 32, output)) {
        std::fprintf(stderr, "Vulkan F32 copy produced incorrect data\n");
        return false;
    }

    std::printf("PASS Vulkan copy types: 8 rejected by admission and direct compute, "
                "3 supported, F32 copy verified after failure\n");
    return true;
}

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const int repeats = argc == 2 ? std::atoi(argv[1]) : 8;
    if (argc > 2 || repeats < 1 || repeats > 1000) return 2;
    if (ggml_backend_vk_get_device_count() < 1) {
        std::fprintf(stderr, "SKIP Vulkan unavailable\n");
        return 77;
    }
    ggml_backend_ptr backend(ggml_backend_vk_init(0));
    if (!backend || !test_copy_types(backend.get())) return 2;
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(ggml_backend_get_device(backend.get()), &props);
    std::printf("backend=%s device=%s integrated=%d async=%d transfer_queue_requested=%d disable_host_visible=%d\n",
                ggml_backend_name(backend.get()), props.description, props.type == GGML_BACKEND_DEVICE_TYPE_IGPU,
                props.caps.async, std::getenv("GGML_VK_ASYNC_USE_TRANSFER_QUEUE") != nullptr,
                std::getenv("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM") != nullptr);
    if (std::getenv("GGML_VK_DISABLE_ASYNC") || !props.caps.async || props.type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        std::fprintf(stderr, "SKIP Vulkan UMA transfers: async integrated GPU required\n");
        return 0;
    }
    int result = 0;
    for (size_t n : {1024u, 262144u}) {
        for (bool pinned : {false, true}) {
            const int rc = run(backend.get(), n, repeats, pinned);
            if (rc == 2) return rc;
            if (rc == 1 || result == 0) result = rc;
        }
    }
    return result;
}
