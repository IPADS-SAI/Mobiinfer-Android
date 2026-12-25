// Run alongside libggml-htp-img-v*.so on Android. No model files required.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-hexagon.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static bool test_conv(ggml_backend_t backend, ggml_type type) {
    // Two 32-channel tiles with different weights catch stale rows and writes
    // to the first output by later tiles. All expected values are exact in FP16.
    ggml_context * weights = ggml_init({ 4 << 20, nullptr, true });
    ggml_context * ctx = ggml_init({ 4 << 20, nullptr, true });
    ggml_tensor * w = ggml_new_tensor_4d(weights, type, 3, 3, 64, 64);
    ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 64, 1);
    ggml_tensor * y = ggml_conv_2d_direct(ctx, w, x, 1, 1, 1, 1, 1, 1);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);

    auto wb = ggml_backend_alloc_ctx_tensors(weights, backend);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    bool ok = wb && buf && ggml_backend_dev_supports_op(ggml_backend_get_device(backend), y);
    if (ok) {
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<float> kernel(ggml_nelements(w));
        for (size_t i = 0; i < kernel.size(); ++i) {
            kernel[i] = (1 + i / (9 * 64 * 32)) / 64.0f;
        }
        if (type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> half(kernel.size());
            ggml_fp32_to_fp16_row(kernel.data(), half.data(), kernel.size());
            ggml_backend_tensor_set(w, half.data(), 0, ggml_nbytes(w));
        } else {
            ggml_backend_tensor_set(w, kernel.data(), 0, ggml_nbytes(w));
        }
        std::vector<float> values(ggml_nelements(x), 1.0f);
        ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
        ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        if (ok) {
            ggml_backend_tensor_get(y, values.data(), 0, ggml_nbytes(y));
            for (size_t i = 0; i < values.size(); ++i) {
                const int r = i / 16 % 16, c = i % 16;
                const float expected = (1 + i / (256 * 32)) * (r == 0 || r == 15 ? 2 : 3)
                                                             * (c == 0 || c == 15 ? 2 : 3);
                if (values[i] != expected) {
                    std::fprintf(stderr, "output[%zu] = %g, expected %g\n", i, values[i], expected);
                    ok = false;
                    break;
                }
            }
        }
    }
    std::printf("%s %s conv2d %s\n", ggml_backend_name(backend), ggml_type_name(type), ok ? "PASS" : "FAIL");
    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(wb);
    ggml_free(ctx);
    ggml_free(weights);
    return ok;
}

int main() {
    setenv("GGML_HEXAGON_CONV2D", "1", 1);
    auto reg = ggml_backend_hexagon_reg();
    if (!reg || !ggml_backend_reg_dev_count(reg)) {
        std::fprintf(stderr, "No Hexagon device available\n");
        return 1;
    }
    auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    if (!backend) {
        return 1;
    }
    const bool f16 = test_conv(backend, GGML_TYPE_F16);
    const bool f32 = test_conv(backend, GGML_TYPE_F32);
    ggml_backend_free(backend);
    return f16 && f32 ? 0 : 1;
}
