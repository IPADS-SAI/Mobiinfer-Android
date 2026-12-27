// Run on device with and without GGML_HEXAGON_INT_HMX using identical inputs.
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static bool check(ggml_backend_t htp, ggml_type type, int k, int n, int m, bool routed, bool fp16, int repeats) {
    const int                       experts = routed ? 2 : 1;
    std::mt19937                    rng(17);
    std::normal_distribution<float> sample(0, 0.15f);
    std::vector<float>              weights(k * n * experts), inputs(k * m), got(m * n);
    std::vector<int32_t>            route(m);
    for (auto & v : weights) {
        v = sample(rng);
    }
    for (auto & v : inputs) {
        v = sample(rng);
    }
    std::fill_n(inputs.begin(), k, 0.f);
    for (int r = 0; r < m; ++r) {
        route[r] = routed && r % 4 == 1;
    }
    const size_t         bytes = ggml_row_size(type, k);
    std::vector<uint8_t> packed(bytes * n * experts);
    ggml_quantize_chunk(type, weights.data(), packed.data(), 0, n * experts, k, nullptr);
    for (int i = 0; i < n * experts; ++i) {
        ggml_get_type_traits(type)->to_float(packed.data() + i * bytes, weights.data() + i * k, k);
    }
    ggml_context * wc = ggml_init({ 2 << 20, nullptr, true });
    auto *         w  = ggml_new_tensor_3d(wc, type, k, n, experts);
    ggml_set_name(w, routed ? "blk.0.ffn_gate_exps.weight" : "blk.0.attn_q.weight");
    auto wb = ggml_backend_alloc_ctx_tensors(wc, htp);
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());

    ggml_context * gc    = ggml_init({ 4 << 20, nullptr, true });
    auto *         x     = routed ? ggml_new_tensor_3d(gc, GGML_TYPE_F32, k, 1, m) :
                                    ggml_new_tensor_2d(gc, fp16 ? GGML_TYPE_F16 : GGML_TYPE_F32, k, m);
    auto *         ids   = routed ? ggml_new_tensor_2d(gc, GGML_TYPE_I32, 1, m) : nullptr;
    auto *         y     = routed ? ggml_mul_mat_id(gc, w, x, ids) : ggml_mul_mat(gc, w, x);
    auto *         graph = ggml_new_graph(gc);
    ggml_build_forward_expand(graph, y);
    auto gb = ggml_backend_alloc_ctx_tensors(gc, htp);
    if (fp16) {
        std::vector<ggml_fp16_t> half(inputs.size());
        ggml_fp32_to_fp16_row(inputs.data(), half.data(), inputs.size());
        ggml_fp16_to_fp32_row(half.data(), inputs.data(), inputs.size());
        ggml_backend_tensor_set(x, half.data(), 0, ggml_nbytes(x));
    } else {
        ggml_backend_tensor_set(x, inputs.data(), 0, ggml_nbytes(x));
    }
    if (ids) {
        ggml_backend_tensor_set(ids, route.data(), 0, ggml_nbytes(ids));
    }
    bool    ok = ggml_backend_supports_op(htp, y);
    int64_t t  = 0;
    for (int i = 0; i <= repeats && ok; i++) {
        if (i == 1) {
            t = ggml_time_us();
        }
        ok = ggml_backend_graph_compute(htp, graph) == GGML_STATUS_SUCCESS;
    }
    const double us = ok ? (ggml_time_us() - t) / double(repeats) : -1;
    if (ok) {
        ggml_backend_tensor_get(y, got.data(), 0, ggml_nbytes(y));
    }
    double err = 0, norm = 0, checksum = 0;
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; c += std::max(1, n / 128)) {
            const float * row = weights.data() + (route[r] * n + c) * k;
            float         ref = 0;
            for (int i = 0; i < k; ++i) {
                ref += row[i] * inputs[r * k + i];
            }
            const double val = got[r * n + c];
            err += (ref - val) * (ref - val);
            norm += ref * ref;
            checksum += val;
        }
    }
    for (float v : got) {
        ok = ok && std::isfinite(v);
    }
    for (int c = 0; c < n; ++c) {
        ok = ok && got[c] == 0;
    }
    double       rel        = std::sqrt(err / norm);
    // Identical random inputs have <0.001 relative error on the FP16 path.
    // A lower bound also catches a silent fallback on the W8A8 exercise.
    const char * mode       = std::getenv("GGML_HEXAGON_INT_HMX");
    const char * moe = std::getenv("GGML_HEXAGON_INT_HMX_MOE");
    const bool expect_int = mode && m >= 64 && (!routed || (moe && !std::strcmp(moe, "1"))) &&
        (!std::strcmp(mode, "1") || !std::strcmp(mode, "256") || !std::strcmp(mode, "512") ||
         !std::strcmp(mode, "1024") || !std::strcmp(mode, "2048"));
    ok                      = ok && (expect_int ? rel > 0.001 && rel < 0.04 : rel < 0.001);
    std::printf("%s %s %s m=%d k=%d n=%d rel=%.6f sum=%.7f us=%.1f %s\n", ggml_type_name(type),
                routed ? "moe" : "dense", fp16 ? "f16" : "f32", m, k, n, rel, checksum, us, ok ? "OK" : "FAIL");
    ggml_backend_buffer_free(gb);
    ggml_backend_buffer_free(wb);
    ggml_free(gc);
    ggml_free(wc);
    return ok;
}

int main() {
    ggml_backend_load_all();
    auto htp = ggml_backend_init_by_name("HTP0", nullptr);
    if (!htp) {
        return 2;
    }
    bool ok = true;
    for (auto type : { GGML_TYPE_IQ3_NL_G16, GGML_TYPE_IQ2_NL_G16, GGML_TYPE_IQ5_NL_G16, GGML_TYPE_IQ4_NL,
                       GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }) {
        ok &= check(htp, type, 512, 128, 65, false, false, 3);
        ok &= check(htp, type, 576, 128, 97, true, false, 3);
    }
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 512, 256, false, true, 10);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 512, 128, true, false, 10);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 512, 128, 33, false, false, 3);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 512, 640, 513, false, false, 10);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 2048, 512, false, false, 20);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 512, 2048, 512, true, false, 20);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 4096, 1024, false, false, 20);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 512, 1024, true, false, 20);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 512, 2048, true, false, 10);
    ggml_backend_free(htp);
    return ok ? 0 : 1;
}
