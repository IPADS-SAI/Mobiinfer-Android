// Android / Hexagon HTP device regression suite for PR #603:
//   1. Small dense quantized MUL_MAT (Q5_0, Q5_1, Q4_0) with F16 activations across
//      N in {1, 2, 4, 5, 33} (including exact K=128, M=64, N=1 all-ones case) in both
//      HMX-enabled (GGML_HEXAGON_MM_SELECT=2) and forced-HVX (GGML_HEXAGON_MM_SELECT=1) modes.
//   2. Row-offset view (1 row into a tiled weight): host readback (get_tensor full +
//      intra-row partial + get_tensor_2d), direct tiled GET_ROWS, and GET_ROWS on the
//      row-offset view via ggml_backend_sched fallback.
//   3. Full and partial re-upload (ggml_backend_tensor_set) after tiling.
//   4. Pre-tiled alloc-only MoE expert bank (ggml_backend_dev_buffer_type_alloc_only +
//      ggml_backend_upload_moe_expert): verify MUL_MAT_ID correctness and that the
//      pre-tiled backing bytes are never repacked a second time.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, ...) \
    do { \
        if (cond) { \
            ++g_pass; \
        } else { \
            ++g_fail; \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__); \
            std::fprintf(stderr, "\n"); \
        } \
    } while (0)

using htp_alloc_only_fn = ggml_backend_buffer_type_t (*)(size_t device);
using htp_slot_size_fn  = size_t (*)(const ggml_tensor * tensor);
using htp_upload_fn     = bool (*)(ggml_tensor * tensor, int32_t slot, const void * data, size_t size);

static ggml_backend_dev_t find_htp_dev(size_t * dev_idx_out) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        if (name && std::strncmp(name, "HTP", 3) == 0) {
            if (dev_idx_out) {
                *dev_idx_out = i;
            }
            return dev;
        }
    }
    return nullptr;
}

static std::vector<uint8_t> make_quant_weights(ggml_type tp, int64_t K, int64_t M, int64_t E, uint32_t seed) {
    std::vector<float> f32((size_t) K * M * E);
    for (size_t i = 0; i < f32.size(); ++i) {
        const float row = (float) ((i / (size_t) K) % (size_t) M);
        const float col = (float) (i % (size_t) K);
        f32[i] = std::sin((row * 0.37f + col * 0.13f + (float) seed * 0.71f)) * 1.5f + 0.5f;
    }
    std::vector<uint8_t> raw(ggml_row_size(tp, K) * (size_t) M * (size_t) E);
    ggml_quantize_chunk(tp, f32.data(), raw.data(), 0, M * E, K, nullptr);
    return raw;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float md = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (std::isnan(d) || d > md) {
            md = std::isnan(d) ? 1e30f : d;
        }
    }
    return md;
}

static std::vector<float> compute_ref_mul_mat(ggml_type wtype, int64_t K, int64_t M, int64_t N,
                                              const std::vector<uint8_t> & w_raw,
                                              ggml_type act_type, const void * act_data) {
    const auto * traits = ggml_get_type_traits(wtype);
    const size_t row_bytes = ggml_row_size(wtype, K);
    std::vector<float> w_f32((size_t) K * (size_t) M);
    for (int64_t m = 0; m < M; ++m) {
        traits->to_float(w_raw.data() + (size_t) m * row_bytes, w_f32.data() + (size_t) m * K, K);
    }

    std::vector<float> x_f32((size_t) K * (size_t) N);
    if (act_type == GGML_TYPE_F16) {
        const auto * xp = static_cast<const uint16_t *>(act_data);
        for (size_t i = 0; i < x_f32.size(); ++i) {
            x_f32[i] = ggml_fp16_to_fp32(xp[i]);
        }
    } else {
        std::memcpy(x_f32.data(), act_data, x_f32.size() * sizeof(float));
    }

    std::vector<float> res((size_t) M * (size_t) N, 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t m = 0; m < M; ++m) {
            double acc = 0.0;
            const float * wr = w_f32.data() + (size_t) m * K;
            const float * xr = x_f32.data() + (size_t) n * K;
            for (int64_t k = 0; k < K; ++k) {
                acc += (double) wr[k] * (double) xr[k];
            }
            res[(size_t) n * (size_t) M + (size_t) m] = (float) acc;
        }
    }
    return res;
}

static void test_small_dense_f16_activations(ggml_backend_dev_t htp_dev,
                                             ggml_backend_t htp,
                                             bool forced_hvx) {
    std::printf("--- [1] Small dense quantized MUL_MAT with F16 activations (forced_hvx=%d) ---\n",
                forced_hvx ? 1 : 0);

    const ggml_type types[] = { GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_0 };
    struct shape { int64_t K, M, N; bool all_ones; };
    const shape shapes[] = {
        { 128, 64,  1, true  },
        { 128, 64,  2, false },
        { 128, 64,  4, false },
        { 128, 35,  1, false },
        { 128, 64, 33, false },
    };

    for (ggml_type tp : types) {
        for (const auto & s : shapes) {
            std::vector<uint8_t> w_raw = make_quant_weights(tp, s.K, s.M, 1, (uint32_t) (tp * 31 + s.N));
            std::vector<uint16_t> x_f16((size_t) s.K * s.N);
            for (size_t i = 0; i < x_f16.size(); ++i) {
                const float v = s.all_ones ? 1.0f : std::cos((float) (i * 7 + 3) * 0.05f);
                x_f16[i] = ggml_fp32_to_fp16(v);
            }

            const std::vector<float> ref = compute_ref_mul_mat(
                tp, s.K, s.M, s.N, w_raw, GGML_TYPE_F16, x_f16.data());

            ggml_init_params wp = { 2u * 1024u * 1024u, nullptr, true };
            ggml_context * wctx = ggml_init(wp);
            ggml_tensor * w = ggml_new_tensor_2d(wctx, tp, s.K, s.M);
            ggml_set_name(w, "blk.0.attn_q.weight");
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, htp);
            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(w, w_raw.data(), 0, w_raw.size());

            ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * x   = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, s.K, s.N);
            ggml_tensor * out = ggml_mul_mat(gctx, w, x);
            ggml_cgraph * gf  = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, out);

            const bool htp_supp = ggml_backend_dev_supports_op(htp_dev, out);
            if (forced_hvx) {
                CHECK(!htp_supp, "forced_hvx: %s (%lldx%lldx%lld) F16 act must be declined by HTP0",
                      ggml_type_name(tp), (long long) s.K, (long long) s.M, (long long) s.N);
            } else {
                CHECK(htp_supp, "hmx_enabled: %s (%lldx%lldx%lld) F16 act must be supported by HTP0",
                      ggml_type_name(tp), (long long) s.K, (long long) s.M, (long long) s.N);
                ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, htp);
                ggml_backend_tensor_set(x, x_f16.data(), 0, x_f16.size() * sizeof(uint16_t));
                CHECK(ggml_backend_graph_compute(htp, gf) == GGML_STATUS_SUCCESS,
                      "htp graph_compute failed for %s (%lldx%lldx%lld) F16 act",
                      ggml_type_name(tp), (long long) s.K, (long long) s.M, (long long) s.N);

                std::vector<float> got((size_t) s.M * s.N);
                ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
                const float md = max_abs_diff(got, ref);
                CHECK(md <= 0.35f, "%s (%lldx%lldx%lld) F16 act max_diff=%.6f > 0.35 (got[0]=%.5f ref[0]=%.5f)",
                      ggml_type_name(tp), (long long) s.K, (long long) s.M, (long long) s.N,
                      md, got[0], ref[0]);
                if (s.all_ones && s.M > 15) {
                    std::printf("  %s K=%lld M=%lld N=%lld all-ones: got[15]=%.5f ref[15]=%.5f max_diff=%.6f\n",
                                ggml_type_name(tp), (long long) s.K, (long long) s.M, (long long) s.N,
                                got[15], ref[15], md);
                }
                ggml_backend_buffer_free(gbuf);
            }

            ggml_free(gctx);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        }

        // Control under forced HVX: F32 activations at N=1 still execute accurately on HTP0 HVX.
        if (forced_hvx) {
            const int64_t K = 128, M = 64, N = 1;
            std::vector<uint8_t> w_raw = make_quant_weights(tp, K, M, 1, (uint32_t) (tp * 41 + 1));
            std::vector<float> x_f32((size_t) K, 1.0f);
            const std::vector<float> ref = compute_ref_mul_mat(tp, K, M, N, w_raw, GGML_TYPE_F32, x_f32.data());

            ggml_init_params wp = { 2u * 1024u * 1024u, nullptr, true };
            ggml_context * wctx = ggml_init(wp);
            ggml_tensor * w = ggml_new_tensor_2d(wctx, tp, K, M);
            ggml_set_name(w, "blk.0.attn_q.weight");
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, htp);
            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(w, w_raw.data(), 0, w_raw.size());

            ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * x   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, N);
            ggml_tensor * out = ggml_mul_mat(gctx, w, x);
            ggml_cgraph * gf  = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, out);

            CHECK(ggml_backend_dev_supports_op(htp_dev, out),
                  "forced_hvx: %s F32 act N=1 must stay supported on HTP0", ggml_type_name(tp));
            ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, htp);
            ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));
            CHECK(ggml_backend_graph_compute(htp, gf) == GGML_STATUS_SUCCESS,
                  "forced_hvx: %s F32 act N=1 compute failed", ggml_type_name(tp));
            std::vector<float> got((size_t) M);
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
            CHECK(max_abs_diff(got, ref) <= 0.35f,
                  "forced_hvx: %s F32 act N=1 max_diff=%.6f", ggml_type_name(tp), max_abs_diff(got, ref));

            ggml_backend_buffer_free(gbuf);
            ggml_free(gctx);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        }
    }
}

static void test_views_get_rows_and_reupload(ggml_backend_dev_t htp_dev,
                                             ggml_backend_t htp,
                                             ggml_backend_t cpu) {
    std::printf("--- [2] Row-offset views, GET_ROWS, and full/partial re-upload after tiling ---\n");

    const ggml_type types[] = { GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_0 };
    ggml_backend_t backends[2] = { htp, cpu };
    ggml_backend_buffer_type_t bufts[2] = {
        ggml_backend_dev_buffer_type(htp_dev),
        ggml_backend_cpu_buffer_type(),
    };

    for (ggml_type tp : types) {
        const int64_t K = 128, rows = 35;
        const size_t row_bytes = ggml_row_size(tp, K);
        std::vector<uint8_t> raw_v1 = make_quant_weights(tp, K, rows, 1, (uint32_t) (tp * 17 + 1));
        std::vector<uint8_t> raw_v2 = make_quant_weights(tp, K, rows, 1, (uint32_t) (tp * 17 + 99));
        std::vector<float> x_f32((size_t) K, 1.0f);
        for (int64_t i = 0; i < K; ++i) {
            x_f32[i] = std::sin((float) i * 0.11f);
        }

        // Allocate weight on HTP0.
        ggml_init_params wp = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * wctx = ggml_init(wp);
        ggml_tensor * w = ggml_new_tensor_2d(wctx, tp, K, rows);
        ggml_set_name(w, "blk.0.ffn_gate.weight");
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, htp);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(w, raw_v1.data(), 0, raw_v1.size());

        // Step A: Run MUL_MAT on HTP0 to trigger in-place tiling of `w`.
        {
            const std::vector<float> ref1 = compute_ref_mul_mat(
                tp, K, rows, 1, raw_v1, GGML_TYPE_F32, x_f32.data());
            ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * x   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * out = ggml_mul_mat(gctx, w, x);
            ggml_cgraph * gf  = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, htp);
            ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));
            CHECK(ggml_backend_graph_compute(htp, gf) == GGML_STATUS_SUCCESS, "%s initial MUL_MAT failed", ggml_type_name(tp));
            std::vector<float> got((size_t) rows);
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
            CHECK(max_abs_diff(got, ref1) < 0.15f, "%s initial MUL_MAT diff=%.5f", ggml_type_name(tp), max_abs_diff(got, ref1));
            ggml_backend_buffer_free(gbuf);
            ggml_free(gctx);
        }

        // Step B: Create 1-row-offset view into already-tiled `w`, verify host readback (full, partial, 2D).
        ggml_tensor * view = ggml_view_2d(wctx, w, K, rows - 1, row_bytes, row_bytes);
        {
            std::vector<uint8_t> v_full((size_t) (rows - 1) * row_bytes, 0xCC);
            ggml_backend_tensor_get(view, v_full.data(), 0, v_full.size());
            CHECK(std::memcmp(v_full.data(), raw_v1.data() + row_bytes, v_full.size()) == 0,
                  "%s row-offset view full host readback", ggml_type_name(tp));

            const size_t p_off = 32 * row_bytes + 7;
            const size_t p_len = row_bytes - 13;
            std::vector<uint8_t> v_part(p_len, 0xCC);
            ggml_backend_tensor_get(view, v_part.data(), p_off, p_len);
            CHECK(std::memcmp(v_part.data(), raw_v1.data() + row_bytes + p_off, p_len) == 0,
                  "%s row-offset view partial host readback", ggml_type_name(tp));

            // 2D readback on view (3 strided rows).
            std::vector<uint8_t> v_2d(3 * row_bytes, 0xCC);
            ggml_backend_tensor_get_2d(view, v_2d.data(), 0, row_bytes, 3, 2 * row_bytes, row_bytes);
            bool ok_2d = true;
            for (int r = 0; r < 3; ++r) {
                if (std::memcmp(v_2d.data() + (size_t) r * row_bytes,
                                raw_v1.data() + (size_t) (1 + 2 * r) * row_bytes, row_bytes) != 0) {
                    ok_2d = false;
                }
            }
            CHECK(ok_2d, "%s row-offset view get_tensor_2d", ggml_type_name(tp));
        }

        // Step C: Direct tiled GET_ROWS on `w` AND scheduler-fallback GET_ROWS on 1-row-offset `view`.
        const int32_t idx_vals[4] = { 0, 1, 31, 33 };
        const auto * traits = ggml_get_type_traits(tp);
        std::vector<float> ref_base(4 * (size_t) K);
        std::vector<float> ref_view(4 * (size_t) K);
        for (int r = 0; r < 4; ++r) {
            traits->to_float(raw_v1.data() + (size_t) idx_vals[r] * row_bytes,
                             ref_base.data() + (size_t) r * K, K);
            traits->to_float(raw_v1.data() + (size_t) (idx_vals[r] + 1) * row_bytes,
                             ref_view.data() + (size_t) r * K, K);
        }
        {
            ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * idx  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 4);
            ggml_tensor * outb = ggml_get_rows(gctx, w, idx);
            ggml_tensor * outv = ggml_get_rows(gctx, view, idx);

            CHECK(ggml_backend_dev_supports_op(htp_dev, outb),
                  "%s tiled base GET_ROWS must be supported on HTP0", ggml_type_name(tp));
            CHECK(!ggml_backend_dev_supports_op(htp_dev, outv),
                  "%s raw row-offset view GET_ROWS must NOT be sent to HTP0 flat kernel", ggml_type_name(tp));

            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, outb);
            ggml_build_forward_expand(gf, outv);

            ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 256, false, false);
            CHECK(ggml_backend_sched_alloc_graph(sched, gf), "%s GET_ROWS sched alloc", ggml_type_name(tp));
            ggml_backend_tensor_set(idx, idx_vals, 0, sizeof(idx_vals));
            CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
                  "%s GET_ROWS sched compute", ggml_type_name(tp));

            std::vector<float> got_b(4 * (size_t) K), got_v(4 * (size_t) K);
            ggml_backend_tensor_get(outb, got_b.data(), 0, got_b.size() * sizeof(float));
            ggml_backend_tensor_get(outv, got_v.data(), 0, got_v.size() * sizeof(float));
            CHECK(max_abs_diff(got_b, ref_base) < 1e-3f,
                  "%s tiled base GET_ROWS diff=%.6f", ggml_type_name(tp), max_abs_diff(got_b, ref_base));
            CHECK(max_abs_diff(got_v, ref_view) < 1e-5f,
                  "%s row-offset view GET_ROWS fallback diff=%.6f", ggml_type_name(tp), max_abs_diff(got_v, ref_view));

            ggml_backend_sched_free(sched);
            ggml_free(gctx);
        }

        // Step D: Full re-upload after tiling -> immediate get_tensor, GET_ROWS, and second MUL_MAT.
        ggml_backend_tensor_set(w, raw_v2.data(), 0, raw_v2.size());
        {
            std::vector<uint8_t> rb(raw_v2.size(), 0xCC);
            ggml_backend_tensor_get(w, rb.data(), 0, rb.size());
            CHECK(rb == raw_v2, "%s full re-upload immediate readback", ggml_type_name(tp));

            const std::vector<float> ref2 = compute_ref_mul_mat(
                tp, K, rows, 1, raw_v2, GGML_TYPE_F32, x_f32.data());
            ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * x   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * out = ggml_mul_mat(gctx, w, x);
            ggml_cgraph * gf  = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, htp);
            ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));
            CHECK(ggml_backend_graph_compute(htp, gf) == GGML_STATUS_SUCCESS, "%s post-reupload MUL_MAT", ggml_type_name(tp));
            std::vector<float> got((size_t) rows);
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
            CHECK(max_abs_diff(got, ref2) < 0.15f, "%s post-reupload MUL_MAT diff=%.5f", ggml_type_name(tp), max_abs_diff(got, ref2));
            ggml_backend_buffer_free(gbuf);
            ggml_free(gctx);
        }

        // Step E: Partial re-upload (overwrite 1 row of tiled `w`) -> verify readback & MUL_MAT.
        {
            std::vector<uint8_t> expected = raw_v2;
            std::memcpy(expected.data() + 3 * row_bytes, raw_v1.data() + 3 * row_bytes, row_bytes);
            ggml_backend_tensor_set(w, raw_v1.data() + 3 * row_bytes, 3 * row_bytes, row_bytes);

            std::vector<uint8_t> rb(expected.size(), 0xCC);
            ggml_backend_tensor_get(w, rb.data(), 0, rb.size());
            CHECK(rb == expected, "%s partial re-upload readback", ggml_type_name(tp));

            const std::vector<float> ref3 = compute_ref_mul_mat(
                tp, K, rows, 1, expected, GGML_TYPE_F32, x_f32.data());
            ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * x   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * out = ggml_mul_mat(gctx, w, x);
            ggml_cgraph * gf  = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, htp);
            ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));
            CHECK(ggml_backend_graph_compute(htp, gf) == GGML_STATUS_SUCCESS, "%s post-partial-reupload MUL_MAT", ggml_type_name(tp));
            std::vector<float> got((size_t) rows);
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
            CHECK(max_abs_diff(got, ref3) < 0.15f, "%s post-partial-reupload MUL_MAT diff=%.5f", ggml_type_name(tp), max_abs_diff(got, ref3));
            ggml_backend_buffer_free(gbuf);
            ggml_free(gctx);
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }
}

static void test_pretiled_alloc_only_expert_bank(ggml_backend_dev_t htp_dev,
                                                 size_t htp_dev_idx,
                                                 ggml_backend_t htp) {
    std::printf("--- [3] Pre-tiled alloc-only MoE expert bank (never packed a second time) ---\n");

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(htp_dev);
    auto alloc_only_fn = reinterpret_cast<htp_alloc_only_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_buffer_type_alloc_only"));
    auto slot_size_fn = reinterpret_cast<htp_slot_size_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_expert_slot_size"));
    auto upload_fn = reinterpret_cast<htp_upload_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_upload_moe_expert"));
    CHECK(alloc_only_fn && slot_size_fn && upload_fn, "alloc-only proc addresses must exist");
    if (!alloc_only_fn || !slot_size_fn || !upload_fn) {
        return;
    }

    ggml_backend_buffer_type_t alloc_only_buft = alloc_only_fn(0);
    (void) htp_dev_idx;
    CHECK(alloc_only_buft != nullptr, "alloc_only_buft(0) must be non-null");
    if (!alloc_only_buft) {
        return;
    }

    const ggml_type types[] = { GGML_TYPE_Q5_0, GGML_TYPE_Q5_1 };
    const int64_t K = 128, M = 64, E = 4;

    for (ggml_type tp : types) {
        std::vector<uint8_t> raw_all = make_quant_weights(tp, K, M, E, (uint32_t) (tp * 53 + 7));
        const size_t expert_raw_bytes = ggml_row_size(tp, K) * (size_t) M;

        ggml_init_params bp = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * bctx = ggml_init(bp);
        ggml_tensor * bank = ggml_new_tensor_3d(bctx, tp, K, M, E);
        ggml_set_name(bank, "blk.0.ffn_gate_exps.weight");
        ggml_backend_buffer_t bbuf = ggml_backend_alloc_ctx_tensors_from_buft(bctx, alloc_only_buft);
        CHECK(bbuf != nullptr, "%s alloc_only bank alloc", ggml_type_name(tp));

        const size_t slot_bytes = slot_size_fn(bank);
        CHECK(slot_bytes >= expert_raw_bytes, "%s slot_size=%zu >= raw=%zu", ggml_type_name(tp), slot_bytes, expert_raw_bytes);

        for (int32_t e = 0; e < E; ++e) {
            CHECK(upload_fn(bank, e, raw_all.data() + (size_t) e * expert_raw_bytes, expert_raw_bytes),
                  "%s upload_moe_expert slot=%d", ggml_type_name(tp), e);
        }

        // Snapshot raw backing memory BEFORE graph execution.
        const size_t total_tiled_bytes = slot_bytes * (size_t) E;
        std::vector<uint8_t> backing_before(total_tiled_bytes);
        std::memcpy(backing_before.data(), bank->data, total_tiled_bytes);

        // Verify logical readback before compute.
        std::vector<uint8_t> unpacked_before(raw_all.size(), 0xCC);
        ggml_backend_tensor_get(bank, unpacked_before.data(), 0, unpacked_before.size());
        CHECK(unpacked_before == raw_all, "%s alloc_only readback before MUL_MAT_ID", ggml_type_name(tp));

        // Run MUL_MAT_ID selecting experts {2, 0}.
        std::vector<float> x_f32((size_t) K);
        for (int64_t i = 0; i < K; ++i) {
            x_f32[i] = std::cos((float) i * 0.17f);
        }
        const int32_t ids_vals[2] = { 2, 0 };

        // CPU reference for expert 2 and expert 0.
        std::vector<uint8_t> e2_raw(raw_all.begin() + 2 * expert_raw_bytes, raw_all.begin() + 3 * expert_raw_bytes);
        std::vector<uint8_t> e0_raw(raw_all.begin() + 0 * expert_raw_bytes, raw_all.begin() + 1 * expert_raw_bytes);
        const std::vector<float> ref_e2 = compute_ref_mul_mat(tp, K, M, 1, e2_raw, GGML_TYPE_F32, x_f32.data());
        const std::vector<float> ref_e0 = compute_ref_mul_mat(tp, K, M, 1, e0_raw, GGML_TYPE_F32, x_f32.data());

        ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * x   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, K, 1, 1);
        ggml_tensor * ids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, 2, 1);
        ggml_tensor * out = ggml_mul_mat_id(gctx, bank, x, ids);
        ggml_cgraph * gf  = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, out);

        CHECK(ggml_backend_dev_supports_op(htp_dev, out), "%s alloc_only MUL_MAT_ID supported", ggml_type_name(tp));
        ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, htp);
        ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));
        ggml_backend_tensor_set(ids, ids_vals, 0, sizeof(ids_vals));
        CHECK(ggml_backend_graph_compute(htp, gf) == GGML_STATUS_SUCCESS, "%s alloc_only MUL_MAT_ID compute", ggml_type_name(tp));

        std::vector<float> got((size_t) M * 2);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        std::vector<float> got_e2(got.begin(), got.begin() + M);
        std::vector<float> got_e0(got.begin() + M, got.end());
        CHECK(max_abs_diff(got_e2, ref_e2) < 0.20f, "%s alloc_only MUL_MAT_ID e2 diff=%.5f", ggml_type_name(tp), max_abs_diff(got_e2, ref_e2));
        CHECK(max_abs_diff(got_e0, ref_e0) < 0.20f, "%s alloc_only MUL_MAT_ID e0 diff=%.5f", ggml_type_name(tp), max_abs_diff(got_e0, ref_e0));

        // Backing tiled memory MUST be byte-identical after graph execution (never repacked twice!).
        std::vector<uint8_t> backing_after(total_tiled_bytes);
        std::memcpy(backing_after.data(), bank->data, total_tiled_bytes);
        CHECK(backing_after == backing_before,
              "%s pre-tiled alloc_only bank must NEVER be repacked a second time", ggml_type_name(tp));

        // Logical readback still matches raw_all bit-for-bit.
        std::vector<uint8_t> unpacked_after(raw_all.size(), 0xCC);
        ggml_backend_tensor_get(bank, unpacked_after.data(), 0, unpacked_after.size());
        CHECK(unpacked_after == raw_all, "%s alloc_only readback after MUL_MAT_ID", ggml_type_name(tp));

        // Re-uploading slot 1 via upload_moe_expert and re-running MUL_MAT_ID also keeps bank single-packed.
        CHECK(upload_fn(bank, 1, raw_all.data() + 2 * expert_raw_bytes, expert_raw_bytes),
              "%s re-upload slot 1", ggml_type_name(tp));
        std::memcpy(backing_before.data(), bank->data, total_tiled_bytes);
        const int32_t ids_vals2[2] = { 1, 0 };
        ggml_backend_tensor_set(ids, ids_vals2, 0, sizeof(ids_vals2));
        CHECK(ggml_backend_graph_compute(htp, gf) == GGML_STATUS_SUCCESS, "%s alloc_only second MUL_MAT_ID", ggml_type_name(tp));
        std::memcpy(backing_after.data(), bank->data, total_tiled_bytes);
        CHECK(backing_after == backing_before,
              "%s pre-tiled alloc_only bank stays single-packed after slot re-upload", ggml_type_name(tp));
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        std::vector<float> got_e1(got.begin(), got.begin() + M);
        CHECK(max_abs_diff(got_e1, ref_e2) < 0.20f, "%s alloc_only slot 1 re-upload diff=%.5f", ggml_type_name(tp), max_abs_diff(got_e1, ref_e2));

        ggml_backend_buffer_free(gbuf);
        ggml_free(gctx);
        ggml_backend_buffer_free(bbuf);
        ggml_free(bctx);
    }
}

int main() {
    ggml_backend_load_all();
    size_t htp_idx = 0;
    ggml_backend_dev_t htp_dev = find_htp_dev(&htp_idx);
    if (!htp_dev) {
        std::fprintf(stderr, "ERROR: no HTP backend device available\n");
        return EXIT_FAILURE;
    }

    ggml_backend_t htp = ggml_backend_dev_init(htp_dev, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!htp || !cpu) {
        std::fprintf(stderr, "ERROR: failed to initialize HTP/CPU backends\n");
        return EXIT_FAILURE;
    }
    ggml_backend_cpu_set_n_threads(cpu, 4);

    const char * mm_sel = std::getenv("GGML_HEXAGON_MM_SELECT");
    const bool forced_hvx = (mm_sel != nullptr && std::atoi(mm_sel) == 1);

    test_small_dense_f16_activations(htp_dev, htp, forced_hvx);
    if (!forced_hvx) {
        test_views_get_rows_and_reupload(htp_dev, htp, cpu);
        test_pretiled_alloc_only_expert_bank(htp_dev, htp_idx, htp);
    }

    ggml_backend_free(htp);
    ggml_backend_free(cpu);

    if (g_fail > 0) {
        std::fprintf(stderr, "test-hexagon-q5-paths: %d passed, %d FAILED\n", g_pass, g_fail);
        return EXIT_FAILURE;
    }
    std::printf("test-hexagon-q5-paths: %d checks passed (forced_hvx=%d)\n", g_pass, forced_hvx ? 1 : 0);
    return EXIT_SUCCESS;
}
