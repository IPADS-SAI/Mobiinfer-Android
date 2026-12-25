// Host C++ unit test for Wan 2.1 3D VAE single-frame CausalConv3d -> 2D conv fast path.
//
// Verifies:
//   1. Numerical equivalence (max_abs_err, max_rel_err) between reference 3D causal
//      convolution (ggml_ext_pad_ext + ggml_ext_conv_3d) and WAN::CausalConv3d::forward
//      across real Wan 2.1 VAE shapes, F16/F32 weights, with/without bias, scale != 1,
//      asymmetric spatial stride (stride_h=2), asymmetric spatial padding, 3x1x1 time_conv,
//      single-axis circular padding, non-contiguous sliced input, and singleton kt=1.
//   2. Strict negative guards: T=2, cache_x != nullptr (1 and 2 cached frames),
//      asymmetric kt=2 with pad_t=1 (OD=2), stride_t=2, dilation_t=2, and
//      circular_x && circular_y MUST stay on the 3D path and match bit-for-bit.
//   3. Graph op & Hexagon HTP dispatch-invariant audit (0 IM2COL_3D/CONV_3D on single-frame
//      3x3x3 layers; weight-slice CONT satisfies HTP_COPY_KERNEL_GATHER_ROWS + DMA64 layout;
//      full WAN::Decoder3d single-frame graph audit at 512x512 and 1024x1024).
//   4. Quantitative peak compute-buffer bytes (ggml_gallocr_reserve_n_size) and host CPU
//      wall-time speedup (3D baseline vs 2D im2col vs 2D direct).

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "model/vae/wan_vae.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace {

// Expose protected members of WAN::CausalConv3d so tests can instantiate both F16 and F32
// weights deterministically and inspect exact parameter tensors.
class TestCausalConv3d : public WAN::CausalConv3d {
public:
    using WAN::CausalConv3d::CausalConv3d;

    void init_typed(ggml_context* ctx, ggml_type wtype) {
        params["weight"] = ggml_new_tensor_4d(ctx,
                                              wtype,
                                              std::get<2>(kernel_size),
                                              std::get<1>(kernel_size),
                                              std::get<0>(kernel_size),
                                              in_channels * out_channels);
        if (bias) {
            params["bias"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_channels);
        }
    }

    ggml_tensor* weight_tensor() { return params.at("weight"); }
    ggml_tensor* bias_tensor() { return bias ? params.at("bias") : nullptr; }

    ggml_tensor* forward_ref_3d(GGMLRunnerContext* ctx,
                                ggml_tensor* x,
                                ggml_tensor* cache_x,
                                bool direct_3d) {
        ggml_tensor* w = params.at("weight");
        ggml_tensor* b = bias ? params.at("bias") : nullptr;

        int lp0 = std::get<2>(padding);
        int rp0 = std::get<2>(padding);
        int lp1 = std::get<1>(padding);
        int rp1 = std::get<1>(padding);
        int lp2 = 2 * std::get<0>(padding);
        int rp2 = 0;

        if (cache_x != nullptr && lp2 > 0) {
            x = ggml_concat(ctx->ggml_ctx, cache_x, x, 2);
            lp2 -= static_cast<int>(cache_x->ne[2]);
        }

        x = ggml_ext_pad_ext(ctx->ggml_ctx, ctx->backend, x,
                             lp0, rp0, lp1, rp1, lp2, rp2, 0, 0,
                             ctx->circular_x_enabled, ctx->circular_y_enabled);
        return ggml_ext_conv_3d(ctx->ggml_ctx, ctx->backend, x, w, b, in_channels,
                                std::get<2>(stride), std::get<1>(stride), std::get<0>(stride),
                                0, 0, 0,
                                std::get<2>(dilation), std::get<1>(dilation), std::get<0>(dilation),
                                false, direct_3d, scale);
    }
};

struct GraphAudit {
    int n_nodes               = 0;
    int n_im2col_3d           = 0;
    int n_conv_3d             = 0;
    int n_im2col_2d           = 0;
    int n_conv_2d             = 0;
    int n_pad                 = 0;
    int n_cont                = 0;
    int n_weight_gather_conts = 0;
    int n_bad_weight_conts    = 0;
};

static GraphAudit audit_graph(const ggml_cgraph* gf, const ggml_tensor* weight_param = nullptr) {
    GraphAudit a;
    a.n_nodes = ggml_graph_n_nodes(const_cast<ggml_cgraph*>(gf));
    for (int i = 0; i < a.n_nodes; ++i) {
        const ggml_tensor* node = ggml_graph_node(const_cast<ggml_cgraph*>(gf), i);
        switch (node->op) {
            case GGML_OP_IM2COL_3D: a.n_im2col_3d++; break;
            case GGML_OP_CONV_3D:   a.n_conv_3d++;   break;
            case GGML_OP_IM2COL:    a.n_im2col_2d++; break;
            case GGML_OP_CONV_2D:   a.n_conv_2d++;   break;
            case GGML_OP_PAD:       a.n_pad++;       break;
            case GGML_OP_CONT: {
                a.n_cont++;
                const ggml_tensor* src0 = node->src[0];
                // Check if this CONT materializes a strided view of a weight tensor.
                bool is_weight_view = false;
                if (src0 != nullptr && src0->view_src != nullptr) {
                    if (weight_param != nullptr) {
                        is_weight_view = (src0->view_src == weight_param);
                    } else if (src0->type == GGML_TYPE_F16 && src0->ne[2] == 1 && src0->ne[3] == 1 &&
                               src0->nb[1] > static_cast<size_t>(src0->ne[0]) * ggml_type_size(src0->type)) {
                        is_weight_view = true;
                    }
                }
                if (is_weight_view) {
                    // Verify Hexagon HTP HTP_COPY_KERNEL_GATHER_ROWS eligibility:
                    //   - F16 or F32
                    //   - dim 0 dense (nb[0] == elem_size)
                    //   - ne[0] <= 128 / elem_size (64 for F16, 32 for F32)
                    //   - nb[1] >= ne[0] * elem_size
                    //   - outer dims contiguous (ne[2] == 1 && ne[3] == 1)
                    const size_t es = ggml_type_size(src0->type);
                    const bool ok = (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32) &&
                                    src0->nb[0] == es &&
                                    src0->ne[0] > 0 &&
                                    static_cast<size_t>(src0->ne[0]) <= 128 / es &&
                                    src0->nb[1] >= static_cast<size_t>(src0->ne[0]) * es &&
                                    src0->ne[2] == 1 &&
                                    src0->ne[3] == 1;
                    if (ok) {
                        a.n_weight_gather_conts++;
                    } else {
                        a.n_bad_weight_conts++;
                    }
                }
                break;
            }
            default: break;
        }
    }
    return a;
}

static std::vector<float> make_deterministic_data(size_t count, uint32_t seed, float scale) {
    std::vector<float> out(count);
    uint32_t s = seed;
    for (size_t i = 0; i < count; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>(s >> 8) / 16777216.0f;  // [0, 1)
        out[i]        = (u * 2.0f - 1.0f) * scale;
    }
    return out;
}

static void fill_tensor_f32_or_f16(ggml_tensor* t, const std::vector<float>& vals) {
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, vals.data(), 0, vals.size() * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(vals.size());
        ggml_fp32_to_fp16_row(vals.data(), h.data(), vals.size());
        ggml_backend_tensor_set(t, h.data(), 0, h.size() * sizeof(ggml_fp16_t));
    } else {
        std::fprintf(stderr, "Unsupported test tensor type %s\n", ggml_type_name(t->type));
        std::abort();
    }
}

struct CaseSpec {
    std::string name;
    int64_t W;
    int64_t H;
    int64_t T;
    int64_t cache_T;  // 0 => cache_x == nullptr
    int64_t IC;
    int64_t OC;
    std::tuple<int, int, int> kernel;
    std::tuple<int, int, int> stride;
    std::tuple<int, int, int> padding;
    std::tuple<int, int, int> dilation;
    ggml_type wtype;
    bool has_bias;
    bool conv2d_direct;
    bool circular_x;
    bool circular_y;
    bool non_contig_x;  // slice frame 0 from a T=3 input tensor
    float scale;
    bool expect_2d_fast_path;
    bool expect_fused_pad;
    bool run_bench;
};

struct RunResult {
    std::vector<float> output;
    int64_t ne[4]          = {0, 0, 0, 0};
    GraphAudit audit       = {};
    size_t compute_bytes   = 0;
    double median_ms       = 0.0;
};

static RunResult run_graph_mode(ggml_backend_t backend,
                                const CaseSpec& spec,
                                const std::vector<float>& w_vals,
                                const std::vector<float>& b_vals,
                                const std::vector<float>& x_vals,
                                const std::vector<float>& cache_vals,
                                bool use_ref_3d,
                                bool ref_direct_3d,
                                bool time_it) {
    // 1. Allocate weight/bias params in their own backend buffer (mirrors GGMLRunner).
    ggml_init_params p_init{4u << 20, nullptr, true};
    ggml_context* p_ctx = ggml_init(p_init);
    TestCausalConv3d conv(spec.IC, spec.OC, spec.kernel, spec.stride, spec.padding, spec.dilation, spec.has_bias);
    conv.set_scale(spec.scale);
    conv.init_typed(p_ctx, spec.wtype);
    ggml_backend_buffer_t p_buf = ggml_backend_alloc_ctx_tensors(p_ctx, backend);
    if (!p_buf) {
        std::fprintf(stderr, "[%s] failed to allocate param buffer\n", spec.name.c_str());
        std::abort();
    }
    fill_tensor_f32_or_f16(conv.weight_tensor(), w_vals);
    if (spec.has_bias) {
        fill_tensor_f32_or_f16(conv.bias_tensor(), b_vals);
    }

    // 2. Build compute graph.
    ggml_init_params g_init{16u << 20, nullptr, true};
    ggml_context* g_ctx = ggml_init(g_init);

    ggml_tensor* x_raw = nullptr;
    ggml_tensor* x_in  = nullptr;
    if (spec.non_contig_x) {
        x_raw = ggml_new_tensor_4d(g_ctx, GGML_TYPE_F32, spec.W, spec.H, 3, spec.IC);
        ggml_set_input(x_raw);
        x_in = ggml_ext_slice(g_ctx, x_raw, 2, 0, 1, false);
    } else {
        x_raw = ggml_new_tensor_4d(g_ctx, GGML_TYPE_F32, spec.W, spec.H, spec.T, spec.IC);
        ggml_set_input(x_raw);
        x_in = x_raw;
    }

    ggml_tensor* cache_in = nullptr;
    if (spec.cache_T > 0) {
        cache_in = ggml_new_tensor_4d(g_ctx, GGML_TYPE_F32, spec.W, spec.H, spec.cache_T, spec.IC);
        ggml_set_input(cache_in);
    }

    GGMLRunnerContext rctx;
    rctx.backend               = backend;
    rctx.ggml_ctx              = g_ctx;
    rctx.conv2d_direct_enabled = spec.conv2d_direct;
    rctx.conv3d_direct_enabled = false;
    rctx.circular_x_enabled    = spec.circular_x;
    rctx.circular_y_enabled    = spec.circular_y;

    ggml_tensor* out = use_ref_3d
                           ? conv.forward_ref_3d(&rctx, x_in, cache_in, ref_direct_3d)
                           : conv.forward(&rctx, x_in, cache_in);
    ggml_set_output(out);

    ggml_cgraph* gf = ggml_new_graph_custom(g_ctx, 2048, false);
    ggml_build_forward_expand(gf, out);

    RunResult res;
    for (int d = 0; d < 4; ++d) {
        res.ne[d] = out->ne[d];
    }
    res.audit = audit_graph(gf, conv.weight_tensor());

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_reserve(allocr, gf) || !ggml_gallocr_alloc_graph(allocr, gf)) {
        std::fprintf(stderr, "[%s] ggml_gallocr_alloc_graph failed\n", spec.name.c_str());
        std::abort();
    }
    res.compute_bytes = ggml_gallocr_get_buffer_size(allocr, 0);

    ggml_backend_tensor_set(x_raw, x_vals.data(), 0, x_vals.size() * sizeof(float));
    if (cache_in != nullptr) {
        ggml_backend_tensor_set(cache_in, cache_vals.data(), 0, cache_vals.size() * sizeof(float));
    }

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[%s] graph compute failed\n", spec.name.c_str());
        std::abort();
    }

    res.output.resize(static_cast<size_t>(ggml_nelements(out)));
    ggml_backend_tensor_get(out, res.output.data(), 0, res.output.size() * sizeof(float));

    if (time_it) {
        // Warmup + 5 timed runs -> median wall time in ms.
        constexpr int kRuns = 5;
        std::vector<double> times_ms;
        times_ms.reserve(kRuns);
        for (int r = 0; r < kRuns; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "[%s] timed graph compute failed\n", spec.name.c_str());
                std::abort();
            }
            const auto t1 = std::chrono::steady_clock::now();
            times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(times_ms.begin(), times_ms.end());
        res.median_ms = times_ms[kRuns / 2];
    }

    ggml_gallocr_free(allocr);
    ggml_free(g_ctx);
    ggml_backend_buffer_free(p_buf);
    ggml_free(p_ctx);
    return res;
}

struct ErrMetrics {
    double max_abs  = 0.0;
    double rel_linf = 0.0;
};

static ErrMetrics compare_outputs(const std::vector<float>& ref, const std::vector<float>& opt) {
    if (ref.size() != opt.size()) {
        std::fprintf(stderr, "Output size mismatch: ref=%zu opt=%zu\n", ref.size(), opt.size());
        std::abort();
    }
    ErrMetrics m;
    double ref_linf = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double o = static_cast<double>(opt[i]);
        if (!std::isfinite(r) || !std::isfinite(o)) {
            std::fprintf(stderr, "Non-finite output at index %zu (ref=%g opt=%g)\n", i, r, o);
            std::abort();
        }
        const double ae = std::fabs(o - r);
        if (ae > m.max_abs) m.max_abs = ae;
        if (std::fabs(r) > ref_linf) ref_linf = std::fabs(r);
    }
    m.rel_linf = m.max_abs / std::max(ref_linf, 1e-6);
    return m;
}

static bool run_case(ggml_backend_t backend, const CaseSpec& spec, uint32_t seed) {
    const int kt = std::get<0>(spec.kernel);
    const int kh = std::get<1>(spec.kernel);
    const int kw = std::get<2>(spec.kernel);

    const size_t w_count = static_cast<size_t>(kw) * kh * kt * spec.IC * spec.OC;
    const float w_scale  = 1.0f / std::sqrt(static_cast<float>(kw * kh * kt * spec.IC));
    const auto w_vals    = make_deterministic_data(w_count, seed + 1u, w_scale);
    const auto b_vals    = make_deterministic_data(static_cast<size_t>(spec.OC), seed + 2u, 0.25f);
    const int64_t x_t    = spec.non_contig_x ? 3 : spec.T;
    const auto x_vals    = make_deterministic_data(static_cast<size_t>(spec.W) * spec.H * x_t * spec.IC, seed + 3u, 1.0f);
    const auto c_vals    = spec.cache_T > 0
                               ? make_deterministic_data(static_cast<size_t>(spec.W) * spec.H * spec.cache_T * spec.IC, seed + 4u, 1.0f)
                               : std::vector<float>{};

    // Always run 3D im2col_3d reference.
    const RunResult ref_im2col = run_graph_mode(backend, spec, w_vals, b_vals, x_vals, c_vals,
                                                /*use_ref_3d=*/true, /*ref_direct_3d=*/false, spec.run_bench);
    const RunResult opt        = run_graph_mode(backend, spec, w_vals, b_vals, x_vals, c_vals,
                                                /*use_ref_3d=*/false, /*ref_direct_3d=*/false, spec.run_bench);

    // Shape identity check.
    for (int d = 0; d < 4; ++d) {
        if (ref_im2col.ne[d] != opt.ne[d]) {
            std::fprintf(stderr, "FAIL [%s]: shape mismatch dim %d: ref=%lld opt=%lld\n",
                         spec.name.c_str(), d, (long long) ref_im2col.ne[d], (long long) opt.ne[d]);
            return false;
        }
    }

    // Graph dispatch audit.
    if (spec.expect_2d_fast_path) {
        if (opt.audit.n_im2col_3d != 0 || opt.audit.n_conv_3d != 0) {
            std::fprintf(stderr, "FAIL [%s]: expected 2D fast path, got im2col_3d=%d conv_3d=%d\n",
                         spec.name.c_str(), opt.audit.n_im2col_3d, opt.audit.n_conv_3d);
            return false;
        }
        if (spec.conv2d_direct) {
            if (opt.audit.n_conv_2d != 1 || opt.audit.n_im2col_2d != 0) {
                std::fprintf(stderr, "FAIL [%s]: expected 1 CONV_2D and 0 IM2COL, got conv2d=%d im2col=%d\n",
                             spec.name.c_str(), opt.audit.n_conv_2d, opt.audit.n_im2col_2d);
                return false;
            }
        } else {
            if (opt.audit.n_im2col_2d != 1 || opt.audit.n_conv_2d != 0) {
                std::fprintf(stderr, "FAIL [%s]: expected 1 IM2COL and 0 CONV_2D, got im2col=%d conv2d=%d\n",
                             spec.name.c_str(), opt.audit.n_im2col_2d, opt.audit.n_conv_2d);
                return false;
            }
        }
        if (spec.expect_fused_pad && opt.audit.n_pad != 0) {
            std::fprintf(stderr, "FAIL [%s]: expected fused spatial pad (n_pad=0), got n_pad=%d\n",
                         spec.name.c_str(), opt.audit.n_pad);
            return false;
        }
        if (kt > 1) {
            if (opt.audit.n_weight_gather_conts != 1 || opt.audit.n_bad_weight_conts != 0) {
                std::fprintf(stderr, "FAIL [%s]: weight-slice CONT failed Hexagon GATHER_ROWS layout check (good=%d bad=%d)\n",
                             spec.name.c_str(), opt.audit.n_weight_gather_conts, opt.audit.n_bad_weight_conts);
                return false;
            }
        }
    } else {
        if (opt.audit.n_im2col_3d == 0 || opt.audit.n_conv_2d != 0 || opt.audit.n_im2col_2d != 0) {
            std::fprintf(stderr, "FAIL [%s]: negative guard broken! im2col_3d=%d conv2d=%d im2col=%d\n",
                         spec.name.c_str(), opt.audit.n_im2col_3d, opt.audit.n_conv_2d, opt.audit.n_im2col_2d);
            return false;
        }
    }

    const ErrMetrics err_im2col = compare_outputs(ref_im2col.output, opt.output);

    // For F32 weights with conv2d_direct=true, ggml_conv_3d (im2col_3d) rounds activations
    // to F16 whereas ggml_conv_2d_direct keeps F32 activations; also verify against F32
    // ggml_conv_3d_direct to confirm exact mathematical equivalence to F32 precision.
    ErrMetrics err_direct3d = {};
    bool checked_direct3d   = false;
    if (spec.expect_2d_fast_path && spec.wtype == GGML_TYPE_F32 && spec.conv2d_direct) {
        const RunResult ref_direct = run_graph_mode(backend, spec, w_vals, b_vals, x_vals, c_vals,
                                                    /*use_ref_3d=*/true, /*ref_direct_3d=*/true, /*time_it=*/false);
        err_direct3d     = compare_outputs(ref_direct.output, opt.output);
        checked_direct3d = true;
    }

    // Strict tolerance gates:
    //   - Negative guards (identical 3D path): exact 0.0
    //   - F16 weights (both paths quantize activations to F16): max_abs < 1e-4, rel_linf < 1e-4
    //   - F32 weights + 2D im2col (both paths quantize activations to F16): max_abs < 1e-4, rel_linf < 1e-4
    //   - F32 weights + 2D direct vs 3D direct (both F32): max_abs < 1e-5, rel_linf < 1e-5
    //     and vs 3D im2col_3d (F16 activation rounding): max_abs < 1e-3, rel_linf < 1e-3
    bool pass = true;
    if (!spec.expect_2d_fast_path) {
        pass = (err_im2col.max_abs == 0.0);
    } else if (checked_direct3d) {
        pass = (err_direct3d.max_abs < 1e-5 && err_direct3d.rel_linf < 1e-5 &&
                err_im2col.max_abs < 1e-3 && err_im2col.rel_linf < 1e-3);
    } else {
        pass = (err_im2col.max_abs < 1e-4 && err_im2col.rel_linf < 1e-4);
    }

    const double mem_ratio = opt.compute_bytes > 0
                                 ? static_cast<double>(ref_im2col.compute_bytes) / static_cast<double>(opt.compute_bytes)
                                 : 0.0;

    std::printf("%-42s | %-4s | abs=%9.2e rel=%9.2e",
                spec.name.c_str(), pass ? "PASS" : "FAIL", err_im2col.max_abs, err_im2col.rel_linf);
    if (checked_direct3d) {
        std::printf(" (vs3Ddir abs=%.2e rel=%.2e)", err_direct3d.max_abs, err_direct3d.rel_linf);
    }
    std::printf(" | buf: %8.2f -> %8.2f MiB (%5.2fx)",
                ref_im2col.compute_bytes / (1024.0 * 1024.0),
                opt.compute_bytes / (1024.0 * 1024.0),
                mem_ratio);
    if (spec.run_bench) {
        const double speedup = opt.median_ms > 0.0 ? ref_im2col.median_ms / opt.median_ms : 0.0;
        std::printf(" | cpu: %7.2f -> %7.2f ms (%4.2fx)",
                    ref_im2col.median_ms, opt.median_ms, speedup);
    }
    std::printf("\n");

    if (!pass) {
        std::fprintf(stderr, "FAIL [%s]: error exceeded tolerance\n", spec.name.c_str());
    }
    return pass;
}

static size_t measure_single_layer_buf(ggml_backend_t backend,
                                       int64_t W, int64_t H, int64_t IC, int64_t OC,
                                       bool use_ref_3d, bool conv2d_direct) {
    ggml_init_params p_init{4u << 20, nullptr, true};
    ggml_context* p_ctx = ggml_init(p_init);
    TestCausalConv3d conv(IC, OC, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, true);
    conv.init_typed(p_ctx, GGML_TYPE_F16);

    ggml_init_params g_init{16u << 20, nullptr, true};
    ggml_context* g_ctx = ggml_init(g_init);
    ggml_tensor* x = ggml_new_tensor_4d(g_ctx, GGML_TYPE_F32, W, H, 1, IC);
    ggml_set_input(x);

    GGMLRunnerContext rctx;
    rctx.backend               = backend;
    rctx.ggml_ctx              = g_ctx;
    rctx.conv2d_direct_enabled = conv2d_direct;

    ggml_tensor* y = use_ref_3d ? conv.forward_ref_3d(&rctx, x, nullptr, false)
                                : conv.forward(&rctx, x, nullptr);
    ggml_set_output(y);

    ggml_cgraph* gf = ggml_new_graph_custom(g_ctx, 1024, false);
    ggml_build_forward_expand(gf, y);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    size_t bytes          = 0;
    ggml_gallocr_reserve_n_size(allocr, gf, nullptr, nullptr, &bytes);
    ggml_gallocr_free(allocr);
    ggml_free(g_ctx);
    ggml_free(p_ctx);
    return bytes;
}

// Dry-run graph audit + ggml_gallocr_reserve_n_size on the REAL WAN::Decoder3d
// (30 3x3x3 CausalConv3d layers, dims=[384,384,192,96], z_dim=16, out_channels=3).
static bool audit_full_wan_decoder(ggml_backend_t backend, int64_t out_w, int64_t out_h) {
    ggml_init_params p_init{64u << 20, nullptr, true};
    ggml_context* p_ctx = ggml_init(p_init);
    WAN::WanVAE vae(/*decode_only=*/true, VERSION_WAN2, /*is_2D=*/false);
    vae.init(p_ctx, {}, "");

    bool ok = true;
    for (bool direct : {false, true}) {
        ggml_init_params g_init{64u << 20, nullptr, true};
        ggml_context* g_ctx = ggml_init(g_init);
        ggml_tensor* z = ggml_new_tensor_4d(g_ctx, GGML_TYPE_F32, out_w / 8, out_h / 8, 1, 16);
        ggml_set_input(z);

        GGMLRunnerContext rctx;
        rctx.backend               = backend;
        rctx.ggml_ctx              = g_ctx;
        rctx.conv2d_direct_enabled = direct;
        rctx.conv3d_direct_enabled = false;

        ggml_tensor* y = vae.decode(&rctx, z, 1);
        ggml_set_output(y);

        ggml_cgraph* gf = ggml_new_graph_custom(g_ctx, 32768, false);
        ggml_build_forward_expand(gf, y);

        const GraphAudit a = audit_graph(gf, nullptr);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        size_t bytes          = 0;
        ggml_gallocr_reserve_n_size(allocr, gf, nullptr, nullptr, &bytes);
        ggml_gallocr_free(allocr);

        const bool shape_ok = (y->ne[0] == out_w && y->ne[1] == out_h && y->ne[2] == 1 && y->ne[3] == 3);
        const bool ops_ok   = (a.n_im2col_3d == 0 && a.n_conv_3d == 0 && a.n_bad_weight_conts == 0 &&
                             (direct ? (a.n_conv_2d >= 30 && a.n_im2col_2d == 0)
                                     : (a.n_im2col_2d >= 30 && a.n_conv_2d == 0)));
        std::printf("Full WanVAE::decode %lldx%lld (%s): %s | nodes=%d im2col3d=%d conv3d=%d conv2d=%d im2col2d=%d w_gather_cont=%d pad=%d | peak_buf=%.2f MiB\n",
                    (long long) out_w, (long long) out_h, direct ? "conv2d_direct" : "conv2d_im2col",
                    (shape_ok && ops_ok) ? "PASS" : "FAIL",
                    a.n_nodes, a.n_im2col_3d, a.n_conv_3d, a.n_conv_2d, a.n_im2col_2d,
                    a.n_weight_gather_conts, a.n_pad, bytes / (1024.0 * 1024.0));
        if (!shape_ok || !ops_ok) {
            ok = false;
        }
        ggml_free(g_ctx);
    }

    ggml_free(p_ctx);
    return ok;
}

}  // namespace

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) {
        std::fprintf(stderr, "Failed to initialize CPU backend\n");
        return 1;
    }
    ggml_backend_cpu_set_n_threads(backend, 4);

    std::printf("=== Wan 2.1 CausalConv3d Single-Frame 2D Fast Path Unit Tests ===\n");

    const std::vector<CaseSpec> cases = {
        // --- Real Wan 2.1 VAE shapes (F16 & F32, with/without bias, direct & im2col) ---
        {"wan_32x32_96x96_k3_f16_bias_dir",     32, 32, 1, 0,  96,  96, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, true,  true,  true},
        {"wan_32x32_96x96_k3_f16_bias_im2c",    32, 32, 1, 0,  96,  96, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  false, false, false, false, 1.0f, true,  true,  true},
        {"wan_32x32_96x96_k3_f16_nobias_dir",   32, 32, 1, 0,  96,  96, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, false, true,  false, false, false, 1.0f, true,  true,  false},
        {"wan_32x32_96x96_k3_f32_bias_dir",     32, 32, 1, 0,  96,  96, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F32, true,  true,  false, false, false, 1.0f, true,  true,  false},
        {"wan_32x32_96x96_k3_f32_bias_im2c",    32, 32, 1, 0,  96,  96, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F32, true,  false, false, false, false, 1.0f, true,  true,  false},
        {"wan_32x32_96x96_k3_f32_nobias_dir",   32, 32, 1, 0,  96,  96, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F32, false, true,  false, false, false, 1.0f, true,  true,  false},
        {"wan_64x64_192x96_k3_f16_bias_dir",    64, 64, 1, 0, 192,  96, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, true,  true,  true},
        {"wan_64x64_192x96_k3_f16_bias_im2c",   64, 64, 1, 0, 192,  96, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  false, false, false, false, 1.0f, true,  true,  true},
        {"wan_64x64_192x96_k3_f32_bias_dir",    64, 64, 1, 0, 192,  96, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F32, true,  true,  false, false, false, 1.0f, true,  true,  false},
        {"wan_16x16_384x384_k3_f16_bias_dir",   16, 16, 1, 0, 384, 384, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, true,  true,  true},
        {"wan_16x16_384x384_k3_f16_bias_im2c",  16, 16, 1, 0, 384, 384, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  false, false, false, false, 1.0f, true,  true,  true},
        {"wan_16x16_384x384_k3_f32_bias_dir",   16, 16, 1, 0, 384, 384, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F32, true,  true,  false, false, false, 1.0f, true,  true,  false},

        // --- Edge positive cases: asymmetric spatial stride/pad, 3x1x1, scale, circular_x, non-contig, kt=1 ---
        {"asym_stride_h2_k3_f16_dir",           32, 32, 1, 0,  64,  96, {3,3,3}, {1,2,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, true,  true,  false},
        {"asym_stride_h2_k3_f32_im2c",          32, 32, 1, 0,  64,  96, {3,3,3}, {1,2,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F32, true,  false, false, false, false, 1.0f, true,  true,  false},
        {"asym_pad_h2_w1_k3_f16_dir",           16, 16, 1, 0,  32,  48, {3,3,3}, {1,1,1}, {1,2,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, true,  false, false},
        {"time_conv_3x1x1_f16_bias_dir",        16, 16, 1, 0,  96, 192, {3,1,1}, {1,1,1}, {1,0,0}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, true,  true,  false},
        {"scaled_1_over_128_k3_f16_dir",        16, 16, 1, 0,  64,  64, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f/128.0f, true, true, false},
        {"circular_x_only_k3_f16_dir",          16, 16, 1, 0,  32,  32, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  true,  false, false, 1.0f, true,  false, false},
        {"noncontig_slice_t0_k3_f16_dir",       16, 16, 1, 0,  32,  32, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, true,  1.0f, true,  true,  false},
        {"singleton_k1x3x3_pad011_f16_dir",     16, 16, 1, 0,  32,  32, {1,3,3}, {1,1,1}, {0,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, true,  true,  false},
        {"singleton_k1x1x1_shortcut_f16_dir",   16, 16, 1, 0,  64,  32, {1,1,1}, {1,1,1}, {0,0,0}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, true,  true,  false},

        // --- Negative guard tests: MUST stay on 3D path and match bit-for-bit ---
        {"neg_guard_T2_k3_f16",                 16, 16, 2, 0,  32,  32, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, false, false, false},
        {"neg_guard_cache_1frame_k3_f16",       16, 16, 1, 1,  32,  32, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, false, false, false},
        {"neg_guard_cache_2frame_k3_f16",       16, 16, 1, 2,  32,  32, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, false, false, false},
        {"neg_guard_asym_kt2_padt1_OD2",        16, 16, 1, 0,  32,  32, {2,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, false, false, false},
        {"neg_guard_stride_t2_k3_f16",          16, 16, 1, 0,  32,  32, {3,3,3}, {2,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, false, false, false},
        {"neg_guard_dilation_t2_k3_f16",        16, 16, 1, 0,  32,  32, {3,3,3}, {1,1,1}, {2,1,1}, {2,1,1}, GGML_TYPE_F16, true,  true,  false, false, false, 1.0f, false, false, false},
        {"neg_guard_circular_xy_k3_f16",        16, 16, 1, 0,  32,  32, {3,3,3}, {1,1,1}, {1,1,1}, {1,1,1}, GGML_TYPE_F16, true,  true,  true,  true,  false, 1.0f, false, false, false},
    };

    bool all_ok = true;
    uint32_t seed = 1000u;
    for (const auto& c : cases) {
        if (!run_case(backend, c, seed)) {
            all_ok = false;
        }
        seed += 17u;
    }

    std::printf("\n=== High-Resolution Untiled Wan 2.1 Layer Peak Buffer (ggml_gallocr_reserve_n_size) ===\n");
    struct HiResShape {
        const char* label;
        int64_t W, H, IC, OC;
    };
    const HiResShape hires[] = {
        {"512x512  IC=192 OC=192 (up2)",  512,  512, 192, 192},
        {"512x512  IC=96  OC=96  (up3)",  512,  512,  96,  96},
        {"1024x1024 IC=96 OC=96  (up3)", 1024, 1024,  96,  96},
    };
    for (const auto& s : hires) {
        const size_t b3d   = measure_single_layer_buf(backend, s.W, s.H, s.IC, s.OC, true,  false);
        const size_t b2im  = measure_single_layer_buf(backend, s.W, s.H, s.IC, s.OC, false, false);
        const size_t b2dir = measure_single_layer_buf(backend, s.W, s.H, s.IC, s.OC, false, true);
        std::printf("%-30s | 3D im2col=%8.2f MiB | 2D im2col=%8.2f MiB (%5.2fx) | 2D direct=%8.2f MiB (%5.2fx)\n",
                    s.label,
                    b3d / (1024.0 * 1024.0),
                    b2im / (1024.0 * 1024.0),
                    static_cast<double>(b3d) / static_cast<double>(b2im),
                    b2dir / (1024.0 * 1024.0),
                    static_cast<double>(b3d) / static_cast<double>(b2dir));
        if (!(b2im < b3d && b2dir < b2im)) {
            std::fprintf(stderr, "FAIL: expected 2D direct < 2D im2col < 3D im2col for %s\n", s.label);
            all_ok = false;
        }
    }

    std::printf("\n=== Full Wan 2.1 VAE Decoder Single-Frame Graph Audit ===\n");
    if (!audit_full_wan_decoder(backend, 512, 512)) {
        all_ok = false;
    }
    if (!audit_full_wan_decoder(backend, 1024, 1024)) {
        all_ok = false;
    }

    ggml_backend_free(backend);
    std::printf("\nOVERALL: %s\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
