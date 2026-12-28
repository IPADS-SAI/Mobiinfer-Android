// Run on device with and without GGML_HEXAGON_INT_HMX using identical inputs.
#include "ggml-backend.h"
#include "ggml.h"
#include "../ggml/src/ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// On a profiled run, require the DSP to report every expected projection.
// Short expert routes must use the same arithmetic as full tiles.
static ggml_log_callback     original_log;
static void *                original_data;
static std::atomic<unsigned> int_hits{ 0 };
static std::atomic<unsigned> profiles{ 0 };
static std::atomic<unsigned> paired_ops{ 0 }, glu_ops{ 0 }, cached_ops{ 0 }, routed_glu_ops{ 0 };
static std::atomic<unsigned> ddr_ops{ 0 };
static std::atomic<unsigned> half_down_ops{ 0 }, sum_ops{ 0 }, shared_sum_ops{ 0 };
static bool                  check_profiles = false;

static void count_hits(enum ggml_log_level level, const char * text, void * data) {
    half_down_ops += std::strstr(text, " half_down=1") != nullptr;
    sum_ops += std::strstr(text, " profile-op MUL+ADD_WSUM") != nullptr;
    shared_sum_ops += std::strstr(text, " profile-op MUL+ADD_WSUM+SHEXP") != nullptr;
    const bool routed_glu = std::strstr(text, " profile-op SWIGLU+MUL_MAT_ID") != nullptr;
    if (routed_glu || std::strstr(text, " profile-op MUL_MAT")) {
        ++profiles;
        if (routed_glu) {
            ++routed_glu_ops;
        }
        if (const char * hit = std::strstr(text, " int_hmx=")) {
            int_hits += std::strtoul(hit + std::strlen(" int_hmx="), nullptr, 10);
            paired_ops += std::strstr(hit, " int_pair=1") != nullptr;
            glu_ops += std::strstr(hit, " int_glu=1") != nullptr;
            cached_ops += std::strstr(hit, " int_cache=1") != nullptr;
            ddr_ops += std::strstr(hit, " int_ddr=1") != nullptr;
        }
    }
    original_log(level, text, data);
}

enum class routing { broadcast, down, swiglu_down, negative, update, swiglu_pair };

static bool check(ggml_backend_t htp,
                  ggml_type      type,
                  int            k,
                  int            n,
                  int            m,
                  bool           routed,
                  bool           fp16,
                  int            repeats,
                  int            used      = 1,
                  bool           paired    = false,
                  ggml_prec      precision = GGML_PREC_DEFAULT,
                  routing        layout    = routing::broadcast) {
    const bool                      down     = layout == routing::down || layout == routing::swiglu_down;
    const bool                      preserve = layout == routing::update;
    const int                       lanes    = down ? used : 1;
    const bool                      expert_glu = layout == routing::swiglu_pair;
    const bool                      glu        = paired && (!routed || expert_glu);
    const int                       experts  = routed ? (paired ? 2 * used : (used == 1 ? 2 : used + 2)) : 1;
    std::mt19937                    rng(17);
    std::normal_distribution<float> sample(0, 0.15f);
    std::vector<float>              weights(k * n * experts), inputs(k * m * lanes), got(m * used * n);
    std::vector<int32_t>            route(m * used);
    for (auto & v : weights) {
        v = sample(rng);
    }
    for (auto & v : inputs) {
        v = sample(rng);
    }
    std::fill_n(inputs.begin(), k * lanes, 0.f);
    for (int r = 0; r < m; ++r) {
        for (int i = 0; i < used; ++i) {
            // Include partial expert tiles alongside full ones.
            route[r * used + i] =
                paired && routed ? (r % (expert_glu ? 127 : 17) == 0 ? experts - used + i : (r + i) % (experts - 1)) :
                used > 1         ? (r + i) % experts :
                                   routed && r % 4 == 1;
            if ((preserve || expert_glu || layout == routing::negative) && r > 0 && (r + i) % 7 == 1) {
                route[r * used + i] = -1;
            }
        }
    }
    const size_t         bytes = ggml_row_size(type, k);
    std::vector<uint8_t> packed(bytes * n * experts);
    ggml_quantize_chunk(type, weights.data(), packed.data(), 0, n * experts, k, nullptr);
    for (int i = 0; i < n * experts; ++i) {
        ggml_get_type_traits(type)->to_float(packed.data() + i * bytes, weights.data() + i * k, k);
    }
    ggml_context * wc = ggml_init({ 2 << 20, nullptr, true });
    auto *         w  = ggml_new_tensor_3d(wc, type, k, n, experts);
    ggml_set_name(w, down   ? "blk.0.ffn_down_exps.weight" :
                     routed ? "blk.0.ffn_gate_exps.weight" :
                     glu    ? "blk.0.ffn_gate.weight" :
                              "blk.0.attn_q.weight");
    auto * up = paired ? ggml_new_tensor_3d(wc, type, k, n, experts) : nullptr;
    if (up) {
        ggml_set_name(up, routed ? "blk.0.ffn_up_exps.weight" : "blk.0.ffn_up.weight");
    }
    auto wb = ggml_backend_alloc_ctx_tensors(wc, htp);
    if (!wb) {
        ggml_free(wc);
        return false;
    }
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    if (up) {
        // Move the first output channel to the end. The projections share X
        // and the expert IDs, but a wrong DMA slot must change the answer.
        std::rotate(packed.begin(), packed.begin() + bytes, packed.end());
        ggml_backend_tensor_set(up, packed.data(), 0, packed.size());
    }

    ggml_context * gc      = ggml_init({ 4 << 20, nullptr, true });
    auto *         x       = routed ? ggml_new_tensor_3d(gc, GGML_TYPE_F32, k, lanes, m) :
                                      ggml_new_tensor_2d(gc, fp16 ? GGML_TYPE_F16 : GGML_TYPE_F32, k, m);
    auto *         ids     = routed ? ggml_new_tensor_2d(gc, GGML_TYPE_I32, used, m) : nullptr;
    auto *         rhs     = layout == routing::swiglu_down ? ggml_dup_tensor(gc, x) : nullptr;
    auto *         act     = rhs ? ggml_swiglu_split(gc, x, rhs) : x;
    auto           project = [&](ggml_tensor * weight) {
        if (preserve) {
            auto * prior = ggml_new_tensor_3d(gc, GGML_TYPE_F32, n, used, m);
            return ggml_mul_mat_id_inplace(gc, weight, act, ids, prior);
        }
        return routed ? ggml_mul_mat_id(gc, weight, act, ids) : ggml_mul_mat(gc, weight, act);
    };
    auto * y = project(w);
    auto * z = paired && routed ? project(up) : nullptr;
    if (precision != GGML_PREC_DEFAULT) {
        ggml_mul_mat_set_prec(y, precision);
    }
    ggml_tensor * control     = nullptr;
    ggml_tensor * via_view    = nullptr;
    ggml_tensor * public_gate = nullptr;
    if (expert_glu) {
        // A projection with one user can still have multiple readers via
        // a view. Export a copy so ggml_set_output does not mark the base
        // (the direct GLU graph below shares these two projections).
        auto * view = ggml_reshape_3d(gc, y, n, used, m);
        public_gate = ggml_dup(gc, view);
        ggml_set_output(public_gate);
        via_view = ggml_swiglu_split(gc, view, z);
        y        = ggml_swiglu_split(gc, y, z);
        z        = nullptr;
        // The graph's no-fusion marker forces two ordinary MUL_MAT_ID
        // projections and a standalone SwiGLU on exactly the same inputs.
        auto * a = ggml_set_name(project(w), "gate/q4_nf");
        auto * b = ggml_set_name(project(up), "up/q4_nf");
        ggml_set_output(a);
        control  = ggml_set_name(ggml_swiglu_split(gc, a, b), "swiglu/q4_nf");
    } else if (glu) {
        y = ggml_swiglu_split(gc, y, ggml_mul_mat(gc, up, x));
    }
    auto * graph = ggml_new_graph(gc);
    ggml_build_forward_expand(graph, y);
    if (z) {
        ggml_build_forward_expand(graph, z);
    }
    auto gb = ggml_backend_alloc_ctx_tensors(gc, htp);
    if (!gb) {
        ggml_backend_buffer_free(wb);
        ggml_free(gc);
        ggml_free(wc);
        return false;
    }
    if (expert_glu) {
        // Replicate the graph allocator's reuse of the activation for the
        // larger SwiGLU output, including a partial overlap on IQ2.
        const size_t offset = type == GGML_TYPE_IQ2_NL_G16 ? 128 : 0;
        GGML_ASSERT(x->buffer == y->buffer && ggml_nbytes(y) >= ggml_nbytes(x) + offset);
        x->data = static_cast<uint8_t *>(y->data) + offset;
    } else if (fp16) {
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
    if (rhs) {
        std::vector<float> other(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            other[i]  = sample(rng);
            inputs[i] = other[i] * inputs[i] / (1.0f + std::exp(-inputs[i]));
        }
        ggml_backend_tensor_set(rhs, other.data(), 0, ggml_nbytes(rhs));
    }
    constexpr float sentinel = -7.25f;
    if (preserve || expert_glu || layout == routing::negative) {
        std::fill(got.begin(), got.end(), sentinel);
        ggml_backend_tensor_set(y, got.data(), 0, ggml_nbytes(y));
        if (z) {
            ggml_backend_tensor_set(z, got.data(), 0, ggml_nbytes(z));
        }
    }
    bool               ok = ggml_backend_supports_op(htp, y) && (!z || ggml_backend_supports_op(htp, z));
    // Compare the first and last dispatch byte-for-byte. Keep both reads
    // outside the timed iterations, including the up projection for MoE.
    std::vector<float> first(got.size() * (z ? 2 : 1));
    int64_t            elapsed = 0;
    int_hits             = 0;
    profiles             = 0;
    paired_ops = glu_ops = cached_ops = routed_glu_ops = ddr_ops = 0;
    for (int i = 0; i <= repeats && ok; i++) {
        if (expert_glu) {
            ggml_backend_tensor_set(x, inputs.data(), 0, ggml_nbytes(x));
        }
        const int64_t start = ggml_time_us();
        ok = ggml_backend_graph_compute(htp, graph) == GGML_STATUS_SUCCESS;
        if (i > 0) {
            elapsed += ggml_time_us() - start;
        }
        if (i == 0 && ok) {
            ggml_backend_tensor_get(y, first.data(), 0, ggml_nbytes(y));
            if (z) {
                ggml_backend_tensor_get(z, first.data() + got.size(), 0, ggml_nbytes(z));
            }
        }
    }
    const double us  = ok ? elapsed / double(repeats) : -1;
    double       err = 0, norm = 0, checksum = 0;
    for (int p = 0; p <= int(z != nullptr); ++p) {
        if (ok) {
            ggml_backend_tensor_get(p ? z : y, got.data(), 0, ggml_nbytes(y));
            if (std::memcmp(first.data() + p * got.size(), got.data(), ggml_nbytes(y)) != 0) {
                std::fprintf(stderr, "Inconsistent results for projection %d between repeated executions\n", p);
                ok = false;
            }
        }
        for (int r = 0; r < m * used; ++r) {
            if (route[r] < 0) {
                for (int c = 0; c < n; ++c) {
                    ok = ok && got[r * n + c] == (preserve ? sentinel : 0.f);
                }
                continue;
            }
            for (int c = 0; c < n; c += std::max(1, n / (expert_glu ? 16 : 128))) {
                const float * row = weights.data() + ((route[r] * n + c + p) % (experts * n)) * k;
                float         ref = 0;
                for (int i = 0; i < k; ++i) {
                    ref += row[i] * inputs[(down ? r : r / used) * k + i];
                }
                if (glu) {
                    const float * other = weights.data() + ((route[r] * n + c + 1) % (experts * n)) * k;
                    float         u     = 0;
                    for (int i = 0; i < k; ++i) {
                        u += other[i] * inputs[(r / used) * k + i];
                    }
                    ref = u * ref / (1 + std::exp(-ref));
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
        for (int c = 0; c < n * used; ++c) {
            ok = ok && got[c] == 0;
        }
    }
    double       rel   = std::sqrt(err / norm);
    // Identical random inputs have <0.001 relative error on the FP16 path.
    // A lower bound also catches a silent fallback on the W8A8 exercise.
    const char * mode  = std::getenv("GGML_HEXAGON_INT_HMX");
    const char * moe   = std::getenv("GGML_HEXAGON_INT_HMX_MOE");
    const bool   reuse = m / 64 >= (experts + used - 1) / used &&
                       ((used >= 8 && m >= 512) || (m >= 1024 && (used >= 4 || (used >= 2 && experts <= 16))));
    const bool   auto_shape =
        k >= 1536 && k <= (routed ? 2048 : 4096) && n <= 32768 && (routed ? !down && reuse : m >= 768 && n >= 1024);
    const bool experts_only = moe && !std::strcmp(moe, "only");
    const bool in_scope     = routed ? experts_only || (moe && !std::strcmp(moe, "1")) : !experts_only;
    const bool eligible     = mode && m >= 64 && in_scope && k % 64 == 0 && k <= 8192 && n % 64 == 0 &&
                          precision == GGML_PREC_DEFAULT &&
                          ((auto_shape && !std::strcmp(mode, "auto")) || !std::strcmp(mode, "1") ||
                           !std::strcmp(mode, "256") || !std::strcmp(mode, "512") || !std::strcmp(mode, "1024") ||
                           !std::strcmp(mode, "2048") || !std::strcmp(mode, "4096"));
    std::vector<int> rows(experts);
    for (int e : route) {
        if (e >= 0) {
            ++rows[e];
        }
    }
    const unsigned active       = std::count_if(rows.begin(), rows.end(), [](int count) { return count > 0; });
    const unsigned hits_per_run = eligible ? active * (paired ? 2 : 1) : 0;
    // Small fixtures fit even on a 4 MiB device. Larger cases can use the
    // individual projection fallback if the fused VTCM plan does not fit.
    if (check_profiles && hits_per_run && k <= 640 && paired) {
        ok = ok && (routed ? paired_ops : glu_ops).load() == unsigned(repeats + 1);
        if (routed && layout == routing::broadcast) {
            ok = ok && cached_ops == unsigned(repeats + 1);
        }
    }
    const char * fuse_down = std::getenv("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX");
    if (check_profiles && rhs && fuse_down && !std::strcmp(fuse_down, "1")) {
        ok = ok && routed_glu_ops == unsigned(repeats + 1);
    }
    if (check_profiles && (profiles == 0 || int_hits != hits_per_run * (repeats + 1))) {
        std::fprintf(stderr, "INT HMX profiles=%u hits=%u expected=%u per run x %d runs\n", profiles.load(),
                     int_hits.load(), hits_per_run, repeats + 1);
        ok = false;
    }
    if (control && ok) {
        const unsigned expected = repeats + 1;
        ok = hits_per_run && paired_ops == expected && glu_ops == expected && cached_ops == expected;
        ggml_backend_tensor_set(x, inputs.data(), 0, ggml_nbytes(x));
        auto * separate = ggml_new_graph(gc);
        ggml_build_forward_expand(separate, control);
        int_hits = glu_ops = 0;
        ok                 = ok && ggml_backend_graph_compute(htp, separate) == GGML_STATUS_SUCCESS;
        if (ok) {
            ggml_backend_tensor_get(control, got.data(), 0, ggml_nbytes(control));
            ok = int_hits == hits_per_run && glu_ops == 0 &&
                 std::memcmp(got.data(), first.data(), ggml_nbytes(control)) == 0;
        }
        if (!ok) {
            std::fprintf(stderr, "Routed SwiGLU dispatch or bitwise comparison failed\n");
        }
    }
    if (via_view && ok) {
        // The control graph used separate, unfused gate and up projections.
        auto * observed = ggml_new_graph(gc);
        ggml_build_forward_expand(observed, via_view);
        ggml_build_forward_expand(observed, public_gate);
        const auto same = [&](ggml_tensor * result, ggml_tensor * reference) {
            ggml_backend_tensor_get(reference, first.data(), 0, ggml_nbytes(reference));
            ggml_backend_tensor_get(result, got.data(), 0, ggml_nbytes(result));
            return std::memcmp(got.data(), first.data(), ggml_nbytes(result)) == 0;
        };
        const auto verify = [&](ggml_cgraph * g, ggml_tensor * result, bool fuse, const char * label) {
            ggml_backend_tensor_set(x, inputs.data(), 0, ggml_nbytes(x));
            int_hits = glu_ops = 0;
            if (ggml_backend_graph_compute(htp, g) != GGML_STATUS_SUCCESS ||
                int_hits != hits_per_run || glu_ops != unsigned(fuse) ||
                (!fuse && !same(public_gate, control->src[0])) || !same(result, control)) {
                std::fprintf(stderr, "Routed SwiGLU %s failed (integer hits=%u, fused=%u)\n",
                             label, int_hits.load(), glu_ops.load());
                return false;
            }
            return true;
        };
        ok = verify(observed, via_view, false, "indirect gate");

        // The two cached graphs share gate/up and the direct GLU. Only one
        // also exports the gate. Profiling exercises replay of raw opnodes.
        auto * shared = ggml_new_graph(gc);
        ggml_build_forward_expand(shared, y);
        ggml_build_forward_expand(shared, public_gate);
        shared->uid = ggml_graph_next_uid();
        graph->uid  = ggml_graph_next_uid();
        ok = ok && verify(shared, y, false, "shared gate") && verify(graph, y, true, "private gate") &&
             verify(shared, y, false, "cached shared gate") && verify(graph, y, true, "cached private gate");
    }
    ok = ok && (hits_per_run ? rel > 0.001 && rel < 0.04 : rel < 0.001);
    std::printf("%s %s %s m=%d k=%d n=%d rel=%.6f sum=%.7f us=%.1f %s\n", ggml_type_name(type),
                preserve                    ? "moe-update" :
                layout == routing::negative ? "moe-mask" :
                rhs                         ? "moe-swiglu-down" :
                down                        ? "moe-down" :
                glu                         ? "swiglu" :
                paired                      ? "moe-pair" :
                routed                      ? "moe" :
                                              "dense",
                fp16 ? "f16" : "f32", m, k, n, rel, checksum, us, ok ? "OK" : "FAIL");
    ggml_backend_buffer_free(gb);
    ggml_backend_buffer_free(wb);
    ggml_free(gc);
    ggml_free(wc);
    return ok;
}

static bool check_long_batch(ggml_backend_t htp, bool use_cache, bool require_profile = false) {
    // A8 exceeds an 8 MiB VTCM arena once scales and weight slots are
    // included. The final staging chunk ends with an incomplete quad.
    constexpr unsigned repeats = 3;
    // At 4097 rows the 8 MiB cache limit forces per-expert packing.
    const int          rows    = use_cache ? 4093 : 4097;
    bool               ok      = check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 64, rows, true, false, repeats, 2, true);
    if (require_profile) {
        const unsigned expected = use_cache ? repeats + 1 : 0;
        std::printf("Long batch integer hits=%u cache=%u DDR=%u expected cache and DDR=%u\n", int_hits.load(),
                    cached_ops.load(), ddr_ops.load(), expected);
        ok = ok && int_hits && cached_ops == expected && ddr_ops == expected;
    } else if (check_profiles && !use_cache) {
        ok = ok && cached_ops == 0 && ddr_ops == 0;
    }
    return ok;
}

// Compare a private down -> weighted-sum edge against a public F32 down
// tensor. Both graphs produce the same outputs using identical FP16 HMX
// results. The public tensor may never use the narrow intermediate.
static bool check_half_sum(ggml_backend_t htp, ggml_type type, int tokens, int tail, bool alias, bool skip) {
    constexpr int                   K = 512, D = 2048, used = 8, experts = 12;
    std::mt19937                    rng(4237);
    std::normal_distribution<float> dist(0.0f, 0.125f);
    auto                            random_values = [&](size_t n) {
        std::vector<float> values(n);
        for (float & v : values) {
            v = dist(rng);
        }
        return values;
    };
    std::vector<uint8_t> weights(ggml_row_size(type, K) * D * experts);
    ggml_quantize_chunk(type, random_values((size_t) K * D * experts).data(), weights.data(), 0, D * experts, K,
                        nullptr);
    ggml_context * wc = ggml_init({ 1 << 20, nullptr, true });
    auto *         w  = ggml_new_tensor_3d(wc, type, K, D, experts);
    ggml_set_name(w, "blk.0.ffn_down_exps.weight");
    auto wb = ggml_backend_alloc_ctx_tensors(wc, htp);
    GGML_ASSERT(wb);
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
    std::vector<int32_t> ids(tokens * used);
    for (int r = 0; r < tokens; r++) {
        for (int e = 0; e < used; e++) {
            ids[r * used + e] = skip && (r + e) % 37 == 0 ? -1 : (7 * r + 5 * e) % experts;
        }
    }
    auto               a           = random_values((size_t) K * used * tokens);
    auto               weights_out = random_values((size_t) used * tokens);
    auto               shared      = random_values((size_t) D * tokens);
    auto               residual    = random_values((size_t) D * tokens);
    auto               gate        = random_values(tokens);
    std::vector<float> ref;
    bool               ok = true;
    for (bool expose : { true, false }) {
        auto * ctx    = ggml_init({ 1 << 20, nullptr, true });
        auto * g      = ggml_new_graph(ctx);
        auto * input  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, used, tokens);
        auto * routes = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, tokens);
        auto * down   = ggml_mul_mat_id(ctx, w, input, routes);
        if (expose) {
            ggml_set_output(down);
        }
        auto * scores = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, used, tokens);
        auto * scaled = ggml_mul(ctx, down, scores);
        ggml_set_name(down, "ffn_moe_down-0");
        ggml_build_forward_expand(g, scaled);
        ggml_tensor * view[used];
        for (int e = 0; e < used; e++) {
            view[e] = ggml_view_2d(ctx, scaled, D, tokens, scaled->nb[2], e * scaled->nb[1]);
            ggml_build_forward_expand(g, view[e]);
        }
        auto * out = view[0];
        for (int e = 1; e < used; e++) {
            out = ggml_add(ctx, out, view[e]);
            ggml_build_forward_expand(g, out);
        }
        auto * sh  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, tokens);
        auto * sg  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, tokens);
        auto * res = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, tokens);
        if (tail >= 1) {
            out = ggml_add(ctx, out, ggml_mul(ctx, sh, sg));
            ggml_build_forward_expand(g, out);
        }
        if (tail >= 2) {
            out = ggml_add(ctx, out, res);
            ggml_build_forward_expand(g, out);
        }
        ggml_set_output(out);
        auto b = ggml_backend_alloc_ctx_tensors(ctx, htp);
        GGML_ASSERT(b);
        // Alias only the kernel being tested. The disjoint public result
        // supplies the reference for a partial-overlap buffer reuse.
        if (alias && !expose) {
            out->data = (uint8_t *) down->data + down->nb[2] * 3 + 128;
        }
        ggml_backend_tensor_set(input, a.data(), 0, ggml_nbytes(input));
        ggml_backend_tensor_set(routes, ids.data(), 0, ggml_nbytes(routes));
        ggml_backend_tensor_set(scores, weights_out.data(), 0, ggml_nbytes(scores));
        ggml_backend_tensor_set(sh, shared.data(), 0, ggml_nbytes(sh));
        ggml_backend_tensor_set(res, residual.data(), 0, ggml_nbytes(res));
        ggml_backend_tensor_set(sg, gate.data(), 0, ggml_nbytes(sg));
        half_down_ops  = 0;
        sum_ops        = 0;
        shared_sum_ops = 0;
        for (int i = 0; i < 2; i++) {
            if (ggml_backend_graph_compute(htp, g) != GGML_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            std::vector<float> values((size_t) D * tokens);
            ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
            if (ref.empty()) {
                ref = values;
                ok &= std::all_of(ref.begin(), ref.end(), [](float elem) { return std::isfinite(elem); });
                ok &= std::any_of(ref.begin(), ref.end(), [](float elem) { return elem != 0; });
            } else {
                ok &= std::memcmp(values.data(), ref.data(), ggml_nbytes(out)) == 0;
            }
        }
        const unsigned expected = expose || skip || tokens < 512 ? 0u : 2u;
        ok &= half_down_ops == expected && sum_ops == 2 && shared_sum_ops == (tail >= 1 ? 2u : 0u);
        std::printf(
            "sum type=%s tokens=%d tail=%d alias=%d skip=%d public=%d packed=%u expected=%u wsum=%u shared=%u %s\n",
            ggml_type_name(type), tokens, tail, alias, skip, expose, half_down_ops.load(), expected, sum_ops.load(),
            shared_sum_ops.load(), ok ? "PASS" : "FAIL");
        ggml_backend_buffer_free(b);
        ggml_free(ctx);
    }
    ggml_backend_buffer_free(wb);
    ggml_free(wc);
    return ok;
}

static bool run_tests(ggml_backend_t htp) {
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
    // Eight experts per token with different slot order on every row. Exercise
    // the shared A8 cache, partial quad and K group tails.
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 640, 128, 129, true, false, 3, 8);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 512, 257, true, false, 5, 8);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 512, 1024, true, false, 8, 8);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 640, 128, 161, true, false, 5, 8, true);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 512, 513, true, false, 12, 8, true);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 512, 512, true, false, 3, 4, true);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 512, 1024, true, false, 3, 4, true);
    ok &= check(htp, GGML_TYPE_IQ2_NL_G16, 2048, 512, 1024, true, false, 3, 2, true);
    ok &= check_long_batch(htp, true);
    ok &= check_long_batch(htp, false);
    for (auto layout : { routing::negative, routing::update }) {
        ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 1536, 128, 1024, true, false, 3, 2, true, GGML_PREC_DEFAULT, layout);
    }
    for (auto layout : { routing::down, routing::swiglu_down }) {
        ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 512, 2048, 193, true, false, 3, 8, false, GGML_PREC_DEFAULT, layout);
    }
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 576, 640, 129, false, false, 3, 1, true);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 4096, 1024, false, false, 10, 1, true);
    ok &= check(htp, GGML_TYPE_IQ4_NL, 2048, 1088, 769, false, true, 7, 1, true);
    // One large group in auto, two or more groups with the 2048 override.
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2560, 1024, 768, false, false, 4, 1, true);
    ok &= check(htp, GGML_TYPE_IQ5_NL_G16, 4096, 1024, 768, false, false, 4);
    // Mixed K groups, M chunks, and an output tail too short for a deep tile.
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2112, 256, 129, false, false, 3);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 4096, 512, 193, false, false, 3, 1, true);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 1024, 1025, false, false, 5);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 1024, 1025, false, false, 5, 1, true);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 512, 96, 128, false, false, 3);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 512, 128, 63, false, false, 3);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 512, 128, 64, false, false, 3);
    ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 512, 128, 64, true, false, 3);
    for (auto precision : { GGML_PREC_F32, GGML_PREC_BF16 }) {
        ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 512, 128, 128, false, false, 3, 1, false, precision);
    }
    return ok;
}

static bool sweep(ggml_backend_t htp) {
    bool ok = true;
    for (int k : { 1024, 1536, 2048, 2560, 3072, 4096, 6144, 8192 }) {
        ok &= check(htp, GGML_TYPE_IQ3_NL_G16, k, 2048, 1024, false, false, 12);
        ok &= check(htp, GGML_TYPE_IQ3_NL_G16, k, 2048, 1024, false, false, 12, 1, true);
    }
    for (int m : { 128, 192, 256, 512, 1024 }) {
        ok &= check(htp, GGML_TYPE_IQ3_NL_G16, 2048, 512, m, true, false, 12, 8, true);
    }
    return ok;
}

int main(int argc, char ** argv) {
    const bool run_sweep = argc == 2 && !std::strcmp(argv[1], "--sweep");
    const bool ddr       = argc == 2 && !std::strcmp(argv[1], "--check-ddr");
    const bool uncached  = argc == 2 && !std::strcmp(argv[1], "--check-uncached");
    const bool swiglu    = argc == 2 && !std::strcmp(argv[1], "--check-swiglu");
    const bool sums      = argc == 2 && !std::strcmp(argv[1], "--check-down");
    if (argc > 1 && !sums && !run_sweep && !ddr && !uncached && !swiglu) {
        std::fprintf(stderr, "Usage: %s [--sweep|--check-ddr|--check-uncached|--check-swiglu|--check-down]\n", argv[0]);
        return 2;
    }
    const char * profile = std::getenv("GGML_HEXAGON_PROFILE");
    check_profiles       = profile && !std::strcmp(profile, "1");
    if ((ddr || uncached || swiglu || sums) && !check_profiles) {
        std::fprintf(stderr, "Dispatch checks require GGML_HEXAGON_PROFILE=1 and integer expert dispatch.\n");
        return 2;
    }
    ggml_backend_load_all();
    auto htp = ggml_backend_init_by_name("HTP0", nullptr);
    if (!htp) {
        return 2;
    }
    if (check_profiles) {
        ggml_log_get(&original_log, &original_data);
        ggml_log_set(count_hits, original_data);
    }
    bool ok = true;
    if (sums) {
        ok &= check_half_sum(htp, GGML_TYPE_IQ2_NL_G16, 511, 0, false, false);
        ok &= check_half_sum(htp, GGML_TYPE_IQ2_NL_G16, 512, 0, false, false);
        ok &= check_half_sum(htp, GGML_TYPE_IQ3_NL_G16, 515, 0, true, false);
        ok &= check_half_sum(htp, GGML_TYPE_IQ3_NL_G16, 514, 1, false, true);
        ok &= check_half_sum(htp, GGML_TYPE_IQ2_NL_G16, 513, 1, true, false);
        ok &= check_half_sum(htp, GGML_TYPE_IQ3_NL_G16, 1024, 2, false, false);
    } else if (swiglu) {
        for (auto type : { GGML_TYPE_IQ2_NL_G16, GGML_TYPE_IQ3_NL_G16 }) {
            ok &= check(htp, type, 2048, 512, 2048, true, false, 2, 8, true, GGML_PREC_DEFAULT, routing::swiglu_pair);
            const int tokens = type == GGML_TYPE_IQ2_NL_G16 ? 3073 : 4096;
            ok &= check(htp, type, 2048, 512, tokens, true, false, 2, 8, true, GGML_PREC_DEFAULT, routing::swiglu_pair);
        }
    } else {
        ok = ddr || uncached ? check_long_batch(htp, ddr, true) : run_sweep ? sweep(htp) : run_tests(htp);
    }
    if (check_profiles) {
        ggml_log_set(original_log, original_data);
    }
    ggml_backend_free(htp);
    return ok ? 0 : 1;
}
