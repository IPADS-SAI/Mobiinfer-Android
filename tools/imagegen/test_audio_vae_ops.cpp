// Host unit tests for Audio VAE 1D-conv graph matchers, fused Snake+UpConv1D,
// small-K F16xF16 CPU dot parity, and ComputeWorkspace sticky-scheduler scoping.

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "ggml-hexagon-dwconv1d-match.h"
#include "core/compute_workspace.h"
#include "model/vae/audio_upconv_fused.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace {

struct Rng {
    uint32_t state = 0x2468ace1u;
    float next(float lo, float hi) {
        state = state * 1664525u + 1013904223u;
        const float u = static_cast<float>((state >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
        return lo + u * (hi - lo);
    }
};

static uint32_t f32_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

static ggml_tensor* make_slice_dim0(ggml_context* ctx, ggml_tensor* x, int64_t start, int64_t len, bool make_cont) {
    ggml_tensor* v = ggml_view_2d(ctx, x, len, x->ne[1], x->nb[1], static_cast<size_t>(start) * x->nb[0]);
    return make_cont ? ggml_cont(ctx, v) : v;
}

static ggml_tensor* build_replicate_pad_1d(ggml_context* ctx, ggml_tensor* x, int64_t left, int64_t right, bool cont_slice) {
    ggml_tensor* cur = x;
    if (left > 0) {
        ggml_tensor* first = make_slice_dim0(ctx, cur, 0, 1, cont_slice);
        ggml_tensor* rep_l = ggml_repeat(ctx, first, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, left, cur->ne[1]));
        cur                = ggml_concat(ctx, rep_l, cur, 0);
    }
    if (right > 0) {
        ggml_tensor* last  = make_slice_dim0(ctx, cur, cur->ne[0] - 1, 1, cont_slice);
        ggml_tensor* rep_r = ggml_repeat(ctx, last, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, right, cur->ne[1]));
        cur                = ggml_concat(ctx, cur, rep_r, 0);
    }
    return cur;
}

// 1. Test ggml-hexagon-dwconv1d-match.h positive & negative cases against real ggml_cgraph.
static void test_dwconv1d_matchers() {
    auto run_case = [](int64_t T, int64_t C, int64_t K, int stride, int64_t left, int64_t right,
                       bool cont_slice, bool mark_pad_output, bool extra_pad_consumer,
                       bool mark_filter_output, bool extra_filter_consumer,
                       bool expect_pad_ok, bool expect_flt_ok) {
        ggml_init_params ip{ 4 * 1024 * 1024, nullptr, true };
        ggml_context* ctx = ggml_init(ip);
        CHECK(ctx != nullptr);

        ggml_tensor* x_orig = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, C);
        ggml_tensor* w_leaf = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
        ggml_tensor* x_pad  = build_replicate_pad_1d(ctx, x_orig, left, right, cont_slice);
        if (mark_pad_output) {
            ggml_set_output(x_pad);
        }
        ggml_tensor* xv    = ggml_reshape_4d(ctx, x_pad, x_pad->ne[0], 1, C, 1);
        ggml_tensor* w4    = ggml_reshape_4d(ctx, w_leaf, K, 1, 1, 1);
        ggml_tensor* f_rep = ggml_repeat(ctx, w4, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, K, 1, C, 1));
        if (mark_filter_output) {
            ggml_set_output(f_rep);
        }
        ggml_tensor* im = ggml_im2col(ctx, f_rep, xv, stride, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
        ggml_tensor* mm = ggml_mul_mat(ctx, im, f_rep);

        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        if (extra_pad_consumer) {
            ggml_tensor* side = ggml_scale(ctx, x_pad, 2.0f);
            ggml_build_forward_expand(gf, side);
        }
        if (extra_filter_consumer) {
            ggml_tensor* side = ggml_scale(ctx, f_rep, 3.0f);
            ggml_build_forward_expand(gf, side);
        }

        int mm_idx = htp_dwconv1d_find_node(gf, mm);
        CHECK(mm_idx > 0);
        const uint32_t ow = static_cast<uint32_t>(im->ne[1]);

        htp_dwconv1d_pad_match padm;
        const bool pad_ok = ggml_hexagon_match_dwconv1d_replicate_pad(
            gf, mm_idx, im, xv, static_cast<uint32_t>(C), static_cast<uint32_t>(K),
            static_cast<uint32_t>(stride), ow, 0, padm);
        CHECK(pad_ok == expect_pad_ok);
        if (expect_pad_ok) {
            CHECK(padm.present);
            CHECK(padm.x_src == x_orig);
            CHECK(padm.iw == static_cast<uint32_t>(T));
            CHECK(padm.pad_left == static_cast<uint32_t>(left));
            CHECK(padm.pad_right == static_cast<uint32_t>(right));
            CHECK(!padm.skip_idx.empty());
        }

        htp_dwconv1d_filter_match fltm;
        const bool flt_ok = ggml_hexagon_match_dwconv1d_filter_tile(
            gf, mm_idx, im, f_rep, static_cast<uint32_t>(K), static_cast<uint32_t>(C), fltm);
        CHECK(flt_ok == expect_flt_ok);
        if (expect_flt_ok) {
            CHECK(fltm.present);
            CHECK(fltm.f_src == w_leaf);
            CHECK(fltm.rep_idx >= 0 && fltm.rep_idx < mm_idx);
        }

        // Negative: pad0 != 0 must fail closed
        htp_dwconv1d_pad_match padm_bad;
        CHECK(!ggml_hexagon_match_dwconv1d_replicate_pad(
            gf, mm_idx, im, xv, static_cast<uint32_t>(C), static_cast<uint32_t>(K),
            static_cast<uint32_t>(stride), ow, 1, padm_bad));

        ggml_free(ctx);
    };

    // Positive: left+right with CONT, left+right without CONT, left-only, right-only
    run_case(32, 8, 12, 2, 5, 6, true,  false, false, false, false, true,  true);
    run_case(32, 8, 12, 2, 5, 6, false, false, false, false, false, true,  true);
    run_case(33, 4, 12, 1, 5, 0, true,  false, false, false, false, true,  true);
    run_case(33, 4, 12, 1, 0, 6, true,  false, false, false, false, true,  true);

    // Negative: OUTPUT flags & multi-consumer cases must fail closed
    run_case(32, 8, 12, 2, 5, 6, true, true,  false, false, false, false, true);
    run_case(32, 8, 12, 2, 5, 6, true, false, true,  false, false, false, true);
    run_case(32, 8, 12, 2, 5, 6, true, false, false, true,  false, true,  false);
    run_case(32, 8, 12, 2, 5, 6, true, false, false, false, true,  true,  false);
}

// 2. Test audio_upconv_fused bit-exact parity, reentrancy (multiple nodes in one graph),
//    and isolated temp-context probes.
static std::vector<float> ref_upconv_snake(
    const std::vector<float>& x, int64_t T, int64_t C,
    const std::vector<float>& filter, int K,
    const std::vector<float>& alpha, const std::vector<float>& beta,
    float eps, bool div_recip) {
    const int p         = K / 2 - 1;
    const int pad_left  = 3 * p;
    const int pad_right = 3 * p;
    const int64_t tp    = T + 2 * p;
    const int64_t out_t = (tp - 1) * 2 + K;
    const int64_t tout  = out_t - pad_left - pad_right;
    CHECK(tout == 2 * T);

    // Reversed FP16-rounded filter
    std::vector<float> wf(K);
    for (int k = 0; k < K; ++k) {
        wf[k] = audio_upconv_fused::round_f16(filter[K - 1 - k]);
    }
    std::vector<float> out(static_cast<size_t>(tout * C));
    std::vector<float> xp(static_cast<size_t>(tp));
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t i = 0; i < tp; ++i) {
            int64_t src_i = i - p;
            if (src_i < 0) src_i = 0;
            if (src_i >= T) src_i = T - 1;
            xp[static_cast<size_t>(i)] = audio_upconv_fused::round_f16(x[static_cast<size_t>(c * T + src_i)]);
        }
        const float ac    = alpha[static_cast<size_t>(c)];
        const float bc    = beta[static_cast<size_t>(c)];
        const float denom = bc + eps;
        const float recip = 1.0f / denom;
        for (int64_t j = 0; j < tout; ++j) {
            const int64_t o = pad_left + j;
            double acc      = 0.0;
            for (int k = 0; k < K; ++k) {
                const int64_t zpos = o - (K - 1) + k;
                if (zpos >= 0 && (zpos & 1) == 0) {
                    const int64_t pi = zpos >> 1;
                    if (pi >= 0 && pi < tp) {
                        acc += static_cast<double>(xp[static_cast<size_t>(pi)] * wf[static_cast<size_t>(k)]);
                    }
                }
            }
            const float xv = static_cast<float>(acc) * 2.0f;
            const float sv = std::sin(xv * ac);
            const float s2 = sv * sv;
            const float q  = div_recip ? (s2 * recip) : (s2 / denom);
            out[static_cast<size_t>(c * tout + j)] = xv + q;
        }
    }
    return out;
}

static void test_audio_upconv_fused() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);
    ggml_backend_cpu_set_n_threads(cpu, 2);

    Rng rng;
    struct Case { int64_t T, C; int K; bool div_recip; };
    const Case cases[] = {
        { 1,    1, 4,  false },
        { 7,    3, 6,  true  },
        { 31,   4, 12, false },
        { 64,   5, 12, true  },
        { 1025, 2, 12, false },
    };

    for (const auto& tc : cases) {
        const int p        = tc.K / 2 - 1;
        const int pad_side = 3 * p;

        ggml_init_params ip{ 16 * 1024 * 1024, nullptr, false };
        ggml_context* ctx = ggml_init(ip);
        CHECK(ctx != nullptr);

        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tc.T, tc.C);
        ggml_tensor* f = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.K);
        ggml_tensor* a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.C);
        ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.C);

        std::vector<float> xv(static_cast<size_t>(tc.T * tc.C));
        std::vector<float> fv(static_cast<size_t>(tc.K));
        std::vector<float> av(static_cast<size_t>(tc.C));
        std::vector<float> bv(static_cast<size_t>(tc.C));
        for (float& v : xv) v = rng.next(-2.5f, 2.5f);
        for (float& v : fv) v = rng.next(-0.5f, 0.5f);
        for (float& v : av) v = std::exp(rng.next(-0.5f, 0.5f));
        for (float& v : bv) v = std::exp(rng.next(-0.5f, 0.5f));
        std::memcpy(x->data, xv.data(), xv.size() * sizeof(float));
        std::memcpy(f->data, fv.data(), fv.size() * sizeof(float));
        std::memcpy(a->data, av.data(), av.size() * sizeof(float));
        std::memcpy(b->data, bv.data(), bv.size() * sizeof(float));

        audio_upconv_fused::Params prm;
        CHECK(audio_upconv_fused::match(x, f, tc.K, 2, p, pad_side, pad_side, &prm));
        prm.div_recip = tc.div_recip ? 1 : 0;
        prm.eps       = 1e-9f;

        // Probe must fail closed on null backend and not allocate into caller ctx.
        const size_t used_before = ggml_used_mem(ctx);
        CHECK(audio_upconv_fused::htp_supports_baseline_mul_mat(nullptr, prm, tc.T, tc.C) == true);
        CHECK(audio_upconv_fused::htp_supports_baseline_div(nullptr, 2 * tc.T, tc.C) == -1);
        const bool mm_cpu = audio_upconv_fused::htp_supports_baseline_mul_mat(cpu, prm, tc.T, tc.C);
        (void) mm_cpu;
        CHECK(ggml_used_mem(ctx) == used_before);

        ggml_tensor* y = audio_upconv_fused::build(ctx, x, f, a, b, prm);
        CHECK(y != nullptr);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

        const auto ref = ref_upconv_snake(xv, tc.T, tc.C, fv, tc.K, av, bv, prm.eps, tc.div_recip);
        const float* got = static_cast<const float*>(y->data);
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(f32_bits(got[i]) == f32_bits(ref[i]));
        }
        ggml_free(ctx);
    }

    // Reentrancy: emit TWO fused nodes with different K / div_recip into ONE graph.
    {
        ggml_init_params ip{ 8 * 1024 * 1024, nullptr, false };
        ggml_context* ctx = ggml_init(ip);
        CHECK(ctx != nullptr);
        ggml_tensor* x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 17, 3);
        ggml_tensor* f1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        ggml_tensor* f2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 12);
        ggml_tensor* a1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
        ggml_tensor* b1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
        std::vector<float> xv(17 * 3), f1v(4), f2v(12), av(3), bv(3);
        for (float& v : xv) v = rng.next(-1.5f, 1.5f);
        for (float& v : f1v) v = rng.next(-0.4f, 0.4f);
        for (float& v : f2v) v = rng.next(-0.4f, 0.4f);
        for (float& v : av) v = std::exp(rng.next(-0.3f, 0.3f));
        for (float& v : bv) v = std::exp(rng.next(-0.3f, 0.3f));
        std::memcpy(x1->data, xv.data(), xv.size() * sizeof(float));
        std::memcpy(f1->data, f1v.data(), f1v.size() * sizeof(float));
        std::memcpy(f2->data, f2v.data(), f2v.size() * sizeof(float));
        std::memcpy(a1->data, av.data(), av.size() * sizeof(float));
        std::memcpy(b1->data, bv.data(), bv.size() * sizeof(float));

        audio_upconv_fused::Params p1, p2;
        CHECK(audio_upconv_fused::match(x1, f1, 4, 2, 1, 3, 3, &p1));
        p1.div_recip = 0; p1.eps = 1e-9f;
        ggml_tensor* y1 = audio_upconv_fused::build(ctx, x1, f1, a1, b1, p1);
        CHECK(audio_upconv_fused::match(y1, f2, 12, 2, 5, 15, 15, &p2));
        p2.div_recip = 1; p2.eps = 1e-7f;
        ggml_tensor* y2 = audio_upconv_fused::build(ctx, y1, f2, a1, b1, p2);

        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y2);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

        const auto r1 = ref_upconv_snake(xv, 17, 3, f1v, 4, av, bv, p1.eps, false);
        const auto r2 = ref_upconv_snake(r1, 34, 3, f2v, 12, av, bv, p2.eps, true);
        const float* g2 = static_cast<const float*>(y2->data);
        for (size_t i = 0; i < r2.size(); ++i) {
            CHECK(f32_bits(g2[i]) == f32_bits(r2[i]));
        }
        ggml_free(ctx);
    }

    ggml_backend_free(cpu);
}

// 3. Test ggml-cpu F16 x F32 small-K matmul (ne00 = 1..15, odd & even row tails).
static void test_smallk_f16_cpu_dot() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);
    ggml_backend_cpu_set_n_threads(cpu, 2);

    Rng rng;
    const int64_t row_counts[] = { 1, 2, 3, 4, 5, 7, 13, 17 };
    for (int64_t k = 1; k <= 15; ++k) {
        for (int64_t m : row_counts) {
            for (int64_t n : { int64_t(1), int64_t(3) }) {
                ggml_init_params ip{ 2 * 1024 * 1024, nullptr, false };
                ggml_context* ctx = ggml_init(ip);
                CHECK(ctx != nullptr);
                ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, m);
                ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
                auto* ad = static_cast<ggml_fp16_t*>(a->data);
                auto* bd = static_cast<float*>(b->data);
                for (int64_t i = 0; i < k * m; ++i) ad[i] = ggml_fp32_to_fp16(rng.next(-2.0f, 2.0f));
                for (int64_t i = 0; i < k * n; ++i) bd[i] = rng.next(-2.0f, 2.0f);

                ggml_tensor* c = ggml_mul_mat(ctx, a, b);
                ggml_cgraph* gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, c);
                CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

                const auto* cd = static_cast<const float*>(c->data);
                for (int64_t col = 0; col < n; ++col) {
                    for (int64_t row = 0; row < m; ++row) {
                        double acc = 0.0;
                        for (int64_t j = 0; j < k; ++j) {
                            const float av = ggml_fp16_to_fp32(ad[row * k + j]);
                            const float bv = ggml_fp16_to_fp32(ggml_fp32_to_fp16(bd[col * k + j]));
                            acc += static_cast<double>(av * bv);
                        }
                        const float ref = static_cast<float>(acc);
                        CHECK(f32_bits(cd[col * m + row]) == f32_bits(ref));
                    }
                }
                ggml_free(ctx);
            }
        }
    }
    ggml_backend_free(cpu);
}

// 4. Test ComputeWorkspace sticky_scheduler opt-in scoping & release() reset.
static void test_compute_workspace_sticky_scoping() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    sd::ComputeWorkspace ws(cpu);
    // Default workspace (e.g., DiT / Krea 2 / MOSS) keeps sticky scheduler OFF.
    ggml_init_params ip{ 1024 * 1024, nullptr, true };
    ggml_context* ctx = ggml_init(ip);
    CHECK(ctx != nullptr);
    ggml_tensor* a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_tensor* y = ggml_scale(ctx, a, 2.0f);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    const auto external_backend = [](const ggml_tensor*) -> ggml_backend_t { return nullptr; };
    const auto assign_nodes = [](ggml_backend_sched_t, ggml_cgraph*) {};
    auto m_default = ws.measure(gf, 1, external_backend, assign_nodes);
    CHECK(!m_default.scheduler);
    CHECK(ws.measurement_matches(gf, m_default));
    CHECK(ws.release());

    // Opt-in sticky scheduler still resets cleanly on release().
    ws.set_sticky_scheduler(true);
    auto m_optin = ws.measure(gf, 1, external_backend, assign_nodes);
    CHECK(!m_optin.scheduler);
    CHECK(ws.release());

    ggml_free(ctx);
    ggml_backend_free(cpu);
}

}  // namespace

int main() {
    test_dwconv1d_matchers();
    test_audio_upconv_fused();
    test_smallk_f16_cpu_dot();
    test_compute_workspace_sticky_scoping();
    std::printf("test-audio-vae-ops: ALL PASS\n");
    return 0;
}
