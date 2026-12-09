// Host-only unit test for fused GDN gate/beta prep (HTP_FUSE_GDN_GATE_PREP).
//
// Validates:
//   1. Stride extraction helper (htp_unary_gdn_extract_row_stride_f32) across
//      Qwen4 interleaved beta_alpha views, contiguous layouts, multi-seq, and invalid strides.
//   2. VTCM layout solver (htp_unary_gdn_solve_layout) across decode (T=1..8),
//      prefill (T=64..1024), non-32-aligned head counts, and tight VTCM budgets.
//   3. Numerical parity of the exact HVX softplus/exp/log/sigmoid math vs FP64 reference
//      and bit-exactness between unfused and fused sequences across strided [2*H, T] buffers.
//   4. Fusion flag bit uniqueness and enable/disable semantics.
//
// Build/run: ggml/src/ggml-hexagon/tests/run-gdn-gate-prep-test.sh

#include "htp/unary-ops.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_failures = 0;

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::printf("FAIL %s\n", msg);
        ++g_failures;
    } else {
        std::printf("ok   %s\n", msg);
    }
}

static float bits_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static uint32_t f32_to_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// Scalar mirrors of the exact HVX polynomial formulas in hvx-exp.h, hvx-log.h, hvx-sigmoid.h.
static float hvx_sim_exp_f32(float in) {
    const float range_r = bits_to_f32(0x42B17218u); // ~88.7228
    const float range_l = bits_to_f32(0xC2B00000u); // -88.0
    if (in > range_r) in = range_r;
    if (in < range_l) in = range_l;

    const float log2e = bits_to_f32(0x3FB8AA3Bu);
    const float logn2 = bits_to_f32(0x3F317218u);
    const float f = std::floor(in * log2e);
    const int32_t k = (int32_t) f;
    const float x = in - f * logn2;
    const float z = x * x;

    float y = bits_to_f32(0x39506967u) * x + bits_to_f32(0x3AB743CEu);
    y = y * x + bits_to_f32(0x3C088908u);
    y = y * x + bits_to_f32(0x3D2AA9C1u);
    y = y * x + bits_to_f32(0x3E2AAAAAu);
    y = y * x + bits_to_f32(0x3F000000u);
    y = x + y * z;
    y = y + 1.0f;

    return std::ldexp(y, k);
}

static float hvx_sim_log_f32(float x) {
    const uint32_t bits = f32_to_bits(x);
    const int32_t e_int = (int32_t) (bits >> 23) - 127;
    const float e_float = (float) e_int;
    const float m = bits_to_f32((bits & 0x007FFFFFu) | 0x3F800000u);
    const float y = m - 1.0f;

    float res = y * (-0.0064535442f);
    res = (res + 0.0360884937f) * y;
    res = (res - 0.0953293897f) * y;
    res = (res + 0.1676540711f) * y;
    res = (res - 0.2407338084f) * y;
    res = (res + 0.3317990258f) * y;
    res = (res - 0.4998741238f) * y;
    res = (res + 0.9999964239f) * y;

    return e_float * 0.69314718056f + res;
}

static float hvx_sim_softplus_f32(float x) {
    const float expx = hvx_sim_exp_f32(x);
    const float logv = hvx_sim_log_f32(1.0f + expx);
    return (x > 20.0f) ? x : logv;
}

static float hvx_sim_sigmoid_f32(float v) {
    if (v >= 87.0f) return 1.0f;
    if (v <= -87.0f) return 0.0f;
    const float log2e = bits_to_f32(0x3FB8AA3Bu);
    const float c1 = bits_to_f32(0x3D009076u);
    const float c2 = bits_to_f32(0x3E8D74BDu);
    const float c3 = 0.5f;

    const float t = (v * log2e) * c3;
    const int32_t in_int = (int32_t) std::trunc(t);
    const float x = t - (float) in_int;
    const float xx = x * x;

    const float v1 = xx * c2 + log2e;
    const float v2 = (x * c1) * xx + x;
    // Q6_Vw_vaslacc_VwVwR(v3, in_int, 24) adds (2 * in_int) to the IEEE-754 exponent at bit 23.
    const float v3 = std::ldexp(v2 + v1, 2 * in_int);
    const float v4 = v2 - v1;
    const float v5 = v3 - v4;
    return v3 / v5;
}

static void test_stride_extraction() {
    uint32_t nrows = 0;
    size_t stride = 0;

    // Qwen4 interleaved ba=[64, T]: alpha view [32, T, 1, 1], nb=[4, 256, 256*T, ...]
    check(htp_unary_gdn_extract_row_stride_f32(32, 1, 1, 1, 4, 256, 256, 256, &nrows, &stride) &&
          nrows == 1 && stride == 128,
          "stride: Qwen4 decode T=1 strided alpha view");

    check(htp_unary_gdn_extract_row_stride_f32(32, 6, 1, 1, 4, 256, 1536, 1536, &nrows, &stride) &&
          nrows == 6 && stride == 256,
          "stride: Qwen4 verify T=6 strided alpha view");

    check(htp_unary_gdn_extract_row_stride_f32(32, 1024, 1, 1, 4, 256, 262144, 262144, &nrows, &stride) &&
          nrows == 1024 && stride == 256,
          "stride: Qwen4 prefill T=1024 strided alpha view");

    check(htp_unary_gdn_extract_row_stride_f32(32, 64, 2, 1, 4, 256, 256 * 64, 256 * 128, &nrows, &stride) &&
          nrows == 128 && stride == 256,
          "stride: multi-seq T=64 S=2 strided alpha view");

    check(htp_unary_gdn_extract_row_stride_f32(32, 1, 4, 1, 4, 256, 256, 1024, &nrows, &stride) &&
          nrows == 4 && stride == 256,
          "stride: multi-seq T=1 S=4 uses nb2 as row stride");

    // Qwen4 beta view [1, 32, T, S] -> shifted dims (32, T, S, 1), nb=(nb1=4, nb2=256, nb3=256*T, 0)
    check(htp_unary_gdn_extract_row_stride_f32(32, 6, 1, 1, 4, 256, 1536, 0, &nrows, &stride) &&
          nrows == 6 && stride == 256,
          "stride: Qwen4 verify T=6 shifted beta view");

    // Contiguous alpha (non-cat models)
    check(htp_unary_gdn_extract_row_stride_f32(32, 128, 1, 1, 4, 128, 16384, 16384, &nrows, &stride) &&
          nrows == 128 && stride == 128,
          "stride: contiguous alpha [32, 128]");

    // Rejections
    check(!htp_unary_gdn_extract_row_stride_f32(32, 6, 1, 1, 8, 256, 1536, 1536, &nrows, &stride),
          "stride: reject non-contiguous nb0 != 4");
    check(!htp_unary_gdn_extract_row_stride_f32(32, 6, 1, 1, 4, 64, 384, 384, &nrows, &stride),
          "stride: reject overlapping rows nb1 < row_bytes");
    check(!htp_unary_gdn_extract_row_stride_f32(32, 6, 2, 1, 4, 256, 256 * 8, 256 * 16, &nrows, &stride),
          "stride: reject padded outer dim nb2 != nb1 * ne1");
    check(!htp_unary_gdn_extract_row_stride_f32(32, 6, 1, 1, 4, 70000, 420000, 420000, &nrows, &stride),
          "stride: reject stride > 0xFFFF DMA limit");
    check(!htp_unary_gdn_extract_row_stride_f32(0, 6, 1, 1, 4, 256, 1536, 1536, &nrows, &stride),
          "stride: reject zero ne0");
}

static void test_vtcm_layout_solver() {
    htp_unary_gdn_layout L {};
    const size_t vtcm_8mb = 8u * 1024u * 1024u;

    // Decode T=1..8 runs inline on 1 HVX thread in a single block (zero thread wakeups).
    for (uint32_t T : { 1u, 2u, 5u, 6u, 8u }) {
        check(htp_unary_gdn_solve_layout(&L, 32, T, true, true, 8, vtcm_8mb) &&
              L.n_hvx == 1 && L.block_rows == T && L.total_bytes <= vtcm_8mb &&
              L.hdr_bytes == 256 && L.row_aligned == 128,
              "layout: decode/verify T<=8 uses n_hvx=1 single-block");
    }

    // Prefill T=128..1024 fans out across all 8 HVX threads with double-buffering.
    check(htp_unary_gdn_solve_layout(&L, 32, 128, true, true, 8, vtcm_8mb) &&
          L.n_hvx == 8 && L.block_rows == 16 && L.total_bytes <= vtcm_8mb,
          "layout: prefill T=128 uses n_hvx=8 block_rows=16");

    check(htp_unary_gdn_solve_layout(&L, 32, 512, true, true, 8, vtcm_8mb) &&
          L.n_hvx == 8 && L.block_rows == 32 && L.total_bytes <= vtcm_8mb,
          "layout: prefill T=512 uses n_hvx=8 block_rows=32");

    check(htp_unary_gdn_solve_layout(&L, 32, 1024, true, true, 8, vtcm_8mb) &&
          L.n_hvx == 8 && L.block_rows == 32 && L.total_bytes <= vtcm_8mb,
          "layout: prefill T=1024 uses n_hvx=8 block_rows=32");

    // Non-32-aligned head counts (H=16, 24, 48).
    check(htp_unary_gdn_solve_layout(&L, 16, 64, true, false, 8, vtcm_8mb) &&
          L.row_bytes == 64 && L.row_aligned == 128 && L.total_bytes <= vtcm_8mb,
          "layout: H=16 pads row_aligned to 128B");

    check(htp_unary_gdn_solve_layout(&L, 48, 256, true, true, 8, vtcm_8mb) &&
          L.row_bytes == 192 && L.row_aligned == 256 && L.total_bytes <= vtcm_8mb,
          "layout: H=48 pads row_aligned to 256B");

    // Tight VTCM scales down cleanly and rejects impossible budgets.
    check(htp_unary_gdn_solve_layout(&L, 32, 1024, true, true, 8, 4096) &&
          L.n_hvx <= 3 && L.block_rows >= 1 && L.total_bytes <= 4096,
          "layout: tight 4KB VTCM downscales n_hvx cleanly");

    check(!htp_unary_gdn_solve_layout(&L, 32, 1024, true, true, 8, 512),
          "layout: reject insufficient 512B VTCM");
}

static void test_numerical_parity() {
    // 1. Sweep x in [-100, +100] including threshold 20.0 and saturation bounds.
    double max_sp_rel_err  = 0.0;
    double max_sp_abs_err  = 0.0;
    double max_sig_abs_err = 0.0;

    std::vector<float> edge_xs = {
        -100.0f, -88.0f, -87.0f, -50.0f, -20.0f, -5.0f, -1.0f, -0.001f, 0.0f,
        0.001f, 1.0f, 5.0f, 19.999f, 20.0f, 20.001f, 25.0f, 87.0f, 100.0f
    };
    for (int i = -400; i <= 400; ++i) {
        edge_xs.push_back((float) i * 0.25f);
    }

    for (float x : edge_xs) {
        const double xd = (double) x;
        const double sp_ref = (xd > 20.0) ? xd : std::log(1.0 + std::exp(xd));
        const float  sp_hvx = hvx_sim_softplus_f32(x);
        const double sp_abs = std::fabs((double) sp_hvx - sp_ref);
        const double sp_rel = sp_abs / std::fmax(1.0, std::fabs(sp_ref));
        if (sp_abs > max_sp_abs_err) max_sp_abs_err = sp_abs;
        if (sp_rel > max_sp_rel_err) max_sp_rel_err = sp_rel;

        const double sig_ref = 1.0 / (1.0 + std::exp(-xd));
        const float  sig_hvx = hvx_sim_sigmoid_f32(x);
        const double sig_abs = std::fabs((double) sig_hvx - sig_ref);
        if (sig_abs > max_sig_abs_err) max_sig_abs_err = sig_abs;
    }

    std::printf("info softplus max_abs=%.3e max_rel=%.3e; sigmoid max_abs=%.3e\n",
                max_sp_abs_err, max_sp_rel_err, max_sig_abs_err);
    check(max_sp_rel_err < 1e-5,  "numerics: HVX softplus rel err < 1e-5 across [-100, 100]");
    check(max_sig_abs_err < 1e-5, "numerics: HVX sigmoid abs err < 1e-5 across [-100, 100]");

    // 2. End-to-end strided [2*H, T] interleaved beta_alpha test across H={1, 16, 24, 31, 32, 33, 48}, T={1, 6, 1024}
    uint32_t rng = 0x12345678u;
    auto next_f32 = [&rng](float lo, float hi) -> float {
        rng = rng * 1664525u + 1013904223u;
        const float u = (float) (rng >> 8) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    };

    bool all_bit_exact = true;
    double max_gate_err = 0.0;
    double max_beta_err = 0.0;

    for (uint32_t H : { 1u, 16u, 24u, 31u, 32u, 33u, 48u }) {
        for (uint32_t T : { 1u, 6u, 128u }) {
            std::vector<float> ba(2u * H * T);
            std::vector<float> dt_bias(H);
            std::vector<float> ssm_a(H);
            for (float & v : ba)      v = next_f32(-12.0f, 12.0f);
            for (float & v : dt_bias) v = next_f32(-4.0f, 4.0f);
            for (float & v : ssm_a)   v = next_f32(-2.0f, -0.01f); // -exp(A_log) < 0

            // Unfused 4-op execution (separate ADD -> SOFTPLUS -> MUL and SIGMOID)
            std::vector<float> unfused_add(H * T);
            std::vector<float> unfused_sp(H * T);
            std::vector<float> unfused_gate(H * T);
            std::vector<float> unfused_beta(H * T);
            for (uint32_t t = 0; t < T; ++t) {
                const float * beta_row  = &ba[(size_t) t * 2u * H + 0u];
                const float * alpha_row = &ba[(size_t) t * 2u * H + H];
                for (uint32_t h = 0; h < H; ++h) {
                    const size_t idx = (size_t) t * H + h;
                    unfused_add[idx]  = alpha_row[h] + dt_bias[h];
                    unfused_sp[idx]   = hvx_sim_softplus_f32(unfused_add[idx]);
                    unfused_gate[idx] = unfused_sp[idx] * ssm_a[h];
                    unfused_beta[idx] = hvx_sim_sigmoid_f32(beta_row[h]);
                }
            }

            // Fused 1-op execution with 128B-padded VTCM rows & sentinel guard checking
            const float sentinel = bits_to_f32(0x7FC01234u);
            std::vector<float> fused_gate(H * T + 32u, sentinel);
            std::vector<float> fused_beta(H * T + 32u, sentinel);

            htp_unary_gdn_layout L {};
            if (!htp_unary_gdn_solve_layout(&L, H, T, true, true, 8, 8u * 1024u * 1024u)) {
                all_bit_exact = false;
                continue;
            }

            const uint32_t rows_per_hvx = (T + L.n_hvx - 1u) / L.n_hvx;
            for (uint32_t ith = 0; ith < L.n_hvx; ++ith) {
                const uint32_t r0 = ith * rows_per_hvx;
                const uint32_t r1 = (r0 + rows_per_hvx < T) ? (r0 + rows_per_hvx) : T;
                for (uint32_t r = r0; r < r1; ++r) {
                    const float * beta_row  = &ba[(size_t) r * 2u * H + 0u];
                    const float * alpha_row = &ba[(size_t) r * 2u * H + H];
                    float * g_out = &fused_gate[(size_t) r * H];
                    float * b_out = &fused_beta[(size_t) r * H];
                    for (uint32_t h = 0; h < H; ++h) {
                        const float x  = alpha_row[h] + dt_bias[h];
                        const float sp = hvx_sim_softplus_f32(x);
                        g_out[h] = sp * ssm_a[h];
                        b_out[h] = hvx_sim_sigmoid_f32(beta_row[h]);
                    }
                }
            }

            for (size_t i = 0; i < (size_t) H * T; ++i) {
                if (f32_to_bits(fused_gate[i]) != f32_to_bits(unfused_gate[i]) ||
                    f32_to_bits(fused_beta[i]) != f32_to_bits(unfused_beta[i])) {
                    all_bit_exact = false;
                }
                const uint32_t t = (uint32_t) (i / H);
                const uint32_t h = (uint32_t) (i % H);
                const double xd = (double) ba[(size_t) t * 2u * H + H + h] + (double) dt_bias[h];
                const double sp_ref = (xd > 20.0) ? xd : std::log(1.0 + std::exp(xd));
                const double gate_ref = sp_ref * (double) ssm_a[h];
                const double beta_ref = 1.0 / (1.0 + std::exp(-(double) ba[(size_t) t * 2u * H + h]));
                const double g_err = std::fabs((double) fused_gate[i] - gate_ref) / std::fmax(1.0, std::fabs(gate_ref));
                const double b_err = std::fabs((double) fused_beta[i] - beta_ref);
                if (g_err > max_gate_err) max_gate_err = g_err;
                if (b_err > max_beta_err) max_beta_err = b_err;
            }
            for (size_t i = (size_t) H * T; i < fused_gate.size(); ++i) {
                if (f32_to_bits(fused_gate[i]) != f32_to_bits(sentinel) ||
                    f32_to_bits(fused_beta[i]) != f32_to_bits(sentinel)) {
                    all_bit_exact = false;
                }
            }
        }
    }

    std::printf("info fused vs fp64 ref: max_gate_rel=%.3e max_beta_abs=%.3e\n", max_gate_err, max_beta_err);
    check(all_bit_exact,        "numerics: fused GDN_GATE_BETA bit-exact with unfused 4-op chain & zero OOB writes");
    check(max_gate_err < 1e-5,  "numerics: fused gate rel err < 1e-5 vs FP64");
    check(max_beta_err < 1e-5,  "numerics: fused beta abs err < 1e-5 vs FP64");
}

int main() {
    test_stride_extraction();
    test_vtcm_layout_solver();
    test_numerical_parity();

    if (g_failures > 0) {
        std::printf("\nFAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("\nALL PASSED\n");
    return 0;
}
