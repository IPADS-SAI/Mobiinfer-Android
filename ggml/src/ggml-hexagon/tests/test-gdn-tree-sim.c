// Hexagon v81 simulator (hexagon-sim -mv81) numerical parity test for
// op_gated_delta_net() tree-verify mode (HTP_GDN_FLAG_TREE_VERIFY) in
// ggml/src/ggml-hexagon/htp/gated-delta-net-ops.c vs exact scalar FP32 reference.
//
// Verifies:
//   - sizeof(struct htp_gdn_kernel_params) <= 128 (zero FastRPC ABI breakage)
//   - Path 1 (dma_snap_max > 0, S_v = 128): FP32 snaps, FP16 fused snaps, and fused L2-norm QK
//   - Path 2 (dma_snap_max == 0 fallback, S_v = 32): FP32 snaps and FP16 snaps
//   - Non-tree linear regression (flags without HTP_GDN_FLAG_TREE_VERIFY)

#include <hexagon_standalone.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-vtcm.h"
#include "gated-delta-net-ops.h"
#include "sim-stubs.h"

_Static_assert(sizeof(struct htp_gdn_kernel_params) <= 128,
               "htp_gdn_kernel_params must stay <= 128B for zero FastRPC ABI breakage");

#include "gated-delta-net-ops.c"

void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    struct dma_queue_s dq = { 0 };
    struct htp_thread_trace tr = { 0 };
    htp_thread_t th = { .dma_q = &dq, .trace = &tr };
    for (unsigned int ith = 0; ith < n_workers; ++ith) {
        fn(&th, n_workers, ith, data);
    }
}

static uint32_t g_rng = 0x20261214u;

static float rand_f32(float lo, float hi) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    const float u = (float) (x & 0x00ffffffu) / (float) 0x01000000u;
    return lo + (hi - lo) * u;
}

static void l2_norm_vec(float * out, const float * in, uint32_t n, float eps) {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        s += in[i] * in[i];
    }
    const float inv = 1.0f / sqrtf(s + eps);
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = in[i] * inv;
    }
}

static void gdn_ref_step(
        float * s_work,
        float * attn_out,
        const float * q_in,
        const float * k_in,
        const float * v_t,
        float g_val,
        float beta_val,
        float scale,
        uint32_t S_v,
        bool l2_norm_qk,
        float l2_eps) {
    float q_buf[128];
    float k_buf[128];
    const float * q_t = q_in;
    const float * k_t = k_in;
    if (l2_norm_qk) {
        l2_norm_vec(q_buf, q_in, S_v, l2_eps);
        l2_norm_vec(k_buf, k_in, S_v, l2_eps);
        q_t = q_buf;
        k_t = k_buf;
    }

    const float decay = expf(g_val);
    for (uint32_t i = 0; i < S_v * S_v; ++i) {
        s_work[i] *= decay;
    }
    float delta[128];
    for (uint32_t j = 0; j < S_v; ++j) {
        float sum = 0.0f;
        const float * row = s_work + (size_t) j * S_v;
        for (uint32_t i = 0; i < S_v; ++i) {
            sum += row[i] * k_t[i];
        }
        delta[j] = (v_t[j] - sum) * beta_val;
    }
    for (uint32_t j = 0; j < S_v; ++j) {
        float * row = s_work + (size_t) j * S_v;
        for (uint32_t i = 0; i < S_v; ++i) {
            row[i] += k_t[i] * delta[j];
        }
    }
    for (uint32_t j = 0; j < S_v; ++j) {
        float sum = 0.0f;
        const float * row = s_work + (size_t) j * S_v;
        for (uint32_t i = 0; i < S_v; ++i) {
            sum += row[i] * q_t[i];
        }
        attn_out[j] = sum * scale;
    }
}

static int run_case(
        const char * name,
        uint32_t S_v,
        uint32_t H,
        uint32_t n_tokens,
        bool tree_verify,
        const int8_t * tree_parent,
        bool fp16_snap_out,
        bool l2_norm_qk,
        size_t vtcm_limit,
        float max_rel_tol) {
    const uint32_t K = n_tokens;
    const uint32_t D = S_v * S_v * H;
    const float scale = 1.0f / sqrtf((float) S_v);
    const float l2_eps = 1e-6f;

    float * q_buf    = (float *) aligned_alloc(128, (size_t) S_v * H * n_tokens * sizeof(float));
    float * k_buf    = (float *) aligned_alloc(128, (size_t) S_v * H * n_tokens * sizeof(float));
    float * v_buf    = (float *) aligned_alloc(128, (size_t) S_v * H * n_tokens * sizeof(float));
    float * g_buf    = (float *) aligned_alloc(128, (size_t) H * n_tokens * sizeof(float));
    float * b_buf    = (float *) aligned_alloc(128, (size_t) H * n_tokens * sizeof(float));
    float * s0_buf   = (float *) aligned_alloc(128, (size_t) D * sizeof(float));

    const size_t dst_elems = (size_t) S_v * H * n_tokens + (size_t) D * K;
    float * dst_buf       = (float *) aligned_alloc(128, dst_elems * sizeof(float));
    float * dst_cache_buf = (float *) aligned_alloc(128, (size_t) D * sizeof(float));
    __fp16 * dst_snap_f16 = (fp16_snap_out && K > 1)
        ? (__fp16 *) aligned_alloc(128, (size_t) D * (K - 1) * sizeof(__fp16))
        : NULL;

    uint8_t * vtcm_mem = (uint8_t *) aligned_alloc(4096, vtcm_limit);

    float * ref_attn  = (float *) calloc((size_t) S_v * H * n_tokens, sizeof(float));
    float * ref_snaps = (float *) calloc((size_t) D * K, sizeof(float));
    float * ref_work  = (float *) calloc((size_t) S_v * S_v, sizeof(float));

    if (!q_buf || !k_buf || !v_buf || !g_buf || !b_buf || !s0_buf || !dst_buf ||
        !dst_cache_buf || !vtcm_mem || !ref_attn || !ref_snaps || !ref_work) {
        printf("FAIL [%s]: allocation failed\n", name);
        return 1;
    }

    for (size_t i = 0; i < (size_t) S_v * H * n_tokens; ++i) {
        q_buf[i] = rand_f32(-0.5f, 0.5f);
        k_buf[i] = rand_f32(-0.5f, 0.5f);
        v_buf[i] = rand_f32(-0.5f, 0.5f);
    }
    for (size_t i = 0; i < (size_t) H * n_tokens; ++i) {
        g_buf[i] = rand_f32(-0.6f, -0.05f);
        b_buf[i] = rand_f32(0.05f, 0.45f);
    }
    for (size_t i = 0; i < (size_t) D; ++i) {
        s0_buf[i] = rand_f32(-0.25f, 0.25f);
    }
    memset(dst_buf, 0, dst_elems * sizeof(float));
    memset(dst_cache_buf, 0, (size_t) D * sizeof(float));
    if (dst_snap_f16) {
        memset(dst_snap_f16, 0, (size_t) D * (K - 1) * sizeof(__fp16));
    }

    // Exact FP32 reference computation
    for (uint32_t h = 0; h < H; ++h) {
        memcpy(ref_work, s0_buf + (size_t) h * S_v * S_v, (size_t) S_v * S_v * sizeof(float));
        for (uint32_t t = 0; t < n_tokens; ++t) {
            if (tree_verify && t > 0) {
                const int8_t p = tree_parent[t];
                if (p != (int8_t) (t - 1)) {
                    memcpy(ref_work,
                           ref_snaps + ((size_t) p * D + (size_t) h * S_v * S_v),
                           (size_t) S_v * S_v * sizeof(float));
                }
            }
            const float * q_t = q_buf + ((size_t) t * H + h) * S_v;
            const float * k_t = k_buf + ((size_t) t * H + h) * S_v;
            const float * v_t = v_buf + ((size_t) t * H + h) * S_v;
            const float g_val = g_buf[(size_t) t * H + h];
            const float b_val = b_buf[(size_t) t * H + h];
            float * a_out = ref_attn + ((size_t) t * H + h) * S_v;

            gdn_ref_step(ref_work, a_out, q_t, k_t, v_t, g_val, b_val, scale, S_v, l2_norm_qk, l2_eps);

            const uint32_t target_slot = tree_verify ? t : (n_tokens - 1u - t);
            memcpy(ref_snaps + ((size_t) target_slot * D + (size_t) h * S_v * S_v),
                   ref_work, (size_t) S_v * S_v * sizeof(float));
        }
    }

    // Build HTP tensors and kparams
    struct htp_tensor t_q = {
        .data = (uint64_t) (uintptr_t) q_buf, .type = HTP_TYPE_F32,
        .ne = { S_v, H, n_tokens, 1 },
        .nb = { sizeof(float), S_v * sizeof(float), S_v * H * sizeof(float), S_v * H * n_tokens * sizeof(float) }
    };
    struct htp_tensor t_k = t_q;
    t_k.data = (uint64_t) (uintptr_t) k_buf;
    struct htp_tensor t_v = t_q;
    t_v.data = (uint64_t) (uintptr_t) v_buf;

    struct htp_tensor t_g = {
        .data = (uint64_t) (uintptr_t) g_buf, .type = HTP_TYPE_F32,
        .ne = { 1, H, n_tokens, 1 },
        .nb = { sizeof(float), sizeof(float), H * sizeof(float), H * n_tokens * sizeof(float) }
    };
    struct htp_tensor t_b = t_g;
    t_b.data = (uint64_t) (uintptr_t) b_buf;

    struct htp_tensor t_s = {
        .data = (uint64_t) (uintptr_t) s0_buf, .type = HTP_TYPE_F32,
        .ne = { S_v, S_v, H, 1 },
        .nb = { sizeof(float), S_v * sizeof(float), S_v * S_v * sizeof(float), D * sizeof(float) }
    };
    struct htp_tensor t_dst = {
        .data = (uint64_t) (uintptr_t) dst_buf, .type = HTP_TYPE_F32,
        .ne = { S_v * H, n_tokens + S_v * K, 1, 1 },
        .nb = { sizeof(float), S_v * H * sizeof(float), (uint32_t) (dst_elems * sizeof(float)), (uint32_t) (dst_elems * sizeof(float)) }
    };
    struct htp_tensor t_dst_cache = {
        .data = (uint64_t) (uintptr_t) dst_cache_buf, .type = HTP_TYPE_F32,
        .ne = { D, 1, 1, 1 },
        .nb = { sizeof(float), D * sizeof(float), D * sizeof(float), D * sizeof(float) }
    };
    struct htp_tensor t_dst_snap = {
        .data = (uint64_t) (uintptr_t) dst_snap_f16, .type = HTP_TYPE_F16,
        .ne = { S_v, S_v * H, K > 1 ? K - 1 : 1, 1 },
        .nb = { sizeof(__fp16), S_v * sizeof(__fp16), D * sizeof(__fp16), D * (K > 1 ? K - 1 : 1) * sizeof(__fp16) }
    };

    const uint32_t n_hvx = H < 4 ? H : 4;
    struct htp_gdn_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type         = HTP_GDN_KERNEL_HVX_RECURRENT;
    kp.n_hvx               = n_hvx;
    kp.S_v                 = S_v;
    kp.H                   = H;
    kp.n_tokens            = n_tokens;
    kp.n_seqs              = 1;
    kp.K                   = K;
    kp.total_rows          = H;
    kp.kda                 = 0;
    kp.state_seq_stride    = D;
    kp.state_size_per_snap = D;
    kp.scale               = scale;
    kp.l2_norm_qk          = l2_norm_qk ? 1u : 0u;
    kp.l2_eps              = l2_eps;
    kp.flags               = (tree_verify ? HTP_GDN_FLAG_TREE_VERIFY : 0u) |
                             (fp16_snap_out ? HTP_GDN_FLAG_FP16_SNAP_OUT : 0u);
    kp.div_H   = init_fastdiv_values(H);
    kp.div_q1  = init_fastdiv_values(H);
    kp.div_k1  = init_fastdiv_values(H);
    kp.div_rq3 = init_fastdiv_values(1);
    kp.div_rk3 = init_fastdiv_values(1);
    if (tree_verify) {
        memcpy(kp.tree_parent, tree_parent, 8);
    }

    struct htp_context hctx;
    memset(&hctx, 0, sizeof(hctx));
    hctx.vtcm_base  = vtcm_mem;
    hctx.vtcm_size  = vtcm_limit;
    hctx.n_hvx      = n_hvx;
    hctx.n_hvx_div  = init_fastdiv_values(n_hvx);
    hctx.mdev.count = 1;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &hctx;
    octx.src[0] = &t_q;
    octx.src[1] = &t_k;
    octx.src[2] = &t_v;
    octx.src[3] = &t_g;
    octx.src[4] = &t_b;
    octx.src[5] = &t_s;
    octx.dst    = &t_dst;
    if (fp16_snap_out) {
        octx.dsts[1] = &t_dst_cache;
        octx.dsts[2] = &t_dst_snap;
    }
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    const int rc = op_gated_delta_net(&octx);
    if (rc != HTP_STATUS_OK) {
        printf("FAIL [%s]: op_gated_delta_net returned %d\n", name, rc);
        return 1;
    }

    // Compare attention outputs (L2 relative error + max abs)
    float  max_abs_attn = 0.0f;
    double err2_attn    = 0.0;
    double ref2_attn    = 0.0;
    for (size_t i = 0; i < (size_t) S_v * H * n_tokens; ++i) {
        const float got = dst_buf[i];
        const float exp = ref_attn[i];
        const float abs_err = fabsf(got - exp);
        if (abs_err > max_abs_attn) max_abs_attn = abs_err;
        err2_attn += (double) abs_err * (double) abs_err;
        ref2_attn += (double) exp * (double) exp;
    }
    const float l2_rel_attn = (float) sqrt(err2_attn / fmax(ref2_attn, 1e-12));

    // Compare snapshot planes 0..K-1 (L2 relative error + max abs)
    float  max_abs_snap = 0.0f;
    double err2_snap    = 0.0;
    double ref2_snap    = 0.0;
    const float * gdn_tail = dst_buf + (size_t) S_v * H * n_tokens;
    for (uint32_t slot = 0; slot < K; ++slot) {
        for (uint32_t i = 0; i < D; ++i) {
            float got = 0.0f;
            if (fp16_snap_out) {
                if (slot == 0) {
                    got = dst_cache_buf[i];
                } else {
                    got = (float) dst_snap_f16[(size_t) (slot - 1) * D + i];
                }
            } else {
                got = gdn_tail[(size_t) slot * D + i];
            }
            const float exp = ref_snaps[(size_t) slot * D + i];
            const float abs_err = fabsf(got - exp);
            if (abs_err > max_abs_snap) max_abs_snap = abs_err;
            err2_snap += (double) abs_err * (double) abs_err;
            ref2_snap += (double) exp * (double) exp;
        }
    }
    const float l2_rel_snap = (float) sqrt(err2_snap / fmax(ref2_snap, 1e-12));

    const bool ok = (l2_rel_attn <= max_rel_tol) && (l2_rel_snap <= max_rel_tol);
    printf("%s [%s]: attn(l2_rel=%.2e, max_abs=%.2e) snap(l2_rel=%.2e, max_abs=%.2e) tol=%.1e\n",
           ok ? "PASS" : "FAIL", name, l2_rel_attn, max_abs_attn, l2_rel_snap, max_abs_snap, max_rel_tol);

    free(q_buf); free(k_buf); free(v_buf); free(g_buf); free(b_buf); free(s0_buf);
    free(dst_buf); free(dst_cache_buf); free(dst_snap_f16); free(vtcm_mem);
    free(ref_attn); free(ref_snaps); free(ref_work);
    return ok ? 0 : 1;
}

static int run_invalid_kparams_tests(void) {
    const uint32_t S_v = 32;
    const uint32_t H   = 2;
    const uint32_t D   = S_v * S_v * H;
    const uint32_t max_tok = 9;
    float * dummy_buf = (float *) aligned_alloc(128, (size_t) (S_v * H * max_tok + D * max_tok) * sizeof(float));
    uint8_t * vtcm_mem = (uint8_t *) aligned_alloc(128, 64u * 1024u);
    if (!dummy_buf || !vtcm_mem) {
        printf("FAIL [invalid_kparams]: alloc failed\n");
        free(dummy_buf);
        free(vtcm_mem);
        return 1;
    }
    memset(dummy_buf, 0, (size_t) (S_v * H * max_tok + D * max_tok) * sizeof(float));
    memset(vtcm_mem, 0, 64u * 1024u);

    struct htp_tensor t_q = {
        .data = (uint64_t) (uintptr_t) dummy_buf, .type = HTP_TYPE_F32,
        .ne = { S_v, H, 6, 1 },
        .nb = { sizeof(float), S_v * sizeof(float), S_v * H * sizeof(float), S_v * H * 6 * sizeof(float) }
    };
    struct htp_tensor t_g = {
        .data = (uint64_t) (uintptr_t) dummy_buf, .type = HTP_TYPE_F32,
        .ne = { 1, H, 6, 1 },
        .nb = { sizeof(float), sizeof(float), H * sizeof(float), H * 6 * sizeof(float) }
    };
    struct htp_tensor t_s = {
        .data = (uint64_t) (uintptr_t) dummy_buf, .type = HTP_TYPE_F32,
        .ne = { S_v, S_v, H, 1 },
        .nb = { sizeof(float), S_v * sizeof(float), S_v * S_v * sizeof(float), D * sizeof(float) }
    };
    struct htp_tensor t_dst = {
        .data = (uint64_t) (uintptr_t) dummy_buf, .type = HTP_TYPE_F32,
        .ne = { S_v * H, 6 + S_v * 6, 1, 1 },
        .nb = { sizeof(float), S_v * H * sizeof(float), 0, 0 }
    };

    struct htp_context hctx;
    memset(&hctx, 0, sizeof(hctx));
    hctx.vtcm_base  = vtcm_mem;
    hctx.vtcm_size  = 64u * 1024u;
    hctx.n_hvx      = 2;
    hctx.n_hvx_div  = init_fastdiv_values(2);
    hctx.mdev.count = 1;

    struct htp_gdn_kernel_params base;
    memset(&base, 0, sizeof(base));
    base.kernel_type         = HTP_GDN_KERNEL_HVX_RECURRENT;
    base.n_hvx               = 2;
    base.S_v                 = S_v;
    base.H                   = H;
    base.n_tokens            = 6;
    base.n_seqs              = 1;
    base.K                   = 6;
    base.total_rows          = H;
    base.state_seq_stride    = D;
    base.state_size_per_snap = D;
    base.scale               = 0.25f;
    base.flags               = HTP_GDN_FLAG_TREE_VERIFY;
    base.div_H   = init_fastdiv_values(H);
    base.div_q1  = init_fastdiv_values(H);
    base.div_k1  = init_fastdiv_values(H);
    base.div_rq3 = init_fastdiv_values(1);
    base.div_rk3 = init_fastdiv_values(1);
    const int8_t valid_tree[8] = { -1, 0, 1, 0, 3, 1, -1, -1 };
    memcpy(base.tree_parent, valid_tree, 8);

    struct {
        const char * label;
        uint32_t     n_tokens;
        uint32_t     n_seqs;
        uint32_t     K;
        uint32_t     kernel_type;
        int8_t       parent_idx;
        int8_t       parent_val;
    } cases[] = {
        { "n_tokens_gt_8",   9, 1, 9, HTP_GDN_KERNEL_HVX_RECURRENT, -1,  0 },
        { "n_tokens_zero",   0, 1, 6, HTP_GDN_KERNEL_HVX_RECURRENT, -1,  0 },
        { "n_seqs_ne_1",     6, 2, 6, HTP_GDN_KERNEL_HVX_RECURRENT, -1,  0 },
        { "K_lt_n_tokens",   6, 1, 4, HTP_GDN_KERNEL_HVX_RECURRENT, -1,  0 },
        { "hmx_chunked",     6, 1, 6, HTP_GDN_KERNEL_HMX_CHUNKED,   -1,  0 },
        { "root_not_neg1",   6, 1, 6, HTP_GDN_KERNEL_HVX_RECURRENT,  0,  0 },
        { "self_loop",       6, 1, 6, HTP_GDN_KERNEL_HVX_RECURRENT,  3,  3 },
        { "forward_edge",    6, 1, 6, HTP_GDN_KERNEL_HVX_RECURRENT,  2,  5 },
        { "neg_child_edge",  6, 1, 6, HTP_GDN_KERNEL_HVX_RECURRENT,  2, -1 },
    };

    int fails = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        struct htp_gdn_kernel_params kp = base;
        kp.n_tokens    = cases[i].n_tokens;
        kp.n_seqs      = cases[i].n_seqs;
        kp.K           = cases[i].K;
        kp.kernel_type = cases[i].kernel_type;
        if (cases[i].parent_idx >= 0) {
            kp.tree_parent[cases[i].parent_idx] = cases[i].parent_val;
        }
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx    = &hctx;
        octx.src[0] = &t_q;
        octx.src[1] = &t_q;
        octx.src[2] = &t_q;
        octx.src[3] = &t_g;
        octx.src[4] = &t_g;
        octx.src[5] = &t_s;
        octx.dst    = &t_dst;
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        const int rc = op_gated_delta_net(&octx);
        if (rc != HTP_STATUS_INVAL_PARAMS) {
            printf("FAIL [invalid_kparams/%s]: expected HTP_STATUS_INVAL_PARAMS (%d), got %d\n",
                   cases[i].label, HTP_STATUS_INVAL_PARAMS, rc);
            ++fails;
        }
    }
    if (fails == 0) {
        printf("PASS [invalid_kparams]: all %zu malformed tree_verify cases rejected with HTP_STATUS_INVAL_PARAMS\n",
               sizeof(cases) / sizeof(cases[0]));
    }
    free(dummy_buf);
    free(vtcm_mem);
    return fails;
}

int main(void) {
    printf("htp_gdn_kernel_params sizeof = %zu bytes (limit <= 128)\n",
           sizeof(struct htp_gdn_kernel_params));

    const int8_t tree8[8] = { -1, 0, 1, 0, 3, 1, 4, 0 };
    const int8_t tree6[8] = { -1, 0, 1, 0, 3, 1, -1, -1 };

    int fails = 0;
    // Path 1 (dma_snap_max > 0, S_v = 128)
    fails += run_case("tree8_sv128_fp32_snaps",         128,  4, 8, true,  tree8, false, false, 6u * 1024u * 1024u, 1e-4f);
    fails += run_case("tree6_sv128_fp16_fused_snaps",   128,  4, 6, true,  tree6, true,  false, 6u * 1024u * 1024u, 1e-3f);
    fails += run_case("tree8_sv128_fp16_l2norm",        128,  2, 8, true,  tree8, true,  true,  4u * 1024u * 1024u, 1e-3f);
    // Path 1 multi-head (H=12, n_hvx=4 -> 3 heads/thread: covers head_idx>=2 pending_writes drain & widx%3 wrap)
    fails += run_case("tree8_sv128_h12_multihead_fp16", 128, 12, 8, true,  tree8, true,  false, 6u * 1024u * 1024u, 1e-3f);
    // Path 2 (dma_snap_max == 0 fallback, S_v = 32, small VTCM)
    fails += run_case("tree6_sv32_fallback_fp32_snaps",  32,  4, 6, true,  tree6, false, false, 40u * 1024u,       1e-4f);
    fails += run_case("tree6_sv32_fallback_fp16_snaps",  32,  4, 6, true,  tree6, true,  false, 40u * 1024u,       1e-3f);
    // Path 2 multi-head (H=12, n_hvx=4 -> 3 heads/thread: covers curr_spad_idx^=1 double-buffer toggle)
    fails += run_case("tree6_sv32_h12_fallback_fp16",    32, 12, 6, true,  tree6, true,  false, 40u * 1024u,       1e-3f);
    // Linear non-tree regression
    fails += run_case("linear6_sv128_fp16_regression",  128,  4, 6, false, NULL,  true,  false, 6u * 1024u * 1024u, 1e-3f);
    // Malformed kparams safety validation (DSP CDSP SSR prevention)
    fails += run_invalid_kparams_tests();

    if (fails == 0) {
        puts("test-gdn-tree-sim: PASS");
        return 0;
    }
    printf("test-gdn-tree-sim: FAIL (%d case(s) failed)\n", fails);
    return 1;
}
