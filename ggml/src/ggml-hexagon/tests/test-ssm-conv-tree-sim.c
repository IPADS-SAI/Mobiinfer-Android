// Hexagon simulator (v73/v79/v81) parity, timing, and negative-case suite for
// op_ssm_conv() tree-verify mode (HTP_SSM_CONV_FLAG_TREE_VERIFY):
//   - direct == 2 (fused CONCAT + SSM_CONV(+SiLU) + T tree snapshots)
//   - direct == 2 in-place (conv_dst->data == x_trans->data)
//   - direct == 0 (unfused HVX tree fallback, d_conv == 4 and d_conv == 5)
//   - malformed / OOB tree_parent negative cases -> HTP_STATUS_INVAL_PARAMS
//   - sizeof(struct htp_ssm_conv_kernel_params) <= 128 (zero FastRPC ABI breakage)

#include <hexagon_protos.h>
#include <hexagon_sim_timer.h>
#include <hexagon_types.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sim-stubs.h"
#include "ssm-conv.c"

_Static_assert(sizeof(struct htp_ssm_conv_kernel_params) <= 128,
               "htp_ssm_conv_kernel_params must stay <= 128B for zero FastRPC ABI breakage");

static dma_queue               g_dma_q;
static struct htp_thread_trace g_trace;

void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    htp_thread_t th = { .dma_q = &g_dma_q, .trace = &g_trace };
    for (unsigned int ith = 0; ith < n_workers; ++ith) {
        fn(&th, n_workers, ith, data);
    }
}

static uint8_t g_vtcm[4u * 1024u * 1024u] __attribute__((aligned(4096)));

static uint32_t g_rng = 0x13579bdfu;
static float rand_f32(float scale) {
    g_rng = g_rng * 1664525u + 1013904223u;
    const int32_t v = (int32_t) (g_rng >> 8) - (1 << 23);
    return ((float) v / (float) (1 << 23)) * scale;
}

static uint32_t f32_ulp_diff(float a, float b) {
    uint32_t ua = 0, ub = 0;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    if ((ua ^ ub) & 0x80000000u) {
        if (a == 0.0f && b == 0.0f) return 0u;
        return 0xffffffffu;
    }
    return ua > ub ? (ua - ub) : (ub - ua);
}

static void ref_ssm_conv_tree_direct_snap(
        const float * x_ct,        // [C, n_t] (token-major rows of C)
        const float * w_4c,        // [4, C]   (channel-major rows of 4)
        const float * state_3c,    // [3, C]   (channel-major rows of 3)
        uint32_t      C,
        uint32_t      n_t,
        const int8_t  tree_parent[8],
        bool          tree_verify,
        bool          silu,
        float *       out_ct,      // [C, n_t]
        float *       snaps_out) { // [n_t][3, C] (contiguous per slot)
    uint8_t tap_row[8][4];
    if (tree_verify) {
        ssm_conv_build_tree_taps4(tap_row, n_t, tree_parent);
    } else {
        for (uint32_t t = 0; t < n_t; ++t) {
            tap_row[t][0] = (uint8_t) (t + 0u);
            tap_row[t][1] = (uint8_t) (t + 1u);
            tap_row[t][2] = (uint8_t) (t + 2u);
            tap_row[t][3] = (uint8_t) (t + 3u);
        }
    }

    for (uint32_t c = 0; c < C; ++c) {
        float seq[16];
        seq[0] = state_3c[c * 3u + 0u];
        seq[1] = state_3c[c * 3u + 1u];
        seq[2] = state_3c[c * 3u + 2u];
        for (uint32_t t = 0; t < n_t; ++t) {
            seq[3u + t] = x_ct[(size_t) t * C + c];
        }
        const float w0 = w_4c[c * 4u + 0u];
        const float w1 = w_4c[c * 4u + 1u];
        const float w2 = w_4c[c * 4u + 2u];
        const float w3 = w_4c[c * 4u + 3u];
        for (uint32_t t = 0; t < n_t; ++t) {
            const float a = seq[tap_row[t][0]] * w0 + seq[tap_row[t][1]] * w1;
            const float b = seq[tap_row[t][2]] * w2 + seq[tap_row[t][3]] * w3;
            float y = a + b;
            if (silu) {
                y = y / (1.0f + expf(-y));
            }
            out_ct[(size_t) t * C + c] = y;
        }
        for (uint32_t s = 0; s < n_t; ++s) {
            float * dst_s = snaps_out + (size_t) s * (3u * C) + c * 3u;
            if (tree_verify) {
                dst_s[0] = seq[tap_row[s][1]];
                dst_s[1] = seq[tap_row[s][2]];
                dst_s[2] = seq[tap_row[s][3]];
            } else {
                const uint32_t idx = n_t - s;
                dst_s[0] = seq[idx + 0u];
                dst_s[1] = seq[idx + 1u];
                dst_s[2] = seq[idx + 2u];
            }
        }
    }
}

static int run_direct_snap_case(
        const char * name,
        uint32_t     C,
        uint32_t     n_t,
        uint32_t     n_hvx,
        const int8_t tree_parent[8],
        bool         tree_verify,
        bool         silu,
        bool         inplace_x,
        uint64_t *   out_cycles) {
    const size_t x_bytes    = (size_t) C * n_t * sizeof(float);
    const size_t w_bytes    = (size_t) C * 4u * sizeof(float);
    const size_t st_bytes   = (size_t) C * 3u * sizeof(float);
    const size_t snap_stride = st_bytes + 256u; // test non-trivial stride > st_bytes

    float * x_orig   = (float *) aligned_alloc(128, (x_bytes + 127u) & ~127u);
    float * x_buf    = (float *) aligned_alloc(128, (x_bytes + 127u) & ~127u);
    float * w_buf    = (float *) aligned_alloc(128, (w_bytes + 127u) & ~127u);
    float * st_buf   = (float *) aligned_alloc(128, (st_bytes + 127u) & ~127u);
    float * out_buf  = inplace_x ? x_buf : (float *) aligned_alloc(128, (x_bytes + 127u) & ~127u);
    float * ref_out  = (float *) malloc(x_bytes);
    uint8_t * snap_buf = (uint8_t *) aligned_alloc(128, ((size_t) n_t * snap_stride + 127u) & ~127u);
    float * ref_snap = (float *) malloc((size_t) n_t * st_bytes);

    for (size_t i = 0; i < (size_t) C * n_t; ++i) x_orig[i] = rand_f32(1.5f);
    memcpy(x_buf, x_orig, x_bytes);
    for (size_t i = 0; i < (size_t) C * 4u; ++i) w_buf[i] = rand_f32(0.8f);
    for (size_t i = 0; i < (size_t) C * 3u; ++i) st_buf[i] = rand_f32(1.5f);
    if (!inplace_x) memset(out_buf, 0xcd, x_bytes);
    memset(snap_buf, 0xab, (size_t) n_t * snap_stride);

    ref_ssm_conv_tree_direct_snap(x_orig, w_buf, st_buf, C, n_t, tree_parent, tree_verify, silu, ref_out, ref_snap);

    struct htp_tensor t_x    = { .data = (uint64_t)(uintptr_t) x_buf, .type = HTP_TYPE_F32,
                                 .ne = { n_t, C, 1, 1 }, .nb = { C * 4u, 4u, x_bytes, x_bytes } };
    struct htp_tensor t_w    = { .data = (uint64_t)(uintptr_t) w_buf, .type = HTP_TYPE_F32,
                                 .ne = { 4u, C, 1, 1 }, .nb = { 4u, 16u, w_bytes, w_bytes } };
    struct htp_tensor t_st   = { .data = (uint64_t)(uintptr_t) st_buf, .type = HTP_TYPE_F32,
                                 .ne = { 3u, C, 1, 1 }, .nb = { 4u, 12u, st_bytes, st_bytes } };
    struct htp_tensor t_dst  = { .data = (uint64_t)(uintptr_t) out_buf, .type = HTP_TYPE_F32,
                                 .ne = { C, n_t, 1, 1 }, .nb = { 4u, C * 4u, x_bytes, x_bytes } };
    struct htp_tensor t_snap = { .data = (uint64_t)(uintptr_t) snap_buf, .type = HTP_TYPE_F32,
                                 .ne = { 3u * C, 1, 1, 1 }, .nb = { 4u, st_bytes, st_bytes, st_bytes } };

    struct htp_ssm_conv_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx       = n_hvx;
    kp.d_conv      = 4u;
    kp.d_inner     = C;
    kp.n_t         = n_t;
    kp.n_s         = 1u;
    kp.silu        = silu ? 1u : 0u;
    kp.direct      = 2u;
    kp.snap_slots  = n_t;
    kp.snap_stride = (uint32_t) snap_stride;
    kp.flags       = tree_verify ? HTP_SSM_CONV_FLAG_TREE_VERIFY : 0u;
    memcpy(kp.tree_parent, tree_parent, 8);

    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base = g_vtcm;
    ctx.vtcm_size = sizeof(g_vtcm);
    ctx.n_hvx     = n_hvx;
    ctx.n_hvx_div = init_fastdiv_values(n_hvx);
    ctx.mdev.count = 0; // single-HTP real-device convention

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx     = &ctx;
    octx.src[0]  = &t_x;
    octx.src[1]  = &t_w;
    octx.src[2]  = &t_st;
    octx.dst     = &t_dst;
    octx.dsts[0] = &t_dst;
    octx.dsts[1] = &t_snap;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    const uint64_t c0 = hexagon_sim_read_pcycles();
    const int status  = op_ssm_conv(&octx);
    const uint64_t c1 = hexagon_sim_read_pcycles();
    if (out_cycles) *out_cycles = (c1 - c0);

    int fail = 0;
    if (status != HTP_STATUS_OK) {
        printf("FAIL [%s]: status=%d\n", name, status);
        fail = 1;
    } else {
        float    max_abs = 0.0f;
        uint32_t max_ulp = 0u;
        for (size_t i = 0; i < (size_t) C * n_t; ++i) {
            const float diff = fabsf(out_buf[i] - ref_out[i]);
            if (diff > max_abs) max_abs = diff;
            const uint32_t u = f32_ulp_diff(out_buf[i], ref_out[i]);
            if (u > max_ulp) max_ulp = u;
        }
        uint32_t snap_bad = 0u;
        for (uint32_t s = 0; s < n_t; ++s) {
            const float * got = (const float *) (snap_buf + (size_t) s * snap_stride);
            const float * exp = ref_snap + (size_t) s * (3u * C);
            for (size_t i = 0; i < (size_t) 3u * C; ++i) {
                if (memcmp(&got[i], &exp[i], 4) != 0) {
                    snap_bad++;
                }
            }
        }
        const float tol = silu ? 5e-5f : 1e-6f;
        if (max_abs > tol || snap_bad > 0u) {
            printf("FAIL [%s]: max_abs=%.3e max_ulp=%u snap_bad=%u\n",
                   name, max_abs, (unsigned) max_ulp, (unsigned) snap_bad);
            fail = 1;
        } else {
            printf("PASS [%s]: C=%u n_t=%u silu=%d inplace=%d max_abs=%.3e max_ulp=%u snap_bad=0 cycles=%llu\n",
                   name, (unsigned) C, (unsigned) n_t, (int) silu, (int) inplace_x,
                   max_abs, (unsigned) max_ulp, (unsigned long long) (c1 - c0));
        }
    }

    free(x_orig);
    free(x_buf);
    free(w_buf);
    free(st_buf);
    if (!inplace_x) free(out_buf);
    free(ref_out);
    free(snap_buf);
    free(ref_snap);
    return fail;
}

static int run_direct2_linear_vs_tree_0ulp(uint32_t C, uint32_t n_t, bool silu) {
    const int8_t tp_linear[8] = { -1, 0, 1, 2, 3, 4, 5, 6 };
    const size_t x_bytes = (size_t) C * n_t * sizeof(float);
    const size_t w_bytes = (size_t) C * 4u * sizeof(float);
    const size_t st_bytes = (size_t) C * 3u * sizeof(float);
    const size_t snap_stride = st_bytes + 128u;

    float * x_buf    = (float *) aligned_alloc(128, (x_bytes + 127u) & ~127u);
    float * w_buf    = (float *) aligned_alloc(128, (w_bytes + 127u) & ~127u);
    float * st_buf   = (float *) aligned_alloc(128, (st_bytes + 127u) & ~127u);
    float * out_lin  = (float *) aligned_alloc(128, (x_bytes + 127u) & ~127u);
    float * out_tree = (float *) aligned_alloc(128, (x_bytes + 127u) & ~127u);
    uint8_t * snap_lin  = (uint8_t *) aligned_alloc(128, ((size_t) n_t * snap_stride + 127u) & ~127u);
    uint8_t * snap_tree = (uint8_t *) aligned_alloc(128, ((size_t) n_t * snap_stride + 127u) & ~127u);

    for (size_t i = 0; i < (size_t) C * n_t; ++i) x_buf[i] = rand_f32(1.5f);
    for (size_t i = 0; i < (size_t) C * 4u; ++i) w_buf[i] = rand_f32(0.8f);
    for (size_t i = 0; i < (size_t) C * 3u; ++i) st_buf[i] = rand_f32(1.5f);

    struct htp_tensor t_x  = { .data = (uint64_t)(uintptr_t) x_buf, .type = HTP_TYPE_F32,
                               .ne = { n_t, C, 1, 1 }, .nb = { C * 4u, 4u, x_bytes, x_bytes } };
    struct htp_tensor t_w  = { .data = (uint64_t)(uintptr_t) w_buf, .type = HTP_TYPE_F32,
                               .ne = { 4u, C, 1, 1 }, .nb = { 4u, 16u, w_bytes, w_bytes } };
    struct htp_tensor t_st = { .data = (uint64_t)(uintptr_t) st_buf, .type = HTP_TYPE_F32,
                               .ne = { 3u, C, 1, 1 }, .nb = { 4u, 12u, st_bytes, st_bytes } };

    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base = g_vtcm; ctx.vtcm_size = sizeof(g_vtcm);
    ctx.n_hvx = 4u; ctx.n_hvx_div = init_fastdiv_values(4u); ctx.mdev.count = 0;

    for (int mode = 0; mode < 2; ++mode) {
        struct htp_tensor t_dst  = { .data = (uint64_t)(uintptr_t) (mode == 0 ? out_lin : out_tree),
                                     .type = HTP_TYPE_F32, .ne = { C, n_t, 1, 1 },
                                     .nb = { 4u, C * 4u, x_bytes, x_bytes } };
        struct htp_tensor t_snap = { .data = (uint64_t)(uintptr_t) (mode == 0 ? snap_lin : snap_tree),
                                     .type = HTP_TYPE_F32, .ne = { 3u * C, 1, 1, 1 },
                                     .nb = { 4u, st_bytes, st_bytes, st_bytes } };
        struct htp_ssm_conv_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.n_hvx = 4u; kp.d_conv = 4u; kp.d_inner = C; kp.n_t = n_t; kp.n_s = 1u;
        kp.silu = silu ? 1u : 0u; kp.direct = 2u; kp.snap_slots = n_t; kp.snap_stride = (uint32_t) snap_stride;
        kp.flags = mode == 1 ? HTP_SSM_CONV_FLAG_TREE_VERIFY : 0u;
        memcpy(kp.tree_parent, tp_linear, 8);
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx = &ctx; octx.src[0] = &t_x; octx.src[1] = &t_w; octx.src[2] = &t_st;
        octx.dst = &t_dst; octx.dsts[0] = &t_dst; octx.dsts[1] = &t_snap;
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        if (op_ssm_conv(&octx) != HTP_STATUS_OK) {
            printf("FAIL [0ulp-parity]: mode=%d failed\n", mode);
            return 1;
        }
    }

    uint32_t max_ulp = 0u;
    for (size_t i = 0; i < (size_t) C * n_t; ++i) {
        const uint32_t u = f32_ulp_diff(out_lin[i], out_tree[i]);
        if (u > max_ulp) max_ulp = u;
    }
    // Note: in linear mode slot s = state after (n_t - s) tokens; in tree mode slot t = node t's state -> slot (n_t - 1 - s)!
    uint32_t snap_diff = 0u;
    for (uint32_t s = 0; s < n_t; ++s) {
        const uint8_t * gl = snap_lin  + (size_t) s * snap_stride;
        const uint8_t * gt = snap_tree + (size_t) (n_t - 1u - s) * snap_stride;
        if (memcmp(gl, gt, st_bytes) != 0) snap_diff++;
    }

    int fail = (max_ulp != 0u || snap_diff != 0u) ? 1 : 0;
    printf("%s [direct2-tree-vs-linear-0ulp]: silu=%d max_ulp=%u snap_diff=%u\n",
           fail ? "FAIL" : "PASS", (int) silu, (unsigned) max_ulp, (unsigned) snap_diff);

    free(x_buf); free(w_buf); free(st_buf);
    free(out_lin); free(out_tree); free(snap_lin); free(snap_tree);
    return fail;
}

static int run_unfused_tree_case(const char * name, uint32_t C, uint32_t d_conv, uint32_t n_t, const int8_t tree_parent[8]) {
    // Exercise hvx_ssm_conv_prefill_tree directly (direct == 0 compute kernel; avoids vgather on sim DRAM).
    const uint32_t ncs = d_conv - 1u + n_t;
    const uint32_t C_TILE = VLEN_FP32;
    const uint32_t d_inner_stride = hex_round_up(C, C_TILE);

    float * src0_T = (float *) aligned_alloc(128, (size_t) ncs * C_TILE * sizeof(float));
    float * src1_T = (float *) aligned_alloc(128, (size_t) d_conv * d_inner_stride * sizeof(float));
    float * dst    = (float *) aligned_alloc(128, (size_t) n_t * d_inner_stride * sizeof(float));
    float * ref    = (float *) malloc((size_t) n_t * d_inner_stride * sizeof(float));

    for (size_t i = 0; i < (size_t) d_conv * d_inner_stride; ++i) src1_T[i] = rand_f32(0.8f);
    memset(dst, 0xcd, (size_t) n_t * d_inner_stride * sizeof(float));

    uint8_t tap_row[8][32];
    ssm_conv_build_tree_taps(tap_row, d_conv, n_t, tree_parent);

    for (uint32_t cb = 0; cb < C; cb += C_TILE) {
        for (size_t i = 0; i < (size_t) ncs * C_TILE; ++i) src0_T[i] = rand_f32(1.5f);
        hvx_ssm_conv_prefill_tree(src0_T, src1_T + cb, dst + cb, d_conv, d_inner_stride, d_inner_stride, n_t, tap_row);
        for (uint32_t t = 0; t < n_t; ++t) {
            for (uint32_t c = 0; c < C_TILE; ++c) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < d_conv; ++k) {
                    acc += src0_T[(size_t) tap_row[t][k] * C_TILE + c] * src1_T[(size_t) k * d_inner_stride + cb + c];
                }
                ref[(size_t) t * d_inner_stride + cb + c] = acc;
            }
        }
    }

    float max_abs = 0.0f;
    for (uint32_t t = 0; t < n_t; ++t) {
        for (uint32_t c = 0; c < C; ++c) {
            const float diff = fabsf(dst[(size_t) t * d_inner_stride + c] - ref[(size_t) t * d_inner_stride + c]);
            if (diff > max_abs) max_abs = diff;
        }
    }
    int fail = max_abs > 1e-6f ? 1 : 0;
    printf("%s [%s]: C=%u d_conv=%u n_t=%u max_abs=%.3e\n",
           fail ? "FAIL" : "PASS", name, (unsigned) C, (unsigned) d_conv, (unsigned) n_t, max_abs);

    free(src0_T); free(src1_T); free(dst); free(ref);
    return fail;
}

static int run_negative_cases(void) {
    struct htp_tensor dummy = { .data = (uint64_t)(uintptr_t) g_vtcm, .type = HTP_TYPE_F32,
                                .ne = { 32, 6, 1, 1 }, .nb = { 4, 128, 768, 768 } };
    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base  = g_vtcm;
    ctx.vtcm_size  = sizeof(g_vtcm);
    ctx.n_hvx      = 4u;
    ctx.n_hvx_div  = init_fastdiv_values(4u);
    ctx.mdev.count = 0;

    struct htp_ssm_conv_kernel_params base;
    memset(&base, 0, sizeof(base));
    base.n_hvx       = 4u;
    base.d_conv      = 4u;
    base.d_inner     = 128u;
    base.n_t         = 6u;
    base.n_s         = 1u;
    base.direct      = 2u;
    base.snap_slots  = 6u;
    base.snap_stride = 3u * 128u * 4u;
    base.flags       = HTP_SSM_CONV_FLAG_TREE_VERIFY;
    const int8_t ok_tp[8] = { -1, 0, 1, 0, 3, 4, -1, -1 };
    memcpy(base.tree_parent, ok_tp, 8);

    int fail = 0;
    for (int tc = 0; tc < 11; ++tc) {
        struct htp_ssm_conv_kernel_params kp = base;
        const char * label = "";
        switch (tc) {
            case 0: label = "root_parent_0";        kp.tree_parent[0] = 0; break;
            case 1: label = "child_parent_neg";     kp.tree_parent[3] = -1; break;
            case 2: label = "self_loop";            kp.tree_parent[2] = 2; break;
            case 3: label = "forward_parent";       kp.tree_parent[2] = 4; break;
            case 4: label = "oob_parent_99";        kp.tree_parent[5] = 99; break;
            case 5: label = "n_t_zero";             kp.n_t = 0u; break;
            case 6: label = "n_t_gt_8";             kp.n_t = 9u; break;
            case 7: label = "n_s_gt_1";             kp.n_s = 2u; break;
            case 8: label = "direct1_tree";         kp.direct = 1u; break;
            case 9: label = "direct2_dconv5";       kp.d_conv = 5u; break;
            case 10: label = "direct0_oob_parent";  kp.direct = 0u; kp.tree_parent[4] = 5; break;
        }
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx     = &ctx;
        octx.src[0]  = &dummy;
        octx.src[1]  = &dummy;
        octx.src[2]  = &dummy;
        octx.dst     = &dummy;
        octx.dsts[0] = &dummy;
        octx.dsts[1] = &dummy;
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        const int st = op_ssm_conv(&octx);
        if (st != HTP_STATUS_INVAL_PARAMS) {
            printf("FAIL [neg:%s]: expected HTP_STATUS_INVAL_PARAMS (%d), got %d\n",
                   label, HTP_STATUS_INVAL_PARAMS, st);
            fail++;
        }
    }
    if (fail == 0) {
        printf("PASS [negative-kparams]: 11/11 malformed/OOB cases rejected with HTP_STATUS_INVAL_PARAMS\n");
    }
    return fail;
}

int main(void) {
    printf("htp_ssm_conv_kernel_params sizeof = %zu bytes (limit <= 128)\n",
           sizeof(struct htp_ssm_conv_kernel_params));

    const int8_t tp_linear[8] = { -1, 0, 1, 2, 3, 4, 5, 6 };
    const int8_t tp_branch[8] = { -1, 0, 1, 0, 3, 4, -1, -1 };
    const int8_t tp_star[8]   = { -1, 0, 0, 0, 0, 0, -1, -1 };
    const int8_t tp_deep8[8]  = { -1, 0, 1, 2, 1, 4, 0, 6 };

    int fails = 0;
    uint64_t cyc_lin = 0, cyc_tree = 0;

    fails += run_direct_snap_case("direct2-tree-m2-nosilu",       256,  2, 4, tp_branch, true,  false, false, NULL);
    fails += run_direct_snap_case("direct2-tree-m6-branch-nosilu",256,  6, 4, tp_branch, true,  false, false, NULL);
    fails += run_direct_snap_case("direct2-tree-m6-star-silu",    256,  6, 4, tp_star,   true,  true,  false, NULL);
    fails += run_direct_snap_case("direct2-tree-m6-inplace",      256,  6, 4, tp_branch, true,  true,  true,  NULL);
    fails += run_direct_snap_case("direct2-tree-m8-deep-silu",    512,  8, 4, tp_deep8,  true,  true,  false, NULL);
    fails += run_direct_snap_case("direct2-linear-m6-C6144-silu", 6144, 6, 4, tp_linear, false, true,  true,  &cyc_lin);
    fails += run_direct_snap_case("direct2-tree-m6-C6144-silu",   6144, 6, 4, tp_branch, true,  true,  true,  &cyc_tree);
    fails += run_direct_snap_case("direct2-tree-m6-C8192-silu",   8192, 6, 4, tp_branch, true,  true,  true,  NULL);
    fails += run_direct2_linear_vs_tree_0ulp(512, 6, false);
    fails += run_direct2_linear_vs_tree_0ulp(512, 6, true);

    fails += run_unfused_tree_case("direct0-tree-dconv4-m6", 256, 4, 6, tp_branch);
    fails += run_unfused_tree_case("direct0-tree-dconv5-m6", 256, 5, 6, tp_star);

    fails += run_negative_cases();

    if (cyc_lin > 0 && cyc_tree > 0) {
        printf("TIMING [C=6144 m=6 silu=1 4-HVX]: linear=%llu cyc, tree=%llu cyc (ratio=%.3fx)\n",
               (unsigned long long) cyc_lin, (unsigned long long) cyc_tree,
               (double) cyc_tree / (double) cyc_lin);
    }

    if (fails == 0) {
        printf("test-ssm-conv-tree-sim: PASS\n");
        return 0;
    }
    printf("test-ssm-conv-tree-sim: FAIL (%d failures)\n", fails);
    return 1;
}
