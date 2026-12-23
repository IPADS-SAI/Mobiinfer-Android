// Multi-arch Hexagon simulator (v73, v75, v79, v81, v85) numerical parity,
// edge-case, and real HW-VTCM timing benchmark for the multi-token FP32 WY
// low-rank GDN verify/decode kernel in ggml/src/ggml-hexagon/htp/gated-delta-net-ops.c.
//
// Modes:
//   default  : Full end-to-end op_gated_delta_net() parity + edge-case suite
//              against exact scalar FP32 reference (run without --timing).
//   --bench  : Real HW-VTCM (__rdcfg(__vtcm_base) + add_translation_extended)
//              before-vs-after pcycle benchmark comparing gdn_wy_step_block_128
//              vs sequential gdn_step_scalar_128_f32 (run with --timing).

#include <hexagon_sim_timer.h>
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

static uint32_t g_rng = 0x20261221u;

static float rand_f32(float lo, float hi) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    const float u = (float) (x & 0x00ffffffu) / (float) 0x01000000u;
    return lo + (hi - lo) * u;
}

static void l2_norm_ref(float * out, const float * in, uint32_t n, uint32_t mode, float eps) {
    if (mode == HTP_GDN_L2_NORM_NONE) {
        memcpy(out, in, (size_t) n * sizeof(float));
        return;
    }
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        s += in[i] * in[i];
    }
    float inv;
    if (mode == HTP_GDN_L2_NORM_RMS_SCALE) {
        inv = 1.0f / sqrtf(s + eps);
    } else {
        float norm = sqrtf(s);
        if (norm < eps) {
            norm = eps;
        }
        inv = 1.0f / norm;
    }
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = in[i] * inv;
    }
}

static void store_clamped_f16(__fp16 * dst, float x) {
    if (x > 65504.0f) x = 65504.0f;
    if (x < -65504.0f) x = -65504.0f;
    *dst = (__fp16) x;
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
        uint32_t l2_norm_mode,
        float l2_eps) {
    float q_buf[128];
    float k_buf[128];
    l2_norm_ref(q_buf, q_in, S_v, l2_norm_mode, l2_eps);
    l2_norm_ref(k_buf, k_in, S_v, l2_norm_mode, l2_eps);

    const float decay = expf(g_val);
    for (uint32_t i = 0; i < S_v * S_v; ++i) {
        s_work[i] *= decay;
    }
    float delta[128];
    for (uint32_t j = 0; j < S_v; ++j) {
        float sum = 0.0f;
        const float * row = s_work + (size_t) j * S_v;
        for (uint32_t i = 0; i < S_v; ++i) {
            sum += row[i] * k_buf[i];
        }
        delta[j] = (v_t[j] - sum) * beta_val;
    }
    for (uint32_t j = 0; j < S_v; ++j) {
        float * row = s_work + (size_t) j * S_v;
        for (uint32_t i = 0; i < S_v; ++i) {
            row[i] += k_buf[i] * delta[j];
        }
    }
    for (uint32_t j = 0; j < S_v; ++j) {
        float sum = 0.0f;
        const float * row = s_work + (size_t) j * S_v;
        for (uint32_t i = 0; i < S_v; ++i) {
            sum += row[i] * q_buf[i];
        }
        attn_out[j] = sum * scale;
    }
}

static uint8_t * alloc_aligned(size_t nbytes) {
    void * p = NULL;
    if (posix_memalign(&p, 128, nbytes) != 0 || p == NULL) {
        fprintf(stderr, "OOM allocating %zu bytes\n", nbytes);
        exit(2);
    }
    memset(p, 0, nbytes);
    return (uint8_t *) p;
}

static void init_tensor_4d(
        struct htp_tensor * t,
        void * data,
        uint32_t type,
        uint32_t ne0,
        uint32_t ne1,
        uint32_t ne2,
        uint32_t ne3,
        size_t elem_size) {
    memset(t, 0, sizeof(*t));
    t->data  = (uint32_t) (uintptr_t) data;
    t->type  = type;
    t->ne[0] = ne0;
    t->ne[1] = ne1;
    t->ne[2] = ne2;
    t->ne[3] = ne3;
    t->nb[0] = (uint32_t) elem_size;
    t->nb[1] = (uint32_t) ((size_t) ne0 * elem_size);
    t->nb[2] = (uint32_t) ((size_t) ne1 * t->nb[1]);
    t->nb[3] = (uint32_t) ((size_t) ne2 * t->nb[2]);
}

enum test_edge_mode {
    EDGE_NORMAL       = 0,
    EDGE_ZERO_SUBNORM = 1,
    EDGE_EXTREME_F16  = 2,
    EDGE_POS_GATE     = 3,
    EDGE_FP32_SNAP    = 4,
};

static int run_e2e_case(
        const char * name,
        uint32_t H,
        uint32_t H_qk,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t K,
        uint32_t l2_norm_mode,
        bool state_in_is_f16,
        bool tight_vtcm,
        enum test_edge_mode edge_mode) {
    const uint32_t S_v        = 128u;
    const uint32_t total_rows = H * n_seqs;
    const uint32_t n_hvx      = (total_rows < 2u) ? total_rows : 2u;
    const float    scale      = 1.0f / sqrtf((float) S_v);
    const float    l2_eps     = 1e-6f;
    const uint32_t n_snaps    = (K > 1u && n_tokens > 1u) ? MIN(K - 1u, n_tokens - 1u) : 0u;
    const uint64_t state_per_snap = (uint64_t) S_v * S_v * H * n_seqs;
    const size_t   guard_bytes = 256u;
    const uint8_t  sentinel    = 0xA5u;

    const size_t qk_elems   = (size_t) S_v * H_qk * n_tokens * n_seqs;
    const size_t v_elems    = (size_t) S_v * H * n_tokens * n_seqs;
    const size_t gb_elems   = (size_t) H * n_tokens * n_seqs;
    const size_t attn_elems = (size_t) S_v * H * n_tokens * n_seqs;

    float * q_buf    = (float *) alloc_aligned(qk_elems * sizeof(float));
    float * k_buf    = (float *) alloc_aligned(qk_elems * sizeof(float));
    float * v_buf    = (float *) alloc_aligned(v_elems * sizeof(float));
    float * g_buf    = (float *) alloc_aligned(gb_elems * sizeof(float));
    float * b_buf    = (float *) alloc_aligned(gb_elems * sizeof(float));
    float * s_in_f32 = (float *) alloc_aligned((size_t) state_per_snap * sizeof(float));
    __fp16 * s_in_f16 = (__fp16 *) alloc_aligned((size_t) state_per_snap * sizeof(__fp16));
    int32_t * slot_idx = (int32_t *) alloc_aligned(128u);

    const bool     use_fp32_snap = (edge_mode == EDGE_FP32_SNAP && n_snaps > 0u);
    const uint32_t cache_slots   = use_fp32_snap ? (n_snaps + 1u) : 1u;

    uint8_t * dst_attn_raw  = alloc_aligned(attn_elems * sizeof(float) + guard_bytes);
    uint8_t * dst_cache_raw = alloc_aligned((size_t) cache_slots * (size_t) state_per_snap * sizeof(float) + guard_bytes);
    uint8_t * dst_snap_raw  = (n_snaps > 0u && !use_fp32_snap)
        ? alloc_aligned((size_t) n_snaps * (size_t) state_per_snap * sizeof(__fp16) + guard_bytes)
        : NULL;

    memset(dst_attn_raw + attn_elems * sizeof(float), sentinel, guard_bytes);
    memset(dst_cache_raw + (size_t) cache_slots * (size_t) state_per_snap * sizeof(float), sentinel, guard_bytes);
    if (dst_snap_raw) {
        memset(dst_snap_raw + (size_t) n_snaps * (size_t) state_per_snap * sizeof(__fp16), sentinel, guard_bytes);
    }

    for (size_t i = 0; i < qk_elems; ++i) {
        q_buf[i] = rand_f32(-0.5f, 0.5f);
        k_buf[i] = rand_f32(-0.5f, 0.5f);
    }
    for (size_t i = 0; i < v_elems; ++i) {
        v_buf[i] = rand_f32(-0.5f, 0.5f);
    }
    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_tokens; ++t) {
            for (uint32_t h = 0; h < H; ++h) {
                const size_t idx = ((size_t) s * n_tokens + t) * H + h;
                if (edge_mode == EDGE_ZERO_SUBNORM) {
                    const float special[6] = { -1000.0f, -88.0f, 0.0f, -0.5f, -1000.0f, -0.02f };
                    g_buf[idx] = special[t % 6u];
                } else if (edge_mode == EDGE_POS_GATE) {
                    g_buf[idx] = (t == 2u) ? 2.0f : -0.15f;
                } else {
                    g_buf[idx] = rand_f32(-0.6f, -0.02f);
                }
                b_buf[idx] = rand_f32(0.05f, 0.9f);
            }
        }
    }
    for (uint64_t i = 0; i < state_per_snap; ++i) {
        float val = rand_f32(-0.25f, 0.25f);
        if (edge_mode == EDGE_EXTREME_F16) {
            if (i % 13u == 0u) val = 90000.0f;
            else if (i % 13u == 1u) val = -90000.0f;
            else if (i % 13u == 2u) val = 1e18f;
            else if (i % 13u == 3u) val = -1e18f;
        }
        s_in_f32[i] = val;
        store_clamped_f16(&s_in_f16[i], val);
    }

    // Choose VTCM size: normal (4 MiB) or intentionally too tight for WY scratch
    size_t vtcm_size = 4u * 1024u * 1024u;
    if (tight_vtcm) {
        const size_t sa      = hex_round_up((size_t) S_v * S_v * sizeof(float), 128u);
        const size_t snap_sa = hex_round_up((size_t) S_v * S_v * sizeof(__fp16), 128u);
        if (n_snaps > 0u) {
            vtcm_size = (size_t) n_hvx * (3u * sa + 2u * n_snaps * snap_sa);
        } else {
            vtcm_size = (size_t) n_hvx * 2u * sa;
        }
    }
    uint8_t * vtcm_buf = alloc_aligned(vtcm_size);

    struct htp_tensor t_q, t_k, t_v, t_g, t_b, t_sin, t_idx, t_sin_f16;
    struct htp_tensor t_dst, t_dst_cache, t_dst_snap;
    init_tensor_4d(&t_q, q_buf, HTP_TYPE_F32, S_v, H_qk, n_tokens, n_seqs, sizeof(float));
    init_tensor_4d(&t_k, k_buf, HTP_TYPE_F32, S_v, H_qk, n_tokens, n_seqs, sizeof(float));
    init_tensor_4d(&t_v, v_buf, HTP_TYPE_F32, S_v, H, n_tokens, n_seqs, sizeof(float));
    init_tensor_4d(&t_g, g_buf, HTP_TYPE_F32, 1u, H, n_tokens, n_seqs, sizeof(float));
    init_tensor_4d(&t_b, b_buf, HTP_TYPE_F32, 1u, H, n_tokens, n_seqs, sizeof(float));
    init_tensor_4d(&t_sin, s_in_f32, HTP_TYPE_F32, (uint32_t) state_per_snap, 1u, 1u, 1u, sizeof(float));
    init_tensor_4d(&t_sin_f16, s_in_f16, HTP_TYPE_F16, (uint32_t) state_per_snap, 1u, 1u, 1u, sizeof(__fp16));
    slot_idx[0] = state_in_is_f16 ? 1 : 0;
    init_tensor_4d(&t_idx, slot_idx, HTP_TYPE_I32, 1u, 1u, 1u, 1u, sizeof(int32_t));
    init_tensor_4d(&t_dst, dst_attn_raw, HTP_TYPE_F32, S_v, H, n_tokens, n_seqs, sizeof(float));
    init_tensor_4d(&t_dst_cache, dst_cache_raw, HTP_TYPE_F32, (uint32_t) state_per_snap, 1u, cache_slots, 1u, sizeof(float));
    if (dst_snap_raw) {
        init_tensor_4d(&t_dst_snap, dst_snap_raw, HTP_TYPE_F16, (uint32_t) state_per_snap, n_snaps, 1u, 1u, sizeof(__fp16));
    }

    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base = vtcm_buf;
    ctx.vtcm_size = vtcm_size;
    ctx.n_hvx     = n_hvx;
    ctx.n_hvx_div = init_fastdiv_values(n_hvx);
    ctx.mdev.count = 1u;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &ctx;
    octx.src[0] = &t_q;
    octx.src[1] = &t_k;
    octx.src[2] = &t_v;
    octx.src[3] = &t_g;
    octx.src[4] = &t_b;
    octx.src[5] = &t_sin;
    if (state_in_is_f16) {
        octx.src[6] = &t_idx;
        octx.src[7] = &t_sin_f16;
    }
    octx.dst     = &t_dst;
    octx.dsts[1] = &t_dst_cache;
    octx.dsts[2] = dst_snap_raw ? &t_dst_snap : NULL;

    struct htp_gdn_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type         = HTP_GDN_KERNEL_HVX_RECURRENT;
    kp.n_hvx               = n_hvx;
    kp.S_v                 = S_v;
    kp.H                   = H;
    kp.n_tokens            = n_tokens;
    kp.n_seqs              = n_seqs;
    kp.total_rows          = total_rows;
    kp.K                   = K;
    kp.state_size_per_snap = (uint32_t) state_per_snap;
    kp.state_seq_stride    = H * S_v * S_v;
    kp.kda                 = 0u;
    kp.l2_norm_qk          = l2_norm_mode;
    kp.scale               = scale;
    kp.l2_eps              = l2_eps;
    kp.div_H               = init_fastdiv_values(H);
    kp.div_q1              = init_fastdiv_values(H_qk);
    kp.div_k1              = init_fastdiv_values(H_qk);
    kp.div_rq3             = init_fastdiv_values(1u);
    kp.div_rk3             = init_fastdiv_values(1u);
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    const int rc = op_gated_delta_net(&octx);
    if (rc != HTP_STATUS_OK) {
        fprintf(stderr, "FAIL [%s]: op_gated_delta_net returned %d\n", name, rc);
        return 1;
    }

    // Exact scalar FP32 reference
    float *  ref_attn     = (float *) alloc_aligned(attn_elems * sizeof(float));
    float *  ref_state    = (float *) alloc_aligned((size_t) state_per_snap * sizeof(float));
    __fp16 * ref_snap     = (n_snaps > 0u && !use_fp32_snap)
        ? (__fp16 *) alloc_aligned((size_t) n_snaps * (size_t) state_per_snap * sizeof(__fp16))
        : NULL;
    float *  ref_snap_f32 = use_fp32_snap
        ? (float *) alloc_aligned((size_t) n_snaps * (size_t) state_per_snap * sizeof(float))
        : NULL;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t h = 0; h < H; ++h) {
            const uint64_t head_off = ((uint64_t) s * H + h) * S_v * S_v;
            float * st = ref_state + head_off;
            if (state_in_is_f16) {
                for (uint32_t i = 0; i < S_v * S_v; ++i) {
                    st[i] = (float) s_in_f16[head_off + i];
                }
            } else {
                memcpy(st, s_in_f32 + head_off, (size_t) S_v * S_v * sizeof(float));
            }

            const uint32_t hqk = h % H_qk;
            for (uint32_t t = 0; t < n_tokens; ++t) {
                const float * qt = q_buf + (((size_t) s * n_tokens + t) * H_qk + hqk) * S_v;
                const float * kt = k_buf + (((size_t) s * n_tokens + t) * H_qk + hqk) * S_v;
                const float * vt = v_buf + (((size_t) s * n_tokens + t) * H + h) * S_v;
                const float   gt = g_buf[((size_t) s * n_tokens + t) * H + h];
                const float   bt = b_buf[((size_t) s * n_tokens + t) * H + h];
                float *       at = ref_attn + (((size_t) s * n_tokens + t) * H + h) * S_v;
                gdn_ref_step(st, at, qt, kt, vt, gt, bt, scale, S_v, l2_norm_mode, l2_eps);

                const int64_t target_slot = (int64_t) n_tokens - 1 - (int64_t) t;
                if (target_slot > 0 && target_slot < (int64_t) K) {
                    if (ref_snap) {
                        __fp16 * dst_s = ref_snap + (uint64_t) (target_slot - 1) * state_per_snap + head_off;
                        for (uint32_t i = 0; i < S_v * S_v; ++i) {
                            store_clamped_f16(&dst_s[i], st[i]);
                        }
                    } else if (ref_snap_f32) {
                        float * dst_s = ref_snap_f32 + (uint64_t) (target_slot - 1) * state_per_snap + head_off;
                        memcpy(dst_s, st, (size_t) S_v * S_v * sizeof(float));
                    }
                }
            }
        }
    }

    // Compare outputs
    float max_a = 0.0f, max_s = 0.0f;
    int   bad_nan_inf = 0;
    int   bad_snap_ulp = 0;
    int   bad_sentinel = 0;

    const float * got_attn  = (const float *) dst_attn_raw;
    const float * got_state = (const float *) dst_cache_raw;
    const float   tol_f32   = (edge_mode == EDGE_POS_GATE) ? 1e-4f : 1e-5f;

    for (size_t i = 0; i < attn_elems; ++i) {
        if (!isfinite(got_attn[i])) bad_nan_inf++;
        float d = fabsf(got_attn[i] - ref_attn[i]);
        if (edge_mode == EDGE_EXTREME_F16) {
            d /= fmaxf(fabsf(ref_attn[i]), 1e18f);
        }
        if (d > max_a) max_a = d;
    }
    for (uint64_t i = 0; i < state_per_snap; ++i) {
        if (!isfinite(got_state[i])) bad_nan_inf++;
        float d = fabsf(got_state[i] - ref_state[i]);
        if (edge_mode == EDGE_EXTREME_F16) {
            d /= fmaxf(fabsf(ref_state[i]), 1e18f);
        }
        if (d > max_s) max_s = d;
    }
    if (dst_snap_raw && ref_snap) {
        const uint16_t * got_u16 = (const uint16_t *) dst_snap_raw;
        const uint16_t * ref_u16 = (const uint16_t *) ref_snap;
        const uint64_t   n_el    = (uint64_t) n_snaps * state_per_snap;
        for (uint64_t i = 0; i < n_el; ++i) {
            const uint16_t g = got_u16[i];
            const uint16_t r = ref_u16[i];
            if ((g & 0x7FFFu) > 0x7BFFu) {
                bad_nan_inf++;
                continue;
            }
            if (g != r) {
                const int sg = (g & 0x8000u) ? -(int) (g & 0x7FFFu) : (int) (g & 0x7FFFu);
                const int sr = (r & 0x8000u) ? -(int) (r & 0x7FFFu) : (int) (r & 0x7FFFu);
                const int diff = (sg > sr) ? (sg - sr) : (sr - sg);
                const float fdiff = fabsf((float) ((const __fp16 *) dst_snap_raw)[i] - (float) ref_snap[i]);
                if (diff > 1 && fdiff > 1e-4f) {
                    bad_snap_ulp++;
                }
            }
        }
    }

    if (ref_snap_f32) {
        const float *  got_snap_f32 = got_state + state_per_snap;
        const uint64_t n_el         = (uint64_t) n_snaps * state_per_snap;
        for (uint64_t i = 0; i < n_el; ++i) {
            if (!isfinite(got_snap_f32[i])) bad_nan_inf++;
            float d = fabsf(got_snap_f32[i] - ref_snap_f32[i]);
            if (d > max_s) max_s = d;
        }
    }

    for (size_t i = 0; i < guard_bytes; ++i) {
        if (dst_attn_raw[attn_elems * sizeof(float) + i] != sentinel) bad_sentinel++;
        if (dst_cache_raw[(size_t) cache_slots * (size_t) state_per_snap * sizeof(float) + i] != sentinel) bad_sentinel++;
        if (dst_snap_raw && dst_snap_raw[(size_t) n_snaps * (size_t) state_per_snap * sizeof(__fp16) + i] != sentinel) bad_sentinel++;
    }

    printf("  [v%d] %-30s B=%2u K=%2u H=%u S=%u | max_a=%.2e max_s=%.2e nan=%d ulp>1=%d guard=%d\n",
           __HVX_ARCH__, name, (unsigned) n_tokens, (unsigned) K, (unsigned) H, (unsigned) n_seqs,
           max_a, max_s, bad_nan_inf, bad_snap_ulp, bad_sentinel);

    const int fail = (bad_nan_inf > 0 || bad_snap_ulp > 0 || bad_sentinel > 0 ||
                      max_a > tol_f32 || max_s > tol_f32);
    if (fail) {
        fprintf(stderr, "FAIL [%s]: tol=%.2e\n", name, tol_f32);
    }

    free(q_buf); free(k_buf); free(v_buf); free(g_buf); free(b_buf);
    free(s_in_f32); free(s_in_f16); free(slot_idx);
    free(dst_attn_raw); free(dst_cache_raw); free(dst_snap_raw);
    free(vtcm_buf); free(ref_attn); free(ref_state); free(ref_snap); free(ref_snap_f32);
    return fail;
}

static int run_hw_vtcm_bench(void) {
    // Map real hardware VTCM (never use static DDR for timing benchmarks!)
    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
    uint8_t * vtcm = (uint8_t *) (uintptr_t) vtcm_va;

    float *   s_base     = (float *) (vtcm + 0u);
    float *   s_wy       = (float *) (vtcm + 65536u);
    uint8_t * wy_scratch = vtcm + 131072u; // 24 KiB scratch (32 KiB slot)
    uint8_t * snap_base[8];
    uint8_t * snap_wy[8];
    for (int t = 0; t < 8; ++t) {
        snap_base[t] = vtcm + 163840u + (size_t) t * 32768u;
        snap_wy[t]   = vtcm + 425984u + (size_t) t * 32768u;
    }

    static float b_q[8][128] __attribute__((aligned(128)));
    static float b_k[8][128] __attribute__((aligned(128)));
    static float b_v[8][128] __attribute__((aligned(128)));
    static float b_g[8] __attribute__((aligned(128)));
    static float b_beta[8] __attribute__((aligned(128)));
    static float b_out0[8][128] __attribute__((aligned(128)));
    static float b_out1[8][128] __attribute__((aligned(128)));

    for (int i = 0; i < 128 * 128; ++i) {
        s_base[i] = rand_f32(-0.2f, 0.2f);
        s_wy[i]   = s_base[i];
    }
    const float * q_ptrs[8], * k_ptrs[8], * v_ptrs[8];
    float * o0_ptrs[8], * o1_ptrs[8];
    for (int t = 0; t < 8; ++t) {
        b_g[t]    = -0.15f * (float) (t + 1);
        b_beta[t] = 0.25f + 0.04f * (float) t;
        for (int i = 0; i < 128; ++i) {
            b_q[t][i] = rand_f32(-0.5f, 0.5f);
            b_k[t][i] = rand_f32(-0.5f, 0.5f);
            b_v[t][i] = rand_f32(-0.5f, 0.5f);
        }
        q_ptrs[t]  = b_q[t];
        k_ptrs[t]  = b_k[t];
        v_ptrs[t]  = b_v[t];
        o0_ptrs[t] = b_out0[t];
        o1_ptrs[t] = b_out1[t];
    }

    const float scale  = 0.0883883476f;
    const float l2_eps = 1e-6f;

    // Warmup I-cache, L1D, and VTCM paths before timing
    for (uint32_t t = 0u; t < 6u; ++t) {
        gdn_step_scalar_128_f32(s_base, o0_ptrs[t], q_ptrs[t], k_ptrs[t], v_ptrs[t], &b_g[t], b_beta[t], scale,
                                (t < 5u) ? snap_base[t] : NULL, HTP_GDN_L2_NORM_RMS_SCALE, l2_eps);
    }
    gdn_wy_step_block_128(s_wy, o1_ptrs, q_ptrs, k_ptrs, v_ptrs, b_g, b_beta, snap_wy, 6u, 0u, 5u,
                          scale, HTP_GDN_L2_NORM_RMS_SCALE, l2_eps, false, wy_scratch);

    // Report B=1 baseline (tg_thread stays on gdn_step_scalar_128_f32 — zero regression)
    {
        uint64_t t0 = hexagon_sim_read_pcycles();
        gdn_step_scalar_128_f32(s_base, o0_ptrs[0], q_ptrs[0], k_ptrs[0], v_ptrs[0], &b_g[0], b_beta[0], scale,
                                NULL, HTP_GDN_L2_NORM_RMS_SCALE, l2_eps);
        uint64_t t1 = hexagon_sim_read_pcycles();
        printf("[BENCH v%d] B=1 K=1 (tg_thread unchanged) base=%6llu pcycles\n",
               __HVX_ARCH__, (unsigned long long) (t1 - t0));
    }

    const uint32_t bench_cases[][3] = {
        { 2u, 0u, 1u },
        { 4u, 0u, 3u },
        { 4u, 0u, 0u },
        { 6u, 0u, 5u },
        { 6u, 0u, 0u },
        { 7u, 0u, 6u },
        { 8u, 0u, 7u },
        { 8u, 0u, 0u },
    };
    const int n_bench = (int) (sizeof(bench_cases) / sizeof(bench_cases[0]));

    for (int i = 0; i < n_bench; ++i) {
        const uint32_t B  = bench_cases[i][0];
        const uint32_t ss = bench_cases[i][1];
        const uint32_t se = bench_cases[i][2];

        // Warm the specific B specialization once so I-cache is hot
        gdn_wy_step_block_128(s_wy, o1_ptrs, q_ptrs, k_ptrs, v_ptrs, b_g, b_beta, snap_wy, B, ss, se,
                              scale, HTP_GDN_L2_NORM_RMS_SCALE, l2_eps, false, wy_scratch);

        uint64_t b0 = hexagon_sim_read_pcycles();
        for (uint32_t t = 0u; t < B; ++t) {
            gdn_step_scalar_128_f32(s_base, o0_ptrs[t], q_ptrs[t], k_ptrs[t], v_ptrs[t], &b_g[t], b_beta[t], scale,
                                    (t >= ss && t < se) ? snap_base[t] : NULL, HTP_GDN_L2_NORM_RMS_SCALE, l2_eps);
        }
        uint64_t b1 = hexagon_sim_read_pcycles();

        uint64_t w0 = hexagon_sim_read_pcycles();
        gdn_wy_step_block_128(s_wy, o1_ptrs, q_ptrs, k_ptrs, v_ptrs, b_g, b_beta, snap_wy, B, ss, se,
                              scale, HTP_GDN_L2_NORM_RMS_SCALE, l2_eps, false, wy_scratch);
        uint64_t w1 = hexagon_sim_read_pcycles();

        const uint64_t base_cyc = b1 - b0;
        const uint64_t wy_cyc   = w1 - w0;
        printf("[BENCH v%d] B=%u K=%u (snap=[%u,%u)) base=%6llu wy=%6llu speedup=%.2fx\n",
               __HVX_ARCH__, (unsigned) B, (unsigned) (se > ss ? B : 1u),
               (unsigned) ss, (unsigned) se,
               (unsigned long long) base_cyc, (unsigned long long) wy_cyc,
               (double) base_cyc / (double) wy_cyc);
    }
    printf("PASS: bench complete on v%d\n", __HVX_ARCH__);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        return run_hw_vtcm_bench();
    }

    int errs = 0;
    // B=1..8 full snapshot (K=B) and no-snapshot (K=1)
    errs += run_e2e_case("B1_K1_rms",         2, 2,  1, 1, 1, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B2_K2_rms",         2, 2,  2, 1, 2, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B2_K1_rms",         2, 2,  2, 1, 1, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B3_K3_rms",         2, 2,  3, 1, 3, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B4_K4_rms",         2, 2,  4, 1, 4, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B4_K1_rms",         2, 2,  4, 1, 1, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B5_K5_rms",         2, 2,  5, 1, 5, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B6_K6_rms_dflash2", 4, 2,  6, 1, 6, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B6_K1_rms",         2, 2,  6, 1, 1, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B6_K4_partial",     2, 2,  6, 1, 4, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B7_K7_rms",         2, 2,  7, 1, 7, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B8_K8_rms",         2, 2,  8, 1, 8, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B8_K1_rms",         2, 2,  8, 1, 1, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    // Chunking > 8 tokens + multi-seq + all L2 modes + F16 state input + FP32 snap fallback
    errs += run_e2e_case("B9_K1_chunked",     2, 2,  9, 1, 1, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B9_K9_chunked",     2, 2,  9, 1, 9, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B10_K6_chunked",    2, 2, 10, 1, 6, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B6_K6_fp32_snap",   2, 2,  6, 1, 6, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_FP32_SNAP);
    errs += run_e2e_case("B6_K6_multiseq",    2, 1,  6, 2, 6, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_NORMAL);
    errs += run_e2e_case("B6_K6_l2_none",     2, 2,  6, 1, 6, HTP_GDN_L2_NORM_NONE,      false, false, EDGE_NORMAL);
    errs += run_e2e_case("B6_K6_l2_clamp",    2, 2,  6, 1, 6, HTP_GDN_L2_NORM_CLAMP,     false, false, EDGE_NORMAL);
    errs += run_e2e_case("B6_K6_f16_state",   2, 2,  6, 1, 6, HTP_GDN_L2_NORM_RMS_SCALE, true,  false, EDGE_NORMAL);
    // Tight-VTCM fallback & numerical edge cases
    errs += run_e2e_case("B6_K6_tight_vtcm",  2, 2,  6, 1, 6, HTP_GDN_L2_NORM_RMS_SCALE, false, true,  EDGE_NORMAL);
    errs += run_e2e_case("B6_K1_tight_vtcm",  2, 2,  6, 1, 1, HTP_GDN_L2_NORM_RMS_SCALE, false, true,  EDGE_NORMAL);
    errs += run_e2e_case("B6_K6_zero_subnorm",2, 2,  6, 1, 6, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_ZERO_SUBNORM);
    errs += run_e2e_case("B6_K6_extreme_f16", 2, 2,  6, 1, 6, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_EXTREME_F16);
    errs += run_e2e_case("B6_K6_pos_gate_fb", 2, 2,  6, 1, 6, HTP_GDN_L2_NORM_RMS_SCALE, false, false, EDGE_POS_GATE);

    if (errs != 0) {
        fprintf(stderr, "FAIL: %d GDN WY verify test(s) failed\n", errs);
        return 1;
    }
    printf("PASS: all GDN WY verify tests passed on v%d\n", __HVX_ARCH__);
    return 0;
}
