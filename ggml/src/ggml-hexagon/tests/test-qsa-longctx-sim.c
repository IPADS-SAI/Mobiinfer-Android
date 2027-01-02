// Multi-arch Hexagon simulator (v73 / v79 / v81 --timing) numerical parity,
// OOB/negative bounds guard, and pcycle benchmark for Qwen4 long-context QSA kernels:
//   Part A: op_lightning_indexer (HVX + HMX) — UNIT_WEIGHTS|MASK_F32 (0, 1e9, -inf),
//           UNIT_WEIGHTS|NO_MASK, tree_dirty (multi-stream), and legacy flags==0 regression.
//   Part B: op_get_rows (HTP_GET_ROWS_KERNEL_MEAN_POOL) — F32 / F16 / Q8_0 k_all,
//           r=4/8/16, multi-stream, OOB index guard, pcycle speedup vs unfused chain.
//   Part C: op_get_rows (HTP_GET_ROWS_KERNEL_EXPAND_ADD) — F16 & F32 mask with -inf/1e9,
//           score containing -inf/1e9, shared-score & parallel-rows modes, non-multiple n_kv,
//           OOB index guard, pcycle speedup vs unfused transpose+get_rows+transpose+cast+add.

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "get-rows-ops.h"
#include "lightning-indexer-ops.h"

extern int op_lightning_indexer(struct htp_ops_context * octx);
extern int op_get_rows(struct htp_ops_context * octx);

static uint8_t * g_vtcm = NULL;
static uint8_t   g_vtcm_cached[2u * 1024u * 1024u] __attribute__((aligned(4096)));
static dma_queue g_dma[8];
static struct htp_thread_trace g_trace[8];
static struct htp_context g_ctx;

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);           \
            g_failures++;                                                                   \
        }                                                                                   \
    } while (0)

static void dma_reset_all(void) {
    for (uint32_t i = 0; i < 8; ++i) {
        g_dma[i].head = 0;
        g_dma[i].tail = 0;
    }
}

static void dma_check_balanced(const char * label) {
    for (uint32_t i = 0; i < 8; ++i) {
        if (g_dma[i].head != g_dma[i].tail) {
            printf("FAIL [dma_fifo %s]: worker %u exited with unbalanced DMA queue (head=%u tail=%u)\n",
                   label, (unsigned) i, (unsigned) g_dma[i].head, (unsigned) g_dma[i].tail);
            g_failures++;
        }
    }
}

void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    for (unsigned int i = 0; i < n_workers; ++i) {
        htp_thread_t th = { &g_dma[i], &g_trace[i] };
        fn(&th, n_workers, i, data);
    }
}

typedef struct {
    const __fp16 *  qw;
    const __fp16 *  gw;
    const uint8_t * sc;
    uint32_t        rt0;
    uint32_t        n_rt;
} sim_lid_hmx_job_seg_t;

typedef struct {
    sim_lid_hmx_job_seg_t seg[HTP_LID_HMX_MAX_QSETS];
    uint32_t              n_seg;
    const __fp16 *        k_t;
    const uint8_t *       sc_id;
    __fp16 *              s;
    __fp16 *              o;
    uint32_t              n_ch;
    uint32_t              n_u;
    uint32_t              n_dot;
    uint32_t              n_head;
    uint32_t              n_sg;
} sim_lid_hmx_job_t;

static void sim_hmx_tile_mm(
    const __fp16 * a_tiles, const __fp16 * b_tiles, uint32_t n_k,
    const uint8_t * sc_bytes, bool relu_pos, __fp16 * out_tile) {
    float sc[32];
    const __fp16 * sc_h = (const __fp16 *) sc_bytes;
    for (uint32_t c = 0; c < 32; ++c) {
        sc[c] = (float) sc_h[2 * c];
    }
    float acc[32][32];
    memset(acc, 0, sizeof(acc));
    float af[32][32];
    float bf[32][32];
    for (uint32_t kt = 0; kt < n_k; ++kt) {
        const __fp16 * at = a_tiles + (size_t) kt * 1024u;
        const __fp16 * bt = b_tiles + (size_t) kt * 1024u;
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t rp = (r >> 1) * 64u + (r & 1u);
            for (uint32_t k = 0; k < 32; ++k) {
                af[r][k] = (float) at[rp + k * 2u];
                bf[r][k] = (float) bt[rp + k * 2u];
            }
        }
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t k = 0; k < 32; ++k) {
                const float av = af[r][k];
                if (av == 0.0f) continue;
                for (uint32_t c = 0; c < 32; ++c) {
                    acc[r][c] += av * bf[k][c];
                }
            }
        }
    }
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t rp = (r >> 1) * 64u + (r & 1u);
        for (uint32_t c = 0; c < 32; ++c) {
            float v = acc[r][c];
            if (relu_pos && v < 0.0f) v = 0.0f;
            out_tile[rp + c * 2u] = (__fp16) (v * sc[c]);
        }
    }
}

void hmx_queue_push(hmx_queue_t q, hmx_queue_desc_t d) {
    (void) q;
    // Standalone hexagon-sim lacks QURT VTCM MMU mapping for HMX mxmem instructions;
    // emulate lid_hmx_worker over the REAL HVX-produced HMX tiles so 100% of
    // lid_hmx_qprep / lid_hmx_q_scg / lid_hmx_prep_k / lid_hmx_extract is verified end-to-end.
    const sim_lid_hmx_job_t * job = (const sim_lid_hmx_job_t *) d.data;
    const size_t dot_stride = (size_t) job->n_dot * 1024u;
    const size_t s_stride   = (size_t) job->n_sg  * 1024u;
    const uint32_t nh       = job->n_head;

    for (uint32_t i = 0; i < job->n_seg; ++i) {
        const sim_lid_hmx_job_seg_t * sg   = &job->seg[i];
        const uint32_t                n_rt = sg->n_rt;
        const __fp16 *                kt   = job->k_t + (size_t) sg->rt0 * dot_stride;
        __fp16 *                      ot   = job->o   + (size_t) sg->rt0 * job->n_u * 1024u;

        for (uint32_t u = 0; u < job->n_u; ++u) {
            const uint32_t j0 = u * nh;
            const uint32_t j1 = MIN(j0 + nh, job->n_ch);
            for (uint32_t c = j0; c < j1; ++c) {
                const __fp16 * qw = sg->qw + (size_t) c * dot_stride;
                __fp16 *       st = job->s + (size_t) (c - j0) * 1024u;
                for (uint32_t rt = 0; rt < n_rt; ++rt) {
                    sim_hmx_tile_mm(kt + (size_t) rt * dot_stride, qw, job->n_dot,
                                    sg->sc + (size_t) c * 256u, true, st + (size_t) rt * s_stride);
                }
            }
            for (uint32_t rt = 0; rt < n_rt; ++rt) {
                sim_hmx_tile_mm(job->s + (size_t) rt * s_stride, sg->gw + (size_t) j0 * 1024u, j1 - j0,
                                job->sc_id, false, ot + ((size_t) rt * job->n_u + u) * 1024u);
            }
        }
    }
}

void hmx_queue_pop(hmx_queue_t q) {
    (void) q;
}

static uint32_t g_rng = 0x12345678u;
static float rand_f32(float lo, float hi) {
    g_rng = g_rng * 1664525u + 1013904223u;
    float u = (float) ((g_rng >> 8) & 0x00FFFFFFu) / (float) 0x01000000u;
    return lo + u * (hi - lo);
}

static uint32_t f32_ulp_diff(float a, float b) {
    if (a == b) return 0u;
    if (isnan(a) && isnan(b)) return 0u;
    if (isinf(a) && isinf(b) && (signbit(a) == signbit(b))) return 0u;
    if (isnan(a) || isnan(b) || isinf(a) || isinf(b)) return 0xFFFFFFFFu;
    int32_t ia, ib;
    memcpy(&ia, &a, sizeof(ia));
    memcpy(&ib, &b, sizeof(ib));
    if (ia < 0) ia = (int32_t) (0x80000000u - (uint32_t) ia);
    if (ib < 0) ib = (int32_t) (0x80000000u - (uint32_t) ib);
    int64_t d = (int64_t) ia - (int64_t) ib;
    return (uint32_t) (d < 0 ? -d : d);
}

static void init_ctx(uint32_t n_hvx, bool use_hw_vtcm) {
    if (use_hw_vtcm) {
        if (g_vtcm == NULL) {
            const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
            const uint32_t vtcm_va = (uint32_t) vtcm_pa;
            add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
            g_vtcm = (uint8_t *) (uintptr_t) vtcm_va;
        }
        g_ctx.vtcm_base = g_vtcm;
        g_ctx.vtcm_size = 4u * 1024u * 1024u;
    } else {
        g_ctx.vtcm_base = g_vtcm_cached;
        g_ctx.vtcm_size = sizeof(g_vtcm_cached);
    }
    g_ctx.n_hvx      = n_hvx;
    g_ctx.n_hvx_div  = init_fastdiv_values(n_hvx);
    g_ctx.mdev.count = 0;
    g_ctx.mdev.idx   = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        g_dma[i].head = 0;
        g_dma[i].tail = 0;
        g_ctx.dma[i]  = &g_dma[i];
    }
}

static struct htp_tensor make_tensor(void * data, uint32_t type, uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3,
                                     uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    struct htp_tensor t;
    memset(&t, 0, sizeof(t));
    t.data  = (uint64_t) (uintptr_t) data;
    t.type  = type;
    t.ne[0] = n0; t.ne[1] = n1; t.ne[2] = n2; t.ne[3] = n3;
    t.nb[0] = b0; t.nb[1] = b1; t.nb[2] = b2; t.nb[3] = b3;
    t.size  = (uint32_t) ((uint64_t) n3 * b3);
    return t;
}

// ===========================================================================
// Part A: HTP_OP_LIGHTNING_INDEXER (HVX + HMX) parity + timing
// ===========================================================================
static void ref_lightning_indexer(
    const float * q, const float * k, const float * w, const float * m_f32, const __fp16 * m_f16,
    float * dst, uint32_t D, uint32_t n_head, uint32_t n_kv, uint32_t n_tok, uint32_t n_stream,
    uint8_t flags) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t t = 0; t < n_tok; ++t) {
            for (uint32_t kv = 0; kv < n_kv; ++kv) {
                const float * k_row = k + ((size_t) s * n_kv + kv) * D;
                float acc = 0.0f;
                for (uint32_t h = 0; h < n_head; ++h) {
                    const float * q_row = q + (((size_t) s * n_tok + t) * n_head + h) * D;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < D; ++d) {
                        dot += q_row[d] * k_row[d];
                    }
                    float r = dot > 0.0f ? dot : 0.0f;
                    float wh = (flags & HTP_LID_FLAG_UNIT_WEIGHTS) ? 1.0f : w[((size_t) s * n_tok + t) * n_head + h];
                    acc += r * wh;
                }
                if ((flags & HTP_LID_FLAG_NO_MASK) == 0) {
                    const size_t midx = ((size_t) s * n_tok + t) * n_kv + kv;
                    float mv = (flags & HTP_LID_FLAG_MASK_F32) ? m_f32[midx] : (float) m_f16[midx];
                    acc += mv;
                }
                dst[((size_t) s * n_tok + t) * n_kv + kv] = acc;
            }
        }
    }
}

static void run_lid_case(const char * label, uint32_t D, uint32_t n_head, uint32_t n_kv, uint32_t n_tok, uint32_t n_stream,
                         uint8_t flags, uint8_t kernel_type) {
    const size_t q_n = (size_t) D * n_head * n_tok * n_stream;
    const size_t k_n = (size_t) D * n_kv * n_stream;
    const size_t w_n = (size_t) n_head * n_tok * n_stream;
    const size_t o_n = (size_t) n_kv * n_tok * n_stream;

    float *  q   = (float *)  aligned_alloc(128, ((q_n * 4 + 127) & ~127u));
    float *  k   = (float *)  aligned_alloc(128, ((k_n * 4 + 127) & ~127u));
    float *  w   = (float *)  aligned_alloc(128, ((w_n * 4 + 127) & ~127u));
    float *  m32 = (float *)  aligned_alloc(128, ((o_n * 4 + 127) & ~127u));
    __fp16 * m16 = (__fp16 *) aligned_alloc(128, ((o_n * 2 + 127) & ~127u));
    float *  out = (float *)  aligned_alloc(128, ((o_n * 4 + 127) & ~127u));
    float *  ref = (float *)  aligned_alloc(128, ((o_n * 4 + 127) & ~127u));

    // Exact FP16-representable F32 values isolate true kernel arithmetic from F32->F16 tie rounding
    for (size_t i = 0; i < q_n; ++i) q[i] = (float) (__fp16) rand_f32(-0.5f, 0.5f);
    for (size_t i = 0; i < k_n; ++i) k[i] = (float) (__fp16) rand_f32(-0.5f, 0.5f);
    for (size_t i = 0; i < w_n; ++i) w[i] = (float) (__fp16) rand_f32(-0.5f, 1.5f);
    for (size_t i = 0; i < o_n; ++i) {
        if ((i % 17u) == 3u) {
            m32[i] = -INFINITY;
            m16[i] = (__fp16) (-INFINITY);
        } else if ((i % 23u) == 5u) {
            m32[i] = 1e9f; // Qwen4 tail_start finite boost (overflows FP16 -> must stay F32!)
            m16[i] = (__fp16) 0.0f;
        } else {
            m32[i] = 0.0f;
            m16[i] = (__fp16) 0.0f;
        }
    }
    memset(out, 0, o_n * sizeof(float));

    struct htp_tensor tq = make_tensor(q, HTP_TYPE_F32, D, n_head, n_tok, n_stream,
                                       4, D * 4, D * n_head * 4, D * n_head * n_tok * 4);
    struct htp_tensor tk = make_tensor(k, HTP_TYPE_F32, D, 1, n_kv, n_stream,
                                       4, D * 4, D * 4, D * n_kv * 4);
    struct htp_tensor tw = make_tensor(w, HTP_TYPE_F32, n_head, n_tok, 1, n_stream,
                                       4, n_head * 4, n_head * n_tok * 4, n_head * n_tok * 4);
    const uint32_t m_type = (flags & HTP_LID_FLAG_MASK_F32) ? HTP_TYPE_F32 : HTP_TYPE_F16;
    const uint32_t m_es   = (flags & HTP_LID_FLAG_MASK_F32) ? 4u : 2u;
    void *         m_ptr  = (flags & HTP_LID_FLAG_MASK_F32) ? (void *) m32 : (void *) m16;
    struct htp_tensor tm  = make_tensor(m_ptr, m_type, n_kv, n_tok, 1, n_stream,
                                        m_es, n_kv * m_es, n_kv * n_tok * m_es, n_kv * n_tok * m_es);
    struct htp_tensor td  = make_tensor(out, HTP_TYPE_F32, n_kv, n_tok, 1, n_stream,
                                        4, n_kv * 4, n_kv * n_tok * 4, n_kv * n_tok * 4);

    struct htp_lid_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type = kernel_type;
    kp.flags       = flags;
    kp.k_row_size  = D * 4;
    kp.div_n_head  = init_fastdiv_values(n_head);
    kp.div_m_ne3   = init_fastdiv_values((flags & HTP_LID_FLAG_NO_MASK) ? 1u : n_stream);

    if (kernel_type == HTP_LID_KERNEL_HMX) {
        const uint32_t n_hvx   = 4;
        const uint32_t n_tok_t = n_tok;
        const uint32_t n_qsets = n_stream <= HTP_LID_HMX_MAX_QSETS ? n_stream : HTP_LID_HMX_MAX_QSETS;
        const uint32_t kv_seg  = hex_round_up(n_kv, 64);
        const uint32_t bc      = 64;
        const uint32_t n_ch    = (n_tok_t * n_head + 31) / 32;
        kp.n_hvx         = n_hvx;
        kp.n_tokens_tile = n_tok_t;
        kp.kv_block      = bc;
        kp.n_qsets       = n_qsets;
        kp.n_qbuf        = 1;
        kp.kv_seg        = kv_seg;
        kp.n_tt          = 1;
        kp.n_kv_blocks   = (n_qsets * kv_seg + bc - 1) / bc;
        kp.vtcm_size     = (uint32_t) htp_lid_hmx_compute_vtcm_usage_ex(D, n_head, n_tok_t, bc, n_qsets, n_hvx, D * 4, flags);
        kp.div_kv_seg    = init_fastdiv_values(kv_seg);
        kp.div_n_tt      = init_fastdiv_values(1);
        kp.div_n_ch      = init_fastdiv_values(n_ch);
    } else {
        const uint32_t n_blk = (n_kv + HTP_LID_KV_BLOCK - 1) / HTP_LID_KV_BLOCK;
        const uint32_t n_hvx = n_blk < 4 ? n_blk : 4;
        kp.n_hvx          = n_hvx;
        kp.n_tokens_tile  = n_tok;
        kp.n_kv_blocks    = n_blk;
        kp.blocks_per_hvx = (n_blk + n_hvx - 1) / n_hvx;
        kp.kv_block       = HTP_LID_KV_BLOCK;
        kp.n_qsets        = 1;
        kp.n_qbuf         = 1;
        kp.vtcm_size      = (uint32_t) htp_lid_compute_vtcm_usage_ex(D, n_head, n_tok, n_hvx, D * 4, flags);
    }

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &g_ctx;
    octx.src[0] = &tq;
    octx.src[1] = &tk;
    if (flags & HTP_LID_FLAG_UNIT_WEIGHTS) {
        if ((flags & HTP_LID_FLAG_NO_MASK) == 0) {
            octx.src[2] = &tm;
        }
    } else {
        octx.src[2] = &tw;
        if ((flags & HTP_LID_FLAG_NO_MASK) == 0) {
            octx.src[3] = &tm;
        }
    }
    octx.dst = &td;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    dma_reset_all();
    uint64_t t0 = hexagon_sim_read_pcycles();
    int rc = op_lightning_indexer(&octx);
    uint64_t cyc_fused = hexagon_sim_read_pcycles() - t0;
    CHECK(rc == HTP_STATUS_OK, "%s: op_lightning_indexer returned %d", label, rc);
    dma_check_balanced(label);

    uint64_t t1 = hexagon_sim_read_pcycles();
    ref_lightning_indexer(q, k, w, m32, m16, ref, D, n_head, n_kv, n_tok, n_stream, flags);
    uint64_t cyc_ref = hexagon_sim_read_pcycles() - t1;

    float max_rel = 0.0f;
    float max_abs_finite = 0.0f;
    uint32_t inf_mismatch = 0;
    uint32_t boost_mismatch = 0;
    for (size_t i = 0; i < o_n; ++i) {
        if (isinf(ref[i])) {
            if (!(isinf(out[i]) && signbit(out[i]) == signbit(ref[i]))) {
                inf_mismatch++;
            }
            continue;
        }
        float diff  = fabsf(out[i] - ref[i]);
        float denom = fabsf(ref[i]) > 1.0f ? fabsf(ref[i]) : 1.0f;
        float rel   = diff / denom;
        if (ref[i] > 1e8f) {
            if (rel > 1e-5f) boost_mismatch++;
        } else if (diff > max_abs_finite) {
            max_abs_finite = diff;
        }
        if (rel > max_rel) max_rel = rel;
    }

    // HVX does F16xF16->F32 dot + F32 relu/sum/bias (<= 1e-5 relative);
    // HMX stores S and O in FP16 before F32 bias add (<= 5e-3 relative).
    const float tol_rel = (kernel_type == HTP_LID_KERNEL_HMX) ? 5e-3f : 1e-5f;
    printf("PartA [%s]: pcycles=%llu (scalar_ref=%llu, %.1fx) max_abs=%.6g max_rel=%.6g inf_err=%u boost_err=%u\n",
           label, (unsigned long long) cyc_fused, (unsigned long long) cyc_ref,
           (double) cyc_ref / (double) (cyc_fused ? cyc_fused : 1),
           max_abs_finite, max_rel, (unsigned) inf_mismatch, (unsigned) boost_mismatch);

    CHECK(inf_mismatch == 0u, "%s: -inf mismatch count=%u", label, (unsigned) inf_mismatch);
    CHECK(boost_mismatch == 0u, "%s: 1e9 tail-boost mismatch count=%u", label, (unsigned) boost_mismatch);
    CHECK(max_rel <= tol_rel, "%s: max_rel=%.6g > tol=%.6g", label, max_rel, tol_rel);

    free(q); free(k); free(w); free(m32); free(m16); free(out); free(ref);
}

// ===========================================================================
// Part B: HTP_GET_ROWS_KERNEL_MEAN_POOL (F32 / F16 / Q8_0 / TQ4_0 / TQ3_0 + OOB & alignment guards)
// ===========================================================================
static const uint16_t k_tq4_lut[16] = {
    0x301du, 0x3638u, 0x3943u, 0x3b8cu, 0x3d08u, 0x3e7au, 0x4024u, 0x4178u,
    0xb01du, 0xb638u, 0xb943u, 0xbb8cu, 0xbd08u, 0xbe7au, 0xc024u, 0xc178u,
};

static const uint16_t k_tq3_lut[8] = {
    0x33d8u, 0x3a0du, 0x3d60u, 0x404eu,
    0xb3d8u, 0xba0du, 0xbd60u, 0xc04eu,
};

static void run_mean_pool_case(const char * label, uint32_t k_type, uint32_t D, uint32_t n_kv,
                               uint32_t r, uint32_t n_blocks, uint32_t n_stream) {
    const uint32_t total_blocks = n_blocks * n_stream;
    const uint32_t total_idx    = r * total_blocks;
    const size_t   row_bytes    = htp_tensor_get_row_size(k_type, D);
    const size_t   k_bytes      = row_bytes * n_kv * n_stream;

    uint8_t * k_raw = (uint8_t *) aligned_alloc(128, ((k_bytes + 127) & ~127u));
    float *   k_f32 = (float *)   aligned_alloc(128, (((size_t) D * n_kv * n_stream * 4 + 127) & ~127u));
    int32_t * idxs  = (int32_t *) aligned_alloc(128, (((size_t) total_idx * 4 + 127) & ~127u));
    float *   out   = (float *)   aligned_alloc(128, (((size_t) D * total_blocks * 4 + 127) & ~127u));
    float *   ref   = (float *)   aligned_alloc(128, (((size_t) D * total_blocks * 4 + 127) & ~127u));

    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t row = 0; row < n_kv; ++row) {
            const size_t row_idx = (size_t) s * n_kv + row;
            float * rf = k_f32 + row_idx * D;
            if (k_type == HTP_TYPE_F32) {
                float * dst_r = (float *) (k_raw + row_idx * row_bytes);
                for (uint32_t d = 0; d < D; ++d) {
                    dst_r[d] = rand_f32(-2.0f, 2.0f);
                    rf[d]    = dst_r[d];
                }
            } else if (k_type == HTP_TYPE_F16) {
                __fp16 * dst_r = (__fp16 *) (k_raw + row_idx * row_bytes);
                for (uint32_t d = 0; d < D; ++d) {
                    dst_r[d] = (__fp16) rand_f32(-2.0f, 2.0f);
                    rf[d]    = (float) dst_r[d];
                }
            } else if (k_type == HTP_TYPE_Q8_0) {
                block_q8_0 * blks = (block_q8_0 *) (k_raw + row_idx * row_bytes);
                const uint32_t nb = D / QK8_0;
                for (uint32_t b = 0; b < nb; ++b) {
                    __fp16 sc = (__fp16) rand_f32(0.01f, 0.2f);
                    memcpy(&blks[b].d, &sc, sizeof(sc));
                    for (uint32_t q = 0; q < QK8_0; ++q) {
                        int8_t v = (int8_t) ((int32_t) ((g_rng = g_rng * 1664525u + 1013904223u) >> 24) - 128);
                        blks[b].qs[q] = v;
                        rf[b * QK8_0 + q] = (float) sc * (float) v;
                    }
                }
            } else if (k_type == HTP_TYPE_TQ4_0) {
                block_tq4_0 * blks = (block_tq4_0 *) (k_raw + row_idx * row_bytes);
                const uint32_t nb = D / QK_TQ4_0;
                for (uint32_t b = 0; b < nb; ++b) {
                    __fp16 sc = (__fp16) rand_f32(0.05f, 0.5f);
                    memcpy(&blks[b].d, &sc, sizeof(sc));
                    for (uint32_t j = 0; j < 64u; ++j) {
                        g_rng = g_rng * 1664525u + 1013904223u;
                        const uint8_t q = (uint8_t) (g_rng >> 24);
                        blks[b].qs[j] = q;
                        union { __fp16 h; uint16_t u; } c0 = { .u = k_tq4_lut[q & 0x0Fu] };
                        union { __fp16 h; uint16_t u; } c1 = { .u = k_tq4_lut[q >> 4] };
                        rf[b * 128u + j]       = (float) c0.h * (float) sc;
                        rf[b * 128u + j + 64u] = (float) c1.h * (float) sc;
                    }
                }
            } else if (k_type == HTP_TYPE_TQ3_0) {
                block_tq3_0 * blks = (block_tq3_0 *) (k_raw + row_idx * row_bytes);
                const uint32_t nb = D / QK_TQ3_0;
                for (uint32_t b = 0; b < nb; ++b) {
                    __fp16 sc = (__fp16) rand_f32(0.05f, 0.5f);
                    memcpy(&blks[b].d, &sc, sizeof(sc));
                    for (uint32_t j = 0; j < 16u; ++j) {
                        g_rng = g_rng * 1664525u + 1013904223u;
                        blks[b].hi1[j] = (uint8_t) (g_rng >> 24);
                    }
                    for (uint32_t j = 0; j < 32u; ++j) {
                        g_rng = g_rng * 1664525u + 1013904223u;
                        const uint8_t q = (uint8_t) (g_rng >> 24);
                        blks[b].lo2[j] = q;
                        const uint32_t b0 = 2u * j, b1 = 2u * j + 1u;
                        const uint32_t b2 = 2u * (j + 32u), b3 = 2u * (j + 32u) + 1u;
                        const uint8_t s0 = (blks[b].hi1[b0 >> 3] >> (b0 & 7u)) & 1u;
                        const uint8_t s1 = (blks[b].hi1[b1 >> 3] >> (b1 & 7u)) & 1u;
                        const uint8_t s2 = (blks[b].hi1[b2 >> 3] >> (b2 & 7u)) & 1u;
                        const uint8_t s3 = (blks[b].hi1[b3 >> 3] >> (b3 & 7u)) & 1u;
                        union { __fp16 h; uint16_t u; } c0 = { .u = k_tq3_lut[(q & 3u) | (s0 << 2)] };
                        union { __fp16 h; uint16_t u; } c1 = { .u = k_tq3_lut[((q >> 2) & 3u) | (s1 << 2)] };
                        union { __fp16 h; uint16_t u; } c2 = { .u = k_tq3_lut[((q >> 4) & 3u) | (s2 << 2)] };
                        union { __fp16 h; uint16_t u; } c3 = { .u = k_tq3_lut[((q >> 6) & 3u) | (s3 << 2)] };
                        rf[b * 128u + j]       = (float) c0.h * (float) sc;
                        rf[b * 128u + j + 64u] = (float) c1.h * (float) sc;
                        rf[b * 128u + j + 32u] = (float) c2.h * (float) sc;
                        rf[b * 128u + j + 96u] = (float) c3.h * (float) sc;
                    }
                }
            }
        }
    }

    for (uint32_t i = 0; i < total_idx; ++i) {
        g_rng = g_rng * 1664525u + 1013904223u;
        idxs[i] = (int32_t) ((g_rng >> 8) % n_kv);
    }
    memset(out, 0, (size_t) D * total_blocks * sizeof(float));

    const float scale = 1.0f / (float) r;
    const uint32_t k_nb0 = (k_type == HTP_TYPE_Q8_0)  ? (uint32_t) sizeof(block_q8_0) :
                           (k_type == HTP_TYPE_TQ4_0) ? (uint32_t) sizeof(block_tq4_0) :
                           (k_type == HTP_TYPE_TQ3_0) ? (uint32_t) sizeof(block_tq3_0) :
                           (k_type == HTP_TYPE_F16)   ? 2u : 4u;
    struct htp_tensor ts0 = make_tensor(k_raw, k_type, D, n_kv, n_stream, 1, k_nb0,
                                        (uint32_t) row_bytes, (uint32_t) (row_bytes * n_kv), (uint32_t) k_bytes);
    struct htp_tensor ts1 = make_tensor(idxs, HTP_TYPE_I32, r * n_blocks, n_stream, 1, 1,
                                        4, r * n_blocks * 4, total_idx * 4, total_idx * 4);
    struct htp_tensor td  = make_tensor(out, HTP_TYPE_F32, D, n_blocks, n_stream, 1,
                                        4, D * 4, D * n_blocks * 4, D * total_blocks * 4);

    struct htp_get_rows_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type = HTP_GET_ROWS_KERNEL_MEAN_POOL;
    kp.n_hvx       = total_blocks < 4 ? total_blocks : 4;
    kp.total_tasks = total_blocks;
    kp.div_ne10    = init_fastdiv_values(n_blocks);
    kp.div_ne02    = init_fastdiv_values(n_stream);
    kp.pool_ratio  = r;
    kp.pool_scale  = scale;

    struct htp_get_rows_mean_pool_vtcm_layout mpL;
    htp_get_rows_mean_pool_vtcm_layout_build(&mpL, k_type, D, r, HTP_TYPE_I32, kp.n_hvx);
    kp.vtcm_size = (uint32_t) mpL.total_bytes;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &g_ctx;
    octx.src[0] = &ts0;
    octx.src[1] = &ts1;
    octx.dst    = &td;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    dma_reset_all();
    uint64_t t0 = hexagon_sim_read_pcycles();
    int rc = op_get_rows(&octx);
    uint64_t cyc_fused = hexagon_sim_read_pcycles() - t0;
    CHECK(rc == HTP_STATUS_OK, "%s: op_get_rows(MEAN_POOL) returned %d", label, rc);
    dma_check_balanced(label);

    // Unfused reference (materializing intermediate rows + r slices + adds + scale)
    float * tmp_members = (float *) aligned_alloc(128, (((size_t) D * total_idx * 4 + 127) & ~127u));
    uint64_t t1 = hexagon_sim_read_pcycles();
    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t b = 0; b < n_blocks; ++b) {
            for (uint32_t m = 0; m < r; ++m) {
                uint32_t rid = (uint32_t) idxs[(s * n_blocks + b) * r + m];
                memcpy(tmp_members + ((size_t) (s * n_blocks + b) * r + m) * D,
                       k_f32 + ((size_t) s * n_kv + rid) * D, D * sizeof(float));
            }
        }
    }
    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t b = 0; b < n_blocks; ++b) {
            float * dst_r = ref + ((size_t) s * n_blocks + b) * D;
            const float * m0 = tmp_members + ((size_t) (s * n_blocks + b) * r) * D;
            memcpy(dst_r, m0, D * sizeof(float));
            for (uint32_t m = 1; m < r; ++m) {
                const float * mm = tmp_members + ((size_t) (s * n_blocks + b) * r + m) * D;
                for (uint32_t d = 0; d < D; ++d) dst_r[d] += mm[d];
            }
            for (uint32_t d = 0; d < D; ++d) dst_r[d] *= scale;
        }
    }
    uint64_t cyc_unfused = hexagon_sim_read_pcycles() - t1;
    free(tmp_members);

    float max_abs = 0.0f;
    uint32_t max_ulp = 0;
    for (size_t i = 0; i < (size_t) D * total_blocks; ++i) {
        float diff = fabsf(out[i] - ref[i]);
        if (diff > max_abs) max_abs = diff;
        uint32_t u = f32_ulp_diff(out[i], ref[i]);
        if (u > max_ulp) max_ulp = u;
    }

    printf("PartB [%s]: pcycles=%llu (unfused=%llu, %.2fx) max_abs=%.6g max_ulp=%u vtcm=%uB\n",
           label, (unsigned long long) cyc_fused, (unsigned long long) cyc_unfused,
           (double) cyc_unfused / (double) (cyc_fused ? cyc_fused : 1),
           max_abs, (unsigned) max_ulp, (unsigned) kp.vtcm_size);
    const float tol = (k_type == HTP_TYPE_TQ4_0 || k_type == HTP_TYPE_TQ3_0) ? 1e-3f : 1e-5f;
    CHECK(max_abs <= tol, "%s: max_abs=%.6g > %.6g", label, max_abs, tol);

    // Negative OOB guard test
    idxs[total_idx / 2] = (int32_t) n_kv;
    int rc_oob = op_get_rows(&octx);
    CHECK(rc_oob == HTP_STATUS_INVAL_PARAMS, "%s: OOB guard expected INVAL_PARAMS, got %d", label, rc_oob);

    free(k_raw); free(k_f32); free(idxs); free(out); free(ref);
}

static void run_mean_pool_unaligned_guard_case(const char * label, uint32_t k_type, uint32_t D) {
    const uint32_t n_kv     = 16u;
    const uint32_t r        = 4u;
    const uint32_t n_blocks = 4u;
    const uint32_t row_nb1  = 4096u;

    uint8_t * k_raw = (uint8_t *) aligned_alloc(128, (size_t) row_nb1 * n_kv);
    int32_t * idxs  = (int32_t *) aligned_alloc(128, 256u);
    float *   out   = (float *)   aligned_alloc(128, (((size_t) D * n_blocks * 4u + 127u) & ~127u));
    memset(k_raw, 0, (size_t) row_nb1 * n_kv);
    memset(idxs, 0, 256u);
    memset(out, 0, (size_t) D * n_blocks * sizeof(float));

    struct htp_tensor ts0 = make_tensor(k_raw, k_type, D, n_kv, 1, 1,
                                        4u, row_nb1, row_nb1 * n_kv, row_nb1 * n_kv);
    struct htp_tensor ts1 = make_tensor(idxs, HTP_TYPE_I32, r * n_blocks, 1, 1, 1,
                                        4u, r * n_blocks * 4u, r * n_blocks * 4u, r * n_blocks * 4u);
    struct htp_tensor td  = make_tensor(out, HTP_TYPE_F32, D, n_blocks, 1, 1,
                                        4u, D * 4u, D * n_blocks * 4u, D * n_blocks * 4u);

    struct htp_get_rows_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type = HTP_GET_ROWS_KERNEL_MEAN_POOL;
    kp.n_hvx       = 2u;
    kp.total_tasks = n_blocks;
    kp.vtcm_size   = 65536u;
    kp.div_ne10    = init_fastdiv_values(n_blocks);
    kp.div_ne02    = init_fastdiv_values(1u);
    kp.pool_ratio  = r;
    kp.pool_scale  = 1.0f / (float) r;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &g_ctx;
    octx.src[0] = &ts0;
    octx.src[1] = &ts1;
    octx.dst    = &td;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    dma_reset_all();
    const int rc = op_get_rows(&octx);
    CHECK(rc == HTP_STATUS_NO_SUPPORT, "%s: expected NO_SUPPORT, got %d", label, rc);
    dma_check_balanced(label);

    free(k_raw); free(idxs); free(out);
}

// ===========================================================================
// Part C: HTP_GET_ROWS_KERNEL_EXPAND_ADD (F16/F32 mask, -inf/1e9, shared & par_rows, OOB)
// ===========================================================================
static void run_expand_add_case(const char * label, uint32_t mask_type, uint32_t n_blk, uint32_t n_kv,
                                uint32_t n_tps, uint32_t n_stream, uint32_t parallel_rows) {
    const size_t score_n = (size_t) n_blk * n_tps * n_stream;
    const size_t cblk_n  = (size_t) n_kv * n_stream;
    const size_t dst_n   = (size_t) n_kv * n_tps * n_stream;

    float *   score = (float *)   aligned_alloc(128, ((score_n * 4 + 127) & ~127u));
    int32_t * cblk  = (int32_t *) aligned_alloc(128, ((cblk_n * 4 + 127) & ~127u));
    float *   m32   = (float *)   aligned_alloc(128, ((dst_n * 4 + 127) & ~127u));
    __fp16 *  m16   = (__fp16 *)  aligned_alloc(128, ((dst_n * 2 + 127) & ~127u));
    float *   out   = (float *)   aligned_alloc(128, ((dst_n * 4 + 127) & ~127u));
    float *   ref   = (float *)   aligned_alloc(128, ((dst_n * 4 + 127) & ~127u));

    for (size_t i = 0; i < score_n; ++i) {
        if ((i % 19u) == 2u) score[i] = -INFINITY; // unpooled block
        else if ((i % 29u) == 7u) score[i] = 1e9f; // tail block boost
        else score[i] = rand_f32(-50.0f, 50.0f);
    }
    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t j = 0; j < n_kv; ++j) {
            cblk[s * n_kv + j] = (int32_t) ((j / 4u) % n_blk);
        }
    }
    for (size_t i = 0; i < dst_n; ++i) {
        if ((i % 13u) == 4u) {
            m32[i] = -INFINITY;
            m16[i] = (__fp16) (-INFINITY);
        } else if ((i % 31u) == 9u) {
            m32[i] = 1e9f;
            m16[i] = (__fp16) (-0.25f);
        } else {
            m32[i] = 0.0f;
            m16[i] = (__fp16) 0.0f;
        }
    }
    memset(out, 0, dst_n * sizeof(float));

    const uint32_t m_es = (mask_type == HTP_TYPE_F16) ? 2u : 4u;
    void * m_ptr = (mask_type == HTP_TYPE_F16) ? (void *) m16 : (void *) m32;

    struct htp_tensor ts0 = make_tensor(score, HTP_TYPE_F32, n_blk, n_tps, n_stream, 1,
                                        4, n_blk * 4, n_blk * n_tps * 4, n_blk * n_tps * n_stream * 4);
    struct htp_tensor ts1 = make_tensor(cblk, HTP_TYPE_I32, n_kv, n_stream, 1, 1,
                                        4, n_kv * 4, n_kv * n_stream * 4, n_kv * n_stream * 4);
    struct htp_tensor ts2 = make_tensor(m_ptr, mask_type, n_kv, n_tps, n_stream, 1,
                                        m_es, n_kv * m_es, n_kv * n_tps * m_es, n_kv * n_tps * n_stream * m_es);
    struct htp_tensor td  = make_tensor(out, HTP_TYPE_F32, n_kv, n_tps, n_stream, 1,
                                        4, n_kv * 4, n_kv * n_tps * 4, n_kv * n_tps * n_stream * 4);

    const uint32_t n_rows   = n_tps * n_stream;
    const uint32_t chunk_el = parallel_rows ? HTP_QSA_EXPAND_CHUNK : HTP_QSA_EXPAND_CHUNK_SMALL;
    const uint32_t chunks   = (n_kv + chunk_el - 1u) / chunk_el;
    const uint32_t n_hvx    = parallel_rows ? (n_tps < 4 ? n_tps : 4) : (chunks < 4 ? chunks : 4);

    struct htp_get_rows_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type = HTP_GET_ROWS_KERNEL_EXPAND_ADD;
    kp.flags       = parallel_rows ? HTP_GET_ROWS_FLAG_EXPAND_PAR_ROWS : 0u;
    kp.n_hvx       = n_hvx;
    kp.total_tasks = n_rows;
    kp.div_ne10    = init_fastdiv_values(n_tps);
    kp.pool_ratio  = chunk_el;

    struct htp_get_rows_expand_add_vtcm_layout exL;
    htp_get_rows_expand_add_vtcm_layout_build(&exL, n_blk, n_tps, n_kv, mask_type, chunk_el, parallel_rows, n_hvx);
    kp.vtcm_size = (uint32_t) exL.total_bytes;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &g_ctx;
    octx.src[0] = &ts0;
    octx.src[1] = &ts1;
    octx.src[2] = &ts2;
    octx.dst    = &td;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    dma_reset_all();
    uint64_t t0 = hexagon_sim_read_pcycles();
    int rc = op_get_rows(&octx);
    uint64_t cyc_fused = hexagon_sim_read_pcycles() - t0;
    CHECK(rc == HTP_STATUS_OK, "%s: op_get_rows(EXPAND_ADD) returned %d", label, rc);
    dma_check_balanced(label);

    // Unfused reference: transpose score -> get_rows -> transpose back -> cast -> add
    float * score_t = (float *) aligned_alloc(128, ((score_n * 4 + 127) & ~127u));
    float * gr_tmp  = (float *) aligned_alloc(128, ((dst_n * 4 + 127) & ~127u));
    uint64_t t1 = hexagon_sim_read_pcycles();
    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t t = 0; t < n_tps; ++t) {
            for (uint32_t b = 0; b < n_blk; ++b) {
                score_t[((size_t) s * n_blk + b) * n_tps + t] = score[((size_t) s * n_tps + t) * n_blk + b];
            }
        }
        for (uint32_t j = 0; j < n_kv; ++j) {
            uint32_t b = (uint32_t) cblk[s * n_kv + j];
            memcpy(gr_tmp + ((size_t) s * n_kv + j) * n_tps,
                   score_t + ((size_t) s * n_blk + b) * n_tps, n_tps * sizeof(float));
        }
        for (uint32_t t = 0; t < n_tps; ++t) {
            for (uint32_t j = 0; j < n_kv; ++j) {
                const size_t idx = ((size_t) s * n_tps + t) * n_kv + j;
                float mv = (mask_type == HTP_TYPE_F16) ? (float) m16[idx] : m32[idx];
                ref[idx] = gr_tmp[((size_t) s * n_kv + j) * n_tps + t] + mv;
            }
        }
    }
    uint64_t cyc_unfused = hexagon_sim_read_pcycles() - t1;
    free(score_t); free(gr_tmp);

    uint32_t max_ulp = 0;
    uint32_t inf_err = 0;
    float    max_rel = 0.0f;
    for (size_t i = 0; i < dst_n; ++i) {
        if (isinf(ref[i])) {
            if (!(isinf(out[i]) && signbit(out[i]) == signbit(ref[i]))) inf_err++;
            continue;
        }
        uint32_t u = f32_ulp_diff(out[i], ref[i]);
        if (u > max_ulp) max_ulp = u;
        float diff  = fabsf(out[i] - ref[i]);
        float denom = fabsf(ref[i]) > 1.0f ? fabsf(ref[i]) : 1.0f;
        float rel   = diff / denom;
        if (rel > max_rel) max_rel = rel;
    }

    printf("PartC [%s]: pcycles=%llu (unfused=%llu, %.2fx) max_ulp=%u max_rel=%.6g inf_err=%u vtcm=%uB\n",
           label, (unsigned long long) cyc_fused, (unsigned long long) cyc_unfused,
           (double) cyc_unfused / (double) (cyc_fused ? cyc_fused : 1),
           (unsigned) max_ulp, max_rel, (unsigned) inf_err, (unsigned) kp.vtcm_size);
    CHECK(inf_err == 0u, "%s: -inf mismatch count=%u", label, (unsigned) inf_err);
#if __HVX_ARCH__ >= 79
    CHECK(max_ulp == 0u, "%s: v79+ expected 0-ULP bit-exact, got max_ulp=%u", label, (unsigned) max_ulp);
#else
    CHECK(max_rel <= 1e-5f && max_ulp <= 4u, "%s: v73 qf32 max_rel=%.6g max_ulp=%u", label, max_rel, (unsigned) max_ulp);
#endif

    // Negative OOB guard tests (upper bound AND negative index)
    const int32_t saved_idx = cblk[cblk_n / 2];
    cblk[cblk_n / 2] = (int32_t) n_blk;
    int rc_oob = op_get_rows(&octx);
    CHECK(rc_oob == HTP_STATUS_INVAL_PARAMS, "%s: OOB(>=n_blk) expected INVAL_PARAMS, got %d", label, rc_oob);
    cblk[cblk_n / 2] = -1;
    int rc_neg = op_get_rows(&octx);
    CHECK(rc_neg == HTP_STATUS_INVAL_PARAMS, "%s: OOB(<0) expected INVAL_PARAMS, got %d", label, rc_neg);
    cblk[cblk_n / 2] = saved_idx;

    free(score); free(cblk); free(m32); free(m16); free(out); free(ref);
}

// ---------------------------------------------------------------------------
// Part D: op_get_rows (HTP_GET_ROWS_KERNEL_SAMETYPE) multi-threaded VTCM-bulk
//         4-byte gather fast path (shared table ne02==1 & per-row ne02==ne11)
// ---------------------------------------------------------------------------
static void run_bulk4_get_rows_case(
        const char * label,
        int data_type,
        int idx_type,
        uint32_t ne00,
        uint32_t ne01,
        uint32_t ne02,
        uint32_t ne10,
        uint32_t ne11) {
    const uint32_t total_tasks = ne10 * ne11;
    const size_t   s0_elems    = (size_t) ne00 * ne01 * ne02;
    const size_t   dst_elems   = (size_t) ne00 * total_tasks;
    const size_t   idx_es      = (idx_type == HTP_TYPE_I64) ? sizeof(int64_t) : sizeof(int32_t);

    uint32_t * src0 = (uint32_t *) memalign(128, s0_elems * sizeof(uint32_t) + 256);
    uint8_t  * src1 = (uint8_t  *) memalign(128, (size_t) total_tasks * idx_es + 256);
    uint32_t * dst  = (uint32_t *) memalign(128, dst_elems * sizeof(uint32_t) + 256);
    uint32_t * ref  = (uint32_t *) memalign(128, dst_elems * sizeof(uint32_t) + 256);
    CHECK(src0 && src1 && dst && ref, "%s: alloc", label);
    if (!src0 || !src1 || !dst || !ref) {
        free(src0); free(src1); free(dst); free(ref);
        return;
    }

    uint32_t rng = 0x51a7b001u ^ (ne00 * 131u) ^ (ne01 * 17u) ^ (ne10 * 7u);
    for (size_t i = 0; i < s0_elems; ++i) {
        rng = rng * 1664525u + 1013904223u;
        src0[i] = (data_type == HTP_TYPE_F32) ? (rng & 0x3fffffffu) : rng;
    }
    for (uint32_t i11 = 0; i11 < ne11; ++i11) {
        for (uint32_t i10 = 0; i10 < ne10; ++i10) {
            rng = rng * 1664525u + 1013904223u;
            const uint32_t idx = rng % ne01;
            const size_t pos = (size_t) i11 * ne10 + i10;
            if (idx_type == HTP_TYPE_I64) {
                ((int64_t *) src1)[pos] = (int64_t) idx;
            } else {
                ((int32_t *) src1)[pos] = (int32_t) idx;
            }
            const uint32_t i02 = (ne02 == 1u) ? 0u : i11;
            const uint32_t * sp = src0 + ((size_t) i02 * ne01 + idx) * ne00;
            uint32_t       * dp = ref  + pos * ne00;
            for (uint32_t e = 0; e < ne00; ++e) {
                dp[e] = sp[e];
            }
        }
    }
    memset(dst, 0x5a, dst_elems * sizeof(uint32_t));

    struct htp_tensor t_s0 = { 0 };
    t_s0.data  = (dma_addr_t) (uintptr_t) src0;
    t_s0.type  = (uint32_t) data_type;
    t_s0.ne[0] = ne00; t_s0.ne[1] = ne01; t_s0.ne[2] = ne02; t_s0.ne[3] = 1;
    t_s0.nb[0] = 4;
    t_s0.nb[1] = ne00 * 4;
    t_s0.nb[2] = ne01 * t_s0.nb[1];
    t_s0.nb[3] = ne02 * t_s0.nb[2];

    struct htp_tensor t_s1 = { 0 };
    t_s1.data  = (dma_addr_t) (uintptr_t) src1;
    t_s1.type  = (uint32_t) idx_type;
    t_s1.ne[0] = ne10; t_s1.ne[1] = ne11; t_s1.ne[2] = 1; t_s1.ne[3] = 1;
    t_s1.nb[0] = (uint32_t) idx_es;
    t_s1.nb[1] = ne10 * t_s1.nb[0];
    t_s1.nb[2] = ne11 * t_s1.nb[1];
    t_s1.nb[3] = t_s1.nb[2];

    struct htp_tensor t_dst = { 0 };
    t_dst.data  = (dma_addr_t) (uintptr_t) dst;
    t_dst.type  = (uint32_t) data_type;
    t_dst.ne[0] = ne00; t_dst.ne[1] = ne10; t_dst.ne[2] = ne11; t_dst.ne[3] = 1;
    t_dst.nb[0] = 4;
    t_dst.nb[1] = ne00 * 4;
    t_dst.nb[2] = ne10 * t_dst.nb[1];
    t_dst.nb[3] = ne11 * t_dst.nb[2];

    struct htp_get_rows_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type   = HTP_GET_ROWS_KERNEL_SAMETYPE;
    kp.n_hvx         = g_ctx.n_hvx;
    kp.total_tasks   = total_tasks;
    kp.div_ne10      = init_fastdiv_values(ne10);
    kp.div_ne10_ne11 = init_fastdiv_values(total_tasks);
    kp.div_ne02      = init_fastdiv_values(ne02);
    kp.div_ne03      = init_fastdiv_values(1u);

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx           = &g_ctx;
    octx.src[0]        = &t_s0;
    octx.src[1]        = &t_s1;
    octx.dst           = &t_dst;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    octx.n_hvx         = g_ctx.n_hvx;

    dma_reset_all();
    const uint64_t t0 = hexagon_sim_read_pcycles();
    const int rc = op_get_rows(&octx);
    const uint64_t cyc = hexagon_sim_read_pcycles() - t0;
    dma_check_balanced(label);
    CHECK(rc == HTP_STATUS_OK, "%s: op_get_rows rc=%d", label, rc);

    // The per-index DDR path produces identical values. Check the transfer
    // count so these bulk gather cases cannot silently exercise that path.
    uint32_t dma_ops = 0;
    for (uint32_t i = 0; i < g_ctx.n_hvx; ++i) {
        dma_ops += g_dma[i].tail;
    }
    CHECK(dma_ops < total_tasks, "%s: %u DMAs for %u indices", label, (unsigned) dma_ops, (unsigned) total_tasks);

    uint32_t mism = 0;
    for (size_t i = 0; i < dst_elems; ++i) {
        if (dst[i] != ref[i]) {
            mism++;
        }
    }
    printf("PartD [%s]: pcycles=%llu mism=%u/%zu\n",
           label, (unsigned long long) cyc, (unsigned) mism, dst_elems);
    CHECK(mism == 0u, "%s: 0-ULP bit-exact mismatch=%u", label, (unsigned) mism);

    // OOB negative & upper-bound checks
    const size_t mid = total_tasks / 2;
    if (idx_type == HTP_TYPE_I64) {
        int64_t saved = ((int64_t *) src1)[mid];
        ((int64_t *) src1)[mid] = (int64_t) ne01;
        CHECK(op_get_rows(&octx) == HTP_STATUS_INVAL_PARAMS, "%s: OOB(>=ne01) I64", label);
        ((int64_t *) src1)[mid] = -1;
        CHECK(op_get_rows(&octx) == HTP_STATUS_INVAL_PARAMS, "%s: OOB(<0) I64", label);
        ((int64_t *) src1)[mid] = saved;
    } else {
        int32_t saved = ((int32_t *) src1)[mid];
        ((int32_t *) src1)[mid] = (int32_t) ne01;
        CHECK(op_get_rows(&octx) == HTP_STATUS_INVAL_PARAMS, "%s: OOB(>=ne01) I32", label);
        ((int32_t *) src1)[mid] = -1;
        CHECK(op_get_rows(&octx) == HTP_STATUS_INVAL_PARAMS, "%s: OOB(<0) I32", label);
        ((int32_t *) src1)[mid] = saved;
    }

    free(src0); free(src1); free(dst); free(ref);
}

int main(int argc, char ** argv) {
    bool do_parity = argc == 1;
    bool do_bench  = argc == 1;
    bool do_core   = true;
    bool do_bulk4  = true;
    for (int i = 1; i < argc; ++i) {
        if      (strcmp(argv[i], "--parity") == 0) do_parity = true;
        else if (strcmp(argv[i], "--bench")  == 0) do_bench  = true;
        else if (strcmp(argv[i], "--core")   == 0) do_bulk4  = false;
        else if (strcmp(argv[i], "--bulk4")  == 0) do_core   = false;
        else {
            printf("FAIL [arguments]: unknown option %s\n", argv[i]);
            return 2;
        }
    }
    if ((!do_parity && !do_bench) || (!do_core && !do_bulk4)) {
        printf("FAIL [arguments]: no test selected\n");
        return 2;
    }

    if (do_parity) {
        init_ctx(4, /*use_hw_vtcm=*/true);
        printf("=== QSA Long-Context DSP Parity Suite (HVX_ARCH=v%d, HW 4MiB VTCM) ===\n", __HVX_ARCH__);
    }

    // A-C consume one RNG stream. D seeds each shape independently.
    if (do_parity && do_core) {
        // Part A: HTP_OP_LIGHTNING_INDEXER (HVX + HMX)
        run_lid_case("HVX_QSA_maskF32_nkv128_t1",   128, 8, 128, 1, 1, HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_MASK_F32, HTP_LID_KERNEL_HVX);
        run_lid_case("HVX_QSA_maskF32_nkv73_t2_s2", 128, 4,  73, 2, 2, HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_MASK_F32, HTP_LID_KERNEL_HVX);
        run_lid_case("HVX_QSA_noMask_nkv64_t1",     128, 8,  64, 1, 1, HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_NO_MASK,  HTP_LID_KERNEL_HVX);
        run_lid_case("HVX_QSA_treeDirty_d3_s6",     128, 8,   3, 1, 6, HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_MASK_F32, HTP_LID_KERNEL_HVX);
        run_lid_case("HVX_Legacy_weighted_F16mask", 128, 4,  64, 2, 1, 0,                                                 HTP_LID_KERNEL_HVX);

        run_lid_case("HMX_QSA_maskF32_nkv64_t1",    128, 8,  64, 1, 1, HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_MASK_F32, HTP_LID_KERNEL_HMX);
        run_lid_case("HMX_QSA_maskF32_nkv73_t2_s2", 128, 4,  73, 2, 2, HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_MASK_F32, HTP_LID_KERNEL_HMX);
        run_lid_case("HMX_QSA_noMask_nkv64_t1",     128, 8,  64, 1, 1, HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_NO_MASK,  HTP_LID_KERNEL_HMX);
        run_lid_case("HMX_QSA_treeDirty_d3_s6",     128, 8,   3, 1, 6, HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_MASK_F32, HTP_LID_KERNEL_HMX);
        run_lid_case("HMX_Legacy_weighted_F16mask", 128, 4,  64, 2, 1, 0,                                                 HTP_LID_KERNEL_HMX);

        // Part B: HTP_GET_ROWS_KERNEL_MEAN_POOL + OOB & block-alignment guards
        run_mean_pool_case("MeanPool_F32_D128_r4_b64",    HTP_TYPE_F32,   128, 256,  4, 64, 1);
        run_mean_pool_case("MeanPool_F16_D128_r8_b32",    HTP_TYPE_F16,   128, 256,  8, 32, 1);
        run_mean_pool_case("MeanPool_Q8_0_D128_r4_b32",   HTP_TYPE_Q8_0,  128, 128,  4, 32, 1);
        run_mean_pool_case("MeanPool_F16_D96_r16_b16_s2", HTP_TYPE_F16,    96, 256, 16, 16, 2);
        run_mean_pool_case("MeanPool_TQ4_0_D128_r4_b16",  HTP_TYPE_TQ4_0, 128,  64,  4, 16, 1);
        run_mean_pool_case("MeanPool_TQ3_0_D128_r4_b16",  HTP_TYPE_TQ3_0, 128,  64,  4, 16, 1);
        run_mean_pool_unaligned_guard_case("MeanPool_TQ4_0_D192_unaligned", HTP_TYPE_TQ4_0, 192);
        run_mean_pool_unaligned_guard_case("MeanPool_TQ3_0_D192_unaligned", HTP_TYPE_TQ3_0, 192);
        run_mean_pool_unaligned_guard_case("MeanPool_TQ4_0_D64_unaligned",  HTP_TYPE_TQ4_0,  64);
        run_mean_pool_unaligned_guard_case("MeanPool_Q4_K_D128_unaligned",  HTP_TYPE_Q4_K,  128);

        // Part C: HTP_GET_ROWS_KERNEL_EXPAND_ADD + OOB guards
        run_expand_add_case("ExpandAdd_F16mask_shared_4096_t1",    HTP_TYPE_F16, 1024, 4096, 1, 1, 0);
        run_expand_add_case("ExpandAdd_F16mask_shared_4096_t6",    HTP_TYPE_F16, 1024, 4096, 6, 1, 0);
        run_expand_add_case("ExpandAdd_F16mask_parRows_1300_t6",   HTP_TYPE_F16,  325, 1300, 6, 1, 1);
        run_expand_add_case("ExpandAdd_F32mask_shared_73_t1",      HTP_TYPE_F32,   19,   73, 1, 1, 0);
        run_expand_add_case("ExpandAdd_F32mask_parRows_2048_t2s2", HTP_TYPE_F32,  512, 2048, 2, 2, 1);
        run_expand_add_case("ExpandAdd_F16mask_largeMu_20000_t1",  HTP_TYPE_F16, 20000, 1024, 1, 1, 0);
    }

    if (do_parity && do_bulk4) {
        // Part D: op_get_rows SAMETYPE VTCM-bulk 4B gather (block-level QSA top-k shapes)
        run_bulk4_get_rows_case("Bulk4_Shared_I32_r4_b2048_k514_s16",  HTP_TYPE_I32, HTP_TYPE_I32, 4, 2048,  1,  514, 16);
        run_bulk4_get_rows_case("Bulk4_PerRow_I32_e1_n2056_w2051_s16", HTP_TYPE_I32, HTP_TYPE_I32, 1, 2056, 16, 2051, 16);
        run_bulk4_get_rows_case("Bulk4_PerRow_F32_e1_b2048_k514_s16",  HTP_TYPE_F32, HTP_TYPE_I32, 1, 2048, 16,  514, 16);
        run_bulk4_get_rows_case("Bulk4_Shared_I32_r3_I64idx_s8",       HTP_TYPE_I32, HTP_TYPE_I64, 3,  256,  1,   64,  8);
        run_bulk4_get_rows_case("Bulk4_PerRow_I32_singleRow_decode",   HTP_TYPE_I32, HTP_TYPE_I32, 1, 2056,  1, 2051,  1);
        run_bulk4_get_rows_case("Bulk4_PerRow_I32_e4_n2048_w514_s8",     HTP_TYPE_I32, HTP_TYPE_I32, 4, 2048,  8,  514,  8);
        run_bulk4_get_rows_case("Bulk4_PerRow_I32_e1_n2056_w161_4way",   HTP_TYPE_I32, HTP_TYPE_I32, 1, 2056,  8,  161,  8);
        run_bulk4_get_rows_case("Bulk4_1D_I32_r1_b8448_k16389_4way",     HTP_TYPE_I32, HTP_TYPE_I32, 1, 8448,  1, 16389, 1);
#if __HVX_ARCH__ >= 75
        run_bulk4_get_rows_case("Bulk4_1D_I32_r4_b8448_k115136",         HTP_TYPE_I32, HTP_TYPE_I32, 4, 8448,  1, 115136, 1);
        run_bulk4_get_rows_case("Bulk4_PerRow_I32_e1_n102400_w129_s8",  HTP_TYPE_I32, HTP_TYPE_I32, 1, 102400, 8, 129, 8);
#else
        // A four-element table row must fit the 65535-byte v73 DMA limit.
        run_bulk4_get_rows_case("Bulk4_1D_I32_r4_b4095_k115136",         HTP_TYPE_I32, HTP_TYPE_I32, 4, 4095,  1, 115136, 1);
#endif
        run_bulk4_get_rows_case("Bulk4_1D_I32_r3_I64idx_k32801",        HTP_TYPE_I32, HTP_TYPE_I64, 3, 256,   1, 32801, 1);
        run_bulk4_get_rows_case("Bulk4_1D_I32_r4_b1024_k263168",         HTP_TYPE_I32, HTP_TYPE_I32, 4, 1024,  1, 263168, 1);
    }

    if (do_bench) {
        // Timing benchmarks MUST use HW VTCM to reflect real uncached scalar VTCM vs HVX vgather cost
        init_ctx(4, /*use_hw_vtcm=*/true);
        printf("=== QSA Long-Context DSP Timing Suite (HVX_ARCH=v%d, --timing) ===\n", __HVX_ARCH__);
    }
    if (do_bench && do_core) {
        run_lid_case("BENCH_HVX_QSA_maskF32_nkv256_t1",        128, 8, 256, 1, 1, HTP_LID_FLAG_UNIT_WEIGHTS | HTP_LID_FLAG_MASK_F32, HTP_LID_KERNEL_HVX);
        run_mean_pool_case("BENCH_MeanPool_F32_D128_r8_b64",   HTP_TYPE_F32,  128, 512,  8, 64, 1);
        run_mean_pool_case("BENCH_MeanPool_F16_D128_r8_b64",   HTP_TYPE_F16,  128, 512,  8, 64, 1);
        run_expand_add_case("BENCH_ExpandAdd_F16mask_4096_t1", HTP_TYPE_F16, 1024, 4096, 1, 1, 0);
        run_expand_add_case("BENCH_ExpandAdd_F32mask_4096_t4", HTP_TYPE_F32, 1024, 4096, 4, 1, 1);
    }
    if (do_bench && do_bulk4) {
#if __HVX_ARCH__ >= 75
        run_bulk4_get_rows_case("BENCH_Bulk4_1D_r4_b8448_k16384", HTP_TYPE_I32, HTP_TYPE_I32, 4, 8448, 1, 16384, 1);
#else
        run_bulk4_get_rows_case("BENCH_Bulk4_1D_r4_b4095_k16384", HTP_TYPE_I32, HTP_TYPE_I32, 4, 4095, 1, 16384, 1);
#endif
        run_bulk4_get_rows_case("BENCH_Bulk4_PerRow_e1_n2056_w2051_s16", HTP_TYPE_I32, HTP_TYPE_I32, 1, 2056, 16, 2051, 16);
        run_bulk4_get_rows_case("BENCH_Bulk4_PerRow_e1_n8448_w514_s16", HTP_TYPE_F32, HTP_TYPE_I32, 1, 8448, 16, 514, 16);
    }

    if (g_failures > 0) {
        printf("FAILED: %d simulator assertions failed\n", g_failures);
        return 1;
    }
    printf("ALL QSA SIM TESTS PASSED on v%d (0 failures)\n", __HVX_ARCH__);
    return 0;
}
