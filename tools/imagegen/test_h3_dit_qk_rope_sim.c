// Hexagon simulator bit-exactness test for the fused MiniMax-H3 DiT
// attention projection epilogue (HTP_MM_EPI_DIT_QK_ROPE_V_F16).
//
// Exercises the production op_matmul_qk_norm() -> hmx_mm_op_matmul_dit_qk_rope()
// -> hmx_mm_2d_f32() -> hmx_mm_2d_dit_epi_* path from matmul-ops.c on v79/v81:
//   1. Packs per-token partial-RoPE tables from the raw [2,2,half_dim,m] pe
//      layout and checks them bitwise (including zero padding of tail lanes).
//   2. For every token/head checks q (F32 dense head-major), k and v (F16)
//      bitwise against the unfused op sequence evaluated with the production
//      helpers: HMX fp16 output widening, hvx_fast_rms_norm_mul_f32_narrow_rows
//      (weighted RMS_NORM+MUL), R1 partial-RoPE arithmetic (plain separate
//      rounding for full 32-lane chunks, exact FMA for the partial tail),
//      tail copy, F32 kv_scale multiply, and ggml's f32->f16 cast helper.
//   3. Covers odd tail tokens, single/multi m chunks, 1/2 head groups per
//      n-chunk, pre-tiled and row-major F16 weights, and negative guards.
//      Trailing canaries catch out-of-bounds stores and dst overwrites.

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "sim-stubs.h"

static void sim_core_dot_chunk_fp16(
        __fp16 * restrict output,
        const __fp16 * restrict activation,
        const __fp16 * restrict weight,
        const __fp16 * restrict scales,
        uint32_t n_row_tiles,
        uint32_t n_col_tiles,
        uint32_t n_dot_tiles);

#define core_dot_chunk_fp16 sim_core_dot_chunk_fp16_unused
#include "matmul-ops.c"
#undef core_dot_chunk_fp16

bool work_queue_run_async(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    for (unsigned int i = 0; i < n_workers; ++i) {
        fn(n_workers, i, data);
    }
    return true;
}

bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) {
    (void) q;
    if (d.func == hmx_matmul_worker_fn) {
        hmx_matmul_job_t * job = (hmx_matmul_job_t *) d.data;
        sim_core_dot_chunk_fp16(job->output, job->activation, job->weight, job->scales,
                                job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles);
    } else if (d.func) {
        d.func(d.data);
    }
    return true;
}
void hmx_queue_pop(hmx_queue_t q) { (void) q; }
void hmx_queue_flush(hmx_queue_t q) { (void) q; }
void sim_dma_record(size_t bytes) { (void) bytes; }
void sim_dma_record_src(dma_addr_t src) { (void) src; }

// Deterministic stand-in for the HMX dot output in local tile coordinates.
static inline float sim_pattern_f32(uint32_t local_row, uint32_t local_col) {
    return ((float) (local_row + 1u) - 0.75f) * 0.0625f +
           ((float) (local_col + 3u) - 0.5f) * 0.0078125f;
}

static void sim_core_dot_chunk_fp16(
        __fp16 * restrict output,
        const __fp16 * restrict activation,
        const __fp16 * restrict weight,
        const __fp16 * restrict scales,
        uint32_t n_row_tiles,
        uint32_t n_col_tiles,
        uint32_t n_dot_tiles) {
    (void) activation; (void) weight; (void) scales; (void) n_dot_tiles;
    for (uint32_t rt = 0; rt < n_row_tiles; ++rt) {
        for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
            __fp16 * tile = output + ((size_t) rt * n_col_tiles + ct) * HTP_MM_HMX_TILE_N_ELMS;
            for (uint32_t p = 0; p < HTP_MM_HMX_TILE_N_ROWS / 2u; ++p) {
                __fp16 * vec = tile + p * 64u;
                for (uint32_t c = 0; c < 32u; ++c) {
                    vec[2u * c + 0u] = (__fp16) sim_pattern_f32(rt * 32u + 2u * p + 0u, ct * 32u + c);
                    vec[2u * c + 1u] = (__fp16) sim_pattern_f32(rt * 32u + 2u * p + 1u, ct * 32u + c);
                }
            }
        }
    }
}

#ifndef DIT_HD
#define DIT_HD      128
#endif
#ifndef DIT_N_HEADS
#define DIT_N_HEADS 2
#endif
#ifndef DIT_HALF
#define DIT_HALF    48
#endif
#ifndef DIT_FORCE_NC_A
#define DIT_FORCE_NC_A 256
#endif
#ifndef DIT_FORCE_NC_B
#define DIT_FORCE_NC_B 128
#endif
#define DIT_DIM     (DIT_HD * DIT_N_HEADS)
#define DIT_N       (3 * DIT_DIM)
#define DIT_K       64
#define DIT_ROT     (2 * DIT_HALF)
#define DIT_CHUNKS  ((DIT_HALF + 31) / 32)
#define DIT_M_MAX   40
#define DIT_M_BUF   (DIT_M_MAX + 4)
#define DIT_EPS     1e-5f
#define DIT_SCALE   (1.0f / 128.0f)

static uint8_t g_vtcm[8u * 1024u * 1024u] __attribute__((aligned(4096)));

static __fp16  g_wgt[(DIT_N / 32) * (DIT_K / 32) * 1024] __attribute__((aligned(128)));
static float   g_act[DIT_M_BUF * DIT_K] __attribute__((aligned(128)));
static float   g_wq[DIT_HD + 32] __attribute__((aligned(128)));
static float   g_wk[DIT_HD + 32] __attribute__((aligned(128)));
static uint8_t g_pe[DIT_M_BUF * 16 * DIT_HALF + 64] __attribute__((aligned(128)));
static float   g_dst[(DIT_M_BUF + 1) * DIT_N] __attribute__((aligned(128)));
static float   g_dst_q[(DIT_M_BUF + 2) * DIT_DIM + 16] __attribute__((aligned(128)));
static __fp16  g_dst_k[(DIT_M_BUF + 2) * DIT_DIM + 32] __attribute__((aligned(128)));
static __fp16  g_dst_v[(DIT_M_BUF + 2) * DIT_DIM + 32] __attribute__((aligned(128)));
static float   g_raw_q[DIT_M_BUF * DIT_N_HEADS * DIT_HD + 32] __attribute__((aligned(128)));
static float   g_raw_k[DIT_M_BUF * DIT_N_HEADS * DIT_HD + 32] __attribute__((aligned(128)));
static float   g_norm_q[DIT_M_BUF * DIT_N_HEADS * DIT_HD + 32] __attribute__((aligned(128)));
static float   g_norm_k[DIT_M_BUF * DIT_N_HEADS * DIT_HD + 32] __attribute__((aligned(128)));

static uint32_t g_rng = 0x9e3779b9u;
static inline uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}
static inline float rand_f32(float scale) {
    return (((float) (xorshift32() & 0xFFFFu) / 32768.0f) - 1.0f) * scale;
}

static void init_inputs(void) {
    for (size_t i = 0; i < sizeof(g_wgt) / sizeof(g_wgt[0]); ++i) {
        g_wgt[i] = (__fp16) rand_f32(0.5f);
    }
    for (size_t i = 0; i < sizeof(g_act) / sizeof(g_act[0]); ++i) {
        g_act[i] = rand_f32(1.25f);
    }
    for (int i = 0; i < DIT_HD; ++i) {
        g_wq[i] = 0.75f + rand_f32(0.5f);
        g_wk[i] = 0.75f + rand_f32(0.5f);
    }
    // Raw pe layout [2, 2, half_dim, m] contiguous F32: for each (token, j)
    // the four floats are [cos, -sin, sin, cos]; cos at +0, sin at +8 bytes.
    memset(g_pe, 0, sizeof(g_pe));
    for (int t = 0; t < DIT_M_BUF; ++t) {
        uint8_t * row = g_pe + (size_t) t * 16u * DIT_HALF;
        for (int j = 0; j < DIT_HALF; ++j) {
            float theta = (float) (t + 1) * 0.011f * (float) (j + 1) + 0.37f;
            float cv = cosf(theta);
            float sv = sinf(theta);
            *(float *) (row + (size_t) j * 16u + 0u)  = cv;
            *(float *) (row + (size_t) j * 16u + 4u)  = -sv;
            *(float *) (row + (size_t) j * 16u + 8u)  = sv;
            *(float *) (row + (size_t) j * 16u + 12u) = cv;
        }
    }
}

static void init_ctx(struct htp_context * ctx, dma_queue * dmas) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->vtcm_base     = g_vtcm;
    ctx->vtcm_size     = sizeof(g_vtcm);
    ctx->n_threads     = 4;
    ctx->n_threads_div = init_fastdiv_values(4);
    for (int i = 0; i < 4; ++i) {
        dmas[i].head = 0;
        dmas[i].tail = 0;
        ctx->dma[i]  = &dmas[i];
    }
    ctx->hmx_enabled = true;
    ctx->hmx_queue   = (hmx_queue_t) (uintptr_t) 1;
    ctx->mdev.count  = 1;
}

typedef struct {
    struct htp_tensor src0;
    struct htp_tensor act;
    struct htp_tensor w_q;
    struct htp_tensor w_k;
    struct htp_tensor pe;
    struct htp_tensor dst;
    struct htp_tensor dst_q;
    struct htp_tensor dst_k;
    struct htp_tensor dst_v;
    struct htp_mm_kernel_params kp;
    int m;
} dit_case_t;

static bool build_kparams(struct htp_mm_kernel_params * kp, int m, int force_mc, int force_nc) {
    memset(kp, 0, sizeof(*kp));
    const int n = DIT_N;
    const int dim = DIT_DIM;
    const int hd = DIT_HD;
    const int n_threads = 4;
    const int wtype = HTP_TYPE_F16;
    const bool pipeline = htp_mm_hmx_pipeline((uint32_t) m);
    const int aligned_tile = htp_mm_get_weight_aligned_tile_size(wtype);
    const size_t bias_size = (size_t) 2 * hd * sizeof(float);
    const size_t vtcm_budget = sizeof(g_vtcm);

    size_t m_chunk = 0, n_chunk = 0, vtcm_size = 0;
    int act_threads = 0;
    if (!htp_mm_hmx_solve_2d_params(wtype, DIT_K, 0, n, hex_round_up(m, 32), (uint32_t) m,
                                    n_threads, pipeline, false, aligned_tile, bias_size, false,
                                    vtcm_budget, HTP_MM_HMX_WREFILL_BYTES, 1, 0,
                                    &m_chunk, &n_chunk, &act_threads, &vtcm_size,
                                    (uint32_t) hd, (uint32_t) dim, 2u)) {
        return false;
    }
    if (force_mc > 0) m_chunk = (size_t) force_mc;
    if (force_nc > 0) n_chunk = (size_t) force_nc;
    if (n_chunk == 0 || (n_chunk % (size_t) hd) != 0 || (n % n_chunk) != 0 ||
        (dim % n_chunk) != 0) {
        return false;
    }
    const size_t exact = htp_mm_hmx_get_2d_vtcm_size(wtype, DIT_K, m_chunk, n_chunk, pipeline,
                                                     (uint32_t) act_threads, aligned_tile, bias_size, false);
    if (exact == 0 || exact > vtcm_budget) return false;

    uint32_t eps_bits = 0, scale_bits = 0;
    memcpy(&eps_bits, &(float){ DIT_EPS }, sizeof(eps_bits));
    memcpy(&scale_bits, &(float){ DIT_SCALE }, sizeof(scale_bits));
    kp->kernel_type       = HTP_MM_KERNEL_HMX_2D;
    kp->pipeline          = pipeline ? 1 : 0;
    kp->collapse          = 0;
    kp->n_hmx             = 1;
    kp->n_threads         = (uint8_t) n_threads;
    kp->n_act_threads     = (uint8_t) act_threads;
    kp->m_chunk           = (int32_t) m_chunk;
    kp->n_chunk           = (int32_t) n_chunk;
    kp->tile_size         = htp_mm_get_weight_tile_size(wtype);
    kp->aligned_tile_size = aligned_tile;
    kp->act_row_size      = htp_mm_q8_0_tiled_row_size(DIT_K);
    kp->vtcm_size         = (int32_t) exact;
    kp->vtcm_bias_size    = (int32_t) bias_size;
    kp->div_n_act_threads = init_fastdiv_values(act_threads);
    kp->div_ne00_padded   = init_fastdiv_values(DIT_K);
    kp->div_ne12_ne1      = init_fastdiv_values(m);
    kp->div_ne1           = init_fastdiv_values(m);
    kp->div_r2            = init_fastdiv_values(1);
    kp->div_r3            = init_fastdiv_values(1);
    kp->div_ne12          = init_fastdiv_values(1);
    kp->epi_mode          = HTP_MM_EPI_DIT_QK_ROPE_V_F16;
    kp->epi_reserved[0]   = (uint8_t) DIT_HALF;
    kp->epi_dim           = dim;
    kp->epi_head_dim      = hd;
    kp->epi_eps_bits      = eps_bits;
    kp->out_scale0        = DIT_SCALE;
    return true;
}

static void init_case(dit_case_t * tc, int m, bool tiled) {
    memset(tc, 0, sizeof(*tc));
    tc->m = m;
    tc->src0.type  = HTP_TYPE_F16;
    tc->src0.data  = (uint64_t) (uintptr_t) g_wgt;
    tc->src0.flags = tiled ? HTP_TENSOR_REPACK : 0;
    tc->src0.ne[0] = DIT_K; tc->src0.ne[1] = DIT_N; tc->src0.ne[2] = 1; tc->src0.ne[3] = 1;
    tc->src0.nb[0] = sizeof(__fp16); tc->src0.nb[1] = DIT_K * sizeof(__fp16);
    tc->src0.size  = sizeof(g_wgt);

    tc->act.type  = HTP_TYPE_F32;
    tc->act.data  = (uint64_t) (uintptr_t) g_act;
    tc->act.ne[0] = DIT_K; tc->act.ne[1] = (uint32_t) m; tc->act.ne[2] = 1; tc->act.ne[3] = 1;
    tc->act.nb[0] = sizeof(float); tc->act.nb[1] = DIT_K * sizeof(float);
    tc->act.size  = (uint32_t) (m * DIT_K * sizeof(float));

    tc->w_q.type  = HTP_TYPE_F32;
    tc->w_q.data  = (uint64_t) (uintptr_t) g_wq;
    tc->w_q.ne[0] = DIT_HD; tc->w_q.ne[1] = 1; tc->w_q.ne[2] = 1; tc->w_q.ne[3] = 1;
    tc->w_q.nb[0] = sizeof(float);
    tc->w_q.size  = DIT_HD * sizeof(float);
    tc->w_k = tc->w_q;
    tc->w_k.data  = (uint64_t) (uintptr_t) g_wk;

    tc->pe.type  = HTP_TYPE_F32;
    tc->pe.data  = (uint64_t) (uintptr_t) g_pe;
    tc->pe.ne[0] = 2; tc->pe.ne[1] = 2; tc->pe.ne[2] = DIT_HALF; tc->pe.ne[3] = (uint32_t) m;
    tc->pe.nb[0] = sizeof(float); tc->pe.nb[1] = 2 * sizeof(float);
    tc->pe.nb[2] = 4 * sizeof(float); tc->pe.nb[3] = 16 * DIT_HALF;
    tc->pe.size  = (uint32_t) (m * 16 * DIT_HALF);

    tc->dst.type  = HTP_TYPE_F32;
    tc->dst.data  = (uint64_t) (uintptr_t) g_dst;
    tc->dst.ne[0] = DIT_N; tc->dst.ne[1] = (uint32_t) m; tc->dst.ne[2] = 1; tc->dst.ne[3] = 1;
    tc->dst.nb[0] = sizeof(float); tc->dst.nb[1] = DIT_N * sizeof(float);
    tc->dst.size  = (uint32_t) ((size_t) m * DIT_N * sizeof(float));

    tc->dst_q.type  = HTP_TYPE_F32;
    tc->dst_q.data  = (uint64_t) (uintptr_t) g_dst_q;
    tc->dst_q.ne[0] = DIT_HD; tc->dst_q.ne[1] = (uint32_t) m; tc->dst_q.ne[2] = DIT_N_HEADS; tc->dst_q.ne[3] = 1;
    tc->dst_q.nb[0] = sizeof(float);
    tc->dst_q.nb[1] = DIT_HD * sizeof(float);
    tc->dst_q.nb[2] = (uint32_t) ((size_t) DIT_HD * (size_t) m * sizeof(float));
    tc->dst_q.size  = (uint32_t) ((size_t) DIT_HD * (size_t) m * DIT_N_HEADS * sizeof(float));

    tc->dst_k.type  = HTP_TYPE_F16;
    tc->dst_k.data  = (uint64_t) (uintptr_t) g_dst_k;
    tc->dst_k.ne[0] = DIT_HD; tc->dst_k.ne[1] = (uint32_t) m; tc->dst_k.ne[2] = DIT_N_HEADS; tc->dst_k.ne[3] = 1;
    tc->dst_k.nb[0] = sizeof(__fp16);
    tc->dst_k.nb[1] = DIT_HD * sizeof(__fp16);
    tc->dst_k.nb[2] = (uint32_t) ((size_t) DIT_HD * (size_t) m * sizeof(__fp16));
    tc->dst_k.size  = (uint32_t) ((size_t) DIT_HD * (size_t) m * DIT_N_HEADS * sizeof(__fp16));

    tc->dst_v = tc->dst_k;
    tc->dst_v.data = (uint64_t) (uintptr_t) g_dst_v;
}

static int run_case(struct htp_context * ctx, dit_case_t * tc) {
    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx           = ctx;
    octx.op            = HTP_OP_MUL_MAT_QK_NORM;
    octx.n_threads     = 4;
    octx.n_threads_div = init_fastdiv_values(4);
    octx.src[0]        = &tc->src0;
    octx.src[1]        = &tc->act;
    octx.src[2]        = &tc->w_q;
    octx.src[3]        = &tc->w_k;
    octx.src[4]        = &tc->pe;
    octx.dsts[0]       = &tc->dst;
    octx.dsts[1]       = &tc->dst_q;
    octx.dsts[2]       = &tc->dst_k;
    octx.dsts[3]       = &tc->dst_v;
    memcpy(octx.kernel_params, &tc->kp, sizeof(tc->kp));
    return op_matmul_qk_norm(&octx);
}

static inline float ref_raw(uint32_t token, uint32_t col, const struct htp_mm_kernel_params * kp) {
    const uint32_t mc = (uint32_t) kp->m_chunk;
    const uint32_t nc = (uint32_t) kp->n_chunk;
    const uint32_t mr = (token / mc) * mc;
    const uint32_t r  = token - mr;
    const uint32_t nbase = (col / nc) * nc;
    const uint32_t crel  = col - nbase;
    const __fp16 h = (__fp16) sim_pattern_f32(r, crel);
    return (float) h;
}

// Reference unfused partial RoPE on a normalized 128-wide head row.
static void ref_rope_row(const float * row_in, const uint8_t * pe_row,
                         uint32_t half_dim, uint32_t head_dim, float * out_row) {
    const uint32_t chunks = (half_dim + 31u) / 32u;
    for (uint32_t c = 0; c < chunks; ++c) {
        const uint32_t j0 = c * 32u;
        if (j0 >= half_dim) break;
        const uint32_t rem = (half_dim - j0 < 32u) ? (half_dim - j0) : 32u;
        for (uint32_t lane = 0; lane < rem; ++lane) {
            const uint32_t j = j0 + lane;
            const float cv = *(const float *) (pe_row + (size_t) j * 16u);
            const float sv = *(const float *) (pe_row + (size_t) j * 16u + 8u);
            const float a  = row_in[j];
            const float b  = row_in[j + half_dim];
            if (rem >= 32u) {
                // R1 full 32-lane chunk path: separate rounded products.
                const float p0 = a * cv;
                const float p1 = b * sv;
                const float p2 = a * sv;
                const float p3 = b * cv;
                out_row[j]            = p0 - p1;
                out_row[j + half_dim] = p2 + p3;
            } else {
                // R1 scalar tail path: one product fused into the add.
                out_row[j]            = fmaf(a, cv, -(b * sv));
                out_row[j + half_dim] = fmaf(a, sv,  (b * cv));
            }
        }
    }
    for (uint32_t d = 2u * half_dim; d < head_dim; ++d) {
        out_row[d] = row_in[d];
    }
}


// Reference f32->f16 row cast using the production conversion helper with
// explicit masked stores (valid for any multiple-of-32 width, including the
// partial-vector odd-nvec case where hvx_copy_* would over-read its source).
static void ref_cast_f16_row(__fp16 * restrict dst, const float * restrict src, uint32_t n) {
    for (uint32_t p = 0; p < n; p += 64u) {
        const uint32_t cnt = (n - p < 64u) ? (n - p) : 64u;
        const HVX_Vector a = hvx_vmem(src + p);
        const HVX_Vector b = (p + 32u < n) ? hvx_vmem(src + p + 32u) : a;
        const HVX_Vector f = hvx_vec_f32_to_f16(a, b);
        hvx_vec_store_u(dst + p, cnt * sizeof(__fp16), f);
    }
}

static int run_and_check(struct htp_context * ctx, int m, int force_mc, int force_nc, bool tiled) {
    dit_case_t tc;
    init_case(&tc, m, tiled);
    if (!build_kparams(&tc.kp, m, force_mc, force_nc)) {
        printf("FAIL: build_kparams m=%d mc=%d nc=%d\n", m, force_mc, force_nc);
        return 1;
    }
    const size_t table_floats = (size_t) m * DIT_CHUNKS * 64u;
    const size_t table_bytes  = table_floats * sizeof(float);
    const size_t q_bytes = (size_t) m * DIT_DIM * sizeof(float);
    const size_t k_bytes = (size_t) m * DIT_DIM * sizeof(__fp16);
    memset(g_dst, 0xA5, sizeof(g_dst));
    memset(g_dst_q, 0x5A, sizeof(g_dst_q));
    memset(g_dst_k, 0x3C, sizeof(g_dst_k));
    memset(g_dst_v, 0xC3, sizeof(g_dst_v));

    const int st = run_case(ctx, &tc);
    if (st != HTP_STATUS_OK) {
        printf("FAIL: op status %d m=%d mc=%d nc=%d tiled=%d\n",
               st, m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled);
        return 1;
    }

    int failures = 0;
    // 1. Packed (cos, sin) table check.
    for (int t = 0; t < m && !failures; ++t) {
        const uint8_t * row = g_pe + (size_t) t * 16u * DIT_HALF;
        for (int c = 0; c < DIT_CHUNKS && !failures; ++c) {
            const float * got = g_dst + (size_t) t * DIT_CHUNKS * 64u + (size_t) c * 64u;
            for (int lane = 0; lane < 32; ++lane) {
                const int j = c * 32 + lane;
                float ec = 0.0f, es = 0.0f;
                if (j < DIT_HALF) {
                    ec = *(const float *) (row + (size_t) j * 16u);
                    es = *(const float *) (row + (size_t) j * 16u + 8u);
                }
                if (memcmp(&got[lane], &ec, sizeof(float)) != 0 ||
                    memcmp(&got[32 + lane], &es, sizeof(float)) != 0) {
                    printf("FAIL: table mismatch m=%d mc=%d nc=%d token=%d chunk=%d lane=%d\n",
                           m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, t, c, lane);
                    failures++;
                    break;
                }
            }
        }
    }
    // dst bytes past the packed table must be untouched.
    for (size_t b = table_bytes; b < (size_t) m * DIT_N * sizeof(float) && !failures; ++b) {
        if (((const uint8_t *) g_dst)[b] != 0xA5) {
            printf("FAIL: dst overrun m=%d byte=%zu\n", m, b);
            failures++;
        }
    }
    if (failures) return failures;

    // 2. Build production-layout raw tensors [HD, NH, m] and run the unfused
    //    weighted RMS_NORM+MUL over the whole tensor (row pairing as produced
    //    by the standalone op), then compare all outputs.
    const int n_rows = m * DIT_N_HEADS;
    for (int t = 0; t < m; ++t) {
        for (int h = 0; h < DIT_N_HEADS; ++h) {
            const int r = h + DIT_N_HEADS * t;  // [HD, NH, m] row order
            for (int d = 0; d < DIT_HD; ++d) {
                g_raw_q[r * DIT_HD + d] = ref_raw((uint32_t) t, (uint32_t) (0 * DIT_DIM + h * DIT_HD + d), &tc.kp);
                g_raw_k[r * DIT_HD + d] = ref_raw((uint32_t) t, (uint32_t) (1 * DIT_DIM + h * DIT_HD + d), &tc.kp);
            }
        }
    }
    if (!hvx_fast_rms_norm_mul_f32_narrow_rows(
            (const uint8_t *) g_raw_q, (const uint8_t *) g_wq, (uint8_t *) g_norm_q,
            (uint32_t) n_rows, DIT_HD * sizeof(float), 0, DIT_HD * sizeof(float), DIT_HD, DIT_EPS) ||
        !hvx_fast_rms_norm_mul_f32_narrow_rows(
            (const uint8_t *) g_raw_k, (const uint8_t *) g_wk, (uint8_t *) g_norm_k,
            (uint32_t) n_rows, DIT_HD * sizeof(float), 0, DIT_HD * sizeof(float), DIT_HD, DIT_EPS)) {
        printf("FAIL: reference narrow_rows rejected\n");
        return 1;
    }

    for (int h = 0; h < DIT_N_HEADS && !failures; ++h) {
        for (int t = 0; t < m && !failures; ++t) {
            const int r = h + DIT_N_HEADS * t;
            const uint8_t * pe_row = g_pe + (size_t) t * 16u * DIT_HALF;
            float rope_q[DIT_HD] __attribute__((aligned(128)));
            float rope_k[DIT_HD] __attribute__((aligned(128)));
            ref_rope_row(g_norm_q + r * DIT_HD, pe_row, DIT_HALF, DIT_HD, rope_q);
            ref_rope_row(g_norm_k + r * DIT_HD, pe_row, DIT_HALF, DIT_HD, rope_k);

            const float * got_q = g_dst_q + ((size_t) h * (size_t) m + (size_t) t) * DIT_HD;
            if (memcmp(got_q, rope_q, DIT_HD * sizeof(float)) != 0) {
                int d0 = -1;
                for (int d = 0; d < DIT_HD; ++d) {
                    if (memcmp(&got_q[d], &rope_q[d], sizeof(float)) != 0) { d0 = d; break; }
                }
                printf("FAIL: q mismatch m=%d mc=%d nc=%d h=%d t=%d d=%d got=%a exp=%a norm0=%a raw0=%a gotbits=0x%08x\n",
                       m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, h, t, d0,
                       d0 >= 0 ? got_q[d0] : 0.f, d0 >= 0 ? rope_q[d0] : 0.f,
                       g_norm_q[r * DIT_HD], g_raw_q[r * DIT_HD],
                       d0 >= 0 ? *(const uint32_t *) &got_q[d0] : 0u);
                failures++;
            }

            // k: multiply by kv_scale in F32, then production f32->f16 cast.
            float scaled_k[DIT_HD] __attribute__((aligned(128)));
            for (int d = 0; d < DIT_HD; ++d) {
                scaled_k[d] = rope_k[d] * DIT_SCALE;
            }
            __fp16 exp_k[DIT_HD] __attribute__((aligned(128)));
            ref_cast_f16_row(exp_k, scaled_k, DIT_HD);
            const __fp16 * got_k = g_dst_k + ((size_t) h * (size_t) m + (size_t) t) * DIT_HD;
            if (memcmp(got_k, exp_k, DIT_HD * sizeof(__fp16)) != 0) {
                int d0 = -1;
                for (int d = 0; d < DIT_HD; ++d) {
                    if (memcmp(&got_k[d], &exp_k[d], sizeof(__fp16)) != 0) { d0 = d; break; }
                }
                printf("FAIL: k mismatch m=%d mc=%d nc=%d h=%d t=%d d=%d\n",
                       m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, h, t, d0);
                failures++;
            }

            // v: raw f32 (widened from HMX fp16) * kv_scale -> F16.
            float scaled_v[DIT_HD] __attribute__((aligned(128)));
            for (int d = 0; d < DIT_HD; ++d) {
                const float raw = ref_raw((uint32_t) t, (uint32_t) (2 * DIT_DIM + h * DIT_HD + d), &tc.kp);
                scaled_v[d] = raw * DIT_SCALE;
            }
            __fp16 exp_v[DIT_HD] __attribute__((aligned(128)));
            ref_cast_f16_row(exp_v, scaled_v, DIT_HD);
            const __fp16 * got_v = g_dst_v + ((size_t) h * (size_t) m + (size_t) t) * DIT_HD;
            if (memcmp(got_v, exp_v, DIT_HD * sizeof(__fp16)) != 0) {
                int d0 = -1;
                for (int d = 0; d < DIT_HD; ++d) {
                    if (memcmp(&got_v[d], &exp_v[d], sizeof(__fp16)) != 0) { d0 = d; break; }
                }
                printf("FAIL: v mismatch m=%d mc=%d nc=%d h=%d t=%d d=%d got=%a exp=%a gotbits=0x%08x expbits=0x%08x\n",
                       m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, h, t, d0,
                       d0 >= 0 ? (float) got_v[d0] : 0.f, d0 >= 0 ? (float) exp_v[d0] : 0.f,
                       d0 >= 0 ? *(const uint16_t *) &got_v[d0] : 0u,
                       d0 >= 0 ? *(const uint16_t *) &exp_v[d0] : 0u);
                failures++;
            }
        }
    }
    // 3. Canaries past valid rows.
    if (!failures) {
        for (size_t b = q_bytes; b < sizeof(g_dst_q); ++b) {
            if (((const uint8_t *) g_dst_q)[b] != 0x5A) { printf("FAIL: q canary\n"); failures++; break; }
        }
        for (size_t b = k_bytes; b < sizeof(g_dst_k); ++b) {
            if (((const uint8_t *) g_dst_k)[b] != 0x3C) { printf("FAIL: k canary\n"); failures++; break; }
        }
        for (size_t b = k_bytes; b < sizeof(g_dst_v); ++b) {
            if (((const uint8_t *) g_dst_v)[b] != 0xC3) { printf("FAIL: v canary\n"); failures++; break; }
        }
    }
    if (!failures) {
        printf("PASS [v%d] m=%d mc=%d nc=%d tiled=%d (q/k/v + table bit-exact, canaries clean)\n",
               __HVX_ARCH__, m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled);
    }
    return failures;
}

static int run_negative_guards(struct htp_context * ctx) {
    int failures = 0;
    dit_case_t base;
    init_case(&base, 5, true);
    if (!build_kparams(&base.kp, 5, 0, 0)) { printf("FAIL: guard base kp\n"); return 1; }

    // epi_mode mismatch
    {
        dit_case_t tc = base;
        tc.kp.epi_mode = HTP_MM_EPI_QK_RMS_ROPE;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard mode\n"); failures++; }
    }
    // head_dim not a multiple of 32
    {
        dit_case_t tc = base;
        tc.kp.epi_head_dim = 100;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard hd\n"); failures++; }
    }
    // head_dim 96 (F16 k/v row misaligned for 128B vector stores) is rejected
    {
        dit_case_t tc = base;
        tc.kp.epi_head_dim = 96;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard hd96\n"); failures++; }
    }
    // half_dim out of range
    {
        dit_case_t tc = base;
        tc.kp.epi_reserved[0] = 65;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard half\n"); failures++; }
    }
    // 2*half_dim > head_dim
    {
        dit_case_t tc = base;
        tc.kp.epi_reserved[0] = 80;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard 2half\n"); failures++; }
    }
    // NaN kv_scale
    {
        dit_case_t tc = base;
        float nanv = NAN;
        tc.kp.out_scale0 = nanv;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard scale\n"); failures++; }
    }
    // bad pe stride
    {
        dit_case_t tc = base;
        tc.pe.nb[3] = 16;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard pe stride\n"); failures++; }
    }
    // missing pe
    {
        dit_case_t tc = base;
        tc.pe.data = 0;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard pe null\n"); failures++; }
    }
    // missing v output
    {
        dit_case_t tc = base;
        tc.dst_v.data = 0;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard dst_v\n"); failures++; }
    }
    // n_chunk not a multiple of head_dim
    {
        dit_case_t tc = base;
        tc.kp.n_chunk = 192;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard n_chunk\n"); failures++; }
    }
    // aligned q dst requirement
    {
        dit_case_t tc = base;
        tc.dst_q.data += 4;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard q align\n"); failures++; }
    }
    // dst scratch too small for packed table
    {
        dit_case_t tc = base;
        tc.dst.size = (uint32_t) ((size_t) 5 * DIT_CHUNKS * 64u * sizeof(float) - 4);
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard dst size\n"); failures++; }
    }
    // q output shape wrong
    {
        dit_case_t tc = base;
        tc.dst_q.ne[2] = 1;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard q shape\n"); failures++; }
    }
    if (!failures) {
        printf("PASS [v%d] negative guards\n", __HVX_ARCH__);
    }
    return failures;
}

static int check_primitives(void) {
    int failures = 0;
    // Verify the epilogue's narrow_pair RMS helper is bit-identical to the
    // standalone narrow_rows helper with shared weights for an even row count.
    float in0[DIT_HD] __attribute__((aligned(128)));
    float in1[DIT_HD] __attribute__((aligned(128)));
    for (int i = 0; i < DIT_HD; ++i) {
        in0[i] = ((float) (i + 1) - 37.25f) * 0.03125f;
        in1[i] = ((float) (i + 3) - 15.5f) * 0.015625f;
    }
    float ref0[DIT_HD] __attribute__((aligned(128)));
    float ref1[DIT_HD] __attribute__((aligned(128)));
    hvx_fast_rms_norm_mul_f32_narrow_rows((const uint8_t *) in0, (const uint8_t *) g_wq, (uint8_t *) ref0,
                                          1, DIT_HD * sizeof(float), 0, DIT_HD * sizeof(float), DIT_HD, DIT_EPS);
    hvx_fast_rms_norm_mul_f32_narrow_rows((const uint8_t *) in1, (const uint8_t *) g_wq, (uint8_t *) ref1,
                                          1, DIT_HD * sizeof(float), 0, DIT_HD * sizeof(float), DIT_HD, DIT_EPS);
    const int t_nvec = DIT_HD / 32;
    HVX_Vector vs0[4], vs1[4], w[4], vo0[4], vo1[4];
    for (int k = 0; k < t_nvec; ++k) w[k] = hvx_vmem(g_wq + k * 32);
    for (int k = 0; k < t_nvec; ++k) { vs0[k] = hvx_vmem(in0 + k * 32); vs1[k] = hvx_vmem(in1 + k * 32); }
    const HVX_Vector eps_v = hvx_vec_splat_f32(DIT_EPS);
    const HVX_Vector denom_v = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) DIT_HD));
    hvx_fast_rms_norm_mul_f32_narrow_pair(vs0, w, vo0, vs1, w, vo1, t_nvec, true, eps_v, denom_v);
    float out0[DIT_HD] __attribute__((aligned(128)));
    float out1[DIT_HD] __attribute__((aligned(128)));
    for (int k = 0; k < t_nvec; ++k) { hvx_vmem(out0 + k * 32) = vo0[k]; hvx_vmem(out1 + k * 32) = vo1[k]; }
    if (memcmp(ref0, out0, sizeof(ref0)) != 0 || memcmp(ref1, out1, sizeof(ref1)) != 0) {
        printf("FAIL: weighted narrow_pair != narrow_rows\n");
        failures++;
    }
    // Odd-nvec f16 row store (head_dim 32): compare against the same cast helper.
    {
        float vin[DIT_HD] __attribute__((aligned(128)));
        for (int i = 0; i < DIT_HD; ++i) vin[i] = ((float)(i + 1) - 9.5f) * 0.0625f;
        HVX_Vector vv[4];
        for (int k = 0; k < t_nvec; ++k) vv[k] = hvx_vmem(vin + k * 32);
        __fp16 dst[160] __attribute__((aligned(128)));
        for (int i = 0; i < 160; ++i) dst[i] = (__fp16) 0x7; // canary
        const HVX_Vector sc = hvx_vec_splat_f32(DIT_SCALE);
        dit_store_f16_row(dst, vv, t_nvec, 1, sc);
        float ref_scaled[DIT_HD] __attribute__((aligned(128)));
        for (int i = 0; i < DIT_HD; ++i) ref_scaled[i] = vin[i] * DIT_SCALE;
        __fp16 exp[DIT_HD] __attribute__((aligned(128)));
        ref_cast_f16_row(exp, ref_scaled, DIT_HD);
        if (memcmp(dst, exp, DIT_HD * sizeof(__fp16)) != 0) {
            int d0 = -1;
            for (int i = 0; i < DIT_HD; ++i) if (memcmp(&dst[i], &exp[i], sizeof(__fp16)) != 0) { d0 = i; break; }
            printf("FAIL: f16 row store mismatch d=%d got=0x%04x exp=0x%04x\n",
                   d0, d0 >= 0 ? (unsigned)(uint16_t) dst[d0] : 0u,
                   d0 >= 0 ? (unsigned)(uint16_t) exp[d0] : 0u);
            failures++;
        }
        for (int i = DIT_HD; i < 160; ++i) {
            if (dst[i] != (__fp16) 0x7) { printf("FAIL: f16 row store overrun i=%d\n", i); failures++; break; }
        }
    }
    // Direct helper test: packed table + dit_qk_row_rope vs scalar reference.
    {
        float norm[DIT_HD] __attribute__((aligned(128)));
        for (int i = 0; i < DIT_HD; ++i) norm[i] = ((float)(i + 1) - 5.5f) * 0.03125f;
        float tbl[DIT_CHUNKS * 64] __attribute__((aligned(128)));
        memset(tbl, 0, sizeof(tbl));
        const uint8_t * pe_row = g_pe; // token 0
        for (int c = 0; c < DIT_CHUNKS; ++c) {
            for (int lane = 0; lane < 32; ++lane) {
                const int j = c * 32 + lane;
                if (j < DIT_HALF) {
                    tbl[c * 64 + lane]      = *(const float *) (pe_row + (size_t) j * 16u);
                    tbl[c * 64 + 32 + lane] = *(const float *) (pe_row + (size_t) j * 16u + 8u);
                }
            }
        }
        HVX_Vector nv[4];
        for (int v = 0; v < DIT_HD / 32; ++v) nv[v] = hvx_vmem(norm + v * 32);
        float out[DIT_HD + 32] __attribute__((aligned(128)));
        for (int i = 0; i < DIT_HD + 32; ++i) out[i] = -7.5f;
        dit_qk_row_rope(nv, tbl, DIT_HD, DIT_HALF, DIT_CHUNKS, out);
        float exp[DIT_HD] __attribute__((aligned(128)));
        ref_rope_row(norm, pe_row, DIT_HALF, DIT_HD, exp);
        if (memcmp(out, exp, DIT_HD * sizeof(float)) != 0) {
            int d0 = -1;
            for (int i = 0; i < DIT_HD; ++i) if (memcmp(&out[i], &exp[i], 4) != 0) { d0 = i; break; }
            printf("FAIL: dit_qk_row_rope mismatch d=%d got=%a exp=%a\n",
                   d0, d0 >= 0 ? out[d0] : 0.f, d0 >= 0 ? exp[d0] : 0.f);
            failures++;
        }
    }

    // Probe f32->f16 conversion helper layout on a 32-float vector.
    {
        float s32[32] __attribute__((aligned(128)));
        for (int i = 0; i < 32; ++i) s32[i] = (float)(i + 1) + 0.5f;
        HVX_Vector f = hvx_vec_f32_to_f16(hvx_vmem(s32), hvx_vmem(s32));
        __fp16 o[64] __attribute__((aligned(128)));
        for (int i = 0; i < 64; ++i) o[i] = (__fp16) 0x7;
        hvx_vec_store_u(o, 128, f);
        if (o[0] != (__fp16) 1.5f || o[31] != (__fp16) 32.5f || o[32] != (__fp16) 1.5f) {
            printf("FAIL: f32_to_f16 layout o0=%a o31=%a o32=%a o63=%a\n",
                   (float) o[0], (float) o[31], (float) o[32], (float) o[63]);
            failures++;
        }
    }

    // Probe store_a boundary behavior (n=64 at aligned dst).
    {
        float zbuf[64] __attribute__((aligned(128)));
        for (int i = 0; i < 64; ++i) zbuf[i] = 777.0f;
        float src32[32] __attribute__((aligned(128)));
        for (int i = 0; i < 32; ++i) src32[i] = (float)(i + 1);
        hvx_vec_store_a(zbuf, 64, hvx_vmem(src32));
        if (zbuf[0] != 1.0f || zbuf[15] != 16.0f) {
            printf("FAIL: store_a64 wrote wrong: [0]=%a [15]=%a [16]=%a [31]=%a\n",
                   zbuf[0], zbuf[15], zbuf[16], zbuf[31]);
            failures++;
        }
    }

    // Direct unaligned/masked vector store boundary checks used by the rope
    // tail and f16 row stores.
    {
        float sbuf[160] __attribute__((aligned(128)));
        float ssrc[160] __attribute__((aligned(128)));
        for (int i = 0; i < 160; ++i) { sbuf[i] = -12345.0f; ssrc[i] = (float) (i + 1) * 0.125f; }
        hvx_vec_store_u(sbuf, 64, hvx_vmem(ssrc));
        for (int i = 0; i < 16; ++i) {
            if (memcmp(&sbuf[i], &ssrc[i], 4) != 0) {
                printf("FAIL: store_u64 offset0 i=%d got=%a exp=%a\n", i, sbuf[i], ssrc[i]);
                failures++; break;
            }
        }
        for (int i = 16; i < 160; ++i) {
            if (sbuf[i] != -12345.0f) { printf("FAIL: store_u64 overrun i=%d\n", i); failures++; break; }
        }
        for (int i = 0; i < 160; ++i) sbuf[i] = -12345.0f;
        hvx_vec_store_u(sbuf + 16, 64, hvx_vmem(ssrc));
        for (int i = 0; i < 16; ++i) {
            if (memcmp(&sbuf[16 + i], &ssrc[i], 4) != 0) {
                printf("FAIL: store_u64 off64 i=%d got=%a exp=%a\n", i, sbuf[16 + i], ssrc[i]);
                failures++; break;
            }
        }
        if (sbuf[0] != -12345.0f || sbuf[32] != -12345.0f) {
            printf("FAIL: store_u64 off64 overrun\n"); failures++;
        }
    }
    if (!failures) {
        printf("PASS [v%d] weighted rms norm narrow_pair == narrow_rows (bit-exact)\n", __HVX_ARCH__);
    }
    return failures;
}


static int check_real_dit_solver(void) {
    int failures = 0;
    const struct { int wtype; int m; int ne01; } cases[] = {
        { HTP_TYPE_Q4_K, 5007, 21504 },
        { HTP_TYPE_Q4_K, 7117, 21504 },
        { HTP_TYPE_Q4_K, 356,  21504  },
    };
    const int k = 5376, dim = 7168, hd = 128;
    const size_t bias_size = (size_t) 2 * hd * sizeof(float);
    const size_t vtcm_budget = sizeof(g_vtcm);
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const int wtype = cases[i].wtype;
        const int m = cases[i].m;
        const bool pipeline = htp_mm_hmx_pipeline((uint32_t) m);
        const int aligned_tile = htp_mm_get_weight_aligned_tile_size(wtype);
        const uint32_t ne00_padded = (uint32_t) hex_round_up(k, 32);
        const uint32_t ne01_padded = (uint32_t) hex_round_up(cases[i].ne01, 32);
        const uint32_t ne01_tiled  = (uint32_t) hex_round_up((int) ne01_padded, 32);
        const uint32_t ne11_padded = (uint32_t) hex_round_up(m, 32);
        size_t m_chunk = 0, n_chunk = 0, vtcm_size = 0;
        int act_threads = 0;
        const bool ok = htp_mm_hmx_solve_2d_params(wtype, (int) ne00_padded, 0, (int) ne01_tiled,
                                                   (int) ne11_padded, (uint32_t) ne11_padded,
                                                   6, pipeline, false, aligned_tile, bias_size, false,
                                                   vtcm_budget, HTP_MM_HMX_WREFILL_BYTES, HTP_MM_HMX_WREFILL_NS_PER_BYTE, HTP_MM_HMX_WREFILL_MAX_N,
                                                   &m_chunk, &n_chunk, &act_threads, &vtcm_size,
                                                   (uint32_t) hd, (uint32_t) dim, 2u);
        const bool valid = ok && n_chunk > 0 && (n_chunk % (size_t) hd) == 0 &&
                           ((size_t) dim % n_chunk) == 0 && (size_t) dim % hd == 0 &&
                           (size_t) ne01_padded % n_chunk == 0 && vtcm_size <= vtcm_budget;
        printf("%s [v%d] solver Q4_K m=%d -> mc=%zu nc=%zu at=%d vtcm=%zu pip=%d valid=%d\n",
               valid ? "PASS" : "FAIL", __HVX_ARCH__, m, m_chunk, n_chunk, act_threads,
               vtcm_size, (int) pipeline, (int) valid);
        if (!valid) failures++;
        if (i == 0) {
            const struct { const char * name; size_t bs; uint32_t mult; uint32_t div; } vars[] = {
                { "unfused",    0,    0,   0     },
                { "uncon+bias", bias_size, 0, 0  },
                { "relaxed",    bias_size, 128, 21504 },
            };
            for (size_t v = 0; v < sizeof(vars)/sizeof(vars[0]); ++v) {
                size_t mc2=0,nc2=0,vt2=0; int at2=0;
                bool ok2 = htp_mm_hmx_solve_2d_params(wtype, (int) ne00_padded, 0, (int) ne01_tiled,
                    (int) ne11_padded, (uint32_t) ne11_padded, 6, pipeline, false, aligned_tile,
                    vars[v].bs, false, vtcm_budget, HTP_MM_HMX_WREFILL_BYTES,
                    HTP_MM_HMX_WREFILL_NS_PER_BYTE, HTP_MM_HMX_WREFILL_MAX_N,
                    &mc2, &nc2, &at2, &vt2, vars[v].mult, vars[v].div, 2u);
                printf("VARIANT %-10s ok=%d mc=%zu nc=%zu at=%d vtcm=%zu mblocks=%zu\n",
                       vars[v].name, (int) ok2, mc2, nc2, at2, vt2,
                       mc2 ? ((size_t) ne11_padded + mc2 - 1) / mc2 : 0);
            }
        }
    }
    return failures;
}


static int check_worker_direct(struct htp_context * ctx) {
    int failures = 0;
    static __fp16 vtcm[4 * HTP_MM_HMX_TILE_N_ELMS] __attribute__((aligned(128)));
    const int n_col_tiles = DIT_HD / HTP_MM_HMX_TILE_N_COLS;
    for (int ct = 0; ct < n_col_tiles; ++ct) {
        __fp16 * tile = vtcm + ct * HTP_MM_HMX_TILE_N_ELMS;
        for (int p = 0; p < HTP_MM_HMX_TILE_N_ROWS / 2; ++p) {
            __fp16 * vec = tile + p * 64;
            for (int c = 0; c < 32; ++c) {
                vec[2 * c + 0] = (__fp16) sim_pattern_f32(2 * p + 0, ct * 32 + c);
                vec[2 * c + 1] = (__fp16) sim_pattern_f32(2 * p + 1, ct * 32 + c);
            }
        }
    }
    memset(g_dst, 0, (size_t) DIT_CHUNKS * 64 * sizeof(float));
    for (int j = 0; j < DIT_HALF; ++j) {
        g_dst[j]      = *(const float *) (g_pe + (size_t) j * 16u);
        g_dst[32 + j] = *(const float *) (g_pe + (size_t) j * 16u + 8u);
    }
    float dq[128] __attribute__((aligned(128)));
    __fp16 dk[128] __attribute__((aligned(128)));
    __fp16 dv[128] __attribute__((aligned(128)));
    for (int i = 0; i < 128; ++i) { dq[i] = -3.5f; dk[i] = (__fp16) 3.0f; dv[i] = (__fp16) 3.0f; }
    hmx_mm_2d_dit_epi_threaded(ctx, dq, dk, dv, g_wq, g_dst, vtcm,
                               0, 0, 1, DIT_HD, 2,
                               DIT_HD, DIT_HALF, DIT_CHUNKS, 1,
                               0, DIT_SCALE, 1);
    float rawv[DIT_HD] __attribute__((aligned(128)));
    for (int d = 0; d < DIT_HD; ++d) rawv[d] = (float) ((__fp16) sim_pattern_f32(0, d));
    __fp16 ev[DIT_HD] __attribute__((aligned(128)));
    for (int d = 0; d < DIT_HD; ++d) ev[d] = (__fp16) (rawv[d] * DIT_SCALE);
    if (memcmp(dv, ev, DIT_HD * sizeof(__fp16)) != 0) {
        int d0 = -1;
        for (int d = 0; d < DIT_HD; ++d) if (memcmp(&dv[d], &ev[d], 2) != 0) { d0 = d; break; }
        printf("FAIL: worker v mismatch d=%d\n", d0);
        failures++;
    }
    return failures;
}

int main(void) {
    init_inputs();
    dma_queue dmas[4];
    memset(dmas, 0, sizeof(dmas));
    struct htp_context ctx;
    init_ctx(&ctx, dmas);

    int failures = 0;
    failures += check_primitives();
    failures += check_worker_direct(&ctx);
    failures += check_real_dit_solver();
    const struct {
        int m;
        int force_mc;
        int force_nc;
        bool tiled;
    } cases[] = {
        { 1,  0,  DIT_FORCE_NC_A, true  },
        { 5,  0,  0,   true  },
        { 5,  0,  DIT_FORCE_NC_B, true  },
        { 33, 32, DIT_FORCE_NC_A, true  },
        { 37, 0,  0,   true  },
        { 37, 32, DIT_FORCE_NC_B, true  },
        { 37, 32, DIT_FORCE_NC_A, true  },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        dit_case_t dbg_tc;
        init_case(&dbg_tc, cases[i].m, cases[i].tiled);
        if (!build_kparams(&dbg_tc.kp, cases[i].m, cases[i].force_mc, cases[i].force_nc)) {
            printf("FAIL: kp build case %zu\n", i);
            failures++;
            continue;
        }
        printf("RUN case %zu m=%d mc=%d nc=%d tiled=%d at=%d pip=%d vtcm=%d\n", i,
               cases[i].m, (int) dbg_tc.kp.m_chunk, (int) dbg_tc.kp.n_chunk, (int) cases[i].tiled,
               (int) dbg_tc.kp.n_act_threads, (int) dbg_tc.kp.pipeline, (int) dbg_tc.kp.vtcm_size);
        fflush(stdout);
        failures += run_and_check(&ctx, cases[i].m, cases[i].force_mc, cases[i].force_nc, cases[i].tiled);
    }
    failures += run_negative_guards(&ctx);

    if (failures == 0) {
        printf("PASS: test_h3_dit_qk_rope_sim\n");
        return 0;
    }
    printf("FAIL: %d failures\n", failures);
    return 1;
}
