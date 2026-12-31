// Hexagon simulator bit-exactness test for the fused MiniMax-H3 Video VAE
// interleaved-QKV matmul epilogue (HTP_MM_EPI_QKV_INTERLEAVED_QK_ROPE_V_F16).
//
// Exercises the production op_matmul_qk_norm() -> hmx_mm_op_matmul_vae_qk_rope()
// -> hmx_mm_2d_f32() -> hmx_mm_2d_vae_epi_* path from matmul-ops.c on v79/v81:
//   1. Packs the per-token partial-RoPE table into columns [0,64) of each
//      matmul dst row and checks it bitwise.
//   2. For every token/head checks q (F32 dense head-major), k (F32 dense
//      head-major) and the raw+bias v section written into the interleaved dst
//      rows bitwise against the unfused op sequence evaluated with the
//      production kernels' arithmetic: fp16->f32 + bias, weightless RMS norm
//      (production rms_norm_f32 via the exported row helper), ROPE_APPLY
//      exact-FMA partial rope (7-vector table + rope_fma_pair).
//   3. Covers aligned and odd tail tokens, single/multi m-chunks, 1/2/6 head
//      groups per n-chunk, pre-tiled and row-major F16 weights, and input
//      negative guards. Trailing canaries catch out-of-bounds stores.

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

// Deterministic stand-in for the HMX dot output, expressed only in local tile
// coordinates so the reference can reproduce the same FP16 values.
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
            // HMX output tiles store row pairs interleaved per column: the
            // widening f16->f32 multiply splits even lanes (row 2p) and odd
            // lanes (row 2p+1), matching the production epilogue.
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

#define VAE_HD     64
#define VAE_N_HEADS 2
#define VAE_DIM    (VAE_HD * VAE_N_HEADS)   // 128
#define VAE_N      (3 * VAE_DIM)            // 384
#define VAE_K      64
#define VAE_HALF   24
#define VAE_ROT    (2 * VAE_HALF)           // 48
#define VAE_M_MAX  40
#define VAE_M_BUF  (VAE_M_MAX + 4)
#define VAE_EPS    1e-5f

static uint8_t g_vtcm[8u * 1024u * 1024u] __attribute__((aligned(4096)));

static __fp16  g_wgt[(VAE_N / 32) * (VAE_K / 32) * 1024] __attribute__((aligned(128)));
static float   g_act[VAE_M_BUF * VAE_K] __attribute__((aligned(128)));
static float   g_bias[VAE_N + 8] __attribute__((aligned(128)));
static uint8_t g_pe[VAE_M_BUF * 16 * VAE_HALF + 64] __attribute__((aligned(128)));
static float   g_dst[(VAE_M_BUF + 1) * VAE_N] __attribute__((aligned(128)));
static float   g_dst_q[(VAE_M_BUF + 2) * VAE_DIM + 16] __attribute__((aligned(128)));
static float   g_dst_k[(VAE_M_BUF + 2) * VAE_DIM + 32] __attribute__((aligned(128)));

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
    for (int i = 0; i < VAE_N; ++i) {
        g_bias[i] = rand_f32(0.75f);
    }
    // pe layout: [2, 2, half_dim, m] contiguous F32. cos at m + j*16, sin at
    // m + j*16 + 8 (same byte strides as the unfused rope kernel).
    memset(g_pe, 0, sizeof(g_pe));
    for (int t = 0; t < VAE_M_BUF; ++t) {
        uint8_t * row = g_pe + (size_t) t * 16u * VAE_HALF;
        for (int j = 0; j < VAE_HALF; ++j) {
            float theta = (float) (t + 1) * 0.013f * (float) (j + 1) + 0.25f;
            *(float *) (row + (size_t) j * 16u)      = cosf(theta);
            *(float *) (row + (size_t) j * 16u + 8u) = sinf(theta);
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
    struct htp_tensor bias;
    struct htp_tensor pe;
    struct htp_tensor dst;
    struct htp_tensor dst_q;
    struct htp_tensor dst_k;
    struct htp_mm_kernel_params kp;
    int m;
} vae_case_t;

static bool build_kparams(struct htp_mm_kernel_params * kp, int m, int force_mc, int force_nc, bool tiled) {
    memset(kp, 0, sizeof(*kp));
    const int n = VAE_N;
    const int dim = VAE_DIM;
    const int hd = VAE_HD;
    const int n_threads = 4;
    const int wtype = HTP_TYPE_F16;
    const bool pipeline = htp_mm_hmx_pipeline((uint32_t) m);
    const int aligned_tile = htp_mm_get_weight_aligned_tile_size(wtype);
    const size_t bias_size = (size_t) 3 * dim * sizeof(float);
    const size_t vtcm_budget = sizeof(g_vtcm);

    size_t m_chunk = 0, n_chunk = 0, vtcm_size = 0;
    int act_threads = 0;
    if (!htp_mm_hmx_solve_2d_params(wtype, VAE_K, 0, n, hex_round_up(m, 32), (uint32_t) m,
                                    n_threads, pipeline, false, aligned_tile, bias_size, tiled,
                                    vtcm_budget, HTP_MM_HMX_WREFILL_BYTES, 1, 0,
                                    &m_chunk, &n_chunk, &act_threads, &vtcm_size,
                                    (uint32_t) hd, (uint32_t) n, 2u)) {
        return false;
    }
    if (force_mc > 0) m_chunk = (size_t) force_mc;
    if (force_nc > 0) n_chunk = (size_t) force_nc;
    if (n_chunk == 0 || (n_chunk % (size_t) hd) != 0 || (n % n_chunk) != 0) return false;
    const size_t exact = htp_mm_hmx_get_2d_vtcm_size(wtype, VAE_K, m_chunk, n_chunk, pipeline,
                                                     (uint32_t) act_threads, aligned_tile, bias_size, tiled);
    if (exact == 0 || exact > vtcm_budget) return false;

    uint32_t eps_bits = 0;
    memcpy(&eps_bits, &(float){ VAE_EPS }, sizeof(eps_bits));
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
    kp->act_row_size      = htp_mm_q8_0_tiled_row_size(VAE_K);
    kp->vtcm_size         = (int32_t) exact;
    kp->vtcm_bias_size    = (int32_t) bias_size;
    kp->div_n_act_threads = init_fastdiv_values(act_threads);
    kp->div_ne00_padded   = init_fastdiv_values(VAE_K);
    kp->div_ne12_ne1      = init_fastdiv_values(m);
    kp->div_ne1           = init_fastdiv_values(m);
    kp->div_r2            = init_fastdiv_values(1);
    kp->div_r3            = init_fastdiv_values(1);
    kp->div_ne12          = init_fastdiv_values(1);
    kp->epi_mode          = HTP_MM_EPI_QKV_INTERLEAVED_QK_ROPE_V_F16;
    kp->epi_reserved[0]   = HTP_MM_EPI_FLAG_INTERLEAVED_QKV | HTP_MM_EPI_FLAG_WEIGHTLESS_RMS |
                            HTP_MM_EPI_FLAG_BIAS | HTP_MM_EPI_FLAG_PARTIAL_ROPE;
    kp->epi_reserved[1]   = VAE_HALF;
    kp->epi_dim           = dim;
    kp->epi_head_dim      = hd;
    kp->epi_eps_bits      = eps_bits;
    return true;
}

static void init_case(vae_case_t * tc, int m, bool tiled) {
    memset(tc, 0, sizeof(*tc));
    tc->m = m;
    tc->src0.type  = HTP_TYPE_F16;
    tc->src0.data  = (uint64_t) (uintptr_t) g_wgt;
    tc->src0.flags = tiled ? HTP_TENSOR_REPACK : 0;
    tc->src0.ne[0] = VAE_K; tc->src0.ne[1] = VAE_N; tc->src0.ne[2] = 1; tc->src0.ne[3] = 1;
    tc->src0.nb[0] = sizeof(__fp16); tc->src0.nb[1] = VAE_K * sizeof(__fp16);
    tc->src0.nb[2] = 0; tc->src0.nb[3] = 0;
    tc->src0.size  = sizeof(g_wgt);

    tc->act.type  = HTP_TYPE_F32;
    tc->act.data  = (uint64_t) (uintptr_t) g_act;
    tc->act.ne[0] = VAE_K; tc->act.ne[1] = (uint32_t) m; tc->act.ne[2] = 1; tc->act.ne[3] = 1;
    tc->act.nb[0] = sizeof(float); tc->act.nb[1] = VAE_K * sizeof(float);
    tc->act.size  = (uint32_t) (m * VAE_K * sizeof(float));

    tc->bias.type  = HTP_TYPE_F32;
    tc->bias.data  = (uint64_t) (uintptr_t) g_bias;
    tc->bias.ne[0] = VAE_N; tc->bias.ne[1] = 1; tc->bias.ne[2] = 1; tc->bias.ne[3] = 1;
    tc->bias.nb[0] = sizeof(float);
    tc->bias.size  = VAE_N * sizeof(float);

    tc->pe.type  = HTP_TYPE_F32;
    tc->pe.data  = (uint64_t) (uintptr_t) g_pe;
    tc->pe.ne[0] = 2; tc->pe.ne[1] = 2; tc->pe.ne[2] = VAE_HALF; tc->pe.ne[3] = (uint32_t) m;
    tc->pe.nb[0] = sizeof(float); tc->pe.nb[1] = 2 * sizeof(float);
    tc->pe.nb[2] = 4 * sizeof(float); tc->pe.nb[3] = 16 * VAE_HALF;
    tc->pe.size  = (uint32_t) (m * 16 * VAE_HALF);

    tc->dst.type  = HTP_TYPE_F32;
    tc->dst.data  = (uint64_t) (uintptr_t) g_dst;
    tc->dst.ne[0] = VAE_N; tc->dst.ne[1] = (uint32_t) m; tc->dst.ne[2] = 1; tc->dst.ne[3] = 1;
    tc->dst.nb[0] = sizeof(float); tc->dst.nb[1] = VAE_N * sizeof(float);
    tc->dst.size  = (uint32_t) ((size_t) m * VAE_N * sizeof(float));

    tc->dst_q.type  = HTP_TYPE_F32;
    tc->dst_q.data  = (uint64_t) (uintptr_t) g_dst_q;
    tc->dst_q.ne[0] = VAE_HD; tc->dst_q.ne[1] = (uint32_t) m; tc->dst_q.ne[2] = VAE_N_HEADS; tc->dst_q.ne[3] = 1;
    tc->dst_q.nb[0] = sizeof(float);
    tc->dst_q.nb[1] = VAE_HD * sizeof(float);
    tc->dst_q.nb[2] = (uint32_t) ((size_t) VAE_HD * (size_t) m * sizeof(float));
    tc->dst_q.size  = (uint32_t) ((size_t) VAE_HD * (size_t) m * VAE_N_HEADS * sizeof(float));

    tc->dst_k.type  = HTP_TYPE_F32;
    tc->dst_k.data  = (uint64_t) (uintptr_t) g_dst_k;
    tc->dst_k.ne[0] = VAE_HD; tc->dst_k.ne[1] = (uint32_t) m; tc->dst_k.ne[2] = VAE_N_HEADS; tc->dst_k.ne[3] = 1;
    tc->dst_k.nb[0] = sizeof(float);
    tc->dst_k.nb[1] = VAE_HD * sizeof(float);
    tc->dst_k.nb[2] = (uint32_t) ((size_t) VAE_HD * (size_t) m * sizeof(float));
    tc->dst_k.size  = (uint32_t) ((size_t) VAE_HD * (size_t) m * VAE_N_HEADS * sizeof(float));
}

static int run_case(struct htp_context * ctx, vae_case_t * tc) {
    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx           = ctx;
    octx.op            = HTP_OP_MUL_MAT_QK_NORM;
    octx.n_threads     = 4;
    octx.n_threads_div = init_fastdiv_values(4);
    octx.src[0]        = &tc->src0;
    octx.src[1]        = &tc->act;
    octx.src[2]        = &tc->bias;
    octx.src[3]        = &tc->pe;
    octx.dsts[0]       = &tc->dst;
    octx.dsts[1]       = &tc->dst_q;
    octx.dsts[2]       = &tc->dst_k;
    memcpy(octx.kernel_params, &tc->kp, sizeof(tc->kp));
    return op_matmul_qk_norm(&octx);
}

static void ref_pack7(const uint8_t * pe_row, float out[7][32] __attribute__((aligned(128)))) {
    for (uint32_t j = 0; j < 32u; ++j) {
        float cv = 0.0f, sv = 0.0f;
        if (j < VAE_HALF) {
            cv = *(const float *) (pe_row + (size_t) j * 16u);
            sv = *(const float *) (pe_row + (size_t) j * 16u + 8u);
        }
        out[0][j] = cv;
        out[1][j] = sv;
        out[2][j] = -sv;
        union { uint32_t u; float f; } uc, us;
        uc.f = cv; uc.u &= ROPE_F32_SPLIT_MASK;
        us.f = sv; us.u &= ROPE_F32_SPLIT_MASK;
        out[3][j] = uc.f;
        out[4][j] = cv - uc.f;
        out[5][j] = us.f;
        out[6][j] = sv - us.f;
    }
}

static void ref_rope_row(const float * row_in, const uint8_t * pe_row, float * out_row) {
    for (uint32_t j = 0; j < VAE_HALF; ++j) {
        const float cv = *(const float *) (pe_row + (size_t) j * 16u);
        const float sv = *(const float *) (pe_row + (size_t) j * 16u + 8u);
        const float a  = row_in[j];
        const float b  = row_in[j + VAE_HALF];
        // Exact scalar FMA semantics of the unfused ROPE_APPLY tail:
        //   RN(a*c - RN(b*s))  and  RN(a*s + RN(b*c)).
        out_row[j]            = fmaf(a, cv, -(b * sv));
        out_row[j + VAE_HALF] = fmaf(a, sv,  (b * cv));
    }
    for (uint32_t d = VAE_ROT; d < VAE_HD; ++d) {
        out_row[d] = row_in[d];
    }
}

static float ref_raw(uint32_t token, uint32_t col, const struct htp_mm_kernel_params * kp) {
    const uint32_t mc = (uint32_t) kp->m_chunk;
    const uint32_t nc = (uint32_t) kp->n_chunk;
    const uint32_t mr = (token / mc) * mc;
    const uint32_t r  = token - mr;
    const uint32_t nbase = (col / nc) * nc;
    const uint32_t crel  = col - nbase;
    const __fp16 h = (__fp16) sim_pattern_f32(r, crel);
    return (float) h + g_bias[col];
}

static int run_and_check(struct htp_context * ctx, int m, int force_mc, int force_nc, bool tiled) {
    vae_case_t tc;
    init_case(&tc, m, tiled);
    if (!build_kparams(&tc.kp, m, force_mc, force_nc, tiled)) {
        printf("FAIL: build_kparams m=%d mc=%d nc=%d tiled=%d\n", m, force_mc, force_nc, (int) tiled);
        return 1;
    }
    const size_t q_bytes   = (size_t) m * VAE_DIM * sizeof(float);
    const size_t k_bytes   = (size_t) m * VAE_DIM * sizeof(float);
    memset(g_dst, 0xA5, sizeof(g_dst));
    memset(g_dst_q, 0x5A, sizeof(g_dst_q));
    memset(g_dst_k, 0x3C, sizeof(g_dst_k));

    const int st = run_case(ctx, &tc);
    if (st != HTP_STATUS_OK) {
        printf("FAIL: op status %d m=%d mc=%d nc=%d tiled=%d\n", st, m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled);
        return 1;
    }

    int failures = 0;
    // 1. Packed (cos, sin) table check: region cols [0,64) holds cos then sin.
    for (int t = 0; t < m && !failures; ++t) {
        float ref7[7][32] __attribute__((aligned(128)));
        ref_pack7(g_pe + (size_t) t * 16u * VAE_HALF, ref7);
        const float * lo = g_dst + (size_t) t * VAE_N;
        for (int j = 0; j < 32; ++j) {
            if (memcmp(&lo[0 * 32 + j], &ref7[0][j], sizeof(float)) != 0 ||
                memcmp(&lo[1 * 32 + j], &ref7[1][j], sizeof(float)) != 0) {
                printf("FAIL: table mismatch m=%d mc=%d nc=%d tiled=%d token=%d lane=%d\n",
                       m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled, t, j);
                failures++;
                break;
            }
        }
    }
    // Only the table region [0,64) and the section-2 (v) columns may change.
    for (int t = 0; t < m && !failures; ++t) {
        for (int col = 0; col < VAE_N && !failures; ++col) {
            const int within = col / VAE_HD;
            const int sec = within % 3;
            if (col < 64 || sec == 2) continue;
            const size_t off = (size_t) t * VAE_N + (size_t) col;
            if (((const uint8_t *) g_dst)[off * sizeof(float)] != 0xA5) {
                printf("FAIL: dst unexpected write m=%d t=%d col=%d\n", m, t, col);
                failures++;
            }
        }
    }
    // 2. Output check against the unfused op sequence.
    for (int h = 0; h < VAE_N_HEADS && !failures; ++h) {
        for (int t = 0; t < m && !failures; ++t) {
            for (int sec = 0; sec < 3 && !failures; ++sec) {
                float raw[64] __attribute__((aligned(128)));
                for (int d = 0; d < VAE_HD; ++d) {
                    const uint32_t col = (uint32_t) (h * 3 * VAE_HD + sec * VAE_HD + d);
                    raw[d] = ref_raw((uint32_t) t, col, &tc.kp);
                }
                if (sec == 2) {
                    const float * got = g_dst + (size_t) t * VAE_N + (size_t) (h * 3 * VAE_HD + 2 * VAE_HD);
                    for (int d = 0; d < VAE_HD; ++d) {
                        if (memcmp(&got[d], &raw[d], sizeof(float)) != 0) {
                            printf("FAIL: v raw mismatch m=%d mc=%d nc=%d tiled=%d h=%d t=%d d=%d got=%a exp=%a\n",
                                   m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled, h, t, d, got[d], raw[d]);
                            failures++;
                            break;
                        }
                    }
                    continue;
                }
                float norm[64] __attribute__((aligned(128)));
                hvx_fast_rms_norm_f32((const uint8_t *) raw, (uint8_t *) norm, VAE_HD, VAE_EPS);
                float rope[64] __attribute__((aligned(128)));
                ref_rope_row(norm, g_pe + (size_t) t * 16u * VAE_HALF, rope);
                if (sec == 0) {
                    const float * got = g_dst_q + ((size_t) h * (size_t) m + (size_t) t) * VAE_HD;
                    if (memcmp(got, rope, VAE_HD * sizeof(float)) != 0) {
                        int d0 = -1;
                        for (int d = 0; d < VAE_HD; ++d) {
                            if (memcmp(&got[d], &rope[d], sizeof(float)) != 0) { d0 = d; break; }
                        }
                        float sc0 = 0.f, sc1 = 0.f;
                        if (d0 >= 0 && d0 < VAE_HALF) {
                            const float cv = *(const float *) (g_pe + (size_t) t * 16u * VAE_HALF + (size_t) d0 * 16u);
                            const float sv = *(const float *) (g_pe + (size_t) t * 16u * VAE_HALF + (size_t) d0 * 16u + 8u);
                            const float a = norm[d0], b = norm[d0 + VAE_HALF];
                            sc0 = fmaf(a, cv, -(b * sv));
                            sc1 = fmaf(a, sv,  (b * cv));
                        }
                        printf("FAIL: q mismatch m=%d mc=%d nc=%d tiled=%d h=%d t=%d d=%d got=%a exp=%a scalar=%a scalar1=%a raw=%a norm=%a\n",
                               m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled, h, t, d0,
                               d0 >= 0 ? got[d0] : 0.f, d0 >= 0 ? rope[d0] : 0.f, sc0, sc1,
                               d0 >= 0 ? raw[d0] : 0.f, d0 >= 0 ? norm[d0] : 0.f);
                        failures++;
                    }
                } else {
                    const float * got = g_dst_k + ((size_t) h * (size_t) m + (size_t) t) * VAE_HD;
                    if (memcmp(got, rope, VAE_HD * sizeof(float)) != 0) {
                        int d0 = 0;
                        for (int d = 0; d < VAE_HD; ++d) if (memcmp(&got[d], &rope[d], 4) != 0) { d0 = d; break; }
                        printf("FAIL: k mismatch m=%d mc=%d nc=%d tiled=%d h=%d t=%d d=%d got=%a exp=%a\n",
                               m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled, h, t, d0, got[d0], rope[d0]);
                        failures++;
                    }
                }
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

    }
    if (!failures) {
        printf("PASS [v%d] m=%d mc=%d nc=%d tiled=%d (q/k/v + table bit-exact, canaries clean)\n",
               __HVX_ARCH__, m, (int) tc.kp.m_chunk, (int) tc.kp.n_chunk, (int) tiled);
    }
    return failures;
}

static int run_negative_guards(struct htp_context * ctx) {
    int failures = 0;
    vae_case_t base;
    init_case(&base, 5, true);
    if (!build_kparams(&base.kp, 5, 0, 0, true)) { printf("FAIL: guard base kp\n"); return 1; }

    // head_dim != 64
    {
        vae_case_t tc = base;
        tc.kp.epi_head_dim = 32;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard hd!=64\n"); failures++; }
    }
    // bad flags
    {
        vae_case_t tc = base;
        tc.kp.epi_reserved[0] = 0;
        if (run_case(ctx, &tc) != HTP_STATUS_NO_SUPPORT) { printf("FAIL: guard flags\n"); failures++; }
    }
    // missing bias
    {
        vae_case_t tc = base;
        tc.bias.data = 0;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard bias null\n"); failures++; }
    }
    // missing k output
    {
        vae_case_t tc = base;
        tc.dst_k.data = 0;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard dst_k null\n"); failures++; }
    }
    // wrong k output dtype (must stay F32 so the graph's cast op runs)
    {
        vae_case_t tc = base;
        tc.dst_k.type = HTP_TYPE_F16;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard dst_k dtype\n"); failures++; }
    }
    // bad pe layout
    {
        vae_case_t tc = base;
        tc.pe.nb[3] = 16;
        if (run_case(ctx, &tc) != HTP_STATUS_INVAL_PARAMS) { printf("FAIL: guard pe stride\n"); failures++; }
    }
    // n_chunk not a multiple of head_dim
    {
        vae_case_t tc = base;
        tc.kp.n_chunk = 96;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard n_chunk\n"); failures++; }
    }
    // aligned q dst requirement
    {
        vae_case_t tc = base;
        tc.dst_q.data += 4;
        if (run_case(ctx, &tc) == HTP_STATUS_OK) { printf("FAIL: guard q align\n"); failures++; }
    }
    if (!failures) {
        printf("PASS [v%d] negative guards\n", __HVX_ARCH__);
    }
    return failures;
}

static int debug_identity(struct htp_context * ctx) {
    int failures = 0;
    float bias_save[VAE_N];
    uint8_t pe_save[VAE_M_BUF * 16 * VAE_HALF];
    memcpy(bias_save, g_bias, sizeof(bias_save));
    memcpy(pe_save, g_pe, sizeof(pe_save));
    for (int t = 0; t < VAE_M_BUF; ++t) {
        uint8_t * row = g_pe + (size_t) t * 16u * VAE_HALF;
        for (int j = 0; j < VAE_HALF; ++j) {
            *(float *) (row + (size_t) j * 16u)      = 1.0f;
            *(float *) (row + (size_t) j * 16u + 8u) = 0.0f;
        }
    }
    for (int pass = 0; pass < 2; ++pass) {
        const int keep_bias = (pass == 0);
        if (!keep_bias) memset(g_bias, 0, sizeof(float) * VAE_N);
        vae_case_t tc;
        init_case(&tc, 5, true);
        if (!build_kparams(&tc.kp, 5, 0, 0, true)) { printf("FAIL: dbg kp\n"); failures++; break; }
        const int st = run_case(ctx, &tc);
        if (st != HTP_STATUS_OK) { printf("FAIL: dbg status=%d\n", st); failures++; continue; }
        // Compare q rows against weightless rms norm of reference raw.
        for (int h = 0; h < VAE_N_HEADS; ++h) {
            for (int t = 0; t < 5; ++t) {
                float raw[64] __attribute__((aligned(128)));
                for (int d = 0; d < VAE_HD; ++d) {
                    raw[d] = ref_raw((uint32_t) t, (uint32_t) (h * 3 * VAE_HD + d), &tc.kp);
                }
                float refq[64] __attribute__((aligned(128)));
                hvx_fast_rms_norm_f32((const uint8_t *) raw, (uint8_t *) refq, VAE_HD, VAE_EPS);
                const float * got = g_dst_q + ((size_t) h * 5u + (size_t) t) * VAE_HD;
                if (memcmp(got, refq, sizeof(refq)) != 0) {
                    int d0 = 0;
                    for (int d = 0; d < VAE_HD; ++d) if (memcmp(&got[d], &refq[d], 4) != 0) { d0 = d; break; }
                    printf("DBG identity bias=%d h=%d t=%d d0=%d got=%a exp=%a raw=%a\n",
                           keep_bias, h, t, d0, got[d0], refq[d0], raw[d0]);
                    failures++;
                    break;
                }
            }
        }
    }
    memcpy(g_bias, bias_save, sizeof(bias_save));
    memcpy(g_pe, pe_save, sizeof(pe_save));
    if (!failures) printf("PASS [v%d] debug identity (raw+bias extraction, norm, layout)\n", __HVX_ARCH__);
    return failures;
}

static int check_primitives(void) {
    int failures = 0;
    float in0[128] __attribute__((aligned(128)));
    for (int i = 0; i < 128; ++i) {
        in0[i] = ((float) (i + 1) - 33.25f) * 0.03125f;
    }
    float ref0[64] __attribute__((aligned(128)));
    float ref1[64] __attribute__((aligned(128)));
    hvx_fast_rms_norm_f32((const uint8_t *) in0, (uint8_t *) ref0, 64, VAE_EPS);
    hvx_fast_rms_norm_f32((const uint8_t *) (in0 + 64), (uint8_t *) ref1, 64, VAE_EPS);
    uint8_t norm_ctx[HTP_RMS_NORM_ROW_CTX_BYTES] __attribute__((aligned(16)));
    htp_export_rms_norm_f32_row_init(norm_ctx, 64, VAE_EPS);
    float out[128] __attribute__((aligned(128)));
    // Two contiguous 64-float rows at the 256B aligned stride.
    htp_export_rms_norm_f32_row_run(norm_ctx, in0, out, 2);
    if (memcmp(ref0, out, sizeof(ref0)) != 0 || memcmp(ref1, out + 64, sizeof(ref1)) != 0) {
        printf("FAIL: exported rms_norm_f32 row helper != weightless inline norm\n");
        failures++;
    }
    if (!failures) {
        printf("PASS [v%d] exported rms_norm_f32 row helper (2-row batch) bit-exact\n", __HVX_ARCH__);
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
    failures += debug_identity(&ctx);
    const struct {
        int m;
        int force_mc;
        int force_nc;
        bool tiled;
    } cases[] = {
        { 1,  0,  64,  true  },
        { 5,  0,  0,   true  },
        { 5,  0,  64,  true  },
        { 33, 32, 64,  true  },
        { 37, 0,  0,   true  },
        { 37, 32, 64,  true  },
        { 37, 32, 192, true  },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        vae_case_t dbg_tc;
        init_case(&dbg_tc, cases[i].m, cases[i].tiled);
        build_kparams(&dbg_tc.kp, cases[i].m, cases[i].force_mc, cases[i].force_nc, cases[i].tiled);
        printf("RUN case %zu m=%d mc=%d nc=%d tiled=%d at=%d pip=%d vtcm=%d\n", i, cases[i].m, cases[i].force_mc,
               cases[i].force_nc, (int) cases[i].tiled, (int) dbg_tc.kp.n_act_threads,
               (int) dbg_tc.kp.pipeline, (int) dbg_tc.kp.vtcm_size);
        fflush(stdout);
        failures += run_and_check(&ctx, cases[i].m, cases[i].force_mc, cases[i].force_nc, cases[i].tiled);
    }
    failures += run_negative_guards(&ctx);

    if (failures == 0) {
        printf("PASS: test_h3_vae_qk_rope_sim\n");
        return 0;
    }
    printf("FAIL: %d failures\n", failures);
    return 1;
}
