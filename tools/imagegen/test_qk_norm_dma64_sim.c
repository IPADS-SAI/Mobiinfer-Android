// Hexagon simulator parity & 40-bit DMA64 guard test for fused MUL_MAT_QK_NORM
// (patches/sdcpp/104-hexagon-qk-norm-dma64.patch).
//
// Exercises the exact production op_matmul_qk_norm() / hmx_mm_op_matmul_qk_norm()
// / hmx_mm_2d_f32() path from sdcpp's matmul-ops.c on v79 (32-bit fallback guard),
// v81, and v85 (40-bit DMA64):
//   1. Both M=64 (aligned) and M=65 (odd tail row + multi-chunk vtcm_bias reuse)
//      with trailing guard-canary verification (zero OOB writes past row M).
//   2. Kernel modes:
//      - F16 pre-tiled + HTP_MM_EPI_QK_RMS_NORM
//      - F16 pre-tiled + HTP_MM_EPI_QK_RMS_ROPE_V_F16 (MOSS FP16 mode)
//      - Q4_K repacked + HTP_MM_EPI_QK_RMS_ROPE_V_F16 (MOSS Q4 mode)
//   3. Address modes on v81/v85 (all checked 0 bitwise diff vs both-low ref):
//      - both-low / DMA64-off (32-bit src0, w_q, w_k)
//      - both-high (40-bit src0, w_q, w_k)
//      - only-Q-high (40-bit src0, 40-bit w_q, 32-bit w_k)
//      - only-K-high (40-bit src0, 32-bit w_q, 40-bit w_k)
//   4. Negative guards (M=64 & M=65):
//      - >40-bit only-Q and only-K, 40-bit boundary-crossing only-Q and only-K -> HTP_STATUS_INVAL_PARAMS
//      - unaligned w_q and unaligned w_k -> HTP_STATUS_INVAL_PARAMS
//      - extended act / dst / dst_q / dst_k / pe_compact / dst_v -> HTP_STATUS_NO_SUPPORT
//      - v79: 32-bit w_q/w_k passes for M=64 & M=65; only-Q-high, only-K-high, and
//        both-high ALL rejected with HTP_STATUS_NO_SUPPORT.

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

static uint64_t g_dma_bytes_total     = 0;
static uint64_t g_dma_expected_wq     = 0;
static uint64_t g_dma_expected_wk     = 0;
static uint64_t g_dma_expected_wgt_lo = 0;
static uint64_t g_dma_expected_wgt_hi = 0;
static uint32_t g_dma_wq_hits         = 0;
static uint32_t g_dma_wk_hits         = 0;
static uint32_t g_dma_wq_ext_hits     = 0;
static uint32_t g_dma_wk_ext_hits     = 0;
static uint32_t g_dma_wgt_hits        = 0;
static uint32_t g_dma_wgt_ext_hits    = 0;
static uint32_t g_dma_gt40_hits       = 0;

static void sim_core_dot_chunk_fp16(
        __fp16 * restrict output,
        const __fp16 * restrict activation,
        const __fp16 * restrict weight,
        const __fp16 * restrict scales,
        uint32_t n_row_tiles,
        uint32_t n_col_tiles,
        uint32_t n_dot_tiles) {
    (void) scales;
    const HVX_Vector one_f16 = hvx_vec_splat_f16(1.0);
    for (uint32_t r0 = 0; r0 < n_row_tiles; ++r0) {
        for (uint32_t c0 = 0; c0 < n_col_tiles; ++c0) {
            HVX_Vector * out_v = (HVX_Vector *) (output + ((size_t) r0 * n_col_tiles + c0) * 1024u);
            for (uint32_t p = 0; p < 16u; ++p) {
                HVX_Vector acc0 = Q6_V_vzero();
                HVX_Vector acc1 = Q6_V_vzero();
                for (uint32_t k0 = 0; k0 < n_dot_tiles; ++k0) {
                    const HVX_Vector av = *(const HVX_Vector *) (activation + ((size_t) r0 * n_dot_tiles + k0) * 1024u + p * 64u);
                    const HVX_Vector w0 = *(const HVX_Vector *) (weight     + ((size_t) c0 * n_dot_tiles + k0) * 1024u);
                    const HVX_VectorPair ap = Q6_Wqf32_vmpy_VhfVhf(av, one_f16);
                    const HVX_VectorPair wp = Q6_Wqf32_vmpy_VhfVhf(w0, one_f16);
                    const HVX_Vector a_r0   = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(ap));
                    const HVX_Vector a_r1   = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(ap));
                    const HVX_Vector w_even = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wp));
                    const HVX_Vector va0    = Q6_V_vsplat_R(*(const uint32_t *) &a_r0);
                    const HVX_Vector va1    = Q6_V_vsplat_R(*(const uint32_t *) &a_r1);
                    acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(va0, w_even));
                    acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(va1, w_even));
                }
                out_v[p] = hvx_vec_f32_to_f16_shuff(Q6_Vsf_equals_Vqf32(acc0), Q6_Vsf_equals_Vqf32(acc1));
            }
        }
    }
}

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
void sim_dma_record(size_t bytes) { g_dma_bytes_total += (uint64_t) bytes; }

void sim_dma_record_src(dma_addr_t src) {
    const uint64_t a = (uint64_t) src;
    const bool is_ext = (a >> 32) != 0;
#if __HVX_ARCH__ > 79
    if ((a >> 40) != 0) {
        g_dma_gt40_hits++;
    }
#endif
    if (g_dma_expected_wq != 0 && a == g_dma_expected_wq) {
        g_dma_wq_hits++;
        if (is_ext) g_dma_wq_ext_hits++;
    }
    if (g_dma_expected_wk != 0 && a == g_dma_expected_wk) {
        g_dma_wk_hits++;
        if (is_ext) g_dma_wk_ext_hits++;
    }
    if (g_dma_expected_wgt_lo != 0 && a >= g_dma_expected_wgt_lo && a < g_dma_expected_wgt_hi) {
        g_dma_wgt_hits++;
        if (is_ext) g_dma_wgt_ext_hits++;
    }
}

static void reset_dma_counters(uint64_t wq, uint64_t wk, uint64_t wgt_lo, uint64_t wgt_hi) {
    g_dma_bytes_total     = 0;
    g_dma_expected_wq     = wq;
    g_dma_expected_wk     = wk;
    g_dma_expected_wgt_lo = wgt_lo;
    g_dma_expected_wgt_hi = wgt_hi;
    g_dma_wq_hits         = 0;
    g_dma_wk_hits         = 0;
    g_dma_wq_ext_hits     = 0;
    g_dma_wk_ext_hits     = 0;
    g_dma_wgt_hits        = 0;
    g_dma_wgt_ext_hits    = 0;
    g_dma_gt40_hits       = 0;
}

#define SIM_HEAD_DIM  128
#define SIM_N_HEADS   4
#define SIM_DIM       (SIM_HEAD_DIM * SIM_N_HEADS)   // 512
#define SIM_N         (3 * SIM_DIM)                  // 1536
#define SIM_M_MAX     65
#define SIM_M_BUF     (SIM_M_MAX + 3)                // 68 (trailing guard rows)
#define SIM_K_F16     128
#define SIM_K_Q4K     256

static uint8_t g_vtcm[8u * 1024u * 1024u] __attribute__((aligned(4096)));

// Static aligned buffers for deterministic simulator execution
static __fp16  g_wgt_f16[(SIM_N / 32) * (SIM_K_F16 / 32) * 1024] __attribute__((aligned(128)));
static uint8_t g_wgt_q4k[(SIM_N / 32) * (SIM_K_Q4K / 32) * HTP_MM_WEIGHT_TILE_SIZE_Q4_1] __attribute__((aligned(128)));
static float   g_act[SIM_M_MAX * SIM_K_Q4K] __attribute__((aligned(128)));
static float   g_w_q[SIM_HEAD_DIM + 4] __attribute__((aligned(128)));
static float   g_w_k[SIM_HEAD_DIM + 4] __attribute__((aligned(128)));
static float   g_pe_compact[SIM_M_MAX * SIM_HEAD_DIM] __attribute__((aligned(128)));

static float   g_dst_ref[SIM_M_BUF * SIM_N] __attribute__((aligned(128)));
static float   g_dst_ext[SIM_M_BUF * SIM_N] __attribute__((aligned(128)));
static float   g_dst_q_ref[SIM_M_BUF * SIM_DIM] __attribute__((aligned(128)));
static float   g_dst_q_ext[SIM_M_BUF * SIM_DIM] __attribute__((aligned(128)));
static float   g_dst_k_f32_ref[SIM_M_BUF * SIM_DIM] __attribute__((aligned(128)));
static float   g_dst_k_f32_ext[SIM_M_BUF * SIM_DIM] __attribute__((aligned(128)));
static __fp16  g_dst_k_f16_ref[SIM_M_BUF * SIM_DIM] __attribute__((aligned(128)));
static __fp16  g_dst_k_f16_ext[SIM_M_BUF * SIM_DIM] __attribute__((aligned(128)));
static __fp16  g_dst_v_f16_ref[SIM_M_BUF * SIM_DIM] __attribute__((aligned(128)));
static __fp16  g_dst_v_f16_ext[SIM_M_BUF * SIM_DIM] __attribute__((aligned(128)));

static uint32_t g_rng = 0x51a7c0deu;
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
    const size_t n_f16 = sizeof(g_wgt_f16) / sizeof(g_wgt_f16[0]);
    for (size_t i = 0; i < n_f16; ++i) {
        g_wgt_f16[i] = (__fp16) rand_f32(0.5f);
    }
    const uint32_t n_ct = SIM_N / 32u;
    const uint32_t n_kt = SIM_K_Q4K / 32u;
    for (uint32_t ct = 0; ct < n_ct; ++ct) {
        for (uint32_t kt = 0; kt < n_kt; ++kt) {
            uint8_t * tile = g_wgt_q4k + ((size_t) ct * n_kt + kt) * HTP_MM_WEIGHT_TILE_SIZE_Q4_1;
            for (uint32_t i = 0; i < 512u; ++i) tile[i] = (uint8_t) (xorshift32() & 0xFFu);
            uint16_t * d_m = (uint16_t *) (tile + 512u);
            for (uint32_t i = 0; i < 64u; ++i) d_m[i] = (uint16_t) (0x2400u + (xorshift32() & 0x03FFu));
        }
    }
    for (size_t i = 0; i < sizeof(g_act) / sizeof(g_act[0]); ++i) {
        g_act[i] = rand_f32(1.25f);
    }
    // Distinct, non-uniform w_q and w_k so any truncation, swap, or wrong
    // high-bits descriptor immediately diverges across heads.
    for (int i = 0; i < SIM_HEAD_DIM; ++i) {
        g_w_q[i] = 0.75f + 0.013f * (float) i + rand_f32(0.15f);
        g_w_k[i] = 1.25f - 0.009f * (float) i + rand_f32(0.15f);
    }
    for (int row = 0; row < SIM_M_MAX; ++row) {
        float * p = g_pe_compact + (size_t) row * SIM_HEAD_DIM;
        for (int p2 = 0; p2 < SIM_HEAD_DIM / 2; ++p2) {
            float theta = (float) (row + 1) * (0.01f * (float) (p2 + 1));
            p[2 * p2 + 0] = cosf(theta);
            p[2 * p2 + 1] = sinf(theta);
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

static bool build_kparams(
        struct htp_mm_kernel_params * kp,
        uint32_t wtype,
        bool f16_tiled,
        int k,
        int m,
        uint8_t epi_mode,
        int force_m_chunk) {
    memset(kp, 0, sizeof(*kp));
    const int n = SIM_N;
    const int dim = SIM_DIM;
    const int hd = SIM_HEAD_DIM;
    const int n_threads = 4;
    const bool pipeline = htp_mm_hmx_pipeline((uint32_t) m);
    const int aligned_tile_size = htp_mm_get_weight_aligned_tile_size(wtype);
    const size_t bias_size = (size_t) 2 * hd * sizeof(float);
    const size_t vtcm_budget = sizeof(g_vtcm);

    size_t m_chunk = 0, n_chunk = 0, vtcm_size = 0;
    int act_threads = 0;
    if (!htp_mm_hmx_solve_2d_params(wtype, k, 0, n, hex_round_up(m, 32), (uint32_t) m,
                                    n_threads, pipeline, false, aligned_tile_size, bias_size, f16_tiled,
                                    vtcm_budget, HTP_MM_HMX_WREFILL_BYTES, 1, 0,
                                    &m_chunk, &n_chunk, &act_threads, &vtcm_size,
                                    (uint32_t) hd, (uint32_t) dim, 2u)) {
        return false;
    }
    if (force_m_chunk > 0 && (size_t) force_m_chunk < m_chunk) {
        m_chunk = (size_t) force_m_chunk;
        vtcm_size = htp_mm_hmx_get_2d_vtcm_size(
            wtype, k, m_chunk, n_chunk, pipeline, (uint32_t) act_threads, aligned_tile_size, bias_size, f16_tiled);
    }
    const size_t exact_vtcm = htp_mm_hmx_get_2d_vtcm_size(
        wtype, k, m_chunk, n_chunk, pipeline, (uint32_t) act_threads, aligned_tile_size, bias_size, f16_tiled);
    if (exact_vtcm == 0 || exact_vtcm > vtcm_budget || exact_vtcm != vtcm_size) {
        return false;
    }

    const float eps = 1e-6f;
    uint32_t eps_bits = 0;
    memcpy(&eps_bits, &eps, sizeof(eps_bits));

    kp->kernel_type       = HTP_MM_KERNEL_HMX_2D;
    kp->pipeline          = pipeline ? 1 : 0;
    kp->collapse          = 0;
    kp->n_hmx             = 1;
    kp->n_threads         = (uint8_t) n_threads;
    kp->n_act_threads     = (uint8_t) act_threads;
    kp->m_chunk           = (int32_t) m_chunk;
    kp->n_chunk           = (int32_t) n_chunk;
    kp->tile_size         = htp_mm_get_weight_tile_size(wtype);
    kp->aligned_tile_size = aligned_tile_size;
    kp->act_row_size      = htp_mm_weight_has_offset(wtype) ? htp_mm_q8_1_tiled_row_size(k)
                                                            : htp_mm_q8_0_tiled_row_size(k);
    kp->vtcm_size         = (int32_t) exact_vtcm;
    kp->vtcm_bias_size    = (int32_t) bias_size;
    kp->div_n_act_threads = init_fastdiv_values(act_threads);
    kp->div_ne00_padded   = init_fastdiv_values(k);
    kp->div_ne12_ne1      = init_fastdiv_values(m);
    kp->div_ne1           = init_fastdiv_values(m);
    kp->div_r2            = init_fastdiv_values(1);
    kp->div_r3            = init_fastdiv_values(1);
    kp->div_ne12          = init_fastdiv_values(1);
    kp->epi_mode          = epi_mode;
    kp->epi_dim           = dim;
    kp->epi_head_dim      = hd;
    kp->epi_eps_bits      = eps_bits;
    return true;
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
} qk_case_t;

static void init_case(
        qk_case_t * tc,
        uint32_t wtype,
        bool f16_tiled,
        int k,
        int m,
        int force_m_chunk,
        uint8_t epi_mode,
        uint64_t ext_hi_wgt,
        uint64_t ext_hi_wq,
        uint64_t ext_hi_wk,
        float * dst_buf,
        float * dst_q_buf,
        void * dst_k_buf,
        __fp16 * dst_v_buf) {
    memset(tc, 0, sizeof(*tc));
    tc->m = m;
    const bool rope = (epi_mode == HTP_MM_EPI_QK_RMS_ROPE || epi_mode == HTP_MM_EPI_QK_RMS_ROPE_V_F16);
    const bool vf16 = (epi_mode == HTP_MM_EPI_QK_RMS_NORM_V_F16 || epi_mode == HTP_MM_EPI_QK_RMS_ROPE_V_F16);

    if (!build_kparams(&tc->kp, wtype, f16_tiled, k, m, epi_mode, force_m_chunk)) {
        printf("FAIL: build_kparams failed wtype=%u k=%d m=%d epi=%u\n",
               (unsigned) wtype, k, m, (unsigned) epi_mode);
        exit(1);
    }

    tc->src0.type  = wtype;
    tc->src0.ne[0] = (uint32_t) k;
    tc->src0.ne[1] = SIM_N;
    tc->src0.ne[2] = 1;
    tc->src0.ne[3] = 1;
    if (wtype == HTP_TYPE_F16) {
        tc->src0.data  = ext_hi_wgt | (uint64_t) (uintptr_t) g_wgt_f16;
        tc->src0.flags = f16_tiled ? HTP_TENSOR_REPACK : 0;
        tc->src0.nb[0] = sizeof(__fp16);
        tc->src0.nb[1] = (uint32_t) (k * sizeof(__fp16));
        tc->src0.size  = sizeof(g_wgt_f16);
    } else {
        tc->src0.data  = ext_hi_wgt | (uint64_t) (uintptr_t) g_wgt_q4k;
        tc->src0.flags = HTP_TENSOR_REPACK;
        tc->src0.nb[0] = HTP_MM_WEIGHT_TILE_SIZE_Q4_1;
        tc->src0.nb[1] = (uint32_t) ((k / 32) * HTP_MM_WEIGHT_TILE_SIZE_Q4_1);
        tc->src0.size  = sizeof(g_wgt_q4k);
    }

    tc->act.type  = HTP_TYPE_F32;
    tc->act.data  = (uint64_t) (uintptr_t) g_act;
    tc->act.ne[0] = (uint32_t) k;
    tc->act.ne[1] = (uint32_t) m;
    tc->act.ne[2] = 1;
    tc->act.ne[3] = 1;
    tc->act.nb[0] = sizeof(float);
    tc->act.nb[1] = (uint32_t) (k * sizeof(float));
    tc->act.size  = (uint32_t) (m * k * sizeof(float));

    tc->w_q.type  = HTP_TYPE_F32;
    tc->w_q.data  = ext_hi_wq | (uint64_t) (uintptr_t) g_w_q;
    tc->w_q.ne[0] = SIM_HEAD_DIM; tc->w_q.ne[1] = 1; tc->w_q.ne[2] = 1; tc->w_q.ne[3] = 1;
    tc->w_q.nb[0] = sizeof(float);
    tc->w_q.size  = SIM_HEAD_DIM * sizeof(float);

    tc->w_k.type  = HTP_TYPE_F32;
    tc->w_k.data  = ext_hi_wk | (uint64_t) (uintptr_t) g_w_k;
    tc->w_k.ne[0] = SIM_HEAD_DIM; tc->w_k.ne[1] = 1; tc->w_k.ne[2] = 1; tc->w_k.ne[3] = 1;
    tc->w_k.nb[0] = sizeof(float);
    tc->w_k.size  = SIM_HEAD_DIM * sizeof(float);

    tc->pe.type  = HTP_TYPE_F32;
    tc->pe.data  = (uint64_t) (uintptr_t) g_pe_compact;
    tc->pe.ne[0] = 32;
    tc->pe.ne[1] = SIM_HEAD_DIM / 32;
    tc->pe.ne[2] = (uint32_t) m;
    tc->pe.ne[3] = 1;
    tc->pe.nb[0] = sizeof(float);
    tc->pe.nb[1] = 32 * sizeof(float);
    tc->pe.nb[2] = SIM_HEAD_DIM * sizeof(float);
    tc->pe.size  = (uint32_t) ((size_t) m * SIM_HEAD_DIM * sizeof(float));

    tc->dst.type  = HTP_TYPE_F32;
    tc->dst.data  = (uint64_t) (uintptr_t) dst_buf;
    tc->dst.ne[0] = SIM_N; tc->dst.ne[1] = (uint32_t) m; tc->dst.ne[2] = 1; tc->dst.ne[3] = 1;
    tc->dst.nb[0] = sizeof(float);
    tc->dst.nb[1] = SIM_N * sizeof(float);
    tc->dst.size  = (uint32_t) ((size_t) m * SIM_N * sizeof(float));

    if (rope) {
        tc->dst_q.type  = HTP_TYPE_F32;
        tc->dst_q.data  = (uint64_t) (uintptr_t) dst_q_buf;
        tc->dst_q.ne[0] = SIM_HEAD_DIM; tc->dst_q.ne[1] = (uint32_t) m; tc->dst_q.ne[2] = SIM_N_HEADS; tc->dst_q.ne[3] = 1;
        tc->dst_q.nb[0] = sizeof(float);
        tc->dst_q.nb[1] = SIM_HEAD_DIM * sizeof(float);
        tc->dst_q.nb[2] = (uint32_t) ((size_t) SIM_HEAD_DIM * (size_t) m * sizeof(float));

        tc->dst_k.type  = HTP_TYPE_F16;
        tc->dst_k.data  = (uint64_t) (uintptr_t) dst_k_buf;
        tc->dst_k.ne[0] = SIM_HEAD_DIM; tc->dst_k.ne[1] = (uint32_t) m; tc->dst_k.ne[2] = SIM_N_HEADS; tc->dst_k.ne[3] = 1;
        tc->dst_k.nb[0] = sizeof(__fp16);
        tc->dst_k.nb[1] = SIM_HEAD_DIM * sizeof(__fp16);
        tc->dst_k.nb[2] = (uint32_t) ((size_t) SIM_HEAD_DIM * (size_t) m * sizeof(__fp16));
    } else {
        tc->dst_q.type  = HTP_TYPE_F32;
        tc->dst_q.data  = (uint64_t) (uintptr_t) dst_q_buf;
        tc->dst_q.ne[0] = SIM_HEAD_DIM; tc->dst_q.ne[1] = SIM_N_HEADS; tc->dst_q.ne[2] = (uint32_t) m; tc->dst_q.ne[3] = 1;
        tc->dst_q.nb[0] = sizeof(float);
        tc->dst_q.nb[1] = SIM_HEAD_DIM * sizeof(float);
        tc->dst_q.nb[2] = SIM_DIM * sizeof(float);

        tc->dst_k.type  = HTP_TYPE_F32;
        tc->dst_k.data  = (uint64_t) (uintptr_t) dst_k_buf;
        tc->dst_k.ne[0] = SIM_HEAD_DIM; tc->dst_k.ne[1] = SIM_N_HEADS; tc->dst_k.ne[2] = (uint32_t) m; tc->dst_k.ne[3] = 1;
        tc->dst_k.nb[0] = sizeof(float);
        tc->dst_k.nb[1] = SIM_HEAD_DIM * sizeof(float);
        tc->dst_k.nb[2] = SIM_DIM * sizeof(float);
    }

    if (vf16) {
        tc->dst_v.type  = HTP_TYPE_F16;
        tc->dst_v.data  = (uint64_t) (uintptr_t) dst_v_buf;
        tc->dst_v.ne[0] = SIM_HEAD_DIM; tc->dst_v.ne[1] = (uint32_t) m; tc->dst_v.ne[2] = SIM_N_HEADS; tc->dst_v.ne[3] = 1;
        tc->dst_v.nb[0] = sizeof(__fp16);
        tc->dst_v.nb[1] = SIM_HEAD_DIM * sizeof(__fp16);
        tc->dst_v.nb[2] = (uint32_t) ((size_t) SIM_HEAD_DIM * (size_t) m * sizeof(__fp16));
    }
}

static int run_case(struct htp_context * ctx, qk_case_t * tc) {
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
    const bool rope = (tc->kp.epi_mode == HTP_MM_EPI_QK_RMS_ROPE ||
                       tc->kp.epi_mode == HTP_MM_EPI_QK_RMS_ROPE_V_F16);
    const bool vf16 = (tc->kp.epi_mode == HTP_MM_EPI_QK_RMS_NORM_V_F16 ||
                       tc->kp.epi_mode == HTP_MM_EPI_QK_RMS_ROPE_V_F16);
    octx.src[4]    = rope ? &tc->pe : NULL;
    octx.dsts[0]   = &tc->dst;
    octx.dsts[1]   = &tc->dst_q;
    octx.dsts[2]   = &tc->dst_k;
    octx.dsts[3]   = vf16 ? &tc->dst_v : NULL;
    memcpy(octx.kernel_params, &tc->kp, sizeof(tc->kp));
    return op_matmul_qk_norm(&octx);
}

static int check_nonzero_f32(const float * buf, size_t n) {
    int nz = 0;
    for (size_t i = 0; i < n; ++i) {
        if (isnan(buf[i]) || isinf(buf[i])) return -1;
        if (buf[i] != 0.0f) nz++;
    }
    return nz;
}

static bool check_canary_bytes(const void * buf, size_t used_bytes, size_t total_bytes, uint8_t sentinel) {
    const uint8_t * p = (const uint8_t *) buf;
    for (size_t i = used_bytes; i < total_bytes; ++i) {
        if (p[i] != sentinel) return false;
    }
    return true;
}

static int check_tail_row_nonzero_f32(const float * buf, int m, bool head_major) {
    const int last = m - 1;
    int nz = 0;
    if (!head_major) {
        const float * row = buf + (size_t) last * SIM_DIM;
        for (int i = 0; i < SIM_DIM; ++i) {
            if (isnan(row[i]) || isinf(row[i])) return -1;
            if (row[i] != 0.0f) nz++;
        }
    } else {
        for (int h = 0; h < SIM_N_HEADS; ++h) {
            const float * row = buf + ((size_t) h * (size_t) m + (size_t) last) * SIM_HEAD_DIM;
            for (int i = 0; i < SIM_HEAD_DIM; ++i) {
                if (isnan(row[i]) || isinf(row[i])) return -1;
                if (row[i] != 0.0f) nz++;
            }
        }
    }
    return nz;
}

#if __HVX_ARCH__ > 79
static int run_v81plus_mode_matrix(
        struct htp_context * ctx,
        const char * mode_name,
        uint32_t wtype,
        bool f16_tiled,
        int k,
        int m,
        int force_m_chunk,
        uint8_t epi_mode) {
    const uint64_t EXT_TAG_WGT = (0x2BULL << 32);
    const uint64_t EXT_TAG_WQ  = (0x2AULL << 32);
    const uint64_t EXT_TAG_WK  = (0x3CULL << 32);

    const bool rope = (epi_mode == HTP_MM_EPI_QK_RMS_ROPE || epi_mode == HTP_MM_EPI_QK_RMS_ROPE_V_F16);
    const bool vf16 = (epi_mode == HTP_MM_EPI_QK_RMS_NORM_V_F16 || epi_mode == HTP_MM_EPI_QK_RMS_ROPE_V_F16);
    const size_t q_bytes     = (size_t) m * SIM_DIM * sizeof(float);
    const size_t k_f32_bytes = (size_t) m * SIM_DIM * sizeof(float);
    const size_t k_f16_bytes = (size_t) m * SIM_DIM * sizeof(__fp16);
    const size_t v_f16_bytes = (size_t) m * SIM_DIM * sizeof(__fp16);
    const size_t dst_bytes   = (size_t) m * SIM_N * sizeof(float);

    // 1. Reference: DMA64-off / both-low (32-bit src0, w_q, w_k)
    memset(g_dst_ref,       0xA5, sizeof(g_dst_ref));
    memset(g_dst_q_ref,     0xA5, sizeof(g_dst_q_ref));
    memset(g_dst_k_f32_ref, 0xA5, sizeof(g_dst_k_f32_ref));
    memset(g_dst_k_f16_ref, 0xA5, sizeof(g_dst_k_f16_ref));
    memset(g_dst_v_f16_ref, 0xA5, sizeof(g_dst_v_f16_ref));

    qk_case_t tc_ref;
    init_case(&tc_ref, wtype, f16_tiled, k, m, force_m_chunk, epi_mode,
              0, 0, 0, g_dst_ref, g_dst_q_ref,
              rope ? (void *) g_dst_k_f16_ref : (void *) g_dst_k_f32_ref,
              vf16 ? g_dst_v_f16_ref : NULL);
    reset_dma_counters(tc_ref.w_q.data, tc_ref.w_k.data,
                       tc_ref.src0.data, tc_ref.src0.data + tc_ref.src0.size);
    const int st_ref = run_case(ctx, &tc_ref);

    const int nz_q_ref = check_nonzero_f32(g_dst_q_ref, (size_t) m * SIM_DIM);
    const int nz_tail  = check_tail_row_nonzero_f32(g_dst_q_ref, m, rope);
    const bool canary_ref_ok =
        check_canary_bytes(g_dst_q_ref, q_bytes, sizeof(g_dst_q_ref), 0xA5) &&
        (rope ? check_canary_bytes(g_dst_k_f16_ref, k_f16_bytes, sizeof(g_dst_k_f16_ref), 0xA5)
              : check_canary_bytes(g_dst_k_f32_ref, k_f32_bytes, sizeof(g_dst_k_f32_ref), 0xA5)) &&
        (!vf16 || check_canary_bytes(g_dst_v_f16_ref, v_f16_bytes, sizeof(g_dst_v_f16_ref), 0xA5)) &&
        check_canary_bytes(g_dst_ref, dst_bytes, sizeof(g_dst_ref), 0xA5);

    if (st_ref != HTP_STATUS_OK || nz_q_ref <= 0 || nz_tail <= 0 || !canary_ref_ok ||
        g_dma_wq_hits != 1 || g_dma_wq_ext_hits != 0 ||
        g_dma_wk_hits != 1 || g_dma_wk_ext_hits != 0 ||
        g_dma_wgt_hits == 0 || g_dma_wgt_ext_hits != 0 || g_dma_gt40_hits != 0) {
        printf("FAIL [v%d %s M=%d mc=%d both-low]: st=%d nz=%d tail=%d canary=%d hits=(wq=%u/%u wk=%u/%u wgt=%u/%u gt40=%u)\n",
               __HVX_ARCH__, mode_name, m, (int) tc_ref.kp.m_chunk, st_ref, nz_q_ref, nz_tail, (int) canary_ref_ok,
               (unsigned) g_dma_wq_hits, (unsigned) g_dma_wq_ext_hits,
               (unsigned) g_dma_wk_hits, (unsigned) g_dma_wk_ext_hits,
               (unsigned) g_dma_wgt_hits, (unsigned) g_dma_wgt_ext_hits, (unsigned) g_dma_gt40_hits);
        return 1;
    }

    // 2. Compare both-high, only-Q-high, and only-K-high bit-for-bit against both-low ref
    const struct {
        const char * label;
        uint64_t     hi_wgt;
        uint64_t     hi_wq;
        uint64_t     hi_wk;
        uint32_t     exp_wq_ext;
        uint32_t     exp_wk_ext;
    } variants[3] = {
        { "both-high",   EXT_TAG_WGT, EXT_TAG_WQ, EXT_TAG_WK, 1u, 1u },
        { "only-Q-high", EXT_TAG_WGT, EXT_TAG_WQ, 0ULL,       1u, 0u },
        { "only-K-high", EXT_TAG_WGT, 0ULL,       EXT_TAG_WK, 0u, 1u },
    };

    int failures = 0;
    for (int vi = 0; vi < 3; ++vi) {
        memset(g_dst_ext,       0x5A, sizeof(g_dst_ext));
        memset(g_dst_q_ext,     0x5A, sizeof(g_dst_q_ext));
        memset(g_dst_k_f32_ext, 0x5A, sizeof(g_dst_k_f32_ext));
        memset(g_dst_k_f16_ext, 0x5A, sizeof(g_dst_k_f16_ext));
        memset(g_dst_v_f16_ext, 0x5A, sizeof(g_dst_v_f16_ext));

        qk_case_t tc_ext;
        init_case(&tc_ext, wtype, f16_tiled, k, m, force_m_chunk, epi_mode,
                  variants[vi].hi_wgt, variants[vi].hi_wq, variants[vi].hi_wk,
                  g_dst_ext, g_dst_q_ext,
                  rope ? (void *) g_dst_k_f16_ext : (void *) g_dst_k_f32_ext,
                  vf16 ? g_dst_v_f16_ext : NULL);
        reset_dma_counters(tc_ext.w_q.data, tc_ext.w_k.data,
                           tc_ext.src0.data, tc_ext.src0.data + tc_ext.src0.size);
        const int st_ext = run_case(ctx, &tc_ext);

        bool match = (memcmp(g_dst_q_ref, g_dst_q_ext, q_bytes) == 0);
        if (rope) {
            match = match && (memcmp(g_dst_k_f16_ref, g_dst_k_f16_ext, k_f16_bytes) == 0);
        } else {
            match = match && (memcmp(g_dst_k_f32_ref, g_dst_k_f32_ext, k_f32_bytes) == 0);
        }
        if (vf16) {
            match = match && (memcmp(g_dst_v_f16_ref, g_dst_v_f16_ext, v_f16_bytes) == 0);
        } else {
            for (int r = 0; r < m; ++r) {
                if (memcmp(g_dst_ref + (size_t) r * SIM_N + 2 * SIM_DIM,
                           g_dst_ext + (size_t) r * SIM_N + 2 * SIM_DIM,
                           SIM_DIM * sizeof(float)) != 0) {
                    match = false;
                    break;
                }
            }
        }
        const bool canary_ok =
            check_canary_bytes(g_dst_q_ext, q_bytes, sizeof(g_dst_q_ext), 0x5A) &&
            (rope ? check_canary_bytes(g_dst_k_f16_ext, k_f16_bytes, sizeof(g_dst_k_f16_ext), 0x5A)
                  : check_canary_bytes(g_dst_k_f32_ext, k_f32_bytes, sizeof(g_dst_k_f32_ext), 0x5A)) &&
            (!vf16 || check_canary_bytes(g_dst_v_f16_ext, v_f16_bytes, sizeof(g_dst_v_f16_ext), 0x5A)) &&
            check_canary_bytes(g_dst_ext, dst_bytes, sizeof(g_dst_ext), 0x5A);

        if (st_ext != HTP_STATUS_OK || !match || !canary_ok ||
            g_dma_wq_hits != 1 || g_dma_wq_ext_hits != variants[vi].exp_wq_ext ||
            g_dma_wk_hits != 1 || g_dma_wk_ext_hits != variants[vi].exp_wk_ext ||
            g_dma_wgt_ext_hits == 0 || g_dma_gt40_hits != 0) {
            printf("FAIL [v%d %s M=%d mc=%d %s]: st=%d match=%d canary=%d hits=(wq=%u/%u wk=%u/%u wgt_ext=%u gt40=%u)\n",
                   __HVX_ARCH__, mode_name, m, (int) tc_ext.kp.m_chunk, variants[vi].label,
                   st_ext, (int) match, (int) canary_ok,
                   (unsigned) g_dma_wq_hits, (unsigned) g_dma_wq_ext_hits,
                   (unsigned) g_dma_wk_hits, (unsigned) g_dma_wk_ext_hits,
                   (unsigned) g_dma_wgt_ext_hits, (unsigned) g_dma_gt40_hits);
            failures++;
        }
    }

    if (failures == 0) {
        printf("PASS [v%d %s M=%d mc=%d]: 0 bitwise diff across both-low/both-high/only-Q-high/only-K-high, tail-canary OK\n",
               __HVX_ARCH__, mode_name, m, (int) tc_ref.kp.m_chunk);
    }
    return failures;
}
#endif

int main(void) {
    init_inputs();

    dma_queue dmas[4];
    memset(dmas, 0, sizeof(dmas));
    struct htp_context ctx;
    init_ctx(&ctx, dmas);

    int failures = 0;
    const uint64_t EXT_TAG_WGT = (0x2BULL << 32);
    const uint64_t EXT_TAG_WQ  = (0x2AULL << 32);
    const uint64_t EXT_TAG_WK  = (0x3CULL << 32);

#if __HVX_ARCH__ > 79
    // Test M=64 (aligned) and M=65 (odd tail row: both solver default AND forced m_chunk=64 2-chunk split)
    const struct {
        int m;
        int force_mc;
    } m_configs[] = {
        { 64, 0  },
        { 65, 0  },
        { 65, 64 },
    };
    for (size_t mi = 0; mi < sizeof(m_configs) / sizeof(m_configs[0]); ++mi) {
        const int m = m_configs[mi].m;
        const int mc = m_configs[mi].force_mc;
        failures += run_v81plus_mode_matrix(&ctx, "F16 QK_RMS_NORM",
                                            HTP_TYPE_F16, true, SIM_K_F16, m, mc,
                                            HTP_MM_EPI_QK_RMS_NORM);
        failures += run_v81plus_mode_matrix(&ctx, "F16 QK_RMS_ROPE_V_F16",
                                            HTP_TYPE_F16, true, SIM_K_F16, m, mc,
                                            HTP_MM_EPI_QK_RMS_ROPE_V_F16);
        failures += run_v81plus_mode_matrix(&ctx, "Q4_K QK_RMS_ROPE_V_F16",
                                            HTP_TYPE_Q4_K, false, SIM_K_Q4K, m, mc,
                                            HTP_MM_EPI_QK_RMS_ROPE_V_F16);
    }

    // Negative guards on both M=64 and M=65
    for (int mi = 0; mi < 2; ++mi) {
        const int m = (mi == 0) ? 64 : 65;
        qk_case_t tc;
        int st;

        // >40-bit only-Q and only-K
        init_case(&tc, HTP_TYPE_F16, true, SIM_K_F16, m, 0, HTP_MM_EPI_QK_RMS_ROPE_V_F16,
                  EXT_TAG_WGT, (0x100ULL << 32), 0ULL, g_dst_ext, g_dst_q_ext, g_dst_k_f16_ext, g_dst_v_f16_ext);
        st = run_case(&ctx, &tc);
        if (st != HTP_STATUS_INVAL_PARAMS) {
            printf("FAIL [v%d M=%d guard >40b only-Q]: got %d\n", __HVX_ARCH__, m, st);
            failures++;
        }
        init_case(&tc, HTP_TYPE_F16, true, SIM_K_F16, m, 0, HTP_MM_EPI_QK_RMS_ROPE_V_F16,
                  EXT_TAG_WGT, 0ULL, (0x100ULL << 32), g_dst_ext, g_dst_q_ext, g_dst_k_f16_ext, g_dst_v_f16_ext);
        st = run_case(&ctx, &tc);
        if (st != HTP_STATUS_INVAL_PARAMS) {
            printf("FAIL [v%d M=%d guard >40b only-K]: got %d\n", __HVX_ARCH__, m, st);
            failures++;
        }

        // 40-bit ceiling straddle on only-Q and only-K
        init_case(&tc, HTP_TYPE_F16, true, SIM_K_F16, m, 0, HTP_MM_EPI_QK_RMS_ROPE_V_F16,
                  EXT_TAG_WGT, 0ULL, EXT_TAG_WK, g_dst_ext, g_dst_q_ext, g_dst_k_f16_ext, g_dst_v_f16_ext);
        tc.w_q.data = (1ULL << 40) - 256ULL;
        st = run_case(&ctx, &tc);
        if (st != HTP_STATUS_INVAL_PARAMS) {
            printf("FAIL [v%d M=%d guard 40b-straddle w_q]: got %d\n", __HVX_ARCH__, m, st);
            failures++;
        }
        init_case(&tc, HTP_TYPE_F16, true, SIM_K_F16, m, 0, HTP_MM_EPI_QK_RMS_ROPE_V_F16,
                  EXT_TAG_WGT, EXT_TAG_WQ, 0ULL, g_dst_ext, g_dst_q_ext, g_dst_k_f16_ext, g_dst_v_f16_ext);
        tc.w_k.data = (1ULL << 40) - 256ULL;
        st = run_case(&ctx, &tc);
        if (st != HTP_STATUS_INVAL_PARAMS) {
            printf("FAIL [v%d M=%d guard 40b-straddle w_k]: got %d\n", __HVX_ARCH__, m, st);
            failures++;
        }

        // Misaligned w_q and misaligned w_k (+2 bytes)
        init_case(&tc, HTP_TYPE_F16, true, SIM_K_F16, m, 0, HTP_MM_EPI_QK_RMS_ROPE_V_F16,
                  EXT_TAG_WGT, EXT_TAG_WQ, EXT_TAG_WK, g_dst_ext, g_dst_q_ext, g_dst_k_f16_ext, g_dst_v_f16_ext);
        tc.w_q.data += 2;
        st = run_case(&ctx, &tc);
        if (st != HTP_STATUS_INVAL_PARAMS) {
            printf("FAIL [v%d M=%d guard unaligned w_q]: got %d\n", __HVX_ARCH__, m, st);
            failures++;
        }
        init_case(&tc, HTP_TYPE_F16, true, SIM_K_F16, m, 0, HTP_MM_EPI_QK_RMS_ROPE_V_F16,
                  EXT_TAG_WGT, EXT_TAG_WQ, EXT_TAG_WK, g_dst_ext, g_dst_q_ext, g_dst_k_f16_ext, g_dst_v_f16_ext);
        tc.w_k.data += 2;
        st = run_case(&ctx, &tc);
        if (st != HTP_STATUS_INVAL_PARAMS) {
            printf("FAIL [v%d M=%d guard unaligned w_k]: got %d\n", __HVX_ARCH__, m, st);
            failures++;
        }

        // Extended 32-bit operands must ALL still return HTP_STATUS_NO_SUPPORT
        for (int which = 0; which < 6; ++which) {
            init_case(&tc, HTP_TYPE_F16, true, SIM_K_F16, m, 0, HTP_MM_EPI_QK_RMS_ROPE_V_F16,
                      EXT_TAG_WGT, EXT_TAG_WQ, EXT_TAG_WK, g_dst_ext, g_dst_q_ext, g_dst_k_f16_ext, g_dst_v_f16_ext);
            struct htp_tensor * targets[6] = { &tc.act, &tc.dst, &tc.dst_q, &tc.dst_k, &tc.pe, &tc.dst_v };
            targets[which]->data |= EXT_TAG_WQ;
            st = run_case(&ctx, &tc);
            if (st != HTP_STATUS_NO_SUPPORT) {
                printf("FAIL [v%d M=%d guard ext operand #%d]: got %d\n", __HVX_ARCH__, m, which, st);
                failures++;
            }
        }
    }
    if (failures == 0) {
        printf("PASS [v%d negative guards (M=64 & M=65)]: >40b, 40b-straddle, unaligned (Q/K), and all 6 ext operands rejected\n",
               __HVX_ARCH__);
    }
#else
    // v79: 32-bit w_q/w_k works for both M=64 and M=65 (with tail canary);
    // only-Q-high, only-K-high, and both-high ALL rejected with HTP_STATUS_NO_SUPPORT.
    const int ms[2] = { 64, 65 };
    for (int mi = 0; mi < 2; ++mi) {
        const int m = ms[mi];
        const size_t q_bytes = (size_t) m * SIM_DIM * sizeof(float);
        const size_t k_bytes = (size_t) m * SIM_DIM * sizeof(__fp16);
        const size_t v_bytes = (size_t) m * SIM_DIM * sizeof(__fp16);

        memset(g_dst_q_ref, 0xA5, sizeof(g_dst_q_ref));
        memset(g_dst_k_f16_ref, 0xA5, sizeof(g_dst_k_f16_ref));
        memset(g_dst_v_f16_ref, 0xA5, sizeof(g_dst_v_f16_ref));

        qk_case_t tc_ok;
        init_case(&tc_ok, HTP_TYPE_F16, true, SIM_K_F16, m, (m == 65 ? 64 : 0),
                  HTP_MM_EPI_QK_RMS_ROPE_V_F16, 0, 0, 0,
                  g_dst_ref, g_dst_q_ref, g_dst_k_f16_ref, g_dst_v_f16_ref);
        const int st_ok = run_case(&ctx, &tc_ok);
        const int nz_q  = check_nonzero_f32(g_dst_q_ref, (size_t) m * SIM_DIM);
        const int nz_t  = check_tail_row_nonzero_f32(g_dst_q_ref, m, true);
        const bool canary_ok =
            check_canary_bytes(g_dst_q_ref, q_bytes, sizeof(g_dst_q_ref), 0xA5) &&
            check_canary_bytes(g_dst_k_f16_ref, k_bytes, sizeof(g_dst_k_f16_ref), 0xA5) &&
            check_canary_bytes(g_dst_v_f16_ref, v_bytes, sizeof(g_dst_v_f16_ref), 0xA5);
        if (st_ok != HTP_STATUS_OK || nz_q <= 0 || nz_t <= 0 || !canary_ok) {
            printf("FAIL [v%d 32-bit F16 M=%d]: st=%d nz=%d tail=%d canary=%d\n",
                   __HVX_ARCH__, m, st_ok, nz_q, nz_t, (int) canary_ok);
            failures++;
        } else {
            printf("PASS [v%d 32-bit F16 M=%d mc=%d]: HTP_STATUS_OK, nz=%d, tail-canary OK\n",
                   __HVX_ARCH__, m, (int) tc_ok.kp.m_chunk, nz_q);
        }

        // Reject only-Q-high, only-K-high, and both-high on <= v79
        const struct { const char * name; uint64_t wq; uint64_t wk; } ext_cases[3] = {
            { "only-Q-high", EXT_TAG_WQ, 0ULL       },
            { "only-K-high", 0ULL,       EXT_TAG_WK },
            { "both-high",   EXT_TAG_WQ, EXT_TAG_WK },
        };
        for (int ei = 0; ei < 3; ++ei) {
            qk_case_t tc_ext;
            init_case(&tc_ext, HTP_TYPE_F16, true, SIM_K_F16, m, 0,
                      HTP_MM_EPI_QK_RMS_ROPE_V_F16, 0, ext_cases[ei].wq, ext_cases[ei].wk,
                      g_dst_ext, g_dst_q_ext, g_dst_k_f16_ext, g_dst_v_f16_ext);
            const int st = run_case(&ctx, &tc_ext);
            if (st != HTP_STATUS_NO_SUPPORT) {
                printf("FAIL [v%d M=%d ext %s]: got %d expected %d\n",
                       __HVX_ARCH__, m, ext_cases[ei].name, st, HTP_STATUS_NO_SUPPORT);
                failures++;
            }
        }
    }
    if (failures == 0) {
        printf("PASS [v%d ext w_q/w_k guards (M=64 & M=65)]: only-Q/only-K/both-high rejected with HTP_STATUS_NO_SUPPORT\n",
               __HVX_ARCH__);
    }
#endif

    if (failures == 0) {
        printf("PASS: test_qk_norm_dma64_sim (arch=v%d)\n", __HVX_ARCH__);
        return 0;
    }
    printf("FAIL: test_qk_norm_dma64_sim (%d failures)\n", failures);
    return 1;
}
