// Qwen4 exact-shape (D=256, G=8, Hkv=2, 4K/8K/16K, M=1 & M=6, F16 & Q8_0)
// plus 32K+ multi-stripe QSA mask retention compaction regression (M=6).
// Hexagon simulator profiling & parity harness for HMX FLASH_ATTN_EXT sparse DMA & blk4.
//
// Measures exact per-phase HVX cycles, DMA bytes/descriptors/bubbles, VTCM vs DDR mask
// placement, and 0-ULP / FP32-ref parity on real hardware VTCM.

#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint32_t g_sim_dma_cap = 256u;
uint64_t g_sim_mask_lo = 0;
uint64_t g_sim_mask_hi = 0;

#include "sim-stubs.h"
#include "flash-attn-ops.c"

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

// Phase cycle accumulators captured via work_queue_run dispatch
typedef struct {
    uint64_t scan_p1_cyc;
    uint64_t scan_p2_cyc;
    uint64_t q_load_cyc;
    uint64_t k_int_cyc;
    uint64_t v_int_cyc;
    uint64_t sfm_cyc;
    uint64_t o_store_cyc;
    uint64_t other_wq_cyc;
} phase_prof_t;

static phase_prof_t g_prof;

void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    static dma_queue               th_dma[8];
    static struct htp_thread_trace th_tr[8];
    const uint64_t t0 = hexagon_sim_read_pcycles();
    if (fn == fa_q_load_thread && n_workers > 1u) {
        fa_q_load_args_t * qa = (fa_q_load_args_t *) data;
        qa->rows_per_t = hex_align_up(qa->factx->g_br, 2);
        atomic_store(&qa->barrier, 1u);
        th_dma[0].h = 0;
        th_dma[0].t = 0;
        htp_thread_t th = { &th_dma[0], &th_tr[0] };
        fn(&th, 1u, 0u, data);
    } else {
        for (unsigned int i = 0; i < n_workers; ++i) {
            th_dma[i].h = 0;
            th_dma[i].t = 0;
            htp_thread_t th = { &th_dma[i], &th_tr[i] };
            fn(&th, n_workers, i, data);
        }
    }
    const uint64_t dt = hexagon_sim_read_pcycles() - t0;
    if (fn == fa_scan_stripe_thread) {
        g_prof.scan_p1_cyc += dt;
    } else if (fn == fa_compact_mask_stripe_thread) {
        g_prof.scan_p2_cyc += dt;
    } else if (fn == fa_q_load_thread) {
        g_prof.q_load_cyc += dt;
    } else if (fn == fa_k_interleave_thread) {
        g_prof.k_int_cyc += dt;
    } else if (fn == fa_v_interleave_thread) {
        g_prof.v_int_cyc += dt;
    } else if (fn == fa_softmax_thread || fn == fa_softmax_thread_nomask ||
               fn == fa_softmax_thread_nomask_pair ||
               fn == fa_softmax_thread_mask_broadcast_g1 ||
               fn == fa_softmax_thread_mask_broadcast_gn ||
               fn == fa_softmax_thread_mask_broadcast_pair_g1 ||
               fn == fa_softmax_thread_mask_broadcast_pair_gn) {
        g_prof.sfm_cyc += dt;
    } else if (fn == fa_o_store_thread_f32 || fn == fa_o_store_thread_f16) {
        g_prof.o_store_cyc += dt;
    } else {
        g_prof.other_wq_cyc += dt;
    }
}

// ============================================================================
// Deferred FIFO HMX tile GEMM emulator
// ============================================================================
static uint64_t g_hmx_emu_pcycles = 0;
static uint64_t g_hmx_tile_macs   = 0;
static bool     g_fast_hmx_bench  = false;

static void sim_unpack_tile(const __fp16 * tile, float out[32][32]) {
    const HVX_Vector * tv = (const HVX_Vector *) tile;
    for (uint32_t p = 0; p < 16u; ++p) {
        HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(tv[p]);
        *(HVX_Vector *) out[2u * p + 0u] = Q6_V_lo_W(vp);
        *(HVX_Vector *) out[2u * p + 1u] = Q6_V_hi_W(vp);
    }
}

static void sim_pack_tile(const float in[32][32], float scale, __fp16 * tile) {
    HVX_Vector *     ov = (HVX_Vector *) tile;
    const HVX_Vector vs = hvx_vec_splat_f32(scale);
    for (uint32_t p = 0; p < 16u; ++p) {
        HVX_Vector r0 = hvx_vec_mul_f32_f32(*(const HVX_Vector *) in[2u * p + 0u], vs);
        HVX_Vector r1 = hvx_vec_mul_f32_f32(*(const HVX_Vector *) in[2u * p + 1u], vs);
        ov[p]         = hvx_vec_f32_to_f16_shuff(r0, r1);
    }
}

#define SIM_LOG2E 1.44269504088896340736f

static bool sim_tile_is_zero(const __fp16 * tile) {
    const HVX_Vector * tv = (const HVX_Vector *) tile;
    HVX_Vector         v  = Q6_V_vzero();
    for (uint32_t p = 0; p < 16u; ++p) {
        v = Q6_V_vor_VV(v, tv[p]);
    }
    return !fa_vec_any_nz(v);
}

static void sim_tile_madd(float acc[32][32], const __fp16 * a_tile, const __fp16 * b_tile) {
    g_hmx_tile_macs++;
    if (sim_tile_is_zero(a_tile)) {
        return;
    }
    float a[32][32] __attribute__((aligned(128)));
    float b[32][32] __attribute__((aligned(128)));
    sim_unpack_tile(a_tile, a);
    sim_unpack_tile(b_tile, b);
    for (uint32_t i = 0; i < 32u; ++i) {
        const float * ar     = a[i];
        HVX_Vector    acc_qf = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *) acc[i], Q6_V_vzero());
        bool          dirty  = false;
        for (uint32_t k = 0; k < 32u; ++k) {
            const float av = ar[k];
            if (av == 0.0f) continue;
            HVX_Vector va = hvx_vec_splat_f32(av);
            HVX_Vector vb = *(const HVX_Vector *) b[k];
            acc_qf = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf, Q6_Vqf32_vmpy_VsfVsf(va, vb));
            dirty  = true;
        }
        if (dirty) {
            *(HVX_Vector *) acc[i] = Q6_Vsf_equals_Vqf32(acc_qf);
        }
    }
}

static uint32_t sim_row_nz_mask(const float a[32][32]) {
    uint32_t mask = 0u;
    for (uint32_t i = 0; i < 32u; ++i) {
        for (uint32_t k = 0; k < 32u; ++k) {
            if (a[i][k] != 0.0f) { mask |= (1u << i); break; }
        }
    }
    return mask;
}

static void sim_tile_madd_pre_a(float acc[32][32], const float a[32][32], uint32_t a_row_mask, const float b[32][32]) {
    g_hmx_tile_macs++;
    if (a_row_mask == 0u) return;
    uint32_t m = a_row_mask;
    while (m != 0u) {
        const uint32_t i      = (uint32_t) __builtin_ctz(m);
        m                    &= m - 1u;
        const float *  ar     = a[i];
        HVX_Vector     acc_qf = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *) acc[i], Q6_V_vzero());
        for (uint32_t k = 0; k < 32u; k += 4u) {
            acc_qf = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf, Q6_Vqf32_vmpy_VsfVsf(hvx_vec_splat_f32(ar[k + 0u]), *(const HVX_Vector *) b[k + 0u]));
            acc_qf = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf, Q6_Vqf32_vmpy_VsfVsf(hvx_vec_splat_f32(ar[k + 1u]), *(const HVX_Vector *) b[k + 1u]));
            acc_qf = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf, Q6_Vqf32_vmpy_VsfVsf(hvx_vec_splat_f32(ar[k + 2u]), *(const HVX_Vector *) b[k + 2u]));
            acc_qf = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf, Q6_Vqf32_vmpy_VsfVsf(hvx_vec_splat_f32(ar[k + 3u]), *(const HVX_Vector *) b[k + 3u]));
        }
        *(HVX_Vector *) acc[i] = Q6_Vsf_equals_Vqf32(acc_qf);
    }
}

static void sim_exec_hmx_job(hmx_queue_desc_t d) {
    const uint64_t t0 = hexagon_sim_read_pcycles();
    if (g_fast_hmx_bench) {
        if (d.fn == hmx_fa_qk_dot_worker) {
            const hmx_fa_qk_job_t * job = (const hmx_fa_qk_job_t *) d.data;
            const HVX_Vector        v   = Q6_Vh_vsplat_R(0x3400);
            for (size_t r = 0; r < job->n_row_tiles; ++r) {
                HVX_Vector * out = (HVX_Vector *) (job->s_tiles + r * job->n_tiles_per_bc * HMX_FP16_TILE_N_ELMS);
                for (size_t c = 0; c < job->n_col_tiles * 16u; ++c) {
                    out[c] = v;
                }
            }
            g_hmx_tile_macs += (uint64_t) job->n_row_tiles * job->n_col_tiles * job->n_dot_tiles;
        } else if (d.fn == hmx_fa_o_update_worker) {
            const hmx_fa_o_update_job_t * job = (const hmx_fa_o_update_job_t *) d.data;
            g_hmx_tile_macs += (uint64_t) job->n_row_tiles * (job->DV / 32u) * (job->n_col_tiles + 1u);
        } else if (d.fn == hmx_fa_o_norm_worker) {
            const hmx_fa_o_norm_job_t * job = (const hmx_fa_o_norm_job_t *) d.data;
            g_hmx_tile_macs += (uint64_t) job->n_row_tiles * (job->DV / 32u);
        }
        g_hmx_emu_pcycles += (hexagon_sim_read_pcycles() - t0);
        return;
    }

    float acc[32][32] __attribute__((aligned(128)));
    if (d.fn == hmx_fa_qk_dot_worker) {
        const hmx_fa_qk_job_t * job        = (const hmx_fa_qk_job_t *) d.data;
        const float             scale      = (float) ((const __fp16 *) job->hmx_scales)[0];
        const size_t            dot_stride = job->n_dot_tiles * HMX_FP16_TILE_N_ELMS;
        static float            q_unp[2][8][32][32] __attribute__((aligned(128)));
        static float            k_unp[8][32][32]    __attribute__((aligned(128)));
        uint32_t                q_mask[2][8];
        for (size_t r = 0; r < job->n_row_tiles; ++r) {
            const __fp16 * row_tiles = job->q_tiles + r * dot_stride;
            for (size_t k = 0; k < job->n_dot_tiles; ++k) {
                sim_unpack_tile(row_tiles + k * HMX_FP16_TILE_N_ELMS, q_unp[r][k]);
                q_mask[r][k] = sim_row_nz_mask(q_unp[r][k]);
            }
        }
        const __fp16 * col_tiles = job->k_tiles;
        for (size_t c = 0; c < job->n_col_tiles; ++c) {
            for (size_t k = 0; k < job->n_dot_tiles; ++k) {
                sim_unpack_tile(col_tiles + k * HMX_FP16_TILE_N_ELMS, k_unp[k]);
            }
            for (size_t r = 0; r < job->n_row_tiles; ++r) {
                __fp16 * out_tile = job->s_tiles + (r * job->n_tiles_per_bc + c) * HMX_FP16_TILE_N_ELMS;
                memset(acc, 0, sizeof(acc));
                for (size_t k = 0; k < job->n_dot_tiles; ++k) {
                    sim_tile_madd_pre_a(acc, q_unp[r][k], q_mask[r][k], k_unp[k]);
                }
                sim_pack_tile(acc, scale, out_tile);
            }
            col_tiles += dot_stride;
        }
    } else if (d.fn == hmx_fa_o_update_worker) {
        const hmx_fa_o_update_job_t * job      = (const hmx_fa_o_update_job_t *) d.data;
        const float                   scale    = (float) ((const __fp16 *) job->hmx_scales)[0];
        const size_t                  DV_tiles = job->DV / 32u;
        const size_t                  o_stride = job->n_row_tiles_g_br * HMX_FP16_TILE_N_ELMS;
        const size_t                  v_stride = job->n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;
        for (size_t r = 0; r < job->n_row_tiles; ++r) {
            const __fp16 * d_diag     = job->d_tiles + r * HMX_FP16_TILE_N_ELMS;
            const __fp16 * p_tile_in  = job->p_tiles + (r * job->n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
            const __fp16 * o_rc       = job->o_prev + r * HMX_FP16_TILE_N_ELMS;
            const __fp16 * v_tile_in  = job->v_tiles;
            __fp16 *       o_tile_out = job->o_curr + r * HMX_FP16_TILE_N_ELMS;
            for (size_t c = 0; c < DV_tiles; ++c) {
                memset(acc, 0, sizeof(acc));
                sim_tile_madd(acc, d_diag, o_rc);
                for (size_t k = 0; k < job->n_col_tiles; ++k) {
                    sim_tile_madd(acc, p_tile_in + k * HMX_FP16_TILE_N_ELMS,
                                  v_tile_in + k * HMX_FP16_TILE_N_ELMS);
                }
                sim_pack_tile(acc, scale, o_tile_out);
                o_rc       += o_stride;
                v_tile_in  += v_stride;
                o_tile_out += o_stride;
            }
        }
    } else if (d.fn == hmx_fa_o_norm_worker) {
        const hmx_fa_o_norm_job_t * job      = (const hmx_fa_o_norm_job_t *) d.data;
        const float                 scale    = (float) ((const __fp16 *) job->hmx_scales)[0];
        const size_t                DV_tiles = job->DV / 32u;
        const size_t                o_stride = job->n_row_tiles_g_br * HMX_FP16_TILE_N_ELMS;
        for (size_t r = 0; r < job->n_row_tiles; ++r) {
            const __fp16 * d_diag = job->d_tiles + r * HMX_FP16_TILE_N_ELMS;
            const __fp16 * o_rc   = job->o_prev + r * HMX_FP16_TILE_N_ELMS;
            __fp16 *       o_out  = job->o_curr + r * DV_tiles * HMX_FP16_TILE_N_ELMS;
            for (size_t c = 0; c < DV_tiles; ++c) {
                memset(acc, 0, sizeof(acc));
                sim_tile_madd(acc, d_diag, o_rc);
                sim_pack_tile(acc, scale, o_out);
                o_rc  += o_stride;
                o_out += HMX_FP16_TILE_N_ELMS;
            }
        }
    }
    g_hmx_emu_pcycles += (hexagon_sim_read_pcycles() - t0);
}

#define SIM_HMX_Q_CAP 64u
static struct {
    hmx_queue_desc_t ring[SIM_HMX_Q_CAP];
    uint32_t         head;
    uint32_t         tail;
} g_hmx_q;

void hmx_queue_push(hmx_queue_t q, hmx_queue_desc_t d) {
    (void) q;
    g_hmx_q.ring[g_hmx_q.tail & (SIM_HMX_Q_CAP - 1u)] = d;
    g_hmx_q.tail++;
}

void hmx_queue_pop(hmx_queue_t q) {
    (void) q;
    if (g_hmx_q.head == g_hmx_q.tail) return;
    hmx_queue_desc_t d = g_hmx_q.ring[g_hmx_q.head & (SIM_HMX_Q_CAP - 1u)];
    g_hmx_q.head++;
    sim_exec_hmx_job(d);
}

// ============================================================================
// DDR buffers for full Qwen4 shape: kv=16128, M=6, D=256, G=8, Hkv=2
// ============================================================================
#define MAX_NEK1 16384u
#define MAX_D    256u
#define MAX_M    6u
#define MAX_G    8u
#define MAX_HKV  2u

static uint8_t * g_ddr_spad;
static float *   g_q_f32;
static __fp16 *  g_k_f16;
static __fp16 *  g_v_f16;
static uint8_t * g_k_q8;
static uint8_t * g_v_q8;
static __fp16 *  g_mask_f16;
static float *   g_dst_a;
static float *   g_dst_b;

static void quantize_rows_q8_0(uint8_t * dst, const __fp16 * src, uint32_t nrows, uint32_t D) {
    const uint32_t nb        = D / 32u;
    const size_t   row_bytes = (size_t) nb * sizeof(block_q8_0);
    for (uint32_t r = 0; r < nrows; ++r) {
        block_q8_0 * br = (block_q8_0 *) (dst + (size_t) r * row_bytes);
        for (uint32_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) {
                float v = fabsf((float) src[(size_t) r * D + b * 32u + j]);
                if (v > amax) amax = v;
            }
            const float d  = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            br[b].d        = (ggml_fp16_t) ((union { __fp16 h; uint16_t u; }){ .h = (__fp16) d }).u;
            for (uint32_t j = 0; j < 32u; ++j) {
                int qv = (int) lrintf((float) src[(size_t) r * D + b * 32u + j] * id);
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                br[b].qs[j] = (int8_t) qv;
            }
        }
    }
}

static void init_qkv(uint32_t M, uint32_t G, uint32_t Hkv, uint32_t D, uint32_t nek1, bool is_q8, bool bench_fast) {
    uint32_t rng = 0x9e3779b9u;
    for (uint32_t i = 0; i < M * G * Hkv * D; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        g_q_f32[i] = ((float) ((int32_t) (rng & 1023u) - 512)) * 0.002f;
    }
    if (bench_fast) {
        return;
    }
    const uint32_t n_tpl = 64u;
    const size_t   q8_rb = (size_t) (D / 32u) * sizeof(block_q8_0);
    for (uint32_t i = 0; i < n_tpl * D; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        g_k_f16[i] = (__fp16) (((float) ((int32_t) (rng & 1023u) - 512)) * 0.002f);
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        g_v_f16[i] = (__fp16) (((float) ((int32_t) (rng & 1023u) - 512)) * 0.002f);
    }
    if (is_q8) {
        quantize_rows_q8_0(g_k_q8, g_k_f16, n_tpl, D);
        quantize_rows_q8_0(g_v_q8, g_v_f16, n_tpl, D);
    }
    for (uint32_t h = 0; h < Hkv; ++h) {
        for (uint32_t r = (h == 0 ? n_tpl : 0u); r < nek1; ++r) {
            const uint32_t src_r = (r * 37u + h * 13u + (r >> 7)) & (n_tpl - 1u);
            const size_t   row_i = (size_t) h * nek1 + r;
            if (is_q8) {
                memcpy(g_k_q8 + row_i * q8_rb, g_k_q8 + (size_t) src_r * q8_rb, q8_rb);
                memcpy(g_v_q8 + row_i * q8_rb, g_v_q8 + (size_t) src_r * q8_rb, q8_rb);
            } else {
                sim_dma_copy((uint8_t *) (g_k_f16 + row_i * D), (const uint8_t *) (g_k_f16 + (size_t) src_r * D), (size_t) D * sizeof(__fp16));
                sim_dma_copy((uint8_t *) (g_v_f16 + row_i * D), (const uint8_t *) (g_v_f16 + (size_t) src_r * D), (size_t) D * sizeof(__fp16));
            }
        }
    }
}

// Realistic Qwen4 QSA multi-row mask:
// Each query row selects 514 4-token blocks (2051 active tokens: 512 full + partial boundary = 3):
//   - First 8 blocks (attention sinks)
//   - Last 64 blocks (local window, causal per query row)
//   - Remaining 442 blocks: ~75% shared core + ~25% per-query drift (clustered + scattered,
//     reflecting real B=6 speculative verify overlap where union has ~650-780 active blk4s
//     with frequent 1-2 block gaps).
static uint32_t fill_realistic_qwen4_qsa_mask(uint32_t M, uint32_t nek1, bool include_bias) {
    const uint32_t n_blk4 = (nek1 + 3u) >> 2;
    const union { uint16_t u; __fp16 h; } ninf = { .u = 0xfc00u };
    const union { uint16_t u; __fp16 h; } zero = { .u = 0x0000u };
    const union { uint16_t u; __fp16 h; } bias = { .u = 0xb800u };

    static uint8_t shared_blk[MAX_NEK1 >> 2];
    static uint8_t row_blk[MAX_NEK1 >> 2];
    static uint8_t union_blk[MAX_NEK1 >> 2];
    memset(shared_blk, 0, n_blk4);
    memset(union_blk, 0, n_blk4);

    // Attention sinks (first 8 blk4s) + local window (last 64 blk4s)
    for (uint32_t b = 0; b < 8u && b < n_blk4; ++b) shared_blk[b] = 1;
    const uint32_t win_lo = (n_blk4 > 64u) ? (n_blk4 - 64u) : 0u;
    for (uint32_t b = win_lo; b < n_blk4; ++b) shared_blk[b] = 1;

    // 320 shared semantic blocks (mix of short 1..3 blk bursts with 1..4 blk gaps + scattered)
    uint32_t rng = 0x51a7c3d1u ^ (nek1 * 17u);
    uint32_t n_shared = 72u;
    while (n_shared < 392u && n_shared < n_blk4) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        uint32_t b = 8u + (rng % (win_lo > 8u ? (win_lo - 8u) : 1u));
        // Add a short semantic cluster (1..2 blks) and sometimes a nearby blk with gap 1 or 2
        if (!shared_blk[b]) { shared_blk[b] = 1; n_shared++; }
        if ((rng & 3u) != 0u && b + 2u < win_lo && !shared_blk[b + 2u] && n_shared < 392u) {
            shared_blk[b + 2u] = 1; n_shared++;
        }
        if ((rng & 7u) == 0u && b + 5u < win_lo && !shared_blk[b + 5u] && n_shared < 392u) {
            shared_blk[b + 5u] = 1; n_shared++;
        }
    }

    for (uint32_t r = 0; r < M; ++r) {
        memcpy(row_blk, shared_blk, n_blk4);
        uint32_t cnt = n_shared;
        uint32_t rrng = 0x2468ace1u + r * 0x9e3779b1u + nek1;
        // Per-query distinct picks up to 514 blocks (~76% overlap across M=6)
        while (cnt < 514u && cnt < n_blk4) {
            rrng ^= rrng << 13; rrng ^= rrng >> 17; rrng ^= rrng << 5;
            uint32_t b = 8u + (rrng % (win_lo > 8u ? (win_lo - 8u) : 1u));
            if (!row_blk[b]) {
                row_blk[b] = 1;
                cnt++;
            }
        }
        const uint32_t causal_end = nek1 - (M - 1u - r);
        for (uint32_t c = 0; c < nek1; ++c) {
            const uint32_t b = c >> 2;
            if (c < causal_end && row_blk[b]) {
                union_blk[b] = 1;
                g_mask_f16[(size_t) r * nek1 + c] = (include_bias && ((r + c) & 31u) == 0u) ? bias.h : zero.h;
            } else {
                g_mask_f16[(size_t) r * nek1 + c] = ninf.h;
            }
        }
    }

    uint32_t union_cnt = 0;
    for (uint32_t b = 0; b < n_blk4; ++b) union_cnt += union_blk[b];
    return union_cnt * 4u;
}

// ============================================================================
// 32K+ multi-stripe QSA mask retention regression
//
// fa_scan_compact_sparse_runs() used to split masks wider than
// FA_SPARSE_MAX_STRIPE_COLS (32768) into stripes, re-DMA the mask in pass 2
// and fall back to the scalar L1-staged compactor.  When the full mask fits
// in the VTCM stripe scratch it is now DMA'd once, scanned in place and
// compacted as a single stripe (batched HVX vgather fast path).  These cases
// pin down:
//   - exact compacted-mask output vs the original mask,
//   - single-pass mask DMA bytes for the retained path,
//   - unchanged single-stripe boundary behavior,
//   - the legacy multi-stripe fallback still works and produces the same mask.
// ============================================================================
#define MS_MAX_ROWS 6u
#define MS_MAX_NEK1 34048u
#define MS_MAX_BLK4 (MS_MAX_NEK1 >> 2)

// Position-dependent finite non-zero fp16 bias in [0.5, 1.0): catches vgather lane
// mis-indexing / zeroed active lanes that a binary {0.0, -inf} mask would not expose.
static uint16_t ms_active_bias_bits(uint32_t r, uint32_t c) {
    return (uint16_t) (0x3800u | ((c * 37u + r * 101u) & 0x3ffu));
}

static uint32_t fill_multistripe_qsa_mask(__fp16 * dst, uint32_t M, uint32_t nek1) {
    const uint32_t n_blk4 = (nek1 + 3u) >> 2;
    const union { uint16_t u; __fp16 h; } ninf = { .u = 0xfc00u };
    static uint8_t shared_blk[MS_MAX_BLK4];
    static uint8_t row_blk[MS_MAX_BLK4];
    memset(shared_blk, 0, n_blk4);
    for (uint32_t b = 0; b < 8u && b < n_blk4; ++b) shared_blk[b] = 1;
    const uint32_t win_lo = (n_blk4 > 64u) ? (n_blk4 - 64u) : 0u;
    for (uint32_t b = win_lo; b < n_blk4; ++b) shared_blk[b] = 1;

    uint32_t rng      = 0x51a7c3d1u ^ (nek1 * 17u);
    uint32_t n_shared = 72u;
    while (n_shared < 392u && n_shared < n_blk4) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const uint32_t b = 8u + (rng % (win_lo > 8u ? (win_lo - 8u) : 1u));
        if (!shared_blk[b]) { shared_blk[b] = 1; n_shared++; }
        if ((rng & 3u) != 0u && b + 2u < win_lo && !shared_blk[b + 2u] && n_shared < 392u) {
            shared_blk[b + 2u] = 1; n_shared++;
        }
        if ((rng & 7u) == 0u && b + 5u < win_lo && !shared_blk[b + 5u] && n_shared < 392u) {
            shared_blk[b + 5u] = 1; n_shared++;
        }
    }

    for (uint32_t r = 0; r < M; ++r) {
        memcpy(row_blk, shared_blk, n_blk4);
        uint32_t cnt  = n_shared;
        uint32_t rrng = 0x2468ace1u + r * 0x9e3779b1u + nek1;
        while (cnt < 514u && cnt < n_blk4) {
            rrng ^= rrng << 13; rrng ^= rrng >> 17; rrng ^= rrng << 5;
            const uint32_t b = 8u + (rrng % (win_lo > 8u ? (win_lo - 8u) : 1u));
            if (!row_blk[b]) { row_blk[b] = 1; cnt++; }
        }
        const uint32_t causal_end = nek1 - (M - 1u - r);
        for (uint32_t c = 0; c < nek1; ++c) {
            const uint32_t b = c >> 2;
            if (c < causal_end && row_blk[b]) {
                const union { uint16_t u; __fp16 h; } ab = { .u = ms_active_bias_bits(r, c) };
                dst[(size_t) r * nek1 + c] = ab.h;
            } else {
                dst[(size_t) r * nek1 + c] = ninf.h;
            }
        }
    }

    uint32_t union_toks = 0u;
    for (uint32_t c = 0; c < nek1; ++c) {
        for (uint32_t r = 0; r < M; ++r) {
            const union { __fp16 h; uint16_t u; } v = { .h = dst[(size_t) r * nek1 + c] };
            if (v.u != 0xfc00u) { union_toks++; break; }
        }
    }
    return union_toks;
}

static void fill_multistripe_dense_mask(__fp16 * dst, uint32_t M, uint32_t nek1) {
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < nek1; ++c) {
            const union { uint16_t u; __fp16 h; } ab = { .u = ms_active_bias_bits(r, c) };
            dst[(size_t) r * nek1 + c] = ab.h;
        }
    }
}

typedef struct {
    uint32_t n_chunks;
    uint32_t n_runs;
    uint32_t tot_rows;
    uint32_t n_active_blocks;
    uint32_t ref_mismatches;
    size_t   chunk_mask_elems;
    uint64_t mask_dma_bytes;
    uint32_t mask_dma_descs;
    uint64_t total_dma_bytes;
    uint64_t pcycles;
    bool     dense_scanned;
    bool     mask_base_is_dst;
} ms_scan_result_t;

static void ms_scan_once(
        uint8_t * vtcm_base, uint32_t n_hvx,
        const __fp16 * mask, uint32_t M, uint32_t nek1, uint32_t Bc,
        size_t scratch_bytes, uint32_t max_active_budget, uint32_t gap_bridge,
        __fp16 * dst, size_t dst_bytes, ms_scan_result_t * res) {
    struct hmx_fa_ddr_spad * const ddr = (struct hmx_fa_ddr_spad *) g_ddr_spad;
    const size_t mask_row_stride  = hex_align_up((size_t) Bc * sizeof(__fp16), 128u) / sizeof(__fp16);
    const size_t chunk_mask_elems = (size_t) M * mask_row_stride;

    struct htp_tensor tm;
    memset(&tm, 0, sizeof(tm));
    tm.type  = HTP_TYPE_F16;
    tm.ne[0] = nek1; tm.ne[1] = M; tm.ne[2] = 1; tm.ne[3] = 1;
    tm.nb[0] = sizeof(__fp16);
    tm.nb[1] = (size_t) nek1 * sizeof(__fp16);
    tm.nb[2] = (size_t) M * tm.nb[1];
    tm.nb[3] = tm.nb[2];
    tm.data  = (dma_addr_t) (uintptr_t) mask;

    static dma_queue dq;
    memset(&dq, 0, sizeof(dq));
    g_sim_dma_cap = 256u;
    g_sim_mask_lo = (uint64_t) (uintptr_t) mask;
    g_sim_mask_hi = g_sim_mask_lo + (uint64_t) M * tm.nb[1];

    size_t   chunk_elems_out = 0u;
    __fp16 * mask_base       = NULL;
    uint32_t n_active        = 0u;
    bool     dense_scanned   = false;
    const uint32_t n_kv_blocks = (nek1 + Bc - 1u) / Bc;

    const uint64_t t0 = hexagon_sim_read_pcycles();
    const uint32_t n_chunks = fa_scan_compact_sparse_runs(
        (work_queue_t) (uintptr_t) 1, n_hvx, &dq, &tm,
        0u, M, 0u, nek1, Bc,
        FA_SPARSE_MAX_RUNS_PER_CHK, max_active_budget, gap_bridge,
        vtcm_base, scratch_bytes,
        dst, dst_bytes,
        NULL, 0u,
        mask_row_stride,
        ddr->sparse_runs, ddr->sparse_chunk_run_begin, ddr->sparse_chunk_kv_rows,
        &chunk_elems_out, &mask_base,
        n_kv_blocks, ddr->active_blocks, ddr->block_all_zero, &n_active, &dense_scanned);
    const uint64_t dt = hexagon_sim_read_pcycles() - t0;

    CHECK(dma_queue_empty(&dq) && dq.overflows == 0u,
          "nek1=%u: DMA left pending=%u, overflows=%u",
          (unsigned) nek1, (unsigned) dma_queue_depth(&dq), (unsigned) dq.overflows);

    uint32_t n_runs = 0u, tot_rows = 0u, ref_bad = 0u;
    if (n_chunks > 0u) {
        static uint32_t cols[4096];
        static uint8_t covered[MS_MAX_NEK1];
        memset(covered, 0, nek1);
        n_runs = ddr->sparse_chunk_run_begin[n_chunks];
        for (uint32_t ch = 0; ch < n_chunks; ++ch) {
            const uint32_t rb = ddr->sparse_chunk_run_begin[ch];
            const uint32_t re = ddr->sparse_chunk_run_begin[ch + 1u];
            uint32_t ncols = 0u;
            for (uint32_t ri = rb; ri < re; ++ri) {
                const uint32_t rs = ddr->sparse_runs[ri].start;
                const uint32_t rl = ddr->sparse_runs[ri].len;
                if (rl == 0u || rs >= nek1 || rl > nek1 - rs) { ref_bad++; continue; }
                for (uint32_t k = 0; k < rl; ++k) {
                    if (covered[rs + k]) ref_bad++;
                    covered[rs + k] = 1u;
                    if (ncols < 4096u) cols[ncols] = rs + k;
                    ncols++;
                }
            }
            if (ncols != ddr->sparse_chunk_kv_rows[ch]) ref_bad++;
            if (ncols > 4096u || ncols > Bc) { ref_bad += ncols; continue; }
            for (uint32_t r = 0; r < M; ++r) {
                const __fp16 * const src_row = mask + (size_t) r * nek1;
                const __fp16 * const dst_row = dst + (size_t) ch * chunk_mask_elems +
                                               (size_t) r * mask_row_stride;
                for (uint32_t k = 0; k < ncols; ++k) {
                    const union { __fp16 h; uint16_t u; } e = { .h = src_row[cols[k]] };
                    const union { __fp16 h; uint16_t u; } a = { .h = dst_row[k] };
                    if (e.u != a.u) ref_bad++;
                }
            }
        }
        // An omitted live key would otherwise be absent from both sides of the
        // run-derived value check. Gap bridging may legally include masked keys.
        for (uint32_t c = 0; c < nek1; ++c) {
            if (covered[c]) continue;
            for (uint32_t r = 0; r < M; ++r) {
                const union { __fp16 h; uint16_t u; } e = { .h = mask[(size_t) r * nek1 + c] };
                if (e.u != 0xfc00u) { ref_bad++; break; }
            }
        }
        for (uint32_t ch = 0; ch < n_chunks; ++ch) tot_rows += ddr->sparse_chunk_kv_rows[ch];
    }

    if (res != NULL) {
        res->n_chunks         = n_chunks;
        res->n_runs           = n_runs;
        res->tot_rows         = tot_rows;
        res->n_active_blocks  = n_active;
        res->ref_mismatches   = ref_bad;
        res->chunk_mask_elems = chunk_elems_out;
        res->mask_dma_bytes   = dq.mask_bytes;
        res->mask_dma_descs   = dq.mask_descs;
        res->total_dma_bytes  = dq.total_bytes;
        res->pcycles          = dt;
        res->dense_scanned    = dense_scanned;
        res->mask_base_is_dst = (mask_base == dst);
    }
}

static void multistripe_mask_retention(uint8_t * vtcm_base, size_t vtcm_budget, uint32_t n_hvx) {
    printf("\n--- [4] 32K+ Multi-Stripe QSA Mask Retention (M=%u, Qwen4 D=%u layout) ---\n",
           (unsigned) MS_MAX_ROWS, (unsigned) MAX_D);
    __fp16 * const mask = (__fp16 *) memalign(
        128u, hex_round_up((size_t) MS_MAX_ROWS * MS_MAX_NEK1 * sizeof(__fp16), 128u));
    CHECK(mask != NULL, "multistripe mask alloc failed");
    if (mask == NULL) return;

    size_t Br = 0u, Bc_s = 0u;
    const int rc_find = hmx_fa_find_chunk_size(&Br, &Bc_s, MAX_G, MAX_D, MAX_D, MS_MAX_ROWS,
                                               MS_MAX_NEK1, vtcm_budget, n_hvx,
                                               true, true, false, 16u, 1u);
    CHECK(rc_find == 0, "multistripe find_chunk_size failed (%d)", rc_find);
    if (rc_find != 0) { free(mask); return; }
    const uint32_t Bc = (uint32_t) Bc_s;
    const size_t k_tile_bytes  = hex_align_up((size_t) Bc * MAX_D * sizeof(__fp16), 2048u);
    const size_t scratch_bytes = 2u * k_tile_bytes;   // factx.k_tile_bytes * (pipeline ? 2 : 1)

    const size_t row_cap_a = (scratch_bytes / MS_MAX_ROWS) & ~(size_t) 127u;
    const size_t row_cap_b = (size_t) DMA_MAX_2D_ROW_SIZE & ~(size_t) 127u;
    const size_t max_row_stride_cap = (row_cap_a < row_cap_b) ? row_cap_a : row_cap_b;
    uint32_t max_stripe_cols = (uint32_t) ((max_row_stride_cap / sizeof(__fp16)) & ~(size_t) 63u);
    if (max_stripe_cols > FA_SPARSE_MAX_STRIPE_COLS) max_stripe_cols = FA_SPARSE_MAX_STRIPE_COLS;
    // #601 aligns stripes down to Bc only after nek1 exceeds the raw capacity.

    __fp16 * const dst_a = (__fp16 *) (vtcm_base + (2u << 20));
    const size_t dst_bytes = 1u << 20;

    printf("  Qwen4 layout: Br/Bc=%zu/%u, scratch=%zu B, max_stripe_cols=%u (FA_SPARSE_MAX_STRIPE_COLS=%u)\n",
           Br, (unsigned) Bc, scratch_bytes, (unsigned) max_stripe_cols,
           (unsigned) FA_SPARSE_MAX_STRIPE_COLS);

    const struct { const char * name; uint32_t nek1; bool legacy; bool dense; bool exact_fit; } cases[] = {
        { "single-stripe-edge", max_stripe_cols,      false, false, false },
        { "multi-stripe-edge ", max_stripe_cols + 1u, false, false, false },
        { "32K-33792-retain  ", 33792u,               false, false, false },
        { "32K-34048-retain  ", 34048u,               false, false, false },
        { "32K-33793-odd     ", 33793u,               false, false, false },
        { "32K-33793-no-vg   ", 33793u,               false, false, true  },
        { "32K-33792-dense   ", 33792u,               false, true,  false },
        { "32K-33792-legacy  ", 33792u,               true,  false, false },
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const uint32_t nek1 = cases[i].nek1;
        uint32_t union_toks;
        if (cases[i].dense) {
            fill_multistripe_dense_mask(mask, MS_MAX_ROWS, nek1);
            union_toks = nek1;
        } else {
            union_toks = fill_multistripe_qsa_mask(mask, MS_MAX_ROWS, nek1);
        }
        const uint32_t gap    = (nek1 >= 6144u) ? FA_SPARSE_GAP_BRIDGE_BLK4 : 0u;
        const uint32_t budget = (uint32_t) (((uint64_t) nek1 * 75u) / 100u);
        // Exact fit retains all rows but leaves no scratch for HVX vgather.
        const size_t padded_row = hex_round_up((size_t) nek1 * sizeof(__fp16), 128u);
        const size_t scratch_case = cases[i].exact_fit ? padded_row * MS_MAX_ROWS :
            (cases[i].legacy ? 300000u : scratch_bytes);

        ms_scan_result_t r;
        memset(&r, 0, sizeof(r));
        ms_scan_once(vtcm_base, n_hvx, mask, MS_MAX_ROWS, nek1, Bc,
                     scratch_case, budget, gap, dst_a, dst_bytes, &r);

        const uint64_t one_pass_bytes = (uint64_t) MS_MAX_ROWS * (uint64_t) nek1 * sizeof(__fp16);
        const bool expect_retained = (nek1 > max_stripe_cols) && padded_row <= DMA_MAX_2D_ROW_SIZE &&
            padded_row <= scratch_case / MS_MAX_ROWS;
        const uint32_t exp_n_kv_blocks = (nek1 + Bc - 1u) / Bc;

        printf("  %s | nek1=%5u union=%5u | ch=%2u runs=%4u rows=%5u | maskDMA=%7llu B | cyc=%9llu | mism=%u | expect_retained=%d | dense=%d\n",
               cases[i].name, (unsigned) nek1, (unsigned) union_toks,
               (unsigned) r.n_chunks, (unsigned) r.n_runs, (unsigned) r.tot_rows,
               (unsigned long long) r.mask_dma_bytes, (unsigned long long) r.pcycles,
               (unsigned) r.ref_mismatches, expect_retained ? 1 : 0, r.dense_scanned ? 1 : 0);

        if (!cases[i].legacy) {
            CHECK(r.mask_dma_descs == 1u, "%s nek1=%u: mask DMA descriptors %u != 1",
                  cases[i].name, (unsigned) nek1, (unsigned) r.mask_dma_descs);
            CHECK(r.mask_dma_bytes == one_pass_bytes,
                  "%s nek1=%u: mask DMA %llu B != single pass %llu B (expected single-pass mask read)",
                  cases[i].name, (unsigned) nek1,
                  (unsigned long long) r.mask_dma_bytes, (unsigned long long) one_pass_bytes);
        }

        if (cases[i].dense) {
            // Dense bailout under retain_full_mask: the scan must bail out without extra DMA
            // and classify all blocks from the already-retained full mask.
            CHECK(expect_retained, "%s: dense bailout case must exercise retain_full_mask", cases[i].name);
            CHECK(r.n_chunks == 0u, "%s nek1=%u: dense case should bail out (ch=%u)",
                  cases[i].name, (unsigned) nek1, (unsigned) r.n_chunks);
            CHECK(r.dense_scanned, "%s nek1=%u: dense_scanned flag not set", cases[i].name, (unsigned) nek1);
            CHECK(r.n_active_blocks == exp_n_kv_blocks,
                  "%s nek1=%u: dense active blocks %u != %u",
                  cases[i].name, (unsigned) nek1, (unsigned) r.n_active_blocks, (unsigned) exp_n_kv_blocks);
            continue;
        }

        CHECK(r.n_chunks > 0u, "%s nek1=%u: sparse scan unexpectedly bailed out", cases[i].name, (unsigned) nek1);
        CHECK(r.ref_mismatches == 0u, "%s nek1=%u: %u compacted mask mismatches vs reference",
              cases[i].name, (unsigned) nek1, (unsigned) r.ref_mismatches);
        CHECK(r.chunk_mask_elems == (size_t) MS_MAX_ROWS *
              (hex_align_up((size_t) Bc * sizeof(__fp16), 128u) / sizeof(__fp16)),
              "%s nek1=%u: chunk_mask_elems=%zu", cases[i].name, (unsigned) nek1, r.chunk_mask_elems);
        CHECK(r.mask_base_is_dst, "%s nek1=%u: compacted mask not written to vtcm_mask_dst",
              cases[i].name, (unsigned) nek1);
        if (cases[i].legacy) {
            CHECK(r.mask_dma_bytes >= (one_pass_bytes * 3u) / 2u,
                  "%s nek1=%u: legacy fallback mask DMA %llu B expected >1.5x %llu B",
                  cases[i].name, (unsigned) nek1,
                  (unsigned long long) r.mask_dma_bytes, (unsigned long long) one_pass_bytes);
        }
    }
    free(mask);
}

static void multistripe_skip_empty_stripes(uint8_t * vtcm_base, uint32_t n_hvx) {
    printf("\n--- [6] Multi-Stripe Pass 2 Empty-Stripe Skipping (32K..128K Sink+Local / Boundary) ---\n");
    const uint32_t max_m    = 16u;
    const uint32_t max_nek1 = 131072u;
    const uint32_t Bc       = 1024u;
    const size_t   mask_row_stride  = hex_align_up((size_t) Bc * sizeof(__fp16), 128u) / sizeof(__fp16);
    const size_t   dst_bytes        = 1u << 20;
    __fp16 * const dst              = (__fp16 *) (vtcm_base + (2u << 20));
    __fp16 * const mask             = (__fp16 *) memalign(
        128u, hex_round_up((size_t) max_m * max_nek1 * sizeof(__fp16), 128u));
    CHECK(mask != NULL, "skip-empty-stripes mask alloc failed");
    if (mask == NULL) return;

    const struct {
        const char * name;
        uint32_t     nek1;
        uint32_t     M;
        size_t       scratch_bytes;
        uint32_t     n_ranges;
        uint32_t     ranges[3][2];
        uint32_t     exp_p2_stripes;
    } cases[] = {
        { "32K-M8-sink+loc ",  32768u,  8u, 128u << 10, 2u, { { 0u,   64u }, {  32512u,  32768u }, { 0u, 0u } }, 2u },
        { "64K-M8-sink+loc ",  65536u,  8u, 128u << 10, 2u, { { 0u,   64u }, {  65280u,  65536u }, { 0u, 0u } }, 2u },
        { "128K-M8-sink+loc", 131072u,  8u, 128u << 10, 2u, { { 0u,   64u }, { 130816u, 131072u }, { 0u, 0u } }, 2u },
        { "128K-M16-sink+lo", 131072u, 16u,   1u << 20, 2u, { { 0u,  128u }, { 130560u, 131072u }, { 0u, 0u } }, 2u },
        { "64K-M8-head-only",  65536u,  8u, 128u << 10, 1u, { { 0u,  128u }, {      0u,      0u }, { 0u, 0u } }, 1u },
        { "64K-M8-tail-only",  65536u,  8u, 128u << 10, 1u, { { 65408u, 65536u }, { 0u,      0u }, { 0u, 0u } }, 1u },
        { "64K-M8-cross-bdy",  65536u,  8u, 128u << 10, 3u, { { 0u,   32u }, {  24560u,  24592u }, { 65504u, 65536u } }, 4u },
    };

    printf("  %-16s | %6s %2s | %7s | %8s | %8s | %9s | %9s | %4s\n",
           "Case", "nek1", "M", "P2/Tot", "P2-KiB", "Tot-KiB", "ScanP2", "TotCyc", "mism");

    struct hmx_fa_ddr_spad * const ddr = (struct hmx_fa_ddr_spad *) g_ddr_spad;
    static uint8_t  covered[131072u];
    static uint32_t cols[4096u];

    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const uint32_t nek1 = cases[ci].nek1;
        const uint32_t M    = cases[ci].M;
        const size_t   sc   = cases[ci].scratch_bytes;

        // Fill -inf then paint active ranges with position-dependent finite fp16 bias.
        uint16_t * const m_u16 = (uint16_t *) mask;
        const size_t     n_el  = (size_t) M * nek1;
        for (size_t k = 0u; k < n_el; ++k) {
            m_u16[k] = 0xfc00u;
        }
        for (uint32_t ri = 0u; ri < cases[ci].n_ranges; ++ri) {
            const uint32_t lo = cases[ci].ranges[ri][0];
            const uint32_t hi = cases[ci].ranges[ri][1];
            for (uint32_t r = 0u; r < M; ++r) {
                for (uint32_t c = lo; c < hi; ++c) {
                    m_u16[(size_t) r * nek1 + c] = ms_active_bias_bits(r, c);
                }
            }
        }

        const size_t row_cap_a = (sc / M) & ~(size_t) 127u;
        const size_t row_cap_b = (size_t) DMA_MAX_2D_ROW_SIZE & ~(size_t) 127u;
        const size_t max_row_stride_cap = (row_cap_a < row_cap_b) ? row_cap_a : row_cap_b;
        uint32_t     max_stripe_cols    = (uint32_t) ((max_row_stride_cap / sizeof(__fp16)) & ~(size_t) 63u);
        if (max_stripe_cols > FA_SPARSE_MAX_STRIPE_COLS) max_stripe_cols = FA_SPARSE_MAX_STRIPE_COLS;
        const uint32_t n_stripes   = (nek1 + max_stripe_cols - 1u) / max_stripe_cols;
        const uint64_t pass1_bytes = (uint64_t) M * (uint64_t) nek1 * sizeof(__fp16);
        const uint64_t exp_p2_b    = (uint64_t) cases[ci].exp_p2_stripes * (uint64_t) M * (uint64_t) max_stripe_cols * sizeof(__fp16);

        struct htp_tensor tm;
        memset(&tm, 0, sizeof(tm));
        tm.type  = HTP_TYPE_F16;
        tm.ne[0] = nek1; tm.ne[1] = M; tm.ne[2] = 1u; tm.ne[3] = 1u;
        tm.nb[0] = sizeof(__fp16);
        tm.nb[1] = (size_t) nek1 * sizeof(__fp16);
        tm.nb[2] = (size_t) M * tm.nb[1];
        tm.nb[3] = tm.nb[2];
        tm.data  = (dma_addr_t) (uintptr_t) mask;

        static dma_queue dq;
        memset(&dq, 0, sizeof(dq));
        memset(&g_prof, 0, sizeof(g_prof));
        g_sim_dma_cap = 256u;
        g_sim_mask_lo = (uint64_t) (uintptr_t) mask;
        g_sim_mask_hi = g_sim_mask_lo + (uint64_t) M * tm.nb[1];

        size_t   chk_elems = 0u;
        __fp16 * mask_base = NULL;
        const uint32_t budget = (uint32_t) (((uint64_t) nek1 * 75u) / 100u);
        const uint64_t t0 = hexagon_sim_read_pcycles();
        const uint32_t n_chunks = fa_scan_compact_sparse_runs(
            (work_queue_t) (uintptr_t) 1, n_hvx, &dq, &tm,
            0u, M, 0u, nek1, Bc,
            FA_SPARSE_MAX_RUNS_PER_CHK, budget, FA_SPARSE_GAP_BRIDGE_BLK4,
            vtcm_base, sc,
            dst, dst_bytes,
            NULL, 0u,
            mask_row_stride,
            ddr->sparse_runs, ddr->sparse_chunk_run_begin, ddr->sparse_chunk_kv_rows,
            &chk_elems, &mask_base,
            0u, NULL, NULL, NULL, NULL);
        const uint64_t dt = hexagon_sim_read_pcycles() - t0;

        const uint32_t pass2_descs = (dq.mask_descs >= n_stripes) ? (dq.mask_descs - n_stripes) : 0u;
        const uint64_t pass2_bytes = (dq.mask_bytes >= pass1_bytes) ? (dq.mask_bytes - pass1_bytes) : 0u;

        uint32_t mism = 0u;
        if (n_chunks > 0u && mask_base != NULL) {
            memset(covered, 0, nek1);
            for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                const uint32_t rb = ddr->sparse_chunk_run_begin[ch];
                const uint32_t re = ddr->sparse_chunk_run_begin[ch + 1u];
                uint32_t ncols = 0u;
                for (uint32_t ri = rb; ri < re; ++ri) {
                    const uint32_t rs = ddr->sparse_runs[ri].start;
                    const uint32_t rl = ddr->sparse_runs[ri].len;
                    if (rl == 0u || rs >= nek1 || rl > nek1 - rs) { mism++; continue; }
                    for (uint32_t k = 0u; k < rl; ++k) {
                        if (covered[rs + k]) mism++;
                        covered[rs + k] = 1u;
                        if (ncols < 4096u) cols[ncols] = rs + k;
                        ncols++;
                    }
                }
                if (ncols != ddr->sparse_chunk_kv_rows[ch]) mism++;
                if (ncols > 4096u || ncols > Bc) { mism += ncols; continue; }
                for (uint32_t r = 0u; r < M; ++r) {
                    const uint16_t * const src_row = m_u16 + (size_t) r * nek1;
                    const uint16_t * const dst_row = ((const uint16_t *) mask_base) +
                                                     (size_t) ch * chk_elems + (size_t) r * mask_row_stride;
                    for (uint32_t k = 0u; k < ncols; ++k) {
                        if (src_row[cols[k]] != dst_row[k]) mism++;
                    }
                }
            }
            for (uint32_t c = 0u; c < nek1; ++c) {
                if (covered[c]) continue;
                for (uint32_t r = 0u; r < M; ++r) {
                    if (m_u16[(size_t) r * nek1 + c] != 0xfc00u) { mism++; break; }
                }
            }
        } else {
            mism = 1u;
        }

        printf("  %-16s | %6u %2u | %3u/%-3u | %8llu | %8llu | %9llu | %9llu | %4u\n",
               cases[ci].name, (unsigned) nek1, (unsigned) M,
               (unsigned) pass2_descs, (unsigned) n_stripes,
               (unsigned long long) (pass2_bytes >> 10),
               (unsigned long long) (dq.mask_bytes >> 10),
               (unsigned long long) g_prof.scan_p2_cyc,
               (unsigned long long) dt,
               (unsigned) mism);

        CHECK(n_stripes > 1u, "%s: expected multi-stripe (got %u)", cases[ci].name, (unsigned) n_stripes);
        CHECK(dma_queue_empty(&dq) && dq.overflows == 0u, "%s: DMA error pending=%u ovf=%u",
              cases[ci].name, (unsigned) dma_queue_depth(&dq), (unsigned) dq.overflows);
        CHECK(n_chunks > 0u, "%s: sparse scan unexpectedly bailed out", cases[ci].name);
        CHECK(mism == 0u, "%s: %u compacted mask mismatches", cases[ci].name, (unsigned) mism);
        CHECK(pass2_descs == cases[ci].exp_p2_stripes,
              "%s: Pass 2 mask DMA descriptors %u != expected %u (empty middle stripes not skipped)",
              cases[ci].name, (unsigned) pass2_descs, (unsigned) cases[ci].exp_p2_stripes);
        CHECK(pass2_bytes == exp_p2_b,
              "%s: Pass 2 mask DMA bytes %llu != expected %llu",
              cases[ci].name, (unsigned long long) pass2_bytes, (unsigned long long) exp_p2_b);
    }
    free(mask);
}

typedef struct {
    uint64_t hvx_ctrl_pcycles;   // pure HVX + control (excludes sim_dma_copy & HMX emu)
    uint64_t hvx_dma_pcycles;    // HVX + sim_dma_copy (excludes HMX emu)
    uint64_t total_dma_bytes;
    uint64_t mask_dma_bytes;
    uint32_t total_dma_descs;
    uint32_t drain_zeros;
    uint32_t max_inflight;
    uint64_t hmx_macs;
    uint32_t Br;
    uint32_t Bc;
    phase_prof_t prof;
} run_stats_t;

static int run_hmx_fa(
        uint8_t * vtcm_base, size_t vtcm_budget, uint32_t n_hvx,
        uint32_t M, uint32_t G, uint32_t Hkv, uint32_t D, uint32_t nek1,
        bool is_q8, uint32_t dma_cap_override,
        float * dst_out, run_stats_t * stats) {
    const float scale = 1.0f / sqrtf((float) D);
    size_t Br = 0, Bc = 0;
    int ret = hmx_fa_find_chunk_size(&Br, &Bc, G, D, D, M, nek1, vtcm_budget, n_hvx,
                                     true, true, false, G * Hkv, 1);
    if (ret != 0) return -1;

    struct htp_fa_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type          = HTP_FA_KERNEL_HMX;
    kp.Br                   = (uint16_t) Br;
    kp.Bc                   = (uint16_t) Bc;
    kp.n_kv_blocks          = (uint16_t) ((nek1 + Bc - 1u) / Bc);
    kp.G                    = (uint16_t) G;
    kp.n_hvx                = (uint8_t) ((kp.n_kv_blocks >= 3u && n_hvx >= 2u) ? n_hvx : 1u);
    kp.scale                = scale * SIM_LOG2E;
    kp.u.hmx.g_br           = (uint32_t) hex_align_up(G * Br, 32);
    kp.u.hmx.mask_broadcast = 1;
    kp.u.hmx.pipeline       = (kp.n_kv_blocks >= 3u && n_hvx >= 2u) ? 1 : 0;
    kp.u.hmx.div_G          = init_fastdiv_values(G);
    kp.src3_div2            = init_fastdiv_values(1);
    kp.src3_div3            = init_fastdiv_values(1);
    kp.broadcast_rk2        = init_fastdiv_values(1);
    kp.broadcast_rk3        = init_fastdiv_values(1);
    kp.broadcast_rv2        = init_fastdiv_values(1);
    kp.broadcast_rv3        = init_fastdiv_values(1);
    kp.vtcm_size            = (uint32_t) hmx_fa_compute_vtcm_usage(
        G, D, D, Br, Bc, kp.n_hvx, kp.u.hmx.pipeline != 0, true, true, false, G * Hkv);
    if (kp.vtcm_size > vtcm_budget) return -2;

    struct htp_tensor tq, tk, tv, tm, td;
    memset(&tq, 0, sizeof(tq));
    memset(&tk, 0, sizeof(tk));
    memset(&tv, 0, sizeof(tv));
    memset(&tm, 0, sizeof(tm));
    memset(&td, 0, sizeof(td));

    tq.type  = HTP_TYPE_F32;
    tq.ne[0] = D; tq.ne[1] = M; tq.ne[2] = G * Hkv; tq.ne[3] = 1;
    tq.nb[0] = sizeof(float);
    tq.nb[1] = D * sizeof(float);
    tq.nb[2] = M * tq.nb[1];
    tq.nb[3] = (G * Hkv) * tq.nb[2];
    tq.data  = (dma_addr_t) (uintptr_t) g_q_f32;

    const size_t kv_rb = is_q8 ? ((D / 32u) * sizeof(block_q8_0)) : (D * sizeof(__fp16));
    tk.type  = is_q8 ? HTP_TYPE_Q8_0 : HTP_TYPE_F16;
    tk.ne[0] = D; tk.ne[1] = nek1; tk.ne[2] = Hkv; tk.ne[3] = 1;
    tk.nb[0] = is_q8 ? sizeof(block_q8_0) : sizeof(__fp16);
    tk.nb[1] = kv_rb;
    tk.nb[2] = nek1 * kv_rb;
    tk.nb[3] = Hkv * tk.nb[2];
    tk.data  = (dma_addr_t) (uintptr_t) (is_q8 ? (void *) g_k_q8 : (void *) g_k_f16);

    tv      = tk;
    tv.data = (dma_addr_t) (uintptr_t) (is_q8 ? (void *) g_v_q8 : (void *) g_v_f16);

    tm.type  = HTP_TYPE_F16;
    tm.ne[0] = nek1; tm.ne[1] = M; tm.ne[2] = 1; tm.ne[3] = 1;
    tm.nb[0] = sizeof(__fp16);
    tm.nb[1] = nek1 * sizeof(__fp16);
    tm.nb[2] = M * tm.nb[1];
    tm.nb[3] = tm.nb[2];
    tm.data  = (dma_addr_t) (uintptr_t) g_mask_f16;
    g_sim_mask_lo = tm.data;
    g_sim_mask_hi = tm.data + tm.nb[2];

    td.type  = HTP_TYPE_F32;
    td.ne[0] = D; td.ne[1] = G * Hkv; td.ne[2] = M; td.ne[3] = 1;
    td.nb[0] = sizeof(float);
    td.nb[1] = D * sizeof(float);
    td.nb[2] = (G * Hkv) * td.nb[1];
    td.nb[3] = M * td.nb[2];
    td.data  = (dma_addr_t) (uintptr_t) dst_out;

    static dma_queue dq;
    memset(&dq, 0, sizeof(dq));
    g_sim_dma_cap     = dma_cap_override;
    g_hmx_q.head      = 0;
    g_hmx_q.tail      = 0;
    g_hmx_emu_pcycles = 0;
    g_hmx_tile_macs   = 0;
    memset(&g_prof, 0, sizeof(g_prof));

    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base     = vtcm_base;
    ctx.vtcm_size     = vtcm_budget;
    ctx.n_hvx         = n_hvx;
    ctx.n_hvx_div     = init_fastdiv_values(n_hvx);
    ctx.hmx_enabled   = true;
    ctx.ddr_spad_base = g_ddr_spad;
    ctx.ddr_spad_size = HTP_DDR_SPAD_SIZE;
    ctx.hvx_queue     = (work_queue_t) (uintptr_t) 1;
    ctx.dma[0]        = &dq;
    ctx.mdev.count    = 0;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx       = &ctx;
    octx.n_hvx     = n_hvx;
    octx.n_hvx_div = ctx.n_hvx_div;
    octx.src[0]    = &tq;
    octx.src[1]    = &tk;
    octx.src[2]    = &tv;
    octx.src[3]    = &tm;
    octx.dst       = &td;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    memset(dst_out, 0, (size_t) M * G * Hkv * D * sizeof(float));

    const uint64_t t0 = hexagon_sim_read_pcycles();
    const int      st = hmx_flash_attn_ext(&octx);
    const uint64_t dt = hexagon_sim_read_pcycles() - t0;

    if (st != HTP_STATUS_OK || dq.h != dq.t || g_hmx_q.head != g_hmx_q.tail || dq.overflows != 0u) {
        printf("FAIL: status=%d dq=(%u,%u) max_in=%u ovf=%u hmx=(%u,%u)\n",
               st, (unsigned) dq.h, (unsigned) dq.t, (unsigned) dq.max_inflight,
               (unsigned) dq.overflows, (unsigned) g_hmx_q.head, (unsigned) g_hmx_q.tail);
        return -3;
    }

    const uint64_t hvx_dma = (dt > g_hmx_emu_pcycles) ? (dt - g_hmx_emu_pcycles) : 0u;
    stats->hvx_dma_pcycles  = hvx_dma;
    stats->hvx_ctrl_pcycles = (hvx_dma > dq.copy_pcycles) ? (hvx_dma - dq.copy_pcycles) : 0u;
    stats->total_dma_bytes  = dq.total_bytes;
    stats->mask_dma_bytes   = dq.mask_bytes;
    stats->total_dma_descs  = dq.total_descs;
    stats->drain_zeros      = dq.drain_zeros;
    stats->max_inflight     = dq.max_inflight;
    stats->hmx_macs         = g_hmx_tile_macs;
    stats->Br               = (uint32_t) Br;
    stats->Bc               = (uint32_t) Bc;
    stats->prof             = g_prof;
    return 0;
}

// Directly sweep gap_bridge_blk4 = 0, 1, 2 on exact Qwen4 masks to measure bloat & chunks.
static void sweep_gap_bridge_analysis(uint8_t * vtcm_base, size_t vtcm_budget, uint32_t n_hvx) {
    printf("\n--- [1] gap_bridge_blk4 = 0 vs 1 vs 2 Sweep on Realistic Qwen4 QSA Masks (D=256, G=8, Hkv=2) ---\n");
    const struct { uint32_t nek1; uint32_t M; const char * tag; } cases[] = {
        { 16128u, 6u, "16K-M6" },
        {  8192u, 6u, " 8K-M6" },
        {  4096u, 6u, " 4K-M6" },
        { 16128u, 1u, "16K-M1" },
    };
    struct hmx_fa_ddr_spad * ddr = (struct hmx_fa_ddr_spad *) g_ddr_spad;
    const size_t ddr_used = hex_round_up(sizeof(struct hmx_fa_ddr_spad) + 64u * sizeof(__fp16), 128);
    __fp16 * ddr_mask     = (__fp16 *) (g_ddr_spad + ddr_used);
    const size_t ddr_mb   = (HTP_DDR_SPAD_SIZE - ddr_used) & ~(size_t) 127u;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const uint32_t nek1 = cases[ci].nek1;
        const uint32_t M    = cases[ci].M;
        const uint32_t raw_union = fill_realistic_qwen4_qsa_mask(M, nek1, false);
        size_t Br = 0, Bc = 0;
        hmx_fa_find_chunk_size(&Br, &Bc, 8u, 256u, 256u, M, nek1, vtcm_budget, n_hvx, true, true, false, 16u, 1u);

        struct htp_tensor tm;
        memset(&tm, 0, sizeof(tm));
        tm.type = HTP_TYPE_F16; tm.ne[0] = nek1; tm.ne[1] = M; tm.ne[2] = 1; tm.ne[3] = 1;
        tm.nb[0] = 2; tm.nb[1] = nek1 * 2; tm.nb[2] = M * tm.nb[1]; tm.nb[3] = tm.nb[2];
        tm.data = (dma_addr_t) (uintptr_t) g_mask_f16;

        const size_t m_line_bytes = hex_align_up(Bc * sizeof(__fp16), 128);
        const size_t m_slot_bytes = hex_align_up(Br * m_line_bytes, 256);
        const size_t m_vtcm_bytes = m_slot_bytes * HMX_FA_DMA_CACHE_SIZE;
        __fp16 * vtcm_mask_buf    = (__fp16 *) (vtcm_base + (2u << 20));

        printf("  %s (raw_union=%4u rows, Bc=%4zu, vtcm_slots=4 -> %zu rows cap):\n",
               cases[ci].tag, (unsigned) raw_union, Bc, (size_t) 4u * Bc);
        for (uint32_t gap = 0u; gap <= 2u; ++gap) {
            static dma_queue dq;
            memset(&dq, 0, sizeof(dq));
            size_t   chk_elems = 0;
            __fp16 * mask_base = NULL;
            uint32_t n_act     = 0;
            bool     dn_sc     = false;
            const uint32_t budget = (uint32_t) (((uint64_t) nek1 * 75u) / 100u);
            const uint64_t t0 = hexagon_sim_read_pcycles();
            const uint32_t n_chk = fa_scan_compact_sparse_runs(
                NULL, n_hvx, &dq, &tm, 0, M, 0, nek1, (uint32_t) Bc,
                FA_SPARSE_MAX_RUNS_PER_CHK, budget, gap,
                vtcm_base, 1u << 20,
                vtcm_mask_buf, m_vtcm_bytes,
                ddr_mask, ddr_mb,
                m_line_bytes / sizeof(__fp16),
                ddr->sparse_runs, ddr->sparse_chunk_run_begin, ddr->sparse_chunk_kv_rows,
                &chk_elems, &mask_base,
                (uint32_t) ((nek1 + Bc - 1u) / Bc), ddr->active_blocks, ddr->block_all_zero, &n_act, &dn_sc);
            const uint64_t dt = hexagon_sim_read_pcycles() - t0;
            uint32_t tot_rows = 0, tot_runs = 0;
            if (n_chk > 0u) {
                tot_runs = ddr->sparse_chunk_run_begin[n_chk];
                for (uint32_t c = 0; c < n_chk; ++c) tot_rows += ddr->sparse_chunk_kv_rows[c];
            }
            const bool in_vtcm = (mask_base == vtcm_mask_buf);
            const double bloat = raw_union ? (double) tot_rows / (double) raw_union : 0.0;
            printf("    gap=%u | n_chk=%2u | rows=%5u (%.2fx) | runs=%4u | mask=%s | scan_cyc=%7llu\n",
                   (unsigned) gap, (unsigned) n_chk, (unsigned) tot_rows, bloat,
                   (unsigned) tot_runs, (n_chk == 0u) ? "BAILOUT" : (in_vtcm ? "VTCM   " : "DDR    "),
                   (unsigned long long) (dt > dq.copy_pcycles ? dt - dq.copy_pcycles : 0u));
        }
    }
}

int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    bool mode_parity = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--parity") == 0) mode_parity = true;
    }
    g_fast_hmx_bench = !mode_parity;

    // Map real HW VTCM: 4 MiB on v79, 8 MiB (2 x PAGE_4M) on v81/v85 (capped at 7.5 MiB budget).
    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
#if __HVX_ARCH__ >= 79
    add_translation_extended(2, (void *) (uintptr_t) (vtcm_va + (4u << 20)), vtcm_pa + (4u << 20), PAGE_4M, 7, 6, 0, 0, 3);
    const size_t   vtcm_budget = (7u << 20) + (512u << 10); // 7.5 MiB strict budget
    const size_t   wp_vtcm_cap = 8278528u;                // real SM8750/SM8850 8 MiB VTCM budget
    const uint32_t n_hvx       = (__HVX_ARCH__ >= 85) ? 8u : 6u;
#else
    const size_t   vtcm_budget = 4u << 20;
    const size_t   wp_vtcm_cap = 4u << 20;
    const uint32_t n_hvx       = 4u;
#endif
    uint8_t * const vtcm_base = (uint8_t *) (uintptr_t) vtcm_va;

    g_ddr_spad = (uint8_t *) memalign(128, HTP_DDR_SPAD_SIZE);
    g_q_f32    = (float *)   memalign(128, hex_round_up((size_t) MAX_M * MAX_G * MAX_HKV * MAX_D * sizeof(float), 128));
    g_k_f16    = (__fp16 *)  memalign(128, hex_round_up((size_t) MAX_HKV * MAX_NEK1 * MAX_D * sizeof(__fp16), 128));
    g_v_f16    = (__fp16 *)  memalign(128, hex_round_up((size_t) MAX_HKV * MAX_NEK1 * MAX_D * sizeof(__fp16), 128));
    g_k_q8     = (uint8_t *) memalign(128, hex_round_up((size_t) MAX_HKV * MAX_NEK1 * (MAX_D / 32u) * sizeof(block_q8_0), 128));
    g_v_q8     = (uint8_t *) memalign(128, hex_round_up((size_t) MAX_HKV * MAX_NEK1 * (MAX_D / 32u) * sizeof(block_q8_0), 128));
    g_mask_f16 = (__fp16 *)  memalign(128, hex_round_up((size_t) MAX_M * MAX_NEK1 * sizeof(__fp16), 128));
    g_dst_a    = (float *)   memalign(128, hex_round_up((size_t) MAX_M * MAX_G * MAX_HKV * MAX_D * sizeof(float), 128));
    g_dst_b    = (float *)   memalign(128, hex_round_up((size_t) MAX_M * MAX_G * MAX_HKV * MAX_D * sizeof(float), 128));
    if (!g_ddr_spad || !g_q_f32 || !g_k_f16 || !g_v_f16 || !g_k_q8 || !g_v_q8 ||
        !g_mask_f16 || !g_dst_a || !g_dst_b) {
        printf("FAIL: memalign OOM\n");
        return 1;
    }

    if (!mode_parity) {
        // Sweep gap_bridge_blk4 on BOTH 7.5M (v81/v85) AND 4M (v79) VTCM budgets!
        sweep_gap_bridge_analysis(vtcm_base, vtcm_budget, n_hvx);
#if __HVX_ARCH__ >= 81
        printf("\n  [Also checking 4 MiB v79-equivalent VTCM budget (Bc=832, n_hvx=4)]:\n");
        sweep_gap_bridge_analysis(vtcm_base, 4u << 20, 4u);
#endif

        printf("\n--- [2] Exact Qwen4 E2E Profiling (D=256, G=8, Hkv=2, vtcm=%.1f MiB, n_hvx=%u) ---\n",
               (double) vtcm_budget / 1048576.0, (unsigned) n_hvx);
        printf("  %-14s | %6s | %9s | %9s | %7s | %5s | %4s | %6s | %7s %7s %7s %7s %7s\n",
               "Case", "Br/Bc", "HVX+Ctrl", "HVX+DMA", "KV-KiB", "Descs", "Bub", "MACs",
               "ScanP1", "ScanP2", "K-Int", "V-Int", "Sfm");

        const struct { const char * name; uint32_t nek1; uint32_t M; bool is_q8; } bench_cases[] = {
            { "16K-M6-Q8_0", 16128u, 6u, true  },
            { " 8K-M6-Q8_0",  8192u, 6u, true  },
            { " 4K-M6-F16 ",  4096u, 6u, false },
            { "16K-M1-Q8_0", 16128u, 1u, true  },
        };
        init_qkv(MAX_M, MAX_G, MAX_HKV, MAX_D, MAX_NEK1, true, true);
        for (size_t i = 0; i < sizeof(bench_cases) / sizeof(bench_cases[0]); ++i) {
            fill_realistic_qwen4_qsa_mask(bench_cases[i].M, bench_cases[i].nek1, false);
            run_stats_t st;
            int rc = run_hmx_fa(vtcm_base, vtcm_budget, n_hvx, bench_cases[i].M, MAX_G, MAX_HKV, MAX_D,
                                bench_cases[i].nek1, bench_cases[i].is_q8, 256u, g_dst_a, &st);
            CHECK(rc == 0, "%s failed (%d)", bench_cases[i].name, rc);
            if (rc != 0) continue;
            const uint64_t kv_kib = (st.total_dma_bytes - st.mask_dma_bytes) >> 10;
            printf("  %-14s | %2u/%4u | %9llu | %9llu | %7llu | %5u | %4u | %6llu | %7llu %7llu %7llu %7llu %7llu\n",
                   bench_cases[i].name, (unsigned) st.Br, (unsigned) st.Bc,
                   (unsigned long long) st.hvx_ctrl_pcycles,
                   (unsigned long long) st.hvx_dma_pcycles,
                   (unsigned long long) kv_kib,
                   (unsigned) st.total_dma_descs,
                   (unsigned) st.drain_zeros,
                   (unsigned long long) st.hmx_macs,
                   (unsigned long long) st.prof.scan_p1_cyc,
                   (unsigned long long) st.prof.scan_p2_cyc,
                   (unsigned long long) st.prof.k_int_cyc,
                   (unsigned long long) st.prof.v_int_cyc,
                   (unsigned long long) st.prof.sfm_cyc);
        }

        // Also profile 4 MiB VTCM (v79-like Bc=832, n_hvx=4) on 16K-M6-Q8_0!
#if __HVX_ARCH__ >= 81
        {
            printf("\n--- [2b] 4 MiB VTCM (v79 Bc=832, n_hvx=4) 16K-M6-Q8_0 & 8K-M6-Q8_0 ---\n");
            for (size_t i = 0; i < 2; ++i) {
                fill_realistic_qwen4_qsa_mask(bench_cases[i].M, bench_cases[i].nek1, false);
                run_stats_t st;
                int rc = run_hmx_fa(vtcm_base, 4u << 20, 4u, bench_cases[i].M, MAX_G, MAX_HKV, MAX_D,
                                    bench_cases[i].nek1, bench_cases[i].is_q8, 256u, g_dst_a, &st);
                CHECK(rc == 0, "4M %s failed (%d)", bench_cases[i].name, rc);
                if (rc != 0) continue;
                const uint64_t kv_kib = (st.total_dma_bytes - st.mask_dma_bytes) >> 10;
                printf("  %-14s | %2u/%4u | %9llu | %9llu | %7llu | %5u | %4u | %6llu | %7llu %7llu %7llu %7llu %7llu\n",
                       bench_cases[i].name, (unsigned) st.Br, (unsigned) st.Bc,
                       (unsigned long long) st.hvx_ctrl_pcycles,
                       (unsigned long long) st.hvx_dma_pcycles,
                       (unsigned long long) kv_kib,
                       (unsigned) st.total_dma_descs,
                       (unsigned) st.drain_zeros,
                       (unsigned long long) st.hmx_macs,
                       (unsigned long long) st.prof.scan_p1_cyc,
                       (unsigned long long) st.prof.scan_p2_cyc,
                       (unsigned long long) st.prof.k_int_cyc,
                       (unsigned long long) st.prof.v_int_cyc,
                       (unsigned long long) st.prof.sfm_cyc);
            }
        }
#endif
    } else {
        // Parity mode: verify sparse vs dense HMX FA numerical parity across Q8_0 & F16,
        // clean QSA binary mask (sparse fires!), finite non-zero bias mask, odd nek1=4107,
        // multi-KV-head (Hkv=2), and single-row M=1.
        // Uses D=64 with 4 MiB VTCM (small Bc -> multiple sparse chunks) so full-GEMM software
        // parity exercises multi-chunk K/V overlap + cross-head prefetch while running rapidly.
        printf("\n--- [3] Sparse vs Dense Numerical Parity (Hkv=2, G=8, Q8_0 & F16, Binary & Bias & Odd-nek1) ---\n");
        const struct {
            const char * name;
            uint32_t     nek1;
            uint32_t     M;
            bool         is_q8;
            bool         with_bias;
            bool         expect_sparse;
            uint32_t     shared_core; // controls overlap so 4K-M6 also exercises sparse compaction!
        } pcases[] = {
            { "Q8_0-4K-M6-qsa ",  4096u, 6u, true,  false, true,  430u },
            { "F16 -4K-M6-bias",  4096u, 6u, false, true,  true,  430u },
            { "Q8_0-4107-M6   ",  4107u, 6u, true,  true,  true,  430u },
            { "Q8_0-4K-M6-dn  ",  4096u, 6u, true,  false, false, 320u },
            { "Q8_0-8K-M1-qsa ",  8192u, 1u, true,  false, true,  430u },
        };
        const uint32_t Dp = 64u;
        const size_t   p_vtcm = 4u << 20;
        const uint32_t p_hvx  = 4u;
        for (size_t i = 0; i < sizeof(pcases) / sizeof(pcases[0]); ++i) {
            init_qkv(pcases[i].M, MAX_G, MAX_HKV, Dp, pcases[i].nek1, pcases[i].is_q8, false);
            // Build mask with controlled overlap so sparse cases stay <70% active and dense case >80%
            if (pcases[i].shared_core == 320u) {
                fill_realistic_qwen4_qsa_mask(pcases[i].M, pcases[i].nek1, pcases[i].with_bias);
            } else {
                const uint32_t nek1   = pcases[i].nek1;
                const uint32_t M      = pcases[i].M;
                const uint32_t n_blk4 = (nek1 + 3u) >> 2;
                const union { uint16_t u; __fp16 h; } ninf = { .u = 0xfc00u };
                const union { uint16_t u; __fp16 h; } zero = { .u = 0x0000u };
                const union { uint16_t u; __fp16 h; } bias = { .u = 0xb800u };
                static uint8_t sblk[MAX_NEK1 >> 2];
                static uint8_t rblk[MAX_NEK1 >> 2];
                memset(sblk, 0, n_blk4);
                for (uint32_t b = 0; b < 8u; ++b) sblk[b] = 1;
                for (uint32_t b = n_blk4 - 64u; b < n_blk4; ++b) sblk[b] = 1;
                uint32_t rng = 0x31415926u ^ (nek1 * 13u);
                uint32_t cnt = 72u;
                const uint32_t target_s = (nek1 <= 4200u) ? 480u : 450u;
                while (cnt < target_s && cnt < n_blk4) {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    uint32_t b = 8u + (rng % (n_blk4 - 72u));
                    if (!sblk[b]) { sblk[b] = 1; cnt++; }
                }
                for (uint32_t r = 0; r < M; ++r) {
                    memcpy(rblk, sblk, n_blk4);
                    uint32_t rc = cnt;
                    uint32_t rrng = 0x27182818u + r * 997u + nek1;
                    while (rc < 514u && rc < n_blk4) {
                        rrng ^= rrng << 13; rrng ^= rrng >> 17; rrng ^= rrng << 5;
                        uint32_t b = 8u + (rrng % (n_blk4 - 72u));
                        if (!rblk[b]) { rblk[b] = 1; rc++; }
                    }
                    const uint32_t causal_end = nek1 - (M - 1u - r);
                    for (uint32_t c = 0; c < nek1; ++c) {
                        const uint32_t b = c >> 2;
                        if (c < causal_end && rblk[b]) {
                            g_mask_f16[(size_t) r * nek1 + c] = (pcases[i].with_bias && ((r + c) & 31u) == 0u) ? bias.h : zero.h;
                        } else {
                            g_mask_f16[(size_t) r * nek1 + c] = ninf.h;
                        }
                    }
                }
            }

            run_stats_t sp, dn;
            int r0 = run_hmx_fa(vtcm_base, p_vtcm, p_hvx, pcases[i].M, MAX_G, MAX_HKV, Dp,
                                pcases[i].nek1, pcases[i].is_q8, 256u, g_dst_a, &sp);
            int r1 = run_hmx_fa(vtcm_base, p_vtcm, p_hvx, pcases[i].M, MAX_G, MAX_HKV, Dp,
                                pcases[i].nek1, pcases[i].is_q8,  16u, g_dst_b, &dn);
            CHECK(r0 == 0 && r1 == 0, "%s exec failed (%d,%d)", pcases[i].name, r0, r1);
            if (r0 != 0 || r1 != 0) continue;

            float max_diff = 0.0f;
            int   nan_cnt  = 0;
            const size_t n_el = (size_t) pcases[i].M * MAX_G * MAX_HKV * Dp;
            for (size_t k = 0; k < n_el; ++k) {
                if (isnan(g_dst_a[k]) || isinf(g_dst_a[k])) nan_cnt++;
                float d = fabsf(g_dst_a[k] - g_dst_b[k]);
                if (d > max_diff) max_diff = d;
            }
            const uint64_t sp_kv = (sp.total_dma_bytes - sp.mask_dma_bytes) >> 10;
            const uint64_t dn_kv = (dn.total_dma_bytes - dn.mask_dma_bytes) >> 10;
            printf("  %-15s | Br/Bc=%2u/%4u | KV-KiB: sp=%5llu vs dn=%5llu | Bub=%2u | max|sp-dn|=%.2e | nan=%d\n",
                   pcases[i].name, (unsigned) sp.Br, (unsigned) sp.Bc,
                   (unsigned long long) sp_kv, (unsigned long long) dn_kv,
                   (unsigned) sp.drain_zeros, max_diff, nan_cnt);
            CHECK(nan_cnt == 0, "%s produced %d NaN/Inf", pcases[i].name, nan_cnt);
            CHECK(max_diff <= 1e-3f, "%s max_diff %.3e > 1e-3", pcases[i].name, max_diff);
            if (pcases[i].expect_sparse) {
                CHECK(sp_kv < (dn_kv * 75u) / 100u, "%s expected sparse compaction (%llu >= 75%% of %llu)",
                      pcases[i].name, (unsigned long long) sp_kv, (unsigned long long) dn_kv);
                CHECK(sp.drain_zeros <= 2u, "%s expected <=2 DMA drain bubbles (got %u)",
                      pcases[i].name, (unsigned) sp.drain_zeros);
            }
        }

        // Verify 32K (nek1=32768, M=6, Bc=1728 — non-divisor of 32768!) stays single-stripe
        // (1x mask DMA + HVX vgather compaction + deferred single-stripe dense bailout)
        // instead of rounding max_stripe_cols down to floor(32768/1728)*1728 = 31104 (2 stripes).
        {
            const uint32_t nek1_32k = 32768u;
            const uint32_t m_32k    = 6u;
            const uint32_t bc_32k   = 1728u;
            const uint32_t n_blks   = (nek1_32k + bc_32k - 1u) / bc_32k;
            const size_t   m_bytes  = (size_t) m_32k * nek1_32k * sizeof(__fp16);
            __fp16 *       m32k     = (__fp16 *) aligned_alloc(128, m_bytes);
            CHECK(m32k != NULL, "32K mask alloc failed");
            if (m32k) {
                const union { uint16_t u; __fp16 h; } ninf = { .u = 0xfc00u };
                const union { uint16_t u; __fp16 h; } zero = { .u = 0x0000u };
                for (size_t i = 0; i < (size_t) m_32k * nek1_32k; ++i) {
                    m32k[i] = ninf.h;
                }
                // Place active 4-token blocks across the full 32K range including tail [31104..32768)
                const uint32_t active_b[] = { 0u, 1u, 100u, 2000u, 4096u, 7776u, 7777u, 8190u, 8191u };
                for (size_t bi = 0; bi < sizeof(active_b) / sizeof(active_b[0]); ++bi) {
                    const uint32_t c0 = active_b[bi] * 4u;
                    for (uint32_t r = 0; r < m_32k; ++r) {
                        if ((r + bi) & 1u) {
                            for (uint32_t k = 0; k < 4u; ++k) {
                                m32k[(size_t) r * nek1_32k + c0 + k] = zero.h;
                            }
                        }
                    }
                }
                struct htp_tensor tm32;
                memset(&tm32, 0, sizeof(tm32));
                tm32.type  = HTP_TYPE_F16;
                tm32.ne[0] = nek1_32k; tm32.ne[1] = m_32k; tm32.ne[2] = 1u; tm32.ne[3] = 1u;
                tm32.nb[0] = sizeof(__fp16);
                tm32.nb[1] = nek1_32k * sizeof(__fp16);
                tm32.nb[2] = m_32k * tm32.nb[1];
                tm32.nb[3] = tm32.nb[2];
                tm32.data  = (dma_addr_t) (uintptr_t) m32k;

                static dma_queue dq32;
                memset(&dq32, 0, sizeof(dq32));
                g_sim_dma_cap = 256u;

                struct hmx_fa_ddr_spad * ddr32 = (struct hmx_fa_ddr_spad *) g_ddr_spad;
                uint16_t active_blks[FA_MAX_KV_BLOCKS];
                uint32_t blk_zero[(FA_MAX_KV_BLOCKS + 31u) >> 5];
                uint32_t n_act_blks   = 0u;
                bool     dense_sc     = false;
                size_t   chk_m_elems  = 0u;
                __fp16 * sp_mask_base = NULL;
                const size_t scratch_b = 1u << 20;
                const size_t mbuf_b    = 4u * m_32k * bc_32k * sizeof(__fp16);
                const uint32_t n_chk   = fa_scan_compact_sparse_runs(
                    (work_queue_t) (uintptr_t) 1, 4u, &dq32, &tm32, 0u, m_32k, 0u,
                    nek1_32k, bc_32k, 512u, 24576u, 1u,
                    vtcm_base, scratch_b,
                    (__fp16 *) (vtcm_base + scratch_b), mbuf_b,
                    NULL, 0u, bc_32k,
                    ddr32->sparse_runs, ddr32->sparse_chunk_run_begin, ddr32->sparse_chunk_kv_rows,
                    &chk_m_elems, &sp_mask_base,
                    n_blks, active_blks, blk_zero, &n_act_blks, &dense_sc);
                CHECK(n_chk == 1u, "32K single-stripe expected 1 sparse chunk (got %u)", (unsigned) n_chk);
                CHECK(dq32.total_bytes == m_bytes,
                      "32K single-stripe expected 1x mask DMA (%zu B), got %llu B (2-stripe regression!)",
                      m_bytes, (unsigned long long) dq32.total_bytes);
                CHECK(sp_mask_base == (__fp16 *) (vtcm_base + scratch_b), "32K compacted mask should stay in VTCM");
                if (n_chk == 1u && sp_mask_base) {
                    const uint32_t rb = ddr32->sparse_chunk_run_begin[0];
                    const uint32_t re = ddr32->sparse_chunk_run_begin[1];
                    uint32_t dst_c = 0u;
                    int mm_err = 0;
                    for (uint32_t ri = rb; ri < re; ++ri) {
                        for (uint32_t k = 0; k < ddr32->sparse_runs[ri].len; ++k) {
                            const uint32_t sc = ddr32->sparse_runs[ri].start + k;
                            for (uint32_t r = 0; r < m_32k; ++r) {
                                const uint16_t got = ((const uint16_t *) sp_mask_base)[(size_t) r * bc_32k + dst_c];
                                const uint16_t exp = ((const uint16_t *) m32k)[(size_t) r * nek1_32k + sc];
                                if (got != exp) mm_err++;
                            }
                            dst_c++;
                        }
                    }
                    CHECK(mm_err == 0 && dst_c == ddr32->sparse_chunk_kv_rows[0],
                          "32K single-stripe compacted mask mismatch (%d errs, dst_c=%u)", mm_err, (unsigned) dst_c);
                }

                // Also test deferred single-stripe dense bailout at 32K (tiny budget -> bailout)
                memset(&dq32, 0, sizeof(dq32));
                const uint32_t n_chk_bo = fa_scan_compact_sparse_runs(
                    (work_queue_t) (uintptr_t) 1, 4u, &dq32, &tm32, 0u, m_32k, 0u,
                    nek1_32k, bc_32k, 512u, 16u, 1u,
                    vtcm_base, scratch_b,
                    (__fp16 *) (vtcm_base + scratch_b), mbuf_b,
                    NULL, 0u, bc_32k,
                    ddr32->sparse_runs, ddr32->sparse_chunk_run_begin, ddr32->sparse_chunk_kv_rows,
                    &chk_m_elems, &sp_mask_base,
                    n_blks, active_blks, blk_zero, &n_act_blks, &dense_sc);
                CHECK(n_chk_bo == 0u && dense_sc && n_act_blks > 0u && dq32.total_bytes == m_bytes,
                      "32K single-stripe bailout failed (n_chk=%u dense=%d n_act=%u dma=%llu)",
                      (unsigned) n_chk_bo, (int) dense_sc, (unsigned) n_act_blks, (unsigned long long) dq32.total_bytes);
                printf("  32K-M6-1stripe  | Bc=%4u | n_chk=%u | mask_dma=%llu KiB (1x) | bailout_act_blks=%u | PASS\n",
                       (unsigned) bc_32k, (unsigned) n_chk, (unsigned long long) (dq32.total_bytes >> 10), (unsigned) n_act_blks);
                free(m32k);
            }
        }
    }

    multistripe_mask_retention(vtcm_base, vtcm_budget, n_hvx);

    // [5] Wide-prefill sub-block (M=16, Qwen4 Br=48, Bc=960, G=8, D=256) Group B/C VTCM
    //     scratch reuse: prove old k_tile_bytes*2 (983 KiB) disables retain_full_mask past
    //     30,720 cols while L.off_k_fp16[0] - L.off_k_tiles[0] (~4.71 MiB) keeps single-pass
    //     DMA + batched HVX vgather active through 128K (131,072 cols) with 0 mismatches.
    {
        const uint32_t wp_m = 16u;
        const uint32_t wp_d = 256u;
        const uint32_t wp_g = 8u;
        const uint32_t wp_nhvx = n_hvx;
        size_t wp_br_s = 0u, wp_bc_s = 0u;
        const int wp_rc = hmx_fa_find_chunk_size(&wp_br_s, &wp_bc_s, wp_g, wp_d, wp_d, 512u,
                                                 65536u, wp_vtcm_cap, wp_nhvx,
                                                 true, true, false, 16u, 1u);
        CHECK(wp_rc == 0, "wide-prefill find_chunk_size failed (%d)", wp_rc);
        const uint32_t wp_br = (uint32_t) wp_br_s;
        const uint32_t wp_bc = (uint32_t) wp_bc_s;
        struct hmx_fa_vtcm_layout wp_L;
        hmx_fa_vtcm_layout_build(&wp_L, wp_g, wp_d, wp_d, wp_br, wp_bc, wp_nhvx,
                                 true, true, true, false, 16u);
        CHECK(wp_L.total_bytes <= wp_vtcm_cap, "wp_L total %zu > cap %zu", wp_L.total_bytes, wp_vtcm_cap);
        if (wp_rc == 0 && wp_L.total_bytes <= wp_vtcm_cap) {
            const size_t old_scratch = wp_L.k_tile_bytes * 2u;
            const size_t new_scratch = wp_L.off_k_fp16[0] - wp_L.off_k_tiles[0];
            const size_t dst_cap     = wp_L.m_buf_slot_bytes * HMX_FA_DMA_CACHE_SIZE;
            __fp16 * const wp_dst    = (__fp16 *) (vtcm_base + wp_L.off_mask_buf);
            __fp16 * const wp_ddr    = (__fp16 *) g_ddr_spad;
            const size_t   wp_ddr_sz = HTP_DDR_SPAD_SIZE;
            uint8_t * const wp_scr   = vtcm_base + wp_L.off_k_tiles[0];
            const uint32_t wp_max_nek1 = 131072u;
            const size_t wp_mbytes_max = hex_round_up((size_t) wp_m * wp_max_nek1 * sizeof(__fp16), 128u);
            __fp16 * const wp_mask   = (__fp16 *) memalign(128u, wp_mbytes_max);
            CHECK(wp_mask != NULL, "wide-prefill mask alloc failed");
            if (wp_mask != NULL) {
                printf("\n--- [5] Wide-Prefill Group B/C Scan Scratch Reuse (M=%u, Br=%u, Bc=%u, D=%u, vtcm=%zu KiB, old=%zu KiB, new=%zu KiB) ---\n",
                       (unsigned) wp_m, (unsigned) wp_br, (unsigned) wp_bc, (unsigned) wp_d,
                       wp_L.total_bytes >> 10, old_scratch >> 10, new_scratch >> 10);
                const struct { const char * name; uint32_t nek1; bool dense; } wp_cases[] = {
                    { "wp-33K-M16",  33792u,  false },
                    { "wp-64K-M16",  65536u,  false },
                    { "wp-64K-odd",  65537u,  false },
                    { "wp-96K-M16",  98304u,  false },
                    { "wp-128K-M16", 131072u, false },
                    { "wp-64K-dense", 65536u, true  },
                };
                for (size_t i = 0; i < sizeof(wp_cases) / sizeof(wp_cases[0]); ++i) {
                    const uint32_t nek1 = wp_cases[i].nek1;
                    // On 4 MiB VTCM (e.g. v75), new_scratch (~2.3 MiB) retains through 64K (2 MiB), not 96K/128K.
                    const size_t padded_row = hex_round_up((size_t) nek1 * sizeof(__fp16), 128u);
                    if (padded_row > new_scratch / wp_m) {
                        continue;
                    }
                    // Default hexagon-sim -mv81 (v81dgb_1) exposes only 2 MiB of VMEM to HVX vgather
                    // (vtcm_va == 0xd8400000); skip cases whose retained buffer exceeds that ISS limit
                    // (all 33K..128K cases are exercised on v79, v81na_3, and v85 with 8 MiB VTCM).
                    if (!wp_cases[i].dense && ((uint32_t) (uintptr_t) vtcm_base) == 0xd8400000u &&
                        wp_L.off_k_tiles[0] + padded_row * wp_m + (size_t) wp_nhvx * wp_m * 128u > (2u << 20)) {
                        printf("  %-12s | skipped (exceeds 2 MiB v81dgb_1 ISS vgather window; run -mv81na_3 for 8 MiB)\n",
                               wp_cases[i].name);
                        continue;
                    }
                    if (wp_cases[i].dense) {
                        fill_multistripe_dense_mask(wp_mask, wp_m, nek1);
                    } else {
                        // Sparse QSA mask (< 28% active budget across 16 rows) matching Qwen4 wide prefill.
                        const uint32_t n_blk4 = (nek1 + 3u) >> 2;
                        const uint32_t total_b4 = (uint32_t) ((uint64_t) n_blk4 * 8u / 100u);
                        uint32_t rng = 0x7a3b5c1du ^ (nek1 * 31u);
                        const uint16_t ninf_u = 0xfc00u;
                        for (size_t idx = 0; idx < (size_t) wp_m * nek1; ++idx) {
                            ((uint16_t *) wp_mask)[idx] = ninf_u;
                        }
                        for (uint32_t k = 0; k < total_b4; ++k) {
                            rng = rng * 1664525u + 1013904223u;
                            const uint32_t b = rng % n_blk4;
                            const uint32_t c0 = b << 2;
                            const uint32_t c1 = MIN(c0 + 4u, nek1);
                            const uint32_t r  = k % wp_m;
                            for (uint32_t c = c0; c < c1; ++c) {
                                const union { __fp16 h; uint16_t u; } ab = { .h = (__fp16) ((c & 7u) ? 0.0f : -0.25f) };
                                wp_mask[(size_t) r * nek1 + c] = ab.h;
                            }
                        }
                    }
                    const uint32_t budget = (uint32_t) (((uint64_t) nek1 * 28u) / 100u);
                    const uint32_t gap    = FA_SPARSE_GAP_BRIDGE_BLK4;
                    const uint64_t one_pass_b = (uint64_t) wp_m * (uint64_t) nek1 * sizeof(__fp16);
                    ms_scan_result_t r_old, r_new;
                    memset(&r_old, 0, sizeof(r_old));
                    memset(&r_new, 0, sizeof(r_new));
                    // Old path (k_tile_bytes*2)
                    {
                        struct htp_tensor tm;
                        memset(&tm, 0, sizeof(tm));
                        tm.type = HTP_TYPE_F16; tm.ne[0] = nek1; tm.ne[1] = wp_m; tm.ne[2] = 1; tm.ne[3] = 1;
                        tm.nb[0] = sizeof(__fp16); tm.nb[1] = (size_t) nek1 * sizeof(__fp16);
                        tm.nb[2] = (size_t) wp_m * tm.nb[1]; tm.nb[3] = tm.nb[2];
                        tm.data = (dma_addr_t) (uintptr_t) wp_mask;
                        g_sim_mask_lo = tm.data; g_sim_mask_hi = tm.data + tm.nb[2];
                        static dma_queue dq;
                        struct hmx_fa_ddr_spad * ddr = (struct hmx_fa_ddr_spad *) wp_ddr;
                        size_t ce = 0; __fp16 * mb = NULL; uint32_t n_act = 0; bool dsc = false;
                        const size_t ddr_used = hex_round_up(
                            sizeof(struct hmx_fa_ddr_spad) + (size_t) wp_L.mask_buf_row_stride * sizeof(__fp16), 128u);
                        __fp16 * const wp_ddr_mask = (__fp16 *) (wp_ddr + ddr_used);
                        const size_t   wp_ddr_mask_sz = (wp_ddr_sz > ddr_used) ? ((wp_ddr_sz - ddr_used) & ~(size_t) 127u) : 0u;
                        const uint32_t n_blks = (nek1 + wp_bc - 1u) / wp_bc;

                        // Old
                        memset(&dq, 0, sizeof(dq));
                        const uint64_t t0 = hexagon_sim_read_pcycles();
                        r_old.n_chunks = fa_scan_compact_sparse_runs(
                            (work_queue_t) (uintptr_t) 1, wp_nhvx, &dq, &tm, 0u, wp_m, 0u, nek1, wp_bc,
                            512u, budget, gap, wp_scr, old_scratch,
                            wp_dst, dst_cap, wp_ddr_mask, wp_ddr_mask_sz, wp_L.mask_buf_row_stride,
                            ddr->sparse_runs, ddr->sparse_chunk_run_begin, ddr->sparse_chunk_kv_rows,
                            &ce, &mb,
                            wp_cases[i].dense ? n_blks : 0u,
                            wp_cases[i].dense ? ddr->active_blocks : NULL,
                            wp_cases[i].dense ? ddr->block_all_zero : NULL,
                            wp_cases[i].dense ? &n_act : NULL,
                            wp_cases[i].dense ? &dsc : NULL);
                        r_old.pcycles = hexagon_sim_read_pcycles() - t0;
                        r_old.mask_dma_bytes = dq.total_bytes;
                        r_old.mask_dma_descs = dq.total_descs;

                        // New
                        memset(&dq, 0, sizeof(dq));
                        const uint64_t t1 = hexagon_sim_read_pcycles();
                        r_new.n_chunks = fa_scan_compact_sparse_runs(
                            (work_queue_t) (uintptr_t) 1, wp_nhvx, &dq, &tm, 0u, wp_m, 0u, nek1, wp_bc,
                            512u, budget, gap, wp_scr, new_scratch,
                            wp_dst, dst_cap, wp_ddr_mask, wp_ddr_mask_sz, wp_L.mask_buf_row_stride,
                            ddr->sparse_runs, ddr->sparse_chunk_run_begin, ddr->sparse_chunk_kv_rows,
                            &ce, &mb,
                            wp_cases[i].dense ? n_blks : 0u,
                            wp_cases[i].dense ? ddr->active_blocks : NULL,
                            wp_cases[i].dense ? ddr->block_all_zero : NULL,
                            wp_cases[i].dense ? &n_act : NULL,
                            wp_cases[i].dense ? &dsc : NULL);
                        r_new.pcycles = hexagon_sim_read_pcycles() - t1;
                        r_new.mask_dma_bytes = dq.total_bytes;
                        r_new.mask_dma_descs = dq.total_descs;
                        r_new.n_active_blocks = n_act;
                        r_new.dense_scanned   = dsc;

                        // Verify compacted mask exactness on non-dense cases
                        uint32_t mism = 0u;
                        if (!wp_cases[i].dense && r_new.n_chunks > 0u) {
                            for (uint32_t ch = 0; ch < r_new.n_chunks; ++ch) {
                                const uint32_t rb = ddr->sparse_chunk_run_begin[ch];
                                const uint32_t re = ddr->sparse_chunk_run_begin[ch + 1u];
                                uint32_t dc = 0u;
                                for (uint32_t ri = rb; ri < re; ++ri) {
                                    for (uint32_t k = 0; k < ddr->sparse_runs[ri].len; ++k) {
                                        const uint32_t sc = ddr->sparse_runs[ri].start + k;
                                        for (uint32_t r = 0; r < wp_m; ++r) {
                                            const uint16_t got = ((const uint16_t *) mb)[(size_t) ch * ce + (size_t) r * wp_L.mask_buf_row_stride + dc];
                                            const uint16_t exp = ((const uint16_t *) wp_mask)[(size_t) r * nek1 + sc];
                                            if (got != exp) mism++;
                                        }
                                        dc++;
                                    }
                                }
                                if (dc != ddr->sparse_chunk_kv_rows[ch]) mism++;
                            }
                        }
                        r_new.ref_mismatches = mism;
                        if (wp_cases[i].dense) {
                            CHECK(r_new.n_chunks == 0u && r_new.dense_scanned && r_new.n_active_blocks == n_blks,
                                  "%s dense bailout failed (ch=%u dsc=%d n_act=%u/%u)",
                                  wp_cases[i].name, (unsigned) r_new.n_chunks, (int) r_new.dense_scanned,
                                  (unsigned) r_new.n_active_blocks, (unsigned) n_blks);
                            CHECK(r_old.mask_dma_descs > 1u,
                                  "%s expected old scratch to use multiple stripes (descs=%u)",
                                  wp_cases[i].name, (unsigned) r_old.mask_dma_descs);
                        } else {
                            CHECK(r_new.n_chunks > 0u && r_new.n_chunks == r_old.n_chunks && mism == 0u,
                                  "%s parity failed (old_ch=%u new_ch=%u mism=%u)",
                                  wp_cases[i].name, (unsigned) r_old.n_chunks, (unsigned) r_new.n_chunks, (unsigned) mism);
                            CHECK(r_old.mask_dma_descs > 1u && r_old.mask_dma_bytes > one_pass_b,
                                  "%s expected old scratch to spill multi-stripe (descs=%u bytes=%llu)",
                                  wp_cases[i].name, (unsigned) r_old.mask_dma_descs,
                                  (unsigned long long) r_old.mask_dma_bytes);
                        }
                        CHECK(r_new.mask_dma_descs == 1u && r_new.mask_dma_bytes == one_pass_b,
                              "%s expected 1-pass DMA (descs=%u bytes=%llu exp=%llu)",
                              wp_cases[i].name, (unsigned) r_new.mask_dma_descs,
                              (unsigned long long) r_new.mask_dma_bytes, (unsigned long long) one_pass_b);
                        printf("  %-12s | ch=%2u | old: %2u descs %5llu KiB %9llu cyc | new: %u desc %5llu KiB %9llu cyc (%.2fx, -%.0f%% DMA) | mism=%u\n",
                               wp_cases[i].name, (unsigned) r_new.n_chunks,
                               (unsigned) r_old.mask_dma_descs, (unsigned long long) (r_old.mask_dma_bytes >> 10), (unsigned long long) r_old.pcycles,
                               (unsigned) r_new.mask_dma_descs, (unsigned long long) (r_new.mask_dma_bytes >> 10), (unsigned long long) r_new.pcycles,
                               (double) r_old.pcycles / (double) (r_new.pcycles ? r_new.pcycles : 1u),
                               100.0 * (1.0 - (double) r_new.mask_dma_bytes / (double) r_old.mask_dma_bytes),
                               (unsigned) mism);
                    }
                }
                free(wp_mask);
            }
        }
    }

    multistripe_skip_empty_stripes(vtcm_base, n_hvx);

    if (g_failures == 0) {
        printf("\ntest-fa-sparse-dma-sim (arch=v%d, %s): PASS\n",
               __HVX_ARCH__, mode_parity ? "parity" : "bench");
        return 0;
    }
    printf("\ntest-fa-sparse-dma-sim (arch=v%d, %s): FAIL (%d failures)\n",
           __HVX_ARCH__, mode_parity ? "parity" : "bench", g_failures);
    return 1;
}
