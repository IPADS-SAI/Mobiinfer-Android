// End-to-end Hexagon simulator parity & cycle benchmark for HMX FLASH_ATTN_EXT
// QSA sparse KV compaction fixes:
//   1. nek1 >= 2560 sparse threshold (e.g. nek1 = 3072) for decode/verify (n_sub == 1).
//   2. DDR-spad compacted mask overflow eliminating the silent max_chunks = 4 bailout
//      on speculative verify (M = 4, 6) with 400+ scattered QSA runs / 5..7 chunks.
//   3. Single-Q-block Br rounding + Bc <= 2048 cap in hmx_fa_find_chunk_size for
//      Qwen4 & MiniCPM5 (M = 5..8, G = 8..16, DK = 128..256) at 3K..16K.
//
// Executes production hmx_flash_attn_ext() on hardware VTCM (mapped via
// add_translation_extended) with deferred FIFO HMX tile GEMM emulation so any
// HVX-vs-HMX VTCM aliasing race or mask compaction error is caught immediately.

#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint32_t g_sim_dma_cap = 256u;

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

// Synchronous HVX work_queue stub executing all worker slices in-order.
// Note: fa_q_load_thread has an internal multi-thread spin barrier; execute it as a
// single full-range slice so sequential simulation never deadlocks on the spin barrier.
void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    static dma_queue               th_dma[8];
    static struct htp_thread_trace th_tr[8];
    if (fn == fa_q_load_thread && n_workers > 1u) {
        fa_q_load_args_t * qa = (fa_q_load_args_t *) data;
        qa->rows_per_t = hex_align_up(qa->factx->g_br, 2);
        atomic_store(&qa->barrier, 1u);
        th_dma[0].h = 0;
        th_dma[0].t = 0;
        htp_thread_t th = { &th_dma[0], &th_tr[0] };
        fn(&th, 1u, 0u, data);
        return;
    }
    for (unsigned int i = 0; i < n_workers; ++i) {
        th_dma[i].h = 0;
        th_dma[i].t = 0;
        htp_thread_t th = { &th_dma[i], &th_tr[i] };
        fn(&th, n_workers, i, data);
    }
}

// ============================================================================
// Faithful deferred FIFO HMX tile GEMM emulator (catches HVX-vs-HMX races!)
// ============================================================================
// HMX 32x32 FP16 tile layout (16 HVX vectors = 1024 __fp16):
//   vec p (0..15): even lanes = row 2*p, odd lanes = row 2*p+1 across cols 0..31.
// Unpacking with hvx_vec_f16_to_f32_shuff yields lo=row[2*p], hi=row[2*p+1].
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
        const float * ar  = a[i];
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

static void sim_tile_madd_pre_a(float acc[32][32], const float a[32][32], uint32_t a_row_mask, const float b[32][32]) {
    g_hmx_tile_macs++;
    if (a_row_mask == 0u) {
        return;
    }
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

static uint32_t sim_row_nz_mask(const float a[32][32]) {
    uint32_t mask = 0u;
    for (uint32_t i = 0; i < 32u; ++i) {
        uint32_t any = 0u;
        for (uint32_t k = 0; k < 32u; ++k) {
            if (a[i][k] != 0.0f) { any = 1u; break; }
        }
        if (any) mask |= (1u << i);
    }
    return mask;
}

static void sim_exec_hmx_job(hmx_queue_desc_t d) {
    const uint64_t t0 = hexagon_sim_read_pcycles();
    if (g_fast_hmx_bench) {
        // In --timing --bench mode, we measure true HVX + DMA + sparse-compaction pcycles
        // (dt - g_hmx_emu_pcycles); parity is verified in full-GEMM --parity mode.
        // Fill S tiles with a finite non-zero constant (0x3400 = 0.25h) so softmax exercises
        // real exp2/rowmax/rowsum/build_D work without multi-million-cycle SW GEMM emulation.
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
// Static DDR buffers (sized for nek1 <= 16384, DK <= 128, M <= 8, G <= 8, 1 KV head)
// ============================================================================
#define MAX_NEK1 16384u
#define MAX_DK   64u
#define MAX_M    8u
#define MAX_G    8u

// Allocated via memalign(128, ...) in main() so CRT0 does not spend millions of
// --timing cycles zeroing multi-MiB .bss buffers before main() begins.
static uint8_t * g_ddr_spad;
static float *   g_q_f32;
static __fp16 *  g_k_f16;
static __fp16 *  g_v_f16;
static uint8_t * g_k_q8;
static uint8_t * g_v_q8;
static __fp16 *  g_mask_f16;
static float *   g_dst_sparse;
static float *   g_dst_dense;

static void quantize_rows_q8_0(uint8_t * dst, const __fp16 * src, uint32_t nrows, uint32_t D) {
    const uint32_t nb        = D / 32u;
    const size_t   row_bytes = (size_t) nb * sizeof(block_q8_0);
    for (uint32_t r = 0; r < nrows; ++r) {
        block_q8_0 * br = (block_q8_0 *) (dst + (size_t) r * row_bytes);
        for (uint32_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) {
                float v = fabsf((float) src[r * D + b * 32u + j]);
                if (v > amax) amax = v;
            }
            const float d  = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            br[b].d        = (ggml_fp16_t) ((union { __fp16 h; uint16_t u; }){ .h = (__fp16) d }).u;
            for (uint32_t j = 0; j < 32u; ++j) {
                int qv = (int) lrintf((float) src[r * D + b * 32u + j] * id);
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                br[b].qs[j] = (int8_t) qv;
            }
        }
    }
}

static float read_kv_elem(bool is_q8, const void * base, uint32_t row, uint32_t col, uint32_t D) {
    if (!is_q8) {
        return (float) ((const __fp16 *) base)[(size_t) row * D + col];
    }
    const uint32_t     nb  = D / 32u;
    const block_q8_0 * br  = (const block_q8_0 *) ((const uint8_t *) base + (size_t) row * nb * sizeof(block_q8_0));
    const uint32_t     b   = col >> 5;
    union { uint16_t u; __fp16 h; } du = { .u = br[b].d };
    return (float) du.h * (float) br[b].qs[col & 31u];
}

// Build a realistic scattered 512 x 4-token QSA mask across nek1 tokens.
// At nek1 = 8192/16384, uses stride spacing >= 3 block-4s for >400 disjoint runs
// (forcing 5..7 chunks even with gap_bridge_blk4 = 2 so the old max_chunks = 4
// silent bailout would 100% trigger without our DDR-spad overflow fix!).
static uint32_t fill_scattered_qsa_mask(uint32_t M, uint32_t nek1) {
    const uint32_t n_blk4 = nek1 >> 2;
    static uint8_t act[MAX_NEK1 >> 2];
    memset(act, 0, n_blk4);

    uint32_t n_active_blk4 = 0;
    if (nek1 >= 8192u) {
        // Place 512 scattered block-4s with stride >= 3 blk4s (guaranteed >= 430 runs even with gap=2!)
        const uint32_t target_blks = 512u;
        const uint32_t step        = (n_blk4 - 4u) / target_blks;  // 3 at 8K (actually 3..4), 7 at 16K
        for (uint32_t i = 0; i < target_blks; ++i) {
            const uint32_t b = (i * step + ((i * 7u) % (step > 1u ? step : 1u))) % n_blk4;
            if (!act[b]) {
                act[b] = 1;
                n_active_blk4++;
            }
        }
    } else if (nek1 >= 4096u) {
        // 512 block-4s (2048 tokens = 50% active), deterministic pseudo-random clusters/scattered
        uint32_t rng = 0x13579bdfu;
        while (n_active_blk4 < 512u) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            const uint32_t b = rng % n_blk4;
            if (!act[b]) {
                act[b] = 1;
                n_active_blk4++;
            }
        }
    } else {
        // nek1 = 3072 (768 blk4s): 512 scattered block-4s (2048 tokens = 66.7% active < 75% budget!)
        uint32_t rng = 0x2468ace1u;
        while (n_active_blk4 < 512u) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            const uint32_t b = rng % n_blk4;
            if (!act[b]) {
                act[b] = 1;
                n_active_blk4++;
            }
        }
    }

    const union { uint16_t u; __fp16 h; } ninf = { .u = 0xfc00u };
    const union { uint16_t u; __fp16 h; } zero = { .u = 0x0000u };
    const union { uint16_t u; __fp16 h; } bias = { .u = 0xb800u };  // -0.5h non-zero finite bias
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < nek1; ++c) {
            const uint32_t b = c >> 2;
            if (!act[b]) {
                g_mask_f16[(size_t) r * nek1 + c] = ninf.h;
            } else {
                // Vary per-query row slightly while keeping every active block-4 live for >=1 query
                const bool row_live = (r == 0u) || (((r + b) & 7u) != 0u);
                g_mask_f16[(size_t) r * nek1 + c] = row_live ? (((r + c) & 15u) == 0u ? bias.h : zero.h) : ninf.h;
            }
        }
    }
    return n_active_blk4 * 4u;
}

// Fast FP32 reference checking query rows q_i in {0, M-1} and head h=0 against
// true FP32 attention (dequantizes each active K/V row once with HVX vector dots).
static float check_fp32_ref_sample(const float * got, uint32_t M, uint32_t G, uint32_t D, uint32_t nek1,
                                   bool is_q8, float scale) {
    const void * k_ptr = is_q8 ? (const void *) g_k_q8 : (const void *) g_k_f16;
    const void * v_ptr = is_q8 ? (const void *) g_v_q8 : (const void *) g_v_f16;
    static float scores[MAX_NEK1];
    static float k_tmp[MAX_DK] __attribute__((aligned(128)));
    static float v_tmp[MAX_DK] __attribute__((aligned(128)));
    static float acc[MAX_DK]   __attribute__((aligned(128)));

    float max_err = 0.0f;
    const uint32_t q_list[2] = { 0u, M > 1u ? (M - 1u) : 0u };
    const uint32_t n_q_chk   = (M > 1u) ? 2u : 1u;

    for (uint32_t qi = 0; qi < n_q_chk; ++qi) {
        const uint32_t q_i = q_list[qi];
        const uint32_t h   = qi & (G - 1u);
        const float *  qr  = g_q_f32 + ((size_t) h * M + q_i) * D;
        float          mx  = -1e30f;
        for (uint32_t k_i = 0; k_i < nek1; ++k_i) {
            const float mv = (float) g_mask_f16[(size_t) q_i * nek1 + k_i];
            if (mv <= -16.0f) {
                scores[k_i] = -1e30f;
                continue;
            }
            for (uint32_t d = 0; d < D; ++d) {
                k_tmp[d] = read_kv_elem(is_q8, k_ptr, k_i, d, D);
            }
            float dot = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                dot += qr[d] * k_tmp[d];
            }
            const float s = dot * scale + mv;
            scores[k_i]   = s;
            if (s > mx) mx = s;
        }
        float sum = 0.0f;
        memset(acc, 0, D * sizeof(float));
        for (uint32_t k_i = 0; k_i < nek1; ++k_i) {
            if (scores[k_i] <= -1e20f) continue;
            const float w = expf(scores[k_i] - mx);
            sum += w;
            for (uint32_t d = 0; d < D; ++d) {
                v_tmp[d] = read_kv_elem(is_q8, v_ptr, k_i, d, D);
                acc[d]  += w * v_tmp[d];
            }
        }
        const float   inv     = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        const float * got_row = got + ((size_t) q_i * G + h) * D;
        for (uint32_t d = 0; d < D; ++d) {
            float err = fabsf(got_row[d] - acc[d] * inv);
            if (err > max_err) max_err = err;
        }
    }
    return max_err;
}

typedef struct {
    uint64_t total_pcycles;
    uint64_t hvx_dma_pcycles;
    uint64_t dma_bytes;
    uint32_t dma_descs;
    uint64_t hmx_macs;
    uint32_t Br;
    uint32_t Bc;
} run_stats_t;

static int run_hmx_fa_once(
        uint8_t * vtcm_base, size_t vtcm_budget, uint32_t n_hvx,
        uint32_t M, uint32_t G, uint32_t D, uint32_t nek1,
        bool is_q8, uint32_t dma_cap_override, uint32_t forced_Br,
        float * dst_out, run_stats_t * stats) {
    const float scale = 1.0f / sqrtf((float) D);

    size_t Br = 0, Bc = 0;
    int ret = hmx_fa_find_chunk_size(&Br, &Bc, G, D, D, M, nek1, vtcm_budget, n_hvx,
                                     /*is_q_fp32=*/true, /*has_mask=*/true, /*has_sinks=*/false, G, 1);
    if (ret != 0) {
        return -1;
    }
    if (forced_Br > 0u) {
        Br = forced_Br;
    }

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
        G, D, D, Br, Bc, kp.n_hvx, kp.u.hmx.pipeline != 0, true, true, false, G);
    if (kp.vtcm_size > vtcm_budget) {
        return -2;
    }

    struct htp_tensor tq, tk, tv, tm, td;
    memset(&tq, 0, sizeof(tq));
    memset(&tk, 0, sizeof(tk));
    memset(&tv, 0, sizeof(tv));
    memset(&tm, 0, sizeof(tm));
    memset(&td, 0, sizeof(td));

    // Q: [D, M, G, 1] (transposed layout: nb[1] < nb[2], matches llama.cpp Q layout)
    tq.type  = HTP_TYPE_F32;
    tq.ne[0] = D; tq.ne[1] = M; tq.ne[2] = G; tq.ne[3] = 1;
    tq.nb[0] = sizeof(float);
    tq.nb[1] = D * sizeof(float);
    tq.nb[2] = M * tq.nb[1];
    tq.nb[3] = G * tq.nb[2];
    tq.data  = (dma_addr_t) (uintptr_t) g_q_f32;

    const size_t kv_row_bytes = is_q8 ? ((D / 32u) * sizeof(block_q8_0)) : (D * sizeof(__fp16));
    tk.type  = is_q8 ? HTP_TYPE_Q8_0 : HTP_TYPE_F16;
    tk.ne[0] = D; tk.ne[1] = nek1; tk.ne[2] = 1; tk.ne[3] = 1;
    tk.nb[0] = is_q8 ? sizeof(block_q8_0) : sizeof(__fp16);
    tk.nb[1] = kv_row_bytes;
    tk.nb[2] = nek1 * kv_row_bytes;
    tk.nb[3] = tk.nb[2];
    tk.data  = (dma_addr_t) (uintptr_t) (is_q8 ? (void *) g_k_q8 : (void *) g_k_f16);

    tv       = tk;
    tv.data  = (dma_addr_t) (uintptr_t) (is_q8 ? (void *) g_v_q8 : (void *) g_v_f16);

    tm.type  = HTP_TYPE_F16;
    tm.ne[0] = nek1; tm.ne[1] = M; tm.ne[2] = 1; tm.ne[3] = 1;
    tm.nb[0] = sizeof(__fp16);
    tm.nb[1] = nek1 * sizeof(__fp16);
    tm.nb[2] = M * tm.nb[1];
    tm.nb[3] = tm.nb[2];
    tm.data  = (dma_addr_t) (uintptr_t) g_mask_f16;

    // DST: [D, G, M, 1] (matches fa_o_store_thread_f32: h * nb[1] + q * nb[2])
    td.type  = HTP_TYPE_F32;
    td.ne[0] = D; td.ne[1] = G; td.ne[2] = M; td.ne[3] = 1;
    td.nb[0] = sizeof(float);
    td.nb[1] = D * sizeof(float);
    td.nb[2] = G * td.nb[1];
    td.nb[3] = M * td.nb[2];
    td.data  = (dma_addr_t) (uintptr_t) dst_out;

    static dma_queue dq;
    memset(&dq, 0, sizeof(dq));
    g_sim_dma_cap     = dma_cap_override;
    g_hmx_q.head      = 0;
    g_hmx_q.tail      = 0;
    g_hmx_emu_pcycles = 0;
    g_hmx_tile_macs   = 0;

    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base     = vtcm_base;
    ctx.vtcm_size     = vtcm_budget;
    ctx.n_hvx         = n_hvx;
    ctx.n_hvx_div     = init_fastdiv_values(n_hvx);
    ctx.hmx_enabled   = true;
    ctx.ddr_spad_base = g_ddr_spad;
    ctx.ddr_spad_size = HTP_DDR_SPAD_SIZE;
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

    memset(dst_out, 0, (size_t) M * G * D * sizeof(float));

    const uint64_t t0 = hexagon_sim_read_pcycles();
    const int      st = hmx_flash_attn_ext(&octx);
    const uint64_t dt = hexagon_sim_read_pcycles() - t0;

    if (st != HTP_STATUS_OK || dq.h != dq.t || g_hmx_q.head != g_hmx_q.tail) {
        printf("FAIL: status=%d dq=(%u,%u) hmx=(%u,%u)\n",
               st, (unsigned) dq.h, (unsigned) dq.t, (unsigned) g_hmx_q.head, (unsigned) g_hmx_q.tail);
        return -3;
    }

    stats->total_pcycles   = dt;
    stats->hvx_dma_pcycles = (dt > g_hmx_emu_pcycles) ? (dt - g_hmx_emu_pcycles) : 0u;
    stats->dma_bytes       = dq.total_bytes;
    stats->dma_descs       = dq.total_descs;
    stats->hmx_macs        = g_hmx_tile_macs;
    stats->Br              = (uint32_t) Br;
    stats->Bc              = (uint32_t) Bc;
    return 0;
}

static void init_qkv_data(uint32_t M, uint32_t G, uint32_t D, uint32_t nek1, bool bench_fast) {
    uint32_t rng = 0x9e3779b9u;
    for (uint32_t i = 0; i < M * G * D; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        g_q_f32[i] = ((float) ((int32_t) (rng & 1023u) - 512)) * 0.002f;
    }
    if (bench_fast) {
        // In --bench timing mode, leave memalign buffers as-is (zero/finite bit patterns)
        // and only initialize small Q so startup stays under ~10K cycles.
        return;
    }
    // Generate 128 distinct random rows and quantize them once, then replicate with
    // per-row permutation across nek1 rows so simulator init completes rapidly.
    const uint32_t n_tpl     = 128u;
    const size_t   q8_row_b  = (size_t) (D / 32u) * sizeof(block_q8_0);
    for (uint32_t i = 0; i < n_tpl * D; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        g_k_f16[i] = (__fp16) (((float) ((int32_t) (rng & 1023u) - 512)) * 0.002f);
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        g_v_f16[i] = (__fp16) (((float) ((int32_t) (rng & 1023u) - 512)) * 0.002f);
    }
    quantize_rows_q8_0(g_k_q8, g_k_f16, n_tpl, D);
    quantize_rows_q8_0(g_v_q8, g_v_f16, n_tpl, D);
    for (uint32_t r = n_tpl; r < nek1; ++r) {
        const uint32_t src_r = (r * 37u + (r >> 7)) & (n_tpl - 1u);
        sim_dma_copy((uint8_t *) (g_k_f16 + (size_t) r * D), (const uint8_t *) (g_k_f16 + (size_t) src_r * D), (size_t) D * sizeof(__fp16));
        sim_dma_copy((uint8_t *) (g_v_f16 + (size_t) r * D), (const uint8_t *) (g_v_f16 + (size_t) src_r * D), (size_t) D * sizeof(__fp16));
        memcpy(g_k_q8 + (size_t) r * q8_row_b, g_k_q8 + (size_t) src_r * q8_row_b, q8_row_b);
        memcpy(g_v_q8 + (size_t) r * q8_row_b, g_v_q8 + (size_t) src_r * q8_row_b, q8_row_b);
    }
}

static void check_chunk_sizing_matrix(void) {
    printf("\n--- [1] Chunk Sizing & VTCM Budget Matrix (4 MiB v73/v75/v79 & 8 MiB v81/v85) ---\n");
    const struct {
        const char * name;
        uint32_t     G;
        uint32_t     D;
        size_t       vtcm;
        uint32_t     n_hvx;
    } models[] = {
        { "Qwen4-v85-8M",  8, 256, 8u << 20, 8 },
        { "Qwen4-v79-4M",  8, 256, 4u << 20, 4 },
        { "Mini5-G8-8M",   8, 128, 8u << 20, 8 },
        { "Mini5-G8-4M",   8, 128, 4u << 20, 4 },
        { "Mini5-G16-8M", 16, 128, 8u << 20, 8 },
        { "Mini5-G16-4M", 16, 128, 4u << 20, 4 },
    };
    const uint32_t kvs[] = { 3072u, 4096u, 8192u, 16384u };
    const uint32_t ms[]  = { 1u, 4u, 5u, 6u, 7u, 8u };

    for (size_t mi = 0; mi < sizeof(models) / sizeof(models[0]); ++mi) {
        for (size_t ki = 0; ki < sizeof(kvs) / sizeof(kvs[0]); ++ki) {
            for (size_t qi = 0; qi < sizeof(ms) / sizeof(ms[0]); ++qi) {
                const uint32_t M  = ms[qi];
                const uint32_t kv = kvs[ki];
                size_t Br = 0, Bc = 0;
                int rc = hmx_fa_find_chunk_size(&Br, &Bc, models[mi].G, models[mi].D, models[mi].D,
                                                M, kv, models[mi].vtcm, models[mi].n_hvx,
                                                true, true, false, models[mi].G * 2u, 1u);
                CHECK(rc == 0, "%s kv=%u M=%u find_chunk failed", models[mi].name, (unsigned) kv, (unsigned) M);
                const uint32_t qb   = (uint32_t) ((M + Br - 1u) / Br);
                const size_t   used = hmx_fa_compute_vtcm_usage(
                    models[mi].G, models[mi].D, models[mi].D, Br, Bc, models[mi].n_hvx,
                    true, true, true, false, models[mi].G * 2u);
                CHECK(used <= models[mi].vtcm,
                      "%s kv=%u M=%u VTCM overflow (%zu > %zu)", models[mi].name, (unsigned) kv, (unsigned) M, used, models[mi].vtcm);
                CHECK(qb == 1u,
                      "%s kv=%u M=%u split into qb=%u (Br=%zu)", models[mi].name, (unsigned) kv, (unsigned) M, (unsigned) qb, Br);
                CHECK(Bc <= 2048u,
                      "%s kv=%u M=%u Bc=%zu > 2048 breaks fast softmax", models[mi].name, (unsigned) kv, (unsigned) M, Bc);
            }
        }
        size_t Br6 = 0, Bc6 = 0, Br8 = 0, Bc8 = 0;
        hmx_fa_find_chunk_size(&Br6, &Bc6, models[mi].G, models[mi].D, models[mi].D,
                               6u, 16384u, models[mi].vtcm, models[mi].n_hvx, true, true, false, models[mi].G * 2u, 1u);
        hmx_fa_find_chunk_size(&Br8, &Bc8, models[mi].G, models[mi].D, models[mi].D,
                               8u, 16384u, models[mi].vtcm, models[mi].n_hvx, true, true, false, models[mi].G * 2u, 1u);
        const size_t u6 = hmx_fa_compute_vtcm_usage(models[mi].G, models[mi].D, models[mi].D, Br6, Bc6, models[mi].n_hvx, true, true, true, false, models[mi].G * 2u);
        const size_t u8 = hmx_fa_compute_vtcm_usage(models[mi].G, models[mi].D, models[mi].D, Br8, Bc8, models[mi].n_hvx, true, true, true, false, models[mi].G * 2u);
        printf("  %-13s | 16K M=6: Br=%zu Bc=%4zu qb=1 vtcm=%.2fM | M=8: Br=%zu Bc=%4zu qb=1 vtcm=%.2fM\n",
               models[mi].name, Br6, Bc6, (double) u6 / 1048576.0, Br8, Bc8, (double) u8 / 1048576.0);
    }
}

int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    bool mode_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) {
            mode_bench = true;
        }
    }
    g_fast_hmx_bench = mode_bench;

    // Map 4 MiB hardware VTCM (valid across v73/v75/v79/v81/v85 in hexagon-sim!).
    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
    uint8_t * const vtcm_base   = (uint8_t *) (uintptr_t) vtcm_va;
    const size_t    vtcm_budget = 4u << 20;

    g_ddr_spad   = (uint8_t *) memalign(128, HTP_DDR_SPAD_SIZE);
    g_q_f32      = (float *)   memalign(128, hex_round_up(MAX_M * MAX_G * MAX_DK * sizeof(float), 128));
    g_k_f16      = (__fp16 *)  memalign(128, hex_round_up(MAX_NEK1 * MAX_DK * sizeof(__fp16), 128));
    g_v_f16      = (__fp16 *)  memalign(128, hex_round_up(MAX_NEK1 * MAX_DK * sizeof(__fp16), 128));
    g_k_q8       = (uint8_t *) memalign(128, hex_round_up(MAX_NEK1 * (MAX_DK / 32u) * sizeof(block_q8_0), 128));
    g_v_q8       = (uint8_t *) memalign(128, hex_round_up(MAX_NEK1 * (MAX_DK / 32u) * sizeof(block_q8_0), 128));
    g_mask_f16   = (__fp16 *)  memalign(128, hex_round_up(MAX_M * MAX_NEK1 * sizeof(__fp16), 128));
    g_dst_sparse = (float *)   memalign(128, hex_round_up(MAX_M * MAX_G * MAX_DK * sizeof(float), 128));
    g_dst_dense  = (float *)   memalign(128, hex_round_up(MAX_M * MAX_G * MAX_DK * sizeof(float), 128));
    if (!g_ddr_spad || !g_q_f32 || !g_k_f16 || !g_v_f16 || !g_k_q8 || !g_v_q8 ||
        !g_mask_f16 || !g_dst_sparse || !g_dst_dense) {
        printf("FAIL: memalign OOM\n");
        return 1;
    }

    if (!mode_bench) {
        check_chunk_sizing_matrix();
    }

    // End-to-end F16 & Q8_0 KV sparse compaction parity + cycle tests
    // Use G=8, D=64 (exact fused Q8_0 HMX path D%64==0, same br_unit=4 & g_br=32/64), n_hvx=4.
    const uint32_t G     = 8u;
    const uint32_t D     = 64u;
    const uint32_t n_hvx = 4u;
    init_qkv_data(MAX_M, G, D, MAX_NEK1, mode_bench);

    printf("\n--- [2] End-to-End hmx_flash_attn_ext Sparse Compaction vs Dense (%s, F16 & Q8_0 KV) ---\n",
           mode_bench ? "TIMING" : "PARITY");
    printf("  %-16s | %6s | %5s | %6s | %10s | %10s | %9s | %9s | %7s\n",
           "Case", "Br/Bc", "KV-B%", "SpMAC%", "HVX+DMA-Sp", "HVX+DMA-Dn", "Max|Sp-Dn|", "Max|Sp-Ref|", "Speedup");

    const struct {
        uint32_t nek1;
        uint32_t M;
        bool     is_q8;
        bool     in_bench;
    } cases[] = {
        // Fix #1: nek1 = 3072 (previously disabled because nek1 < 4096!)
        {  3072u, 1u, false, false },
        {  3072u, 4u, false, true  },
        {  3072u, 6u, true,  false },
        // 4K
        {  4096u, 1u, false, false },
        {  4096u, 4u, false, false },
        {  4096u, 6u, true,  false },
        // Fix #2: 8K & 16K with M=1, 4, 6 and 400+ scattered runs (previously bailed out at max_chunks=4!)
        {  8192u, 1u, false, false },
        {  8192u, 4u, false, false },
        {  8192u, 6u, true,  true  },
        { 16384u, 1u, false, false },
        { 16384u, 4u, false, false },
        { 16384u, 6u, true,  true  },
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        if (mode_bench && !cases[ci].in_bench) continue;
        const uint32_t nek1  = cases[ci].nek1;
        const uint32_t M     = cases[ci].M;
        const bool     is_q8 = cases[ci].is_q8;
        const uint32_t active_toks = fill_scattered_qsa_mask(M, nek1);
        (void) active_toks;

        run_stats_t sp_st, dn_st;
        int rc_sp = run_hmx_fa_once(vtcm_base, vtcm_budget, n_hvx, M, G, D, nek1, is_q8,
                                    256u, 0u, g_dst_sparse, &sp_st);
        int rc_dn = run_hmx_fa_once(vtcm_base, vtcm_budget, n_hvx, M, G, D, nek1, is_q8,
                                    16u,  0u, g_dst_dense,  &dn_st);
        CHECK(rc_sp == 0 && rc_dn == 0, "nek1=%u M=%u q8=%d exec failed (%d,%d)",
              (unsigned) nek1, (unsigned) M, (int) is_q8, rc_sp, rc_dn);
        if (rc_sp != 0 || rc_dn != 0) continue;

        // Compute FP32 reference sample on every M=4 and M=6 in parity mode
        float max_ref = 0.0f;
        const bool check_ref = !mode_bench && (M == 4u || M == 6u);
        if (check_ref) {
            max_ref = check_fp32_ref_sample(g_dst_sparse, M, G, D, nek1, is_q8, 1.0f / sqrtf((float) D));
        }

        float max_sp_dn = 0.0f;
        int   nan_cnt   = 0;
        if (!mode_bench) {
            for (uint32_t i = 0; i < M * G * D; ++i) {
                if (isnan(g_dst_sparse[i]) || isinf(g_dst_sparse[i])) nan_cnt++;
                float d = fabsf(g_dst_sparse[i] - g_dst_dense[i]);
                if (d > max_sp_dn) max_sp_dn = d;
            }
        }

        const double kv_pct   = 100.0 * (double) sp_st.dma_bytes / (double) dn_st.dma_bytes;
        const double mac_pct  = 100.0 * (double) sp_st.hmx_macs  / (double) dn_st.hmx_macs;
        const double speedup  = (double) dn_st.hvx_dma_pcycles / (double) (sp_st.hvx_dma_pcycles ? sp_st.hvx_dma_pcycles : 1u);

        char label[32];
        snprintf(label, sizeof(label), "%s-%uk-M%u", is_q8 ? "Q8_0" : "F16 ", (unsigned) (nek1 / 1024u), (unsigned) M);
        printf("  %-16s | %2u/%4u | %4.1f%% | %5.1f%% | %10llu | %10llu | %9.2e | %9.2e | %6.2fx\n",
               label, (unsigned) sp_st.Br, (unsigned) sp_st.Bc, kv_pct, mac_pct,
               (unsigned long long) sp_st.hvx_dma_pcycles,
               (unsigned long long) dn_st.hvx_dma_pcycles,
               max_sp_dn, max_ref, speedup);

        if (!mode_bench) {
            CHECK(nan_cnt == 0, "%s produced %d NaN/Inf", label, nan_cnt);
            CHECK(max_sp_dn <= 1e-3f, "%s sparse vs dense diff %.4e > 1e-3", label, max_sp_dn);
            if (check_ref) {
                CHECK(max_ref <= 2e-3f, "%s sparse vs fp32 ref diff %.4e > 2e-3", label, max_ref);
            }
        }
        // Prove sparse compaction ACTUALLY FIRED (no silent dense fallback!):
        // At 3K: <= 80% of dense DMA bytes; at 4K: <= 78%; at 8K: <= 50%; at 16K: <= 30%.
        const double max_kv_pct = (nek1 >= 16384u) ? 30.0 : ((nek1 >= 8192u) ? 50.0 : 80.0);
        CHECK(kv_pct < max_kv_pct,
              "%s silent dense fallback! DMA bytes %.1f%% >= %.1f%%", label, kv_pct, max_kv_pct);
        CHECK(sp_st.hmx_macs < (dn_st.hmx_macs * (nek1 >= 8192u ? 50u : 75u)) / 100u,
              "%s HMX tile MACs did not drop (%llu vs %llu)",
              label, (unsigned long long) sp_st.hmx_macs, (unsigned long long) dn_st.hmx_macs);
        if (nek1 >= 4096u || is_q8 || M == 1u) {
            CHECK(sp_st.hvx_dma_pcycles < dn_st.hvx_dma_pcycles,
                  "%s HVX+DMA cycles did not improve (%llu >= %llu)",
                  label, (unsigned long long) sp_st.hvx_dma_pcycles, (unsigned long long) dn_st.hvx_dma_pcycles);
        } else {
            // At 3K F16 D=64 1-head with zero-latency sim DMA, HVX scan ~= 33% HVX interleave savings
            // while real DDR traffic (-34% KV bytes) and HMX MACs (-32%) drop substantially.
            CHECK(sp_st.hvx_dma_pcycles <= (dn_st.hvx_dma_pcycles * 102u) / 100u,
                  "%s HVX+DMA cycles regressed (%llu > 1.02 * %llu)",
                  label, (unsigned long long) sp_st.hvx_dma_pcycles, (unsigned long long) dn_st.hvx_dma_pcycles);
        }
    }

    // [3] Direct A/B cycle & DMA-bytes comparison for Fix #3:
    //     M=6, G=8, D=64, nek1=8192: Br=8 (qb=1, new) vs Br=4 (qb=2, old) on dense AND sparse!
    printf("\n--- [3] Fix #3 A/B: Single-Q-block Br=8 (qb=1) vs Legacy Br=4 (qb=2) at M=6, G=8, D=64, 8K ---\n");
    {
        fill_scattered_qsa_mask(6u, 8192u);
        run_stats_t new_dn, old_dn, new_sp, old_sp;
        int r0 = run_hmx_fa_once(vtcm_base, vtcm_budget, n_hvx, 6u, 8u, D, 8192u, false, 16u,  0u, g_dst_sparse, &new_dn);
        int r1 = run_hmx_fa_once(vtcm_base, vtcm_budget, n_hvx, 6u, 8u, D, 8192u, false, 16u,  4u, g_dst_dense,  &old_dn);
        int r2 = run_hmx_fa_once(vtcm_base, vtcm_budget, n_hvx, 6u, 8u, D, 8192u, false, 256u, 0u, g_dst_sparse, &new_sp);
        int r3 = run_hmx_fa_once(vtcm_base, vtcm_budget, n_hvx, 6u, 8u, D, 8192u, false, 256u, 4u, g_dst_dense,  &old_sp);
        CHECK(r0 == 0 && r1 == 0 && r2 == 0 && r3 == 0, "Fix #3 A/B exec failed");
        float max_d = 0.0f;
        if (!mode_bench) {
            for (uint32_t i = 0; i < 6u * 8u * D; ++i) {
                float d = fabsf(g_dst_sparse[i] - g_dst_dense[i]);
                if (d > max_d) max_d = d;
            }
        }
        printf("  Dense  M=6 8K | Br=4(qb=2): dma=%7llu KiB cyc=%9llu | Br=8(qb=1): dma=%7llu KiB cyc=%9llu (%.2fx)\n",
               (unsigned long long) (old_dn.dma_bytes >> 10), (unsigned long long) old_dn.hvx_dma_pcycles,
               (unsigned long long) (new_dn.dma_bytes >> 10), (unsigned long long) new_dn.hvx_dma_pcycles,
               (double) old_dn.hvx_dma_pcycles / (double) (new_dn.hvx_dma_pcycles ? new_dn.hvx_dma_pcycles : 1u));
        printf("  Sparse M=6 8K | Br=4(qb=2): dma=%7llu KiB cyc=%9llu | Br=8(qb=1): dma=%7llu KiB cyc=%9llu (%.2fx) max_diff=%.2e\n",
               (unsigned long long) (old_sp.dma_bytes >> 10), (unsigned long long) old_sp.hvx_dma_pcycles,
               (unsigned long long) (new_sp.dma_bytes >> 10), (unsigned long long) new_sp.hvx_dma_pcycles,
               (double) old_sp.hvx_dma_pcycles / (double) (new_sp.hvx_dma_pcycles ? new_sp.hvx_dma_pcycles : 1u), max_d);
        if (!mode_bench) {
            CHECK(max_d <= 1e-3f, "Fix #3 Br=8 vs Br=4 parity diff %.3e", max_d);
        }
        CHECK(new_dn.dma_bytes < (old_dn.dma_bytes * 60u) / 100u, "Fix #3 dense DMA bytes not ~halved");
        CHECK(new_sp.dma_bytes < (old_sp.dma_bytes * 60u) / 100u, "Fix #3 sparse DMA bytes not ~halved");
        CHECK(new_dn.hvx_dma_pcycles < old_dn.hvx_dma_pcycles, "Fix #3 dense cycles did not improve");
        CHECK(new_sp.hvx_dma_pcycles < old_sp.hvx_dma_pcycles, "Fix #3 sparse cycles did not improve");
    }

    if (g_failures == 0) {
        printf("\ntest-fa-sparse-compact-sim (arch=v%d, %s): PASS\n",
               __HVX_ARCH__, mode_bench ? "bench" : "parity");
        return 0;
    }
    printf("\ntest-fa-sparse-compact-sim (arch=v%d, %s): FAIL (%d failures)\n",
           __HVX_ARCH__, mode_bench ? "bench" : "parity", g_failures);
    return 1;
}
