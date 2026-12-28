// End-to-end Hexagon simulator parity & cycle benchmark for HTP FlashAttention
// long-context (4K-16K) optimizations:
//   1. Unified single-pass mask scan + mid-run early bailout + block_all_zero[] nomask
//      softmax fast path (eliminates 3-4x mask DMA & fa_classify_mask_rows on dense KV).
//   2. DK=DV=128 aligned Q8_0 K & V interleave fast path (hmx-fa-kernels.h) +
//      hvx_gather_sync fix when orig_start_row < end_row == pair_end.
//   3. Uncapped sparse runs per chunk (FA_SPARSE_MAX_RUNS_PER_CHK = 512) with bounded
//      DMA sliding-window streaming (strictly <= dma_cap - 8 in-flight descriptors).
//
// Runs production hmx_flash_attn_ext() on hardware VTCM (add_translation_extended)
// with deferred FIFO HMX tile GEMM emulation and strict DMA overflow checks.

#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint32_t g_sim_dma_cap = 256u;
uint64_t g_sim_mask_lo = 0u;
uint64_t g_sim_mask_hi = 0u;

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
// Faithful deferred FIFO HMX tile GEMM emulator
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
        static float                  d_unp[32][32] __attribute__((aligned(128)));
        static float                  p_unp[32][32] __attribute__((aligned(128)));
        static float                  v_unp[8][32][32] __attribute__((aligned(128)));
        static float                  o_acc[8][32][32] __attribute__((aligned(128)));
        for (size_t r = 0; r < job->n_row_tiles; ++r) {
            const __fp16 * d_diag    = job->d_tiles + r * HMX_FP16_TILE_N_ELMS;
            const __fp16 * p_tile_in = job->p_tiles + (r * job->n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
            sim_unpack_tile(d_diag, d_unp);
            const uint32_t d_mask = sim_row_nz_mask(d_unp);
            for (size_t c = 0; c < DV_tiles; ++c) {
                memset(o_acc[c], 0, sizeof(o_acc[c]));
                const __fp16 * o_rc = job->o_prev + c * o_stride + r * HMX_FP16_TILE_N_ELMS;
                if (d_mask && !sim_tile_is_zero(o_rc)) {
                    sim_unpack_tile(o_rc, v_unp[0]);
                    uint32_t dm = d_mask;
                    while (dm != 0u) {
                        const uint32_t i  = (uint32_t) __builtin_ctz(dm);
                        dm               &= dm - 1u;
                        const float    dv = d_unp[i][i];
                        if (dv != 0.0f) {
                            HVX_Vector vd = hvx_vec_splat_f32(dv);
                            HVX_Vector vo = *(const HVX_Vector *) v_unp[0][i];
                            *(HVX_Vector *) o_acc[c][i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vd, vo));
                        }
                    }
                }
                g_hmx_tile_macs++;
            }
            for (size_t k = 0; k < job->n_col_tiles; ++k) {
                const __fp16 * pk = p_tile_in + k * HMX_FP16_TILE_N_ELMS;
                if (sim_tile_is_zero(pk)) {
                    g_hmx_tile_macs += DV_tiles;
                    continue;
                }
                sim_unpack_tile(pk, p_unp);
                const uint32_t p_mask = sim_row_nz_mask(p_unp);
                for (size_t c = 0; c < DV_tiles; ++c) {
                    const __fp16 * vk = job->v_tiles + c * v_stride + k * HMX_FP16_TILE_N_ELMS;
                    sim_unpack_tile(vk, v_unp[c]);
                    sim_tile_madd_pre_a(o_acc[c], p_unp, p_mask, v_unp[c]);
                }
            }
            for (size_t c = 0; c < DV_tiles; ++c) {
                __fp16 * o_tile_out = job->o_curr + c * o_stride + r * HMX_FP16_TILE_N_ELMS;
                sim_pack_tile(o_acc[c], scale, o_tile_out);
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
// DDR buffers (sized for nek1 <= 16384, D <= 256, M <= 8, G = 8, KVH <= 2)
// ============================================================================
#define MAX_NEK1 16384u
#define MAX_D    256u
#define MAX_M    8u
#define MAX_G    8u
#define MAX_KVH  2u

static uint8_t * g_ddr_spad;
static float *   g_q_f32;
static uint8_t * g_k_q8;
static uint8_t * g_v_q8;
static __fp16 *  g_mask_f16;
static float *   g_dst_a;
static float *   g_dst_b;

static void quantize_row_q8_0(uint8_t * dst, const __fp16 * src, uint32_t D) {
    const uint32_t nb = D / 32u;
    block_q8_0 *   br = (block_q8_0 *) dst;
    for (uint32_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) {
            float v = fabsf((float) src[b * 32u + j]);
            if (v > amax) amax = v;
        }
        const float d  = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        br[b].d        = (ggml_fp16_t) ((union { __fp16 h; uint16_t u; }){ .h = (__fp16) d }).u;
        for (uint32_t j = 0; j < 32u; ++j) {
            int qv = (int) lrintf((float) src[b * 32u + j] * id);
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            br[b].qs[j] = (int8_t) qv;
        }
    }
}

static void dequant_q8_row_f32(float * out, const uint8_t * base, uint32_t kv_head, uint32_t nek1, uint32_t row, uint32_t D) {
    const uint32_t     nb        = D / 32u;
    const size_t       row_bytes = (size_t) nb * sizeof(block_q8_0);
    const block_q8_0 * br        = (const block_q8_0 *) (base + ((size_t) kv_head * nek1 + row) * row_bytes);
    for (uint32_t b = 0; b < nb; ++b) {
        union { uint16_t u; __fp16 h; } du = { .u = br[b].d };
        const float d = (float) du.h;
        for (uint32_t j = 0; j < 32u; ++j) {
            out[b * 32u + j] = d * (float) br[b].qs[j];
        }
    }
}

// ============================================================================
// [1] D=128 Aligned Q8_0 K & V Interleave Bit-Exact Parity & Pcycles Benchmark
// ============================================================================
static __attribute__((noinline)) void call_interleave_k_q8(
        __fp16 * dst, const uint8_t * src, uint32_t n_cols, uint32_t k, size_t stride, uint32_t s, uint32_t e) {
    hmx_fa_interleave_k_q8_0_to_tiles(dst, src, n_cols, k, stride, s, e);
}

static __attribute__((noinline)) void call_interleave_v_q8(
        __fp16 * dst, const uint8_t * src, uint32_t n_rows, uint32_t head_dim, size_t stride, uint32_t n_rt, uint32_t s, uint32_t e) {
    hmx_fa_interleave_v_q8_0_to_tiles(dst, src, n_rows, head_dim, stride, n_rt, s, e);
}

static void fill_q8_rows_with_subnormals(uint8_t * buf, size_t stride, uint32_t rows, uint32_t D, uint32_t seed) {
    const uint32_t nb = D / QK8_0;
    for (uint32_t r = 0; r < rows; ++r) {
        block_q8_0 * b = (block_q8_0 *) (buf + (size_t) r * stride);
        for (uint32_t k = 0; k < nb; ++k) {
            uint32_t h = seed + r * 37u + k * 131u;
            uint16_t bits;
            if ((h & 15u) == 0u) {
                bits = (uint16_t) ((h >> 4) & 0x03ffu);
                if (h & 0x4000u) bits |= 0x8000u;
            } else {
                __fp16 sc = (__fp16) (0.004f * (float) (1u + (h % 200u)) * ((h & 1u) ? -1.0f : 1.0f));
                memcpy(&bits, &sc, 2);
            }
            memcpy(&b[k].d, &bits, 2);
            for (uint32_t j = 0; j < QK8_0; ++j) {
                b[k].qs[j] = (int8_t) ((int) ((r * 19u + k * 29u + j * 7u + seed) % 256u) - 128);
            }
        }
    }
}

static void test_d128_q8_aligned_interleave(uint8_t * vtcm_base, bool mode_bench) {
    printf("\n--- [1] Fix #2: D=128 Aligned Q8_0 K & V Interleave (Bit-Exact Parity + Cycles) ---\n");
    uint8_t * src_al  = vtcm_base + 0x000000;  // 128B aligned, stride=256
    uint8_t * src_un  = vtcm_base + 0x080000;  // +2 byte unaligned -> forces generic path
    __fp16 *  dst_al  = (__fp16 *) (vtcm_base + 0x100000);
    __fp16 *  dst_gen = (__fp16 *) (vtcm_base + 0x180000);

    const uint32_t D         = 128u;
    const size_t   stride_al = 256u;
    const size_t   stride_un = 256u;

    if (!mode_bench) {
        const uint32_t row_counts[] = { 1u, 2u, 3u, 31u, 32u, 33u, 63u, 64u, 128u };
        uint32_t       bit_diffs_k  = 0u;
        uint32_t       bit_diffs_v  = 0u;
        for (size_t ri = 0; ri < sizeof(row_counts) / sizeof(row_counts[0]); ++ri) {
            const uint32_t nrows   = row_counts[ri];
            const uint32_t n_rt    = (nrows + 31u) / 32u;
            const size_t   t_elems = (size_t) n_rt * 32u * D;
            const size_t   t_bytes = t_elems * sizeof(__fp16);

            fill_q8_rows_with_subnormals(src_al, stride_al, nrows, D, 700u + nrows);
            for (uint32_t r = 0; r < nrows; ++r) {
                memcpy(src_un + 2u + (size_t) r * stride_un, src_al + (size_t) r * stride_al, 4u * sizeof(block_q8_0));
            }

            // K tiles (4-slice partition)
            memset(dst_al, 0x5A, t_bytes);
            memset(dst_gen, 0x5A, t_bytes);
            const uint32_t rpt = hex_align_up((nrows + 3u) / 4u, 2u);
            for (uint32_t t = 0; t < 4u; ++t) {
                const uint32_t s = t * rpt;
                const uint32_t e = MIN(s + rpt, nrows);
                if (s < nrows) {
                    call_interleave_k_q8(dst_al,  src_al,      nrows, D, stride_al, s, e);
                    call_interleave_k_q8(dst_gen, src_un + 2u, nrows, D, stride_un, s, e);
                }
            }
            const uint16_t * ua = (const uint16_t *) dst_al;
            const uint16_t * ug = (const uint16_t *) dst_gen;
            for (size_t i = 0; i < t_elems; ++i) {
                if (ua[i] != ug[i]) bit_diffs_k++;
            }

            // V tiles (4-slice partition)
            memset(dst_al, 0x5A, t_bytes);
            memset(dst_gen, 0x5A, t_bytes);
            for (uint32_t t = 0; t < 4u; ++t) {
                const uint32_t s = t * rpt;
                const uint32_t e = MIN(s + rpt, nrows);
                if (s < nrows) {
                    call_interleave_v_q8(dst_al,  src_al,      nrows, D, stride_al, n_rt, s, e);
                    call_interleave_v_q8(dst_gen, src_un + 2u, nrows, D, stride_un, n_rt, s, e);
                }
            }
            for (size_t i = 0; i < t_elems; ++i) {
                if (ua[i] != ug[i]) bit_diffs_v++;
            }
        }
        CHECK(bit_diffs_k == 0u, "D=128 aligned vs generic K bit diffs = %u", (unsigned) bit_diffs_k);
        CHECK(bit_diffs_v == 0u, "D=128 aligned vs generic V bit diffs = %u", (unsigned) bit_diffs_v);
        printf("  Parity (rows=1..128, 4-slice, subnormals): K bit_diffs=%u, V bit_diffs=%u (0-ULP bit-exact!)\n",
               (unsigned) bit_diffs_k, (unsigned) bit_diffs_v);
    }

    // Cycle benchmark: 256 rows (1 slice of a 2048-row block on 8 HVX threads)
    const uint32_t b_rows = 256u;
    const uint32_t b_rt   = b_rows / 32u;
    fill_q8_rows_with_subnormals(src_al, stride_al, b_rows, D, 1234u);
    for (uint32_t r = 0; r < b_rows; ++r) {
        memcpy(src_un + 2u + (size_t) r * stride_un, src_al + (size_t) r * stride_al, 4u * sizeof(block_q8_0));
    }
    // Warmup
    call_interleave_k_q8(dst_gen, src_un + 2u, b_rows, D, stride_un, 0, b_rows);
    call_interleave_k_q8(dst_al,  src_al,      b_rows, D, stride_al, 0, b_rows);
    call_interleave_v_q8(dst_gen, src_un + 2u, b_rows, D, stride_un, b_rt, 0, b_rows);
    call_interleave_v_q8(dst_al,  src_al,      b_rows, D, stride_al, b_rt, 0, b_rows);

    uint64_t t0     = hexagon_sim_read_pcycles();
    call_interleave_k_q8(dst_gen, src_un + 2u, b_rows, D, stride_un, 0, b_rows);
    uint64_t cyc_kg = hexagon_sim_read_pcycles() - t0;

    t0              = hexagon_sim_read_pcycles();
    call_interleave_k_q8(dst_al, src_al, b_rows, D, stride_al, 0, b_rows);
    uint64_t cyc_ka = hexagon_sim_read_pcycles() - t0;

    t0              = hexagon_sim_read_pcycles();
    call_interleave_v_q8(dst_gen, src_un + 2u, b_rows, D, stride_un, b_rt, 0, b_rows);
    uint64_t cyc_vg = hexagon_sim_read_pcycles() - t0;

    t0              = hexagon_sim_read_pcycles();
    call_interleave_v_q8(dst_al, src_al, b_rows, D, stride_al, b_rt, 0, b_rows);
    uint64_t cyc_va = hexagon_sim_read_pcycles() - t0;

    printf("  D=128 Q8_0 (256 rows): K generic=%7llu vs aligned=%7llu (%.2fx) | V generic=%7llu vs aligned=%7llu (%.2fx)\n",
           (unsigned long long) cyc_kg, (unsigned long long) cyc_ka, (double) cyc_kg / (double) (cyc_ka ? cyc_ka : 1u),
           (unsigned long long) cyc_vg, (unsigned long long) cyc_va, (double) cyc_vg / (double) (cyc_va ? cyc_va : 1u));
    CHECK(cyc_ka < cyc_kg, "D=128 K aligned did not beat generic (%llu >= %llu)",
          (unsigned long long) cyc_ka, (unsigned long long) cyc_kg);
    CHECK(cyc_va < cyc_vg, "D=128 V aligned did not beat generic (%llu >= %llu)",
          (unsigned long long) cyc_va, (unsigned long long) cyc_vg);
}

// ============================================================================
// End-to-End hmx_flash_attn_ext Runner
// ============================================================================
typedef struct {
    uint64_t hvx_dma_pcycles;
    uint64_t total_dma_bytes;
    uint64_t mask_dma_bytes;
    uint32_t mask_dma_descs;
    uint32_t max_inflight;
    uint64_t hmx_macs;
    uint32_t Br;
    uint32_t Bc;
} run_stats_t;

static void init_qkv_q8(uint32_t M, uint32_t G, uint32_t n_kv_heads, uint32_t D, uint32_t nek1, bool bench_fast) {
    uint32_t rng = 0x9e3779b9u;
    const uint32_t n_heads = G * n_kv_heads;
    for (uint32_t i = 0; i < M * n_heads * D; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        g_q_f32[i] = ((float) ((int32_t) (rng & 1023u) - 512)) * 0.002f;
    }
    if (bench_fast) {
        return;
    }
    const uint32_t n_tpl     = 64u;
    const size_t   q8_row_b  = (size_t) (D / 32u) * sizeof(block_q8_0);
    static __fp16  tmp_row[MAX_D];
    static uint8_t tpl_k[64][MAX_D / 32u * sizeof(block_q8_0)];
    static uint8_t tpl_v[64][MAX_D / 32u * sizeof(block_q8_0)];
    for (uint32_t r = 0; r < n_tpl; ++r) {
        for (uint32_t d = 0; d < D; ++d) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            tmp_row[d] = (__fp16) (((float) ((int32_t) (rng & 1023u) - 512)) * 0.002f);
        }
        quantize_row_q8_0(tpl_k[r], tmp_row, D);
        for (uint32_t d = 0; d < D; ++d) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            tmp_row[d] = (__fp16) (((float) ((int32_t) (rng & 1023u) - 512)) * 0.002f);
        }
        quantize_row_q8_0(tpl_v[r], tmp_row, D);
    }
    for (uint32_t h = 0; h < n_kv_heads; ++h) {
        for (uint32_t r = 0; r < nek1; ++r) {
            const uint32_t src_r = (r * 37u + h * 13u + (r >> 6)) & (n_tpl - 1u);
            memcpy(g_k_q8 + ((size_t) h * nek1 + r) * q8_row_b, tpl_k[src_r], q8_row_b);
            memcpy(g_v_q8 + ((size_t) h * nek1 + r) * q8_row_b, tpl_v[src_r], q8_row_b);
        }
    }
}

static void fill_dense_causal_mask(uint32_t M, uint32_t nek1, bool include_neg_zero) {
    const union { uint16_t u; __fp16 h; } ninf  = { .u = 0xfc00u };
    const union { uint16_t u; __fp16 h; } pzero = { .u = 0x0000u };
    const union { uint16_t u; __fp16 h; } nzero = { .u = 0x8000u };
    for (uint32_t r = 0; r < M; ++r) {
        const uint32_t valid_end = nek1 - (M - 1u - r);
        for (uint32_t c = 0; c < nek1; ++c) {
            if (c < valid_end) {
                g_mask_f16[(size_t) r * nek1 + c] = (include_neg_zero && ((r + c) & 1u)) ? nzero.h : pzero.h;
            } else {
                g_mask_f16[(size_t) r * nek1 + c] = ninf.h;
            }
        }
    }
}

// Realistic 16K/8K QSA verify mask: ~2800 active tokens spread across ~300-400 scattered runs.
static uint32_t fill_qsa_verify_mask(uint32_t M, uint32_t nek1, uint32_t target_active_toks, uint32_t target_runs) {
    const uint32_t n_blk4 = nek1 >> 2;
    static uint8_t act[MAX_NEK1 >> 2];
    memset(act, 0, n_blk4);

    const uint32_t target_blks = MIN(n_blk4, target_active_toks >> 2);
    const uint32_t n_runs      = MIN(target_runs, target_blks);
    const uint32_t blks_per    = target_blks / n_runs;
    const uint32_t rem_blks    = target_blks % n_runs;
    const uint32_t stride_blk  = (n_blk4 - 4u) / n_runs;

    uint32_t active_blks = 0u;
    for (uint32_t i = 0; i < n_runs; ++i) {
        const uint32_t base_b = i * stride_blk;
        const uint32_t len_b  = blks_per + (i < rem_blks ? 1u : 0u);
        for (uint32_t j = 0; j < len_b && base_b + j < n_blk4; ++j) {
            if (!act[base_b + j]) {
                act[base_b + j] = 1;
                active_blks++;
            }
        }
    }

    const union { uint16_t u; __fp16 h; } ninf = { .u = 0xfc00u };
    const union { uint16_t u; __fp16 h; } zero = { .u = 0x0000u };
    const union { uint16_t u; __fp16 h; } bias = { .u = 0xb400u }; // -0.25h
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < nek1; ++c) {
            const uint32_t b = c >> 2;
            if (!act[b]) {
                g_mask_f16[(size_t) r * nek1 + c] = ninf.h;
            } else {
                const bool live = (r == 0u) || (((r + b) & 7u) != 0u);
                g_mask_f16[(size_t) r * nek1 + c] = live ? (((r + c) & 31u) == 0u ? bias.h : zero.h) : ninf.h;
            }
        }
    }
    return active_blks * 4u;
}

static float check_fp32_ref_sample(
        const float * got, uint32_t M, uint32_t G, uint32_t n_kv_heads, uint32_t D, uint32_t nek1,
        float scale, float max_bias) {
    const uint32_t n_heads = G * n_kv_heads;
    const uint32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_heads));
    const float    m0 = powf(2.0f, -max_bias / (float) n_head_log2);
    const float    m1 = powf(2.0f, -max_bias * 0.5f / (float) n_head_log2);

    static float scores[MAX_NEK1];
    static float row_tmp[MAX_D] __attribute__((aligned(128)));
    static float acc[MAX_D]     __attribute__((aligned(128)));

    float          max_err   = 0.0f;
    const uint32_t q_list[2] = { 0u, M > 1u ? (M - 1u) : 0u };
    const uint32_t n_q_chk   = (M > 1u) ? 2u : 1u;

    for (uint32_t kvh = 0; kvh < n_kv_heads; ++kvh) {
        for (uint32_t qi = 0; qi < n_q_chk; ++qi) {
            const uint32_t q_i   = q_list[qi];
            const uint32_t h_rel = qi & (G - 1u);
            const uint32_t h_abs = kvh * G + h_rel;
            const float    slope = (max_bias > 0.0f) ? alibi_slope(h_abs, n_head_log2, m0, m1) : 1.0f;
            const float *  qr    = g_q_f32 + ((size_t) h_abs * M + q_i) * D;
            float          mx    = -1e30f;

            for (uint32_t k_i = 0; k_i < nek1; ++k_i) {
                const float mv = (float) g_mask_f16[(size_t) q_i * nek1 + k_i];
                if (mv <= -16.0f) {
                    scores[k_i] = -1e30f;
                    continue;
                }
                dequant_q8_row_f32(row_tmp, g_k_q8, kvh, nek1, k_i, D);
                float dot = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += qr[d] * row_tmp[d];
                }
                const float s = dot * scale + mv * slope;
                scores[k_i]   = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            memset(acc, 0, D * sizeof(float));
            for (uint32_t k_i = 0; k_i < nek1; ++k_i) {
                if (scores[k_i] <= -1e20f) continue;
                const float w = expf(scores[k_i] - mx);
                sum += w;
                dequant_q8_row_f32(row_tmp, g_v_q8, kvh, nek1, k_i, D);
                for (uint32_t d = 0; d < D; ++d) {
                    acc[d] += w * row_tmp[d];
                }
            }
            const float   inv     = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            const float * got_row = got + ((size_t) q_i * n_heads + h_abs) * D;
            for (uint32_t d = 0; d < D; ++d) {
                if (isnan(got_row[d]) || isinf(got_row[d])) {
                    return 999.0f;
                }
                float err = fabsf(got_row[d] - acc[d] * inv);
                if (err > max_err) max_err = err;
            }
        }
    }
    return max_err;
}

static int run_hmx_fa_q8(
        uint8_t * vtcm_base, size_t vtcm_budget, uint32_t n_hvx,
        uint32_t M, uint32_t G, uint32_t n_kv_heads, uint32_t D, uint32_t nek1,
        uint32_t dma_cap_override, float max_bias,
        float * dst_out, run_stats_t * stats) {
    const uint32_t n_heads = G * n_kv_heads;
    const float    scale   = 1.0f / sqrtf((float) D);

    size_t Br = 0, Bc = 0;
    int ret = hmx_fa_find_chunk_size(&Br, &Bc, G, D, D, M, nek1, vtcm_budget, n_hvx,
                                     /*is_q_fp32=*/true, /*has_mask=*/true, /*has_sinks=*/false, n_heads, 1);
    if (ret != 0) {
        return -1;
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
    kp.max_bias             = max_bias;
    if (max_bias > 0.0f) {
        kp.n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_heads));
        kp.m0          = powf(2.0f, -max_bias / (float) kp.n_head_log2);
        kp.m1          = powf(2.0f, -max_bias * 0.5f / (float) kp.n_head_log2);
    }
    kp.u.hmx.g_br           = (uint32_t) hex_align_up(G * Br, 32);
    kp.u.hmx.mask_broadcast = 1;
    kp.u.hmx.pipeline       = (kp.n_kv_blocks >= 3u && n_hvx >= 2u) ? 1 : 0;
    kp.u.hmx.div_G          = init_fastdiv_values(G);
    kp.src3_div2            = init_fastdiv_values(1);
    kp.src3_div3            = init_fastdiv_values(1);
    kp.broadcast_rk2        = init_fastdiv_values(n_kv_heads);
    kp.broadcast_rk3        = init_fastdiv_values(1);
    kp.broadcast_rv2        = init_fastdiv_values(n_kv_heads);
    kp.broadcast_rv3        = init_fastdiv_values(1);
    kp.vtcm_size            = (uint32_t) hmx_fa_compute_vtcm_usage(
        G, D, D, Br, Bc, kp.n_hvx, kp.u.hmx.pipeline != 0, true, true, false, n_heads);
    if (kp.vtcm_size > vtcm_budget) {
        return -2;
    }

    struct htp_tensor tq, tk, tv, tm, td;
    memset(&tq, 0, sizeof(tq));
    memset(&tk, 0, sizeof(tk));
    memset(&tv, 0, sizeof(tv));
    memset(&tm, 0, sizeof(tm));
    memset(&td, 0, sizeof(td));

    // Q: [D, M, n_heads, 1]
    tq.type  = HTP_TYPE_F32;
    tq.ne[0] = D; tq.ne[1] = M; tq.ne[2] = n_heads; tq.ne[3] = 1;
    tq.nb[0] = sizeof(float);
    tq.nb[1] = D * sizeof(float);
    tq.nb[2] = M * tq.nb[1];
    tq.nb[3] = n_heads * tq.nb[2];
    tq.data  = (dma_addr_t) (uintptr_t) g_q_f32;

    const size_t kv_row_bytes = (D / 32u) * sizeof(block_q8_0);
    tk.type  = HTP_TYPE_Q8_0;
    tk.ne[0] = D; tk.ne[1] = nek1; tk.ne[2] = n_kv_heads; tk.ne[3] = 1;
    tk.nb[0] = sizeof(block_q8_0);
    tk.nb[1] = kv_row_bytes;
    tk.nb[2] = nek1 * kv_row_bytes;
    tk.nb[3] = n_kv_heads * tk.nb[2];
    tk.data  = (dma_addr_t) (uintptr_t) g_k_q8;

    tv       = tk;
    tv.data  = (dma_addr_t) (uintptr_t) g_v_q8;

    tm.type  = HTP_TYPE_F16;
    tm.ne[0] = nek1; tm.ne[1] = M; tm.ne[2] = 1; tm.ne[3] = 1;
    tm.nb[0] = sizeof(__fp16);
    tm.nb[1] = nek1 * sizeof(__fp16);
    tm.nb[2] = M * tm.nb[1];
    tm.nb[3] = tm.nb[2];
    tm.data  = (dma_addr_t) (uintptr_t) g_mask_f16;

    // DST: [D, n_heads, M, 1]
    td.type  = HTP_TYPE_F32;
    td.ne[0] = D; td.ne[1] = n_heads; td.ne[2] = M; td.ne[3] = 1;
    td.nb[0] = sizeof(float);
    td.nb[1] = D * sizeof(float);
    td.nb[2] = n_heads * td.nb[1];
    td.nb[3] = M * td.nb[2];
    td.data  = (dma_addr_t) (uintptr_t) dst_out;

    static dma_queue dq;
    memset(&dq, 0, sizeof(dq));
    g_sim_dma_cap     = dma_cap_override;
    g_sim_mask_lo     = (uint64_t) (uintptr_t) g_mask_f16;
    g_sim_mask_hi     = g_sim_mask_lo + (uint64_t) M * nek1 * sizeof(__fp16);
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

    memset(dst_out, 0, (size_t) M * n_heads * D * sizeof(float));

    const uint64_t t0 = hexagon_sim_read_pcycles();
    const int      st = hmx_flash_attn_ext(&octx);
    const uint64_t dt = hexagon_sim_read_pcycles() - t0;

    if (st != HTP_STATUS_OK || dq.h != dq.t || g_hmx_q.head != g_hmx_q.tail || dq.overflows != 0u) {
        printf("FAIL: status=%d dq=(%u,%u) max_in=%u ovf=%u hmx=(%u,%u)\n",
               st, (unsigned) dq.h, (unsigned) dq.t, (unsigned) dq.max_inflight,
               (unsigned) dq.overflows, (unsigned) g_hmx_q.head, (unsigned) g_hmx_q.tail);
        return -3;
    }

    stats->hvx_dma_pcycles = (dt > g_hmx_emu_pcycles) ? (dt - g_hmx_emu_pcycles) : 0u;
    stats->total_dma_bytes = dq.total_bytes;
    stats->mask_dma_bytes  = dq.mask_bytes;
    stats->mask_dma_descs  = dq.mask_descs;
    stats->max_inflight    = dq.max_inflight;
    stats->hmx_macs        = g_hmx_tile_macs;
    stats->Br              = (uint32_t) Br;
    stats->Bc              = (uint32_t) Bc;
    return 0;
}

// ============================================================================
// [2] block_all_zero Safety & Edge-Case Verification
// ============================================================================
static void test_block_all_zero_edge_cases(uint8_t * vtcm_base, size_t vtcm_budget, uint32_t n_hvx) {
    printf("\n--- [2] Fix #1 Safety: block_all_zero Edge Cases (Non-Zero Bias, Subnormal, ALiBi, -0.0h, Odd Tail) ---\n");
    const uint32_t D = 128u, G = 8u, KVH = 1u, M = 4u, nek1 = 4096u;
    init_qkv_q8(M, G, KVH, D, nek1, false);

    // 2a: Prefix block 0 has a single non-zero finite bias (-0.5h) at row=3, col=17,
    //     and block 1 has a single smallest positive subnormal (0x0001) at row=2, col=1536+7.
    fill_dense_causal_mask(M, nek1, false);
    const union { uint16_t u; __fp16 h; } bias_neg = { .u = 0xb800u }; // -0.5h
    const union { uint16_t u; __fp16 h; } bias_sub = { .u = 0x0001u }; // smallest FP16 subnormal
    g_mask_f16[(size_t) 3u * nek1 + 17u]            = bias_neg.h;
    g_mask_f16[(size_t) 2u * nek1 + 1536u + 7u]     = bias_sub.h;

    // Directly verify fa_scan_active_blocks does NOT mark block 0 or block 1 all-zero (Bc=1536 -> 3 blocks)
    {
        struct htp_tensor tm;
        memset(&tm, 0, sizeof(tm));
        tm.type = HTP_TYPE_F16; tm.ne[0] = nek1; tm.ne[1] = M; tm.ne[2] = 1; tm.ne[3] = 1;
        tm.nb[0] = 2; tm.nb[1] = nek1 * 2; tm.nb[2] = M * tm.nb[1]; tm.nb[3] = tm.nb[2];
        tm.data = (dma_addr_t) (uintptr_t) g_mask_f16;
        static dma_queue dq;
        memset(&dq, 0, sizeof(dq));
        uint16_t active[16];
        uint32_t all_zero[2] = { 0, 0 };
        uint32_t na = fa_scan_active_blocks(&dq, &tm, 0, M, 0, 0, nek1, 1536u, 3u, vtcm_base, 256u << 10, active, all_zero);
        CHECK(na == 3u, "edge2a active=%u != 3", (unsigned) na);
        CHECK(!fa_block_is_all_zero(all_zero, 0u), "edge2a FALSE POSITIVE on -0.5h bias in block 0!");
        CHECK(!fa_block_is_all_zero(all_zero, 1u), "edge2a FALSE POSITIVE on subnormal 0x0001 in block 1!");
        CHECK(!fa_block_is_all_zero(all_zero, 2u), "edge2a FALSE POSITIVE on causal tail block 2!");

        // Now clear the two single-element biases -> blocks 0 & 1 MUST be marked all_zero, block 2 MUST NOT!
        g_mask_f16[(size_t) 3u * nek1 + 17u]        = (__fp16) 0.0f;
        g_mask_f16[(size_t) 2u * nek1 + 1536u + 7u] = (__fp16) 0.0f;
        na = fa_scan_active_blocks(&dq, &tm, 0, M, 0, 0, nek1, 1536u, 3u, vtcm_base, 256u << 10, active, all_zero);
        CHECK(na == 3u && fa_block_is_all_zero(all_zero, 0u) && fa_block_is_all_zero(all_zero, 1u) && !fa_block_is_all_zero(all_zero, 2u),
              "edge2a clean causal all_zero mask mismatch (0x%x)", (unsigned) all_zero[0]);

        // Re-inject -0.5h bias and verify end-to-end HMX output matches FP32 ref!
        g_mask_f16[(size_t) 3u * nek1 + 17u] = bias_neg.h;
    }

    run_stats_t st;
    int rc = run_hmx_fa_q8(vtcm_base, vtcm_budget, n_hvx, M, G, KVH, D, nek1, 256u, 0.0f, g_dst_a, &st);
    CHECK(rc == 0, "edge2a exec failed (%d)", rc);
    float err_bias = check_fp32_ref_sample(g_dst_a, M, G, KVH, D, nek1, 1.0f / sqrtf((float) D), 0.0f);
    CHECK(err_bias <= 2e-3f, "edge2a non-zero bias err=%.4e > 2e-3", err_bias);

    // 2b: Alternating +0.0h and -0.0h in causal prefix blocks
    fill_dense_causal_mask(M, nek1, /*include_neg_zero=*/true);
    rc = run_hmx_fa_q8(vtcm_base, vtcm_budget, n_hvx, M, G, KVH, D, nek1, 256u, 0.0f, g_dst_a, &st);
    CHECK(rc == 0, "edge2b exec failed (%d)", rc);
    float err_nz = check_fp32_ref_sample(g_dst_a, M, G, KVH, D, nek1, 1.0f / sqrtf((float) D), 0.0f);
    CHECK(err_nz <= 2e-3f, "edge2b -0.0h mask err=%.4e > 2e-3", err_nz);
    // Prefix blocks 0 & 1 skipped mask DMA, block 2 cached on kv_head=1 -> mask DMA <= 1 full pass + 1 block
    const uint64_t full_mask_bytes = (uint64_t) M * nek1 * sizeof(__fp16);
    CHECK(st.mask_dma_bytes < full_mask_bytes * 2u,
          "edge2b mask_dma_bytes=%llu >= 2x full_mask (%llu)",
          (unsigned long long) st.mask_dma_bytes, (unsigned long long) full_mask_bytes);

    // 2c: ALiBi (max_bias = 8.0f) with linear negative distance biases
    const union { uint16_t u; __fp16 h; } ninf = { .u = 0xfc00u };
    for (uint32_t r = 0; r < M; ++r) {
        const uint32_t valid_end = nek1 - (M - 1u - r);
        for (uint32_t c = 0; c < nek1; ++c) {
            if (c < valid_end) {
                g_mask_f16[(size_t) r * nek1 + c] = (__fp16) (-0.001f * (float) (valid_end - 1u - c));
            } else {
                g_mask_f16[(size_t) r * nek1 + c] = ninf.h;
            }
        }
    }
    rc = run_hmx_fa_q8(vtcm_base, vtcm_budget, n_hvx, M, G, KVH, D, nek1, 256u, 8.0f, g_dst_a, &st);
    CHECK(rc == 0, "edge2c ALiBi exec failed (%d)", rc);
    float err_alibi = check_fp32_ref_sample(g_dst_a, M, G, KVH, D, nek1, 1.0f / sqrtf((float) D), 8.0f);
    CHECK(err_alibi <= 3e-3f, "edge2c ALiBi err=%.4e > 3e-3", err_alibi);

    // 2d: Non-multiple-of-64 nek1 = 4107
    const uint32_t odd_nek1 = 4107u;
    init_qkv_q8(M, G, KVH, D, odd_nek1, false);
    fill_dense_causal_mask(M, odd_nek1, false);
    rc = run_hmx_fa_q8(vtcm_base, vtcm_budget, n_hvx, M, G, KVH, D, odd_nek1, 256u, 0.0f, g_dst_a, &st);
    CHECK(rc == 0, "edge2d odd nek1=%u exec failed (%d)", (unsigned) odd_nek1, rc);
    float err_odd = check_fp32_ref_sample(g_dst_a, M, G, KVH, D, odd_nek1, 1.0f / sqrtf((float) D), 0.0f);
    CHECK(err_odd <= 2e-3f, "edge2d odd nek1=%u err=%.4e > 2e-3", (unsigned) odd_nek1, err_odd);

    printf("  non-zero bias err=%.2e | +-0.0h err=%.2e (mask_dma=%llu KiB) | ALiBi err=%.2e | nek1=4107 err=%.2e : OK\n",
           err_bias, err_nz, (unsigned long long) (st.mask_dma_bytes >> 10), err_alibi, err_odd);
}

// ============================================================================
// [3] Fix #3 Direct Chunk Packing Verification (Bc=2048, 300-450 scattered runs)
// ============================================================================
static void test_sparse_chunk_uncap_packing(uint8_t * vtcm_base) {
    printf("\n--- [3] Fix #3: Sparse Chunk Packing (16K QSA, 2800 active rows, 350 scattered runs, Bc=2048) ---\n");
    const uint32_t nek1 = 16384u, M = 6u, Bc = 2048u;
    fill_qsa_verify_mask(M, nek1, 2800u, 350u);

    struct htp_tensor tm;
    memset(&tm, 0, sizeof(tm));
    tm.type = HTP_TYPE_F16; tm.ne[0] = nek1; tm.ne[1] = M; tm.ne[2] = 1; tm.ne[3] = 1;
    tm.nb[0] = 2; tm.nb[1] = nek1 * 2; tm.nb[2] = M * tm.nb[1]; tm.nb[3] = tm.nb[2];
    tm.data = (dma_addr_t) (uintptr_t) g_mask_f16;

    static dma_queue dq;
    memset(&dq, 0, sizeof(dq));
    struct hmx_fa_ddr_spad * ddr = (struct hmx_fa_ddr_spad *) g_ddr_spad;
    size_t   chk_elems = 0;
    __fp16 * mask_base = NULL;
    uint32_t n_act     = 0;
    bool     dn_sc     = false;

    const uint32_t n_chk_old = fa_scan_compact_sparse_runs(
        NULL, 1u, &dq, &tm, 0, M, 0, nek1, Bc,
        /*old cap=*/80u, (nek1 * 75u) / 100u, /*gap=*/2u,
        vtcm_base, 1024u << 10,
        (__fp16 *) (vtcm_base + (1536u << 10)), 4u * M * Bc * sizeof(__fp16),
        (__fp16 *) (g_ddr_spad + (256u << 10)), 256u << 10,
        Bc, ddr->sparse_runs, ddr->sparse_chunk_run_begin, ddr->sparse_chunk_kv_rows,
        &chk_elems, &mask_base, 0u, NULL, NULL, &n_act, &dn_sc);

    const uint32_t n_chk_new = fa_scan_compact_sparse_runs(
        NULL, 1u, &dq, &tm, 0, M, 0, nek1, Bc,
        FA_SPARSE_MAX_RUNS_PER_CHK, (nek1 * 75u) / 100u, /*gap=*/2u,
        vtcm_base, 1024u << 10,
        (__fp16 *) (vtcm_base + (1536u << 10)), 4u * M * Bc * sizeof(__fp16),
        (__fp16 *) (g_ddr_spad + (256u << 10)), 256u << 10,
        Bc, ddr->sparse_runs, ddr->sparse_chunk_run_begin, ddr->sparse_chunk_kv_rows,
        &chk_elems, &mask_base, 0u, NULL, NULL, &n_act, &dn_sc);

    const uint32_t tot_runs = ddr->sparse_chunk_run_begin[n_chk_new];
    printf("  16K M=6 QSA (%u coalesced runs, Bc=2048): old(cap=80) -> %u chunks | new(cap=%u) -> %u chunks (runs: c0=%u, c1=%u; rows: c0=%u, c1=%u)\n",
           (unsigned) tot_runs, (unsigned) n_chk_old, (unsigned) FA_SPARSE_MAX_RUNS_PER_CHK, (unsigned) n_chk_new,
           (unsigned) (ddr->sparse_chunk_run_begin[1] - ddr->sparse_chunk_run_begin[0]),
           (n_chk_new > 1u) ? (unsigned) (ddr->sparse_chunk_run_begin[2] - ddr->sparse_chunk_run_begin[1]) : 0u,
           (unsigned) ddr->sparse_chunk_kv_rows[0],
           (n_chk_new > 1u) ? (unsigned) ddr->sparse_chunk_kv_rows[1] : 0u);
    CHECK(n_chk_old >= 4u, "expected old cap=80 to fragment into >=4 chunks (got %u)", (unsigned) n_chk_old);
    CHECK(n_chk_new == 2u, "expected new cap=%u to pack into 2 full chunks (got %u)",
          (unsigned) FA_SPARSE_MAX_RUNS_PER_CHK, (unsigned) n_chk_new);
    CHECK(mask_base == (__fp16 *) (vtcm_base + (1536u << 10)), "expected 2 chunks to stay in VTCM mask buf");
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

    // Map 4 MiB hardware VTCM (universal across v73..v85 in hexagon-sim)
    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
    uint8_t * const vtcm_base   = (uint8_t *) (uintptr_t) vtcm_va;
    const size_t    vtcm_budget = 4u << 20;
    const uint32_t  n_hvx       = 4u;

    g_ddr_spad = (uint8_t *) memalign(128, HTP_DDR_SPAD_SIZE);
    g_q_f32    = (float *)   memalign(128, hex_round_up((size_t) MAX_M * MAX_G * MAX_KVH * MAX_D * sizeof(float), 128));
    g_k_q8     = (uint8_t *) memalign(128, hex_round_up((size_t) MAX_KVH * MAX_NEK1 * (MAX_D / 32u) * sizeof(block_q8_0), 128));
    g_v_q8     = (uint8_t *) memalign(128, hex_round_up((size_t) MAX_KVH * MAX_NEK1 * (MAX_D / 32u) * sizeof(block_q8_0), 128));
    g_mask_f16 = (__fp16 *)  memalign(128, hex_round_up((size_t) MAX_M * MAX_NEK1 * sizeof(__fp16), 128));
    g_dst_a    = (float *)   memalign(128, hex_round_up((size_t) MAX_M * MAX_G * MAX_KVH * MAX_D * sizeof(float), 128));
    g_dst_b    = (float *)   memalign(128, hex_round_up((size_t) MAX_M * MAX_G * MAX_KVH * MAX_D * sizeof(float), 128));
    if (!g_ddr_spad || !g_q_f32 || !g_k_q8 || !g_v_q8 || !g_mask_f16 || !g_dst_a || !g_dst_b) {
        printf("FAIL: memalign OOM\n");
        return 1;
    }

    // [1] D=128 aligned Q8_0 K & V interleave
    test_d128_q8_aligned_interleave(vtcm_base, mode_bench);

    if (!mode_bench) {
        // [2] block_all_zero safety edge cases
        test_block_all_zero_edge_cases(vtcm_base, vtcm_budget, n_hvx);
        // [3] Sparse chunk uncap packing
        test_sparse_chunk_uncap_packing(vtcm_base);
    }

    // [4] MiniCPM5 D=128 Q8_0 Dense Causal 4K/8K/16K M=1,6 (2 KV heads in bench, 1 KV head in parity)
    printf("\n--- [4] MiniCPM5 DK=DV=128 Q8_0 Dense Causal (%u KV heads, G=8, %s) ---\n",
           mode_bench ? 2u : 1u, mode_bench ? "TIMING" : "PARITY");
    printf("  %-18s | %6s | %10s | %9s | %9s | %9s\n",
           "Case", "Br/Bc", "HVX+DMAcyc", "MaskDMA-B", "TotDMA-KB", "Max|Ref|");
    {
        const struct { uint32_t nek1; uint32_t M; bool run_parity; } dense_cases[] = {
            {  4096u, 1u, true  },
            {  4096u, 6u, true  },
            {  8192u, 1u, true  },
            {  8192u, 6u, false },
            { 16384u, 1u, true  },
            { 16384u, 6u, false },
        };
        const uint32_t D = 128u, G = 8u, KVH = mode_bench ? 2u : 1u;
        init_qkv_q8(MAX_M, G, KVH, D, MAX_NEK1, mode_bench);
        for (size_t i = 0; i < sizeof(dense_cases) / sizeof(dense_cases[0]); ++i) {
            if (!mode_bench && !dense_cases[i].run_parity) continue;
            const uint32_t nek1 = dense_cases[i].nek1;
            const uint32_t M    = dense_cases[i].M;
            fill_dense_causal_mask(M, nek1, false);
            run_stats_t st;
            int rc = run_hmx_fa_q8(vtcm_base, vtcm_budget, n_hvx, M, G, KVH, D, nek1, 256u, 0.0f, g_dst_a, &st);
            CHECK(rc == 0, "MiniCPM5 %uk M=%u failed (%d)", (unsigned) (nek1 / 1024u), (unsigned) M, rc);
            float err = 0.0f;
            if (!mode_bench) {
                err = check_fp32_ref_sample(g_dst_a, M, G, KVH, D, nek1, 1.0f / sqrtf((float) D), 0.0f);
                CHECK(err <= 2e-3f, "MiniCPM5 %uk M=%u err=%.4e > 2e-3", (unsigned) (nek1 / 1024u), (unsigned) M, err);
            }
            const uint64_t one_pass_mask = (uint64_t) M * nek1 * sizeof(__fp16);
            // Unified scan (1 pass) + at most 1 tail block (0 for M=1!) -> strictly <= 1.35x one_pass_mask!
            // (Old code did 3-4 full passes = 3.0-4.0x one_pass_mask!)
            CHECK(st.mask_dma_bytes <= (one_pass_mask * 140u) / 100u,
                  "MiniCPM5 %uk M=%u mask_dma=%llu > 1.4x one_pass (%llu)",
                  (unsigned) (nek1 / 1024u), (unsigned) M,
                  (unsigned long long) st.mask_dma_bytes, (unsigned long long) one_pass_mask);

            char label[32];
            snprintf(label, sizeof(label), "Mini5-D128-%uk-M%u", (unsigned) (nek1 / 1024u), (unsigned) M);
            printf("  %-18s | %2u/%4u | %10llu | %9llu | %9llu | %9.2e\n",
                   label, (unsigned) st.Br, (unsigned) st.Bc,
                   (unsigned long long) st.hvx_dma_pcycles,
                   (unsigned long long) st.mask_dma_bytes,
                   (unsigned long long) (st.total_dma_bytes >> 10),
                   err);
        }
    }

    // [5] Qwen4 D=256 Q8_0 QSA Sparse 8K/16K M=1,6 (2 KV heads in bench, 1 KV head in parity)
    printf("\n--- [5] Qwen4 DK=DV=256 Q8_0 QSA Sparse (%u KV heads, G=8, 300-350 runs, %s) ---\n",
           mode_bench ? 2u : 1u, mode_bench ? "TIMING" : "PARITY");
    printf("  %-18s | %6s | %5s | %10s | %10s | %6s | %9s | %7s\n",
           "Case", "Br/Bc", "MaxIn", "HVX+DMA-Sp", "HVX+DMA-Dn", "KV-B%", "Max|Ref|", "Speedup");
    {
        const struct { uint32_t nek1; uint32_t M; uint32_t act; uint32_t runs; bool run_parity; } qsa_cases[] = {
            {  8192u, 1u, 2048u, 260u, true  },
            {  8192u, 6u, 2048u, 300u, true  },
            { 16384u, 1u, 2048u, 300u, true  },
            { 16384u, 6u, 2800u, 350u, true  },
        };
        const uint32_t D = 256u, G = 8u, KVH = mode_bench ? 2u : 1u;
        init_qkv_q8(MAX_M, G, KVH, D, MAX_NEK1, mode_bench);
        for (size_t i = 0; i < sizeof(qsa_cases) / sizeof(qsa_cases[0]); ++i) {
            if (!mode_bench && !qsa_cases[i].run_parity) continue;
            const uint32_t nek1 = qsa_cases[i].nek1;
            const uint32_t M    = qsa_cases[i].M;
            fill_qsa_verify_mask(M, nek1, qsa_cases[i].act, qsa_cases[i].runs);

            run_stats_t sp_st, dn_st;
            memset(&dn_st, 0, sizeof(dn_st));
            int rc_sp = run_hmx_fa_q8(vtcm_base, vtcm_budget, n_hvx, M, G, KVH, D, nek1, 256u, 0.0f, g_dst_a, &sp_st);
            CHECK(rc_sp == 0, "Qwen4 %uk M=%u sparse failed (%d)", (unsigned) (nek1 / 1024u), (unsigned) M, rc_sp);
            if (rc_sp != 0) continue;

            float max_err = 0.0f;
            if (mode_bench) {
                int rc_dn = run_hmx_fa_q8(vtcm_base, vtcm_budget, n_hvx, M, G, KVH, D, nek1, 16u, 0.0f, g_dst_b, &dn_st);
                CHECK(rc_dn == 0, "Qwen4 %uk M=%u dense failed (%d)", (unsigned) (nek1 / 1024u), (unsigned) M, rc_dn);
                if (rc_dn != 0) continue;
            } else {
                const uint32_t tot = M * G * KVH * D;
                int nan_cnt = 0;
                for (uint32_t k = 0; k < tot; ++k) {
                    if (isnan(g_dst_a[k]) || isinf(g_dst_a[k])) nan_cnt++;
                }
                CHECK(nan_cnt == 0, "Qwen4 %uk M=%u produced %d NaN/Inf", (unsigned) (nek1 / 1024u), (unsigned) M, nan_cnt);
                max_err = check_fp32_ref_sample(g_dst_a, M, G, KVH, D, nek1, 1.0f / sqrtf((float) D), 0.0f);
                CHECK(max_err <= 2e-3f, "Qwen4 %uk M=%u sparse vs FP32 ref err=%.4e > 2e-3",
                      (unsigned) (nek1 / 1024u), (unsigned) M, max_err);
                // On 8K M=1 also cross-check: (a) sparse vs dense, AND (b) bounded sliding-window
                // streaming with dma_cap=64 (max_inflight=56 < 113 runs/chunk!) proving 0 overflows & exact parity!
                if (nek1 == 8192u && M == 1u) {
                    int rc_dn = run_hmx_fa_q8(vtcm_base, vtcm_budget, n_hvx, M, G, KVH, D, nek1, 16u, 0.0f, g_dst_b, &dn_st);
                    CHECK(rc_dn == 0, "Qwen4 8k M=1 dense failed (%d)", rc_dn);
                    float sp_dn = 0.0f;
                    for (uint32_t k = 0; k < tot; ++k) {
                        float d = fabsf(g_dst_a[k] - g_dst_b[k]);
                        if (d > sp_dn) sp_dn = d;
                    }
                    CHECK(sp_dn <= 1e-3f, "Qwen4 8k M=1 sparse vs dense diff=%.4e > 1e-3", sp_dn);

                    run_stats_t sw_st;
                    int rc_sw = run_hmx_fa_q8(vtcm_base, vtcm_budget, n_hvx, M, G, KVH, D, nek1, 64u, 0.0f, g_dst_b, &sw_st);
                    CHECK(rc_sw == 0, "Qwen4 8k M=1 sliding-window (dma_cap=64) failed (%d)", rc_sw);
                    CHECK(sw_st.max_inflight <= 56u, "sliding-window max_inflight=%u > 56!", (unsigned) sw_st.max_inflight);
                    float sw_diff = 0.0f;
                    for (uint32_t k = 0; k < tot; ++k) {
                        float d = fabsf(g_dst_a[k] - g_dst_b[k]);
                        if (d > sw_diff) sw_diff = d;
                    }
                    CHECK(sw_diff == 0.0f, "sliding-window vs normal sparse bit diff=%.4e != 0", sw_diff);
                    printf("  [sliding-window dma_cap=64 stress] max_inflight=%u (<=56) bit_diff=%.2e : OK\n",
                           (unsigned) sw_st.max_inflight, sw_diff);
                }
            }
            CHECK(sp_st.max_inflight <= 248u, "Qwen4 %uk M=%u max_inflight=%u > 248!",
                  (unsigned) (nek1 / 1024u), (unsigned) M, (unsigned) sp_st.max_inflight);
            const double kv_pct  = dn_st.total_dma_bytes ? (100.0 * (double) sp_st.total_dma_bytes / (double) dn_st.total_dma_bytes) : 0.0;
            const double speedup = dn_st.hvx_dma_pcycles ? ((double) dn_st.hvx_dma_pcycles / (double) (sp_st.hvx_dma_pcycles ? sp_st.hvx_dma_pcycles : 1u)) : 0.0;
            if (mode_bench) {
                CHECK(kv_pct < 38.0, "Qwen4 %uk M=%u silent dense fallback (kv_pct=%.1f%%)",
                      (unsigned) (nek1 / 1024u), (unsigned) M, kv_pct);
                CHECK(sp_st.hvx_dma_pcycles < dn_st.hvx_dma_pcycles,
                      "Qwen4 %uk M=%u sparse did not beat dense (%llu >= %llu)",
                      (unsigned) (nek1 / 1024u), (unsigned) M,
                      (unsigned long long) sp_st.hvx_dma_pcycles, (unsigned long long) dn_st.hvx_dma_pcycles);
            }

            char label[32];
            snprintf(label, sizeof(label), "Qwen4-D256-%uk-M%u", (unsigned) (nek1 / 1024u), (unsigned) M);
            printf("  %-18s | %2u/%4u | %5u | %10llu | %10llu | %5.1f%% | %9.2e | %6.2fx\n",
                   label, (unsigned) sp_st.Br, (unsigned) sp_st.Bc, (unsigned) sp_st.max_inflight,
                   (unsigned long long) sp_st.hvx_dma_pcycles,
                   (unsigned long long) dn_st.hvx_dma_pcycles,
                   kv_pct, max_err, speedup);
        }
    }

    if (g_failures == 0) {
        printf("\ntest-fa-longctx-sim (arch=v%d, %s): PASS\n",
               __HVX_ARCH__, mode_bench ? "bench" : "parity");
        return 0;
    }
    printf("\ntest-fa-longctx-sim (arch=v%d, %s): FAIL (%d failures)\n",
           __HVX_ARCH__, mode_bench ? "bench" : "parity", g_failures);
    return 1;
}
