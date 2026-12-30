// Hexagon simulator 0-ULP bit-exact parity & cycle/DMA benchmark for HTP_FA_FLAG_QSA_GATHER.
// Compares UNFUSED (head-split gather K + head-split gather V + HMX FLASH_ATTN_EXT[+QSA_STATS])
// against FUSED single-op HMX FLASH_ATTN_EXT (HTP_FA_FLAG_QSA_GATHER) on real hardware VTCM.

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

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                          \
        }                                                                          \
    } while (0)

static uint64_t g_worker_dma_bytes    = 0;
static uint64_t g_worker_copy_pcycles = 0;
static uint32_t g_worker_dma_errors   = 0;

void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    static dma_queue               th_dma[8];
    static struct htp_thread_trace th_tr[8];
    if (fn == fa_q_load_thread && n_workers > 1u) {
        fa_q_load_args_t * qa = (fa_q_load_args_t *) data;
        qa->rows_per_t = hex_align_up(qa->factx->g_br, 2);
        atomic_store(&qa->barrier, 1u);
        memset(&th_dma[0], 0, sizeof(th_dma[0]));
        htp_thread_t th = { &th_dma[0], &th_tr[0] };
        fn(&th, 1u, 0u, data);
        g_worker_dma_bytes    += th_dma[0].total_bytes;
        g_worker_copy_pcycles += th_dma[0].copy_pcycles;
        if (th_dma[0].h != th_dma[0].t || th_dma[0].overflows != 0u) g_worker_dma_errors++;
    } else {
        for (unsigned int i = 0; i < n_workers; ++i) {
            memset(&th_dma[i], 0, sizeof(th_dma[i]));
            htp_thread_t th = { &th_dma[i], &th_tr[i] };
            fn(&th, n_workers, i, data);
            g_worker_dma_bytes    += th_dma[i].total_bytes;
            g_worker_copy_pcycles += th_dma[i].copy_pcycles;
            if (th_dma[i].h != th_dma[i].t || th_dma[i].overflows != 0u) g_worker_dma_errors++;
        }
    }
}

static uint64_t g_hmx_emu_pcycles = 0;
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

static bool sim_tile_is_zero(const __fp16 * tile) {
    const HVX_Vector * tv = (const HVX_Vector *) tile;
    HVX_Vector         v  = Q6_V_vzero();
    for (uint32_t p = 0; p < 16u; ++p) {
        v = Q6_V_vor_VV(v, tv[p]);
    }
    return !fa_vec_any_nz(v);
}

static void sim_tile_madd(float acc[32][32], const __fp16 * a_tile, const __fp16 * b_tile) {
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
            acc_qf = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf, Q6_Vqf32_vmpy_VsfVsf(hvx_vec_splat_f32(av), *(const HVX_Vector *) b[k]));
            dirty  = true;
        }
        if (dirty) {
            *(HVX_Vector *) acc[i] = Q6_Vsf_equals_Vqf32(acc_qf);
        }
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
        const hmx_fa_o_update_job_t * job       = (const hmx_fa_o_update_job_t *) d.data;
        const size_t                  n_dv      = job->DV / 32u;
        const size_t                  o_rstride = n_dv * HMX_FP16_TILE_N_ELMS;
        const size_t                  p_rstride = job->n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;
        const size_t                  v_cstride = job->n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;
        for (size_t r = 0; r < job->n_row_tiles; ++r) {
            const __fp16 * d_tile = job->d_tiles + r * HMX_FP16_TILE_N_ELMS;
            const __fp16 * p_row  = job->p_tiles + r * p_rstride;
            for (size_t dv = 0; dv < n_dv; ++dv) {
                const __fp16 * o_in = job->o_prev + r * o_rstride + dv * HMX_FP16_TILE_N_ELMS;
                __fp16 * o_out      = job->o_curr + r * o_rstride + dv * HMX_FP16_TILE_N_ELMS;
                memset(acc, 0, sizeof(acc));
                sim_tile_madd(acc, d_tile, o_in);
                const __fp16 * v_col = job->v_tiles + dv * v_cstride;
                for (size_t c = 0; c < job->n_col_tiles; ++c) {
                    sim_tile_madd(acc, p_row + c * HMX_FP16_TILE_N_ELMS, v_col + c * HMX_FP16_TILE_N_ELMS);
                }
                sim_pack_tile(acc, 1.0f, o_out);
            }
        }
    } else if (d.fn == hmx_fa_o_norm_worker) {
        const hmx_fa_o_norm_job_t * job       = (const hmx_fa_o_norm_job_t *) d.data;
        const size_t                n_dv      = job->DV / 32u;
        const size_t                o_rstride = n_dv * HMX_FP16_TILE_N_ELMS;
        for (size_t r = 0; r < job->n_row_tiles; ++r) {
            const __fp16 * d_tile = job->d_tiles + r * HMX_FP16_TILE_N_ELMS;
            for (size_t dv = 0; dv < n_dv; ++dv) {
                const __fp16 * o_in = job->o_prev + r * o_rstride + dv * HMX_FP16_TILE_N_ELMS;
                __fp16 * o_out      = job->o_curr + r * o_rstride + dv * HMX_FP16_TILE_N_ELMS;
                memset(acc, 0, sizeof(acc));
                sim_tile_madd(acc, d_tile, o_in);
                sim_pack_tile(acc, 1.0f, o_out);
            }
        }
    }
    g_hmx_emu_pcycles += (hexagon_sim_read_pcycles() - t0);
}

typedef struct { hmx_queue_desc_t q[16]; uint32_t head, tail; } sim_hmx_q_t;
static sim_hmx_q_t g_hmx_q;
void hmx_queue_push(hmx_queue_t q, hmx_queue_desc_t d) { (void) q; g_hmx_q.q[g_hmx_q.tail++ & 15u] = d; }
void hmx_queue_pop(hmx_queue_t q) { (void) q; if (g_hmx_q.head != g_hmx_q.tail) sim_exec_hmx_job(g_hmx_q.q[g_hmx_q.head++ & 15u]); }

static uint8_t g_ddr_spad[HTP_DDR_SPAD_SIZE] __attribute__((aligned(128)));

// Static DDR test buffers (D=256, Hkv=2, G=8, M<=8, kv_alloc=4096, N_pre<=2048, B_tail<=8)
#define MAX_D       256u
#define MAX_HKV     2u
#define MAX_G       8u
#define MAX_M       8u
#define MAX_KVALLOC 4096u
#define MAX_NPRE    2048u
#define MAX_BTAIL   8u
#define MAX_NTOT    (MAX_NPRE + MAX_BTAIL)

static float    g_q_f32[MAX_G * MAX_HKV * MAX_M * MAX_D] __attribute__((aligned(128)));
static float    g_sinks_f32[MAX_G * MAX_HKV] __attribute__((aligned(128)));
static uint8_t  g_k_raw[MAX_KVALLOC * MAX_HKV * MAX_D * 2u] __attribute__((aligned(128)));
static uint8_t  g_v_raw[MAX_KVALLOC * MAX_HKV * MAX_D * 2u] __attribute__((aligned(128)));
static uint8_t  g_k_blk[MAX_HKV * MAX_BTAIL * MAX_D * 2u] __attribute__((aligned(128)));
static uint8_t  g_v_blk[MAX_HKV * MAX_BTAIL * MAX_D * 2u] __attribute__((aligned(128)));
static uint8_t  g_k_cat[MAX_HKV * MAX_NTOT * MAX_D * 2u] __attribute__((aligned(128)));
static uint8_t  g_v_cat[MAX_HKV * MAX_NTOT * MAX_D * 2u] __attribute__((aligned(128)));
static __fp16   g_mask_f16[MAX_M * MAX_NTOT] __attribute__((aligned(128)));
static int32_t  g_cells_i32[MAX_NPRE] __attribute__((aligned(128)));
static float    g_dst_ref[MAX_M * MAX_G * MAX_HKV * MAX_D] __attribute__((aligned(128)));
static float    g_dst_fus[MAX_M * MAX_G * MAX_HKV * MAX_D] __attribute__((aligned(128)));
static float    g_stats_ref[MAX_M * 2u * MAX_G * MAX_HKV] __attribute__((aligned(128)));
static float    g_stats_fus[MAX_M * 2u * MAX_G * MAX_HKV] __attribute__((aligned(128)));

static uint32_t g_rng = 0x13579bdfu;
static uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}
static float rand_f(float amp) {
    return (((int32_t) (xorshift32() & 0xFFFFu) - 32768) / 32768.0f) * amp;
}

static void fill_q8_row(uint8_t * dst, uint32_t elems, float amp) {
    const uint32_t nblk = elems / 32u;
    block_q8_0 * blks   = (block_q8_0 *) dst;
    for (uint32_t b = 0; b < nblk; ++b) {
        blks[b].d = (__fp16) (0.008f * amp * (0.5f + (float) (xorshift32() & 0xFFu) / 255.0f));
        for (uint32_t i = 0; i < 32u; ++i) {
            blks[b].qs[i] = (int8_t) ((int32_t) (xorshift32() % 201u) - 100);
        }
    }
}

static void fill_f16_row(uint8_t * dst, uint32_t elems, float amp) {
    __fp16 * p = (__fp16 *) dst;
    for (uint32_t i = 0; i < elems; ++i) {
        p[i] = (__fp16) rand_f(amp);
    }
}

static void fill_q4_row(uint8_t * dst, uint32_t elems, float amp) {
    const uint32_t nblk = elems / 32u;
    for (uint32_t b = 0; b < nblk; ++b) {
        uint8_t * blk = dst + (size_t) b * 18u;
        __fp16 d = (__fp16) (0.04f * amp * (0.5f + (float) (xorshift32() & 0xFFu) / 255.0f));
        memcpy(blk, &d, sizeof(d));
        for (uint32_t i = 0; i < 16u; ++i) {
            blk[2u + i] = (uint8_t) (xorshift32() & 0xFFu);
        }
    }
}

static void fill_tq4_row(uint8_t * dst, uint32_t elems, float amp) {
    const uint32_t nblk = elems / 128u;
    for (uint32_t b = 0; b < nblk; ++b) {
        uint8_t * blk = dst + (size_t) b * 66u;
        for (uint32_t i = 0; i < 64u; ++i) {
            blk[i] = (uint8_t) (xorshift32() & 0xFFu);
        }
        __fp16 d = (__fp16) (0.15f * amp * (0.5f + (float) (xorshift32() & 0xFFu) / 255.0f));
        memcpy(blk + 64u, &d, sizeof(d));
    }
}

static void fill_tq3_row(uint8_t * dst, uint32_t elems, float amp) {
    const uint32_t nblk = elems / 128u;
    for (uint32_t b = 0; b < nblk; ++b) {
        uint8_t * blk = dst + (size_t) b * 50u;
        for (uint32_t i = 0; i < 48u; ++i) {
            blk[i] = (uint8_t) (xorshift32() & 0xFFu);
        }
        __fp16 d = (__fp16) (0.15f * amp * (0.5f + (float) (xorshift32() & 0xFFu) / 255.0f));
        memcpy(blk + 48u, &d, sizeof(d));
    }
}

static size_t kv_type_nb0(uint32_t type) {
    switch (type) {
        case HTP_TYPE_Q8_0:  return sizeof(block_q8_0);
        case HTP_TYPE_Q4_0:  return 18u;
        case HTP_TYPE_TQ4_0: return 66u;
        case HTP_TYPE_TQ3_0: return 50u;
        default:             return sizeof(__fp16);
    }
}

static size_t kv_head_bytes(uint32_t type, uint32_t D) {
    switch (type) {
        case HTP_TYPE_Q8_0:  return (size_t) (D / 32u)  * sizeof(block_q8_0);
        case HTP_TYPE_Q4_0:  return (size_t) (D / 32u)  * 18u;
        case HTP_TYPE_TQ4_0: return (size_t) (D / 128u) * 66u;
        case HTP_TYPE_TQ3_0: return (size_t) (D / 128u) * 50u;
        default:             return (size_t) D * sizeof(__fp16);
    }
}

static void fill_kv_row(uint32_t type, uint8_t * dst, uint32_t elems, float amp) {
    switch (type) {
        case HTP_TYPE_Q8_0:  fill_q8_row (dst, elems, amp); break;
        case HTP_TYPE_Q4_0:  fill_q4_row (dst, elems, amp); break;
        case HTP_TYPE_TQ4_0: fill_tq4_row(dst, elems, amp); break;
        case HTP_TYPE_TQ3_0: fill_tq3_row(dst, elems, amp); break;
        default:             fill_f16_row(dst, elems, amp); break;
    }
}

// Reference host/CPU head-split gather + concat (bit-identical to op_get_rows HEAD_SPLIT_{Q8_0,F16}+CONCAT)
static void ref_head_split_gather(
        uint8_t * dst_cat, const uint8_t * src_raw, const uint8_t * src_blk,
        const int32_t * cells, uint32_t N_pre, uint32_t B_tail, uint32_t Hkv, size_t head_bytes) {
    const uint32_t N_tot       = N_pre + B_tail;
    const size_t   raw_nb1     = (size_t) Hkv * head_bytes;
    const size_t   out_head_nb = (size_t) N_tot * head_bytes;
    for (uint32_t j = 0; j < N_pre; ++j) {
        const uint8_t * srow = src_raw + (size_t) cells[j] * raw_nb1;
        for (uint32_t h = 0; h < Hkv; ++h) {
            memcpy(dst_cat + (size_t) h * out_head_nb + (size_t) j * head_bytes,
                   srow + (size_t) h * head_bytes, head_bytes);
        }
    }
    if (src_blk && B_tail > 0u) {
        const size_t blk_head_nb = (size_t) B_tail * head_bytes;
        for (uint32_t h = 0; h < Hkv; ++h) {
            memcpy(dst_cat + (size_t) h * out_head_nb + (size_t) N_pre * head_bytes,
                   src_blk + (size_t) h * blk_head_nb, blk_head_nb);
        }
    }
}

static bool g_q8_raw_inited  = false;
static bool g_f16_raw_inited = false;
static uint8_t g_k_raw_q8[MAX_KVALLOC * MAX_HKV * MAX_D * 2u]  __attribute__((aligned(128)));
static uint8_t g_v_raw_q8[MAX_KVALLOC * MAX_HKV * MAX_D * 2u]  __attribute__((aligned(128)));
static uint8_t g_k_raw_f16[MAX_KVALLOC * MAX_HKV * MAX_D * 2u] __attribute__((aligned(128)));
static uint8_t g_v_raw_f16[MAX_KVALLOC * MAX_HKV * MAX_D * 2u] __attribute__((aligned(128)));

static void populate_raw_kv(
        uint32_t kv_type, uint32_t D, uint32_t Hkv, uint32_t kv_alloc,
        uint8_t * dst_raw, size_t raw_nb1, uint8_t * q8_cache, uint8_t * f16_cache) {
    if (kv_type == HTP_TYPE_Q8_0) {
        if (!g_q8_raw_inited) {
            const size_t max_raw_nb1 = (size_t) Hkv * (MAX_D / 32u) * sizeof(block_q8_0);
            for (uint32_t r = 0; r < 3328u; ++r) {
                fill_q8_row(g_k_raw_q8 + (size_t) r * max_raw_nb1, MAX_D * Hkv, 0.5f);
                fill_q8_row(g_v_raw_q8 + (size_t) r * max_raw_nb1, MAX_D * Hkv, 0.5f);
            }
            g_q8_raw_inited = true;
        }
        if (D == MAX_D) {
            memcpy(dst_raw, q8_cache, (size_t) kv_alloc * raw_nb1);
        } else {
            const size_t src_nb1 = (size_t) Hkv * (MAX_D / 32u) * sizeof(block_q8_0);
            for (uint32_t r = 0; r < kv_alloc; ++r) {
                memcpy(dst_raw + (size_t) r * raw_nb1, q8_cache + (size_t) r * src_nb1, raw_nb1);
            }
        }
    } else if (kv_type == HTP_TYPE_F16 && kv_alloc <= 768u) {
        if (!g_f16_raw_inited) {
            const size_t max_raw_nb1 = (size_t) Hkv * MAX_D * sizeof(__fp16);
            for (uint32_t r = 0; r < 768u; ++r) {
                fill_f16_row(g_k_raw_f16 + (size_t) r * max_raw_nb1, MAX_D * Hkv, 0.5f);
                fill_f16_row(g_v_raw_f16 + (size_t) r * max_raw_nb1, MAX_D * Hkv, 0.5f);
            }
            g_f16_raw_inited = true;
        }
        if (D == MAX_D) {
            memcpy(dst_raw, f16_cache, (size_t) kv_alloc * raw_nb1);
        } else {
            const size_t src_nb1 = (size_t) Hkv * MAX_D * sizeof(__fp16);
            for (uint32_t r = 0; r < kv_alloc; ++r) {
                memcpy(dst_raw + (size_t) r * raw_nb1, f16_cache + (size_t) r * src_nb1, raw_nb1);
            }
        }
    } else {
        for (uint32_t r = 0; r < kv_alloc; ++r) {
            fill_kv_row(kv_type, dst_raw + (size_t) r * raw_nb1, D * Hkv, 0.5f);
        }
    }
}

static int run_case(
        const char * label,
        uint8_t * vtcm_base, size_t vtcm_budget, uint32_t n_hvx,
        uint32_t k_type, uint32_t v_type, uint32_t D, uint32_t M, uint32_t N_pre, uint32_t n_valid, uint32_t B_tail,
        bool use_sinks, bool emit_stats, bool all_ninf, bool bench_mode) {
    const uint32_t Hkv       = 2u;
    const uint32_t G         = 8u;
    const uint32_t kv_alloc  = (N_pre < 512u) ? 768u : 3328u;
    const uint32_t N_tot     = N_pre + B_tail;
    const size_t   hb_k      = kv_head_bytes(k_type, D);
    const size_t   hb_v      = kv_head_bytes(v_type, D);
    const size_t   raw_nb1_k = (size_t) Hkv * hb_k;
    const size_t   raw_nb1_v = (size_t) Hkv * hb_v;

    // Populate inputs deterministically (cache Q8_0/F16 raw KV pools; fill compact Q4/TQ4/TQ3 directly)
    for (uint32_t i = 0; i < G * Hkv * M * D; ++i) g_q_f32[i] = rand_f(0.5f);
    for (uint32_t h = 0; h < G * Hkv; ++h) g_sinks_f32[h] = (h & 1u) ? 1.75f : -1.25f;

    populate_raw_kv(k_type, D, Hkv, kv_alloc, g_k_raw, raw_nb1_k, g_k_raw_q8, g_k_raw_f16);
    populate_raw_kv(v_type, D, Hkv, kv_alloc, g_v_raw, raw_nb1_v, g_v_raw_q8, g_v_raw_f16);

    if (B_tail > 0u) {
        for (uint32_t h = 0; h < Hkv; ++h) {
            for (uint32_t b = 0; b < B_tail; ++b) {
                fill_kv_row(k_type, g_k_blk + ((size_t) h * B_tail + b) * hb_k, D, 0.5f);
                fill_kv_row(v_type, g_v_blk + ((size_t) h * B_tail + b) * hb_v, D, 0.5f);
            }
        }
    }

    // Realistic QSA cell list: 4-token blocks + scattered singletons + padded tail duplicates
    uint32_t cur = 4u;
    for (uint32_t j = 0; j < N_pre; ++j) {
        if (j < n_valid) {
            if ((j & 3u) == 0u) {
                cur += (j == 0u) ? 0u : ((xorshift32() & 3u) == 0u ? 1u : 5u);
                if (cur + 4u >= kv_alloc) cur = (cur % (kv_alloc - 8u));
            } else {
                cur++;
            }
            g_cells_i32[j] = (int32_t) cur;
        } else {
            g_cells_i32[j] = g_cells_i32[0]; // bucket pad duplicate
        }
    }

    // Mask: [N_tot, M] F16
    const __fp16 f16_ninf = (__fp16) (-INFINITY);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t j = 0; j < N_tot; ++j) {
            if (all_ninf) {
                g_mask_f16[(size_t) m * N_tot + j] = f16_ninf;
            } else if (j < n_valid) {
                g_mask_f16[(size_t) m * N_tot + j] = (__fp16) 0.0f;
            } else if (j < N_pre) {
                g_mask_f16[(size_t) m * N_tot + j] = f16_ninf;
            } else {
                const uint32_t b = j - N_pre;
                g_mask_f16[(size_t) m * N_tot + j] = (b <= m) ? (__fp16) 0.0f : f16_ninf;
            }
        }
    }

    // Reference unfused head-split gather into g_k_cat / g_v_cat
    ref_head_split_gather(g_k_cat, g_k_raw, B_tail ? g_k_blk : NULL, g_cells_i32, N_pre, B_tail, Hkv, hb_k);
    ref_head_split_gather(g_v_cat, g_v_raw, B_tail ? g_v_blk : NULL, g_cells_i32, N_pre, B_tail, Hkv, hb_v);

    const float scale = 1.0f / sqrtf((float) D);
    size_t Br = 0, Bc = 0;
    CHECK(hmx_fa_find_chunk_size(&Br, &Bc, G, D, D, M, N_tot, vtcm_budget, n_hvx,
                                 true, true, use_sinks, G * Hkv, 1) == 0,
          "%s: hmx_fa_find_chunk_size failed", label);

    struct htp_fa_kernel_params kp_ref;
    memset(&kp_ref, 0, sizeof(kp_ref));
    kp_ref.kernel_type          = HTP_FA_KERNEL_HMX;
    kp_ref.flags                = emit_stats ? HTP_FA_FLAG_QSA_STATS : 0u;
    kp_ref.Br                   = (uint16_t) Br;
    kp_ref.Bc                   = (uint16_t) Bc;
    kp_ref.n_kv_blocks          = (uint16_t) ((N_tot + Bc - 1u) / Bc);
    kp_ref.G                    = (uint16_t) G;
    kp_ref.n_hvx                = (uint8_t) n_hvx;
    kp_ref.scale                = scale * SIM_LOG2E;
    kp_ref.u.hmx.g_br           = (uint32_t) hex_align_up(G * Br, 32u);
    kp_ref.u.hmx.mask_broadcast = 1;
    kp_ref.u.hmx.pipeline       = (kp_ref.n_kv_blocks >= 3u && n_hvx >= 2u) ? 1 : 0;
    kp_ref.u.hmx.div_G          = init_fastdiv_values(G);
    kp_ref.src3_div2            = init_fastdiv_values(1);
    kp_ref.src3_div3            = init_fastdiv_values(1);
    kp_ref.broadcast_rk2        = init_fastdiv_values(1);
    kp_ref.broadcast_rk3        = init_fastdiv_values(1);
    kp_ref.broadcast_rv2        = init_fastdiv_values(1);
    kp_ref.broadcast_rv3        = init_fastdiv_values(1);
    kp_ref.vtcm_size            = (uint32_t) hmx_fa_compute_vtcm_usage(
        G, D, D, Br, Bc, kp_ref.n_hvx, kp_ref.u.hmx.pipeline != 0, true, true, use_sinks, G * Hkv);

    struct htp_fa_kernel_params kp_fus = kp_ref;
    kp_fus.flags |= HTP_FA_FLAG_QSA_GATHER;
    if (N_tot > kp_fus.Bc && kp_fus.u.hmx.pipeline == 0) {
        kp_fus.u.hmx.pipeline = 1;
        kp_fus.vtcm_size      = (uint32_t) hmx_fa_compute_vtcm_usage(
            G, D, D, Br, Bc, kp_fus.n_hvx, true, true, true, use_sinks, G * Hkv);
    }

    struct htp_tensor tq, tk_cat, tv_cat, tk_raw, tv_raw, tk_blk, tv_blk, tcells, tm, tsinks, td_ref, td_fus, tst_ref, tst_fus;
    memset(&tq, 0, sizeof(tq));
    memset(&tk_cat, 0, sizeof(tk_cat));
    memset(&tv_cat, 0, sizeof(tv_cat));
    memset(&tk_raw, 0, sizeof(tk_raw));
    memset(&tv_raw, 0, sizeof(tv_raw));
    memset(&tk_blk, 0, sizeof(tk_blk));
    memset(&tv_blk, 0, sizeof(tv_blk));
    memset(&tcells, 0, sizeof(tcells));
    memset(&tm, 0, sizeof(tm));
    memset(&tsinks, 0, sizeof(tsinks));
    memset(&td_ref, 0, sizeof(td_ref));
    memset(&td_fus, 0, sizeof(td_fus));
    memset(&tst_ref, 0, sizeof(tst_ref));
    memset(&tst_fus, 0, sizeof(tst_fus));

    tq.type = HTP_TYPE_F32;
    tq.ne[0] = D; tq.ne[1] = M; tq.ne[2] = G * Hkv; tq.ne[3] = 1;
    tq.nb[0] = sizeof(float); tq.nb[1] = D * sizeof(float); tq.nb[2] = M * tq.nb[1]; tq.nb[3] = (G * Hkv) * tq.nb[2];
    tq.data  = (dma_addr_t) (uintptr_t) g_q_f32;

    tk_cat.type = k_type;
    tk_cat.ne[0] = D; tk_cat.ne[1] = N_tot; tk_cat.ne[2] = Hkv; tk_cat.ne[3] = 1;
    tk_cat.nb[0] = kv_type_nb0(k_type);
    tk_cat.nb[1] = hb_k; tk_cat.nb[2] = N_tot * hb_k; tk_cat.nb[3] = Hkv * tk_cat.nb[2];
    tk_cat.data  = (dma_addr_t) (uintptr_t) g_k_cat;

    tv_cat.type = v_type;
    tv_cat.ne[0] = D; tv_cat.ne[1] = N_tot; tv_cat.ne[2] = Hkv; tv_cat.ne[3] = 1;
    tv_cat.nb[0] = kv_type_nb0(v_type);
    tv_cat.nb[1] = hb_v; tv_cat.nb[2] = N_tot * hb_v; tv_cat.nb[3] = Hkv * tv_cat.nb[2];
    tv_cat.data  = (dma_addr_t) (uintptr_t) g_v_cat;

    tk_raw.type = k_type;
    tk_raw.ne[0] = D * Hkv; tk_raw.ne[1] = kv_alloc; tk_raw.ne[2] = 1; tk_raw.ne[3] = 1;
    tk_raw.nb[0] = tk_cat.nb[0]; tk_raw.nb[1] = raw_nb1_k; tk_raw.nb[2] = kv_alloc * raw_nb1_k; tk_raw.nb[3] = tk_raw.nb[2];
    tk_raw.data  = (dma_addr_t) (uintptr_t) g_k_raw;

    tv_raw.type = v_type;
    tv_raw.ne[0] = D * Hkv; tv_raw.ne[1] = kv_alloc; tv_raw.ne[2] = 1; tv_raw.ne[3] = 1;
    tv_raw.nb[0] = tv_cat.nb[0]; tv_raw.nb[1] = raw_nb1_v; tv_raw.nb[2] = kv_alloc * raw_nb1_v; tv_raw.nb[3] = tv_raw.nb[2];
    tv_raw.data  = (dma_addr_t) (uintptr_t) g_v_raw;

    tk_blk.type = k_type;
    tk_blk.ne[0] = D; tk_blk.ne[1] = B_tail; tk_blk.ne[2] = Hkv; tk_blk.ne[3] = 1;
    tk_blk.nb[0] = tk_cat.nb[0]; tk_blk.nb[1] = hb_k; tk_blk.nb[2] = B_tail * hb_k; tk_blk.nb[3] = Hkv * tk_blk.nb[2];
    tk_blk.data  = (dma_addr_t) (uintptr_t) g_k_blk;

    tv_blk.type = v_type;
    tv_blk.ne[0] = D; tv_blk.ne[1] = B_tail; tv_blk.ne[2] = Hkv; tv_blk.ne[3] = 1;
    tv_blk.nb[0] = tv_cat.nb[0]; tv_blk.nb[1] = hb_v; tv_blk.nb[2] = B_tail * hb_v; tv_blk.nb[3] = Hkv * tv_blk.nb[2];
    tv_blk.data  = (dma_addr_t) (uintptr_t) g_v_blk;

    tcells.type = HTP_TYPE_I32;
    tcells.ne[0] = N_pre; tcells.ne[1] = 1; tcells.ne[2] = 1; tcells.ne[3] = 1;
    tcells.nb[0] = sizeof(int32_t); tcells.nb[1] = N_pre * sizeof(int32_t); tcells.nb[2] = tcells.nb[1]; tcells.nb[3] = tcells.nb[1];
    tcells.data  = (dma_addr_t) (uintptr_t) g_cells_i32;

    tm.type = HTP_TYPE_F16;
    tm.ne[0] = N_tot; tm.ne[1] = M; tm.ne[2] = 1; tm.ne[3] = 1;
    tm.nb[0] = sizeof(__fp16); tm.nb[1] = N_tot * sizeof(__fp16); tm.nb[2] = M * tm.nb[1]; tm.nb[3] = tm.nb[2];
    tm.data  = (dma_addr_t) (uintptr_t) g_mask_f16;

    tsinks.type = HTP_TYPE_F32;
    tsinks.ne[0] = G * Hkv; tsinks.ne[1] = 1; tsinks.ne[2] = 1; tsinks.ne[3] = 1;
    tsinks.nb[0] = sizeof(float); tsinks.nb[1] = G * Hkv * sizeof(float); tsinks.size = tsinks.nb[1];
    tsinks.data  = (dma_addr_t) (uintptr_t) g_sinks_f32;

    td_ref.type = HTP_TYPE_F32;
    td_ref.ne[0] = D; td_ref.ne[1] = G * Hkv; td_ref.ne[2] = M; td_ref.ne[3] = 1;
    td_ref.nb[0] = sizeof(float); td_ref.nb[1] = D * sizeof(float); td_ref.nb[2] = (G * Hkv) * td_ref.nb[1]; td_ref.nb[3] = M * td_ref.nb[2];
    td_ref.data  = (dma_addr_t) (uintptr_t) g_dst_ref;
    td_fus       = td_ref;
    td_fus.data  = (dma_addr_t) (uintptr_t) g_dst_fus;

    tst_ref.type = HTP_TYPE_F32;
    tst_ref.ne[0] = 2u * G * Hkv; tst_ref.ne[1] = M; tst_ref.ne[2] = 1; tst_ref.ne[3] = 1;
    tst_ref.nb[0] = sizeof(float); tst_ref.nb[1] = tst_ref.ne[0] * sizeof(float); tst_ref.nb[2] = M * tst_ref.nb[1]; tst_ref.nb[3] = tst_ref.nb[2];
    tst_ref.data  = (dma_addr_t) (uintptr_t) g_stats_ref;
    tst_fus       = tst_ref;
    tst_fus.data  = (dma_addr_t) (uintptr_t) g_stats_fus;

    g_fast_hmx_bench = bench_mode;
    static dma_queue dq_ref, dq_fus;
    struct htp_context ctx;
    struct htp_ops_context octx;

    // 1. Run REF (unfused FA on pre-gathered g_k_cat / g_v_cat)
    memset(&dq_ref, 0, sizeof(dq_ref));
    memset(&ctx, 0, sizeof(ctx));
    memset(&octx, 0, sizeof(octx));
    memset(g_dst_ref, 0, sizeof(g_dst_ref));
    memset(g_stats_ref, 0, sizeof(g_stats_ref));
    g_hmx_q.head = g_hmx_q.tail = 0;
    g_hmx_emu_pcycles = 0;
    g_worker_dma_bytes = 0;
    g_worker_copy_pcycles = 0;
    g_worker_dma_errors = 0;

    ctx.vtcm_base = vtcm_base; ctx.vtcm_size = vtcm_budget; ctx.n_hvx = n_hvx;
    ctx.n_hvx_div = init_fastdiv_values(n_hvx); ctx.hmx_enabled = true;
    ctx.ddr_spad_base = g_ddr_spad; ctx.ddr_spad_size = HTP_DDR_SPAD_SIZE;
    ctx.hvx_queue = (work_queue_t) (uintptr_t) 1; ctx.dma[0] = &dq_ref;

    octx.ctx = &ctx; octx.n_hvx = n_hvx; octx.n_hvx_div = ctx.n_hvx_div;
    octx.src[0] = &tq; octx.src[1] = &tk_cat; octx.src[2] = &tv_cat; octx.src[3] = &tm;
    octx.src[4] = use_sinks ? &tsinks : NULL;
    octx.dst = &td_ref; octx.dsts[0] = &td_ref; octx.dsts[1] = emit_stats ? &tst_ref : NULL;
    memcpy(octx.kernel_params, &kp_ref, sizeof(kp_ref));

    const uint64_t t0_ref  = hexagon_sim_read_pcycles();
    const int      st_ref  = op_flash_attn_ext(&octx);
    const uint64_t raw_ref = hexagon_sim_read_pcycles() - t0_ref;
    const uint64_t ref_dma_bytes = dq_ref.total_bytes + g_worker_dma_bytes;
    const uint64_t ref_copy_cyc  = dq_ref.copy_pcycles + g_worker_copy_pcycles;
    const uint64_t dt_ref  = (raw_ref > g_hmx_emu_pcycles + ref_copy_cyc)
        ? (raw_ref - g_hmx_emu_pcycles - ref_copy_cyc) : 0ull;
    CHECK(st_ref == HTP_STATUS_OK && dq_ref.h == dq_ref.t && dq_ref.overflows == 0u && g_worker_dma_errors == 0u,
          "%s: REF failed st=%d dq=(%u,%u) ovf=%u werr=%u", label, st_ref,
          (unsigned) dq_ref.h, (unsigned) dq_ref.t, (unsigned) dq_ref.overflows, (unsigned) g_worker_dma_errors);

    // 2. Run FUSED (HTP_FA_FLAG_QSA_GATHER directly on g_k_raw / g_v_raw / g_cells_i32 / g_k_blk / g_v_blk)
    memset(&dq_fus, 0, sizeof(dq_fus));
    memset(&octx, 0, sizeof(octx));
    memset(g_dst_fus, 0, sizeof(g_dst_fus));
    memset(g_stats_fus, 0, sizeof(g_stats_fus));
    g_hmx_q.head = g_hmx_q.tail = 0;
    g_hmx_emu_pcycles = 0;
    g_worker_dma_bytes = 0;
    g_worker_copy_pcycles = 0;
    g_worker_dma_errors = 0;
    ctx.dma[0] = &dq_fus;

    octx.ctx = &ctx; octx.n_hvx = n_hvx; octx.n_hvx_div = ctx.n_hvx_div;
    octx.src[0] = &tq; octx.src[1] = &tk_raw; octx.src[2] = &tv_raw; octx.src[3] = &tm;
    octx.src[4] = use_sinks ? &tsinks : NULL;
    octx.src[5] = &tcells;
    octx.src[6] = B_tail ? &tk_blk : NULL;
    octx.src[7] = B_tail ? &tv_blk : NULL;
    octx.dst = &td_fus; octx.dsts[0] = &td_fus; octx.dsts[1] = emit_stats ? &tst_fus : NULL;
    memcpy(octx.kernel_params, &kp_fus, sizeof(kp_fus));

    const uint64_t t0_fus  = hexagon_sim_read_pcycles();
    const int      st_fus  = op_flash_attn_ext(&octx);
    const uint64_t raw_fus = hexagon_sim_read_pcycles() - t0_fus;
    const uint64_t fus_dma_bytes = dq_fus.total_bytes + g_worker_dma_bytes;
    const uint64_t fus_copy_cyc  = dq_fus.copy_pcycles + g_worker_copy_pcycles;
    const uint64_t dt_fus  = (raw_fus > g_hmx_emu_pcycles + fus_copy_cyc)
        ? (raw_fus - g_hmx_emu_pcycles - fus_copy_cyc) : 0ull;
    CHECK(st_fus == HTP_STATUS_OK && dq_fus.h == dq_fus.t && dq_fus.overflows == 0u && g_worker_dma_errors == 0u,
          "%s: FUS failed st=%d dq=(%u,%u) ovf=%u werr=%u", label, st_fus,
          (unsigned) dq_fus.h, (unsigned) dq_fus.t, (unsigned) dq_fus.overflows, (unsigned) g_worker_dma_errors);

    if (!bench_mode) {
        const uint32_t n_o     = M * G * Hkv * D;
        const bool     exact_chunks = (n_valid == N_pre || N_tot <= Bc);
        int   o_diffs  = 0;
        int   o_nans   = 0;
        float max_diff = 0.0f;
        for (uint32_t i = 0; i < n_o; ++i) {
            if (isnan(g_dst_fus[i]) || isinf(g_dst_fus[i])) o_nans++;
            if (all_ninf) {
                float d = fabsf(g_dst_fus[i]);
                if (d != 0.0f) { o_diffs++; if (d > max_diff) max_diff = d; }
            } else {
                uint32_t br, bf;
                memcpy(&br, &g_dst_ref[i], 4);
                memcpy(&bf, &g_dst_fus[i], 4);
                if (br != bf) {
                    o_diffs++;
                    float d = fabsf(g_dst_ref[i] - g_dst_fus[i]);
                    if (d > max_diff) max_diff = d;
                }
            }
        }
        CHECK(o_nans == 0, "%s: %d NaN/Inf values in dst_fus (ref[0]=%f fus[0]=%f)",
              label, o_nans, (double) g_dst_ref[0], (double) g_dst_fus[0]);
        if (all_ninf) {
            CHECK(o_diffs == 0, "%s: all-ninf O must be exact 0.0f (%d non-zero, max=%.3e)",
                  label, o_diffs, (double) max_diff);
        } else if (exact_chunks) {
            CHECK(o_diffs == 0, "%s: O bit-exact mismatch (%d diffs, max_diff=%.3e)", label, o_diffs, (double) max_diff);
        } else {
            CHECK(max_diff <= 2.5e-4f, "%s: compacted O max_diff=%.3e > 2.5e-4 (%d diffs)", label, (double) max_diff, o_diffs);
        }

        int   st_diffs    = 0;
        int   st_nans     = 0;
        float st_max_diff = 0.0f;
        if (emit_stats) {
            const uint32_t n_st = M * 2u * G * Hkv;
            for (uint32_t i = 0; i < n_st; ++i) {
                if (isnan(g_stats_fus[i]) || isinf(g_stats_fus[i])) st_nans++;
                if (!all_ninf) {
                    uint32_t br, bf;
                    memcpy(&br, &g_stats_ref[i], 4);
                    memcpy(&bf, &g_stats_fus[i], 4);
                    if (br != bf) {
                        st_diffs++;
                        float d = fabsf(g_stats_ref[i] - g_stats_fus[i]);
                        if (d > st_max_diff) st_max_diff = d;
                    }
                }
            }
            CHECK(st_nans == 0, "%s: %d NaN/Inf in qsa_stats", label, st_nans);
            if (!all_ninf) {
                if (exact_chunks) {
                    CHECK(st_diffs == 0, "%s: qsa_stats bit-exact mismatch (%d diffs, max=%.3e)", label, st_diffs, (double) st_max_diff);
                } else {
                    CHECK(st_max_diff <= 2.5e-4f, "%s: compacted qsa_stats max=%.3e > 2.5e-4", label, (double) st_max_diff);
                }
            }
        }
        printf("  [PARITY] %-34s %s (max_diff=%.2e, diffs=%d%s) | FA-only ref_dma=%lluB vs fus_dma=%lluB\n",
               label, (o_diffs == 0 && st_diffs == 0) ? "0-ULP BIT-EXACT" : "COMPACT-PARITY ",
               (double) max_diff, o_diffs, emit_stats ? " + qsa_stats" : "",
               (unsigned long long) ref_dma_bytes,
               (unsigned long long) fus_dma_bytes);
    } else {
        // In unfused pipeline, 2x GET_ROWS_HEAD_SPLIT reads & writes 2 * N_tot * (raw_nb1_k + raw_nb1_v) bytes!
        const uint64_t unfused_get_rows_bytes = 2ull * (uint64_t) N_tot * (uint64_t) (raw_nb1_k + raw_nb1_v);
        const uint64_t unfused_total_bytes    = unfused_get_rows_bytes + ref_dma_bytes;
        printf("  [BENCH ] %-34s ref_FA_cyc=%llu fus_FA_cyc=%llu | DDR_bytes: unfused=%lluB vs fused=%lluB (%.2fx less DDR!)\n",
               label, (unsigned long long) dt_ref, (unsigned long long) dt_fus,
               (unsigned long long) unfused_total_bytes,
               (unsigned long long) fus_dma_bytes,
               (double) unfused_total_bytes / (double) (fus_dma_bytes ? fus_dma_bytes : 1ull));
    }
    return 0;
}

static void run_negative_guards(uint8_t * vtcm_base, size_t vtcm_budget, uint32_t n_hvx) {
    const uint32_t D = 256u, Hkv = 2u, G = 8u, M = 7u, N_pre = 64u, kv_alloc = 512u;
    const size_t hb = (D / 32u) * sizeof(block_q8_0);
    const size_t raw_nb1 = Hkv * hb;
    for (uint32_t j = 0; j < N_pre; ++j) g_cells_i32[j] = (int32_t) j;
    g_cells_i32[3] = (int32_t) kv_alloc; // OOB!
    memset(g_mask_f16, 0, M * N_pre * sizeof(__fp16));

    struct htp_fa_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type = HTP_FA_KERNEL_HMX;
    kp.flags       = HTP_FA_FLAG_QSA_GATHER;
    kp.Br = 8; kp.Bc = 256; kp.n_kv_blocks = 1; kp.G = G; kp.n_hvx = (uint8_t) n_hvx;
    kp.scale = (1.0f / 16.0f) * SIM_LOG2E;
    kp.u.hmx.g_br = 64; kp.u.hmx.mask_broadcast = 1; kp.u.hmx.pipeline = 0;
    kp.u.hmx.div_G = init_fastdiv_values(G);
    kp.src3_div2 = init_fastdiv_values(1); kp.src3_div3 = init_fastdiv_values(1);

    struct htp_tensor tq = {0}, tk = {0}, tv = {0}, tm = {0}, tc = {0}, td = {0};
    tq.type = HTP_TYPE_F32; tq.ne[0]=D; tq.ne[1]=M; tq.ne[2]=G*Hkv; tq.ne[3]=1;
    tq.nb[0]=4; tq.nb[1]=D*4; tq.nb[2]=M*D*4; tq.nb[3]=G*Hkv*M*D*4; tq.data=(dma_addr_t)(uintptr_t)g_q_f32;
    tk.type = HTP_TYPE_Q8_0; tk.ne[0]=D*Hkv; tk.ne[1]=kv_alloc; tk.ne[2]=1; tk.ne[3]=1;
    tk.nb[0]=sizeof(block_q8_0); tk.nb[1]=raw_nb1; tk.data=(dma_addr_t)(uintptr_t)g_k_raw;
    tv = tk; tv.data=(dma_addr_t)(uintptr_t)g_v_raw;
    tm.type = HTP_TYPE_F16; tm.ne[0]=N_pre; tm.ne[1]=M; tm.ne[2]=1; tm.ne[3]=1;
    tm.nb[0]=2; tm.nb[1]=N_pre*2; tm.data=(dma_addr_t)(uintptr_t)g_mask_f16;
    tc.type = HTP_TYPE_I32; tc.ne[0]=N_pre; tc.ne[1]=1; tc.ne[2]=1; tc.ne[3]=1;
    tc.nb[0]=4; tc.nb[1]=N_pre*4; tc.data=(dma_addr_t)(uintptr_t)g_cells_i32;
    td.type = HTP_TYPE_F32; td.ne[0]=D; td.ne[1]=G*Hkv; td.ne[2]=M; td.ne[3]=1;
    td.nb[0]=4; td.nb[1]=D*4; td.nb[2]=G*Hkv*D*4; td.data=(dma_addr_t)(uintptr_t)g_dst_fus;

    static dma_queue dq;
    memset(&dq, 0, sizeof(dq));
    struct htp_context ctx = {0};
    ctx.vtcm_base = vtcm_base; ctx.vtcm_size = vtcm_budget; ctx.n_hvx = n_hvx;
    ctx.n_hvx_div = init_fastdiv_values(n_hvx); ctx.hmx_enabled = true;
    ctx.ddr_spad_base = g_ddr_spad; ctx.ddr_spad_size = HTP_DDR_SPAD_SIZE;
    ctx.hvx_queue = (work_queue_t) (uintptr_t) 1; ctx.dma[0] = &dq;

    struct htp_ops_context octx = {0};
    octx.ctx = &ctx; octx.n_hvx = n_hvx; octx.n_hvx_div = ctx.n_hvx_div;
    octx.src[0]=&tq; octx.src[1]=&tk; octx.src[2]=&tv; octx.src[3]=&tm; octx.src[5]=&tc;
    octx.dst=&td; octx.dsts[0]=&td;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    const int rc_oob = op_flash_attn_ext(&octx);
    CHECK(rc_oob == HTP_STATUS_INVAL_PARAMS && dq.h == dq.t,
          "OOB cell must return INVAL_PARAMS cleanly (got %d, dq=%u/%u)",
          rc_oob, (unsigned) dq.h, (unsigned) dq.t);

    // HVX kernel must reject HTP_FA_FLAG_QSA_GATHER
    kp.kernel_type = HTP_FA_KERNEL_HVX;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    const int rc_hvx = op_flash_attn_ext(&octx);
    CHECK(rc_hvx == HTP_STATUS_NO_SUPPORT,
          "HVX path must reject QSA_GATHER with NO_SUPPORT (got %d)", rc_hvx);

    printf("  [GUARDS] OOB cell (rc=%d) + HVX rejection (rc=%d): OK\n", rc_oob, rc_hvx);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    // Map real HW VTCM: 4 MiB on v79, 8 MiB (2 x PAGE_4M) on v81/v85 (capped at 7.5 MiB budget).
    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
#if __HVX_ARCH__ >= 85
    add_translation_extended(2, (void *) (uintptr_t) (vtcm_va + (4u << 20)), vtcm_pa + (4u << 20), PAGE_4M, 7, 6, 0, 0, 3);
    const char *   arch_name   = "v85";
    const size_t   vtcm_budget = (7u << 20) + (512u << 10);
    const uint32_t n_hvx       = 8u;
#elif __HVX_ARCH__ >= 81
    add_translation_extended(2, (void *) (uintptr_t) (vtcm_va + (4u << 20)), vtcm_pa + (4u << 20), PAGE_4M, 7, 6, 0, 0, 3);
    const char *   arch_name   = "v81";
    const size_t   vtcm_budget = (7u << 20) + (512u << 10);
    const uint32_t n_hvx       = 6u;
#else
    const char *   arch_name   = "v79";
    const size_t   vtcm_budget = 4u << 20;
    const uint32_t n_hvx       = 4u;
#endif
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;

    uint8_t * vtcm_base = (uint8_t *) (uintptr_t) vtcm_va;

    // 0-ULP parity suite (exact emulated HMX; use 2 MiB budget on N=300 cases to force multi-chunk on all archs!)
    const size_t mc_vtcm = 2u << 20;
    run_case("Q8_0 D256 M7 N=57(41)+7 STATS",      vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_Q8_0,  HTP_TYPE_Q8_0,  256, 7, 57,  41,  7, true,  true,  false, false);
    run_case("Q8_0 D128 M3 N=300(300)+7 MC",       vtcm_base, mc_vtcm,     n_hvx, HTP_TYPE_Q8_0,  HTP_TYPE_Q8_0,  128, 3, 300, 300, 7, true,  true,  false, false);
    run_case("Q8_0 D128 M3 N=300(220)+7 MC-cmp",   vtcm_base, mc_vtcm,     n_hvx, HTP_TYPE_Q8_0,  HTP_TYPE_Q8_0,  128, 3, 300, 220, 7, true,  false, false, false);
    run_case("Q8_0 D256 M3 N=128(128) no-tail",    vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_Q8_0,  HTP_TYPE_Q8_0,  256, 3, 128, 128, 0, true,  false, false, false);
    run_case("F16  D128 M3 N=300(300)+7 MC",       vtcm_base, mc_vtcm,     n_hvx, HTP_TYPE_F16,   HTP_TYPE_F16,   128, 3, 300, 300, 7, true,  true,  false, false);
    run_case("F16  D128 M3 N=300(220)+7 MC-cmp",   vtcm_base, mc_vtcm,     n_hvx, HTP_TYPE_F16,   HTP_TYPE_F16,   128, 3, 300, 220, 7, true,  true,  false, false);
    run_case("Q4_0 D256 M7 N=57(41)+7 STATS",      vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_Q4_0,  HTP_TYPE_Q4_0,  256, 7, 57,  41,  7, true,  true,  false, false);
    run_case("TQ4_0 D256 M7 N=57(41)+7 STATS",     vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_TQ4_0, HTP_TYPE_TQ4_0, 256, 7, 57,  41,  7, true,  true,  false, false);
    run_case("TQ3_0 D256 M7 N=57(41)+7 STATS",     vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_TQ3_0, HTP_TYPE_TQ3_0, 256, 7, 57,  41,  7, true,  true,  false, false);
    run_case("Q8/Q4 D256 M7 N=57(41)+7 STATS",     vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_Q8_0,  HTP_TYPE_Q4_0,  256, 7, 57,  41,  7, true,  true,  false, false);
    run_case("TQ4/TQ3 D128 M3 N=300(300)+7 MC",    vtcm_base, mc_vtcm,     n_hvx, HTP_TYPE_TQ4_0, HTP_TYPE_TQ3_0, 128, 3, 300, 300, 7, true,  true,  false, false);
    run_case("Q8/F16 D256 M7 N=57(41)+7 STATS",    vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_Q8_0,  HTP_TYPE_F16,   256, 7, 57,  41,  7, true,  true,  false, false);
    run_case("Q8_0 D256 M7 N=64 all-ninf edge",    vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_Q8_0,  HTP_TYPE_Q8_0,  256, 7, 64,  0,   0, true,  true,  true,  false);
    run_negative_guards(vtcm_base, vtcm_budget, n_hvx);

    // Cycle & DDR-byte benchmark on exact DFlashSpine 16K shape (D=256, M=7, N=2048+7) + 4K shape (N=249+7)
    run_case("BENCH Q8_0 N=2048(val=2048)+7",      vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_Q8_0,  HTP_TYPE_Q8_0,  256, 7, 2048, 2048, 7, true,  true,  false, true);
    run_case("BENCH Q8_0 N=2048(val=1200)+7",      vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_Q8_0,  HTP_TYPE_Q8_0,  256, 7, 2048, 1200, 7, true,  true,  false, true);
    run_case("BENCH Q4_0 N=2048(val=2048)+7",      vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_Q4_0,  HTP_TYPE_Q4_0,  256, 7, 2048, 2048, 7, true,  true,  false, true);
    run_case("BENCH TQ4_0 N=2048(val=2048)+7",     vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_TQ4_0, HTP_TYPE_TQ4_0, 256, 7, 2048, 2048, 7, true,  true,  false, true);
    run_case("BENCH TQ3_0 N=2048(val=2048)+7",     vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_TQ3_0, HTP_TYPE_TQ3_0, 256, 7, 2048, 2048, 7, true,  true,  false, true);
    run_case("BENCH TQ4/TQ3 N=2048(val=2048)+7",   vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_TQ4_0, HTP_TYPE_TQ3_0, 256, 7, 2048, 2048, 7, true,  true,  false, true);
    run_case("BENCH Q8_0 N=249(val=120)+7",        vtcm_base, vtcm_budget, n_hvx, HTP_TYPE_Q8_0,  HTP_TYPE_Q8_0,  256, 7, 249,  120,  7, true,  false, false, true);

    SIM_RELEASE_HVX;
    if (g_failures == 0) {
        printf("test-fa-qsa-gather-sim (arch=%s): PASS\n", arch_name);
        return 0;
    }
    printf("test-fa-qsa-gather-sim (arch=%s): FAIL (%d failures)\n", arch_name, g_failures);
    return 1;
}
