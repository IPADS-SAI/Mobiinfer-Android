#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_perf.h>
#include <HAP_compute_res.h>

#include <math.h>
#include <string.h>
#include <stdatomic.h>

#include "dma-queue.h"
#include "hvx-utils.h"
#include "hvx-dump.h"
#include "hvx-arith.h"
#include "hvx-reduce.h"
#include "hvx-copy.h"
#include "hvx-sigmoid.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "matmul-ops.h"
#include "slab-registry.h"
#include "htp-vtcm.h"
#include "q3k-compact.h"

typedef struct {
    float        *dst;
    dma_addr_t    bias_addr;
    size_t        bias_bytes;
    dma_addr_t    act_dma_addr;
    dma_addr_t    weight;
    dma_queue *   weight_dma;
    int           m;
    int           k;
    int           n;
    int           act_stride;
    uint32_t      act_elem_size;  // 4=F32 src1, 2=F16 src1
    int           weight_stride;
    int           weight_type;
    int           dst_stride;
    int           dst_cols;
    uint32_t      bias_stride;
    int           tile_size;
    int           aligned_tile_size;
    int           ne02;
    int           ne03;
    int           ne12;
    int           ne13;
    size_t        src0_nb2;
    size_t        src0_nb3;
    size_t        act_nb2;
    size_t        act_nb3;
    size_t        bias_nb2;
    size_t        bias_nb3;
    size_t        dst_nb2;
    size_t        dst_nb3;
    int           r2;
    int           r3;
    struct fastdiv_values div_r2;
    struct fastdiv_values div_r3;
} hmx_mm_batched_params_t;

static bool htp_matmul_has_extended_weight(const struct htp_ops_context * octx, uint32_t n_weights) {
    for (uint32_t i = 0; i < n_weights; ++i) {
        if (htp_tensor_is_extended(octx->src[i])) {
            return true;
        }
    }
    return false;
}

typedef void (*htp_vec_dot_32x1_t)(const uint32_t n, float * restrict s,
    const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz);
typedef void (*htp_vec_dot_32x2_t)(const uint32_t n, float * restrict s0, float * restrict s1,
    const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows,
    const float * restrict sz0, const float * restrict sz1);
typedef void (*htp_vec_dot_32x4_t)(const uint32_t n,
    float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
    const void * restrict vx,
    const void * restrict vy0, const void * restrict vy1, const void * restrict vy2, const void * restrict vy3,
    uint32_t valid_rows,
    const float * restrict sz0, const float * restrict sz1, const float * restrict sz2, const float * restrict sz3);

struct htp_mm_context {
    const char * type;
    struct htp_ops_context * octx;
    const struct htp_tensor * act;
    const struct htp_tensor * act_up;

    void (*vec_dot_1x1)(const uint32_t n, float * restrict s0,
         const void * restrict vx0,
         const void * restrict vy0);

    void (*vec_dot_2x1)(const uint32_t n, float * restrict s0,
         const void * restrict vx0, const void * restrict vx1,
         const void * restrict vy0);

    void (*vec_dot_4x1)(const uint32_t n, float * restrict s0,
         const void * restrict vx0, const void * restrict vx1,
         const void * restrict vx2, const void * restrict vx3,
         const void * restrict vy0);

    void (*vec_dot_2x2)(const uint32_t n, float * restrict s0, float * restrict s1,
         const void * restrict vx0, const void * restrict vx1,
         const void * restrict vy0, const void * restrict vy1);

    htp_vec_dot_32x1_t vec_dot_32x1;

    void (*vec_dot_32x2)(const uint32_t n, float * restrict s0, float * restrict s1,
         const void * restrict vx,
         const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows,
         const float * restrict sz0, const float * restrict sz1);

    // Optional 4-row tiled dot (Q2_K, Q3_K, IQ3_XXS, Q4_0, IQ4_NL, Q4_1/Q4_K, Q5_K, Q6_K, Q8_0): reuses weight unpack across four activation rows.
    // Default is NULL, in which case the 32x2 + 32x1 path is used.
    // use_32x4_for_3 controls whether a 3-row remainder dispatches to 32x4 with a dummy 4th row
    // (faster on Q4_0/Q4_K/Q5_K) or falls through to 32x2 + 32x1 (faster on Q2_K/Q3_K/Q6_K).
    void (*vec_dot_32x4)(const uint32_t n,
         float * restrict s0, float * restrict s1, float * restrict s2, float * restrict s3,
         const void * restrict vx,
         const void * restrict vy0, const void * restrict vy1,
         const void * restrict vy2, const void * restrict vy3,
         uint32_t valid_rows,
         const float * restrict sz0, const float * restrict sz1,
         const float * restrict sz2, const float * restrict sz3);
    bool use_32x4_for_3;

    // Precomputed values
    uint32_t src0_nrows_per_hvx;
    uint32_t src0_row_start;
    uint32_t src0_row_end;
    uint32_t src0_row_size_padded;
    uint32_t act_nrows;
    uint32_t cur_m_start;
    uint32_t cur_m_rows;

    struct fastdiv_values mm_div_ne12_ne1;
    struct fastdiv_values mm_div_ne1;
    struct fastdiv_values mm_div_r2;
    struct fastdiv_values mm_div_r3;
    struct fastdiv_values mm_div_ne11;

    // Precomputed block-parallel quantization values
    uint32_t          quant_ib_first[HTP_MAX_NHVX];
    uint32_t          quant_ib_last[HTP_MAX_NHVX];
    uint32_t          quant_r[HTP_MAX_NHVX];
    uint32_t          quant_c[HTP_MAX_NHVX];
    uint32_t          n_quant_tasks;
    uint32_t          n_quant_rows_per_hvx;

    // Fields for scattered mapping & HMX support in MUL_MAT_ID
    const uint32_t * matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows;
    uint32_t mapping_stride;

    // Indirect slab/chunk addressing:
    // - slab_chunks_n > 0: O(K) inline chunk table for SLAB_N / SLAB_NX (avoids 8 KiB DDR table fill/memset).
    // - otherwise when slab_table[wi] != NULL: per-slot address table (SLAB / CHUNKS / REGISTRY).
    const struct htp_tensor * ids;
    const struct htp_tensor * nx_src_w[HTP_OP_MAX_OUTPUTS];
    const struct htp_slab_addr_entry * slab_table[2];
    uint64_t slab_chunk_base[2][8];
    uint32_t slab_chunk_end[8];
    uint32_t slab_chunks_n;
    uint32_t n_as;

    // Dynamic VTCM pointers allocated sequentially
    uint8_t * vtcm_src0;
    uint8_t * vtcm_act;
    uint8_t * vtcm_bias;
    uint8_t * vtcm_dst;
    uint8_t * vtcm_act_raw;
    uint8_t * vtcm_act_raw_up;
    uint32_t  swiglu_slots_per_hvx;
    bool      defer_zero_skipped;

    // Cached strides
    uint32_t vtcm_src0_stride;
    uint32_t vtcm_act_stride;
    uint32_t vtcm_act_raw_stride;

    // Cached thread offsets/sizes
    uint32_t vtcm_src0_size_per_hvx;
    uint32_t vtcm_act_size_per_hvx;
    uint32_t vtcm_dst_size_per_hvx;
};

static int htp_mm_init_context(
    struct htp_ops_context * octx,
    const struct htp_mm_kernel_params * kparams
) {
    if (!htp_ops_context_set_n_hvx(octx, (uint32_t) kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (kparams->n_hmx) {
        if (kparams->n_act_hvx <= 0 || kparams->n_act_hvx > (int32_t) octx->n_hvx) {
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    return HTP_STATUS_OK;
}

// ---- DSP-local indirect slab address tables (M1/M2/chunks/registry) ----

static int htp_mm_slab_table_fill(
    struct htp_context * ctx,
    uint32_t ti,
    const struct htp_tensor * src0,
    const struct htp_tensor * src3,
    uint32_t n_slots,
    uint32_t n_local0
) {
    if (ti >= 2) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (n_slots == 0 || n_slots > HTP_SLAB_TABLE_MAX || n_local0 > n_slots) {
        FARF(ERROR, "slab-table: invalid params table=%u n_slots=%u n_local0=%u max=%u\n",
             (unsigned) ti, (unsigned) n_slots, (unsigned) n_local0, (unsigned) HTP_SLAB_TABLE_MAX);
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (!src0 || !src3) {
        FARF(ERROR, "slab-table: missing src0/src3 (table %u)\n", (unsigned) ti);
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (n_local0 > src0->ne[2]) {
        FARF(ERROR, "slab-table: table %u n_local0=%u > src0 ne2=%u\n",
             (unsigned) ti, (unsigned) n_local0, (unsigned) src0->ne[2]);
        return HTP_STATUS_INVAL_PARAMS;
    }
    if ((n_slots - n_local0) > src3->ne[2]) {
        FARF(ERROR, "slab-table: table %u n_slots-n_local0=%u > src3 ne2=%u\n",
             (unsigned) ti, (unsigned) (n_slots - n_local0), (unsigned) src3->ne[2]);
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (src3->ne[0] != src0->ne[0] || src3->ne[1] != src0->ne[1] ||
        src3->ne[3] != src0->ne[3] || src3->type != src0->type || src3->nb[2] != src0->nb[2]) {
        FARF(ERROR, "slab-table: table %u slab shape mismatch : src0 %u:%u:%u:%u type %u nb2 %u | src3 %u:%u:%u:%u type %u nb2 %u\n",
             (unsigned) ti,
             src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], src0->type, src0->nb[2],
             src3->ne[0], src3->ne[1], src3->ne[2], src3->ne[3], src3->type, src3->nb[2]);
        return HTP_STATUS_INVAL_PARAMS;
    }

    memset(ctx->slab_table[ti], 0, sizeof(ctx->slab_table[ti]));
    for (uint32_t i = 0; i < n_local0; ++i) {
        htp_slab_entry_set(&ctx->slab_table[ti][i], src0->data, i, true);
    }
    for (uint32_t i = n_local0; i < n_slots; ++i) {
        htp_slab_entry_set(&ctx->slab_table[ti][i], src3->data, i - n_local0, true);
    }
    return HTP_STATUS_OK;
}

static void htp_mm_slab_table_log_publish(struct htp_context * ctx, const char * kind) {
    if (ctx->slab_table_n_log < 4 || (ctx->slab_table_n_log % 256) == 0) {
        FARF(ALWAYS, "slab-table: publish %s n_weights=%u n_slots=%u n_local0=%u/%u "
                     "base0=0x%llx base1=0x%llx base0_1=0x%llx base1_1=0x%llx valid=%u\n",
             kind, (unsigned) ctx->slab_last_n_weights,
             (unsigned) ctx->slab_last_n_slots,
             (unsigned) ctx->slab_last_n_local0, (unsigned) ctx->slab_last_n_local0_1,
             (unsigned long long) ctx->slab_last_base0, (unsigned long long) ctx->slab_last_base1,
             (unsigned long long) ctx->slab_last_base0_1, (unsigned long long) ctx->slab_last_base1_1,
             (unsigned) ctx->slab_table_n);
    }
    ctx->slab_table_n_log++;
}

static int htp_mm_slab_table_publish(
    struct htp_ops_context * octx,
    const struct htp_mm_kernel_params * kparams,
    const struct htp_tensor * src0,
    const struct htp_tensor * src3,
    struct htp_mm_context * mmctx
) {
    struct htp_context * ctx = octx->ctx;
    const uint32_t n_slots  = kparams->slab_n_slots;
    const uint32_t n_local0 = kparams->slab_n_local0;

    const int st = htp_mm_slab_table_fill(ctx, 0, src0, src3, n_slots, n_local0);
    if (st != HTP_STATUS_OK) {
        return st;
    }

    ctx->slab_table_n         = n_slots;
    ctx->slab_last_base0      = src0->data;
    ctx->slab_last_base1      = src3->data;
    ctx->slab_last_base0_1    = 0;
    ctx->slab_last_base1_1    = 0;
    ctx->slab_last_n_slots    = n_slots;
    ctx->slab_last_n_local0   = n_local0;
    ctx->slab_last_n_local0_1 = 0;
    ctx->slab_last_n_weights  = 1;
    ctx->slab_pub_count++;
    htp_mm_slab_table_log_publish(ctx, "mul_mat_id_slab");

    mmctx->slab_table[0] = ctx->slab_table[0];
    mmctx->slab_table[1] = NULL;
    mmctx->n_as          = n_slots;
    return HTP_STATUS_OK;
}

static int htp_mm_slab_chunks_fill(
    struct htp_mm_context * mmctx,
    uint32_t ti,
    const struct htp_tensor * src0,
    const struct htp_tensor * const * extra,
    uint32_t n_weights,
    uint32_t n_slots,
    uint32_t inactive
);

static inline bool htp_mm_slab_chunk_slot_valid(
    const struct htp_mm_context * mmctx,
    uint32_t wi,
    uint32_t slot
) {
    if (wi >= 2 || slot >= mmctx->n_as) {
        return false;
    }
    for (uint32_t c = 0; c < mmctx->slab_chunks_n; ++c) {
        if (slot < mmctx->slab_chunk_end[c]) {
            return mmctx->slab_chunk_base[wi][c] != 0;
        }
    }
    return false;
}

static int htp_mm_slab_table_publish_nx(
    struct htp_ops_context * octx,
    const struct htp_mm_kernel_params * kparams,
    const struct htp_tensor * src0_a,
    const struct htp_tensor * src3_a,
    const struct htp_tensor * src0_b,
    const struct htp_tensor * src3_b,
    struct htp_mm_context * mmctx
) {
    struct htp_context * ctx = octx->ctx;
    const uint32_t n_slots    = kparams->slab_n_slots;
    const uint32_t n_local0   = kparams->slab_n_local0;
    const uint32_t n_local0_1 = kparams->slab_n_local0_1;

    if (kparams->n_weights != 2) {
        FARF(ERROR, "slab-table: slab-nx expects n_weights=2, got %u\n", (unsigned) kparams->n_weights);
        return HTP_STATUS_INVAL_PARAMS;
    }

    int st = HTP_STATUS_OK;
    if (kparams->slab_n_weights >= 2) {
        // Multi-peer slab-N NX fusion (K = 2..4, 2*K + 2 <= HTP_OP_MAX_INPUTS):
        // src[0]=w0_a, src[1]=w0_b, src[2]=act, src[3]=ids,
        // src[4..4+K-2]=extra_a[0..K-2], src[4+K-1..4+2*K-3]=extra_b[0..K-2].
        const uint32_t K = kparams->slab_n_weights;
        if (2u * K + 2u > HTP_OP_MAX_INPUTS) {
            FARF(ERROR, "slab-table: slab-nx-N K=%u exceeds HTP_OP_MAX_INPUTS=%u\n",
                 (unsigned) K, (unsigned) HTP_OP_MAX_INPUTS);
            return HTP_STATUS_INVAL_PARAMS;
        }
        const struct htp_tensor * extra_a[4] = {0};
        const struct htp_tensor * extra_b[4] = {0};
        for (uint32_t i = 0; i + 1 < K; ++i) {
            extra_a[i] = octx->src[4u + i];
            extra_b[i] = octx->src[4u + (K - 1u) + i];
        }
        st = htp_mm_slab_chunks_fill(mmctx, 0, src0_a, extra_a, K, n_slots, n_local0);
        if (st == HTP_STATUS_OK) {
            st = htp_mm_slab_chunks_fill(mmctx, 1, src0_b, extra_b, K, n_slots, n_local0_1);
        }
        if (st == HTP_STATUS_OK) {
            mmctx->n_as = n_slots;
        }
        if (st == HTP_STATUS_OK && (n_local0 || n_local0_1)) {
            const struct htp_tensor * ids = octx->src[3];
            for (uint32_t r = 0; r < ids->ne[1]; ++r) {
                for (uint32_t i = 0; i < ids->ne[0]; ++i) {
                    const int32_t slot = *(const int32_t *) ((const uint8_t *) ids->data +
                            r * (size_t) ids->nb[1] + i * (size_t) ids->nb[0]);
                    if (slot >= 0 && (!htp_mm_slab_chunk_slot_valid(mmctx, 0, (uint32_t) slot) ||
                            !htp_mm_slab_chunk_slot_valid(mmctx, 1, (uint32_t) slot))) {
                        st = HTP_STATUS_INVAL_PARAMS;
                        break;
                    }
                }
                if (st != HTP_STATUS_OK) break;
            }
        }
        if (st != HTP_STATUS_OK) {
            mmctx->slab_chunks_n = 0;
            ctx->slab_table_n = 0;
            return st;
        }
        ctx->slab_table_n         = n_slots;
        ctx->slab_last_base0      = src0_a->data;
        ctx->slab_last_base1      = extra_a[0] ? extra_a[0]->data : 0;
        ctx->slab_last_base0_1    = src0_b->data;
        ctx->slab_last_base1_1    = extra_b[0] ? extra_b[0]->data : 0;
        ctx->slab_last_n_slots    = n_slots;
        ctx->slab_last_n_local0   = src0_a->ne[2];
        ctx->slab_last_n_local0_1 = src0_b->ne[2];
        ctx->slab_last_n_weights  = K;
        ctx->slab_pub_count++;
        htp_mm_slab_table_log_publish(ctx, "mul_mat_id_slab_nx_n");
        mmctx->slab_table[0] = NULL;
        mmctx->slab_table[1] = NULL;
        return HTP_STATUS_OK;
    }

    st = htp_mm_slab_table_fill(ctx, 0, src0_a, src3_a, n_slots, n_local0);
    if (st == HTP_STATUS_OK) {
        st = htp_mm_slab_table_fill(ctx, 1, src0_b, src3_b, n_slots, n_local0_1);
    }
    if (st != HTP_STATUS_OK) {
        memset(ctx->slab_table, 0, sizeof(ctx->slab_table));
        ctx->slab_table_n = 0;
        return st;
    }

    ctx->slab_table_n         = n_slots;
    ctx->slab_last_base0      = src0_a->data;
    ctx->slab_last_base1      = src3_a ? src3_a->data : 0;
    ctx->slab_last_base0_1    = src0_b->data;
    ctx->slab_last_base1_1    = src3_b ? src3_b->data : 0;
    ctx->slab_last_n_slots    = n_slots;
    ctx->slab_last_n_local0   = n_local0;
    ctx->slab_last_n_local0_1 = n_local0_1;
    ctx->slab_last_n_weights  = 2;
    ctx->slab_pub_count++;
    htp_mm_slab_table_log_publish(ctx, "mul_mat_id_slab_nx");

    mmctx->slab_table[0] = ctx->slab_table[0];
    mmctx->slab_table[1] = ctx->slab_table[1];
    mmctx->n_as          = n_slots;
    return HTP_STATUS_OK;
}

static int htp_mm_slab_chunks_fill(
    struct htp_mm_context * mmctx,
    uint32_t ti,
    const struct htp_tensor * src0,
    const struct htp_tensor * const * extra,
    uint32_t n_weights,
    uint32_t n_slots,
    uint32_t inactive
) {
    if (ti >= 2 || !src0 || !extra || n_weights == 0 || n_weights > 8 || n_weights + 2 > HTP_OP_MAX_INPUTS ||
        n_slots == 0 || n_slots > HTP_SLAB_TABLE_MAX) {
        FARF(ERROR, "slab-table-N: invalid params ti=%u n_weights=%u n_slots=%u max=%u\n",
             (unsigned) ti, (unsigned) n_weights, (unsigned) n_slots, (unsigned) HTP_SLAB_TABLE_MAX);
        return HTP_STATUS_INVAL_PARAMS;
    }
    if ((inactive & 1u) || (inactive >> n_weights)) return HTP_STATUS_INVAL_PARAMS;
    const struct htp_tensor * w[8];
    w[0] = src0;
    for (uint32_t i = 1; i < n_weights; ++i) {
        w[i] = extra[i - 1];
    }
    uint32_t total = 0;
    for (uint32_t i = 0; i < n_weights; ++i) {
        if (!w[i]) {
            FARF(ERROR, "slab-table-N: missing weight %u\n", (unsigned) i);
            return HTP_STATUS_INVAL_PARAMS;
        }
        if (w[i]->type != w[0]->type || w[i]->ne[0] != w[0]->ne[0] || w[i]->ne[1] != w[0]->ne[1] ||
            w[i]->nb[2] != w[0]->nb[2]) {
            FARF(ERROR, "slab-table-N: weight %u shape mismatch\n", (unsigned) i);
            return HTP_STATUS_INVAL_PARAMS;
        }
        total += w[i]->ne[2];
        if (ti == 0) {
            mmctx->slab_chunk_end[i] = total;
        } else if (mmctx->slab_chunk_end[i] != total) {
            FARF(ERROR, "slab-table-N: weight %u chunk boundary mismatch\n", (unsigned) i);
            return HTP_STATUS_INVAL_PARAMS;
        }
        mmctx->slab_chunk_base[ti][i] = (inactive & (1u << i)) ? 0 : w[i]->data;
    }
    if (total != n_slots) {
        FARF(ERROR, "slab-table-N: sum ne2 %u != n_slots %u\n", (unsigned) total, (unsigned) n_slots);
        return HTP_STATUS_INVAL_PARAMS;
    }
    mmctx->slab_chunks_n = n_weights;
    return HTP_STATUS_OK;
}

static inline const struct htp_tensor * htp_mm_nx_weight_tensor(
    const struct htp_ops_context * octx,
    const struct htp_mm_context * mmctx,
    uint32_t p
) {
    if (p < HTP_OP_MAX_OUTPUTS && mmctx && mmctx->nx_src_w[p] != NULL) {
        return mmctx->nx_src_w[p];
    }
    return octx->src[p];
}

static int htp_mm_slab_table_publish_nx_colocated(
    struct htp_ops_context * octx,
    const struct htp_mm_kernel_params * kparams,
    const struct htp_tensor * src0_a,
    const struct htp_tensor * ids,
    struct htp_mm_context * mmctx
) {
    struct htp_context * ctx = octx->ctx;
    const uint32_t n_slots    = kparams->slab_n_slots;
    const uint32_t inactive_a = kparams->slab_n_local0;
    const uint32_t inactive_b = kparams->slab_n_local0_1;
    const uint32_t K          = kparams->slab_n_weights;

    if (kparams->n_weights != 2 || K < 2u || K > 8u || K + 2u > HTP_OP_MAX_INPUTS ||
        inactive_a != inactive_b) {
        FARF(ERROR, "slab-table: colocated slab-nx invalid params n_weights=%u K=%u inact=0x%x/0x%x\n",
             (unsigned) kparams->n_weights, (unsigned) K, (unsigned) inactive_a, (unsigned) inactive_b);
        return HTP_STATUS_INVAL_PARAMS;
    }

    const struct htp_tensor * extra_a[8] = {0};
    for (uint32_t i = 0; i + 1u < K; ++i) {
        extra_a[i] = octx->src[3u + i];
    }

    int st = htp_mm_slab_chunks_fill(mmctx, 0, src0_a, extra_a, K, n_slots, inactive_a);
    if (st == HTP_STATUS_OK) {
        for (uint32_t c = 0; c < K; ++c) {
            const uint64_t base_a = mmctx->slab_chunk_base[0][c];
            if (base_a == 0u) {
                mmctx->slab_chunk_base[1][c] = 0u;
                continue;
            }
            const int64_t delta = (int64_t) octx->op_params[4u + c];
            if (delta >= 0) {
                const uint64_t udelta = (uint64_t) delta;
#if __HVX_ARCH__ > 79
                const uint64_t va_max = ((uint64_t) 1ULL << 40) - 1ULL;
#else
                const uint64_t va_max = (uint64_t) UINT32_MAX;
#endif
                if (base_a > va_max || udelta > va_max - base_a) {
                    st = HTP_STATUS_INVAL_PARAMS;
                    break;
                }
                mmctx->slab_chunk_base[1][c] = base_a + udelta;
            } else {
                const uint64_t mag = (uint64_t) (-delta);
                if (base_a <= mag) {
                    st = HTP_STATUS_INVAL_PARAMS;
                    break;
                }
                mmctx->slab_chunk_base[1][c] = base_a - mag;
            }
        }
    }
    if (st == HTP_STATUS_OK) {
        mmctx->n_as = n_slots;
    }
    if (st == HTP_STATUS_OK && inactive_a != 0u) {
        for (uint32_t r = 0; r < ids->ne[1]; ++r) {
            for (uint32_t i = 0; i < ids->ne[0]; ++i) {
                const int32_t slot = *(const int32_t *) ((const uint8_t *) ids->data +
                        r * (size_t) ids->nb[1] + i * (size_t) ids->nb[0]);
                if (slot >= 0 && (!htp_mm_slab_chunk_slot_valid(mmctx, 0, (uint32_t) slot) ||
                        !htp_mm_slab_chunk_slot_valid(mmctx, 1, (uint32_t) slot))) {
                    st = HTP_STATUS_INVAL_PARAMS;
                    break;
                }
            }
            if (st != HTP_STATUS_OK) break;
        }
    }
    if (st != HTP_STATUS_OK) {
        mmctx->slab_chunks_n = 0;
        ctx->slab_table_n = 0;
        return st;
    }

    ctx->slab_table_n         = n_slots;
    ctx->slab_last_base0      = mmctx->slab_chunk_base[0][0];
    ctx->slab_last_base1      = (K > 1u) ? mmctx->slab_chunk_base[0][1] : 0u;
    ctx->slab_last_base0_1    = mmctx->slab_chunk_base[1][0];
    ctx->slab_last_base1_1    = (K > 1u) ? mmctx->slab_chunk_base[1][1] : 0u;
    ctx->slab_last_n_slots    = n_slots;
    ctx->slab_last_n_local0   = src0_a->ne[2];
    ctx->slab_last_n_local0_1 = src0_a->ne[2];
    ctx->slab_last_n_weights  = K;
    ctx->slab_pub_count++;
    htp_mm_slab_table_log_publish(ctx, "mul_mat_id_slab_nx_coloc");
    mmctx->slab_table[0] = NULL;
    mmctx->slab_table[1] = NULL;
    return HTP_STATUS_OK;
}

static int htp_mm_slab_table_publish_n(
    struct htp_ops_context * octx,
    const struct htp_mm_kernel_params * kparams,
    const struct htp_tensor * src0,
    const struct htp_tensor * const * extra,
    struct htp_mm_context * mmctx
) {
    struct htp_context * ctx = octx->ctx;
    const uint32_t n_weights = kparams->slab_n_weights;
    const uint32_t n_slots   = kparams->slab_n_slots;

    const int st = htp_mm_slab_chunks_fill(mmctx, 0, src0, extra, n_weights, n_slots, kparams->slab_n_local0_1);
    if (st != HTP_STATUS_OK) {
        return st;
    }
    ctx->slab_table_n         = n_slots;
    ctx->slab_last_base0      = src0->data;
    ctx->slab_last_base1      = (n_weights > 1 && extra[0]) ? extra[0]->data : 0;
    ctx->slab_last_base0_1    = 0;
    ctx->slab_last_base1_1    = 0;
    ctx->slab_last_n_slots    = n_slots;
    ctx->slab_last_n_local0   = src0->ne[2];
    ctx->slab_last_n_local0_1 = 0;
    ctx->slab_last_n_weights  = n_weights;
    ctx->slab_pub_count++;
    htp_mm_slab_table_log_publish(ctx, "mul_mat_id_slab_n");

    mmctx->slab_table[0] = NULL;
    mmctx->slab_table[1] = NULL;
    mmctx->n_as          = n_slots;
    return HTP_STATUS_OK;
}

static void htp_mm_slab_table_release(struct htp_ops_context * octx) {
    struct htp_context * ctx = octx->ctx;
    if (ctx->slab_table_n == 0) {
        return;
    }
    if (ctx->slab_table_n_log < 4) {
        FARF(ALWAYS, "slab-table: release n_weights=%u n_slots=%u valid=0\n",
             (unsigned) ctx->slab_last_n_weights, (unsigned) ctx->slab_table_n);
    }
    ctx->slab_table_n = 0;
    ctx->slab_rel_count++;
    memset(ctx->slab_table, 0, sizeof(ctx->slab_table));
}

static inline void htp_mm_slab_release_ctx(struct htp_ops_context * octx, struct htp_mm_context * mmctx) {
    if (mmctx && mmctx->slab_chunks_n > 0) {
        struct htp_context * ctx = octx->ctx;
        if (ctx->slab_table_n != 0) {
            if (ctx->slab_table_n_log < 4) {
                FARF(ALWAYS, "slab-table: release n_weights=%u n_slots=%u valid=0\n",
                     (unsigned) ctx->slab_last_n_weights, (unsigned) ctx->slab_table_n);
            }
            ctx->slab_table_n = 0;
            ctx->slab_rel_count++;
        }
        mmctx->slab_chunks_n = 0;
        return;
    }
    htp_mm_slab_table_release(octx);
}

static inline dma_addr_t htp_mm_expert_base(
    const struct htp_mm_context * mmctx,
    uint32_t wi,
    const struct htp_tensor * src_w,
    uint32_t slot,
    size_t nb02
) {
    if (wi >= 2) {
        return src_w->data + (size_t) slot * nb02;
    }
    if (mmctx->slab_chunks_n > 0) {
        uint32_t prev = 0;
        for (uint32_t c = 0; c < mmctx->slab_chunks_n; ++c) {
            const uint32_t end = mmctx->slab_chunk_end[c];
            if (slot < end) {
                const uint64_t base = mmctx->slab_chunk_base[wi][c];
                if (!base) {
                    FARF(ERROR, "slab-chunk: inactive logical slot %u weight %u (n_as %u)\n",
                         (unsigned) slot, (unsigned) wi, (unsigned) mmctx->n_as);
                    return 0;
                }
                return base + (size_t) (slot - prev) * nb02;
            }
            prev = end;
        }
        FARF(ERROR, "slab-chunk: invalid logical slot %u weight %u (n_as %u)\n",
             (unsigned) slot, (unsigned) wi, (unsigned) mmctx->n_as);
        return 0;
    }
    if (!mmctx->slab_table[wi]) {
        return src_w->data + (size_t) slot * nb02;
    }
    if (slot >= mmctx->n_as || !htp_slab_entry_valid(&mmctx->slab_table[wi][slot])) {
        FARF(ERROR, "slab-table: invalid logical slot %u weight %u (n_as %u)\n",
             (unsigned) slot, (unsigned) wi, (unsigned) mmctx->n_as);
        return 0;
    }
    return htp_slab_entry_addr(&mmctx->slab_table[wi][slot], nb02);
}

// vdelta control to expand first 32 e8m0 values into 32 uint32 elements
static const uint8_t __attribute__((aligned(128))) expand_x32_e8m0[128] = {
    0x00, 0x00, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00, 0x02, 0x00, 0x08, 0x08, 0x01, 0x02, 0x00, 0x04, 0x04, 0x00, 0x00,
    0x00, 0x11, 0x10, 0x10, 0x10, 0x02, 0x00, 0x04, 0x00, 0x01, 0x02, 0x08, 0x08, 0x08, 0x08, 0x00, 0x00, 0x01, 0x04,
    0x00, 0x00, 0x22, 0x20, 0x20, 0x20, 0x21, 0x22, 0x20, 0x24, 0x04, 0x00, 0x00, 0x00, 0x09, 0x08, 0x00, 0x00, 0x02,
    0x00, 0x04, 0x00, 0x11, 0x12, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x01, 0x04, 0x00, 0x00, 0x02, 0x00, 0x08, 0x08,
    0x01, 0x02, 0x00, 0x04, 0x44, 0x40, 0x40, 0x40, 0x41, 0x40, 0x40, 0x40, 0x42, 0x40, 0x44, 0x40, 0x41, 0x42, 0x48,
    0x48, 0x08, 0x08, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00, 0x12, 0x10, 0x10, 0x10, 0x01, 0x02, 0x00, 0x04, 0x04, 0x00,
    0x00, 0x00, 0x09, 0x08, 0x00, 0x00, 0x22, 0x20, 0x24, 0x20, 0x21, 0x22, 0x20, 0x20,
};

// IQ4_NL dequantization LUT: maps 4-bit index (0-15) to int8 kvalue
// kvalues: -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq4nl_lut[] = {
    0x81, 0, 0x98, 0, 0xAD, 0, 0xBF, 0, 0xCF, 0, 0xDD, 0, 0xEA, 0, 0xF6, 0, 0x01, 0, 0x0D, 0, 0x19, 0, 0x26, 0,
    0x35, 0, 0x45, 0, 0x59, 0, 0x71, 0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0,
};

static const uint8_t __attribute__((aligned(VLEN))) kvalues_mxfp4_lut[] = {
    0,    0, 1,    0, 2,    0, 3, 0, 4, 0, 6, 0, 8, 0, 12, 0, 0, 0, 0xff, 0, 0xfe, 0, 0xfd, 0, 0xfc, 0,
    0xfa, 0, 0xf8, 0, 0xf4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,    0, 0,    0, 0,    0,
};

#define htp_matmul_tensors_preamble                                 \
    const struct htp_tensor * restrict src0 = octx->src[0];         \
    const struct htp_tensor * restrict src1 = octx->src[1];         \
    const struct htp_tensor * restrict src2 = octx->src[2];         \
    const struct htp_tensor * restrict  dst = octx->dst;            \
    const struct htp_tensor * restrict  act = src1;                 \
                                                                    \
    const uint32_t ne00 = src0->ne[0];                              \
    const uint32_t ne01 = src0->ne[1];                              \
    const uint32_t ne02 = src0->ne[2];                              \
    const uint32_t ne03 = src0->ne[3];                              \
                                                                    \
    const uint32_t ne10 = src1->ne[0];                              \
    const uint32_t ne11 = src1->ne[1];                              \
    const uint32_t ne12 = src1->ne[2];                              \
    const uint32_t ne13 = src1->ne[3];                              \
                                                                    \
    const uint32_t ne20 = src2 ? src2->ne[0] : 0;                   \
    const uint32_t ne21 = src2 ? src2->ne[1] : 0;                   \
    const uint32_t ne22 = src2 ? src2->ne[2] : 0;                   \
    const uint32_t ne23 = src2 ? src2->ne[3] : 0;                   \
                                                                    \
    const uint32_t ne0 = dst->ne[0];                                \
    const uint32_t ne1 = dst->ne[1];                                \
    const uint32_t ne2 = dst->ne[2];                                \
    const uint32_t ne3 = dst->ne[3];                                \
                                                                    \
    const uint32_t nb00 = src0->nb[0];                              \
    const uint32_t nb01 = src0->nb[1];                              \
    const uint32_t nb02 = src0->nb[2];                              \
    const uint32_t nb03 = src0->nb[3];                              \
                                                                    \
    const uint32_t nb10 = src1->nb[0];                              \
    const uint32_t nb11 = src1->nb[1];                              \
    const uint32_t nb12 = src1->nb[2];                              \
    const uint32_t nb13 = src1->nb[3];                              \
                                                                    \
    const uint32_t nb0 = dst->nb[0];                                \
    const uint32_t nb1 = dst->nb[1];                                \
    const uint32_t nb2 = dst->nb[2];                                \
    const uint32_t nb3 = dst->nb[3];

#define htp_matmul_preamble                                         \
    struct htp_mm_context * mmctx  = data;                          \
    struct htp_ops_context * octx  = mmctx->octx;                   \
    dma_queue * dma_q              = th->dma_q;                     \
    uint32_t src0_nrows_per_hvx    = mmctx->src0_nrows_per_hvx;     \
    htp_matmul_tensors_preamble;




// hvx kernels first: the HMX Q6_K dequantizer reuses unpack_q6_k_group from there
#include "hvx-mm-kernels-tiled.h"
#include "hvx-mm-kernels-float.h"
#include "hmx-mm-kernels-tiled.h"

static void hvx_mm_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_nrows = mmctx->src0_row_end - mmctx->src0_row_start;
    const uint32_t act_nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const size_t dst_row_size  = nb1;
    const size_t act_row_size = nb11;
    const size_t act_stride = mmctx->vtcm_act_stride;
    const size_t src2_stride = src2 ? ((src2->ne[1] == 1) ? 0 : src2->nb[1]) : 0;

    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    const dma_addr_t src0_row = src0->data;

    const uint32_t tile_size = htp_tensor_get_tile_size(src0->type);
    const uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(src0->type);

    const uint32_t tile_k = htp_tensor_get_tile_k(src0->type);
    uint32_t n_k_tiles_w = (ne00 + tile_k - 1) / tile_k;
    uint32_t tile_row_stride = n_k_tiles_w * tile_size;
    const bool q2k_1d = (src0->type == HTP_TYPE_Q2_K) && ((ne00 % 256u) == 0u);
    const uint32_t dma_aligned_w = q2k_1d ? tile_row_stride : aligned_tile_size;
    const uint32_t dma_tile_w    = q2k_1d ? tile_row_stride : tile_size;
    const uint32_t dma_nrows_w   = q2k_1d ? 1u              : n_k_tiles_w;
    uint32_t tile_row_transfer_size_aligned = q2k_1d ? tile_row_stride : (n_k_tiles_w * aligned_tile_size);

    uint32_t ct_start = src0_start_row / 32;
    uint32_t ct_end   = (src0_end_row + 31) / 32;

    uint32_t push_ct = ct_start;
    if (src0_start_row < src0_end_row) {
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned,
                           src0_row + push_ct * tile_row_stride), dma_aligned_w, dma_tile_w, dma_tile_w, dma_nrows_w);
        }
    }

    if (src0_start_row >= src0_end_row) {
        return;
    }

    for (uint32_t ct = ct_start; ct < ct_end; ct++) {
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;

        int valid_rows = (int)ne0 - (int)(ct * 32);
        valid_rows = MIN(32, MAX(0, valid_rows));

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
        uint32_t ir1 = 0;
        if (mmctx->vec_dot_32x4) {
            for (; ir1 + 3 < act_nrows; ir1 += 4) {
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1+0) * act_stride);
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1+1) * act_stride);
                const uint8_t * restrict act_col2 = (const uint8_t *) (act_data + (ir1+2) * act_stride);
                const uint8_t * restrict act_col3 = (const uint8_t *) (act_data + (ir1+3) * act_stride);
                float * restrict dst_row0 = (float *) (dst->data + ((cur_m_start + ir1+0) * dst_row_size));
                float * restrict dst_row1 = (float *) (dst->data + ((cur_m_start + ir1+1) * dst_row_size));
                float * restrict dst_row2 = (float *) (dst->data + ((cur_m_start + ir1+2) * dst_row_size));
                float * restrict dst_row3 = (float *) (dst->data + ((cur_m_start + ir1+3) * dst_row_size));

                const float * src2_ptr0 = NULL;
                const float * src2_ptr1 = NULL;
                const float * src2_ptr2 = NULL;
                const float * src2_ptr3 = NULL;
                if (src2) {
                    const float * restrict src2_row0 = (const float *) ((const uint8_t *) src2->data + ((cur_m_start + ir1+0) * src2_stride));
                    const float * restrict src2_row1 = (const float *) ((const uint8_t *) src2->data + ((cur_m_start + ir1+1) * src2_stride));
                    const float * restrict src2_row2 = (const float *) ((const uint8_t *) src2->data + ((cur_m_start + ir1+2) * src2_stride));
                    const float * restrict src2_row3 = (const float *) ((const uint8_t *) src2->data + ((cur_m_start + ir1+3) * src2_stride));
                    src2_ptr0 = &src2_row0[ct * 32];
                    src2_ptr1 = &src2_row1[ct * 32];
                    src2_ptr2 = &src2_row2[ct * 32];
                    src2_ptr3 = &src2_row3[ct * 32];
                }
                mmctx->vec_dot_32x4(ne10, &dst_row0[ct * 32], &dst_row1[ct * 32],
                                    &dst_row2[ct * 32], &dst_row3[ct * 32], w_tile,
                                    act_col0, act_col1, act_col2, act_col3, valid_rows,
                                    src2_ptr0, src2_ptr1, src2_ptr2, src2_ptr3);
            }
            if (mmctx->use_32x4_for_3 && ir1 + 2 < act_nrows) {
                float dummy_dst[32] __attribute__((aligned(128)));
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1+0) * act_stride);
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1+1) * act_stride);
                const uint8_t * restrict act_col2 = (const uint8_t *) (act_data + (ir1+2) * act_stride);
                float * restrict dst_row0 = (float *) (dst->data + ((cur_m_start + ir1+0) * dst_row_size));
                float * restrict dst_row1 = (float *) (dst->data + ((cur_m_start + ir1+1) * dst_row_size));
                float * restrict dst_row2 = (float *) (dst->data + ((cur_m_start + ir1+2) * dst_row_size));
                const float * src2_ptr0 = NULL;
                const float * src2_ptr1 = NULL;
                const float * src2_ptr2 = NULL;
                if (src2) {
                    const float * restrict src2_row0 = (const float *) ((const uint8_t *) src2->data + ((cur_m_start + ir1+0) * src2_stride));
                    const float * restrict src2_row1 = (const float *) ((const uint8_t *) src2->data + ((cur_m_start + ir1+1) * src2_stride));
                    const float * restrict src2_row2 = (const float *) ((const uint8_t *) src2->data + ((cur_m_start + ir1+2) * src2_stride));
                    src2_ptr0 = &src2_row0[ct * 32];
                    src2_ptr1 = &src2_row1[ct * 32];
                    src2_ptr2 = &src2_row2[ct * 32];
                }
                mmctx->vec_dot_32x4(ne10, &dst_row0[ct * 32], &dst_row1[ct * 32],
                                    &dst_row2[ct * 32], dummy_dst, w_tile,
                                    act_col0, act_col1, act_col2, act_col2, valid_rows,
                                    src2_ptr0, src2_ptr1, src2_ptr2, NULL);
                ir1 += 3;
            }
        }
        for (; ir1 + 1 < act_nrows; ir1 += 2) {
            const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1+0) * act_stride);
            const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1+1) * act_stride);
            float * restrict dst_row0 = (float *) (dst->data + ((cur_m_start + ir1+0) * dst_row_size));
            float * restrict dst_row1 = (float *) (dst->data + ((cur_m_start + ir1+1) * dst_row_size));

            float * dst_ptr0 = &dst_row0[ct * 32];
            float * dst_ptr1 = &dst_row1[ct * 32];

            const float * src2_ptr0 = NULL;
            const float * src2_ptr1 = NULL;
            if (src2) {
                const float * restrict src2_row0 = (const float *) ((const uint8_t *) src2->data + ((cur_m_start + ir1+0) * src2_stride));
                const float * restrict src2_row1 = (const float *) ((const uint8_t *) src2->data + ((cur_m_start + ir1+1) * src2_stride));
                src2_ptr0 = &src2_row0[ct * 32];
                src2_ptr1 = &src2_row1[ct * 32];
            }
            mmctx->vec_dot_32x2(ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, src2_ptr0, src2_ptr1);
        }

        for (; ir1 < act_nrows; ++ir1) {
            const uint8_t * restrict act_col = (const uint8_t *) (act_data + ir1 * act_stride);
            float * restrict dst_row          = (float *) (dst->data + ((cur_m_start + ir1) * dst_row_size));
            float * dst_ptr = &dst_row[ct * 32];

            const float * src2_ptr = NULL;
            if (src2) {
                const float * restrict src2_row = (const float *) ((const uint8_t *) src2->data + ((cur_m_start + ir1) * src2_stride));
                src2_ptr = &src2_row[ct * 32];
            }
            mmctx->vec_dot_32x1(ne10, dst_ptr, w_tile, act_col, valid_rows, src2_ptr);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

        if (push_ct < ct_end) {
            dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + push_ct * tile_row_stride),
                           dma_aligned_w, dma_tile_w, dma_tile_w, dma_nrows_w);
            push_ct++;
        }
    }
}

static void hvx_mv_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_nrows = mmctx->src0_row_end - mmctx->src0_row_start;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const size_t dst_row_size  = nb1;
    const size_t act_row_size = nb11;
    const size_t act_stride = mmctx->vtcm_act_stride;

    uint8_t * vtcm_dst_ptr  = mmctx->vtcm_dst + mmctx->vtcm_dst_size_per_hvx * ith;
    uint8_t * vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * act_data = mmctx->vtcm_act;

    float * tmp = (float *) vtcm_dst_ptr;

    const dma_addr_t src0_row = src0->data;

    const uint8_t * restrict act_col = (const uint8_t *) act_data;
    float * restrict dst_col          = (float *) dst->data;

    const uint32_t tile_size = htp_tensor_get_tile_size(src0->type);
    const uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(src0->type);

    const uint32_t tile_k = htp_tensor_get_tile_k(src0->type);
    uint32_t n_k_tiles_w = (ne00 + tile_k - 1) / tile_k;
    uint32_t tile_row_stride = n_k_tiles_w * tile_size;
    const bool q2k_1d = (src0->type == HTP_TYPE_Q2_K) && ((ne00 % 256u) == 0u);
    const uint32_t dma_aligned_w = q2k_1d ? tile_row_stride : aligned_tile_size;
    const uint32_t dma_tile_w    = q2k_1d ? tile_row_stride : tile_size;
    const uint32_t dma_nrows_w   = q2k_1d ? 1u              : n_k_tiles_w;
    uint32_t tile_row_transfer_size_aligned = q2k_1d ? tile_row_stride : (n_k_tiles_w * aligned_tile_size);

    uint32_t ct_start = src0_start_row / 32;
    uint32_t ct_end   = (src0_end_row + 31) / 32;

    uint32_t push_ct = ct_start;
    if (src0_start_row < src0_end_row) {
        if (src2) {
            float * vtcm_bias_ptr = (float *) mmctx->vtcm_bias + src0_start_row;
            const dma_addr_t src2_addr = src2->data + src0_start_row * sizeof(float);
            int slice_size = (int)MIN(src0_end_row, ne0) - (int)src0_start_row;
            if (slice_size > 0) {
                dma_queue_push(dma_q, dma_make_data(vtcm_bias_ptr, src2_addr),
                               slice_size * sizeof(float), slice_size * sizeof(float), slice_size * sizeof(float), 1);
                dma_queue_pop_nowait(dma_q);
            }
        }
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned,
                           src0_row + push_ct * tile_row_stride), dma_aligned_w, dma_tile_w, dma_tile_w, dma_nrows_w);
        }
    }

    if (src0_start_row >= src0_end_row) {
        return;
    }

    for (uint32_t ct = ct_start; ct < ct_end; ct++) {
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;

        float * dst_ptr = &tmp[ct * 32 - src0_start_row];
        int valid_rows = (int)ne0 - (int)(ct * 32);
        valid_rows = MIN(32, MAX(0, valid_rows));

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
        mmctx->vec_dot_32x1(ne10, dst_ptr, w_tile, act_col, valid_rows, NULL);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

        if (push_ct < ct_end) {
            dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + push_ct * tile_row_stride),
                           dma_aligned_w, dma_tile_w, dma_tile_w, dma_nrows_w);
            push_ct++;
        }
    }

    int copy_cnt = (int)MIN(src0_end_row, ne0) - (int)src0_start_row;
    if (copy_cnt > 0) {
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct_end);
        if (src2) {
            hvx_add_f32_uuu((uint8_t *) &dst_col[src0_start_row],
                            (const uint8_t *) tmp,
                            (const uint8_t *) ((const float *) mmctx->vtcm_bias + src0_start_row),
                            copy_cnt);
        } else {
            hvx_copy_f32_ua((uint8_t *) &dst_col[src0_start_row], (uint8_t *) tmp, copy_cnt);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct_end);
    }
}

static void hvx_mm_nx_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;

    const struct htp_tensor * restrict act = octx->src[n_weights]; /* x */
    const uint32_t ne10 = act->ne[0];
    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];
    const size_t act_stride = mmctx->vtcm_act_stride;

    uint8_t * restrict vtcm_weight_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data        = mmctx->vtcm_act;
    dma_queue * dma_q                  = th->dma_q;

    struct htp_thread_trace * tr = th->trace;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    // Unified cross-weight (widx, ct) sharding + continuous cross-weight DMA streaming:
    // eliminates per-weight cold DMA drains and 6/8-HVX tail imbalance (e.g. hc_down 256 + hc_inject 4:
    // 9 tiles -> 2/2/2/1/1/1 across 6 HVX threads instead of 3/2/2/2/0/0 with 2 cold drains).
    struct {
        const struct htp_tensor * dst;
        dma_addr_t src_w_row;
        size_t     dst_row_size;
        uint32_t   tile_row_stride;
        uint32_t   dma_aligned_w;
        uint32_t   dma_tile_w;
        uint32_t   dma_nrows_w;
        uint32_t   ct_start;
        uint32_t   ct_end;
    } winfo[HTP_OP_MAX_OUTPUTS];
    uint32_t prefix_ct[HTP_OP_MAX_OUTPUTS + 1];
    uint32_t n_valid_w = 0;
    size_t max_vtcm_slab = 0u;
    prefix_ct[0] = 0u;

    for (uint32_t widx = 0; widx < n_weights && widx < HTP_OP_MAX_OUTPUTS; widx++) {
        const struct htp_tensor * restrict src_w = octx->src[widx];
        const struct htp_tensor * restrict dst   = octx->dsts[widx];
        if (!src_w || !dst) continue;

        const uint32_t ne00 = src_w->ne[0];
        const uint32_t ne01 = src_w->ne[1];
        uint32_t src0_start_row = 0;
        uint32_t src0_end_row   = ne01;
        if (octx->ctx->mdev.count > 1) {
            const bool can_split = htp_tensor_can_row_partition(dst, sizeof(float));
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, can_split ? 32 : 0,
                                                         octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            src0_start_row = range.start;
            src0_end_row   = range.start + range.count;
        }
        if (src0_start_row >= src0_end_row) continue;

        const uint32_t ct_start = src0_start_row / 32u;
        const uint32_t ct_end   = (src0_end_row + 31u) / 32u;
        if (ct_start >= ct_end) continue;

        const uint32_t tile_size         = htp_tensor_get_tile_size(src_w->type);
        const uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(src_w->type);
        const uint32_t tile_k            = htp_tensor_get_tile_k(src_w->type);
        const uint32_t n_k_tiles_w       = (ne00 + tile_k - 1u) / tile_k;
        const uint32_t tile_row_stride   = n_k_tiles_w * tile_size;
        const bool q2k_1d                = (src_w->type == HTP_TYPE_Q2_K) && ((ne00 % 256u) == 0u);
        const size_t vtcm_slab_w         = q2k_1d ? (size_t) tile_row_stride : (size_t) n_k_tiles_w * aligned_tile_size;
        if (vtcm_slab_w > max_vtcm_slab) {
            max_vtcm_slab = vtcm_slab_w;
        }

        winfo[n_valid_w].dst             = dst;
        winfo[n_valid_w].src_w_row       = src_w->data;
        winfo[n_valid_w].dst_row_size    = dst->nb[1];
        winfo[n_valid_w].tile_row_stride = tile_row_stride;
        winfo[n_valid_w].dma_aligned_w   = q2k_1d ? tile_row_stride : aligned_tile_size;
        winfo[n_valid_w].dma_tile_w      = q2k_1d ? tile_row_stride : tile_size;
        winfo[n_valid_w].dma_nrows_w     = q2k_1d ? 1u              : n_k_tiles_w;
        winfo[n_valid_w].ct_start        = ct_start;
        winfo[n_valid_w].ct_end          = ct_end;
        n_valid_w++;
        prefix_ct[n_valid_w] = prefix_ct[n_valid_w - 1u] + (ct_end - ct_start);
    }

    const uint32_t total_ct = prefix_ct[n_valid_w];
    if (n_valid_w == 0u || total_ct == 0u) {
        return;
    }

    const uint32_t base_ct = total_ct / nth;
    const uint32_t rem_ct  = total_ct - base_ct * nth;
    const uint32_t g_start = ith * base_ct + (ith < rem_ct ? ith : rem_ct);
    const uint32_t g_end   = g_start + base_ct + (ith < rem_ct ? 1u : 0u);
    if (g_start >= g_end) {
        return;
    }

    const size_t slot_bytes = (mmctx->vtcm_src0_size_per_hvx / n_prefetch) & ~(size_t) 127u;
    assert(slot_bytes >= max_vtcm_slab);
    (void) max_vtcm_slab;

    uint32_t push_g = g_start;
    for (uint32_t d = 0; d < n_prefetch && push_g < g_end; d++, push_g++) {
        uint32_t pw = 0u;
        if (n_valid_w == 2u) {
            pw = (push_g >= prefix_ct[1]) ? 1u : 0u;
        } else {
            while (pw + 1u < n_valid_w && push_g >= prefix_ct[pw + 1u]) { ++pw; }
        }
        const uint32_t p_ct = winfo[pw].ct_start + (push_g - prefix_ct[pw]);
        dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr + d * slot_bytes,
                       winfo[pw].src_w_row + (size_t) p_ct * winfo[pw].tile_row_stride),
                       winfo[pw].dma_aligned_w, winfo[pw].dma_tile_w, winfo[pw].dma_tile_w, winfo[pw].dma_nrows_w);
    }

    for (uint32_t g = g_start; g < g_end; g++) {
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
        uint32_t cw = 0u;
        if (n_valid_w == 2u) {
            cw = (g >= prefix_ct[1]) ? 1u : 0u;
        } else {
            while (cw + 1u < n_valid_w && g >= prefix_ct[cw + 1u]) { ++cw; }
        }
        const uint32_t ct = winfo[cw].ct_start + (g - prefix_ct[cw]);
        const struct htp_tensor * restrict dst = winfo[cw].dst;
        const size_t dst_row_size = winfo[cw].dst_row_size;

        int valid_rows = (int) dst->ne[0] - (int) (ct * 32);
        valid_rows = MIN(32, MAX(0, valid_rows));

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
        uint32_t ir1 = 0;
        if (mmctx->vec_dot_32x4) {
            for (; ir1 + 3 < act_nrows; ir1 += 4) {
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1+0) * act_stride);
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1+1) * act_stride);
                const uint8_t * restrict act_col2 = (const uint8_t *) (act_data + (ir1+2) * act_stride);
                const uint8_t * restrict act_col3 = (const uint8_t *) (act_data + (ir1+3) * act_stride);

                float * restrict dst_row0 = (float *) (dst->data + ((ir1+0) * dst_row_size));
                float * restrict dst_row1 = (float *) (dst->data + ((ir1+1) * dst_row_size));
                float * restrict dst_row2 = (float *) (dst->data + ((ir1+2) * dst_row_size));
                float * restrict dst_row3 = (float *) (dst->data + ((ir1+3) * dst_row_size));

                mmctx->vec_dot_32x4(ne10, &dst_row0[ct * 32], &dst_row1[ct * 32],
                                    &dst_row2[ct * 32], &dst_row3[ct * 32], w_tile,
                                    act_col0, act_col1, act_col2, act_col3, valid_rows,
                                    NULL, NULL, NULL, NULL);
            }
            if (mmctx->use_32x4_for_3 && ir1 + 2 < act_nrows) {
                float dummy_dst[32] __attribute__((aligned(128)));
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1+0) * act_stride);
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1+1) * act_stride);
                const uint8_t * restrict act_col2 = (const uint8_t *) (act_data + (ir1+2) * act_stride);
                float * restrict dst_row0 = (float *) (dst->data + ((ir1+0) * dst_row_size));
                float * restrict dst_row1 = (float *) (dst->data + ((ir1+1) * dst_row_size));
                float * restrict dst_row2 = (float *) (dst->data + ((ir1+2) * dst_row_size));
                mmctx->vec_dot_32x4(ne10, &dst_row0[ct * 32], &dst_row1[ct * 32],
                                    &dst_row2[ct * 32], dummy_dst, w_tile,
                                    act_col0, act_col1, act_col2, act_col2, valid_rows,
                                    NULL, NULL, NULL, NULL);
                ir1 += 3;
            }
        }
        for (; ir1 + 1 < act_nrows; ir1 += 2) {
            const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1+0) * act_stride);
            const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1+1) * act_stride);

            float * restrict dst_row0 = (float *) (dst->data + ((ir1+0) * dst_row_size));
            float * restrict dst_row1 = (float *) (dst->data + ((ir1+1) * dst_row_size));
            float * dst_ptr0 = &dst_row0[ct * 32];
            float * dst_ptr1 = &dst_row1[ct * 32];

            mmctx->vec_dot_32x2(ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, NULL, NULL);
        }

        for (; ir1 < act_nrows; ++ir1) {
            const uint8_t * restrict act_col = (const uint8_t *) (act_data + ir1 * act_stride);
            float * restrict dst_row = (float *) (dst->data + (ir1 * dst_row_size));
            float * dst_ptr = &dst_row[ct * 32];
            mmctx->vec_dot_32x1(ne10, dst_ptr, w_tile, act_col, valid_rows, NULL);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

        if (push_g < g_end) {
            uint32_t pw = 0u;
            if (n_valid_w == 2u) {
                pw = (push_g >= prefix_ct[1]) ? 1u : 0u;
            } else {
                while (pw + 1u < n_valid_w && push_g >= prefix_ct[pw + 1u]) { ++pw; }
            }
            const uint32_t p_ct = winfo[pw].ct_start + (push_g - prefix_ct[pw]);
            dma_queue_push(dma_q, dma_make_data(w_tile, winfo[pw].src_w_row + (size_t) p_ct * winfo[pw].tile_row_stride),
                           winfo[pw].dma_aligned_w, winfo[pw].dma_tile_w, winfo[pw].dma_tile_w, winfo[pw].dma_nrows_w);
            push_g++;
        }
    }
}

static void hvx_mm_transfer_act_dma(
    struct htp_ops_context * octx,
    const struct htp_mm_kernel_params * kparams,
    const struct htp_tensor * act,
    uint8_t * dst_base,
    size_t dst_row_size,
    uint32_t m_start,
    uint32_t m_rows
) {
    if (m_rows == 0) {
        return;
    }

    dma_queue * dma_q = octx->ctx->dma[0];
    const uint32_t ne0 = act->ne[0];
    const size_t elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const size_t row_bytes = ne0 * elem_size;
    const size_t act_nb1 = act->nb[1];
    const dma_addr_t act_base = act->data;

    const bool is_contiguous = (act->nb[2] == act->ne[1] * act_nb1) &&
                               (act->nb[3] == act->ne[2] * act->nb[2]);

    if (is_contiguous) {
        const dma_addr_t src_addr = act_base + m_start * act_nb1;
        dma_queue_push(dma_q, dma_make_data(dst_base, src_addr),
                       dst_row_size, act_nb1, row_bytes, m_rows);
        dma_queue_pop(dma_q);
    } else {
        const uint32_t ne12_ne1 = act->ne[2] * act->ne[1];
        const bool use_fastdiv = kparams->div_ne12_ne1.mp != 0;
        for (uint32_t ir = 0; ir < m_rows; ++ir) {
            const uint32_t ir1 = m_start + ir;
            uint32_t i11, i12, i13;
            if (use_fastdiv) {
                i13 = fastdiv(ir1, &kparams->div_ne12_ne1);
                const uint32_t rem = ir1 - i13 * ne12_ne1;
                i12 = fastdiv(rem, &kparams->div_ne1);
                i11 = rem - i12 * act->ne[1];
            } else {
                i13 = ne12_ne1 ? ir1 / ne12_ne1 : 0;
                const uint32_t rem = ir1 - i13 * ne12_ne1;
                i12 = act->ne[1] ? rem / act->ne[1] : 0;
                i11 = rem - i12 * act->ne[1];
            }
            const dma_addr_t row_src = act_base + (i11 * act->nb[1] +
                                                   i12 * act->nb[2] +
                                                   i13 * act->nb[3]);
            uint8_t * row_dst = dst_base + ir * dst_row_size;
            dma_queue_push(dma_q, dma_make_data(row_dst, row_src),
                           dst_row_size, act_nb1, row_bytes, 1);
            dma_queue_pop(dma_q);
        }
    }

    if (dst_row_size > row_bytes) {
        struct htp_thread_trace * tr = &octx->ctx->trace[0];
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) m_start);
        const uint32_t pad_elems = (dst_row_size - row_bytes) / elem_size;
        if (elem_size == sizeof(float)) {
            for (uint32_t ir = 0; ir < m_rows; ++ir) {
                hvx_splat_f32_u(dst_base + ir * dst_row_size + row_bytes, 0.0f, pad_elems);
            }
        } else {
            for (uint32_t ir = 0; ir < m_rows; ++ir) {
                hvx_splat_f16_u(dst_base + ir * dst_row_size + row_bytes, (_Float16) 0.0f, pad_elems);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) m_start);
    }
}

#define QUANTIZE_IMPL(name, log_name, kernel_fn, dst_row_size_expr)                                        \
static void name(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {               \
    (void) nth;                                                                                            \
    struct htp_mm_context * mmctx = data;                                                                  \
    struct htp_ops_context * octx = mmctx->octx;                                                           \
    const struct htp_tensor * src = mmctx->act;                                                            \
    const uint32_t ne0 = src->ne[0];                                                                       \
    const uint32_t nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : mmctx->act_nrows;                       \
    const uint32_t nrows_per_hvx = mmctx->n_quant_rows_per_hvx;                                            \
                                                                                                           \
    const uint32_t ir_first = nrows_per_hvx * ith;                                                         \
    if (ir_first >= nrows) {                                                                               \
        return;                                                                                            \
    }                                                                                                      \
                                                                                                           \
    struct htp_thread_trace * tr = th->trace;                                                              \
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, ir_first);                                        \
                                                                                                           \
    uint8_t * restrict dst = mmctx->vtcm_act;                                                              \
    const uint32_t ir_last = MIN(ir_first + nrows_per_hvx, nrows);                                         \
    const size_t raw_row_size = mmctx->vtcm_act_raw_stride;                                                \
    const size_t dst_row_size = (dst_row_size_expr);                                                       \
                                                                                                           \
    const uint8_t * restrict src_data = (const uint8_t *) mmctx->vtcm_act_raw + (raw_row_size * ir_first); \
    uint8_t * restrict dst_data = (uint8_t *) dst + (dst_row_size * ir_first);                             \
    kernel_fn(src_data, dst_data, NULL, ne0, ir_last - ir_first, raw_row_size, dst_row_size);              \
                                                                                                           \
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, ir_first);                                         \
}

QUANTIZE_IMPL(quantize_f32_q8_0_tiled,     "quantize-f32-q8_0_tiled",     quantize_f32_q8_0_tiled_kernel,     htp_mm_q8_0_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_q8_1_tiled,     "quantize-f32-q8_1_tiled",     quantize_f32_q8_1_tiled_kernel,     htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_q8_compact_tiled, "quantize-f32-q8_compact_tiled", quantize_f32_q8_compact_tiled_kernel, htp_mm_q8_compact_b128_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_q8_1_s16_tiled, "quantize-f32-q8_1_s16_tiled", quantize_f32_q8_1_s16_tiled_kernel, htp_mm_q8_1_s16_compact_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_f16_tiled,      "quantize-f32-f16_tiled",      quantize_f32_f16_tiled_kernel,      htp_mm_f16_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_f16_tiled,      "quantize-f16-f16_tiled",      quantize_f16_f16_tiled_kernel,      htp_mm_f16_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_f32,            "quantize-f32-f32",            quantize_f32_f32_kernel,            mmctx->vtcm_act_stride)
QUANTIZE_IMPL(quantize_f32_f16,            "quantize-f32-f16",            quantize_f32_f16_kernel,            mmctx->vtcm_act_stride)
QUANTIZE_IMPL(quantize_f16_f16,            "quantize-f16-f16",            quantize_f16_f16_kernel,            mmctx->vtcm_act_stride)

static void quantize_f32_q8_0_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_ops_context * octx = mmctx->octx;
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_0_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_0_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_q8_1_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_ops_context * octx = mmctx->octx;
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_1_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_q8_compact_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_ops_context * octx = mmctx->octx;
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_compact_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_compact_b128_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_q8_1_s16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_ops_context * octx = mmctx->octx;
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_1_s16_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_s16_compact_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_f16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_ops_context * octx = mmctx->octx;
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_f16_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_f16_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f16_f16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_ops_context * octx = mmctx->octx;
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f16_f16_tiled_block_kernel(
        (const __fp16 *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_f16_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

// q8_compact for Q4_0/Q4_1/Q4_K/Q5_K/Q6_K, q8_1_s16 for Q2_K, f16_tiled for F16, otherwise legacy q8_1/q8_0
static inline work_queue_func_t htp_mm_act_quant_row_func(int weight_type, int act_type) {
    if (weight_type == HTP_TYPE_F16) {
        return (act_type == HTP_TYPE_F16) ? quantize_f16_f16_tiled : quantize_f32_f16_tiled;
    }
    if (weight_type == HTP_TYPE_Q2_K) {
        return quantize_f32_q8_1_s16_tiled;
    }
    if (htp_mm_weight_uses_compact_q8(weight_type)) {
        return quantize_f32_q8_compact_tiled;
    }
    return htp_mm_weight_has_offset(weight_type) ? quantize_f32_q8_1_tiled : quantize_f32_q8_0_tiled;
}

static inline work_queue_func_t htp_mm_act_quant_block_func(int weight_type, int act_type) {
    if (weight_type == HTP_TYPE_F16) {
        return (act_type == HTP_TYPE_F16) ? quantize_f16_f16_tiled_block : quantize_f32_f16_tiled_block;
    }
    if (weight_type == HTP_TYPE_Q2_K) {
        return quantize_f32_q8_1_s16_tiled_block;
    }
    if (htp_mm_weight_uses_compact_q8(weight_type)) {
        return quantize_f32_q8_compact_tiled_block;
    }
    return htp_mm_weight_has_offset(weight_type) ? quantize_f32_q8_1_tiled_block : quantize_f32_q8_0_tiled_block;
}

static inline dma_addr_t hvx_mm_act_row_addr(
    const struct htp_tensor * t,
    const struct htp_mm_kernel_params * kparams,
    bool is_contiguous,
    uint32_t ir
) {
    if (is_contiguous) {
        return t->data + (size_t) ir * t->nb[1];
    }
    const uint32_t ne12_ne1 = t->ne[2] * t->ne[1];
    uint32_t i11, i12, i13;
    if (kparams->div_ne12_ne1.mp != 0) {
        i13 = fastdiv(ir, &kparams->div_ne12_ne1);
        const uint32_t rem = ir - i13 * ne12_ne1;
        i12 = fastdiv(rem, &kparams->div_ne1);
        i11 = rem - i12 * t->ne[1];
    } else {
        i13 = ne12_ne1 ? ir / ne12_ne1 : 0;
        const uint32_t rem = ir - i13 * ne12_ne1;
        i12 = t->ne[1] ? rem / t->ne[1] : 0;
        i11 = rem - i12 * t->ne[1];
    }
    return t->data + (size_t) i11 * t->nb[1] + (size_t) i12 * t->nb[2] + (size_t) i13 * t->nb[3];
}

// 4-way ILP pure-qf32 Newton-Raphson SwiGLU helper (0 live predicates, <1e-6 vs fp64).
static inline void hvx_swiglu_f32x4_pure(
    const HVX_Vector * restrict gp,
    const HVX_Vector * restrict up,
    HVX_Vector * o0, HVX_Vector * o1, HVX_Vector * o2, HVX_Vector * o3
) {
    const HVX_Vector max_exp  = hvx_vec_splat_f32(85.0f);
    const HVX_Vector min_exp  = hvx_vec_splat_f32(-85.0f);
    const HVX_Vector v_hl2    = hvx_vec_splat_f32(0.5f * 1.442695022f);
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_c2_qf  = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C2), v_zero);
    const HVX_Vector v_l2     = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector v_c1_qf  = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C1), v_zero);
    const HVX_Vector v_magic  = Q6_V_vsplat_R(0x7EEEEBB3);
    const HVX_Vector v_two_qf = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(2.0f), v_zero);

    const HVX_Vector c0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(gp[0], min_exp), max_exp), v_hl2);
    const HVX_Vector c1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(gp[1], min_exp), max_exp), v_hl2);
    const HVX_Vector c2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(gp[2], min_exp), max_exp), v_hl2);
    const HVX_Vector c3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(gp[3], min_exp), max_exp), v_hl2);

    const HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(c0));
    const HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(c1));
    const HVX_Vector i2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(c2));
    const HVX_Vector i3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(c3));

    const HVX_Vector f0 = Q6_Vqf32_vsub_Vqf32Vsf(c0, Q6_Vsf_equals_Vw(i0));
    const HVX_Vector f1 = Q6_Vqf32_vsub_Vqf32Vsf(c1, Q6_Vsf_equals_Vw(i1));
    const HVX_Vector f2 = Q6_Vqf32_vsub_Vqf32Vsf(c2, Q6_Vsf_equals_Vw(i2));
    const HVX_Vector f3 = Q6_Vqf32_vsub_Vqf32Vsf(c3, Q6_Vsf_equals_Vw(i3));

    const HVX_Vector ff0 = Q6_Vqf32_vmpy_Vqf32Vqf32(f0, f0);
    const HVX_Vector ff1 = Q6_Vqf32_vmpy_Vqf32Vqf32(f1, f1);
    const HVX_Vector ff2 = Q6_Vqf32_vmpy_Vqf32Vqf32(f2, f2);
    const HVX_Vector ff3 = Q6_Vqf32_vmpy_Vqf32Vqf32(f3, f3);

    const HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff0, v_c2_qf), v_l2);
    const HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff1, v_c2_qf), v_l2);
    const HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff2, v_c2_qf), v_l2);
    const HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff3, v_c2_qf), v_l2);

    const HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f0, v_c1_qf), ff0), f0);
    const HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f1, v_c1_qf), ff1), f1);
    const HVX_Vector b2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f2, v_c1_qf), ff2), f2);
    const HVX_Vector b3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f3, v_c1_qf), ff3), f3);

    const HVX_Vector p0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, a0)), i0, 24);
    const HVX_Vector p1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b1, a1)), i1, 24);
    const HVX_Vector p2 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b2, a2)), i2, 24);
    const HVX_Vector p3 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b3, a3)), i3, 24);

#if __HVX_ARCH__ >= 79
    const HVX_Vector pq0 = Q6_Vqf32_vadd_VsfVsf(p0, v_zero);
    const HVX_Vector pq1 = Q6_Vqf32_vadd_VsfVsf(p1, v_zero);
    const HVX_Vector pq2 = Q6_Vqf32_vadd_VsfVsf(p2, v_zero);
    const HVX_Vector pq3 = Q6_Vqf32_vadd_VsfVsf(p3, v_zero);

    const HVX_Vector d0 = Q6_Vqf32_vsub_Vqf32Vqf32(pq0, Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0));
    const HVX_Vector d1 = Q6_Vqf32_vsub_Vqf32Vqf32(pq1, Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1));
    const HVX_Vector d2 = Q6_Vqf32_vsub_Vqf32Vqf32(pq2, Q6_Vqf32_vsub_Vqf32Vqf32(b2, a2));
    const HVX_Vector d3 = Q6_Vqf32_vsub_Vqf32Vqf32(pq3, Q6_Vqf32_vsub_Vqf32Vqf32(b3, a3));

    HVX_Vector r0 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d0)), v_zero);
    HVX_Vector r1 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d1)), v_zero);
    HVX_Vector r2 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d2)), v_zero);
    HVX_Vector r3 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d3)), v_zero);

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(r0, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r0, d0)));
        r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(r1, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r1, d1)));
        r2 = Q6_Vqf32_vmpy_Vqf32Vqf32(r2, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r2, d2)));
        r3 = Q6_Vqf32_vmpy_Vqf32Vqf32(r3, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r3, d3)));
    }

    const HVX_Vector s0  = Q6_Vqf32_vmpy_Vqf32Vqf32(pq0, r0);
    const HVX_Vector s1  = Q6_Vqf32_vmpy_Vqf32Vqf32(pq1, r1);
    const HVX_Vector s2  = Q6_Vqf32_vmpy_Vqf32Vqf32(pq2, r2);
    const HVX_Vector s3  = Q6_Vqf32_vmpy_Vqf32Vqf32(pq3, r3);
    const HVX_Vector g0  = gp[0], g1 = gp[1], g2 = gp[2], g3 = gp[3];
    const HVX_Vector gu0 = Q6_Vqf32_vmpy_VsfVsf(g0, up[0]);
    const HVX_Vector gu1 = Q6_Vqf32_vmpy_VsfVsf(g1, up[1]);
    const HVX_Vector gu2 = Q6_Vqf32_vmpy_VsfVsf(g2, up[2]);
    const HVX_Vector gu3 = Q6_Vqf32_vmpy_VsfVsf(g3, up[3]);

    *o0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g0, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(gu0, s0)), v_zero);
    *o1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g1, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(gu1, s1)), v_zero);
    *o2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g2, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(gu2, s2)), v_zero);
    *o3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g3, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(gu3, s3)), v_zero);
#else
    const HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0))));
    const HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1))));
    const HVX_Vector d2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b2, a2))));
    const HVX_Vector d3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p3, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b3, a3))));

    HVX_Vector r0 = Q6_Vw_vsub_VwVw(v_magic, d0);
    HVX_Vector r1 = Q6_Vw_vsub_VwVw(v_magic, d1);
    HVX_Vector r2 = Q6_Vw_vsub_VwVw(v_magic, d2);
    HVX_Vector r3 = Q6_Vw_vsub_VwVw(v_magic, d3);

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const HVX_Vector t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_VsfVsf(r0, d0)));
        const HVX_Vector t1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_VsfVsf(r1, d1)));
        const HVX_Vector t2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_VsfVsf(r2, d2)));
        const HVX_Vector t3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_VsfVsf(r3, d3)));
        r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, t0));
        r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, t1));
        r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2, t2));
        r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3, t3));
    }

    const HVX_Vector s0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0, r0));
    const HVX_Vector s1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1, r1));
    const HVX_Vector s2  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p2, r2));
    const HVX_Vector s3  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p3, r3));
    const HVX_Vector g0  = gp[0], g1 = gp[1], g2 = gp[2], g3 = gp[3];
    const HVX_Vector gu0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g0, up[0]));
    const HVX_Vector gu1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g1, up[1]));
    const HVX_Vector gu2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g2, up[2]));
    const HVX_Vector gu3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g3, up[3]));

    *o0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g0, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gu0, s0)), v_zero);
    *o1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g1, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gu1, s1)), v_zero);
    *o2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g2, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gu2, s2)), v_zero);
    *o3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g3, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(gu3, s3)), v_zero);
#endif
}

static __attribute__((noinline)) void hvx_swiglu_f32_out_4vec(
    HVX_Vector * restrict vd,
    const HVX_Vector * restrict vg,
    const HVX_Vector * restrict vu,
    uint32_t nvec4
) {
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t i = 0; i < nvec4; i += 4u) {
        HVX_Vector o0, o1, o2, o3;
        hvx_swiglu_f32x4_pure(vg + i, vu + i, &o0, &o1, &o2, &o3);
        vd[i + 0] = o0;
        vd[i + 1] = o1;
        vd[i + 2] = o2;
        vd[i + 3] = o3;
    }
}

static __attribute__((noinline)) void hvx_swiglu_f32_inplace_4vec(
    HVX_Vector * restrict vg,
    const HVX_Vector * restrict vu,
    uint32_t nvec4
) {
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t i = 0; i < nvec4; i += 4u) {
        HVX_Vector o0, o1, o2, o3;
        hvx_swiglu_f32x4_pure(vg + i, vu + i, &o0, &o1, &o2, &o3);
        vg[i + 0] = o0;
        vg[i + 1] = o1;
        vg[i + 2] = o2;
        vg[i + 3] = o3;
    }
}

// Compute dst_buf[0..ne10) = swiglu(g_src[0..ne10), u_src[0..ne10)) directly from
// 128B-aligned VTCM-pinned gate/up rows (ne10 % 32 == 0) with zero DMA copies.
static inline void hvx_swiglu_f32_row_direct(
    uint8_t * restrict dst_buf,
    const uint8_t * restrict g_src,
    const uint8_t * restrict u_src,
    uint32_t ne10,
    size_t raw_row_size
) {
    HVX_Vector * restrict vd       = (HVX_Vector *) dst_buf;
    const HVX_Vector * restrict vg = (const HVX_Vector *) g_src;
    const HVX_Vector * restrict vu = (const HVX_Vector *) u_src;

    const HVX_Vector v_zero = Q6_V_vzero();
    const uint32_t epv      = 128u / sizeof(float);
    const uint32_t nvec     = ne10 / epv;
    const uint32_t total    = (uint32_t) (raw_row_size / 128u);

    const uint32_t nvec4 = nvec & ~3u;
    if (nvec4) {
        hvx_swiglu_f32_out_4vec(vd, vg, vu, nvec4);
    }
    if (__builtin_expect(nvec4 < nvec, 0)) {
        const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
        const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
        const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
        for (uint32_t i = nvec4; i < nvec; ++i) {
            vd[i] = hvx_vec_swiglu_f32(vg[i], vu[i], v_one, v_max_exp, v_min_exp);
        }
    }
    for (uint32_t j = nvec; j < total; ++j) {
        vd[j] = v_zero;
    }
}

// Compute g_buf[0..ne10) = swiglu(g_buf[0..ne10), u_buf[0..ne10)) in-place
// and zero-pad [ne10 .. raw_row_size/4) for tiled block quantization.
static inline void hvx_swiglu_f32_row_inplace(
    uint8_t * restrict g_buf,
    const uint8_t * restrict u_buf,
    uint32_t ne10,
    size_t raw_row_size
) {
    HVX_Vector * restrict vg       = (HVX_Vector *) g_buf;
    const HVX_Vector * restrict vu = (const HVX_Vector *) u_buf;

    const HVX_Vector v_zero = Q6_V_vzero();
    const uint32_t epv      = 128u / sizeof(float);
    const uint32_t nvec     = ne10 / epv;
    const uint32_t nloe     = ne10 % epv;
    const uint32_t total    = (uint32_t) (raw_row_size / 128u);

    const uint32_t nvec4 = nvec & ~3u;
    if (nvec4) {
        hvx_swiglu_f32_inplace_4vec(vg, vu, nvec4);
    }

    uint32_t z_start = nvec;
    if (__builtin_expect(nvec4 < nvec || nloe != 0u, 0)) {
        const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
        const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
        const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
        for (uint32_t i = nvec4; i < nvec; ++i) {
            vg[i] = hvx_vec_swiglu_f32(vg[i], vu[i], v_one, v_max_exp, v_min_exp);
        }
        if (nloe) {
            HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
            HVX_Vector g = Q6_V_vmux_QVV(mask, vg[nvec], v_zero);
            HVX_Vector u = Q6_V_vmux_QVV(mask, vu[nvec], v_zero);
            vg[nvec] = Q6_V_vmux_QVV(mask, hvx_vec_swiglu_f32(g, u, v_one, v_max_exp, v_min_exp), v_zero);
            z_start = nvec + 1u;
        }
    }

    for (uint32_t j = z_start; j < total; ++j) {
        vg[j] = v_zero;
    }
}

// Block-parallel SwiGLU in VTCM (act_nrows < n_hvx): transforms staged gate/up rows in-place
// before the existing block-parallel activation quantizer runs.
static void hvx_mm_swiglu_vtcm_task(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = (struct htp_mm_context *) data;
    const uint32_t act_nrows      = mmctx->act_nrows;
    const uint32_t vecs_per_row   = (uint32_t) (mmctx->vtcm_act_raw_stride / 128u);
    const uint32_t total_vecs     = act_nrows * vecs_per_row;

    const uint32_t v_first = (total_vecs * ith) / nth;
    const uint32_t v_last  = (total_vecs * (ith + 1u)) / nth;
    if (v_first >= v_last) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, v_first);

    HVX_Vector * restrict vg       = (HVX_Vector *) mmctx->vtcm_act_raw + v_first;
    const HVX_Vector * restrict vu = (const HVX_Vector *) mmctx->vtcm_act_raw_up + v_first;
    const uint32_t nvec            = v_last - v_first;
    const uint32_t nvec4           = nvec & ~3u;
    if (nvec4) {
        hvx_swiglu_f32_inplace_4vec(vg, vu, nvec4);
    }
    if (__builtin_expect(nvec4 < nvec, 0)) {
        const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
        const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
        const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
        for (uint32_t v = nvec4; v < nvec; ++v) {
            vg[v] = hvx_vec_swiglu_f32(vg[v], vu[v], v_one, v_max_exp, v_min_exp);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, v_first);
}

// Row-parallel fused DMA + SwiGLU + tiled activation quantization (act_nrows >= n_hvx):
// each HVX thread streams its own (gate, up) rows through its private DMA queue with
// double buffering, applies SwiGLU in VTCM, and writes quantized activation tiles directly.
static void hvx_mm_swiglu_quant_row_task(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = (struct htp_mm_context *) data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict gate = mmctx->act;
    const struct htp_tensor * restrict up   = mmctx->act_up;

    const uint32_t ne10          = gate->ne[0];
    const uint32_t nrows         = mmctx->act_nrows;
    const uint32_t nrows_per_hvx = mmctx->n_quant_rows_per_hvx;
    const uint32_t ir_first      = nrows_per_hvx * ith;
    if (ir_first >= nrows) {
        return;
    }
    const uint32_t ir_last   = MIN(ir_first + nrows_per_hvx, nrows);
    const uint32_t n_my_rows = ir_last - ir_first;

    const size_t row_bytes    = (size_t) ne10 * sizeof(float);
    const size_t raw_row_size = mmctx->vtcm_act_raw_stride;
    const size_t dst_row_size = mmctx->vtcm_act_stride;
    const int    wtype        = src0->type;

    const bool gate_contig = (gate->nb[2] == gate->ne[1] * gate->nb[1]) &&
                             (gate->nb[3] == gate->ne[2] * gate->nb[2]);
    const bool up_contig   = (up->nb[2]   == up->ne[1]   * up->nb[1]) &&
                             (up->nb[3]   == up->ne[2]   * up->nb[2]);

    const uint32_t slots_per_hvx = mmctx->swiglu_slots_per_hvx;
    uint8_t * const slot_base    = mmctx->vtcm_act_raw + (size_t) ith * slots_per_hvx * 2u * raw_row_size;
    dma_queue * dma_q            = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, ir_first);

    // Zero-DMA fast path when both gate and up are already VTCM-pinned & 128B-aligned:
    // read gate/up directly from top-of-VTCM into slot_base, avoiding VTCM->VTCM DMA copies.
    const bool direct_vtcm = ((gate->flags & HTP_TENSOR_VTCM_PINNED) != 0u) &&
                             ((up->flags   & HTP_TENSOR_VTCM_PINNED) != 0u) &&
                             ((ne10 & 31u) == 0u) &&
                             (((uintptr_t) gate->data | (uintptr_t) up->data) & 127u) == 0u &&
                             (gate->nb[1] & 127u) == 0u && (up->nb[1] & 127u) == 0u &&
                             (gate_contig || ((gate->nb[2] & 127u) == 0u && (gate->nb[3] & 127u) == 0u)) &&
                             (up_contig   || ((up->nb[2]   & 127u) == 0u && (up->nb[3]   & 127u) == 0u));

    if (direct_vtcm) {
        for (uint32_t s = 0; s < n_my_rows; ++s) {
            const uint32_t ir = ir_first + s;
            const uint8_t * g_src = (const uint8_t *) (uintptr_t) hvx_mm_act_row_addr(gate, kparams, gate_contig, ir);
            const uint8_t * u_src = (const uint8_t *) (uintptr_t) hvx_mm_act_row_addr(up,   kparams, up_contig,   ir);
            hvx_swiglu_f32_row_direct(slot_base, g_src, u_src, ne10, raw_row_size);

            uint8_t * restrict dst_row = mmctx->vtcm_act + (size_t) ir * dst_row_size;
            if (wtype == HTP_TYPE_F16) {
                quantize_row_f32_f16_tiled((const float *) slot_base, dst_row, ne10);
            } else if (wtype == HTP_TYPE_Q2_K) {
                quantize_row_f32_q8_1_s16_tiled((float *) slot_base, dst_row, ne10);
            } else if (htp_mm_weight_uses_compact_q8(wtype)) {
                quantize_row_f32_q8_compact_tiled((float *) slot_base, dst_row, ne10);
            } else if (htp_mm_weight_has_offset(wtype)) {
                quantize_row_f32_q8_1_tiled((float *) slot_base, dst_row, ne10);
            } else {
                quantize_row_f32_q8_0_tiled((float *) slot_base, dst_row, ne10);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, ir_first);
        return;
    }

    const uint32_t prime = MIN(slots_per_hvx, n_my_rows);
    for (uint32_t s = 0; s < prime; ++s) {
        const uint32_t ir = ir_first + s;
        uint8_t * g_buf = slot_base + (size_t) s * 2u * raw_row_size;
        uint8_t * u_buf = g_buf + raw_row_size;
        dma_queue_push(dma_q, dma_make_data(g_buf, hvx_mm_act_row_addr(gate, kparams, gate_contig, ir)),
                       row_bytes, row_bytes, row_bytes, 1);
        dma_queue_push(dma_q, dma_make_data(u_buf, hvx_mm_act_row_addr(up, kparams, up_contig, ir)),
                       row_bytes, row_bytes, row_bytes, 1);
    }

    for (uint32_t s = 0; s < n_my_rows; ++s) {
        const uint32_t ir = ir_first + s;
        uint8_t * g_buf = (uint8_t *) dma_queue_pop(dma_q).dst;
        uint8_t * u_buf = (uint8_t *) dma_queue_pop(dma_q).dst;

        hvx_swiglu_f32_row_inplace(g_buf, u_buf, ne10, raw_row_size);

        uint8_t * restrict dst_row = mmctx->vtcm_act + (size_t) ir * dst_row_size;
        if (wtype == HTP_TYPE_F16) {
            quantize_row_f32_f16_tiled((const float *) g_buf, dst_row, ne10);
        } else if (wtype == HTP_TYPE_Q2_K) {
            quantize_row_f32_q8_1_s16_tiled((float *) g_buf, dst_row, ne10);
        } else if (htp_mm_weight_uses_compact_q8(wtype)) {
            quantize_row_f32_q8_compact_tiled((float *) g_buf, dst_row, ne10);
        } else if (htp_mm_weight_has_offset(wtype)) {
            quantize_row_f32_q8_1_tiled((float *) g_buf, dst_row, ne10);
        } else {
            quantize_row_f32_q8_0_tiled((float *) g_buf, dst_row, ne10);
        }

        if (s + slots_per_hvx < n_my_rows) {
            const uint32_t pref_ir = ir + slots_per_hvx;
            dma_queue_push(dma_q, dma_make_data(g_buf, hvx_mm_act_row_addr(gate, kparams, gate_contig, pref_ir)),
                           row_bytes, row_bytes, row_bytes, 1);
            dma_queue_push(dma_q, dma_make_data(u_buf, hvx_mm_act_row_addr(up, kparams, up_contig, pref_ir)),
                           row_bytes, row_bytes, row_bytes, 1);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, ir_first);
}

static void hvx_mm_4d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_nrows = mmctx->src0_row_end - mmctx->src0_row_start;
    const uint32_t cur_m_rows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const size_t dst_row_size = nb1;
    const size_t act_stride = mmctx->vtcm_act_stride;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    const uint32_t tile_size = htp_tensor_get_tile_size(src0->type);
    const uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(src0->type);

    const uint32_t tile_k = htp_tensor_get_tile_k(src0->type);
    const uint32_t n_k_tiles_w = (ne00 + tile_k - 1) / tile_k;
    const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
    const bool q2k_1d = (src0->type == HTP_TYPE_Q2_K) && ((ne00 % 256u) == 0u);
    const uint32_t dma_aligned_w = q2k_1d ? tile_row_stride : aligned_tile_size;
    const uint32_t dma_tile_w    = q2k_1d ? tile_row_stride : tile_size;
    const uint32_t dma_nrows_w   = q2k_1d ? 1u              : n_k_tiles_w;
    const uint32_t tile_row_transfer_size_aligned = q2k_1d ? tile_row_stride : (n_k_tiles_w * aligned_tile_size);
    const uint32_t src0_slice_stride = ((ne01 + 31) / 32) * tile_row_stride;

    const uint32_t ct_start = src0_start_row / 32;
    const uint32_t ct_end   = (src0_end_row + 31) / 32;

    if (src0_start_row >= src0_end_row || cur_m_rows == 0) {
        return;
    }

    const uint32_t total_batches = ne12 * ne13;
    const uint32_t b_start = fastdiv(cur_m_start, &kparams->div_ne1);
    uint32_t b_end = fastdiv(cur_m_start + cur_m_rows + ne11 - 1, &kparams->div_ne1);
    b_end = MIN(b_end, total_batches);

    uint32_t b_grp_start = b_start;
    while (b_grp_start < b_end) {
        const uint32_t b3 = fastdiv(b_grp_start, &kparams->div_ne12);
        const uint32_t b2 = b_grp_start - b3 * ne12;
        const uint32_t i02 = fastdiv(b2, &kparams->div_r2);
        const uint32_t i03 = fastdiv(b3, &kparams->div_r3);

        uint32_t b_grp_end = b_grp_start + 1;
        while (b_grp_end < b_end) {
            const uint32_t cur_b3 = fastdiv(b_grp_end, &kparams->div_ne12);
            const uint32_t cur_b2 = b_grp_end - cur_b3 * ne12;
            const uint32_t cur_i02 = fastdiv(cur_b2, &kparams->div_r2);
            const uint32_t cur_i03 = fastdiv(cur_b3, &kparams->div_r3);
            if (cur_i02 != i02 || cur_i03 != i03) {
                break;
            }
            b_grp_end++;
        }

        const uint32_t slice_idx = i03 * ne02 + i02;
        const dma_addr_t src0_slice = src0->data + (size_t) slice_idx * src0_slice_stride;

        uint32_t push_ct = ct_start;
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned,
                           src0_slice + (size_t) push_ct * tile_row_stride),
                           dma_aligned_w, dma_tile_w, dma_tile_w, dma_nrows_w);
        }

        for (uint32_t ct = ct_start; ct < ct_end; ct++) {
            const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;

            int valid_rows = (int)ne0 - (int)(ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                uint8_t * dst_batch_base = (uint8_t *) dst->data + (size_t) cur_b2 * nb2 + (size_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                uint32_t ir1 = 0;
                if (mmctx->vec_dot_32x4) {
                    for (; ir1 + 3 < batch_nrows; ir1 += 4) {
                        const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 0) * act_stride);
                        const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 1) * act_stride);
                        const uint8_t * restrict act_col2 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 2) * act_stride);
                        const uint8_t * restrict act_col3 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 3) * act_stride);
                        float * restrict dst_row0 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 0) * dst_row_size);
                        float * restrict dst_row1 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 1) * dst_row_size);
                        float * restrict dst_row2 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 2) * dst_row_size);
                        float * restrict dst_row3 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 3) * dst_row_size);
                        mmctx->vec_dot_32x4(ne10, &dst_row0[ct * 32], &dst_row1[ct * 32],
                                            &dst_row2[ct * 32], &dst_row3[ct * 32], w_tile,
                                            act_col0, act_col1, act_col2, act_col3, valid_rows,
                                            NULL, NULL, NULL, NULL);
                    }
                    if (mmctx->use_32x4_for_3 && ir1 + 2 < batch_nrows) {
                        float dummy_dst[32] __attribute__((aligned(128)));
                        const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 0) * act_stride);
                        const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 1) * act_stride);
                        const uint8_t * restrict act_col2 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 2) * act_stride);
                        float * restrict dst_row0 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 0) * dst_row_size);
                        float * restrict dst_row1 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 1) * dst_row_size);
                        float * restrict dst_row2 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 2) * dst_row_size);
                        mmctx->vec_dot_32x4(ne10, &dst_row0[ct * 32], &dst_row1[ct * 32],
                                            &dst_row2[ct * 32], dummy_dst, w_tile,
                                            act_col0, act_col1, act_col2, act_col2, valid_rows,
                                            NULL, NULL, NULL, NULL);
                        ir1 += 3;
                    }
                }
                for (; ir1 + 1 < batch_nrows; ir1 += 2) {
                    const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 0) * act_stride);
                    const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 1) * act_stride);
                    float * restrict dst_row0 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 0) * dst_row_size);
                    float * restrict dst_row1 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 1) * dst_row_size);
                    float * dst_ptr0 = &dst_row0[ct * 32];
                    float * dst_ptr1 = &dst_row1[ct * 32];
                    mmctx->vec_dot_32x2(ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, NULL, NULL);
                }
                for (; ir1 < batch_nrows; ++ir1) {
                    const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + ir1) * act_stride);
                    float * restrict dst_row = (float *) (dst_batch_base + (dst_m_offset + ir1) * dst_row_size);
                    float * dst_ptr = &dst_row[ct * 32];
                    mmctx->vec_dot_32x1(ne10, dst_ptr, w_tile, act_col, valid_rows, NULL);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

            if (push_ct < ct_end) {
                dma_queue_push(dma_q, dma_make_data(w_tile, src0_slice + (size_t) push_ct * tile_row_stride),
                               dma_aligned_w, dma_tile_w, dma_tile_w, dma_nrows_w);
                push_ct++;
            }
        }
        b_grp_start = b_grp_end;
    }
    if (src2) {
        hvx_tensor_add_f32_grid(dst, src2, cur_m_start, cur_m_start + cur_m_rows, src0_start_row, src0_end_row, &kparams->div_ne12_ne1, &kparams->div_ne1);
    }
}

static void hvx_mm_2d_flat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    const uint32_t prefetch_mask = n_prefetch - 1;

    const uint32_t src0_nrows = mmctx->src0_row_end - mmctx->src0_row_start;  // src0 rows
    const uint32_t act_nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : mmctx->act_nrows;
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);
    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    struct htp_thread_trace * tr = th->trace;

    const size_t dst_row_size  = nb1;
    const size_t src0_row_size = nb01;
    const size_t act_row_size = nb11;

    const size_t src0_stride = mmctx->vtcm_src0_stride;
    const size_t act_stride = mmctx->vtcm_act_stride;

    // Per-thread VTCMs for all tensors
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data      = mmctx->vtcm_act;

    const dma_addr_t src0_row = src0->data;


    // Prefill vtcm with src0 rows
    if (src0_start_row < src0_end_row) {
        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const int is0 = (ir0 - src0_start_row);
            if (is0 >= (int)n_prefetch) {
                break;
            }
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }

    if (src0_start_row >= src0_end_row) {
        return;
    }

    // Process src0 rows
    for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        // Process act columns in pairs (2x2 tiling)
        uint32_t ir1 = 0;
        for (; ir1 + 1 < act_nrows; ir1 += 2) {
            const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1+0) * act_stride);
            const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1+1) * act_stride);
            float * restrict dst_row0 = (float *) (dst->data + ((cur_m_start + ir1+0) * dst_row_size));
            float * restrict dst_row1 = (float *) (dst->data + ((cur_m_start + ir1+1) * dst_row_size));
            mmctx->vec_dot_2x2(ne00, &dst_row0[ir0], &dst_row1[ir0], ss0, ss0 + src0_stride, act_col0, act_col1);
        }

        // Handle remaining act rows (fallback to 2x1)
        for (; ir1 < act_nrows; ++ir1) {
            const uint8_t * restrict act_col = (const uint8_t *) (act_data + ir1 * act_stride);
            float * restrict dst_row          = (float *) (dst->data + ((cur_m_start + ir1) * dst_row_size));
            mmctx->vec_dot_2x1(ne00, &dst_row[ir0], ss0, ss0 + src0_stride, act_col);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

        // Prefetch next (n + vtcm_nrows) row
        const int pr0 = (ir0 + n_prefetch);
        const int is0 = (pr0 - src0_start_row) & prefetch_mask;
        if (pr0 < src0_end_row_x2) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + pr0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }

    // Process the last row (if any)
    if (src0_end_row != src0_end_row_x2) {
        uint32_t  ir0 = src0_end_row_x2;
        const int is0 = (ir0 - src0_start_row) & prefetch_mask;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                       src0_stride, src0_row_size, src0_row_size, 1);
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        #pragma unroll(2)
        for (uint32_t ir1 = 0; ir1 < act_nrows; ++ir1) {
            const uint8_t * restrict act_col = (const uint8_t *) (act_data + ir1 * act_stride);
            float * restrict dst_row          = (float *) (dst->data + ((cur_m_start + ir1) * dst_row_size));
            mmctx->vec_dot_1x1(ne00, &dst_row[ir0], ss0, act_col);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
    }
    if (src2) {
        hvx_tensor_add_f32_grid(dst, src2, cur_m_start, cur_m_start + act_nrows, src0_start_row, src0_end_row, &kparams->div_ne12_ne1, &kparams->div_ne1);
    }
}

static void hvx_mv_2d_flat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_nrows = mmctx->src0_row_end - mmctx->src0_row_start;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const size_t dst_row_size  = nb1;
    const size_t src0_row_size = nb01;
    const size_t act_row_size  = nb11;

    const size_t src0_stride = mmctx->vtcm_src0_stride;
    const size_t act_stride  = mmctx->vtcm_act_stride;

    // Per-thread VTCMs for all tensors
    uint8_t * vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * act_data      = mmctx->vtcm_act;

    float * tmp = (float *) vtcm_dst_ptr;

    const dma_addr_t src0_row = src0->data;
    const uint8_t * restrict act_col = (const uint8_t *) act_data;
    float * restrict dst_col         = (float *) dst->data;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    const uint32_t prefetch_mask = n_prefetch - 1;

    if (src0_start_row >= src0_end_row) {
        return;
    }

    const bool use_4x1 = (mmctx->vec_dot_4x1 != NULL) && (n_prefetch >= 4u) &&
                         (mmctx->vtcm_src0_size_per_hvx >= 4u * src0_stride);
    const uint32_t src0_end_row_x4 = src0_start_row + ((src0_end_row - src0_start_row) & ~3U);
    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    // Prefill vtcm with bias + src0 rows
    if (src2) {
        float * vtcm_bias_ptr = (float *) mmctx->vtcm_bias + src0_start_row;
        const dma_addr_t src2_addr = src2->data + src0_start_row * sizeof(float);
        int slice_size = (int)src0_end_row - (int)src0_start_row;
        if (slice_size > 0) {
            dma_queue_push(dma_q, dma_make_data(vtcm_bias_ptr, src2_addr),
                           slice_size * sizeof(float), slice_size * sizeof(float), slice_size * sizeof(float), 1);
            dma_queue_pop_nowait(dma_q);
        }
    }
    if (use_4x1) {
        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x4; ir0 += 4) {
            const uint32_t is0 = (ir0 - src0_start_row);
            if (is0 >= n_prefetch) {
                break;
            }
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 4);
        }
    } else {
        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const uint32_t is0 = (ir0 - src0_start_row);
            if (is0 >= n_prefetch) {
                break;
            }
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }

    uint32_t tail_ir0;
    if (use_4x1) {
        // Process src0 rows in 4-row DMA bursts (4x1 matvec)
        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x4; ir0 += 4) {
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            mmctx->vec_dot_4x1(ne00, &tmp[ir0 - src0_start_row],
                               ss0, ss0 + src0_stride, ss0 + 2 * src0_stride, ss0 + 3 * src0_stride, act_col);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

            const uint32_t pr0 = (ir0 + n_prefetch);
            const uint32_t is0 = (pr0 - src0_start_row) & prefetch_mask;
            if (pr0 < src0_end_row_x4) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + pr0 * src0_row_size),
                               src0_stride, src0_row_size, src0_row_size, 4);
            }
        }
        tail_ir0 = src0_end_row_x4;
        if (tail_ir0 + 2u <= src0_end_row) {
            const uint32_t is0 = (tail_ir0 - src0_start_row) & prefetch_mask;
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + tail_ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, tail_ir0);
            mmctx->vec_dot_2x1(ne00, &tmp[tail_ir0 - src0_start_row], ss0, ss0 + src0_stride, act_col);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, tail_ir0);
            tail_ir0 += 2u;
        }
    } else {
        // Process src0 rows in 2-row bursts (2x1 matvec)
        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            mmctx->vec_dot_2x1(ne00, &tmp[ir0 - src0_start_row], ss0, ss0 + src0_stride, act_col);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

            // Prefetch next (n + vtcm_nrows) row
            const uint32_t pr0 = (ir0 + n_prefetch);
            const uint32_t is0 = (pr0 - src0_start_row) & prefetch_mask;
            if (pr0 < src0_end_row_x2) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + pr0 * src0_row_size),
                               src0_stride, src0_row_size, src0_row_size, 2);
            }
        }
        tail_ir0 = src0_end_row_x2;
    }

    // Process the last row (if any)
    if (tail_ir0 < src0_end_row) {
        const uint32_t ir0 = tail_ir0;
        const uint32_t is0 = (ir0 - src0_start_row) & prefetch_mask;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                       src0_stride, src0_row_size, src0_row_size, 1);
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        mmctx->vec_dot_1x1(ne00, &tmp[ir0 - src0_start_row], ss0, act_col);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
    }

    int copy_cnt = src0_end_row - src0_start_row;
    if (copy_cnt > 0) {
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, src0_end_row);
        if (src2) {
            hvx_add_f32_uuu((uint8_t *) &dst_col[src0_start_row],
                            (const uint8_t *) tmp,
                            (const uint8_t *) ((const float *) mmctx->vtcm_bias + src0_start_row),
                            copy_cnt);
        } else {
            hvx_copy_f32_ua((uint8_t *) &dst_col[src0_start_row], (uint8_t *) tmp, copy_cnt);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, src0_end_row);
    }
}

static void hvx_mm_4d_flat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    const uint32_t prefetch_mask = n_prefetch - 1;

    const uint32_t src0_nrows = mmctx->src0_row_end - mmctx->src0_row_start;
    const uint32_t cur_m_rows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);
    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    struct htp_thread_trace * tr = th->trace;

    const size_t dst_row_size  = nb1;
    const size_t src0_row_size = nb01;
    const size_t src0_stride = mmctx->vtcm_src0_stride;
    const size_t act_stride  = mmctx->vtcm_act_stride;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data      = mmctx->vtcm_act;


    if (src0_start_row >= src0_end_row || cur_m_rows == 0) {
        return;
    }

    const uint32_t total_batches = ne12 * ne13;
    const uint32_t b_start = fastdiv(cur_m_start, &kparams->div_ne1);
    uint32_t b_end = fastdiv(cur_m_start + cur_m_rows + ne11 - 1, &kparams->div_ne1);
    b_end = MIN(b_end, total_batches);

    uint32_t b_grp_start = b_start;
    while (b_grp_start < b_end) {
        const uint32_t b3 = fastdiv(b_grp_start, &kparams->div_ne12);
        const uint32_t b2 = b_grp_start - b3 * ne12;
        const uint32_t i02 = fastdiv(b2, &kparams->div_r2);
        const uint32_t i03 = fastdiv(b3, &kparams->div_r3);

        uint32_t b_grp_end = b_grp_start + 1;
        while (b_grp_end < b_end) {
            const uint32_t cur_b3 = fastdiv(b_grp_end, &kparams->div_ne12);
            const uint32_t cur_b2 = b_grp_end - cur_b3 * ne12;
            const uint32_t cur_i02 = fastdiv(cur_b2, &kparams->div_r2);
            const uint32_t cur_i03 = fastdiv(cur_b3, &kparams->div_r3);
            if (cur_i02 != i02 || cur_i03 != i03) {
                break;
            }
            b_grp_end++;
        }

        const dma_addr_t src0_row = src0->data + ((size_t) i02 * nb02 + (size_t) i03 * nb03);

        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const int is0 = (ir0 - src0_start_row);
            if (is0 >= (int)n_prefetch) {
                break;
            }
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + (size_t) ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }

        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                uint8_t * dst_batch_base = (uint8_t *) dst->data + (size_t) cur_b2 * nb2 + (size_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                uint32_t ir1 = 0;
                for (; ir1 + 1 < batch_nrows; ir1 += 2) {
                    const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 0) * act_stride);
                    const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 1) * act_stride);
                    float * restrict dst_row0 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 0) * dst_row_size);
                    float * restrict dst_row1 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 1) * dst_row_size);
                    mmctx->vec_dot_2x2(ne00, &dst_row0[ir0], &dst_row1[ir0], ss0, ss0 + src0_stride, act_col0, act_col1);
                }
                for (; ir1 < batch_nrows; ++ir1) {
                    const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + ir1) * act_stride);
                    float * restrict dst_row          = (float *) (dst_batch_base + (dst_m_offset + ir1) * dst_row_size);
                    mmctx->vec_dot_2x1(ne00, &dst_row[ir0], ss0, ss0 + src0_stride, act_col);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

            const int pr0 = (ir0 + n_prefetch);
            const int is0 = (pr0 - src0_start_row) & prefetch_mask;
            if (pr0 < src0_end_row_x2) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + (size_t) pr0 * src0_row_size),
                               src0_stride, src0_row_size, src0_row_size, 2);
            }
        }

        if (src0_end_row != src0_end_row_x2) {
            uint32_t ir0 = src0_end_row_x2;
            const int is0 = (ir0 - src0_start_row) & prefetch_mask;
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + (size_t) ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 1);
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                uint8_t * dst_batch_base = (uint8_t *) dst->data + (size_t) cur_b2 * nb2 + (size_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                for (uint32_t ir1 = 0; ir1 < batch_nrows; ++ir1) {
                    const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + ir1) * act_stride);
                    float * restrict dst_row          = (float *) (dst_batch_base + (dst_m_offset + ir1) * dst_row_size);
                    mmctx->vec_dot_1x1(ne00, &dst_row[ir0], ss0, act_col);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        }

        b_grp_start = b_grp_end;
    }

    if (src2) {
        hvx_tensor_add_f32_grid(dst, src2, cur_m_start, cur_m_start + cur_m_rows, src0_start_row, src0_end_row, &kparams->div_ne12_ne1, &kparams->div_ne1);
    }
}

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id) * mmctx->mapping_stride + (i1)]

struct htp_hvx_routed_weight_layout {
    htp_vec_dot_32x1_t vec_dot;
    htp_vec_dot_32x2_t vec_dot_32x2;
    htp_vec_dot_32x4_t vec_dot_32x4;
    uint32_t tile_bytes;
    uint32_t vtcm_tile_bytes;
    uint32_t k_tiles;
    uint32_t slab_bytes;
    uint32_t vtcm_slab_bytes;
};

static inline struct htp_hvx_routed_weight_layout htp_hvx_routed_weight_layout(
        const struct htp_tensor * w, const struct htp_mm_context * mmctx) {
    if (w->flags & HTP_TENSOR_Q3K_COMPACT) {
        // The wire format describes one contiguous, padded slab of 32 output rows.
        const uint32_t slab_bytes = w->nb[1] * 32;
        return (struct htp_hvx_routed_weight_layout) {
            tiled_vec_dot_q3_k_compact_32x1,
            tiled_vec_dot_q3_k_compact_32x2,
            mmctx->vec_dot_32x4 ? tiled_vec_dot_q3_k_compact_32x4 : NULL,
            slab_bytes, slab_bytes, 1, slab_bytes, slab_bytes,
        };
    }

    if (w->type == HTP_TYPE_Q2_K && (w->ne[0] % 256u) == 0u) {
        // 8 Q2_K tiles = 2688 B = 21 * 128B exact; 1D contiguous DMA removes 2D strided 336->384 overhead.
        const uint32_t slab_bytes = (w->ne[0] / 32u) * HTP_TENSOR_TILE_SIZE_Q2_K;
        return (struct htp_hvx_routed_weight_layout) {
            mmctx->vec_dot_32x1, mmctx->vec_dot_32x2, mmctx->vec_dot_32x4,
            slab_bytes, slab_bytes, 1, slab_bytes, slab_bytes,
        };
    }

    const uint32_t tile_bytes = htp_tensor_get_tile_size(w->type);
    const uint32_t vtcm_tile_bytes = htp_tensor_get_tile_padded_size(w->type);
    const uint32_t tile_k = htp_tensor_get_tile_k(w->type);
    const uint32_t k_tiles = (w->ne[0] + tile_k - 1) / tile_k;
    return (struct htp_hvx_routed_weight_layout) {
        mmctx->vec_dot_32x1, mmctx->vec_dot_32x2, mmctx->vec_dot_32x4,
        tile_bytes, vtcm_tile_bytes, k_tiles, k_tiles * tile_bytes, k_tiles * vtcm_tile_bytes,
    };
}

// Partition [0, total_ct) across nth threads with cyclic per-active-expert rotation so
// non-divisible tile counts (e.g. 32 tiles across 6 HVX threads -> 5.33/expert vs 6/6/6/6/6/2)
// balance identically across all threads in both compute and DMA with 0-ULP bit-exactness.
static inline void hvx_mmid_expert_tile_slice(
        uint32_t total_ct, uint32_t nth, uint32_t ith, uint32_t act_idx,
        uint32_t * out_g_start, uint32_t * out_g_end) {
    const uint32_t base = total_ct / nth;
    const uint32_t rem  = total_ct - base * nth;
    uint32_t r = ith;
    if (rem != 0u) {
        r = (ith + (act_idx * rem) % nth) % nth;
    }
    const uint32_t start = r * base + (r < rem ? r : rem);
    const uint32_t cnt   = base + (r < rem ? 1u : 0u);
    *out_g_start = start;
    *out_g_end   = start + cnt;
}

static inline bool hvx_mmid_cursor_advance_expert(
        uint32_t * a, uint32_t * act_idx, uint32_t * g, uint32_t * g_end,
        uint32_t n_as, const uint32_t * matrix_row_counts,
        uint32_t total_ct, uint32_t nth, uint32_t ith) {
    while (*a < n_as) {
        if (matrix_row_counts[*a] > 0u) {
            uint32_t s, e;
            hvx_mmid_expert_tile_slice(total_ct, nth, ith, *act_idx, &s, &e);
            (*act_idx)++;
            if (s < e) {
                *g     = s;
                *g_end = e;
                return true;
            }
        }
        (*a)++;
    }
    return false;
}

static void hvx_mm_id_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t dev_ct_start = mmctx->src0_row_start / 32u;
    const uint32_t dev_ct_end   = (mmctx->src0_row_end + 31u) / 32u;
    if (dev_ct_start >= dev_ct_end) {
        return;
    }
    const uint32_t total_ct = dev_ct_end - dev_ct_start;

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t n_as  = mmctx->n_as; // logical slot capacity (may differ from ne02 with slab table)

    const uint32_t *                matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows       = mmctx->matrix_rows;

    const size_t act_stride = mmctx->vtcm_act_stride;

    // Per-thread VTCMs for all tensors
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;
    const struct htp_hvx_routed_weight_layout w = htp_hvx_routed_weight_layout(src0, mmctx);
    const bool use_32x2 = (w.vec_dot_32x2 != NULL);
    const bool use_32x4 = (w.vec_dot_32x4 != NULL);

    // Continuous cross-expert DMA streaming with cyclic per-active-expert tile sharding.
    // For small-K slabs (e.g. Down K=512: Q2_K 5.25 KiB, Q3_K 6.88 KiB, Q4_0 9 KiB), coalesce up
    // to 4 contiguous same-expert slabs into one DMA descriptor to saturate LPDDR5X burst BW.
    const uint32_t batch_cap = (w.slab_bytes <= 12288u && n_prefetch >= 8u) ? 4u
                             : (w.slab_bytes <= 16384u && n_prefetch >= 4u) ? 2u : 1u;
    const bool     contig_1d        = (w.vtcm_tile_bytes == w.tile_bytes);
    const uint32_t n_super          = n_prefetch / batch_cap;
    const uint32_t super_vtcm_bytes = batch_cap * w.vtcm_slab_bytes;

    uint32_t p_a = 0u, p_act = 0u, p_g = 0u, p_g_end = 0u;
    if (!hvx_mmid_cursor_advance_expert(&p_a, &p_act, &p_g, &p_g_end, n_as, matrix_row_counts, total_ct, nth, ith)) {
        return;
    }
    uint32_t c_a = p_a, c_act = p_act, c_g = p_g, c_g_end = p_g_end;
    bool p_active = true;

    for (uint32_t d = 0; d < n_super && p_active; ++d) {
        const uint32_t p_cnt = MIN(batch_cap, p_g_end - p_g);
        const uint32_t p_ct  = dev_ct_start + p_g;
        const dma_addr_t src0_row = htp_mm_expert_base(mmctx, 0, src0, p_a, nb02);
        const uint32_t dma_vtcm_w = contig_1d ? (p_cnt * w.vtcm_slab_bytes) : w.vtcm_tile_bytes;
        const uint32_t dma_src_w  = contig_1d ? (p_cnt * w.slab_bytes)      : w.tile_bytes;
        const uint32_t dma_nrows  = contig_1d ? 1u                          : (p_cnt * w.k_tiles);
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * super_vtcm_bytes, src0_row + (size_t) p_ct * w.slab_bytes),
                       dma_vtcm_w, dma_src_w, dma_src_w, dma_nrows);
        p_g += p_cnt;
        if (p_g >= p_g_end) {
            ++p_a;
            p_active = hvx_mmid_cursor_advance_expert(&p_a, &p_act, &p_g, &p_g_end, n_as, matrix_row_counts, total_ct, nth, ith);
        }
    }

    bool c_active = true;
    while (c_active) {
        const uint8_t * w_batch = (void *) dma_queue_pop(dma_q).dst;
        const uint32_t c_cnt    = MIN(batch_cap, c_g_end - c_g);
        const uint32_t cne1     = matrix_row_counts[c_a];

        for (uint32_t bi = 0; bi < c_cnt; ++bi) {
            const uint8_t * w_tile = w_batch + bi * w.vtcm_slab_bytes;
            const uint32_t c_ct    = dev_ct_start + c_g + bi;

            int valid_rows = (int) ne0 - (int) (c_ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, c_ct);
            uint32_t cid = 0;
            if (use_32x4) {
                for (; cid + 3 < cne1; cid += 4) {
                    struct mmid_row_mapping r0 = MMID_MATRIX_ROW(c_a, cid + 0);
                    struct mmid_row_mapping r1 = MMID_MATRIX_ROW(c_a, cid + 1);
                    struct mmid_row_mapping r2 = MMID_MATRIX_ROW(c_a, cid + 2);
                    struct mmid_row_mapping r3 = MMID_MATRIX_ROW(c_a, cid + 3);
                    const uint32_t ir1_0 = fastmodulo(r0.i1, ne11, &mmctx->mm_div_ne11);
                    const uint32_t ir1_1 = fastmodulo(r1.i1, ne11, &mmctx->mm_div_ne11);
                    const uint32_t ir1_2 = fastmodulo(r2.i1, ne11, &mmctx->mm_div_ne11);
                    const uint32_t ir1_3 = fastmodulo(r3.i1, ne11, &mmctx->mm_div_ne11);
                    const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1_0 + r0.i2 * ne11) * act_stride);
                    const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1_1 + r1.i2 * ne11) * act_stride);
                    const uint8_t * restrict act_col2 = (const uint8_t *) (act_data + (ir1_2 + r2.i2 * ne11) * act_stride);
                    const uint8_t * restrict act_col3 = (const uint8_t *) (act_data + (ir1_3 + r3.i2 * ne11) * act_stride);
                    float * restrict dst_row0 = (float *) (dst->data + ((size_t) r0.i1 * nb1 + (size_t) r0.i2 * nb2));
                    float * restrict dst_row1 = (float *) (dst->data + ((size_t) r1.i1 * nb1 + (size_t) r1.i2 * nb2));
                    float * restrict dst_row2 = (float *) (dst->data + ((size_t) r2.i1 * nb1 + (size_t) r2.i2 * nb2));
                    float * restrict dst_row3 = (float *) (dst->data + ((size_t) r3.i1 * nb1 + (size_t) r3.i2 * nb2));
                    w.vec_dot_32x4(ne10, &dst_row0[c_ct * 32], &dst_row1[c_ct * 32],
                                   &dst_row2[c_ct * 32], &dst_row3[c_ct * 32], w_tile,
                                   act_col0, act_col1, act_col2, act_col3, valid_rows,
                                   NULL, NULL, NULL, NULL);
                }
                if (mmctx->use_32x4_for_3 && cid + 2 < cne1) {
                    float dummy_dst[32] __attribute__((aligned(128)));
                    struct mmid_row_mapping r0 = MMID_MATRIX_ROW(c_a, cid);
                    struct mmid_row_mapping r1 = MMID_MATRIX_ROW(c_a, cid + 1);
                    struct mmid_row_mapping r2 = MMID_MATRIX_ROW(c_a, cid + 2);
                    const uint32_t ir1_0 = fastmodulo(r0.i1, ne11, &mmctx->mm_div_ne11);
                    const uint32_t ir1_1 = fastmodulo(r1.i1, ne11, &mmctx->mm_div_ne11);
                    const uint32_t ir1_2 = fastmodulo(r2.i1, ne11, &mmctx->mm_div_ne11);
                    const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1_0 + r0.i2 * ne11) * act_stride);
                    const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1_1 + r1.i2 * ne11) * act_stride);
                    const uint8_t * restrict act_col2 = (const uint8_t *) (act_data + (ir1_2 + r2.i2 * ne11) * act_stride);
                    float * restrict dst_row0 = (float *) (dst->data + ((size_t) r0.i1 * nb1 + (size_t) r0.i2 * nb2));
                    float * restrict dst_row1 = (float *) (dst->data + ((size_t) r1.i1 * nb1 + (size_t) r1.i2 * nb2));
                    float * restrict dst_row2 = (float *) (dst->data + ((size_t) r2.i1 * nb1 + (size_t) r2.i2 * nb2));
                    w.vec_dot_32x4(ne10, &dst_row0[c_ct * 32], &dst_row1[c_ct * 32],
                                   &dst_row2[c_ct * 32], dummy_dst, w_tile,
                                   act_col0, act_col1, act_col2, act_col2, valid_rows,
                                   NULL, NULL, NULL, NULL);
                    cid += 3;
                }
            }
            if (use_32x2) {
                for (; cid + 1 < cne1; cid += 2) {
                    struct mmid_row_mapping r0 = MMID_MATRIX_ROW(c_a, cid);
                    struct mmid_row_mapping r1 = MMID_MATRIX_ROW(c_a, cid + 1);
                    const uint32_t ir1_0 = fastmodulo(r0.i1, ne11, &mmctx->mm_div_ne11);
                    const uint32_t ir1_1 = fastmodulo(r1.i1, ne11, &mmctx->mm_div_ne11);
                    const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1_0 + r0.i2 * ne11) * act_stride);
                    const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1_1 + r1.i2 * ne11) * act_stride);
                    float * restrict dst_row0 = (float *) (dst->data + (r0.i1 * nb1 + r0.i2 * nb2));
                    float * restrict dst_row1 = (float *) (dst->data + (r1.i1 * nb1 + r1.i2 * nb2));
                    w.vec_dot_32x2(ne10, &dst_row0[c_ct * 32], &dst_row1[c_ct * 32], w_tile, act_col0, act_col1, valid_rows, NULL, NULL);
                }
            }
            for (; cid < cne1; ++cid) {
                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(c_a, cid);
                const int               rm1         = row_mapping.i1;  // expert idx
                const int               rm2         = row_mapping.i2;  // token idx

                const uint32_t ir1 = fastmodulo(rm1, ne11, &mmctx->mm_div_ne11);        // act row idx
                const uint8_t * restrict act_col = (const uint8_t *) (act_data + (ir1 + rm2 * ne11) * act_stride);
                float * restrict dst_row = (float *) (dst->data + (rm1 * nb1 + rm2 * nb2));

                w.vec_dot(ne10, &dst_row[c_ct * 32], w_tile, act_col, valid_rows, NULL);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, c_ct);
        }

        if (p_active) {
            const uint32_t p_cnt = MIN(batch_cap, p_g_end - p_g);
            const uint32_t p_ct  = dev_ct_start + p_g;
            const dma_addr_t src0_row = htp_mm_expert_base(mmctx, 0, src0, p_a, nb02);
            const uint32_t dma_vtcm_w = contig_1d ? (p_cnt * w.vtcm_slab_bytes) : w.vtcm_tile_bytes;
            const uint32_t dma_src_w  = contig_1d ? (p_cnt * w.slab_bytes)      : w.tile_bytes;
            const uint32_t dma_nrows  = contig_1d ? 1u                          : (p_cnt * w.k_tiles);
            dma_queue_push(dma_q, dma_make_data(w_batch, src0_row + (size_t) p_ct * w.slab_bytes),
                           dma_vtcm_w, dma_src_w, dma_src_w, dma_nrows);
            p_g += p_cnt;
            if (p_g >= p_g_end) {
                ++p_a;
                p_active = hvx_mmid_cursor_advance_expert(&p_a, &p_act, &p_g, &p_g_end, n_as, matrix_row_counts, total_ct, nth, ith);
            }
        }

        c_g += c_cnt;
        if (c_g >= c_g_end) {
            ++c_a;
            c_active = hvx_mmid_cursor_advance_expert(&c_a, &c_act, &c_g, &c_g_end, n_as, matrix_row_counts, total_ct, nth, ith);
        }
    }
}

static inline bool hvx_mv_id_cursor_advance(
        uint32_t * ie1, uint32_t * act_idx, uint32_t * g, uint32_t * g_end,
        int32_t * out_eid,
        const struct htp_tensor * ids, uint32_t n_aids,
        uint32_t total_ct, uint32_t nth, uint32_t ith) {
    const uint8_t * ids_data = (const uint8_t *) ids->data;
    const size_t    ids_nb0  = ids->nb[0];
    while (*ie1 < n_aids) {
        const int32_t eid = *(const int32_t *) (ids_data + (size_t) (*ie1) * ids_nb0);
        if (eid >= 0) {
            uint32_t s, e;
            hvx_mmid_expert_tile_slice(total_ct, nth, ith, *act_idx, &s, &e);
            (*act_idx)++;
            if (s < e) {
                *out_eid = eid;
                *g       = s;
                *g_end   = e;
                return true;
            }
        }
        (*ie1)++;
    }
    return false;
}

static void hvx_mv_id_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t dev_ct_start = mmctx->src0_row_start / 32u;
    const uint32_t dev_ct_end   = (mmctx->src0_row_end + 31u) / 32u;
    if (dev_ct_start >= dev_ct_end) {
        return;
    }
    const uint32_t total_ct = dev_ct_end - dev_ct_start;

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    assert(ne13 % ne03 == 0);

    const uint32_t n_aids = src2->ne[0];  // num activated experts
    const uint32_t n_ids  = mmctx->n_as;  // logical slot capacity
    (void) n_ids;

    // Per-thread VTCMs for all tensors
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    const uint8_t * restrict act_col = (const uint8_t *) mmctx->vtcm_act;
    const struct htp_hvx_routed_weight_layout w = htp_hvx_routed_weight_layout(src0, mmctx);

    const uint32_t batch_cap = (w.slab_bytes <= 12288u && n_prefetch >= 8u) ? 4u
                             : (w.slab_bytes <= 16384u && n_prefetch >= 4u) ? 2u : 1u;
    const bool     contig_1d        = (w.vtcm_tile_bytes == w.tile_bytes);
    const uint32_t n_super          = n_prefetch / batch_cap;
    const uint32_t super_vtcm_bytes = batch_cap * w.vtcm_slab_bytes;

    // Continuous cross-expert DMA streaming + cyclic per-active-expert remainder rotation.
    uint32_t p_ie1 = 0u, p_act = 0u, p_g = 0u, p_g_end = 0u;
    int32_t  p_eid = -1;
    if (!hvx_mv_id_cursor_advance(&p_ie1, &p_act, &p_g, &p_g_end, &p_eid, src2, n_aids, total_ct, nth, ith)) {
        return;
    }
    uint32_t c_ie1 = p_ie1, c_act = p_act, c_g = p_g, c_g_end = p_g_end;
    int32_t  c_eid = p_eid;
    bool p_active = true;

    for (uint32_t d = 0; d < n_super && p_active; ++d) {
        assert(p_eid >= 0 && p_eid < (int32_t) n_ids);
        const uint32_t p_cnt      = MIN(batch_cap, p_g_end - p_g);
        const uint32_t p_ct       = dev_ct_start + p_g;
        const dma_addr_t src0_row = htp_mm_expert_base(mmctx, 0, src0, (uint32_t) p_eid, nb02);
        const uint32_t dma_vtcm_w = contig_1d ? (p_cnt * w.vtcm_slab_bytes) : w.vtcm_tile_bytes;
        const uint32_t dma_src_w  = contig_1d ? (p_cnt * w.slab_bytes)      : w.tile_bytes;
        const uint32_t dma_nrows  = contig_1d ? 1u                          : (p_cnt * w.k_tiles);
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * super_vtcm_bytes, src0_row + (size_t) p_ct * w.slab_bytes),
                       dma_vtcm_w, dma_src_w, dma_src_w, dma_nrows);
        p_g += p_cnt;
        if (p_g >= p_g_end) {
            ++p_ie1;
            p_active = hvx_mv_id_cursor_advance(&p_ie1, &p_act, &p_g, &p_g_end, &p_eid, src2, n_aids, total_ct, nth, ith);
        }
    }

    bool c_active = true;
    while (c_active) {
        const uint8_t * w_batch = (void *) dma_queue_pop(dma_q).dst;
        const uint32_t  c_cnt   = MIN(batch_cap, c_g_end - c_g);
        float * restrict dst_row = (float *) (dst->data + (size_t) c_ie1 * nb1);

        for (uint32_t bi = 0; bi < c_cnt; ++bi) {
            const uint8_t * w_tile = w_batch + bi * w.vtcm_slab_bytes;
            const uint32_t  cur_ct = dev_ct_start + c_g + bi;
            int valid_rows = (int) ne0 - (int) (cur_ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, cur_ct);
            w.vec_dot(ne10, &dst_row[cur_ct * 32], w_tile, act_col, valid_rows, NULL);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, cur_ct);
        }

        if (p_active) {
            assert(p_eid >= 0 && p_eid < (int32_t) n_ids);
            const uint32_t p_cnt      = MIN(batch_cap, p_g_end - p_g);
            const uint32_t p_ct       = dev_ct_start + p_g;
            const dma_addr_t src0_row = htp_mm_expert_base(mmctx, 0, src0, (uint32_t) p_eid, nb02);
            const uint32_t dma_vtcm_w = contig_1d ? (p_cnt * w.vtcm_slab_bytes) : w.vtcm_tile_bytes;
            const uint32_t dma_src_w  = contig_1d ? (p_cnt * w.slab_bytes)      : w.tile_bytes;
            const uint32_t dma_nrows  = contig_1d ? 1u                          : (p_cnt * w.k_tiles);
            dma_queue_push(dma_q, dma_make_data(w_batch, src0_row + (size_t) p_ct * w.slab_bytes),
                           dma_vtcm_w, dma_src_w, dma_src_w, dma_nrows);
            p_g += p_cnt;
            if (p_g >= p_g_end) {
                ++p_ie1;
                p_active = hvx_mv_id_cursor_advance(&p_ie1, &p_act, &p_g, &p_g_end, &p_eid, src2, n_aids, total_ct, nth, ith);
            }
        }

        c_g += c_cnt;
        if (c_g >= c_g_end) {
            ++c_ie1;
            c_active = hvx_mv_id_cursor_advance(&c_ie1, &c_act, &c_g, &c_g_end, &c_eid, src2, n_aids, total_ct, nth, ith);
        }
    }
}

static void hvx_mv_id_nx_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = (struct htp_mm_context *) data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights      = kparams->n_weights;
    const struct htp_tensor * restrict act = mmctx->act;
    const struct htp_tensor * restrict ids = mmctx->ids ? mmctx->ids : octx->src[n_weights + 1];

    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t n_aids = ids->ne[0];
    const uint32_t n_ids  = mmctx->n_as;
    (void) n_ids;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    const uint8_t * restrict act_col = (const uint8_t *) mmctx->vtcm_act;
    dma_queue * dma_q                = th->dma_q;

    struct {
        const struct htp_tensor * src_w;
        const struct htp_tensor * dst;
        struct htp_hvx_routed_weight_layout w;
        uint32_t wi;
        uint32_t ct_start;
        uint32_t ct_end;
    } winfo[HTP_OP_MAX_OUTPUTS];
    uint32_t prefix_ct[HTP_OP_MAX_OUTPUTS + 1];
    uint32_t n_valid_w = 0;
    size_t max_vtcm_slab = 0u;
    prefix_ct[0] = 0u;

    for (uint32_t p = 0; p < n_weights && p < HTP_OP_MAX_OUTPUTS; ++p) {
        const struct htp_tensor * restrict src_w = htp_mm_nx_weight_tensor(octx, mmctx, p);
        const struct htp_tensor * restrict dst   = octx->dsts[p];
        if (!src_w || !dst) continue;

        const uint32_t ne01 = src_w->ne[1];
        uint32_t start_row = 0;
        uint32_t end_row   = ne01;
        if (octx->ctx->mdev.count > 1) {
            const bool can_split = htp_tensor_can_row_partition(dst, sizeof(float));
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, can_split ? 32 : 0,
                                                         octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            start_row = range.start;
            end_row   = range.start + range.count;
        }
        if (start_row >= end_row) continue;

        const uint32_t ct_start = start_row / 32u;
        const uint32_t ct_end   = (end_row + 31u) / 32u;
        if (ct_start >= ct_end) continue;

        winfo[n_valid_w].src_w    = src_w;
        winfo[n_valid_w].dst      = dst;
        winfo[n_valid_w].w        = htp_hvx_routed_weight_layout(src_w, mmctx);
        if (winfo[n_valid_w].w.vtcm_slab_bytes > max_vtcm_slab) {
            max_vtcm_slab = winfo[n_valid_w].w.vtcm_slab_bytes;
        }
        winfo[n_valid_w].wi       = p;
        winfo[n_valid_w].ct_start = ct_start;
        winfo[n_valid_w].ct_end   = ct_end;
        n_valid_w++;
        prefix_ct[n_valid_w] = prefix_ct[n_valid_w - 1u] + (ct_end - ct_start);
    }

    const uint32_t total_ct = prefix_ct[n_valid_w];
    if (n_valid_w == 0u || total_ct == 0u) {
        return;
    }

    // Unified cross-weight (p, ct) sharding + cyclic per-active-expert remainder rotation +
    // continuous cross-expert & cross-weight DMA streaming:
    // eliminates 6-HVX 48 vs 16 tail imbalance (48 -> 43 max tiles) and 16 cold DMA drains/layer
    // (critical on both 6-HVX v79 and 8-HVX v81/v85 where per-weight loops previously drained every 2-3 tiles).
    uint32_t p_ie1 = 0u, p_act = 0u, p_g = 0u, p_g_end = 0u;
    int32_t  p_eid = -1;
    if (!hvx_mv_id_cursor_advance(&p_ie1, &p_act, &p_g, &p_g_end, &p_eid, ids, n_aids, total_ct, nth, ith)) {
        return;
    }
    uint32_t c_ie1 = p_ie1, c_act = p_act, c_g = p_g, c_g_end = p_g_end;
    int32_t  c_eid = p_eid;
    bool p_active = true;

    const size_t slot_bytes = (mmctx->vtcm_src0_size_per_hvx / n_prefetch) & ~(size_t) 127u;
    assert(slot_bytes >= max_vtcm_slab);
    (void) max_vtcm_slab;

    for (uint32_t d = 0; d < n_prefetch && p_active; ++d) {
        assert(p_eid >= 0 && p_eid < (int32_t) n_ids);
        uint32_t p_p = 0u;
        if (n_valid_w == 2u) {
            p_p = (p_g >= prefix_ct[1]) ? 1u : 0u;
        } else {
            while (p_p + 1u < n_valid_w && p_g >= prefix_ct[p_p + 1u]) { ++p_p; }
        }
        const uint32_t p_ct = winfo[p_p].ct_start + (p_g - prefix_ct[p_p]);
        const struct htp_tensor * src_w = winfo[p_p].src_w;
        const struct htp_hvx_routed_weight_layout * wl = &winfo[p_p].w;
        const dma_addr_t src0_row = htp_mm_expert_base(mmctx, winfo[p_p].wi, src_w, (uint32_t) p_eid, src_w->nb[2]);
        const bool contig_1d = (wl->vtcm_tile_bytes == wl->tile_bytes);
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * slot_bytes, src0_row + (size_t) p_ct * wl->slab_bytes),
                       contig_1d ? wl->vtcm_slab_bytes : wl->vtcm_tile_bytes,
                       contig_1d ? wl->slab_bytes      : wl->tile_bytes,
                       contig_1d ? wl->slab_bytes      : wl->tile_bytes,
                       contig_1d ? 1u                  : wl->k_tiles);
        if (++p_g >= p_g_end) {
            ++p_ie1;
            p_active = hvx_mv_id_cursor_advance(&p_ie1, &p_act, &p_g, &p_g_end, &p_eid, ids, n_aids, total_ct, nth, ith);
        }
    }

    bool c_active = true;
    while (c_active) {
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
        uint32_t c_p = 0u;
        if (n_valid_w == 2u) {
            c_p = (c_g >= prefix_ct[1]) ? 1u : 0u;
        } else {
            while (c_p + 1u < n_valid_w && c_g >= prefix_ct[c_p + 1u]) { ++c_p; }
        }
        const uint32_t c_ct = winfo[c_p].ct_start + (c_g - prefix_ct[c_p]);
        const struct htp_tensor * restrict dst = winfo[c_p].dst;
        const struct htp_hvx_routed_weight_layout * wl = &winfo[c_p].w;
        float * restrict dst_row = (float *) (dst->data + (size_t) c_ie1 * dst->nb[1]);

        int valid_rows = (int) dst->ne[0] - (int) (c_ct * 32);
        valid_rows = MIN(32, MAX(0, valid_rows));

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, c_ct);
        wl->vec_dot(act->ne[0], &dst_row[c_ct * 32], w_tile, act_col, valid_rows, NULL);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, c_ct);

        if (p_active) {
            assert(p_eid >= 0 && p_eid < (int32_t) n_ids);
            uint32_t p_p = 0u;
            if (n_valid_w == 2u) {
                p_p = (p_g >= prefix_ct[1]) ? 1u : 0u;
            } else {
                while (p_p + 1u < n_valid_w && p_g >= prefix_ct[p_p + 1u]) { ++p_p; }
            }
            const uint32_t p_ct = winfo[p_p].ct_start + (p_g - prefix_ct[p_p]);
            const struct htp_tensor * p_src_w = winfo[p_p].src_w;
            const struct htp_hvx_routed_weight_layout * p_wl = &winfo[p_p].w;
            const dma_addr_t src0_row = htp_mm_expert_base(mmctx, winfo[p_p].wi, p_src_w, (uint32_t) p_eid, p_src_w->nb[2]);
            const bool contig_1d = (p_wl->vtcm_tile_bytes == p_wl->tile_bytes);
            dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + (size_t) p_ct * p_wl->slab_bytes),
                           contig_1d ? p_wl->vtcm_slab_bytes : p_wl->vtcm_tile_bytes,
                           contig_1d ? p_wl->slab_bytes      : p_wl->tile_bytes,
                           contig_1d ? p_wl->slab_bytes      : p_wl->tile_bytes,
                           contig_1d ? 1u                    : p_wl->k_tiles);
            if (++p_g >= p_g_end) {
                ++p_ie1;
                p_active = hvx_mv_id_cursor_advance(&p_ie1, &p_act, &p_g, &p_g_end, &p_eid, ids, n_aids, total_ct, nth, ith);
            }
        }

        if (++c_g >= c_g_end) {
            ++c_ie1;
            c_active = hvx_mv_id_cursor_advance(&c_ie1, &c_act, &c_g, &c_g_end, &c_eid, ids, n_aids, total_ct, nth, ith);
        }
    }
}

static void hvx_mm_id_nx_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = (struct htp_mm_context *) data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights      = kparams->n_weights;
    const struct htp_tensor * restrict act  = mmctx->act;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t n_as = mmctx->n_as;

    const uint32_t * matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows = mmctx->matrix_rows;

    const size_t act_stride = mmctx->vtcm_act_stride;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;
    dma_queue * dma_q = th->dma_q;

    struct {
        const struct htp_tensor * src_w;
        const struct htp_tensor * dst;
        struct htp_hvx_routed_weight_layout w;
        uint32_t wi;
        uint32_t ct_start;
        uint32_t ct_end;
        bool     use_32x2;
        bool     use_32x4;
    } winfo[HTP_OP_MAX_OUTPUTS];
    uint32_t prefix_ct[HTP_OP_MAX_OUTPUTS + 1];
    uint32_t n_valid_w = 0;
    prefix_ct[0] = 0u;

    for (uint32_t p = 0; p < n_weights && p < HTP_OP_MAX_OUTPUTS; ++p) {
        const struct htp_tensor * restrict src_w = htp_mm_nx_weight_tensor(octx, mmctx, p);
        const struct htp_tensor * restrict dst   = octx->dsts[p];
        if (!src_w || !dst) continue;

        const uint32_t ne01 = src_w->ne[1];
        uint32_t start_row = 0;
        uint32_t end_row   = ne01;
        if (octx->ctx->mdev.count > 1) {
            const bool can_split = htp_tensor_can_row_partition(dst, sizeof(float));
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, can_split ? 32 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            start_row = range.start;
            end_row   = range.start + range.count;
        }
        if (start_row >= end_row) continue;

        const uint32_t ct_start = start_row / 32u;
        const uint32_t ct_end   = (end_row + 31u) / 32u;
        if (ct_start >= ct_end) continue;

        winfo[n_valid_w].src_w    = src_w;
        winfo[n_valid_w].dst      = dst;
        winfo[n_valid_w].w        = htp_hvx_routed_weight_layout(src_w, mmctx);
        winfo[n_valid_w].wi       = p;
        winfo[n_valid_w].ct_start = ct_start;
        winfo[n_valid_w].ct_end   = ct_end;
        winfo[n_valid_w].use_32x2 = (winfo[n_valid_w].w.vec_dot_32x2 != NULL);
        winfo[n_valid_w].use_32x4 = (winfo[n_valid_w].w.vec_dot_32x4 != NULL);
        n_valid_w++;
        prefix_ct[n_valid_w] = prefix_ct[n_valid_w - 1u] + (ct_end - ct_start);
    }

    const uint32_t total_ct = prefix_ct[n_valid_w];
    if (n_valid_w == 0u || total_ct == 0u) {
        return;
    }

    // Unified cross-weight (p, ct) sharding + cyclic per-active-expert remainder rotation:
    // eliminates 6-HVX gate+up tail imbalance (32 tiles -> 5.33/expert vs 6/6/6/6/6/2 previously).
    uint32_t p_a = 0u, p_act = 0u, p_g = 0u, p_g_end = 0u;
    if (!hvx_mmid_cursor_advance_expert(&p_a, &p_act, &p_g, &p_g_end, n_as, matrix_row_counts, total_ct, nth, ith)) {
        return;
    }
    uint32_t c_a = p_a, c_act = p_act, c_g = p_g, c_g_end = p_g_end;
    bool p_active = true;

    const size_t slot_bytes = (mmctx->vtcm_src0_size_per_hvx / n_prefetch) & ~(size_t) 127u;

    // Continuous cross-expert & cross-weight DMA streaming: keep all n_prefetch slabs in flight.
    for (uint32_t d = 0; d < n_prefetch && p_active; ++d) {
        uint32_t p_p = 0u;
        if (n_valid_w == 2u) {
            p_p = (p_g >= prefix_ct[1]) ? 1u : 0u;
        } else {
            while (p_p + 1u < n_valid_w && p_g >= prefix_ct[p_p + 1u]) { ++p_p; }
        }
        const uint32_t p_ct = winfo[p_p].ct_start + (p_g - prefix_ct[p_p]);
        const struct htp_tensor * src_w = winfo[p_p].src_w;
        const struct htp_hvx_routed_weight_layout * wl = &winfo[p_p].w;
        const dma_addr_t src0_row = htp_mm_expert_base(mmctx, winfo[p_p].wi, src_w, p_a, src_w->nb[2]);
        const bool contig_1d = (wl->vtcm_tile_bytes == wl->tile_bytes);
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * slot_bytes, src0_row + p_ct * wl->slab_bytes),
                       contig_1d ? wl->vtcm_slab_bytes : wl->vtcm_tile_bytes,
                       contig_1d ? wl->slab_bytes      : wl->tile_bytes,
                       contig_1d ? wl->slab_bytes      : wl->tile_bytes,
                       contig_1d ? 1u                  : wl->k_tiles);
        if (++p_g >= p_g_end) {
            ++p_a;
            p_active = hvx_mmid_cursor_advance_expert(&p_a, &p_act, &p_g, &p_g_end, n_as, matrix_row_counts, total_ct, nth, ith);
        }
    }

    bool c_active = true;
    while (c_active) {
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
        uint32_t c_p = 0u;
        if (n_valid_w == 2u) {
            c_p = (c_g >= prefix_ct[1]) ? 1u : 0u;
        } else {
            while (c_p + 1u < n_valid_w && c_g >= prefix_ct[c_p + 1u]) { ++c_p; }
        }
        const uint32_t c_ct = winfo[c_p].ct_start + (c_g - prefix_ct[c_p]);
        const struct htp_tensor * restrict dst = winfo[c_p].dst;
        const struct htp_hvx_routed_weight_layout * wl = &winfo[c_p].w;

        int valid_rows = (int) dst->ne[0] - (int) (c_ct * 32);
        valid_rows = MIN(32, MAX(0, valid_rows));

        const uint32_t cne1 = matrix_row_counts[c_a];
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, c_ct);
        uint32_t cid = 0;
        if (winfo[c_p].use_32x4) {
            for (; cid + 3 < cne1; cid += 4) {
                struct mmid_row_mapping r0 = MMID_MATRIX_ROW(c_a, cid + 0);
                struct mmid_row_mapping r1 = MMID_MATRIX_ROW(c_a, cid + 1);
                struct mmid_row_mapping r2 = MMID_MATRIX_ROW(c_a, cid + 2);
                struct mmid_row_mapping r3 = MMID_MATRIX_ROW(c_a, cid + 3);
                const uint32_t ir1_0 = fastmodulo(r0.i1, act->ne[1], &mmctx->mm_div_ne11);
                const uint32_t ir1_1 = fastmodulo(r1.i1, act->ne[1], &mmctx->mm_div_ne11);
                const uint32_t ir1_2 = fastmodulo(r2.i1, act->ne[1], &mmctx->mm_div_ne11);
                const uint32_t ir1_3 = fastmodulo(r3.i1, act->ne[1], &mmctx->mm_div_ne11);
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1_0 + r0.i2 * act->ne[1]) * act_stride);
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1_1 + r1.i2 * act->ne[1]) * act_stride);
                const uint8_t * restrict act_col2 = (const uint8_t *) (act_data + (ir1_2 + r2.i2 * act->ne[1]) * act_stride);
                const uint8_t * restrict act_col3 = (const uint8_t *) (act_data + (ir1_3 + r3.i2 * act->ne[1]) * act_stride);
                float * restrict dst_row0 = (float *) (dst->data + ((size_t) r0.i1 * dst->nb[1] + (size_t) r0.i2 * dst->nb[2]));
                float * restrict dst_row1 = (float *) (dst->data + ((size_t) r1.i1 * dst->nb[1] + (size_t) r1.i2 * dst->nb[2]));
                float * restrict dst_row2 = (float *) (dst->data + ((size_t) r2.i1 * dst->nb[1] + (size_t) r2.i2 * dst->nb[2]));
                float * restrict dst_row3 = (float *) (dst->data + ((size_t) r3.i1 * dst->nb[1] + (size_t) r3.i2 * dst->nb[2]));
                wl->vec_dot_32x4(act->ne[0], &dst_row0[c_ct * 32], &dst_row1[c_ct * 32],
                                 &dst_row2[c_ct * 32], &dst_row3[c_ct * 32], w_tile,
                                 act_col0, act_col1, act_col2, act_col3, valid_rows,
                                 NULL, NULL, NULL, NULL);
            }
            if (mmctx->use_32x4_for_3 && cid + 2 < cne1) {
                float dummy_dst[32] __attribute__((aligned(128)));
                struct mmid_row_mapping r0 = MMID_MATRIX_ROW(c_a, cid);
                struct mmid_row_mapping r1 = MMID_MATRIX_ROW(c_a, cid + 1);
                struct mmid_row_mapping r2 = MMID_MATRIX_ROW(c_a, cid + 2);
                const uint32_t ir1_0 = fastmodulo(r0.i1, act->ne[1], &mmctx->mm_div_ne11);
                const uint32_t ir1_1 = fastmodulo(r1.i1, act->ne[1], &mmctx->mm_div_ne11);
                const uint32_t ir1_2 = fastmodulo(r2.i1, act->ne[1], &mmctx->mm_div_ne11);
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1_0 + r0.i2 * act->ne[1]) * act_stride);
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1_1 + r1.i2 * act->ne[1]) * act_stride);
                const uint8_t * restrict act_col2 = (const uint8_t *) (act_data + (ir1_2 + r2.i2 * act->ne[1]) * act_stride);
                float * restrict dst_row0 = (float *) (dst->data + ((size_t) r0.i1 * dst->nb[1] + (size_t) r0.i2 * dst->nb[2]));
                float * restrict dst_row1 = (float *) (dst->data + ((size_t) r1.i1 * dst->nb[1] + (size_t) r1.i2 * dst->nb[2]));
                float * restrict dst_row2 = (float *) (dst->data + ((size_t) r2.i1 * dst->nb[1] + (size_t) r2.i2 * dst->nb[2]));
                wl->vec_dot_32x4(act->ne[0], &dst_row0[c_ct * 32], &dst_row1[c_ct * 32],
                                 &dst_row2[c_ct * 32], dummy_dst, w_tile,
                                 act_col0, act_col1, act_col2, act_col2, valid_rows,
                                 NULL, NULL, NULL, NULL);
                cid += 3;
            }
        }
        if (winfo[c_p].use_32x2) {
            for (; cid + 1 < cne1; cid += 2) {
                struct mmid_row_mapping r0 = MMID_MATRIX_ROW(c_a, cid);
                struct mmid_row_mapping r1 = MMID_MATRIX_ROW(c_a, cid + 1);
                const uint32_t ir1_0 = fastmodulo(r0.i1, act->ne[1], &mmctx->mm_div_ne11);
                const uint32_t ir1_1 = fastmodulo(r1.i1, act->ne[1], &mmctx->mm_div_ne11);
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1_0 + r0.i2 * act->ne[1]) * act_stride);
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1_1 + r1.i2 * act->ne[1]) * act_stride);
                float * restrict dst_row0 = (float *) (dst->data + (r0.i1 * dst->nb[1] + r0.i2 * dst->nb[2]));
                float * restrict dst_row1 = (float *) (dst->data + (r1.i1 * dst->nb[1] + r1.i2 * dst->nb[2]));
                wl->vec_dot_32x2(act->ne[0], &dst_row0[c_ct * 32], &dst_row1[c_ct * 32], w_tile, act_col0, act_col1, valid_rows, NULL, NULL);
            }
        }
        for (; cid < cne1; ++cid) {
            struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(c_a, cid);
            const int rm1 = row_mapping.i1;
            const int rm2 = row_mapping.i2;

            const uint32_t ir1 = fastmodulo(rm1, act->ne[1], &mmctx->mm_div_ne11);
            const uint8_t * restrict act_col = (const uint8_t *) (act_data + (ir1 + rm2 * act->ne[1]) * act_stride);
            float * restrict dst_row = (float *) (dst->data + (rm1 * dst->nb[1] + rm2 * dst->nb[2]));

            wl->vec_dot(act->ne[0], &dst_row[c_ct * 32], w_tile, act_col, valid_rows, NULL);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, c_ct);

        if (p_active) {
            uint32_t p_p = 0u;
            if (n_valid_w == 2u) {
                p_p = (p_g >= prefix_ct[1]) ? 1u : 0u;
            } else {
                while (p_p + 1u < n_valid_w && p_g >= prefix_ct[p_p + 1u]) { ++p_p; }
            }
            const uint32_t p_ct = winfo[p_p].ct_start + (p_g - prefix_ct[p_p]);
            const struct htp_tensor * p_src_w = winfo[p_p].src_w;
            const struct htp_hvx_routed_weight_layout * p_wl = &winfo[p_p].w;
            const dma_addr_t src0_row = htp_mm_expert_base(mmctx, winfo[p_p].wi, p_src_w, p_a, p_src_w->nb[2]);
            const bool contig_1d = (p_wl->vtcm_tile_bytes == p_wl->tile_bytes);
            dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + p_ct * p_wl->slab_bytes),
                           contig_1d ? p_wl->vtcm_slab_bytes : p_wl->vtcm_tile_bytes,
                           contig_1d ? p_wl->slab_bytes      : p_wl->tile_bytes,
                           contig_1d ? p_wl->slab_bytes      : p_wl->tile_bytes,
                           contig_1d ? 1u                    : p_wl->k_tiles);
            if (++p_g >= p_g_end) {
                ++p_a;
                p_active = hvx_mmid_cursor_advance_expert(&p_a, &p_act, &p_g, &p_g_end, n_as, matrix_row_counts, total_ct, nth, ith);
            }
        }

        if (++c_g >= c_g_end) {
            ++c_a;
            c_active = hvx_mmid_cursor_advance_expert(&c_a, &c_act, &c_g, &c_g_end, n_as, matrix_row_counts, total_ct, nth, ith);
        }
    }
}

// For Q2_K and compact-Q8 types (Q4_0, Q4_1/Q4_K, Q5_K, Q6_K), tiled_vec_dot_* reads compact
// activation structs via scalar memd/memw/memuh into vrmpy(Vub, Rb). VTCM is uncached for scalar
// loads (~30 cyc/load), whereas ctx->q2k_act_cache lives in L1D+L2-cached memory so <=32 KiB
// activations hit L1D at 1 cyc. hex_l2flush evicts any stale clean L1D lines before HVX writes.
static inline bool htp_mm_weight_uses_l1d_act_cache(uint32_t wtype) {
    return wtype == HTP_TYPE_Q2_K || htp_mm_weight_uses_compact_q8((int) wtype);
}

static inline uint8_t * htp_mm_select_q2k_act_buf(
        struct htp_context * ctx, uint32_t wtype, uint8_t * vtcm_fallback, size_t act_bytes) {
    if (htp_mm_weight_uses_l1d_act_cache(wtype) && ctx && ctx->q2k_act_cache &&
        act_bytes > 0u && act_bytes <= ctx->q2k_act_cache_size) {
        hex_l2flush(ctx->q2k_act_cache, act_bytes);
        return ctx->q2k_act_cache;
    }
    return vtcm_fallback;
}

static inline size_t htp_mm_hvx_q2k_act_bytes(uint32_t m_rows, size_t act_stride) {
    return (size_t) m_rows * act_stride;
}

static int hvx_mm_init_tiled_vec_dot(struct htp_mm_context * mmctx, enum htp_data_type type) {
    const struct htp_mm_kernel_params * kparams =
        (mmctx->octx != NULL) ? (const struct htp_mm_kernel_params *) mmctx->octx->kernel_params : NULL;
    const bool enable_32x4 = !(kparams && kparams->disable_vec_dot_32x4);
    mmctx->vec_dot_32x4   = NULL;
    mmctx->use_32x4_for_3 = false;
    switch (type) {
        case HTP_TYPE_Q4_0:
            mmctx->type           = "q4_0_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_q4_0_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_q4_0_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_q4_0_32x4 : NULL;
            mmctx->use_32x4_for_3 = enable_32x4;
            return 0;
        case HTP_TYPE_Q4_1:
        case HTP_TYPE_Q4_K:
            mmctx->type           = "q4_1_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_q4_1_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_q4_1_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_q4_1_32x4 : NULL;
            mmctx->use_32x4_for_3 = enable_32x4;
            return 0;
        case HTP_TYPE_Q8_0:
            mmctx->type           = "q8_0_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_q8_0_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_q8_0_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_q8_0_32x4 : NULL;
            mmctx->use_32x4_for_3 = false;
            return 0;
        case HTP_TYPE_Q5_0:
            mmctx->type           = "q5_0_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_q5_0_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_q5_0_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_q5_0_32x4 : NULL;
            mmctx->use_32x4_for_3 = enable_32x4;
            return 0;
        case HTP_TYPE_Q5_1:
        case HTP_TYPE_Q5_K:
            mmctx->type           = "q5_k_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_q5_k_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_q5_k_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_q5_k_32x4 : NULL;
            mmctx->use_32x4_for_3 = enable_32x4;
            return 0;
        case HTP_TYPE_Q6_K:
            mmctx->type           = "q6_k_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_q6_k_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_q6_k_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_q6_k_32x4 : NULL;
            mmctx->use_32x4_for_3 = enable_32x4;
            return 0;
        case HTP_TYPE_Q3_K:
            mmctx->type         = "q3_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q3_k_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q3_k_32x2;
            mmctx->vec_dot_32x4 = enable_32x4 ? tiled_vec_dot_q3_k_32x4 : NULL;
            return 0;
        case HTP_TYPE_Q2_K:
            mmctx->type           = "q2_k_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_q2_k_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_q2_k_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_q2_k_32x4 : NULL;
            mmctx->use_32x4_for_3 = enable_32x4;
            return 0;
        case HTP_TYPE_IQ3_XXS:
            mmctx->type           = "iq3_xxs_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_iq3_xxs_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_iq3_xxs_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_iq3_xxs_32x4 : NULL;
            mmctx->use_32x4_for_3 = enable_32x4;
            return 0;
        case HTP_TYPE_Q2_0:
            mmctx->type         = "q2_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q2_0_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q2_0_32x2;
            return 0;
        case HTP_TYPE_IQ2_NL:
            mmctx->type           = "iq2nl_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_iq2_nl_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_iq2_nl_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_iq2_nl_32x4 : NULL;
            mmctx->use_32x4_for_3 = enable_32x4;
            return 0;
        case HTP_TYPE_IQ3_NL:
            mmctx->type           = "iq3nl_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_iq3_nl_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_iq3_nl_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_iq3_nl_32x4 : NULL;
            mmctx->use_32x4_for_3 = enable_32x4;
            return 0;
        case HTP_TYPE_IQ2_NL_G16:
            mmctx->type           = "iq2nlg16_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_iq2_nl_g16_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_iq2_nl_g16_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_iq2_nl_g16_32x4 : NULL;
            mmctx->use_32x4_for_3 = enable_32x4;
            return 0;
        case HTP_TYPE_IQ3_NL_G16:
            mmctx->type           = "iq3nlg16_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_iq3_nl_g16_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_iq3_nl_g16_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_iq3_nl_g16_32x4 : NULL;
            mmctx->use_32x4_for_3 = enable_32x4;
            return 0;
        case HTP_TYPE_IQ5_NL_G16:
            mmctx->type           = "iq5nlg16_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_iq5_nl_g16_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_iq5_nl_g16_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_iq5_nl_g16_32x4 : NULL;
            mmctx->use_32x4_for_3 = enable_32x4;
            return 0;
        case HTP_TYPE_IQ4_NL:
            mmctx->type           = "iq4nl_tiled-f32";
            mmctx->vec_dot_32x1   = tiled_vec_dot_iq4nl_32x1;
            mmctx->vec_dot_32x2   = tiled_vec_dot_iq4nl_32x2;
            mmctx->vec_dot_32x4   = enable_32x4 ? tiled_vec_dot_iq4nl_32x4 : NULL;
            mmctx->use_32x4_for_3 = enable_32x4;
            return 0;
        case HTP_TYPE_MXFP4:
            mmctx->type         = "mxfp4_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_mxfp4_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_mxfp4_32x2;
            return 0;
        case HTP_TYPE_Q1_0:
            mmctx->type         = "q1_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q1_0_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q1_0_32x2;
            return 0;
        case HTP_TYPE_F16:
            mmctx->type         = "f16_tiled-f16";
            mmctx->vec_dot_32x1 = tiled_vec_dot_f16_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_f16_32x2;
            return 0;
        default:
            return -1;
    }
}

// 1-row F32 weight dot-product + fast sigmoid (e.g. ffn_gate_inp_shexp [K,1] @ cur [K,M] -> [1,M]).
// Marked noinline to prevent HVX register spill into caller pipelines and ensure 0 cur_qf32 on <v81.
static __attribute__((noinline)) void hvx_mm_sigmoid_1row_f32(
        float * restrict dst,
        uint32_t dst_stride_elms,
        const float * restrict vtcm_w,
        const float * restrict vtcm_act,
        uint32_t act_stride_elms,
        uint32_t k,
        uint32_t n_rows) {
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    float dots[32] __attribute__((aligned(128)));

    for (uint32_t r0 = 0; r0 < n_rows; r0 += 32u) {
        const uint32_t cnt = MIN(32u, n_rows - r0);
        for (uint32_t j = 0; j < cnt; ++j) {
            flat_vec_dot_f32_f32_aa_1x1(k, &dots[j], vtcm_w, vtcm_act + (size_t) (r0 + j) * act_stride_elms);
        }
        for (uint32_t j = cnt; j < 32u; ++j) {
            dots[j] = 0.0f;
        }
        const HVX_Vector v_in  = *(const HVX_Vector *) dots;
        const HVX_Vector v_sig = hvx_vec_fast_sigmoid_f32_guard(v_in, v_one, v_max_exp, v_min_exp);
        *(HVX_Vector *) dots = v_sig;
        for (uint32_t j = 0; j < cnt; ++j) {
            dst[(size_t) (r0 + j) * dst_stride_elms] = dots[j];
        }
    }
}

struct hvx_mm_sigmoid_1row_mt_ctx {
    const float * vtcm_w;
    uint8_t     * vtcm_act_base;
    float       * dst_ptr;
    dma_addr_t    act_data;
    size_t        row_bytes;
    size_t        row_stride_bytes;
    size_t        act_nb1;
    uint32_t      act_stride_elms;
    uint32_t      dst_stride_elms;
    uint32_t      k;
    uint32_t      act_nrows;
    uint32_t      strip_rows;
    size_t        slot_bytes;
};

static void hvx_mm_sigmoid_1row_mt_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    const struct hvx_mm_sigmoid_1row_mt_ctx * st = (const struct hvx_mm_sigmoid_1row_mt_ctx *) data;
    const uint32_t r_start = (uint32_t) (((uint64_t) i * st->act_nrows) / n);
    const uint32_t r_end   = (uint32_t) (((uint64_t) (i + 1u) * st->act_nrows) / n);
    if (r_start >= r_end) {
        return;
    }

    dma_queue * dma = th->dma_q;
    uint8_t * const slots[2] = {
        st->vtcm_act_base + (size_t) i * 2u * st->slot_bytes,
        st->vtcm_act_base + ((size_t) i * 2u + 1u) * st->slot_bytes,
    };

    const uint32_t strip_rows = st->strip_rows;
    uint32_t cur_r   = r_start;
    uint32_t cur_cnt = MIN(strip_rows, r_end - cur_r);
    uint32_t cur_buf = 0u;

    dma_queue_push(dma, dma_make_data(slots[0], st->act_data + (uint64_t) cur_r * st->act_nb1),
                   st->row_stride_bytes, st->act_nb1, st->row_bytes, cur_cnt);

    while (cur_r < r_end) {
        const uint32_t next_r   = cur_r + cur_cnt;
        const uint32_t next_buf = cur_buf ^ 1u;
        uint32_t next_cnt = 0u;
        if (next_r < r_end) {
            next_cnt = MIN(strip_rows, r_end - next_r);
            dma_queue_push(dma, dma_make_data(slots[next_buf], st->act_data + (uint64_t) next_r * st->act_nb1),
                           st->row_stride_bytes, st->act_nb1, st->row_bytes, next_cnt);
        }

        dma_queue_pop(dma);

        hvx_mm_sigmoid_1row_f32(st->dst_ptr + (size_t) cur_r * st->dst_stride_elms,
                                st->dst_stride_elms,
                                st->vtcm_w,
                                (const float *) slots[cur_buf],
                                st->act_stride_elms,
                                st->k,
                                cur_cnt);

        cur_r   = next_r;
        cur_cnt = next_cnt;
        cur_buf = next_buf;
    }
}

static __attribute__((noinline)) void hvx_mm_apply_sigmoid_inplace_f32(
        float * restrict dst,
        uint32_t ne0,
        uint32_t n_rows,
        uint32_t dst_stride_elms) {
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    float tmp[32] __attribute__((aligned(128)));

    for (uint32_t r = 0; r < n_rows; ++r) {
        float * row = dst + (size_t) r * dst_stride_elms;
        uint32_t c = 0;
        for (; c + 32u <= ne0; c += 32u) {
            const HVX_Vector v = hvx_vmemu(row + c);
            hvx_vmemu(row + c) = hvx_vec_fast_sigmoid_f32_guard(v, v_one, v_max_exp, v_min_exp);
        }
        if (c < ne0) {
            const uint32_t rem = ne0 - c;
            memcpy(tmp, row + c, rem * sizeof(float));
            memset(tmp + rem, 0, (32u - rem) * sizeof(float));
            *(HVX_Vector *) tmp = hvx_vec_fast_sigmoid_f32_guard(*(const HVX_Vector *) tmp, v_one, v_max_exp, v_min_exp);
            memcpy(row + c, tmp, rem * sizeof(float));
        }
    }
}

static int hvx_mm_2d_hc_pre_f32(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams);

static int hvx_mm_matmul(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams_pre = (const struct htp_mm_kernel_params *) octx->kernel_params;
    if (kparams_pre->kernel_type == HTP_MM_KERNEL_HVX_2D_HC_PRE) {
        return hvx_mm_2d_hc_pre_f32(octx, kparams_pre);
    }

    htp_matmul_tensors_preamble;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx = octx;
    mmctx->act = act;
    const bool is_swiglu_mm = (octx->op == HTP_OP_MUL_MAT && octx->op_params[15] == HTP_MM_VARIANT_SWIGLU_MM);
    const bool is_sigmoid   = (octx->op == HTP_OP_MUL_MAT && octx->op_params[15] == HTP_MM_VARIANT_SIGMOID);
    if (octx->op_params[15] == HTP_MM_VARIANT_GELU) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const struct htp_tensor * restrict act_up = is_swiglu_mm ? octx->src[3] : NULL;
    mmctx->act_up = act_up;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const uint32_t src0_nrows = ne01;
    const uint32_t act_nrows  = ne11 * ne12 * ne13;
    mmctx->act_nrows = act_nrows;

    // Fast path for 1-row F32 MUL_MAT + SIGMOID (shared_gate = sigmoid(ffn_gate_inp_shexp @ cur)):
    // zero work_queue_run overhead, single VTCM DMA of weight (8 KiB) + act (m * 8 KiB).
    if (is_sigmoid && src0_nrows == 1u && kparams->kernel_type == HTP_MM_KERNEL_HVX_F32_F32_VTCM &&
        src0->type == HTP_TYPE_F32 && act->type == HTP_TYPE_F32 && dst->type == HTP_TYPE_F32 &&
        !src2 && ne02 == 1u && ne03 == 1u && ne12 == 1u && ne13 == 1u && octx->ctx->mdev.count <= 1u) {
        const size_t row_bytes        = (size_t) ne10 * sizeof(float);
        const size_t row_stride_bytes = hex_round_up(row_bytes, 128);
        const size_t w_bytes          = row_stride_bytes;
        const size_t need_act_max     = (size_t) act_nrows * row_stride_bytes;
        if (w_bytes + row_stride_bytes <= octx->ctx->vtcm_size) {
            uint8_t * const base   = (uint8_t *) octx->ctx->vtcm_base;
            float   * const vtcm_w = (float *) base;
            float   * const vtcm_a = (float *) (base + w_bytes);
            const uint32_t max_chunk = (uint32_t) ((octx->ctx->vtcm_size - w_bytes) / row_stride_bytes);
            const uint32_t chunk_rows = MIN(act_nrows, max_chunk);
            dma_queue * dma0 = octx->ctx->dma[0];

            const uint32_t act_stride_elms = (uint32_t) (row_stride_bytes / sizeof(float));
            const uint32_t dst_stride_elms = (uint32_t) (dst->nb[1] / sizeof(float));
            float * const dst_ptr          = (float *) (uintptr_t) dst->data;

            // Prefill multi-threaded ping-pong DMA streaming: saturates all HVX DMA channels
            // and overlaps dot+sigmoid with DDR reads (0-ULP identical to single-threaded path).
            if (act_nrows >= 16u && octx->n_hvx > 1u) {
                const uint32_t n_workers = MIN((uint32_t) octx->n_hvx, (act_nrows + 7u) / 8u);
                const size_t   avail_rows = (octx->ctx->vtcm_size - w_bytes) / row_stride_bytes;
                uint32_t       strip_rows = (act_nrows >= n_workers * 16u) ? 8u : 4u;
                while (strip_rows > 1u && (size_t) n_workers * 2u * strip_rows > avail_rows) {
                    strip_rows >>= 1u;
                }
                if (n_workers > 1u && (size_t) n_workers * 2u * strip_rows <= avail_rows) {
                    dma_queue_push(dma0, dma_make_data(vtcm_w, src0->data), row_stride_bytes, src0->nb[1], row_bytes, 1u);
                    dma_queue_pop(dma0);

                    struct hvx_mm_sigmoid_1row_mt_ctx st = {
                        .vtcm_w           = vtcm_w,
                        .vtcm_act_base    = base + w_bytes,
                        .dst_ptr          = dst_ptr,
                        .act_data         = act->data,
                        .row_bytes        = row_bytes,
                        .row_stride_bytes = row_stride_bytes,
                        .act_nb1          = act->nb[1],
                        .act_stride_elms  = act_stride_elms,
                        .dst_stride_elms  = dst_stride_elms,
                        .k                = ne10,
                        .act_nrows        = act_nrows,
                        .strip_rows       = strip_rows,
                        .slot_bytes       = (size_t) strip_rows * row_stride_bytes,
                    };

                    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
                    work_queue_run(octx->ctx->hvx_queue, hvx_mm_sigmoid_1row_mt_worker_fn, &st, n_workers);
                    return HTP_STATUS_OK;
                }
            }

            if (act_nrows <= chunk_rows) {
                // Single-burst DMA: pipeline weight + activation fetch before waiting.
                dma_queue_push(dma0, dma_make_data(vtcm_w, src0->data), row_stride_bytes, src0->nb[1], row_bytes, 1u);
                if (act->nb[1] == row_bytes && row_stride_bytes == row_bytes && need_act_max <= octx->ctx->vtcm_size - w_bytes) {
                    dma_queue_push(dma0, dma_make_data(vtcm_a, act->data),
                                   act_nrows * row_bytes, act_nrows * row_bytes, act_nrows * row_bytes, 1u);
                } else {
                    dma_queue_push(dma0, dma_make_data(vtcm_a, act->data),
                                   row_stride_bytes, act->nb[1], row_bytes, act_nrows);
                }
                dma_queue_pop(dma0);
                dma_queue_pop(dma0);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
                hvx_mm_sigmoid_1row_f32(dst_ptr, dst_stride_elms, vtcm_w, vtcm_a, act_stride_elms, ne10, act_nrows);
                return HTP_STATUS_OK;
            }

            dma_queue_push(dma0, dma_make_data(vtcm_w, src0->data), row_stride_bytes, src0->nb[1], row_bytes, 1u);
            dma_queue_pop(dma0);

            htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
            for (uint32_t m0 = 0; m0 < act_nrows; m0 += chunk_rows) {
                const uint32_t cur_m = MIN(act_nrows - m0, chunk_rows);
                if (act->nb[1] == row_bytes && row_stride_bytes == row_bytes && need_act_max <= octx->ctx->vtcm_size - w_bytes) {
                    dma_queue_push(dma0, dma_make_data(vtcm_a, act->data + (uint64_t) m0 * act->nb[1]),
                                   cur_m * row_bytes, cur_m * row_bytes, cur_m * row_bytes, 1u);
                } else {
                    dma_queue_push(dma0, dma_make_data(vtcm_a, act->data + (uint64_t) m0 * act->nb[1]),
                                   row_stride_bytes, act->nb[1], row_bytes, cur_m);
                }
                dma_queue_pop(dma0);
                hvx_mm_sigmoid_1row_f32(dst_ptr + (size_t) m0 * dst_stride_elms, dst_stride_elms,
                                        vtcm_w, vtcm_a, act_stride_elms, ne10, cur_m);
            }
            return HTP_STATUS_OK;
        }
    }

    uint32_t src0_row_start = 0;
    uint32_t src0_row_end   = src0_nrows;

    if (octx->ctx->mdev.count > 1) {
        const bool can_split = htp_tensor_can_row_partition(dst, sizeof(float));
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, can_split ? 32 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        src0_row_start = range.start;
        src0_row_end   = range.start + range.count;
    }

    if (src0_row_start >= src0_row_end) {
        return HTP_STATUS_OK;
    }

    const uint32_t nrows = src0_row_end - src0_row_start;
    mmctx->src0_row_start = src0_row_start;
    mmctx->src0_row_end   = src0_row_end;

    const bool is_tiled = htp_tensor_is_tiled(src0);

    // Compute src0_nrows_per_hvx
    mmctx->src0_nrows_per_hvx = fastdiv(nrows + octx->n_hvx - 1, &octx->n_hvx_div);
    if (is_tiled) {
        mmctx->src0_nrows_per_hvx = hex_round_up(mmctx->src0_nrows_per_hvx, 32);
    } else if (kparams->kernel_type == HTP_MM_KERNEL_HVX_F32_F32_VTCM && act_nrows == 1u && kparams->n_prefetch >= 4u) {
        mmctx->src0_nrows_per_hvx = hex_round_up(mmctx->src0_nrows_per_hvx, 4);
    } else {
        mmctx->src0_nrows_per_hvx += (mmctx->src0_nrows_per_hvx & 1); // round up to even
    }

    const size_t src0_row_size = nb01;
    const size_t dst_row_size  = nb1;
    size_t       act_row_size  = nb11;

    const size_t src0_row_size_padded = hex_round_up(src0_row_size, 128);

    work_queue_func_t quant_task_func;
    work_queue_func_t matmul_job_func;
    uint32_t n_quant_tasks = 1;
    const bool is_batched = (ne12 > 1 || ne13 > 1 || ne02 > 1 || ne03 > 1);
    if (is_batched) {
        matmul_job_func = is_tiled ? hvx_mm_4d_tiled : hvx_mm_4d_flat;
    } else if (act_nrows > 1) {
        matmul_job_func = is_tiled ? hvx_mm_2d_tiled : hvx_mm_2d_flat;
    } else {
        matmul_job_func = is_tiled ? hvx_mv_2d_tiled : hvx_mv_2d_flat;
    }

    bool need_quant = true;

    switch (kparams->kernel_type) {
        case HTP_MM_KERNEL_HVX_F16_F16_VTCM:
            quant_task_func        = (act->type == HTP_TYPE_F32) ? quantize_f32_f16 : quantize_f16_f16;
            need_quant             = (act->type == HTP_TYPE_F32);
            mmctx->type            = (act->type == HTP_TYPE_F32) ? "f32-f16" : "f16-f16";
            mmctx->vec_dot_1x1     = flat_vec_dot_f16_f16_aa_1x1;
            mmctx->vec_dot_2x1     = flat_vec_dot_f16_f16_aa_2x1;
            mmctx->vec_dot_2x2     = flat_vec_dot_f16_f16_aa_2x2;
            act_row_size           = kparams->act_row_size;
            break;

        case HTP_MM_KERNEL_HVX_F32_F32_VTCM:
            quant_task_func        = NULL;
            need_quant             = false;
            mmctx->type            = "f32-f32";
            mmctx->vec_dot_1x1     = flat_vec_dot_f32_f32_aa_1x1;
            mmctx->vec_dot_2x1     = flat_vec_dot_f32_f32_aa_2x1;
            mmctx->vec_dot_4x1     = flat_vec_dot_f32_f32_aa_4x1;
            mmctx->vec_dot_2x2     = flat_vec_dot_f32_f32_aa_2x2;
            act_row_size           = kparams->act_row_size;
            break;

        case HTP_MM_KERNEL_HVX_BF16_F32_VTCM:
            quant_task_func        = NULL;
            need_quant             = false;
            mmctx->type            = "bf16-f32";
            mmctx->vec_dot_1x1     = flat_vec_dot_bf16_f32_aa_1x1;
            mmctx->vec_dot_2x1     = flat_vec_dot_bf16_f32_aa_2x1;
            mmctx->vec_dot_2x2     = flat_vec_dot_bf16_f32_aa_2x2;
            act_row_size           = kparams->act_row_size;
            break;

        case HTP_MM_KERNEL_HVX_QUANT_BLOCK:
        case HTP_MM_KERNEL_HVX_QUANT_ROW:
        default: {
            if (src0->type != HTP_TYPE_F16 && act->type != HTP_TYPE_F32) {
                return HTP_STATUS_NO_SUPPORT;
            }
            if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type) != 0) {
                return HTP_STATUS_NO_SUPPORT;
            }

            const uint32_t qk = HTP_MM_ACT_BLOCK_K;
            const uint32_t nb = (ne10 + qk - 1) / qk;
            const uint32_t total_nb = act_nrows * nb;

            if (act_nrows < octx->n_hvx && !is_batched) {
                n_quant_tasks = MIN(total_nb, octx->n_hvx);
                quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
                for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
                    uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
                    uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
                    mmctx->quant_ib_first[ith] = ib_first;
                    mmctx->quant_ib_last[ith]  = ib_last;
                    mmctx->quant_r[ith]        = ib_first / nb;
                    mmctx->quant_c[ith]        = ib_first % nb;
                }
            } else {
                n_quant_tasks = MIN(act_nrows, octx->n_hvx);
                quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
            }
            act_row_size = kparams->act_row_size;
            break;
        }
    }

    const uint32_t m_chunk = (kparams->m_chunk > 0 && (uint32_t) kparams->m_chunk < act_nrows)
                           ? (uint32_t) kparams->m_chunk : act_nrows;
    const uint32_t m_layout_rows = m_chunk;

    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build(&L, kparams->kernel_type, src0->type, ne10, m_layout_rows, octx->n_hvx,
                                 dst_row_size, src0_row_size, act_row_size, src2 ? src2->nb[1] : 0, kparams->n_prefetch, false, false);

    if (kparams->kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM ||
        kparams->kernel_type == HTP_MM_KERNEL_HVX_F32_F32_VTCM ||
        kparams->kernel_type == HTP_MM_KERNEL_HVX_BF16_F32_VTCM ||
        kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW ||
        kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) {
        mmctx->vtcm_act_size_per_hvx = L.act_bytes;
    } else {
        mmctx->vtcm_act_size_per_hvx = fastdiv(L.act_bytes, &octx->n_hvx_div);
    }

    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    size_t vtcm_size = L.total_bytes;
    if (act_up) {
        const size_t stage_bytes = htp_mm_hvx_swiglu_stage_bytes(ne10, m_layout_rows, octx->n_hvx);
        vtcm_size = L.off_act + L.act_bytes + hex_smax(L.src0_bytes, stage_bytes);
    }

    FARF(HIGH, "matmul-%s%s : src0-vtcm-size %zu act-vtcm-size %zu dst-vtcm-size %zu (%zu)\n", mmctx->type,
         act_up ? "+swiglu" : "", L.src0_bytes, L.act_bytes, L.dst_bytes, vtcm_size);

    FARF(HIGH, "matmul-%s : %ux%ux%ux%u * %ux%ux%ux%u-> %ux%ux%ux%u (0x%p, 0x%p, 0x%p)\n", mmctx->type, src0->ne[0],
         src0->ne[1], src0->ne[2], src0->ne[3], act->ne[0], act->ne[1], act->ne[2], act->ne[3], dst->ne[0],
         dst->ne[1], dst->ne[2], dst->ne[3], src0->data, act->data, dst->data);

    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-%s : current VTCM reservation %zu is too small, needed %zu\n", mmctx->type,
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_src0_stride = src0_row_size_padded;
    mmctx->vtcm_act_stride  = (src0->type == HTP_TYPE_Q2_K)
        ? htp_mm_q8_1_s16_compact_row_size(ne10)
        : (htp_mm_weight_uses_compact_q8(src0->type) ? htp_mm_q8_compact_b128_row_size(ne10) : act_row_size);
    mmctx->vtcm_act      = htp_mm_select_q2k_act_buf(
        octx->ctx, src0->type, VTCM_LAYOUT_PTR(uint8_t, base, L.off_act),
        htp_mm_hvx_q2k_act_bytes(m_layout_rows, mmctx->vtcm_act_stride));
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_bias     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_bias);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);
    if (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK || kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW) {
        mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(ne10);
    } else if (kparams->kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM) {
        mmctx->vtcm_act_raw_stride = hex_round_up(ne10 * sizeof(float), 128);
    } else {
        mmctx->vtcm_act_raw_stride = 0;
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    if (act_up && kparams->m_chunk > 0 && (uint32_t) kparams->m_chunk < act_nrows) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (kparams->m_chunk > 0 && (uint32_t) kparams->m_chunk < act_nrows) {
        for (uint32_t m_start = 0; m_start < act_nrows; m_start += m_chunk) {
            const uint32_t cur_m_rows = MIN(act_nrows - m_start, m_chunk);
            mmctx->cur_m_start = m_start;
            mmctx->cur_m_rows  = cur_m_rows;

            if (need_quant) {
                if (htp_mm_weight_uses_l1d_act_cache(src0->type) && m_start > 0 && mmctx->vtcm_act == octx->ctx->q2k_act_cache) {
                    hex_l2flush(mmctx->vtcm_act, htp_mm_hvx_q2k_act_bytes(cur_m_rows, mmctx->vtcm_act_stride));
                }
                hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, m_start, cur_m_rows);

                const uint32_t qk = HTP_MM_ACT_BLOCK_K;
                const uint32_t nb = (ne10 + qk - 1) / qk;
                const uint32_t total_nb = cur_m_rows * nb;
                uint32_t quant_tasks;
                work_queue_func_t q_func;
                if (cur_m_rows < octx->n_hvx && (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK || kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW)) {
                    quant_tasks = MIN(total_nb, octx->n_hvx);
                    q_func = htp_mm_act_quant_block_func(src0->type, act->type);
                    for (uint32_t ith = 0; ith < quant_tasks; ++ith) {
                        uint32_t ib_first = (total_nb * ith) / quant_tasks;
                        uint32_t ib_last  = (total_nb * (ith + 1)) / quant_tasks;
                        mmctx->quant_ib_first[ith] = ib_first;
                        mmctx->quant_ib_last[ith]  = ib_last;
                        mmctx->quant_r[ith]        = ib_first / nb;
                        mmctx->quant_c[ith]        = ib_first % nb;
                    }
                } else {
                    quant_tasks = MIN(cur_m_rows, octx->n_hvx);
                    q_func = quant_task_func;
                    mmctx->n_quant_rows_per_hvx = (cur_m_rows + quant_tasks - 1) / quant_tasks;
                }
                mmctx->n_quant_tasks = quant_tasks;
                work_queue_run(octx->ctx->hvx_queue, q_func, mmctx, quant_tasks);
            } else {
                hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act, mmctx->vtcm_act_stride, m_start, cur_m_rows);
            }

            work_queue_run(octx->ctx->hvx_queue, matmul_job_func, mmctx, octx->n_hvx);
        }
    } else {
        mmctx->cur_m_start = 0;
        mmctx->cur_m_rows  = act_nrows;

        if (need_quant) {
            mmctx->n_quant_rows_per_hvx = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
            mmctx->n_quant_tasks = n_quant_tasks;
            if (act_up) {
                if (act_nrows >= octx->n_hvx) {
                    mmctx->swiglu_slots_per_hvx = (mmctx->n_quant_rows_per_hvx >= 2u) ? 2u : 1u;
                    work_queue_run(octx->ctx->hvx_queue, hvx_mm_swiglu_quant_row_task, mmctx, n_quant_tasks);
                } else {
                    const size_t act_raw_sz = hex_round_up((size_t) mmctx->vtcm_act_raw_stride * act_nrows, 128);
                    mmctx->vtcm_act_raw_up  = mmctx->vtcm_act_raw + act_raw_sz;
                    hvx_mm_transfer_act_dma(octx, kparams, act,    mmctx->vtcm_act_raw,    mmctx->vtcm_act_raw_stride, 0, act_nrows);
                    hvx_mm_transfer_act_dma(octx, kparams, act_up, mmctx->vtcm_act_raw_up, mmctx->vtcm_act_raw_stride, 0, act_nrows);
                    work_queue_run(octx->ctx->hvx_queue, hvx_mm_swiglu_vtcm_task, mmctx, octx->n_hvx);
                    work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);
                }
            } else {
                hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
                work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);
            }
        } else {
            hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act, mmctx->vtcm_act_stride, 0, act_nrows);
        }

        work_queue_run(octx->ctx->hvx_queue, matmul_job_func, mmctx, octx->n_hvx);
    }

    if (is_sigmoid && dst->type == HTP_TYPE_F32 && !is_batched) {
        hvx_mm_apply_sigmoid_inplace_f32((float *) (uintptr_t) dst->data + src0_row_start,
                                         nrows, act_nrows, (uint32_t) (dst->nb[1] / sizeof(float)));
    }

    return HTP_STATUS_OK;
}

static void dequantize_tiled_worker_loop(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    tiled_dequantize_state_t * state = (tiled_dequantize_state_t *) data;
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
    for (unsigned int task_id = i; task_id < (unsigned int) state->n_tasks; task_id += n) {
        int start = task_id * state->n_tiles_per_task;
        int end   = hex_smin(start + state->n_tiles_per_task, state->n_tot_tiles);
        state->task_fn(state, start, end);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
}

static void transfer_output_chunk_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void *data) {
    output_transfer_task_state_t *st = (output_transfer_task_state_t *) data;

    struct htp_thread_trace * tr = th->trace;

    int start_chunk_idx = i * st->n_chunks_per_task;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, start_chunk_idx);

    for (unsigned int task_id = i; task_id < (unsigned int)st->n_tasks; task_id += n) {
        int    chunk_idx  = task_id * st->n_chunks_per_task;
        size_t chunk_size = hex_smin(st->n_tot_chunks - chunk_idx, st->n_chunks_per_task);

        float        *dst      = st->dst      + chunk_idx * st->dst_stride;
        const float  *src2     = st->src2     ? (st->src2     + chunk_idx * st->src2_stride) : NULL;
        if (st->apply_gelu) {
            transfer_output_chunk_fp16_to_fp32_col_chunk_gelu(dst, src2, st->vtcm_src, chunk_idx, chunk_size, st->n_cols, st->n_cols, st->dst_stride, st->src2_stride, st->dst_cols);
        } else {
            transfer_output_chunk_fp16_to_fp32(dst, src2, st->vtcm_src, chunk_idx, chunk_size, st->n_cols, st->dst_stride, st->src2_stride, st->dst_cols);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, start_chunk_idx);
}

typedef struct {
    __fp16                        * dst;
    dma_addr_t                      act_dma_addr;
    float                         * vtcm_f32_act;
    uint32_t                        n_tasks;
    uint32_t                        n_tot_chunks;
    uint32_t                        n_chunks_per_task;
    uint32_t                        k_block;
    uint32_t                        k_stride;
    uint32_t                        k_valid;
    size_t                          vtcm_f32_act_bytes_per_hvx;
    uint32_t                        dma_step_rows;
    uint32_t                        dma_step_rows_shift;
    uint32_t                        act_elem_size;  // 4=F32 src1, 2=F16 src1
} activation_transfer_task_state_t;

typedef struct {
    __fp16                        * dst;
    dma_addr_t                      act_dma_addr;
    float                         * vtcm_f32_act;
    uint32_t                        n_rows;
    uint32_t                        k_block;
    uint32_t                        k_stride;
    uint32_t                        k_valid;
    uint32_t                        n_col_chunks;
    struct fastdiv_values           n_hvx_div;
    size_t                          vtcm_f32_act_bytes;
    uint32_t                        dma_step_rows;
    uint32_t                        dma_step_rows_shift;
} activation_transfer_col_chunk_state_t;

static void transfer_activation_chunk_fp32_to_fp16_dma_pipelined_col_chunk(
        dma_queue *dma_q,
        __fp16 *restrict vtcm_dst,
        dma_addr_t act_dma_addr,
        uint32_t n_rows,
        uint32_t k_block,
        uint32_t k_stride,
        uint32_t k_chunk_valid,
        uint32_t c_first,
        uint32_t c_len,
        float *thread_f32_act,
        struct htp_thread_trace *tr,
        uint32_t dma_step_rows,
        uint32_t dma_step_rows_shift) {

    const uint32_t R = dma_step_rows;
    const uint32_t n_rows_padded = hex_align_up(n_rows, HTP_MM_HMX_TILE_N_ROWS);

    const uint32_t n_steps = n_rows_padded >> dma_step_rows_shift;

    // Push step 0
    if (n_steps > 0 && n_rows > 0) {
        uint32_t nrows_to_fetch = hex_smin(n_rows, R);
        dma_queue_push(dma_q, dma_make_data(thread_f32_act, act_dma_addr + (size_t) c_first * sizeof(float)),
                       c_len * sizeof(float), k_stride * sizeof(float), k_chunk_valid * sizeof(float), nrows_to_fetch);
    }
    // Push step 1
    if (n_steps > 1) {
        uint32_t next_r = R * 1;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            float *next_buf = thread_f32_act + 1 * R * c_len;
            dma_queue_push(dma_q, dma_make_data(next_buf, act_dma_addr + ((size_t) next_r * k_stride + c_first) * sizeof(float)),
                           c_len * sizeof(float), k_stride * sizeof(float), k_chunk_valid * sizeof(float), nrows_to_fetch);
        }
    }
    for (uint32_t s = 0; s < n_steps; ++s) {
        uint32_t r = s << dma_step_rows_shift;
        float *curr_buf = thread_f32_act;

        if (r < n_rows) {
            curr_buf = (float *) dma_queue_pop(dma_q).dst;
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, r);
        for (uint32_t p = 0; p < (R >> 1); ++p) {
            uint32_t row_idx = r + (p << 1);
            float *pair_buf = curr_buf + (p << 1) * c_len;
            bool r0_valid = ((row_idx + 0) < n_rows);
            bool r1_valid = ((row_idx + 1) < n_rows);

            transfer_activation_row_pair_fp32_to_fp16_col_chunk(
                vtcm_dst, pair_buf, pair_buf + c_len, row_idx, k_block, c_first, c_len, k_chunk_valid, r0_valid, r1_valid
            );
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, r);

        // Push step s + 2
        uint32_t next_s = s + 2;
        uint32_t next_r = next_s << dma_step_rows_shift;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            dma_queue_push(dma_q, dma_make_data(curr_buf, act_dma_addr + ((size_t) next_r * k_stride + c_first) * sizeof(float)),
                           c_len * sizeof(float), k_stride * sizeof(float), k_chunk_valid * sizeof(float), nrows_to_fetch);
        }
    }
}

static void transfer_activation_chunk_col_chunk_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void *data) {
    activation_transfer_col_chunk_state_t *st = (activation_transfer_col_chunk_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    uint32_t n_blocks = st->k_block / 32;
    uint32_t b_first = fastdiv(n_blocks * i, &st->n_hvx_div);
    uint32_t b_last  = fastdiv(n_blocks * (i + 1), &st->n_hvx_div);
    uint32_t c_first = b_first * 32;
    uint32_t c_last   = b_last * 32;
    uint32_t c_len    = c_last - c_first;

    if (c_len == 0) {
        return;
    }

    uint32_t k_chunk_valid = 0;
    if (st->k_valid > c_first) {
        k_chunk_valid = hex_smin(st->k_valid, c_last) - c_first;
    }

    __fp16 *dst = st->dst;

    size_t thread_scratch_bytes = hex_align_down(fastdiv(st->vtcm_f32_act_bytes, &st->n_hvx_div), 128);
    float *thread_f32_act = (float *)((char *)st->vtcm_f32_act + i * thread_scratch_bytes);

    transfer_activation_chunk_fp32_to_fp16_dma_pipelined_col_chunk(
        th->dma_q, dst, st->act_dma_addr, st->n_rows, st->k_block, st->k_stride, k_chunk_valid,
        c_first, c_len, thread_f32_act, tr, st->dma_step_rows, st->dma_step_rows_shift
    );
}

static void transfer_activation_chunk_to_fp16_dma_pipelined(
        dma_queue *dma_q,
        __fp16 *restrict vtcm_dst,
        dma_addr_t act_dma_addr,
        uint32_t n_rows,
        uint32_t k_block,
        uint32_t k_stride,
        uint32_t k_valid,
        uint8_t *thread_act,
        uint32_t act_elem_size,
        struct htp_thread_trace *tr,
        uint32_t dma_step_rows,
        uint32_t dma_step_rows_shift) {

    const uint32_t R = dma_step_rows;
    const uint32_t n_rows_padded = hex_align_up(n_rows, HTP_MM_HMX_TILE_N_ROWS);

    const uint32_t n_steps = n_rows_padded >> dma_step_rows_shift;

    const bool act_is_f16 = (act_elem_size == sizeof(__fp16));
    const size_t row_bytes = (size_t) k_block * act_elem_size;  // staging row (DMA dst stride)
    const size_t src_row_bytes = (size_t) k_stride * act_elem_size;  // DDR row (DMA src stride)
    const size_t width_bytes = (size_t) k_valid * act_elem_size;

    // Push step 0
    if (n_steps > 0 && n_rows > 0) {
        uint32_t nrows_to_fetch = hex_smin(n_rows, R);
        dma_queue_push(dma_q, dma_make_data(thread_act, act_dma_addr),
                       row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);
    }
    // Push step 1 (if valid)
    if (n_steps > 1) {
        uint32_t next_r = R * 1;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            uint8_t *next_buf = thread_act + 1 * R * row_bytes;
            dma_queue_push(dma_q, dma_make_data(next_buf, act_dma_addr + (size_t) next_r * src_row_bytes),
                           row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);
        }
    }
    for (uint32_t s = 0; s < n_steps; ++s) {
        uint32_t r = s << dma_step_rows_shift;
        uint8_t *curr_buf = thread_act;

        if (r < n_rows) {
            curr_buf = (uint8_t *) dma_queue_pop(dma_q).dst;
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, r);
        // Two copies of the pair loop so the type is resolved once per step and the
        // row-pair kernels stay direct (inlinable) calls.
        if (act_is_f16) {
            for (uint32_t p = 0; p < (R >> 1); ++p) {
                uint32_t row_idx = r + (p << 1);
                const __fp16 *pair_buf = (const __fp16 *) (curr_buf + (p << 1) * row_bytes);
                bool r0_valid = ((row_idx + 0) < n_rows);
                bool r1_valid = ((row_idx + 1) < n_rows);

                transfer_activation_row_pair_f16_to_f16(vtcm_dst, pair_buf, pair_buf + k_block, row_idx, k_block, k_valid, r0_valid, r1_valid);
            }
        } else {
            for (uint32_t p = 0; p < (R >> 1); ++p) {
                uint32_t row_idx = r + (p << 1);
                const float *pair_buf = (const float *) (curr_buf + (p << 1) * row_bytes);
                bool r0_valid = ((row_idx + 0) < n_rows);
                bool r1_valid = ((row_idx + 1) < n_rows);

                transfer_activation_row_pair_fp32_to_fp16(vtcm_dst, pair_buf, pair_buf + k_block, row_idx, k_block, k_valid, r0_valid, r1_valid);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, r);

        // Push step s + 2
        uint32_t next_s = s + 2;
        uint32_t next_r = next_s << dma_step_rows_shift;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            dma_queue_push(dma_q, dma_make_data(curr_buf, act_dma_addr + (size_t) next_r * src_row_bytes),
                           row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);
        }
    }
}

static void transfer_activation_chunk_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void *data) {
    activation_transfer_task_state_t *st = (activation_transfer_task_state_t *) data;

    struct htp_thread_trace * tr = th->trace;

    for (unsigned int task_id = i; task_id < (unsigned int)st->n_tasks; task_id += n) {
        int    chunk_idx  = task_id * st->n_chunks_per_task;
        size_t chunk_size = hex_smin(st->n_tot_chunks - chunk_idx, st->n_chunks_per_task);

        __fp16      *dst = st->dst + chunk_idx * st->k_block;
        const dma_addr_t act_dma_addr = st->act_dma_addr + (size_t) chunk_idx * st->k_stride * st->act_elem_size;

        uint8_t *thread_act = (uint8_t *) st->vtcm_f32_act + i * st->vtcm_f32_act_bytes_per_hvx;
        transfer_activation_chunk_to_fp16_dma_pipelined(
            th->dma_q, dst, act_dma_addr, chunk_size, st->k_block, st->k_stride, st->k_valid, thread_act, st->act_elem_size, tr, st->dma_step_rows, st->dma_step_rows_shift
        );
    }
}

typedef struct {
    const struct mmid_row_mapping * matrix_rows;
    __fp16                        * dst;
    const __fp16                  * act_f16_cache;
    uint32_t                        act_f16_cache_n_tokens;
    uint8_t                       * dma_act_spad;
    size_t                          dma_act_row_bytes;
    dma_addr_t                      src_addr;
    const float                   * src;
    const float                   * src_up;
    uint32_t                        worker_offset;
    uint32_t                        n_tasks;
    uint32_t                        n_tot_chunks;
    uint32_t                        pairs_base;
    uint32_t                        pairs_rem;
    uint32_t                        k_block;
    uint32_t                        cur_a;
    uint32_t                        mapping_stride;
    uint32_t                        ne11;
    struct fastdiv_values           ne11_div;
    size_t                          nb11;
    size_t                          nb12;
    size_t                          up_nb1;
    size_t                          up_nb2;
    uint32_t                        start_row;
    uint32_t                        cne1;
    uint32_t                        k_valid;
} activation_transfer_gathered_task_state_t;

typedef struct {
    const struct mmid_row_mapping * matrix_rows;
    const __fp16                  * vtcm_src;
    uint8_t                       * dma_out_spad;
    size_t                          dma_out_row_bytes;
    float                         * dst;
    uint32_t                        worker_offset;
    uint32_t                        n_tasks;
    uint32_t                        n_tot_chunks;
    uint32_t                        pairs_base;
    uint32_t                        pairs_rem;
    uint32_t                        n_cols;
    uint32_t                        cur_a;
    uint32_t                        mapping_stride;
    size_t                          dst_nb1;
    size_t                          dst_nb2;
    uint32_t                        start_row;
    uint32_t                        cne1;
} output_transfer_scattered_task_state_t;

typedef struct {
    __fp16     * dst_f16;
    uint8_t    * dma_spad;
    size_t       dma_row_bytes;
    dma_addr_t   src_addr;
    const float * src_ptr;
    size_t       src_nb2;
    uint32_t     n_tokens;
    uint32_t     k_block;
    uint32_t     k_valid;
    uint32_t     n_tasks;
} hmx_mmid_act_cache_fill_state_t;

static void hmx_mmid_act_cache_convert_row(
        __fp16 * restrict dst_row, const float * restrict src_row, uint32_t k_block, uint32_t k_valid) {
    HVX_Vector * restrict p_f16 = (HVX_Vector *) __builtin_assume_aligned(dst_row, 128);
    const HVX_Vector * restrict p_f32 = (const HVX_Vector *) __builtin_assume_aligned(src_row, 128);
    const uint32_t k_full64 = k_valid & ~63u;
    const HVX_Vector v_zero = Q6_V_vzero();

    uint32_t c = 0;
    #pragma clang loop unroll(disable)
    for (; c < k_full64; c += 64u) {
        const HVX_Vector v0 = p_f32[c / 32u + 0u];
        const HVX_Vector v1 = p_f32[c / 32u + 1u];
        p_f16[c / 64u] = hvx_vec_f32_to_f16(v0, v1);
    }
    for (; c < k_block; c += 64u) {
        HVX_Vector v0 = v_zero;
        HVX_Vector v1 = v_zero;
        if (c < k_valid) {
            const uint32_t rem0 = MIN(32u, k_valid - c);
            if (rem0 == 32u) {
                v0 = p_f32[c / 32u];
            } else {
                const HVX_VectorPred m0 = Q6_Q_vsetq2_R(rem0 * (uint32_t) sizeof(float));
                v0 = Q6_V_vmux_QVV(m0, p_f32[c / 32u], v_zero);
            }
        }
        if (c + 32u < k_valid) {
            const uint32_t rem1 = MIN(32u, k_valid - (c + 32u));
            if (rem1 == 32u) {
                v1 = p_f32[c / 32u + 1u];
            } else {
                const HVX_VectorPred m1 = Q6_Q_vsetq2_R(rem1 * (uint32_t) sizeof(float));
                v1 = Q6_V_vmux_QVV(m1, p_f32[c / 32u + 1u], v_zero);
            }
        }
        p_f16[c / 64u] = hvx_vec_f32_to_f16(v0, v1);
    }
}

static void hmx_mmid_act_cache_fill_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    const hmx_mmid_act_cache_fill_state_t * st = (const hmx_mmid_act_cache_fill_state_t *) data;
    if (i >= st->n_tasks) {
        return;
    }
    const uint32_t base = st->n_tokens / st->n_tasks;
    const uint32_t rem  = st->n_tokens % st->n_tasks;
    const uint32_t t0   = (i < rem) ? i * (base + 1u) : rem * (base + 1u) + (i - rem) * base;
    const uint32_t cnt  = base + (i < rem ? 1u : 0u);
    if (cnt == 0u) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, i);

    if (st->dma_spad) {
        dma_queue * dma_q = th->dma_q;
        uint8_t * spad[2] = {
            st->dma_spad + (size_t) i * 2u * st->dma_row_bytes,
            st->dma_spad + ((size_t) i * 2u + 1u) * st->dma_row_bytes,
        };
        const uint32_t valid_bytes = st->k_valid * (uint32_t) sizeof(float);

        for (uint32_t j = 0; j < 2u && j < cnt; ++j) {
            dma_queue_push(dma_q, dma_make_data(spad[j], st->src_addr + (uint64_t) (t0 + j) * st->src_nb2),
                           valid_bytes, valid_bytes, valid_bytes, 1);
        }
        uint32_t curr = 0u;
        for (uint32_t j = 0; j < cnt; ++j) {
            dma_queue_pop(dma_q);
            hmx_mmid_act_cache_convert_row(st->dst_f16 + (size_t) (t0 + j) * st->k_block,
                                           (const float *) spad[curr], st->k_block, st->k_valid);
            if (j + 2u < cnt) {
                dma_queue_push(dma_q, dma_make_data(spad[curr], st->src_addr + (uint64_t) (t0 + j + 2u) * st->src_nb2),
                               valid_bytes, valid_bytes, valid_bytes, 1);
            }
            curr ^= 1u;
        }
    } else {
        const size_t pf_bytes = (size_t) st->k_valid * sizeof(float);
        for (uint32_t j = 0; j < cnt; ++j) {
            if (j + 1u < cnt) {
                hex_l2fetch_block((const uint8_t *) st->src_ptr + (size_t) (t0 + j + 1u) * st->src_nb2, pf_bytes);
            }
            const float * src_row = (const float *) ((const uint8_t *) st->src_ptr + (size_t) (t0 + j) * st->src_nb2);
            hmx_mmid_act_cache_convert_row(st->dst_f16 + (size_t) (t0 + j) * st->k_block,
                                           src_row, st->k_block, st->k_valid);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, i);
}

typedef struct {
    output_transfer_scattered_task_state_t    out;
    activation_transfer_gathered_task_state_t act;
    tiled_dequantize_state_t                  dq;
    struct htp_context *                      ctx;
    dma_queue *                               weight_dma_q;
    uint16_t                                  dma_slot;
    atomic_uint                               raw_ready; // 0=pending, 1=ok, 2=err
    atomic_uint                               dq_next;   // dynamic tile cursor for load-balanced dequant
    uint32_t                                  dq_step;
    bool                                      has_out;
    bool                                      has_act;
    bool                                      has_dq;
    bool                                      wait_dma;
} hmx_mmid_fused_stage_state_t;

static void * hmx_mmid_wait_dma(struct htp_context * ctx, dma_queue * dma, uint16_t id);
static bool transfer_output_chunk_scattered_worker_impl(
        const htp_thread_t * th, unsigned int i, output_transfer_scattered_task_state_t * st, bool defer_flush);

// Distribute remainder pairs onto the highest-indexed tasks so worker 0 (htp-main, which runs
// cacheable HVX I/O and polls ctx->dma[0]) gets the fewest rows while DMA workers 1..n-1 absorb
// remainder pairs. Contiguous order is preserved so the last task still owns trailing pad rows.
static inline void hmx_mmid_pair_slice(uint32_t ti, uint32_t n_tasks, uint32_t pairs_base, uint32_t pairs_rem,
                                       uint32_t * vtcm_start_row_out, uint32_t * max_rows_out) {
    const uint32_t normal_cnt = n_tasks - pairs_rem;
    const uint32_t pair_start = (ti < normal_cnt)
        ? ti * pairs_base
        : normal_cnt * pairs_base + (ti - normal_cnt) * (pairs_base + 1u);
    const uint32_t my_pairs = pairs_base + (ti >= normal_cnt ? 1u : 0u);
    *vtcm_start_row_out = pair_start * 2u;
    *max_rows_out       = my_pairs * 2u;
}

static void transfer_activation_chunk_gathered_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    const activation_transfer_gathered_task_state_t * st = data;
    struct htp_thread_trace * tr = th->trace;
    if (i < st->worker_offset || i >= st->worker_offset + st->n_tasks) {
        return;
    }

    const uint32_t ti = i - st->worker_offset;
    uint32_t vtcm_start_row_u = 0;
    uint32_t max_rows_u = 0;
    hmx_mmid_pair_slice(ti, st->n_tasks, st->pairs_base, st->pairs_rem, &vtcm_start_row_u, &max_rows_u);
    const int vtcm_start_row = (int) vtcm_start_row_u;
    const int start_row = (int) st->start_row + vtcm_start_row;
    const int remaining = MAX(0, MIN((int) st->cne1 - start_row, (int) st->n_tot_chunks - vtcm_start_row));
    const int n_rows = MIN(remaining, (int) max_rows_u);
    const bool is_last = (ti + 1u == st->n_tasks);
    if (n_rows <= 0 && !is_last) {
        return;
    }

    // Only the last active worker initializes trailing padding rows in the shared activation tile.
    const uint32_t padded_tot = hex_align_up(st->n_tot_chunks, HTP_MM_HMX_TILE_N_ROWS);
    const uint32_t write_rows = is_last ? (padded_tot - (uint32_t) vtcm_start_row) : (uint32_t) n_rows;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, i);
    if (st->act_f16_cache) {
        if (st->act_f16_cache_n_tokens == UINT32_MAX) {
            transfer_activation_chunk_fp16_cached_gathered_flat(
                st->dst, st->act_f16_cache, start_row, vtcm_start_row, n_rows, write_rows, st->k_block,
                st->matrix_rows, st->cur_a, st->mapping_stride);
        } else {
            transfer_activation_chunk_fp16_mixed_gathered_flat(
                st->dst, st->act_f16_cache, st->act_f16_cache_n_tokens, st->src,
                start_row, vtcm_start_row, n_rows, write_rows, st->k_block,
                st->matrix_rows, st->cur_a, st->mapping_stride, st->nb12, st->k_valid);
        }
    } else if (st->src_up) {
        if (st->ne11 == 1) {
            transfer_activation_chunk_fp32_swiglu_to_fp16_gathered_flat(
                st->dst, st->src, st->src_up, start_row, vtcm_start_row, n_rows, write_rows, st->k_block,
                st->matrix_rows, st->cur_a, st->mapping_stride, st->nb12, st->up_nb2, st->k_valid);
        } else {
            transfer_activation_chunk_fp32_swiglu_to_fp16_gathered(
                st->dst, st->src, st->src_up, start_row, vtcm_start_row, n_rows, write_rows, st->k_block,
                st->matrix_rows, st->cur_a, st->mapping_stride,
                st->ne11, &st->ne11_div, st->nb11, st->nb12, st->up_nb1, st->up_nb2, st->k_valid);
        }
    } else if (i > 0u && st->dma_act_spad) {
        transfer_activation_chunk_fp32_to_fp16_gathered_dma(
            th->dma_q, st->dma_act_spad + (size_t) (i - 1u) * 4u * st->dma_act_row_bytes, st->dma_act_row_bytes,
            st->dst, st->src_addr, start_row, vtcm_start_row, n_rows, write_rows, st->k_block,
            st->matrix_rows, st->cur_a, st->mapping_stride,
            st->ne11, &st->ne11_div, st->nb11, st->nb12, st->k_valid);
    } else if (st->ne11 == 1) {
        transfer_activation_chunk_fp32_to_fp16_gathered_flat(
            st->dst, st->src, start_row, vtcm_start_row, n_rows, write_rows, st->k_block,
            st->matrix_rows, st->cur_a, st->mapping_stride, st->nb12, st->k_valid);
    } else {
        transfer_activation_chunk_fp32_to_fp16_gathered(
            st->dst, st->src, start_row, vtcm_start_row, n_rows, write_rows, st->k_block,
            st->matrix_rows, st->cur_a, st->mapping_stride,
            st->ne11, &st->ne11_div, st->nb11, st->nb12, st->k_valid);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, i);
}

static void hmx_mmid_fused_stage_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    hmx_mmid_fused_stage_state_t * st = (hmx_mmid_fused_stage_state_t *) data;

    // 1) Run activation gather(c) and output scatter(c-2) immediately while weight DMA(c) completes.
    if (st->has_act && i >= st->act.worker_offset && i < st->act.worker_offset + st->act.n_tasks) {
        transfer_activation_chunk_gathered_worker_fn(th, st->act.n_tasks, i, &st->act);
    }
    bool deferred_out_dma = false;
    if (st->has_out && i >= st->out.worker_offset && i < st->out.worker_offset + st->out.n_tasks) {
        deferred_out_dma = transfer_output_chunk_scattered_worker_impl(th, i, &st->out, st->has_dq);
    }

    // 2) Synchronize weight DMA(c) on worker 0 (htp-main, owner of ctx->dma[0]) before dequant(c).
    if (st->has_dq) {
        const bool participates = (st->dq_step > 0u) || (i < st->dq.n_tasks);
        bool dq_ok = false;
        if (st->wait_dma) {
            if (i == 0u) {
                void * raw = hmx_mmid_wait_dma(st->ctx, st->weight_dma_q, st->dma_slot);
                st->dq.src = (const uint8_t *) raw;
                atomic_store_explicit(&st->raw_ready, raw ? 1u : 2u, memory_order_release);
                dq_ok = (raw != NULL);
            } else if (participates) {
                unsigned int r;
                while ((r = atomic_load_explicit(&st->raw_ready, memory_order_acquire)) == 0u) {
                    hex_pause();
                }
                dq_ok = (r == 1u);
            }
        } else {
            dq_ok = participates;
        }
        // 3) Dequant(c) (pure VTCM HVX compute) overlaps both deferred scatter(c-2) DMA writes
        //    and in-flight weight DMA(c+1) / HMX(c-1). Use dynamic atomic tile stealing so
        //    workers that finished gather/scatter early (especially worker 0 when DMA workers
        //    handle all I/O) absorb extra dequant tiles instead of idling at the barrier.
        if (dq_ok && participates) {
            if (st->dq_step > 0u) {
                struct htp_thread_trace * tr = th->trace;
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
                const uint32_t tot  = st->dq.n_tot_tiles;
                const uint32_t step = st->dq_step;
                for (;;) {
                    const uint32_t start = atomic_fetch_add_explicit(&st->dq_next, step, memory_order_relaxed);
                    if (start >= tot) {
                        break;
                    }
                    const uint32_t end = MIN(start + step, tot);
                    st->dq.task_fn(&st->dq, start, end);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
            } else if (i < st->dq.n_tasks) {
                dequantize_tiled_worker_loop(th, n, i, &st->dq);
            }
        }
    }

    if (deferred_out_dma) {
        dma_queue_flush(th->dma_q);
    }
}

static bool transfer_output_chunk_scattered_worker_impl(
        const htp_thread_t * th, unsigned int i, output_transfer_scattered_task_state_t * st, bool defer_flush) {
    struct htp_thread_trace * tr = th->trace;
    if (i < st->worker_offset || i >= st->worker_offset + st->n_tasks) {
        return false;
    }
    const uint32_t ti = i - st->worker_offset;
    uint32_t vtcm_start_row_u = 0;
    uint32_t max_rows_u = 0;
    hmx_mmid_pair_slice(ti, st->n_tasks, st->pairs_base, st->pairs_rem, &vtcm_start_row_u, &max_rows_u);
    const int vtcm_start_row = (int) vtcm_start_row_u;
    const int start_row = (int) st->start_row + vtcm_start_row;
    const int remaining = MIN((int) st->cne1 - start_row, (int) st->n_tot_chunks - vtcm_start_row);
    const int n_rows = MIN(remaining, (int) max_rows_u);
    bool deferred = false;
    if (n_rows > 0) {
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, i);
        if (i > 0u && st->dma_out_spad && (size_t) st->n_cols * sizeof(float) <= st->dma_out_row_bytes) {
            transfer_output_chunk_fp16_to_fp32_scattered_dma(
                th->dma_q, st->dma_out_spad + (size_t) (i - 1u) * 4u * st->dma_out_row_bytes, st->dma_out_row_bytes,
                (dma_addr_t) (uintptr_t) st->dst, st->vtcm_src, start_row, vtcm_start_row, n_rows, st->n_cols,
                st->matrix_rows, st->cur_a, st->mapping_stride,
                st->dst_nb1, st->dst_nb2, st->cne1, defer_flush);
            deferred = defer_flush;
        } else {
            transfer_output_chunk_fp16_to_fp32_scattered(
                st->dst, st->vtcm_src, start_row, vtcm_start_row, n_rows, st->n_cols,
                st->matrix_rows, st->cur_a, st->mapping_stride,
                st->dst_nb1, st->dst_nb2, st->cne1);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, i);
    }
    return deferred;
}

static void transfer_output_chunk_scattered_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void *data) {
    (void) n;
    transfer_output_chunk_scattered_worker_impl(th, i, (output_transfer_scattered_task_state_t *) data, false);
}

// --- HMX Dispatchers & Entry Points ---

static inline tiled_dequant_task_fn_t hmx_get_dequant_worker_fn(int weight_type, bool is_tiled) {
    switch (weight_type) {
        case HTP_TYPE_Q4_0:   return dequantize_tiled_weight_to_fp16_task_q4_0;
        case HTP_TYPE_IQ4_NL: return dequantize_tiled_weight_to_fp16_task_iq4_nl;
        case HTP_TYPE_Q4_1:
        case HTP_TYPE_Q4_K:   return dequantize_tiled_weight_to_fp16_task_q4_1;
        case HTP_TYPE_MXFP4:  return dequantize_tiled_weight_to_fp16_task_mxfp4;
        case HTP_TYPE_Q8_0:   return dequantize_tiled_weight_to_fp16_task_q8_0;
        case HTP_TYPE_Q5_0:   return dequantize_tiled_weight_to_fp16_task_q5_0;
        case HTP_TYPE_Q5_1:
        case HTP_TYPE_Q5_K:   return dequantize_tiled_weight_to_fp16_task_q5_k;
        case HTP_TYPE_Q6_K:   return dequantize_tiled_weight_to_fp16_task_q6_k;
        case HTP_TYPE_Q3_K:    return dequantize_tiled_weight_to_fp16_task_q3_k;
        case HTP_TYPE_Q2_K:    return dequantize_tiled_weight_to_fp16_task_q2_k;
        case HTP_TYPE_IQ3_XXS: return dequantize_tiled_weight_to_fp16_task_iq3_xxs;
        case HTP_TYPE_Q1_0:   return dequantize_tiled_weight_to_fp16_task_q1_0;
        case HTP_TYPE_Q2_0:   return dequantize_tiled_weight_to_fp16_task_q2_0;
        case HTP_TYPE_IQ2_NL:     return dequantize_tiled_weight_to_fp16_task_iq2_nl;
        case HTP_TYPE_IQ3_NL:     return dequantize_tiled_weight_to_fp16_task_iq3_nl;
        case HTP_TYPE_IQ2_NL_G16: return dequantize_tiled_weight_to_fp16_task_iq2_nl_g16;
        case HTP_TYPE_IQ3_NL_G16: return dequantize_tiled_weight_to_fp16_task_iq3_nl_g16;
        case HTP_TYPE_IQ5_NL_G16: return dequantize_tiled_weight_to_fp16_task_iq5_nl_g16;
        case HTP_TYPE_F16:    return is_tiled ? NULL : convert_f16_weight_to_fp16_tiles_task;
        case HTP_TYPE_BF16:   return convert_bf16_weight_to_fp16_tiles_task;
        case HTP_TYPE_F32:    return quantize_f32_weight_to_fp16_tiles_task;
        default:              return NULL;
    }
}

static void dequantize_tiled_weight_chunk_to_fp16_tiles(
        struct htp_context *ctx, __fp16 *vtcm_dst,
        const void *weight_src_ddr,
        int n_cols, int k_block,
        size_t row_stride, int weight_type,
        int n_k_tiles, struct fastdiv_values n_k_tiles_div,
        tiled_dequant_task_fn_t dequant_worker_fn, int n_hvx) {

    if (!dequant_worker_fn) {
        return;
    }

    assert(k_block % HTP_MM_HMX_TILE_N_COLS == 0);

    const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);
    const bool compact = dequant_worker_fn == dequantize_compact_q3_k_to_fp16_task;
    const uint32_t n_weight_tiles = k_block / (compact ? 256 : htp_tensor_get_tile_k(weight_type));
    const size_t n_tot_tiles = n_col_tiles * n_weight_tiles;

    size_t n_tiles_per_task = (n_hvx == 1) ? n_tot_tiles : hmx_ceil_div(n_tot_tiles, n_hvx);

    tiled_dequantize_state_t state;
    state.n_tasks          = (n_tot_tiles + n_tiles_per_task - 1) / n_tiles_per_task;
    state.n_tot_tiles      = n_tot_tiles;
    state.n_tiles_per_task = n_tiles_per_task;
    state.dst              = vtcm_dst;
    state.src              = (const uint8_t *)weight_src_ddr;
    state.task_fn          = dequant_worker_fn;
    state.n_cols           = n_cols;
    state.k_block          = k_block;
    state.row_stride       = row_stride;
    state.weight_type      = weight_type;
    state.n_k_tiles        = n_k_tiles;
    state.n_weight_tiles   = n_weight_tiles;
    state.n_k_tiles_div    = n_k_tiles_div;

    state.tile_size = htp_tensor_get_tile_size(weight_type);
    state.aligned_tile_size = htp_tensor_get_tile_padded_size(weight_type);

    int n_tasks = hex_smin((int) state.n_tasks, n_hvx);
    work_queue_run(ctx->hvx_queue, dequantize_tiled_worker_loop, &state, n_tasks);
}

typedef struct {
    float                   * dst;
    const __fp16            * vtcm_src;
    const float             * src2;
    uint32_t                  n_rows;
    uint32_t                  n_cols;
    uint32_t                  dst_stride;
    uint32_t                  src2_stride;
    uint32_t                  dst_cols;
    struct fastdiv_values     n_hvx_div;
    bool                      apply_gelu;
} output_transfer_col_chunk_state_t;

static void transfer_output_chunk_col_chunk_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void *data) {
    (void) n;
    output_transfer_col_chunk_state_t *st = (output_transfer_col_chunk_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    // Round up: the last block is partial when N is not 32-aligned. Its pad
    // columns are dropped by the dst_cols clamp inside the store.
    uint32_t n_blocks = hmx_ceil_div(st->n_cols, 32);
    uint32_t b_first  = fastdiv(n_blocks * i, &st->n_hvx_div);
    uint32_t b_last   = fastdiv(n_blocks * (i + 1), &st->n_hvx_div);
    uint32_t c_first  = b_first * 32;
    uint32_t c_last   = b_last * 32;
    uint32_t c_len    = c_last - c_first;

    if (c_len == 0) return;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);

    const __fp16 *vtcm_src = st->vtcm_src + b_first * HTP_MM_HMX_TILE_N_ELMS;
    const float *src2      = st->src2 ? (st->src2 + c_first) : NULL;
    float *dst             = st->dst + c_first;

    int chunk_dst_cols = (int)st->dst_cols - (int)c_first;
    if (chunk_dst_cols > 0) {
        if (st->apply_gelu) {
            transfer_output_chunk_fp16_to_fp32_col_chunk_gelu(
                dst, src2, vtcm_src, 0, st->n_rows, c_len, st->n_cols,
                st->dst_stride, st->src2_stride, (uint32_t)chunk_dst_cols
            );
        } else {
            transfer_output_chunk_fp16_to_fp32_col_chunk(
                dst, src2, vtcm_src, 0, st->n_rows, c_len, st->n_cols,
                st->dst_stride, st->src2_stride, (uint32_t)chunk_dst_cols
            );
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);
}

static void transfer_output_chunk_threaded_ex(struct htp_context *ctx, float *dst, const float *src2, const __fp16 *vtcm_src,
                                              int n_rows, int n_cols, int dst_stride, uint32_t src2_stride, int dst_cols, int n_hvx, bool apply_gelu) {
    if (n_rows <= 0) return;

    uint32_t n_blocks = hmx_ceil_div((uint32_t) n_cols, 32);
    // Prefer row-partitioning when n_rows is large enough to balance across all HVX threads
    // and column-partitioning would create severe tile-count skew (e.g. 14 blocks / 6 threads
    // -> [2,2,3,2,2,3], +50% imbalance + odd-tile 1-way GELU fallback on the heavy threads).
    const bool col_chunk_skewed =
        (n_hvx > 1) && (n_rows >= n_hvx * 4) &&
        (((n_blocks % (uint32_t) n_hvx) != 0u) || (apply_gelu && (((n_blocks / (uint32_t) n_hvx) & 1u) != 0u)));
    if (n_hvx > 1 && n_blocks >= (uint32_t)n_hvx && !col_chunk_skewed) {
        struct fastdiv_values n_hvx_div = (n_hvx == (int)ctx->n_hvx) ? ctx->n_hvx_div : init_fastdiv_values(n_hvx);
        output_transfer_col_chunk_state_t col_state;
        col_state.dst = dst;
        col_state.src2 = src2;
        col_state.vtcm_src = vtcm_src;
        col_state.n_rows = (uint32_t)n_rows;
        col_state.n_cols = (uint32_t)n_cols;
        col_state.dst_stride = (uint32_t)dst_stride;
        col_state.src2_stride = src2_stride;
        col_state.dst_cols = (uint32_t)dst_cols;
        col_state.n_hvx_div = n_hvx_div;
        col_state.apply_gelu = apply_gelu;

        work_queue_run(ctx->hvx_queue, transfer_output_chunk_col_chunk_worker_fn, &col_state, n_hvx);
        return;
    }

    size_t n_tot_chunks      = n_rows;
    size_t n_chunks_per_task = (n_hvx == 1) ? n_tot_chunks : hmx_ceil_div(n_rows, n_hvx);
    n_chunks_per_task        = hex_align_up(n_chunks_per_task, 2);

    int actual_hvx = hmx_ceil_div(n_rows, n_chunks_per_task);

    output_transfer_task_state_t state;
    state.n_tasks           = actual_hvx;
    state.n_tot_chunks      = n_tot_chunks;
    state.n_chunks_per_task = n_chunks_per_task;
    state.dst               = dst;
    state.src2              = src2;
    state.vtcm_src          = vtcm_src;
    state.n_cols            = n_cols;
    state.dst_stride        = dst_stride;
    state.src2_stride       = src2_stride;
    state.dst_cols          = dst_cols;
    state.apply_gelu        = apply_gelu;

    work_queue_run(ctx->hvx_queue, transfer_output_chunk_worker_fn, &state, actual_hvx);
}

static inline void transfer_output_chunk_threaded(struct htp_context *ctx, float *dst, const float *src2, const __fp16 *vtcm_src,
                                                  int n_rows, int n_cols, int dst_stride, uint32_t src2_stride, int dst_cols, int n_hvx) {
    transfer_output_chunk_threaded_ex(ctx, dst, src2, vtcm_src, n_rows, n_cols, dst_stride, src2_stride, dst_cols, n_hvx, false);
}

struct activation_transfer_params {
    struct htp_context *          ctx;
    __fp16 *                      dst;
    dma_addr_t                    act_dma_addr;
    int                           n_rows;
    int                           k_block;
    int                           k_stride;
    int                           n_hvx;
    const struct fastdiv_values * act_hvx_div;
    const struct fastdiv_values * k_div;
    int                           k_valid;
    float *                       vtcm_f32_act;
    size_t                        vtcm_f32_act_bytes;
    uint32_t                      act_elem_size;  // 4=F32 src1, 2=F16 src1
};

typedef struct {
    __fp16    * dst;
    dma_addr_t  act_dma_addr;
    float     * vtcm_f32_act;
    size_t      vtcm_f32_act_bytes_per_hvx;
    uint32_t    n_rows;
    uint32_t    n_pairs_padded;
    uint32_t    k_block;
    uint32_t    step_pairs;
} activation_transfer_row_pair_state_t;

// Contiguous 1D row-pair activation transfer for k_valid == k_block == k_stride when
// n_rows < 32 * n_hvx (replaces strided 2D column-chunk DMAs with 64-128 KiB 1D linear bursts).
static void transfer_activation_chunk_row_pair_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    const activation_transfer_row_pair_state_t * st = (const activation_transfer_row_pair_state_t *) data;
    if (n == 0u || st->n_pairs_padded == 0u) {
        return;
    }
    const uint32_t p_base  = st->n_pairs_padded / (uint32_t) n;
    const uint32_t p_rem   = st->n_pairs_padded % (uint32_t) n;
    const uint32_t p_start = (i < p_rem)
        ? (i * (p_base + 1u))
        : (p_rem * (p_base + 1u) + (i - p_rem) * p_base);
    const uint32_t p_end   = p_start + p_base + (i < p_rem ? 1u : 0u);
    if (p_start >= p_end) {
        return;
    }

    const uint32_t k_block    = st->k_block;
    const uint32_t n_rows     = st->n_rows;
    const uint32_t step_pairs = st->step_pairs;
    const uint32_t step_rows  = step_pairs << 1;
    const size_t   row_bytes  = (size_t) k_block * sizeof(float);
    const size_t   slot_bytes = (size_t) step_rows * row_bytes;

    uint8_t * th_base = (uint8_t *) st->vtcm_f32_act + (size_t) i * st->vtcm_f32_act_bytes_per_hvx;
    uint8_t * slot[2] = { th_base, th_base + slot_bytes };

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    // Prime up to 2 double-buffered 1D linear DMA bursts
    for (uint32_t j = 0; j < 2u; ++j) {
        const uint32_t ps = p_start + j * step_pairs;
        if (ps >= p_end) {
            break;
        }
        const uint32_t r = ps << 1;
        if (r < n_rows) {
            const uint32_t cnt_rows   = hex_smin(step_pairs, p_end - ps) << 1;
            const uint32_t fetch_rows = hex_smin(n_rows - r, cnt_rows);
            const size_t   fetch_b    = (size_t) fetch_rows * row_bytes;
            dma_queue_push(dma_q, dma_make_data(slot[j], st->act_dma_addr + (size_t) r * row_bytes),
                           fetch_b, fetch_b, fetch_b, 1u);
        }
    }

    uint32_t curr = 0u;
    for (uint32_t ps = p_start; ps < p_end; ps += step_pairs) {
        const uint32_t r         = ps << 1;
        const uint32_t cnt_pairs = hex_smin(step_pairs, p_end - ps);

        if (r < n_rows) {
            dma_queue_pop(dma_q);
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) r);
        for (uint32_t q = 0; q < cnt_pairs; ++q) {
            const uint32_t row_idx  = r + (q << 1);
            const float  * pair_buf = (const float *) (slot[curr] + (size_t) (q << 1) * row_bytes);
            transfer_activation_row_pair_fp32_to_fp16(
                st->dst, pair_buf, pair_buf + k_block, row_idx, k_block, k_block,
                row_idx < n_rows, (row_idx + 1u) < n_rows);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) r);

        const uint32_t next_ps = ps + (step_pairs << 1);
        if (next_ps < p_end) {
            const uint32_t next_r = next_ps << 1;
            if (next_r < n_rows) {
                const uint32_t cnt_rows   = hex_smin(step_pairs, p_end - next_ps) << 1;
                const uint32_t fetch_rows = hex_smin(n_rows - next_r, cnt_rows);
                const size_t   fetch_b    = (size_t) fetch_rows * row_bytes;
                dma_queue_push(dma_q, dma_make_data(slot[curr], st->act_dma_addr + (size_t) next_r * row_bytes),
                               fetch_b, fetch_b, fetch_b, 1u);
            }
        }
        curr ^= 1u;
    }
}

static void transfer_activation_chunk_threaded(const struct activation_transfer_params * params) {
    struct htp_context *          ctx                = params->ctx;
    __fp16 *                      dst                = params->dst;
    const dma_addr_t              act_dma_addr       = params->act_dma_addr;
    int                           n_rows             = params->n_rows;
    int                           k_block            = params->k_block;
    int                           k_stride           = params->k_stride;
    int                           n_hvx              = params->n_hvx;
    const struct fastdiv_values * act_hvx_div        = params->act_hvx_div;
    const struct fastdiv_values * k_div              = params->k_div;
    int                           k_valid            = params->k_valid;
    float *                       vtcm_f32_act       = params->vtcm_f32_act;
    size_t                        vtcm_f32_act_bytes = params->vtcm_f32_act_bytes;
    // element size of the activation rows (4 = F32, 2 = F16).
    const uint32_t                act_elem_size      = params->act_elem_size ? params->act_elem_size : (uint32_t) sizeof(float);

    if (n_rows <= 0) {
        return;
    }

    const size_t n_tasks = (n_rows + 31) >> 5;
    if (act_elem_size == sizeof(float) && n_hvx > 1 && k_block > 32 && n_tasks < (size_t) n_hvx) {
        // Fast contiguous 1D row-pair linear-burst path when activation rows are contiguous:
        // replaces strided 2D column-chunk DMAs with 1D linear bursts of 2-4 full rows per thread.
        if (k_valid == k_block && k_stride == k_block && vtcm_f32_act != NULL && vtcm_f32_act_bytes > 0u) {
            const uint32_t n_rows_padded  = hex_align_up((uint32_t) n_rows, HTP_MM_HMX_TILE_N_ROWS);
            const uint32_t n_pairs_padded = n_rows_padded >> 1;
            const size_t   row_bytes      = (size_t) k_block * sizeof(float);
            const size_t   th_scratch     = hex_align_down(fastdiv(vtcm_f32_act_bytes, act_hvx_div), 128);
            if (n_pairs_padded >= (uint32_t) n_hvx && th_scratch >= 4u * row_bytes) {
                const uint32_t step_pairs = (th_scratch >= 8u * row_bytes && (n_pairs_padded / (uint32_t) n_hvx) >= 4u) ? 2u : 1u;
                activation_transfer_row_pair_state_t rp_state = {
                    .dst                        = dst,
                    .act_dma_addr               = act_dma_addr,
                    .vtcm_f32_act               = vtcm_f32_act,
                    .vtcm_f32_act_bytes_per_hvx = th_scratch,
                    .n_rows                     = (uint32_t) n_rows,
                    .n_pairs_padded             = n_pairs_padded,
                    .k_block                    = (uint32_t) k_block,
                    .step_pairs                 = step_pairs,
                };
                work_queue_run(ctx->hvx_queue, transfer_activation_chunk_row_pair_worker_fn, &rp_state, n_hvx);
                return;
            }
        }

        // Calculate step rows parameters for column-chunked dma pipelining
        uint32_t dma_step_rows = 2;
        uint32_t dma_step_rows_shift = 1;
        if (vtcm_f32_act_bytes > 0) {
            size_t thread_scratch_bytes = hex_align_down(fastdiv(vtcm_f32_act_bytes, act_hvx_div), 128);
            size_t thread_scratch_elements = thread_scratch_bytes / sizeof(float);
            size_t dma_step_rows_max = fastdiv(thread_scratch_elements / 2, k_div);
            if (dma_step_rows_max >= 4) {
                dma_step_rows = 4;
                dma_step_rows_shift = 2;
            }
        }

        activation_transfer_col_chunk_state_t col_state;
        col_state.dst = dst;
        col_state.act_dma_addr = act_dma_addr;
        col_state.n_rows = n_rows;
        col_state.k_block = k_block;
        col_state.k_stride = k_stride;
        col_state.k_valid = k_valid;
        col_state.n_col_chunks = n_hvx;
        col_state.n_hvx_div = *act_hvx_div;
        col_state.vtcm_f32_act = vtcm_f32_act;
        col_state.vtcm_f32_act_bytes = vtcm_f32_act_bytes;
        col_state.dma_step_rows = dma_step_rows;
        col_state.dma_step_rows_shift = dma_step_rows_shift;

        work_queue_run(ctx->hvx_queue, transfer_activation_chunk_col_chunk_worker_fn, &col_state, n_hvx);
        return;
    }

    assert(k_block % HTP_MM_HMX_TILE_N_COLS == 0);

    size_t n_tot_chunks      = n_rows;
    size_t n_chunks_per_task = (n_hvx == 1) ? n_tot_chunks : 32;  // must be multiple of 32 to ensure correct destination address

    activation_transfer_task_state_t state;
    state.n_tasks            = (n_hvx == 1) ? 1 : hmx_ceil_div(n_tot_chunks, 32);
    state.n_tot_chunks       = n_tot_chunks;
    state.n_chunks_per_task  = n_chunks_per_task;
    state.dst                = dst;
    state.act_dma_addr       = act_dma_addr;
    state.k_block            = k_block;
    state.k_stride           = k_stride;
    state.k_valid            = k_valid;
    state.vtcm_f32_act       = vtcm_f32_act;
    state.act_elem_size      = act_elem_size;

    state.vtcm_f32_act_bytes_per_hvx = hex_align_down(fastdiv(vtcm_f32_act_bytes, act_hvx_div), 128);

    uint32_t dma_step_rows = 2;
    uint32_t dma_step_rows_shift = 1;
    if (state.vtcm_f32_act_bytes_per_hvx > 0) {
        size_t thread_scratch_elements = state.vtcm_f32_act_bytes_per_hvx / sizeof(float);
        size_t dma_step_rows_max = fastdiv(thread_scratch_elements / 2, k_div);
        if (dma_step_rows_max >= 4) {
            dma_step_rows = 4;
            dma_step_rows_shift = 2;
        }
    }
    state.dma_step_rows      = dma_step_rows;
    state.dma_step_rows_shift = dma_step_rows_shift;

    int active_hvx = hex_smin(n_hvx, (int)state.n_tasks);
    work_queue_run(ctx->hvx_queue, transfer_activation_chunk_worker_fn, &state, active_hvx);
}
// --- Async HMX matmul job (for pipeline overlap) ---

typedef struct {
    __fp16 *       output;
    const __fp16 * activation;
    const __fp16 * weight;
    const __fp16 * scales;
    uint32_t       n_row_tiles;
    uint32_t       n_col_tiles;
    uint32_t       n_dot_tiles;
} hmx_matmul_job_t;

static void hmx_matmul_worker_fn(const htp_thread_t * th, void * data) {
    hmx_matmul_job_t * job = (hmx_matmul_job_t *) data;
    FARF(HIGH, "hmx-mm-job: n_row_tiles %u n_col_tiles %u n_dot_tiles %u", job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles);
    core_dot_chunk_fp16(job->output, job->activation, job->weight, job->scales, job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles);
}

typedef struct {
    dma_data dst_src;
    uint32_t dst_stride;
    uint32_t src_stride;
    uint32_t width;
    uint32_t height;
} hmx_dma_fetch_job_t;

static void hmx_dma_fetch_worker_fn(const htp_thread_t * th, void * data) {
    const hmx_dma_fetch_job_t * job = (const hmx_dma_fetch_job_t *) data;
    dma_queue_push(th->dma_q, job->dst_src, job->dst_stride, job->src_stride, job->width, job->height);
    dma_queue_pop(th->dma_q);
}

static inline void hmx_matmul_job_init(hmx_matmul_job_t * job,
                                       __fp16 *           output,
                                       const __fp16 *     activation,
                                       const __fp16 *     weight,
                                       const __fp16 *     scales,
                                       uint32_t           n_row_tiles,
                                       uint32_t           n_col_tiles,
                                       uint32_t           n_dot_tiles) {
    job->output      = output;
    job->activation  = activation;
    job->weight      = weight;
    job->scales      = scales;
    job->n_row_tiles = n_row_tiles;
    job->n_col_tiles = n_col_tiles;
    job->n_dot_tiles = n_dot_tiles;
}

typedef struct {
    __fp16 *      dst;
    const float * gate_ptr;
    const float * up_ptr;
    uint32_t      n_rows;
    uint32_t      k_block;
    uint32_t      gate_stride;
    uint32_t      up_stride;
    uint32_t      k_valid;
    uint32_t      n_tasks;
} activation_swiglu_transfer_state_t;

static void transfer_activation_swiglu_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) th;
    const activation_swiglu_transfer_state_t * st = (const activation_swiglu_transfer_state_t *) data;
    const uint32_t n_pairs = HTP_MM_HMX_TILE_N_ROWS / 2u;
    const uint32_t total_pairs = hmx_ceil_div((int) st->n_rows, HTP_MM_HMX_TILE_N_ROWS) * n_pairs;
    for (uint32_t p = i; p < total_pairs; p += n) {
        const uint32_t r  = p * 2u;
        const bool r0_ok  = (r < st->n_rows);
        const bool r1_ok  = (r + 1u < st->n_rows);
        const float * g0  = r0_ok ? (st->gate_ptr + (size_t) r * st->gate_stride) : NULL;
        const float * u0  = r0_ok ? (st->up_ptr   + (size_t) r * st->up_stride)   : NULL;
        const float * g1  = r1_ok ? (st->gate_ptr + (size_t) (r + 1u) * st->gate_stride) : NULL;
        const float * u1  = r1_ok ? (st->up_ptr   + (size_t) (r + 1u) * st->up_stride)   : NULL;
        transfer_activation_row_pair_fp32_swiglu_to_fp16(
            st->dst, g0, u0, g1, u1, r, st->k_block, st->k_valid, r0_ok, r1_ok);
    }
}

typedef struct {
    __fp16 *   dst;
    dma_addr_t gate_addr;
    dma_addr_t up_addr;
    uint8_t *  vtcm_scratch;
    size_t     th_scratch_bytes;
    uint32_t   n_rows;
    uint32_t   n_k_tiles;
    uint32_t   k_tiles_per_hvx;
    uint32_t   gate_stride_bytes;
    uint32_t   up_stride_bytes;
} activation_swiglu_kchunk_dma_state_t;

static void transfer_activation_swiglu_kchunk_dma_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    const activation_swiglu_kchunk_dma_state_t * st = (const activation_swiglu_kchunk_dma_state_t *) data;
    const uint32_t kt0 = i * st->k_tiles_per_hvx;
    const uint32_t kt1 = MIN(kt0 + st->k_tiles_per_hvx, st->n_k_tiles);
    if (kt0 >= kt1) {
        return;
    }
    const uint32_t n_kt       = kt1 - kt0;
    const uint32_t n_rows     = st->n_rows;
    const size_t   slice_b    = (size_t) n_kt * 32u * sizeof(float); // 128B aligned
    const size_t   tensor_b   = (size_t) n_rows * slice_b;
    uint8_t *      vtcm_g     = st->vtcm_scratch + (size_t) i * st->th_scratch_bytes;
    uint8_t *      vtcm_u     = vtcm_g + tensor_b;
    const size_t   k_byte_off = (size_t) kt0 * 32u * sizeof(float);

    dma_queue * dma_q = th->dma_q;
    dma_queue_push(dma_q, dma_make_data(vtcm_g, st->gate_addr + k_byte_off),
                   slice_b, st->gate_stride_bytes, slice_b, n_rows);
    dma_queue_push(dma_q, dma_make_data(vtcm_u, st->up_addr + k_byte_off),
                   slice_b, st->up_stride_bytes, slice_b, n_rows);
    dma_queue_pop(dma_q);
    dma_queue_pop(dma_q);

    const uint32_t n_k_tiles    = st->n_k_tiles;
    const uint32_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64u;
    const uint32_t n_pairs      = HTP_MM_HMX_TILE_N_ROWS / 2u;
    const uint32_t total_pairs  = hmx_ceil_div((int) n_rows, HTP_MM_HMX_TILE_N_ROWS) * n_pairs;
    const uint32_t slice_floats = n_kt * 32u;
    const float *  g_base       = (const float *) vtcm_g;
    const float *  u_base       = (const float *) vtcm_u;

    for (uint32_t p = 0u; p < total_pairs; ++p) {
        const uint32_t r     = p * 2u;
        const uint32_t r0    = r / HTP_MM_HMX_TILE_N_ROWS;
        const uint32_t r1    = r % HTP_MM_HMX_TILE_N_ROWS;
        const bool     r0_ok = (r < n_rows);
        const bool     r1_ok = (r + 1u < n_rows);
        HVX_Vector * restrict tile_ptr =
            (HVX_Vector *) (st->dst + (size_t) r0 * n_k_tiles * HTP_MM_HMX_TILE_N_ELMS) +
            (r1 / 2u) + (size_t) kt0 * tile_vstride;

        if (r0_ok && r1_ok) {
            transfer_activation_row_pair_fp32_swiglu_main(
                tile_ptr, tile_vstride,
                g_base + (size_t) r * slice_floats,
                u_base + (size_t) r * slice_floats,
                g_base + (size_t) (r + 1u) * slice_floats,
                u_base + (size_t) (r + 1u) * slice_floats,
                n_kt);
        } else if (r0_ok) {
            transfer_activation_row_pair_fp32_swiglu_single(
                tile_ptr, tile_vstride,
                g_base + (size_t) r * slice_floats,
                u_base + (size_t) r * slice_floats,
                n_kt, true);
        } else {
            const HVX_Vector v_zero = Q6_V_vzero();
            for (uint32_t c0 = 0u; c0 < n_kt; ++c0) {
                *tile_ptr = v_zero;
                tile_ptr += tile_vstride;
            }
        }
    }
}

static void transfer_activation_chunk_swiglu_threaded(
        struct htp_context * ctx,
        __fp16 * dst,
        dma_addr_t gate_addr,
        dma_addr_t up_addr,
        void * vtcm_scratch,
        size_t vtcm_scratch_bytes,
        uint32_t n_rows,
        uint32_t k_block,
        uint32_t gate_stride,
        uint32_t up_stride,
        uint32_t k_valid,
        uint32_t n_hvx) {
    // Fast K-chunked VTCM-DMA path: splits k_tiles across all n_hvx threads (full 8-thread
    // utilization even for small M like M=1..7) and pulls gate/up via 2D DMA into vtcm_scratch
    // instead of unbuffered HVX L2 loads.
    if (vtcm_scratch != NULL && n_hvx > 1u && n_rows > 0u && n_rows <= 32u &&
        k_valid == k_block && (k_block & 31u) == 0u) {
        const uint32_t n_k_tiles       = k_block / 32u;
        const uint32_t n_tasks         = MIN(n_hvx, n_k_tiles);
        const uint32_t k_tiles_per_hvx = (n_k_tiles + n_tasks - 1u) / n_tasks;
        const size_t   th_bytes        = hex_align_up(2u * (size_t) n_rows * (size_t) k_tiles_per_hvx * 32u * sizeof(float), 128);
        if ((size_t) n_tasks * th_bytes <= vtcm_scratch_bytes) {
            activation_swiglu_kchunk_dma_state_t dst_st = {
                .dst               = dst,
                .gate_addr         = gate_addr,
                .up_addr           = up_addr,
                .vtcm_scratch      = (uint8_t *) vtcm_scratch,
                .th_scratch_bytes  = th_bytes,
                .n_rows            = n_rows,
                .n_k_tiles         = n_k_tiles,
                .k_tiles_per_hvx   = k_tiles_per_hvx,
                .gate_stride_bytes = gate_stride * (uint32_t) sizeof(float),
                .up_stride_bytes   = up_stride * (uint32_t) sizeof(float),
            };
            work_queue_run(ctx->hvx_queue, transfer_activation_swiglu_kchunk_dma_worker_fn, &dst_st, n_tasks);
            return;
        }
    }

    const float * gate_ptr = (const float *) (uintptr_t) gate_addr;
    const float * up_ptr   = (const float *) (uintptr_t) up_addr;
    const uint32_t total_pairs = hmx_ceil_div((int) n_rows, HTP_MM_HMX_TILE_N_ROWS) * (HTP_MM_HMX_TILE_N_ROWS / 2u);
    const uint32_t n_tasks = MIN(n_hvx, total_pairs);
    activation_swiglu_transfer_state_t st = {
        .dst         = dst,
        .gate_ptr    = gate_ptr,
        .up_ptr      = up_ptr,
        .n_rows      = n_rows,
        .k_block     = k_block,
        .gate_stride = gate_stride,
        .up_stride   = up_stride,
        .k_valid     = k_valid,
        .n_tasks     = n_tasks,
    };
    if (n_tasks <= 1u) {
        transfer_activation_swiglu_worker_fn(NULL, 1u, 0u, &st);
    } else {
        work_queue_run(ctx->hvx_queue, transfer_activation_swiglu_worker_fn, &st, n_tasks);
    }
}

// Stage-2 >=8 MiB VTCM (v81/v85) bootstrap prologue: cap the first column chunk (nc0) on
// large-K narrow-M pipelined HMX matmuls so A0 finishes DMA during activation prep and
// wakes HMX early (and splits 1-chunk serial ops into 2 overlapped chunks), while keeping
// all steady-state chunks at full n_chunk. Strictly no-op on <8 MiB VTCM (v73..v79).
static inline size_t hmx_choose_nc0_cols(size_t n, size_t n_chunk_cols, int m, int k, size_t vtcm_budget) {
    const size_t full0 = hex_smin(n, n_chunk_cols);
    if (vtcm_budget < 8u * 1024u * 1024u || m > 32 || k < 2048) {
        return full0;
    }
    // On >8 MiB VTCM (e.g. 12 MiB v85), large-K (>= 4096) ops still pay a heavy A0
    // prologue even at n_chunk_cols in [256, 512); cap chunk 0 to 128 cols to wake HMX early.
    if (vtcm_budget > 8u * 1024u * 1024u && k >= 4096 && n_chunk_cols >= 256u && n >= 256u) {
        if (n <= n_chunk_cols) {
            const size_t half = hex_align_down(n / 2u, HTP_MM_HMX_TILE_N_COLS);
            return (half >= 128u && half < n) ? half : full0;
        }
        return 128u;
    }
    if (n_chunk_cols < 512u || n < 512u) {
        return full0;
    }
    if (n <= n_chunk_cols) {
        const size_t half = hex_align_down(n / 2u, HTP_MM_HMX_TILE_N_COLS);
        return (half >= 256u && half < n) ? half : full0;
    }
    return 256u;
}

static inline size_t hmx_chunk_col_start(int i, size_t nc0_cols, size_t n_chunk_cols) {
    return (i == 0) ? 0u : (nc0_cols + (size_t) (i - 1) * n_chunk_cols);
}

static inline size_t hmx_chunk_col_len(int i, size_t n, size_t nc0_cols, size_t n_chunk_cols) {
    const size_t start = hmx_chunk_col_start(i, nc0_cols, n_chunk_cols);
    const size_t max_w = (i == 0) ? nc0_cols : n_chunk_cols;
    return (start < n) ? hex_smin(n - start, max_w) : 0u;
}

static int hmx_mm_2d_f32_ex(struct htp_context *ctx,
                                  dma_queue *weight_dma,
                                  float *restrict dst,
                                  dma_addr_t src2_addr,
                                  size_t src2_bytes,
                                  dma_addr_t act_dma_addr,
                                  dma_addr_t act_up_dma_addr,
                                  int act_up_stride,
                                  dma_addr_t weight,
                                  int m, int k, int n,
                                  int act_stride,
                                  uint32_t act_elem_size,  // 4=F32 src1, 2=F16 src1
                                  int weight_stride,
                                  int weight_type,
                                  int k_valid,
                                  int dst_stride,
                                  uint32_t src2_stride,
                                  int dst_cols,
                                  int m_chunk,
                                  int n_chunk,
                                  int pipeline,
                                  int n_hvx,
                                  int act_hvx,
                                  const struct fastdiv_values * act_hvx_div,
                                  const struct fastdiv_values * k_div,
                                  int tile_size,
                                  int aligned_tile_size,
                                  int vtcm_size,
                                  bool apply_gelu) {
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const bool is_tiled = (tile_size > 0);

    if (k % 32 != 0) {
        return -1;
    }
    if (!hex_is_aligned(dst, sizeof(float))) { return -1; }

    size_t row_stride = htp_tensor_get_row_size(weight_type, k);
    if (row_stride == 0) {
        return -1;
    }

    tiled_dequant_task_fn_t dequant_worker_fn = hmx_get_dequant_worker_fn(weight_type, is_tiled);

    const int n_k_tiles = k / HTP_MM_HMX_TILE_N_COLS;
    const int n_weight_tiles = k / htp_tensor_get_tile_k(weight_type);
    const struct fastdiv_values n_k_tiles_div = init_fastdiv_values(n_k_tiles);

    const size_t vec_dot_size = k * sizeof(__fp16);
    const size_t vtcm_budget  = ctx->vtcm_size;

    const uint32_t dma_dst_stride  = is_tiled ? aligned_tile_size : row_stride;
    const uint32_t dma_src_stride  = is_tiled ? tile_size : weight_stride;
    const uint32_t dma_width_bytes = is_tiled ? tile_size : row_stride;

    size_t m_chunk_n_rows = m_chunk;
    size_t n_chunk_n_cols = n_chunk;
    size_t vtcm_used      = vtcm_size;

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build(&L, HTP_MM_KERNEL_HMX_2D, weight_type, k, m_chunk_n_rows, n_chunk_n_cols, 1, pipeline, act_hvx, aligned_tile_size, src2_bytes);

    vtcm_used = L.total_bytes;
    if (vtcm_used > vtcm_budget) {
        FARF(ERROR, "hmx-mm-2d-precomputed: VTCM overflow: used %zu budget %zu, m %d k %d n %d mc %zu nc %zu",
             vtcm_used, vtcm_budget, m, k, n, m_chunk_n_rows, n_chunk_n_cols);
        return -1;
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    __fp16  *vtcm_weight_raw[2] = {
        VTCM_LAYOUT_PTR(__fp16, base, L.off_weight[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_weight[1], pipeline)
    };
    __fp16  *vtcm_f16_act    = VTCM_LAYOUT_PTR(__fp16, base, L.off_act);
    float   *vtcm_f32_act    = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);
    __fp16  *vtcm_output     = VTCM_LAYOUT_PTR(__fp16, base, L.off_dst[0]);
    void    *vtcm_scratch0   = VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]);
    void    *vtcm_scratch1   = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_scratch[1], pipeline);
    void    *vtcm_scratch2   = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_dst[1], pipeline);
    __fp16  *vtcm_scales     = VTCM_LAYOUT_PTR(__fp16, base, L.off_scales);

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));  // scale: 1.0, bias: 0.0 in FP16

    const bool has_bias      = (src2_bytes > 0 && src2_addr != 0);
    float   *vtcm_bias       = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_bias, has_bias);
    if (has_bias) {
        dma_queue_push(weight_dma, dma_make_data(vtcm_bias, src2_addr), hex_align_up(src2_bytes, 128), 0, src2_bytes, 1);
        dma_queue_pop(weight_dma);
    }

    FARF(HIGH, "hmx-mm-2d: m %d k %d n %d wtype %d mc %zu nc %zu vtcm %zu/%zu",
         m, k, n, weight_type, m_chunk_n_rows, n_chunk_n_cols, vtcm_used, vtcm_budget);

    const size_t nc0_cols = pipeline ? hmx_choose_nc0_cols((size_t) n, n_chunk_n_cols, m, k, vtcm_budget)
                                     : hex_smin((size_t) n, n_chunk_n_cols);
    const int n_chunk_cnt = (n > 0)
        ? (((size_t) n > nc0_cols) ? (1 + hmx_ceil_div((size_t) n - nc0_cols, n_chunk_n_cols)) : 1)
        : 0;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    if (n_chunk_cnt == 0) {
        return 0;
    }

    const int overlap_min_k = (vtcm_budget >= 8u * 1024u * 1024u) ? 2048 : 8192;

    if (pipeline) {
        // --- Asynchronous Pipelined Loop ---
        hmx_matmul_job_t job_slots[2];  // persistent double-buffered job descriptors
        void *vtcm_raw_bufs[4] = {
            vtcm_weight_raw[0],
            vtcm_weight_raw[1],
            dequant_worker_fn ? vtcm_weight_raw[0] : vtcm_scratch0,
            dequant_worker_fn ? vtcm_weight_raw[1] : vtcm_scratch1,
        };
        void *vtcm_weight_bufs[4] = {
            dequant_worker_fn ? vtcm_scratch0 : vtcm_weight_raw[0],
            dequant_worker_fn ? vtcm_scratch1 : vtcm_weight_raw[1],
            vtcm_scratch0,
            vtcm_scratch1,
        };
        void *vtcm_output_bufs[2] = { vtcm_output, vtcm_scratch2 };

        const size_t min_act_f32_bytes = hex_align_up((size_t) act_hvx * HTP_MM_DMA_ACT_MULTIPLIER * (size_t) k * sizeof(float), 128);
        const size_t scratch_act_bytes = L.scratch_bytes[0] + L.scratch_bytes[1];
        // Overlap A0 via hmx_queue when K >= 2048 (>=8 MiB VTCM) or K >= 8192 (<8 MiB VTCM).
        // SwiGLU activation transfer (act_up_dma_addr != 0) stages gate/up in vtcm_scratch0
        // (disjoint from vtcm_weight_raw[0] fetched by a0_fetch_job) when it fits, or reads directly,
        // so it overlaps A0 DMA unconditionally without requiring scratch_act_bytes >= min_act_f32_bytes.
        const bool   overlap_act_weight = (ctx->hmx_queue != NULL) && (n > 0) && (k >= overlap_min_k) &&
                                          ((act_up_dma_addr != 0) || (scratch_act_bytes >= min_act_f32_bytes));

        for (size_t mr = 0; mr < m; mr += m_chunk_n_rows) {
            const size_t n_rows = hex_smin(m - mr, m_chunk_n_rows);
            hmx_dma_fetch_job_t a0_fetch_job;

            if (overlap_act_weight) {
                // Overlap A0 weight DMA (on hmx_queue's own HW thread DMA engine) with activation prep
                const size_t   n_cols_A0 = hmx_chunk_col_len(0, (size_t) n, nc0_cols, n_chunk_n_cols);
                const uint32_t height_A0 = is_tiled ? hmx_ceil_div(n_cols_A0, 32) * n_weight_tiles : n_cols_A0;
                a0_fetch_job = (hmx_dma_fetch_job_t) {
                    .dst_src    = dma_make_data(vtcm_raw_bufs[0], weight),
                    .dst_stride = dma_dst_stride,
                    .src_stride = dma_src_stride,
                    .width      = dma_width_bytes,
                    .height     = height_A0,
                };
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_dma_fetch_worker_fn, &a0_fetch_job));
            }

            if (act_up_dma_addr != 0) {
                // vtcm_scratch0 is disjoint from vtcm_weight_raw[0] (used by a0_fetch_job) and vtcm_f16_act.
                transfer_activation_chunk_swiglu_threaded(
                    ctx, vtcm_f16_act,
                    act_dma_addr    + (size_t) mr * act_stride    * sizeof(float),
                    act_up_dma_addr + (size_t) mr * act_up_stride * sizeof(float),
                    vtcm_scratch0, L.scratch_bytes[0],
                    (uint32_t) n_rows, (uint32_t) k, (uint32_t) act_stride, (uint32_t) act_up_stride,
                    (uint32_t) k_valid, (uint32_t) n_hvx);
            } else {
                struct activation_transfer_params act_params = {
                    .ctx = ctx,
                    .dst = vtcm_f16_act,
                    .act_dma_addr = act_dma_addr + (size_t) mr * act_stride * act_elem_size,  // byte offset (F16/F32)
                    .n_rows = (int) n_rows,
                    .k_block = k,
                    .k_stride = act_stride,
                    .n_hvx = act_hvx,
                    .act_hvx_div = act_hvx_div,
                    .k_div = k_div,
                    .k_valid = k_valid,
                    .vtcm_f32_act = overlap_act_weight ? (float *) vtcm_scratch0 : vtcm_f32_act,
                    .vtcm_f32_act_bytes = overlap_act_weight ? scratch_act_bytes : L.act_f32_bytes,
                    .act_elem_size = act_elem_size,
                };
                transfer_activation_chunk_threaded(&act_params);
            }

            if (!overlap_act_weight) {
                // Prologue: push A0 on main thread's DMA queue
                const size_t   n_cols_A0 = hmx_chunk_col_len(0, (size_t) n, nc0_cols, n_chunk_n_cols);
                const uint32_t height_A0 = is_tiled ? hmx_ceil_div(n_cols_A0, 32) * n_weight_tiles : n_cols_A0;
                dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[0], weight),
                               dma_dst_stride, dma_src_stride, dma_width_bytes, height_A0);
            }

            if (1 < n_chunk_cnt) {
                const size_t   nc_A1     = hmx_chunk_col_start(1, nc0_cols, n_chunk_n_cols);
                const size_t   n_cols_A1 = hmx_chunk_col_len(1, (size_t) n, nc0_cols, n_chunk_n_cols);
                const uint32_t height_A1 = is_tiled ? hmx_ceil_div(n_cols_A1, 32) * n_weight_tiles : n_cols_A1;
                dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[1], weight + nc_A1 * weight_stride),
                               dma_dst_stride, dma_src_stride, dma_width_bytes, height_A1);
            }

            // Main loop: pop A_i -> dequantize A_i -> push A_{i+2} -> submit C_i -> wait C_{i-1} and store D_{i-1}
            for (int i = 0; i < n_chunk_cnt; ++i) {
                const size_t nc     = hmx_chunk_col_start(i, nc0_cols, n_chunk_n_cols);
                const size_t n_cols = hmx_chunk_col_len(i, (size_t) n, nc0_cols, n_chunk_n_cols);

                // 1. pop A_i
                void * curr_raw;
                if (i == 0 && overlap_act_weight) {
                    hmx_queue_pop(ctx->hmx_queue);
                    curr_raw = vtcm_raw_bufs[0];
                } else {
                    curr_raw = (void *) dma_queue_pop(weight_dma).dst;
                }

                // 2. dequantize A_i
                dequantize_tiled_weight_chunk_to_fp16_tiles(
                    ctx, vtcm_weight_bufs[i % 4], curr_raw,
                    n_cols, k, row_stride, weight_type,
                    n_k_tiles, n_k_tiles_div, dequant_worker_fn, n_hvx);

                // 3. push A_{i+2} (if i+2 < n_chunk_cnt)
                if (i + 2 < n_chunk_cnt) {
                    const size_t   nc_p2     = hmx_chunk_col_start(i + 2, nc0_cols, n_chunk_n_cols);
                    const size_t   n_cols_p2 = hmx_chunk_col_len(i + 2, (size_t) n, nc0_cols, n_chunk_n_cols);
                    const uint32_t height_p2 = is_tiled ? hmx_ceil_div(n_cols_p2, 32) * n_weight_tiles : n_cols_p2;
                    dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[(i + 2) % 4], weight + nc_p2 * weight_stride),
                                   dma_dst_stride, dma_src_stride, dma_width_bytes, height_p2);
                }

                // 4. submit C_i
                hmx_matmul_job_init(&job_slots[i % 2], (__fp16 *) vtcm_output_bufs[i % 2],
                                    (__fp16 *) vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[i % 4],
                                    vtcm_scales, hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS),
                                    hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS), k / HTP_MM_HMX_TILE_N_ROWS);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job_slots[i % 2]));

                // 5. wait C_{i-1} and store D_{i-1} (multi-thread HVX, parallel with C_i)
                if (i > 0) {
                    hmx_queue_pop(ctx->hmx_queue);
                    const size_t nc_prev     = hmx_chunk_col_start(i - 1, nc0_cols, n_chunk_n_cols);
                    const size_t n_cols_prev = hmx_chunk_col_len(i - 1, (size_t) n, nc0_cols, n_chunk_n_cols);
                    float *output_chunk = dst + (mr * dst_stride + nc_prev);
                    const float *bias_chunk = has_bias ? (vtcm_bias + mr * src2_stride + nc_prev) : NULL;
                    int chunk_dst_cols = dst_cols - (int)nc_prev;
                    if (chunk_dst_cols > 0) {
                        transfer_output_chunk_threaded_ex(ctx, output_chunk, bias_chunk, vtcm_output_bufs[(i - 1) % 2], n_rows, n_cols_prev, dst_stride, src2_stride, chunk_dst_cols, n_hvx, apply_gelu);
                    }
                }
            }

            // Epilogue: wait C_{last} and store D_{last}
            hmx_queue_pop(ctx->hmx_queue);
            const size_t nc_last     = hmx_chunk_col_start(n_chunk_cnt - 1, nc0_cols, n_chunk_n_cols);
            const size_t n_cols_last = hmx_chunk_col_len(n_chunk_cnt - 1, (size_t) n, nc0_cols, n_chunk_n_cols);
            float *output_chunk = dst + (mr * dst_stride + nc_last);
            const float *bias_chunk = has_bias ? (vtcm_bias + mr * src2_stride + nc_last) : NULL;
            int chunk_dst_cols = dst_cols - (int)nc_last;
            if (chunk_dst_cols > 0) {
                transfer_output_chunk_threaded_ex(ctx, output_chunk, bias_chunk, vtcm_output_bufs[(n_chunk_cnt - 1) % 2], n_rows, n_cols_last, dst_stride, src2_stride, chunk_dst_cols, n_hvx, apply_gelu);
            }
        }
    } else {
        // --- Synchronous loop (m <= 32 or fallback) ---
        hmx_matmul_job_t job;
        void *vtcm_raw_bufs[2] = { vtcm_weight_raw[0], dequant_worker_fn ? vtcm_weight_raw[0] : vtcm_scratch0 };
        void *vtcm_weight_bufs[2] = { dequant_worker_fn ? vtcm_scratch0 : vtcm_weight_raw[0], vtcm_scratch0 };

        const size_t min_act_f32_bytes = hex_align_up((size_t) act_hvx * HTP_MM_DMA_ACT_MULTIPLIER * (size_t) k * sizeof(float), 128);
        const bool   overlap_act_weight = (ctx->hmx_queue != NULL) && (n > 0) && (k >= overlap_min_k) && (L.scratch_bytes[0] >= min_act_f32_bytes);

        for (size_t mr = 0; mr < m; mr += m_chunk_n_rows) {
            const size_t n_rows = hex_smin(m - mr, m_chunk_n_rows);
            hmx_dma_fetch_job_t a0_fetch_job;

            if (overlap_act_weight) {
                const size_t n_cols = hex_smin(n, n_chunk_n_cols);
                const uint32_t height = is_tiled ? hmx_ceil_div(n_cols, 32) * n_weight_tiles : n_cols;
                a0_fetch_job = (hmx_dma_fetch_job_t) {
                    .dst_src    = dma_make_data(vtcm_raw_bufs[0], weight),
                    .dst_stride = dma_dst_stride,
                    .src_stride = dma_src_stride,
                    .width      = dma_width_bytes,
                    .height     = height,
                };
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_dma_fetch_worker_fn, &a0_fetch_job));
            }

            if (act_up_dma_addr != 0) {
                // vtcm_scratch0 is disjoint from vtcm_weight_raw[0] (used by a0_fetch_job) and vtcm_f16_act.
                transfer_activation_chunk_swiglu_threaded(
                    ctx, vtcm_f16_act,
                    act_dma_addr    + (size_t) mr * act_stride    * sizeof(float),
                    act_up_dma_addr + (size_t) mr * act_up_stride * sizeof(float),
                    vtcm_scratch0, L.scratch_bytes[0],
                    (uint32_t) n_rows, (uint32_t) k, (uint32_t) act_stride, (uint32_t) act_up_stride,
                    (uint32_t) k_valid, (uint32_t) n_hvx);
            } else {
                struct activation_transfer_params act_params = {
                    .ctx = ctx,
                    .dst = vtcm_f16_act,
                    .act_dma_addr = act_dma_addr + (size_t) mr * act_stride * act_elem_size,  // byte offset (F16/F32)
                    .n_rows = (int) n_rows,
                    .k_block = k,
                    .k_stride = act_stride,
                    .n_hvx = act_hvx,
                    .act_hvx_div = act_hvx_div,
                    .k_div = k_div,
                    .k_valid = k_valid,
                    .vtcm_f32_act = overlap_act_weight ? (float *) vtcm_scratch0 : vtcm_f32_act,
                    .vtcm_f32_act_bytes = overlap_act_weight ? L.scratch_bytes[0] : L.act_f32_bytes,
                    .act_elem_size = act_elem_size,
                };
                transfer_activation_chunk_threaded(&act_params);
            }

            // A0: Pre-fetch the first weight chunk (nc = 0)
            if (!overlap_act_weight && n > 0) {
                const size_t n_cols = hex_smin(n, n_chunk_n_cols);
                const uint32_t height = is_tiled ? hmx_ceil_div(n_cols, 32) * n_weight_tiles : n_cols;
                dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[0], weight), dma_dst_stride, dma_src_stride, dma_width_bytes, height);
            }

            for (int i = 0; i < n_chunk_cnt; ++i) {
                const size_t nc = (size_t) i * n_chunk_n_cols;
                const size_t n_cols = hex_smin(n - nc, n_chunk_n_cols);
                const size_t n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);
                const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

                // A: Wait for weight DMA
                void * curr_raw;
                if (i == 0 && overlap_act_weight) {
                    hmx_queue_pop(ctx->hmx_queue);
                    curr_raw = vtcm_raw_bufs[0];
                } else {
                    curr_raw = (void *) dma_queue_pop(weight_dma).dst;
                }

                // B: Weight Dequantize (Threaded)
                dequantize_tiled_weight_chunk_to_fp16_tiles(
                    ctx, vtcm_weight_bufs[i % 2], curr_raw,
                    n_cols, k, row_stride, weight_type,
                    n_k_tiles, n_k_tiles_div, dequant_worker_fn, n_hvx);

                // Start weight DMA for the next chunk early
                const size_t nc_next = nc + n_chunk_n_cols;
                if (nc_next < n) {
                    const size_t n_cols_next = hex_smin(n - nc_next, n_chunk_n_cols);
                    const uint32_t height_next = is_tiled ? hmx_ceil_div(n_cols_next, 32) * n_weight_tiles : n_cols_next;
                    dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[(i + 1) % 2], weight + nc_next * weight_stride), dma_dst_stride, dma_src_stride, dma_width_bytes, height_next);
                }

                // C: HMX Compute (Queue-based)
                hmx_matmul_job_init(&job, vtcm_output, vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[i % 2], vtcm_scales, n_row_tiles, n_col_tiles, k / HTP_MM_HMX_TILE_N_ROWS);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job));
                hmx_queue_pop(ctx->hmx_queue);

                // D: Output Store
                float *output_chunk = dst + (mr * dst_stride + nc);
                const float *bias_chunk = has_bias ? (vtcm_bias + mr * src2_stride + nc) : NULL;
                int chunk_dst_cols = dst_cols - (int)nc;
                if (chunk_dst_cols > 0) {
                    transfer_output_chunk_threaded_ex(ctx, output_chunk, bias_chunk, vtcm_output, n_rows, n_cols, dst_stride, src2_stride, chunk_dst_cols, n_hvx, apply_gelu);
                }
            }
        }
    }

    return 0;
}

static int hmx_mm_2d_f32(struct htp_context *ctx,
                         dma_queue *weight_dma,
                         float *restrict dst,
                         dma_addr_t src2_addr,
                         size_t src2_bytes,
                         dma_addr_t act_dma_addr,
                         dma_addr_t weight,
                         int m, int k, int n,
                         int act_stride,
                         uint32_t act_elem_size,
                         int weight_stride,
                         int weight_type,
                         int k_valid,
                         int dst_stride,
                         uint32_t src2_stride,
                         int dst_cols,
                         int m_chunk,
                         int n_chunk,
                         int pipeline,
                         int n_hvx,
                         int act_hvx,
                         const struct fastdiv_values * act_hvx_div,
                         const struct fastdiv_values * k_div,
                         int tile_size,
                         int aligned_tile_size,
                         int vtcm_size) {
    return hmx_mm_2d_f32_ex(
        ctx, weight_dma, dst, src2_addr, src2_bytes, act_dma_addr, 0, 0, weight,
        m, k, n, act_stride, act_elem_size, weight_stride, weight_type, k_valid,
        dst_stride, src2_stride, dst_cols, m_chunk, n_chunk, pipeline, n_hvx,
        act_hvx, act_hvx_div, k_div, tile_size, aligned_tile_size, vtcm_size, false);
}

typedef struct {
    HVX_Vector *       dst_tiles;
    const HVX_Vector * gate_tiles;
    const HVX_Vector * up_tiles;
    uint32_t           n_tiles;
    uint32_t           n_valid_rows;
    uint32_t           n_tasks;
} hmx_ffn_tiles_swiglu_state_t;

static void hmx_ffn_tiles_swiglu_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) th;
    (void) n;
    const hmx_ffn_tiles_swiglu_state_t * st = (const hmx_ffn_tiles_swiglu_state_t *) data;
    if (i >= st->n_tasks) return;
    const uint32_t base = st->n_tiles / st->n_tasks;
    const uint32_t rem  = st->n_tiles % st->n_tasks;
    const uint32_t t0   = (i < rem) ? i * (base + 1u) : rem * (base + 1u) + (i - rem) * base;
    const uint32_t cnt  = base + (i < rem ? 1u : 0u);
    if (cnt > 0u) {
        hvx_hmx_tiles_swiglu_f16_span(
            st->dst_tiles  + (size_t) t0 * 16u,
            st->gate_tiles + (size_t) t0 * 16u,
            st->up_tiles   + (size_t) t0 * 16u,
            cnt, st->n_valid_rows);
    }
}

typedef struct {
    float *        dst;
    const __fp16 * vtcm_gate;
    const __fp16 * vtcm_up;
    uint32_t       n_rows;
    uint32_t       n_cols;
    uint32_t       dst_stride;
    uint32_t       dst_cols;
    uint32_t       n_tasks;
    bool           col_split;
} hmx_nx_swiglu_out_state_t;

static void hmx_nx_swiglu_out_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    const hmx_nx_swiglu_out_state_t * st = (const hmx_nx_swiglu_out_state_t *) data;
    if (i >= st->n_tasks) return;
    struct htp_thread_trace * tr = th ? th->trace : NULL;
    if (st->col_split) {
        const uint32_t n_blocks = st->n_cols / HTP_MM_HMX_TILE_N_COLS;
        const uint32_t base     = n_blocks / st->n_tasks;
        const uint32_t rem      = n_blocks % st->n_tasks;
        const uint32_t b0       = (i < rem) ? i * (base + 1u) : rem * (base + 1u) + (i - rem) * base;
        const uint32_t b_cnt    = base + (i < rem ? 1u : 0u);
        if (b_cnt == 0u) return;
        const uint32_t c_first  = b0 * HTP_MM_HMX_TILE_N_COLS;
        const uint32_t c_len    = b_cnt * HTP_MM_HMX_TILE_N_COLS;
        const int rem_dst_cols  = (int) st->dst_cols - (int) c_first;
        if (rem_dst_cols <= 0) return;
        if (tr) htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) c_first);
        hvx_hmx_tiles_swiglu_to_f32_col_chunk(
            st->dst + c_first,
            st->vtcm_gate + (size_t) b0 * HTP_MM_HMX_TILE_N_ELMS,
            st->vtcm_up   + (size_t) b0 * HTP_MM_HMX_TILE_N_ELMS,
            0u, st->n_rows, c_len, st->n_cols, st->dst_stride, (uint32_t) rem_dst_cols);
        if (tr) htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) c_first);
        return;
    }
    const uint32_t n_pairs = (st->n_rows + 1u) / 2u;
    const uint32_t base    = n_pairs / st->n_tasks;
    const uint32_t rem     = n_pairs % st->n_tasks;
    const uint32_t p0      = (i < rem) ? i * (base + 1u) : rem * (base + 1u) + (i - rem) * base;
    const uint32_t p_cnt   = base + (i < rem ? 1u : 0u);
    if (p_cnt == 0u) return;
    const uint32_t r0  = p0 * 2u;
    const uint32_t cnt = MIN(p_cnt * 2u, st->n_rows - r0);
    if (tr) htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) r0);
    hvx_hmx_tiles_swiglu_to_f32_chunk(
        st->dst + (size_t) r0 * st->dst_stride,
        st->vtcm_gate, st->vtcm_up, r0, cnt, st->n_cols, st->dst_stride, st->dst_cols);
    if (tr) htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) r0);
}

static inline void hmx_nx_swiglu_store_chunk(
        struct htp_context * ctx,
        float * dst,
        const __fp16 * vtcm_gate,
        const __fp16 * vtcm_up,
        uint32_t n_rows,
        uint32_t n_cols,
        uint32_t dst_stride,
        uint32_t dst_cols,
        int n_hvx) {
    const uint32_t n_pairs  = (n_rows + 1u) / 2u;
    const uint32_t n_blocks = n_cols / HTP_MM_HMX_TILE_N_COLS;
    const bool col_split    = (n_hvx > 1) && (n_pairs < (uint32_t) n_hvx) && (n_blocks > n_pairs);
    const uint32_t o_tasks  = col_split ? MIN((uint32_t) n_hvx, n_blocks) : MIN((uint32_t) n_hvx, n_pairs);
    hmx_nx_swiglu_out_state_t ost = {
        .dst        = dst,
        .vtcm_gate  = vtcm_gate,
        .vtcm_up    = vtcm_up,
        .n_rows     = n_rows,
        .n_cols     = n_cols,
        .dst_stride = dst_stride,
        .dst_cols   = dst_cols,
        .n_tasks    = o_tasks,
        .col_split  = col_split,
    };
    if (o_tasks <= 1u) {
        hmx_nx_swiglu_out_worker_fn(NULL, 1u, 0u, &ost);
    } else {
        work_queue_run(ctx->hvx_queue, hmx_nx_swiglu_out_worker_fn, &ost, o_tasks);
    }
}

// HTP_MM_VARIANT_NX_SWIGLU: src0=gate_w, src1=up_w, src2=act -> dst0=swiglu(gate_w@act, up_w@act).
static int hmx_mm_nx_swiglu_2d_f32(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
    struct htp_context * ctx = octx->ctx;
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const struct htp_tensor * restrict gate_w = octx->src[0];
    const struct htp_tensor * restrict up_w   = octx->src[1];
    const struct htp_tensor * restrict act    = octx->src[2];
    const struct htp_tensor * restrict dst    = octx->dsts[0];
    if (!gate_w || !up_w || !act || !dst || !kparams->pipeline || !ctx->hmx_queue) {
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        return HTP_STATUS_INVAL_PARAMS;
    }

    const int tile_size         = kparams->tile_size;
    const int aligned_tile_size = kparams->aligned_tile_size;
    const bool is_tiled         = (tile_size > 0);
    const int weight_type       = (int) gate_w->type;
    const int k                 = is_tiled ? (int) hex_round_up(gate_w->ne[0], HTP_MM_HMX_TILE_N_COLS) : (int) act->ne[0];
    const int k_valid           = (int) act->ne[0];
    const int n_ff              = (int) gate_w->ne[1];
    const int m                 = (int) (act->ne[1] * act->ne[2] * act->ne[3]);
    const uint32_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const int act_stride        = (int) (act->nb[1] / act_elem_size);
    const int dst_stride        = (int) (dst->nb[1] / sizeof(float));
    if ((k & 31) != 0 || (n_ff & 31) != 0) {
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        return HTP_STATUS_NO_SUPPORT;
    }

    const size_t row_stride = htp_tensor_get_row_size(weight_type, k);
    if (row_stride == 0) {
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        return HTP_STATUS_NO_SUPPORT;
    }

    const int n_k_tiles      = k / HTP_MM_HMX_TILE_N_COLS;
    const int n_weight_tiles = k / htp_tensor_get_tile_k(weight_type);
    const struct fastdiv_values n_k_tiles_div = init_fastdiv_values(n_k_tiles);
    tiled_dequant_task_fn_t dequant_fn = hmx_get_dequant_worker_fn(weight_type, is_tiled);

    const int m_chunk = kparams->m_chunk;
    const int n_chunk = kparams->n_chunk;
    const int n_hvx   = (int) octx->n_hvx;
    const int act_hvx = kparams->n_act_hvx;
    if (m_chunk <= 0 || n_chunk <= 0 || (n_chunk & 31) != 0) {
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build(&L, HTP_MM_KERNEL_HMX_2D, weight_type, k, m_chunk, n_chunk, 1, 1, act_hvx, aligned_tile_size, 0);
    if (L.total_bytes > ctx->vtcm_size) {
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    int m_start = 0, m_rows = m;
    if (ctx->mdev.count > 1) {
        const bool can_split = htp_tensor_can_row_partition(act, act_elem_size) && htp_tensor_can_row_partition(dst, sizeof(float));
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition((uint32_t) m, can_split ? 1 : 0, ctx->mdev.idx, ctx->mdev.count, &ctx->mdev.count_div);
        m_start = (int) range.start;
        m_rows  = (int) range.count;
    }

    const size_t off_dst2          = hex_align_up(L.total_bytes, HTP_MM_HMX_TILE_SIZE);
    const size_t pipe3_total_bytes = off_dst2 + L.output_area_bytes;
    const size_t off_dst3          = hex_align_up(pipe3_total_bytes, HTP_MM_HMX_TILE_SIZE);
    const size_t pipe4_total_bytes = off_dst3 + L.output_area_bytes;
    const size_t nc0_cols          = hmx_choose_nc0_cols((size_t) n_ff, (size_t) n_chunk, m_rows, k, ctx->vtcm_size);
    const int    n_chunks          = (n_ff > 0)
        ? (((size_t) n_ff > nc0_cols) ? (1 + hmx_ceil_div((size_t) n_ff - nc0_cols, (size_t) n_chunk)) : 1)
        : 0;
    const bool   use_pipe4         = (n_chunks >= 2) && (pipe4_total_bytes <= ctx->vtcm_size);
    const bool   use_pipe3         = (!use_pipe4) && (n_chunks >= 2) && (pipe3_total_bytes <= ctx->vtcm_size);

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    void    * vtcm_raw[2]     = { VTCM_LAYOUT_PTR(void, base, L.off_weight[0]), VTCM_LAYOUT_PTR(void, base, L.off_weight[1]) };
    void    * vtcm_scratch[2] = { VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]), VTCM_LAYOUT_PTR(void, base, L.off_scratch[1]) };
    void    * vtcm_w[2]       = {
        dequant_fn ? vtcm_scratch[0] : vtcm_raw[0],
        dequant_fn ? vtcm_scratch[1] : vtcm_raw[1],
    };
    __fp16  * vtcm_act    = VTCM_LAYOUT_PTR(__fp16, base, L.off_act);
    float   * vtcm_act_f32= VTCM_LAYOUT_PTR(float,  base, L.off_act_f32);
    __fp16  * vtcm_out[4] = {
        VTCM_LAYOUT_PTR(__fp16, base, L.off_dst[0]),
        VTCM_LAYOUT_PTR(__fp16, base, L.off_dst[1]),
        (use_pipe4 || use_pipe3) ? VTCM_LAYOUT_PTR(__fp16, base, off_dst2) : NULL,
        use_pipe4                ? VTCM_LAYOUT_PTR(__fp16, base, off_dst3) : NULL,
    };
    __fp16  * vtcm_scales = VTCM_LAYOUT_PTR(__fp16, base, L.off_scales);
    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
    if (m_rows == 0 || n_chunks == 0) return HTP_STATUS_OK;

    const uint32_t dma_dst_s = is_tiled ? (uint32_t) aligned_tile_size : (uint32_t) row_stride;
    const uint32_t dma_src_s = is_tiled ? (uint32_t) tile_size : (uint32_t) gate_w->nb[1];
    const uint32_t dma_w     = is_tiled ? (uint32_t) tile_size : (uint32_t) row_stride;
    dma_queue * weight_dma   = ctx->dma[0];
    hmx_matmul_job_t jobs[2];

    const size_t min_act_f32_bytes = hex_align_up((size_t) act_hvx * HTP_MM_DMA_ACT_MULTIPLIER * (size_t) k * sizeof(float), 128);
    const size_t scratch_act_bytes = L.scratch_bytes[0] + L.scratch_bytes[1];
    const int    overlap_min_k     = (ctx->vtcm_size >= 8u * 1024u * 1024u) ? 2048 : 8192;
    const bool   overlap_act_weight = (k >= overlap_min_k) && (scratch_act_bytes >= min_act_f32_bytes);

    // Ping-pong raw/weight slots per stream (gate & up):
    // - Quantized (dequant_fn != NULL): raw[0/1] freed right after dequant, w[0/1] in scratch[0/1]
    // - Direct F16 (dequant_fn == NULL): alternate raw/scratch per stream so DMA(i+1) never aliases HMX(i)
    void * const raw_g[2] = { vtcm_raw[0], dequant_fn ? vtcm_raw[0] : vtcm_scratch[0] };
    void * const raw_u[2] = { vtcm_raw[1], dequant_fn ? vtcm_raw[1] : vtcm_scratch[1] };
    void * const w_g[2]   = { dequant_fn ? vtcm_scratch[0] : vtcm_raw[0], dequant_fn ? vtcm_scratch[0] : vtcm_scratch[0] };
    void * const w_u[2]   = { dequant_fn ? vtcm_scratch[1] : vtcm_raw[1], dequant_fn ? vtcm_scratch[1] : vtcm_scratch[1] };

    const size_t mr_end = (size_t) (m_start + m_rows);
    for (size_t mr = (size_t) m_start; mr < mr_end; mr += (size_t) m_chunk) {
        const size_t n_rows     = hex_smin(mr_end - mr, (size_t) m_chunk);
        const uint32_t n_rtiles = (uint32_t) hmx_ceil_div((int) n_rows, HTP_MM_HMX_TILE_N_ROWS);

        hmx_dma_fetch_job_t a0_fetch_job;
        if (overlap_act_weight) {
            const size_t   n_cols0  = hmx_chunk_col_len(0, (size_t) n_ff, nc0_cols, (size_t) n_chunk);
            const uint32_t n_ct0    = (uint32_t) hmx_ceil_div((int) n_cols0, HTP_MM_HMX_TILE_N_COLS);
            const uint32_t h_dma0   = is_tiled ? (uint32_t) (n_ct0 * (uint32_t) n_weight_tiles) : (uint32_t) n_cols0;
            a0_fetch_job = (hmx_dma_fetch_job_t) {
                .dst_src    = dma_make_data(raw_g[0], gate_w->data),
                .dst_stride = dma_dst_s,
                .src_stride = dma_src_s,
                .width      = dma_w,
                .height     = h_dma0,
            };
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_dma_fetch_worker_fn, &a0_fetch_job));
        }

        struct activation_transfer_params act_params = {
            .ctx = ctx, .dst = vtcm_act,
            .act_dma_addr = act->data + mr * (size_t) act_stride * act_elem_size,
            .n_rows = (int) n_rows, .k_block = k, .k_stride = act_stride,
            .n_hvx = act_hvx, .act_hvx_div = &kparams->div_n_act_hvx, .k_div = &kparams->div_ne00_padded,
            .k_valid = k_valid,
            .vtcm_f32_act       = overlap_act_weight ? (float *) vtcm_scratch[0] : vtcm_act_f32,
            .vtcm_f32_act_bytes = overlap_act_weight ? scratch_act_bytes : L.act_f32_bytes,
            .act_elem_size      = act_elem_size,
        };
        transfer_activation_chunk_threaded(&act_params);

        if (use_pipe4 || use_pipe3) {
            // 4-slot (preferred) or 3-slot multi-chunk pipeline:
            // - use_pipe4: two disjoint {gate, up} output pairs ({0,1} <-> {2,3}), so U_i is
            //   submitted right behind G_i before HVX SwiGLU+store of chunk i-1 runs, hiding
            //   SwiGLU+store behind BOTH G_i and U_i back-to-back.
            // - use_pipe3: 3 rotating output slots fallback when 4th buffer does not fit VTCM.
            const size_t   n_cols0 = hmx_chunk_col_len(0, (size_t) n_ff, nc0_cols, (size_t) n_chunk);
            const uint32_t n_ct0   = (uint32_t) hmx_ceil_div((int) n_cols0, HTP_MM_HMX_TILE_N_COLS);
            const uint32_t h_dma0  = is_tiled ? (uint32_t) (n_ct0 * (uint32_t) n_weight_tiles) : (uint32_t) n_cols0;
            if (!overlap_act_weight) {
                dma_queue_push(weight_dma, dma_make_data(raw_g[0], gate_w->data), dma_dst_s, dma_src_s, dma_w, h_dma0);
            }
            dma_queue_push(weight_dma, dma_make_data(raw_u[0], up_w->data), dma_dst_s, dma_src_s, dma_w, h_dma0);

            int    cur_g = 0, cur_u = 1, spare = 2;
            int    prev_g = 0, prev_u = 1;
            size_t prev_nc = 0, prev_n_cols = 0;

            for (int i = 0; i < n_chunks; ++i) {
                const size_t   nc       = hmx_chunk_col_start(i, nc0_cols, (size_t) n_chunk);
                const size_t   n_cols   = hmx_chunk_col_len(i, (size_t) n_ff, nc0_cols, (size_t) n_chunk);
                const uint32_t n_ctiles = (uint32_t) hmx_ceil_div((int) n_cols, HTP_MM_HMX_TILE_N_COLS);
                const int      s_cur    = i & 1;
                const int      s_nxt    = s_cur ^ 1;

                // 1. Receive gate_i, dequantize into w_g[s_cur], and prefetch gate_{i+1}
                void * raw_g_cur;
                if (i == 0 && overlap_act_weight) {
                    hmx_queue_pop(ctx->hmx_queue);
                    raw_g_cur = raw_g[0];
                } else {
                    raw_g_cur = (void *) dma_queue_pop(weight_dma).dst;
                }
                dequantize_tiled_weight_chunk_to_fp16_tiles(
                    ctx, w_g[s_cur], raw_g_cur, n_cols, k, row_stride, weight_type,
                    n_k_tiles, n_k_tiles_div, dequant_fn, n_hvx);
                if (i + 1 < n_chunks) {
                    const size_t   nc_nxt     = hmx_chunk_col_start(i + 1, nc0_cols, (size_t) n_chunk);
                    const size_t   n_cols_nxt = hmx_chunk_col_len(i + 1, (size_t) n_ff, nc0_cols, (size_t) n_chunk);
                    const uint32_t n_ct_nxt   = (uint32_t) hmx_ceil_div((int) n_cols_nxt, HTP_MM_HMX_TILE_N_COLS);
                    const uint32_t h_dma_nxt  = is_tiled ? (uint32_t) (n_ct_nxt * (uint32_t) n_weight_tiles) : (uint32_t) n_cols_nxt;
                    dma_queue_push(weight_dma,
                                   dma_make_data(raw_g[s_nxt], gate_w->data + (uint64_t) nc_nxt * (uint64_t) gate_w->nb[1]),
                                   dma_dst_s, dma_src_s, dma_w, h_dma_nxt);
                }

                // 2. Submit HMX G_i -> vtcm_out[cur_g]
                hmx_matmul_job_init(&jobs[0], vtcm_out[cur_g], vtcm_act, (__fp16 *) w_g[s_cur],
                                    vtcm_scales, n_rtiles, n_ctiles, (uint32_t) n_k_tiles);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &jobs[0]));

                // 3. Wait HMX U_{i-1} (frees w_u/jobs[1] and completes chunk i-1 output pair).
                //    In 3-slot mode, store chunk i-1 now before cur_u reuses prev_g.
                if (i > 0) {
                    hmx_queue_pop(ctx->hmx_queue);
                    if (!use_pipe4) {
                        hmx_nx_swiglu_store_chunk(
                            ctx,
                            (float *) (uintptr_t) dst->data + mr * (size_t) dst_stride + prev_nc,
                            vtcm_out[prev_g], vtcm_out[prev_u],
                            (uint32_t) n_rows, (uint32_t) prev_n_cols,
                            (uint32_t) dst_stride, (uint32_t) ((int) dst->ne[0] - (int) prev_nc),
                            n_hvx);
                    }
                }

                // 4. Receive up_i, dequantize into w_u[s_cur], and prefetch up_{i+1}
                void * raw_u_cur = (void *) dma_queue_pop(weight_dma).dst;
                dequantize_tiled_weight_chunk_to_fp16_tiles(
                    ctx, w_u[s_cur], raw_u_cur, n_cols, k, row_stride, weight_type,
                    n_k_tiles, n_k_tiles_div, dequant_fn, n_hvx);
                if (i + 1 < n_chunks) {
                    const size_t   nc_nxt     = hmx_chunk_col_start(i + 1, nc0_cols, (size_t) n_chunk);
                    const size_t   n_cols_nxt = hmx_chunk_col_len(i + 1, (size_t) n_ff, nc0_cols, (size_t) n_chunk);
                    const uint32_t n_ct_nxt   = (uint32_t) hmx_ceil_div((int) n_cols_nxt, HTP_MM_HMX_TILE_N_COLS);
                    const uint32_t h_dma_nxt  = is_tiled ? (uint32_t) (n_ct_nxt * (uint32_t) n_weight_tiles) : (uint32_t) n_cols_nxt;
                    dma_queue_push(weight_dma,
                                   dma_make_data(raw_u[s_nxt], up_w->data + (uint64_t) nc_nxt * (uint64_t) up_w->nb[1]),
                                   dma_dst_s, dma_src_s, dma_w, h_dma_nxt);
                }

                // 5. Submit HMX U_i -> vtcm_out[cur_u] (queued right behind G_i)
                hmx_matmul_job_init(&jobs[1], vtcm_out[cur_u], vtcm_act, (__fp16 *) w_u[s_cur],
                                    vtcm_scales, n_rtiles, n_ctiles, (uint32_t) n_k_tiles);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &jobs[1]));

                // 6. In 4-slot mode, store chunk i-1 while HMX runs G_i and U_i back-to-back
                if (i > 0 && use_pipe4) {
                    hmx_nx_swiglu_store_chunk(
                        ctx,
                        (float *) (uintptr_t) dst->data + mr * (size_t) dst_stride + prev_nc,
                        vtcm_out[prev_g], vtcm_out[prev_u],
                        (uint32_t) n_rows, (uint32_t) prev_n_cols,
                        (uint32_t) dst_stride, (uint32_t) ((int) dst->ne[0] - (int) prev_nc),
                        n_hvx);
                }

                // 7. Wait HMX G_i so jobs[0] & w_g[s_cur]/raw_g[s_cur] are free for chunk i+1
                hmx_queue_pop(ctx->hmx_queue);

                prev_g      = cur_g;
                prev_u      = cur_u;
                prev_nc     = nc;
                prev_n_cols = n_cols;

                if (use_pipe4) {
                    cur_g ^= 2;
                    cur_u ^= 2;
                } else {
                    const int next_g = spare;
                    const int next_u = cur_g;
                    const int next_s = cur_u;
                    cur_g = next_g;
                    cur_u = next_u;
                    spare = next_s;
                }
            }

            // Epilogue: wait U_{last} and store final chunk
            hmx_queue_pop(ctx->hmx_queue);
            hmx_nx_swiglu_store_chunk(
                ctx,
                (float *) (uintptr_t) dst->data + mr * (size_t) dst_stride + prev_nc,
                vtcm_out[prev_g], vtcm_out[prev_u],
                (uint32_t) n_rows, (uint32_t) prev_n_cols,
                (uint32_t) dst_stride, (uint32_t) ((int) dst->ne[0] - (int) prev_nc),
                n_hvx);
        } else {
            // Single-chunk (e.g. narrow MoE shared experts) or 2-buffer fallback
            for (int i = 0; i < n_chunks; ++i) {
                const size_t nc         = hmx_chunk_col_start(i, nc0_cols, (size_t) n_chunk);
                const size_t n_cols     = hmx_chunk_col_len(i, (size_t) n_ff, nc0_cols, (size_t) n_chunk);
                const uint32_t n_ctiles = (uint32_t) hmx_ceil_div((int) n_cols, HTP_MM_HMX_TILE_N_COLS);
                const uint32_t h_dma    = is_tiled ? (uint32_t) (n_ctiles * (uint32_t) n_weight_tiles) : (uint32_t) n_cols;

                if (!(i == 0 && overlap_act_weight)) {
                    dma_queue_push(weight_dma, dma_make_data(vtcm_raw[0], gate_w->data + (uint64_t) nc * (uint64_t) gate_w->nb[1]), dma_dst_s, dma_src_s, dma_w, h_dma);
                }
                dma_queue_push(weight_dma, dma_make_data(vtcm_raw[1], up_w->data + (uint64_t) nc * (uint64_t) up_w->nb[1]), dma_dst_s, dma_src_s, dma_w, h_dma);

                void * raw0;
                if (i == 0 && overlap_act_weight) {
                    hmx_queue_pop(ctx->hmx_queue);
                    raw0 = vtcm_raw[0];
                } else {
                    raw0 = (void *) dma_queue_pop(weight_dma).dst;
                }
                dequantize_tiled_weight_chunk_to_fp16_tiles(ctx, vtcm_w[0], raw0, n_cols, k, row_stride, weight_type, n_k_tiles, n_k_tiles_div, dequant_fn, n_hvx);
                hmx_matmul_job_init(&jobs[0], vtcm_out[0], vtcm_act, (__fp16 *) vtcm_w[0], vtcm_scales, n_rtiles, n_ctiles, (uint32_t) n_k_tiles);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &jobs[0]));

                void * raw1 = (void *) dma_queue_pop(weight_dma).dst;
                dequantize_tiled_weight_chunk_to_fp16_tiles(ctx, vtcm_w[1], raw1, n_cols, k, row_stride, weight_type, n_k_tiles, n_k_tiles_div, dequant_fn, n_hvx);
                hmx_matmul_job_init(&jobs[1], vtcm_out[1], vtcm_act, (__fp16 *) vtcm_w[1], vtcm_scales, n_rtiles, n_ctiles, (uint32_t) n_k_tiles);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &jobs[1]));

                hmx_queue_pop(ctx->hmx_queue);
                hmx_queue_pop(ctx->hmx_queue);

                hmx_nx_swiglu_store_chunk(
                    ctx,
                    (float *) (uintptr_t) dst->data + mr * (size_t) dst_stride + nc,
                    vtcm_out[0], vtcm_out[1],
                    (uint32_t) n_rows, (uint32_t) n_cols,
                    (uint32_t) dst_stride, (uint32_t) ((int) dst->ne[0] - (int) nc),
                    n_hvx);
            }
        }
    }
    return HTP_STATUS_OK;
}

// HTP_MM_VARIANT_FFN_SWIGLU / HTP_MM_VARIANT_FFN_SWIGLU_SGATE:
//   src0=gate_w [K,N_ff], src1=up_w [K,N_ff], src2=down_w [N_ff,D_out], src3=act [K,M],
//   optional src4=gate_inp_w [K,1] (F32) -> dst0=ffn_out [D_out,M], optional dst1=shared_gate [1,M].
// Single-pass M <= 32: keeps gate/up HMX FP16 tiles + SwiGLU FP16 activation 100% resident in VTCM,
// eliminating 3-4 DSP ops and all intermediate DDR/dcache round-trips per layer.
typedef struct {
    __fp16 *      vtcm_f16_act;
    const float * vtcm_sgate_a;
    uint32_t      sgate_a_elms;
    uint32_t      k_up;
    int           m;
} hmx_ffn_sgate_pack_state_t;

static __attribute__((noinline)) void hmx_ffn_sgate_pack_worker_fn(
        const htp_thread_t * thread, unsigned int nth, unsigned int ith, void * data) {
    (void) thread;
    const hmx_ffn_sgate_pack_state_t * st = (const hmx_ffn_sgate_pack_state_t *) data;
    const uint32_t total_pairs = HTP_MM_HMX_TILE_N_ROWS / 2u;
    const uint32_t p_begin     = (ith * total_pairs) / nth;
    const uint32_t p_end       = ((ith + 1u) * total_pairs) / nth;
    for (uint32_t p = p_begin; p < p_end; ++p) {
        const int r = (int) (p * 2u);
        const bool r0_ok = (r < st->m);
        const bool r1_ok = (r + 1 < st->m);
        const float * row0 = r0_ok ? (st->vtcm_sgate_a + (size_t) r * st->sgate_a_elms) : NULL;
        const float * row1 = r1_ok ? (st->vtcm_sgate_a + (size_t) (r + 1) * st->sgate_a_elms) : NULL;
        transfer_activation_row_pair_fp32_to_fp16(
            st->vtcm_f16_act, row0, row1, (uint32_t) r, st->k_up, st->k_up, r0_ok, r1_ok);
    }
}

static int hmx_mm_ffn_swiglu_2d_f32(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
    struct htp_context * ctx = octx->ctx;
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const bool has_sgate = (octx->op_params[15] == HTP_MM_VARIANT_FFN_SWIGLU_SGATE);
    const struct htp_tensor * restrict gate_w  = octx->src[0];
    const struct htp_tensor * restrict up_w    = octx->src[1];
    const struct htp_tensor * restrict down_w  = octx->src[2];
    const struct htp_tensor * restrict act     = octx->src[3];
    const struct htp_tensor * restrict sgate_w = has_sgate ? octx->src[4] : NULL;
    const struct htp_tensor * restrict dst     = octx->dsts[0];
    const struct htp_tensor * restrict sg_dst  = has_sgate ? octx->dsts[1] : NULL;

    if (!gate_w || !up_w || !down_w || !act || !dst || !kparams->pipeline) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (has_sgate && (!sgate_w || !sg_dst)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const int tile_size_up         = kparams->tile_size;
    const int aligned_tile_size_up = kparams->aligned_tile_size;
    const int tile_size_dn         = kparams->down_tile_size;
    const int aligned_tile_size_dn = kparams->down_aligned_tile_size;
    int       n_chunk_up           = kparams->n_chunk;
    int       n_chunk_dn           = kparams->down_n_chunk;
    const int n_hvx                = (int) octx->n_hvx;
    const int act_hvx              = kparams->n_act_hvx;

    if (tile_size_up <= 0 || tile_size_dn <= 0 || n_chunk_up <= 0 || n_chunk_dn <= 0) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const int wtype_up = (int) gate_w->type;
    const int wtype_dn = (int) down_w->type;
    const int k_up     = (int) gate_w->ne[0];
    const int n_ff     = (int) gate_w->ne[1];
    const int d_out    = (int) down_w->ne[1];
    const int m        = (int) (act->ne[1] * act->ne[2] * act->ne[3]);

    if (m <= 0 || m > HTP_MM_HMX_TILE_N_ROWS || (k_up & 31) != 0 || (n_ff & 31) != 0 || (d_out & 31) != 0) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (ctx->mdev.count > 1) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (wtype_up == HTP_TYPE_F32 || wtype_up == HTP_TYPE_BF16 ||
        wtype_dn == HTP_TYPE_F32 || wtype_dn == HTP_TYPE_BF16) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const int tile_k_up = htp_tensor_get_tile_k(wtype_up);
    const int tile_k_dn = htp_tensor_get_tile_k(wtype_dn);
    if (tile_k_up <= 0 || tile_k_dn <= 0 || (k_up % tile_k_up) != 0 || (n_ff % tile_k_dn) != 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const size_t row_stride_up = htp_tensor_get_row_size(wtype_up, k_up);
    const size_t row_stride_dn = htp_tensor_get_row_size(wtype_dn, n_ff);
    if (row_stride_up == 0 || row_stride_dn == 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    tiled_dequant_task_fn_t dequant_up = hmx_get_dequant_worker_fn(wtype_up, true);
    tiled_dequant_task_fn_t dequant_dn = hmx_get_dequant_worker_fn(wtype_dn, true);

    // Sub-chunk large single-shot quantized FFN phases so DMA, HVX dequant,
    // HMX matmul, and SwiGLU/output-store overlap instead of stalling on 1 mega-chunk.
    if (dequant_up != NULL && n_chunk_up >= 256 && n_ff >= 256) {
        n_chunk_up = 128;
    }
    if (dequant_dn != NULL && n_chunk_dn >= 1024 && d_out >= 1024) {
        n_chunk_dn = 512;
    }

    struct htp_mm_hmx_ffn_vtcm_layout F;
    htp_mm_hmx_ffn_vtcm_layout_build(
        &F, wtype_up, (uint32_t) k_up, (uint32_t) n_ff, (uint32_t) n_chunk_up,
        true, (uint32_t) act_hvx, (uint32_t) aligned_tile_size_up,
        wtype_dn, (uint32_t) n_chunk_dn, true, (uint32_t) aligned_tile_size_dn,
        (uint32_t) m, has_sgate);

    if (F.total_bytes > ctx->vtcm_size) {
        FARF(ERROR, "hmx-mm-ffn-swiglu: VTCM overflow %zu > %zu\n", F.total_bytes, ctx->vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base          = (uint8_t *) ctx->vtcm_base;
    __fp16  * const vtcm_scales   = VTCM_LAYOUT_PTR(__fp16, base, F.off_scales);
    __fp16  * const vtcm_act_down = VTCM_LAYOUT_PTR(__fp16, base, F.off_act_down);
    float   * const vtcm_sgate_w  = has_sgate ? VTCM_LAYOUT_PTR(float, base, F.off_sgate_w)   : NULL;
    float   * const vtcm_sgate_a  = has_sgate ? VTCM_LAYOUT_PTR(float, base, F.off_sgate_act) : NULL;
    uint8_t * const work_base     = base + F.off_work;

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));

    dma_queue * const weight_dma = ctx->dma[0];

    const int n_k_tiles_up = k_up / HTP_MM_HMX_TILE_N_COLS;
    const int n_w_tiles_up = k_up / tile_k_up;
    const struct fastdiv_values n_k_tiles_up_div = init_fastdiv_values(n_k_tiles_up);

    const int n_k_tiles_dn = n_ff / HTP_MM_HMX_TILE_N_COLS;
    const int n_w_tiles_dn = n_ff / tile_k_dn;
    const struct fastdiv_values n_k_tiles_dn_div = init_fastdiv_values(n_k_tiles_dn);

    const int n_chunk_cnt_dn = hmx_ceil_div(d_out, n_chunk_dn);
    const size_t dn_pref_slot_bytes = hex_round_up(
        (size_t) hmx_ceil_div(n_chunk_dn, HTP_MM_HMX_TILE_N_COLS) * (size_t) n_w_tiles_dn * (size_t) aligned_tile_size_dn,
        128);
    const size_t dn_pref_off0 = hex_align_up(F.total_bytes, 128);
    const size_t dn_pref_off1 = dn_pref_off0 + dn_pref_slot_bytes;
    const size_t dn_pref_end  = dn_pref_off1 + dn_pref_slot_bytes;
    const bool overlap_dn = (dequant_up != NULL) && (dequant_dn != NULL) &&
                            (n_chunk_cnt_dn >= 1) && (dn_pref_end <= ctx->vtcm_size);
    void * const dn_pref_buf[2] = {
        overlap_dn ? (void *) (base + dn_pref_off0) : NULL,
        overlap_dn ? (void *) (base + dn_pref_off1) : NULL,
    };

    // Phase 1 buffers (from F.L_up anchored at work_base)
    void   * up_raw[2] = { VTCM_LAYOUT_PTR(void, work_base, F.L_up.off_weight[0]),
                           VTCM_LAYOUT_PTR(void, work_base, F.L_up.off_weight[1]) };
    void   * up_wbuf[2] = {
        dequant_up ? VTCM_LAYOUT_PTR(void, work_base, F.L_up.off_scratch[0]) : up_raw[0],
        dequant_up ? VTCM_LAYOUT_PTR(void, work_base, F.L_up.off_scratch[1]) : up_raw[1],
    };
    __fp16 * vtcm_f16_act = VTCM_LAYOUT_PTR(__fp16, work_base, F.L_up.off_act);
    float  * vtcm_f32_act = VTCM_LAYOUT_PTR(float,  work_base, F.L_up.off_act_f32);
    __fp16 * up_out[2]    = { VTCM_LAYOUT_PTR(__fp16, work_base, F.L_up.off_dst[0]),
                              VTCM_LAYOUT_PTR(__fp16, work_base, F.L_up.off_dst[1]) };

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    // ---- Phase 0: Load cur (+ optional gate_inp_w) into VTCM and pack FP16 activation tiles ----
    const size_t k_row_bytes   = (size_t) k_up * sizeof(float);
    const size_t k_row_stride  = hex_round_up(k_row_bytes, 128);
    const uint32_t sgate_a_elms = (uint32_t) (k_row_stride / sizeof(float));

    const uint32_t up_dma_dst_s = (uint32_t) aligned_tile_size_up;
    const uint32_t up_dma_src_s = (uint32_t) tile_size_up;
    const uint32_t up_dma_w     = (uint32_t) tile_size_up;
    const uint32_t dn_dma_dst_s = (uint32_t) aligned_tile_size_dn;
    const uint32_t dn_dma_src_s = (uint32_t) tile_size_dn;
    const uint32_t dn_dma_w     = (uint32_t) tile_size_dn;

    const int n_up_chunks = hmx_ceil_div(n_ff, n_chunk_up);
    bool prefetched_up0 = false;

    if (has_sgate) {
        if (act->nb[1] == k_row_bytes && k_row_stride == k_row_bytes) {
            dma_queue_push(weight_dma, dma_make_data(vtcm_sgate_a, act->data),
                           (size_t) m * k_row_bytes, (size_t) m * k_row_bytes, (size_t) m * k_row_bytes, 1u);
        } else {
            dma_queue_push(weight_dma, dma_make_data(vtcm_sgate_a, act->data),
                           k_row_stride, act->nb[1], k_row_bytes, (uint32_t) m);
        }
        dma_queue_push(weight_dma, dma_make_data(vtcm_sgate_w, sgate_w->data),
                       k_row_stride, sgate_w->nb[1], k_row_bytes, 1u);

        // Overlap Phase 1 chunk-0 gate_w & up_w DMA with Phase 0 HVX activation packing:
        // up_raw[0..1] (Group B of F.L_up) are disjoint from vtcm_sgate_a, vtcm_sgate_w, and vtcm_f16_act.
        if (dequant_up != NULL && n_up_chunks > 0) {
            const size_t n_cols0  = hex_smin((size_t) n_ff, (size_t) n_chunk_up);
            const uint32_t h_dma0 = (uint32_t) (n_cols0 / HTP_MM_HMX_TILE_N_COLS) * (uint32_t) n_w_tiles_up;
            dma_queue_push(weight_dma, dma_make_data(up_raw[0], gate_w->data),
                           up_dma_dst_s, up_dma_src_s, up_dma_w, h_dma0);
            dma_queue_push(weight_dma, dma_make_data(up_raw[1], up_w->data),
                           up_dma_dst_s, up_dma_src_s, up_dma_w, h_dma0);
            prefetched_up0 = true;
        }

        dma_queue_pop(weight_dma); // cur ready in vtcm_sgate_a

        const uint32_t pack_tasks = MIN((uint32_t) n_hvx, (uint32_t) (HTP_MM_HMX_TILE_N_ROWS / 2u));
        hmx_ffn_sgate_pack_state_t pk = {
            .vtcm_f16_act = vtcm_f16_act,
            .vtcm_sgate_a = vtcm_sgate_a,
            .sgate_a_elms = sgate_a_elms,
            .k_up         = (uint32_t) k_up,
            .m            = m,
        };
        if (pack_tasks <= 1u) {
            hmx_ffn_sgate_pack_worker_fn(NULL, 1u, 0u, &pk);
        } else {
            work_queue_run(ctx->hvx_queue, hmx_ffn_sgate_pack_worker_fn, &pk, pack_tasks);
        }
        dma_queue_pop(weight_dma); // sgate_w ready in vtcm_sgate_w
    } else {
        const uint32_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
        const int act_stride         = (int) (act->nb[1] / act_elem_size);
        struct activation_transfer_params act_params = {
            .ctx = ctx, .dst = vtcm_f16_act, .act_dma_addr = act->data,
            .n_rows = m, .k_block = k_up, .k_stride = act_stride,
            .n_hvx = act_hvx, .act_hvx_div = &kparams->div_n_act_hvx, .k_div = &kparams->div_ne00_padded,
            .k_valid = k_up, .vtcm_f32_act = vtcm_f32_act, .vtcm_f32_act_bytes = F.L_up.act_f32_bytes,
            .act_elem_size = act_elem_size,
        };
        transfer_activation_chunk_threaded(&act_params);
    }

    // ---- Phase 1: gate_w + up_w -> HMX -> zero-copy VTCM SwiGLU -> vtcm_act_down ----
    hmx_matmul_job_t jobs[2];
    if (dequant_up != NULL && n_up_chunks > 0) {
        // Pipelined quantized Phase 1: prefetch next chunk's gate/up (or Phase 2's
        // first 2 down_w chunks on the final iteration) immediately after dequant
        // finishes reading up_raw[0..1], overlapping DMA with HMX + SwiGLU.
        if (!prefetched_up0) {
            const size_t n_cols0  = hex_smin((size_t) n_ff, (size_t) n_chunk_up);
            const uint32_t h_dma0 = (uint32_t) (n_cols0 / HTP_MM_HMX_TILE_N_COLS) * (uint32_t) n_w_tiles_up;
            dma_queue_push(weight_dma, dma_make_data(up_raw[0], gate_w->data),
                           up_dma_dst_s, up_dma_src_s, up_dma_w, h_dma0);
            dma_queue_push(weight_dma, dma_make_data(up_raw[1], up_w->data),
                           up_dma_dst_s, up_dma_src_s, up_dma_w, h_dma0);
        }

        for (int ci = 0; ci < n_up_chunks; ++ci) {
            const size_t nc         = (size_t) ci * (size_t) n_chunk_up;
            const size_t n_cols     = hex_smin((size_t) n_ff - nc, (size_t) n_chunk_up);
            const uint32_t n_ctiles = (uint32_t) (n_cols / HTP_MM_HMX_TILE_N_COLS);
            const bool has_next_up  = (ci + 1 < n_up_chunks);
            const size_t nc_next    = nc + (size_t) n_chunk_up;
            const uint32_t h_next   = has_next_up
                ? (uint32_t) (hex_smin((size_t) n_ff - nc_next, (size_t) n_chunk_up) / HTP_MM_HMX_TILE_N_COLS) * (uint32_t) n_w_tiles_up
                : 0u;

            void * raw0 = (void *) dma_queue_pop(weight_dma).dst;
            dequantize_tiled_weight_chunk_to_fp16_tiles(
                ctx, up_wbuf[0], raw0, n_cols, k_up, row_stride_up, wtype_up,
                n_k_tiles_up, n_k_tiles_up_div, dequant_up, n_hvx);
            if (has_next_up) {
                dma_queue_push(weight_dma, dma_make_data(up_raw[0], gate_w->data + nc_next * gate_w->nb[1]),
                               up_dma_dst_s, up_dma_src_s, up_dma_w, h_next);
            } else if (overlap_dn) {
                const size_t d_cols0 = hex_smin((size_t) d_out, (size_t) n_chunk_dn);
                const uint32_t dh0   = (uint32_t) (hmx_ceil_div((int) d_cols0, 32) * n_w_tiles_dn);
                dma_queue_push(weight_dma, dma_make_data(dn_pref_buf[0], down_w->data),
                               dn_dma_dst_s, dn_dma_src_s, dn_dma_w, dh0);
            }
            hmx_matmul_job_init(&jobs[0], up_out[0], vtcm_f16_act, (__fp16 *) up_wbuf[0],
                                vtcm_scales, 1u, n_ctiles, (uint32_t) n_k_tiles_up);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &jobs[0]));

            void * raw1 = (void *) dma_queue_pop(weight_dma).dst;
            dequantize_tiled_weight_chunk_to_fp16_tiles(
                ctx, up_wbuf[1], raw1, n_cols, k_up, row_stride_up, wtype_up,
                n_k_tiles_up, n_k_tiles_up_div, dequant_up, n_hvx);
            if (has_next_up) {
                dma_queue_push(weight_dma, dma_make_data(up_raw[1], up_w->data + nc_next * up_w->nb[1]),
                               up_dma_dst_s, up_dma_src_s, up_dma_w, h_next);
            } else if (overlap_dn && n_chunk_cnt_dn > 1) {
                const size_t d_cols1 = hex_smin((size_t) d_out - (size_t) n_chunk_dn, (size_t) n_chunk_dn);
                const uint32_t dh1   = (uint32_t) (hmx_ceil_div((int) d_cols1, 32) * n_w_tiles_dn);
                dma_queue_push(weight_dma, dma_make_data(dn_pref_buf[1], down_w->data + (size_t) n_chunk_dn * down_w->nb[1]),
                               dn_dma_dst_s, dn_dma_src_s, dn_dma_w, dh1);
            }
            hmx_matmul_job_init(&jobs[1], up_out[1], vtcm_f16_act, (__fp16 *) up_wbuf[1],
                                vtcm_scales, 1u, n_ctiles, (uint32_t) n_k_tiles_up);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &jobs[1]));

            // Overlap shared_gate = sigmoid(gate_inp_w @ cur) on main thread while HMX executes gate & up!
            if (has_sgate && ci == 0) {
                hvx_mm_sigmoid_1row_f32(
                    (float *) (uintptr_t) sg_dst->data, (uint32_t) (sg_dst->nb[1] / sizeof(float)),
                    vtcm_sgate_w, vtcm_sgate_a, sgate_a_elms, (uint32_t) k_up, (uint32_t) m);
            }

            hmx_queue_pop(ctx->hmx_queue);
            hmx_queue_pop(ctx->hmx_queue);

            const uint32_t tile_off = (uint32_t) (nc / HTP_MM_HMX_TILE_N_COLS);
            const uint32_t sw_tasks = MIN((uint32_t) n_hvx, n_ctiles);
            hmx_ffn_tiles_swiglu_state_t sw = {
                .dst_tiles    = (HVX_Vector *) (vtcm_act_down + (size_t) tile_off * HTP_MM_HMX_TILE_N_ELMS),
                .gate_tiles   = (const HVX_Vector *) up_out[0],
                .up_tiles     = (const HVX_Vector *) up_out[1],
                .n_tiles      = n_ctiles,
                .n_valid_rows = (uint32_t) m,
                .n_tasks      = sw_tasks,
            };
            if (sw_tasks <= 1u || n_ctiles <= 2u) {
                hvx_hmx_tiles_swiglu_f16_span(sw.dst_tiles, sw.gate_tiles, sw.up_tiles, sw.n_tiles, sw.n_valid_rows);
            } else {
                work_queue_run(ctx->hvx_queue, hmx_ffn_tiles_swiglu_worker_fn, &sw, sw_tasks);
            }
        }
    } else {
        for (size_t nc = 0; nc < (size_t) n_ff; nc += (size_t) n_chunk_up) {
            const size_t n_cols     = hex_smin((size_t) n_ff - nc, (size_t) n_chunk_up);
            const uint32_t n_ctiles = (uint32_t) (n_cols / HTP_MM_HMX_TILE_N_COLS);
            const uint32_t h_dma    = n_ctiles * (uint32_t) n_w_tiles_up;

            dma_queue_push(weight_dma, dma_make_data(up_raw[0], gate_w->data + nc * gate_w->nb[1]),
                           up_dma_dst_s, up_dma_src_s, up_dma_w, h_dma);
            dma_queue_push(weight_dma, dma_make_data(up_raw[1], up_w->data   + nc * up_w->nb[1]),
                           up_dma_dst_s, up_dma_src_s, up_dma_w, h_dma);

            void * raw0 = (void *) dma_queue_pop(weight_dma).dst;
            dequantize_tiled_weight_chunk_to_fp16_tiles(
                ctx, up_wbuf[0], raw0, n_cols, k_up, row_stride_up, wtype_up,
                n_k_tiles_up, n_k_tiles_up_div, dequant_up, n_hvx);
            hmx_matmul_job_init(&jobs[0], up_out[0], vtcm_f16_act, (__fp16 *) up_wbuf[0],
                                vtcm_scales, 1u, n_ctiles, (uint32_t) n_k_tiles_up);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &jobs[0]));

            void * raw1 = (void *) dma_queue_pop(weight_dma).dst;
            dequantize_tiled_weight_chunk_to_fp16_tiles(
                ctx, up_wbuf[1], raw1, n_cols, k_up, row_stride_up, wtype_up,
                n_k_tiles_up, n_k_tiles_up_div, dequant_up, n_hvx);
            hmx_matmul_job_init(&jobs[1], up_out[1], vtcm_f16_act, (__fp16 *) up_wbuf[1],
                                vtcm_scales, 1u, n_ctiles, (uint32_t) n_k_tiles_up);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &jobs[1]));

            // Overlap shared_gate = sigmoid(gate_inp_w @ cur) on main thread while HMX executes gate & up!
            if (has_sgate && nc == 0u) {
                hvx_mm_sigmoid_1row_f32(
                    (float *) (uintptr_t) sg_dst->data, (uint32_t) (sg_dst->nb[1] / sizeof(float)),
                    vtcm_sgate_w, vtcm_sgate_a, sgate_a_elms, (uint32_t) k_up, (uint32_t) m);
            }

            hmx_queue_pop(ctx->hmx_queue);
            hmx_queue_pop(ctx->hmx_queue);

            const uint32_t tile_off = (uint32_t) (nc / HTP_MM_HMX_TILE_N_COLS);
            const uint32_t sw_tasks = MIN((uint32_t) n_hvx, n_ctiles);
            hmx_ffn_tiles_swiglu_state_t sw = {
                .dst_tiles    = (HVX_Vector *) (vtcm_act_down + (size_t) tile_off * HTP_MM_HMX_TILE_N_ELMS),
                .gate_tiles   = (const HVX_Vector *) up_out[0],
                .up_tiles     = (const HVX_Vector *) up_out[1],
                .n_tiles      = n_ctiles,
                .n_valid_rows = (uint32_t) m,
                .n_tasks      = sw_tasks,
            };
            if (sw_tasks <= 1u || n_ctiles <= 2u) {
                hvx_hmx_tiles_swiglu_f16_span(sw.dst_tiles, sw.gate_tiles, sw.up_tiles, sw.n_tiles, sw.n_valid_rows);
            } else {
                work_queue_run(ctx->hvx_queue, hmx_ffn_tiles_swiglu_worker_fn, &sw, sw_tasks);
            }
        }
    }

    // ---- Phase 2: down_w @ vtcm_act_down -> dst[0] (pipelined HMX, reusing work_base via F.L_dn) ----
    __fp16 * dn_weight_raw[2] = { VTCM_LAYOUT_PTR(__fp16, work_base, F.L_dn.off_weight[0]),
                                  VTCM_LAYOUT_PTR(__fp16, work_base, F.L_dn.off_weight[1]) };
    void   * dn_scratch0 = VTCM_LAYOUT_PTR(void,   work_base, F.L_dn.off_scratch[0]);
    void   * dn_scratch1 = VTCM_LAYOUT_PTR(void,   work_base, F.L_dn.off_scratch[1]);
    __fp16 * dn_out[2]   = { VTCM_LAYOUT_PTR(__fp16, work_base, F.L_dn.off_dst[0]),
                             VTCM_LAYOUT_PTR(__fp16, work_base, F.L_dn.off_dst[1]) };

    void * dn_raw_bufs[4] = {
        dn_weight_raw[0], dn_weight_raw[1],
        dequant_dn ? (void *) dn_weight_raw[0] : dn_scratch0,
        dequant_dn ? (void *) dn_weight_raw[1] : dn_scratch1,
    };
    void * dn_w_bufs[4] = {
        dequant_dn ? dn_scratch0 : (void *) dn_weight_raw[0],
        dequant_dn ? dn_scratch1 : (void *) dn_weight_raw[1],
        dn_scratch0, dn_scratch1,
    };

    const int dst_stride        = (int) (dst->nb[1] / sizeof(float));
    float * const dst_ptr       = (float *) (uintptr_t) dst->data;

    if (!overlap_dn) {
        if (n_chunk_cnt_dn > 0) {
            const size_t n_cols0 = hex_smin((size_t) d_out, (size_t) n_chunk_dn);
            const uint32_t h0    = (uint32_t) (hmx_ceil_div((int) n_cols0, 32) * n_w_tiles_dn);
            dma_queue_push(weight_dma, dma_make_data(dn_raw_bufs[0], down_w->data),
                           dn_dma_dst_s, dn_dma_src_s, dn_dma_w, h0);
        }
        if (n_chunk_cnt_dn > 1) {
            const size_t n_cols1 = hex_smin((size_t) d_out - (size_t) n_chunk_dn, (size_t) n_chunk_dn);
            const uint32_t h1    = (uint32_t) (hmx_ceil_div((int) n_cols1, 32) * n_w_tiles_dn);
            dma_queue_push(weight_dma, dma_make_data(dn_raw_bufs[1], down_w->data + (size_t) n_chunk_dn * down_w->nb[1]),
                           dn_dma_dst_s, dn_dma_src_s, dn_dma_w, h1);
        }
    }

    for (int i = 0; i < n_chunk_cnt_dn; ++i) {
        const size_t nc     = (size_t) i * (size_t) n_chunk_dn;
        const size_t nc_p2  = nc + 2u * (size_t) n_chunk_dn;
        const size_t n_cols = hex_smin((size_t) d_out - nc, (size_t) n_chunk_dn);

        void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;
        dequantize_tiled_weight_chunk_to_fp16_tiles(
            ctx, dn_w_bufs[i & 3], curr_raw, n_cols, n_ff, row_stride_dn, wtype_dn,
            n_k_tiles_dn, n_k_tiles_dn_div, dequant_dn, n_hvx);

        if (i + 2 < n_chunk_cnt_dn) {
            const size_t n_cols_p2 = hex_smin((size_t) d_out - nc_p2, (size_t) n_chunk_dn);
            const uint32_t h_p2    = (uint32_t) (hmx_ceil_div((int) n_cols_p2, 32) * n_w_tiles_dn);
            dma_queue_push(weight_dma, dma_make_data(dn_raw_bufs[(i + 2) & 3], down_w->data + nc_p2 * down_w->nb[1]),
                           dn_dma_dst_s, dn_dma_src_s, dn_dma_w, h_p2);
        }

        hmx_matmul_job_init(&jobs[i & 1], dn_out[i & 1], vtcm_act_down, (__fp16 *) dn_w_bufs[i & 3],
                            vtcm_scales, 1u, (uint32_t) hmx_ceil_div((int) n_cols, HTP_MM_HMX_TILE_N_COLS),
                            (uint32_t) n_k_tiles_dn);
        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &jobs[i & 1]));

        if (i > 0) {
            hmx_queue_pop(ctx->hmx_queue);
            const size_t nc_prev = (size_t) (i - 1) * (size_t) n_chunk_dn;
            const size_t n_cols_prev = hex_smin((size_t) d_out - nc_prev, (size_t) n_chunk_dn);
            transfer_output_chunk_threaded(ctx, dst_ptr + nc_prev, NULL, dn_out[(i - 1) & 1],
                                           m, (int) n_cols_prev, dst_stride, 0, d_out - (int) nc_prev, n_hvx);
        }
    }

    if (n_chunk_cnt_dn > 0) {
        hmx_queue_pop(ctx->hmx_queue);
        const size_t nc_last     = (size_t) (n_chunk_cnt_dn - 1) * (size_t) n_chunk_dn;
        const size_t n_cols_last = hex_smin((size_t) d_out - nc_last, (size_t) n_chunk_dn);
        transfer_output_chunk_threaded(ctx, dst_ptr + nc_last, NULL, dn_out[(n_chunk_cnt_dn - 1) & 1],
                                       m, (int) n_cols_last, dst_stride, 0, d_out - (int) nc_last, n_hvx);
    }

    return HTP_STATUS_OK;
}

typedef struct {
    const __fp16 * vtcm_src;
    float        * dst[HTP_OP_MAX_OUTPUTS];
    uint32_t       dst_stride[HTP_OP_MAX_OUTPUTS];
    uint32_t       dst_cols[HTP_OP_MAX_OUTPUTS];
    uint32_t       tile_start[HTP_OP_MAX_OUTPUTS];
    uint32_t       tile_end[HTP_OP_MAX_OUTPUTS];
    uint32_t       n_weights;
    uint32_t       n_rows;
    uint32_t       total_col_tiles;
    uint32_t       total_cols;
} hmx_ws_nx_store_state_t;

static void hmx_ws_nx_store_multi_dst_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    const hmx_ws_nx_store_state_t * st = (const hmx_ws_nx_store_state_t *) data;
    struct htp_thread_trace * tr = th->trace;
    if (n == 0u || st->total_col_tiles == 0u) {
        return;
    }
    const uint32_t b_base  = st->total_col_tiles / (uint32_t) n;
    const uint32_t b_rem   = st->total_col_tiles % (uint32_t) n;
    const uint32_t b_first = (i < b_rem)
        ? (i * (b_base + 1u))
        : (b_rem * (b_base + 1u) + (i - b_rem) * b_base);
    const uint32_t b_last  = b_first + b_base + (i < b_rem ? 1u : 0u);
    if (b_first >= b_last) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (b_first * 32u));
    for (uint32_t p = 0; p < st->n_weights; ++p) {
        const uint32_t p0 = st->tile_start[p];
        const uint32_t p1 = st->tile_end[p];
        const uint32_t lo = (b_first > p0) ? b_first : p0;
        const uint32_t hi = (b_last  < p1) ? b_last  : p1;
        if (lo >= hi) {
            continue;
        }
        const uint32_t local_c0 = (lo - p0) * HTP_MM_HMX_TILE_N_COLS;
        if (local_c0 >= st->dst_cols[p]) {
            continue;
        }
        const uint32_t c_len      = (hi - lo) * HTP_MM_HMX_TILE_N_COLS;
        const uint32_t rem_cols   = st->dst_cols[p] - local_c0;
        const __fp16 * tile_src   = st->vtcm_src + (size_t) lo * HTP_MM_HMX_TILE_N_ELMS;
        float        * dst_ptr    = st->dst[p] + local_c0;
        transfer_output_chunk_fp16_to_fp32_col_chunk(
            dst_ptr, NULL, tile_src, 0u, st->n_rows, c_len, st->total_cols,
            st->dst_stride[p], 0u, rem_cols);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (b_first * 32u));
}

static int hmx_mm_nx_2d_f32(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
    struct htp_context * ctx = octx->ctx;
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const uint32_t n_weights = kparams->n_weights;
    if (n_weights == 0 || n_weights > HTP_OP_MAX_OUTPUTS) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];

    const int tile_size         = kparams->tile_size;
    const int aligned_tile_size = kparams->aligned_tile_size;
    const bool is_tiled         = (tile_size > 0);

    const int weight_type = (int) src0->type;
    const int k           = is_tiled
        ? (int) hex_round_up(src0->ne[0], HTP_MM_HMX_TILE_N_COLS)
        : (int) act->ne[0];
    const int k_valid     = (int) act->ne[0];
    const int m           = (int) (act->ne[1] * act->ne[2] * act->ne[3]);
    const uint32_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const int act_stride  = (int) (act->nb[1] / act_elem_size);
    const dma_addr_t act_dma_addr = act->data;

    if (k % 32 != 0) { return HTP_STATUS_NO_SUPPORT; }

    size_t row_stride = htp_tensor_get_row_size(weight_type, k);
    if (row_stride == 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const int n_k_tiles = k / HTP_MM_HMX_TILE_N_COLS;
    const struct fastdiv_values n_k_tiles_div = init_fastdiv_values(n_k_tiles);

    // Support heterogeneous tiled quant types (e.g. Q6_K + Q4_K in Q3_K/Q4_K_M models):
    // size the shared VTCM raw weight buffer for the heaviest quant type among src[0..n_weights-1]
    // and precompute per-weight metadata once outside the hot chunk loop.
    struct {
        int                     wtype;
        size_t                  row_stride;
        uint32_t                tile_size;
        uint32_t                aligned_tile;
        uint32_t                n_weight_tiles;
        tiled_dequant_task_fn_t dq_fn;
    } wmeta[HTP_OP_MAX_OUTPUTS];
    int layout_wtype             = weight_type;
    int layout_aligned_tile_size = aligned_tile_size;
    size_t max_slab_bytes        = 0;
    bool has_any_dequant         = false;
    for (uint32_t p = 0; p < n_weights; ++p) {
        const struct htp_tensor * sw = octx->src[p];
        if (!sw) {
            wmeta[p].wtype          = weight_type;
            wmeta[p].row_stride     = row_stride;
            wmeta[p].tile_size      = (uint32_t) (is_tiled ? tile_size : (int) row_stride);
            wmeta[p].aligned_tile   = (uint32_t) (is_tiled ? aligned_tile_size : (int) row_stride);
            wmeta[p].n_weight_tiles = 1u;
            wmeta[p].dq_fn          = NULL;
            continue;
        }
        const int wt = (int) sw->type;
        if (wt != weight_type) {
            if (!is_tiled || wt == HTP_TYPE_F16 || wt == HTP_TYPE_F32 || wt == HTP_TYPE_BF16 ||
                weight_type == HTP_TYPE_F16 || weight_type == HTP_TYPE_F32 || weight_type == HTP_TYPE_BF16) {
                return HTP_STATUS_NO_SUPPORT;
            }
        }
        const size_t p_rs = (wt == weight_type) ? row_stride : htp_tensor_get_row_size(wt, k);
        if (p_rs == 0) {
            return HTP_STATUS_NO_SUPPORT;
        }
        const uint32_t tk = htp_tensor_get_tile_k(wt);
        const uint32_t ts = htp_tensor_get_tile_size(wt);
        const uint32_t ps = htp_tensor_get_tile_padded_size(wt);
        if (is_tiled && (tk == 0u || (k % (int) tk) != 0 || ts == 0u || ps == 0u)) {
            return HTP_STATUS_NO_SUPPORT;
        }
        tiled_dequant_task_fn_t dq_fn = hmx_get_dequant_worker_fn(wt, is_tiled);
        if (dq_fn != NULL) {
            has_any_dequant = true;
        } else if (is_tiled && wt != HTP_TYPE_F16 && wt != HTP_TYPE_F32 && wt != HTP_TYPE_BF16) {
            return HTP_STATUS_NO_SUPPORT;
        }
        wmeta[p].wtype          = wt;
        wmeta[p].row_stride     = p_rs;
        wmeta[p].tile_size      = is_tiled ? ts : (uint32_t) p_rs;
        wmeta[p].aligned_tile   = is_tiled ? ps : (uint32_t) p_rs;
        wmeta[p].n_weight_tiles = is_tiled ? (uint32_t) (k / (int) tk) : 1u;
        wmeta[p].dq_fn          = dq_fn;
        if (is_tiled) {
            const size_t sb = (size_t) wmeta[p].n_weight_tiles * (size_t) ps;
            if (sb > max_slab_bytes) {
                max_slab_bytes           = sb;
                layout_wtype             = wt;
                layout_aligned_tile_size = (int) ps;
            }
        }
    }

    const size_t vtcm_budget  = ctx->vtcm_size;

    const int m_chunk_n_rows  = kparams->m_chunk;
    const int n_chunk_n_cols  = kparams->n_chunk;
    const int pipeline        = kparams->pipeline;
    const int n_hvx           = octx->n_hvx;
    const int act_hvx         = kparams->n_act_hvx;
    const struct fastdiv_values * act_hvx_div     = &kparams->div_n_act_hvx;
    const struct fastdiv_values * k_div           = &kparams->div_ne00_padded;

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build(&L, HTP_MM_KERNEL_HMX_2D, layout_wtype, k, m_chunk_n_rows, n_chunk_n_cols, 1, pipeline, act_hvx, layout_aligned_tile_size, 0);

    if (L.total_bytes > vtcm_budget) {
        FARF(ERROR, "hmx-mm-nx-2d: VTCM overflow: used %zu budget %zu, m %d k %d mc %d nc %d",
             L.total_bytes, vtcm_budget, m, k, m_chunk_n_rows, n_chunk_n_cols);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    __fp16  *vtcm_weight_raw[2] = {
        VTCM_LAYOUT_PTR(__fp16, base, L.off_weight[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_weight[1], pipeline)
    };
    __fp16  *vtcm_f16_act    = VTCM_LAYOUT_PTR(__fp16, base, L.off_act);
    float   *vtcm_f32_act    = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);
    __fp16  *vtcm_output     = VTCM_LAYOUT_PTR(__fp16, base, L.off_dst[0]);
    void    *vtcm_scratch0   = VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]);
    void    *vtcm_scratch1   = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_scratch[1], pipeline);
    void    *vtcm_scratch2   = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_dst[1], pipeline);
    __fp16  *vtcm_scales     = VTCM_LAYOUT_PTR(__fp16, base, L.off_scales);

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));  // scale: 1.0, bias: 0.0 in FP16

    int m_start = 0;
    int m_rows  = m;
    if (octx->ctx->mdev.count > 1) {
        bool can_split = htp_tensor_can_row_partition(act, act_elem_size);
        if (can_split) {
            for (uint32_t p = 0; p < n_weights; ++p) {
                const struct htp_tensor * restrict dst = octx->dsts[p];
                if (!htp_tensor_can_row_partition(dst, sizeof(float))) {
                    can_split = false;
                    break;
                }
            }
        }
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition((uint32_t) m, can_split ? 1 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        m_start = (int) range.start;
        m_rows  = (int) range.count;
    }

    if (m_rows == 0) {
        return HTP_STATUS_OK;
    }

    FARF(HIGH, "hmx-mm-nx-2d: n_weights %u m %d (%d..%d) k %d wtype %d mc %d nc %d vtcm %zu/%zu",
         n_weights, m, m_start, m_start + m_rows, k, weight_type, m_chunk_n_rows, n_chunk_n_cols, L.total_bytes, vtcm_budget);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    const size_t mr_end = (size_t)(m_start + m_rows);

    // Weight-stationary single-pass fast path for multi-chunk HMX MUL_MAT_NX (e.g. Qwen4
    // hc_{attn,ffn}_{down,inject} [8192,256]+[8192,4] x [8192,512]):
    // Dequantizes all weights ONCE into contiguous VTCM FP16 tiles (eliminating 4x-8x
    // redundant weight DMA + dequant across m_chunks), executes ONE concatenated HMX job
    // covering all n_weights per chunk (cutting HMX launches 2x), and stores all n_weights
    // outputs in ONE fused work_queue_run overlapped with the next chunk's HMX + act prep.
    if (pipeline && is_tiled && has_any_dequant && n_weights >= 2u &&
        ctx->hmx_queue != NULL && m_rows > m_chunk_n_rows) {
        bool ws_ok = true;
        size_t ws_col_off[HTP_OP_MAX_OUTPUTS];
        size_t ws_col_tiles[HTP_OP_MAX_OUTPUTS];
        size_t ws_total_col_tiles = 0;
        for (uint32_t p = 0; p < n_weights; ++p) {
            const struct htp_tensor * sw = octx->src[p];
            const struct htp_tensor * ds = octx->dsts[p];
            if (!sw || !ds || sw->ne[1] == 0 || wmeta[p].dq_fn == NULL) {
                ws_ok = false;
                break;
            }
            ws_col_off[p]   = ws_total_col_tiles * HTP_MM_HMX_TILE_N_COLS;
            ws_col_tiles[p] = hmx_ceil_div(sw->ne[1], HTP_MM_HMX_TILE_N_COLS);
            ws_total_col_tiles += ws_col_tiles[p];
        }
        if (ws_ok) {
            const size_t ws_total_cols = ws_total_col_tiles * HTP_MM_HMX_TILE_N_COLS;
            const size_t ws_scales_b   = HTP_MM_HMX_TILE_SIZE;
            const size_t ws_weights_b  = ws_total_cols * (size_t) k * sizeof(__fp16);
            const size_t ws_act_f32_b  = hex_align_up((size_t) act_hvx * HTP_MM_DMA_ACT_MULTIPLIER * (size_t) k * (size_t) act_elem_size, 128);
            const size_t ws_head_b     = ws_scales_b + ws_weights_b;
            const size_t ws_tail_b     = (vtcm_budget > ws_head_b) ? (vtcm_budget - ws_head_b) : 0u;
            const size_t ws_raw_slot_b = hex_align_down(ws_tail_b / 2u, 128u);

            int ws_m_chunk = 0;
            if (ws_raw_slot_b >= max_slab_bytes && max_slab_bytes > 0u) {
                const int mc_cands[3] = { 128, 64, 32 };
                for (int ci = 0; ci < 3; ++ci) {
                    const int mc = mc_cands[ci];
                    const size_t out_b = hex_align_up((size_t) mc * ws_total_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
                    const size_t act_b = hex_align_up((size_t) mc * (size_t) k * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
                    if (2u * out_b + 2u * act_b + ws_act_f32_b <= ws_tail_b) {
                        ws_m_chunk = mc;
                        break;
                    }
                }
            }

            if (ws_m_chunk > 0) {
                const size_t ws_out_b = hex_align_up((size_t) ws_m_chunk * ws_total_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
                const size_t ws_act_b = hex_align_up((size_t) ws_m_chunk * (size_t) k * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

                __fp16 * const ws_scales  = (__fp16 *) base;
                __fp16 * const ws_weights = (__fp16 *) (base + ws_scales_b);
                uint8_t * const ws_tail   = base + ws_head_b;
                void * const ws_raw[2]    = { ws_tail, ws_tail + ws_raw_slot_b };

                hmx_init_column_scales(ws_scales, Q6_V_vsplat_R(0x3c00));

                // Phase 0: DMA + dequantize all weights ONCE into contiguous ws_weights
                typedef struct {
                    uint32_t p;
                    size_t   nc;
                    size_t   n_cols;
                } ws_dq_meta_t;
                dma_queue * ws_wdma = octx->ctx->dma[0];
                ws_dq_meta_t dq_q[2];
                uint32_t dq_next_p   = 0;
                size_t   dq_next_nc  = 0;
                int      dq_inflight = 0;
                int      dq_push     = 0;
                int      dq_exec     = 0;

                #define WS_PUSH_NEXT_WEIGHT_DMA() do {                                                 \
                    while (dq_next_p < n_weights) {                                                    \
                        const struct htp_tensor * _sw = octx->src[dq_next_p];                          \
                        const size_t _n      = (size_t) _sw->ne[1];                                    \
                        const size_t _slab_b = (size_t) wmeta[dq_next_p].n_weight_tiles *              \
                                               (size_t) wmeta[dq_next_p].aligned_tile;                 \
                        size_t _max_ct       = ws_raw_slot_b / _slab_b;                                \
                        const size_t _h_cap  = (size_t) DMA_MAX_NROWS / wmeta[dq_next_p].n_weight_tiles; \
                        if (_max_ct > _h_cap) { _max_ct = _h_cap; }                                    \
                        const size_t _nc     = dq_next_nc;                                             \
                        const size_t _n_cols = hex_smin(_n - _nc, _max_ct * HTP_MM_HMX_TILE_N_COLS);   \
                        const uint32_t _h    = (uint32_t) (hmx_ceil_div(_n_cols, 32) *                 \
                                                           wmeta[dq_next_p].n_weight_tiles);           \
                        dma_queue_push(ws_wdma,                                                        \
                                       dma_make_data(ws_raw[dq_push & 1], _sw->data + _nc * _sw->nb[1]), \
                                       wmeta[dq_next_p].aligned_tile, wmeta[dq_next_p].tile_size,      \
                                       wmeta[dq_next_p].tile_size, _h);                                \
                        dq_q[dq_push & 1] = (ws_dq_meta_t) { .p = dq_next_p, .nc = _nc, .n_cols = _n_cols }; \
                        dq_push++;                                                                     \
                        dq_inflight++;                                                                 \
                        dq_next_nc += _n_cols;                                                         \
                        if (dq_next_nc >= _n) { dq_next_p++; dq_next_nc = 0; }                         \
                        break;                                                                         \
                    }                                                                                  \
                } while (0)

                WS_PUSH_NEXT_WEIGHT_DMA();
                WS_PUSH_NEXT_WEIGHT_DMA();
                while (dq_inflight > 0) {
                    void * raw_ptr = (void *) dma_queue_pop(ws_wdma).dst;
                    const ws_dq_meta_t dm = dq_q[dq_exec & 1];
                    dq_inflight--;
                    dq_exec++;
                    dequantize_tiled_weight_chunk_to_fp16_tiles(
                        ctx, ws_weights + (ws_col_off[dm.p] + dm.nc) * (size_t) k, raw_ptr,
                        dm.n_cols, k, wmeta[dm.p].row_stride, wmeta[dm.p].wtype,
                        n_k_tiles, n_k_tiles_div, wmeta[dm.p].dq_fn, n_hvx);
                    WS_PUSH_NEXT_WEIGHT_DMA();
                }
                #undef WS_PUSH_NEXT_WEIGHT_DMA

                // Phase 1: Stream M chunks through double-buffered ws_act[2] and ws_out[2],
                // running ONE concatenated HMX job and ONE fused multi-dst store per chunk.
                __fp16 * const ws_out[2] = {
                    (__fp16 *) ws_tail,
                    (__fp16 *) (ws_tail + ws_out_b),
                };
                __fp16 * const ws_act[2] = {
                    (__fp16 *) (ws_tail + 2u * ws_out_b),
                    (__fp16 *) (ws_tail + 2u * ws_out_b + ws_act_b),
                };
                float * const ws_act_f32 = (float *) (ws_tail + 2u * ws_out_b + 2u * ws_act_b);

                hmx_matmul_job_t ws_jobs[2];
                const int n_dot_tiles = k / HTP_MM_HMX_TILE_N_ROWS;
                const uint32_t store_threads = hex_smin((uint32_t) ws_total_col_tiles, (uint32_t) n_hvx);

                hmx_ws_nx_store_state_t store_st;
                store_st.n_weights       = n_weights;
                store_st.total_col_tiles = (uint32_t) ws_total_col_tiles;
                store_st.total_cols      = (uint32_t) ws_total_cols;
                for (uint32_t p = 0; p < n_weights; ++p) {
                    const struct htp_tensor * ds = octx->dsts[p];
                    store_st.dst_stride[p] = (uint32_t) (ds->nb[1] / sizeof(float));
                    store_st.dst_cols[p]   = (uint32_t) ds->ne[0];
                    store_st.tile_start[p] = (uint32_t) (ws_col_off[p] / HTP_MM_HMX_TILE_N_COLS);
                    store_st.tile_end[p]   = store_st.tile_start[p] + (uint32_t) ws_col_tiles[p];
                }

                // Prologue: prepare chunk 0 activation & launch 1 concatenated HMX job
                const size_t n_rows0 = hex_smin(mr_end - (size_t) m_start, (size_t) ws_m_chunk);
                struct activation_transfer_params init_act = {
                    .ctx                = ctx,
                    .dst                = ws_act[0],
                    .act_dma_addr       = act_dma_addr + (size_t) m_start * act_stride * act_elem_size,
                    .n_rows             = (int) n_rows0,
                    .k_block            = k,
                    .k_stride           = act_stride,
                    .n_hvx              = act_hvx,
                    .act_hvx_div        = act_hvx_div,
                    .k_div              = k_div,
                    .k_valid            = k_valid,
                    .vtcm_f32_act       = ws_act_f32,
                    .vtcm_f32_act_bytes = ws_act_f32_b,
                    .act_elem_size      = act_elem_size,
                };
                transfer_activation_chunk_threaded(&init_act);

                hmx_matmul_job_init(&ws_jobs[0], ws_out[0], ws_act[0], ws_weights, ws_scales,
                                    (int) hmx_ceil_div(n_rows0, HTP_MM_HMX_TILE_N_ROWS),
                                    (int) ws_total_col_tiles, n_dot_tiles);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &ws_jobs[0]));

                for (size_t mr = (size_t) m_start, chunk_idx = 0; mr < mr_end; mr += (size_t) ws_m_chunk, ++chunk_idx) {
                    const int cur = (int) (chunk_idx & 1u);
                    const int nxt = cur ^ 1;
                    const size_t n_rows  = hex_smin(mr_end - mr, (size_t) ws_m_chunk);
                    const size_t next_mr = mr + (size_t) ws_m_chunk;

                    // Overlap next-chunk activation DMA+convert with cur-chunk HMX execution
                    if (next_mr < mr_end) {
                        const size_t next_rows = hex_smin(mr_end - next_mr, (size_t) ws_m_chunk);
                        struct activation_transfer_params next_act = {
                            .ctx                = ctx,
                            .dst                = ws_act[nxt],
                            .act_dma_addr       = act_dma_addr + next_mr * act_stride * act_elem_size,
                            .n_rows             = (int) next_rows,
                            .k_block            = k,
                            .k_stride           = act_stride,
                            .n_hvx              = act_hvx,
                            .act_hvx_div        = act_hvx_div,
                            .k_div              = k_div,
                            .k_valid            = k_valid,
                            .vtcm_f32_act       = ws_act_f32,
                            .vtcm_f32_act_bytes = ws_act_f32_b,
                            .act_elem_size      = act_elem_size,
                        };
                        transfer_activation_chunk_threaded(&next_act);
                    }

                    // Drain cur-chunk HMX job, then immediately launch nxt-chunk HMX job
                    hmx_queue_pop(ctx->hmx_queue);
                    if (next_mr < mr_end) {
                        const size_t next_rows = hex_smin(mr_end - next_mr, (size_t) ws_m_chunk);
                        hmx_matmul_job_init(&ws_jobs[nxt], ws_out[nxt], ws_act[nxt], ws_weights, ws_scales,
                                            (int) hmx_ceil_div(next_rows, HTP_MM_HMX_TILE_N_ROWS),
                                            (int) ws_total_col_tiles, n_dot_tiles);
                        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &ws_jobs[nxt]));
                    }

                    // Store all n_weights outputs in ONE fused work_queue_run overlapped with nxt HMX
                    store_st.vtcm_src = ws_out[cur];
                    store_st.n_rows   = (uint32_t) n_rows;
                    for (uint32_t p = 0; p < n_weights; ++p) {
                        store_st.dst[p] = (float *) octx->dsts[p]->data + mr * (size_t) store_st.dst_stride[p];
                    }
                    work_queue_run(ctx->hvx_queue, hmx_ws_nx_store_multi_dst_worker_fn, &store_st, store_threads);
                }
                return HTP_STATUS_OK;
            }
        }
    }

    if (pipeline) {
        hmx_matmul_job_t job_slots[2];
        void *vtcm_raw_bufs[4] = {
            vtcm_weight_raw[0],
            vtcm_weight_raw[1],
            has_any_dequant ? vtcm_weight_raw[0] : vtcm_scratch0,
            has_any_dequant ? vtcm_weight_raw[1] : vtcm_scratch1,
        };
        void *vtcm_weight_bufs[4] = {
            has_any_dequant ? vtcm_scratch0 : vtcm_weight_raw[0],
            has_any_dequant ? vtcm_scratch1 : vtcm_weight_raw[1],
            vtcm_scratch0,
            vtcm_scratch1,
        };
        void *vtcm_output_bufs[2] = { vtcm_output, vtcm_scratch2 };

        typedef struct {
            float  * dst_ptr;
            size_t   dst_stride;
            int      dst_cols;
            size_t   nc;
            size_t   n_cols;
            uint32_t p;
        } hmx_nx_pipe_meta_t;

        dma_queue * weight_dma = octx->ctx->dma[0];
        const size_t min_act_f32_bytes = hex_align_up((size_t) act_hvx * HTP_MM_DMA_ACT_MULTIPLIER * (size_t) k * sizeof(float), 128);
        const size_t scratch_act_bytes = L.scratch_bytes[0] + L.scratch_bytes[1];
        const int    overlap_min_k     = (vtcm_budget >= 8u * 1024u * 1024u) ? 2048 : 8192;
        const bool   overlap_act_weight = (ctx->hmx_queue != NULL) && (k >= overlap_min_k) && (scratch_act_bytes >= min_act_f32_bytes);

        for (size_t mr = (size_t) m_start; mr < mr_end; mr += m_chunk_n_rows) {
            const size_t n_rows = hex_smin(mr_end - mr, m_chunk_n_rows);

            // Stream all (weight p, col-chunk nc) across n_weights through ONE continuous DMA/dequant/HMX/store pipeline
            // instead of draining HMX & DMA at every weight boundary (hides small projections like ssm_alpha/beta).
            uint32_t next_p  = 0;
            size_t   next_nc = 0;
            hmx_nx_pipe_meta_t queued[2];
            hmx_nx_pipe_meta_t hmx_pending_meta = {0};
            bool has_hmx_pending = false;
            int  n_dma_inflight  = 0;
            int  push_step       = 0;
            int  exec_step       = 0;
            bool a0_on_hmx       = false;
            bool used_nc0_shrink = false;
            hmx_dma_fetch_job_t a0_fetch_job;

            #define HMX_NX_PUSH_NEXT_DMA() do {                                                        \
                while (next_p < n_weights) {                                                           \
                    const struct htp_tensor * restrict _sw = octx->src[next_p];                        \
                    const struct htp_tensor * restrict _ds = octx->dsts[next_p];                       \
                    if (!_sw || !_ds || _sw->ne[1] == 0) { next_p++; next_nc = 0; continue; }          \
                    const size_t _n  = _sw->ne[1];                                                     \
                    const size_t _nc = next_nc;                                                        \
                    const size_t _full_cols = hex_smin(_n - _nc, (size_t) n_chunk_n_cols);             \
                    const size_t _n_cols = (_nc == 0 && (push_step == 0 || !used_nc0_shrink))          \
                        ? hmx_choose_nc0_cols(_n, (size_t) n_chunk_n_cols, m, k, vtcm_budget)          \
                        : _full_cols;                                                                  \
                    if (_n_cols < _full_cols) { used_nc0_shrink = true; }                              \
                    const size_t _wstride = _sw->nb[1];                                                \
                    const uint32_t _ts    = wmeta[next_p].tile_size;                                   \
                    const uint32_t _ps    = wmeta[next_p].aligned_tile;                                \
                    const uint32_t _nwt   = wmeta[next_p].n_weight_tiles;                              \
                    const uint32_t _src_s = is_tiled ? _ts : (uint32_t) _wstride;                      \
                    const uint32_t _h = is_tiled ? (uint32_t) (hmx_ceil_div(_n_cols, 32) * _nwt) : (uint32_t) _n_cols; \
                    dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[push_step & 3], _sw->data + _nc * _wstride), \
                                   _ps, _src_s, _ts, _h);                                              \
                    queued[push_step & 1] = (hmx_nx_pipe_meta_t) {                                     \
                        .dst_ptr    = (float *) _ds->data,                                             \
                        .dst_stride = _ds->nb[1] / sizeof(float),                                      \
                        .dst_cols   = (int) _ds->ne[0],                                                \
                        .nc         = _nc,                                                             \
                        .n_cols     = _n_cols,                                                         \
                        .p          = next_p,                                                          \
                    };                                                                                 \
                    push_step++;                                                                       \
                    n_dma_inflight++;                                                                  \
                    next_nc += _n_cols;                                                                \
                    if (next_nc >= _n) { next_p++; next_nc = 0; }                                      \
                    break;                                                                             \
                }                                                                                      \
            } while (0)

            if (overlap_act_weight) {
                while (next_p < n_weights) {
                    const struct htp_tensor * restrict _sw = octx->src[next_p];
                    const struct htp_tensor * restrict _ds = octx->dsts[next_p];
                    if (!_sw || !_ds || _sw->ne[1] == 0) { next_p++; next_nc = 0; continue; }
                    const size_t _n  = _sw->ne[1];
                    const size_t _nc = next_nc;
                    const size_t _full_cols = hex_smin(_n, (size_t) n_chunk_n_cols);
                    const size_t _n_cols = hmx_choose_nc0_cols(_n, (size_t) n_chunk_n_cols, m, k, vtcm_budget);
                    if (_n_cols < _full_cols) { used_nc0_shrink = true; }
                    const size_t _wstride = _sw->nb[1];
                    const uint32_t _ts    = wmeta[next_p].tile_size;
                    const uint32_t _ps    = wmeta[next_p].aligned_tile;
                    const uint32_t _nwt   = wmeta[next_p].n_weight_tiles;
                    const uint32_t _src_s = is_tiled ? _ts : (uint32_t) _wstride;
                    const uint32_t _h = is_tiled ? (uint32_t) (hmx_ceil_div(_n_cols, 32) * _nwt) : (uint32_t) _n_cols;
                    a0_fetch_job = (hmx_dma_fetch_job_t) {
                        .dst_src    = dma_make_data(vtcm_raw_bufs[0], _sw->data + _nc * _wstride),
                        .dst_stride = _ps,
                        .src_stride = _src_s,
                        .width      = _ts,
                        .height     = _h,
                    };
                    hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_dma_fetch_worker_fn, &a0_fetch_job));
                    queued[0] = (hmx_nx_pipe_meta_t) {
                        .dst_ptr    = (float *) _ds->data,
                        .dst_stride = _ds->nb[1] / sizeof(float),
                        .dst_cols   = (int) _ds->ne[0],
                        .nc         = _nc,
                        .n_cols     = _n_cols,
                        .p          = next_p,
                    };
                    push_step = 1;
                    n_dma_inflight = 1;
                    a0_on_hmx = true;
                    next_nc += _n_cols;
                    if (next_nc >= _n) { next_p++; next_nc = 0; }
                    break;
                }
            }

            struct activation_transfer_params act_params = {
                .ctx = ctx,
                .dst = vtcm_f16_act,
                .act_dma_addr = act_dma_addr + (size_t) mr * act_stride * act_elem_size,
                .n_rows = (int) n_rows,
                .k_block = k,
                .k_stride = act_stride,
                .n_hvx = act_hvx,
                .act_hvx_div = act_hvx_div,
                .k_div = k_div,
                .k_valid = k_valid,
                .vtcm_f32_act = a0_on_hmx ? (float *) vtcm_scratch0 : vtcm_f32_act,
                .vtcm_f32_act_bytes = a0_on_hmx ? scratch_act_bytes : L.act_f32_bytes,
                .act_elem_size = act_elem_size,
            };
            transfer_activation_chunk_threaded(&act_params);

            if (!a0_on_hmx) {
                HMX_NX_PUSH_NEXT_DMA();
            }
            HMX_NX_PUSH_NEXT_DMA();

            while (n_dma_inflight > 0) {
                const hmx_nx_pipe_meta_t cur = queued[exec_step & 1];
                void * curr_raw;
                if (exec_step == 0 && a0_on_hmx) {
                    hmx_queue_pop(ctx->hmx_queue);
                    curr_raw = vtcm_raw_bufs[0];
                } else {
                    curr_raw = (void *) dma_queue_pop(weight_dma).dst;
                }
                n_dma_inflight--;

                dequantize_tiled_weight_chunk_to_fp16_tiles(
                    ctx, vtcm_weight_bufs[exec_step & 3], curr_raw,
                    cur.n_cols, k, wmeta[cur.p].row_stride, wmeta[cur.p].wtype,
                    n_k_tiles, n_k_tiles_div, wmeta[cur.p].dq_fn, n_hvx);

                HMX_NX_PUSH_NEXT_DMA();

                hmx_matmul_job_init(&job_slots[exec_step & 1], (__fp16 *) vtcm_output_bufs[exec_step & 1],
                                    (__fp16 *) vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[exec_step & 3],
                                    vtcm_scales, hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS),
                                    hmx_ceil_div(cur.n_cols, HTP_MM_HMX_TILE_N_COLS), k / HTP_MM_HMX_TILE_N_ROWS);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job_slots[exec_step & 1]));

                if (has_hmx_pending) {
                    hmx_queue_pop(ctx->hmx_queue);
                    float * output_chunk = hmx_pending_meta.dst_ptr + (mr * hmx_pending_meta.dst_stride + hmx_pending_meta.nc);
                    const int chunk_dst_cols = hmx_pending_meta.dst_cols - (int) hmx_pending_meta.nc;
                    if (chunk_dst_cols > 0) {
                        transfer_output_chunk_threaded(ctx, output_chunk, NULL, vtcm_output_bufs[(exec_step - 1) & 1],
                                                       n_rows, hmx_pending_meta.n_cols, hmx_pending_meta.dst_stride, 0, chunk_dst_cols, n_hvx);
                    }
                }
                hmx_pending_meta = cur;
                has_hmx_pending  = true;
                exec_step++;
            }

            if (has_hmx_pending) {
                hmx_queue_pop(ctx->hmx_queue);
                float * output_chunk = hmx_pending_meta.dst_ptr + (mr * hmx_pending_meta.dst_stride + hmx_pending_meta.nc);
                const int chunk_dst_cols = hmx_pending_meta.dst_cols - (int) hmx_pending_meta.nc;
                if (chunk_dst_cols > 0) {
                    transfer_output_chunk_threaded(ctx, output_chunk, NULL, vtcm_output_bufs[(exec_step - 1) & 1],
                                                   n_rows, hmx_pending_meta.n_cols, hmx_pending_meta.dst_stride, 0, chunk_dst_cols, n_hvx);
                }
            }
            #undef HMX_NX_PUSH_NEXT_DMA
        }
    } else {
        hmx_matmul_job_t job;
        void *vtcm_raw_bufs[2] = { vtcm_weight_raw[0], has_any_dequant ? vtcm_weight_raw[0] : vtcm_scratch0 };
        void *vtcm_weight_bufs[2] = { has_any_dequant ? vtcm_scratch0 : vtcm_weight_raw[0], vtcm_scratch0 };

        for (size_t mr = (size_t) m_start; mr < mr_end; mr += m_chunk_n_rows) {
            const size_t n_rows = hex_smin(mr_end - mr, m_chunk_n_rows);

            struct activation_transfer_params act_params = {
                .ctx = ctx,
                .dst = vtcm_f16_act,
                .act_dma_addr = act_dma_addr + (size_t) mr * act_stride * act_elem_size,
                .n_rows = (int) n_rows,
                .k_block = k,
                .k_stride = act_stride,
                .n_hvx = act_hvx,
                .act_hvx_div = act_hvx_div,
                .k_div = k_div,
                .k_valid = k_valid,
                .vtcm_f32_act = vtcm_f32_act,
                .vtcm_f32_act_bytes = L.act_f32_bytes,
                .act_elem_size = act_elem_size,
            };
            transfer_activation_chunk_threaded(&act_params);

            for (uint32_t p = 0; p < n_weights; p++) {
                const struct htp_tensor * restrict src_w = octx->src[p];
                const struct htp_tensor * restrict dst   = octx->dsts[p];
                if (!src_w || !dst) continue;

                const int p_wtype               = wmeta[p].wtype;
                const size_t p_row_stride       = wmeta[p].row_stride;
                const uint32_t p_tile_size      = wmeta[p].tile_size;
                const uint32_t p_aligned_tile   = wmeta[p].aligned_tile;
                const uint32_t p_n_weight_tiles = wmeta[p].n_weight_tiles;
                tiled_dequant_task_fn_t p_dq    = wmeta[p].dq_fn;

                const dma_addr_t weight       = src_w->data;
                dma_queue * weight_dma      = octx->ctx->dma[0];
                float * dst_ptr            = (float *) dst->data;
                const size_t n             = src_w->ne[1];
                if (n == 0) continue;
                const size_t weight_stride = src_w->nb[1];
                const size_t dst_stride    = dst->nb[1] / sizeof(float);
                const int dst_cols         = (int) dst->ne[0];
                const int n_chunk_cnt      = hmx_ceil_div(n, n_chunk_n_cols);

                const uint32_t dma_src_stride = is_tiled ? p_tile_size : (uint32_t) weight_stride;

                if (n > 0) {
                    const size_t n_cols = hex_smin(n, n_chunk_n_cols);
                    const uint32_t height = is_tiled ? hmx_ceil_div(n_cols, 32) * p_n_weight_tiles : n_cols;
                    dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[0], weight), p_aligned_tile, dma_src_stride, p_tile_size, height);
                }

                for (int i = 0; i < n_chunk_cnt; ++i) {
                    const size_t nc = (size_t) i * n_chunk_n_cols;
                    const size_t n_cols = hex_smin(n - nc, n_chunk_n_cols);
                    const size_t n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);
                    const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

                    void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;

                    dequantize_tiled_weight_chunk_to_fp16_tiles(
                        ctx, vtcm_weight_bufs[i % 2], curr_raw,
                        n_cols, k, p_row_stride, p_wtype,
                        n_k_tiles, n_k_tiles_div, p_dq, n_hvx);

                    const size_t nc_next = nc + n_chunk_n_cols;
                    if (nc_next < n) {
                        const size_t n_cols_next = hex_smin(n - nc_next, n_chunk_n_cols);
                        const uint32_t height_next = is_tiled ? hmx_ceil_div(n_cols_next, 32) * p_n_weight_tiles : n_cols_next;
                        dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[(i + 1) % 2], weight + nc_next * weight_stride), p_aligned_tile, dma_src_stride, p_tile_size, height_next);
                    }

                    hmx_matmul_job_init(&job, vtcm_output, vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[i % 2], vtcm_scales, n_row_tiles, n_col_tiles, k / HTP_MM_HMX_TILE_N_ROWS);
                    hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job));
                    hmx_queue_pop(ctx->hmx_queue);

                    float *output_chunk = dst_ptr + (mr * dst_stride + nc);
                    int chunk_dst_cols = dst_cols - (int)nc;
                    if (chunk_dst_cols > 0) {
                        transfer_output_chunk_threaded(ctx, output_chunk, NULL, vtcm_output, n_rows, n_cols, dst_stride, 0, chunk_dst_cols, n_hvx);
                    }
                }
            }
        }
    }

    return HTP_STATUS_OK;
}

static inline dma_addr_t hmx_mm_weight_batch_data(const hmx_mm_batched_params_t *params,
                                                         int dst_b2, int dst_b3) {
    const size_t b2_idx = (params->r2 <= 1) ? (size_t) dst_b2 : (size_t) fastdiv((uint32_t) dst_b2, &params->div_r2);
    const size_t b3_idx = (params->r3 <= 1) ? (size_t) dst_b3 : (size_t) fastdiv((uint32_t) dst_b3, &params->div_r3);
    return params->weight + b2_idx * params->src0_nb2 + b3_idx * params->src0_nb3;
}

static inline dma_addr_t hmx_mm_act_batch_addr(const hmx_mm_batched_params_t *params,
                                                int dst_b2, int dst_b3) {
    return params->act_dma_addr + dst_b2 * params->act_nb2 +
           dst_b3 * params->act_nb3;
}

static inline float *hmx_mm_dst_batch_ptr(const hmx_mm_batched_params_t *params,
                                              int dst_b2, int dst_b3) {
    return (float *) ((uint8_t *) params->dst +
                      (size_t) dst_b2 * params->dst_nb2 +
                      (size_t) dst_b3 * params->dst_nb3);
}

static int hmx_mm_batched_simple(struct htp_context *ctx,
                                 const hmx_mm_batched_params_t *params,
                                 int m_chunk, int n_chunk, int pipeline, int n_hvx, int act_hvx, int vtcm_size,
                                 const struct fastdiv_values * act_hvx_div, const struct fastdiv_values * k_div) {
    int ret = 0;
    for (int b3 = 0; b3 < params->ne13 && ret == 0; ++b3) {
        for (int b2 = 0; b2 < params->ne12 && ret == 0; ++b2) {
            dma_addr_t cur_bias_addr = params->bias_addr ? (params->bias_addr +
                                       b2 * params->bias_nb2 +
                                       b3 * params->bias_nb3) : 0;
            ret = hmx_mm_2d_f32(ctx, params->weight_dma, hmx_mm_dst_batch_ptr(params, b2, b3),
                                cur_bias_addr, params->bias_bytes,
                                hmx_mm_act_batch_addr(params, b2, b3),
                                hmx_mm_weight_batch_data(params, b2, b3),
                                params->m, params->k, params->n,
                                params->act_stride, params->act_elem_size, params->weight_stride,
                                params->weight_type, params->k, params->dst_stride, params->bias_stride, params->dst_cols,
                                m_chunk, n_chunk, pipeline, n_hvx, act_hvx,
                                act_hvx_div, k_div, params->tile_size, params->aligned_tile_size, vtcm_size);
        }
    }
    return ret;
}

static int hmx_mm_batched(struct htp_context *ctx, const hmx_mm_batched_params_t *params,
                          int m_chunk, int n_chunk, int pipeline, int n_hvx, int act_hvx,
                          const struct fastdiv_values * act_hvx_div,
                          const struct fastdiv_values * k_div,
                          int vtcm_size) {
    const size_t row_stride = htp_tensor_get_row_size(params->weight_type, params->k);
    if (row_stride == 0) { return -1; }
    if (params->act_stride < params->k || (params->tile_size == 0 && (size_t) params->weight_stride < row_stride) || params->dst_stride < params->dst_cols) { return -1; }
    if (params->ne02 <= 0 || params->ne03 <= 0 || params->ne12 <= 0 || params->ne13 <= 0) { return -1; }
    if (params->ne12 % params->ne02 != 0 || params->ne13 % params->ne03 != 0) { return -1; }
    // N (the weight row count) does not have to be 32-aligned:
    if (params->k % 32 != 0) { return -1; }
    if (!hex_is_aligned(params->dst, sizeof(float))) { return -1; }

    const int group_size = params->r2;
    const size_t vtcm_budget  = ctx->vtcm_size;

    // Check if the precomputed parameters are grouped or simple.
    // If simple, or if group_size <= 1, we use simple fallback loop.
    // Grouped path is only valid for flat F16 if group_size > 1 and it fits within VTCM budget.
    bool run_grouped = (params->weight_type == HTP_TYPE_F16 && params->tile_size == 0 && group_size > 1 && (size_t)vtcm_size <= vtcm_budget);
    if (!run_grouped) {
        return hmx_mm_batched_simple(ctx, params, m_chunk, n_chunk, pipeline, n_hvx, act_hvx, vtcm_size, act_hvx_div, k_div);
    }

    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    size_t m_chunk_n_rows = m_chunk;
    size_t n_chunk_n_cols = n_chunk;

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build(&L, HTP_MM_KERNEL_HMX_BATCHED, HTP_TYPE_F16, params->k, m_chunk_n_rows, n_chunk_n_cols, group_size, false, act_hvx, 0, params->bias_bytes);

    if (L.total_bytes > vtcm_budget) {
        FARF(HIGH, "%s: grouped layout overflowed VTCM, falling back to simple batched loop", __func__);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        return hmx_mm_batched_simple(ctx, params, m_chunk, n_chunk, pipeline, n_hvx, act_hvx, vtcm_size, act_hvx_div, k_div);
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    __fp16  *vtcm_weight     = VTCM_LAYOUT_PTR(__fp16, base, L.off_weight[0]);
    __fp16  *vtcm_f16_act    = VTCM_LAYOUT_PTR(__fp16, base, L.off_act);
    __fp16  *vtcm_output     = VTCM_LAYOUT_PTR(__fp16, base, L.off_dst[0]);
    void    *vtcm_scratch0   = VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]);
    void    *vtcm_scratch1   = VTCM_LAYOUT_PTR(void, base, L.off_scratch[1]);
    __fp16  *vtcm_scales     = VTCM_LAYOUT_PTR(__fp16, base, L.off_scales);
    float   *vtcm_f32_act    = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);

    const bool has_bias      = (params->bias_bytes > 0 && params->bias_addr != 0);
    float   *vtcm_bias       = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_bias, has_bias);
    if (has_bias) {
        dma_queue_push(params->weight_dma, dma_make_data(vtcm_bias, params->bias_addr), hex_align_up(params->bias_bytes, 128), 0, params->bias_bytes, 1);
        dma_queue_pop(params->weight_dma);
    }

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));  // scale: 1.0, bias: 0.0 in FP16

    FARF(HIGH, "%s: grouped path m=%d k=%d n=%d group=%d streams=%d mc=%zu nc=%zu vtcm=%zu/%zu",
            __func__, params->m, params->k, params->n, group_size, params->ne13,
            m_chunk_n_rows, n_chunk_n_cols,
            L.total_bytes, vtcm_budget);

    const size_t fp16_row_bytes   = (size_t) params->k * sizeof(__fp16);
    const size_t weight_row_bytes = (size_t) params->weight_stride;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hmx_matmul_job_t job;

    for (int b3 = 0; b3 < params->ne13; ++b3) {
        for (int b2_base = 0; b2_base < params->ne12; b2_base += group_size) {
            const dma_addr_t weight_group = hmx_mm_weight_batch_data(params, b2_base, b3);
            dma_queue * weight_dma = params->weight_dma;

            for (size_t mr = 0; mr < (size_t) params->m; mr += m_chunk_n_rows) {
                const size_t n_rows = hex_smin((size_t) params->m - mr, m_chunk_n_rows);
                const size_t n_row_tiles = hmx_ceil_div((int) n_rows, HTP_MM_HMX_TILE_N_ROWS);

                // Pre-load activations for all heads in the group (once per m_chunk).
                // When the source is strided (permuted Q), use 2D DMA to gather
                // contiguous rows into a VTCM scratch buffer first, then HVX
                // converts from the contiguous VTCM buffer.  This avoids L2 cache
                // thrashing from HVX loads at large strides.
                for (int g = 0; g < group_size; ++g) {
                    const dma_addr_t act_dma_addr = hmx_mm_act_batch_addr(params, b2_base + g, b3) +
                                                      (size_t) mr * params->act_stride * params->act_elem_size;
                    __fp16 *vtcm_act_g = vtcm_f16_act + (size_t) g * L.act_head_stride;
                    struct activation_transfer_params act_params = {
                        .ctx = ctx,
                        .dst = vtcm_act_g,
                        .act_dma_addr = act_dma_addr,
                        .n_rows = (int) n_rows,
                        .k_block = params->k,
                        .k_stride = params->act_stride,
                        .n_hvx = act_hvx,
                        .act_hvx_div = act_hvx_div,
                        .k_div = k_div,
                        .k_valid = params->k,
                        .vtcm_f32_act = vtcm_f32_act,
                        .vtcm_f32_act_bytes = L.act_f32_bytes,
                        .act_elem_size = params->act_elem_size,
                    };
                    transfer_activation_chunk_threaded(&act_params);
                }

                // Prologue: Push A0 and A1 (if exists)
                {
                    const size_t n_cols_first = hex_smin((size_t) params->n, n_chunk_n_cols);
                    dma_queue_push(weight_dma, dma_make_data(vtcm_scratch0, weight_group),
                                      fp16_row_bytes, weight_row_bytes, fp16_row_bytes, n_cols_first);
                }
                if (n_chunk_n_cols < (size_t) params->n) {
                    const size_t n_cols_second = hex_smin((size_t) params->n - n_chunk_n_cols, n_chunk_n_cols);
                    const dma_addr_t second_weight_chunk = weight_group + n_chunk_n_cols * weight_row_bytes;
                    dma_queue_push(weight_dma, dma_make_data(vtcm_scratch1, second_weight_chunk),
                                      fp16_row_bytes, weight_row_bytes, fp16_row_bytes, n_cols_second);
                }

                for (size_t nc = 0; nc < (size_t) params->n; nc += n_chunk_n_cols) {
                    const size_t n_cols      = hex_smin((size_t) params->n - nc, n_chunk_n_cols);
                    const size_t n_col_tiles = hmx_ceil_div((int) n_cols, HTP_MM_HMX_TILE_N_COLS);

                    {
                        void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;

                        const size_t n_cols_tiled = hex_align_up(n_cols, HTP_MM_HMX_TILE_N_COLS);

                        hmx_interleave_rows_to_tiles(vtcm_weight, (const __fp16 *) curr_raw, (uint32_t) n_cols, params->k, params->k, 0, (uint32_t) n_cols_tiled);

                        const size_t nc_next = nc + n_chunk_n_cols * 2;
                        if (nc_next < (size_t) params->n) {
                            const size_t n_cols_next = hex_smin((size_t) params->n - nc_next, n_chunk_n_cols);
                            const dma_addr_t next_weight_chunk = weight_group + nc_next * weight_row_bytes;

                            dma_queue_push(weight_dma, dma_make_data(curr_raw, next_weight_chunk),
                                              fp16_row_bytes, weight_row_bytes, fp16_row_bytes, n_cols_next);
                        }
                    }

                    // Reuse the interleaved weight for every q_head in this GQA group
                    for (int g = 0; g < group_size; ++g) {
                        {
                            const __fp16 * vtcm_act_g = vtcm_f16_act + (size_t) g * L.act_head_stride;
                            hmx_matmul_job_init(&job, vtcm_output, vtcm_act_g, vtcm_weight, vtcm_scales, n_row_tiles, n_col_tiles, params->k / 32);
                            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job));
                            hmx_queue_pop(ctx->hmx_queue);
                        }

                        {
                            float *output = hmx_mm_dst_batch_ptr(params, b2_base + g, b3) + mr * params->dst_stride + nc;
                            const float *bias_chunk = has_bias ? (vtcm_bias + mr * params->bias_stride + nc) : NULL;
                            int chunk_dst_cols = params->dst_cols - (int)nc;
                            if (chunk_dst_cols > 0) {
                                transfer_output_chunk_threaded(ctx, output, bias_chunk, vtcm_output, (int) n_rows, (int) n_cols,
                                                               params->dst_stride, params->bias_stride, chunk_dst_cols, n_hvx);
                            }
                        }
                    }
                }
            }
        }
    }

    return 0;
}

static inline void hmx_mmid_init_act_gather_state(
            activation_transfer_gathered_task_state_t * state,
            __fp16 *dst,
            const __fp16 *act_f16_cache,
            uint32_t act_f16_cache_n_tokens,
            uint8_t *dma_act_spad,
            size_t dma_act_row_bytes,
            dma_addr_t src_addr,
            const float *src,
            const float *src_up,
            int start_row,
            int n_rows,
            int k_block,
            const struct mmid_row_mapping *matrix_rows,
            int cur_a,
            int mapping_stride,
            int ne11,
            size_t nb11,
            size_t nb12,
            size_t up_nb1,
            size_t up_nb2,
            int cne1,
            int n_hvx,
            int k_valid) {
    const int valid_rows = (start_row < cne1) ? MIN(n_rows, cne1 - start_row) : 0;
    uint32_t worker_offset = 0u;
    uint32_t actual_hvx = 1u;
    uint32_t pairs_base = 0u;
    uint32_t pairs_rem  = 0u;
    if (valid_rows > 0) {
        const uint32_t n_pairs = ((uint32_t) valid_rows + 1u) / 2u;
        const bool use_dma_only = (dma_act_spad != NULL && !act_f16_cache && !src_up && n_hvx > 1);
        worker_offset = use_dma_only ? 1u : 0u;
        actual_hvx = use_dma_only ? MIN((uint32_t) (n_hvx - 1), n_pairs) : MIN((uint32_t) n_hvx, n_pairs);
        pairs_base = n_pairs / actual_hvx;
        pairs_rem  = n_pairs % actual_hvx;
    }

    *state = (activation_transfer_gathered_task_state_t) {
        .dst                    = dst,
        .act_f16_cache          = act_f16_cache,
        .act_f16_cache_n_tokens = act_f16_cache_n_tokens,
        .dma_act_spad           = dma_act_spad,
        .dma_act_row_bytes = dma_act_row_bytes,
        .src_addr          = src_addr,
        .src               = src,
        .src_up            = src_up,
        .worker_offset     = worker_offset,
        .n_tasks           = actual_hvx,
        .n_tot_chunks      = (uint32_t) n_rows,
        .pairs_base        = pairs_base,
        .pairs_rem         = pairs_rem,
        .k_block           = (uint32_t) k_block,
        .matrix_rows       = matrix_rows,
        .cur_a             = (uint32_t) cur_a,
        .mapping_stride    = (uint32_t) mapping_stride,
        .ne11              = (uint32_t) ne11,
        .ne11_div          = ne11 > 1 ? init_fastdiv_values(ne11) : (struct fastdiv_values){0, 0},
        .nb11              = nb11,
        .nb12              = nb12,
        .up_nb1            = up_nb1,
        .up_nb2            = up_nb2,
        .start_row         = (uint32_t) start_row,
        .cne1              = (uint32_t) cne1,
        .k_valid           = (uint32_t) k_valid,
    };
}

static void transfer_activation_chunk_gathered_threaded(
            struct htp_context *ctx,
            __fp16 *dst,
            const __fp16 *act_f16_cache,
            uint32_t act_f16_cache_n_tokens,
            uint8_t *dma_act_spad,
            size_t dma_act_row_bytes,
            dma_addr_t src_addr,
            const float *src,
            const float *src_up,
            int start_row,
            int n_rows,
            int k_block,
            const struct mmid_row_mapping *matrix_rows,
            int cur_a,
            int mapping_stride,
            int ne11,
            size_t nb11,
            size_t nb12,
            size_t up_nb1,
            size_t up_nb2,
            int cne1,
            int n_hvx,
            int k_valid) {
    if (n_rows <= 0) return;
    activation_transfer_gathered_task_state_t state;
    hmx_mmid_init_act_gather_state(&state, dst, act_f16_cache, act_f16_cache_n_tokens, dma_act_spad, dma_act_row_bytes,
                                   src_addr, src, src_up,
                                   start_row, n_rows, k_block,
                                   matrix_rows, cur_a, mapping_stride, ne11, nb11, nb12, up_nb1, up_nb2,
                                   cne1, n_hvx, k_valid);
    work_queue_run(ctx->hvx_queue, transfer_activation_chunk_gathered_worker_fn, &state,
                   state.worker_offset + state.n_tasks);
}

static inline bool hmx_mmid_init_out_scatter_state(
            output_transfer_scattered_task_state_t * state,
            float *dst,
            const __fp16 *vtcm_src,
            uint8_t *dma_out_spad,
            size_t dma_out_row_bytes,
            int start_row,
            int n_rows,
            int n_cols,
            const struct mmid_row_mapping *matrix_rows,
            int cur_a,
            int mapping_stride,
            size_t dst_nb1,
            size_t dst_nb2,
            int cne1,
            int n_hvx) {
    if (n_rows <= 0 || start_row >= cne1) return false;
    const int valid_rows = MIN(n_rows, cne1 - start_row);
    if (valid_rows <= 0) return false;

    const uint32_t n_pairs    = ((uint32_t) valid_rows + 1u) / 2u;
    const bool use_dma_only   = (dma_out_spad != NULL && (size_t) n_cols * sizeof(float) <= dma_out_row_bytes &&
                                 n_hvx > 1);
    const uint32_t worker_offset = use_dma_only ? 1u : 0u;
    const uint32_t actual_hvx = use_dma_only ? MIN((uint32_t) (n_hvx - 1), n_pairs) : MIN((uint32_t) n_hvx, n_pairs);
    const uint32_t pairs_base = n_pairs / actual_hvx;
    const uint32_t pairs_rem  = n_pairs % actual_hvx;

    *state = (output_transfer_scattered_task_state_t) {
        .vtcm_src          = vtcm_src,
        .dma_out_spad      = dma_out_spad,
        .dma_out_row_bytes = dma_out_row_bytes,
        .dst               = dst,
        .worker_offset     = worker_offset,
        .n_tasks           = actual_hvx,
        .n_tot_chunks      = (uint32_t) n_rows,
        .pairs_base        = pairs_base,
        .pairs_rem         = pairs_rem,
        .n_cols            = (uint32_t) n_cols,
        .matrix_rows       = matrix_rows,
        .cur_a             = (uint32_t) cur_a,
        .mapping_stride    = (uint32_t) mapping_stride,
        .dst_nb1           = dst_nb1,
        .dst_nb2           = dst_nb2,
        .start_row         = (uint32_t) start_row,
        .cne1              = (uint32_t) cne1,
    };
    return true;
}

static void transfer_output_chunk_scattered_threaded(
            struct htp_context *ctx,
            float *dst,
            const __fp16 *vtcm_src,
            uint8_t *dma_out_spad,
            size_t dma_out_row_bytes,
            int start_row,
            int n_rows,
            int n_cols,
            const struct mmid_row_mapping *matrix_rows,
            int cur_a,
            int mapping_stride,
            size_t dst_nb1,
            size_t dst_nb2,
            int cne1,
            int n_hvx) {
    output_transfer_scattered_task_state_t state;
    if (!hmx_mmid_init_out_scatter_state(
            &state, dst, vtcm_src, dma_out_spad, dma_out_row_bytes,
            start_row, n_rows, n_cols, matrix_rows, cur_a, mapping_stride,
            dst_nb1, dst_nb2, cne1, n_hvx)) {
        return;
    }
    work_queue_run(ctx->hvx_queue, transfer_output_chunk_scattered_worker_fn, &state,
                   state.worker_offset + state.n_tasks);
}

static void * hmx_mmid_wait_dma(struct htp_context * ctx, dma_queue * dma, uint16_t id) {
    struct htp_thread_trace * trace = &ctx->trace[0];
    htp_trace_event_start(trace, HTP_TRACE_EVT_DMA_WAIT, id);
    void * dst = (void *) dma_queue_pop(dma).dst;
    htp_trace_event_stop(trace, HTP_TRACE_EVT_DMA_WAIT, id);
    return dst;
}

static void hmx_mmid_wait_hmx(struct htp_context * ctx, uint16_t id) {
    struct htp_thread_trace * trace = &ctx->trace[0];
    htp_trace_event_start(trace, HTP_TRACE_EVT_HMX_WAIT, id);
    hmx_queue_pop(ctx->hmx_queue);
    htp_trace_event_stop(trace, HTP_TRACE_EVT_HMX_WAIT, id);
}

struct hmx_mmid_weight_dma {
    uint32_t dst_stride;
    uint32_t src_stride;
    uint32_t width;
    uint32_t rows_per_slab;
};

static inline size_t hmx_mmid_tiled_dma_rows(size_t n_cols, const struct hmx_mmid_weight_dma * weight) {
    return hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS) * weight->rows_per_slab;
}

static inline bool hmx_mmid_submit_weight(dma_queue * queue, const struct hmx_mmid_weight_dma * weight,
                                          void * dst, dma_addr_t src, size_t n_cols, bool tiled) {
    const size_t rows = tiled ? hmx_mmid_tiled_dma_rows(n_cols, weight) : n_cols;
    return dma_queue_push(queue, dma_make_data(dst, src), weight->dst_stride, weight->src_stride, weight->width, rows);
}

struct hmx_mmid_chunk {
    dma_addr_t weight;
    float * dst;
    size_t dst_nb1;
    size_t dst_nb2;
    int expert;
    int expert_rows;
    int m_start;
    int m_rows;
    int n_cols;
    bool first_n_chunk;
};

struct hmx_mmid_pipeline {
    struct htp_context * ctx;
    dma_queue * weight_dma_q;
    const struct htp_tensor * act;
    const struct htp_tensor * act_up;
    const struct mmid_row_mapping * matrix_rows;
    uint32_t mapping_stride;
    int n_hvx;
    int k;
    uint16_t weight_type;
    struct hmx_mmid_weight_dma weight_dma;
    size_t dequant_row_stride;
    tiled_dequant_task_fn_t dequant;
    struct fastdiv_values div_k_tiles;
    int m_chunk;
    int n_chunk;

    void * raw[2];
    __fp16 * weight[2];
    __fp16 * act_tiles[2];
    __fp16 * output[2];
    __fp16 * scales;
    __fp16 * act_f16_cache;
    uint32_t act_f16_cache_n_tokens;
    uint8_t * dma_act_spad;
    size_t dma_act_row_bytes;
    uint8_t * dma_out_spad;
    size_t dma_out_row_bytes;
    hmx_matmul_job_t jobs[2];
    struct hmx_mmid_chunk chunks[2];
    struct hmx_mmid_chunk pending_out[2];
    unsigned int next_raw_slot;
    unsigned int hmx_head;
    unsigned int hmx_count;
    unsigned int act_slot;
    bool raw_pending;
    bool overlap;
    bool fuse_scatter_stage;
};

static bool hmx_mmid_pipeline_init(
        struct hmx_mmid_pipeline * pipe, const struct htp_ops_context * octx,
        const struct htp_mm_context * mmctx, uint32_t n_weights, bool overlap) {
    const struct htp_tensor * w0 = octx->src[0];
    const struct htp_tensor * act = mmctx->act;
    const struct htp_tensor * act_up = mmctx->act_up;
    const uint32_t k = w0->ne[0];
    const unsigned int wtype = w0->type;
    const uint32_t tile_k = htp_tensor_get_tile_k(wtype);
    const uint32_t tile_bytes = htp_tensor_get_tile_size(wtype);
    const uint32_t tile_stride = htp_tensor_get_tile_padded_size(wtype);
    const bool compact = w0->flags & HTP_TENSOR_Q3K_COMPACT;
    const size_t compact_slab_bytes = compact ? htp_q3k_compact_slab_size(k) : 0;
    struct htp_context * ctx = octx->ctx;

    dma_queue * weight_dma_q = ctx->dma[0];

    if (k == 0 || k > HTP_MM_HMX_ROUTED_MAX_K || k % HTP_MM_HMX_TILE_N_COLS != 0 ||
            !tile_k || k % tile_k != 0 || !tile_bytes || tile_stride < tile_bytes ||
            (compact && (wtype != HTP_TYPE_Q3_K || k % 256 != 0 || !compact_slab_bytes || compact_slab_bytes > UINT32_MAX)) ||
            act->ne[0] > k || act->type != HTP_TYPE_F32 || !hex_is_aligned((const void *) act->data, VLEN) ||
            (act_up && (act_up->type != HTP_TYPE_F32 || !hex_is_aligned((const void *) act_up->data, VLEN) ||
                        act_up->ne[0] != act->ne[0] || act_up->ne[1] != act->ne[1] || act_up->ne[2] != act->ne[2] ||
                        (act_up->ne[1] > 1 && (act_up->nb[1] & (VLEN - 1)) != 0) ||
                        (act_up->ne[2] > 1 && (act_up->nb[2] & (VLEN - 1)) != 0))) ||
            (act_up && ((act->ne[1] > 1 && (act->nb[1] & (VLEN - 1)) != 0) ||
                        (act->ne[2] > 1 && (act->nb[2] & (VLEN - 1)) != 0))) ||
            !ctx->hmx_queue || !dma_queue_empty(weight_dma_q)) {
        return false;
    }

    tiled_dequant_task_fn_t dequant = compact ? dequantize_compact_q3_k_to_fp16_task : hmx_get_dequant_worker_fn(wtype, true);
    if (!dequant || wtype == HTP_TYPE_F32 || wtype == HTP_TYPE_BF16 || wtype == HTP_TYPE_F16) {
        return false;
    }

    const uint32_t weight_tiles_per_slab = k / tile_k;
    const uint64_t slab_bytes = compact ? compact_slab_bytes : (uint64_t) weight_tiles_per_slab * tile_bytes;
    uint32_t max_n = 0;
    for (uint32_t w = 0; w < n_weights; ++w) {
        const struct htp_tensor * weight = htp_mm_nx_weight_tensor(octx, mmctx, w);
        const struct htp_tensor * dst = octx->dsts[w];
        if (!weight || !dst || weight->type != wtype || weight->ne[0] != k || weight->ne[2] != w0->ne[2] ||
                !(weight->flags & HTP_TENSOR_TILED) || ((weight->flags ^ w0->flags) & HTP_TENSOR_Q3K_COMPACT) ||
                weight->ne[1] == 0 || weight->ne[1] > INT32_MAX || weight->ne[1] % HTP_MM_HMX_TILE_N_COLS != 0 ||
                (uint64_t) weight->nb[1] * HTP_MM_HMX_TILE_N_COLS != slab_bytes ||
                !hex_is_aligned((const void *) dst->data, VLEN)) {
            return false;
        }
        max_n = MAX(max_n, weight->ne[1]);
    }

    uint32_t max_m = 0;
    uint32_t n_active_experts = 0;
    uint64_t total_expert_rows = 0;
    for (uint32_t expert = 0; expert < mmctx->n_as; ++expert) {
        const uint32_t cnt = mmctx->matrix_row_counts[expert];
        if (cnt > 0) {
            n_active_experts++;
            total_expert_rows += cnt;
            max_m = MAX(max_m, cnt);
        }
    }
    if (max_m == 0) {
        *pipe = (struct hmx_mmid_pipeline) { .ctx = ctx };
        return true;
    }
    if (max_m > INT32_MAX - HTP_MM_HMX_TILE_N_ROWS) {
        return false;
    }

    const struct hmx_mmid_weight_dma weight_dma = {
        .dst_stride = compact ? compact_slab_bytes : tile_stride,
        .src_stride = compact ? compact_slab_bytes : tile_bytes,
        .width = compact ? compact_slab_bytes : tile_bytes,
        .rows_per_slab = compact ? 1 : weight_tiles_per_slab,
    };
    size_t per_n, per_m, per_mn;
    htp_mm_hmx_get_2d_chunk_costs(wtype, k, overlap, tile_stride, &per_n, &per_m, &per_mn);
    const size_t overhead = htp_mm_hmx_get_2d_overhead(overlap, false) + (overlap ? HTP_MM_HMX_TILE_SIZE : 0);
    const size_t padded_m = hex_align_up(max_m, HTP_MM_HMX_TILE_N_ROWS);

    size_t m_chunk, n_chunk, estimated_bytes;
    int solved = htp_mm_hmx_compute_chunks(ctx->vtcm_size, overhead, per_n, overlap ? 2 * per_m : per_m, per_mn, padded_m, max_n,
                                          (size_t) max_n * HTP_MM_HMX_COST_W_DEQUANT,
                                          padded_m * HTP_MM_HMX_COST_A_CONVERT,
                                          &m_chunk, &n_chunk, &estimated_bytes);
    size_t fallback_m_chunk = m_chunk;
    size_t fallback_n_chunk = n_chunk;
    bool tried_full_n_override = false;
    // Prevent a single hot sink expert (max_m > mc_full_n) from splitting n_chunk across all
    // active experts (which would 2x chunks/barriers for every expert). Keep full N when only
    // a small fraction of experts overflow mc_full_n.
    if (solved == 0 && n_chunk < max_n && n_active_experts > 1 && ctx->vtcm_size > overhead) {
        const size_t usable = ctx->vtcm_size - overhead;
        size_t n_fixed = 0, ncmn = 0, mc_denom = 0;
        if (!hex_mul_overflow((size_t) max_n, per_n, &n_fixed) && n_fixed < usable &&
            !hex_mul_overflow((size_t) max_n, per_mn, &ncmn) &&
            !hex_add_overflow(overlap ? 2 * per_m : per_m, ncmn, &mc_denom) && mc_denom > 0) {
            size_t mc_full = hex_align_down((usable - n_fixed) / mc_denom, HTP_MM_HMX_TILE_N_ROWS);
            mc_full = hex_smin(mc_full, padded_m);
            if (mc_full >= HTP_MM_HMX_TILE_N_ROWS) {
                uint32_t extra_m_chunks = 0;
                for (uint32_t expert = 0; expert < mmctx->n_as; ++expert) {
                    const uint32_t cnt = mmctx->matrix_row_counts[expert];
                    if (cnt > mc_full) {
                        extra_m_chunks += (uint32_t) ((cnt + mc_full - 1u) / mc_full - 1u);
                    }
                }
                if ((uint64_t) extra_m_chunks * 4u < (uint64_t) n_active_experts) {
                    m_chunk = mc_full;
                    n_chunk = max_n;
                    tried_full_n_override = true;
                }
            }
        }
    }
    // On 8 MiB VTCM targets (v79/v81), tightening m_chunk to 64 (and halving n_chunk to 256
    // when full act_f16_cache still overflows) for high-reuse ne11==1 routed matmuls
    // (e.g. Qwen4 gate+up K=2048 N=512 at M=512..1024) frees VTCM so 100% of tokens fit in
    // act_f16_cache, eliminating all 8x-redundant DDR activation reads & F32->FP16 conversions.
    if (solved == 0 && overlap && n_chunk == max_n &&
            act->ne[1] == 1 && act->ne[3] == 1 && !act_up && act->type == HTP_TYPE_F32 &&
            (k % 64u) == 0 && act->ne[2] >= 256u && n_active_experts > 1 &&
            total_expert_rows >= 4u * (uint64_t) act->ne[2]) {
        struct htp_mm_hmx_vtcm_layout probe_l;
        htp_mm_hmx_vtcm_layout_build(&probe_l, HTP_MM_KERNEL_HMX_2D, wtype, k, m_chunk, n_chunk, 1,
                                     overlap, 0, tile_stride, 0);
        const size_t probe_used = hex_align_up(probe_l.total_bytes + probe_l.act_area_bytes, 128);
        size_t full_cache_bytes = 0;
        if (!hex_mul_overflow((size_t) act->ne[2], (size_t) k * sizeof(__fp16), &full_cache_bytes) &&
                (probe_used >= ctx->vtcm_size || full_cache_bytes > ctx->vtcm_size - probe_used)) {
            if (m_chunk > 64u) {
                uint32_t extra_m64 = 0;
                for (uint32_t expert = 0; expert < mmctx->n_as; ++expert) {
                    const uint32_t cnt = mmctx->matrix_row_counts[expert];
                    if (cnt > 64u) {
                        extra_m64 += (cnt + 63u) / 64u - 1u;
                    }
                }
                if ((uint64_t) extra_m64 * 4u < (uint64_t) n_active_experts) {
                    m_chunk = 64u;
                }
            }
            // If full_cache_bytes STILL exceeds remaining VTCM after m_chunk tightening, check if
            // halving n_chunk (e.g. 512 -> 256) unlocks 100% act_f16_cache fit.
            if (n_weights >= 2u && n_chunk >= 512u && (n_chunk % 2u) == 0u && ((n_chunk / 2u) % HTP_MM_HMX_TILE_N_COLS) == 0u) {
                struct htp_mm_hmx_vtcm_layout probe_m;
                htp_mm_hmx_vtcm_layout_build(&probe_m, HTP_MM_KERNEL_HMX_2D, wtype, k, m_chunk, n_chunk, 1,
                                             overlap, 0, tile_stride, 0);
                const size_t used_m = hex_align_up(probe_m.total_bytes + probe_m.act_area_bytes, 128);
                if (used_m >= ctx->vtcm_size || full_cache_bytes > ctx->vtcm_size - used_m) {
                    const size_t half_n = n_chunk / 2u;
                    struct htp_mm_hmx_vtcm_layout probe_hn;
                    htp_mm_hmx_vtcm_layout_build(&probe_hn, HTP_MM_KERNEL_HMX_2D, wtype, k, m_chunk, half_n, 1,
                                                 overlap, 0, tile_stride, 0);
                    const size_t used_hn = hex_align_up(probe_hn.total_bytes + probe_hn.act_area_bytes, 128);
                    if (used_hn <= ctx->vtcm_size && full_cache_bytes <= ctx->vtcm_size - used_hn) {
                        n_chunk = half_n;
                    }
                }
            }
        }
    }
    struct htp_mm_hmx_vtcm_layout layout;
    for (;;) {
        if (solved == 0) {
            htp_mm_hmx_vtcm_layout_build(&layout, HTP_MM_KERNEL_HMX_2D, wtype, k, m_chunk, n_chunk, 1,
                                         overlap, 0, tile_stride, 0);
            size_t bytes;
            const size_t dma_rows = hmx_mmid_tiled_dma_rows(n_chunk, &weight_dma);
            if (!hex_add_overflow(layout.total_bytes, overlap ? layout.act_area_bytes : 0, &bytes) && bytes <= ctx->vtcm_size &&
                    dma_rows <= DMA_MAX_NROWS && layout.weight_area_bytes <= DMA_MAX_SIZE_24B) {
                break;
            }
        }
        if (tried_full_n_override) {
            m_chunk = fallback_m_chunk;
            n_chunk = fallback_n_chunk;
            tried_full_n_override = false;
            continue;
        }
        if (!compact || overlap || (solved == 0 && m_chunk == HTP_MM_HMX_TILE_N_ROWS && n_chunk == HTP_MM_HMX_TILE_N_COLS)) {
            return false;
        }
        // The solver reserves alignment headroom. Retry the exact minimum layout
        // used by host admission when a preferred serial compact chunk cannot fit.
        m_chunk = HTP_MM_HMX_TILE_N_ROWS;
        n_chunk = HTP_MM_HMX_TILE_N_COLS;
        solved = 0;
    }

    *pipe = (struct hmx_mmid_pipeline) {
        .ctx = ctx,
        .weight_dma_q = weight_dma_q,
        .act = act,
        .act_up = act_up,
        .matrix_rows = mmctx->matrix_rows,
        .mapping_stride = mmctx->mapping_stride,
        .n_hvx = octx->n_hvx,
        .k = k,
        .weight_type = wtype,
        .weight_dma = weight_dma,
        .dequant_row_stride = compact ? compact_slab_bytes / HTP_MM_HMX_TILE_N_COLS : htp_tensor_get_row_size(wtype, k),
        .dequant = dequant,
        .div_k_tiles = init_fastdiv_values(k / HTP_MM_HMX_TILE_N_COLS),
        .m_chunk = m_chunk,
        .n_chunk = n_chunk,
        .act_tiles = {
            VTCM_LAYOUT_PTR(__fp16, ctx->vtcm_base, layout.off_act),
            VTCM_LAYOUT_PTR_OPTIONAL(__fp16, ctx->vtcm_base, layout.total_bytes, overlap),
        },
        .scales = VTCM_LAYOUT_PTR(__fp16, ctx->vtcm_base, layout.off_scales),
        .overlap = overlap,
    };
    for (unsigned int slot = 0; slot < (overlap ? 2 : 1); ++slot) {
        pipe->raw[slot] = VTCM_LAYOUT_PTR(void, ctx->vtcm_base, layout.off_weight[slot]);
        pipe->weight[slot] = VTCM_LAYOUT_PTR(__fp16, ctx->vtcm_base, layout.off_scratch[slot]);
        pipe->output[slot] = VTCM_LAYOUT_PTR(__fp16, ctx->vtcm_base, layout.off_dst[slot]);
    }
    hmx_init_column_scales(pipe->scales, Q6_V_vsplat_R(0x3c00));

    // Carve remaining VTCM (especially abundant on 12 MB v85) in priority order:
    // 1) Pre-converted FP16 activation cache for ne11==1 routed matmuls (eliminates top-k redundant DDR reads & conversions)
    // 2) Per-worker (i = 1..n_hvx-1, whose hardware DM0 is independent of htp-main's ctx->dma[0]) VTCM-staged DMA
    //    output writeback (eliminates L2 write-allocate RFO for n_chunk >= 512, hidden behind dequant via defer_flush)
    // 3) Per-worker VTCM-staged DMA uncached activation gather (for down_proj k >= 512).
    const uint32_t dma_workers = (octx->n_hvx > 1) ? (uint32_t) (octx->n_hvx - 1) : 0u;
    size_t vtcm_cursor = hex_align_up(layout.total_bytes + (overlap ? layout.act_area_bytes : 0), 128);

    if (act->ne[1] == 1 && act->ne[3] == 1 && !act_up && act->type == HTP_TYPE_F32 &&
            (k % 64u) == 0 && act->ne[2] > 0 && n_active_experts > 1 &&
            total_expert_rows >= 2u * (uint64_t) act->ne[2]) {
        const uint32_t n_tokens = act->ne[2];
        const size_t row_f16_bytes = (size_t) k * sizeof(__fp16);
        const size_t avail_vtcm = (vtcm_cursor <= ctx->vtcm_size) ? (ctx->vtcm_size - vtcm_cursor) : 0u;
        const uint32_t max_fit_tokens = (row_f16_bytes > 0u) ? (uint32_t) (avail_vtcm / row_f16_bytes) : 0u;
        uint32_t cache_tokens = 0u;
        if (max_fit_tokens >= n_tokens) {
            cache_tokens = n_tokens;
        } else if (max_fit_tokens >= 64u && (uint64_t) max_fit_tokens * 4u >= (uint64_t) n_tokens &&
                   total_expert_rows >= 4u * (uint64_t) n_tokens) {
            cache_tokens = max_fit_tokens;
        }
        size_t cache_bytes = 0;
        if (cache_tokens > 0u && !hex_mul_overflow((size_t) cache_tokens, row_f16_bytes, &cache_bytes)) {
            cache_bytes = hex_align_up(cache_bytes, 128);
            const uint32_t fill_tasks = MIN((uint32_t) octx->n_hvx, cache_tokens);
            const size_t row_f32_bytes = hex_align_up((size_t) k * sizeof(float), 128);
            const size_t scratch_needed = (size_t) fill_tasks * 2u * row_f32_bytes;
            // Reuse pipe->weight[0] (layout.scratch_bytes[0]) as temporary F32 DMA staging before weight work starts.
            uint8_t * fill_dma_spad = (layout.scratch_bytes[0] >= scratch_needed) ? (uint8_t *) pipe->weight[0] : NULL;
            const bool direct_src_aligned = hex_is_aligned((void *) act->data, VLEN) && ((act->nb[2] & (VLEN - 1)) == 0);
            // Full cache only reads DDR during fill (via DMA spad or aligned HVX load);
            // partial cache also reads uncached tokens directly via 128B-aligned HVX vmem in mixed gather.
            const bool cache_io_ok = (cache_tokens >= n_tokens)
                ? (fill_dma_spad != NULL || direct_src_aligned)
                : direct_src_aligned;
            if (cache_io_ok &&
                    vtcm_cursor <= ctx->vtcm_size && cache_bytes <= ctx->vtcm_size - vtcm_cursor) {
                pipe->act_f16_cache = (__fp16 *) ((uint8_t *) ctx->vtcm_base + vtcm_cursor);
                pipe->act_f16_cache_n_tokens = (cache_tokens >= n_tokens) ? UINT32_MAX : cache_tokens;
                vtcm_cursor += cache_bytes;

                hmx_mmid_act_cache_fill_state_t fill_state = {
                    .dst_f16       = pipe->act_f16_cache,
                    .dma_spad      = fill_dma_spad,
                    .dma_row_bytes = row_f32_bytes,
                    .src_addr      = act->data,
                    .src_ptr       = (const float *) act->data,
                    .src_nb2       = act->nb[2],
                    .n_tokens      = cache_tokens,
                    .k_block       = k,
                    .k_valid       = act->ne[0],
                    .n_tasks       = fill_tasks,
                };
                work_queue_run(ctx->hvx_queue, hmx_mmid_act_cache_fill_worker_fn, &fill_state, fill_tasks);
            }
        }
    }

    // Stage scattered output writeback via L2-bypass DMA for wide rows (n_chunk >= 1024, e.g.
    // down_proj N=2048 -> 8 KiB/row). Narrow gate+up rows (N=512 -> 2 KiB/row) stay on L2
    // write-combining HVX stores because per-2KiB DMA descriptor + flush stalls outweigh RFO.
    // Require 128B stride alignment across all outputs for clean DMA/L2 isolation.
    if (dma_workers > 0u && n_chunk >= 1024) {
        bool dst_l2_aligned = true;
        for (uint32_t w = 0; w < n_weights; ++w) {
            if (((octx->dsts[w]->nb[1] & (VLEN - 1)) != 0) || ((octx->dsts[w]->nb[2] & (VLEN - 1)) != 0)) {
                dst_l2_aligned = false;
                break;
            }
        }
        if (dst_l2_aligned) {
            const size_t out_row_bytes = hex_align_up((size_t) n_chunk * sizeof(float), 128);
            const size_t out_spad_bytes = (size_t) dma_workers * 4u * out_row_bytes;
            if (vtcm_cursor <= ctx->vtcm_size && out_spad_bytes <= ctx->vtcm_size - vtcm_cursor) {
                pipe->dma_out_spad = (uint8_t *) ctx->vtcm_base + vtcm_cursor;
                pipe->dma_out_row_bytes = out_row_bytes;
                vtcm_cursor += out_spad_bytes;
            }
        }
    }

    // Stage uncached activation gather via worker DMA for down_proj (k >= 512): keeps all
    // activation reads off L2 and lets worker 0 (htp-main) skip gather+scatter completely,
    // poll weight DMA at t=0, and absorb extra dequant tiles via dynamic tile stealing.
    if (dma_workers > 0u && !pipe->act_f16_cache && !act_up && act->type == HTP_TYPE_F32 && k >= 512) {
        const size_t act_row_bytes = hex_align_up((size_t) k * sizeof(float), 128);
        const size_t act_spad_bytes = (size_t) dma_workers * 4u * act_row_bytes;
        if (vtcm_cursor <= ctx->vtcm_size && act_spad_bytes <= ctx->vtcm_size - vtcm_cursor) {
            pipe->dma_act_spad = (uint8_t *) ctx->vtcm_base + vtcm_cursor;
            pipe->dma_act_row_bytes = act_row_bytes;
            vtcm_cursor += act_spad_bytes;
        }
    }
    // Enable 3-stage fused gather(c)+scatter(c-2)+wait_dma(c)+dequant(c) pipeline (1 work_queue_run/chunk,
    // 2 in-flight HMX jobs, zero DM0 bubble, deferred scatter DMA flush hidden behind dequant) for all
    // overlapped routed matmuls (both gate+up n_weights>=2 and single-weight down_proj n_weights==1).
    pipe->fuse_scatter_stage = overlap;
    return true;
}

static void hmx_mmid_pipeline_store(struct hmx_mmid_pipeline * pipe, unsigned int slot) {
    const struct hmx_mmid_chunk * chunk = &pipe->pending_out[slot];
    hmx_mmid_wait_hmx(pipe->ctx, slot);
    transfer_output_chunk_scattered_threaded(
        pipe->ctx, chunk->dst, pipe->output[slot],
        pipe->dma_out_spad, pipe->dma_out_row_bytes,
        chunk->m_start, chunk->m_rows, chunk->n_cols,
        pipe->matrix_rows, chunk->expert, pipe->mapping_stride, chunk->dst_nb1, chunk->dst_nb2, chunk->expert_rows, pipe->n_hvx);
}

static bool hmx_mmid_pipeline_compute(struct hmx_mmid_pipeline * pipe, unsigned int slot) {
    struct htp_context * ctx = pipe->ctx;
    const struct hmx_mmid_chunk * chunk = &pipe->chunks[slot];
    const uint32_t k_tiles = pipe->k / HTP_MM_HMX_TILE_N_COLS;

    bool has_out = false;
    struct hmx_mmid_chunk out_chunk = {0};
    if (pipe->fuse_scatter_stage && pipe->hmx_count >= 2u) {
        hmx_mmid_wait_hmx(ctx, slot);
        out_chunk = pipe->pending_out[slot];
        has_out = true;
        pipe->hmx_head ^= 1u;
        pipe->hmx_count--;
    }

    const bool use_fused_wq = pipe->fuse_scatter_stage
        ? true
        : (pipe->overlap && pipe->hmx_count > 0u && chunk->first_n_chunk && pipe->dequant && chunk->m_rows > 0);

    if (use_fused_wq) {
        hmx_mmid_fused_stage_state_t fs = {0};
        int total_threads = 0;

        if (has_out) {
            fs.has_out = hmx_mmid_init_out_scatter_state(
                &fs.out, out_chunk.dst, pipe->output[slot],
                pipe->dma_out_spad, pipe->dma_out_row_bytes,
                out_chunk.m_start, out_chunk.m_rows, out_chunk.n_cols,
                pipe->matrix_rows, out_chunk.expert, pipe->mapping_stride,
                out_chunk.dst_nb1, out_chunk.dst_nb2, out_chunk.expert_rows, pipe->n_hvx);
            if (fs.has_out) {
                total_threads = MAX(total_threads, (int) (fs.out.worker_offset + fs.out.n_tasks));
            }
        }

        if (chunk->first_n_chunk) {
            pipe->act_slot ^= pipe->overlap;
            if (chunk->m_rows > 0) {
                hmx_mmid_init_act_gather_state(
                    &fs.act, pipe->act_tiles[pipe->act_slot],
                    pipe->act_f16_cache, pipe->act_f16_cache_n_tokens, pipe->dma_act_spad, pipe->dma_act_row_bytes,
                    pipe->act->data, (const float *) pipe->act->data,
                    pipe->act_up ? (const float *) pipe->act_up->data : NULL,
                    chunk->m_start, chunk->m_rows, pipe->k,
                    pipe->matrix_rows, chunk->expert, pipe->mapping_stride,
                    pipe->act->ne[1], pipe->act->nb[1], pipe->act->nb[2],
                    pipe->act_up ? pipe->act_up->nb[1] : 0, pipe->act_up ? pipe->act_up->nb[2] : 0,
                    chunk->expert_rows, pipe->n_hvx, pipe->act->ne[0]);
                fs.has_act = true;
                total_threads = MAX(total_threads, (int) (fs.act.worker_offset + fs.act.n_tasks));
            }
        }

        if (pipe->dequant) {
            const size_t n_col_tiles = hmx_ceil_div(chunk->n_cols, HTP_MM_HMX_TILE_N_COLS);
            const bool compact = pipe->dequant == dequantize_compact_q3_k_to_fp16_task;
            const uint32_t n_weight_tiles = (uint32_t) pipe->k / (compact ? 256u : htp_tensor_get_tile_k(pipe->weight_type));
            const size_t n_tot_tiles = n_col_tiles * n_weight_tiles;
            const size_t n_tiles_per_task = (pipe->n_hvx == 1) ? n_tot_tiles : hmx_ceil_div(n_tot_tiles, pipe->n_hvx);
            const uint32_t dq_n_tasks = (uint32_t) ((n_tot_tiles + n_tiles_per_task - 1) / n_tiles_per_task);

            fs.dq = (tiled_dequantize_state_t) {
                .dst               = pipe->weight[slot],
                .src               = NULL,
                .task_fn           = pipe->dequant,
                .n_k_tiles_div     = pipe->div_k_tiles,
                .n_k_tiles         = k_tiles,
                .n_weight_tiles    = n_weight_tiles,
                .n_tot_tiles       = (uint32_t) n_tot_tiles,
                .n_tiles_per_task  = (uint32_t) n_tiles_per_task,
                .tile_size         = htp_tensor_get_tile_size(pipe->weight_type),
                .aligned_tile_size = htp_tensor_get_tile_padded_size(pipe->weight_type),
                .n_tasks           = dq_n_tasks,
                .n_cols            = (uint32_t) chunk->n_cols,
                .k_block           = (uint32_t) pipe->k,
                .row_stride        = pipe->dequant_row_stride,
                .weight_type       = pipe->weight_type,
            };
            fs.has_dq = true;
            fs.ctx = ctx;
            fs.weight_dma_q = pipe->weight_dma_q;
            fs.dma_slot = (uint16_t) slot;
            fs.wait_dma = true;
            atomic_init(&fs.raw_ready, 0u);
            atomic_init(&fs.dq_next, 0u);
            const uint32_t dq_threads_u = (uint32_t) hex_smin((int) dq_n_tasks, pipe->n_hvx);
            // Enable dynamic atomic tile stealing ONLY when I/O is asymmetric (worker_offset > 0,
            // i.e. DMA workers 1..n-1 handle gather/scatter while worker 0 polls weight DMA at t=0
            // and starts dequant early). Symmetric I/O (Gate+Up, worker_offset == 0) keeps static
            // slicing to avoid shared-line atomic contention when all workers start simultaneously.
            const bool asymmetric_io = (fs.has_act && fs.act.worker_offset > 0u) ||
                                       (fs.has_out && fs.out.worker_offset > 0u);
            if (asymmetric_io && dq_threads_u > 1u && n_tot_tiles >= 4u * dq_threads_u) {
                uint32_t step = (uint32_t) (n_tot_tiles / (4u * dq_threads_u));
                if (step > 32u) step = 32u;
                if (step < 4u)  step = 4u;
                fs.dq_step = step;
            } else {
                fs.dq_step = 0u;
            }
            total_threads = MAX(total_threads, (int) dq_threads_u);
        }

        if (total_threads > 0) {
            work_queue_run(ctx->hvx_queue, hmx_mmid_fused_stage_worker_fn, &fs, (unsigned int) total_threads);
            if (fs.wait_dma && atomic_load_explicit(&fs.raw_ready, memory_order_relaxed) != 1u) {
                return false;
            }
        } else if (!hmx_mmid_wait_dma(ctx, pipe->weight_dma_q, slot)) {
            return false;
        }
    } else {
        if (chunk->first_n_chunk) {
            // Overlap HVX activation gather+FP16 convert with the in-flight weight DMA for this chunk.
            pipe->act_slot ^= pipe->overlap;
            transfer_activation_chunk_gathered_threaded(
                ctx, pipe->act_tiles[pipe->act_slot],
                pipe->act_f16_cache, pipe->act_f16_cache_n_tokens, pipe->dma_act_spad, pipe->dma_act_row_bytes,
                pipe->act->data, (const float *) pipe->act->data,
                pipe->act_up ? (const float *) pipe->act_up->data : NULL,
                chunk->m_start, chunk->m_rows, pipe->k,
                pipe->matrix_rows, chunk->expert, pipe->mapping_stride,
                pipe->act->ne[1], pipe->act->nb[1], pipe->act->nb[2],
                pipe->act_up ? pipe->act_up->nb[1] : 0, pipe->act_up ? pipe->act_up->nb[2] : 0,
                chunk->expert_rows, pipe->n_hvx, pipe->act->ne[0]);
        }

        void * raw = hmx_mmid_wait_dma(ctx, pipe->weight_dma_q, slot);
        if (!raw) {
            return false;
        }

        dequantize_tiled_weight_chunk_to_fp16_tiles(
            ctx, pipe->weight[slot], raw, chunk->n_cols, pipe->k, pipe->dequant_row_stride,
            pipe->weight_type, k_tiles, pipe->div_k_tiles, pipe->dequant, pipe->n_hvx);
    }

    hmx_matmul_job_init(&pipe->jobs[slot], pipe->output[slot], pipe->act_tiles[pipe->act_slot], pipe->weight[slot],
                        pipe->scales, hmx_ceil_div(chunk->m_rows, HTP_MM_HMX_TILE_N_ROWS),
                        hmx_ceil_div(chunk->n_cols, HTP_MM_HMX_TILE_N_COLS), k_tiles);
    if (!hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &pipe->jobs[slot]))) {
        return false;
    }

    if (!pipe->fuse_scatter_stage && pipe->hmx_count > 0u) {
        hmx_mmid_pipeline_store(pipe, pipe->hmx_head);
        pipe->hmx_count = 0u;
    }

    pipe->pending_out[slot] = *chunk;
    if (pipe->hmx_count == 0u) {
        pipe->hmx_head = slot;
    }
    pipe->hmx_count++;
    return true;
}

static bool hmx_mmid_pipeline_submit(struct hmx_mmid_pipeline * pipe, const struct hmx_mmid_chunk * chunk) {
    const unsigned int slot = pipe->next_raw_slot;
    if (!hmx_mmid_submit_weight(pipe->weight_dma_q, &pipe->weight_dma, pipe->raw[slot], chunk->weight,
                                chunk->n_cols, true)) {
        return false;
    }
    pipe->chunks[slot] = *chunk;

    if (!pipe->overlap) {
        if (!hmx_mmid_pipeline_compute(pipe, slot)) {
            return false;
        }
        hmx_mmid_pipeline_store(pipe, slot);
        pipe->hmx_count = 0u;
        return true;
    }

    if (pipe->raw_pending && !hmx_mmid_pipeline_compute(pipe, slot ^ 1u)) {
        return false;
    }
    pipe->raw_pending = true;
    pipe->next_raw_slot ^= 1u;
    return true;
}

static bool hmx_mmid_pipeline_finish(struct hmx_mmid_pipeline * pipe) {
    if (pipe->raw_pending && !hmx_mmid_pipeline_compute(pipe, pipe->next_raw_slot ^ 1u)) {
        return false;
    }
    pipe->raw_pending = false;
    while (pipe->hmx_count > 0u) {
        hmx_mmid_pipeline_store(pipe, pipe->hmx_head);
        pipe->hmx_head ^= 1u;
        pipe->hmx_count--;
    }
    return true;
}

static void hmx_mmid_pipeline_abort(struct htp_context * ctx) {
    dma_queue_flush(ctx->dma[0]);
    hmx_queue_flush(ctx->hmx_queue);
}

// Return 0 to keep legacy serial HMX, or -1 when compact weights cannot be scheduled.
static int hmx_mmid_pipeline_select(
        struct hmx_mmid_pipeline * pipe, const struct htp_ops_context * octx,
        const struct htp_mm_context * mmctx, uint32_t n_weights, bool overlap) {
    if (overlap && hmx_mmid_pipeline_init(pipe, octx, mmctx, n_weights, true)) {
        return 1;
    }
    if (octx->src[0]->flags & HTP_TENSOR_Q3K_COMPACT) {
        const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
        if (!overlap && kparams->moe_hmx_serial) {
            // Opt-in only (GGML_HEXAGON_MOE_HMX_SERIAL=1): the serial + compact skeleton in
            // hmx_mm_id_2d_f32 has never been validated bit-exactly on device, and the author
            // only validated the pipeline path, so the default stays on the pipeline.
            return 0;
        }
        return hmx_mmid_pipeline_init(pipe, octx, mmctx, n_weights, false) ? 1 : -1;
    }
    return 0;
}

static int hmx_mm_id_2d_f32(struct htp_context *ctx,
                                         dma_queue *weight_dma,
                                         float *restrict dst,
                                         const float *activation,
                                         const float *activation_up,
                                         dma_addr_t weight,
                                         int m, int k, int n,
                                         int k_valid,
                                         int ne11,
                                         size_t act_nb1, size_t act_nb2,
                                         size_t up_nb1, size_t up_nb2,
                                         size_t dst_nb1, size_t dst_nb2,
                                         int weight_stride,
                                         int weight_type,
                                         int tile_size,
                                         int aligned_tile_size,
                                         const struct mmid_row_mapping *matrix_rows,
                                         int cur_a,
                                         int mapping_stride,
                                         int m_start,
                                         int m_end,
                                         int n_hvx,
                                         struct hmx_mmid_pipeline * pipe,
                                         bool compact) {
    if (pipe) {
        for (int mr = m_start; mr < m_end;) {
            const int m_rows = MIN(pipe->m_chunk, m_end - mr);
            for (int nc = 0; nc < n;) {
                const int n_cols = MIN(pipe->n_chunk, n - nc);
                const struct hmx_mmid_chunk chunk = {
                    .weight = weight + (size_t) nc * weight_stride,
                    .dst = dst + nc,
                    .dst_nb1 = dst_nb1,
                    .dst_nb2 = dst_nb2,
                    .expert = cur_a,
                    .expert_rows = m,
                    .m_start = mr,
                    .m_rows = m_rows,
                    .n_cols = n_cols,
                    .first_n_chunk = nc == 0,
                };
                if (!hmx_mmid_pipeline_submit(pipe, &chunk)) {
                    return -1;
                }
                nc += n_cols;
            }
            mr += m_rows;
        }
        return 0;
    }

    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const int cne1 = m;
    const int m_core = m_end - m_start;
    const int m_core_padded = hex_align_up(m_core > 0 ? m_core : 1, 32);

    if (k % 32 != 0 || n % 32 != 0) { return -1; }
    if (!hex_is_aligned(dst, VLEN) || !hex_is_aligned(activation, VLEN)) { return -1; }
    if (activation_up && (!hex_is_aligned(activation_up, VLEN) ||
                          (ne11 > 1 && ((act_nb1 & (VLEN - 1)) != 0 || (up_nb1 & (VLEN - 1)) != 0)) ||
                          (act_nb2 & (VLEN - 1)) != 0 || (up_nb2 & (VLEN - 1)) != 0)) {
        return -1;
    }

    // Only reachable through the opt-in branch of hmx_mmid_pipeline_select(): the serial
    // + compact skeleton is not validated bit-exactly on device, the default compact path
    // stays on hmx_mmid_pipeline_*. A compact slab is a contiguous run of 32 rows for all
    // of K, so the weight DMA below is a flat copy of one slab-sized row per 32 columns.
    const size_t compact_slab_bytes = compact ? htp_q3k_compact_slab_size((uint32_t) k) : 0;
    if (compact && (weight_type != HTP_TYPE_Q3_K || compact_slab_bytes == 0 || compact_slab_bytes > UINT32_MAX)) {
        FARF(ERROR, "hmx-mm-id-2d: unsupported compact layout : k %d", k);
        return -1;
    }

    const size_t row_stride = compact ? compact_slab_bytes / 32 : htp_tensor_get_row_size(weight_type, k);
    if (row_stride == 0) {
        return -1;
    }

    const int n_k_tiles = k / HTP_MM_HMX_TILE_N_COLS;
    const struct fastdiv_values n_k_tiles_div = init_fastdiv_values(n_k_tiles);

    const size_t vtcm_budget  = ctx->vtcm_size;
    size_t vtcm_used = 0;

    const bool is_tiled = (tile_size > 0);
    tiled_dequant_task_fn_t dequant_worker_fn = compact ? dequantize_compact_q3_k_to_fp16_task :
                                                   hmx_get_dequant_worker_fn(weight_type, is_tiled);

    // Compact: slab-sized strides, one DMA row per 32 columns (see above).
    const struct hmx_mmid_weight_dma weight_transfer = {
        .dst_stride = compact ? (uint32_t) compact_slab_bytes : (is_tiled ? aligned_tile_size : row_stride),
        .src_stride = compact ? (uint32_t) compact_slab_bytes : (is_tiled ? tile_size : weight_stride),
        .width = compact ? (uint32_t) compact_slab_bytes : (is_tiled ? tile_size : row_stride),
        .rows_per_slab = compact ? 1 : k / htp_tensor_get_tile_k(weight_type),
    };

    size_t size_per_n = 0, size_per_m = 0, size_per_mn = 0;
    htp_mm_hmx_get_2d_chunk_costs(weight_type, k, /*pipeline=*/false, aligned_tile_size,
                                  &size_per_n, &size_per_m, &size_per_mn);

    const size_t overhead = htp_mm_hmx_get_2d_overhead(/*pipeline=*/false, /*is_matmul_id=*/true);
    size_t m_chunk_n_rows = 0, n_chunk_n_cols = 0;
    if (htp_mm_hmx_compute_chunks(vtcm_budget, overhead, size_per_n, size_per_m, size_per_mn,
                           m_core_padded, n,
                           /*m_block_cost=*/(size_t) n * HTP_MM_HMX_COST_W_DEQUANT,
                           /*n_block_cost=*/(size_t) m_core_padded * HTP_MM_HMX_COST_A_CONVERT, &m_chunk_n_rows, &n_chunk_n_cols, &vtcm_used)) {
        FARF(ERROR, "hmx-mm-id-2d: VTCM too small : m %d k %d n %d budget %zu", m_core_padded, k, n, vtcm_budget);
        return -1;
    }

    struct htp_mm_hmx_vtcm_layout layout;
    htp_mm_hmx_vtcm_layout_build(&layout, HTP_MM_KERNEL_HMX_2D, weight_type, k, m_chunk_n_rows, n_chunk_n_cols, 1,
                                 /*pipeline=*/false, /*act_hvx=*/0, aligned_tile_size, /*bias_size=*/0);
    if (layout.total_bytes > vtcm_budget) {
        FARF(ERROR, "hmx-mm-id-2d: VTCM overflow: used %zu budget %zu", layout.total_bytes, vtcm_budget);
        return -1;
    }

    void   *vtcm_weight   = VTCM_LAYOUT_PTR(void, ctx->vtcm_base, layout.off_weight[0]);
    __fp16 *vtcm_f16_act  = VTCM_LAYOUT_PTR(__fp16, ctx->vtcm_base, layout.off_act);
    __fp16 *vtcm_output   = VTCM_LAYOUT_PTR(__fp16, ctx->vtcm_base, layout.off_dst[0]);
    void   *vtcm_scratch0 = VTCM_LAYOUT_PTR(void, ctx->vtcm_base, layout.off_scratch[0]);
    __fp16 *vtcm_scales   = VTCM_LAYOUT_PTR(__fp16, ctx->vtcm_base, layout.off_scales);

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hmx_matmul_job_t job;
    void *vtcm_raw_bufs[2] = { vtcm_weight, dequant_worker_fn ? vtcm_weight : vtcm_scratch0 };
    void *vtcm_weight_bufs[2] = { dequant_worker_fn ? vtcm_scratch0 : vtcm_weight, vtcm_scratch0 };
    const int n_chunk_cnt = hmx_ceil_div(n, n_chunk_n_cols);

    for (size_t mr = (size_t) m_start; mr < (size_t) m_end; mr += m_chunk_n_rows) {
        const size_t n_rows = hex_smin((size_t) m_end - mr, m_chunk_n_rows);
        const size_t n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);

        transfer_activation_chunk_gathered_threaded(
            ctx, vtcm_f16_act, NULL, 0u, NULL, 0, (dma_addr_t) (uintptr_t) activation,
            activation, activation_up, (int) mr, (int) n_rows, k,
            matrix_rows, cur_a, mapping_stride, ne11, act_nb1, act_nb2, up_nb1, up_nb2, cne1, n_hvx, k_valid);

        // A0: Pre-fetch the first weight chunk (nc = 0)
        if (n > 0) {
            const size_t n_cols = hex_smin((size_t) n, n_chunk_n_cols);
            if (!hmx_mmid_submit_weight(weight_dma, &weight_transfer, vtcm_raw_bufs[0], weight, n_cols, is_tiled)) {
                FARF(ERROR, "hmx-mm-id-2d: weight DMA submit failed for the first chunk");
                return -1;
            }
        }

        for (int i = 0; i < n_chunk_cnt; ++i) {
            const size_t nc = (size_t) i * n_chunk_n_cols;
            const size_t n_cols = hex_smin((size_t) n - nc, n_chunk_n_cols);
            const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

            // A: Wait for weight DMA
            void * curr_raw = hmx_mmid_wait_dma(ctx, weight_dma, (uint16_t) i);

            // B: Weight Dequantize (Threaded)
            dequantize_tiled_weight_chunk_to_fp16_tiles(
                ctx, vtcm_weight_bufs[i % 2], curr_raw,
                n_cols, k, row_stride, weight_type,
                n_k_tiles, n_k_tiles_div, dequant_worker_fn, n_hvx
            );

            // Start weight DMA for the next chunk early
            const size_t nc_next = nc + n_chunk_n_cols;
            if (nc_next < (size_t) n) {
                const size_t n_cols_next = hex_smin((size_t) n - nc_next, n_chunk_n_cols);
                if (!hmx_mmid_submit_weight(weight_dma, &weight_transfer, vtcm_raw_bufs[(i + 1) % 2],
                                            weight + nc_next * weight_stride, n_cols_next, is_tiled)) {
                    // Nothing is queued at this point (the chunk was popped above and the
                    // next descriptor was rejected), so there is no DMA/HMX state to flush.
                    FARF(ERROR, "hmx-mm-id-2d: weight DMA submit failed for chunk %zu", nc_next);
                    return -1;
                }
            }

            // C: HMX Compute (Queue-based)
            hmx_matmul_job_init(&job, vtcm_output, vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[i % 2], vtcm_scales, n_row_tiles, n_col_tiles, k / HTP_MM_HMX_TILE_N_ROWS);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job));
            hmx_mmid_wait_hmx(ctx, (uint16_t) i);

            // D: Output Store
            transfer_output_chunk_scattered_threaded(
                ctx, dst + nc, vtcm_output, NULL, 0, (int) mr, (int) n_rows, (int) n_cols,
                matrix_rows, cur_a, mapping_stride, dst_nb1, dst_nb2, cne1, n_hvx);
        }
    }

    return 0;
}

// --- Dispatchers and Public Entry Points ---

// ---------------------------------------------------------------------------
// Fused MUL_MAT (hc_{attn,ffn}_up: [256, 8192] tiled quant) + DSV4_HC_PRE (gated)
// Eliminates the FP32 intermediate write+read DDR traffic and dequantizes
// the tiled weights ONCE into VTCM for the entire chunk.
// ---------------------------------------------------------------------------

typedef struct {
    const __fp16 * vtcm_out;       // HMX output tiles for current stream: [ceil(n_rows/32), 64] tiles
    float        * vtcm_acc;       // FP32 accumulator in VTCM: [n_rows, 2048]
    uint8_t      * vtcm_x_dma;     // per-thread double-buffered 2-row x DMA (n_hvx * 32 KB)
    uint8_t      * vtcm_d_dma;     // per-thread double-buffered 2-row dst DMA (n_hvx * 32 KB)
    dma_addr_t     hc_x_addr;      // DDR base of hc_x [2048, 4, M]
    dma_addr_t     dst_addr;       // DDR base of hc_mixed [2048, M]
    uint32_t       mr;             // token start offset for current M block
    uint32_t       n_rows;         // valid tokens in current M block
    uint32_t       stream;         // stream index 0..3
    uint32_t       n_pairs_total;  // (n_rows + 1) / 2
    float          scale;
} hmx_hc_pre_epilogue_state_t;

static inline __attribute__((always_inline)) void hmx_hc_pre_sigmoid_x4(
        HVX_Vector g0, HVX_Vector g1, HVX_Vector g2, HVX_Vector g3,
        HVX_Vector * s0, HVX_Vector * s1, HVX_Vector * s2, HVX_Vector * s3) {
    // Clamp to [-85, 85] to match dsv4-hc-ops.c: Q6_Vw_equals_Vsf rounds to nearest, so
    // g in (86.6434, 87.0] yields round(g*0.5*log2(e))==63 -> biased exp 253 -> subnormal NR seed flushed to 0 by HVX FTZ.
    const HVX_Vector max_exp = hvx_vec_splat_f32(85.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-85.0f);
    const HVX_Vector v_hl2   = hvx_vec_splat_f32(0.5f * 1.442695022f);
    const HVX_Vector v_l2    = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector v_magic = Q6_V_vsplat_R(0x7EEEEBB3);

    g0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g0, min_exp), max_exp);
    g1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g1, min_exp), max_exp);
    g2 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g2, min_exp), max_exp);
    g3 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g3, min_exp), max_exp);

    g0 = Q6_Vqf32_vmpy_VsfVsf(g0, v_hl2);
    g1 = Q6_Vqf32_vmpy_VsfVsf(g1, v_hl2);
    g2 = Q6_Vqf32_vmpy_VsfVsf(g2, v_hl2);
    g3 = Q6_Vqf32_vmpy_VsfVsf(g3, v_hl2);

    HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g0));
    HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g1));
    HVX_Vector i2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g2));
    HVX_Vector i3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g3));

    HVX_Vector x0 = Q6_Vqf32_vsub_Vqf32Vsf(g0, Q6_Vsf_equals_Vw(i0));
    HVX_Vector x1 = Q6_Vqf32_vsub_Vqf32Vsf(g1, Q6_Vsf_equals_Vw(i1));
    HVX_Vector x2 = Q6_Vqf32_vsub_Vqf32Vsf(g2, Q6_Vsf_equals_Vw(i2));
    HVX_Vector x3 = Q6_Vqf32_vsub_Vqf32Vsf(g3, Q6_Vsf_equals_Vw(i3));

    HVX_Vector xx0 = Q6_Vqf32_vmpy_Vqf32Vqf32(x0, x0);
    HVX_Vector xx1 = Q6_Vqf32_vmpy_Vqf32Vqf32(x1, x1);
    HVX_Vector xx2 = Q6_Vqf32_vmpy_Vqf32Vqf32(x2, x2);
    HVX_Vector xx3 = Q6_Vqf32_vmpy_Vqf32Vqf32(x3, x3);

#if __HVX_ARCH__ >= 81
    // Pure-QF32 polynomial + Newton-Raphson eliminates ~32 Vsf_equals_Vqf32 round-trips per 4 vectors.
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_c2_qf  = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C2), v_zero);
    const HVX_Vector v_c1_qf  = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C1), v_zero);
    const HVX_Vector v_two_qf = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(2.0f), v_zero);

    HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(xx0, v_c2_qf), v_l2);
    HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(xx1, v_c2_qf), v_l2);
    HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(xx2, v_c2_qf), v_l2);
    HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(xx3, v_c2_qf), v_l2);

    HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x0, v_c1_qf), xx0), x0);
    HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x1, v_c1_qf), xx1), x1);
    HVX_Vector b2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x2, v_c1_qf), xx2), x2);
    HVX_Vector b3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x3, v_c1_qf), xx3), x3);

    HVX_Vector p0_sf = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, a0)), i0, 24);
    HVX_Vector p1_sf = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b1, a1)), i1, 24);
    HVX_Vector p2_sf = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b2, a2)), i2, 24);
    HVX_Vector p3_sf = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b3, a3)), i3, 24);

    HVX_Vector p0_qf = Q6_Vqf32_vadd_VsfVsf(p0_sf, v_zero);
    HVX_Vector p1_qf = Q6_Vqf32_vadd_VsfVsf(p1_sf, v_zero);
    HVX_Vector p2_qf = Q6_Vqf32_vadd_VsfVsf(p2_sf, v_zero);
    HVX_Vector p3_qf = Q6_Vqf32_vadd_VsfVsf(p3_sf, v_zero);

    HVX_Vector d0_qf = Q6_Vqf32_vsub_Vqf32Vqf32(p0_qf, Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0));
    HVX_Vector d1_qf = Q6_Vqf32_vsub_Vqf32Vqf32(p1_qf, Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1));
    HVX_Vector d2_qf = Q6_Vqf32_vsub_Vqf32Vqf32(p2_qf, Q6_Vqf32_vsub_Vqf32Vqf32(b2, a2));
    HVX_Vector d3_qf = Q6_Vqf32_vsub_Vqf32Vqf32(p3_qf, Q6_Vqf32_vsub_Vqf32Vqf32(b3, a3));

    HVX_Vector r0 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d0_qf)), v_zero);
    HVX_Vector r1 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d1_qf)), v_zero);
    HVX_Vector r2 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d2_qf)), v_zero);
    HVX_Vector r3 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d3_qf)), v_zero);

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(r0, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r0, d0_qf)));
        r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(r1, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r1, d1_qf)));
        r2 = Q6_Vqf32_vmpy_Vqf32Vqf32(r2, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r2, d2_qf)));
        r3 = Q6_Vqf32_vmpy_Vqf32Vqf32(r3, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r3, d3_qf)));
    }

    *s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(p0_qf, r0));
    *s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(p1_qf, r1));
    *s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(p2_qf, r2));
    *s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(p3_qf, r3));
#else
    const HVX_Vector v_c2 = Q6_V_vsplat_R(FAST_SIGMOID_C2);
    const HVX_Vector v_c1 = Q6_V_vsplat_R(FAST_SIGMOID_C1);

    HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx0), v_c2), v_l2);
    HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx1), v_c2), v_l2);
    HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx2), v_c2), v_l2);
    HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx3), v_c2), v_l2);

    HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x0), v_c1), xx0), x0);
    HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x1), v_c1), xx1), x1);
    HVX_Vector b2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x2), v_c1), xx2), x2);
    HVX_Vector b3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x3), v_c1), xx3), x3);

    HVX_Vector p0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, a0)), i0, 24);
    HVX_Vector p1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b1, a1)), i1, 24);
    HVX_Vector p2 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b2, a2)), i2, 24);
    HVX_Vector p3 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b3, a3)), i3, 24);

    HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0))));
    HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1))));
    HVX_Vector d2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b2, a2))));
    HVX_Vector d3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p3, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b3, a3))));

    HVX_Vector r0 = Q6_Vw_vsub_VwVw(v_magic, d0);
    HVX_Vector r1 = Q6_Vw_vsub_VwVw(v_magic, d1);
    HVX_Vector r2 = Q6_Vw_vsub_VwVw(v_magic, d2);
    HVX_Vector r3 = Q6_Vw_vsub_VwVw(v_magic, d3);

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        HVX_Vector rv0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, d0));
        HVX_Vector rv1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, d1));
        HVX_Vector rv2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2, d2));
        HVX_Vector rv3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3, d3));
        r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, r0), Q6_Vqf32_vmpy_VsfVsf(r0, rv0)));
        r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r1, r1), Q6_Vqf32_vmpy_VsfVsf(r1, rv1)));
        r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r2, r2), Q6_Vqf32_vmpy_VsfVsf(r2, rv2)));
        r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r3, r3), Q6_Vqf32_vmpy_VsfVsf(r3, rv3)));
    }

    *s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0, r0));
    *s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1, r1));
    *s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p2, r2));
    *s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p3, r3));
#endif
}

static __attribute__((noinline)) void hmx_hc_pre_epilogue_s0_pair(
        const HVX_Vector * restrict tile_ptr,
        const HVX_Vector * restrict vx0,
        const HVX_Vector * restrict vx1,
        HVX_Vector * restrict acc0,
        HVX_Vector * restrict acc1) {
    const size_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64u;
    const HVX_Vector one      = hvx_vec_splat_f16(1.0);
    for (uint32_t c0 = 0; c0 < 64u; c0 += 2u) {
        HVX_VectorPair vp_a = Q6_Wqf32_vmpy_VhfVhf(tile_ptr[0], one);
        HVX_VectorPair vp_b = Q6_Wqf32_vmpy_VhfVhf(tile_ptr[tile_vstride], one);
        tile_ptr += 2u * tile_vstride;
        HVX_Vector s0, s1, s2, s3;
        hmx_hc_pre_sigmoid_x4(
            Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_a)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_a)),
            Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_b)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_b)),
            &s0, &s1, &s2, &s3);
        acc0[c0 + 0u] = hvx_vec_mul_f32_f32(vx0[c0 + 0u], s0);
        acc1[c0 + 0u] = hvx_vec_mul_f32_f32(vx1[c0 + 0u], s1);
        acc0[c0 + 1u] = hvx_vec_mul_f32_f32(vx0[c0 + 1u], s2);
        acc1[c0 + 1u] = hvx_vec_mul_f32_f32(vx1[c0 + 1u], s3);
    }
}

static __attribute__((noinline)) void hmx_hc_pre_epilogue_s0_odd(
        const HVX_Vector * restrict tile_ptr,
        const HVX_Vector * restrict vx0,
        HVX_Vector * restrict acc0) {
    const size_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64u;
    const HVX_Vector one      = hvx_vec_splat_f16(1.0);
    for (uint32_t c0 = 0; c0 < 64u; c0 += 4u) {
        HVX_Vector g0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(tile_ptr[0u * tile_vstride], one)));
        HVX_Vector g1 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(tile_ptr[1u * tile_vstride], one)));
        HVX_Vector g2 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(tile_ptr[2u * tile_vstride], one)));
        HVX_Vector g3 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(tile_ptr[3u * tile_vstride], one)));
        tile_ptr += 4u * tile_vstride;
        HVX_Vector s0, s1, s2, s3;
        hmx_hc_pre_sigmoid_x4(g0, g1, g2, g3, &s0, &s1, &s2, &s3);
        acc0[c0 + 0u] = hvx_vec_mul_f32_f32(vx0[c0 + 0u], s0);
        acc0[c0 + 1u] = hvx_vec_mul_f32_f32(vx0[c0 + 1u], s1);
        acc0[c0 + 2u] = hvx_vec_mul_f32_f32(vx0[c0 + 2u], s2);
        acc0[c0 + 3u] = hvx_vec_mul_f32_f32(vx0[c0 + 3u], s3);
    }
}

static __attribute__((noinline)) void hmx_hc_pre_epilogue_smid_pair(
        const HVX_Vector * restrict tile_ptr,
        const HVX_Vector * restrict vx0,
        const HVX_Vector * restrict vx1,
        HVX_Vector * restrict acc0,
        HVX_Vector * restrict acc1) {
    const size_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64u;
    const HVX_Vector one      = hvx_vec_splat_f16(1.0);
    for (uint32_t c0 = 0; c0 < 64u; c0 += 2u) {
        HVX_VectorPair vp_a = Q6_Wqf32_vmpy_VhfVhf(tile_ptr[0], one);
        HVX_VectorPair vp_b = Q6_Wqf32_vmpy_VhfVhf(tile_ptr[tile_vstride], one);
        tile_ptr += 2u * tile_vstride;
        HVX_Vector s0, s1, s2, s3;
        hmx_hc_pre_sigmoid_x4(
            Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_a)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_a)),
            Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_b)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_b)),
            &s0, &s1, &s2, &s3);
        acc0[c0 + 0u] = hvx_vec_add_f32_f32(acc0[c0 + 0u], hvx_vec_mul_f32_f32(vx0[c0 + 0u], s0));
        acc1[c0 + 0u] = hvx_vec_add_f32_f32(acc1[c0 + 0u], hvx_vec_mul_f32_f32(vx1[c0 + 0u], s1));
        acc0[c0 + 1u] = hvx_vec_add_f32_f32(acc0[c0 + 1u], hvx_vec_mul_f32_f32(vx0[c0 + 1u], s2));
        acc1[c0 + 1u] = hvx_vec_add_f32_f32(acc1[c0 + 1u], hvx_vec_mul_f32_f32(vx1[c0 + 1u], s3));
    }
}

static __attribute__((noinline)) void hmx_hc_pre_epilogue_smid_odd(
        const HVX_Vector * restrict tile_ptr,
        const HVX_Vector * restrict vx0,
        HVX_Vector * restrict acc0) {
    const size_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64u;
    const HVX_Vector one      = hvx_vec_splat_f16(1.0);
    for (uint32_t c0 = 0; c0 < 64u; c0 += 4u) {
        HVX_Vector g0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(tile_ptr[0u * tile_vstride], one)));
        HVX_Vector g1 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(tile_ptr[1u * tile_vstride], one)));
        HVX_Vector g2 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(tile_ptr[2u * tile_vstride], one)));
        HVX_Vector g3 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(tile_ptr[3u * tile_vstride], one)));
        tile_ptr += 4u * tile_vstride;
        HVX_Vector s0, s1, s2, s3;
        hmx_hc_pre_sigmoid_x4(g0, g1, g2, g3, &s0, &s1, &s2, &s3);
        acc0[c0 + 0u] = hvx_vec_add_f32_f32(acc0[c0 + 0u], hvx_vec_mul_f32_f32(vx0[c0 + 0u], s0));
        acc0[c0 + 1u] = hvx_vec_add_f32_f32(acc0[c0 + 1u], hvx_vec_mul_f32_f32(vx0[c0 + 1u], s1));
        acc0[c0 + 2u] = hvx_vec_add_f32_f32(acc0[c0 + 2u], hvx_vec_mul_f32_f32(vx0[c0 + 2u], s2));
        acc0[c0 + 3u] = hvx_vec_add_f32_f32(acc0[c0 + 3u], hvx_vec_mul_f32_f32(vx0[c0 + 3u], s3));
    }
}

static __attribute__((noinline)) void hmx_hc_pre_epilogue_s3_pair(
        const HVX_Vector * restrict tile_ptr,
        const HVX_Vector * restrict vx0,
        const HVX_Vector * restrict vx1,
        const HVX_Vector * restrict acc0,
        const HVX_Vector * restrict acc1,
        HVX_Vector * restrict vd0,
        HVX_Vector * restrict vd1,
        float scale) {
    const size_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64u;
    const HVX_Vector one      = hvx_vec_splat_f16(1.0);
    const HVX_Vector scale_v  = hvx_vec_splat_f32(scale);
    for (uint32_t c0 = 0; c0 < 64u; c0 += 2u) {
        HVX_VectorPair vp_a = Q6_Wqf32_vmpy_VhfVhf(tile_ptr[0], one);
        HVX_VectorPair vp_b = Q6_Wqf32_vmpy_VhfVhf(tile_ptr[tile_vstride], one);
        tile_ptr += 2u * tile_vstride;
        HVX_Vector s0, s1, s2, s3;
        hmx_hc_pre_sigmoid_x4(
            Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_a)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_a)),
            Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_b)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_b)),
            &s0, &s1, &s2, &s3);
        vd0[c0 + 0u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc0[c0 + 0u], hvx_vec_mul_f32_f32(vx0[c0 + 0u], s0)), scale_v);
        vd1[c0 + 0u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc1[c0 + 0u], hvx_vec_mul_f32_f32(vx1[c0 + 0u], s1)), scale_v);
        vd0[c0 + 1u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc0[c0 + 1u], hvx_vec_mul_f32_f32(vx0[c0 + 1u], s2)), scale_v);
        vd1[c0 + 1u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc1[c0 + 1u], hvx_vec_mul_f32_f32(vx1[c0 + 1u], s3)), scale_v);
    }
}

static __attribute__((noinline)) void hmx_hc_pre_epilogue_s3_odd(
        const HVX_Vector * restrict tile_ptr,
        const HVX_Vector * restrict vx0,
        const HVX_Vector * restrict acc0,
        HVX_Vector * restrict vd0,
        float scale) {
    const size_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64u;
    const HVX_Vector one      = hvx_vec_splat_f16(1.0);
    const HVX_Vector scale_v  = hvx_vec_splat_f32(scale);
    for (uint32_t c0 = 0; c0 < 64u; c0 += 4u) {
        HVX_Vector g0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(tile_ptr[0u * tile_vstride], one)));
        HVX_Vector g1 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(tile_ptr[1u * tile_vstride], one)));
        HVX_Vector g2 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(tile_ptr[2u * tile_vstride], one)));
        HVX_Vector g3 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(tile_ptr[3u * tile_vstride], one)));
        tile_ptr += 4u * tile_vstride;
        HVX_Vector s0, s1, s2, s3;
        hmx_hc_pre_sigmoid_x4(g0, g1, g2, g3, &s0, &s1, &s2, &s3);
        vd0[c0 + 0u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc0[c0 + 0u], hvx_vec_mul_f32_f32(vx0[c0 + 0u], s0)), scale_v);
        vd0[c0 + 1u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc0[c0 + 1u], hvx_vec_mul_f32_f32(vx0[c0 + 1u], s1)), scale_v);
        vd0[c0 + 2u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc0[c0 + 2u], hvx_vec_mul_f32_f32(vx0[c0 + 2u], s2)), scale_v);
        vd0[c0 + 3u] = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(acc0[c0 + 3u], hvx_vec_mul_f32_f32(vx0[c0 + 3u], s3)), scale_v);
    }
}

static void hmx_hc_pre_epilogue_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int ith, void * data) {
    const hmx_hc_pre_epilogue_state_t * st = (const hmx_hc_pre_epilogue_state_t *) data;
    if (n == 0u || st->n_pairs_total == 0u) {
        return;
    }
    const uint32_t p_base  = st->n_pairs_total / (uint32_t) n;
    const uint32_t p_rem   = st->n_pairs_total % (uint32_t) n;
    const uint32_t p_start = (ith < p_rem)
        ? (ith * (p_base + 1u))
        : (p_rem * (p_base + 1u) + (ith - p_rem) * p_base);
    const uint32_t p_end   = p_start + p_base + (ith < p_rem ? 1u : 0u);
    if (p_start >= p_end) {
        return;
    }

    const uint32_t row_bytes     = 2048u * sizeof(float); // 8192
    const uint32_t pair_bytes    = 2u * row_bytes;        // 16384
    const uint32_t hc_tok_stride = 4u * row_bytes;        // 32768
    const uint32_t s             = st->stream;
    const size_t   tile_row_elms = 64u * HTP_MM_HMX_TILE_N_ELMS;

    uint8_t * x_spad[2] = {
        st->vtcm_x_dma + (size_t) ith * (2u * pair_bytes),
        st->vtcm_x_dma + (size_t) ith * (2u * pair_bytes) + pair_bytes,
    };
    uint8_t * d_spad[2] = {
        st->vtcm_d_dma + (size_t) ith * (2u * pair_bytes),
        st->vtcm_d_dma + (size_t) ith * (2u * pair_bytes) + pair_bytes,
    };

    dma_queue * dma_q = th->dma_q;

    // Prime 2 DMA slots
    for (uint32_t j = 0; j < 2 && p_start + j < p_end; ++j) {
        const uint32_t p = p_start + j;
        const uint32_t r = p * 2u;
        const uint32_t h = (r + 1u < st->n_rows) ? 2u : 1u;
        if (s == 3u) {
            dma_queue_push(dma_q, dma_make_data(st->dst_addr, d_spad[j]), row_bytes, row_bytes, 0, 0);
        }
        const dma_addr_t x_addr = st->hc_x_addr + (uint64_t) (st->mr + r) * hc_tok_stride + (uint64_t) s * row_bytes;
        dma_queue_push(dma_q, dma_make_data(x_spad[j], x_addr), row_bytes, hc_tok_stride, row_bytes, h);
    }

    uint32_t curr = 0;
    for (uint32_t p = p_start; p < p_end; ++p) {
        if (s == 3u) {
            dma_queue_pop(dma_q); // previous dst writeback
        }
        dma_queue_pop(dma_q); // x_spad[curr] ready

        const uint32_t r      = p * 2u;
        const bool     has_r1 = (r + 1u < st->n_rows);
        const size_t   r0     = r / HTP_MM_HMX_TILE_N_ROWS;
        const size_t   r1     = (r % HTP_MM_HMX_TILE_N_ROWS) / 2u;

        const HVX_Vector * restrict tile_ptr = (const HVX_Vector *) (st->vtcm_out + r0 * tile_row_elms) + r1;
        const HVX_Vector * restrict vx0      = (const HVX_Vector *) x_spad[curr];
        const HVX_Vector * restrict vx1      = (const HVX_Vector *) (x_spad[curr] + row_bytes);
        HVX_Vector * restrict acc0           = (HVX_Vector *) (st->vtcm_acc + (size_t) r * 2048u);
        HVX_Vector * restrict acc1           = (HVX_Vector *) (st->vtcm_acc + (size_t) (r + 1u) * 2048u);

        if (s == 0u) {
            if (has_r1) {
                hmx_hc_pre_epilogue_s0_pair(tile_ptr, vx0, vx1, acc0, acc1);
            } else {
                hmx_hc_pre_epilogue_s0_odd(tile_ptr, vx0, acc0);
            }
        } else if (s < 3u) {
            if (has_r1) {
                hmx_hc_pre_epilogue_smid_pair(tile_ptr, vx0, vx1, acc0, acc1);
            } else {
                hmx_hc_pre_epilogue_smid_odd(tile_ptr, vx0, acc0);
            }
        } else {
            HVX_Vector * restrict vd0 = (HVX_Vector *) d_spad[curr];
            HVX_Vector * restrict vd1 = (HVX_Vector *) (d_spad[curr] + row_bytes);
            if (has_r1) {
                hmx_hc_pre_epilogue_s3_pair(tile_ptr, vx0, vx1, acc0, acc1, vd0, vd1, st->scale);
            } else {
                hmx_hc_pre_epilogue_s3_odd(tile_ptr, vx0, acc0, vd0, st->scale);
            }
            const dma_addr_t d_addr = st->dst_addr + (uint64_t) (st->mr + r) * row_bytes;
            dma_queue_push(dma_q, dma_make_data(d_addr, d_spad[curr]), row_bytes, row_bytes, row_bytes, has_r1 ? 2u : 1u);
        }

        if (p + 2u < p_end) {
            const uint32_t pn = p + 2u;
            const uint32_t rn = pn * 2u;
            const uint32_t hn = (rn + 1u < st->n_rows) ? 2u : 1u;
            const dma_addr_t x_addr = st->hc_x_addr + (uint64_t) (st->mr + rn) * hc_tok_stride + (uint64_t) s * row_bytes;
            dma_queue_push(dma_q, dma_make_data(x_spad[curr], x_addr), row_bytes, hc_tok_stride, row_bytes, hn);
        }

        curr ^= 1u;
    }

    dma_queue_flush(dma_q);
}

typedef struct {
    const __fp16 * vtcm_out;
    const float  * vtcm_hc_x;
    float        * vtcm_dst;
    uint32_t       n_rows;
    float          scale;
} hmx_hc_pre_sp_epilogue_state_t;

static __attribute__((noinline, aligned(64))) void hmx_hc_pre_sp_epilogue_odd_row(
        const HVX_Vector * restrict base_out,
        const HVX_Vector * restrict vx0_s0,
        HVX_Vector * restrict vd0,
        uint32_t tp_start,
        uint32_t tp_end,
        float scale) {
    const size_t     tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64u;
    const HVX_Vector one          = hvx_vec_splat_f16(1.0);
    const HVX_Vector scale_v      = hvx_vec_splat_f32(scale);
#if __HVX_ARCH__ >= 81
    const HVX_Vector scale_qf     = Q6_Vqf32_vadd_VsfVsf(scale_v, Q6_V_vzero());
#endif

    // Pack 4 column tiles into hmx_hc_pre_sigmoid_x4 (2x faster vs 2+2 zeros).
    uint32_t tp = tp_start;
    for (; tp + 2u <= tp_end; tp += 2u) {
        const uint32_t c0 = tp * 2u;

        const HVX_Vector * t0 = base_out + c0 * tile_vstride;
        HVX_Vector g0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(t0[0u * tile_vstride], one)));
        HVX_Vector g1 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(t0[1u * tile_vstride], one)));
        HVX_Vector g2 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(t0[2u * tile_vstride], one)));
        HVX_Vector g3 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(t0[3u * tile_vstride], one)));
        HVX_Vector s0, s1, s2, s3;
        hmx_hc_pre_sigmoid_x4(g0, g1, g2, g3, &s0, &s1, &s2, &s3);
#if __HVX_ARCH__ >= 81
        HVX_Vector acc0 = Q6_Vqf32_vmpy_VsfVsf(vx0_s0[c0 + 0u], s0);
        HVX_Vector acc1 = Q6_Vqf32_vmpy_VsfVsf(vx0_s0[c0 + 1u], s1);
        HVX_Vector acc2 = Q6_Vqf32_vmpy_VsfVsf(vx0_s0[c0 + 2u], s2);
        HVX_Vector acc3 = Q6_Vqf32_vmpy_VsfVsf(vx0_s0[c0 + 3u], s3);

        #pragma clang loop unroll(disable)
        for (uint32_t s = 1u; s < 4u; ++s) {
            const HVX_Vector * ts = base_out + (s * 64u + c0) * tile_vstride;
            g0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(ts[0u * tile_vstride], one)));
            g1 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(ts[1u * tile_vstride], one)));
            g2 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(ts[2u * tile_vstride], one)));
            g3 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(ts[3u * tile_vstride], one)));
            hmx_hc_pre_sigmoid_x4(g0, g1, g2, g3, &s0, &s1, &s2, &s3);
            const HVX_Vector * vx0_s = vx0_s0 + s * 64u;
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(vx0_s[c0 + 0u], s0));
            acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(vx0_s[c0 + 1u], s1));
            acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(vx0_s[c0 + 2u], s2));
            acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(vx0_s[c0 + 3u], s3));
        }

        vd0[c0 + 0u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(acc0, scale_qf));
        vd0[c0 + 1u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(acc1, scale_qf));
        vd0[c0 + 2u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(acc2, scale_qf));
        vd0[c0 + 3u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(acc3, scale_qf));
#else
        HVX_Vector acc0 = hvx_vec_mul_f32_f32(vx0_s0[c0 + 0u], s0);
        HVX_Vector acc1 = hvx_vec_mul_f32_f32(vx0_s0[c0 + 1u], s1);
        HVX_Vector acc2 = hvx_vec_mul_f32_f32(vx0_s0[c0 + 2u], s2);
        HVX_Vector acc3 = hvx_vec_mul_f32_f32(vx0_s0[c0 + 3u], s3);

        #pragma clang loop unroll(disable)
        for (uint32_t s = 1u; s < 4u; ++s) {
            const HVX_Vector * ts = base_out + (s * 64u + c0) * tile_vstride;
            g0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(ts[0u * tile_vstride], one)));
            g1 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(ts[1u * tile_vstride], one)));
            g2 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(ts[2u * tile_vstride], one)));
            g3 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(ts[3u * tile_vstride], one)));
            hmx_hc_pre_sigmoid_x4(g0, g1, g2, g3, &s0, &s1, &s2, &s3);
            const HVX_Vector * vx0_s = vx0_s0 + s * 64u;
            acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(vx0_s[c0 + 0u], s0));
            acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(vx0_s[c0 + 1u], s1));
            acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(vx0_s[c0 + 2u], s2));
            acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(vx0_s[c0 + 3u], s3));
        }

        vd0[c0 + 0u] = hvx_vec_mul_f32_f32(acc0, scale_v);
        vd0[c0 + 1u] = hvx_vec_mul_f32_f32(acc1, scale_v);
        vd0[c0 + 2u] = hvx_vec_mul_f32_f32(acc2, scale_v);
        vd0[c0 + 3u] = hvx_vec_mul_f32_f32(acc3, scale_v);
#endif
    }
    for (; tp < tp_end; ++tp) {
        const uint32_t c0 = tp * 2u;

        const HVX_Vector * t0 = base_out + c0 * tile_vstride;
        HVX_VectorPair vp_a = Q6_Wqf32_vmpy_VhfVhf(t0[0], one);
        HVX_VectorPair vp_b = Q6_Wqf32_vmpy_VhfVhf(t0[tile_vstride], one);
        HVX_Vector s0, s1, s2, s3;
        hmx_hc_pre_sigmoid_x4(
            Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_a)), Q6_V_vzero(),
            Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_b)), Q6_V_vzero(),
            &s0, &s1, &s2, &s3);
        HVX_Vector acc0_a = hvx_vec_mul_f32_f32(vx0_s0[c0 + 0u], s0);
        HVX_Vector acc0_b = hvx_vec_mul_f32_f32(vx0_s0[c0 + 1u], s2);

        for (uint32_t s = 1u; s < 4u; ++s) {
            const HVX_Vector * ts = base_out + (s * 64u + c0) * tile_vstride;
            vp_a = Q6_Wqf32_vmpy_VhfVhf(ts[0], one);
            vp_b = Q6_Wqf32_vmpy_VhfVhf(ts[tile_vstride], one);
            hmx_hc_pre_sigmoid_x4(
                Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_a)), Q6_V_vzero(),
                Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_b)), Q6_V_vzero(),
                &s0, &s1, &s2, &s3);
            const HVX_Vector * vx0_s = vx0_s0 + s * 64u;
            acc0_a = hvx_vec_add_f32_f32(acc0_a, hvx_vec_mul_f32_f32(vx0_s[c0 + 0u], s0));
            acc0_b = hvx_vec_add_f32_f32(acc0_b, hvx_vec_mul_f32_f32(vx0_s[c0 + 1u], s2));
        }

        vd0[c0 + 0u] = hvx_vec_mul_f32_f32(acc0_a, scale_v);
        vd0[c0 + 1u] = hvx_vec_mul_f32_f32(acc0_b, scale_v);
    }
}

static void hmx_hc_pre_sp_epilogue_worker_fn(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const hmx_hc_pre_sp_epilogue_state_t * st = (const hmx_hc_pre_sp_epilogue_state_t *) data;
    const uint32_t total_pairs = 32u; // 64 column tiles (2048 floats) processed in pairs
    const uint32_t tp_start    = (ith * total_pairs) / nth;
    const uint32_t tp_end      = ((ith + 1u) * total_pairs) / nth;
    if (tp_start >= tp_end) {
        return;
    }

    const size_t     tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64u; // 16 HVX vectors per 32x32 fp16 tile
    const HVX_Vector one          = hvx_vec_splat_f16(1.0);
    const HVX_Vector scale_v      = hvx_vec_splat_f32(st->scale);
#if __HVX_ARCH__ >= 81
    const HVX_Vector scale_qf     = Q6_Vqf32_vadd_VsfVsf(scale_v, Q6_V_vzero());
#endif

    // Hot even-pair loop: zero calls or branches inside so HVX constants stay live in registers across rows.
    for (uint32_t r = 0u; r + 1u < st->n_rows; r += 2u) {
        const size_t r1 = r >> 1; // n_rows <= 32, so tile row r0 is always 0
        const HVX_Vector * restrict base_out = (const HVX_Vector *) st->vtcm_out + r1;
        const HVX_Vector * restrict vx0_s0   = (const HVX_Vector *) (st->vtcm_hc_x + (size_t) (r + 0u) * 8192u);
        const HVX_Vector * restrict vx1_s0   = (const HVX_Vector *) (st->vtcm_hc_x + (size_t) (r + 1u) * 8192u);
        HVX_Vector       * restrict vd0      = (HVX_Vector *) (st->vtcm_dst + (size_t) (r + 0u) * 2048u);
        HVX_Vector       * restrict vd1      = (HVX_Vector *) (st->vtcm_dst + (size_t) (r + 1u) * 2048u);

        for (uint32_t tp = tp_start; tp < tp_end; ++tp) {
            const uint32_t c0 = tp * 2u;

            const HVX_Vector * t0 = base_out + c0 * tile_vstride;
            HVX_VectorPair vp_a = Q6_Wqf32_vmpy_VhfVhf(t0[0], one);
            HVX_VectorPair vp_b = Q6_Wqf32_vmpy_VhfVhf(t0[tile_vstride], one);
            HVX_Vector s0, s1, s2, s3;
            hmx_hc_pre_sigmoid_x4(
                Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_a)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_a)),
                Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_b)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_b)),
                &s0, &s1, &s2, &s3);
#if __HVX_ARCH__ >= 81
            HVX_Vector acc0_a = Q6_Vqf32_vmpy_VsfVsf(vx0_s0[c0 + 0u], s0);
            HVX_Vector acc1_a = Q6_Vqf32_vmpy_VsfVsf(vx1_s0[c0 + 0u], s1);
            HVX_Vector acc0_b = Q6_Vqf32_vmpy_VsfVsf(vx0_s0[c0 + 1u], s2);
            HVX_Vector acc1_b = Q6_Vqf32_vmpy_VsfVsf(vx1_s0[c0 + 1u], s3);

            for (uint32_t s = 1u; s < 4u; ++s) {
                const HVX_Vector * ts = base_out + (s * 64u + c0) * tile_vstride;
                vp_a = Q6_Wqf32_vmpy_VhfVhf(ts[0], one);
                vp_b = Q6_Wqf32_vmpy_VhfVhf(ts[tile_vstride], one);
                hmx_hc_pre_sigmoid_x4(
                    Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_a)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_a)),
                    Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_b)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_b)),
                    &s0, &s1, &s2, &s3);
                const HVX_Vector * vx0_s = vx0_s0 + s * 64u;
                const HVX_Vector * vx1_s = vx1_s0 + s * 64u;
                acc0_a = Q6_Vqf32_vadd_Vqf32Vqf32(acc0_a, Q6_Vqf32_vmpy_VsfVsf(vx0_s[c0 + 0u], s0));
                acc1_a = Q6_Vqf32_vadd_Vqf32Vqf32(acc1_a, Q6_Vqf32_vmpy_VsfVsf(vx1_s[c0 + 0u], s1));
                acc0_b = Q6_Vqf32_vadd_Vqf32Vqf32(acc0_b, Q6_Vqf32_vmpy_VsfVsf(vx0_s[c0 + 1u], s2));
                acc1_b = Q6_Vqf32_vadd_Vqf32Vqf32(acc1_b, Q6_Vqf32_vmpy_VsfVsf(vx1_s[c0 + 1u], s3));
            }

            vd0[c0 + 0u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(acc0_a, scale_qf));
            vd1[c0 + 0u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(acc1_a, scale_qf));
            vd0[c0 + 1u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(acc0_b, scale_qf));
            vd1[c0 + 1u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(acc1_b, scale_qf));
#else
            HVX_Vector acc0_a = hvx_vec_mul_f32_f32(vx0_s0[c0 + 0u], s0);
            HVX_Vector acc1_a = hvx_vec_mul_f32_f32(vx1_s0[c0 + 0u], s1);
            HVX_Vector acc0_b = hvx_vec_mul_f32_f32(vx0_s0[c0 + 1u], s2);
            HVX_Vector acc1_b = hvx_vec_mul_f32_f32(vx1_s0[c0 + 1u], s3);

            for (uint32_t s = 1u; s < 4u; ++s) {
                const HVX_Vector * ts = base_out + (s * 64u + c0) * tile_vstride;
                vp_a = Q6_Wqf32_vmpy_VhfVhf(ts[0], one);
                vp_b = Q6_Wqf32_vmpy_VhfVhf(ts[tile_vstride], one);
                hmx_hc_pre_sigmoid_x4(
                    Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_a)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_a)),
                    Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp_b)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp_b)),
                    &s0, &s1, &s2, &s3);
                const HVX_Vector * vx0_s = vx0_s0 + s * 64u;
                const HVX_Vector * vx1_s = vx1_s0 + s * 64u;
                acc0_a = hvx_vec_add_f32_f32(acc0_a, hvx_vec_mul_f32_f32(vx0_s[c0 + 0u], s0));
                acc1_a = hvx_vec_add_f32_f32(acc1_a, hvx_vec_mul_f32_f32(vx1_s[c0 + 0u], s1));
                acc0_b = hvx_vec_add_f32_f32(acc0_b, hvx_vec_mul_f32_f32(vx0_s[c0 + 1u], s2));
                acc1_b = hvx_vec_add_f32_f32(acc1_b, hvx_vec_mul_f32_f32(vx1_s[c0 + 1u], s3));
            }

            vd0[c0 + 0u] = hvx_vec_mul_f32_f32(acc0_a, scale_v);
            vd1[c0 + 0u] = hvx_vec_mul_f32_f32(acc1_a, scale_v);
            vd0[c0 + 1u] = hvx_vec_mul_f32_f32(acc0_b, scale_v);
            vd1[c0 + 1u] = hvx_vec_mul_f32_f32(acc1_b, scale_v);
#endif
        }
    }
    if ((st->n_rows & 1u) != 0u) {
        const uint32_t r  = st->n_rows - 1u;
        const size_t   r1 = r >> 1;
        hmx_hc_pre_sp_epilogue_odd_row(
            (const HVX_Vector *) st->vtcm_out + r1,
            (const HVX_Vector *) (st->vtcm_hc_x + (size_t) r * 8192u),
            (HVX_Vector *) (st->vtcm_dst + (size_t) r * 2048u),
            tp_start, tp_end, st->scale);
    }
}

static int hmx_mm_2d_hc_pre_f32(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
    struct htp_context * ctx = octx->ctx;
    const struct htp_tensor * src0 = octx->src[0]; // weight [256, 8192] tiled
    const struct htp_tensor * src1 = octx->src[1]; // act    [256, M] f32
    const struct htp_tensor * src2 = octx->src[2]; // hc_x   [2048, 4, M] f32
    const struct htp_tensor * dst  = octx->dst;    // dst    [2048, M] f32

    const int k = (int) src0->ne[0]; // 256
    const int n = (int) src0->ne[1]; // 8192
    const int m = (int) src1->ne[1];
    const int d_model = 2048;
    const int n_hvx   = kparams->n_hvx;
    const int m_chunk = kparams->m_chunk;
    const int weight_type       = (int) src0->type;
    const int tile_size         = kparams->tile_size;
    const int aligned_tile_size = kparams->aligned_tile_size;
    const size_t weight_stride  = src0->nb[1];

    if (k != 256 || n != 8192 || tile_size <= 0 || aligned_tile_size <= 0 ||
        m <= 0 || m_chunk <= 0 || (m_chunk % HTP_MM_HMX_TILE_N_ROWS) != 0) {
        return -1;
    }

    tiled_dequant_task_fn_t dequant_worker_fn = hmx_get_dequant_worker_fn(weight_type, true);
    if (!dequant_worker_fn) {
        return -1;
    }
    const size_t row_stride = htp_tensor_get_row_size(weight_type, k);
    const int n_k_tiles     = k / HTP_MM_HMX_TILE_N_COLS; // 8
    const int n_weight_tiles = k / htp_tensor_get_tile_k(weight_type);
    const struct fastdiv_values n_k_tiles_div = init_fastdiv_values(n_k_tiles);

    float scale = 0.25f;
    memcpy(&scale, octx->op_params, sizeof(scale));

    // Pipelined single-pass VTCM streaming path (m <= 32):
    // Double-buffers 1-stream (2048 cols = 2 MiB) or half-stream (1024 cols = 1 MiB) FP16 weights,
    // launching HMX immediately after chunk 0 (25%/12.5% of weights instead of 50%), overlapping
    // hc_x DMA with the final chunks, then running 1 all-HVX fused epilogue (0 vtcm_acc) +
    // zero-copy VTCM-pinned act/hc_x/dst support. Fits 4 MiB v73/v75/v79 VTCM across M=1..32.
    if (m <= 32 &&
        src2->nb[1] == (size_t) d_model * sizeof(float) &&
        (m == 1 || src2->nb[2] == 4u * (size_t) d_model * sizeof(float))) {
        const uint32_t cc_order[2] = { 2048u, 1024u };
        uint32_t sp_chunk_cols = 0;
        struct htp_mm_hc_pre_hmx_sp_layout spL;
        for (int ci = 0; ci < 2; ++ci) {
            struct htp_mm_hc_pre_hmx_sp_layout cand;
            htp_mm_hc_pre_hmx_sp_layout_build(&cand, (uint32_t) m, cc_order[ci],
                                              (uint32_t) n_weight_tiles, (uint32_t) aligned_tile_size);
            if (cand.total_bytes <= ctx->vtcm_size) {
                sp_chunk_cols = cc_order[ci];
                spL           = cand;
                break;
            }
        }

        if (sp_chunk_cols > 0u) {
            uint8_t * const sp_base        = (uint8_t *) ctx->vtcm_base;
            __fp16  * const sp_scales      = (__fp16 *) (sp_base + spL.off_scales);
            __fp16  * const sp_weights[2]  = {
                (__fp16 *) (sp_base + spL.off_weights),
                (__fp16 *) (sp_base + spL.off_weights) + spL.chunk_w_elms,
            };
            __fp16  * const sp_act_f16     = (__fp16 *) (sp_base + spL.off_act_f16);
            __fp16  * const sp_out         = (__fp16 *) (sp_base + spL.off_out);
            void    * const sp_raw[2]      = { sp_base + spL.off_raw[0], sp_base + spL.off_raw[1] };

            const bool act_pinned  = ((src1->flags & HTP_TENSOR_VTCM_PINNED) != 0) &&
                                     (src1->nb[1] == (size_t) k * sizeof(float)) &&
                                     hex_is_aligned((const void *) (uintptr_t) src1->data, 128);
            const bool hc_x_pinned = ((src2->flags & HTP_TENSOR_VTCM_PINNED) != 0) &&
                                     hex_is_aligned((const void *) (uintptr_t) src2->data, 128);
            const bool dst_pinned  = ((dst->flags & HTP_TENSOR_VTCM_PINNED) != 0) &&
                                     (dst->nb[1] == (size_t) d_model * sizeof(float)) &&
                                     hex_is_aligned((const void *) (uintptr_t) dst->data, 128);

            // act_f32 (<= 32 KiB) and sp_dst (<= 256 KiB) safely alias sp_weights[0] (>= 512 KiB)
            // in strictly disjoint phases (before chunk 0 dequant / after all HMX jobs complete).
            float * const sp_act_f32 = act_pinned  ? (float *) (uintptr_t) src1->data : (float *) sp_weights[0];
            float * const sp_hc_x    = hc_x_pinned ? (float *) (uintptr_t) src2->data : (float *) (sp_base + spL.off_hc_x);
            float * const sp_dst     = dst_pinned  ? (float *) (uintptr_t) dst->data  : (float *) sp_weights[0];

            hmx_init_column_scales(sp_scales, Q6_V_vsplat_R(0x3c00));

            const uint32_t n_chunks        = (uint32_t) n / sp_chunk_cols; // 4 or 8
            const uint32_t chunk_col_tiles = sp_chunk_cols / HTP_MM_HMX_TILE_N_COLS; // 64 or 32
            const uint32_t chunk_height    = chunk_col_tiles * (uint32_t) n_weight_tiles;

            dma_queue * sp_dma = ctx->dma[0];
            if (!act_pinned) {
                dma_queue_push(sp_dma, dma_make_data(sp_act_f32, src1->data),
                               (uint32_t) ((size_t) k * sizeof(float)), (uint32_t) src1->nb[1],
                               (uint32_t) ((size_t) k * sizeof(float)), (uint32_t) m);
            }
            dma_queue_push(sp_dma, dma_make_data(sp_raw[0], src0->data + (uint64_t) (0u * sp_chunk_cols) * weight_stride),
                           aligned_tile_size, tile_size, tile_size, chunk_height);
            dma_queue_push(sp_dma, dma_make_data(sp_raw[1], src0->data + (uint64_t) (1u * sp_chunk_cols) * weight_stride),
                           aligned_tile_size, tile_size, tile_size, chunk_height);

            if (!act_pinned) {
                dma_queue_pop(sp_dma);
            }
            int r = 0;
            for (; r < m; r += 2) {
                const bool r1_valid = (r + 1 < m);
                const float * row0  = sp_act_f32 + (size_t) r * (size_t) k;
                const float * row1  = r1_valid ? (sp_act_f32 + (size_t) (r + 1) * (size_t) k) : NULL;
                transfer_activation_row_pair_fp32_to_fp16_col_chunk(
                    sp_act_f16, row0, row1, (uint32_t) r, (uint32_t) k, 0u, (uint32_t) k, (uint32_t) k, true, r1_valid);
            }
            for (; r < HTP_MM_HMX_TILE_N_ROWS; r += 2) {
                transfer_activation_row_pair_fp32_to_fp16_col_chunk(
                    sp_act_f16, NULL, NULL, (uint32_t) r, (uint32_t) k, 0u, (uint32_t) k, (uint32_t) k, false, false);
            }

            hmx_matmul_job_t sp_jobs[2];
            for (uint32_t ci = 0; ci < n_chunks; ++ci) {
                void * raw_ci = (void *) dma_queue_pop(sp_dma).dst;
                if (ci >= 2u) {
                    // Wait for HMX job (ci - 2) to finish reading sp_weights[ci & 1].
                    hmx_queue_pop(ctx->hmx_queue);
                }
                dequantize_tiled_weight_chunk_to_fp16_tiles(
                    ctx, sp_weights[ci & 1u], raw_ci,
                    (int) sp_chunk_cols, k, row_stride, weight_type, n_k_tiles, n_k_tiles_div, dequant_worker_fn, n_hvx);

                if (ci + 2u < n_chunks) {
                    dma_queue_push(sp_dma,
                                   dma_make_data(sp_raw[ci & 1u], src0->data + (uint64_t) ((ci + 2u) * sp_chunk_cols) * weight_stride),
                                   aligned_tile_size, tile_size, tile_size, chunk_height);
                    // Chain hc_x immediately behind the final weight chunk for a zero-bubble HW DMA chain.
                    if (ci + 2u == n_chunks - 1u && !hc_x_pinned) {
                        dma_queue_push(sp_dma, dma_make_data(sp_hc_x, src2->data),
                                       (uint32_t) ((size_t) d_model * sizeof(float)),
                                       (uint32_t) ((size_t) d_model * sizeof(float)),
                                       (uint32_t) ((size_t) d_model * sizeof(float)),
                                       (uint32_t) (m * 4));
                    }
                }

                hmx_matmul_job_init(&sp_jobs[ci & 1u],
                                    sp_out + (size_t) ci * (size_t) chunk_col_tiles * HTP_MM_HMX_TILE_N_ELMS,
                                    sp_act_f16, sp_weights[ci & 1u],
                                    sp_scales, 1u, chunk_col_tiles, (uint32_t) n_k_tiles);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &sp_jobs[ci & 1u]));
            }

            // Wait final 2 HMX jobs (n_chunks >= 4) and hc_x DMA.
            hmx_queue_pop(ctx->hmx_queue);
            hmx_queue_pop(ctx->hmx_queue);
            if (!hc_x_pinned) {
                dma_queue_pop(sp_dma);
            }

            // Fuse all 4 streams in 1 pass across all HVX threads (0 vtcm_acc).
            hmx_hc_pre_sp_epilogue_state_t sp_ep = {
                .vtcm_out  = sp_out,
                .vtcm_hc_x = sp_hc_x,
                .vtcm_dst  = sp_dst,
                .n_rows    = (uint32_t) m,
                .scale     = scale,
            };
            const uint32_t sp_ep_threads = MIN((uint32_t) n_hvx, 32u);
            work_queue_run(ctx->hvx_queue, hmx_hc_pre_sp_epilogue_worker_fn, &sp_ep, sp_ep_threads);

            if (!dst_pinned) {
                const uint32_t dst_row_bytes = (uint32_t) ((size_t) d_model * sizeof(float));
                dma_queue_push(sp_dma, dma_make_data(dst->data, sp_dst),
                               (uint32_t) dst->nb[1], dst_row_bytes, dst_row_bytes, (uint32_t) m);
                dma_queue_pop(sp_dma);
            }
            return 0;
        }
    }

    const size_t scales_bytes  = HTP_MM_HMX_TILE_SIZE;                        // 2 KB
    const size_t stream_w_elms = (size_t) d_model * (size_t) k;               // 524,288 fp16
    const size_t weights_bytes = 4u * stream_w_elms * sizeof(__fp16);         // 4 MB
    const size_t act_bytes     = (size_t) m_chunk * (size_t) k * sizeof(__fp16);
    const size_t out_bytes     = (size_t) m_chunk * (size_t) d_model * sizeof(__fp16);
    const size_t acc_bytes     = (size_t) m_chunk * (size_t) d_model * sizeof(float);
    const size_t x_dma_bytes   = (size_t) n_hvx * 2u * 2u * (size_t) d_model * sizeof(float);
    const size_t d_dma_bytes   = x_dma_bytes;

    size_t off = 0;
    const size_t off_scales  = off; off += scales_bytes;
    const size_t off_weights = off; off += weights_bytes;
    const size_t off_act0    = off; off += act_bytes;
    const size_t off_out0    = off; off += out_bytes;
    const size_t off_out1    = off; off += out_bytes;
    const size_t off_acc     = off; off += acc_bytes;
    const size_t off_x_dma   = off; off += x_dma_bytes;
    const size_t off_d_dma   = off; off += d_dma_bytes;
    if (off > ctx->vtcm_size) {
        FARF(ERROR, "hmx-mm-hc-pre: VTCM overflow %zu > %zu\n", off, ctx->vtcm_size);
        return -1;
    }
    const bool act_dbuf = (off + act_bytes <= ctx->vtcm_size);
    const size_t off_act1 = act_dbuf ? off : off_act0;

    uint8_t * const base        = (uint8_t *) ctx->vtcm_base;
    __fp16  * vtcm_scales       = (__fp16 *) (base + off_scales);
    __fp16  * vtcm_weights_f16  = (__fp16 *) (base + off_weights);
    __fp16  * vtcm_f16_act[2]   = { (__fp16 *) (base + off_act0), (__fp16 *) (base + off_act1) };
    __fp16  * vtcm_out[2]       = { (__fp16 *) (base + off_out0), (__fp16 *) (base + off_out1) };
    float   * vtcm_acc          = (float *)   (base + off_acc);
    uint8_t * vtcm_x_dma        = base + off_x_dma;
    uint8_t * vtcm_d_dma        = base + off_d_dma;

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));

    // Phase 0: DMA + dequantize all 4 streams raw -> 4 MB FP16 ONCE into VTCM
    dma_queue * weight_dma = ctx->dma[0];
    const uint32_t stream_height = (uint32_t) (d_model / 32) * (uint32_t) n_weight_tiles;
    if ((size_t) stream_height * (size_t) aligned_tile_size > out_bytes) {
        FARF(ERROR, "hmx-mm-hc-pre: raw stream %zu > out_bytes %zu\n",
             (size_t) stream_height * (size_t) aligned_tile_size, out_bytes);
        return -1;
    }
    dma_queue_push(weight_dma, dma_make_data(vtcm_out[0], src0->data + (uint64_t) (0 * d_model) * weight_stride),
                   aligned_tile_size, tile_size, tile_size, stream_height);
    dma_queue_push(weight_dma, dma_make_data(vtcm_out[1], src0->data + (uint64_t) (1 * d_model) * weight_stride),
                   aligned_tile_size, tile_size, tile_size, stream_height);

    for (int s = 0; s < 4; ++s) {
        void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;
        dequantize_tiled_weight_chunk_to_fp16_tiles(
            ctx, vtcm_weights_f16 + (size_t) s * stream_w_elms, curr_raw,
            d_model, k, row_stride, weight_type, n_k_tiles, n_k_tiles_div, dequant_worker_fn, n_hvx);
        if (s + 2 < 4) {
            dma_queue_push(weight_dma, dma_make_data(vtcm_out[(s + 2) & 1], src0->data + (uint64_t) ((s + 2) * d_model) * weight_stride),
                           aligned_tile_size, tile_size, tile_size, stream_height);
        }
    }

    // Phase 1: Stream M blocks through HMX (4 streams) overlapped with HVX+DMA epilogue.
    // When act_dbuf is enabled, double-buffer vtcm_f16_act[2] so activation prep for mr+m_chunk
    // overlaps HMX(mr, s=3) and HMX(mr+m_chunk, s=0) overlaps epilogue(mr, s=3) (0 inter-chunk bubbles).
    hmx_matmul_job_t job_slots[2];
    const int act_stride = (int) (src1->nb[1] / sizeof(float));

    if (act_dbuf) {
        const int n_rows0 = MIN(m, m_chunk);
        const int n_row_tiles0 = hmx_ceil_div(n_rows0, HTP_MM_HMX_TILE_N_ROWS);
        struct activation_transfer_params act_params0 = {
            .ctx                = ctx,
            .dst                = vtcm_f16_act[0],
            .act_dma_addr       = src1->data,
            .n_rows             = n_rows0,
            .k_block            = k,
            .k_stride           = act_stride,
            .n_hvx              = kparams->n_act_hvx,
            .act_hvx_div        = &kparams->div_n_act_hvx,
            .k_div              = &kparams->div_ne00_padded,
            .k_valid            = k,
            .vtcm_f32_act       = (float *) vtcm_x_dma,
            .vtcm_f32_act_bytes = x_dma_bytes,
            .act_elem_size      = sizeof(float),
        };
        transfer_activation_chunk_threaded(&act_params0);

        hmx_matmul_job_init(&job_slots[0], vtcm_out[0], vtcm_f16_act[0],
                            vtcm_weights_f16, vtcm_scales, n_row_tiles0, d_model / HTP_MM_HMX_TILE_N_COLS, n_k_tiles);
        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job_slots[0]));

        for (int mr = 0, chunk_idx = 0; mr < m; mr += m_chunk, ++chunk_idx) {
            const int cur_slot    = chunk_idx & 1;
            const int n_rows      = MIN(m - mr, m_chunk);
            const int n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);
            const uint32_t n_pairs_total = (uint32_t) ((n_rows + 1) / 2);
            const uint32_t ep_threads    = MIN(n_pairs_total, (uint32_t) n_hvx);

            for (int s = 0; s < 3; ++s) {
                hmx_matmul_job_init(&job_slots[(s + 1) & 1], vtcm_out[(s + 1) & 1], vtcm_f16_act[cur_slot],
                                    vtcm_weights_f16 + (size_t) (s + 1) * stream_w_elms,
                                    vtcm_scales, n_row_tiles, d_model / HTP_MM_HMX_TILE_N_COLS, n_k_tiles);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job_slots[(s + 1) & 1]));

                hmx_queue_pop(ctx->hmx_queue);
                hmx_hc_pre_epilogue_state_t ep = {
                    .vtcm_out      = vtcm_out[s & 1],
                    .vtcm_acc      = vtcm_acc,
                    .vtcm_x_dma    = vtcm_x_dma,
                    .vtcm_d_dma    = vtcm_d_dma,
                    .hc_x_addr     = src2->data,
                    .dst_addr      = dst->data,
                    .mr            = (uint32_t) mr,
                    .n_rows        = (uint32_t) n_rows,
                    .stream        = (uint32_t) s,
                    .n_pairs_total = n_pairs_total,
                    .scale         = scale,
                };
                work_queue_run(ctx->hvx_queue, hmx_hc_pre_epilogue_worker_fn, &ep, ep_threads);
            }

            const int next_mr = mr + m_chunk;
            if (next_mr < m) {
                const int next_rows      = MIN(m - next_mr, m_chunk);
                const int next_row_tiles = hmx_ceil_div(next_rows, HTP_MM_HMX_TILE_N_ROWS);
                struct activation_transfer_params next_act = {
                    .ctx                = ctx,
                    .dst                = vtcm_f16_act[cur_slot ^ 1],
                    .act_dma_addr       = src1->data + (size_t) next_mr * (size_t) act_stride * sizeof(float),
                    .n_rows             = next_rows,
                    .k_block            = k,
                    .k_stride           = act_stride,
                    .n_hvx              = kparams->n_act_hvx,
                    .act_hvx_div        = &kparams->div_n_act_hvx,
                    .k_div              = &kparams->div_ne00_padded,
                    .k_valid            = k,
                    .vtcm_f32_act       = (float *) vtcm_x_dma,
                    .vtcm_f32_act_bytes = x_dma_bytes,
                    .act_elem_size      = sizeof(float),
                };
                transfer_activation_chunk_threaded(&next_act);

                hmx_matmul_job_init(&job_slots[0], vtcm_out[0], vtcm_f16_act[cur_slot ^ 1],
                                    vtcm_weights_f16, vtcm_scales, next_row_tiles, d_model / HTP_MM_HMX_TILE_N_COLS, n_k_tiles);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job_slots[0]));
            }

            hmx_queue_pop(ctx->hmx_queue);
            hmx_hc_pre_epilogue_state_t ep = {
                .vtcm_out      = vtcm_out[1],
                .vtcm_acc      = vtcm_acc,
                .vtcm_x_dma    = vtcm_x_dma,
                .vtcm_d_dma    = vtcm_d_dma,
                .hc_x_addr     = src2->data,
                .dst_addr      = dst->data,
                .mr            = (uint32_t) mr,
                .n_rows        = (uint32_t) n_rows,
                .stream        = 3u,
                .n_pairs_total = n_pairs_total,
                .scale         = scale,
            };
            work_queue_run(ctx->hvx_queue, hmx_hc_pre_epilogue_worker_fn, &ep, ep_threads);
        }
    } else {
        for (int mr = 0; mr < m; mr += m_chunk) {
            const int n_rows      = MIN(m - mr, m_chunk);
            const int n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);

            struct activation_transfer_params act_params = {
                .ctx                = ctx,
                .dst                = vtcm_f16_act[0],
                .act_dma_addr       = src1->data + (size_t) mr * (size_t) act_stride * sizeof(float),
                .n_rows             = n_rows,
                .k_block            = k,
                .k_stride           = act_stride,
                .n_hvx              = kparams->n_act_hvx,
                .act_hvx_div        = &kparams->div_n_act_hvx,
                .k_div              = &kparams->div_ne00_padded,
                .k_valid            = k,
                .vtcm_f32_act       = (float *) vtcm_x_dma,
                .vtcm_f32_act_bytes = x_dma_bytes,
                .act_elem_size      = sizeof(float),
            };
            transfer_activation_chunk_threaded(&act_params);

            const uint32_t n_pairs_total = (uint32_t) ((n_rows + 1) / 2);
            const uint32_t ep_threads    = MIN(n_pairs_total, (uint32_t) n_hvx);

            for (int s = 0; s < 4; ++s) {
                hmx_matmul_job_init(&job_slots[s & 1], vtcm_out[s & 1], vtcm_f16_act[0],
                                    vtcm_weights_f16 + (size_t) s * stream_w_elms,
                                    vtcm_scales, n_row_tiles, d_model / HTP_MM_HMX_TILE_N_COLS, n_k_tiles);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job_slots[s & 1]));

                if (s > 0) {
                    hmx_queue_pop(ctx->hmx_queue);
                    hmx_hc_pre_epilogue_state_t ep = {
                        .vtcm_out      = vtcm_out[(s - 1) & 1],
                        .vtcm_acc      = vtcm_acc,
                        .vtcm_x_dma    = vtcm_x_dma,
                        .vtcm_d_dma    = vtcm_d_dma,
                        .hc_x_addr     = src2->data,
                        .dst_addr      = dst->data,
                        .mr            = (uint32_t) mr,
                        .n_rows        = (uint32_t) n_rows,
                        .stream        = (uint32_t) (s - 1),
                        .n_pairs_total = n_pairs_total,
                        .scale         = scale,
                    };
                    work_queue_run(ctx->hvx_queue, hmx_hc_pre_epilogue_worker_fn, &ep, ep_threads);
                }
            }

            hmx_queue_pop(ctx->hmx_queue);
            hmx_hc_pre_epilogue_state_t ep = {
                .vtcm_out      = vtcm_out[1],
                .vtcm_acc      = vtcm_acc,
                .vtcm_x_dma    = vtcm_x_dma,
                .vtcm_d_dma    = vtcm_d_dma,
                .hc_x_addr     = src2->data,
                .dst_addr      = dst->data,
                .mr            = (uint32_t) mr,
                .n_rows        = (uint32_t) n_rows,
                .stream        = 3u,
                .n_pairs_total = n_pairs_total,
                .scale         = scale,
            };
            work_queue_run(ctx->hvx_queue, hmx_hc_pre_epilogue_worker_fn, &ep, ep_threads);
        }
    }

    return 0;
}

// ---------------------------------------------------------------------------
// Fused HVX MUL_MAT (hc_{attn,ffn}_up: [256, 8192] tiled quant) + DSV4_HC_PRE (M = 1..4)
// Eliminates intermediate [8192, M] FP32 DDR round-trip and op barrier at small-M decode.
// ---------------------------------------------------------------------------

typedef struct {
    struct htp_mm_context * mmctx;
    const uint8_t         * vtcm_act;
    uint8_t               * vtcm_src0;
    uint8_t               * vtcm_hc_x;
    uint8_t               * vtcm_dst;
    size_t                  src0_per_hvx;
    size_t                  hc_x_slot_bytes;
    size_t                  dst_slot_bytes;
    size_t                  act_stride;
    dma_addr_t              src0_data;
    dma_addr_t              hc_x_data;
    dma_addr_t              dst_data;
    uint32_t                dst_nb1;
    uint32_t                tile_size;
    uint32_t                aligned_tile_size;
    uint32_t                n_k_tiles_w;
    uint32_t                tile_row_stride;
    uint32_t                tile_row_aligned;
    uint32_t                m;
    uint32_t                n_slots;
    bool                    hc_x_pinned;
    bool                    dst_pinned;
    float                   scale;
} hvx_mm_hc_pre_state_t;

static __attribute__((noinline)) void hvx_mm_2d_hc_pre_block_epilogue(
        const float (* restrict g_buf)[4][32],
        const uint8_t * restrict x_base,
        uint8_t * restrict d_base,
        uint32_t m,
        uint32_t cb,
        bool hc_x_pinned,
        bool dst_pinned,
        float scale) {
    const HVX_Vector scale_v = hvx_vec_splat_f32(scale);
    for (uint32_t t = 0u; t < m; ++t) {
        const HVX_Vector g0 = *(const HVX_Vector *) g_buf[0][t];
        const HVX_Vector g1 = *(const HVX_Vector *) g_buf[1][t];
        const HVX_Vector g2 = *(const HVX_Vector *) g_buf[2][t];
        const HVX_Vector g3 = *(const HVX_Vector *) g_buf[3][t];
        HVX_Vector s0, s1, s2, s3;
        hmx_hc_pre_sigmoid_x4(g0, g1, g2, g3, &s0, &s1, &s2, &s3);

        HVX_Vector x0, x1, x2, x3;
        if (hc_x_pinned) {
            const uint8_t * xt = x_base + (size_t) t * 32768u + (size_t) cb * VLEN;
            x0 = *(const HVX_Vector *) (xt + 0u * 8192u);
            x1 = *(const HVX_Vector *) (xt + 1u * 8192u);
            x2 = *(const HVX_Vector *) (xt + 2u * 8192u);
            x3 = *(const HVX_Vector *) (xt + 3u * 8192u);
        } else {
            const uint8_t * xt = x_base + (size_t) t * (4u * VLEN);
            x0 = *(const HVX_Vector *) (xt + 0u * VLEN);
            x1 = *(const HVX_Vector *) (xt + 1u * VLEN);
            x2 = *(const HVX_Vector *) (xt + 2u * VLEN);
            x3 = *(const HVX_Vector *) (xt + 3u * VLEN);
        }

        // Exact left-to-right accumulation order matching dsv4-hc-ops.c
        HVX_Vector acc = hvx_vec_mul_f32_f32(x0, s0);
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(x1, s1));
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(x2, s2));
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(x3, s3));
        const HVX_Vector out = hvx_vec_mul_f32_f32(acc, scale_v);

        if (dst_pinned) {
            *(HVX_Vector *) (d_base + (size_t) t * 8192u + (size_t) cb * VLEN) = out;
        } else {
            *(HVX_Vector *) (d_base + (size_t) t * VLEN) = out;
        }
    }
}

static inline void hvx_mm_2d_hc_pre_push_block(
        dma_queue * dma_q,
        const hvx_mm_hc_pre_state_t * st,
        uint32_t cb,
        uint8_t * w_slot,
        uint8_t * x_slot) {
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t ct = cb + s * 64u;
        dma_queue_push(dma_q,
                       dma_make_data(w_slot + (size_t) s * st->tile_row_aligned,
                                     st->src0_data + (uint64_t) ct * st->tile_row_stride),
                       st->aligned_tile_size, st->tile_size, st->tile_size, st->n_k_tiles_w);
    }
    if (!st->hc_x_pinned) {
        // hc_x is contiguous [2048, 4, M]: (t, s) rows have constant stride 8192 bytes across all 4*M rows.
        dma_queue_push(dma_q, dma_make_data(x_slot, st->hc_x_data + (uint64_t) cb * VLEN),
                       VLEN, 8192u, VLEN, 4u * st->m);
    }
}

static void hvx_mm_2d_hc_pre_worker_fn(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const hvx_mm_hc_pre_state_t * st = (const hvx_mm_hc_pre_state_t *) data;
    const uint32_t cb_start = (ith * 64u) / nth;
    const uint32_t cb_end   = ((ith + 1u) * 64u) / nth;
    if (cb_start >= cb_end) {
        return;
    }

    const struct htp_mm_context * mmctx = st->mmctx;
    const uint32_t m       = st->m;
    const uint32_t n_slots = st->n_slots;
    const size_t   slot_w_bytes = 4u * (size_t) st->tile_row_aligned;

    uint8_t * w_spad[2] = {
        st->vtcm_src0 + (size_t) ith * st->src0_per_hvx,
        st->vtcm_src0 + (size_t) ith * st->src0_per_hvx + ((n_slots > 1u) ? slot_w_bytes : 0u),
    };
    uint8_t * x_spad[2] = {
        st->vtcm_hc_x + (size_t) ith * 2u * st->hc_x_slot_bytes,
        st->vtcm_hc_x + (size_t) ith * 2u * st->hc_x_slot_bytes + st->hc_x_slot_bytes,
    };
    uint8_t * d_spad[2] = {
        st->vtcm_dst + (size_t) ith * 2u * st->dst_slot_bytes,
        st->vtcm_dst + (size_t) ith * 2u * st->dst_slot_bytes + st->dst_slot_bytes,
    };

    const uint8_t * act0 = st->vtcm_act + 0u * st->act_stride;
    const uint8_t * act1 = st->vtcm_act + 1u * st->act_stride;
    const uint8_t * act2 = st->vtcm_act + 2u * st->act_stride;
    const uint8_t * act3 = st->vtcm_act + 3u * st->act_stride;

    dma_queue * dma_q = th->dma_q;
    for (uint32_t j = 0u; j < n_slots && cb_start + j < cb_end; ++j) {
        if (!st->dst_pinned) {
            dma_queue_push(dma_q, dma_make_data(st->dst_data, d_spad[j]), st->dst_nb1, VLEN, 0u, 0u);
        }
        hvx_mm_2d_hc_pre_push_block(dma_q, st, cb_start + j, w_spad[j], x_spad[j]);
    }

    float g_buf[4][4][32] __attribute__((aligned(128)));
    uint32_t curr = 0u;
    for (uint32_t cb = cb_start; cb < cb_end; ++cb) {
        if (!st->dst_pinned) {
            dma_queue_pop(dma_q); // previous d_spad[curr] writeback complete
        }

        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint8_t * w_tile = (const uint8_t *) (uintptr_t) dma_queue_pop(dma_q).dst;
            if (m == 1u) {
                mmctx->vec_dot_32x1(256, g_buf[s][0], w_tile, act0, 32, NULL);
            } else if (m == 2u) {
                mmctx->vec_dot_32x2(256, g_buf[s][0], g_buf[s][1], w_tile, act0, act1, 32, NULL, NULL);
            } else if (m == 3u) {
                mmctx->vec_dot_32x2(256, g_buf[s][0], g_buf[s][1], w_tile, act0, act1, 32, NULL, NULL);
                mmctx->vec_dot_32x1(256, g_buf[s][2], w_tile, act2, 32, NULL);
            } else if (mmctx->vec_dot_32x4) {
                mmctx->vec_dot_32x4(256, g_buf[s][0], g_buf[s][1], g_buf[s][2], g_buf[s][3],
                                    w_tile, act0, act1, act2, act3, 32, NULL, NULL, NULL, NULL);
            } else {
                mmctx->vec_dot_32x2(256, g_buf[s][0], g_buf[s][1], w_tile, act0, act1, 32, NULL, NULL);
                mmctx->vec_dot_32x2(256, g_buf[s][2], g_buf[s][3], w_tile, act2, act3, 32, NULL, NULL);
            }
        }

        if (!st->hc_x_pinned) {
            dma_queue_pop(dma_q);
        }

        const uint8_t * x_ptr = st->hc_x_pinned ? (const uint8_t *) (uintptr_t) st->hc_x_data : x_spad[curr];
        uint8_t       * d_ptr = st->dst_pinned  ? (uint8_t *) (uintptr_t) st->dst_data        : d_spad[curr];
        hvx_mm_2d_hc_pre_block_epilogue(g_buf, x_ptr, d_ptr, m, cb, st->hc_x_pinned, st->dst_pinned, st->scale);

        if (!st->dst_pinned) {
            dma_queue_push(dma_q, dma_make_data(st->dst_data + (uint64_t) cb * VLEN, d_spad[curr]),
                           st->dst_nb1, VLEN, VLEN, m);
        }

        if (cb + n_slots < cb_end) {
            hvx_mm_2d_hc_pre_push_block(dma_q, st, cb + n_slots, w_spad[curr], x_spad[curr]);
        }

        if (n_slots > 1u) {
            curr ^= 1u;
        }
    }

    dma_queue_flush(dma_q);
}

static int hvx_mm_2d_hc_pre_f32(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
    struct htp_context * ctx = octx->ctx;
    const struct htp_tensor * src0 = octx->src[0]; // weight [256, 8192] tiled
    const struct htp_tensor * src1 = octx->src[1]; // act    [256, M] f32
    const struct htp_tensor * src2 = octx->src[2]; // hc_x   [2048, 4, M] f32
    const struct htp_tensor * dst  = octx->dst;    // dst    [2048, M] f32

    if (!src0 || !src1 || !src2 || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t k = src0->ne[0];
    const uint32_t n = src0->ne[1];
    const uint32_t m = src1->ne[1];
    if (k != 256u || n != 8192u || m < 1u || m > 4u || src1->type != HTP_TYPE_F32 ||
        src1->ne[0] != 256u || src2->nb[1] != 2048u * sizeof(float) ||
        (m > 1u && src2->nb[2] != 4u * 2048u * sizeof(float)) ||
        kparams->tile_size <= 0 || kparams->aligned_tile_size <= 0 || kparams->n_prefetch < 4u) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx      = octx;
    mmctx->act       = src1;
    mmctx->act_nrows = m;

    if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type) != 0 || !mmctx->vec_dot_32x1 || !mmctx->vec_dot_32x2) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t n_hvx = MIN(octx->n_hvx, (uint32_t) HTP_MAX_NHVX);
    struct htp_mm_hc_pre_hvx_layout L;
    htp_mm_hc_pre_hvx_layout_build(&L, (int) src0->type, m, n_hvx, kparams->n_prefetch);
    if (L.total_bytes > ctx->vtcm_size) {
        FARF(ERROR, "hvx-mm-hc-pre: VTCM overflow %zu > %zu\n", L.total_bytes, ctx->vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    mmctx->vtcm_act_stride     = (src0->type == HTP_TYPE_Q2_K)
        ? htp_mm_q8_1_s16_compact_row_size(256u)
        : (htp_mm_weight_uses_compact_q8(src0->type) ? htp_mm_q8_compact_b128_row_size(256u) : kparams->act_row_size);
    mmctx->vtcm_act            = htp_mm_select_q2k_act_buf(
        ctx, src0->type, base + L.off_act, htp_mm_hvx_q2k_act_bytes(m, mmctx->vtcm_act_stride));
    mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(256u);

    const bool act_pinned = ((src1->flags & HTP_TENSOR_VTCM_PINNED) != 0) &&
                            (src1->nb[1] == 256u * sizeof(float)) &&
                            hex_is_aligned((const void *) (uintptr_t) src1->data, 128);
    if (act_pinned) {
        mmctx->vtcm_act_raw = (uint8_t *) (uintptr_t) src1->data;
    } else {
        mmctx->vtcm_act_raw = base + L.off_act_raw;
        hvx_mm_transfer_act_dma(octx, kparams, src1, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0u, m);
    }

    // Block-parallel activation quantization (2 blocks/row * m <= 8 tasks)
    const uint32_t nb            = 256u / HTP_MM_ACT_BLOCK_K; // 2
    const uint32_t total_nb      = m * nb;
    const uint32_t n_quant_tasks = MIN(total_nb, n_hvx);
    work_queue_func_t quant_func = htp_mm_act_quant_block_func(src0->type, src1->type);
    for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
        const uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
        const uint32_t ib_last  = (total_nb * (ith + 1u)) / n_quant_tasks;
        mmctx->quant_ib_first[ith] = ib_first;
        mmctx->quant_ib_last[ith]  = ib_last;
        mmctx->quant_r[ith]        = ib_first / nb;
        mmctx->quant_c[ith]        = ib_first % nb;
    }
    work_queue_run(ctx->hvx_queue, quant_func, mmctx, n_quant_tasks);

    float scale = 0.25f;
    memcpy(&scale, octx->op_params, sizeof(scale));

    const uint32_t tile_size         = (uint32_t) kparams->tile_size;
    const uint32_t aligned_tile_size = (uint32_t) kparams->aligned_tile_size;
    const uint32_t tile_k            = htp_tensor_get_tile_k(src0->type);
    const uint32_t n_k_tiles_w       = (k + tile_k - 1u) / tile_k;
    const bool     q2k_1d            = (src0->type == HTP_TYPE_Q2_K) && ((k % 256u) == 0u);
    const uint32_t slab_bytes_w      = n_k_tiles_w * tile_size;
    const uint32_t dma_tile_size     = q2k_1d ? slab_bytes_w : tile_size;
    const uint32_t dma_aligned_size  = q2k_1d ? slab_bytes_w : aligned_tile_size;
    const uint32_t dma_n_k_tiles_w   = q2k_1d ? 1u           : n_k_tiles_w;

    const bool hc_x_pinned = ((src2->flags & HTP_TENSOR_VTCM_PINNED) != 0) &&
                             (src2->nb[1] == 2048u * sizeof(float)) &&
                             (m == 1u || src2->nb[2] == 4u * 2048u * sizeof(float)) &&
                             hex_is_aligned((const void *) (uintptr_t) src2->data, 128);
    const bool dst_pinned  = ((dst->flags & HTP_TENSOR_VTCM_PINNED) != 0) &&
                             (dst->nb[1] == 2048u * sizeof(float)) &&
                             hex_is_aligned((const void *) (uintptr_t) dst->data, 128);

    hvx_mm_hc_pre_state_t st = {
        .mmctx             = mmctx,
        .vtcm_act          = mmctx->vtcm_act,
        .vtcm_src0         = base + L.off_src0,
        .vtcm_hc_x         = base + L.off_hc_x,
        .vtcm_dst          = base + L.off_dst,
        .src0_per_hvx      = L.src0_per_hvx,
        .hc_x_slot_bytes   = L.hc_x_slot_bytes,
        .dst_slot_bytes    = L.dst_slot_bytes,
        .act_stride        = mmctx->vtcm_act_stride,
        .src0_data         = src0->data,
        .hc_x_data         = src2->data,
        .dst_data          = dst->data,
        .dst_nb1           = (uint32_t) dst->nb[1],
        .tile_size         = dma_tile_size,
        .aligned_tile_size = dma_aligned_size,
        .n_k_tiles_w       = dma_n_k_tiles_w,
        .tile_row_stride   = slab_bytes_w,
        .tile_row_aligned  = q2k_1d ? slab_bytes_w : (n_k_tiles_w * aligned_tile_size),
        .m                 = m,
        .n_slots           = (kparams->n_prefetch >= 8u) ? 2u : 1u,
        .hc_x_pinned       = hc_x_pinned,
        .dst_pinned        = dst_pinned,
        .scale             = scale,
    };

    work_queue_run(ctx->hvx_queue, hvx_mm_2d_hc_pre_worker_fn, &st, n_hvx);
    return HTP_STATUS_OK;
}

static int hmx_mm_op_matmul(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
    if (kparams->kernel_type == HTP_MM_KERNEL_HMX_2D_HC_PRE) {
        const int ret = hmx_mm_2d_hc_pre_f32(octx, kparams);
        if (ret != 0) {
            FARF(ERROR, "HMX matmul+hc_pre failed (ret=%d)\n", ret);
            return HTP_STATUS_INTERNAL_ERR;
        }
        return HTP_STATUS_OK;
    }

    htp_matmul_tensors_preamble;

    int k = (kparams->tile_size > 0)
        ? (int) hex_round_up(src0->ne[0], HTP_MM_HMX_TILE_N_COLS)
        : (int) src0->ne[0];
    int n = (int) src0->ne[1];
    const int m_total    = (int) act->ne[1];
    const uint32_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const int act_stride = (int) (act->nb[1] / act_elem_size);

    const bool is_swiglu_mm = (octx->op == HTP_OP_MUL_MAT && octx->op_params[15] == HTP_MM_VARIANT_SWIGLU_MM);
    const bool is_gelu      = ((octx->op == HTP_OP_MUL_MAT || octx->op == HTP_OP_MUL_MAT_ADD) &&
                               octx->op_params[15] == HTP_MM_VARIANT_GELU);
    const struct htp_tensor * restrict act_up = is_swiglu_mm ? octx->src[3] : NULL;

    int m_start = 0;
    int m_rows  = m_total;
    if (octx->ctx->mdev.count > 1) {
        bool can_split = htp_tensor_can_row_partition(dst, sizeof(float)) &&
                         htp_tensor_can_row_partition(act, act_elem_size);
        if (src2 && src2->ne[1] > 1 && !htp_tensor_can_row_partition(src2, sizeof(float))) {
            can_split = false;
        }
        if (act_up && !htp_tensor_can_row_partition(act_up, sizeof(float))) {
            can_split = false;
        }
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition((uint32_t) m_total, can_split ? 1 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        m_start = (int) range.start;
        m_rows  = (int) range.count;
    }

    if (m_rows == 0) {
        return HTP_STATUS_OK;
    }

    dma_addr_t src2_addr = 0;
    size_t src2_bytes = 0;
    uint32_t src2_stride = 0;
    size_t src2_nb2 = 0;
    size_t src2_nb3 = 0;
    if (src2) {
        src2_stride = (src2->ne[1] == 1) ? 0 : (uint32_t) (src2->nb[1] / sizeof(float));
        src2_addr = src2->data + m_start * src2_stride * sizeof(float);
        src2_bytes = (size_t) kparams->vtcm_bias_size;
        src2_nb2 = (src2->ne[2] == 1) ? 0 : src2->nb[2];
        src2_nb3 = (src2->ne[3] == 1) ? 0 : src2->nb[3];
    }

    const int dst_stride = (int)(dst->nb[1] / sizeof(float));
    float       * dst_ptr = (float *) dst->data + m_start * dst_stride;
    // byte offset, act_stride is in activation elements (F16 or F32)
    const dma_addr_t act_addr = act->data + (size_t) m_start * act_stride * act_elem_size;

    int ret = -1;
    const int n_hvx = kparams->n_hvx;
    const dma_addr_t act_up_addr   = act_up ? (act_up->data + (size_t) m_start * act_up->nb[1]) : 0;
    const int        act_up_stride = act_up ? (int) (act_up->nb[1] / sizeof(float)) : 0;

    if (kparams->kernel_type == HTP_MM_KERNEL_HMX_BATCHED) {
        if (is_gelu) {
            return HTP_STATUS_NO_SUPPORT;
        }
        hmx_mm_batched_params_t batch_params = {
            .dst               = dst_ptr,
            .bias_addr         = src2_addr,
            .bias_bytes        = src2_bytes,
            .act_dma_addr      = act_addr,
            .weight            = src0->data,
            .weight_dma        = octx->ctx->dma[0],
            .m                 = m_rows,
            .k                 = k,
            .n                 = n,
            .act_stride        = act_stride,
            .act_elem_size     = act_elem_size,
            .weight_stride     = (int) src0->nb[1],
            .weight_type       = (int) src0->type,
            .dst_stride        = dst_stride,
            .dst_cols          = (int) dst->ne[0],
            .bias_stride       = src2_stride,
            .tile_size         = kparams->tile_size,
            .aligned_tile_size = kparams->aligned_tile_size,
            .ne02              = ne02,
            .ne03              = ne03,
            .ne12              = ne12,
            .ne13              = ne13,
            .src0_nb2          = src0->nb[2],
            .src0_nb3          = src0->nb[3],
            .act_nb2           = act->nb[2],
            .act_nb3           = act->nb[3],
            .dst_nb2           = dst->nb[2],
            .dst_nb3           = dst->nb[3],
            .bias_nb2          = src2_nb2,
            .bias_nb3          = src2_nb3,
            .r2                = (ne02 > 0) ? (ne12 / ne02) : 1,
            .r3                = (ne03 > 0) ? (ne13 / ne03) : 1,
            .div_r2            = kparams->div_r2,
            .div_r3            = kparams->div_r3,
        };
        ret = hmx_mm_batched(octx->ctx, &batch_params,
                             kparams->m_chunk, kparams->n_chunk,
                             kparams->pipeline, n_hvx,
                             kparams->n_act_hvx,
                             &kparams->div_n_act_hvx,
                             &kparams->div_ne00_padded,
                             kparams->vtcm_size);
    } else {
        ret = hmx_mm_2d_f32_ex(
            octx->ctx, octx->ctx->dma[0], dst_ptr, src2_addr, src2_bytes,
            act_addr, act_up_addr, act_up_stride, src0->data,
            m_rows, k, n, act_stride, act_elem_size, (int) src0->nb[1], (int) src0->type, (int) act->ne[0],
            dst_stride, src2_stride, (int)dst->ne[0],
            kparams->m_chunk, kparams->n_chunk, kparams->pipeline, n_hvx,
            kparams->n_act_hvx,
            &kparams->div_n_act_hvx,
            &kparams->div_ne00_padded,
            kparams->tile_size, kparams->aligned_tile_size, kparams->vtcm_size, is_gelu
        );
    }

    if (ret != 0) {
        FARF(ERROR, "HMX matmul failed (ret=%d)\n", ret);
        return HTP_STATUS_INTERNAL_ERR;
    }
    return HTP_STATUS_OK;
}

// Small batched resampling dots have many short contiguous rows and one
// filter per batch. Reuse the converted filter and read the rows directly.
static void hvx_mm_batched_12tap(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const struct htp_ops_context * octx = (const struct htp_ops_context *) data;
    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * filter = octx->src[1];
    const struct htp_tensor * dst = octx->dst;
    const uint32_t rows = src->ne[1];
    const uint32_t batches = src->ne[2];
    const uint32_t first = (uint64_t) batches * ith / nth;
    const uint32_t last = (uint64_t) batches * (ith + 1) / nth;
    const uint32_t patch_bytes = 12 * sizeof(uint16_t);
    // Unaligned HVX loads must fit entirely within this batch.
    const uint32_t direct_rows = rows - (sizeof(HVX_Vector) - 1) / patch_bytes;
    const HVX_Vector zero = Q6_V_vzero();

    for (uint32_t batch = first; batch < last; ++batch) {
        const uint8_t * row = (const uint8_t *) src->data + (size_t) batch * src->nb[2];
        const uint8_t * weights = (const uint8_t *) filter->data + (size_t) batch * filter->nb[2];
        float * out = (float *) ((uint8_t *) dst->data + (size_t) batch * dst->nb[2]);
        HVX_Vector weights_f32 = zero;
        memcpy(&weights_f32, weights, 12 * sizeof(float));
        const HVX_Vector weights_f16 = hvx_vec_f32_to_f16(weights_f32, zero);

        uint32_t j = 0;
        for (; j + 1 < direct_rows; j += 2, row += 2 * patch_bytes) {
            const HVX_Vector x0 = hvx_vmemu(row);
            const HVX_Vector x1 = hvx_vmemu(row + patch_bytes);
            flat_vec_dot_f16_f16_aa_2x1(12, out + j, &x0, &x1, &weights_f16);
        }
        for (; j + 1 < rows; j += 2, row += 2 * patch_bytes) {
            HVX_Vector x0 = zero;
            HVX_Vector x1 = zero;
            memcpy(&x0, row, patch_bytes);
            memcpy(&x1, row + patch_bytes, patch_bytes);
            flat_vec_dot_f16_f16_aa_2x1(12, out + j, &x0, &x1, &weights_f16);
        }
        if (j < rows) {
            HVX_Vector x = zero;
            memcpy(&x, row, patch_bytes);
            flat_vec_dot_f16_f16_aa_1x1(12, out + j, &x, &weights_f16);
        }
    }
}

static bool hvx_mm_supports_batched_12tap(const struct htp_ops_context * octx) {
    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * filter = octx->src[1];
    const struct htp_tensor * dst = octx->dst;
    return octx->ctx->mdev.count <= 1 &&
           ((src->data | filter->data | dst->data) >> 32) == 0 &&
           src->type == HTP_TYPE_F16 && !htp_tensor_is_tiled(src) &&
           filter->type == HTP_TYPE_F32 && dst->type == HTP_TYPE_F32 &&
           src->ne[0] == 12 && src->ne[1] >= 32 && src->ne[2] > 1 && src->ne[3] == 1 &&
           filter->ne[0] == 12 && filter->ne[1] == 1 && filter->ne[2] == src->ne[2] && filter->ne[3] == 1 &&
           dst->ne[0] == src->ne[1] && dst->ne[1] == 1 && dst->ne[2] == src->ne[2] && dst->ne[3] == 1 &&
           src->nb[0] == sizeof(uint16_t) && src->nb[1] == 12 * sizeof(uint16_t) &&
           filter->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float);
}

static int op_matmul_impl(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const int status = htp_mm_init_context(octx, kparams);
    if (status != HTP_STATUS_OK) {
        return status;
    }

    if (kparams->n_hmx) {
        return hmx_mm_op_matmul(octx, kparams);
    }

    if (kparams->kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM && hvx_mm_supports_batched_12tap(octx)) {
        work_queue_run(octx->ctx->hvx_queue, hvx_mm_batched_12tap, octx, octx->n_hvx);
        return HTP_STATUS_OK;
    }

    return hvx_mm_matmul(octx);
}

int op_matmul(struct htp_ops_context * octx) {
    return op_matmul_impl(octx);
}

static void zero_skipped_dst_rows(
    struct htp_ops_context * octx,
    const struct htp_tensor * ids,
    uint32_t n_ids,
    const struct htp_tensor * dst
);

static size_t htp_mmid_hvx_layout(
    struct htp_mm_hvx_vtcm_layout * layout,
    const struct htp_ops_context * octx,
    const struct htp_tensor * act,
    uint32_t act_nrows,
    bool swiglu
) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const struct htp_tensor * weight = octx->src[0];
    // Routed layouts are independent of kernel_type and share a weight ring
    // across all projections. SwiGLU staging aliases that ring.
    htp_mm_hvx_vtcm_layout_build(layout, kparams->kernel_type, weight->type, act->ne[0], act_nrows, octx->n_hvx,
                                0, weight->nb[1], 0, 0, kparams->n_prefetch, true, false);
    if (swiglu) {
        const size_t stage_bytes = htp_mm_hvx_swiglu_stage_bytes(act->ne[0], act_nrows, octx->n_hvx);
        return layout->off_act + layout->act_bytes + hex_smax(layout->src0_bytes, stage_bytes);
    }
    return layout->total_bytes;
}

static bool htp_mmid_use_hmx(
    const struct htp_ops_context * octx,
    const struct htp_mm_context * mmctx,
    const uint32_t * counts,
    uint32_t act_nrows
) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    if (!kparams->n_hmx) {
        return false;
    }
    if (!kparams->n_prefetch || act_nrows <= 1 || octx->ctx->mdev.count > 1) {
        return true;
    }
    const uint32_t min_rows = htp_mm_moe_hmx_min_live_rows(octx->src[0]->type);
    if (!min_rows || !htp_mm_moe_prefer_hvx(counts, mmctx->n_as, min_rows)) {
        return true;
    }
    // Inter-op VTCM pins can shrink the runtime budget below the host solve.
    struct htp_mm_hvx_vtcm_layout layout;
    return htp_mmid_hvx_layout(&layout, octx, mmctx->act, act_nrows, mmctx->act_up != NULL) > octx->ctx->vtcm_size;
}

static int hvx_mm_matmul_id(
    struct htp_ops_context * octx,
    struct htp_mm_context * mmctx,
    work_queue_func_t hvx_mmid_task_func
) {
    htp_matmul_tensors_preamble;
    const uint32_t src0_row_size_padded = mmctx->src0_row_size_padded;
    const uint32_t act_nrows            = mmctx->act_nrows;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const struct htp_tensor * restrict ids = octx->src[2];
    const struct htp_tensor * restrict act_up = mmctx->act_up;

    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne10 + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_hvx) {
        n_quant_tasks = MIN(total_nb, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
    }
    size_t act_row_size = htp_mm_tiled_act_row_size(src0->type, ne10);

    struct htp_mm_hvx_vtcm_layout L;
    const size_t vtcm_size = htp_mmid_hvx_layout(&L, octx, act, act_nrows, act_up != NULL);

    FARF(HIGH, "matmul-id-%s%s : src0-spad-size %zu act-spad-size %zu bias-spad-size 0 dst-spad-size %zu (%zu)\n", mmctx->type,
         act_up ? "+swiglu" : "", L.src0_bytes, L.act_bytes, L.dst_bytes, vtcm_size);

    FARF(HIGH, "matmul-id-%s : %ux%ux%ux%u * %ux%ux%ux%u (%ux%ux%ux%u) -> %ux%ux%ux%u (0x%p, 0x%p, 0x%p)\n", mmctx->type,
         src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], act->ne[0], act->ne[1], act->ne[2], act->ne[3],
         ids->ne[0], ids->ne[1], ids->ne[2], ids->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], src0->data,
         act->data, dst->data);

    // Make sure the reserved vtcm size is sufficient
    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-id-%s : current VTCM reservation %zu is too small, needed %zu\n", mmctx->type, octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act      = htp_mm_select_q2k_act_buf(
        octx->ctx, src0->type, VTCM_LAYOUT_PTR(uint8_t, base, L.off_act),
        htp_mm_hvx_q2k_act_bytes(act_nrows, mmctx->vtcm_act_stride));
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_bias     = NULL;
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);

    mmctx->vtcm_src0_stride    = src0_row_size_padded;
    mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(ne10);

    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    mmctx->n_quant_rows_per_hvx = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
    mmctx->n_quant_tasks = n_quant_tasks;

    if (act_up) {
        if (act_nrows >= octx->n_hvx) {
            mmctx->swiglu_slots_per_hvx = (mmctx->n_quant_rows_per_hvx >= 2u) ? 2u : 1u;
            work_queue_run(octx->ctx->hvx_queue, hvx_mm_swiglu_quant_row_task, mmctx, n_quant_tasks);
        } else {
            const size_t act_raw_sz = hex_round_up((size_t) mmctx->vtcm_act_raw_stride * act_nrows, 128);
            mmctx->vtcm_act_raw_up  = mmctx->vtcm_act_raw + act_raw_sz;
            hvx_mm_transfer_act_dma(octx, kparams, act,    mmctx->vtcm_act_raw,    mmctx->vtcm_act_raw_stride, 0, act_nrows);
            hvx_mm_transfer_act_dma(octx, kparams, act_up, mmctx->vtcm_act_raw_up, mmctx->vtcm_act_raw_stride, 0, act_nrows);
            work_queue_run(octx->ctx->hvx_queue, hvx_mm_swiglu_vtcm_task, mmctx, octx->n_hvx);
            work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);
        }
    } else {
        hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
        work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);
    }

    if (mmctx->defer_zero_skipped) {
        zero_skipped_dst_rows(octx, ids, ids->ne[0], dst);
    }

    work_queue_run(octx->ctx->hvx_queue, hvx_mmid_task_func, mmctx, octx->n_hvx);

    return HTP_STATUS_OK;
}

static int hmx_mm_op_matmul_id(
    struct htp_ops_context * octx,
    struct htp_mm_context * mmctx,
    uint32_t n_weights
) {
    const uint32_t *                matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows       = mmctx->matrix_rows;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = mmctx->act;
    const int n_as = (int) mmctx->n_as;

    bool mdev_split = (octx->ctx->mdev.count > 1);
    for (uint32_t p = 0; p < n_weights && mdev_split; ++p) {
        const struct htp_tensor * restrict dst = octx->dsts[p];
        mdev_split = htp_tensor_can_row_partition(dst, sizeof(float));
    }
    if (octx->ctx->mdev.count > 1 && !mdev_split && octx->ctx->mdev.idx > 0) {
        return HTP_STATUS_OK;
    }
    uint32_t n_active = 0;
    if (mdev_split) {
        for (uint32_t a = 0; a < (uint32_t) n_as; ++a) {
            if (matrix_row_counts[a] > 0) n_active++;
        }
    }
    const bool expert_split = mdev_split && (n_active >= octx->ctx->mdev.count);

    struct hmx_mmid_pipeline pipeline;
    const int schedule = hmx_mmid_pipeline_select(&pipeline, octx, mmctx, n_weights, kparams->pipeline);
    if (schedule < 0) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const bool scheduled = schedule > 0;

    uint32_t target_dev = 0;
    for (uint32_t cur_a = 0; cur_a < (uint32_t) n_as; ++cur_a) {
        const int32_t cne1 = matrix_row_counts[cur_a];
        if (cne1 == 0) continue;

        const int m_padded = hex_align_up(cne1, HTP_MM_HMX_TILE_N_ROWS);
        int m_start = 0, m_end = m_padded;
        if (expert_split) {
            const bool my_expert = (target_dev == octx->ctx->mdev.idx);
            if (++target_dev == octx->ctx->mdev.count) {
                target_dev = 0;
            }
            if (!my_expert) continue;
        } else if (mdev_split) {
            const bool can_split = (uint32_t) cne1 >= octx->ctx->mdev.count;
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition((uint32_t) m_padded, can_split ? 1 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            m_start = (int) range.start;
            m_end   = (int) (range.start + range.count);
        }
        if (m_start >= m_end) continue;

        if (scheduled && n_weights > 1) {
            // Reuse gathered/converted FP16 activation tiles in VTCM across all weights
            // (e.g. MoE gate + up) for each M-block, avoiding redundant DDR gathers & FP16 conversion.
            for (int mr = m_start; mr < m_end;) {
                const int m_rows = MIN(pipeline.m_chunk, m_end - mr);
                bool gathered = false;
                for (uint32_t p = 0; p < n_weights; ++p) {
                    const struct htp_tensor * restrict src_w = htp_mm_nx_weight_tensor(octx, mmctx, p);
                    const struct htp_tensor * restrict dst   = octx->dsts[p];
                    if (!src_w || !dst) continue;

                    const int n = (int) src_w->ne[1];
                    const int weight_stride = (int) src_w->nb[1];
                    const dma_addr_t weight = htp_mm_expert_base(mmctx, p, src_w, cur_a, src_w->nb[2]);
                    for (int nc = 0; nc < n;) {
                        const int n_cols = MIN(pipeline.n_chunk, n - nc);
                        const struct hmx_mmid_chunk chunk = {
                            .weight        = weight + (size_t) nc * weight_stride,
                            .dst           = (float *) dst->data + nc,
                            .dst_nb1       = dst->nb[1],
                            .dst_nb2       = dst->nb[2],
                            .expert        = (int) cur_a,
                            .expert_rows   = cne1,
                            .m_start       = mr,
                            .m_rows        = m_rows,
                            .n_cols        = n_cols,
                            .first_n_chunk = !gathered,
                        };
                        gathered = true;
                        if (!hmx_mmid_pipeline_submit(&pipeline, &chunk)) {
                            FARF(ERROR, "HMX routed matmul failed for expert %u weight %u\n", cur_a, p);
                            hmx_mmid_pipeline_abort(octx->ctx);
                            return HTP_STATUS_NO_SUPPORT;
                        }
                        nc += n_cols;
                    }
                }
                mr += m_rows;
            }
        } else {
            for (uint32_t p = 0; p < n_weights; ++p) {
                const struct htp_tensor * restrict src_w = htp_mm_nx_weight_tensor(octx, mmctx, p);
                const struct htp_tensor * restrict dst   = octx->dsts[p];
                if (!src_w || !dst) continue;

                const struct htp_tensor * restrict act_up = mmctx->act_up;
                int ret = hmx_mm_id_2d_f32(octx->ctx, octx->ctx->dma[0], (float*) dst->data, (float*) act->data,
                                           act_up ? (const float*) act_up->data : NULL,
                                           htp_mm_expert_base(mmctx, p, src_w, cur_a, src_w->nb[2]),
                                           cne1, src_w->ne[0], src_w->ne[1],
                                           act->ne[0],
                                           act->ne[1],
                                           act->nb[1], act->nb[2],
                                           act_up ? act_up->nb[1] : 0, act_up ? act_up->nb[2] : 0,
                                           dst->nb[1], dst->nb[2],
                                           (int) src_w->nb[1], (int) src_w->type,
                                           kparams->tile_size, kparams->aligned_tile_size,
                                           matrix_rows, cur_a, mmctx->mapping_stride,
                                           m_start, m_end, (int) octx->n_hvx, scheduled ? &pipeline : NULL,
                                           (src_w->flags & HTP_TENSOR_Q3K_COMPACT) != 0);
                if (ret != 0) {
                    FARF(ERROR, "HMX routed matmul failed for expert %u weight %u, error %d\n", cur_a, p, ret);
                    if (scheduled) {
                        hmx_mmid_pipeline_abort(octx->ctx);
                    }
                    return HTP_STATUS_NO_SUPPORT;
                }
            }
        }
    }

    if (scheduled && !hmx_mmid_pipeline_finish(&pipeline)) {
        hmx_mmid_pipeline_abort(octx->ctx);
        return HTP_STATUS_NO_SUPPORT;
    }

    return HTP_STATUS_OK;
}

static int hvx_mm_matmul_id_nx(
    struct htp_ops_context * octx,
    struct htp_mm_context * mmctx,
    work_queue_func_t hvx_mmid_task_func
) {
    const uint32_t src0_row_size_padded = mmctx->src0_row_size_padded;
    const uint32_t act_nrows            = mmctx->act_nrows;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = mmctx->act;
    const struct htp_tensor * restrict ids  = mmctx->ids ? mmctx->ids : octx->src[n_weights + 1];

    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (act->ne[0] + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_hvx) {
        n_quant_tasks = MIN(total_nb, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
    }
    size_t act_row_size = htp_mm_tiled_act_row_size(src0->type, act->ne[0]);

    struct htp_mm_hvx_vtcm_layout L;
    const size_t vtcm_size = htp_mmid_hvx_layout(&L, octx, act, act_nrows, false);

    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-id-nx: current VTCM reservation %zu is too small, needed %zu\n",
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act      = htp_mm_select_q2k_act_buf(
        octx->ctx, src0->type, VTCM_LAYOUT_PTR(uint8_t, base, L.off_act),
        htp_mm_hvx_q2k_act_bytes(act_nrows, mmctx->vtcm_act_stride));
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);

    mmctx->vtcm_src0_stride    = 0;
    mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(act->ne[0]);

    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    FARF(HIGH, "matmul-id-nx: src0 %d:%d:%d type %s nrows %u, act %d:%d:%d nrows %u, vtcm %zu/%zu, nhvx %d\n",
         src0->ne[0], src0->ne[1], src0->ne[2], mmctx->type, src0->ne[1],
         act->ne[0], act->ne[1], act->ne[2], act_nrows,
         L.total_bytes, octx->ctx->vtcm_size, octx->n_hvx);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);

    mmctx->n_quant_rows_per_hvx    = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
    mmctx->n_quant_tasks           = n_quant_tasks;
    work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);

    work_queue_run(octx->ctx->hvx_queue, hvx_mmid_task_func, mmctx, octx->n_hvx);

    return HTP_STATUS_OK;
}

static __attribute__((noinline)) uint32_t scan_expert_ids_n(
    const struct htp_tensor * ids,
    const uint32_t n_ids,
    uint32_t n_as,
    uint32_t * counts,
    struct mmid_row_mapping * matrix_rows,
    uint32_t mapping_stride
) {
    const size_t ids_nb1 = ids->nb[1];
    const uint8_t * ids_data = (const uint8_t *) ids->data;
    uint32_t n_skipped = 0;

    for (uint32_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
        const int32_t * row_ptr = (const int32_t *) (ids_data + iid1 * ids_nb1);
        for (uint32_t id = 0; id < n_ids; ++id) {
            const int32_t i02 = row_ptr[id];
            if (i02 < 0) {
                n_skipped++;
                continue;
            }
            assert(i02 >= 0 && i02 < (int32_t) n_as);

            if (matrix_rows) {
                matrix_rows[i02 * mapping_stride + counts[i02]] = (struct mmid_row_mapping) { id, iid1 };
            }
            counts[i02] += 1;
        }
    }
    return n_skipped;
}

static __attribute__((noinline)) uint32_t scan_expert_ids(
    const struct htp_tensor * ids,
    uint32_t n_ids,
    uint32_t n_as,
    uint32_t * counts,
    struct mmid_row_mapping * matrix_rows,
    uint32_t mapping_stride
) {
    const size_t ids_nb0 = ids->nb[0];

    if (ids_nb0 == 4) {
        switch (n_ids) {
            case 16: return scan_expert_ids_n(ids, 16,    n_as, counts, matrix_rows, mapping_stride);
            case 10: return scan_expert_ids_n(ids, 10,    n_as, counts, matrix_rows, mapping_stride);
            case 8:  return scan_expert_ids_n(ids, 8,     n_as, counts, matrix_rows, mapping_stride);
            case 4:  return scan_expert_ids_n(ids, 4,     n_as, counts, matrix_rows, mapping_stride);
            case 2:  return scan_expert_ids_n(ids, 2,     n_as, counts, matrix_rows, mapping_stride);
            default: return scan_expert_ids_n(ids, n_ids, n_as, counts, matrix_rows, mapping_stride);
        }
    } else {
        // Strided fallback
        const size_t ids_nb1 = ids->nb[1];
        const uint8_t * ids_data = (const uint8_t *) ids->data;
        uint32_t n_skipped = 0;
        for (uint32_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            const int32_t * row_ptr = (const int32_t *) (ids_data + iid1 * ids_nb1);
            for (uint32_t id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const uint8_t *) row_ptr + id * ids_nb0);
                if (i02 < 0) {
                    n_skipped++;
                    continue;
                }
                assert(i02 >= 0 && i02 < (int32_t) n_as);

                if (matrix_rows) {
                    matrix_rows[i02 * mapping_stride + counts[i02]] = (struct mmid_row_mapping) { id, iid1 };
                }
                counts[i02] += 1;
            }
        }
        return n_skipped;
    }
}

static __attribute__((noinline)) uint32_t count_skipped_ids_single(const struct htp_tensor * ids, uint32_t n_ids) {
    const uint8_t * ids_data = (const uint8_t *) ids->data;
    const size_t ids_nb0 = ids->nb[0];
    uint32_t n_skipped = 0;
    for (uint32_t id = 0; id < n_ids; ++id) {
        const int32_t i02 = *(const int32_t *) (ids_data + id * ids_nb0);
        if (i02 < 0) {
            n_skipped++;
        }
    }
    return n_skipped;
}

// Zero rows for skipped slots (ids < 0). Matmuls only write rows that an expert owns.
static void zero_skipped_dst_rows(
    struct htp_ops_context * octx,
    const struct htp_tensor * ids,
    uint32_t n_ids,
    const struct htp_tensor * dst
) {
    const uint32_t elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    uint32_t col_start = 0;
    uint32_t col_count = dst->ne[0];

    if (octx->ctx->mdev.count > 1) {
        const bool can_split = htp_tensor_can_row_partition(dst, elem_size);
        const uint32_t chunk_elems = (dst->type == HTP_TYPE_F16) ? 64 : 32;
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            dst->ne[0], can_split ? chunk_elems : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        col_start = range.start;
        col_count = range.count;
    }

    if (col_count == 0) {
        return;
    }

    const uint8_t * ids_data = (const uint8_t *) ids->data;
    const size_t ids_nb0 = ids->nb[0];
    const size_t ids_nb1 = ids->nb[1];
    const size_t dst_nb1 = dst->nb[1];
    const size_t dst_nb2 = dst->nb[2];
    const uint32_t col_offset_bytes = col_start * elem_size;

    for (uint32_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
        const uint8_t * ids_row = ids_data + iid1 * ids_nb1;
        uint8_t * dst_row_group = (uint8_t *) dst->data + iid1 * dst_nb2 + col_offset_bytes;
        for (uint32_t id = 0; id < n_ids; ++id) {
            const int32_t i02 = *(const int32_t *) (ids_row + id * ids_nb0);
            if (i02 < 0) {
                hvx_splat_u(dst_row_group + id * dst_nb1, Q6_V_vzero(), col_count, elem_size);
            }
        }
    }
}

static int htp_mmid_prepare_mapping(
    struct htp_ops_context * octx,
    const struct htp_tensor * ids,
    uint32_t n_ids,
    uint32_t n_as,
    uint32_t act_nrows,
    uint8_t ** out_mapping_buf,
    uint32_t ** out_matrix_row_counts,
    struct mmid_row_mapping ** out_matrix_rows,
    uint32_t * out_mapping_stride,
    uint32_t * out_n_skipped
) {
    uint8_t  * mapping_buf       = octx->ctx->ddr_spad_base;
    uint32_t   mapping_stride    = 1;
    uint32_t * matrix_row_counts = (uint32_t *) mapping_buf;
    struct mmid_row_mapping * matrix_rows = NULL;
    uint32_t n_skipped = 0;

    if (act_nrows > 1) {
        const size_t matrix_row_counts_size = n_as * sizeof(uint32_t);
        assert(octx->ctx->ddr_spad_size >= matrix_row_counts_size);

        hex_l2fetch_block((const void *) ids->data, ids->ne[1] * ids->nb[1]);

        hvx_splat_u(matrix_row_counts, Q6_V_vzero(), n_as, sizeof(uint32_t));
        n_skipped = scan_expert_ids(ids, n_ids, n_as, matrix_row_counts, NULL, 0);

        uint32_t max_count = hvx_reduce_max_i32((const uint8_t *) matrix_row_counts, n_as);
        mapping_stride = max_count > 0 ? max_count : 1;

        size_t matrix_row_map_size  = n_as * mapping_stride * sizeof(struct mmid_row_mapping);
        const size_t total_map_size = matrix_row_counts_size + matrix_row_map_size;

        if (total_map_size > octx->ctx->ddr_spad_size) {
            mapping_buf = memalign(128, total_map_size);
            if (!mapping_buf) {
                return HTP_STATUS_INTERNAL_ERR;
            }
        }

        matrix_row_counts = (uint32_t *) mapping_buf;
        matrix_rows       = (struct mmid_row_mapping *) (mapping_buf + matrix_row_counts_size);

        hvx_splat_u(matrix_row_counts, Q6_V_vzero(), n_as, sizeof(uint32_t));
        scan_expert_ids(ids, n_ids, n_as, matrix_row_counts, matrix_rows, mapping_stride);
    } else {
        n_skipped = count_skipped_ids_single(ids, n_ids);
    }

    *out_mapping_buf       = mapping_buf;
    *out_matrix_row_counts = matrix_row_counts;
    *out_matrix_rows       = matrix_rows;
    *out_mapping_stride    = mapping_stride;
    *out_n_skipped         = n_skipped;

    return HTP_STATUS_OK;
}

static int op_matmul_id_impl(struct htp_ops_context * octx, bool slab) {
    htp_matmul_tensors_preamble;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;

    const int status = htp_mm_init_context(octx, kparams);
    if (status != HTP_STATUS_OK) {
        return status;
    }

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    mmctx->octx = octx;
    mmctx->act = act;

    const struct htp_tensor * restrict ids = octx->src[2];
    const struct htp_tensor * restrict act_up = NULL;
    struct htp_tensor act_up_coloc;
    const bool swiglu_mmid       = octx->op_params[15] == HTP_MM_VARIANT_SWIGLU_MMID;
    const bool swiglu_mmid_coloc = (octx->op == HTP_OP_MUL_MAT_ID_SLAB_N &&
                                    octx->op_params[15] == HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED);
    if (swiglu_mmid) {
        if (slab && octx->op != HTP_OP_MUL_MAT_ID_SLAB &&
            octx->op != HTP_OP_MUL_MAT_ID_SLAB_N && octx->op != HTP_OP_MUL_MAT_ID_CHUNKS) {
            return HTP_STATUS_NO_SUPPORT;
        }
        act_up = octx->src[3];
        if (!act_up || act->type != HTP_TYPE_F32 || act_up->type != HTP_TYPE_F32 ||
            act_up->ne[0] != act->ne[0] || act_up->ne[1] != act->ne[1] ||
            act_up->ne[2] != act->ne[2] || act_up->ne[3] != act->ne[3] ||
            htp_tensor_is_extended(act_up)) {
            return HTP_STATUS_NO_SUPPORT;
        }
        mmctx->act_up = act_up;
    } else if (swiglu_mmid_coloc) {
        if (!slab || kparams->slab_n_weights < 2u || kparams->slab_n_weights > 8u ||
            kparams->slab_n_weights + 2u > HTP_OP_MAX_INPUTS) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        if (!act || act->type != HTP_TYPE_F32 || act->ne[3] != 1u || htp_tensor_is_extended(act)) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (octx->op_params[6] != 0 && octx->op_params[6] != 1) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        const int64_t up_delta = htp_mm_unpack_i64_params(octx->op_params, 4u);
        uint64_t up_va = 0u;
        if (!htp_mm_apply_va32_delta(act->data, up_delta, &up_va)) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        if (act->size == 0u || up_va > (uint64_t) UINT32_MAX - (uint64_t) act->size) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        act_up_coloc = *act;
        act_up_coloc.data = up_va;
        if (octx->op_params[6] == 1) {
            const uint64_t vtcm_base = (uintptr_t) octx->ctx->vtcm_base;
            const uint64_t vtcm_lo   = vtcm_base + octx->ctx->vtcm_size;
            const uint64_t vtcm_hi   = vtcm_base + octx->ctx->vtcm_total_size;
            if (!vtcm_base || (up_va & 127u) != 0u || up_va < vtcm_lo ||
                up_va >= vtcm_hi || act->size > vtcm_hi - up_va) {
                return HTP_STATUS_INVAL_PARAMS;
            }
            act_up_coloc.flags |= HTP_TENSOR_VTCM_PINNED;
        } else {
            act_up_coloc.flags &= ~HTP_TENSOR_VTCM_PINNED;
        }
        act_up = &act_up_coloc;
        mmctx->act_up = act_up;
    } else if (octx->op_params[15] != HTP_MM_VARIANT_NONE) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (htp_tensor_is_extended(ids) || htp_tensor_is_extended(act) || htp_tensor_is_extended(dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (slab) {
        const uint32_t n_weights = kparams->slab_n_weights;
        if (octx->op == HTP_OP_MUL_MAT_ID_REGISTRY || octx->op == HTP_OP_MUL_MAT_ID_CHUNKS) {
            if (octx->ctx->slab_table_n != kparams->slab_n_slots) {
                htp_mm_slab_table_release(octx);
                return HTP_STATUS_INVAL_PARAMS;
            }
            mmctx->slab_table[0] = octx->ctx->slab_table[0];
            mmctx->slab_table[1] = NULL;
            mmctx->n_as          = (uint32_t) kparams->slab_n_slots;
        } else if (n_weights > 0) {
            const uint32_t extra_base = swiglu_mmid ? 4u : 3u;
            if (extra_base + (n_weights - 1u) > HTP_OP_MAX_INPUTS) {
                htp_mm_slab_table_release(octx);
                return HTP_STATUS_INVAL_PARAMS;
            }
            const struct htp_tensor * extra[8] = {0};
            for (uint32_t i = 0; i + 1 < n_weights; ++i) {
                extra[i] = octx->src[extra_base + i];
            }
            const int st = htp_mm_slab_table_publish_n(octx, kparams, src0, extra, mmctx);
            if (st != HTP_STATUS_OK) {
                htp_mm_slab_table_release(octx);
                return st;
            }
            if (kparams->slab_n_local0_1) {
                for (uint32_t r = 0; r < ids->ne[1]; ++r) {
                    for (uint32_t i = 0; i < ids->ne[0]; ++i) {
                        const int32_t slot = *(const int32_t *) ((const uint8_t *) ids->data +
                                r * (size_t) ids->nb[1] + i * (size_t) ids->nb[0]);
                        if (slot >= 0 && !htp_mm_slab_chunk_slot_valid(mmctx, 0, (uint32_t) slot)) {
                            htp_mm_slab_release_ctx(octx, mmctx);
                            return HTP_STATUS_INVAL_PARAMS;
                        }
                    }
                }
            }
        } else {
            const struct htp_tensor * slab_extra = swiglu_mmid ? octx->src[4] : octx->src[3];
            const int st = htp_mm_slab_table_publish(octx, kparams, src0, slab_extra, mmctx);
            if (st != HTP_STATUS_OK) {
                htp_mm_slab_table_release(octx);
                return st;
            }
        }
    } else {
        mmctx->n_as = ne02;
    }

    const size_t src0_row_size = nb01;
    const size_t dst_row_size  = nb1;

    const size_t src0_row_size_padded = hex_round_up(src0_row_size, 128);

    const uint32_t src0_nrows = ne01;  // per expert
    const uint32_t act_nrows  = ne11 * ne12 * ne13;

    // row groups
    const int n_ids = ids->ne[0];  // n_expert_used
    const int n_as  = slab ? (int) kparams->slab_n_slots : (int) ne02;

    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    uint8_t  * mapping_buf       = NULL;
    uint32_t * matrix_row_counts = NULL;
    struct mmid_row_mapping * matrix_rows = NULL;
    uint32_t   mapping_stride    = 1;
    uint32_t   n_skipped         = 0;

    int map_status = htp_mmid_prepare_mapping(octx, ids, n_ids, n_as, act_nrows,
                                              &mapping_buf, &matrix_row_counts, &matrix_rows,
                                              &mapping_stride, &n_skipped);
    if (map_status != HTP_STATUS_OK) {
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        if (slab) {
            htp_mm_slab_release_ctx(octx, mmctx);
        }
        return map_status;
    }

    const bool all_skipped = (n_skipped == (uint32_t) n_ids * ids->ne[1]);
    const bool use_hmx = !all_skipped && htp_mmid_use_hmx(octx, mmctx, matrix_row_counts, act_nrows);
    if (n_skipped > 0 && octx->op_params[0] == 0) {
        if (!all_skipped && !use_hmx && act_up != NULL && octx->ctx->mdev.count <= 1) {
            // Defer zeroing until after gate/up are staged & quantized into VTCM
            // so dst overlapping gate/up on single-device HVX (mdev.count == 0 or 1) is safe.
            mmctx->defer_zero_skipped = true;
        } else {
            zero_skipped_dst_rows(octx, ids, n_ids, dst);
        }
    }
    if (all_skipped) {
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        if (mapping_buf && mapping_buf != octx->ctx->ddr_spad_base) {
            free(mapping_buf);
        }
        if (slab) {
            htp_mm_slab_release_ctx(octx, mmctx);
        }
        return HTP_STATUS_OK;
    }

    mmctx->matrix_row_counts    = matrix_row_counts;
    mmctx->matrix_rows          = matrix_rows;
    mmctx->mapping_stride       = mapping_stride;
    mmctx->mm_div_ne11          = kparams->div_ne1;
    mmctx->src0_row_size_padded = src0_row_size_padded;
    mmctx->act_nrows            = act_nrows;
    mmctx->cur_m_start          = 0;
    mmctx->cur_m_rows           = act_nrows;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    int s;
    if (use_hmx) {
        s = hmx_mm_op_matmul_id(octx, mmctx, 1);
    } else {
        uint32_t src0_row_start = 0;
        uint32_t src0_row_end   = src0_nrows;
        if (octx->ctx->mdev.count > 1) {
            const bool can_split = htp_tensor_can_row_partition(dst, sizeof(float));
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, can_split ? 32 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            src0_row_start = range.start;
            src0_row_end   = range.start + range.count;
        }

        if (src0_row_start >= src0_row_end) {
            s = HTP_STATUS_OK;
            goto cleanup;
        }

        const uint32_t nrows = src0_row_end - src0_row_start;
        mmctx->src0_row_start = src0_row_start;
        mmctx->src0_row_end   = src0_row_end;

        mmctx->src0_nrows_per_hvx = fastdiv(nrows + octx->n_hvx - 1, &octx->n_hvx_div);
        mmctx->src0_nrows_per_hvx = hex_round_up(mmctx->src0_nrows_per_hvx, 32);

        if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type) == 0) {
            s = hvx_mm_matmul_id(octx, mmctx, act_nrows > 1 ? hvx_mm_id_tiled : hvx_mv_id_tiled);
        } else {
            s = HTP_STATUS_NO_SUPPORT;
        }
    }

cleanup:
    if (mapping_buf != octx->ctx->ddr_spad_base) {
        free(mapping_buf);
    }
    if (slab) {
        htp_mm_slab_release_ctx(octx, mmctx);
    }

    return s;
}

int op_matmul_id(struct htp_ops_context * octx) {
    return op_matmul_id_impl(octx, false);
}

int op_matmul_id_slab(struct htp_ops_context * octx) {
    return op_matmul_id_impl(octx, true);
}

int op_matmul_id_slab_n(struct htp_ops_context * octx) {
    return op_matmul_id_impl(octx, true);
}

// The small I32 route tensor stores (fd, byte offset) pairs.
// Legacy baseless-direct supports up to 8 verify rows (flags == 0);
// shared zero-copy prefill sets HTP_CHUNK_ROUTES_FLAG_WIDE to route any M (1..1024+).
static bool chunk_routes_fit(const struct htp_tensor * ids, uint32_t n_slots, uint32_t bank_slots, uint32_t flags) {
    if (!ids || ids->ne[1] == 0) return false;
    if (flags & HTP_CHUNK_ROUTES_FLAG_WIDE) {
        return n_slots > 0 && n_slots <= HTP_SLAB_TABLE_MAX;
    }
    return ids->ne[1] <= 8 &&
           (bank_slots <= n_slots || ids->ne[0] <= n_slots / ids->ne[1]);
}

int op_matmul_id_chunks(struct htp_ops_context * octx) {
    const struct htp_tensor * ids = octx->src[2];
    if (!ids || !octx->src[0]) return HTP_STATUS_INVAL_PARAMS;
    const bool swiglu_mmid = (octx->op_params[15] == HTP_MM_VARIANT_SWIGLU_MMID);
    const struct htp_tensor * routes = swiglu_mmid ? octx->src[4] : octx->src[3];
    const struct htp_mm_kernel_params * kp = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n = kp->slab_n_slots;
    const uint32_t flags = kp->slab_n_local0;
    if (!chunk_routes_fit(ids, n, octx->src[0]->ne[2], flags)) {
        if (flags & HTP_CHUNK_ROUTES_FLAG_WIDE) return HTP_STATUS_INVAL_PARAMS;
        return op_matmul_id_impl(octx, false);
    }
    struct htp_context * ctx = octx->ctx;
    const int st = htp_fill_chunk_routes(ctx, 0, octx->src[0], ids, routes, n);
    if (st != HTP_STATUS_OK) return st;
    ctx->slab_table_n = n;
    const int status = op_matmul_id_impl(octx, true);
    htp_mm_slab_table_release(octx);
    return status;
}

int op_matmul_id_registry(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    struct htp_context * ctx = octx->ctx;
    const uint32_t rid = kparams->slab_n_local0;
    if (!ctx || rid == 0 || kparams->slab_n_slots == 0 || kparams->slab_n_slots > HTP_SLAB_TABLE_MAX) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    uint32_t reg_epoch = 0;
    if (htp_registry_begin_op(ctx, rid, &reg_epoch) != 0) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const int st = htp_registry_fill_table(ctx, rid, (int32_t) kparams->slab_n_local0_1,
            kparams->slab_n_slots, ctx->slab_table[0]);
    if (st != 0) {
        htp_mm_slab_table_release(octx);
        htp_registry_end_op(ctx, rid);
        return HTP_STATUS_INVAL_PARAMS;
    }
    ctx->slab_table_n = kparams->slab_n_slots;
    ctx->slab_pub_count++;
    ctx->slab_last_n_slots = kparams->slab_n_slots;
    ctx->slab_last_n_weights = 0;
    ctx->slab_last_base0 = ctx->slab_table[0][0].base;
    const int rc = op_matmul_id_impl(octx, true);
    if (rc != HTP_STATUS_OK) {
        htp_mm_slab_table_release(octx);
    }
    htp_registry_end_op(ctx, rid);
    return rc;
}

int op_matmul_id_nx(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;

    const int status = htp_mm_init_context(octx, kparams);
    if (status != HTP_STATUS_OK) {
        return status;
    }

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    mmctx->octx = octx;
    const bool colocated = (octx->op == HTP_OP_MUL_MAT_ID_SLAB_NX &&
                            octx->op_params[15] == HTP_MM_VARIANT_SLAB_NX_COLOCATED);
    if (!colocated && octx->op_params[15] != HTP_MM_VARIANT_NONE) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t n_weights = kparams->n_weights;
    if (n_weights == 0 || n_weights > HTP_OP_MAX_OUTPUTS || n_weights + 1 >= HTP_OP_MAX_INPUTS) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (colocated && (n_weights != 2u || kparams->slab_n_slots == 0u ||
                      kparams->slab_n_weights < 2u || kparams->slab_n_weights > 8u ||
                      kparams->slab_n_weights + 2u > HTP_OP_MAX_INPUTS)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = colocated ? octx->src[1] : octx->src[n_weights];
    const struct htp_tensor * restrict ids  = colocated ? octx->src[2] : octx->src[n_weights + 1];
    if (!src0 || !act || !ids) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (htp_tensor_is_extended(ids) || htp_tensor_is_extended(act)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    for (uint32_t p = 0; p < n_weights; p++) {
        if (htp_tensor_is_extended(octx->dsts[p])) {
            return HTP_STATUS_NO_SUPPORT;
        }
        mmctx->nx_src_w[p] = colocated ? src0 : octx->src[p];
    }

    mmctx->act = act;
    mmctx->ids = ids;

    const bool chunks = octx->op == HTP_OP_MUL_MAT_ID_CHUNKS_NX;
    const uint32_t chunk_flags = chunks ? kparams->slab_n_local0 : 0u;
    const bool wide_chunks = chunks && ((chunk_flags & HTP_CHUNK_ROUTES_FLAG_WIDE) != 0u);
    const bool slab = kparams->slab_n_slots > 0 &&
                      (!chunks || chunk_routes_fit(ids, kparams->slab_n_slots, src0->ne[2], chunk_flags));
    if (wide_chunks && !slab) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (chunks && slab) {
        if (n_weights != 2) return HTP_STATUS_INVAL_PARAMS;
        for (uint32_t w = 0; w < n_weights; ++w) {
            const int st = htp_fill_chunk_routes(octx->ctx, w, octx->src[w], ids,
                                                 octx->src[n_weights + 2 + w], kparams->slab_n_slots);
            if (st != HTP_STATUS_OK) {
                htp_mm_slab_table_release(octx);
                return st;
            }
            mmctx->slab_table[w] = octx->ctx->slab_table[w];
        }
        mmctx->n_as = kparams->slab_n_slots;
        octx->ctx->slab_table_n = kparams->slab_n_slots;
    } else if (colocated) {
        const int st = htp_mm_slab_table_publish_nx_colocated(octx, kparams, src0, ids, mmctx);
        if (st != HTP_STATUS_OK) {
            return st;
        }
    } else if (slab) {
        const int st = htp_mm_slab_table_publish_nx(
            octx, kparams,
            octx->src[0], octx->src[n_weights + 2],
            octx->src[1], octx->src[n_weights + 3],
            mmctx);
        if (st != HTP_STATUS_OK) {
            return st;
        }
    } else {
        mmctx->n_as = src0->ne[2];
    }

    const size_t src0_row_size = src0->nb[1];
    const size_t src0_row_size_padded = hex_round_up(src0_row_size, 128);

    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];

    const int n_ids = ids->ne[0];
    const int n_as  = slab ? (int) kparams->slab_n_slots : (int) src0->ne[2];

    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    uint8_t  * mapping_buf       = NULL;
    uint32_t * matrix_row_counts = NULL;
    struct mmid_row_mapping * matrix_rows = NULL;
    uint32_t   mapping_stride    = 1;
    uint32_t   n_skipped         = 0;

    int map_status = htp_mmid_prepare_mapping(octx, ids, n_ids, n_as, act_nrows,
                                              &mapping_buf, &matrix_row_counts, &matrix_rows,
                                              &mapping_stride, &n_skipped);
    if (map_status != HTP_STATUS_OK) {
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        if (slab) {
            htp_mm_slab_release_ctx(octx, mmctx);
        }
        return map_status;
    }

    if (n_skipped > 0 && octx->op_params[0] == 0) {
        for (uint32_t p = 0; p < n_weights; ++p) {
            const struct htp_tensor * restrict d = octx->dsts[p];
            if (d) {
                zero_skipped_dst_rows(octx, ids, n_ids, d);
            }
        }
    }
    if (n_skipped == (uint32_t) n_ids * ids->ne[1]) {
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        if (mapping_buf && mapping_buf != octx->ctx->ddr_spad_base) {
            free(mapping_buf);
        }
        if (slab) {
            htp_mm_slab_release_ctx(octx, mmctx);
        }
        return HTP_STATUS_OK;
    }

    mmctx->matrix_row_counts    = matrix_row_counts;
    mmctx->matrix_rows          = matrix_rows;
    mmctx->mapping_stride       = mapping_stride;
    mmctx->mm_div_ne11          = kparams->div_ne1;
    mmctx->src0_row_size_padded = src0_row_size_padded;
    mmctx->act_nrows            = act_nrows;
    mmctx->cur_m_start          = 0;
    mmctx->cur_m_rows           = act_nrows;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    int s;
    if (htp_mmid_use_hmx(octx, mmctx, matrix_row_counts, act_nrows)) {
        s = hmx_mm_op_matmul_id(octx, mmctx, n_weights);
    } else {
        if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type) == 0) {
            s = hvx_mm_matmul_id_nx(octx, mmctx, act_nrows > 1 ? hvx_mm_id_nx_tiled : hvx_mv_id_nx_tiled);
        } else {
            s = HTP_STATUS_NO_SUPPORT;
        }
    }

    if (mapping_buf != octx->ctx->ddr_spad_base) {
        free(mapping_buf);
    }
    if (slab) {
        htp_mm_slab_release_ctx(octx, mmctx);
    }

    return s;
}
static int op_matmul_nx_impl(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const int status = htp_mm_init_context(octx, kparams);
    if (status != HTP_STATUS_OK) {
        return status;
    }

    if (kparams->n_hmx) {
        const int32_t variant = octx->op_params[15];
        if (variant == HTP_MM_VARIANT_FFN_SWIGLU || variant == HTP_MM_VARIANT_FFN_SWIGLU_SGATE) {
            return hmx_mm_ffn_swiglu_2d_f32(octx, kparams);
        }
        if (variant == HTP_MM_VARIANT_NX_SWIGLU) {
            return hmx_mm_nx_swiglu_2d_f32(octx, kparams);
        }
        return hmx_mm_nx_2d_f32(octx, kparams);
    }

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const uint32_t n_weights = kparams->n_weights;

    const struct htp_tensor * restrict src0 = octx->src[0]; // first weight
    const struct htp_tensor * restrict act  = octx->src[n_weights]; // activation x

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx = octx;
    mmctx->act  = act;

    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];
    mmctx->act_nrows   = act_nrows;
    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    const size_t src0_row_size = src0->nb[1];

    if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type) != 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (act->ne[0] + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_hvx) {
        n_quant_tasks = MIN(total_nb, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
    }

    const size_t act_row_size = htp_mm_tiled_act_row_size(src0->type, act->ne[0]);

    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build(&L, kparams->kernel_type, src0->type, act->ne[0], act_nrows, octx->n_hvx,
                                 0, src0_row_size, act_row_size, 0, kparams->n_prefetch, false, true);

    const size_t vtcm_size = L.total_bytes;

    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-nx: current VTCM reservation %zu is too small, needed %zu\n",
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act      = htp_mm_select_q2k_act_buf(
        octx->ctx, src0->type, VTCM_LAYOUT_PTR(uint8_t, base, L.off_act),
        htp_mm_hvx_q2k_act_bytes(act_nrows, mmctx->vtcm_act_stride));
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);

    mmctx->vtcm_src0_stride    = 0;
    mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(act->ne[0]);

    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);

    mmctx->n_quant_rows_per_hvx = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
    mmctx->n_quant_tasks = n_quant_tasks;
    work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);

    work_queue_run(octx->ctx->hvx_queue, hvx_mm_nx_2d_tiled, mmctx, octx->n_hvx);

    return HTP_STATUS_OK;
}

int op_matmul_nx(struct htp_ops_context * octx) {
    return op_matmul_nx_impl(octx);
}
