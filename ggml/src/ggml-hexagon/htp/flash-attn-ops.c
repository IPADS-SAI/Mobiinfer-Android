#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <assert.h>
#include <HAP_compute_res.h>
#include <HAP_farf.h>
#include <math.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "dma-queue.h"
#include "hex-fastdiv.h"
#include "htp-trace.h"
#include "hmx-queue.h"
#include "hmx-utils.h"
#include "hvx-utils.h"
#include "hvx-dump.h"
#include "hvx-copy.h"
#include "hvx-reduce.h"
#include "hvx-log.h"
#include "hvx-sigmoid.h"
#include "hvx-flash-attn.h"
#include "htp-vtcm.h"
#include "work-queue.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hvx-quant.h"
#include "hvx-turboquant.h"

#include "flash-attn-ops.h"
#include "hvx-fa-kernels.h"
#include "hmx-fa-kernels.h"

// Must be multiple of 32
#define FLASH_ATTN_BLOCK_SIZE (32 * 2)

#define FA_HVX_MAX_PARTIALS (HTP_MAX_NHVX * 2u)

struct hvx_fa_partial {
    float    M_val[FA_HVX_G_MAX];
    float    S_val[FA_HVX_G_MAX];
    uint32_t grp;
    uint32_t g_count;
};

struct hvx_fa_split_group {
    uint32_t grp;
    uint32_t kv_head;
    uint32_t g_start;
    uint32_t g_count;
    uint8_t  n_parts;
    uint8_t  slots[HTP_MAX_NHVX];
};

struct hvx_fa_merge_row {
    uint16_t split_grp_idx;
    uint16_t local_g;
};

// Large scratch lives in ctx->ddr_spad to keep stack usage low.
// Ops can run on the dspqueue callback thread, which has a small stack.
struct hvx_fa_ddr_spad {
    __fp16                    slopes[512];
    uint16_t                  active_blocks[FA_MAX_KV_BLOCKS];
    uint16_t                  thread_active_blocks[HTP_MAX_NHVX][FA_MAX_KV_BLOCKS] __attribute__((aligned(128)));
    struct hvx_fa_partial     partials[FA_HVX_MAX_PARTIALS];
    struct hvx_fa_split_group split_groups[HTP_MAX_NHVX];
    struct hvx_fa_merge_row   merge_rows[HTP_MAX_NHVX * FA_HVX_G_MAX];
    HVX_Vector                qk_scr[HTP_MAX_NHVX][64] __attribute__((aligned(128)));
    HVX_Vector                p_buf[HTP_MAX_NHVX][FA_HVX_G_MAX] __attribute__((aligned(128)));
};

_Static_assert((FA_HVX_G_MAX % 4u) == 0u,
               "FA_HVX_G_MAX must be a multiple of 4 for batched 4-head QK");
_Static_assert(sizeof(struct hvx_fa_ddr_spad) <= HTP_DDR_SPAD_SIZE,
               "hvx_fa_ddr_spad exceeds HTP_DDR_SPAD_SIZE");

#define FA_SPARSE_MAX_RUNS         8192u
#define FA_SPARSE_MAX_CHUNKS       64u
#define FA_SPARSE_MAX_RUNS_PER_CHK 512u // max block-4 runs in Bc<=2048; streamed via bounded DMA window (<= dma_cap - 8)
#define FA_SPARSE_GAP_BRIDGE_BLK4  1u   // bridge <= 1 inactive block-4 (4 tokens) to reduce DMA descriptors

typedef struct {
    uint32_t start;
    uint16_t len;
    uint16_t pad;
} fa_kv_run_t;

#define FA_SFM_PAIR_MAX_VECS          16u
#define FA_SPARSE_MASK_CLASS_MAX_ROWS 16u

struct hmx_fa_ddr_spad {
    uint16_t    active_blocks[FA_MAX_KV_BLOCKS];
    uint32_t    block_all_zero[(FA_MAX_KV_BLOCKS + 31u) / 32u];
    fa_kv_run_t sparse_runs[FA_SPARSE_MAX_RUNS];
    uint16_t    sparse_chunk_run_begin[FA_SPARSE_MAX_CHUNKS + 1];
    uint16_t    sparse_chunk_kv_rows[FA_SPARSE_MAX_CHUNKS];
    uint32_t    sparse_mask_active[FA_SPARSE_MAX_CHUNKS][FA_SPARSE_MASK_CLASS_MAX_ROWS];
    uint32_t    sparse_mask_zero[FA_SPARSE_MAX_CHUNKS][FA_SPARSE_MASK_CLASS_MAX_ROWS];
    uint32_t    sparse_mask_binary[FA_SPARSE_MAX_CHUNKS][FA_SPARSE_MASK_CLASS_MAX_ROWS];
    HVX_Vector  sfm_rowmax[HTP_MAX_NHVX][FA_SFM_PAIR_MAX_VECS] __attribute__((aligned(128)));
    HVX_Vector  sfm_rowsum[HTP_MAX_NHVX][FA_SFM_PAIR_MAX_VECS] __attribute__((aligned(128)));
    __fp16      slopes[] __attribute__((aligned(128))); // [g_br]
};

_Static_assert(sizeof(struct hmx_fa_ddr_spad) + 4096 <= HTP_DDR_SPAD_SIZE,
               "hmx_fa_ddr_spad exceeds HTP_DDR_SPAD_SIZE");

static inline void * fa_get_ddr_spad(const struct htp_ops_context * octx, size_t size) {
    if (!octx->ctx->ddr_spad_base || octx->ctx->ddr_spad_size < size) {
        return NULL;
    }
    return octx->ctx->ddr_spad_base;
}

struct htp_fa_context {
    const struct htp_ops_context * octx;

    struct fastdiv_values src0_div21;
    struct fastdiv_values src0_div1;

    struct fastdiv_values broadcast_rk2;
    struct fastdiv_values broadcast_rk3;
    struct fastdiv_values broadcast_rv2;
    struct fastdiv_values broadcast_rv3;

    struct fastdiv_values src3_div2;
    struct fastdiv_values src3_div3;

    float scale;
    float max_bias;
    bool  has_softcap;
    __fp16 logit_softcap;

    uint32_t n_head_log2;
    float m0;
    float m1;

    uint32_t n_blocks;
    uint32_t n_active_blocks;
    bool     shared_active_blocks;

    size_t size_q_row_padded;
    size_t size_k_row_padded;
    size_t size_v_row_padded;

    size_t size_k_block;
    size_t size_v_block;
    size_t size_m_block;

    uint32_t qrows;
    uint32_t qrows_per_hvx;
    uint32_t qrow_start;

    bool is_q_fp32;
    bool emit_qsa_stats;

    size_t size_q_block;
    size_t size_vkq_acc;

    uint8_t *  spad_q;
    uint8_t *  spad_k;
    uint8_t *  spad_v;
    uint8_t *  spad_m;
    uint8_t *  spad_a;
    float *    spad_sinks;

    struct hvx_fa_ddr_spad * ddr;
    dma_cache_dm *           m_cache; // [n_hvx]

    const struct htp_tensor * k;
    const struct htp_tensor * v;

    // Generalized KV-group / Split-K metadata (zero-copy VTCM partial slots)
    uint32_t kv_start;
    uint32_t n_kv_local;
    uint32_t G;
    uint32_t n_sub;
    uint32_t g_chunk;
    uint32_t n_groups;
    uint32_t n_split_groups;
    uint32_t n_merge_rows;
    uint32_t th_w0[HTP_MAX_NHVX];
    uint32_t th_w1[HTP_MAX_NHVX];
};

struct hmx_fa_context {
    const struct htp_ops_context * octx;
    const struct htp_tensor *      sinks;  // attention sinks (src[4]), NULL if absent
    const struct htp_tensor *      k;
    const struct htp_tensor *      v;
    bool         pipeline;  // true when n_kv_blocks >= FA_MIN_KV_BLOCKS && n_hvx >= 2
    uint32_t     n_hvx;

    // Op parameters
    __fp16       scale;
    float        max_bias;
    bool         has_softcap;
    __fp16       logit_softcap;
    uint32_t     n_head_log2;
    float        m0, m1;

    // Dimensions
    uint32_t     DK, DV;
    uint32_t     DK_pad, DV_pad;  // head_dim rounded up to 32 for HMX tiling
    uint32_t     n_kv;        // kv_len
    uint32_t     n_kv_heads;  // number of KV heads
    uint32_t     n_heads;     // number of Q heads
    uint32_t     G;           // GQA factor = n_heads / n_kv_heads
    struct fastdiv_values div_G;
    struct fastdiv_values src3_div2;
    struct fastdiv_values src3_div3;
    uint32_t     n_kv_blocks;
    uint32_t     neq1;        // Q token count

    // Types
    bool         is_q_fp32;
    bool         is_dst_fp32;
    bool         emit_qsa_stats;

    // Dynamic block sizes
    uint32_t     Br;    // Q tokens per block (before GQA expansion)
    uint32_t     Bc;
    uint32_t     g_br;  // hex_align_up(G * Br, 32) - actual tile row dim

    // VTCM buffers (allocated by vtcm_seq_alloc)
    __fp16 *     vtcm_q_dma;           // Q DMA fetch buffer
    __fp16 *     vtcm_q_tiles;         // Q tile format [g_br, D]
    __fp16 *     vtcm_o_tiles[2];      // O ping-pong [g_br, D]
    __fp16 *     vtcm_k_fp16[2];       // K DMA double-buffer [Bc, D]
    __fp16 *     vtcm_v_fp16[2];       // V DMA double-buffer [Bc, D]
    __fp16 *     vtcm_k_tiles[2];      // K tiles (transposed, double-buffered)
    __fp16 *     vtcm_v_tiles[2];      // V tiles (column-major, double-buffered)
    __fp16 *     vtcm_s_tiles[2];      // S = QK^T [g_br, Bc] (double-buffered)
    __fp16 *     vtcm_p_tiles[2];      // P = softmax(S) [g_br, Bc]
    __fp16 *     vtcm_d_tiles[2];      // Diagonal rescale, g_br/32 packed diagonal tiles (double-buffered)
    __fp16 *     vtcm_d_inv_l;         // Diagonal rescale (1/l), same packed layout
    HVX_Vector * vtcm_m_vec;           // Row max [g_br]
    HVX_Vector * vtcm_l_vec;           // Row sum [g_br]
    HVX_Vector * vtcm_s_rowmax;        // Softmax intermediate [g_br]
    HVX_Vector * vtcm_p_rowsum;        // Softmax intermediate [g_br]
    HVX_Vector * vtcm_row_bufs;        // Per-HVX softmax row scratch [n_hvx][2][Bc/64]
    uint8_t *    vtcm_hmx_scales_id;   // HMX output scales (identity)
    uint8_t *    vtcm_hmx_scales_qk;   // HMX output scales (qk_scale)
    __fp16 *     vtcm_mask_buf;        // VTCM mask buffer [Br * m_line], DMA'd per KV block
    __fp16 *     vtcm_slopes;          // ALiBi slopes [g_br]
    float *      vtcm_sinks;           // Attention sinks
    __fp16 *     ddr_slopes;           // ALiBi slopes staging buffer in DDR [g_br]
    HVX_Vector (*ddr_sfm_rowmax)[FA_SFM_PAIR_MAX_VECS]; // Per-thread pair-parallel softmax rowmax
    HVX_Vector (*ddr_sfm_rowsum)[FA_SFM_PAIR_MAX_VECS]; // Per-thread pair-parallel softmax rowsum
    size_t       row_buf_stride;       // HVX vectors per row buffer (Bc/64)
    size_t       mask_buf_row_stride;  // elements (__fp16) per row in mask buffer
    size_t       q_tile_bytes;
    size_t       k_tile_bytes;
    size_t       o_tile_bytes;
    size_t       col_vec_bytes;
    size_t       d_tile_bytes;
    bool         mask_broadcast;       // true when mask->ne[2] == 1 (head-independent, single 2D DMA)
    dma_cache_fa * m_cache;
};

static inline uint32_t fa_vec_any_nz(HVX_Vector v) {
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v,  8));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v,  4));
    return (uint32_t) Q6_R_vextract_VR(v, 0) != 0u;
}

static inline bool fa_block_is_all_zero(const uint32_t * block_all_zero, uint32_t blk) {
    return block_all_zero != NULL && ((block_all_zero[blk >> 5] >> (blk & 31u)) & 1u) != 0u;
}

// Scan mask rows [q_start, q_start + n_rows_q) and build compact list of KV blocks with any entry != -inf.
// Optionally populates block_all_zero[] (1 bit per KV block: set ONLY when every element in
// [0..n_rows_q-1] x [blk_start..blk_end-1] has (f16_bits & 0x7fff) == 0, i.e. +0.0h/-0.0h).
// When the full mask rows exceed scratch_bytes (e.g. 64K-128K context where one F16 row is 128-256 KiB),
// scans in contiguous KV-block stripes so sparse QSA/SWA attention still skips all -inf blocks.
static __attribute__((noinline)) uint32_t fa_scan_active_blocks(
        dma_queue *               dma_q,
        const struct htp_tensor * mask,
        uint32_t                  q_start,
        uint32_t                  n_rows_q,
        uint32_t                  im2,
        uint32_t                  im3,
        uint32_t                  nek1,
        uint32_t                  Bc,
        uint32_t                  n_kv_blocks,
        void *                    vtcm_scratch,
        size_t                    scratch_bytes,
        uint16_t *                active_blocks,
        uint32_t *                block_all_zero) {
    const uint32_t clamped_blocks = MIN(n_kv_blocks, (uint32_t) FA_MAX_KV_BLOCKS);
    if (block_all_zero) {
        memset(block_all_zero, 0, ((size_t) ((clamped_blocks + 31u) >> 5)) * sizeof(uint32_t));
    }
    if (!mask || n_kv_blocks <= 1 || n_kv_blocks > FA_MAX_KV_BLOCKS || n_rows_q == 0 || Bc == 0) {
        #pragma clang loop vectorize(disable)
        for (uint32_t b = 0; b < clamped_blocks; ++b) {
            active_blocks[b] = (uint16_t) b;
        }
        return clamped_blocks;
    }

    const size_t min_blk_stride = hex_round_up((size_t) Bc * sizeof(__fp16), 128);
    if ((size_t) n_rows_q * min_blk_stride > scratch_bytes) {
        #pragma clang loop vectorize(disable)
        for (uint32_t b = 0; b < clamped_blocks; ++b) {
            active_blocks[b] = (uint16_t) b;
        }
        return clamped_blocks;
    }

    const size_t max_row_stride = (scratch_bytes / n_rows_q) & ~(size_t) 127;
    const size_t max_cols_chunk = max_row_stride / sizeof(__fp16);
    uint32_t chunk_blocks = (uint32_t) (max_cols_chunk / Bc);
    if (chunk_blocks == 0) {
        chunk_blocks = 1;
    }
    if (chunk_blocks > n_kv_blocks) {
        chunk_blocks = n_kv_blocks;
    }

    const dma_addr_t m_row_base = mask->data +
                                  (dma_addr_t) q_start * mask->nb[1] +
                                  (dma_addr_t) im2 * mask->nb[2] +
                                  (dma_addr_t) im3 * mask->nb[3];
    const HVX_Vector v_ninf     = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector v_abs_mask = Q6_Vh_vsplat_R(0x7FFF);
    uint32_t         n_active   = 0;

    for (uint32_t b_start = 0; b_start < n_kv_blocks; b_start += chunk_blocks) {
        const uint32_t b_end        = MIN(b_start + chunk_blocks, n_kv_blocks);
        const uint32_t col_base     = b_start * Bc;
        const uint32_t chunk_cols   = MIN((b_end - b_start) * Bc, nek1 - col_base);
        const size_t   chunk_bytes  = (size_t) chunk_cols * sizeof(__fp16);
        const size_t   chunk_stride = hex_round_up(chunk_bytes, 128);

        const dma_addr_t m_src = m_row_base + (dma_addr_t) col_base * sizeof(__fp16);
        dma_queue_push(dma_q, dma_make_data(vtcm_scratch, m_src), chunk_stride, mask->nb[1], chunk_bytes, n_rows_q);
        const uint8_t * m_buf = (const uint8_t *) dma_queue_pop(dma_q).dst;

        for (uint32_t b = b_start; b < b_end; ++b) {
            const uint32_t rel_col0 = (b - b_start) * Bc;
            const uint32_t cols     = MIN(Bc, chunk_cols - rel_col0);

            if (!block_all_zero) {
                for (uint32_t r = 0; r < n_rows_q; ++r) {
                    const __fp16 * row_ptr = (const __fp16 *) (m_buf + (size_t) r * chunk_stride) + rel_col0;
                    HVX_Vector v_any = Q6_V_vzero();
                    uint32_t c = 0;
                    for (; c + 64 <= cols; c += 64) {
                        const HVX_Vector v_m = *(const HVX_Vector *) (row_ptr + c);
                        v_any = Q6_V_vor_VV(v_any, Q6_V_vxor_VV(v_m, v_ninf));
                    }
                    if (c < cols) {
                        const uint32_t rem = cols - c;
                        const HVX_VectorPred q_rem = Q6_Q_vsetq2_R(rem * sizeof(__fp16));
                        const HVX_Vector v_m = *(const HVX_Vector *) (row_ptr + c);
                        const HVX_Vector v_diff = Q6_V_vand_QV(q_rem, Q6_V_vxor_VV(v_m, v_ninf));
                        v_any = Q6_V_vor_VV(v_any, v_diff);
                    }
                    if (fa_vec_any_nz(v_any)) {
                        active_blocks[n_active++] = (uint16_t) b;
                        break;
                    }
                }
            } else {
                bool blk_active   = false;
                bool blk_all_zero = true;
                for (uint32_t r = 0; r < n_rows_q; ++r) {
                    const __fp16 * row_ptr = (const __fp16 *) (m_buf + (size_t) r * chunk_stride) + rel_col0;
                    HVX_Vector v_any = Q6_V_vzero();
                    HVX_Vector v_nz  = Q6_V_vzero();
                    uint32_t c = 0;
                    for (; c + 64 <= cols; c += 64) {
                        const HVX_Vector v_m = *(const HVX_Vector *) (row_ptr + c);
                        v_any = Q6_V_vor_VV(v_any, Q6_V_vxor_VV(v_m, v_ninf));
                        v_nz  = Q6_V_vor_VV(v_nz, Q6_V_vand_VV(v_m, v_abs_mask));
                    }
                    if (c < cols) {
                        const uint32_t rem = cols - c;
                        const HVX_VectorPred q_rem = Q6_Q_vsetq2_R(rem * sizeof(__fp16));
                        const HVX_Vector v_m = *(const HVX_Vector *) (row_ptr + c);
                        v_any = Q6_V_vor_VV(v_any, Q6_V_vand_QV(q_rem, Q6_V_vxor_VV(v_m, v_ninf)));
                        v_nz  = Q6_V_vor_VV(v_nz, Q6_V_vand_QV(q_rem, Q6_V_vand_VV(v_m, v_abs_mask)));
                    }
                    if (!blk_active && fa_vec_any_nz(v_any)) {
                        blk_active = true;
                    }
                    if (blk_all_zero && fa_vec_any_nz(v_nz)) {
                        blk_all_zero = false;
                    }
                    if (blk_active && !blk_all_zero) {
                        break;
                    }
                }
                if (blk_active) {
                    active_blocks[n_active++] = (uint16_t) b;
                    if (blk_all_zero) {
                        block_all_zero[b >> 5] |= (1u << (b & 31u));
                    }
                }
            }
        }
    }

    if (n_active == 0 && n_kv_blocks > 0) {
        active_blocks[0] = 0;
        n_active = 1;
    }
    return n_active;
}

typedef struct {
    const uint8_t *     stripe_buf;
    size_t              stripe_stride;
    uint32_t            col_base;
    uint32_t            col_end;
    uint32_t            n_rows_q;
    __fp16 *            vtcm_mask_dst;
    __fp16 *            vtcm_gather_scratch; // non-NULL whenever use_vgather is true, pointing to unused tail of vtcm_stripe_scratch
    size_t              mask_row_stride;
    size_t              chunk_mask_elems;
    uint32_t            n_chunks;
    const fa_kv_run_t * runs;
    const uint16_t *    chunk_run_begin;
    bool                split_by_chunk;
    bool                use_vgather;
} fa_compact_mask_args_t;

// Ultra-fast single-stripe HVX vgather mask compactor (zero scalar VTCM loads/stores):
// Builds one 32-word (64 halfword = 128B) byte-offset vector per output vector from runs[],
// then issues batched Q6_vgather_ARMVw across all n_rows_q rows simultaneously!
// Handles odd-length tail runs (nek1 % 2 != 0) inline via odd_tail + q_keep.
static __attribute__((noinline)) void fa_compact_mask_vgather_worker(
        const fa_compact_mask_args_t * args,
        uint32_t ith,
        uint32_t ch_begin,
        uint32_t ch_end) {
    const uint8_t * const     stripe_buf       = args->stripe_buf;
    const size_t              stripe_stride    = args->stripe_stride;
    const uint32_t            n_rows_q         = args->n_rows_q;
    __fp16 * const            mask_dst         = args->vtcm_mask_dst;
    __fp16 * const            gather_scratch   = args->vtcm_gather_scratch;
    const size_t              mask_row_stride  = args->mask_row_stride;
    const size_t              chunk_mask_elems = args->chunk_mask_elems;
    const fa_kv_run_t * const runs             = args->runs;
    const uint16_t * const    chunk_run_begin  = args->chunk_run_begin;
    const uint32_t            mu               = (uint32_t) (stripe_stride - 1u);
    HVX_Vector * const        g_slot           = (HVX_Vector *) gather_scratch + (size_t) ith * n_rows_q;

    union {
        HVX_Vector v;
        uint32_t   u32[32];
    } off_buf __attribute__((aligned(128)));

    for (uint32_t ch = ch_begin; ch < ch_end; ++ch) {
        const uint32_t rb = chunk_run_begin[ch];
        const uint32_t re = chunk_run_begin[ch + 1u];
        if (re <= rb) {
            continue;
        }
        __fp16 * const ch_dst = mask_dst + (size_t) ch * chunk_mask_elems;

        uint32_t out_vec_idx = 0u;
        uint32_t off_cnt     = 0u; // number of 2-elem (4B) word offsets filled in off_buf.u32[0..31]
        bool     odd_tail    = false;
        uint32_t odd_s_col   = 0u;

        for (uint32_t ri = rb; ri < re; ++ri) {
            uint32_t s_col = runs[ri].start;
            uint32_t rem   = runs[ri].len;
            if ((rem & 1u) != 0u) {
                odd_tail  = true;
                odd_s_col = s_col + rem - 1u;
                rem      -= 1u;
            }
            uint32_t byte_off = s_col * (uint32_t) sizeof(__fp16);
            uint32_t n_words  = rem >> 1;
            while (n_words > 0u) {
                const uint32_t take = MIN(n_words, 32u - off_cnt);
                uint32_t * restrict op = off_buf.u32 + off_cnt;
                if (__builtin_expect(take == 2u, 1)) {
                    op[0] = byte_off;
                    op[1] = byte_off + 4u;
                } else {
                    for (uint32_t k = 0u; k < take; ++k) {
                        op[k] = byte_off + (k << 2);
                    }
                }
                byte_off += take << 2;
                off_cnt  += take;
                n_words  -= take;
                if (off_cnt == 32u) {
                    const HVX_Vector v_off = off_buf.v;
                    for (uint32_t r = 0u; r < n_rows_q; ++r) {
                        Q6_vgather_ARMVw(g_slot + r, (size_t) (stripe_buf + (size_t) r * stripe_stride), mu, v_off);
                    }
                    hvx_gather_sync(g_slot + n_rows_q - 1u);
                    for (uint32_t r = 0u; r < n_rows_q; ++r) {
                        *((HVX_Vector *) (ch_dst + (size_t) r * mask_row_stride) + out_vec_idx) = g_slot[r];
                    }
                    out_vec_idx++;
                    off_cnt = 0u;
                }
            }
        }

        if (off_cnt > 0u || odd_tail) {
            const uint32_t tail_elems = (off_cnt << 1) + (odd_tail ? 1u : 0u);
            for (uint32_t k = off_cnt; k < 32u; ++k) {
                off_buf.u32[k] = 0u;
            }
            if (odd_tail && off_cnt < 32u) {
                off_buf.u32[off_cnt] = (odd_s_col & ~1u) * (uint32_t) sizeof(__fp16);
            }
            const HVX_Vector     v_off  = off_buf.v;
            const HVX_VectorPred q_keep = Q6_Q_vsetq2_R(tail_elems * (uint32_t) sizeof(__fp16));
            for (uint32_t r = 0u; r < n_rows_q; ++r) {
                Q6_vgather_ARMVw(g_slot + r, (size_t) (stripe_buf + (size_t) r * stripe_stride), mu, v_off);
            }
            hvx_gather_sync(g_slot + n_rows_q - 1u);
            for (uint32_t r = 0u; r < n_rows_q; ++r) {
                *((HVX_Vector *) (ch_dst + (size_t) r * mask_row_stride) + out_vec_idx) = Q6_V_vand_QV(q_keep, g_slot[r]);
            }
        }
    }
}

// Pure-HVX L1-staged mask compactor: zero scalar VTCM loads or stores, zero libc memcpy calls.
// Used for multi-stripe (>=32K) compaction or when gather scratch is unavailable.
static __attribute__((noinline)) void fa_compact_mask_stripe_worker(
        const fa_compact_mask_args_t * args,
        uint32_t r_begin, uint32_t r_end,
        uint32_t ch_begin, uint32_t ch_end) {
    const uint8_t *     stripe_buf       = args->stripe_buf;
    const size_t        stripe_stride    = args->stripe_stride;
    const uint32_t      col_base         = args->col_base;
    const uint32_t      col_end          = args->col_end;
    __fp16 *            vtcm_mask_dst    = args->vtcm_mask_dst;
    const size_t        mask_row_stride  = args->mask_row_stride;
    const size_t        chunk_mask_elems = args->chunk_mask_elems;
    const fa_kv_run_t * runs             = args->runs;
    const uint16_t *    chunk_run_begin  = args->chunk_run_begin;

    union {
        HVX_Vector v;
        uint64_t   u64[16];
        uint16_t   u16[64];
    } in_cache __attribute__((aligned(128))), out_cache __attribute__((aligned(128)));

    for (uint32_t r = r_begin; r < r_end; ++r) {
        const uint8_t * src_row_base = stripe_buf + (size_t) r * stripe_stride;
        uint32_t        in_cache_vec = 0xffffffffu;

        for (uint32_t ch = ch_begin; ch < ch_end; ++ch) {
            const uint32_t rb = chunk_run_begin[ch];
            const uint32_t re = chunk_run_begin[ch + 1u];

            // Fast skip chunks completely outside [col_base, col_end)
            if (re <= rb) {
                continue;
            }
            if (runs[re - 1u].start + runs[re - 1u].len <= col_base) {
                continue;
            }
            if (runs[rb].start >= col_end) {
                break;
            }

            uint8_t * dst_row_base = (uint8_t *) (vtcm_mask_dst + (size_t) ch * chunk_mask_elems + (size_t) r * mask_row_stride);
            uint32_t  col_off      = 0u;
            bool      started      = false;
            uint32_t  out_vec_idx  = 0u;
            uint32_t  out_pos      = 0u;

            for (uint32_t ri = rb; ri < re; ++ri) {
                const uint32_t rs = runs[ri].start;
                const uint32_t rl = runs[ri].len;
                if (rs >= col_end) {
                    break;
                }
                if (rs + rl <= col_base) {
                    col_off += rl;
                    continue;
                }
                if (!started) {
                    out_vec_idx = col_off >> 6;
                    out_pos     = col_off & 63u;
                    if (out_pos > 0u) {
                        out_cache.v = *(const HVX_Vector *) (dst_row_base + (size_t) out_vec_idx * 128u);
                    }
                    started = true;
                }
                uint32_t s_col = rs - col_base;
                uint32_t rem   = rl;
                while (rem > 0u) {
                    const uint32_t sv = s_col >> 6;
                    const uint32_t so = s_col & 63u;
                    if (sv != in_cache_vec) {
                        in_cache.v   = *(const HVX_Vector *) (src_row_base + (size_t) sv * 128u);
                        in_cache_vec = sv;
                    }
                    const uint32_t avail_in  = 64u - so;
                    const uint32_t avail_out = 64u - out_pos;
                    const uint32_t n_copy    = MIN(rem, MIN(avail_in, avail_out));
                    if (__builtin_expect(((so | out_pos | n_copy) & 3u) == 0u, 1)) {
                        const uint32_t s64_i = so >> 2;
                        const uint32_t d64_i = out_pos >> 2;
                        const uint32_t n4    = n_copy >> 2;
                        for (uint32_t k = 0u; k < n4; ++k) {
                            out_cache.u64[d64_i + k] = in_cache.u64[s64_i + k];
                        }
                    } else {
                        for (uint32_t k = 0u; k < n_copy; ++k) {
                            out_cache.u16[out_pos + k] = in_cache.u16[so + k];
                        }
                    }
                    s_col   += n_copy;
                    out_pos += n_copy;
                    rem     -= n_copy;
                    if (out_pos == 64u) {
                        *(HVX_Vector *) (dst_row_base + (size_t) out_vec_idx * 128u) = out_cache.v;
                        out_vec_idx++;
                        out_pos = 0u;
                    }
                }
                col_off += rl;
            }
            if (started && out_pos > 0u) {
                for (uint32_t k = out_pos; k < 64u; ++k) {
                    out_cache.u16[k] = 0u;
                }
                *(HVX_Vector *) (dst_row_base + (size_t) out_vec_idx * 128u) = out_cache.v;
            }
        }
    }
}

static void fa_compact_mask_stripe_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) th;
    const fa_compact_mask_args_t * args = (const fa_compact_mask_args_t *) data;
    if (args->use_vgather) {
        const uint32_t per = (args->n_chunks + n - 1u) / n;
        const uint32_t c0  = i * per;
        const uint32_t c1  = MIN(c0 + per, args->n_chunks);
        if (c0 < c1) {
            fa_compact_mask_vgather_worker(args, i, c0, c1);
        }
        return;
    }
    if (args->split_by_chunk) {
        const uint32_t total = args->n_rows_q * args->n_chunks;
        const uint32_t per   = (total + n - 1u) / n;
        const uint32_t t0    = i * per;
        const uint32_t t1    = MIN(t0 + per, total);
        for (uint32_t t = t0; t < t1; ++t) {
            const uint32_t r  = t / args->n_chunks;
            const uint32_t ch = t - r * args->n_chunks;
            fa_compact_mask_stripe_worker(args, r, r + 1u, ch, ch + 1u);
        }
        return;
    }
    const uint32_t rows_per_t = (args->n_rows_q + n - 1u) / n;
    const uint32_t r_begin    = i * rows_per_t;
    const uint32_t r_end      = MIN(r_begin + rows_per_t, args->n_rows_q);
    if (r_begin < r_end) {
        fa_compact_mask_stripe_worker(args, r_begin, r_end, 0u, args->n_chunks);
    }
}

// Cap single stripe width at 32K cols (512 HVX vectors = 8192 block-4s = 1024 B bitmap) so
// Pass-1 bitmap and per-vector dense summary stay tiny in L1D with zero extra VTCM.
#define FA_SPARSE_MAX_STRIPE_COLS 32768u
#define FA_SPARSE_MAX_STRIPE_VECS (FA_SPARSE_MAX_STRIPE_COLS / 64u)

// Halfword LUT mapping each 4-column block (4 halfwords) in a 64-col HVX vector to bit (1<<b).
static const uint16_t fa_blk4_bit_lut[64] __attribute__((aligned(128))) = {
    0x0001, 0x0001, 0x0001, 0x0001, 0x0002, 0x0002, 0x0002, 0x0002,
    0x0004, 0x0004, 0x0004, 0x0004, 0x0008, 0x0008, 0x0008, 0x0008,
    0x0010, 0x0010, 0x0010, 0x0010, 0x0020, 0x0020, 0x0020, 0x0020,
    0x0040, 0x0040, 0x0040, 0x0040, 0x0080, 0x0080, 0x0080, 0x0080,
    0x0100, 0x0100, 0x0100, 0x0100, 0x0200, 0x0200, 0x0200, 0x0200,
    0x0400, 0x0400, 0x0400, 0x0400, 0x0800, 0x0800, 0x0800, 0x0800,
    0x1000, 0x1000, 0x1000, 0x1000, 0x2000, 0x2000, 0x2000, 0x2000,
    0x4000, 0x4000, 0x4000, 0x4000, 0x8000, 0x8000, 0x8000, 0x8000,
};

// Even-word mask (word 2g = 0xffffffff, word 2g+1 = 0) for 4-vector (256-col) blk4 packing.
static const uint32_t fa_even_word_mask[32] __attribute__((aligned(128))) = {
    0xffffffffu, 0u, 0xffffffffu, 0u, 0xffffffffu, 0u, 0xffffffffu, 0u,
    0xffffffffu, 0u, 0xffffffffu, 0u, 0xffffffffu, 0u, 0xffffffffu, 0u,
    0xffffffffu, 0u, 0xffffffffu, 0u, 0xffffffffu, 0u, 0xffffffffu, 0u,
    0xffffffffu, 0u, 0xffffffffu, 0u, 0xffffffffu, 0u, 0xffffffffu, 0u,
};

typedef struct {
    const uint8_t * stripe_buf;
    size_t          stripe_stride;
    uint32_t        stripe_cols;
    uint32_t        n_rows_q;
    uint32_t        n_vecs;
    bool            need_bitmap;
    bool            need_dense_flags;
    uint16_t *      out_blk4_u16;   // [n_vecs] 16-bit block-4 activity mask per 64-col vector
    uint8_t *       out_vec_flags;  // [n_vecs] bit0=any_not_ninf, bit1=any_nz_abs
} fa_scan_stripe_args_t;

// Fast-path Pass-1 HVX bitmap scanner (bitmap-only, no eager dense-block flags):
// Uses vmax across query rows (zero Q-reg pressure) and packs 4x64=256 columns (64 block-4s)
// into a single 4-step horizontal OR reduction (2.5x fewer reduction ops vs 2-vec path).
static __attribute__((noinline)) void fa_scan_stripe_bitmap_only(
        const fa_scan_stripe_args_t * args, uint32_t v_begin, uint32_t v_end) {
    const uint8_t * const stripe_buf    = args->stripe_buf;
    const size_t          stripe_stride = args->stripe_stride;
    const uint32_t        stripe_cols   = args->stripe_cols;
    const uint32_t        n_rows_q      = args->n_rows_q;
    uint16_t * const      out_blk4_u16  = args->out_blk4_u16;

    const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);  // fp16 -16.0
    const HVX_Vector v_bit_lut   = *(const HVX_Vector *) fa_blk4_bit_lut;
    const HVX_Vector v_lo16      = Q6_V_vsplat_R(0x0000ffff);
    const HVX_Vector v_hi16      = Q6_V_vsplat_R((int32_t) 0xffff0000u);
    const HVX_Vector v_even_w    = *(const HVX_Vector *) fa_even_word_mask;
    const HVX_Vector v_odd_w     = Q6_V_vnot_V(v_even_w);

    uint32_t v = v_begin;
    // Main 4-vector (256-col) full-vector loop (zero tail checks inside loop).
    const uint32_t n_full_vecs = stripe_cols >> 6;
    const uint32_t v_full_end  = MIN(v_end, n_full_vecs);
    for (; v + 3u < v_full_end; v += 4u) {
        const size_t off0 = (size_t) v * 128u;
        HVX_Vector   mx0  = *(const HVX_Vector *) (stripe_buf + off0 + 0u);
        HVX_Vector   mx1  = *(const HVX_Vector *) (stripe_buf + off0 + 128u);
        HVX_Vector   mx2  = *(const HVX_Vector *) (stripe_buf + off0 + 256u);
        HVX_Vector   mx3  = *(const HVX_Vector *) (stripe_buf + off0 + 384u);

        for (uint32_t r = 1u; r < n_rows_q; ++r) {
            const uint8_t * rb = stripe_buf + (size_t) r * stripe_stride + off0;
            mx0 = Q6_Vhf_vmax_VhfVhf(mx0, *(const HVX_Vector *) (rb + 0u));
            mx1 = Q6_Vhf_vmax_VhfVhf(mx1, *(const HVX_Vector *) (rb + 128u));
            mx2 = Q6_Vhf_vmax_VhfVhf(mx2, *(const HVX_Vector *) (rb + 256u));
            mx3 = Q6_Vhf_vmax_VhfVhf(mx3, *(const HVX_Vector *) (rb + 384u));
        }

        const HVX_Vector b0 = Q6_V_vand_QV(Q6_Q_vcmp_gt_VhfVhf(mx0, v_threshold), v_bit_lut);
        const HVX_Vector b1 = Q6_V_vand_QV(Q6_Q_vcmp_gt_VhfVhf(mx1, v_threshold), v_bit_lut);
        const HVX_Vector b2 = Q6_V_vand_QV(Q6_Q_vcmp_gt_VhfVhf(mx2, v_threshold), v_bit_lut);
        const HVX_Vector b3 = Q6_V_vand_QV(Q6_Q_vcmp_gt_VhfVhf(mx3, v_threshold), v_bit_lut);

        // Fold each 4-halfword (8B) block-4 into halfword 0 of its 8B doubleword.
        HVX_Vector u0 = Q6_V_vor_VV(b0, Q6_V_vror_VR(b0, 2));
        HVX_Vector u1 = Q6_V_vor_VV(b1, Q6_V_vror_VR(b1, 2));
        HVX_Vector u2 = Q6_V_vor_VV(b2, Q6_V_vror_VR(b2, 2));
        HVX_Vector u3 = Q6_V_vor_VV(b3, Q6_V_vror_VR(b3, 2));
        u0 = Q6_V_vor_VV(u0, Q6_V_vror_VR(u0, 4));
        u1 = Q6_V_vor_VV(u1, Q6_V_vror_VR(u1, 4));
        u2 = Q6_V_vor_VV(u2, Q6_V_vror_VR(u2, 4));
        u3 = Q6_V_vor_VV(u3, Q6_V_vror_VR(u3, 4));

        // Pack (u0, u1) into even words and (u2, u3) into odd words of each 8B doubleword.
        const HVX_Vector w01   = Q6_V_vor_VV(Q6_V_vand_VV(u0, v_lo16), Q6_V_vand_VV(Q6_V_vror_VR(u1, 126), v_hi16));
        const HVX_Vector w23   = Q6_V_vor_VV(Q6_V_vand_VV(u2, v_lo16), Q6_V_vand_VV(Q6_V_vror_VR(u3, 126), v_hi16));
        HVX_Vector       v0123 = Q6_V_vor_VV(Q6_V_vand_VV(w01, v_even_w), Q6_V_vand_VV(Q6_V_vror_VR(w23, 124), v_odd_w));

        // Single 4-step OR reduction across all 16 8B doublewords -> bytes 0..7 hold 4x16-bit masks.
        v0123 = Q6_V_vor_VV(v0123, Q6_V_vror_VR(v0123, 64));
        v0123 = Q6_V_vor_VV(v0123, Q6_V_vror_VR(v0123, 32));
        v0123 = Q6_V_vor_VV(v0123, Q6_V_vror_VR(v0123, 16));
        v0123 = Q6_V_vor_VV(v0123, Q6_V_vror_VR(v0123, 8));

        const uint32_t m01 = (uint32_t) Q6_R_vextract_VR(v0123, 0);
        const uint32_t m23 = (uint32_t) Q6_R_vextract_VR(v0123, 4);
        out_blk4_u16[v + 0u] = (uint16_t) (m01 & 0xffffu);
        out_blk4_u16[v + 1u] = (uint16_t) (m01 >> 16);
        out_blk4_u16[v + 2u] = (uint16_t) (m23 & 0xffffu);
        out_blk4_u16[v + 3u] = (uint16_t) (m23 >> 16);
    }

    // Remaining 1..3 vectors (handles ragged stripe_cols tail safely).
    for (; v < v_end; ++v) {
        const uint32_t c0   = v << 6;
        const uint32_t val0 = MIN(64u, stripe_cols - c0);
        HVX_Vector     mx0  = *(const HVX_Vector *) (stripe_buf + (size_t) c0 * sizeof(__fp16));
        for (uint32_t r = 1u; r < n_rows_q; ++r) {
            mx0 = Q6_Vhf_vmax_VhfVhf(mx0, *(const HVX_Vector *) (stripe_buf + (size_t) r * stripe_stride + (size_t) c0 * sizeof(__fp16)));
        }
        HVX_VectorPred q_any0 = Q6_Q_vcmp_gt_VhfVhf(mx0, v_threshold);
        if (val0 < 64u) {
            q_any0 = Q6_Q_and_QQ(q_any0, Q6_Q_vsetq2_R(val0 * sizeof(__fp16)));
        }
        const HVX_Vector b0 = Q6_V_vand_QV(q_any0, v_bit_lut);
        HVX_Vector       t0 = Q6_V_vand_VV(Q6_V_vor_VV(b0, Q6_V_vror_VR(b0, 2)), v_lo16);
        t0 = Q6_V_vor_VV(t0, Q6_V_vror_VR(t0, 64));
        t0 = Q6_V_vor_VV(t0, Q6_V_vror_VR(t0, 32));
        t0 = Q6_V_vor_VV(t0, Q6_V_vror_VR(t0, 16));
        t0 = Q6_V_vor_VV(t0, Q6_V_vror_VR(t0, 8));
        t0 = Q6_V_vor_VV(t0, Q6_V_vror_VR(t0, 4));
        out_blk4_u16[v] = (uint16_t) ((uint32_t) Q6_R_vextract_VR(t0, 0) & 0xffffu);
    }
}

// Deferred single-stripe dense-block classifier (invoked ONLY on sparse bailout when the full
// mask is already resident in VTCM stripe_buf — zero extra DMA, 2 reductions per Bc block).
static __attribute__((noinline)) uint32_t fa_emit_dense_blocks_from_stripe(
        const uint8_t * stripe_buf,
        size_t          stripe_stride,
        uint32_t        stripe_cols,
        uint32_t        n_rows_q,
        uint32_t        Bc,
        uint32_t        n_kv_blocks,
        uint16_t *      out_active_blocks,
        uint32_t *      out_block_all_zero) {
    const HVX_Vector v_ninf     = Q6_Vh_vsplat_R(0xfc00);
    const HVX_Vector v_abs_mask = Q6_Vh_vsplat_R(0x7fff);
    uint32_t         n_active   = 0u;

    for (uint32_t blk = 0u; blk < n_kv_blocks; ++blk) {
        const uint32_t c_begin = blk * Bc;
        if (c_begin >= stripe_cols) {
            break;
        }
        const uint32_t cols    = MIN(Bc, stripe_cols - c_begin);
        const uint32_t n_full  = cols >> 6;
        const uint32_t rem     = cols & 63u;
        HVX_Vector     v_nn    = Q6_V_vzero();
        HVX_Vector     v_nz    = Q6_V_vzero();
        for (uint32_t r = 0u; r < n_rows_q; ++r) {
            const __fp16 * row_ptr = (const __fp16 *) (stripe_buf + (size_t) r * stripe_stride) + c_begin;
            for (uint32_t ci = 0u; ci < n_full; ++ci) {
                const HVX_Vector vm = *(const HVX_Vector *) (row_ptr + ((size_t) ci << 6));
                v_nn = Q6_V_vor_VV(v_nn, Q6_V_vxor_VV(vm, v_ninf));
                v_nz = Q6_V_vor_VV(v_nz, Q6_V_vand_VV(vm, v_abs_mask));
            }
            if (rem > 0u) {
                const HVX_VectorPred qt = Q6_Q_vsetq2_R(rem * sizeof(__fp16));
                const HVX_Vector     vm = *(const HVX_Vector *) (row_ptr + ((size_t) n_full << 6));
                v_nn = Q6_V_vor_VV(v_nn, Q6_V_vand_QV(qt, Q6_V_vxor_VV(vm, v_ninf)));
                v_nz = Q6_V_vor_VV(v_nz, Q6_V_vand_QV(qt, Q6_V_vand_VV(vm, v_abs_mask)));
            }
        }
        if (fa_vec_any_nz(v_nn)) {
            out_active_blocks[n_active++] = (uint16_t) blk;
            if (!fa_vec_any_nz(v_nz)) {
                out_block_all_zero[blk >> 5] |= (1u << (blk & 31u));
            }
        }
    }
    return n_active;
}

// Pure-HVX Pass-1 stripe scanner: packs 2x64=128 columns (32 block-4s) per single 32-bit
// horizontal reduction with zero scalar VTCM accesses and zero HVX spills.
static __attribute__((noinline)) void fa_scan_stripe_worker(
        const fa_scan_stripe_args_t * args, uint32_t v_begin, uint32_t v_end) {
    if (args->need_bitmap && !args->need_dense_flags) {
        fa_scan_stripe_bitmap_only(args, v_begin, v_end);
        return;
    }
    const uint8_t * const stripe_buf       = args->stripe_buf;
    const size_t          stripe_stride    = args->stripe_stride;
    const uint32_t        stripe_cols      = args->stripe_cols;
    const uint32_t        n_rows_q         = args->n_rows_q;
    const bool            need_bitmap      = args->need_bitmap;
    const bool            need_dense_flags = args->need_dense_flags;
    uint16_t * const      out_blk4_u16     = args->out_blk4_u16;
    uint8_t * const       out_vec_flags    = args->out_vec_flags;

    const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);  // fp16 -16.0
    const HVX_Vector v_ninf      = Q6_Vh_vsplat_R(0xfc00);
    const HVX_Vector v_abs_mask  = Q6_Vh_vsplat_R(0x7fff);
    const HVX_Vector v_bit_lut   = *(const HVX_Vector *) fa_blk4_bit_lut;
    const HVX_Vector v_lo16      = Q6_V_vsplat_R(0x0000ffff);
    const HVX_Vector v_hi16      = Q6_V_vsplat_R((int32_t) 0xffff0000u);

    uint32_t v = v_begin;
    for (; v + 1u < v_end; v += 2u) {
        const uint32_t c0    = v << 6;
        const uint32_t val0  = MIN(64u, stripe_cols - c0);
        const uint32_t c1    = c0 + 64u;
        const uint32_t val1  = MIN(64u, stripe_cols - c1);

        const HVX_Vector m0_0 = *(const HVX_Vector *) (stripe_buf + (size_t) c0 * sizeof(__fp16));
        const HVX_Vector m1_0 = *(const HVX_Vector *) (stripe_buf + (size_t) c1 * sizeof(__fp16));

        HVX_VectorPred q_any0 = need_bitmap ? Q6_Q_vcmp_gt_VhfVhf(m0_0, v_threshold) : Q6_Q_vsetq_R(0);
        HVX_VectorPred q_any1 = need_bitmap ? Q6_Q_vcmp_gt_VhfVhf(m1_0, v_threshold) : Q6_Q_vsetq_R(0);
        HVX_Vector     or0 = m0_0, and0 = m0_0;
        HVX_Vector     or1 = m1_0, and1 = m1_0;

        for (uint32_t r = 1u; r < n_rows_q; ++r) {
            const uint8_t *  rbase = stripe_buf + (size_t) r * stripe_stride;
            const HVX_Vector vm0   = *(const HVX_Vector *) (rbase + (size_t) c0 * sizeof(__fp16));
            const HVX_Vector vm1   = *(const HVX_Vector *) (rbase + (size_t) c1 * sizeof(__fp16));
            if (need_bitmap) {
                q_any0 = Q6_Q_or_QQ(q_any0, Q6_Q_vcmp_gt_VhfVhf(vm0, v_threshold));
                q_any1 = Q6_Q_or_QQ(q_any1, Q6_Q_vcmp_gt_VhfVhf(vm1, v_threshold));
            }
            if (need_dense_flags) {
                or0  = Q6_V_vor_VV(or0, vm0);
                and0 = Q6_V_vand_VV(and0, vm0);
                or1  = Q6_V_vor_VV(or1, vm1);
                and1 = Q6_V_vand_VV(and1, vm1);
            }
        }

        if (need_bitmap) {
            if (val0 < 64u) {
                q_any0 = Q6_Q_and_QQ(q_any0, Q6_Q_vsetq2_R(val0 * sizeof(__fp16)));
            }
            if (val1 < 64u) {
                q_any1 = Q6_Q_and_QQ(q_any1, Q6_Q_vsetq2_R(val1 * sizeof(__fp16)));
            }
            const HVX_Vector b0  = Q6_V_vand_QV(q_any0, v_bit_lut);
            const HVX_Vector b1  = Q6_V_vand_QV(q_any1, v_bit_lut);
            // Pair adjacent halfwords within each 32-bit word: even halfword (lo16) holds b0,
            // odd halfword (hi16) holds b1 -> single 32-word OR reduction packs both 16-bit masks.
            const HVX_Vector t0  = Q6_V_vor_VV(b0, Q6_V_vror_VR(b0, 2));
            const HVX_Vector t1  = Q6_V_vor_VV(b1, Q6_V_vror_VR(b1, 126));
            HVX_Vector       v01 = Q6_V_vor_VV(Q6_V_vand_VV(t0, v_lo16), Q6_V_vand_VV(t1, v_hi16));
            v01 = Q6_V_vor_VV(v01, Q6_V_vror_VR(v01, 64));
            v01 = Q6_V_vor_VV(v01, Q6_V_vror_VR(v01, 32));
            v01 = Q6_V_vor_VV(v01, Q6_V_vror_VR(v01, 16));
            v01 = Q6_V_vor_VV(v01, Q6_V_vror_VR(v01, 8));
            v01 = Q6_V_vor_VV(v01, Q6_V_vror_VR(v01, 4));
            const uint32_t m32 = (uint32_t) Q6_R_vextract_VR(v01, 0);
            out_blk4_u16[v + 0u] = (uint16_t) (m32 & 0xffffu);
            out_blk4_u16[v + 1u] = (uint16_t) (m32 >> 16);
        }

        if (need_dense_flags) {
            HVX_Vector nn0 = Q6_V_vor_VV(Q6_V_vxor_VV(or0, v_ninf), Q6_V_vxor_VV(and0, v_ninf));
            HVX_Vector nz0 = Q6_V_vand_VV(or0, v_abs_mask);
            if (val0 < 64u) {
                const HVX_VectorPred qt = Q6_Q_vsetq2_R(val0 * sizeof(__fp16));
                nn0 = Q6_V_vand_QV(qt, nn0);
                nz0 = Q6_V_vand_QV(qt, nz0);
            }
            out_vec_flags[v + 0u] = (uint8_t) ((fa_vec_any_nz(nn0) ? 1u : 0u) | (fa_vec_any_nz(nz0) ? 2u : 0u));

            HVX_Vector nn1 = Q6_V_vor_VV(Q6_V_vxor_VV(or1, v_ninf), Q6_V_vxor_VV(and1, v_ninf));
            HVX_Vector nz1 = Q6_V_vand_VV(or1, v_abs_mask);
            if (val1 < 64u) {
                const HVX_VectorPred qt = Q6_Q_vsetq2_R(val1 * sizeof(__fp16));
                nn1 = Q6_V_vand_QV(qt, nn1);
                nz1 = Q6_V_vand_QV(qt, nz1);
            }
            out_vec_flags[v + 1u] = (uint8_t) ((fa_vec_any_nz(nn1) ? 1u : 0u) | (fa_vec_any_nz(nz1) ? 2u : 0u));
        }
    }

    if (v < v_end) {
        const uint32_t   c0   = v << 6;
        const uint32_t   val0 = MIN(64u, stripe_cols - c0);
        const HVX_Vector m0_0 = *(const HVX_Vector *) (stripe_buf + (size_t) c0 * sizeof(__fp16));
        HVX_VectorPred   q_any0 = need_bitmap ? Q6_Q_vcmp_gt_VhfVhf(m0_0, v_threshold) : Q6_Q_vsetq_R(0);
        HVX_Vector       or0 = m0_0, and0 = m0_0;
        for (uint32_t r = 1u; r < n_rows_q; ++r) {
            const HVX_Vector vm0 = *(const HVX_Vector *) (stripe_buf + (size_t) r * stripe_stride + (size_t) c0 * sizeof(__fp16));
            if (need_bitmap) {
                q_any0 = Q6_Q_or_QQ(q_any0, Q6_Q_vcmp_gt_VhfVhf(vm0, v_threshold));
            }
            if (need_dense_flags) {
                or0  = Q6_V_vor_VV(or0, vm0);
                and0 = Q6_V_vand_VV(and0, vm0);
            }
        }
        if (need_bitmap) {
            if (val0 < 64u) {
                q_any0 = Q6_Q_and_QQ(q_any0, Q6_Q_vsetq2_R(val0 * sizeof(__fp16)));
            }
            const HVX_Vector b0 = Q6_V_vand_QV(q_any0, v_bit_lut);
            HVX_Vector       t0 = Q6_V_vand_VV(Q6_V_vor_VV(b0, Q6_V_vror_VR(b0, 2)), v_lo16);
            t0 = Q6_V_vor_VV(t0, Q6_V_vror_VR(t0, 64));
            t0 = Q6_V_vor_VV(t0, Q6_V_vror_VR(t0, 32));
            t0 = Q6_V_vor_VV(t0, Q6_V_vror_VR(t0, 16));
            t0 = Q6_V_vor_VV(t0, Q6_V_vror_VR(t0, 8));
            t0 = Q6_V_vor_VV(t0, Q6_V_vror_VR(t0, 4));
            out_blk4_u16[v] = (uint16_t) ((uint32_t) Q6_R_vextract_VR(t0, 0) & 0xffffu);
        }
        if (need_dense_flags) {
            HVX_Vector nn0 = Q6_V_vor_VV(Q6_V_vxor_VV(or0, v_ninf), Q6_V_vxor_VV(and0, v_ninf));
            HVX_Vector nz0 = Q6_V_vand_VV(or0, v_abs_mask);
            if (val0 < 64u) {
                const HVX_VectorPred qt = Q6_Q_vsetq2_R(val0 * sizeof(__fp16));
                nn0 = Q6_V_vand_QV(qt, nn0);
                nz0 = Q6_V_vand_QV(qt, nz0);
            }
            out_vec_flags[v] = (uint8_t) ((fa_vec_any_nz(nn0) ? 1u : 0u) | (fa_vec_any_nz(nz0) ? 2u : 0u));
        }
    }
}

static void fa_scan_stripe_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) th;
    const fa_scan_stripe_args_t * args = (const fa_scan_stripe_args_t *) data;
    if (args->need_bitmap && !args->need_dense_flags) {
        const uint32_t quads = (args->n_vecs + 3u) >> 2;
        const uint32_t per   = (quads + n - 1u) / n;
        const uint32_t q0    = i * per;
        const uint32_t q1    = MIN(q0 + per, quads);
        const uint32_t v0    = q0 << 2;
        const uint32_t v1    = MIN(q1 << 2, args->n_vecs);
        if (v0 < v1) {
            fa_scan_stripe_bitmap_only(args, v0, v1);
        }
        return;
    }
    const uint32_t pairs = (args->n_vecs + 1u) >> 1;
    const uint32_t per   = (pairs + n - 1u) / n;
    const uint32_t p0    = i * per;
    const uint32_t p1    = MIN(p0 + per, pairs);
    const uint32_t v0    = p0 << 1;
    const uint32_t v1    = MIN(p1 << 1, args->n_vecs);
    if (v0 < v1) {
        fa_scan_stripe_worker(args, v0, v1);
    }
}

static inline bool fa_append_sparse_run(
        uint32_t      global_start,
        uint32_t      run_len,
        uint32_t      Bc,
        uint32_t      max_chunks,
        uint32_t      max_runs_per_chk,
        uint32_t      max_active_budget,
        fa_kv_run_t * runs,
        uint16_t *    chunk_run_begin,
        uint16_t *    chunk_kv_rows,
        uint32_t *    p_cur_chunk,
        uint32_t *    p_cur_chunk_cols,
        uint32_t *    p_cur_chunk_runs,
        uint32_t *    p_tot_runs,
        uint32_t *    p_tot_active) {
    uint32_t cur_chunk      = *p_cur_chunk;
    uint32_t cur_chunk_cols = *p_cur_chunk_cols;
    uint32_t cur_chunk_runs = *p_cur_chunk_runs;
    uint32_t tot_runs       = *p_tot_runs;
    uint32_t tot_active     = *p_tot_active;

    uint32_t g_col = global_start;
    uint32_t rem   = run_len;
    while (rem > 0u) {
        if (cur_chunk_runs >= max_runs_per_chk || cur_chunk_cols >= Bc) {
            chunk_kv_rows[cur_chunk] = (uint16_t) cur_chunk_cols;
            cur_chunk++;
            if (cur_chunk >= max_chunks) {
                return false;
            }
            chunk_run_begin[cur_chunk] = (uint16_t) tot_runs;
            cur_chunk_cols             = 0u;
            cur_chunk_runs             = 0u;
        }
        const uint32_t take = MIN(rem, Bc - cur_chunk_cols);
        if (tot_runs >= FA_SPARSE_MAX_RUNS || tot_active + take >= max_active_budget) {
            return false;
        }
        runs[tot_runs].start = g_col;
        runs[tot_runs].len   = (uint16_t) take;
        runs[tot_runs].pad   = 0u;
        tot_runs++;
        cur_chunk_runs++;
        cur_chunk_cols += take;
        tot_active     += take;
        g_col          += take;
        rem            -= take;
    }

    *p_cur_chunk      = cur_chunk;
    *p_cur_chunk_cols = cur_chunk_cols;
    *p_cur_chunk_runs = cur_chunk_runs;
    *p_tot_runs       = tot_runs;
    *p_tot_active     = tot_active;
    return true;
}

// Two-pass block-4 sparse mask scanner and pure-HVX compactor:
//   Pass 1: Pure HVX scan of mask stripes into block-4 runs (with configurable inactive
//           block-4 gap bridging) — ZERO mask copies, immediate O(1) bailout on dense blocks!
//   Pass 2: Only when Pass 1 succeeds within budget, compacts active mask columns into
//           vtcm_mask_dst (fast path when n_chunks fits in VTCM mask slots) or falls back
//           to L2-cached ddr_mask_dst (when n_chunks exceeds VTCM slots, e.g. speculative
//           verify M >= 4 with 5..64 chunks) using L1-staged 128-byte HVX accesses.
// Returns n_chunks (>= 1) on success (and stores chosen mask base in *out_mask_base),
// or 0 to fall back to the dense macro-block path.
static __attribute__((noinline)) uint32_t fa_scan_compact_sparse_runs(
        work_queue_t              hvx_queue,
        uint32_t                  n_hvx,
        dma_queue *               dma_q,
        const struct htp_tensor * mask,
        uint32_t                  q_start,
        uint32_t                  n_rows_q,
        uint32_t                  im3,
        uint32_t                  nek1,
        uint32_t                  Bc,
        uint32_t                  max_runs_per_chk,
        uint32_t                  max_active_budget,
        uint32_t                  gap_bridge_blk4,
        void *                    vtcm_stripe_scratch,
        size_t                    stripe_scratch_bytes,
        __fp16 *                  vtcm_mask_dst,
        size_t                    mask_dst_total_bytes,
        __fp16 *                  ddr_mask_dst,
        size_t                    ddr_mask_total_bytes,
        size_t                    mask_row_stride,
        fa_kv_run_t *             runs,
        uint16_t *                chunk_run_begin,
        uint16_t *                chunk_kv_rows,
        size_t *                  out_chunk_mask_elems,
        __fp16 **                 out_mask_base,
        uint32_t                  n_kv_blocks,
        uint16_t *                out_active_blocks,
        uint32_t *                out_block_all_zero,
        uint32_t *                out_n_active_blocks,
        bool *                    out_dense_scanned) {
    if (out_dense_scanned) {
        *out_dense_scanned = false;
    }
    if (!mask || n_rows_q == 0 || Bc == 0 || nek1 == 0 || max_runs_per_chk == 0) {
        return 0u;
    }

    const size_t chunk_mask_elems = (size_t) n_rows_q * mask_row_stride;
    const size_t chunk_mask_bytes = chunk_mask_elems * sizeof(__fp16);
    if (chunk_mask_bytes == 0) {
        return 0u;
    }
    const uint32_t vtcm_max_chunks = (vtcm_mask_dst && chunk_mask_bytes <= mask_dst_total_bytes)
        ? (uint32_t) (mask_dst_total_bytes / chunk_mask_bytes)
        : 0u;
    const uint32_t ddr_max_chunks = (ddr_mask_dst && chunk_mask_bytes <= ddr_mask_total_bytes)
        ? (uint32_t) (ddr_mask_total_bytes / chunk_mask_bytes)
        : 0u;
    const uint32_t max_chunks = MIN((uint32_t) FA_SPARSE_MAX_CHUNKS,
                                    MAX(vtcm_max_chunks, ddr_max_chunks));
    if (max_chunks == 0u) {
        return 0u;
    }

    const size_t max_row_stride_cap = MIN((stripe_scratch_bytes / n_rows_q) & ~(size_t) 127u,
                                          (size_t) DMA_MAX_2D_ROW_SIZE & ~(size_t) 127u);
    uint32_t     max_stripe_cols    = MIN((uint32_t) FA_SPARSE_MAX_STRIPE_COLS,
                                          (uint32_t) ((max_row_stride_cap / sizeof(__fp16)) & ~(size_t) 63u));
    if (max_stripe_cols < 64u || (n_rows_q > 1u && mask->nb[1] > DMA_MAX_2D_ROW_SIZE)) {
        return 0u;
    }

    const bool can_emit_blocks =
        out_active_blocks != NULL && out_block_all_zero != NULL &&
        out_n_active_blocks != NULL && out_dense_scanned != NULL &&
        n_kv_blocks > 1u && n_kv_blocks <= FA_MAX_KV_BLOCKS &&
        ((Bc & 63u) == 0u) && max_stripe_cols >= Bc;
    if (can_emit_blocks) {
        if (nek1 > max_stripe_cols) {
            max_stripe_cols = (max_stripe_cols / Bc) * Bc;
        }
        memset(out_block_all_zero, 0, ((size_t) ((n_kv_blocks + 31u) >> 5)) * sizeof(uint32_t));
    }

    const dma_addr_t m_row_base = mask->data +
                                  (dma_addr_t) q_start * mask->nb[1] +
                                  (dma_addr_t) im3 * mask->nb[3];

    // Multi-stripe (> max_stripe_cols) masks can still fit in the VTCM stripe scratch as
    // one contiguous 128B-aligned row-major block.  When they do, DMA the whole mask once
    // and keep it resident for both the scan and compaction passes.  Compaction then sees
    // a single stripe and can use the batched-row HVX vgather fast path, instead of
    // re-DMAing every stripe and falling back to the L1 worker.
    const size_t full_row_stride = hex_round_up((size_t) nek1 * sizeof(__fp16), 128u);
    const bool   retain_full_mask = (nek1 > max_stripe_cols) &&
        full_row_stride <= DMA_MAX_2D_ROW_SIZE &&
        full_row_stride <= stripe_scratch_bytes / n_rows_q;   // avoid 32-bit size_t multiply wrap
    if (retain_full_mask) {
        dma_queue_push(dma_q, dma_make_data(vtcm_stripe_scratch, m_row_base),
                       full_row_stride, mask->nb[1], (size_t) nek1 * sizeof(__fp16), n_rows_q);
        (void) dma_queue_pop(dma_q);   // wait for the whole-mask DMA before scanning
    }

    uint32_t cur_chunk      = 0u;
    uint32_t cur_chunk_cols = 0u;
    uint32_t cur_chunk_runs = 0u;
    uint32_t tot_runs       = 0u;
    uint32_t tot_active     = 0u;
    uint32_t n_stripes      = 0u;
    uint32_t n_dense_active = 0u;
    bool     sparse_ok      = true;
    const uint8_t * last_stripe_buf    = NULL;
    size_t          last_stripe_stride = 0u;
    uint32_t        last_col_base      = 0u;
    uint32_t        last_stripe_cols   = 0u;
    chunk_run_begin[0]                 = 0u;

    union {
        uint64_t u64[(FA_SPARSE_MAX_STRIPE_VECS + 4u) / 4u];
        uint16_t u16[FA_SPARSE_MAX_STRIPE_VECS + 4u];
    } blk4_buf;
    uint8_t vec_flags[FA_SPARSE_MAX_STRIPE_VECS];

    // Defer dense-block classification to the sparse bailout path when the complete mask is
    // already resident in VTCM: either a single stripe, or a retained multi-stripe mask.
    const bool defer_single_stripe_dense = can_emit_blocks &&
                                           (nek1 <= max_stripe_cols || retain_full_mask);

    // ---- Pass 1: multi-threaded HVX bitmap scan + 64-bit ctzll run coalescing ----
    for (uint32_t col_base = 0u; col_base < nek1; col_base += max_stripe_cols) {
        const uint32_t stripe_cols   = MIN(max_stripe_cols, nek1 - col_base);
        const size_t   stripe_bytes  = (size_t) stripe_cols * sizeof(__fp16);
        const size_t   stripe_stride = hex_round_up(stripe_bytes, 128);
        const uint32_t n_vecs        = (stripe_cols + 63u) >> 6;

        const dma_addr_t m_src = m_row_base + (dma_addr_t) col_base * sizeof(__fp16);
        const uint8_t * stripe_buf;
        size_t          scan_stride;
        if (retain_full_mask) {
            stripe_buf  = (const uint8_t *) vtcm_stripe_scratch + (size_t) col_base * sizeof(__fp16);
            scan_stride = full_row_stride;
        } else {
            dma_queue_push(dma_q, dma_make_data(vtcm_stripe_scratch, m_src),
                           stripe_stride, mask->nb[1], stripe_bytes, n_rows_q);
            stripe_buf  = (const uint8_t *) dma_queue_pop(dma_q).dst;
            scan_stride = stripe_stride;
        }

        last_stripe_buf    = stripe_buf;
        last_stripe_stride = scan_stride;
        last_col_base      = col_base;
        last_stripe_cols   = stripe_cols;
        n_stripes++;

        const bool eager_dense = can_emit_blocks && !defer_single_stripe_dense;
        fa_scan_stripe_args_t sargs = {
            stripe_buf, scan_stride, stripe_cols, n_rows_q, n_vecs,
            sparse_ok, eager_dense, blk4_buf.u16, vec_flags
        };
        const uint32_t n_pairs        = (n_vecs + 1u) >> 1;
        const uint32_t n_scan_threads = (hvx_queue != NULL && n_hvx > 1u && n_pairs >= 8u)
            ? MIN(n_hvx, n_pairs >> 2)
            : 1u;
        if (n_scan_threads > 1u) {
            work_queue_run(hvx_queue, fa_scan_stripe_thread, &sargs, n_scan_threads);
        } else {
            fa_scan_stripe_worker(&sargs, 0u, n_vecs);
        }

        if (eager_dense) {
            const uint32_t blk_begin = col_base / Bc;
            const uint32_t blk_end   = MIN(n_kv_blocks, blk_begin + (stripe_cols + Bc - 1u) / Bc);
            for (uint32_t blk = blk_begin; blk < blk_end; ++blk) {
                const uint32_t c_begin = (blk - blk_begin) * Bc;
                const uint32_t c_end   = MIN(c_begin + Bc, stripe_cols);
                const uint32_t v0      = c_begin >> 6;
                const uint32_t v1      = (c_end + 63u) >> 6;
                uint32_t       agg     = 0u;
                for (uint32_t vi = v0; vi < v1; ++vi) {
                    agg |= vec_flags[vi];
                }
                if (agg & 1u) {
                    out_active_blocks[n_dense_active++] = (uint16_t) blk;
                    if ((agg & 2u) == 0u) {
                        out_block_all_zero[blk >> 5] |= (1u << (blk & 31u));
                    }
                }
            }
        }

        if (!sparse_ok) {
            if (defer_single_stripe_dense) {
                break;   // dense block classification runs once from the resident mask below
            }
            continue;
        }

        // Zero trailing u16s to the next 64-bit word boundary (4 u16s = 64 block-4s = 256 cols).
        const uint32_t n_words = (n_vecs + 3u) >> 2;
        for (uint32_t vi = n_vecs; vi < (n_words << 2); ++vi) {
            blk4_buf.u16[vi] = 0u;
        }

        const uint64_t * const bmp = blk4_buf.u64;
        bool     in_run      = false;
        uint32_t run_start_b = 0u;
        uint32_t run_end_b   = 0u;

        // Inline fast-path for emitting a run without stack-arg call overhead to fa_append_sparse_run.
        // Falls back to fa_append_sparse_run only on chunk rollover / multi-chunk split.
        #define FA_EMIT_SPARSE_RUN(gstart_, rlen_)                                                     \
            do {                                                                                       \
                const uint32_t _gs = (gstart_);                                                        \
                const uint32_t _rl = (rlen_);                                                          \
                if (__builtin_expect(cur_chunk_runs < max_runs_per_chk &&                              \
                                     cur_chunk_cols + _rl <= Bc &&                                     \
                                     tot_runs < FA_SPARSE_MAX_RUNS &&                                  \
                                     tot_active + _rl < max_active_budget, 1)) {                       \
                    runs[tot_runs].start = _gs;                                                        \
                    runs[tot_runs].len   = (uint16_t) _rl;                                             \
                    runs[tot_runs].pad   = 0u;                                                         \
                    tot_runs++;                                                                        \
                    cur_chunk_runs++;                                                                  \
                    cur_chunk_cols += _rl;                                                             \
                    tot_active     += _rl;                                                             \
                } else if (!fa_append_sparse_run(_gs, _rl,                                             \
                                                 Bc, max_chunks, max_runs_per_chk, max_active_budget,  \
                                                 runs, chunk_run_begin, chunk_kv_rows,                 \
                                                 &cur_chunk, &cur_chunk_cols, &cur_chunk_runs,         \
                                                 &tot_runs, &tot_active)) {                            \
                    if (!can_emit_blocks) {                                                            \
                        return 0u;                                                                     \
                    }                                                                                  \
                    sparse_ok = false;                                                                 \
                }                                                                                      \
            } while (0)

        if (gap_bridge_blk4 <= 2u) {
            // Exact bitwise gap bridging (<= 2 zero bits) + O(runs) hardware ctzll extraction.
            for (uint32_t w = 0u; w < n_words && sparse_ok; ++w) {
                const uint64_t m  = bmp[w];
                uint64_t       bw = m;
                if (gap_bridge_blk4 >= 1u) {
                    const uint64_t prev1 = (w > 0u) ? (bmp[w - 1u] >> 63) : 0ull;
                    const uint64_t next1 = (w + 1u < n_words) ? (bmp[w + 1u] << 63) : 0ull;
                    const uint64_t shl1  = (m << 1) | prev1;
                    const uint64_t shr1  = (m >> 1) | next1;
                    bw |= (shl1 & shr1);
                    if (gap_bridge_blk4 == 2u) {
                        const uint64_t prev2 = (w > 0u) ? (bmp[w - 1u] >> 62) : 0ull;
                        const uint64_t next2 = (w + 1u < n_words) ? (bmp[w + 1u] << 62) : 0ull;
                        const uint64_t shl2  = (m << 2) | prev2;
                        const uint64_t shr2  = (m >> 2) | next2;
                        bw |= (shl1 & shr2) | (shl2 & shr1);
                    }
                }

                const uint32_t w_base = w << 6;
                if (bw == 0ull) {
                    if (in_run) {
                        const uint32_t cs = run_start_b << 2;
                        const uint32_t ce = MIN(run_end_b << 2, stripe_cols);
                        FA_EMIT_SPARSE_RUN(col_base + cs, ce - cs);
                        in_run = false;
                    }
                    continue;
                }
                if (bw == ~0ull) {
                    if (!in_run) {
                        run_start_b = w_base;
                        in_run      = true;
                    }
                    run_end_b = w_base + 64u;
                    const uint32_t cs = run_start_b << 2;
                    const uint32_t ce = MIN(run_end_b << 2, stripe_cols);
                    if (tot_active + (ce - cs) >= max_active_budget) {
                        if (!can_emit_blocks) {
                            return 0u;
                        }
                        sparse_ok = false;
                    }
                    continue;
                }

                uint32_t pos = 0u;
                if (in_run) {
                    if ((bw & 1ull) != 0ull) {
                        const uint32_t len1 = (uint32_t) __builtin_ctzll(~bw);
                        run_end_b = w_base + len1;
                        pos       = len1;
                    }
                    const uint32_t cs = run_start_b << 2;
                    const uint32_t ce = MIN(run_end_b << 2, stripe_cols);
                    FA_EMIT_SPARSE_RUN(col_base + cs, ce - cs);
                    if (!sparse_ok) {
                        break;
                    }
                    in_run = false;
                }

                uint64_t rem = bw >> pos;
                while (rem != 0ull) {
                    const uint32_t z0 = (uint32_t) __builtin_ctzll(rem);
                    pos += z0;
                    rem >>= z0;
                    if (rem == (~0ull >> pos)) {
                        // Run reaches bit 63 and may continue into w + 1.
                        run_start_b = w_base + pos;
                        run_end_b   = w_base + 64u;
                        in_run      = true;
                        const uint32_t cs = run_start_b << 2;
                        const uint32_t ce = MIN(run_end_b << 2, stripe_cols);
                        if (tot_active + (ce - cs) >= max_active_budget) {
                            if (!can_emit_blocks) {
                                return 0u;
                            }
                            sparse_ok = false;
                        }
                        break;
                    }
                    const uint32_t len1 = (uint32_t) __builtin_ctzll(~rem);
                    const uint32_t cs   = (w_base + pos) << 2;
                    const uint32_t ce   = MIN((w_base + pos + len1) << 2, stripe_cols);
                    FA_EMIT_SPARSE_RUN(col_base + cs, ce - cs);
                    if (!sparse_ok) {
                        break;
                    }
                    pos += len1;
                    rem >>= len1;
                }
            }
        } else {
            // General fallback for gap_bridge_blk4 > 2.
            for (uint32_t w = 0u; w < n_words && sparse_ok; ++w) {
                uint64_t m = bmp[w];
                const uint32_t w_base = w << 6;
                while (m != 0ull) {
                    const uint32_t b0 = w_base + (uint32_t) __builtin_ctzll(m);
                    m &= m - 1ull;
                    if (!in_run) {
                        run_start_b = b0;
                        run_end_b   = b0 + 1u;
                        in_run      = true;
                    } else if (b0 - run_end_b <= gap_bridge_blk4) {
                        run_end_b = b0 + 1u;
                    } else {
                        const uint32_t cs = run_start_b << 2;
                        const uint32_t ce = MIN(run_end_b << 2, stripe_cols);
                        FA_EMIT_SPARSE_RUN(col_base + cs, ce - cs);
                        if (!sparse_ok) {
                            break;
                        }
                        run_start_b = b0;
                        run_end_b   = b0 + 1u;
                    }
                }
            }
        }

        if (sparse_ok && in_run) {
            const uint32_t cs = run_start_b << 2;
            const uint32_t ce = MIN(run_end_b << 2, stripe_cols);
            FA_EMIT_SPARSE_RUN(col_base + cs, ce - cs);
        }
        #undef FA_EMIT_SPARSE_RUN
    }

    if (retain_full_mask) {
        // Compaction below now sees the complete retained mask as a single stripe.
        n_stripes          = 1u;
        last_stripe_buf    = (const uint8_t *) vtcm_stripe_scratch;
        last_stripe_stride = full_row_stride;
        last_col_base      = 0u;
        last_stripe_cols   = (uint32_t) nek1;
    }

    if (!sparse_ok) {
        if (can_emit_blocks) {
            if (defer_single_stripe_dense && last_stripe_buf != NULL) {
                n_dense_active = fa_emit_dense_blocks_from_stripe(
                    last_stripe_buf, last_stripe_stride, last_stripe_cols, n_rows_q,
                    Bc, n_kv_blocks, out_active_blocks, out_block_all_zero);
            }
            if (n_dense_active == 0u && n_kv_blocks > 0u) {
                out_active_blocks[0] = 0u;
                n_dense_active = 1u;
            }
            *out_n_active_blocks = n_dense_active;
            *out_dense_scanned   = true;
        }
        return 0u;
    }

    *out_chunk_mask_elems = chunk_mask_elems;

    if (tot_runs == 0u) {
        // All-(-inf) sub-block: emit 1 dummy run with -inf mask via HVX vector store.
        __fp16 * const   active_mask_dst = (1u <= vtcm_max_chunks) ? vtcm_mask_dst : ddr_mask_dst;
        const uint32_t   dummy_len       = MIN(4u, nek1);
        const HVX_Vector v_ninf          = Q6_Vh_vsplat_R(0xfc00);
        runs[0].start                    = 0u;
        runs[0].len                      = (uint16_t) dummy_len;
        runs[0].pad                      = 0u;
        chunk_run_begin[0]               = 0u;
        chunk_run_begin[1]               = 1u;
        chunk_kv_rows[0]                 = (uint16_t) dummy_len;
        for (uint32_t r = 0u; r < n_rows_q; ++r) {
            *(HVX_Vector *) (active_mask_dst + (size_t) r * mask_row_stride) = v_ninf;
        }
        if (out_mask_base) {
            *out_mask_base = active_mask_dst;
        }
        return 1u;
    }

    chunk_kv_rows[cur_chunk]   = (uint16_t) cur_chunk_cols;
    cur_chunk++;
    chunk_run_begin[cur_chunk] = (uint16_t) tot_runs;

    __fp16 * const active_mask_dst = (cur_chunk <= vtcm_max_chunks) ? vtcm_mask_dst : ddr_mask_dst;
    if (out_mask_base) {
        *out_mask_base = active_mask_dst;
    }

    // ---- Pass 2: batched-row HVX vgather compaction (single-stripe) or L1D fallback (multi-stripe) ----
    // Stage vgather targets in the unused low-VTCM tail of vtcm_stripe_scratch (same VTCM window
    // as stripe_buf) so vgather works identically for both VTCM (>2 MiB offsets) and DDR destinations.
    const uint32_t n_vg_threads = (hvx_queue != NULL && n_hvx > 1u && cur_chunk > 1u)
        ? MIN(n_hvx, cur_chunk)
        : 1u;
    const size_t stripe_used_bytes    = (size_t) n_rows_q * last_stripe_stride;
    const size_t gather_scratch_bytes = (size_t) n_vg_threads * n_rows_q * 128u;
    __fp16 * const gather_scratch     = (__fp16 *) ((uint8_t *) vtcm_stripe_scratch + stripe_used_bytes);
    // HVX vgather requires source and target inside the same 4 MiB VTCM TLB page; if a
    // retained 128K+ mask spans a 4 MiB boundary, keep single-pass DMA and use the L1D worker.
    const bool   same_vgather_page    = (gather_scratch_bytes > 0u) &&
        (((uintptr_t) last_stripe_buf) >> 22) ==
        (((uintptr_t) gather_scratch + gather_scratch_bytes - 1u) >> 22);
    const bool   use_vgather          = (n_stripes == 1u) &&
        (last_stripe_stride >= 128u) &&
        ((Bc & 1u) == 0u) &&
        ((mask_row_stride & 63u) == 0u) &&
        (stripe_used_bytes + gather_scratch_bytes <= stripe_scratch_bytes) &&
        same_vgather_page;

    if (use_vgather) {
        fa_compact_mask_args_t cargs  = {
            last_stripe_buf, last_stripe_stride, last_col_base, last_col_base + last_stripe_cols,
            n_rows_q, active_mask_dst, gather_scratch,
            mask_row_stride, chunk_mask_elems, cur_chunk, runs, chunk_run_begin,
            false, true
        };
        if (n_vg_threads > 1u) {
            work_queue_run(hvx_queue, fa_compact_mask_stripe_thread, &cargs, n_vg_threads);
        } else {
            fa_compact_mask_vgather_worker(&cargs, 0u, 0u, cur_chunk);
        }
        return cur_chunk;
    }

    const bool     split_by_chunk    = (n_rows_q < 4u && cur_chunk > 1u);
    const uint32_t n_compact_threads = (hvx_queue != NULL && n_hvx > 1u)
        ? (split_by_chunk ? MIN(n_hvx, n_rows_q * cur_chunk) : ((n_rows_q >= 2u) ? MIN(n_hvx, n_rows_q) : 1u))
        : 1u;

    if (n_stripes == 1u) {
        fa_compact_mask_args_t cargs = {
            last_stripe_buf, last_stripe_stride, last_col_base, last_col_base + last_stripe_cols,
            n_rows_q, active_mask_dst, NULL, mask_row_stride, chunk_mask_elems, cur_chunk, runs, chunk_run_begin,
            split_by_chunk, false
        };
        if (n_compact_threads > 1u) {
            work_queue_run(hvx_queue, fa_compact_mask_stripe_thread, &cargs, n_compact_threads);
        } else {
            fa_compact_mask_stripe_worker(&cargs, 0u, n_rows_q, 0u, cur_chunk);
        }
    } else {
        // Multi-stripe path (e.g. 32K..128K): re-DMA only stripes that contain at least 1 run.
        uint32_t run_cursor = 0u;
        for (uint32_t col_base = 0u; col_base < nek1; col_base += max_stripe_cols) {
            const uint32_t stripe_cols = MIN(max_stripe_cols, nek1 - col_base);
            const uint32_t col_end     = col_base + stripe_cols;
            // runs[] is strictly ascending and non-overlapping; skip stripes with no intersecting run.
            while (run_cursor < tot_runs && runs[run_cursor].start + runs[run_cursor].len <= col_base) {
                run_cursor++;
            }
            if (run_cursor >= tot_runs) {
                break;
            }
            if (runs[run_cursor].start >= col_end) {
                continue;
            }
            const size_t     stripe_bytes  = (size_t) stripe_cols * sizeof(__fp16);
            const size_t     stripe_stride = hex_round_up(stripe_bytes, 128);
            const dma_addr_t m_src         = m_row_base + (dma_addr_t) col_base * sizeof(__fp16);
            dma_queue_push(dma_q, dma_make_data(vtcm_stripe_scratch, m_src),
                           stripe_stride, mask->nb[1], stripe_bytes, n_rows_q);
            const uint8_t * stripe_buf = (const uint8_t *) dma_queue_pop(dma_q).dst;

            fa_compact_mask_args_t cargs = {
                stripe_buf, stripe_stride, col_base, col_end,
                n_rows_q, active_mask_dst, NULL, mask_row_stride, chunk_mask_elems, cur_chunk, runs, chunk_run_begin,
                split_by_chunk, false
            };
            if (n_compact_threads > 1u) {
                work_queue_run(hvx_queue, fa_compact_mask_stripe_thread, &cargs, n_compact_threads);
            } else {
                fa_compact_mask_stripe_worker(&cargs, 0u, n_rows_q, 0u, cur_chunk);
            }
        }
    }

    return cur_chunk;
}

// Keep Q8_0 block dequant out-of-line so its vdelta/vrdelta control vectors and
// specialized branches do not inflate HVX register pressure inside the hot FA compute loops.
static __attribute__((noinline)) void fa_hvx_dequant_q8_0_block(
        uint8_t * base, size_t row_stride, uint32_t nrows, uint32_t n) {
    hvx_dequantize_block_q8_0_f16(base, row_stride, nrows, n);
}

static __attribute__((noinline)) void fa_hmx_interleave_k_q8_0(
        __fp16 * restrict vtcm_dst,
        const uint8_t * restrict vtcm_src,
        uint32_t n_cols,
        uint32_t k,
        size_t src_stride_bytes,
        uint32_t start_row,
        uint32_t end_row) {
    hmx_fa_interleave_k_q8_0_to_tiles(vtcm_dst, vtcm_src, n_cols, k, src_stride_bytes, start_row, end_row);
}

static __attribute__((noinline)) void fa_hmx_interleave_v_q8_0(
        __fp16 * restrict tiles_out,
        const uint8_t * restrict src,
        uint32_t n_rows,
        uint32_t head_dim,
        size_t src_stride_bytes,
        uint32_t n_row_tiles,
        uint32_t start_row,
        uint32_t end_row) {
    hmx_fa_interleave_v_q8_0_to_tiles(tiles_out, src, n_rows, head_dim, src_stride_bytes, n_row_tiles, start_row, end_row);
}

// Keep Q4_0 block dequant and fused HMX interleave strictly out-of-line (PR #81/#232 discipline)
// so HVX register pressure inside hot F16/Q8_0 FlashAttention loops stays completely unchanged.
static __attribute__((noinline)) void fa_hvx_dequant_q4_0_block(
        uint8_t * base, size_t row_stride, uint32_t nrows, uint32_t n) {
    hvx_dequantize_block_q4_0_f16(base, row_stride, nrows, n);
}

static __attribute__((noinline)) void fa_hmx_interleave_k_q4_0(
        __fp16 * restrict vtcm_dst,
        const uint8_t * restrict vtcm_src,
        uint32_t n_cols,
        uint32_t k,
        size_t src_stride_bytes,
        uint32_t start_row,
        uint32_t end_row) {
    hmx_fa_interleave_k_q4_0_to_tiles(vtcm_dst, vtcm_src, n_cols, k, src_stride_bytes, start_row, end_row);
}

static __attribute__((noinline)) void fa_hmx_interleave_v_q4_0(
        __fp16 * restrict tiles_out,
        const uint8_t * restrict src,
        uint32_t n_rows,
        uint32_t head_dim,
        size_t src_stride_bytes,
        uint32_t n_row_tiles,
        uint32_t start_row,
        uint32_t end_row) {
    hmx_fa_interleave_v_q4_0_to_tiles(tiles_out, src, n_rows, head_dim, src_stride_bytes, n_row_tiles, start_row, end_row);
}

static __attribute__((noinline)) void fa_hvx_dequant_tq4_0_block(
        uint8_t * base, size_t row_stride, uint32_t nrows, uint32_t n) {
    hvx_dequantize_block_tq4_0_f16(base, row_stride, nrows, n);
}

static __attribute__((noinline)) void fa_hvx_dequant_tq3_0_block(
        uint8_t * base, size_t row_stride, uint32_t nrows, uint32_t n) {
    hvx_dequantize_block_tq3_0_f16(base, row_stride, nrows, n);
}

static __attribute__((noinline)) void fa_hmx_interleave_k_tq4_0(
        __fp16 * restrict vtcm_dst,
        const uint8_t * restrict vtcm_src,
        uint32_t n_cols,
        uint32_t k,
        size_t src_stride_bytes,
        uint32_t start_row,
        uint32_t end_row) {
    hmx_fa_interleave_k_tq4_0_to_tiles(vtcm_dst, vtcm_src, n_cols, k, src_stride_bytes, start_row, end_row);
}

static __attribute__((noinline)) void fa_hmx_interleave_v_tq4_0(
        __fp16 * restrict tiles_out,
        const uint8_t * restrict src,
        uint32_t n_rows,
        uint32_t head_dim,
        size_t src_stride_bytes,
        uint32_t n_row_tiles,
        uint32_t start_row,
        uint32_t end_row) {
    hmx_fa_interleave_v_tq4_0_to_tiles(tiles_out, src, n_rows, head_dim, src_stride_bytes, n_row_tiles, start_row, end_row);
}

static __attribute__((noinline)) void fa_hmx_interleave_k_tq3_0(
        __fp16 * restrict vtcm_dst,
        const uint8_t * restrict vtcm_src,
        uint32_t n_cols,
        uint32_t k,
        size_t src_stride_bytes,
        uint32_t start_row,
        uint32_t end_row) {
    hmx_fa_interleave_k_tq3_0_to_tiles(vtcm_dst, vtcm_src, n_cols, k, src_stride_bytes, start_row, end_row);
}

static __attribute__((noinline)) void fa_hmx_interleave_v_tq3_0(
        __fp16 * restrict tiles_out,
        const uint8_t * restrict src,
        uint32_t n_rows,
        uint32_t head_dim,
        size_t src_stride_bytes,
        uint32_t n_row_tiles,
        uint32_t start_row,
        uint32_t end_row) {
    hmx_fa_interleave_v_tq3_0_to_tiles(tiles_out, src, n_rows, head_dim, src_stride_bytes, n_row_tiles, start_row, end_row);
}

static __attribute__((noinline)) HVX_Vector fa_hvx_dot_f16_f16_aa_rx32(
        const void * restrict y,
        const uint8_t * restrict x,
        size_t stride_x,
        size_t n,
        float s) {
    return hvx_dot_f16_f16_aa_rx32(y, x, stride_x, n, s);
}

static __attribute__((noinline)) void fa_hvx_v_acc_block(
        float * restrict VKQ32,
        const uint8_t * restrict v_base,
        uint32_t size_v_row_padded,
        uint32_t DV,
        uint32_t current_block_size,
        HVX_Vector P,
        HVX_Vector ms_vec) {
    const uint32_t  stride_v2 = size_v_row_padded * 2u;
    const uint32_t  n_pairs   = current_block_size & ~1u;
    const uint8_t * v_ptr     = v_base;

    // For DV=64/128/256, deal VKQ32 into (even, odd) lanes once via vdeal(-4) and accumulate
    // unshuffled V rows directly in Vqf32, then restore via vshuff(-4) once on exit.
    // Eliminates every per-row Q6_Vh_vshuff_Vh (256->0 per head at DV=256), removes the
    // odd-tail branch from loop0, and replaces 512->8 Vqf32->Vsf conversions per block.
    if (DV == 64) {
        HVX_VectorPair vkq0 = *((const HVX_VectorPair *) VKQ32);
        vkq0 = Q6_W_vdeal_VVR(Q6_V_hi_W(vkq0), Q6_V_lo_W(vkq0), -4);
        vkq0 = Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq0), ms_vec),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq0), ms_vec)
        );

        for (uint32_t j = 0; j < n_pairs; j += 2) {
            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
            HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
            const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
            const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + size_v_row_padded);
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, vx0[0], S0);
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, vx1[0], S1);
            v_ptr += stride_v2;
        }
        if (current_block_size & 1u) {
            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, n_pairs * 2));
            const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, vx0[0], S0);
        }

        vkq0 = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq0)),
                               Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq0)), -4);
        *((HVX_VectorPair *) VKQ32) = vkq0;
    } else if (DV == 128) {
        HVX_VectorPair vkq0 = ((const HVX_VectorPair *) VKQ32)[0];
        HVX_VectorPair vkq1 = ((const HVX_VectorPair *) VKQ32)[1];
        vkq0 = Q6_W_vdeal_VVR(Q6_V_hi_W(vkq0), Q6_V_lo_W(vkq0), -4);
        vkq1 = Q6_W_vdeal_VVR(Q6_V_hi_W(vkq1), Q6_V_lo_W(vkq1), -4);
        vkq0 = Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq0), ms_vec),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq0), ms_vec)
        );
        vkq1 = Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq1), ms_vec),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq1), ms_vec)
        );

        for (uint32_t j = 0; j < n_pairs; j += 2) {
            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
            HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
            const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
            const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + size_v_row_padded);
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, vx0[0], S0);
            vkq1 = fa_hvx_qf32_mpyacc(vkq1, vx0[1], S0);
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, vx1[0], S1);
            vkq1 = fa_hvx_qf32_mpyacc(vkq1, vx1[1], S1);
            v_ptr += stride_v2;
        }
        if (current_block_size & 1u) {
            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, n_pairs * 2));
            const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, vx0[0], S0);
            vkq1 = fa_hvx_qf32_mpyacc(vkq1, vx0[1], S0);
        }

        ((HVX_VectorPair *) VKQ32)[0] = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq0)),
                                                        Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq0)), -4);
        ((HVX_VectorPair *) VKQ32)[1] = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq1)),
                                                        Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq1)), -4);
    } else if (DV == 256) {
        HVX_VectorPair vkq0 = ((const HVX_VectorPair *) VKQ32)[0];
        HVX_VectorPair vkq1 = ((const HVX_VectorPair *) VKQ32)[1];
        HVX_VectorPair vkq2 = ((const HVX_VectorPair *) VKQ32)[2];
        HVX_VectorPair vkq3 = ((const HVX_VectorPair *) VKQ32)[3];
        vkq0 = Q6_W_vdeal_VVR(Q6_V_hi_W(vkq0), Q6_V_lo_W(vkq0), -4);
        vkq1 = Q6_W_vdeal_VVR(Q6_V_hi_W(vkq1), Q6_V_lo_W(vkq1), -4);
        vkq2 = Q6_W_vdeal_VVR(Q6_V_hi_W(vkq2), Q6_V_lo_W(vkq2), -4);
        vkq3 = Q6_W_vdeal_VVR(Q6_V_hi_W(vkq3), Q6_V_lo_W(vkq3), -4);
        vkq0 = Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq0), ms_vec),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq0), ms_vec)
        );
        vkq1 = Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq1), ms_vec),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq1), ms_vec)
        );
        vkq2 = Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq2), ms_vec),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq2), ms_vec)
        );
        vkq3 = Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq3), ms_vec),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq3), ms_vec)
        );

        // DV=256 already has 4 independent pairs (8 FP32 accumulators) per V row, so 1 row/iter
        // saturates HVX issue width without odd-tail branching and keeps 0 HVX spills on v73-v85.
        for (uint32_t j = 0; j < current_block_size; ++j) {
            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
            const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, vx0[0], S0);
            vkq1 = fa_hvx_qf32_mpyacc(vkq1, vx0[1], S0);
            vkq2 = fa_hvx_qf32_mpyacc(vkq2, vx0[2], S0);
            vkq3 = fa_hvx_qf32_mpyacc(vkq3, vx0[3], S0);
            v_ptr += size_v_row_padded;
        }

        ((HVX_VectorPair *) VKQ32)[0] = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq0)),
                                                        Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq0)), -4);
        ((HVX_VectorPair *) VKQ32)[1] = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq1)),
                                                        Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq1)), -4);
        ((HVX_VectorPair *) VKQ32)[2] = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq2)),
                                                        Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq2)), -4);
        ((HVX_VectorPair *) VKQ32)[3] = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq3)),
                                                        Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq3)), -4);
    } else {
        hvx_scale_vec_f32_inplace((uint8_t *) VKQ32, DV, ms_vec);

        for (uint32_t j = 0; j < n_pairs; j += 2) {
            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
            HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));

            hvx_mad_f32_f16_aa_rx2_vec(VKQ32, v_ptr, v_ptr + size_v_row_padded, S0, S1, DV);
            v_ptr += stride_v2;
        }
        if (current_block_size & 1u) {
            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, n_pairs * 2));
            hvx_mad_f32_f16_aa_vec(VKQ32, v_ptr, S0, DV);
        }
    }
}

static __attribute__((noinline)) float fa_hvx_apply_sink(
        float * restrict VKQ32,
        uint32_t DV,
        float M,
        float S,
        float s) {
    if (s > M) {
        HVX_Vector diff_vec = hvx_vec_splat_f32(M - s);
        HVX_Vector ms_vec   = hvx_vec_exp_f32(diff_vec);
        hvx_scale_vec_f32_inplace((uint8_t *) VKQ32, DV, ms_vec);
        return S * hvx_vec_get_f32(ms_vec) + 1.0f;
    }
    HVX_Vector diff_vec = hvx_vec_splat_f32(s - M);
    return S + hvx_vec_get_f32(hvx_vec_exp_f32(diff_vec));
}

static __attribute__((noinline)) void fa_hvx_zero_f32_aa(float * restrict dst, uint32_t DV) {
    hvx_splat_f32_a((uint8_t *) dst, 0, DV);
}

static __attribute__((noinline)) void fa_hvx_acc_weighted_f32_aa(
        float * restrict acc,
        const float * restrict src,
        uint32_t DV,
        float w) {
    const HVX_Vector vw = hvx_vec_splat_f32(w);
    const uint32_t nvec = DV / 32u;
    const uint32_t rem  = DV % 32u;
    HVX_Vector * restrict va = (HVX_Vector *) acc;
    const HVX_Vector * restrict vs = (const HVX_Vector *) src;
    for (uint32_t i = 0; i < nvec; ++i) {
        va[i] = HVX_OP_ADD_F32(va[i], HVX_OP_MUL_F32(vs[i], vw));
    }
    if (rem > 0u) {
        HVX_VectorPred q = Q6_Q_vsetq_R(rem * sizeof(float));
        HVX_Vector res = HVX_OP_ADD_F32(va[nvec], HVX_OP_MUL_F32(vs[nvec], vw));
        va[nvec] = Q6_V_vmux_QVV(q, res, va[nvec]);
    }
}

static __attribute__((noinline)) void fa_hvx_finalize_and_store_row(
        const struct htp_fa_context * factx,
        const struct htp_tensor * dst,
        uint32_t r_iq1,
        uint32_t r_iq2,
        uint32_t r_iq3,
        float M,
        float S,
        float * restrict VKQ32,
        uint32_t DV) {
    const struct htp_ops_context * octx  = factx->octx;
    const struct htp_tensor *      sinks = octx->src[4];
    const uint32_t                 neq2  = octx->src[0]->ne[2];

    if (factx->emit_qsa_stats && sinks) {
#ifdef HTP_OPS_CONTEXT_HAS_DSTS
        const struct htp_tensor * dst_stats = octx->dsts[1];
#else
        const struct htp_tensor * dst_stats = NULL;
#endif
        if (dst_stats) {
            const float s_sink = factx->spad_sinks[r_iq2];
            float w_kv;
            if (s_sink > M) {
                const float d = M - s_sink;
                if (d < -80.0f || !(S > 0.0f)) {
                    w_kv = 1.0e-6f;
                } else {
                    const float sm = S * expf(d);
                    w_kv = sm / (sm + 1.0f);
                }
            } else {
                const float d = s_sink - M;
                if (!(S > 0.0f)) {
                    w_kv = 1.0e-6f;
                } else if (d < -80.0f) {
                    w_kv = 1.0f - 1.0e-6f;
                } else {
                    const float es = expf(d);
                    w_kv = S / (S + es);
                }
            }
            if (w_kv < 1.0e-6f) w_kv = 1.0e-6f;
            if (w_kv > 1.0f - 1.0e-6f) w_kv = 1.0f - 1.0e-6f;
            const float p_sink   = 1.0f - w_kv;
            const float lse_kv   = s_sink + logf(w_kv / p_sink);
            const float tanh_lse = tanhf(0.1f * lse_kv);
            float * srow = (float *) ((uint8_t *) (uintptr_t) dst_stats->data + (size_t) r_iq1 * dst_stats->nb[1]);
            srow[r_iq2]        = p_sink;
            srow[neq2 + r_iq2] = tanh_lse;
        }
    }

    if (sinks) {
        S = fa_hvx_apply_sink(VKQ32, DV, M, S, factx->spad_sinks[r_iq2]);
    }

    const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
    hvx_scale_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, S_inv);

    uint8_t * dst_ptr = (uint8_t *) dst->data + r_iq2 * dst->nb[1] + r_iq1 * dst->nb[2] + r_iq3 * dst->nb[3];

    if (dst->type == HTP_TYPE_F32) {
        hvx_copy_f32_ua(dst_ptr, (uint8_t *) VKQ32, DV);
    } else if (dst->type == HTP_TYPE_F16) {
        hvx_copy_f16_f32_ua(dst_ptr, (uint8_t *) VKQ32, DV);
    }
}

static __attribute__((noinline)) HVX_Vector fa_hvx_apply_softcap_f16(HVX_Vector scores_f16, uint16_t softcap_f16_bits) {
    scores_f16 = hvx_vec_tanh_f16(scores_f16);
    return hvx_vec_mul_f16_f16(scores_f16, Q6_Vh_vsplat_R(softcap_f16_bits));
}

static inline HVX_Vector fa_hvx_reduce_combine_sf(HVX_Vector lo, HVX_Vector hi, int rt) {
    const HVX_VectorPair p = Q6_W_vshuff_VVR(hi, lo, rt);
    return HVX_OP_ADD_F32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static inline HVX_Vector fa_hvx_reduce8_sf(const HVX_Vector * restrict p, HVX_Vector vs) {
    const HVX_Vector a0 = fa_hvx_reduce_combine_sf(p[0], p[1], 16);
    const HVX_Vector a1 = fa_hvx_reduce_combine_sf(p[2], p[3], 16);
    const HVX_Vector a2 = fa_hvx_reduce_combine_sf(p[4], p[5], 16);
    const HVX_Vector a3 = fa_hvx_reduce_combine_sf(p[6], p[7], 16);
    const HVX_Vector b0 = fa_hvx_reduce_combine_sf(a0, a1, 32);
    const HVX_Vector b1 = fa_hvx_reduce_combine_sf(a2, a3, 32);
    return HVX_OP_MUL_F32(fa_hvx_reduce_combine_sf(b0, b1, 64), vs);
}

static inline void fa_hvx_dot_1k_4q_sf_d128(
        const uint8_t * restrict kp,
        HVX_Vector q0_0, HVX_Vector q0_1, HVX_Vector q1_0, HVX_Vector q1_1,
        HVX_Vector q2_0, HVX_Vector q2_1, HVX_Vector q3_0, HVX_Vector q3_1,
        HVX_Vector * s0, HVX_Vector * s1, HVX_Vector * s2, HVX_Vector * s3) {
    const HVX_Vector * restrict vk = (const HVX_Vector * restrict) kp;
    const HVX_Vector k0 = vk[0], k1 = vk[1];

    HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(k0, q0_0);
    HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(k0, q1_0);
    HVX_VectorPair m2 = Q6_Wqf32_vmpy_VhfVhf(k0, q2_0);
    HVX_VectorPair m3 = Q6_Wqf32_vmpy_VhfVhf(k0, q3_0);
    HVX_Vector r0_lo = Q6_V_lo_W(m0), r0_hi = Q6_V_hi_W(m0);
    HVX_Vector r1_lo = Q6_V_lo_W(m1), r1_hi = Q6_V_hi_W(m1);
    HVX_Vector r2_lo = Q6_V_lo_W(m2), r2_hi = Q6_V_hi_W(m2);
    HVX_Vector r3_lo = Q6_V_lo_W(m3), r3_hi = Q6_V_hi_W(m3);

    m0 = Q6_Wqf32_vmpy_VhfVhf(k1, q0_1);
    m1 = Q6_Wqf32_vmpy_VhfVhf(k1, q1_1);
    m2 = Q6_Wqf32_vmpy_VhfVhf(k1, q2_1);
    m3 = Q6_Wqf32_vmpy_VhfVhf(k1, q3_1);
    r0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r0_lo, Q6_V_lo_W(m0));
    r0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r0_hi, Q6_V_hi_W(m0));
    r1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r1_lo, Q6_V_lo_W(m1));
    r1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r1_hi, Q6_V_hi_W(m1));
    r2_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r2_lo, Q6_V_lo_W(m2));
    r2_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r2_hi, Q6_V_hi_W(m2));
    r3_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r3_lo, Q6_V_lo_W(m3));
    r3_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r3_hi, Q6_V_hi_W(m3));

    *s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r0_lo, r0_hi));
    *s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r1_lo, r1_hi));
    *s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r2_lo, r2_hi));
    *s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r3_lo, r3_hi));
}

// 4-head shared-K QK dot product for DK=128, up to 64 keys (0-ULP FP32, 0 HVX spills).
// Loads each K row once across 4 GQA heads and 2-stage software-pipelines the 4-head
// vshuff(4)/vshuff(8) packing of key j-1 against the vmpy/vadd of key j.
static __attribute__((noinline)) void fa_hvx_dot_4q_rx64_d128(
        HVX_Vector * restrict scores_f16,
        HVX_Vector * restrict scr,
        const uint8_t * restrict q0, const uint8_t * restrict q1,
        const uint8_t * restrict q2, const uint8_t * restrict q3,
        const uint8_t * restrict k_base, size_t stride_k, uint32_t bs, float s) {
    if (bs == 0u) {
        const HVX_Vector z = Q6_V_vzero();
        scores_f16[0] = z; scores_f16[1] = z; scores_f16[2] = z; scores_f16[3] = z;
        return;
    }

    const HVX_Vector q0_0 = ((const HVX_Vector *) q0)[0], q0_1 = ((const HVX_Vector *) q0)[1];
    const HVX_Vector q1_0 = ((const HVX_Vector *) q1)[0], q1_1 = ((const HVX_Vector *) q1)[1];
    const HVX_Vector q2_0 = ((const HVX_Vector *) q2)[0], q2_1 = ((const HVX_Vector *) q2)[1];
    const HVX_Vector q3_0 = ((const HVX_Vector *) q3)[0], q3_1 = ((const HVX_Vector *) q3)[1];
    const HVX_Vector vs   = hvx_vec_splat_f32(s);

    HVX_Vector ps0, ps1, ps2, ps3;
    fa_hvx_dot_1k_4q_sf_d128(k_base, q0_0, q0_1, q1_0, q1_1, q2_0, q2_1, q3_0, q3_1, &ps0, &ps1, &ps2, &ps3);
    const uint8_t * kp = k_base + stride_k;

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t j = 1u; j < bs; ++j) {
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(ps1, ps0, 4);
        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(ps3, ps2, 4);

        const HVX_Vector * restrict vk = (const HVX_Vector * restrict) kp;
        const HVX_Vector k0 = vk[0], k1 = vk[1];

        HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(k0, q0_0);
        HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(k0, q1_0);
        const HVX_Vector a01 = HVX_OP_ADD_F32(Q6_V_lo_W(p01), Q6_V_hi_W(p01));
        const HVX_Vector a23 = HVX_OP_ADD_F32(Q6_V_lo_W(p23), Q6_V_hi_W(p23));

        HVX_VectorPair m2 = Q6_Wqf32_vmpy_VhfVhf(k0, q2_0);
        HVX_VectorPair m3 = Q6_Wqf32_vmpy_VhfVhf(k0, q3_0);
        HVX_Vector r0_lo = Q6_V_lo_W(m0), r0_hi = Q6_V_hi_W(m0);
        HVX_Vector r1_lo = Q6_V_lo_W(m1), r1_hi = Q6_V_hi_W(m1);
        HVX_Vector r2_lo = Q6_V_lo_W(m2), r2_hi = Q6_V_hi_W(m2);
        HVX_Vector r3_lo = Q6_V_lo_W(m3), r3_hi = Q6_V_hi_W(m3);

        const HVX_VectorPair p0123 = Q6_W_vshuff_VVR(a23, a01, 8);

#if __HVX_ARCH__ == 79
        // Only v79 spills a Q vector on each key with the forward head order
        // in Hexagon Clang 21.0.04. Keep the existing schedule elsewhere.
        m3 = Q6_Wqf32_vmpy_VhfVhf(k1, q3_1);
        m2 = Q6_Wqf32_vmpy_VhfVhf(k1, q2_1);
        m1 = Q6_Wqf32_vmpy_VhfVhf(k1, q1_1);
        m0 = Q6_Wqf32_vmpy_VhfVhf(k1, q0_1);
#else
        m0 = Q6_Wqf32_vmpy_VhfVhf(k1, q0_1);
        m1 = Q6_Wqf32_vmpy_VhfVhf(k1, q1_1);
        m2 = Q6_Wqf32_vmpy_VhfVhf(k1, q2_1);
        m3 = Q6_Wqf32_vmpy_VhfVhf(k1, q3_1);
#endif
        scr[j - 1u] = HVX_OP_ADD_F32(Q6_V_lo_W(p0123), Q6_V_hi_W(p0123));

        r0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r0_lo, Q6_V_lo_W(m0));
        r0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r0_hi, Q6_V_hi_W(m0));
        r1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r1_lo, Q6_V_lo_W(m1));
        r1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r1_hi, Q6_V_hi_W(m1));
        r2_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r2_lo, Q6_V_lo_W(m2));
        r2_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r2_hi, Q6_V_hi_W(m2));
        r3_lo = Q6_Vqf32_vadd_Vqf32Vqf32(r3_lo, Q6_V_lo_W(m3));
        r3_hi = Q6_Vqf32_vadd_Vqf32Vqf32(r3_hi, Q6_V_hi_W(m3));

        ps0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r0_lo, r0_hi));
        ps1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r1_lo, r1_hi));
        ps2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r2_lo, r2_hi));
        ps3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r3_lo, r3_hi));
        kp += stride_k;
    }

    {
        const HVX_VectorPair p01   = Q6_W_vshuff_VVR(ps1, ps0, 4);
        const HVX_VectorPair p23   = Q6_W_vshuff_VVR(ps3, ps2, 4);
        const HVX_Vector     a01   = HVX_OP_ADD_F32(Q6_V_lo_W(p01), Q6_V_hi_W(p01));
        const HVX_Vector     a23   = HVX_OP_ADD_F32(Q6_V_lo_W(p23), Q6_V_hi_W(p23));
        const HVX_VectorPair p0123 = Q6_W_vshuff_VVR(a23, a01, 8);
        scr[bs - 1u] = HVX_OP_ADD_F32(Q6_V_lo_W(p0123), Q6_V_hi_W(p0123));
    }

    const uint32_t pad_end = (bs <= 32u) ? 32u : 64u;
    const HVX_Vector zero  = Q6_V_vzero();
    for (uint32_t j = bs; j < pad_end; ++j) {
        scr[j] = zero;
    }

    const uint32_t n_quads = (bs <= 32u) ? 4u : 8u;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t k = 0u; k < n_quads; ++k) {
        scr[k] = fa_hvx_reduce8_sf(scr + 8u * k, vs);
    }

    const HVX_VectorPair e01  = Q6_W_vdeal_VVR(scr[1], scr[0], -4);
    const HVX_VectorPair e23  = Q6_W_vdeal_VVR(scr[3], scr[2], -4);
    const HVX_VectorPair lo02 = Q6_W_vdeal_VVR(Q6_V_lo_W(e23), Q6_V_lo_W(e01), -4);
    const HVX_VectorPair lo13 = Q6_W_vdeal_VVR(Q6_V_hi_W(e23), Q6_V_hi_W(e01), -4);

    HVX_Vector hi0 = zero, hi1 = zero, hi2 = zero, hi3 = zero;
    if (bs > 32u) {
        const HVX_VectorPair e45  = Q6_W_vdeal_VVR(scr[5], scr[4], -4);
        const HVX_VectorPair e67  = Q6_W_vdeal_VVR(scr[7], scr[6], -4);
        const HVX_VectorPair hi02 = Q6_W_vdeal_VVR(Q6_V_lo_W(e67), Q6_V_lo_W(e45), -4);
        const HVX_VectorPair hi13 = Q6_W_vdeal_VVR(Q6_V_hi_W(e67), Q6_V_hi_W(e45), -4);
        hi0 = Q6_V_lo_W(hi02);
        hi1 = Q6_V_lo_W(hi13);
        hi2 = Q6_V_hi_W(hi02);
        hi3 = Q6_V_hi_W(hi13);
    }

    scores_f16[0] = hvx_vec_f32_to_f16(Q6_V_lo_W(lo02), hi0);
    scores_f16[1] = hvx_vec_f32_to_f16(Q6_V_lo_W(lo13), hi1);
    scores_f16[2] = hvx_vec_f32_to_f16(Q6_V_hi_W(lo02), hi2);
    scores_f16[3] = hvx_vec_f32_to_f16(Q6_V_hi_W(lo13), hi3);
}

// 4-head shared-K QK dot product for DK=64, up to 64 keys (0-ULP FP32, 0 HVX spills).
static __attribute__((noinline)) void fa_hvx_dot_4q_rx64_d64(
        HVX_Vector * restrict scores_f16,
        HVX_Vector * restrict scr,
        const uint8_t * restrict q0, const uint8_t * restrict q1,
        const uint8_t * restrict q2, const uint8_t * restrict q3,
        const uint8_t * restrict k_base, size_t stride_k, uint32_t bs, float s) {
    if (bs == 0u) {
        const HVX_Vector z = Q6_V_vzero();
        scores_f16[0] = z; scores_f16[1] = z; scores_f16[2] = z; scores_f16[3] = z;
        return;
    }

    const HVX_Vector q0_0 = *((const HVX_Vector *) q0);
    const HVX_Vector q1_0 = *((const HVX_Vector *) q1);
    const HVX_Vector q2_0 = *((const HVX_Vector *) q2);
    const HVX_Vector q3_0 = *((const HVX_Vector *) q3);
    const HVX_Vector vs   = hvx_vec_splat_f32(s);

    HVX_Vector ps0, ps1, ps2, ps3;
    {
        const HVX_Vector k0 = *((const HVX_Vector *) k_base);
        const HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(k0, q0_0);
        const HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(k0, q1_0);
        const HVX_VectorPair m2 = Q6_Wqf32_vmpy_VhfVhf(k0, q2_0);
        const HVX_VectorPair m3 = Q6_Wqf32_vmpy_VhfVhf(k0, q3_0);
        ps0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m0), Q6_V_hi_W(m0)));
        ps1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m1), Q6_V_hi_W(m1)));
        ps2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m2), Q6_V_hi_W(m2)));
        ps3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m3), Q6_V_hi_W(m3)));
    }
    const uint8_t * kp = k_base + stride_k;

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t j = 1u; j < bs; ++j) {
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(ps1, ps0, 4);
        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(ps3, ps2, 4);
        const HVX_Vector     k0  = *((const HVX_Vector *) kp);

        const HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(k0, q0_0);
        const HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(k0, q1_0);
        const HVX_Vector     a01 = HVX_OP_ADD_F32(Q6_V_lo_W(p01), Q6_V_hi_W(p01));
        const HVX_Vector     a23 = HVX_OP_ADD_F32(Q6_V_lo_W(p23), Q6_V_hi_W(p23));
        const HVX_VectorPair m2 = Q6_Wqf32_vmpy_VhfVhf(k0, q2_0);
        const HVX_VectorPair m3 = Q6_Wqf32_vmpy_VhfVhf(k0, q3_0);
        const HVX_VectorPair p0123 = Q6_W_vshuff_VVR(a23, a01, 8);
        scr[j - 1u] = HVX_OP_ADD_F32(Q6_V_lo_W(p0123), Q6_V_hi_W(p0123));

        ps0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m0), Q6_V_hi_W(m0)));
        ps1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m1), Q6_V_hi_W(m1)));
        ps2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m2), Q6_V_hi_W(m2)));
        ps3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m3), Q6_V_hi_W(m3)));
        kp += stride_k;
    }

    {
        const HVX_VectorPair p01   = Q6_W_vshuff_VVR(ps1, ps0, 4);
        const HVX_VectorPair p23   = Q6_W_vshuff_VVR(ps3, ps2, 4);
        const HVX_Vector     a01   = HVX_OP_ADD_F32(Q6_V_lo_W(p01), Q6_V_hi_W(p01));
        const HVX_Vector     a23   = HVX_OP_ADD_F32(Q6_V_lo_W(p23), Q6_V_hi_W(p23));
        const HVX_VectorPair p0123 = Q6_W_vshuff_VVR(a23, a01, 8);
        scr[bs - 1u] = HVX_OP_ADD_F32(Q6_V_lo_W(p0123), Q6_V_hi_W(p0123));
    }

    const uint32_t pad_end = (bs <= 32u) ? 32u : 64u;
    const HVX_Vector zero  = Q6_V_vzero();
    for (uint32_t j = bs; j < pad_end; ++j) {
        scr[j] = zero;
    }

    const uint32_t n_quads = (bs <= 32u) ? 4u : 8u;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t k = 0u; k < n_quads; ++k) {
        scr[k] = fa_hvx_reduce8_sf(scr + 8u * k, vs);
    }

    const HVX_VectorPair e01  = Q6_W_vdeal_VVR(scr[1], scr[0], -4);
    const HVX_VectorPair e23  = Q6_W_vdeal_VVR(scr[3], scr[2], -4);
    const HVX_VectorPair lo02 = Q6_W_vdeal_VVR(Q6_V_lo_W(e23), Q6_V_lo_W(e01), -4);
    const HVX_VectorPair lo13 = Q6_W_vdeal_VVR(Q6_V_hi_W(e23), Q6_V_hi_W(e01), -4);

    HVX_Vector hi0 = zero, hi1 = zero, hi2 = zero, hi3 = zero;
    if (bs > 32u) {
        const HVX_VectorPair e45  = Q6_W_vdeal_VVR(scr[5], scr[4], -4);
        const HVX_VectorPair e67  = Q6_W_vdeal_VVR(scr[7], scr[6], -4);
        const HVX_VectorPair hi02 = Q6_W_vdeal_VVR(Q6_V_lo_W(e67), Q6_V_lo_W(e45), -4);
        const HVX_VectorPair hi13 = Q6_W_vdeal_VVR(Q6_V_hi_W(e67), Q6_V_hi_W(e45), -4);
        hi0 = Q6_V_lo_W(hi02);
        hi1 = Q6_V_lo_W(hi13);
        hi2 = Q6_V_hi_W(hi02);
        hi3 = Q6_V_hi_W(hi13);
    }

    scores_f16[0] = hvx_vec_f32_to_f16(Q6_V_lo_W(lo02), hi0);
    scores_f16[1] = hvx_vec_f32_to_f16(Q6_V_lo_W(lo13), hi1);
    scores_f16[2] = hvx_vec_f32_to_f16(Q6_V_hi_W(lo02), hi2);
    scores_f16[3] = hvx_vec_f32_to_f16(Q6_V_hi_W(lo13), hi3);
}

// Per-head online softmax step using paired nonpositive vlut16 exp2 (hvx_vec_exp2_f16_le0_x2).
// Reads scores_f16 from *p_slot (in L1D p_buf), writes softmax weights P back to *p_slot,
// updates *M_val and *S_val, and returns rescale factor ms = exp(M_prev - M_new).
static __attribute__((noinline)) float fa_hvx_softmax_1h(
        HVX_Vector * restrict p_slot,
        const __fp16 * restrict m_row,
        uint32_t current_block_size,
        uint16_t head_slope_bits,
        bool has_softcap,
        uint16_t softcap_f16_bits,
        float * restrict M_val,
        float * restrict S_val) {
    HVX_Vector scores_f16 = *p_slot;

    if (has_softcap) {
        scores_f16 = fa_hvx_apply_softcap_f16(scores_f16, softcap_f16_bits);
    }

    const HVX_Vector     v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
    const HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));

    if (m_row) {
        const HVX_Vector     vinf       = Q6_Vh_vsplat_R(0xFC00);
        const HVX_Vector     vmin       = Q6_Vh_vsplat_R(0xFBFF);
        HVX_Vector           m_vals_f16 = *(const HVX_UVector *) m_row;
        const HVX_VectorPred is_inf     = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
        m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

        const HVX_Vector m_scaled = (head_slope_bits == 0x3c00u)
            ? m_vals_f16
            : hvx_vec_mul_f16_f16(m_vals_f16, Q6_Vh_vsplat_R(head_slope_bits));
        scores_f16 = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16, m_scaled), v_neg_inf);
        scores_f16 = Q6_V_vmux_QVV(is_inf, v_neg_inf, scores_f16);
    } else {
        scores_f16 = Q6_V_vmux_QVV(q_tail_keep, scores_f16, v_neg_inf);
    }

    const HVX_Vector v_max_f16 = hvx_vec_reduce_max_f16(scores_f16);
    const HVX_Vector v_max     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16));

    const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);
    const HVX_Vector M_cur     = hvx_vec_splat_f32(*M_val);
    const HVX_Vector M_new_vec = Q6_Vsf_vmax_VsfVsf(v_max, M_cur);
    const HVX_Vector diff_vec  = HVX_OP_SUB_F32(M_cur, M_new_vec);

    const HVX_Vector diff_f16          = hvx_vec_f32_to_f16(diff_vec, diff_vec);
    const HVX_Vector diff_base2        = hvx_vec_mul_f16_f16(diff_f16, v_log2e);
    const HVX_Vector v_m_vec_f16       = hvx_vec_f32_to_f16(M_new_vec, M_new_vec);
    const HVX_Vector v_s_minus_m       = Q6_Vqf16_vsub_VhfVhf(scores_f16, v_m_vec_f16);
    const HVX_Vector v_s_minus_m_base2 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m), v_log2e);

    // Both diff_base2 = (M_cur - M_new)*log2(e) <= 0 and (scores - M_new)*log2(e) <= 0.
    const HVX_VectorPair exp_pair = hvx_vec_exp2_f16_le0_x2(diff_base2, v_s_minus_m_base2);
    const HVX_Vector     ms_vec   = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_V_lo_W(exp_pair)));
    const HVX_Vector     P        = Q6_V_vmux_QVV(q_tail_keep, Q6_V_hi_W(exp_pair), Q6_V_vzero());
    *p_slot = P;

    *M_val = hvx_vec_get_f32(M_new_vec);

    const HVX_VectorPair P_pair    = hvx_vec_f16_to_f32(P);
    const HVX_Vector     p_sum_vec = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_pair), Q6_V_hi_W(P_pair)));
    const HVX_Vector     S_new_vec = HVX_OP_ADD_F32(HVX_OP_MUL_F32(hvx_vec_splat_f32(*S_val), ms_vec), p_sum_vec);
    *S_val = hvx_vec_get_f32(S_new_vec);

    return hvx_vec_get_f32(ms_vec);
}

// Interleaved 2-head FP16 max reduction: runs both 6-stage vror+vmax trees in parallel
// to hide HVX vector permute/compare latency bubbles.
static inline void fa_hvx_reduce_max_f16_x2(
        HVX_Vector a, HVX_Vector b, HVX_Vector * out_a, HVX_Vector * out_b) {
    a = Q6_Vhf_vmax_VhfVhf(a, Q6_V_vror_VR(a, 64));
    b = Q6_Vhf_vmax_VhfVhf(b, Q6_V_vror_VR(b, 64));
    a = Q6_Vhf_vmax_VhfVhf(a, Q6_V_vror_VR(a, 32));
    b = Q6_Vhf_vmax_VhfVhf(b, Q6_V_vror_VR(b, 32));
    a = Q6_Vhf_vmax_VhfVhf(a, Q6_V_vror_VR(a, 16));
    b = Q6_Vhf_vmax_VhfVhf(b, Q6_V_vror_VR(b, 16));
    a = Q6_Vhf_vmax_VhfVhf(a, Q6_V_vror_VR(a, 8));
    b = Q6_Vhf_vmax_VhfVhf(b, Q6_V_vror_VR(b, 8));
    a = Q6_Vhf_vmax_VhfVhf(a, Q6_V_vror_VR(a, 4));
    b = Q6_Vhf_vmax_VhfVhf(b, Q6_V_vror_VR(b, 4));
    *out_a = Q6_Vhf_vmax_VhfVhf(a, Q6_V_vror_VR(a, 2));
    *out_b = Q6_Vhf_vmax_VhfVhf(b, Q6_V_vror_VR(b, 2));
}

// Rare-path helper (called only when max increases, ~10-15% of blocks at 4K) kept out-of-line
// so its exp2 temporaries never increase HVX register pressure in fa_hvx_softmax_2h.
static __attribute__((noinline)) void fa_hvx_exp2_ms_2h(
        HVX_Vector * restrict sfm_scr,
        float diff0, float diff1,
        float * restrict ms0_out, float * restrict ms1_out) {
    const HVX_Vector     v_log2e = hvx_vec_splat_f16(EXP_LOG2E_F);
    const HVX_Vector     d0_vec  = hvx_vec_splat_f32(diff0);
    const HVX_Vector     d1_vec  = hvx_vec_splat_f32(diff1);
    const HVX_Vector     d01_f16 = hvx_vec_f32_to_f16_shuff(d0_vec, d1_vec);
    const HVX_Vector     d01_b2  = hvx_vec_mul_f16_f16(d01_f16, v_log2e);
    const HVX_Vector     ms_f16  = hvx_vec_exp2_f16_le0(d01_b2);
    const HVX_VectorPair ms_32   = hvx_vec_f16_to_f32_shuff(ms_f16);
    const HVX_VectorPair ms_sh   = Q6_W_vshuff_VVR(Q6_V_hi_W(ms_32), Q6_V_lo_W(ms_32), 4);
    *(volatile HVX_Vector *) sfm_scr = Q6_V_lo_W(ms_sh);
    const volatile float * out_sc    = (const volatile float *) sfm_scr;
    *ms0_out = out_sc[0];
    *ms1_out = out_sc[1];
}

// Paired 2-head online softmax for shared mask row (no softcap, slope==1.0):
// - Loads & clamps shared mask row ONCE for both heads
// - Interleaves 2-head FP16 max reduction
// - Stores M_new0/M_new1 to sfm_scr[0] BEFORE exp2_x2 so ZERO vectors stay live across exp2_x2 (0 vspills!)
// - Computes P[0] and P[1] together in ONE hvx_vec_exp2_f16_le0_x2 call (2x exp2 throughput)
// - Reduces sum(P[0]) and sum(P[1]) together in ONE combined vshuff/vror tree
// - Fast-paths ms0=ms1=1.0f when neither head updates max (~85-90% of blocks at 4K)
static __attribute__((noinline)) void fa_hvx_softmax_2h(
        HVX_Vector * restrict p_slot0,
        HVX_Vector * restrict p_slot1,
        HVX_Vector * restrict sfm_scr,
        const __fp16 * restrict m_row,
        uint32_t current_block_size,
        float * restrict M_val0, float * restrict M_val1,
        float * restrict S_val0, float * restrict S_val1,
        float * restrict ms_out0, float * restrict ms_out1) {
    HVX_Vector s0 = *p_slot0;
    HVX_Vector s1 = *p_slot1;

    const HVX_Vector     v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
    const HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));

    if (m_row) {
        const HVX_Vector     vinf       = Q6_Vh_vsplat_R(0xFC00);
        const HVX_Vector     vmin       = Q6_Vh_vsplat_R(0xFBFF);
        HVX_Vector           m_vals_f16 = *(const HVX_UVector *) m_row;
        const HVX_VectorPred is_inf     = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
        m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);
        s0 = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(s0, m_vals_f16), v_neg_inf);
        s1 = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(s1, m_vals_f16), v_neg_inf);
        s0 = Q6_V_vmux_QVV(is_inf, v_neg_inf, s0);
        s1 = Q6_V_vmux_QVV(is_inf, v_neg_inf, s1);
    } else {
        s0 = Q6_V_vmux_QVV(q_tail_keep, s0, v_neg_inf);
        s1 = Q6_V_vmux_QVV(q_tail_keep, s1, v_neg_inf);
    }

    HVX_Vector v_max0_f16, v_max1_f16;
    fa_hvx_reduce_max_f16_x2(s0, s1, &v_max0_f16, &v_max1_f16);
    const HVX_Vector v_max0 = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(v_max0_f16));
    const HVX_Vector v_max1 = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(v_max1_f16));

    const float      m_old0     = *M_val0;
    const float      m_old1     = *M_val1;
    const HVX_Vector M_new0_vec = Q6_Vsf_vmax_VsfVsf(v_max0, hvx_vec_splat_f32(m_old0));
    const HVX_Vector M_new1_vec = Q6_Vsf_vmax_VsfVsf(v_max1, hvx_vec_splat_f32(m_old1));

    // Park [M_new0, M_new1] in sfm_scr[0] before exp2_x2 so no live vectors span exp2_x2.
    const HVX_VectorPair mp = Q6_W_vshuff_VVR(M_new1_vec, M_new0_vec, 4);
    *(volatile HVX_Vector *) &sfm_scr[0] = Q6_V_lo_W(mp);

    const HVX_Vector v_log2e  = hvx_vec_splat_f16(EXP_LOG2E_F);
    const HVX_Vector v_m0_f16 = hvx_vec_f32_to_f16_shuff(M_new0_vec, M_new0_vec);
    const HVX_Vector v_m1_f16 = hvx_vec_f32_to_f16_shuff(M_new1_vec, M_new1_vec);
    const HVX_Vector v_sm0    = Q6_Vqf16_vsub_VhfVhf(s0, v_m0_f16);
    const HVX_Vector v_sm1    = Q6_Vqf16_vsub_VhfVhf(s1, v_m1_f16);
    const HVX_Vector v_b0     = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_sm0), v_log2e);
    const HVX_Vector v_b1     = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_sm1), v_log2e);

    // One paired vlut16 exp2 call produces P for both heads.
    const HVX_VectorPair exp_p = hvx_vec_exp2_f16_le0_x2(v_b0, v_b1);
    const HVX_Vector     zero  = Q6_V_vzero();
    const HVX_Vector     P0    = Q6_V_vmux_QVV(q_tail_keep, Q6_V_lo_W(exp_p), zero);
    const HVX_Vector     P1    = Q6_V_vmux_QVV(q_tail_keep, Q6_V_hi_W(exp_p), zero);
    *p_slot0 = P0;
    *p_slot1 = P1;

    // Combined 2-head FP32 sum reduction (order-invariant _shuff skips 2 vshuff ops).
    const HVX_VectorPair P0_pair = hvx_vec_f16_to_f32_shuff(P0);
    const HVX_VectorPair P1_pair = hvx_vec_f16_to_f32_shuff(P1);
    const HVX_Vector     sum0_32 = HVX_OP_ADD_F32(Q6_V_lo_W(P0_pair), Q6_V_hi_W(P0_pair));
    const HVX_Vector     sum1_32 = HVX_OP_ADD_F32(Q6_V_lo_W(P1_pair), Q6_V_hi_W(P1_pair));
    const HVX_VectorPair sp      = Q6_W_vshuff_VVR(sum1_32, sum0_32, 4);
    HVX_Vector           s01     = HVX_OP_ADD_F32(Q6_V_lo_W(sp), Q6_V_hi_W(sp));
    s01 = HVX_OP_ADD_F32(s01, Q6_V_vror_VR(s01, 64));
    s01 = HVX_OP_ADD_F32(s01, Q6_V_vror_VR(s01, 32));
    s01 = HVX_OP_ADD_F32(s01, Q6_V_vror_VR(s01, 16));
    s01 = HVX_OP_ADD_F32(s01, Q6_V_vror_VR(s01, 8));

    *(volatile HVX_Vector *) &sfm_scr[1] = s01;
    const volatile float * m_sc = (const volatile float *) &sfm_scr[0];
    const volatile float * s_sc = (const volatile float *) &sfm_scr[1];
    const float m_new0 = m_sc[0];
    const float m_new1 = m_sc[1];
    const float p_sum0 = s_sc[0];
    const float p_sum1 = s_sc[1];

    float ms0 = 1.0f;
    float ms1 = 1.0f;
    if (__builtin_expect((m_new0 > m_old0) || (m_new1 > m_old1), 0)) {
        fa_hvx_exp2_ms_2h(sfm_scr, m_old0 - m_new0, m_old1 - m_new1, &ms0, &ms1);
    }

    *M_val0  = m_new0;
    *M_val1  = m_new1;
    *S_val0  = (*S_val0) * ms0 + p_sum0;
    *S_val1  = (*S_val1) * ms1 + p_sum1;
    *ms_out0 = ms0;
    *ms_out1 = ms1;
}

static inline void fa_hvx_softmax_block_group(
        HVX_Vector * restrict p_buf,
        HVX_Vector * restrict sfm_scr,
        float * restrict ms_arr,
        float * restrict M_val,
        float * restrict S_val,
        const uint16_t * restrict head_slope_bits,
        const uint32_t * restrict q_toks,
        const uint8_t * m_base_blk,
        size_t size_m_block,
        uint32_t g_count,
        uint32_t current_block_size,
        bool has_softcap,
        uint16_t softcap_f16_bits) {
    uint32_t g = 0u;
    if (!has_softcap) {
        for (; g + 1u < g_count; g += 2u) {
            const bool same_tok = (!q_toks) || (q_toks[g] == q_toks[g + 1u]);
            if (same_tok && head_slope_bits[g] == 0x3c00u && head_slope_bits[g + 1u] == 0x3c00u) {
                const __fp16 * m_row = m_base_blk
                    ? (const __fp16 *) (m_base_blk + (q_toks ? (size_t) q_toks[g] * size_m_block : 0u))
                    : NULL;
                fa_hvx_softmax_2h(&p_buf[g], &p_buf[g + 1u], sfm_scr, m_row, current_block_size,
                                  &M_val[g], &M_val[g + 1u], &S_val[g], &S_val[g + 1u],
                                  &ms_arr[g], &ms_arr[g + 1u]);
            } else {
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const __fp16 * m_row = m_base_blk
                        ? (const __fp16 *) (m_base_blk + (q_toks ? (size_t) q_toks[g + k] * size_m_block : 0u))
                        : NULL;
                    ms_arr[g + k] = fa_hvx_softmax_1h(&p_buf[g + k], m_row, current_block_size,
                                                      head_slope_bits[g + k], false, 0u,
                                                      &M_val[g + k], &S_val[g + k]);
                }
            }
        }
    }
    for (; g < g_count; ++g) {
        const __fp16 * m_row = m_base_blk
            ? (const __fp16 *) (m_base_blk + (q_toks ? (size_t) q_toks[g] * size_m_block : 0u))
            : NULL;
        ms_arr[g] = fa_hvx_softmax_1h(&p_buf[g], m_row, current_block_size,
                                      head_slope_bits[g], has_softcap, softcap_f16_bits,
                                      &M_val[g], &S_val[g]);
    }
}

// 2-head shared-V accumulation for DV=128 over persistent dealt FP32 VKQ32 accumulators.
// Reads packed FP16 P pairs from L1D-cached p_buf via scalar memw + Q6_Vh_vsplat_R,
// issues all 4 widening vmpy before Vqf32 adds, and keeps 0 HVX vector spills.
static __attribute__((noinline)) void fa_hvx_v_acc_dealt_2h_d128(
        float * restrict VKQ0, float * restrict VKQ1,
        const uint8_t * restrict v_base, uint32_t stride_v, uint32_t bs,
        const uint32_t * restrict p0_u32, const uint32_t * restrict p1_u32,
        float ms0_f, float ms1_f) {
    const HVX_Vector ms0 = hvx_vec_splat_f32(ms0_f);
    const HVX_Vector ms1 = hvx_vec_splat_f32(ms1_f);
    HVX_VectorPair a0 = ((const HVX_VectorPair *) VKQ0)[0];
    HVX_VectorPair a1 = ((const HVX_VectorPair *) VKQ0)[1];
    HVX_VectorPair b0 = ((const HVX_VectorPair *) VKQ1)[0];
    HVX_VectorPair b1 = ((const HVX_VectorPair *) VKQ1)[1];

    a0 = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(a0), ms0), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(a0), ms0));
    a1 = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(a1), ms0), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(a1), ms0));
    b0 = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(b0), ms1), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(b0), ms1));
    b1 = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(b1), ms1), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(b1), ms1));

    const uint32_t  n_pairs = bs >> 1;
    const uint8_t * vp      = v_base;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t j = 0u; j < n_pairs; ++j) {
        const uint32_t w0 = p0_u32[j];
        const uint32_t w1 = p1_u32[j];
        const HVX_Vector * vx0 = (const HVX_Vector *) vp;
        const HVX_Vector * vx1 = (const HVX_Vector *) (vp + stride_v);
        const HVX_Vector v00 = vx0[0], v01 = vx0[1];
        const HVX_Vector v10 = vx1[0], v11 = vx1[1];
        const HVX_Vector s0a = Q6_Vh_vsplat_R((int32_t) w0);
        const HVX_Vector s0b = Q6_Vh_vsplat_R((int32_t) w1);
        const HVX_Vector s1a = Q6_Vh_vsplat_R((int32_t) (w0 >> 16));
        const HVX_Vector s1b = Q6_Vh_vsplat_R((int32_t) (w1 >> 16));

        HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(v00, s0a);
        HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(v01, s0a);
        HVX_VectorPair m2 = Q6_Wqf32_vmpy_VhfVhf(v00, s0b);
        HVX_VectorPair m3 = Q6_Wqf32_vmpy_VhfVhf(v01, s0b);
        a0 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(a0), Q6_V_hi_W(m0)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(a0), Q6_V_lo_W(m0)));
        a1 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(a1), Q6_V_hi_W(m1)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(a1), Q6_V_lo_W(m1)));
        b0 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(b0), Q6_V_hi_W(m2)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(b0), Q6_V_lo_W(m2)));
        b1 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(b1), Q6_V_hi_W(m3)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(b1), Q6_V_lo_W(m3)));

        m0 = Q6_Wqf32_vmpy_VhfVhf(v10, s1a);
        m1 = Q6_Wqf32_vmpy_VhfVhf(v11, s1a);
        m2 = Q6_Wqf32_vmpy_VhfVhf(v10, s1b);
        m3 = Q6_Wqf32_vmpy_VhfVhf(v11, s1b);
        a0 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(a0), Q6_V_hi_W(m0)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(a0), Q6_V_lo_W(m0)));
        a1 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(a1), Q6_V_hi_W(m1)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(a1), Q6_V_lo_W(m1)));
        b0 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(b0), Q6_V_hi_W(m2)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(b0), Q6_V_lo_W(m2)));
        b1 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(b1), Q6_V_hi_W(m3)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(b1), Q6_V_lo_W(m3)));
        vp += stride_v * 2u;
    }
    if (bs & 1u) {
        const HVX_Vector * vx0 = (const HVX_Vector *) vp;
        const HVX_Vector v00 = vx0[0], v01 = vx0[1];
        const HVX_Vector s0a = Q6_Vh_vsplat_R((int32_t) p0_u32[n_pairs]);
        const HVX_Vector s0b = Q6_Vh_vsplat_R((int32_t) p1_u32[n_pairs]);
        HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(v00, s0a);
        HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(v01, s0a);
        HVX_VectorPair m2 = Q6_Wqf32_vmpy_VhfVhf(v00, s0b);
        HVX_VectorPair m3 = Q6_Wqf32_vmpy_VhfVhf(v01, s0b);
        a0 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(a0), Q6_V_hi_W(m0)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(a0), Q6_V_lo_W(m0)));
        a1 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(a1), Q6_V_hi_W(m1)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(a1), Q6_V_lo_W(m1)));
        b0 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(b0), Q6_V_hi_W(m2)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(b0), Q6_V_lo_W(m2)));
        b1 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(b1), Q6_V_hi_W(m3)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(b1), Q6_V_lo_W(m3)));
    }

    ((HVX_VectorPair *) VKQ0)[0] = Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(a0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(a0)));
    ((HVX_VectorPair *) VKQ0)[1] = Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(a1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(a1)));
    ((HVX_VectorPair *) VKQ1)[0] = Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(b0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(b0)));
    ((HVX_VectorPair *) VKQ1)[1] = Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(b1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(b1)));
}

// 2-head shared-V accumulation for DV=64 over persistent dealt FP32 VKQ32 accumulators.
static __attribute__((noinline)) void fa_hvx_v_acc_dealt_2h_d64(
        float * restrict VKQ0, float * restrict VKQ1,
        const uint8_t * restrict v_base, uint32_t stride_v, uint32_t bs,
        const uint32_t * restrict p0_u32, const uint32_t * restrict p1_u32,
        float ms0_f, float ms1_f) {
    const HVX_Vector ms0 = hvx_vec_splat_f32(ms0_f);
    const HVX_Vector ms1 = hvx_vec_splat_f32(ms1_f);
    HVX_VectorPair a0 = *((const HVX_VectorPair *) VKQ0);
    HVX_VectorPair b0 = *((const HVX_VectorPair *) VKQ1);

    a0 = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(a0), ms0), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(a0), ms0));
    b0 = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(b0), ms1), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(b0), ms1));

    const uint32_t  n_pairs = bs >> 1;
    const uint8_t * vp      = v_base;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t j = 0u; j < n_pairs; ++j) {
        const uint32_t   w0  = p0_u32[j];
        const uint32_t   w1  = p1_u32[j];
        const HVX_Vector v00 = *((const HVX_Vector *) vp);
        const HVX_Vector v10 = *((const HVX_Vector *) (vp + stride_v));
        const HVX_Vector s0a = Q6_Vh_vsplat_R((int32_t) w0);
        const HVX_Vector s0b = Q6_Vh_vsplat_R((int32_t) w1);
        const HVX_Vector s1a = Q6_Vh_vsplat_R((int32_t) (w0 >> 16));
        const HVX_Vector s1b = Q6_Vh_vsplat_R((int32_t) (w1 >> 16));

        const HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(v00, s0a);
        const HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(v00, s0b);
        const HVX_VectorPair m2 = Q6_Wqf32_vmpy_VhfVhf(v10, s1a);
        const HVX_VectorPair m3 = Q6_Wqf32_vmpy_VhfVhf(v10, s1b);
        a0 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(a0), Q6_V_hi_W(m0)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(a0), Q6_V_lo_W(m0)));
        b0 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(b0), Q6_V_hi_W(m1)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(b0), Q6_V_lo_W(m1)));
        a0 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(a0), Q6_V_hi_W(m2)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(a0), Q6_V_lo_W(m2)));
        b0 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(b0), Q6_V_hi_W(m3)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(b0), Q6_V_lo_W(m3)));
        vp += stride_v * 2u;
    }
    if (bs & 1u) {
        const HVX_Vector     v00 = *((const HVX_Vector *) vp);
        const HVX_VectorPair m0  = Q6_Wqf32_vmpy_VhfVhf(v00, Q6_Vh_vsplat_R((int32_t) p0_u32[n_pairs]));
        const HVX_VectorPair m1  = Q6_Wqf32_vmpy_VhfVhf(v00, Q6_Vh_vsplat_R((int32_t) p1_u32[n_pairs]));
        a0 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(a0), Q6_V_hi_W(m0)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(a0), Q6_V_lo_W(m0)));
        b0 = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(b0), Q6_V_hi_W(m1)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(b0), Q6_V_lo_W(m1)));
    }

    *((HVX_VectorPair *) VKQ0) = Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(a0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(a0)));
    *((HVX_VectorPair *) VKQ1) = Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(b0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(b0)));
}

// Single-head V accumulation reading L1D p_buf via scalar memw + Q6_Vh_vsplat_R.
// Keeps VKQ32 in persistent dealt FP32 order for DV=64/128/256 (undealt for other DV).
static __attribute__((noinline)) void fa_hvx_v_acc_dealt_1h(
        float * restrict VKQ32,
        const uint8_t * restrict v_base,
        uint32_t stride_v,
        uint32_t DV,
        uint32_t bs,
        const uint32_t * restrict p_u32,
        float ms_f) {
    const HVX_Vector ms_vec  = hvx_vec_splat_f32(ms_f);
    const uint32_t   n_pairs = bs >> 1;
    const uint8_t *  vp      = v_base;

    if (DV == 64u) {
        HVX_VectorPair vkq0 = *((const HVX_VectorPair *) VKQ32);
        vkq0 = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq0), ms_vec), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq0), ms_vec));
        for (uint32_t j = 0u; j < n_pairs; ++j) {
            const uint32_t w = p_u32[j];
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, *((const HVX_Vector *) vp),              Q6_Vh_vsplat_R((int32_t) w));
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, *((const HVX_Vector *) (vp + stride_v)), Q6_Vh_vsplat_R((int32_t) (w >> 16)));
            vp += stride_v * 2u;
        }
        if (bs & 1u) {
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, *((const HVX_Vector *) vp), Q6_Vh_vsplat_R((int32_t) p_u32[n_pairs]));
        }
        *((HVX_VectorPair *) VKQ32) = Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq0)));
    } else if (DV == 128u) {
        HVX_VectorPair vkq0 = ((const HVX_VectorPair *) VKQ32)[0];
        HVX_VectorPair vkq1 = ((const HVX_VectorPair *) VKQ32)[1];
        vkq0 = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq0), ms_vec), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq0), ms_vec));
        vkq1 = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq1), ms_vec), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq1), ms_vec));
        for (uint32_t j = 0u; j < n_pairs; ++j) {
            const uint32_t     w   = p_u32[j];
            const HVX_Vector   s0  = Q6_Vh_vsplat_R((int32_t) w);
            const HVX_Vector   s1  = Q6_Vh_vsplat_R((int32_t) (w >> 16));
            const HVX_Vector * vx0 = (const HVX_Vector *) vp;
            const HVX_Vector * vx1 = (const HVX_Vector *) (vp + stride_v);
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, vx0[0], s0);
            vkq1 = fa_hvx_qf32_mpyacc(vkq1, vx0[1], s0);
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, vx1[0], s1);
            vkq1 = fa_hvx_qf32_mpyacc(vkq1, vx1[1], s1);
            vp += stride_v * 2u;
        }
        if (bs & 1u) {
            const HVX_Vector   s0  = Q6_Vh_vsplat_R((int32_t) p_u32[n_pairs]);
            const HVX_Vector * vx0 = (const HVX_Vector *) vp;
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, vx0[0], s0);
            vkq1 = fa_hvx_qf32_mpyacc(vkq1, vx0[1], s0);
        }
        ((HVX_VectorPair *) VKQ32)[0] = Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq0)));
        ((HVX_VectorPair *) VKQ32)[1] = Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq1)));
    } else if (DV == 256u) {
        HVX_VectorPair vkq0 = ((const HVX_VectorPair *) VKQ32)[0];
        HVX_VectorPair vkq1 = ((const HVX_VectorPair *) VKQ32)[1];
        HVX_VectorPair vkq2 = ((const HVX_VectorPair *) VKQ32)[2];
        HVX_VectorPair vkq3 = ((const HVX_VectorPair *) VKQ32)[3];
        vkq0 = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq0), ms_vec), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq0), ms_vec));
        vkq1 = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq1), ms_vec), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq1), ms_vec));
        vkq2 = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq2), ms_vec), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq2), ms_vec));
        vkq3 = Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vkq3), ms_vec), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vkq3), ms_vec));
        const uint16_t * p_u16 = (const uint16_t *) p_u32;
        for (uint32_t j = 0u; j < bs; ++j) {
            const HVX_Vector   s0  = Q6_Vh_vsplat_R((int32_t) p_u16[j]);
            const HVX_Vector * vx0 = (const HVX_Vector *) vp;
            vkq0 = fa_hvx_qf32_mpyacc(vkq0, vx0[0], s0);
            vkq1 = fa_hvx_qf32_mpyacc(vkq1, vx0[1], s0);
            vkq2 = fa_hvx_qf32_mpyacc(vkq2, vx0[2], s0);
            vkq3 = fa_hvx_qf32_mpyacc(vkq3, vx0[3], s0);
            vp += stride_v;
        }
        ((HVX_VectorPair *) VKQ32)[0] = Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq0)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq0)));
        ((HVX_VectorPair *) VKQ32)[1] = Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq1)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq1)));
        ((HVX_VectorPair *) VKQ32)[2] = Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq2)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq2)));
        ((HVX_VectorPair *) VKQ32)[3] = Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vkq3)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vkq3)));
    } else {
        hvx_scale_vec_f32_inplace((uint8_t *) VKQ32, DV, ms_vec);
        for (uint32_t j = 0u; j < n_pairs; ++j) {
            const uint32_t w = p_u32[j];
            hvx_mad_f32_f16_aa_rx2_vec(VKQ32, vp, vp + stride_v,
                                       Q6_Vh_vsplat_R((int32_t) w),
                                       Q6_Vh_vsplat_R((int32_t) (w >> 16)), DV);
            vp += stride_v * 2u;
        }
        if (bs & 1u) {
            hvx_mad_f32_f16_aa_vec(VKQ32, vp, Q6_Vh_vsplat_R((int32_t) p_u32[n_pairs]), DV);
        }
    }
}

// Restore persistent dealt (even, odd) FP32 VKQ32 back to linear order once per segment.
static __attribute__((noinline)) void fa_hvx_undeal_vkq32(float * restrict VKQ32, uint32_t DV) {
    if (DV == 64u) {
        HVX_VectorPair p0 = *((const HVX_VectorPair *) VKQ32);
        *((HVX_VectorPair *) VKQ32) = Q6_W_vshuff_VVR(Q6_V_hi_W(p0), Q6_V_lo_W(p0), -4);
    } else if (DV == 128u) {
        HVX_VectorPair * vp = (HVX_VectorPair *) VKQ32;
        vp[0] = Q6_W_vshuff_VVR(Q6_V_hi_W(vp[0]), Q6_V_lo_W(vp[0]), -4);
        vp[1] = Q6_W_vshuff_VVR(Q6_V_hi_W(vp[1]), Q6_V_lo_W(vp[1]), -4);
    } else if (DV == 256u) {
        HVX_VectorPair * vp = (HVX_VectorPair *) VKQ32;
        vp[0] = Q6_W_vshuff_VVR(Q6_V_hi_W(vp[0]), Q6_V_lo_W(vp[0]), -4);
        vp[1] = Q6_W_vshuff_VVR(Q6_V_hi_W(vp[1]), Q6_V_lo_W(vp[1]), -4);
        vp[2] = Q6_W_vshuff_VVR(Q6_V_hi_W(vp[2]), Q6_V_lo_W(vp[2]), -4);
        vp[3] = Q6_W_vshuff_VVR(Q6_V_hi_W(vp[3]), Q6_V_lo_W(vp[3]), -4);
    }
}

static __attribute__((noinline)) void fa_hvx_copy_f16_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    hvx_copy_f16_f32_aa(dst, src, n);
}

static __attribute__((noinline)) void fa_hvx_dot_f16_rx32_store(
        HVX_Vector * restrict dst,
        const void * restrict y,
        const uint8_t * restrict x,
        size_t stride_x,
        size_t n,
        float s) {
    *dst = hvx_dot_f16_f16_aa_rx32(y, x, stride_x, n, s);
}

static __attribute__((noinline)) void fa_hvx_pack_f32x2_to_f16_slot(
        HVX_Vector * restrict dst,
        const HVX_Vector * restrict s0,
        const HVX_Vector * restrict s1) {
    *dst = hvx_vec_f32_to_f16(*s0, s1 ? *s1 : Q6_V_vzero());
}

// Dispatch batched QK for all g_count heads in a KV group into L1D p_buf[0..g_count-1].
// Kept noinline and delegates rx32/pack to noinline leaf helpers so neither this dispatcher
// nor its outer thread loops hold any HVX register live across calls (0 vspills on v73-v81).
static __attribute__((noinline)) void fa_hvx_qk_block_group(
        HVX_Vector * restrict p_buf,
        HVX_Vector * restrict qk_scr,
        uint8_t * const * q_ptrs,
        uint32_t g_count,
        const uint8_t * k_base,
        uint32_t size_k_row_padded,
        uint32_t DK,
        uint32_t current_block_size,
        float scale) {
    uint32_t g = 0u;
    if (DK == 128u) {
        for (; g + 3u <= g_count; g += 4u) {
            const uint8_t * q3 = (g + 3u < g_count) ? q_ptrs[g + 3u] : q_ptrs[g + 2u];
            fa_hvx_dot_4q_rx64_d128(p_buf + g, qk_scr,
                                    q_ptrs[g + 0u], q_ptrs[g + 1u], q_ptrs[g + 2u], q3,
                                    k_base, size_k_row_padded, current_block_size, scale);
        }
    } else if (DK == 64u) {
        for (; g + 3u <= g_count; g += 4u) {
            const uint8_t * q3 = (g + 3u < g_count) ? q_ptrs[g + 3u] : q_ptrs[g + 2u];
            fa_hvx_dot_4q_rx64_d64(p_buf + g, qk_scr,
                                   q_ptrs[g + 0u], q_ptrs[g + 1u], q_ptrs[g + 2u], q3,
                                   k_base, size_k_row_padded, current_block_size, scale);
        }
    }
    for (; g < g_count; ++g) {
        if (current_block_size == 0u) {
            fa_hvx_zero_f32_aa((float *) &p_buf[g], 32u);
            continue;
        }
        fa_hvx_dot_f16_rx32_store(&qk_scr[0], q_ptrs[g], k_base, size_k_row_padded, DK, scale);
        if (current_block_size > 32u) {
            fa_hvx_dot_f16_rx32_store(&qk_scr[1], q_ptrs[g], k_base + 32u * size_k_row_padded, size_k_row_padded, DK, scale);
            fa_hvx_pack_f32x2_to_f16_slot(&p_buf[g], &qk_scr[0], &qk_scr[1]);
        } else {
            fa_hvx_pack_f32x2_to_f16_slot(&p_buf[g], &qk_scr[0], NULL);
        }
    }
}

// Dispatch batched V accumulation for all g_count heads in a KV group from L1D p_buf[0..g_count-1].
static inline void fa_hvx_v_acc_block_group(
        float * const * vkq_ptrs,
        const HVX_Vector * restrict p_buf,
        const float * restrict ms_arr,
        uint32_t g_count,
        const uint8_t * v_base,
        uint32_t size_v_row_padded,
        uint32_t DV,
        uint32_t current_block_size) {
    uint32_t g = 0u;
    if (DV == 128u) {
        for (; g + 1u < g_count; g += 2u) {
            fa_hvx_v_acc_dealt_2h_d128(vkq_ptrs[g], vkq_ptrs[g + 1u], v_base, size_v_row_padded, current_block_size,
                                       (const uint32_t *) &p_buf[g], (const uint32_t *) &p_buf[g + 1u],
                                       ms_arr[g], ms_arr[g + 1u]);
        }
    } else if (DV == 64u) {
        for (; g + 1u < g_count; g += 2u) {
            fa_hvx_v_acc_dealt_2h_d64(vkq_ptrs[g], vkq_ptrs[g + 1u], v_base, size_v_row_padded, current_block_size,
                                      (const uint32_t *) &p_buf[g], (const uint32_t *) &p_buf[g + 1u],
                                      ms_arr[g], ms_arr[g + 1u]);
        }
    }
    for (; g < g_count; ++g) {
        fa_hvx_v_acc_dealt_1h(vkq_ptrs[g], v_base, size_v_row_padded, DV, current_block_size,
                              (const uint32_t *) &p_buf[g], ms_arr[g]);
    }
}

// Pass 1 of generalized KV-group / Split-K HVX FlashAttention:
// Partitions W = n_groups * n_active_blocks evenly across HVX threads so every active
// KV block is DMA'd and dequantized at most once across the entire DSP (eliminating
// 2x-4x GQA KV bandwidth amplification and M>1 G_local=1 amplification).
static void flash_attn_ext_f16_kvgroup_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_fa_context * factx       = (struct htp_fa_context *) data;
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q         = octx->src[0];
    const struct htp_tensor * k         = octx->src[1];
    const struct htp_tensor * v         = octx->src[2];
    const struct htp_tensor * mask      = octx->src[3];
    const struct htp_tensor * dst       = octx->dst;

    const uint32_t w0 = factx->th_w0[ith];
    const uint32_t w1 = factx->th_w1[ith];
    if (w0 >= w1) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    dma_queue * dma_q            = th->dma_q;

    const uint32_t M    = q->ne[1];
    const uint32_t nek1 = k->ne[1];
    const uint32_t DK   = k->ne[0];
    const uint32_t DV   = v->ne[0];

    const uint32_t nbq1 = q->nb[1];
    const uint32_t nbq2 = q->nb[2];
    const uint32_t nbk1 = k->nb[1];
    const uint32_t nbk2 = k->nb[2];
    const uint32_t nbv1 = v->nb[1];
    const uint32_t nbv2 = v->nb[2];

    const size_t size_q_row = DK * ((q->type == HTP_TYPE_F32) ? 4u : 2u);
    const size_t size_k_row = htp_tensor_get_row_size(k->type, DK);
    const size_t size_v_row = htp_tensor_get_row_size(v->type, DV);

    uint8_t * spad_q = factx->spad_q + factx->size_q_block * ith;
    uint8_t * spad_k = factx->spad_k + factx->size_k_block * 2u * ith;
    uint8_t * spad_v = factx->spad_v + factx->size_v_block * 2u * ith;
    uint8_t * spad_m = factx->spad_m + (mask ? factx->size_m_block * HVX_FA_DMA_CACHE_SIZE : 0u) * ith;

    dma_cache_dm * m_cache = &factx->m_cache[ith];
    if (mask && M == 1u) {
        dma_cache_dm_init(m_cache, spad_m, factx->size_m_block, HVX_FA_DMA_CACHE_SIZE);
    }

    const uint16_t * active_blocks       = factx->ddr->active_blocks;
    const uint32_t   n_act               = factx->n_active_blocks;
    const uint32_t   G                   = factx->G;
    const uint32_t   n_sub               = factx->n_sub;
    const uint32_t   g_chunk             = factx->g_chunk;
    const size_t     size_vkq_acc_single = hex_round_up(DV * sizeof(float), 128);
    const bool       has_softcap         = factx->has_softcap;
    uint16_t         softcap_f16_bits    = 0u;
    if (has_softcap) {
        const _Float16 sc_f16 = (_Float16) factx->logit_softcap;
        memcpy(&softcap_f16_bits, &sc_f16, sizeof(softcap_f16_bits));
    }

    uint32_t w = w0;
    while (w < w1) {
        const uint32_t grp     = w / n_act;
        const uint32_t b_begin = w - grp * n_act;
        const uint32_t b_end   = MIN(n_act, b_begin + (w1 - w));
        const uint32_t n_seg   = b_end - b_begin;
        const bool     is_part = (b_begin > 0u) || (b_end < n_act);

        const uint32_t kv_rel  = (n_sub == 1u) ? grp : (grp / n_sub);
        const uint32_t sub     = (n_sub == 1u) ? 0u  : (grp - kv_rel * n_sub);
        const uint32_t kv_head = factx->kv_start + kv_rel;

        uint32_t g_start = 0u;
        uint32_t g_count = 0u;
        if (M == 1u) {
            g_start = sub * g_chunk;
            g_count = MIN(g_chunk, G - g_start);
        } else {
            g_start = 0u;
            g_count = M * G;
        }

        // Each thread has 2 zero-copy VTCM partial slots:
        // slot 0 for a leading split segment (b_begin > 0), slot 1 for a trailing split
        // segment (b_begin == 0 && b_end < n_act) or any self-contained middle group.
        const uint32_t slot_local = (b_begin > 0u) ? 0u : 1u;
        const uint32_t slot_idx   = ith * 2u + slot_local;
        uint8_t *      spad_a_cur = factx->spad_a + (size_t) slot_idx * factx->size_vkq_acc;

        uint32_t  q_toks[FA_HVX_G_MAX];
        uint32_t  heads[FA_HVX_G_MAX];
        uint16_t  head_slope_bits[FA_HVX_G_MAX];
        float     S_val[FA_HVX_G_MAX];
        float     M_val[FA_HVX_G_MAX];
        uint8_t * q_ptrs[FA_HVX_G_MAX];
        float *   vkq_ptrs[FA_HVX_G_MAX];

        for (uint32_t g = 0; g < g_count; ++g) {
            const uint32_t r_iq1 = (M == 1u) ? 0u : (g / G);
            const uint32_t h_rel = (M == 1u) ? (g_start + g) : (g - r_iq1 * G);
            const uint32_t r_iq2 = kv_head * G + h_rel;

            q_toks[g]      = r_iq1;
            heads[g]       = r_iq2;
            memcpy(&head_slope_bits[g], &factx->ddr->slopes[r_iq2], sizeof(head_slope_bits[g]));
            S_val[g]       = 0.0f;
            M_val[g]       = HTP_FA_M_INITIAL_VAL;

            uint8_t * q_dst = spad_q + (size_t) g * factx->size_q_row_padded;
            q_ptrs[g]       = q_dst;

            float * vkq_dst = (float *) (spad_a_cur + (size_t) g * size_vkq_acc_single);
            vkq_ptrs[g]     = vkq_dst;
            fa_hvx_zero_f32_aa(vkq_dst, DV);

            const dma_addr_t q_row_ptr = q->data + (dma_addr_t) r_iq1 * nbq1 + (dma_addr_t) r_iq2 * nbq2;
            dma_queue_push(dma_q, dma_make_data(q_dst, q_row_ptr), factx->size_q_row_padded, nbq1, size_q_row, 1);
        }

        // Prefetch first two active blocks in staggered K, [M], V FIFO order so V[step]
        // transfers in the background during QK+Softmax and K[step+2]/[M[step+2]] transfer during V_acc.
        for (uint32_t step = 0; step < MIN(n_seg, 2u); ++step) {
            const uint32_t ib                 = active_blocks[b_begin + step];
            const uint32_t ic_start           = ib * FLASH_ATTN_BLOCK_SIZE;
            const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);

            const dma_addr_t k_src = k->data + (dma_addr_t) ic_start * nbk1 + (dma_addr_t) kv_head * nbk2;
            uint8_t *        k_dst = spad_k + (step & 1u) * factx->size_k_block;
            dma_queue_push(dma_q, dma_make_data(k_dst, k_src), factx->size_k_row_padded, nbk1, size_k_row, current_block_size);

            if (mask) {
                const dma_addr_t m_src = mask->data + (dma_addr_t) ic_start * sizeof(__fp16);
                if (M == 1u) {
                    // Index by active order. Sparse physical blocks can alias one cache line while both are in flight.
                    dma_cache_dm_push(dma_q, m_cache, b_begin + step, m_src, current_block_size * 2u, current_block_size * 2u, current_block_size * 2u, 1);
                } else {
                    uint8_t * m_dst = spad_m + (size_t) (step & 1u) * M * factx->size_m_block;
                    dma_queue_push(dma_q, dma_make_data(m_dst, m_src), factx->size_m_block, mask->nb[1], current_block_size * sizeof(__fp16), M);
                }
            }

            const dma_addr_t v_src = v->data + (dma_addr_t) ic_start * nbv1 + (dma_addr_t) kv_head * nbv2;
            uint8_t *        v_dst = spad_v + (step & 1u) * factx->size_v_block;
            dma_queue_push(dma_q, dma_make_data(v_dst, v_src), factx->size_v_row_padded, nbv1, size_v_row, current_block_size);
        }

        // Pop all Q rows
        for (uint32_t g = 0; g < g_count; ++g) {
            uint8_t * q_ptr_vtcm = (uint8_t *) (uintptr_t) dma_queue_pop(dma_q).dst;
            if (factx->is_q_fp32) {
                fa_hvx_copy_f16_f32_aa(q_ptr_vtcm, q_ptr_vtcm, DK);
            }
        }

        HVX_Vector * const qk_scr = factx->ddr->qk_scr[ith];
        HVX_Vector * const p_buf  = factx->ddr->p_buf[ith];
        float              ms_arr[FA_HVX_G_MAX];

        for (uint32_t step = 0; step < n_seg; ++step) {
            const uint32_t ib                 = active_blocks[b_begin + step];
            const uint32_t ic_start           = ib * FLASH_ATTN_BLOCK_SIZE;
            const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);

            uint8_t * k_base = (uint8_t *) (uintptr_t) dma_queue_pop(dma_q).dst;
            if (factx->k->type == HTP_TYPE_Q8_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) grp);
                fa_hvx_dequant_q8_0_block(k_base, factx->size_k_row_padded, current_block_size, DK);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) grp);
            } else if (factx->k->type == HTP_TYPE_Q4_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) grp);
                fa_hvx_dequant_q4_0_block(k_base, factx->size_k_row_padded, current_block_size, DK);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) grp);
            } else if (factx->k->type == HTP_TYPE_TQ4_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) grp);
                fa_hvx_dequant_tq4_0_block(k_base, factx->size_k_row_padded, current_block_size, DK);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) grp);
            } else if (factx->k->type == HTP_TYPE_TQ3_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) grp);
                fa_hvx_dequant_tq3_0_block(k_base, factx->size_k_row_padded, current_block_size, DK);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) grp);
            }

            uint8_t * m_base_blk = mask ? (uint8_t *) (uintptr_t) dma_queue_pop(dma_q).dst : NULL;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_QK, (uint16_t) heads[0]);
            fa_hvx_qk_block_group(p_buf, qk_scr, q_ptrs, g_count, k_base,
                                  factx->size_k_row_padded, DK, current_block_size, factx->scale);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_QK, (uint16_t) heads[0]);

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) heads[0]);
            fa_hvx_softmax_block_group(p_buf, qk_scr, ms_arr, M_val, S_val, head_slope_bits, q_toks,
                                       m_base_blk, factx->size_m_block, g_count, current_block_size,
                                       has_softcap, softcap_f16_bits);

            if (step + 2u < n_seg) {
                const uint32_t next_ib         = active_blocks[b_begin + step + 2u];
                const uint32_t next_ic_start   = next_ib * FLASH_ATTN_BLOCK_SIZE;
                const uint32_t next_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - next_ic_start);
                const dma_addr_t k_src = k->data + (dma_addr_t) next_ic_start * nbk1 + (dma_addr_t) kv_head * nbk2;
                dma_queue_push(dma_q, dma_make_data(k_base, k_src), factx->size_k_row_padded, nbk1, size_k_row, next_block_size);

                if (mask) {
                    const dma_addr_t m_src = mask->data + (dma_addr_t) next_ic_start * sizeof(__fp16);
                    if (M == 1u) {
                        dma_cache_dm_push(dma_q, m_cache, b_begin + step + 2u, m_src, next_block_size * 2u, next_block_size * 2u, next_block_size * 2u, 1);
                    } else {
                        dma_queue_push(dma_q, dma_make_data(m_base_blk, m_src), factx->size_m_block, mask->nb[1], next_block_size * sizeof(__fp16), M);
                    }
                }
            }

            uint8_t * v_base = (uint8_t *) (uintptr_t) dma_queue_pop(dma_q).dst;
            if (factx->v->type == HTP_TYPE_Q8_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) grp);
                fa_hvx_dequant_q8_0_block(v_base, factx->size_v_row_padded, current_block_size, DV);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) grp);
            } else if (factx->v->type == HTP_TYPE_Q4_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) grp);
                fa_hvx_dequant_q4_0_block(v_base, factx->size_v_row_padded, current_block_size, DV);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) grp);
            } else if (factx->v->type == HTP_TYPE_TQ4_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) grp);
                fa_hvx_dequant_tq4_0_block(v_base, factx->size_v_row_padded, current_block_size, DV);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) grp);
            } else if (factx->v->type == HTP_TYPE_TQ3_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) grp);
                fa_hvx_dequant_tq3_0_block(v_base, factx->size_v_row_padded, current_block_size, DV);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) grp);
            }

            fa_hvx_v_acc_block_group(vkq_ptrs, p_buf, ms_arr, g_count, v_base,
                                     factx->size_v_row_padded, DV, current_block_size);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) heads[0]);

            if (step + 2u < n_seg) {
                const uint32_t next_ib         = active_blocks[b_begin + step + 2u];
                const uint32_t next_ic_start   = next_ib * FLASH_ATTN_BLOCK_SIZE;
                const uint32_t next_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - next_ic_start);
                const dma_addr_t v_src = v->data + (dma_addr_t) next_ic_start * nbv1 + (dma_addr_t) kv_head * nbv2;
                dma_queue_push(dma_q, dma_make_data(v_base, v_src), factx->size_v_row_padded, nbv1, size_v_row, next_block_size);
            }
        }

        for (uint32_t g = 0; g < g_count; ++g) {
            fa_hvx_undeal_vkq32(vkq_ptrs[g], DV);
        }

        if (is_part) {
            struct hvx_fa_partial * part = &factx->ddr->partials[slot_idx];
            part->grp     = grp;
            part->g_count = g_count;
            for (uint32_t g = 0; g < g_count; ++g) {
                part->M_val[g] = M_val[g];
                part->S_val[g] = S_val[g];
            }
        } else {
            for (uint32_t g = 0; g < g_count; ++g) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) heads[g]);
                fa_hvx_finalize_and_store_row(factx, dst, q_toks[g], heads[g], 0u, M_val[g], S_val[g], vkq_ptrs[g], DV);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) heads[g]);
            }
        }

        w += n_seg;
    }
}

// Pass 2 of Split-K HVX FlashAttention:
// Parallelizes log-sum-exp partial reduction across all Q rows of split KV groups.
static void flash_attn_ext_f16_merge_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_fa_context * factx       = (struct htp_fa_context *) data;
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q         = octx->src[0];
    const struct htp_tensor * v         = octx->src[2];
    const struct htp_tensor * dst       = octx->dst;

    const uint32_t n_rows = factx->n_merge_rows;
    const uint32_t r_base = n_rows / nth;
    const uint32_t r_rem  = n_rows - r_base * nth;
    const uint32_t r0     = ith * r_base + MIN(ith, r_rem);
    const uint32_t r1     = r0 + r_base + (ith < r_rem ? 1u : 0u);
    if (r0 >= r1) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    const uint32_t M  = q->ne[1];
    const uint32_t G  = factx->G;
    const uint32_t DV = v->ne[0];
    const size_t size_vkq_acc_single = hex_round_up(DV * sizeof(float), 128);

    // Use thread's spad_k[0] as 128B-aligned FP32 merge accumulator in VTCM
    // (Pass 1 is finished so spad_k is completely free and >= 64 * size_k_row_padded >= size_vkq_acc_single).
    float * acc_buf = (float *) (factx->spad_k + factx->size_k_block * 2u * ith);

    for (uint32_t ri = r0; ri < r1; ++ri) {
        const struct hvx_fa_merge_row     mr = factx->ddr->merge_rows[ri];
        const struct hvx_fa_split_group * sg = &factx->ddr->split_groups[mr.split_grp_idx];
        const uint32_t g = mr.local_g;

        const uint32_t r_iq1 = (M == 1u) ? 0u : (g / G);
        const uint32_t h_rel = (M == 1u) ? (sg->g_start + g) : (g - r_iq1 * G);
        const uint32_t r_iq2 = sg->kv_head * G + h_rel;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) r_iq2);

        float M_max = HTP_FA_M_INITIAL_VAL;
        for (uint32_t p = 0; p < sg->n_parts; ++p) {
            const struct hvx_fa_partial * part = &factx->ddr->partials[sg->slots[p]];
            if (part->S_val[g] > 0.0f && part->M_val[g] > M_max) {
                M_max = part->M_val[g];
            }
        }

        fa_hvx_zero_f32_aa(acc_buf, DV);
        float S_tot = 0.0f;

        for (uint32_t p = 0; p < sg->n_parts; ++p) {
            const uint32_t slot                = sg->slots[p];
            const struct hvx_fa_partial * part = &factx->ddr->partials[slot];
            const float s_k                    = part->S_val[g];
            if (!(s_k > 0.0f)) {
                continue;
            }
            const float diff = part->M_val[g] - M_max;
            if (diff < -88.0f) {
                continue;
            }
            const float w_k = (diff == 0.0f) ? 1.0f : expf(diff);
            S_tot += s_k * w_k;
            const float * partial_vkq = (const float *) (factx->spad_a + (size_t) slot * factx->size_vkq_acc + (size_t) g * size_vkq_acc_single);
            fa_hvx_acc_weighted_f32_aa(acc_buf, partial_vkq, DV, w_k);
        }

        fa_hvx_finalize_and_store_row(factx, dst, r_iq1, r_iq2, 0u, M_max, S_tot, acc_buf, DV);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) r_iq2);
    }
}

static void flash_attn_ext_f16_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_fa_context * factx = (struct htp_fa_context *) data;
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * mask  = octx->src[3];
    const struct htp_tensor * sinks = octx->src[4];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t neq0 = q->ne[0];
    const uint32_t neq1 = q->ne[1];
    const uint32_t neq2 = q->ne[2];
    const uint32_t neq3 = q->ne[3];

    const uint32_t nek0 = k->ne[0];
    const uint32_t nek1 = k->ne[1];
    const uint32_t nek2 = k->ne[2];
    const uint32_t nek3 = k->ne[3];

    const uint32_t nev0 = v->ne[0];
    const uint32_t nev1 = v->ne[1];
    const uint32_t nev2 = v->ne[2];
    const uint32_t nev3 = v->ne[3];

    const uint32_t nbq1 = q->nb[1];
    const uint32_t nbq2 = q->nb[2];
    const uint32_t nbq3 = q->nb[3];

    const uint32_t nbk1 = k->nb[1];
    const uint32_t nbk2 = k->nb[2];
    const uint32_t nbk3 = k->nb[3];

    const uint32_t nbv1 = v->nb[1];
    const uint32_t nbv2 = v->nb[2];
    const uint32_t nbv3 = v->nb[3];

    const uint32_t ne1 = dst->ne[1];
    const uint32_t ne2 = dst->ne[2];
    const uint32_t ne3 = dst->ne[3];

    const uint32_t nb1 = dst->nb[1];
    const uint32_t nb2 = dst->nb[2];
    const uint32_t nb3 = dst->nb[3];

    // total rows in q
    const uint32_t dr  = factx->qrows_per_hvx;
    const uint32_t ir0 = factx->qrow_start + dr * ith;
    const uint32_t ir1 = MIN(ir0 + dr, factx->qrow_start + factx->qrows);

    if (ir0 >= ir1) return;

    struct htp_thread_trace * tr = th->trace;

    dma_queue * dma_q = th->dma_q;

    const uint32_t DK = nek0;
    const uint32_t DV = nev0;

    const size_t size_q_row = DK * ((q->type == HTP_TYPE_F32) ? 4 : 2);
    const size_t size_k_row = htp_tensor_get_row_size(k->type, DK);
    const size_t size_v_row = htp_tensor_get_row_size(v->type, DV);

    // Scratchpad buffers for Q, K, V, Mask, and VKQ32 accumulator
    uint8_t * spad_q = factx->spad_q + factx->size_q_block * ith;
    uint8_t * spad_k = factx->spad_k + factx->size_k_block * 2 * ith;
    uint8_t * spad_v = factx->spad_v + factx->size_v_block * 2 * ith;
    uint8_t * spad_m = factx->spad_m + (mask ? factx->size_m_block * HVX_FA_DMA_CACHE_SIZE : 0) * ith;
    uint8_t * spad_a = factx->spad_a + factx->size_vkq_acc * ith;

    dma_cache_dm * m_cache = &factx->m_cache[ith];
    dma_cache_dm_init(m_cache, spad_m, factx->size_m_block, HVX_FA_DMA_CACHE_SIZE);

    uint16_t * thread_active_blocks = factx->ddr->thread_active_blocks[ith];
    const uint16_t * active_blocks = factx->shared_active_blocks ? factx->ddr->active_blocks : thread_active_blocks;
    uint32_t n_active_blocks       = factx->n_active_blocks;
    dma_addr_t prev_mp_base        = 0;

    if (!factx->shared_active_blocks && !mask) {
        #pragma clang loop vectorize(disable)
        for (uint32_t b = 0; b < factx->n_blocks; ++b) {
            thread_active_blocks[b] = (uint16_t) b;
        }
    }

    const size_t size_vkq_acc_single = hex_round_up(DV * sizeof(float), 128);

    uint32_t ir = ir0;
    while (ir < ir1) {
        const uint32_t iq3 = fastdiv(ir, &factx->src0_div21);
        const uint32_t iq2 = fastdiv(ir - iq3*neq2*neq1, &factx->src0_div1);
        const uint32_t iq1 = (ir - iq3*neq2*neq1 - iq2 * neq1);

        const uint32_t ik3 = fastdiv(iq3, &factx->broadcast_rk3);
        const uint32_t ik2 = fastdiv(iq2, &factx->broadcast_rk2);

        const uint32_t iv3 = fastdiv(iq3, &factx->broadcast_rv3);
        const uint32_t iv2 = fastdiv(iq2, &factx->broadcast_rv2);

        uint32_t G_local = 1;
        if (neq1 == 1 && (mask == NULL || mask->ne[2] == 1)) {
            while (ir + G_local < ir1 && G_local < FA_HVX_G_MAX) {
                const uint32_t next_ir = ir + G_local;
                const uint32_t next_iq3 = fastdiv(next_ir, &factx->src0_div21);
                const uint32_t next_iq2 = fastdiv(next_ir - next_iq3*neq2*neq1, &factx->src0_div1);
                const uint32_t next_iq1 = (next_ir - next_iq3*neq2*neq1 - next_iq2 * neq1);

                const uint32_t next_ik3 = fastdiv(next_iq3, &factx->broadcast_rk3);
                const uint32_t next_ik2 = fastdiv(next_iq2, &factx->broadcast_rk2);

                const uint32_t next_iv3 = fastdiv(next_iq3, &factx->broadcast_rv3);
                const uint32_t next_iv2 = fastdiv(next_iq2, &factx->broadcast_rv2);

                if (next_ik2 != ik2 || next_ik3 != ik3 || next_iv2 != iv2 || next_iv3 != iv3 || next_iq1 != iq1 || next_iq3 != iq3) {
                    break;
                }
                G_local++;
            }
        }

        dma_addr_t mp_base = 0;
        if (mask) {
            const uint32_t im2 = fastmodulo(iq2, mask->ne[2], &factx->src3_div2);
            const uint32_t im3 = fastmodulo(iq3, mask->ne[3], &factx->src3_div3);
            mp_base = mask->data + (dma_addr_t) iq1 * mask->nb[1] + (dma_addr_t) im2 * mask->nb[2] + (dma_addr_t) im3 * mask->nb[3];
            if (!factx->shared_active_blocks && mp_base != prev_mp_base) {
                n_active_blocks = fa_scan_active_blocks(
                    dma_q, mask, iq1, 1, im2, im3, nek1, FLASH_ATTN_BLOCK_SIZE,
                    factx->n_blocks, spad_k, factx->size_k_block * 2, thread_active_blocks, NULL);
                prev_mp_base = mp_base;
            }
        }

        uint32_t  heads[FA_HVX_G_MAX];
        uint16_t  head_slope_bits[FA_HVX_G_MAX];
        float     S_val[FA_HVX_G_MAX];
        float     M_val[FA_HVX_G_MAX];
        uint8_t * q_ptrs[FA_HVX_G_MAX];
        float *   vkq_ptrs[FA_HVX_G_MAX];

        for (uint32_t g = 0; g < G_local; ++g) {
            const uint32_t r = ir + g;
            const uint32_t r_iq3 = fastdiv(r, &factx->src0_div21);
            const uint32_t r_iq2 = fastdiv(r - r_iq3*neq2*neq1, &factx->src0_div1);
            const uint32_t r_iq1 = (r - r_iq3*neq2*neq1 - r_iq2 * neq1);

            heads[g]       = r_iq2;
            memcpy(&head_slope_bits[g], &factx->ddr->slopes[r_iq2], sizeof(head_slope_bits[g]));
            S_val[g]       = 0.0f;
            M_val[g]       = HTP_FA_M_INITIAL_VAL;

            uint8_t * q_dst = spad_q + g * factx->size_q_row_padded;
            q_ptrs[g] = q_dst;

            float * vkq_dst = (float *)(spad_a + g * size_vkq_acc_single);
            vkq_ptrs[g] = vkq_dst;
            fa_hvx_zero_f32_aa(vkq_dst, DV);

            // Fetch Q row g
            const dma_addr_t q_row_ptr = q->data + r_iq1*nbq1 + r_iq2*nbq2 + r_iq3*nbq3;
            dma_queue_push(dma_q, dma_make_data(q_dst, q_row_ptr), factx->size_q_row_padded, nbq1, size_q_row, 1);
        }

        // Prefetch first two active blocks in staggered K, [M], V FIFO order
        for (uint32_t step = 0; step < MIN(n_active_blocks, 2); ++step) {
            const uint32_t ib = active_blocks[step];
            const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
            const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);

            // K
            const dma_addr_t k_src = k->data + (dma_addr_t) ic_start * nbk1 + (dma_addr_t) ik2 * nbk2 + (dma_addr_t) ik3 * nbk3;
            uint8_t * k_dst = spad_k + (step % 2) * factx->size_k_block;
            dma_queue_push(dma_q, dma_make_data(k_dst, k_src), factx->size_k_row_padded, nbk1, size_k_row, current_block_size);

            // Mask
            if (mask) {
                const dma_addr_t m_src = mp_base + (dma_addr_t) ic_start * sizeof(__fp16);
                // Index by active order. Sparse physical blocks can alias one cache line while both are in flight.
                dma_cache_dm_push(dma_q, m_cache, step, m_src, current_block_size * 2, current_block_size * 2, current_block_size * 2, 1);
            }

            // V
            const dma_addr_t v_src = v->data + (dma_addr_t) ic_start * nbv1 + (dma_addr_t) iv2 * nbv2 + (dma_addr_t) iv3 * nbv3;
            uint8_t * v_dst = spad_v + (step % 2) * factx->size_v_block;
            dma_queue_push(dma_q, dma_make_data(v_dst, v_src), factx->size_v_row_padded, nbv1, size_v_row, current_block_size);
        }

        // Pop all Q rows
        for (uint32_t g = 0; g < G_local; ++g) {
            uint8_t * q_ptr_vtcm = (void *) dma_queue_pop(dma_q).dst;
            if (factx->is_q_fp32) {
                fa_hvx_copy_f16_f32_aa(q_ptr_vtcm, q_ptr_vtcm, DK);
            }
        }

        const bool has_softcap = factx->has_softcap;
        uint16_t   softcap_f16_bits = 0u;
        if (has_softcap) {
            const _Float16 sc_f16 = (_Float16) factx->logit_softcap;
            memcpy(&softcap_f16_bits, &sc_f16, sizeof(softcap_f16_bits));
        }
        HVX_Vector * const qk_scr = factx->ddr->qk_scr[ith];
        HVX_Vector * const p_buf  = factx->ddr->p_buf[ith];
        float              ms_arr[FA_HVX_G_MAX];

        for (uint32_t step = 0; step < n_active_blocks; ++step) {
            const uint32_t ib = active_blocks[step];
            const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
            const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);

            // Wait for K and mask DMA while V DMA continues in the background
            uint8_t * k_base = (void *) dma_queue_pop(dma_q).dst; // K
            if (factx->k->type == HTP_TYPE_Q8_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, ir);
                fa_hvx_dequant_q8_0_block(k_base, factx->size_k_row_padded, current_block_size, DK);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, ir);
            } else if (factx->k->type == HTP_TYPE_Q4_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, ir);
                fa_hvx_dequant_q4_0_block(k_base, factx->size_k_row_padded, current_block_size, DK);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, ir);
            } else if (factx->k->type == HTP_TYPE_TQ4_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, ir);
                fa_hvx_dequant_tq4_0_block(k_base, factx->size_k_row_padded, current_block_size, DK);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, ir);
            } else if (factx->k->type == HTP_TYPE_TQ3_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, ir);
                fa_hvx_dequant_tq3_0_block(k_base, factx->size_k_row_padded, current_block_size, DK);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, ir);
            }

            const __fp16 * m_base = mask ? (const __fp16 *) (uintptr_t) dma_queue_pop(dma_q).dst : NULL; // M

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_QK, ir);
            fa_hvx_qk_block_group(p_buf, qk_scr, q_ptrs, G_local, k_base,
                                  factx->size_k_row_padded, DK, current_block_size, factx->scale);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_QK, ir);

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir);
            fa_hvx_softmax_block_group(p_buf, qk_scr, ms_arr, M_val, S_val, head_slope_bits, NULL,
                                       (const uint8_t *) m_base, 0u, G_local, current_block_size,
                                       has_softcap, softcap_f16_bits);

            // Prefetch K and mask for step + 2 so they overlap with V accumulation
            if (step + 2 < n_active_blocks) {
                const uint32_t next_ib = active_blocks[step + 2];
                const uint32_t next_ic_start = next_ib * FLASH_ATTN_BLOCK_SIZE;
                const uint32_t next_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - next_ic_start);

                const dma_addr_t k_src = k->data + (dma_addr_t) next_ic_start * nbk1 + (dma_addr_t) ik2 * nbk2 + (dma_addr_t) ik3 * nbk3;
                dma_queue_push(dma_q, dma_make_data(k_base, k_src), factx->size_k_row_padded, nbk1, size_k_row, next_block_size);

                if (mask) {
                    const dma_addr_t m_src = mp_base + (dma_addr_t) next_ic_start * sizeof(__fp16);
                    dma_cache_dm_push(dma_q, m_cache, step + 2u, m_src, next_block_size * 2, next_block_size * 2, next_block_size * 2, 1);
                }
            }

            uint8_t * v_base = (void *) dma_queue_pop(dma_q).dst; // V
            if (factx->v->type == HTP_TYPE_Q8_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, ir);
                fa_hvx_dequant_q8_0_block(v_base, factx->size_v_row_padded, current_block_size, DV);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, ir);
            } else if (factx->v->type == HTP_TYPE_Q4_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, ir);
                fa_hvx_dequant_q4_0_block(v_base, factx->size_v_row_padded, current_block_size, DV);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, ir);
            } else if (factx->v->type == HTP_TYPE_TQ4_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, ir);
                fa_hvx_dequant_tq4_0_block(v_base, factx->size_v_row_padded, current_block_size, DV);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, ir);
            } else if (factx->v->type == HTP_TYPE_TQ3_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, ir);
                fa_hvx_dequant_tq3_0_block(v_base, factx->size_v_row_padded, current_block_size, DV);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, ir);
            }

            fa_hvx_v_acc_block_group(vkq_ptrs, p_buf, ms_arr, G_local, v_base,
                                     factx->size_v_row_padded, DV, current_block_size);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir);

            if (step + 2 < n_active_blocks) {
                const uint32_t next_ib = active_blocks[step + 2];
                const uint32_t next_ic_start = next_ib * FLASH_ATTN_BLOCK_SIZE;
                const uint32_t next_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - next_ic_start);

                const dma_addr_t v_src = v->data + (dma_addr_t) next_ic_start * nbv1 + (dma_addr_t) iv2 * nbv2 + (dma_addr_t) iv3 * nbv3;
                dma_queue_push(dma_q, dma_make_data(v_base, v_src), factx->size_v_row_padded, nbv1, size_v_row, next_block_size);
            }
        } // end for step

        for (uint32_t g = 0; g < G_local; ++g) {
            fa_hvx_undeal_vkq32(vkq_ptrs[g], DV);
        }

        for (uint32_t g = 0; g < G_local; ++g) {
            const uint32_t head_ir = ir + g;
            const uint32_t r_iq3   = fastdiv(head_ir, &factx->src0_div21);
            const uint32_t r_iq2   = fastdiv(head_ir - r_iq3*neq2*neq1, &factx->src0_div1);
            const uint32_t r_iq1   = (head_ir - r_iq3*neq2*neq1 - r_iq2 * neq1);

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, head_ir);
            fa_hvx_finalize_and_store_row(factx, dst, r_iq1, r_iq2, r_iq3, M_val[g], S_val[g], vkq_ptrs[g], DV);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, head_ir);
        }

        ir += G_local;
    }
}

// ============================================================================
// HMX Phase args and thread logic
// ============================================================================

typedef struct {
    struct hmx_fa_context * factx;
    uint32_t                kv_rows;
    size_t                  src_stride;
    void *                  curr_k;
    uint32_t                kv_start;
    uint32_t                rows_per_t;
    size_t                  buf_idx;
} fa_k_int_args_t;

static void fa_k_interleave_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_k_int_args_t *       args  = (fa_k_int_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const uint32_t total_rows = args->kv_rows;
    const uint32_t rows_per_t = args->rows_per_t;
    const uint32_t start      = i * rows_per_t;
    const uint32_t end        = (uint32_t) hex_smin(start + rows_per_t, total_rows);

    if (start >= total_rows) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
    if (factx->k->type == HTP_TYPE_Q8_0) {
        if (factx->DK == factx->DK_pad && (factx->DK % 64u) == 0u) {
            fa_hmx_interleave_k_q8_0(factx->vtcm_k_tiles[args->buf_idx], (const uint8_t *) args->curr_k,
                                     total_rows, factx->DK, args->src_stride * sizeof(__fp16), start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_q8_0_block((uint8_t *) args->curr_k + start * args->src_stride * sizeof(__fp16),
                                  args->src_stride * sizeof(__fp16), end - start, factx->DK);
    } else if (factx->k->type == HTP_TYPE_Q4_0) {
        if (factx->DK == factx->DK_pad && (factx->DK % 64u) == 0u) {
            fa_hmx_interleave_k_q4_0(factx->vtcm_k_tiles[args->buf_idx], (const uint8_t *) args->curr_k,
                                     total_rows, factx->DK, args->src_stride * sizeof(__fp16), start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_q4_0_block((uint8_t *) args->curr_k + start * args->src_stride * sizeof(__fp16),
                                  args->src_stride * sizeof(__fp16), end - start, factx->DK);
    } else if (factx->k->type == HTP_TYPE_TQ4_0) {
        if (factx->DK == factx->DK_pad && (factx->DK % 128u) == 0u) {
            fa_hmx_interleave_k_tq4_0(factx->vtcm_k_tiles[args->buf_idx], (const uint8_t *) args->curr_k,
                                      total_rows, factx->DK, args->src_stride * sizeof(__fp16), start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_tq4_0_block((uint8_t *) args->curr_k + start * args->src_stride * sizeof(__fp16),
                                   args->src_stride * sizeof(__fp16), end - start, factx->DK);
    } else if (factx->k->type == HTP_TYPE_TQ3_0) {
        if (factx->DK == factx->DK_pad && (factx->DK % 128u) == 0u) {
            fa_hmx_interleave_k_tq3_0(factx->vtcm_k_tiles[args->buf_idx], (const uint8_t *) args->curr_k,
                                      total_rows, factx->DK, args->src_stride * sizeof(__fp16), start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_tq3_0_block((uint8_t *) args->curr_k + start * args->src_stride * sizeof(__fp16),
                                   args->src_stride * sizeof(__fp16), end - start, factx->DK);
    }
    hmx_interleave_rows_to_tiles(factx->vtcm_k_tiles[args->buf_idx], (const __fp16 *) args->curr_k, total_rows, factx->DK_pad,
                             args->src_stride, start, end);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
}

// The fused quantized K/V packers (Q8_0, Q4_0, TQ4_0, TQ3_0) all write disjoint
// row pairs. At DK/DV == 256, use the available HVX workers even on short tails
// and omit workers that would receive no rows, keeping the same pair boundaries
// for full blocks and the same padding for odd tails.
static inline bool fa_fused_quant_interleave_type(uint32_t type) {
    return type == HTP_TYPE_Q8_0 || type == HTP_TYPE_Q4_0 || type == HTP_TYPE_TQ4_0 || type == HTP_TYPE_TQ3_0;
}

static inline uint32_t fa_quant_interleave_workers(uint32_t kv_rows, uint32_t * rows_per_t) {
    *rows_per_t = hex_smax(*rows_per_t, 2u);
    return hex_smax(hmx_ceil_div(kv_rows, *rows_per_t), 1u);
}

static void fa_phase_k_interleave(struct hmx_fa_context * factx, uint32_t kv_rows, size_t src_stride, void * curr_k, uint32_t kv_start, size_t buf_idx) {
    work_queue_t wp = factx->octx->ctx->hvx_queue;
    const bool use_quant_workers = fa_fused_quant_interleave_type(factx->k->type) && factx->DK == 256;
    uint32_t n = 1;
    if (factx->n_hvx > 1 && (kv_rows >= factx->n_hvx * 2 || use_quant_workers)) {
        n = factx->n_hvx;
    }
    uint32_t rows_per_t = hex_align_up(hmx_ceil_div(kv_rows, n), 2);
    if (use_quant_workers) {
        n = fa_quant_interleave_workers(kv_rows, &rows_per_t);
    }
    fa_k_int_args_t args = { factx, kv_rows, src_stride, curr_k, kv_start, rows_per_t, buf_idx };
    work_queue_run(wp, fa_k_interleave_thread, &args, n);
}

typedef struct {
    struct hmx_fa_context * factx;
    uint32_t                kv_rows;
    size_t                  src_stride;
    void *                  v_src;
    void *                  v_tiles_dst;
    size_t                  n_col_tiles;
    uint32_t                kv_start;
    uint32_t                rows_per_t;
} fa_v_int_args_t;

static void fa_v_interleave_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_v_int_args_t *       args  = (fa_v_int_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const uint32_t total_rows = args->kv_rows;
    const uint32_t rows_per_t = args->rows_per_t;
    const uint32_t start      = i * rows_per_t;
    const uint32_t end        = (uint32_t) hex_smin(start + rows_per_t, total_rows);

    if (start >= total_rows) {
        return;
    }

    __fp16 * v_tiles_dst = (__fp16 *) args->v_tiles_dst;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
    if (factx->v->type == HTP_TYPE_Q8_0) {
        if (factx->DV == factx->DV_pad && (factx->DV % 64u) == 0u) {
            fa_hmx_interleave_v_q8_0(v_tiles_dst, (const uint8_t *) args->v_src,
                                     total_rows, factx->DV, args->src_stride * sizeof(__fp16),
                                     (uint32_t) args->n_col_tiles, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_q8_0_block((uint8_t *) args->v_src + start * args->src_stride * sizeof(__fp16),
                                  args->src_stride * sizeof(__fp16), end - start, factx->DV);
    } else if (factx->v->type == HTP_TYPE_Q4_0) {
        if (factx->DV == factx->DV_pad && (factx->DV % 64u) == 0u) {
            fa_hmx_interleave_v_q4_0(v_tiles_dst, (const uint8_t *) args->v_src,
                                     total_rows, factx->DV, args->src_stride * sizeof(__fp16),
                                     (uint32_t) args->n_col_tiles, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_q4_0_block((uint8_t *) args->v_src + start * args->src_stride * sizeof(__fp16),
                                  args->src_stride * sizeof(__fp16), end - start, factx->DV);
    } else if (factx->v->type == HTP_TYPE_TQ4_0) {
        if (factx->DV == factx->DV_pad && (factx->DV % 128u) == 0u) {
            fa_hmx_interleave_v_tq4_0(v_tiles_dst, (const uint8_t *) args->v_src,
                                      total_rows, factx->DV, args->src_stride * sizeof(__fp16),
                                      (uint32_t) args->n_col_tiles, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_tq4_0_block((uint8_t *) args->v_src + start * args->src_stride * sizeof(__fp16),
                                   args->src_stride * sizeof(__fp16), end - start, factx->DV);
    } else if (factx->v->type == HTP_TYPE_TQ3_0) {
        if (factx->DV == factx->DV_pad && (factx->DV % 128u) == 0u) {
            fa_hmx_interleave_v_tq3_0(v_tiles_dst, (const uint8_t *) args->v_src,
                                      total_rows, factx->DV, args->src_stride * sizeof(__fp16),
                                      (uint32_t) args->n_col_tiles, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_tq3_0_block((uint8_t *) args->v_src + start * args->src_stride * sizeof(__fp16),
                                   args->src_stride * sizeof(__fp16), end - start, factx->DV);
    }
    hmx_interleave_cols_to_tiles(v_tiles_dst, (const __fp16 *) args->v_src, total_rows, factx->DV_pad,
                             args->src_stride, (uint32_t) args->n_col_tiles, start, end);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
}

static void fa_phase_v_interleave(struct hmx_fa_context * factx,
                                  uint32_t                kv_rows,
                                  size_t                  src_stride,
                                  void *                  v_src,
                                  void *                  v_tiles_dst,
                                  size_t                  n_col_tiles,
                                  uint32_t                kv_start) {
    work_queue_t wp = factx->octx->ctx->hvx_queue;
    const bool use_quant_workers = fa_fused_quant_interleave_type(factx->v->type) && factx->DV == 256;
    uint32_t n = 1;
    if (factx->n_hvx > 1 && (kv_rows >= factx->n_hvx * 2 || use_quant_workers)) {
        n = factx->n_hvx;
    }
    uint32_t rows_per_t = hex_align_up(hmx_ceil_div(kv_rows, n), 2);
    if (use_quant_workers) {
        n = fa_quant_interleave_workers(kv_rows, &rows_per_t);
    }
    fa_v_int_args_t args = { factx, kv_rows, src_stride, v_src, v_tiles_dst, n_col_tiles, kv_start, rows_per_t };
    work_queue_run(wp, fa_v_interleave_thread, &args, n);

    // Zero tail rows [align_up(kv_rows, 2), align_up(kv_rows, 32)) of the last V row-tile
    // so HMX P*V never multiplies 0.0h against stale NaN/Inf in VTCM (e.g. aliased q_dma).
    const uint32_t rem = kv_rows & 31u;
    if (rem > 0u) {
        const uint32_t rp_start = (rem + 1u) >> 1;
        if (rp_start < 16u) {
            const uint32_t   r0               = kv_rows >> 5;
            const size_t     tile_stride_elms = n_col_tiles * HMX_FP16_TILE_N_ELMS;
            const size_t     dv_tiles         = factx->DV_pad / HMX_FP16_TILE_N_COLS;
            const HVX_Vector vzero            = Q6_V_vzero();
            __fp16 *         v_base           = (__fp16 *) v_tiles_dst;
            for (size_t d = 0; d < dv_tiles; ++d) {
                HVX_Vector * tile = (HVX_Vector *) (v_base + d * tile_stride_elms + (size_t) r0 * HMX_FP16_TILE_N_ELMS);
                for (uint32_t rp = rp_start; rp < 16u; ++rp) {
                    tile[rp] = vzero;
                }
            }
        }
    }
}

typedef struct {
    struct hmx_fa_context *   factx;
    const struct htp_tensor * q;
    uint32_t                  q_start;
    uint32_t                  kv_head;
    uint32_t                  ib3;
    size_t                    n_rows_g;
    size_t                    rows_per_t;
    size_t                    n_rows_q;
    bool                      q_transposed;
    atomic_uint               barrier;
} fa_q_load_args_t;

static void fa_q_load_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_q_load_args_t *      args  = (fa_q_load_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g = args->n_rows_g;
    const size_t G        = factx->G;
    const size_t DK       = factx->DK;

    // Partition the padded Q rows (g_br) across threads.
    // Keep start/end even so r and r+1 are always in the same thread's range.
    const size_t rows_per_t = args->rows_per_t;
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, factx->g_br);

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_Q_PREP, (uint16_t) (args->q_start * G + start));

    // Parallel initialization of per-block state
    {
        const uint32_t g_br = factx->g_br;
        const uint32_t DV   = factx->DV;

        const size_t col_vec_bytes = factx->col_vec_bytes;
        const size_t d_tile_bytes  = factx->d_tile_bytes;

        // Initialize vtcm_l_vec & vtcm_m_vec
        const size_t l_bytes_per_t = hex_align_up(col_vec_bytes / n, 128);
        const size_t l_start       = i * l_bytes_per_t;
        const size_t l_end         = hex_smin(l_start + l_bytes_per_t, col_vec_bytes);

        const size_t m_bytes_per_t = hex_align_up(col_vec_bytes / n, 128);
        const size_t m_start       = i * m_bytes_per_t;
        const size_t m_end         = hex_smin(m_start + m_bytes_per_t, col_vec_bytes);

        if (l_start < col_vec_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_l_vec + l_start, 0, l_end - l_start);
        }
        if (m_start < col_vec_bytes) {
            hvx_splat_f32_a((char *) factx->vtcm_m_vec + m_start, HTP_FA_M_INITIAL_VAL, (m_end - m_start) / sizeof(float));
        }

        // Zero the whole rescale region: vtcm_d_tiles[0], the optional vtcm_d_tiles[1]
        // and vtcm_d_inv_l are equal-sized and allocated back to back, so one run covers
        // them all.  The scatter only ever writes the diagonal, ignore the rest.
        const size_t d_bytes_per_t = hex_align_up(d_tile_bytes / n, 128);
        const size_t d_start       = i * d_bytes_per_t;
        const size_t d_end         = hex_smin(d_start + d_bytes_per_t, d_tile_bytes);
        if (d_start < d_tile_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_d_tiles[0] + d_start, 0, d_end - d_start);
        }
    }

    if (start < factx->g_br) {
        const struct htp_tensor * q       = args->q;
        const uint32_t            q_start = args->q_start;
        const uint32_t            kv_head = args->kv_head;
        const uint32_t            ib3     = args->ib3;

        const bool use_q_dma = (factx->vtcm_q_dma != NULL);

        __fp16 * q_tiles = factx->vtcm_q_tiles;
        const size_t DK_pad = factx->DK_pad;
        if (use_q_dma) {
            const size_t g_rows_end = hex_smin(end, n_rows_g);
            const uint32_t d_limit = factx->is_q_fp32 ? DK / 32 : DK / 64;

            uint8_t * q_flat  = (uint8_t *) factx->vtcm_q_dma;
            if (DK_pad != DK || (DK % 64u) != 0u) {
                if (factx->is_q_fp32) {
                    hmx_fa_q_prep_fp32_pad(q_tiles, q_flat, start, end, g_rows_end, DK, DK_pad, G, args->n_rows_q, &factx->div_G, args->q_transposed);
                } else {
                    hmx_fa_q_prep_fp16_pad(q_tiles, q_flat, start, end, g_rows_end, DK, DK_pad, G, args->n_rows_q, &factx->div_G, args->q_transposed);
                }
            } else if (factx->is_q_fp32) {
                switch (d_limit) {
                case 2:  hmx_fa_q_prep_fp32_d2(q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, args->q_transposed); break;
                case 4:  hmx_fa_q_prep_fp32_d4(q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, args->q_transposed); break;
                default: hmx_fa_q_prep_fp32(   q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, d_limit, args->q_transposed); break;
                }
            } else {
                switch (d_limit) {
                case 1:  hmx_fa_q_prep_fp16_d1(q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, args->q_transposed); break;
                case 2:  hmx_fa_q_prep_fp16_d2(q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, args->q_transposed); break;
                default: hmx_fa_q_prep_fp16(   q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, d_limit, args->q_transposed); break;
                }
            }
        } else {
            // Fallback: direct-from-DDR/L2 path
            hmx_fa_q_prep_fallback(q_tiles, q->data, q->nb[1], q->nb[2], q->nb[3],
                                   q_start, kv_head, ib3, start, end, n_rows_g, G, DK, DK_pad, factx->is_q_fp32, &factx->div_G);
        }
    }

    // Synchronize threads before zeroing out vtcm_o_tiles[0] to prevent race condition
    if (n > 1) {
        atomic_fetch_sub(&args->barrier, 1);
        while (atomic_load(&args->barrier) > 0) {
            // spin wait
        }
    }

    // Zero out vtcm_o_tiles[0] as it was used as temp_q_vtcm
    {
        const uint32_t g_br = factx->g_br;
        const uint32_t DV   = factx->DV;
        const size_t o_tile_bytes  = factx->o_tile_bytes;
        const size_t o_bytes_per_t = hex_align_up(o_tile_bytes / n, 128);
        const size_t o_start       = i * o_bytes_per_t;
        const size_t o_end         = hex_smin(o_start + o_bytes_per_t, o_tile_bytes);
        if (o_start < o_tile_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_o_tiles[0] + o_start, 0, o_end - o_start);
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_Q_PREP, (uint16_t) (args->q_start * G + start));
}

static void fa_phase_q_load(struct hmx_fa_context *   factx,
                            const struct htp_tensor * q,
                            uint32_t                  q_start,
                            uint32_t                  kv_head,
                            uint32_t                  ib3,
                            size_t                    n_rows_g,
                            uint32_t                  n_rows_q) {
    work_queue_t wp = factx->octx->ctx->hvx_queue;
    uint32_t n = 1;
    if (factx->n_hvx > 1 && n_rows_g >= (size_t) (factx->n_hvx * 2)) {
        n = factx->n_hvx;
    }
    size_t rows_per_t = hex_align_up(hmx_ceil_div(factx->g_br, n), 2);
    fa_q_load_args_t args;
    args.factx = factx;
    args.q = q;
    args.q_start = q_start;
    args.kv_head = kv_head;
    args.ib3 = ib3;
    args.n_rows_g = n_rows_g;
    args.rows_per_t = rows_per_t;
    args.n_rows_q = n_rows_q;
    args.q_transposed = q->nb[1] < q->nb[2];
    atomic_init(&args.barrier, n);
    work_queue_run(wp, fa_q_load_thread, &args, n);
}

typedef struct {
    struct hmx_fa_context *   factx;
    const struct htp_tensor * dst;
    const __fp16 *            o_tile_src;
    uint32_t                  q_start;
    uint32_t                  kv_head;
    uint32_t                  ib3;
    size_t                    n_rows_g;
    size_t                    rows_per_t;
} fa_o_store_args_t;

static void fa_o_store_thread_f32(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_o_store_args_t *     args  = (fa_o_store_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g = args->n_rows_g;
    const size_t G        = factx->G;
    const size_t DV       = factx->DV;

    const size_t rows_per_t = args->rows_per_t;
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, n_rows_g);

    if (start >= n_rows_g) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));

    const struct htp_tensor * dst        = args->dst;
    const __fp16 *            o_tile_src = args->o_tile_src;
    const uint32_t            q_start    = args->q_start;
    const uint32_t            kv_head    = args->kv_head;
    const uint32_t            ib3        = args->ib3;

    const size_t DV_pad = factx->DV_pad;

    size_t q_idx = fastdiv(start, &factx->div_G);
    size_t h_idx = fastmodulo(start, G, &factx->div_G);

    for (size_t r = start; r < end; ++r) {
        float * out = (float *) ((uint8_t *) dst->data + (kv_head * G + h_idx) * dst->nb[1] +
                                 (q_start + q_idx) * dst->nb[2] + ib3 * dst->nb[3]);

        size_t         r0            = r / HMX_FP16_TILE_N_ROWS;
        size_t         r1            = r % HMX_FP16_TILE_N_ROWS;
        const __fp16 * tile_row_base = o_tile_src + r0 * HMX_FP16_TILE_N_ROWS * DV_pad;

        for (uint32_t d = 0; d < DV / 32; ++d) {
            const HVX_Vector * in_tile = (const HVX_Vector *) (tile_row_base + d * HMX_FP16_TILE_N_ELMS);
            HVX_VectorPair     vp      = hvx_vec_f16_to_f32_shuff(in_tile[r1 / 2]);
            if (r1 % 2 == 0) {
                *(HVX_UVector *) (out + d * 32) = Q6_V_lo_W(vp);
            } else {
                *(HVX_UVector *) (out + d * 32) = Q6_V_hi_W(vp);
            }
        }
        // Ragged tail: DV not a multiple of 32 (e.g. 72 -> last 8 lanes). Partial vector-write
        // for the remaining (DV % 32) floats.
        const uint32_t d_tail = DV / 32;
        const uint32_t rem    = DV - d_tail * 32;
        if (rem) {
            const HVX_Vector * in_tile = (const HVX_Vector *) (tile_row_base + d_tail * HMX_FP16_TILE_N_ELMS);
            HVX_VectorPair     vp      = hvx_vec_f16_to_f32_shuff(in_tile[r1 / 2]);
            HVX_Vector         vd      = (r1 % 2 == 0) ? Q6_V_lo_W(vp) : Q6_V_hi_W(vp);
            hvx_vec_store_u((void *) (out + d_tail * 32), rem * sizeof(float), vd);
        }

        h_idx++;
        if (h_idx == G) {
            h_idx = 0;
            q_idx++;
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));
}

static void fa_o_store_thread_f16(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_o_store_args_t *     args  = (fa_o_store_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g   = args->n_rows_g;
    const size_t rows_per_t = args->rows_per_t;
    const size_t G          = factx->G;
    const size_t DV         = factx->DV;
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, n_rows_g);

    if (start >= n_rows_g) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));

    const struct htp_tensor * dst        = args->dst;
    const __fp16 *            o_tile_src = args->o_tile_src;
    const uint32_t            q_start    = args->q_start;
    const uint32_t            kv_head    = args->kv_head;
    const uint32_t            ib3        = args->ib3;

    // O-tiles use the padded head dim (DV_pad); dst holds the real DV lanes.
    const size_t DV_pad = factx->DV_pad;

    size_t q_idx = fastdiv(start, &factx->div_G);
    size_t h_idx = fastmodulo(start, G, &factx->div_G);

    for (size_t r = start; r < end; ++r) {
        __fp16 * out = (__fp16 *) ((uint8_t *) dst->data + (kv_head * G + h_idx) * dst->nb[1] +
                                   (q_start + q_idx) * dst->nb[2] + ib3 * dst->nb[3]);

        size_t         r0            = r / HMX_FP16_TILE_N_ROWS;
        size_t         r1            = r % HMX_FP16_TILE_N_ROWS;
        const __fp16 * tile_row_base = o_tile_src + r0 * HMX_FP16_TILE_N_ROWS * DV_pad;

        for (uint32_t d = 0; d < DV / 64; ++d) {
            const __fp16 *     in_dtile = tile_row_base + d * HMX_FP16_TILE_N_ELMS * 2;
            const HVX_Vector * pv_in0   = ((const HVX_Vector *) in_dtile) + r1 / 2;
            const HVX_Vector * pv_in1   = pv_in0 + 16;
            HVX_VectorPair     vp       = Q6_W_vdeal_VVR(*pv_in1, *pv_in0, -2);
            if (r1 % 2 == 0) {
                *(HVX_UVector *) (out + d * 64) = Q6_V_lo_W(vp);
            } else {
                *(HVX_UVector *) (out + d * 64) = Q6_V_hi_W(vp);
            }
        }
        // Ragged tail when DV is not a multiple of 64.
        const uint32_t d_tail = DV / 64;
        const uint32_t rem    = DV - d_tail * 64;
        if (rem) {
            const __fp16 *     in_dtile = tile_row_base + d_tail * HMX_FP16_TILE_N_ELMS * 2;
            const HVX_Vector * pv_in0   = ((const HVX_Vector *) in_dtile) + r1 / 2;
            HVX_Vector         v_in1    = (rem > 32) ? *(pv_in0 + 16) : Q6_V_vzero();
            HVX_VectorPair     vp       = Q6_W_vdeal_VVR(v_in1, *pv_in0, -2);
            HVX_Vector         vd       = (r1 % 2 == 0) ? Q6_V_lo_W(vp) : Q6_V_hi_W(vp);
            hvx_vec_store_u((void *) (out + d_tail * 64), rem * sizeof(__fp16), vd);
        }

        h_idx++;
        if (h_idx == G) {
            h_idx = 0;
            q_idx++;
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));
}

static void fa_phase_o_store(struct hmx_fa_context *   factx,
                             const struct htp_tensor * dst,
                             const __fp16 *            o_tile_src,
                             uint32_t                  q_start,
                             uint32_t                  kv_head,
                             uint32_t                  ib3,
                             size_t                    n_rows_g) {
    work_queue_t wp = factx->octx->ctx->hvx_queue;
    uint32_t n = 1;
    if (factx->n_hvx > 1 && n_rows_g >= (size_t) (factx->n_hvx * 2)) {
        n = factx->n_hvx;
    }
    size_t rows_per_t = hmx_ceil_div(n_rows_g, n);
    fa_o_store_args_t args = { factx, dst, o_tile_src, q_start, kv_head, ib3, n_rows_g, rows_per_t };
    work_queue_func_t store_fn = factx->is_dst_fp32 ? fa_o_store_thread_f32 : fa_o_store_thread_f16;
    work_queue_run(wp, store_fn, &args, n);
}

typedef struct {
    struct hmx_fa_context *   factx;
    size_t                    buf_idx;
    size_t                    kv_rows;
    size_t                    n_rows_g;
    size_t                    n_col_tiles;
    size_t                    n_tiles_per_bc;
    size_t                    n_row_tiles;
    size_t                    n_row_tiles_g_br;
    uint32_t                  Bc;
    uint32_t                  G;
    uint32_t                  kv_head;
    uint32_t                  kv_start;
    uint32_t                  q_start;
    uint32_t                  ib3;
    bool                      has_alibi;  // true when max_bias != 0 (need slope * mask + add)
    __fp16 *                  slopes;
    const struct htp_tensor * mask;
    const __fp16 *            mask_vtcm;             // VTCM mask buffer base (NULL = DDR fallback)
    size_t                    mask_vtcm_row_stride;  // elements (__fp16) per row in VTCM mask buffer
    struct fastdiv_values     thread_div;
    uint32_t                  pairs_per_t;           // row-pairs per thread in pair-parallel softmax
    const uint32_t *          pre_active_bits;       // optional pre-classified per-query active bitmasks
    const uint32_t *          pre_zero_bits;         // optional pre-classified per-query all-zero bitmasks
    const uint32_t *          pre_binary_bits;       // optional pre-classified per-query pure-{+0.0h,-inf} bitmasks
} fa_softmax_args_t;

// On HVX < v79, hvx_vec_add_f16_f16(s, +0.0h) canonicalizes -0.0h -> +0.0h via qf32,
// and vsub_qf16(-0.0h, m) differs from vsub_qf16(+0.0h, m). Preserve 0-ULP parity on v73/v75.
static inline HVX_Vector fa_canon_zero_f16(HVX_Vector x) {
#if __HVX_ARCH__ < 79
    const HVX_Vector v_neg0 = Q6_Vh_vsplat_R(0x8000);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(x, v_neg0), Q6_V_vzero(), x);
#else
    return x;
#endif
}

// Pre-classify up to 64 unique mask rows (kv_rows <= 2048 -> <= 32 64-element chunks):
//   active_bits[q]: bit ci = 1 iff chunk ci has at least one lane > -16.0h within kv_rows.
//   zero_bits[q]:   bit ci = 1 iff full chunk ci (ci < kv_rows / 64) has all 64 lanes == +0.0h.
//   binary_bits[q]: bit ci = 1 iff every active lane (> -16.0h) in chunk ci is exact +0.0h (0x0000),
//                   enabling the 0-ULP zero-arithmetic mask path (no vm*log2e, no s+vms).
// Packs 4 vectors (256 columns) into 4x4-bit nibbles per halfword and runs ONE branchless 6-step
// horizontal OR reduction (~12x fewer reductions than per-vector fa_vec_any_nz, 0 HVX spills).
static __attribute__((noinline)) void fa_classify_mask_rows(
        const __fp16 * restrict mask_vtcm,
        size_t                  mask_stride,
        uint32_t                qi_lo,
        uint32_t                n_q,
        uint32_t                kv_rows,
        uint32_t * restrict     out_active,
        uint32_t * restrict     out_zero,
        uint32_t * restrict     out_binary) {
    const HVX_Vector     v_threshold = Q6_Vh_vsplat_R(0xcc00);  // fp16 -16.0
    const HVX_Vector     v_zero      = Q6_V_vzero();
    // Per-element 3-bit flags in nibble 0:
    //   bit 0 (0x0001): active (> -16.0h)
    //   bit 1 (0x0002): non-(+0.0h) (vm != 0x0000)
    //   bit 2 (0x0004): active && non-(+0.0h) (non-binary)
    const HVX_Vector     v_b0        = Q6_Vh_vsplat_R(0x0001);
    const HVX_Vector     v_b1        = Q6_Vh_vsplat_R(0x0002);
    const HVX_Vector     v_b02       = Q6_Vh_vsplat_R(0x0005);
    const uint32_t       n_full      = kv_rows >> 6;
    const uint32_t       rem         = kv_rows & 63u;

    for (uint32_t q = 0u; q < n_q; ++q) {
        const __fp16 * mask_row = mask_vtcm + (size_t) (qi_lo + q) * mask_stride;
        uint32_t       active   = 0u;
        uint32_t       zero     = 0u;
        uint32_t       binary   = 0u;

        uint32_t ci = 0u;
        for (; ci + 3u < n_full; ci += 4u) {
            const HVX_Vector     vm0 = *(const HVX_Vector *) (mask_row + ((size_t) (ci + 0u) << 6));
            const HVX_Vector     vm1 = *(const HVX_Vector *) (mask_row + ((size_t) (ci + 1u) << 6));
            const HVX_Vector     vm2 = *(const HVX_Vector *) (mask_row + ((size_t) (ci + 2u) << 6));
            const HVX_Vector     vm3 = *(const HVX_Vector *) (mask_row + ((size_t) (ci + 3u) << 6));

            const HVX_VectorPred qk0 = Q6_Q_vcmp_gt_VhfVhf(vm0, v_threshold);
            const HVX_VectorPred qz0 = Q6_Q_vcmp_eq_VhVh(vm0, v_zero);
            const HVX_Vector     f0  = Q6_V_vor_VV(Q6_V_vmux_QVV(qz0, v_zero, v_b1),
                                                   Q6_V_vand_QV(qk0, Q6_V_vmux_QVV(qz0, v_b0, v_b02)));

            const HVX_VectorPred qk1 = Q6_Q_vcmp_gt_VhfVhf(vm1, v_threshold);
            const HVX_VectorPred qz1 = Q6_Q_vcmp_eq_VhVh(vm1, v_zero);
            const HVX_Vector     f1  = Q6_V_vor_VV(Q6_V_vmux_QVV(qz1, v_zero, v_b1),
                                                   Q6_V_vand_QV(qk1, Q6_V_vmux_QVV(qz1, v_b0, v_b02)));

            const HVX_VectorPred qk2 = Q6_Q_vcmp_gt_VhfVhf(vm2, v_threshold);
            const HVX_VectorPred qz2 = Q6_Q_vcmp_eq_VhVh(vm2, v_zero);
            const HVX_Vector     f2  = Q6_V_vor_VV(Q6_V_vmux_QVV(qz2, v_zero, v_b1),
                                                   Q6_V_vand_QV(qk2, Q6_V_vmux_QVV(qz2, v_b0, v_b02)));

            const HVX_VectorPred qk3 = Q6_Q_vcmp_gt_VhfVhf(vm3, v_threshold);
            const HVX_VectorPred qz3 = Q6_Q_vcmp_eq_VhVh(vm3, v_zero);
            const HVX_Vector     f3  = Q6_V_vor_VV(Q6_V_vmux_QVV(qz3, v_zero, v_b1),
                                                   Q6_V_vand_QV(qk3, Q6_V_vmux_QVV(qz3, v_b0, v_b02)));

            HVX_Vector pack = Q6_V_vor_VV(
                Q6_V_vor_VV(f0, Q6_Vh_vasl_VhR(f1, 4)),
                Q6_V_vor_VV(Q6_Vh_vasl_VhR(f2, 8), Q6_Vh_vasl_VhR(f3, 12)));

            pack = Q6_V_vor_VV(pack, Q6_V_vror_VR(pack, 64));
            pack = Q6_V_vor_VV(pack, Q6_V_vror_VR(pack, 32));
            pack = Q6_V_vor_VV(pack, Q6_V_vror_VR(pack, 16));
            pack = Q6_V_vor_VV(pack, Q6_V_vror_VR(pack, 8));
            pack = Q6_V_vor_VV(pack, Q6_V_vror_VR(pack, 4));
            pack = Q6_V_vor_VV(pack, Q6_V_vror_VR(pack, 2));
            const uint32_t m16 = (uint32_t) Q6_R_vextract_VR(pack, 0);

            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t nib = (m16 >> (k * 4u)) & 7u;
                const uint32_t bit = 1u << (ci + k);
                if (nib & 1u)         active |= bit;
                if ((nib & 2u) == 0u) zero   |= bit;
                if ((nib & 4u) == 0u) binary |= bit;
            }
        }
        for (; ci < n_full; ++ci) {
            const HVX_Vector     vm = *(const HVX_Vector *) (mask_row + ((size_t) ci << 6));
            const HVX_VectorPred qk = Q6_Q_vcmp_gt_VhfVhf(vm, v_threshold);
            const HVX_VectorPred qz = Q6_Q_vcmp_eq_VhVh(vm, v_zero);
            HVX_Vector           f  = Q6_V_vor_VV(Q6_V_vmux_QVV(qz, v_zero, v_b1),
                                                  Q6_V_vand_QV(qk, Q6_V_vmux_QVV(qz, v_b0, v_b02)));
            f = Q6_V_vor_VV(f, Q6_V_vror_VR(f, 64));
            f = Q6_V_vor_VV(f, Q6_V_vror_VR(f, 32));
            f = Q6_V_vor_VV(f, Q6_V_vror_VR(f, 16));
            f = Q6_V_vor_VV(f, Q6_V_vror_VR(f, 8));
            f = Q6_V_vor_VV(f, Q6_V_vror_VR(f, 4));
            f = Q6_V_vor_VV(f, Q6_V_vror_VR(f, 2));
            const uint32_t nib = (uint32_t) Q6_R_vextract_VR(f, 0) & 7u;
            const uint32_t bit = 1u << ci;
            if (nib & 1u)         active |= bit;
            if ((nib & 2u) == 0u) zero   |= bit;
            if ((nib & 4u) == 0u) binary |= bit;
        }
        if (rem > 0u) {
            const HVX_Vector     vm     = *(const HVX_Vector *) (mask_row + ((size_t) n_full << 6));
            const HVX_VectorPred q_tail = Q6_Q_vsetq2_R(rem * sizeof(__fp16));
            const HVX_VectorPred qk     = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(vm, v_threshold), q_tail);
            const HVX_VectorPred qz = Q6_Q_vcmp_eq_VhVh(vm, v_zero);
            HVX_Vector           f  = Q6_V_vand_QV(qk, Q6_V_vmux_QVV(qz, v_b0, v_b02));
            f = Q6_V_vor_VV(f, Q6_V_vror_VR(f, 64));
            f = Q6_V_vor_VV(f, Q6_V_vror_VR(f, 32));
            f = Q6_V_vor_VV(f, Q6_V_vror_VR(f, 16));
            f = Q6_V_vor_VV(f, Q6_V_vror_VR(f, 8));
            f = Q6_V_vor_VV(f, Q6_V_vror_VR(f, 4));
            f = Q6_V_vor_VV(f, Q6_V_vror_VR(f, 2));
            const uint32_t nib = (uint32_t) Q6_R_vextract_VR(f, 0) & 7u;
            const uint32_t bit = 1u << n_full;
            if (nib & 1u)         active |= bit;
            if ((nib & 4u) == 0u) binary |= bit;
        }
        out_active[q] = active;
        out_zero[q]   = zero;
        if (out_binary) {
            out_binary[q] = binary;
        }
    }
}

// Branchless 2x-unrolled S-load + pure-binary mask apply + rowmax (0-ULP bit-exact, 0 HVX spills).
// Precondition: every active lane (> -16.0h) of mask_row across active_bits has exact +0.0h (0x0000).
// Returns V1:0 = {rowmax1, rowmax0} directly in HVX registers.
static __attribute__((noinline)) HVX_VectorPair fa_sfm_load_binary_mask_pair(
        const __fp16 * restrict s_ld_base,
        const __fp16 * restrict mask_row,
        HVX_Vector * restrict   buf0,
        HVX_Vector * restrict   buf1,
        uint32_t                r1_half,
        uint32_t                kv_rows,
        uint32_t                active_bits) {
    const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);
    HVX_Vector       rmax0       = v_neg_inf;
    HVX_Vector       rmax1       = v_neg_inf;
    const uint32_t   n_full      = kv_rows >> 6;
    const uint32_t   rem         = kv_rows & 63u;
    const uint32_t   full_mask   = (n_full >= 32u) ? 0xffffffffu : ((1u << n_full) - 1u);
    uint32_t         m           = active_bits & full_mask;

    #pragma clang loop unroll(disable)
    while ((m & (m - 1u)) != 0u) {
        const uint32_t ci0 = (uint32_t) __builtin_ctz(m);
        m                 &= m - 1u;
        const uint32_t ci1 = (uint32_t) __builtin_ctz(m);
        m                 &= m - 1u;

        const HVX_Vector * s0  = ((const HVX_Vector *) (s_ld_base + (size_t) ci0 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        const HVX_Vector * s1  = ((const HVX_Vector *) (s_ld_base + (size_t) ci1 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        const HVX_Vector   vm0 = *(const HVX_Vector *) (mask_row + ((size_t) ci0 << 6));
        const HVX_Vector   vm1 = *(const HVX_Vector *) (mask_row + ((size_t) ci1 << 6));
        HVX_VectorPair     d0  = Q6_W_vdeal_VVR(s0[16], s0[0], -2);
        HVX_VectorPair     d1  = Q6_W_vdeal_VVR(s1[16], s1[0], -2);
        const HVX_VectorPred qk0 = Q6_Q_vcmp_gt_VhfVhf(vm0, v_threshold);
        const HVX_VectorPred qk1 = Q6_Q_vcmp_gt_VhfVhf(vm1, v_threshold);
        HVX_Vector       sr00  = Q6_V_vmux_QVV(qk0, fa_canon_zero_f16(Q6_V_lo_W(d0)), v_neg_inf);
        HVX_Vector       sr10  = Q6_V_vmux_QVV(qk0, fa_canon_zero_f16(Q6_V_hi_W(d0)), v_neg_inf);
        HVX_Vector       sr01  = Q6_V_vmux_QVV(qk1, fa_canon_zero_f16(Q6_V_lo_W(d1)), v_neg_inf);
        HVX_Vector       sr11  = Q6_V_vmux_QVV(qk1, fa_canon_zero_f16(Q6_V_hi_W(d1)), v_neg_inf);

        buf0[ci0] = sr00;
        buf1[ci0] = sr10;
        buf0[ci1] = sr01;
        buf1[ci1] = sr11;
        rmax0     = Q6_Vhf_vmax_VhfVhf(rmax0, Q6_Vhf_vmax_VhfVhf(sr00, sr01));
        rmax1     = Q6_Vhf_vmax_VhfVhf(rmax1, Q6_Vhf_vmax_VhfVhf(sr10, sr11));
    }
    if (m != 0u) {
        const uint32_t       ci  = (uint32_t) __builtin_ctz(m);
        const HVX_Vector *   s0  = ((const HVX_Vector *) (s_ld_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        const HVX_Vector     vm  = *(const HVX_Vector *) (mask_row + ((size_t) ci << 6));
        HVX_VectorPair       d   = Q6_W_vdeal_VVR(s0[16], s0[0], -2);
        const HVX_VectorPred qk  = Q6_Q_vcmp_gt_VhfVhf(vm, v_threshold);
        HVX_Vector           sr0 = Q6_V_vmux_QVV(qk, fa_canon_zero_f16(Q6_V_lo_W(d)), v_neg_inf);
        HVX_Vector           sr1 = Q6_V_vmux_QVV(qk, fa_canon_zero_f16(Q6_V_hi_W(d)), v_neg_inf);
        buf0[ci] = sr0;
        buf1[ci] = sr1;
        rmax0    = Q6_Vhf_vmax_VhfVhf(rmax0, sr0);
        rmax1    = Q6_Vhf_vmax_VhfVhf(rmax1, sr1);
    }
    if (rem > 0u && ((active_bits >> n_full) & 1u)) {
        const HVX_Vector *   s0     = ((const HVX_Vector *) (s_ld_base + (size_t) n_full * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        const HVX_Vector     vm     = *(const HVX_Vector *) (mask_row + ((size_t) n_full << 6));
        HVX_VectorPair       d      = Q6_W_vdeal_VVR(s0[16], s0[0], -2);
        const HVX_VectorPred q_tail = Q6_Q_vsetq2_R(rem * sizeof(__fp16));
        const HVX_VectorPred qk     = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(vm, v_threshold), q_tail);
        HVX_Vector           sr0    = Q6_V_vmux_QVV(qk, fa_canon_zero_f16(Q6_V_lo_W(d)), v_neg_inf);
        HVX_Vector           sr1    = Q6_V_vmux_QVV(qk, fa_canon_zero_f16(Q6_V_hi_W(d)), v_neg_inf);
        buf0[n_full] = sr0;
        buf1[n_full] = sr1;
        rmax0        = Q6_Vhf_vmax_VhfVhf(rmax0, sr0);
        rmax1        = Q6_Vhf_vmax_VhfVhf(rmax1, sr1);
    }
    return Q6_W_vcombine_VV(rmax1, rmax0);
}

static inline HVX_Vector fa_sfm_sub_f16(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ >= 79
    return Q6_Vhf_vsub_VhfVhf(a, b);
#else
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(a, b));
#endif
}

// Direct interleaved S->P softmax for a sparse row-pair (r, r+1) whose active 64-col
// chunks are all pure-zero mask ((zero_bits & active_bits) == active_bits):
//   - Zero mask loads, zero vdeal, zero my_row_buf VTCM writes/reads, zero vshuff on P.
//   - 2x chunk-unrolled inner loops with paired hvx_vec_exp2_f16_le0_x2.
static __attribute__((noinline)) void fa_sfm_zero_chunks_direct_pair(
        const __fp16 * restrict s_ld_base,
        __fp16 * restrict       p_st_base,
        uint32_t                r1_half,
        uint32_t                n_c,
        uint32_t                active_bits,
        uint32_t                m_prev_pair,
        uint32_t * restrict     out_rowmax_pair,
        uint32_t * restrict     out_rowsum_pair) {
    const HVX_Vector v_neg_inf  = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_one_f16  = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const uint32_t   all_c_mask = (n_c == 32u) ? 0xffffffffu : ((1u << n_c) - 1u);

    // Pass 1: 2-chunk unrolled direct interleaved rowmax over active pure-zero chunks
    HVX_Vector rmax_a = v_neg_inf;
    HVX_Vector rmax_b = v_neg_inf;
    uint32_t   m      = active_bits;
    #pragma clang loop unroll(disable)
    while ((m & (m - 1u)) != 0u) {
        const uint32_t     ci0 = (uint32_t) __builtin_ctz(m);
        m                     &= m - 1u;
        const uint32_t     ci1 = (uint32_t) __builtin_ctz(m);
        m                     &= m - 1u;
        const HVX_Vector * s0  = ((const HVX_Vector *) (s_ld_base + (size_t) ci0 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        const HVX_Vector * s1  = ((const HVX_Vector *) (s_ld_base + (size_t) ci1 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        rmax_a = Q6_Vhf_vmax_VhfVhf(rmax_a, Q6_Vhf_vmax_VhfVhf(fa_canon_zero_f16(s0[0]), fa_canon_zero_f16(s0[16])));
        rmax_b = Q6_Vhf_vmax_VhfVhf(rmax_b, Q6_Vhf_vmax_VhfVhf(fa_canon_zero_f16(s1[0]), fa_canon_zero_f16(s1[16])));
    }
    HVX_Vector rmax = Q6_Vhf_vmax_VhfVhf(rmax_a, rmax_b);
    if (m != 0u) {
        const uint32_t     ci = (uint32_t) __builtin_ctz(m);
        const HVX_Vector * s0 = ((const HVX_Vector *) (s_ld_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        rmax = Q6_Vhf_vmax_VhfVhf(rmax, Q6_Vhf_vmax_VhfVhf(fa_canon_zero_f16(s0[0]), fa_canon_zero_f16(s0[16])));
    }

    rmax = Q6_Vhf_vmax_VhfVhf(rmax, Q6_V_vror_VR(rmax, 4));
    rmax = Q6_Vhf_vmax_VhfVhf(rmax, Q6_V_vror_VR(rmax, 8));
    rmax = Q6_Vhf_vmax_VhfVhf(rmax, Q6_V_vror_VR(rmax, 16));
    rmax = Q6_Vhf_vmax_VhfVhf(rmax, Q6_V_vror_VR(rmax, 32));
    rmax = Q6_Vhf_vmax_VhfVhf(rmax, Q6_V_vror_VR(rmax, 64));

    const HVX_Vector v_dup_m01 = Q6_Vhf_vmax_VhfVhf(Q6_V_vsplat_R((int32_t) m_prev_pair), rmax);
    *out_rowmax_pair           = (uint32_t) Q6_R_vextract_VR(v_dup_m01, 0);

    // Pass 2: zero dead chunks, 2-chunk unrolled paired exp2 + direct P store + Vqf32 rowsum
    uint32_t dead = (~active_bits) & all_c_mask;
    while (dead != 0u) {
        const uint32_t ci = (uint32_t) __builtin_ctz(dead);
        dead             &= dead - 1u;
        HVX_Vector * out0 = ((HVX_Vector *) (p_st_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        out0[0]           = v_zero;
        out0[16]          = v_zero;
    }

    HVX_Vector sum0 = v_zero;
    HVX_Vector sum1 = v_zero;
    m               = active_bits;
    #pragma clang loop unroll(disable)
    while ((m & (m - 1u)) != 0u) {
        const uint32_t     ci0  = (uint32_t) __builtin_ctz(m);
        m                      &= m - 1u;
        const uint32_t     ci1  = (uint32_t) __builtin_ctz(m);
        m                      &= m - 1u;
        const HVX_Vector * s0   = ((const HVX_Vector *) (s_ld_base + (size_t) ci0 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        const HVX_Vector * s1   = ((const HVX_Vector *) (s_ld_base + (size_t) ci1 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        HVX_Vector *       out0 = ((HVX_Vector *)       (p_st_base + (size_t) ci0 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        HVX_Vector *       out1 = ((HVX_Vector *)       (p_st_base + (size_t) ci1 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        HVX_VectorPair     p01  = hvx_vec_exp2_f16_le0_x2(
            fa_sfm_sub_f16(fa_canon_zero_f16(s0[0]),  v_dup_m01),
            fa_sfm_sub_f16(fa_canon_zero_f16(s0[16]), v_dup_m01));
        HVX_VectorPair     p23  = hvx_vec_exp2_f16_le0_x2(
            fa_sfm_sub_f16(fa_canon_zero_f16(s1[0]),  v_dup_m01),
            fa_sfm_sub_f16(fa_canon_zero_f16(s1[16]), v_dup_m01));
        HVX_Vector p0 = Q6_V_lo_W(p01);
        HVX_Vector p1 = Q6_V_hi_W(p01);
        HVX_Vector p2 = Q6_V_lo_W(p23);
        HVX_Vector p3 = Q6_V_hi_W(p23);
        out0[0]       = p0;
        out0[16]      = p1;
        out1[0]       = p2;
        out1[16]      = p3;

        HVX_VectorPair q0 = Q6_Wqf32_vmpy_VhfVhf(p0, v_one_f16);
        HVX_VectorPair q1 = Q6_Wqf32_vmpy_VhfVhf(p1, v_one_f16);
        HVX_VectorPair q2 = Q6_Wqf32_vmpy_VhfVhf(p2, v_one_f16);
        HVX_VectorPair q3 = Q6_Wqf32_vmpy_VhfVhf(p3, v_one_f16);
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q0), Q6_V_lo_W(q1)));
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q2), Q6_V_lo_W(q3)));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q0), Q6_V_hi_W(q1)));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q2), Q6_V_hi_W(q3)));
    }
    if (m != 0u) {
        const uint32_t     ci   = (uint32_t) __builtin_ctz(m);
        const HVX_Vector * s0   = ((const HVX_Vector *) (s_ld_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        HVX_Vector *       out0 = ((HVX_Vector *)       (p_st_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        HVX_VectorPair     p01  = hvx_vec_exp2_f16_le0_x2(
            fa_sfm_sub_f16(fa_canon_zero_f16(s0[0]),  v_dup_m01),
            fa_sfm_sub_f16(fa_canon_zero_f16(s0[16]), v_dup_m01));
        HVX_Vector         p0   = Q6_V_lo_W(p01);
        HVX_Vector         p1   = Q6_V_hi_W(p01);
        out0[0]                 = p0;
        out0[16]                = p1;

        HVX_VectorPair q0 = Q6_Wqf32_vmpy_VhfVhf(p0, v_one_f16);
        HVX_VectorPair q1 = Q6_Wqf32_vmpy_VhfVhf(p1, v_one_f16);
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q0), Q6_V_lo_W(q1)));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q0), Q6_V_hi_W(q1)));
    }

    HVX_Vector sum01_sf = hvx_vec_reduce_sum_f32x2(Q6_Vsf_equals_Vqf32(sum0), Q6_Vsf_equals_Vqf32(sum1));
    HVX_Vector sum01_hf = hvx_vec_f32_to_f16(sum01_sf, sum01_sf);
    *out_rowsum_pair    = (uint32_t) Q6_R_vextract_VR(sum01_hf, 0);
}

// Direct interleaved S->P unmasked softmax over row-pairs r_vec_off in [off_lo, off_hi)
// of a single 64-row vector r_vec_idx:
//   - Operates directly on HMX-interleaved [row r, row r+1] tile vectors (zero vdeal, zero
//     vshuff, zero my_row_buf VTCM writes/reads — cuts VTCM traffic 25% and VTCM stores 50%).
//   - Fused 5-step dual-row max reduction and fused hvx_vec_reduce_sum_f32x2.
//   - 4-tile (128-col) unrolled inner loops with HVX constants hoisted across all row-pairs.
static __attribute__((noinline)) void fa_sfm_nomask_direct_rows(
        const __fp16 * restrict s_vec_base,
        __fp16 * restrict       p_vec_base,
        const uint16_t * restrict m_prev_arr,
        uint16_t * restrict     rowmax_arr,
        uint16_t * restrict     rowsum_arr,
        uint32_t                r_base,
        uint32_t                off_lo,
        uint32_t                off_hi,
        uint32_t                n_rows_g,
        uint32_t                kv_rows,
        uint32_t                Bc) {
    const HVX_Vector v_neg_inf    = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_one_f16    = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector v_zero       = Q6_V_vzero();
    const uint32_t   n_full_tiles = kv_rows >> 5;
    const uint32_t   rem_cols     = kv_rows & 31u;
    const bool       pad_odd_tile = (((n_full_tiles + (rem_cols > 0u ? 1u : 0u)) & 1u) != 0u);

    for (uint32_t r_vec_off = off_lo; r_vec_off < off_hi; r_vec_off += 2u) {
        const uint32_t     r            = r_base + r_vec_off;
        const size_t       tile_row_off = (r_vec_off >= 32u) ? ((size_t) HMX_FP16_TILE_N_ROWS * Bc) : 0u;
        const uint32_t     r1_half      = (r_vec_off & 31u) >> 1;
        const HVX_Vector * s_row        = ((const HVX_Vector *) (s_vec_base + tile_row_off)) + r1_half;
        HVX_Vector *       p_row        = ((HVX_Vector *)       (p_vec_base + tile_row_off)) + r1_half;

        // Pass 1: 4-tile unrolled direct rowmax on interleaved [row r, row r+1] tiles
        HVX_Vector         rmax_a = v_neg_inf;
        HVX_Vector         rmax_b = v_neg_inf;
        const HVX_Vector * sp     = s_row;
        uint32_t           t      = 0u;
        #pragma clang loop unroll(disable)
        for (; t + 4u <= n_full_tiles; t += 4u) {
            HVX_Vector s0 = sp[0 * 16];
            HVX_Vector s1 = sp[1 * 16];
            HVX_Vector s2 = sp[2 * 16];
            HVX_Vector s3 = sp[3 * 16];
            sp += 4 * 16;
            rmax_a = Q6_Vhf_vmax_VhfVhf(rmax_a, Q6_Vhf_vmax_VhfVhf(s0, s1));
            rmax_b = Q6_Vhf_vmax_VhfVhf(rmax_b, Q6_Vhf_vmax_VhfVhf(s2, s3));
        }
        HVX_Vector rmax = Q6_Vhf_vmax_VhfVhf(rmax_a, rmax_b);
        #pragma clang loop unroll(disable)
        for (; t < n_full_tiles; ++t) {
            rmax = Q6_Vhf_vmax_VhfVhf(rmax, *sp);
            sp  += 16;
        }
        if (rem_cols > 0u) {
            const HVX_VectorPred q_tail = Q6_Q_vsetq2_R(rem_cols * 4u);
            rmax = Q6_Vhf_vmax_VhfVhf(rmax, Q6_V_vmux_QVV(q_tail, *sp, v_neg_inf));
        }

        // Fused 5-step dual-row max reduction (rotations by 4..64 bytes preserve even/odd rows)
        rmax = Q6_Vhf_vmax_VhfVhf(rmax, Q6_V_vror_VR(rmax, 4));
        rmax = Q6_Vhf_vmax_VhfVhf(rmax, Q6_V_vror_VR(rmax, 8));
        rmax = Q6_Vhf_vmax_VhfVhf(rmax, Q6_V_vror_VR(rmax, 16));
        rmax = Q6_Vhf_vmax_VhfVhf(rmax, Q6_V_vror_VR(rmax, 32));
        rmax = Q6_Vhf_vmax_VhfVhf(rmax, Q6_V_vror_VR(rmax, 64));

        uint32_t m_prev_pair = ((const uint32_t *) m_prev_arr)[r_vec_off >> 1];
        if (r + 1u >= n_rows_g) {
            m_prev_pair &= 0x0000ffffu;
        }
        const HVX_Vector v_dup_m01 = Q6_Vhf_vmax_VhfVhf(Q6_V_vsplat_R((int32_t) m_prev_pair), rmax);
        ((uint32_t *) rowmax_arr)[r_vec_off >> 1] = (uint32_t) Q6_R_vextract_VR(v_dup_m01, 0);

        // Pass 2: 4-tile unrolled exp2(S - m_new) + direct P store + separated Vqf32 rowsum
        HVX_Vector   sum0 = v_zero;
        HVX_Vector   sum1 = v_zero;
        sp                = s_row;
        HVX_Vector * pp   = p_row;
        t                 = 0u;
        #pragma clang loop unroll(disable)
        for (; t + 4u <= n_full_tiles; t += 4u) {
            HVX_VectorPair p01 = hvx_vec_exp2_f16_le0_x2(
                fa_sfm_sub_f16(sp[0 * 16], v_dup_m01),
                fa_sfm_sub_f16(sp[1 * 16], v_dup_m01));
            HVX_VectorPair p23 = hvx_vec_exp2_f16_le0_x2(
                fa_sfm_sub_f16(sp[2 * 16], v_dup_m01),
                fa_sfm_sub_f16(sp[3 * 16], v_dup_m01));
            HVX_Vector p0 = Q6_V_lo_W(p01);
            HVX_Vector p1 = Q6_V_hi_W(p01);
            HVX_Vector p2 = Q6_V_lo_W(p23);
            HVX_Vector p3 = Q6_V_hi_W(p23);
            pp[0 * 16]    = p0;
            pp[1 * 16]    = p1;
            pp[2 * 16]    = p2;
            pp[3 * 16]    = p3;
            sp           += 4 * 16;
            pp           += 4 * 16;

            HVX_VectorPair q0 = Q6_Wqf32_vmpy_VhfVhf(p0, v_one_f16);
            HVX_VectorPair q1 = Q6_Wqf32_vmpy_VhfVhf(p1, v_one_f16);
            HVX_VectorPair q2 = Q6_Wqf32_vmpy_VhfVhf(p2, v_one_f16);
            HVX_VectorPair q3 = Q6_Wqf32_vmpy_VhfVhf(p3, v_one_f16);
            sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q0), Q6_V_lo_W(q1)));
            sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q2), Q6_V_lo_W(q3)));
            sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q0), Q6_V_hi_W(q1)));
            sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q2), Q6_V_hi_W(q3)));
        }
        #pragma clang loop unroll(disable)
        for (; t < n_full_tiles; ++t) {
            HVX_Vector p0     = hvx_vec_exp2_f16_le0(fa_sfm_sub_f16(*sp, v_dup_m01));
            *pp               = p0;
            sp               += 16;
            pp               += 16;
            HVX_VectorPair q0 = Q6_Wqf32_vmpy_VhfVhf(p0, v_one_f16);
            sum0              = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_V_lo_W(q0));
            sum1              = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_V_hi_W(q0));
        }
        if (rem_cols > 0u) {
            const HVX_VectorPred q_tail = Q6_Q_vsetq2_R(rem_cols * 4u);
            HVX_Vector           s_tail = Q6_V_vmux_QVV(q_tail, *sp, v_neg_inf);
            HVX_Vector           p_tail = Q6_V_vand_QV(q_tail, hvx_vec_exp2_f16_le0(fa_sfm_sub_f16(s_tail, v_dup_m01)));
            *pp                         = p_tail;
            pp                         += 16;
            HVX_VectorPair q_t          = Q6_Wqf32_vmpy_VhfVhf(p_tail, v_one_f16);
            sum0                        = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_V_lo_W(q_t));
            sum1                        = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_V_hi_W(q_t));
        }
        if (pad_odd_tile) {
            *pp = v_zero;
        }

        HVX_Vector sum01_sf = hvx_vec_reduce_sum_f32x2(Q6_Vsf_equals_Vqf32(sum0), Q6_Vsf_equals_Vqf32(sum1));
        HVX_Vector sum01_hf = hvx_vec_f32_to_f16(sum01_sf, sum01_sf);
        ((uint32_t *) rowsum_arr)[r_vec_off >> 1] = (uint32_t) Q6_R_vextract_VR(sum01_hf, 0);
    }
}

// Compute P = exp2(S - m_new) and rowsum(P) for all n_c chunks (2x unrolled hardware loop, 0 HVX spills).
// Returns V1:0 = {rowsum1_sf, rowsum0_sf} directly in HVX registers (no stack spill round-trip).
static __attribute__((noinline)) HVX_VectorPair fa_sfm_exp_rowsum_dense(
        const HVX_Vector * restrict buf0,
        const HVX_Vector * restrict buf1,
        __fp16 * restrict           p_st_base,
        uint32_t                    r1_half,
        uint32_t                    n_c,
        HVX_Vector                  v_dup_m0,
        HVX_Vector                  v_dup_m1) {
    const HVX_Vector v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
    HVX_Vector       sum0      = Q6_V_vzero();
    HVX_Vector       sum1      = Q6_V_vzero();

    const uint32_t n_pairs = n_c >> 1;
    __fp16 *       p_cur   = p_st_base;
    #pragma clang loop unroll(disable)
    for (uint32_t p = 0u; p < n_pairs; ++p) {
        const uint32_t ci   = p << 1;
        HVX_VectorPair pr0  = hvx_vec_exp2_f16_le0_x2(
            fa_sfm_sub_f16(buf0[ci],      v_dup_m0),
            fa_sfm_sub_f16(buf1[ci],      v_dup_m1));
        HVX_VectorPair pr1  = hvx_vec_exp2_f16_le0_x2(
            fa_sfm_sub_f16(buf0[ci + 1u], v_dup_m0),
            fa_sfm_sub_f16(buf1[ci + 1u], v_dup_m1));
        HVX_Vector     p0_0 = Q6_V_lo_W(pr0);
        HVX_Vector     p1_0 = Q6_V_hi_W(pr0);
        HVX_Vector     p0_1 = Q6_V_lo_W(pr1);
        HVX_Vector     p1_1 = Q6_V_hi_W(pr1);
        HVX_Vector *   out0 = ((HVX_Vector *) (p_cur + 0u * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        HVX_Vector *   out1 = ((HVX_Vector *) (p_cur + 1u * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        p_cur += 2u * HMX_FP16_TILE_N_ELMS * 2;
        HVX_VectorPair d0   = Q6_W_vshuff_VVR(p1_0, p0_0, -2);
        HVX_VectorPair d1   = Q6_W_vshuff_VVR(p1_1, p0_1, -2);
        out0[0]             = Q6_V_lo_W(d0);
        out0[16]            = Q6_V_hi_W(d0);
        out1[0]             = Q6_V_lo_W(d1);
        out1[16]            = Q6_V_hi_W(d1);

        HVX_VectorPair q0_0 = Q6_Wqf32_vmpy_VhfVhf(p0_0, v_one_f16);
        HVX_VectorPair q1_0 = Q6_Wqf32_vmpy_VhfVhf(p1_0, v_one_f16);
        HVX_VectorPair q0_1 = Q6_Wqf32_vmpy_VhfVhf(p0_1, v_one_f16);
        HVX_VectorPair q1_1 = Q6_Wqf32_vmpy_VhfVhf(p1_1, v_one_f16);
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q0_0), Q6_V_hi_W(q0_0)));
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q0_1), Q6_V_hi_W(q0_1)));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q1_0), Q6_V_hi_W(q1_0)));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q1_1), Q6_V_hi_W(q1_1)));
    }
    if (n_c & 1u) {
        const uint32_t ci   = n_c - 1u;
        HVX_VectorPair pr   = hvx_vec_exp2_f16_le0_x2(
            fa_sfm_sub_f16(buf0[ci], v_dup_m0),
            fa_sfm_sub_f16(buf1[ci], v_dup_m1));
        HVX_Vector     p0   = Q6_V_lo_W(pr);
        HVX_Vector     p1   = Q6_V_hi_W(pr);
        HVX_Vector *   out0 = ((HVX_Vector *) p_cur) + r1_half;
        HVX_VectorPair d0   = Q6_W_vshuff_VVR(p1, p0, -2);
        out0[0]             = Q6_V_lo_W(d0);
        out0[16]            = Q6_V_hi_W(d0);

        HVX_VectorPair q0 = Q6_Wqf32_vmpy_VhfVhf(p0, v_one_f16);
        HVX_VectorPair q1 = Q6_Wqf32_vmpy_VhfVhf(p1, v_one_f16);
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q0), Q6_V_hi_W(q0)));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q1), Q6_V_hi_W(q1)));
    }

    HVX_Vector r0 = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum0));
    HVX_Vector r1 = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum1));
    return Q6_W_vcombine_VV(r1, r0);
}

// Compute P = exp2(S - m_new) and rowsum(P) only for active chunks (2x unrolled), zeroing inactive chunks directly.
static __attribute__((noinline)) HVX_VectorPair fa_sfm_exp_rowsum_sparse(
        const HVX_Vector * restrict buf0,
        const HVX_Vector * restrict buf1,
        __fp16 * restrict           p_st_base,
        uint32_t                    r1_half,
        uint32_t                    n_c,
        uint32_t                    active_bits,
        HVX_Vector                  v_dup_m0,
        HVX_Vector                  v_dup_m1) {
    const HVX_Vector v_one_f16  = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const uint32_t   all_c_mask = (n_c == 32u) ? 0xffffffffu : ((1u << n_c) - 1u);

    uint32_t dead = (~active_bits) & all_c_mask;
    while (dead != 0u) {
        const uint32_t ci   = (uint32_t) __builtin_ctz(dead);
        dead               &= dead - 1u;
        HVX_Vector * out0   = ((HVX_Vector *) (p_st_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        out0[0]             = v_zero;
        out0[16]            = v_zero;
    }

    HVX_Vector sum0 = v_zero;
    HVX_Vector sum1 = v_zero;
    uint32_t   m    = active_bits;
    #pragma clang loop unroll(disable)
    while ((m & (m - 1u)) != 0u) {
        const uint32_t ci0  = (uint32_t) __builtin_ctz(m);
        m                  &= m - 1u;
        const uint32_t ci1  = (uint32_t) __builtin_ctz(m);
        m                  &= m - 1u;

        HVX_VectorPair pr0  = hvx_vec_exp2_f16_le0_x2(
            fa_sfm_sub_f16(buf0[ci0], v_dup_m0),
            fa_sfm_sub_f16(buf1[ci0], v_dup_m1));
        HVX_VectorPair pr1  = hvx_vec_exp2_f16_le0_x2(
            fa_sfm_sub_f16(buf0[ci1], v_dup_m0),
            fa_sfm_sub_f16(buf1[ci1], v_dup_m1));
        HVX_Vector     p0_0 = Q6_V_lo_W(pr0);
        HVX_Vector     p1_0 = Q6_V_hi_W(pr0);
        HVX_Vector     p0_1 = Q6_V_lo_W(pr1);
        HVX_Vector     p1_1 = Q6_V_hi_W(pr1);
        HVX_Vector *   out0 = ((HVX_Vector *) (p_st_base + (size_t) ci0 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        HVX_Vector *   out1 = ((HVX_Vector *) (p_st_base + (size_t) ci1 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        HVX_VectorPair d0   = Q6_W_vshuff_VVR(p1_0, p0_0, -2);
        HVX_VectorPair d1   = Q6_W_vshuff_VVR(p1_1, p0_1, -2);
        out0[0]             = Q6_V_lo_W(d0);
        out0[16]            = Q6_V_hi_W(d0);
        out1[0]             = Q6_V_lo_W(d1);
        out1[16]            = Q6_V_hi_W(d1);

        HVX_VectorPair q0_0 = Q6_Wqf32_vmpy_VhfVhf(p0_0, v_one_f16);
        HVX_VectorPair q1_0 = Q6_Wqf32_vmpy_VhfVhf(p1_0, v_one_f16);
        HVX_VectorPair q0_1 = Q6_Wqf32_vmpy_VhfVhf(p0_1, v_one_f16);
        HVX_VectorPair q1_1 = Q6_Wqf32_vmpy_VhfVhf(p1_1, v_one_f16);
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q0_0), Q6_V_hi_W(q0_0)));
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q0_1), Q6_V_hi_W(q0_1)));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q1_0), Q6_V_hi_W(q1_0)));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q1_1), Q6_V_hi_W(q1_1)));
    }
    if (m != 0u) {
        const uint32_t ci   = (uint32_t) __builtin_ctz(m);
        HVX_VectorPair pr   = hvx_vec_exp2_f16_le0_x2(
            fa_sfm_sub_f16(buf0[ci], v_dup_m0),
            fa_sfm_sub_f16(buf1[ci], v_dup_m1));
        HVX_Vector     p0   = Q6_V_lo_W(pr);
        HVX_Vector     p1   = Q6_V_hi_W(pr);
        HVX_Vector *   out0 = ((HVX_Vector *) (p_st_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
        HVX_VectorPair d0   = Q6_W_vshuff_VVR(p1, p0, -2);
        out0[0]             = Q6_V_lo_W(d0);
        out0[16]            = Q6_V_hi_W(d0);

        HVX_VectorPair q0 = Q6_Wqf32_vmpy_VhfVhf(p0, v_one_f16);
        HVX_VectorPair q1 = Q6_Wqf32_vmpy_VhfVhf(p1, v_one_f16);
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q0), Q6_V_hi_W(q0)));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q1), Q6_V_hi_W(q1)));
    }

    HVX_Vector r0 = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum0));
    HVX_Vector r1 = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum1));
    return Q6_W_vcombine_VV(r1, r0);
}

// Update running (m, l) and scatter diagonal rescale tile D = diag(exp2(m_prev - m_curr)).
static __attribute__((noinline)) void fa_sfm_update_ml_and_d(
        struct hmx_fa_context *   factx,
        const fa_softmax_args_t * args,
        size_t                    r_vec_idx,
        HVX_Vector                rowmax_acc_v,
        HVX_Vector                rowsum_acc_v) {
    HVX_Vector m_prev_v0 = factx->vtcm_m_vec[r_vec_idx * 2 + 0];
    HVX_Vector m_prev_v1 = factx->vtcm_m_vec[r_vec_idx * 2 + 1];

    HVX_VectorPair rowmax_acc_pair    = hvx_vec_f16_to_f32(rowmax_acc_v);
    HVX_Vector     v_rowmax_acc_f32_0 = Q6_V_lo_W(rowmax_acc_pair);
    HVX_Vector     v_rowmax_acc_f32_1 = Q6_V_hi_W(rowmax_acc_pair);

    HVX_Vector v_m_curr0 = Q6_Vsf_vmax_VsfVsf(m_prev_v0, v_rowmax_acc_f32_0);
    HVX_Vector v_m_curr1 = Q6_Vsf_vmax_VsfVsf(m_prev_v1, v_rowmax_acc_f32_1);

    HVX_Vector v_m_diff0 = HVX_OP_SUB_F32(m_prev_v0, v_m_curr0);
    HVX_Vector v_m_diff1 = HVX_OP_SUB_F32(m_prev_v1, v_m_curr1);

    HVX_Vector v_m_diff_f16   = hvx_vec_f32_to_f16(v_m_diff0, v_m_diff1);
    HVX_Vector exp_m_diff_f16 = hvx_vec_exp2_f16_le0(v_m_diff_f16);

    HVX_VectorPair exp_m_diff_pair = hvx_vec_f16_to_f32(exp_m_diff_f16);
    HVX_Vector     exp_m_diff0     = Q6_V_lo_W(exp_m_diff_pair);
    HVX_Vector     exp_m_diff1     = Q6_V_hi_W(exp_m_diff_pair);

    HVX_VectorPair rowsum_acc_pair    = hvx_vec_f16_to_f32(rowsum_acc_v);
    HVX_Vector     v_rowsum_acc_f32_0 = Q6_V_lo_W(rowsum_acc_pair);
    HVX_Vector     v_rowsum_acc_f32_1 = Q6_V_hi_W(rowsum_acc_pair);

    HVX_Vector l_prev_v0 = factx->vtcm_l_vec[r_vec_idx * 2 + 0];
    HVX_Vector l_prev_v1 = factx->vtcm_l_vec[r_vec_idx * 2 + 1];
    HVX_Vector v_l_curr0 = HVX_OP_ADD_F32(HVX_OP_MUL_F32(l_prev_v0, exp_m_diff0), v_rowsum_acc_f32_0);
    HVX_Vector v_l_curr1 = HVX_OP_ADD_F32(HVX_OP_MUL_F32(l_prev_v1, exp_m_diff1), v_rowsum_acc_f32_1);

    factx->vtcm_m_vec[r_vec_idx * 2 + 0] = v_m_curr0;
    factx->vtcm_m_vec[r_vec_idx * 2 + 1] = v_m_curr1;
    factx->vtcm_l_vec[r_vec_idx * 2 + 0] = v_l_curr0;
    factx->vtcm_l_vec[r_vec_idx * 2 + 1] = v_l_curr1;

    const HVX_Vector     v_offsets   = *(const HVX_Vector *) d_tile_scatter_offsets;
    const HVX_VectorPred q_32_mask   = Q6_Q_vsetq_R(32 * sizeof(__fp16));
    __fp16 * const       d_tiles_out = factx->vtcm_d_tiles[args->buf_idx];

    size_t t0 = r_vec_idx * 2;
    if (t0 < args->n_row_tiles) {
        __fp16 * out_base = d_tiles_out + t0 * HMX_FP16_TILE_N_ELMS;
        Q6_vscatter_QRMVhV(q_32_mask, (size_t) out_base, HMX_FP16_TILE_SIZE - 1, v_offsets, exp_m_diff_f16);
    }

    size_t t1 = r_vec_idx * 2 + 1;
    if (t1 < args->n_row_tiles) {
        __fp16 * out_base = d_tiles_out + t1 * HMX_FP16_TILE_N_ELMS;
        Q6_vscatter_QRMVhV(q_32_mask, (size_t) out_base, HMX_FP16_TILE_SIZE - 1, v_offsets, Q6_V_vror_VR(exp_m_diff_f16, 64));
    }
}

// Fast masked softmax path (no ALiBi, no softcap, kv_rows <= 2048):
// Kept noinline so its stack frame stays small and disjoint from the general fallback path.
static __attribute__((noinline)) void fa_softmax_fast_masked(
        const fa_softmax_args_t * args,
        struct hmx_fa_context *   factx,
        size_t                    vec_start,
        size_t                    vec_end,
        HVX_Vector *              my_row_buf0,
        HVX_Vector *              my_row_buf1,
        bool                      mask_broadcast,
        bool                      is_g1) {
    const size_t   n_rows_g   = args->n_rows_g;
    const size_t   kv_rows    = args->kv_rows;
    const size_t   Bc         = args->Bc;
    const uint32_t n_c        = (uint32_t) ((kv_rows + 63u) >> 6);
    const uint32_t all_c_mask = (n_c >= 32u) ? 0xffffffffu : ((1u << n_c) - 1u);

    uint32_t active_arr[64];
    uint32_t zero_arr[64];
    uint32_t binary_arr[64];
    uint16_t m_prev_arr[64] __attribute__((aligned(128)));
    uint16_t rowmax_arr[64] __attribute__((aligned(128)));
    uint16_t rowsum_arr[64] __attribute__((aligned(128)));

    for (size_t r_vec_idx = vec_start; r_vec_idx < vec_end; ++r_vec_idx) {
        const uint32_t   r_base = (uint32_t) (r_vec_idx * 64);
        const uint32_t   r_last = (uint32_t) hex_smin((size_t) (r_base + 63u), n_rows_g - 1u);
        uint32_t         qi_lo;
        const uint32_t * p_active = active_arr;
        const uint32_t * p_zero   = zero_arr;
        const uint32_t * p_binary = binary_arr;

        if (args->pre_active_bits != NULL && mask_broadcast) {
            qi_lo    = 0u;
            p_active = args->pre_active_bits;
            p_zero   = args->pre_zero_bits;
            p_binary = args->pre_binary_bits;
        } else if (mask_broadcast && !is_g1) {
            qi_lo                = (uint32_t) fastdiv(r_base, &factx->div_G);
            const uint32_t qi_hi = (uint32_t) fastdiv(r_last, &factx->div_G);
            fa_classify_mask_rows(args->mask_vtcm, args->mask_vtcm_row_stride,
                                  qi_lo, qi_hi - qi_lo + 1u, (uint32_t) kv_rows,
                                  active_arr, zero_arr, binary_arr);
        } else {
            qi_lo = r_base;
            fa_classify_mask_rows(args->mask_vtcm, args->mask_vtcm_row_stride,
                                  qi_lo, r_last - r_base + 1u, (uint32_t) kv_rows,
                                  active_arr, zero_arr, binary_arr);
        }

        *(HVX_Vector *) rowmax_arr = Q6_Vh_vsplat_R(0xfbff);
        *(HVX_Vector *) rowsum_arr = Q6_V_vzero();
        *(HVX_Vector *) m_prev_arr = hvx_vec_f32_to_f16(factx->vtcm_m_vec[r_vec_idx * 2 + 0],
                                                        factx->vtcm_m_vec[r_vec_idx * 2 + 1]);

#if __HVX_ARCH__ >= 79
        {
            const uint32_t q_lo_idx = (mask_broadcast && !is_g1)
                ? (uint32_t) fastdiv(r_base, &factx->div_G)
                : r_base;
            const uint32_t q_hi_idx = (mask_broadcast && !is_g1)
                ? (uint32_t) fastdiv(r_last, &factx->div_G)
                : r_last;
            bool all_zero_vec = true;
            for (uint32_t qi = q_lo_idx; qi <= q_hi_idx; ++qi) {
                if (p_zero[qi - qi_lo] != all_c_mask) {
                    all_zero_vec = false;
                    break;
                }
            }
            if (all_zero_vec) {
                const uint32_t total_even = (uint32_t) hex_align_up(n_rows_g, 2);
                const uint32_t off_hi     = (r_base < total_even) ? hex_smin(64u, total_even - r_base) : 0u;
                const size_t   vec_off    = (size_t) (r_base / HMX_FP16_TILE_N_ROWS) * HMX_FP16_TILE_N_ROWS * Bc;
                fa_sfm_nomask_direct_rows(
                    factx->vtcm_s_tiles[args->buf_idx] + vec_off,
                    factx->vtcm_p_tiles[args->buf_idx] + vec_off,
                    m_prev_arr, rowmax_arr, rowsum_arr,
                    r_base, 0u, off_hi, (uint32_t) n_rows_g, (uint32_t) kv_rows, (uint32_t) Bc);
                fa_sfm_update_ml_and_d(factx, args, r_vec_idx,
                                       *(const HVX_Vector *) rowmax_arr,
                                       *(const HVX_Vector *) rowsum_arr);
                continue;
            }
        }
#endif

        for (uint32_t r_vec_off = 0; r_vec_off < 64; r_vec_off += 2) {
            uint32_t r = r_base + r_vec_off;
            if (r >= hex_align_up(n_rows_g, 2)) {
                break;
            }

            uint32_t       r0        = r / HMX_FP16_TILE_N_ROWS;
            uint32_t       r1        = r % HMX_FP16_TILE_N_ROWS;
            const __fp16 * s_ld_base = factx->vtcm_s_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;
            __fp16 *       p_st_base = factx->vtcm_p_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;

            const bool     has_r1 = (r + 1 < n_rows_g);
            const uint32_t idx0   = (mask_broadcast && !is_g1) ? (uint32_t) fastdiv(r + 0, &factx->div_G) : (r + 0);
            const uint32_t idx1   = has_r1
                ? ((mask_broadcast && !is_g1) ? (uint32_t) fastdiv(r + 1, &factx->div_G) : (r + 1))
                : idx0;

            const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
            const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);
            const HVX_Vector v_log2e     = hvx_vec_splat_f16(EXP_LOG2E_F);
            const HVX_Vector v_zero      = Q6_V_vzero();
            HVX_Vector       v_s_rowmax0 = v_neg_inf;
            HVX_Vector       v_s_rowmax1 = v_neg_inf;
            uint32_t         active_both;

            if (has_r1 && idx0 == idx1) {
                const uint32_t active_bits = p_active[idx0 - qi_lo];
                const uint32_t zero_bits   = p_zero[idx0 - qi_lo];
                const uint32_t binary_bits = p_binary[idx0 - qi_lo];
                active_both                = active_bits;

                if (active_bits == 0u) {
                    for (uint32_t ci = 0u; ci < n_c; ++ci) {
                        HVX_Vector * pv0 = ((HVX_Vector *) (p_st_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                        pv0[0]           = v_zero;
                        pv0[16]          = v_zero;
                    }
                    continue;
                }

                if (zero_bits == all_c_mask) {
#if __HVX_ARCH__ >= 79
                    const size_t vec_off = (size_t) (r_base / HMX_FP16_TILE_N_ROWS) * HMX_FP16_TILE_N_ROWS * Bc;
                    fa_sfm_nomask_direct_rows(
                        factx->vtcm_s_tiles[args->buf_idx] + vec_off,
                        factx->vtcm_p_tiles[args->buf_idx] + vec_off,
                        m_prev_arr, rowmax_arr, rowsum_arr,
                        r_base, r_vec_off, r_vec_off + 2u, (uint32_t) n_rows_g, (uint32_t) kv_rows, (uint32_t) Bc);
                    continue;
#else
                    #pragma clang loop unroll(disable)
                    for (uint32_t ci = 0u; ci < n_c; ++ci) {
                        const HVX_Vector * s0  = ((const HVX_Vector *) (s_ld_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                        HVX_VectorPair     d   = Q6_W_vdeal_VVR(s0[16], s0[0], -2);
                        HVX_Vector         sr0 = fa_canon_zero_f16(Q6_V_lo_W(d));
                        HVX_Vector         sr1 = fa_canon_zero_f16(Q6_V_hi_W(d));
                        my_row_buf0[ci]        = sr0;
                        my_row_buf1[ci]        = sr1;
                        v_s_rowmax0            = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, sr0);
                        v_s_rowmax1            = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, sr1);
                    }
#endif
                } else if ((zero_bits & active_bits) == active_bits) {
                    fa_sfm_zero_chunks_direct_pair(
                        s_ld_base, p_st_base, r1 / 2, n_c,
                        active_bits, ((const uint32_t *) m_prev_arr)[r_vec_off >> 1],
                        &((uint32_t *) rowmax_arr)[r_vec_off >> 1],
                        &((uint32_t *) rowsum_arr)[r_vec_off >> 1]);
                    continue;
                } else if ((binary_bits & active_bits) == active_bits) {
                    const __fp16 * mask_row = args->mask_vtcm + (size_t) idx0 * args->mask_vtcm_row_stride;
                    HVX_VectorPair rmax     = fa_sfm_load_binary_mask_pair(
                        s_ld_base, mask_row, my_row_buf0, my_row_buf1, r1 / 2, (uint32_t) kv_rows, active_bits);
                    v_s_rowmax0             = Q6_V_lo_W(rmax);
                    v_s_rowmax1             = Q6_V_hi_W(rmax);
                } else {
                    const __fp16 * mask_row = args->mask_vtcm + (size_t) idx0 * args->mask_vtcm_row_stride;
                    uint32_t       m        = active_bits;
                    #pragma clang loop unroll(disable)
                    while (m != 0u) {
                        const uint32_t     ci  = (uint32_t) __builtin_ctz(m);
                        m                     &= m - 1u;
                        const HVX_Vector * s0  = ((const HVX_Vector *) (s_ld_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                        HVX_VectorPair     d   = Q6_W_vdeal_VVR(s0[16], s0[0], -2);
                        HVX_Vector         sr0 = Q6_V_lo_W(d);
                        HVX_Vector         sr1 = Q6_V_hi_W(d);
                        if (!((zero_bits >> ci) & 1u)) {
                            const size_t         c      = (size_t) ci << 6;
                            const size_t         ne     = hex_smin(kv_rows - c, 64);
                            const HVX_VectorPred q_tail = Q6_Q_vsetq2_R(ne * sizeof(__fp16));
                            const HVX_Vector     vm     = *(const HVX_Vector *) (mask_row + c);
                            const HVX_VectorPred qk     = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(vm, v_threshold), q_tail);
                            const HVX_Vector     vms    = hvx_vec_mul_f16_f16(vm, v_log2e);
                            sr0                         = Q6_V_vmux_QVV(qk, hvx_vec_add_f16_f16(sr0, vms), v_neg_inf);
                            sr1                         = Q6_V_vmux_QVV(qk, hvx_vec_add_f16_f16(sr1, vms), v_neg_inf);
                        } else {
                            sr0 = fa_canon_zero_f16(sr0);
                            sr1 = fa_canon_zero_f16(sr1);
                        }
                        my_row_buf0[ci] = sr0;
                        my_row_buf1[ci] = sr1;
                        v_s_rowmax0     = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, sr0);
                        v_s_rowmax1     = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, sr1);
                    }
                }
            } else {
                const uint32_t act0 = p_active[idx0 - qi_lo];
                const uint32_t act1 = has_r1 ? p_active[idx1 - qi_lo] : 0u;
                const uint32_t zro0 = p_zero[idx0 - qi_lo];
                const uint32_t zro1 = has_r1 ? p_zero[idx1 - qi_lo] : 0u;
                active_both         = act0 | act1;

                if (active_both == 0u) {
                    for (uint32_t ci = 0u; ci < n_c; ++ci) {
                        HVX_Vector * pv0 = ((HVX_Vector *) (p_st_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                        pv0[0]           = v_zero;
                        pv0[16]          = v_zero;
                    }
                    if (!has_r1) {
                        rowmax_arr[r_vec_off + 1] = 0u;
                    }
                    continue;
                }

                if ((zro0 & zro1) == all_c_mask) {
#if __HVX_ARCH__ >= 79
                    const size_t vec_off = (size_t) (r_base / HMX_FP16_TILE_N_ROWS) * HMX_FP16_TILE_N_ROWS * Bc;
                    fa_sfm_nomask_direct_rows(
                        factx->vtcm_s_tiles[args->buf_idx] + vec_off,
                        factx->vtcm_p_tiles[args->buf_idx] + vec_off,
                        m_prev_arr, rowmax_arr, rowsum_arr,
                        r_base, r_vec_off, r_vec_off + 2u, (uint32_t) n_rows_g, (uint32_t) kv_rows, (uint32_t) Bc);
                    continue;
#else
                    #pragma clang loop unroll(disable)
                    for (uint32_t ci = 0u; ci < n_c; ++ci) {
                        const HVX_Vector * s0  = ((const HVX_Vector *) (s_ld_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                        HVX_VectorPair     d   = Q6_W_vdeal_VVR(s0[16], s0[0], -2);
                        HVX_Vector         sr0 = fa_canon_zero_f16(Q6_V_lo_W(d));
                        HVX_Vector         sr1 = fa_canon_zero_f16(Q6_V_hi_W(d));
                        my_row_buf0[ci]        = sr0;
                        my_row_buf1[ci]        = sr1;
                        v_s_rowmax0            = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, sr0);
                        v_s_rowmax1            = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, sr1);
                    }
#endif
                } else {
                    const __fp16 * mask_row0 = args->mask_vtcm + (size_t) idx0 * args->mask_vtcm_row_stride;
                    const __fp16 * mask_row1 = args->mask_vtcm + (size_t) idx1 * args->mask_vtcm_row_stride;
                    uint32_t       m         = active_both;
                    #pragma clang loop unroll(disable)
                    while (m != 0u) {
                        const uint32_t       ci     = (uint32_t) __builtin_ctz(m);
                        m                          &= m - 1u;
                        const size_t         c      = (size_t) ci << 6;
                        const size_t         ne     = hex_smin(kv_rows - c, 64);
                        const HVX_VectorPred q_tail = Q6_Q_vsetq2_R(ne * sizeof(__fp16));
                        const HVX_Vector *   s0     = ((const HVX_Vector *) (s_ld_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                        HVX_VectorPair       d      = Q6_W_vdeal_VVR(s0[16], s0[0], -2);
                        HVX_Vector           sr0    = Q6_V_lo_W(d);
                        HVX_Vector           sr1    = Q6_V_hi_W(d);

                        if (!((act0 >> ci) & 1u)) {
                            sr0 = v_neg_inf;
                        } else if (!((zro0 >> ci) & 1u)) {
                            const HVX_Vector     vm0  = *(const HVX_Vector *) (mask_row0 + c);
                            const HVX_VectorPred qk0  = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(vm0, v_threshold), q_tail);
                            const HVX_Vector     vms0 = hvx_vec_mul_f16_f16(vm0, v_log2e);
                            sr0                       = Q6_V_vmux_QVV(qk0, hvx_vec_add_f16_f16(sr0, vms0), v_neg_inf);
                        } else {
                            sr0 = fa_canon_zero_f16(sr0);
                        }

                        if (!((act1 >> ci) & 1u)) {
                            sr1 = v_neg_inf;
                        } else if (!((zro1 >> ci) & 1u)) {
                            const HVX_Vector     vm1  = *(const HVX_Vector *) (mask_row1 + c);
                            const HVX_VectorPred qk1  = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(vm1, v_threshold), q_tail);
                            const HVX_Vector     vms1 = hvx_vec_mul_f16_f16(vm1, v_log2e);
                            sr1                       = Q6_V_vmux_QVV(qk1, hvx_vec_add_f16_f16(sr1, vms1), v_neg_inf);
                        } else {
                            sr1 = fa_canon_zero_f16(sr1);
                        }

                        my_row_buf0[ci] = sr0;
                        my_row_buf1[ci] = sr1;
                        v_s_rowmax0     = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, sr0);
                        v_s_rowmax1     = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, sr1);
                    }
                }
            }

            v_s_rowmax0 = hvx_vec_reduce_max_f16(v_s_rowmax0);
            v_s_rowmax1 = hvx_vec_reduce_max_f16(v_s_rowmax1);

            HVX_Vector v_m_prev0 = Q6_Vh_vsplat_R((int32_t) m_prev_arr[r_vec_off]);
            HVX_Vector v_m_prev1 = has_r1 ? Q6_Vh_vsplat_R((int32_t) m_prev_arr[r_vec_off + 1]) : Q6_V_vzero();
            HVX_Vector v_dup_m0  = Q6_Vhf_vmax_VhfVhf(v_m_prev0, v_s_rowmax0);
            HVX_Vector v_dup_m1  = Q6_Vhf_vmax_VhfVhf(v_m_prev1, v_s_rowmax1);

            rowmax_arr[r_vec_off + 0] = (uint16_t) Q6_R_vextract_VR(v_dup_m0, 0);
            rowmax_arr[r_vec_off + 1] = (uint16_t) Q6_R_vextract_VR(v_dup_m1, 0);

            HVX_VectorPair sums = (active_both == all_c_mask)
                ? fa_sfm_exp_rowsum_dense(my_row_buf0, my_row_buf1, p_st_base, r1 / 2, n_c,
                                          v_dup_m0, v_dup_m1)
                : fa_sfm_exp_rowsum_sparse(my_row_buf0, my_row_buf1, p_st_base, r1 / 2, n_c, active_both,
                                           v_dup_m0, v_dup_m1);
            ((uint32_t *) rowsum_arr)[r_vec_off >> 1] =
                (uint32_t) Q6_R_vextract_VR(hvx_vec_f32_to_f16_shuff(Q6_V_lo_W(sums), Q6_V_hi_W(sums)), 0);
        }

        fa_sfm_update_ml_and_d(factx, args, r_vec_idx,
                               *(const HVX_Vector *) rowmax_arr,
                               *(const HVX_Vector *) rowsum_arr);
    }
}

// Pair-parallel masked softmax worker for small n_rows_g (n_row_vec_cnt <= 3, i.e. n_rows_g <= 192):
// Splits row-pairs across all n_hvx threads (instead of limiting to n_row_vec_cnt <= 3 threads),
// writing disjoint lane subsets of rowmax_acc_v and rowsum_acc_v to ddr_sfm_rowmax/sum[tid][v].
// Main thread OR-reduces across threads and runs fa_sfm_update_ml_and_d (0-ULP bit-exact).
static __attribute__((noinline)) void fa_softmax_fast_masked_pair(
        const fa_softmax_args_t * args,
        struct hmx_fa_context *   factx,
        uint32_t                  tid,
        HVX_Vector *              my_row_buf0,
        HVX_Vector *              my_row_buf1,
        bool                      is_g1) {
    const size_t     n_rows_g      = args->n_rows_g;
    const size_t     kv_rows       = args->kv_rows;
    const size_t     Bc            = args->Bc;
    const size_t     n_row_vec_cnt = hmx_ceil_div(n_rows_g, 64);
    const uint32_t   n_pairs       = (uint32_t) (hex_align_up(n_rows_g, 2) >> 1);
    const uint32_t   p_start       = tid * args->pairs_per_t;
    const uint32_t   p_end         = MIN(p_start + args->pairs_per_t, n_pairs);

    const uint32_t n_c        = (uint32_t) ((kv_rows + 63u) >> 6);
    const uint32_t all_c_mask = (n_c >= 32u) ? 0xffffffffu : ((1u << n_c) - 1u);

    uint32_t active_arr[64];
    uint32_t zero_arr[64];
    uint32_t binary_arr[64];
    uint16_t m_prev_arr[64] __attribute__((aligned(128)));
    uint16_t rowmax_arr[64] __attribute__((aligned(128)));
    uint16_t rowsum_arr[64] __attribute__((aligned(128)));

    for (size_t r_vec_idx = 0; r_vec_idx < n_row_vec_cnt; ++r_vec_idx) {
        const uint32_t v_p_lo = (uint32_t) (r_vec_idx * 32u);
        const uint32_t v_p_hi = v_p_lo + 32u;
        const uint32_t lo_p   = MAX(p_start, v_p_lo);
        const uint32_t hi_p   = MIN(p_end, v_p_hi);

        *(HVX_Vector *) rowmax_arr = Q6_V_vzero();
        *(HVX_Vector *) rowsum_arr = Q6_V_vzero();

        if (lo_p < hi_p) {
            const uint32_t   r_base   = (uint32_t) (r_vec_idx * 64u);
            const uint32_t   off_lo   = (lo_p - v_p_lo) * 2u;
            const uint32_t   off_hi   = (hi_p - v_p_lo) * 2u;
            const uint32_t   r_first  = r_base + off_lo;
            const uint32_t   r_last   = (uint32_t) hex_smin((size_t) (r_base + off_hi - 1u), n_rows_g - 1u);
            uint32_t         qi_lo;
            const uint32_t * p_active = active_arr;
            const uint32_t * p_zero   = zero_arr;
            const uint32_t * p_binary = binary_arr;

            if (args->pre_active_bits != NULL) {
                qi_lo    = 0u;
                p_active = args->pre_active_bits;
                p_zero   = args->pre_zero_bits;
                p_binary = args->pre_binary_bits;
            } else if (!is_g1) {
                qi_lo                = (uint32_t) fastdiv(r_first, &factx->div_G);
                const uint32_t qi_hi = (uint32_t) fastdiv(r_last, &factx->div_G);
                fa_classify_mask_rows(args->mask_vtcm, args->mask_vtcm_row_stride,
                                      qi_lo, qi_hi - qi_lo + 1u, (uint32_t) kv_rows,
                                      active_arr, zero_arr, binary_arr);
            } else {
                qi_lo = r_first;
                fa_classify_mask_rows(args->mask_vtcm, args->mask_vtcm_row_stride,
                                      qi_lo, r_last - r_first + 1u, (uint32_t) kv_rows,
                                      active_arr, zero_arr, binary_arr);
            }

            *(HVX_Vector *) m_prev_arr = hvx_vec_f32_to_f16(factx->vtcm_m_vec[r_vec_idx * 2 + 0],
                                                            factx->vtcm_m_vec[r_vec_idx * 2 + 1]);

#if __HVX_ARCH__ >= 79
            {
                const uint32_t q_lo_idx = !is_g1 ? (uint32_t) fastdiv(r_first, &factx->div_G) : r_first;
                const uint32_t q_hi_idx = !is_g1 ? (uint32_t) fastdiv(r_last,  &factx->div_G) : r_last;
                bool all_zero_vec = true;
                for (uint32_t qi = q_lo_idx; qi <= q_hi_idx; ++qi) {
                    if (p_zero[qi - qi_lo] != all_c_mask) {
                        all_zero_vec = false;
                        break;
                    }
                }
                if (all_zero_vec) {
                    const size_t vec_off = (size_t) (r_base / HMX_FP16_TILE_N_ROWS) * HMX_FP16_TILE_N_ROWS * Bc;
                    fa_sfm_nomask_direct_rows(
                        factx->vtcm_s_tiles[args->buf_idx] + vec_off,
                        factx->vtcm_p_tiles[args->buf_idx] + vec_off,
                        m_prev_arr, rowmax_arr, rowsum_arr,
                        r_base, off_lo, off_hi, (uint32_t) n_rows_g, (uint32_t) kv_rows, (uint32_t) Bc);
                    factx->ddr_sfm_rowmax[tid][r_vec_idx] = *(const HVX_Vector *) rowmax_arr;
                    factx->ddr_sfm_rowsum[tid][r_vec_idx] = *(const HVX_Vector *) rowsum_arr;
                    continue;
                }
            }
#endif

            for (uint32_t r_vec_off = off_lo; r_vec_off < off_hi; r_vec_off += 2u) {
                uint32_t       r         = r_base + r_vec_off;
                uint32_t       r0        = r / HMX_FP16_TILE_N_ROWS;
                uint32_t       r1        = r % HMX_FP16_TILE_N_ROWS;
                const __fp16 * s_ld_base = factx->vtcm_s_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;
                __fp16 *       p_st_base = factx->vtcm_p_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;

                const bool     has_r1 = (r + 1 < n_rows_g);
                const uint32_t idx0   = !is_g1 ? (uint32_t) fastdiv(r + 0, &factx->div_G) : (r + 0);
                const uint32_t idx1   = has_r1
                    ? (!is_g1 ? (uint32_t) fastdiv(r + 1, &factx->div_G) : (r + 1))
                    : idx0;

                const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
                const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);
                const HVX_Vector v_log2e     = hvx_vec_splat_f16(EXP_LOG2E_F);
                const HVX_Vector v_zero      = Q6_V_vzero();
                HVX_Vector       v_s_rowmax0 = v_neg_inf;
                HVX_Vector       v_s_rowmax1 = v_neg_inf;
                uint32_t         active_both;

                if (has_r1 && idx0 == idx1) {
                    const uint32_t active_bits = p_active[idx0 - qi_lo];
                    const uint32_t zero_bits   = p_zero[idx0 - qi_lo];
                    const uint32_t binary_bits = p_binary[idx0 - qi_lo];
                    active_both                = active_bits;

                    if (active_bits == 0u) {
                        for (uint32_t ci = 0u; ci < n_c; ++ci) {
                            HVX_Vector * pv0 = ((HVX_Vector *) (p_st_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                            pv0[0]           = v_zero;
                            pv0[16]          = v_zero;
                        }
                        rowmax_arr[r_vec_off + 0] = 0xfbffu;
                        rowmax_arr[r_vec_off + 1] = 0xfbffu;
                        continue;
                    }

                    if (zero_bits == all_c_mask) {
#if __HVX_ARCH__ >= 79
                        const size_t vec_off = (size_t) (r_base / HMX_FP16_TILE_N_ROWS) * HMX_FP16_TILE_N_ROWS * Bc;
                        fa_sfm_nomask_direct_rows(
                            factx->vtcm_s_tiles[args->buf_idx] + vec_off,
                            factx->vtcm_p_tiles[args->buf_idx] + vec_off,
                            m_prev_arr, rowmax_arr, rowsum_arr,
                            r_base, r_vec_off, r_vec_off + 2u, (uint32_t) n_rows_g, (uint32_t) kv_rows, (uint32_t) Bc);
                        continue;
#else
                        #pragma clang loop unroll(disable)
                        for (uint32_t ci = 0u; ci < n_c; ++ci) {
                            const HVX_Vector * s0  = ((const HVX_Vector *) (s_ld_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                            HVX_VectorPair     d   = Q6_W_vdeal_VVR(s0[16], s0[0], -2);
                            HVX_Vector         sr0 = fa_canon_zero_f16(Q6_V_lo_W(d));
                            HVX_Vector         sr1 = fa_canon_zero_f16(Q6_V_hi_W(d));
                            my_row_buf0[ci]        = sr0;
                            my_row_buf1[ci]        = sr1;
                            v_s_rowmax0            = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, sr0);
                            v_s_rowmax1            = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, sr1);
                        }
#endif
                    } else if ((zero_bits & active_bits) == active_bits) {
                        fa_sfm_zero_chunks_direct_pair(
                            s_ld_base, p_st_base, r1 / 2, n_c,
                            active_bits, ((const uint32_t *) m_prev_arr)[r_vec_off >> 1],
                            &((uint32_t *) rowmax_arr)[r_vec_off >> 1],
                            &((uint32_t *) rowsum_arr)[r_vec_off >> 1]);
                        continue;
                    } else if ((binary_bits & active_bits) == active_bits) {
                        const __fp16 * mask_row = args->mask_vtcm + (size_t) idx0 * args->mask_vtcm_row_stride;
                        HVX_VectorPair rmax     = fa_sfm_load_binary_mask_pair(
                            s_ld_base, mask_row, my_row_buf0, my_row_buf1, r1 / 2, (uint32_t) kv_rows, active_bits);
                        v_s_rowmax0             = Q6_V_lo_W(rmax);
                        v_s_rowmax1             = Q6_V_hi_W(rmax);
                    } else {
                        const __fp16 * mask_row = args->mask_vtcm + (size_t) idx0 * args->mask_vtcm_row_stride;
                        uint32_t       m        = active_bits;
                        #pragma clang loop unroll(disable)
                        while (m != 0u) {
                            const uint32_t     ci  = (uint32_t) __builtin_ctz(m);
                            m                     &= m - 1u;
                            const HVX_Vector * s0  = ((const HVX_Vector *) (s_ld_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                            HVX_VectorPair     d   = Q6_W_vdeal_VVR(s0[16], s0[0], -2);
                            HVX_Vector         sr0 = Q6_V_lo_W(d);
                            HVX_Vector         sr1 = Q6_V_hi_W(d);
                            if (!((zero_bits >> ci) & 1u)) {
                                const size_t         c      = (size_t) ci << 6;
                                const size_t         ne     = hex_smin(kv_rows - c, 64);
                                const HVX_VectorPred q_tail = Q6_Q_vsetq2_R(ne * sizeof(__fp16));
                                const HVX_Vector     vm     = *(const HVX_Vector *) (mask_row + c);
                                const HVX_VectorPred qk     = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(vm, v_threshold), q_tail);
                                const HVX_Vector     vms    = hvx_vec_mul_f16_f16(vm, v_log2e);
                                sr0                         = Q6_V_vmux_QVV(qk, hvx_vec_add_f16_f16(sr0, vms), v_neg_inf);
                                sr1                         = Q6_V_vmux_QVV(qk, hvx_vec_add_f16_f16(sr1, vms), v_neg_inf);
                            } else {
                                sr0 = fa_canon_zero_f16(sr0);
                                sr1 = fa_canon_zero_f16(sr1);
                            }
                            my_row_buf0[ci] = sr0;
                            my_row_buf1[ci] = sr1;
                            v_s_rowmax0     = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, sr0);
                            v_s_rowmax1     = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, sr1);
                        }
                    }
                } else {
                    const uint32_t act0 = p_active[idx0 - qi_lo];
                    const uint32_t act1 = has_r1 ? p_active[idx1 - qi_lo] : 0u;
                    const uint32_t zro0 = p_zero[idx0 - qi_lo];
                    const uint32_t zro1 = has_r1 ? p_zero[idx1 - qi_lo] : 0u;
                    active_both         = act0 | act1;

                    if (active_both == 0u) {
                        for (uint32_t ci = 0u; ci < n_c; ++ci) {
                            HVX_Vector * pv0 = ((HVX_Vector *) (p_st_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                            pv0[0]           = v_zero;
                            pv0[16]          = v_zero;
                        }
                        rowmax_arr[r_vec_off + 0] = 0xfbffu;
                        if (has_r1) {
                            rowmax_arr[r_vec_off + 1] = 0xfbffu;
                        }
                        continue;
                    }

                    if ((zro0 & zro1) == all_c_mask) {
#if __HVX_ARCH__ >= 79
                        const size_t vec_off = (size_t) (r_base / HMX_FP16_TILE_N_ROWS) * HMX_FP16_TILE_N_ROWS * Bc;
                        fa_sfm_nomask_direct_rows(
                            factx->vtcm_s_tiles[args->buf_idx] + vec_off,
                            factx->vtcm_p_tiles[args->buf_idx] + vec_off,
                            m_prev_arr, rowmax_arr, rowsum_arr,
                            r_base, r_vec_off, r_vec_off + 2u, (uint32_t) n_rows_g, (uint32_t) kv_rows, (uint32_t) Bc);
                        continue;
#else
                        #pragma clang loop unroll(disable)
                        for (uint32_t ci = 0u; ci < n_c; ++ci) {
                            const HVX_Vector * s0  = ((const HVX_Vector *) (s_ld_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                            HVX_VectorPair     d   = Q6_W_vdeal_VVR(s0[16], s0[0], -2);
                            HVX_Vector         sr0 = fa_canon_zero_f16(Q6_V_lo_W(d));
                            HVX_Vector         sr1 = fa_canon_zero_f16(Q6_V_hi_W(d));
                            my_row_buf0[ci]        = sr0;
                            my_row_buf1[ci]        = sr1;
                            v_s_rowmax0            = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, sr0);
                            v_s_rowmax1            = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, sr1);
                        }
#endif
                    } else {
                        const __fp16 * mask_row0 = args->mask_vtcm + (size_t) idx0 * args->mask_vtcm_row_stride;
                        const __fp16 * mask_row1 = args->mask_vtcm + (size_t) idx1 * args->mask_vtcm_row_stride;
                        uint32_t       m         = active_both;
                        #pragma clang loop unroll(disable)
                        while (m != 0u) {
                            const uint32_t       ci     = (uint32_t) __builtin_ctz(m);
                            m                          &= m - 1u;
                            const size_t         c      = (size_t) ci << 6;
                            const size_t         ne     = hex_smin(kv_rows - c, 64);
                            const HVX_VectorPred q_tail = Q6_Q_vsetq2_R(ne * sizeof(__fp16));
                            const HVX_Vector *   s0     = ((const HVX_Vector *) (s_ld_base + (size_t) ci * HMX_FP16_TILE_N_ELMS * 2)) + r1 / 2;
                            HVX_VectorPair       d      = Q6_W_vdeal_VVR(s0[16], s0[0], -2);
                            HVX_Vector           sr0    = Q6_V_lo_W(d);
                            HVX_Vector           sr1    = Q6_V_hi_W(d);

                            if (!((act0 >> ci) & 1u)) {
                                sr0 = v_neg_inf;
                            } else if (!((zro0 >> ci) & 1u)) {
                                const HVX_Vector     vm0  = *(const HVX_Vector *) (mask_row0 + c);
                                const HVX_VectorPred qk0  = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(vm0, v_threshold), q_tail);
                                const HVX_Vector     vms0 = hvx_vec_mul_f16_f16(vm0, v_log2e);
                                sr0                       = Q6_V_vmux_QVV(qk0, hvx_vec_add_f16_f16(sr0, vms0), v_neg_inf);
                            } else {
                                sr0 = fa_canon_zero_f16(sr0);
                            }

                            if (!((act1 >> ci) & 1u)) {
                                sr1 = v_neg_inf;
                            } else if (!((zro1 >> ci) & 1u)) {
                                const HVX_Vector     vm1  = *(const HVX_Vector *) (mask_row1 + c);
                                const HVX_VectorPred qk1  = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(vm1, v_threshold), q_tail);
                                const HVX_Vector     vms1 = hvx_vec_mul_f16_f16(vm1, v_log2e);
                                sr1                       = Q6_V_vmux_QVV(qk1, hvx_vec_add_f16_f16(sr1, vms1), v_neg_inf);
                            } else {
                                sr1 = fa_canon_zero_f16(sr1);
                            }

                            my_row_buf0[ci] = sr0;
                            my_row_buf1[ci] = sr1;
                            v_s_rowmax0     = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, sr0);
                            v_s_rowmax1     = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, sr1);
                        }
                    }
                }

                v_s_rowmax0 = hvx_vec_reduce_max_f16(v_s_rowmax0);
                v_s_rowmax1 = hvx_vec_reduce_max_f16(v_s_rowmax1);

                HVX_Vector v_m_prev0 = Q6_Vh_vsplat_R((int32_t) m_prev_arr[r_vec_off]);
                HVX_Vector v_m_prev1 = has_r1
                    ? Q6_Vh_vsplat_R((int32_t) m_prev_arr[r_vec_off + 1])
                    : Q6_V_vzero();
                HVX_Vector v_dup_m0  = Q6_Vhf_vmax_VhfVhf(v_m_prev0, v_s_rowmax0);
                HVX_Vector v_dup_m1  = Q6_Vhf_vmax_VhfVhf(v_m_prev1, v_s_rowmax1);

                rowmax_arr[r_vec_off + 0] = (uint16_t) Q6_R_vextract_VR(v_dup_m0, 0);
                rowmax_arr[r_vec_off + 1] = (uint16_t) Q6_R_vextract_VR(v_dup_m1, 0);

                HVX_VectorPair sums = (active_both == all_c_mask)
                    ? fa_sfm_exp_rowsum_dense(my_row_buf0, my_row_buf1, p_st_base, r1 / 2, n_c,
                                              v_dup_m0, v_dup_m1)
                    : fa_sfm_exp_rowsum_sparse(my_row_buf0, my_row_buf1, p_st_base, r1 / 2, n_c, active_both,
                                               v_dup_m0, v_dup_m1);
                ((uint32_t *) rowsum_arr)[r_vec_off >> 1] =
                    (uint32_t) Q6_R_vextract_VR(hvx_vec_f32_to_f16_shuff(Q6_V_lo_W(sums), Q6_V_hi_W(sums)), 0);
            }
        }

        factx->ddr_sfm_rowmax[tid][r_vec_idx] = *(const HVX_Vector *) rowmax_arr;
        factx->ddr_sfm_rowsum[tid][r_vec_idx] = *(const HVX_Vector *) rowsum_arr;
    }
}

// Fast unmasked softmax path (no mask, no softcap): direct interleaved S->P (zero my_row_buf/vdeal/vshuff).
static __attribute__((noinline)) void fa_softmax_fast_nomask(
        const fa_softmax_args_t * args,
        struct hmx_fa_context *   factx,
        size_t                    vec_start,
        size_t                    vec_end,
        HVX_Vector *              my_row_buf0,
        HVX_Vector *              my_row_buf1) {
    (void) my_row_buf0;
    (void) my_row_buf1;
    const size_t   n_rows_g   = args->n_rows_g;
    const size_t   kv_rows    = args->kv_rows;
    const size_t   Bc         = args->Bc;
    const uint32_t total_even = (uint32_t) hex_align_up(n_rows_g, 2);

    uint16_t m_prev_arr[64] __attribute__((aligned(128)));
    uint16_t rowmax_arr[64] __attribute__((aligned(128)));
    uint16_t rowsum_arr[64] __attribute__((aligned(128)));

    for (size_t r_vec_idx = vec_start; r_vec_idx < vec_end; ++r_vec_idx) {
        const uint32_t r_base      = (uint32_t) (r_vec_idx * 64);
        const uint32_t off_hi      = (r_base < total_even) ? hex_smin(64u, total_even - r_base) : 0u;
        const size_t   vec_off     = (size_t) (r_base / HMX_FP16_TILE_N_ROWS) * HMX_FP16_TILE_N_ROWS * Bc;
        *(HVX_Vector *) rowmax_arr = Q6_Vh_vsplat_R(0xfbff);
        *(HVX_Vector *) rowsum_arr = Q6_V_vzero();
        *(HVX_Vector *) m_prev_arr = hvx_vec_f32_to_f16(factx->vtcm_m_vec[r_vec_idx * 2 + 0],
                                                        factx->vtcm_m_vec[r_vec_idx * 2 + 1]);

        if (off_hi > 0u) {
            fa_sfm_nomask_direct_rows(
                factx->vtcm_s_tiles[args->buf_idx] + vec_off,
                factx->vtcm_p_tiles[args->buf_idx] + vec_off,
                m_prev_arr, rowmax_arr, rowsum_arr,
                r_base, 0u, off_hi, (uint32_t) n_rows_g, (uint32_t) kv_rows, (uint32_t) Bc);
        }

        fa_sfm_update_ml_and_d(factx, args, r_vec_idx,
                               *(const HVX_Vector *) rowmax_arr,
                               *(const HVX_Vector *) rowsum_arr);
    }
}

// Pair-parallel unmasked softmax worker for tail / small / uneven Q-blocks:
// Splits row-pairs across all n_hvx threads using direct interleaved S->P (zero my_row_buf/vdeal/vshuff).
static __attribute__((noinline)) void fa_softmax_fast_nomask_pair(
        const fa_softmax_args_t * args,
        struct hmx_fa_context *   factx,
        uint32_t                  tid,
        HVX_Vector *              my_row_buf0,
        HVX_Vector *              my_row_buf1) {
    (void) my_row_buf0;
    (void) my_row_buf1;
    const size_t   n_rows_g      = args->n_rows_g;
    const size_t   kv_rows       = args->kv_rows;
    const size_t   Bc            = args->Bc;
    const size_t   n_row_vec_cnt = hmx_ceil_div(n_rows_g, 64);
    const uint32_t n_pairs       = (uint32_t) (hex_align_up(n_rows_g, 2) >> 1);
    const uint32_t p_start       = tid * args->pairs_per_t;
    const uint32_t p_end         = MIN(p_start + args->pairs_per_t, n_pairs);

    uint16_t m_prev_arr[64] __attribute__((aligned(128)));
    uint16_t rowmax_arr[64] __attribute__((aligned(128)));
    uint16_t rowsum_arr[64] __attribute__((aligned(128)));

    for (size_t r_vec_idx = 0; r_vec_idx < n_row_vec_cnt; ++r_vec_idx) {
        const uint32_t v_p_lo = (uint32_t) (r_vec_idx * 32u);
        const uint32_t v_p_hi = v_p_lo + 32u;
        const uint32_t lo_p   = MAX(p_start, v_p_lo);
        const uint32_t hi_p   = MIN(p_end, v_p_hi);

        *(HVX_Vector *) rowmax_arr = Q6_V_vzero();
        *(HVX_Vector *) rowsum_arr = Q6_V_vzero();

        if (lo_p < hi_p) {
            const uint32_t r_base  = (uint32_t) (r_vec_idx * 64u);
            const uint32_t off_lo  = (lo_p - v_p_lo) * 2u;
            const uint32_t off_hi  = (hi_p - v_p_lo) * 2u;
            const size_t   vec_off = (size_t) (r_base / HMX_FP16_TILE_N_ROWS) * HMX_FP16_TILE_N_ROWS * Bc;

            *(HVX_Vector *) m_prev_arr = hvx_vec_f32_to_f16(factx->vtcm_m_vec[r_vec_idx * 2 + 0],
                                                            factx->vtcm_m_vec[r_vec_idx * 2 + 1]);

            fa_sfm_nomask_direct_rows(
                factx->vtcm_s_tiles[args->buf_idx] + vec_off,
                factx->vtcm_p_tiles[args->buf_idx] + vec_off,
                m_prev_arr, rowmax_arr, rowsum_arr,
                r_base, off_lo, off_hi, (uint32_t) n_rows_g, (uint32_t) kv_rows, (uint32_t) Bc);
        }

        factx->ddr_sfm_rowmax[tid][r_vec_idx] = *(const HVX_Vector *) rowmax_arr;
        factx->ddr_sfm_rowsum[tid][r_vec_idx] = *(const HVX_Vector *) rowsum_arr;
    }
}

static __attribute__((noinline)) void fa_sfm_load_softcap_rows(
        HVX_Vector * restrict my_row_buf0,
        HVX_Vector * restrict my_row_buf1,
        const __fp16 *        s_ld_base,
        uint32_t              r1_half,
        size_t                kv_rows,
        float                 logit_softcap) {
    const HVX_Vector v_cap = hvx_vec_splat_f16(logit_softcap);
    for (size_t c = 0; c < kv_rows; c += 64) {
        size_t             ci       = c / 64;
        const __fp16 *     in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2;
        const HVX_Vector * pv_s_in0 = ((const HVX_Vector *) in_dtile) + r1_half;
        const HVX_Vector * pv_s_in1 = pv_s_in0 + 16;

        HVX_VectorPair vp_s_drow = Q6_W_vdeal_VVR(*pv_s_in1, *pv_s_in0, -2);
        HVX_Vector     t0        = hvx_vec_tanh_f16(Q6_V_lo_W(vp_s_drow));
        HVX_Vector     t1        = hvx_vec_tanh_f16(Q6_V_hi_W(vp_s_drow));
        my_row_buf0[ci]          = hvx_vec_mul_f16_f16(t0, v_cap);
        my_row_buf1[ci]          = hvx_vec_mul_f16_f16(t1, v_cap);
    }
}

// General fallback softmax path (ALiBi, softcap, or kv_rows > 2048).
static __attribute__((noinline)) void fa_softmax_general(
        const fa_softmax_args_t * args,
        struct hmx_fa_context *   factx,
        size_t                    vec_start,
        size_t                    vec_end,
        HVX_Vector *              my_row_buf0,
        HVX_Vector *              my_row_buf1,
        bool                      has_mask,
        bool                      mask_broadcast,
        bool                      is_g1,
        bool                      has_alibi,
        bool                      has_softcap) {
    const size_t   n_rows_g = args->n_rows_g;
    const size_t   kv_rows  = args->kv_rows;
    const size_t   Bc       = args->Bc;
    const uint32_t n_c      = (uint32_t) ((kv_rows + 63u) >> 6);

    uint16_t m_prev_arr[64] __attribute__((aligned(128)));
    uint16_t rowmax_arr[64] __attribute__((aligned(128)));
    uint16_t rowsum_arr[64] __attribute__((aligned(128)));
    uint16_t slopes_arr[64] __attribute__((aligned(128)));

    for (size_t r_vec_idx = vec_start; r_vec_idx < vec_end; ++r_vec_idx) {
        *(HVX_Vector *) rowmax_arr = Q6_Vh_vsplat_R(0xfbff);
        *(HVX_Vector *) rowsum_arr = Q6_V_vzero();
        *(HVX_Vector *) m_prev_arr = hvx_vec_f32_to_f16(factx->vtcm_m_vec[r_vec_idx * 2 + 0],
                                                        factx->vtcm_m_vec[r_vec_idx * 2 + 1]);
        if (has_alibi) {
            *(HVX_Vector *) slopes_arr = hvx_vmem(args->slopes + r_vec_idx * 64);
        }

        for (uint32_t r_vec_off = 0; r_vec_off < 64; r_vec_off += 2) {
            uint32_t r = r_vec_idx * 64 + r_vec_off;
            if (r >= hex_align_up(n_rows_g, 2)) {
                break;
            }

            uint32_t r0 = r / HMX_FP16_TILE_N_ROWS;
            uint32_t r1 = r % HMX_FP16_TILE_N_ROWS;

            const __fp16 * s_ld_base = factx->vtcm_s_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;
            __fp16 *       p_st_base = factx->vtcm_p_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;

            // Decode 2 rows from S tiles into per-thread row buffers
            if (has_softcap) {
                fa_sfm_load_softcap_rows(my_row_buf0, my_row_buf1, s_ld_base, r1 / 2, kv_rows, factx->logit_softcap);
            } else {
                size_t c = 0;
                for (; c + 128 <= kv_rows; c += 128) {
                    size_t             ci0       = c / 64;
                    size_t             ci1       = ci0 + 1;
                    const __fp16 *     in_dtile0 = s_ld_base + ci0 * HMX_FP16_TILE_N_ELMS * 2;
                    const __fp16 *     in_dtile1 = s_ld_base + ci1 * HMX_FP16_TILE_N_ELMS * 2;
                    const HVX_Vector * pv_s_in0_0 = ((const HVX_Vector *) in_dtile0) + r1 / 2;
                    const HVX_Vector * pv_s_in1_0 = pv_s_in0_0 + 16;
                    const HVX_Vector * pv_s_in0_1 = ((const HVX_Vector *) in_dtile1) + r1 / 2;
                    const HVX_Vector * pv_s_in1_1 = pv_s_in0_1 + 16;

                    HVX_VectorPair vp_s_drow0 = Q6_W_vdeal_VVR(*pv_s_in1_0, *pv_s_in0_0, -2);
                    my_row_buf0[ci0]          = Q6_V_lo_W(vp_s_drow0);
                    my_row_buf1[ci0]          = Q6_V_hi_W(vp_s_drow0);

                    HVX_VectorPair vp_s_drow1 = Q6_W_vdeal_VVR(*pv_s_in1_1, *pv_s_in0_1, -2);
                    my_row_buf0[ci1]          = Q6_V_lo_W(vp_s_drow1);
                    my_row_buf1[ci1]          = Q6_V_hi_W(vp_s_drow1);
                }
                for (; c < kv_rows; c += 64) {
                    size_t             ci       = c / 64;
                    const __fp16 *     in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2;
                    const HVX_Vector * pv_s_in0 = ((const HVX_Vector *) in_dtile) + r1 / 2;
                    const HVX_Vector * pv_s_in1 = pv_s_in0 + 16;

                    HVX_VectorPair vp_s_drow = Q6_W_vdeal_VVR(*pv_s_in1, *pv_s_in0, -2);
                    my_row_buf0[ci]          = Q6_V_lo_W(vp_s_drow);
                    my_row_buf1[ci]          = Q6_V_hi_W(vp_s_drow);
                }
            }

            // Apply mask & compute rowmax(S)
            const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
            const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);  // fp16 -16.0
            const HVX_Vector v_log2e     = hvx_vec_splat_f16(EXP_LOG2E_F);
            const HVX_Vector v_zero      = Q6_V_vzero();

            HVX_Vector v_slope0 = has_alibi ? Q6_Vh_vsplat_R((int32_t) slopes_arr[r_vec_off]) : v_zero;
            HVX_Vector v_slope1 = (has_alibi && (r + 1 < n_rows_g))
                ? Q6_Vh_vsplat_R((int32_t) slopes_arr[r_vec_off + 1])
                : v_zero;

            HVX_Vector v_s_rowmax0 = v_neg_inf;
            HVX_Vector v_s_rowmax1 = v_neg_inf;
            if (has_mask) {
                const size_t idx0 = (mask_broadcast && !is_g1) ? fastdiv(r + 0, &factx->div_G) : (r + 0);
                const size_t idx1 = (r + 1 < n_rows_g)
                    ? ((mask_broadcast && !is_g1) ? fastdiv(r + 1, &factx->div_G) : (r + 1))
                    : idx0;
                const bool same_mask = (r + 1 < n_rows_g) && (idx0 == idx1);

                for (size_t c = 0; c < kv_rows; c += 64) {
                    size_t         ci          = c / 64;
                    const size_t   ne          = hex_smin(kv_rows - c, 64);
                    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));

                    HVX_Vector v_mask0 = *(const HVX_Vector *) (args->mask_vtcm + idx0 * args->mask_vtcm_row_stride + c);
                    HVX_Vector v_mask1 = v_neg_inf;
                    if (same_mask) {
                        v_mask1 = v_mask0;
                    } else if (r + 1 < n_rows_g) {
                        v_mask1 = *(const HVX_Vector *) (args->mask_vtcm + idx1 * args->mask_vtcm_row_stride + c);
                    }

                    HVX_VectorPred q_keep0 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask0, v_threshold), q_tail_keep);
                    HVX_VectorPred q_keep1 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask1, v_threshold), q_tail_keep);

                    HVX_Vector v_mask0_scaled = hvx_vec_mul_f16_f16(v_mask0, v_log2e);
                    HVX_Vector v_mask1_scaled = same_mask ? v_mask0_scaled : hvx_vec_mul_f16_f16(v_mask1, v_log2e);

                    if (has_alibi) {
                        HVX_Vector v_sm0 = hvx_vec_mul_f16_f16(v_mask0_scaled, v_slope0);
                        HVX_Vector v_sm1 = hvx_vec_mul_f16_f16(v_mask1_scaled, v_slope1);
                        my_row_buf0[ci]  = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(my_row_buf0[ci], v_sm0), v_neg_inf);
                        my_row_buf1[ci]  = Q6_V_vmux_QVV(q_keep1, hvx_vec_add_f16_f16(my_row_buf1[ci], v_sm1), v_neg_inf);
                    } else {
                        my_row_buf0[ci] = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(my_row_buf0[ci], v_mask0_scaled), v_neg_inf);
                        my_row_buf1[ci] = Q6_V_vmux_QVV(q_keep1, hvx_vec_add_f16_f16(my_row_buf1[ci], v_mask1_scaled), v_neg_inf);
                    }

                    v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, my_row_buf0[ci]);
                    v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, my_row_buf1[ci]);
                }
            } else {
                size_t c = 0;
                for (; c + 128 <= kv_rows; c += 128) {
                    size_t ci0 = c / 64;
                    size_t ci1 = ci0 + 1;
                    v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, my_row_buf0[ci0]);
                    v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, my_row_buf1[ci0]);
                    v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, my_row_buf0[ci1]);
                    v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, my_row_buf1[ci1]);
                }
                for (; c < kv_rows; c += 64) {
                    size_t         ci          = c / 64;
                    const size_t   ne          = hex_smin(kv_rows - c, 64);
                    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));
                    if (ne < 64) {
                        my_row_buf0[ci] = Q6_V_vmux_QVV(q_tail_keep, my_row_buf0[ci], v_neg_inf);
                        my_row_buf1[ci] = Q6_V_vmux_QVV(q_tail_keep, my_row_buf1[ci], v_neg_inf);
                    }
                    v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, my_row_buf0[ci]);
                    v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, my_row_buf1[ci]);
                }
            }

            v_s_rowmax0 = hvx_vec_reduce_max_f16(v_s_rowmax0);
            v_s_rowmax1 = hvx_vec_reduce_max_f16(v_s_rowmax1);

            HVX_Vector v_m_prev0 = Q6_Vh_vsplat_R((int32_t) m_prev_arr[r_vec_off]);
            HVX_Vector v_m_prev1 = (r + 1 < n_rows_g)
                ? Q6_Vh_vsplat_R((int32_t) m_prev_arr[r_vec_off + 1])
                : Q6_V_vzero();

            HVX_Vector v_dup_m0 = Q6_Vhf_vmax_VhfVhf(v_m_prev0, v_s_rowmax0);
            HVX_Vector v_dup_m1 = Q6_Vhf_vmax_VhfVhf(v_m_prev1, v_s_rowmax1);

            rowmax_arr[r_vec_off + 0] = (uint16_t) Q6_R_vextract_VR(v_dup_m0, 0);
            rowmax_arr[r_vec_off + 1] = (uint16_t) Q6_R_vextract_VR(v_dup_m1, 0);

            HVX_VectorPair sums = fa_sfm_exp_rowsum_dense(my_row_buf0, my_row_buf1, p_st_base, r1 / 2, n_c,
                                                          v_dup_m0, v_dup_m1);
            ((uint32_t *) rowsum_arr)[r_vec_off >> 1] =
                (uint32_t) Q6_R_vextract_VR(hvx_vec_f32_to_f16_shuff(Q6_V_lo_W(sums), Q6_V_hi_W(sums)), 0);
        }

        fa_sfm_update_ml_and_d(factx, args, r_vec_idx,
                               *(const HVX_Vector *) rowmax_arr,
                               *(const HVX_Vector *) rowsum_arr);
    }
}

static inline void fa_softmax_impl(
    const htp_thread_t * th, unsigned int n, unsigned int i, void * data,
    const bool has_mask,
    const bool mask_broadcast,
    const bool is_g1,
    const bool has_alibi,
    const bool has_softcap
) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g      = args->n_rows_g;
    const size_t kv_rows       = args->kv_rows;
    const size_t G             = args->G;
    const size_t n_row_vec_cnt = hmx_ceil_div(n_rows_g, 64);

    size_t vec_start = 0;
    size_t vec_end   = n_row_vec_cnt;
    if (n > 1) {
        const size_t vecs_per_t = fastdiv(n_row_vec_cnt + n - 1, &args->thread_div);
        vec_start = i * vecs_per_t;
        vec_end   = hex_smin(vec_start + vecs_per_t, n_row_vec_cnt);
    }

    if (vec_start >= n_row_vec_cnt) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + vec_start * 64));

    // Per-thread row scratch: thread i uses bufs at offset i * 2 * stride
    const size_t row_buf_stride = factx->row_buf_stride;
    HVX_Vector * my_row_buf0    = factx->vtcm_row_bufs + i * 2 * row_buf_stride;
    HVX_Vector * my_row_buf1    = my_row_buf0 + row_buf_stride;
    const uint32_t n_c          = (uint32_t) ((kv_rows + 63u) >> 6);

    if (!has_alibi && !has_softcap && !has_mask) {
        fa_softmax_fast_nomask(args, factx, vec_start, vec_end, my_row_buf0, my_row_buf1);
    } else if (!has_alibi && !has_softcap && n_c <= 32u) {
        fa_softmax_fast_masked(args, factx, vec_start, vec_end, my_row_buf0, my_row_buf1, mask_broadcast, is_g1);
    } else {
        fa_softmax_general(args, factx, vec_start, vec_end, my_row_buf0, my_row_buf1,
                           has_mask, mask_broadcast, is_g1, has_alibi, has_softcap);
    }

    if (vec_start < vec_end && args->n_row_tiles > 0) {
        hvx_gather_sync(factx->vtcm_d_tiles[args->buf_idx]);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + vec_start * 64));
}

static void fa_softmax_thread_nomask(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_impl(th, n, i, data,
                    /*has_mask=*/false,
                    /*mask_broadcast=*/false,
                    /*is_g1=*/false,
                    /*has_alibi=*/false,
                    /*has_softcap=*/false);
}

static void fa_softmax_thread_nomask_pair(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;
    const size_t            stride = factx->row_buf_stride;
    HVX_Vector *            buf0   = factx->vtcm_row_bufs + i * 2 * stride;
    HVX_Vector *            buf1   = buf0 + stride;
    struct htp_thread_trace * tr   = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * args->G + i * args->pairs_per_t * 2));
    fa_softmax_fast_nomask_pair(args, factx, i, buf0, buf1);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * args->G + i * args->pairs_per_t * 2));
}

static void fa_softmax_thread_mask_broadcast_g1(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_impl(th, n, i, data,
                    /*has_mask=*/true,
                    /*mask_broadcast=*/true,
                    /*is_g1=*/true,
                    /*has_alibi=*/false,
                    /*has_softcap=*/false);
}

static void fa_softmax_thread_mask_broadcast_gn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_impl(th, n, i, data,
                    /*has_mask=*/true,
                    /*mask_broadcast=*/true,
                    /*is_g1=*/false,
                    /*has_alibi=*/false,
                    /*has_softcap=*/false);
}

static void fa_softmax_thread_mask_broadcast_pair_g1(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;
    const size_t            stride = factx->row_buf_stride;
    HVX_Vector *            buf0   = factx->vtcm_row_bufs + i * 2 * stride;
    HVX_Vector *            buf1   = buf0 + stride;
    struct htp_thread_trace * tr   = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * args->G + i * args->pairs_per_t * 2));
    fa_softmax_fast_masked_pair(args, factx, i, buf0, buf1, /*is_g1=*/true);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * args->G + i * args->pairs_per_t * 2));
}

static void fa_softmax_thread_mask_broadcast_pair_gn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;
    const size_t            stride = factx->row_buf_stride;
    HVX_Vector *            buf0   = factx->vtcm_row_bufs + i * 2 * stride;
    HVX_Vector *            buf1   = buf0 + stride;
    struct htp_thread_trace * tr   = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * args->G + i * args->pairs_per_t * 2));
    fa_softmax_fast_masked_pair(args, factx, i, buf0, buf1, /*is_g1=*/false);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * args->G + i * args->pairs_per_t * 2));
}

static void fa_softmax_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const bool has_mask       = (args->mask != NULL);
    const bool mask_broadcast = factx->mask_broadcast;
    const bool is_g1          = (args->G == 1);
    const bool has_alibi      = args->has_alibi;
    const bool has_softcap    = factx->has_softcap;

    fa_softmax_impl(th, n, i, data, has_mask, mask_broadcast, is_g1, has_alibi, has_softcap);
}

static inline HVX_Vector hvx_fa_load_sinks(const float * sinks_data, size_t idx, size_t count) {
    const HVX_Vector * v_src    = (const HVX_Vector *) sinks_data + (idx >> 5);
    const size_t       lane_off = idx & 31;
    const size_t       byte_off = lane_off * sizeof(float);
    return (lane_off + count > 32)
        ? Q6_V_valign_VVR(v_src[1], v_src[0], byte_off)
        : Q6_V_vror_VR(v_src[0], byte_off);
}

static __attribute__((noinline)) void fa_emit_qsa_stats_hmx(struct hmx_fa_context * factx,
                                                            size_t                  n_row_tiles,
                                                            uint32_t                kv_head,
                                                            uint32_t                q_start,
                                                            size_t                  n_rows_g) {
#ifdef HTP_OPS_CONTEXT_HAS_DSTS
    const struct htp_tensor * dst_stats = factx->octx->dsts[1];
#else
    const struct htp_tensor * dst_stats = NULL;
#endif
    if (!dst_stats || !factx->sinks) {
        return;
    }
    const uint32_t n_heads    = factx->n_heads;
    const size_t   G          = factx->G;
    const size_t   head_base  = (size_t) kv_head * G;
    const float *  sinks_data = factx->vtcm_sinks;
    uint8_t *      out_base   = (uint8_t *) (uintptr_t) dst_stats->data;
    const size_t   nb1        = dst_stats->nb[1];

    const HVX_Vector v_ln2        = Q6_V_vsplat_R(EXP_LOGN2);
    const HVX_Vector v_zero       = Q6_V_vzero();
    const HVX_Vector v_one        = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_w_lo       = hvx_vec_splat_f32(1.0e-6f);
    const HVX_Vector v_w_hi       = hvx_vec_splat_f32(1.0f - 1.0e-6f);
    const HVX_Vector v_d_lo       = hvx_vec_splat_f32(-80.0f);
    const HVX_Vector v_d_hi       = hvx_vec_splat_f32(80.0f);
    const HVX_Vector v_01         = hvx_vec_splat_f32(0.1f);
    const HVX_Vector v_head_sinks = (G <= 32) ? hvx_fa_load_sinks(sinks_data, head_base, G) : Q6_V_vzero();

    HVX_Vector v_sink = Q6_V_vzero();
    size_t     g_prev = SIZE_MAX;
    size_t     q_local = 0;
    size_t     g       = 0;

    HVX_VectorAlias p_buf __attribute__((aligned(128)));
    HVX_VectorAlias t_buf __attribute__((aligned(128)));

    for (size_t i = 0; i < n_row_tiles; ++i) {
        const size_t r0 = i * 32;
        if (r0 >= n_rows_g) {
            break;
        }
        const size_t g0 = fastmodulo(r0, G, &factx->div_G);
        if (g0 != g_prev) {
            const size_t rem_g = G - g0;
            if (G <= 32) {
                const HVX_Vector v_lo = Q6_V_vror_VR(v_head_sinks, g0 * sizeof(float));
                const HVX_Vector v_hi = Q6_V_vror_VR(v_head_sinks, 128 - rem_g * sizeof(float));
                v_sink = Q6_V_vmux_QVV(Q6_Q_vsetq2_R(rem_g * sizeof(float)), v_lo, v_hi);
                for (size_t len = G; len < 32; len <<= 1) {
                    const HVX_VectorPred q_keep    = Q6_Q_vsetq_R(len * sizeof(float));
                    const HVX_Vector     v_shifted = Q6_V_vror_VR(v_sink, 128 - len * sizeof(float));
                    v_sink = Q6_V_vmux_QVV(q_keep, v_sink, v_shifted);
                }
            } else if (rem_g >= 32) {
                v_sink = hvx_fa_load_sinks(sinks_data, head_base + g0, 32);
            } else {
                const HVX_Vector v_lo = hvx_fa_load_sinks(sinks_data, head_base + g0, rem_g);
                const HVX_Vector v_hi = hvx_fa_load_sinks(sinks_data, head_base, 32 - rem_g);
                v_sink = Q6_V_vmux_QVV(Q6_Q_vsetq_R(rem_g * sizeof(float)), v_lo, Q6_V_vror_VR(v_hi, 128 - rem_g * sizeof(float)));
            }
            g_prev = g0;
        }

        const HVX_Vector v_l = factx->vtcm_l_vec[i];
        const HVX_Vector v_m = factx->vtcm_m_vec[i];
        HVX_Vector v_d = HVX_OP_SUB_F32(v_sink, HVX_OP_MUL_F32(v_m, v_ln2));
        v_d = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v_d, v_d_lo), v_d_hi);
        const HVX_Vector v_st   = hvx_vec_exp_f32(v_d);
        const HVX_Vector v_ltot = HVX_OP_ADD_F32(v_l, v_st);
        const HVX_VectorPred q_lpos = Q6_Q_vcmp_gt_VsfVsf(v_l, v_zero);
        HVX_Vector v_w = Q6_V_vmux_QVV(q_lpos, HVX_OP_MUL_F32(v_l, hvx_vec_inverse_f32(v_ltot)), v_zero);
        v_w = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v_w, v_w_lo), v_w_hi);
        const HVX_Vector v_p   = HVX_OP_SUB_F32(v_one, v_w);
        const HVX_Vector v_rat = HVX_OP_MUL_F32(v_w, hvx_vec_inverse_f32(v_p));
        const HVX_Vector v_lse = HVX_OP_ADD_F32(v_sink, hvx_vec_log_f32(v_rat));
        const HVX_Vector v_t   = hvx_vec_tanh_f32(HVX_OP_MUL_F32(v_lse, v_01));

        p_buf.v = v_p;
        t_buf.v = v_t;

        const size_t n_valid = hex_smin((size_t) 32, n_rows_g - r0);
        for (size_t k = 0; k < n_valid; ++k) {
            const size_t h = head_base + g;
            const size_t t = (size_t) q_start + q_local;
            float * row = (float *) (out_base + t * nb1);
            row[h]           = p_buf.fp32[k];
            row[n_heads + h] = t_buf.fp32[k];
            if (++g == G) {
                g = 0;
                q_local++;
            }
        }
    }
}

static __attribute__((noinline)) void fa_build_d_diag_inv_l(struct hmx_fa_context * factx,
                                                            size_t                  n_row_tiles,
                                                            size_t                  n_row_tiles_g_br,
                                                            uint32_t                kv_head,
                                                            uint32_t                q_start,
                                                            size_t                  n_rows_g) {
    (void) n_row_tiles_g_br;

    if (factx->emit_qsa_stats && factx->sinks) {
        fa_emit_qsa_stats_hmx(factx, n_row_tiles, kv_head, q_start, n_rows_g);
    }

    // sinks: l += exp(sink - m * ln2) in f32, m and l are in the log2 domain
    if (factx->sinks) {
        const float *    sinks_data   = factx->vtcm_sinks;
        const size_t     G            = factx->G;
        const size_t     head_base    = (size_t) kv_head * G;
        const HVX_Vector v_ln2        = Q6_V_vsplat_R(EXP_LOGN2);
        const HVX_Vector v_head_sinks = (G <= 32) ? hvx_fa_load_sinks(sinks_data, head_base, G) : Q6_V_vzero();
        HVX_Vector       v_sink       = Q6_V_vzero();
        size_t           g_prev       = SIZE_MAX;

        for (size_t i = 0; i < n_row_tiles; ++i) {
            // the sink pattern of a tile only depends on (i * 32) % G, rebuild it when that changes
            const size_t r0 = i * 32;
            const size_t g0 = fastmodulo(r0, G, &factx->div_G);
            if (g0 != g_prev) {
                const size_t rem_g = G - g0;
                if (G <= 32) {
                    const HVX_Vector v_lo = Q6_V_vror_VR(v_head_sinks, g0 * sizeof(float));
                    const HVX_Vector v_hi = Q6_V_vror_VR(v_head_sinks, 128 - rem_g * sizeof(float));
                    v_sink = Q6_V_vmux_QVV(Q6_Q_vsetq2_R(rem_g * sizeof(float)), v_lo, v_hi);
                    for (size_t len = G; len < 32; len <<= 1) {
                        const HVX_VectorPred q_keep    = Q6_Q_vsetq_R(len * sizeof(float));
                        const HVX_Vector     v_shifted = Q6_V_vror_VR(v_sink, 128 - len * sizeof(float));
                        v_sink = Q6_V_vmux_QVV(q_keep, v_sink, v_shifted);
                    }
                } else if (rem_g >= 32) {
                    v_sink = hvx_fa_load_sinks(sinks_data, head_base + g0, 32);
                } else {
                    const HVX_Vector v_lo = hvx_fa_load_sinks(sinks_data, head_base + g0, rem_g);
                    const HVX_Vector v_hi = hvx_fa_load_sinks(sinks_data, head_base, 32 - rem_g);
                    v_sink = Q6_V_vmux_QVV(Q6_Q_vsetq_R(rem_g * sizeof(float)), v_lo, Q6_V_vror_VR(v_hi, 128 - rem_g * sizeof(float)));
                }
                g_prev = g0;
            }

            HVX_Vector v_d = HVX_OP_SUB_F32(v_sink, HVX_OP_MUL_F32(factx->vtcm_m_vec[i], v_ln2));
            if (r0 + 32 > n_rows_g) {
                const HVX_VectorPred q_valid = Q6_Q_vsetq_R((n_rows_g - r0) * sizeof(float));
                v_d = Q6_V_vmux_QVV(q_valid, v_d, Q6_V_vzero());
            }
            factx->vtcm_l_vec[i] = HVX_OP_ADD_F32(factx->vtcm_l_vec[i], hvx_vec_exp_f32(v_d));
        }
    }

    const HVX_Vector     v_offsets = *(const HVX_Vector *) d_tile_scatter_offsets;
    const HVX_VectorPred q_32_mask = Q6_Q_vsetq_R(32 * sizeof(__fp16));
    const HVX_Vector     one       = hvx_vec_splat_f32(1.0f);

    HVX_Vector v_content = Q6_V_vzero();
    for (size_t i = 0; i < n_row_tiles; ++i) {
        if ((i % 2) == 0) {
            HVX_Vector inv_lo = HVX_OP_MUL_F32(one, hvx_vec_inverse_f32(factx->vtcm_l_vec[i]));
            HVX_Vector inv_hi = (i + 1 < n_row_tiles) ? HVX_OP_MUL_F32(one, hvx_vec_inverse_f32(factx->vtcm_l_vec[i + 1])) : Q6_V_vzero();
            v_content = hvx_vec_f32_to_f16(inv_lo, inv_hi);
        } else {
            v_content = Q6_V_vror_VR(v_content, 64);
        }

        __fp16 * out_base = factx->vtcm_d_inv_l + i * HMX_FP16_TILE_N_ELMS;
        Q6_vscatter_QRMVhV(q_32_mask, (size_t) out_base, HMX_FP16_TILE_SIZE - 1, v_offsets, v_content);
    }
    if (n_row_tiles > 0) {
        hvx_gather_sync(factx->vtcm_d_inv_l);
    }
}

static void fa_phase_softmax_and_build_d(struct hmx_fa_context * factx,
                                         fa_softmax_args_t *     sargs,
                                         size_t                  n_row_tiles,
                                         size_t                  n_row_tiles_g_br) {
    (void) n_row_tiles;
    (void) n_row_tiles_g_br;
    work_queue_t   wp            = factx->octx->ctx->hvx_queue;
    const size_t   n_row_vec_cnt = hmx_ceil_div(sargs->n_rows_g, 64);
    const uint32_t n_c           = (uint32_t) ((sargs->kv_rows + 63u) >> 6);

    // Parallelize at 2-row pair granularity across all HVX threads whenever 64-row vector
    // assignment would leave HVX threads idle or unevenly loaded (e.g. sub-split sparse Q
    // blocks, tail Q blocks, or ViT full blocks like Br=672/528/1024 on 6 HVX threads).
    const bool use_pair_nomask = (sargs->mask == NULL && !factx->has_softcap && !sargs->has_alibi &&
                                  n_c <= 32u && n_row_vec_cnt >= 1u && n_row_vec_cnt <= FA_SFM_PAIR_MAX_VECS &&
                                  factx->n_hvx > 1u &&
                                  ((n_row_vec_cnt % factx->n_hvx) != 0u || (sargs->n_rows_g & 63u) != 0u) &&
                                  sargs->n_rows_g >= 8u &&
                                  factx->ddr_sfm_rowmax != NULL);
    const bool use_pair_masked = (sargs->mask != NULL && factx->mask_broadcast && !factx->has_softcap && !sargs->has_alibi &&
                                  n_c <= 32u && n_row_vec_cnt >= 1u && n_row_vec_cnt <= 3u &&
                                  factx->n_hvx > n_row_vec_cnt && sargs->n_rows_g >= 8u &&
                                  factx->ddr_sfm_rowmax != NULL);
    if (use_pair_nomask || use_pair_masked) {
        const uint32_t n_pairs = (uint32_t) (hex_align_up(sargs->n_rows_g, 2) >> 1);
        const uint32_t n_use   = (uint32_t) hex_smin((size_t) factx->n_hvx, (size_t) n_pairs);
        sargs->pairs_per_t     = (n_pairs + n_use - 1u) / n_use;

        // Avoid redundant per-thread fa_classify_mask_rows on dense masked pair-parallel path
        // (e.g. 4K M=6 G=8 where all n_use threads share <= 16 query mask rows).
        uint32_t pre_act[FA_SPARSE_MASK_CLASS_MAX_ROWS];
        uint32_t pre_zro[FA_SPARSE_MASK_CLASS_MAX_ROWS];
        uint32_t pre_bin[FA_SPARSE_MASK_CLASS_MAX_ROWS];
        if (use_pair_masked && sargs->pre_active_bits == NULL && sargs->G > 1u && n_use > 1u) {
            const uint32_t n_q_uniq = (uint32_t) fastdiv(sargs->n_rows_g - 1u, &factx->div_G) + 1u;
            if (n_q_uniq <= FA_SPARSE_MASK_CLASS_MAX_ROWS) {
                fa_classify_mask_rows(sargs->mask_vtcm, sargs->mask_vtcm_row_stride,
                                      0u, n_q_uniq, (uint32_t) sargs->kv_rows,
                                      pre_act, pre_zro, pre_bin);
                sargs->pre_active_bits = pre_act;
                sargs->pre_zero_bits   = pre_zro;
                sargs->pre_binary_bits = pre_bin;
            }
        }

        work_queue_func_t pair_fn = use_pair_nomask
            ? fa_softmax_thread_nomask_pair
            : ((sargs->G == 1) ? fa_softmax_thread_mask_broadcast_pair_g1 : fa_softmax_thread_mask_broadcast_pair_gn);
        work_queue_run(wp, pair_fn, sargs, n_use);

        const size_t     total_even = hex_align_up(sargs->n_rows_g, 2);
        const HVX_Vector v_neg_inf  = Q6_Vh_vsplat_R(0xfbff);
        for (size_t v = 0; v < n_row_vec_cnt; ++v) {
            HVX_Vector merged_max = factx->ddr_sfm_rowmax[0][v];
            HVX_Vector merged_sum = factx->ddr_sfm_rowsum[0][v];
            for (uint32_t t = 1u; t < n_use; ++t) {
                merged_max = Q6_V_vor_VV(merged_max, factx->ddr_sfm_rowmax[t][v]);
                merged_sum = Q6_V_vor_VV(merged_sum, factx->ddr_sfm_rowsum[t][v]);
            }
            const size_t v_base  = v * 64u;
            const size_t v_owned = (total_even > v_base) ? hex_smin(total_even - v_base, (size_t) 64u) : 0u;
            if (v_owned < 64u) {
                const HVX_VectorPred q_owned = Q6_Q_vsetq2_R(v_owned * sizeof(__fp16));
                merged_max = Q6_V_vmux_QVV(q_owned, merged_max, v_neg_inf);
            }
            fa_sfm_update_ml_and_d(factx, sargs, v, merged_max, merged_sum);
        }
        if (sargs->n_row_tiles > 0) {
            hvx_gather_sync(factx->vtcm_d_tiles[sargs->buf_idx]);
        }
        return;
    }

    work_queue_func_t softmax_fn = fa_softmax_thread;
    if (sargs->mask == NULL && !factx->has_softcap && !sargs->has_alibi) {
        softmax_fn = fa_softmax_thread_nomask;
    } else if (sargs->mask != NULL && factx->mask_broadcast && !factx->has_softcap && !sargs->has_alibi) {
        if (sargs->G == 1) {
            softmax_fn = fa_softmax_thread_mask_broadcast_g1;
        } else {
            softmax_fn = fa_softmax_thread_mask_broadcast_gn;
        }
    }

    uint32_t n_use = 1;
    if (factx->n_hvx > 1 && n_row_vec_cnt >= 2) {
        n_use = (uint32_t) hex_smin((size_t) factx->n_hvx, n_row_vec_cnt);
        sargs->thread_div = init_fastdiv_values(n_use);
    }
    work_queue_run(wp, softmax_fn, sargs, n_use);
}

// ============================================================================
// HMX job structs and worker functions
// ============================================================================

typedef struct {
    const __fp16 * q_tiles;
    const __fp16 * k_tiles;
    __fp16 *       s_tiles;
    size_t         n_row_tiles;
    size_t         n_col_tiles;
    size_t         n_dot_tiles;  // DK / 32
    size_t         n_tiles_per_bc;
    uint8_t *      hmx_scales;
} hmx_fa_qk_job_t;

static void hmx_fa_qk_dot_worker(const htp_thread_t * th, void * data) {
    hmx_fa_qk_job_t * job            = (hmx_fa_qk_job_t *) data;
    const size_t      n_row_tiles    = job->n_row_tiles;
    const size_t      n_col_tiles    = job->n_col_tiles;
    const size_t      n_dot_tiles    = job->n_dot_tiles;
    const size_t      n_tiles_per_bc = job->n_tiles_per_bc;
    const __fp16 * restrict q_tiles  = job->q_tiles;
    const __fp16 * restrict k_tiles  = job->k_tiles;
    __fp16 * restrict s_tiles        = job->s_tiles;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)job->hmx_scales));
    const size_t dot_stride = n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    for (size_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 * row_tiles = q_tiles + r * dot_stride;
        const __fp16 * col_tiles = k_tiles;
        __fp16 *       out_tile  = s_tiles + r * n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;

        for (size_t c = 0; c < n_col_tiles; ++c) {
            hmx_fa_qk_dot_tile(row_tiles, col_tiles, out_tile, n_dot_tiles);
            col_tiles += dot_stride;
            out_tile  += HMX_FP16_TILE_N_ELMS;
        }
    }
}

typedef struct {
    __fp16 *       o_curr;
    const __fp16 * o_prev;
    const __fp16 * p_tiles;
    const __fp16 * v_tiles;
    const __fp16 * d_tiles;
    uint8_t *      hmx_scales;
    size_t         n_row_tiles;
    size_t         n_col_tiles;
    size_t         n_row_tiles_g_br;
    size_t         n_tiles_per_bc;
    size_t         DV;
} hmx_fa_o_update_job_t;

static void hmx_fa_o_update_worker(const htp_thread_t * th, void * data) {
    hmx_fa_o_update_job_t * job              = (hmx_fa_o_update_job_t *) data;
    const size_t            n_row_tiles      = job->n_row_tiles;
    const size_t            n_col_tiles      = job->n_col_tiles;
    const size_t            n_row_tiles_g_br = job->n_row_tiles_g_br;
    const size_t            n_tiles_per_bc   = job->n_tiles_per_bc;
    const size_t            DV_tiles         = job->DV / 32;
    const __fp16 * restrict d_tiles          = job->d_tiles;
    const __fp16 * restrict p_tiles          = job->p_tiles;
    const __fp16 * restrict v_tiles          = job->v_tiles;
    const __fp16 * restrict o_prev           = job->o_prev;
    __fp16 * restrict o_curr                 = job->o_curr;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(DV_tiles > 0);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)job->hmx_scales));
    const size_t o_stride = n_row_tiles_g_br * HMX_FP16_TILE_N_ELMS;
    const size_t v_stride = n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;
    for (size_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 * d_diag     = d_tiles + r * HMX_FP16_TILE_N_ELMS;
        const __fp16 * p_tile_in  = p_tiles + (r * n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
        const __fp16 * o_rc       = o_prev + r * HMX_FP16_TILE_N_ELMS;
        const __fp16 * v_tile_in  = v_tiles;
        __fp16       * o_tile_out = o_curr + r * HMX_FP16_TILE_N_ELMS;

        for (size_t c = 0; c < DV_tiles; ++c) {
            hmx_fa_o_update_tile(d_diag, o_rc, p_tile_in, v_tile_in, o_tile_out, n_col_tiles);
            o_rc       += o_stride;
            v_tile_in  += v_stride;
            o_tile_out += o_stride;
        }
    }
}

typedef struct {
    __fp16 *       o_curr;   // output (row-major tile layout)
    const __fp16 * o_prev;   // input (column-major tile layout)
    const __fp16 * d_tiles;  // diag(1/l) tiles
    uint8_t *      hmx_scales;
    size_t         n_row_tiles;
    size_t         n_row_tiles_g_br;
    size_t         DV;
} hmx_fa_o_norm_job_t;

static void hmx_fa_o_norm_worker(const htp_thread_t * th, void * data) {
    hmx_fa_o_norm_job_t * job              = (hmx_fa_o_norm_job_t *) data;
    const size_t          n_row_tiles      = job->n_row_tiles;
    const size_t          n_row_tiles_g_br = job->n_row_tiles_g_br;
    const size_t          DV_tiles         = job->DV / 32;
    const __fp16 * restrict d_tiles        = job->d_tiles;
    const __fp16 * restrict o_prev         = job->o_prev;
    __fp16 * restrict o_curr               = job->o_curr;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(DV_tiles > 0);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)job->hmx_scales));
    const size_t o_stride = n_row_tiles_g_br * HMX_FP16_TILE_N_ELMS;
    for (size_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 * d_diag = d_tiles + r * HMX_FP16_TILE_N_ELMS;
        const __fp16 * o_rc = o_prev + r * HMX_FP16_TILE_N_ELMS;
        __fp16 *       o_out = o_curr + r * DV_tiles * HMX_FP16_TILE_N_ELMS;

        for (size_t c = 0; c < DV_tiles; ++c) {
            hmx_fa_o_norm_tile(d_diag, o_rc, o_out);
            o_rc  += o_stride;
            o_out += HMX_FP16_TILE_N_ELMS;
        }
    }
}

// Populate per-GQA-row ALiBi slopes for a given KV head.
static __attribute__((noinline)) void fa_compute_slopes(
                              const struct hmx_fa_context * factx,
                              uint32_t                      kv_head,
                              size_t                        n_rows_g) {
    __fp16 * slopes = factx->vtcm_slopes;
    if (factx->max_bias == 0.0f) {
        hvx_splat_f16_a(slopes, 1.0f, n_rows_g);
        return;
    }

    const uint32_t G           = factx->G;
    const uint32_t n_head_log2 = factx->n_head_log2;
    const float    m0          = factx->m0;
    const float    m1          = factx->m1;

    __fp16 * temp_slopes = factx->ddr_slopes;
    if (G <= 32) {
        // Fast path: Compute G unique slope values in vector registers
        HVX_Vector v_val = hvx_alibi_slopes(kv_head, G, n_head_log2, m0, m1);

        __fp16 temp_slopes_aligned[64] __attribute__((aligned(128)));
        hvx_vmem(temp_slopes_aligned) = hvx_vec_f32_to_f16(v_val, Q6_V_vzero());

        for (uint32_t i = 0; i < G; ++i) {
            temp_slopes[i] = temp_slopes_aligned[i];
        }
    } else {
        // Fallback path: G > 32 (rare configurations)
        for (uint32_t i = 0; i < G; ++i) {
            temp_slopes[i] = (__fp16)alibi_slope(kv_head * G + i, n_head_log2, m0, m1);
        }
    }

    // Replicate the G values in DDR to avoid scalar writes to VTCM (which generates L2 misses)
    for (size_t r = G; r < n_rows_g; ++r) {
        temp_slopes[r] = temp_slopes[r - G];
    }

    // Copy to VTCM slopes using HVX block copy (both are aligned to 128 bytes)
    hvx_copy_f16_aa((uint8_t *)slopes, (const uint8_t *)temp_slopes, n_rows_g);
}

static void fa_push_mask_dma_gqa(
    dma_queue *               dma_q,
    const struct htp_tensor * mask,
    uint32_t                  q_start,
    uint32_t                  im3,
    uint32_t                  kv_start,
    uint32_t                  kv_head,
    uint32_t                  G,
    uint32_t                  m_line_bytes,
    uint32_t                  kv_rows,
    uint32_t                  n_rows_q,
    struct hmx_fa_context *   factx
) {
    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t h_idx = kv_head * G + g;
        const uint32_t im2 = fastmodulo(h_idx, mask->ne[2], &factx->src3_div2);
        const dma_addr_t ms_src = mask->data + (dma_addr_t) q_start * mask->nb[1] +
                                  (dma_addr_t) im2 * mask->nb[2] + (dma_addr_t) im3 * mask->nb[3] + (dma_addr_t) kv_start * sizeof(__fp16);
        uint8_t * ms_dst = (uint8_t *) factx->vtcm_mask_buf + g * m_line_bytes;
        dma_queue_push(dma_q, dma_make_data(ms_dst, ms_src), G * m_line_bytes, mask->nb[1], kv_rows * sizeof(__fp16), n_rows_q);
    }
}

static void fa_pop_mask_dma_gqa(dma_queue * dma_q, uint32_t G) {
    for (uint32_t g = 0; g < G; ++g) {
        dma_queue_pop(dma_q);
    }
}

static inline void fa_prefetch_block(dma_queue * dma_q, const struct htp_tensor * k, const struct htp_tensor * v, const struct htp_tensor * mask,
                                     uint32_t b, size_t Bc, size_t size_k_row_padded, size_t size_k_row, size_t size_v_row_padded, size_t size_v_row,
                                     uint32_t ik2, uint32_t ik3, uint32_t iv2, uint32_t iv3, uint32_t q_start, uint32_t im3, uint32_t kv_head, uint32_t G,
                                     size_t m_line_bytes, size_t n_rows_q, size_t nek1, size_t prefetch_buf, struct hmx_fa_context * factx) {
    const uint32_t  prefetch_start = b * Bc;
    const uint32_t  prefetch_rows  = hex_smin(Bc, nek1 - prefetch_start);
    const dma_addr_t k_prefetch_src = k->data + (dma_addr_t) prefetch_start * k->nb[1] + (dma_addr_t) ik2 * k->nb[2] + (dma_addr_t) ik3 * k->nb[3];
    dma_queue_push(dma_q, dma_make_data(factx->vtcm_k_fp16[prefetch_buf], k_prefetch_src), size_k_row_padded, k->nb[1], size_k_row, prefetch_rows);
    const dma_addr_t v_prefetch_src = v->data + (dma_addr_t) prefetch_start * v->nb[1] + (dma_addr_t) iv2 * v->nb[2] + (dma_addr_t) iv3 * v->nb[3];
    dma_queue_push(dma_q, dma_make_data(factx->vtcm_v_fp16[prefetch_buf], v_prefetch_src), size_v_row_padded, v->nb[1], size_v_row, prefetch_rows);

    if (mask) {
        if (__builtin_expect(factx->mask_broadcast, true)) {
            const dma_addr_t ms_src = mask->data + (dma_addr_t) q_start * mask->nb[1] + (dma_addr_t) im3 * mask->nb[3] + (dma_addr_t) prefetch_start * sizeof(__fp16);
            dma_cache_fa_push(dma_q, factx->m_cache, ms_src, m_line_bytes, mask->nb[1], prefetch_rows * sizeof(__fp16), n_rows_q);
        } else {
            fa_push_mask_dma_gqa(dma_q, mask, q_start, im3, prefetch_start, kv_head, G, m_line_bytes, prefetch_rows, n_rows_q, factx);
        }
    }
}

// FIFO scatter-DMA stream tracker for overlapped K/V chunk & cross-head prefetching.
// Maintains strict FIFO ordering inside dma_q (never pushes stream B before all runs of
// stream A are pushed) while keeping dma_q saturated up to max_inflight with zero drain bubbles.
typedef struct {
    const struct htp_tensor * t;
    uint8_t *                 dst_base;
    size_t                    dst_stride;
    size_t                    row_bytes;
    dma_addr_t                head_base;
    uint32_t                  rb;
    uint32_t                  re;
    uint32_t                  pushed;
    uint32_t                  popped;
    size_t                    dst_off;
} fa_sparse_dma_stream_t;

static inline void fa_sparse_stream_init(
        fa_sparse_dma_stream_t *  s,
        const struct htp_tensor * t,
        uint8_t *                 dst_base,
        size_t                    dst_stride,
        size_t                    row_bytes,
        uint32_t                  i2,
        uint32_t                  i3,
        uint32_t                  rb,
        uint32_t                  re) {
    s->t          = t;
    s->dst_base   = dst_base;
    s->dst_stride = dst_stride;
    s->row_bytes  = row_bytes;
    s->head_base  = t->data + (dma_addr_t) i2 * t->nb[2] + (dma_addr_t) i3 * t->nb[3];
    s->rb         = rb;
    s->re         = re;
    s->pushed     = rb;
    s->popped     = rb;
    s->dst_off    = 0u;
}

static inline void fa_sparse_stream_pump(
        dma_queue *              dma_q,
        fa_sparse_dma_stream_t * s,
        const fa_kv_run_t *      runs,
        uint32_t *               io_q_depth,
        uint32_t                 max_inflight) {
    uint32_t qd = *io_q_depth;
    while (s->pushed < s->re && qd < max_inflight) {
        const uint32_t   ri      = s->pushed++;
        const uint32_t   r_start = runs[ri].start;
        const uint32_t   r_len   = runs[ri].len;
        const dma_addr_t src     = s->head_base + (dma_addr_t) r_start * s->t->nb[1];
        dma_queue_push(dma_q, dma_make_data(s->dst_base + s->dst_off, src),
                       s->dst_stride, s->t->nb[1], s->row_bytes, r_len);
        s->dst_off += (size_t) r_len * s->dst_stride;
        qd++;
    }
    *io_q_depth = qd;
}

#define FA_QSA_ROW_TAIL_BIT 0x80000000u

// Build compacted flat gather row-index plan + compacted F16 mask chunks directly from
// QSA cell indices and optional in-block tail K/V tensors (HTP_FA_FLAG_QSA_GATHER).
// Skips all-(-inf) mask columns (e.g. bucketed QSA padding) and stores flat active row
// indices in `gather_rows` (aliased onto ddr->sparse_runs) for parallel multi-HVX th->dma_q
// gather+dequant+interleave across all n_hvx threads.
static __attribute__((noinline)) int fa_build_qsa_gather_plan(
        dma_queue *               dma_q,
        const struct htp_tensor * cells,
        const struct htp_tensor * mask,
        uint32_t                  q_start,
        uint32_t                  n_rows_q,
        uint32_t                  im3,
        uint32_t                  N_pre,
        uint32_t                  B_tail,
        uint32_t                  kv_alloc,
        uint32_t                  Bc,
        void *                    vtcm_scratch,
        size_t                    scratch_bytes,
        __fp16 *                  vtcm_mask_dst,
        size_t                    vtcm_mask_total_bytes,
        __fp16 *                  ddr_mask_dst,
        size_t                    ddr_mask_total_bytes,
        size_t                    mask_row_stride,
        uint32_t *                gather_rows,
        uint32_t                  max_gather_rows,
        uint16_t *                chunk_row_base,
        uint16_t *                chunk_kv_rows,
        size_t *                  out_chunk_mask_elems,
        __fp16 **                 out_mask_base,
        uint32_t *                out_n_chunks) {
    const uint32_t nek1 = N_pre + B_tail;
    if (!cells || !mask || n_rows_q == 0u || N_pre == 0u || Bc == 0u ||
        kv_alloc == 0u || kv_alloc >= FA_QSA_ROW_TAIL_BIT ||
        N_pre > 65535u || B_tail > 65535u || nek1 > max_gather_rows || nek1 > 65535u ||
        mask->type != HTP_TYPE_F16 || mask->nb[0] != sizeof(__fp16) ||
        mask->ne[0] < nek1 || q_start + n_rows_q > mask->ne[1]) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const size_t chunk_mask_elems = (size_t) n_rows_q * mask_row_stride;
    const size_t chunk_mask_bytes = chunk_mask_elems * sizeof(__fp16);
    if (chunk_mask_bytes == 0u) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const uint32_t vtcm_max_chunks = (vtcm_mask_dst && chunk_mask_bytes <= vtcm_mask_total_bytes)
        ? (uint32_t) (vtcm_mask_total_bytes / chunk_mask_bytes)
        : 0u;
    const uint32_t ddr_max_chunks = (ddr_mask_dst && chunk_mask_bytes <= ddr_mask_total_bytes)
        ? (uint32_t) (ddr_mask_total_bytes / chunk_mask_bytes)
        : 0u;
    const uint32_t max_chunks = MIN((uint32_t) FA_SPARSE_MAX_CHUNKS,
                                    MAX(vtcm_max_chunks, ddr_max_chunks));
    if (max_chunks == 0u) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const bool   is_i64          = (cells->type == HTP_TYPE_I64);
    const size_t idx_elem_size   = is_i64 ? sizeof(uint64_t) : sizeof(uint32_t);
    const size_t cells_bytes     = (size_t) N_pre * idx_elem_size;
    const size_t cells_al        = hex_round_up(cells_bytes, 128u);
    const size_t mask_row_bytes  = (size_t) nek1 * sizeof(__fp16);
    const size_t mask_src_stride = hex_round_up(mask_row_bytes, 128u);
    const size_t mask_src_bytes  = (size_t) n_rows_q * mask_src_stride;
    const size_t cols_bytes      = hex_round_up((size_t) nek1 * sizeof(uint16_t), 128u);

    if (n_rows_q > 1u && (mask->nb[1] < mask_row_bytes || mask->nb[1] > DMA_MAX_2D_ROW_SIZE)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (cells_bytes > DMA_MAX_2D_ROW_SIZE ||
        mask_src_stride > DMA_MAX_2D_ROW_SIZE ||
        cells_al + mask_src_bytes + cols_bytes > scratch_bytes) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const scratch_u8 = (uint8_t *) vtcm_scratch;
    uint32_t * const cells_u32 = (uint32_t *) scratch_u8;
    uint8_t * const mask_buf   = scratch_u8 + cells_al;
    uint16_t * const act_cols  = (uint16_t *) (mask_buf + mask_src_bytes);

    // 1. DMA cells + Q-block mask into VTCM scratch (overlap both transfers).
    dma_queue_push(dma_q, dma_make_data(scratch_u8, cells->data),
                   cells_bytes, cells_bytes, cells_bytes, 1u);
    const dma_addr_t m_src = mask->data +
                             (dma_addr_t) q_start * mask->nb[1] +
                             (dma_addr_t) im3 * mask->nb[3];
    const uint32_t m_src_stride = (n_rows_q > 1u) ? mask->nb[1] : (uint32_t) mask_row_bytes;
    dma_queue_push(dma_q, dma_make_data(mask_buf, m_src),
                   mask_src_stride, m_src_stride, mask_row_bytes, n_rows_q);
    (void) dma_queue_pop(dma_q); // cells ready

    // 2. Validate ALL N_pre cell indices < kv_alloc (fail-closed parity with GET_ROWS).
    if (is_i64) {
        for (uint32_t j = 0u; j < N_pre; ++j) {
            uint64_t raw = 0u;
            memcpy(&raw, scratch_u8 + (size_t) j * sizeof(uint64_t), sizeof(raw));
            if (__builtin_expect(raw >= (uint64_t) kv_alloc, 0)) {
                (void) dma_queue_pop(dma_q);
                return HTP_STATUS_INVAL_PARAMS;
            }
            const uint32_t c32 = (uint32_t) raw;
            memcpy(scratch_u8 + (size_t) j * sizeof(uint32_t), &c32, sizeof(c32));
        }
    } else {
        const HVX_Vector v_lim  = Q6_V_vsplat_R(kv_alloc - 1u);
        const HVX_Vector v_one  = Q6_V_vsplat_R(1u);
        const HVX_Vector v_zero = Q6_V_vzero();
        HVX_Vector       v_oob  = v_zero;
        uint32_t         j      = 0u;
        for (; j + 32u <= N_pre; j += 32u) {
            const HVX_Vector     vc    = *(const HVX_Vector *) (cells_u32 + j);
            const HVX_VectorPred q_oob = Q6_Q_vcmp_gt_VuwVuw(vc, v_lim);
            v_oob = Q6_V_vor_VV(v_oob, Q6_V_vmux_QVV(q_oob, v_one, v_zero));
        }
        bool any_oob = fa_vec_any_nz(v_oob);
        for (; j < N_pre && !any_oob; ++j) {
            if (cells_u32[j] >= kv_alloc) {
                any_oob = true;
            }
        }
        if (__builtin_expect(any_oob, 0)) {
            (void) dma_queue_pop(dma_q);
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    (void) dma_queue_pop(dma_q); // mask ready; dma_q is now empty

    // 3. HVX scan mask columns (64 cols/vec across n_rows_q rows), skip all-(-inf) cols,
    //    and collect flat active gather row indices.
    const size_t mask_src_stride_u16 = mask_src_stride / sizeof(uint16_t);
    const uint16_t * const m_u16     = (const uint16_t *) mask_buf;
    const HVX_Vector v_ninf          = Q6_Vh_vsplat_R(0xfc00);
    const HVX_Vector v_zero_m        = Q6_V_vzero();
    const HVX_Vector v_one_h         = Q6_Vh_vsplat_R(1);

    uint32_t tot_active = 0u;
    uint16_t act_blk[64] __attribute__((aligned(128)));
    for (uint32_t j0 = 0u; j0 < nek1; j0 += 64u) {
        const uint32_t blk_len = MIN(64u, nek1 - j0);
        HVX_VectorPred q_all_ninf = Q6_Q_vcmp_eq_VhVh(*(const HVX_Vector *) (m_u16 + j0), v_ninf);
        for (uint32_t r = 1u; r < n_rows_q; ++r) {
            const HVX_Vector vr = *(const HVX_Vector *) (m_u16 + (size_t) r * mask_src_stride_u16 + j0);
            q_all_ninf = Q6_Q_and_QQ(q_all_ninf, Q6_Q_vcmp_eq_VhVh(vr, v_ninf));
        }
        const HVX_Vector v_act = Q6_V_vmux_QVV(q_all_ninf, v_zero_m, v_one_h);
        if (!fa_vec_any_nz(v_act)) {
            continue;
        }
        const bool all_act = (blk_len == 64u) && !fa_vec_any_nz(Q6_V_vmux_QVV(q_all_ninf, v_one_h, v_zero_m));
        if (all_act && j0 + 64u <= N_pre) {
            memcpy(gather_rows + tot_active, cells_u32 + j0, 64u * sizeof(uint32_t));
            for (uint32_t k = 0u; k < 64u; ++k) {
                act_cols[tot_active + k] = (uint16_t) (j0 + k);
            }
            tot_active += 64u;
            continue;
        }
        if (!all_act) {
            *(HVX_Vector *) act_blk = v_act;
        }
        for (uint32_t k = 0u; k < blk_len; ++k) {
            if (!all_act && act_blk[k] == 0u) {
                continue;
            }
            const uint32_t j = j0 + k;
            gather_rows[tot_active] = (j >= N_pre)
                ? (FA_QSA_ROW_TAIL_BIT | (j - N_pre))
                : cells_u32[j];
            act_cols[tot_active] = (uint16_t) j;
            tot_active++;
        }
    }

    *out_chunk_mask_elems = chunk_mask_elems;

    if (tot_active == 0u) {
        *out_mask_base = NULL;
        *out_n_chunks  = 0u;
        return HTP_STATUS_OK;
    }

    const uint32_t n_chunks = (tot_active + Bc - 1u) / Bc;
    if (n_chunks > max_chunks) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    __fp16 * const active_mask_dst = (n_chunks <= vtcm_max_chunks) ? vtcm_mask_dst : ddr_mask_dst;
    *out_mask_base = active_mask_dst;
    *out_n_chunks  = n_chunks;

    // 4. Partition active rows into Bc-sized chunks and compact mask chunks (memcpy fast path).
    uint32_t col_off = 0u;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t kv_rows  = MIN(Bc, tot_active - col_off);
        chunk_row_base[c]       = (uint16_t) col_off;
        chunk_kv_rows[c]        = (uint16_t) kv_rows;
        const uint32_t col0     = act_cols[col_off];
        const uint32_t col_last = act_cols[col_off + kv_rows - 1u];
        const bool     contig   = (col_last - col0 + 1u == kv_rows);
        const uint32_t pad_end  = MIN((uint32_t) mask_row_stride, hex_round_up(kv_rows, 64u));
        uint16_t * const dst_c  = (uint16_t *) (active_mask_dst + (size_t) c * chunk_mask_elems);

        for (uint32_t r = 0u; r < n_rows_q; ++r) {
            const uint16_t * const sr = m_u16 + (size_t) r * mask_src_stride_u16;
            uint16_t * const       dr = dst_c + (size_t) r * mask_row_stride;
            if (contig) {
                memcpy(dr, sr + col0, (size_t) kv_rows * sizeof(uint16_t));
            } else {
                for (uint32_t k = 0u; k < kv_rows; ++k) {
                    dr[k] = sr[act_cols[col_off + k]];
                }
            }
            for (uint32_t k = kv_rows; k < pad_end; ++k) {
                dr[k] = 0xfc00u;
            }
        }
        col_off += kv_rows;
    }

    return HTP_STATUS_OK;
}

static inline void fa_qsa_worker_gather_rows(
        dma_queue *               dma_q,
        const struct htp_tensor * t,
        const struct htp_tensor * t_tail,
        uint32_t                  kv_head,
        uint8_t *                 dst_base,
        size_t                    dst_stride,
        size_t                    row_bytes,
        const uint32_t *          gather_rows,
        uint32_t                  start,
        uint32_t                  end) {
    const dma_addr_t head_base = t->data + (dma_addr_t) kv_head * row_bytes;
    const uint32_t   raw_nb1   = t->nb[1];
    const dma_addr_t tail_base = t_tail ? (t_tail->data + (dma_addr_t) kv_head * t_tail->nb[2]) : (dma_addr_t) 0;
    const uint32_t   tail_nb1  = t_tail ? t_tail->nb[1] : 0u;
    const uint32_t   cap       = dma_queue_capacity(dma_q);
    const uint32_t   max_in    = (cap > 4u) ? (cap - 2u) : 1u;
    uint32_t         qd        = 0u;

    for (uint32_t r = start; r < end; ) {
        const uint32_t entry   = gather_rows[r];
        const uint32_t is_tail = entry & FA_QSA_ROW_TAIL_BIT;
        const uint32_t idx0    = entry & ~FA_QSA_ROW_TAIL_BIT;
        uint32_t       len     = 1u;
        while (r + len < end) {
            const uint32_t ne = gather_rows[r + len];
            if ((ne & FA_QSA_ROW_TAIL_BIT) != is_tail || (ne & ~FA_QSA_ROW_TAIL_BIT) != idx0 + len) {
                break;
            }
            len++;
        }
        if (qd >= max_in) {
            dma_queue_pop(dma_q);
            qd--;
        }
        const dma_addr_t src = (is_tail && t_tail)
            ? (tail_base + (dma_addr_t) idx0 * tail_nb1)
            : (head_base + (dma_addr_t) idx0 * raw_nb1);
        const uint32_t src_nb1 = (is_tail && t_tail) ? tail_nb1 : raw_nb1;
        dma_queue_push(dma_q, dma_make_data(dst_base + (size_t) r * dst_stride, src),
                       dst_stride, src_nb1, row_bytes, len);
        qd++;
        r += len;
    }
    while (qd > 0u) {
        dma_queue_pop(dma_q);
        qd--;
    }
}

typedef struct {
    struct hmx_fa_context *   factx;
    const struct htp_tensor * k_raw;
    const struct htp_tensor * k_tail;
    const uint32_t *          gather_rows;
    void *                    curr_k;
    size_t                    row_bytes;
    size_t                    src_stride;
    size_t                    buf_idx;
    uint32_t                  kv_head;
    uint32_t                  kv_rows;
    uint32_t                  rows_per_t;
    uint32_t                  kv_start;
} fa_qsa_k_gather_args_t;

static __attribute__((noinline)) void fa_qsa_k_gather_interleave_thread(
        const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    fa_qsa_k_gather_args_t * args  = (fa_qsa_k_gather_args_t *) data;
    struct hmx_fa_context *  factx = args->factx;
    const uint32_t           total = args->kv_rows;
    const uint32_t           start = i * args->rows_per_t;
    const uint32_t           end   = (uint32_t) hex_smin(start + args->rows_per_t, total);
    if (start >= total) {
        return;
    }

    const size_t dst_stride_bytes = args->src_stride * sizeof(__fp16);
    fa_qsa_worker_gather_rows(th->dma_q, args->k_raw, args->k_tail, args->kv_head,
                              (uint8_t *) args->curr_k, dst_stride_bytes, args->row_bytes,
                              args->gather_rows, start, end);

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
    if (factx->k->type == HTP_TYPE_Q8_0) {
        if (factx->DK == factx->DK_pad && (factx->DK % 64u) == 0u) {
            fa_hmx_interleave_k_q8_0(factx->vtcm_k_tiles[args->buf_idx], (const uint8_t *) args->curr_k,
                                     total, factx->DK, dst_stride_bytes, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_q8_0_block((uint8_t *) args->curr_k + (size_t) start * dst_stride_bytes,
                                  dst_stride_bytes, end - start, factx->DK);
    } else if (factx->k->type == HTP_TYPE_Q4_0) {
        if (factx->DK == factx->DK_pad && (factx->DK % 64u) == 0u) {
            fa_hmx_interleave_k_q4_0(factx->vtcm_k_tiles[args->buf_idx], (const uint8_t *) args->curr_k,
                                     total, factx->DK, dst_stride_bytes, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_q4_0_block((uint8_t *) args->curr_k + (size_t) start * dst_stride_bytes,
                                  dst_stride_bytes, end - start, factx->DK);
    } else if (factx->k->type == HTP_TYPE_TQ4_0) {
        if (factx->DK == factx->DK_pad && (factx->DK % 128u) == 0u) {
            fa_hmx_interleave_k_tq4_0(factx->vtcm_k_tiles[args->buf_idx], (const uint8_t *) args->curr_k,
                                      total, factx->DK, dst_stride_bytes, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_tq4_0_block((uint8_t *) args->curr_k + (size_t) start * dst_stride_bytes,
                                   dst_stride_bytes, end - start, factx->DK);
    } else if (factx->k->type == HTP_TYPE_TQ3_0) {
        if (factx->DK == factx->DK_pad && (factx->DK % 128u) == 0u) {
            fa_hmx_interleave_k_tq3_0(factx->vtcm_k_tiles[args->buf_idx], (const uint8_t *) args->curr_k,
                                      total, factx->DK, dst_stride_bytes, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_tq3_0_block((uint8_t *) args->curr_k + (size_t) start * dst_stride_bytes,
                                   dst_stride_bytes, end - start, factx->DK);
    }
    hmx_interleave_rows_to_tiles(factx->vtcm_k_tiles[args->buf_idx], (const __fp16 *) args->curr_k,
                                 total, factx->DK_pad, args->src_stride, start, end);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
}

static void fa_phase_qsa_k_gather_interleave(
        struct hmx_fa_context *   factx,
        const struct htp_tensor * k_raw,
        const struct htp_tensor * k_tail,
        const uint32_t *          gather_rows,
        uint32_t                  kv_head,
        uint32_t                  kv_rows,
        size_t                    row_bytes,
        size_t                    src_stride,
        void *                    curr_k,
        uint32_t                  kv_start,
        size_t                    buf_idx) {
    work_queue_t wp = factx->octx->ctx->hvx_queue;
    uint32_t     n  = 1u;
    if (factx->n_hvx > 1u && kv_rows >= factx->n_hvx * 2u) {
        n = factx->n_hvx;
    }
    const uint32_t         rows_per_t = hex_align_up(hmx_ceil_div(kv_rows, n), 2);
    fa_qsa_k_gather_args_t args       = {
        factx, k_raw, k_tail, gather_rows, curr_k, row_bytes, src_stride, buf_idx,
        kv_head, kv_rows, rows_per_t, kv_start
    };
    work_queue_run(wp, fa_qsa_k_gather_interleave_thread, &args, n);
}

typedef struct {
    struct hmx_fa_context *   factx;
    const struct htp_tensor * v_raw;
    const struct htp_tensor * v_tail;
    const uint32_t *          gather_rows;
    void *                    v_src;
    void *                    v_tiles_dst;
    size_t                    row_bytes;
    size_t                    src_stride;
    size_t                    n_col_tiles;
    uint32_t                  kv_head;
    uint32_t                  kv_rows;
    uint32_t                  rows_per_t;
    uint32_t                  kv_start;
} fa_qsa_v_gather_args_t;

static __attribute__((noinline)) void fa_qsa_v_gather_interleave_thread(
        const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    fa_qsa_v_gather_args_t * args  = (fa_qsa_v_gather_args_t *) data;
    struct hmx_fa_context *  factx = args->factx;
    const uint32_t           total = args->kv_rows;
    const uint32_t           start = i * args->rows_per_t;
    const uint32_t           end   = (uint32_t) hex_smin(start + args->rows_per_t, total);
    if (start >= total) {
        return;
    }

    const size_t dst_stride_bytes = args->src_stride * sizeof(__fp16);
    fa_qsa_worker_gather_rows(th->dma_q, args->v_raw, args->v_tail, args->kv_head,
                              (uint8_t *) args->v_src, dst_stride_bytes, args->row_bytes,
                              args->gather_rows, start, end);

    __fp16 * v_tiles_dst = (__fp16 *) args->v_tiles_dst;
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
    if (factx->v->type == HTP_TYPE_Q8_0) {
        if (factx->DV == factx->DV_pad && (factx->DV % 64u) == 0u) {
            fa_hmx_interleave_v_q8_0(v_tiles_dst, (const uint8_t *) args->v_src,
                                     total, factx->DV, dst_stride_bytes,
                                     (uint32_t) args->n_col_tiles, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_q8_0_block((uint8_t *) args->v_src + (size_t) start * dst_stride_bytes,
                                  dst_stride_bytes, end - start, factx->DV);
    } else if (factx->v->type == HTP_TYPE_Q4_0) {
        if (factx->DV == factx->DV_pad && (factx->DV % 64u) == 0u) {
            fa_hmx_interleave_v_q4_0(v_tiles_dst, (const uint8_t *) args->v_src,
                                     total, factx->DV, dst_stride_bytes,
                                     (uint32_t) args->n_col_tiles, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_q4_0_block((uint8_t *) args->v_src + (size_t) start * dst_stride_bytes,
                                  dst_stride_bytes, end - start, factx->DV);
    } else if (factx->v->type == HTP_TYPE_TQ4_0) {
        if (factx->DV == factx->DV_pad && (factx->DV % 128u) == 0u) {
            fa_hmx_interleave_v_tq4_0(v_tiles_dst, (const uint8_t *) args->v_src,
                                      total, factx->DV, dst_stride_bytes,
                                      (uint32_t) args->n_col_tiles, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_tq4_0_block((uint8_t *) args->v_src + (size_t) start * dst_stride_bytes,
                                   dst_stride_bytes, end - start, factx->DV);
    } else if (factx->v->type == HTP_TYPE_TQ3_0) {
        if (factx->DV == factx->DV_pad && (factx->DV % 128u) == 0u) {
            fa_hmx_interleave_v_tq3_0(v_tiles_dst, (const uint8_t *) args->v_src,
                                      total, factx->DV, dst_stride_bytes,
                                      (uint32_t) args->n_col_tiles, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
            return;
        }
        fa_hvx_dequant_tq3_0_block((uint8_t *) args->v_src + (size_t) start * dst_stride_bytes,
                                   dst_stride_bytes, end - start, factx->DV);
    }
    hmx_interleave_cols_to_tiles(v_tiles_dst, (const __fp16 *) args->v_src, total, factx->DV_pad,
                                 args->src_stride, (uint32_t) args->n_col_tiles, start, end);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
}

static void fa_phase_qsa_v_gather_interleave(
        struct hmx_fa_context *   factx,
        const struct htp_tensor * v_raw,
        const struct htp_tensor * v_tail,
        const uint32_t *          gather_rows,
        uint32_t                  kv_head,
        uint32_t                  kv_rows,
        size_t                    row_bytes,
        size_t                    src_stride,
        void *                    v_src,
        void *                    v_tiles_dst,
        size_t                    n_col_tiles,
        uint32_t                  kv_start) {
    work_queue_t wp = factx->octx->ctx->hvx_queue;
    uint32_t     n  = 1u;
    if (factx->n_hvx > 1u && kv_rows >= factx->n_hvx * 2u) {
        n = factx->n_hvx;
    }
    const uint32_t         rows_per_t = hex_align_up(hmx_ceil_div(kv_rows, n), 2);
    fa_qsa_v_gather_args_t args       = {
        factx, v_raw, v_tail, gather_rows, v_src, v_tiles_dst, row_bytes, src_stride,
        n_col_tiles, kv_head, kv_rows, rows_per_t, kv_start
    };
    work_queue_run(wp, fa_qsa_v_gather_interleave_thread, &args, n);

    const uint32_t rem = kv_rows & 31u;
    if (rem > 0u) {
        const uint32_t rp_start = (rem + 1u) >> 1;
        if (rp_start < 16u) {
            const uint32_t   r0               = kv_rows >> 5;
            const size_t     tile_stride_elms = n_col_tiles * HMX_FP16_TILE_N_ELMS;
            const size_t     dv_tiles         = factx->DV_pad / HMX_FP16_TILE_N_COLS;
            const HVX_Vector vzero            = Q6_V_vzero();
            __fp16 *         v_base           = (__fp16 *) v_tiles_dst;
            for (size_t d = 0; d < dv_tiles; ++d) {
                HVX_Vector * tile = (HVX_Vector *) (v_base + d * tile_stride_elms + (size_t) r0 * HMX_FP16_TILE_N_ELMS);
                for (uint32_t rp = rp_start; rp < 16u; ++rp) {
                    tile[rp] = vzero;
                }
            }
        }
    }
}

// Multi-HVX parallel QSA gather + HMX flash-attention pipeline (HTP_FA_FLAG_QSA_GATHER).
// Every K/V chunk is gathered across all n_hvx threads using each thread's independent
// th->dma_q engine directly into VTCM and immediately dequantized/interleaved into HMX
// tiles overlapped with HMX QK_DOT and O_UPDATE execution (zero DDR intermediate K/V!).
static __attribute__((noinline)) void fa_hmx_run_qsa_gather_subblock(
        struct hmx_fa_context *             factx,
        struct hmx_fa_ddr_spad *            ddr,
        dma_queue *                         dma_q,
        const struct htp_tensor *           q,
        const struct htp_tensor *           k_raw,
        const struct htp_tensor *           v_raw,
        const struct htp_tensor *           k_tail,
        const struct htp_tensor *           v_tail,
        const struct htp_tensor *           mask,
        const struct htp_tensor *           dst,
        uint32_t                            ib3,
        uint32_t                            sub_q,
        uint32_t                            sub_n_rows_q,
        uint32_t                            kv_head_min,
        uint32_t                            kv_head_max,
        uint32_t                            n_chunks,
        size_t                              chunk_mask_elems,
        const __fp16 *                      sparse_mask_base,
        size_t                              size_k_row,
        size_t                              size_k_row_padded,
        size_t                              size_v_row,
        size_t                              size_v_row_padded,
        bool                                q_transposed,
        size_t                              q_src_stride,
        size_t                              q_row_bytes_untransposed,
        size_t                              q_row_bytes_trans_factor) {
    struct htp_context * const ctx    = factx->octx->ctx;
    struct htp_thread_trace *  tr_hvx = &ctx->trace[0];
    hmx_queue_t                hmx_q  = ctx->hmx_queue;

    const uint32_t Bc               = factx->Bc;
    const uint32_t G                = factx->G;
    const uint32_t DK_pad           = factx->DK_pad;
    const uint32_t DV_pad           = factx->DV_pad;
    const size_t   n_rows_g         = (size_t) sub_n_rows_q * G;
    const size_t   g_br_actual      = hex_align_up(n_rows_g, HMX_FP16_TILE_N_ROWS);
    const size_t   n_row_tiles      = g_br_actual / HMX_FP16_TILE_N_ROWS;
    const size_t   n_row_tiles_g_br = factx->g_br / HMX_FP16_TILE_N_ROWS;
    const size_t   n_tiles_per_bc   = Bc / HMX_FP16_TILE_N_COLS;
    const size_t   k_src_stride     = size_k_row_padded / sizeof(__fp16);
    const size_t   v_src_stride     = size_v_row_padded / sizeof(__fp16);

    const uint32_t * gather_rows    = (const uint32_t *) ddr->sparse_runs;
    const uint16_t * chunk_row_base = ddr->sparse_chunk_run_begin;
    const uint16_t * chunk_kv_rows  = ddr->sparse_chunk_kv_rows;
    const bool       can_cache_mask_class = (sub_n_rows_q <= FA_SPARSE_MASK_CLASS_MAX_ROWS && Bc <= 2048u);

    hmx_fa_qk_job_t       qk_job[2];
    hmx_fa_o_update_job_t ou_job[2];
    hmx_fa_o_norm_job_t   on_job;

    for (uint32_t kv_head = kv_head_min; kv_head < kv_head_max; ++kv_head) {
        // 1. DMA Q(kv_head) and drain immediately so ctx->dma[0] is empty before multi-HVX th->dma_q.
        const dma_addr_t q_ptr = q->data + (dma_addr_t) sub_q * q->nb[1] +
                                 (dma_addr_t) (kv_head * G) * q->nb[2] + (dma_addr_t) ib3 * q->nb[3];
        const size_t q_row_bytes = q_transposed ? sub_n_rows_q * q_row_bytes_trans_factor : q_row_bytes_untransposed;
        const size_t n_rows      = q_transposed ? G : sub_n_rows_q;
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_q_dma, q_ptr),
                       q_row_bytes, hex_smax(q_src_stride, q_row_bytes), q_row_bytes, n_rows);
        dma_queue_pop(dma_q);

        fa_phase_q_load(factx, q, sub_q, kv_head, ib3, n_rows_g, sub_n_rows_q);

        __fp16 * o_tile_prev = factx->vtcm_o_tiles[0];
        __fp16 * o_tile_curr = factx->vtcm_o_tiles[1];

        htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) sub_q);
        fa_compute_slopes(factx, kv_head, n_rows_g);
        htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) sub_q);

        // 2. Parallel 8-HVX gather + interleave K(0) -> push QK(0).
        const uint32_t c0_rows = chunk_kv_rows[0];
        fa_phase_qsa_k_gather_interleave(
            factx, k_raw, k_tail, gather_rows + chunk_row_base[0],
            kv_head, c0_rows, size_k_row, k_src_stride, factx->vtcm_k_fp16[0], 0u, 0u);

        qk_job[0].q_tiles        = factx->vtcm_q_tiles;
        qk_job[0].k_tiles        = factx->vtcm_k_tiles[0];
        qk_job[0].s_tiles        = factx->vtcm_s_tiles[0];
        qk_job[0].n_row_tiles    = n_row_tiles;
        qk_job[0].n_col_tiles    = hmx_ceil_div(c0_rows, HMX_FP16_TILE_N_COLS);
        qk_job[0].n_dot_tiles    = DK_pad / 32;
        qk_job[0].n_tiles_per_bc = n_tiles_per_bc;
        qk_job[0].hmx_scales     = factx->vtcm_hmx_scales_qk;
        hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job[0]));

        size_t buf_idx = 0u;
        for (uint32_t step = 0u; step < n_chunks; ++step) {
            const uint32_t kv_rows     = chunk_kv_rows[step];
            const size_t   n_col_tiles = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);

            // 3. Parallel 8-HVX gather + interleave V(step) overlapped with [OU(step-1), QK(step)] on HMX.
            fa_phase_qsa_v_gather_interleave(
                factx, v_raw, v_tail, gather_rows + chunk_row_base[step],
                kv_head, kv_rows, size_v_row, v_src_stride,
                factx->vtcm_v_fp16[buf_idx], factx->vtcm_v_tiles[buf_idx],
                n_tiles_per_bc, step);

            // 4. Wait for OU(step - 1) (if any) and QK(step) in strict HMX FIFO order.
            if (step > 0u) {
                hmx_queue_pop(hmx_q);
                hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
            }
            hmx_queue_pop(hmx_q);

            // 5. Softmax + build_D using pre-compacted VTCM/L2 mask chunk.
            const __fp16 * const step_mask = sparse_mask_base + (size_t) step * chunk_mask_elems;
            if (can_cache_mask_class && kv_head == kv_head_min) {
                fa_classify_mask_rows(step_mask, factx->mask_buf_row_stride,
                                      0u, sub_n_rows_q, kv_rows,
                                      ddr->sparse_mask_active[step],
                                      ddr->sparse_mask_zero[step],
                                      ddr->sparse_mask_binary[step]);
            }

            fa_softmax_args_t sargs;
            memset(&sargs, 0, sizeof(sargs));
            sargs.factx                = factx;
            sargs.buf_idx              = buf_idx;
            sargs.kv_rows              = kv_rows;
            sargs.n_rows_g             = n_rows_g;
            sargs.n_col_tiles          = n_col_tiles;
            sargs.n_tiles_per_bc       = n_tiles_per_bc;
            sargs.n_row_tiles          = n_row_tiles;
            sargs.n_row_tiles_g_br     = n_row_tiles_g_br;
            sargs.Bc                   = Bc;
            sargs.G                    = G;
            sargs.kv_head              = kv_head;
            sargs.kv_start             = step;
            sargs.q_start              = sub_q;
            sargs.ib3                  = ib3;
            sargs.has_alibi            = false;
            sargs.mask                 = mask;
            sargs.mask_vtcm            = step_mask;
            sargs.mask_vtcm_row_stride = factx->mask_buf_row_stride;
            sargs.slopes               = factx->vtcm_slopes;
            if (can_cache_mask_class) {
                sargs.pre_active_bits = ddr->sparse_mask_active[step];
                sargs.pre_zero_bits   = ddr->sparse_mask_zero[step];
                sargs.pre_binary_bits = ddr->sparse_mask_binary[step];
            }
            fa_phase_softmax_and_build_d(factx, &sargs, n_row_tiles, n_row_tiles_g_br);

            // 6. Push OU(step) on HMX, overlapped with parallel 8-HVX K(step + 1) gather + interleave!
            ou_job[buf_idx].o_curr           = o_tile_curr;
            ou_job[buf_idx].o_prev           = o_tile_prev;
            ou_job[buf_idx].p_tiles          = factx->vtcm_p_tiles[buf_idx];
            ou_job[buf_idx].v_tiles          = factx->vtcm_v_tiles[buf_idx];
            ou_job[buf_idx].d_tiles          = factx->vtcm_d_tiles[buf_idx];
            ou_job[buf_idx].hmx_scales       = factx->vtcm_hmx_scales_id;
            ou_job[buf_idx].n_row_tiles      = n_row_tiles;
            ou_job[buf_idx].n_col_tiles      = n_col_tiles;
            ou_job[buf_idx].n_row_tiles_g_br = n_row_tiles_g_br;
            ou_job[buf_idx].n_tiles_per_bc   = n_tiles_per_bc;
            ou_job[buf_idx].DV               = DV_pad;
            hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job[buf_idx]));

            if (step + 1u < n_chunks) {
                const uint32_t next_rows = chunk_kv_rows[step + 1u];
                const size_t   next_buf  = 1u - buf_idx;
                fa_phase_qsa_k_gather_interleave(
                    factx, k_raw, k_tail, gather_rows + chunk_row_base[step + 1u],
                    kv_head, next_rows, size_k_row, k_src_stride,
                    factx->vtcm_k_fp16[next_buf], step + 1u, next_buf);

                qk_job[next_buf].q_tiles        = factx->vtcm_q_tiles;
                qk_job[next_buf].k_tiles        = factx->vtcm_k_tiles[next_buf];
                qk_job[next_buf].s_tiles        = factx->vtcm_s_tiles[next_buf];
                qk_job[next_buf].n_row_tiles    = n_row_tiles;
                qk_job[next_buf].n_col_tiles    = hmx_ceil_div(next_rows, HMX_FP16_TILE_N_COLS);
                qk_job[next_buf].n_dot_tiles    = DK_pad / 32;
                qk_job[next_buf].n_tiles_per_bc = n_tiles_per_bc;
                qk_job[next_buf].hmx_scales     = factx->vtcm_hmx_scales_qk;
                hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job[next_buf]));
                buf_idx = next_buf;
            }
        }

        // Epilogue: overlap diag(1/l) with final OU(n_chunks - 1), then O-norm + O-store.
        htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) sub_q);
        fa_build_d_diag_inv_l(factx, n_row_tiles, n_row_tiles_g_br, kv_head, sub_q, n_rows_g);
        htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) sub_q);
        hmx_queue_pop(hmx_q);
        hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);

        on_job.o_curr           = o_tile_curr;
        on_job.o_prev           = o_tile_prev;
        on_job.d_tiles          = factx->vtcm_d_inv_l;
        on_job.hmx_scales       = factx->vtcm_hmx_scales_id;
        on_job.n_row_tiles      = n_row_tiles;
        on_job.n_row_tiles_g_br = n_row_tiles_g_br;
        on_job.DV               = DV_pad;
        hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_norm_worker, &on_job));
        hmx_queue_pop(hmx_q);

        fa_phase_o_store(factx, dst, o_tile_curr, sub_q, kv_head, ib3, n_rows_g);
    }
}

// Drain all descriptors of `cur` (which MUST be at the head of dma_q FIFO) while
// simultaneously backfilling `cur`'s own unpushed tail and then immediately overlapping
// `next` (if non-NULL) into freed queue slots so HW DMA never stalls to empty.
static inline void fa_sparse_stream_drain_and_feed(
        dma_queue *              dma_q,
        fa_sparse_dma_stream_t * cur,
        fa_sparse_dma_stream_t * next,
        const fa_kv_run_t *      runs,
        uint32_t *               io_q_depth,
        uint32_t                 max_inflight) {
    while (cur->pushed < cur->re) {
        if (cur->popped < cur->pushed) {
            dma_queue_pop(dma_q);
            cur->popped++;
            (*io_q_depth)--;
        }
        fa_sparse_stream_pump(dma_q, cur, runs, io_q_depth, max_inflight);
    }
    if (next != NULL) {
        fa_sparse_stream_pump(dma_q, next, runs, io_q_depth, max_inflight);
    }
    while (cur->popped < cur->re) {
        dma_queue_pop(dma_q);
        cur->popped++;
        (*io_q_depth)--;
        if (next != NULL && next->pushed < next->re) {
            fa_sparse_stream_pump(dma_q, next, runs, io_q_depth, max_inflight);
        }
    }
}

// Double-buffered HMX flash-attention pipeline over compacted block-4 sparse KV chunks
// with continuous overlapped K/V scatter-DMA streaming across chunks and KV heads.
// Masks for all n_chunks are already compacted in sparse_mask_base (VTCM or L2-cached DDR spad;
// zero mask DMAs in loop).
static __attribute__((noinline)) void fa_hmx_run_sparse_subblock(
        struct hmx_fa_context *             factx,
        struct hmx_fa_ddr_spad *            ddr,
        dma_queue *                         dma_q,
        const struct htp_tensor *           q,
        const struct htp_tensor *           k,
        const struct htp_tensor *           v,
        const struct htp_tensor *           mask,
        const struct htp_tensor *           dst,
        const struct htp_fa_kernel_params * kparams,
        uint32_t                            ib3,
        uint32_t                            sub_q,
        uint32_t                            sub_n_rows_q,
        uint32_t                            kv_head_min,
        uint32_t                            kv_head_max,
        uint32_t                            n_chunks,
        size_t                              chunk_mask_elems,
        const __fp16 *                      sparse_mask_base,
        size_t                              size_k_row,
        size_t                              size_k_row_padded,
        size_t                              size_v_row,
        size_t                              size_v_row_padded,
        bool                                q_transposed,
        size_t                              q_src_stride,
        size_t                              q_row_bytes_untransposed,
        size_t                              q_row_bytes_trans_factor) {
    struct htp_context * const ctx    = factx->octx->ctx;
    struct htp_thread_trace *  tr_hvx = &ctx->trace[0];
    hmx_queue_t                hmx_q  = ctx->hmx_queue;

    const uint32_t Bc               = factx->Bc;
    const uint32_t G                = factx->G;
    const uint32_t DK_pad           = factx->DK_pad;
    const uint32_t DV_pad           = factx->DV_pad;
    const size_t   n_rows_g         = (size_t) sub_n_rows_q * G;
    const size_t   g_br_actual      = hex_align_up(n_rows_g, HMX_FP16_TILE_N_ROWS);
    const size_t   n_row_tiles      = g_br_actual / HMX_FP16_TILE_N_ROWS;
    const size_t   n_row_tiles_g_br = factx->g_br / HMX_FP16_TILE_N_ROWS;
    const size_t   n_tiles_per_bc   = Bc / HMX_FP16_TILE_N_COLS;
    const size_t   k_src_stride     = size_k_row_padded / sizeof(__fp16);
    const size_t   v_src_stride     = size_v_row_padded / sizeof(__fp16);

    const fa_kv_run_t * runs            = ddr->sparse_runs;
    const uint16_t *    chunk_run_begin = ddr->sparse_chunk_run_begin;
    const uint16_t *    chunk_kv_rows   = ddr->sparse_chunk_kv_rows;

    const uint32_t c0_rb        = chunk_run_begin[0];
    const uint32_t c0_re        = chunk_run_begin[1];
    const uint32_t c0_rows      = chunk_kv_rows[0];
    const uint32_t dma_cap      = dma_queue_capacity(dma_q);
    const uint32_t max_inflight = (dma_cap > 16u) ? (dma_cap - 8u) : 8u;
    const bool     can_cache_mask_class = (sub_n_rows_q <= FA_SPARSE_MASK_CLASS_MAX_ROWS && Bc <= 2048u);

    hmx_fa_qk_job_t       qk_job[2];
    hmx_fa_o_update_job_t ou_job[2];
    hmx_fa_o_norm_job_t   on_job;

    uint32_t               q_depth        = 0u;
    bool                   k0_ready       = false;
    bool                   k_next_pending = false;
    fa_sparse_dma_stream_t k_cur, v_cur, k_next, k_next_head;
    memset(&k_cur, 0, sizeof(k_cur));
    memset(&v_cur, 0, sizeof(v_cur));
    memset(&k_next, 0, sizeof(k_next));
    memset(&k_next_head, 0, sizeof(k_next_head));

    for (uint32_t kv_head = kv_head_min; kv_head < kv_head_max; ++kv_head) {
        const uint32_t ik2 = kv_head;
        const uint32_t ik3 = fastdiv(ib3, &kparams->broadcast_rk3);
        const uint32_t iv2 = kv_head;
        const uint32_t iv3 = fastdiv(ib3, &kparams->broadcast_rv3);

        if (kv_head == kv_head_min) {
            const dma_addr_t q_ptr = q->data + (dma_addr_t) sub_q * q->nb[1] +
                                     (dma_addr_t) (kv_head * G) * q->nb[2] + (dma_addr_t) ib3 * q->nb[3];
            const size_t q_row_bytes = q_transposed ? sub_n_rows_q * q_row_bytes_trans_factor : q_row_bytes_untransposed;
            const size_t n_rows      = q_transposed ? G : sub_n_rows_q;
            dma_queue_push(dma_q, dma_make_data(factx->vtcm_q_dma, q_ptr),
                           q_row_bytes, hex_smax(q_src_stride, q_row_bytes), q_row_bytes, n_rows);
            q_depth++;

            fa_sparse_stream_init(&k_cur, k, (uint8_t *) factx->vtcm_k_fp16[0],
                                  size_k_row_padded, size_k_row, ik2, ik3, c0_rb, c0_re);
            fa_sparse_stream_init(&v_cur, v, (uint8_t *) factx->vtcm_v_fp16[0],
                                  size_v_row_padded, size_v_row, iv2, iv3, c0_rb, c0_re);
            fa_sparse_stream_pump(dma_q, &k_cur, runs, &q_depth, max_inflight);
            if (k_cur.pushed == k_cur.re) {
                fa_sparse_stream_pump(dma_q, &v_cur, runs, &q_depth, max_inflight);
            }
        } else if (k_next_pending) {
            // Drain K(kv_head, 0) (which overlapped previous head's O-norm + O-store!) while
            // backfilling V(kv_head, 0) behind Q(kv_head) so Q(kv_head) moves to the FIFO head.
            fa_sparse_stream_drain_and_feed(dma_q, &k_next_head, &v_cur, runs, &q_depth, max_inflight);
            k0_ready       = true;
            k_next_pending = false;
        }

        // Wait for Q DMA (head of FIFO) and prep Q tiles + slopes while K(0)/V(0) stream in background.
        dma_queue_pop(dma_q);
        q_depth--;
        if (!k0_ready) {
            fa_sparse_stream_pump(dma_q, &k_cur, runs, &q_depth, max_inflight);
            if (k_cur.pushed == k_cur.re) {
                fa_sparse_stream_pump(dma_q, &v_cur, runs, &q_depth, max_inflight);
            }
        } else {
            fa_sparse_stream_pump(dma_q, &v_cur, runs, &q_depth, max_inflight);
        }

        fa_phase_q_load(factx, q, sub_q, kv_head, ib3, n_rows_g, sub_n_rows_q);

        __fp16 * o_tile_prev = factx->vtcm_o_tiles[0];
        __fp16 * o_tile_curr = factx->vtcm_o_tiles[1];

        htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) sub_q);
        fa_compute_slopes(factx, kv_head, n_rows_g);
        htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) sub_q);

        // Drain K(0) (if not already prefetched in previous head's epilogue) while continuously
        // backfilling V(0) behind K(0) with zero DMA queue drain bubble.
        if (!k0_ready) {
            fa_sparse_stream_drain_and_feed(dma_q, &k_cur, &v_cur, runs, &q_depth, max_inflight);
        }
        k0_ready = false;

        // K(0) is now in vtcm_k_fp16[0] while V(0) streams in background.
        fa_phase_k_interleave(factx, c0_rows, k_src_stride, factx->vtcm_k_fp16[0], 0u, 0u);

        qk_job[0].q_tiles        = factx->vtcm_q_tiles;
        qk_job[0].k_tiles        = factx->vtcm_k_tiles[0];
        qk_job[0].s_tiles        = factx->vtcm_s_tiles[0];
        qk_job[0].n_row_tiles    = n_row_tiles;
        qk_job[0].n_col_tiles    = hmx_ceil_div(c0_rows, HMX_FP16_TILE_N_COLS);
        qk_job[0].n_dot_tiles    = DK_pad / 32;
        qk_job[0].n_tiles_per_bc = n_tiles_per_bc;
        qk_job[0].hmx_scales     = factx->vtcm_hmx_scales_qk;
        hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job[0]));

        // Early prefetch K(1) into vtcm_k_fp16[1] behind V(0) if V(0) already finished pushing.
        if (n_chunks > 1u) {
            fa_sparse_stream_init(&k_next, k, (uint8_t *) factx->vtcm_k_fp16[1],
                                  size_k_row_padded, size_k_row, ik2, ik3,
                                  chunk_run_begin[1], chunk_run_begin[2]);
            if (v_cur.pushed == v_cur.re) {
                fa_sparse_stream_pump(dma_q, &k_next, runs, &q_depth, max_inflight);
            }
        }

        const uint32_t next_kv_head = kv_head + 1u;
        const bool     has_next_h   = (next_kv_head < kv_head_max);

        size_t buf_idx = 0;
        for (uint32_t step = 0u; step < n_chunks; ++step) {
            const uint32_t kv_rows     = chunk_kv_rows[step];
            const size_t   n_col_tiles = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);

            // 1. Drain V(step) while continuously backfilling K(step + 1) — or on the last chunk,
            //    backfilling K(next_kv_head, 0) into vtcm_k_fp16[0] (Group A Part 2, dead after K_int).
            fa_sparse_dma_stream_t * feed_k = NULL;
            if (step + 1u < n_chunks) {
                feed_k = &k_next;
            } else if (has_next_h) {
                fa_sparse_stream_init(&k_next_head, k, (uint8_t *) factx->vtcm_k_fp16[0],
                                      size_k_row_padded, size_k_row, next_kv_head, ik3, c0_rb, c0_re);
                feed_k = &k_next_head;
            }
            fa_sparse_stream_drain_and_feed(dma_q, &v_cur, feed_k, runs, &q_depth, max_inflight);

            fa_phase_v_interleave(factx, kv_rows, v_src_stride,
                                  factx->vtcm_v_fp16[buf_idx], factx->vtcm_v_tiles[buf_idx],
                                  n_tiles_per_bc, step);

            // 2. Push HMX O-update for step - 1 BEFORE QK(step + 1)
            if (step > 0u) {
                const size_t   prev_buf        = 1u - buf_idx;
                const uint32_t prev_rows       = chunk_kv_rows[step - 1u];
                ou_job[prev_buf].o_curr        = o_tile_curr;
                ou_job[prev_buf].o_prev        = o_tile_prev;
                ou_job[prev_buf].p_tiles       = factx->vtcm_p_tiles[prev_buf];
                ou_job[prev_buf].v_tiles       = factx->vtcm_v_tiles[prev_buf];
                ou_job[prev_buf].d_tiles       = factx->vtcm_d_tiles[prev_buf];
                ou_job[prev_buf].hmx_scales    = factx->vtcm_hmx_scales_id;
                ou_job[prev_buf].n_row_tiles   = n_row_tiles;
                ou_job[prev_buf].n_col_tiles   = hmx_ceil_div(prev_rows, HMX_FP16_TILE_N_COLS);
                ou_job[prev_buf].n_row_tiles_g_br = n_row_tiles_g_br;
                ou_job[prev_buf].n_tiles_per_bc   = n_tiles_per_bc;
                ou_job[prev_buf].DV               = DV_pad;
                hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job[prev_buf]));
            }

            // 3. Drain K(step + 1) while backfilling V(step + 1) -> interleave K(step + 1) -> push QK(step + 1)
            //    -> if step + 2 < n_chunks and V(step + 1) is all pushed, also prefetch K(step + 2) before Softmax!
            if (step + 1u < n_chunks) {
                const uint32_t nrb       = chunk_run_begin[step + 1u];
                const uint32_t nre       = chunk_run_begin[step + 2u];
                const uint32_t next_rows = chunk_kv_rows[step + 1u];
                const size_t   next_buf  = 1u - buf_idx;

                fa_sparse_dma_stream_t v_next;
                fa_sparse_stream_init(&v_next, v, (uint8_t *) factx->vtcm_v_fp16[next_buf],
                                      size_v_row_padded, size_v_row, iv2, iv3, nrb, nre);
                fa_sparse_stream_drain_and_feed(dma_q, &k_next, &v_next, runs, &q_depth, max_inflight);

                fa_phase_k_interleave(factx, next_rows, k_src_stride,
                                      factx->vtcm_k_fp16[next_buf], step + 1u, next_buf);

                qk_job[next_buf].q_tiles        = factx->vtcm_q_tiles;
                qk_job[next_buf].k_tiles        = factx->vtcm_k_tiles[next_buf];
                qk_job[next_buf].s_tiles        = factx->vtcm_s_tiles[next_buf];
                qk_job[next_buf].n_row_tiles    = n_row_tiles;
                qk_job[next_buf].n_col_tiles    = hmx_ceil_div(next_rows, HMX_FP16_TILE_N_COLS);
                qk_job[next_buf].n_dot_tiles    = DK_pad / 32;
                qk_job[next_buf].n_tiles_per_bc = n_tiles_per_bc;
                qk_job[next_buf].hmx_scales     = factx->vtcm_hmx_scales_qk;
                hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job[next_buf]));

                v_cur = v_next;
                if (step + 2u < n_chunks) {
                    // vtcm_k_fp16[buf_idx] is already free (K(step) interleaved before this iteration).
                    fa_sparse_stream_init(&k_next, k, (uint8_t *) factx->vtcm_k_fp16[buf_idx],
                                          size_k_row_padded, size_k_row, ik2, ik3,
                                          chunk_run_begin[step + 2u], chunk_run_begin[step + 3u]);
                    if (v_cur.pushed == v_cur.re) {
                        fa_sparse_stream_pump(dma_q, &k_next, runs, &q_depth, max_inflight);
                    }
                }
            }

            // 4. Wait for QK(step)
            hmx_queue_pop(hmx_q);

            // 5. Softmax + build_D using pre-compacted VTCM/L2 mask chunk (while V(step + 1) + K(step + 2) DMA).
            //    Classify compacted mask bitmasks ONCE on kv_head_min and reuse across all HVX threads & KV heads.
            const __fp16 * const step_mask = sparse_mask_base + (size_t) step * chunk_mask_elems;
            if (can_cache_mask_class && kv_head == kv_head_min) {
                fa_classify_mask_rows(step_mask, factx->mask_buf_row_stride,
                                      0u, sub_n_rows_q, kv_rows,
                                      ddr->sparse_mask_active[step],
                                      ddr->sparse_mask_zero[step],
                                      ddr->sparse_mask_binary[step]);
            }

            fa_softmax_args_t sargs;
            memset(&sargs, 0, sizeof(sargs));
            sargs.factx                = factx;
            sargs.buf_idx              = buf_idx;
            sargs.kv_rows              = kv_rows;
            sargs.n_rows_g             = n_rows_g;
            sargs.n_col_tiles          = n_col_tiles;
            sargs.n_tiles_per_bc       = n_tiles_per_bc;
            sargs.n_row_tiles          = n_row_tiles;
            sargs.n_row_tiles_g_br     = n_row_tiles_g_br;
            sargs.Bc                   = Bc;
            sargs.G                    = G;
            sargs.kv_head              = kv_head;
            sargs.kv_start             = step;
            sargs.q_start              = sub_q;
            sargs.ib3                  = ib3;
            sargs.has_alibi            = false;
            sargs.mask                 = mask;
            sargs.mask_vtcm            = step_mask;
            sargs.mask_vtcm_row_stride = factx->mask_buf_row_stride;
            sargs.slopes               = factx->vtcm_slopes;
            if (can_cache_mask_class) {
                sargs.pre_active_bits = ddr->sparse_mask_active[step];
                sargs.pre_zero_bits   = ddr->sparse_mask_zero[step];
                sargs.pre_binary_bits = ddr->sparse_mask_binary[step];
            }

            fa_phase_softmax_and_build_d(factx, &sargs, n_row_tiles, n_row_tiles_g_br);

            // 6. Wait for OU(step - 1)
            if (step > 0u) {
                hmx_queue_pop(hmx_q);
                hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
            }

            buf_idx = 1u - buf_idx;
        }

        // Epilogue: final O-update overlapped with diag(1/l) (and K(next_kv_head, 0) DMA!)
        {
            const uint32_t last_rows    = chunk_kv_rows[n_chunks - 1u];
            const size_t   last_cols    = hmx_ceil_div(last_rows, HMX_FP16_TILE_N_COLS);
            ou_job[0].o_curr            = o_tile_curr;
            ou_job[0].o_prev            = o_tile_prev;
            ou_job[0].p_tiles           = factx->vtcm_p_tiles[1u - buf_idx];
            ou_job[0].v_tiles           = factx->vtcm_v_tiles[1u - buf_idx];
            ou_job[0].d_tiles           = factx->vtcm_d_tiles[1u - buf_idx];
            ou_job[0].hmx_scales        = factx->vtcm_hmx_scales_id;
            ou_job[0].n_row_tiles       = n_row_tiles;
            ou_job[0].n_col_tiles       = last_cols;
            ou_job[0].n_row_tiles_g_br  = n_row_tiles_g_br;
            ou_job[0].n_tiles_per_bc    = n_tiles_per_bc;
            ou_job[0].DV                = DV_pad;
            hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job[0]));

            htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) sub_q);
            fa_build_d_diag_inv_l(factx, n_row_tiles, n_row_tiles_g_br, kv_head, sub_q, n_rows_g);
            htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) sub_q);
            hmx_queue_pop(hmx_q);

            hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
        }

        // Group B is now dead -> vtcm_q_dma is safe. Queue Q(next_kv_head) + V(next_kv_head, 0)
        // behind K(next_kv_head, 0) WITHOUT stalling O-norm + O-store on draining K(next_kv_head, 0);
        // the next head drains K(next_kv_head, 0) right before popping Q(next_kv_head).
        if (has_next_h) {
            while (k_next_head.pushed < k_next_head.re) {
                if (k_next_head.popped < k_next_head.pushed) {
                    dma_queue_pop(dma_q);
                    k_next_head.popped++;
                    q_depth--;
                }
                fa_sparse_stream_pump(dma_q, &k_next_head, runs, &q_depth, max_inflight);
            }
            if (q_depth >= max_inflight) {
                dma_queue_pop(dma_q);
                k_next_head.popped++;
                q_depth--;
            }

            const dma_addr_t next_q_ptr = q->data + (dma_addr_t) sub_q * q->nb[1] +
                                          (dma_addr_t) (next_kv_head * G) * q->nb[2] + (dma_addr_t) ib3 * q->nb[3];
            const size_t next_q_row_bytes = q_transposed ? sub_n_rows_q * q_row_bytes_trans_factor : q_row_bytes_untransposed;
            const size_t next_n_rows      = q_transposed ? G : sub_n_rows_q;
            dma_queue_push(dma_q, dma_make_data(factx->vtcm_q_dma, next_q_ptr),
                           next_q_row_bytes, hex_smax(q_src_stride, next_q_row_bytes), next_q_row_bytes, next_n_rows);
            q_depth++;

            fa_sparse_stream_init(&v_cur, v, (uint8_t *) factx->vtcm_v_fp16[0],
                                  size_v_row_padded, size_v_row, next_kv_head, iv3, c0_rb, c0_re);
            fa_sparse_stream_pump(dma_q, &v_cur, runs, &q_depth, max_inflight);
            k_next_pending = true;
        }

        // Final normalization + O store (overlaps Q(next_kv_head) + V(next_kv_head, 0))
        {
            on_job.o_curr           = o_tile_curr;
            on_job.o_prev           = o_tile_prev;
            on_job.d_tiles          = factx->vtcm_d_inv_l;
            on_job.hmx_scales       = factx->vtcm_hmx_scales_id;
            on_job.n_row_tiles      = n_row_tiles;
            on_job.n_row_tiles_g_br = n_row_tiles_g_br;
            on_job.DV               = DV_pad;
            hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_norm_worker, &on_job));
            hmx_queue_pop(hmx_q);
        }

        fa_phase_o_store(factx, dst, o_tile_curr, sub_q, kv_head, ib3, n_rows_g);
    }
}

// ============================================================================
// Core HMX flash attention algorithm (GQA-merged)
// ============================================================================

int hmx_flash_attn_ext(struct htp_ops_context * octx) {
    struct htp_thread_trace * tr_hvx = &octx->ctx->trace[0];
    const struct htp_tensor * q    = octx->src[0];
    const struct htp_tensor * k    = octx->src[1];
    const struct htp_tensor * v    = octx->src[2];
    const struct htp_tensor * mask = (octx->src[3] && octx->src[3]->data) ? octx->src[3] : NULL;
    const struct htp_tensor * dst  = octx->dst;

    struct htp_context * const ctx = octx->ctx;

    if (!ctx->hmx_enabled) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_fa_kernel_params * kparams = (const struct htp_fa_kernel_params *) octx->kernel_params;
    const bool qsa_gather                       = (kparams->flags & HTP_FA_FLAG_QSA_GATHER) != 0;
    const struct htp_tensor * qsa_cells         = qsa_gather ? octx->src[5] : NULL;
    const struct htp_tensor * qsa_k_blk         = (qsa_gather && octx->src[6] && octx->src[6]->data) ? octx->src[6] : NULL;
    const struct htp_tensor * qsa_v_blk         = (qsa_gather && octx->src[7] && octx->src[7]->data) ? octx->src[7] : NULL;

    // Dimensions
    const uint32_t neq0 = q->ne[0];  // head_dim (DK)
    const uint32_t neq1 = q->ne[1];  // n_tokens
    const uint32_t neq2 = q->ne[2];  // n_heads
    const uint32_t neq3 = q->ne[3];  // n_seqs

    uint32_t n_kv_heads = k->ne[2];
    uint32_t nek1       = k->ne[1];  // kv_len
    uint32_t nev0       = v->ne[0];  // head_dim (DV)
    uint32_t qsa_N_pre  = 0u;
    uint32_t qsa_B_tail = 0u;

    if (qsa_gather) {
        if (octx->ctx->mdev.count > 1 || neq3 != 1u || !mask ||
            mask->type != HTP_TYPE_F16 || mask->nb[0] != sizeof(__fp16) || mask->ne[1] < neq1 ||
            kparams->u.hmx.mask_broadcast == 0 || kparams->max_bias != 0.0f || kparams->logit_softcap != 0.0f ||
            kparams->G == 0u || (neq2 % kparams->G) != 0u ||
            !qsa_cells || !qsa_cells->data ||
            (qsa_cells->type != HTP_TYPE_I32 && qsa_cells->type != HTP_TYPE_I64) ||
            qsa_cells->ne[0] == 0u || qsa_cells->ne[1] != 1u || qsa_cells->ne[2] != 1u || qsa_cells->ne[3] != 1u ||
            qsa_cells->nb[0] != ((qsa_cells->type == HTP_TYPE_I64) ? sizeof(int64_t) : sizeof(int32_t)) ||
            (qsa_k_blk != NULL) != (qsa_v_blk != NULL) ||
            htp_tensor_is_tiled(k) || htp_tensor_is_tiled(v) ||
            k->ne[1] == 0u || k->ne[1] >= FA_QSA_ROW_TAIL_BIT || k->ne[1] != v->ne[1] ||
            k->ne[2] != 1u || k->ne[3] != 1u || v->ne[2] != 1u || v->ne[3] != 1u) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        n_kv_heads = neq2 / kparams->G;
        if (n_kv_heads == 0u || k->ne[0] != neq0 * n_kv_heads || (v->ne[0] % n_kv_heads) != 0u) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        nev0       = v->ne[0] / n_kv_heads;
        qsa_N_pre  = qsa_cells->ne[0];
        qsa_B_tail = qsa_k_blk ? qsa_k_blk->ne[1] : 0u;
        if (qsa_N_pre > 65535u || qsa_B_tail > 65535u) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        nek1       = qsa_N_pre + qsa_B_tail;
        if (nek1 == 0u || nek1 > 65535u || mask->ne[0] < nek1) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        if (qsa_k_blk) {
            if (qsa_k_blk->type != k->type || qsa_v_blk->type != v->type ||
                qsa_k_blk->ne[0] != neq0 || qsa_k_blk->ne[1] == 0u || qsa_k_blk->ne[2] != n_kv_heads || qsa_k_blk->ne[3] != 1u ||
                qsa_v_blk->ne[0] != nev0 || qsa_v_blk->ne[1] != qsa_B_tail || qsa_v_blk->ne[2] != n_kv_heads || qsa_v_blk->ne[3] != 1u) {
                return HTP_STATUS_INVAL_PARAMS;
            }
        }
    }

    const uint32_t DK = neq0;
    const uint32_t DV = nev0;

    // HMX tiles head_dim in units of 32 (32x32 FP16 tiles). head_dim need not be
    // 32-aligned: we operate on DK/DV rounded up to 32 with tail lanes [D, D_pad) zero-filled.
    const uint32_t DK_pad = hex_round_up(DK, 32);
    const uint32_t DV_pad = hex_round_up(DV, 32);
    if (DK == 0 || DV == 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    // ======== Build context ========
    struct hmx_fa_context factx;
    memset(&factx, 0, sizeof(factx));
    factx.octx           = octx;
    factx.sinks          = octx->src[4];  // NULL if this op has no attention sinks
    factx.k              = k;
    factx.v              = v;
    factx.n_hvx          = kparams->n_hvx;
    factx.DK             = DK;
    factx.DV             = DV;
    factx.DK_pad         = DK_pad;
    factx.DV_pad         = DV_pad;
    factx.n_kv           = nek1;
    factx.n_kv_heads     = n_kv_heads;
    factx.n_heads        = neq2;
    factx.G              = kparams->G;
    factx.div_G          = kparams->u.hmx.div_G;
    factx.neq1           = neq1;
    factx.Br             = kparams->Br;
    factx.Bc             = kparams->Bc;
    factx.g_br           = kparams->u.hmx.g_br;
    factx.n_kv_blocks    = kparams->n_kv_blocks;
    factx.is_q_fp32      = (q->type == HTP_TYPE_F32);
    factx.is_dst_fp32    = (dst->type == HTP_TYPE_F32);
    factx.emit_qsa_stats = (kparams->flags & HTP_FA_FLAG_QSA_STATS) != 0;
    factx.pipeline       = (kparams->u.hmx.pipeline != 0);
    factx.mask_broadcast = (kparams->u.hmx.mask_broadcast != 0);
    if (mask) {
        factx.src3_div2  = kparams->src3_div2;
        factx.src3_div3  = kparams->src3_div3;
    }

    factx.has_softcap   = (kparams->logit_softcap != 0.0f);
    factx.scale         = (__fp16) kparams->scale;
    factx.max_bias      = kparams->max_bias;
    factx.logit_softcap = 0;
    if (factx.has_softcap) {
        factx.logit_softcap = (__fp16) kparams->logit_softcap;
    }

    factx.n_head_log2 = kparams->n_head_log2;
    factx.m0          = kparams->m0;
    factx.m1          = kparams->m1;

    const uint32_t Br = factx.Br;
    const uint32_t Bc = factx.Bc;
    const uint32_t g_br = factx.g_br;
    const bool pipeline = factx.pipeline;
    const uint32_t n_hvx = factx.n_hvx;
    const uint32_t G = factx.G;

    // Multi-device: prefer head-parallel partitioning (each core owns a disjoint head
    // shard), falling back to Q-block (token) split when heads don't divide evenly.
    const uint32_t n_q_blocks = (neq1 + Br - 1) / Br;
    uint32_t q_start_min  = 0;
    uint32_t q_start_max  = neq1;
    uint32_t kv_head_min  = 0;
    uint32_t kv_head_max  = n_kv_heads;

    if (octx->ctx->mdev.count > 1) {
        const uint32_t mdev_count = octx->ctx->mdev.count;
        const uint32_t mdev_idx   = octx->ctx->mdev.idx;
        const uint32_t dst_e_size = (dst->type == HTP_TYPE_F32) ? sizeof(float) : sizeof(__fp16);
        const bool can_split      = htp_tensor_can_row_partition(dst, dst_e_size);

        if ((kparams->flags & HTP_FA_FLAG_TEAM_SPLIT) && can_split) {
            // KV heads split across teams, Q-blocks split within a team
            uint32_t n_teams, team_size;
            htp_fa_mdev_teams(n_kv_heads, mdev_count, kparams->head_split != 0, &n_teams, &team_size);

            const uint32_t team        = mdev_idx / team_size;
            const uint32_t member      = mdev_idx - team * team_size;
            const uint32_t kv_per_team = n_kv_heads / n_teams;
            kv_head_min = team * kv_per_team;
            kv_head_max = kv_head_min + kv_per_team;

            const uint32_t base  = n_q_blocks / team_size;
            const uint32_t rem   = n_q_blocks - base * team_size;
            const uint32_t b0    = member * base + MIN(member, rem);
            const uint32_t nblk  = base + (member < rem ? 1 : 0);

            if (nblk == 0) {
                return HTP_STATUS_OK;
            }

            q_start_min = b0 * Br;
            q_start_max = MIN((b0 + nblk) * Br, neq1);
        } else if (kparams->head_split && can_split && n_kv_heads >= mdev_count && n_kv_heads % mdev_count == 0) {
            const uint32_t kv_per_core = n_kv_heads / mdev_count;
            kv_head_min = mdev_idx * kv_per_core;
            kv_head_max = kv_head_min + kv_per_core;
        } else {
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(n_q_blocks, can_split ? 1 : 0, mdev_idx, mdev_count, &octx->ctx->mdev.count_div);
            const uint32_t block_start = range.start;
            const uint32_t block_end   = range.start + range.count;

            if (block_start >= block_end) {
                return HTP_STATUS_OK;
            }

            q_start_min = block_start * Br;
            q_start_max = MIN(block_end * Br, neq1);
        }
    }

    // ======== VTCM allocation (GQA-aware) ========
    // K/V row sizes drive the DMA descriptors (not the VTCM layout) and are used
    // throughout the KV loop below. The DMA copies only the real DK/DV columns; the
    // staging rows are padded to hold DK_pad/DV_pad columns (tail zero-filled below)
    // so the HMX interleave/tile logic can operate on 64-aligned head dims.
    const size_t size_k_row        = htp_tensor_get_row_size(k->type, DK);
    const size_t size_v_row        = htp_tensor_get_row_size(v->type, DV);
    const size_t size_k_row_padded = hex_round_up(DK_pad * sizeof(__fp16), 128);
    const size_t size_v_row_padded = hex_round_up(DV_pad * sizeof(__fp16), 128);

    if (qsa_gather) {
        if (size_k_row == 0u || size_v_row == 0u ||
            k->nb[1] < (size_t) n_kv_heads * size_k_row ||
            v->nb[1] < (size_t) n_kv_heads * size_v_row ||
            (size_k_row | k->nb[1] | size_k_row_padded) > DMA_MAX_2D_ROW_SIZE ||
            (size_v_row | v->nb[1] | size_v_row_padded) > DMA_MAX_2D_ROW_SIZE) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        if (qsa_k_blk &&
            (qsa_k_blk->nb[1] < size_k_row || qsa_v_blk->nb[1] < size_v_row ||
             qsa_k_blk->nb[1] > DMA_MAX_2D_ROW_SIZE || qsa_v_blk->nb[1] > DMA_MAX_2D_ROW_SIZE)) {
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    // Build the VTCM layout once (shared with the host estimator) and place every
    // scratch buffer at its computed offset. Padded head dims size the HMX tiles.
    const bool has_mask = (mask != NULL);
    struct hmx_fa_vtcm_layout L;
    hmx_fa_vtcm_layout_build(&L, G, DK_pad, DV_pad, Br, Bc, n_hvx, pipeline, factx.is_q_fp32, has_mask, factx.sinks != NULL, factx.n_heads);

    if (L.total_bytes > ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = ctx->vtcm_base;

    factx.vtcm_q_dma          = VTCM_LAYOUT_PTR(__fp16, base, L.off_q_dma);
    factx.vtcm_q_tiles        = VTCM_LAYOUT_PTR(__fp16, base, L.off_q_tiles);
    factx.vtcm_o_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_o_tiles[0]);
    factx.vtcm_o_tiles[1]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_o_tiles[1]);
    factx.vtcm_k_fp16[0]      = VTCM_LAYOUT_PTR(__fp16, base, L.off_k_fp16[0]);
    factx.vtcm_k_fp16[1]      = VTCM_LAYOUT_PTR(__fp16, base, L.off_k_fp16[1]);
    factx.vtcm_v_fp16[0]      = VTCM_LAYOUT_PTR(__fp16, base, L.off_v_fp16[0]);
    factx.vtcm_v_fp16[1]      = VTCM_LAYOUT_PTR(__fp16, base, L.off_v_fp16[1]);
    factx.vtcm_k_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_k_tiles[0]);
    factx.vtcm_k_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_k_tiles[1], pipeline);
    factx.vtcm_v_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_v_tiles[0]);
    factx.vtcm_v_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_v_tiles[1], pipeline);
    factx.vtcm_s_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_s_tiles[0]);
    factx.vtcm_s_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_s_tiles[1], pipeline);
    factx.vtcm_p_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_p_tiles[0]);
    factx.vtcm_p_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_p_tiles[1], pipeline);
    factx.vtcm_d_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_d_tiles[0]);
    factx.vtcm_d_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_d_tiles[1], pipeline);
    factx.vtcm_d_inv_l        = VTCM_LAYOUT_PTR(__fp16, base, L.off_d_inv_l);
    factx.vtcm_m_vec          = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_m_vec);
    factx.vtcm_l_vec          = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_l_vec);
    factx.vtcm_s_rowmax       = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_s_rowmax);
    factx.vtcm_p_rowsum       = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_p_rowsum);
    factx.vtcm_row_bufs       = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_row_bufs);
    factx.row_buf_stride      = L.row_buf_stride;
    factx.vtcm_hmx_scales_id  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_hmx_scales_id);
    factx.vtcm_hmx_scales_qk  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_hmx_scales_qk);
    factx.vtcm_mask_buf       = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_mask_buf, has_mask);
    factx.mask_buf_row_stride = L.mask_buf_row_stride;
    factx.q_tile_bytes        = L.q_tile_bytes;
    factx.k_tile_bytes        = L.k_tile_bytes;
    factx.o_tile_bytes        = L.o_tile_bytes;
    factx.col_vec_bytes       = L.col_vec_bytes;
    factx.d_tile_bytes        = L.d_tile_bytes;
    factx.vtcm_slopes         = VTCM_LAYOUT_PTR(__fp16, base, L.off_slopes);
    factx.vtcm_sinks          = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_sinks, factx.sinks != NULL);

    const size_t m_line_bytes = L.m_line_bytes;  // used by the mask DMAs in the KV loop

    struct hmx_fa_ddr_spad * ddr = (struct hmx_fa_ddr_spad *) fa_get_ddr_spad(octx, sizeof(struct hmx_fa_ddr_spad) + factx.g_br * sizeof(__fp16));
    if (!ddr) {
        return HTP_STATUS_INTERNAL_ERR;
    }

    factx.ddr_slopes     = ddr->slopes;
    factx.ddr_sfm_rowmax = ddr->sfm_rowmax;
    factx.ddr_sfm_rowsum = ddr->sfm_rowsum;
    factx.m_cache        = &octx->dma_cache_fa[0];
    if (has_mask) {
        dma_cache_fa_init(factx.m_cache, (uint8_t *) factx.vtcm_mask_buf, L.m_buf_slot_bytes, HMX_FA_DMA_CACHE_SIZE);
    }

    // Head-dim padding: the K/V DMA staging buffers and the flat-Q buffer are laid out
    // with padded row strides (size_{k,v,q}_row_padded, covering D_pad columns) but the
    // DMA only writes the real D columns per row. Zero the whole staging buffers once up
    // front so tail lanes [D, D_pad) stay zero for all KV blocks. No-op when already aligned.
    if (DK_pad != DK || DV_pad != DV) {
        const size_t k_buf_bytes = (size_t) factx.Bc * size_k_row_padded;
        const size_t v_buf_bytes = (size_t) factx.Bc * size_v_row_padded;
        hvx_splat_u8_a((char *) factx.vtcm_k_fp16[0], 0, k_buf_bytes);
        hvx_splat_u8_a((char *) factx.vtcm_k_fp16[1], 0, k_buf_bytes);
        hvx_splat_u8_a((char *) factx.vtcm_v_fp16[0], 0, v_buf_bytes);
        hvx_splat_u8_a((char *) factx.vtcm_v_fp16[1], 0, v_buf_bytes);
        // Flat-Q DMA scratch
        if (factx.vtcm_q_dma) {
            const size_t q_dma_bytes = hex_align_up(factx.g_br * DK * (factx.is_q_fp32 ? sizeof(float) : sizeof(__fp16)), 128);
            hvx_splat_u8_a((char *) factx.vtcm_q_dma, 0, q_dma_bytes);
        }
    }

    // ======== Initialize HMX output scales ========
    hmx_init_column_scales(factx.vtcm_hmx_scales_id, Q6_V_vsplat_R(0x3c00)); // 1.0
    {
        union { __fp16 f; uint16_t u; } sc = { .f = factx.scale };
        hmx_init_column_scales(factx.vtcm_hmx_scales_qk, Q6_V_vsplat_R(sc.u));
    }

    // ======== DMA setup ========
    dma_queue * const dma_q = ctx->dma[0];

    if (factx.sinks) {
        dma_queue_push(dma_q, dma_make_data(factx.vtcm_sinks, factx.sinks->data), L.sinks_bytes, 0, factx.sinks->size, 1);
        dma_queue_pop(dma_q);
    }

    const size_t n_row_tiles_g_br = g_br / HMX_FP16_TILE_N_ROWS;
    const size_t n_tiles_per_bc   = Bc / HMX_FP16_TILE_N_COLS;

    const size_t qo_element_size = factx.is_q_fp32 ? sizeof(float) : sizeof(__fp16);

    const bool q_transposed                 = q->nb[1] < q->nb[2];
    const size_t q_src_stride               = q_transposed ? q->nb[2] : q->nb[1];
    const size_t q_row_bytes_untransposed   = factx.G * factx.DK * qo_element_size;
    const size_t q_row_bytes_trans_factor   = factx.DK * qo_element_size;

    // ======== Reusable job descriptors for pipeline ========
    hmx_fa_qk_job_t       qk_job;
    hmx_fa_o_update_job_t ou_job;
    hmx_fa_o_norm_job_t   on_job;

    // Sparse block-4 QSA compaction setup (100% lossless, zero extra VTCM).
    // When compacted masks exceed the 4-slot VTCM mask buffer (e.g. speculative verify
    // M >= 4 with 5..64 chunks), overflow compacted masks into the unused 128B-aligned
    // tail of ctx->ddr_spad_base (stays hot in L2 cache across all KV heads, zero extra DMA).
    const size_t   ddr_used_bytes          = hex_round_up(sizeof(struct hmx_fa_ddr_spad) + (size_t) factx.g_br * sizeof(__fp16), 128);
    __fp16 * const ddr_mask_buf            = (ctx->ddr_spad_size > ddr_used_bytes)
        ? (__fp16 *) ((uint8_t *) ddr + ddr_used_bytes)
        : NULL;
    const size_t   ddr_mask_buf_bytes      = (ctx->ddr_spad_size > ddr_used_bytes)
        ? ((ctx->ddr_spad_size - ddr_used_bytes) & ~(size_t) 127u)
        : 0u;
    // Reuse the full contiguous Group B/C VTCM scratch (k/v/s/p tiles, row scratch, q_dma —
    // all dead between sub-blocks and overwritten before compute) instead of only k_tile_bytes *
    // (pipeline ? 2 : 1), keeping retain_full_mask + batched HVX vgather active past 30K cols.
    const size_t   scan_scratch_bytes      = (L.off_k_fp16[0] > L.off_k_tiles[0])
        ? (L.off_k_fp16[0] - L.off_k_tiles[0])
        : (factx.k_tile_bytes * (factx.pipeline ? 2 : 1));
    const size_t   mask_buf_total_bytes    = L.m_buf_slot_bytes * HMX_FA_DMA_CACHE_SIZE;
    const uint32_t dma_cap                 = dma_queue_capacity(dma_q);
    const uint32_t sparse_max_runs_per_chk = (dma_cap > 16u)
        ? (uint32_t) FA_SPARSE_MAX_RUNS_PER_CHK
        : 0u;
    const bool can_sparse_compact =
        mask != NULL && factx.mask_broadcast && factx.pipeline &&
        factx.max_bias == 0.0f && !factx.has_softcap &&
        nek1 >= 2560u && factx.n_kv_blocks >= 3u &&
        sparse_max_runs_per_chk >= 8u &&
        (size_k_row | k->nb[1] | size_k_row_padded) <= DMA_MAX_2D_ROW_SIZE &&
        (size_v_row | v->nb[1] | size_v_row_padded) <= DMA_MAX_2D_ROW_SIZE;
    bool mask_buf_dirty = false;

    // ======== Main loop ========
    for (uint32_t ib3 = 0; ib3 < neq3; ++ib3) {
        const uint32_t im3 = mask ? fastmodulo(ib3, mask->ne[3], &factx.src3_div3) : 0;
        for (uint32_t q_macro = q_start_min; q_macro < q_start_max; q_macro += Br) {
            const uint32_t macro_n_rows_q = hex_smin(Br, neq1 - q_macro);
            // Sub-split wide prefill macro-blocks into <= 128/G tokens (16 tokens for G=8) so QSA
            // sparsity stays low (<25% at 32K, <8% at 128K). Decode & small-batch verify
            // (n_sub == 1, <= 16 tokens for G=8) incur zero K/V amplification and activate from
            // nek1 >= 2560; wide prefill (n_sub > 1) activates only at >= 24K with a tight active
            // budget so 4K-23K dense/moderate-sparsity prefill stays 100% regression-free.
            const uint32_t target_sub_br     = hex_smin(macro_n_rows_q, hex_smax(4u, 128u / G));
            const uint32_t n_sub             = (macro_n_rows_q + target_sub_br - 1u) / target_sub_br;
            // For sub-split wide prefill (n_sub > 1), keep n_sub * budget_pct <= ~84% so sparse
            // sub-blocks strictly beat a single merged dense macro-block (zero KV amplification).
            const uint32_t budget_pct        = (n_sub <= 1u) ? 75u : ((n_sub == 2u) ? 40u : ((n_sub == 3u) ? 28u : 20u));
            // Decode/verify gap bridging (100% lossless; bridged -inf mask entries stay -inf):
            // - < 6K: 0 so 2048-token QSA masks (~50%-67% active) never bloat past the 75% sparse budget.
            // - >= 6K: bridge 1 inactive block-4 (4 tokens) to cut LPDDR5X scatter-DMA descriptors
            //   by ~34%-51% (avoiding tiny ~1 KiB 2D-DMA fragmentation on real silicon) while keeping
            //   row bloat modest (~1.23x vs ~1.49x for gap_bridge=2) and masks inside VTCM.
            const uint32_t gap_bridge_blk4   = (n_sub <= 1u)
                ? ((nek1 < 6144u) ? 0u : FA_SPARSE_GAP_BRIDGE_BLK4)
                : FA_SPARSE_GAP_BRIDGE_BLK4;
            const uint32_t max_active_budget = (uint32_t) (((uint64_t) nek1 * budget_pct) / 100u);
            const bool     try_sparse_macro  = can_sparse_compact && (n_sub == 1u || nek1 >= 24576u);

            for (uint32_t q_start = q_macro; q_start < q_macro + macro_n_rows_q; ) {
                uint32_t n_rows_q        = (q_macro + macro_n_rows_q) - q_start;
                if (qsa_gather) {
                    const uint32_t sub_rows_q       = hex_smin(target_sub_br, n_rows_q);
                    size_t         chunk_mask_elems = 0;
                    __fp16 *       sparse_mask_base = NULL;
                    uint32_t       n_chunks         = 0u;
                    const uint32_t max_gather_rows  = (uint32_t) (sizeof(ddr->sparse_runs) / (sizeof(uint32_t)));
                    const int      grc              = fa_build_qsa_gather_plan(
                        dma_q, qsa_cells, mask, q_start, sub_rows_q, im3,
                        qsa_N_pre, qsa_B_tail, k->ne[1], Bc,
                        factx.vtcm_k_tiles[0], scan_scratch_bytes,
                        factx.vtcm_mask_buf, mask_buf_total_bytes,
                        ddr_mask_buf, ddr_mask_buf_bytes,
                        factx.mask_buf_row_stride,
                        (uint32_t *) ddr->sparse_runs, max_gather_rows,
                        ddr->sparse_chunk_run_begin, ddr->sparse_chunk_kv_rows,
                        &chunk_mask_elems, &sparse_mask_base, &n_chunks);
                    if (grc != HTP_STATUS_OK) {
                        return grc;
                    }
                    if (n_chunks == 0u) {
                        const size_t n_rows_g    = sub_rows_q * G;
                        const size_t g_br_actual = hex_align_up(n_rows_g, HMX_FP16_TILE_N_ROWS);
                        const size_t n_row_tiles = g_br_actual / HMX_FP16_TILE_N_ROWS;
                        const size_t o_bytes     = n_row_tiles * (DV_pad / HMX_FP16_TILE_N_COLS) *
                                                   HMX_FP16_TILE_N_ELMS * sizeof(__fp16);
                        memset(factx.vtcm_o_tiles[0], 0, o_bytes);
                        for (uint32_t kv_head = kv_head_min; kv_head < kv_head_max; ++kv_head) {
                            if (factx.emit_qsa_stats && factx.sinks) {
                                const HVX_Vector v_zero = Q6_V_vzero();
                                const HVX_Vector v_mneg = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL);
                                for (size_t i = 0; i < n_row_tiles; ++i) {
                                    factx.vtcm_l_vec[i] = v_zero;
                                    factx.vtcm_m_vec[i] = v_mneg;
                                }
                                fa_emit_qsa_stats_hmx(&factx, n_row_tiles, kv_head, q_start, n_rows_g);
                            }
                            fa_phase_o_store(&factx, dst, factx.vtcm_o_tiles[0], q_start, kv_head, ib3, n_rows_g);
                        }
                        q_start += sub_rows_q;
                        continue;
                    }
                    if (n_chunks > 1u && !factx.pipeline) {
                        return HTP_STATUS_INVAL_PARAMS;
                    }
                    if (sparse_mask_base == factx.vtcm_mask_buf) {
                        mask_buf_dirty = true;
                    }
                    fa_hmx_run_qsa_gather_subblock(
                        &factx, ddr, dma_q, q, k, v, qsa_k_blk, qsa_v_blk, mask, dst,
                        ib3, q_start, sub_rows_q, kv_head_min, kv_head_max,
                        n_chunks, chunk_mask_elems, sparse_mask_base,
                        size_k_row, size_k_row_padded, size_v_row, size_v_row_padded,
                        q_transposed, q_src_stride, q_row_bytes_untransposed, q_row_bytes_trans_factor);
                    q_start += sub_rows_q;
                    continue;
                }
                bool     dense_scanned   = false;
                uint32_t n_active_blocks = factx.n_kv_blocks;
                if (try_sparse_macro) {
                    const uint32_t sub_rows_q       = hex_smin(target_sub_br, n_rows_q);
                    const bool     same_q_span      = (sub_rows_q == n_rows_q);
                    size_t         chunk_mask_elems = 0;
                    __fp16 *       sparse_mask_base = NULL;
                    const uint32_t n_chunks         = fa_scan_compact_sparse_runs(
                        ctx->hvx_queue, n_hvx, dma_q, mask, q_start, sub_rows_q, im3, nek1, Bc,
                        sparse_max_runs_per_chk, max_active_budget, gap_bridge_blk4,
                        factx.vtcm_k_tiles[0], scan_scratch_bytes,
                        factx.vtcm_mask_buf, mask_buf_total_bytes,
                        ddr_mask_buf, ddr_mask_buf_bytes,
                        factx.mask_buf_row_stride,
                        ddr->sparse_runs, ddr->sparse_chunk_run_begin, ddr->sparse_chunk_kv_rows,
                        &chunk_mask_elems, &sparse_mask_base,
                        same_q_span ? factx.n_kv_blocks : 0u,
                        same_q_span ? ddr->active_blocks : NULL,
                        same_q_span ? ddr->block_all_zero : NULL,
                        same_q_span ? &n_active_blocks : NULL,
                        same_q_span ? &dense_scanned : NULL);
                    if (n_chunks > 0u) {
                        if (sparse_mask_base == factx.vtcm_mask_buf) {
                            mask_buf_dirty = true;
                        }
                        fa_hmx_run_sparse_subblock(
                            &factx, ddr, dma_q, q, k, v, mask, dst, kparams,
                            ib3, q_start, sub_rows_q, kv_head_min, kv_head_max,
                            n_chunks, chunk_mask_elems, sparse_mask_base,
                            size_k_row, size_k_row_padded, size_v_row, size_v_row_padded,
                            q_transposed, q_src_stride, q_row_bytes_untransposed, q_row_bytes_trans_factor);
                        q_start += sub_rows_q;
                        continue;
                    }
                    // On bailout, keep n_rows_q = remaining macro-block rows so dense runs ONCE
                    // instead of scanning all KV separately per sub-block.
                }

                if (mask_buf_dirty) {
                    dma_cache_fa_init(factx.m_cache, (uint8_t *) factx.vtcm_mask_buf, L.m_buf_slot_bytes, HMX_FA_DMA_CACHE_SIZE);
                    mask_buf_dirty = false;
                }

                const size_t n_rows_g    = n_rows_q * G;
                const size_t g_br_actual = hex_align_up(n_rows_g, HMX_FP16_TILE_N_ROWS);
                const size_t n_row_tiles = g_br_actual / HMX_FP16_TILE_N_ROWS;

                uint16_t * active_blocks      = ddr->active_blocks;
                const uint32_t * block_all_zero = NULL;
                if (dense_scanned) {
                    block_all_zero = ddr->block_all_zero;
                } else if (mask && factx.mask_broadcast && factx.n_kv_blocks > 1) {
                    n_active_blocks = fa_scan_active_blocks(
                        dma_q, mask, q_start, n_rows_q, 0, im3, nek1, Bc,
                        factx.n_kv_blocks, factx.vtcm_k_tiles[0], scan_scratch_bytes,
                        active_blocks, ddr->block_all_zero);
                    block_all_zero = ddr->block_all_zero;
                } else {
                    #pragma clang loop vectorize(disable)
                    for (uint32_t b = 0; b < factx.n_kv_blocks; ++b) {
                        active_blocks[b] = (uint16_t) b;
                    }
                }
            const uint32_t b0       = (n_active_blocks > 0) ? active_blocks[0] : 0;
            const uint32_t b0_start = b0 * Bc;
            const uint32_t b0_rows  = hex_smin(Bc, nek1 - b0_start);
            const bool     b0_mask  = (mask != NULL) && !fa_block_is_all_zero(block_all_zero, b0);

            for (uint32_t kv_head = kv_head_min; kv_head < kv_head_max; ++kv_head) {
                const uint32_t ik2 = kv_head;
                const uint32_t ik3 = fastdiv(ib3, &kparams->broadcast_rk3);
                const uint32_t iv2 = kv_head;
                const uint32_t iv3 = fastdiv(ib3, &kparams->broadcast_rv3);

                // 1. Push Q and KV DMAs for the first kv_head of this q_start block.
                // Subsequent kv_head iterations are enqueued early at the end of the previous iteration.
                if (kv_head == kv_head_min) {
                    const dma_addr_t q_ptr = q->data + q_start * q->nb[1] +
                                            (kv_head * factx.G) * q->nb[2] + ib3 * q->nb[3];
                    const size_t q_row_bytes = q_transposed ? n_rows_q * q_row_bytes_trans_factor : q_row_bytes_untransposed;
                    const size_t n_rows      = q_transposed ? factx.G : n_rows_q;
                    dma_queue_push(dma_q, dma_make_data(factx.vtcm_q_dma, q_ptr), q_row_bytes, hex_smax(q_src_stride, q_row_bytes), q_row_bytes, n_rows);

                    if (n_active_blocks > 0) {
                        const dma_addr_t k_src = k->data + (dma_addr_t) b0_start * k->nb[1] + (dma_addr_t) ik2 * k->nb[2] + (dma_addr_t) ik3 * k->nb[3];
                        dma_queue_push(dma_q, dma_make_data(factx.vtcm_k_fp16[0], k_src), size_k_row_padded, k->nb[1], size_k_row, b0_rows);

                        const dma_addr_t v_src = v->data + (dma_addr_t) b0_start * v->nb[1] + (dma_addr_t) iv2 * v->nb[2] + (dma_addr_t) iv3 * v->nb[3];
                        dma_queue_push(dma_q, dma_make_data(factx.vtcm_v_fp16[0], v_src), size_v_row_padded, v->nb[1], size_v_row, b0_rows);

                        if (factx.pipeline && b0_mask) {
                            if (__builtin_expect(factx.mask_broadcast, true)) {
                                const dma_addr_t ms_src = mask->data + (dma_addr_t) q_start * mask->nb[1] + (dma_addr_t) im3 * mask->nb[3] + (dma_addr_t) b0_start * sizeof(__fp16);
                                dma_cache_fa_push(dma_q, factx.m_cache, ms_src, m_line_bytes, mask->nb[1], b0_rows * sizeof(__fp16), n_rows_q);
                            } else {
                                fa_push_mask_dma_gqa(dma_q, mask, q_start, im3, b0_start, kv_head, G, m_line_bytes, b0_rows, n_rows_q, &factx);
                            }
                        }
                    }
                }

                // 2. Pop Q DMA (blocks until Q is loaded)
                dma_queue_pop(dma_q);

                // ---- Load Q block & Initialize per-block state ----
                fa_phase_q_load(&factx, q, q_start, kv_head, ib3, n_rows_g, n_rows_q);

                __fp16 * o_tile_prev = factx.vtcm_o_tiles[0];
                __fp16 * o_tile_curr = factx.vtcm_o_tiles[1];

                // ---- KV block loop with DMA double-buffering ----
                size_t buf_idx = 0;

                htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) q_start);
                fa_compute_slopes(&factx, kv_head, n_rows_g);
                htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) q_start);

                const size_t k_src_stride = size_k_row_padded / sizeof(__fp16);
                const size_t v_src_stride = size_v_row_padded / sizeof(__fp16);

                hmx_queue_t hmx_q = ctx->hmx_queue;

                if (factx.pipeline) {
                    // Double-buffered job structs because HMX queue runs asynchronously
                    hmx_fa_qk_job_t qk_job[2];
                    hmx_fa_o_update_job_t ou_job[2];

                    // Prefetch second active block early if there are multiple active blocks
                    if (n_active_blocks > 1) {
                        const uint32_t b1 = active_blocks[1];
                        const struct htp_tensor * b1_mask_t = (mask && !fa_block_is_all_zero(block_all_zero, b1)) ? mask : NULL;
                        fa_prefetch_block(dma_q, k, v, b1_mask_t, b1, Bc, size_k_row_padded, size_k_row, size_v_row_padded, size_v_row,
                                          ik2, ik3, iv2, iv3, q_start, im3, kv_head, G, m_line_bytes, n_rows_q, nek1, 1, &factx);
                    }

                    // Prep and start QK-dot(0)
                    void * curr_k0 = (void *) dma_queue_pop(dma_q).dst;
                    fa_phase_k_interleave(&factx, b0_rows, k_src_stride, curr_k0, b0_start, 0);

                    qk_job[0].q_tiles        = factx.vtcm_q_tiles;
                    qk_job[0].k_tiles        = factx.vtcm_k_tiles[0];
                    qk_job[0].s_tiles        = factx.vtcm_s_tiles[0];
                    qk_job[0].n_row_tiles    = n_row_tiles;
                    qk_job[0].n_col_tiles    = hmx_ceil_div(b0_rows, HMX_FP16_TILE_N_COLS);
                    qk_job[0].n_dot_tiles    = DK_pad / 32;
                    qk_job[0].n_tiles_per_bc = n_tiles_per_bc;
                    qk_job[0].hmx_scales     = factx.vtcm_hmx_scales_qk;
                    hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job[0]));

                    for (uint32_t step = 0; step < n_active_blocks; ++step) {
                        const uint32_t kv_blk       = active_blocks[step];
                        const uint32_t kv_start     = kv_blk * Bc;
                        const uint32_t kv_rows      = hex_smin(Bc, nek1 - kv_start);
                        const size_t   n_col_tiles  = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
                        const bool     blk_all_zero = fa_block_is_all_zero(block_all_zero, kv_blk);

                        // ---- 1. Pop and run V-prep for current block ----
                        void * curr_v = (void *) dma_queue_pop(dma_q).dst;
                        fa_phase_v_interleave(&factx, kv_rows, v_src_stride, curr_v, factx.vtcm_v_tiles[buf_idx], n_tiles_per_bc, kv_start);

                        // ---- 2. Pop and run mask-prep for current block ----
                        __fp16 * current_mask_vtcm = NULL;
                        if (mask && !blk_all_zero) {
                            if (__builtin_expect(factx.mask_broadcast, true)) {
                                current_mask_vtcm = (__fp16 *) dma_queue_pop(dma_q).dst;
                            } else {
                                fa_pop_mask_dma_gqa(dma_q, G);
                                current_mask_vtcm = factx.vtcm_mask_buf;
                            }
                        }

                        // ---- 3. Start HMX O update for step - 1 (reads P[1 - buf_idx], V[1 - buf_idx], D) ----
                        // O update relies on the previous block's P and V tiles.
                        // O update MUST be pushed before the next block's QK-dot: hmx_queue_pop() retires the
                        // oldest descriptor, so push order alone decides which pop waits for which job.
                        // If OU went in after QK(i+1), the pop below would retire QK(i+1) and leave
                        // OU(i-1) in flight into the next iteration, where V-prep overwrites V[prev_buf].
                        if (step > 0) {
                            const uint32_t prev_blk      = active_blocks[step - 1];
                            const size_t prev_buf        = 1 - buf_idx;
                            ou_job[prev_buf].o_curr      = o_tile_curr;
                            ou_job[prev_buf].o_prev      = o_tile_prev;
                            ou_job[prev_buf].p_tiles     = factx.vtcm_p_tiles[prev_buf];
                            ou_job[prev_buf].v_tiles     = factx.vtcm_v_tiles[prev_buf];
                            ou_job[prev_buf].d_tiles     = factx.vtcm_d_tiles[prev_buf];
                            ou_job[prev_buf].hmx_scales  = factx.vtcm_hmx_scales_id;
                            ou_job[prev_buf].n_row_tiles = n_row_tiles;
                            ou_job[prev_buf].n_col_tiles =
                                hmx_ceil_div(hex_smin(Bc, nek1 - prev_blk * Bc), HMX_FP16_TILE_N_COLS);
                            ou_job[prev_buf].n_row_tiles_g_br = n_row_tiles_g_br;
                            ou_job[prev_buf].n_tiles_per_bc   = n_tiles_per_bc;
                            ou_job[prev_buf].DV               = DV_pad;
                            hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job[prev_buf]));
                        }

                        // ---- 4. Pop and run K-prep for next active block & push next QK-dot ----
                        if (step + 1 < n_active_blocks) {
                            const uint32_t next_blk   = active_blocks[step + 1];
                            const uint32_t next_start = next_blk * Bc;
                            const uint32_t next_rows  = hex_smin(Bc, nek1 - next_start);
                            const size_t   next_buf   = 1 - buf_idx;

                            void * next_k = (void *) dma_queue_pop(dma_q).dst;
                            fa_phase_k_interleave(&factx, next_rows, k_src_stride, next_k, next_start, next_buf);

                            qk_job[next_buf].q_tiles        = factx.vtcm_q_tiles;
                            qk_job[next_buf].k_tiles        = factx.vtcm_k_tiles[next_buf];
                            qk_job[next_buf].s_tiles        = factx.vtcm_s_tiles[next_buf];
                            qk_job[next_buf].n_row_tiles    = n_row_tiles;
                            qk_job[next_buf].n_col_tiles    = hmx_ceil_div(next_rows, HMX_FP16_TILE_N_COLS);
                            qk_job[next_buf].n_dot_tiles    = DK_pad / 32;
                            qk_job[next_buf].n_tiles_per_bc = n_tiles_per_bc;
                            qk_job[next_buf].hmx_scales     = factx.vtcm_hmx_scales_qk;
                            hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job[next_buf]));
                        }

                        // ---- 5. Wait for current block's QK-dot to finish ----
                        hmx_queue_pop(hmx_q);

                        // ---- 6. Phase 2: softmax + build_D ----
                        fa_softmax_args_t sargs;
                        memset(&sargs, 0, sizeof(sargs));
                        sargs.factx                = &factx;
                        sargs.buf_idx              = buf_idx;
                        sargs.kv_rows              = kv_rows;
                        sargs.n_rows_g             = n_rows_g;
                        sargs.n_col_tiles          = n_col_tiles;
                        sargs.n_tiles_per_bc       = n_tiles_per_bc;
                        sargs.n_row_tiles          = n_row_tiles;
                        sargs.n_row_tiles_g_br     = n_row_tiles_g_br;
                        sargs.Bc                   = Bc;
                        sargs.G                    = G;
                        sargs.kv_head              = kv_head;
                        sargs.kv_start             = kv_start;
                        sargs.q_start              = q_start;
                        sargs.ib3                  = ib3;
                        sargs.has_alibi            = (factx.max_bias != 0.0f) && !blk_all_zero;
                        sargs.mask                 = blk_all_zero ? NULL : mask;
                        sargs.mask_vtcm            = current_mask_vtcm;
                        sargs.mask_vtcm_row_stride = factx.mask_buf_row_stride;
                        sargs.slopes               = factx.vtcm_slopes;

                        // Run Softmax on HVX (blocking call)
                        fa_phase_softmax_and_build_d(&factx, &sargs, n_row_tiles, n_row_tiles_g_br);

                        // Wait for HMX O update for step - 1 to finish
                        if (step > 0) {
                            hmx_queue_pop(hmx_q);
                            hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                        }

                        // Prefetch block step + 2
                        if (step + 2 < n_active_blocks) {
                            const uint32_t b2 = active_blocks[step + 2];
                            const struct htp_tensor * b2_mask_t = (mask && !fa_block_is_all_zero(block_all_zero, b2)) ? mask : NULL;
                            fa_prefetch_block(dma_q, k, v, b2_mask_t, b2, Bc, size_k_row_padded, size_k_row, size_v_row_padded, size_v_row,
                                              ik2, ik3, iv2, iv3, q_start, im3, kv_head, G, m_line_bytes, n_rows_q, nek1, buf_idx, &factx);
                        }

                        buf_idx = 1 - buf_idx;
                    }

                    // Epilogue
                    if (n_active_blocks > 0) {
                        const uint32_t last_blk = active_blocks[n_active_blocks - 1];
                        const size_t last_cols  = hmx_ceil_div(hex_smin(Bc, nek1 - last_blk * Bc), HMX_FP16_TILE_N_COLS);
                        ou_job[0].o_curr           = o_tile_curr;
                        ou_job[0].o_prev           = o_tile_prev;
                        ou_job[0].p_tiles          = factx.vtcm_p_tiles[1 - buf_idx];
                        ou_job[0].v_tiles          = factx.vtcm_v_tiles[1 - buf_idx];
                        ou_job[0].d_tiles          = factx.vtcm_d_tiles[1 - buf_idx];
                        ou_job[0].hmx_scales       = factx.vtcm_hmx_scales_id;
                        ou_job[0].n_row_tiles      = n_row_tiles;
                        ou_job[0].n_col_tiles      = last_cols;
                        ou_job[0].n_row_tiles_g_br = n_row_tiles_g_br;
                        ou_job[0].n_tiles_per_bc   = n_tiles_per_bc;
                        ou_job[0].DV               = DV_pad;
                        hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job[0]));

                        // Overlapped: run HVX build diag inv L while HMX is busy executing the update
                        htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
                        fa_build_d_diag_inv_l(&factx, n_row_tiles, n_row_tiles_g_br, kv_head, q_start, n_rows_g);
                        htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
                        hmx_queue_pop(hmx_q);

                        hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                    }

                } else {
                    // Fallback path
                    for (uint32_t step = 0; step < n_active_blocks; ++step) {
                        const uint32_t kv_blk       = active_blocks[step];
                        const uint32_t kv_start     = kv_blk * Bc;
                        const uint32_t kv_rows      = hex_smin(Bc, nek1 - kv_start);
                        const size_t   n_col_tiles  = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
                        const bool     blk_all_zero = fa_block_is_all_zero(block_all_zero, kv_blk);

                        if (mask && !blk_all_zero) {
                            if (__builtin_expect(factx.mask_broadcast, true)) {
                                const dma_addr_t ms_src = mask->data + (dma_addr_t) q_start * mask->nb[1] + (dma_addr_t) im3 * mask->nb[3] + (dma_addr_t) kv_start * sizeof(__fp16);
                                dma_cache_fa_push(dma_q, factx.m_cache, ms_src, m_line_bytes, mask->nb[1], kv_rows * sizeof(__fp16), n_rows_q);
                            } else {
                                fa_push_mask_dma_gqa(dma_q, mask, q_start, im3, kv_start, kv_head, G, m_line_bytes, kv_rows, n_rows_q, &factx);
                            }
                        }

                        if (step + 1 < n_active_blocks) {
                            const uint32_t  prefetch_blk   = active_blocks[step + 1];
                            const uint32_t  prefetch_start = prefetch_blk * Bc;
                            const uint32_t  prefetch_rows  = hex_smin(Bc, nek1 - prefetch_start);
                            const size_t    prefetch_buf   = 1 - buf_idx;
                            const dma_addr_t k_prefetch_src = k->data + (dma_addr_t) prefetch_start * k->nb[1] + (dma_addr_t) ik2 * k->nb[2] + (dma_addr_t) ik3 * k->nb[3];
                            dma_queue_push(dma_q, dma_make_data(factx.vtcm_k_fp16[prefetch_buf], k_prefetch_src), size_k_row_padded, k->nb[1], size_k_row, prefetch_rows);
                            const dma_addr_t v_prefetch_src = v->data + (dma_addr_t) prefetch_start * v->nb[1] + (dma_addr_t) iv2 * v->nb[2] + (dma_addr_t) iv3 * v->nb[3];
                            dma_queue_push(dma_q, dma_make_data(factx.vtcm_v_fp16[prefetch_buf], v_prefetch_src), size_v_row_padded, v->nb[1], size_v_row, prefetch_rows);
                        }

                        // Wait for current K DMA and interleave
                        void * curr_k = (void *) dma_queue_pop(dma_q).dst;
                        fa_phase_k_interleave(&factx, kv_rows, k_src_stride, curr_k, kv_start, 0);

                        {
                            qk_job.q_tiles        = factx.vtcm_q_tiles;
                            qk_job.k_tiles        = factx.vtcm_k_tiles[0];
                            qk_job.s_tiles        = factx.vtcm_s_tiles[0];
                            qk_job.n_row_tiles    = n_row_tiles;
                            qk_job.n_col_tiles    = n_col_tiles;
                            qk_job.n_dot_tiles    = (size_t) (DK_pad / 32);
                            qk_job.n_tiles_per_bc = n_tiles_per_bc;
                            qk_job.hmx_scales     = factx.vtcm_hmx_scales_qk;

                            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job));
                            hmx_queue_pop(ctx->hmx_queue);
                        }

                        // Wait for current V DMA and interleave
                        void * curr_v = (void *) dma_queue_pop(dma_q).dst;
                        fa_phase_v_interleave(&factx, kv_rows, v_src_stride, curr_v, factx.vtcm_v_tiles[0], n_tiles_per_bc, kv_start);

                        // ---- Phase 3: softmax + build_D ----
                        __fp16 * current_mask_vtcm = NULL;
                        if (mask && !blk_all_zero) {
                            if (__builtin_expect(factx.mask_broadcast, true)) {
                                current_mask_vtcm = (__fp16 *) dma_queue_pop(dma_q).dst;
                            } else {
                                fa_pop_mask_dma_gqa(dma_q, G);
                                current_mask_vtcm = factx.vtcm_mask_buf;
                            }
                        }

                        fa_softmax_args_t sargs;
                        memset(&sargs, 0, sizeof(sargs));
                        sargs.factx                = &factx;
                        sargs.kv_rows              = kv_rows;
                        sargs.n_rows_g             = n_rows_g;
                        sargs.n_col_tiles          = n_col_tiles;
                        sargs.n_tiles_per_bc       = n_tiles_per_bc;
                        sargs.n_row_tiles          = n_row_tiles;
                        sargs.n_row_tiles_g_br     = n_row_tiles_g_br;
                        sargs.Bc                   = Bc;
                        sargs.G                    = G;
                        sargs.kv_head              = kv_head;
                        sargs.kv_start             = kv_start;
                        sargs.q_start              = q_start;
                        sargs.ib3                  = ib3;
                        sargs.has_alibi            = (factx.max_bias != 0.0f) && !blk_all_zero;
                        sargs.mask                 = blk_all_zero ? NULL : mask;
                        sargs.mask_vtcm            = current_mask_vtcm;
                        sargs.mask_vtcm_row_stride = factx.mask_buf_row_stride;
                        sargs.slopes               = factx.vtcm_slopes;
                        fa_phase_softmax_and_build_d(&factx, &sargs, n_row_tiles, n_row_tiles_g_br);

                        {
                            ou_job.o_curr           = o_tile_curr;
                            ou_job.o_prev           = o_tile_prev;
                            ou_job.p_tiles          = factx.vtcm_p_tiles[0];
                            ou_job.v_tiles          = factx.vtcm_v_tiles[0];
                            ou_job.d_tiles          = factx.vtcm_d_tiles[0];
                            ou_job.hmx_scales       = factx.vtcm_hmx_scales_id;
                            ou_job.n_row_tiles      = n_row_tiles;
                            ou_job.n_col_tiles      = n_col_tiles;
                            ou_job.n_row_tiles_g_br = n_row_tiles_g_br;
                            ou_job.n_tiles_per_bc   = n_tiles_per_bc;
                            ou_job.DV               = DV_pad;

                            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job));
                            if (step + 1 == n_active_blocks) {
                                // Overlapped: run HVX build diag inv L while HMX is busy executing the update
                                htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
                                fa_build_d_diag_inv_l(&factx, n_row_tiles, n_row_tiles_g_br, kv_head, q_start, n_rows_g);
                                htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
                            }
                            hmx_queue_pop(ctx->hmx_queue);

                            hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                        }

                        buf_idx = 1 - buf_idx;
                    }
                }

                // All-masked / empty-KV fallback: fa_build_d_diag_inv_l did not run, so emit
                // all-masked QSA stats (w_kv=1e-6, p_sink=1-1e-6) explicitly so dsts[1] is never stale.
                if (n_active_blocks == 0 && factx.emit_qsa_stats && factx.sinks) {
                    const HVX_Vector v_zero = Q6_V_vzero();
                    const HVX_Vector v_mneg = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL);
                    for (size_t i = 0; i < n_row_tiles; ++i) {
                        factx.vtcm_l_vec[i] = v_zero;
                        factx.vtcm_m_vec[i] = v_mneg;
                    }
                    fa_emit_qsa_stats_hmx(&factx, n_row_tiles, kv_head, q_start, n_rows_g);
                }

                // Enqueue DMAs for the next kv_head early so they overlap with O-PROC
                const uint32_t next_kv_head = kv_head + 1;
                const bool has_next = (next_kv_head < kv_head_max);

                if (has_next) {
                    const dma_addr_t next_q_ptr = q->data + q_start * q->nb[1] + (next_kv_head * factx.G) * q->nb[2] + ib3 * q->nb[3];
                    const size_t next_q_row_bytes = q_transposed ? n_rows_q * q_row_bytes_trans_factor : q_row_bytes_untransposed;
                    const size_t next_n_rows      = q_transposed ? factx.G : n_rows_q;
                    dma_queue_push(dma_q, dma_make_data(factx.vtcm_q_dma, next_q_ptr), next_q_row_bytes, hex_smax(q_src_stride, next_q_row_bytes), next_q_row_bytes, next_n_rows);

                    if (n_active_blocks > 0) {
                        const uint32_t next_ik2 = next_kv_head;
                        const uint32_t next_iv2 = next_kv_head;

                        const dma_addr_t next_k_src = k->data + (dma_addr_t) b0_start * k->nb[1] + (dma_addr_t) next_ik2 * k->nb[2] + (dma_addr_t) ik3 * k->nb[3];
                        dma_queue_push(dma_q, dma_make_data(factx.vtcm_k_fp16[0], next_k_src), size_k_row_padded, k->nb[1], size_k_row, b0_rows);

                        const dma_addr_t next_v_src = v->data + (dma_addr_t) b0_start * v->nb[1] + (dma_addr_t) next_iv2 * v->nb[2] + (dma_addr_t) iv3 * v->nb[3];
                        dma_queue_push(dma_q, dma_make_data(factx.vtcm_v_fp16[0], next_v_src), size_v_row_padded, v->nb[1], size_v_row, b0_rows);

                        if (factx.pipeline && b0_mask) {
                            if (__builtin_expect(factx.mask_broadcast, true)) {
                                const dma_addr_t ms_src = mask->data + (dma_addr_t) q_start * mask->nb[1] + (dma_addr_t) im3 * mask->nb[3] + (dma_addr_t) b0_start * sizeof(__fp16);
                                dma_cache_fa_push(dma_q, factx.m_cache, ms_src, m_line_bytes, mask->nb[1], b0_rows * sizeof(__fp16), n_rows_q);
                            } else {
                                fa_push_mask_dma_gqa(dma_q, mask, q_start, im3, b0_start, next_kv_head, G, m_line_bytes, b0_rows, n_rows_q, &factx);
                            }
                        }
                    }
                }

                // ---- Final normalization ----
                {
                    on_job.o_curr           = o_tile_curr;
                    on_job.o_prev           = o_tile_prev;
                    on_job.d_tiles          = factx.vtcm_d_inv_l;
                    on_job.hmx_scales       = factx.vtcm_hmx_scales_id;
                    on_job.n_row_tiles      = n_row_tiles;
                    on_job.n_row_tiles_g_br = n_row_tiles_g_br;
                    on_job.DV               = DV_pad;
                    hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_o_norm_worker, &on_job));
                    hmx_queue_pop(ctx->hmx_queue);
                }

                // ---- Store O block ----
                fa_phase_o_store(&factx, dst, o_tile_curr, q_start, kv_head, ib3, n_rows_g);
            }
            q_start += n_rows_q;
            }
        }
    }

    return HTP_STATUS_OK;
}

int op_flash_attn_ext(struct htp_ops_context * octx) {
    const struct htp_tensor * q    = octx->src[0];
    const struct htp_tensor * k    = octx->src[1];
    const struct htp_tensor * v    = octx->src[2];
    const struct htp_tensor * mask = octx->src[3];
    const struct htp_tensor * dst  = octx->dst;

    // Check support
    if ((q->type != HTP_TYPE_F16 && q->type != HTP_TYPE_F32) ||
        (k->type != HTP_TYPE_F16 && k->type != HTP_TYPE_Q8_0 && k->type != HTP_TYPE_Q4_0 &&
         k->type != HTP_TYPE_TQ4_0 && k->type != HTP_TYPE_TQ3_0) ||
        (v->type != HTP_TYPE_F16 && v->type != HTP_TYPE_Q8_0 && v->type != HTP_TYPE_Q4_0 &&
         v->type != HTP_TYPE_TQ4_0 && v->type != HTP_TYPE_TQ3_0)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (((k->type == HTP_TYPE_Q8_0 || k->type == HTP_TYPE_Q4_0) && (k->ne[0] & 31u) != 0u) ||
        ((v->type == HTP_TYPE_Q8_0 || v->type == HTP_TYPE_Q4_0) && (v->ne[0] & 31u) != 0u) ||
        ((k->type == HTP_TYPE_TQ4_0 || k->type == HTP_TYPE_TQ3_0) && (k->ne[0] < 128u || (k->ne[0] & 127u) != 0u)) ||
        ((v->type == HTP_TYPE_TQ4_0 || v->type == HTP_TYPE_TQ3_0) && (v->ne[0] < 128u || (v->ne[0] & 127u) != 0u))) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (htp_tensor_is_extended(dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_fa_kernel_params * kparams = (const struct htp_fa_kernel_params *) octx->kernel_params;

    if (kparams->kernel_type == HTP_FA_KERNEL_UNSUPPORTED || kparams->n_kv_blocks > FA_MAX_KV_BLOCKS) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if ((kparams->flags & HTP_FA_FLAG_QSA_STATS) != 0) {
#ifdef HTP_OPS_CONTEXT_HAS_DSTS
        const struct htp_tensor * dst_stats = octx->dsts[1];
#else
        const struct htp_tensor * dst_stats = NULL;
#endif
        if (!dst_stats || !octx->src[4] || dst_stats->type != HTP_TYPE_F32 ||
            htp_tensor_is_extended(dst_stats) || q->ne[3] != 1 ||
            dst_stats->ne[0] != 2 * q->ne[2] || dst_stats->ne[1] != q->ne[1] ||
            dst_stats->ne[2] != 1 || dst_stats->ne[3] != 1) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (kparams->kernel_type == HTP_FA_KERNEL_HMX) {
        return hmx_flash_attn_ext(octx);
    }

    if ((kparams->flags & HTP_FA_FLAG_QSA_GATHER) != 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    struct htp_fa_context factx;
    factx.octx = octx;
    factx.k = k;
    factx.v = v;

    factx.src0_div21 = kparams->u.hvx.src0_div21;
    factx.src0_div1  = kparams->u.hvx.src0_div1;

    factx.broadcast_rk2 = kparams->broadcast_rk2;
    factx.broadcast_rk3 = kparams->broadcast_rk3;
    factx.broadcast_rv2 = kparams->broadcast_rv2;
    factx.broadcast_rv3 = kparams->broadcast_rv3;

    if (mask) {
        factx.src3_div2 = kparams->src3_div2;
        factx.src3_div3 = kparams->src3_div3;
    }

    factx.is_q_fp32 = (q->type == HTP_TYPE_F32);
    factx.emit_qsa_stats = (kparams->flags & HTP_FA_FLAG_QSA_STATS) != 0;
    factx.size_q_row_padded = kparams->u.hvx.size_q_row_padded;
    factx.size_k_row_padded = kparams->u.hvx.size_k_row_padded;
    factx.size_v_row_padded = kparams->u.hvx.size_v_row_padded;

    factx.n_blocks = kparams->n_kv_blocks;

    factx.scale = kparams->scale;
    factx.max_bias = kparams->max_bias;
    factx.has_softcap = (kparams->logit_softcap != 0.0f);
    factx.logit_softcap = 0;
    if (factx.has_softcap) {
        factx.logit_softcap = (__fp16) kparams->logit_softcap;
    }

    factx.n_head_log2 = kparams->n_head_log2;
    factx.m0          = kparams->m0;
    factx.m1          = kparams->m1;

    const uint32_t n_head = q->ne[2];
    if (n_head > 512) {
        return HTP_STATUS_NO_SUPPORT;
    }

    factx.ddr = (struct hvx_fa_ddr_spad *) fa_get_ddr_spad(octx, sizeof(struct hvx_fa_ddr_spad));
    if (!factx.ddr) {
        return HTP_STATUS_INTERNAL_ERR;
    }
    factx.m_cache = octx->dma_cache_dm;

    for (uint32_t h = 0; h < n_head; ++h) {
        factx.ddr->slopes[h] = (__fp16) ((kparams->max_bias > 0.0f) ? alibi_slope(h, factx.n_head_log2, factx.m0, factx.m1) : 1.0f);
    }

    // total rows in q
    const uint32_t neq1 = q->ne[1];
    const uint32_t neq2 = q->ne[2];
    const uint32_t neq3 = q->ne[3];
    const uint32_t total_qrows = neq1 * neq2 * neq3;

    uint32_t qrow_start = 0;
    uint32_t qrows      = total_qrows;

    if (octx->ctx->mdev.count > 1) {
        const uint32_t mdev_count = octx->ctx->mdev.count;
        const uint32_t mdev_idx   = octx->ctx->mdev.idx;
        const uint32_t n_kv_heads = k->ne[2];
        const uint32_t dst_e_size = (dst->type == HTP_TYPE_F32) ? sizeof(float) : sizeof(__fp16);
        const bool can_split      = htp_tensor_can_row_partition(dst, dst_e_size);

        // head range is contiguous in flat row space only when neq3 == 1
        if (kparams->head_split && can_split && neq3 == 1 && n_kv_heads >= mdev_count && n_kv_heads % mdev_count == 0) {
            const uint32_t G              = kparams->G;
            const uint32_t kv_per_core    = n_kv_heads / mdev_count;
            const uint32_t heads_per_core = kv_per_core * G;
            const uint32_t head_start     = mdev_idx * heads_per_core;
            qrow_start = head_start * neq1;
            qrows      = heads_per_core * neq1;
        } else {
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(total_qrows, can_split ? 1 : 0, mdev_idx, mdev_count, &octx->ctx->mdev.count_div);
            qrow_start = range.start;
            qrows      = range.count;
        }
    }

    if (qrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx = octx->n_hvx;

    factx.qrows            = qrows;
    factx.qrow_start       = qrow_start;
    factx.qrows_per_hvx    = fastdiv(qrows + n_hvx - 1, &octx->n_hvx_div);

    const bool has_mask  = (mask != NULL);
    const bool has_sinks = (octx->src[4] != NULL);
    struct hvx_fa_vtcm_layout L;
    hvx_fa_vtcm_layout_build(&L, k->ne[0], v->ne[0], factx.is_q_fp32, has_mask, has_sinks, n_head, n_hvx);

    if (L.total_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    factx.size_q_block = L.size_q_block;
    factx.size_k_block = L.size_k_block;
    factx.size_v_block = L.size_v_block;
    factx.size_m_block = L.size_m_block;
    factx.size_vkq_acc = L.size_vkq_acc;

    uint8_t * const base = octx->ctx->vtcm_base;

    factx.spad_q               = VTCM_LAYOUT_PTR(uint8_t, base, L.off_q);
    factx.spad_k               = VTCM_LAYOUT_PTR(uint8_t, base, L.off_k);
    factx.spad_v               = VTCM_LAYOUT_PTR(uint8_t, base, L.off_v);
    factx.spad_m               = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_m, has_mask);
    factx.spad_a               = VTCM_LAYOUT_PTR(uint8_t, base, L.off_a);
    factx.spad_sinks           = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_sinks, has_sinks);
    factx.n_active_blocks      = factx.n_blocks;
    factx.shared_active_blocks = false;

    if (has_mask && neq1 <= 4 && neq3 == 1 && mask->ne[2] == 1 && factx.n_blocks > 1 && factx.n_blocks <= FA_MAX_KV_BLOCKS) {
        factx.n_active_blocks = fa_scan_active_blocks(
            octx->ctx->dma[0], mask, 0, neq1, 0, 0, k->ne[1], FLASH_ATTN_BLOCK_SIZE,
            factx.n_blocks, factx.spad_k, factx.size_k_block * 2, factx.ddr->active_blocks, NULL);
        factx.shared_active_blocks = true;
    }

    if (has_sinks) {
        const struct htp_tensor * sinks = octx->src[4];
        dma_queue * dma_q = octx->ctx->dma[0];
        dma_queue_push(dma_q, dma_make_data(factx.spad_sinks, sinks->data), L.size_sinks, 0, sinks->size, 1);
        dma_queue_pop(dma_q);
    }

    // Check eligibility for generalized KV-group / Split-K HVX execution:
    // Eliminates 2x-4x DDR KV bandwidth amplification when n_kv < n_hvx (or n_kv % n_hvx != 0)
    // and eliminates M*G bandwidth amplification for narrow-batch M in [2..4] (M*G <= FA_HVX_G_MAX).
    const uint32_t n_kv_heads  = k->ne[2];
    const uint32_t G           = kparams->G;
    const uint32_t kv_rows_tot = G * neq1;
    const bool     mask_ok     = (!has_mask) || (mask->ne[2] == 1 && mask->ne[3] == 1 &&
                                                 (neq1 == 1 || (mask->ne[1] >= neq1 && mask->nb[1] <= DMA_MAX_2D_ROW_SIZE)));
    const bool     m_ok        = (neq1 == 1) || (neq1 <= 4 && (neq1 * G) <= FA_HVX_G_MAX);
    const bool     acc_fits    = (factx.size_k_block * 2u >= hex_round_up(v->ne[0] * sizeof(float), 128));
    const bool     can_kv_grp  = (neq3 == 1) && (n_kv_heads > 0) && (n_kv_heads == v->ne[2]) &&
                                 (G > 0) && mask_ok && m_ok && acc_fits &&
                                 (factx.n_active_blocks > 0) &&
                                 (qrow_start % kv_rows_tot == 0) && (qrows % kv_rows_tot == 0);

    bool use_kv_group = false;
    if (can_kv_grp) {
        const uint32_t kv_start   = qrow_start / kv_rows_tot;
        const uint32_t n_kv_local = qrows / kv_rows_tot;
        const uint32_t n_sub      = (neq1 == 1) ? ((G + FA_HVX_G_MAX - 1u) / FA_HVX_G_MAX) : 1u;
        const uint32_t g_chunk    = (neq1 == 1) ? ((G + n_sub - 1u) / n_sub) : (neq1 * G);
        const uint32_t n_groups   = n_kv_local * n_sub;
        const uint32_t n_act      = factx.n_active_blocks;
        const uint32_t W          = n_groups * n_act;

        bool want_split_k = false;
        if (neq1 > 1) {
            // Narrow-batch M in [2..4]: always use KV-group path to avoid legacy G_local=1 amplification.
            use_kv_group = true;
            want_split_k = (n_groups < n_hvx || (n_groups % n_hvx) != 0) && (n_act >= 2u) && (W >= n_hvx);
        } else if (n_groups < n_hvx || (n_groups % n_hvx) != 0) {
            // M == 1 with KV amplification or thread load imbalance:
            // Gate Split-K on n_act >= 3 (S > 128) so short contexts (S <= 128) never pay
            // Pass-2 merge wakeup overhead (guaranteed zero short-context regression).
            const uint32_t B_max = (W + n_hvx - 1u) / n_hvx;
            if (n_act >= 3u && W >= n_hvx && (B_max * g_chunk <= factx.qrows_per_hvx * n_act || W >= 2u * n_hvx)) {
                use_kv_group = true;
                want_split_k = true;
            }
        }

        if (use_kv_group) {
            if (!factx.shared_active_blocks) {
                #pragma clang loop vectorize(disable)
                for (uint32_t b = 0; b < n_act; ++b) {
                    factx.ddr->active_blocks[b] = (uint16_t) b;
                }
                factx.shared_active_blocks = true;
            }

            factx.kv_start       = kv_start;
            factx.n_kv_local     = n_kv_local;
            factx.G              = G;
            factx.n_sub          = n_sub;
            factx.g_chunk        = g_chunk;
            factx.n_groups       = n_groups;
            factx.n_split_groups = 0;
            factx.n_merge_rows   = 0;

            uint32_t n_workers = n_hvx;
            if (want_split_k) {
                const uint32_t base_w = W / n_workers;
                const uint32_t rem_w  = W - base_w * n_workers;
                for (uint32_t t = 0; t < n_workers; ++t) {
                    const uint32_t tw0 = t * base_w + MIN(t, rem_w);
                    const uint32_t tw1 = tw0 + base_w + (t < rem_w ? 1u : 0u);
                    factx.th_w0[t] = tw0;
                    factx.th_w1[t] = tw1;

                    uint32_t tw = tw0;
                    while (tw < tw1) {
                        const uint32_t grp     = tw / n_act;
                        const uint32_t b_begin = tw - grp * n_act;
                        const uint32_t b_end   = MIN(n_act, b_begin + (tw1 - tw));
                        if (b_begin > 0u || b_end < n_act) {
                            uint32_t si = factx.n_split_groups;
                            for (uint32_t k_si = 0; k_si < factx.n_split_groups; ++k_si) {
                                if (factx.ddr->split_groups[k_si].grp == grp) {
                                    si = k_si;
                                    break;
                                }
                            }
                            if (si == factx.n_split_groups) {
                                struct hvx_fa_split_group * sg = &factx.ddr->split_groups[si];
                                const uint32_t kv_rel = (n_sub == 1u) ? grp : (grp / n_sub);
                                const uint32_t sub    = (n_sub == 1u) ? 0u  : (grp - kv_rel * n_sub);
                                sg->grp     = grp;
                                sg->kv_head = kv_start + kv_rel;
                                sg->g_start = (neq1 == 1) ? (sub * g_chunk) : 0u;
                                sg->g_count = (neq1 == 1) ? MIN(g_chunk, G - sg->g_start) : (neq1 * G);
                                sg->n_parts = 0;
                                factx.n_split_groups++;
                            }
                            const uint32_t slot_local = (b_begin > 0u) ? 0u : 1u;
                            struct hvx_fa_split_group * sg = &factx.ddr->split_groups[si];
                            sg->slots[sg->n_parts++] = (uint8_t) (t * 2u + slot_local);
                        }
                        tw += (b_end - b_begin);
                    }
                }

                for (uint32_t si = 0; si < factx.n_split_groups; ++si) {
                    const uint32_t gc = factx.ddr->split_groups[si].g_count;
                    for (uint32_t g = 0; g < gc; ++g) {
                        factx.ddr->merge_rows[factx.n_merge_rows].split_grp_idx = (uint16_t) si;
                        factx.ddr->merge_rows[factx.n_merge_rows].local_g       = (uint16_t) g;
                        factx.n_merge_rows++;
                    }
                }
            } else {
                // Direct whole-group partition (0 split groups, 0 Pass 2 overhead)
                n_workers = MIN(n_hvx, n_groups);
                const uint32_t base_g = n_groups / n_workers;
                const uint32_t rem_g  = n_groups - base_g * n_workers;
                for (uint32_t t = 0; t < n_workers; ++t) {
                    const uint32_t g0 = t * base_g + MIN(t, rem_g);
                    const uint32_t g1 = g0 + base_g + (t < rem_g ? 1u : 0u);
                    factx.th_w0[t] = g0 * n_act;
                    factx.th_w1[t] = g1 * n_act;
                }
            }

            work_queue_run(octx->ctx->hvx_queue, flash_attn_ext_f16_kvgroup_thread, &factx, n_workers);
            if (factx.n_merge_rows > 0u) {
                work_queue_run(octx->ctx->hvx_queue, flash_attn_ext_f16_merge_thread, &factx, MIN(n_hvx, factx.n_merge_rows));
            }
            return HTP_STATUS_OK;
        }
    }

    work_queue_run(octx->ctx->hvx_queue, flash_attn_ext_f16_thread, &factx, n_hvx);

    return HTP_STATUS_OK;
}
