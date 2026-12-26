// Hexagon v81 simulator (hexagon-sim -mv81) bit-exact numerical parity test for
// the real HVX op_top_k_mask() kernel (ggml/src/ggml-hexagon/htp/top-k-mask-ops.c)
// against the unfused Qwen4 QSA reference:
//   FILL(-INFINITY) + FILL(0.0f) + SET_ROWS + ADD
// Tests both F16 and F32, both ROWS (multi-row, tiled & untiled, broadcast & multi-stream)
// and PICKS (1-row decode with 4 virtual worker slices) kernels.

#include <hexagon_standalone.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-vtcm.h"
#include "top-k-mask-ops.h"
#include "sim-stubs.h"

// Include the real HVX kernel directly with minimal simulator stubs for DMA & work_queue.
#include "top-k-mask-ops.c"

// Work-queue & DMA stubs used by top-k-mask-ops.c
void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    struct dma_queue_s dq = {0};
    struct htp_thread_trace tr = {0};
    htp_thread_t th = { .dma_q = &dq, .trace = &tr };
    for (unsigned int ith = 0; ith < n_workers; ++ith) {
        fn(&th, n_workers, ith, data);
    }
}

static uint32_t g_rng = 0x12345678u;
static uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static uint16_t f32_to_f16_bits(float f) {
    if (isinf(f)) {
        return f < 0.0f ? 0xfc00u : 0x7c00u;
    }
    if (f == 0.0f) {
        return 0x0000u;
    }
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = ((int32_t) ((u >> 23) & 0xffu)) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x3ffu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | mant);
}

// On Hexagon v81 standalone simulator (hexagon-sim -mv81), HVX vgather/vscatter
// require operands inside the hardware VTCM region mapped via add_translation_extended.
static uint8_t * g_vtcm_base = NULL;
#define SIM_VTCM_SIZE (4u * 1024u * 1024u)

static int run_case(
        const char * name,
        bool is_f16,
        uint32_t n_kv,
        uint32_t n_top,
        uint32_t n_batch,
        uint32_t n_stream,
        uint32_t mask_ne1,
        uint32_t mask_ne3,
        uint32_t tile_cols_override,
        bool force_picks) {
    const uint32_t elem_size  = is_f16 ? 2u : 4u;
    const uint32_t total_rows = n_batch * n_stream;
    const uint32_t mask_rows  = mask_ne1 * mask_ne3;
    const bool mask_resident  = (mask_rows == 1u);

    uint8_t * mask_buf = (uint8_t *) aligned_alloc(128, hex_round_up((size_t) mask_rows * n_kv * elem_size, 128));
    int32_t * topk_buf = (int32_t *) aligned_alloc(128, hex_round_up((size_t) total_rows * n_top * sizeof(int32_t), 128));
    uint8_t * dst_buf  = (uint8_t *) aligned_alloc(128, hex_round_up((size_t) total_rows * n_kv * elem_size, 128));
    uint8_t * ref_buf  = (uint8_t *) aligned_alloc(128, hex_round_up((size_t) total_rows * n_kv * elem_size, 128));
    if (!mask_buf || !topk_buf || !dst_buf || !ref_buf) {
        printf("FAIL %s: OOM\n", name);
        return 1;
    }

    // Populate causal-like mask with mix of 0.0, -inf, and negative finite biases
    for (uint32_t r = 0; r < mask_rows; ++r) {
        const uint32_t causal_cut = n_kv > 8 ? (n_kv - 1 - (r % (n_kv / 4 + 1))) : n_kv;
        for (uint32_t c = 0; c < n_kv; ++c) {
            float v = 0.0f;
            if (c > causal_cut || (xorshift32() & 7u) == 0u) {
                v = -INFINITY;
            } else if ((xorshift32() & 3u) == 0u) {
                v = -0.25f * (float) ((xorshift32() & 15u) + 1u);
            }
            if (is_f16) {
                ((uint16_t *) mask_buf)[(size_t) r * n_kv + c] = f32_to_f16_bits(v);
            } else {
                ((float *) mask_buf)[(size_t) r * n_kv + c] = v;
            }
        }
    }

    // Populate top_k indices (including duplicates and boundary indices 0, n_kv-1)
    for (uint32_t r = 0; r < total_rows; ++r) {
        for (uint32_t j = 0; j < n_top; ++j) {
            if (j == 0) {
                topk_buf[(size_t) r * n_top + j] = 0;
            } else if (j == 1) {
                topk_buf[(size_t) r * n_top + j] = (int32_t) (n_kv - 1);
            } else {
                topk_buf[(size_t) r * n_top + j] = (int32_t) (xorshift32() % n_kv);
            }
        }
    }

    // Reference: FILL(-inf) + FILL(0) + SET_ROWS + ADD
    const uint16_t ninf_f16 = 0xfc00u;
    const uint32_t ninf_f32 = 0xff800000u;
    for (uint32_t r = 0; r < total_rows; ++r) {
        const uint32_t i1 = r % n_batch;
        const uint32_t i3 = r / n_batch;
        const uint32_t mr = (i3 % mask_ne3) * mask_ne1 + (i1 % mask_ne1);
        for (uint32_t c = 0; c < n_kv; ++c) {
            if (is_f16) {
                ((uint16_t *) ref_buf)[(size_t) r * n_kv + c] = ninf_f16;
            } else {
                ((uint32_t *) ref_buf)[(size_t) r * n_kv + c] = ninf_f32;
            }
        }
        for (uint32_t j = 0; j < n_top; ++j) {
            const int32_t p = topk_buf[(size_t) r * n_top + j];
            if (p >= 0 && (uint32_t) p < n_kv) {
                // 0.0f + mask[mr, p] == mask[mr, p] (for finite and -inf values)
                if (is_f16) {
                    ((uint16_t *) ref_buf)[(size_t) r * n_kv + (uint32_t) p] =
                        ((uint16_t *) mask_buf)[(size_t) mr * n_kv + (uint32_t) p];
                } else {
                    ((uint32_t *) ref_buf)[(size_t) r * n_kv + (uint32_t) p] =
                        ((uint32_t *) mask_buf)[(size_t) mr * n_kv + (uint32_t) p];
                }
            }
        }
    }

    memset(dst_buf, 0xaa, hex_round_up((size_t) total_rows * n_kv * elem_size, 128));

    // Build exact kparams matching htp_kparams_solve_top_k_mask
    struct htp_top_k_mask_shape S = {
        .n_kv          = n_kv,
        .elem_size     = elem_size,
        .n_top         = n_top,
        .n_pick        = n_kv,
        .n_blk         = 0,
        .n_extra       = 0,
        .has_score     = 0,
        .has_blocks    = 0,
        .mask_resident = mask_resident ? 1u : 0u,
    };
    const uint32_t kernel_type = force_picks ? HTP_TOP_K_MASK_KERNEL_PICKS : HTP_TOP_K_MASK_KERNEL_ROWS;
    const uint32_t kp_nhvx     = force_picks ? 4u : (total_rows < 4u ? total_rows : 4u);
    const uint32_t tile_cols   = tile_cols_override ? tile_cols_override : hex_round_up(n_kv, 64);

    struct htp_top_k_mask_vtcm_layout L;
    htp_top_k_mask_vtcm_layout_build(&L, &S, kernel_type, kp_nhvx, tile_cols);
    if (L.total_bytes > SIM_VTCM_SIZE) {
        printf("FAIL %s: vtcm %zu > %zu\n", name, L.total_bytes, (size_t) SIM_VTCM_SIZE);
        return 1;
    }

    struct htp_top_k_mask_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx           = (uint8_t) kp_nhvx;
    kp.kernel_type     = (uint8_t) kernel_type;
    kp.flags           = (is_f16 ? HTP_TOP_K_MASK_F16 : 0u) |
                         (mask_resident ? HTP_TOP_K_MASK_MASK_RESIDENT : 0u);
    kp.elem_size       = (uint8_t) elem_size;
    kp.vtcm_size       = (uint32_t) L.total_bytes;
    kp.n_kv            = n_kv;
    kp.n_top           = n_top;
    kp.n_pick          = n_kv;
    kp.ninf            = is_f16 ? 0xfc00fc00u : 0xff800000u;
    kp.tile_cols       = tile_cols;
    kp.n_col_tiles     = (n_kv + tile_cols - 1) / tile_cols;
    kp.off_blocks_u    = (uint16_t) (L.off_blocks / HTP_TOP_K_MASK_UNIT);
    kp.off_mask_u      = (uint16_t) (L.off_mask / HTP_TOP_K_MASK_UNIT);
    kp.off_rowin_u     = (uint16_t) (L.off_rowin / HTP_TOP_K_MASK_UNIT);
    kp.off_tiles_u     = (uint16_t) (L.off_tiles / HTP_TOP_K_MASK_UNIT);
    kp.off_mtiles_u    = (uint16_t) (L.off_mtiles / HTP_TOP_K_MASK_UNIT);
    kp.off_scratch_u   = (uint16_t) (L.off_scratch / HTP_TOP_K_MASK_UNIT);
    kp.rowin_units     = (uint16_t) (L.rowin_bytes / HTP_TOP_K_MASK_UNIT);
    kp.tile_units      = (uint16_t) (L.tile_bytes / HTP_TOP_K_MASK_UNIT);
    kp.off_extra_units = (uint16_t) (htp_top_k_mask_rowin_off_extra(n_top) / HTP_TOP_K_MASK_UNIT);
    kp.off_score_units = (uint16_t) (htp_top_k_mask_rowin_off_score(n_top, 0) / HTP_TOP_K_MASK_UNIT);

    if (kernel_type == HTP_TOP_K_MASK_KERNEL_PICKS) {
        kp.u.picks.picks_per_hvx = hex_round_up((n_top + kp_nhvx - 1) / kp_nhvx, 32);
        kp.u.picks.top_slice_u   = (uint16_t) (hex_round_up(((uint64_t) n_top * 4 + kp_nhvx - 1) / kp_nhvx, HTP_TOP_K_MASK_UNIT) / HTP_TOP_K_MASK_UNIT);
        kp.u.picks.flags_slice_u = (uint16_t) (hex_round_up((L.tile_bytes + kp_nhvx - 1) / kp_nhvx, HTP_TOP_K_MASK_UNIT) / HTP_TOP_K_MASK_UNIT);
    } else {
        kp.u.rows.total_rows = total_rows;
        kp.u.rows.rs_top     = n_top * sizeof(int32_t);
        kp.u.rows.rs_dst     = n_kv * elem_size;
        kp.u.rows.mask_nb1   = n_kv * elem_size;
        if (mask_resident) {
            kp.u.rows.m.mask_bytes = (uint32_t) L.mask_bytes;
        } else {
            const uint32_t d[5] = { n_batch, 1u, mask_ne1, 1u, mask_ne3 };
            for (int k = 0; k < 5; ++k) {
                const struct fastdiv_values fd = init_fastdiv_values(d[k]);
                kp.u.rows.m.dec.mp[k] = fd.mp;
                kp.u.rows.m.dec.l[k]  = (uint8_t) fd.l;
                kp.u.rows.m.dec.ne[k] = (uint16_t) d[k];
            }
        }
    }

    struct htp_tensor t_mask = { .data = (uint64_t) (uintptr_t) mask_buf };
    struct htp_tensor t_topk = { .data = (uint64_t) (uintptr_t) topk_buf };
    struct htp_tensor t_dst  = { .data = (uint64_t) (uintptr_t) dst_buf };

    struct htp_context hctx;
    memset(&hctx, 0, sizeof(hctx));
    hctx.vtcm_base  = g_vtcm_base;
    hctx.vtcm_size  = SIM_VTCM_SIZE;
    // PICKS uses an intra-callback spin barrier: run 1 real worker over kp.n_hvx=4 virtual slices.
    hctx.n_hvx      = force_picks ? 1u : 4u;
    hctx.n_hvx_div  = init_fastdiv_values(hctx.n_hvx);
    hctx.mdev.count = 1u;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &hctx;
    octx.src[0] = &t_mask;
    octx.src[1] = &t_topk;
    octx.dst    = &t_dst;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    const int status = op_top_k_mask(&octx);
    if (status != HTP_STATUS_OK) {
        printf("FAIL %s: op_top_k_mask status=%d\n", name, status);
        free(mask_buf); free(topk_buf); free(dst_buf); free(ref_buf);
        return 1;
    }

    int mismatches = 0;
    const size_t total_elems = (size_t) total_rows * n_kv;
    for (size_t i = 0; i < total_elems; ++i) {
        const uint32_t got = is_f16 ? ((uint16_t *) dst_buf)[i] : ((uint32_t *) dst_buf)[i];
        const uint32_t exp = is_f16 ? ((uint16_t *) ref_buf)[i] : ((uint32_t *) ref_buf)[i];
        if (got != exp) {
            if (mismatches < 4) {
                printf("FAIL %s: mismatch at elem %zu got=0x%x exp=0x%x\n", name, i, (unsigned) got, (unsigned) exp);
            }
            ++mismatches;
        }
    }

    free(mask_buf); free(topk_buf); free(dst_buf); free(ref_buf);
    if (mismatches != 0) {
        printf("FAIL %s: %d mismatches\n", name, mismatches);
        return 1;
    }
    printf("PASS  %-34s (%s, %s, n_kv=%u, n_top=%u, rows=%u, tile=%u)\n",
           name, is_f16 ? "F16" : "F32", force_picks ? "PICKS" : "ROWS ",
           (unsigned) n_kv, (unsigned) n_top, (unsigned) total_rows, (unsigned) tile_cols);
    return 0;
}

static int cmp_i32_asc(const void * a, const void * b) {
    const int32_t x = *(const int32_t *) a;
    const int32_t y = *(const int32_t *) b;
    return (x > y) - (x < y);
}

static int run_block_pick_emit_case(
        const char * name,
        uint32_t n_kv,
        uint32_t r,
        uint32_t width,
        uint32_t n_batch,
        uint32_t t_rem,
        bool force_picks,
        bool shape_3d_dst,
        uint32_t tile_cols_override) {
    const uint32_t n_blocks = (n_kv + r - 1u) / r;
    const uint32_t n_top    = (width + r - 1u) / r + 1u;

    uint16_t * mask_buf   = (uint16_t *) aligned_alloc(128, hex_round_up((size_t) n_batch * n_kv * 2u, 128));
    int32_t  * topblk_buf = (int32_t  *) aligned_alloc(128, hex_round_up((size_t) n_batch * n_top * 4u, 128));
    float    * score_buf  = (float    *) aligned_alloc(128, hex_round_up((size_t) n_batch * n_blocks * 4u, 128));
    int32_t  * blks_buf   = (int32_t  *) aligned_alloc(128, hex_round_up((size_t) n_blocks * r * 4u, 128));
    int32_t  * pick_buf   = (int32_t  *) aligned_alloc(128, hex_round_up((size_t) n_batch * width * 4u, 128));
    uint16_t * dst_buf    = (uint16_t *) aligned_alloc(128, hex_round_up((size_t) n_batch * n_kv * 2u, 128));
    uint16_t * ref_mask   = (uint16_t *) aligned_alloc(128, hex_round_up((size_t) n_batch * n_kv * 2u, 128));
    int32_t  * dst_tk     = (int32_t  *) aligned_alloc(128, hex_round_up((size_t) n_batch * width * 4u, 128));
    int32_t  * ref_tk     = (int32_t  *) aligned_alloc(128, hex_round_up((size_t) n_batch * width * 4u, 128));

    for (uint32_t b = 0; b < n_blocks; ++b) {
        for (uint32_t c = 0; c < r; ++c) {
            const uint32_t cell = b * r + c;
            blks_buf[b * r + c] = (cell < n_kv) ? (int32_t) cell : (int32_t) (n_kv - 1u);
        }
    }
    for (uint32_t row = 0; row < n_batch; ++row) {
        for (uint32_t c = 0; c < n_kv; ++c) {
            mask_buf[(size_t) row * n_kv + c] = 0x0000u;
            ref_mask[(size_t) row * n_kv + c] = 0xfc00u;
        }
        // Distinct scores + tail block with +1e9f when t_rem > 0
        for (uint32_t b = 0; b < n_blocks; ++b) {
            score_buf[(size_t) row * n_blocks + b] = (float) ((int32_t) ((xorshift32() % 10000u)) - 5000) * 0.01f;
        }
        const uint32_t tail_b = (row * 17u + 3u) % n_blocks;
        if (t_rem > 0u) {
            score_buf[(size_t) row * n_blocks + tail_b] = 1.0e9f;
        }
        // Pick n_top distinct block IDs in shuffled order (including tail_b)
        uint32_t stride = 7u;
        while ((stride % n_blocks) == 0u) stride++;
        for (uint32_t j = 0; j < n_top; ++j) {
            topblk_buf[(size_t) row * n_top + j] = (int32_t) ((tail_b + j * stride) % n_blocks);
        }
        // Build pick_idx matching Qwen4 QSA block_topk
        uint32_t p = 0u;
        if (t_rem > 0u) {
            for (uint32_t k = 0; k < t_rem; ++k) pick_buf[(size_t) row * width + p++] = (int32_t) k;
            for (uint32_t k = r; p < width; ++k) pick_buf[(size_t) row * width + p++] = (int32_t) k;
        } else {
            for (uint32_t k = 0; k < width; ++k) pick_buf[(size_t) row * width + k] = (int32_t) k;
        }

        // Unfused reference: sort topblk_buf descending by score (tie-break smaller block ID)
        int32_t sorted_b[1024];
        for (uint32_t j = 0; j < n_top; ++j) sorted_b[j] = topblk_buf[(size_t) row * n_top + j];
        for (uint32_t a = 0; a < n_top; ++a) {
            for (uint32_t b = a + 1u; b < n_top; ++b) {
                const float sa = score_buf[(size_t) row * n_blocks + (uint32_t) sorted_b[a]];
                const float sb = score_buf[(size_t) row * n_blocks + (uint32_t) sorted_b[b]];
                if (sb > sa || (sb == sa && sorted_b[b] < sorted_b[a])) {
                    int32_t tmp = sorted_b[a]; sorted_b[a] = sorted_b[b]; sorted_b[b] = tmp;
                }
            }
        }
        int32_t cand[4096];
        for (uint32_t j = 0; j < n_top; ++j) {
            for (uint32_t c = 0; c < r; ++c) {
                cand[j * r + c] = blks_buf[(uint32_t) sorted_b[j] * r + c];
            }
        }
        for (uint32_t k = 0; k < width; ++k) {
            const int32_t cell = cand[pick_buf[(size_t) row * width + k]];
            ref_tk[(size_t) row * width + k] = cell;
            if (cell >= 0 && (uint32_t) cell < n_kv) {
                ref_mask[(size_t) row * n_kv + (uint32_t) cell] = 0x0000u;
            }
        }
    }

    const bool mask_resident = (n_batch == 1u);
    struct htp_top_k_mask_shape S = {
        .n_kv          = n_kv,
        .elem_size     = 2u,
        .n_top         = n_top,
        .n_pick        = n_blocks,
        .n_blk         = r,
        .n_extra       = width,
        .has_score     = 1u,
        .has_blocks    = 1u,
        .mask_resident = mask_resident ? 1u : 0u,
        .block_pick    = 1u,
    };
    const uint32_t kernel_type = force_picks ? HTP_TOP_K_MASK_KERNEL_PICKS : HTP_TOP_K_MASK_KERNEL_ROWS;
    const uint32_t kp_nhvx     = force_picks ? 4u : (n_batch < 4u ? n_batch : 4u);
    const uint32_t tile_cols   = tile_cols_override ? tile_cols_override : hex_round_up(n_kv, 64);
    struct htp_top_k_mask_vtcm_layout L;
    htp_top_k_mask_vtcm_layout_build(&L, &S, kernel_type, kp_nhvx, tile_cols);

    struct htp_top_k_mask_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx           = (uint8_t) kp_nhvx;
    kp.kernel_type     = (uint8_t) kernel_type;
    kp.flags           = HTP_TOP_K_MASK_F16 | HTP_TOP_K_MASK_HAS_SCORE | HTP_TOP_K_MASK_HAS_BLOCKS |
                         (mask_resident ? HTP_TOP_K_MASK_MASK_RESIDENT : 0u) |
                         HTP_TOP_K_MASK_BLOCK_PICK | HTP_TOP_K_MASK_EMIT_TOPK;
    kp.elem_size       = 2u;
    kp.vtcm_size       = (uint32_t) L.total_bytes;
    kp.n_kv            = n_kv;
    kp.n_top           = n_top;
    kp.n_pick          = n_blocks;
    kp.n_extra         = width;
    kp.ninf            = 0xfc00fc00u;
    kp.blocks_bytes    = (uint32_t) L.blocks_bytes;
    kp.score_bytes     = n_blocks * 4u;
    kp.tile_cols       = tile_cols;
    kp.n_col_tiles     = (n_kv + tile_cols - 1u) / tile_cols;
    kp.n_blk           = (uint16_t) r;
    kp.blocks_nb1      = (uint16_t) (r * 4u);
    kp.off_blocks_u    = (uint16_t) (L.off_blocks / HTP_TOP_K_MASK_UNIT);
    kp.off_mask_u      = (uint16_t) (L.off_mask / HTP_TOP_K_MASK_UNIT);
    kp.off_rowin_u     = (uint16_t) (L.off_rowin / HTP_TOP_K_MASK_UNIT);
    kp.off_tiles_u     = (uint16_t) (L.off_tiles / HTP_TOP_K_MASK_UNIT);
    kp.off_mtiles_u    = (uint16_t) (L.off_mtiles / HTP_TOP_K_MASK_UNIT);
    kp.off_scratch_u   = (uint16_t) (L.off_scratch / HTP_TOP_K_MASK_UNIT);
    kp.rowin_units     = (uint16_t) (L.rowin_bytes / HTP_TOP_K_MASK_UNIT);
    kp.tile_units      = (uint16_t) (L.tile_bytes / HTP_TOP_K_MASK_UNIT);
    kp.off_extra_units = (uint16_t) (htp_top_k_mask_rowin_off_extra(n_top) / HTP_TOP_K_MASK_UNIT);
    kp.off_score_units = (uint16_t) (htp_top_k_mask_rowin_off_score(n_top, 32u) / HTP_TOP_K_MASK_UNIT);
    if (kernel_type == HTP_TOP_K_MASK_KERNEL_PICKS) {
        kp.u.picks.picks_per_hvx  = hex_round_up((n_top + kp_nhvx - 1u) / kp_nhvx, 32);
        kp.u.picks.blocks_slice_u = (uint16_t) (hex_round_up((L.blocks_bytes + kp_nhvx - 1u) / kp_nhvx, HTP_TOP_K_MASK_UNIT) / HTP_TOP_K_MASK_UNIT);
        kp.u.picks.top_slice_u    = (uint16_t) (hex_round_up(((uint64_t) n_top * 4u + kp_nhvx - 1u) / kp_nhvx, HTP_TOP_K_MASK_UNIT) / HTP_TOP_K_MASK_UNIT);
        kp.u.picks.extra_slice_u  = (uint16_t) (hex_round_up(((uint64_t) r * 4u + kp_nhvx - 1u) / kp_nhvx, HTP_TOP_K_MASK_UNIT) / HTP_TOP_K_MASK_UNIT);
        kp.u.picks.score_slice_u  = (uint16_t) (hex_round_up(((uint64_t) kp.score_bytes + kp_nhvx - 1u) / kp_nhvx, HTP_TOP_K_MASK_UNIT) / HTP_TOP_K_MASK_UNIT);
        kp.u.picks.flags_slice_u  = (uint16_t) (hex_round_up((L.tile_bytes + kp_nhvx - 1u) / kp_nhvx, HTP_TOP_K_MASK_UNIT) / HTP_TOP_K_MASK_UNIT);
    } else {
        kp.u.rows.total_rows = n_batch;
        kp.u.rows.rs_top     = n_top * 4u;
        kp.u.rows.rs_extra   = width * 4u;
        kp.u.rows.rs_score   = n_blocks * 4u;
        kp.u.rows.rs_dst     = n_kv * 2u;
        kp.u.rows.mask_nb1   = n_kv * 2u;
        if (mask_resident) {
            kp.u.rows.m.mask_bytes = (uint32_t) L.mask_bytes;
        } else {
            const uint32_t d[5] = { n_batch, 1u, n_batch, 1u, 1u };
            for (int k = 0; k < 5; ++k) {
                const struct fastdiv_values fd = init_fastdiv_values(d[k]);
                kp.u.rows.m.dec.mp[k] = fd.mp;
                kp.u.rows.m.dec.l[k]  = (uint8_t) fd.l;
                kp.u.rows.m.dec.ne[k] = (uint16_t) d[k];
            }
        }
    }

    struct htp_tensor t_mask = { .data = (uint64_t) (uintptr_t) mask_buf };
    struct htp_tensor t_tblk = { .data = (uint64_t) (uintptr_t) topblk_buf };
    struct htp_tensor t_sc   = { .data = (uint64_t) (uintptr_t) score_buf };
    struct htp_tensor t_blks = { .data = (uint64_t) (uintptr_t) blks_buf };
    struct htp_tensor t_pick = { .data = (uint64_t) (uintptr_t) pick_buf };
    struct htp_tensor t_dst  = { .data = (uint64_t) (uintptr_t) dst_buf };
    struct htp_tensor t_tk;
    memset(&t_tk, 0, sizeof(t_tk));
    t_tk.data = (uint64_t) (uintptr_t) dst_tk;
    t_tk.type = HTP_TYPE_I32;
    if (shape_3d_dst) {
        t_tk.ne[0] = 1u; t_tk.ne[1] = width; t_tk.ne[2] = n_batch; t_tk.ne[3] = 1u;
        t_tk.nb[0] = 4u; t_tk.nb[1] = 4u; t_tk.nb[2] = width * 4u; t_tk.nb[3] = width * n_batch * 4u;
    } else {
        t_tk.ne[0] = width; t_tk.ne[1] = n_batch; t_tk.ne[2] = 1u; t_tk.ne[3] = 1u;
        t_tk.nb[0] = 4u; t_tk.nb[1] = width * 4u; t_tk.nb[2] = width * n_batch * 4u; t_tk.nb[3] = t_tk.nb[2];
    }

    memset(dst_buf, 0xaa, hex_round_up((size_t) n_batch * n_kv * 2u, 128));
    memset(dst_tk,  0x55, hex_round_up((size_t) n_batch * width * 4u, 128));

    struct htp_context hctx;
    memset(&hctx, 0, sizeof(hctx));
    hctx.vtcm_base  = g_vtcm_base;
    hctx.vtcm_size  = SIM_VTCM_SIZE;
    hctx.n_hvx      = force_picks ? 1u : 4u;
    hctx.n_hvx_div  = init_fastdiv_values(hctx.n_hvx);
    hctx.mdev.count = 1u;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx     = &hctx;
    octx.src[0]  = &t_mask;
    octx.src[1]  = &t_tblk;
    octx.src[2]  = &t_sc;
    octx.src[3]  = &t_blks;
    octx.src[4]  = &t_pick;
    octx.dst     = &t_dst;
    octx.dsts[1] = &t_tk;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    const int st = op_top_k_mask(&octx);
    int fails = 0;
    if (st != HTP_STATUS_OK) {
        printf("FAIL %s: op_top_k_mask status=%d\n", name, st);
        fails = 1;
    } else {
        for (size_t i = 0; i < (size_t) n_batch * n_kv; ++i) {
            if (dst_buf[i] != ref_mask[i]) {
                printf("FAIL %s: mask mismatch at %zu got=0x%x exp=0x%x\n", name, i, dst_buf[i], ref_mask[i]);
                fails = 1;
                break;
            }
        }
        // Verify emitted cell IDs are 100% set-identical to ref_tk per row across BOTH
        // the full `width` output AND the `width - (r - 1)` prefix (e.g. 2048 out of 2051
        // consumed by speculative draft QSA), ensuring lowest-scoring boundary cells occupy the tail.
        const uint32_t prefix_w = (width > (r - 1u)) ? (width - (r - 1u)) : width;
        for (uint32_t row = 0; row < n_batch && !fails; ++row) {
            int32_t got_s[2560], exp_s[2560];
            memcpy(got_s, dst_tk + (size_t) row * width, width * sizeof(int32_t));
            memcpy(exp_s, ref_tk + (size_t) row * width, width * sizeof(int32_t));
            qsort(got_s, width, sizeof(int32_t), cmp_i32_asc);
            qsort(exp_s, width, sizeof(int32_t), cmp_i32_asc);
            if (memcmp(got_s, exp_s, width * sizeof(int32_t)) != 0) {
                printf("FAIL %s: emitted top_k full-set mismatch on row %u\n", name, (unsigned) row);
                fails = 1;
                break;
            }
            memcpy(got_s, dst_tk + (size_t) row * width, prefix_w * sizeof(int32_t));
            memcpy(exp_s, ref_tk + (size_t) row * width, prefix_w * sizeof(int32_t));
            qsort(got_s, prefix_w, sizeof(int32_t), cmp_i32_asc);
            qsort(exp_s, prefix_w, sizeof(int32_t), cmp_i32_asc);
            if (memcmp(got_s, exp_s, prefix_w * sizeof(int32_t)) != 0) {
                printf("FAIL %s: emitted top_k prefix-%u set mismatch on row %u (t_rem=%u)\n",
                       name, (unsigned) prefix_w, (unsigned) row, (unsigned) t_rem);
                fails = 1;
            }
        }
    }

    free(mask_buf); free(topblk_buf); free(score_buf); free(blks_buf);
    free(pick_buf); free(dst_buf); free(ref_mask); free(dst_tk); free(ref_tk);
    if (!fails) {
        printf("PASS  %-34s (BLOCK_PICK+EMIT_TOPK, %s, n_kv=%u, w=%u, rows=%u, trem=%u)\n",
               name, force_picks ? "PICKS" : "ROWS ",
               (unsigned) n_kv, (unsigned) width, (unsigned) n_batch, (unsigned) t_rem);
    }
    return fails;
}

int main(void) {
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
    g_vtcm_base = (uint8_t *) (uintptr_t) vtcm_va;

    int fails = 0;
    // 1. Qwen4 pp3072 Chunk 2 prefill (F16 & F32, n_kv=3072, n_top=2051)
    fails += run_case("qwen4_3k_f16_rows",        true,  3072, 2051, 8, 1, 8, 1, 0,    false);
    fails += run_case("qwen4_3k_f32_rows",        false, 3072, 2051, 8, 1, 8, 1, 0,    false);
    // 2. Column-tiled ROWS (tile_cols=1024 < n_kv=3072, exercises multi-tile scatter + DMA pipeline)
    fails += run_case("qwen4_3k_f16_rows_tiled",  true,  3072, 2051, 6, 1, 6, 1, 1024, false);
    fails += run_case("qwen4_3k_f32_rows_tiled",  false, 3072, 2051, 6, 1, 6, 1, 1024, false);
    // 3. Multi-stream (n_stream=2, n_batch=4)
    fails += run_case("qwen4_3k_f16_multistream", true,  3072, 2051, 4, 2, 4, 2, 0,    false);
    // 4. Decode 1-row PICKS kernel (4 virtual HVX slices, F16 & F32, n_kv=4096)
    fails += run_case("qwen4_4k_f16_picks",       true,  4096, 2051, 1, 1, 1, 1, 0,    true);
    fails += run_case("qwen4_4k_f32_picks",       false, 4096, 2051, 1, 1, 1, 1, 0,    true);
    // 5. Non-multiple-of-64 n_kv tail (n_kv=2300, n_top=2051)
    fails += run_case("qwen4_tail_f16_rows",      true,  2300, 2051, 5, 1, 5, 1, 1024, false);
    fails += run_case("qwen4_tail_f16_picks",     true,  2300, 2051, 1, 1, 1, 1, 0,    true);
    // 6. BLOCK_PICK + EMIT_TOPK parity (ROWS + PICKS, t_rem=0..3, [1,w,B] & [w,B] dsts[1])
    fails += run_block_pick_emit_case("bp_emit_rows_trem0_3d",   4096,  4, 2051, 7, 0, false, true,  0);
    fails += run_block_pick_emit_case("bp_emit_rows_trem2_3d",   4096,  4, 2051, 7, 2, false, true,  0);
    fails += run_block_pick_emit_case("bp_emit_picks_trem3_3d",  4096,  4, 2051, 1, 3, true,  true,  0);
    fails += run_block_pick_emit_case("bp_emit_rows_trem1_2d",   3072,  4, 2048, 6, 1, false, false, 0);
    // 7. 16K/32K EMIT_TOPK (single-DMA VTCM staging) + column-tiled ct>0 + r=2 fallback
    fails += run_block_pick_emit_case("bp_emit_16k_rows_trem3", 16384,  4, 2051, 7, 3, false, true,  0);
    fails += run_block_pick_emit_case("bp_emit_32k_rows_trem1", 32768,  4, 2051, 7, 1, false, true,  0);
    fails += run_block_pick_emit_case("bp_emit_32k_picks_tr2",  32768,  4, 2051, 1, 2, true,  true,  0);
    fails += run_block_pick_emit_case("bp_emit_rows_tiled_ct",   4096,  4, 2051, 6, 2, false, true,  1024);
    fails += run_block_pick_emit_case("bp_emit_r2_fallback",     2048,  2, 1025, 5, 1, false, true,  0);

    printf("\ntest-top-k-mask-sim: %s (%d failure(s))\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
