// Non-wire Hexagon v73 VTCM/HMX resilience helpers shared between the DSP
// skeleton (main.c, matmul-ops.c, flash-attn-ops.c) and host/simulator tests.
// Kept out of wire-protocol *-ops.h headers so HTP_IMG_IFACE_ABI_VERSION
// remains unchanged.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef HTP_V73_RESILIENCE_CORE_H
#define HTP_V73_RESILIENCE_CORE_H

// Valid single-page VTCM page sizes accepted by HAP_compute_res_attr_set_vtcm_param_v2().
// Sizes not in this set (notably 2 MB on mid-range v73 or 8 MB) must pass 0 (best fit)
// instead of passing vtcm_size as min_page_size.
static inline unsigned int htp_vtcm_single_page_size(unsigned int vtcm_size) {
    switch (vtcm_size) {
        case 4u * 1024u:
        case 16u * 1024u:
        case 64u * 1024u:
        case 256u * 1024u:
        case 1024u * 1024u:
        case 4u * 1024u * 1024u:
        case 16u * 1024u * 1024u:
            return vtcm_size;
        default:
            return 0u;
    }
}

// Verify the 32x32 FP16 HMX self-probe output (1.0 * 1.0 summed over k=32 == 32.0 == 0x5000).
// Every element must match 0x5000 so unwritten sentinels, zeros, NaN/Inf, or partial-tile
// corruption are all rejected deterministically.
static inline int htp_hmx_fp16_probe_verify(const uint16_t * out, size_t n_elms) {
    if (!out || n_elms == 0) {
        return 0;
    }
    for (size_t i = 0; i < n_elms; ++i) {
        if (out[i] != 0x5000u) {
            return 0;
        }
    }
    return 1;
}

#endif /* HTP_V73_RESILIENCE_CORE_H */

#if defined(HTP_MATMUL_OPS_H) && !defined(HTP_V73_RESILIENCE_MM_H)
#define HTP_V73_RESILIENCE_MM_H

// Build the HMX 2D VTCM layout from precomputed host params, defensively re-solving
// against the DSP's authoritative vtcm_budget when host/DSP VTCM sizes diverge (e.g.,
// mid-range v73 with 2 MB VTCM) or when incoming chunk parameters violate invariants.
// Returns:
//   0 : precomputed params are valid and fit as-is
//   1 : re-solved params fit (outputs updated)
//  -2 : even non-pipelined layout exceeds vtcm_budget or inputs are invalid
//       (caller maps to HTP_STATUS_VTCM_TOO_SMALL)
static inline int htp_mm_hmx_resolve_2d_layout_for_vtcm(
    struct htp_mm_hmx_vtcm_layout * L,
    int weight_type,
    uint32_t m,
    uint32_t k,
    uint32_t n,
    int n_threads,
    uint32_t aligned_tile_size,
    size_t vtcm_bias_bytes,
    bool weight_tiled,
    uint32_t nc_multiple,
    uint32_t nc_divisor,
    size_t vtcm_budget,
    size_t * m_chunk_io,
    size_t * n_chunk_io,
    int * pipeline_io,
    int * act_threads_io
) {
    if (L) {
        memset(L, 0, sizeof(*L));
    }
    if (!L || !m_chunk_io || !n_chunk_io || !pipeline_io || !act_threads_io ||
        m == 0u || k == 0u || n == 0u || n_threads <= 0 || vtcm_budget == 0) {
        return -2;
    }

    const bool input_valid =
        (*m_chunk_io > 0u) &&
        (*n_chunk_io > 0u) &&
        (*act_threads_io > 0) &&
        (*act_threads_io <= n_threads) &&
        (!weight_tiled || ((*n_chunk_io % 32u) == 0u)) &&
        (nc_multiple == 0u || ((*n_chunk_io % nc_multiple) == 0u)) &&
        (nc_divisor == 0u || (*n_chunk_io <= nc_divisor && (nc_divisor % *n_chunk_io) == 0u));

    if (input_valid) {
        htp_mm_hmx_vtcm_layout_build(
            L, HTP_MM_KERNEL_HMX_2D, weight_type, k,
            *m_chunk_io, *n_chunk_io, 1, *pipeline_io != 0,
            (uint32_t) *act_threads_io, aligned_tile_size, vtcm_bias_bytes, weight_tiled);
        if (L->total_bytes <= vtcm_budget) {
            return 0;
        }
    }

    const uint32_t ne01_tiled  = hex_round_up(n, 32);
    const uint32_t ne11_padded = hex_round_up(m > 32u ? m : 32u, 32);
    const int try_pipelines[2] = { *pipeline_io != 0 ? 1 : 0, 0 };
    const int n_tries = (*pipeline_io != 0) ? 2 : 1;

    for (int t = 0; t < n_tries; ++t) {
        size_t new_mc = 0;
        size_t new_nc = 0;
        size_t new_vtcm = 0;
        int new_act_threads = 0;
        if (!htp_mm_hmx_solve_2d_params(
                weight_type, k, 0, ne01_tiled, ne11_padded, m,
                n_threads, try_pipelines[t] != 0, false, aligned_tile_size,
                vtcm_bias_bytes, weight_tiled, vtcm_budget,
                HTP_MM_HMX_WREFILL_LEGACY, 0, 0,
                &new_mc, &new_nc, &new_act_threads, &new_vtcm,
                nc_multiple, nc_divisor)) {
            continue;
        }
        if (new_mc == 0 || new_nc == 0 || new_act_threads <= 0 || new_act_threads > n_threads) {
            continue;
        }
        if (weight_tiled && (new_nc % 32u) != 0) {
            continue;
        }
        if (nc_multiple != 0u && (new_nc % nc_multiple) != 0) {
            continue;
        }
        if (nc_divisor != 0u && (new_nc > nc_divisor || (nc_divisor % new_nc) != 0)) {
            continue;
        }
        htp_mm_hmx_vtcm_layout_build(
            L, HTP_MM_KERNEL_HMX_2D, weight_type, k,
            new_mc, new_nc, 1, try_pipelines[t] != 0,
            (uint32_t) new_act_threads, aligned_tile_size, vtcm_bias_bytes, weight_tiled);
        if (L->total_bytes <= vtcm_budget) {
            *m_chunk_io     = new_mc;
            *n_chunk_io     = new_nc;
            *pipeline_io    = try_pipelines[t];
            *act_threads_io = new_act_threads;
            return 1;
        }
    }
    return -2;
}

#endif /* HTP_MATMUL_OPS_H && !HTP_V73_RESILIENCE_MM_H */

#if defined(HTP_FLASH_ATTN_OPS_H) && !defined(HTP_V73_RESILIENCE_FA_H)
#define HTP_V73_RESILIENCE_FA_H

// Guard HTP_FA_FLAG_UNMASKED_DIRECT against missing/undersized DDR scratchpad
// BEFORE constructing the VTCM layout so fallback to standard VTCM softmax
// never hits an unrecoverable HTP_STATUS_INTERNAL_ERR.
static inline bool htp_fa_allow_unmasked_direct(
    uint8_t      flags,
    bool         has_mask,
    bool         has_softcap,
    float        max_bias,
    const void * ddr_spad_base,
    size_t       ddr_spad_size,
    size_t       required_ddr_spad_bytes
) {
    return ((flags & HTP_FA_FLAG_UNMASKED_DIRECT) != 0) &&
           !has_mask && !has_softcap && (max_bias == 0.0f) &&
           (ddr_spad_base != NULL) && (ddr_spad_size >= required_ddr_spad_bytes);
}

// Build the HMX FlashAttention VTCM layout from precomputed host chunk params,
// defensively re-solving (Br, Bc, g_br, n_kv_blocks, n_threads, pipeline) against
// the DSP's authoritative vtcm_budget and effective unmasked_direct mode (e.g., when
// ddr_spad allocation failed and unmasked_direct fell back to standard VTCM softmax,
// or when host/DSP VTCM sizes diverge). Returns:
//   0 : precomputed params are valid and fit as-is
//   1 : re-solved params fit (outputs updated)
//  -1 : unsolvable within vtcm_budget (caller returns HTP_STATUS_VTCM_TOO_SMALL)
static inline int htp_fa_resolve_hmx_layout_for_vtcm(
    struct hmx_fa_vtcm_layout * L,
    uint32_t   G,
    uint32_t   DK_pad,
    uint32_t   DV_pad,
    uint32_t   qo_len,
    uint32_t   kv_len,
    bool       is_q_fp32,
    bool       has_mask,
    bool       has_sinks,
    uint32_t   n_heads,
    bool       unmasked_direct,
    uint32_t   max_threads,
    size_t     vtcm_budget,
    uint32_t * Br_io,
    uint32_t * Bc_io,
    uint32_t * g_br_io,
    uint32_t * n_kv_blocks_io,
    uint32_t * n_threads_io,
    bool     * pipeline_io
) {
    if (L) {
        memset(L, 0, sizeof(*L));
    }
    if (!L || !Br_io || !Bc_io || !g_br_io || !n_kv_blocks_io || !n_threads_io || !pipeline_io ||
        G == 0u || DK_pad == 0u || DV_pad == 0u || qo_len == 0u || kv_len == 0u ||
        n_heads == 0u || max_threads == 0u || vtcm_budget == 0u) {
        return -1;
    }

    const bool input_valid =
        (*Br_io > 0u) &&
        (*Bc_io > 0u) &&
        ((*Bc_io % HMX_FP16_TILE_N_COLS) == 0u) &&
        (*g_br_io == (uint32_t) hex_align_up((size_t) G * (*Br_io), HMX_FP16_TILE_N_ROWS)) &&
        (*n_kv_blocks_io == (kv_len + *Bc_io - 1u) / *Bc_io) &&
        (*n_threads_io > 0u) &&
        (*n_threads_io <= max_threads) &&
        (!(*pipeline_io) || (*n_kv_blocks_io >= FA_MIN_KV_BLOCKS && *n_threads_io >= 2u));

    if (input_valid) {
        hmx_fa_vtcm_layout_build_ex(
            L, G, DK_pad, DV_pad, *Br_io, *Bc_io, *n_threads_io, *pipeline_io,
            is_q_fp32, has_mask, has_sinks, n_heads, unmasked_direct);
        if (L->total_bytes <= vtcm_budget) {
            return 0;
        }
    }

    const uint32_t try_threads[2] = { max_threads, 1u };
    const int n_tries = (max_threads >= 2u) ? 2 : 1;

    for (int t = 0; t < n_tries; ++t) {
        const uint32_t cand_threads = try_threads[t];
        size_t new_Br = 0;
        size_t new_Bc = 0;
        if (hmx_fa_find_chunk_size_ex(
                &new_Br, &new_Bc, G, DK_pad, DV_pad, qo_len, kv_len,
                vtcm_budget, cand_threads, is_q_fp32, has_mask, has_sinks,
                n_heads, unmasked_direct) != 0) {
            continue;
        }
        if (new_Br == 0 || new_Bc == 0 || new_Br > UINT32_MAX || new_Bc > UINT32_MAX) {
            continue;
        }
        const uint32_t new_n_kv_blocks = (uint32_t) ((kv_len + new_Bc - 1u) / new_Bc);
        const bool     new_pipeline    = (new_n_kv_blocks >= FA_MIN_KV_BLOCKS && cand_threads >= 2u);
        const uint32_t new_n_threads   = new_pipeline ? cand_threads : 1u;
        const uint32_t new_g_br        = (uint32_t) hex_align_up((size_t) G * new_Br, HMX_FP16_TILE_N_ROWS);

        hmx_fa_vtcm_layout_build_ex(
            L, G, DK_pad, DV_pad, new_Br, new_Bc, new_n_threads, new_pipeline,
            is_q_fp32, has_mask, has_sinks, n_heads, unmasked_direct);
        if (L->total_bytes <= vtcm_budget) {
            *Br_io          = (uint32_t) new_Br;
            *Bc_io          = (uint32_t) new_Bc;
            *g_br_io        = new_g_br;
            *n_kv_blocks_io = new_n_kv_blocks;
            *n_threads_io   = new_n_threads;
            *pipeline_io    = new_pipeline;
            return 1;
        }
    }
    return -1;
}

#endif /* HTP_FLASH_ATTN_OPS_H && !HTP_V73_RESILIENCE_FA_H */

#ifdef __cplusplus
}
#endif
