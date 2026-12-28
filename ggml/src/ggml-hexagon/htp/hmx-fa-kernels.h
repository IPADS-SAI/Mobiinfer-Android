#ifndef HMX_FA_KERNELS_H
#define HMX_FA_KERNELS_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "hvx-utils.h"
#include "hmx-utils.h"
#include "hex-fastdiv.h"

// HMX-specific parameters, offsets and inner kernels for Flash Attention

// Scatter offsets for diagonal tile: entry[2i] = i*136, entry[2i+1] = i*136+6
// 136 = 4 * 32 + 8 = byte offset to diagonal in a 32x32 fp16 interleaved tile
static const int16_t d_tile_scatter_offsets[64] __attribute__((aligned(128))) = {
    0 * 136,  0 * 136 + 6,
    1 * 136,  1 * 136 + 6,
    2 * 136,  2 * 136 + 6,
    3 * 136,  3 * 136 + 6,
    4 * 136,  4 * 136 + 6,
    5 * 136,  5 * 136 + 6,
    6 * 136,  6 * 136 + 6,
    7 * 136,  7 * 136 + 6,
    8 * 136,  8 * 136 + 6,
    9 * 136,  9 * 136 + 6,
    10 * 136, 10 * 136 + 6,
    11 * 136, 11 * 136 + 6,
    12 * 136, 12 * 136 + 6,
    13 * 136, 13 * 136 + 6,
    14 * 136, 14 * 136 + 6,
    15 * 136, 15 * 136 + 6,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
};
// Inner HMX tile computation kernels

static inline void hmx_fa_qk_dot_tile(
    const __fp16 * row_tiles,
    const __fp16 * col_tiles,
    __fp16 *       out_tile,
    size_t         n_dot_tiles
) {
    if (n_dot_tiles == 2) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            :
            : "r"(2047),
              "r"(row_tiles + 0 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 0 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 1 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 1 * HMX_FP16_TILE_N_ELMS)
        );
    } else if (n_dot_tiles == 3) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            HMX_LOAD_MPY_F16("%5", "%6", "%0")
            :
            : "r"(2047),
              "r"(row_tiles + 0 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 0 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 1 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 1 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 2 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 2 * HMX_FP16_TILE_N_ELMS)
        );
    } else if (n_dot_tiles == 4) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            HMX_LOAD_MPY_F16("%5", "%6", "%0")
            HMX_LOAD_MPY_F16("%7", "%8", "%0")
            :
            : "r"(2047),
              "r"(row_tiles + 0 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 0 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 1 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 1 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 2 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 2 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 3 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 3 * HMX_FP16_TILE_N_ELMS)
        );
    } else if (n_dot_tiles == 8) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            HMX_LOAD_MPY_F16("%5", "%6", "%0")
            HMX_LOAD_MPY_F16("%7", "%8", "%0")
            HMX_LOAD_MPY_F16("%9", "%10", "%0")
            HMX_LOAD_MPY_F16("%11", "%12", "%0")
            HMX_LOAD_MPY_F16("%13", "%14", "%0")
            HMX_LOAD_MPY_F16("%15", "%16", "%0")
            :
            : "r"(2047),
              "r"(row_tiles + 0 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 0 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 1 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 1 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 2 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 2 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 3 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 3 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 4 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 4 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 5 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 5 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 6 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 6 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 7 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 7 * HMX_FP16_TILE_N_ELMS)
        );
    } else {
        for (size_t k = 0; k < n_dot_tiles; ++k) {
            asm volatile(
                HMX_LOAD_MPY_F16("%1", "%2", "%0")
                :
                : "r"(2047), "r"(row_tiles), "r"(col_tiles)
            );
            row_tiles += HMX_FP16_TILE_N_ELMS;
            col_tiles += HMX_FP16_TILE_N_ELMS;
        }
    }
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(out_tile), "r"(0)
        : "memory"
    );
}

static inline void hmx_fa_o_update_tile(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    size_t         n_col_tiles
) {
    asm volatile(
        HMX_LOAD_MPY_F16("%1", "%2", "%0")
        :
        : "r"(2047), "r"(d_diag), "r"(o_rc)
    );
    if (n_col_tiles == 2) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            :
            : "r"(2047),
              "r"(p_tile_in + 0 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 0 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 1 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 1 * HMX_FP16_TILE_N_ELMS)
        );
    } else if (n_col_tiles == 4) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            HMX_LOAD_MPY_F16("%5", "%6", "%0")
            HMX_LOAD_MPY_F16("%7", "%8", "%0")
            :
            : "r"(2047),
              "r"(p_tile_in + 0 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 0 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 1 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 1 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 2 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 2 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 3 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 3 * HMX_FP16_TILE_N_ELMS)
        );
    } else if (n_col_tiles == 8) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            HMX_LOAD_MPY_F16("%5", "%6", "%0")
            HMX_LOAD_MPY_F16("%7", "%8", "%0")
            HMX_LOAD_MPY_F16("%9", "%10", "%0")
            HMX_LOAD_MPY_F16("%11", "%12", "%0")
            HMX_LOAD_MPY_F16("%13", "%14", "%0")
            HMX_LOAD_MPY_F16("%15", "%16", "%0")
            :
            : "r"(2047),
              "r"(p_tile_in + 0 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 0 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 1 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 1 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 2 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 2 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 3 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 3 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 4 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 4 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 5 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 5 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 6 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 6 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 7 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 7 * HMX_FP16_TILE_N_ELMS)
        );
    } else {
        size_t k = 0;
        for (; k + 4 <= n_col_tiles; k += 4) {
            asm volatile(
                HMX_LOAD_MPY_F16("%1", "%2", "%0")
                HMX_LOAD_MPY_F16("%3", "%4", "%0")
                HMX_LOAD_MPY_F16("%5", "%6", "%0")
                HMX_LOAD_MPY_F16("%7", "%8", "%0")
                :
                : "r"(2047),
                  "r"(p_tile_in + 0 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 0 * HMX_FP16_TILE_N_ELMS),
                  "r"(p_tile_in + 1 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 1 * HMX_FP16_TILE_N_ELMS),
                  "r"(p_tile_in + 2 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 2 * HMX_FP16_TILE_N_ELMS),
                  "r"(p_tile_in + 3 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 3 * HMX_FP16_TILE_N_ELMS)
            );
            p_tile_in += 4 * HMX_FP16_TILE_N_ELMS;
            v_tile_in += 4 * HMX_FP16_TILE_N_ELMS;
        }
        for (; k < n_col_tiles; ++k) {
            asm volatile(
                HMX_LOAD_MPY_F16("%1", "%2", "%0")
                :
                : "r"(2047), "r"(p_tile_in), "r"(v_tile_in)
            );
            p_tile_in += HMX_FP16_TILE_N_ELMS;
            v_tile_in += HMX_FP16_TILE_N_ELMS;
        }
    }
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(o_tile_out), "r"(0)
        : "memory"
    );
}

static inline void hmx_fa_o_norm_tile(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    __fp16 *       o_out
) {
    asm volatile(
        HMX_LOAD_MPY_F16("%1", "%2", "%0")
        :
        : "r"(2047), "r"(d_diag), "r"(o_rc)
    );
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(o_out), "r"(0)
        : "memory"
    );
}

static inline void hmx_fa_q_prep_fp32_d2(
    __fp16 * vtcm_q_tiles, const uint8_t * temp_q_vtcm,
    size_t start, size_t end, size_t g_rows_end,
    size_t DK, size_t G, size_t n_rows_q,
    const struct fastdiv_values * div_G, bool q_transposed
) {
    for (size_t r = start; r < end; r += 2) {
        size_t   r0       = r / HMX_FP16_TILE_N_ROWS;
        size_t   r1       = r % HMX_FP16_TILE_N_ROWS;
        __fp16 * out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

        if (r >= g_rows_end) {
            ((HVX_Vector *) (out_base + 0 * HMX_FP16_TILE_N_ELMS))[r1 / 2] = Q6_V_vzero();
            ((HVX_Vector *) (out_base + 1 * HMX_FP16_TILE_N_ELMS))[r1 / 2] = Q6_V_vzero();
            continue;
        }

        const size_t q_idx0 = fastdiv(r + 0, div_G);
        const size_t h_idx0 = fastmodulo(r + 0, G, div_G);
        const size_t q_idx1 = fastdiv(r + 1, div_G);
        const size_t h_idx1 = fastmodulo(r + 1, G, div_G);

        const size_t offset0 = q_transposed ? (h_idx0 * n_rows_q + q_idx0) : (q_idx0 * G + h_idx0);
        const size_t offset1 = q_transposed ? (h_idx1 * n_rows_q + q_idx1) : (q_idx1 * G + h_idx1);

        const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * DK * sizeof(float));
        const HVX_Vector * pv_in1 = (r + 1 < g_rows_end)
            ? (const HVX_Vector *) (temp_q_vtcm + offset1 * DK * sizeof(float))
            : NULL;

        {
            HVX_Vector v0 = pv_in0[0];
            HVX_Vector v1 = pv_in1 ? pv_in1[0] : Q6_V_vzero();
            HVX_Vector v_hf = hvx_vec_f32_to_f16_shuff(v0, v1);
            ((HVX_Vector *) (out_base + 0 * HMX_FP16_TILE_N_ELMS))[r1 / 2] = v_hf;
        }
        {
            HVX_Vector v0 = pv_in0[1];
            HVX_Vector v1 = pv_in1 ? pv_in1[1] : Q6_V_vzero();
            HVX_Vector v_hf = hvx_vec_f32_to_f16_shuff(v0, v1);
            ((HVX_Vector *) (out_base + 1 * HMX_FP16_TILE_N_ELMS))[r1 / 2] = v_hf;
        }
    }
}

static inline void hmx_fa_q_prep_fp32_d4(
    __fp16 * vtcm_q_tiles, const uint8_t * temp_q_vtcm,
    size_t start, size_t end, size_t g_rows_end,
    size_t DK, size_t G, size_t n_rows_q,
    const struct fastdiv_values * div_G, bool q_transposed
) {
    for (size_t r = start; r < end; r += 2) {
        size_t   r0       = r / HMX_FP16_TILE_N_ROWS;
        size_t   r1       = r % HMX_FP16_TILE_N_ROWS;
        __fp16 * out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

        if (r >= g_rows_end) {
            for (uint32_t d = 0; d < 4; ++d) {
                ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS))[r1 / 2] = Q6_V_vzero();
            }
            continue;
        }

        const size_t q_idx0 = fastdiv(r + 0, div_G);
        const size_t h_idx0 = fastmodulo(r + 0, G, div_G);
        const size_t q_idx1 = fastdiv(r + 1, div_G);
        const size_t h_idx1 = fastmodulo(r + 1, G, div_G);

        const size_t offset0 = q_transposed ? (h_idx0 * n_rows_q + q_idx0) : (q_idx0 * G + h_idx0);
        const size_t offset1 = q_transposed ? (h_idx1 * n_rows_q + q_idx1) : (q_idx1 * G + h_idx1);

        const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * DK * sizeof(float));
        const HVX_Vector * pv_in1 = (r + 1 < g_rows_end)
            ? (const HVX_Vector *) (temp_q_vtcm + offset1 * DK * sizeof(float))
            : NULL;

        for (uint32_t d = 0; d < 4; ++d) {
            HVX_Vector v0 = pv_in0[d];
            HVX_Vector v1 = pv_in1 ? pv_in1[d] : Q6_V_vzero();
            HVX_Vector v_hf = hvx_vec_f32_to_f16_shuff(v0, v1);
            ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS))[r1 / 2] = v_hf;
        }
    }
}

static inline void hmx_fa_q_prep_fp32(
    __fp16 * vtcm_q_tiles, const uint8_t * temp_q_vtcm,
    size_t start, size_t end, size_t g_rows_end,
    size_t DK, size_t G, size_t n_rows_q,
    const struct fastdiv_values * div_G, uint32_t d_limit, bool q_transposed
) {
    for (size_t r = start; r < end; r += 2) {
        size_t   r0       = r / HMX_FP16_TILE_N_ROWS;
        size_t   r1       = r % HMX_FP16_TILE_N_ROWS;
        __fp16 * out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

        if (r >= g_rows_end) {
            for (uint32_t d = 0; d < d_limit; ++d) {
                ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS))[r1 / 2] = Q6_V_vzero();
            }
            continue;
        }

        const size_t q_idx0 = fastdiv(r + 0, div_G);
        const size_t h_idx0 = fastmodulo(r + 0, G, div_G);
        const size_t q_idx1 = fastdiv(r + 1, div_G);
        const size_t h_idx1 = fastmodulo(r + 1, G, div_G);

        const size_t offset0 = q_transposed ? (h_idx0 * n_rows_q + q_idx0) : (q_idx0 * G + h_idx0);
        const size_t offset1 = q_transposed ? (h_idx1 * n_rows_q + q_idx1) : (q_idx1 * G + h_idx1);

        const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * DK * sizeof(float));
        const HVX_Vector * pv_in1 = (r + 1 < g_rows_end)
            ? (const HVX_Vector *) (temp_q_vtcm + offset1 * DK * sizeof(float))
            : NULL;

        for (uint32_t d = 0; d < d_limit; ++d) {
            HVX_Vector v0   = pv_in0[d];
            HVX_Vector v1   = pv_in1 ? pv_in1[d] : Q6_V_vzero();
            HVX_Vector v_hf = hvx_vec_f32_to_f16_shuff(v0, v1);

            HVX_Vector * out_tile = (HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS);
            out_tile[r1 / 2]      = v_hf;
        }
    }
}

static inline void hmx_fa_q_prep_fp16_d1(
    __fp16 * vtcm_q_tiles, const uint8_t * temp_q_vtcm,
    size_t start, size_t end, size_t g_rows_end,
    size_t DK, size_t G, size_t n_rows_q,
    const struct fastdiv_values * div_G, bool q_transposed
) {
    for (size_t r = start; r < end; r += 2) {
        size_t   r0       = r / HMX_FP16_TILE_N_ROWS;
        size_t   r1       = r % HMX_FP16_TILE_N_ROWS;
        __fp16 * out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

        if (r >= g_rows_end) {
            __fp16 *     out_dtile = out_base + 0 * HMX_FP16_TILE_N_ELMS * 2;
            HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1 / 2;
            HVX_Vector * pv_out1   = pv_out0 + 16;
            *pv_out0 = Q6_V_vzero();
            *pv_out1 = Q6_V_vzero();
            continue;
        }

        const size_t q_idx0 = fastdiv(r + 0, div_G);
        const size_t h_idx0 = fastmodulo(r + 0, G, div_G);
        const size_t q_idx1 = fastdiv(r + 1, div_G);
        const size_t h_idx1 = fastmodulo(r + 1, G, div_G);

        const size_t offset0 = q_transposed ? (h_idx0 * n_rows_q + q_idx0) : (q_idx0 * G + h_idx0);
        const size_t offset1 = q_transposed ? (h_idx1 * n_rows_q + q_idx1) : (q_idx1 * G + h_idx1);

        const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * DK * sizeof(__fp16));
        const HVX_Vector * pv_in1 = (r + 1 < g_rows_end)
            ? (const HVX_Vector *) (temp_q_vtcm + offset1 * DK * sizeof(__fp16))
            : NULL;

        HVX_Vector     v0 = pv_in0[0];
        HVX_Vector     v1 = pv_in1 ? pv_in1[0] : Q6_V_vzero();
        HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);

        __fp16 *     out_dtile = out_base + 0 * HMX_FP16_TILE_N_ELMS * 2;
        HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1 / 2;
        HVX_Vector * pv_out1   = pv_out0 + 16;

        *pv_out0 = Q6_V_lo_W(vp);
        *pv_out1 = Q6_V_hi_W(vp);
    }
}

static inline void hmx_fa_q_prep_fp16_d2(
    __fp16 * vtcm_q_tiles, const uint8_t * temp_q_vtcm,
    size_t start, size_t end, size_t g_rows_end,
    size_t DK, size_t G, size_t n_rows_q,
    const struct fastdiv_values * div_G, bool q_transposed
) {
    for (size_t r = start; r < end; r += 2) {
        size_t   r0       = r / HMX_FP16_TILE_N_ROWS;
        size_t   r1       = r % HMX_FP16_TILE_N_ROWS;
        __fp16 * out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

        if (r >= g_rows_end) {
            for (uint32_t d = 0; d < 2; ++d) {
                __fp16 *     out_dtile = out_base + d * HMX_FP16_TILE_N_ELMS * 2;
                HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1 / 2;
                HVX_Vector * pv_out1   = pv_out0 + 16;
                *pv_out0 = Q6_V_vzero();
                *pv_out1 = Q6_V_vzero();
            }
            continue;
        }

        const size_t q_idx0 = fastdiv(r + 0, div_G);
        const size_t h_idx0 = fastmodulo(r + 0, G, div_G);
        const size_t q_idx1 = fastdiv(r + 1, div_G);
        const size_t h_idx1 = fastmodulo(r + 1, G, div_G);

        const size_t offset0 = q_transposed ? (h_idx0 * n_rows_q + q_idx0) : (q_idx0 * G + h_idx0);
        const size_t offset1 = q_transposed ? (h_idx1 * n_rows_q + q_idx1) : (q_idx1 * G + h_idx1);

        const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * DK * sizeof(__fp16));
        const HVX_Vector * pv_in1 = (r + 1 < g_rows_end)
            ? (const HVX_Vector *) (temp_q_vtcm + offset1 * DK * sizeof(__fp16))
            : NULL;

        {
            HVX_Vector     v0 = pv_in0[0];
            HVX_Vector     v1 = pv_in1 ? pv_in1[0] : Q6_V_vzero();
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);

            __fp16 *     out_dtile = out_base + 0 * HMX_FP16_TILE_N_ELMS * 2;
            HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1 / 2;
            HVX_Vector * pv_out1   = pv_out0 + 16;

            *pv_out0 = Q6_V_lo_W(vp);
            *pv_out1 = Q6_V_hi_W(vp);
        }
        {
            HVX_Vector     v0 = pv_in0[1];
            HVX_Vector     v1 = pv_in1 ? pv_in1[1] : Q6_V_vzero();
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);

            __fp16 *     out_dtile = out_base + 1 * HMX_FP16_TILE_N_ELMS * 2;
            HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1 / 2;
            HVX_Vector * pv_out1   = pv_out0 + 16;

            *pv_out0 = Q6_V_lo_W(vp);
            *pv_out1 = Q6_V_hi_W(vp);
        }
    }
}

static inline void hmx_fa_q_prep_fp16(
    __fp16 * vtcm_q_tiles, const uint8_t * temp_q_vtcm,
    size_t start, size_t end, size_t g_rows_end,
    size_t DK, size_t G, size_t n_rows_q,
    const struct fastdiv_values * div_G, uint32_t d_limit, bool q_transposed
) {
    for (size_t r = start; r < end; r += 2) {
        size_t   r0       = r / HMX_FP16_TILE_N_ROWS;
        size_t   r1       = r % HMX_FP16_TILE_N_ROWS;
        __fp16 * out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

        if (r >= g_rows_end) {
            for (uint32_t d = 0; d < d_limit; ++d) {
                __fp16 *     out_dtile = out_base + d * HMX_FP16_TILE_N_ELMS * 2;
                HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1 / 2;
                HVX_Vector * pv_out1   = pv_out0 + 16;
                *pv_out0 = Q6_V_vzero();
                *pv_out1 = Q6_V_vzero();
            }
            continue;
        }

        const size_t q_idx0 = fastdiv(r + 0, div_G);
        const size_t h_idx0 = fastmodulo(r + 0, G, div_G);
        const size_t q_idx1 = fastdiv(r + 1, div_G);
        const size_t h_idx1 = fastmodulo(r + 1, G, div_G);

        const size_t offset0 = q_transposed ? (h_idx0 * n_rows_q + q_idx0) : (q_idx0 * G + h_idx0);
        const size_t offset1 = q_transposed ? (h_idx1 * n_rows_q + q_idx1) : (q_idx1 * G + h_idx1);

        const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * DK * sizeof(__fp16));
        const HVX_Vector * pv_in1 = (r + 1 < g_rows_end)
            ? (const HVX_Vector *) (temp_q_vtcm + offset1 * DK * sizeof(__fp16))
            : NULL;

        for (uint32_t d = 0; d < d_limit; ++d) {
            HVX_Vector     v0 = pv_in0[d];
            HVX_Vector     v1 = pv_in1 ? pv_in1[d] : Q6_V_vzero();
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);

            __fp16 *     out_dtile = out_base + d * HMX_FP16_TILE_N_ELMS * 2;
            HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1 / 2;
            HVX_Vector * pv_out1   = pv_out0 + 16;

            *pv_out0 = Q6_V_lo_W(vp);
            *pv_out1 = Q6_V_hi_W(vp);
        }
    }
}


// Head-dim-padded Q-prep (f32). Used when DK is not a multiple of 64.
static inline void hmx_fa_q_prep_fp32_pad(__fp16 *                      vtcm_q_tiles,
                                          const uint8_t *               temp_q_vtcm,
                                          size_t                        start,
                                          size_t                        end,
                                          size_t                        g_rows_end,
                                          size_t                        dk_in,
                                          size_t                        dk_out,
                                          size_t                        G,
                                          size_t                        n_rows_q,
                                          const struct fastdiv_values * div_G,
                                          bool                          q_transposed) {
    const uint32_t n_out_tiles = (uint32_t) (dk_out / 32);
    for (size_t r = start; r < end; r += 2) {
        size_t   r0       = r / HMX_FP16_TILE_N_ROWS;
        size_t   r1       = r % HMX_FP16_TILE_N_ROWS;
        __fp16 * out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * dk_out;

        if (r >= g_rows_end) {
            for (uint32_t d = 0; d < n_out_tiles; ++d) {
                ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS))[r1 / 2] = Q6_V_vzero();
            }
            continue;
        }

        const size_t q_idx0 = fastdiv(r + 0, div_G);
        const size_t h_idx0 = fastmodulo(r + 0, G, div_G);
        const size_t q_idx1 = fastdiv(r + 1, div_G);
        const size_t h_idx1 = fastmodulo(r + 1, G, div_G);

        const size_t offset0 = q_transposed ? (h_idx0 * n_rows_q + q_idx0) : (q_idx0 * G + h_idx0);
        const size_t offset1 = q_transposed ? (h_idx1 * n_rows_q + q_idx1) : (q_idx1 * G + h_idx1);

        const HVX_UVector * pv_in0 = (const HVX_UVector *) (temp_q_vtcm + offset0 * dk_in * sizeof(float));
        const HVX_UVector * pv_in1 = (r + 1 < g_rows_end) ? (const HVX_UVector *) (temp_q_vtcm + offset1 * dk_in * sizeof(float)) : NULL;

        for (uint32_t d = 0; d < n_out_tiles; ++d) {
            HVX_Vector * out_tile   = (HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS);
            const size_t base_lane  = (size_t) d * 32;
            const size_t real_lanes = (base_lane < dk_in) ? hex_smin(32, dk_in - base_lane) : 0;

            if (real_lanes == 0) {
                out_tile[r1 / 2] = Q6_V_vzero();
                continue;
            }

            HVX_Vector v0 = pv_in0[d];
            HVX_Vector v1 = pv_in1 ? pv_in1[d] : Q6_V_vzero();
            if (real_lanes < 32) {
                // Straddle tile: keep the first real_lanes floats, zero the padded tail so
                // the packed f16 lanes beyond DK are zero.
                const HVX_VectorPred keep = Q6_Q_vsetq_R((uint32_t) (real_lanes * sizeof(float)));
                v0                        = Q6_V_vmux_QVV(keep, v0, Q6_V_vzero());
                v1                        = Q6_V_vmux_QVV(keep, v1, Q6_V_vzero());
            }
            out_tile[r1 / 2] = hvx_vec_f32_to_f16_shuff(v0, v1);
        }
    }
}

// Head-dim-padded Q-prep (f16). Used when DK is not a multiple of 64.
static inline void hmx_fa_q_prep_fp16_pad(__fp16 *                      vtcm_q_tiles,
                                          const uint8_t *               temp_q_vtcm,
                                          size_t                        start,
                                          size_t                        end,
                                          size_t                        g_rows_end,
                                          size_t                        dk_in,
                                          size_t                        dk_out,
                                          size_t                        G,
                                          size_t                        n_rows_q,
                                          const struct fastdiv_values * div_G,
                                          bool                          q_transposed) {
    const uint32_t n_out_pairs = (uint32_t) (dk_out / 64);
    const bool     has_odd32   = ((dk_out & 32u) != 0u);
    for (size_t r = start; r < end; r += 2) {
        size_t   r0       = r / HMX_FP16_TILE_N_ROWS;
        size_t   r1       = r % HMX_FP16_TILE_N_ROWS;
        __fp16 * out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * dk_out;

        if (r >= g_rows_end) {
            for (uint32_t d = 0; d < n_out_pairs; ++d) {
                __fp16 *     out_dtile = out_base + d * HMX_FP16_TILE_N_ELMS * 2;
                HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1 / 2;
                HVX_Vector * pv_out1   = pv_out0 + 16;
                *pv_out0               = Q6_V_vzero();
                *pv_out1               = Q6_V_vzero();
            }
            if (has_odd32) {
                __fp16 *     out_tile = out_base + n_out_pairs * HMX_FP16_TILE_N_ELMS * 2;
                HVX_Vector * pv_out0  = ((HVX_Vector *) out_tile) + r1 / 2;
                *pv_out0              = Q6_V_vzero();
            }
            continue;
        }

        const size_t q_idx0 = fastdiv(r + 0, div_G);
        const size_t h_idx0 = fastmodulo(r + 0, G, div_G);
        const size_t q_idx1 = fastdiv(r + 1, div_G);
        const size_t h_idx1 = fastmodulo(r + 1, G, div_G);

        const size_t offset0 = q_transposed ? (h_idx0 * n_rows_q + q_idx0) : (q_idx0 * G + h_idx0);
        const size_t offset1 = q_transposed ? (h_idx1 * n_rows_q + q_idx1) : (q_idx1 * G + h_idx1);

        const HVX_UVector * pv_in0 = (const HVX_UVector *) (temp_q_vtcm + offset0 * dk_in * sizeof(__fp16));
        const HVX_UVector * pv_in1 = (r + 1 < g_rows_end) ? (const HVX_UVector *) (temp_q_vtcm + offset1 * dk_in * sizeof(__fp16)) : NULL;

        for (uint32_t d = 0; d < n_out_pairs; ++d) {
            __fp16 *     out_dtile = out_base + d * HMX_FP16_TILE_N_ELMS * 2;
            HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1 / 2;
            HVX_Vector * pv_out1   = pv_out0 + 16;

            const size_t base_lane  = (size_t) d * 64;
            const size_t real_lanes = (base_lane < dk_in) ? hex_smin(64, dk_in - base_lane) : 0;

            if (real_lanes == 0) {
                *pv_out0 = Q6_V_vzero();
                *pv_out1 = Q6_V_vzero();
                continue;
            }

            HVX_Vector v0 = pv_in0[d];
            HVX_Vector v1 = pv_in1 ? pv_in1[d] : Q6_V_vzero();
            if (real_lanes < 64) {
                const HVX_VectorPred keep = Q6_Q_vsetq_R((uint32_t) (real_lanes * sizeof(__fp16)));
                v0                        = Q6_V_vmux_QVV(keep, v0, Q6_V_vzero());
                v1                        = Q6_V_vmux_QVV(keep, v1, Q6_V_vzero());
            }
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
            *pv_out0          = Q6_V_lo_W(vp);
            *pv_out1          = Q6_V_hi_W(vp);
        }
        if (has_odd32) {
            __fp16 *     out_tile   = out_base + n_out_pairs * HMX_FP16_TILE_N_ELMS * 2;
            HVX_Vector * pv_out0    = ((HVX_Vector *) out_tile) + r1 / 2;
            const size_t base_lane  = (size_t) n_out_pairs * 64;
            const size_t real_lanes = (base_lane < dk_in) ? hex_smin(32, dk_in - base_lane) : 0;
            if (real_lanes == 0) {
                *pv_out0 = Q6_V_vzero();
            } else {
                HVX_Vector v0 = pv_in0[n_out_pairs];
                HVX_Vector v1 = pv_in1 ? pv_in1[n_out_pairs] : Q6_V_vzero();
                if (real_lanes < 32) {
                    const HVX_VectorPred keep = Q6_Q_vsetq_R((uint32_t) (real_lanes * sizeof(__fp16)));
                    v0                        = Q6_V_vmux_QVV(keep, v0, Q6_V_vzero());
                    v1                        = Q6_V_vmux_QVV(keep, v1, Q6_V_vzero());
                }
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
                *pv_out0          = Q6_V_lo_W(vp);
            }
        }
    }
}

static inline void hmx_fa_q_prep_fallback(
    __fp16 * vtcm_q_tiles, uintptr_t q_data,
    size_t q_nb1, size_t q_nb2, size_t q_nb3,
    uint32_t q_start, uint32_t kv_head, uint32_t ib3,
    size_t start, size_t end, size_t n_rows_g,
    size_t G, size_t dk_in, size_t dk_out, bool is_q_fp32,
    const struct fastdiv_values * div_G
) {
    for (size_t r = start; r < end; r += 2) {
        const size_t q_idx0 = fastdiv(r + 0, div_G);
        const size_t h_idx0 = fastmodulo(r + 0, G, div_G);
        const size_t q_idx1 = fastdiv(r + 1, div_G);
        const size_t h_idx1 = fastmodulo(r + 1, G, div_G);

        const uint8_t * q_ptr0 = (r + 0 < n_rows_g) ? ((const uint8_t *) q_data + (q_start + q_idx0) * q_nb1 +
                                                      (kv_head * G + h_idx0) * q_nb2 + ib3 * q_nb3) :
                                                      NULL;
        const uint8_t * q_ptr1 = (r + 1 < n_rows_g) ? ((const uint8_t *) q_data + (q_start + q_idx1) * q_nb1 +
                                                      (kv_head * G + h_idx1) * q_nb2 + ib3 * q_nb3) :
                                                      NULL;

        size_t   r0       = r / HMX_FP16_TILE_N_ROWS;
        size_t   r1       = r % HMX_FP16_TILE_N_ROWS;
        __fp16 * out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * dk_out;

        if (is_q_fp32) {
            const HVX_UVector * pv_in0 = q_ptr0 ? (const HVX_UVector *) q_ptr0 : NULL;
            const HVX_UVector * pv_in1 = q_ptr1 ? (const HVX_UVector *) q_ptr1 : NULL;

            for (uint32_t d = 0; d < dk_out / 32; ++d) {
                HVX_Vector * out_tile   = (HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS);
                const size_t base_lane  = (size_t) d * 32;
                const size_t real_lanes = (base_lane < dk_in) ? hex_smin(32, dk_in - base_lane) : 0;

                if (real_lanes == 0) {
                    out_tile[r1 / 2] = Q6_V_vzero();
                    continue;
                }
                HVX_Vector v0 = pv_in0 ? pv_in0[d] : Q6_V_vzero();
                HVX_Vector v1 = pv_in1 ? pv_in1[d] : Q6_V_vzero();
                if (real_lanes < 32) {
                    const HVX_VectorPred keep = Q6_Q_vsetq_R((uint32_t) (real_lanes * sizeof(float)));
                    v0 = Q6_V_vmux_QVV(keep, v0, Q6_V_vzero());
                    v1 = Q6_V_vmux_QVV(keep, v1, Q6_V_vzero());
                }
                out_tile[r1 / 2] = hvx_vec_f32_to_f16_shuff(v0, v1);
            }
        } else {
            const HVX_UVector * pv_in0 = q_ptr0 ? (const HVX_UVector *) q_ptr0 : NULL;
            const HVX_UVector * pv_in1 = q_ptr1 ? (const HVX_UVector *) q_ptr1 : NULL;

            const uint32_t n_out_pairs = (uint32_t) (dk_out / 64);
            for (uint32_t d = 0; d < n_out_pairs; ++d) {
                __fp16 *     out_dtile = out_base + d * HMX_FP16_TILE_N_ELMS * 2;
                HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1 / 2;
                HVX_Vector * pv_out1   = pv_out0 + 16;

                const size_t base_lane  = (size_t) d * 64;
                const size_t real_lanes = (base_lane < dk_in) ? hex_smin(64, dk_in - base_lane) : 0;

                if (real_lanes == 0) {
                    *pv_out0 = Q6_V_vzero();
                    *pv_out1 = Q6_V_vzero();
                    continue;
                }
                HVX_Vector v0 = pv_in0 ? pv_in0[d] : Q6_V_vzero();
                HVX_Vector v1 = pv_in1 ? pv_in1[d] : Q6_V_vzero();
                if (real_lanes < 64) {
                    const HVX_VectorPred keep = Q6_Q_vsetq_R((uint32_t) (real_lanes * sizeof(__fp16)));
                    v0 = Q6_V_vmux_QVV(keep, v0, Q6_V_vzero());
                    v1 = Q6_V_vmux_QVV(keep, v1, Q6_V_vzero());
                }
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
                *pv_out0 = Q6_V_lo_W(vp);
                *pv_out1 = Q6_V_hi_W(vp);
            }
            if ((dk_out & 32u) != 0u) {
                __fp16 *     out_tile   = out_base + n_out_pairs * HMX_FP16_TILE_N_ELMS * 2;
                HVX_Vector * pv_out0    = ((HVX_Vector *) out_tile) + r1 / 2;
                const size_t base_lane  = (size_t) n_out_pairs * 64;
                const size_t real_lanes = (base_lane < dk_in) ? hex_smin(32, dk_in - base_lane) : 0;
                if (real_lanes == 0) {
                    *pv_out0 = Q6_V_vzero();
                } else {
                    HVX_Vector v0 = pv_in0 ? pv_in0[n_out_pairs] : Q6_V_vzero();
                    HVX_Vector v1 = pv_in1 ? pv_in1[n_out_pairs] : Q6_V_vzero();
                    if (real_lanes < 32) {
                        const HVX_VectorPred keep = Q6_Q_vsetq_R((uint32_t) (real_lanes * sizeof(__fp16)));
                        v0 = Q6_V_vmux_QVV(keep, v0, Q6_V_vzero());
                        v1 = Q6_V_vmux_QVV(keep, v1, Q6_V_vzero());
                    }
                    HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
                    *pv_out0 = Q6_V_lo_W(vp);
                }
            }
        }
    }
}

#ifdef HVX_QUANT_H

// Fused single-pass Q8_0 dequant + transpose scatter into HMX K tiles [n_col_tiles][n_k_tiles][1024].
// Eliminates the intermediate FP16 VTCM write+read round-trip when DK == DK_pad (DK % 64 == 0).
static inline void hmx_fa_interleave_k_q8_0_to_tiles(
        __fp16 * restrict vtcm_dst,
        const uint8_t * restrict vtcm_src,
        uint32_t n_cols,
        uint32_t k,
        size_t src_stride_bytes,
        uint32_t start_row,
        uint32_t end_row) {
    assert(k > 0 && (k % 64u) == 0);
    assert((start_row & 1u) == 0);

    const uint32_t       orig_start_row = start_row;
    const uint32_t       n_k_tiles      = k / HMX_FP16_TILE_N_COLS;
    const HVX_Vector     v_scat_base = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector     v_scat_step = Q6_V_vsplat_R(4);
    const size_t         pair_region = (size_t) (2 * HMX_FP16_TILE_SIZE - 1);
    const size_t         dst_step    = 2 * (size_t) HMX_FP16_TILE_N_ELMS;
    const HVX_Vector     ctrl_qs     = hvx_vmem(hvx_q8_0_ctrl_qs012);
    const HVX_Vector     ctrl_s01    = hvx_vmem(hvx_q8_0_ctrl_s01);
    const HVX_Vector     ctrl_s23    = hvx_vmem(hvx_q8_0_ctrl_s23);
    const HVX_VectorPred q96         = Q6_Q_vsetq_R(96);

    if (k == 256u && (((uintptr_t) vtcm_src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 384u) {
        const uint32_t valid_end = (end_row < n_cols) ? end_row : n_cols;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2) {
            const uint32_t   ct      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t   local_r = r % HMX_FP16_TILE_N_ROWS;
            const HVX_Vector v_off0  = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4)));
            const HVX_Vector v_off1  = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            __fp16 * tile_base       = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

            const HVX_Vector * vp0 = (const HVX_Vector *) (vtcm_src + r * src_stride_bytes);
            const HVX_Vector * vp1 = (const HVX_Vector *) (vtcm_src + (r + 1) * src_stride_bytes);
            const HVX_Vector w0a = vp0[0], w1a = vp0[1], w2a = vp0[2];
            const HVX_Vector w0b = vp1[0], w1b = vp1[1], w2b = vp1[2];

            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q8_0_4blk_f16_vecs(w0a, Q6_V_valign_VVR(w1a, w0a, 8), ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
            hvx_dequantize_q8_0_4blk_f16_vecs(w0b, Q6_V_valign_VVR(w1b, w0b, 8), ctrl_qs, ctrl_s01, ctrl_s23, q96, &b0, &b1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            tile_base += dst_step;
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
            tile_base += dst_step;

            hvx_dequantize_q8_0_4blk_f16_vecs(Q6_V_valign_VVR(w2a, w1a, 8), Q6_V_valign_VVR(w2a, w1a, 16),
                                              ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
            hvx_dequantize_q8_0_4blk_f16_vecs(Q6_V_valign_VVR(w2b, w1b, 8), Q6_V_valign_VVR(w2b, w1b, 16),
                                              ctrl_qs, ctrl_s01, ctrl_s23, q96, &b0, &b1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            tile_base += dst_step;
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
        }
        start_row = pair_end;
    } else if (k == 128u && (((uintptr_t) vtcm_src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 256u) {
        const uint32_t valid_end = (end_row < n_cols) ? end_row : n_cols;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2) {
            const uint32_t   ct      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t   local_r = r % HMX_FP16_TILE_N_ROWS;
            const HVX_Vector v_off0  = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4)));
            const HVX_Vector v_off1  = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            __fp16 * tile_base       = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

            const HVX_Vector * vp0 = (const HVX_Vector *) (vtcm_src + r * src_stride_bytes);
            const HVX_Vector * vp1 = (const HVX_Vector *) (vtcm_src + (r + 1) * src_stride_bytes);
            const HVX_Vector w0a = vp0[0], w1a = vp0[1];
            const HVX_Vector w0b = vp1[0], w1b = vp1[1];

            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q8_0_4blk_f16_vecs(w0a, Q6_V_valign_VVR(w1a, w0a, 8), ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
            hvx_dequantize_q8_0_4blk_f16_vecs(w0b, Q6_V_valign_VVR(w1b, w0b, 8), ctrl_qs, ctrl_s01, ctrl_s23, q96, &b0, &b1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            tile_base += dst_step;
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
        }
        start_row = pair_end;
    }

    for (uint32_t r = start_row; r < end_row; r += 2) {
        const uint32_t   ct             = r / HMX_FP16_TILE_N_ROWS;
        const uint32_t   local_r        = r % HMX_FP16_TILE_N_ROWS;
        const bool       row0_valid     = r < n_cols;
        const bool       next_row_valid = (r + 1) < end_row && (r + 1) < n_cols;
        const HVX_Vector v_off0         = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4)));
        const HVX_Vector v_off1         = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);

        __fp16 * tile_base = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

        if (row0_valid && next_row_valid) {
            const uint8_t * p0 = vtcm_src + r * src_stride_bytes;
            const uint8_t * p1 = p0 + src_stride_bytes;
            uint32_t d = 0;
            for (; d + 128 <= k; d += 128) {
                HVX_Vector a0, a1, b0, b1;
                hvx_dequantize_q8_0_4blk_f16(p0, ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
                hvx_dequantize_q8_0_4blk_f16(p1, ctrl_qs, ctrl_s01, ctrl_s23, q96, &b0, &b1);
                p0 += 4 * sizeof(block_q8_0);
                p1 += 4 * sizeof(block_q8_0);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
                tile_base += dst_step;
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
                tile_base += dst_step;
            }
            if (d < k) {
                HVX_Vector a0 = hvx_dequantize_q8_0_2blk_f16(p0, ctrl_qs, ctrl_s01);
                HVX_Vector b0 = hvx_dequantize_q8_0_2blk_f16(p1, ctrl_qs, ctrl_s01);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            }
        } else {
            const HVX_Vector vzero = Q6_V_vzero();
            const uint8_t * p0 = row0_valid ? (vtcm_src + r * src_stride_bytes) : NULL;
            const uint8_t * p1 = next_row_valid ? (vtcm_src + (r + 1) * src_stride_bytes) : NULL;
            uint32_t d = 0;
            for (; d + 128 <= k; d += 128) {
                HVX_Vector a0 = vzero, a1 = vzero, b0 = vzero, b1 = vzero;
                if (p0) {
                    hvx_dequantize_q8_0_4blk_f16(p0, ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
                    p0 += 4 * sizeof(block_q8_0);
                }
                if (p1) {
                    hvx_dequantize_q8_0_4blk_f16(p1, ctrl_qs, ctrl_s01, ctrl_s23, q96, &b0, &b1);
                    p1 += 4 * sizeof(block_q8_0);
                }
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
                tile_base += dst_step;
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
                tile_base += dst_step;
            }
            if (d < k) {
                HVX_Vector a0 = p0 ? hvx_dequantize_q8_0_2blk_f16(p0, ctrl_qs, ctrl_s01) : vzero;
                HVX_Vector b0 = p1 ? hvx_dequantize_q8_0_2blk_f16(p1, ctrl_qs, ctrl_s01) : vzero;
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            }
        }
    }

    if (orig_start_row < end_row) {
        hvx_gather_sync(vtcm_dst);
    }
}

// Fused single-pass Q8_0 dequant + row-pair interleave into HMX column-major V tiles.
// Eliminates the intermediate FP16 VTCM write+read round-trip when DV == DV_pad (DV % 64 == 0).
static inline void hmx_fa_interleave_v_q8_0_to_tiles(
        __fp16 * restrict tiles_out,
        const uint8_t * restrict src,
        uint32_t n_rows,
        uint32_t head_dim,
        size_t src_stride_bytes,
        uint32_t n_row_tiles,
        uint32_t start_row,
        uint32_t end_row) {
    assert(head_dim > 0 && (head_dim % 64u) == 0);
    assert((start_row & 1u) == 0);
    assert(end_row <= n_rows);

    const size_t         tile_stride_elms = (size_t) n_row_tiles * HMX_FP16_TILE_N_ELMS;
    const HVX_Vector     ctrl_qs          = hvx_vmem(hvx_q8_0_ctrl_qs012);
    const HVX_Vector     ctrl_s01         = hvx_vmem(hvx_q8_0_ctrl_s01);
    const HVX_Vector     ctrl_s23         = hvx_vmem(hvx_q8_0_ctrl_s23);
    const HVX_VectorPred q96              = Q6_Q_vsetq_R(96);

    if (head_dim == 256u && (((uintptr_t) src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 384u) {
        const uint32_t valid_end = (end_row < n_rows) ? end_row : n_rows;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2) {
            const uint32_t r0      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t r1_half = (r % HMX_FP16_TILE_N_ROWS) / 2;

            __fp16 *     tb0     = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
            __fp16 *     tb1     = tb0 + tile_stride_elms;
            const size_t tb_step = 2 * tile_stride_elms;

            const HVX_Vector * vp0 = (const HVX_Vector *) (src + r * src_stride_bytes);
            const HVX_Vector * vp1 = (const HVX_Vector *) (src + (r + 1) * src_stride_bytes);
            const HVX_Vector w0a = vp0[0], w1a = vp0[1], w2a = vp0[2];
            const HVX_Vector w0b = vp1[0], w1b = vp1[1], w2b = vp1[2];

            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q8_0_4blk_f16_vecs(w0a, Q6_V_valign_VVR(w1a, w0a, 8), ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
            hvx_dequantize_q8_0_4blk_f16_vecs(w0b, Q6_V_valign_VVR(w1b, w0b, 8), ctrl_qs, ctrl_s01, ctrl_s23, q96, &b0, &b1);

            HVX_VectorPair vp_a           = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_a);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_a);
            tb0 += tb_step;
            tb1 += tb_step;

            HVX_VectorPair vp_b           = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_b);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_b);
            tb0 += tb_step;
            tb1 += tb_step;

            hvx_dequantize_q8_0_4blk_f16_vecs(Q6_V_valign_VVR(w2a, w1a, 8), Q6_V_valign_VVR(w2a, w1a, 16),
                                              ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
            hvx_dequantize_q8_0_4blk_f16_vecs(Q6_V_valign_VVR(w2b, w1b, 8), Q6_V_valign_VVR(w2b, w1b, 16),
                                              ctrl_qs, ctrl_s01, ctrl_s23, q96, &b0, &b1);

            HVX_VectorPair vp_c           = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_c);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_c);
            tb0 += tb_step;
            tb1 += tb_step;

            HVX_VectorPair vp_d           = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_d);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_d);
        }
        start_row = pair_end;
    } else if (head_dim == 128u && (((uintptr_t) src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 256u) {
        const uint32_t valid_end = (end_row < n_rows) ? end_row : n_rows;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2) {
            const uint32_t r0      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t r1_half = (r % HMX_FP16_TILE_N_ROWS) / 2;

            __fp16 *     tb0     = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
            __fp16 *     tb1     = tb0 + tile_stride_elms;
            const size_t tb_step = 2 * tile_stride_elms;

            const HVX_Vector * vp0 = (const HVX_Vector *) (src + r * src_stride_bytes);
            const HVX_Vector * vp1 = (const HVX_Vector *) (src + (r + 1) * src_stride_bytes);
            const HVX_Vector w0a = vp0[0], w1a = vp0[1];
            const HVX_Vector w0b = vp1[0], w1b = vp1[1];

            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q8_0_4blk_f16_vecs(w0a, Q6_V_valign_VVR(w1a, w0a, 8), ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
            hvx_dequantize_q8_0_4blk_f16_vecs(w0b, Q6_V_valign_VVR(w1b, w0b, 8), ctrl_qs, ctrl_s01, ctrl_s23, q96, &b0, &b1);

            HVX_VectorPair vp_a           = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_a);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_a);
            tb0 += tb_step;
            tb1 += tb_step;

            HVX_VectorPair vp_b           = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_b);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_b);
        }
        start_row = pair_end;
    }

    for (uint32_t r = start_row; r < end_row; r += 2) {
        const bool      next_row_valid = (r + 1) < end_row && (r + 1) < n_rows;
        const uint8_t * p0             = src + r * src_stride_bytes;
        const uint32_t  r0             = r / HMX_FP16_TILE_N_ROWS;
        const uint32_t  r1_half        = (r % HMX_FP16_TILE_N_ROWS) / 2;

        __fp16 *     tb0     = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
        __fp16 *     tb1     = tb0 + tile_stride_elms;
        const size_t tb_step = 2 * tile_stride_elms;

        if (next_row_valid) {
            const uint8_t * p1 = p0 + src_stride_bytes;
            uint32_t c = 0;
            for (; c + 128 <= head_dim; c += 128) {
                HVX_Vector a0, a1, b0, b1;
                hvx_dequantize_q8_0_4blk_f16(p0, ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
                hvx_dequantize_q8_0_4blk_f16(p1, ctrl_qs, ctrl_s01, ctrl_s23, q96, &b0, &b1);
                p0 += 4 * sizeof(block_q8_0);
                p1 += 4 * sizeof(block_q8_0);

                HVX_VectorPair vp0            = Q6_W_vshuff_VVR(b0, a0, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp0);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp0);
                tb0 += tb_step;
                tb1 += tb_step;

                HVX_VectorPair vp1            = Q6_W_vshuff_VVR(b1, a1, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp1);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp1);
                tb0 += tb_step;
                tb1 += tb_step;
            }
            if (c < head_dim) {
                HVX_Vector     a0             = hvx_dequantize_q8_0_2blk_f16(p0, ctrl_qs, ctrl_s01);
                HVX_Vector     b0             = hvx_dequantize_q8_0_2blk_f16(p1, ctrl_qs, ctrl_s01);
                HVX_VectorPair vp0            = Q6_W_vshuff_VVR(b0, a0, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp0);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp0);
            }
        } else {
            const HVX_Vector vzero = Q6_V_vzero();
            uint32_t c = 0;
            for (; c + 128 <= head_dim; c += 128) {
                HVX_Vector a0, a1;
                hvx_dequantize_q8_0_4blk_f16(p0, ctrl_qs, ctrl_s01, ctrl_s23, q96, &a0, &a1);
                p0 += 4 * sizeof(block_q8_0);

                HVX_VectorPair vp0            = Q6_W_vshuff_VVR(vzero, a0, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp0);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp0);
                tb0 += tb_step;
                tb1 += tb_step;

                HVX_VectorPair vp1            = Q6_W_vshuff_VVR(vzero, a1, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp1);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp1);
                tb0 += tb_step;
                tb1 += tb_step;
            }
            if (c < head_dim) {
                HVX_Vector     a0             = hvx_dequantize_q8_0_2blk_f16(p0, ctrl_qs, ctrl_s01);
                HVX_VectorPair vp0            = Q6_W_vshuff_VVR(vzero, a0, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp0);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp0);
            }
        }
    }
}

// Fused single-pass Q4_0 dequant + transpose scatter into HMX K tiles [n_col_tiles][n_k_tiles][1024].
// Eliminates the intermediate FP16 VTCM write+read round-trip when DK == DK_pad (DK % 64 == 0).
static inline void hmx_fa_interleave_k_q4_0_to_tiles(
        __fp16 * restrict vtcm_dst,
        const uint8_t * restrict vtcm_src,
        uint32_t n_cols,
        uint32_t k,
        size_t src_stride_bytes,
        uint32_t start_row,
        uint32_t end_row) {
    assert(k > 0 && (k % 64u) == 0);
    assert((start_row & 1u) == 0);

    const uint32_t   orig_start_row = start_row;
    const uint32_t   n_k_tiles      = k / HMX_FP16_TILE_N_COLS;
    const HVX_Vector v_scat_base    = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector v_scat_step    = Q6_V_vsplat_R(4);
    const size_t     pair_region    = (size_t) (2 * HMX_FP16_TILE_SIZE - 1);
    const size_t     dst_step       = 2 * (size_t) HMX_FP16_TILE_N_ELMS;
    const HVX_Vector ctrl_qs        = hvx_vmem(hvx_q4_0_ctrl_qs);
    const HVX_Vector ctrl_s01       = hvx_vmem(hvx_q4_0_ctrl_s01);
    const HVX_Vector ctrl_s23       = hvx_vmem(hvx_q4_0_ctrl_s23);
    const HVX_Vector v_0f           = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_eight        = Q6_Vb_vsplat_R(8);

    if (k == 256u && (((uintptr_t) vtcm_src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 256u) {
        const uint32_t valid_end = (end_row < n_cols) ? end_row : n_cols;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2) {
            const uint32_t   ct      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t   local_r = r % HMX_FP16_TILE_N_ROWS;
            const HVX_Vector v_off0  = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4)));
            const HVX_Vector v_off1  = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            __fp16 * tile_base       = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

            const HVX_Vector * vp0 = (const HVX_Vector *) (vtcm_src + r * src_stride_bytes);
            const HVX_Vector * vp1 = (const HVX_Vector *) (vtcm_src + (r + 1) * src_stride_bytes);
            const HVX_Vector w0a = vp0[0], w1a = vp0[1];
            const HVX_Vector w0b = vp1[0], w1b = vp1[1];

            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q4_0_4blk_f16_vec(w0a, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &a0, &a1);
            hvx_dequantize_q4_0_4blk_f16_vec(w0b, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &b0, &b1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            tile_base += dst_step;
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
            tile_base += dst_step;

            hvx_dequantize_q4_0_4blk_f16_vec(Q6_V_valign_VVR(w1a, w0a, 72),
                                             ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &a0, &a1);
            hvx_dequantize_q4_0_4blk_f16_vec(Q6_V_valign_VVR(w1b, w0b, 72),
                                             ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &b0, &b1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            tile_base += dst_step;
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
        }
        start_row = pair_end;
    } else if (k == 128u && (((uintptr_t) vtcm_src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 128u) {
        const uint32_t valid_end = (end_row < n_cols) ? end_row : n_cols;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2) {
            const uint32_t   ct      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t   local_r = r % HMX_FP16_TILE_N_ROWS;
            const HVX_Vector v_off0  = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4)));
            const HVX_Vector v_off1  = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            __fp16 * tile_base       = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

            const HVX_Vector * vp0 = (const HVX_Vector *) (vtcm_src + r * src_stride_bytes);
            const HVX_Vector * vp1 = (const HVX_Vector *) (vtcm_src + (r + 1) * src_stride_bytes);
            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q4_0_4blk_f16_vec(vp0[0], ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &a0, &a1);
            hvx_dequantize_q4_0_4blk_f16_vec(vp1[0], ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &b0, &b1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            tile_base += dst_step;
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
        }
        start_row = pair_end;
    }

    for (uint32_t r = start_row; r < end_row; r += 2) {
        const uint32_t   ct             = r / HMX_FP16_TILE_N_ROWS;
        const uint32_t   local_r        = r % HMX_FP16_TILE_N_ROWS;
        const bool       row0_valid     = r < n_cols;
        const bool       next_row_valid = (r + 1) < end_row && (r + 1) < n_cols;
        const HVX_Vector v_off0         = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4)));
        const HVX_Vector v_off1         = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);

        __fp16 * tile_base = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

        if (row0_valid && next_row_valid) {
            const uint8_t * p0 = vtcm_src + r * src_stride_bytes;
            const uint8_t * p1 = p0 + src_stride_bytes;
            uint32_t d = 0;
            for (; d + 128 <= k; d += 128) {
                HVX_Vector a0, a1, b0, b1;
                hvx_dequantize_q4_0_4blk_f16(p0, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &a0, &a1);
                hvx_dequantize_q4_0_4blk_f16(p1, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &b0, &b1);
                p0 += 4 * sizeof(block_q4_0);
                p1 += 4 * sizeof(block_q4_0);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
                tile_base += dst_step;
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
                tile_base += dst_step;
            }
            if (d < k) {
                HVX_Vector a0 = hvx_dequantize_q4_0_2blk_f16(p0, ctrl_qs, ctrl_s01, v_0f, v_eight);
                HVX_Vector b0 = hvx_dequantize_q4_0_2blk_f16(p1, ctrl_qs, ctrl_s01, v_0f, v_eight);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            }
        } else {
            const HVX_Vector vzero = Q6_V_vzero();
            const uint8_t * p0 = row0_valid ? (vtcm_src + r * src_stride_bytes) : NULL;
            const uint8_t * p1 = next_row_valid ? (vtcm_src + (r + 1) * src_stride_bytes) : NULL;
            uint32_t d = 0;
            for (; d + 128 <= k; d += 128) {
                HVX_Vector a0 = vzero, a1 = vzero, b0 = vzero, b1 = vzero;
                if (p0) {
                    hvx_dequantize_q4_0_4blk_f16(p0, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &a0, &a1);
                    p0 += 4 * sizeof(block_q4_0);
                }
                if (p1) {
                    hvx_dequantize_q4_0_4blk_f16(p1, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &b0, &b1);
                    p1 += 4 * sizeof(block_q4_0);
                }
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
                tile_base += dst_step;
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
                tile_base += dst_step;
            }
            if (d < k) {
                HVX_Vector a0 = p0 ? hvx_dequantize_q4_0_2blk_f16(p0, ctrl_qs, ctrl_s01, v_0f, v_eight) : vzero;
                HVX_Vector b0 = p1 ? hvx_dequantize_q4_0_2blk_f16(p1, ctrl_qs, ctrl_s01, v_0f, v_eight) : vzero;
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            }
        }
    }

    if (orig_start_row < end_row) {
        hvx_gather_sync(vtcm_dst);
    }
}

// Fused single-pass Q4_0 dequant + row-pair interleave into HMX column-major V tiles.
// Eliminates the intermediate FP16 VTCM write+read round-trip when DV == DV_pad (DV % 64 == 0).
static inline void hmx_fa_interleave_v_q4_0_to_tiles(
        __fp16 * restrict tiles_out,
        const uint8_t * restrict src,
        uint32_t n_rows,
        uint32_t head_dim,
        size_t src_stride_bytes,
        uint32_t n_row_tiles,
        uint32_t start_row,
        uint32_t end_row) {
    assert(head_dim > 0 && (head_dim % 64u) == 0);
    assert((start_row & 1u) == 0);
    assert(end_row <= n_rows);

    const size_t     tile_stride_elms = (size_t) n_row_tiles * HMX_FP16_TILE_N_ELMS;
    const HVX_Vector ctrl_qs          = hvx_vmem(hvx_q4_0_ctrl_qs);
    const HVX_Vector ctrl_s01         = hvx_vmem(hvx_q4_0_ctrl_s01);
    const HVX_Vector ctrl_s23         = hvx_vmem(hvx_q4_0_ctrl_s23);
    const HVX_Vector v_0f             = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_eight          = Q6_Vb_vsplat_R(8);

    if (head_dim == 256u && (((uintptr_t) src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 256u) {
        const uint32_t valid_end = (end_row < n_rows) ? end_row : n_rows;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2) {
            const uint32_t r0      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t r1_half = (r % HMX_FP16_TILE_N_ROWS) / 2;

            __fp16 *     tb0     = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
            __fp16 *     tb1     = tb0 + tile_stride_elms;
            const size_t tb_step = 2 * tile_stride_elms;

            const HVX_Vector * vp0 = (const HVX_Vector *) (src + r * src_stride_bytes);
            const HVX_Vector * vp1 = (const HVX_Vector *) (src + (r + 1) * src_stride_bytes);
            const HVX_Vector w0a = vp0[0], w1a = vp0[1];
            const HVX_Vector w0b = vp1[0], w1b = vp1[1];

            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q4_0_4blk_f16_vec(w0a, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &a0, &a1);
            hvx_dequantize_q4_0_4blk_f16_vec(w0b, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &b0, &b1);

            HVX_VectorPair vp_a           = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_a);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_a);
            tb0 += tb_step;
            tb1 += tb_step;

            HVX_VectorPair vp_b           = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_b);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_b);
            tb0 += tb_step;
            tb1 += tb_step;

            hvx_dequantize_q4_0_4blk_f16_vec(Q6_V_valign_VVR(w1a, w0a, 72),
                                             ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &a0, &a1);
            hvx_dequantize_q4_0_4blk_f16_vec(Q6_V_valign_VVR(w1b, w0b, 72),
                                             ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &b0, &b1);

            HVX_VectorPair vp_c           = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_c);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_c);
            tb0 += tb_step;
            tb1 += tb_step;

            HVX_VectorPair vp_d           = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_d);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_d);
        }
        start_row = pair_end;
    } else if (head_dim == 128u && (((uintptr_t) src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 128u) {
        const uint32_t valid_end = (end_row < n_rows) ? end_row : n_rows;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2) {
            const uint32_t r0      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t r1_half = (r % HMX_FP16_TILE_N_ROWS) / 2;

            __fp16 *     tb0     = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
            __fp16 *     tb1     = tb0 + tile_stride_elms;
            const size_t tb_step = 2 * tile_stride_elms;

            const HVX_Vector * vp0 = (const HVX_Vector *) (src + r * src_stride_bytes);
            const HVX_Vector * vp1 = (const HVX_Vector *) (src + (r + 1) * src_stride_bytes);
            HVX_Vector a0, a1, b0, b1;
            hvx_dequantize_q4_0_4blk_f16_vec(vp0[0], ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &a0, &a1);
            hvx_dequantize_q4_0_4blk_f16_vec(vp1[0], ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &b0, &b1);

            HVX_VectorPair vp_a           = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_a);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_a);
            tb0 += tb_step;
            tb1 += tb_step;

            HVX_VectorPair vp_b           = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_b);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_b);
        }
        start_row = pair_end;
    }

    for (uint32_t r = start_row; r < end_row; r += 2) {
        const bool      next_row_valid = (r + 1) < end_row && (r + 1) < n_rows;
        const uint8_t * p0             = src + r * src_stride_bytes;
        const uint32_t  r0             = r / HMX_FP16_TILE_N_ROWS;
        const uint32_t  r1_half        = (r % HMX_FP16_TILE_N_ROWS) / 2;

        __fp16 *     tb0     = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
        __fp16 *     tb1     = tb0 + tile_stride_elms;
        const size_t tb_step = 2 * tile_stride_elms;

        if (next_row_valid) {
            const uint8_t * p1 = p0 + src_stride_bytes;
            uint32_t c = 0;
            for (; c + 128 <= head_dim; c += 128) {
                HVX_Vector a0, a1, b0, b1;
                hvx_dequantize_q4_0_4blk_f16(p0, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &a0, &a1);
                hvx_dequantize_q4_0_4blk_f16(p1, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &b0, &b1);
                p0 += 4 * sizeof(block_q4_0);
                p1 += 4 * sizeof(block_q4_0);

                HVX_VectorPair vp0            = Q6_W_vshuff_VVR(b0, a0, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp0);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp0);
                tb0 += tb_step;
                tb1 += tb_step;

                HVX_VectorPair vp1            = Q6_W_vshuff_VVR(b1, a1, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp1);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp1);
                tb0 += tb_step;
                tb1 += tb_step;
            }
            if (c < head_dim) {
                HVX_Vector     a0             = hvx_dequantize_q4_0_2blk_f16(p0, ctrl_qs, ctrl_s01, v_0f, v_eight);
                HVX_Vector     b0             = hvx_dequantize_q4_0_2blk_f16(p1, ctrl_qs, ctrl_s01, v_0f, v_eight);
                HVX_VectorPair vp0            = Q6_W_vshuff_VVR(b0, a0, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp0);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp0);
            }
        } else {
            const HVX_Vector vzero = Q6_V_vzero();
            uint32_t c = 0;
            for (; c + 128 <= head_dim; c += 128) {
                HVX_Vector a0, a1;
                hvx_dequantize_q4_0_4blk_f16(p0, ctrl_qs, ctrl_s01, ctrl_s23, v_0f, v_eight, &a0, &a1);
                p0 += 4 * sizeof(block_q4_0);

                HVX_VectorPair vp0            = Q6_W_vshuff_VVR(vzero, a0, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp0);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp0);
                tb0 += tb_step;
                tb1 += tb_step;

                HVX_VectorPair vp1            = Q6_W_vshuff_VVR(vzero, a1, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp1);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp1);
                tb0 += tb_step;
                tb1 += tb_step;
            }
            if (c < head_dim) {
                HVX_Vector     a0             = hvx_dequantize_q4_0_2blk_f16(p0, ctrl_qs, ctrl_s01, v_0f, v_eight);
                HVX_VectorPair vp0            = Q6_W_vshuff_VVR(vzero, a0, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp0);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp0);
            }
        }
    }
}

#endif /* HVX_QUANT_H */

#ifdef HVX_TURBOQUANT_H

// Fused single-pass TQ4_0 (block_tq4_0, 66 B/128) dequant + transpose scatter into HMX K tiles.
// Eliminates intermediate FP16 VTCM round-trip when DK == DK_pad (DK % 128 == 0).
static inline void hmx_fa_interleave_k_tq4_0_to_tiles(
        __fp16 * restrict vtcm_dst,
        const uint8_t * restrict vtcm_src,
        uint32_t n_cols,
        uint32_t k,
        size_t src_stride_bytes,
        uint32_t start_row,
        uint32_t end_row) {
    assert(k > 0 && (k % 128u) == 0u);
    assert((start_row & 1u) == 0u);

    const uint32_t   orig_start_row = start_row;
    const uint32_t   n_k_tiles      = k / HMX_FP16_TILE_N_COLS;
    const HVX_Vector v_scat_base    = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector v_scat_step    = Q6_V_vsplat_R(4);
    const size_t     pair_region    = (size_t) (2 * HMX_FP16_TILE_SIZE - 1);
    const size_t     dst_step       = 2 * (size_t) HMX_FP16_TILE_N_ELMS;
    const HVX_Vector vlut           = hvx_vmem(hvx_tq4_lloyd_fp16_lut);
    const HVX_Vector ctrl_s32       = hvx_vmem(hvx_tq_ctrl_splat_h32);
    const HVX_Vector mask_0f        = Q6_Vb_vsplat_R(0x0F);

    if (k == 256u && (((uintptr_t) vtcm_src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 256u) {
        const uint32_t valid_end = (end_row < n_cols) ? end_row : n_cols;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2u) {
            const uint32_t   ct      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t   local_r = r % HMX_FP16_TILE_N_ROWS;
            const HVX_Vector v_off0  = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4)));
            const HVX_Vector v_off1  = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            __fp16 * tile_base       = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

            const HVX_Vector * vp0 = (const HVX_Vector *) (vtcm_src + (size_t) r * src_stride_bytes);
            const HVX_Vector * vp1 = (const HVX_Vector *) (vtcm_src + (size_t) (r + 1u) * src_stride_bytes);
            const HVX_Vector w0a = vp0[0], w1a = vp0[1];
            const HVX_Vector w0b = vp1[0], w1b = vp1[1];

            HVX_Vector a0, a1, b0, b1;
            hvx_tq4_dequant_blk128_vec(w0a, vlut, ctrl_s32, mask_0f, &a0, &a1);
            hvx_tq4_dequant_blk128_vec(w0b, vlut, ctrl_s32, mask_0f, &b0, &b1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            tile_base += dst_step;
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
            tile_base += dst_step;

            hvx_tq4_dequant_blk128_vec(Q6_V_valign_VVR(w1a, w0a, 66), vlut, ctrl_s32, mask_0f, &a0, &a1);
            hvx_tq4_dequant_blk128_vec(Q6_V_valign_VVR(w1b, w0b, 66), vlut, ctrl_s32, mask_0f, &b0, &b1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            tile_base += dst_step;
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
        }
        start_row = pair_end;
    } else if (k == 128u && (((uintptr_t) vtcm_src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 128u) {
        const uint32_t valid_end = (end_row < n_cols) ? end_row : n_cols;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2u) {
            const uint32_t   ct      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t   local_r = r % HMX_FP16_TILE_N_ROWS;
            const HVX_Vector v_off0  = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4)));
            const HVX_Vector v_off1  = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            __fp16 * tile_base       = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

            const HVX_Vector * vp0 = (const HVX_Vector *) (vtcm_src + (size_t) r * src_stride_bytes);
            const HVX_Vector * vp1 = (const HVX_Vector *) (vtcm_src + (size_t) (r + 1u) * src_stride_bytes);
            HVX_Vector a0, a1, b0, b1;
            hvx_tq4_dequant_blk128_vec(vp0[0], vlut, ctrl_s32, mask_0f, &a0, &a1);
            hvx_tq4_dequant_blk128_vec(vp1[0], vlut, ctrl_s32, mask_0f, &b0, &b1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            tile_base += dst_step;
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
        }
        start_row = pair_end;
    }

    if (start_row < end_row) {
        const HVX_Vector vzero = Q6_V_vzero();
        for (uint32_t r = start_row; r < end_row; r += 2u) {
            const uint32_t   ct      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t   local_r = r % HMX_FP16_TILE_N_ROWS;
            const HVX_Vector v_off0  = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4)));
            const HVX_Vector v_off1  = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            __fp16 * tile_base       = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

            const uint8_t * p0 = (r < n_cols) ? (vtcm_src + (size_t) r * src_stride_bytes) : NULL;
            const uint8_t * p1 = ((r + 1u) < end_row && (r + 1u) < n_cols) ? (vtcm_src + (size_t) (r + 1u) * src_stride_bytes) : NULL;
            for (uint32_t d = 0u; d < k; d += 128u) {
                HVX_Vector a0 = vzero, a1 = vzero, b0 = vzero, b1 = vzero;
                if (p0) {
                    hvx_tq4_dequant_blk128_vec(*(const HVX_UVector *) p0, vlut, ctrl_s32, mask_0f, &a0, &a1);
                    p0 += sizeof(block_tq4_0);
                }
                if (p1) {
                    hvx_tq4_dequant_blk128_vec(*(const HVX_UVector *) p1, vlut, ctrl_s32, mask_0f, &b0, &b1);
                    p1 += sizeof(block_tq4_0);
                }
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
                tile_base += dst_step;
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
                tile_base += dst_step;
            }
        }
    }

    if (orig_start_row < end_row) {
        hvx_gather_sync(vtcm_dst);
    }
}

// Fused single-pass TQ4_0 dequant + row-pair interleave into HMX column-major V tiles.
static inline void hmx_fa_interleave_v_tq4_0_to_tiles(
        __fp16 * restrict tiles_out,
        const uint8_t * restrict src,
        uint32_t n_rows,
        uint32_t head_dim,
        size_t src_stride_bytes,
        uint32_t n_row_tiles,
        uint32_t start_row,
        uint32_t end_row) {
    assert(head_dim > 0 && (head_dim % 128u) == 0u);
    assert((start_row & 1u) == 0u);
    assert(end_row <= n_rows);

    const size_t     tile_stride_elms = (size_t) n_row_tiles * HMX_FP16_TILE_N_ELMS;
    const HVX_Vector vlut             = hvx_vmem(hvx_tq4_lloyd_fp16_lut);
    const HVX_Vector ctrl_s32         = hvx_vmem(hvx_tq_ctrl_splat_h32);
    const HVX_Vector mask_0f          = Q6_Vb_vsplat_R(0x0F);

    if (head_dim == 256u && (((uintptr_t) src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 256u) {
        const uint32_t valid_end = (end_row < n_rows) ? end_row : n_rows;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2u) {
            const uint32_t r0      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t r1_half = (r % HMX_FP16_TILE_N_ROWS) / 2u;

            __fp16 *     tb0     = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
            __fp16 *     tb1     = tb0 + tile_stride_elms;
            const size_t tb_step = 2u * tile_stride_elms;

            const HVX_Vector * vp0 = (const HVX_Vector *) (src + (size_t) r * src_stride_bytes);
            const HVX_Vector * vp1 = (const HVX_Vector *) (src + (size_t) (r + 1u) * src_stride_bytes);
            const HVX_Vector w0a = vp0[0], w1a = vp0[1];
            const HVX_Vector w0b = vp1[0], w1b = vp1[1];

            HVX_Vector a0, a1, b0, b1;
            hvx_tq4_dequant_blk128_vec(w0a, vlut, ctrl_s32, mask_0f, &a0, &a1);
            hvx_tq4_dequant_blk128_vec(w0b, vlut, ctrl_s32, mask_0f, &b0, &b1);

            HVX_VectorPair vp_a           = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_a);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_a);
            tb0 += tb_step; tb1 += tb_step;

            HVX_VectorPair vp_b           = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_b);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_b);
            tb0 += tb_step; tb1 += tb_step;

            hvx_tq4_dequant_blk128_vec(Q6_V_valign_VVR(w1a, w0a, 66), vlut, ctrl_s32, mask_0f, &a0, &a1);
            hvx_tq4_dequant_blk128_vec(Q6_V_valign_VVR(w1b, w0b, 66), vlut, ctrl_s32, mask_0f, &b0, &b1);

            HVX_VectorPair vp_c           = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_c);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_c);
            tb0 += tb_step; tb1 += tb_step;

            HVX_VectorPair vp_d           = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_d);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_d);
        }
        start_row = pair_end;
    } else if (head_dim == 128u && (((uintptr_t) src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 128u) {
        const uint32_t valid_end = (end_row < n_rows) ? end_row : n_rows;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2u) {
            const uint32_t r0      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t r1_half = (r % HMX_FP16_TILE_N_ROWS) / 2u;

            __fp16 *     tb0     = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
            __fp16 *     tb1     = tb0 + tile_stride_elms;
            const size_t tb_step = 2u * tile_stride_elms;

            const HVX_Vector * vp0 = (const HVX_Vector *) (src + (size_t) r * src_stride_bytes);
            const HVX_Vector * vp1 = (const HVX_Vector *) (src + (size_t) (r + 1u) * src_stride_bytes);
            HVX_Vector a0, a1, b0, b1;
            hvx_tq4_dequant_blk128_vec(vp0[0], vlut, ctrl_s32, mask_0f, &a0, &a1);
            hvx_tq4_dequant_blk128_vec(vp1[0], vlut, ctrl_s32, mask_0f, &b0, &b1);

            HVX_VectorPair vp_a           = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_a);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_a);
            tb0 += tb_step; tb1 += tb_step;

            HVX_VectorPair vp_b           = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_b);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_b);
        }
        start_row = pair_end;
    }

    const HVX_Vector vzero = Q6_V_vzero();
    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const bool      next_row_valid = (r + 1u) < end_row && (r + 1u) < n_rows;
        const uint8_t * p0             = src + (size_t) r * src_stride_bytes;
        const uint8_t * p1             = next_row_valid ? (p0 + src_stride_bytes) : NULL;
        const uint32_t  r0             = r / HMX_FP16_TILE_N_ROWS;
        const uint32_t  r1_half        = (r % HMX_FP16_TILE_N_ROWS) / 2u;

        __fp16 *     tb0     = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
        __fp16 *     tb1     = tb0 + tile_stride_elms;
        const size_t tb_step = 2u * tile_stride_elms;

        for (uint32_t c = 0u; c < head_dim; c += 128u) {
            HVX_Vector a0, a1, b0 = vzero, b1 = vzero;
            hvx_tq4_dequant_blk128_vec(*(const HVX_UVector *) p0, vlut, ctrl_s32, mask_0f, &a0, &a1);
            p0 += sizeof(block_tq4_0);
            if (p1) {
                hvx_tq4_dequant_blk128_vec(*(const HVX_UVector *) p1, vlut, ctrl_s32, mask_0f, &b0, &b1);
                p1 += sizeof(block_tq4_0);
            }
            HVX_VectorPair vp0            = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp0);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp0);
            tb0 += tb_step; tb1 += tb_step;

            HVX_VectorPair vp1            = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp1);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp1);
            tb0 += tb_step; tb1 += tb_step;
        }
    }
}

// Fused single-pass TQ3_0 (block_tq3_0, 50 B/128) dequant + transpose scatter into HMX K tiles.
// For BOTH k=128 (50 B) and k=256 (100 B), each row requires ONE SINGLE 128B HVX load!
static inline void hmx_fa_interleave_k_tq3_0_to_tiles(
        __fp16 * restrict vtcm_dst,
        const uint8_t * restrict vtcm_src,
        uint32_t n_cols,
        uint32_t k,
        size_t src_stride_bytes,
        uint32_t start_row,
        uint32_t end_row) {
    assert(k > 0 && (k % 128u) == 0u);
    assert((start_row & 1u) == 0u);

    const uint32_t   orig_start_row = start_row;
    const uint32_t   n_k_tiles      = k / HMX_FP16_TILE_N_COLS;
    const HVX_Vector v_scat_base    = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector v_scat_step    = Q6_V_vsplat_R(4);
    const size_t     pair_region    = (size_t) (2 * HMX_FP16_TILE_SIZE - 1);
    const size_t     dst_step       = 2 * (size_t) HMX_FP16_TILE_N_ELMS;
    const HVX_Vector vlut           = hvx_vmem(hvx_tq3_lloyd_fp16_lut);
    const HVX_Vector ctrl_s24       = hvx_vmem(hvx_tq_ctrl_splat_h24);
    const HVX_Vector ctrl_rep8      = hvx_vmem(hvx_tq_ctrl_rep8);
    const HVX_Vector v_bit8         = hvx_vmem(hvx_tq_bit8_mask);

    if (k == 256u && (((uintptr_t) vtcm_src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 128u) {
        const uint32_t valid_end = (end_row < n_cols) ? end_row : n_cols;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2u) {
            const uint32_t   ct      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t   local_r = r % HMX_FP16_TILE_N_ROWS;
            const HVX_Vector v_off0  = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4)));
            const HVX_Vector v_off1  = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            __fp16 * tile_base       = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

            const HVX_Vector w0a = *(const HVX_Vector *) (vtcm_src + (size_t) r * src_stride_bytes);
            const HVX_Vector w0b = *(const HVX_Vector *) (vtcm_src + (size_t) (r + 1u) * src_stride_bytes);

            HVX_Vector a0, a1, b0, b1;
            hvx_tq3_dequant_blk128_vec(w0a, vlut, ctrl_s24, ctrl_rep8, v_bit8, &a0, &a1);
            hvx_tq3_dequant_blk128_vec(w0b, vlut, ctrl_s24, ctrl_rep8, v_bit8, &b0, &b1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            tile_base += dst_step;
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
            tile_base += dst_step;

            hvx_tq3_dequant_blk128_vec(Q6_V_vror_VR(w0a, 50), vlut, ctrl_s24, ctrl_rep8, v_bit8, &a0, &a1);
            hvx_tq3_dequant_blk128_vec(Q6_V_vror_VR(w0b, 50), vlut, ctrl_s24, ctrl_rep8, v_bit8, &b0, &b1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            tile_base += dst_step;
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
        }
        start_row = pair_end;
    } else if (k == 128u && (((uintptr_t) vtcm_src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 128u) {
        const uint32_t valid_end = (end_row < n_cols) ? end_row : n_cols;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2u) {
            const uint32_t   ct      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t   local_r = r % HMX_FP16_TILE_N_ROWS;
            const HVX_Vector v_off0  = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4)));
            const HVX_Vector v_off1  = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            __fp16 * tile_base       = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

            const HVX_Vector w0a = *(const HVX_Vector *) (vtcm_src + (size_t) r * src_stride_bytes);
            const HVX_Vector w0b = *(const HVX_Vector *) (vtcm_src + (size_t) (r + 1u) * src_stride_bytes);
            HVX_Vector a0, a1, b0, b1;
            hvx_tq3_dequant_blk128_vec(w0a, vlut, ctrl_s24, ctrl_rep8, v_bit8, &a0, &a1);
            hvx_tq3_dequant_blk128_vec(w0b, vlut, ctrl_s24, ctrl_rep8, v_bit8, &b0, &b1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
            tile_base += dst_step;
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
            Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
        }
        start_row = pair_end;
    }

    if (start_row < end_row) {
        const HVX_Vector vzero = Q6_V_vzero();
        for (uint32_t r = start_row; r < end_row; r += 2u) {
            const uint32_t   ct      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t   local_r = r % HMX_FP16_TILE_N_ROWS;
            const HVX_Vector v_off0  = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4)));
            const HVX_Vector v_off1  = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            __fp16 * tile_base       = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

            const uint8_t * p0 = (r < n_cols) ? (vtcm_src + (size_t) r * src_stride_bytes) : NULL;
            const uint8_t * p1 = ((r + 1u) < end_row && (r + 1u) < n_cols) ? (vtcm_src + (size_t) (r + 1u) * src_stride_bytes) : NULL;
            for (uint32_t d = 0u; d < k; d += 128u) {
                HVX_Vector a0 = vzero, a1 = vzero, b0 = vzero, b1 = vzero;
                if (p0) {
                    hvx_tq3_dequant_blk128_vec(*(const HVX_UVector *) p0, vlut, ctrl_s24, ctrl_rep8, v_bit8, &a0, &a1);
                    p0 += sizeof(block_tq3_0);
                }
                if (p1) {
                    hvx_tq3_dequant_blk128_vec(*(const HVX_UVector *) p1, vlut, ctrl_s24, ctrl_rep8, v_bit8, &b0, &b1);
                    p1 += sizeof(block_tq3_0);
                }
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a0);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b0);
                tile_base += dst_step;
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, a1);
                Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, b1);
                tile_base += dst_step;
            }
        }
    }

    if (orig_start_row < end_row) {
        hvx_gather_sync(vtcm_dst);
    }
}

// Fused single-pass TQ3_0 dequant + row-pair interleave into HMX column-major V tiles.
// For BOTH head_dim=128 (50 B) and head_dim=256 (100 B), each row requires ONE SINGLE 128B HVX load!
static inline void hmx_fa_interleave_v_tq3_0_to_tiles(
        __fp16 * restrict tiles_out,
        const uint8_t * restrict src,
        uint32_t n_rows,
        uint32_t head_dim,
        size_t src_stride_bytes,
        uint32_t n_row_tiles,
        uint32_t start_row,
        uint32_t end_row) {
    assert(head_dim > 0 && (head_dim % 128u) == 0u);
    assert((start_row & 1u) == 0u);
    assert(end_row <= n_rows);

    const size_t     tile_stride_elms = (size_t) n_row_tiles * HMX_FP16_TILE_N_ELMS;
    const HVX_Vector vlut             = hvx_vmem(hvx_tq3_lloyd_fp16_lut);
    const HVX_Vector ctrl_s24         = hvx_vmem(hvx_tq_ctrl_splat_h24);
    const HVX_Vector ctrl_rep8        = hvx_vmem(hvx_tq_ctrl_rep8);
    const HVX_Vector v_bit8           = hvx_vmem(hvx_tq_bit8_mask);

    if (head_dim == 256u && (((uintptr_t) src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 128u) {
        const uint32_t valid_end = (end_row < n_rows) ? end_row : n_rows;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2u) {
            const uint32_t r0      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t r1_half = (r % HMX_FP16_TILE_N_ROWS) / 2u;

            __fp16 *     tb0     = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
            __fp16 *     tb1     = tb0 + tile_stride_elms;
            const size_t tb_step = 2u * tile_stride_elms;

            const HVX_Vector w0a = *(const HVX_Vector *) (src + (size_t) r * src_stride_bytes);
            const HVX_Vector w0b = *(const HVX_Vector *) (src + (size_t) (r + 1u) * src_stride_bytes);

            HVX_Vector a0, a1, b0, b1;
            hvx_tq3_dequant_blk128_vec(w0a, vlut, ctrl_s24, ctrl_rep8, v_bit8, &a0, &a1);
            hvx_tq3_dequant_blk128_vec(w0b, vlut, ctrl_s24, ctrl_rep8, v_bit8, &b0, &b1);

            HVX_VectorPair vp_a           = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_a);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_a);
            tb0 += tb_step; tb1 += tb_step;

            HVX_VectorPair vp_b           = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_b);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_b);
            tb0 += tb_step; tb1 += tb_step;

            hvx_tq3_dequant_blk128_vec(Q6_V_vror_VR(w0a, 50), vlut, ctrl_s24, ctrl_rep8, v_bit8, &a0, &a1);
            hvx_tq3_dequant_blk128_vec(Q6_V_vror_VR(w0b, 50), vlut, ctrl_s24, ctrl_rep8, v_bit8, &b0, &b1);

            HVX_VectorPair vp_c           = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_c);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_c);
            tb0 += tb_step; tb1 += tb_step;

            HVX_VectorPair vp_d           = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_d);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_d);
        }
        start_row = pair_end;
    } else if (head_dim == 128u && (((uintptr_t) src | src_stride_bytes) & 127u) == 0u && src_stride_bytes >= 128u) {
        const uint32_t valid_end = (end_row < n_rows) ? end_row : n_rows;
        const uint32_t pair_end  = (valid_end > start_row) ? (start_row + ((valid_end - start_row) & ~1u)) : start_row;
        for (uint32_t r = start_row; r < pair_end; r += 2u) {
            const uint32_t r0      = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t r1_half = (r % HMX_FP16_TILE_N_ROWS) / 2u;

            __fp16 *     tb0     = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
            __fp16 *     tb1     = tb0 + tile_stride_elms;
            const size_t tb_step = 2u * tile_stride_elms;

            const HVX_Vector w0a = *(const HVX_Vector *) (src + (size_t) r * src_stride_bytes);
            const HVX_Vector w0b = *(const HVX_Vector *) (src + (size_t) (r + 1u) * src_stride_bytes);
            HVX_Vector a0, a1, b0, b1;
            hvx_tq3_dequant_blk128_vec(w0a, vlut, ctrl_s24, ctrl_rep8, v_bit8, &a0, &a1);
            hvx_tq3_dequant_blk128_vec(w0b, vlut, ctrl_s24, ctrl_rep8, v_bit8, &b0, &b1);

            HVX_VectorPair vp_a           = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_a);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_a);
            tb0 += tb_step; tb1 += tb_step;

            HVX_VectorPair vp_b           = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp_b);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp_b);
        }
        start_row = pair_end;
    }

    const HVX_Vector vzero = Q6_V_vzero();
    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const bool      next_row_valid = (r + 1u) < end_row && (r + 1u) < n_rows;
        const uint8_t * p0             = src + (size_t) r * src_stride_bytes;
        const uint8_t * p1             = next_row_valid ? (p0 + src_stride_bytes) : NULL;
        const uint32_t  r0             = r / HMX_FP16_TILE_N_ROWS;
        const uint32_t  r1_half        = (r % HMX_FP16_TILE_N_ROWS) / 2u;

        __fp16 *     tb0     = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
        __fp16 *     tb1     = tb0 + tile_stride_elms;
        const size_t tb_step = 2u * tile_stride_elms;

        for (uint32_t c = 0u; c < head_dim; c += 128u) {
            HVX_Vector a0, a1, b0 = vzero, b1 = vzero;
            hvx_tq3_dequant_blk128_vec(*(const HVX_UVector *) p0, vlut, ctrl_s24, ctrl_rep8, v_bit8, &a0, &a1);
            p0 += sizeof(block_tq3_0);
            if (p1) {
                hvx_tq3_dequant_blk128_vec(*(const HVX_UVector *) p1, vlut, ctrl_s24, ctrl_rep8, v_bit8, &b0, &b1);
                p1 += sizeof(block_tq3_0);
            }
            HVX_VectorPair vp0            = Q6_W_vshuff_VVR(b0, a0, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp0);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp0);
            tb0 += tb_step; tb1 += tb_step;

            HVX_VectorPair vp1            = Q6_W_vshuff_VVR(b1, a1, -2);
            ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp1);
            ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp1);
            tb0 += tb_step; tb1 += tb_step;
        }
    }
}

#endif /* HVX_TURBOQUANT_H */

#endif /* HMX_FA_KERNELS_H */
