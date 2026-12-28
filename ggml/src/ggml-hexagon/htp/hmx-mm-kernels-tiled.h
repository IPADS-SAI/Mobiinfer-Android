#include "hmx-utils.h"
#include "hmx-queue.h"

// MXFP4 dequantization LUT: maps 4-bit index to fp16 mantissa value
// kvalues: 0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6
static const __fp16 mxfp4_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
    0, 0, 0.5, 0, 1, 0, 1.5, 0, 2, 0, 3, 0, 4, 0, 6, 0, 0, 0, -0.5, 0, -1, 0, -1.5, 0, -2, 0, -3, 0, -4, 0, -6, 0,
};

static const __fp16 iq2_nl_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
    -99, 0, -30, 0, 30, 0, 99, 0,
};

static const __fp16 iq3_nl_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
    -107, 0, -67, 0, -38, 0, -12, 0, 12, 0, 38, 0, 67, 0, 107, 0,
};

static const __fp16 iq4_nl_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
    -127, 0, -104, 0, -83, 0, -65, 0, -49, 0, -35, 0, -22, 0, -10, 0,
    1,    0, 13,   0, 25,  0, 38,  0, 53,  0, 69,  0, 89,  0, 113, 0,
};

// IQ5_NL dual-bank 32-entry FP16 LUT (single HVX vector):
//   Rt=0 (q in  0..15) reads even halfwords of lower 64B (indices  0,2,...,30)
//   Rt=1 (q in 16..31) reads even halfwords of upper 64B (indices 32,34,...,62)
static const __fp16 iq5_nl_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
    -127, 0, -105, 0, -90, 0, -79, 0, -70, 0, -62, 0, -54, 0, -47, 0,
     -41, 0,  -35, 0, -29, 0, -24, 0, -18, 0, -13, 0,  -8, 0,  -3, 0,
       3, 0,    8, 0,  13, 0,  18, 0,  24, 0,  29, 0,  35, 0,  41, 0,
      47, 0,   54, 0,  62, 0,  70, 0,  79, 0,  90, 0, 105, 0, 127, 0,
};

static const __fp16 q3_k_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
    0, 0, 1, 0, 2, 0, 3, 0, -4, 0, -3, 0, -2, 0, -1, 0,
};

// Q4_0 dequantization LUT: maps 4-bit nibble q in 0..15 to exact FP16 (q - 8)
static const __fp16 q4_0_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
    -8, 0, -7, 0, -6, 0, -5, 0, -4, 0, -3, 0, -2, 0, -1, 0,
     0, 0,  1, 0,  2, 0,  3, 0,  4, 0,  5, 0,  6, 0,  7, 0,
};

// Q4_1 / Q4_K LUT: maps 4-bit nibble q in 0..15 to exact FP16 q
static const __fp16 q4_1_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
     0, 0,  1, 0,  2, 0,  3, 0,  4, 0,  5, 0,  6, 0,  7, 0,
     8, 0,  9, 0, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 15, 0,
};

// IQ3_XXS LUT: maps 4-bit (sign << 3 | code3) to exact FP16 (+/- grid_mag / 2).
// Halving the grid magnitudes avoids FP16 scale underflow while doubling headroom on d * (0.5 + sc4).
static const __fp16 iq3_xxs_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
      2, 0,   6, 0,  10, 0,  14, 0,  18, 0,  22, 0,  26, 0,  31, 0,
     -2, 0,  -6, 0, -10, 0, -14, 0, -18, 0, -22, 0, -26, 0, -31, 0,
};

#if __HVX_ARCH__ < 79
// Q5_0 dual-bank LUT (single HVX vector): maps 5-bit q in 0..31 to exact FP16 (q - 16)
static const __fp16 q5_0_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
    -16, 0, -15, 0, -14, 0, -13, 0, -12, 0, -11, 0, -10, 0,  -9, 0,
     -8, 0,  -7, 0,  -6, 0,  -5, 0,  -4, 0,  -3, 0,  -2, 0,  -1, 0,
      0, 0,   1, 0,   2, 0,   3, 0,   4, 0,   5, 0,   6, 0,   7, 0,
      8, 0,   9, 0,  10, 0,  11, 0,  12, 0,  13, 0,  14, 0,  15, 0,
};

// Q5_K / Q5_1 dual-bank LUT (single HVX vector):
//   Rt=0 (q in 0..15)  reads even halfwords of lower 64B (indices 0,2,...,30)
//   Rt=1 (q in 16..31) reads even halfwords of upper 64B (indices 32,34,...,62)
static const __fp16 q5_k_to_fp16_lut[64] __attribute__((aligned(VLEN))) = {
     0, 0,  1, 0,  2, 0,  3, 0,  4, 0,  5, 0,  6, 0,  7, 0,
     8, 0,  9, 0, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 15, 0,
    16, 0, 17, 0, 18, 0, 19, 0, 20, 0, 21, 0, 22, 0, 23, 0,
    24, 0, 25, 0, 26, 0, 27, 0, 28, 0, 29, 0, 30, 0, 31, 0,
};
#endif

// --- tiled format dequantizers ---

typedef struct tiled_dequantize_state tiled_dequantize_state_t;
typedef void (*tiled_dequant_task_fn_t)(const tiled_dequantize_state_t * state, uint32_t start_tile, uint32_t end_tile);

struct tiled_dequantize_state {
    __fp16                  * dst;
    const uint8_t           * src;
    tiled_dequant_task_fn_t   task_fn;

    struct fastdiv_values     n_k_tiles_div;
    uint32_t                  n_k_tiles;
    uint32_t                  n_weight_tiles;
    uint32_t                  n_tot_tiles;
    uint32_t                  n_tiles_per_task;
    uint32_t                  tile_size;
    uint32_t                  aligned_tile_size;
    uint32_t                  n_tasks;
    uint32_t                  n_cols;
    uint32_t                  k_block;
    size_t                    row_stride;
    uint32_t                  weight_type;
};

static void dequantize_tiled_weight_to_fp16_task_q1_0(
        const tiled_dequantize_state_t *state,
        uint32_t start_tile, uint32_t end_tile) {

    const HVX_Vector v_neg_one = Q6_Vb_vsplat_R(-1);
    const HVX_Vector v_pos_one = Q6_Vb_vsplat_R(1);

    for (uint32_t t = start_tile; t < end_tile; t++) {
        const uint8_t * tile_src = state->src + t * state->aligned_tile_size;
        __fp16 * dst_ptr = state->dst + 4 * t * HTP_MM_HMX_TILE_N_ELMS;

        const HVX_Vector v_sc = hvx_vmem(tile_src + 512);
        const HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));

        for (uint32_t q = 0; q < 4; q++) {
            const HVX_Vector v_plane = hvx_vmem(tile_src + q * 128);
            __fp16 * quarter_dst = dst_ptr + q * HTP_MM_HMX_TILE_N_ELMS;

            #pragma unroll
            for (int g = 0; g < 8; g++) {
                const HVX_Vector     v_q  = unpack_q1_0_group(v_plane, g, v_neg_one, v_pos_one);
                const HVX_VectorPair vp16 = Q6_Wh_vunpack_Vb(v_q);
                const HVX_VectorPair vp_k = Q6_W_vdeal_VVR(Q6_V_hi_W(vp16), Q6_V_lo_W(vp16), -4);

                hvx_vmem(quarter_dst + (2 * g + 0) * 64) =
                    Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k)), v_scale));
                hvx_vmem(quarter_dst + (2 * g + 1) * 64) =
                    Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k)), v_scale));
            }
        }
    }
}

// --- Shared 8-vector (half-tile) staged scale+store helpers ---
// Keeping only the compact pre-unpack state (4 HVX vectors) live across the half-tile
// pipeline boundary lets HVX overlap loads/unpacks of the next half with vmpy/cvt/stores
// of the current half with 0 register spills and 0 ULP numerical difference.

static inline void hmx_dq_staged_scale_store_8v(
        HVX_Vector * restrict dst_v, HVX_Vector v_scale,
        HVX_VectorPair p0, HVX_VectorPair p1, HVX_VectorPair p2, HVX_VectorPair p3) {
#if __HVX_ARCH__ >= 81
    dst_v[0] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p0)), v_scale);
    dst_v[1] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p0)), v_scale);
    dst_v[2] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p1)), v_scale);
    dst_v[3] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p1)), v_scale);
    dst_v[4] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p2)), v_scale);
    dst_v[5] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p2)), v_scale);
    dst_v[6] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p3)), v_scale);
    dst_v[7] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p3)), v_scale);
#else
    HVX_Vector m0 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p0)), v_scale);
    HVX_Vector m1 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p0)), v_scale);
    HVX_Vector m2 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p1)), v_scale);
    HVX_Vector m3 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p1)), v_scale);
    HVX_Vector m4 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p2)), v_scale);
    HVX_Vector m5 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p2)), v_scale);
    HVX_Vector m6 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p3)), v_scale);
    HVX_Vector m7 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p3)), v_scale);

    dst_v[0] = Q6_Vhf_equals_Vqf16(m0);
    dst_v[1] = Q6_Vhf_equals_Vqf16(m1);
    dst_v[2] = Q6_Vhf_equals_Vqf16(m2);
    dst_v[3] = Q6_Vhf_equals_Vqf16(m3);
    dst_v[4] = Q6_Vhf_equals_Vqf16(m4);
    dst_v[5] = Q6_Vhf_equals_Vqf16(m5);
    dst_v[6] = Q6_Vhf_equals_Vqf16(m6);
    dst_v[7] = Q6_Vhf_equals_Vqf16(m7);
#endif
}

static inline void hmx_dq_staged_scale_off_store_8v(
        HVX_Vector * restrict dst_v, HVX_Vector v_scale, HVX_Vector v_off,
        HVX_VectorPair p0, HVX_VectorPair p1, HVX_VectorPair p2, HVX_VectorPair p3) {
    HVX_Vector m0 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p0)), v_scale);
    HVX_Vector m1 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p0)), v_scale);
    HVX_Vector m2 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p1)), v_scale);
    HVX_Vector m3 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p1)), v_scale);
    HVX_Vector m4 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p2)), v_scale);
    HVX_Vector m5 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p2)), v_scale);
    HVX_Vector m6 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p3)), v_scale);
    HVX_Vector m7 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p3)), v_scale);

    dst_v[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m0, v_off));
    dst_v[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m1, v_off));
    dst_v[2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m2, v_off));
    dst_v[3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m3, v_off));
    dst_v[4] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m4, v_off));
    dst_v[5] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m5, v_off));
    dst_v[6] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m6, v_off));
    dst_v[7] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m7, v_off));
}

static inline void hmx_dq_staged_fp16_scale_store_8v(
        HVX_Vector * restrict dst_v, HVX_Vector v_scale,
        HVX_VectorPair p0, HVX_VectorPair p1, HVX_VectorPair p2, HVX_VectorPair p3) {
    HVX_Vector m0 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p0), v_scale);
    HVX_Vector m1 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p0), v_scale);
    HVX_Vector m2 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p1), v_scale);
    HVX_Vector m3 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p1), v_scale);
    HVX_Vector m4 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p2), v_scale);
    HVX_Vector m5 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p2), v_scale);
    HVX_Vector m6 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p3), v_scale);
    HVX_Vector m7 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p3), v_scale);

    dst_v[0] = Q6_Vhf_equals_Vqf16(m0);
    dst_v[1] = Q6_Vhf_equals_Vqf16(m1);
    dst_v[2] = Q6_Vhf_equals_Vqf16(m2);
    dst_v[3] = Q6_Vhf_equals_Vqf16(m3);
    dst_v[4] = Q6_Vhf_equals_Vqf16(m4);
    dst_v[5] = Q6_Vhf_equals_Vqf16(m5);
    dst_v[6] = Q6_Vhf_equals_Vqf16(m6);
    dst_v[7] = Q6_Vhf_equals_Vqf16(m7);
}

static inline void hmx_dq_staged_vhf_scale_off_store_8v(
        HVX_Vector * restrict dst_v, HVX_Vector v_scale, HVX_Vector v_off,
        HVX_VectorPair p0, HVX_VectorPair p1, HVX_VectorPair p2, HVX_VectorPair p3) {
    HVX_Vector m0 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p0), v_scale);
    HVX_Vector m1 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p0), v_scale);
    HVX_Vector m2 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p1), v_scale);
    HVX_Vector m3 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p1), v_scale);
    HVX_Vector m4 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p2), v_scale);
    HVX_Vector m5 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p2), v_scale);
    HVX_Vector m6 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p3), v_scale);
    HVX_Vector m7 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p3), v_scale);

    dst_v[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m0, v_off));
    dst_v[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m1, v_off));
    dst_v[2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m2, v_off));
    dst_v[3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m3, v_off));
    dst_v[4] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m4, v_off));
    dst_v[5] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m5, v_off));
    dst_v[6] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m6, v_off));
    dst_v[7] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m7, v_off));
}

// Load 256B (2 HVX vectors) of 4-bit nibbles and pre-shuffle into 4 byte vectors
// ready for Q6_Wh_vlut16_VbVhR (direct nibble -> FP16 LUT, eliminating vsub/vunpack/Vhf_equals_Vh).
static inline void hmx_dq_q4_load_vlut(
        const uint8_t * restrict p, HVX_Vector mask_h4,
        HVX_Vector * a0, HVX_Vector * a1, HVX_Vector * a2, HVX_Vector * a3) {
    HVX_Vector vq0 = hvx_vmem(p + 0);
    HVX_Vector vq1 = hvx_vmem(p + 128);
    HVX_VectorPair sh0 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq0, 4), Q6_V_vand_VV(vq0, mask_h4), -1);
    HVX_VectorPair sh1 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq1, 4), Q6_V_vand_VV(vq1, mask_h4), -1);
    *a0 = Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh0));
    *a1 = Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh0));
    *a2 = Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh1));
    *a3 = Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh1));
}

static inline void hmx_dq_fp16_scale_store_4v(
        HVX_Vector * restrict dst_v, HVX_Vector v_scale,
        HVX_VectorPair p0, HVX_VectorPair p1) {
#if __HVX_ARCH__ >= 81
    dst_v[0] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(p0), v_scale);
    dst_v[1] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(p0), v_scale);
    dst_v[2] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(p1), v_scale);
    dst_v[3] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(p1), v_scale);
#else
    HVX_Vector m0 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p0), v_scale);
    HVX_Vector m1 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p0), v_scale);
    HVX_Vector m2 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p1), v_scale);
    HVX_Vector m3 = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p1), v_scale);
    dst_v[0] = Q6_Vhf_equals_Vqf16(m0);
    dst_v[1] = Q6_Vhf_equals_Vqf16(m1);
    dst_v[2] = Q6_Vhf_equals_Vqf16(m2);
    dst_v[3] = Q6_Vhf_equals_Vqf16(m3);
#endif
}

// Direct IEEE FP16 multiply on v81+ (0-bit-diff on all normal FP16 & Inf, avoids Vqf16 FTZ);
// keeps pure Vqf16 on <v81 to avoid .qf32 usage on pre-v81 silicon.
static inline void hmx_dq_fp16_scale_store_8v(
        HVX_Vector * restrict dst_v, HVX_Vector v_scale,
        HVX_VectorPair p0, HVX_VectorPair p1, HVX_VectorPair p2, HVX_VectorPair p3) {
#if __HVX_ARCH__ >= 81
    dst_v[0] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(p0), v_scale);
    dst_v[1] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(p0), v_scale);
    dst_v[2] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(p1), v_scale);
    dst_v[3] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(p1), v_scale);
    dst_v[4] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(p2), v_scale);
    dst_v[5] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(p2), v_scale);
    dst_v[6] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(p3), v_scale);
    dst_v[7] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(p3), v_scale);
#else
    hmx_dq_staged_fp16_scale_store_8v(dst_v, v_scale, p0, p1, p2, p3);
#endif
}

// Pre-permute a 128B byte-plane once so Q6_Wh_vlut16_VbVhR emits FP16 pairs directly
// in final HMX tile order (eliminating per-group Q6_Wh_vshuffoe_VhVh).
static inline HVX_Vector hmx_dq_preperm_b(HVX_Vector v) {
    return Q6_Vb_vshuff_Vb(Q6_Vh_vdeal_Vh(v));
}

// Load 256B (2 HVX vectors) of 5-bit Q5_K weights (low4 + high-bit plane) and pre-shuffle into
// 4 byte vectors ready for single-LUT dual-bank Q6_Wh_vlut16_VbVhI / Q6_Wh_vlut16or_WhVbVhI.
static inline void hmx_dq_q5_k_load_vlut(
        const uint8_t * restrict p, HVX_Vector v_plane, int jbase, HVX_Vector mask_h4,
        HVX_Vector * a0, HVX_Vector * a1, HVX_Vector * a2, HVX_Vector * a3) {
    HVX_Vector vq0 = hvx_vmem(p + 0);
    HVX_Vector vq1 = hvx_vmem(p + 128);
    HVX_Vector lo0 = hvx_q5k_or_hibit(Q6_V_vand_VV(vq0, mask_h4), v_plane, jbase + 0);
    HVX_Vector hi0 = hvx_q5k_or_hibit(Q6_Vub_vlsr_VubR(vq0, 4),   v_plane, jbase + 1);
    HVX_Vector lo1 = hvx_q5k_or_hibit(Q6_V_vand_VV(vq1, mask_h4), v_plane, jbase + 2);
    HVX_Vector hi1 = hvx_q5k_or_hibit(Q6_Vub_vlsr_VubR(vq1, 4),   v_plane, jbase + 3);
    HVX_VectorPair sh0 = Q6_W_vshuff_VVR(hi0, lo0, -1);
    HVX_VectorPair sh1 = Q6_W_vshuff_VVR(hi1, lo1, -1);
    *a0 = Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh0));
    *a1 = Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh0));
    *a2 = Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh1));
    *a3 = Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh1));
}

static inline void hmx_dq_q5_0_load_sh(
        const uint8_t * restrict p, HVX_Vector v_plane, int jbase, HVX_Vector mask_h4, HVX_Vector v16,
        HVX_VectorPair * sh0, HVX_VectorPair * sh1) {
    HVX_Vector vq0 = hvx_vmem(p + 0);
    HVX_Vector vq1 = hvx_vmem(p + 128);
    HVX_Vector lo0 = Q6_Vb_vsub_VbVb(hvx_q5k_or_hibit(Q6_V_vand_VV(vq0, mask_h4), v_plane, jbase + 0), v16);
    HVX_Vector hi0 = Q6_Vb_vsub_VbVb(hvx_q5k_or_hibit(Q6_Vub_vlsr_VubR(vq0, 4),   v_plane, jbase + 1), v16);
    HVX_Vector lo1 = Q6_Vb_vsub_VbVb(hvx_q5k_or_hibit(Q6_V_vand_VV(vq1, mask_h4), v_plane, jbase + 2), v16);
    HVX_Vector hi1 = Q6_Vb_vsub_VbVb(hvx_q5k_or_hibit(Q6_Vub_vlsr_VubR(vq1, 4),   v_plane, jbase + 3), v16);
    *sh0 = Q6_W_vshuff_VVR(hi0, lo0, -1);
    *sh1 = Q6_W_vshuff_VVR(hi1, lo1, -1);
}

static inline void hmx_dq_q5_k_load_sh(
        const uint8_t * restrict p, HVX_Vector v_plane, int jbase, HVX_Vector mask_h4,
        HVX_VectorPair * sh0, HVX_VectorPair * sh1) {
    HVX_Vector vq0 = hvx_vmem(p + 0);
    HVX_Vector vq1 = hvx_vmem(p + 128);
    HVX_Vector lo0 = hvx_q5k_or_hibit(Q6_V_vand_VV(vq0, mask_h4), v_plane, jbase + 0);
    HVX_Vector hi0 = hvx_q5k_or_hibit(Q6_Vub_vlsr_VubR(vq0, 4),   v_plane, jbase + 1);
    HVX_Vector lo1 = hvx_q5k_or_hibit(Q6_V_vand_VV(vq1, mask_h4), v_plane, jbase + 2);
    HVX_Vector hi1 = hvx_q5k_or_hibit(Q6_Vub_vlsr_VubR(vq1, 4),   v_plane, jbase + 3);
    *sh0 = Q6_W_vshuff_VVR(hi0, lo0, -1);
    *sh1 = Q6_W_vshuff_VVR(hi1, lo1, -1);
}

static inline void hmx_dq_q5_k_vlut_4v(
        HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3,
        HVX_Vector vlut_q5k,
        HVX_VectorPair * p0, HVX_VectorPair * p1, HVX_VectorPair * p2, HVX_VectorPair * p3) {
    *p0 = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(a0, vlut_q5k, 0), a0, vlut_q5k, 1);
    *p1 = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(a1, vlut_q5k, 0), a1, vlut_q5k, 1);
    *p2 = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(a2, vlut_q5k, 0), a2, vlut_q5k, 1);
    *p3 = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(a3, vlut_q5k, 0), a3, vlut_q5k, 1);
}

// Extract 4 pre-permuted 3-bit index vectors (0..7) for Q3_K half-tile (compact 4-reg pipeline state).
static inline void hmx_dq_q3_k_prep_4g(
        HVX_Vector v_q_perm, int gbase, HVX_Vector v_neg_perm, HVX_Vector mask_03,
        HVX_Vector * i0, HVX_Vector * i1, HVX_Vector * i2, HVX_Vector * i3) {
    HVX_Vector l0 = unpack_q3_k_low2_plane(v_q_perm, gbase + 0, mask_03);
    HVX_Vector l1 = unpack_q3_k_low2_plane(v_q_perm, gbase + 1, mask_03);
    HVX_Vector l2 = unpack_q3_k_low2_plane(v_q_perm, gbase + 2, mask_03);
    HVX_Vector l3 = unpack_q3_k_low2_plane(v_q_perm, gbase + 3, mask_03);
    *i0 = Q6_V_vandor_VQR(l0, Q6_Q_vand_VR(v_neg_perm, 0x01010101u << (gbase + 0)), 0x04040404);
    *i1 = Q6_V_vandor_VQR(l1, Q6_Q_vand_VR(v_neg_perm, 0x01010101u << (gbase + 1)), 0x04040404);
    *i2 = Q6_V_vandor_VQR(l2, Q6_Q_vand_VR(v_neg_perm, 0x01010101u << (gbase + 2)), 0x04040404);
    *i3 = Q6_V_vandor_VQR(l3, Q6_Q_vand_VR(v_neg_perm, 0x01010101u << (gbase + 3)), 0x04040404);
}

// Unpack 4 pre-permuted Q3_K groups directly to FP16 pairs in HMX tile order (zero vshuffoe).
static inline void hmx_dq_q3_k_unpack_perm_4g(
        HVX_Vector v_q_perm, int gbase, HVX_Vector v_neg_perm, HVX_Vector mask_03, HVX_Vector vlut_cvt,
        HVX_VectorPair * p0, HVX_VectorPair * p1, HVX_VectorPair * p2, HVX_VectorPair * p3) {
    HVX_Vector i0, i1, i2, i3;
    hmx_dq_q3_k_prep_4g(v_q_perm, gbase, v_neg_perm, mask_03, &i0, &i1, &i2, &i3);
    *p0 = Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0);
    *p1 = Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0);
    *p2 = Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0);
    *p3 = Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0);
}

// Shared software-pipelined 4-bit->FP16 vlut16 dequantizer for tiled Q4_0 and IQ4_NL weights (576 B / 32x32 tile).
static inline void dequantize_tiled_weight_to_fp16_task_q4_vlut_impl(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile,
        const __fp16 * restrict lut_fp16) {
    if (start_tile >= end_tile) {
        return;
    }

    const HVX_Vector mask_h4  = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector vlut_cvt = hvx_vmem(lut_fp16);
    const uint32_t   stride   = state->aligned_tile_size;
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) start_tile * HTP_MM_HMX_TILE_N_ELMS);

    HVX_Vector v_sc    = hvx_vmem(src + 512);
    HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));
    HVX_Vector a0, a1, a2, a3;
    hmx_dq_q4_load_vlut(src, mask_h4, &a0, &a1, &a2, &a3);

    for (uint32_t t = start_tile; t + 1 < end_tile; ++t) {
        HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(a0, vlut_cvt, 0);
        HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(a1, vlut_cvt, 0);
        HVX_VectorPair p2 = Q6_Wh_vlut16_VbVhR(a2, vlut_cvt, 0);
        HVX_VectorPair p3 = Q6_Wh_vlut16_VbVhR(a3, vlut_cvt, 0);
        hmx_dq_q4_load_vlut(src + 256, mask_h4, &a0, &a1, &a2, &a3);
        hmx_dq_fp16_scale_store_8v(dst, v_scale, p0, p1, p2, p3);

        p0 = Q6_Wh_vlut16_VbVhR(a0, vlut_cvt, 0);
        p1 = Q6_Wh_vlut16_VbVhR(a1, vlut_cvt, 0);
        p2 = Q6_Wh_vlut16_VbVhR(a2, vlut_cvt, 0);
        p3 = Q6_Wh_vlut16_VbVhR(a3, vlut_cvt, 0);
        src += stride;
        HVX_Vector nsc    = hvx_vmem(src + 512);
        HVX_Vector nscale = Q6_V_lo_W(Q6_W_vshuff_VVR(nsc, nsc, -2));
        hmx_dq_q4_load_vlut(src, mask_h4, &a0, &a1, &a2, &a3);
        hmx_dq_fp16_scale_store_8v(dst + 8, v_scale, p0, p1, p2, p3);

        v_scale = nscale;
        dst += 16;
    }

    HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(a0, vlut_cvt, 0);
    HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(a1, vlut_cvt, 0);
    HVX_VectorPair p2 = Q6_Wh_vlut16_VbVhR(a2, vlut_cvt, 0);
    HVX_VectorPair p3 = Q6_Wh_vlut16_VbVhR(a3, vlut_cvt, 0);
    hmx_dq_q4_load_vlut(src + 256, mask_h4, &a0, &a1, &a2, &a3);
    hmx_dq_fp16_scale_store_8v(dst, v_scale, p0, p1, p2, p3);

    p0 = Q6_Wh_vlut16_VbVhR(a0, vlut_cvt, 0);
    p1 = Q6_Wh_vlut16_VbVhR(a1, vlut_cvt, 0);
    p2 = Q6_Wh_vlut16_VbVhR(a2, vlut_cvt, 0);
    p3 = Q6_Wh_vlut16_VbVhR(a3, vlut_cvt, 0);
    hmx_dq_fp16_scale_store_8v(dst + 8, v_scale, p0, p1, p2, p3);
}

// Dequantize tiled Q4_0 weights (in VTCM) to tile-major FP16 using direct 4-bit->FP16 vlut16.
static void dequantize_tiled_weight_to_fp16_task_q4_0(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    dequantize_tiled_weight_to_fp16_task_q4_vlut_impl(state, start_tile, end_tile, q4_0_to_fp16_lut);
}

static void dequantize_tiled_weight_to_fp16_task_q4_1(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    const HVX_Vector mask_h4  = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector vlut_cvt = hvx_vmem(q4_1_to_fp16_lut);
    const uint32_t   stride   = state->aligned_tile_size;
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) start_tile * HTP_MM_HMX_TILE_N_ELMS);

    HVX_Vector vso     = hvx_vmem(src + 512);
    HVX_Vector v_scale = Q6_Vh_vshuffe_VhVh(vso, vso);
    HVX_Vector v_off   = Q6_Vh_vshuffo_VhVh(vso, vso);
    HVX_Vector a0, a1, a2, a3;
    hmx_dq_q4_load_vlut(src, mask_h4, &a0, &a1, &a2, &a3);

    for (uint32_t t = start_tile; t + 1 < end_tile; ++t) {
        HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(a0, vlut_cvt, 0);
        HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(a1, vlut_cvt, 0);
        HVX_VectorPair p2 = Q6_Wh_vlut16_VbVhR(a2, vlut_cvt, 0);
        HVX_VectorPair p3 = Q6_Wh_vlut16_VbVhR(a3, vlut_cvt, 0);
        hmx_dq_q4_load_vlut(src + 256, mask_h4, &a0, &a1, &a2, &a3);
        hmx_dq_staged_vhf_scale_off_store_8v(dst, v_scale, v_off, p0, p1, p2, p3);

        p0 = Q6_Wh_vlut16_VbVhR(a0, vlut_cvt, 0);
        p1 = Q6_Wh_vlut16_VbVhR(a1, vlut_cvt, 0);
        p2 = Q6_Wh_vlut16_VbVhR(a2, vlut_cvt, 0);
        p3 = Q6_Wh_vlut16_VbVhR(a3, vlut_cvt, 0);
        src += stride;
        HVX_Vector nvso   = hvx_vmem(src + 512);
        HVX_Vector nscale = Q6_Vh_vshuffe_VhVh(nvso, nvso);
        HVX_Vector noff   = Q6_Vh_vshuffo_VhVh(nvso, nvso);
        hmx_dq_q4_load_vlut(src, mask_h4, &a0, &a1, &a2, &a3);
        hmx_dq_staged_vhf_scale_off_store_8v(dst + 8, v_scale, v_off, p0, p1, p2, p3);

        v_scale = nscale;
        v_off   = noff;
        dst += 16;
    }

    HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(a0, vlut_cvt, 0);
    HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(a1, vlut_cvt, 0);
    HVX_VectorPair p2 = Q6_Wh_vlut16_VbVhR(a2, vlut_cvt, 0);
    HVX_VectorPair p3 = Q6_Wh_vlut16_VbVhR(a3, vlut_cvt, 0);
    hmx_dq_q4_load_vlut(src + 256, mask_h4, &a0, &a1, &a2, &a3);
    hmx_dq_staged_vhf_scale_off_store_8v(dst, v_scale, v_off, p0, p1, p2, p3);

    p0 = Q6_Wh_vlut16_VbVhR(a0, vlut_cvt, 0);
    p1 = Q6_Wh_vlut16_VbVhR(a1, vlut_cvt, 0);
    p2 = Q6_Wh_vlut16_VbVhR(a2, vlut_cvt, 0);
    p3 = Q6_Wh_vlut16_VbVhR(a3, vlut_cvt, 0);
    hmx_dq_staged_vhf_scale_off_store_8v(dst + 8, v_scale, v_off, p0, p1, p2, p3);
}

// Dequantize tiled IQ4_NL weights (in VTCM) to tile-major FP16 using the exact same
// software-pipelined vlut16 path as Q4_0 (differing only by the 16-entry FP16 LUT).
static void dequantize_tiled_weight_to_fp16_task_iq4_nl(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    dequantize_tiled_weight_to_fp16_task_q4_vlut_impl(state, start_tile, end_tile, iq4_nl_to_fp16_lut);
}

static inline HVX_Vector hmx_dq_mxfp4_scale(const uint8_t * restrict src) {
    HVX_Vector v  = hvx_vmem(src + 512);
    HVX_Vector vh = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v));
    vh = Q6_Vh_vsub_VhVh(vh, Q6_Vh_vsplat_R(112));
    vh = Q6_Vh_vmax_VhVh(vh, Q6_V_vzero());
    vh = Q6_Vh_vmin_VhVh(vh, Q6_Vh_vsplat_R(30));
    vh = Q6_Vh_vasl_VhR(vh, 10);
    return Q6_V_lo_W(Q6_W_vshuff_VVR(vh, vh, -2));
}

static void dequantize_tiled_weight_to_fp16_task_mxfp4(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    const HVX_Vector mask_h4  = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector vlut_cvt = hvx_vmem(mxfp4_to_fp16_lut);
    const uint32_t   stride   = state->aligned_tile_size;
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) start_tile * HTP_MM_HMX_TILE_N_ELMS);

    HVX_Vector v_scale = hmx_dq_mxfp4_scale(src);
    HVX_Vector a0, a1, a2, a3;
    hmx_dq_q4_load_vlut(src, mask_h4, &a0, &a1, &a2, &a3);

    for (uint32_t t = start_tile; t + 1 < end_tile; ++t) {
        HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(a0, vlut_cvt, 0);
        HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(a1, vlut_cvt, 0);
        HVX_VectorPair p2 = Q6_Wh_vlut16_VbVhR(a2, vlut_cvt, 0);
        HVX_VectorPair p3 = Q6_Wh_vlut16_VbVhR(a3, vlut_cvt, 0);
        hmx_dq_q4_load_vlut(src + 256, mask_h4, &a0, &a1, &a2, &a3);
        hmx_dq_fp16_scale_store_8v(dst, v_scale, p0, p1, p2, p3);

        p0 = Q6_Wh_vlut16_VbVhR(a0, vlut_cvt, 0);
        p1 = Q6_Wh_vlut16_VbVhR(a1, vlut_cvt, 0);
        p2 = Q6_Wh_vlut16_VbVhR(a2, vlut_cvt, 0);
        p3 = Q6_Wh_vlut16_VbVhR(a3, vlut_cvt, 0);
        src += stride;
        HVX_Vector nscale = hmx_dq_mxfp4_scale(src);
        hmx_dq_q4_load_vlut(src, mask_h4, &a0, &a1, &a2, &a3);
        hmx_dq_fp16_scale_store_8v(dst + 8, v_scale, p0, p1, p2, p3);

        v_scale = nscale;
        dst += 16;
    }

    HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(a0, vlut_cvt, 0);
    HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(a1, vlut_cvt, 0);
    HVX_VectorPair p2 = Q6_Wh_vlut16_VbVhR(a2, vlut_cvt, 0);
    HVX_VectorPair p3 = Q6_Wh_vlut16_VbVhR(a3, vlut_cvt, 0);
    hmx_dq_q4_load_vlut(src + 256, mask_h4, &a0, &a1, &a2, &a3);
    hmx_dq_fp16_scale_store_8v(dst, v_scale, p0, p1, p2, p3);

    p0 = Q6_Wh_vlut16_VbVhR(a0, vlut_cvt, 0);
    p1 = Q6_Wh_vlut16_VbVhR(a1, vlut_cvt, 0);
    p2 = Q6_Wh_vlut16_VbVhR(a2, vlut_cvt, 0);
    p3 = Q6_Wh_vlut16_VbVhR(a3, vlut_cvt, 0);
    hmx_dq_fp16_scale_store_8v(dst + 8, v_scale, p0, p1, p2, p3);
}

static void dequantize_tiled_weight_to_fp16_task_q8_0(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    const uint32_t stride = state->aligned_tile_size;
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) start_tile * HTP_MM_HMX_TILE_N_ELMS);

    HVX_Vector v_sc    = hvx_vmem(src + 1024);
    HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));
    HVX_Vector b0 = hvx_vmem(src + 0 * 128);
    HVX_Vector b1 = hvx_vmem(src + 1 * 128);
    HVX_Vector b2 = hvx_vmem(src + 2 * 128);
    HVX_Vector b3 = hvx_vmem(src + 3 * 128);

    for (uint32_t t = start_tile; t + 1 < end_tile; ++t) {
        HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(b0);
        HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(b1);
        HVX_VectorPair p2 = Q6_Wh_vunpack_Vb(b2);
        HVX_VectorPair p3 = Q6_Wh_vunpack_Vb(b3);
        b0 = hvx_vmem(src + 4 * 128);
        b1 = hvx_vmem(src + 5 * 128);
        b2 = hvx_vmem(src + 6 * 128);
        b3 = hvx_vmem(src + 7 * 128);
        hmx_dq_staged_scale_store_8v(dst, v_scale, p0, p1, p2, p3);

        p0 = Q6_Wh_vunpack_Vb(b0);
        p1 = Q6_Wh_vunpack_Vb(b1);
        p2 = Q6_Wh_vunpack_Vb(b2);
        p3 = Q6_Wh_vunpack_Vb(b3);
        src += stride;
        HVX_Vector nsc    = hvx_vmem(src + 1024);
        HVX_Vector nscale = Q6_V_lo_W(Q6_W_vshuff_VVR(nsc, nsc, -2));
        b0 = hvx_vmem(src + 0 * 128);
        b1 = hvx_vmem(src + 1 * 128);
        b2 = hvx_vmem(src + 2 * 128);
        b3 = hvx_vmem(src + 3 * 128);
        hmx_dq_staged_scale_store_8v(dst + 8, v_scale, p0, p1, p2, p3);

        v_scale = nscale;
        dst += 16;
    }

    HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(b0);
    HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(b1);
    HVX_VectorPair p2 = Q6_Wh_vunpack_Vb(b2);
    HVX_VectorPair p3 = Q6_Wh_vunpack_Vb(b3);
    b0 = hvx_vmem(src + 4 * 128);
    b1 = hvx_vmem(src + 5 * 128);
    b2 = hvx_vmem(src + 6 * 128);
    b3 = hvx_vmem(src + 7 * 128);
    hmx_dq_staged_scale_store_8v(dst, v_scale, p0, p1, p2, p3);

    p0 = Q6_Wh_vunpack_Vb(b0);
    p1 = Q6_Wh_vunpack_Vb(b1);
    p2 = Q6_Wh_vunpack_Vb(b2);
    p3 = Q6_Wh_vunpack_Vb(b3);
    hmx_dq_staged_scale_store_8v(dst + 8, v_scale, p0, p1, p2, p3);
}

static void dequantize_tiled_weight_to_fp16_task_q5_0(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const uint32_t   stride  = state->aligned_tile_size;
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) start_tile * HTP_MM_HMX_TILE_N_ELMS);

    HVX_Vector v_plane = hvx_vmem(src + 512);
    HVX_Vector v_sc    = hvx_vmem(src + 640);
    HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));
#if __HVX_ARCH__ < 79
    const HVX_Vector vlut_q5_0 = hvx_vmem(q5_0_to_fp16_lut);
    HVX_Vector a0, a1, a2, a3;
    hmx_dq_q5_k_load_vlut(src, v_plane, 0, mask_h4, &a0, &a1, &a2, &a3);

    for (uint32_t t = start_tile; t + 1 < end_tile; ++t) {
        HVX_VectorPair p0, p1, p2, p3;
        hmx_dq_q5_k_vlut_4v(a0, a1, a2, a3, vlut_q5_0, &p0, &p1, &p2, &p3);
        hmx_dq_q5_k_load_vlut(src + 256, v_plane, 4, mask_h4, &a0, &a1, &a2, &a3);
        hmx_dq_fp16_scale_store_8v(dst, v_scale, p0, p1, p2, p3);

        hmx_dq_q5_k_vlut_4v(a0, a1, a2, a3, vlut_q5_0, &p0, &p1, &p2, &p3);
        src += stride;
        v_plane = hvx_vmem(src + 512);
        HVX_Vector nsc    = hvx_vmem(src + 640);
        HVX_Vector nscale = Q6_V_lo_W(Q6_W_vshuff_VVR(nsc, nsc, -2));
        hmx_dq_q5_k_load_vlut(src, v_plane, 0, mask_h4, &a0, &a1, &a2, &a3);
        hmx_dq_fp16_scale_store_8v(dst + 8, v_scale, p0, p1, p2, p3);

        v_scale = nscale;
        dst += 16;
    }

    HVX_VectorPair p0, p1, p2, p3;
    hmx_dq_q5_k_vlut_4v(a0, a1, a2, a3, vlut_q5_0, &p0, &p1, &p2, &p3);
    hmx_dq_q5_k_load_vlut(src + 256, v_plane, 4, mask_h4, &a0, &a1, &a2, &a3);
    hmx_dq_fp16_scale_store_8v(dst, v_scale, p0, p1, p2, p3);

    hmx_dq_q5_k_vlut_4v(a0, a1, a2, a3, vlut_q5_0, &p0, &p1, &p2, &p3);
    hmx_dq_fp16_scale_store_8v(dst + 8, v_scale, p0, p1, p2, p3);
#else
    const HVX_Vector v16 = Q6_Vb_vsplat_R(16);
    HVX_VectorPair sh0, sh1;
    hmx_dq_q5_0_load_sh(src, v_plane, 0, mask_h4, v16, &sh0, &sh1);

    for (uint32_t t = start_tile; t + 1 < end_tile; ++t) {
        HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh0));
        HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh0));
        HVX_VectorPair p2 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh1));
        HVX_VectorPair p3 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh1));
        hmx_dq_q5_0_load_sh(src + 256, v_plane, 4, mask_h4, v16, &sh0, &sh1);
        hmx_dq_staged_scale_store_8v(dst, v_scale, p0, p1, p2, p3);

        p0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh0));
        p1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh0));
        p2 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh1));
        p3 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh1));
        src += stride;
        v_plane = hvx_vmem(src + 512);
        HVX_Vector nsc    = hvx_vmem(src + 640);
        HVX_Vector nscale = Q6_V_lo_W(Q6_W_vshuff_VVR(nsc, nsc, -2));
        hmx_dq_q5_0_load_sh(src, v_plane, 0, mask_h4, v16, &sh0, &sh1);
        hmx_dq_staged_scale_store_8v(dst + 8, v_scale, p0, p1, p2, p3);

        v_scale = nscale;
        dst += 16;
    }

    HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh0));
    HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh0));
    HVX_VectorPair p2 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh1));
    HVX_VectorPair p3 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh1));
    hmx_dq_q5_0_load_sh(src + 256, v_plane, 4, mask_h4, v16, &sh0, &sh1);
    hmx_dq_staged_scale_store_8v(dst, v_scale, p0, p1, p2, p3);

    p0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh0));
    p1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh0));
    p2 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh1));
    p3 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh1));
    hmx_dq_staged_scale_store_8v(dst + 8, v_scale, p0, p1, p2, p3);
#endif
}

static void dequantize_tiled_weight_to_fp16_task_q5_k(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const uint32_t   stride  = state->aligned_tile_size;
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) start_tile * HTP_MM_HMX_TILE_N_ELMS);

    HVX_Vector vso     = hvx_vmem(src + 512);
    HVX_Vector v_scale = Q6_Vh_vshuffe_VhVh(vso, vso);
    HVX_Vector v_off   = Q6_Vh_vshuffo_VhVh(vso, vso);
    HVX_Vector v_plane = hvx_vmem(src + 640);
#if __HVX_ARCH__ < 79
    // On v73/v75, single-LUT dual-bank vlut16 eliminates 16 slow Vhf_equals_Vh per tile (+9% faster).
    const HVX_Vector vlut_q5k = hvx_vmem(q5_k_to_fp16_lut);
    HVX_Vector a0, a1, a2, a3;
    hmx_dq_q5_k_load_vlut(src, v_plane, 0, mask_h4, &a0, &a1, &a2, &a3);

    for (uint32_t t = start_tile; t + 1 < end_tile; ++t) {
        HVX_VectorPair p0, p1, p2, p3;
        hmx_dq_q5_k_vlut_4v(a0, a1, a2, a3, vlut_q5k, &p0, &p1, &p2, &p3);
        hmx_dq_q5_k_load_vlut(src + 256, v_plane, 4, mask_h4, &a0, &a1, &a2, &a3);
        hmx_dq_staged_vhf_scale_off_store_8v(dst, v_scale, v_off, p0, p1, p2, p3);

        hmx_dq_q5_k_vlut_4v(a0, a1, a2, a3, vlut_q5k, &p0, &p1, &p2, &p3);
        src += stride;
        HVX_Vector nvso   = hvx_vmem(src + 512);
        HVX_Vector nscale = Q6_Vh_vshuffe_VhVh(nvso, nvso);
        HVX_Vector noff   = Q6_Vh_vshuffo_VhVh(nvso, nvso);
        v_plane = hvx_vmem(src + 640);
        hmx_dq_q5_k_load_vlut(src, v_plane, 0, mask_h4, &a0, &a1, &a2, &a3);
        hmx_dq_staged_vhf_scale_off_store_8v(dst + 8, v_scale, v_off, p0, p1, p2, p3);

        v_scale = nscale;
        v_off   = noff;
        dst += 16;
    }

    HVX_VectorPair p0, p1, p2, p3;
    hmx_dq_q5_k_vlut_4v(a0, a1, a2, a3, vlut_q5k, &p0, &p1, &p2, &p3);
    hmx_dq_q5_k_load_vlut(src + 256, v_plane, 4, mask_h4, &a0, &a1, &a2, &a3);
    hmx_dq_staged_vhf_scale_off_store_8v(dst, v_scale, v_off, p0, p1, p2, p3);

    hmx_dq_q5_k_vlut_4v(a0, a1, a2, a3, vlut_q5k, &p0, &p1, &p2, &p3);
    hmx_dq_staged_vhf_scale_off_store_8v(dst + 8, v_scale, v_off, p0, p1, p2, p3);
#else
    HVX_VectorPair sh0, sh1;
    hmx_dq_q5_k_load_sh(src, v_plane, 0, mask_h4, &sh0, &sh1);

    for (uint32_t t = start_tile; t + 1 < end_tile; ++t) {
        HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh0));
        HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh0));
        HVX_VectorPair p2 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh1));
        HVX_VectorPair p3 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh1));
        hmx_dq_q5_k_load_sh(src + 256, v_plane, 4, mask_h4, &sh0, &sh1);
        hmx_dq_staged_scale_off_store_8v(dst, v_scale, v_off, p0, p1, p2, p3);

        p0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh0));
        p1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh0));
        p2 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh1));
        p3 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh1));
        src += stride;
        HVX_Vector nvso   = hvx_vmem(src + 512);
        HVX_Vector nscale = Q6_Vh_vshuffe_VhVh(nvso, nvso);
        HVX_Vector noff   = Q6_Vh_vshuffo_VhVh(nvso, nvso);
        v_plane = hvx_vmem(src + 640);
        hmx_dq_q5_k_load_sh(src, v_plane, 0, mask_h4, &sh0, &sh1);
        hmx_dq_staged_scale_off_store_8v(dst + 8, v_scale, v_off, p0, p1, p2, p3);

        v_scale = nscale;
        v_off   = noff;
        dst += 16;
    }

    HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh0));
    HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh0));
    HVX_VectorPair p2 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh1));
    HVX_VectorPair p3 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh1));
    hmx_dq_q5_k_load_sh(src + 256, v_plane, 4, mask_h4, &sh0, &sh1);
    hmx_dq_staged_scale_off_store_8v(dst, v_scale, v_off, p0, p1, p2, p3);

    p0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh0));
    p1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh0));
    p2 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh1));
    p3 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh1));
    hmx_dq_staged_scale_off_store_8v(dst + 8, v_scale, v_off, p0, p1, p2, p3);
#endif
}

// Q6_K stores 6-bit weights and one fp16 scale per 16 k, see HTP_TENSOR_TILE_SIZE_Q6_K.
// Pre-dealing the 6 packed weight vectors by halfwords (Q6_Vh_vdeal_Vh) lets Q6_Wh_vunpack_Vb
// emit HMX tile order directly, eliminating all 8 pair Q6_W_vdeal_VVR(-4) per tile (1.05x-1.16x
// on v73/v81/v85); v79 keeps post-unpack vdeal(-4) where its permute/Vqf16 schedule is faster.
#if __HVX_ARCH__ != 79
static inline void hmx_dq_q6_k_load_half_predeal(
        HVX_Vector raw_ql0, HVX_Vector raw_ql1, HVX_Vector raw_qh,
        HVX_Vector mask_0f, HVX_Vector mask_30, HVX_Vector i32,
        HVX_Vector * q0, HVX_Vector * q1, HVX_Vector * q2, HVX_Vector * q3) {
    HVX_Vector ql0 = Q6_Vh_vdeal_Vh(raw_ql0);
    HVX_Vector ql1 = Q6_Vh_vdeal_Vh(raw_ql1);
    HVX_Vector qh  = Q6_Vh_vdeal_Vh(raw_qh);
    *q0 = unpack_q6_k_planes(ql0, qh, 0, mask_0f, mask_30, i32);
    *q1 = unpack_q6_k_planes(ql0, qh, 1, mask_0f, mask_30, i32);
    *q2 = unpack_q6_k_planes(ql1, qh, 2, mask_0f, mask_30, i32);
    *q3 = unpack_q6_k_planes(ql1, qh, 3, mask_0f, mask_30, i32);
}
#endif

static void dequantize_tiled_weight_to_fp16_task_q6_k(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector i32     = Q6_Vb_vsplat_R(32);
    const uint32_t   stride  = state->aligned_tile_size;
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) start_tile * HTP_MM_HMX_TILE_N_ELMS);

    const HVX_Vector * vptr = (const HVX_Vector *) src;
    HVX_VectorPair vp_sc    = Q6_W_vshuff_VVR(vptr[6], vptr[6], -2);
    HVX_Vector v_scale_k0   = Q6_V_lo_W(vp_sc);
    HVX_Vector v_scale_k16  = Q6_V_hi_W(vp_sc);

#if __HVX_ARCH__ != 79
    const HVX_Vector mask_30 = Q6_Vb_vsplat_R(0x30);
    HVX_Vector q0, q1, q2, q3;
    hmx_dq_q6_k_load_half_predeal(vptr[0], vptr[1], vptr[4], mask_0f, mask_30, i32, &q0, &q1, &q2, &q3);

    for (uint32_t t = start_tile; t + 1 < end_tile; ++t) {
        HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(q0);
        HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(q1);
        HVX_VectorPair p2 = Q6_Wh_vunpack_Vb(q2);
        HVX_VectorPair p3 = Q6_Wh_vunpack_Vb(q3);
        hmx_dq_q6_k_load_half_predeal(vptr[2], vptr[3], vptr[5], mask_0f, mask_30, i32, &q0, &q1, &q2, &q3);
        hmx_dq_staged_scale_store_8v(dst, v_scale_k0, p0, p1, p2, p3);

        p0 = Q6_Wh_vunpack_Vb(q0);
        p1 = Q6_Wh_vunpack_Vb(q1);
        p2 = Q6_Wh_vunpack_Vb(q2);
        p3 = Q6_Wh_vunpack_Vb(q3);
        src += stride;
        vptr = (const HVX_Vector *) src;
        HVX_VectorPair nvp = Q6_W_vshuff_VVR(vptr[6], vptr[6], -2);
        hmx_dq_q6_k_load_half_predeal(vptr[0], vptr[1], vptr[4], mask_0f, mask_30, i32, &q0, &q1, &q2, &q3);
        hmx_dq_staged_scale_store_8v(dst + 8, v_scale_k16, p0, p1, p2, p3);

        v_scale_k0  = Q6_V_lo_W(nvp);
        v_scale_k16 = Q6_V_hi_W(nvp);
        dst += 16;
    }

    HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(q0);
    HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(q1);
    HVX_VectorPair p2 = Q6_Wh_vunpack_Vb(q2);
    HVX_VectorPair p3 = Q6_Wh_vunpack_Vb(q3);
    hmx_dq_q6_k_load_half_predeal(vptr[2], vptr[3], vptr[5], mask_0f, mask_30, i32, &q0, &q1, &q2, &q3);
    hmx_dq_staged_scale_store_8v(dst, v_scale_k0, p0, p1, p2, p3);

    p0 = Q6_Wh_vunpack_Vb(q0);
    p1 = Q6_Wh_vunpack_Vb(q1);
    p2 = Q6_Wh_vunpack_Vb(q2);
    p3 = Q6_Wh_vunpack_Vb(q3);
    hmx_dq_staged_scale_store_8v(dst + 8, v_scale_k16, p0, p1, p2, p3);
#else
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector q0 = unpack_q6_k_group(vptr, 0, mask_0f, mask_03, i32);
    HVX_Vector q1 = unpack_q6_k_group(vptr, 1, mask_0f, mask_03, i32);
    HVX_Vector q2 = unpack_q6_k_group(vptr, 2, mask_0f, mask_03, i32);
    HVX_Vector q3 = unpack_q6_k_group(vptr, 3, mask_0f, mask_03, i32);

    for (uint32_t t = start_tile; t + 1 < end_tile; ++t) {
        HVX_VectorPair u0 = Q6_Wh_vunpack_Vb(q0);
        HVX_VectorPair u1 = Q6_Wh_vunpack_Vb(q1);
        HVX_VectorPair u2 = Q6_Wh_vunpack_Vb(q2);
        HVX_VectorPair u3 = Q6_Wh_vunpack_Vb(q3);
        HVX_VectorPair p0 = Q6_W_vdeal_VVR(Q6_V_hi_W(u0), Q6_V_lo_W(u0), -4);
        HVX_VectorPair p1 = Q6_W_vdeal_VVR(Q6_V_hi_W(u1), Q6_V_lo_W(u1), -4);
        HVX_VectorPair p2 = Q6_W_vdeal_VVR(Q6_V_hi_W(u2), Q6_V_lo_W(u2), -4);
        HVX_VectorPair p3 = Q6_W_vdeal_VVR(Q6_V_hi_W(u3), Q6_V_lo_W(u3), -4);
        q0 = unpack_q6_k_group(vptr, 4, mask_0f, mask_03, i32);
        q1 = unpack_q6_k_group(vptr, 5, mask_0f, mask_03, i32);
        q2 = unpack_q6_k_group(vptr, 6, mask_0f, mask_03, i32);
        q3 = unpack_q6_k_group(vptr, 7, mask_0f, mask_03, i32);
        hmx_dq_staged_scale_store_8v(dst, v_scale_k0, p0, p1, p2, p3);

        u0 = Q6_Wh_vunpack_Vb(q0);
        u1 = Q6_Wh_vunpack_Vb(q1);
        u2 = Q6_Wh_vunpack_Vb(q2);
        u3 = Q6_Wh_vunpack_Vb(q3);
        p0 = Q6_W_vdeal_VVR(Q6_V_hi_W(u0), Q6_V_lo_W(u0), -4);
        p1 = Q6_W_vdeal_VVR(Q6_V_hi_W(u1), Q6_V_lo_W(u1), -4);
        p2 = Q6_W_vdeal_VVR(Q6_V_hi_W(u2), Q6_V_lo_W(u2), -4);
        p3 = Q6_W_vdeal_VVR(Q6_V_hi_W(u3), Q6_V_lo_W(u3), -4);
        src += stride;
        vptr = (const HVX_Vector *) src;
        HVX_VectorPair nvp = Q6_W_vshuff_VVR(vptr[6], vptr[6], -2);
        q0 = unpack_q6_k_group(vptr, 0, mask_0f, mask_03, i32);
        q1 = unpack_q6_k_group(vptr, 1, mask_0f, mask_03, i32);
        q2 = unpack_q6_k_group(vptr, 2, mask_0f, mask_03, i32);
        q3 = unpack_q6_k_group(vptr, 3, mask_0f, mask_03, i32);
        hmx_dq_staged_scale_store_8v(dst + 8, v_scale_k16, p0, p1, p2, p3);

        v_scale_k0  = Q6_V_lo_W(nvp);
        v_scale_k16 = Q6_V_hi_W(nvp);
        dst += 16;
    }

    HVX_VectorPair u0 = Q6_Wh_vunpack_Vb(q0);
    HVX_VectorPair u1 = Q6_Wh_vunpack_Vb(q1);
    HVX_VectorPair u2 = Q6_Wh_vunpack_Vb(q2);
    HVX_VectorPair u3 = Q6_Wh_vunpack_Vb(q3);
    HVX_VectorPair p0 = Q6_W_vdeal_VVR(Q6_V_hi_W(u0), Q6_V_lo_W(u0), -4);
    HVX_VectorPair p1 = Q6_W_vdeal_VVR(Q6_V_hi_W(u1), Q6_V_lo_W(u1), -4);
    HVX_VectorPair p2 = Q6_W_vdeal_VVR(Q6_V_hi_W(u2), Q6_V_lo_W(u2), -4);
    HVX_VectorPair p3 = Q6_W_vdeal_VVR(Q6_V_hi_W(u3), Q6_V_lo_W(u3), -4);
    q0 = unpack_q6_k_group(vptr, 4, mask_0f, mask_03, i32);
    q1 = unpack_q6_k_group(vptr, 5, mask_0f, mask_03, i32);
    q2 = unpack_q6_k_group(vptr, 6, mask_0f, mask_03, i32);
    q3 = unpack_q6_k_group(vptr, 7, mask_0f, mask_03, i32);
    hmx_dq_staged_scale_store_8v(dst, v_scale_k0, p0, p1, p2, p3);

    u0 = Q6_Wh_vunpack_Vb(q0);
    u1 = Q6_Wh_vunpack_Vb(q1);
    u2 = Q6_Wh_vunpack_Vb(q2);
    u3 = Q6_Wh_vunpack_Vb(q3);
    p0 = Q6_W_vdeal_VVR(Q6_V_hi_W(u0), Q6_V_lo_W(u0), -4);
    p1 = Q6_W_vdeal_VVR(Q6_V_hi_W(u1), Q6_V_lo_W(u1), -4);
    p2 = Q6_W_vdeal_VVR(Q6_V_hi_W(u2), Q6_V_lo_W(u2), -4);
    p3 = Q6_W_vdeal_VVR(Q6_V_hi_W(u3), Q6_V_lo_W(u3), -4);
    hmx_dq_staged_scale_store_8v(dst + 8, v_scale_k16, p0, p1, p2, p3);
#endif
}

// Q3_K has two per-row fp16 scales in each K32 tile.
static inline void dequantize_q3_k_tile_fp16(__fp16 * dst, HVX_Vector v_q0, HVX_Vector v_q1,
                                           HVX_Vector v_neg, HVX_Vector v_sc, HVX_Vector mask_03,
                                           HVX_Vector vlut_cvt) {
    const HVX_VectorPair vp_sc       = Q6_W_vshuff_VVR(v_sc, v_sc, -2);
    const HVX_Vector     v_scale_k0  = Q6_V_lo_W(vp_sc);
    const HVX_Vector     v_scale_k16 = Q6_V_hi_W(vp_sc);
    HVX_Vector * restrict dst_v      = (HVX_Vector *) dst;

    const HVX_Vector v_neg_p = hmx_dq_preperm_b(v_neg);
    HVX_Vector i0, i1, i2, i3;
    hmx_dq_q3_k_prep_4g(hmx_dq_preperm_b(v_q0), 0, v_neg_p, mask_03, &i0, &i1, &i2, &i3);
    hmx_dq_fp16_scale_store_4v(dst_v + 0, v_scale_k0,
            Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0), Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0));
    hmx_dq_fp16_scale_store_4v(dst_v + 4, v_scale_k0,
            Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0), Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0));

    hmx_dq_q3_k_prep_4g(hmx_dq_preperm_b(v_q1), 4, v_neg_p, mask_03, &i0, &i1, &i2, &i3);
    hmx_dq_fp16_scale_store_4v(dst_v + 8, v_scale_k16,
            Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0), Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0));
    hmx_dq_fp16_scale_store_4v(dst_v + 12, v_scale_k16,
            Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0), Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0));
}

static void dequantize_tiled_weight_to_fp16_task_q3_k(
        const tiled_dequantize_state_t * restrict state, uint32_t start_tile, uint32_t end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    const HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(q3_k_to_fp16_lut);
    const uint32_t   stride   = state->aligned_tile_size;
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) start_tile * HTP_MM_HMX_TILE_N_ELMS);

    const HVX_Vector * vptr = (const HVX_Vector *) src;
    HVX_VectorPair vp_sc    = Q6_W_vshuff_VVR(vptr[3], vptr[3], -2);
    HVX_Vector sc0          = Q6_V_lo_W(vp_sc);
    HVX_Vector sc1          = Q6_V_hi_W(vp_sc);
    HVX_Vector v_q1         = hmx_dq_preperm_b(vptr[1]);
    HVX_Vector v_neg        = hmx_dq_preperm_b(vptr[2]);
#if __HVX_ARCH__ < 79
    HVX_Vector i0, i1, i2, i3;
    hmx_dq_q3_k_prep_4g(hmx_dq_preperm_b(vptr[0]), 0, v_neg, mask_03, &i0, &i1, &i2, &i3);

    for (uint32_t t = start_tile; t + 1 < end_tile; ++t) {
        HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0);
        HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0);
        HVX_VectorPair p2 = Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0);
        HVX_VectorPair p3 = Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0);
        hmx_dq_q3_k_prep_4g(v_q1, 4, v_neg, mask_03, &i0, &i1, &i2, &i3);
        hmx_dq_fp16_scale_store_8v(dst, sc0, p0, p1, p2, p3);

        p0 = Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0);
        p1 = Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0);
        p2 = Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0);
        p3 = Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0);
        src += stride;
        vptr  = (const HVX_Vector *) src;
        HVX_VectorPair nvp = Q6_W_vshuff_VVR(vptr[3], vptr[3], -2);
        v_q1  = hmx_dq_preperm_b(vptr[1]);
        v_neg = hmx_dq_preperm_b(vptr[2]);
        hmx_dq_q3_k_prep_4g(hmx_dq_preperm_b(vptr[0]), 0, v_neg, mask_03, &i0, &i1, &i2, &i3);
        hmx_dq_fp16_scale_store_8v(dst + 8, sc1, p0, p1, p2, p3);

        sc0 = Q6_V_lo_W(nvp);
        sc1 = Q6_V_hi_W(nvp);
        dst += 16;
    }

    HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0);
    HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0);
    HVX_VectorPair p2 = Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0);
    HVX_VectorPair p3 = Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0);
    hmx_dq_q3_k_prep_4g(v_q1, 4, v_neg, mask_03, &i0, &i1, &i2, &i3);
    hmx_dq_fp16_scale_store_8v(dst, sc0, p0, p1, p2, p3);

    p0 = Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0);
    p1 = Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0);
    p2 = Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0);
    p3 = Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0);
    hmx_dq_fp16_scale_store_8v(dst + 8, sc1, p0, p1, p2, p3);
#else
    HVX_VectorPair p0, p1, p2, p3;
    hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[0]), 0, v_neg, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);

    for (uint32_t t = start_tile; t + 1 < end_tile; ++t) {
        HVX_VectorPair q0, q1, q2, q3;
        hmx_dq_q3_k_unpack_perm_4g(v_q1, 4, v_neg, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_fp16_scale_store_8v(dst, sc0, p0, p1, p2, p3);

        src += stride;
        vptr  = (const HVX_Vector *) src;
        HVX_VectorPair nvp = Q6_W_vshuff_VVR(vptr[3], vptr[3], -2);
        v_q1  = hmx_dq_preperm_b(vptr[1]);
        v_neg = hmx_dq_preperm_b(vptr[2]);
        hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[0]), 0, v_neg, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_fp16_scale_store_8v(dst + 8, sc1, q0, q1, q2, q3);

        sc0 = Q6_V_lo_W(nvp);
        sc1 = Q6_V_hi_W(nvp);
        dst += 16;
    }

    HVX_VectorPair q0, q1, q2, q3;
    hmx_dq_q3_k_unpack_perm_4g(v_q1, 4, v_neg, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_fp16_scale_store_8v(dst, sc0, p0, p1, p2, p3);
    hmx_dq_fp16_scale_store_8v(dst + 8, sc1, q0, q1, q2, q3);
#endif
}

// Unpack all 8 tiles' FP16 scales for a Q3_K_COMPACT group into sc_out[0..7] (caller stages in
// dst[120..127] in VTCM, overwritten only at tile 7 epilogue after sc_out[7] is loaded).
// Uses 4 compile-time-constant pairs (zero branches, zero vror(64), mask_30 shifts, Vhf_vmpy on v81+).
static inline void hmx_dq_q3_k_compact_store_scale_pair(
        HVX_Vector * restrict sc_out, int p,
        HVX_Vector v_low, HVX_Vector v_high, HVX_Vector v_d,
        HVX_Vector mask_0f, HVX_Vector mask_30, HVX_Vector i32) {
    const HVX_Vector vl = Q6_V_vand_VV((p & 2) ? Q6_Vub_vlsr_VubR(v_low, 4) : v_low, mask_0f);
    HVX_Vector vh;
    switch (p) {
        case 0:  vh = Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_high, 4), mask_30); break;
        case 1:  vh = Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_high, 2), mask_30); break;
        case 2:  vh = Q6_V_vand_VV(v_high, mask_30);                    break;
        default: vh = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_high, 2), mask_30); break;
    }
    const HVX_Vector vs      = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(vl, vh), i32);
    const HVX_VectorPair vsh = Q6_Wh_vunpack_Vb(vs);
#if __HVX_ARCH__ >= 81
    sc_out[2 * p + 0] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vsh)), v_d);
    sc_out[2 * p + 1] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vsh)), v_d);
#else
    sc_out[2 * p + 0] = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vsh)), v_d));
    sc_out[2 * p + 1] = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vsh)), v_d));
#endif
}

static __attribute__((noinline)) void hmx_dq_q3_k_compact_unpack_8_scales(
        HVX_Vector * restrict sc_out, const uint8_t * restrict group) {
    const HVX_VectorPred first_half = Q6_Q_vsetq_R(64);
    HVX_Vector v_d, v_low0, v_low1, v_high;

    if (((uintptr_t) group & 127u) == 0u) {
        // group + 3072 is 128B-aligned; sp[0..2] cover [3072..3455] strictly inside the 3520B group,
        // while v_high at [3392..3519] uses hvx_vmemu to avoid reading past group + 3520.
        const HVX_Vector * sp = (const HVX_Vector *) (group + HTP_Q3K_COMPACT_QUANTS_BYTES);
        const HVX_Vector s0 = sp[0], s1 = sp[1], s2 = sp[2];
        v_d    = Q6_V_vmux_QVV(first_half, s0, Q6_V_vror_VR(s0, 64));
        v_low0 = Q6_V_valign_VVR(s1, s0, 64);
        v_low1 = Q6_V_valign_VVR(s2, s1, 64);
        v_high = hvx_vmemu(group + HTP_Q3K_COMPACT_SCALES_OFFSET + 256);
    } else if (((uintptr_t) group & 127u) == 64u) {
        // group + 3136 is 128B-aligned; v_d occupies the upper 64B of sp[-1]
        const HVX_Vector * sp = (const HVX_Vector *) (group + HTP_Q3K_COMPACT_SCALES_OFFSET);
        const HVX_Vector v_base = sp[-1];
        v_d    = Q6_V_vmux_QVV(first_half, Q6_V_vror_VR(v_base, 64), v_base);
        v_low0 = sp[0];
        v_low1 = sp[1];
        v_high = sp[2];
    } else {
        q3_k_compact_load_scales(group, first_half, &v_d, &v_low0, &v_low1, &v_high);
    }

    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mask_30 = Q6_Vb_vsplat_R(0x30);
    const HVX_Vector i32     = Q6_Vb_vsplat_R(32);

    hmx_dq_q3_k_compact_store_scale_pair(sc_out, 0, v_low0, v_high, v_d, mask_0f, mask_30, i32);
    hmx_dq_q3_k_compact_store_scale_pair(sc_out, 1, v_low1, v_high, v_d, mask_0f, mask_30, i32);
    hmx_dq_q3_k_compact_store_scale_pair(sc_out, 2, v_low0, v_high, v_d, mask_0f, mask_30, i32);
    hmx_dq_q3_k_compact_store_scale_pair(sc_out, 3, v_low1, v_high, v_d, mask_0f, mask_30, i32);
}

static __attribute__((noinline)) void dequantize_q3_k_compact_group_aligned(
        HVX_Vector * dst, const HVX_Vector * restrict vp) {
    const HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(q3_k_to_fp16_lut);
    const HVX_Vector * sc_buf = dst + 120;

    HVX_Vector v_D = sc_buf[0];
    HVX_VectorPair vp_sc = Q6_W_vshuff_VVR(v_D, v_D, -2);
    HVX_Vector sc0 = Q6_V_lo_W(vp_sc);
    HVX_Vector sc1 = Q6_V_hi_W(vp_sc);
    HVX_Vector v_q1  = hmx_dq_preperm_b(vp[1]);
    HVX_Vector v_neg = hmx_dq_preperm_b(vp[2]);

#if __HVX_ARCH__ < 79
    HVX_Vector i0, i1, i2, i3;
    hmx_dq_q3_k_prep_4g(hmx_dq_preperm_b(vp[0]), 0, v_neg, mask_03, &i0, &i1, &i2, &i3);

    for (int kt = 0; kt < 7; ++kt) {
        HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0);
        HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0);
        HVX_VectorPair p2 = Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0);
        HVX_VectorPair p3 = Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0);
        hmx_dq_q3_k_prep_4g(v_q1, 4, v_neg, mask_03, &i0, &i1, &i2, &i3);
        hmx_dq_fp16_scale_store_8v(dst, sc0, p0, p1, p2, p3);

        p0 = Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0);
        p1 = Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0);
        p2 = Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0);
        p3 = Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0);
        vp += 3;
        HVX_Vector nv_D    = sc_buf[kt + 1];
        HVX_VectorPair nvp = Q6_W_vshuff_VVR(nv_D, nv_D, -2);
        v_q1  = hmx_dq_preperm_b(vp[1]);
        v_neg = hmx_dq_preperm_b(vp[2]);
        hmx_dq_q3_k_prep_4g(hmx_dq_preperm_b(vp[0]), 0, v_neg, mask_03, &i0, &i1, &i2, &i3);
        hmx_dq_fp16_scale_store_8v(dst + 8, sc1, p0, p1, p2, p3);

        sc0 = Q6_V_lo_W(nvp);
        sc1 = Q6_V_hi_W(nvp);
        dst += 16;
    }

    HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0);
    HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0);
    HVX_VectorPair p2 = Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0);
    HVX_VectorPair p3 = Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0);
    hmx_dq_q3_k_prep_4g(v_q1, 4, v_neg, mask_03, &i0, &i1, &i2, &i3);
    hmx_dq_fp16_scale_store_8v(dst, sc0, p0, p1, p2, p3);

    p0 = Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0);
    p1 = Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0);
    p2 = Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0);
    p3 = Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0);
    hmx_dq_fp16_scale_store_8v(dst + 8, sc1, p0, p1, p2, p3);
#else
    HVX_VectorPair p0, p1, p2, p3;
    hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vp[0]), 0, v_neg, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);

    for (int kt = 0; kt < 7; ++kt) {
        HVX_VectorPair q0, q1, q2, q3;
        hmx_dq_q3_k_unpack_perm_4g(v_q1, 4, v_neg, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_fp16_scale_store_8v(dst, sc0, p0, p1, p2, p3);

        vp += 3;
        HVX_Vector nv_D    = sc_buf[kt + 1];
        HVX_VectorPair nvp = Q6_W_vshuff_VVR(nv_D, nv_D, -2);
        v_q1  = hmx_dq_preperm_b(vp[1]);
        v_neg = hmx_dq_preperm_b(vp[2]);
        hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vp[0]), 0, v_neg, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_fp16_scale_store_8v(dst + 8, sc1, q0, q1, q2, q3);

        sc0 = Q6_V_lo_W(nvp);
        sc1 = Q6_V_hi_W(nvp);
        dst += 16;
    }

    HVX_VectorPair q0, q1, q2, q3;
    hmx_dq_q3_k_unpack_perm_4g(v_q1, 4, v_neg, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_fp16_scale_store_8v(dst, sc0, p0, p1, p2, p3);
    hmx_dq_fp16_scale_store_8v(dst + 8, sc1, q0, q1, q2, q3);
#endif
}

static __attribute__((noinline)) void dequantize_q3_k_compact_group_off64(
        HVX_Vector * dst, const HVX_Vector * restrict vp) {
    const HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(q3_k_to_fp16_lut);
    const HVX_Vector * sc_buf = dst + 120;

    HVX_Vector w0 = vp[0], w1 = vp[1], w2 = vp[2], w3 = vp[3];
    HVX_Vector v_q0  = hmx_dq_preperm_b(Q6_V_valign_VVR(w1, w0, 64));
    HVX_Vector v_q1  = hmx_dq_preperm_b(Q6_V_valign_VVR(w2, w1, 64));
    HVX_Vector v_neg = hmx_dq_preperm_b(Q6_V_valign_VVR(w3, w2, 64));
    HVX_Vector prev  = w3;

    HVX_Vector v_D = sc_buf[0];
    HVX_VectorPair vp_sc = Q6_W_vshuff_VVR(v_D, v_D, -2);
    HVX_Vector sc0 = Q6_V_lo_W(vp_sc);
    HVX_Vector sc1 = Q6_V_hi_W(vp_sc);

#if __HVX_ARCH__ < 79
    HVX_Vector i0, i1, i2, i3;
    hmx_dq_q3_k_prep_4g(v_q0, 0, v_neg, mask_03, &i0, &i1, &i2, &i3);

    for (int kt = 0; kt < 7; ++kt) {
        HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0);
        HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0);
        HVX_VectorPair p2 = Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0);
        HVX_VectorPair p3 = Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0);
        hmx_dq_q3_k_prep_4g(v_q1, 4, v_neg, mask_03, &i0, &i1, &i2, &i3);
        hmx_dq_fp16_scale_store_8v(dst, sc0, p0, p1, p2, p3);

        p0 = Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0);
        p1 = Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0);
        p2 = Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0);
        p3 = Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0);
        vp += 3;
        w1 = vp[1]; w2 = vp[2]; w3 = vp[3];
        v_q0  = hmx_dq_preperm_b(Q6_V_valign_VVR(w1, prev, 64));
        v_q1  = hmx_dq_preperm_b(Q6_V_valign_VVR(w2, w1,   64));
        v_neg = hmx_dq_preperm_b(Q6_V_valign_VVR(w3, w2,   64));
        prev  = w3;
        HVX_Vector nv_D    = sc_buf[kt + 1];
        HVX_VectorPair nvp = Q6_W_vshuff_VVR(nv_D, nv_D, -2);
        hmx_dq_q3_k_prep_4g(v_q0, 0, v_neg, mask_03, &i0, &i1, &i2, &i3);
        hmx_dq_fp16_scale_store_8v(dst + 8, sc1, p0, p1, p2, p3);

        sc0 = Q6_V_lo_W(nvp);
        sc1 = Q6_V_hi_W(nvp);
        dst += 16;
    }

    HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0);
    HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0);
    HVX_VectorPair p2 = Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0);
    HVX_VectorPair p3 = Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0);
    hmx_dq_q3_k_prep_4g(v_q1, 4, v_neg, mask_03, &i0, &i1, &i2, &i3);
    hmx_dq_fp16_scale_store_8v(dst, sc0, p0, p1, p2, p3);

    p0 = Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0);
    p1 = Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0);
    p2 = Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0);
    p3 = Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0);
    hmx_dq_fp16_scale_store_8v(dst + 8, sc1, p0, p1, p2, p3);
#else
    HVX_VectorPair p0, p1, p2, p3;
    hmx_dq_q3_k_unpack_perm_4g(v_q0, 0, v_neg, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);

    for (int kt = 0; kt < 7; ++kt) {
        HVX_VectorPair q0, q1, q2, q3;
        hmx_dq_q3_k_unpack_perm_4g(v_q1, 4, v_neg, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_fp16_scale_store_8v(dst, sc0, p0, p1, p2, p3);

        vp += 3;
        w1 = vp[1]; w2 = vp[2]; w3 = vp[3];
        v_q0  = hmx_dq_preperm_b(Q6_V_valign_VVR(w1, prev, 64));
        v_q1  = hmx_dq_preperm_b(Q6_V_valign_VVR(w2, w1,   64));
        v_neg = hmx_dq_preperm_b(Q6_V_valign_VVR(w3, w2,   64));
        prev  = w3;
        HVX_Vector nv_D    = sc_buf[kt + 1];
        HVX_VectorPair nvp = Q6_W_vshuff_VVR(nv_D, nv_D, -2);
        hmx_dq_q3_k_unpack_perm_4g(v_q0, 0, v_neg, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_fp16_scale_store_8v(dst + 8, sc1, q0, q1, q2, q3);

        sc0 = Q6_V_lo_W(nvp);
        sc1 = Q6_V_hi_W(nvp);
        dst += 16;
    }

    HVX_VectorPair q0, q1, q2, q3;
    hmx_dq_q3_k_unpack_perm_4g(v_q1, 4, v_neg, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_fp16_scale_store_8v(dst, sc0, p0, p1, p2, p3);
    hmx_dq_fp16_scale_store_8v(dst + 8, sc1, q0, q1, q2, q3);
#endif
}

static __attribute__((noinline)) void dequantize_q3_k_compact_group_unaligned(
        HVX_Vector * dst, const uint8_t * restrict group) {
    const HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(q3_k_to_fp16_lut);
    const uint32_t tile_bytes = HTP_Q3K_COMPACT_QUANTS_BYTES / 8u;
    const HVX_Vector * sc_buf = dst + 120;

    for (int kt = 0; kt < 8; ++kt) {
        const uint8_t * tile = group + kt * tile_bytes;
        const HVX_Vector v_D = sc_buf[kt];
        dequantize_q3_k_tile_fp16((__fp16 *) (dst + kt * 16),
                                  hvx_vmemu(tile), hvx_vmemu(tile + 128), hvx_vmemu(tile + 256),
                                  v_D, mask_03, vlut_cvt);
    }
}

static void dequantize_compact_q3_k_to_fp16_task(
        const tiled_dequantize_state_t * restrict state, uint32_t start_group, uint32_t end_group) {
    if (start_group >= end_group) {
        return;
    }

    const size_t slab_bytes = state->row_stride * HTP_MM_HMX_TILE_N_COLS;

    for (uint32_t i = start_group; i < end_group; ++i) {
        const uint32_t  first_tile    = i * 8;
        const uint32_t  slab          = fastdiv(first_tile, &state->n_k_tiles_div);
        const uint32_t  group_in_slab = (first_tile - slab * state->n_k_tiles) / 8;
        const uint8_t * group         = state->src + slab * slab_bytes + group_in_slab * HTP_Q3K_COMPACT_GROUP_BYTES;
        HVX_Vector * dst              = (HVX_Vector *) (state->dst + (size_t) first_tile * HTP_MM_HMX_TILE_N_ELMS);

        hmx_dq_q3_k_compact_unpack_8_scales(dst + 120, group);

        if (((uintptr_t) group & 127u) == 0u) {
            dequantize_q3_k_compact_group_aligned(dst, (const HVX_Vector *) group);
        } else if (group_in_slab > 0u && ((uintptr_t) group & 127u) == 64u) {
            dequantize_q3_k_compact_group_off64(dst, (const HVX_Vector *) (group - 64));
        } else {
            dequantize_q3_k_compact_group_unaligned(dst, group);
        }
    }
}

// Q2_K stores 2-bit weights, the ggml scale bytes and d / -dmin per super-block, see HTP_TENSOR_TILE_SIZE_Q2_K.
// Pre-permuting each raw 128B vector once via vdeal(-2)/vshuff(-1) lets vlut16 unpack each 2-bit plane
// directly to FP16 {0,1,2,3} in final HMX tile order so vmpy (slot 2/3) and vadd/cvt (slot 0/1) run in parallel.
static __attribute__((noinline)) HVX_VectorPair dequantize_q2_k_load_dmin(
        const uint8_t * restrict sb) {
    HVX_Vector v_d, v_dm;
    q2_k_load_dmin(sb, &v_d, &v_dm);
    return Q6_W_vcombine_VV(v_dm, v_d);
}

static inline void hmx_dq_q2_k_unpack_4g(
        HVX_Vector vs, HVX_Vector mask_03, HVX_Vector vlut_cvt,
        HVX_VectorPair * fp0, HVX_VectorPair * fp1, HVX_VectorPair * fp2, HVX_VectorPair * fp3) {
    const HVX_Vector q0 = Q6_V_vand_VV(vs, mask_03);
    const HVX_Vector q1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vs, 2), mask_03);
    const HVX_Vector q2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vs, 4), mask_03);
    const HVX_Vector q3 = Q6_Vub_vlsr_VubR(vs, 6);

    *fp0 = Q6_Wh_vlut16_VbVhR(q0, vlut_cvt, 0);
    *fp1 = Q6_Wh_vlut16_VbVhR(q1, vlut_cvt, 0);
    *fp2 = Q6_Wh_vlut16_VbVhR(q2, vlut_cvt, 0);
    *fp3 = Q6_Wh_vlut16_VbVhR(q3, vlut_cvt, 0);
}

static __attribute__((noinline)) void dequantize_q2_k_sb_tiles(
        __fp16 * restrict dst_ptr,
        const uint8_t * restrict tile,
        uint32_t aligned_tile_size,
        uint32_t n_tiles,
        HVX_Vector v_d,
        HVX_Vector v_dm) {
    if (n_tiles == 0u) {
        return;
    }

    const HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(q3_k_to_fp16_lut); // entries 0..3 are 0.0h, 1.0h, 2.0h, 3.0h
    HVX_Vector * restrict dst_v = (HVX_Vector *) dst_ptr;

    const HVX_Vector * vptr = (const HVX_Vector *) tile;
    HVX_Vector v_sc, v_m;
    q2_k_unpack_scales(tile, v_d, v_dm, &v_sc, &v_m);
    const HVX_VectorPair vp_scale  = Q6_W_vshuff_VVR(v_sc, v_sc, -2);
    const HVX_VectorPair vp_offset = Q6_W_vshuff_VVR(v_m,  v_m,  -2);
    HVX_Vector v_sc0 = Q6_V_lo_W(vp_scale);
    HVX_Vector v_sc1 = Q6_V_hi_W(vp_scale);
    HVX_Vector v_of0 = Q6_V_lo_W(vp_offset);
    HVX_Vector v_of1 = Q6_V_hi_W(vp_offset);

    HVX_Vector vs0 = Q6_Vb_vshuff_Vb(Q6_Vh_vdeal_Vh(vptr[0]));
    HVX_Vector vs1 = Q6_Vb_vshuff_Vb(Q6_Vh_vdeal_Vh(vptr[1]));
    HVX_VectorPair p0, p1, p2, p3;
    hmx_dq_q2_k_unpack_4g(vs0, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);

    for (uint32_t i = 0; i + 1u < n_tiles; ++i) {
        HVX_VectorPair q0, q1, q2, q3;
        hmx_dq_q2_k_unpack_4g(vs1, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_staged_vhf_scale_off_store_8v(dst_v, v_sc0, v_of0, p0, p1, p2, p3);

        tile += aligned_tile_size;
        vptr  = (const HVX_Vector *) tile;
        HVX_Vector n_sc, n_m;
        q2_k_unpack_scales(tile, v_d, v_dm, &n_sc, &n_m);
        const HVX_VectorPair nvp_sc = Q6_W_vshuff_VVR(n_sc, n_sc, -2);
        const HVX_VectorPair nvp_of = Q6_W_vshuff_VVR(n_m,  n_m,  -2);
        vs0 = Q6_Vb_vshuff_Vb(Q6_Vh_vdeal_Vh(vptr[0]));
        vs1 = Q6_Vb_vshuff_Vb(Q6_Vh_vdeal_Vh(vptr[1]));
        hmx_dq_q2_k_unpack_4g(vs0, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_staged_vhf_scale_off_store_8v(dst_v + 8, v_sc1, v_of1, q0, q1, q2, q3);

        v_sc0 = Q6_V_lo_W(nvp_sc);
        v_sc1 = Q6_V_hi_W(nvp_sc);
        v_of0 = Q6_V_lo_W(nvp_of);
        v_of1 = Q6_V_hi_W(nvp_of);
        dst_v += 16;
    }

    HVX_VectorPair q0, q1, q2, q3;
    hmx_dq_q2_k_unpack_4g(vs1, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_staged_vhf_scale_off_store_8v(dst_v,     v_sc0, v_of0, p0, p1, p2, p3);
    hmx_dq_staged_vhf_scale_off_store_8v(dst_v + 8, v_sc1, v_of1, q0, q1, q2, q3);
}

static void dequantize_tiled_weight_to_fp16_task_q2_k(
        const tiled_dequantize_state_t *state,
        uint32_t start_tile, uint32_t end_tile) {
    const uint32_t aligned_tile_size = state->aligned_tile_size;
    assert(aligned_tile_size == 384u);
    uint32_t t = start_tile;

    // rows hold all k tiles and n_k_tiles is a multiple of 8, so t & 7 is the tile within its super-block
    while (t < end_tile) {
        const uint32_t sb_base = t & ~7u;
        const uint32_t sb_end  = ((sb_base + 8u) < end_tile) ? (sb_base + 8u) : end_tile;

        const HVX_VectorPair vp_dd = dequantize_q2_k_load_dmin(state->src + sb_base * aligned_tile_size);

        dequantize_q2_k_sb_tiles(
            state->dst + t * HTP_MM_HMX_TILE_N_ELMS,
            state->src + t * aligned_tile_size,
            aligned_tile_size,
            sb_end - t,
            Q6_V_lo_W(vp_dd), Q6_V_hi_W(vp_dd));
        t = sb_end;
    }
}

// IQ3_XXS HMX FP16 dequantizer: decodes 4-chain vlut32 codes directly into [c0, c2, c1, c3] order
// (shuff_mode = -1) with matching Q6_Q_vand_VR masks (0x08020401 / 0x80204010) so vlut16 emits HMX tile order directly.
static inline void hmx_dq_iq3_xxs_half_vlut(
        HVX_Vector v_qs, HVX_Vector v_signs32, int half,
        const HVX_Vector * restrict lut, const HVX_Vector * restrict vlut_fp16_ptr,
        HVX_VectorPair * p0, HVX_VectorPair * p1, HVX_VectorPair * p2, HVX_VectorPair * p3) {
    HVX_Vector c0, c1, c2, c3, sb01, sb23;
    iq3_xxs_decode_4g_codes(v_qs, lut, -1, &c0, &c1, &c2, &c3);
    iq3_xxs_broadcast_sign_pair(v_signs32, half, &sb01, &sb23);
    const HVX_Vector vlut_fp16 = *vlut_fp16_ptr;
    *p0 = Q6_Wh_vlut16_VbVhR(Q6_V_vandor_VQR(c0, Q6_Q_vand_VR(sb01, 0x08020401u), 0x08080808), vlut_fp16, 0);
    *p1 = Q6_Wh_vlut16_VbVhR(Q6_V_vandor_VQR(c1, Q6_Q_vand_VR(sb01, 0x80204010u), 0x08080808), vlut_fp16, 0);
    *p2 = Q6_Wh_vlut16_VbVhR(Q6_V_vandor_VQR(c2, Q6_Q_vand_VR(sb23, 0x08020401u), 0x08080808), vlut_fp16, 0);
    *p3 = Q6_Wh_vlut16_VbVhR(Q6_V_vandor_VQR(c3, Q6_Q_vand_VR(sb23, 0x80204010u), 0x08080808), vlut_fp16, 0);
}

static __attribute__((noinline)) void dequantize_iq3_xxs_sb_tiles(
        __fp16 * restrict dst_ptr,
        const uint8_t * restrict tile,
        uint32_t aligned_tile_size,
        uint32_t n_tiles,
        HVX_Vector v_d_half_f32) {
    if (n_tiles == 0u) {
        return;
    }

    const HVX_Vector * restrict lut       = (const HVX_Vector *) iq3_xxs_vlut_tbl;
    const HVX_Vector * restrict vlut_fp16 = (const HVX_Vector *) iq3_xxs_to_fp16_lut;
    HVX_Vector * restrict dst_v           = (HVX_Vector *) dst_ptr;

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t i = 0; i < n_tiles; ++i, tile += aligned_tile_size, dst_v += 16) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) tile;
        const HVX_Vector v_aux     = vptr[2];
        const HVX_Vector v_signs32 = iq3_xxs_expand_signs32(v_aux);

        const HVX_Vector v_ls     = Q6_V_vor_VV(iq3_xxs_tile_ls2(v_aux), Q6_V_vsplat_R(1));
        const HVX_Vector v_db_f32 = hvx_vec_mul_f32_f32(v_d_half_f32, Q6_Vsf_equals_Vw(v_ls));
        const HVX_Vector v_sc_hf  = hvx_vec_f32_to_f16(v_db_f32, v_db_f32);
        const HVX_Vector v_scale  = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc_hf, v_sc_hf, -2));

        HVX_VectorPair p0, p1, p2, p3;
        hmx_dq_iq3_xxs_half_vlut(vptr[0], v_signs32, 0, lut, vlut_fp16, &p0, &p1, &p2, &p3);
        hmx_dq_staged_fp16_scale_store_8v(dst_v, v_scale, p0, p1, p2, p3);

        hmx_dq_iq3_xxs_half_vlut(vptr[1], v_signs32, 1, lut, vlut_fp16, &p0, &p1, &p2, &p3);
        hmx_dq_staged_fp16_scale_store_8v(dst_v + 8, v_scale, p0, p1, p2, p3);
    }
}

static void dequantize_tiled_weight_to_fp16_task_iq3_xxs(
        const tiled_dequantize_state_t * state,
        uint32_t start_tile, uint32_t end_tile) {
    const uint32_t aligned_tile_size = state->aligned_tile_size;
    assert(aligned_tile_size == 512u);
    uint32_t t = start_tile;

    // rows hold all k tiles and n_k_tiles is a multiple of 8 (QK_K = 256), so t & 7 is the tile within its super-block.
    while (t < end_tile) {
        const uint32_t sb_base = t & ~7u;
        const uint32_t sb_end  = ((sb_base + 8u) < end_tile) ? (sb_base + 8u) : end_tile;

        const HVX_Vector v_d_half_f32 = hvx_vec_mul_f32_f32(
            iq3_xxs_load_d_f32(state->src + (size_t) sb_base * aligned_tile_size),
            hvx_vec_splat_f32(0.5f));

        dequantize_iq3_xxs_sb_tiles(
            state->dst + (size_t) t * HTP_MM_HMX_TILE_N_ELMS,
            state->src + (size_t) t * aligned_tile_size,
            aligned_tile_size,
            sb_end - t,
            v_d_half_f32);
        t = sb_end;
    }
}

// Q2_0 stores codes 0..3 (value code - 1) and one fp16 scale per row, see HTP_MM_WEIGHT_TILE_SIZE_Q2_0.
// One packed 64-k tile expands into two consecutive 32-k fp16 tiles.
static void dequantize_tiled_weight_to_fp16_task_q2_0(
        const tiled_dequantize_state_t *state,
        uint32_t start_tile, uint32_t end_tile) {

    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector i1      = Q6_Vb_vsplat_R(1);

    for (uint32_t t = start_tile; t < end_tile; t++) {
        const HVX_Vector * vptr = (const HVX_Vector *) (state->src + t * state->aligned_tile_size);
        __fp16 * dst_base = state->dst + 2 * t * HTP_MM_HMX_TILE_N_ELMS;

        HVX_Vector v_sc    = vptr[4];
        HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));

        for (int half = 0; half < 2; half++) {
            __fp16 * dst_ptr = dst_base + half * HTP_MM_HMX_TILE_N_ELMS;

            #pragma unroll
            for (int g = 0; g < 8; g++) {
                HVX_Vector     v_q  = Q6_Vb_vsub_VbVb(unpack_q3_k_low2(vptr + 2 * half, g, mask_03), i1);
                HVX_VectorPair vp16 = Q6_Wh_vunpack_Vb(v_q);
                HVX_VectorPair vp_k = Q6_W_vdeal_VVR(Q6_V_hi_W(vp16), Q6_V_lo_W(vp16), -4);

                hvx_vmem(dst_ptr + (2 * g + 0) * 64) =
                    Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k)), v_scale));
                hvx_vmem(dst_ptr + (2 * g + 1) * 64) =
                    Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k)), v_scale));
            }
        }
    }
}

static inline void hmx_dq_iq2_nl_unpack_perm_4g(
        HVX_Vector v_q_perm, HVX_Vector mask_03, HVX_Vector vlut_cvt,
        HVX_VectorPair * p0, HVX_VectorPair * p1, HVX_VectorPair * p2, HVX_VectorPair * p3) {
    *p0 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(v_q_perm, mask_03), vlut_cvt, 0);
    *p1 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_q_perm, 2), mask_03), vlut_cvt, 0);
    *p2 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_q_perm, 4), mask_03), vlut_cvt, 0);
    *p3 = Q6_Wh_vlut16_VbVhR(Q6_Vub_vlsr_VubR(v_q_perm, 6), vlut_cvt, 0);
}

// Software-pipelined IQ2_NL (640 B / 32x64 tile -> 2 x 32x32 FP16 HMX tiles) vlut16 dequantizer (0 spills).
static void dequantize_tiled_weight_to_fp16_task_iq2_nl(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    const HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(iq2_nl_to_fp16_lut);
    const uint32_t   stride   = state->aligned_tile_size;
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) start_tile * 2u * HTP_MM_HMX_TILE_N_ELMS);

    const HVX_Vector * vptr = (const HVX_Vector *) src;
    HVX_VectorPair vp_sc = Q6_W_vshuff_VVR(vptr[4], vptr[4], -2);
    HVX_Vector sc_lo = Q6_V_lo_W(vp_sc);
    HVX_Vector sc_hi = Q6_V_hi_W(vp_sc);
    HVX_VectorPair p0, p1, p2, p3, q0, q1, q2, q3;
    hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[0]), mask_03, vlut_cvt, &p0, &p1, &p2, &p3);

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t t = start_tile; t + 1u < end_tile; ++t) {
        hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[1]), mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_fp16_scale_store_8v(dst + 0, sc_lo, p0, p1, p2, p3);

        hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[2]), mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_fp16_scale_store_8v(dst + 8, sc_lo, q0, q1, q2, q3);

        hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[3]), mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_fp16_scale_store_8v(dst + 16, sc_hi, p0, p1, p2, p3);

        src += stride;
        vptr = (const HVX_Vector *) src;
        HVX_VectorPair nsc = Q6_W_vshuff_VVR(vptr[4], vptr[4], -2);
        hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[0]), mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_fp16_scale_store_8v(dst + 24, sc_hi, q0, q1, q2, q3);

        sc_lo = Q6_V_lo_W(nsc);
        sc_hi = Q6_V_hi_W(nsc);
        dst += 32;
    }

    hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[1]), mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_fp16_scale_store_8v(dst + 0, sc_lo, p0, p1, p2, p3);
    hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[2]), mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
    hmx_dq_fp16_scale_store_8v(dst + 8, sc_lo, q0, q1, q2, q3);
    hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[3]), mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_fp16_scale_store_8v(dst + 16, sc_hi, p0, p1, p2, p3);
    hmx_dq_fp16_scale_store_8v(dst + 24, sc_hi, q0, q1, q2, q3);
}

// Software-pipelined IQ2_NL_G16 (640 B / 32x64 tile = 5 x 128B, g=16, 1-byte UE5M3 scale -> 2 x 32x32 FP16 HMX tiles, 0 spills).
// Unpacks 128B UE5M3 scales -> 2 x 64 IEEE FP16 scales in 2 HVX ops: Q6_Wuh_vunpack_Vub + Q6_Vh_vasl_VhR(..., 7).
static void dequantize_tiled_weight_to_fp16_task_iq2_nl_g16(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    const HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(iq2_nl_to_fp16_lut);
    const uint32_t   stride   = state->aligned_tile_size;
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) start_tile * 2u * HTP_MM_HMX_TILE_N_ELMS);

    const HVX_Vector * vptr = (const HVX_Vector *) src;
    HVX_VectorPair sc_hl = hvx_ue5m3_unpack_fp16(vptr[4]);
    HVX_Vector sc_h0 = Q6_V_lo_W(sc_hl);
    HVX_Vector sc_h1 = Q6_V_hi_W(sc_hl);
    HVX_VectorPair vp_sc0 = Q6_W_vshuff_VVR(sc_h0, sc_h0, -2);
    HVX_Vector sc0 = Q6_V_lo_W(vp_sc0);
    HVX_Vector sc1 = Q6_V_hi_W(vp_sc0);
    HVX_VectorPair p0, p1, p2, p3, q0, q1, q2, q3;
    hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[0]), mask_03, vlut_cvt, &p0, &p1, &p2, &p3);

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t t = start_tile; t + 1u < end_tile; ++t) {
        hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[1]), mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_fp16_scale_store_8v(dst + 0, sc0, p0, p1, p2, p3);

        hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[2]), mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_fp16_scale_store_8v(dst + 8, sc1, q0, q1, q2, q3);

        HVX_VectorPair vp_sc1 = Q6_W_vshuff_VVR(sc_h1, sc_h1, -2);
        HVX_Vector sc2 = Q6_V_lo_W(vp_sc1);
        HVX_Vector sc3 = Q6_V_hi_W(vp_sc1);

        hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[3]), mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_fp16_scale_store_8v(dst + 16, sc2, p0, p1, p2, p3);

        src += stride;
        vptr = (const HVX_Vector *) src;
        HVX_VectorPair nsc_hl = hvx_ue5m3_unpack_fp16(vptr[4]);
        HVX_Vector nsc_h0 = Q6_V_lo_W(nsc_hl);
        sc_h1             = Q6_V_hi_W(nsc_hl);
        HVX_VectorPair nsc01 = Q6_W_vshuff_VVR(nsc_h0, nsc_h0, -2);
        hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[0]), mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_fp16_scale_store_8v(dst + 24, sc3, q0, q1, q2, q3);

        sc0 = Q6_V_lo_W(nsc01);
        sc1 = Q6_V_hi_W(nsc01);
        dst += 32;
    }

    hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[1]), mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_fp16_scale_store_8v(dst + 0, sc0, p0, p1, p2, p3);
    hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[2]), mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
    hmx_dq_fp16_scale_store_8v(dst + 8, sc1, q0, q1, q2, q3);
    HVX_VectorPair vp_sc1 = Q6_W_vshuff_VVR(sc_h1, sc_h1, -2);
    HVX_Vector sc2 = Q6_V_lo_W(vp_sc1);
    HVX_Vector sc3 = Q6_V_hi_W(vp_sc1);
    hmx_dq_iq2_nl_unpack_perm_4g(hmx_dq_preperm_b(vptr[3]), mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_fp16_scale_store_8v(dst + 16, sc2, p0, p1, p2, p3);
    hmx_dq_fp16_scale_store_8v(dst + 24, sc3, q0, q1, q2, q3);
}

// Software-pipelined IQ3_NL (896 B / 32x64 tile -> 2 x 32x32 FP16 HMX tiles) vlut16 dequantizer (0 spills).
static void dequantize_tiled_weight_to_fp16_task_iq3_nl(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    const HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(iq3_nl_to_fp16_lut);
    const uint32_t   stride   = state->aligned_tile_size;
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) start_tile * 2u * HTP_MM_HMX_TILE_N_ELMS);

    const HVX_Vector * vptr = (const HVX_Vector *) src;
    HVX_VectorPair vp_sc = Q6_W_vshuff_VVR(vptr[6], vptr[6], -2);
    HVX_Vector sc_lo = Q6_V_lo_W(vp_sc);
    HVX_Vector sc_hi = Q6_V_hi_W(vp_sc);
    HVX_Vector v_hi  = hmx_dq_preperm_b(vptr[2]);
    HVX_VectorPair p0, p1, p2, p3, q0, q1, q2, q3;
    hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[0]), 0, v_hi, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t t = start_tile; t + 1u < end_tile; ++t) {
        hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[1]), 4, v_hi, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_fp16_scale_store_8v(dst + 0, sc_lo, p0, p1, p2, p3);

        v_hi = hmx_dq_preperm_b(vptr[5]);
        hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[3]), 0, v_hi, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_fp16_scale_store_8v(dst + 8, sc_lo, q0, q1, q2, q3);

        hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[4]), 4, v_hi, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_fp16_scale_store_8v(dst + 16, sc_hi, p0, p1, p2, p3);

        src += stride;
        vptr = (const HVX_Vector *) src;
        HVX_VectorPair nsc = Q6_W_vshuff_VVR(vptr[6], vptr[6], -2);
        v_hi = hmx_dq_preperm_b(vptr[2]);
        hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[0]), 0, v_hi, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_fp16_scale_store_8v(dst + 24, sc_hi, q0, q1, q2, q3);

        sc_lo = Q6_V_lo_W(nsc);
        sc_hi = Q6_V_hi_W(nsc);
        dst += 32;
    }

    hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[1]), 4, v_hi, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_fp16_scale_store_8v(dst + 0, sc_lo, p0, p1, p2, p3);
    v_hi = hmx_dq_preperm_b(vptr[5]);
    hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[3]), 0, v_hi, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
    hmx_dq_fp16_scale_store_8v(dst + 8, sc_lo, q0, q1, q2, q3);
    hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[4]), 4, v_hi, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_fp16_scale_store_8v(dst + 16, sc_hi, p0, p1, p2, p3);
    hmx_dq_fp16_scale_store_8v(dst + 24, sc_hi, q0, q1, q2, q3);
}

// Software-pipelined IQ3_NL_G16 (896 B / 32x64 tile = 7 x 128B, g=16, 1-byte UE5M3 scale -> 2 x 32x32 FP16 HMX tiles, 0 spills).
// Unpacks 128B UE5M3 scales -> 2 x 64 IEEE FP16 scales in 2 HVX ops: Q6_Wuh_vunpack_Vub + Q6_Vh_vasl_VhR(..., 7).
static void dequantize_tiled_weight_to_fp16_task_iq3_nl_g16(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    const HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut_cvt = hvx_vmem(iq3_nl_to_fp16_lut);
    const uint32_t   stride   = state->aligned_tile_size;
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) start_tile * 2u * HTP_MM_HMX_TILE_N_ELMS);

    const HVX_Vector * vptr = (const HVX_Vector *) src;
    HVX_VectorPair sc_hl = hvx_ue5m3_unpack_fp16(vptr[6]);
    HVX_Vector sc_h0 = Q6_V_lo_W(sc_hl);
    HVX_Vector sc_h1 = Q6_V_hi_W(sc_hl);
    HVX_VectorPair vp_sc0 = Q6_W_vshuff_VVR(sc_h0, sc_h0, -2);
    HVX_Vector sc0 = Q6_V_lo_W(vp_sc0);
    HVX_Vector sc1 = Q6_V_hi_W(vp_sc0);
    HVX_Vector v_hi = hmx_dq_preperm_b(vptr[2]);
    HVX_VectorPair p0, p1, p2, p3, q0, q1, q2, q3;
    hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[0]), 0, v_hi, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t t = start_tile; t + 1u < end_tile; ++t) {
        hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[1]), 4, v_hi, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_fp16_scale_store_8v(dst + 0, sc0, p0, p1, p2, p3);

        v_hi = hmx_dq_preperm_b(vptr[5]);
        hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[3]), 0, v_hi, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_fp16_scale_store_8v(dst + 8, sc1, q0, q1, q2, q3);

        HVX_VectorPair vp_sc1 = Q6_W_vshuff_VVR(sc_h1, sc_h1, -2);
        HVX_Vector sc2 = Q6_V_lo_W(vp_sc1);
        HVX_Vector sc3 = Q6_V_hi_W(vp_sc1);

        hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[4]), 4, v_hi, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_fp16_scale_store_8v(dst + 16, sc2, p0, p1, p2, p3);

        src += stride;
        vptr = (const HVX_Vector *) src;
        HVX_VectorPair nsc_hl = hvx_ue5m3_unpack_fp16(vptr[6]);
        HVX_Vector nsc_h0 = Q6_V_lo_W(nsc_hl);
        sc_h1             = Q6_V_hi_W(nsc_hl);
        HVX_VectorPair nsc01 = Q6_W_vshuff_VVR(nsc_h0, nsc_h0, -2);
        v_hi = hmx_dq_preperm_b(vptr[2]);
        hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[0]), 0, v_hi, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_fp16_scale_store_8v(dst + 24, sc3, q0, q1, q2, q3);

        sc0 = Q6_V_lo_W(nsc01);
        sc1 = Q6_V_hi_W(nsc01);
        dst += 32;
    }

    hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[1]), 4, v_hi, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_fp16_scale_store_8v(dst + 0, sc0, p0, p1, p2, p3);
    v_hi = hmx_dq_preperm_b(vptr[5]);
    hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[3]), 0, v_hi, mask_03, vlut_cvt, &p0, &p1, &p2, &p3);
    hmx_dq_fp16_scale_store_8v(dst + 8, sc1, q0, q1, q2, q3);
    HVX_VectorPair vp_sc1 = Q6_W_vshuff_VVR(sc_h1, sc_h1, -2);
    HVX_Vector sc2 = Q6_V_lo_W(vp_sc1);
    HVX_Vector sc3 = Q6_V_hi_W(vp_sc1);
    hmx_dq_q3_k_unpack_perm_4g(hmx_dq_preperm_b(vptr[4]), 4, v_hi, mask_03, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_fp16_scale_store_8v(dst + 16, sc2, p0, p1, p2, p3);
    hmx_dq_fp16_scale_store_8v(dst + 24, sc3, q0, q1, q2, q3);
}

static inline void hmx_dq_iq5_nl_g16_unpack_perm_4g(
        HVX_Vector ql0_p, HVX_Vector ql1_p, HVX_Vector qh_p, int gbase,
        HVX_Vector mask_0f, HVX_Vector vlut_cvt,
        HVX_VectorPair * p0, HVX_VectorPair * p1, HVX_VectorPair * p2, HVX_VectorPair * p3) {
    HVX_Vector i0 = unpack_iq5_nl_g16_u5(ql0_p, qh_p, gbase + 0, mask_0f);
    HVX_Vector i1 = unpack_iq5_nl_g16_u5(ql0_p, qh_p, gbase + 1, mask_0f);
    HVX_Vector i2 = unpack_iq5_nl_g16_u5(ql1_p, qh_p, gbase + 2, mask_0f);
    HVX_Vector i3 = unpack_iq5_nl_g16_u5(ql1_p, qh_p, gbase + 3, mask_0f);
    *p0 = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(i0, vlut_cvt, 0), i0, vlut_cvt, 1);
    *p1 = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(i1, vlut_cvt, 0), i1, vlut_cvt, 1);
    *p2 = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(i2, vlut_cvt, 0), i2, vlut_cvt, 1);
    *p3 = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(i3, vlut_cvt, 0), i3, vlut_cvt, 1);
}

// Software-pipelined IQ5_NL_G16 (1,408 B / 32x64 tile = 11 x 128B, g=16, UE5M3 scale -> 2 x 32x32 FP16 HMX tiles, 0 spills).
// Unpacks 128B UE5M3 scales -> 2 x 64 IEEE FP16 scales in 2 HVX ops, then maps 5-bit indices directly to FP16
// via single-register dual-bank vlut16(0) + vlut16or(1), eliminating all int16->FP16 conversions.
static void dequantize_tiled_weight_to_fp16_task_iq5_nl_g16(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    const HVX_Vector mask_0f  = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector vlut_cvt = hvx_vmem(iq5_nl_to_fp16_lut);
    const uint32_t   stride   = state->aligned_tile_size;
    const uint8_t * restrict src = state->src + (size_t) start_tile * stride;
    HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) start_tile * 2u * HTP_MM_HMX_TILE_N_ELMS);

    const HVX_Vector * vptr = (const HVX_Vector *) src;
    HVX_VectorPair sc_hl = hvx_ue5m3_unpack_fp16(vptr[10]);
    HVX_Vector sc_h0 = Q6_V_lo_W(sc_hl);
    HVX_Vector sc_h1 = Q6_V_hi_W(sc_hl);
    HVX_VectorPair vp_sc0 = Q6_W_vshuff_VVR(sc_h0, sc_h0, -2);
    HVX_Vector sc0 = Q6_V_lo_W(vp_sc0);
    HVX_Vector sc1 = Q6_V_hi_W(vp_sc0);

    HVX_Vector v_qh = hmx_dq_preperm_b(vptr[8]);
    HVX_VectorPair p0, p1, p2, p3, q0, q1, q2, q3;
    hmx_dq_iq5_nl_g16_unpack_perm_4g(hmx_dq_preperm_b(vptr[0]), hmx_dq_preperm_b(vptr[1]), v_qh, 0, mask_0f, vlut_cvt, &p0, &p1, &p2, &p3);

#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (uint32_t t = start_tile; t + 1u < end_tile; ++t) {
        hmx_dq_iq5_nl_g16_unpack_perm_4g(hmx_dq_preperm_b(vptr[2]), hmx_dq_preperm_b(vptr[3]), v_qh, 4, mask_0f, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_fp16_scale_store_8v(dst + 0, sc0, p0, p1, p2, p3);

        v_qh = hmx_dq_preperm_b(vptr[9]);
        hmx_dq_iq5_nl_g16_unpack_perm_4g(hmx_dq_preperm_b(vptr[4]), hmx_dq_preperm_b(vptr[5]), v_qh, 0, mask_0f, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_fp16_scale_store_8v(dst + 8, sc1, q0, q1, q2, q3);

        HVX_VectorPair vp_sc1 = Q6_W_vshuff_VVR(sc_h1, sc_h1, -2);
        HVX_Vector sc2 = Q6_V_lo_W(vp_sc1);
        HVX_Vector sc3 = Q6_V_hi_W(vp_sc1);

        hmx_dq_iq5_nl_g16_unpack_perm_4g(hmx_dq_preperm_b(vptr[6]), hmx_dq_preperm_b(vptr[7]), v_qh, 4, mask_0f, vlut_cvt, &q0, &q1, &q2, &q3);
        hmx_dq_fp16_scale_store_8v(dst + 16, sc2, p0, p1, p2, p3);

        src += stride;
        vptr = (const HVX_Vector *) src;
        HVX_VectorPair nsc_hl = hvx_ue5m3_unpack_fp16(vptr[10]);
        HVX_Vector nsc_h0 = Q6_V_lo_W(nsc_hl);
        sc_h1             = Q6_V_hi_W(nsc_hl);
        HVX_VectorPair nsc01 = Q6_W_vshuff_VVR(nsc_h0, nsc_h0, -2);
        v_qh = hmx_dq_preperm_b(vptr[8]);
        hmx_dq_iq5_nl_g16_unpack_perm_4g(hmx_dq_preperm_b(vptr[0]), hmx_dq_preperm_b(vptr[1]), v_qh, 0, mask_0f, vlut_cvt, &p0, &p1, &p2, &p3);
        hmx_dq_fp16_scale_store_8v(dst + 24, sc3, q0, q1, q2, q3);

        sc0 = Q6_V_lo_W(nsc01);
        sc1 = Q6_V_hi_W(nsc01);
        dst += 32;
    }

    hmx_dq_iq5_nl_g16_unpack_perm_4g(hmx_dq_preperm_b(vptr[2]), hmx_dq_preperm_b(vptr[3]), v_qh, 4, mask_0f, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_fp16_scale_store_8v(dst + 0, sc0, p0, p1, p2, p3);
    v_qh = hmx_dq_preperm_b(vptr[9]);
    hmx_dq_iq5_nl_g16_unpack_perm_4g(hmx_dq_preperm_b(vptr[4]), hmx_dq_preperm_b(vptr[5]), v_qh, 0, mask_0f, vlut_cvt, &p0, &p1, &p2, &p3);
    hmx_dq_fp16_scale_store_8v(dst + 8, sc1, q0, q1, q2, q3);
    HVX_VectorPair vp_sc1 = Q6_W_vshuff_VVR(sc_h1, sc_h1, -2);
    HVX_Vector sc2 = Q6_V_lo_W(vp_sc1);
    HVX_Vector sc3 = Q6_V_hi_W(vp_sc1);
    hmx_dq_iq5_nl_g16_unpack_perm_4g(hmx_dq_preperm_b(vptr[6]), hmx_dq_preperm_b(vptr[7]), v_qh, 4, mask_0f, vlut_cvt, &q0, &q1, &q2, &q3);
    hmx_dq_fp16_scale_store_8v(dst + 16, sc2, p0, p1, p2, p3);
    hmx_dq_fp16_scale_store_8v(dst + 24, sc3, q0, q1, q2, q3);
}

static __attribute__((noinline))
void convert_f16_weight_to_fp16_tiles_task(
        const tiled_dequantize_state_t *state,
        uint32_t start_tile, uint32_t end_tile) {

    const uint32_t n_k_tiles = state->n_k_tiles;
    const struct fastdiv_values n_k_tiles_div = state->n_k_tiles_div;

    const HVX_Vector v_scat_base  = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector v_scat_step  = Q6_V_vsplat_R(4);
    const HVX_VectorPred q_mask64 = Q6_Q_vsetq_R(64);

    unsigned ct = fastdiv((unsigned)start_tile, &n_k_tiles_div);
    unsigned kt = fastmodulo((unsigned)start_tile, n_k_tiles, &n_k_tiles_div);

    for (unsigned t = start_tile; t < (unsigned)end_tile; ) {
        if (kt >= (unsigned)n_k_tiles) { kt = 0; ct++; }

        __fp16 *tile_base = state->dst + t * HTP_MM_HMX_TILE_N_ELMS;
        {
            uint32_t byte_off = kt * 32 * sizeof(__fp16);

            HVX_Vector v_off = v_scat_base;
            for (uint32_t r = 0; r < HTP_MM_HMX_TILE_N_ROWS; r += 2) {
                uint32_t row0 = ct * HTP_MM_HMX_TILE_N_COLS + r;
                uint32_t row1 = row0 + 1;

                const uint8_t *r0 = state->src + row0 * state->row_stride;
                const uint8_t *r1 = state->src + row1 * state->row_stride;

                HVX_Vector v0 = (row0 < state->n_cols) ? hvx_vmemu((const __fp16 *)(r0 + byte_off)) : Q6_V_vzero();
                HVX_Vector v1 = (row1 < state->n_cols) ? hvx_vmemu((const __fp16 *)(r1 + byte_off)) : Q6_V_vzero();

                Q6_vscatter_QRMVwV(q_mask64, (size_t)tile_base, HTP_MM_HMX_TILE_SIZE - 1, v_off, v0);
                v_off = Q6_Vw_vadd_VwVw(v_off, v_scat_step);
                Q6_vscatter_QRMVwV(q_mask64, (size_t)tile_base, HTP_MM_HMX_TILE_SIZE - 1, v_off, v1);
                v_off = Q6_Vw_vadd_VwVw(v_off, v_scat_step);
            }
        }
        ++t; ++kt;
    }
    if (start_tile < end_tile) {
        hvx_gather_sync(state->dst + start_tile * HTP_MM_HMX_TILE_N_ELMS);
    }
}

static __attribute__((noinline))
void quantize_f32_weight_to_fp16_tiles_task(
        const tiled_dequantize_state_t *state,
        uint32_t start_tile, uint32_t end_tile) {

    const uint32_t n_k_tiles = state->n_k_tiles;
    const struct fastdiv_values n_k_tiles_div = state->n_k_tiles_div;

    const HVX_Vector v_scat_base  = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector v_scat_step  = Q6_V_vsplat_R(4);
    const HVX_VectorPred q_mask64 = Q6_Q_vsetq_R(64);

    unsigned ct = fastdiv((unsigned)start_tile, &n_k_tiles_div);
    unsigned kt = fastmodulo((unsigned)start_tile, n_k_tiles, &n_k_tiles_div);

    for (unsigned t = start_tile; t < (unsigned)end_tile; ) {
        if (kt >= (unsigned)n_k_tiles) { kt = 0; ct++; }

        __fp16 *tile_base = state->dst + t * HTP_MM_HMX_TILE_N_ELMS;
        {
            uint32_t byte_off = kt * 32 * sizeof(float);

            HVX_Vector v_off = v_scat_base;
            for (uint32_t r = 0; r < HTP_MM_HMX_TILE_N_ROWS; r += 2) {
                uint32_t row0 = ct * HTP_MM_HMX_TILE_N_COLS + r;
                uint32_t row1 = row0 + 1;

                const uint8_t *r0 = state->src + row0 * state->row_stride;
                const uint8_t *r1 = state->src + row1 * state->row_stride;

                HVX_Vector v0_f32 = (row0 < state->n_cols) ? hvx_vmem((const float *)(r0 + byte_off)) : Q6_V_vzero();
                HVX_Vector v1_f32 = (row1 < state->n_cols) ? hvx_vmem((const float *)(r1 + byte_off)) : Q6_V_vzero();

                HVX_Vector v_out = hvx_vec_f32_to_f16(v0_f32, v1_f32);

                Q6_vscatter_QRMVwV(q_mask64, (size_t)tile_base, HTP_MM_HMX_TILE_SIZE - 1, v_off, v_out);
                v_off = Q6_Vw_vadd_VwVw(v_off, v_scat_step);

                HVX_Vector v_out_hi = Q6_V_vror_VR(v_out, 64);
                Q6_vscatter_QRMVwV(q_mask64, (size_t)tile_base, HTP_MM_HMX_TILE_SIZE - 1, v_off, v_out_hi);
                v_off = Q6_Vw_vadd_VwVw(v_off, v_scat_step);
            }
        }
        ++t; ++kt;
    }
    if (start_tile < end_tile) {
        hvx_gather_sync(state->dst + start_tile * HTP_MM_HMX_TILE_N_ELMS);
    }
}

static __attribute__((noinline))
void convert_bf16_weight_to_fp16_tiles_task(
        const tiled_dequantize_state_t *state,
        uint32_t start_tile, uint32_t end_tile) {

    const uint32_t n_k_tiles = state->n_k_tiles;
    const struct fastdiv_values n_k_tiles_div = state->n_k_tiles_div;

    const HVX_Vector v_scat_base  = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector v_scat_step  = Q6_V_vsplat_R(4);
    const HVX_VectorPred q_mask64 = Q6_Q_vsetq_R(64);

    unsigned ct = fastdiv((unsigned)start_tile, &n_k_tiles_div);
    unsigned kt = fastmodulo((unsigned)start_tile, n_k_tiles, &n_k_tiles_div);

    for (unsigned t = start_tile; t < (unsigned)end_tile; ) {
        if (kt >= (unsigned)n_k_tiles) { kt = 0; ct++; }

        __fp16 *tile_base = state->dst + t * HTP_MM_HMX_TILE_N_ELMS;
        {
            uint32_t byte_off = kt * 32 * sizeof(uint16_t);

            HVX_Vector v_off = v_scat_base;
            for (uint32_t r = 0; r < HTP_MM_HMX_TILE_N_ROWS; r += 2) {
                uint32_t row0 = ct * HTP_MM_HMX_TILE_N_COLS + r;
                uint32_t row1 = row0 + 1;

                const uint8_t *r0 = state->src + row0 * state->row_stride;
                const uint8_t *r1 = state->src + row1 * state->row_stride;

                HVX_Vector v0_raw = (row0 < state->n_cols) ? hvx_vmemu((const void *)(r0 + byte_off)) : Q6_V_vzero();
                HVX_Vector v1_raw = (row1 < state->n_cols) ? hvx_vmemu((const void *)(r1 + byte_off)) : Q6_V_vzero();

                HVX_Vector v0_f32 = Q6_Vw_vasl_VwR(Q6_V_lo_W(Q6_Ww_vunpack_Vh(v0_raw)), 16);
                HVX_Vector v1_f32 = Q6_Vw_vasl_VwR(Q6_V_lo_W(Q6_Ww_vunpack_Vh(v1_raw)), 16);

                HVX_Vector v_out = hvx_vec_f32_to_f16(v0_f32, v1_f32);

                Q6_vscatter_QRMVwV(q_mask64, (size_t)tile_base, HTP_MM_HMX_TILE_SIZE - 1, v_off, v_out);
                v_off = Q6_Vw_vadd_VwVw(v_off, v_scat_step);

                HVX_Vector v_out_hi = Q6_V_vror_VR(v_out, 64);
                Q6_vscatter_QRMVwV(q_mask64, (size_t)tile_base, HTP_MM_HMX_TILE_SIZE - 1, v_off, v_out_hi);
                v_off = Q6_Vw_vadd_VwVw(v_off, v_scat_step);
            }
        }
        ++t; ++kt;
    }
    if (start_tile < end_tile) {
        hvx_gather_sync(state->dst + start_tile * HTP_MM_HMX_TILE_N_ELMS);
    }
}

// --- End tiled dequantizers ---

// dot-chunk functions require external HMX lock

static void core_dot_chunk_fp16_short(__fp16 *restrict output, const __fp16 *restrict activation,
                                const __fp16 *restrict weight, const __fp16 *restrict scales,
                                uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);
    __builtin_assume(n_dot_tiles <= 32);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)scales));

    const size_t dot_stride = n_dot_tiles * HTP_MM_HMX_TILE_N_ELMS;
    const uint32_t range = 2048u * n_dot_tiles - 1;

    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 *row_base = activation + r * dot_stride;
        const __fp16 *col_base = weight;
        __fp16 *out_tile = output + r * n_col_tiles * HTP_MM_HMX_TILE_N_ELMS;

        for (size_t c = 0; c < n_col_tiles; ++c) {
            asm volatile(HMX_CLRACC_F16());
            asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(range), "r"(row_base), "r"(col_base));
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(out_tile), "r"(0) : "memory");
            col_base += dot_stride;
            out_tile += HTP_MM_HMX_TILE_N_ELMS;
        }
    }
}

static void core_dot_chunk_fp16(__fp16 *restrict output, const __fp16 *restrict activation,
                          const __fp16 *restrict weight, const __fp16 *restrict scales,
                          uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
    if (n_dot_tiles <= 32) {
        core_dot_chunk_fp16_short(output, activation, weight, scales, n_row_tiles, n_col_tiles, n_dot_tiles);
        return;
    }
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 32);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)scales));

    const size_t dot_stride = n_dot_tiles * HTP_MM_HMX_TILE_N_ELMS;

    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 *row_base = activation + r * dot_stride;
        const __fp16 *col_base = weight;
        __fp16 *out_tile = output + r * n_col_tiles * HTP_MM_HMX_TILE_N_ELMS;

        for (size_t c = 0; c < n_col_tiles; ++c) {
            const __fp16 *row_tiles = row_base;
            const __fp16 *col_tiles = col_base;

            asm volatile(HMX_CLRACC_F16());

            const uint32_t n_loops = n_dot_tiles / 32;
            const uint32_t rem = n_dot_tiles % 32;

            for (uint32_t l = 0; l < n_loops; ++l) {
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(65535), "r"(row_tiles), "r"(col_tiles));
                row_tiles += 32 * HTP_MM_HMX_TILE_N_ELMS;
                col_tiles += 32 * HTP_MM_HMX_TILE_N_ELMS;
            }

            if (rem > 0) {
                const uint32_t range = 2048u * rem - 1;
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(range), "r"(row_tiles), "r"(col_tiles));
            }

            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(out_tile), "r"(0) : "memory");

            col_base += dot_stride;
            out_tile += HTP_MM_HMX_TILE_N_ELMS;
        }
    }
}

static void core_mma_chunk_fp16_short(__fp16 *restrict c, const __fp16 *restrict a, const __fp16 *restrict b,
                                const __fp16 *restrict col_scales, const __fp16 *restrict eye_tile,
                                uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles, bool zero_init) {
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);
    __builtin_assume(n_dot_tiles <= 32);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)col_scales));

    const size_t dot_tile_stride = n_dot_tiles * HTP_MM_HMX_TILE_N_ELMS;
    const uint32_t range = 2048u * n_dot_tiles - 1;

    for (size_t i = 0; i < n_row_tiles; ++i) {
        const __fp16 *row_base = a + i * dot_tile_stride;
        __fp16 *res_base = c + i * n_col_tiles * HTP_MM_HMX_TILE_N_ELMS;
        const __fp16 *col_base = b;
        __fp16 *accum_tile = res_base;

        for (size_t j = 0; j < n_col_tiles; ++j) {
            asm volatile(HMX_CLRACC_F16());

            if (!zero_init) {
                asm volatile(HMX_LOAD_MPY_F16("%1", "%2", "%0") : : "r"(2047), "r"(accum_tile), "r"(eye_tile));
            }

            asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(range), "r"(row_base), "r"(col_base));

            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(accum_tile), "r"(0) : "memory");

            col_base   += dot_tile_stride;
            accum_tile += HTP_MM_HMX_TILE_N_ELMS;
        }
    }
}

static void core_mma_chunk_fp16(__fp16 *restrict c, const __fp16 *restrict a, const __fp16 *restrict b,
                          const __fp16 *restrict col_scales, const __fp16 *restrict eye_tile,
                          uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles, bool zero_init) {
    if (n_dot_tiles <= 32) {
        core_mma_chunk_fp16_short(c, a, b, col_scales, eye_tile, n_row_tiles, n_col_tiles, n_dot_tiles, zero_init);
        return;
    }
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 32);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)col_scales));

    const size_t dot_tile_stride = n_dot_tiles * HTP_MM_HMX_TILE_N_ELMS;

    for (size_t i = 0; i < n_row_tiles; ++i) {
        const __fp16 *row_base = a + i * dot_tile_stride;
        __fp16 *res_base = c + i * n_col_tiles * HTP_MM_HMX_TILE_N_ELMS;
        const __fp16 *col_base = b;
        __fp16 *accum_tile = res_base;

        for (size_t j = 0; j < n_col_tiles; ++j) {
            const __fp16 *col_tiles = col_base;
            const __fp16 *row_tiles = row_base;

            asm volatile(HMX_CLRACC_F16());

            if (!zero_init) {
                asm volatile(HMX_LOAD_MPY_F16("%1", "%2", "%0") : : "r"(2047), "r"(accum_tile), "r"(eye_tile));
            }

            const uint32_t n_loops = n_dot_tiles / 32;
            const uint32_t rem = n_dot_tiles % 32;

            for (uint32_t l = 0; l < n_loops; ++l) {
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(65535), "r"(row_tiles), "r"(col_tiles));
                row_tiles += 32 * HTP_MM_HMX_TILE_N_ELMS;
                col_tiles += 32 * HTP_MM_HMX_TILE_N_ELMS;
            }

            if (rem > 0) {
                const uint32_t range = 2048u * rem - 1;
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(range), "r"(row_tiles), "r"(col_tiles));
            }

            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(accum_tile), "r"(0) : "memory");

            col_base += dot_tile_stride;
            accum_tile += HTP_MM_HMX_TILE_N_ELMS;
        }
    }
}

// output : fp16 -> f32p

static void transfer_output_chunk_fp16_to_fp32_col_chunk(
    float *restrict dst,
    const float *restrict src2,
    const __fp16 *restrict vtcm_src,
    uint32_t start_row,
    uint32_t n_rows,
    uint32_t c_len,
    uint32_t total_n_cols,
    uint32_t dst_stride,
    uint32_t src2_stride,
    uint32_t dst_cols
) {
    const size_t tile_row_stride = hmx_ceil_div(total_n_cols, HTP_MM_HMX_TILE_N_COLS) * HTP_MM_HMX_TILE_N_ELMS;
    const size_t limit_c         = hex_smin(c_len, dst_cols);
    const size_t n_full_tiles    = limit_c / HTP_MM_HMX_TILE_N_COLS;
    const size_t limit_c_aligned = n_full_tiles * HTP_MM_HMX_TILE_N_COLS;
    const size_t tile_vstride    = HTP_MM_HMX_TILE_N_ELMS / 64;

    for (size_t r = 0; r < n_rows; r += 2) {
        const size_t r_idx0 = start_row + r;
        const size_t r0     = r_idx0 / HTP_MM_HMX_TILE_N_ROWS;
        const size_t r1     = (r_idx0 % HTP_MM_HMX_TILE_N_ROWS) / 2;
        const HVX_Vector * restrict tile_ptr = (const HVX_Vector *) (vtcm_src + r0 * tile_row_stride) + r1;
        float * restrict output_row0         = dst + r * dst_stride;
        const bool has_r1                    = (r + 1 < n_rows);

        if (!src2 && has_r1) {
            float * restrict output_row1 = output_row0 + dst_stride;
            // Explicit 2x unroll + separate scalar tail avoids a Hexagon LLVM MachinePipeliner
            // bug on v79/v81/v85 where #pragma unroll(4) epilogues at n_full_tiles % 4 == 1
            // jump past Vsf_equals_Vqf32 and emit raw qf32 bits to dst.
            if ((((uintptr_t) output_row0 | (uintptr_t) output_row1) & 127u) == 0) {
                HVX_Vector * restrict out0 = (HVX_Vector *) __builtin_assume_aligned(output_row0, 128);
                HVX_Vector * restrict out1 = (HVX_Vector *) __builtin_assume_aligned(output_row1, 128);
                size_t c0 = 0;
                for (; c0 + 1 < n_full_tiles; c0 += 2) {
                    const HVX_VectorPair vp0 = hvx_vec_f16_to_f32_shuff(tile_ptr[0]);
                    const HVX_VectorPair vp1 = hvx_vec_f16_to_f32_shuff(tile_ptr[tile_vstride]);
                    tile_ptr += 2 * tile_vstride;
                    out0[c0 + 0] = Q6_V_lo_W(vp0);
                    out1[c0 + 0] = Q6_V_hi_W(vp0);
                    out0[c0 + 1] = Q6_V_lo_W(vp1);
                    out1[c0 + 1] = Q6_V_hi_W(vp1);
                }
                if (c0 < n_full_tiles) {
                    const HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(*tile_ptr);
                    tile_ptr += tile_vstride;
                    out0[c0] = Q6_V_lo_W(vp);
                    out1[c0] = Q6_V_hi_W(vp);
                }
            } else {
                size_t c0 = 0;
                for (; c0 + 1 < n_full_tiles; c0 += 2) {
                    const HVX_VectorPair vp0 = hvx_vec_f16_to_f32_shuff(tile_ptr[0]);
                    const HVX_VectorPair vp1 = hvx_vec_f16_to_f32_shuff(tile_ptr[tile_vstride]);
                    tile_ptr += 2 * tile_vstride;
                    hvx_vmemu(output_row0 + (c0 + 0) * HTP_MM_HMX_TILE_N_COLS) = Q6_V_lo_W(vp0);
                    hvx_vmemu(output_row1 + (c0 + 0) * HTP_MM_HMX_TILE_N_COLS) = Q6_V_hi_W(vp0);
                    hvx_vmemu(output_row0 + (c0 + 1) * HTP_MM_HMX_TILE_N_COLS) = Q6_V_lo_W(vp1);
                    hvx_vmemu(output_row1 + (c0 + 1) * HTP_MM_HMX_TILE_N_COLS) = Q6_V_hi_W(vp1);
                }
                if (c0 < n_full_tiles) {
                    const HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(*tile_ptr);
                    tile_ptr += tile_vstride;
                    hvx_vmemu(output_row0 + c0 * HTP_MM_HMX_TILE_N_COLS) = Q6_V_lo_W(vp);
                    hvx_vmemu(output_row1 + c0 * HTP_MM_HMX_TILE_N_COLS) = Q6_V_hi_W(vp);
                }
            }
        } else {
            const float * restrict src2_row0 = src2 ? (src2 + r * src2_stride) : NULL;
            const float * restrict src2_row1 = (src2 && has_r1) ? (src2_row0 + src2_stride) : NULL;
            float * restrict output_row1     = has_r1 ? (output_row0 + dst_stride) : NULL;

            size_t c0 = 0;
            for (; c0 + 1 < n_full_tiles; c0 += 2) {
                const size_t c_a = (c0 + 0) * HTP_MM_HMX_TILE_N_COLS;
                const size_t c_b = (c0 + 1) * HTP_MM_HMX_TILE_N_COLS;
                const HVX_VectorPair vp0 = hvx_vec_f16_to_f32_shuff(tile_ptr[0]);
                const HVX_VectorPair vp1 = hvx_vec_f16_to_f32_shuff(tile_ptr[tile_vstride]);
                tile_ptr += 2 * tile_vstride;

                HVX_Vector v_out0a = Q6_V_lo_W(vp0);
                HVX_Vector v_out0b = Q6_V_lo_W(vp1);
                if (src2_row0) {
                    v_out0a = hvx_vec_add_f32_f32(v_out0a, hvx_vmemu(src2_row0 + c_a));
                    v_out0b = hvx_vec_add_f32_f32(v_out0b, hvx_vmemu(src2_row0 + c_b));
                }
                hvx_vmemu(output_row0 + c_a) = v_out0a;
                hvx_vmemu(output_row0 + c_b) = v_out0b;

                if (has_r1) {
                    HVX_Vector v_out1a = Q6_V_hi_W(vp0);
                    HVX_Vector v_out1b = Q6_V_hi_W(vp1);
                    if (src2_row1) {
                        v_out1a = hvx_vec_add_f32_f32(v_out1a, hvx_vmemu(src2_row1 + c_a));
                        v_out1b = hvx_vec_add_f32_f32(v_out1b, hvx_vmemu(src2_row1 + c_b));
                    }
                    hvx_vmemu(output_row1 + c_a) = v_out1a;
                    hvx_vmemu(output_row1 + c_b) = v_out1b;
                }
            }
            if (c0 < n_full_tiles) {
                const size_t c = c0 * HTP_MM_HMX_TILE_N_COLS;
                const HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(*tile_ptr);
                tile_ptr += tile_vstride;

                HVX_Vector v_out0 = Q6_V_lo_W(vp);
                if (src2_row0) {
                    v_out0 = hvx_vec_add_f32_f32(v_out0, hvx_vmemu(src2_row0 + c));
                }
                hvx_vmemu(output_row0 + c) = v_out0;

                if (has_r1) {
                    HVX_Vector v_out1 = Q6_V_hi_W(vp);
                    if (src2_row1) {
                        v_out1 = hvx_vec_add_f32_f32(v_out1, hvx_vmemu(src2_row1 + c));
                    }
                    hvx_vmemu(output_row1 + c) = v_out1;
                }
            }
        }

        if (limit_c_aligned < limit_c) {
            const size_t valid_c = limit_c - limit_c_aligned;
            const HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(*tile_ptr);

            HVX_Vector v_out0 = Q6_V_lo_W(vp);
            if (src2) {
                v_out0 = hvx_vec_add_f32_f32(v_out0, hvx_vmemu(src2 + r * src2_stride + limit_c_aligned));
            }
            hvx_vec_store_u(output_row0 + limit_c_aligned, valid_c * sizeof(float), v_out0);

            if (has_r1) {
                HVX_Vector v_out1 = Q6_V_hi_W(vp);
                if (src2) {
                    v_out1 = hvx_vec_add_f32_f32(v_out1, hvx_vmemu(src2 + (r + 1) * src2_stride + limit_c_aligned));
                }
                hvx_vec_store_u(output_row0 + dst_stride + limit_c_aligned, valid_c * sizeof(float), v_out1);
            }
        }
    }
}

static inline void transfer_output_chunk_fp16_to_fp32(
    float *restrict dst,
    const float *restrict src2,
    const __fp16 *restrict vtcm_src,
    uint32_t start_row,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t dst_stride,
    uint32_t src2_stride,
    uint32_t dst_cols
) {
    transfer_output_chunk_fp16_to_fp32_col_chunk(
        dst, src2, vtcm_src, start_row, n_rows, n_cols, n_cols, dst_stride, src2_stride, dst_cols
    );
}

// Fused HMX FP16->FP32 + optional bias + register-resident 4-way ILP GELU store (0 HVX spills).
static __attribute__((noinline)) void transfer_output_chunk_fp16_to_fp32_col_chunk_gelu(
    float *restrict dst,
    const float *restrict src2,
    const __fp16 *restrict vtcm_src,
    uint32_t start_row,
    uint32_t n_rows,
    uint32_t c_len,
    uint32_t total_n_cols,
    uint32_t dst_stride,
    uint32_t src2_stride,
    uint32_t dst_cols
) {
    const size_t tile_row_stride = hmx_ceil_div(total_n_cols, HTP_MM_HMX_TILE_N_COLS) * HTP_MM_HMX_TILE_N_ELMS;
    const size_t limit_c         = hex_smin(c_len, dst_cols);
    const size_t n_full_tiles    = limit_c / HTP_MM_HMX_TILE_N_COLS;
    const size_t limit_c_aligned = n_full_tiles * HTP_MM_HMX_TILE_N_COLS;
    const size_t tile_vstride    = HTP_MM_HMX_TILE_N_ELMS / 64;

    for (size_t r = 0; r < n_rows; r += 2) {
        const size_t r_idx0 = start_row + r;
        const size_t r0     = r_idx0 / HTP_MM_HMX_TILE_N_ROWS;
        const size_t r1     = (r_idx0 % HTP_MM_HMX_TILE_N_ROWS) / 2;
        const HVX_Vector * restrict tile_ptr = (const HVX_Vector *) (vtcm_src + r0 * tile_row_stride) + r1;
        float * restrict output_row0         = dst + r * dst_stride;
        const bool has_r1                    = (r + 1 < n_rows);
        float * restrict output_row1         = has_r1 ? (output_row0 + dst_stride) : NULL;
        const float * restrict src2_row0     = src2 ? (src2 + r * src2_stride) : NULL;
        const float * restrict src2_row1     = (src2 && has_r1) ? (src2_row0 + src2_stride) : NULL;

        if (has_r1) {
            size_t c0 = 0;
            #pragma clang loop unroll(disable)
            for (; c0 + 1 < n_full_tiles; c0 += 2) {
                const size_t c_a = (c0 + 0) * HTP_MM_HMX_TILE_N_COLS;
                const size_t c_b = (c0 + 1) * HTP_MM_HMX_TILE_N_COLS;
                const HVX_VectorPair vp0 = hvx_vec_f16_to_f32_shuff(tile_ptr[0]);
                const HVX_VectorPair vp1 = hvx_vec_f16_to_f32_shuff(tile_ptr[tile_vstride]);
                tile_ptr += 2 * tile_vstride;

                HVX_Vector v0a = Q6_V_lo_W(vp0);
                HVX_Vector v0b = Q6_V_lo_W(vp1);
                HVX_Vector v1a = Q6_V_hi_W(vp0);
                HVX_Vector v1b = Q6_V_hi_W(vp1);
                if (src2_row0) {
                    const HVX_Vector b0a = hvx_vmemu(src2_row0 + c_a);
                    const HVX_Vector b0b = hvx_vmemu(src2_row0 + c_b);
                    v0a = hvx_vec_add_f32_f32(v0a, b0a);
                    v0b = hvx_vec_add_f32_f32(v0b, b0b);
                    if (src2_stride == 0) {
                        v1a = hvx_vec_add_f32_f32(v1a, b0a);
                        v1b = hvx_vec_add_f32_f32(v1b, b0b);
                    } else {
                        v1a = hvx_vec_add_f32_f32(v1a, hvx_vmemu(src2_row1 + c_a));
                        v1b = hvx_vec_add_f32_f32(v1b, hvx_vmemu(src2_row1 + c_b));
                    }
                }
                HVX_Vector o0, o1, o2, o3;
                hvx_vec_gelu_f32x4(v0a, v0b, v1a, v1b, &o0, &o1, &o2, &o3);
                hvx_vmemu(output_row0 + c_a) = o0;
                hvx_vmemu(output_row0 + c_b) = o1;
                hvx_vmemu(output_row1 + c_a) = o2;
                hvx_vmemu(output_row1 + c_b) = o3;
            }
            if (c0 < n_full_tiles) {
                const size_t c = c0 * HTP_MM_HMX_TILE_N_COLS;
                const HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(*tile_ptr);
                tile_ptr += tile_vstride;

                HVX_Vector v0 = Q6_V_lo_W(vp);
                HVX_Vector v1 = Q6_V_hi_W(vp);
                if (src2_row0) {
                    const HVX_Vector b0 = hvx_vmemu(src2_row0 + c);
                    v0 = hvx_vec_add_f32_f32(v0, b0);
                    v1 = hvx_vec_add_f32_f32(v1, (src2_stride == 0) ? b0 : hvx_vmemu(src2_row1 + c));
                }
                hvx_vmemu(output_row0 + c) = hvx_vec_gelu_f32(v0);
                hvx_vmemu(output_row1 + c) = hvx_vec_gelu_f32(v1);
            }
        } else {
            size_t c0 = 0;
            #pragma clang loop unroll(disable)
            for (; c0 + 3 < n_full_tiles; c0 += 4) {
                const size_t c_0 = (c0 + 0) * HTP_MM_HMX_TILE_N_COLS;
                const size_t c_1 = (c0 + 1) * HTP_MM_HMX_TILE_N_COLS;
                const size_t c_2 = (c0 + 2) * HTP_MM_HMX_TILE_N_COLS;
                const size_t c_3 = (c0 + 3) * HTP_MM_HMX_TILE_N_COLS;
                HVX_Vector v0 = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(tile_ptr[0 * tile_vstride]));
                HVX_Vector v1 = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(tile_ptr[1 * tile_vstride]));
                HVX_Vector v2 = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(tile_ptr[2 * tile_vstride]));
                HVX_Vector v3 = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(tile_ptr[3 * tile_vstride]));
                tile_ptr += 4 * tile_vstride;
                if (src2_row0) {
                    v0 = hvx_vec_add_f32_f32(v0, hvx_vmemu(src2_row0 + c_0));
                    v1 = hvx_vec_add_f32_f32(v1, hvx_vmemu(src2_row0 + c_1));
                    v2 = hvx_vec_add_f32_f32(v2, hvx_vmemu(src2_row0 + c_2));
                    v3 = hvx_vec_add_f32_f32(v3, hvx_vmemu(src2_row0 + c_3));
                }
                HVX_Vector o0, o1, o2, o3;
                hvx_vec_gelu_f32x4(v0, v1, v2, v3, &o0, &o1, &o2, &o3);
                hvx_vmemu(output_row0 + c_0) = o0;
                hvx_vmemu(output_row0 + c_1) = o1;
                hvx_vmemu(output_row0 + c_2) = o2;
                hvx_vmemu(output_row0 + c_3) = o3;
            }
            for (; c0 < n_full_tiles; ++c0) {
                const size_t c = c0 * HTP_MM_HMX_TILE_N_COLS;
                HVX_Vector v0 = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(*tile_ptr));
                tile_ptr += tile_vstride;
                if (src2_row0) {
                    v0 = hvx_vec_add_f32_f32(v0, hvx_vmemu(src2_row0 + c));
                }
                hvx_vmemu(output_row0 + c) = hvx_vec_gelu_f32(v0);
            }
        }

        if (limit_c_aligned < limit_c) {
            const size_t valid_c = limit_c - limit_c_aligned;
            const HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(*tile_ptr);

            HVX_Vector v_out0 = Q6_V_lo_W(vp);
            if (src2_row0) {
                v_out0 = hvx_vec_add_f32_f32(v_out0, hvx_vmemu(src2_row0 + limit_c_aligned));
            }
            hvx_vec_store_u(output_row0 + limit_c_aligned, valid_c * sizeof(float), hvx_vec_gelu_f32(v_out0));

            if (has_r1) {
                HVX_Vector v_out1 = Q6_V_hi_W(vp);
                if (src2_row1) {
                    v_out1 = hvx_vec_add_f32_f32(v_out1, hvx_vmemu(src2_row1 + limit_c_aligned));
                }
                hvx_vec_store_u(output_row1 + limit_c_aligned, valid_c * sizeof(float), hvx_vec_gelu_f32(v_out1));
            }
        }
    }
}

typedef struct {
    const __fp16  *vtcm_src;
    float         *dst;
    const float   *src2;
    uint32_t       n_tasks;
    uint32_t       n_tot_chunks;
    uint32_t       n_chunks_per_task;
    uint32_t       n_cols;
    uint32_t       dst_stride;  // DDR row stride
    uint32_t       src2_stride; // DDR row stride for residual
    uint32_t       dst_cols;    // Actual output columns
    bool           apply_gelu;
} output_transfer_task_state_t;

// activations : fp32 -> fp16

static void transfer_activation_row_pair_fp32_to_fp16(
        __fp16 *restrict vtcm_dst,
        const float *restrict row0,
        const float *restrict row1,
        uint32_t r,
        uint32_t k_block,
        uint32_t k_valid,
        bool row0_valid,
        bool row1_valid) {

    const uint32_t r0           = r / HTP_MM_HMX_TILE_N_ROWS;  // tile row index
    const uint32_t r1           = r % HTP_MM_HMX_TILE_N_ROWS;  // intra-tile row idx
    const uint32_t n_k_tiles    = k_block / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64;
    HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + (size_t) r0 * n_k_tiles * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);
    const HVX_Vector v_zero = Q6_V_vzero();

    if (!row0_valid && !row1_valid) {
        #pragma unroll(4)
        for (uint32_t c0 = 0; c0 < n_k_tiles; ++c0) {
            *tile_ptr = v_zero;
            tile_ptr += tile_vstride;
        }
        return;
    }

    const uint32_t k_full = k_valid & ~31u;
    if (row0_valid && row1_valid) {
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < k_full; c += 32) {
            const HVX_Vector v0 = *(const HVX_Vector *) (row0 + c);
            const HVX_Vector v1 = *(const HVX_Vector *) (row1 + c);
            *tile_ptr = hvx_vec_f32_to_f16_shuff(v0, v1);
            tile_ptr += tile_vstride;
        }
    } else if (row0_valid) {
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < k_full; c += 32) {
            *tile_ptr = hvx_vec_f32_to_f16_shuff(*(const HVX_Vector *) (row0 + c), v_zero);
            tile_ptr += tile_vstride;
        }
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < k_full; c += 32) {
            *tile_ptr = hvx_vec_f32_to_f16_shuff(v_zero, *(const HVX_Vector *) (row1 + c));
            tile_ptr += tile_vstride;
        }
    }

    uint32_t c = k_full;
    if (c < k_valid) {
        HVX_Vector v0 = row0_valid ? *(const HVX_Vector *) (row0 + c) : v_zero;
        HVX_Vector v1 = row1_valid ? *(const HVX_Vector *) (row1 + c) : v_zero;
        const uint32_t rem = k_valid - c;
        const HVX_VectorPred mask = Q6_Q_vsetq2_R(rem * sizeof(float));
        v0 = Q6_V_vmux_QVV(mask, v0, v_zero);
        v1 = Q6_V_vmux_QVV(mask, v1, v_zero);
        *tile_ptr = hvx_vec_f32_to_f16_shuff(v0, v1);
        tile_ptr += tile_vstride;
        c += 32;
    }
    for (; c < k_block; c += 32) {
        *tile_ptr = v_zero;
        tile_ptr += tile_vstride;
    }
}

// F16-input variant of transfer_activation_row_pair_fp32_to_fp16, for F16 activation
// (src1). Same shape as the F16 Q-prep in hmx-fa-kernels.h: one 128-byte load carries 64 f16
// = two tile columns, and Q6_W_vshuff_VVR interleaves the two rows straight into the HMX tile
// layout, so no F32 round-trip is needed. Rows are only 64-byte aligned when k_block is an odd
// multiple of the tile width, hence the unaligned load type.
static void transfer_activation_row_pair_f16_to_f16(__fp16 * restrict vtcm_dst,
                                                    const __fp16 * restrict row0,
                                                    const __fp16 * restrict row1,
                                                    uint32_t r,
                                                    uint32_t k_block,
                                                    uint32_t k_valid,
                                                    bool     row0_valid,
                                                    bool     row1_valid) {
    uint32_t r0 = r / HTP_MM_HMX_TILE_N_ROWS;  // tile row index
    uint32_t r1 = r % HTP_MM_HMX_TILE_N_ROWS;  // intra-tile row idx

    const uint32_t n_tile_cols = k_block / HTP_MM_HMX_TILE_N_COLS;
    __fp16 * restrict tile_row = vtcm_dst + (size_t) r0 * n_tile_cols * HTP_MM_HMX_TILE_N_ELMS;

    const HVX_UVector * pv0 = row0_valid ? (const HVX_UVector *) row0 : NULL;
    const HVX_UVector * pv1 = row1_valid ? (const HVX_UVector *) row1 : NULL;

    uint32_t c = 0;
    for (; c + 64 <= k_valid; c += 64) {
        HVX_Vector     v0 = pv0 ? pv0[c / 64] : Q6_V_vzero();
        HVX_Vector     v1 = pv1 ? pv1[c / 64] : Q6_V_vzero();
        HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);

        uint32_t c0 = c / HTP_MM_HMX_TILE_N_COLS;

        HVX_Vector * tile0 = (HVX_Vector *) (tile_row + (size_t) c0 * HTP_MM_HMX_TILE_N_ELMS);
        HVX_Vector * tile1 = (HVX_Vector *) (tile_row + (size_t) (c0 + 1) * HTP_MM_HMX_TILE_N_ELMS);

        tile0[r1 / 2] = Q6_V_lo_W(vp);
        tile1[r1 / 2] = Q6_V_hi_W(vp);
    }
    // Tail: fewer than 64 valid columns left, plus the k_valid..k_block padding that HMX will
    // still multiply, so it has to be written as zeros.
    for (; c < k_block; c += 64) {
        HVX_Vector v0 = Q6_V_vzero();
        HVX_Vector v1 = Q6_V_vzero();

        if (c < k_valid) {
            uint32_t       rem  = k_valid - c;  // 1..63 valid f16 lanes
            HVX_VectorPred mask = Q6_Q_vsetq2_R(rem * sizeof(__fp16));
            if (pv0) {
                v0 = Q6_V_vmux_QVV(mask, pv0[c / 64], Q6_V_vzero());
            }
            if (pv1) {
                v1 = Q6_V_vmux_QVV(mask, pv1[c / 64], Q6_V_vzero());
            }
        }

        HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);

        uint32_t c0 = c / HTP_MM_HMX_TILE_N_COLS;

        HVX_Vector * tile0 = (HVX_Vector *) (tile_row + (size_t) c0 * HTP_MM_HMX_TILE_N_ELMS);
        tile0[r1 / 2]      = Q6_V_lo_W(vp);

        if (c0 + 1 < n_tile_cols) {
            HVX_Vector * tile1 = (HVX_Vector *) (tile_row + (size_t) (c0 + 1) * HTP_MM_HMX_TILE_N_ELMS);
            tile1[r1 / 2]      = Q6_V_hi_W(vp);
        }
    }
}

static void transfer_activation_row_pair_fp32_to_fp16_col_chunk(
        __fp16 *restrict vtcm_dst,
        const float *restrict row0, // offset by c_first
        const float *restrict row1, // offset by c_first
        uint32_t r,
        uint32_t k_block,
        uint32_t c_first,
        uint32_t c_len,
        uint32_t k_chunk_valid,
        bool row0_valid,
        bool row1_valid) {

    const uint32_t r0           = r / HTP_MM_HMX_TILE_N_ROWS;  // tile row index
    const uint32_t r1           = r % HTP_MM_HMX_TILE_N_ROWS;  // intra-tile row idx
    const uint32_t n_k_tiles    = k_block / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t c0_first     = c_first / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t n_c_tiles    = c_len / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64;
    HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + ((size_t) r0 * n_k_tiles + c0_first) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);
    const HVX_Vector v_zero = Q6_V_vzero();

    if (!row0_valid && !row1_valid) {
        #pragma unroll(4)
        for (uint32_t c0 = 0; c0 < n_c_tiles; ++c0) {
            *tile_ptr = v_zero;
            tile_ptr += tile_vstride;
        }
        return;
    }

    const uint32_t k_full = k_chunk_valid & ~31u;
    if (row0_valid && row1_valid) {
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < k_full; c += 32) {
            const HVX_Vector v0 = *(const HVX_Vector *) (row0 + c);
            const HVX_Vector v1 = *(const HVX_Vector *) (row1 + c);
            *tile_ptr = hvx_vec_f32_to_f16_shuff(v0, v1);
            tile_ptr += tile_vstride;
        }
    } else if (row0_valid) {
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < k_full; c += 32) {
            *tile_ptr = hvx_vec_f32_to_f16_shuff(*(const HVX_Vector *) (row0 + c), v_zero);
            tile_ptr += tile_vstride;
        }
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < k_full; c += 32) {
            *tile_ptr = hvx_vec_f32_to_f16_shuff(v_zero, *(const HVX_Vector *) (row1 + c));
            tile_ptr += tile_vstride;
        }
    }

    uint32_t c = k_full;
    if (c < k_chunk_valid) {
        HVX_Vector v0 = row0_valid ? *(const HVX_Vector *) (row0 + c) : v_zero;
        HVX_Vector v1 = row1_valid ? *(const HVX_Vector *) (row1 + c) : v_zero;
        const uint32_t rem = k_chunk_valid - c;
        const HVX_VectorPred mask = Q6_Q_vsetq2_R(rem * sizeof(float));
        v0 = Q6_V_vmux_QVV(mask, v0, v_zero);
        v1 = Q6_V_vmux_QVV(mask, v1, v_zero);
        *tile_ptr = hvx_vec_f32_to_f16_shuff(v0, v1);
        tile_ptr += tile_vstride;
        c += 32;
    }
    for (; c < c_len; c += 32) {
        *tile_ptr = v_zero;
        tile_ptr += tile_vstride;
    }
}

static inline uint32_t mmid_mod_ne11(uint32_t i1, uint32_t ne11, const struct fastdiv_values * ne11_div,
                                     bool ne11_pow2, uint32_t ne11_mask) {
    return ne11_pow2 ? (i1 & ne11_mask) : fastmodulo(i1, ne11, ne11_div);
}

// Convert F32 row pair [c_start, c_end) into HMX FP16 tiles.
// Marked noinline to prevent spill amplification in gathered / DMA transfer loops, and
// unroll disabled so hexagon-clang 21 uses a clean 1x software-pipelined hardware loop.
static __attribute__((noinline)) HVX_Vector * hvx_f32_pair_to_f16_span(
        HVX_Vector * restrict tile_ptr,
        uint32_t tile_vstride,
        const float * restrict row0_ptr,
        const float * restrict row1_ptr,
        uint32_t c_start,
        uint32_t c_end) {
    #pragma clang loop unroll(disable)
    for (uint32_t c = c_start; c < c_end; c += 32) {
        HVX_Vector v0 = *(const HVX_Vector *)(row0_ptr + c);
        HVX_Vector v1 = *(const HVX_Vector *)(row1_ptr + c);
        *tile_ptr = hvx_vec_f32_to_f16_shuff(v0, v1);
        tile_ptr += tile_vstride;
    }
    return tile_ptr;
}

static __attribute__((noinline)) void hvx_f32_pair_to_f16_tail_pad(
        HVX_Vector * restrict tile_ptr,
        uint32_t tile_vstride,
        const float * restrict row0_ptr,
        const float * restrict row1_ptr,
        uint32_t k_full,
        uint32_t k_valid,
        uint32_t k_block) {
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t c = k_full;
    const uint32_t rem = (k_valid > k_full) ? (k_valid - k_full) : 0u;
    if (rem > 0u) {
        HVX_Vector v0 = *(const HVX_Vector *)(row0_ptr + k_full);
        HVX_Vector v1 = *(const HVX_Vector *)(row1_ptr + k_full);
        const HVX_VectorPred mask = Q6_Q_vsetq2_R(rem * (uint32_t) sizeof(float));
        v0 = Q6_V_vmux_QVV(mask, v0, v_zero);
        v1 = Q6_V_vmux_QVV(mask, v1, v_zero);
        *tile_ptr = hvx_vec_f32_to_f16_shuff(v0, v1);
        tile_ptr += tile_vstride;
        c += 32u;
    }
    for (; c < k_block; c += 32u) {
        *tile_ptr = v_zero;
        tile_ptr += tile_vstride;
    }
}

static __attribute__((noinline)) void hvx_f32_single_to_f16_row(
        HVX_Vector * restrict tile_ptr,
        uint32_t tile_vstride,
        const float * restrict row0_ptr,
        uint32_t k_full,
        uint32_t k_valid,
        uint32_t k_block) {
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t c = 0u;
    #pragma clang loop unroll(disable)
    for (; c < k_full; c += 32u) {
        HVX_Vector v0 = *(const HVX_Vector *)(row0_ptr + c);
        *tile_ptr = hvx_vec_f32_to_f16_shuff(v0, v_zero);
        tile_ptr += tile_vstride;
    }
    if (c < k_block) {
        const uint32_t rem = (k_valid > c) ? (k_valid - c) : 0u;
        if (rem > 0u) {
            HVX_Vector v0 = *(const HVX_Vector *)(row0_ptr + c);
            const HVX_VectorPred mask = Q6_Q_vsetq2_R(rem * (uint32_t) sizeof(float));
            v0 = Q6_V_vmux_QVV(mask, v0, v_zero);
            *tile_ptr = hvx_vec_f32_to_f16_shuff(v0, v_zero);
            tile_ptr += tile_vstride;
            c += 32u;
        }
        for (; c < k_block; c += 32u) {
            *tile_ptr = v_zero;
            tile_ptr += tile_vstride;
        }
    }
}

static void transfer_activation_chunk_fp32_to_fp16_gathered(
            __fp16 *restrict vtcm_dst,
            const float *restrict src,
            uint32_t start_row,
            uint32_t vtcm_start_row,
            uint32_t n_rows,
            uint32_t write_rows,
            uint32_t k_block,
            const struct mmid_row_mapping *matrix_rows,
            uint32_t cur_a,
            uint32_t mapping_stride,
            uint32_t ne11,
            const struct fastdiv_values * ne11_div,
            size_t nb11,
            size_t nb12,
            uint32_t k_valid) {
    const uint32_t n_rows_pairs = n_rows & ~1u;
    const uint32_t n_k_tiles    = k_block / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64; // HVX vectors per 32x32 fp16 tile (16)
    const bool     ne11_pow2    = (ne11 & (ne11 - 1u)) == 0;
    const uint32_t ne11_mask    = ne11 - 1u;
    const uint32_t k_full       = k_valid & ~31u;
    const uint32_t k_half       = (k_full >> 1) & ~31u;
    const size_t   pf_bytes     = (size_t) k_valid * sizeof(float);

    uint32_t r = 0;

    for (r = 0; r < n_rows_pairs; r += 2) {
        uint32_t r_idx0 = start_row + r + 0;
        uint32_t r_idx1 = start_row + r + 1;
        uint32_t lr = vtcm_start_row + r;           // vtcm-local row
        uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;  // tile row index
        uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;  // intra-tile row idx

        struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + r_idx0];
        struct mmid_row_mapping mapping1 = matrix_rows[cur_a * mapping_stride + r_idx1];

        uint32_t i11_0 = mmid_mod_ne11(mapping0.i1, ne11, ne11_div, ne11_pow2, ne11_mask);
        uint32_t i11_1 = mmid_mod_ne11(mapping1.i1, ne11, ne11_div, ne11_pow2, ne11_mask);

        const float * restrict row0_ptr = (const float *) ((const uint8_t *) src + i11_0 * nb11 + mapping0.i2 * nb12);
        const float * restrict row1_ptr = (const float *) ((const uint8_t *) src + i11_1 * nb11 + mapping1.i2 * nb12);

        const uint8_t * pf_row0 = NULL;
        const uint8_t * pf_row1 = NULL;
        if (r + 2 < n_rows_pairs) {
            struct mmid_row_mapping mp0 = matrix_rows[cur_a * mapping_stride + (start_row + r + 2)];
            struct mmid_row_mapping mp1 = matrix_rows[cur_a * mapping_stride + (start_row + r + 3)];
            uint32_t pi0 = mmid_mod_ne11(mp0.i1, ne11, ne11_div, ne11_pow2, ne11_mask);
            uint32_t pi1 = mmid_mod_ne11(mp1.i1, ne11, ne11_div, ne11_pow2, ne11_mask);
            pf_row0 = (const uint8_t *) src + pi0 * nb11 + mp0.i2 * nb12;
            pf_row1 = (const uint8_t *) src + pi1 * nb11 + mp1.i2 * nb12;
        }

        HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);

        uint32_t c = 0;
        if (pf_row0 && k_half > 0) {
            // Stagger next-pair L2 prefetches across the two halves so the single
            // per-thread L2fetch engine completes pf_row0 before starting pf_row1.
            hex_l2fetch_block(pf_row0, pf_bytes);
            tile_ptr = hvx_f32_pair_to_f16_span(tile_ptr, tile_vstride, row0_ptr, row1_ptr, 0, k_half);
            hex_l2fetch_block(pf_row1, pf_bytes);
            c = k_half;
        } else if (pf_row0) {
            hex_l2fetch_block(pf_row0, pf_bytes);
        }
        tile_ptr = hvx_f32_pair_to_f16_span(tile_ptr, tile_vstride, row0_ptr, row1_ptr, c, k_full);
        if (k_full < k_block) {
            hvx_f32_pair_to_f16_tail_pad(tile_ptr, tile_vstride, row0_ptr, row1_ptr, k_full, k_valid, k_block);
        }
    }

    if (r < n_rows) {
        // At most one odd trailing valid row (row0_valid = true, row1_valid = false).
        uint32_t lr = vtcm_start_row + r;
        uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;

        struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + (start_row + r)];
        uint32_t i11_0 = mmid_mod_ne11(mapping0.i1, ne11, ne11_div, ne11_pow2, ne11_mask);
        const float *row0_ptr = (const float *) ((const uint8_t *) src + i11_0 * nb11 + mapping0.i2 * nb12);

        HVX_Vector *tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);
        hvx_f32_single_to_f16_row(tile_ptr, tile_vstride, row0_ptr, k_full, k_valid, k_block);
        r += 2;
    }

    const HVX_Vector v_zero = Q6_V_vzero();
    for (; r < write_rows; r += 2) {
        uint32_t lr = vtcm_start_row + r;
        uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;
        HVX_Vector *tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);
        #pragma unroll(4)
        for (uint32_t c0 = 0; c0 < n_k_tiles; ++c0) {
            *tile_ptr = v_zero;
            tile_ptr += tile_vstride;
        }
    }
}

static void transfer_activation_chunk_fp32_to_fp16_gathered_flat(
            __fp16 *restrict vtcm_dst,
            const float *restrict src,
            uint32_t start_row,
            uint32_t vtcm_start_row,
            uint32_t n_rows,
            uint32_t write_rows,
            uint32_t k_block,
            const struct mmid_row_mapping *matrix_rows,
            uint32_t cur_a,
            uint32_t mapping_stride,
            size_t nb12,
            uint32_t k_valid) {
    const uint32_t n_rows_pairs = n_rows & ~1u;
    const uint32_t n_k_tiles    = k_block / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64;
    const uint32_t k_full       = k_valid & ~31u;
    const uint32_t k_half       = (k_full >> 1) & ~31u;
    const size_t   pf_bytes     = (size_t) k_valid * sizeof(float);

    uint32_t r = 0;

    for (r = 0; r < n_rows_pairs; r += 2) {
        uint32_t r_idx0 = start_row + r + 0;
        uint32_t r_idx1 = start_row + r + 1;
        uint32_t lr = vtcm_start_row + r;           // vtcm-local row
        uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;  // tile row index
        uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;  // intra-tile row idx

        struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + r_idx0];
        struct mmid_row_mapping mapping1 = matrix_rows[cur_a * mapping_stride + r_idx1];

        const float * restrict row0_ptr = (const float *) ((const uint8_t *) src + mapping0.i2 * nb12);
        const float * restrict row1_ptr = (const float *) ((const uint8_t *) src + mapping1.i2 * nb12);
        const uint8_t * pf_row0 = NULL;
        const uint8_t * pf_row1 = NULL;
        if (r + 2 < n_rows_pairs) {
            struct mmid_row_mapping mp0 = matrix_rows[cur_a * mapping_stride + (start_row + r + 2)];
            struct mmid_row_mapping mp1 = matrix_rows[cur_a * mapping_stride + (start_row + r + 3)];
            pf_row0 = (const uint8_t *) src + mp0.i2 * nb12;
            pf_row1 = (const uint8_t *) src + mp1.i2 * nb12;
        }

        HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);

        uint32_t c = 0;
        if (pf_row0 && k_half > 0) {
            hex_l2fetch_block(pf_row0, pf_bytes);
            tile_ptr = hvx_f32_pair_to_f16_span(tile_ptr, tile_vstride, row0_ptr, row1_ptr, 0, k_half);
            hex_l2fetch_block(pf_row1, pf_bytes);
            c = k_half;
        } else if (pf_row0) {
            hex_l2fetch_block(pf_row0, pf_bytes);
        }
        tile_ptr = hvx_f32_pair_to_f16_span(tile_ptr, tile_vstride, row0_ptr, row1_ptr, c, k_full);
        if (k_full < k_block) {
            hvx_f32_pair_to_f16_tail_pad(tile_ptr, tile_vstride, row0_ptr, row1_ptr, k_full, k_valid, k_block);
        }
    }

    if (r < n_rows) {
        uint32_t lr = vtcm_start_row + r;
        uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;

        struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + (start_row + r)];
        const float *row0_ptr = (const float *) ((const uint8_t *) src + mapping0.i2 * nb12);

        HVX_Vector *tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);
        hvx_f32_single_to_f16_row(tile_ptr, tile_vstride, row0_ptr, k_full, k_valid, k_block);
        r += 2;
    }

    const HVX_Vector v_zero = Q6_V_vzero();
    for (; r < write_rows; r += 2) {
        uint32_t lr = vtcm_start_row + r;
        uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;
        HVX_Vector *tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);
        #pragma unroll(4)
        for (uint32_t c0 = 0; c0 < n_k_tiles; ++c0) {
            *tile_ptr = v_zero;
            tile_ptr += tile_vstride;
        }
    }
}

// Bit-exact match with hvx_swiglu_f32_vec in glu-ops.c:
// swiglu(x0, x1) = x0 * fast_sigmoid_guard(x0) * x1
static inline HVX_Vector hvx_vec_swiglu_f32(
        HVX_Vector x0, HVX_Vector x1,
        HVX_Vector v_one, HVX_Vector v_max_exp, HVX_Vector v_min_exp) {
    HVX_Vector sig = hvx_vec_fast_sigmoid_f32_guard(x0, v_one, v_max_exp, v_min_exp);
    HVX_Vector v1  = hvx_vec_mul_f32_f32(x0, sig);
    return hvx_vec_mul_f32_f32(v1, x1);
}

// Zero-spill 2-row interleaved fast SwiGLU for FP16 HMX tiles (Padé + pure-Vqf32 2-it NR).
static inline void hvx_vec_swiglu_f32_x2_fast(
        HVX_Vector g0, HVX_Vector u0, HVX_Vector g1, HVX_Vector u1,
        HVX_Vector * out0, HVX_Vector * out1) {
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    const HVX_Vector v_hl2     = hvx_vec_splat_f32(0.5f * 1.442695022f);
    const HVX_Vector v_c2      = Q6_V_vsplat_R(FAST_SIGMOID_C2);
    const HVX_Vector v_l2      = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector v_c1      = Q6_V_vsplat_R(FAST_SIGMOID_C1);
    const HVX_Vector v_magic   = Q6_V_vsplat_R(0x7EEEEBB3);

    HVX_Vector c0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g0, v_min_exp), v_max_exp);
    HVX_Vector c1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g1, v_min_exp), v_max_exp);

    HVX_Vector s0 = Q6_Vqf32_vmpy_VsfVsf(c0, v_hl2);
    HVX_Vector s1 = Q6_Vqf32_vmpy_VsfVsf(c1, v_hl2);

    HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(s0));
    HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(s1));

    HVX_Vector x0 = Q6_Vqf32_vsub_Vqf32Vsf(s0, Q6_Vsf_equals_Vw(i0));
    HVX_Vector x1 = Q6_Vqf32_vsub_Vqf32Vsf(s1, Q6_Vsf_equals_Vw(i1));

    HVX_Vector xx0 = Q6_Vqf32_vmpy_Vqf32Vqf32(x0, x0);
    HVX_Vector xx1 = Q6_Vqf32_vmpy_Vqf32Vqf32(x1, x1);

    HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx0), v_c2), v_l2);
    HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx1), v_c2), v_l2);

    HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x0), v_c1), xx0), x0);
    HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x1), v_c1), xx1), x1);

    HVX_Vector p0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, a0)), i0, 24);
    HVX_Vector p1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b1, a1)), i1, 24);

    HVX_Vector d0_qf = Q6_Vqf32_vsub_VsfVsf(p0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0)));
    HVX_Vector d1_qf = Q6_Vqf32_vsub_VsfVsf(p1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1)));

    HVX_Vector r0 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d0_qf)), Q6_V_vzero());
    HVX_Vector r1 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d1_qf)), Q6_V_vzero());

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        HVX_Vector rd0 = Q6_Vqf32_vmpy_Vqf32Vqf32(r0, d0_qf);
        HVX_Vector rd1 = Q6_Vqf32_vmpy_Vqf32Vqf32(r1, d1_qf);
        r0 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r0, r0), Q6_Vqf32_vmpy_Vqf32Vqf32(r0, rd0));
        r1 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r1, r1), Q6_Vqf32_vmpy_Vqf32Vqf32(r1, rd1));
    }

    HVX_Vector gu0  = Q6_Vqf32_vmpy_VsfVsf(g0, u0);
    HVX_Vector gu1  = Q6_Vqf32_vmpy_VsfVsf(g1, u1);
    HVX_Vector sig0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(p0, Q6_V_vzero()), r0);
    HVX_Vector sig1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(p1, Q6_V_vzero()), r1);
    *out0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(gu0, sig0));
    *out1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(gu1, sig1));
}

static __attribute__((noinline)) HVX_Vector * hvx_swiglu_pair_f32_to_f16_span(
        HVX_Vector * restrict tile_ptr,
        uint32_t tile_vstride,
        const HVX_Vector * restrict g_row0,
        const HVX_Vector * restrict u_row0,
        const HVX_Vector * restrict g_row1,
        const HVX_Vector * restrict u_row1,
        uint32_t v_start,
        uint32_t v_end) {
    #pragma clang loop unroll(disable)
    #pragma clang loop pipeline(disable)
    for (uint32_t iv = v_start; iv < v_end; ++iv) {
        HVX_Vector v0, v1;
        hvx_vec_swiglu_f32_x2_fast(g_row0[iv], u_row0[iv], g_row1[iv], u_row1[iv], &v0, &v1);
        *tile_ptr = hvx_vec_f32_to_f16_shuff(v0, v1);
        tile_ptr += tile_vstride;
    }
    return tile_ptr;
}

static __attribute__((noinline)) void hvx_swiglu_pair_f32_to_f16_tail(
        HVX_Vector * restrict tile_ptr,
        const float * restrict g_row0,
        const float * restrict u_row0,
        const float * restrict g_row1,
        const float * restrict u_row1,
        uint32_t c,
        uint32_t k_valid) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const uint32_t rem = (k_valid > c) ? (k_valid - c) : 0u;
    const HVX_VectorPred mask = Q6_Q_vsetq2_R(rem > 0u ? rem * (uint32_t) sizeof(float) : 0u);
    const HVX_Vector g0 = Q6_V_vmux_QVV(mask, *(const HVX_Vector *) (g_row0 + c), v_zero);
    const HVX_Vector u0 = Q6_V_vmux_QVV(mask, *(const HVX_Vector *) (u_row0 + c), v_zero);
    const HVX_Vector g1 = Q6_V_vmux_QVV(mask, *(const HVX_Vector *) (g_row1 + c), v_zero);
    const HVX_Vector u1 = Q6_V_vmux_QVV(mask, *(const HVX_Vector *) (u_row1 + c), v_zero);

    HVX_Vector v0, v1;
    hvx_vec_swiglu_f32_x2_fast(g0, u0, g1, u1, &v0, &v1);
    v0 = Q6_V_vmux_QVV(mask, v0, v_zero);
    v1 = Q6_V_vmux_QVV(mask, v1, v_zero);
    *tile_ptr = hvx_vec_f32_to_f16_shuff(v0, v1);
}

static __attribute__((noinline)) void hvx_swiglu_single_f32_to_f16_row(
        HVX_Vector * restrict tile_ptr,
        uint32_t tile_vstride,
        const float * restrict g_row0,
        const float * restrict u_row0,
        uint32_t k_valid,
        uint32_t k_block) {
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    const HVX_Vector v_zero    = Q6_V_vzero();

    uint32_t c = 0u;
    #pragma clang loop unroll(disable)
    for (; c + 32u <= k_valid; c += 32u) {
        HVX_Vector g0 = *(const HVX_Vector *) (g_row0 + c);
        HVX_Vector u0 = *(const HVX_Vector *) (u_row0 + c);
        HVX_Vector v0 = hvx_vec_swiglu_f32(g0, u0, v_one, v_max_exp, v_min_exp);
        *tile_ptr = hvx_vec_f32_to_f16_shuff(v0, v_zero);
        tile_ptr += tile_vstride;
    }
    if (c < k_block) {
        const uint32_t rem = (k_valid > c) ? (k_valid - c) : 0u;
        const HVX_VectorPred mask = Q6_Q_vsetq2_R(rem > 0u ? rem * (uint32_t) sizeof(float) : 0u);
        HVX_Vector g0 = Q6_V_vmux_QVV(mask, *(const HVX_Vector *) (g_row0 + c), v_zero);
        HVX_Vector u0 = Q6_V_vmux_QVV(mask, *(const HVX_Vector *) (u_row0 + c), v_zero);
        HVX_Vector v0 = Q6_V_vmux_QVV(mask, hvx_vec_swiglu_f32(g0, u0, v_one, v_max_exp, v_min_exp), v_zero);
        *tile_ptr = hvx_vec_f32_to_f16_shuff(v0, v_zero);
    }
}

static void transfer_activation_chunk_fp32_swiglu_to_fp16_gathered(
            __fp16 *restrict vtcm_dst,
            const float *restrict src_gate,
            const float *restrict src_up,
            uint32_t start_row,
            uint32_t vtcm_start_row,
            uint32_t n_rows,
            uint32_t write_rows,
            uint32_t k_block,
            const struct mmid_row_mapping *matrix_rows,
            uint32_t cur_a,
            uint32_t mapping_stride,
            uint32_t ne11,
            const struct fastdiv_values * ne11_div,
            size_t gate_nb1,
            size_t gate_nb2,
            size_t up_nb1,
            size_t up_nb2,
            uint32_t k_valid) {
    const uint32_t n_rows_pairs = n_rows & ~1u;
    const uint32_t n_k_tiles    = k_block / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64;
    const bool     ne11_pow2    = (ne11 & (ne11 - 1u)) == 0;
    const uint32_t ne11_mask    = ne11 - 1u;
    const uint32_t nvec_full    = k_valid / 32u;
    const uint32_t nvec_q       = nvec_full / 4u;
    const size_t   pf_bytes     = (size_t) k_valid * sizeof(float);

    uint32_t r = 0;

    for (r = 0; r < n_rows_pairs; r += 2) {
        uint32_t r_idx0 = start_row + r + 0;
        uint32_t r_idx1 = start_row + r + 1;
        uint32_t lr = vtcm_start_row + r;
        uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;

        struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + r_idx0];
        struct mmid_row_mapping mapping1 = matrix_rows[cur_a * mapping_stride + r_idx1];

        uint32_t i11_0 = mmid_mod_ne11(mapping0.i1, ne11, ne11_div, ne11_pow2, ne11_mask);
        uint32_t i11_1 = mmid_mod_ne11(mapping1.i1, ne11, ne11_div, ne11_pow2, ne11_mask);

        const float * restrict g_row0 = (const float *) ((const uint8_t *) src_gate + i11_0 * gate_nb1 + mapping0.i2 * gate_nb2);
        const float * restrict g_row1 = (const float *) ((const uint8_t *) src_gate + i11_1 * gate_nb1 + mapping1.i2 * gate_nb2);
        const float * restrict u_row0 = (const float *) ((const uint8_t *) src_up   + i11_0 * up_nb1   + mapping0.i2 * up_nb2);
        const float * restrict u_row1 = (const float *) ((const uint8_t *) src_up   + i11_1 * up_nb1   + mapping1.i2 * up_nb2);

        HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);

        if (r + 2 < n_rows_pairs && nvec_q > 0) {
            struct mmid_row_mapping mp0 = matrix_rows[cur_a * mapping_stride + (start_row + r + 2)];
            struct mmid_row_mapping mp1 = matrix_rows[cur_a * mapping_stride + (start_row + r + 3)];
            uint32_t pi11_0 = mmid_mod_ne11(mp0.i1, ne11, ne11_div, ne11_pow2, ne11_mask);
            uint32_t pi11_1 = mmid_mod_ne11(mp1.i1, ne11, ne11_div, ne11_pow2, ne11_mask);
            const uint8_t * pf_g0 = (const uint8_t *) src_gate + pi11_0 * gate_nb1 + mp0.i2 * gate_nb2;
            const uint8_t * pf_u0 = (const uint8_t *) src_up   + pi11_0 * up_nb1   + mp0.i2 * up_nb2;
            const uint8_t * pf_g1 = (const uint8_t *) src_gate + pi11_1 * gate_nb1 + mp1.i2 * gate_nb2;
            const uint8_t * pf_u1 = (const uint8_t *) src_up   + pi11_1 * up_nb1   + mp1.i2 * up_nb2;

            hex_l2fetch_block(pf_g0, pf_bytes);
            tile_ptr = hvx_swiglu_pair_f32_to_f16_span(tile_ptr, tile_vstride, (const HVX_Vector *) g_row0, (const HVX_Vector *) u_row0, (const HVX_Vector *) g_row1, (const HVX_Vector *) u_row1, 0, nvec_q);
            hex_l2fetch_block(pf_u0, pf_bytes);
            tile_ptr = hvx_swiglu_pair_f32_to_f16_span(tile_ptr, tile_vstride, (const HVX_Vector *) g_row0, (const HVX_Vector *) u_row0, (const HVX_Vector *) g_row1, (const HVX_Vector *) u_row1, nvec_q, 2u * nvec_q);
            hex_l2fetch_block(pf_g1, pf_bytes);
            tile_ptr = hvx_swiglu_pair_f32_to_f16_span(tile_ptr, tile_vstride, (const HVX_Vector *) g_row0, (const HVX_Vector *) u_row0, (const HVX_Vector *) g_row1, (const HVX_Vector *) u_row1, 2u * nvec_q, 3u * nvec_q);
            hex_l2fetch_block(pf_u1, pf_bytes);
            tile_ptr = hvx_swiglu_pair_f32_to_f16_span(tile_ptr, tile_vstride, (const HVX_Vector *) g_row0, (const HVX_Vector *) u_row0, (const HVX_Vector *) g_row1, (const HVX_Vector *) u_row1, 3u * nvec_q, nvec_full);
        } else {
            tile_ptr = hvx_swiglu_pair_f32_to_f16_span(tile_ptr, tile_vstride, (const HVX_Vector *) g_row0, (const HVX_Vector *) u_row0, (const HVX_Vector *) g_row1, (const HVX_Vector *) u_row1, 0, nvec_full);
        }

        uint32_t c = nvec_full * 32u;
        if (c < k_block) {
            hvx_swiglu_pair_f32_to_f16_tail(tile_ptr, g_row0, u_row0, g_row1, u_row1, c, k_valid);
        }
    }

    if (r < n_rows) {
        uint32_t lr = vtcm_start_row + r;
        uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;

        struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + (start_row + r)];
        uint32_t i11_0 = mmid_mod_ne11(mapping0.i1, ne11, ne11_div, ne11_pow2, ne11_mask);
        const float * restrict g_row0 = (const float *) ((const uint8_t *) src_gate + i11_0 * gate_nb1 + mapping0.i2 * gate_nb2);
        const float * restrict u_row0 = (const float *) ((const uint8_t *) src_up   + i11_0 * up_nb1   + mapping0.i2 * up_nb2);

        HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);
        hvx_swiglu_single_f32_to_f16_row(tile_ptr, tile_vstride, g_row0, u_row0, k_valid, k_block);
        r += 2;
    }

    const HVX_Vector v_zero = Q6_V_vzero();
    for (; r < write_rows; r += 2) {
        uint32_t lr = vtcm_start_row + r;
        uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;
        HVX_Vector *tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);
        #pragma unroll(4)
        for (uint32_t c0 = 0; c0 < n_k_tiles; ++c0) {
            *tile_ptr = v_zero;
            tile_ptr += tile_vstride;
        }
    }
}

static void transfer_activation_chunk_fp32_swiglu_to_fp16_gathered_flat(
            __fp16 *restrict vtcm_dst,
            const float *restrict src_gate,
            const float *restrict src_up,
            uint32_t start_row,
            uint32_t vtcm_start_row,
            uint32_t n_rows,
            uint32_t write_rows,
            uint32_t k_block,
            const struct mmid_row_mapping *matrix_rows,
            uint32_t cur_a,
            uint32_t mapping_stride,
            size_t gate_nb2,
            size_t up_nb2,
            uint32_t k_valid) {
    const uint32_t n_rows_pairs = n_rows & ~1u;
    const uint32_t n_k_tiles    = k_block / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64;
    const uint32_t nvec_full    = k_valid / 32u;
    const uint32_t nvec_q       = nvec_full / 4u;
    const size_t   pf_bytes     = (size_t) k_valid * sizeof(float);

    uint32_t r = 0;

    for (r = 0; r < n_rows_pairs; r += 2) {
        uint32_t r_idx0 = start_row + r + 0;
        uint32_t r_idx1 = start_row + r + 1;
        uint32_t lr = vtcm_start_row + r;
        uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;

        struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + r_idx0];
        struct mmid_row_mapping mapping1 = matrix_rows[cur_a * mapping_stride + r_idx1];

        const float * restrict g_row0 = (const float *) ((const uint8_t *) src_gate + mapping0.i2 * gate_nb2);
        const float * restrict g_row1 = (const float *) ((const uint8_t *) src_gate + mapping1.i2 * gate_nb2);
        const float * restrict u_row0 = (const float *) ((const uint8_t *) src_up   + mapping0.i2 * up_nb2);
        const float * restrict u_row1 = (const float *) ((const uint8_t *) src_up   + mapping1.i2 * up_nb2);

        HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);

        if (r + 2 < n_rows_pairs && nvec_q > 0) {
            struct mmid_row_mapping mp0 = matrix_rows[cur_a * mapping_stride + (start_row + r + 2)];
            struct mmid_row_mapping mp1 = matrix_rows[cur_a * mapping_stride + (start_row + r + 3)];
            const uint8_t * pf_g0 = (const uint8_t *) src_gate + mp0.i2 * gate_nb2;
            const uint8_t * pf_u0 = (const uint8_t *) src_up   + mp0.i2 * up_nb2;
            const uint8_t * pf_g1 = (const uint8_t *) src_gate + mp1.i2 * gate_nb2;
            const uint8_t * pf_u1 = (const uint8_t *) src_up   + mp1.i2 * up_nb2;

            hex_l2fetch_block(pf_g0, pf_bytes);
            tile_ptr = hvx_swiglu_pair_f32_to_f16_span(tile_ptr, tile_vstride, (const HVX_Vector *) g_row0, (const HVX_Vector *) u_row0, (const HVX_Vector *) g_row1, (const HVX_Vector *) u_row1, 0, nvec_q);
            hex_l2fetch_block(pf_u0, pf_bytes);
            tile_ptr = hvx_swiglu_pair_f32_to_f16_span(tile_ptr, tile_vstride, (const HVX_Vector *) g_row0, (const HVX_Vector *) u_row0, (const HVX_Vector *) g_row1, (const HVX_Vector *) u_row1, nvec_q, 2u * nvec_q);
            hex_l2fetch_block(pf_g1, pf_bytes);
            tile_ptr = hvx_swiglu_pair_f32_to_f16_span(tile_ptr, tile_vstride, (const HVX_Vector *) g_row0, (const HVX_Vector *) u_row0, (const HVX_Vector *) g_row1, (const HVX_Vector *) u_row1, 2u * nvec_q, 3u * nvec_q);
            hex_l2fetch_block(pf_u1, pf_bytes);
            tile_ptr = hvx_swiglu_pair_f32_to_f16_span(tile_ptr, tile_vstride, (const HVX_Vector *) g_row0, (const HVX_Vector *) u_row0, (const HVX_Vector *) g_row1, (const HVX_Vector *) u_row1, 3u * nvec_q, nvec_full);
        } else {
            tile_ptr = hvx_swiglu_pair_f32_to_f16_span(tile_ptr, tile_vstride, (const HVX_Vector *) g_row0, (const HVX_Vector *) u_row0, (const HVX_Vector *) g_row1, (const HVX_Vector *) u_row1, 0, nvec_full);
        }

        uint32_t c = nvec_full * 32u;
        if (c < k_block) {
            hvx_swiglu_pair_f32_to_f16_tail(tile_ptr, g_row0, u_row0, g_row1, u_row1, c, k_valid);
        }
    }

    if (r < n_rows) {
        uint32_t lr = vtcm_start_row + r;
        uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;

        struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + (start_row + r)];
        const float * restrict g_row0 = (const float *) ((const uint8_t *) src_gate + mapping0.i2 * gate_nb2);
        const float * restrict u_row0 = (const float *) ((const uint8_t *) src_up   + mapping0.i2 * up_nb2);

        HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);
        hvx_swiglu_single_f32_to_f16_row(tile_ptr, tile_vstride, g_row0, u_row0, k_valid, k_block);
        r += 2;
    }

    const HVX_Vector v_zero = Q6_V_vzero();
    for (; r < write_rows; r += 2) {
        uint32_t lr = vtcm_start_row + r;
        uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;
        HVX_Vector *tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);
        #pragma unroll(4)
        for (uint32_t c0 = 0; c0 < n_k_tiles; ++c0) {
            *tile_ptr = v_zero;
            tile_ptr += tile_vstride;
        }
    }
}

// Pure VTCM-to-VTCM gather from pre-converted FP16 activation cache [n_tokens, k_block] into HMX tiles.
// Eliminates redundant DDR reads and F32->FP16 conversions across all active MoE experts (e.g. 8x reuse on gate+up).
static void transfer_activation_chunk_fp16_cached_gathered_flat(
            __fp16 * restrict vtcm_dst,
            const __fp16 * restrict vtcm_src_f16,
            uint32_t start_row,
            uint32_t vtcm_start_row,
            uint32_t n_rows,
            uint32_t write_rows,
            uint32_t k_block,
            const struct mmid_row_mapping * matrix_rows,
            uint32_t cur_a,
            uint32_t mapping_stride) {
    const uint32_t n_rows_pairs = n_rows & ~1u;
    const uint32_t n_k_tiles    = k_block / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t n_k_pairs    = k_block / 64u;
    const uint32_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64;
    const uint32_t tile_vstep2  = 2u * tile_vstride;

    uint32_t r = 0;
    for (r = 0; r < n_rows_pairs; r += 2) {
        const uint32_t lr = vtcm_start_row + r;
        const uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        const uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;

        const struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + (start_row + r + 0)];
        const struct mmid_row_mapping mapping1 = matrix_rows[cur_a * mapping_stride + (start_row + r + 1)];

        const HVX_Vector * restrict a0 = (const HVX_Vector *) (vtcm_src_f16 + (size_t) mapping0.i2 * k_block);
        const HVX_Vector * restrict a1 = (const HVX_Vector *) (vtcm_src_f16 + (size_t) mapping1.i2 * k_block);
        HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);

        #pragma unroll(4)
        for (uint32_t c = 0; c < n_k_pairs; ++c) {
            const HVX_VectorPair vp = Q6_W_vshuff_VVR(a1[c], a0[c], -2);
            tile_ptr[0]             = Q6_V_lo_W(vp);
            tile_ptr[tile_vstride]  = Q6_V_hi_W(vp);
            tile_ptr               += tile_vstep2;
        }
    }

    const HVX_Vector v_zero = Q6_V_vzero();
    if (r < n_rows) {
        const uint32_t lr = vtcm_start_row + r;
        const uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        const uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;

        const struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + (start_row + r)];
        const HVX_Vector * restrict a0 = (const HVX_Vector *) (vtcm_src_f16 + (size_t) mapping0.i2 * k_block);
        HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);

        #pragma unroll(4)
        for (uint32_t c = 0; c < n_k_pairs; ++c) {
            const HVX_VectorPair vp = Q6_W_vshuff_VVR(v_zero, a0[c], -2);
            tile_ptr[0]             = Q6_V_lo_W(vp);
            tile_ptr[tile_vstride]  = Q6_V_hi_W(vp);
            tile_ptr               += tile_vstep2;
        }
        r += 2;
    }

    for (; r < write_rows; r += 2) {
        const uint32_t lr = vtcm_start_row + r;
        const uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        const uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;
        HVX_Vector * tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);
        #pragma unroll(4)
        for (uint32_t c0 = 0; c0 < n_k_tiles; ++c0) {
            *tile_ptr = v_zero;
            tile_ptr += tile_vstride;
        }
    }
}

// Convert one F32 vector pair (64 floats) into one FP16 HVX vector (64 fp16), zero-padding past k_valid.
static inline HVX_Vector hmx_load_f32_64_to_f16(const float * restrict src_row, uint32_t c_elem, uint32_t k_valid, HVX_Vector v_zero) {
    const HVX_Vector * restrict p_f32 = (const HVX_Vector *) __builtin_assume_aligned(src_row, 128);
    if (c_elem + 64u <= k_valid) {
        return hvx_vec_f32_to_f16(p_f32[c_elem / 32u], p_f32[c_elem / 32u + 1u]);
    }
    HVX_Vector v0 = v_zero;
    HVX_Vector v1 = v_zero;
    if (c_elem < k_valid) {
        const uint32_t rem0 = MIN(32u, k_valid - c_elem);
        if (rem0 == 32u) {
            v0 = p_f32[c_elem / 32u];
        } else {
            const HVX_VectorPred m0 = Q6_Q_vsetq2_R(rem0 * (uint32_t) sizeof(float));
            v0 = Q6_V_vmux_QVV(m0, p_f32[c_elem / 32u], v_zero);
        }
    }
    if (c_elem + 32u < k_valid) {
        const uint32_t rem1 = MIN(32u, k_valid - (c_elem + 32u));
        if (rem1 == 32u) {
            v1 = p_f32[c_elem / 32u + 1u];
        } else {
            const HVX_VectorPred m1 = Q6_Q_vsetq2_R(rem1 * (uint32_t) sizeof(float));
            v1 = Q6_V_vmux_QVV(m1, p_f32[c_elem / 32u + 1u], v_zero);
        }
    }
    return hvx_vec_f32_to_f16(v0, v1);
}

// Mixed partial-VTCM-cache + DDR-F32 gather for ne11==1 routed matmuls on 8 MiB VTCM (v79/v81).
// Tokens [0, cache_n_tokens) are read directly from VTCM FP16; remaining tokens convert from DDR F32
// using identical hvx_vec_f32_to_f16 arithmetic (0 bitwise difference vs full cache).
static __attribute__((noinline)) void transfer_activation_chunk_fp16_mixed_gathered_flat(
            __fp16 * restrict vtcm_dst,
            const __fp16 * restrict vtcm_src_f16,
            uint32_t cache_n_tokens,
            const float * restrict src,
            uint32_t start_row,
            uint32_t vtcm_start_row,
            uint32_t n_rows,
            uint32_t write_rows,
            uint32_t k_block,
            const struct mmid_row_mapping * matrix_rows,
            uint32_t cur_a,
            uint32_t mapping_stride,
            size_t nb12,
            uint32_t k_valid) {
    const uint32_t n_rows_pairs = n_rows & ~1u;
    const uint32_t n_k_tiles    = k_block / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t n_k_pairs    = k_block / 64u;
    const uint32_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64;
    const uint32_t tile_vstep2  = 2u * tile_vstride;
    const HVX_Vector v_zero     = Q6_V_vzero();

    uint32_t r = 0;
    for (r = 0; r < n_rows_pairs; r += 2) {
        const uint32_t lr = vtcm_start_row + r;
        const uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        const uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;

        const struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + (start_row + r + 0)];
        const struct mmid_row_mapping mapping1 = matrix_rows[cur_a * mapping_stride + (start_row + r + 1)];
        const bool c0 = (mapping0.i2 < cache_n_tokens);
        const bool c1 = (mapping1.i2 < cache_n_tokens);

        HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);

        if (c0 && c1) {
            const HVX_Vector * restrict a0 = (const HVX_Vector *) (vtcm_src_f16 + (size_t) mapping0.i2 * k_block);
            const HVX_Vector * restrict a1 = (const HVX_Vector *) (vtcm_src_f16 + (size_t) mapping1.i2 * k_block);
            #pragma unroll(4)
            for (uint32_t c = 0; c < n_k_pairs; ++c) {
                const HVX_VectorPair vp = Q6_W_vshuff_VVR(a1[c], a0[c], -2);
                tile_ptr[0]             = Q6_V_lo_W(vp);
                tile_ptr[tile_vstride]  = Q6_V_hi_W(vp);
                tile_ptr               += tile_vstep2;
            }
        } else if (c0) {
            const HVX_Vector * restrict a0 = (const HVX_Vector *) (vtcm_src_f16 + (size_t) mapping0.i2 * k_block);
            const float * restrict f1 = (const float *) ((const uint8_t *) src + (size_t) mapping1.i2 * nb12);
            #pragma clang loop unroll(disable)
            for (uint32_t c = 0; c < n_k_pairs; ++c) {
                const HVX_Vector v1 = hmx_load_f32_64_to_f16(f1, c * 64u, k_valid, v_zero);
                const HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, a0[c], -2);
                tile_ptr[0]             = Q6_V_lo_W(vp);
                tile_ptr[tile_vstride]  = Q6_V_hi_W(vp);
                tile_ptr               += tile_vstep2;
            }
        } else if (c1) {
            const float * restrict f0 = (const float *) ((const uint8_t *) src + (size_t) mapping0.i2 * nb12);
            const HVX_Vector * restrict a1 = (const HVX_Vector *) (vtcm_src_f16 + (size_t) mapping1.i2 * k_block);
            #pragma clang loop unroll(disable)
            for (uint32_t c = 0; c < n_k_pairs; ++c) {
                const HVX_Vector v0 = hmx_load_f32_64_to_f16(f0, c * 64u, k_valid, v_zero);
                const HVX_VectorPair vp = Q6_W_vshuff_VVR(a1[c], v0, -2);
                tile_ptr[0]             = Q6_V_lo_W(vp);
                tile_ptr[tile_vstride]  = Q6_V_hi_W(vp);
                tile_ptr               += tile_vstep2;
            }
        } else {
            const float * restrict f0 = (const float *) ((const uint8_t *) src + (size_t) mapping0.i2 * nb12);
            const float * restrict f1 = (const float *) ((const uint8_t *) src + (size_t) mapping1.i2 * nb12);
            #pragma clang loop unroll(disable)
            for (uint32_t c = 0; c < n_k_pairs; ++c) {
                const HVX_Vector v0 = hmx_load_f32_64_to_f16(f0, c * 64u, k_valid, v_zero);
                const HVX_Vector v1 = hmx_load_f32_64_to_f16(f1, c * 64u, k_valid, v_zero);
                const HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
                tile_ptr[0]             = Q6_V_lo_W(vp);
                tile_ptr[tile_vstride]  = Q6_V_hi_W(vp);
                tile_ptr               += tile_vstep2;
            }
        }
    }

    if (r < n_rows) {
        const uint32_t lr = vtcm_start_row + r;
        const uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        const uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;

        const struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + (start_row + r)];
        HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);

        if (mapping0.i2 < cache_n_tokens) {
            const HVX_Vector * restrict a0 = (const HVX_Vector *) (vtcm_src_f16 + (size_t) mapping0.i2 * k_block);
            #pragma unroll(4)
            for (uint32_t c = 0; c < n_k_pairs; ++c) {
                const HVX_VectorPair vp = Q6_W_vshuff_VVR(v_zero, a0[c], -2);
                tile_ptr[0]             = Q6_V_lo_W(vp);
                tile_ptr[tile_vstride]  = Q6_V_hi_W(vp);
                tile_ptr               += tile_vstep2;
            }
        } else {
            const float * restrict f0 = (const float *) ((const uint8_t *) src + (size_t) mapping0.i2 * nb12);
            #pragma clang loop unroll(disable)
            for (uint32_t c = 0; c < n_k_pairs; ++c) {
                const HVX_Vector v0 = hmx_load_f32_64_to_f16(f0, c * 64u, k_valid, v_zero);
                const HVX_VectorPair vp = Q6_W_vshuff_VVR(v_zero, v0, -2);
                tile_ptr[0]             = Q6_V_lo_W(vp);
                tile_ptr[tile_vstride]  = Q6_V_hi_W(vp);
                tile_ptr               += tile_vstep2;
            }
        }
        r += 2;
    }

    for (; r < write_rows; r += 2) {
        const uint32_t lr = vtcm_start_row + r;
        const uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        const uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;
        HVX_Vector * tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);
        #pragma unroll(4)
        for (uint32_t c0 = 0; c0 < n_k_tiles; ++c0) {
            *tile_ptr = v_zero;
            tile_ptr += tile_vstride;
        }
    }
}

// Per-thread double-buffered DMA activation gather for uncached routed matmuls (e.g. down_proj where ne11 == topk).
// Pulls scattered F32 activation rows directly into VTCM via th->dma_q, avoiding L2 thrash and HVX DDR read stalls.
static void transfer_activation_chunk_fp32_to_fp16_gathered_dma(
            dma_queue * dma_q,
            uint8_t * restrict spad_base,
            size_t spad_row_bytes,
            __fp16 * restrict vtcm_dst,
            dma_addr_t src_addr,
            uint32_t start_row,
            uint32_t vtcm_start_row,
            uint32_t n_rows,
            uint32_t write_rows,
            uint32_t k_block,
            const struct mmid_row_mapping * matrix_rows,
            uint32_t cur_a,
            uint32_t mapping_stride,
            uint32_t ne11,
            const struct fastdiv_values * ne11_div,
            size_t nb11,
            size_t nb12,
            uint32_t k_valid) {
    const uint32_t n_k_tiles    = k_block / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64;
    const bool     ne11_is_one  = (ne11 == 1u);
    const bool     ne11_pow2    = (ne11 & (ne11 - 1u)) == 0;
    const uint32_t ne11_mask    = ne11 - 1u;
    const uint32_t k_full       = k_valid & ~31u;
    const uint32_t valid_bytes  = k_valid * (uint32_t) sizeof(float);
    const uint32_t n_pairs      = (n_rows + 1u) / 2u;
    const HVX_Vector v_zero     = Q6_V_vzero();

    uint8_t * spad[2] = {
        spad_base,
        spad_base + 2u * spad_row_bytes,
    };

    // Prime up to 2 row pairs in flight
    for (uint32_t p = 0; p < 2u && p < n_pairs; ++p) {
        const uint32_t r = p * 2u;
        const struct mmid_row_mapping m0 = matrix_rows[cur_a * mapping_stride + (start_row + r)];
        const uint64_t off0 = ne11_is_one
            ? (uint64_t) m0.i2 * nb12
            : (uint64_t) mmid_mod_ne11(m0.i1, ne11, ne11_div, ne11_pow2, ne11_mask) * nb11 + (uint64_t) m0.i2 * nb12;
        dma_queue_push(dma_q, dma_make_data(spad[p], src_addr + off0), valid_bytes, valid_bytes, valid_bytes, 1);

        if (r + 1u < n_rows) {
            const struct mmid_row_mapping m1 = matrix_rows[cur_a * mapping_stride + (start_row + r + 1u)];
            const uint64_t off1 = ne11_is_one
                ? (uint64_t) m1.i2 * nb12
                : (uint64_t) mmid_mod_ne11(m1.i1, ne11, ne11_div, ne11_pow2, ne11_mask) * nb11 + (uint64_t) m1.i2 * nb12;
            dma_queue_push(dma_q, dma_make_data(spad[p] + spad_row_bytes, src_addr + off1), valid_bytes, valid_bytes, valid_bytes, 1);
        }
    }

    uint32_t curr = 0u;
    for (uint32_t p = 0; p < n_pairs; ++p) {
        const uint32_t r      = p * 2u;
        const bool     has_r1 = (r + 1u < n_rows);
        dma_queue_pop(dma_q);
        if (has_r1) {
            dma_queue_pop(dma_q);
        }

        const uint32_t lr = vtcm_start_row + r;
        const uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        const uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;
        HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);

        const float * restrict row0_ptr = (const float *) spad[curr];
        if (has_r1) {
            const float * restrict row1_ptr = (const float *) (spad[curr] + spad_row_bytes);
            tile_ptr = hvx_f32_pair_to_f16_span(tile_ptr, tile_vstride, row0_ptr, row1_ptr, 0, k_full);
            if (k_full < k_block) {
                hvx_f32_pair_to_f16_tail_pad(tile_ptr, tile_vstride, row0_ptr, row1_ptr, k_full, k_valid, k_block);
            }
        } else {
            hvx_f32_single_to_f16_row(tile_ptr, tile_vstride, row0_ptr, k_full, k_valid, k_block);
        }

        if (p + 2u < n_pairs) {
            const uint32_t rn = (p + 2u) * 2u;
            const struct mmid_row_mapping mn0 = matrix_rows[cur_a * mapping_stride + (start_row + rn)];
            const uint64_t offn0 = ne11_is_one
                ? (uint64_t) mn0.i2 * nb12
                : (uint64_t) mmid_mod_ne11(mn0.i1, ne11, ne11_div, ne11_pow2, ne11_mask) * nb11 + (uint64_t) mn0.i2 * nb12;
            dma_queue_push(dma_q, dma_make_data(spad[curr], src_addr + offn0), valid_bytes, valid_bytes, valid_bytes, 1);

            if (rn + 1u < n_rows) {
                const struct mmid_row_mapping mn1 = matrix_rows[cur_a * mapping_stride + (start_row + rn + 1u)];
                const uint64_t offn1 = ne11_is_one
                    ? (uint64_t) mn1.i2 * nb12
                    : (uint64_t) mmid_mod_ne11(mn1.i1, ne11, ne11_div, ne11_pow2, ne11_mask) * nb11 + (uint64_t) mn1.i2 * nb12;
                dma_queue_push(dma_q, dma_make_data(spad[curr] + spad_row_bytes, src_addr + offn1), valid_bytes, valid_bytes, valid_bytes, 1);
            }
        }
        curr ^= 1u;
    }

    for (uint32_t r = n_pairs * 2u; r < write_rows; r += 2u) {
        const uint32_t lr = vtcm_start_row + r;
        const uint32_t r0 = lr / HTP_MM_HMX_TILE_N_ROWS;
        const uint32_t r1 = lr % HTP_MM_HMX_TILE_N_ROWS;
        HVX_Vector * tile_ptr = (HVX_Vector *) (vtcm_dst + (r0 * n_k_tiles) * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);
        #pragma unroll(4)
        for (uint32_t c0 = 0; c0 < n_k_tiles; ++c0) {
            *tile_ptr = v_zero;
            tile_ptr += tile_vstride;
        }
    }
}

// HMX returns a pair of interleaved FP16 rows per vector. Deinterleave
// two adjacent tiles directly into one vector per row for the weighted
// sum. Both row offsets and column chunk boundaries are 128-byte aligned.
static inline __attribute__((always_inline)) void hmx_mmid_store_half_rows(
        HVX_Vector * restrict out0, HVX_Vector * restrict out1, const HVX_Vector * restrict tile, size_t n_tiles) {
    const size_t stride = HTP_MM_HMX_TILE_N_ELMS * sizeof(__fp16) / sizeof(HVX_Vector);
    assert(n_tiles % 2 == 0);
    #pragma unroll(4)
    for (size_t i = 0; i < n_tiles / 2; ++i) {
        HVX_VectorPair pair = Q6_W_vdeal_VVR(tile[stride], tile[0], -2);
        out0[i] = Q6_V_lo_W(pair);
        if (out1) {
            out1[i] = Q6_V_hi_W(pair);
        }
        tile += 2 * stride;
    }
}

static void transfer_output_chunk_fp16_scattered_dma(
            dma_queue * dma_q,
            uint8_t * restrict spad_base,
            size_t spad_row_bytes,
            dma_addr_t dst_addr,
            const __fp16 * restrict vtcm_src,
            uint32_t start_row,
            uint32_t vtcm_start_row,
            uint32_t n_rows,
            uint32_t n_cols,
            const struct mmid_row_mapping * matrix_rows,
            uint32_t cur_a,
            uint32_t mapping_stride,
            size_t dst_nb1,
            size_t dst_nb2,
            uint32_t cne1,
            bool defer_flush,
            bool half_down) {
    assert(n_cols % HTP_MM_HMX_TILE_N_COLS == 0);
    if (start_row >= cne1 || n_rows == 0) {
        return;
    }
    const uint32_t valid_rows      = MIN(n_rows, cne1 - start_row);
    const uint32_t n_pairs         = (valid_rows + 1u) / 2u;
    const size_t   n_c_tiles       = n_cols / HTP_MM_HMX_TILE_N_COLS;
    const size_t   tile_row_stride = n_c_tiles * HTP_MM_HMX_TILE_N_ELMS;
    const size_t   tile_vstride    = HTP_MM_HMX_TILE_N_ELMS / 64;
    const uint32_t row_bytes       = n_cols * (half_down ? sizeof(__fp16) : sizeof(float));

    uint8_t * spad[2] = {
        spad_base,
        spad_base + 2u * spad_row_bytes,
    };
    uint32_t in_flight[2] = { 0u, 0u };

    for (uint32_t p = 0; p < n_pairs; ++p) {
        const uint32_t curr = p & 1u;
        while (in_flight[curr] > 0u) {
            dma_queue_pop(dma_q);
            in_flight[curr]--;
        }

        const uint32_t r      = p * 2u;
        const bool     has_r1 = (r + 1u < valid_rows);
        const uint32_t lr     = vtcm_start_row + r;
        const size_t   r0     = lr / HTP_MM_HMX_TILE_N_ROWS;
        const size_t   r1     = (lr % HTP_MM_HMX_TILE_N_ROWS) / 2u;
        const HVX_Vector * restrict tile_ptr = (const HVX_Vector *) (vtcm_src + r0 * tile_row_stride) + r1;

        HVX_Vector * restrict out0 = (HVX_Vector *) __builtin_assume_aligned(spad[curr], 128);
        const struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + (start_row + r)];
        const dma_addr_t d0 = dst_addr + (uint64_t) mapping0.i1 * dst_nb1 + (uint64_t) mapping0.i2 * dst_nb2;

        if (has_r1) {
            HVX_Vector * restrict out1 = (HVX_Vector *) __builtin_assume_aligned(spad[curr] + spad_row_bytes, 128);
            if (half_down) {
                hmx_mmid_store_half_rows(out0, out1, tile_ptr, n_c_tiles);
            } else {
                #pragma unroll(4)
                for (size_t c0 = 0; c0 < n_c_tiles; ++c0) {
                    const HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(*tile_ptr);
                    tile_ptr += tile_vstride;
                    out0[c0] = Q6_V_lo_W(vp);
                    out1[c0] = Q6_V_hi_W(vp);
                }
            }
            const struct mmid_row_mapping mapping1 = matrix_rows[cur_a * mapping_stride + (start_row + r + 1u)];
            const dma_addr_t d1 = dst_addr + (uint64_t) mapping1.i1 * dst_nb1 + (uint64_t) mapping1.i2 * dst_nb2;
            dma_queue_push(dma_q, dma_make_data(d0, spad[curr]),                  row_bytes, row_bytes, row_bytes, 1);
            dma_queue_push(dma_q, dma_make_data(d1, spad[curr] + spad_row_bytes), row_bytes, row_bytes, row_bytes, 1);
            in_flight[curr] = 2u;
        } else {
            if (half_down) {
                hmx_mmid_store_half_rows(out0, NULL, tile_ptr, n_c_tiles);
            } else {
                #pragma unroll(4)
                for (size_t c0 = 0; c0 < n_c_tiles; ++c0) {
                    const HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(*tile_ptr);
                    tile_ptr += tile_vstride;
                    out0[c0] = Q6_V_lo_W(vp);
                }
            }
            dma_queue_push(dma_q, dma_make_data(d0, spad[curr]), row_bytes, row_bytes, row_bytes, 1);
            in_flight[curr] = 1u;
        }
    }

    if (!defer_flush) {
        dma_queue_flush(dma_q);
    }
}

static void transfer_output_chunk_fp16_scattered(
            float *restrict dst,
            const __fp16 *restrict vtcm_src,
            uint32_t start_row,
            uint32_t vtcm_start_row,
            uint32_t n_rows,
            uint32_t n_cols,
            const struct mmid_row_mapping *matrix_rows,
            uint32_t cur_a,
            uint32_t mapping_stride,
            size_t dst_nb1,
            size_t dst_nb2,
            uint32_t cne1,
            bool half_down) {
    assert(n_cols % HTP_MM_HMX_TILE_N_COLS == 0);
    const size_t n_c_tiles = n_cols / HTP_MM_HMX_TILE_N_COLS;
    const size_t tile_row_stride = n_c_tiles * HTP_MM_HMX_TILE_N_ELMS;
    const size_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64;

    for (size_t r = 0; r < n_rows; r += 2) {
        uint32_t r_idx0 = start_row + r + 0;
        uint32_t r_idx1 = start_row + r + 1;
        uint32_t     lr = vtcm_start_row + r;                 // vtcm-local row
        const size_t r0 = (lr / HTP_MM_HMX_TILE_N_ROWS);
        const size_t r1 = (lr % HTP_MM_HMX_TILE_N_ROWS) / 2;  // index of the row pair within the tile
        const HVX_Vector * restrict tile_ptr = (const HVX_Vector *)(vtcm_src + r0 * tile_row_stride) + r1;

        if (r_idx0 >= cne1) break;

        struct mmid_row_mapping mapping0 = matrix_rows[cur_a * mapping_stride + r_idx0];
        float *output_row0 = (float *) ((uint8_t *) dst + mapping0.i1 * dst_nb1 + mapping0.i2 * dst_nb2);

        if (r + 1 < n_rows && r_idx1 < cne1) {
            struct mmid_row_mapping mapping1 = matrix_rows[cur_a * mapping_stride + r_idx1];
            float *output_row1 = (float *) ((uint8_t *) dst + mapping1.i1 * dst_nb1 + mapping1.i2 * dst_nb2);

            if (half_down) {
                hmx_mmid_store_half_rows((HVX_Vector *) output_row0, (HVX_Vector *) output_row1, tile_ptr, n_c_tiles);
            } else if ((((uintptr_t) output_row0 | (uintptr_t) output_row1) & 127u) == 0) {
                HVX_Vector * restrict out0 = (HVX_Vector *) __builtin_assume_aligned(output_row0, 128);
                HVX_Vector * restrict out1 = (HVX_Vector *) __builtin_assume_aligned(output_row1, 128);
                #pragma unroll(4)
                for (size_t c0 = 0; c0 < n_c_tiles; ++c0) {
                    HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(*tile_ptr);
                    tile_ptr += tile_vstride;
                    out0[c0] = Q6_V_lo_W(vp);
                    out1[c0] = Q6_V_hi_W(vp);
                }
            } else {
                #pragma unroll(4)
                for (size_t c0 = 0; c0 < n_c_tiles; ++c0) {
                    HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(*tile_ptr);
                    tile_ptr += tile_vstride;
                    hvx_vmemu(output_row0 + c0 * HTP_MM_HMX_TILE_N_COLS) = Q6_V_lo_W(vp);
                    hvx_vmemu(output_row1 + c0 * HTP_MM_HMX_TILE_N_COLS) = Q6_V_hi_W(vp);
                }
            }
        } else {
            if (half_down) {
                hmx_mmid_store_half_rows((HVX_Vector *) output_row0, NULL, tile_ptr, n_c_tiles);
            } else if (((uintptr_t) output_row0 & 127u) == 0) {
                HVX_Vector * restrict out0 = (HVX_Vector *) __builtin_assume_aligned(output_row0, 128);
                #pragma unroll(4)
                for (size_t c0 = 0; c0 < n_c_tiles; ++c0) {
                    HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(*tile_ptr);
                    tile_ptr += tile_vstride;
                    out0[c0] = Q6_V_lo_W(vp);
                }
            } else {
                #pragma unroll(4)
                for (size_t c0 = 0; c0 < n_c_tiles; ++c0) {
                    HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(*tile_ptr);
                    tile_ptr += tile_vstride;
                    hvx_vmemu(output_row0 + c0 * HTP_MM_HMX_TILE_N_COLS) = Q6_V_lo_W(vp);
                }
            }
        }
    }
}

// ============================================================================
// Fused Shared Expert / Dense FFN HMX Helpers (Zero-copy VTCM SwiGLU)
// ============================================================================

// 2-row interleaved exact SwiGLU matching hvx_vec_fast_sigmoid_f32_guard bit-for-bit:
//   - On v79+: deg-4 Chebyshev 2^(-v*log2(e)) + 3-iter pure-Vqf32 NR (0 live predicates,
//     pure IEEE Vsf polynomial constants -> 0 XQF32 hazards, 0 FP16 ULP vs glu-ops.c).
//   - On <v79: rational Pade + 3-iter NR matching the <v79 hvx_vec_fast_sigmoid_f32_guard path.
static inline void hvx_vec_swiglu_f32_x2_impl(
        HVX_Vector g0, HVX_Vector u0, HVX_Vector g1, HVX_Vector u1,
        HVX_Vector * out0, HVX_Vector * out1, bool match_glu) {
#if __HVX_ARCH__ >= 79
    const HVX_Vector max_x    = hvx_vec_splat_f32(18.0f);
    const HVX_Vector min_x    = hvx_vec_splat_f32(-85.0f);
    const HVX_Vector v_mlog2e = hvx_vec_splat_f32(-1.4426950408889634f);
    const HVX_Vector v_r2n    = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector v_one    = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_c4     = hvx_vec_splat_f32(0.009666368f);
    const HVX_Vector v_c3     = hvx_vec_splat_f32(0.055921976f);
    const HVX_Vector v_c2     = hvx_vec_splat_f32(0.240223497f);
    const HVX_Vector v_c1     = hvx_vec_splat_f32(0.693121016f);
    const HVX_Vector v_magic  = Q6_V_vsplat_R(0x7EEEEBB3);
    const HVX_Vector v_two_qf = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(2.0f), v_zero);

    const HVX_Vector gc0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g0, min_x), max_x);
    const HVX_Vector gc1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(g1, min_x), max_x);
    const HVX_Vector s0  = Q6_Vqf32_vmpy_VsfVsf(gc0, v_mlog2e);
    const HVX_Vector s1  = Q6_Vqf32_vmpy_VsfVsf(gc1, v_mlog2e);

    const HVX_Vector rnd0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, v_r2n));
    const HVX_Vector rnd1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, v_r2n));
    const HVX_Vector iv0  = Q6_Vw_vsub_VwVw(rnd0, v_r2n);
    const HVX_Vector iv1  = Q6_Vw_vsub_VwVw(rnd1, v_r2n);

    const HVX_Vector f0    = Q6_Vqf32_vsub_Vqf32Vsf(s0, Q6_Vsf_equals_Vw(iv0));
    const HVX_Vector f1    = Q6_Vqf32_vsub_Vqf32Vsf(s1, Q6_Vsf_equals_Vw(iv1));
    const HVX_Vector f0_sf = Q6_Vsf_equals_Vqf32(f0);
    const HVX_Vector f1_sf = Q6_Vsf_equals_Vqf32(f1);

    // A standalone F32 GLU keeps the first polynomial product in QF32.
    const HVX_Vector c4_qf = Q6_Vqf32_vadd_VsfVsf(v_c4, v_zero);
    HVX_Vector p0 = match_glu ? Q6_Vqf32_vmpy_Vqf32Vqf32(f0, c4_qf) : Q6_Vqf32_vmpy_VsfVsf(f0_sf, v_c4);
    HVX_Vector p1 = match_glu ? Q6_Vqf32_vmpy_Vqf32Vqf32(f1, c4_qf) : Q6_Vqf32_vmpy_VsfVsf(f1_sf, v_c4);
    p0            = Q6_Vqf32_vadd_Vqf32Vsf(p0, v_c3);
    p1            = Q6_Vqf32_vadd_Vqf32Vsf(p1, v_c3);
    p0            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, f0), v_c2);
    p1            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, f1), v_c2);
    p0            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, f0), v_c1);
    p1            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, f1), v_c1);
    p0            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, f0), v_one);
    p1            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, f1), v_one);

    const HVX_Vector e0    = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p0), iv0, 23);
    const HVX_Vector e1    = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p1), iv1, 23);
    const HVX_Vector d0_qf = Q6_Vqf32_vadd_VsfVsf(e0, v_one);
    const HVX_Vector d1_qf = Q6_Vqf32_vadd_VsfVsf(e1, v_one);

    HVX_Vector r0 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d0_qf)), v_zero);
    HVX_Vector r1 = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vsub_VwVw(v_magic, Q6_Vsf_equals_Vqf32(d1_qf)), v_zero);
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(r0, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r0, d0_qf)));
        r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(r1, Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(r1, d1_qf)));
    }

    const HVX_Vector sig0  = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g0, min_x), Q6_Vsf_equals_Vqf32(r0), v_zero);
    const HVX_Vector sig1  = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g1, min_x), Q6_Vsf_equals_Vqf32(r1), v_zero);
    if (match_glu) {
        // Preserve (gate * up) * sigmoid(gate) without an intervening
        // conversion to IEEE single precision, as in glu-ops.c.
        const HVX_Vector gu0 = Q6_Vqf32_vmpy_VsfVsf(g0, u0);
        const HVX_Vector gu1 = Q6_Vqf32_vmpy_VsfVsf(g1, u1);
        const HVX_Vector y0 = Q6_Vqf32_vmpy_Vqf32Vqf32(gu0, Q6_Vqf32_vadd_VsfVsf(sig0, v_zero));
        const HVX_Vector y1 = Q6_Vqf32_vmpy_Vqf32Vqf32(gu1, Q6_Vqf32_vadd_VsfVsf(sig1, v_zero));
        *out0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g0, min_x), Q6_Vsf_equals_Vqf32(y0), v_zero);
        *out1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g1, min_x), Q6_Vsf_equals_Vqf32(y1), v_zero);
        return;
    }
    const HVX_Vector silu0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g0, sig0));
    const HVX_Vector silu1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g1, sig1));
    *out0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(silu0, u0));
    *out1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(silu1, u1));
#else
    (void) match_glu;
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_c3      = Q6_V_vsplat_R(FAST_SIGMOID_C3);
    const HVX_Vector v_c2      = Q6_V_vsplat_R(FAST_SIGMOID_C2);
    const HVX_Vector v_l2      = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector v_c1      = Q6_V_vsplat_R(FAST_SIGMOID_C1);
    const HVX_Vector v_magic   = Q6_V_vsplat_R(0x7EEEEBB3);

    const HVX_VectorPred pmax0 = Q6_Q_vcmp_gt_VsfVsf(v_max_exp, g0);
    const HVX_VectorPred pmin0 = Q6_Q_vcmp_gt_VsfVsf(g0, v_min_exp);
    const HVX_VectorPred pmax1 = Q6_Q_vcmp_gt_VsfVsf(v_max_exp, g1);
    const HVX_VectorPred pmin1 = Q6_Q_vcmp_gt_VsfVsf(g1, v_min_exp);

    HVX_Vector s0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g0, v_l2)), v_c3);
    HVX_Vector s1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g1, v_l2)), v_c3);

    HVX_Vector i0 = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(s0));
    HVX_Vector i1 = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(s1));

    HVX_Vector x0 = Q6_Vqf32_vsub_Vqf32Vsf(s0, Q6_Vsf_equals_Vw(i0));
    HVX_Vector x1 = Q6_Vqf32_vsub_Vqf32Vsf(s1, Q6_Vsf_equals_Vw(i1));

    HVX_Vector xx0 = Q6_Vqf32_vmpy_Vqf32Vqf32(x0, x0);
    HVX_Vector xx1 = Q6_Vqf32_vmpy_Vqf32Vqf32(x1, x1);

    HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx0), v_c2), v_l2);
    HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx1), v_c2), v_l2);

    HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x0), v_c1), xx0), x0);
    HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x1), v_c1), xx1), x1);

    HVX_Vector p0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, a0)), i0, 24);
    HVX_Vector p1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b1, a1)), i1, 24);

    HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b0, a0))));
    HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(p1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(b1, a1))));

    HVX_Vector r0 = Q6_Vw_vsub_VwVw(v_magic, d0);
    HVX_Vector r1 = Q6_Vw_vsub_VwVw(v_magic, d1);

    const HVX_Vector v_two     = hvx_vec_splat_f32(2.0f);
    HVX_Vector r0_qf = Q6_Vqf32_vmpy_VsfVsf(
        r0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_two, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, d0)))));
    HVX_Vector r1_qf = Q6_Vqf32_vmpy_VsfVsf(
        r1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_two, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, d1)))));
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        r0_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(
            r0_qf, Q6_Vqf32_vsub_VsfVsf(v_two, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r0_qf), d0))));
        r1_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(
            r1_qf, Q6_Vqf32_vsub_VsfVsf(v_two, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r1_qf), d1))));
    }
    r0 = Q6_Vsf_equals_Vqf32(r0_qf);
    r1 = Q6_Vsf_equals_Vqf32(r1_qf);

    HVX_Vector sig0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0, r0));
    HVX_Vector sig1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1, r1));
    sig0             = Q6_V_vmux_QVV(pmin0, Q6_V_vmux_QVV(pmax0, sig0, v_one), Q6_V_vzero());
    sig1             = Q6_V_vmux_QVV(pmin1, Q6_V_vmux_QVV(pmax1, sig1, v_one), Q6_V_vzero());
    HVX_Vector silu0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g0, sig0));
    HVX_Vector silu1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g1, sig1));
    *out0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(silu0, u0));
    *out1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(silu1, u1));
#endif
}

static inline void hvx_vec_swiglu_f32_x2_exact(
        HVX_Vector g0, HVX_Vector u0, HVX_Vector g1, HVX_Vector u1,
        HVX_Vector * out0, HVX_Vector * out1) {
    hvx_vec_swiglu_f32_x2_impl(g0, u0, g1, u1, out0, out1, false);
}

// Compute SwiGLU directly on HMX FP16 output tiles in VTCM:
//   dst_tiles[t] = f16(swiglu(f32(gate_tiles[t]), f32(up_tiles[t])))
// Both HMX output tiles and HMX activation tiles share the exact same 32x32 row-pair
// FP16 layout (16 HVX vectors per tile), so dst_tiles feeds directly into down_w HMX
// with 0 DDR round-trips and 0 FP16 ULP drift vs unfused HMX -> DDR -> SwiGLU -> HMX.
// Marked noinline to guarantee zero HVX register spill and 0 cur_qf32 on <v81.
static __attribute__((noinline)) void hvx_hmx_tiles_swiglu_f16_span(
        HVX_Vector * restrict dst_tiles,
        const HVX_Vector * restrict gate_tiles,
        const HVX_Vector * restrict up_tiles,
        uint32_t n_tiles,
        uint32_t n_valid_rows) {
    const uint32_t n_full_pairs = n_valid_rows >> 1;
    const bool     has_odd_row  = (n_valid_rows & 1u) != 0;
    const uint32_t n_used_pairs = (n_valid_rows + 1u) >> 1;
    const HVX_Vector v_zero     = Q6_V_vzero();

    for (uint32_t t = 0; t < n_tiles; ++t) {
        HVX_Vector * restrict       dt = dst_tiles  + (size_t) t * 16u;
        const HVX_Vector * restrict gt = gate_tiles + (size_t) t * 16u;
        const HVX_Vector * restrict ut = up_tiles   + (size_t) t * 16u;

        #pragma clang loop unroll(disable)
        for (uint32_t p = 0; p < n_full_pairs; ++p) {
            const HVX_VectorPair vg = hvx_vec_f16_to_f32_shuff(gt[p]);
            const HVX_VectorPair vu = hvx_vec_f16_to_f32_shuff(ut[p]);
            HVX_Vector o0, o1;
            hvx_vec_swiglu_f32_x2_exact(Q6_V_lo_W(vg), Q6_V_lo_W(vu),
                                        Q6_V_hi_W(vg), Q6_V_hi_W(vu), &o0, &o1);
            dt[p] = hvx_vec_f32_to_f16_shuff(o0, o1);
        }

        if (has_odd_row) {
            const HVX_VectorPair vg = hvx_vec_f16_to_f32_shuff(gt[n_full_pairs]);
            const HVX_VectorPair vu = hvx_vec_f16_to_f32_shuff(ut[n_full_pairs]);
            HVX_Vector o0, o1;
            hvx_vec_swiglu_f32_x2_exact(Q6_V_lo_W(vg), Q6_V_lo_W(vu), v_zero, v_zero, &o0, &o1);
            dt[n_full_pairs] = hvx_vec_f32_to_f16_shuff(o0, v_zero);
        }

        for (uint32_t p = n_used_pairs; p < 16u; ++p) {
            dt[p] = v_zero;
        }
    }
}

// Compute SwiGLU directly from HMX FP16 output tiles (gate, up) over a column sub-range
// [c_first .. c_first + c_len) of a total_n_cols-wide tile grid and store FP32 rows to dst.
// Used by HTP_MM_VARIANT_NX_SWIGLU when down_w is not fused.
static __attribute__((noinline)) void hvx_hmx_tiles_swiglu_to_f32_col_chunk(
        float * restrict dst,
        const __fp16 * restrict vtcm_gate,
        const __fp16 * restrict vtcm_up,
        uint32_t start_row,
        uint32_t n_rows,
        uint32_t c_len,
        uint32_t total_n_cols,
        uint32_t dst_stride,
        uint32_t dst_cols) {
    const size_t n_c_tiles       = total_n_cols / HTP_MM_HMX_TILE_N_COLS;
    const size_t tile_row_stride = n_c_tiles * HTP_MM_HMX_TILE_N_ELMS;
    const size_t tile_vstride    = HTP_MM_HMX_TILE_N_ELMS / 64;
    const size_t limit_c         = hex_smin((size_t) c_len, (size_t) dst_cols);
    const size_t n_full_tiles    = limit_c / HTP_MM_HMX_TILE_N_COLS;
    const size_t limit_c_aligned = n_full_tiles * HTP_MM_HMX_TILE_N_COLS;
    const HVX_Vector v_zero      = Q6_V_vzero();

    for (size_t r = 0; r < n_rows; r += 2) {
        const size_t row_idx = start_row + r;
        const size_t r0      = row_idx / HTP_MM_HMX_TILE_N_ROWS;
        const size_t r1      = (row_idx % HTP_MM_HMX_TILE_N_ROWS) / 2;
        const HVX_Vector * restrict g_ptr = (const HVX_Vector *) (vtcm_gate + r0 * tile_row_stride) + r1;
        const HVX_Vector * restrict u_ptr = (const HVX_Vector *) (vtcm_up   + r0 * tile_row_stride) + r1;

        const bool has_r1 = (r + 1 < n_rows);
        float * restrict out0 = dst + r * dst_stride;
        float * restrict out1 = has_r1 ? (out0 + dst_stride) : NULL;

        if (has_r1) {
            #pragma clang loop unroll(disable)
            for (size_t c0 = 0; c0 < n_full_tiles; ++c0) {
                const HVX_VectorPair vg = hvx_vec_f16_to_f32_shuff(*g_ptr);
                const HVX_VectorPair vu = hvx_vec_f16_to_f32_shuff(*u_ptr);
                g_ptr += tile_vstride;
                u_ptr += tile_vstride;
                HVX_Vector o0, o1;
                hvx_vec_swiglu_f32_x2_exact(Q6_V_lo_W(vg), Q6_V_lo_W(vu),
                                            Q6_V_hi_W(vg), Q6_V_hi_W(vu), &o0, &o1);
                hvx_vmemu(out0 + c0 * HTP_MM_HMX_TILE_N_COLS) = o0;
                hvx_vmemu(out1 + c0 * HTP_MM_HMX_TILE_N_COLS) = o1;
            }
        } else {
            #pragma clang loop unroll(disable)
            for (size_t c0 = 0; c0 < n_full_tiles; ++c0) {
                const HVX_VectorPair vg = hvx_vec_f16_to_f32_shuff(*g_ptr);
                const HVX_VectorPair vu = hvx_vec_f16_to_f32_shuff(*u_ptr);
                g_ptr += tile_vstride;
                u_ptr += tile_vstride;
                HVX_Vector o0, o1;
                hvx_vec_swiglu_f32_x2_exact(Q6_V_lo_W(vg), Q6_V_lo_W(vu),
                                            v_zero, v_zero, &o0, &o1);
                hvx_vmemu(out0 + c0 * HTP_MM_HMX_TILE_N_COLS) = o0;
            }
        }

        if (limit_c_aligned < limit_c) {
            const size_t valid_c = limit_c - limit_c_aligned;
            const HVX_VectorPair vg = hvx_vec_f16_to_f32_shuff(*g_ptr);
            const HVX_VectorPair vu = hvx_vec_f16_to_f32_shuff(*u_ptr);
            HVX_Vector o0, o1;
            hvx_vec_swiglu_f32_x2_exact(Q6_V_lo_W(vg), Q6_V_lo_W(vu),
                                        has_r1 ? Q6_V_hi_W(vg) : v_zero,
                                        has_r1 ? Q6_V_hi_W(vu) : v_zero, &o0, &o1);
            hvx_vec_store_u(out0 + limit_c_aligned, valid_c * sizeof(float), o0);
            if (has_r1) {
                hvx_vec_store_u(out1 + limit_c_aligned, valid_c * sizeof(float), o1);
            }
        }
    }
}

static inline void hvx_hmx_tiles_swiglu_to_f32_chunk(
        float * restrict dst,
        const __fp16 * restrict vtcm_gate,
        const __fp16 * restrict vtcm_up,
        uint32_t start_row,
        uint32_t n_rows,
        uint32_t n_cols,
        uint32_t dst_stride,
        uint32_t dst_cols) {
    hvx_hmx_tiles_swiglu_to_f32_col_chunk(
        dst, vtcm_gate, vtcm_up, start_row, n_rows, n_cols, n_cols, dst_stride, dst_cols);
}

static __attribute__((noinline)) void transfer_activation_row_pair_fp32_swiglu_tail(
        HVX_Vector * restrict tile_ptr,
        const float * restrict g_row0,
        const float * restrict u_row0,
        const float * restrict g_row1,
        const float * restrict u_row1,
        uint32_t k_full,
        uint32_t rem,
        bool row0_valid,
        bool row1_valid) {
    const HVX_Vector v_zero    = Q6_V_vzero();
    const size_t     rem_bytes = (size_t) rem * sizeof(float);
    float g0_tmp[32] __attribute__((aligned(128)));
    float u0_tmp[32] __attribute__((aligned(128)));
    float g1_tmp[32] __attribute__((aligned(128)));
    float u1_tmp[32] __attribute__((aligned(128)));
    HVX_Vector g0 = v_zero, u0 = v_zero, g1 = v_zero, u1 = v_zero;
    if (row0_valid) {
        memset(g0_tmp, 0, sizeof(g0_tmp));
        memset(u0_tmp, 0, sizeof(u0_tmp));
        memcpy(g0_tmp, g_row0 + k_full, rem_bytes);
        memcpy(u0_tmp, u_row0 + k_full, rem_bytes);
        g0 = *(const HVX_Vector *) g0_tmp;
        u0 = *(const HVX_Vector *) u0_tmp;
    }
    if (row1_valid) {
        memset(g1_tmp, 0, sizeof(g1_tmp));
        memset(u1_tmp, 0, sizeof(u1_tmp));
        memcpy(g1_tmp, g_row1 + k_full, rem_bytes);
        memcpy(u1_tmp, u_row1 + k_full, rem_bytes);
        g1 = *(const HVX_Vector *) g1_tmp;
        u1 = *(const HVX_Vector *) u1_tmp;
    }
    HVX_Vector o0, o1;
    hvx_vec_swiglu_f32_x2_exact(g0, u0, g1, u1, &o0, &o1);
    const HVX_VectorPred mask = Q6_Q_vsetq_R(rem * sizeof(float));
    o0 = row0_valid ? Q6_V_vand_QV(mask, o0) : v_zero;
    o1 = row1_valid ? Q6_V_vand_QV(mask, o1) : v_zero;
    *tile_ptr = hvx_vec_f32_to_f16_shuff(o0, o1);
}

// Compute SwiGLU(gate, up) on two F32 rows and pack directly into HMX FP16 activation tile layout.
// Used by HTP_MM_VARIANT_SWIGLU_MM on HMX dense MUL_MAT.
static __attribute__((noinline)) HVX_Vector * transfer_activation_row_pair_fp32_swiglu_main(
        HVX_Vector * restrict tile_ptr,
        uint32_t tile_vstride,
        const float * restrict g_row0,
        const float * restrict u_row0,
        const float * restrict g_row1,
        const float * restrict u_row1,
        uint32_t n_full) {
    #pragma clang loop unroll(disable)
    for (uint32_t c0 = 0; c0 < n_full; ++c0) {
        const uint32_t c = c0 * 32u;
        const HVX_Vector g0 = hvx_vmemu(g_row0 + c);
        const HVX_Vector u0 = hvx_vmemu(u_row0 + c);
        const HVX_Vector g1 = hvx_vmemu(g_row1 + c);
        const HVX_Vector u1 = hvx_vmemu(u_row1 + c);
        HVX_Vector o0, o1;
        hvx_vec_swiglu_f32_x2_exact(g0, u0, g1, u1, &o0, &o1);
        *tile_ptr = hvx_vec_f32_to_f16_shuff(o0, o1);
        tile_ptr += tile_vstride;
    }
    return tile_ptr;
}

static __attribute__((noinline)) HVX_Vector * transfer_activation_row_pair_fp32_swiglu_single(
        HVX_Vector * restrict tile_ptr,
        uint32_t tile_vstride,
        const float * restrict g_row,
        const float * restrict u_row,
        uint32_t n_full,
        bool is_row0) {
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    const HVX_Vector v_zero    = Q6_V_vzero();
    #pragma clang loop unroll(disable)
    for (uint32_t c0 = 0; c0 < n_full; ++c0) {
        const uint32_t c = c0 * 32u;
        const HVX_Vector g = hvx_vmemu(g_row + c);
        const HVX_Vector u = hvx_vmemu(u_row + c);
        const HVX_Vector o = hvx_vec_swiglu_f32(g, u, v_one, v_max_exp, v_min_exp);
        *tile_ptr = is_row0 ? hvx_vec_f32_to_f16_shuff(o, v_zero) : hvx_vec_f32_to_f16_shuff(v_zero, o);
        tile_ptr += tile_vstride;
    }
    return tile_ptr;
}

static __attribute__((noinline)) void transfer_activation_row_pair_fp32_swiglu_to_fp16(
        __fp16 * restrict vtcm_dst,
        const float * restrict g_row0,
        const float * restrict u_row0,
        const float * restrict g_row1,
        const float * restrict u_row1,
        uint32_t r,
        uint32_t k_block,
        uint32_t k_valid,
        bool row0_valid,
        bool row1_valid) {
    const uint32_t r0           = r / HTP_MM_HMX_TILE_N_ROWS;
    const uint32_t r1           = r % HTP_MM_HMX_TILE_N_ROWS;
    const uint32_t n_k_tiles    = k_block / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t tile_vstride = HTP_MM_HMX_TILE_N_ELMS / 64;
    HVX_Vector * restrict tile_ptr = (HVX_Vector *) (vtcm_dst + (size_t) r0 * n_k_tiles * HTP_MM_HMX_TILE_N_ELMS) + (r1 / 2);

    if (!row0_valid && !row1_valid) {
        const HVX_Vector v_zero = Q6_V_vzero();
        for (uint32_t c0 = 0; c0 < n_k_tiles; ++c0) {
            *tile_ptr = v_zero;
            tile_ptr += tile_vstride;
        }
        return;
    }

    const uint32_t k_full = k_valid & ~31u;
    const uint32_t n_full = k_full / 32u;
    if (row0_valid && row1_valid) {
        tile_ptr = transfer_activation_row_pair_fp32_swiglu_main(
            tile_ptr, tile_vstride, g_row0, u_row0, g_row1, u_row1, n_full);
    } else if (row0_valid) {
        tile_ptr = transfer_activation_row_pair_fp32_swiglu_single(
            tile_ptr, tile_vstride, g_row0, u_row0, n_full, true);
    } else {
        tile_ptr = transfer_activation_row_pair_fp32_swiglu_single(
            tile_ptr, tile_vstride, g_row1, u_row1, n_full, false);
    }

    uint32_t c0 = n_full;
    if (k_full < k_valid) {
        transfer_activation_row_pair_fp32_swiglu_tail(
            tile_ptr, g_row0, u_row0, g_row1, u_row1, k_full, k_valid - k_full, row0_valid, row1_valid);
        tile_ptr += tile_vstride;
        c0++;
    }
    if (c0 < n_k_tiles) {
        const HVX_Vector v_zero = Q6_V_vzero();
        for (; c0 < n_k_tiles; ++c0) {
            *tile_ptr = v_zero;
            tile_ptr += tile_vstride;
        }
    }
}
