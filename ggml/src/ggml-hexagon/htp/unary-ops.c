#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>

#include "dma-queue.h"
#include "hex-fastdiv.h"
#include "hvx-exp.h"
#include "hvx-sigmoid.h"
#include "hvx-utils.h"
#include "unary-ops.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "htp-trace.h"

struct htp_unary_context;

typedef void (*unary_compute_fn_t)(const void * restrict src,
                                   void * restrict dst,
                                   uint32_t num_rows,
                                   const struct htp_unary_context * uctx);

typedef void (*unary_rms_norm_mul_compute_fn_t)(const void * restrict src,
                                                const void * restrict weight,
                                                void * restrict dst,
                                                uint32_t num_rows,
                                                const struct htp_unary_context * uctx);

typedef void (*unary_rms_norm_mul_add_compute_fn_t)(const void * restrict src,
                                                    const void * restrict weight,
                                                    const void * restrict add,
                                                    void * restrict dst,
                                                    uint32_t num_rows,
                                                    const struct htp_unary_context * uctx);

typedef void (*unary_tri_compute_fn_t)(const void * restrict src,
                                       void * restrict dst,
                                       uint32_t num_rows,
                                       uint32_t ir,
                                       const struct htp_unary_context * uctx);

typedef void (*unary_tile_compute_fn_t)(void * restrict dst,
                                        const void * restrict src,
                                        uint32_t tw,
                                        const struct htp_unary_context * uctx);

typedef void (*unary_tiled_tri_compute_fn_t)(const void * restrict src,
                                             void * restrict dst,
                                             uint32_t tile_elems,
                                             uint32_t col_start,
                                             uint32_t i01,
                                             uint32_t ne0,
                                             int32_t ttype);

struct htp_unary_context {
    struct htp_ops_context * octx;
    const struct htp_unary_kernel_params * kparams;

    void *                    compute;

    dma_addr_t                data_src0;
    dma_addr_t                data_src1;            // weight/scale tensor for RMS_NORM_MUL
    dma_addr_t                data_src2;            // residual tensor for RMS_NORM_MUL_ADD
    dma_addr_t                data_dst;

    size_t                    src0_data_row_size;   // actual data bytes per row
    size_t                    src1_data_row_size;
    size_t                    dst_data_row_size;    // actual data bytes per row

    size_t                    src0_row_size_aligned;
    size_t                    src1_row_size_aligned;
    size_t                    dst_row_size_aligned;

    size_t                    src0_vtcm_half_size;
    size_t                    src1_vtcm_half_size;
    size_t                    dst_vtcm_half_size;

    uint32_t                  block;
    uint32_t                  src0_nrows;
    uint32_t                  src0_nrows_per_hvx;
    uint32_t                  row_start;
    uint32_t                  nc;
    uint32_t                  col_tile;             // tiled mode
    bool                      broadcast_weight;

    uint8_t *                 vtcm_src0;
    uint8_t *                 vtcm_src1;
    uint8_t *                 vtcm_src2;
    uint8_t *                 vtcm_dst;

    size_t                    vtcm_src0_size_per_hvx;
    size_t                    vtcm_src1_size_per_hvx;
    size_t                    vtcm_src2_size_per_hvx;
    size_t                    vtcm_dst_size_per_hvx;
};

// Convert flat row index to DDR byte offset using the tensor's actual strides.
// ir = i1 + ne1*(i2 + ne2*i3)  =>  offset = i1*nb1 + i2*nb2 + i3*nb3
static inline size_t unary_row_offset(uint32_t ir,
                                      uint32_t ne1, uint32_t ne2,
                                      const struct fastdiv_values * div_ne1,
                                      const struct fastdiv_values * div_ne2,
                                      const struct fastdiv_values * div_ne12,
                                      size_t nb1, size_t nb2, size_t nb3) {
    const uint32_t i1 = fastmodulo(ir, ne1, div_ne1);
    const uint32_t ir_div_ne1 = fastdiv(ir, div_ne1);
    const uint32_t i2 = fastmodulo(ir_div_ne1, ne2, div_ne2);
    const uint32_t i3 = fastdiv(ir, div_ne12);
    return i1 * nb1 + i2 * nb2 + i3 * nb3;
}

// Safe DMA block size from row `ir`: clamp to the dim-1 slice boundary
// when non-contiguous so the nb1 stride stays valid for all rows.
static inline uint32_t unary_block_size(uint32_t ir,
                                        uint32_t end_row,
                                        uint32_t block,
                                        bool contig,
                                        uint32_t ne1,
                                        const struct fastdiv_values * div_ne1) {
    uint32_t limit = MIN(block, end_row - ir);

    if (!contig) {
        const uint32_t slice_end = (fastdiv(ir, div_ne1) + 1) * ne1;
        limit = MIN(limit, slice_end - ir);
    }

    return limit;
}

#define htp_unary_preamble            \
    const uint32_t ne00 = src->ne[0]; \
    const uint32_t ne01 = src->ne[1]; \
    const uint32_t ne02 = src->ne[2]; \
    const uint32_t ne03 = src->ne[3]; \
                                      \
    const uint32_t ne0 = dst->ne[0];  \
    const uint32_t ne1 = dst->ne[1];  \
    const uint32_t ne2 = dst->ne[2];  \
    const uint32_t ne3 = dst->ne[3];  \
                                      \
    const uint32_t nb00 = src->nb[0]; \
    const uint32_t nb01 = src->nb[1]; \
    const uint32_t nb02 = src->nb[2]; \
    const uint32_t nb03 = src->nb[3]; \
                                      \
    const uint32_t nb0 = dst->nb[0];  \
    const uint32_t nb1 = dst->nb[1];  \
    const uint32_t nb2 = dst->nb[2];  \
    const uint32_t nb3 = dst->nb[3];

#define htp_unary_op_preamble                                         \
    int32_t * op_params = uctx->octx->op_params;                      \
    const uint32_t ne0 = uctx->nc;                                    \
    const size_t src0_row_size_aligned = uctx->src0_row_size_aligned; \
    const size_t dst_row_size_aligned = uctx->dst_row_size_aligned;

static void scale_f32(const void * restrict src,
                      void * restrict dst,
                      const uint32_t num_rows,
                      const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    float scale = 0.f;
    float bias  = 0.f;
    memcpy(&scale, &op_params[0], sizeof(float));
    memcpy(&bias,  &op_params[1], sizeof(float));

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_scale_offset_f32_aa((uint8_t *) dst_local, (const uint8_t *) src_local, ne0, scale, bias);
    }
}

static void clamp_f32(const void * restrict src,
                      void * restrict dst,
                      const uint32_t num_rows,
                      const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    float min = 0.f;
    float max = 0.f;
    memcpy(&min, &op_params[0], sizeof(float));
    memcpy(&max, &op_params[1], sizeof(float));

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_clamp_scalar_f32(dst_local, src_local, min, max, ne0);
    }
}

static void leaky_relu_f32(const void * restrict src,
                           void * restrict dst,
                           const uint32_t num_rows,
                           const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    float negative_slope = 0.f;
    memcpy(&negative_slope, &op_params[0], sizeof(float));

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_leaky_relu_scalar_f32(dst_local, src_local, negative_slope, ne0);
    }
}

static void rms_norm_f32(const void * restrict src,
                         void * restrict dst,
                         const uint32_t num_rows,
                         const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    float epsilon = 0.f;
    float scale   = 0.f;
    memcpy(&epsilon, &op_params[0], sizeof(float));
    memcpy(&scale,   &op_params[1], sizeof(float));

    hvx_fast_rms_norm_f32_rows(
        (const uint8_t *) src, (uint8_t *) dst, num_rows,
        src0_row_size_aligned, dst_row_size_aligned, (int) ne0, epsilon, scale);
}

static void rms_norm_mul_f32(const void * restrict src,
                             const void * restrict weight,
                             void * restrict dst,
                             const uint32_t num_rows,
                             const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    float epsilon = 0.f;
    float scale   = 0.f;
    memcpy(&epsilon, &op_params[0], sizeof(float));
    memcpy(&scale,   &op_params[1], sizeof(float));

    const size_t weight_stride = uctx->broadcast_weight ? 0 : uctx->src1_row_size_aligned;
    hvx_fast_rms_norm_mul_f32_rows(
        (const uint8_t *) src, (const uint8_t *) weight, (uint8_t *) dst, num_rows,
        src0_row_size_aligned, weight_stride, dst_row_size_aligned, (int) ne0, epsilon, scale);
}

static void rms_norm_mul_add_f32(const void * restrict src,
                                 const void * restrict weight,
                                 const void * restrict add,
                                 void * restrict dst,
                                 const uint32_t num_rows,
                                 const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    float epsilon = 0.f;
    float scale   = 0.f;
    memcpy(&epsilon, &op_params[0], sizeof(float));
    memcpy(&scale,   &op_params[1], sizeof(float));

    const size_t add_row_size_aligned = src0_row_size_aligned;
    hvx_fast_rms_norm_mul_add_f32_rows(
        (const uint8_t *) src, (const uint8_t *) weight, (const uint8_t *) add, (uint8_t *) dst,
        num_rows, src0_row_size_aligned, add_row_size_aligned, dst_row_size_aligned,
        (int) ne0, epsilon, scale);
}

static void norm_f32(const void * restrict src,
                     void * restrict dst,
                     const uint32_t num_rows,
                     const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    float epsilon = 0.f;
    memcpy(&epsilon, op_params, sizeof(float));

    hvx_fast_norm_f32_rows(
        (const uint8_t *) src, (uint8_t *) dst, num_rows,
        src0_row_size_aligned, dst_row_size_aligned, (int) ne0, epsilon);
}

static void sqr_f32(const void * restrict src,
                    void * restrict dst,
                    const uint32_t num_rows,
                    const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_sqr_f32_aa((uint8_t *) dst_local, (const uint8_t *) src_local, ne0);
    }
}

static void sqrt_f32(const void * restrict src,
                     void * restrict dst,
                     const uint32_t num_rows,
                     const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_sqrt_f32_aa((uint8_t *) dst_local, (const uint8_t *) src_local, ne0);
    }
}

static void scale_f16(const void * restrict src,
                      void * restrict dst,
                      const uint32_t num_rows,
                      const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    float scale = 0.f;
    float bias  = 0.f;
    memcpy(&scale, &op_params[0], sizeof(float));
    memcpy(&bias,  &op_params[1], sizeof(float));

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_scale_offset_f16_aa((uint8_t *) dst_local, (const uint8_t *) src_local, ne0, scale, bias);
    }
}

static void clamp_f16(const void * restrict src,
                      void * restrict dst,
                      const uint32_t num_rows,
                      const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    float min = 0.f;
    float max = 0.f;
    memcpy(&min, &op_params[0], sizeof(float));
    memcpy(&max, &op_params[1], sizeof(float));

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_clamp_scalar_f16(dst_local, src_local, (_Float16) min, (_Float16) max, ne0);
    }
}

static void rms_norm_f16(const void * restrict src,
                         void * restrict dst,
                         const uint32_t num_rows,
                         const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    float epsilon = 0.f;
    memcpy(&epsilon, op_params, sizeof(float));

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_fast_rms_norm_f16((const uint8_t *) src_local, (uint8_t *) dst_local, ne0, epsilon);
    }
}

static void norm_f16(const void * restrict src,
                     void * restrict dst,
                     const uint32_t num_rows,
                     const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    float epsilon = 0.f;
    memcpy(&epsilon, op_params, sizeof(float));

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_fast_norm_f16((const uint8_t *) src_local, (uint8_t *) dst_local, ne0, epsilon);
    }
}

static void sqr_f16(const void * restrict src,
                    void * restrict dst,
                    const uint32_t num_rows,
                    const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_sqr_f16_aa((uint8_t *) dst_local, (const uint8_t *) src_local, ne0);
    }
}

static void sqrt_f16(const void * restrict src,
                     void * restrict dst,
                     const uint32_t num_rows,
                     const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_sqrt_f16_aa((uint8_t *) dst_local, (const uint8_t *) src_local, ne0);
    }
}

static void abs_f16(const void * restrict src,
                    void * restrict dst,
                    const uint32_t num_rows,
                    const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_abs_f16_aa((uint8_t *) dst_local, (const uint8_t *) src_local, ne0);
    }
}

static void log_f16(const void * restrict src,
                    void * restrict dst,
                    const uint32_t num_rows,
                    const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_log_f16_aa((uint8_t *) dst_local, (const uint8_t *) src_local, ne0);
    }
}

static void step_f16(const void * restrict src,
                     void * restrict dst,
                     const uint32_t num_rows,
                     const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_step_f16_aa((uint8_t *) dst_local, (const uint8_t *) src_local, ne0);
    }
}

static void ceil_f16(const void * restrict src,
                     void * restrict dst,
                     const uint32_t num_rows,
                     const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_ceil_f16_aa((uint8_t *) dst_local, (const uint8_t *) src_local, ne0);
    }
}

static void sgn_f16(const void * restrict src,
                    void * restrict dst,
                    const uint32_t num_rows,
                    const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_sgn_f16_aa((uint8_t *) dst_local, (const uint8_t *) src_local, ne0);
    }
}

static void l2_norm_f16(const void * restrict src,
                        void * restrict dst,
                        const uint32_t num_rows,
                        const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    float epsilon = 0.f;
    memcpy(&epsilon, op_params, sizeof(float));

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_f = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_f       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_fast_l2_norm_f16((const uint8_t *)src_f, (uint8_t *)dst_f, ne0, epsilon);
    }
}

static void neg_f32(const void * restrict src,
                    void * restrict dst,
                    const uint32_t num_rows,
                    const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_scale_f32_aa(dst_local, src_local, ne0, -1.0f);
    }
}

static void exp_f32(const void * restrict src,
                    void * restrict dst,
                    const uint32_t num_rows,
                    const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_exp_f32(dst_local, src_local, ne0, false);
    }
}

static inline HVX_Vector hvx_unary_fast_sigmoid_1vec_f32(HVX_Vector x) {
    const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);
    return hvx_vec_fast_sigmoid_f32_guard(x, one, max_exp, min_exp);
}

// 4-way ILP pure-qf32 sigmoid with optional pre/post affine scales (safe for in-place dst == src).
static __attribute__((noinline)) void hvx_affine_sigmoid_f32_aa(uint8_t * dst,
                                                                const uint8_t * src,
                                                                uint32_t n,
                                                                uint32_t flags,
                                                                float pre_scale,
                                                                float post_scale) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);

    HVX_Vector *       vdst = (HVX_Vector *) dst;
    const HVX_Vector * vsrc = (const HVX_Vector *) src;

    const bool do_pre         = (flags & HTP_UNARY_FLAG_PRE_SCALE)  != 0;
    const bool do_post        = (flags & HTP_UNARY_FLAG_POST_SCALE) != 0;
    const HVX_Vector v_pre    = hvx_vec_splat_f32(pre_scale);
    const HVX_Vector v_post   = hvx_vec_splat_f32(post_scale);

    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;

    uint32_t i = 0;
    _Pragma("clang loop unroll(disable)")
    for (; i + 4u <= nvec; i += 4u) {
        HVX_Vector x0 = vsrc[i + 0];
        HVX_Vector x1 = vsrc[i + 1];
        HVX_Vector x2 = vsrc[i + 2];
        HVX_Vector x3 = vsrc[i + 3];

        if (do_pre) {
            x0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, v_pre));
            x1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, v_pre));
            x2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, v_pre));
            x3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x3, v_pre));
        }

        HVX_Vector s0, s1, s2, s3;
        hvx_vec_sigmoid_f32x4(x0, x1, x2, x3, &s0, &s1, &s2, &s3);

        if (do_post) {
            s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, v_post));
            s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, v_post));
            s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, v_post));
            s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s3, v_post));
        }

        vdst[i + 0] = s0;
        vdst[i + 1] = s1;
        vdst[i + 2] = s2;
        vdst[i + 3] = s3;
    }
    _Pragma("clang loop unroll(disable)")
    for (; i < nvec; i++) {
        HVX_Vector x = vsrc[i];
        if (do_pre) {
            x = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, v_pre));
        }
        HVX_Vector y = hvx_unary_fast_sigmoid_1vec_f32(x);
        if (do_post) {
            y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, v_post));
        }
        vdst[i] = y;
    }
    if (nloe) {
        HVX_Vector x = vsrc[i];
        if (do_pre) {
            x = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, v_pre));
        }
        HVX_Vector y = hvx_unary_fast_sigmoid_1vec_f32(x);
        if (do_post) {
            y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, v_post));
        }
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(float), y);
    }
}

// 1-pass 4-way ILP pure-qf32 SiLU with optional pre_scale (safe for in-place dst == src).
static __attribute__((noinline)) void hvx_fast_silu_f32_aa(uint8_t * dst,
                                                           const uint8_t * src,
                                                           uint32_t n,
                                                           bool do_pre,
                                                           float pre_scale) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);

    HVX_Vector *       vdst = (HVX_Vector *) dst;
    const HVX_Vector * vsrc = (const HVX_Vector *) src;

    const HVX_Vector v_pre   = hvx_vec_splat_f32(pre_scale);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-85.0f);
    const HVX_Vector v_zero  = Q6_V_vzero();

    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;

    uint32_t i = 0;
    _Pragma("clang loop unroll(disable)")
    for (; i + 4u <= nvec; i += 4u) {
        HVX_Vector x0 = vsrc[i + 0];
        HVX_Vector x1 = vsrc[i + 1];
        HVX_Vector x2 = vsrc[i + 2];
        HVX_Vector x3 = vsrc[i + 3];

        if (do_pre) {
            x0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, v_pre));
            x1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, v_pre));
            x2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, v_pre));
            x3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x3, v_pre));
        }

        HVX_Vector s0, s1, s2, s3;
        hvx_vec_sigmoid_f32x4(x0, x1, x2, x3, &s0, &s1, &s2, &s3);

        vdst[i + 0] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x0, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, s0)), v_zero);
        vdst[i + 1] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x1, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, s1)), v_zero);
        vdst[i + 2] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x2, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, s2)), v_zero);
        vdst[i + 3] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x3, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x3, s3)), v_zero);
    }
    _Pragma("clang loop unroll(disable)")
    for (; i < nvec; i++) {
        HVX_Vector x = vsrc[i];
        if (do_pre) {
            x = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, v_pre));
        }
        const HVX_Vector sig = hvx_unary_fast_sigmoid_1vec_f32(x);
        vdst[i] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, sig)), v_zero);
    }
    if (nloe) {
        HVX_Vector x = vsrc[i];
        if (do_pre) {
            x = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, v_pre));
        }
        const HVX_Vector sig = hvx_unary_fast_sigmoid_1vec_f32(x);
        const HVX_Vector out = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, min_exp), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, sig)), v_zero);
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(float), out);
    }
}

static void sigmoid_f32(const void * restrict src,
                        void * restrict dst,
                        const uint32_t num_rows,
                        const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    const uint32_t flags = (uint32_t) op_params[15];

    float pre_scale  = 1.0f;
    float post_scale = 1.0f;
    if (flags & HTP_UNARY_FLAG_PRE_SCALE) {
        memcpy(&pre_scale, &op_params[1], sizeof(float));
    }
    if (flags & HTP_UNARY_FLAG_POST_SCALE) {
        memcpy(&post_scale, &op_params[2], sizeof(float));
    }

    // Flat single-call fast path when rows are tightly packed in VTCM (zero inter-row padding)
    if (num_rows > 1u &&
        src0_row_size_aligned == ne0 * sizeof(float) &&
        dst_row_size_aligned  == ne0 * sizeof(float)) {
        hvx_affine_sigmoid_f32_aa((uint8_t *) dst, (const uint8_t *) src, num_rows * ne0, flags, pre_scale, post_scale);
        return;
    }

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_affine_sigmoid_f32_aa(dst_local, src_local, ne0, flags, pre_scale, post_scale);
    }
}

// silu(x) = x * sigmoid(x)
static void silu_f32(const void * restrict src,
                     void * restrict dst,
                     const uint32_t num_rows,
                     const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    const uint32_t flags = (uint32_t) op_params[15];
    const bool do_pre    = (flags & HTP_UNARY_FLAG_PRE_SCALE) != 0;
    float pre_scale      = 1.0f;
    if (do_pre) {
        memcpy(&pre_scale, &op_params[1], sizeof(float));
    }

    // Flat single-call fast path when rows are tightly packed in VTCM (zero inter-row padding)
    if (num_rows > 1u &&
        src0_row_size_aligned == ne0 * sizeof(float) &&
        dst_row_size_aligned  == ne0 * sizeof(float)) {
        hvx_fast_silu_f32_aa((uint8_t *) dst, (const uint8_t *) src, num_rows * ne0, do_pre, pre_scale);
        return;
    }

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_fast_silu_f32_aa(dst_local, src_local, ne0, do_pre, pre_scale);
    }
}

// 4-way ILP GELU via folded Vqf32 cubic + x * sigmoid(2 * u), safe for in-place dst == src (0 HVX spills).
static __attribute__((noinline)) void hvx_gelu_f32_aa(uint8_t * dst, const uint8_t * src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);

    HVX_Vector *       vdst = (HVX_Vector *) dst;
    const HVX_Vector * vsrc = (const HVX_Vector *) src;

    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;

    uint32_t i = 0;
    #pragma clang loop unroll(disable)
    for (; i + 4u <= nvec; i += 4u) {
        HVX_Vector s0, s1, s2, s3;
        hvx_vec_gelu_sig_f32x4(vsrc[i + 0], vsrc[i + 1], vsrc[i + 2], vsrc[i + 3], &s0, &s1, &s2, &s3);

        // Reload vsrc before storing vdst so x0..x3 are not pinned across gelu_sig_f32x4 (0 HVX spills).
        __asm__("" : "+r"(vsrc) : : "memory");
        const HVX_Vector v_min_x = hvx_vec_splat_f32(-10.0f);
        const HVX_Vector v_zero  = Q6_V_vzero();
        const HVX_Vector x0 = vsrc[i + 0];
        const HVX_Vector x1 = vsrc[i + 1];
        const HVX_Vector x2 = vsrc[i + 2];
        const HVX_Vector x3 = vsrc[i + 3];
        const HVX_Vector y0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x0, v_min_x), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, s0)), v_zero);
        const HVX_Vector y1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x1, v_min_x), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, s1)), v_zero);
        const HVX_Vector y2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x2, v_min_x), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, s2)), v_zero);
        const HVX_Vector y3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x3, v_min_x), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x3, s3)), v_zero);

        vdst[i + 0] = y0;
        vdst[i + 1] = y1;
        vdst[i + 2] = y2;
        vdst[i + 3] = y3;
    }
    for (; i < nvec; i++) {
        vdst[i] = hvx_vec_gelu_f32(vsrc[i]);
    }
    if (nloe) {
        hvx_vec_store_a(&vdst[i], nloe * sizeof(float), hvx_vec_gelu_f32(vsrc[i]));
    }
}

// GELU_QUICK uses x * sigmoid(1.702 * x).
static inline HVX_Vector hvx_vec_gelu_quick_f32(HVX_Vector x) {
    const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);
    const HVX_Vector scaled  = hvx_vec_mul_f32_f32(x, hvx_vec_splat_f32(1.702f));
    const HVX_Vector sigmoid = hvx_vec_fast_sigmoid_f32_guard(scaled, one, max_exp, min_exp);

    return hvx_vec_mul_f32_f32(x, sigmoid);
}

// 4-way ILP GELU_QUICK, safe for in-place dst == src.
static __attribute__((noinline)) void hvx_gelu_quick_f32_aa(uint8_t * dst, const uint8_t * src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);

    HVX_Vector *       vdst = (HVX_Vector *) dst;
    const HVX_Vector * vsrc = (const HVX_Vector *) src;

    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;

    uint32_t i = 0;
    for (; i + 4u <= nvec; i += 4u) {
        const HVX_Vector v_k = hvx_vec_splat_f32(1.702f);
        const HVX_Vector sc0 = hvx_vec_mul_f32_f32(vsrc[i + 0], v_k);
        const HVX_Vector sc1 = hvx_vec_mul_f32_f32(vsrc[i + 1], v_k);
        const HVX_Vector sc2 = hvx_vec_mul_f32_f32(vsrc[i + 2], v_k);
        const HVX_Vector sc3 = hvx_vec_mul_f32_f32(vsrc[i + 3], v_k);

        HVX_Vector s0, s1, s2, s3;
        hvx_vec_sigmoid_f32x4(sc0, sc1, sc2, sc3, &s0, &s1, &s2, &s3);

        // Reload vsrc before storing vdst so x0..x3 are not pinned across sigmoid_f32x4 (0 HVX spills).
        __asm__("" : "+r"(vsrc) : : "memory");
        const HVX_Vector y0 = hvx_vec_mul_f32_f32(vsrc[i + 0], s0);
        const HVX_Vector y1 = hvx_vec_mul_f32_f32(vsrc[i + 1], s1);
        const HVX_Vector y2 = hvx_vec_mul_f32_f32(vsrc[i + 2], s2);
        const HVX_Vector y3 = hvx_vec_mul_f32_f32(vsrc[i + 3], s3);

        vdst[i + 0] = y0;
        vdst[i + 1] = y1;
        vdst[i + 2] = y2;
        vdst[i + 3] = y3;
    }
    for (; i < nvec; i++) {
        vdst[i] = hvx_vec_gelu_quick_f32(vsrc[i]);
    }
    if (nloe) {
        hvx_vec_store_a(&vdst[i], nloe * sizeof(float), hvx_vec_gelu_quick_f32(vsrc[i]));
    }
}

static void gelu_f32(const void * restrict src,
                     void * restrict dst,
                     const uint32_t num_rows,
                     const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    if (num_rows > 1 &&
        src0_row_size_aligned == ne0 * sizeof(float) &&
        dst_row_size_aligned  == ne0 * sizeof(float)) {
        hvx_gelu_f32_aa((uint8_t *) dst, (const uint8_t *) src, num_rows * ne0);
        return;
    }

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_gelu_f32_aa(dst_local, src_local, ne0);
    }
}

static void gelu_quick_f32(const void * restrict src,
                           void * restrict dst,
                           const uint32_t num_rows,
                           const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    if (num_rows > 1 &&
        src0_row_size_aligned == ne0 * sizeof(float) &&
        dst_row_size_aligned  == ne0 * sizeof(float)) {
        hvx_gelu_quick_f32_aa((uint8_t *) dst, (const uint8_t *) src, num_rows * ne0);
        return;
    }

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_gelu_quick_f32_aa(dst_local, src_local, ne0);
    }
}

static void gelu_erf_f32(const void * restrict src,
                         void * restrict dst,
                         const uint32_t num_rows,
                         const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    if (num_rows > 1 &&
        src0_row_size_aligned == ne0 * sizeof(float) &&
        dst_row_size_aligned  == ne0 * sizeof(float)) {
        hvx_gelu_erf_f32_aa((uint8_t *) dst, (const uint8_t *) src, num_rows * ne0);
        return;
    }

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *) src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *) dst + (ir * dst_row_size_aligned);

        hvx_gelu_erf_f32_aa(dst_local, src_local, ne0);
    }
}

static void tri_f32(const void * restrict src,
                    void * restrict dst,
                    const uint32_t num_rows,
                    const uint32_t ir,
                    const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    const int32_t ttype = op_params[0];
    const HVX_Vector zero = hvx_vec_splat_f32(0.0f);
    const uint32_t nvec  = ne0 / VLEN_FP32;
    const uint32_t nloe  = ne0 % VLEN_FP32;

    const uint32_t ne01 = uctx->octx->src[0]->ne[1];
    const struct fastdiv_values * div_ne01 = &uctx->kparams->div_ne01;

    for (uint32_t b = 0; b < num_rows; b++) {
        const uint32_t abs_row = ir + b;
        const uint32_t i01     = fastmodulo(abs_row, ne01, div_ne01);

        const HVX_Vector * restrict v_src = (const HVX_Vector *) ((const uint8_t *) src + b * src0_row_size_aligned);
        HVX_Vector * restrict v_dst       = (HVX_Vector *) ((uint8_t *) dst + b * dst_row_size_aligned);

        uint32_t boundary;
        int      keep_left;
        switch (ttype) {
            case 0: boundary = i01;     keep_left = 0; break;  // keep col >= row
            case 1: boundary = i01 + 1; keep_left = 0; break;  // keep col > row
            case 2: boundary = i01 + 1; keep_left = 1; break;  // keep col <= row
            case 3: boundary = i01;     keep_left = 1; break;  // keep col < row
            default: boundary = 0; keep_left = 0; break;
        }
        if (boundary > ne0) boundary = ne0;

        // Full HVX vectors - each starts at a 128-byte aligned offset
        for (uint32_t i = 0; i < nvec; i++) {
            const uint32_t vec_start = i * VLEN_FP32;
            const uint32_t vec_end   = vec_start + VLEN_FP32;
            if (keep_left) {
                if (vec_end <= boundary) {
                    v_dst[i] = v_src[i];
                } else if (vec_start >= boundary) {
                    v_dst[i] = zero;
                } else {
                    HVX_VectorPred mask = Q6_Q_vsetq_R((boundary - vec_start) * sizeof(float));
                    v_dst[i]            = Q6_V_vmux_QVV(mask, v_src[i], zero);
                }
            } else {
                if (vec_end <= boundary) {
                    v_dst[i] = zero;
                } else if (vec_start >= boundary) {
                    v_dst[i] = v_src[i];
                } else {
                    HVX_VectorPred mask = Q6_Q_vsetq_R((boundary - vec_start) * sizeof(float));
                    v_dst[i]            = Q6_V_vmux_QVV(mask, zero, v_src[i]);
                }
            }
        }

        // Tail elements (row_elems not a multiple of VLEN_FP32)
        if (nloe > 0) {
            const uint32_t abs_start = nvec * VLEN_FP32;
            const uint32_t abs_end   = abs_start + nloe;
            HVX_Vector     tail_val;
            if (keep_left) {
                if (abs_end <= boundary) {
                    tail_val = v_src[nvec];
                } else if (abs_start >= boundary) {
                    tail_val = zero;
                } else {
                    HVX_VectorPred mask = Q6_Q_vsetq_R((boundary - abs_start) * sizeof(float));
                    tail_val            = Q6_V_vmux_QVV(mask, v_src[nvec], zero);
                }
            } else {
                if (abs_end <= boundary) {
                    tail_val = zero;
                } else if (abs_start >= boundary) {
                    tail_val = v_src[nvec];
                } else {
                    HVX_VectorPred mask = Q6_Q_vsetq_R((boundary - abs_start) * sizeof(float));
                    tail_val            = Q6_V_vmux_QVV(mask, zero, v_src[nvec]);
                }
            }
            hvx_vec_store_a(&v_dst[nvec], nloe * sizeof(float), tail_val);
        }
    }
}

// Low-register-pressure exp(x) for softplus(x) = (x > 20) ? x : log(1 + exp(x)).
// Clamps x to [-87.0f, 21.0f] so 2^i * 2^f stays strictly normal, using degree-5 Chebyshev
// minimax for 2^f on [-0.5, 0.5] (< 1.8e-7 rel error, ~10 fewer HVX constants than hvx_vec_exp_f32).
static inline HVX_Vector hvx_vec_exp_softplus_f32(HVX_Vector x) {
    const HVX_Vector v_min_x = hvx_vec_splat_f32(-87.0f);
    const HVX_Vector v_max_x = hvx_vec_splat_f32(21.0f);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_log2e = hvx_vec_splat_f32(1.4426950408889634f);
    const HVX_Vector v_one   = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_c5    = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(0.001340043f), v_zero);
    const HVX_Vector v_c4    = hvx_vec_splat_f32(0.009676037f);
    const HVX_Vector v_c3    = hvx_vec_splat_f32(0.055503272f);
    const HVX_Vector v_c2    = hvx_vec_splat_f32(0.240221074f);
    const HVX_Vector v_c1    = hvx_vec_splat_f32(0.693147207f);

    const HVX_Vector xc = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, v_min_x), v_max_x);
    const HVX_Vector g  = Q6_Vqf32_vmpy_VsfVsf(xc, v_log2e);
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_r2n = Q6_V_vsplat_R(0x4b400000); // 1.5 * 2^23 (exact IEEE round-to-nearest-even)
    const HVX_Vector rnd   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g, v_r2n));
    const HVX_Vector iv    = Q6_Vw_vsub_VwVw(rnd, v_r2n);
#else
    const HVX_Vector v_half      = hvx_vec_splat_f32(0.5f);
    const HVX_Vector v_sign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector g_sf        = Q6_Vsf_equals_Vqf32(g);
    const HVX_Vector s_half      = Q6_V_vor_VV(v_half, Q6_V_vand_VV(g_sf, v_sign_mask));
    const HVX_Vector iv          = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(g_sf, s_half)));
#endif
    const HVX_Vector f = Q6_Vqf32_vsub_Vqf32Vsf(g, Q6_Vsf_equals_Vw(iv));

    HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f, v_c5), v_c4);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), v_c3);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), v_c2);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), v_c1);
    p            = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, f), v_one);

    const HVX_Vector e = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(p), iv, 23);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, v_min_x), e, v_zero);
}

// softplus(x) = log(1 + exp(x))
// Match CPU reference: return x for x > 20 to avoid overflow.
static __attribute__((noinline)) void hvx_softplus_f32_aa(uint8_t * dst, const uint8_t * src, uint32_t n) {
    const HVX_Vector * v_src = (const HVX_Vector *) src;
    HVX_Vector *       v_dst = (HVX_Vector *) dst;

    const HVX_Vector twenty = hvx_vec_splat_f32(20.0f);
    const HVX_Vector one    = hvx_vec_splat_f32(1.0f);

    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;

    _Pragma("clang loop unroll(disable)")
    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector x              = v_src[i];
        HVX_VectorPred pred_gt20  = Q6_Q_vcmp_gt_VsfVsf(x, twenty);
        HVX_Vector expx           = hvx_vec_exp_softplus_f32(x);
        HVX_Vector logv           = hvx_vec_log_f32(hvx_vec_add_f32_f32(one, expx));
        v_dst[i]                  = Q6_V_vmux_QVV(pred_gt20, x, logv);
    }

    if (nloe > 0) {
        HVX_Vector x             = v_src[nvec];
        HVX_VectorPred pred_gt20 = Q6_Q_vcmp_gt_VsfVsf(x, twenty);
        HVX_Vector expx          = hvx_vec_exp_softplus_f32(x);
        HVX_Vector logv          = hvx_vec_log_f32(hvx_vec_add_f32_f32(one, expx));
        HVX_Vector sp            = Q6_V_vmux_QVV(pred_gt20, x, logv);
        hvx_vec_store_a((void *) &v_dst[nvec], nloe * sizeof(float), sp);
    }
}

static void softplus_f32(const void * restrict src,
                         void * restrict dst,
                         const uint32_t num_rows,
                         const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_softplus_f32_aa(dst_local, src_local, ne0);
    }
}

static void l2_norm_f32(const void * restrict src,
                        void * restrict dst,
                        const uint32_t num_rows,
                        const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    float epsilon = 0.f;
    memcpy(&epsilon, op_params, sizeof(float));

    hvx_fast_l2_norm_f32_rows(
        (const uint8_t *) src, (uint8_t *) dst, num_rows,
        src0_row_size_aligned, dst_row_size_aligned, (int) ne0, epsilon);
}

static inline HVX_VectorPair hvx_fwht_stage_pair(HVX_Vector v0, HVX_Vector v1, int32_t b) {
    // Keep vectors in IEEE sf across untyped vshuff permutes (HVX v79+ XQF32 compliance).
    HVX_VectorPair p = Q6_W_vshuff_VVR(v1, v0, b);
    HVX_Vector s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p), Q6_V_hi_W(p)));
    HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(Q6_V_lo_W(p), Q6_V_hi_W(p)));
    return Q6_W_vshuff_VVR(d, s, b);
}

static inline HVX_VectorPair hvx_fwht32_pair(HVX_Vector v0_sf, HVX_Vector v1_sf, HVX_Vector v_scale) {
    HVX_Vector v0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0_sf, v_scale));
    HVX_Vector v1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1_sf, v_scale));
    HVX_VectorPair p;
    p = hvx_fwht_stage_pair(v0, v1, 4);
    p = hvx_fwht_stage_pair(Q6_V_lo_W(p), Q6_V_hi_W(p), 8);
    p = hvx_fwht_stage_pair(Q6_V_lo_W(p), Q6_V_hi_W(p), 16);
    p = hvx_fwht_stage_pair(Q6_V_lo_W(p), Q6_V_hi_W(p), 32);
    p = hvx_fwht_stage_pair(Q6_V_lo_W(p), Q6_V_hi_W(p), 64);
    return p;
}

static inline void hvx_fwht_store32(HVX_Vector * restrict v_dst, HVX_VectorPair p) {
    v_dst[0] = Q6_V_lo_W(p);
}

static inline void hvx_fwht_store64(HVX_Vector * restrict v_dst, HVX_VectorPair p) {
    HVX_Vector u = Q6_V_lo_W(p);
    HVX_Vector v = Q6_V_hi_W(p);
    v_dst[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(u, v));
    v_dst[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(u, v));
}

static inline void hvx_fwht_tail_f32(HVX_Vector * restrict v_dst, uint32_t nvec) {
    uint32_t len_vec = 2;
    for (; len_vec * 2 < nvec; len_vec <<= 2) {
        const uint32_t step = len_vec * 4;
        for (uint32_t i = 0; i < nvec; i += step) {
            for (uint32_t j = 0; j < len_vec; j++) {
                HVX_Vector a0 = v_dst[i + j];
                HVX_Vector a1 = v_dst[i + j + len_vec];
                HVX_Vector a2 = v_dst[i + j + 2 * len_vec];
                HVX_Vector a3 = v_dst[i + j + 3 * len_vec];

                HVX_Vector t0 = Q6_Vqf32_vadd_VsfVsf(a0, a1);
                HVX_Vector t1 = Q6_Vqf32_vsub_VsfVsf(a0, a1);
                HVX_Vector t2 = Q6_Vqf32_vadd_VsfVsf(a2, a3);
                HVX_Vector t3 = Q6_Vqf32_vsub_VsfVsf(a2, a3);

                v_dst[i + j]               = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t0, t2));
                v_dst[i + j + len_vec]     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t1, t3));
                v_dst[i + j + 2 * len_vec] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(t0, t2));
                v_dst[i + j + 3 * len_vec] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(t1, t3));
            }
        }
    }

    if (len_vec < nvec) {
        for (uint32_t i = 0; i < nvec; i += 2 * len_vec) {
            for (uint32_t j = 0; j < len_vec; j++) {
                HVX_Vector u = v_dst[i + j];
                HVX_Vector v = v_dst[i + len_vec + j];
                v_dst[i + j]           = hvx_vec_add_f32_f32(u, v);
                v_dst[i + len_vec + j] = hvx_vec_sub_f32_f32(u, v);
            }
        }
    }
}

static inline void hvx_fwht_row_f32(const uint8_t * restrict src, uint8_t * restrict dst, uint32_t n, HVX_Vector v_scale) {
    const HVX_Vector * restrict v_src = (const HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;
    const uint32_t nvec               = n / VLEN_FP32;

    if (nvec == 1) {
        HVX_VectorPair p = hvx_fwht32_pair(v_src[0], v_src[0], v_scale);
        hvx_fwht_store32(v_dst, p);
        return;
    }

    for (uint32_t i = 0; i < nvec; i += 2) {
        HVX_VectorPair p = hvx_fwht32_pair(v_src[i], v_src[i + 1], v_scale);
        hvx_fwht_store64(&v_dst[i], p);
    }

    hvx_fwht_tail_f32(v_dst, nvec);
}

static inline void hvx_fwht_row_f16(const uint8_t * restrict src, uint8_t * restrict dst, uint32_t n, HVX_Vector v_scale) {
    const HVX_Vector * restrict v_src = (const HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;
    const uint32_t nvec               = n / VLEN_FP32;

    if (nvec == 1) {
        HVX_Vector v0 = Q6_V_lo_W(hvx_vec_f16_to_f32(v_src[0]));
        HVX_VectorPair p = hvx_fwht32_pair(v0, v0, v_scale);
        hvx_fwht_store32(v_dst, p);
        return;
    }

    const uint32_t nvec_f16 = n / VLEN_FP16;
    for (uint32_t i = 0; i < nvec_f16; i++) {
        HVX_VectorPair f32p = hvx_vec_f16_to_f32(v_src[i]);
        HVX_VectorPair p    = hvx_fwht32_pair(Q6_V_lo_W(f32p), Q6_V_hi_W(f32p), v_scale);
        hvx_fwht_store64(&v_dst[2 * i], p);
    }

    hvx_fwht_tail_f32(v_dst, nvec);
}

static void hadamard_f32(const void * restrict src,
                         void * restrict dst,
                         const uint32_t num_rows,
                         const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    const HVX_Vector v_scale = hvx_vec_splat_f32(1.0f / sqrtf((float) ne0));

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_row = (const uint8_t *) src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_row       = (uint8_t *) dst + (ir * dst_row_size_aligned);

        hvx_fwht_row_f32(src_row, dst_row, ne0, v_scale);
    }
}

static void hadamard_f16(const void * restrict src,
                         void * restrict dst,
                         const uint32_t num_rows,
                         const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;
    const HVX_Vector v_scale = hvx_vec_splat_f32(1.0f / sqrtf((float) ne0));

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_row = (const uint8_t *) src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_row       = (uint8_t *) dst + (ir * dst_row_size_aligned);

        hvx_fwht_row_f16(src_row, dst_row, ne0, v_scale);
    }
}

static void tanh_f32(const void * restrict src,
                     void * restrict dst,
                     const uint32_t num_rows,
                     const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_tanh_f32_aa(dst_local, src_local, ne0);
    }
}

static void abs_f32(const void * restrict src,
                    void * restrict dst,
                    const uint32_t num_rows,
                    const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_abs_f32_aa(dst_local, src_local, ne0);
    }
}

static void relu_f32(const void * restrict src,
                     void * restrict dst,
                     const uint32_t num_rows,
                     const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_max_scalar_f32(dst_local, src_local, 0.0f, ne0);
    }
}

static void step_f32(const void * restrict src,
                     void * restrict dst,
                     const uint32_t num_rows,
                     const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_step_f32_aa(dst_local, src_local, ne0);
    }
}

static void ceil_f32(const void * restrict src,
                     void * restrict dst,
                     const uint32_t num_rows,
                     const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_ceil_f32_aa(dst_local, src_local, ne0);
    }
}

static void sgn_f32(const void * restrict src,
                    void * restrict dst,
                    const uint32_t num_rows,
                    const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_sgn_f32_aa(dst_local, src_local, ne0);
    }
}

static void log_f32(const void * restrict src,
                    void * restrict dst,
                    const uint32_t num_rows,
                    const struct htp_unary_context * uctx) {
    htp_unary_op_preamble;

    for (uint32_t ir = 0; ir < num_rows; ir++) {
        const uint8_t * restrict src_local = (const uint8_t *)src + (ir * src0_row_size_aligned);
        uint8_t * restrict dst_local       = (uint8_t *)dst + (ir * dst_row_size_aligned);

        hvx_log_f32_aa(dst_local, src_local, ne0);
    }
}

#// Pointwise unary ops on one column tile in VTCM.
static void tile_scale_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    float scale = 0.f;
    float bias  = 0.f;
    memcpy(&scale, &uctx->octx->op_params[0], sizeof(float));
    memcpy(&bias,  &uctx->octx->op_params[1], sizeof(float));
    hvx_scale_offset_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw, scale, bias);
}

static void tile_clamp_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    float min = 0.f;
    float max = 0.f;
    memcpy(&min, &uctx->octx->op_params[0], sizeof(float));
    memcpy(&max, &uctx->octx->op_params[1], sizeof(float));
    hvx_clamp_scalar_f32((uint8_t *) dst, (const uint8_t *) src, min, max, tw);
}

static void tile_leaky_relu_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    float negative_slope = 0.f;
    memcpy(&negative_slope, &uctx->octx->op_params[0], sizeof(float));
    hvx_leaky_relu_scalar_f32((uint8_t *) dst, (const uint8_t *) src, negative_slope, tw);
}

static void tile_sqr_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_sqr_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw);
}

static void tile_sqrt_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_sqrt_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw);
}

static void tile_neg_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_scale_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw, -1.0f);
}

static void tile_exp_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_exp_f32((uint8_t *) dst, (const uint8_t *) src, tw, false);
}

static void tile_sigmoid_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    const int32_t * op_params = uctx->octx->op_params;
    const uint32_t flags      = (uint32_t) op_params[15];
    float pre_scale  = 1.0f;
    float post_scale = 1.0f;
    if (flags & HTP_UNARY_FLAG_PRE_SCALE) {
        memcpy(&pre_scale, &op_params[1], sizeof(float));
    }
    if (flags & HTP_UNARY_FLAG_POST_SCALE) {
        memcpy(&post_scale, &op_params[2], sizeof(float));
    }
    hvx_affine_sigmoid_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw, flags, pre_scale, post_scale);
}

static void tile_silu_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    const int32_t * op_params = uctx->octx->op_params;
    const uint32_t flags      = (uint32_t) op_params[15];
    const bool do_pre         = (flags & HTP_UNARY_FLAG_PRE_SCALE) != 0;
    float pre_scale           = 1.0f;
    if (do_pre) {
        memcpy(&pre_scale, &op_params[1], sizeof(float));
    }
    hvx_fast_silu_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw, do_pre, pre_scale);
}

static void tile_gelu_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_gelu_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw);
}

static void tile_gelu_quick_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_gelu_quick_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw);
}

static void tile_gelu_erf_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_gelu_erf_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw);
}

static void tile_softplus_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_softplus_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw);
}

static void tile_tanh_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_tanh_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw);
}

static void tile_abs_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_abs_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw);
}

static void tile_log_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_log_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw);
}

static void tile_relu_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_max_scalar_f32((uint8_t *) dst, (const uint8_t *) src, 0.0f, tw);
}

static void tile_step_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_step_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw);
}

static void tile_ceil_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_ceil_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw);
}

static void tile_sgn_f32(void * restrict dst, const void * restrict src, uint32_t tw, const struct htp_unary_context * uctx) {
    (void) uctx;
    hvx_sgn_f32_aa((uint8_t *) dst, (const uint8_t *) src, tw);
}

static void tri_apply_tile_f32(const void * restrict src, void * restrict dst,
                               uint32_t tile_elems, uint32_t col_start, uint32_t i01,
                               uint32_t ne0, int32_t ttype) {
    const HVX_Vector * restrict v_src = (const HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;
    const HVX_Vector zero = hvx_vec_splat_f32(0.0f);

    uint32_t boundary;
    int      keep_left;
    switch (ttype) {
        case 0: boundary = i01;     keep_left = 0; break;
        case 1: boundary = i01 + 1; keep_left = 0; break;
        case 2: boundary = i01 + 1; keep_left = 1; break;
        case 3: boundary = i01;     keep_left = 1; break;
        default: boundary = 0; keep_left = 0; break;
    }
    if (boundary > ne0) boundary = ne0;

    const uint32_t nvec = tile_elems / VLEN_FP32;
    const uint32_t nloe = tile_elems % VLEN_FP32;

    for (uint32_t i = 0; i < nvec; i++) {
        const uint32_t abs_start = col_start + i * VLEN_FP32;
        const uint32_t abs_end   = abs_start + VLEN_FP32;
        if (keep_left) {
            if (abs_end <= boundary) {
                v_dst[i] = v_src[i];
            } else if (abs_start >= boundary) {
                v_dst[i] = zero;
            } else {
                HVX_VectorPred mask = Q6_Q_vsetq_R((boundary - abs_start) * sizeof(float));
                v_dst[i]            = Q6_V_vmux_QVV(mask, v_src[i], zero);
            }
        } else {
            if (abs_end <= boundary) {
                v_dst[i] = zero;
            } else if (abs_start >= boundary) {
                v_dst[i] = v_src[i];
            } else {
                HVX_VectorPred mask = Q6_Q_vsetq_R((boundary - abs_start) * sizeof(float));
                v_dst[i]            = Q6_V_vmux_QVV(mask, zero, v_src[i]);
            }
        }
    }

    if (nloe > 0) {
        const uint32_t abs_start = col_start + nvec * VLEN_FP32;
        const uint32_t abs_end   = abs_start + nloe;
        HVX_Vector     tail_val;
        if (keep_left) {
            if (abs_end <= boundary) {
                tail_val = v_src[nvec];
            } else if (abs_start >= boundary) {
                tail_val = zero;
            } else {
                HVX_VectorPred mask = Q6_Q_vsetq_R((boundary - abs_start) * sizeof(float));
                tail_val            = Q6_V_vmux_QVV(mask, v_src[nvec], zero);
            }
        } else {
            if (abs_end <= boundary) {
                tail_val = zero;
            } else if (abs_start >= boundary) {
                tail_val = v_src[nvec];
            } else {
                HVX_VectorPred mask = Q6_Q_vsetq_R((boundary - abs_start) * sizeof(float));
                tail_val            = Q6_V_vmux_QVV(mask, zero, v_src[nvec]);
            }
        }
        hvx_vec_store_a(&v_dst[nvec], nloe * sizeof(float), tail_val);
    }
}

// 1. Standard row-block unary task (F32 and F16).
static void unary_thread_row_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_unary_context * uctx = (const struct htp_unary_context *) data;
    struct htp_ops_context * octx = uctx->octx;
    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * dst = octx->dst;
    struct htp_thread_trace * tr = th->trace;

    htp_unary_preamble;

    const uint32_t src0_nrows_per_hvx = uctx->src0_nrows_per_hvx;
    const size_t src0_data_row_size = uctx->src0_data_row_size;
    const size_t dst_data_row_size  = uctx->dst_data_row_size;
    const size_t src0_row_size_aligned = uctx->src0_row_size_aligned;
    const size_t dst_row_size_aligned  = uctx->dst_row_size_aligned;

    const uint32_t src0_nrows = uctx->src0_nrows;
    const uint32_t src0_start_row = uctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, uctx->row_start + src0_nrows);

    if (src0_start_row >= src0_end_row) {
        return;
    }

    const dma_addr_t data_src = uctx->data_src0;
    const dma_addr_t data_dst = uctx->data_dst;

    uint8_t * src0_vtcm_data = uctx->vtcm_src0 + (ith * uctx->vtcm_src0_size_per_hvx);
    uint8_t * dst_vtcm_data  = uctx->vtcm_dst + (ith * uctx->vtcm_dst_size_per_hvx);

    const size_t src0_vtcm_half_size = uctx->src0_vtcm_half_size;
    const size_t dst_vtcm_half_size  = uctx->dst_vtcm_half_size;

    const bool src0_contig = uctx->kparams->src0_contig;
    const uint32_t BLOCK   = uctx->block;

    const struct fastdiv_values * div_ne01  = &uctx->kparams->div_ne01;
    const struct fastdiv_values * div_ne02  = &uctx->kparams->div_ne02;
    const struct fastdiv_values * div_ne012 = &uctx->kparams->div_ne012;

    dma_queue * dma_q = th->dma_q;

    for (uint32_t ir = src0_start_row, vtcm_idx = 0; ir < src0_end_row && vtcm_idx < 2; vtcm_idx++) {
        const uint32_t block_size = unary_block_size(ir, src0_end_row, BLOCK, src0_contig, ne01, div_ne01);

        dma_queue_push(dma_q,
            dma_make_data(data_dst, dst_vtcm_data + (vtcm_idx * dst_vtcm_half_size)),
            nb1, dst_row_size_aligned, dst_data_row_size, 0);

        const size_t src0_off = src0_contig ? ((size_t) ir * nb01) :
            unary_row_offset(ir, ne01, ne02, div_ne01, div_ne02, div_ne012, nb01, nb02, nb03);
        dma_queue_push(dma_q,
            dma_make_data(src0_vtcm_data + (vtcm_idx * src0_vtcm_half_size), data_src + src0_off),
            src0_row_size_aligned, nb01, src0_data_row_size, block_size);

        ir += block_size;
    }

    unary_compute_fn_t compute = (unary_compute_fn_t) uctx->compute;

    for (uint32_t ir = src0_start_row; ir < src0_end_row; ) {
        const uint32_t block_size = unary_block_size(ir, src0_end_row, BLOCK, src0_contig, ne01, div_ne01);

        void * dst_vtcm  = (void *) (uintptr_t) dma_queue_pop(dma_q).src;
        void * src0_vtcm = (void *) (uintptr_t) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir);
        compute(src0_vtcm, dst_vtcm, block_size, uctx);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir);

        const size_t dst_off = (size_t) ir * nb1;
        dma_queue_push(dma_q,
            dma_make_data(data_dst + dst_off, dst_vtcm),
            nb1, dst_row_size_aligned, dst_data_row_size, block_size);

        const uint32_t next_ir = ir + block_size;
        if (next_ir < src0_end_row) {
            const uint32_t next_block_size = unary_block_size(next_ir, src0_end_row, BLOCK, src0_contig,
                                                              ne01, div_ne01);
            const uint32_t pref_ir = next_ir + next_block_size;
            if (pref_ir < src0_end_row) {
                const uint32_t pref_block_size = unary_block_size(pref_ir, src0_end_row, BLOCK, src0_contig,
                                                                  ne01, div_ne01);
                const size_t src0_pref_off = src0_contig ? ((size_t) pref_ir * nb01) :
                    unary_row_offset(pref_ir, ne01, ne02, div_ne01, div_ne02, div_ne012, nb01, nb02, nb03);
                dma_queue_push(dma_q,
                    dma_make_data(src0_vtcm, data_src + src0_pref_off),
                    src0_row_size_aligned, nb01, src0_data_row_size, pref_block_size);
            }
        }
        ir += block_size;
    }

    dma_queue_flush(dma_q);
}

// 2. RMS_NORM_MUL row-block task with weight buffer.
static void unary_thread_rms_norm_mul_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_unary_context * uctx = (const struct htp_unary_context *) data;
    struct htp_ops_context * octx = uctx->octx;
    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * dst = octx->dst;
    struct htp_thread_trace * tr = th->trace;

    htp_unary_preamble;

    const uint32_t src0_nrows_per_hvx = uctx->src0_nrows_per_hvx;
    const size_t src0_data_row_size = uctx->src0_data_row_size;
    const size_t dst_data_row_size  = uctx->dst_data_row_size;
    const size_t src0_row_size_aligned = uctx->src0_row_size_aligned;
    const size_t dst_row_size_aligned  = uctx->dst_row_size_aligned;

    const uint32_t src0_nrows = uctx->src0_nrows;
    const uint32_t src0_start_row = uctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, uctx->row_start + src0_nrows);

    if (src0_start_row >= src0_end_row) {
        return;
    }

    const dma_addr_t data_src  = uctx->data_src0;
    const dma_addr_t data_src1 = uctx->data_src1;
    const dma_addr_t data_dst  = uctx->data_dst;

    const struct htp_tensor * src1 = octx->src[1];
    const uint32_t nb11 = src1->nb[1];
    const uint32_t nb12 = src1->nb[2];
    const uint32_t nb13 = src1->nb[3];

    uint8_t * src0_vtcm_data = uctx->vtcm_src0 + (ith * uctx->vtcm_src0_size_per_hvx);
    uint8_t * src1_vtcm_data = uctx->vtcm_src1 ? (uctx->vtcm_src1 + (ith * uctx->vtcm_src1_size_per_hvx)) : NULL;
    uint8_t * dst_vtcm_data  = uctx->vtcm_dst + (ith * uctx->vtcm_dst_size_per_hvx);

    const size_t src0_vtcm_half_size = uctx->src0_vtcm_half_size;
    const size_t src1_vtcm_half_size = uctx->src1_vtcm_half_size;
    const size_t dst_vtcm_half_size  = uctx->dst_vtcm_half_size;

    const bool src0_contig  = uctx->kparams->src0_contig;
    const bool src1_contig  = uctx->kparams->src1_contig;
    const bool block_contig = src0_contig && src1_contig;
    const uint32_t BLOCK    = uctx->block;

    const struct fastdiv_values * div_ne01  = &uctx->kparams->div_ne01;
    const struct fastdiv_values * div_ne02  = &uctx->kparams->div_ne02;
    const struct fastdiv_values * div_ne012 = &uctx->kparams->div_ne012;

    dma_queue * dma_q = th->dma_q;

    if (uctx->broadcast_weight) {
        dma_queue_push(dma_q, dma_make_data(src1_vtcm_data, data_src1),
                       uctx->src1_row_size_aligned, 0, uctx->src1_data_row_size, 1);
        dma_queue_flush(dma_q);
    }

    for (uint32_t ir = src0_start_row, vtcm_idx = 0; ir < src0_end_row && vtcm_idx < 2; vtcm_idx++) {
        const uint32_t block_size = unary_block_size(ir, src0_end_row, BLOCK, block_contig, ne01, div_ne01);

        dma_queue_push(dma_q,
            dma_make_data(data_dst, dst_vtcm_data + (vtcm_idx * dst_vtcm_half_size)),
            nb1, dst_row_size_aligned, dst_data_row_size, 0);

        const size_t src0_off = src0_contig ? ((size_t) ir * nb01) :
            unary_row_offset(ir, ne01, ne02, div_ne01, div_ne02, div_ne012, nb01, nb02, nb03);
        dma_queue_push(dma_q,
            dma_make_data(src0_vtcm_data + (vtcm_idx * src0_vtcm_half_size), data_src + src0_off),
            src0_row_size_aligned, nb01, src0_data_row_size, block_size);

        if (!uctx->broadcast_weight) {
            const size_t src1_off = src1_contig ? ((size_t) ir * nb11) :
                unary_row_offset(ir, ne01, ne02, div_ne01, div_ne02, div_ne012, nb11, nb12, nb13);
            dma_queue_push(dma_q,
                dma_make_data(src1_vtcm_data + (vtcm_idx * src1_vtcm_half_size), data_src1 + src1_off),
                uctx->src1_row_size_aligned, nb11, uctx->src1_data_row_size, block_size);
        }

        ir += block_size;
    }

    unary_rms_norm_mul_compute_fn_t compute = (unary_rms_norm_mul_compute_fn_t) uctx->compute;

    for (uint32_t ir = src0_start_row; ir < src0_end_row; ) {
        const uint32_t block_size = unary_block_size(ir, src0_end_row, BLOCK, block_contig, ne01, div_ne01);

        void * dst_vtcm  = (void *) (uintptr_t) dma_queue_pop(dma_q).src;
        void * src0_vtcm = (void *) (uintptr_t) dma_queue_pop(dma_q).dst;
        void * src1_vtcm = NULL;
        if (!uctx->broadcast_weight) {
            src1_vtcm = (void *) (uintptr_t) dma_queue_pop(dma_q).dst;
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir);
        const void * w = uctx->broadcast_weight ? (const void *) src1_vtcm_data : src1_vtcm;
        compute(src0_vtcm, w, dst_vtcm, block_size, uctx);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir);

        const size_t dst_off = (size_t) ir * nb1;
        dma_queue_push(dma_q,
            dma_make_data(data_dst + dst_off, dst_vtcm),
            nb1, dst_row_size_aligned, dst_data_row_size, block_size);

        const uint32_t next_ir = ir + block_size;
        if (next_ir < src0_end_row) {
            const uint32_t next_block_size = unary_block_size(next_ir, src0_end_row, BLOCK, block_contig,
                                                              ne01, div_ne01);
            const uint32_t pref_ir = next_ir + next_block_size;
            if (pref_ir < src0_end_row) {
                const uint32_t pref_block_size = unary_block_size(pref_ir, src0_end_row, BLOCK, block_contig,
                                                                  ne01, div_ne01);
                const size_t src0_pref_off = src0_contig ? ((size_t) pref_ir * nb01) :
                    unary_row_offset(pref_ir, ne01, ne02, div_ne01, div_ne02, div_ne012, nb01, nb02, nb03);
                dma_queue_push(dma_q,
                    dma_make_data(src0_vtcm, data_src + src0_pref_off),
                    src0_row_size_aligned, nb01, src0_data_row_size, pref_block_size);

                if (!uctx->broadcast_weight) {
                    const size_t src1_pref_off = src1_contig ? ((size_t) pref_ir * nb11) :
                        unary_row_offset(pref_ir, ne01, ne02, div_ne01, div_ne02, div_ne012, nb11, nb12, nb13);
                    dma_queue_push(dma_q,
                        dma_make_data(src1_vtcm, data_src1 + src1_pref_off),
                        uctx->src1_row_size_aligned, nb11, uctx->src1_data_row_size, pref_block_size);
                }
            }
        }
        ir += block_size;
    }

    dma_queue_flush(dma_q);
}

// 2b. RMS_NORM_MUL_ADD row-block task with broadcast weight and residual add.
static void unary_thread_rms_norm_mul_add_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_unary_context * uctx = (const struct htp_unary_context *) data;
    struct htp_ops_context * octx = uctx->octx;
    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * dst = octx->dst;
    struct htp_thread_trace * tr = th->trace;

    htp_unary_preamble;

    const uint32_t src0_nrows_per_hvx = uctx->src0_nrows_per_hvx;
    const size_t src0_data_row_size = uctx->src0_data_row_size;
    const size_t dst_data_row_size  = uctx->dst_data_row_size;
    const size_t src0_row_size_aligned = uctx->src0_row_size_aligned;
    const size_t dst_row_size_aligned  = uctx->dst_row_size_aligned;

    const uint32_t src0_nrows     = uctx->src0_nrows;
    const uint32_t src0_start_row = uctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, uctx->row_start + src0_nrows);

    if (src0_start_row >= src0_end_row) {
        return;
    }

    const dma_addr_t data_src  = uctx->data_src0;
    const dma_addr_t data_src1 = uctx->data_src1;
    const dma_addr_t data_src2 = uctx->data_src2;
    const dma_addr_t data_dst  = uctx->data_dst;

    uint8_t * src0_vtcm_data = uctx->vtcm_src0 + (ith * uctx->vtcm_src0_size_per_hvx);
    uint8_t * src1_vtcm_data = uctx->vtcm_src1 + (ith * uctx->vtcm_src1_size_per_hvx);
    uint8_t * src2_vtcm_data = uctx->vtcm_src2 + (ith * uctx->vtcm_src2_size_per_hvx);
    uint8_t * dst_vtcm_data  = uctx->vtcm_dst  + (ith * uctx->vtcm_dst_size_per_hvx);

    const size_t src0_vtcm_half_size = uctx->src0_vtcm_half_size;
    const size_t dst_vtcm_half_size  = uctx->dst_vtcm_half_size;

    const bool src0_contig = uctx->kparams->src0_contig;
    const uint32_t BLOCK   = uctx->block;

    const struct fastdiv_values * div_ne01  = &uctx->kparams->div_ne01;
    const struct fastdiv_values * div_ne02  = &uctx->kparams->div_ne02;
    const struct fastdiv_values * div_ne012 = &uctx->kparams->div_ne012;

    dma_queue * dma_q = th->dma_q;

    dma_queue_push(dma_q, dma_make_data(src1_vtcm_data, data_src1),
                   uctx->src1_row_size_aligned, 0, uctx->src1_data_row_size, 1);
    dma_queue_flush(dma_q);

    for (uint32_t ir = src0_start_row, vtcm_idx = 0; ir < src0_end_row && vtcm_idx < 2; vtcm_idx++) {
        const uint32_t block_size = unary_block_size(ir, src0_end_row, BLOCK, src0_contig, ne01, div_ne01);

        dma_queue_push(dma_q,
            dma_make_data(data_dst, dst_vtcm_data + (vtcm_idx * dst_vtcm_half_size)),
            nb1, dst_row_size_aligned, dst_data_row_size, 0);

        const size_t src0_off = src0_contig ? ((size_t) ir * nb01) :
            unary_row_offset(ir, ne01, ne02, div_ne01, div_ne02, div_ne012, nb01, nb02, nb03);
        dma_queue_push(dma_q,
            dma_make_data(src0_vtcm_data + (vtcm_idx * src0_vtcm_half_size), data_src + src0_off),
            src0_row_size_aligned, nb01, src0_data_row_size, block_size);
        dma_queue_push(dma_q,
            dma_make_data(src2_vtcm_data + (vtcm_idx * src0_vtcm_half_size), data_src2 + src0_off),
            src0_row_size_aligned, nb01, src0_data_row_size, block_size);

        ir += block_size;
    }

    unary_rms_norm_mul_add_compute_fn_t compute = (unary_rms_norm_mul_add_compute_fn_t) uctx->compute;

    for (uint32_t ir = src0_start_row; ir < src0_end_row; ) {
        const uint32_t block_size = unary_block_size(ir, src0_end_row, BLOCK, src0_contig, ne01, div_ne01);

        void * dst_vtcm  = (void *) (uintptr_t) dma_queue_pop(dma_q).src;
        void * src0_vtcm = (void *) (uintptr_t) dma_queue_pop(dma_q).dst;
        void * src2_vtcm = (void *) (uintptr_t) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir);
        compute(src0_vtcm, src1_vtcm_data, src2_vtcm, dst_vtcm, block_size, uctx);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir);

        const size_t dst_off = (size_t) ir * nb1;
        dma_queue_push(dma_q,
            dma_make_data(data_dst + dst_off, dst_vtcm),
            nb1, dst_row_size_aligned, dst_data_row_size, block_size);

        const uint32_t next_ir = ir + block_size;
        if (next_ir < src0_end_row) {
            const uint32_t next_block_size = unary_block_size(next_ir, src0_end_row, BLOCK, src0_contig,
                                                              ne01, div_ne01);
            const uint32_t pref_ir = next_ir + next_block_size;
            if (pref_ir < src0_end_row) {
                const uint32_t pref_block_size = unary_block_size(pref_ir, src0_end_row, BLOCK, src0_contig,
                                                                  ne01, div_ne01);
                const size_t src0_pref_off = src0_contig ? ((size_t) pref_ir * nb01) :
                    unary_row_offset(pref_ir, ne01, ne02, div_ne01, div_ne02, div_ne012, nb01, nb02, nb03);
                dma_queue_push(dma_q,
                    dma_make_data(src0_vtcm, data_src + src0_pref_off),
                    src0_row_size_aligned, nb01, src0_data_row_size, pref_block_size);
                dma_queue_push(dma_q,
                    dma_make_data(src2_vtcm, data_src2 + src0_pref_off),
                    src0_row_size_aligned, nb01, src0_data_row_size, pref_block_size);
            }
        }
        ir += block_size;
    }

    dma_queue_flush(dma_q);
}

// 3. TRI row-block task with row index ir.
static void unary_thread_tri_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_unary_context * uctx = (const struct htp_unary_context *) data;
    struct htp_ops_context * octx = uctx->octx;
    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * dst = octx->dst;
    struct htp_thread_trace * tr = th->trace;

    htp_unary_preamble;

    const uint32_t src0_nrows_per_hvx = uctx->src0_nrows_per_hvx;
    const size_t src0_data_row_size = uctx->src0_data_row_size;
    const size_t dst_data_row_size  = uctx->dst_data_row_size;
    const size_t src0_row_size_aligned = uctx->src0_row_size_aligned;
    const size_t dst_row_size_aligned  = uctx->dst_row_size_aligned;

    const uint32_t src0_nrows = uctx->src0_nrows;
    const uint32_t src0_start_row = uctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, uctx->row_start + src0_nrows);

    if (src0_start_row >= src0_end_row) {
        return;
    }

    const dma_addr_t data_src = uctx->data_src0;
    const dma_addr_t data_dst = uctx->data_dst;

    uint8_t * src0_vtcm_data = uctx->vtcm_src0 + (ith * uctx->vtcm_src0_size_per_hvx);
    uint8_t * dst_vtcm_data  = uctx->vtcm_dst + (ith * uctx->vtcm_dst_size_per_hvx);

    const size_t src0_vtcm_half_size = uctx->src0_vtcm_half_size;
    const size_t dst_vtcm_half_size  = uctx->dst_vtcm_half_size;
    const uint32_t BLOCK             = uctx->block;

    dma_queue * dma_q = th->dma_q;

    for (uint32_t ir = src0_start_row, vtcm_idx = 0; ir < src0_end_row && vtcm_idx < 2; vtcm_idx++) {
        const uint32_t block_size = MIN(BLOCK, src0_end_row - ir);

        dma_queue_push(dma_q,
            dma_make_data(data_dst, dst_vtcm_data + (vtcm_idx * dst_vtcm_half_size)),
            nb1, dst_row_size_aligned, dst_data_row_size, 0);

        const size_t src0_off = (size_t) ir * nb01;
        dma_queue_push(dma_q,
            dma_make_data(src0_vtcm_data + (vtcm_idx * src0_vtcm_half_size), data_src + src0_off),
            src0_row_size_aligned, nb01, src0_data_row_size, block_size);

        ir += block_size;
    }

    unary_tri_compute_fn_t compute = (unary_tri_compute_fn_t) uctx->compute;

    for (uint32_t ir = src0_start_row; ir < src0_end_row; ) {
        const uint32_t block_size = MIN(BLOCK, src0_end_row - ir);

        void * dst_vtcm  = (void *) (uintptr_t) dma_queue_pop(dma_q).src;
        void * src0_vtcm = (void *) (uintptr_t) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir);
        compute(src0_vtcm, dst_vtcm, block_size, ir, uctx);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir);

        const size_t dst_off = (size_t) ir * nb1;
        dma_queue_push(dma_q,
            dma_make_data(data_dst + dst_off, dst_vtcm),
            nb1, dst_row_size_aligned, dst_data_row_size, block_size);

        const uint32_t next_ir = ir + block_size;
        if (next_ir < src0_end_row) {
            const uint32_t next_block_size = MIN(BLOCK, src0_end_row - next_ir);
            const uint32_t pref_ir = next_ir + next_block_size;
            if (pref_ir < src0_end_row) {
                const uint32_t pref_block_size = MIN(BLOCK, src0_end_row - pref_ir);
                const size_t src0_pref_off = (size_t) pref_ir * nb01;
                dma_queue_push(dma_q,
                    dma_make_data(src0_vtcm, data_src + src0_pref_off),
                    src0_row_size_aligned, nb01, src0_data_row_size, pref_block_size);
            }
        }
        ir += block_size;
    }

    dma_queue_flush(dma_q);
}

// 4. Pointwise tiled unary task.
static void unary_thread_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_unary_context * uctx = (const struct htp_unary_context *) data;
    struct htp_ops_context * octx = uctx->octx;
    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * dst = octx->dst;
    struct htp_thread_trace * tr = th->trace;

    htp_unary_preamble;

    const uint32_t src0_nrows_per_hvx    = uctx->src0_nrows_per_hvx;
    const uint32_t col_tile              = uctx->col_tile;

    const uint32_t src0_nrows     = uctx->src0_nrows;
    const uint32_t src0_start_row = uctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, uctx->row_start + src0_nrows);

    if (src0_start_row >= src0_end_row) {
        return;
    }

    const dma_addr_t data_src = uctx->data_src0;
    const dma_addr_t data_dst = uctx->data_dst;

    uint8_t * src0_vtcm_data = uctx->vtcm_src0 + (ith * uctx->vtcm_src0_size_per_hvx);
    uint8_t * dst_vtcm_data  = uctx->vtcm_dst + (ith * uctx->vtcm_dst_size_per_hvx);

    const size_t src0_half = uctx->src0_vtcm_half_size;
    const size_t dst_half  = uctx->dst_vtcm_half_size;

    dma_queue * dma_q = th->dma_q;

    const struct fastdiv_values * div_ne01  = &uctx->kparams->div_ne01;
    const struct fastdiv_values * div_ne02  = &uctx->kparams->div_ne02;
    const struct fastdiv_values * div_ne012 = &uctx->kparams->div_ne012;
    const struct fastdiv_values * div_tpr   = &uctx->kparams->div_tpr;

    const uint32_t tiles_per_row = uctx->kparams->tiles_per_row;
    const bool     src0_contig   = uctx->kparams->src0_contig;

    const uint32_t total_tiles = (src0_end_row - src0_start_row) * tiles_per_row;

    for (uint32_t t = 0, vtcm_idx = 0; t < total_tiles && vtcm_idx < 2; t++, vtcm_idx++) {
        const uint32_t row  = src0_start_row + fastdiv(t, div_tpr);
        const uint32_t col  = fastmodulo(t, tiles_per_row, div_tpr) * col_tile;
        const uint32_t tw   = MIN(col_tile, ne0 - col);
        const size_t   tb   = (size_t) tw * sizeof(float);
        const size_t   soff = (src0_contig ? ((size_t) row * nb01) :
                               unary_row_offset(row, ne01, ne02, div_ne01, div_ne02, div_ne012, nb01, nb02, nb03)) +
                               (size_t) col * sizeof(float);

        dma_queue_push(dma_q, dma_make_data(data_dst, dst_vtcm_data + (vtcm_idx * dst_half)), 0, 0, 0, 0);
        dma_queue_push(dma_q, dma_make_data(src0_vtcm_data + (vtcm_idx * src0_half), data_src + soff), tb, tb, tb, 1);
    }

    unary_tile_compute_fn_t compute = (unary_tile_compute_fn_t) uctx->compute;

    uint32_t row = src0_start_row;
    uint32_t col = 0;
    uint32_t tile_in_row = 0;

    uint32_t prow = src0_start_row + fastdiv(2, div_tpr);
    uint32_t pcol = fastmodulo(2, tiles_per_row, div_tpr) * col_tile;
    uint32_t ptile_in_row = fastmodulo(2, tiles_per_row, div_tpr);

    for (uint32_t t = 0; t < total_tiles; t++) {
        void * dst_vtcm = (void *) (uintptr_t) dma_queue_pop(dma_q).src;
        void * src_vtcm = (void *) (uintptr_t) dma_queue_pop(dma_q).dst;

        const uint32_t tw = MIN(col_tile, ne0 - col);

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, t);
        compute(dst_vtcm, src_vtcm, tw, uctx);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, t);

        const size_t doff = (size_t) row * nb1 + (size_t) col * sizeof(float);
        const size_t tb   = (size_t) tw * sizeof(float);
        dma_queue_push(dma_q, dma_make_data(data_dst + doff, dst_vtcm), tb, tb, tb, 1);

        const uint32_t pt = t + 2;
        if (pt < total_tiles) {
            const uint32_t ptw  = MIN(col_tile, ne0 - pcol);
            const size_t   ptb  = (size_t) ptw * sizeof(float);
            const size_t   psoff = (src0_contig ? ((size_t) prow * nb01) :
                                    unary_row_offset(prow, ne01, ne02, div_ne01, div_ne02, div_ne012, nb01, nb02,
                                                     nb03)) +
                                   (size_t) pcol * sizeof(float);
            dma_queue_push(dma_q, dma_make_data(src_vtcm, data_src + psoff), ptb, ptb, ptb, 1);
        }

        tile_in_row++;
        col += col_tile;
        if (tile_in_row == tiles_per_row) {
            tile_in_row = 0;
            col = 0;
            row++;
        }

        ptile_in_row++;
        pcol += col_tile;
        if (ptile_in_row == tiles_per_row) {
            ptile_in_row = 0;
            pcol = 0;
            prow++;
        }
    }

    dma_queue_flush(dma_q);
}

// 5. TRI tiled task.
static void unary_thread_tiled_tri_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_unary_context * uctx = (const struct htp_unary_context *) data;
    struct htp_ops_context * octx = uctx->octx;
    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * dst = octx->dst;
    struct htp_thread_trace * tr = th->trace;

    htp_unary_preamble;

    const uint32_t src0_nrows_per_hvx    = uctx->src0_nrows_per_hvx;
    const int32_t * op_params            = octx->op_params;
    const uint32_t col_tile              = uctx->col_tile;

    const uint32_t src0_nrows     = uctx->src0_nrows;
    const uint32_t src0_start_row = uctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, uctx->row_start + src0_nrows);

    if (src0_start_row >= src0_end_row) {
        return;
    }

    const dma_addr_t data_src = uctx->data_src0;
    const dma_addr_t data_dst = uctx->data_dst;

    uint8_t * src0_vtcm_data = uctx->vtcm_src0 + (ith * uctx->vtcm_src0_size_per_hvx);
    uint8_t * dst_vtcm_data  = uctx->vtcm_dst + (ith * uctx->vtcm_dst_size_per_hvx);

    const size_t src0_half = uctx->src0_vtcm_half_size;
    const size_t dst_half  = uctx->dst_vtcm_half_size;

    dma_queue * dma_q = th->dma_q;

    const struct fastdiv_values * div_ne01 = &uctx->kparams->div_ne01;
    const struct fastdiv_values * div_tpr  = &uctx->kparams->div_tpr;

    const uint32_t tiles_per_row = uctx->kparams->tiles_per_row;
    const int32_t  tri_ttype     = op_params[0];

    const uint32_t total_tiles = (src0_end_row - src0_start_row) * tiles_per_row;

    for (uint32_t t = 0, vtcm_idx = 0; t < total_tiles && vtcm_idx < 2; t++, vtcm_idx++) {
        const uint32_t row  = src0_start_row + fastdiv(t, div_tpr);
        const uint32_t col  = fastmodulo(t, tiles_per_row, div_tpr) * col_tile;
        const uint32_t tw   = MIN(col_tile, ne0 - col);
        const size_t   tb   = (size_t) tw * sizeof(float);
        const size_t   soff = (size_t) row * nb01 + (size_t) col * sizeof(float);

        dma_queue_push(dma_q, dma_make_data(data_dst, dst_vtcm_data + (vtcm_idx * dst_half)), 0, 0, 0, 0);
        dma_queue_push(dma_q, dma_make_data(src0_vtcm_data + (vtcm_idx * src0_half), data_src + soff), tb, tb, tb, 1);
    }

    unary_tiled_tri_compute_fn_t compute = (unary_tiled_tri_compute_fn_t) uctx->compute;

    uint32_t row = src0_start_row;
    uint32_t col = 0;
    uint32_t tile_in_row = 0;
    uint32_t i01 = fastmodulo(row, ne01, div_ne01);

    uint32_t prow = src0_start_row + fastdiv(2, div_tpr);
    uint32_t pcol = fastmodulo(2, tiles_per_row, div_tpr) * col_tile;
    uint32_t ptile_in_row = fastmodulo(2, tiles_per_row, div_tpr);

    for (uint32_t t = 0; t < total_tiles; t++) {
        void * dst_vtcm = (void *) (uintptr_t) dma_queue_pop(dma_q).src;
        void * src_vtcm = (void *) (uintptr_t) dma_queue_pop(dma_q).dst;

        const uint32_t tw = MIN(col_tile, ne0 - col);

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, t);
        compute(src_vtcm, dst_vtcm, tw, col, i01, ne0, tri_ttype);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, t);

        const size_t doff = (size_t) row * nb1 + (size_t) col * sizeof(float);
        const size_t tb   = (size_t) tw * sizeof(float);
        dma_queue_push(dma_q, dma_make_data(data_dst + doff, dst_vtcm), tb, tb, tb, 1);

        const uint32_t pt = t + 2;
        if (pt < total_tiles) {
            const uint32_t ptw   = MIN(col_tile, ne0 - pcol);
            const size_t   ptb   = (size_t) ptw * sizeof(float);
            const size_t   psoff = (size_t) prow * nb01 + (size_t) pcol * sizeof(float);
            dma_queue_push(dma_q, dma_make_data(src_vtcm, data_src + psoff), ptb, ptb, ptb, 1);
        }

        tile_in_row++;
        col += col_tile;
        if (tile_in_row == tiles_per_row) {
            tile_in_row = 0;
            col = 0;
            row++;
            i01++;
            if (i01 == ne01) {
                i01 = 0;
            }
        }

        ptile_in_row++;
        pcol += col_tile;
        if (ptile_in_row == tiles_per_row) {
            ptile_in_row = 0;
            pcol = 0;
            prow++;
        }
    }

    dma_queue_flush(dma_q);
}

static int execute_op_unary(struct htp_ops_context * octx) {
    int err = HTP_STATUS_OK;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    const bool is_f16 = (src0->type == HTP_TYPE_F16);

    const char * op_type = NULL;

    switch (octx->op) {
        case HTP_OP_NORM:             op_type = is_f16 ? "norm-f16"     : "norm-f32";         break;
        case HTP_OP_RMS_NORM:         op_type = is_f16 ? "rmsnorm-f16"  : "rmsnorm-f32";      break;
        case HTP_OP_RMS_NORM_MUL:     op_type = "rmsnorm-mul-f32";                            break;
        case HTP_OP_RMS_NORM_MUL_ADD: op_type = "rmsnorm-mul-add-f32";                        break;
        case HTP_OP_SCALE:           op_type = is_f16 ? "scale-f16"    : "scale-f32";        break;
        case HTP_OP_CLAMP:           op_type = is_f16 ? "clamp-f16"    : "clamp-f32";        break;
        case HTP_OP_LEAKY_RELU:      op_type = "leaky-relu-f32";                             break;
        case HTP_OP_SQR:             op_type = is_f16 ? "sqr-f16"      : "sqr-f32";          break;
        case HTP_OP_SQRT:            op_type = is_f16 ? "sqrt-f16"     : "sqrt-f32";         break;
        case HTP_OP_UNARY_NEG:       op_type = "neg-f32";                                    break;
        case HTP_OP_UNARY_EXP:       op_type = "exp-f32";                                    break;
        case HTP_OP_UNARY_SIGMOID:   op_type = "sigmoid-f32";                                break;
        case HTP_OP_UNARY_SILU:      op_type = "silu-f32";                                   break;
        case HTP_OP_UNARY_GELU:      op_type = "gelu-f32";                                   break;
        case HTP_OP_UNARY_GELU_QUICK: op_type = "gelu-quick-f32";                             break;
        case HTP_OP_UNARY_GELU_ERF:  op_type = "gelu-erf-f32";                               break;
        case HTP_OP_UNARY_SOFTPLUS:  op_type = "softplus-f32";                               break;
        case HTP_OP_UNARY_TANH:      op_type = "tanh-f32";                                   break;
        case HTP_OP_UNARY_ABS:       op_type = is_f16 ? "abs-f16"      : "abs-f32";          break;
        case HTP_OP_UNARY_LOG:       op_type = is_f16 ? "log-f16"      : "log-f32";          break;
        case HTP_OP_UNARY_RELU:      op_type = "relu-f32";                                   break;
        case HTP_OP_UNARY_STEP:      op_type = is_f16 ? "step-f16"     : "step-f32";         break;
        case HTP_OP_UNARY_CEIL:      op_type = is_f16 ? "ceil-f16"     : "ceil-f32";         break;
        case HTP_OP_UNARY_SGN:       op_type = is_f16 ? "sgn-f16"      : "sgn-f32";          break;
        case HTP_OP_L2_NORM:         op_type = is_f16 ? "l2norm-f16"   : "l2norm-f32";       break;
        case HTP_OP_TRI:             op_type = "tri-f32";                                    break;
        case HTP_OP_HADAMARD:        op_type = is_f16 ? "hadamard-f16" : "hadamard-f32";     break;
        default:
            FARF(ERROR, "Unsupported unary Op %u\n", octx->op);
            return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_unary_kernel_params * kparams = (const struct htp_unary_kernel_params *) octx->kernel_params;

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const size_t src0_elem_size = is_f16 ? sizeof(_Float16) : sizeof(float);
    const size_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(_Float16) : sizeof(float);
    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const size_t src0_data_row_size = src0->ne[0] * src0_elem_size;
    const size_t dst_data_row_size  = dst->ne[0]  * dst_elem_size;

    uint32_t row_start = 0;
    uint32_t nrows     = src0_nrows;

    if (octx->ctx->mdev.count > 1) {
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, (uint32_t) dst_elem_size, (uint32_t) dst_data_row_size, &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, rows_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx = octx->n_hvx;

    // Always 0 for F16 - htp_unary_solve_layout() keeps F16 on the row-block path,
    // since only F32 has unary_task_f32_tiled_* kernels.
    const uint32_t col_tile = kparams->col_tile;

    // Single-thread flat-DMA fast path for tiny contiguous F32 pointwise ops (e.g. Qwen4 80x SCALE+SILU [256, 6] = 6 KiB):
    // eliminates 4-thread work_queue_run wakeup/barrier overhead and merges all rows into 1 read + 1 write 1D DMA.
    if (octx->ctx->mdev.count <= 1u && src0->type == HTP_TYPE_F32 && dst->type == HTP_TYPE_F32 && !col_tile &&
        (octx->op == HTP_OP_UNARY_SILU || octx->op == HTP_OP_UNARY_SIGMOID || octx->op == HTP_OP_SCALE)) {
        const size_t total_bytes = (size_t) nrows * src0_data_row_size;
        const size_t max_fast_b  = (octx->op == HTP_OP_SCALE) ? 16384u : 8192u;
        const size_t vtcm_need   = hex_round_up(total_bytes, VLEN);
        const bool   src0_flat   = (src0->nb[0] == sizeof(float)) &&
                                   (src0->ne[1] == 1u || src0->nb[1] == src0_data_row_size) &&
                                   (src0->ne[2] == 1u || src0->nb[2] == (size_t) src0->ne[1] * src0_data_row_size) &&
                                   (src0->ne[3] == 1u || src0->nb[3] == (size_t) src0->ne[2] * src0->ne[1] * src0_data_row_size);
        const bool   dst_flat    = (dst->nb[0]  == sizeof(float)) &&
                                   (dst->ne[1]  == 1u || dst->nb[1]  == dst_data_row_size) &&
                                   (dst->ne[2]  == 1u || dst->nb[2]  == (size_t) dst->ne[1]  * dst_data_row_size) &&
                                   (dst->ne[3]  == 1u || dst->nb[3]  == (size_t) dst->ne[2]  * dst->ne[1] * dst_data_row_size);
        if (src0_flat && dst_flat && total_bytes > 0u && total_bytes <= max_fast_b && vtcm_need <= octx->ctx->vtcm_size) {
            const uint32_t total_elems = nrows * src0->ne[0];
            uint8_t *      vtcm        = (uint8_t *) octx->ctx->vtcm_base;
            dma_queue *    dma0        = octx->ctx->dma[0];

            dma_queue_push(dma0, dma_make_data(vtcm, src0->data), total_bytes, total_bytes, total_bytes, 1u);
            dma_queue_pop(dma0);

            if (octx->op == HTP_OP_UNARY_SILU) {
                const uint32_t flags  = (uint32_t) octx->op_params[15];
                const bool     do_pre = (flags & HTP_UNARY_FLAG_PRE_SCALE) != 0;
                float pre_scale       = 1.0f;
                if (do_pre) {
                    memcpy(&pre_scale, &octx->op_params[1], sizeof(float));
                }
                hvx_fast_silu_f32_aa(vtcm, vtcm, total_elems, do_pre, pre_scale);
            } else if (octx->op == HTP_OP_UNARY_SIGMOID) {
                const uint32_t flags = (uint32_t) octx->op_params[15];
                float pre_scale      = 1.0f;
                float post_scale     = 1.0f;
                if (flags & HTP_UNARY_FLAG_PRE_SCALE) {
                    memcpy(&pre_scale, &octx->op_params[1], sizeof(float));
                }
                if (flags & HTP_UNARY_FLAG_POST_SCALE) {
                    memcpy(&post_scale, &octx->op_params[2], sizeof(float));
                }
                hvx_affine_sigmoid_f32_aa(vtcm, vtcm, total_elems, flags, pre_scale, post_scale);
            } else {
                // HTP_OP_SCALE: out = src * scale + bias (in-place in VTCM via non-aliasing scratch if room, else safe loop)
                float scale = 0.f, bias = 0.f;
                memcpy(&scale, &octx->op_params[0], sizeof(float));
                memcpy(&bias,  &octx->op_params[1], sizeof(float));
                HVX_Vector *     vbuf   = (HVX_Vector *) vtcm;
                const HVX_Vector vscale = hvx_vec_splat_f32(scale);
                const HVX_Vector vbias  = hvx_vec_splat_f32(bias);
                const uint32_t   nvec   = total_elems / VLEN_FP32;
                const uint32_t   nloe   = total_elems % VLEN_FP32;
                if (bias == 0.0f) {
                    #pragma unroll(4)
                    for (uint32_t i = 0; i < nvec; ++i) {
                        vbuf[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vbuf[i], vscale));
                    }
                    if (nloe) {
                        hvx_vec_store_a(&vbuf[nvec], nloe * sizeof(float),
                                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vbuf[nvec], vscale)));
                    }
                } else {
                    #pragma unroll(4)
                    for (uint32_t i = 0; i < nvec; ++i) {
                        vbuf[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vbuf[i], vscale), vbias));
                    }
                    if (nloe) {
                        hvx_vec_store_a(&vbuf[nvec], nloe * sizeof(float),
                                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vbuf[nvec], vscale), vbias)));
                    }
                }
            }

            dma_queue_push(dma0, dma_make_data(dst->data, vtcm), total_bytes, total_bytes, total_bytes, 1u);
            dma_queue_pop(dma0);
            return HTP_STATUS_OK;
        }
    }

    size_t src1_data_row_size = 0;
    bool broadcast_weight = kparams->broadcast_weight;
    const struct htp_tensor * src1 = NULL;

    const bool has_weight = (octx->op == HTP_OP_RMS_NORM_MUL || octx->op == HTP_OP_RMS_NORM_MUL_ADD);
    const bool has_src2   = (octx->op == HTP_OP_RMS_NORM_MUL_ADD);

    // RMS_NORM_MUL* fusion is F32-only (its weight tensor is always F32; see
    // try_fuse_node()'s type guard), so this never triggers when is_f16 is true.
    if (has_weight) {
        src1 = octx->src[1];
        src1_data_row_size = src1->ne[0] * sizeof(float);
    }

    if ((!col_tile && kparams->block == 0) || octx->ctx->vtcm_size < (size_t) kparams->vtcm_size) {
        FARF(ERROR, "unary-%s : current VTCM reservation %zu is too small, needed %zu\n", op_type, octx->ctx->vtcm_size, (size_t) kparams->vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    octx->src0_spad.src = NULL;
    octx->src1_spad.src = NULL;
    octx->dst_spad.src  = NULL;

    struct htp_unary_vtcm_layout L;
    htp_unary_vtcm_layout_build(&L, octx->op, src0_data_row_size, dst_data_row_size, src1_data_row_size,
                                src0_elem_size, col_tile, kparams->block, broadcast_weight, kparams->n_hvx);

    FARF(HIGH, "%s: (%ux%ux%ux%u) -> (%ux%ux%ux%u) : src0-vtcm-size %zu src1-vtcm-size %zu dst-vtcm-size %zu\n", op_type,
         src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
         L.src0_bytes * n_hvx, L.src1_bytes * n_hvx, L.dst_bytes * n_hvx);

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    struct htp_unary_context uctx = {
        .octx                  = octx,
        .kparams               = kparams,
        .src0_nrows_per_hvx    = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div),
        .src0_nrows            = nrows,
        .row_start             = row_start,

        .data_src0             = src0->data,
        .data_src1             = has_weight ? src1->data : 0,
        .data_src2             = has_src2 ? octx->src[2]->data : 0,
        .data_dst              = dst->data,

        .src0_data_row_size    = src0_data_row_size,
        .src1_data_row_size    = src1_data_row_size,
        .dst_data_row_size     = dst_data_row_size,

        .src0_row_size_aligned = L.src0_row_size_aligned,
        .src1_row_size_aligned = L.src1_row_size_aligned,
        .dst_row_size_aligned  = L.dst_row_size_aligned,

        .src0_vtcm_half_size   = L.src0_bytes >> 1,
        .src1_vtcm_half_size   = has_weight ? (L.src1_bytes >> (broadcast_weight ? 0 : 1)) : 0,
        .dst_vtcm_half_size    = L.dst_bytes >> 1,

        .block                 = kparams->block,
        .nc                    = src0->ne[0],
        .col_tile              = col_tile,
        .broadcast_weight      = broadcast_weight,

        .vtcm_src0             = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0),
        .vtcm_src1             = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_src1, L.src1_bytes > 0),
        .vtcm_src2             = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_src2, L.src2_bytes > 0),
        .vtcm_dst              = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst),

        .vtcm_src0_size_per_hvx = L.src0_bytes,
        .vtcm_src1_size_per_hvx = L.src1_bytes,
        .vtcm_src2_size_per_hvx = L.src2_bytes,
        .vtcm_dst_size_per_hvx  = L.dst_bytes,
    };

    FARF(HIGH, "%s: %s mode (col_tile %u)\n", op_type, col_tile ? "tiled" : "row-block", col_tile);

    work_queue_func_t task_func = NULL;
    void * compute_func = NULL;

    if (col_tile) {
        task_func = unary_thread_tiled;
        switch (octx->op) {
            case HTP_OP_SCALE:           compute_func = (void *) tile_scale_f32;          break;
            case HTP_OP_CLAMP:           compute_func = (void *) tile_clamp_f32;          break;
            case HTP_OP_LEAKY_RELU:      compute_func = (void *) tile_leaky_relu_f32;     break;
            case HTP_OP_SQR:             compute_func = (void *) tile_sqr_f32;            break;
            case HTP_OP_SQRT:            compute_func = (void *) tile_sqrt_f32;           break;
            case HTP_OP_UNARY_NEG:       compute_func = (void *) tile_neg_f32;            break;
            case HTP_OP_UNARY_EXP:       compute_func = (void *) tile_exp_f32;            break;
            case HTP_OP_UNARY_SIGMOID:   compute_func = (void *) tile_sigmoid_f32;        break;
            case HTP_OP_UNARY_SILU:      compute_func = (void *) tile_silu_f32;           break;
            case HTP_OP_UNARY_GELU:      compute_func = (void *) tile_gelu_f32;           break;
            case HTP_OP_UNARY_GELU_QUICK: compute_func = (void *) tile_gelu_quick_f32;     break;
            case HTP_OP_UNARY_GELU_ERF:  compute_func = (void *) tile_gelu_erf_f32;       break;
            case HTP_OP_UNARY_SOFTPLUS:  compute_func = (void *) tile_softplus_f32;       break;
            case HTP_OP_UNARY_TANH:      compute_func = (void *) tile_tanh_f32;           break;
            case HTP_OP_UNARY_ABS:       compute_func = (void *) tile_abs_f32;            break;
            case HTP_OP_UNARY_LOG:       compute_func = (void *) tile_log_f32;            break;
            case HTP_OP_UNARY_RELU:      compute_func = (void *) tile_relu_f32;           break;
            case HTP_OP_UNARY_STEP:      compute_func = (void *) tile_step_f32;           break;
            case HTP_OP_UNARY_CEIL:      compute_func = (void *) tile_ceil_f32;           break;
            case HTP_OP_UNARY_SGN:       compute_func = (void *) tile_sgn_f32;            break;
            case HTP_OP_TRI:
                task_func    = unary_thread_tiled_tri_f32;
                compute_func = (void *) tri_apply_tile_f32;
                break;
            default:                     break;
        }
    } else if (is_f16) {
        task_func = unary_thread_row_block;
        switch (octx->op) {
            case HTP_OP_NORM:            compute_func = (void *) norm_f16;                break;
            case HTP_OP_RMS_NORM:        compute_func = (void *) rms_norm_f16;            break;
            case HTP_OP_SCALE:           compute_func = (void *) scale_f16;               break;
            case HTP_OP_CLAMP:           compute_func = (void *) clamp_f16;               break;
            case HTP_OP_SQR:             compute_func = (void *) sqr_f16;                 break;
            case HTP_OP_SQRT:            compute_func = (void *) sqrt_f16;                break;
            case HTP_OP_L2_NORM:         compute_func = (void *) l2_norm_f16;             break;
            case HTP_OP_UNARY_ABS:       compute_func = (void *) abs_f16;                 break;
            case HTP_OP_UNARY_LOG:       compute_func = (void *) log_f16;                 break;
            case HTP_OP_UNARY_STEP:      compute_func = (void *) step_f16;                break;
            case HTP_OP_UNARY_CEIL:      compute_func = (void *) ceil_f16;                break;
            case HTP_OP_UNARY_SGN:       compute_func = (void *) sgn_f16;                 break;
            case HTP_OP_HADAMARD:        compute_func = (void *) hadamard_f16;            break;
            default:                     break;
        }
    } else {
        task_func = unary_thread_row_block;
        switch (octx->op) {
            case HTP_OP_NORM:            compute_func = (void *) norm_f32;                break;
            case HTP_OP_RMS_NORM:        compute_func = (void *) rms_norm_f32;            break;
            case HTP_OP_RMS_NORM_MUL:
                task_func    = unary_thread_rms_norm_mul_f32;
                compute_func = (void *) rms_norm_mul_f32;
                break;
            case HTP_OP_RMS_NORM_MUL_ADD:
                task_func    = unary_thread_rms_norm_mul_add_f32;
                compute_func = (void *) rms_norm_mul_add_f32;
                break;
            case HTP_OP_SCALE:           compute_func = (void *) scale_f32;               break;
            case HTP_OP_CLAMP:           compute_func = (void *) clamp_f32;               break;
            case HTP_OP_LEAKY_RELU:      compute_func = (void *) leaky_relu_f32;          break;
            case HTP_OP_SQR:             compute_func = (void *) sqr_f32;                 break;
            case HTP_OP_SQRT:            compute_func = (void *) sqrt_f32;                break;
            case HTP_OP_UNARY_NEG:       compute_func = (void *) neg_f32;                 break;
            case HTP_OP_UNARY_EXP:       compute_func = (void *) exp_f32;                 break;
            case HTP_OP_UNARY_SIGMOID:   compute_func = (void *) sigmoid_f32;             break;
            case HTP_OP_UNARY_SILU:      compute_func = (void *) silu_f32;                break;
            case HTP_OP_UNARY_GELU:      compute_func = (void *) gelu_f32;                break;
            case HTP_OP_UNARY_GELU_QUICK: compute_func = (void *) gelu_quick_f32;          break;
            case HTP_OP_UNARY_GELU_ERF:  compute_func = (void *) gelu_erf_f32;            break;
            case HTP_OP_UNARY_SOFTPLUS:  compute_func = (void *) softplus_f32;            break;
            case HTP_OP_UNARY_TANH:      compute_func = (void *) tanh_f32;                break;
            case HTP_OP_UNARY_ABS:       compute_func = (void *) abs_f32;                 break;
            case HTP_OP_UNARY_LOG:       compute_func = (void *) log_f32;                 break;
            case HTP_OP_UNARY_RELU:      compute_func = (void *) relu_f32;                break;
            case HTP_OP_UNARY_STEP:      compute_func = (void *) step_f32;                break;
            case HTP_OP_UNARY_CEIL:      compute_func = (void *) ceil_f32;                break;
            case HTP_OP_UNARY_SGN:       compute_func = (void *) sgn_f32;                 break;
            case HTP_OP_L2_NORM:         compute_func = (void *) l2_norm_f32;             break;
            case HTP_OP_HADAMARD:        compute_func = (void *) hadamard_f32;            break;
            case HTP_OP_TRI:
                task_func    = unary_thread_tri_f32;
                compute_func = (void *) tri_f32;
                break;
            default:                     break;
        }
    }

    if (!task_func || !compute_func) {
        FARF(ERROR, "execute_op_unary: task function is NULL for op %d\n", octx->op);
        return HTP_STATUS_NO_SUPPORT;
    }

    uctx.compute = compute_func;
    work_queue_run(octx->ctx->hvx_queue, task_func, &uctx, n_hvx);

    return err;
}

// Fused GDN gate/beta prep:
//   HTP_UNARY_VARIANT_ADD_SOFTPLUS  : dst0 = softplus(alpha + dt_bias)
//   HTP_UNARY_VARIANT_GDN_GATE_PREP : dst0 = softplus(alpha + dt_bias) * ssm_a
//   HTP_UNARY_VARIANT_GDN_GATE_BETA : dst0 = softplus(alpha + dt_bias) * ssm_a; dst1 = sigmoid(beta)
static __attribute__((noinline)) void hvx_gdn_gate_row_f32(uint8_t * restrict dst,
                                                           const uint8_t * restrict src,
                                                           const uint8_t * restrict bias,
                                                           const uint8_t * restrict scale,
                                                           uint32_t n) {
    const HVX_Vector * restrict v_src   = (const HVX_Vector *) src;
    const HVX_Vector * restrict v_bias  = (const HVX_Vector *) bias;
    HVX_Vector * restrict v_dst         = (HVX_Vector *) dst;

    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;

    for (uint32_t i = 0; i < nvec; i++) {
        v_dst[i] = hvx_vec_add_f32_f32(v_src[i], v_bias[i]);
    }
    if (nloe > 0) {
        hvx_vec_store_a((void *) &v_dst[nvec], nloe * sizeof(float),
                        hvx_vec_add_f32_f32(v_src[nvec], v_bias[nvec]));
    }

    hvx_softplus_f32_aa(dst, dst, n);

    if (scale) {
        const HVX_Vector * restrict v_scale = (const HVX_Vector *) scale;
        for (uint32_t i = 0; i < nvec; i++) {
            v_dst[i] = hvx_vec_mul_f32_f32(v_dst[i], v_scale[i]);
        }
        if (nloe > 0) {
            hvx_vec_store_a((void *) &v_dst[nvec], nloe * sizeof(float),
                            hvx_vec_mul_f32_f32(v_dst[nvec], v_scale[nvec]));
        }
    }
}

// Two-pass 0-spill VTCM helpers for H == 32 GDN gate prep (1 HVX vector/row, row_aligned == 128 B):
// Splitting exp(x)+1 and log(1+exp(x))*scale into separate noinline loops avoids holding both
// exp and log polynomial constant sets simultaneously in HVX registers.
static __attribute__((noinline)) void hvx_gdn_gate_rows_h32_exp_f32(HVX_Vector * restrict v_dst,
                                                                    const HVX_Vector * restrict v_src,
                                                                    const uint8_t * restrict bias,
                                                                    uint32_t cb) {
    const HVX_Vector vb  = *(const HVX_Vector *) bias;
    const HVX_Vector one = hvx_vec_splat_f32(1.0f);
    _Pragma("clang loop unroll(disable)")
    for (uint32_t r = 0; r < cb; ++r) {
        HVX_Vector x = hvx_vec_add_f32_f32(v_src[r], vb);
        v_dst[r]     = hvx_vec_add_f32_f32(one, hvx_vec_exp_softplus_f32(x));
    }
}

static __attribute__((noinline)) void hvx_gdn_gate_rows_h32_log_f32(HVX_Vector * restrict v_dst,
                                                                    const HVX_Vector * restrict v_src,
                                                                    const uint8_t * restrict bias,
                                                                    const uint8_t * restrict scale,
                                                                    uint32_t cb) {
    const HVX_Vector vb     = *(const HVX_Vector *) bias;
    const HVX_Vector twenty = hvx_vec_splat_f32(20.0f);
    if (scale) {
        const HVX_Vector vs = *(const HVX_Vector *) scale;
        _Pragma("clang loop unroll(disable)")
        for (uint32_t r = 0; r < cb; ++r) {
            HVX_Vector x             = hvx_vec_add_f32_f32(v_src[r], vb);
            HVX_VectorPred pred_gt20 = Q6_Q_vcmp_gt_VsfVsf(x, twenty);
            HVX_Vector sp            = Q6_V_vmux_QVV(pred_gt20, x, hvx_vec_log_f32(v_dst[r]));
            v_dst[r]                 = hvx_vec_mul_f32_f32(sp, vs);
        }
    } else {
        _Pragma("clang loop unroll(disable)")
        for (uint32_t r = 0; r < cb; ++r) {
            HVX_Vector x             = hvx_vec_add_f32_f32(v_src[r], vb);
            HVX_VectorPred pred_gt20 = Q6_Q_vcmp_gt_VsfVsf(x, twenty);
            v_dst[r]                 = Q6_V_vmux_QVV(pred_gt20, x, hvx_vec_log_f32(v_dst[r]));
        }
    }
}

static __attribute__((noinline)) void hvx_gdn_gate_rows_h32_f32(uint8_t * restrict dst,
                                                                const uint8_t * restrict src,
                                                                const uint8_t * restrict bias,
                                                                const uint8_t * restrict scale,
                                                                uint32_t cb) {
    hvx_gdn_gate_rows_h32_exp_f32((HVX_Vector *) dst, (const HVX_Vector *) src, bias, cb);
    hvx_gdn_gate_rows_h32_log_f32((HVX_Vector *) dst, (const HVX_Vector *) src, bias, scale, cb);
}

static __attribute__((noinline)) void hvx_gdn_beta_sigmoid_f32(uint8_t * dst, const uint8_t * src, uint32_t n) {
    hvx_sigmoid_f32_aa(dst, src, n);
}

struct htp_gdn_gate_prep_ctx {
    dma_addr_t      alpha_data;
    dma_addr_t      beta_src_data;
    dma_addr_t      dst_gate_data;
    dma_addr_t      dst_beta_data;
    const uint8_t * vtcm_bias;
    const uint8_t * vtcm_scale;
    uint8_t       * vtcm_work;
    size_t          alpha_stride;
    size_t          beta_stride;
    size_t          row_bytes;
    size_t          row_aligned;
    size_t          slot_bytes;
    size_t          hvx_stride;
    uint32_t        H;
    uint32_t        nrows;
    uint32_t        block_rows;
    bool            has_beta;
};

static void gdn_gate_prep_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_gdn_gate_prep_ctx * c = (const struct htp_gdn_gate_prep_ctx *) data;

    const uint32_t rows_per_hvx = (c->nrows + nth - 1u) / nth;
    const uint32_t r0 = ith * rows_per_hvx;
    const uint32_t r1 = MIN(r0 + rows_per_hvx, c->nrows);
    if (r0 >= r1) {
        return;
    }

    const uint32_t B          = c->block_rows;
    const uint32_t my_rows    = r1 - r0;
    const uint32_t n_steps    = (my_rows + B - 1u) / B;
    const size_t   row_bytes  = c->row_bytes;
    const size_t   row_al     = c->row_aligned;
    const size_t   slot_bytes = c->slot_bytes;
    const bool     has_beta   = c->has_beta;

    uint8_t * base       = c->vtcm_work + (size_t) ith * c->hvx_stride;
    uint8_t * v_alpha[2] = { base + 0u * slot_bytes, base + 1u * slot_bytes };
    uint8_t * v_gate[2]  = { base + 2u * slot_bytes, base + 3u * slot_bytes };
    uint8_t * v_bin[2]   = { has_beta ? (base + 4u * slot_bytes) : NULL,
                             has_beta ? (base + 5u * slot_bytes) : NULL };
    uint8_t * v_bout[2]  = { has_beta ? (base + 6u * slot_bytes) : NULL,
                             has_beta ? (base + 7u * slot_bytes) : NULL };

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t s = 0; s < n_steps && s < 2u; ++s) {
        const uint32_t row = r0 + s * B;
        const uint32_t cb  = MIN(B, r1 - row);

        dma_queue_push(dma_q, dma_make_data(c->dst_gate_data, v_gate[s]), row_bytes, row_al, row_bytes, 0);
        if (has_beta) {
            dma_queue_push(dma_q, dma_make_data(c->dst_beta_data, v_bout[s]), row_bytes, row_al, row_bytes, 0);
        }

        dma_queue_push(dma_q, dma_make_data(v_alpha[s], c->alpha_data + (uint64_t) row * c->alpha_stride),
                       row_al, c->alpha_stride, row_bytes, cb);
        if (has_beta) {
            dma_queue_push(dma_q, dma_make_data(v_bin[s], c->beta_src_data + (uint64_t) row * c->beta_stride),
                           row_al, c->beta_stride, row_bytes, cb);
        }
    }

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t s   = step & 1u;
        const uint32_t row = r0 + step * B;
        const uint32_t cb  = MIN(B, r1 - row);

        dma_queue_pop(dma_q);
        if (has_beta) {
            dma_queue_pop(dma_q);
        }
        dma_queue_pop(dma_q);
        if (has_beta) {
            dma_queue_pop(dma_q);
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) row);
        if (c->H == VLEN_FP32 && row_al == sizeof(HVX_Vector)) {
            hvx_gdn_gate_rows_h32_f32(v_gate[s], v_alpha[s], c->vtcm_bias, c->vtcm_scale, cb);
            if (has_beta) {
                hvx_gdn_beta_sigmoid_f32(v_bout[s], v_bin[s], cb * VLEN_FP32);
            }
        } else {
            for (uint32_t r = 0; r < cb; ++r) {
                const uint8_t * a_ptr = v_alpha[s] + (size_t) r * row_al;
                uint8_t       * g_ptr = v_gate[s]  + (size_t) r * row_al;
                hvx_gdn_gate_row_f32(g_ptr, a_ptr, c->vtcm_bias, c->vtcm_scale, c->H);
            }
            if (has_beta) {
                if (row_al == (size_t) c->H * sizeof(float)) {
                    hvx_gdn_beta_sigmoid_f32(v_bout[s], v_bin[s], cb * c->H);
                } else {
                    for (uint32_t r = 0; r < cb; ++r) {
                        const uint8_t * bi_ptr = v_bin[s]  + (size_t) r * row_al;
                        uint8_t       * bo_ptr = v_bout[s] + (size_t) r * row_al;
                        hvx_gdn_beta_sigmoid_f32(bo_ptr, bi_ptr, c->H);
                    }
                }
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) row);

        dma_queue_push(dma_q, dma_make_data(c->dst_gate_data + (uint64_t) row * row_bytes, v_gate[s]),
                       row_bytes, row_al, row_bytes, cb);
        if (has_beta) {
            dma_queue_push(dma_q, dma_make_data(c->dst_beta_data + (uint64_t) row * row_bytes, v_bout[s]),
                           row_bytes, row_al, row_bytes, cb);
        }

        if (step + 2u < n_steps) {
            const uint32_t nrow = r0 + (step + 2u) * B;
            const uint32_t ncb  = MIN(B, r1 - nrow);
            dma_queue_push(dma_q, dma_make_data(v_alpha[s], c->alpha_data + (uint64_t) nrow * c->alpha_stride),
                           row_al, c->alpha_stride, row_bytes, ncb);
            if (has_beta) {
                dma_queue_push(dma_q, dma_make_data(v_bin[s], c->beta_src_data + (uint64_t) nrow * c->beta_stride),
                               row_al, c->beta_stride, row_bytes, ncb);
            }
        }
    }

    dma_queue_flush(dma_q);
}

static int op_unary_gdn_gate_prep(struct htp_ops_context * octx) {
    if (octx->ctx->mdev.count > 1) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const int32_t variant = octx->op_params[15];
    if (variant != HTP_UNARY_VARIANT_ADD_SOFTPLUS &&
        variant != HTP_UNARY_VARIANT_GDN_GATE_PREP &&
        variant != HTP_UNARY_VARIANT_GDN_GATE_BETA) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const bool has_scale = (variant == HTP_UNARY_VARIANT_GDN_GATE_PREP ||
                            variant == HTP_UNARY_VARIANT_GDN_GATE_BETA);
    const bool has_beta  = (variant == HTP_UNARY_VARIANT_GDN_GATE_BETA);

    const struct htp_tensor * alpha    = octx->src[0];
    const struct htp_tensor * dt_bias  = octx->src[1];
    const struct htp_tensor * ssm_a    = has_scale ? octx->src[2] : NULL;
    const struct htp_tensor * beta_src = has_beta  ? octx->src[3] : NULL;
    const struct htp_tensor * dst_gate = octx->dsts[0];
    const struct htp_tensor * dst_beta = has_beta  ? octx->dsts[1] : NULL;

    if (!alpha || !dt_bias || !dst_gate) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (has_scale && !ssm_a) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (has_beta && (!beta_src || !dst_beta)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (alpha->type != HTP_TYPE_F32 || dt_bias->type != HTP_TYPE_F32 || dst_gate->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (has_scale && ssm_a->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (has_beta && (beta_src->type != HTP_TYPE_F32 || dst_beta->type != HTP_TYPE_F32)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t H = alpha->ne[0];
    if (H == 0) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (dt_bias->ne[0] != H || dt_bias->ne[1] != 1 || dt_bias->ne[2] != 1 || dt_bias->ne[3] != 1 ||
        !htp_tensor_is_contiguous(dt_bias, (uint32_t) sizeof(float))) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (has_scale &&
        (ssm_a->ne[0] != H || ssm_a->ne[1] != 1 || ssm_a->ne[2] != 1 || ssm_a->ne[3] != 1 ||
         !htp_tensor_is_contiguous(ssm_a, (uint32_t) sizeof(float)))) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (dst_gate->ne[0] != alpha->ne[0] || dst_gate->ne[1] != alpha->ne[1] ||
        dst_gate->ne[2] != alpha->ne[2] || dst_gate->ne[3] != alpha->ne[3] ||
        !htp_tensor_is_contiguous(dst_gate, (uint32_t) sizeof(float))) {
        return HTP_STATUS_NO_SUPPORT;
    }

    uint32_t nrows = 0;
    size_t alpha_stride = 0;
    if (!htp_unary_gdn_extract_row_stride_f32(
            alpha->ne[0], alpha->ne[1], alpha->ne[2], alpha->ne[3],
            alpha->nb[0], alpha->nb[1], alpha->nb[2], alpha->nb[3],
            &nrows, &alpha_stride)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    size_t beta_stride = 0;
    if (has_beta) {
        if (!htp_tensor_is_contiguous(dst_beta, (uint32_t) sizeof(float))) {
            return HTP_STATUS_NO_SUPPORT;
        }
        uint32_t beta_nrows = 0;
        const bool beta_4d = (alpha->ne[3] == 1 &&
                              beta_src->ne[0] == 1 && beta_src->ne[1] == H &&
                              beta_src->ne[2] == alpha->ne[1] && beta_src->ne[3] == alpha->ne[2] &&
                              dst_beta->ne[0] == 1 && dst_beta->ne[1] == H &&
                              dst_beta->ne[2] == alpha->ne[1] && dst_beta->ne[3] == alpha->ne[2]);
        const bool beta_3d = (beta_src->ne[0] == H && beta_src->ne[1] == alpha->ne[1] &&
                              beta_src->ne[2] == alpha->ne[2] && beta_src->ne[3] == alpha->ne[3] &&
                              dst_beta->ne[0] == H && dst_beta->ne[1] == alpha->ne[1] &&
                              dst_beta->ne[2] == alpha->ne[2] && dst_beta->ne[3] == alpha->ne[3]);
        if (beta_4d) {
            if (!htp_unary_gdn_extract_row_stride_f32(
                    beta_src->ne[1], beta_src->ne[2], beta_src->ne[3], 1,
                    beta_src->nb[1], beta_src->nb[2], beta_src->nb[3], 0,
                    &beta_nrows, &beta_stride)) {
                return HTP_STATUS_NO_SUPPORT;
            }
        } else if (beta_3d) {
            if (!htp_unary_gdn_extract_row_stride_f32(
                    beta_src->ne[0], beta_src->ne[1], beta_src->ne[2], beta_src->ne[3],
                    beta_src->nb[0], beta_src->nb[1], beta_src->nb[2], beta_src->nb[3],
                    &beta_nrows, &beta_stride)) {
                return HTP_STATUS_NO_SUPPORT;
            }
        } else {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (beta_nrows != nrows) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    const uint32_t max_hvx = octx->ctx->n_hvx > 0 ? octx->ctx->n_hvx : 1u;
    struct htp_unary_gdn_layout L;
    if (!htp_unary_gdn_solve_layout(&L, H, nrows, has_scale, has_beta, max_hvx, octx->ctx->vtcm_size)) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }
    if (!htp_ops_context_set_n_hvx(octx, L.n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint8_t * vtcm_root  = (uint8_t *) octx->ctx->vtcm_base;
    uint8_t * vtcm_bias  = vtcm_root;
    uint8_t * vtcm_scale = has_scale ? (vtcm_root + L.row_aligned) : NULL;

    dma_queue * dma0 = octx->ctx->dma[0];
    if (L.n_hvx == 1u && nrows <= L.block_rows) {
        // Single-thread inline fast path for small GDN gate prep (e.g. 32x6 = 768B, 30x/step):
        // batches bias/scale + alpha/beta DMAs with zero intermediate flush and zero work_queue_run wakeup (0-ULP bit-exact).
        uint8_t * v_alpha = vtcm_root + L.hdr_bytes;
        uint8_t * v_gate  = v_alpha + L.slot_bytes;
        uint8_t * v_bin   = has_beta ? (v_gate + L.slot_bytes) : NULL;
        uint8_t * v_bout  = has_beta ? (v_bin  + L.slot_bytes) : NULL;

        dma_queue_push(dma0, dma_make_data(vtcm_bias, dt_bias->data), L.row_aligned, L.row_bytes, L.row_bytes, 1);
        if (has_scale) {
            dma_queue_push(dma0, dma_make_data(vtcm_scale, ssm_a->data), L.row_aligned, L.row_bytes, L.row_bytes, 1);
        }
        dma_queue_push(dma0, dma_make_data(v_alpha, alpha->data), L.row_aligned, alpha_stride, L.row_bytes, nrows);
        if (has_beta) {
            dma_queue_push(dma0, dma_make_data(v_bin, beta_src->data), L.row_aligned, beta_stride, L.row_bytes, nrows);
        }
        dma_queue_flush(dma0);

        if (H == VLEN_FP32 && L.row_aligned == sizeof(HVX_Vector)) {
            hvx_gdn_gate_rows_h32_f32(v_gate, v_alpha, vtcm_bias, vtcm_scale, nrows);
            if (has_beta) {
                hvx_gdn_beta_sigmoid_f32(v_bout, v_bin, nrows * VLEN_FP32);
            }
        } else {
            for (uint32_t b = 0; b < nrows; ++b) {
                uint8_t * ap = v_alpha + (size_t) b * L.row_aligned;
                uint8_t * gp = v_gate  + (size_t) b * L.row_aligned;
                hvx_gdn_gate_row_f32(gp, ap, vtcm_bias, vtcm_scale, H);
            }
            if (has_beta) {
                if (L.row_aligned == (size_t) H * sizeof(float)) {
                    hvx_gdn_beta_sigmoid_f32(v_bout, v_bin, nrows * H);
                } else {
                    for (uint32_t b = 0; b < nrows; ++b) {
                        uint8_t * bip = v_bin  + (size_t) b * L.row_aligned;
                        uint8_t * bop = v_bout + (size_t) b * L.row_aligned;
                        hvx_gdn_beta_sigmoid_f32(bop, bip, H);
                    }
                }
            }
        }

        dma_queue_push(dma0, dma_make_data(dst_gate->data, v_gate), L.row_bytes, L.row_aligned, L.row_bytes, nrows);
        if (has_beta) {
            dma_queue_push(dma0, dma_make_data(dst_beta->data, v_bout), L.row_bytes, L.row_aligned, L.row_bytes, nrows);
        }
        dma_queue_flush(dma0);
        return HTP_STATUS_OK;
    }

    dma_queue_push(dma0, dma_make_data(vtcm_bias, dt_bias->data), L.row_aligned, L.row_bytes, L.row_bytes, 1);
    if (has_scale) {
        dma_queue_push(dma0, dma_make_data(vtcm_scale, ssm_a->data), L.row_aligned, L.row_bytes, L.row_bytes, 1);
    }
    dma_queue_flush(dma0);

    struct htp_gdn_gate_prep_ctx ctx;
    ctx.alpha_data    = alpha->data;
    ctx.beta_src_data = has_beta ? beta_src->data : 0;
    ctx.dst_gate_data = dst_gate->data;
    ctx.dst_beta_data = has_beta ? dst_beta->data : 0;
    ctx.vtcm_bias     = vtcm_bias;
    ctx.vtcm_scale    = vtcm_scale;
    ctx.vtcm_work     = vtcm_root + L.hdr_bytes;
    ctx.alpha_stride  = alpha_stride;
    ctx.beta_stride   = beta_stride;
    ctx.row_bytes     = L.row_bytes;
    ctx.row_aligned   = L.row_aligned;
    ctx.slot_bytes    = L.slot_bytes;
    ctx.hvx_stride    = L.hvx_stride;
    ctx.H             = H;
    ctx.nrows         = nrows;
    ctx.block_rows    = L.block_rows;
    ctx.has_beta      = has_beta;

    work_queue_run(octx->ctx->hvx_queue, gdn_gate_prep_thread, &ctx, L.n_hvx);
    return HTP_STATUS_OK;
}

struct htp_norm_affine_ctx {
    dma_addr_t      src_data;
    dma_addr_t      src_b_data;
    dma_addr_t      dst_data;
    dma_addr_t      dst_norm_data;
    const uint8_t * vtcm_weight;
    const uint8_t * vtcm_bias;
    uint8_t       * vtcm_work;
    size_t          src_stride;
    size_t          src_b_stride;
    size_t          row_bytes;
    size_t          row_aligned;
    size_t          slot_bytes;
    size_t          hvx_stride;
    uint32_t        ne0;
    uint32_t        nrows;
    uint32_t        block_rows;
    float           epsilon;
};

static void norm_add_affine_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_norm_affine_ctx * c = (const struct htp_norm_affine_ctx *) data;

    const uint32_t rows_per_hvx = (c->nrows + nth - 1u) / nth;
    const uint32_t r0 = ith * rows_per_hvx;
    const uint32_t r1 = MIN(r0 + rows_per_hvx, c->nrows);
    if (r0 >= r1) {
        return;
    }

    const uint32_t B          = c->block_rows;
    const uint32_t my_rows    = r1 - r0;
    const uint32_t n_steps    = (my_rows + B - 1u) / B;
    const size_t   row_bytes  = c->row_bytes;
    const size_t   row_al     = c->row_aligned;
    const size_t   slot_bytes = c->slot_bytes;

    uint8_t * base      = c->vtcm_work + (size_t) ith * c->hvx_stride;
    uint8_t * v_a[2]    = { base + 0u * slot_bytes, base + 1u * slot_bytes };
    uint8_t * v_b[2]    = { base + 2u * slot_bytes, base + 3u * slot_bytes };
    uint8_t * v_sum[2]  = { base + 4u * slot_bytes, base + 5u * slot_bytes };
    uint8_t * v_norm[2] = { base + 6u * slot_bytes, base + 7u * slot_bytes };

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t s = 0; s < n_steps && s < 2u; ++s) {
        const uint32_t row = r0 + s * B;
        const uint32_t cb  = MIN(B, r1 - row);
        dma_queue_push(dma_q, dma_make_data(c->dst_data,      v_sum[s]),  row_bytes, row_al, row_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(c->dst_norm_data, v_norm[s]), row_bytes, row_al, row_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(v_a[s], c->src_data   + (uint64_t) row * c->src_stride),
                       row_al, c->src_stride,   row_bytes, cb);
        dma_queue_push(dma_q, dma_make_data(v_b[s], c->src_b_data + (uint64_t) row * c->src_b_stride),
                       row_al, c->src_b_stride, row_bytes, cb);
    }

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t s   = step & 1u;
        const uint32_t row = r0 + step * B;
        const uint32_t cb  = MIN(B, r1 - row);

        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) row);
        hvx_fast_add_norm_affine_f32_rows(
            v_a[s], v_b[s], c->vtcm_weight, c->vtcm_bias, v_sum[s], v_norm[s],
            cb, row_al, (int) c->ne0, c->epsilon);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) row);

        dma_queue_push(dma_q, dma_make_data(c->dst_data      + (uint64_t) row * row_bytes, v_sum[s]),
                       row_bytes, row_al, row_bytes, cb);
        dma_queue_push(dma_q, dma_make_data(c->dst_norm_data + (uint64_t) row * row_bytes, v_norm[s]),
                       row_bytes, row_al, row_bytes, cb);

        if (step + 2u < n_steps) {
            const uint32_t nrow = r0 + (step + 2u) * B;
            const uint32_t ncb  = MIN(B, r1 - nrow);
            dma_queue_push(dma_q, dma_make_data(v_a[s], c->src_data   + (uint64_t) nrow * c->src_stride),
                           row_al, c->src_stride,   row_bytes, ncb);
            dma_queue_push(dma_q, dma_make_data(v_b[s], c->src_b_data + (uint64_t) nrow * c->src_b_stride),
                           row_al, c->src_b_stride, row_bytes, ncb);
        }
    }

    dma_queue_flush(dma_q);
}

static void norm_affine_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_norm_affine_ctx * c = (const struct htp_norm_affine_ctx *) data;

    const uint32_t rows_per_hvx = (c->nrows + nth - 1u) / nth;
    const uint32_t r0 = ith * rows_per_hvx;
    const uint32_t r1 = MIN(r0 + rows_per_hvx, c->nrows);
    if (r0 >= r1) {
        return;
    }

    const uint32_t B          = c->block_rows;
    const uint32_t my_rows    = r1 - r0;
    const uint32_t n_steps    = (my_rows + B - 1u) / B;
    const size_t   row_bytes  = c->row_bytes;
    const size_t   row_al     = c->row_aligned;
    const size_t   slot_bytes = c->slot_bytes;

    uint8_t * base     = c->vtcm_work + (size_t) ith * c->hvx_stride;
    uint8_t * v_src[2] = { base + 0u * slot_bytes, base + 1u * slot_bytes };
    uint8_t * v_dst[2] = { base + 2u * slot_bytes, base + 3u * slot_bytes };

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t s = 0; s < n_steps && s < 2u; ++s) {
        const uint32_t row = r0 + s * B;
        const uint32_t cb  = MIN(B, r1 - row);
        dma_queue_push(dma_q, dma_make_data(c->dst_data, v_dst[s]), row_bytes, row_al, row_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(v_src[s], c->src_data + (uint64_t) row * c->src_stride),
                       row_al, c->src_stride, row_bytes, cb);
    }

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t s   = step & 1u;
        const uint32_t row = r0 + step * B;
        const uint32_t cb  = MIN(B, r1 - row);

        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) row);
        if (c->vtcm_bias) {
            hvx_fast_norm_mul_add_f32_rows(
                v_src[s], c->vtcm_weight, c->vtcm_bias, v_dst[s],
                cb, row_al, row_al, (int) c->ne0, c->epsilon);
        } else {
            hvx_fast_norm_mul_f32_rows(
                v_src[s], c->vtcm_weight, v_dst[s],
                cb, row_al, row_al, (int) c->ne0, c->epsilon);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) row);

        dma_queue_push(dma_q, dma_make_data(c->dst_data + (uint64_t) row * row_bytes, v_dst[s]),
                       row_bytes, row_al, row_bytes, cb);

        if (step + 2u < n_steps) {
            const uint32_t nrow = r0 + (step + 2u) * B;
            const uint32_t ncb  = MIN(B, r1 - nrow);
            dma_queue_push(dma_q, dma_make_data(v_src[s], c->src_data + (uint64_t) nrow * c->src_stride),
                           row_al, c->src_stride, row_bytes, ncb);
        }
    }

    dma_queue_flush(dma_q);
}

static int op_unary_norm_affine(struct htp_ops_context * octx) {
    if (octx->ctx->mdev.count > 1) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const int32_t variant = octx->op_params[15];
    if (variant < HTP_NORM_VARIANT_MUL || variant > HTP_NORM_VARIANT_ADD_NORM_MUL_ADD) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const bool has_add    = (variant >= HTP_NORM_VARIANT_ADD_NORM);
    const bool has_weight = (variant != HTP_NORM_VARIANT_ADD_NORM);
    const bool has_bias   = (variant == HTP_NORM_VARIANT_MUL_ADD ||
                             variant == HTP_NORM_VARIANT_ADD_NORM_MUL_ADD);

    const struct htp_tensor * src0     = octx->src[0];
    const struct htp_tensor * src_b    = has_add    ? octx->src[1] : NULL;
    const struct htp_tensor * weight   = has_weight ? octx->src[has_add ? 2 : 1] : NULL;
    const struct htp_tensor * bias     = has_bias   ? octx->src[has_add ? 3 : 2] : NULL;
    const struct htp_tensor * dst      = octx->dsts[0];
    const struct htp_tensor * dst_norm = has_add    ? octx->dsts[1] : NULL;

    if (!src0 || !dst || (has_add && (!src_b || !dst_norm)) || (has_weight && !weight) || (has_bias && !bias)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (src0->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32 ||
        (has_add && (src_b->type != HTP_TYPE_F32 || dst_norm->type != HTP_TYPE_F32)) ||
        (has_weight && weight->type != HTP_TYPE_F32) ||
        (has_bias && bias->type != HTP_TYPE_F32)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t ne0 = src0->ne[0];
    if (ne0 == 0) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (has_weight &&
        (weight->ne[0] != ne0 || weight->ne[1] != 1 || weight->ne[2] != 1 || weight->ne[3] != 1 ||
         !htp_tensor_is_contiguous(weight, (uint32_t) sizeof(float)))) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (has_bias &&
        (bias->ne[0] != ne0 || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1 ||
         !htp_tensor_is_contiguous(bias, (uint32_t) sizeof(float)))) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (dst->ne[0] != src0->ne[0] || dst->ne[1] != src0->ne[1] ||
        dst->ne[2] != src0->ne[2] || dst->ne[3] != src0->ne[3] ||
        !htp_tensor_is_contiguous(dst, (uint32_t) sizeof(float))) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (has_add) {
        if (src_b->ne[0] != src0->ne[0] || src_b->ne[1] != src0->ne[1] ||
            src_b->ne[2] != src0->ne[2] || src_b->ne[3] != src0->ne[3] ||
            dst_norm->ne[0] != src0->ne[0] || dst_norm->ne[1] != src0->ne[1] ||
            dst_norm->ne[2] != src0->ne[2] || dst_norm->ne[3] != src0->ne[3] ||
            !htp_tensor_is_contiguous(dst_norm, (uint32_t) sizeof(float))) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    uint32_t nrows = 0;
    size_t   src_stride = 0;
    if (!htp_unary_gdn_extract_row_stride_f32(
            src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
            src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
            &nrows, &src_stride)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    uint32_t nrows_b = 0;
    size_t   src_b_stride = 0;
    if (has_add) {
        if (!htp_unary_gdn_extract_row_stride_f32(
                src_b->ne[0], src_b->ne[1], src_b->ne[2], src_b->ne[3],
                src_b->nb[0], src_b->nb[1], src_b->nb[2], src_b->nb[3],
                &nrows_b, &src_b_stride) ||
            nrows_b != nrows) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    const struct htp_unary_kernel_params * kparams = (const struct htp_unary_kernel_params *) octx->kernel_params;
    const uint32_t max_hvx = (kparams && kparams->n_hvx > 0 && kparams->n_hvx <= octx->ctx->n_hvx)
        ? kparams->n_hvx : octx->ctx->n_hvx;

    struct htp_unary_gdn_layout L;
    if (!htp_unary_gdn_solve_layout(&L, ne0, nrows, has_bias, has_add, max_hvx, octx->ctx->vtcm_size)) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }
    if (!htp_ops_context_set_n_hvx(octx, L.n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    float epsilon = 0.0f;
    memcpy(&epsilon, &octx->op_params[0], sizeof(float));

    uint8_t * vtcm_root   = (uint8_t *) octx->ctx->vtcm_base;
    uint8_t * vtcm_weight = has_weight ? vtcm_root : NULL;
    uint8_t * vtcm_bias   = has_bias   ? (vtcm_root + L.row_aligned) : NULL;

    if (has_weight || has_bias) {
        dma_queue * dma0 = octx->ctx->dma[0];
        if (has_weight) {
            dma_queue_push(dma0, dma_make_data(vtcm_weight, weight->data), L.row_aligned, L.row_bytes, L.row_bytes, 1);
        }
        if (has_bias) {
            dma_queue_push(dma0, dma_make_data(vtcm_bias, bias->data), L.row_aligned, L.row_bytes, L.row_bytes, 1);
        }
        dma_queue_flush(dma0);
    }

    struct htp_norm_affine_ctx ctx;
    ctx.src_data      = src0->data;
    ctx.src_b_data    = has_add ? src_b->data : 0;
    ctx.dst_data      = dst->data;
    ctx.dst_norm_data = has_add ? dst_norm->data : 0;
    ctx.vtcm_weight   = vtcm_weight;
    ctx.vtcm_bias     = vtcm_bias;
    ctx.vtcm_work     = vtcm_root + L.hdr_bytes;
    ctx.src_stride    = src_stride;
    ctx.src_b_stride  = src_b_stride;
    ctx.row_bytes     = L.row_bytes;
    ctx.row_aligned   = L.row_aligned;
    ctx.slot_bytes    = L.slot_bytes;
    ctx.hvx_stride    = L.hvx_stride;
    ctx.ne0           = ne0;
    ctx.nrows         = nrows;
    ctx.block_rows    = L.block_rows;
    ctx.epsilon       = epsilon;

    work_queue_run(octx->ctx->hvx_queue, has_add ? norm_add_affine_thread : norm_affine_thread, &ctx, L.n_hvx);
    return HTP_STATUS_OK;
}

struct htp_clsm_gate_ctx {
    dma_addr_t dyn_data;
    dma_addr_t go_data;
    dma_addr_t ao_data;
    dma_addr_t dst_data;
    uint8_t *  vtcm_base_scale;
    uint8_t *  vtcm_work;
    size_t     row_bytes;
    size_t     row_aligned;
    size_t     hvx_stride;
    uint32_t   ne0;
    uint32_t   nrows;
    float      scale;
};

static __attribute__((noinline)) void hvx_clsm_gate_combine_f32(
        float * restrict vt,
        const float * restrict vbase,
        const float * restrict vgo,
        const float * restrict vao,
        uint32_t ne0,
        float scale) {
    HVX_Vector * restrict       pt = (HVX_Vector *) vt;
    const HVX_Vector * restrict pb = (const HVX_Vector *) vbase;
    const HVX_Vector * restrict pg = (const HVX_Vector *) vgo;
    const HVX_Vector * restrict pa = (const HVX_Vector *) vao;
    const HVX_Vector v_scale = hvx_vec_splat_f32(scale);
    const uint32_t nvec = ne0 / 32u;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < nvec; ++i) {
        const HVX_Vector s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(pt[i], v_scale));
        const HVX_Vector g = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s, pb[i]));
        const HVX_Vector m = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(pg[i], g));
        pt[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pa[i], m));
    }
}

static void clsm_gate_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_clsm_gate_ctx * ctx = (const struct htp_clsm_gate_ctx *) data;
    const uint32_t r_per = (ctx->nrows + nth - 1u) / nth;
    const uint32_t r0    = ith * r_per;
    const uint32_t r1    = MIN(r0 + r_per, ctx->nrows);
    if (r0 >= r1) {
        return;
    }

    uint8_t * v_dyn = ctx->vtcm_work + (size_t) ith * ctx->hvx_stride;
    uint8_t * v_go  = v_dyn + ctx->row_aligned;
    uint8_t * v_ao  = v_go  + ctx->row_aligned;
    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t r = r0; r < r1; ++r) {
        const size_t roff = (size_t) r * ctx->row_bytes;
        dma_queue_push(dma_q, dma_make_data(v_dyn, ctx->dyn_data + roff), ctx->row_aligned, ctx->row_bytes, ctx->row_bytes, 1);
        dma_queue_push(dma_q, dma_make_data(v_go,  ctx->go_data  + roff), ctx->row_aligned, ctx->row_bytes, ctx->row_bytes, 1);
        dma_queue_push(dma_q, dma_make_data(v_ao,  ctx->ao_data  + roff), ctx->row_aligned, ctx->row_bytes, ctx->row_bytes, 1);
        dma_queue_flush(dma_q);

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r);
        hvx_tanh_f32_aa(v_dyn, v_dyn, ctx->ne0);
        hvx_clsm_gate_combine_f32((float *) v_dyn, (const float *) ctx->vtcm_base_scale,
                                  (const float *) v_go, (const float *) v_ao, ctx->ne0, ctx->scale);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r);

        dma_queue_push(dma_q, dma_make_data(ctx->dst_data + roff, v_dyn), ctx->row_bytes, ctx->row_aligned, ctx->row_bytes, 1);
        dma_queue_flush(dma_q);
    }
}

static int op_unary_clsm_gate(struct htp_ops_context * octx) {
    if (octx->ctx->mdev.count > 1) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const struct htp_tensor * dyn_g      = octx->src[0];
    const struct htp_tensor * base_scale = octx->src[1];
    const struct htp_tensor * go         = octx->src[2];
    const struct htp_tensor * ao         = octx->src[3];
    const struct htp_tensor * dst        = octx->dst;
    if (!dyn_g || !base_scale || !go || !ao || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (dyn_g->type != HTP_TYPE_F32 || base_scale->type != HTP_TYPE_F32 ||
        go->type != HTP_TYPE_F32 || ao->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const uint32_t ne0   = dyn_g->ne[0];
    const uint32_t nrows = dyn_g->ne[1] * dyn_g->ne[2] * dyn_g->ne[3];
    if (ne0 == 0u || (ne0 & 31u) != 0u || nrows == 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (base_scale->ne[0] != ne0 || base_scale->ne[1] != 1u || base_scale->ne[2] != 1u || base_scale->ne[3] != 1u ||
        !htp_tensor_is_contiguous(base_scale, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(dyn_g, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(go, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(ao, (uint32_t) sizeof(float)) ||
        !htp_tensor_is_contiguous(dst, (uint32_t) sizeof(float))) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const size_t   row_bytes   = (size_t) ne0 * sizeof(float);
    const size_t   row_aligned = hex_round_up(row_bytes, 128);
    const size_t   hvx_stride  = 3u * row_aligned;
    const uint32_t max_hvx     = octx->ctx->n_hvx > 0u ? octx->ctx->n_hvx : 1u;
    const uint32_t n_hvx       = MIN(max_hvx, nrows);
    const size_t   total_vtcm  = row_aligned + (size_t) n_hvx * hvx_stride;
    if (total_vtcm > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }
    if (!htp_ops_context_set_n_hvx(octx, n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    float scale = 0.0f;
    memcpy(&scale, &octx->op_params[1], sizeof(float));

    uint8_t * vtcm_root = (uint8_t *) octx->ctx->vtcm_base;
    dma_queue * dma0 = octx->ctx->dma[0];
    dma_queue_push(dma0, dma_make_data(vtcm_root, base_scale->data), row_aligned, row_bytes, row_bytes, 1);
    dma_queue_flush(dma0);

    struct htp_clsm_gate_ctx ctx = {
        .dyn_data        = dyn_g->data,
        .go_data         = go->data,
        .ao_data         = ao->data,
        .dst_data        = dst->data,
        .vtcm_base_scale = vtcm_root,
        .vtcm_work       = vtcm_root + row_aligned,
        .row_bytes       = row_bytes,
        .row_aligned     = row_aligned,
        .hvx_stride      = hvx_stride,
        .ne0             = ne0,
        .nrows           = nrows,
        .scale           = scale,
    };

    work_queue_run(octx->ctx->hvx_queue, clsm_gate_thread, &ctx, n_hvx);
    return HTP_STATUS_OK;
}

int op_unary(struct htp_ops_context * octx) {
    if (octx->op == HTP_OP_UNARY_SOFTPLUS && octx->op_params[15] != HTP_UNARY_VARIANT_NONE) {
        return op_unary_gdn_gate_prep(octx);
    }
    if (octx->op == HTP_OP_UNARY_TANH && octx->op_params[15] == HTP_TANH_VARIANT_CLSM_GATE) {
        return op_unary_clsm_gate(octx);
    }
    if (octx->op == HTP_OP_NORM && octx->op_params[15] != HTP_NORM_VARIANT_NONE) {
        return op_unary_norm_affine(octx);
    }

    switch (octx->src[0]->type) {
        case HTP_TYPE_F32:
        case HTP_TYPE_F16:
            return execute_op_unary(octx);

        default:
            return HTP_STATUS_NO_SUPPORT;
    }
}
