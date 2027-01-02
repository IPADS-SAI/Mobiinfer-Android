#include "htp-kparams-internal.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstring>

static void htp_pool_interior_range(
    uint32_t src_x, uint32_t dst_x, uint32_t kernel_x, uint32_t stride_x, int32_t pad_x,
    uint32_t * ox_lo, uint32_t * ox_hi
) {
    const uint32_t lo_raw = ((uint32_t) pad_x + stride_x - 1) / stride_x;
    *ox_lo = (lo_raw < dst_x) ? lo_raw : dst_x;

    const int32_t numer_hi = (int32_t) src_x - (int32_t) kernel_x + pad_x;
    if (numer_hi < 0) {
        *ox_hi = 0;
    } else {
        const uint32_t hi_raw = (uint32_t) numer_hi / stride_x + 1;
        *ox_hi = (hi_raw < dst_x) ? hi_raw : dst_x;
    }
    if (*ox_hi < *ox_lo) {
        *ox_hi = *ox_lo;
    }
}

bool htp_kparams_solve_pool_2d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_pool_2d_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;
    const bool is_pool_1d           = (op->op == GGML_OP_POOL_1D);

    const int32_t * params = dst->op_params;
    if (params[0] != GGML_OP_POOL_AVG && params[0] != GGML_OP_POOL_MAX) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (ggml_nbytes(src0) > UINT32_MAX - 256 || ggml_nbytes(dst) > UINT32_MAX - 256) {
        return false;
    }

    const int32_t kernel_x = params[1];
    const int32_t kernel_y = is_pool_1d ? 1 : params[2];
    const int32_t stride_x = params[is_pool_1d ? 2 : 3];
    const int32_t stride_y = is_pool_1d ? 1 : params[4];
    const int32_t pad_x    = params[is_pool_1d ? 3 : 5];
    const int32_t pad_y    = is_pool_1d ? 0 : params[6];

    if (kernel_x <= 0 || kernel_y <= 0 || stride_x <= 0 || stride_y <= 0 ||
        pad_x < 0 || pad_y < 0) {
        return false;
    }

    const uint32_t src_x            = (uint32_t) src0->ne[0];
    const uint32_t src_y            = is_pool_1d ? 1 : (uint32_t) src0->ne[1];
    const uint32_t dst_x            = (uint32_t) dst->ne[0];
    const uint32_t dst_y            = is_pool_1d ? 1 : (uint32_t) dst->ne[1];
    const uint32_t dst_plane_bytes  = dst_x * dst_y * sizeof(float);
    const uint32_t planes           = (uint32_t) (is_pool_1d
        ? (uint64_t) src0->ne[1] * (uint64_t) src0->ne[2] * (uint64_t) src0->ne[3]
        : (uint64_t) src0->ne[2] * (uint64_t) src0->ne[3]);
    const uint32_t n_hvx            = (std::min)(htp_session_n_hvx(sess), planes > 0 ? planes : 1);
    const uint32_t planes_per_chunk = (dst_plane_bytes > 0) ? (HEX_L2_LINE_SIZE / hex_gcd_u32(dst_plane_bytes, HEX_L2_LINE_SIZE)) : 1;

    struct htp_pool_vtcm_layout layout;
    if (!htp_pool_solve_layout(&layout, src_x, src_y, dst_x, dst_y, n_hvx, htp_session_vtcm_size(sess))) {
        return false;
    }

    kparams->src_x            = src_x;
    kparams->src_y            = src_y;
    kparams->dst_x            = dst_x;
    kparams->dst_y            = dst_y;
    kparams->kernel_x         = (uint32_t) kernel_x;
    kparams->kernel_y         = (uint32_t) kernel_y;
    kparams->stride_x         = (uint32_t) stride_x;
    kparams->stride_y         = (uint32_t) stride_y;
    kparams->pad_x            = pad_x;
    kparams->pad_y            = pad_y;
    kparams->n_hvx            = n_hvx;
    kparams->planes           = planes;
    kparams->planes_per_chunk = planes_per_chunk;
    kparams->pool_op          = (uint32_t) params[0];

    const bool exact_tiling = (kparams->pad_x == 0 && kparams->pad_y == 0 &&
                               kparams->stride_x == kparams->kernel_x && kparams->stride_y == kparams->kernel_y);
    const bool fast_ok      = exact_tiling && (kparams->kernel_x == 1 || kparams->kernel_x == 2);
    const bool narrow_ok    = fast_ok && ((uint64_t) kparams->dst_x * kparams->kernel_x <= 32);
    const bool global_ok    = exact_tiling &&
                              kparams->kernel_x == kparams->src_x && kparams->kernel_y == kparams->src_y &&
                              kparams->dst_x == 1 && kparams->dst_y == 1;
    const bool block_ok     = exact_tiling &&
                              kparams->kernel_y == 1 && kparams->stride_y == 1 &&
                              kparams->kernel_x >= 32;

    if (global_ok) {
        kparams->kernel_type = HTP_POOL_KERNEL_GLOBAL;
    } else if (block_ok) {
        kparams->kernel_type = HTP_POOL_KERNEL_BLOCK;
    } else if (narrow_ok) {
        kparams->kernel_type = HTP_POOL_KERNEL_HVX_NARROW;
    } else if (fast_ok) {
        kparams->kernel_type = HTP_POOL_KERNEL_HVX;
    } else {
        kparams->kernel_type = HTP_POOL_KERNEL_GENERAL;
    }

    kparams->avg_divide_count = (is_pool_1d && kparams->pool_op == GGML_OP_POOL_AVG) ? 1 : 0;
    htp_pool_interior_range(kparams->src_x, kparams->dst_x, kparams->kernel_x,
                            kparams->stride_x, kparams->pad_x,
                            &kparams->ox_lo, &kparams->ox_hi);
    kparams->inv_kernel_area = 1.0f / (float) (kparams->kernel_x * kparams->kernel_y);

    return true;
}

bool htp_kparams_solve_upscale(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * dst,
    struct htp_upscale_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const uint32_t src_x = (uint32_t) src0->ne[0];
    const uint32_t src_y = (uint32_t) src0->ne[1];
    const uint32_t src_z = (uint32_t) src0->ne[2];
    const uint32_t src_w = (uint32_t) src0->ne[3];

    const uint32_t dst_x = (uint32_t) dst->ne[0];
    const uint32_t dst_y = (uint32_t) dst->ne[1];
    const uint32_t dst_z = (uint32_t) dst->ne[2];
    const uint32_t dst_w = (uint32_t) dst->ne[3];

    if (src_x == 0 || src_y == 0 || src_z == 0 || src_w == 0 ||
        dst_x == 0 || dst_y == 0 || dst_z == 0 || dst_w == 0) {
        return false;
    }

    const bool is_src_contig_row = (src0->nb[0] == sizeof(float));
    const bool is_src_strided_2d = (src0->nb[0] > sizeof(float)) &&
                                   (src0->nb[0] % sizeof(float) == 0) &&
                                   (src0->nb[1] == (size_t) src_x * src0->nb[0]) &&
                                   ((size_t) src_x * src_y <= 0xFFFFu);

    if ((!is_src_contig_row && !is_src_strided_2d) || dst->nb[0] != sizeof(float)) {
        return false;
    }

    const int32_t mode_flags = dst->op_params[0];
    const uint32_t mode_raw  = (uint32_t) (mode_flags & 0xFF);
    if (mode_raw >= GGML_SCALE_MODE_COUNT) {
        return false;
    }

    const bool align_corners = (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) != 0;
    const bool antialias     = (mode_flags & GGML_SCALE_FLAG_ANTIALIAS) != 0;

    float sf0 = (float) dst_x / (float) src_x;
    float sf1 = (float) dst_y / (float) src_y;
    float sf2 = (float) dst_z / (float) src_z;
    float sf3 = (float) dst_w / (float) src_w;
    float pixel_offset = 0.5f;

    if (align_corners) {
        pixel_offset = 0.0f;
        sf0 = (dst_x > 1 && src_x > 1) ? (float) (dst_x - 1) / (float) (src_x - 1) : sf0;
        sf1 = (dst_y > 1 && src_y > 1) ? (float) (dst_y - 1) / (float) (src_y - 1) : sf1;
    }

    const float inv_sf0 = 1.0f / sf0;
    const float inv_sf1 = 1.0f / sf1;
    const float inv_sf2 = 1.0f / sf2;
    const float inv_sf3 = 1.0f / sf3;

    const float filter_radius0 = antialias ? (std::max)(1.0f, inv_sf0) : 0.0f;
    const float filter_radius1 = antialias ? (std::max)(1.0f, inv_sf1) : 0.0f;
    const float invscale0      = antialias ? (1.0f / filter_radius0) : 0.0f;
    const float invscale1      = antialias ? (1.0f / filter_radius1) : 0.0f;

    const uint32_t total_slices = dst_z * dst_w;
    uint32_t       n_hvx        = htp_session_n_hvx(sess);

    struct htp_upscale_vtcm_layout layout;
    uint32_t dst_nrows_per_chunk = 0;
    while (n_hvx > 0) {
        if (htp_upscale_solve_layout(&layout, src_x, src_y, dst_x, dst_y, inv_sf1, filter_radius1, n_hvx,
                                     htp_session_vtcm_size(sess), &dst_nrows_per_chunk)) {
            break;
        }
        n_hvx--;
    }
    if (n_hvx == 0) {
        return false;
    }

    size_t lut_x_size = 0;
    size_t elem_y_sz  = sizeof(uint32_t);
    if (mode_raw == HTP_UPSCALE_MODE_BICUBIC) {
        const uint32_t n_chunks = (dst_x + 31) / 32;
        lut_x_size = hex_round_up((size_t) n_chunks * sizeof(struct upscale_bicubic_x_chunk), 128);
        elem_y_sz  = sizeof(struct upscale_bicubic_y);
    } else if (antialias) {
        lut_x_size = hex_round_up(dst_x * sizeof(struct upscale_antialias_x), 128);
        elem_y_sz  = sizeof(struct upscale_antialias_y);
    } else if (mode_raw == HTP_UPSCALE_MODE_BILINEAR) {
        const uint32_t n_chunks = (dst_x + 31) / 32;
        lut_x_size = hex_round_up(n_chunks * sizeof(struct upscale_bilinear_x_chunk), 128);
        elem_y_sz  = sizeof(struct upscale_bilinear_y);
    } else {
        lut_x_size = hex_round_up(dst_x * sizeof(uint32_t), 128);
    }
    const size_t total_lut_size = lut_x_size + hex_round_up(dst_y * elem_y_sz, 128);
    if (total_lut_size > HTP_DDR_SPAD_SIZE) {
        return false;
    }

    const uint32_t chunks_per_slice = (dst_y + dst_nrows_per_chunk - 1) / dst_nrows_per_chunk;
    const uint32_t total_chunks     = total_slices * chunks_per_slice;

    n_hvx = (std::min)(n_hvx, total_chunks > 0 ? total_chunks : 1);
    htp_upscale_vtcm_layout_build(&layout, src_x, src_y, dst_x, dst_y, dst_nrows_per_chunk, inv_sf1, filter_radius1, n_hvx);

    const uint32_t slice_dst_bytes = dst_x * dst_y * sizeof(float);
    const uint32_t chunk_dst_bytes = dst_x * dst_nrows_per_chunk * sizeof(float);
    const bool     dst_contig      = (dst->nb[1] == (size_t) dst_x * sizeof(float)) &&
                                     (dst_z <= 1 || dst->nb[2] == (size_t) dst_y * dst->nb[1]) &&
                                     (dst_w <= 1 || dst->nb[3] == (size_t) dst_z * dst->nb[2]);

    uint32_t chunks_per_group = 0;
    if (dst_contig) {
        const uint32_t slices_per_group = (slice_dst_bytes > 0)
            ? (HEX_L2_LINE_SIZE / hex_gcd_u32(slice_dst_bytes, HEX_L2_LINE_SIZE))
            : 1;
        if (slices_per_group == 1 && (chunk_dst_bytes % HEX_L2_LINE_SIZE == 0)) {
            chunks_per_group = 1;
        } else {
            chunks_per_group = slices_per_group * chunks_per_slice;
        }
    }

    uint8_t kernel_type = HTP_UPSCALE_KERNEL_BILINEAR;
    if (mode_raw == HTP_UPSCALE_MODE_NEAREST) {
        if (dst_x == 2 * src_x && dst_y == 2 * src_y && !align_corners) {
            kernel_type = HTP_UPSCALE_KERNEL_NEAREST_2X;
        } else if (dst_x == 4 * src_x && dst_y == 4 * src_y && !align_corners) {
            kernel_type = HTP_UPSCALE_KERNEL_NEAREST_4X;
        } else {
            kernel_type = HTP_UPSCALE_KERNEL_NEAREST;
        }
    } else if (mode_raw == HTP_UPSCALE_MODE_BICUBIC) {
        kernel_type = HTP_UPSCALE_KERNEL_BICUBIC;
    } else if (antialias) {
        kernel_type = HTP_UPSCALE_KERNEL_BILINEAR_AA;
    } else if (dst_x == 2 * src_x && dst_y == 2 * src_y && !align_corners && (src_x % 32 == 0)) {
        kernel_type = HTP_UPSCALE_KERNEL_BILINEAR_2X;
    } else {
        kernel_type = HTP_UPSCALE_KERNEL_BILINEAR;
    }

    kparams->kernel_type          = kernel_type;
    kparams->mode                 = (uint8_t) mode_raw;
    kparams->align_corners        = align_corners ? 1 : 0;
    kparams->antialias            = antialias ? 1 : 0;

    kparams->inv_sf0              = inv_sf0;
    kparams->inv_sf1              = inv_sf1;
    kparams->inv_sf2              = inv_sf2;
    kparams->inv_sf3              = inv_sf3;
    kparams->pixel_offset         = pixel_offset;

    kparams->filter_radius0       = filter_radius0;
    kparams->filter_radius1       = filter_radius1;
    kparams->invscale0            = invscale0;
    kparams->invscale1            = invscale1;

    kparams->n_hvx                = n_hvx;
    kparams->chunks_per_group     = chunks_per_group;

    kparams->dst_nrows_per_chunk  = dst_nrows_per_chunk;
    kparams->chunks_per_slice     = chunks_per_slice;
    kparams->total_chunks         = total_chunks;
    kparams->vtcm_size            = (uint32_t) layout.total_bytes;

    kparams->div_chunks_per_slice = init_fastdiv_values(chunks_per_slice > 0 ? chunks_per_slice : 1);
    kparams->div_dst_z            = init_fastdiv_values(dst_z > 0 ? dst_z : 1);

    return true;
}

bool htp_kparams_solve_concat(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_concat_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_CONCAT_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (!src0 || !src1 || !dst) {
        return false;
    }

    int dim = ((const int32_t *) op->op_params)[0];
    if (dim < 0 || dim >= GGML_MAX_DIMS) {
        return false;
    }
    kparams->dim = dim;

    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_I32 &&
        !((dst->type == GGML_TYPE_Q8_0 || dst->type == GGML_TYPE_Q4_0) && dim >= 1 && (dst->ne[0] % 32) == 0) &&
        !((dst->type == GGML_TYPE_TQ4_0 || dst->type == GGML_TYPE_TQ3_0) && dim >= 1 && dst->ne[0] >= 128 && (dst->ne[0] % 128) == 0)) {
        return false;
    }
    if (src0->type != dst->type || src1->type != dst->type) {
        return false;
    }

    const uint32_t type_size  = ggml_type_size(dst->type);
    const uint32_t n_hvx      = htp_session_n_hvx(sess);
    const uint32_t mdev_count = htp_session_mdev_count(sess);
    const size_t   vtcm_size  = htp_session_vtcm_size(sess);

    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        const int64_t ne_d = (d == dim) ? src0->ne[d] + src1->ne[d] : src0->ne[d];
        if (dst->ne[d] != ne_d || (d != dim && src1->ne[d] != dst->ne[d])) {
            return false;
        }
    }

    const uint32_t max_gather_ne0 = 128 / type_size;
    const uint32_t total_rows     = (uint32_t) (dst->ne[1] * dst->ne[2] * dst->ne[3]);
    const bool     b_dense        = (src1->nb[0] == type_size);
    const bool     gather_strides_ok =
        src0->nb[1] >= (size_t) src0->ne[0] * type_size &&
        (b_dense ? src1->nb[1] >= (size_t) src1->ne[0] * type_size
                 : src1->nb[0] >= (size_t) src1->ne[1] * type_size);

    if (dim == 0 &&
        (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16) &&
        dst->ne[0] <= max_gather_ne0 &&
        dst->nb[0] == type_size && dst->nb[1] == (size_t) dst->ne[0] * type_size &&
        src0->nb[0] == type_size &&
        (src1->nb[0] == type_size || src1->nb[1] == type_size) &&
        gather_strides_ok &&
        htp_gather_rows_tensor_outer_contiguous(dst) &&
        htp_gather_rows_tensor_outer_contiguous(src0) &&
        htp_gather_rows_tensor_outer_contiguous(src1)) {

        if (htp_gather_rows_solve_layout(&kparams->u.gather,
                                         (uint32_t) src0->ne[0], (uint32_t) src0->nb[1],
                                         (uint32_t) src1->ne[0], (uint32_t) src1->nb[1], b_dense,
                                         type_size, total_rows,
                                         n_hvx, mdev_count, vtcm_size)) {
            kparams->kernel_type = HTP_CONCAT_KERNEL_GATHER_ROWS;
            kparams->n_hvx       = (uint8_t) n_hvx;
            kparams->vtcm_size   = kparams->u.gather.slice * n_hvx;
            return true;
        }
    }

    const bool dma_strides_ok = (src0->nb[0] == type_size && src1->nb[0] == type_size && dst->nb[0] == type_size);
    if (dma_strides_ok) {
        kparams->kernel_type = HTP_CONCAT_KERNEL_REGULAR;
        kparams->n_hvx       = 1;
        return true;
    }

    const bool is_src1_transposed = (src1->nb[0] > src1->nb[1]);
    const bool is_src0_transposed = (src0->nb[0] > src0->nb[1]);
    const bool transposed_rows_ok = (src0->nb[0] == type_size && src1->nb[1] == type_size && dst->nb[0] == type_size);

    if (dim == 0 && is_src1_transposed && !is_src0_transposed && transposed_rows_ok &&
        (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16)) {

        const uint32_t nth = n_hvx > 0 ? n_hvx : 8;
        struct htp_concat_transposed_vtcm_layout layout;
        htp_concat_transposed_vtcm_layout_build(&layout, (uint32_t) src0->ne[0], (uint32_t) src1->ne[0], type_size, nth);

        if (vtcm_size > 0 && layout.total_bytes > vtcm_size) {
            return false;
        }

        kparams->kernel_type          = HTP_CONCAT_KERNEL_TRANSPOSED;
        kparams->n_hvx                = nth;
        kparams->vtcm_size            = layout.total_bytes;
        kparams->u.transposed.div_ne2 = init_fastdiv_values((uint32_t) dst->ne[2]);
        return true;
    }

    return false;
}

// Permuted copy with strided dim 0 (e.g. channel-first <-> channel-last)
static bool htp_kparams_solve_cpy_transpose(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * dst,
    uint32_t type_size,
    struct htp_copy_kernel_params * kparams) {

    // View contiguous dst with src shape to support CPY with reshape
    const bool dst_cont = ggml_is_contiguous(dst);
    if (!dst_cont && !ggml_are_same_shape(src0, dst)) {
        return false;
    }

    // Drop size-1 dims and merge dims adjacent in both tensors
    size_t ne[GGML_MAX_DIMS];
    size_t nbs[GGML_MAX_DIMS];
    size_t nbd[GGML_MAX_DIMS];
    size_t dst_stride = type_size;
    int    n          = 0;
    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        const size_t sd = dst_cont ? dst_stride : dst->nb[d];
        dst_stride *= (size_t) src0->ne[d];
        if (src0->ne[d] == 1) {
            continue;
        }
        if (n > 0 && src0->nb[d] == nbs[n - 1] * ne[n - 1] && sd == nbd[n - 1] * ne[n - 1]) {
            ne[n - 1] *= (size_t) src0->ne[d];
            continue;
        }
        ne[n]  = (size_t) src0->ne[d];
        nbs[n] = src0->nb[d];
        nbd[n] = sd;
        n++;
    }

    // Fold leading dense dim into element block
    size_t es = type_size;
    for (int i = 0; i < n; i++) {
        if (nbs[i] == type_size && nbd[i] == type_size) {
            es *= ne[i];
            for (int j = i; j + 1 < n; j++) {
                ne[j]  = ne[j + 1];
                nbs[j] = nbs[j + 1];
                nbd[j] = nbd[j + 1];
            }
            n--;
            break;
        }
    }
    if (es > 128 || (es & (es - 1)) != 0) {
        return false;
    }

    // Transpose axes: dim a dense in dst, dim k dense in src
    int a = -1;
    int k = -1;
    for (int i = 0; i < n; i++) {
        if (a < 0 && nbd[i] == es) {
            a = i;
        }
        if (k < 0 && nbs[i] == es) {
            k = i;
        }
    }
    if (a < 0 || k < 0 || a == k) {
        return false;
    }

    struct htp_copy_transpose_params tp = {};
    tp.elem_size = (uint8_t) es;
    tp.ne[0]     = (uint32_t) ne[a];
    tp.ne[1]     = (uint32_t) ne[k];
    tp.ne[2]     = 1;
    tp.src_nb[0] = (uint32_t) nbs[a];
    tp.dst_nb[0] = (uint32_t) nbd[k];
    tp.packed    = nbd[k] == ne[a] * es && ne[a] * es < 128 && 128 % (ne[a] * es) == 0;

    size_t ne3 = 1;
    int    m   = 0;
    for (int i = 0; i < n; i++) {
        if (i == a || i == k) {
            continue;
        }
        if (m == 0) {
            tp.ne[2] = (uint32_t) ne[i];
        } else {
            ne3 = ne[i];
        }
        tp.src_nb[1 + m] = (uint32_t) nbs[i];
        tp.dst_nb[1 + m] = (uint32_t) nbd[i];
        m++;
    }

    const uint32_t n_hvx     = htp_session_n_hvx(sess);
    const size_t   vtcm_size = htp_session_vtcm_size(sess);
    uint64_t       vtcm      = 0;
    for (uint32_t blk_bytes = HTP_COPY_TRANSPOSE_BLK_BYTES; ; blk_bytes /= 2) {
        if (!htp_copy_transpose_layout_build(&tp, blk_bytes)) {
            return false;
        }
        vtcm = (uint64_t) n_hvx * 2 * (tp.in_buf_size + tp.out_buf_size);
        if (vtcm <= vtcm_size) {
            break;
        }
    }

    const uint64_t total_tiles = (uint64_t) tp.n0b * tp.nkb * tp.ne[2] * ne3;
    if (total_tiles > UINT32_MAX) {
        return false;
    }
    tp.total_tiles = (uint32_t) total_tiles;
    tp.div_nkb     = init_fastdiv_values(tp.nkb);
    tp.div_n0b     = init_fastdiv_values(tp.n0b);
    tp.div_ne2     = init_fastdiv_values(tp.ne[2]);

    kparams->kernel_type = HTP_COPY_KERNEL_TRANSPOSE;
    kparams->n_hvx       = (uint8_t) n_hvx;
    kparams->vtcm_size   = (uint32_t) vtcm;
    kparams->u.transpose = tp;
    return true;
}

bool htp_kparams_solve_cpy(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_copy_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_COPY_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (!src0 || !dst) {
        return false;
    }

    // Contiguous same-type Q8_0/Q4_0/TQ4_0/TQ3_0 copy (e.g. dual-HTP quantized KV cache transfers
    // between HTP0 and HTP1): cpy_1d_contig performs a pure byte-level DDR DMA copy of
    // (total_elems * src0_type_size) bytes, so pack whole blocks directly.
    if ((src0->type == GGML_TYPE_Q8_0  && dst->type == GGML_TYPE_Q8_0)  ||
        (src0->type == GGML_TYPE_Q4_0  && dst->type == GGML_TYPE_Q4_0)  ||
        (src0->type == GGML_TYPE_TQ4_0 && dst->type == GGML_TYPE_TQ4_0) ||
        (src0->type == GGML_TYPE_TQ3_0 && dst->type == GGML_TYPE_TQ3_0)) {
        if (ggml_hexagon_tensor_find_tiled_base(src0, nullptr) != nullptr ||
            ggml_hexagon_tensor_find_tiled_base(dst, nullptr) != nullptr) {
            return false;
        }
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (src0->ne[d] < 0 || dst->ne[d] < 0) {
                return false;
            }
        }
        const int64_t blck_size = ggml_blck_size(src0->type);
        const size_t  type_size = ggml_type_size(src0->type);
        const int64_t nelem_src = ggml_nelements(src0);
        const int64_t nelem_dst = ggml_nelements(dst);
        if (blck_size <= 0 || nelem_src != nelem_dst || nelem_src < 0) {
            return false;
        }
        if ((src0->ne[0] % blck_size) != 0 || (dst->ne[0] % blck_size) != 0) {
            return false;
        }
        if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst) ||
            src0->nb[0] != type_size || dst->nb[0] != type_size) {
            return false;
        }
        const uint64_t n_blocks = (uint64_t) nelem_src / (uint64_t) blck_size;
        if (type_size == 0 || type_size > UINT8_MAX || n_blocks > UINT32_MAX ||
            n_blocks > (uint64_t) UINT32_MAX / (uint64_t) type_size) {
            return false;
        }
        kparams->src0_type_size = (uint8_t) type_size;
        kparams->dst_type_size  = (uint8_t) type_size;
        kparams->total_elems    = (uint32_t) n_blocks;
        kparams->kernel_type    = HTP_COPY_KERNEL_1D_CONTIG;
        return true;
    }

    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_I32) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_I32 &&
        !(src0->type == GGML_TYPE_F32 && (dst->type == GGML_TYPE_Q8_0 || dst->type == GGML_TYPE_Q4_0) &&
          src0->ne[0] > 0 && (src0->ne[0] % 32) == 0) &&
        !(src0->type == GGML_TYPE_F32 && (dst->type == GGML_TYPE_TQ4_0 || dst->type == GGML_TYPE_TQ3_0) &&
          src0->ne[0] >= 128 && (src0->ne[0] % 128) == 0)) {
        return false;
    }

    const int64_t nelem_src = ggml_nelements(src0);
    const int64_t nelem_dst = ggml_nelements(dst);
    if (nelem_src != nelem_dst || nelem_src < 0) {
        return false;
    }

    const uint32_t src_type_size = ggml_type_size(src0->type);
    const uint32_t dst_type_size = ggml_type_size(dst->type);

    kparams->src0_type_size = (uint8_t) src_type_size;
    kparams->dst_type_size  = (uint8_t) dst_type_size;
    kparams->total_elems    = (uint32_t) nelem_src;

    if (nelem_src == 0) {
        kparams->kernel_type = HTP_COPY_KERNEL_1D_CONTIG;
        return true;
    }

    if (nelem_src == 1) {
        if (src0->type == dst->type) {
            kparams->kernel_type = HTP_COPY_KERNEL_SCALAR;
            return true;
        }
        if ((src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32) ||
            (src0->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32) ||
            (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) ||
            (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32)) {
            kparams->kernel_type = HTP_COPY_KERNEL_SCALAR;
            return true;
        }
        return false;
    }

    const bool sametype = (src0->type == dst->type);
    const bool same_extents = ggml_are_same_shape(src0, dst);

    const size_t src_row_bytes = ggml_row_size(src0->type, src0->ne[0]);
    const size_t dst_row_bytes = ggml_row_size(dst->type,  dst->ne[0]);
    const bool transposed = (src0->nb[0] > src0->nb[1])    || (dst->nb[0] > dst->nb[1]) ||
                            (src0->nb[0] != src_type_size) || (dst->nb[0] != dst_type_size) ||
                            (src0->nb[1] < src_row_bytes)  || (dst->nb[1] < dst_row_bytes);
    const bool sameshape  = same_extents && !transposed;

    const bool src_is_contiguous = ggml_is_contiguous(src0);
    const bool dst_is_contiguous = ggml_is_contiguous(dst);

    const uint32_t n_hvx      = htp_session_n_hvx(sess);
    const uint32_t mdev_count = htp_session_mdev_count(sess);
    const size_t   vtcm_size  = htp_session_vtcm_size(sess);

    if (sametype) {
        if (src_is_contiguous && dst_is_contiguous) {
            kparams->kernel_type = HTP_COPY_KERNEL_1D_CONTIG;
            return true;
        }

        const uint32_t max_gather_ne0 = 128 / src_type_size;
        const uint32_t total_rows     = (uint32_t) (src0->ne[1] * src0->ne[2] * src0->ne[3]);
        if ((src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
            dst_is_contiguous && !src_is_contiguous &&
            src0->nb[0] == src_type_size && src0->ne[0] <= max_gather_ne0 &&
            src0->nb[1] >= (size_t) src0->ne[0] * src_type_size &&
            total_rows > 1 &&
            htp_gather_rows_tensor_outer_contiguous(src0)) {

            if (htp_gather_rows_solve_layout(&kparams->u.gather,
                                             (uint32_t) src0->ne[0], (uint32_t) src0->nb[1],
                                             0, 0, false,
                                             src_type_size, total_rows,
                                             n_hvx, mdev_count, vtcm_size)) {
                kparams->kernel_type = HTP_COPY_KERNEL_GATHER_ROWS;
                kparams->n_hvx       = (uint8_t) n_hvx;
                kparams->vtcm_size   = kparams->u.gather.slice * n_hvx;
                return true;
            }
        }

        if (htp_kparams_solve_cpy_transpose(sess, src0, dst, src_type_size, kparams)) {
            return true;
        }

        if (sameshape) {
            kparams->kernel_type = HTP_COPY_KERNEL_SAMESHAPE_SAMETYPE;
            kparams->total_rows  = (uint32_t) (src0->ne[1] * src0->ne[2] * src0->ne[3]);
            return true;
        }

        kparams->kernel_type = HTP_COPY_KERNEL_RESHAPE;
        kparams->n_hvx       = n_hvx > 0 ? (uint8_t) n_hvx : 4;
        kparams->u.reshape.div_ne0            = init_fastdiv_values((uint32_t) dst->ne[0]);
        kparams->u.reshape.div_ne1_ne0        = init_fastdiv_values((uint32_t) (dst->ne[1] * dst->ne[0]));
        kparams->u.reshape.div_ne2_ne1_ne0    = init_fastdiv_values((uint32_t) (dst->ne[2] * dst->ne[1] * dst->ne[0]));
        kparams->u.reshape.div_ne00           = init_fastdiv_values((uint32_t) src0->ne[0]);
        kparams->u.reshape.div_ne01_ne00      = init_fastdiv_values((uint32_t) (src0->ne[1] * src0->ne[0]));
        kparams->u.reshape.div_ne02_ne01_ne00 = init_fastdiv_values((uint32_t) (src0->ne[2] * src0->ne[1] * src0->ne[0]));
        return true;
    }

    if (!sameshape) {
        return false;
    }

    const bool valid_conversion = (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) ||
                                  (src0->type == GGML_TYPE_F32 && (dst->type == GGML_TYPE_Q8_0 || dst->type == GGML_TYPE_Q4_0) && (src0->ne[0] % 32) == 0) ||
                                  (src0->type == GGML_TYPE_F32 && (dst->type == GGML_TYPE_TQ4_0 || dst->type == GGML_TYPE_TQ3_0) && src0->ne[0] >= 128 && (src0->ne[0] % 128) == 0) ||
                                  (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) ||
                                  (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32) ||
                                  (src0->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);
    if (!valid_conversion) {
        return false;
    }

    uint32_t nth = n_hvx > 0 ? n_hvx : 4;
    struct htp_copy_convert_vtcm_layout layout;
    htp_copy_convert_solve_layout(&layout, (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], src_type_size, dst_type_size, nth);

    while (nth > 1 && vtcm_size > 0 && layout.total_bytes > vtcm_size) {
        --nth;
        htp_copy_convert_solve_layout(&layout, (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], src_type_size, dst_type_size, nth);
    }

    if (vtcm_size > 0 && layout.total_bytes > vtcm_size) {
        return false;
    }

    kparams->kernel_type             = HTP_COPY_KERNEL_SAMESHAPE_CONVERT;
    kparams->total_rows              = (uint32_t) (src0->ne[1] * src0->ne[2] * src0->ne[3]);
    kparams->n_hvx                   = (uint8_t) nth;
    kparams->vtcm_size               = (uint32_t) layout.total_bytes;
    kparams->u.convert.blk_rows      = layout.blk_rows;
    kparams->u.convert.div_ne01      = init_fastdiv_values((uint32_t) src0->ne[1]);
    kparams->u.convert.div_ne02_ne01 = init_fastdiv_values((uint32_t) (src0->ne[2] * src0->ne[1]));

    return true;
}

static bool im2col_3d_calc_output_size(
    uint32_t input, uint32_t kernel, int32_t stride, int32_t padding, int32_t dilation, uint32_t * output
) {
    if (stride <= 0 || padding < 0 || dilation <= 0 || kernel == 0) {
        return false;
    }

    const int64_t numerator = (int64_t) input + 2LL * padding - (int64_t) dilation * (kernel - 1) - 1;
    if (numerator < 0) {
        return false;
    }

    const uint64_t size = (uint64_t) (numerator / stride) + 1;
    if (size == 0 || size > UINT32_MAX) {
        return false;
    }

    *output = (uint32_t) size;
    return true;
}

bool htp_kparams_solve_im2col(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_im2col_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_IM2COL_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (!src0 || !src1 || !dst) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32)) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int32_t * op_params = (const int32_t *) op->op_params;
    const int32_t s0 = op_params[0];
    const int32_t s1 = op_params[1];
    const int32_t p0 = op_params[2];
    const int32_t p1 = op_params[3];
    const int32_t d0 = op_params[4];
    const int32_t d1 = op_params[5];
    const bool is_2D = (op_params[6] == 1);

    if (s0 <= 0 || d0 <= 0 || p0 < 0) {
        return false;
    }
    if (is_2D && (s1 <= 0 || d1 <= 0 || p1 < 0)) {
        return false;
    }

    const uint32_t N  = is_2D ? (uint32_t) src1->ne[3] : (uint32_t) src1->ne[2];
    const uint32_t IC = is_2D ? (uint32_t) src1->ne[2] : (uint32_t) src1->ne[1];
    const uint32_t IH = is_2D ? (uint32_t) src1->ne[1] : 1;
    const uint32_t IW = (uint32_t) src1->ne[0];
    const uint32_t KH = is_2D ? (uint32_t) src0->ne[1] : 1;
    const uint32_t KW = (uint32_t) src0->ne[0];
    const uint32_t OH = is_2D ? (uint32_t) dst->ne[2] : 1;
    const uint32_t OW = (uint32_t) dst->ne[1];

    if (KW == 0 || KH == 0 || IW == 0 || IH == 0 || IC == 0 || OW == 0 || OH == 0 || N == 0) {
        return false;
    }

    const uint64_t patch_stride_64 = (uint64_t) IC * KH * KW;
    const uint64_t total_rows_64   = (uint64_t) N * OH;
    if (patch_stride_64 > UINT32_MAX || total_rows_64 > UINT32_MAX) {
        return false;
    }
    const uint32_t patch_stride = (uint32_t) patch_stride_64;
    const uint32_t total_rows   = (uint32_t) total_rows_64;

    if (dst->ne[0] != patch_stride || dst->ne[1] != OW || (is_2D && dst->ne[2] != OH)) {
        return false;
    }

    const uint32_t dst_elem = (dst->type == GGML_TYPE_F16) ? sizeof(ggml_fp16_t) : sizeof(float);

    bool is_patchembed = ggml_is_contiguous(src1) && (s0 == (int32_t) KW && p0 == 0 && d0 == 1);
    if (is_2D) {
        is_patchembed = is_patchembed && (s1 == (int32_t) KH && p1 == 0 && d1 == 1);
    }

    const uint32_t max_hvx        = (sess && htp_session_n_hvx(sess) > 0) ? htp_session_n_hvx(sess) : 8;
    const uint32_t n_hvx          = (total_rows < max_hvx) ? total_rows : max_hvx;
    const uint32_t vtcm_size      = (sess && htp_session_vtcm_size(sess) > 0) ? (uint32_t) htp_session_vtcm_size(sess) : 0;
    const uint32_t row_size       = (uint32_t) dst->nb[2];
    const uint32_t rows_per_chunk = (row_size > 0) ? (HEX_L2_LINE_SIZE / hex_gcd_u32(row_size, HEX_L2_LINE_SIZE)) : 1;

    if (is_patchembed) {
        const uint64_t src_row_bytes_raw = (uint64_t) IC * KH * IW * sizeof(float);
        const uint64_t dst_row_bytes_raw = (uint64_t) OW * patch_stride * dst_elem;
        if (src_row_bytes_raw <= UINT32_MAX && dst_row_bytes_raw <= UINT32_MAX) {
            const uint32_t src_row_bytes = hex_round_up((uint32_t) src_row_bytes_raw, 256);
            const uint32_t dst_row_bytes = hex_round_up((uint32_t) dst_row_bytes_raw, 256);

            struct htp_im2col_vtcm_layout layout;
            htp_im2col_vtcm_layout_build(&layout, src_row_bytes, dst_row_bytes, n_hvx,
                                         htp_im2col_scratch_bytes(HTP_IM2COL_KERNEL_PATCHEMBED_DMA, KH, patch_stride));

            if (vtcm_size == 0 || layout.total_bytes <= vtcm_size) {
                kparams->kernel_type          = HTP_IM2COL_KERNEL_PATCHEMBED_DMA;
                kparams->n_hvx                = (uint8_t) n_hvx;
                kparams->vtcm_size            = (uint32_t) layout.total_bytes;
                kparams->src_row_bytes        = src_row_bytes;
                kparams->dst_row_bytes        = dst_row_bytes;
                kparams->owb                  = OW;
                kparams->wb                   = IW;
                kparams->nbpr                 = 1;
                kparams->N                    = N;
                kparams->IC                   = IC;
                kparams->ID                   = 1;
                kparams->IH                   = IH;
                kparams->IW                   = IW;
                kparams->KD                   = 1;
                kparams->KH                   = KH;
                kparams->KW                   = KW;
                kparams->OD                   = 1;
                kparams->OH                   = OH;
                kparams->OW                   = OW;
                kparams->patch_stride         = patch_stride;
                kparams->total_rows           = total_rows;
                kparams->rows_per_chunk       = rows_per_chunk;
                kparams->div_OH               = init_fastdiv_values(OH);
                kparams->div_OD               = init_fastdiv_values(1);
                return true;
            }
        }
    }

    for (uint32_t owb = (OW < 256 ? OW : 256); owb >= 1; owb--) {
        const uint64_t Wb = (uint64_t) (owb - 1) * s0 + (uint64_t) (KW - 1) * d0 + 1;
        if (Wb > UINT32_MAX) {
            if (owb == 1) break;
            continue;
        }

        const uint64_t src_row_bytes_raw = (uint64_t) IC * KH * Wb * sizeof(float);
        const uint64_t dst_row_bytes_raw = (uint64_t) owb * patch_stride * dst_elem;
        if (src_row_bytes_raw > UINT32_MAX || dst_row_bytes_raw > UINT32_MAX) {
            if (owb == 1) break;
            continue;
        }

        const uint32_t src_row_bytes = hex_round_up((uint32_t) src_row_bytes_raw, 256);
        const uint32_t dst_row_bytes = hex_round_up((uint32_t) dst_row_bytes_raw, 256);

        // threads work on output-col blocks, so a single output row (1D) can use them all
        const uint32_t nbpr        = (OW + owb - 1) / owb;
        const uint64_t nblocks     = (uint64_t) total_rows * nbpr;
        const uint32_t blk_threads = (uint32_t) (nblocks < max_hvx ? nblocks : max_hvx);

        struct htp_im2col_vtcm_layout layout;
        htp_im2col_vtcm_layout_build(&layout, src_row_bytes, dst_row_bytes, blk_threads,
                                     htp_im2col_scratch_bytes(HTP_IM2COL_KERNEL_BLOCKED_DMA, KH, patch_stride));

        if (vtcm_size == 0 || layout.total_bytes <= vtcm_size) {
            kparams->kernel_type          = HTP_IM2COL_KERNEL_BLOCKED_DMA;
            kparams->n_hvx                = (uint8_t) blk_threads;
            kparams->vtcm_size            = (uint32_t) layout.total_bytes;
            kparams->src_row_bytes        = src_row_bytes;
            kparams->dst_row_bytes        = dst_row_bytes;
            kparams->owb                  = owb;
            kparams->wb                   = (uint32_t) Wb;
            kparams->nbpr                 = nbpr;
            kparams->N                    = N;
            kparams->IC                   = IC;
            kparams->ID                   = 1;
            kparams->IH                   = IH;
            kparams->IW                   = IW;
            kparams->KD                   = 1;
            kparams->KH                   = KH;
            kparams->KW                   = KW;
            kparams->OD                   = 1;
            kparams->OH                   = OH;
            kparams->OW                   = OW;
            kparams->patch_stride         = patch_stride;
            kparams->total_rows           = total_rows;
            kparams->rows_per_chunk       = rows_per_chunk;
            kparams->div_OH               = init_fastdiv_values(OH);
            kparams->div_OD               = init_fastdiv_values(1);
            kparams->div_nbpr             = init_fastdiv_values(nbpr);
            return true;
        }
        if (owb == 1) break;
    }

    return false;
}

bool htp_kparams_solve_im2col_3d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_im2col_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_IM2COL_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (!src0 || !src1 || !dst) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32)) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int32_t * params = (const int32_t *) op->op_params;
    const int32_t s0 = params[0], s1 = params[1], s2 = params[2];
    const int32_t p0 = params[3], p1 = params[4], p2 = params[5];
    const int32_t d0 = params[6], d1 = params[7], d2 = params[8];
    const int32_t ic = params[9];

    if (s0 <= 0 || s1 <= 0 || s2 <= 0 ||
        p0 < 0  || p1 < 0  || p2 < 0  ||
        d0 <= 0 || d1 <= 0 || d2 <= 0 || ic <= 0) {
        return false;
    }
    if (src1->ne[3] % ic != 0) {
        return false;
    }

    const uint32_t IC = (uint32_t) ic;
    const uint32_t N  = (uint32_t) (src1->ne[3] / IC);
    if (N == 0) {
        return false;
    }

    uint32_t OW, OH, OD;
    if (!im2col_3d_calc_output_size(src1->ne[0], src0->ne[0], s0, p0, d0, &OW) ||
        !im2col_3d_calc_output_size(src1->ne[1], src0->ne[1], s1, p1, d1, &OH) ||
        !im2col_3d_calc_output_size(src1->ne[2], src0->ne[2], s2, p2, d2, &OD)) {
        return false;
    }

    const uint32_t KD = (uint32_t) src0->ne[2];
    const uint32_t KH = (uint32_t) src0->ne[1];
    const uint32_t KW = (uint32_t) src0->ne[0];
    const uint32_t ID = (uint32_t) src1->ne[2];
    const uint32_t IH = (uint32_t) src1->ne[1];
    const uint32_t IW = (uint32_t) src1->ne[0];

    const uint64_t patch_stride_64 = (uint64_t) IC * KD * KH * KW;
    const uint64_t total_rows_64   = (uint64_t) N * OD * OH;
    const uint64_t dst_ne3_64      = (uint64_t) OD * N;

    if (patch_stride_64 > UINT32_MAX || total_rows_64 > UINT32_MAX || dst_ne3_64 > UINT32_MAX) {
        return false;
    }
    const uint32_t patch_stride = (uint32_t) patch_stride_64;
    const uint32_t total_rows   = (uint32_t) total_rows_64;
    const uint32_t dst_ne3      = (uint32_t) dst_ne3_64;

    if (dst->ne[0] != patch_stride || dst->ne[1] != OW || dst->ne[2] != OH || dst->ne[3] != dst_ne3) {
        return false;
    }

    const uint32_t dst_elem = (dst->type == GGML_TYPE_F16) ? sizeof(ggml_fp16_t) : sizeof(float);

    const bool is_patchembed = ggml_is_contiguous(src1) &&
                               (s0 == (int32_t) KW && s1 == (int32_t) KH && s2 == (int32_t) KD &&
                                p0 == 0 && p1 == 0 && p2 == 0 &&
                                d0 == 1 && d1 == 1 && d2 == 1);

    const uint32_t max_hvx        = (sess && htp_session_n_hvx(sess) > 0) ? htp_session_n_hvx(sess) : 8;
    const uint32_t n_hvx          = (total_rows < max_hvx) ? total_rows : max_hvx;
    const uint32_t vtcm_size      = (sess && htp_session_vtcm_size(sess) > 0) ? (uint32_t) htp_session_vtcm_size(sess) : 0;
    const uint32_t row_size       = (uint32_t) dst->nb[2];
    const uint32_t rows_per_chunk = (row_size > 0) ? (HEX_L2_LINE_SIZE / hex_gcd_u32(row_size, HEX_L2_LINE_SIZE)) : 1;

    if (is_patchembed) {
        const uint64_t src_row_bytes_raw = (uint64_t) IC * KD * KH * IW * sizeof(float);
        const uint64_t dst_row_bytes_raw = (uint64_t) OW * patch_stride * dst_elem;
        if (src_row_bytes_raw <= UINT32_MAX && dst_row_bytes_raw <= UINT32_MAX) {
            const uint32_t src_row_bytes = hex_round_up((uint32_t) src_row_bytes_raw, 256);
            const uint32_t dst_row_bytes = hex_round_up((uint32_t) dst_row_bytes_raw, 256);

            struct htp_im2col_vtcm_layout layout;
            htp_im2col_vtcm_layout_build(&layout, src_row_bytes, dst_row_bytes, n_hvx, 256);

            if (vtcm_size == 0 || layout.total_bytes <= vtcm_size) {
                kparams->kernel_type          = HTP_IM2COL_KERNEL_PATCHEMBED_DMA;
                kparams->n_hvx                = (uint8_t) n_hvx;
                kparams->vtcm_size            = (uint32_t) layout.total_bytes;
                kparams->src_row_bytes        = src_row_bytes;
                kparams->dst_row_bytes        = dst_row_bytes;
                kparams->owb                  = OW;
                kparams->wb                   = IW;
                kparams->nbpr                 = 1;
                kparams->N                    = N;
                kparams->IC                   = IC;
                kparams->ID                   = ID;
                kparams->IH                   = IH;
                kparams->IW                   = IW;
                kparams->KD                   = KD;
                kparams->KH                   = KH;
                kparams->KW                   = KW;
                kparams->OD                   = OD;
                kparams->OH                   = OH;
                kparams->OW                   = OW;
                kparams->patch_stride         = patch_stride;
                kparams->total_rows           = total_rows;
                kparams->rows_per_chunk       = rows_per_chunk;
                kparams->div_OH               = init_fastdiv_values(OH);
                kparams->div_OD               = init_fastdiv_values(OD);
                return true;
            }
        }
    }

    for (uint32_t owb = (OW < 256 ? OW : 256); owb >= 1; owb--) {
        const uint64_t Wb = (uint64_t) (owb - 1) * s0 + (uint64_t) (KW - 1) * d0 + 1;
        if (Wb > UINT32_MAX) {
            if (owb == 1) break;
            continue;
        }

        const uint64_t src_row_bytes_raw = (uint64_t) IC * KD * KH * Wb * sizeof(float);
        const uint64_t dst_row_bytes_raw = (uint64_t) owb * patch_stride * dst_elem;
        if (src_row_bytes_raw > UINT32_MAX || dst_row_bytes_raw > UINT32_MAX) {
            if (owb == 1) break;
            continue;
        }

        const uint32_t src_row_bytes = hex_round_up((uint32_t) src_row_bytes_raw, 256);
        const uint32_t dst_row_bytes = hex_round_up((uint32_t) dst_row_bytes_raw, 256);

        struct htp_im2col_vtcm_layout layout;
        htp_im2col_vtcm_layout_build(&layout, src_row_bytes, dst_row_bytes, n_hvx, 256);

        if (vtcm_size == 0 || layout.total_bytes <= vtcm_size) {
            kparams->kernel_type          = HTP_IM2COL_KERNEL_BLOCKED_DMA;
            kparams->n_hvx                = (uint8_t) n_hvx;
            kparams->vtcm_size            = (uint32_t) layout.total_bytes;
            kparams->src_row_bytes        = src_row_bytes;
            kparams->dst_row_bytes        = dst_row_bytes;
            kparams->owb                  = owb;
            kparams->wb                   = (uint32_t) Wb;
            kparams->nbpr                 = (OW + owb - 1) / owb;
            kparams->N                    = N;
            kparams->IC                   = IC;
            kparams->ID                   = ID;
            kparams->IH                   = IH;
            kparams->IW                   = IW;
            kparams->KD                   = KD;
            kparams->KH                   = KH;
            kparams->KW                   = KW;
            kparams->OD                   = OD;
            kparams->OH                   = OH;
            kparams->OW                   = OW;
            kparams->patch_stride         = patch_stride;
            kparams->total_rows           = total_rows;
            kparams->rows_per_chunk       = rows_per_chunk;
            kparams->div_OH               = init_fastdiv_values(OH);
            kparams->div_OD               = init_fastdiv_values(OD);
            return true;
        }
        if (owb == 1) break;
    }

    return false;
}

bool htp_kparams_solve_pad(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_pad_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int32_t lp0      = ((const int32_t *) op->op_params)[0];
    const int32_t rp0      = ((const int32_t *) op->op_params)[1];
    const bool    circular = (((const int32_t *) op->op_params)[8] != 0);

    if (circular && (lp0 > src0->ne[0] || rp0 > src0->ne[0])) {
        return false;
    }

    const uint32_t type_size      = (uint32_t) ggml_type_size(src0->type);
    const uint32_t total_dst_rows = (uint32_t) (dst->ne[1] * dst->ne[2] * dst->ne[3]);
    const uint32_t max_hvx        = (std::max)(1u, total_dst_rows);
    const uint32_t n_hvx          = (std::min)(htp_session_n_hvx(sess), max_hvx);

    struct htp_pad_vtcm_layout layout;
    htp_pad_vtcm_layout_build(&layout, (uint32_t) src0->ne[0] * type_size, (uint32_t) dst->ne[0] * type_size, n_hvx);

    const bool use_dma = (src0->nb[0] == type_size) && (src0->ne[0] >= 512) &&
                         (htp_session_vtcm_size(sess) >= layout.total_bytes);

    kparams->n_hvx      = n_hvx;
    kparams->total_rows = total_dst_rows;
    kparams->use_dma    = use_dma ? 1 : 0;
    kparams->elem_size  = type_size;
    kparams->vtcm_size  = use_dma ? (uint32_t) layout.total_bytes : 0;

    if (circular && use_dma) {
        kparams->kernel_type = HTP_PAD_KERNEL_HVX_CIRCULAR_DMA;
    } else if (circular) {
        kparams->kernel_type = HTP_PAD_KERNEL_HVX_CIRCULAR;
    } else if (use_dma) {
        kparams->kernel_type = HTP_PAD_KERNEL_HVX_DMA;
    } else {
        kparams->kernel_type = HTP_PAD_KERNEL_HVX;
    }

    kparams->div_ne1     = init_fastdiv_values((uint32_t) dst->ne[1]);
    kparams->div_ne1_ne2 = init_fastdiv_values((uint32_t) (dst->ne[1] * dst->ne[2]));
    kparams->div_ne01    = init_fastdiv_values((uint32_t) src0->ne[1]);
    kparams->div_ne02    = init_fastdiv_values((uint32_t) src0->ne[2]);
    kparams->div_ne03    = init_fastdiv_values((uint32_t) src0->ne[3]);

    return true;
}

// Implicit GEMM over sliding windows of fp16 input croutons (HMX activation:single), no im2col
static bool htp_kparams_conv2d_win(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    struct htp_conv2d_kernel_params * kp
) {
    if (htp_session_n_hmx(sess) == 0) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int32_t s0 = ggml_get_op_params_i32(dst, 0);
    const int32_t s1 = ggml_get_op_params_i32(dst, 1);
    const int32_t p0 = ggml_get_op_params_i32(dst, 2);
    const int32_t p1 = ggml_get_op_params_i32(dst, 3);
    const int32_t d0 = ggml_get_op_params_i32(dst, 4);
    const int32_t d1 = ggml_get_op_params_i32(dst, 5);

    const uint32_t KW   = src0->ne[0];
    const uint32_t KH   = src0->ne[1];
    const uint32_t Cin  = src0->ne[2];
    const uint32_t Cout = src0->ne[3];
    const uint32_t IW   = src1->ne[0];
    const uint32_t IH   = src1->ne[1];
    const uint32_t OW   = dst->ne[0];
    const uint32_t OH   = dst->ne[1];
    const uint32_t N    = dst->ne[3];
    const size_t   es   = ggml_type_size(src0->type);

    if (s0 != 1 || s1 != 1 || p0 < 0 || p1 < 0 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (dst->nb[1] < OW * sizeof(float) || (Cout > 1 && dst->nb[2] < OW * sizeof(float))) {
        return false;
    }

    const bool whcn = src1->nb[0] == sizeof(float) && src1->nb[1] >= IW * sizeof(float) && (Cin == 1 || src1->nb[2] >= IH * src1->nb[1]);
    const bool cwhn = !whcn && src1->nb[2] == sizeof(float) && src1->nb[0] == Cin * sizeof(float) && src1->nb[1] >= IW * src1->nb[0];
    if (!whcn && !cwhn) {
        return false;
    }

    const bool w_rows = src0->nb[0] == es && (KH == 1 || src0->nb[1] == KW * es) && (Cin == 1 || src0->nb[2] == KW * KH * es);
    const bool co_c   = (Cout == 1 || src0->nb[3] == es) && (Cin == 1 || src0->nb[2] >= (std::min)(Cout, 32u) * es);
    if (!w_rows && !co_c) {
        return false;
    }

    // short output rows: fold the kw taps into channels so the virtual row is OW wide and output rows are contiguous
    const bool fold = (whcn || (cwhn && d0 == 1)) && KW > 1 && KW * Cin <= 32 && OW < 64 && KW * KH <= 16 && Cout >= 16;

    const uint32_t T     = KW * KH;
    const uint32_t n_ch  = fold ? KW * Cin : Cin;
    const uint32_t n_cc  = (n_ch + 31) / 32;
    const uint32_t rem   = n_ch - (n_cc - 1) * 32;
    const uint32_t stop  = (rem + 7) / 8 * 8 - 1;
    const uint32_t SR    = fold ? OW : IW + 2 * p0;
    const uint32_t IHS   = IH + 2 * p1;
    const uint32_t n_wt  = fold ? KH : T;
    const uint32_t moff  = (KH - 1) * d1 * SR + (fold ? 0 : (KW - 1) * d0);
    const uint32_t halo  = moff / 32 + 1;
    const uint32_t n_rt  = (Cout + 31) / 32;
    const uint64_t n_q   = (uint64_t) (N * IHS - (IHS - OH) - 1) * SR + OW;
    const uint32_t nth   = kp->n_hvx;
    const size_t   tile  = 2048;

    if ((uint64_t) N * IHS * SR + moff + 64 >= (1ull << 31)) {
        return false;
    }
    const uint32_t n_tiles = (uint32_t) ((n_q + 31) / 32);

    // weight packing scratch
    uint32_t w_cs  = 0;
    size_t   wraw  = 0;
    size_t   wscr  = 0;
    if (w_rows) {
        const uint32_t kpw = es == 2 ? 64 : 32;
        for (uint32_t cs = 32; cs >= 2; cs /= 2) {
            w_cs = cs;
            wraw = (size_t) 32 * ((cs * T + kpw - 1) / kpw) * 128;
            if (3 * wraw + 64 * 128 <= 256 * 1024 || (fold && cs == 32)) {
                break;
            }
        }
        // enough packing units for all threads
        const uint32_t kpw2 = es == 2 ? 64 : 32;
        while (!fold && w_cs > 2 && n_rt * ((Cin + 31) / 32) * (32 / w_cs) < kp->n_hvx) {
            w_cs /= 2;
        }
        wraw = (std::min)(wraw, (size_t) 32 * ((w_cs * T + kpw2 - 1) / kpw2) * 128);
        wscr = 3 * wraw + 64 * 128 + 128;
    } else {
        w_cs = fold ? KW : (std::min)(T, 16u);
        while (!fold && w_cs > 1 && n_rt * ((Cin + 31) / 32) * ((T + w_cs - 1) / w_cs) < kp->n_hvx) {
            w_cs = (w_cs + 1) / 2;
        }
        wscr = 2 * (size_t) w_cs * 32 * 128;
    }

    uint32_t rt_block = n_rt;
    uint32_t ct       = (std::max)(4 * halo, (n_tiles + 3) / 4);
    ct = (std::min)((std::max)(ct, 8u), 512u);
    ct = (std::min)(ct, n_tiles);
    uint32_t seg_b = 8;
    // longer output rows make the output DMA more efficient
    uint32_t seg_t = (std::min)(32u, (std::max)(8u, (OW + 31) / 32));

    while (rt_block > 1 && (size_t) rt_block * n_wt * n_cc * tile > htp_session_vtcm_size(sess) / 2) {
        rt_block = (rt_block + 1) / 2;
    }

    size_t stage = 0, thr = 0, act = 0, out = 0, w_size = 0, total = 0;
    uint32_t n_bc = 0;
    while (true) {
        n_bc   = ct + halo;
        stage  = cwhn ? (size_t) seg_b * 32 * Cin * sizeof(float) + 256 : (size_t) n_ch * seg_b * 32 * sizeof(float);
        if (fold) {
            // raw input rows of the staged pixels with 128 bytes of read slack on both sides
            stage = (size_t) Cin * ((seg_b * 32 + OW - 1) / OW + 1) * IW * sizeof(float) + 256;
        }
        stage  = hex_round_up(stage, 128);
        thr    = hex_round_up((std::max)(2 * stage + (size_t) HTP_CONV2D_WIN_OBUF * 32 * seg_t * 32 * sizeof(float), wscr), tile);
        w_size = (size_t) rt_block * n_wt * n_cc * tile;
        act    = (size_t) n_cc * n_bc * tile;
        out    = (size_t) rt_block * ct * tile;
        struct htp_conv2d_vtcm_layout L;
        htp_conv2d_vtcm_layout_build(&L, rt_block, w_size, act, out, thr, nth);
        total  = L.total_bytes;
        if (total <= htp_session_vtcm_size(sess)) {
            break;
        }
        if (ct > 64) {
            ct /= 2;
        } else if (rt_block > 1) {
            rt_block = (rt_block + 1) / 2;
        } else if (seg_b > 1 || seg_t > 1) {
            seg_b = (std::max)(seg_b / 2, 1u);
            seg_t = (std::max)(seg_t / 2, 1u);
        } else if (ct > 1) {
            ct /= 2;
        } else {
            return false;
        }
    }

    uint32_t n_hvx = nth;
    // Keep the fold schedule, where output traffic can dominate input packing.
    if (!fold && rt_block < n_rt && ct > 0 && nth > 0) {
        const uint32_t old_rt  = rt_block;
        const uint32_t ct_max  = (std::min)((std::min)((std::max)(4 * halo, (n_tiles + 3) / 4), 512u), n_tiles);
        const size_t   budget  = htp_session_vtcm_size(sess);
        // Approximate chunk overhead in input crouton work units.
        const size_t   c_chunk = 8;
        const uint32_t tail    = n_tiles % ct;
        const size_t   work =
            (size_t) (n_tiles / ct) * ((ct + halo + nth - 1) / nth) + (tail ? (tail + halo + nth - 1) / nth : 0);
        size_t best_cost =
            (size_t) ((n_rt + rt_block - 1) / rt_block) * (n_cc * work + c_chunk * (n_tiles / ct + (tail != 0)));
        bool found = false;

        // Keep output DMA segments. Try larger kernel blocks to avoid rebuilding input croutons.
        for (uint32_t rb = n_rt; rb > old_rt && !found; rb = (rb + 1) / 2) {
            for (uint32_t nt = nth; nt > 0; nt /= 2) {
                for (uint32_t sb = 8; sb > 0; sb /= 2) {
                    const size_t input_stage = hex_round_up(cwhn ? (size_t) sb * 32 * Cin * sizeof(float) + 256 : (size_t) n_ch * sb * 32 * sizeof(float), 128);
                    const size_t scratch = hex_round_up(
                        (std::max)(2 * input_stage + (size_t) HTP_CONV2D_WIN_OBUF * 32 * seg_t * 32 * sizeof(float),
                                   wscr),
                        tile);
                    if (n_cc == 0 || n_wt > budget / tile / n_cc / rb || halo > budget / tile / n_cc ||
                        scratch > budget / nt) {
                        continue;
                    }
                    const size_t weights = (size_t) rb * n_wt * n_cc * tile;
                    htp_conv2d_vtcm_layout fixed;
                    htp_conv2d_vtcm_layout_build(&fixed, rb, weights, (size_t) n_cc * halo * tile, 0, scratch, nt);
                    if (fixed.total_bytes >= budget) {
                        continue;
                    }
                    const size_t   per_ct        = 2 * ((size_t) n_cc + rb) * tile;
                    const uint32_t cap           = (uint32_t) (std::min)((size_t) ct_max, (budget - fixed.total_bytes) / per_ct);
                    const uint32_t aligned       = (cap + halo) / nt * nt;
                    const uint32_t candidates[2] = { cap, aligned > halo ? aligned - halo : 0 };
                    for (uint32_t i = 0; i < 2; i++) {
                        const uint32_t candidate = candidates[i];
                        if (candidate == 0 || (i > 0 && candidate == cap)) {
                            continue;
                        }
                        if (hex_round_up((size_t) T * sizeof(uint32_t), 128) + 2 * hex_round_up((size_t) candidate, 128) > HTP_DDR_SPAD_SIZE) {
                            continue;
                        }
                        const uint32_t rem        = n_tiles % candidate;
                        const size_t   input_work = (size_t) (n_tiles / candidate) * ((candidate + halo + nt - 1) / nt) + (rem ? (rem + halo + nt - 1) / nt : 0);
                        const size_t   chunks     = n_tiles / candidate + (rem != 0);
                        const size_t   cost       = (size_t) ((n_rt + rb - 1) / rb) * (n_cc * input_work + c_chunk * chunks);
                        if (cost < best_cost) {
                            const size_t input  = (size_t) n_cc * (candidate + halo) * tile;
                            const size_t output = (size_t) rb * candidate * tile;
                            htp_conv2d_vtcm_layout L;
                            htp_conv2d_vtcm_layout_build(&L, rb, weights, input, output, scratch, nt);
                            if (L.total_bytes > budget) {
                                continue;
                            }
                            found     = true;
                            best_cost = cost;
                            rt_block  = rb;
                            ct        = candidate;
                            seg_b     = sb;
                            n_hvx     = nt;
                            stage     = input_stage;
                            thr       = scratch;
                            act       = input;
                            out       = output;
                            w_size    = weights;
                            total     = L.total_bytes;
                            n_bc      = candidate + halo;
                        }
                    }
                }
            }
        }
    }

    if (hex_round_up((size_t) T * sizeof(uint32_t), 128) + 2 * hex_round_up((size_t) ct, 128) > HTP_DDR_SPAD_SIZE) {
        return false;
    }

    const uint32_t TG   = w_cs;
    const uint32_t CS   = w_cs;
    const uint32_t n_tg = (T + TG - 1) / TG;
    const uint32_t n_cs = (32 + CS - 1) / CS;

    kp->kernel_type        = (uint8_t) HTP_CONV2D_KERNEL_HMX_WINDOW;
    kp->n_hvx              = (uint8_t) n_hvx;
    kp->cwhn               = cwhn ? 1 : 0;
    kp->w_kmajor           = !w_rows ? 1 : 0;
    kp->n_row_tiles        = n_rt;
    kp->ct_chunk           = ct;
    kp->rt_block           = rt_block;
    kp->stage_size         = stage;
    kp->thr_size           = thr;
    kp->vtcm_size          = total;
    kp->window.fold        = fold;
    kp->window.n_cc        = n_cc;
    kp->window.act_rt_last = 0x780 | 0x2 | (stop << 2);
    kp->window.sr          = SR;
    kp->window.ihs         = IHS;
    kp->window.max_off     = moff;
    kp->window.n_bc        = n_bc;
    kp->window.seg_b       = seg_b;
    kp->window.seg_t       = seg_t;
    kp->window.w_cs        = w_cs;
    kp->window.div_sr      = init_fastdiv_values(SR);
    kp->window.div_ihs     = init_fastdiv_values(IHS);
    kp->window.div_kw      = init_fastdiv_values(KW);
    kp->window.div_tg      = init_fastdiv_values(n_tg);
    kp->window.div_cc      = init_fastdiv_values(n_cc);
    kp->window.div_cs      = init_fastdiv_values(n_cs);
    return true;
}

struct htp_conv_norm_geom {
    uint32_t KW, KH, Cin, Cout;
    uint32_t OW, OH, N;
    int32_t  s0, d0;
    size_t   es;
    bool     is3d;
};

static bool htp_conv_normalize_geom(const struct ggml_tensor * dst, struct htp_conv_norm_geom * g) {
    const struct ggml_tensor * src0 = dst->src[0];
    const bool is3d = dst->op == GGML_OP_CONV_3D;
    const int32_t s0 = ggml_get_op_params_i32(dst, 0);
    const int32_t d0 = ggml_get_op_params_i32(dst, is3d ? 6 : 4);

    const int64_t kh_w  = is3d ? src0->ne[2] * src0->ne[1] : src0->ne[1];
    const int64_t cin_w = is3d ? ggml_get_op_params_i32(dst, 9) : src0->ne[2];
    const int64_t oh_w  = is3d ? dst->ne[2] * dst->ne[1] : dst->ne[1];
    const int64_t n_w   = is3d ? ggml_get_op_params_i32(dst, 10) : dst->ne[3];
    const int64_t k_w   = src0->ne[0] * kh_w * cin_w;
    const int64_t ct_w  = n_w * oh_w * ((dst->ne[0] + 31) / 32);

    if (kh_w < 1 || kh_w > 255 || k_w < 1 || k_w > (1 << 24) || ct_w < 1 || ct_w > UINT32_MAX) {
        return false;
    }
    if (s0 <= 0 || d0 <= 0 || dst->nb[0] != sizeof(float)) {
        return false;
    }

    *g = {
        /* .KW   = */ (uint32_t) src0->ne[0],
        /* .KH   = */ (uint32_t) kh_w,
        /* .Cin  = */ (uint32_t) cin_w,
        /* .Cout = */ (uint32_t) (is3d ? ggml_get_op_params_i32(dst, 11) : src0->ne[3]),
        /* .OW   = */ (uint32_t) dst->ne[0],
        /* .OH   = */ (uint32_t) oh_w,
        /* .N    = */ (uint32_t) n_w,
        /* .s0   = */ s0,
        /* .d0   = */ d0,
        /* .es   = */ ggml_type_size(src0->type),
        /* .is3d = */ is3d,
    };
    return true;
}

// Tiled implicit GEMM, MMA on HMX if available, else HVX
static bool htp_kparams_conv2d_tiled(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    struct htp_conv2d_kernel_params * kp
) {
    if (htp_session_n_hmx(sess) == 0) {
        return false;
    }

    struct htp_conv_norm_geom g;
    if (!htp_conv_normalize_geom(dst, &g)) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    // kernel k order must match the staged input: (cin, kh, kw) for WHCN input, (kh, kw, cin) for CWHN input.
    // Kernel is either k-contiguous rows per cout (WHCN only) or cout-contiguous with a uniform k stride.
    const bool   whcn   = g.is3d || src1->nb[0] == sizeof(float);
    const bool   cwhn   = !whcn && src1->nb[2] == sizeof(float) && src1->nb[0] == g.Cin * sizeof(float);
    const bool   co_c   = g.Cout == 1 || src0->nb[3] == g.es;
    const bool   w_rows = g.is3d || (whcn && src0->nb[0] == g.es && (g.KH == 1 || src0->nb[1] == g.KW * g.es) && (g.Cin == 1 || src0->nb[2] == g.KW * g.KH * g.es));
    const size_t ks     = whcn ? src0->nb[0] : src0->nb[2];
    bool         kmajor = false;
    if (whcn) {
        kmajor = co_c && ks >= g.Cout * g.es && (g.KH == 1 || src0->nb[1] == g.KW * ks) && (g.Cin == 1 || src0->nb[2] == g.KW * g.KH * ks);
    } else if (cwhn) {
        kmajor = co_c && ks >= g.Cout * g.es && src0->nb[0] == g.Cin * ks && (g.KH == 1 || src0->nb[1] == g.KW * g.Cin * ks);
    }
    if (!w_rows && !kmajor) {
        return false;
    }
    kmajor = kmajor && !w_rows;

    const uint32_t K     = g.KW * g.KH * g.Cin;
    const uint32_t kg    = !cwhn ? K : g.d0 == 1 ? g.KW * g.Cin : g.Cin;
    const uint32_t n_grp = K / kg;
    const uint32_t kg_p  = hex_round_up(kg, 32);
    const uint32_t k_pad = hex_round_up(n_grp * kg_p, 64);
    const uint32_t n_kt  = k_pad / 32;
    const uint32_t n_rt  = (g.Cout + 31) / 32;
    const uint32_t n_owt = (g.OW + 31) / 32;
    const uint32_t n_ct  = g.N * g.OH * n_owt;
    const uint32_t wk    = (std::min)(k_pad, 512u);
    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const size_t   tile  = 2048;

    uint32_t rt_block = n_rt;
    uint32_t ct       = 0;
    uint32_t seg      = 0;
    uint32_t nth      = 0;
    uint32_t n_stage  = 1;
    uint32_t sr       = 0;
    size_t       stage     = 0, thr_size = 0;
    size_t       best_cost = SIZE_MAX;
    const size_t wpack     = kmajor ? 2 * (size_t) wk * 64 * sizeof(float) + 96 * 128 : 2 * (size_t) 32 * wk * (sizeof(float) + sizeof(uint16_t));
    const size_t budget    = htp_session_vtcm_size(sess);
    // Approximate chunk overhead in patch K-tile work units.
    const size_t c_chunk   = 8;

    // Keep the kernel resident to avoid regenerating the input for each rt block.
    // Balance patch work per thread and chunk overhead before reducing rt.
    for (uint32_t rb = n_rt; rb > 0 && ct == 0; rb = rb > 1 ? (rb + 1) / 2 : 0) {
        for (uint32_t nt = max_hvx; nt > 0; nt /= 2) {
            for (uint32_t sg = (std::min)(8u, n_owt); sg > 0; --sg) {
                // Keep the unused final stride lane for full-vector loads during packing.
                const uint64_t wb = (uint64_t) 32 * sg * g.s0 + (uint64_t) (g.KW - 1) * g.d0;
                if (wb > budget / sizeof(float) || wb > INT32_MAX) {
                    continue;
                }
                const uint64_t width = cwhn ? wb * g.Cin : wb;
                if (width > budget / sizeof(float) || width > UINT32_MAX - 63) {
                    continue;
                }
                const uint32_t row  = hex_round_up((uint32_t) width, cwhn ? 64 : 32);
                const uint64_t rows = cwhn ? g.KH : (uint64_t) g.Cin * g.KH;
                if (rows > budget / ((uint64_t) row * sizeof(float))) {
                    continue;
                }
                const size_t input_stage  = cwhn ? (size_t) g.KH * row * sizeof(float) : (size_t) g.Cin * g.KH * row * sizeof(float);
                const size_t output_stage = 2 * 32 * (size_t) sg * 32 * sizeof(float);
                const size_t transpose    = cwhn ? input_stage / 2 + 256 + 64 * 128 : 0;
                const size_t scratch      = hex_round_up((std::max)(input_stage + output_stage + transpose, wpack), tile);
                htp_conv2d_vtcm_layout fixed;
                htp_conv2d_vtcm_layout_build(&fixed, rb, (size_t) rb * n_kt * tile, 0, 0, scratch, nt);
                if (fixed.total_bytes >= budget) {
                    continue;
                }

                // Each spatial tile adds two activation tiles and two output tiles per rt.
                const size_t   per_ct        = 2 * ((size_t) n_kt + rb) * tile;
                const uint32_t nc            = (uint32_t) (std::min)((size_t) (std::min)(n_ct, 64u), (budget - fixed.total_bytes) / per_ct);
                const uint32_t candidates[2] = { nc, nc / nt * nt };
                for (uint32_t i = 0; i < 2; i++) {
                    const uint32_t candidate = candidates[i];
                    if (candidate == 0 || (i > 0 && candidate == candidates[0])) {
                        continue;
                    }
                    const uint32_t per_hvx = (candidate + nt - 1) / nt;
                    if (sg > per_hvx) {
                        continue;
                    }
                    const size_t work   = (size_t) (n_ct / candidate) * per_hvx + (n_ct % candidate + nt - 1) / nt;
                    const size_t chunks = n_ct / candidate + (n_ct % candidate != 0);
                    const size_t cost   = work * n_kt + c_chunk * chunks;
                    if (cost < best_cost) {
                        best_cost = cost;
                        rt_block  = rb;
                        ct        = candidate;
                        seg       = sg;
                        nth       = nt;
                        sr        = row;
                        stage     = input_stage;
                        thr_size  = scratch;
                    }
                }
            }
        }
    }
    if (ct == 0) {
        return false;
    }

    const size_t w_size   = (size_t) rt_block * n_kt * tile;
    const size_t act_size = (size_t) ct * n_kt * tile;
    const size_t out_size = (size_t) rt_block * ct * tile;
    const size_t ostage   = 2 * 32 * (size_t) seg * 32 * sizeof(float);
    const size_t prow     = cwhn ? stage / 2 + 256 + 64 * 128 : 0;
    struct htp_conv2d_vtcm_layout L;
    htp_conv2d_vtcm_layout_build(&L, rt_block, w_size, act_size, out_size, thr_size, nth);
    size_t total = L.total_bytes;

    // Second stage buffer: DMA of the next segment overlaps HVX pack of this one.
    // Skip large stages. They already fill VTCM, and the extra DMA slows HMX.
    {
        const size_t thr2 = hex_round_up((std::max)(2 * stage + ostage + prow, wpack), tile);
        struct htp_conv2d_vtcm_layout L2;
        htp_conv2d_vtcm_layout_build(&L2, rt_block, w_size, act_size, out_size, thr2, nth);
        if (stage <= 128 * 1024 && 2 * g.KH <= 255 && L2.total_bytes <= htp_session_vtcm_size(sess)) {
            n_stage  = 2;
            thr_size = thr2;
            total    = L2.total_bytes;
        }
    }

    kp->kernel_type        = (uint8_t) HTP_CONV2D_KERNEL_HMX_TILED;
    kp->n_hvx              = (uint8_t) nth;
    kp->cwhn               = cwhn ? 1 : 0;
    kp->w_kmajor           = kmajor ? 1 : 0;
    kp->n_row_tiles        = n_rt;
    kp->ct_chunk           = ct;
    kp->rt_block           = rt_block;
    kp->stage_size         = stage;
    kp->thr_size           = thr_size;
    kp->vtcm_size          = total;
    kp->tiled.w_kstride    = ks;
    kp->tiled.k_size       = K;
    kp->tiled.k_group      = kg;
    kp->tiled.k_group_pad  = kg_p;
    kp->tiled.n_groups     = n_grp;
    kp->tiled.n_k_tiles    = n_kt;
    kp->tiled.n_ow_tiles   = n_owt;
    kp->tiled.seg_tiles    = seg;
    kp->tiled.stage_row    = sr;
    kp->tiled.n_stage      = n_stage;
    kp->tiled.wk_chunk     = wk;
    kp->tiled.div_ow_tiles = init_fastdiv_values(n_owt);
    kp->tiled.div_oh       = init_fastdiv_values(g.OH);
    kp->tiled.div_khr      = init_fastdiv_values(src0->ne[1]);
    kp->tiled.div_ohr      = init_fastdiv_values(dst->ne[1]);
    return true;
}

static bool htp_kparams_solve_conv2d_unchecked(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    struct htp_conv2d_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const uint32_t total_rows = (uint32_t) (dst->ne[1] * dst->ne[2] * dst->ne[3]);
    kparams->total_rows = total_rows;
    kparams->n_hvx      = total_rows == 0 ? 1 : (std::min)((uint32_t) htp_session_n_hvx(sess), total_rows);

    if (htp_kparams_conv2d_win(sess, dst, kparams)) {
        return true;
    }

    return htp_kparams_conv2d_tiled(sess, dst, kparams);
}

bool htp_kparams_solve_conv2d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_conv2d_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (src0->ne[2] != src1->ne[2]) {
        return false;
    }

    const int32_t s0 = ggml_get_op_params_i32(op, 0);
    const int32_t s1 = ggml_get_op_params_i32(op, 1);
    const int32_t p0 = ggml_get_op_params_i32(op, 2);
    const int32_t p1 = ggml_get_op_params_i32(op, 3);
    const int32_t d0 = ggml_get_op_params_i32(op, 4);
    const int32_t d1 = ggml_get_op_params_i32(op, 5);

    if (s0 <= 0 || s1 <= 0 || d0 <= 0 || d1 <= 0) {
        return false;
    }

    const int64_t ow = (src1->ne[0] + 2 * p0 - d0 * (src0->ne[0] - 1) - 1) / s0 + 1;
    const int64_t oh = (src1->ne[1] + 2 * p1 - d1 * (src0->ne[1] - 1) - 1) / s1 + 1;
    if (ow != dst->ne[0] || oh != dst->ne[1] || src0->ne[3] != dst->ne[2] || src1->ne[3] != dst->ne[3]) {
        return false;
    }

    return htp_kparams_solve_conv2d_unchecked(sess, op, kparams);
}

bool htp_kparams_solve_conv2d_dw(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_conv2d_dw_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (src0->ne[2] != 1 || src0->ne[3] != src1->ne[2]) {
        return false;
    }

    if (src0->ne[0] * src0->ne[1] > 64) {
        return false;
    }

    const int32_t s0 = ggml_get_op_params_i32(op, 0);
    const int32_t s1 = ggml_get_op_params_i32(op, 1);
    const int32_t p0 = ggml_get_op_params_i32(op, 2);
    const int32_t p1 = ggml_get_op_params_i32(op, 3);
    const int32_t d0 = ggml_get_op_params_i32(op, 4);
    const int32_t d1 = ggml_get_op_params_i32(op, 5);

    if (s0 <= 0 || s1 <= 0 || d0 <= 0 || d1 <= 0) {
        return false;
    }

    const int64_t ow = (src1->ne[0] + 2 * p0 - d0 * (src0->ne[0] - 1) - 1) / s0 + 1;
    const int64_t oh = (src1->ne[1] + 2 * p1 - d1 * (src0->ne[1] - 1) - 1) / s1 + 1;
    if (ow != dst->ne[0] || oh != dst->ne[1] || dst->ne[2] != src1->ne[2] || dst->ne[3] != src1->ne[3]) {
        return false;
    }

    const bool cwhn = ggml_is_contiguous_channels(src1);
    if (!cwhn && !ggml_is_contiguous(src1)) {
        return false;
    }

    if (!cwhn && (d0 != 1 || (s0 != 1 && s0 != 2))) {
        return false;
    }

    const uint32_t c  = (uint32_t) src1->ne[2];
    const uint32_t n  = (uint32_t) src1->ne[3];
    const uint32_t w  = (uint32_t) src1->ne[0];
    const uint32_t h  = (uint32_t) src1->ne[1];
    const uint32_t kw = (uint32_t) src0->ne[0];
    const uint32_t kh = (uint32_t) src0->ne[1];
    const uint32_t ow_u = (uint32_t) ow;
    const uint32_t oh_u = (uint32_t) oh;

    const uint32_t row_src_bytes = cwhn
        ? (w * c * (uint32_t) sizeof(float))
        : (w * (uint32_t) sizeof(float));
    const uint32_t row_dst_bytes = cwhn
        ? (ow_u * c * (uint32_t) sizeof(float))
        : (ow_u * (uint32_t) sizeof(float));

    uint8_t kernel_type = HTP_CONV2D_DW_KERNEL_UNSUPPORTED;
    if (cwhn) {
        kernel_type = HTP_CONV2D_DW_KERNEL_CWHN;
    } else if ((w & 31) == 0 && kw == 3 && kh == 3 && p0 == 1 && p1 == 1 && d0 == 1 && d1 == 1 && s0 == 1 && s1 == 1) {
        kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S1_K3X3;
    } else if ((w & 31) == 0 && kw == 3 && kh == 3 && p0 == 1 && p1 == 1 && d0 == 1 && d1 == 1 && s0 == 2 && s1 == 2) {
        if (w == 32 && ow_u == 16) {
            kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S2_K3X3_W32;
        } else if (w == 64 && ow_u == 32) {
            kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S2_K3X3_W64;
        } else {
            kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S2_K3X3;
        }
    } else if (s0 == 1) {
        kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S1;
    } else {
        kernel_type = HTP_CONV2D_DW_KERNEL_WHCN_S2;
    }

    const bool     fast_k3x3      = kernel_type >= HTP_CONV2D_DW_KERNEL_WHCN_S1_K3X3;
    const uint32_t pad_rows       = fast_k3x3 ? 4 : 0;
    const uint32_t pad_top_stride = fast_k3x3 ? w : 0;

    const size_t vtcm_budget = (sess && htp_session_vtcm_size(sess) > 0) ? htp_session_vtcm_size(sess) : 0;
    if (vtcm_budget == 0) {
        return false;
    }

    const uint32_t w_size = (uint32_t) (kw * kh * c * ggml_type_size(src0->type));

    uint32_t max_hvx_sess = (uint32_t) htp_session_n_hvx(sess);
    uint32_t oh_chunk = oh_u;

    uint32_t n_hvx = max_hvx_sess;
    struct htp_conv2d_dw_vtcm_layout layout;

    while (true) {
        const uint32_t max_ih_chunk = (std::min)(h, (oh_chunk - 1) * (uint32_t) s1 + (kh - 1) * (uint32_t) d1 + 1);
        const uint32_t max_src_bytes = (max_ih_chunk + pad_rows) * row_src_bytes + 128;
        const uint32_t max_dst_bytes = oh_chunk * row_dst_bytes + 128;

        htp_conv2d_dw_vtcm_layout_build(&layout, max_src_bytes, max_dst_bytes, w_size, n_hvx);

        if (layout.total_bytes <= vtcm_budget && layout.total_bytes > 0) {
            break;
        }

        if (oh_chunk > 1) {
            oh_chunk = (oh_chunk + 1) / 2;
        } else if (n_hvx > 1) {
            n_hvx--;
        } else {
            return false;
        }
    }

    const uint32_t n_chunks = (oh_u + oh_chunk - 1) / oh_chunk;
    const uint32_t total_tasks = cwhn ? (n * n_chunks) : (c * n * n_chunks);
    n_hvx = (std::min)(n_hvx, total_tasks);
    if (n_hvx == 0) {
        n_hvx = 1;
    }

    const uint32_t max_ih_chunk = (std::min)(h, (oh_chunk - 1) * (uint32_t) s1 + (kh - 1) * (uint32_t) d1 + 1);
    const uint32_t max_src_bytes = (max_ih_chunk + pad_rows) * row_src_bytes + 128;
    const uint32_t max_dst_bytes = oh_chunk * row_dst_bytes + 128;
    htp_conv2d_dw_vtcm_layout_build(&layout, max_src_bytes, max_dst_bytes, w_size, n_hvx);

    kparams->kernel_type    = kernel_type;
    kparams->n_hvx          = (uint8_t) n_hvx;
    kparams->cwhn           = cwhn ? 1 : 0;
    kparams->is_f16         = (src0->type == GGML_TYPE_F16) ? 1 : 0;
    kparams->total_tasks    = total_tasks;
    kparams->vtcm_size      = (uint32_t) layout.total_bytes;
    kparams->w              = w;
    kparams->h              = h;
    kparams->c              = c;
    kparams->n              = n;
    kparams->kw             = kw;
    kparams->kh             = kh;
    kparams->ow             = ow_u;
    kparams->oh             = oh_u;
    kparams->s0             = s0;
    kparams->s1             = s1;
    kparams->p0             = p0;
    kparams->p1             = p1;
    kparams->d0             = d0;
    kparams->d1             = d1;
    kparams->oh_chunk       = oh_chunk;
    kparams->n_chunks       = n_chunks;
    kparams->row_src_bytes  = row_src_bytes;
    kparams->row_dst_bytes  = row_dst_bytes;
    kparams->pad_top_stride = pad_top_stride;
    kparams->div_c          = init_fastdiv_values(c);
    kparams->div_n_chunks   = init_fastdiv_values(n_chunks > 0 ? n_chunks : 1);

    return true;
}

bool htp_kparams_solve_conv3d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_conv2d_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int32_t IC = ggml_get_op_params_i32(op, 9);
    const int32_t N  = ggml_get_op_params_i32(op, 10);
    const int32_t OC = ggml_get_op_params_i32(op, 11);
    if (IC <= 0 || N <= 0 || OC <= 0 || src0->ne[3] != (int64_t) IC * OC || src1->ne[3] != (int64_t) IC * N ||
        dst->ne[3] != (int64_t) OC * N) {
        return false;
    }

    for (int i = 0; i < 3; i++) {
        const int32_t s = ggml_get_op_params_i32(op, i);
        const int32_t p = ggml_get_op_params_i32(op, 3 + i);
        const int32_t d = ggml_get_op_params_i32(op, 6 + i);
        if (s <= 0 || d <= 0 || p < 0 || src0->ne[i] <= 0) {
            return false;
        }
        const int64_t o = (src1->ne[i] + 2 * p - d * (src0->ne[i] - 1) - 1) / s + 1;
        if (o != dst->ne[i]) {
            return false;
        }
    }

    const size_t es     = ggml_type_size(src0->type);
    const bool   w_rows = src0->nb[0] == es && src0->nb[1] == src0->ne[0] * es && src0->nb[2] == src0->ne[1] * src0->nb[1] &&
                          ((int64_t) IC * OC == 1 || src0->nb[3] == src0->ne[2] * src0->nb[2]);
    if (!w_rows || src1->nb[0] != sizeof(float) || dst->nb[2] != dst->ne[1] * dst->nb[1]) {
        return false;
    }

    const int64_t total_rows = dst->ne[1] * dst->ne[2] * dst->ne[3];
    if (total_rows > UINT32_MAX) {
        return false;
    }
    kparams->total_rows = (uint32_t) total_rows;
    kparams->n_hvx      = total_rows == 0 ? 1 : (std::min)((uint32_t) htp_session_n_hvx(sess), (uint32_t) total_rows);

    return htp_kparams_conv2d_tiled(sess, op, kparams);
}
