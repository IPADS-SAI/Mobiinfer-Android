#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

// ROPE_APPLY: dst[row, i] rotates src0 row-wise by a per-token table of 2x2
// matrices (see ggml_rope_apply()). ggml-common.h, htp-* and hex-* headers must
// be included by exactly one TU on the DSP side, so they are pulled in here
// rather than in the header.

#include <HAP_farf.h>

#include <string.h>

#include "dma-queue.h"
#include "hex-fastdiv.h"
#include "hex-profile.h"
#include "hvx-utils.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "rope-apply-ops.h"
#include "work-queue.h"

struct htp_rope_apply_context {
    struct htp_ops_context * octx;
    const struct htp_rope_apply_kernel_params * kparams;

    dma_addr_t data_src0;
    dma_addr_t data_pe;
    dma_addr_t data_dst;

    uint32_t tok_start;
    uint32_t n_tok;
    uint32_t n_tok_per_thread;

    uint8_t * vtcm_src;
    uint8_t * vtcm_dst;
    size_t    vtcm_half;

};

// One row: half_dim independent 2x2 rotations. Both the interleaved and the
// split layout read the same (cos, sin) pair from pe[token, j].
// One row: half_dim independent 2x2 rotations.
//   matrix = pe_row + j*pe_mat_stride
//   c  = matrix + 0*nb1   (cos)      s  = matrix + 1*nb1 (sin)
//   c1 = matrix + 1*nb1 + 1*nb0      neg_s = matrix + 1*nb0   (interleaved only)
// pe is a [2, 2, half_dim, ne2] view, so nb1 is NOT contiguous with nb0.
#if defined(__GNUC__) || defined(__clang__)
#define ROPE_NOINLINE __attribute__((noinline))
#else
#define ROPE_NOINLINE
#endif

static ROPE_NOINLINE void rope_copy_f16_f32_uu(uint8_t * dst, const uint8_t * src, uint32_t n) {
    hvx_copy_f16_f32_uu(dst, src, n);
}

static void rope_apply_row_f32(const float * restrict src,
                               const uint8_t * restrict pe_row,
                               float * restrict dst,
                               uint32_t half_dim,
                               uint32_t pe_mat_stride,
                               uint32_t pe_nb0,
                               uint32_t pe_nb1,
                               uint32_t interleaved) {
    if (interleaved) {
        for (uint32_t j = 0; j < half_dim; j++) {
            const uint8_t * m = pe_row + j * pe_mat_stride;
            const float c     = *(const float *) (m);
            const float neg_s = *(const float *) (m + pe_nb0);
            const float s     = *(const float *) (m + pe_nb1);
            const float c1    = *(const float *) (m + pe_nb1 + pe_nb0);
            const float a     = src[2 * j + 0];
            const float b     = src[2 * j + 1];
            dst[2 * j + 0]    = a * c + b * neg_s;
            dst[2 * j + 1]    = a * s + b * c1;
        }
    } else {
        for (uint32_t j = 0; j < half_dim; j++) {
            const uint8_t * m = pe_row + j * pe_mat_stride;
            const float c     = *(const float *) (m);
            const float s     = *(const float *) (m + pe_nb1);
            const float a     = src[j];
            const float b     = src[j + half_dim];
            dst[j]            = a * c - b * s;
            dst[j + half_dim] = a * s + b * c;
        }
    }
}


// Pack the 4 components (m00, m01, m10, m11) of each 2x2 rotation matrix once
// per token into 128B-aligned VTCM arrays so every head reuses VTCM instead of
// re-reading pe from DDR. When pe has the standard contiguous [2, 2, half_dim]
// layout, deinterleave 32 matrices (4 HVX vectors) at a time with two vdeal
// stages; otherwise fall back to scalar gathers for arbitrary strides.
static ROPE_NOINLINE void rope_pack_mat2x2(const uint8_t * restrict pe_row,
                             uint32_t half_dim,
                             uint32_t pe_mat_stride,
                             uint32_t pe_nb0,
                             uint32_t pe_nb1,
                             float * restrict c0v,
                             float * restrict nsv,
                             float * restrict sv,
                             float * restrict c1v) {
    uint32_t j = 0;
    const uint32_t epv = 128u / sizeof(float);
    if (pe_nb0 == sizeof(float) &&
        pe_nb1 == 2u * sizeof(float) &&
        pe_mat_stride == 4u * sizeof(float)) {
        const float * restrict p = (const float *) pe_row;
        for (; j + epv <= half_dim; j += epv) {
            const HVX_Vector v0 = hvx_vmemu(p + 4u * j + 0u * epv);
            const HVX_Vector v1 = hvx_vmemu(p + 4u * j + 1u * epv);
            const HVX_Vector v2 = hvx_vmemu(p + 4u * j + 2u * epv);
            const HVX_Vector v3 = hvx_vmemu(p + 4u * j + 3u * epv);

            const HVX_VectorPair p01  = Q6_W_vdeal_VVR(v1, v0, -4);
            const HVX_VectorPair p23  = Q6_W_vdeal_VVR(v3, v2, -4);
            const HVX_VectorPair even = Q6_W_vdeal_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -4);
            const HVX_VectorPair odd  = Q6_W_vdeal_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -4);

            hvx_vmem(c0v + j) = Q6_V_lo_W(even);
            hvx_vmem(sv  + j) = Q6_V_hi_W(even);
            hvx_vmem(nsv + j) = Q6_V_lo_W(odd);
            hvx_vmem(c1v + j) = Q6_V_hi_W(odd);
        }
    }
    for (; j < half_dim; j++) {
        const uint8_t * m = pe_row + (size_t) j * pe_mat_stride;
        c0v[j] = *(const float *) (m);
        nsv[j] = *(const float *) (m + pe_nb0);
        sv[j]  = *(const float *) (m + pe_nb1);
        c1v[j] = *(const float *) (m + pe_nb1 + pe_nb0);
    }
}

// Vectorised interleaved path: pairs (src[2*j], src[2*j+1]) are deinterleaved
// via Q6_W_vdeal_VVR(v1, v0, -4), rotated using the pre-packed VTCM 2x2 table,
// and re-interleaved via Q6_W_vshuff_VVR(o1, o0, -4). Preserves full general
// 2x2 matrix semantics (m00, m01, m10, m11) and exact IEEE-754 rounding.
static ROPE_NOINLINE void rope_apply_row_interleaved_f32_hvx(const float * restrict src,
                                               float * restrict dst,
                                               uint32_t half_dim,
                                               const float * restrict c0v,
                                               const float * restrict nsv,
                                               const float * restrict sv,
                                               const float * restrict c1v) {
    const uint32_t epv = 128u / sizeof(float);
    uint32_t j = 0;
    for (; j + epv <= half_dim; j += epv) {
        const HVX_Vector v0     = hvx_vmemu(src + 2u * j);
        const HVX_Vector v1     = hvx_vmemu(src + 2u * j + epv);
        const HVX_VectorPair ab = Q6_W_vdeal_VVR(v1, v0, -4);
        const HVX_Vector va     = Q6_V_lo_W(ab);
        const HVX_Vector vb     = Q6_V_hi_W(ab);

        const HVX_Vector vc0 = hvx_vmemu(c0v + j);
        const HVX_Vector vns = hvx_vmemu(nsv + j);
        const HVX_Vector o0  = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(va, vc0),
                                                   hvx_vec_mul_f32_f32(vb, vns));

        const HVX_Vector vs  = hvx_vmemu(sv  + j);
        const HVX_Vector vc1 = hvx_vmemu(c1v + j);
        const HVX_Vector o1  = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(va, vs),
                                                   hvx_vec_mul_f32_f32(vb, vc1));

        const HVX_VectorPair out = Q6_W_vshuff_VVR(o1, o0, -4);
        hvx_vmemu(dst + 2u * j)       = Q6_V_lo_W(out);
        hvx_vmemu(dst + 2u * j + epv) = Q6_V_hi_W(out);
    }
    for (; j < half_dim; j++) {
        const float a = src[2u * j + 0u];
        const float b = src[2u * j + 1u];
        dst[2u * j + 0u] = a * c0v[j] + b * nsv[j];
        dst[2u * j + 1u] = a * sv[j]  + b * c1v[j];
    }
}

static ROPE_NOINLINE bool rope_apply_row_interleaved_f32_hvx_a(const float * restrict src,
                                                 float * restrict dst,
                                                 uint32_t half_dim,
                                                 const float * restrict c0v,
                                                 const float * restrict nsv,
                                                 const float * restrict sv,
                                                 const float * restrict c1v) {
    const uint32_t epv = 128u / sizeof(float);
    if ((half_dim & (epv - 1u)) != 0u ||
        ((((uintptr_t) src) | ((uintptr_t) dst) |
          ((uintptr_t) c0v) | ((uintptr_t) nsv) |
          ((uintptr_t) sv)  | ((uintptr_t) c1v)) & 127u) != 0u) {
        return false;
    }
    for (uint32_t j = 0; j < half_dim; j += epv) {
        const HVX_Vector v0     = hvx_vmem(src + 2u * j);
        const HVX_Vector v1     = hvx_vmem(src + 2u * j + epv);
        const HVX_VectorPair ab = Q6_W_vdeal_VVR(v1, v0, -4);
        const HVX_Vector va     = Q6_V_lo_W(ab);
        const HVX_Vector vb     = Q6_V_hi_W(ab);

        const HVX_Vector vc0 = hvx_vmem(c0v + j);
        const HVX_Vector vns = hvx_vmem(nsv + j);
        const HVX_Vector o0  = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(va, vc0),
                                                   hvx_vec_mul_f32_f32(vb, vns));

        const HVX_Vector vs  = hvx_vmem(sv  + j);
        const HVX_Vector vc1 = hvx_vmem(c1v + j);
        const HVX_Vector o1  = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(va, vs),
                                                   hvx_vec_mul_f32_f32(vb, vc1));

        const HVX_VectorPair out = Q6_W_vshuff_VVR(o1, o0, -4);
        hvx_vmem(dst + 2u * j)       = Q6_V_lo_W(out);
        hvx_vmem(dst + 2u * j + epv) = Q6_V_hi_W(out);
    }
    return true;
}

// Direct f32->f16 store for the interleaved path. Each 32-pair iteration emits
// 64 interleaved f32 values = 1 full 128B f16 HVX vector, matching
// hvx_copy_f16_f32_uu bit-for-bit without the row_scratch round trip.
static ROPE_NOINLINE bool rope_apply_row_interleaved_f16_hvx(const float * restrict src,
                                               uint8_t * restrict dst,
                                               uint32_t half_dim,
                                               const float * restrict c0v,
                                               const float * restrict nsv,
                                               const float * restrict sv,
                                               const float * restrict c1v) {
    const uint32_t epv = 128u / sizeof(float);
    if ((half_dim & (epv - 1u)) != 0u ||
        ((((uintptr_t) src) | ((uintptr_t) dst) |
          ((uintptr_t) c0v) | ((uintptr_t) nsv) |
          ((uintptr_t) sv)  | ((uintptr_t) c1v)) & 127u) != 0u) {
        return false;
    }
    for (uint32_t j = 0; j < half_dim; j += epv) {
        const HVX_Vector v0     = hvx_vmem(src + 2u * j);
        const HVX_Vector v1     = hvx_vmem(src + 2u * j + epv);
        const HVX_VectorPair ab = Q6_W_vdeal_VVR(v1, v0, -4);
        const HVX_Vector va     = Q6_V_lo_W(ab);
        const HVX_Vector vb     = Q6_V_hi_W(ab);

        const HVX_Vector vc0 = hvx_vmem(c0v + j);
        const HVX_Vector vns = hvx_vmem(nsv + j);
        const HVX_Vector o0  = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(va, vc0),
                                                   hvx_vec_mul_f32_f32(vb, vns));

        const HVX_Vector vs  = hvx_vmem(sv  + j);
        const HVX_Vector vc1 = hvx_vmem(c1v + j);
        const HVX_Vector o1  = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(va, vs),
                                                   hvx_vec_mul_f32_f32(vb, vc1));

        const HVX_VectorPair out = Q6_W_vshuff_VVR(o1, o0, -4);
        hvx_vmem(dst + 4u * j) = hvx_vec_f32_to_f16(Q6_V_lo_W(out), Q6_V_hi_W(out));
    }
    return true;
}

// Vectorised non-interleaved path. src/dst halves are contiguous, so the only
// strided access is the pe table: cos = pe_row[j*pe_mat_stride], sin = pe_row[j*pe_mat_stride+pe_nb1].
// Pack the whole (cos,sin) table for this token once into scratch, then run the
// rotation 128 floats at a time.
static ROPE_NOINLINE void rope_pack_cos_sin(const uint8_t * restrict pe_row, uint32_t half_dim,
                             uint32_t pe_mat_stride, uint32_t pe_nb1,
                             float * restrict cosv, float * restrict sinv) {
    for (uint32_t j = 0; j < half_dim; j++) {
        const uint8_t * m = pe_row + j * pe_mat_stride;
        cosv[j] = *(const float *) (m);
        sinv[j] = *(const float *) (m + pe_nb1);
    }
}

static ROPE_NOINLINE void rope_apply_row_f32_hvx(const float * restrict src,
                                   const uint8_t * restrict pe_row,
                                   float * restrict dst,
                                   uint32_t half_dim,
                                   uint32_t pe_mat_stride,
                                   uint32_t pe_nb1,
                                   float * restrict cosv,
                                   float * restrict sinv) {
    (void) pe_row; (void) pe_mat_stride; (void) pe_nb1;

    const uint32_t epv = 128 / sizeof(float);   // 32 floats per HVX vector
    const float * restrict a = src;
    const float * restrict b = src + half_dim;
    float * restrict oa = dst;
    float * restrict ob = dst + half_dim;

    uint32_t j = 0;
    for (; j + epv <= half_dim; j += epv) {
        const HVX_Vector va = hvx_vmemu(a + j);
        const HVX_Vector vb = hvx_vmemu(b + j);
        const HVX_Vector vc = hvx_vmemu(cosv + j);
        const HVX_Vector vs = hvx_vmemu(sinv + j);

        const HVX_Vector o0 = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(va, vc),
                                                  hvx_vec_mul_f32_f32(vb, vs));
        const HVX_Vector o1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(va, vs),
                                                  hvx_vec_mul_f32_f32(vb, vc));
        hvx_vmemu(oa + j) = o0;
        hvx_vmemu(ob + j) = o1;
    }
    for (; j < half_dim; j++) {
        const float c = cosv[j];
        const float s = sinv[j];
        const float x = a[j];
        const float y = b[j];
        oa[j] = x * c - y * s;
        ob[j] = x * s + y * c;
    }
}

// Aligned variant of the non-interleaved rotation: same operations and vector
// width, used when src, dst halves, cos/sin and the half_dim stride are 128B
// aligned.
static ROPE_NOINLINE bool rope_apply_row_f32_hvx_a(const float * restrict src,
                                     float * restrict dst,
                                     uint32_t half_dim,
                                     const float * restrict cosv,
                                     const float * restrict sinv) {
    const uint32_t epv = 128u / sizeof(float);
    if ((half_dim & (epv - 1u)) != 0u ||
        ((((uintptr_t) src) | ((uintptr_t) dst) |
          ((uintptr_t) cosv) | ((uintptr_t) sinv)) & 127u) != 0u) {
        return false;
    }
    const float * restrict a = src;
    const float * restrict b = src + half_dim;
    float * restrict oa = dst;
    float * restrict ob = dst + half_dim;
    for (uint32_t j = 0; j < half_dim; j += epv) {
        const HVX_Vector va = hvx_vmem(a + j);
        const HVX_Vector vb = hvx_vmem(b + j);
        const HVX_Vector vc = hvx_vmem(cosv + j);
        const HVX_Vector vs = hvx_vmem(sinv + j);
        const HVX_Vector o0 = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(va, vc),
                                                  hvx_vec_mul_f32_f32(vb, vs));
        const HVX_Vector o1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(va, vs),
                                                  hvx_vec_mul_f32_f32(vb, vc));
        hvx_vmem(oa + j) = o0;
        hvx_vmem(ob + j) = o1;
    }
    return true;
}

// Direct f32->f16 store for the non-interleaved path. Rows whose half_dim is a
// multiple of 64 floats (two HVX f32 vectors per 128B f16 output vector) and
// whose pointers are 128B aligned skip the row_scratch round trip. The vector
// pairing and hvx_vec_f32_to_f16 helper are the same as hvx_copy_f16_f32_uu,
// so the stored bits match exactly.
static ROPE_NOINLINE bool rope_apply_row_f16_hvx(const float * restrict src,
                                   uint8_t * restrict dst,
                                   uint32_t half_dim,
                                   const float * restrict cosv,
                                   const float * restrict sinv) {
    const uint32_t epv = 128u / sizeof(float);
    if ((half_dim & (2u * epv - 1u)) != 0u ||
        ((((uintptr_t) src) | ((uintptr_t) dst) |
          ((uintptr_t) cosv) | ((uintptr_t) sinv)) & 127u) != 0u) {
        return false;
    }
    const float * restrict a = src;
    const float * restrict b = src + half_dim;
    for (uint32_t j = 0; j < half_dim; j += 2u * epv) {
        const HVX_Vector va0 = hvx_vmem(a + j);
        const HVX_Vector vb0 = hvx_vmem(b + j);
        const HVX_Vector vc0 = hvx_vmem(cosv + j);
        const HVX_Vector vs0 = hvx_vmem(sinv + j);
        const HVX_Vector va1 = hvx_vmem(a + j + epv);
        const HVX_Vector vb1 = hvx_vmem(b + j + epv);
        const HVX_Vector vc1 = hvx_vmem(cosv + j + epv);
        const HVX_Vector vs1 = hvx_vmem(sinv + j + epv);

        const HVX_Vector oa0 = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(va0, vc0),
                                                   hvx_vec_mul_f32_f32(vb0, vs0));
        const HVX_Vector ob0 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(va0, vs0),
                                                   hvx_vec_mul_f32_f32(vb0, vc0));
        const HVX_Vector oa1 = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(va1, vc1),
                                                   hvx_vec_mul_f32_f32(vb1, vs1));
        const HVX_Vector ob1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(va1, vs1),
                                                   hvx_vec_mul_f32_f32(vb1, vc1));

        hvx_vmem(dst + 2u * j) = hvx_vec_f32_to_f16(oa0, oa1);
        hvx_vmem(dst + 2u * (half_dim + j)) = hvx_vec_f32_to_f16(ob0, ob1);
    }
    return true;
}

static inline uint32_t rope_apply_chunk_len(const struct htp_rope_apply_kernel_params * kp,
                                            uint32_t tile, uint32_t tok, uint32_t tok_end) {
    uint32_t c = tok_end - tok;
    const uint32_t to_batch_end = kp->ne2 - (tok % kp->ne2);
    if (to_batch_end < c) {
        c = to_batch_end;
    }
    if (tile < c) {
        c = tile;
    }
    return c;
}

static void rope_apply_thread(unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_rope_apply_context * rctx = (const struct htp_rope_apply_context *) data;
    struct htp_ops_context * octx = rctx->octx;
    const struct htp_rope_apply_kernel_params * kp = rctx->kparams;

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];

    const uint32_t tok_begin = rctx->tok_start + rctx->n_tok_per_thread * ith;
    const uint32_t tok_end   = MIN(tok_begin + rctx->n_tok_per_thread, rctx->tok_start + rctx->n_tok);
    if (tok_begin >= tok_end) {
        return;
    }

    dma_queue * dma_q = octx->ctx->dma[ith];

    const uint32_t tile = kp->tok_tile ? kp->tok_tile : 1;

    uint8_t * const s_base = rctx->vtcm_src + ith * rctx->vtcm_half;
    uint8_t * const d_base = rctx->vtcm_dst + ith * rctx->vtcm_half;

    const uint32_t ne1       = kp->ne1;
    const uint32_t ne2       = kp->ne2;
    const uint32_t row_bytes = kp->ne0 * sizeof(float);
    const uint32_t spad_row  = kp->spad_row_bytes;
    const uint32_t dst_row_bytes = kp->dst_row_bytes;
    const uint32_t spad_dst  = htp_rope_apply_dst_slot_bytes(kp);
    uint8_t * const cos_sin_base = s_base + (size_t) HTP_ROPE_APPLY_PIPE_DEPTH * tile * ne1 * spad_row +
                                   (size_t) HTP_ROPE_APPLY_PIPE_DEPTH * tile * ne1 * spad_dst;
    uint8_t * const row_scratch = cos_sin_base + htp_rope_apply_cos_sin_bytes_ex(kp->half_dim, kp->interleaved);

#if HTP_ROPE_APPLY_PIPE_DEPTH != 2
#error "rope-apply pipeline: depth 2 is required (one read and one write slot in flight)"
#endif
    const size_t s_slot_stride = (size_t) tile * ne1 * spad_row;
    const size_t d_slot_stride = (size_t) tile * ne1 * spad_dst;

    // Per tile of up to `tile` tokens: read one [token][head][row] block per
    // token (a single 2D descriptor for the whole tile when rows are packed),
    // rotate each token's heads into a [head][token][row] staging slot, and
    // write one head run of c*token rows with a single strided 2D descriptor.
    // Software pipeline: pop read(t) -> push read(t+1) -> rotate(t) ->
    // push write(t) -> pop write(t-1), so the queue FIFO order stays
    // R(0), R(1), W(0), R(2), W(1), ... and each tile pays one read wait.
    uint8_t * const s_vtcm = s_base;
    uint8_t * const d_vtcm = d_base;

    uint32_t tok = tok_begin;
    uint32_t c = rope_apply_chunk_len(kp, tile, tok, tok_end);

    // prologue: start the first tile's read into read slot 0.
    {
        const uint32_t batch = tok / ne2;
        const uint32_t t     = tok % ne2;
        const size_t s0 = (size_t) batch * kp->src0_bat_stride + (size_t) t * kp->src0_tok_stride;
        if (tile > 1) {
            dma_queue_push(dma_q, dma_make_data(s_vtcm, rctx->data_src0 + s0),
                           (size_t) ne1 * spad_row, (size_t) kp->src0_tok_stride,
                           (size_t) ne1 * row_bytes, c);
        } else {
            dma_queue_push(dma_q, dma_make_data(s_vtcm, rctx->data_src0 + s0),
                           spad_row, kp->src0_row_stride, row_bytes, ne1);
        }
    }

    uint32_t chunk_idx = 0;
    while (tok < tok_end) {
        const uint32_t sidx = chunk_idx & 1;
        uint8_t * const s_row_slot = s_vtcm + (size_t) sidx * s_slot_stride;
        uint8_t * const d_row_slot = d_vtcm + (size_t) sidx * d_slot_stride;

        // retire this tile's read (the one wait per tile)
        dma_queue_pop(dma_q);

        // start the next tile's read so it travels underneath the rotation
        const uint32_t next_tok = tok + c;
        const uint32_t next_c = next_tok < tok_end
            ? rope_apply_chunk_len(kp, tile, next_tok, tok_end) : 0;
        if (next_c) {
            const uint32_t nb = next_tok / ne2;
            const uint32_t nt = next_tok % ne2;
            const size_t s1 = (size_t) nb * kp->src0_bat_stride + (size_t) nt * kp->src0_tok_stride;
            uint8_t * const s_next = s_vtcm + (size_t) ((chunk_idx + 1) & 1) * s_slot_stride;
            if (tile > 1) {
                dma_queue_push(dma_q, dma_make_data(s_next, rctx->data_src0 + s1),
                               (size_t) ne1 * spad_row, (size_t) kp->src0_tok_stride,
                               (size_t) ne1 * row_bytes, next_c);
            } else {
                dma_queue_push(dma_q, dma_make_data(s_next, rctx->data_src0 + s1),
                               spad_row, kp->src0_row_stride, row_bytes, ne1);
            }
        }

        const uint32_t base_t = tok % ne2;
        for (uint32_t tt = 0; tt < c; tt++) {
            const uint32_t tok_t = tok + tt;
            const uint32_t t = base_t + tt;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) (tok_t & 0x7fff));

            const uint8_t * pe_r = (const uint8_t *) (uintptr_t) rctx->data_pe +
                                   (size_t) t * kp->pe_row_stride;
            if (kp->interleaved) {
                // pack 2x2 rotation matrices once per token, then vectorise every head row
                const size_t cs_stride = htp_rope_apply_cos_sin_stride(kp->half_dim);
                float * c0v = (float *) (cos_sin_base + 0u * cs_stride);
                float * nsv = (float *) (cos_sin_base + 1u * cs_stride);
                float * sv  = (float *) (cos_sin_base + 2u * cs_stride);
                float * c1v = (float *) (cos_sin_base + 3u * cs_stride);
                rope_pack_mat2x2(pe_r, kp->half_dim, kp->pe_mat_stride, kp->pe_nb0, kp->pe_nb1,
                                 c0v, nsv, sv, c1v);
                for (uint32_t h = 0; h < ne1; h++) {
                    const float * srow = (const float *) (s_row_slot + ((size_t) tt * ne1 + h) * spad_row);
                    uint8_t * const drow = d_row_slot + ((size_t) h * c + tt) * spad_dst;
                    if (kp->dst_is_f16) {
                        if (!rope_apply_row_interleaved_f16_hvx(srow, drow, kp->half_dim, c0v, nsv, sv, c1v)) {
                            float * w = (float *) row_scratch;
                            rope_apply_row_interleaved_f32_hvx(srow, w, kp->half_dim, c0v, nsv, sv, c1v);
                            rope_copy_f16_f32_uu(drow, (const uint8_t *) w, kp->ne0);
                        }
                    } else if (!rope_apply_row_interleaved_f32_hvx_a(srow, (float *) drow, kp->half_dim,
                                                                     c0v, nsv, sv, c1v)) {
                        rope_apply_row_interleaved_f32_hvx(srow, (float *) drow, kp->half_dim,
                                                           c0v, nsv, sv, c1v);
                    }
                }
            } else {
                // pack cos/sin once per token, then vectorise every head row
                float * cosv = (float *) cos_sin_base;
                float * sinv = cosv + kp->half_dim;
                rope_pack_cos_sin(pe_r, kp->half_dim, kp->pe_mat_stride, kp->pe_nb1, cosv, sinv);
                for (uint32_t h = 0; h < ne1; h++) {
                    const float * srow = (const float *) (s_row_slot + ((size_t) tt * ne1 + h) * spad_row);
                    uint8_t * const drow = d_row_slot + ((size_t) h * c + tt) * spad_dst;
                    if (kp->dst_is_f16) {
                        if (!rope_apply_row_f16_hvx(srow, drow, kp->half_dim, cosv, sinv)) {
                            float * w = (float *) row_scratch;
                            rope_apply_row_f32_hvx(srow, (const uint8_t *) 0, w,
                                                   kp->half_dim, 0, 0, cosv, sinv);
                            // Same f32->f16 rounding as ggml_cast's copy thread, so the
                            // elided cast node stays bit-exact.
                            rope_copy_f16_f32_uu(drow, (const uint8_t *) w, kp->ne0);
                        }
                    } else if (!rope_apply_row_f32_hvx_a(srow, (float *) drow, kp->half_dim, cosv, sinv)) {
                        rope_apply_row_f32_hvx(srow, (const uint8_t *) 0, (float *) drow,
                                               kp->half_dim, 0, 0, cosv, sinv);
                    }
                }
            }

            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) (tok_t & 0x7fff));
        }

        // Each head owns c contiguous destination token rows. With
        // spad_dst == dst_row_bytes (guaranteed by the host whenever tile > 1),
        // the c staged rows of a head are contiguous, so one 2D descriptor
        // writes all ne1 heads x c tokens; c == 1 reproduces the old descriptor.
        const uint32_t batch = tok / ne2;
        dma_queue_push(dma_q, dma_make_data(rctx->data_dst +
                                            (size_t) (batch * ne1 * ne2 + base_t) * dst_row_bytes,
                                            (uintptr_t) d_row_slot),
                       (size_t) ne2 * dst_row_bytes, (size_t) c * spad_dst,
                       (size_t) c * dst_row_bytes, ne1);

        // the previous tile's write drains here, under the rotation above
        if (chunk_idx > 0) {
            dma_queue_pop(dma_q);
        }

        tok = next_tok;
        c = next_c;
        chunk_idx++;
    }

    // drain the final write
    dma_queue_pop(dma_q);
}

int op_rope_apply(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * pe   = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    if (src0->type != HTP_TYPE_F32 || pe->type != HTP_TYPE_F32 ||
        (dst->type != HTP_TYPE_F32 && dst->type != HTP_TYPE_F16)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (htp_tensor_is_extended(pe)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_rope_apply_kernel_params * kparams =
        (const struct htp_rope_apply_kernel_params *) octx->kernel_params;

    if (kparams->dst_is_f16 != (dst->type == HTP_TYPE_F16)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (kparams->n_rows == 0 || kparams->half_dim == 0 || kparams->ne1 == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t row_bytes     = kparams->ne0 * sizeof(float);
    const uint32_t dst_row_bytes = kparams->dst_is_f16 ? kparams->ne0 * sizeof(uint16_t) : row_bytes;
    const uint32_t tile          = kparams->tok_tile ? kparams->tok_tile : 1;
    if (kparams->ne0 != kparams->half_dim * 2u ||
        kparams->ne2 == 0 ||
        kparams->dst_row_bytes != dst_row_bytes ||
        kparams->src0_row_stride < row_bytes ||
        kparams->spad_row_bytes < row_bytes ||
        htp_rope_apply_dst_slot_bytes(kparams) < dst_row_bytes ||
        (tile > 1 && (kparams->src0_row_stride != row_bytes ||
                      kparams->spad_row_bytes != row_bytes ||
                      htp_rope_apply_dst_slot_bytes(kparams) != dst_row_bytes))) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (!htp_ops_context_set_n_threads(octx, kparams->n_threads)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const size_t half   = htp_rope_apply_vtcm_half_bytes(kparams);
    const size_t needed = half * octx->n_threads * 2;
    if (octx->ctx->vtcm_size < (size_t) kparams->vtcm_bytes || octx->ctx->vtcm_size < needed) {
        FARF(ERROR, "rope-apply : VTCM %zu < needed %zu\n", octx->ctx->vtcm_size,
             needed > (size_t) kparams->vtcm_bytes ? needed : (size_t) kparams->vtcm_bytes);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;

    struct htp_rope_apply_context rctx = {
        .octx              = octx,
        .kparams           = kparams,
        .data_src0         = src0->data,
        .data_pe           = pe->data,
        .data_dst          = dst->data,
        .tok_start         = 0,
        .n_tok             = kparams->n_rows / kparams->ne1,
        .n_tok_per_thread  = kparams->n_rows_per_thread / kparams->ne1,
        .vtcm_src          = base,
        .vtcm_dst          = base + half * octx->n_threads,
        .vtcm_half         = half,
    };

    work_queue_run(octx->ctx->work_queue, rope_apply_thread, &rctx, octx->n_threads);

    return HTP_STATUS_OK;
}
