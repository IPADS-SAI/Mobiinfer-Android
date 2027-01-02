#ifndef HTP_DWCONV1D_OPS_H
#define HTP_DWCONV1D_OPS_H

#include <stddef.h>
#include <stdint.h>

// Fused single-channel depthwise 1D convolution on HTP.
//
// Replaces the graph pair
//     im2col(filter, x, s0, d0=1, p0, KH=1, IC=1) -> F16
//     mul_mat(im2col, filter)                      -> F32
// with one kernel that reads the FP32 input x and FP32 filter directly and
// writes the F32 output.  It reproduces the exact HTP matvec arithmetic of the
// path it replaces: every input/filter element is rounded to FP16 with the
// same primitive as im2col, products are exact FP16*FP16 widened to F32, pair
// sums use the qf32 add/convert used by the small-K / generic F16 matvec
// reduction, and the final balanced tree matches reduce_sum_f32 (unpaired
// rows) or reduce_sum_f32x2 (paired rows):
//
//   out[c, t] = sum_k x16[c, t*s0 - p0 + k] * w16[c, k]   (k = 0..K-1)
//
// with out-of-range input positions zeroed (pad_mode 0) or clamped to the
// nearest edge element (pad_mode 1, replicate padding).  Output memory layout
// is channel-major contiguous time rows: out[c * out_ch_stride + t * 4].

#define HTP_DWCONV1D_MAX_KERNEL   16
#define HTP_DWCONV1D_VEC_FLOATS   32
#define HTP_DWCONV1D_DMA_MAX_24B  0x00FFFFFFu

struct htp_dwconv1d_kernel_params {
    uint32_t n_threads;
    uint32_t kernel;            // K (1 .. HTP_DWCONV1D_MAX_KERNEL)
    uint32_t iw;                // input length per channel
    uint32_t ow;                // output length per channel
    uint32_t channels;          // C
    uint32_t stride;            // s0: 1 or 2
    uint32_t pad;               // pad_mode 0: symmetric zero pad p0; pad_mode 1: left replicate pad
    uint32_t pad_mode;          // 0: zero outside [0, iw); 1: replicate edge values (clamp to [0, iw))
    uint32_t filter_ch_stride;  // bytes between filter channels; 0 => shared row
    uint32_t x_ch_stride;       // bytes between x channels
    uint32_t out_ch_stride;     // bytes between output channels
    uint32_t tile_out;          // outputs per tile (multiple of 32)
    uint32_t x1_mode;           // 0: none, 1: per-channel last output, 2: global last output
    uint32_t filter_preload;    // 1: whole filter preloaded+converted per thread
    uint32_t filter_bytes;      // bytes DMA'd for the filter (preload: C*K*4 or K*4)
    uint32_t vtcm_per_thread;
    uint32_t vtcm_bytes;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_dwconv1d_kernel_params) <= 128, "htp_dwconv1d_kernel_params is too large");
#else
_Static_assert(sizeof(struct htp_dwconv1d_kernel_params) <= 128, "htp_dwconv1d_kernel_params is too large");
#endif

// Per-thread VTCM layout, shared by host and DSP so offsets cannot drift.
struct htp_dwconv1d_vtcm_layout {
    size_t flt;             // preloaded or per-channel raw filter (+ convert pad)
    size_t raw;             // staged FP32 input span (+ 64-element padding)
    size_t xq;              // FP16-rounded FP32 values (stride 1) or E/O pair (stride 2)
    size_t xq_half_bytes;   // stride 2: byte offset between E and O arrays
    size_t out;             // tile output staging
    size_t total;
};

static inline size_t htp_dwconv1d_align_up(size_t n, size_t a) {
    return (n + a - 1u) & ~(a - 1u);
}

static inline uint32_t htp_dwconv1d_raw_floats(const struct htp_dwconv1d_kernel_params * kp) {
    const size_t tile = kp->tile_out ? (size_t) kp->tile_out : 32u;
    const size_t span = (kp->stride == 1u)
        ? (tile + (size_t) kp->kernel - 1u)
        : (2u * tile + (size_t) kp->kernel - 1u);
    return (uint32_t) htp_dwconv1d_align_up(span + 64u, 64u);
}

static inline void htp_dwconv1d_vtcm_layout_build(const struct htp_dwconv1d_kernel_params * kp,
                                                  struct htp_dwconv1d_vtcm_layout * L) {
    const size_t tile = kp->tile_out ? (size_t) kp->tile_out : 32u;
    const size_t raw_floats = (size_t) htp_dwconv1d_raw_floats(kp);
    const size_t raw_bytes  = htp_dwconv1d_align_up(raw_floats * sizeof(float), 256u);
    const size_t flt_raw    = kp->filter_preload ? (size_t) kp->filter_bytes
                                                 : (size_t) kp->kernel * sizeof(float);
    const size_t flt_bytes  = htp_dwconv1d_align_up(flt_raw + 512u, 256u);
    size_t xq_bytes;
    if (kp->stride == 1u) {
        L->xq_half_bytes = 0;
        xq_bytes = htp_dwconv1d_align_up((raw_floats + 64u) * sizeof(float), 256u);
    } else {
        // Output lane m of the 2-lane F16 tap-pair kernel reads the staged
        // span directly as interleaved (even, odd) half pairs: natural-order
        // F16 array of raw_floats elements plus 128 elements of vector
        // over-read slack.
        L->xq_half_bytes = 0;
        xq_bytes = htp_dwconv1d_align_up(raw_floats * sizeof(uint16_t) + 256u, 256u);
    }
    const size_t out_bytes = htp_dwconv1d_align_up(tile * sizeof(float), 256u);

    size_t off = 0;
    L->flt = off; off += flt_bytes;
    L->raw = off; off += raw_bytes;
    L->xq  = off; off += xq_bytes;
    L->out = off; off += out_bytes;
    L->total = off;
}

struct htp_ops_context;

int op_dwconv1d(struct htp_ops_context * octx);

#endif /* HTP_DWCONV1D_OPS_H */
