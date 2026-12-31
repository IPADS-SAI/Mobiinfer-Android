#ifndef HTP_CAUSAL_CONV1D_OPS_H
#define HTP_CAUSAL_CONV1D_OPS_H

#include <stddef.h>
#include <stdint.h>

// Causal depthwise 1D convolution on HTP:
//   out[c, t] = sum_{k=0}^{K-1} x_pad[c, t - (K - 1) + k] * w[k, c]
// where x_pad is x zero-padded by K - 1 on the left, followed by an optional
// exact SiLU epilogue (sigmoid(x) * x, same rounding as the separate SILU op).
//
// Inputs are F32: x is [conv_dim, n_tokens] (token rows may have a larger
// stride), w is contiguous [kernel, conv_dim] (channel-major memory
// w[c*kernel + k]). The output is contiguous F32 [conv_dim, n_tokens].
//
// Taps are accumulated strictly left to right, each product rounded before the
// following add (no FMA), matching the separate MUL + ADD graph exactly.

#define HTP_CAUSAL_CONV1D_MAX_KERNEL    32
#define HTP_CAUSAL_CONV1D_MAX_TOK_TILE  64
#define HTP_CAUSAL_CONV1D_VECTOR_BYTES  128
#define HTP_CAUSAL_CONV1D_VECTOR_FLOATS 32
#define HTP_CAUSAL_CONV1D_DMA_MAX_24B   0x00FFFFFFu

struct htp_causal_conv1d_kernel_params {
    uint32_t n_threads;
    uint32_t conv_dim;        // C
    uint32_t n_tokens;        // T
    uint32_t kernel;          // K
    uint32_t silu;            // 1 => apply sigmoid(x) * x to the conv result
    uint32_t n_chunks;        // ceil(C / 32)
    uint32_t max_chunks;      // ceil(n_chunks / n_threads)
    uint32_t row_spad;        // max_chunks * 128 bytes
    uint32_t tok_tile;        // tokens per DMA tile (1 .. HTP_CAUSAL_CONV1D_MAX_TOK_TILE)
    uint32_t src_tok_stride;  // bytes between tokens of x
    uint32_t vtcm_per_thread;
    uint32_t vtcm_bytes;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_causal_conv1d_kernel_params) <= 128, "htp_causal_conv1d_kernel_params is too large");
#else
_Static_assert(sizeof(struct htp_causal_conv1d_kernel_params) <= 128, "htp_causal_conv1d_kernel_params is too large");
#endif

// Per-thread VTCM layout, shared by the host (vtcm_per_thread/vtcm_bytes) and
// the DSP so the offsets cannot drift. Every region is 128B aligned.
struct htp_causal_conv1d_vtcm_layout {
    size_t w_raw;      // raw channel-major weight DMA target (+128B overread guard)
    size_t w_taps;     // unpacked tap-major weights [kernel][row_spad]
    size_t src_stage;  // staged source tokens [(tok_tile + kernel - 1)][row_spad]
    size_t out_stage;  // staged output tokens [tok_tile][row_spad]
    size_t scratch;    // conv row scratch for the SiLU epilogue (row_spad bytes)
    size_t total;
};

static inline size_t htp_causal_conv1d_w_raw_bytes(const struct htp_causal_conv1d_kernel_params * kp) {
    return (size_t) kp->max_chunks * HTP_CAUSAL_CONV1D_VECTOR_FLOATS * kp->kernel * sizeof(float) +
           HTP_CAUSAL_CONV1D_VECTOR_BYTES;
}

static inline void htp_causal_conv1d_vtcm_layout_build(const struct htp_causal_conv1d_kernel_params * kp,
                                                       struct htp_causal_conv1d_vtcm_layout * layout) {
    const size_t row_spad = kp->row_spad;
    const uint32_t tile   = kp->tok_tile ? kp->tok_tile : 1;
    size_t off = 0;

    layout->w_raw = off;
    off += htp_causal_conv1d_w_raw_bytes(kp);

    layout->w_taps = off;
    off += (size_t) kp->kernel * row_spad;

    layout->src_stage = off;
    off += (size_t) (tile + kp->kernel - 1) * row_spad;

    layout->out_stage = off;
    off += (size_t) tile * row_spad;

    layout->scratch = off;
    if (kp->silu) {
        off += row_spad;
    }

    layout->total = off;
}

// Partition `n_chunks` channel chunks evenly over `n_threads` threads. Thread
// `ith` owns [start, start + count) in chunk units (each chunk is 32 channels).
static inline void htp_causal_conv1d_chunk_range(uint32_t n_chunks,
                                                 uint32_t n_threads,
                                                 uint32_t ith,
                                                 uint32_t * start,
                                                 uint32_t * count) {
    const uint32_t base = n_chunks / n_threads;
    const uint32_t rem  = n_chunks % n_threads;
    if (ith < rem) {
        *start = ith * (base + 1);
        *count = base + 1;
    } else {
        *start = rem * (base + 1) + (ith - rem) * base;
        *count = base;
    }
}

int op_causal_conv1d(struct htp_ops_context * octx);

#endif /* HTP_CAUSAL_CONV1D_OPS_H */
