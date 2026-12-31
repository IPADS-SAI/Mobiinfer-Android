#ifndef HTP_ROPE_APPLY_OPS_H
#define HTP_ROPE_APPLY_OPS_H

#include <stddef.h>
#include <stdint.h>

// VTCM staging is software-pipelined: while token t is rotated, token t+1's
// source rows are already in flight and token t-1's destination rows are still
// draining. One slot per in-flight read and per in-flight write; the depth must
// be a power of two (the slot of a token is its low bits).
#define HTP_ROPE_APPLY_PIPE_DEPTH 2

// Maximum tokens staged per DMA tile. Each tile's destination rows are laid out
// as [head][token][row] so that one 2D descriptor writes T contiguous token
// rows per head. The host picks the largest tile (down to 1) whose per-thread
// VTCM staging fits and whose tensor layout can use it.
#define HTP_ROPE_APPLY_MAX_TOK_TILE 16

// dst[row, 0:ne0] = pe[token] applied to src0[row, 0:ne0] as half_dim 2x2 rotations.
// row indexes (head, token, batch) with token varying fastest, matching the CPU reference.
struct htp_rope_apply_kernel_params {
    uint32_t n_threads;
    uint32_t n_rows;
    uint32_t n_rows_per_thread;
    uint32_t ne0;          // elements per row (even)
    uint32_t half_dim;     // ne0 / 2
    uint32_t ne2;          // tokens per head
    uint32_t ne1;          // heads
    uint32_t interleaved;
    uint32_t src0_row_stride;  // bytes between rows of src0 (head-major)
    uint32_t src0_tok_stride;  // bytes between tokens within a head
    uint32_t src0_bat_stride;  // bytes between batches
    uint32_t pe_row_stride;    // bytes per pe token entry (all half_dim matrices)
    uint32_t pe_mat_stride;    // bytes per pe matrix entry
    uint32_t pe_nb0;           // bytes between the 2 columns of a matrix
    uint32_t pe_nb1;           // bytes between the 2 rows of a matrix
    uint32_t spad_row_bytes;   // VTCM bytes per staged row of src0 (128B aligned)
    uint32_t spad_dst_row_bytes; // VTCM bytes per staged row of dst (128B aligned)
    uint32_t dst_row_bytes;    // real bytes per dst row (ne0 * dst element size)
    uint32_t dst_is_f16;       // 1 => dst rows are stored as __fp16 (rounding identical to ggml_cast)
    uint32_t vtcm_bytes;
    uint32_t tok_tile;         // tokens per DMA tile (1 .. HTP_ROPE_APPLY_MAX_TOK_TILE)
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_rope_apply_kernel_params) <= 128, "htp_rope_apply_kernel_params is too large");
#else
_Static_assert(sizeof(struct htp_rope_apply_kernel_params) <= 128, "htp_rope_apply_kernel_params is too large");
#endif

// Per-thread VTCM layout, shared by the host (kp->vtcm_bytes) and the DSP so the
// offsets cannot drift:
//   [ read slot 0 .. read slot D-1 ][ write slot 0 .. write slot D-1 ]
//   [ packed pe table: (cos,sin) or 4-component 2x2 matrix for interleaved ]
//   [ (f16 dst only) f32 row scratch ]
// Each slot holds one tile of up to kp->tok_tile tokens.
static inline uint32_t htp_rope_apply_cos_sin_stride(uint32_t half_dim) {
    const size_t n = (size_t) half_dim * sizeof(float);
    return (uint32_t) ((n + 127) & ~(size_t) 127);
}

static inline uint32_t htp_rope_apply_cos_sin_bytes(uint32_t half_dim) {
    return htp_rope_apply_cos_sin_stride(half_dim) * 2u;
}

static inline uint32_t htp_rope_apply_cos_sin_bytes_ex(uint32_t half_dim, uint32_t interleaved) {
    return htp_rope_apply_cos_sin_stride(half_dim) * (interleaved ? 4u : 2u);
}

static inline uint32_t htp_rope_apply_dst_slot_bytes(const struct htp_rope_apply_kernel_params * kp) {
    // A rotated row is written straight to VTCM as f32, or computed in the f32
    // row scratch and rounded into an f16 row; the slot is sized for whichever
    // the kernel actually stores.
    return kp->dst_is_f16 ? kp->spad_dst_row_bytes : kp->spad_row_bytes;
}

static inline uint32_t htp_rope_apply_vtcm_half_bytes(const struct htp_rope_apply_kernel_params * kp) {
    const size_t tile = kp->tok_tile ? kp->tok_tile : 1;
    size_t n = (size_t) HTP_ROPE_APPLY_PIPE_DEPTH * tile * kp->ne1 * kp->spad_row_bytes +
               (size_t) HTP_ROPE_APPLY_PIPE_DEPTH * tile * kp->ne1 * htp_rope_apply_dst_slot_bytes(kp) +
               htp_rope_apply_cos_sin_bytes_ex(kp->half_dim, kp->interleaved);
    if (kp->dst_is_f16) {
        n += (size_t) kp->spad_row_bytes + 128;
    }
    return (uint32_t) ((n + 127) & ~(size_t) 127);
}

int op_rope_apply(struct htp_ops_context * octx);

#endif /* HTP_ROPE_APPLY_OPS_H */
