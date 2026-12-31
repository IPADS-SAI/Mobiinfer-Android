#ifndef HTP_CONV2DHMX_OPS_H
#define HTP_CONV2DHMX_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "hex-common.h"

// Direct conv2d on HMX: the patch matrix is assembled in VTCM instead of being
// materialised to DDR by im2col-ops.c, which dominates VAE decode at 40.8 GB of
// DDR traffic (devdocs/06-perf-profile.md 100).
//
// Weight layout follows ggml conv2d: ne = [KW, KH, IC, OC], so the flat index is
// kw + KW*(kh + KH*(ic + IC*oc)) with OC outermost.
struct htp_conv2dhmx_kernel_params {
    uint32_t IC, IH, IW;
    uint32_t OC, OH, OW;
    uint32_t KH, KW;
    uint32_t stride;
    uint32_t pad;
    uint32_t total_rows;      // OW * OH * N patch rows
    uint32_t k_valid;         // real K = KW * KH * IC, in elements
    uint32_t patch_stride;    // k_valid rounded up to a multiple of 64, in elements.
                              // The tail is zero-filled so the extra dot products
                              // contribute nothing; this keeps shapes whose K is not
                              // a multiple of 64 on the fused path instead of CPU.
    uint32_t n_dot_tiles;     // ceil(patch_stride / 32)
    uint32_t n_col_tiles;     // ceil(OC / 32)
    uint32_t n_threads;
    uint32_t kernel_type;     // HTP_TYPE_F32 or HTP_TYPE_F16
    // Diagnostics replace the output: 1 weight, 2 activation, 3 accumulator,
    // 4 scalar reference, 5 raw/reference pairs, 6 index samples,
    // 7 staging/activation/weight/accumulator (4096 floats). Capacity is checked.
    // Host environment values must travel through params; DSP getenv is separate.
    uint32_t dump_tiles;
    // Activation DMA staging bits: bit0 = 1x1 interior tiles, bit1 = 3x3
    // interior tiles. Host reads MOSS_VAE_CONV_ACT_DMA and mirrors the geometry /
    // VTCM fit; the DSP re-checks and falls back to the direct packer when not
    // eligible. dump_tiles forces this to zero. HCW in_layout != 0 always clears
    // this field.
    uint32_t act_dma;
    // Input layout: 0 = NCHW-F32 (default), 1 = HCW-F16 ([N][IH][IC][IW]),
    // 2 = HCW-F16 low-res (A2, [N][IH/2][IC][IW/2] written into the front
    // eighth of the F32 activation buffer).
    uint32_t in_layout;
    // Bit0: enable 64-pixel double-tile packing (default 1 on HCW paths).
    uint32_t hcw_flags;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_conv2dhmx_kernel_params) == 84, "htp_conv2dhmx_kernel_params layout changed");
static_assert(sizeof(struct htp_conv2dhmx_kernel_params) <= 128, "htp_conv2dhmx_kernel_params is too large");
static_assert(offsetof(struct htp_conv2dhmx_kernel_params, dump_tiles) == 68, "htp_conv2dhmx_kernel_params base layout changed");
static_assert(offsetof(struct htp_conv2dhmx_kernel_params, act_dma) == 72, "htp_conv2dhmx_kernel_params act_dma offset changed");
static_assert(offsetof(struct htp_conv2dhmx_kernel_params, in_layout) == 76, "htp_conv2dhmx_kernel_params in_layout offset changed");
static_assert(offsetof(struct htp_conv2dhmx_kernel_params, hcw_flags) == 80, "htp_conv2dhmx_kernel_params hcw_flags offset changed");
#else
_Static_assert(sizeof(struct htp_conv2dhmx_kernel_params) == 84, "htp_conv2dhmx_kernel_params layout changed");
_Static_assert(sizeof(struct htp_conv2dhmx_kernel_params) <= 128, "htp_conv2dhmx_kernel_params is too large");
_Static_assert(offsetof(struct htp_conv2dhmx_kernel_params, dump_tiles) == 68, "htp_conv2dhmx_kernel_params base layout changed");
_Static_assert(offsetof(struct htp_conv2dhmx_kernel_params, act_dma) == 72, "htp_conv2dhmx_kernel_params act_dma offset changed");
_Static_assert(offsetof(struct htp_conv2dhmx_kernel_params, in_layout) == 76, "htp_conv2dhmx_kernel_params in_layout offset changed");
_Static_assert(offsetof(struct htp_conv2dhmx_kernel_params, hcw_flags) == 80, "htp_conv2dhmx_kernel_params hcw_flags offset changed");
#endif

// Activation DMA staging constants. Device micro-probes measured 12.9 GB/s for
// 1x1 128-byte rows and 10.7 GB/s raw for 3x3 136-byte rows (dst stride 408 B,
// 3 kh descriptors) when each descriptor moves 128 rows; descriptors of 256/512
// rows collapse to 2.4-3.4 GB/s at multi-MiB channel strides. Channel chunks are
// therefore capped at 128 rows (one descriptor per kh per chunk).
#define CV_ACT_DMA_1X1          1u
#define CV_ACT_DMA_3X3          2u
// Default: both activation-DMA staging paths are enabled after device
// validation; MOSS_VAE_CONV_ACT_DMA=0 remains the rollback (setting =1 or =2
// selects only 1x1 or 3x3 staging respectively).
#define CV_ACT_DMA_DEFAULT_MASK (CV_ACT_DMA_1X1 | CV_ACT_DMA_3X3)
#define CV_DMA_CHUNK_ROWS       128u
#define CV_DMA_RING_CAPACITY    256u
#define CV_DMA_MAX_ROWS         0xFFFFu
#define CV_DMA_MAX_STRIDE       0xFFFFFFu
#define CV_DMA_ROW_1X1          128u   // 32 pixels * 4 B
#define CV_DMA_ROW_3X3          136u   // (32 + 2 halo) pixels * 4 B
#define CV_DMA_KH_STEP_3X3      136u   // destination offset between kh rows
#define CV_DMA_DST_STRIDE_3X3   (3u * CV_DMA_ROW_3X3)   // 408 B per channel row

// Per-tile interior predicates. Edge, row-wrap, partial-tail and padding tiles
// fall back to the original cv_pack_act_tiles() path tile by tile.
static inline bool cv_act_dma_tile_1x1_ok(const struct htp_conv2dhmx_kernel_params * kp,
                                          uint32_t row0, uint32_t rows) {
    if (rows != 32u || kp->KH != 1u || kp->KW != 1u || kp->stride != 1u || kp->pad != 0u) {
        return false;
    }
    if (!kp->OW || !kp->OH) {
        return false;
    }
    const uint32_t ow = row0 % kp->OW;
    const uint32_t oh = (row0 / kp->OW) % kp->OH;
    const uint32_t n  = row0 / (kp->OW * kp->OH);
    const uint32_t N  = kp->total_rows / (kp->OW * kp->OH);
    return ow + 32u <= kp->OW && ow + 32u <= kp->IW &&
           oh < kp->IH && n < N;
}

static inline bool cv_act_dma_tile_3x3_ok(const struct htp_conv2dhmx_kernel_params * kp,
                                          uint32_t row0, uint32_t rows) {
    if (rows != 32u || kp->KH != 3u || kp->KW != 3u || kp->stride != 1u || kp->pad != 1u) {
        return false;
    }
    if (!kp->OW || !kp->OH) {
        return false;
    }
    const uint32_t ow = row0 % kp->OW;
    const uint32_t oh = (row0 / kp->OW) % kp->OH;
    const uint32_t n  = row0 / (kp->OW * kp->OH);
    const uint32_t N  = kp->total_rows / (kp->OW * kp->OH);
    // 34 staged pixels start at iw = ow - 1 and end at ow + 32 (inclusive);
    // the vertical taps read ih = oh - 1 .. oh + 1.
    return ow >= 1u && ow + 32u <= kp->OW && ow + 33u <= kp->IW &&
           oh >= 1u && oh + 2u <= kp->IH && oh < kp->OH && n < N;
}

static inline bool cv_act_dma_has_tile_1x1(const struct htp_conv2dhmx_kernel_params * kp) {
    // Tile 0 starts at row0 = 0: ow = 0, oh = 0, n = 0.
    return kp->total_rows >= 32u && kp->OW >= 32u && kp->IW >= 32u &&
           kp->OH >= 1u && kp->IH >= 1u;
}

static inline bool cv_act_dma_has_tile_3x3(const struct htp_conv2dhmx_kernel_params * kp) {
    // A tile start is row0 = 32*t = oh*OW + ow. Interior requires
    // 1 <= ow <= min(OW-32, IW-33) and 1 <= oh <= min(OH-1, IH-2).
    if (kp->OW < 32u || kp->IW < 33u || kp->OH < 2u || kp->IH < 3u) {
        return false;
    }
    const uint32_t ow_max_a = kp->OW - 32u;
    const uint32_t ow_max_b = kp->IW - 33u;
    const uint32_t ow_max   = ow_max_a < ow_max_b ? ow_max_a : ow_max_b;
    if (ow_max < 1u) {
        return false;
    }
    const uint32_t oh_max_a = kp->OH - 1u;
    const uint32_t oh_max_b = kp->IH - 2u;
    const uint32_t oh_max   = oh_max_a < oh_max_b ? oh_max_a : oh_max_b;
    if (oh_max < 1u) {
        return false;
    }
    // Whether [oh*OW+1, oh*OW+ow_max] contains a multiple of 32 depends on oh
    // modulo 32 / gcd(OW, 32), a period of at most 32.
    const uint32_t lim = oh_max < 32u ? oh_max : 32u;
    for (uint32_t oh = 1u; oh <= lim; oh++) {
        const uint64_t base  = (uint64_t) oh * kp->OW;
        const uint64_t lo    = base + 1u;
        const uint64_t hi    = base + ow_max;
        const uint64_t first = (lo + 31u) & ~(uint64_t) 31u;
        if (first <= hi) {
            return true;
        }
    }
    return false;
}

static inline uint32_t cv_act_dma_geometry_mask(const struct htp_conv2dhmx_kernel_params * kp,
                                                uint32_t requested) {
    if (kp->dump_tiles || !requested) {
        return 0u;
    }
    if (!kp->IC || !kp->IH || !kp->IW || !kp->OW || !kp->OH || !kp->total_rows) {
        return 0u;
    }
    const uint64_t plane_bytes = (uint64_t) kp->IH * kp->IW * 4u;
    if (plane_bytes > CV_DMA_MAX_STRIDE) {
        return 0u;
    }
    uint32_t out = 0u;
    if ((requested & CV_ACT_DMA_1X1) && kp->KH == 1u && kp->KW == 1u &&
        kp->stride == 1u && kp->pad == 0u) {
        const uint32_t n_desc = (kp->IC + CV_DMA_CHUNK_ROWS - 1u) / CV_DMA_CHUNK_ROWS;
        // Two staged tiles in flight per worker, each with n_desc descriptors.
        if (2u * n_desc + 2u <= CV_DMA_RING_CAPACITY && cv_act_dma_has_tile_1x1(kp)) {
            out |= CV_ACT_DMA_1X1;
        }
    }
    if ((requested & CV_ACT_DMA_3X3) && kp->KH == 3u && kp->KW == 3u &&
        kp->stride == 1u && kp->pad == 1u) {
        // Two staged chunks in flight per worker, 3 descriptors each.
        if (2u * 3u + 2u <= CV_DMA_RING_CAPACITY && cv_act_dma_has_tile_3x3(kp)) {
            out |= CV_ACT_DMA_3X3;
        }
    }
    return out;
}

// Bytes per DMA staging slot. 1x1 stages the full channel count of one row tile
// (IC rows x 128 B, split into ceil(IC/128) descriptors of <=128 rows). 3x3
// stages one channel chunk of at most 128 channels (chunk x 408 B, one descriptor
// per kh), and the worker pipelines chunks across the tile.
static inline size_t cv_act_dma_slot_bytes(uint32_t IC, uint32_t mask) {
    if (mask & CV_ACT_DMA_1X1) {
        return (size_t) IC * CV_DMA_ROW_1X1;
    }
    if (mask & CV_ACT_DMA_3X3) {
        const uint32_t chunk = IC < CV_DMA_CHUNK_ROWS ? IC : CV_DMA_CHUNK_ROWS;
        const size_t bytes = (size_t) chunk * CV_DMA_DST_STRIDE_3X3;
        return (bytes + 127u) & ~(size_t) 127u;
    }
    return 0u;
}

struct cv_conv_hmx_plan {
    uint32_t act_dma;
    uint32_t max_rt;
    uint32_t n_pack_threads;
    size_t   slot_bytes;
    size_t   fixed;
    size_t   per_rt;
    size_t   wall_bytes;
    size_t   act_bytes;
    size_t   out_bytes;
    size_t   per_thread;
};

// Shared host/DSP VTCM plan. Mirrors the original direct-path budget exactly
// when act_dma is zero or not eligible; with DMA it reclaims the non-dump
// staging reservation and adds 2 double-buffered staging slots per pack thread.
// Returns false when even one row tile does not fit (DSP answers NO_SUPPORT).
static inline bool cv_conv_hmx_plan_build(const struct htp_conv2dhmx_kernel_params * kp,
                                          uint32_t kp_n_threads,
                                          uint32_t ctx_n_threads,
                                          size_t vtcm_size,
                                          uint32_t allow_dma_mask,
                                          struct cv_conv_hmx_plan * pl) {
    if (!kp->n_dot_tiles || !kp->n_col_tiles || !kp->total_rows) {
        return false;
    }
    const size_t act_bytes = (size_t) kp->n_dot_tiles * 1024u * 2u;
    const size_t w_bytes   = act_bytes;
    const size_t out_bytes = 1024u * 2u;
    const size_t wall      = (size_t) kp->n_col_tiles * w_bytes;
    uint32_t np = kp_n_threads ? kp_n_threads : 1u;
    if (ctx_n_threads && np > ctx_n_threads) {
        np = ctx_n_threads;
    }
    if (np < 1u) {
        np = 1u;
    }
    if (kp->dump_tiles) {
        np = 1u;
    }
    const size_t n_obuf   = kp->n_col_tiles > 1u ? 2u : 1u;
    const size_t per_rt   = act_bytes + n_obuf * out_bytes;
    const size_t avail    = vtcm_size > wall + 128u ? vtcm_size - wall - 128u : 0u;
    const uint32_t n_tiles_all = kp->total_rows / 32u + (kp->total_rows % 32u != 0u);
    uint32_t eff = kp->dump_tiles ? 0u
                                  : cv_act_dma_geometry_mask(kp, allow_dma_mask);
    size_t fixed = 0u;
    size_t slot  = 0u;
    uint32_t max_rt = 0u;
    if (eff) {
        slot = cv_act_dma_slot_bytes(kp->IC, eff);
        const size_t fixed_dma = 256u + (size_t) (np - 1u) * 4096u +
                                 2u * (size_t) np * slot;
        if (slot && avail > fixed_dma) {
            const size_t fit = (avail - fixed_dma) / per_rt;
            max_rt = (uint32_t) (fit < (size_t) n_tiles_all ? fit : (size_t) n_tiles_all);
        }
        if (max_rt >= 2u) {
            fixed = fixed_dma;
        } else {
            eff = 0u;
            max_rt = 0u;
        }
    }
    if (!eff) {
        const size_t stage_bytes = ((size_t) kp->patch_stride * 32u * 2u + 127u) & ~(size_t) 127u;
        fixed = 256u + stage_bytes + (size_t) (np - 1u) * 4096u;
        if (avail > fixed) {
            const size_t fit = (avail - fixed) / per_rt;
            max_rt = (uint32_t) (fit < (size_t) n_tiles_all ? fit : (size_t) n_tiles_all);
        } else {
            max_rt = 0u;
        }
        slot = 0u;
    }
    if (!max_rt) {
        return false;
    }
    pl->act_dma        = eff;
    pl->max_rt         = max_rt;
    pl->n_pack_threads = np;
    pl->slot_bytes     = slot;
    pl->fixed          = fixed;
    pl->per_rt         = per_rt;
    pl->wall_bytes     = wall;
    pl->act_bytes      = act_bytes;
    pl->out_bytes      = out_bytes;
    pl->per_thread     = per_rt * (size_t) max_rt + fixed;
    return true;
}

// HMX mxmem operands (activation, weight, result tiles, column scales) require
// 2 KiB-aligned VTCM addresses. Keep the HCW ring/zero-row prefix padded so the
// shared activation/result/scale region starts on that boundary.
#define HTP_CONV2DHMX_HMX_TILE_ALIGN 2048u

// Shared host/DSP VTCM budget and ring layout for the HCW-F16 conv path.
// Every input row lives in a ring slot with 128 B zero guards at both ends and
// is fetched with one contiguous 1D DMA. `fixed_bytes` folds the zero row, ring
// slots, 2 KiB HMX alignment pad, scales and the conservative legacy
// per-pack-thread carry; `max_rt` is the resulting row-tile capacity per HMX
// batch.
struct htp_conv2dhmx_hcw_layout {
    uint32_t wall_bytes;
    uint32_t slot_bytes;
    uint32_t zero_row_bytes;
    uint32_t ring_slots;
    uint32_t per_rt_bytes;
    uint32_t fixed_bytes;
    uint32_t max_rt;
    uint32_t rt_per_row;
    uint32_t n_tiles_all;
    uint32_t Kmax;
    // Extra deterministic fields shared with the DSP implementation.
    uint32_t slot_data_bytes;
    uint32_t zero_data_bytes;
    uint32_t stage_bytes;
    uint32_t total_bytes;
    uint32_t n_pack_threads;
    uint32_t in_layout;
};

static inline bool htp_conv2dhmx_hcw_layout_build(
    struct htp_conv2dhmx_hcw_layout * L,
    const struct htp_conv2dhmx_kernel_params * kp,
    size_t vtcm_size,
    uint32_t ctx_n_threads,
    uint32_t in_layout
) {
    if (!L || !kp) {
        return false;
    }
    L->wall_bytes = 0;
    L->slot_bytes = 0;
    L->zero_row_bytes = 0;
    L->ring_slots = 0;
    L->per_rt_bytes = 0;
    L->fixed_bytes = 0;
    L->max_rt = 0;
    L->rt_per_row = 0;
    L->n_tiles_all = 0;
    L->Kmax = 0;
    L->slot_data_bytes = 0;
    L->zero_data_bytes = 0;
    L->stage_bytes = 0;
    L->total_bytes = 0;
    L->n_pack_threads = 0;
    L->in_layout = in_layout;

    if (in_layout != 1u && in_layout != 2u) {
        return false;
    }
    if (kp->OW == 0u || (kp->OW % 32u) != 0u || kp->IW != kp->OW ||
        kp->IC == 0u || kp->total_rows == 0u ||
        kp->n_dot_tiles == 0u || kp->n_col_tiles == 0u ||
        kp->patch_stride == 0u || ctx_n_threads == 0u || vtcm_size == 0u) {
        return false;
    }
    if (in_layout == 2u && ((kp->IW % 2u) != 0u || (kp->IW / 2u) == 0u)) {
        return false;
    }

    const uint64_t n_dot = kp->n_dot_tiles;
    const uint64_t n_col = kp->n_col_tiles;
    const uint64_t act_bytes = n_dot * 1024u * 2u;
    const uint64_t out_bytes = 1024u * 2u;
    const uint64_t n_obuf = (n_col > 1u) ? 2u : 1u;
    const uint64_t n_obuf_bytes = n_obuf * out_bytes;
    const uint64_t per_rt = act_bytes + n_obuf_bytes;
    const uint64_t wall = n_col * n_dot * 1024u * 2u;
    const uint64_t stage_bytes = (uint64_t) hex_align_up((size_t) kp->patch_stride * 32u * 2u, 128u);
    const uint32_t rt_per_row = kp->OW / 32u;
    const uint64_t n_tiles_all64 = ((uint64_t) kp->total_rows + 31u) / 32u;
    const uint32_t row_w = (in_layout == 2u) ? kp->IW / 2u : kp->IW;
    const uint64_t slot_data = (uint64_t) hex_align_up((size_t) kp->IC * row_w * 2u, 128u);
    const uint64_t slot_bytes = 128u + slot_data + 128u;
    const uint64_t zdata = (uint64_t) hex_align_up(((size_t) row_w + 64u) * 2u, 128u);
    const uint64_t zero_row_bytes = 128u + zdata + 128u;

    if (per_rt == 0u || wall == 0u || n_tiles_all64 > 0xffffffffull ||
        slot_bytes > 0xffffffffull || zero_row_bytes > 0xffffffffull ||
        per_rt > 0xffffffffull || wall > 0xffffffffull || stage_bytes > 0xffffffffull) {
        return false;
    }
    const uint32_t n_tiles_all = (uint32_t) n_tiles_all64;

    uint32_t n_pack_threads = kp->n_threads > 0u ? kp->n_threads : 1u;
    if (n_pack_threads > ctx_n_threads) {
        n_pack_threads = ctx_n_threads;
    }
    if (n_pack_threads == 0u) {
        return false;
    }

    const uint64_t avail = vtcm_size > (size_t) (wall + 128u)
                         ? (uint64_t) vtcm_size - wall - 128u : 0u;
    if (avail < stage_bytes + 256u) {
        return false;
    }

    uint64_t S = (in_layout == 1u) ? 4u : 3u;
    uint64_t fixed = 0u;
    uint64_t max_rt = 0u;
    uint64_t K = 0u;
    for (int iter = 0; iter < 8; iter++) {
        const uint64_t rz = S * slot_bytes + zero_row_bytes;
        const uint64_t rz_aligned = (rz + HTP_CONV2DHMX_HMX_TILE_ALIGN - 1u) &
                                    ~(uint64_t) (HTP_CONV2DHMX_HMX_TILE_ALIGN - 1u);
        fixed = 256u + zero_row_bytes + S * slot_bytes + (rz_aligned - rz);
        if (in_layout == 1u) {
            fixed += (uint64_t) (n_pack_threads - 1u) * 4096u;
        }
        max_rt = (avail > fixed)
               ? MIN((avail - fixed) / per_rt, (uint64_t) n_tiles_all) : 0u;
        if (max_rt == 0u) {
            break;
        }
        K = (max_rt + (uint64_t) rt_per_row - 1u) / (uint64_t) rt_per_row;
        const uint64_t Sneed = (in_layout == 1u) ? (K + 3u) : (K / 2u + 3u);
        if (Sneed > S) {
            S = Sneed;
        } else {
            break;
        }
    }
    {
        const uint64_t rz = S * slot_bytes + zero_row_bytes;
        const uint64_t rz_aligned = (rz + HTP_CONV2DHMX_HMX_TILE_ALIGN - 1u) &
                                    ~(uint64_t) (HTP_CONV2DHMX_HMX_TILE_ALIGN - 1u);
        fixed = 256u + zero_row_bytes + S * slot_bytes + (rz_aligned - rz);
        if (in_layout == 1u) {
            fixed += (uint64_t) (n_pack_threads - 1u) * 4096u;
        }
    }
    max_rt = (avail > fixed)
           ? MIN((avail - fixed) / per_rt, (uint64_t) n_tiles_all) : 0u;
    if (max_rt < 2u || S > 128u) {
        return false;
    }
    K = (max_rt + (uint64_t) rt_per_row - 1u) / (uint64_t) rt_per_row;
    const uint64_t Sneed_final = (in_layout == 1u) ? (K + 3u) : (K / 2u + 3u);
    if (S < Sneed_final) {
        return false;
    }
    const uint64_t total_used = wall + fixed + max_rt * per_rt;
    if (total_used > 0xffffffffull || total_used + 128u > (uint64_t) vtcm_size) {
        return false;
    }

    L->wall_bytes = (uint32_t) wall;
    L->slot_bytes = (uint32_t) slot_bytes;
    L->zero_row_bytes = (uint32_t) zero_row_bytes;
    L->ring_slots = (uint32_t) S;
    L->per_rt_bytes = (uint32_t) per_rt;
    L->fixed_bytes = (uint32_t) fixed;
    L->max_rt = (uint32_t) max_rt;
    L->rt_per_row = rt_per_row;
    L->n_tiles_all = n_tiles_all;
    L->Kmax = (uint32_t) K;
    L->slot_data_bytes = (uint32_t) slot_data;
    L->zero_data_bytes = (uint32_t) zdata;
    L->stage_bytes = (uint32_t) stage_bytes;
    L->total_bytes = (uint32_t) total_used;
    L->n_pack_threads = n_pack_threads;
    L->in_layout = in_layout;
    return true;
}

int op_conv_2d_hmx(struct htp_ops_context * octx);

#endif /* HTP_CONV2DHMX_OPS_H */
