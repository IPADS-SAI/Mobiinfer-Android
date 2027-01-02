#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_perf.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <stdint.h>
#include <string.h>

#include "dma-queue.h"
#include "hvx-utils.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-vtcm.h"
#include "htp-tensor.h"
#include <stdlib.h>
#include "work-queue.h"
#include "hmx-utils.h"
#include "hmx-queue.h"
#include "hmx-fa-kernels.h"
#include "conv2dhmx-ops.h"

// HMX direct conv: build the patch rows in VTCM, multiply with HMX.
// Rationale: devdocs/06-perf-profile.md 100 (im2col costs 40.8 GB of DDR) and
// 107.6 (a pure-HVX conv is 67x slower than im2col+HMX).

#define CV_TILE_ROWS 32
#define CV_TILE_COLS 32
#define CV_TILE_ELMS 1024

struct htp_conv2dhmx_ctx {
    const struct htp_conv2dhmx_kernel_params * kp;
    const float *  src;    // [W][H][IC]
    const float *  wf32;   // weight when f32 (32-bit VA only; NULL when extended)
    const __fp16 * w16;    // weight when f16 (32-bit VA only; NULL when extended)
    dma_addr_t     w_addr; // full 32/40-bit DMA address of weight tensor
    bool           w_is_f16;
    float *        dst;    // [OW][OH][OC]

    uint8_t * vtcm_act;    // [n_dot_tiles][1024] fp16 patch tiles
    uint8_t * vtcm_w;      // [n_dot_tiles][1024] fp16 weight tiles
    uint8_t * vtcm_out;    // one 32x32 fp16 result tile
    uint8_t * vtcm_stage;  // row-major staging for interleave (act or weight)
    void *    vtcm_scales; // 256 B identity column-scale tile for HMX
    int       dump_tiles;
    uint32_t  act_dma;     // effective activation DMA mask (0 = direct packer)
    uint8_t * act_dma_stage; // [n_pack_threads][2][slot_bytes] in the producer slab
    size_t    act_dma_slot;  // bytes per staging slot
    bool      failed;      // set when the HMX queue could not accept a job
    uint32_t  total_tiles;
    uint32_t  tiles_per_thread;
    uint32_t  stride_per_thread;   // bytes between workers' VTCM slabs
    uint32_t  vtcm_wall_bytes;     // size of the shared weight-tile region
    uint32_t  max_row_tiles;       // row tiles accumulated per HMX pass
    struct htp_context * ctx;
    uint32_t n_pack_threads;
    uint32_t n_store_threads;      // work_queue width for the output store pass
    hmx_queue_t hmx_q;
};

static inline float cv_weight_at(const struct htp_conv2dhmx_ctx * c,
                                 const struct htp_conv2dhmx_kernel_params * kp,
                                 uint32_t kw, uint32_t kh, uint32_t ic, uint32_t oc) {
    // ggml: kw + KW*(kh + KH*(ic + IC*oc))
    const size_t i = (size_t) kw + (size_t) kp->KW * (kh + (size_t) kp->KH * (ic + (size_t) kp->IC * oc));
    return c->w16 ? (float) c->w16[i] : c->wf32[i];
}

static inline float cv_input_at(const struct htp_conv2dhmx_ctx * c,
                                const struct htp_conv2dhmx_kernel_params * kp,
                                int32_t ih, int32_t iw, uint32_t ic) {
    if (ih < 0 || ih >= (int32_t) kp->IH || iw < 0 || iw >= (int32_t) kp->IW) {
        return 0.0f;
    }
    return c->src[((size_t) ic * kp->IH + ih) * kp->IW + iw];
}

// Copy the 32 weight rows of one output-channel tile from DRAM into a row-major
// VTCM staging buffer, via the DMA engine when the weights are already F16.
//
// Why DMA: measured on device (IC=OC=512, 3x3, F16, 32x32), the CPU memcpy form
// of this copy cost ~5.53 ms of the ~5.81 ms weight-pack phase -- about 814 MB/s,
// far below DDR bandwidth, because it issues ~59万 load/store instructions that no
// hardware prefetch or pipelining hides. The matmul path (matmul-ops.c) never
// copies weights on the CPU for the same reason: it hands DRAM->VTCM to
// dma_queue_push and only repacks inside VTCM.
//
// The 32 rows are laid out so the whole tile is describable by one descriptor:
// source rows are kv apart, destination rows patch_stride apart, each row kv
// bytes. When kv == patch_stride (K a multiple of 64, which every 3x3 VAE conv
// with IC=512/256/128/64 satisfies) all three strides are equal, so this lands on
// dma_queue_push's contiguous fast path. F32 weights cannot use DMA: the hardware
// does not convert types, so that case stays on the CPU.
static bool cv_copy_weight_rows_dma(dma_queue * dma_q,
                                    __fp16 * restrict stage,
                                    const struct htp_conv2dhmx_ctx * c,
                                    const struct htp_conv2dhmx_kernel_params * kp,
                                    uint32_t oc0) {
    const uint32_t kv      = kp->k_valid;
    const uint32_t n_lanes = MIN(CV_TILE_COLS, kp->OC - oc0);

    // Rows past the end of the output channels must read as zero. Only the tail
    // tile can have them, and the staging buffer is reused across tiles, so this
    // has to be a real memset rather than an assumption about prior contents.
    if (n_lanes < CV_TILE_COLS) {
        memset(stage + (size_t) n_lanes * kp->patch_stride, 0,
               (size_t) (CV_TILE_COLS - n_lanes) * kp->patch_stride * sizeof(__fp16));
    }

    const size_t row_bytes = (size_t) kv * sizeof(__fp16);
    const size_t dst_stride = (size_t) kp->patch_stride * sizeof(__fp16);
    // dma_queue_push returns false when the ring is full; unlike memcpy it is not
    // guaranteed to accept the descriptor. Flushing and retrying is the pattern
    // dma-copy.h uses.
    // Bound the retry: a ring that keeps refusing would otherwise spin here with
    // the HMX queue stalled, which reads on the host as a dead session.
    bool queued = true;
    uint32_t retries = 0;
    const dma_addr_t w_base = c->w_addr + (dma_addr_t) oc0 * kv * sizeof(__fp16);
    while (!dma_queue_push(dma_q,
                           dma_make_data(stage, w_base),
                           dst_stride, row_bytes, row_bytes, n_lanes)) {
        dma_queue_flush(dma_q);
        if (++retries > 1024) {
            // Extended weights have no CPU address. Never consume stale staging rows.
            if (!c->w16) {
                return false;
            }
            queued = false;
            for (uint32_t lane = 0; lane < n_lanes; lane++) {
                memcpy(stage + (size_t) lane * kp->patch_stride,
                       c->w16 + (size_t) (oc0 + lane) * kv, row_bytes);
            }
            break;
        }
    }

    // Rows are copied at the real K, so a padded tail left over from a previous
    // tile would corrupt the dot product; zero it while the DMA is in flight.
    if (kp->patch_stride > kv) {
        for (uint32_t lane = 0; lane < n_lanes; lane++) {
            memset(stage + (size_t) lane * kp->patch_stride + kv, 0,
                   (size_t) (kp->patch_stride - kv) * sizeof(__fp16));
        }
    }
    if (queued) {
        dma_queue_pop(dma_q);
    }
    return true;
}

// Build [n_col_tiles][n_dot_tiles][1024] fp16 weight tiles for oc0..oc0+31.
// Stages F32 weights through VTCM via DMA when the kernel resides in an
// extended (DMA64) buffer so 40-bit addresses are never dereferenced directly.
static void cv_build_weight_tiles(dma_queue * dma_q,
                                  __fp16 * restrict tiles,
                                  float * restrict f32_scratch,
                                  const struct htp_conv2dhmx_ctx * c,
                                  const struct htp_conv2dhmx_kernel_params * kp,
                                  uint32_t oc0) {
    const uint32_t OC = kp->OC;
    for (uint32_t lane = 0; lane < CV_TILE_COLS; lane++) {
        const uint32_t oc = oc0 + lane;
        __fp16 * dst = tiles + (size_t) lane * kp->patch_stride;
        if (oc >= OC) {
            memset(dst, 0, (size_t) kp->patch_stride * sizeof(__fp16));
            continue;
        }
        // The weight rows in DRAM are packed at the real K (k_valid), so the
        // padded tail of the staging row must be zeroed explicitly.
        const uint32_t kv = kp->k_valid;
        if (c->w_is_f16) {
            if (c->w16) {
                memcpy(dst, c->w16 + (size_t) oc * kv, (size_t) kv * sizeof(__fp16));
            } else {
                dma_sync_read(dma_q, dst, c->w_addr + (dma_addr_t) oc * kv * sizeof(__fp16), (size_t) kv * sizeof(__fp16));
            }
            if (kp->patch_stride > kv) {
                memset(dst + kv, 0, (size_t) (kp->patch_stride - kv) * sizeof(__fp16));
            }
            continue;
        }
        for (uint32_t k = 0; k < kv; k += 64) {
            const uint32_t n = MIN(64u, kv - k);
            const float * src;
            if (c->wf32) {
                src = c->wf32 + (size_t) oc * kv + k;
            } else {
                const dma_addr_t addr = c->w_addr + ((dma_addr_t) oc * kv + k) * sizeof(float);
                dma_sync_read(dma_q, f32_scratch, addr, (size_t) n * sizeof(float));
                src = f32_scratch;
            }
            if (n == 64) {
                hvx_vmem(dst + k) = hvx_vec_f32_to_f16(hvx_vmemu(src), hvx_vmemu(src + 32));
            } else {
                for (uint32_t j = 0; j < n; j++) dst[k + j] = (__fp16) src[j];
                for (uint32_t j = n; j < 64; j++) dst[k + j] = (__fp16) 0.0f;
            }
        }
        if (kp->patch_stride > kv) {
            memset(dst + kv, 0, (size_t) (kp->patch_stride - kv) * sizeof(__fp16));
        }

    }
}

// Build [n_dot_tiles][1024] fp16 activation tiles for 32 patch rows.
static void cv_build_act_tiles(__fp16 * restrict tiles,
                               const struct htp_conv2dhmx_ctx * c,
                               const struct htp_conv2dhmx_kernel_params * kp,
                               uint32_t row0, uint32_t rows) {
    const uint32_t IC = kp->IC, KH = kp->KH, KW = kp->KW;
    const uint32_t OW = kp->OW, OH = kp->OH;

    // The staging buffer always describes a full 32-row tile, and HMX reads all
    // 32 rows. Rows past the end of the output grid must therefore be zeroed
    // explicitly: a partial tile would otherwise hand HMX whatever the previous
    // batch left in VTCM, which lands in the output as a huge garbage value
    // rather than as an obvious out-of-range read.
    for (uint32_t lane = rows; lane < CV_TILE_ROWS; lane++) {
        __fp16 * dst = tiles + (size_t) lane * kp->patch_stride;
        for (uint32_t k = 0; k < kp->patch_stride; k++) {
            dst[k] = (__fp16) 0.0f;
        }
    }

    for (uint32_t lane = 0; lane < rows; lane++) {
        const uint32_t r = row0 + lane;
        if (r >= kp->total_rows) {
            break;
        }
        const uint32_t ow = r % OW;
        const uint32_t oh = (r / OW) % OH;
        const uint32_t n  = r / (OW * OH);
        const float * batch = c->src + (size_t) n * IC * kp->IH * kp->IW;

        // ggml stores the activation as [W][H][IC][N], and ne[0] is the
        // lowest, most contiguous dimension, so the flat index is
        // ((n*IC + ic)*IH + ih)*IW + iw: W is contiguous, then H, then C.
        // The patch column k must match the weight's own k ordering, which for
        // a kernel tensor of ne = [KW, KH, IC, OC] is
        // kw + KW*(kh + KH*ic), i.e. a stride of KW*KH per input channel.
        for (uint32_t kh = 0; kh < KH; kh++) {
            const int32_t ih = (int32_t) oh * kp->stride + (int32_t) kh - kp->pad;
            const bool ih_ok = (ih >= 0) && (ih < (int32_t) kp->IH);
            for (uint32_t kw = 0; kw < KW; kw++) {
                const int32_t iw = (int32_t) ow * kp->stride + (int32_t) kw - kp->pad;
                const bool ok = ih_ok && (iw >= 0) && (iw < (int32_t) kp->IW);
                __fp16 * dst = tiles + (size_t) lane * kp->patch_stride + kw + KW * kh;
                if (!ok) {
                    for (uint32_t ic = 0; ic < IC; ic++) {
                        dst[(size_t) ic * KW * KH] = (__fp16) 0.0f;
                    }
                    continue;
                }
                // Stride IH*IW between channels: this walk is channel-outer by
                // necessity, because C is the *least* contiguous axis of a
                // [W][H][C] tensor. Vectorising the ic loop would need a gather.
                const float * src = batch + (size_t) ih * kp->IW + iw;
                for (uint32_t ic = 0; ic < IC; ic++) {
                    dst[(size_t) ic * KW * KH] = (__fp16) src[(size_t) ic * kp->IH * kp->IW];
                }
            }
        }
    }
}

struct cv_seg {
    uint32_t lane, length, n, oh, ow;
};

// Gather the 32-pixel activation vector for one tap (ic, kh, kw) across the 32
// output pixels that start at (n, oh, ow). This is the pixel dimension of the
// patch, which is the HMX B operand: W is contiguous in the [W][H][IC]
// activation, so an interior tile is one vector load and needs no transpose.
// The caller tracks (ic, kh, kw) incrementally so the hot loop has no integer
// division by the runtime KH*KW/KW.
static inline HVX_Vector cv_gather_tap(const struct htp_conv2dhmx_ctx * c,
                                       uint32_t ic, uint32_t kh, uint32_t kw,
                                       uint32_t rows, uint32_t row0,
                                       uint32_t ow, uint32_t oh, uint32_t n,
                                       float * edge, const struct cv_seg * segments,
                                       uint32_t n_segments) {
    const struct htp_conv2dhmx_kernel_params * kp = c->kp;
    const HVX_Vector zero = Q6_V_vzero();
    const int32_t ih = (int32_t) (oh * kp->stride + kh) - kp->pad;
    const int32_t iw = (int32_t) (ow * kp->stride + kw) - kp->pad;
    if (rows == 32 && kp->stride == 1 && ow + 32 <= kp->OW &&
        ih >= 0 && ih < (int32_t) kp->IH && iw >= 0 && iw + 32 <= (int32_t) kp->IW) {
        return hvx_vmemu(c->src + (((size_t) n * kp->IC + ic) * kp->IH + ih) * kp->IW + iw);
    }
    if (kp->stride == 1 && ow + rows <= kp->OW) {
        if (ih < 0 || ih >= (int32_t) kp->IH) {
            return zero;
        }
        memset(edge, 0, 32 * sizeof(float));
        const int32_t first = iw < 0 ? -iw : 0;
        const int32_t last = MIN((int32_t) rows, (int32_t) kp->IW - iw);
        if (last > first) {
            const float * src = c->src + (((size_t) n * kp->IC + ic) * kp->IH + ih) * kp->IW + (iw + first);
            memcpy(edge + first, src, (size_t) (last - first) * sizeof(float));
        }
        return hvx_vmem(edge);
    }
    if (kp->stride == 1) {
        memset(edge, 0, 32 * sizeof(float));
        for (uint32_t s = 0; s < n_segments; s++) {
            const int32_t y = (int32_t) (segments[s].oh + kh) - kp->pad;
            if (y < 0 || y >= (int32_t) kp->IH) {
                continue;
            }
            const int32_t x = (int32_t) (segments[s].ow + kw) - kp->pad;
            const int32_t first = x < 0 ? -x : 0;
            const int32_t last = MIN((int32_t) segments[s].length, (int32_t) kp->IW - x);
            if (last > first) {
                const float * src = c->src +
                    (((size_t) segments[s].n * kp->IC + ic) * kp->IH + y) * kp->IW + (x + first);
                memcpy(edge + segments[s].lane + first, src, (size_t) (last - first) * sizeof(float));
            }
        }
        return hvx_vmem(edge);
    }
    for (uint32_t r = 0; r < 32; r++) {
        float value = 0.0f;
        if (r < rows) {
            const uint32_t m = row0 + r;
            const uint32_t bn = m / (kp->OW * kp->OH);
            const int32_t y = (int32_t) (((m / kp->OW) % kp->OH) * kp->stride + kh) - kp->pad;
            const int32_t x = (int32_t) ((m % kp->OW) * kp->stride + kw) - kp->pad;
            if (y >= 0 && y < (int32_t) kp->IH && x >= 0 && x < (int32_t) kp->IW) {
                value = c->src[(((size_t) bn * kp->IC + ic) * kp->IH + y) * kp->IW + x];
            }
        }
        edge[r] = value;
    }
    return hvx_vmem(edge);
}

// Build the [n_dot_tiles][1024] fp16 patch tiles as the HMX B operand for the 32
// output pixels at row0. The B tile layout is, per 32-k window, 16 vectors where
// vector i holds the interleaved f16 pair (k=2i, k=2i+1) across the 32 pixel
// lanes - exactly what hmx_interleave_rows_to_tiles produces for a [pixel][k]
// row-major matrix, but gathered directly from the row-contiguous activation so
// there is no 32x32 transpose.
static void cv_pack_act_tiles(__fp16 * restrict tiles,
                              const struct htp_conv2dhmx_ctx * c,
                              uint32_t row0, uint32_t rows) {
    const struct htp_conv2dhmx_kernel_params * kp = c->kp;
    const uint32_t ow = row0 % kp->OW;
    const uint32_t oh = (row0 / kp->OW) % kp->OH;
    const uint32_t n = row0 / (kp->OW * kp->OH);
    const HVX_Vector zero = Q6_V_vzero();
    float edge[32] __attribute__((aligned(128)));
    struct cv_seg segments[32];
    uint32_t n_segments = 0;
    if (kp->stride == 1 && ow + rows > kp->OW) {
        uint32_t cursor = row0;
        uint32_t remaining = rows;
        while (remaining) {
            const uint32_t col = cursor % kp->OW;
            const uint32_t length = MIN(remaining, kp->OW - col);
            segments[n_segments].lane = rows - remaining;
            segments[n_segments].length = length;
            segments[n_segments].n = cursor / (kp->OW * kp->OH);
            segments[n_segments].oh = (cursor / kp->OW) % kp->OH;
            segments[n_segments].ow = col;
            n_segments++;
            cursor += length;
            remaining -= length;
        }
    }

    // One HVX vector per k-pair; 16 vectors per 1024-element tile. Taps are
    // walked in the weight's k order (ic outer, then kh, then kw) and paired
    // incrementally, so the hot path costs no division by the runtime kernel
    // geometry and the common full-tile interior case is a plain vector load.
    HVX_Vector * restrict outv = (HVX_Vector *) tiles;
    const uint32_t n_pairs = kp->n_dot_tiles * 16;

    // A row tile is interior when all 32 pixels lie in one output row, every
    // tap lands fully inside the input, and no wrap/edge handling is needed.
    const bool interior = rows == 32 && kp->stride == 1 && ow + 32 <= kp->OW &&
                          ow >= kp->pad && ow + 32 + kp->KW - 1 - kp->pad <= kp->IW &&
                          oh >= kp->pad && oh + kp->KH - 1 - kp->pad < kp->IH;

    // Second fast path: a full 32-lane run of the output grid is one contiguous
    // run of the input plane whenever the input row stride equals the output row
    // stride (`IW == OW`), so every tap is a single `hvx_vmemu` at a fixed offset
    // from the run -- no per-tap memset/memcpy. This is exactly the geometry of
    // every padded VAE 3x3 (pad 1 -> IW == OW) and it covers the tiles the
    // interior test rejects: the last 32-pixel run of a row, rows that are not a
    // multiple of 32 wide, and runs that wrap onto the next output row (whose
    // continuation is the next row's pixels, which is what the scalar store and
    // `cv_gather_tap`'s segment walk already produce there).
    //
    // Lanes whose own tap lands outside the input are ANDed with a per-(kh,kw)
    // lane mask of +0.0f before the f32->f16 conversion. The generic path zeroes
    // exactly those lanes (memset + clipped memcpy / segment bounds) and leaves
    // every other lane byte-identical, so masking here changes no packed byte.
    // A tap whose 32 lanes are all outside the input (the vertical padding rows
    // above/below the plane) already is the zero vector in the generic path, so
    // it skips the load entirely and is exempt from the load-window bound. Every
    // tap that does load keeps its whole 32-lane window inside the channel plane,
    // so the load is in bounds even though its value is discarded for masked lanes.
    const uint32_t KHW = kp->KH * kp->KW;
    const uint32_t own0 = row0 % (kp->OW * kp->OH);
    bool masked = rows == 32 && kp->stride == 1 && kp->IW == kp->OW && KHW <= 16 &&
                  own0 + 31 < kp->OW * kp->OH;
    int32_t   tap_off[16];
    HVX_Vector tap_mask[16];
    bool      tap_need[16];
    bool      tap_zero[16];
    bool      any_zero = false;
    if (masked) {
        const uint32_t W = kp->OW;
        uint32_t n_need = 0;
        uint32_t ly = own0 / W;
        uint32_t lx = own0 - ly * W;
        bool win = true;
        for (uint32_t t = 0; t < KHW; t++) {
            const uint32_t kh = t / kp->KW, kw = t - kh * kp->KW;
            const int32_t dy = (int32_t) kh - (int32_t) kp->pad;
            const int32_t dx = (int32_t) kw - (int32_t) kp->pad;
            uint32_t bits[32] __attribute__((aligned(128)));
            uint32_t y = ly, x = lx;
            bool ok_any = false, ok_all = true;
            for (uint32_t j = 0; j < 32; j++) {
                const int32_t yy = (int32_t) y + dy;
                const int32_t xx = (int32_t) x + dx;
                const bool ok = yy >= 0 && yy < (int32_t) kp->IH &&
                                xx >= 0 && xx < (int32_t) kp->IW;
                bits[j] = ok ? 0xFFFFFFFFu : 0u;
                ok_any |= ok;
                ok_all &= ok;
                if (++x == W) { x = 0; y++; }
            }
            tap_off[t] = dy * (int32_t) W + dx;
            tap_zero[t] = !ok_any;
            tap_need[t] = ok_any && !ok_all;
            if (!ok_any) {
                any_zero = true;
                continue;
            }
            if (tap_need[t]) {
                tap_mask[t] = hvx_vmem(bits);
                n_need++;
            }
            const int64_t start = (int64_t) own0 + (int64_t) tap_off[t];
            if (start < 0 || start + 31 >= (int64_t) kp->IH * kp->IW) {
                win = false;
            }
        }
        // Every tap that loads (`ok_any`) was checked above to keep its
        // 32-lane `hvx_vmemu` window inside the channel plane, which also keeps
        // it inside a single channel plane since the run wraps `x -> 0, y++`.
        // All-padding taps skip the load entirely and are exempt; they also do
        // not count in `n_need`, which counts only partially masked taps.
        //
        // The masked taps are allowed to be all but the two extreme ones
        // (n_need <= KHW-2, written as `n_need + 2u <= KHW` so KHW<2 does not
        // underflow). A plain "strict minority" bound would reject the
        // row-wrapping tiles this path exists for: they have 6/9 or 7/9 taps
        // masked, and `interior` can never serve them because the run wraps
        // `x -> 0, y++` past the row end. A tile spanning both vertical borders
        // is not worth a second mask level; the `+2` keeps it generic. A 1x1
        // kernel (KHW == 1) has no masked taps (n_need == 0), so the `+2` form
        // also rejects it and those tiles stay on the generic gather path.
        masked = win && n_need + 2u <= KHW;
    }

    uint32_t k = 0;
    HVX_Vector v_even = zero;
    if (interior) {
        // The k&1 parity test is pure overhead here: it only decides, per tap,
        // whether the tap opens or closes a (even, odd) pair, and every pair is
        // consumed in tap order regardless. Emitting one pair per iteration
        // removes the branch and the v_even carry from the hot loop and keeps the
        // pairing -- and therefore the fp16 bytes -- identical. Odd KW carries
        // the dangling tap into the next row, which is the same sequence the
        // per-tap form produces; odd k_valid is closed with a zero below.
        const float * base = c->src + (size_t) n * kp->IC * kp->IH * kp->IW;
        bool pending = false;
        for (uint32_t ic = 0; ic < kp->IC; ic++) {
            const float * plane = base + (size_t) ic * kp->IH * kp->IW;
            for (uint32_t kh = 0; kh < kp->KH; kh++) {
                const float * row = plane + (size_t) (oh + kh - kp->pad) * kp->IW + (ow - kp->pad);
                uint32_t kw = 0;
                if (pending) {
                    outv[k >> 1] = hvx_vec_f32_to_f16_shuff(v_even, hvx_vmemu(row));
                    pending = false;
                    kw = 1;
                    k++;
                }
                for (; kw + 1 < kp->KW; kw += 2) {
                    const HVX_Vector v0 = hvx_vmemu(row + kw);
                    const HVX_Vector v1 = hvx_vmemu(row + kw + 1);
                    outv[k >> 1] = hvx_vec_f32_to_f16_shuff(v0, v1);
                    k += 2;
                }
                if (kw < kp->KW) {
                    v_even = hvx_vmemu(row + kw);
                    pending = true;
                    k++;
                }
            }
        }
    } else if (masked) {
        // Same tap order (ic, kh, kw) and same (even, odd) pairing as the generic
        // path, so the fp16 bytes are identical; only the address walk differs.
        const float * base = c->src + (size_t) n * kp->IC * kp->IH * kp->IW + own0;
        if (!any_zero) {
            for (uint32_t ic = 0; ic < kp->IC; ic++) {
                const float * plane = base + (size_t) ic * kp->IH * kp->IW;
                for (uint32_t t = 0; t < KHW; t++, k++) {
                    HVX_Vector v = hvx_vmemu(plane + tap_off[t]);
                    if (tap_need[t]) {
                        v = Q6_V_vand_VV(v, tap_mask[t]);
                    }
                    if (k & 1) {
                        outv[k >> 1] = hvx_vec_f32_to_f16_shuff(v_even, v);
                    } else {
                        v_even = v;
                    }
                }
            }
        } else {
            // Tiles with all-padding taps (top/bottom rows): those taps are
            // the zero vector, so skip their load and the window test above.
            for (uint32_t ic = 0; ic < kp->IC; ic++) {
                const float * plane = base + (size_t) ic * kp->IH * kp->IW;
                for (uint32_t t = 0; t < KHW; t++, k++) {
                    HVX_Vector v = zero;
                    if (!tap_zero[t]) {
                        v = hvx_vmemu(plane + tap_off[t]);
                        if (tap_need[t]) {
                            v = Q6_V_vand_VV(v, tap_mask[t]);
                        }
                    }
                    if (k & 1) {
                        outv[k >> 1] = hvx_vec_f32_to_f16_shuff(v_even, v);
                    } else {
                        v_even = v;
                    }
                }
            }
        }
    } else {
        for (uint32_t ic = 0; ic < kp->IC; ic++) {
            for (uint32_t kh = 0; kh < kp->KH; kh++) {
                for (uint32_t kw = 0; kw < kp->KW; kw++, k++) {
                    const HVX_Vector v = cv_gather_tap(c, ic, kh, kw, rows, row0,
                                                       ow, oh, n, edge, segments, n_segments);
                    if (k & 1) {
                        outv[k >> 1] = hvx_vec_f32_to_f16_shuff(v_even, v);
                    } else {
                        v_even = v;
                    }
                }
            }
        }
    }
    // Odd k_valid: pair the last real tap with zero.
    uint32_t n_written = (k + 1u) >> 1;
    if (k & 1) {
        outv[k >> 1] = hvx_vec_f32_to_f16_shuff(v_even, zero);
    }
    // Zero every pair past the real taps (the K padding up to a 64 multiple).
    for (uint32_t p = n_written; p < n_pairs; p++) {
        outv[p] = zero;
    }
}

struct cv_pack_job {
    struct htp_conv2dhmx_ctx * c;
    __fp16 * act;
    uint32_t batch;
    uint32_t count;
};

static void cv_pack_worker(unsigned int nth, unsigned int ith, void * data) {
    struct cv_pack_job * j = (struct cv_pack_job *) data;
    const struct htp_conv2dhmx_kernel_params * kp = j->c->kp;
    for (uint32_t i = ith; i < j->count; i += nth) {
        const uint32_t row0 = (j->batch + i) * 32;
        __fp16 * base = j->act + (size_t) i * kp->n_dot_tiles * 1024;
        // cv_pack_act_tiles() writes every tile vector, zeroing the taps past
        // k_valid, so no stale VTCM can reach the dot product.
        cv_pack_act_tiles(base, j->c, row0, MIN(32, kp->total_rows - row0));
    }
}

struct cv_hmx_job {
    __fp16 * act;        // [n_row_tiles][n_dot][1024] patch-row tiles (B operand)
    __fp16 * wtile;      // [n_dot][1024] one output-channel tile (A operand)
    __fp16 * otile;      // [n_row_tiles][1024] results, [32 cout][32 pixels] per tile
    void *   scales;     // HMX column scales (identity), 256 B aligned
    uint32_t n_dot;
    uint32_t n_row_tiles;
};

static void conv2d_hmx_dot_worker(void * data) {
    struct cv_hmx_job * j = (struct cv_hmx_job *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)(uintptr_t) j->scales));

    const uint32_t n_loops = j->n_dot / 32;
    const uint32_t rem     = j->n_dot % 32;
    const size_t   dot_stride = (size_t) j->n_dot * CV_TILE_ELMS;

    // Pixels are now the HMX "weight" (B) operand and weights the "activation"
    // (A) operand, so the accumulator tile is [32 output channels][32 pixels].
    for (uint32_t r = 0; r < j->n_row_tiles; r++) {
        const __fp16 * row_tiles = j->wtile;      // A: 32 cout x k
        const __fp16 * col_tiles = j->act + r * dot_stride;  // B: 32 pixels x k

        asm volatile(HMX_CLRACC_F16());
        for (uint32_t l = 0; l < n_loops; l++) {
            asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
                         :
                         : "r"(65535), "r"(row_tiles), "r"(col_tiles));
            row_tiles += 32 * CV_TILE_ELMS;
            col_tiles += 32 * CV_TILE_ELMS;
        }
        if (rem > 0) {
            const uint32_t range = 2048u * rem - 1u;
            asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
                         :
                         : "r"(range), "r"(row_tiles), "r"(col_tiles));
        }
        asm volatile(HMX_STORE_AFTER_F16("%0", "%1")
                     :
                     : "r"((unsigned int)(uintptr_t)(j->otile + r * CV_TILE_ELMS)), "r"(0)
                     : "memory");
    }
}

struct cv_store_job {
    struct htp_conv2dhmx_ctx * c;
    const __fp16 * otile;   // [n_row_tiles][1024] this col tile's HMX results
    uint32_t batch;         // first row-tile index of this HMX pass
    uint32_t rt_n;          // row tiles in this pass
    uint32_t oc0;           // first output channel of this col tile
};

// Write one row tile's [32 cout][32 pixels] result into dst. This is the exact
// store body that used to run inline; pulled out so the (read-only) otile can
// be drained by several threads at once.
static void cv_store_row_tile(struct htp_conv2dhmx_ctx * c, const __fp16 * ot,
                              uint32_t tile, uint32_t oc0) {
    const struct htp_conv2dhmx_kernel_params * kp = c->kp;
    const uint32_t OC = kp->OC, OH = kp->OH, OW = kp->OW;
    const uint32_t row0 = tile * CV_TILE_ROWS;
    const uint32_t rows = MIN(CV_TILE_ROWS, kp->total_rows - row0);

    if (row0 / (OH * OW) == (row0 + rows - 1) / (OH * OW)) {
        // Swapped operands make the accumulator [32 cout][32 pixels],
        // HMX-interleaved so vector v holds cout rows 2v and 2v+1. Only
        // a halfword deinterleave is needed, no 32x32 transpose.
        HVX_Vector matrix[32] __attribute__((aligned(128)));
        // HP->SP widen. The HMX accumulator is fp16, so the only mathematically
        // correct f32 value is the exact widen of the halfword. `vmpy(hf,1.0)`
        // yields a qf32-style result whose mantissa may carry bits below the
        // fp16 grid; whether the compiler emits the extra `vconv sf,qf32` that
        // clears them depends on code shape (the big inline loop kept it, this
        // out-of-line worker did not -> +1..+32 ulp). Mask the low 13 mantissa
        // bits explicitly so the store is bit-identical regardless of lowering,
        // without changing the arithmetic (each fp16 value has <=10 mantissa
        // bits, so the masked value is the exact f32 representation of it).
        const HVX_Vector f16_grid = Q6_V_vsplat_R(0xFFFFE000u);
        for (uint32_t r = 0; r < 16; r++) {
            const HVX_VectorPair pair = hvx_vec_f16_to_f32_shuff(hvx_vmem(ot + r * 64));
            matrix[2 * r + 0] = Q6_V_vand_VV(Q6_V_lo_W(pair), f16_grid);
            matrix[2 * r + 1] = Q6_V_vand_VV(Q6_V_hi_W(pair), f16_grid);
        }
        const uint32_t n = row0 / (OH * OW);
        const uint32_t pos = row0 % (OH * OW);
        for (uint32_t l = 0; l < MIN(32, OC - oc0); l++) {
            float * dst = c->dst + ((size_t) n * OC + oc0 + l) * OH * OW + pos;
            hvx_vec_store_u(dst, rows * sizeof(float), matrix[l]);
        }
        return;
    }
    for (uint32_t lane = 0; lane < rows; lane++) {
        const uint32_t r = row0 + lane;
        const uint32_t ow_i = r % OW;
        const uint32_t oh_i = (r / OW) % OH;
        const uint32_t n_i  = r / (OW * OH);
        float * dpx = c->dst + ((size_t) n_i * OC * OH * OW)
                            + (size_t) oh_i * OW + ow_i;
        for (uint32_t l = 0; l < CV_TILE_COLS; l++) {
            const uint32_t oc = oc0 + l;
            if (oc >= OC) break;
            // [32 cout][32 pixels], interleaved pair per vector: vector
            // l/2 holds couts 2*(l/2) and 2*(l/2)+1 at halfword stride 2.
            const size_t oidx = (size_t) (l >> 1) * 64 + (size_t) lane * 2 + (l & 1);
            dpx[(size_t) oc * OH * OW] = (float) ot[oidx];
        }
    }
}

static void cv_store_worker(unsigned int nth, unsigned int ith, void * data) {
    struct cv_store_job * j = (struct cv_store_job *) data;
    // Contiguous row-tile chunks: rows are disjoint slices of dst, so any
    // partition is race-free; contiguous keeps each worker writing one span
    // (better write coalescing) and leaves only chunk boundaries adjacent.
    const uint32_t q = j->rt_n / nth;
    const uint32_t r = j->rt_n % nth;
    const uint32_t begin = ith * q + MIN(ith, r);
    const uint32_t end   = begin + q + (ith < r ? 1u : 0u);
    for (uint32_t i = begin; i < end; i++) {
        cv_store_row_tile(j->c, j->otile + (size_t) i * CV_TILE_ELMS,
                          j->batch + i, j->oc0);
    }
}

// ---------------------------------------------------------------------------
// Activation DMA staging (interior tiles only).
//
// The direct packer reads 32-pixel activation windows straight from DDR with
// hvx_vmemu and is latency-bound (~1.2 GB/s unique for 3x3). These helpers stage
// the same rows into VTCM with 2D DMA first. The layout and pair order below are
// pure data movement, so the fp16 patch tiles are byte-identical to the
// cv_pack_act_tiles() interior branch; every other tile calls that function.
// Measured descriptors of 256/512 rows collapse at multi-MiB channel strides,
// so each descriptor moves at most CV_DMA_CHUNK_ROWS (128) rows and the channel
// dimension is chunked without changing the destination row layout.
// ---------------------------------------------------------------------------

struct cv_pack_dma_job {
    struct htp_conv2dhmx_ctx * c;
    __fp16 * act;
    uint32_t batch;
    uint32_t count;
};

static void cv_dma_fallback_tiles(struct cv_pack_dma_job * j,
                                  unsigned int ith, unsigned int nth) {
    const struct htp_conv2dhmx_kernel_params * kp = j->c->kp;
    for (uint32_t i = ith; i < j->count; i += nth) {
        const uint32_t row0 = (j->batch + i) * CV_TILE_ROWS;
        const uint32_t rows = MIN(CV_TILE_ROWS, kp->total_rows - row0);
        __fp16 * base = j->act + (size_t) i * kp->n_dot_tiles * CV_TILE_ELMS;
        cv_pack_act_tiles(base, j->c, row0, rows);
    }
}

// 1x1: one full-IC row tile per staging slot, descriptors split at 128 rows.
struct cv_dma_cursor_1x1 {
    uint32_t next_i;
    uint32_t count;
    uint32_t nth;
    uint32_t batch;
};

static bool cv_dma_next_tile_1x1(struct cv_pack_dma_job * j,
                                 struct cv_dma_cursor_1x1 * cur,
                                 uint32_t * tile_out, uint32_t * row0_out) {
    const struct htp_conv2dhmx_kernel_params * kp = j->c->kp;
    while (cur->next_i < cur->count) {
        const uint32_t i = cur->next_i;
        cur->next_i += cur->nth;
        const uint32_t row0 = (cur->batch + i) * CV_TILE_ROWS;
        const uint32_t rows = MIN(CV_TILE_ROWS, kp->total_rows - row0);
        if (cv_act_dma_tile_1x1_ok(kp, row0, rows)) {
            *tile_out = i;
            *row0_out = row0;
            return true;
        }
        cv_pack_act_tiles(j->act + (size_t) i * kp->n_dot_tiles * CV_TILE_ELMS,
                          j->c, row0, rows);
    }
    return false;
}

static bool cv_dma_issue_1x1(const struct htp_conv2dhmx_ctx * c,
                             const struct htp_conv2dhmx_kernel_params * kp,
                             dma_queue * q, uint8_t * stage, uint32_t row0) {
    const uint32_t OW = kp->OW, OH = kp->OH, IC = kp->IC;
    const uint32_t ow = row0 % OW;
    const uint32_t oh = (row0 / OW) % OH;
    const uint32_t n  = row0 / (OW * OH);
    const size_t plane_bytes = (size_t) kp->IH * kp->IW * sizeof(float);
    const float * src_tile = c->src + (((size_t) n * IC) * kp->IH + oh) * kp->IW + ow;
    for (uint32_t c0 = 0; c0 < IC; c0 += CV_DMA_CHUNK_ROWS) {
        uint32_t chunk = IC - c0;
        if (chunk > CV_DMA_CHUNK_ROWS) {
            chunk = CV_DMA_CHUNK_ROWS;
        }
        const float * src = src_tile + (size_t) c0 * kp->IH * kp->IW;
        uint8_t * dst = stage + (size_t) c0 * CV_DMA_ROW_1X1;
        if (!dma_queue_push(q, dma_make_data(dst, src), CV_DMA_ROW_1X1,
                            plane_bytes, CV_DMA_ROW_1X1, chunk)) {
            return false;
        }
    }
    return true;
}

static void __attribute__((noinline))
cv_pack_dma_tile_1x1(__fp16 * restrict tile, const uint8_t * restrict stage,
                     const struct htp_conv2dhmx_kernel_params * kp) {
    HVX_Vector * restrict outv = (HVX_Vector *) tile;
    const HVX_Vector zero = Q6_V_vzero();
    const float * rows = (const float *) (const void *) stage;
    const uint32_t IC = kp->IC;
    const uint32_t n_pairs = kp->n_dot_tiles * 16u;
    uint32_t p = 0;
    uint32_t ic = 0;
    for (; ic + 7u < IC; ic += 8u) {
        const HVX_Vector a0 = hvx_vmem(rows + (size_t) (ic + 0u) * 32u);
        const HVX_Vector a1 = hvx_vmem(rows + (size_t) (ic + 1u) * 32u);
        const HVX_Vector a2 = hvx_vmem(rows + (size_t) (ic + 2u) * 32u);
        const HVX_Vector a3 = hvx_vmem(rows + (size_t) (ic + 3u) * 32u);
        const HVX_Vector a4 = hvx_vmem(rows + (size_t) (ic + 4u) * 32u);
        const HVX_Vector a5 = hvx_vmem(rows + (size_t) (ic + 5u) * 32u);
        const HVX_Vector a6 = hvx_vmem(rows + (size_t) (ic + 6u) * 32u);
        const HVX_Vector a7 = hvx_vmem(rows + (size_t) (ic + 7u) * 32u);
        outv[p + 0] = hvx_vec_f32_to_f16_shuff(a0, a1);
        outv[p + 1] = hvx_vec_f32_to_f16_shuff(a2, a3);
        outv[p + 2] = hvx_vec_f32_to_f16_shuff(a4, a5);
        outv[p + 3] = hvx_vec_f32_to_f16_shuff(a6, a7);
        p += 4;
    }
    for (; ic + 1u < IC; ic += 2u) {
        const HVX_Vector v0 = hvx_vmem(rows + (size_t) ic * 32u);
        const HVX_Vector v1 = hvx_vmem(rows + (size_t) (ic + 1u) * 32u);
        outv[p++] = hvx_vec_f32_to_f16_shuff(v0, v1);
    }
    if (ic < IC) {
        const HVX_Vector v0 = hvx_vmem(rows + (size_t) ic * 32u);
        outv[p++] = hvx_vec_f32_to_f16_shuff(v0, zero);
    }
    for (; p < n_pairs; p++) {
        outv[p] = zero;
    }
}

static void __attribute__((noinline))
cv_pack_dma_worker_1x1(unsigned int nth, unsigned int ith, void * data) {
    struct cv_pack_dma_job * j = (struct cv_pack_dma_job *) data;
    struct htp_conv2dhmx_ctx * c = j->c;
    const struct htp_conv2dhmx_kernel_params * kp = c->kp;
    dma_queue * q = c->ctx->dma[ith];
    if (!q) {
        cv_dma_fallback_tiles(j, ith, nth);
        return;
    }
    const size_t slot_bytes = c->act_dma_slot;
    uint8_t * slots[2];
    slots[0] = c->act_dma_stage + (size_t) ith * 2u * slot_bytes;
    slots[1] = slots[0] + slot_bytes;
    const uint32_t n_desc = (kp->IC + CV_DMA_CHUNK_ROWS - 1u) / CV_DMA_CHUNK_ROWS;
    struct cv_dma_cursor_1x1 cur = { ith, j->count, nth, j->batch };
    uint32_t slot_i[2] = { 0, 0 };
    bool slot_valid[2] = { false, false };
    for (uint32_t s = 0; s < 2u; s++) {
        uint32_t ni = 0, nrow0 = 0;
        if (cv_dma_next_tile_1x1(j, &cur, &ni, &nrow0)) {
            if (!cv_dma_issue_1x1(c, kp, q, slots[s], nrow0)) {
                dma_queue_flush(q);
                cv_dma_fallback_tiles(j, ith, nth);
                return;
            }
            slot_i[s] = ni;
            slot_valid[s] = true;
        }
    }
    uint32_t s = 0;
    while (slot_valid[0] || slot_valid[1]) {
        if (slot_valid[s]) {
            for (uint32_t d = 0; d < n_desc; d++) {
                (void) dma_queue_pop(q);
            }
            const uint32_t i = slot_i[s];
            __fp16 * tile = j->act + (size_t) i * kp->n_dot_tiles * CV_TILE_ELMS;
            cv_pack_dma_tile_1x1(tile, slots[s], kp);
            uint32_t ni = 0, nrow0 = 0;
            if (cv_dma_next_tile_1x1(j, &cur, &ni, &nrow0)) {
                if (!cv_dma_issue_1x1(c, kp, q, slots[s], nrow0)) {
                    dma_queue_flush(q);
                    cv_dma_fallback_tiles(j, ith, nth);
                    return;
                }
                slot_i[s] = ni;
                slot_valid[s] = true;
            } else {
                slot_valid[s] = false;
            }
        }
        s ^= 1u;
    }
    dma_queue_flush(q);
}

// 3x3: one <=128-channel chunk per staging slot, three descriptors (one per kh)
// and chunk-level double buffering across the worker's tiles.
struct cv_dma_item_3x3 {
    uint32_t tile;
    uint32_t row0;
    uint32_t c0;
    uint32_t chunk;
    bool     final;
};

struct cv_dma_cursor_3x3 {
    uint32_t next_i;
    uint32_t count;
    uint32_t nth;
    uint32_t batch;
    uint32_t tile_i;
    uint32_t row0;
    uint32_t chunk_idx;
    uint32_t n_chunks;
    bool     active;
};

static bool cv_dma_next_item_3x3(struct cv_pack_dma_job * j,
                                 struct cv_dma_cursor_3x3 * cur,
                                 struct cv_dma_item_3x3 * it) {
    const struct htp_conv2dhmx_kernel_params * kp = j->c->kp;
    if (!cur->active) {
        bool found = false;
        while (cur->next_i < cur->count) {
            const uint32_t i = cur->next_i;
            cur->next_i += cur->nth;
            const uint32_t row0 = (cur->batch + i) * CV_TILE_ROWS;
            const uint32_t rows = MIN(CV_TILE_ROWS, kp->total_rows - row0);
            if (cv_act_dma_tile_3x3_ok(kp, row0, rows)) {
                cur->active = true;
                cur->tile_i = i;
                cur->row0 = row0;
                cur->chunk_idx = 0;
                cur->n_chunks = (kp->IC + CV_DMA_CHUNK_ROWS - 1u) / CV_DMA_CHUNK_ROWS;
                found = true;
                break;
            }
            cv_pack_act_tiles(j->act + (size_t) i * kp->n_dot_tiles * CV_TILE_ELMS,
                              j->c, row0, rows);
        }
        if (!found) {
            return false;
        }
    }
    const uint32_t c0 = cur->chunk_idx * CV_DMA_CHUNK_ROWS;
    uint32_t chunk = kp->IC - c0;
    if (chunk > CV_DMA_CHUNK_ROWS) {
        chunk = CV_DMA_CHUNK_ROWS;
    }
    it->tile = cur->tile_i;
    it->row0 = cur->row0;
    it->c0 = c0;
    it->chunk = chunk;
    it->final = (c0 + chunk >= kp->IC);
    if (++cur->chunk_idx >= cur->n_chunks) {
        cur->active = false;
    }
    return true;
}

static bool cv_dma_issue_3x3(const struct htp_conv2dhmx_ctx * c,
                             const struct htp_conv2dhmx_kernel_params * kp,
                             dma_queue * q, uint8_t * stage,
                             uint32_t row0, uint32_t c0, uint32_t chunk) {
    const uint32_t OW = kp->OW, OH = kp->OH, IC = kp->IC;
    const uint32_t ow = row0 % OW;
    const uint32_t oh = (row0 / OW) % OH;
    const uint32_t n  = row0 / (OW * OH);
    const size_t plane_bytes = (size_t) kp->IH * kp->IW * sizeof(float);
    const size_t row_step = (size_t) kp->IW * sizeof(float);
    const float * src0 = c->src + (((size_t) n * IC + c0) * kp->IH + (oh - 1u)) * kp->IW + (ow - 1u);
    for (uint32_t kh = 0; kh < 3u; kh++) {
        const uint8_t * src = (const uint8_t *) (const void *) src0 + (size_t) kh * row_step;
        uint8_t * dst = stage + (size_t) kh * CV_DMA_KH_STEP_3X3;
        if (!dma_queue_push(q, dma_make_data(dst, src), CV_DMA_DST_STRIDE_3X3,
                            plane_bytes, CV_DMA_ROW_3X3, chunk)) {
            return false;
        }
    }
    return true;
}

// Each staged channel row is three 34-float blocks (kh = 0,1,2 at byte offsets
// 0, 136, 272); tap (kh, kw) reads 32 floats at kh*34 + kw, exactly matching
// hvx_vmemu(row + kw) in the direct interior loop.
static void __attribute__((noinline))
cv_pack_dma_chunk_3x3(__fp16 * restrict tile, const uint8_t * restrict stage,
                      const struct htp_conv2dhmx_kernel_params * kp,
                      uint32_t c0, uint32_t chunk, bool final) {
    HVX_Vector * restrict outv = (HVX_Vector *) tile;
    const HVX_Vector zero = Q6_V_vzero();
    const float * rows = (const float *) (const void *) stage;
    uint32_t p = (c0 * 9u) >> 1;
    uint32_t r = 0;
    HVX_Vector v_even = zero;
    for (; r + 1u < chunk; r += 2u) {
        const float * ra = rows + (size_t) r * 102u;
        const HVX_Vector a0 = hvx_vmemu(ra + 0);
        const HVX_Vector a1 = hvx_vmemu(ra + 1);
        const HVX_Vector a2 = hvx_vmemu(ra + 2);
        const HVX_Vector a3 = hvx_vmemu(ra + 34);
        const HVX_Vector a4 = hvx_vmemu(ra + 35);
        const HVX_Vector a5 = hvx_vmemu(ra + 36);
        const HVX_Vector a6 = hvx_vmemu(ra + 68);
        const HVX_Vector a7 = hvx_vmemu(ra + 69);
        const HVX_Vector a8 = hvx_vmemu(ra + 70);
        outv[p + 0] = hvx_vec_f32_to_f16_shuff(a0, a1);
        outv[p + 1] = hvx_vec_f32_to_f16_shuff(a2, a3);
        outv[p + 2] = hvx_vec_f32_to_f16_shuff(a4, a5);
        outv[p + 3] = hvx_vec_f32_to_f16_shuff(a6, a7);
        const float * rb = ra + 102;
        const HVX_Vector b0 = hvx_vmemu(rb + 0);
        const HVX_Vector b1 = hvx_vmemu(rb + 1);
        const HVX_Vector b2 = hvx_vmemu(rb + 2);
        const HVX_Vector b3 = hvx_vmemu(rb + 34);
        const HVX_Vector b4 = hvx_vmemu(rb + 35);
        const HVX_Vector b5 = hvx_vmemu(rb + 36);
        const HVX_Vector b6 = hvx_vmemu(rb + 68);
        const HVX_Vector b7 = hvx_vmemu(rb + 69);
        const HVX_Vector b8 = hvx_vmemu(rb + 70);
        outv[p + 4] = hvx_vec_f32_to_f16_shuff(a8, b0);
        outv[p + 5] = hvx_vec_f32_to_f16_shuff(b1, b2);
        outv[p + 6] = hvx_vec_f32_to_f16_shuff(b3, b4);
        outv[p + 7] = hvx_vec_f32_to_f16_shuff(b5, b6);
        outv[p + 8] = hvx_vec_f32_to_f16_shuff(b7, b8);
        p += 9;
    }
    if (r < chunk) {
        const float * ra = rows + (size_t) r * 102u;
        const HVX_Vector a0 = hvx_vmemu(ra + 0);
        const HVX_Vector a1 = hvx_vmemu(ra + 1);
        const HVX_Vector a2 = hvx_vmemu(ra + 2);
        const HVX_Vector a3 = hvx_vmemu(ra + 34);
        const HVX_Vector a4 = hvx_vmemu(ra + 35);
        const HVX_Vector a5 = hvx_vmemu(ra + 36);
        const HVX_Vector a6 = hvx_vmemu(ra + 68);
        const HVX_Vector a7 = hvx_vmemu(ra + 69);
        v_even = hvx_vmemu(ra + 70);
        outv[p + 0] = hvx_vec_f32_to_f16_shuff(a0, a1);
        outv[p + 1] = hvx_vec_f32_to_f16_shuff(a2, a3);
        outv[p + 2] = hvx_vec_f32_to_f16_shuff(a4, a5);
        outv[p + 3] = hvx_vec_f32_to_f16_shuff(a6, a7);
        p += 4;
    }
    if (final) {
        const uint32_t k_valid = kp->k_valid;
        const uint32_t n_pairs = kp->n_dot_tiles * 16u;
        uint32_t n_written;
        if (k_valid & 1u) {
            outv[k_valid >> 1] = hvx_vec_f32_to_f16_shuff(v_even, zero);
            n_written = (k_valid + 1u) >> 1;
        } else {
            n_written = k_valid >> 1;
        }
        for (uint32_t q = n_written; q < n_pairs; q++) {
            outv[q] = zero;
        }
    }
}

static void __attribute__((noinline))
cv_pack_dma_worker_3x3(unsigned int nth, unsigned int ith, void * data) {
    struct cv_pack_dma_job * j = (struct cv_pack_dma_job *) data;
    struct htp_conv2dhmx_ctx * c = j->c;
    const struct htp_conv2dhmx_kernel_params * kp = c->kp;
    dma_queue * q = c->ctx->dma[ith];
    if (!q) {
        cv_dma_fallback_tiles(j, ith, nth);
        return;
    }
    const size_t slot_bytes = c->act_dma_slot;
    uint8_t * slots[2];
    slots[0] = c->act_dma_stage + (size_t) ith * 2u * slot_bytes;
    slots[1] = slots[0] + slot_bytes;
    struct cv_dma_cursor_3x3 cur = { ith, j->count, nth, j->batch, 0, 0, 0, 0, false };
    struct cv_dma_item_3x3 slot_it[2];
    bool slot_valid[2] = { false, false };
    for (uint32_t s = 0; s < 2u; s++) {
        if (cv_dma_next_item_3x3(j, &cur, &slot_it[s])) {
            if (!cv_dma_issue_3x3(c, kp, q, slots[s], slot_it[s].row0,
                                  slot_it[s].c0, slot_it[s].chunk)) {
                dma_queue_flush(q);
                cv_dma_fallback_tiles(j, ith, nth);
                return;
            }
            slot_valid[s] = true;
        }
    }
    uint32_t s = 0;
    while (slot_valid[0] || slot_valid[1]) {
        if (slot_valid[s]) {
            for (uint32_t d = 0; d < 3u; d++) {
                (void) dma_queue_pop(q);
            }
            const struct cv_dma_item_3x3 it = slot_it[s];
            __fp16 * tile = j->act + (size_t) it.tile * kp->n_dot_tiles * CV_TILE_ELMS;
            cv_pack_dma_chunk_3x3(tile, slots[s], kp, it.c0, it.chunk, it.final);
            if (cv_dma_next_item_3x3(j, &cur, &slot_it[s])) {
                if (!cv_dma_issue_3x3(c, kp, q, slots[s], slot_it[s].row0,
                                      slot_it[s].c0, slot_it[s].chunk)) {
                    dma_queue_flush(q);
                    cv_dma_fallback_tiles(j, ith, nth);
                    return;
                }
                slot_valid[s] = true;
            } else {
                slot_valid[s] = false;
            }
        }
        s ^= 1u;
    }
    dma_queue_flush(q);
}

static void __attribute__((noinline))
cv_pack_dma_worker(unsigned int nth, unsigned int ith, void * data) {
    struct cv_pack_dma_job * j = (struct cv_pack_dma_job *) data;
    if (j->c->act_dma & CV_ACT_DMA_1X1) {
        cv_pack_dma_worker_1x1(nth, ith, data);
    } else if (j->c->act_dma & CV_ACT_DMA_3X3) {
        cv_pack_dma_worker_3x3(nth, ith, data);
    } else {
        cv_dma_fallback_tiles(j, ith, nth);
    }
}

static void conv2d_hmx_thread(unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_conv2dhmx_ctx * c = (struct htp_conv2dhmx_ctx *) data;
    const struct htp_conv2dhmx_kernel_params * kp = c->kp;

    const uint32_t tile_begin = ith * c->tiles_per_thread;
    const uint32_t tile_end   = MIN(tile_begin + c->tiles_per_thread, c->total_tiles);
    if (tile_begin >= tile_end) {
        return;
    }

    // The shared weight tiles sit at the base of VTCM; each worker's slab follows.
    __fp16 * wtile_all = (__fp16 *) c->vtcm_act;
    uint8_t * slab = c->vtcm_act + c->vtcm_wall_bytes + (size_t) ith * c->stride_per_thread;

    const uint32_t n_dot  = kp->n_dot_tiles;
    const uint32_t n_col  = kp->n_col_tiles;
    const uint32_t OC = kp->OC, OH = kp->OH, OW = kp->OW;
    const uint32_t max_rt = c->max_row_tiles;

    // Layout inside a worker slab: [max_rt][n_dot][1024] act, then one or two
    // [max_rt][1024] result buffers, then the 256 B scale tile, then one staging
    // buffer. A second result buffer lets the HMX dot of one output-column tile
    // run while the store of the previous tile drains the other one.
    const uint32_t n_obuf = n_col > 1 ? 2u : 1u;
    const size_t obuf_bytes = (size_t) max_rt * CV_TILE_ELMS * sizeof(__fp16);
    __fp16 * act    = (__fp16 *) slab;
    __fp16 * otile0 = (__fp16 *) (slab + (size_t) max_rt * n_dot * CV_TILE_ELMS * sizeof(__fp16));
    __fp16 * otile1 = n_obuf > 1 ? (__fp16 *) ((uint8_t *) otile0 + obuf_bytes) : otile0;
    __fp16 * otile  = otile0;
    void *   scales = (void *) ((uint8_t *) otile0 + n_obuf * obuf_bytes);
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    __fp16 * stage_act = (__fp16 *) ((uint8_t *) scales + 256);

    for (uint32_t batch = tile_begin; batch < tile_end; batch += max_rt) {
        const uint32_t rt_end = MIN(batch + max_rt, tile_end);
        const uint32_t rt_n   = rt_end - batch;

        if (!c->dump_tiles) {
            bool pack_ok;
            if (c->act_dma) {
                struct cv_pack_dma_job pack = { c, act, batch, rt_n };
                pack_ok = work_queue_run(c->ctx->work_queue, cv_pack_dma_worker,
                                         &pack, MIN(c->n_pack_threads, rt_n));
            } else {
                struct cv_pack_job pack = { c, act, batch, rt_n };
                pack_ok = work_queue_run(c->ctx->work_queue, cv_pack_worker,
                                         &pack, MIN(c->n_pack_threads, rt_n));
            }
            if (!pack_ok) {
                c->failed = true;
                return;
            }
        }
        for (uint32_t i = 0; c->dump_tiles && i < rt_n; i++) {
            const uint32_t row0 = (batch + i) * CV_TILE_ROWS;
            const uint32_t rows = MIN(CV_TILE_ROWS, kp->total_rows - row0);
            cv_build_act_tiles(stage_act, c, kp, row0, MIN(rows, CV_TILE_ROWS));
            if (c->dump_tiles == 7 && batch == tile_begin && i == 0) {
                for (uint32_t r = 0; r < 32; r++) {
                    for (uint32_t k = 0; k < 32; k++) {
                        c->dst[r * 32 + k] = (float) stage_act[(size_t) r * kp->patch_stride + k];
                    }
                }
            }
            hmx_interleave_rows_to_tiles(act + (size_t) i * n_dot * CV_TILE_ELMS,
                                         stage_act, CV_TILE_ROWS, kp->patch_stride,
                                         (size_t) kp->patch_stride,
                                         0, CV_TILE_ROWS);
        }

        if (!c->dump_tiles) {
            // Two-deep HMX queue pipeline: the dot for column tile ct executes on
            // the HMX engine while the work queue stores tile ct-1 from the other
            // result buffer. Jobs and result buffers alternate slots, so a slot is
            // rewritten only after its job was popped and its store has joined.
            struct cv_hmx_job jobs[2];
            for (uint32_t ct = 0; ct < n_col; ct++) {
                const uint32_t slot = ct & 1u;
                __fp16 * wtile = wtile_all + (size_t) ct * n_dot * CV_TILE_ELMS;
                jobs[slot] = (struct cv_hmx_job) {
                    act, wtile, slot ? otile1 : otile0, scales, n_dot, rt_n
                };
                if (!hmx_queue_push(c->hmx_q, hmx_queue_make_desc(conv2d_hmx_dot_worker, &jobs[slot]))) {
                    FARF(ERROR, "conv2d-hmx: hmx queue full, aborting op\n");
                    if (ct > 0) {
                        hmx_queue_pop(c->hmx_q);
                    }
                    c->failed = true;
                    return;
                }
                if (ct > 0) {
                    hmx_queue_pop(c->hmx_q);
                    const uint32_t prev = ct - 1u;
                    struct cv_store_job store = {
                        c, (prev & 1u) ? otile1 : otile0, batch, rt_n, prev * CV_TILE_COLS
                    };
                    if (!work_queue_run(c->ctx->work_queue, cv_store_worker, &store,
                                        MIN(c->n_store_threads, rt_n))) {
                        hmx_queue_pop(c->hmx_q);
                        c->failed = true;
                        return;
                    }
                }
            }
            hmx_queue_pop(c->hmx_q);
            const uint32_t last = n_col - 1u;
            struct cv_store_job store = {
                c, (last & 1u) ? otile1 : otile0, batch, rt_n, last * CV_TILE_COLS
            };
            if (!work_queue_run(c->ctx->work_queue, cv_store_worker, &store,
                                MIN(c->n_store_threads, rt_n))) {
                c->failed = true;
                return;
            }
            continue;
        }

        for (uint32_t ct = 0; ct < n_col; ct++) {
            const uint32_t oc0 = ct * CV_TILE_COLS;
            __fp16 * wtile = wtile_all + (size_t) ct * n_dot * CV_TILE_ELMS;

            if (c->dump_tiles == 1) {
                // Diagnostic: dump the interleaved weight tile of this col tile
                // straight into dst[0..1023] so element i of the dump is fp16
                // element i of the tile. Only worker 0 and the first col tile may
                // write, which the single-producer restriction in
                // op_conv_2d_hmx() guarantees.
                float * dd = c->dst;
                for (uint32_t i = 0; i < CV_TILE_ELMS; i++) dd[i] = (float) wtile[i];
                return;
            }

            struct cv_hmx_job job = { act, wtile, otile, scales, n_dot, rt_n };
            // hmx_queue_push() returns false when the ring is full and writes
            // nothing. Ignoring that would leave otile holding the previous
            // tile's results while the write-back below happily consumes them,
            // so a full queue must fail the op instead of producing garbage.
            if (!hmx_queue_push(c->hmx_q, hmx_queue_make_desc(conv2d_hmx_dot_worker, &job))) {
                FARF(ERROR, "conv2d-hmx: hmx queue full, aborting op\n");
                c->failed = true;
                return;
            }
            hmx_queue_pop(c->hmx_q);

            if (c->dump_tiles == 7) {
                for (uint32_t i = 0; i < CV_TILE_ELMS; i++) {
                    c->dst[1024 + i] = (float) act[i];
                    c->dst[2048 + i] = (float) wtile[i];
                    c->dst[3072 + i] = (float) otile[i];
                }
                // [4096] = n_col_tiles, [4097] = weight wall KiB.
                c->dst[4096] = (float) kp->n_col_tiles;
                c->dst[4097] = (float) (c->vtcm_wall_bytes / 1024);
                return;
            }
            if (c->dump_tiles == 4) {
                // Layout self-test: after the HMX result for this col tile is
                // available, recompute one 32x32 result block with plain scalar
                // math in the SAME invocation and report where the two disagree.
                // Filling dst with the scalar result makes the diff visible from
                // the host without a debugger, and it uses the already verified
                // float path so any mismatch is a tile-layout fact, not an
                // arithmetic one.
                float * dd = c->dst;
                // The col-tile loop runs after the row tiles were assembled; the
                // scalar block below is for the first row tile of this batch.
                // Cover the whole output so dst holds a complete reference.
                // Filling only this batch's row tile left the rest of the output
                // at whatever it held before, which made the comparison useless.
                const uint32_t m0 = 0;
                const uint32_t m1 = kp->total_rows;
                for (uint32_t rr = m0; rr < m1; rr++) {
                    for (uint32_t cc = 0; cc < OC; cc++) {
                        // scalar reference for (patch row m0+rr, oc oc0+cc)
                        double acc = 0.0;
                        const uint32_t rr_abs = rr;
                        const uint32_t ow_s = rr_abs % OW;
                        const uint32_t oh_s = (rr_abs / OW) % OH;
                        const uint32_t nn_s = rr_abs / (OW * OH);
                        const uint32_t occ  = cc;
                        if (occ < OC && rr_abs < kp->total_rows) {
                            for (uint32_t ic = 0; ic < kp->IC; ic++) {
                                for (uint32_t kh = 0; kh < kp->KH; kh++) {
                                    const int32_t ih = (int32_t) oh_s * (int32_t) kp->stride + (int32_t) kh - (int32_t) kp->pad;
                                    if (ih < 0 || ih >= (int32_t) kp->IH) continue;
                                    for (uint32_t kw = 0; kw < kp->KW; kw++) {
                                        const int32_t iw = (int32_t) ow_s * (int32_t) kp->stride + (int32_t) kw - (int32_t) kp->pad;
                                        if (iw < 0 || iw >= (int32_t) kp->IW) continue;
                                        const float xv = c->src[(((size_t) nn_s * kp->IC + ic) * kp->IH + ih) * kp->IW + iw];
                                        const float wv = cv_weight_at(c, kp, kw, kh, ic, occ);
                                        acc += (double) xv * (double) wv;
                                    }
                                }
                            }
                        }
                        // Write with the tensor's real addressing so this block is
                        // directly comparable to a correct result: dst is
                        // [OW, OH, OC, N] with OW contiguous, so the flat index is
                        // ((n*OC + oc)*OH + oh)*OW + ow.
                        if (occ < OC && rr_abs < kp->total_rows) {
                            dd[((size_t) nn_s * OC + occ) * OH * OW
                               + (size_t) oh_s * OW + ow_s] = (float) acc;
                        }
                    }
                }
                return;
            }
            if (c->dump_tiles == 3) {
                // Dump the raw 1024-element accumulator tile for the first col
                // tile, before any index translation. With a ramp input and unit
                // weights every element of the result is a distinct value, so the
                // tile layout can be read off directly instead of guessed.
                float * dd = c->dst;
                const __fp16 * ot = otile;
                for (uint32_t i = 0; i < CV_TILE_ELMS; i++) dd[i] = (float) ot[i];
                return;
            }
            if (c->dump_tiles == 5) {
                // Ground-truth correspondence: next to each raw accumulator
                // element, store the scalar result it should equal for the same
                // (patch row, output channel) slot, computed with the reference
                // path that is already verified against the host oracle. Reading
                // both out of one dump gives the tile layout directly, with no
                // guesswork and no dependence on how the probe generated data.
                const __fp16 * ot = otile;
                float * dd = c->dst;
                const uint32_t row_base = (batch + 0) * CV_TILE_ROWS;
                for (uint32_t rr = 0; rr < CV_TILE_ROWS; rr++) {
                    for (uint32_t cc = 0; cc < CV_TILE_COLS; cc++) {
                        const uint32_t rr_abs = row_base + rr;
                        double acc = 0.0;
                        if (rr_abs < kp->total_rows && (oc0 + cc) < OC) {
                            const uint32_t ow_s = rr_abs % OW;
                            const uint32_t oh_s = (rr_abs / OW) % OH;
                            const uint32_t nn_s = rr_abs / (OW * OH);
                            const uint32_t occ  = oc0 + cc;
                            for (uint32_t ic = 0; ic < kp->IC; ic++) {
                                for (uint32_t kh = 0; kh < kp->KH; kh++) {
                                    const int32_t ih = (int32_t) oh_s * (int32_t) kp->stride + (int32_t) kh - (int32_t) kp->pad;
                                    if (ih < 0 || ih >= (int32_t) kp->IH) continue;
                                    for (uint32_t kw = 0; kw < kp->KW; kw++) {
                                        const int32_t iw = (int32_t) ow_s * (int32_t) kp->stride + (int32_t) kw - (int32_t) kp->pad;
                                        if (iw < 0 || iw >= (int32_t) kp->IW) continue;
                                        const float xv = c->src[(((size_t) nn_s * kp->IC + ic) * kp->IH + ih) * kp->IW + iw];
                                        acc += (double) xv * (double) cv_weight_at(c, kp, kw, kh, ic, occ);
                                    }
                                }
                            }
                        }
                        // interleave raw and expected so the host can pair them
                        dd[(size_t)(rr * CV_TILE_COLS + cc) * 2 + 0] = (float) ot[rr * CV_TILE_COLS + cc];
                        dd[(size_t)(rr * CV_TILE_COLS + cc) * 2 + 1] = (float) acc;
                    }
                }
                return;
            }
            if (c->dump_tiles == 6) {
                // Report the readback geometry as the writer actually sees it:
                // for the first eight output channels of the first 32 rows, store
                // (computed tile index, value at that index). This removes every
                // assumption about which tile `ot` points at.
                float * dd = c->dst;
                const __fp16 * ot = otile;
                // First 64 elements: the raw tile, exactly as dump 3 reports it.
                // Next 64: the (index, value) pairs the writer would read.
                for (uint32_t i = 0; i < 64; i++) dd[i] = (float) ot[i];
                uint32_t w = 64;
                for (uint32_t rr = 0; rr < 32; rr++) {
                    // Report only the VALUE each row would read for oc = 0, with
                    // the index implied by position, so a mismatch between the
                    // linear dump above and this list is unambiguous.
                    const size_t oidx = (size_t) ((rr >> 1) * 64 + (rr & 1));
                    dd[w++] = (float) ot[oidx];
                }
                return;
            }
            if (c->dump_tiles == 2) {
                // Dump the assembled activation tile of this worker's first row
                // tile, so the act and weight layouts can be compared element by
                // element instead of by inference.
                float * dd = c->dst;
                for (uint32_t i = 0; i < CV_TILE_ELMS; i++) dd[i] = (float) act[i];
                return;
            }

            // Join all stores before the next HMX job reuses otile.
            struct cv_store_job store = { c, otile, batch, rt_n, oc0 };
            if (!work_queue_run(c->ctx->work_queue, cv_store_worker, &store,
                                MIN(c->n_store_threads, rt_n))) {
                c->failed = true;
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// HCW-F16 conv path (in_layout == 1). The producer already wrote activations
// as [N][IH][IC][IW] halfwords in the front half of the F32 tensor buffer.
// Rows are fetched with one contiguous 1D DMA each into a guarded VTCM ring;
// pack workers build two adjacent 32-pixel B tiles per Q6_W_vshuff_VVR(-2).
// ---------------------------------------------------------------------------

// Static halfword masks clearing halfword index 0 (left pad), 31 (single-tile right
// pad) or 63 (double-tile right pad). Kept as aligned constants so the packer
// does not rebuild them per tile.
static const uint16_t cv_hcw_mask_lane0_h16[64] __attribute__((aligned(128))) = {
    0x0000, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
};
static const uint16_t cv_hcw_mask_lane31_h16[64] __attribute__((aligned(128))) = {
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0x0000,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
};
static const uint16_t cv_hcw_mask_lane63_h16[64] __attribute__((aligned(128))) = {
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0x0000,
};

// Window masks for the A1 packer. For a row belonging to channel ic the lo
// window A0 is loaded at halfword a-2 (covering pixels ow-2..ow+61); for a
// double-tile pair the hi window A2 is loaded at a+62 (pixels ow+62..ow+125).
// valign(A2,A0,2/4/6) produces kw=0/1/2 pixels ow-1/ow/ow+1 (single tiles
// pass zero as A2 and only consume lanes 0..31). The left pad therefore only
// needs A0 halfword 1 (pixel ow-1) cleared, the pair right pad needs A2
// halfword 2 (pixel ow+64) cleared, and a single right pad needs A0 halfword
// 34 (pixel ow+32) cleared; no other lane is affected.
static const uint16_t cv_hcw_mask_a0_left_h16[64] __attribute__((aligned(128))) = {
    0xffff, 0x0000, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
};
static const uint16_t cv_hcw_mask_a2_right_h16[64] __attribute__((aligned(128))) = {
    0xffff, 0xffff, 0x0000, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
};
static const uint16_t cv_hcw_mask_a0_right_h16[64] __attribute__((aligned(128))) = {
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0x0000, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
    0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff,
};

struct cv_pack_hcw_job {
    const struct htp_conv2dhmx_kernel_params * kp;
    __fp16 * act;
    const uint8_t * ring_base;
    uint32_t slot_bytes;
    uint32_t ring_slots;
    const __fp16 * zero_row_data;
    uint32_t oh0;
    uint32_t px0;
    uint32_t row_aligned;
    uint32_t rt_n;
    uint32_t double_tile;
    uint32_t status;
};

// Each (ic,kh) row contributes three consecutive taps (kw=0,1,2), all of
// which share the same input row window. Load that window once and derive the
// three kw shifts with valign instead of issuing separate aligned loads per
// tap:
//   pair:   A0 = load(a-2), A2 = load(a+62); kw = valign(A2,A0,2/4/6)
//   single: A0 = load(a-2);                  kw = valign(0,A0,2/4/6)
// where a is the 4-byte-aligned pointer to pixel ow of the row and A0/A2
// cover halfwords a-2..a+61 / a+62..a+125. Value lanes are bit-identical to
// the previous per-tap loader; single tiles only consume lanes 0..31.
// Row parity is fixed (9 taps per ic keeps ic,kh,kw pairing identical to the
// baseline order), so two consecutive rows are unrolled: the even-start row
// holds kw0->kw2 and emits (kw0,kw1), the odd-start row emits (prev_kw2,kw0)
// and (kw1,kw2). The two-channel loop advances 18 taps (9 output pairs) per
// iteration and leaves the odd-IC tail row for the explicit even-start close.
static __attribute__((always_inline)) inline void cv_pack_hcw_tile_body(
    const struct htp_conv2dhmx_kernel_params * kp,
    __fp16 * act0,
    __fp16 * act1,
    const __fp16 * row_base[3],
    const uint32_t row_step[3],
    uint32_t ow,
    const bool pair,
    const uint32_t mask_mode
) {
    const uint32_t IC = kp->IC;
    const uint32_t n_dot = kp->n_dot_tiles;
    const uint32_t n_pairs = n_dot * 16u;
    const HVX_Vector zero = Q6_V_vzero();
    const bool ml = (mask_mode & 1u) != 0u;
    const bool mr = (mask_mode & 2u) != 0u;
    const HVX_Vector m_left = ml ? hvx_vmem(cv_hcw_mask_a0_left_h16) : zero;
    const HVX_Vector m_right = mr
        ? hvx_vmem(pair ? cv_hcw_mask_a2_right_h16 : cv_hcw_mask_a0_right_h16)
        : zero;
    HVX_Vector * const o0 = (HVX_Vector *) act0;
    HVX_Vector * const o1 = (HVX_Vector *) act1;

    const __fp16 * c0 = row_base[0] + ow;
    const __fp16 * c1 = row_base[1] + ow;
    const __fp16 * c2 = row_base[2] + ow;
    const uint32_t s0 = row_step[0];
    const uint32_t s1 = row_step[1];
    const uint32_t s2 = row_step[2];
    const uint32_t s0x2 = s0 << 1;
    const uint32_t s1x2 = s1 << 1;
    const uint32_t s2x2 = s2 << 1;

#define CV_HCW_LOAD_WIN(A, LO, HI)                                            \
    do {                                                                      \
        (LO) = hvx_vmemu((A) - 2);                                            \
        if (pair) {                                                           \
            (HI) = hvx_vmemu((A) + 62);                                       \
            if (mr) {                                                         \
                (HI) = Q6_V_vand_VV((HI), m_right);                           \
            }                                                                 \
        } else if (mr) {                                                      \
            (LO) = Q6_V_vand_VV((LO), m_right);                               \
        }                                                                     \
        if (ml) {                                                             \
            (LO) = Q6_V_vand_VV((LO), m_left);                                \
        }                                                                     \
    } while (0)

#define CV_HCW_KW(LO, HI, OFF)                                                \
    (pair ? Q6_V_valign_VVR((HI), (LO), (OFF))                                \
          : Q6_V_valign_VVR(zero, (LO), (OFF)))

#define CV_HCW_STORE(IDX, VE, VO)                                             \
    do {                                                                      \
        const HVX_VectorPair pr_ = Q6_W_vshuff_VVR((VO), (VE), -2);           \
        o0[(IDX)] = Q6_V_lo_W(pr_);                                           \
        if (pair) {                                                           \
            o1[(IDX)] = Q6_V_hi_W(pr_);                                       \
        }                                                                     \
    } while (0)

#define CV_HCW_ROW_EVEN(A, IDX)                                               \
    do {                                                                      \
        HVX_Vector lo_, hi_ = zero;                                           \
        CV_HCW_LOAD_WIN((A), lo_, hi_);                                       \
        const HVX_Vector e_ = CV_HCW_KW(lo_, hi_, 2u);                        \
        const HVX_Vector o_ = CV_HCW_KW(lo_, hi_, 4u);                        \
        CV_HCW_STORE((IDX), e_, o_);                                          \
        u_even_ = CV_HCW_KW(lo_, hi_, 6u);                                    \
    } while (0)

#define CV_HCW_ROW_ODD(A, IDX)                                                \
    do {                                                                      \
        HVX_Vector lo_, hi_ = zero;                                           \
        CV_HCW_LOAD_WIN((A), lo_, hi_);                                       \
        const HVX_Vector o0_ = CV_HCW_KW(lo_, hi_, 2u);                       \
        CV_HCW_STORE((IDX), u_even_, o0_);                                    \
        const HVX_Vector e1_ = CV_HCW_KW(lo_, hi_, 4u);                       \
        const HVX_Vector o1_ = CV_HCW_KW(lo_, hi_, 6u);                       \
        CV_HCW_STORE((IDX) + 1u, e1_, o1_);                                   \
    } while (0)

#define CV_HCW_ROWS_AB(A, B, IDX)                                             \
    do {                                                                      \
        CV_HCW_ROW_EVEN((A), (IDX));                                          \
        CV_HCW_ROW_ODD((B), (IDX) + 1u);                                      \
    } while (0)

    HVX_Vector u_even_ = zero;
    uint32_t idx = 0u;
    uint32_t ic = 0u;
    for (; ic + 1u < IC; ic += 2u) {
        const __fp16 * const q0 = c0 + s0;
        const __fp16 * const q1 = c1 + s1;
        const __fp16 * const q2 = c2 + s2;
        CV_HCW_ROWS_AB(c0, c1, idx);
        CV_HCW_ROWS_AB(c2, q0, idx + 3u);
        CV_HCW_ROWS_AB(q1, q2, idx + 6u);
        idx += 9u;
        c0 += s0x2;
        c1 += s1x2;
        c2 += s2x2;
    }
    uint32_t n_written;
    if (ic < IC) {
        CV_HCW_ROWS_AB(c0, c1, idx);
        HVX_Vector lo_, hi_ = zero;
        CV_HCW_LOAD_WIN(c2, lo_, hi_);
        const HVX_Vector e_ = CV_HCW_KW(lo_, hi_, 2u);
        const HVX_Vector o_ = CV_HCW_KW(lo_, hi_, 4u);
        CV_HCW_STORE(idx + 3u, e_, o_);
        u_even_ = CV_HCW_KW(lo_, hi_, 6u);
        CV_HCW_STORE(idx + 4u, u_even_, zero);
        n_written = idx + 5u;
    } else {
        n_written = idx;
    }

#undef CV_HCW_ROWS_AB
#undef CV_HCW_ROW_ODD
#undef CV_HCW_ROW_EVEN
#undef CV_HCW_STORE
#undef CV_HCW_KW
#undef CV_HCW_LOAD_WIN

    for (uint32_t p = n_written; p < n_pairs; p++) {
        o0[p] = zero;
        if (pair) {
            o1[p] = zero;
        }
    }
}

static __attribute__((noinline)) void cv_pack_hcw_tile(
    const struct htp_conv2dhmx_kernel_params * kp,
    __fp16 * act0,
    __fp16 * act1,
    const __fp16 * row_base[3],
    const uint32_t row_step[3],
    uint32_t ow,
    bool mask_left,
    int32_t right_lane
) {
    const uint32_t mask_mode = (mask_left ? 1u : 0u) |
                               ((right_lane >= 0) ? 2u : 0u);
    if (act1 != NULL) {
        switch (mask_mode) {
            case 0u:
                cv_pack_hcw_tile_body(kp, act0, act1, row_base, row_step, ow,
                                      true, 0u);
                break;
            case 1u:
                cv_pack_hcw_tile_body(kp, act0, act1, row_base, row_step, ow,
                                      true, 1u);
                break;
            case 2u:
                cv_pack_hcw_tile_body(kp, act0, act1, row_base, row_step, ow,
                                      true, 2u);
                break;
            default:
                cv_pack_hcw_tile_body(kp, act0, act1, row_base, row_step, ow,
                                      true, 3u);
                break;
        }
    } else {
        switch (mask_mode) {
            case 0u:
                cv_pack_hcw_tile_body(kp, act0, (__fp16 *) 0, row_base, row_step, ow,
                                      false, 0u);
                break;
            case 1u:
                cv_pack_hcw_tile_body(kp, act0, (__fp16 *) 0, row_base, row_step, ow,
                                      false, 1u);
                break;
            case 2u:
                cv_pack_hcw_tile_body(kp, act0, (__fp16 *) 0, row_base, row_step, ow,
                                      false, 2u);
                break;
            default:
                cv_pack_hcw_tile_body(kp, act0, (__fp16 *) 0, row_base, row_step, ow,
                                      false, 3u);
                break;
        }
    }
}

static __attribute__((noinline)) void cv_pack_hcw_worker(unsigned int nth, unsigned int ith, void * data) {
    struct cv_pack_hcw_job * j = (struct cv_pack_hcw_job *) data;
    const struct htp_conv2dhmx_kernel_params * kp = j->kp;
    const uint32_t IH = kp->IH, IW = kp->IW, OW = kp->OW;
    const uint32_t n_dot = kp->n_dot_tiles;
    const uint32_t rt_row = OW >> 5;
    const uint32_t ring_slots = j->ring_slots;
    const uint32_t slot_bytes = j->slot_bytes;
    uint8_t * const ring_data = (uint8_t *) j->ring_base + 128u;
    uint8_t * const ring_last = ring_data + (size_t) (ring_slots - 1u) * slot_bytes;
    const __fp16 * const zrow = j->zero_row_data;
    const uint32_t rt_n = j->rt_n;
    const bool row_aligned = j->row_aligned != 0u;

    // Batches are either krows complete output rows (px0 == 0) or one partial
    // row segment. Step (oh, px) and the centered ring slot incrementally so
    // the per-tile hot loop has no runtime divisions or modulos.
    uint32_t oh, px, d_px, d_oh;
    if (row_aligned) {
        const uint32_t oh_off = ith / rt_row;
        px = ith - oh_off * rt_row;
        oh = j->oh0 + oh_off;
        d_px = nth % rt_row;
        d_oh = nth / rt_row;
    } else {
        oh = j->oh0;
        px = j->px0 + ith;
        d_px = nth;
        d_oh = 0u;
    }
    uint32_t slot_c = oh % ring_slots;

    for (uint32_t i = ith; i < rt_n; i += nth) {
        if (!(j->double_tile && (px & 1u) && i >= 1u)) {
            const uint32_t ow = px << 5;
            const bool pair = j->double_tile && ((px & 1u) == 0u) &&
                              (px + 1u < rt_row) && (i + 1u < rt_n);
            __fp16 * const act0 = j->act + (size_t) i * n_dot * 1024u;
            __fp16 * const act1 = pair
                ? j->act + (size_t) (i + 1u) * n_dot * 1024u : NULL;
            const bool mask_left = (px == 0u);
            int32_t right_lane = -1;
            if (pair && px + 2u == rt_row) {
                right_lane = 63;
            } else if (!pair && px + 1u == rt_row) {
                right_lane = 31;
            }

            uint8_t * const sp = ring_data + (size_t) slot_c * slot_bytes;
            uint8_t * const sm = (slot_c == 0u) ? ring_last : (sp - slot_bytes);
            uint8_t * const sn = (slot_c + 1u == ring_slots) ? ring_data : (sp + slot_bytes);
            const __fp16 * row_base[3];
            uint32_t row_step[3];
            if (oh == 0u) {
                row_base[0] = zrow;
                row_step[0] = 0u;
            } else {
                row_base[0] = (const __fp16 *) sm;
                row_step[0] = IW;
            }
            row_base[1] = (const __fp16 *) sp;
            row_step[1] = IW;
            if (oh + 1u >= IH) {
                row_base[2] = zrow;
                row_step[2] = 0u;
            } else {
                row_base[2] = (const __fp16 *) sn;
                row_step[2] = IW;
            }
            cv_pack_hcw_tile(kp, act0, act1, row_base, row_step, ow, mask_left, right_lane);
        }

        if (row_aligned) {
            uint32_t adv = d_oh;
            px += d_px;
            oh += d_oh;
            if (px >= rt_row) {
                px -= rt_row;
                oh += 1u;
                adv += 1u;
            }
            // One batch advances <= krows <= K <= S-3 output rows, so a
            // single conditional subtract keeps the centered slot in range.
            slot_c += adv;
            if (slot_c >= ring_slots) {
                slot_c -= ring_slots;
            }
        } else {
            px += nth;
        }
    }
}

static inline void cv_hcw_hmx_drain(hmx_queue_t q) {
    if (!q) {
        return;
    }
    while (!hmx_queue_empty(q)) {
        (void) hmx_queue_pop_one(q);
    }
}

struct cv_hcw_state {
    struct htp_conv2dhmx_ctx * c;
    const struct htp_conv2dhmx_kernel_params * kp;
    const struct htp_conv2dhmx_hcw_layout * lay;
    __fp16 * wtile_all;
    __fp16 * act_base;
    __fp16 * otile0;
    __fp16 * otile1;
    void * scales;
    uint8_t * ring_base;
    const uint8_t * zero_row_data;
    uint32_t double_tile;
};

static __attribute__((noinline)) int cv_hcw_process_batch(
    const struct cv_hcw_state * st,
    uint32_t batch_tile0,
    uint32_t oh0,
    uint32_t px0,
    uint32_t row_aligned,
    uint32_t rt_n
) {
    const struct htp_conv2dhmx_kernel_params * kp = st->kp;
    const struct htp_conv2dhmx_hcw_layout * lay = st->lay;
    struct htp_conv2dhmx_ctx * c = st->c;

    struct cv_pack_hcw_job pj;
    memset(&pj, 0, sizeof(pj));
    pj.kp = kp;
    pj.act = st->act_base;
    pj.ring_base = st->ring_base;
    pj.slot_bytes = lay->slot_bytes;
    pj.ring_slots = lay->ring_slots;
    pj.zero_row_data = (const __fp16 *) st->zero_row_data;
    pj.oh0 = oh0;
    pj.px0 = px0;
    pj.row_aligned = row_aligned;
    pj.rt_n = rt_n;
    pj.double_tile = st->double_tile;
    pj.status = 0u;
    if (!work_queue_run(c->ctx->work_queue, cv_pack_hcw_worker, &pj,
                        MIN(lay->n_pack_threads, rt_n)) || pj.status != 0u) {
        return HTP_STATUS_INTERNAL_ERR;
    }

    struct cv_hmx_job jobs[2];
    const uint32_t n_col = kp->n_col_tiles;
    const uint32_t n_dot = kp->n_dot_tiles;
    const uint32_t n_store = MIN(c->n_store_threads, rt_n);
    for (uint32_t ct = 0u; ct < n_col; ct++) {
        const uint32_t slot = ct & 1u;
        __fp16 * wtile = st->wtile_all + (size_t) ct * n_dot * 1024u;
        jobs[slot] = (struct cv_hmx_job) {
            st->act_base, wtile, slot ? st->otile1 : st->otile0,
            st->scales, n_dot, rt_n
        };
        if (!hmx_queue_push(c->hmx_q, hmx_queue_make_desc(conv2d_hmx_dot_worker, &jobs[slot]))) {
            FARF(ERROR, "conv2d-hmx-hcw: hmx queue full\n");
            cv_hcw_hmx_drain(c->hmx_q);
            return HTP_STATUS_INTERNAL_ERR;
        }
        if (ct > 0u) {
            hmx_queue_pop(c->hmx_q);
            const uint32_t prev = ct - 1u;
            struct cv_store_job store = {
                c, (prev & 1u) ? st->otile1 : st->otile0,
                batch_tile0, rt_n, prev * CV_TILE_COLS
            };
            if (!work_queue_run(c->ctx->work_queue, cv_store_worker, &store, n_store)) {
                cv_hcw_hmx_drain(c->hmx_q);
                return HTP_STATUS_INTERNAL_ERR;
            }
        }
    }
    hmx_queue_pop(c->hmx_q);
    const uint32_t last = n_col - 1u;
    struct cv_store_job store = {
        c, (last & 1u) ? st->otile1 : st->otile0,
        batch_tile0, rt_n, last * CV_TILE_COLS
    };
    if (!work_queue_run(c->ctx->work_queue, cv_store_worker, &store, n_store)) {
        cv_hcw_hmx_drain(c->hmx_q);
        return HTP_STATUS_INTERNAL_ERR;
    }
    return HTP_STATUS_OK;
}

static inline bool cv_hcw_ring_load(
    dma_queue * q,
    uint8_t * dst_slot,
    dma_addr_t ddr,
    size_t len,
    int32_t * loaded_hi,
    int32_t * ready_hi,
    int32_t row
) {
    uint32_t retries = 0u;
    for (;;) {
        if (dma_queue_push(q, dma_make_data(dst_slot, ddr), len, len, len, 1u)) {
            *loaded_hi = row;
            return true;
        }
        dma_queue_flush(q);
        *ready_hi = *loaded_hi;
        if (++retries > 1024u) {
            return false;
        }
    }
}

static __attribute__((noinline)) int op_conv_2d_hmx_hcw_f16(struct htp_ops_context * octx) {
    if (!octx || !octx->ctx || !octx->src[0] || !octx->src[1] || !octx->dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const struct htp_conv2dhmx_kernel_params * kp =
        (const struct htp_conv2dhmx_kernel_params *) octx->kernel_params;
    if (kp->in_layout != 1u) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (kp->dump_tiles != 0u) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (octx->dst->type != HTP_TYPE_F32 || octx->src[1]->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!octx->ctx->hmx_enabled || octx->ctx->hmx_queue == NULL) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!kp->IC || !kp->IH || !kp->IW || !kp->OC || !kp->OH || !kp->OW ||
        !kp->KH || !kp->KW || !kp->stride || !kp->total_rows ||
        !kp->patch_stride || (kp->patch_stride % 64u) ||
        !kp->k_valid || kp->k_valid > kp->patch_stride ||
        kp->patch_stride - kp->k_valid >= 64u ||
        (uint64_t) kp->IC * kp->KH * kp->KW != kp->k_valid ||
        kp->n_dot_tiles != kp->patch_stride / 32u ||
        kp->n_col_tiles != ((uint64_t) kp->OC + 31u) / 32u ||
        (kp->kernel_type != HTP_TYPE_F16 && kp->kernel_type != HTP_TYPE_F32) ||
        octx->src[0]->type != kp->kernel_type) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (kp->KH != 3u || kp->KW != 3u || kp->stride != 1u || kp->pad != 1u ||
        kp->IW != kp->OW || kp->IH != kp->OH ||
        kp->OW == 0u || (kp->OW % 32u) != 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const struct htp_tensor * w = octx->src[0];
    const struct htp_tensor * a = octx->src[1];
    const struct htp_tensor * o = octx->dst;
    if (a->ne[0] != kp->IW || a->ne[1] != kp->IH || a->ne[2] != kp->IC ||
        w->ne[0] != kp->KW || w->ne[1] != kp->KH || w->ne[2] != kp->IC ||
        w->ne[3] != kp->OC || o->ne[0] != kp->OW || o->ne[1] != kp->OH ||
        o->ne[2] != kp->OC || o->ne[3] == 0u ||
        (uint64_t) kp->OW * kp->OH * o->ne[3] != kp->total_rows ||
        a->ne[3] != o->ne[3]) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t ctx_n_threads = octx->ctx->n_threads;
    struct htp_conv2dhmx_hcw_layout lay;
    if (!htp_conv2dhmx_hcw_layout_build(&lay, kp, octx->ctx->vtcm_size, ctx_n_threads, kp->in_layout)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const size_t row_load_len = (size_t) kp->IC * kp->IW * 2u;
    if (row_load_len == 0u || row_load_len > DMA_MAX_SIZE_24B) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!htp_ops_context_set_n_threads(octx, 1u)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint8_t * const vtcm_base = (uint8_t *) octx->ctx->vtcm_base;
    if (!vtcm_base || ((uintptr_t) vtcm_base & (HTP_CONV2DHMX_HMX_TILE_ALIGN - 1u)) != 0u) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const size_t wall_bytes = lay.wall_bytes;
    const size_t ring_bytes = (size_t) lay.ring_slots * lay.slot_bytes;
    const size_t zero_bytes = lay.zero_row_bytes;
    __fp16 * const wtile_all = (__fp16 *) vtcm_base;
    uint8_t * const ring_base = vtcm_base + wall_bytes;
    uint8_t * const zero_row_base = ring_base + ring_bytes;
    uint8_t * const zero_row_data = zero_row_base + 128u;
    const size_t act_prefix_bytes = wall_bytes + ring_bytes + zero_bytes;
    const size_t act_prefix_aligned = (act_prefix_bytes + HTP_CONV2DHMX_HMX_TILE_ALIGN - 1u) &
                                      ~(size_t) (HTP_CONV2DHMX_HMX_TILE_ALIGN - 1u);
    uint8_t * const act_base = vtcm_base + act_prefix_aligned;
    const size_t act_tile_bytes = (size_t) kp->n_dot_tiles * 1024u * sizeof(__fp16);
    uint8_t * const otile0 = act_base + (size_t) lay.max_rt * act_tile_bytes;
    const uint32_t n_obuf = kp->n_col_tiles > 1u ? 2u : 1u;
    const size_t obuf_bytes = (size_t) lay.max_rt * 1024u * sizeof(__fp16);
    uint8_t * const otile1 = n_obuf > 1u ? otile0 + obuf_bytes : otile0;
    uint8_t * const scales = otile0 + (size_t) n_obuf * obuf_bytes;
    uint8_t * const guard_ptr = vtcm_base + wall_bytes + lay.fixed_bytes +
                                (size_t) lay.max_rt * lay.per_rt_bytes;
    if ((guard_ptr + 128u) > (vtcm_base + octx->ctx->vtcm_size)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (htp_tensor_is_extended(octx->src[1]) || htp_tensor_is_extended(octx->dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    struct htp_conv2dhmx_ctx c;
    memset(&c, 0, sizeof(c));
    c.kp = kp;
    c.ctx = octx->ctx;
    c.n_pack_threads = lay.n_pack_threads;
    c.n_store_threads = (((uint64_t) kp->OH * kp->OW) % 32u)
                      ? 1u : MIN(6u, ctx_n_threads);
    c.src = NULL;
    c.w_addr = (dma_addr_t) octx->src[0]->data;
    c.w_is_f16 = (kp->kernel_type == HTP_TYPE_F16);
    c.wf32 = (!c.w_is_f16 && !htp_tensor_is_extended(octx->src[0]))
           ? (const float *) (uintptr_t) octx->src[0]->data : NULL;
    c.w16 = (c.w_is_f16 && !htp_tensor_is_extended(octx->src[0]))
          ? (const __fp16 *) (uintptr_t) octx->src[0]->data : NULL;
    c.dst = (float *) (uintptr_t) octx->dst->data;
    c.vtcm_act = vtcm_base;
    c.dump_tiles = 0;
    c.hmx_q = octx->ctx->hmx_queue;
    c.total_tiles = lay.n_tiles_all;
    c.vtcm_wall_bytes = lay.wall_bytes;
    c.max_row_tiles = lay.max_rt;

    dma_queue * const dq = octx->ctx->dma[0];
    if (!dq) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    // Weights are shared and built once at the base of VTCM; staging borrows
    // the non-wall region before the ring / zero row / scales are initialised.
    {
        __fp16 * const stage_w = (__fp16 *) (vtcm_base + wall_bytes);
        float * const f32_scratch = (float *) ((uint8_t *) stage_w + lay.stage_bytes);
        const uint32_t n_col = kp->n_col_tiles;
        for (uint32_t ct = 0u; ct < n_col; ct++) {
            if (c.w_is_f16) {
                if (!cv_copy_weight_rows_dma(dq, stage_w, &c, kp, ct * CV_TILE_COLS)) {
                    return HTP_STATUS_INTERNAL_ERR;
                }
            } else {
                cv_build_weight_tiles(dq, stage_w, f32_scratch, &c, kp, ct * CV_TILE_COLS);
            }
            hmx_interleave_cols_to_tiles(
                wtile_all + (size_t) ct * kp->n_dot_tiles * CV_TILE_ELMS,
                stage_w, CV_TILE_COLS, kp->patch_stride,
                (size_t) kp->patch_stride, 1u, 0u, CV_TILE_COLS);
        }
        dma_queue_flush(dq);
    }

    memset(zero_row_base, 0, zero_bytes);
    for (uint32_t s = 0u; s < lay.ring_slots; s++) {
        uint8_t * const slot = ring_base + (size_t) s * lay.slot_bytes;
        memset(slot, 0, 128u);
        memset(slot + 128u + lay.slot_data_bytes, 0, 128u);
    }
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));

    volatile uint32_t * const guard = (volatile uint32_t *) guard_ptr;
    for (uint32_t i = 0u; i < 32u; i++) {
        guard[i] = 0xc02d5afeu;
    }

    const struct cv_hcw_state st = {
        .c = &c,
        .kp = kp,
        .lay = &lay,
        .wtile_all = wtile_all,
        .act_base = (__fp16 *) act_base,
        .otile0 = (__fp16 *) otile0,
        .otile1 = (__fp16 *) otile1,
        .scales = scales,
        .ring_base = ring_base,
        .zero_row_data = zero_row_data,
        .double_tile = (kp->hcw_flags & 1u) ? 1u : 0u,
    };

    const uint32_t IC = kp->IC, IH = kp->IH, IW = kp->IW;
    const uint32_t OH = kp->OH, OW = kp->OW, N = o->ne[3];
    const uint32_t rt_row = lay.rt_per_row;
    const uint32_t max_rt = lay.max_rt;
    const uint32_t S = lay.ring_slots;
    const uint32_t rows_per_batch = max_rt >= rt_row ? (max_rt / rt_row) : 0u;

    int status = HTP_STATUS_OK;
    for (uint32_t n = 0u; n < N && status == HTP_STATUS_OK; n++) {
        int32_t loaded_hi = -1;
        int32_t ready_hi = -1;
        uint32_t oh_next = 0u;
        uint32_t px_next = 0u;

        while (oh_next < OH) {
            uint32_t oh0, krows, px0, rt_n;
            if (rows_per_batch > 0u) {
                oh0 = oh_next;
                krows = MIN(rows_per_batch, OH - oh0);
                px0 = 0u;
                oh_next += krows;
                rt_n = krows * rt_row;
            } else {
                oh0 = oh_next;
                krows = 1u;
                px0 = px_next;
                rt_n = MIN(max_rt, rt_row - px0);
                px_next += rt_n;
                if (px_next >= rt_row) {
                    px_next = 0u;
                    oh_next++;
                }
            }
            const uint32_t batch_tile0 = n * OH * rt_row + oh0 * rt_row + px0;
            const uint32_t oh1 = oh0 + krows - 1u;
            int32_t lo = (int32_t) oh0 - 1;
            if (lo < 0) {
                lo = 0;
            }
            int32_t hi = (int32_t) oh1 + 1;
            if (hi > (int32_t) IH - 1) {
                hi = (int32_t) IH - 1;
            }
            int32_t prefetch_target = hi + 1;
            if (prefetch_target > (int32_t) IH - 1) {
                prefetch_target = (int32_t) IH - 1;
            }
            (void) lo;

            for (int32_t r = loaded_hi + 1; r <= prefetch_target; r++) {
                const uint32_t slot = (uint32_t) r % S;
                uint8_t * const slot_data = ring_base + 128u + (size_t) slot * lay.slot_bytes;
                const dma_addr_t ddr = (dma_addr_t) a->data +
                    (dma_addr_t) (((size_t) n * IH + (size_t) r) * IC * IW) * 2u;
                if (!cv_hcw_ring_load(dq, slot_data, ddr, row_load_len,
                                      &loaded_hi, &ready_hi, r)) {
                    status = HTP_STATUS_INTERNAL_ERR;
                    break;
                }
            }
            if (status != HTP_STATUS_OK) {
                break;
            }
            while (ready_hi < hi) {
                if (ready_hi >= loaded_hi) {
                    status = HTP_STATUS_INTERNAL_ERR;
                    break;
                }
                (void) dma_queue_pop(dq);
                ready_hi++;
            }
            if (status != HTP_STATUS_OK) {
                break;
            }
            status = cv_hcw_process_batch(&st, batch_tile0, oh0, px0,
                                          rows_per_batch > 0u ? 1u : 0u, rt_n);
            if (status != HTP_STATUS_OK) {
                break;
            }
        }
        dma_queue_flush(dq);
    }
    if (status != HTP_STATUS_OK) {
        dma_queue_flush(dq);
        cv_hcw_hmx_drain(octx->ctx->hmx_queue);
        return status;
    }

    for (uint32_t i = 0u; i < 32u; i++) {
        if (guard[i] != 0xc02d5afeu) {
            return HTP_STATUS_INTERNAL_ERR;
        }
    }
    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// HCW-F16 low-res conv path (in_layout == 2, A2). The C8 ABR+UPSCALE producer
// wrote [N][H_low][C][W_low] halfwords into the front 1/8 of the F32 tensor.
// Each low row is fetched with one contiguous 1D DMA into a guarded VTCM ring
// and expanded 2x horizontally in VTCM with Q6_W_vshuff_VVR(-2); vertical 2x
// sharing is implicit because each low row serves two output rows.
// ---------------------------------------------------------------------------

static __attribute__((noinline)) void cv_pack_hcw_lowres_tile(
    const struct htp_conv2dhmx_kernel_params * kp,
    __fp16 * act0,
    __fp16 * act1,
    const __fp16 * low_base[3],
    const uint32_t low_step[3],
    uint32_t ow,
    bool mask_left,
    int32_t right_lane
) {
    const uint32_t IC = kp->IC;
    const uint32_t n_dot = kp->n_dot_tiles;
    const uint32_t n_pairs = n_dot * 16u;
    const bool pair = act1 != NULL;
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector mask_l0 = hvx_vmem(cv_hcw_mask_lane0_h16);
    const HVX_Vector mask_l31 = hvx_vmem(cv_hcw_mask_lane31_h16);
    const HVX_Vector mask_l63 = hvx_vmem(cv_hcw_mask_lane63_h16);
    const bool mr31 = (right_lane == 31);
    const bool mr63 = (right_lane == 63);
    HVX_Vector * const o0 = (HVX_Vector *) act0;
    HVX_Vector * const o1 = pair ? (HVX_Vector *) act1 : NULL;
    const uint32_t a = ow >> 1;

    uint32_t k = 0u;
    HVX_Vector u_even = zero;
    for (uint32_t ic = 0u; ic < IC; ic++) {
        for (uint32_t kh = 0u; kh < 3u; kh++) {
            // low_base/low_step keep base 4-byte aligned and a is a multiple of
            // 16 halfwords, so base+a is 4-byte aligned. The two odd halfword
            // neighbours (a-1, a+1) are produced from 4-byte-aligned 128B loads
            // plus byte valign; only lanes 0..31 of each loaded vector feed the
            // vshuff(-2) expansions below.
            const uintptr_t base_addr =
                (uintptr_t) low_base[kh] + (size_t) ic * (size_t) low_step[kh] * 2u;
            const uintptr_t p0 = base_addr + (size_t) a * 2u;
            const HVX_Vector v_0 = hvx_vmemu((const __fp16 *) p0);
            const HVX_Vector v_m_al = hvx_vmemu((const __fp16 *) (p0 - 4u));
            const HVX_Vector v_m = Q6_V_valign_VVR(zero, v_m_al, 2u);
            const HVX_Vector v_p = Q6_V_valign_VVR(zero, v_0, 2u);

#define CV_HCW_LOWRES_EMIT(U)                                                               \
            do {                                                                            \
                if (k & 1u) {                                                               \
                    const HVX_VectorPair pr = Q6_W_vshuff_VVR((U), u_even, -2);             \
                    o0[k >> 1] = Q6_V_lo_W(pr);                                             \
                    if (pair) {                                                             \
                        o1[k >> 1] = Q6_V_hi_W(pr);                                         \
                    }                                                                       \
                } else {                                                                    \
                    u_even = (U);                                                           \
                }                                                                           \
                k++;                                                                        \
            } while (0)

            HVX_Vector u = Q6_V_lo_W(Q6_W_vshuff_VVR(v_0, v_m, -2));
            if (mask_left) {
                u = Q6_V_vand_VV(u, mask_l0);
            }
            CV_HCW_LOWRES_EMIT(u);

            u = Q6_V_lo_W(Q6_W_vshuff_VVR(v_0, v_0, -2));
            CV_HCW_LOWRES_EMIT(u);

            u = Q6_V_lo_W(Q6_W_vshuff_VVR(v_p, v_0, -2));
            if (mr63) {
                u = Q6_V_vand_VV(u, mask_l63);
            } else if (mr31) {
                u = Q6_V_vand_VV(u, mask_l31);
            }
            CV_HCW_LOWRES_EMIT(u);
#undef CV_HCW_LOWRES_EMIT
        }
    }
    const uint32_t n_written = (k + 1u) >> 1;
    if (k & 1u) {
        const HVX_VectorPair pr = Q6_W_vshuff_VVR(zero, u_even, -2);
        o0[k >> 1] = Q6_V_lo_W(pr);
        if (pair) {
            o1[k >> 1] = Q6_V_hi_W(pr);
        }
    }
    for (uint32_t p = n_written; p < n_pairs; p++) {
        o0[p] = zero;
        if (pair) {
            o1[p] = zero;
        }
    }
}

static __attribute__((noinline)) void cv_pack_hcw_lowres_worker(unsigned int nth, unsigned int ith, void * data) {
    struct cv_pack_hcw_job * j = (struct cv_pack_hcw_job *) data;
    const struct htp_conv2dhmx_kernel_params * kp = j->kp;
    const uint32_t IH = kp->IH, IW = kp->IW, OW = kp->OW;
    const uint32_t Wl = IW >> 1;
    const uint32_t n_dot = kp->n_dot_tiles;
    const uint32_t rt_row = OW >> 5;
    const uint32_t ring_slots = j->ring_slots;
    const uint32_t slot_bytes = j->slot_bytes;
    uint8_t * const ring_data = (uint8_t *) j->ring_base + 128u;
    uint8_t * const ring_last = ring_data + (size_t) (ring_slots - 1u) * slot_bytes;
    const __fp16 * const zrow = j->zero_row_data;
    const uint32_t rt_n = j->rt_n;
    const bool row_aligned = j->row_aligned != 0u;

    // Low rows serve two output rows each, so the ring slot is indexed by
    // yl = ih >> 1. oh/px and yl/slot advance incrementally (no per-tile div).
    uint32_t oh, px, d_px, d_oh;
    if (row_aligned) {
        const uint32_t oh_off = ith / rt_row;
        px = ith - oh_off * rt_row;
        oh = j->oh0 + oh_off;
        d_px = nth % rt_row;
        d_oh = nth / rt_row;
    } else {
        oh = j->oh0;
        px = j->px0 + ith;
        d_px = nth;
        d_oh = 0u;
    }
    uint32_t yl_c = oh >> 1;
    uint32_t slot_c = yl_c % ring_slots;

    for (uint32_t i = ith; i < rt_n; i += nth) {
        if (!(j->double_tile && (px & 1u) && i >= 1u)) {
            const uint32_t ow = px << 5;
            const bool pair = j->double_tile && ((px & 1u) == 0u) &&
                              (px + 1u < rt_row) && (i + 1u < rt_n);
            __fp16 * const act0 = j->act + (size_t) i * n_dot * 1024u;
            __fp16 * const act1 = pair
                ? j->act + (size_t) (i + 1u) * n_dot * 1024u : NULL;
            const bool mask_left = (px == 0u);
            int32_t right_lane = -1;
            if (pair && px + 2u == rt_row) {
                right_lane = 63;
            } else if (!pair && px + 1u == rt_row) {
                right_lane = 31;
            }

            uint8_t * const sp = ring_data + (size_t) slot_c * slot_bytes;
            uint8_t * const sm = (slot_c == 0u) ? ring_last : (sp - slot_bytes);
            uint8_t * const sn = (slot_c + 1u == ring_slots) ? ring_data : (sp + slot_bytes);
            const bool oh_odd = (oh & 1u) != 0u;
            const __fp16 * low_base[3];
            uint32_t low_step[3];
            if (oh == 0u) {
                low_base[0] = zrow;
                low_step[0] = 0u;
            } else {
                low_base[0] = (const __fp16 *) (oh_odd ? sp : sm);
                low_step[0] = Wl;
            }
            low_base[1] = (const __fp16 *) sp;
            low_step[1] = Wl;
            if (oh + 1u >= IH) {
                low_base[2] = zrow;
                low_step[2] = 0u;
            } else {
                low_base[2] = (const __fp16 *) (oh_odd ? sn : sp);
                low_step[2] = Wl;
            }
            cv_pack_hcw_lowres_tile(kp, act0, act1, low_base, low_step, ow, mask_left, right_lane);
        }

        if (row_aligned) {
            px += d_px;
            oh += d_oh;
            if (px >= rt_row) {
                px -= rt_row;
                oh += 1u;
            }
            const uint32_t yl_new = oh >> 1;
            slot_c += yl_new - yl_c;
            while (slot_c >= ring_slots) {
                slot_c -= ring_slots;
            }
            yl_c = yl_new;
        } else {
            px += nth;
        }
    }
}

static __attribute__((noinline)) int cv_hcw_lowres_process_batch(
    const struct cv_hcw_state * st,
    uint32_t batch_tile0,
    uint32_t oh0,
    uint32_t px0,
    uint32_t row_aligned,
    uint32_t rt_n
) {
    const struct htp_conv2dhmx_kernel_params * kp = st->kp;
    const struct htp_conv2dhmx_hcw_layout * lay = st->lay;
    struct htp_conv2dhmx_ctx * c = st->c;

    struct cv_pack_hcw_job pj;
    memset(&pj, 0, sizeof(pj));
    pj.kp = kp;
    pj.act = st->act_base;
    pj.ring_base = st->ring_base;
    pj.slot_bytes = lay->slot_bytes;
    pj.ring_slots = lay->ring_slots;
    pj.zero_row_data = (const __fp16 *) st->zero_row_data;
    pj.oh0 = oh0;
    pj.px0 = px0;
    pj.row_aligned = row_aligned;
    pj.rt_n = rt_n;
    pj.double_tile = st->double_tile;
    pj.status = 0u;
    if (!work_queue_run(c->ctx->work_queue, cv_pack_hcw_lowres_worker, &pj,
                        MIN(lay->n_pack_threads, rt_n)) || pj.status != 0u) {
        return HTP_STATUS_INTERNAL_ERR;
    }

    struct cv_hmx_job jobs[2];
    const uint32_t n_col = kp->n_col_tiles;
    const uint32_t n_dot = kp->n_dot_tiles;
    const uint32_t n_store = MIN(c->n_store_threads, rt_n);
    for (uint32_t ct = 0u; ct < n_col; ct++) {
        const uint32_t slot = ct & 1u;
        __fp16 * wtile = st->wtile_all + (size_t) ct * n_dot * 1024u;
        jobs[slot] = (struct cv_hmx_job) {
            st->act_base, wtile, slot ? st->otile1 : st->otile0,
            st->scales, n_dot, rt_n
        };
        if (!hmx_queue_push(c->hmx_q, hmx_queue_make_desc(conv2d_hmx_dot_worker, &jobs[slot]))) {
            FARF(ERROR, "conv2d-hmx-hcw-lowres: hmx queue full\n");
            cv_hcw_hmx_drain(c->hmx_q);
            return HTP_STATUS_INTERNAL_ERR;
        }
        if (ct > 0u) {
            hmx_queue_pop(c->hmx_q);
            const uint32_t prev = ct - 1u;
            struct cv_store_job store = {
                c, (prev & 1u) ? st->otile1 : st->otile0,
                batch_tile0, rt_n, prev * CV_TILE_COLS
            };
            if (!work_queue_run(c->ctx->work_queue, cv_store_worker, &store, n_store)) {
                cv_hcw_hmx_drain(c->hmx_q);
                return HTP_STATUS_INTERNAL_ERR;
            }
        }
    }
    hmx_queue_pop(c->hmx_q);
    const uint32_t last = n_col - 1u;
    struct cv_store_job store = {
        c, (last & 1u) ? st->otile1 : st->otile0,
        batch_tile0, rt_n, last * CV_TILE_COLS
    };
    if (!work_queue_run(c->ctx->work_queue, cv_store_worker, &store, n_store)) {
        cv_hcw_hmx_drain(c->hmx_q);
        return HTP_STATUS_INTERNAL_ERR;
    }
    return HTP_STATUS_OK;
}

static __attribute__((noinline)) int op_conv_2d_hmx_hcw_lowres_f16(struct htp_ops_context * octx) {
    if (!octx || !octx->ctx || !octx->src[0] || !octx->src[1] || !octx->dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const struct htp_conv2dhmx_kernel_params * kp =
        (const struct htp_conv2dhmx_kernel_params *) octx->kernel_params;
    if (kp->in_layout != 2u) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (kp->dump_tiles != 0u) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (octx->dst->type != HTP_TYPE_F32 || octx->src[1]->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!octx->ctx->hmx_enabled || octx->ctx->hmx_queue == NULL) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!kp->IC || !kp->IH || !kp->IW || !kp->OC || !kp->OH || !kp->OW ||
        !kp->KH || !kp->KW || !kp->stride || !kp->total_rows ||
        !kp->patch_stride || (kp->patch_stride % 64u) ||
        !kp->k_valid || kp->k_valid > kp->patch_stride ||
        kp->patch_stride - kp->k_valid >= 64u ||
        (uint64_t) kp->IC * kp->KH * kp->KW != kp->k_valid ||
        kp->n_dot_tiles != kp->patch_stride / 32u ||
        kp->n_col_tiles != ((uint64_t) kp->OC + 31u) / 32u ||
        (kp->kernel_type != HTP_TYPE_F16 && kp->kernel_type != HTP_TYPE_F32) ||
        octx->src[0]->type != kp->kernel_type) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (kp->KH != 3u || kp->KW != 3u || kp->stride != 1u || kp->pad != 1u ||
        kp->IW != kp->OW || kp->IH != kp->OH ||
        kp->OW == 0u || (kp->OW % 32u) != 0u ||
        (kp->IW % 2u) != 0u || (kp->IH % 2u) != 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const uint32_t Wl = kp->IW / 2u;
    const uint32_t Hl = kp->IH / 2u;
    if (Wl < 16u || (Wl % 16u) != 0u || Hl == 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const struct htp_tensor * w = octx->src[0];
    const struct htp_tensor * a = octx->src[1];
    const struct htp_tensor * o = octx->dst;
    if (a->ne[0] != kp->IW || a->ne[1] != kp->IH || a->ne[2] != kp->IC ||
        w->ne[0] != kp->KW || w->ne[1] != kp->KH || w->ne[2] != kp->IC ||
        w->ne[3] != kp->OC || o->ne[0] != kp->OW || o->ne[1] != kp->OH ||
        o->ne[2] != kp->OC || o->ne[3] == 0u ||
        (uint64_t) kp->OW * kp->OH * o->ne[3] != kp->total_rows ||
        a->ne[3] != o->ne[3]) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t ctx_n_threads = octx->ctx->n_threads;
    struct htp_conv2dhmx_hcw_layout lay;
    if (!htp_conv2dhmx_hcw_layout_build(&lay, kp, octx->ctx->vtcm_size, ctx_n_threads, kp->in_layout)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const size_t row_load_len = (size_t) kp->IC * (size_t) Wl * 2u;
    if (row_load_len == 0u || row_load_len > DMA_MAX_SIZE_24B) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!htp_ops_context_set_n_threads(octx, 1u)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint8_t * const vtcm_base = (uint8_t *) octx->ctx->vtcm_base;
    if (!vtcm_base || ((uintptr_t) vtcm_base & (HTP_CONV2DHMX_HMX_TILE_ALIGN - 1u)) != 0u) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const size_t wall_bytes = lay.wall_bytes;
    const size_t ring_bytes = (size_t) lay.ring_slots * lay.slot_bytes;
    const size_t zero_bytes = lay.zero_row_bytes;
    __fp16 * const wtile_all = (__fp16 *) vtcm_base;
    uint8_t * const ring_base = vtcm_base + wall_bytes;
    uint8_t * const zero_row_base = ring_base + ring_bytes;
    uint8_t * const zero_row_data = zero_row_base + 128u;
    const size_t act_prefix_bytes = wall_bytes + ring_bytes + zero_bytes;
    const size_t act_prefix_aligned = (act_prefix_bytes + HTP_CONV2DHMX_HMX_TILE_ALIGN - 1u) &
                                      ~(size_t) (HTP_CONV2DHMX_HMX_TILE_ALIGN - 1u);
    uint8_t * const act_base = vtcm_base + act_prefix_aligned;
    const size_t act_tile_bytes = (size_t) kp->n_dot_tiles * 1024u * sizeof(__fp16);
    uint8_t * const otile0 = act_base + (size_t) lay.max_rt * act_tile_bytes;
    const uint32_t n_obuf = kp->n_col_tiles > 1u ? 2u : 1u;
    const size_t obuf_bytes = (size_t) lay.max_rt * 1024u * sizeof(__fp16);
    uint8_t * const otile1 = n_obuf > 1u ? otile0 + obuf_bytes : otile0;
    uint8_t * const scales = otile0 + (size_t) n_obuf * obuf_bytes;
    uint8_t * const guard_ptr = vtcm_base + wall_bytes + lay.fixed_bytes +
                                (size_t) lay.max_rt * lay.per_rt_bytes;
    if ((guard_ptr + 128u) > (vtcm_base + octx->ctx->vtcm_size)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (htp_tensor_is_extended(octx->src[1]) || htp_tensor_is_extended(octx->dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    struct htp_conv2dhmx_ctx c;
    memset(&c, 0, sizeof(c));
    c.kp = kp;
    c.ctx = octx->ctx;
    c.n_pack_threads = lay.n_pack_threads;
    c.n_store_threads = (((uint64_t) kp->OH * kp->OW) % 32u)
                      ? 1u : MIN(6u, ctx_n_threads);
    c.src = NULL;
    c.w_addr = (dma_addr_t) octx->src[0]->data;
    c.w_is_f16 = (kp->kernel_type == HTP_TYPE_F16);
    c.wf32 = (!c.w_is_f16 && !htp_tensor_is_extended(octx->src[0]))
           ? (const float *) (uintptr_t) octx->src[0]->data : NULL;
    c.w16 = (c.w_is_f16 && !htp_tensor_is_extended(octx->src[0]))
          ? (const __fp16 *) (uintptr_t) octx->src[0]->data : NULL;
    c.dst = (float *) (uintptr_t) octx->dst->data;
    c.vtcm_act = vtcm_base;
    c.dump_tiles = 0;
    c.hmx_q = octx->ctx->hmx_queue;
    c.total_tiles = lay.n_tiles_all;
    c.vtcm_wall_bytes = lay.wall_bytes;
    c.max_row_tiles = lay.max_rt;

    dma_queue * const dq = octx->ctx->dma[0];
    if (!dq) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    {
        __fp16 * const stage_w = (__fp16 *) (vtcm_base + wall_bytes);
        float * const f32_scratch = (float *) ((uint8_t *) stage_w + lay.stage_bytes);
        const uint32_t n_col = kp->n_col_tiles;
        for (uint32_t ct = 0u; ct < n_col; ct++) {
            if (c.w_is_f16) {
                if (!cv_copy_weight_rows_dma(dq, stage_w, &c, kp, ct * CV_TILE_COLS)) {
                    return HTP_STATUS_INTERNAL_ERR;
                }
            } else {
                cv_build_weight_tiles(dq, stage_w, f32_scratch, &c, kp, ct * CV_TILE_COLS);
            }
            hmx_interleave_cols_to_tiles(
                wtile_all + (size_t) ct * kp->n_dot_tiles * CV_TILE_ELMS,
                stage_w, CV_TILE_COLS, kp->patch_stride,
                (size_t) kp->patch_stride, 1u, 0u, CV_TILE_COLS);
        }
        dma_queue_flush(dq);
    }

    memset(zero_row_base, 0, zero_bytes);
    for (uint32_t s = 0u; s < lay.ring_slots; s++) {
        uint8_t * const slot = ring_base + (size_t) s * lay.slot_bytes;
        memset(slot, 0, 128u);
        memset(slot + 128u + lay.slot_data_bytes, 0, 128u);
    }
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));

    volatile uint32_t * const guard = (volatile uint32_t *) guard_ptr;
    for (uint32_t i = 0u; i < 32u; i++) {
        guard[i] = 0xc02d5afeu;
    }

    const struct cv_hcw_state st = {
        .c = &c,
        .kp = kp,
        .lay = &lay,
        .wtile_all = wtile_all,
        .act_base = (__fp16 *) act_base,
        .otile0 = (__fp16 *) otile0,
        .otile1 = (__fp16 *) otile1,
        .scales = scales,
        .ring_base = ring_base,
        .zero_row_data = zero_row_data,
        .double_tile = (kp->hcw_flags & 1u) ? 1u : 0u,
    };

    const uint32_t IC = kp->IC;
    const uint32_t OH = kp->OH, OW = kp->OW, N = o->ne[3];
    const uint32_t rt_row = lay.rt_per_row;
    const uint32_t max_rt = lay.max_rt;
    const uint32_t S = lay.ring_slots;
    const uint32_t rows_per_batch = max_rt >= rt_row ? (max_rt / rt_row) : 0u;

    int status = HTP_STATUS_OK;
    for (uint32_t n = 0u; n < N && status == HTP_STATUS_OK; n++) {
        int32_t loaded_hi = -1;
        int32_t ready_hi = -1;
        uint32_t oh_next = 0u;
        uint32_t px_next = 0u;

        while (oh_next < OH) {
            uint32_t oh0, krows, px0, rt_n;
            if (rows_per_batch > 0u) {
                oh0 = oh_next;
                krows = MIN(rows_per_batch, OH - oh0);
                px0 = 0u;
                oh_next += krows;
                rt_n = krows * rt_row;
            } else {
                oh0 = oh_next;
                krows = 1u;
                px0 = px_next;
                rt_n = MIN(max_rt, rt_row - px0);
                px_next += rt_n;
                if (px_next >= rt_row) {
                    px_next = 0u;
                    oh_next++;
                }
            }
            const uint32_t batch_tile0 = n * OH * rt_row + oh0 * rt_row + px0;
            const uint32_t oh1 = oh0 + krows - 1u;
            int32_t yl_max = (int32_t) ((oh1 + 1u) >> 1);
            if (yl_max > (int32_t) Hl - 1) {
                yl_max = (int32_t) Hl - 1;
            }
            int32_t prefetch_target = yl_max + 1;
            if (prefetch_target > (int32_t) Hl - 1) {
                prefetch_target = (int32_t) Hl - 1;
            }

            for (int32_t r = loaded_hi + 1; r <= prefetch_target; r++) {
                const uint32_t slot = (uint32_t) r % S;
                uint8_t * const slot_data = ring_base + 128u + (size_t) slot * lay.slot_bytes;
                const dma_addr_t ddr = (dma_addr_t) a->data +
                    (dma_addr_t) (((size_t) n * Hl + (size_t) r) * IC * Wl) * 2u;
                if (!cv_hcw_ring_load(dq, slot_data, ddr, row_load_len,
                                      &loaded_hi, &ready_hi, r)) {
                    status = HTP_STATUS_INTERNAL_ERR;
                    break;
                }
            }
            if (status != HTP_STATUS_OK) {
                break;
            }
            while (ready_hi < yl_max) {
                if (ready_hi >= loaded_hi) {
                    status = HTP_STATUS_INTERNAL_ERR;
                    break;
                }
                (void) dma_queue_pop(dq);
                ready_hi++;
            }
            if (status != HTP_STATUS_OK) {
                break;
            }
            status = cv_hcw_lowres_process_batch(&st, batch_tile0, oh0, px0,
                                                 rows_per_batch > 0u ? 1u : 0u, rt_n);
            if (status != HTP_STATUS_OK) {
                break;
            }
        }
        dma_queue_flush(dq);
    }
    if (status != HTP_STATUS_OK) {
        dma_queue_flush(dq);
        cv_hcw_hmx_drain(octx->ctx->hmx_queue);
        return status;
    }

    for (uint32_t i = 0u; i < 32u; i++) {
        if (guard[i] != 0xc02d5afeu) {
            return HTP_STATUS_INTERNAL_ERR;
        }
    }
    return HTP_STATUS_OK;
}

int op_conv_2d_hmx(struct htp_ops_context * octx) {
    const struct htp_conv2dhmx_kernel_params * kp =
        (const struct htp_conv2dhmx_kernel_params *) octx->kernel_params;
    if (kp->in_layout > 2u) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (kp->in_layout && kp->dump_tiles) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (kp->in_layout != 0u && kp->act_dma != 0u) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (kp->in_layout == 1u) {
        return op_conv_2d_hmx_hcw_f16(octx);
    }
    if (kp->in_layout == 2u) {
        return op_conv_2d_hmx_hcw_lowres_f16(octx);
    }
    if (octx->dst->type != HTP_TYPE_F32 || octx->src[0] == NULL || octx->src[1] == NULL) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!octx->ctx->hmx_enabled) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!kp->IC || !kp->IH || !kp->IW || !kp->OC || !kp->OH || !kp->OW ||
        !kp->KH || !kp->KW || !kp->stride || !kp->total_rows ||
        !kp->patch_stride || kp->patch_stride % 64 || kp->dump_tiles > 7 ||
        !kp->k_valid || kp->k_valid > kp->patch_stride ||
        kp->patch_stride - kp->k_valid >= 64 ||
        (uint64_t) kp->IC * kp->KH * kp->KW != kp->k_valid ||
        kp->n_dot_tiles != kp->patch_stride / 32 ||
        kp->n_col_tiles != ((uint64_t) kp->OC + 31) / 32 ||
        octx->src[1]->type != HTP_TYPE_F32 ||
        (kp->kernel_type != HTP_TYPE_F16 && kp->kernel_type != HTP_TYPE_F32) ||
        octx->src[0]->type != kp->kernel_type) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (octx->src[1]->ne[0] != kp->IW || octx->src[1]->ne[1] != kp->IH ||
        octx->src[1]->ne[2] != kp->IC || octx->src[0]->ne[0] != kp->KW ||
        octx->src[0]->ne[1] != kp->KH || octx->src[0]->ne[2] != kp->IC ||
        octx->src[0]->ne[3] != kp->OC || octx->dst->ne[0] != kp->OW ||
        octx->dst->ne[1] != kp->OH || octx->dst->ne[2] != kp->OC ||
        (uint64_t) kp->OW * kp->OH * octx->dst->ne[3] != kp->total_rows ||
        octx->src[1]->ne[3] != octx->dst->ne[3]) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const size_t output_elements = (size_t) kp->total_rows * kp->OC;
    const size_t dump_elements = kp->dump_tiles == 7 ? 4100 :
                                 kp->dump_tiles == 5 ? 2048 :
                                 kp->dump_tiles == 6 ? 96 : 1024;
    if (kp->dump_tiles && kp->dump_tiles != 4 && output_elements < dump_elements) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint32_t n_threads = kp->n_threads ? kp->n_threads : octx->ctx->n_threads;
    if (n_threads > octx->ctx->n_threads) {
        n_threads = octx->ctx->n_threads;
    }
    // The HMX queue requires a single producer and completion owner.
    n_threads = 1;
    if (!htp_ops_context_set_n_threads(octx, n_threads)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    // Shared with the host mirror: original direct budget when act_dma is 0 or
    // not eligible; otherwise the same act/result tiles plus double-buffered
    // activation staging (and the non-dump staging reservation is reclaimed).
    struct cv_conv_hmx_plan plan;
    if (!cv_conv_hmx_plan_build(kp, kp->n_threads, octx->ctx->n_threads,
                                octx->ctx->vtcm_size, kp->act_dma, &plan)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (plan.act_dma) {
        // DMA addresses are 32-bit on v79; fail closed to the direct packer if
        // the source tensor or VTCM guard region cannot be addressed.
        const uint64_t N = (uint64_t) octx->src[1]->ne[3];
        const uint64_t src_base = (uint64_t) (uintptr_t) octx->src[1]->data;
        const uint64_t src_bytes = (uint64_t) kp->IC * kp->IH * kp->IW * N * sizeof(float);
        const uint64_t vbase = (uint64_t) (uintptr_t) octx->ctx->vtcm_base;
        const uint64_t vend = vbase + (uint64_t) plan.wall_bytes + (uint64_t) plan.per_thread + 128u;
        if (src_base + src_bytes > 0x100000000ull || vend > 0x100000000ull) {
            if (!cv_conv_hmx_plan_build(kp, kp->n_threads, octx->ctx->n_threads,
                                        octx->ctx->vtcm_size, 0u, &plan)) {
                return HTP_STATUS_NO_SUPPORT;
            }
        }
    }
    const uint32_t n_pack_threads = plan.n_pack_threads;
    const size_t wall_bytes = plan.wall_bytes;
    const size_t per_rt = plan.per_rt;
    const uint32_t n_tiles_all = kp->total_rows / CV_TILE_ROWS + (kp->total_rows % CV_TILE_ROWS != 0);
    const uint32_t max_rt = plan.max_rt;
    const size_t per_thread = plan.per_thread;
    if (!htp_ops_context_set_n_threads(octx, n_threads)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct htp_conv2dhmx_ctx c = { 0 };
    c.kp     = kp;
    c.ctx    = octx->ctx;
    c.n_pack_threads = n_pack_threads;
    // The output store pass is bandwidth-bound and was serialised only because
    // the HMX queue has a single producer; the store itself is independent.
    // Each row tile stores exactly 32 whole 128 B lines when the channel-row
    // stride (OH*OW floats) and the 32-float tile step are both 128 B aligned,
    // i.e. OH*OW % 32 == 0. Only then are adjacent row tiles line-disjoint, so
    // workers never read-modify-write a shared line; other geometries stay
    // serial to keep the result race-free.
    c.n_store_threads = (kp->dump_tiles || ((uint64_t) kp->OH * kp->OW) % 32) ? 1
                        : MIN(6u, octx->ctx->n_threads);
    if (htp_tensor_is_extended(octx->src[1]) || htp_tensor_is_extended(octx->dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (kp->dump_tiles && htp_tensor_is_extended(octx->src[0])) {
        return HTP_STATUS_NO_SUPPORT;
    }

    c.src      = (const float *) (uintptr_t) octx->src[1]->data;
    c.w_addr   = (dma_addr_t) octx->src[0]->data;
    c.w_is_f16 = (kp->kernel_type == HTP_TYPE_F16);
    c.wf32     = (!c.w_is_f16 && !htp_tensor_is_extended(octx->src[0])) ? (const float *) (uintptr_t) octx->src[0]->data : NULL;
    c.w16      = (c.w_is_f16  && !htp_tensor_is_extended(octx->src[0])) ? (const __fp16 *) (uintptr_t) octx->src[0]->data : NULL;
    c.dst      = (float *) (uintptr_t) octx->dst->data;
    // The DSP's getenv() does not observe the host environment, so a dump
    // request has to arrive through kernel_params like every other value.
    c.dump_tiles = kp->dump_tiles;
    c.hmx_q  = octx->ctx->hmx_queue;
    if (c.hmx_q == NULL) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t pth = MIN(n_threads, n_tiles_all);
    const uint32_t per = (n_tiles_all + pth - 1) / pth;

    c.vtcm_act          = (uint8_t *) octx->ctx->vtcm_base;
    c.total_tiles       = n_tiles_all;
    c.tiles_per_thread  = per;
    c.stride_per_thread = (uint32_t) per_thread;
    c.vtcm_wall_bytes   = (uint32_t) wall_bytes;
    c.max_row_tiles     = max_rt;
    c.act_dma           = plan.act_dma;
    c.act_dma_slot      = plan.slot_bytes;
    c.act_dma_stage     = plan.act_dma
                        ? (uint8_t *) c.vtcm_act + wall_bytes + (size_t) max_rt * per_rt + 256
                        : NULL;

    // Build the shared weight tiles once, before any worker runs. They sit at the
    // base of VTCM so every worker sees the same copy.
    {
        __fp16 * wtile_all = (__fp16 *) c.vtcm_act;
        // Built before work_queue_run(), so worker 0's slab is still free to use
        // as the staging buffer.
        const size_t stage_bytes = ((size_t) kp->patch_stride * 32u * 2u + 127u) & ~(size_t) 127u;
        __fp16 * stage_w   = (__fp16 *) ((uint8_t *) c.vtcm_act + wall_bytes);
        // per_thread >= stage_bytes + 256 + per_rt, so 256 B right after stage_w
        // is always within VTCM during serial weight preparation.
        float * f32_scratch = (float *) ((uint8_t *) stage_w + stage_bytes);
        dma_queue * wdma = octx->ctx->dma[0];
        for (uint32_t ct = 0; ct < kp->n_col_tiles; ct++) {
            if (c.w_is_f16) {
                // DMA path: cv_copy_weight_rows_dma pops the descriptor before
                // returning, so the staging rows are complete when it is done.
                if (!cv_copy_weight_rows_dma(wdma, stage_w, &c, kp, ct * CV_TILE_COLS)) {
                    return HTP_STATUS_INTERNAL_ERR;
                }
            } else {
                cv_build_weight_tiles(wdma, stage_w, f32_scratch, &c, kp, ct * CV_TILE_COLS);
            }
            // Weights are the HMX A operand: 32 cout rows x k -> [pixel-major] tiles
            // via the row-pair column interleave (no per-row-tile transpose).
            hmx_interleave_cols_to_tiles(wtile_all + (size_t) ct * kp->n_dot_tiles * CV_TILE_ELMS,
                                         stage_w, CV_TILE_COLS, kp->patch_stride,
                                         (size_t) kp->patch_stride, 1,
                                         0, CV_TILE_COLS);
        }
    }

    volatile uint32_t * guard = (volatile uint32_t *) ((uint8_t *) c.vtcm_act + wall_bytes + per_thread);
    for (uint32_t i = 0; i < 32; i++) {
        guard[i] = 0xc02d5afeu;
    }
    conv2d_hmx_thread(1, 0, &c);
    for (uint32_t i = 0; i < 32; i++) {
        if (guard[i] != 0xc02d5afeu) {
            return HTP_STATUS_INTERNAL_ERR;
        }
    }
    if (c.failed) {
        return HTP_STATUS_INTERNAL_ERR;
    }
    return HTP_STATUS_OK;
}
