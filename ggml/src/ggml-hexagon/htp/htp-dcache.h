#ifndef HTP_DCACHE_H
#define HTP_DCACHE_H

#include <stdint.h>
#include <string.h>
#include "hex-common.h"
#include "htp-ops.h"

#define HTP_MAX_DIRTY_RANGES           256
#define HTP_DCACHE_BLOCK_SIZE          (HEX_L2_LINE_SIZE * 4) // flush granularity (chunks per thread)
#define HTP_DCACHE_FLUSH_WQ_THRESHOLD  (4 * 1024)
#define HTP_DCACHE_FLUSH_ALL_THRESHOLD (4 * 1024 * 1024)
#define HTP_DCACHE_MAX_BATCH_TENSORS   MAX(HTP_OP_MAX_INPUTS, HTP_OP_MAX_OUTPUTS)

struct htp_dirty_range {
    uint32_t start;
    uint32_t end;
};

struct htp_l2flush_range {
    uint32_t start;       // line-aligned start address
    uint32_t end;         // line-aligned end address
    uint32_t block_first; // global block index of this range's first block
    uint32_t n_blocks;    // number of HTP_DCACHE_BLOCK_SIZE chunks (last may be partial)
};

struct htp_l2flush_multi_task {
    struct htp_l2flush_range  ranges[HTP_MAX_DIRTY_RANGES];
    uint32_t                  n_ranges;
    uint32_t                  total_blocks;
    uint32_t                  blocks_per_hvx;
};

// Compute the byte span [start_out, start_out + size_out) for a worker's
// block slice [lo, hi) within rg, using subtraction so high 32-bit VA ranges
// up to 0xffffffc0 never overflow uint32_t and bypass rg->end clamping.
static inline void htp_dcache_l2flush_chunk(
        const struct htp_l2flush_range * rg,
        uint32_t lo,
        uint32_t hi,
        uint32_t * start_out,
        uint32_t * size_out) {
    const uint32_t s         = rg->start + (lo - rg->block_first) * HTP_DCACHE_BLOCK_SIZE;
    const uint32_t rem       = rg->end - s;
    const uint32_t blk_bytes = (hi - lo) * HTP_DCACHE_BLOCK_SIZE;
    *start_out = s;
    *size_out  = blk_bytes < rem ? blk_bytes : rem;
}

// DSP-local internal flag (bit 31, never sent over wire) for VTCM-pinned transient tensors.
#ifndef HTP_TENSOR_VTCM_PINNED
#define HTP_TENSOR_VTCM_PINNED (1U << 31)
#endif

// Return the HEX_DCACHE_LINE_SIZE-aligned 32-bit DSP VA range [start_out, end_out)
// tracked by the dirty-range cache table, or false for weights, fences, VTCM-pinned
// transient tensors, empty tensors, or 64-bit extended-VA DMA-only tensors.
static inline bool htp_dcache_tensor_range(const struct htp_tensor * t, uint32_t * start_out, uint32_t * end_out) {
    if (!t || t->size == 0 || (t->flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_FENCE | HTP_TENSOR_VTCM_PINNED)) || (t->data >> 32) != 0) {
        return false;
    }
    const uint64_t mask      = (uint64_t) (HEX_DCACHE_LINE_SIZE - 1u);
    const uint64_t raw_start = t->data;
    const uint64_t raw_end   = raw_start + (uint64_t) t->size;
    const uint64_t aligned_s = raw_start & ~mask;
    const uint64_t aligned_e = (raw_end + mask) & ~mask;
    if (aligned_s == 0 || aligned_e > 0xffffffffULL || aligned_e <= aligned_s) {
        return false;
    }
    *start_out = (uint32_t) aligned_s;
    *end_out   = (uint32_t) aligned_e;
    return true;
}

// Collect the exact dirty sub-ranges intersecting tensors[0..n-1].
// Emits at most one clipped [lo, hi) range per active dirty slot (guaranteed
// <= HTP_MAX_DIRTY_RANGES and strictly bounded by the actual dirty bytes), so a
// large clean tensor that overlaps a small dirty range only flushes the dirty
// intersection instead of triggering a full-cache flush.
static inline uint32_t htp_dcache_collect_overlaps(
        const struct htp_dirty_range dirty_ranges[HTP_MAX_DIRTY_RANGES],
        const struct htp_tensor * const * tensors,
        uint32_t n,
        struct htp_dirty_range out_ranges[HTP_MAX_DIRTY_RANGES],
        uint64_t * total_dirty_out) {
    struct htp_dirty_range tranges[HTP_DCACHE_MAX_BATCH_TENSORS];
    uint32_t n_tranges = 0;

    if (n > HTP_DCACHE_MAX_BATCH_TENSORS) {
        n = HTP_DCACHE_MAX_BATCH_TENSORS;
    }

    for (uint32_t i = 0; i < n; i++) {
        uint32_t t_start = 0;
        uint32_t t_end   = 0;
        if (htp_dcache_tensor_range(tensors[i], &t_start, &t_end)) {
            tranges[n_tranges].start = t_start;
            tranges[n_tranges].end   = t_end;
            n_tranges++;
        }
    }

    uint32_t n_out       = 0;
    uint64_t total_dirty = 0;
    if (n_tranges == 0) {
        *total_dirty_out = 0;
        return 0;
    }

    for (uint32_t d = 0; d < HTP_MAX_DIRTY_RANGES; d++) {
        const struct htp_dirty_range r = dirty_ranges[d];
        if (!r.start) {
            continue;
        }
        uint32_t lo  = 0xffffffffu;
        uint32_t hi  = 0u;
        bool     hit = false;
        for (uint32_t t = 0; t < n_tranges; t++) {
            if (r.start < tranges[t].end && tranges[t].start < r.end) {
                const uint32_t ov_s = (r.start > tranges[t].start) ? r.start : tranges[t].start;
                const uint32_t ov_e = (r.end   < tranges[t].end)   ? r.end   : tranges[t].end;
                if (!hit || ov_s < lo) {
                    lo = ov_s;
                }
                if (!hit || ov_e > hi) {
                    hi = ov_e;
                }
                hit = true;
            }
        }
        if (hit && lo < hi) {
            out_ranges[n_out].start = lo;
            out_ranges[n_out].end   = hi;
            n_out++;
            total_dirty += (uint64_t) (hi - lo);
        }
    }

    *total_dirty_out = total_dirty;
    return n_out;
}

// Narrow the dcache maintenance range of a 2D HTP_OP_SET_ROWS destination
// (e.g., a 4-64 MiB layer KV cache) to the contiguous span covering only the
// rows actually addressed by src1 indices (e.g., 6 KiB for 6-row decode).
// src1_data must point to the flushed host/DSP-readable src1 index buffer.
// Returns:
//   1  : *scoped_dst populated with the narrowed [data, size) sub-range
//   0  : no valid row indices (op writes 0 rows; caller may skip dst dcache ops)
//  -1  : cannot narrow (3D/4D, >64 rows, extended VA, etc.); fall back to full dst
static inline int htp_dcache_scope_set_rows_dst(
        const struct htp_tensor * src0,
        const struct htp_tensor * src1,
        const void * src1_data,
        const struct htp_tensor * dst,
        struct htp_tensor * scoped_dst) {
    if (!src0 || !src1 || !src1_data || !dst || !scoped_dst) {
        return -1;
    }
    if (dst->size == 0 || (dst->flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_FENCE)) || (dst->data >> 32) != 0) {
        return -1;
    }
    if (src1->data == 0 || (src1->data >> 32) != 0) {
        return -1;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return -1;
    }
    // Reject ne00 <= 1 (set-rows-ops.c use_bulk_scalar does a full-slice DMA
    // read-modify-write for ne00 == 1) and any row-width mismatch.
    if (src0->ne[0] <= 1 || dst->ne[0] != src0->ne[0]) {
        return -1;
    }

    const uint32_t ne0 = dst->ne[0];
    uint64_t row_bytes = 0;
    if (dst->type == HTP_TYPE_F32) {
        row_bytes = (uint64_t) ne0 * 4u;
    } else if (dst->type == HTP_TYPE_F16) {
        row_bytes = (uint64_t) ne0 * 2u;
    } else if (dst->type == HTP_TYPE_Q8_0) {
        if ((ne0 & 31u) != 0) {
            return -1;
        }
        row_bytes = (uint64_t) (ne0 / 32u) * 34u;
    } else {
        return -1;
    }

    const uint32_t ne1 = dst->ne[1];
    const uint32_t nb1 = dst->nb[1];
    if (ne1 == 0 || nb1 == 0 || (uint64_t) nb1 < row_bytes) {
        return -1;
    }

    const uint32_t nr = src0->ne[1];
    if (nr == 0) {
        return 0;
    }
    if (nr > 64 || nr > src1->ne[0]) {
        return -1;
    }

    const uint32_t idx_size = (src1->type == HTP_TYPE_I64) ? 8u : (src1->type == HTP_TYPE_I32 ? 4u : 0u);
    const uint32_t nb10     = src1->nb[0];
    if (idx_size == 0 || nb10 < idx_size) {
        return -1;
    }
    if ((uint64_t) (nr - 1) * (uint64_t) nb10 + (uint64_t) idx_size > (uint64_t) src1->size) {
        return -1;
    }

    const uint8_t * base    = (const uint8_t *) src1_data;
    uint32_t        min_row = 0xffffffffu;
    uint32_t        max_row = 0u;
    uint32_t        n_valid = 0u;

    for (uint32_t i = 0; i < nr; i++) {
        const uint8_t * p = base + (size_t) i * (size_t) nb10;
        uint64_t        u = 0;
        if (src1->type == HTP_TYPE_I64) {
            int64_t v = 0;
            memcpy(&v, p, sizeof(v));
            u = (uint64_t) v;
        } else {
            int32_t v = 0;
            memcpy(&v, p, sizeof(v));
            u = (uint64_t) v;
        }
        if (u < (uint64_t) ne1) {
            const uint32_t r = (uint32_t) u;
            if (n_valid == 0 || r < min_row) {
                min_row = r;
            }
            if (n_valid == 0 || r > max_row) {
                max_row = r;
            }
            n_valid++;
        }
    }

    if (n_valid == 0) {
        return 0;
    }

    const uint64_t row_off = (uint64_t) min_row * (uint64_t) nb1;
    if (row_off >= (uint64_t) dst->size) {
        return -1;
    }

    uint64_t span = (uint64_t) (max_row - min_row + 1u) * (uint64_t) nb1;
    const uint64_t rem = (uint64_t) dst->size - row_off;
    if (span > rem) {
        span = rem;
    }
    if (span == 0 || dst->data + row_off + span > 0xffffffffULL) {
        return -1;
    }

    *scoped_dst      = *dst;
    scoped_dst->data = dst->data + row_off;
    scoped_dst->size = (uint32_t) span;
    return 1;
}

struct htp_context;

// Insert/coalesce [t_start, t_end) into a strictly sorted, non-adjacent array
// ranges[0 .. *n_dirty - 1] (0 < start < end, ranges[i].end < ranges[i+1].start).
// Returns false iff *n_dirty == cap and the interval does not touch any existing range.
static inline bool htp_dcache_ranges_merge_into_sorted(
        struct htp_dirty_range * ranges,
        uint32_t * n_dirty,
        uint32_t cap,
        uint32_t t_start,
        uint32_t t_end) {
    if (t_start == 0 || t_end <= t_start) {
        return true;
    }
    const uint32_t n = *n_dirty;
    uint32_t lo = 0;
    uint32_t hi = n;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (ranges[mid].end < t_start) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }

    uint32_t end_idx = lo;
    while (end_idx < n && ranges[end_idx].start <= t_end) {
        ++end_idx;
    }

    if (lo < end_idx) {
        if (ranges[lo].start < t_start) {
            t_start = ranges[lo].start;
        }
        if (ranges[end_idx - 1u].end > t_end) {
            t_end = ranges[end_idx - 1u].end;
        }
        ranges[lo].start = t_start;
        ranges[lo].end   = t_end;
        const uint32_t drop = (end_idx - lo) - 1u;
        if (drop > 0u) {
            const uint32_t tail = n - end_idx;
            if (tail > 0u) {
                memmove(&ranges[lo + 1u], &ranges[end_idx], (size_t) tail * sizeof(ranges[0]));
            }
            *n_dirty = n - drop;
        }
        return true;
    }

    if (n >= cap) {
        return false;
    }
    const uint32_t tail = n - lo;
    if (tail > 0u) {
        memmove(&ranges[lo + 1u], &ranges[lo], (size_t) tail * sizeof(ranges[0]));
    }
    ranges[lo].start = t_start;
    ranges[lo].end   = t_end;
    *n_dirty = n + 1u;
    return true;
}

// Collect, align, sort, and coalesce the tracked ranges for tensors[0..n-1].
static inline uint32_t htp_dcache_prepare_tensor_adds(
        const struct htp_tensor * const * tensors,
        uint32_t n,
        struct htp_dirty_range out_adds[HTP_DCACHE_MAX_BATCH_TENSORS]) {
    if (n > HTP_DCACHE_MAX_BATCH_TENSORS) {
        n = HTP_DCACHE_MAX_BATCH_TENSORS;
    }
    uint32_t n_adds = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t t_start = 0;
        uint32_t t_end   = 0;
        if (!htp_dcache_tensor_range(tensors[i], &t_start, &t_end)) {
            continue;
        }
        (void) htp_dcache_ranges_merge_into_sorted(out_adds, &n_adds, HTP_DCACHE_MAX_BATCH_TENSORS, t_start, t_end);
    }
    return n_adds;
}

// Sound upper-bound check: returns true if inserting adds[0..n_adds-1] could exceed `cap`.
// Callers flush pre-existing dirty ranges BEFORE inserting any of `adds` so no output of
// the current op can ever be evicted/dropped prior to execute_op().
static inline bool htp_dcache_ranges_need_flush(
        const struct htp_dirty_range * ranges,
        uint32_t n_dirty,
        uint32_t cap,
        const struct htp_dirty_range * adds,
        uint32_t n_adds) {
    if (n_dirty + n_adds <= cap) {
        return false;
    }
    uint32_t extra = 0;
    for (uint32_t i = 0; i < n_adds; i++) {
        const uint32_t ts = adds[i].start;
        const uint32_t te = adds[i].end;
        uint32_t lo = 0;
        uint32_t hi = n_dirty;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            if (ranges[mid].end < ts) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo == n_dirty || ranges[lo].start > te) {
            ++extra;
        }
    }
    return (n_dirty + extra) > cap;
}

// Subtract [t_start, t_end) from the sorted, non-adjacent dirty range array.
static inline void htp_dcache_ranges_clean(
        struct htp_dirty_range * ranges,
        uint32_t * n_dirty,
        uint32_t cap,
        uint32_t t_start,
        uint32_t t_end) {
    if (t_end <= t_start || *n_dirty == 0) {
        return;
    }
    uint32_t n = *n_dirty;
    uint32_t lo = 0;
    uint32_t hi = n;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (ranges[mid].end <= t_start) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }

    uint32_t i = lo;
    while (i < n && ranges[i].start < t_end) {
        if (t_start <= ranges[i].start && ranges[i].end <= t_end) {
            const uint32_t tail = n - (i + 1u);
            if (tail > 0u) {
                memmove(&ranges[i], &ranges[i + 1u], (size_t) tail * sizeof(ranges[0]));
            }
            --n;
        } else if (t_start <= ranges[i].start) {
            ranges[i].start = t_end;
            ++i;
        } else if (ranges[i].end <= t_end) {
            ranges[i].end = t_start;
            ++i;
        } else {
            // Strictly interior clean: split into [r.start, t_start) and [t_end, r.end)
            // when a slot is available; otherwise conservatively keep the whole range dirty.
            if (n < cap) {
                const uint32_t tail = n - (i + 1u);
                if (tail > 0u) {
                    memmove(&ranges[i + 2u], &ranges[i + 1u], (size_t) tail * sizeof(ranges[0]));
                }
                ranges[i + 1u].start = t_end;
                ranges[i + 1u].end   = ranges[i].end;
                ranges[i].end        = t_start;
                ++n;
            }
            break;
        }
    }

    *n_dirty = n;
}

// Fast O(log R + k) overlap collector over a sorted, non-adjacent dirty range array.
static inline uint32_t htp_dcache_collect_overlaps_sorted(
        const struct htp_dirty_range * dirty_ranges,
        uint32_t n_dirty,
        const struct htp_tensor * const * tensors,
        uint32_t n,
        struct htp_dirty_range * out_ranges,
        uint64_t * total_dirty_out) {
    if (n_dirty == 0) {
        *total_dirty_out = 0;
        return 0;
    }

    struct htp_dirty_range tranges[HTP_DCACHE_MAX_BATCH_TENSORS];
    uint32_t n_tranges = 0;
    uint32_t min_start = 0xffffffffu;
    uint32_t max_end   = 0u;

    if (n > HTP_DCACHE_MAX_BATCH_TENSORS) {
        n = HTP_DCACHE_MAX_BATCH_TENSORS;
    }

    for (uint32_t i = 0; i < n; i++) {
        uint32_t t_start = 0;
        uint32_t t_end   = 0;
        if (htp_dcache_tensor_range(tensors[i], &t_start, &t_end)) {
            tranges[n_tranges].start = t_start;
            tranges[n_tranges].end   = t_end;
            if (t_start < min_start) {
                min_start = t_start;
            }
            if (t_end > max_end) {
                max_end = t_end;
            }
            n_tranges++;
        }
    }

    if (n_tranges == 0) {
        *total_dirty_out = 0;
        return 0;
    }

    uint32_t d = 0;
    uint32_t hi = n_dirty;
    while (d < hi) {
        const uint32_t mid = d + ((hi - d) >> 1);
        if (dirty_ranges[mid].end <= min_start) {
            d = mid + 1u;
        } else {
            hi = mid;
        }
    }

    uint32_t n_out       = 0;
    uint64_t total_dirty = 0;
    for (; d < n_dirty && dirty_ranges[d].start < max_end; d++) {
        const struct htp_dirty_range r = dirty_ranges[d];
        uint32_t lo_ov = 0xffffffffu;
        uint32_t hi_ov = 0u;
        bool     hit   = false;
        for (uint32_t t = 0; t < n_tranges; t++) {
            if (r.start < tranges[t].end && tranges[t].start < r.end) {
                const uint32_t ov_s = (r.start > tranges[t].start) ? r.start : tranges[t].start;
                const uint32_t ov_e = (r.end   < tranges[t].end)   ? r.end   : tranges[t].end;
                if (!hit || ov_s < lo_ov) {
                    lo_ov = ov_s;
                }
                if (!hit || ov_e > hi_ov) {
                    hi_ov = ov_e;
                }
                hit = true;
            }
        }
        if (hit && lo_ov < hi_ov) {
            out_ranges[n_out].start = lo_ov;
            out_ranges[n_out].end   = hi_ov;
            n_out++;
            total_dirty += (uint64_t) (hi_ov - lo_ov);
        }
    }

    *total_dirty_out = total_dirty;
    return n_out;
}

void htp_dcache_reset(struct htp_context * ctx);
void htp_dcache_flush_dirty_ranges(struct htp_context * ctx);
void htp_dcache_flush_dirty_tensors(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n);
void htp_dcache_mark_dirty_tensors(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n);

#endif // HTP_DCACHE_H
