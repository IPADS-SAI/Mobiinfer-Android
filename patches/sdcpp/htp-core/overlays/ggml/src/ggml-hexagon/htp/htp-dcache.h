#ifndef HTP_DCACHE_H
#define HTP_DCACHE_H

#include <stdbool.h>
#include <stdint.h>
#include "hex-common.h"
#include "htp-ops.h"

#ifndef HTP_MAX_DIRTY_RANGES
#define HTP_MAX_DIRTY_RANGES 64
#endif

#ifndef HTP_DCACHE_MAX_BATCH_TENSORS
#define HTP_DCACHE_MAX_BATCH_TENSORS MAX(HTP_OP_MAX_INPUTS, HTP_OP_MAX_OUTPUTS)
#endif

struct htp_dirty_range {
    uint32_t start;
    uint32_t end;
};

// Return the HEX_DCACHE_LINE_SIZE-aligned 32-bit DSP VA range [start_out, end_out)
// tracked by the dirty-range cache table, or false for weights, fences, empty
// tensors, or 64-bit extended-VA DMA-only tensors.
static inline bool htp_dcache_tensor_range(const struct htp_tensor * t, uint32_t * start_out, uint32_t * end_out) {
    if (!t || t->size == 0 || (t->flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_FENCE)) || (t->data >> 32) != 0) {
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

#endif /* HTP_DCACHE_H */
