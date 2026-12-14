#ifndef HTP_DCACHE_H
#define HTP_DCACHE_H

#include <stdint.h>
#include "hex-common.h"
#include "htp-ops.h"

#define HTP_MAX_DIRTY_RANGES           64
#define HTP_DCACHE_BLOCK_SIZE          (HEX_L2_LINE_SIZE * 4) // flush granularity (chunks per thread)
#define HTP_DCACHE_FLUSH_WQ_THRESHOLD  (4 * 1024)
#define HTP_DCACHE_FLUSH_ALL_THRESHOLD (4 * 1024 * 1024)
#define HTP_DCACHE_MAX_BATCH_TENSORS   MAX(HTP_OP_MAX_INPUTS, HTP_OP_MAX_OUTPUTS)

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

struct htp_context;

void htp_dcache_flush_dirty_ranges(struct htp_context * ctx);
void htp_dcache_flush_dirty_tensors(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n);
void htp_dcache_mark_dirty_tensors(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n);

#endif // HTP_DCACHE_H
