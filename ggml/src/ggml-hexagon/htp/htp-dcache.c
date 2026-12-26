#include "htp-dcache.h"

#include <qurt.h>
#include <qurt_memory.h>
#include <HAP_farf.h>

#include "hex-common.h"
#include "hex-utils.h"
#include "hex-fastdiv.h"
#include "htp-trace.h"
#include "htp-ctx.h"
#include "work-queue.h"

void htp_dcache_reset(struct htp_context * ctx) {
    ctx->n_dirty_ranges = 0;
}

static void flush_all_dcache(struct htp_context * ctx) {
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_L2FLUSH, 0);
    qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    hex_l2fetch_block(ctx, ctx->footprint);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_L2FLUSH, 0);
    ctx->n_dirty_ranges = 0;
}

static void l2flush_multi_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    struct htp_l2flush_multi_task * task = (struct htp_l2flush_multi_task *) data;
    (void) n;

    const uint32_t gb_first = i * task->blocks_per_hvx;
    uint32_t       gb_last  = gb_first + task->blocks_per_hvx;
    if (gb_last > task->total_blocks) {
        gb_last = task->total_blocks;
    }
    if (gb_first >= gb_last) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_L2FLUSH, gb_first);

    for (uint32_t r = 0; r < task->n_ranges; r++) {
        const struct htp_l2flush_range * rg = &task->ranges[r];
        const uint32_t rb_first = rg->block_first;
        const uint32_t rb_last  = rg->block_first + rg->n_blocks;

        const uint32_t lo = gb_first > rb_first ? gb_first : rb_first;
        const uint32_t hi = gb_last  < rb_last  ? gb_last  : rb_last;
        if (lo >= hi) {
            continue;
        }

        const uint32_t s = rg->start + (lo - rb_first) * HTP_DCACHE_BLOCK_SIZE;
        uint32_t       e = rg->start + (hi - rb_first) * HTP_DCACHE_BLOCK_SIZE;
        if (e > rg->end) {
            e = rg->end;
        }
        hex_l2flush((void *) (uintptr_t) s, e - s);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_L2FLUSH, gb_first);
}

static void flush_dirty_ranges(struct htp_context * ctx, const struct htp_dirty_range * ranges, uint32_t n_ranges, uint64_t total_dirty) {
    if (total_dirty >= HTP_DCACHE_FLUSH_WQ_THRESHOLD && ctx->n_hvx > 1) {
        struct htp_l2flush_multi_task * task = &ctx->dcache_flush_task;
        task->n_ranges = n_ranges;

        uint32_t block_acc = 0;
        for (uint32_t i = 0; i < n_ranges; i++) {
            const struct htp_dirty_range * r = &ranges[i];
            struct htp_l2flush_range * rg = &task->ranges[i];
            rg->start = hex_align_down((size_t) r->start, HEX_DCACHE_LINE_SIZE);
            rg->end   = hex_align_up((size_t) r->end, HEX_DCACHE_LINE_SIZE);
            rg->block_first = block_acc;
            rg->n_blocks = (rg->end - rg->start + HTP_DCACHE_BLOCK_SIZE - 1) / HTP_DCACHE_BLOCK_SIZE;
            block_acc += rg->n_blocks;
        }

        task->total_blocks   = block_acc;
        task->blocks_per_hvx = fastdiv(block_acc + ctx->n_hvx - 1, &ctx->n_hvx_div);

        work_queue_run(ctx->hvx_queue, l2flush_multi_worker, task, ctx->n_hvx);
    } else {
        struct htp_thread_trace * tr = &ctx->trace[0];
        htp_trace_event_start(tr, HTP_TRACE_EVT_L2FLUSH, 0);
        for (uint32_t i = 0; i < n_ranges; i++) {
            const struct htp_dirty_range * r = &ranges[i];
            hex_l2flush((void *) (uintptr_t) r->start, r->end - r->start);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_L2FLUSH, 0);
    }
}

void htp_dcache_flush_dirty_ranges(struct htp_context * ctx) {
    const uint32_t n_ranges = ctx->n_dirty_ranges;
    if (n_ranges == 0) {
        return;
    }

    uint64_t total_dirty = 0;
    for (uint32_t i = 0; i < n_ranges; i++) {
        total_dirty += (uint64_t) (ctx->dirty_ranges[i].end - ctx->dirty_ranges[i].start);
    }

    if (total_dirty == 0) {
        ctx->n_dirty_ranges = 0;
        return;
    }

    if (total_dirty > HTP_DCACHE_FLUSH_ALL_THRESHOLD) {
        flush_all_dcache(ctx);
        return;
    }

    flush_dirty_ranges(ctx, ctx->dirty_ranges, n_ranges, total_dirty);
    ctx->n_dirty_ranges = 0;
}

void htp_dcache_mark_dirty_tensors(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n) {
    struct htp_dirty_range adds[HTP_DCACHE_MAX_BATCH_TENSORS];
    const uint32_t n_adds = htp_dcache_prepare_tensor_adds(tensors, n, adds);
    if (n_adds == 0) {
        return;
    }

    // Flush pre-existing dirty ranges BEFORE inserting any of the current op's outputs
    // so multi-output ops (e.g. MUL_MAT_NX) can never have dsts[0] merged into an active
    // slot and then evicted/dropped before execute_op() writes it.
    if (htp_dcache_ranges_need_flush(ctx->dirty_ranges, ctx->n_dirty_ranges, HTP_MAX_DIRTY_RANGES, adds, n_adds)) {
        htp_dcache_flush_dirty_ranges(ctx);
    }

    for (uint32_t i = 0; i < n_adds; i++) {
        (void) htp_dcache_ranges_merge_into_sorted(
                ctx->dirty_ranges, &ctx->n_dirty_ranges, HTP_MAX_DIRTY_RANGES,
                adds[i].start, adds[i].end);
    }
}

void htp_dcache_flush_dirty_tensors(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n) {
    if (ctx->n_dirty_ranges == 0) {
        return;
    }

    uint64_t total_dirty = 0;
    const uint32_t n_dirty = htp_dcache_collect_overlaps_sorted(
            ctx->dirty_ranges, ctx->n_dirty_ranges, tensors, n, ctx->dcache_ov_ranges, &total_dirty);

    if (total_dirty == 0) {
        return;
    }

    if (total_dirty > HTP_DCACHE_FLUSH_ALL_THRESHOLD) {
        flush_all_dcache(ctx);
        return;
    }

    flush_dirty_ranges(ctx, ctx->dcache_ov_ranges, n_dirty, total_dirty);
    for (uint32_t i = 0; i < n_dirty; i++) {
        htp_dcache_ranges_clean(
                ctx->dirty_ranges, &ctx->n_dirty_ranges, HTP_MAX_DIRTY_RANGES,
                ctx->dcache_ov_ranges[i].start, ctx->dcache_ov_ranges[i].end);
    }
}
