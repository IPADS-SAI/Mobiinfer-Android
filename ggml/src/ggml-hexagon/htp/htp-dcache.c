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

struct l2flush_range {
    uint32_t start;       // line-aligned start address
    uint32_t end;         // line-aligned end address
    uint32_t block_first; // global block index of this range's first block
    uint32_t n_blocks;    // number of HTP_DCACHE_BLOCK_SIZE chunks (last may be partial)
};

struct l2flush_multi_task {
    struct l2flush_range      ranges[HTP_MAX_DIRTY_RANGES];
    uint32_t                  n_ranges;
    uint32_t                  total_blocks;
    uint32_t                  blocks_per_hvx;
};

static void flush_all_dcache(struct htp_context * ctx) {
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_L2FLUSH, 0);
    qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    hex_l2fetch_block(ctx, ctx->footprint);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_L2FLUSH, 0);
    memset(ctx->dirty_ranges, 0, sizeof(ctx->dirty_ranges));
}

static void l2flush_multi_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    struct l2flush_multi_task * task = (struct l2flush_multi_task *) data;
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
        const struct l2flush_range * rg = &task->ranges[r];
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

static void merge_dirty_ranges(struct htp_context * ctx) {
    for (uint32_t i = 0; i < HTP_MAX_DIRTY_RANGES; i++) {
        struct htp_dirty_range * r = &ctx->dirty_ranges[i];
        if (!r->start) continue;

        for (uint32_t j = 0; j < HTP_MAX_DIRTY_RANGES;) {
            struct htp_dirty_range * s = &ctx->dirty_ranges[j];
            if (i == j || !s->start || r->end < s->start || s->end < r->start) {
                j++;
                continue;
            }

            r->start = MIN(r->start, s->start);
            r->end   = MAX(r->end, s->end);
            s->start = 0;
            s->end   = 0;
            j = 0;
        }
    }
}

void htp_dcache_mark_dirty_tensors(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n) {
    struct htp_dirty_range pending[HTP_DCACHE_MAX_BATCH_TENSORS];
    uint32_t n_pending = 0;

    if (n > HTP_DCACHE_MAX_BATCH_TENSORS) {
        n = HTP_DCACHE_MAX_BATCH_TENSORS;
    }

    for (uint32_t i = 0; i < n; i++) {
        uint32_t t_start = 0;
        uint32_t t_end   = 0;
        if (!htp_dcache_tensor_range(tensors[i], &t_start, &t_end)) {
            continue;
        }

        bool merged = false;
        for (uint32_t j = 0; j < HTP_MAX_DIRTY_RANGES; j++) {
            struct htp_dirty_range * r = &ctx->dirty_ranges[j];
            if (!r->start) continue;

            if (r->start <= t_end && t_start <= r->end) {
                uint32_t new_start = (t_start < r->start) ? t_start : r->start;
                uint32_t new_end   = (t_end > r->end)     ? t_end   : r->end;
                r->start = new_start;
                r->end   = new_end;
                merged   = true;
            }
        }

        if (!merged) {
            pending[n_pending].start = t_start;
            pending[n_pending].end   = t_end;
            n_pending++;
        }
    }

    merge_dirty_ranges(ctx);

    if (n_pending == 0) {
        return;
    }

    uint32_t empty_indices[HTP_MAX_DIRTY_RANGES];
    uint32_t active_indices[HTP_MAX_DIRTY_RANGES];
    uint32_t n_active = 0;
    uint32_t n_empty  = 0;
    for (uint32_t j = 0; j < HTP_MAX_DIRTY_RANGES; j++) {
        if (ctx->dirty_ranges[j].start) {
            active_indices[n_active++] = j;
        } else {
            empty_indices[n_empty++]   = j;
        }
    }

    if (n_pending <= n_empty) {
        for (uint32_t i = 0; i < n_pending; i++) {
            uint32_t idx = empty_indices[i];
            ctx->dirty_ranges[idx] = pending[i];
        }
        merge_dirty_ranges(ctx);
        return;
    }

    uint32_t n_evict = n_pending - n_empty;
    uint32_t total_evict_size = 0;
    for (uint32_t i = 0; i < n_evict; i++) {
        uint32_t idx = active_indices[i];
        struct htp_dirty_range * r = &ctx->dirty_ranges[idx];
        total_evict_size += r->end - r->start;
    }

    if (total_evict_size > HTP_DCACHE_FLUSH_ALL_THRESHOLD) {
        flush_all_dcache(ctx);
        for (uint32_t i = 0; i < n_pending; i++) {
            ctx->dirty_ranges[i] = pending[i];
        }
        merge_dirty_ranges(ctx);
        return;
    }

    if (total_evict_size > HTP_DCACHE_FLUSH_WQ_THRESHOLD && ctx->n_hvx > 1 && n_evict <= HTP_MAX_DIRTY_RANGES) {
        struct l2flush_multi_task task;
        task.n_ranges = n_evict;

        uint32_t block_acc = 0;
        for (uint32_t i = 0; i < n_evict; i++) {
            uint32_t idx = active_indices[i];
            struct htp_dirty_range * r = &ctx->dirty_ranges[idx];

            struct l2flush_range * rg = &task.ranges[i];
            rg->start = hex_align_down((size_t) r->start, HEX_DCACHE_LINE_SIZE);
            rg->end   = hex_align_up((size_t) r->end, HEX_DCACHE_LINE_SIZE);
            rg->block_first = block_acc;
            rg->n_blocks = (rg->end - rg->start + HTP_DCACHE_BLOCK_SIZE - 1) / HTP_DCACHE_BLOCK_SIZE;
            block_acc += rg->n_blocks;
        }

        task.total_blocks   = block_acc;
        task.blocks_per_hvx = fastdiv(block_acc + ctx->n_hvx - 1, &ctx->n_hvx_div);

        work_queue_run(ctx->hvx_queue, l2flush_multi_worker, &task, ctx->n_hvx);
    } else {
        struct htp_thread_trace * tr = &ctx->trace[0];
        htp_trace_event_start(tr, HTP_TRACE_EVT_L2FLUSH, 0);
        for (uint32_t i = 0; i < n_evict; i++) {
            uint32_t idx = active_indices[i];
            struct htp_dirty_range * r = &ctx->dirty_ranges[idx];
            uint32_t size = r->end - r->start;
            hex_l2flush((void *) (uintptr_t) r->start, size);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_L2FLUSH, 0);
    }

    for (uint32_t i = 0; i < n_evict; i++) {
        uint32_t idx = active_indices[i];
        ctx->dirty_ranges[idx] = pending[i];
    }

    for (uint32_t i = 0; i < n_empty; i++) {
        uint32_t idx = empty_indices[i];
        ctx->dirty_ranges[idx] = pending[n_evict + i];
    }

    merge_dirty_ranges(ctx);
}

static void make_range_clean(struct htp_context * ctx, uint32_t t_start, uint32_t t_end) {
    for (uint32_t i = 0; i < HTP_MAX_DIRTY_RANGES; i++) {
        struct htp_dirty_range * r = &ctx->dirty_ranges[i];
        if (!r->start) continue;

        if (r->start < t_end && t_start < r->end) {
            if (t_start <= r->start && r->end <= t_end) {
                r->start = 0;
                r->end   = 0;
            } else if (t_start <= r->start) {
                r->start = t_end;
            } else if (r->end <= t_end) {
                r->end = t_start;
            }
        }
    }
}

static inline bool is_range_dirty(struct htp_context * ctx, uint32_t t_start, uint32_t t_end) {
    for (uint32_t i = 0; i < HTP_MAX_DIRTY_RANGES; i++) {
        struct htp_dirty_range * r = &ctx->dirty_ranges[i];
        if (!r->start) continue;

        if (r->start < t_end && t_start < r->end) {
            return true;
        }
    }
    return false;
}

static void flush_dirty_ranges(struct htp_context * ctx, const struct htp_dirty_range * ranges, uint32_t n_ranges, uint64_t total_dirty) {
    if (total_dirty >= HTP_DCACHE_FLUSH_WQ_THRESHOLD && ctx->n_hvx > 1) {
        struct l2flush_multi_task task;
        task.n_ranges = n_ranges;

        uint32_t block_acc = 0;
        for (uint32_t i = 0; i < n_ranges; i++) {
            const struct htp_dirty_range * r = &ranges[i];
            struct l2flush_range * rg = &task.ranges[i];
            rg->start = hex_align_down((size_t) r->start, HEX_DCACHE_LINE_SIZE);
            rg->end   = hex_align_up((size_t) r->end, HEX_DCACHE_LINE_SIZE);
            rg->block_first = block_acc;
            rg->n_blocks = (rg->end - rg->start + HTP_DCACHE_BLOCK_SIZE - 1) / HTP_DCACHE_BLOCK_SIZE;
            block_acc += rg->n_blocks;
        }

        task.total_blocks   = block_acc;
        task.blocks_per_hvx = fastdiv(block_acc + ctx->n_hvx - 1, &ctx->n_hvx_div);

        work_queue_run(ctx->hvx_queue, l2flush_multi_worker, &task, ctx->n_hvx);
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
    struct htp_dirty_range ranges[HTP_MAX_DIRTY_RANGES];
    uint32_t n_ranges = 0;
    uint64_t total_dirty = 0;

    for (uint32_t i = 0; i < HTP_MAX_DIRTY_RANGES; i++) {
        const struct htp_dirty_range * r = &ctx->dirty_ranges[i];
        if (!r->start) {
            continue;
        }
        ranges[n_ranges++] = *r;
        total_dirty += r->end - r->start;
    }

    if (total_dirty == 0) {
        return;
    }

    if (total_dirty > HTP_DCACHE_FLUSH_ALL_THRESHOLD) {
        flush_all_dcache(ctx);
        return;
    }

    flush_dirty_ranges(ctx, ranges, n_ranges, total_dirty);
    memset(ctx->dirty_ranges, 0, sizeof(ctx->dirty_ranges));
}

void htp_dcache_flush_dirty_tensors(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n) {
    struct htp_dirty_range ranges[HTP_DCACHE_MAX_BATCH_TENSORS];
    uint32_t n_dirty = 0;
    uint64_t total_dirty = 0;

    if (n > HTP_DCACHE_MAX_BATCH_TENSORS) {
        n = HTP_DCACHE_MAX_BATCH_TENSORS;
    }

    for (uint32_t i = 0; i < n; i++) {
        uint32_t t_start = 0;
        uint32_t t_end   = 0;
        if (htp_dcache_tensor_range(tensors[i], &t_start, &t_end) && is_range_dirty(ctx, t_start, t_end)) {
            ranges[n_dirty].start = t_start;
            ranges[n_dirty].end   = t_end;
            n_dirty++;
            total_dirty += (uint64_t) (t_end - t_start);
        }
    }

    if (total_dirty == 0) {
        return;
    }

    if (total_dirty > HTP_DCACHE_FLUSH_ALL_THRESHOLD) {
        flush_all_dcache(ctx);
        return;
    }

    flush_dirty_ranges(ctx, ranges, n_dirty, total_dirty);
    for (uint32_t i = 0; i < n_dirty; i++) {
        make_range_clean(ctx, ranges[i].start, ranges[i].end);
    }
}
