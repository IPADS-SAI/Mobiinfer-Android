#ifndef HTP_CTX_H
#define HTP_CTX_H

#include "dma-queue.h"
#include "hmx-queue.h"
#include "htp-dcache.h"
#include "htp-ops.h"
#include "htp-trace.h"
#include "work-queue.h"
#include "hex-fastdiv.h"
#include "htp-mmap-stats.h"
#include "htp-slab-table.h"
#include "htp-vmem-evict.h"

#include <assert.h>
#include <dspqueue.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#ifndef HTP_MAX_NTHREADS
#define HTP_MAX_NTHREADS 10
#endif

#ifndef HTP_MAX_MMAPS
#define HTP_MAX_MMAPS        512
#endif

// Memory mapping
struct htp_mmap {
    uint64_t size;
    uint64_t base;
    struct htp_vmem_evict_meta evict;
    uint32_t fd;
    uint32_t flags;
};

// Scratchpad state
struct htp_spad {
    const struct htp_tensor * src;             // original src of the data (for reuse)
    uint8_t *                 data;            // pointer to an area in vtcm
    uint32_t                  stride;          // stride used inside this spad
    uint32_t                  size;            // total size
    uint32_t                  size_per_hvx;    // size per hvx
};

struct htp_mdev_group {
    uint16_t              idx;
    uint16_t              count;
    struct fastdiv_values count_div;
    uint8_t *             fence_base;
    uint32_t              fence_seq;
};

struct htp_context;

// Batch-local handshake. Only a completed HMX scatter can arm the
// immediately following weighted sum. A declined plan keeps ordinary F32.
enum htp_moe_down_state {
    HTP_MOE_DOWN_NONE,
    HTP_MOE_DOWN_REQUEST,
    HTP_MOE_DOWN_READY,
    HTP_MOE_DOWN_CONSUME,
};

// Context while processing an Op
// TODO: fold this into the main context
struct htp_ops_context {
    struct htp_context * ctx;

    enum htp_op_code    op; // FIXME: rename to opcode
    int32_t             op_params[HTP_OP_MAX_PARAMS];
    int32_t             kernel_params[HTP_OP_MAX_KERN_PARAMS];

    const struct htp_tensor * src[HTP_OP_MAX_INPUTS];
    union {
        const struct htp_tensor * dst;
        const struct htp_tensor * dsts[HTP_OP_MAX_OUTPUTS];
    };
#define HTP_OPS_CONTEXT_HAS_DSTS 1

    // TODO convert these to an array
    struct htp_spad src0_spad;
    struct htp_spad src1_spad;
    struct htp_spad dst_spad;

    uint32_t              flags;
    uint32_t              n_hvx;
    struct fastdiv_values n_hvx_div;
    int                   status;
    uint32_t              int_hmx_count; // Completed projections in the current op, including individual experts.
    uint32_t              int_hmx_flags; // HTP_PROF_INT_HMX_* paths that ran in this op.
    enum htp_moe_down_state moe_down;

    // Must stay last: not cleared by htp_ops_context_reset(), ops init the caches they use
    union {
        dma_cache_dm dma_cache_dm[HTP_MAX_NHVX];
        dma_cache_fa dma_cache_fa[HTP_MAX_NHVX];
    } __attribute__((aligned(128)));
};

// K=1 per-slot persistent slab registry (test-only; task-34/29).
#define HTP_REGISTRY_MAX_ENTRIES HTP_SLAB_TABLE_MAX
struct htp_registry_entry {
    uint64_t base;
    uint64_t size;
    int32_t  fd;
    int32_t  family;
    int32_t  slot;
    uint32_t epoch;
    uint32_t valid;
    int32_t  mmap_idx;   // ctx->mmap[] slot
};
struct htp_slab_registry {
    uint32_t id;
    uint32_t max_entries;
    uint32_t n_entries;
    uint32_t busy;
    uint64_t epoch;
    struct htp_registry_entry entries[HTP_REGISTRY_MAX_ENTRIES];
};

// Main context for htp DSP backend
// fd -> ctx->mmap[] slot open-addressing hash table.
#ifndef HTP_MMAP_HASH_TOMB
#define HTP_MMAP_HASH_TOMB 0xFFFFu
#endif
#ifndef HTP_MMAP_HASH_SIZE
#define HTP_MMAP_HASH_SIZE (HTP_MAX_MMAPS * 2)
#endif

struct htp_context {
    dspqueue_t             dsp_queue;

    struct htp_mmap        mmap[HTP_MAX_MMAPS];
    uint16_t               mmap_hash[HTP_MMAP_HASH_SIZE];  // fd -> slot+1 (0 empty / 0xFFFF tombstone)
    uint32_t               mmap_hash_tombs;
    struct htp_mmap_stats  mmap_stats;
    uint64_t               mmap_access_seq;
    volatile uint32_t      mmap_slot_lock;
    dma_queue_t            dma[HTP_MAX_NTHREADS];
    struct htp_thread_trace trace[HTP_MAX_NTHREADS];
    work_queue_t           hvx_queue;
    hmx_queue_t            hmx_queue;

    uint32_t               n_threads;
    uint32_t               n_hvx;
    struct fastdiv_values  n_hvx_div;

    int                    thread_id;
    int                    thread_prio;

    bool                   hmx_enabled;
    bool                   etm;
    atomic_bool            dcache_clean_at_idle;
    uint32_t               profiler;

    uint8_t *              vtcm_base;
    size_t                 vtcm_size;
    size_t                 vtcm_total_size; // allocation including the reserved pin bank
    uint32_t               vtcm_rctx;
    atomic_bool            vtcm_valid;
    atomic_bool            vtcm_needs_release;

    uint64_t                      max_vmem;
    struct htp_dirty_range        dirty_ranges[HTP_MAX_DIRTY_RANGES];
    uint32_t                      n_dirty_ranges;
    struct htp_dirty_range        dcache_ov_ranges[HTP_MAX_DIRTY_RANGES];
    struct htp_l2flush_multi_task dcache_flush_task;

    // Persistent DDR scratchpad for MUL_MAT_ID mappings
    void *                 ddr_spad_base;
    size_t                 ddr_spad_size;

    // L1D/L2-cached compact Q2_K activation buffer (allocated separately via memalign(4096, ...) outside ctx->footprint)
    uint8_t *              q2k_act_cache;
    size_t                 q2k_act_cache_size;

    // P1-I.1: Adaptive DMA64 bus-master pacing state
    uint32_t               dma_pace_ap_cyc_per_kb;
    uint32_t               dma_pace_flags;

    // DSP-local indirect slab address tables (fixed DSP memory, not host pointers).
    struct htp_slab_addr_entry slab_table[2][HTP_SLAB_TABLE_MAX];
    struct htp_slab_registry   registry[2];
    uint32_t                   registry_next_id;
    uint32_t                   slab_table_n;
    uint32_t                   slab_table_n_log;

    // slab table telemetry
    uint64_t                   slab_pub_count;
    uint64_t                   slab_rel_count;
    uint64_t                   slab_last_base0;
    uint64_t                   slab_last_base1;
    uint64_t                   slab_last_base0_1;
    uint64_t                   slab_last_base1_1;
    uint32_t                   slab_last_n_slots;
    uint32_t                   slab_last_n_local0;
    uint32_t                   slab_last_n_local0_1;
    uint32_t                   slab_last_n_weights;

    struct htp_mdev_group  mdev;
    struct htp_ops_context octx;

    qurt_thread_t          main_thread;
    void *                 main_stack;
    atomic_bool            killed;
    size_t                 footprint;
};

static inline void htp_ops_context_reset(struct htp_ops_context * octx, struct htp_context * ctx) {
    memset(octx, 0, offsetof(struct htp_ops_context, dma_cache_dm));
    octx->ctx       = ctx;
    octx->n_hvx     = ctx->n_hvx;
    octx->n_hvx_div = ctx->n_hvx_div;
}

static inline bool htp_ops_context_set_n_hvx_div(
        struct htp_ops_context * octx,
        uint32_t n_hvx,
        struct fastdiv_values n_hvx_div) {
    if (n_hvx == 0 || n_hvx > octx->ctx->n_hvx) {
        return false;
    }

    octx->n_hvx     = n_hvx;
    octx->n_hvx_div = n_hvx_div;

    return true;
}

static inline bool htp_ops_context_set_n_hvx(struct htp_ops_context * octx, uint32_t n_hvx) {
    if (n_hvx == 0 || n_hvx > octx->ctx->n_hvx) {
        return false;
    }
    if (n_hvx == octx->n_hvx) {
        return true;
    }

    const struct fastdiv_values n_hvx_div = n_hvx == octx->ctx->n_hvx
        ? octx->ctx->n_hvx_div
        : init_fastdiv_values(n_hvx);
    return htp_ops_context_set_n_hvx_div(octx, n_hvx, n_hvx_div);
}

static inline void htp_ops_context_set_status(struct htp_ops_context * octx, int status) {
    if (status > HTP_STATUS_OK && octx->status == HTP_STATUS_OK) {
        octx->status = status;
    }
}

int op_matmul(struct htp_ops_context * octx);
int op_matmul_id(struct htp_ops_context * octx);
int op_matmul_id_slab(struct htp_ops_context * octx);
int op_matmul_id_slab_n(struct htp_ops_context * octx);
int op_matmul_id_chunks(struct htp_ops_context * octx);
int htp_fill_chunk_routes(struct htp_context * ctx, uint32_t family, const struct htp_tensor * bank,
                          const struct htp_tensor * ids, const struct htp_tensor * routes, uint32_t n);
int op_matmul_id_registry(struct htp_ops_context * octx);
int op_matmul_nx(struct htp_ops_context * octx);
int op_matmul_id_nx(struct htp_ops_context * octx);
int op_binary(struct htp_ops_context * octx);
int op_unary(struct htp_ops_context * octx);
int op_sum(struct htp_ops_context * octx);
int op_sum_rows(struct htp_ops_context * octx);
int op_argmax(struct htp_ops_context * octx);
int op_glu(struct htp_ops_context * octx);
int op_softmax(struct htp_ops_context * octx);
void htp_hvx_fast_softmax_f32(const uint8_t * src, uint8_t * dst, int num_elems);
int op_add_id(struct htp_ops_context * octx);
int op_rope(struct htp_ops_context * octx);
int op_flash_attn_ext(struct htp_ops_context * octx);
int op_set_rows(struct htp_ops_context * octx);
int op_get_rows(struct htp_ops_context * octx);
int op_cpy(struct htp_ops_context * octx);
int op_repeat(struct htp_ops_context * octx);
int op_argsort(struct htp_ops_context * octx);
int op_top_k(struct htp_ops_context * octx);
int op_ssm_conv(struct htp_ops_context * octx);
int op_cumsum(struct htp_ops_context * octx);
int op_top_k_mask(struct htp_ops_context * octx);
int op_fill(struct htp_ops_context * octx);
int op_concat(struct htp_ops_context * octx);
int op_diag(struct htp_ops_context * octx);
int op_solve_tri(struct htp_ops_context * octx);
int op_gated_delta_net(struct htp_ops_context * octx);
int op_pad(struct htp_ops_context * octx);
int op_im2col(struct htp_ops_context * octx);
int op_im2col_3d(struct htp_ops_context * octx);
int op_conv_2d(struct htp_ops_context * octx);
int op_conv_2d_dw(struct htp_ops_context * octx);
int op_pool_2d(struct htp_ops_context * octx);
int op_pool_1d(struct htp_ops_context * octx);
int op_allreduce(struct htp_ops_context * octx);
int op_roll(struct htp_ops_context * octx);
int op_upscale(struct htp_ops_context * octx);
int op_lightning_indexer(struct htp_ops_context * octx);

#endif /* HTP_CTX_H */
