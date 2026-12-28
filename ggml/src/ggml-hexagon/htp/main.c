#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_perf.h>
#include <AEEStdErr.h>
#include <dspqueue.h>
#include <HAP_compute_res.h>
#include <HAP_etm_config.h>
#include <HAP_mem.h>
#include <HAP_power.h>
#include <HAP_ps.h>
#include <HAP_dcvs.h>
#include <qurt.h>
#include <qurt_thread.h>
#include <qurt_memory.h>
#include <remote.h>
#include <string.h>
#include <stdatomic.h>

#include "htp-thread.h"
#include "hex-utils.h"
#include "dma-queue.h"
#include "hmx-queue.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-bitmap.h"
#include "htp-ctx.h"
#include "htp-tensor.h"
#include "htp-dcache.h"
#include "htp-vtcm-pin.h"
#include "htp-mmap-mask.h"
#include "htp-ops.h"
#include "htp_iface.h"
#include "htp-caps.h"
#include "work-queue.h"
#include "htp-trace.h"
#include "allreduce-ops.h"
#include "dsv4-hc-ops.h"
#include "rope-ops.h"
#include "htp-fence.h"
#include "htp-moe-slot-map.h"
#include "hap-va-probe.h"
#include "slab-registry.h"

#define HMX_QUEUE_CAPACITY     128
#define HMX_QUEUE_STACK_SIZE   16384
#define WORK_QUEUE_CAPACITY    16
#define WORK_QUEUE_STACK_SIZE  16384
#define MAIN_THREAD_STACK_SIZE 32768

atomic_uint htp_thread_count = 0;

struct htp_handle {
    struct htp_context * ctx;
    // Set by htp_iface_abi_version(); start() refuses to run until the host has
    // proved it speaks the same wire ABI.
    uint32_t abi_negotiated;
};

#define HTP_MMAP_LOG_INTERVAL 256

static inline void mmap_slot_lock(struct htp_context * ctx) {
    while (__sync_lock_test_and_set(&ctx->mmap_slot_lock, 1)) {
        hex_pause();
    }
}

static inline void mmap_slot_unlock(struct htp_context * ctx) {
    __sync_lock_release(&ctx->mmap_slot_lock);
}

static inline void mmap_slot_clear_locked(struct htp_mmap * m) {
    m->base  = 0;
    m->fd    = -1;
    m->flags = 0;
    m->size  = 0;
    htp_vmem_evict_meta_clear(&m->evict);
}

static void htp_mmap_stats_log(struct htp_context * ctx, const char * ev) {
    struct htp_mmap_stats snap;
    mmap_slot_lock(ctx);
    snap = ctx->mmap_stats;
    mmap_slot_unlock(ctx);

    const struct htp_mmap_stats * s = &snap;
    char occupancy[256];
    char lifecycle[256];

    snprintf(occupancy, sizeof(occupancy),
             "dsp-mmap: ev=%s dsp_live_mmaps=%u dsp_peak_mmaps=%u dsp_mmap_table=%u"
             " dsp_live_mmap_bytes=%llu dsp_peak_mmap_bytes=%llu",
             ev, (unsigned) s->live, (unsigned) s->peak, (unsigned) s->table_size,
             (unsigned long long) s->live_bytes, (unsigned long long) s->peak_bytes);
    snprintf(lifecycle, sizeof(lifecycle),
             "dsp-mmap: ev=%s dsp_mmap_calls=%llu dsp_munmap_calls=%llu dsp_mmap_reuse=%llu"
             " dsp_mmap_defrag=%llu dsp_mmap_drop=%llu dsp_mmap_full=%llu dsp_mmap_fail=%llu"
             " dsp_mmap_batches=%llu",
             ev,
             (unsigned long long) s->n_mmap, (unsigned long long) s->n_munmap,
             (unsigned long long) s->n_reuse, (unsigned long long) s->n_defrag,
             (unsigned long long) s->n_drop, (unsigned long long) s->n_full,
             (unsigned long long) s->n_fail, (unsigned long long) s->n_batches);

    FARF(ALWAYS, "%s", occupancy);
    FARF(ALWAYS, "%s", lifecycle);
#ifdef HTP_MMAP_TRACE
    FARF(RUNTIME_HIGH, "%s", occupancy);
    FARF(RUNTIME_HIGH, "%s", lifecycle);
#endif
}

static inline uint64_t htp_mmap_timer_start(void) {
    return HAP_perf_get_qtimer_count();
}

static inline uint64_t htp_mmap_timer_stop_us(uint64_t t0) {
    return HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - t0);
}

#ifdef HTP_MMAP_TRACE
static void htp_mmap_trace_init(void) {
    static bool initialized = false;
    if (initialized) {
        return;
    }
    initialized = true;
    static const char * files[] = { HTP_MMAP_TRACE };
    HAP_setFARFRuntimeLoggingParams(0xffff, files, 1);
    FARF(RUNTIME_HIGH, "dsp-mmap: ev=trace-init file=%s", HTP_MMAP_TRACE);
}
#endif

static inline uint64_t htp_mmap(uint32_t fd, uint64_t size, uint32_t flags, uint64_t fixed_va, uint64_t * leak_va, uint64_t * leak_size) {
#if __HVX_ARCH__ <= 79
    if (fixed_va != 0) {
        FARF(ERROR, "fixed VA 0x%llx is unsupported on v%d", (unsigned long long) fixed_va, __HVX_ARCH__);
        return 0;
    }
#endif
#if __HVX_ARCH__ > 79
    if ((flags & HTP_BUF_EXTENDED) || fixed_va) {
        HAP_mem_req_payload_t payload;
        memset(&payload, 0, sizeof(payload));
        payload.request_id = HAP_MEM_MAP;
        payload.mmap.len   = size;
        payload.mmap.prot  = HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ | HAP_PROT_WRITE;
        payload.mmap.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
        payload.mmap.fd    = fd;
        payload.mmap.addr  = fixed_va;

        if (HAP_mem_request(&payload) != 0) {
            FARF(ERROR, "extended mmap failed : fd %u size %llu fixed_va 0x%llx",
                 fd, (unsigned long long) size, (unsigned long long) fixed_va);
            return 0;
        }
        if (fixed_va && payload.mmap.dsp_va != fixed_va) {
            FARF(ERROR, "extended fixed mmap returned wrong va : want 0x%llx got 0x%llx",
                 (unsigned long long) fixed_va, (unsigned long long) payload.mmap.dsp_va);
            HAP_mem_req_payload_t un;
            memset(&un, 0, sizeof(un));
            un.request_id    = HAP_MEM_UNMAP;
            un.munmap.dsp_va = payload.mmap.dsp_va;
            un.munmap.len    = size;
            if (HAP_mem_request(&un) != 0) {
                if (leak_va)   *leak_va   = payload.mmap.dsp_va;
                if (leak_size) *leak_size = size;
            }
            return 0;
        }

        return payload.mmap.dsp_va;
    }
#else
    if (flags & HTP_BUF_EXTENDED) {
        FARF(ERROR, "extended mmap is unsupported on v%d", __HVX_ARCH__);
        return 0;
    }
#endif

    if (size > UINT32_MAX) {
        FARF(ERROR, "mmap failed : size %llu exceeds 32-bit limit", (unsigned long long) size);
        return 0;
    }

    void * va = (void *)-1;
    for (int retry = 0; retry < 2; retry++) {
#if __HVX_ARCH__ > 75
        va = HAP_mmap2(NULL, (size_t) size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
#else
        if (size > HTP_MMAP_MAX_VMEM) {
            FARF(ERROR, "mmap failed : size %llu exceeds 2GB limit for HAP_mmap", (unsigned long long) size);
            return 0;
        }
        va = HAP_mmap(NULL, (int) size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
#endif
        if (va != (void *)-1 && va != NULL) {
            return (uint64_t) (uintptr_t) va;
        }
        if (retry == 0) {
            FARF(HIGH, "mmap failed first try (va %p fd %u size %llu), retrying...", va, fd, (unsigned long long) size);
        }
    }
    return 0;
}

static inline int htp_munmap(uint64_t va, uint64_t size, uint32_t flags) {
#if __HVX_ARCH__ > 79
    if (flags & HTP_BUF_EXTENDED) {
        HAP_mem_req_payload_t payload;
        memset(&payload, 0, sizeof(payload));
        payload.request_id   = HAP_MEM_UNMAP;
        payload.munmap.dsp_va = va;
        payload.munmap.len    = size;
        return HAP_mem_request(&payload);
    }
#endif

#if __HVX_ARCH__ > 75
    return HAP_munmap2((void *) (uintptr_t) va, (size_t) size);
#else
    return HAP_munmap((void *) (uintptr_t) va, (int) size);
#endif
}

// ---- fd -> mmap slot hash (open addressing + tombstone; caller MUST hold mmap_slot_lock) ----
static inline uint32_t mmap_hash_pos(uint32_t fd) {
    return (fd * 2654435761u) % (uint32_t) HTP_MMAP_HASH_SIZE;
}

static int32_t mmap_hash_find_locked(const struct htp_context * ctx, uint32_t fd) {
    uint32_t h = mmap_hash_pos(fd);
    for (uint32_t n = 0; n < HTP_MMAP_HASH_SIZE; ++n) {
        const uint16_t v = ctx->mmap_hash[h];
        if (v == 0) return -1;
        if (v != HTP_MMAP_HASH_TOMB && (uint32_t) ctx->mmap[v - 1].fd == fd) {
            return (int32_t) (v - 1);
        }
        h = (h + 1) % (uint32_t) HTP_MMAP_HASH_SIZE;
    }
    return -1;
}

static uint64_t chunk_range_locked(struct htp_context * ctx, uint32_t fd, uint32_t offset, uint32_t bytes) {
    uint64_t address = 0;
    const int32_t idx = mmap_hash_find_locked(ctx, fd);
    if (idx >= 0) {
        const struct htp_mmap * m = &ctx->mmap[idx];
        if (m->flags == HTP_BUF_EXTENDED && m->base && bytes && offset <= m->size &&
                bytes <= m->size - offset) {
            address = m->base + offset;
        }
    }
    return address;
}

static int fill_chunk_routes_locked(struct htp_context * ctx, uint32_t family, const struct htp_tensor * bank,
                             const struct htp_tensor * ids, const struct htp_tensor * routes, uint32_t n) {
    if (!bank || !ids || !routes || !n || n > HTP_SLAB_TABLE_MAX ||
            ids->type != HTP_TYPE_I32 || routes->type != HTP_TYPE_I32 ||
            htp_tensor_is_extended(ids) || htp_tensor_is_extended(routes) ||
            routes->size < n * 2 * sizeof(int32_t) || !bank->nb[2]) return HTP_STATUS_INVAL_PARAMS;
    const int32_t * pairs = (const int32_t *) routes->data;
    memset(ctx->slab_table[family], 0, sizeof(ctx->slab_table[family]));
    for (uint32_t row = 0; row < ids->ne[1]; ++row) {
        for (uint32_t i = 0; i < ids->ne[0]; ++i) {
            const int32_t slot = *(const int32_t *) ((const uint8_t *) ids->data +
                    row * (size_t) ids->nb[1] + i * (size_t) ids->nb[0]);
            if (slot < 0) continue;
            if ((uint32_t) slot >= n) return HTP_STATUS_INVAL_PARAMS;
            if (htp_slab_entry_valid(&ctx->slab_table[family][slot])) continue;
            const int32_t fd = pairs[2 * slot];
            const int32_t off = pairs[2 * slot + 1];
            uint64_t base = bank->data;
            uint32_t local = (uint32_t) slot;
            if (fd != -1) {
                if (fd < 0 || off < 0) return HTP_STATUS_INVAL_PARAMS;
                base = chunk_range_locked(ctx, (uint32_t) fd, (uint32_t) off, bank->nb[2]);
                if (!base) return HTP_STATUS_INVAL_PARAMS;
                local = 0;
            } else {
                // fd == -1: route into bank itself. off >= 0 selects an explicit local bank slot
                // (compact delta bank); off < 0 keeps legacy identity slot indexing.
                local = (off >= 0) ? (uint32_t) off : (uint32_t) slot;
                if (local >= bank->ne[2]) return HTP_STATUS_INVAL_PARAMS;
            }
            htp_slab_entry_set(&ctx->slab_table[family][slot], base, local, true);
        }
    }
    return HTP_STATUS_OK;
}

int htp_fill_chunk_routes(struct htp_context * ctx, uint32_t family, const struct htp_tensor * bank,
                          const struct htp_tensor * ids, const struct htp_tensor * routes, uint32_t n) {
    mmap_slot_lock(ctx);
    const int status = fill_chunk_routes_locked(ctx, family, bank, ids, routes, n);
    mmap_slot_unlock(ctx);
    return status;
}

static void mmap_hash_rebuild_locked(struct htp_context * ctx) {
    memset(ctx->mmap_hash, 0, sizeof(ctx->mmap_hash));
    ctx->mmap_hash_tombs = 0;
    for (uint32_t i = 0; i < HTP_MAX_MMAPS; ++i) {
        const struct htp_mmap * m = &ctx->mmap[i];
        // Keep in-flight unmap slots (fd >= 0 with HTP_BUF_RESERVED) indexed so
        // concurrent callers wait for unmap completion; exclude free slots,
        // untracked/leaked slots (fd == -1), and new-map reservations (fd == -2).
        if (!m->size || (uint32_t) m->fd == (uint32_t) -1 || (uint32_t) m->fd == (uint32_t) -2) continue;
        uint32_t h = mmap_hash_pos((uint32_t) m->fd);
        while (ctx->mmap_hash[h] != 0 && ctx->mmap_hash[h] != HTP_MMAP_HASH_TOMB) {
            h = (h + 1) % (uint32_t) HTP_MMAP_HASH_SIZE;
        }
        ctx->mmap_hash[h] = (uint16_t) (i + 1);
    }
}

static inline bool mmap_fd_present(struct htp_context * ctx, uint32_t fd) {
    mmap_slot_lock(ctx);
    const int32_t hit = mmap_hash_find_locked(ctx, fd);
    const bool present = hit >= 0 && ctx->mmap[hit].size && !(ctx->mmap[hit].flags & HTP_BUF_RESERVED);
    mmap_slot_unlock(ctx);
    return present;
}

static void mmap_hash_insert_locked(struct htp_context * ctx, uint32_t fd, uint32_t idx) {
    if (fd == (uint32_t) -1) return;
    if (ctx->mmap_hash_tombs > (uint32_t) HTP_MMAP_HASH_SIZE / 4) {
        mmap_hash_rebuild_locked(ctx);
    }
    if (mmap_hash_find_locked(ctx, fd) >= 0) return;
    uint32_t h = mmap_hash_pos(fd);
    while (ctx->mmap_hash[h] != 0 && ctx->mmap_hash[h] != HTP_MMAP_HASH_TOMB) {
        h = (h + 1) % (uint32_t) HTP_MMAP_HASH_SIZE;
    }
    if (ctx->mmap_hash[h] == HTP_MMAP_HASH_TOMB) ctx->mmap_hash_tombs--;
    ctx->mmap_hash[h] = (uint16_t) (idx + 1);
}

static void mmap_hash_remove_locked(struct htp_context * ctx, uint32_t fd) {
    uint32_t h = mmap_hash_pos(fd);
    for (uint32_t n = 0; n < HTP_MMAP_HASH_SIZE; ++n) {
        const uint16_t v = ctx->mmap_hash[h];
        if (v == 0) return;
        if (v != HTP_MMAP_HASH_TOMB && (uint32_t) ctx->mmap[v - 1].fd == fd) {
            ctx->mmap_hash[h] = HTP_MMAP_HASH_TOMB;
            ctx->mmap_hash_tombs++;
            return;
        }
        h = (h + 1) % (uint32_t) HTP_MMAP_HASH_SIZE;
    }
}

AEEResult htp_iface_open(const char * uri, remote_handle64 * handle) {
    (void) uri;
    struct htp_handle * h = calloc(1, sizeof(*h));
    if (h == NULL) {
        return AEE_ENOMEMORY;
    }

    *handle = (remote_handle64) h;
    return AEE_SUCCESS;
}

AEEResult htp_iface_etm(remote_handle64 handle, uint32_t enable) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }

    int err = enable ? HAP_user_etm_enable() : HAP_user_etm_disable();
    if (err) {
        if (err == AEE_EVERSIONNOTSUPPORT) {
            FARF(ERROR, "API HAP_user_etm_enable/disable is not supported\n");
        } else {
            FARF(ERROR, "Error executing HAP_user_etm_enable/disable with error code : 0x%x\n", err);
        }
    }
    return err;
}

AEEResult htp_iface_profiler(remote_handle64 handle, uint32_t mode, const htp_iface_pmu_conf* pmu_conf) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx || !htp_prof_mode_is_valid(mode)) {
        return AEE_EBADPARM;
    }
    if (mode == HTP_PROF_PMU && !pmu_conf) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;

    if (mode == HTP_PROF_PMU) {
        const uint32_t* events = pmu_conf->events;

        // Pack 4 event IDs (low 8 bits) into each 32-bit config register
        uint32_t evtcfg = 0, evtcfg1 = 0, cfg = 0, i = 0;
        for (; i < HEX_NUM_PMU_COUNTERS/2; i++) {
            evtcfg  |= ((events[i + 0] & 0xFF) << (i * 8));
            evtcfg1 |= ((events[i + 4] & 0xFF) << (i * 8));
        }

        // For events >255 pack high 2 bits of all 8 event IDs into cfg register
        // 2 bits per counter: bits [1:0] for counter 0, [3:2] for counter 1, etc.
        for (i = 0; i < HEX_NUM_PMU_COUNTERS; i++) {
            cfg |= (((events[i] >> 8) & 3) << (i * 2));
        }

        FARF(ALWAYS, "Configuring PMU registers: evtcfg = 0x%x, evtcfg1 = 0x%x, pmucfg = 0x%x", evtcfg, evtcfg1, cfg);

        // Configure PMU registers
        qurt_pmu_set(QURT_PMUCFG,     cfg);
        qurt_pmu_set(QURT_PMUEVTCFG,  evtcfg);
        qurt_pmu_set(QURT_PMUEVTCFG1, evtcfg1);
        qurt_pmu_enable(1);
    }

    ctx->profiler = mode;

    return AEE_SUCCESS;
}

AEEResult htp_iface_close(remote_handle64 handle) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }

    struct htp_context * ctx = h->ctx;
    if (ctx) {
        if (ctx->dsp_queue) {
            FARF(ERROR, "Closing handle with queue still open");
            return AEE_EITEMBUSY;
        }

        // release the mmaps (if any); on an unconfirmed unmap keep the context
        // so the host can quarantine the backing instead of freeing a buffer
        // the DSP may still reference.
        for (uint32_t i = 0; i < HTP_MAX_MMAPS; i++) {
            uint64_t base  = 0;
            uint64_t size  = 0;
            uint32_t flags = 0;
            uint32_t fd    = (uint32_t) -1;
            mmap_slot_lock(ctx);
            struct htp_mmap * m = &ctx->mmap[i];
            if (m->size && !(m->flags & HTP_BUF_RESERVED)) {
                base     = m->base;
                size     = m->size;
                flags    = m->flags;
                fd       = (uint32_t) m->fd;
                m->flags = flags | HTP_BUF_RESERVED;
            }
            mmap_slot_unlock(ctx);
            if (!size) continue;

            const uint64_t t0       = htp_mmap_timer_start();
            const int      mun_err  = htp_munmap(base, size, flags);
            const uint64_t unmap_us = htp_mmap_timer_stop_us(t0);
            mmap_slot_lock(ctx);
            htp_mmap_stats_on_unmap_us(&ctx->mmap_stats, unmap_us);
            if (mun_err != 0) {
                m->flags = flags;
                mmap_slot_unlock(ctx);
                FARF(ERROR, "close: DSP munmap failed fd %u size %llu err %d; leaking ctx",
                     fd, (unsigned long long) size, mun_err);
                return AEE_EFAILED;
            }
            if (fd != (uint32_t) -1) {
                mmap_hash_remove_locked(ctx, fd);
            }
            htp_mmap_stats_on_unmap(&ctx->mmap_stats, size);
            mmap_slot_clear_locked(m);
            mmap_slot_unlock(ctx);
        }
        htp_mmap_stats_log(ctx, "close");

        if (htp_prof_mode_is_active(ctx->profiler)) {
            qurt_pmu_enable(1);
        }

        if (ctx->etm) {
            HAP_user_etm_disable();
        }

        // Free the unified block (ctx is the base address of the block)
        free(ctx);
        h->ctx = NULL;
    }

    free(h);
    return AEE_SUCCESS;
}

static AEEResult htp_iface_mmap_impl(remote_handle64 handle, uint32_t fd, uint64_t size, uint32_t flags) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx || !size) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;

    int32_t slot_idx = -1;
    for (;;) {
        mmap_slot_lock(ctx);
        // See if we already have this mapping (or an in-flight unmap for this fd)
        const int32_t hit = mmap_hash_find_locked(ctx, fd);
        if (hit >= 0) {
            const struct htp_mmap * m = &ctx->mmap[hit];
            if (m->flags & HTP_BUF_RESERVED) {
                mmap_slot_unlock(ctx);
                hex_pause();
                continue;
            }
            const AEEResult res = (m->size == size && m->flags == flags) ? AEE_SUCCESS : AEE_EBADPARM;
            mmap_slot_unlock(ctx);
            return res;
        }

        // Reserve a free slot while keeping htp_mmap() outside the spinlock
        for (uint32_t i = 0; i < HTP_MAX_MMAPS; i++) {
            struct htp_mmap * m = &ctx->mmap[i];
            if (!m->size) {
                m->base  = 0;
                m->fd    = (uint32_t) -2;
                m->size  = 1;
                m->flags = HTP_BUF_RESERVED;
                slot_idx = (int32_t) i;
                break;
            }
        }
        if (slot_idx < 0) {
            htp_mmap_stats_on_full(&ctx->mmap_stats);
            mmap_slot_unlock(ctx);
            return AEE_ENOMEMORY;
        }
        mmap_slot_unlock(ctx);
        break;
    }

    FARF(HIGH, "mmap : fd %u size %llu", fd, (unsigned long long) size);
    uint64_t leak_va = 0, leak_size = 0;
    const uint64_t t0     = htp_mmap_timer_start();
    const uint64_t va     = htp_mmap(fd, size, flags, 0, &leak_va, &leak_size);
    const uint64_t map_us = htp_mmap_timer_stop_us(t0);

    struct htp_mmap * m = &ctx->mmap[slot_idx];
    mmap_slot_lock(ctx);
    htp_mmap_stats_on_map_us(&ctx->mmap_stats, map_us);
    if (va == 0) {
        if (leak_va) {
            m->base  = leak_va;
            m->size  = leak_size ? leak_size : size;
            m->flags = flags | HTP_BUF_LEAKED;
            if (mmap_hash_find_locked(ctx, fd) >= 0) {
                m->fd = (uint32_t) -1;
            } else {
                m->fd = fd;
                mmap_hash_insert_locked(ctx, fd, (uint32_t) slot_idx);
            }
            mmap_slot_unlock(ctx);
            FARF(ERROR, "legacy mmap leaked fixed VA 0x%llx tracked for retry", (unsigned long long) leak_va);
            return AEE_EFAILED;
        }
        mmap_slot_clear_locked(m);
        htp_mmap_stats_on_fail(&ctx->mmap_stats);
        mmap_slot_unlock(ctx);
        FARF(ERROR, "mmap failed : fd %u size %llu", fd, (unsigned long long) size);
        return AEE_EFAILED;
    }

    // Wait for any in-flight unmap on the same fd to settle before duplicate check
    int32_t dup = mmap_hash_find_locked(ctx, fd);
    while (dup >= 0 && (ctx->mmap[dup].flags & HTP_BUF_RESERVED)) {
        mmap_slot_unlock(ctx);
        hex_pause();
        mmap_slot_lock(ctx);
        dup = mmap_hash_find_locked(ctx, fd);
    }
    if (dup >= 0) {
        const struct htp_mmap * dm = &ctx->mmap[dup];
        const AEEResult res = (dm->size == size && dm->flags == flags) ? AEE_SUCCESS : AEE_EBADPARM;
        mmap_slot_unlock(ctx);
        const int uerr = htp_munmap(va, size, flags);
        mmap_slot_lock(ctx);
        if (uerr == 0) {
            mmap_slot_clear_locked(m);
        } else {
            m->base  = va;
            m->fd    = (uint32_t) -1;
            m->size  = size;
            m->flags = flags | HTP_BUF_LEAKED;
            htp_mmap_stats_on_map(&ctx->mmap_stats, size);
        }
        mmap_slot_unlock(ctx);
        return res;
    }

    m->base  = va;
    m->fd    = fd;
    m->size  = size;
    m->flags = flags;
    htp_vmem_evict_meta_init(&m->evict, ctx->mmap_access_seq);
    mmap_hash_insert_locked(ctx, fd, (uint32_t) slot_idx);
    htp_mmap_stats_on_map(&ctx->mmap_stats, size);
    mmap_slot_unlock(ctx);

    return AEE_SUCCESS;
}

AEEResult htp_iface_mmap(remote_handle64 handle, uint32_t fd, uint64_t size) {
    return htp_iface_mmap_impl(handle, fd, size, 0);
}

AEEResult htp_iface_mmap_extended(remote_handle64 handle, uint32_t fd, uint64_t size) {
    return htp_iface_mmap_impl(handle, fd, size, HTP_BUF_EXTENDED);
}

AEEResult htp_iface_munmap(remote_handle64 handle, uint32 fd) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;

    int32_t  hit   = -1;
    uint64_t base  = 0;
    uint64_t size  = 0;
    uint32_t flags = 0;

    for (;;) {
        mmap_slot_lock(ctx);
        hit = mmap_hash_find_locked(ctx, fd);
        if (hit < 0) {
            mmap_slot_unlock(ctx);
            return AEE_SUCCESS;
        }
        struct htp_mmap * m = &ctx->mmap[hit];
        if (!m->size) {
            mmap_slot_unlock(ctx);
            return AEE_SUCCESS;
        }
        if (m->flags & HTP_BUF_RESERVED) {
            // Another thread is currently unmapping this fd; wait until it
            // completes before returning so host never frees ION prematurely.
            mmap_slot_unlock(ctx);
            hex_pause();
            continue;
        }
        base     = m->base;
        size     = m->size;
        flags    = m->flags;
        m->flags = flags | HTP_BUF_RESERVED; // keep in mmap_hash across htp_munmap
        mmap_slot_unlock(ctx);
        break;
    }

    FARF(HIGH, "unmmap : base 0x%llx fd %u size %llu", (unsigned long long) base, fd, (unsigned long long) size);
    const uint64_t t0       = htp_mmap_timer_start();
    const int      err      = htp_munmap(base, size, flags);
    const uint64_t unmap_us = htp_mmap_timer_stop_us(t0);

    struct htp_mmap * m = &ctx->mmap[hit];
    mmap_slot_lock(ctx);
    htp_mmap_stats_on_unmap_us(&ctx->mmap_stats, unmap_us);
    if (err) {
        m->flags = flags;
        mmap_slot_unlock(ctx);
        return AEE_EFAILED;
    }
    mmap_hash_remove_locked(ctx, fd);
    mmap_slot_clear_locked(m);
    htp_mmap_stats_on_unmap(&ctx->mmap_stats, size);
    mmap_slot_unlock(ctx);

    return AEE_SUCCESS;
}

static bool vtcm_acquire(struct htp_context * ctx) {
    if (!atomic_load(&ctx->vtcm_valid)) {
        int err = HAP_compute_res_acquire_cached(ctx->vtcm_rctx, 10000000u);
        if (err != 0) {
            FARF(ERROR, "ggml-hex: failed to acquire VTCM: 0x%08x", (unsigned) err);
            return false;
        }

        atomic_store(&ctx->vtcm_needs_release, false);
        atomic_store(&ctx->vtcm_valid, true);

        // Drop the priority to make sure we get the release callback from other GGML-HTP and QNN-HTP sessions
        HAP_compute_res_update_priority(ctx->vtcm_rctx, ctx->thread_prio + 10);
    }
    return true;
}

static void vtcm_release(struct htp_context * ctx) {
    atomic_store_explicit(&ctx->dcache_clean_at_idle, false, memory_order_release);
    if (atomic_load(&ctx->vtcm_valid)) {
        atomic_store(&ctx->vtcm_valid, false);
        atomic_store(&ctx->vtcm_needs_release, false);
        HAP_compute_res_release_cached(ctx->vtcm_rctx);
    }
}

static int vtcm_release_callback(unsigned int rctx, void * state) {
    struct htp_context * ctx = (struct htp_context *) state;
    atomic_store(&ctx->vtcm_needs_release, true);
    return 0;
}

static unsigned int vtcm_query_size(void) {
    unsigned int vtcm_size = 8 * 1024 * 1024;  // 8MB default
    unsigned int vtcm_avail;
    compute_res_vtcm_page_t total_layout, avail_layout;
    // some images (e.g. FuSa cDSP) fail the query when the layout out-params are NULL
    HAP_compute_res_query_VTCM(0, &vtcm_size, &total_layout, &vtcm_avail, &avail_layout);
    return vtcm_size;
}

static int vtcm_alloc(struct htp_context * ctx, uint64_t size_override) {
    unsigned int vtcm_size = vtcm_query_size();
    if (size_override) {
        vtcm_size = (unsigned int) size_override;
    }

    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr, 0);
    HAP_compute_res_attr_set_cache_mode(&attr, 1);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, vtcm_size, vtcm_size, vtcm_size); // single page
    HAP_compute_res_attr_set_release_callback(&attr, vtcm_release_callback, (void *) ctx);
    HAP_compute_res_attr_set_hmx_param(&attr, 1);

    // Allocate VTCM for scratch pads
    uint32_t rctx = HAP_compute_res_acquire(&attr, 1000000 /* timeout */);
    if (!rctx) {
        FARF(ERROR, "failed to allocate %zu bytes VTCM\n", ctx->vtcm_size);
        return AEE_ENOMEMORY;
    }

    void * vtcm_ptr;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vtcm_ptr, &vtcm_size) != 0) {
        HAP_compute_res_release(rctx);
        FARF(ERROR, "failed to allocate %zu bytes VTCM (new)\n", ctx->vtcm_size);
        return AEE_ENOMEMORY;
    }

    ctx->vtcm_base          = (uint8_t *) vtcm_ptr;
    ctx->vtcm_size          = vtcm_size;
    ctx->vtcm_total_size    = vtcm_size;
    ctx->vtcm_rctx          = rctx;
    atomic_store(&ctx->vtcm_valid, false);
    atomic_store(&ctx->vtcm_needs_release, false);

    return 0;
}

static void vtcm_free(struct htp_context * ctx) {
    if (ctx->vtcm_rctx) {
        HAP_compute_res_release(ctx->vtcm_rctx);
        ctx->vtcm_base = 0;
        ctx->vtcm_rctx = 0;
    }
}

static void htp_main_thread(void * context);
static void htp_packet_callback(dspqueue_t queue, int error, void * context);
static void htp_error_callback(dspqueue_t queue, int error, void * context);

// Non-BURST modes leave DCVS enabled and keep the HTP awake.
// BURST pins all corners to MAX and disables DCVS.
// Corner constants are from HAP_power.h (HAP_dcvs_voltage_corner_t / HAP_dcvs_exp_vcorner_t).
struct htp_power_profile {
    boolean  dcvs_enable;
    uint32_t bus_min_corner;
    uint32_t bus_max_corner;
    uint32_t bus_target_corner;
    uint32_t core_min_corner;
    uint32_t core_max_corner;
    uint32_t core_target_corner;
    boolean  sleep_disable;
    uint32_t hmx_min_corner;    // only used when __HVX_ARCH__ >= 75
    uint32_t hmx_max_corner;
    uint32_t hmx_target_corner;
    uint32_t hmx_perf_mode;
};

#define HTP_POWER_PROFILE_ENTRY(min_c, max_c, hmx_c) \
    { \
        .dcvs_enable        = TRUE, \
        .bus_min_corner     = (min_c), \
        .bus_max_corner     = (max_c), \
        .bus_target_corner  = (max_c), \
        .core_min_corner    = (min_c), \
        .core_max_corner    = (max_c), \
        .core_target_corner = (max_c), \
        .sleep_disable      = TRUE, \
        .hmx_min_corner     = (hmx_c), \
        .hmx_max_corner     = (hmx_c), \
        .hmx_target_corner  = (hmx_c), \
        .hmx_perf_mode      = HAP_CLK_PERF_HIGH, \
    }

static const struct htp_power_profile htp_power_profiles[HTP_POWER_MODE_COUNT] = {
    [HTP_POWER_MODE_LOW_POWER_SAVER] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_SVS2, HAP_DCVS_VCORNER_SVS2, HAP_DCVS_EXP_VCORNER_MIN_SVS),
    [HTP_POWER_MODE_POWER_SAVER] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_SVS, HAP_DCVS_VCORNER_SVS_PLUS, HAP_DCVS_EXP_VCORNER_SVS),
    [HTP_POWER_MODE_HIGH_POWER_SAVER] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_SVS_PLUS, HAP_DCVS_VCORNER_NOM, HAP_DCVS_EXP_VCORNER_SVS_L2),
    [HTP_POWER_MODE_LOW_BALANCED] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_NOM, HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_EXP_VCORNER_NOM),
    [HTP_POWER_MODE_BALANCED] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_TURBO, HAP_DCVS_EXP_VCORNER_NOM_L1),
    [HTP_POWER_MODE_HIGH_PERFORMANCE] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_TURBO, HAP_DCVS_VCORNER_TURBO_PLUS, HAP_DCVS_EXP_VCORNER_TUR_L2),
    [HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_TURBO_PLUS, HAP_DCVS_EXP_VCORNER_TUR_L2),
    [HTP_POWER_MODE_BURST] = {
        .dcvs_enable        = FALSE,
        .bus_min_corner     = HAP_DCVS_VCORNER_MAX,
        .bus_max_corner     = HAP_DCVS_VCORNER_MAX,
        .bus_target_corner  = HAP_DCVS_VCORNER_MAX,
        .core_min_corner    = HAP_DCVS_VCORNER_MAX,
        .core_max_corner    = HAP_DCVS_VCORNER_MAX,
        .core_target_corner = HAP_DCVS_VCORNER_MAX,
        .sleep_disable      = TRUE,
        .hmx_min_corner     = HAP_DCVS_EXP_VCORNER_MAX,
        .hmx_max_corner     = HAP_DCVS_EXP_VCORNER_MAX,
        .hmx_target_corner  = HAP_DCVS_EXP_VCORNER_MAX,
        .hmx_perf_mode      = HAP_CLK_PERF_HIGH,
    },
};

#undef HTP_POWER_PROFILE_ENTRY

AEEResult htp_iface_start(remote_handle64 handle, uint32_t sess_id, uint64_t dsp_queue_id, uint32_t n_hvx, uint32_t n_hmx, uint64_t vtcm_size, uint64_t max_vmem, uint32_t power_mode) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }
    if (h->abi_negotiated != HTP_IFACE_ABI_VERSION) {
        FARF(ERROR, "refusing start: host/skel wire ABI not negotiated (host_abi=%u skel=%u)",
             (unsigned) h->abi_negotiated, (unsigned) HTP_IFACE_ABI_VERSION);
        return AEE_EBADPARM;
    }

    if (power_mode >= HTP_POWER_MODE_COUNT) {
        FARF(ERROR, "invalid power-mode %u, falling back to burst", (unsigned) power_mode);
        power_mode = HTP_POWER_MODE_BURST;
    }
    const struct htp_power_profile * pwr = &htp_power_profiles[power_mode];
    FARF(ALWAYS, "power-mode %u : dcvs-enable %d bus[%u,%u,%u] core[%u,%u,%u] sleep-disable %d hmx[%u,%u,%u]",
         (unsigned) power_mode, (int) pwr->dcvs_enable,
         (unsigned) pwr->bus_min_corner, (unsigned) pwr->bus_max_corner, (unsigned) pwr->bus_target_corner,
         (unsigned) pwr->core_min_corner, (unsigned) pwr->core_max_corner, (unsigned) pwr->core_target_corner,
         (int) pwr->sleep_disable,
         (unsigned) pwr->hmx_min_corner, (unsigned) pwr->hmx_max_corner, (unsigned) pwr->hmx_target_corner);

    if (h->ctx) {
        FARF(ERROR, "Queue already open");
        return AEE_EITEMBUSY;
    }

    // Cache the original FastRPC thread priority, then calculate compute priority
    int fastrpc_tid  = qurt_thread_get_id();
    int fastrpc_prio = qurt_thread_get_priority(fastrpc_tid);
    int main_prio    = fastrpc_prio - 10;
    if (main_prio < 1) main_prio = 1;

    dspqueue_t dsp_queue = NULL;
    bool use_callbacks = false;

    // Import queue with NULL callbacks to avoid starting dspueue internal threads
    int err = dspqueue_import(dsp_queue_id, NULL, NULL, (void *) h, &dsp_queue);
    if (err == AEE_EBADPARM) {
        // Fallback for devices that don't support NULL callbacks
        FARF(HIGH, "dspqueue import with NULL callbacks failed, trying with callbacks");
        use_callbacks = true;
        err = dspqueue_import(dsp_queue_id, htp_packet_callback, htp_error_callback, (void *) h, &dsp_queue);
    }

    if (err) {
        FARF(ERROR, "Queue import failed with 0x%08x", (unsigned) err);
        return err;
    }

    qurt_sysenv_max_hthreads_t hw_threads;
    qurt_sysenv_get_max_hw_threads(&hw_threads);
    uint32_t hw_nhvx = (qurt_hvx_get_units() >> 8) & 0xFF;
    uint32_t hw_nth  = hw_threads.max_hthreads;
    if (hw_nth > HTP_MAX_NTHREADS) {
        hw_nth = HTP_MAX_NTHREADS;
    }

    if (n_hvx == 0) {
        n_hvx = hw_nhvx;
    }
    if (n_hvx > HTP_MAX_NHVX) {
        n_hvx = HTP_MAX_NHVX;
    }
    if (n_hvx > hw_nth - 1) {
        n_hvx = hw_nth - 1;
    }

    uint32_t n_threads = hw_nth;

    // layout segments of our contiguous block

    // 1. htp_context : sits at the base (block is 4K-aligned via memalign below)
    size_t offset = sizeof(struct htp_context);

    // 2. main_stack
    size_t offset_main_stack = 0;
    size_t size_main_stack   = 0;
    if (!use_callbacks) {
        offset_main_stack = hex_align_up(offset, 4096);
        size_main_stack   = MAIN_THREAD_STACK_SIZE;
        offset = offset_main_stack + size_main_stack;
    }

    // 3. work_queue
    size_t wq_align  = work_queue_alignof();
    size_t offset_wq = hex_align_up(offset, wq_align);
    size_t size_wq   = work_queue_sizeof(n_hvx, WORK_QUEUE_CAPACITY, WORK_QUEUE_STACK_SIZE);
    offset           = offset_wq + size_wq;

    // 4. dma_queue
    size_t dma_align = dma_queue_alignof();
    size_t offset_dma = hex_align_up(offset, dma_align);
    size_t size_dma = 0;
    for (uint32_t i = 0; i < n_threads; i++) {
        size_dma  = hex_align_up(size_dma, dma_queue_alignof());
        size_dma += dma_queue_sizeof(256);
    }
    offset = offset_dma + size_dma;

    // 5. hmx_queue
    size_t offset_hmx = 0;
    size_t size_hmx = 0;
    if (n_hmx) {
        size_t hmx_align = hmx_queue_alignof();
        offset_hmx = hex_align_up(offset, hmx_align);
        size_hmx   = hmx_queue_sizeof(HMX_QUEUE_CAPACITY, HMX_QUEUE_STACK_SIZE);
        offset = offset_hmx + size_hmx;
    }

    size_t footprint = hex_align_up(offset, 128);

    void * block = memalign(4096, footprint);
    if (!block) {
        FARF(ERROR, "Unable to allocate unified block of size %zu\n", footprint);
        dspqueue_close(dsp_queue);
        return AEE_ENOMEMORY;
    }
    memset(block, 0, footprint);

    h->ctx = (struct htp_context *) block;
    struct htp_context * ctx = h->ctx;
    ctx->footprint = footprint;

    // L1D/L2-cached scratchpad for compact Q2_K Q8_1_S16 activations.
    // Allocated separately from the unified context block so hex_l2fetch_block(ctx, ctx->footprint)
    // never pollutes L2 with up to 2 MiB on every graph launch; 2 MiB covers MoE Down up to m=256
    // (8 * 256 * 768 B = 1.5 MiB) and Gate/Up (256 * 3072 B = 768 KiB) without falling back to
    // uncached VTCM scalar loads during short/medium prefill.
    {
        size_t q2k_act_size = 2u * 1024u * 1024u;
        void * q2k_act_buf  = memalign(4096, q2k_act_size);
        if (!q2k_act_buf) {
            q2k_act_size = 256u * 1024u;
            q2k_act_buf  = memalign(4096, q2k_act_size);
        }
        if (q2k_act_buf) {
            memset(q2k_act_buf, 0, q2k_act_size);
            ctx->q2k_act_cache      = (uint8_t *) q2k_act_buf;
            ctx->q2k_act_cache_size = q2k_act_size;
        }
    }
    htp_mmap_stats_init(&ctx->mmap_stats, HTP_MAX_MMAPS);
    ctx->mmap_access_seq = 0;

    ctx->thread_id   = fastrpc_tid;
    ctx->thread_prio = main_prio;
    ctx->max_vmem    = max_vmem;
    ctx->dsp_queue   = dsp_queue;

    err = vtcm_alloc(ctx, vtcm_size);
    if (err != AEE_SUCCESS) {
        FARF(ERROR, "Unable to allocate VTCM");
        htp_iface_stop(handle);
        return AEE_ENOMEMORY;
    }

#ifdef HTP_MMAP_TRACE
    htp_mmap_trace_init();
#else
    HAP_setFARFRuntimeLoggingParams(0xffff, NULL, 0);
#endif

    // Set client class
    {
        HAP_power_request_t request;
        memset(&request, 0, sizeof(HAP_power_request_t));
        request.type    = HAP_power_set_apptype;
        request.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;

        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            htp_iface_stop(handle);
            return err;
        }
    }

    // DCVS setup
#if (__HEXAGON_ARCH__ >= 79)
    unsigned long long dcvs_caps = 0;
#endif
    {
        HAP_power_request_t request;
        memset(&request, 0, sizeof(request));

        request.type                              = HAP_power_set_DCVS_v3;
        request.dcvs_v3.set_dcvs_enable           = TRUE;
        request.dcvs_v3.dcvs_enable               = pwr->dcvs_enable;
        request.dcvs_v3.set_bus_params            = TRUE;
        request.dcvs_v3.bus_params.min_corner     = pwr->bus_min_corner;
        request.dcvs_v3.bus_params.max_corner     = pwr->bus_max_corner;
        request.dcvs_v3.bus_params.target_corner  = pwr->bus_target_corner;
        request.dcvs_v3.set_core_params           = TRUE;
        request.dcvs_v3.core_params.min_corner    = pwr->core_min_corner;
        request.dcvs_v3.core_params.max_corner    = pwr->core_max_corner;
        request.dcvs_v3.core_params.target_corner = pwr->core_target_corner;
        request.dcvs_v3.set_sleep_disable         = TRUE;
        request.dcvs_v3.sleep_disable             = pwr->sleep_disable;

#if (__HEXAGON_ARCH__ >= 79)
        HAP_power_request_t base_req = request;
        HAP_set_dcvs_v3_protected_bus_corners(&request, 1);
        if (power_mode == HTP_POWER_MODE_BURST || power_mode == HTP_POWER_MODE_HIGH_PERFORMANCE) {
            int ddr_err = HAP_set_ddr_perf_mode(&request, 1);
            int cpm_err = HAP_set_dcvs_v3_core_perf_mode(&request, HAP_DCVS_CLK_PERF_HIGH);
            int bpm_err = HAP_set_dcvs_v3_bus_perf_mode(&request, HAP_DCVS_CLK_PERF_HIGH);
            FARF(HIGH, "dcvs perf-mode: ddr=0x%x core_pm=0x%x bus_pm=0x%x",
                 (unsigned) ddr_err, (unsigned) cpm_err, (unsigned) bpm_err);
        }
        {
            HAP_dcvs_request_t cap_req;
            memset(&cap_req, 0, sizeof(cap_req));
            cap_req.type = HAP_DCVS_CAPABILITY_QUERY;
            if (HAP_dcvs_config(NULL, &cap_req) == AEE_SUCCESS) {
                dcvs_caps = cap_req.capability.capability_info;
            }
            FARF(HIGH, "dcvs capabilities: 0x%llx", dcvs_caps);
        }
        if (power_mode == HTP_POWER_MODE_BURST && (dcvs_caps & HAP_DCVS_EXP_VCORNER_PERFMODE_SUPPORT)) {
            HAP_dcvs_request_t exp_req;
            memset(&exp_req, 0, sizeof(exp_req));
            exp_req.type = HAP_DCVS_SET_EXP_VCORNERS;
            exp_req.exp_vcorners.set_core_vcorner          = 1;
            exp_req.exp_vcorners.core_params.min_corner    = HAP_DCVS_EXP_VCORNER_MAX;
            exp_req.exp_vcorners.core_params.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
            exp_req.exp_vcorners.core_params.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
            exp_req.exp_vcorners.set_bus_vcorner           = 1;
            exp_req.exp_vcorners.bus_params.min_corner     = HAP_DCVS_EXP_VCORNER_MAX;
            exp_req.exp_vcorners.bus_params.max_corner     = HAP_DCVS_EXP_VCORNER_MAX;
            exp_req.exp_vcorners.bus_params.target_corner  = HAP_DCVS_EXP_VCORNER_MAX;
            int exp_err = HAP_dcvs_config((void *) &request, &exp_req);
            FARF(HIGH, "dcvs exp_vcorners(MAX): err=0x%x", (unsigned) exp_err);
        }
        if ((err = HAP_power_set((void *) ctx, &request)) != AEE_SUCCESS) {
            FARF(HIGH, "dcvs extended HAP_power_set failed (0x%x), retrying base DCVS_v3", (unsigned) err);
            err = HAP_power_set((void *) ctx, &base_req);
        }
#else
        err = HAP_power_set((void *) ctx, &request);
#endif
        if (err != AEE_SUCCESS) {
            htp_iface_stop(handle);
            return err;
        }

#if (__HEXAGON_ARCH__ >= 79)
        if (power_mode == HTP_POWER_MODE_BURST || power_mode == HTP_POWER_MODE_HIGH_PERFORMANCE) {
            HAP_power_request_t ceng_req;
            memset(&ceng_req, 0, sizeof(ceng_req));
            ceng_req.type               = HAP_power_set_CENG_bus;
            ceng_req.ceng_bus.perf_mode = HAP_CLK_PERF_HIGH;
            bool ceng_exp_ok = false;
            if (dcvs_caps & HAP_DCVS_EXP_VCORNER_PERFMODE_SUPPORT) {
                HAP_dcvs_request_t exp_req;
                memset(&exp_req, 0, sizeof(exp_req));
                exp_req.type = HAP_DCVS_SET_EXP_VCORNERS;
                exp_req.exp_vcorners.set_ceng_vcorner          = 1;
                exp_req.exp_vcorners.ceng_params.min_corner    = HAP_DCVS_EXP_VCORNER_MAX;
                exp_req.exp_vcorners.ceng_params.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
                exp_req.exp_vcorners.ceng_params.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
                ceng_exp_ok = (HAP_dcvs_config((void *) &ceng_req, &exp_req) == AEE_SUCCESS);
            }
            if (!ceng_exp_ok) {
                ceng_req.ceng_bus.min_corner    = pwr->bus_min_corner;
                ceng_req.ceng_bus.max_corner    = pwr->bus_max_corner;
                ceng_req.ceng_bus.target_corner = pwr->bus_target_corner;
            }
            if (dcvs_caps & HAP_DCVS_EXP_PERFMODE_SUPPORT_FOR_CENG_HMX) {
                HAP_dcvs_request_t pm_req;
                memset(&pm_req, 0, sizeof(pm_req));
                pm_req.type = HAP_DCVS_SET_CENG_PERF_MODE;
                pm_req.ceng_perf_mode.perf_mode = HAP_DCVS_CLK_PERF_HIGH;
                (void) HAP_dcvs_config((void *) &ceng_req, &pm_req);
            }
            int ceng_err = HAP_power_set((void *) ctx, &ceng_req);
            FARF(HIGH, "dcvs ceng_bus: exp=%d err=0x%x", (int) ceng_exp_ok, (unsigned) ceng_err);
        }
#endif

        memset(&request, 0, sizeof(request));
        request.type         = HAP_power_set_HVX;
        request.hvx.power_up = TRUE;
        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            htp_iface_stop(handle);
            return err;
        }
    }

#if __HVX_ARCH__ >= 75
    {
        // Power on HMX and set HMX clock
        HAP_power_request_t request;
        memset(&request, 0, sizeof(HAP_power_request_t));
        request.type = HAP_power_set_HMX_v2;
        request.hmx_v2.set_power     = TRUE;
        request.hmx_v2.power_up      = TRUE;
        request.hmx_v2.set_clock     = TRUE;
        request.hmx_v2.target_corner = pwr->hmx_target_corner;
        request.hmx_v2.min_corner    = pwr->hmx_min_corner;
        request.hmx_v2.max_corner    = pwr->hmx_max_corner;
        request.hmx_v2.perf_mode     = pwr->hmx_perf_mode;
#if (__HEXAGON_ARCH__ >= 79)
        HAP_power_request_t base_req = request;
        bool hmx_ext_set = false;
        if ((power_mode == HTP_POWER_MODE_BURST || power_mode == HTP_POWER_MODE_HIGH_PERFORMANCE) &&
                (dcvs_caps & HAP_DCVS_EXP_PERFMODE_SUPPORT_FOR_CENG_HMX)) {
            HAP_dcvs_request_t pm_req;
            memset(&pm_req, 0, sizeof(pm_req));
            pm_req.type = HAP_DCVS_SET_HMX_PERF_MODE;
            pm_req.hmx_perf_mode.perf_mode = HAP_DCVS_CLK_PERF_HIGH;
            hmx_ext_set = (HAP_dcvs_config((void *) &request, &pm_req) == AEE_SUCCESS);
        }
        FARF(ALWAYS, "Setting HMX clock\n");
        err = HAP_power_set((void *) ctx, &request);
        if (err != AEE_SUCCESS && hmx_ext_set) {
            FARF(HIGH, "hmx_v2 extended HAP_power_set failed (0x%x), retrying base HMX_v2", (unsigned) err);
            err = HAP_power_set((void *) ctx, &base_req);
        }
#else
        FARF(ALWAYS, "Setting HMX clock\n");
        err = HAP_power_set((void *) ctx, &request);
#endif
        if (err != AEE_SUCCESS) {
            FARF(ERROR, "ggml-hex: error setting HMX clock.");
            htp_iface_stop(handle);
            return err;
        }
    }
#else
    {
        // Power on HMX
        HAP_power_request_t request;
        memset(&request, 0, sizeof(HAP_power_request_t));
        request.type         = HAP_power_set_HMX;
        request.hmx.power_up = TRUE;
        FARF(ALWAYS, "Powering HMX on\n");
        err = HAP_power_set((void *) ctx, &request);
        if (err != AEE_SUCCESS) {
            FARF(ERROR, "ggml-hex: error powering on HMX.");
            htp_iface_stop(handle);
            return err;
        }
    }
#endif

    ctx->n_threads = n_threads;
    ctx->n_hvx     = n_hvx;
    ctx->n_hvx_div = init_fastdiv_values(ctx->n_hvx);

    // Initialize DMA queues
    uint8_t * dma_ptr_curr = (uint8_t *) ((uintptr_t) block + offset_dma);
    size_t size_dma_q = dma_queue_sizeof(256);

    for (int i = 0; i < ctx->n_threads; i++) {
        dma_ptr_curr = (uint8_t *) hex_align_up((uintptr_t) dma_ptr_curr, dma_queue_alignof());
        ctx->dma[i] = dma_queue_init(dma_ptr_curr, 256, &ctx->trace[i]);
        dma_ptr_curr += size_dma_q;
    }

    ctx->ddr_spad_size = HTP_DDR_SPAD_SIZE;
    ctx->ddr_spad_base = memalign(128, ctx->ddr_spad_size);

    htp_thread_reset();

    void * wq_ptr = (void *) ((uintptr_t) block + offset_wq);
    ctx->hvx_queue = work_queue_init(wq_ptr, n_hvx, WORK_QUEUE_CAPACITY, WORK_QUEUE_STACK_SIZE, ctx->dma, ctx->trace);

    ctx->hmx_enabled = n_hmx;
    ctx->hmx_queue   = NULL;
    if (n_hmx) {
        void * hmx_ptr = (void *) ((uintptr_t) block + offset_hmx);
        ctx->hmx_queue = hmx_queue_init(hmx_ptr, HMX_QUEUE_CAPACITY, HMX_QUEUE_STACK_SIZE, ctx->vtcm_rctx, ctx->dma, ctx->trace);
    }
    FARF(HIGH, "HMX %s (n_hmx=%d)", ctx->hmx_enabled ? "enabled" : "disabled", n_hmx);

    ctx->main_stack = NULL;
    ctx->main_thread = 0;
    atomic_store(&ctx->killed, false);

    if (!use_callbacks) {
        // Start main compute thread
        ctx->main_stack = (void *) ((uintptr_t) block + offset_main_stack);

        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, ctx->main_stack);
        qurt_thread_attr_set_stack_size(&attr, size_main_stack);
        qurt_thread_attr_set_priority(&attr, main_prio);
        qurt_thread_attr_set_name(&attr, "htp-main");

        int err_thread = qurt_thread_create(&ctx->main_thread, &attr, htp_main_thread, ctx);
        if (err_thread) {
            FARF(ERROR, "Unable to create htp main thread: %d", err_thread);
            htp_iface_stop(handle);
            return AEE_ENOMEMORY;
        }
    }

    FARF(HIGH, "session %u started: n-hvx %u vtcm-size %zu vtcm-rctx %u n-threads %u thread-id %d thread-prio %d \n",
         sess_id, ctx->n_hvx, ctx->vtcm_size, ctx->vtcm_rctx, ctx->n_threads, ctx->thread_id, ctx->thread_prio);

    htp_mmap_stats_log(ctx, "session-start");

    return AEE_SUCCESS;
}

AEEResult htp_iface_stop(remote_handle64 handle) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;

    if (ctx->main_thread) {
        atomic_store(&ctx->killed, true);
        int status;
        const int jerr = qurt_thread_join(ctx->main_thread, &status);
        if (jerr != 0) {
            FARF(ERROR, "stop: qurt_thread_join failed %d; compute not quiesced", jerr);
            return jerr;
        }
        ctx->main_thread = 0;
    }

    int err = dspqueue_close(ctx->dsp_queue);
    if (err != 0) {
        FARF(ERROR, "Queue close failed with 0x%08x", (unsigned) err);
        return err;
    }
    ctx->dsp_queue = NULL;

    work_queue_free(ctx->hvx_queue);

    for (int i = 0; i < ctx->n_threads; i++) {
        dma_queue_free(ctx->dma[i]);
    }

    if (ctx->hmx_queue) {
        hmx_queue_free(ctx->hmx_queue);
        ctx->hmx_queue = NULL;
    }
    ctx->hmx_enabled = false;

    vtcm_free(ctx);

    int pwr_err = HAP_power_destroy((void *) ctx);
    FARF(HIGH, "stop: HAP_power_destroy err=0x%x", (unsigned) pwr_err);

    if (ctx->ddr_spad_base) {
        free(ctx->ddr_spad_base);
        ctx->ddr_spad_base = NULL;
        ctx->ddr_spad_size = 0;
    }

    if (ctx->q2k_act_cache) {
        free(ctx->q2k_act_cache);
        ctx->q2k_act_cache      = NULL;
        ctx->q2k_act_cache_size = 0;
    }

    for (uint32_t i = 0; i < HTP_MAX_MMAPS; i++) {
        uint64_t base  = 0;
        uint64_t size  = 0;
        uint32_t flags = 0;
        uint32_t fd    = (uint32_t) -1;
        mmap_slot_lock(ctx);
        struct htp_mmap * m = &ctx->mmap[i];
        if (m->size && !(m->flags & HTP_BUF_RESERVED)) {
            base     = m->base;
            size     = m->size;
            flags    = m->flags;
            fd       = (uint32_t) m->fd;
            m->flags = flags | HTP_BUF_RESERVED;
        }
        mmap_slot_unlock(ctx);
        if (!size) continue;

        const int mun_err = htp_munmap(base, size, flags);
        mmap_slot_lock(ctx);
        if (mun_err != 0) {
            m->flags = flags;
            mmap_slot_unlock(ctx);
            FARF(ERROR, "stop: DSP munmap failed fd %u size %llu err %d; keeping ctx for close retry",
                 fd, (unsigned long long) size, mun_err);
            return HTP_ERR_UNMAP_UNCONFIRMED;
        }
        if (fd != (uint32_t) -1) {
            mmap_hash_remove_locked(ctx, fd);
        }
        mmap_slot_clear_locked(m);
        htp_mmap_stats_on_unmap(&ctx->mmap_stats, size);
        mmap_slot_unlock(ctx);
    }

    htp_mmap_stats_log(ctx, "session-stop");

    free(ctx);
    h->ctx = NULL;

    return AEE_SUCCESS;
}

AEEResult htp_iface_hwinfo(remote_handle64 handle, uint32_t * n_threads, uint32_t * n_hvx, uint32_t * n_hmx, uint64_t * vtcm_size) {
    (void)handle;
    if (!n_threads || !n_hvx || !n_hmx || !vtcm_size) {
        return AEE_EBADPARM;
    }

    qurt_sysenv_max_hthreads_t hw_threads;
    qurt_sysenv_get_max_hw_threads(&hw_threads);
    uint32_t hw_nhvx = (qurt_hvx_get_units() >> 8) & 0xFF;

    uint32_t n_threads_val = hw_threads.max_hthreads;
    if (n_threads_val > HTP_MAX_NTHREADS) {
        n_threads_val = HTP_MAX_NTHREADS;
    }

    uint32_t n_hvx_val = hw_nhvx;
    if (n_hvx_val > HTP_MAX_NHVX) {
        n_hvx_val = HTP_MAX_NHVX;
    }
    if (n_hvx_val > n_threads_val - 1) {
        n_hvx_val = n_threads_val - 1;
    }

    *n_threads = n_threads_val;
    *n_hvx     = n_hvx_val;
    *n_hmx     = 1;

    *vtcm_size = vtcm_query_size();

    return AEE_SUCCESS;
}

AEEResult htp_iface_capabilities(remote_handle64 handle, uint32_t * flags) {
    (void) handle;
    if (!flags) {
        return AEE_EBADPARM;
    }

    *flags = HTP_CAP_BIT_Q3K_COMPACT | HTP_CAP_ROWNORM | HTP_CAP_Q4_DSP_BOUNDARY | HTP_CAP_Q4_BOUNDARY_STEPS | HTP_CAP_MOE_MAP_SLOTS | HTP_CAP_RESIDUAL_PROJ;
    return AEE_SUCCESS;
}

AEEResult htp_iface_abi_version(remote_handle64 handle, uint32_t * abi_version) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !abi_version) return AEE_EBADPARM;
    h->abi_negotiated = HTP_IFACE_ABI_VERSION;
    *abi_version = HTP_IFACE_ABI_VERSION;
    return AEE_SUCCESS;
}

AEEResult htp_iface_mmap_stats(remote_handle64 handle, htp_iface_mmap_counters * stats) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx || !stats) {
        return AEE_EBADPARM;
    }
    struct htp_mmap_stats snap;
    mmap_slot_lock(h->ctx);
    snap = h->ctx->mmap_stats;
    mmap_slot_unlock(h->ctx);

    const struct htp_mmap_stats * s = &snap;

    memset(stats, 0, sizeof(*stats));
    stats->live_mmaps   = s->live;
    stats->peak_mmaps   = s->peak;
    stats->table_size   = s->table_size;
    stats->reserved     = s->reserved;
    stats->live_bytes   = s->live_bytes;
    stats->peak_bytes   = s->peak_bytes;
    stats->mmap_calls   = s->n_mmap;
    stats->munmap_calls = s->n_munmap;
    stats->reuse        = s->n_reuse;
    stats->defrag       = s->n_defrag;
    stats->drop         = s->n_drop;
    stats->full         = s->n_full;
    stats->fail         = s->n_fail;
    stats->batches      = s->n_batches;
    stats->map_us       = s->map_us;
    stats->unmap_us     = s->unmap_us;

    return AEE_SUCCESS;
}

AEEResult htp_iface_slab_table(remote_handle64 handle, htp_iface_slab_table_stats * stats) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx || !stats) {
        return AEE_EBADPARM;
    }
    const struct htp_context * ctx = h->ctx;

    memset(stats, 0, sizeof(*stats));
    stats->n_slots       = ctx->slab_last_n_slots;
    stats->n_local0      = ctx->slab_last_n_local0;
    stats->valid_now     = ctx->slab_table_n;
    stats->max_slots     = HTP_SLAB_TABLE_MAX;
    stats->n_weights     = ctx->slab_last_n_weights;
    stats->n_local0_1    = ctx->slab_last_n_local0_1;
    stats->reserved      = 0;
    stats->base0         = ctx->slab_last_base0;
    stats->base1         = ctx->slab_last_base1;
    stats->base0_1       = ctx->slab_last_base0_1;
    stats->base1_1       = ctx->slab_last_base1_1;
    stats->publishes     = ctx->slab_pub_count;
    stats->releases      = ctx->slab_rel_count;

    return AEE_SUCCESS;
}

_Static_assert(sizeof(struct htp_hap_cmd) == sizeof(htp_iface_hap_payload),
               "htp_hap_cmd must match htp_iface_hap_cmd layout");

AEEResult htp_iface_hap_cmd(remote_handle64 handle, const htp_iface_hap_payload * cmd, htp_iface_hap_payload * out) {
    if (!cmd || !out) {
        return AEE_EBADPARM;
    }
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    atomic_store_explicit(&h->ctx->dcache_clean_at_idle, false, memory_order_release);
    struct htp_hap_cmd c;
    memset(&c, 0, sizeof(c));
    memcpy(&c, cmd, sizeof(c));
    const int err = htp_hap_probe_exec(&c, h->ctx);
    atomic_store_explicit(&h->ctx->dcache_clean_at_idle, false, memory_order_release);
    if (err != 0) {
        return err;
    }
    memcpy(out, &c, sizeof(c));
    return AEE_SUCCESS;
}

static void htp_error_callback(dspqueue_t queue, int error, void * context) {
    // No errors expected on the DSP.
    FARF(ERROR, "Error callback: 0x%08x", (unsigned) error);
}

struct profile_data {
    uint64_t usecs;
    uint64_t cycles_start;
    uint64_t cycles_stop;
    uint32_t pmu_counters[HEX_NUM_PMU_COUNTERS];
};

static inline void profile_start(uint32_t mode, struct profile_data * d) {
    switch (mode) {
        case HTP_PROF_PMU:
            hex_get_pmu(d->pmu_counters);
            // fallthrough
        case HTP_PROF_BASIC:
        case HTP_PROF_TRACE:
            d->usecs  = HAP_perf_get_qtimer_count();
            d->cycles_start = hex_get_cycles();
            break;
        default:
            break;
    }
}

static inline void profile_stop(uint32_t mode, struct profile_data * d) {
    uint32_t pmu_counters[HEX_NUM_PMU_COUNTERS];
    switch (mode) {
        case HTP_PROF_PMU:
            hex_get_pmu(pmu_counters);
            for (int i = 0; i < HEX_NUM_PMU_COUNTERS; i++) {
                d->pmu_counters[i] = pmu_counters[i] - d->pmu_counters[i];
            }
            // fallthrough
        case HTP_PROF_BASIC:
        case HTP_PROF_TRACE:
            d->usecs  = HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - d->usecs);
            d->cycles_stop = hex_get_cycles();
            break;
        default:
            break;
    }
}

static int op_fence(struct htp_ops_context * octx) {
    struct htp_context *ctx = octx->ctx;
    struct htp_thread_trace * tr = &ctx->trace[0];
    const uint32_t seq  = (uint32_t) octx->op_params[0];
    const uint32_t mode = (uint32_t) octx->op_params[1];

    htp_trace_event_start(tr, HTP_TRACE_EVT_FENCE, (uint16_t) seq);

    const struct htp_tensor * sync = octx->src[0];
    atomic_uint * sync_fence = (atomic_uint *) (uintptr_t) sync->data;

    if (mode == 1) {
        htp_dcache_flush_dirty_ranges(ctx);

        htp_mdev_group_barrier(octx);

        if (ctx->mdev.idx == 0) {
            htp_fence_write(sync_fence, seq, octx->status);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_FENCE, (uint16_t) seq);
        FARF(HIGH, "ggml-hex: sync-signal : fence %p seq 0x%x status %d\n", sync_fence, seq, octx->status);
        return octx->status;
    }

    int status = HTP_STATUS_OK;
    uint64_t spins = 0;
    while (1) {
        uint32_t sync_seq;
        uint32_t sync_status;
        htp_fence_read(sync_fence, &sync_seq, &sync_status);
        if ((int32_t)(sync_seq - seq) >= 0) {
            if (sync_status > HTP_STATUS_OK) {
                FARF(ERROR, "ggml-hex: sync-wait peer failed with status %u : fence %p seq 0x%x\n", sync_status, sync_fence, seq);
                status = sync_status;
            }
            break;
        }
        if (++spins > HTP_FENCE_TIMEOUT) {
            FARF(ERROR, "ggml-hex: sync-wait TIMEOUT : fence %p spins %llu seq 0x%x\n", sync_fence, spins, seq);
            status = HTP_STATUS_INTERNAL_ERR;
            break;
        }
        hex_pause();
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_FENCE, (uint16_t) seq);

    FARF(HIGH, "ggml-hex: sync-done : fence %p spins %llu seq 0x%x\n", sync_fence, spins, seq);
    return status;
}

static int op_mdev_group(struct htp_ops_context * octx) {
    struct htp_context * ctx = octx->ctx;
    const struct htp_tensor * sync = octx->src[0];
    ctx->mdev.idx   = (uint16_t) octx->op_params[0];
    ctx->mdev.count = (uint16_t) sync->ne[1];
    if (ctx->mdev.count > 1) {
        ctx->mdev.count_div = init_fastdiv_values(ctx->mdev.count);
        ctx->mdev.fence_base = (uint8_t *) sync->data;
    }
    return HTP_STATUS_OK;
}

static int op_moe_map_slots(struct htp_ops_context * octx) {
    // Stage-2 DSP slot-map is single-HTP only (real single-HTP leaves mdev.count == 0).
    if (octx->ctx->mdev.count > 1) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_tensor * table_t = octx->src[0];
    const struct htp_tensor * ids_t   = octx->src[1];
    const struct htp_tensor * log_t   = octx->src[2];
    const struct htp_tensor * dst_t   = octx->dst;

    if (!table_t || !ids_t || !dst_t ||
        table_t->type != HTP_TYPE_I16 ||
        ids_t->type   != HTP_TYPE_I32 ||
        dst_t->type   != HTP_TYPE_I32 ||
        htp_tensor_is_extended(table_t) ||
        htp_tensor_is_extended(ids_t)   ||
        htp_tensor_is_extended(dst_t)   ||
        !htp_tensor_is_contiguous(table_t, sizeof(int16_t)) ||
        !htp_tensor_is_contiguous(ids_t,   sizeof(int32_t)) ||
        !htp_tensor_is_contiguous(dst_t,   sizeof(int32_t))) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t n_expert = table_t->ne[0] * table_t->ne[1];
    const uint32_t n_slots  = (uint32_t) octx->op_params[2];
    const uint32_t n_ids    = (uint32_t) octx->op_params[3];
    const uint32_t ids_ne   = ids_t->ne[0] * ids_t->ne[1] * ids_t->ne[2] * ids_t->ne[3];
    const uint32_t dst_ne   = dst_t->ne[0] * dst_t->ne[1] * dst_t->ne[2] * dst_t->ne[3];

    if (n_expert == 0 || n_slots == 0 || n_ids == 0 ||
        n_ids > HTP_MOE_SLOT_MAP_MAX_IDS || n_ids > ids_ne || n_ids > dst_ne) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    int32_t * hit_log = NULL;
    if (log_t != NULL) {
        const uint32_t log_ne = log_t->ne[0] * log_t->ne[1] * log_t->ne[2] * log_t->ne[3];
        if (log_t->type != HTP_TYPE_I32 ||
            htp_tensor_is_extended(log_t) ||
            !htp_tensor_is_contiguous(log_t, sizeof(int32_t)) ||
            n_ids > log_ne) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        hit_log = (int32_t *) (uintptr_t) log_t->data;
    }

    const int16_t * table      = (const int16_t *) (uintptr_t) table_t->data;
    const int32_t * expert_ids = (const int32_t *) (uintptr_t) ids_t->data;
    int32_t       * slot_ids   = (int32_t *)       (uintptr_t) dst_t->data;

    struct htp_moe_slot_map_result res;
    const enum htp_moe_map_status st = htp_moe_map_slots_i16(
            table, n_expert, expert_ids, slot_ids, n_ids, n_slots, &res);

    if (st == HTP_MOE_MAP_OK) {
        if (hit_log != NULL) {
            memcpy(hit_log, expert_ids, (size_t) n_ids * sizeof(int32_t));
            htp_dcache_mark_dirty_tensors(octx->ctx, &log_t, 1);
        }
        return HTP_STATUS_OK;
    }

    if (st == HTP_MOE_MAP_MISS) {
        if (hit_log != NULL) {
            hit_log[0] = -1;
            htp_dcache_mark_dirty_tensors(octx->ctx, &log_t, 1);
        }
        return HTP_STATUS_MOE_MISS;
    }

    FARF(ERROR, "moe-map-slots: OOB expert/slot layer=%d pos=%u expert=%d (n_expert=%u n_slots=%u)",
         (int) octx->op_params[0], (unsigned) res.first_miss_pos, (int) res.first_miss_expert,
         (unsigned) n_expert, (unsigned) n_slots);
    return HTP_STATUS_INVAL_PARAMS;
}

static int execute_op(struct htp_ops_context * octx) {
    switch (octx->op) {
        case HTP_OP_MDEV_GROUP:
            return op_mdev_group(octx);

        case HTP_OP_FENCE:
            return op_fence(octx);

        case HTP_OP_ALLREDUCE:
        case HTP_OP_ALLREDUCE_ADD:
            return op_allreduce(octx);

        case HTP_OP_MUL_MAT:
        case HTP_OP_MUL_MAT_ADD:
            return op_matmul(octx);

        case HTP_OP_MUL_MAT_ID:
            return op_matmul_id(octx);

        case HTP_OP_MUL_MAT_ID_SLAB:
            return op_matmul_id_slab(octx);

        case HTP_OP_MUL_MAT_ID_SLAB_N:
            return op_matmul_id_slab_n(octx);

        case HTP_OP_MUL_MAT_ID_CHUNKS:
            return op_matmul_id_chunks(octx);

        case HTP_OP_MUL_MAT_ID_REGISTRY:
            return op_matmul_id_registry(octx);

        case HTP_OP_MUL_MAT_ID_NX:
        case HTP_OP_MUL_MAT_ID_CHUNKS_NX:
        case HTP_OP_MUL_MAT_ID_SLAB_NX:
            return op_matmul_id_nx(octx);

        case HTP_OP_MUL_MAT_NX:
            return op_matmul_nx(octx);

        case HTP_OP_MUL:
        case HTP_OP_ADD:
        case HTP_OP_SUB:
        case HTP_OP_DIV:
        case HTP_OP_ADD_ID:
            return op_binary(octx);

        case HTP_OP_NORM:
        case HTP_OP_RMS_NORM:
        case HTP_OP_RMS_NORM_MUL:
        case HTP_OP_RMS_NORM_MUL_ADD:
        case HTP_OP_SCALE:
        case HTP_OP_CLAMP:
        case HTP_OP_LEAKY_RELU:
        case HTP_OP_SQR:
        case HTP_OP_SQRT:
        case HTP_OP_UNARY_SOFTPLUS:
        case HTP_OP_UNARY_SIGMOID:
        case HTP_OP_UNARY_SILU:
        case HTP_OP_UNARY_GELU:
        case HTP_OP_UNARY_GELU_QUICK:
        case HTP_OP_UNARY_GELU_ERF:
        case HTP_OP_UNARY_NEG:
        case HTP_OP_UNARY_EXP:
        case HTP_OP_UNARY_TANH:
        case HTP_OP_UNARY_ABS:
        case HTP_OP_UNARY_LOG:
        case HTP_OP_UNARY_RELU:
        case HTP_OP_UNARY_STEP:
        case HTP_OP_UNARY_CEIL:
        case HTP_OP_UNARY_SGN:
        case HTP_OP_L2_NORM:
        case HTP_OP_HADAMARD:
            return op_unary(octx);

        case HTP_OP_GLU_SWIGLU:
        case HTP_OP_GLU_SWIGLU_OAI:
        case HTP_OP_GLU_SWIGLU_CLAMP:
        case HTP_OP_GLU_GEGLU:
        case HTP_OP_GLU_GEGLU_QUICK:
        case HTP_OP_GLU_GEGLU_ERF:
        case HTP_OP_GLU_REGLU:
        case HTP_OP_GLU_SIGMOID:
            return op_glu(octx);

        case HTP_OP_SOFTMAX:
            return op_softmax(octx);

        case HTP_OP_ROPE:
            return op_rope(octx);

        case HTP_OP_FLASH_ATTN_EXT:
            return op_flash_attn_ext(octx);

        case HTP_OP_SET_ROWS:
            return op_set_rows(octx);

        case HTP_OP_GET_ROWS:
            return op_get_rows(octx);

        case HTP_OP_MOE_MAP_SLOTS:
            return op_moe_map_slots(octx);

        case HTP_OP_SUM:
            return op_sum(octx);

        case HTP_OP_SUM_ROWS:
            return op_sum_rows(octx);

        case HTP_OP_CPY:
        case HTP_OP_CPY_FENCE:
            return op_cpy(octx);

        case HTP_OP_REPEAT:
            return op_repeat(octx);

        case HTP_OP_ARGSORT:
            return op_argsort(octx);

        case HTP_OP_TOP_K:
            return op_top_k(octx);

        case HTP_OP_ARGMAX:
            return op_argmax(octx);

        case HTP_OP_SSM_CONV:
            return op_ssm_conv(octx);

        case HTP_OP_CUMSUM:
            return op_cumsum(octx);

        case HTP_OP_TOP_K_MASK:
            return op_top_k_mask(octx);

        case HTP_OP_FILL:
            return op_fill(octx);

        case HTP_OP_DIAG:
            return op_diag(octx);

        case HTP_OP_SOLVE_TRI:
            return op_solve_tri(octx);

        case HTP_OP_PAD:
            return op_pad(octx);

        case HTP_OP_IM2COL:
            return op_im2col(octx);

        case HTP_OP_IM2COL_3D:
            return op_im2col_3d(octx);

        case HTP_OP_CONV_2D:
        case HTP_OP_CONV_3D:
            return op_conv_2d(octx);

        case HTP_OP_CONV_2D_DW:
            return op_conv_2d_dw(octx);

        case HTP_OP_ROLL:
            return op_roll(octx);

        case HTP_OP_POOL_2D:
            return op_pool_2d(octx);

        case HTP_OP_POOL_1D:
            return op_pool_1d(octx);

        case HTP_OP_DSV4_HC_PRE:
            return op_dsv4_hc_pre(octx);

        case HTP_OP_DSV4_HC_POST:
            return op_dsv4_hc_post(octx);

        case HTP_OP_CONCAT:
            return op_concat(octx);

        case HTP_OP_GATED_DELTA_NET:
            return op_gated_delta_net(octx);

        case HTP_OP_LIGHTNING_INDEXER:
            return op_lightning_indexer(octx);

        case HTP_OP_TRI:
            return op_unary(octx);

        case HTP_OP_UPSCALE:
            return op_upscale(octx);

        case HTP_OP_INVALID:
            break;
    }

    FARF(ERROR, "Unknown Op %u", octx->op);
    return HTP_STATUS_NO_SUPPORT;
}

static inline bool reuse_buf_locked(struct htp_context * ctx, uint64_t m_reuse[HTP_MMAP_MASK_WORDS], struct htp_buf_desc * b, struct htp_opbuf_stats * st, uint64_t cur_seq) {
    b->base = NULL;

    _Static_assert(HTP_MAX_MMAPS <= HTP_MMAP_MASK_BITS, "m_reuse bitmap must be widened");

    const uint32_t want_flags = b->flags | (b->fixed_va ? HTP_BUF_EXTENDED : 0);
    const int32_t hit = mmap_hash_find_locked(ctx, (uint32_t) b->fd);
    htp_opbuf_stats_scan(st, 1);
    if (hit >= 0) {
        struct htp_mmap * m = ctx->mmap + hit;
        if (m->size && !(m->flags & (HTP_BUF_LEAKED | HTP_BUF_RESERVED)) &&
                m->fd == b->fd && m->flags == want_flags) {
            b->base = m->base;
            htp_vmem_evict_note_reuse(&m->evict, cur_seq);
            htp_mmap_mask_set(m_reuse, (uint32_t) hit);
            htp_mmap_stats_on_reuse(&ctx->mmap_stats);
            htp_opbuf_stats_reuse(st);
            return true;
        }
    }

    return false;
}

static inline int32_t pick_32bit_evict_victim_locked(
        const struct htp_context * ctx, const uint64_t m_skip[HTP_MMAP_MASK_WORDS], uint64_t cur_seq) {
    int32_t best_idx = -1;
    struct htp_vmem_evict_key best_key = { 0, 0, 0, 0 };

    for (uint32_t i = 0; i < HTP_MAX_MMAPS; i++) {
        if (htp_mmap_mask_test(m_skip, i)) {
            continue;
        }
        const struct htp_mmap * m = &ctx->mmap[i];
        if (!m->size || (m->flags & (HTP_BUF_EXTENDED | HTP_BUF_RESERVED | HTP_BUF_LEAKED))) {
            continue;
        }
        const struct htp_vmem_evict_key key = htp_vmem_evict_make_key(m->size, &m->evict, cur_seq);
        if (best_idx < 0 || htp_vmem_evict_key_better(key, best_key)) {
            best_idx = (int32_t) i;
            best_key = key;
        }
    }
    return best_idx;
}

static inline bool drop_32bit_mmap(struct htp_context * ctx, uint32_t idx, struct htp_opbuf_stats * st, uint64_t * dropped_size) {
    if (dropped_size) *dropped_size = 0;

    uint64_t base  = 0;
    uint64_t size  = 0;
    uint32_t flags = 0;
    uint32_t fd    = (uint32_t) -1;

    mmap_slot_lock(ctx);
    struct htp_mmap * m = &ctx->mmap[idx];
    if (!m->size || (m->flags & (HTP_BUF_EXTENDED | HTP_BUF_RESERVED | HTP_BUF_LEAKED))) {
        mmap_slot_unlock(ctx);
        return false;
    }
    base     = m->base;
    size     = m->size;
    flags    = m->flags;
    fd       = (uint32_t) m->fd;
    m->flags = flags | HTP_BUF_RESERVED; // keep in mmap_hash across htp_munmap
    mmap_slot_unlock(ctx);

    const uint64_t t0       = htp_mmap_timer_start();
    const int      mun_err  = htp_munmap(base, size, flags);
    const uint64_t unmap_us = htp_mmap_timer_stop_us(t0);

    mmap_slot_lock(ctx);
    htp_mmap_stats_on_unmap_us(&ctx->mmap_stats, unmap_us);
    if (mun_err != 0) {
        m->flags = flags;
        mmap_slot_unlock(ctx);
        FARF(ERROR, "drop: DSP munmap failed fd %u size %llu err %d; keeping mapping",
             fd, (unsigned long long) size, mun_err);
        return false;
    }
    if (fd != (uint32_t) -1) {
        mmap_hash_remove_locked(ctx, fd);
    }
    mmap_slot_clear_locked(m);
    htp_mmap_stats_on_unmap(&ctx->mmap_stats, size);
    htp_mmap_stats_on_drop(&ctx->mmap_stats);
    const uint32_t live = ctx->mmap_stats.live;
    mmap_slot_unlock(ctx);

    htp_opbuf_stats_drop(st, size);
    FARF(ALWAYS, "unmap : fd %u base 0x%llx size %llu dsp_live_mmaps=%u", fd, (unsigned long long) base,
         (unsigned long long) size, (unsigned) live);
    if (dropped_size) *dropped_size = size;
    return true;
}

static inline bool mmap_buf(struct htp_context * ctx, struct htp_buf_desc * b, struct htp_opbuf_stats * st) {
    if (b->base) return true; // already mapped

    const uint32_t eff_flags = b->flags | (b->fixed_va ? HTP_BUF_EXTENDED : 0);
    int32_t slot_idx = -1;

    for (;;) {
        mmap_slot_lock(ctx);
        const int32_t prior = mmap_hash_find_locked(ctx, (uint32_t) b->fd);
        if (prior >= 0) {
            struct htp_mmap * pm = &ctx->mmap[prior];
            if (pm->flags & HTP_BUF_RESERVED) {
                mmap_slot_unlock(ctx);
                hex_pause();
                continue;
            }
            if (pm->flags & HTP_BUF_LEAKED) {
                const uint64_t pbase  = pm->base;
                const uint64_t psize  = pm->size;
                const uint32_t pflags = pm->flags;
                pm->flags = pflags | HTP_BUF_RESERVED; // keep in mmap_hash across htp_munmap
                mmap_slot_unlock(ctx);

                const int uerr = htp_munmap(pbase, psize, pflags);
                mmap_slot_lock(ctx);
                if (uerr != 0) {
                    pm->flags = pflags;
                    mmap_slot_unlock(ctx);
                    FARF(ERROR, "mmap_buf: leaked fd %u cleanup unmap failed %d", b->fd, uerr);
                    return false;
                }
                mmap_hash_remove_locked(ctx, (uint32_t) b->fd);
                mmap_slot_clear_locked(pm);
                htp_mmap_stats_on_unmap(&ctx->mmap_stats, psize);
                mmap_slot_unlock(ctx);
                continue;
            }
            if (pm->size == b->size && pm->flags == eff_flags) {
                b->base = pm->base;
                htp_vmem_evict_note_reuse(&pm->evict, ctx->mmap_access_seq);
                htp_mmap_stats_on_reuse(&ctx->mmap_stats);
                htp_opbuf_stats_reuse(st);
                mmap_slot_unlock(ctx);
                return true;
            }
            mmap_slot_unlock(ctx);
            FARF(ERROR, "mmap_buf: fd %u already has a tracked mapping; refusing duplicate", b->fd);
            return false;
        }

        // Reserve an unused slot while holding mmap_slot_lock
        for (uint32_t i = 0; i < HTP_MAX_MMAPS; i++) {
            struct htp_mmap * m = &ctx->mmap[i];
            htp_opbuf_stats_scan(st, 1);
            if (!m->size) {
                m->base  = 0;
                m->fd    = (uint32_t) -2;
                m->size  = 1;
                m->flags = HTP_BUF_RESERVED;
                slot_idx = (int32_t) i;
                break;
            }
        }
        if (slot_idx < 0) {
            htp_mmap_stats_on_full(&ctx->mmap_stats);
            mmap_slot_unlock(ctx);
            FARF(ERROR, "mmap failed : exceeded mapping capacity limit of %u", HTP_MAX_MMAPS);
            return false;
        }
        mmap_slot_unlock(ctx);
        break;
    }

    uint64_t leak_va = 0, leak_size = 0;
    const uint64_t t0     = htp_mmap_timer_start();
    const uint64_t va     = htp_mmap(b->fd, b->size, b->flags, b->fixed_va, &leak_va, &leak_size);
    const uint64_t map_us = htp_mmap_timer_stop_us(t0);

    struct htp_mmap * m = &ctx->mmap[slot_idx];
    mmap_slot_lock(ctx);
    htp_mmap_stats_on_map_us(&ctx->mmap_stats, map_us);
    if (va == 0) {
        if (leak_va) {
            const uint64_t tracked_size = leak_size ? leak_size : b->size;
            m->base  = leak_va;
            m->size  = tracked_size;
            m->flags = eff_flags | HTP_BUF_LEAKED;
            if (mmap_hash_find_locked(ctx, (uint32_t) b->fd) >= 0) {
                m->fd = (uint32_t) -1;
            } else {
                m->fd = b->fd;
                mmap_hash_insert_locked(ctx, (uint32_t) b->fd, (uint32_t) slot_idx);
            }
            htp_mmap_stats_on_map(&ctx->mmap_stats, tracked_size);
            mmap_slot_unlock(ctx);
            FARF(ERROR, "mmap leaked fixed VA 0x%llx tracked for retry", (unsigned long long) leak_va);
            return false;
        }
        mmap_slot_clear_locked(m);
        htp_mmap_stats_on_fail(&ctx->mmap_stats);
        mmap_slot_unlock(ctx);
        FARF(HIGH, "mmap failed (will attempt defrag) : fd %u size %llu", b->fd, (unsigned long long) b->size);
        return false;
    }

    // Wait for any in-flight unmap on the same fd to settle before duplicate check
    int32_t dup = mmap_hash_find_locked(ctx, (uint32_t) b->fd);
    while (dup >= 0 && (ctx->mmap[dup].flags & HTP_BUF_RESERVED)) {
        mmap_slot_unlock(ctx);
        hex_pause();
        mmap_slot_lock(ctx);
        dup = mmap_hash_find_locked(ctx, (uint32_t) b->fd);
    }
    if (dup >= 0) {
        struct htp_mmap * dm = &ctx->mmap[dup];
        const bool compat = !(dm->flags & (HTP_BUF_LEAKED | HTP_BUF_RESERVED)) &&
                            dm->size == b->size && dm->flags == eff_flags;
        const uint64_t dup_base = dm->base;
        if (compat) {
            htp_vmem_evict_note_reuse(&dm->evict, ctx->mmap_access_seq);
            htp_mmap_stats_on_reuse(&ctx->mmap_stats);
        }
        mmap_slot_unlock(ctx);
        const int uerr = htp_munmap(va, b->size, eff_flags);
        mmap_slot_lock(ctx);
        if (uerr == 0) {
            mmap_slot_clear_locked(m);
        } else {
            m->base  = va;
            m->fd    = (uint32_t) -1;
            m->size  = b->size;
            m->flags = eff_flags | HTP_BUF_LEAKED;
            htp_mmap_stats_on_map(&ctx->mmap_stats, b->size);
        }
        mmap_slot_unlock(ctx);
        if (compat) {
            b->base = dup_base;
            htp_opbuf_stats_reuse(st);
            return true;
        }
        FARF(ERROR, "mmap_buf: fd %u raced with incompatible mapping", b->fd);
        return false;
    }

    m->base  = b->base = va;
    m->fd    = b->fd;
    m->size  = b->size;
    m->flags = eff_flags;
    htp_vmem_evict_meta_init(&m->evict, ctx->mmap_access_seq);
    mmap_hash_insert_locked(ctx, (uint32_t) b->fd, (uint32_t) slot_idx);
    htp_mmap_stats_on_map(&ctx->mmap_stats, b->size);
    const uint32_t live = ctx->mmap_stats.live;
    mmap_slot_unlock(ctx);

    htp_opbuf_stats_map(st, b->size);
    FARF(ALWAYS, "mmap : fd %u base 0x%llx size %llu flags 0x%x dsp_live_mmaps=%u",
         b->fd, (unsigned long long) va, (unsigned long long) b->size, eff_flags,
         (unsigned) live);
    return true;
}

static bool prep_op_bufs(struct htp_context *ctx, struct htp_buf_desc *bufs, uint32_t n_bufs, struct htp_opbuf_stats *st) {
    uint64_t m_reuse[HTP_MMAP_MASK_WORDS]; // mmap reuse mask (index from ctx->mmap array)
    htp_mmap_mask_clear(m_reuse);
    uint32_t b_reuse = 0; // buf reuse count

    uint64_t m_vmem  = 0; // mapped vmem
    uint64_t e_vmem  = 0; // extra  vmem

    htp_opbuf_stats_init(st, n_bufs, ctx->max_vmem);

    // See what we can reuse (single lock acquire over the fast hash-lookup pass)
    mmap_slot_lock(ctx);
    const uint64_t cur_seq = ++ctx->mmap_access_seq;
    for (uint32_t i = 0; i < n_bufs; i++) {
        struct htp_buf_desc * b = bufs + i;
        if (reuse_buf_locked(ctx, m_reuse, b, st, cur_seq)) {
            b_reuse++;
        } else if (!(b->flags & HTP_BUF_EXTENDED)) {
            e_vmem += b->size;
        }
    }
    mmap_slot_unlock(ctx);
    st->e_vmem = e_vmem;

    if (b_reuse == n_bufs) return true; // all bufs reuse existing mappings

    // See how much vmem we have mmaped right now
    mmap_slot_lock(ctx);
    for (uint32_t i = 0; i < HTP_MAX_MMAPS; i++) {
        if (!(ctx->mmap[i].flags & HTP_BUF_EXTENDED) && !(ctx->mmap[i].flags & HTP_BUF_RESERVED)) {
            m_vmem += ctx->mmap[i].size;
        }
    }
    mmap_slot_unlock(ctx);
    st->m_vmem = m_vmem;

    FARF(HIGH, "prep-bufs : pass1 mmap-vmem %zu extra-vmem %zu max-vmem %zu : n-bufs %u b-reuse %u",
            (size_t) m_vmem, (size_t) e_vmem, (size_t) ctx->max_vmem, n_bufs, b_reuse);

    if ((m_vmem + e_vmem) > ctx->max_vmem) {
        // Evict unused 32-bit mappings using 5-tier stale/probation/cyclic-MRU policy
        // (avoids Slot-0 LIFO ping-pong and Belady cyclic thrash on 40-layer passes).
        uint64_t m_skip[HTP_MMAP_MASK_WORDS];
        memcpy(m_skip, m_reuse, sizeof(m_skip));
        bool any_dropped = false;
        while ((m_vmem + e_vmem) > ctx->max_vmem) {
            mmap_slot_lock(ctx);
            const int32_t victim = pick_32bit_evict_victim_locked(ctx, m_skip, cur_seq);
            mmap_slot_unlock(ctx);
            if (victim < 0) {
                break;
            }
            htp_mmap_mask_set(m_skip, (uint32_t) victim);
            uint64_t dropped = 0;
            if (drop_32bit_mmap(ctx, (uint32_t) victim, st, &dropped)) {
                any_dropped = true;
                m_vmem = dropped <= m_vmem ? m_vmem - dropped : 0;
            }
        }
        if (any_dropped) {
            htp_mmap_stats_log(ctx, "vmem-drop");
        }
    }

    // Create missing mappings (pass 1)
    bool mmap_ok = true;
    for (uint32_t i=0; i < n_bufs; i++) {
        struct htp_buf_desc *b = bufs + i;
        if (!mmap_buf(ctx, b, st)) {
            mmap_ok = false;
            break;
        }
        FARF(HIGH, "prep-buf #%u : pass1 fd %u base 0x%llx size %llu flags 0x%x", i, b->fd, (unsigned long long) b->base, (unsigned long long) b->size, b->flags);
    }

    if (!mmap_ok) {
        // Attempt defragmentation: drop 32-bit mappings and remap (pass 2)
        mmap_slot_lock(ctx);
        htp_mmap_stats_on_defrag(&ctx->mmap_stats);
        mmap_slot_unlock(ctx);
        htp_mmap_stats_log(ctx, "defrag");
        htp_opbuf_stats_defrag(st);
        FARF(HIGH, "prep-bufs : dropping 32-bit mappings to defragment address space");
        for (uint32_t i = 0; i < HTP_MAX_MMAPS; i++) {
            drop_32bit_mmap(ctx, i, st, NULL);
        }

        for (uint32_t i=0; i < n_bufs; i++) {
            struct htp_buf_desc *b = bufs + i;
            if (!(b->flags & HTP_BUF_EXTENDED)) {
                if (!mmap_fd_present(ctx, b->fd)) {
                    b->base = 0;
                }
            }
            if (!mmap_buf(ctx, b, st)) {
                FARF(ERROR, "prep-bufs : mmap failed after defragmentation (fd %u size %llu)", b->fd, (unsigned long long) b->size);
                return false;
            }
            FARF(HIGH, "prep-buf #%u : pass2 fd %u base 0x%llx size %llu flags 0x%x", i, b->fd, (unsigned long long) b->base, (unsigned long long) b->size, b->flags);
        }
    }

    return true;
}

static void prep_tensor(struct htp_context *ctx, struct htp_buf_desc *bufs, struct htp_tensor *tens, uint32_t idx, struct htp_tensor *t) {
    uint64_t offset = t->data;
    uint32_t bi     = t->bi;

    t->data  = bufs[bi].base + offset;  // update data to the actual pointer

    FARF(HIGH, "prep-tensor #%u: bi %u offset %llu size %u data 0x%llx : %u:%u:%u:%u", idx, t->bi, (unsigned long long) offset, t->size, (unsigned long long) t->data,
        t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
}

static bool prep_tensors(struct htp_context *ctx, struct htp_buf_desc *bufs, uint32_t n_bufs, struct htp_tensor *tens, uint32_t n_tens) {
    for (uint32_t i = 0; i < n_tens; i++) {
        if (tens[i].bi >= n_bufs) {
            FARF(ERROR, "prep-tensor #%u: buffer index %u out of range (n_bufs=%u)", i, tens[i].bi, n_bufs);
            return false;
        }
        prep_tensor(ctx, bufs, tens, i, tens + i);
    }
    return true;
}

static void send_opbatch_error_rsp(
        dspqueue_t queue,
        uint64_t seq,
        uint32_t status,
        const struct htp_opbuf_stats * opbuf_stats,
        const struct dspqueue_buffer * dbuf) {
    struct htp_opbatch_rsp rsp;
    memset(&rsp, 0, sizeof(rsp));
    rsp.seq       = seq;
    rsp.status    = status;
    rsp.abi_magic = HTP_OPBATCH_ABI_MAGIC;
    if (opbuf_stats) {
        rsp.opbuf = *opbuf_stats;
    }

    struct dspqueue_buffer write_dbuf;
    uint32_t n_out_dbufs = 0;
    struct dspqueue_buffer * out_dbuf_ptr = NULL;
    if (dbuf) {
        write_dbuf = *dbuf;
        write_dbuf.flags = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
        n_out_dbufs = 1;
        out_dbuf_ptr = &write_dbuf;
    }

    const int err = dspqueue_write(queue, 0, n_out_dbufs, out_dbuf_ptr,
                                   sizeof(rsp), (const uint8_t *) &rsp, DSPQUEUE_TIMEOUT_NONE);
    if (err != 0) {
        FARF(ERROR, "send_opbatch_error_rsp: dspqueue_write failed: 0x%08x (seq=%llu status=%u)",
             (unsigned) err, (unsigned long long) seq, (unsigned) status);
    }
}

static void mdev_group_init(struct htp_context * ctx, const struct htp_opbatch_req * req) {
    memset(&ctx->mdev, 0, sizeof(ctx->mdev));
    ctx->mdev.fence_seq = (uint32_t)((req->seq & 0xfffff) << 12);
}

static int proc_op_req(struct htp_ops_context * octx, struct htp_buf_desc * bufs, uint32_t n_bufs,
                       struct htp_tensor * tens, uint32_t n_tens, uint32_t idx, struct htp_op_desc * op, uint32_t * diagnostics,
                       const struct htp_vtcm_pin_bank * pin_in, const struct htp_vtcm_pin_bank * pin_out) {
    memcpy(octx->op_params,     op->params, sizeof(octx->op_params));
    memcpy(octx->kernel_params, op->kernel_params, sizeof(octx->kernel_params));
    octx->int_hmx_count = 0;
    octx->int_hmx_flags = 0;
    octx->flags     = op->flags;
    octx->op        = op->opcode;
    octx->n_hvx     = octx->ctx->n_hvx;
    octx->n_hvx_div = octx->ctx->n_hvx_div;

    FARF(HIGH, "proc-op #%u: opcode %u flags 0x%x", idx, octx->op, octx->flags);

    // Prep input tensors (with optional inter-op VTCM-pinned incoming overrides)
    for (uint32_t i=0; i<HTP_OP_MAX_INPUTS; i++) {
        uint16_t src_idx = op->src[i];
        if (src_idx == 0xffff) {
            octx->src[i]     = NULL;
            continue;
        }

        const struct htp_tensor * src = tens + src_idx;
        if (pin_in) {
            for (uint32_t k = 0; k < pin_in->count; ++k) {
                if (pin_in->slots[k].src_slot == i && pin_in->slots[k].ti == src_idx) {
                    src = &pin_in->slots[k].tens;
                    break;
                }
            }
        }
        octx->src[i]     = src;

        FARF(HIGH, "prep-src #%u: data 0x%llx size %u : %u:%u:%u:%u", op->src[i], (unsigned long long) src->data, src->size,
            src->ne[0], src->ne[1], src->ne[2], src->ne[3]);
    }

    htp_dcache_flush_dirty_tensors(octx->ctx, octx->src, HTP_OP_MAX_INPUTS);

    // For HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED, apply any incoming VTCM pin override for
    // the implicit colocated act_up (recomputing octx->op_params[4..6]), and flush its DDR
    // range from L2 dcache whenever act_up stays in DDR.
    struct htp_tensor coloc_up_ddr;
    const enum htp_coloc_up_status up_status = htp_vtcm_pin_apply_coloc_up(
        op, tens, n_tens, octx->src[1], pin_in, octx->op_params, &coloc_up_ddr);
    if (up_status == HTP_COLOC_UP_INVALID) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (up_status == HTP_COLOC_UP_FLUSH) {
        const struct htp_tensor * coloc_up_ptr = &coloc_up_ddr;
        htp_dcache_flush_dirty_tensors(octx->ctx, &coloc_up_ptr, 1);
    }

    // Prep output tensors (with optional inter-op VTCM-pinned outgoing overrides)
    for (uint32_t i = 0; i < HTP_OP_MAX_OUTPUTS; i++) {
        uint16_t dst_idx = op->dst[i];
        if (dst_idx == 0xffff) {
            octx->dsts[i]    = NULL;
            continue;
        }
        const struct htp_tensor * dst = tens + dst_idx;
        if (pin_out) {
            for (uint32_t k = 0; k < pin_out->count; ++k) {
                if (pin_out->slots[k].dst_slot == i && pin_out->slots[k].ti == dst_idx) {
                    dst = &pin_out->slots[k].tens;
                    break;
                }
            }
        }
        octx->dsts[i]    = dst;

        FARF(HIGH, "prep-dst[%u] #%u: data 0x%llx size %u : %u:%u:%u:%u", i, dst_idx, (unsigned long long) dst->data, dst->size,
            dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]);
    }

    // Clean/invalidate any stale dirty cache lines overlapping dsts before
    // execute_op so a DMA-writing kernel cannot later be clobbered by a dirty
    // cache-line writeback from an earlier cached-writing op.
    // For narrow 2D SET_ROWS writes into a large buffer (e.g., 6-row decode
    // into a 4-64 MiB layer KV cache), scope dcache flush/mark to the written
    // row span so subsequent FLASH_ATTN_EXT does not trip FLUSH_ALL.
    struct htp_tensor set_rows_scoped_dst;
    int set_rows_scope = -1;
    if (octx->op == HTP_OP_SET_ROWS && octx->dsts[0] != NULL && octx->dsts[1] == NULL &&
        octx->src[0] != NULL && octx->src[1] != NULL &&
        octx->src[1]->data != 0 && (octx->src[1]->data >> 32) == 0) {
        set_rows_scope = htp_dcache_scope_set_rows_dst(
                octx->src[0], octx->src[1], (const void *) (uintptr_t) octx->src[1]->data,
                octx->dsts[0], &set_rows_scoped_dst);
    } else if (octx->op == HTP_OP_ROPE && octx->dsts[0] != NULL && octx->dsts[1] == NULL &&
               octx->src[0] != NULL) {
        const struct htp_rope_kernel_params * rkp = (const struct htp_rope_kernel_params *) octx->kernel_params;
        if ((rkp->fuse_flags & HTP_ROPE_FUSE_SET_ROWS) && rkp->row_idx_slot < HTP_OP_MAX_INPUTS) {
            const struct htp_tensor * src_idx = octx->src[rkp->row_idx_slot];
            if (src_idx != NULL && src_idx->data != 0 && (src_idx->data >> 32) == 0 &&
                octx->src[0]->ne[3] == 1 && octx->dsts[0]->ne[2] == 1 && octx->dsts[0]->ne[3] == 1 &&
                (uint64_t) octx->src[0]->ne[0] * (uint64_t) octx->src[0]->ne[1] == (uint64_t) octx->dsts[0]->ne[0]) {
                struct htp_tensor fake_src0_2d = *octx->src[0];
                fake_src0_2d.ne[0] = octx->dsts[0]->ne[0];
                fake_src0_2d.ne[1] = octx->src[0]->ne[2];
                fake_src0_2d.ne[2] = 1;
                fake_src0_2d.ne[3] = 1;
                set_rows_scope = htp_dcache_scope_set_rows_dst(
                        &fake_src0_2d, src_idx, (const void *) (uintptr_t) src_idx->data,
                        octx->dsts[0], &set_rows_scoped_dst);
            }
        }
    }
    if (set_rows_scope == 1) {
        const struct htp_tensor * scoped_ptr = &set_rows_scoped_dst;
        htp_dcache_flush_dirty_tensors(octx->ctx, &scoped_ptr, 1);
        htp_dcache_mark_dirty_tensors(octx->ctx, &scoped_ptr, 1);
    } else if (set_rows_scope < 0) {
        htp_dcache_flush_dirty_tensors(octx->ctx, octx->dsts, HTP_OP_MAX_OUTPUTS);
        htp_dcache_mark_dirty_tensors(octx->ctx, octx->dsts, HTP_OP_MAX_OUTPUTS);
    }

    htp_mdev_group_barrier(octx);

    int status = execute_op(octx);

    if (octx->flags & HTP_OPFLAGS_Q4_DSP_BOUNDARY) {
        // Reproduce completion/cache visibility of an op-batch boundary
        // without a host RPC round-trip. Default off, tagged DFlash only.
        static bool announced = false;
        if (!announced) {
            FARF(ALWAYS, "q4-dsp-boundary active");
            announced = true;
        }
        if (!(octx->flags & HTP_OPFLAGS_Q4_SKIP_HMX)) {
            if (octx->ctx->hmx_queue) hmx_queue_flush(octx->ctx->hmx_queue);
            *diagnostics |= HTP_PROF_Q4_BOUNDARY_HMX;
        }
        if (!(octx->flags & HTP_OPFLAGS_Q4_SKIP_CACHE)) {
            if (octx->flags & HTP_OPFLAGS_Q4_RANGE_CACHE) {
                htp_dcache_flush_dirty_ranges(octx->ctx);
                *diagnostics |= HTP_PROF_Q4_BOUNDARY_RANGE;
            } else {
                qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
                htp_dcache_reset(octx->ctx);
                *diagnostics |= HTP_PROF_Q4_BOUNDARY_CACHE;
            }
        }
        *diagnostics |= HTP_PROF_Q4_BOUNDARY_APPLIED;
    }

    htp_ops_context_set_status(octx, status);

    octx->src0_spad.src = NULL;
    octx->src1_spad.src = NULL;
    octx->dst_spad.src  = NULL;

    return octx->status;
}

static void process_opbatch(struct htp_context * ctx, const struct htp_opbatch_req * req, const struct dspqueue_buffer * dbuf, bool * workers_hot) {
    dspqueue_t queue = ctx->dsp_queue;
    int err;

    const uint32_t n_bufs = req->n_bufs;
    const uint32_t n_tens = req->n_tensors;
    const uint32_t n_ops  = req->n_ops;

    uint64_t req_size = 0;
    if (!htp_opbatch_mem_size_ok(dbuf->size, n_bufs, n_tens, n_ops, ctx->n_threads, req->n_traces, &req_size)) {
        FARF(ERROR, "invalid opbatch memory block size %u (req %llu)", dbuf->size, (unsigned long long) req_size);
        atomic_store_explicit(&ctx->dcache_clean_at_idle, false, memory_order_release);
        send_opbatch_error_rsp(queue, req->seq, HTP_STATUS_INVAL_PARAMS, NULL, dbuf);
        return;
    }

    const size_t b_size = (size_t) sizeof(struct htp_buf_desc)  * (size_t) n_bufs;
    const size_t t_size = (size_t) sizeof(struct htp_tensor)    * (size_t) n_tens;
    const size_t o_size = (size_t) sizeof(struct htp_op_desc)   * (size_t) n_ops;
    const size_t p_size = (size_t) sizeof(struct htp_prof_desc) * (size_t) n_ops;

    FARF(HIGH, "processing opbatch #%llu: n-bufs %u n-tensors %u n-ops %u n-traces %u : m-size %u b-size %zu t-size %zu o-size %zu", (unsigned long long) req->seq,
            n_bufs, n_tens, n_ops, req->n_traces, dbuf->size, b_size, t_size, o_size);

    // Setup descriptor pointers
    uint8_t * m_ptr = dbuf->ptr;
    struct htp_buf_desc* bufs = (struct htp_buf_desc*)  m_ptr; m_ptr += b_size;
    struct htp_tensor*   tens = (struct htp_tensor*)    m_ptr; m_ptr += t_size;
    struct htp_op_desc*   ops = (struct htp_op_desc*)   m_ptr; m_ptr += o_size;
    struct htp_prof_desc* pds = (struct htp_prof_desc*) m_ptr;

    const uint32_t prof_mode = htp_prof_sanitize_mode(ctx->profiler);

    struct profile_data batch_prof;
    memset(&batch_prof, 0, sizeof(batch_prof));
    profile_start(HTP_PROF_BASIC, &batch_prof);

    memset(ctx->trace, 0, sizeof(ctx->trace));
    if (prof_mode == HTP_PROF_TRACE) {
        struct htp_trace_desc * trace_events = (struct htp_trace_desc *) (m_ptr + p_size);
        for (uint32_t t = 0; t < ctx->n_threads; t++) {
            ctx->trace[t].events     = &trace_events[t * req->n_traces];
            ctx->trace[t].max_events = req->n_traces;
        }
    }

    // Clean cache at the start of the batch unless the previous batch ended with FLUSH_INVALIDATE_ALL
    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);
    if (!atomic_load_explicit(&ctx->dcache_clean_at_idle, memory_order_acquire)) {
        qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    }
    atomic_store_explicit(&ctx->dcache_clean_at_idle, false, memory_order_release);
    hex_l2fetch_block(ctx, ctx->footprint);
    htp_dcache_reset(ctx);
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);

    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_BUFF, 0);
    struct htp_opbuf_stats opbuf_stats;
    const bool bufs_ok = prep_op_bufs(ctx, bufs, n_bufs, &opbuf_stats);
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_BUFF, 0);
    if (!bufs_ok) {
        atomic_store_explicit(&ctx->dcache_clean_at_idle, false, memory_order_release);
        send_opbatch_error_rsp(queue, req->seq, HTP_STATUS_INTERNAL_ERR, &opbuf_stats, dbuf);
        return;
    }

    mmap_slot_lock(ctx);
    htp_mmap_stats_on_batch(&ctx->mmap_stats);
    const bool log_periodic = (ctx->mmap_stats.n_batches % HTP_MMAP_LOG_INTERVAL == 0);
    mmap_slot_unlock(ctx);
    if (log_periodic) {
        htp_mmap_stats_log(ctx, "periodic");
    }

    if (!prep_tensors(ctx, bufs, n_bufs, tens, n_tens)) {
        atomic_store_explicit(&ctx->dcache_clean_at_idle, false, memory_order_release);
        send_opbatch_error_rsp(queue, req->seq, HTP_STATUS_INVAL_PARAMS, &opbuf_stats, dbuf);
        return;
    }

    struct htp_ops_context *octx = &ctx->octx;
    htp_ops_context_reset(octx, ctx);

    mdev_group_init(ctx, req);

    // P1-I.1: Reset per-batch DMA64 hardware slack telemetry and apply pacing config.
    ctx->dma_pace_ap_cyc_per_kb = req->dma_pace_ap;
    ctx->dma_pace_flags         = req->dma_pace_flags;
    for (uint32_t t = 0; t < ctx->n_threads; ++t) {
        dma_ring_reset_stats(ctx->dma[t]->ring0);
        dma_ring_configure_pace(ctx->dma[t]->ring0, ctx->dma_pace_ap_cyc_per_kb, ctx->dma_pace_flags);
    }

    if (!*workers_hot) {
        work_queue_wakeup(ctx->hvx_queue);
        if (ctx->hmx_queue) {
            hmx_queue_wakeup(ctx->hmx_queue);
        }
        *workers_hot = true;
    }

    int      op_status     = HTP_STATUS_OK;
    uint32_t executed_ops  = 0;
    uint32_t miss_node_idx = 0;
    octx->status           = HTP_STATUS_OK;

    // Single-HTP inter-op VTCM transient pinning state (always restored before exit).
    const size_t orig_vtcm_size = ctx->vtcm_size;
    struct htp_vtcm_pin_bank pin_in;
    struct htp_vtcm_pin_bank pin_out;
    memset(&pin_in, 0, sizeof(pin_in));
    pin_in.low_offset  = orig_vtcm_size;
    pin_in.high_offset = orig_vtcm_size;

    for (uint32_t i = 0; i < n_ops; i++) {
        struct profile_data prof;

        if (ctx->mdev.count <= 1 && ctx->vtcm_base != NULL) {
            htp_vtcm_pin_plan_pair(ops, n_ops, i, tens, n_tens,
                                   (uintptr_t) ctx->vtcm_base, orig_vtcm_size, &pin_in, &pin_out);
            size_t eff_vtcm = orig_vtcm_size;
            if (pin_in.count > 0 && pin_in.low_offset < eff_vtcm) {
                eff_vtcm = pin_in.low_offset;
            }
            if (pin_out.count > 0 && pin_out.low_offset < eff_vtcm) {
                eff_vtcm = pin_out.low_offset;
            }
            ctx->vtcm_size = eff_vtcm;
        } else {
            pin_out.count       = 0;
            pin_out.total_bytes = 0;
            pin_out.low_offset  = orig_vtcm_size;
            pin_out.high_offset = orig_vtcm_size;
            ctx->vtcm_size      = orig_vtcm_size;
        }

        if (prof_mode != HTP_PROF_DISABLED) {
            memset(&prof, 0, sizeof(prof));
            profile_start(prof_mode, &prof);
        }

        if (i > 0 && octx->moe_down == HTP_MOE_DOWN_READY) {
            octx->moe_down = HTP_MOE_DOWN_CONSUME;
        } else if (ctx->mdev.count <= 1 && htp_moe_down_can_pack(ops, i, n_ops, tens, n_tens)) {
            octx->moe_down = HTP_MOE_DOWN_REQUEST;
        } else {
            octx->moe_down = HTP_MOE_DOWN_NONE;
        }
        uint32_t diagnostics = 0;
        op_status = proc_op_req(octx, bufs, n_bufs, tens, n_tens, i, &ops[i], &diagnostics,
                                pin_in.count > 0 ? &pin_in : NULL,
                                pin_out.count > 0 ? &pin_out : NULL);

        if (prof_mode != HTP_PROF_DISABLED) {
            profile_stop(prof_mode, &prof);
            uint32_t count = octx->int_hmx_count;
            if (octx->moe_down == HTP_MOE_DOWN_READY) {
                diagnostics |= HTP_PROF_MOE_F16_DOWN;
            }
            diagnostics |= octx->int_hmx_flags;
            diagnostics |= (count > HTP_PROF_INT_HMX_MAX ? HTP_PROF_INT_HMX_MAX : count) << HTP_PROF_INT_HMX_SHIFT;
        }

        htp_ops_context_set_status(octx, op_status);
        executed_ops = i + 1;

        if (op_status == HTP_STATUS_OK && ctx->mdev.count <= 1) {
            pin_in = pin_out;
        } else {
            pin_in.count       = 0;
            pin_in.total_bytes = 0;
            pin_in.low_offset  = orig_vtcm_size;
            pin_in.high_offset = orig_vtcm_size;
            ctx->vtcm_size     = orig_vtcm_size;
        }

        if (prof_mode != HTP_PROF_DISABLED) {
            htp_prof_write_desc(
                prof_mode, &pds[i],
                ops[i].opcode | diagnostics,
                (uint32_t) prof.usecs,
                (uint32_t) prof.cycles_start,
                (uint32_t) prof.cycles_stop,
                htp_prof_mode_has_pmu(prof_mode) ? prof.pmu_counters : NULL);
        }

        if (op_status == HTP_STATUS_MOE_MISS) {
            if (i > 0xFFFFu || (uint32_t) ops[i].params[1] > 0xFFFFu) {
                octx->status = HTP_STATUS_INVAL_PARAMS;
                break;
            }
            // Pack batch-local op index (hi 16) + host node index (lo 16) so host
            // can zero-repack resume directly from ops[i + 1 .. n_ops - 1].
            miss_node_idx = htp_moe_pack_miss_idx(i, (uint32_t) ops[i].params[1]);
            break;
        }
    }
    ctx->vtcm_size = orig_vtcm_size;
    if (prof_mode != HTP_PROF_DISABLED && executed_ops < n_ops) {
        memset(&pds[executed_ops], 0, (size_t) (n_ops - executed_ops) * sizeof(struct htp_prof_desc));
    }

    if (ctx->mdev.count > 1 || atomic_load(&ctx->vtcm_needs_release)) {
        if (ctx->hmx_queue) {
            hmx_queue_suspend(ctx->hmx_queue);
            hmx_queue_flush(ctx->hmx_queue);
        }
        work_queue_suspend(ctx->hvx_queue);
        *workers_hot = false;
    } else if (ctx->hmx_queue && !hmx_queue_empty(ctx->hmx_queue)) {
        hmx_queue_flush(ctx->hmx_queue);
    }

    // P1-I.1: Aggregate per-thread DMA64 slack telemetry into opbatch response.
    struct htp_dma_stats dma_stats;
    htp_dma_stats_zero(&dma_stats);
    {
        uint64_t sum_bytes       = 0;
        uint64_t sum_wait_cyc    = 0;
        uint32_t sum_pops        = 0;
        uint32_t sum_stalled     = 0;
        uint32_t max_pace_active = 0;
        for (uint32_t t = 0; t < ctx->n_threads; ++t) {
            const dma_ring * r = ctx->dma[t]->ring0;
            sum_bytes    += r->stat_bytes;
            sum_wait_cyc += r->stat_wait_cyc;
            sum_pops     += r->stat_pops;
            sum_stalled  += r->stat_stalled_pops;
            if (r->pace_active_cyc_per_kb > max_pace_active) {
                max_pace_active = r->pace_active_cyc_per_kb;
            }
        }
        const uint64_t batch_cyc = hex_get_cycles() - batch_prof.cycles_start;
        dma_stats.bytes_kb     = (uint32_t) (sum_bytes >> 10);
        dma_stats.wait_kcyc    = (uint32_t) (sum_wait_cyc >> 10);
        dma_stats.pops         = sum_pops;
        dma_stats.stalled_pops = sum_stalled;
        dma_stats.batch_kcyc   = (uint32_t) (batch_cyc >> 10);
        dma_stats.pace_applied = max_pace_active;
    }

    // Flush remaining dirty tensors at the end of the batch.
    // On single-HTP OK or HTP_STATUS_MOE_MISS, FLUSH_INVALIDATE_ALL above has
    // already emptied DSP DCACHE before the host runs on_miss() (matching normal
    // OK splits where host CPU MAP_CUSTOM1 updates expert slots/slot_ids/table_i16),
    // so keeping dcache_clean_at_idle=true avoids a redundant ~25 us second
    // FLUSH_INVALIDATE_ALL at the start of the resumed slice. Any error status or
    // multi-device session keeps dcache_clean_at_idle=false conservatively.
    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);
    qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    if (ctx->mdev.count <= 1 && (octx->status == HTP_STATUS_OK || octx->status == HTP_STATUS_MOE_MISS)) {
        atomic_store_explicit(&ctx->dcache_clean_at_idle, true, memory_order_release);
    } else {
        atomic_store_explicit(&ctx->dcache_clean_at_idle, false, memory_order_release);
    }
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);

    htp_mdev_group_barrier(octx);

    profile_stop(HTP_PROF_BASIC, &batch_prof);

    struct htp_opbatch_rsp rsp;
    memset(&rsp, 0, sizeof(rsp));
    rsp.seq           = req->seq;
    rsp.status        = octx->status;
    rsp.n_bufs        = n_bufs;
    rsp.n_tensors     = n_tens;
    rsp.n_ops         = n_ops;
    rsp.usecs         = batch_prof.usecs;
    rsp.cycles_start  = batch_prof.cycles_start;
    rsp.cycles_stop   = batch_prof.cycles_stop;
    rsp.abi_magic     = HTP_OPBATCH_ABI_MAGIC;
    rsp.miss_node_idx = (octx->status == HTP_STATUS_MOE_MISS) ? miss_node_idx : 0u;
    rsp.opbuf         = opbuf_stats;
    rsp.dma_stats     = dma_stats;

    if (prof_mode == HTP_PROF_TRACE) {
        for (uint32_t t = 0; t < ctx->n_threads; t++) {
            rsp.n_traces[t] = ctx->trace[t].count;
        }
    }

    struct dspqueue_buffer write_dbuf = *dbuf;
    // When profiler is disabled (or sanitized from an unknown mode), the host
    // reads zero bytes from dbuf in op_queue->pop(); skip redundant sender
    // flush and recipient invalidate.
    write_dbuf.flags = htp_prof_response_dbuf_flags(
        prof_mode,
        DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT);

    err = dspqueue_write(queue, 0, 1, &write_dbuf, sizeof(rsp), (const uint8_t *) &rsp, DSPQUEUE_TIMEOUT_NONE);
    if (err != 0) {
        FARF(ERROR, "dspqueue_write failed: 0x%08x", (unsigned) err);
    }
}

#define DSPQUEUE_READ_TIMEOUT_USEC 5000
#define DSPQUEUE_POLL_TIMEOUT_USEC 100
#define DSPQUEUE_POLL_COUNT        100
#if __HVX_ARCH__ >= 85
#define DSPQUEUE_HOT_SPIN_USEC     2500
#else
#define DSPQUEUE_HOT_SPIN_USEC     500
#endif
#define DSPQUEUE_PEEK_TIMEOUT_USEC 1000

static inline void process_ops_suspend_workers(struct htp_context * ctx, bool * workers_hot) {
    if (*workers_hot) {
        if (ctx->hmx_queue) {
            hmx_queue_suspend(ctx->hmx_queue);
            hmx_queue_flush(ctx->hmx_queue);
        }
        work_queue_suspend(ctx->hvx_queue);
        *workers_hot = false;
    }
}

static void process_ops(struct htp_context * ctx) {
    dspqueue_t queue = ctx->dsp_queue;
    int err;

    uint32_t poll_count  = DSPQUEUE_POLL_COUNT;
    bool     workers_hot = false;
    uint64_t idle_qt     = 0;

    if (!vtcm_acquire(ctx)) {
        // Drain queued requests with an explicit error response so Host sees a
        // recoverable VTCM error immediately instead of hitting the 30s watchdog.
        while (!atomic_load(&ctx->killed)) {
            struct htp_opbatch_req req;
            uint32_t r_size = sizeof(req);
            struct dspqueue_buffer dbuf;
            uint32_t n_dbufs = 1;
            uint32_t flags = 0;
            const int derr = dspqueue_read_noblock(queue, &flags, n_dbufs, &n_dbufs, &dbuf, r_size, &r_size, (uint8_t *) &req);
            if (derr != 0) {
                break;
            }
            const uint64_t seq = (r_size >= offsetof(struct htp_opbatch_req, seq) + sizeof(req.seq)) ? req.seq : 0;
            send_opbatch_error_rsp(queue, seq, HTP_STATUS_VTCM_TOO_SMALL, NULL, n_dbufs == 1 ? &dbuf : NULL);
        }
        return;
    }

    while (!atomic_load(&ctx->vtcm_needs_release) && !atomic_load(&ctx->killed)) {
        struct htp_opbatch_req req;
        uint32_t r_size = sizeof(req);

        struct dspqueue_buffer dbuf;
        uint32_t n_dbufs = 1;
        uint32_t flags   = 0;

        err = dspqueue_read_noblock(queue, &flags, n_dbufs, &n_dbufs, &dbuf, r_size, &r_size, (uint8_t *) &req);
        if (err == AEE_EWOULDBLOCK) {
            if (workers_hot) {
                const uint64_t now_qt = HAP_perf_get_qtimer_count();
                if (idle_qt == 0) {
                    idle_qt = now_qt;
                }
                if (HAP_perf_qtimer_count_to_us(now_qt - idle_qt) < DSPQUEUE_HOT_SPIN_USEC) {
                    hex_pause();
                    continue;
                }
                process_ops_suspend_workers(ctx, &workers_hot);
            }
            if (poll_count == 0) {
                break;
            }
            if (ctx->main_thread != 0) {
                uint32_t pflags = 0, pnbufs = 0, pmsglen = 0;
                const int perr = dspqueue_peek(queue, &pflags, &pnbufs, &pmsglen, DSPQUEUE_PEEK_TIMEOUT_USEC);
                if (perr == 0) {
                    continue;
                }
                if (perr != AEE_EWOULDBLOCK && perr != AEE_EEXPIRED) {
                    FARF(ERROR, "dspqueue_peek failed: 0x%08x", (unsigned) perr);
                    break;
                }
                const uint32_t step = DSPQUEUE_PEEK_TIMEOUT_USEC / DSPQUEUE_POLL_TIMEOUT_USEC;
                poll_count = (poll_count > step) ? (poll_count - step) : 0;
            } else {
                --poll_count;
                qurt_sleep(DSPQUEUE_POLL_TIMEOUT_USEC);
            }
            continue;
        }

        if (err != 0) {
            FARF(ERROR, "dspqueue_read_noblock failed: 0x%08x", (unsigned) err);
            break;
        }

        if (r_size < sizeof(req) || n_dbufs != 1) {
            FARF(ERROR, "invalid request : size %u n-dbufs %u", r_size, n_dbufs);
            const uint64_t seq = (r_size >= offsetof(struct htp_opbatch_req, seq) + sizeof(req.seq)) ? req.seq : 0;
            send_opbatch_error_rsp(queue, seq, HTP_STATUS_INVAL_PARAMS, NULL, n_dbufs == 1 ? &dbuf : NULL);
            continue;
        }

        // Reset poll count for valid requests
        poll_count = DSPQUEUE_POLL_COUNT;
        idle_qt    = 0;

        process_opbatch(ctx, &req, &dbuf, &workers_hot);
    }

    process_ops_suspend_workers(ctx, &workers_hot);
    vtcm_release(ctx);
}

static void htp_packet_callback(dspqueue_t queue, int error, void * context) {
    (void) queue;
    (void) error;
    struct htp_handle * h = (struct htp_handle *) context;
    if (h && h->ctx) {
        process_ops(h->ctx);
    }
}

static void htp_main_thread(void * context) {
    struct htp_context * ctx = (struct htp_context *) context;

    FARF(HIGH, "htp-main-thread: started");

    while (!atomic_load(&ctx->killed)) {
        uint32_t flags = 0;
        uint32_t num_buffers = 0;
        uint32_t message_length = 0;

        int err = dspqueue_peek(ctx->dsp_queue, &flags, &num_buffers, &message_length, 50000);
        if (err == 0) {
            process_ops(ctx);
        } else if (err == AEE_EWOULDBLOCK || err == AEE_EEXPIRED) {
            continue;
        } else {
            FARF(ERROR, "dspqueue_peek failed: 0x%08x", (unsigned) err);
            break;
        }
    }

    FARF(HIGH, "htp-main-thread: stopped");
}
