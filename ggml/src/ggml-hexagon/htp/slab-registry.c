// K=1 per-slot persistent slab registry (test-only; HAP random VA, no fixed VA).
#include "slab-registry.h"

#include <HAP_farf.h>
#include <HAP_mem.h>
#include <AEEStdErr.h>
#include <string.h>
#include "htp-mmap-stats.h"

static int htp_registry_map_random(int32_t fd, uint64_t size, uint32_t flags, uint64_t * out_base) {
#if __HVX_ARCH__ > 79
    HAP_mem_req_payload_t p;
    memset(&p, 0, sizeof(p));
    p.request_id = HAP_MEM_MAP;
    p.mmap.len   = size;
    p.mmap.prot  = HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ | HAP_PROT_WRITE;
    p.mmap.flags = flags;   // 0 = normal VA（小 slab），EXT 由调用方选择
    p.mmap.fd    = fd;
    p.mmap.addr  = 0;
    const int err = HAP_mem_request(&p);
    if (err != 0) return err;
    *out_base = p.mmap.dsp_va;
    return 0;
#else
    (void) fd;
    (void) size;
    (void) flags;
    (void) out_base;
    return AEE_EUNSUPPORTED;
#endif
}

static int htp_registry_unmap(uint64_t base, uint64_t size) {
#if __HVX_ARCH__ > 79
    HAP_mem_req_payload_t p;
    memset(&p, 0, sizeof(p));
    p.request_id = HAP_MEM_UNMAP;
    p.munmap.dsp_va = base;
    p.munmap.len    = size;
    return HAP_mem_request(&p);
#else
    (void) base;
    (void) size;
    return AEE_EUNSUPPORTED;
#endif
}

static inline void registry_slot_lock(struct htp_context * ctx) {
    while (__sync_lock_test_and_set(&ctx->mmap_slot_lock, 1)) { }
}
static inline void registry_slot_unlock(struct htp_context * ctx) {
    __sync_lock_release(&ctx->mmap_slot_lock);
}
static void registry_slot_clear(struct htp_context * ctx, uint32_t idx) {
    registry_slot_lock(ctx);
    ctx->mmap[idx].base  = 0;
    ctx->mmap[idx].fd    = -1;
    ctx->mmap[idx].flags = 0;
    ctx->mmap[idx].size  = 0;   // publish last
    registry_slot_unlock(ctx);
}

static int registry_mmap_reserve(struct htp_context * ctx) {
    if (!ctx) return -1;
    registry_slot_lock(ctx);
    for (uint32_t i = 0; i < HTP_MAX_MMAPS; ++i) {
        if (ctx->mmap[i].size == 0) {
            // 真占位：mmap_buf() 只挑 size==0 的槽，所以先把槽标成 reserved，
            // 再去做 HAP_MAP；这样并发的 queue mmap 不会把槽抢走。
            ctx->mmap[i].base  = 0;
            ctx->mmap[i].fd    = -2;
            ctx->mmap[i].size  = 1;
            ctx->mmap[i].flags = HTP_BUF_RESERVED;
            __sync_lock_release(&ctx->mmap_slot_lock);
            return (int) i;
        }
    }
    __sync_lock_release(&ctx->mmap_slot_lock);
    return -1;
}

static void registry_mmap_release_reservation(struct htp_context * ctx, int32_t idx) {
    if (!ctx || idx < 0 || (uint32_t) idx >= HTP_MAX_MMAPS) return;
    if (ctx->mmap[idx].flags != HTP_BUF_RESERVED) return;
    registry_slot_clear(ctx, (uint32_t) idx);
}

static int registry_mmap_commit(struct htp_context * ctx, int32_t idx, int32_t fd, uint64_t size, uint64_t base) {
    if (!ctx || idx < 0 || (uint32_t) idx >= HTP_MAX_MMAPS || size == 0) return -1;
    registry_slot_lock(ctx);
    if (ctx->mmap[idx].flags != HTP_BUF_RESERVED) {
        registry_slot_unlock(ctx);
        return -1;
    }
    ctx->mmap[idx].base  = base;
    ctx->mmap[idx].fd    = -1;   // R1：只按 base+size 管理
    ctx->mmap[idx].size  = size;
    ctx->mmap[idx].flags = HTP_BUF_EXTENDED;
    htp_mmap_stats_on_map(&ctx->mmap_stats, size);
    registry_slot_unlock(ctx);
    (void) fd;
    return (int) idx;
}

static void registry_mmap_untrack(struct htp_context * ctx, int32_t idx, uint64_t base, uint64_t size) {
    if (!ctx || idx < 0 || (uint32_t) idx >= HTP_MAX_MMAPS) return;
    registry_slot_lock(ctx);
    if (ctx->mmap[idx].base != base) {   // R1：槽已被复用/清掉则不再动
        registry_slot_unlock(ctx);
        return;
    }
    ctx->mmap[idx].base  = 0;
    ctx->mmap[idx].fd    = -1;
    ctx->mmap[idx].flags = 0;
    ctx->mmap[idx].size  = 0;
    if (size) htp_mmap_stats_on_unmap(&ctx->mmap_stats, size);
    registry_slot_unlock(ctx);
}

static struct htp_slab_registry * find_registry(struct htp_context * ctx, uint32_t id) {
    if (!ctx || id == 0) return NULL;
    for (int i = 0; i < 2; ++i) {
        if (ctx->registry[i].id == id) return &ctx->registry[i];
    }
    return NULL;
}

int htp_registry_create(struct htp_context * ctx, uint32_t max_entries, uint64_t epoch, uint32_t * out_id) {
    if (!ctx || !out_id) return AEE_EBADPARM;
    if (max_entries == 0 || max_entries > HTP_REGISTRY_MAX_ENTRIES) return AEE_EBADPARM;
    for (int i = 0; i < 2; ++i) {
        if (ctx->registry[i].id == 0) {
            memset(&ctx->registry[i], 0, sizeof(ctx->registry[i]));
            ctx->registry[i].id = ++ctx->registry_next_id;
            ctx->registry[i].max_entries = max_entries;
            ctx->registry[i].epoch = epoch;
            *out_id = ctx->registry[i].id;
            return 0;
        }
    }
    return AEE_EBADSTATE;
}

int htp_registry_register(struct htp_context * ctx, uint32_t id, int32_t family, int32_t slot,
                          int32_t fd, uint64_t size, uint32_t flags, uint64_t * out_base) {
    struct htp_slab_registry * r = find_registry(ctx, id);
    if (!r || family < 0 || slot < 0 || slot >= HTP_REGISTRY_MAX_ENTRIES || fd < 0 || size == 0 || !out_base) {
        return AEE_EBADPARM;
    }
    if (r->n_entries >= r->max_entries) return AEE_EBADSTATE;
    if (__atomic_load_n(&r->busy, __ATOMIC_ACQUIRE) != 0) return AEE_EBADSTATE;  // B2
    // 先 securing 一个 tracking 槽，再建 HAP 映射：否则表满时 map 已经成功、
    // 回滚 unmap 又失败，会留下一个 unregister/destroy/stop 都看不见的映射。
    const int reserved = registry_mmap_reserve(ctx);
    if (reserved < 0) return AEE_EBADSTATE;
    // N3：先 map 新 base 成功，再 unmap/替换旧项；失败保留旧项。
    uint64_t base = 0;
    const int err = htp_registry_map_random(fd, size, flags, &base);
    if (err != 0) {
        registry_mmap_release_reservation(ctx, reserved);
        return err;
    }
    // 槽已由本函数占用，commit 只写字段：失败即不可恢复，直接写入并视为成功。
    const int mslot = reserved;
    if (registry_mmap_commit(ctx, reserved, fd, size, base) < 0) {
        registry_slot_lock(ctx);
        ctx->mmap[reserved].base  = base;
        ctx->mmap[reserved].fd    = -1;
        ctx->mmap[reserved].size  = size;
        ctx->mmap[reserved].flags = HTP_BUF_EXTENDED;
        htp_mmap_stats_on_map(&ctx->mmap_stats, size);
        registry_slot_unlock(ctx);
    }
    for (uint32_t i = 0; i < r->n_entries; ++i) {
        if (r->entries[i].family == family && r->entries[i].slot == slot) {
            const int uerr = htp_registry_unmap(r->entries[i].base, r->entries[i].size);
            if (uerr != 0) {
                // 旧映射撤不掉：保留旧项（含 ctx->mmap[] tracking），撤销刚建立的
                // 新映射后返回失败。registry 映射 fd=-1，host 按 fd unmap 看不见它，
                // 一旦丢了 tracking 就再也无法回收。
                if (htp_registry_unmap(base, size) == 0) {
                    registry_mmap_untrack(ctx, mslot, base, size);
                } else {
                    FARF(ERROR, "registry: replace slot %d/%d: old unmap failed 0x%x and new "
                                "unmap failed; new mapping stays tracked in ctx->mmap[]", (int) family, (int) slot, uerr);
                }
                return uerr;
            }
            registry_mmap_untrack(ctx, r->entries[i].mmap_idx, r->entries[i].base, r->entries[i].size);
            r->entries[i].base = base; r->entries[i].size = size; r->entries[i].fd = fd;
            r->entries[i].mmap_idx = mslot;
            r->entries[i].epoch = (uint32_t) __atomic_add_fetch(&r->epoch, 1, __ATOMIC_ACQ_REL);
            r->entries[i].valid = 1;
            *out_base = base;
            return 0;
        }
    }
    struct htp_registry_entry * e = &r->entries[r->n_entries++];
    e->base = base; e->size = size; e->fd = fd;
    e->family = family; e->slot = slot;
    e->epoch = (uint32_t) __atomic_add_fetch(&r->epoch, 1, __ATOMIC_ACQ_REL);
    e->valid = 1; e->mmap_idx = mslot;
    *out_base = base;
    return 0;
}

int htp_registry_unregister(struct htp_context * ctx, uint32_t id, int32_t family, int32_t slot) {
    struct htp_slab_registry * r = find_registry(ctx, id);
    if (!r) return AEE_EBADPARM;
    for (uint32_t i = 0; i < r->n_entries; ++i) {
        if (r->entries[i].family == family && r->entries[i].slot == slot) {
            if (__atomic_load_n(&r->busy, __ATOMIC_ACQUIRE) != 0) return AEE_EBADSTATE;   // B2
            const int err = htp_registry_unmap(r->entries[i].base, r->entries[i].size);
            if (err != 0) {
                // 映射仍然存在：保留 entry 与 ctx->mmap[] tracking，调用方可以重试；
                // 先删就会丢掉唯一的回收线索（registry 映射对 host fd unmap 不可见）。
                FARF(ERROR, "registry: unregister %d/%d: HAP unmap failed 0x%x; keeping entry",
                     (int) family, (int) slot, err);
                return err;
            }
            registry_mmap_untrack(ctx, r->entries[i].mmap_idx, r->entries[i].base, r->entries[i].size);
            r->entries[i].valid = 0;
            r->entries[i] = r->entries[--r->n_entries];
            return 0;
        }
    }
    return AEE_ENOSUCHMAP;
}

int htp_registry_destroy(struct htp_context * ctx, uint32_t id) {
    struct htp_slab_registry * r = find_registry(ctx, id);
    if (!r) return AEE_EBADPARM;
    if (__atomic_load_n(&r->busy, __ATOMIC_ACQUIRE) != 0) return AEE_EBADSTATE;
    int     err_out = 0;
    uint32_t kept   = 0;
    for (uint32_t i = 0; i < r->n_entries; ++i) {
        const int err = htp_registry_unmap(r->entries[i].base, r->entries[i].size);
        if (err != 0) {
            // 保留未撤销的项（以及它们的 ctx->mmap[] tracking），下次 destroy 重试。
            FARF(ERROR, "registry: destroy: HAP unmap failed 0x%x for base 0x%llx; keeping entry",
                 err, (unsigned long long) r->entries[i].base);
            if (kept != i) {
                r->entries[kept] = r->entries[i];
            }
            ++kept;
            err_out = err;
            continue;
        }
        registry_mmap_untrack(ctx, r->entries[i].mmap_idx, r->entries[i].base, r->entries[i].size);
    }
    if (err_out != 0) {
        r->n_entries = kept;
        return err_out;
    }
    // All nominal entries are unmapped and untracked; clear their bookkeeping
    // BEFORE the orphan sweep so a failed orphan retry does not re-unmap stale VAs.
    memset(r->entries, 0, sizeof(r->entries));
    r->n_entries = 0;
    // Replace-failure orphans: a new registry mapping whose entry was never
    // installed lives only in ctx->mmap[] (fd=-1/EXTENDED). Destroy must retry
    // them too, otherwise freeing the backing after a "successful" destroy would
    // leave a live DSP mapping behind.
    for (uint32_t i = 0; i < HTP_MAX_MMAPS; ++i) {
        if (!ctx->mmap[i].size || ctx->mmap[i].fd != -1 ||
            !(ctx->mmap[i].flags & HTP_BUF_EXTENDED)) {
            continue;
        }
        bool referenced = false;
        for (int ri = 0; ri < 2 && !referenced; ++ri) {
            const struct htp_slab_registry * rr = &ctx->registry[ri];
            for (uint32_t e = 0; e < rr->n_entries; ++e) {
                if (rr->entries[e].valid && rr->entries[e].mmap_idx == i) { referenced = true; break; }
            }
        }
        if (referenced) continue;
        const int err = htp_registry_unmap(ctx->mmap[i].base, ctx->mmap[i].size);
        if (err != 0) {
            FARF(ERROR, "registry: destroy: orphan HAP unmap failed 0x%x base 0x%llx; keeping",
                 err, (unsigned long long) ctx->mmap[i].base);
            return err;
        }
        registry_mmap_untrack(ctx, (int32_t) i, ctx->mmap[i].base, ctx->mmap[i].size);
    }
    memset(r, 0, sizeof(*r));
    return 0;
}

int htp_registry_lookup(struct htp_context * ctx, uint32_t id, int32_t family, int32_t slot, uint64_t * out_base) {
    struct htp_slab_registry * r = find_registry(ctx, id);
    if (!r || !out_base) return AEE_EBADPARM;
    for (uint32_t i = 0; i < r->n_entries; ++i) {
        if (r->entries[i].valid && r->entries[i].family == family && r->entries[i].slot == slot) {
            *out_base = r->entries[i].base;
            return 0;
        }
    }
    return AEE_ENOSUCHMAP;
}

int htp_registry_begin_op(struct htp_context * ctx, uint32_t id, uint32_t * out_epoch) {
    struct htp_slab_registry * r = find_registry(ctx, id);
    if (!r || !out_epoch) return AEE_EBADPARM;
    __atomic_add_fetch(&r->busy, 1, __ATOMIC_ACQ_REL);
    *out_epoch = (uint32_t) __atomic_load_n(&r->epoch, __ATOMIC_ACQUIRE);
    return 0;
}

int htp_registry_end_op(struct htp_context * ctx, uint32_t id) {
    struct htp_slab_registry * r = find_registry(ctx, id);
    if (!r) return AEE_EBADPARM;
    uint32_t cur = __atomic_load_n(&r->busy, __ATOMIC_ACQUIRE);
    while (cur > 0 && !__atomic_compare_exchange_n(&r->busy, &cur, cur - 1, false,
                                                   __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {}
    return 0;
}

int htp_registry_fill_table(struct htp_context * ctx, uint32_t id, int32_t family, uint32_t n_slots,
                            struct htp_slab_addr_entry * table) {
    if (!ctx || !table || n_slots == 0 || n_slots > HTP_SLAB_TABLE_MAX) return AEE_EBADPARM;
    memset(table, 0, sizeof(table[0]) * HTP_SLAB_TABLE_MAX);
    for (uint32_t s = 0; s < n_slots; ++s) {
        uint64_t base = 0;
        const int err = htp_registry_lookup(ctx, id, family, (int32_t) s, &base);
        if (err != 0) {
            table[s].base = 0; table[s].local = 0; table[s].flags = 0;
            return err;
        }
        table[s].base = base; table[s].local = 0; table[s].flags = HTP_SLAB_ENTRY_VALID;
    }
    return 0;
}
