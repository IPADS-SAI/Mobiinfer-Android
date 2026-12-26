// M3：HAP 稳定 VA 探针的 DSP 实现（见 hap-va-probe.h）。
#include "hap-va-probe.h"
#include "slab-registry.h"

#include <HAP_farf.h>
#include <HAP_mem.h>
#include <AEEStdErr.h>

#include <string.h>
#include <qurt.h>

// Older CDSP firmware cannot resolve the extended HAP memory APIs.
#if __HVX_ARCH__ > 79

// 探针自带的 DMA queue：不借用 session 的 ctx->dma[*]（那属于 FastRPC 分发线程
// 之外的 worker 线程，跨线程使用会 EBADSTATE）。DMA_COPY 只在探针里用，串行。
// 注：dma_queue push 路径依赖 htp_trace_event()（不判空），且 dmlink/dmstart
// 只能在 DSP worker 线程执行，因此探针不使用 dma_queue，而是通过
// ctx->hvx_queue 在 worker 线程上构造 descriptor + dmstart（见 dma_probe_worker）。

struct dma_probe_task {
    uint64_t src;
    uint64_t dst;
    uint32_t len;
    uint32_t spins;
    int      status;
    uint32_t push_ok;
    uint64_t done_dst;
    struct htp_context * ctx;
    qurt_thread_t main_tid;
};

// DMA asm 只能在 DSP worker 线程执行（FastRPC 分发线程执行 dmstart 会异常，
// 返回 AEE_EBADSTATE）。这里把拷贝 post 到 ctx->hvx_queue，跳过主线程那次
// inline 调用，由真正的 worker 线程完成 descriptor DMA；run_async 自带 barrier 等待。
static void dma_probe_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) th;
    (void) n;
    struct dma_probe_task * t = (struct dma_probe_task *) data;
    if (qurt_thread_get_id() == t->main_tid) {
        return;   // 主（RPC）线程跳过，DMA 由 worker 线程执行
    }
    if (i != 0) {
        return;   // 只有 worker 0 执行 DMA（n=2 时 worker 1 只参与 barrier）
    }
    // 使用与生产 op 完全相同的 dma_queue 路径（worker 线程 + ctx->dma[0]），
    // 以便验证 extended VA 在真实 64-bit DMA 路径上的内容正确性。
    dma_queue_t q = t->ctx->dma[0];
    const dma_data dd = dma_make_data((dma_addr_t) t->dst, (dma_addr_t) t->src);
    t->push_ok = dma_queue_push(q, dd, t->len, t->len, t->len, 1) ? 1u : 0u;
    if (!t->push_ok) {
        t->status = AEE_EBADPARM;
        return;
    }
    const dma_data done = dma_queue_pop(q);   // 等待 descriptor 完成
    t->done_dst = (uint64_t) done.dst;
    t->status = (done.dst == (dma_addr_t) t->dst) ? 0 : AEE_EFAILED;
}

// 映射属性：与 htp_mmap() 一致（读写、默认 cache writeback）。
#define HTP_HAP_PROT (HAP_PROT_READ | HAP_PROT_WRITE)

static int hap_reserve_va(uint64_t len, uint32_t flags, uint32_t prot, uint64_t * out_va) {
    HAP_mem_req_payload_t payload;
    memset(&payload, 0, sizeof(payload));
    payload.request_id  = HAP_RESERVE_VA;
    payload.reserve.len = len;
    payload.reserve.prot = (int) (prot ? prot : HTP_HAP_PROT);
    payload.reserve.flags = (int) flags;
    const int err = HAP_mem_request(&payload);
    if (err != 0) {
        return err;
    }
    *out_va = payload.reserve.dsp_va;
    return 0;
}

static int hap_map_fixed(int fd, uint64_t len, uint64_t addr, uint32_t flags, uint32_t prot,
                         uint64_t dsp_pa, uint64_t * out_va) {
    HAP_mem_req_payload_t payload;
    memset(&payload, 0, sizeof(payload));
    payload.request_id  = HAP_MEM_MAP;
    payload.mmap.addr   = addr;   // 0 = 随机 VA；非 0 = 之前 reserve 的 VA
    payload.mmap.len    = len;
    payload.mmap.prot   = (int) (prot ? prot : HTP_HAP_PROT);
    payload.mmap.flags  = (int) flags;
    payload.mmap.fd     = fd;
    payload.mmap.dsp_pa = dsp_pa;
    const int err = HAP_mem_request(&payload);
    if (err != 0) {
        return err;
    }
    *out_va = payload.mmap.dsp_va;
    return 0;
}

static int hap_unmap_va(uint64_t va, uint64_t len) {
    HAP_mem_req_payload_t payload;
    memset(&payload, 0, sizeof(payload));
    payload.request_id    = HAP_MEM_UNMAP;
    payload.munmap.dsp_va = va;
    payload.munmap.len    = len;
    return HAP_mem_request(&payload);
}

static int hap_unreserve_va(uint64_t va, uint64_t len) {
    HAP_mem_req_payload_t payload;
    memset(&payload, 0, sizeof(payload));
    payload.request_id       = HAP_UNRESERVE_VA;
    payload.unreserve.dsp_va = va;
    payload.unreserve.len    = len;
    return HAP_mem_request(&payload);
}

static int hap_get_fd_info(int fd, uint64_t * pa, uint64_t * va, uint64_t * len,
                           uint32_t * flags, uint32_t * sid) {
    HAP_mem_req_payload_t payload;
    memset(&payload, 0, sizeof(payload));
    payload.request_id = HAP_GET_FD_INFO;
    payload.getfd.fd   = fd;
    const int err = HAP_mem_request(&payload);
    if (err != 0) {
        return err;
    }
    if (pa)    *pa    = payload.getfd.pa;
    if (va)    *va    = payload.getfd.va;
    if (len)   *len   = payload.getfd.len;
    if (flags) *flags = (uint32_t) payload.getfd.flags;
    if (sid)   *sid   = payload.getfd.sid;
    return 0;
}

static int hap_config_retention(uint64_t min_retain, uint64_t max_retain) {
#ifdef HTP_HAS_HAP_HEAP_RETENTION
    HAP_mem_req_payload_t payload;
    memset(&payload, 0, sizeof(payload));
    payload.request_id = HAP_CONFIG_HEAP_RETENTION;
    payload.heap_retention_config.min_retain_size = min_retain;
    payload.heap_retention_config.max_retain_size = max_retain;
    return HAP_mem_request(&payload);
#else
    (void) min_retain;
    (void) max_retain;
    return AEE_EUNSUPPORTED;
#endif
}

// 每 4 KB 页写/验两个 32-bit 图案：page_index 与 ~page_index，加 seed。
// 只验证“映射仍然指向原来的页并且可读写”，不遍历整块（8 MiB 全量也能做，
// 但 100 轮 × 3 buffer 会明显拖长，页级采样足以发现 remap/串页）。
static uint64_t hap_pattern(uint64_t va, uint64_t len, uint32_t seed, uint32_t write) {
    const uint64_t page = 4096;
    const uint64_t n_pages = len / page;
    volatile uint32_t * base = (volatile uint32_t *) (uintptr_t) va;
    uint64_t bad = 0;
    for (uint64_t i = 0; i < n_pages; ++i) {
        volatile uint32_t * p0 = base + (i * page) / 4;
        volatile uint32_t * p1 = p0 + 1;
        const uint32_t v0 = seed ^ (uint32_t) i;
        const uint32_t v1 = ~v0;
        if (write) {
            *p0 = v0;
            *p1 = v1;
        } else {
            if (*p0 != v0 || *p1 != v1) {
                ++bad;
            }
        }
    }
    return bad;
}

int htp_hap_probe_exec(struct htp_hap_cmd * cmd, struct htp_context * ctx) {
    if (!cmd) {
        return AEE_EBADPARM;
    }

    switch (cmd->op) {
        case HTP_HAP_OP_RESERVE: {
            uint64_t va = 0;
            cmd->status = hap_reserve_va(cmd->len, cmd->flags, cmd->aux0, &va);
            cmd->out_va = va;
            break;
        }
        case HTP_HAP_OP_MAP: {
            uint64_t va = 0;
            cmd->status = hap_map_fixed(cmd->fd, cmd->len, cmd->addr, cmd->flags, cmd->aux0, cmd->out_pa, &va);
            cmd->out_va = va;
            break;
        }
        case HTP_HAP_OP_UNMAP:
            cmd->status = hap_unmap_va(cmd->addr, cmd->len);
            break;
        case HTP_HAP_OP_UNRESERVE:
            cmd->status = hap_unreserve_va(cmd->addr, cmd->len);
            break;
        // K=1 registry（test-only）：op 40 create / 41 register / 42 unregister /
        // 43 destroy / 44 stats。addr=id，fd=fd，len=size，aux0=family，aux1=slot。
        case 40: {
            uint32_t id = 0;
            cmd->status = htp_registry_create(ctx, (uint32_t) (cmd->len ? cmd->len : HTP_REGISTRY_MAX_ENTRIES),
                                              cmd->addr, &id);
            cmd->out_va = id;
            break;
        }
        case 41: {
            uint64_t base = 0;
            cmd->status = htp_registry_register(ctx, (uint32_t) cmd->addr, (int32_t) cmd->aux0,
                                                (int32_t) cmd->aux1, cmd->fd, cmd->len, cmd->flags, &base);
            cmd->out_va = base;
            break;
        }
        case 42:
            cmd->status = htp_registry_unregister(ctx, (uint32_t) cmd->addr,
                                                  (int32_t) cmd->aux0, (int32_t) cmd->aux1);
            break;
        case 43:
            cmd->status = htp_registry_destroy(ctx, (uint32_t) cmd->addr);
            break;
        // 45: extended-map telemetry from the queue's map table.
        case 45: {
            uint32_t n = 0;
            uint64_t bytes = 0, first = 0;
            for (uint32_t i = 0; i < HTP_MAX_MMAPS; ++i) {
                if (ctx->mmap[i].size && (ctx->mmap[i].flags & HTP_BUF_EXTENDED)) {
                    if (n == 0) first = ctx->mmap[i].base;
                    ++n; bytes += ctx->mmap[i].size;
                }
            }
            cmd->status = 0;
            cmd->out_va = n;
            cmd->out_len = bytes;
            cmd->out_pa = first;
            break;
        }
        case 44: {
            uint32_t id = (uint32_t) cmd->addr;
            uint32_t n = 0;
            uint64_t bytes = 0, first = 0;
            for (int i = 0; i < 2; ++i) {
                if (ctx->registry[i].id == id) {
                    n = ctx->registry[i].n_entries;
                    first = n ? ctx->registry[i].entries[0].base : 0;
                    for (uint32_t k = 0; k < n; ++k) bytes += ctx->registry[i].entries[k].size;
                    break;
                }
            }
            cmd->status = (id == 0 || n == 0) ? AEE_ENOSUCHMAP : 0;
            cmd->out_va = n;
            cmd->out_len = bytes;
            cmd->out_pa = first;
            break;
        }
        case HTP_HAP_OP_FD_INFO: {
            uint64_t pa = 0, va = 0, len = 0;
            uint32_t flags = 0, sid = 0;
            cmd->status = hap_get_fd_info(cmd->fd, &pa, &va, &len, &flags, &sid);
            cmd->out_pa   = pa;
            cmd->out_va   = va;
            cmd->out_len  = len;
            cmd->aux0     = flags;
            cmd->aux1     = sid;
            break;
        }
        case HTP_HAP_OP_RETENTION:
            cmd->status = hap_config_retention(cmd->len, cmd->addr);
            break;
        case HTP_HAP_OP_HEAP_STATS: {
            struct HAP_mem_stats st;
            memset(&st, 0, sizeof(st));
            const int err = HAP_mem_get_stats(&st);
            cmd->status = err;
            cmd->heap_bytes_free = st.bytes_free;
            cmd->heap_bytes_used = st.bytes_used;
            cmd->heap_seg_free   = st.seg_free;
            cmd->heap_seg_used   = st.seg_used;
            break;
        }
        case HTP_HAP_OP_MAP_PA: {
            uint64_t va = 0;
            cmd->status = hap_map_fixed(cmd->fd, cmd->len, cmd->addr, cmd->flags, cmd->aux0, cmd->out_pa, &va);
            cmd->out_va = va;
            break;
        }
        case HTP_HAP_OP_APPS_ALLOC: {
            int fd = -1;
            uint64_t dsp_va = 0;
            const int err = HAP_apps_mem_request((size_t) cmd->len, cmd->flags, &fd, &dsp_va);
            cmd->status = err;
            cmd->fd     = fd;
            cmd->out_va = dsp_va;
            break;
        }
        case HTP_HAP_OP_APPS_RELEASE:
            cmd->status = HAP_apps_mem_release(cmd->fd);
            break;
        case HTP_HAP_OP_DMA_COPY: {
            // 64-bit DMA 拷贝：src = cmd->addr，dst = cmd->out_va（in/out 复用：
            // 调用方把 dst VA 放 out_va，完成后 out_va 原样保留）。
            // 走 dma_queue 的 contiguous/2D 路径（v81 __HVX_ARCH__>79 用
            // dst_upper/src_upper 承载 >4GiB 地址；1D 路径只有 32-bit）。
            if (cmd->len == 0 || cmd->len > 0x00FFFFFFu) {
                cmd->status = AEE_EBADPARM;
                break;
            }
            if (!ctx || !ctx->hvx_queue) {
                cmd->status = AEE_EBADPARM;
                break;
            }
            struct dma_probe_task task = {
                .src = cmd->addr, .dst = cmd->out_va, .len = (uint32_t) cmd->len,
                .spins = 0, .status = AEE_EFAILED, .ctx = ctx, .main_tid = qurt_thread_get_id(),
            };
            work_queue_wakeup(ctx->hvx_queue);   // 生产 op 同样先唤醒 worker 池
            const bool queued = work_queue_run(ctx->hvx_queue, dma_probe_worker, &task, 2);
            work_queue_suspend(ctx->hvx_queue);
            if (!queued) {
                task.status = AEE_EBADSTATE;   // work_queue 满/参数错
            }
            cmd->status = task.status;
            cmd->aux0   = task.spins;
            cmd->aux1   = task.push_ok;
            cmd->out_pa = task.done_dst;
            break;
        }
        case HTP_HAP_OP_DMA_ASM: {
            // 探测：dmpoll asm 是否可在当前（FastRPC 分发）线程执行。
            const unsigned r = dmpoll();
            cmd->status = 0;
            cmd->aux0   = r;
            break;
        }
        case HTP_HAP_OP_DMA_DIRECT: {
            if (cmd->len == 0 || cmd->len > 0x00FFFFFFu) {
                cmd->status = AEE_EBADPARM;
                break;
            }
            if (!ctx || !ctx->hvx_queue) {
                cmd->status = AEE_EBADPARM;
                break;
            }
            struct dma_probe_task task = {
                .src = cmd->addr, .dst = cmd->out_va, .len = (uint32_t) cmd->len,
                .spins = 0, .status = AEE_EFAILED, .ctx = ctx, .main_tid = qurt_thread_get_id(),
            };
            work_queue_wakeup(ctx->hvx_queue);   // 生产 op 同样先唤醒 worker 池
            const bool queued = work_queue_run(ctx->hvx_queue, dma_probe_worker, &task, 2);
            work_queue_suspend(ctx->hvx_queue);
            if (!queued) {
                task.status = AEE_EBADSTATE;   // work_queue 满/参数错
            }
            cmd->status = task.status;
            cmd->aux0   = task.spins;
            cmd->aux1   = task.push_ok;
            cmd->out_pa = task.done_dst;
            break;
        }
        case HTP_HAP_OP_MMAP_EXT: {
            // 统计 session mmap 表中带 HTP_BUF_EXTENDED 的项及其 DSP VA（生产
            // weight buffer 走 extended mapping），用于证明 cpy/matmul 的内容
            // 路径确实经过 >4GiB DSP VA。
            if (!ctx) {
                cmd->status = AEE_EBADPARM;
                break;
            }
            uint32_t n_total = 0, n_ext = 0;
            uint64_t va_min = 0, va_max = 0, bytes_ext = 0;
            for (int i = 0; i < HTP_MAX_MMAPS; ++i) {
                const struct htp_mmap * m = &ctx->mmap[i];
                if (m->size == 0 || m->base == 0) {
                    continue;
                }
                ++n_total;
                if (m->flags & HTP_BUF_EXTENDED) {
                    ++n_ext;
                    bytes_ext += m->size;
                    if (va_min == 0 || m->base < va_min) va_min = m->base;
                    if (m->base > va_max) va_max = m->base;
                }
            }
            cmd->status  = 0;
            cmd->aux0    = n_ext;
            cmd->aux1    = n_total;
            cmd->out_va  = va_min;
            cmd->out_pa  = va_max;
            cmd->out_len = bytes_ext;
            break;
        }
        case HTP_HAP_OP_MMAP_TABLE: {
            // 512/1024 表容量实验：直接读 ctx->mmap_stats（与 htp_iface.mmap_stats
            // 同源），供 test-htp-many-mmaps 证明 DSP 实际占用与表容量。
            if (!ctx) {
                cmd->status = AEE_EBADPARM;
                break;
            }
            const struct htp_mmap_stats * st = &ctx->mmap_stats;
            cmd->status = 0;
            cmd->aux0   = st->live;
            cmd->aux1   = st->peak;
            cmd->out_va = st->table_size;
            cmd->out_pa = st->live_bytes;
            cmd->out_len = st->peak_bytes;
            cmd->out_bad = ctx->max_vmem;
            break;
        }
        case HTP_HAP_OP_MMAP_LIFECYCLE: {
            if (!ctx) {
                cmd->status = AEE_EBADPARM;
                break;
            }
            const struct htp_mmap_stats * st = &ctx->mmap_stats;
            cmd->status = 0;
            cmd->out_va = st->n_mmap;
            cmd->out_pa = st->n_munmap;
            cmd->out_len = st->n_reuse;
            cmd->out_bad = st->n_defrag;
            cmd->heap_bytes_free = st->n_drop;
            cmd->heap_bytes_used = st->n_full;
            cmd->heap_seg_free   = st->n_fail;
            cmd->heap_seg_used   = st->n_batches;
            break;
        }
        case HTP_HAP_OP_MMAP_LATENCY: {
            if (!ctx) {
                cmd->status = AEE_EBADPARM;
                break;
            }
            const struct htp_mmap_stats * st = &ctx->mmap_stats;
            cmd->status = 0;
            cmd->out_va = st->map_us;
            cmd->out_pa = st->unmap_us;
            cmd->out_len = st->n_mmap;
            cmd->out_bad = st->n_munmap;
            break;
        }
        case HTP_HAP_OP_PATTERN:
            cmd->out_bad = hap_pattern(cmd->addr, cmd->len, cmd->seed, cmd->write);
            break;
        case HTP_HAP_OP_LEGACY_MMAP: {
            // HAP_mmap2 的 addr 参数在文档里标注“fixed address not supported”；
            // 这里用固定地址调用一次，验证它是否被忽略/返回随机 VA/失败。
            void * va = HAP_mmap2((void *) (uintptr_t) cmd->addr, (size_t) cmd->len,
                                  HTP_HAP_PROT, 0, cmd->fd, 0);
            if (va == NULL || va == (void *) -1) {
                cmd->status = AEE_EFAILED;
                cmd->out_va = 0;
            } else {
                cmd->status = 0;
                cmd->out_va = (uint64_t) (uintptr_t) va;
            }
            break;
        }
        default:
            return AEE_EBADPARM;
    }

    FARF(HIGH, "hap-probe: op %u status %d out_va 0x%llx out_bad %llu\n",
         (unsigned) cmd->op, (int) cmd->status,
         (unsigned long long) cmd->out_va, (unsigned long long) cmd->out_bad);
    return 0;
}

#else

int htp_hap_probe_exec(struct htp_hap_cmd * cmd, struct htp_context * ctx) {
    (void) ctx;
    if (!cmd) return AEE_EBADPARM;
    cmd->status = AEE_EUNSUPPORTED;
    return AEE_EUNSUPPORTED;
}

#endif
