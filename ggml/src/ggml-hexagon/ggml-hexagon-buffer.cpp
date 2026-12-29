// Hexagon backend buffers, RPCMEM lifetime, buffer-type vtables, and slab/elastic tracking.

#include "ggml-hexagon-internal.h"
#include "ggml-hexagon-rpcmem-quarantine.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

// ---- Process-wide permanent rpcmem quarantine ledger ----
static ggml_hexagon_rpcmem_quarantine_ledger g_rpcmem_quarantine_ledger;

ggml_hexagon_rpcmem_quarantine_ledger & ggml_hexagon_rpcmem_quarantine_global() noexcept {
    return g_rpcmem_quarantine_ledger;
}

uint64_t ggml_hexagon_get_quarantined_rpcmem_bytes(void) {
    return g_rpcmem_quarantine_ledger.bytes();
}

uint64_t ggml_hexagon_get_quarantined_rpcmem_count(void) {
    return g_rpcmem_quarantine_ledger.count();
}

bool ggml_hexagon_has_unrecoverable_quarantine(void) {
    return g_rpcmem_quarantine_ledger.has_unrecoverable();
}

void ggml_hexagon_retire_quiescent_fatal_sessions(void) {
    try {
        std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
        ggml_backend_hexagon_device_context::reset_all_fatal_sessions_locked();
    } catch (...) {
        // C-ABI boundary: never allow exceptions to escape.
    }
}

// ---- M1/M2 slab binding side table ----
std::mutex                                                      g_hexagon_slab_meta_mutex;
std::unordered_map<const ggml_tensor *, ggml_hexagon_slab_meta> g_hexagon_slab_meta;
std::atomic<uint64_t>                                           g_hexagon_slab_binding_gen{0};
// Bumped whenever a Hexagon shared buffer is freed, uncloned, or has its
// elastic DSP VA mapping altered, so cached compiled opbatches never retain a
// stale fd/base/fixed_va descriptor.
std::atomic<uint64_t>                                           g_hexagon_buffer_gen{0};

bool ggml_hexagon_slab_meta_get(const ggml_tensor * t, ggml_hexagon_slab_meta * out) {
    if (!t || !out) return false;
    std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
    auto it = g_hexagon_slab_meta.find(t);
    if (it == g_hexagon_slab_meta.end()) return false;
    if (t->buffer != it->second.bind_buffer) {
        const void * stale_bind = it->second.bind_buffer;
        g_hexagon_slab_meta.erase(it);
        g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
        HEX_VERBOSE("ggml-hex: slab-bind dropped stale side-table entry %s (buffer %p != bind %p)\n",
                    t->name, (void *) t->buffer, (void *) (uintptr_t) stale_bind);
        return false;
    }
    *out = it->second;
    return true;
}

void ggml_hexagon_slab_meta_purge_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer) return;
    size_t n_dropped = 0;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        for (auto it = g_hexagon_slab_meta.begin(); it != g_hexagon_slab_meta.end(); ) {
            const ggml_hexagon_slab_meta & meta = it->second;
            bool match = (meta.bind_buffer == buffer);
            if (!match) {
                for (const void * b : meta.member_buffers) {
                    if (b == buffer) { match = true; break; }
                }
            }
            if (match) {
                it = g_hexagon_slab_meta.erase(it);
                ++n_dropped;
            } else {
                ++it;
            }
        }
    }
    if (n_dropped > 0) {
        g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
        HEX_VERBOSE("ggml-hex: slab side table purged %zu binding(s) on buffer free %p\n",
                    n_dropped, (void *) buffer);
    }
}

// ---- elastic extended/fixed map tracker (fail-closed) ----
static std::mutex g_elastic_maps_mutex;
static std::unordered_map<int, ggml_hexagon_elastic_map> g_elastic_maps;

void elastic_map_note_alloc(ggml_backend_buffer_t buffer, int fd, uint64_t size, uint64_t va) noexcept {
    try {
        if (!buffer || fd < 0) return;
        std::lock_guard<std::mutex> lock(g_elastic_maps_mutex);
        auto it = g_elastic_maps.find(fd);
        if (it != g_elastic_maps.end()) return;
        ggml_hexagon_elastic_map & m = g_elastic_maps[fd];
        m.buffer = buffer;
        m.va     = va;
        m.size   = size;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: elastic map tracker insert failed (fd %d); unmap will fail closed\n", fd);
    }
}

bool elastic_map_confirm(int fd, ggml_backend_buffer_t buffer, uint64_t va, uint64_t size, bool direct_hap) {
    std::lock_guard<std::mutex> lock(g_elastic_maps_mutex);
    auto it = g_elastic_maps.find(fd);
    if (it == g_elastic_maps.end()) return false;
    if (it->second.buffer != buffer) return false;
    it->second.va            = va;
    it->second.size          = size;
    it->second.dsp_confirmed = true;
    if (!direct_hap && it->second.direct_hap) {
        HEX_VERBOSE("ggml-hex: map tracker fd=%d keeps direct-HAP authority (skel confirm ignored)\n", fd);
    } else {
        it->second.direct_hap = direct_hap;
    }
    g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
    return true;
}

bool elastic_map_set_va(int fd, ggml_backend_buffer_t buffer, uint64_t va, uint64_t size) {
    std::lock_guard<std::mutex> lock(g_elastic_maps_mutex);
    auto it = g_elastic_maps.find(fd);
    if (it == g_elastic_maps.end()) return false;
    if (it->second.buffer != buffer) return false;
    it->second.va   = va;
    it->second.size = size;
    g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
    return true;
}

bool elastic_map_lookup(int fd, ggml_backend_buffer_t buffer, ggml_hexagon_elastic_map * out) {
    std::lock_guard<std::mutex> lock(g_elastic_maps_mutex);
    auto it = g_elastic_maps.find(fd);
    if (it == g_elastic_maps.end()) return false;
    if (buffer && it->second.buffer != buffer) return false;
    *out = it->second;
    return true;
}

bool elastic_map_has(int fd, ggml_backend_buffer_t buffer) {
    ggml_hexagon_elastic_map rec{};
    return elastic_map_lookup(fd, buffer, &rec);
}

void elastic_map_erase(int fd) {
    std::lock_guard<std::mutex> lock(g_elastic_maps_mutex);
    if (g_elastic_maps.erase(fd) > 0) {
        g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
    }
}

void elastic_map_purge_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer) return;
    bool erased = false;
    std::lock_guard<std::mutex> lock(g_elastic_maps_mutex);
    for (auto it = g_elastic_maps.begin(); it != g_elastic_maps.end(); ) {
        if (it->second.buffer == buffer) {
            if (it->second.dsp_confirmed) {
                GGML_LOG_ERROR("ggml-hex: buffer freed with tracked DSP mapping fd=%d va=0x%llx size=%llu "
                        "(direct_hap=%d) still recorded; unmap was not confirmed\n",
                        it->first, (unsigned long long) it->second.va,
                        (unsigned long long) it->second.size, (int) it->second.direct_hap);
            }
            it = g_elastic_maps.erase(it);
            erased = true;
        } else {
            ++it;
        }
    }
    if (erased) {
        g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
    }
}

std::atomic<int32_t>  g_hexagon_nx_fuse_enabled{1};
std::atomic<uint64_t> g_hexagon_mmid_nx_fusions{0};
std::atomic<uint64_t> g_hexagon_mmid_slab_nx_fusions{0};

bool ggml_hexagon_slab_nx_fuse_enabled() {
    return g_hexagon_nx_fuse_enabled.load(std::memory_order_relaxed) != 0;
}

void ggml_hexagon_slab_note_nx_fusion(bool slab) {
    g_hexagon_mmid_nx_fusions.fetch_add(1, std::memory_order_relaxed);
    if (slab) {
        g_hexagon_mmid_slab_nx_fusions.fetch_add(1, std::memory_order_relaxed);
    }
}

// Pre-allocation compact marker. A tensor's `extra` field is shared with other
// backends, so an unallocated tensor must not be classified by arbitrary bits
// there. The mark API stores a unique token instead; buffer_init_tensor()
// consumes it and converts it into real HTP_TENSOR_* flags.
static std::mutex g_pending_compact_mutex;
static std::unordered_map<const struct ggml_tensor *, uintptr_t> g_pending_compact;
static std::atomic<size_t> g_pending_compact_count{0};
static std::atomic<uintptr_t> g_pending_compact_next{0};

static uintptr_t ggml_hexagon_pending_compact_token() {
    constexpr uintptr_t high_bit = (uintptr_t) 1 << (sizeof(uintptr_t) * 8 - 1);
    uintptr_t token = 0;
    do {
        token = g_pending_compact_next.fetch_add(1, std::memory_order_relaxed) + 1;
    } while (token == 0);
    return high_bit | token;
}

bool ggml_hexagon_tensor_is_pending_compact(const struct ggml_tensor * t) {
    if (!t || g_pending_compact_count.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_pending_compact_mutex);
    const auto it = g_pending_compact.find(t);
    return it != g_pending_compact.end() && it->second != 0 && (uintptr_t) t->extra == it->second;
}

void ggml_hexagon_tensor_mark_pending_compact(struct ggml_tensor * t) {
    const uintptr_t token = ggml_hexagon_pending_compact_token();
    {
        std::lock_guard<std::mutex> lock(g_pending_compact_mutex);
        const auto inserted = g_pending_compact.emplace(t, token).second;
        if (inserted) {
            g_pending_compact_count.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_pending_compact[t] = token;
        }
        t->extra = (void *) token;
    }
}

void ggml_hexagon_tensor_forget_pending_compact(struct ggml_tensor * t) {
    std::lock_guard<std::mutex> lock(g_pending_compact_mutex);
    if (g_pending_compact.erase(t) != 0) {
        g_pending_compact_count.fetch_sub(1, std::memory_order_relaxed);
    }
}


ggml_hexagon_rpcmem_block::ggml_hexagon_rpcmem_block(size_t size) {
    g_p1a_live_rpcmem.fetch_add(1, std::memory_order_relaxed);
    base = (uint8_t *) rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size);
    if (!base) {
        g_p1a_live_rpcmem.fetch_sub(1, std::memory_order_relaxed);
        throw std::runtime_error("ggml-hex: rpcmem_alloc failed");
    }
    fd = rpcmem_to_fd(base);
    if (fd < 0) {
        rpcmem_free(base);
        base = nullptr;
        g_p1a_live_rpcmem.fetch_sub(1, std::memory_order_relaxed);
        throw std::runtime_error("ggml-hex: rpcmem_to_fd failed");
    }
    this->size = size;
}

ggml_hexagon_rpcmem_block::~ggml_hexagon_rpcmem_block() {
    if (base) {
        if (leak_on_destroy.load(std::memory_order_acquire)) {
            return;
        }
        const bool    prof = hex_p0_profile();
        const int64_t t0   = prof ? hex_p0_now_ns() : 0;
        rpcmem_free(base);
        g_p1a_live_rpcmem.fetch_sub(1, std::memory_order_relaxed);
        if (prof) {
            char st[512];
            hex_p0_log("{\"ev\":\"rpcmem-free\",\"bytes\":%zu,\"ns\":%lld,%s}",
                       size, (long long) (hex_p0_now_ns() - t0),
                       p1a_stats_json(st, sizeof(st)));
        }
    }
}

void ggml_hexagon_shared_buffer::mmap(bool extended) {
    if (!this->mem)   return;
    if (this->mapped) return;

    GGML_ASSERT(!this->pinned || !extended);

    if (this->fixed_va) {
        extended = this->fixed_va_ext;
    }
    this->extended = extended;
    fastrpc_map_flags flags = this->pinned ? FASTRPC_MAP_FD : (extended ? FASTRPC_MAP_FD_DELAYED_EXTENDED : FASTRPC_MAP_FD_DELAYED);

    const bool    prof    = hex_p0_profile();
    const int64_t t0      = prof ? hex_p0_now_ns() : 0;
    const int64_t t_fixed = this->fixed_va ? hex_p0_now_ns() : 0;
    int err = fastrpc_mmap(sess->domain_id, fd(), (void *) base(), 0, size(), flags);
    if (this->fixed_va) {
        GGML_LOG_INFO("ggml-hex: %s fastrpc-mmap FIXED addr=%p fixed_va=0x%llx size=%zu flags=%d err=0x%08x ns=%lld\n",
                sess->c_name(), (void *) base(), (unsigned long long) this->fixed_va,
                size(), (int) flags, (unsigned) err, (long long) (hex_p0_now_ns() - t_fixed));
    }
    if (err != 0) {
        if (ggml_hexagon_is_fatal_fastrpc_err(err)) {
            sess->mark_dsp_fatal((uint32_t) err, "fastrpc_mmap");
        }
        GGML_LOG_ERROR("ggml-hex: %s buffer mapping failed : domain_id %d size %zu fd %d error 0x%08x\n", sess->c_name(),
                sess->domain_id, size(), fd(), (unsigned) err);
        if (!this->pinned) {
            GGML_LOG_ERROR("ggml-hex: %s possibly out of IOVA space, try --no-host\n", sess->c_name());
        }
        throw std::runtime_error("ggml-hex: fastrpc_mmap failed (see log for details)");
    }

    HEX_VERBOSE("ggml-hex: %s mapped buffer: base %p size %zu fd %d pinned %u extended %u\n",
            sess->c_name(), (void *) base(), size(), fd(), pinned, extended);

    this->mapped = true;
    p1a_note_map(+1);
    if (prof) {
        char st[512];
        hex_p0_log("{\"ev\":\"fastrpc-mmap\",\"sess\":\"%s\",\"bytes\":%zu,"
                   "\"pinned\":%d,\"extended\":%d,\"ns\":%lld,%s}",
                   sess->c_name(), size(), (int) pinned, (int) extended,
                   (long long) (hex_p0_now_ns() - t0), p1a_stats_json(st, sizeof(st)));
    }
}

void ggml_hexagon_shared_buffer::unmap() {
    if (!this->mapped) return;
    g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);

    const bool    prof = hex_p0_profile();
    const int64_t t0   = prof ? hex_p0_now_ns() : 0;
    if (!this->pinned && mem) {
        if (sess->is_dsp_fatal()) {
            this->dsp_munmap_failed = true;
            GGML_LOG_ERROR("ggml-hex: %s DSP munmap skipped fd=%d: DSP session is already fatal; "
                    "quarantining rpcmem (not freeing, not reusing fd)\n",
                    sess->c_name(), fd());
            return;
        }
        const int dsp_err = htp_iface_munmap(sess->handle, fd());
        if (dsp_err != AEE_SUCCESS) {
            if (ggml_hexagon_is_fatal_fastrpc_err(dsp_err)) {
                sess->mark_dsp_fatal((uint32_t) dsp_err, "unmap htp_iface_munmap");
            }
            this->dsp_munmap_failed = true;
            GGML_LOG_ERROR("ggml-hex: %s DSP munmap failed fd=%d err=0x%x; "
                    "quarantining rpcmem (not freeing, not reusing fd)\n",
                    sess->c_name(), fd(), (unsigned) dsp_err);
            return;
        }
    }

    if (mem) {
        fastrpc_munmap(sess->domain_id, fd(), (void *) base(), size());
    }

    HEX_VERBOSE("ggml-hex: %s unmapped buffer: base %p size %zu fd %d\n", sess->c_name(),
            (void *) base(), size(), fd());

    this->mapped = false;
    p1a_note_map(-1);
    if (prof) {
        char st[512];
        hex_p0_log("{\"ev\":\"fastrpc-munmap\",\"sess\":\"%s\",\"bytes\":%zu,"
                   "\"pinned\":%d,\"ns\":%lld,%s}",
                   sess->c_name(), size(), (int) pinned,
                   (long long) (hex_p0_now_ns() - t0), p1a_stats_json(st, sizeof(st)));
    }
}

void ggml_hexagon_shared_buffer::alloc(size_t size) {
    if (this->mem) return;

    const bool     prof = hex_p0_profile();
    const int64_t  t0   = prof ? hex_p0_now_ns() : 0;
    this->mem = std::make_shared<ggml_hexagon_rpcmem_block>(size);
    if (prof) {
        char st[512];
        hex_p0_log("{\"ev\":\"rpcmem-alloc\",\"sess\":\"%s\",\"req_bytes\":%zu,"
                   "\"alloc_bytes\":%zu,\"pinned\":%d,\"ns\":%lld,%s}",
                   sess->c_name(), req_size, this->size(), (int) pinned,
                   (long long) (hex_p0_now_ns() - t0), p1a_stats_json(st, sizeof(st)));
    }

    HEX_VERBOSE("ggml-hex: %s allocated buffer: base %p size %zu fd %d pinned %d\n", sess->c_name(),
                (void *) base(), this->size(), fd(), (int) pinned);
    if (this->pinned) {
        mmap();
    }
}

void ggml_hexagon_shared_buffer::free() {
    unmap();
    if (this->dsp_munmap_failed) {
        if (mem) {
            bool stored = false;
            if (sess && sess->quarantined_rpcmem) {
                auto & q = *sess->quarantined_rpcmem;
                if (q.size() < q.capacity()) {
                    q.push_back(std::move(mem));
                    stored = true;
                }
            }
            if (!stored && mem) {
                // Quarantine list reached capacity: intentionally leak the
                // backing block and mark session fatal (no rpcmem_free UAF,
                // no heap allocation, no process abort).
                ggml_hexagon_rpcmem_quarantine_global().record_permanent_once(
                        mem->leak_on_destroy, static_cast<uint64_t>(mem->size));
                if (sess) {
                    sess->quarantine_requires_leak.store(true, std::memory_order_relaxed);
                    sess->mark_dsp_fatal(GGML_HEXAGON_AEE_EBADSTATE, "quarantine list overflow");
                }
                GGML_LOG_ERROR("ggml-hex: %s quarantine list full; leaking unconfirmed DSP mapping fd=%d size=%zu\n",
                               sess ? sess->c_name() : "HTP", mem->fd, mem->size);
            }
        }
        this->mem = nullptr;
        HEX_VERBOSE("ggml-hex: %s quarantined buffer (DSP unmap unconfirmed) fd released to session leak list\n",
                sess ? sess->c_name() : "HTP");
        return;
    }
    // The memory is freed when the shared_ptr refcount drops to 0.
    HEX_VERBOSE("ggml-hex: %s release ref on buffer: base %p size %zu fd %d\n", sess->c_name(),
                (void *) base(), size(), fd());
    this->mem  = nullptr;
}

ggml_hexagon_shared_buffer::ggml_hexagon_shared_buffer(ggml_hexagon_session * sess, size_t size, bool pinned, bool allow_extended) {
    this->sess     = sess;
    this->mapped   = false;
    this->pinned   = pinned;
    this->extended = false;
    this->req_size = size;
    this->use_32bit_mapping = !allow_extended;

    // Size adjustment inside the buffer class: 4K aligned data size + 4K guard page
    size_t guard_offset = (size + 4095) & ~4095;
    size_t total_size   = guard_offset + 4096;
    if (!pinned && opt_dma64 && allow_extended) {
        constexpr size_t extended_align = 2 * 1024 * 1024;
        total_size = (total_size + extended_align - 1) & ~(extended_align - 1);
    }

    alloc(total_size);
}

// Clone constructor for cross-session mapping
ggml_hexagon_shared_buffer::ggml_hexagon_shared_buffer(ggml_hexagon_session * sess, const ggml_hexagon_shared_buffer & other) {
    this->sess              = sess;
    this->mem               = other.mem;
    this->mapped            = false;
    this->pinned            = other.pinned;
    this->extended          = other.extended;
    this->use_32bit_mapping = other.use_32bit_mapping;
}

ggml_hexagon_shared_buffer::~ggml_hexagon_shared_buffer() {
    free();
}

ggml_hexagon_fence_buffer::ggml_hexagon_fence_buffer(ggml_hexagon_session * sess, ggml_backend_buffer_type_t buft, size_t size)
    : ggml_hexagon_shared_buffer(sess, size, false /* pinned */, false /* allow_extended */),
      slot_count(size / HTP_FENCE_SLOT_SIZE),
      slot_head(0) {
    backend_buffer.buft    = buft;
    backend_buffer.context = static_cast<ggml_hexagon_shared_buffer *>(this);
    backend_buffer.size    = size;
    mmap(false);
}

uint8_t * ggml_hexagon_fence_buffer::alloc_slot(uint32_t n_slots) {
    uint8_t * ptr = nullptr;
    if (n_slots == 1 && !free_slots.empty()) {
        uint32_t slot = free_slots.back();
        free_slots.pop_back();
        ptr = base() + (size_t) slot * HTP_FENCE_SLOT_SIZE;
    } else if (slot_head + n_slots <= slot_count) {
        uint32_t slot = slot_head;
        slot_head += n_slots;
        ptr = base() + (size_t) slot * HTP_FENCE_SLOT_SIZE;
    }
    if (ptr) {
        memset(ptr, 0, (size_t) n_slots * HTP_FENCE_SLOT_SIZE);
    }
    return ptr;
}

void ggml_hexagon_fence_buffer::free_slot(void * ptr, uint32_t n_slots) {
    if (!ptr) return;
    uint32_t slot = ((uint8_t *) ptr - base()) / HTP_FENCE_SLOT_SIZE;
    for (uint32_t i = 0; i < n_slots; i++) {
        free_slots.push_back(slot + i);
    }
}

bool hex_trace_buffer() {
    return g_hexagon_config.trace_buf;
}

static void ggml_backend_hexagon_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (hex_trace_buffer()) {
        GGML_LOG_INFO("ggml-hex: TRACE buffer-free buffer=%p ctx=%p sess=%p mem=%p base=%p size=%zu mapped=%d\n",
                (void *) buffer, (void *) sbuf,
                sbuf ? (void *) sbuf->sess : nullptr,
                sbuf ? (void *) sbuf->mem.get() : nullptr,
                sbuf ? (void *) sbuf->base() : nullptr,
                sbuf ? sbuf->size() : 0,
                sbuf ? (int) sbuf->mapped : -1);
    }
    {
        ggml_hexagon_elastic_map rec;
        if (elastic_map_lookup(sbuf->fd(), buffer, &rec) && rec.direct_hap && rec.dsp_confirmed) {
            sbuf->dsp_munmap_failed = true;
            if (sbuf->sess) {
                sbuf->sess->quarantine_requires_leak.store(true, std::memory_order_relaxed);
            }
            GGML_LOG_ERROR("ggml-hex: freeing buffer fd=%d with unconfirmed direct-HAP mapping va=0x%llx; "
                    "quarantining backing (leak, no UAF)\n",
                    sbuf->fd(), (unsigned long long) rec.va);
        }
    }
    ggml_hexagon_slab_meta_purge_buffer(buffer);
    elastic_map_purge_buffer(buffer);
    auto * dev_ctx = sbuf->sess ? sbuf->sess->dev_ctx : nullptr;
    sbuf->sess->unclone_buffer(sbuf);
    g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
    delete sbuf;
    if (dev_ctx) {
        dev_ctx->release_buffer_ref();
    }
}

static void * ggml_backend_hexagon_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    return sbuf->base();
}

size_t ggml_hexagon_tiled_row_size(ggml_type type, int64_t ne0, bool compact) {
    return compact ? htp_q3k_compact_slab_size((uint32_t) ne0) / 32 :
        htp_tiled_row_size(type, hex_round_up(ne0, 32));
}

size_t ggml_hexagon_expert_slot_size(const ggml_tensor * tensor) {
    return ggml_hexagon_tiled_row_size(tensor->type, tensor->ne[0], ggml_hexagon_tensor_is_q3k_compact(tensor)) *
        hex_round_up(tensor->ne[1], 32);
}

static enum ggml_status ggml_backend_hexagon_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    auto sess = sbuf->sess;

    HEX_VERBOSE("ggml-hex: %s init-tensor %s : base %p data %p nbytes %zu\n", sess->c_name(),
                tensor->name, (void *) sbuf->base(), tensor->data, ggml_nbytes(tensor));

    // Capture the compact state (including a pending token) before consuming
    // the mark. The token is not a flag word; it is converted to the real
    // HTP_TENSOR_Q3K_COMPACT bit after `extra` is cleared.
    const bool compact = ggml_hexagon_tensor_is_q3k_compact(tensor);
    ggml_hexagon_tensor_forget_pending_compact(tensor);
    tensor->extra = nullptr;

    // Runtime MoE expert slots are uploaded pre-tiled (see upload_moe_expert):
    // mark them up-front so graph repacking leaves them alone and the op
    // encoding uses the tiled layout.
    auto dev_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer->buft->context)->dev_ctx;
    if (buffer->buft == &dev_ctx->alloc_only_buffer_type && htp_is_tiled_weight_type(tensor->type)) {
        ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
        if (compact) {
            ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_Q3K_COMPACT);
        }
        if (tensor->view_src) {
            const size_t raw_stride   = ggml_row_size(tensor->type, tensor->ne[0]) * tensor->ne[1];
            const size_t tiled_stride = ggml_hexagon_expert_slot_size(tensor);
            GGML_ASSERT(raw_stride && tensor->view_offs % raw_stride == 0);
            tensor->data = (uint8_t *) tensor->view_src->data + (tensor->view_offs / raw_stride) * tiled_stride;
        }
    } else if (compact && buffer->buft == &dev_ctx->buffer_type && tensor->type == GGML_TYPE_Q3_K) {
        // Resident single-file MoE Q3_K expert tensor: retain HTP_TENSOR_Q3K_COMPACT
        // without HTP_TENSOR_TILED so buffer_set_tensor copies raw GGUF bytes and
        // ggml_hexagon_tensor_repack_with_buf repacks all slices into Q3_K_COMPACT
        // layout on first graph execution.
        ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_Q3K_COMPACT | HTP_TENSOR_WEIGHT);
    }

    return GGML_STATUS_SUCCESS;
}

static bool ggml_hexagon_buffer_is_alloc_only(ggml_backend_buffer_t buffer) {
    if (!buffer || !buffer->buft || !buffer->buft->context) {
        return false;
    }
    auto * bt_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer->buft->context);
    return bt_ctx && buffer->buft == &bt_ctx->dev_ctx->alloc_only_buffer_type;
}

static void ggml_hexagon_unpack_tensor_bytes(void * data, const ggml_tensor * tiled_base, size_t offset, size_t size) {
    const uint32_t flags = ggml_hexagon_tensor_get_flags(tiled_base);
    if (flags & HTP_TENSOR_Q3K_COMPACT) {
        htp_unpack_q3k_compact(data, tiled_base, offset, size);
    } else {
        htp_unpack_tensor_tiled(data, tiled_base, offset, size);
    }
}

static void ggml_hexagon_write_tensor_bytes(ggml_backend_buffer_t buffer,
                                            ggml_tensor *         tensor,
                                            const void *          data,
                                            size_t                offset,
                                            size_t                size) {
    if (size == 0) {
        return;
    }
    // Pre-tiled alloc-only MoE expert banks stay tiled across uploads so graph
    // repacking never packs them a second time.
    if (ggml_hexagon_buffer_is_alloc_only(buffer)) {
        memcpy((char *) tensor->data + offset, data, size);
        return;
    }

    size_t tiled_offs = 0;
    ggml_tensor * tiled_base = const_cast<ggml_tensor *>(ggml_hexagon_tensor_find_tiled_base(tensor, &tiled_offs));
    if (!tiled_base) {
        memcpy((char *) tensor->data + offset, data, size);
        return;
    }

    const size_t base_nbytes = ggml_nbytes(tiled_base);
    if (tensor == tiled_base && offset == 0 && size == base_nbytes) {
        // Full re-upload of a previously tiled weight: clear HTP_TENSOR_TILED and
        // invalidate cached graphs so subsequent reads see raw bytes and the next
        // MUL_MAT repacks cleanly once.
        ggml_hexagon_tensor_clear_flags(tiled_base, HTP_TENSOR_TILED);
        g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
        memcpy((char *) tiled_base->data, data, size);
        return;
    }

    // Partial re-upload or write through a view over a tiled tensor: materialize
    // logical bytes first, patch the target range, and return the base to raw layout.
    GGML_ASSERT(tiled_offs + offset + size <= base_nbytes);
    std::vector<uint8_t> raw(base_nbytes);
    ggml_hexagon_unpack_tensor_bytes(raw.data(), tiled_base, 0, base_nbytes);
    memcpy(raw.data() + tiled_offs + offset, data, size);
    memcpy((char *) tiled_base->data, raw.data(), base_nbytes);
    ggml_hexagon_tensor_clear_flags(tiled_base, HTP_TENSOR_TILED);
    g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
}

static void ggml_backend_hexagon_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                   ggml_tensor *         tensor,
                                                   const void *          data,
                                                   size_t                offset,
                                                   size_t                size) {
    try {
        auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
        auto sess = sbuf->sess;

        sess->flush_sync_if_needed();

        if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_WEIGHT);
        }

        HEX_VERBOSE("ggml-hex: %s set-tensor %s : data %p offset %zu size %zu usage %d flags 0x%x\n",
            sess->c_name(), tensor->name, data, offset, size, (int) buffer->usage, ggml_hexagon_tensor_get_flags(tensor));

        ggml_hexagon_write_tensor_bytes(buffer, tensor, data, offset, size);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: buffer_set_tensor failed: %s\n", exc.what());
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: buffer_set_tensor failed: unknown exception\n");
    }
}

static void ggml_backend_hexagon_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                   const ggml_tensor *   tensor,
                                                   void *                data,
                                                   size_t                offset,
                                                   size_t                size) {
    try {
        auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
        auto sess = sbuf->sess;

        sess->flush_sync_if_needed();

        const uint32_t flags = ggml_hexagon_tensor_get_flags(tensor);

        HEX_VERBOSE("ggml-hex: %s get-tensor %s : data %p offset %zu size %zu usage %d flags 0x%x\n",
                sess->c_name(), tensor->name, data, offset, size, (int) buffer->usage, flags);

        size_t tiled_offs = 0;
        const ggml_tensor * tiled_base = ggml_hexagon_tensor_find_tiled_base(tensor, &tiled_offs);
        if (!tiled_base) {
            memcpy(data, (const char *) tensor->data + offset, size);
            return;
        }

        ggml_hexagon_unpack_tensor_bytes(data, tiled_base, tiled_offs + offset, size);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: buffer_get_tensor failed: %s\n", exc.what());
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: buffer_get_tensor failed: unknown exception\n");
    }
}

static bool ggml_backend_hexagon_buffer_cpy_tensor(ggml_backend_buffer_t      buffer,
                                                   const struct ggml_tensor * src,
                                                   struct ggml_tensor *       dst) {
    // we might optimize this later, for now take the slow path (ie get/set_tensor)
    return false;

    GGML_UNUSED(buffer);
    GGML_UNUSED(src);
    GGML_UNUSED(dst);
}

static void ggml_backend_hexagon_buffer_set_tensor_2d(ggml_backend_buffer_t buffer,
                                                      ggml_tensor *         tensor,
                                                      const void *          data,
                                                      size_t                offset,
                                                      size_t                size,
                                                      size_t                n_copies,
                                                      size_t                stride_tensor,
                                                      size_t                stride_data) {
    try {
        auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
        auto sess = sbuf->sess;

        sess->flush_sync_if_needed();

        if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_WEIGHT);
        }

        HEX_VERBOSE("ggml-hex: %s set-tensor-2d %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d flags 0x%x\n",
                    sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, (int) buffer->usage, ggml_hexagon_tensor_get_flags(tensor));

        if (n_copies == 0 || size == 0) {
            return;
        }

        if (!ggml_hexagon_buffer_is_alloc_only(buffer)) {
            size_t tiled_offs = 0;
            ggml_tensor * tiled_base = const_cast<ggml_tensor *>(ggml_hexagon_tensor_find_tiled_base(tensor, &tiled_offs));
            if (tiled_base) {
                const size_t base_nbytes = ggml_nbytes(tiled_base);
                const size_t span_end = tiled_offs + offset + (n_copies - 1) * stride_tensor + size;
                GGML_ASSERT(span_end <= base_nbytes);
                std::vector<uint8_t> raw(base_nbytes);
                const bool full_overwrite = (tensor == tiled_base && offset == 0 &&
                                             stride_tensor == size && n_copies * size == base_nbytes);
                if (!full_overwrite) {
                    ggml_hexagon_unpack_tensor_bytes(raw.data(), tiled_base, 0, base_nbytes);
                }
                for (size_t i = 0; i < n_copies; i++) {
                    memcpy(raw.data() + tiled_offs + offset + i * stride_tensor, (const uint8_t *) data + i * stride_data, size);
                }
                memcpy((char *) tiled_base->data, raw.data(), base_nbytes);
                ggml_hexagon_tensor_clear_flags(tiled_base, HTP_TENSOR_TILED);
                g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
                return;
            }
        }

        for (size_t i = 0; i < n_copies; i++) {
            memcpy((uint8_t *) tensor->data + offset + i * stride_tensor, (const uint8_t *) data + i * stride_data, size);
        }
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: buffer_set_tensor_2d failed: %s\n", exc.what());
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: buffer_set_tensor_2d failed: unknown exception\n");
    }
}

static void ggml_backend_hexagon_buffer_get_tensor_2d(ggml_backend_buffer_t buffer,
                                                      const ggml_tensor *   tensor,
                                                      void *                data,
                                                      size_t                offset,
                                                      size_t                size,
                                                      size_t                n_copies,
                                                      size_t                stride_tensor,
                                                      size_t                stride_data) {
    auto * sbuf = buffer ? static_cast<ggml_hexagon_shared_buffer *>(buffer->context) : nullptr;
    auto * sess = sbuf ? sbuf->sess : nullptr;
    if (!sess) {
        return;
    }
    try {
        sess->flush_sync_if_needed();

        HEX_VERBOSE("ggml-hex: %s get-tensor-2d %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d\n",
                    sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, (int) buffer->usage);

        size_t tiled_offs = 0;
        const ggml_tensor * tiled_base = ggml_hexagon_tensor_find_tiled_base(tensor, &tiled_offs);
        if (!tiled_base) {
            for (size_t i = 0; i < n_copies; i++) {
                memcpy((uint8_t *)data + i * stride_data, (const uint8_t *)tensor->data + offset + i * stride_tensor, size);
            }
            return;
        }

        if (n_copies == 0 || size == 0) {
            return;
        }

        const size_t temp_size     = (n_copies - 1) * stride_tensor + size;
        const size_t logical_off   = tiled_offs + offset;
        const uint32_t base_flags  = ggml_hexagon_tensor_get_flags(tiled_base);
        GGML_ASSERT((logical_off + temp_size) <= ggml_nbytes(tiled_base));
        if (base_flags & HTP_TENSOR_Q3K_COMPACT) {
            const size_t row_size_bytes = ggml_row_size(tiled_base->type, tiled_base->ne[0]);
            const size_t slice_size     = (size_t) tiled_base->ne[1] * row_size_bytes;
            const size_t slice_offset   = logical_off % slice_size;
            GGML_ASSERT((slice_offset % row_size_bytes) == 0 && "offset must be aligned to row boundary");
            GGML_ASSERT((temp_size % row_size_bytes)    == 0 && "temp_size must be a multiple of row size");
        }

        std::vector<uint8_t> temp_buf(temp_size);
        ggml_hexagon_unpack_tensor_bytes(temp_buf.data(), tiled_base, logical_off, temp_size);

        for (size_t i = 0; i < n_copies; i++) {
            memcpy((uint8_t *) data + i * stride_data, temp_buf.data() + i * stride_tensor, size);
        }
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s get-tensor-2d failed: %s\n", sess->c_name(), exc.what());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        if (data && size > 0) {
            for (size_t i = 0; i < n_copies; ++i) {
                memset(static_cast<uint8_t *>(data) + i * stride_data, 0, size);
            }
        }
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s get-tensor-2d failed: unknown exception\n", sess->c_name());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        if (data && size > 0) {
            for (size_t i = 0; i < n_copies; ++i) {
                memset(static_cast<uint8_t *>(data) + i * stride_data, 0, size);
            }
        }
    }
}

static void ggml_backend_hexagon_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;
    HEX_VERBOSE("ggml-hex: %s clear-buff base %p size %zu\n", sess->c_name(), (void *) sbuf->base(), sbuf->size());
    memset(sbuf->base(), value, sbuf->size());
}

static ggml_backend_buffer_i ggml_backend_hexagon_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_hexagon_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_hexagon_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_hexagon_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_hexagon_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_hexagon_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_hexagon_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_hexagon_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_hexagon_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_hexagon_buffer_clear,
    /* .reset           = */ NULL,
};

// ** backend buffer type

static void ggml_backend_hexagon_host_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                        ggml_tensor *         tensor,
                                                        const void *          data,
                                                        size_t                offset,
                                                        size_t                size) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync_if_needed();

    memcpy((char *) tensor->data + offset, data, size);
}

static void ggml_backend_hexagon_host_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                        const ggml_tensor *   tensor,
                                                        void *                data,
                                                        size_t                offset,
                                                        size_t                size) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync_if_needed();

    memcpy(data, (const char *) tensor->data + offset, size);
}

static ggml_backend_buffer_i ggml_backend_hexagon_host_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_hexagon_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_hexagon_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_hexagon_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_hexagon_host_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_hexagon_host_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_hexagon_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_hexagon_buffer_clear,
    /* .reset           = */ NULL,
};

// ** backend buffer type

static const char * ggml_backend_hexagon_buffer_type_name(ggml_backend_buffer_type_t buffer_type) {
    return static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer(
            ggml_backend_buffer_type_t buffer_type, size_t size) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->dev_ctx;
    try {
        auto sess = dev_ctx->acquire_session_for_buffer();
        struct buf_ref_guard {
            ggml_backend_hexagon_device_context * ctx;
            bool armed = true;
            ~buf_ref_guard() { if (armed && ctx) ctx->release_buffer_ref(); }
        } ref_guard { dev_ctx };

        if (size > sess->max_vmem) {
            GGML_LOG_ERROR("ggml-hex: %s buffer size %zu exceeds max_vmem %zu\n",
                           dev_ctx->c_name(), size, sess->max_vmem);
            return nullptr;
        }
        std::unique_ptr<ggml_hexagon_shared_buffer> sbuf(new ggml_hexagon_shared_buffer(sess, size, false));
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buffer_type, ggml_backend_hexagon_buffer_interface, sbuf.get(), size);
        elastic_map_note_alloc(buffer, sbuf->fd(), sbuf->size(), sbuf->fixed_va);
        sbuf.release();
        ref_guard.armed = false;
        return buffer;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate device buffer context: %s\n", dev_ctx->c_name(), exc.what());
        return nullptr;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate device buffer context: unknown exception\n", dev_ctx->c_name());
        return nullptr;
    }
}

static ggml_backend_buffer_t ggml_backend_hexagon_host_buffer_type_alloc_buffer(
            ggml_backend_buffer_type_t buffer_type, size_t size) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->dev_ctx;
    try {
        auto sess = dev_ctx->acquire_session_for_buffer();
        struct buf_ref_guard {
            ggml_backend_hexagon_device_context * ctx;
            bool armed = true;
            ~buf_ref_guard() { if (armed && ctx) ctx->release_buffer_ref(); }
        } ref_guard { dev_ctx };

        if (size > sess->max_vmem) {
            GGML_LOG_ERROR("ggml-hex: %s host buffer size %zu exceeds max_vmem %zu\n",
                           dev_ctx->c_name(), size, sess->max_vmem);
            return nullptr;
        }
        // Small HTP-HOST buffers (output logits, host compute scratch, small state) do not need
        // 36-bit extended IOVA; keeping them on 32-bit mapping avoids 2 MiB THP padding waste.
        constexpr size_t k_small_host_32bit_limit = 2u * 1024u * 1024u;
        const bool allow_extended = size > k_small_host_32bit_limit;
        std::unique_ptr<ggml_hexagon_shared_buffer> sbuf(new ggml_hexagon_shared_buffer(sess, size, false, allow_extended));
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buffer_type, ggml_backend_hexagon_host_buffer_interface, sbuf.get(), size);
        elastic_map_note_alloc(buffer, sbuf->fd(), sbuf->size(), sbuf->fixed_va);
        sbuf.release();
        ref_guard.armed = false;
        return buffer;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate host buffer context: %s\n", dev_ctx->c_name(), exc.what());
        return nullptr;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate host buffer context: unknown exception\n", dev_ctx->c_name());
        return nullptr;
    }
}

size_t ggml_backend_hexagon_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;  // HVX alignment
    GGML_UNUSED(buft);
}

size_t ggml_backend_hexagon_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * t) {
    auto bt_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buft->context);
    if (bt_ctx && buft == &bt_ctx->dev_ctx->alloc_only_buffer_type && htp_is_tiled_weight_type(t->type)) {
        // Runtime MoE expert slots are always uploaded pre-tiled: claim the
        // tiled layout at allocation time so supports_op/op encoding agree
        // before the first expert is uploaded. A pending compact mark stores a
        // token in `extra`; keep it intact until buffer_init_tensor() converts
        // it, otherwise a compact slot would be sized as the larger tiled one.
        if (!ggml_hexagon_tensor_is_pending_compact(t)) {
            ggml_hexagon_tensor_set_flags(const_cast<struct ggml_tensor *>(t), HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
        }
        const size_t tiled_size = ggml_hexagon_expert_slot_size(t) * t->ne[2] * t->ne[3];
        // F16/BF16/F32 tiles are stored as fp16: a small F32 tensor can shrink.
        return std::max(tiled_size, ggml_nbytes(t));
    }
    if (ggml_hexagon_tensor_is_q3k_compact(t)) {
        const size_t compact_size = ggml_hexagon_expert_slot_size(t) * t->ne[2] * t->ne[3];
        return std::max(compact_size, ggml_nbytes(t));
    }
    if (opt_rt_repack != 0 && !ggml_backend_buft_is_host(buft) && ggml_op_is_empty(t->op) && htp_is_tiled_weight_tensor(t)) {
        int64_t ne0 = hex_round_up(t->ne[0], 32);
        int64_t ne1 = hex_round_up(t->ne[1], 32);
        int64_t ne2 = t->ne[2];
        int64_t ne3 = t->ne[3];
        size_t tiled_size = htp_tiled_row_size(t->type, ne0) * ne1 * ne2 * ne3;
        return std::max(tiled_size, ggml_nbytes(t));
    }
    return ggml_nbytes(t);
}

static size_t ggml_backend_hexagon_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    return opt_mbuf_dyn;
    GGML_UNUSED(buft);
}

static bool ggml_backend_hexagon_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;
    GGML_UNUSED(buft);
}

static bool ggml_backend_hexagon_host_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;
    GGML_UNUSED(buft);
}

struct ggml_backend_hexagon_alloc_buffer_n_plan_item {
    size_t size;
    int    first;
    int    last;
};

using ggml_backend_hexagon_alloc_buffer_n_plan_t = std::vector<ggml_backend_hexagon_alloc_buffer_n_plan_item>;

static const char * ggml_hexagon_kv_layer_suffix(const struct ggml_tensor * t) {
    if (strncmp(t->name, "cache_", 6) != 0) {
        return NULL;
    }
    const char * p = strstr(t->name, "_l");
    if (!p || !isdigit((unsigned char)p[2])) {
        return NULL;
    }
    return p;
}

struct ggml_backend_hexagon_alloc_unit {
    size_t size;
    int    first;
    int    last;
};

static ggml_backend_hexagon_alloc_buffer_n_plan_t ggml_backend_hexagon_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_hexagon_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = opt_mbuf_static > 0 ? opt_mbuf_static : SIZE_MAX;

    std::vector<ggml_backend_hexagon_alloc_unit> units;

    int i = 0;
    while (i < n_tensors) {
        struct ggml_tensor * t = tensors[i];
        size_t unit_size = 0;
        int unit_first = i;
        int unit_last = i + 1;

        if (t->data == NULL && t->view_src == NULL) {
            unit_size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        const char * layer_suffix = ggml_hexagon_kv_layer_suffix(t);

        while (unit_last < n_tensors) {
            struct ggml_tensor * next = tensors[unit_last];

            if (next->view_src != NULL) {
                unit_last++;
                continue;
            }

            if (layer_suffix != NULL) {
                const char * next_suffix = ggml_hexagon_kv_layer_suffix(next);
                if (next_suffix != NULL && strcmp(layer_suffix, next_suffix) == 0) {
                    if (next->data == NULL) {
                        unit_size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, next), alignment);
                    }
                    unit_last++;
                    continue;
                }
            }

            break;
        }

        units.push_back({ unit_size, unit_first, unit_last });
        i = unit_last;
    }

    size_t cur_buf_size  = 0;
    int    cur_buf_first = 0;

    for (const auto & unit : units) {
        if (unit.size == 0) {
            continue;
        }

        if (cur_buf_size > 0 && (cur_buf_size + unit.size) > max_size) {
            plan.push_back({ cur_buf_size, cur_buf_first, unit.first });
            cur_buf_size  = 0;
            cur_buf_first = unit.first;
        }

        cur_buf_size += unit.size;
    }

    if (cur_buf_size > 0) {
        plan.push_back({ cur_buf_size, cur_buf_first, n_tensors });
    }

    return plan;
}

static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer_n(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_hexagon_alloc_buffer_n_plan_t plan = ggml_backend_hexagon_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const auto & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        struct ggml_tensor * t_failed = NULL;
        for (int j = item.first; j < item.last; j++) {
            struct ggml_tensor * t = tensors[j];
            if (t->data == NULL) {
                if (t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                } else if (t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            } else {
                if (t->view_src != NULL && t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

static size_t ggml_backend_hexagon_buffer_type_get_alloc_size_n(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_hexagon_alloc_buffer_n_plan_t plan = ggml_backend_hexagon_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const auto & item : plan) {
        total += item.size;
    }
    return total;
}

static bool ggml_backend_hexagon_buffer_type_is_host_addressable(ggml_backend_buffer_type_t buft) {
    // rpcmem exposes a writable CPU mapping of shared DSP memory.
    GGML_UNUSED(buft);
    return true;
}

static ggml_backend_buffer_type_i ggml_backend_hexagon_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_hexagon_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_hexagon_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_hexagon_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_hexagon_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_hexagon_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_hexagon_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ ggml_backend_hexagon_buffer_type_get_alloc_size_n,
    /* .is_host             = */ ggml_backend_hexagon_buffer_type_is_host,
    /* .is_host_addressable = */ ggml_backend_hexagon_buffer_type_is_host_addressable,
};

static ggml_backend_buffer_type_i ggml_backend_hexagon_host_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_hexagon_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_hexagon_host_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_hexagon_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_hexagon_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_hexagon_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_hexagon_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ ggml_backend_hexagon_buffer_type_get_alloc_size_n,
    /* .is_host             = */ ggml_backend_hexagon_host_buffer_type_is_host,
    /* .is_host_addressable = */ NULL,
};

ggml_backend_hexagon_device_context::ggml_backend_hexagon_device_context(int dev_id, const ggml_hexagon_device_config & config, ggml_backend_dev_t dev)
    : dev_id(dev_id), config(config), dev(dev) {
    buffer_type.device  = dev;
    buffer_type.iface   = ggml_backend_hexagon_buffer_type_interface;
    buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name, this);

    host_buffer_type.device  = dev;
    host_buffer_type.iface   = ggml_backend_hexagon_host_buffer_type_interface;
    host_buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name + "-HOST", this);

    fence_buffer_type.device  = dev;
    fence_buffer_type.iface   = ggml_backend_hexagon_buffer_type_interface;
    fence_buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name + "-FENCE", this);

    alloc_only_buffer_type.device  = dev;
    alloc_only_buffer_type.iface   = ggml_backend_hexagon_buffer_type_interface;
    alloc_only_buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name + "-ALLOC", this);

    std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
    g_dev_ctxs.push_back(this);
}

ggml_backend_hexagon_device_context::~ggml_backend_hexagon_device_context() {
    {
        std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
        g_dev_ctxs.erase(std::remove(g_dev_ctxs.begin(), g_dev_ctxs.end(), this), g_dev_ctxs.end());
    }
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type.context);
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(host_buffer_type.context);
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(fence_buffer_type.context);
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(alloc_only_buffer_type.context);
}

bool ggml_backend_buffer_is_hexagon(const struct ggml_backend_buffer * b) {
    if (!b || !b->buft) {
        return false;
    }
    if (b->buft->iface.get_alignment != ggml_backend_hexagon_buffer_type_get_alignment) {
        return false;
    }
    return b->iface.free_buffer == nullptr ||
           b->iface.free_buffer == ggml_backend_hexagon_buffer_free_buffer;
}

bool ggml_hexagon_tensor_extra_is_owned(const struct ggml_tensor * t) {
    if (!t || !t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) {
        return false;
    }
    auto * bt_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(t->buffer->buft->context);
    return bt_ctx && (t->buffer->buft == &bt_ctx->dev_ctx->alloc_only_buffer_type ||
                      t->buffer->buft == &bt_ctx->dev_ctx->buffer_type);
}

