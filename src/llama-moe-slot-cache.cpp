#include "llama-moe-slot-cache.h"

#include <algorithm>
#include <stdexcept>

namespace llama_moe {

namespace {

bool range_valid(int32_t first_slot, int32_t count, int32_t capacity) {
    if (count <= 0 || first_slot < 0 || count > capacity || first_slot > capacity - count) {
        return false;
    }
    return true;
}

bool is_backed(slot_state s) {
    return s != slot_state::UNBACKED;
}

} // namespace

slot_cache::slot_cache() = default;

slot_cache::~slot_cache() {
    if (initialized_) {
        shutdown();
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// init / shutdown
// ─────────────────────────────────────────────────────────────────────────────

bool slot_cache::init(const slot_cache_config & cfg, const adapter_ops & ops) {
    if (initialized_) {
        shutdown();
    }
    if (cfg.backend == slab_backend_kind::none) return false;
    if (cfg.capacity_slots <= 0) return false;
    if (cfg.n_slabs_max < 1) return false;
    if (cfg.min_working_set < 0 || cfg.min_working_set > cfg.capacity_slots) return false;
    if (ops.kind != cfg.backend) return false;
    if (!ops.acquire || !ops.release || !ops.attach || !ops.detach) return false;
    // A 的地址可见性随 attach/detach 变化；B 的地址在 init 固定。混用会让
    // graph_generation 合同失真（S0-RUNTIME-API §5/§6）。
    if (cfg.backend == slab_backend_kind::fixed_va && !ops.stable_addresses) return false;
    if (cfg.backend == slab_backend_kind::indirect_table && ops.stable_addresses) return false;

    // S0 S1: init() refuses to clear a live table. shutdown() below force-resets
    // after a leak, so this only guards against external/unknown state.
    if (!table_.can_init()) return false;
    if (!table_.init(cfg.capacity_slots, cfg.required_families)) return false;

    cfg_ = cfg;
    ops_ = ops;
    load_io_.assign((size_t) cfg.capacity_slots, ref_token{});
    slabs_.clear();
    stats_ = cache_stats{};
    clock_ = 0;
    slab_seq_ = 0;
    backing_seq_ = 0;
    initialized_ = true;
    return true;
}

void slot_cache::shutdown() {
    if (!initialized_) {
        return;
    }
    // Force-release everything the state machine allows; anything still referenced
    // is a leak, counted and reported (never silently dropped).
    for (size_t i = 0; i < slabs_.size();) {
        slab_record & rec = slabs_[i];
        const uint32_t refs = derived_refs(rec, false);
        const uint32_t io_refs = derived_refs(rec, true);
        if (refs != 0 || io_refs != 0) {
            ++stats_.shutdown_leaks;
            ++i;
            continue;
        }
        slab_release_req req;
        req.handle = rec.handle;
        req.capacity_slots = rec.count;
        req.bytes = rec.bytes;
        req.tag = rec.tag;
        req.first_slot = rec.first_slot;
        req.refs = refs;
        req.io_refs = io_refs;
        // R1 release window: freeze the backing, release physical, cancel on
        // failure (state stays bound, caller/leak report handles it), confirm and
        // commit on success. Never leaves a slot bound to freed memory.
        if (!table_.can_release_backing(rec.backing_id) ||
            !table_.begin_release_backing(rec.backing_id)) {
            ++stats_.release_state_mismatch;
            ++i;
            continue;
        }
        if (!ops_.release || !ops_.release(ops_.self, req)) {
            ++stats_.release_failed;
            table_.cancel_release_backing(rec.backing_id);
            ++i;
            continue;
        }
        bool committed = table_.confirm_physical_release(rec.backing_id);
        if (committed) committed = table_.commit_release_backing(rec.backing_id);
        if (!committed) {
            ++stats_.release_state_mismatch;
            table_.force_commit_release_backing(rec.backing_id);
        }
        slabs_.erase(slabs_.begin() + (std::ptrdiff_t) i);
    }
    // S0 S1: init() refuses when READY/LOADING/EVICTING or refs remain. After a
    // leak we drop the table object entirely (old tokens are rejected via the
    // table id); the physical slab stays with the adapter and is reported.
    if (table_.can_init()) {
        table_.init(cfg_.capacity_slots, cfg_.required_families);
    } else {
        table_ = slot_table();
    }
    load_io_.assign((size_t) cfg_.capacity_slots, ref_token{});
    slabs_.clear();
    cfg_ = slot_cache_config{};
    ops_ = adapter_ops{};
    initialized_ = false;
}

// ─────────────────────────────────────────────────────────────────────────────
// helpers
// ─────────────────────────────────────────────────────────────────────────────

slot_cache::slab_record * slot_cache::find_record(slab_handle slab) {
    for (auto & rec : slabs_) {
        if (rec.handle == slab) return &rec;
    }
    return nullptr;
}

const slot_cache::slab_record * slot_cache::find_record(slab_handle slab) const {
    for (const auto & rec : slabs_) {
        if (rec.handle == slab) return &rec;
    }
    return nullptr;
}

int32_t slot_cache::find_record_index(slab_handle slab) const {
    for (size_t i = 0; i < slabs_.size(); ++i) {
        if (slabs_[i].handle == slab) return (int32_t) i;
    }
    return -1;
}

bool slot_cache::range_is_unbacked(int32_t first_slot, int32_t count) const {
    if (!range_valid(first_slot, count, cfg_.capacity_slots)) return false;
    for (int32_t i = 0; i < count; ++i) {
        if (table_.get(first_slot + i).state != slot_state::UNBACKED) return false;
    }
    return true;
}

uint32_t slot_cache::derived_refs(const slab_record & rec, bool io) const {
    uint32_t n = 0;
    for (int32_t i = 0; i < rec.count; ++i) {
        const slot_info si = table_.get(rec.first_slot + i);
        if (!is_backed(si.state)) continue;
        n += io ? si.io_refs : si.refs;
    }
    return n;
}

bool slot_cache::slab_is_releasable(const slab_record & rec) const {
    if (derived_refs(rec, false) != 0 || derived_refs(rec, true) != 0) return false;
    for (int32_t i = 0; i < rec.count; ++i) {
        const slot_state s = table_.get(rec.first_slot + i).state;
        if (s != slot_state::EMPTY && s != slot_state::UNBACKED) return false;
    }
    return true;
}

bool slot_cache::evict_slab_slots(const slab_record & rec, int32_t * evicted) {
    // Only touch slots the state machine allows evicting (refs/io_refs == 0).
    // LOADING slots cannot be evicted; the caller must abort the load first.
    std::vector<int32_t> victims;
    for (int32_t i = 0; i < rec.count; ++i) {
        const int32_t slot = rec.first_slot + i;
        const slot_info si = table_.get(slot);
        if (si.state == slot_state::LOADING) return false;
        if (si.state == slot_state::EVICTING) return false;
        if (si.state == slot_state::READY) {
            if (si.refs || si.io_refs) return false;
            victims.push_back(slot);
        }
    }
    int32_t n = 0;
    for (int32_t slot : victims) {
        if (!table_.begin_evict(slot)) return false;
        if (!table_.finish_evict(slot)) return false;
        ++n;
    }
    if (evicted) *evicted += n;
    stats_.evictions += (uint64_t) n;
    return true;
}

uint64_t slot_cache::slab_coldness(const slab_record & rec) const {
    // Conservative group LRU: a slab is only as cold as its *hottest* READY slot.
    // An EMPTY/free slot must not make an otherwise-hot group eligible for
    // reclamation (the previous min(last_use) did exactly that). Ties are broken
    // by slab seq in cold_order().
    uint64_t cold = 0;
    for (int32_t i = 0; i < rec.count; ++i) {
        const slot_info si = table_.get(rec.first_slot + i);
        if (si.state == slot_state::READY) {
            cold = std::max(cold, si.last_use);
        }
    }
    return cold;
}

std::vector<slab_handle> slot_cache::cold_order() const {
    std::vector<slab_handle> order;
    order.reserve(slabs_.size());
    for (const auto & rec : slabs_) order.push_back(rec.handle);
    std::stable_sort(order.begin(), order.end(), [&](slab_handle a, slab_handle b) {
        const slab_record * ra = find_record(a);
        const slab_record * rb = find_record(b);
        if (!ra || !rb) return false;
        const uint64_t ca = slab_coldness(*ra);
        const uint64_t cb = slab_coldness(*rb);
        if (ca != cb) return ca < cb;
        return ra->seq < rb->seq;
    });
    return order;
}

bool slot_cache::release_one(int32_t record_index, bool respect_min, size_t * released_bytes) {
    if (record_index < 0 || (size_t) record_index >= slabs_.size()) return false;
    const slab_record rec = slabs_[(size_t) record_index]; // copy: vector may be modified below
    if (!slab_is_releasable(rec)) return false;
    if (respect_min) {
        const int32_t after = capacity() - rec.count;
        if (after < cfg_.min_working_set) {
            ++stats_.below_min_refusals;
            return false;
        }
    }

    // Physical release first: if it fails, the state machine keeps the binding so
    // the slab stays usable and the caller can retry at the next safe point.
    slab_release_req req;
    req.handle = rec.handle;
    req.capacity_slots = rec.count;
    req.bytes = rec.bytes;
    req.tag = rec.tag;
    req.first_slot = rec.first_slot;
    req.refs = derived_refs(rec, false);
    req.io_refs = derived_refs(rec, true);
    if (req.refs != 0 || req.io_refs != 0) return false; // defensive: derived counts must be 0
    // S0 S2 阶段①：纯只读 dry-run，确认状态机此刻允许释放（不修改任何状态）。
    if (!table_.can_release_backing(rec.backing_id)) return false;
    // R1：进入 release window。此前/此后到 advisory 物理释放完成之间，该 backing
    // 被冻结（默认 begin_load 跳过、preferred 拒绝、begin_evict/unbind 拒绝），
    // 避免 adapter 释放期间又有 demand load 把腾出的槽填回。
    if (!table_.begin_release_backing(rec.backing_id)) return false;
    // 阶段②：物理 unmap/free。失败时取消窗口，状态机保持绑定，下个安全点可重试。
    if (!ops_.release || !ops_.release(ops_.self, req)) {
        ++stats_.release_failed;
        table_.cancel_release_backing(rec.backing_id);
        return false;
    }
    // 阶段②'：physical_done；阶段③：只有 physical_done 才允许 commit。异常路径
    //（confirm/commit 丢失）用 force_commit 兜底：物理已经释放，绝不能让槽继续
    //绑在已释放的 backing 上。
    bool committed = table_.confirm_physical_release(rec.backing_id);
    if (committed) committed = table_.commit_release_backing(rec.backing_id);
    if (!committed) {
        ++stats_.release_state_mismatch;
        table_.force_commit_release_backing(rec.backing_id);
    }
    slabs_.erase(slabs_.begin() + (std::ptrdiff_t) record_index);
    ++stats_.releases;
    stats_.released_bytes += rec.bytes;
    if (released_bytes) *released_bytes += rec.bytes;
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// physical slab operations
// ─────────────────────────────────────────────────────────────────────────────

bool slot_cache::acquire(int32_t first_slot, int32_t count, size_t bytes, int64_t tag) {
    if (!initialized_ || bytes == 0 || (int32_t) slabs_.size() >= cfg_.n_slabs_max) {
        if (initialized_ && (int32_t) slabs_.size() >= cfg_.n_slabs_max) ++stats_.max_slabs_refusals;
        ++stats_.acquires_failed;
        return false;
    }
    if (!range_is_unbacked(first_slot, count)) {
        ++stats_.acquires_failed;
        return false;
    }

    slab_backing_req req;
    req.capacity_slots = count;
    req.bytes = bytes;
    req.tag = tag;
    req.first_slot = first_slot;

    slab_handle handle;
    if (!ops_.acquire || !ops_.acquire(ops_.self, req, handle) || !handle.valid()) {
        ++stats_.acquires_failed;
        return false;
    }

    const uint64_t backing_id = ++backing_seq_;
    if (!table_.bind_backing(backing_id, first_slot, count)) {
        slab_release_req rel;
        rel.handle = handle;
        rel.capacity_slots = count;
        rel.bytes = bytes;
        rel.tag = tag;
        rel.first_slot = first_slot;
        ops_.release(ops_.self, rel);
        ++stats_.acquires_failed;
        ++stats_.acquire_rollbacks;
        return false;
    }
    if (!ops_.attach(ops_.self, handle, first_slot, count)) {
        table_.unbind_backing(backing_id);
        slab_release_req rel;
        rel.handle = handle;
        rel.capacity_slots = count;
        rel.bytes = bytes;
        rel.tag = tag;
        rel.first_slot = first_slot;
        ops_.release(ops_.self, rel);
        ++stats_.acquires_failed;
        ++stats_.acquire_rollbacks;
        return false;
    }

    slab_record rec;
    rec.handle = handle;
    rec.backing_id = backing_id;
    rec.tag = tag;
    rec.first_slot = first_slot;
    rec.count = count;
    rec.bytes = bytes;
    rec.attached = true;
    rec.seq = ++slab_seq_;
    slabs_.push_back(rec);

    ++stats_.acquires;
    ++stats_.attaches;
    return true;
}

bool slot_cache::grow(slab_handle parent, int32_t first_slot, int32_t count, size_t bytes, int64_t tag) {
    if (!initialized_ || !ops_.grow || bytes == 0) {
        ++stats_.grows_failed;
        return false;
    }
    const slab_record * parent_rec = find_record(parent);
    if (!parent_rec) {
        ++stats_.grows_failed;
        return false;
    }
    if ((int32_t) slabs_.size() >= cfg_.n_slabs_max) {
        ++stats_.max_slabs_refusals;
        ++stats_.grows_failed;
        return false;
    }
    if (!range_is_unbacked(first_slot, count)) {
        ++stats_.grows_failed;
        return false;
    }
    const int64_t effective_tag = tag >= 0 ? tag : parent_rec->tag;

    slab_backing_req req;
    req.capacity_slots = count;
    req.bytes = bytes;
    req.tag = effective_tag;
    req.first_slot = first_slot;

    slab_handle handle;
    if (!ops_.grow(ops_.self, parent, req, handle) || !handle.valid()) {
        ++stats_.grows_failed;
        return false;
    }

    const uint64_t backing_id = ++backing_seq_;
    if (!table_.bind_backing(backing_id, first_slot, count)) {
        slab_release_req rel;
        rel.handle = handle;
        rel.capacity_slots = count;
        rel.bytes = bytes;
        rel.tag = effective_tag;
        rel.first_slot = first_slot;
        ops_.release(ops_.self, rel);
        ++stats_.grows_failed;
        ++stats_.grow_rollbacks;
        return false;
    }
    if (!ops_.attach(ops_.self, handle, first_slot, count)) {
        table_.unbind_backing(backing_id);
        slab_release_req rel;
        rel.handle = handle;
        rel.capacity_slots = count;
        rel.bytes = bytes;
        rel.tag = effective_tag;
        rel.first_slot = first_slot;
        ops_.release(ops_.self, rel);
        ++stats_.grows_failed;
        ++stats_.grow_rollbacks;
        return false;
    }

    slab_record rec;
    rec.handle = handle;
    rec.backing_id = backing_id;
    rec.tag = effective_tag;
    rec.first_slot = first_slot;
    rec.count = count;
    rec.bytes = bytes;
    rec.attached = true;
    rec.seq = ++slab_seq_;
    slabs_.push_back(rec);

    ++stats_.grows;
    ++stats_.attaches;
    return true;
}

bool slot_cache::attach(slab_handle slab) {
    slab_record * rec = find_record(slab);
    if (!initialized_ || !rec || rec->attached) return false;
    if (!ops_.attach(ops_.self, rec->handle, rec->first_slot, rec->count)) return false;
    rec->attached = true;
    ++stats_.attaches;
    return true;
}

bool slot_cache::detach(slab_handle slab) {
    slab_record * rec = find_record(slab);
    if (!initialized_ || !rec || !rec->attached) return false;
    if (ops_.detach) ops_.detach(ops_.self, rec->handle);
    rec->attached = false;
    ++stats_.detaches;
    return true;
}

bool slot_cache::quarantine(slab_handle slab) {
    if (!initialized_) return false;
    const slab_record * rec = find_record(slab);
    return rec ? table_.quarantine_backing(rec->backing_id) : false;
}

bool slot_cache::unquarantine(slab_handle slab) {
    if (!initialized_) return false;
    const slab_record * rec = find_record(slab);
    return rec ? table_.unquarantine_backing(rec->backing_id) : false;
}

bool slot_cache::is_quarantined(slab_handle slab) const {
    if (!initialized_) return false;
    const slab_record * rec = find_record(slab);
    return rec ? table_.is_quarantined(rec->backing_id) : false;
}

bool slot_cache::release_slab(slab_handle slab, const slot_cache_release_opts & opts) {
    if (!initialized_) return false;
    const int32_t idx = find_record_index(slab);
    if (idx < 0) return false;
    const slab_record & rec = slabs_[(size_t) idx];
    if (!opts.ignore_min_working_set && capacity() - rec.count < cfg_.min_working_set) {
        ++stats_.below_min_refusals;
        return false;
    }
    if (!slab_is_releasable(rec)) {
        int32_t evicted = 0;
        if (!opts.evict_cold_first || !evict_slab_slots(rec, &evicted)) return false;
        if (!slab_is_releasable(slabs_[(size_t) idx])) return false;
    }
    size_t released = 0;
    if (!release_one(idx, !opts.ignore_min_working_set, &released)) return false;
    return released > 0;
}

release_result slot_cache::release_bytes(size_t target_bytes, const slot_cache_release_opts & opts) {
    release_result res;
    res.requested_bytes = target_bytes;
    if (!initialized_) {
        res.rejected = true;
        res.shortfall_bytes = target_bytes;
        return res;
    }
    const bool single = target_bytes == 0;   // 0 = release exactly one coldest slab
    const std::vector<slab_handle> order = cold_order();
    for (slab_handle handle : order) {
        if (!single && res.released_bytes >= target_bytes) break;
        if (single && res.released_slabs > 0) break;
        const int32_t idx = find_record_index(handle);
        if (idx < 0) continue;               // already released in this pass
        const slab_record rec = slabs_[(size_t) idx];
        if (!opts.ignore_min_working_set && capacity() - rec.count < cfg_.min_working_set) {
            res.below_min_working_set = true;
            ++stats_.below_min_refusals;
            continue;   // a smaller/other slab might still fit; keep scanning
        }
        if (!slab_is_releasable(rec)) {
            if (!opts.evict_cold_first) {
                ++res.skipped_busy_slabs;
                continue;
            }
            int32_t evicted = 0;
            if (!evict_slab_slots(rec, &evicted)) {
                ++res.skipped_busy_slabs;
                continue;
            }
            res.evicted_slots += evicted;
            if (!slab_is_releasable(rec)) {
                ++res.skipped_busy_slabs;
                continue;
            }
        }
        size_t released = 0;
        if (!release_one(idx, !opts.ignore_min_working_set, &released)) {
            ++res.release_failures;
            continue;   // try other slabs; the caller retries the failed one later
        }
        res.released_bytes += released;
        ++res.released_slabs;
        if (!single && res.released_bytes >= target_bytes) break;
    }
    res.shortfall_bytes = target_bytes > res.released_bytes ? target_bytes - res.released_bytes : 0;
    res.rejected = res.released_slabs == 0;
    stats_.shortfall_bytes += (uint64_t) res.shortfall_bytes;
    return res;
}

bool slot_cache::release_all() {
    if (!initialized_) return false;
    bool ok = true;
    std::vector<slab_handle> all;
    all.reserve(slabs_.size());
    for (const auto & rec : slabs_) all.push_back(rec.handle);
    for (slab_handle handle : all) {
        const int32_t idx = find_record_index(handle);
        if (idx < 0) continue;
        const slab_record rec = slabs_[(size_t) idx];
        if (!slab_is_releasable(rec)) {
            int32_t evicted = 0;
            if (!evict_slab_slots(rec, &evicted) || !slab_is_releasable(rec)) {
                ++stats_.shutdown_leaks;
                ok = false;
                continue;
            }
        }
        size_t released = 0;
        if (!release_one(idx, false, &released)) {
            ++stats_.shutdown_leaks;
            ok = false;
        }
    }
    return ok;
}

// ─────────────────────────────────────────────────────────────────────────────
// content operations
// ─────────────────────────────────────────────────────────────────────────────

load_token slot_cache::load(int64_t expert, slab_handle preferred) {
    load_token t;
    if (!initialized_) return t;
    uint64_t preferred_backing = slot_table::no_preferred_backing;
    if (preferred.valid()) {
        const slab_record * rec = find_record(preferred);
        if (rec) preferred_backing = rec->backing_id;
    }
    t = table_.begin_load(expert, ++clock_, preferred_backing);
    if (!t.valid()) {
        ++stats_.loads_failed;
        return t;
    }
    const ref_token io = table_.add_io_ref(t.slot);
    if (!io.valid()) {
        // Should not happen right after begin_load, but never leave a half-armed
        // LOADING slot behind.
        table_.abort_load(t);
        ++stats_.loads_failed;
        return load_token{};
    }
    load_io_[(size_t) t.slot] = io;   // released by family_ready(READY) or load_failed()
    ++stats_.loads;
    return t;
}

bool slot_cache::family_ready(load_token token, uint8_t family) {
    if (!initialized_ || !token.valid()) return false;
    if (token.slot < 0 || token.slot >= cfg_.capacity_slots) return false;
    const uint64_t ready_before = table_.stats().loads_ready;
    if (!table_.complete_family(token, family)) return false;
    if (table_.stats().loads_ready > ready_before) {
        ++stats_.loads_ready;
        if (load_io_[(size_t) token.slot].valid()) {
            table_.release_io_ref(load_io_[(size_t) token.slot]);
            load_io_[(size_t) token.slot] = ref_token{};
        }
    }
    return true;
}

bool slot_cache::load_failed(load_token token, abort_mode mode) {
    if (!initialized_ || !token.valid()) return false;
    if (token.slot < 0 || token.slot >= cfg_.capacity_slots) return false;
    const slot_info si = table_.get(token.slot);
    if (si.state != slot_state::LOADING || si.content_epoch != token.epoch) {
        return false; // stale token: do not disturb the slot that owns it now
    }
    if (load_io_[(size_t) token.slot].valid()) {
        table_.release_io_ref(load_io_[(size_t) token.slot]);
        load_io_[(size_t) token.slot] = ref_token{};
    }
    if (!table_.abort_load(token, mode)) return false;
    ++stats_.loads_failed;
    return true;
}

bool slot_cache::touch(int32_t slot, uint64_t now) {
    if (!initialized_) return false;
    return table_.touch(slot, now);
}

bool slot_cache::evict(int32_t slot) {
    if (!initialized_) return false;
    const slot_info si = table_.get(slot);
    if (si.state != slot_state::READY && si.state != slot_state::EMPTY) return false;
    if (si.refs || si.io_refs) return false;
    if (!table_.begin_evict(slot)) return false;
    if (!table_.finish_evict(slot)) return false;
    ++stats_.evictions;
    return true;
}

int32_t slot_cache::evict_cold(size_t budget) {
    if (!initialized_) return 0;
    const std::vector<int32_t> cand = table_.evict_candidates(budget);
    int32_t n = 0;
    for (int32_t slot : cand) {
        if (evict(slot)) ++n;
    }
    return n;
}

int32_t slot_cache::find_ready(int64_t expert) const {
    if (!initialized_) return -1;
    return table_.find_ready(expert);
}

// ─────────────────────────────────────────────────────────────────────────────
// refs (single source of truth: slot_table)
// ─────────────────────────────────────────────────────────────────────────────

ref_token slot_cache::add_ref(int32_t slot, uint64_t now) {
    if (!initialized_) return ref_token{};
    return table_.add_ref(slot, now);
}

bool slot_cache::release_ref(ref_token token) {
    return initialized_ && table_.release_ref(token);
}

ref_token slot_cache::add_io_ref(int32_t slot) {
    if (!initialized_) return ref_token{};
    return table_.add_io_ref(slot);
}

bool slot_cache::release_io_ref(ref_token token) {
    return initialized_ && table_.release_io_ref(token);
}

// ─────────────────────────────────────────────────────────────────────────────
// views
// ─────────────────────────────────────────────────────────────────────────────

int32_t slot_cache::capacity() const {
    return initialized_ ? table_.capacity() : 0;
}

int32_t slot_cache::usable_slots() const {
    return initialized_ ? table_.usable_slots() : 0;
}

int32_t slot_cache::allocatable_slots() const {
    return initialized_ ? table_.allocatable_slots() : 0;
}

backing_release_state slot_cache::release_state(slab_handle slab) const {
    const slab_record * rec = find_record(slab);
    return (initialized_ && rec) ? table_.release_state(rec->backing_id)
                                 : backing_release_state::none;
}

int32_t slot_cache::stuck_evicting() const {
    return initialized_ ? table_.stuck_evicting() : 0;
}

int32_t slot_cache::n_slots() const {
    return initialized_ ? table_.n_slots() : 0;
}

int32_t slot_cache::free_slots() const {
    return initialized_ ? table_.free_slots() : 0;
}

std::vector<uint64_t> slot_cache::valid_bitmap() const {
    std::vector<uint64_t> words;
    if (!initialized_) return words;
    const int32_t n = table_.n_slots();
    words.assign((size_t) ((n + 63) / 64), 0);
    for (int32_t i = 0; i < n; ++i) {
        if (!is_backed(table_.get(i).state)) continue;
        words[(size_t) (i / 64)] |= (uint64_t) 1 << (i % 64);
    }
    return words;
}

bool slot_cache::slab_info(slab_handle slab, slab_snapshot * out) const {
    const slab_record * rec = find_record(slab);
    if (!rec || !out) return false;
    out->handle = rec->handle;
    out->tag = rec->tag;
    out->first_slot = rec->first_slot;
    out->count = rec->count;
    out->bytes = rec->bytes;
    out->attached = rec->attached;
    out->refs = derived_refs(*rec, false);
    out->io_refs = derived_refs(*rec, true);
    out->ready_slots = 0;
    out->loading_slots = 0;
    out->empty_slots = 0;
    for (int32_t i = 0; i < rec->count; ++i) {
        switch (table_.get(rec->first_slot + i).state) {
            case slot_state::READY:    ++out->ready_slots; break;
            case slot_state::LOADING:  ++out->loading_slots; break;
            case slot_state::EMPTY:    ++out->empty_slots; break;
            default: break;
        }
    }
    return true;
}

std::vector<slab_snapshot> slot_cache::slabs() const {
    std::vector<slab_snapshot> out;
    out.reserve(slabs_.size());
    for (const auto & rec : slabs_) {
        slab_snapshot s;
        if (slab_info(rec.handle, &s)) out.push_back(s);
    }
    return out;
}

uint32_t slot_cache::refs_for_slab(slab_handle slab) const {
    const slab_record * rec = find_record(slab);
    return rec ? derived_refs(*rec, false) : 0;
}

uint32_t slot_cache::io_refs_for_slab(slab_handle slab) const {
    const slab_record * rec = find_record(slab);
    return rec ? derived_refs(*rec, true) : 0;
}

uint64_t slot_cache::binding_generation() const {
    return (initialized_ && ops_.binding_generation) ? ops_.binding_generation(ops_.self) : 0;
}

adapter_stats slot_cache::adapter_stats_snapshot() const {
    adapter_stats st;
    if (initialized_ && ops_.stats) ops_.stats(ops_.self, &st);
    return st;
}

} // namespace llama_moe
