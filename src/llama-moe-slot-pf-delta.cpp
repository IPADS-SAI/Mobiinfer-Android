// MoE slot runtime: shared zero-evict Prefill/Decode routes and pf_delta_pool
// management (allocation, borrowing, quiesced pre-graph map, async prealloc, slot resolution).

#include "llama-moe-slot-impl.h"

using namespace llama_moe_detail;

void llama_moe_slot_runtime::impl::sync_pf_dsp() {
    if (!pf_buffer_sync) return;
    std::vector<ggml_backend_buffer_t> candidates;
    candidates.reserve(1 + layers.size() * 4);
    if (pf_route_buf) {
        candidates.push_back(pf_route_buf.get());
    }
    for (const auto & st : layers) {
        if (!st.enabled) continue;
        for (const auto & b : st.bindings) {
            if (b.tensor && b.tensor->buffer) {
                candidates.push_back(b.tensor->buffer);
            }
        }
        for (const auto & b : st.dec_bindings) {
            if (b.tensor && b.tensor->buffer) {
                candidates.push_back(b.tensor->buffer);
            }
        }
    }
    llama_moe::sync_distinct_device_buffers(
        candidates,
        [](ggml_backend_buffer_t buf) { return ggml_backend_buffer_get_type(buf); },
        [&](ggml_backend_buffer_t buf) { pf_buffer_sync(buf); });
}



void llama_moe_slot_runtime::impl::reset_pf_delta_cursors() {
    if (!pf_shared_routes_active) return;
    std::lock_guard<std::mutex> dlock(pf_delta_mutex);
    for (auto & dg : pf_delta_groups) {
        for (auto & ledger : dg.ledgers) {
            ledger.reset_cursor();
        }
    }
}



void llama_moe_slot_runtime::impl::init_shared_pf_routes() {
    const bool stub_bank = shared_bank && model.moe_prefill_bank_slots() < n_slots;
    const bool want_zc = stub_bank || model.moe_shared_pf_dec_pool() || env.prefill_zero_copy;
    if (!want_zc || !shared_bank || direct_buft || first_moe_layer < 0) {
        return;
    }
    if (!chunk_paging || decode_window <= 0) {
        if (stub_bank) {
            throw std::runtime_error(
                "LLAMA_MOE_SHARED_PF_DEC_POOL=1 stub prefill bank requires active chunk_paging decode arenas");
        }
        return;
    }
    auto & first_st = layers[(size_t) first_moe_layer];
    if (first_st.bindings.empty() || !first_st.bindings.front().tensor ||
        !first_st.bindings.front().tensor->buffer) {
        if (stub_bank) {
            throw std::runtime_error("shared-pf-pool: first MoE layer has no prefill buffer");
        }
        return;
    }
    ggml_backend_buffer_type_t buft =
        ggml_backend_buffer_get_type(first_st.bindings.front().tensor->buffer);
    auto dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using wide_ok_fn     = bool (*)(ggml_backend_buffer_type_t);
    using bind_wide_fn   = bool (*)(ggml_tensor *, ggml_tensor *);
    using unbind_fn      = bool (*)(ggml_tensor *);
    using chunk_fd_fn    = int  (*)(ggml_backend_buffer_t);
    using buffer_sync_fn = bool (*)(ggml_backend_buffer_t);
    auto wide_ok   = reg ? (wide_ok_fn)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_wide_supported") : nullptr;
    auto bind_wide = reg ? (bind_wide_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_bind_wide") : nullptr;
    auto unbind    = reg ? (unbind_fn)      ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_unbind") : nullptr;
    auto cfd       = reg ? (chunk_fd_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_fd") : nullptr;
    auto bsync     = reg ? (buffer_sync_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_buffer_sync") : nullptr;
    if (!wide_ok || !wide_ok(buft) || !bind_wide || !unbind || !cfd || !bsync) {
        if (stub_bank) {
            throw std::runtime_error(
                "shared-pf-pool: stub prefill bank requires Hexagon wide chunk-route and buffer-sync backend procs");
        }
        return;
    }
    if (n_slots <= 0 || n_slots > 256 || n_slots < n_expert) {
        if (stub_bank) {
            throw std::runtime_error("shared-pf-pool: logical slot bank must cover all experts in 1..256");
        }
        return;
    }

    // Partition delta groups by buffer type (`buft`) so all layers on the same
    // device share ONE 2-bank owned raw-byte delta pool sized by `max(expert_stride)`.
    // On mixed-precision models (e.g. mixed Q2_0/Q2_K/Q3_K/Q5_K layers), keeping
    // separate owned delta pools per quant group multiplies peak temporary ION RAM
    // by the number of distinct layer quant tuples (~9x), causing LMK kills on 16 GB
    // devices even though only 1 layer per bank_id is ever active at once.
    // Typed Decode chunk_pool borrowing (`pool_gid >= 0`) remains strictly gated to
    // uniform groups where every layer shares identical quant geometry (PR #63).
    pf_delta_groups.clear();
    pf_delta_layer_group.assign(layers.size(), -1);
    for (size_t il = 0; il < layers.size(); ++il) {
        const auto & st = layers[il];
        if (!st.enabled) continue;
        if (st.bindings.size() != st.dec_bindings.size() || st.dec_overlaps_prefill ||
            st.bindings.empty() || !st.bindings.front().tensor || !st.bindings.front().tensor->buffer) {
            if (stub_bank) {
                throw std::runtime_error("shared-pf-pool: requires disjoint decode bindings for all MoE layers");
            }
            pf_delta_groups.clear();
            pf_delta_layer_group.clear();
            return;
        }
        ggml_backend_buffer_type_t lbuft = ggml_backend_buffer_get_type(st.bindings.front().tensor->buffer);
        if (!lbuft || !wide_ok(lbuft)) {
            if (stub_bank) {
                throw std::runtime_error("shared-pf-pool: layer buffer type does not support wide chunk routes");
            }
            pf_delta_groups.clear();
            pf_delta_layer_group.clear();
            return;
        }
        if (stub_bank && (!st.tiled.stride || st.pack_order.empty() || st.pack_order.size() > 4)) {
            throw std::runtime_error("shared-pf-pool: stub delta pool requires offline tiled weights for all MoE layers");
        }
        const int32_t pgid = pool_group_of(il);
        std::array<ggml_type, 4> ftypes{};
        std::array<size_t, 4>    fbytes{};
        const size_t n_fam = std::min<size_t>(st.pack_order.size(), 4);
        for (size_t i = 0; i < n_fam; ++i) {
            const auto & b = st.bindings[st.pack_order[i]];
            ftypes[i] = b.tensor ? b.tensor->type : GGML_TYPE_COUNT;
            fbytes[i] = b.tiled_bytes;
        }
        int32_t dgid = -1;
        for (size_t g = 0; g < pf_delta_groups.size(); ++g) {
            if (pf_delta_groups[g].buft == lbuft) {
                dgid = (int32_t) g;
                break;
            }
        }
        if (dgid < 0) {
            dgid = (int32_t) pf_delta_groups.size();
            pf_delta_group dg;
            dg.pool_gid      = pgid;
            dg.buft          = lbuft;
            dg.expert_stride = st.tiled.stride;
            dg.fam_types     = ftypes;
            dg.fam_bytes     = fbytes;
            dg.n_fam         = n_fam;
            pf_delta_groups.push_back(std::move(dg));
        } else {
            auto & dg = pf_delta_groups[(size_t) dgid];
            llama_moe::pf_delta_group_merge_layer(
                dg.pool_gid, dg.expert_stride, dg.n_fam,
                dg.fam_types.data(), dg.fam_bytes.data(),
                pgid, st.tiled.stride, n_fam,
                ftypes.data(), fbytes.data());
        }
        pf_delta_layer_group[il] = dgid;
    }

    pf_route_tables.clear();
    for (auto & st : layers) {
        if (!st.enabled) continue;
        for (auto & b : st.bindings) {
            if (b.tensor) {
                pf_route_tables.emplace(b.tensor, nullptr);
            }
        }
    }
    pf_route_ctx.reset(ggml_init({ ggml_tensor_overhead() * (1 + pf_route_tables.size()), nullptr, true }));
    if (!pf_route_ctx) throw std::bad_alloc();
    for (auto & kv : pf_route_tables) {
        kv.second = ggml_new_tensor_2d(pf_route_ctx.get(), GGML_TYPE_I32, 2, n_slots);
    }
    pf_route_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(pf_route_ctx.get(), buft));
    if (!pf_route_buf) throw std::bad_alloc();
    // Explicitly pin non-extended usage contract so routes remain regular 32-bit DSP buffers.
    ggml_backend_buffer_set_usage(pf_route_buf.get(), GGML_BACKEND_BUFFER_USAGE_ANY);
    for (auto & kv : pf_route_tables) {
        llama_moe::reset_pf_route_pairs((int32_t *) kv.second->data, (size_t) n_slots, stub_bank);
        if (!bind_wide(kv.first, kv.second)) {
            for (auto & done : pf_route_tables) {
                unbind(done.first);
            }
            pf_route_buf.reset();
            pf_route_ctx.reset();
            pf_route_tables.clear();
            pf_delta_groups.clear();
            pf_delta_layer_group.clear();
            if (stub_bank) {
                throw std::runtime_error("shared-pf-pool: failed to bind wide chunk routes");
            }
            return;
        }
    }
    for (auto & st : layers) {
        if (!st.enabled) continue;
        for (auto & b : st.bindings) {
            auto it = pf_route_tables.find(b.tensor);
            if (it != pf_route_tables.end()) {
                b.chunk_routes = it->second;
            }
        }
    }

    pf_chunk_fd             = cfd;
    pf_routes_unbind        = unbind;
    pf_buffer_sync          = bsync;
    pf_shared_routes_active = true;
    pf_delta_pool_active    = stub_bank;
    pf_delta_in_use.store(false, std::memory_order_release);
    pf_delta_chunk_slots    = std::max<int32_t>(1, chunk_slots > 0 ? chunk_slots : 32);
    if (pf_delta_pool_active && chunk_paging && pager && chunk_paging_pool_chunks_eff == 0) {
        // Reclaiming a growth chunk can increase the number of experts that
        // spill into delta. Size against the base window, once, before workers run.
        const auto targets = compute_pf_delta_target_chunks(/*base_only=*/true);
        for (size_t i = 0; i < targets.size(); ++i) {
            pf_delta_groups[i].base_target = targets[i];
        }
    }
    const size_t max_delta_stride = pf_delta_groups.empty() ? 0 : pf_delta_groups.front().expert_stride;
    const bool   uniform_delta_pool = !pf_delta_groups.empty() && pf_delta_groups.front().pool_gid >= 0;
    moe_log("shared-pf-pool: active routes=%zu (%.1f KiB) delta_pool=%d groups=%zu uniform=%d max_stride=%zu chunk_slots=%d banks=%d bank_slots=%d",
            pf_route_tables.size(), (double) ggml_backend_buffer_get_size(pf_route_buf.get()) / 1024.0,
            (int) pf_delta_pool_active, pf_delta_groups.size(), (int) uniform_delta_pool, max_delta_stride,
            (int) pf_delta_chunk_slots,
            (int) model.moe_prefill_banks(), (int) model.moe_prefill_bank_slots());
}



void llama_moe_slot_runtime::impl::clamp_pager_budget() {
    if (progressive_boot.pending()) progressive_boot.cancel();
    chunk_paging_budget_chunks = pager->resident_chunks();
    pager->set_budget(chunk_paging_budget_chunks);
}

// Both KV growth and temporary banks use the same owner transfer. The
// pager must not refill the donor slot on the next speculative tick.
std::shared_ptr<llama_physical::frame> llama_moe_slot_runtime::impl::borrow_frame(ggml_backend_buffer_type_t bt) {
    auto f = std::make_shared<llama_physical::frame>();
    f->requested_type = bt;
    f->verify = physical_verify;
    llama_physical::transfer_scope scope(capture_frame, *f);
    if (!release_window_slabs(1)) return {};
    clamp_pager_budget();
    GGML_ASSERT(f->buf && ggml_backend_buffer_get_type(f->buf) == bt);
    return f;
}

// Only at a synchronized prompt boundary. Borrow fully mapped chunks
// instead of asking the async allocator to pierce the soft watermark.
bool llama_moe_slot_runtime::impl::lend_prefill_banks(int32_t target) {
    auto & group = pf_delta_groups.front();
    const int count = target * int(group.ledgers.size());
    if (target <= 0 || !pf_chunk_fd || !group.buft ||
        group.expert_stride * size_t(pf_delta_chunk_slots) != window_unit) return false;

    // Avoid an eviction that grows the worst layer's temporary workspace.
    int minimum = pager->chunks_per_layer();
    for (int i = 0; i < pager->n_layers(); ++i) {
        minimum = std::min(minimum, pager->resident_chunks_in_layer(i));
    }
    if (pager->resident_chunks() - minimum * pager->n_layers() < count) return false;
    std::vector<std::shared_ptr<llama_physical::frame>> loans;
    loans.reserve(count);
    for (int i = 0; i < count; ++i) {
        auto f = borrow_frame(group.buft);
        if (!f) break;
        loans.push_back(f);
        if (pf_chunk_fd(f->buf) < 0) break;
    }
    if (int(loans.size()) != count || pf_chunk_fd(loans.back()->buf) < 0 ||
        compute_pf_delta_target_chunks().front() > target) {
        moe_log("physical bank fallback borrowed=%zu wanted=%d", loans.size(), count);
        for (auto & f : loans) {
            llama_physical::transfer_scope scope(return_frame, *f);
            restore_window_slabs(1);
            if (f->buf) drop_frame(*f);
        }
        return false;
    }
    // release_window_slabs drained all workers, preallocation and prior ledgers.
    std::lock_guard<std::mutex> lock(pf_delta_mutex);
    for (int i = 0; i < count; ++i) {
        auto & f = *loans[i];
        pf_delta_chunk dc;
        dc.home_layer = f.home_layer;
        dc.home_chunk = f.home_chunk;
        dc.buf = f.buf;
        dc.bytes = f.capacity;
        dc.fd = pf_chunk_fd(dc.buf);
        ggml_backend_buffer_set_usage(dc.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const int idx = int(pf_delta_owned.size());
        pf_delta_owned.push_back(dc);
        f.buf = nullptr;
        group.ledgers[i / target].chunks.push_back({false, idx, 0});
    }
    pf_delta_single_bank_requested.store(false, std::memory_order_release);
    pf_delta_single_bank_active.store(false, std::memory_order_release);
    pf_delta_in_use.store(true, std::memory_order_release);
    moe_log("physical banks borrowed=%d per_bank=%d resident=%d", count, target, pager->resident_chunks());
    return true;
}

size_t llama_moe_slot_runtime::impl::release_pf_delta_pool(bool recycle) {
    // Signal async prealloc cancel first, drain any in-flight prefill workers
    // that may be writing into delta chunks, then join the prealloc thread
    // BEFORE checking pf_delta_in_use so neither worker can race teardown or
    // leak chunks into Decode after an early return.
    pf_delta_prealloc_cancel.store(true, std::memory_order_release);
    drain_prefill_workers(true);
    join_pf_delta_prealloc(/*cancel=*/true);
    if (!pf_delta_pool_active) {
        return 0;
    }
    if (!pf_delta_in_use.load(std::memory_order_acquire)) {
        return 0;
    }
    // Synchronize DSP BEFORE returning borrowed chunks or unmapping/freeing owned
    // delta buffers so no in-flight HTP op can read an unmapped/reused buffer.
    sync_pf_dsp();

    std::lock_guard<std::mutex> dlock(pf_delta_mutex);
    size_t borrowed_returned = 0;
    {
        std::lock_guard<std::recursive_mutex> plock(chunk_pool_mutex);
        for (auto & dg : pf_delta_groups) {
            dg.prealloc_target = 0;
            for (auto & ledger : dg.ledgers) {
                for (const auto & ref : ledger.chunks) {
                    if (ref.borrowed && ref.pool_idx >= 0 && (size_t) ref.pool_idx < chunk_pool.size()) {
                        (void) chunk_pool_ledger.remove_pf_borrowed(ref.pool_idx);
                        chunk_pool_ledger.free.push_back(ref.pool_idx);
                        ++borrowed_returned;
                    }
                }
                ledger.reset_all();
            }
        }
        if (borrowed_returned > 0) {
            pool_check_invariants("pf-delta-release");
        }
    }
    size_t freed_chunks = 0;
    size_t freed_bytes  = 0;
    size_t quarantined  = 0;
    std::vector<pf_delta_chunk> keep_quarantined;
    for (auto & dc : pf_delta_owned) {
        if (!dc.buf) continue;
        if (dc.quarantined) {
            keep_quarantined.push_back(dc);
            ++quarantined;
            continue;
        }
        if (recycle && dc.home_layer >= 0) {
            auto f = std::make_shared<llama_physical::frame>();
            f->home_layer = dc.home_layer;
            f->home_chunk = dc.home_chunk;
            f->capacity = dc.bytes;
            f->buf = dc.buf;
            dc.buf = nullptr;
            frames.push_back(std::move(f));
            ++borrowed_returned;
            continue;
        }
        const auto procs = lookup_fixedva_procs(dc.buf);
        if (procs.ext_unmap && procs.ext_unmap(dc.buf)) {
            if (dc.home_layer >= 0) moe_log("physical release buf=%p bytes=%zu", (void *)dc.buf, dc.bytes);
            freed_bytes += dc.bytes;
            ++freed_chunks;
            ggml_backend_buffer_free(dc.buf);
            dc.buf = nullptr;
        } else {
            if (physical_mode) {
                llama_unified::quarantine_bank(dc.quarantined, dc.bytes, paging_quarantined_bytes, chunk_paging_alloc_blocked);
            } else {
                dc.quarantined = true;
            }
            keep_quarantined.push_back(dc);
            ++quarantined;
        }
    }
    pf_delta_owned = std::move(keep_quarantined);
    pf_delta_in_use.store(false, std::memory_order_release);
    pf_delta_single_bank_requested.store(false, std::memory_order_release);
    pf_delta_single_bank_active.store(false, std::memory_order_release);
    if (freed_chunks > 0 || borrowed_returned > 0 || quarantined > 0) {
        moe_log("shared-pf-pool: released delta_chunks=%zu (%.1f MiB) borrowed_returned=%zu quarantined=%zu "
                "zero_copy_hits=%llu (%.1f MiB) cold_fills=%llu delta_streamed=%llu",
                freed_chunks, (double) freed_bytes / (1024.0 * 1024.0),
                borrowed_returned, quarantined,
                (unsigned long long) pf_zero_copy_hits.load(std::memory_order_relaxed),
                (double) pf_zero_copy_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                (unsigned long long) pf_direct_cold_fills.load(std::memory_order_relaxed),
                (unsigned long long) pf_delta_streamed.load(std::memory_order_relaxed));
    }
    return freed_bytes;
}



void llama_moe_slot_runtime::impl::teardown_shared_pf_routes() {
    if (pf_shared_routes_active) {
        sync_pf_dsp();
    }
    release_pf_delta_pool();
    if (pf_routes_unbind) {
        for (const auto & kv : pf_route_tables) {
            pf_routes_unbind(kv.first);
        }
    }
    for (auto & st : layers) {
        for (auto & b : st.bindings) {
            b.chunk_routes = nullptr;
        }
    }
    pf_route_tables.clear();
    pf_delta_groups.clear();
    pf_delta_layer_group.clear();
    pf_route_buf.reset();
    pf_route_ctx.reset();
    pf_shared_routes_active = false;
    pf_delta_pool_active    = false;
    pf_delta_in_use.store(false, std::memory_order_release);
    pf_delta_single_bank_requested.store(false, std::memory_order_release);
    pf_delta_single_bank_active.store(false, std::memory_order_release);
}



// Resolve a Decode chunk slot into per-family (fd, byte_offset) route entries
// for zero-copy in-place prefill execution. Returns false if any family peer
// is unbacked or unmapped (caller falls back cleanly).
bool llama_moe_slot_runtime::impl::publish_pf_route_to_decode(layer_state & st, size_t il, int32_t logical_slot, int32_t dec_slot) {
    if (!pf_shared_routes_active || !pf_chunk_fd || il >= window_arenas.size() || !window_arenas[il]) {
        return false;
    }
    auto & arena = *window_arenas[il];
    struct route_pair {
        ggml_tensor * table;
        int32_t fd;
        int32_t off;
    };
    route_pair out[4];
    size_t n_out = 0;
    for (const auto & dst : st.bindings) {
        if (!dst.chunk_routes || !dst.entry || !dst.tiled_bytes ||
            logical_slot < 0 || logical_slot >= dst.chunk_routes->ne[1]) {
            return false;
        }
        auto src = std::find_if(st.dec_bindings.begin(), st.dec_bindings.end(),
            [&](const binding & b) { return b.entry == dst.entry; });
        if (src == st.dec_bindings.end() || src->tiled_bytes != dst.tiled_bytes) {
            return false;
        }
        const int fam_idx = (int) std::distance(st.dec_bindings.begin(), src);
        if (fam_idx < 0 || (size_t) fam_idx >= st.dec_bind_fams.size()) {
            return false;
        }
        const int fam_id = st.dec_bind_fams[(size_t) fam_idx];
        const std::vector<ggml_tensor *> * peers = nullptr;
        for (const auto & ke : arena.k8_entries) {
            if (ke.il == il && ke.fam == fam_id && ke.peers.size() == (size_t) k8_backings && ke.peers[0]) {
                peers = &ke.peers;
                break;
            }
        }
        if (!peers) return false;
        const int32_t per = (int32_t) (*peers)[0]->ne[2];
        if (per <= 0 || dec_slot < 0) return false;
        const int32_t g = dec_slot / per;
        const int32_t local = dec_slot % per;
        if (g < 0 || (size_t) g >= peers->size()) return false;
        ggml_tensor * peer = (*peers)[(size_t) g];
        if (!peer || !peer->buffer || !peer->data) return false;
        const int fd = pf_chunk_fd(peer->buffer);
        if (fd < 0) return false;
        const uintptr_t buf_base = (uintptr_t) ggml_backend_buffer_get_base(peer->buffer);
        const size_t buf_size = ggml_backend_buffer_get_size(peer->buffer);
        const size_t byte_off = (size_t) ((uintptr_t) peer->data - buf_base) +
                                (size_t) local * dst.tiled_bytes;
        if (byte_off + dst.tiled_bytes > buf_size || byte_off > (size_t) INT32_MAX) {
            return false;
        }
        if (n_out >= 4) return false;
        out[n_out++] = { dst.chunk_routes, fd, (int32_t) byte_off };
    }
    for (size_t i = 0; i < n_out; ++i) {
        auto * pair = (int32_t *) out[i].table->data + 2 * logical_slot;
        pair[0] = out[i].fd;
        pair[1] = out[i].off;
    }
    return true;
}



// Ensure `(dgid, bank_id)` grows by at most one delta chunk toward `target_chunks`.
// Lock hierarchy: pf_delta_alloc_mtx -> pf_delta_mutex -> chunk_pool_mutex.
// `ggml_backend_buft_alloc_buffer` + `ext_prepare` run under `pf_delta_alloc_mtx`
// WITHOUT holding `pf_delta_mutex`, so concurrent `resolve_pf_delta_slot_locked()`
// and fast-path `ensure_pf_delta_chunks()` on the other bank never block on ION map.
bool llama_moe_slot_runtime::impl::ensure_pf_delta_one_chunk(
        int32_t dgid, int bank_id, int32_t target_chunks,
        int64_t safety_floor_kb, bool allow_borrow,
        const std::atomic<bool> * cancel_flag,
        bool * allocated_new, bool * mem_stopped,
        bool caller_may_sync_dsp,
        bool * refused_in_flight, int64_t * stopped_avail_kb) {
    if (allocated_new)     *allocated_new     = false;
    if (mem_stopped)       *mem_stopped       = false;
    if (refused_in_flight) *refused_in_flight = false;
    if (dgid < 0 || (size_t) dgid >= pf_delta_groups.size() ||
        bank_id < 0 || bank_id >= 2 || pf_delta_chunk_slots <= 0 || target_chunks <= 0) {
        return false;
    }

    std::lock_guard<std::mutex> alock(pf_delta_alloc_mtx);
    if (physical_mode && paging_quarantined_bytes) return false;
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        return false;
    }
    ggml_backend_buffer_type_t buft = nullptr;
    size_t bytes = 0;
    {
        std::lock_guard<std::mutex> dlock(pf_delta_mutex);
        auto & dg = pf_delta_groups[(size_t) dgid];
        auto & ledger = dg.ledgers[(size_t) bank_id];
        if ((int32_t) ledger.chunks.size() >= target_chunks) {
            return true;
        }
        if (!dg.buft || dg.expert_stride == 0) {
            return false;
        }
        // 1. Prefer borrowing an idle, unbound, group-matched Decode chunk_pool entry (0 alloc, 0 mmap).
        if (allow_borrow && dg.pool_gid >= 0 && !chunk_pool.empty()) {
            std::lock_guard<std::recursive_mutex> plock(chunk_pool_mutex);
            for (size_t fi = chunk_pool_ledger.free.size(); fi > 0; --fi) {
                const int32_t idx = chunk_pool_ledger.free[fi - 1];
                if (idx < 0 || (size_t) idx >= chunk_pool.size()) continue;
                const auto & pc = chunk_pool[(size_t) idx];
                if (pc.group == dg.pool_gid &&
                    pc.buf && !pc.unmapped_only && !pc.unmap_failed &&
                    (!pc.slots || pc.slots->bindings == 0) &&
                    pc.tensors[0] && pc.tensors[0]->ne[2] >= pf_delta_chunk_slots &&
                    pf_chunk_fd && pf_chunk_fd(pc.buf) >= 0) {
                    chunk_pool_ledger.free.erase(chunk_pool_ledger.free.begin() + (ptrdiff_t) (fi - 1));
                    chunk_pool_ledger.push_pf_borrowed(idx);
                    pool_check_invariants("pf-delta-borrow");
                    ledger.chunks.push_back({ /*borrowed=*/true, idx, dg.pool_gid });
                    pf_delta_in_use.store(true, std::memory_order_release);
                    return true;
                }
            }
        }
        buft  = dg.buft;
        bytes = (size_t) pf_delta_chunk_slots * dg.expert_stride;
        if (physical_mode) {
            // pf_delta_alloc_mtx serializes the check through publication of
            // the new chunk. Borrowed pager mappings need no extra charge.
            size_t mapped = 0;
            for (const auto & chunk : pf_delta_owned) {
                if (chunk.buf) mapped += chunk.bytes;
            }
            if (!window_banks.allows(mapped, bytes, bank_id != 0)) {
                if (mem_stopped) *mem_stopped = true;
                moe_log("unified-bank denied bank=%d mapped=%zu chunk=%zu limit=%zu",
                        bank_id, mapped, bytes, window_banks.capacity);
                return false;
            }
        }
    }

    if (bytes == 0) {
        return false;
    }
    // Enforce htp_iface.idl's quiesced-queue contract before allocating and
    // calling ext_prepare() (synchronous FastRPC htp_iface_mmap_extended).
    // Note: Step 1 above (borrowing an already-mapped Decode chunk) performs
    // zero FastRPC/mmap and stays safe regardless of graph state.
    const auto ext_action = llama_moe::decide_pf_delta_ext_map_action(
        pf_delta_graph_in_flight, caller_may_sync_dsp);
    if (ext_action == llama_moe::pf_delta_ext_map_action::refuse) {
        if (refused_in_flight) *refused_in_flight = true;
        moe_log("shared-pf-pool: deferred async ext_prepare while HTP graph in flight "
                "(dgid=%d bank=%d target_chunks=%d); handing off to main thread",
                (int) dgid, bank_id, (int) target_chunks);
        return false;
    }
    if (safety_floor_kb > 0) {
        const int64_t chunk_kb = (int64_t) ((bytes + 1023) / 1024);
        const int64_t avail_kb = pressure_read_avail_kb();
        if (!llama_moe::pf_delta_prealloc_mem_allows(avail_kb, safety_floor_kb, chunk_kb)) {
            if (mem_stopped) *mem_stopped = true;
            if (stopped_avail_kb) *stopped_avail_kb = avail_kb;
            return false;
        }
    }
    if (ext_action == llama_moe::pf_delta_ext_map_action::sync_then_map) {
        sync_pf_dsp();
    }

    // 2. Allocate + ext_prepare one temporary delta chunk outside pf_delta_mutex (freed on Decode).
    pf_delta_chunk dc;
    dc.group_id = dgid;
    dc.buf = ggml_backend_buft_alloc_buffer(buft, bytes);
    if (!dc.buf) {
        return false;
    }
    dc.bytes = ggml_backend_buffer_get_size(dc.buf);
    ggml_backend_buffer_set_usage(dc.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const auto procs = lookup_fixedva_procs(dc.buf);
    if (!procs.ext_prepare || !procs.ext_prepare(dc.buf)) {
        if (!procs.ext_unmap || !procs.ext_unmap(dc.buf)) {
            if (physical_mode) {
                llama_unified::quarantine_bank(dc.quarantined, dc.bytes, paging_quarantined_bytes, chunk_paging_alloc_blocked);
            } else {
                dc.quarantined = true;
            }
            std::lock_guard<std::mutex> dlock(pf_delta_mutex);
            pf_delta_owned.push_back(dc);
            pf_delta_in_use.store(true, std::memory_order_release);
        } else {
            ggml_backend_buffer_free(dc.buf);
        }
        return false;
    }
    dc.fd = pf_chunk_fd ? pf_chunk_fd(dc.buf) : -1;
    if (dc.fd < 0) {
        if (!procs.ext_unmap || !procs.ext_unmap(dc.buf)) {
            if (physical_mode) {
                llama_unified::quarantine_bank(dc.quarantined, dc.bytes, paging_quarantined_bytes, chunk_paging_alloc_blocked);
            } else {
                dc.quarantined = true;
            }
            std::lock_guard<std::mutex> dlock(pf_delta_mutex);
            pf_delta_owned.push_back(dc);
            pf_delta_in_use.store(true, std::memory_order_release);
        } else {
            ggml_backend_buffer_free(dc.buf);
        }
        return false;
    }
    {
        std::lock_guard<std::mutex> dlock(pf_delta_mutex);
        const int32_t owned_idx = (int32_t) pf_delta_owned.size();
        pf_delta_owned.push_back(dc);
        pf_delta_groups[(size_t) dgid].ledgers[(size_t) bank_id].chunks.push_back(
            { /*borrowed=*/false, owned_idx, dgid });
        pf_delta_in_use.store(true, std::memory_order_release);
    }
    if (allocated_new) *allocated_new = true;
    return true;
}

int llama_moe_slot_runtime::impl::effective_pf_delta_bank(size_t il) const {
    if (pf_delta_single_bank_active.load(std::memory_order_acquire)) {
        return 0;
    }
    const int n_banks = std::max<int>(1, model.moe_prefill_banks());
    return (n_banks > 1) ? ((int) il % n_banks) : 0;
}

void llama_moe_slot_runtime::impl::maybe_activate_pf_delta_single_bank() {
    if (!pf_delta_pool_active ||
        !pf_delta_single_bank_requested.load(std::memory_order_acquire) ||
        pf_delta_single_bank_active.load(std::memory_order_acquire)) {
        return;
    }
    // Cancel and join any background delta prealloc thread BEFORE taking
    // pf_delta_mutex or mutating ledgers, and synchronize DSP so Bank 1's
    // already-allocated chunks are 100% idle before Bank 0 adopts them.
    join_pf_delta_prealloc(/*cancel=*/true);
    sync_pf_dsp();
    size_t adopted_total = 0;
    {
        std::lock_guard<std::mutex> dlock(pf_delta_mutex);
        for (auto & dg : pf_delta_groups) {
            adopted_total += dg.ledgers[0].adopt_chunks_from(dg.ledgers[1]);
            dg.ledgers[0].reset_cursor();
        }
        pf_delta_single_bank_active.store(true, std::memory_order_release);
    }
    moe_log("shared-pf-pool: collapsed to single-bank delta mode under low memory (adopted_bank1_chunks=%zu)",
            adopted_total);
}

// Ensure `(dgid, bank_id)` has enough delta chunks for slots [0, need_slots),
// borrowing idle group-matched chunks from chunk_pool_ledger.free before allocating temp chunks.
bool llama_moe_slot_runtime::impl::ensure_pf_delta_chunks(
        int32_t dgid, int bank_id, int32_t need_slots, bool allow_dsp_sync,
        bool * refused_in_flight, llama_moe_prefill_error & memory) {
    if (refused_in_flight) *refused_in_flight = false;
    if (dgid < 0 || (size_t) dgid >= pf_delta_groups.size() ||
        bank_id < 0 || bank_id >= 2 || pf_delta_chunk_slots <= 0) {
        return false;
    }
    const int32_t need_chunks = (need_slots <= 0)
        ? 0
        : llama_moe::pf_delta_bank_ledger::required_chunks_for_slot(need_slots - 1, pf_delta_chunk_slots);
    if (need_chunks <= 0) {
        return true;
    }
    // Fast path: already backed (e.g. preallocated or steady-state chunk reuse) -> never touches pf_delta_alloc_mtx.
    size_t chunk_bytes = 0;
    {
        std::lock_guard<std::mutex> dlock(pf_delta_mutex);
        const auto & dg = pf_delta_groups[(size_t) dgid];
        if ((int32_t) dg.ledgers[(size_t) bank_id].chunks.size() >= need_chunks) {
            return true;
        }
        chunk_bytes = (size_t) pf_delta_chunk_slots * dg.expert_stride;
    }
    const int64_t eff_shrink_low_kb = effective_pf_delta_shrink_low_kb();
    const int64_t soft_floor_kb = llama_moe::pf_delta_prealloc_safety_floor_kb(
        chunk_paging_grow_floor_kb,
        eff_shrink_low_kb);
    const int64_t hard_floor_kb = llama_moe::pf_delta_sync_hard_floor_kb(
        chunk_paging_grow_floor_kb,
        eff_shrink_low_kb);
    const int64_t chunk_kb = (int64_t) ((chunk_bytes + 1023) / 1024);

    for (;;) {
        int32_t bank1_chunks  = 0;
        int32_t target_chunks = need_chunks;
        {
            std::lock_guard<std::mutex> dlock(pf_delta_mutex);
            const auto & dg = pf_delta_groups[(size_t) dgid];
            if ((int32_t) dg.ledgers[(size_t) bank_id].chunks.size() >= need_chunks) {
                return true;
            }
            bank1_chunks  = (int32_t) dg.ledgers[1].chunks.size();
            target_chunks = std::max<int32_t>(need_chunks, dg.prealloc_target);
        }
        if (chunk_kb > 0 && !pf_delta_single_bank_requested.load(std::memory_order_acquire)) {
            const int64_t avail_kb = pressure_read_avail_kb();
            const bool collapse = env.prefill_delta_interleaved
                ? llama_moe::pf_delta_sync_should_collapse(
                      bank1_chunks, target_chunks, avail_kb, soft_floor_kb, hard_floor_kb, chunk_kb)
                : llama_moe::pf_delta_should_collapse_single_bank(avail_kb, soft_floor_kb, chunk_kb);
            if (collapse) {
                pf_delta_single_bank_requested.store(true, std::memory_order_release);
            }
        }
        bool allocated_new     = false;
        bool mem_stopped       = false;
        bool refused_mid_graph = false;
        int64_t avail_kb = -1;
        if (!ensure_pf_delta_one_chunk(dgid, bank_id, need_chunks,
                                       hard_floor_kb, /*allow_borrow=*/true,
                                       nullptr, &allocated_new, &mem_stopped,
                                       allow_dsp_sync, &refused_mid_graph, &avail_kb)) {
            if (refused_mid_graph && refused_in_flight) {
                *refused_in_flight = true;
            }
            if (mem_stopped) {
                pf_delta_single_bank_requested.store(true, std::memory_order_release);
                if (avail_kb > 0) {
                    memory.available_mib = int32_t(avail_kb / 1024);
                    memory.reserve_mib = int32_t(hard_floor_kb / 1024);
                    memory.chunk_mib = int32_t((chunk_kb + 1023) / 1024);
                }
                moe_log("shared-pf-pool: sync delta alloc stopped by low-memory floor "
                        "(dgid=%d bank=%d need_chunks=%d avail=%.1fMiB floor=%.1fMiB chunk=%.1fMiB)",
                        (int) dgid, bank_id, (int) need_chunks,
                        (double) avail_kb / 1024.0, (double) hard_floor_kb / 1024.0,
                        (double) chunk_kb / 1024.0);
            }
            return false;
        }
    }
}

std::vector<int32_t> llama_moe_slot_runtime::impl::compute_pf_delta_target_chunks(
        bool base_only, int n_banks, int32_t n_rows) const {
    std::vector<int32_t> targets(pf_delta_groups.size(), 0);
    if (!pf_delta_pool_active || pf_delta_groups.empty() || pf_delta_chunk_slots <= 0 || n_expert <= 0) {
        return targets;
    }
    std::vector<std::vector<int32_t>> layer_targets(pf_delta_groups.size());
    std::vector<int32_t> min_resident_dec(pf_delta_groups.size(), INT32_MAX);
    const bool verify_slot = verify_slot_enabled();
    for (size_t il = 0; il < layers.size(); ++il) {
        const auto & st = layers[il];
        if (!st.enabled || il >= pf_delta_layer_group.size()) continue;
        const int32_t dgid = pf_delta_layer_group[il];
        if (dgid < 0 || (size_t) dgid >= pf_delta_groups.size()) continue;
        auto dec_reuse_ctx = make_prefill_dec_ram_hit_ctx(st, /*window_mode=*/false);
        dec_reuse_ctx.hybrid_prefill_reuse = false;
        dec_reuse_ctx.feature_enabled = true;
        const bool allow_cold_fill =
            llama_moe::prefill_dec_ram_hit_eligible(dec_reuse_ctx) &&
            st.tiled.stride > 0 &&
            !verify_slot;
        int32_t backed_dec_cache = 0;
        if (allow_cold_fill) {
            const int32_t dec_cache_cap = std::max<int32_t>(0, st.window_width - prefetch_slots);
            if (base_only) {
                const int32_t base_width = pager->base_chunks() * chunk_slots;
                backed_dec_cache = std::min(dec_cache_cap, std::max(0, base_width - prefetch_slots));
            } else {
                for (int32_t s = 0; s < dec_cache_cap; ++s) {
                    if ((!st.manager || st.manager->is_backed(s)) && st.window_slot_backed(s)) {
                        ++backed_dec_cache;
                    }
                }
            }
        }
        const int32_t chunks = llama_moe::compute_pf_delta_layer_target_chunks(
            n_expert, backed_dec_cache, allow_cold_fill, pf_delta_chunk_slots);
        layer_targets[(size_t) dgid].push_back(chunks);
        if (chunks > 0) {
            min_resident_dec[(size_t) dgid] = std::min(min_resident_dec[(size_t) dgid], backed_dec_cache);
        }
    }
    const int32_t top_k = model.hparams.n_expert_used;
    for (size_t dgid = 0; dgid < pf_delta_groups.size(); ++dgid) {
        const int32_t res_slots = (min_resident_dec[dgid] == INT32_MAX) ? 0 : min_resident_dec[dgid];
        targets[dgid] = llama_moe::pf_delta_prealloc_bank_target(
            layer_targets[dgid], n_banks, pf_delta_chunk_slots, n_rows, top_k, n_expert, res_slots);
    }
    return targets;
}

int64_t llama_moe_slot_runtime::impl::effective_pf_delta_shrink_low_kb() const {
    const int64_t prealloc_reserve_kb = llama_moe::chunk_pager::resolve_prealloc_reserve_kib(
        chunk_paging_grow_high_explicit,
        chunk_paging_watermarks.grow_high_kb,
        chunk_paging_shrink_low_explicit,
        chunk_paging_watermarks.shrink_low_kb);
    return llama_moe::pf_delta_effective_shrink_low_kb(
        chunk_paging_shrink_low_explicit,
        chunk_paging_watermarks.shrink_low_kb,
        prealloc_reserve_kb);
}

void llama_moe_slot_runtime::impl::prepare_pf_delta_for_graph(bool is_prefill, int32_t n_rows) {
    const bool prealloc_running = pf_delta_prealloc_active.load(std::memory_order_acquire);
    const auto plan = llama_moe::decide_pf_delta_graph_entry(
        pf_delta_pool_active, is_prefill, prealloc_running);
    if (plan.join_prealloc) {
        join_pf_delta_prealloc(/*cancel=*/plan.cancel_prealloc);
    }
    if (plan.sync_and_premap) {
        // When workers are idle and single-bank collapse was already requested,
        // adopt Bank 1 chunks into Bank 0 before checking Bank 0 deficit.
        if (!prefill_pf_first_layer_primed &&
            !prefill_pf_has_state.load(std::memory_order_acquire) &&
            pf_delta_single_bank_requested.load(std::memory_order_acquire) &&
            !pf_delta_single_bank_active.load(std::memory_order_acquire)) {
            maybe_activate_pf_delta_single_bank();
        }
        const bool single_bank_req = pf_delta_single_bank_requested.load(std::memory_order_acquire);
        const int n_banks = single_bank_req
            ? 1
            : std::min<int>(2, std::max<int>(1, model.moe_prefill_banks()));
        const bool interleaved = env.prefill_delta_interleaved && n_banks > 1;
        auto targets = compute_pf_delta_target_chunks(
            /*base_only=*/false, interleaved ? n_banks : 1,
            llama_moe::pf_delta_resolve_target_rows(interleaved, env.pf_delta_retain, n_rows));
        bool any_deficit = false;
        {
            std::lock_guard<std::mutex> dlock(pf_delta_mutex);
            for (size_t dgid = 0; dgid < targets.size(); ++dgid) {
                pf_delta_groups[dgid].prealloc_target = targets[dgid];
            }
            for (int bank_id = 0; bank_id < n_banks && !any_deficit; ++bank_id) {
                for (size_t dgid = 0; dgid < targets.size(); ++dgid) {
                    const int32_t have = (int32_t) pf_delta_groups[dgid].ledgers[(size_t) bank_id].chunks.size();
                    if (llama_moe::pf_delta_prealloc_deficit(have, targets[dgid]) > 0) {
                        any_deficit = true;
                        break;
                    }
                }
            }
        }
        if (any_deficit) {
            // Quiesce HTP dspqueue BEFORE any synchronous FastRPC
            // htp_iface_mmap_extended() call (htp_iface.idl contract).
            sync_pf_dsp();
            {
                std::lock_guard<std::mutex> alock(pf_delta_alloc_mtx);
                pf_delta_graph_in_flight = false;
            }
            const int64_t eff_shrink_low_kb = effective_pf_delta_shrink_low_kb();
            const int64_t soft_floor_kb = llama_moe::pf_delta_prealloc_safety_floor_kb(
                chunk_paging_grow_floor_kb,
                eff_shrink_low_kb);
            const int64_t hard_floor_kb = llama_moe::pf_delta_sync_hard_floor_kb(
                chunk_paging_grow_floor_kb,
                eff_shrink_low_kb);
            const int64_t t0 = now_ns();
            int32_t alloc_n = 0;
            size_t  alloc_bytes = 0;
            bool    stopped_mem = false;
            bool    soft_capped = false;
            bool    bank0_hard_stopped = false;
            if (!interleaved) {
                // Default policy (dev + #591): back Bank 0 completely down to hard_floor_kb
                // before optional Bank 1 under soft_floor_kb, collapsing cleanly on low RAM.
                for (int bank_id = 0; bank_id < n_banks; ++bank_id) {
                    if (bank_id > 0 && pf_delta_single_bank_requested.load(std::memory_order_acquire)) {
                        break;
                    }
                    const int64_t floor_kb = (bank_id == 0) ? hard_floor_kb : soft_floor_kb;
                    for (size_t dgid = 0; dgid < targets.size(); ++dgid) {
                        const int32_t want = targets[dgid];
                        if (want <= 0) continue;
                        const size_t chunk_bytes =
                            (size_t) pf_delta_chunk_slots * pf_delta_groups[dgid].expert_stride;
                        const int64_t chunk_kb = (int64_t) ((chunk_bytes + 1023) / 1024);
                        for (int32_t iter = 0; iter < want; ++iter) {
                            {
                                std::lock_guard<std::mutex> dlock(pf_delta_mutex);
                                if ((int32_t) pf_delta_groups[dgid].ledgers[(size_t) bank_id].chunks.size() >= want) {
                                    break;
                                }
                            }
                            if (bank_id == 0 && chunk_kb > 0 &&
                                !pf_delta_single_bank_requested.load(std::memory_order_acquire)) {
                                const int64_t avail_kb = pressure_read_avail_kb();
                                if (llama_moe::pf_delta_should_collapse_single_bank(
                                        avail_kb, soft_floor_kb, chunk_kb)) {
                                    pf_delta_single_bank_requested.store(true, std::memory_order_release);
                                }
                            }
                            bool made_new = false;
                            bool mem_stop = false;
                            if (!ensure_pf_delta_one_chunk(
                                    (int32_t) dgid, bank_id, want,
                                    floor_kb, /*allow_borrow=*/true,
                                    nullptr, &made_new, &mem_stop,
                                    /*caller_may_sync_dsp=*/false)) {
                                if (mem_stop) {
                                    stopped_mem = true;
                                    pf_delta_single_bank_requested.store(true, std::memory_order_release);
                                }
                                break;
                            }
                            if (made_new) {
                                ++alloc_n;
                                alloc_bytes += chunk_bytes;
                            }
                        }
                        if (bank_id > 0 && pf_delta_single_bank_requested.load(std::memory_order_acquire)) {
                            break;
                        }
                    }
                }
            } else {
                // Opt-in LLAMA_MOE_PREFILL_DELTA_INTERLEAVED=1: interleave Bank 0 and Bank 1
                // (1+1 -> 2+2 -> ...) toward the target derived from actual layer demand.
                // If soft_floor_kb stops pre-mapping after Bank 1 has >= ceil(target/2) chunks,
                // keep dual-bank active cleanly; otherwise collapse to single-bank, adopt Bank 1's
                // chunks into Bank 0, and top up Bank 0 down to hard_floor_kb while quiesced.
                int32_t max_want = 0;
                for (int32_t w : targets) {
                    if (w > max_want) max_want = w;
                }
                for (int32_t iter = 0; iter < max_want && !stopped_mem && !soft_capped; ++iter) {
                    for (int bank_id = 0; bank_id < n_banks; ++bank_id) {
                        if (bank_id > 0 && pf_delta_single_bank_requested.load(std::memory_order_acquire)) {
                            continue;
                        }
                        const bool speculative_dual_extra =
                            (iter >= 1 && !pf_delta_single_bank_requested.load(std::memory_order_acquire));
                        const int64_t floor_kb = (bank_id == 0 && !speculative_dual_extra) ? hard_floor_kb : soft_floor_kb;
                        for (size_t dgid = 0; dgid < targets.size(); ++dgid) {
                            const int32_t want = targets[dgid];
                            if (want <= iter) continue;
                            const size_t chunk_bytes =
                                (size_t) pf_delta_chunk_slots * pf_delta_groups[dgid].expert_stride;
                            int32_t cur_chunks   = 0;
                            int32_t bank1_chunks = 0;
                            {
                                std::lock_guard<std::mutex> dlock(pf_delta_mutex);
                                const auto & dg = pf_delta_groups[dgid];
                                cur_chunks   = (int32_t) dg.ledgers[(size_t) bank_id].chunks.size();
                                bank1_chunks = (int32_t) dg.ledgers[1].chunks.size();
                            }
                            if (cur_chunks > iter) {
                                continue;
                            }
                            bool made_new = false;
                            bool mem_stop = false;
                            if (!ensure_pf_delta_one_chunk(
                                    (int32_t) dgid, bank_id, iter + 1,
                                    floor_kb, /*allow_borrow=*/true,
                                    nullptr, &made_new, &mem_stop,
                                    /*caller_may_sync_dsp=*/false)) {
                                if (mem_stop) {
                                    const bool bank0_hard = (bank_id == 0 && !speculative_dual_extra);
                                    if (bank0_hard) {
                                        bank0_hard_stopped = true;
                                    }
                                    if (!llama_moe::pf_delta_bank_prealloc_should_collapse(
                                            bank1_chunks, want, bank0_hard)) {
                                        soft_capped = true;
                                    } else {
                                        stopped_mem = true;
                                        pf_delta_single_bank_requested.store(true, std::memory_order_release);
                                    }
                                }
                                break;
                            }
                            if (made_new) {
                                ++alloc_n;
                                alloc_bytes += chunk_bytes;
                            }
                        }
                        if (stopped_mem || soft_capped) {
                            break;
                        }
                    }
                }
            }
            if (!prefill_pf_first_layer_primed &&
                !prefill_pf_has_state.load(std::memory_order_acquire) &&
                pf_delta_single_bank_requested.load(std::memory_order_acquire) &&
                !pf_delta_single_bank_active.load(std::memory_order_acquire)) {
                maybe_activate_pf_delta_single_bank();
            }
            // In opt-in interleaved mode, if dual-bank pre-mapping collapsed to single-bank
            // under soft_floor_kb, Bank 0 has already adopted Bank 1's chunks; finish backing
            // Bank 0 up to the single-bank target down to hard_floor_kb while HTP is quiesced.
            if (interleaved && !bank0_hard_stopped &&
                pf_delta_single_bank_active.load(std::memory_order_acquire)) {
                const auto single_targets = compute_pf_delta_target_chunks(/*base_only=*/false, /*n_banks=*/1, n_rows);
                {
                    std::lock_guard<std::mutex> dlock(pf_delta_mutex);
                    for (size_t dgid = 0; dgid < single_targets.size(); ++dgid) {
                        pf_delta_groups[dgid].prealloc_target = single_targets[dgid];
                    }
                }
                bool single_mem_stopped = false;
                for (size_t dgid = 0; dgid < single_targets.size() && !single_mem_stopped; ++dgid) {
                    const int32_t want = single_targets[dgid];
                    const size_t chunk_bytes =
                        (size_t) pf_delta_chunk_slots * pf_delta_groups[dgid].expert_stride;
                    for (;;) {
                        int32_t cur_chunks = 0;
                        {
                            std::lock_guard<std::mutex> dlock(pf_delta_mutex);
                            cur_chunks = (int32_t) pf_delta_groups[dgid].ledgers[0].chunks.size();
                        }
                        if (cur_chunks >= want) {
                            break;
                        }
                        bool made_new = false;
                        bool mem_stop = false;
                        if (!ensure_pf_delta_one_chunk(
                                (int32_t) dgid, /*bank_id=*/0, cur_chunks + 1,
                                hard_floor_kb, /*allow_borrow=*/true,
                                nullptr, &made_new, &mem_stop,
                                /*caller_may_sync_dsp=*/false)) {
                            if (mem_stop) {
                                single_mem_stopped = true;
                            }
                            break;
                        }
                        if (made_new) {
                            ++alloc_n;
                            alloc_bytes += chunk_bytes;
                        }
                    }
                }
            }
            if (alloc_n > 0 || stopped_mem) {
                moe_log("shared-pf-pool: quiesced pre-graph delta map chunks=%d (%.1f MiB) in %.1f ms (mem_stopped=%d soft_capped=%d single_bank=%d)",
                        (int) alloc_n, (double) alloc_bytes / (1024.0 * 1024.0),
                        (double) (now_ns() - t0) / 1e6,
                        (int) stopped_mem, (int) soft_capped,
                        (int) pf_delta_single_bank_requested.load(std::memory_order_acquire));
            }
        }
    }
    if (plan.mark_graph_in_flight) {
        // Barrier under pf_delta_alloc_mtx: ensures any Layer-0 prefill worker
        // already inside ext_prepare() finishes BEFORE graph_compute() submits
        // ops onto HTP dspqueue, and blocks background workers from calling
        // htp_iface_mmap_extended() while the graph is in flight.
        std::lock_guard<std::mutex> alock(pf_delta_alloc_mtx);
        pf_delta_graph_in_flight = true;
    }
}

void llama_moe_slot_runtime::impl::join_pf_delta_prealloc(bool cancel) {
    if (cancel) {
        pf_delta_prealloc_cancel.store(true, std::memory_order_release);
    }
    if (!pf_delta_prealloc_active.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lk(pf_delta_prealloc_mtx);
    if (pf_delta_prealloc_thread.joinable()) {
        pf_delta_prealloc_thread.join();
    }
    pf_delta_prealloc_active.store(false, std::memory_order_release);
}

void llama_moe_slot_runtime::impl::prealloc_pf_delta_pool_async(int32_t n_rows) {
    if (!env.prefill_delta_prealloc || !pf_delta_pool_active ||
        pf_delta_groups.empty() || pf_delta_chunk_slots <= 0 ||
        n_expert <= 0 || !prefill_pf_active()) {
        return;
    }
    const int n_banks = pf_delta_single_bank_requested.load(std::memory_order_acquire)
        ? 1
        : std::min<int>(2, std::max<int>(1, model.moe_prefill_banks()));
    const bool interleaved = env.prefill_delta_interleaved && n_banks > 1;
    std::vector<int32_t> target_chunks_by_group = compute_pf_delta_target_chunks(
        /*base_only=*/false, interleaved ? n_banks : 1,
        llama_moe::pf_delta_resolve_target_rows(interleaved, env.pf_delta_retain, n_rows));
    bool any_needed = false;
    for (int32_t chunks : target_chunks_by_group) {
        if (chunks > 0) {
            any_needed = true;
            break;
        }
    }
    if (!any_needed) {
        return;
    }

    bool any_deficit = false;
    {
        std::lock_guard<std::mutex> dlock(pf_delta_mutex);
        for (size_t dgid = 0; dgid < target_chunks_by_group.size(); ++dgid) {
            pf_delta_groups[dgid].prealloc_target = target_chunks_by_group[dgid];
        }
        for (int bank_id = 0; bank_id < n_banks && !any_deficit; ++bank_id) {
            for (size_t dgid = 0; dgid < target_chunks_by_group.size(); ++dgid) {
                const int32_t have = (int32_t) pf_delta_groups[dgid].ledgers[(size_t) bank_id].chunks.size();
                if (llama_moe::pf_delta_prealloc_deficit(have, target_chunks_by_group[dgid]) > 0) {
                    any_deficit = true;
                    break;
                }
            }
        }
    }
    if (!any_deficit) {
        return;
    }

    // Temporary prefill delta chunks are freed on Decode Step 1, so guard against
    // LMK pressure using both chunk_paging_grow_floor_kb and the effective
    // shrink_low watermark (1200 MiB default matching chunk_paging prealloc).
    const int64_t safety_floor_kb = llama_moe::pf_delta_prealloc_safety_floor_kb(
        chunk_paging_grow_floor_kb,
        effective_pf_delta_shrink_low_kb());

    std::lock_guard<std::mutex> lk(pf_delta_prealloc_mtx);
    if (pf_delta_prealloc_thread.joinable()) {
        pf_delta_prealloc_cancel.store(true, std::memory_order_release);
        pf_delta_prealloc_thread.join();
    }
    pf_delta_prealloc_cancel.store(false, std::memory_order_release);
    pf_delta_prealloc_active.store(true, std::memory_order_release);
    try {
        pf_delta_prealloc_thread = std::thread([this, targets = std::move(target_chunks_by_group), safety_floor_kb, interleaved]() {
            const int64_t t0 = now_ns();
            int32_t alloc_n = 0;
            size_t  alloc_bytes = 0;
            bool stopped_mem = false;
            const int n_banks = pf_delta_single_bank_requested.load(std::memory_order_acquire)
                ? 1
                : std::min<int>(2, std::max<int>(1, model.moe_prefill_banks()));
            if (!interleaved) {
                // Default policy (dev + #591): allocate Bank 0 completely before Bank 1 so
                // Layer 0 starts UFS I/O immediately while Bank 1 finishes behind Layer 0 I/O.
                for (int bank_id = 0; bank_id < n_banks && !stopped_mem; ++bank_id) {
                    for (size_t dgid = 0; dgid < targets.size() && !stopped_mem; ++dgid) {
                        const int32_t want = targets[dgid];
                        if (want <= 0) continue;
                        const size_t chunk_bytes = (size_t) pf_delta_chunk_slots * pf_delta_groups[dgid].expert_stride;
                        for (int32_t iter = 0; iter < want; ++iter) {
                            if (pf_delta_prealloc_cancel.load(std::memory_order_acquire)) {
                                break;
                            }
                            {
                                std::lock_guard<std::mutex> dlock(pf_delta_mutex);
                                if ((int32_t) pf_delta_groups[dgid].ledgers[(size_t) bank_id].chunks.size() >= want) {
                                    break;
                                }
                            }
                            bool made_new = false;
                            bool mem_stop = false;
                            if (!ensure_pf_delta_one_chunk((int32_t) dgid, bank_id, want,
                                                           safety_floor_kb, /*allow_borrow=*/true,
                                                           &pf_delta_prealloc_cancel,
                                                           &made_new, &mem_stop,
                                                           /*caller_may_sync_dsp=*/false)) {
                                if (mem_stop) {
                                    stopped_mem = true;
                                    pf_delta_single_bank_requested.store(true, std::memory_order_release);
                                }
                                break;
                            }
                            if (made_new) {
                                ++alloc_n;
                                alloc_bytes += chunk_bytes;
                            }
                        }
                        if (pf_delta_prealloc_cancel.load(std::memory_order_acquire)) {
                            break;
                        }
                    }
                }
            } else {
                // Opt-in LLAMA_MOE_PREFILL_DELTA_INTERLEAVED=1: interleave Bank 0 and Bank 1
                // chunk-by-chunk (1+1 -> 2+2 -> ...) up to safety_floor_kb. Speculative async
                // warming stops cleanly on mem_stop without latching single-bank collapse
                // prematurely; prepare_pf_delta_for_graph() makes the authoritative collapse
                // decision after reclaim_for_prefill() and elastic_compute_grow() run.
                int32_t max_want = 0;
                for (int32_t w : targets) {
                    if (w > max_want) max_want = w;
                }
                for (int32_t iter = 0; iter < max_want && !stopped_mem; ++iter) {
                    for (int bank_id = 0; bank_id < n_banks && !stopped_mem; ++bank_id) {
                        if (pf_delta_prealloc_cancel.load(std::memory_order_acquire)) {
                            break;
                        }
                        for (size_t dgid = 0; dgid < targets.size() && !stopped_mem; ++dgid) {
                            const int32_t want = targets[dgid];
                            if (want <= iter) continue;
                            if (pf_delta_prealloc_cancel.load(std::memory_order_acquire)) {
                                break;
                            }
                            const size_t chunk_bytes = (size_t) pf_delta_chunk_slots * pf_delta_groups[dgid].expert_stride;
                            int32_t cur_chunks = 0;
                            {
                                std::lock_guard<std::mutex> dlock(pf_delta_mutex);
                                const auto & dg = pf_delta_groups[dgid];
                                cur_chunks = (int32_t) dg.ledgers[(size_t) bank_id].chunks.size();
                            }
                            if (cur_chunks > iter) {
                                continue;
                            }
                            bool made_new = false;
                            bool mem_stop = false;
                            if (!ensure_pf_delta_one_chunk((int32_t) dgid, bank_id, iter + 1,
                                                           safety_floor_kb, /*allow_borrow=*/true,
                                                           &pf_delta_prealloc_cancel,
                                                           &made_new, &mem_stop,
                                                           /*caller_may_sync_dsp=*/false)) {
                                if (mem_stop) {
                                    stopped_mem = true;
                                }
                                break;
                            }
                            if (made_new) {
                                ++alloc_n;
                                alloc_bytes += chunk_bytes;
                            }
                        }
                    }
                    if (pf_delta_prealloc_cancel.load(std::memory_order_acquire)) {
                        break;
                    }
                }
            }
            if (alloc_n > 0 || stopped_mem) {
                moe_log("shared-pf-pool: async delta prealloc chunks=%d (%.1f MiB) in %.1f ms (mem_stopped=%d cancelled=%d)",
                        (int) alloc_n, (double) alloc_bytes / (1024.0 * 1024.0),
                        (double) (now_ns() - t0) / 1e6,
                        (int) stopped_mem,
                        (int) pf_delta_prealloc_cancel.load(std::memory_order_acquire));
            }
        });
    } catch (const std::exception &) {
        pf_delta_prealloc_active.store(false, std::memory_order_release);
    }
}



// Build scatter-gather iovecs and per-family route offsets for a delta slot.
// MUST be called while holding pf_delta_mutex (and chunk_pool_mutex when borrowing),
// snapshotting all pointers/fds/offsets BEFORE launching io_pool worker threads.
bool llama_moe_slot_runtime::impl::resolve_pf_delta_slot_locked(
        const layer_state & st, size_t il, int32_t dgid, int bank_id, int32_t delta_slot,
        struct iovec * iov_out, int32_t * fd_out, int32_t * off_out, ggml_tensor ** routes_out) {
    if (dgid < 0 || (size_t) dgid >= pf_delta_groups.size() ||
        bank_id < 0 || bank_id >= 2 || delta_slot < 0 || pf_delta_chunk_slots <= 0) {
        return false;
    }
    const auto & dg = pf_delta_groups[(size_t) dgid];
    const auto & ledger = dg.ledgers[(size_t) bank_id];
    const int32_t cidx  = delta_slot / pf_delta_chunk_slots;
    const int32_t local = delta_slot % pf_delta_chunk_slots;
    if (cidx < 0 || (size_t) cidx >= ledger.chunks.size()) return false;
    const auto & ref = ledger.chunks[(size_t) cidx];
    const size_t n_fam = st.pack_order.size();
    if (n_fam == 0 || n_fam > 4) return false;

    if (ref.borrowed) {
        if (ref.pool_idx < 0 || (size_t) ref.pool_idx >= chunk_pool.size()) return false;
        const auto & pc = chunk_pool[(size_t) ref.pool_idx];
        if (pc.group != dg.pool_gid || !pc.buf || !pf_chunk_fd) return false;
        const int fd = pf_chunk_fd(pc.buf);
        if (fd < 0) return false;
        const uintptr_t buf_base = (uintptr_t) ggml_backend_buffer_get_base(pc.buf);
        const size_t    buf_size = ggml_backend_buffer_get_size(pc.buf);
        if (il >= window_arenas.size() || !window_arenas[il]) return false;
        const auto & arena = *window_arenas[il];
        for (size_t i = 0; i < n_fam; ++i) {
            const size_t bind_idx = st.pack_order[i];
            const auto & b = st.bindings[bind_idx];
            if (!b.tensor || !b.chunk_routes || !b.tiled_bytes) return false;
            auto dec_it = std::find_if(st.dec_bindings.begin(), st.dec_bindings.end(),
                [&](const binding & db) { return db.entry == b.entry; });
            if (dec_it == st.dec_bindings.end()) return false;
            const int fam_idx = (int) std::distance(st.dec_bindings.begin(), dec_it);
            if (fam_idx < 0 || (size_t) fam_idx >= st.dec_bind_fams.size()) return false;
            const int fam_id = st.dec_bind_fams[(size_t) fam_idx];
            ggml_tensor * t = nullptr;
            for (size_t k = 0; k < pc.tensors.size() && k < arena.k8_entries.size(); ++k) {
                if (pc.tensors[k] && arena.k8_entries[k].fam == fam_id) {
                    t = pc.tensors[k];
                    break;
                }
            }
            if (!t || !t->data || t->type != b.tensor->type || local >= t->ne[2]) return false;
            uint8_t * ptr = (uint8_t *) t->data + (size_t) local * b.tiled_bytes;
            const size_t off = (size_t) ((uintptr_t) ptr - buf_base);
            if ((uintptr_t) ptr < buf_base || off + b.tiled_bytes > buf_size || off > (size_t) INT32_MAX) {
                return false;
            }
            iov_out[i]    = { ptr, b.tiled_bytes };
            fd_out[i]     = fd;
            off_out[i]    = (int32_t) off;
            routes_out[i] = b.chunk_routes;
        }
        return true;
    }

    if (ref.pool_idx < 0 || (size_t) ref.pool_idx >= pf_delta_owned.size()) return false;
    const auto & dc = pf_delta_owned[(size_t) ref.pool_idx];
    if (!dc.buf || dc.fd < 0 || dc.group_id != dgid) return false;
    const size_t layer_stride = st.tiled.stride;
    if (layer_stride == 0 || layer_stride > dg.expert_stride) return false;
    uint8_t * buf_base = (uint8_t *) ggml_backend_buffer_get_base(dc.buf);
    size_t off = (size_t) local * layer_stride;
    size_t fam_sum = 0;
    for (size_t i = 0; i < n_fam; ++i) {
        const auto & b = st.bindings[st.pack_order[i]];
        if (!b.chunk_routes || !b.tiled_bytes || off + b.tiled_bytes > dc.bytes || off > (size_t) INT32_MAX) {
            return false;
        }
        fam_sum += b.tiled_bytes;
        if (fam_sum > layer_stride) {
            return false;
        }
        iov_out[i]    = { buf_base + off, b.tiled_bytes };
        fd_out[i]     = dc.fd;
        off_out[i]    = (int32_t) off;
        routes_out[i] = b.chunk_routes;
        off += b.tiled_bytes;
    }
    return true;
}

