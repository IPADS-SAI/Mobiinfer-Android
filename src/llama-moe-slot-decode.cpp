// MoE slot runtime: decode split-overlap (Phase A/B), A2 matmul-split deferred
// execution, and split-layer abort/discard lifecycle.

#include "llama-moe-slot-impl.h"
#include "llama-moe-yield-internal.h"

using namespace llama_moe_detail;

void llama_moe_slot_runtime::discard_deferred() {
    pimpl->abort_all_decode_split();
    for (size_t il = 0; il < pimpl->deferred.size(); ++il) {
        if (!pimpl->deferred[il].empty()) {
            pimpl->rollback_deferred_layer((int) il);
        }
    }
    for (auto & pbs : pimpl->phase_b_states) {
        pbs.active = false;
        pbs.has_b  = false;
    }
}

size_t llama_moe_slot_runtime::impl::layer_expert_bytes(const layer_state & st) const {
    if (st.dec_pack_stride > 0) {
        return st.dec_pack_stride;
    }
    if (st.pack_bytes > 0) {
        return st.pack_bytes;
    }
    size_t total = 0;
    const auto & binds = !st.dec_bindings.empty() ? st.dec_bindings : st.bindings;
    for (const auto & b : binds) {
        if (b.tiled_bytes > 0) {
            total += b.tiled_bytes;
        } else if (b.entry) {
            total += b.entry->bytes_per_expert;
        }
    }
    return total;
}

bool llama_moe_slot_runtime::impl::decode_split_layer_enabled(int layer, int n_rows, int batch_rows) const {
    if (layer < 0 || layer >= (int) layers.size()) {
        return false;
    }
    const auto & st = layers[(size_t) layer];
    if (!st.enabled) {
        return false;
    }
    if (batch_rows == 1 && n_rows == 1 && env.dsp_slot_map_stage2 && st.stage2_slot_table &&
        layer_stage2_window_meets_floor(st, /*check_backed=*/true)) {
        // The regular host map measures consecutive unassisted hits while
        // the layer warms. Verify batches retain split I/O overlap.
        return false;
    }
    const bool phase_window = decode_window > 0 && n_rows > 0 && n_rows <= window_max_rows;
    if (!phase_window) {
        return false;
    }
    const bool includes_pf = (st.window_width > 0);
    int32_t eff_w = includes_pf ? st.window_width : decode_window.load(std::memory_order_relaxed);
    if (chunk_paging) {
        int32_t backed = 0;
        if (st.manager) {
            backed = st.manager->backed_slots();
        } else if (pager) {
            const int32_t pl = chunk_paging_pl((size_t) layer);
            if (pl >= 0) {
                backed = pager->resident_chunks_in_layer(pl) * pager->slots_per_chunk();
            }
        }
        if (backed > 0 && backed < eff_w) {
            eff_w = backed;
        }
    }
    llama_moe::decode_split::policy_input in;
    in.cfg_mode         = env.decode_split_overlap;
    in.n_expert         = n_expert;
    in.effective_window = eff_w;
    in.prefetch_slots   = includes_pf ? prefetch_slots : 0;
    in.n_rows           = n_rows;
    in.expert_bytes     = layer_expert_bytes(st);
    in.window_mode      = true;
    in.slab_released    = st.slab_released && slab_experiment_enabled();
    in.shared_decode    = (n_rows == 1 && shared_decode_cache != nullptr);
    in.direct_buft      = direct_buft;
    return llama_moe::decode_split::should_enable(in);
}

bool llama_moe_slot_runtime::decode_split_overlap_enabled(int layer, int n_rows, int batch_rows) const {
    return pimpl->decode_split_layer_enabled(layer, n_rows, batch_rows);
}

ggml_tensor * llama_moe_slot_runtime::build_decode_phase_a(
        ggml_context * ctx, ggml_tensor * expert_ids, int layer) {
    if (!uses_layer(layer)) {
        return expert_ids;
    }
    ggml_tensor * pred = pimpl->lookahead_pending;
    pimpl->lookahead_pending = nullptr;
    if (pimpl->lookahead.enabled && pred) {
        return ggml_map_custom2(ctx, expert_ids, pred, map_custom_decode_a_lookahead, 1, &pimpl->userdata[(size_t) layer]);
    }
    return ggml_map_custom1(ctx, expert_ids, map_custom_decode_a, 1, &pimpl->userdata[(size_t) layer]);
}

ggml_tensor * llama_moe_slot_runtime::build_decode_phase_b(
        ggml_context * ctx, ggml_tensor * ids_a, ggml_tensor * dep, int layer) {
    return ggml_map_custom2(ctx, ids_a, dep, map_custom_decode_b, 1, &pimpl->userdata[(size_t) layer]);
}

void llama_moe_slot_runtime::impl::abort_decode_split_layer(int layer) {
    if (layer < 0 || (size_t) layer >= decode_split_states.size() || (size_t) layer >= layers.size()) {
        return;
    }
    auto & ds = decode_split_states[(size_t) layer];
    if (!ds.active && !ds.async_launched) {
        return;
    }
    // Always join the background I/O driver BEFORE locking state.mutex to avoid lock inversion.
    if (ds.async_launched) {
        decode_split_driver.wait();
        ds.async_launched = false;
    }
    auto & state = layers[(size_t) layer];
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (ds.managed && state.manager) {
            for (int32_t e : state.scratch_experts) {
                if (e >= 0 && (size_t) e < state.requests.size() && state.requests[(size_t) e].owner) {
                    const auto obs = state.manager->lookup(e);
                    if (obs.state == llama_moe::slot_manager::phase::loading) {
                        finish_managed(state, state.requests[(size_t) e].request, ds.trace_context, false, {});
                    }
                }
            }
            state.manager->release_selected();
        } else {
            rollback_unmanaged_pending_locked(layer, state, ds.pending, /*window_mode=*/true);
            std::fill(state.protected_experts.begin(), state.protected_experts.end(), 0);
        }
        if (protected_layer == layer) {
            protected_layer = -1;
        }
    }
    ds.active = false;
    ds.has_b = false;
    ds.has_lookahead_pred = false;
    ds.pending.clear();
    ds.joined_experts.clear();
    ds.io_needed_copy.clear();
    ds.ids_b.clear();
    ds.is_miss.clear();
    ds.io_err = nullptr;
    if (active_decode_split_layer == layer) {
        active_decode_split_layer = -1;
    }
}

void llama_moe_slot_runtime::impl::abort_all_decode_split() {
    if (!any_decode_split_active && active_decode_split_layer < 0) {
        return;
    }
    if (active_decode_split_layer >= 0) {
        abort_decode_split_layer(active_decode_split_layer);
    }
    for (int il = 0; il < (int) decode_split_states.size(); ++il) {
        if (decode_split_states[(size_t) il].active || decode_split_states[(size_t) il].async_launched) {
            abort_decode_split_layer(il);
        }
    }
    any_decode_split_active = false;
}

void llama_moe_slot_runtime::process_decode_phase_a(
        int layer,
        const ggml_tensor * expert_ids,
        ggml_tensor * ids_a,
        const ggml_tensor * lookahead_pred) {
    if (!uses_layer(layer) ||
        !expert_ids ||
        !ids_a ||
        expert_ids->type != GGML_TYPE_I32 ||
        ids_a->type != GGML_TYPE_I32 ||
        expert_ids->ne[0] != ids_a->ne[0] ||
        expert_ids->ne[1] != ids_a->ne[1]) {
        throw std::runtime_error(format(
            "invalid MoE decode-split slot map tensors at layer %d type=%s/%s shape=%lldx%lld vs %lldx%lld",
            layer,
            ggml_type_name(expert_ids ? expert_ids->type : GGML_TYPE_COUNT),
            ggml_type_name(ids_a ? ids_a->type : GGML_TYPE_COUNT),
            expert_ids ? (long long) expert_ids->ne[0] : -1,
            expert_ids ? (long long) expert_ids->ne[1] : -1,
            ids_a ? (long long) ids_a->ne[0] : -1,
            ids_a ? (long long) ids_a->ne[1] : -1));
    }

    auto & state = pimpl->layers[(size_t) layer];
    const int32_t n_rows = (int32_t) expert_ids->ne[1];
    const bool phase_window = pimpl->decode_window > 0 && n_rows <= pimpl->window_max_rows;
    const bool window_mode = phase_window && !(state.slab_released && pimpl->slab_experiment_enabled());
    const bool is_shared_decode = (n_rows == 1) && pimpl->shared_decode_cache != nullptr;
    if (!window_mode || is_shared_decode || pimpl->direct_buft) {
        if ((size_t) layer < pimpl->decode_split_states.size()) {
            pimpl->decode_split_states[(size_t) layer].active = false;
            pimpl->decode_split_states[(size_t) layer].has_b  = false;
        }
        process(layer, expert_ids, ids_a, /*deferred=*/false, lookahead_pred);
        return;
    }

    struct active_guard {
        std::atomic<int> & a;
        explicit active_guard(std::atomic<int> & v) : a(v) { a.fetch_add(1, std::memory_order_relaxed); }
        ~active_guard() { a.fetch_sub(1, std::memory_order_relaxed); }
    } guard_(pimpl->decode_active);

    const bool prof = pimpl->env.decode_split_profile;
    const int64_t tp0 = prof ? now_ns() : 0;

    llama_moe_slot_runtime::impl::safe_slot_ids_guard safe_slots{pimpl.get(), ids_a, layer, /*partial_scatter=*/true};
    if (pimpl->has_step_error()) {
        pimpl->discard_layer_transient_state(layer);
        pimpl->write_error_slot_ids(layer, ids_a, /*partial_scatter=*/true);
        safe_slots.committed = true;
        return;
    }
    pimpl->abort_all_decode_split();
    pimpl->ensure_unparked();

    if (layer == pimpl->first_moe_layer) {
        pimpl->process_begin_round();
    }
    const moe_handoff_context trace_context = {0, pimpl->graph_epoch, layer, n_rows, "demand", 0, "window"};
    moe_handoff_scope process_scope(pimpl->handoff_trace.enabled() ? &pimpl->handoff_trace : nullptr, trace_context);
    moe_handoff_span callback(pimpl->handoff_trace, "CALLBACK_BEGIN", "CALLBACK_DONE", trace_context);
    pimpl->lookahead.observe_demand(layer, pimpl->graph_epoch, (int) n_rows);

    if (pimpl->protected_layer >= 0) {
        pimpl->process_release_previous_protected(trace_context);
    }

    const bool decode = (n_rows == 1);
    const bool managed = state.manager != nullptr;
    const bool phase_reuse = pimpl->model.moe_phase_reuse();
    const int32_t eff_pf_depth = pimpl->effective_lookahead_depth();
    const bool lookahead_step = eff_pf_depth > 0 && n_rows <= lookahead_prefetch_max_rows();

    const int64_t t_enter_ns = now_ns();
    pimpl->prefill_warm_drain();
    pimpl->process_prepare_prefill_pf(layer, t_enter_ns, n_rows, /*window_mode=*/true,
                                      /*phase_window=*/true, false, false, false);
    (void) pimpl->process_prepare_layer_phase(layer, state, n_rows, /*phase_window=*/true, phase_reuse,
                                              /*window_mode=*/true, lookahead_step,
                                              /*prefill_tail_output_layer=*/false, trace_context);

    auto & experts = state.scratch_experts;
    {
        const int64_t t0 = now_ns();
        pimpl->read_i32_ids(expert_ids, experts);
        pimpl->readids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
    if (layer == pimpl->first_moe_layer) {
        observe_l0_experts(experts.data(), n_rows, (int32_t) expert_ids->ne[0]);
        if (pimpl->hot_cache_active && n_rows > 0) {
            pimpl->hot_cache_tokens.fetch_add((uint64_t) n_rows, std::memory_order_relaxed);
        }
    }
    const size_t count = experts.size();
    auto & slots = state.scratch_slots;
    slots.resize(count);
    auto & requested = state.scratch_requested;
    if (requested.size() != (size_t) pimpl->n_expert) {
        requested.resize((size_t) pimpl->n_expert);
    }
    if (!requested.empty()) {
        std::memset(requested.data(), 0, requested.size());
    }

    const int64_t tp_lock0 = prof ? now_ns() : 0;
    if (prof) {
        pimpl->decode_split_prof.layers++;
        pimpl->decode_split_prof.a_pre_lock_ns += tp_lock0 - tp0;
    }
    pimpl->handoff_trace.emit("PROCESS_LOCK_WAIT", trace_context);
    std::unique_lock<std::mutex> lock(state.mutex);
    moe_handoff_lock_scope process_lock(pimpl->handoff_trace, lock, trace_context);
    const int64_t tp_plan0 = prof ? now_ns() : 0;
    if (prof) {
        pimpl->decode_split_prof.a_lock_wait_ns += tp_plan0 - tp_lock0;
    }

    if (!pimpl->was_window) {
        pimpl->process_enter_window_phase(layer, state);
    }
    pimpl->was_window.store(true, std::memory_order_release);

    if (decode) {
        pimpl->process_record_window_miss(state);
    }

    const int32_t n_used = (int32_t) expert_ids->ne[0];
    state.spec_miss_count = 0;
    std::array<uint8_t, 512> row_storage;
    const bool track_spec_rows = n_rows > 1 && n_rows <= 8 && n_used > 0;
    auto * exp_min_row = track_spec_rows ? &row_storage : nullptr;
    if (exp_min_row) {
        exp_min_row->fill(0xFF);
    }

    int32_t resident_at_lookup = 0;
    const int n_unique = pimpl->process_build_demand_request(layer, state, /*window_mode=*/true, managed,
        /*shared_decode=*/nullptr, n_used, exp_min_row, resident_at_lookup, trace_context);

    if (pimpl->live_union_active) {
        pimpl->process_live_union_admit(layer, state, n_rows, n_unique, process_lock);
    }

    if (managed) {
        state.manager->pin_selected(experts.data(), experts.size());
    } else {
        state.protected_experts = state.scratch_requested;
    }
    pimpl->protected_layer = layer;

    if (pimpl->decode_split_states.size() < pimpl->layers.size()) {
        pimpl->decode_split_states.resize(pimpl->layers.size());
    }
    auto & ds = pimpl->decode_split_states[(size_t) layer];
    ds.active = false;
    ds.has_b = false;
    ds.async_launched = false;
    ds.io_err = nullptr;
    ds.pending.clear();

    bool pending_moved_to_ds = false;
    auto phase_a_guard = llama_moe::decode_split::make_unwind_guard([&]() {
        process_lock.acquire();
        if (managed && state.manager) {
            for (int32_t e : experts) {
                const auto & r = state.requests[(size_t) e];
                if (r.owner) {
                    pimpl->finish_managed(state, r.request, trace_context, false, {});
                }
            }
            state.manager->release_selected();
        } else {
            const auto & plist = pending_moved_to_ds ? ds.pending : state.scratch_pending;
            pimpl->rollback_unmanaged_pending_locked(layer, state, plist, /*window_mode=*/true);
            std::fill(state.protected_experts.begin(), state.protected_experts.end(), 0);
        }
        if (pimpl->protected_layer == layer) {
            pimpl->protected_layer = -1;
        }
        ds.pending.clear();
        ds.active = false;
        ds.has_b = false;
    });

    const bool do_recall = pimpl->lookahead.enabled && layer < (int) pimpl->pred_hist.size();
    if (eff_pf_depth > 0 && !lookahead_step) {
        pimpl->lookahead.reset();
    }
    const auto alloc_range = pimpl->process_compute_alloc_range(state, /*window_mode=*/true, lookahead_step);
    const int32_t alloc_lo = alloc_range.first;
    const int32_t alloc_hi = alloc_range.second;
    const bool has_keep = pimpl->process_record_recall_and_prepare_keep_hints(
        layer, state, managed, do_recall, eff_pf_depth > 0, requested);

    auto & pending = state.scratch_pending;
    pending.clear();
    const size_t pending_cap = (size_t) std::min(managed ? alloc_hi - alloc_lo : (int32_t) pimpl->n_slots, pimpl->n_expert);
    if (pending.capacity() < pending_cap) {
        pending.reserve(pending_cap);
    }
    bool paging_evicted = false;
    pimpl->process_build_pending(layer, state, /*window_mode=*/true, managed, /*prefill_pf_mode=*/false,
        /*allow_defer=*/false, /*shared_decode=*/nullptr, n_used, alloc_lo, alloc_hi, has_keep, paging_evicted, trace_context);

    llama_moe_slot_runtime::impl::io_trace_payload needed_trace{trace_context, -1, 0};
    size_t io_needed_count = 0;
    if (managed && (pimpl->io_budget || pimpl->handoff_trace.enabled())) {
        io_needed_count = pimpl->process_prepare_install_budget(layer, state, trace_context, needed_trace);
    }
    pimpl->unique_sum.fetch_add(n_unique, std::memory_order_relaxed);

    // Classify requested experts into already-resident hits (Phase A) vs misses/joined loads (Phase B).
    // Reuse layer-local scratch buffers so 40-layer speculative steps incur zero heap churn.
    auto & is_miss = state.scratch_is_miss;
    is_miss.assign((size_t) pimpl->n_expert, 0);
    for (const auto & item : pending) {
        if (item.expert >= 0 && item.expert < pimpl->n_expert) {
            is_miss[(size_t) item.expert] = 1;
        }
    }
    auto & joined_experts = state.scratch_joined_experts;
    joined_experts.clear();
    if (managed) {
        for (size_t i = 0; i < state.manager->selected_size(); ++i) {
            const int32_t e = state.manager->selected_ids()[i];
            if (state.requests[(size_t) e].action == llama_moe::slot_manager::outcome::joined) {
                is_miss[(size_t) e] = 1;
                joined_experts.push_back(e);
            }
        }
    }

    auto & ids_a_vec = state.scratch_ids_a;
    auto & ids_b_vec = state.scratch_ids_b;
    const auto plan = llama_moe::decode_split::partition_ids(
        experts.data(), slots.data(), count, is_miss.data(), (size_t) pimpl->n_expert, ids_a_vec, ids_b_vec);
    pimpl->decode_split_layers_total.fetch_add(1, std::memory_order_relaxed);

    auto finish_sync_in_phase_a = [&]() {
        const auto timing = pimpl->process_install_demand(layer, state, managed, /*window_mode=*/true,
            process_lock, trace_context, needed_trace, io_needed_count);
        if (pimpl->chunk_paging) {
            pimpl->process_post_install_paging(layer, state, n_rows, alloc_lo, alloc_hi, managed, paging_evicted);
            if (pimpl->pager) {
                const int32_t pl = pimpl->chunk_paging_pl(layer);
                if (pl >= 0) {
                    pimpl->pager->note_layer_access(pl, n_unique,
                        managed ? (n_unique - resident_at_lookup) : (int32_t) pending.size());
                }
            }
        }
        pimpl->process_finish_window_layer(layer, state, /*window_mode=*/true, managed, exp_min_row, n_unique,
            n_rows, n_used, /*shared_decode=*/false, eff_pf_depth, io_needed_count, trace_context, process_lock);
        if (!pending.empty()) {
            pimpl->process_accumulate_pending_runs(state);
        }
        if (lookahead_step && lookahead_pred) {
            pimpl->process_lookahead_predictions(layer, state, lookahead_pred, eff_pf_depth, n_rows, trace_context);
        }
        pimpl->process_record_and_log_layer(layer, state, expert_ids, n_unique, resident_at_lookup,
                                            /*window_mode=*/true, managed, timing);
        safe_slots.commit(slots);
        phase_a_guard.commit();
        process_lock.complete();
        callback.complete();
    };

    if (plan.kind != llama_moe::decode_split::plan_kind::split) {
        if (plan.kind == llama_moe::decode_split::plan_kind::all_hit) {
            pimpl->decode_split_layers_all_hit.fetch_add(1, std::memory_order_relaxed);
        } else {
            pimpl->decode_split_layers_all_miss.fetch_add(1, std::memory_order_relaxed);
        }
        finish_sync_in_phase_a();
        return;
    }

    // Partial hit + miss: prepare Phase B state and launch async UFS read while DSP executes Phase A.
    ds.managed            = managed;
    ds.paging_evicted     = paging_evicted;
    ds.has_exp_min_row    = (exp_min_row != nullptr);
    if (exp_min_row) {
        ds.exp_min_row = *exp_min_row;
    }
    ds.n_rows             = n_rows;
    ds.n_used             = n_used;
    ds.n_unique           = n_unique;
    ds.resident_at_lookup = resident_at_lookup;
    ds.alloc_lo           = alloc_lo;
    ds.alloc_hi           = alloc_hi;
    ds.eff_pf_depth       = eff_pf_depth;
    ds.io_needed_count    = io_needed_count;
    ds.trace_context      = trace_context;
    ds.needed_trace       = needed_trace;
    if (io_needed_count > 0) {
        ds.io_needed_copy.assign(pimpl->io_needed_snapshot.begin(),
                                 pimpl->io_needed_snapshot.begin() + (ptrdiff_t) io_needed_count);
    } else {
        ds.io_needed_copy.clear();
    }
    ds.pending.swap(pending);
    pending.clear();
    pending_moved_to_ds = true;
    ds.joined_experts.swap(joined_experts);
    joined_experts.clear();
    ds.is_miss.swap(is_miss);
    ds.ids_b.swap(ids_b_vec);
    ds.timing         = {};
    ds.io_err         = nullptr;

    // For unmanaged slots, mark miss targets kSlotPending while mutex is released so no
    // concurrent observer sees half-written weights or evicts our target slots.
    if (!managed) {
        for (const auto & item : ds.pending) {
            state.slot_to_expert[(size_t) item.slot] = kSlotPending;
            state.expert_to_slot[(size_t) item.expert] = kSlotFree;
        }
        pimpl->mark_stage2_table_dirty(state);
    }

    process_lock.release();

    const int64_t tp_launch0 = prof ? now_ns() : 0;
    if (prof) {
        pimpl->decode_split_prof.a_plan_ns += tp_launch0 - tp_plan0;
    }

    auto * pimpl_raw = pimpl.get();
    const bool started = pimpl->decode_split_driver.start(1, [pimpl_raw, &state, &ds]() {
        ds.io_begin_ns = now_ns();
        try {
            if (ds.managed) {
                auto needed = pimpl_raw->io_budget
                    ? pimpl_raw->io_budget->begin_needed(ds.io_needed_copy.data(), ds.io_needed_count, &ds.needed_trace)
                    : llama_moe::io_admission::needed_scope{};
                {
                    auto demand_guard = !ds.pending.empty()
                        ? pimpl_raw->adaptive_lookahead.demand_gate().acquire_demand()
                        : llama_moe::demand_priority_gate::demand_scope{};
                    ds.timing = pimpl_raw->install_pending(state, ds.pending, /*window_mode=*/true);
                }
                for (int32_t e : ds.joined_experts) {
                    auto & r = state.requests[(size_t) e];
                    r.request = pimpl_raw->wait_managed(state, r.request, ds.trace_context, ds.timing);
                }
            } else {
                auto demand_guard = !ds.pending.empty()
                    ? pimpl_raw->adaptive_lookahead.demand_gate().acquire_demand()
                    : llama_moe::demand_priority_gate::demand_scope{};
                ds.timing = pimpl_raw->install_pending(state, ds.pending, /*window_mode=*/true);
            }
            ds.timing.wall_ns = now_ns() - ds.io_begin_ns;
        } catch (...) {
            ds.io_err = std::current_exception();
            ds.timing.wall_ns = now_ns() - ds.io_begin_ns;
        }
        ds.io_done_ns = now_ns();
    });

    if (!started) {
        // Fallback when io_pool is disabled: complete synchronously in Phase A.
        process_lock.acquire();
        pending = std::move(ds.pending);
        ds.pending.clear();
        pending_moved_to_ds = false;
        if (!managed) {
            for (const auto & item : pending) {
                state.slot_to_expert[(size_t) item.slot] = item.expert;
                state.expert_to_slot[(size_t) item.expert] = item.slot;
            }
            pimpl->mark_stage2_table_dirty(state);
        }
        finish_sync_in_phase_a();
        return;
    }

    ds.active         = true;
    ds.has_b          = true;
    ds.async_launched = true;
    ds.has_lookahead_pred = false;
    pimpl->active_decode_split_layer = layer;
    pimpl->any_decode_split_active = true;
    phase_a_guard.commit();

    auto post_start_guard = llama_moe::decode_split::make_unwind_guard([&]() {
        pimpl->abort_decode_split_layer(layer);
    });

    pimpl->decode_split_layers_split.fetch_add(1, std::memory_order_relaxed);
    pimpl->decode_split_phase_a_slots.fetch_add(plan.n_hit_pos, std::memory_order_relaxed);
    pimpl->decode_split_phase_b_slots.fetch_add(plan.n_miss_pos, std::memory_order_relaxed);

    const int64_t tp_la0 = prof ? now_ns() : 0;
    if (prof) {
        pimpl->decode_split_prof.split_layers++;
        pimpl->decode_split_prof.a_launch_ns += tp_la0 - tp_launch0;
    }

    if (lookahead_step && lookahead_pred) {
        if (pimpl->env.decode_split_defer_lookahead) {
            // Snapshot lookahead_pred (~0.4 us memcpy) and defer top-K + mutex/arm work
            // to the start of Phase B so the DSP immediately launches Phase A while lookahead
            // executes in parallel with Phase B's UFS read window.
            pimpl->snapshot_lookahead_pred_for_phase_b(lookahead_pred, ds);
        } else {
            pimpl->process_lookahead_predictions(layer, state, lookahead_pred, eff_pf_depth, n_rows, trace_context);
        }
    }
    const int64_t tp_com0 = prof ? now_ns() : 0;
    if (prof) {
        pimpl->decode_split_prof.a_lookahead_ns += tp_com0 - tp_la0;
    }
    safe_slots.commit(ids_a_vec);
    if (prof) {
        pimpl->decode_split_prof.a_commit_ns += now_ns() - tp_com0;
    }
    post_start_guard.commit();
    process_lock.complete();
    callback.complete();
}

void llama_moe_slot_runtime::process_decode_phase_b(int layer, ggml_tensor * ids_b) {
    struct active_guard {
        std::atomic<int> & a;
        explicit active_guard(std::atomic<int> & v) : a(v) { a.fetch_add(1, std::memory_order_relaxed); }
        ~active_guard() { a.fetch_sub(1, std::memory_order_relaxed); }
    } guard_(pimpl->decode_active);

    bool ids_b_committed = false;
    auto write_all_masked = [&](ggml_tensor * t) {
        const int64_t n_ids    = t->ne[0];
        const int64_t n_tokens = t->ne[1];
        const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
        const size_t n         = (size_t) n_ids * (size_t) n_tokens;
        const int64_t t0 = now_ns();
        if (uint8_t * dst = pimpl->host_data(t)) {
            const bool contiguous = t->nb[0] == sizeof(int32_t) &&
                                    (n_tokens <= 1 || t->nb[1] == row_bytes);
            if (contiguous) {
                std::memset(dst, 0xFF, n * sizeof(int32_t));
            } else {
                for (int64_t tok = 0; tok < n_tokens; ++tok) {
                    std::memset(dst + (size_t) tok * t->nb[1], 0xFF, row_bytes);
                }
            }
        } else {
            if (pimpl->safe_slot_ids.size() != n) {
                pimpl->safe_slot_ids.resize(n);
            }
            std::fill(pimpl->safe_slot_ids.begin(), pimpl->safe_slot_ids.end(), -1);
            pimpl->write_i32_ids(t, pimpl->safe_slot_ids);
        }
        pimpl->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    };
    auto safe_b_guard = llama_moe::decode_split::make_unwind_guard([&]() {
        if (!ids_b_committed && ids_b) {
            try {
                write_all_masked(ids_b);
            } catch (const std::exception & e) {
                moe_log("decode-split: write_all_masked failed during unwind: %s", e.what());
            } catch (...) {
                moe_log("decode-split: write_all_masked failed during unwind: unknown exception");
            }
        }
    });

    if (pimpl->has_step_error()) {
        pimpl->discard_layer_transient_state(layer);
        pimpl->write_error_slot_ids(layer, ids_b, /*partial_scatter=*/true);
        ids_b_committed = true;
        safe_b_guard.commit();
        return;
    }
    if (layer < 0 || layer >= (int) pimpl->layers.size() ||
        (size_t) layer >= pimpl->decode_split_states.size() ||
        !pimpl->decode_split_states[(size_t) layer].active ||
        !pimpl->decode_split_states[(size_t) layer].has_b) {
        write_all_masked(ids_b);
        ids_b_committed = true;
        safe_b_guard.commit();
        return;
    }

    auto & state = pimpl->layers[(size_t) layer];
    auto & ds    = pimpl->decode_split_states[(size_t) layer];

    auto abort_guard = llama_moe::decode_split::make_unwind_guard([&]() {
        pimpl->abort_decode_split_layer(layer);
    });

    const bool prof = pimpl->env.decode_split_profile;

    // Run deferred lookahead predictions BEFORE waiting on Phase B UFS IO so the
    // momentum/top-K/lock work overlaps with the in-flight UFS read for free.
    if (ds.has_lookahead_pred) {
        const int64_t tla0 = prof ? now_ns() : 0;
        pimpl->process_lookahead_predictions_from_snapshot(layer, state, ds);
        if (prof) {
            pimpl->decode_split_prof.b_lookahead_ns += now_ns() - tla0;
        }
    }

    // Wait ONLY for the remaining tail max(0, t_io - t_phaseA) of the overlapped UFS read.
    const int64_t tw0 = now_ns();
    if (ds.async_launched) {
        const bool yield_ok = !ds.pending.empty() &&
            can_yield_during_install(*pimpl, state, layer, /*window_mode=*/true);
        llama_moe_detail::moe_bubble_yield_guard bubble_guard(
            layer, (int32_t) ds.pending.size(), /*is_prefill=*/false, yield_ok);
        pimpl->decode_split_driver.wait();
        ds.async_launched = false;
    }
    const int64_t wait_b_ns = now_ns() - tw0;
    const int64_t hidden_ns = ds.timing.wall_ns > wait_b_ns ? (ds.timing.wall_ns - wait_b_ns) : 0;
    pimpl->decode_split_io_ns.fetch_add(ds.timing.wall_ns, std::memory_order_relaxed);
    pimpl->decode_split_wait_b_ns.fetch_add(wait_b_ns, std::memory_order_relaxed);
    pimpl->decode_split_hidden_ns.fetch_add(hidden_ns, std::memory_order_relaxed);
    pimpl->install_ns.fetch_add(wait_b_ns, std::memory_order_relaxed);
    if (prof) {
        pimpl->decode_split_prof.b_wait_ns += wait_b_ns;
    }

    if (ds.io_err) {
        std::rethrow_exception(ds.io_err);
    }

    const int64_t tf0 = prof ? now_ns() : 0;
    {
        std::unique_lock<std::mutex> lock(state.mutex);
        moe_handoff_lock_scope process_lock(pimpl->handoff_trace, lock, ds.trace_context);

        state.scratch_pending.swap(ds.pending);
        ds.pending.clear();

        if (ds.managed) {
            const auto & experts = state.scratch_experts;
            auto & slots = state.scratch_slots;
            ds.ids_b.resize(experts.size());
            const size_t n_exp = (size_t) pimpl->n_expert;
            for (size_t pos = 0; pos < experts.size(); ++pos) {
                const int32_t e = experts[pos];
                const auto o = state.manager->lookup(e);
                if (o.state != llama_moe::slot_manager::phase::resident) {
                    throw std::runtime_error("selected MoE request did not become Resident in decode phase B");
                }
                slots[pos] = o.request.slot;
                ds.ids_b[pos] = (e >= 0 && (size_t) e < n_exp && ds.is_miss[(size_t) e] != 0)
                                    ? o.request.slot
                                    : -1;
            }
        } else {
            for (const auto & item : state.scratch_pending) {
                state.slot_to_expert[(size_t) item.slot] = item.expert;
                state.expert_to_slot[(size_t) item.expert] = item.slot;
            }
            pimpl->mark_stage2_table_dirty(state);
        }

        if (pimpl->chunk_paging) {
            pimpl->process_post_install_paging(layer, state, ds.n_rows, ds.alloc_lo, ds.alloc_hi,
                                               ds.managed, ds.paging_evicted);
            if (pimpl->pager) {
                const int32_t pl = pimpl->chunk_paging_pl(layer);
                if (pl >= 0) {
                    pimpl->pager->note_layer_access(pl, ds.n_unique,
                        ds.managed ? (ds.n_unique - ds.resident_at_lookup) : (int32_t) state.scratch_pending.size());
                }
            }
        }
        pimpl->process_finish_window_layer(layer, state, /*window_mode=*/true, ds.managed,
            ds.has_exp_min_row ? &ds.exp_min_row : nullptr, ds.n_unique, ds.n_rows, ds.n_used,
            /*shared_decode=*/false, ds.eff_pf_depth, ds.io_needed_count,
            ds.trace_context, process_lock);
        process_lock.complete();
    }

    if (!state.scratch_pending.empty()) {
        pimpl->process_accumulate_pending_runs(state);
    }
    pimpl->process_record_and_log_layer(layer, state, ids_b, ds.n_unique, ds.resident_at_lookup,
                                        /*window_mode=*/true, ds.managed, ds.timing);
    const int64_t twr0 = prof ? now_ns() : 0;
    if (prof) {
        pimpl->decode_split_prof.b_finish_ns += twr0 - tf0;
    }

    {
        const int64_t t0 = now_ns();
        pimpl->write_i32_ids(ids_b, ds.ids_b);
        pimpl->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
    if (prof) {
        pimpl->decode_split_prof.b_write_ns += now_ns() - twr0;
    }
    ids_b_committed = true;
    safe_b_guard.commit();

    abort_guard.commit();
    ds.active = false;
    ds.has_b = false;
    ds.has_lookahead_pred = false;
    ds.pending.clear();
    ds.joined_experts.clear();
    ds.io_needed_copy.clear();
    ds.ids_b.clear();
    ds.is_miss.clear();
    if (pimpl->active_decode_split_layer == layer) {
        pimpl->active_decode_split_layer = -1;
    }
    pimpl->any_decode_split_active = false;
}


/// A2 的 phase B：把 phase A 里被延后的缺失专家读进来，并发布到窗口。
///
/// 调用时机：**在「前段专家（位置 < n - matmul_split）已经算完」之后**。
/// 那时 GPU 正在算那些已驻留的专家，这里的读就与它重叠了 —— 这是整个 A2 的收益来源。
///
/// 锁：读盘不持锁（槽位在 phase A 已标 kSlotPending，别处不会动它）；只有发布
/// （写 expert_to_slot / slot_to_expert）才持层锁，和预读 worker 的写法一致。

void llama_moe_slot_runtime::process_deferred(int layer) {
    if (layer < 0 || layer >= (int) pimpl->deferred.size()) {
        return;
    }
    auto & list = pimpl->deferred[(size_t) layer];
    if (list.empty()) {
        return;
    }
    auto & st = pimpl->layers[(size_t) layer];
    if (!st.enabled) {
        list.clear();
        return;
    }

    // R3：deferred phase 内也按物理 position 排序后合并相邻读。
    // 这条路径**只**含本层 phase B 的条目（phase A 的 pending 已经读完），所以不存在
    // 跨 phase 合并；matmul_split 的求和顺序因此不受影响。
    std::vector<llama_moe_slot_runtime::impl::pending_install> items(list.begin(), list.end());
    const int merge_max  = pimpl->merge_max_experts();
    // deferred 只含 unmanaged 条目（managed 在 phase A 直接走 request 路径），
    // 所以这里 io_budget 传 0 —— 与改动前 `merge_mode==2 && n>1` 的实际行为一致。
    const llama_moe::merge_gate::decision gate = llama_moe::merge_gate::decide({
        pimpl->merge_reads_mode(), 0, 0,
        pimpl->read_mode(), (int) items.size(), false, true});
    try {
        if (gate.sort_demand) {
            std::stable_sort(items.begin(), items.end(), [&st](const auto & a, const auto & b) {
                return st.expert_to_pos[(size_t) a.expert] < st.expert_to_pos[(size_t) b.expert];
            });
            for (size_t i = 0; i < items.size(); ) {
                size_t len = 1;
                const int32_t p0 = st.expert_to_pos[(size_t) items[i].expert];
                while (i + len < items.size() && (int) len < merge_max &&
                       st.expert_to_pos[(size_t) items[i + len].expert] == p0 + (int32_t) len) {
                    ++len;
                }
                llama_moe_slot_runtime::impl::run_io_outcome out;
                if (len > 1 && pimpl->read_run_directv(st, items.data() + i, (int) len, true,
                                                       gate.merge_demand, out)) {
                    pimpl->n_merge_runs.fetch_add(1, std::memory_order_relaxed);
                    pimpl->n_merge_experts.fetch_add((uint64_t) len, std::memory_order_relaxed);
                    if (out.scatter) {
                        pimpl->n_merge_scatter.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        pimpl->n_merge_zerocopy.fetch_add(1, std::memory_order_relaxed);
                    }
                    i += len;
                    continue;
                }
                pimpl->read_expert_directv(st, items[i].expert, items[i].slot, true);
                ++i;
            }
        } else {
            for (const auto & d : list) {
                pimpl->read_expert_directv(st, d.expert, d.slot, true);
            }
        }
    } catch (...) {
        pimpl->rollback_deferred_layer(layer);
        throw;
    }
    {
        std::lock_guard<std::mutex> lk(st.mutex);
        for (const auto & d : list) {
            st.slot_to_expert[(size_t) d.slot] = d.expert;
            st.expert_to_slot[(size_t) d.expert] = d.slot;
        }
        st.n_prefetch_published += list.size();
    }
    list.clear();
}
