// MoE slot runtime: L0 anchor/LUT/lookahead prefetch arming, ubatch setup,
// predictor state, and cross-layer lookahead prediction & momentum engine.

#include "llama-moe-slot-impl.h"
#include "llama-moe-lookahead-momentum.h"

using namespace llama_moe_detail;

bool llama_moe_slot_runtime::prefill_cache_warmed() const {
    // Prefer a fully disjoint layer over a hybrid layer so Turn 2 (after Decode
    // reset hybrid L0/L1 while disjoint L2..L31 stayed warm) does not trigger a
    // full 32-layer re-warm; L0/L1 auto-rewarm individually via need_ram_cache_warm.
    for (const auto & st : pimpl->layers) {
        if (!st.dec_overlaps_prefill && pimpl->prefill_dec_ram_hit_eligible(st)) {
            return st.dec_warmed_once.load(std::memory_order_acquire);
        }
    }
    for (const auto & st : pimpl->layers) {
        if (pimpl->prefill_dec_ram_hit_eligible(st)) {
            return st.dec_warmed_once.load(std::memory_order_acquire);
        }
    }
    return false;
}

bool llama_moe_slot_runtime::has_prefill_l0_mask() const {
    if (!pimpl || pimpl->n_expert <= 0 || (int) pimpl->pf_l0_last_mask.size() != pimpl->n_expert) {
        return false;
    }
    int n_set = 0;
    for (uint8_t v : pimpl->pf_l0_last_mask) {
        if (v && ++n_set >= 16) {
            return true;
        }
    }
    return false;
}

void llama_moe_slot_runtime::prefetch_first_layer(int n_rows) {
    if (pimpl && pimpl->full_resident_identity_active.load(std::memory_order_acquire)) {
        return;
    }
    if (n_rows <= lookahead_prefetch_max_rows() || !pimpl->prefill_pf_active()) {
        return;
    }
    if (n_rows < 192 && !has_prefill_l0_mask()) {
        return;
    }
    const int l0 = pimpl->first_moe_layer;
    if (l0 < 0 || (size_t) l0 >= pimpl->layers.size() || !pimpl->layers[(size_t) l0].enabled) {
        return;
    }
    ensure_unparked();
    pimpl->abort_all_decode_split();
    if (pimpl->lookahead.enabled) {
        pimpl->lookahead.reset();
        pimpl->lookahead.drain();
    }
    pimpl->prefill_warm_drain();
    pimpl->prefill_pf_drain(true);
    if (pimpl->pf_shared_routes_active) {
        // Ensure prior chunk's async DSP execution on Bank 0 has completed before
        // overwriting Bank 0's delta chunks / route tables for Layer 0, and open
        // the quiesced-DSP window for prealloc/L0 delta mapping until begin_graph_step().
        pimpl->sync_pf_dsp();
        if (pimpl->pf_delta_pool_active) {
            std::lock_guard<std::mutex> alock(pimpl->pf_delta_alloc_mtx);
            pimpl->pf_delta_graph_in_flight = false;
        }
        pimpl->pf_chunk_gen.fetch_add(1, std::memory_order_acq_rel);
        pimpl->reset_pf_delta_cursors();
    }
    if (pimpl->protected_layer >= 0) {
        auto & previous = pimpl->layers[(size_t) pimpl->protected_layer];
        std::lock_guard<std::mutex> release(previous.mutex);
        if (previous.manager) {
            previous.manager->release_selected();
        } else {
            std::fill(previous.protected_experts.begin(), previous.protected_experts.end(), 0);
        }
        pimpl->protected_layer = -1;
    }
    if (pimpl->model.moe_phase_reuse()) {
        const bool leaving_window = pimpl->was_window.load(std::memory_order_acquire);
        for (auto & st : pimpl->layers) {
            if (!st.enabled || !st.dec_overlaps_prefill) continue;
            // Hybrid-reusable layers preserve disjoint decode families and
            // exclusive prefill-bank families across consecutive prefill chunks
            // (!leaving_window). Returning from decode (leaving_window) resets both.
            if (st.prefill_hybrid_reuse && !leaving_window) continue;
            std::lock_guard<std::mutex> lk(st.mutex);
            if (st.manager) st.manager->reset_binding();
            pimpl->clear_layer_cache(st);
            st.clear_pf_exclusive_resident();
            st.dec_warmed_once.store(false, std::memory_order_release);
            st.dec_warmed_wide.store(false, std::memory_order_release);
            ++pimpl->step_telemetry.cleared_decode_layers;
        }
        if (leaving_window) {
            // Prefill Bank 0 is about to be written for L0; publish phase exit so
            // process_prepare_layer_phase does not double-reset L0 after prefetch.
            pimpl->was_window.store(false, std::memory_order_release);
        }
    }
    std::vector<int32_t> pf_all;
    if ((int) pimpl->pf_l0_last_mask.size() == pimpl->n_expert) {
        pf_all.reserve((size_t) pimpl->n_expert);
        for (int32_t e = 0; e < pimpl->n_expert; ++e) {
            if (pimpl->pf_l0_last_mask[(size_t) e]) {
                pf_all.push_back(e);
            }
        }
    }
    if (pf_all.size() < 16) {
        if (n_rows < 192) {
            return;
        }
        pf_all.resize((size_t) pimpl->n_expert);
        for (int32_t e = 0; e < pimpl->n_expert; ++e) {
            pf_all[(size_t) e] = e;
        }
    }
    if (pimpl->env.prefill_profile) {
        pimpl->pf_prof.chunk_idx++;
        pimpl->pf_prof.reset_chunk();
        pimpl->pf_prof.chunk_reset_by_l0 = true;
    }
    // On Turn 2+ (after Decode freed pf_delta_owned) or after a partial cancel
    // (e.g. progressive_boot_step joined prealloc after >=1 chunk landed), kick
    // async delta prealloc BEFORE submitting Layer 0 so missing chunks top up
    // incrementally in parallel with Layer 0 UFS I/O (no-op when already full).
    if (pimpl->pf_delta_pool_active && pimpl->env.prefill_delta_prealloc &&
        !pimpl->pf_delta_prealloc_active.load(std::memory_order_acquire)) {
        pimpl->prealloc_pf_delta_pool_async(n_rows);
    }
    auto l0_prio = llama_moe::snapshot_prev_chunk_priority(
        pimpl->layers[(size_t) l0].pf_prev_chunk_freq, pimpl->n_expert);
    const int64_t l0_hint = pimpl->prefill_turn_tokens.load(std::memory_order_acquire) + (n_rows > 8 ? (int64_t) n_rows : 0);
    pimpl->prefill_pf_l0_turn_tokens_hint.store(l0_hint, std::memory_order_release);
    pimpl->prefill_pf_submit(l0, std::move(pf_all), std::move(l0_prio));
    pimpl->prefill_pf_first_layer_primed = true;
}

void llama_moe_slot_runtime::cancel_first_layer_prefetch() {
    pimpl->prefill_pf_drain(true);
    pimpl->join_pf_delta_prealloc(/*cancel=*/true);
    pimpl->prefill_pf_first_layer_primed = false;
    pimpl->prefill_pf_l0_turn_tokens_hint.store(0, std::memory_order_release);
    pimpl->pf_prof.chunk_reset_by_l0 = false;
}

void llama_moe_slot_runtime::prealloc_pf_delta_pool_async() {
    if (pimpl && pimpl->full_resident_identity_active.load(std::memory_order_acquire)) {
        return;
    }
    pimpl->prealloc_pf_delta_pool_async();
}

void llama_moe_slot_runtime::observe_l0_experts(const int32_t * expert_ids, int32_t n_rows, int32_t stride) {
    if (!momentum_state || !momentum_state->l0_lut.enabled() ||
        !expert_ids || n_rows <= 0 || stride <= 0) {
        return;
    }
    if ((int32_t) momentum_state->cur_tokens.size() != n_rows) {
        return;
    }
    if (pimpl && pimpl->active_step_epoch != 0) {
        // Stage observations until FIFO step settlement so cancelled/failed
        // submissions never pollute the L0 token-to-expert LUT.
        const size_t total = (size_t) n_rows * (size_t) stride;
        momentum_state->pending_l0.assign(expert_ids, expert_ids + total);
        momentum_state->pending_l0_stride = stride;
        return;
    }
    momentum_state->l0_lut.update_batch(
        momentum_state->cur_tokens.data(), expert_ids, n_rows, stride);
}

bool llama_moe_slot_runtime::arm_l0_lookahead(
        int32_t layer,
        const std::vector<int32_t> & pred,
        uint64_t epoch,
        int32_t rows) {
    auto & la = pimpl->lookahead;
    if (!la.enabled || !la.window_mode || la.read_n <= 0 ||
        layer < 0 || layer > la.last_moe_layer || pred.empty()) {
        return false;
    }
    if (la.enqueue_fn) {
        lookahead_expert_prefetch::job_meta job;
        std::unique_lock<std::mutex> lock(la.mtx);
        if (la.quit || la.pending_jobs >= std::max(1, la.queue_cap)) {
            if (!la.quit) {
                ++la.n_arm_skipped;
            }
            return false;
        }
        if (la.arm_seen.size() != (size_t) la.n_expert) {
            la.arm_seen.resize((size_t) la.n_expert);
        }
        if (!la.arm_seen.empty()) {
            std::memset(la.arm_seen.data(), 0, la.arm_seen.size());
        }
        for (int32_t expert : pred) {
            if (job.n >= la.read_n || job.n >= lookahead_expert_prefetch::kMaxDepth) {
                break;
            }
            if (expert < 0 || expert >= la.n_expert || la.arm_seen[(size_t) expert]) {
                continue;
            }
            la.arm_seen[(size_t) expert] = 1;
            job.expert[job.n++] = expert;
        }
        if (!job.n) {
            return false;
        }
        for (int k = job.n; k < lookahead_expert_prefetch::kMaxDepth; ++k) {
            job.expert[k] = -1;
        }
        job.layer = layer;
        job.epoch = epoch;
        job.rows = rows;
        job.to_window = true;
        job.arm_ns = la.timing_enabled || (la.handoff && la.handoff->enabled()) ? now_ns() : 0;
        const uint64_t id = la.next_job++;
        job.id = id;
        la.jobs.emplace(id, job);
        ++la.pending_jobs;
        lock.unlock();

        std::array<lookahead_expert_prefetch::task, lookahead_expert_prefetch::kMaxDepth> tasks;
        int count = 0;
        try {
            std::mutex * tgt_mtx = (la.layer_mutex_fn && la.enqueue_unlocked_fn) ? la.layer_mutex_fn(layer) : nullptr;
            std::unique_lock<std::mutex> layer_lk;
            if (tgt_mtx) {
                layer_lk = std::unique_lock<std::mutex>(*tgt_mtx);
            }
            for (int k = 0; k < job.n; ++k) {
                const auto registered = tgt_mtx
                    ? la.enqueue_unlocked_fn(layer, job.expert[k], epoch, id, rows)
                    : la.enqueue_fn(layer, job.expert[k], epoch, id, rows);
                if (registered.action != llama_moe::slot_manager::outcome::created) {
                    continue;
                }
                tasks[(size_t) count++] = lookahead_expert_prefetch::task{
                    layer, -1, true, job.expert[k], id, job.arm_ns, epoch, rows, registered.request};
            }
            if (layer_lk.owns_lock()) {
                layer_lk.unlock();
            }
            lock.lock();
            if (la.quit) {
                throw std::runtime_error("MoE prefetch stopped during L0 submission");
            }
            size_t pushed = 0;
            try {
                for (int i = 0; i < count; ++i) {
                    la.queue.push_back(tasks[(size_t) i]);
                    ++pushed;
                }
            } catch (...) {
                while (pushed) {
                    la.queue.pop_back();
                    --pushed;
                }
                la.sync_queued_count_locked();
                throw;
            }
            la.sync_queued_count_locked();
            la.jobs.at(id).remaining = count;
            if (!count) {
                la.jobs.erase(id);
                --la.pending_jobs;
                la.cv_done.notify_all();
            }
            if (la.timing_enabled) {
                la.timings[(size_t) layer].epoch = epoch;
                la.timings[(size_t) layer].arm_ns = job.arm_ns;
            }
            ++la.n_armed;
            lock.unlock();
            if (count == 1) {
                la.cv_go.notify_one();
            } else if (count > 1) {
                la.cv_go.notify_all();
            }
        } catch (...) {
            if (lock.owns_lock()) {
                lock.unlock();
            }
            if (la.cancel_fn) {
                for (int i = 0; i < count; ++i) {
                    la.cancel_fn(layer, tasks[(size_t) i].request);
                }
            }
            lock.lock();
            if (la.jobs.erase(id)) {
                --la.pending_jobs;
            }
            lock.unlock();
            la.cv_done.notify_all();
            return false;
        }
        return count > 0;
    }

    // Unmanaged window-mode L0 prefetch submission.
    lookahead_expert_prefetch::job_meta job;
    std::unique_lock<std::mutex> lk(la.mtx);
    if (la.quit || la.pending_jobs >= std::max(1, la.queue_cap)) {
        if (!la.quit) {
            la.n_arm_skipped.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    }
    if (la.arm_seen.size() != (size_t) la.n_expert) {
        la.arm_seen.resize((size_t) la.n_expert);
    }
    if (!la.arm_seen.empty()) {
        std::memset(la.arm_seen.data(), 0, la.arm_seen.size());
    }
    for (int32_t expert : pred) {
        if (job.n >= la.read_n || job.n >= lookahead_expert_prefetch::kMaxDepth) {
            break;
        }
        if (expert < 0 || expert >= la.n_expert || la.arm_seen[(size_t) expert]) {
            continue;
        }
        la.arm_seen[(size_t) expert] = 1;
        job.expert[job.n++] = expert;
    }
    if (!job.n) {
        return false;
    }
    for (int k = job.n; k < lookahead_expert_prefetch::kMaxDepth; ++k) {
        job.expert[k] = -1;
    }
    job.layer = layer;
    job.epoch = epoch;
    job.rows = rows;
    job.to_window = true;
    job.remaining = job.n;
    job.arm_ns = la.timing_enabled ? now_ns() : 0;
    const uint64_t id = la.next_job++;
    job.id = id;
    la.jobs.emplace(id, job);
    ++la.pending_jobs;
    for (int k = 0; k < job.n; ++k) {
        la.queue.push_back(lookahead_expert_prefetch::task{
            layer, -1, true, job.expert[k], id, job.arm_ns, epoch, rows, {}});
    }
    la.sync_queued_count_locked();
    if (la.timing_enabled) {
        la.timings[(size_t) layer].epoch = epoch;
        la.timings[(size_t) layer].arm_ns = job.arm_ns;
    }
    la.n_armed.fetch_add(1, std::memory_order_relaxed);
    lk.unlock();
    if (job.n == 1) {
        la.cv_go.notify_one();
    } else if (job.n > 1) {
        la.cv_go.notify_all();
    }
    return true;
}

bool llama_moe_slot_runtime::arm_l0_lut(
        const int32_t * tokens,
        int32_t n_tokens,
        int32_t max_reads_cap) {
    if (!momentum_state || !pimpl || !momentum_state->l0_lut.enabled() || !tokens || n_tokens <= 0) {
        return false;
    }
    if (n_tokens > pimpl->window_max_rows || n_tokens > lookahead_prefetch_max_rows()) {
        return false;
    }
    if (!pimpl->lookahead.enabled || !pimpl->lookahead.window_mode ||
        pimpl->lookahead.read_n <= 0 || pimpl->decode_window <= 0) {
        return false;
    }
    const int32_t eff_pf_depth = pimpl->effective_lookahead_depth();
    if (eff_pf_depth <= 0) {
        return false;
    }
    // Only arm after decode-window phase is live and unparked so we never race
    // prefill workers, phase switching, or parked memory teardown.
    if (!pimpl->was_window.load(std::memory_order_acquire) ||
        pimpl->parked.load(std::memory_order_acquire)) {
        return false;
    }
    const int32_t l0 = pimpl->first_moe_layer;
    if (l0 < 0 || (size_t) l0 >= pimpl->layers.size()) {
        return false;
    }
    auto & st = pimpl->layers[(size_t) l0];
    if (!st.enabled || st.slab_released ||
        st.dsp_fastpath_ready.load(std::memory_order_acquire) ||
        pimpl->layer_stage2_bypasses_lookahead(st, n_tokens)) {
        return false;
    }
    // Keep L0 LUT prefetch OFF at high decode windows (W >= 192 or L0 residency >= 85%)
    // for zero regression on warm/high-residency regimes.
    const int32_t eff_w = st.window_width > 0 ? st.window_width : pimpl->decode_window.load(std::memory_order_relaxed);
    if (pimpl->decode_window >= 192 || eff_w >= 192 ||
        (pimpl->n_expert > 0 && (double) eff_w * 100.0 / (double) pimpl->n_expert >= 85.0)) {
        return false;
    }
    // Respect chunk_paging base-only / pressure-shrunk throttling.
    int32_t shrunk_cap = 0;
    if (pimpl->chunk_paging && st.k8_missing != 0) {
        const int32_t base_slots = pimpl->pager
            ? pimpl->pager->base_chunks() * pimpl->pager->slots_per_chunk()
            : 0;
        int32_t backed_slots = 0;
        if (st.manager) {
            backed_slots = st.manager->backed_slots();
        } else if (pimpl->pager) {
            const int32_t pl = pimpl->chunk_paging_pl((size_t) l0);
            if (pl >= 0) {
                backed_slots = pimpl->pager->resident_chunks_in_layer(pl) *
                               pimpl->pager->slots_per_chunk();
            }
        }
        const bool pressure_shrunk = pimpl->pager &&
            pimpl->chunk_paging_full_budget_chunks > 0 &&
            pimpl->pager->resident_chunks() < pimpl->chunk_paging_full_budget_chunks;
        if (backed_slots <= base_slots) {
            return false;
        }
        if (pressure_shrunk) {
            if (pimpl->shrunk_pf_cap <= 0) {
                return false;
            }
            shrunk_cap = pimpl->shrunk_pf_cap;
        }
    }

    auto & hit_ids = momentum_state->scratch_l0_hit_ids;
    const int32_t hit_rows = momentum_state->l0_lut.lookup_batch(tokens, n_tokens, hit_ids);
    if (hit_rows <= 0) {
        return false;
    }
    const int32_t n_used = momentum_state->l0_lut.n_used();
    const int32_t active_width = std::max<int32_t>(1, std::min(n_used, eff_pf_depth));
    auto & pred = momentum_state->scratch_l0_pred;
    llama_moe::precision_filter_predicted_experts(
        hit_ids.data(), hit_rows, n_used, /*kb=*/0, n_used, active_width,
        pimpl->n_expert, /*far_horizon=*/false, pred, /*max_candidates=*/0, hit_ids.size());
    if (pred.empty()) {
        return false;
    }
    if (shrunk_cap > 0 && (int32_t) pred.size() > shrunk_cap) {
        pred.resize((size_t) shrunk_cap);
    }

    int32_t cap = max_reads_cap > 0
        ? max_reads_cap
        : pimpl->adaptive_lookahead.effective_uncached_cap(false, eff_pf_depth);
    if (shrunk_cap > 0 && cap > shrunk_cap) {
        cap = shrunk_cap;
    }
    auto & need_read = momentum_state->scratch_l0_need_read;
    need_read.clear();
    if (pimpl->direct_prefetch && pimpl->global_slots) {
        std::lock_guard<std::mutex> lock(pimpl->packed_mutex);
        for (int32_t e : pred) {
            if (!pimpl->global_slots->contains(l0, e)) {
                need_read.push_back(e);
            }
        }
    } else {
        std::lock_guard<std::mutex> lk(st.mutex);
        for (int32_t e : pred) {
            if (e >= 0 && e < pimpl->n_expert && pimpl->cached_slot(st, e, true) < 0) {
                need_read.push_back(e);
            }
        }
    }
    pimpl->lookahead.n_pred_cached.fetch_add(pred.size() - need_read.size(), std::memory_order_relaxed);
    if (need_read.empty()) {
        return false;
    }
    if (cap > 0 && (int32_t) need_read.size() > cap) {
        need_read.resize((size_t) cap);
    }
    {
        std::lock_guard<std::mutex> lk(pimpl->pred_mtx);
        pimpl->predicted[(size_t) l0].assign(pred.begin(), pred.end());
        pimpl->pred_hint[(size_t) l0].assign(pred.begin(), pred.end());
    }
    if (arm_l0_lookahead(l0, need_read, pimpl->graph_epoch + 1, n_tokens)) {
        momentum_state->l0_lut.record_arm(need_read.size());
        return true;
    }
    return false;
}

void llama_moe_slot_runtime::prefetch_anchor(const int32_t * tokens, int32_t n_tokens) {
    if (!momentum_state || !pimpl || !tokens || n_tokens <= 0) {
        return;
    }
    if (pimpl->full_resident_identity_active.load(std::memory_order_acquire)) {
        return;
    }
    if (pimpl->decode_active.load(std::memory_order_acquire) != 0) {
        return;
    }
    // Pre-arm anchor token(s)' L0 experts during the idle UFS window while the
    // speculative draft model runs on DSP. Allow up to n_used (8) reads since
    // flash is completely idle and the anchor token is guaranteed to be row 0.
    const int32_t cap = std::max<int32_t>(1, momentum_state->l0_lut.n_used());
    (void) arm_l0_lut(tokens, n_tokens, cap);
}

void llama_moe_slot_runtime::begin_ubatch(
        const int32_t * tokens,
        const int32_t * pos,
        int32_t n_tokens,
        bool single_seq,
        int32_t seq_id) {
    if (pimpl) {
        pimpl->cur_ubatch_tokens = n_tokens;
    }
    if (!momentum_state || !pimpl) {
        return;
    }
    // Feature A: track token positions for residual-momentum ring indexing.
    momentum_state->momentum.begin_ubatch(pos, n_tokens, single_seq, seq_id);

    // Feature B: capture current ubatch tokens for L0 LUT updates (prefill + decode).
    momentum_state->pending_l0.clear();
    momentum_state->pending_l0_stride = 0;
    if (momentum_state->l0_lut.enabled() && tokens && n_tokens > 0) {
        momentum_state->cur_tokens.assign(tokens, tokens + n_tokens);
    } else {
        momentum_state->cur_tokens.clear();
    }

    // Arm async L0 LUT prefetch before set_inputs() + tok_embd + L0 attention/GDN.
    const int32_t l0_cap = n_tokens > 1 ? std::max<int32_t>(1, momentum_state->l0_lut.n_used()) : 0;
    (void) arm_l0_lut(tokens, n_tokens, l0_cap);
}

void llama_moe_slot_runtime::set_lookahead_prefetch_depth(int depth) {
    if (depth > 0 && pimpl->shared_decode_cache) {
        moe_log("shared-decode: reject lookahead depth=%d", depth);
        return;
    }
    if (pimpl->managers_active()) {
        if (depth > 0 && (!pimpl->lookahead.window_mode || depth > pimpl->prefetch_slots)) {
            moe_log("slot-manager: reject depth=%d (reserved=%d window=%d); tensor layout rebuild required",
                    depth, pimpl->prefetch_slots, (int) pimpl->lookahead.window_mode);
            return;
        }
        // A phase/depth mutation never races an old task writing its binding.
        pimpl->lookahead.drain();
        if (depth <= 0) for (auto & state : pimpl->layers) {
            if (!state.manager) continue;
            std::lock_guard<std::mutex> lock(state.mutex); state.manager->set_hints({});
        }
    }
    pimpl->lookahead.set_depth(depth);
    const int32_t cur_depth = pimpl->lookahead.enabled ? pimpl->lookahead.depth : 0;
    pimpl->lookahead_configured_read_n = (pimpl->env.prefetch_read >= 0 && pimpl->env.prefetch_read <= cur_depth)
        ? pimpl->env.prefetch_read : cur_depth;
    pimpl->lookahead.read_n = pimpl->lookahead_configured_read_n;
    pimpl->configure_adaptive_lookahead(cur_depth);
    pimpl->dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
    if (pimpl->managers_active()) for (auto & state : pimpl->layers) {
        if (!state.manager) continue;
        std::lock_guard<std::mutex> lock(state.mutex);
        state.manager->set_prefetch_limit(cur_depth);
    }
}

void llama_moe_slot_runtime::set_lookahead_pred(ggml_tensor * pred_ids) {
    pimpl->lookahead_pending = pred_ids;
}

ggml_tensor * llama_moe_slot_runtime::predictor_state(
        int64_t ne0, int64_t ne1, ggml_backend_buffer_type_t buft) {
    if (pimpl->pred_state != nullptr) {
        GGML_ASSERT(pimpl->pred_state->ne[0] == ne0 && pimpl->pred_state->ne[1] == ne1);
        return pimpl->pred_state;
    }
    if (!buft || ne0 <= 0 || ne1 <= 0) {
        return nullptr;
    }
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 2,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    pimpl->pred_ctx.reset(ggml_init(params));
    if (!pimpl->pred_ctx) {
        throw std::runtime_error("predictor_state: ggml_init failed");
    }
    pimpl->pred_state = ggml_new_tensor_2d(pimpl->pred_ctx.get(), GGML_TYPE_F32, ne0, ne1);
    ggml_set_name(pimpl->pred_state, "moe_pred_prev_state");
    pimpl->pred_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(pimpl->pred_ctx.get(), buft));
    if (!pimpl->pred_buf) {
        pimpl->pred_state = nullptr;
        pimpl->pred_ctx.reset();
        throw std::runtime_error("predictor_state: buffer allocation failed");
    }
    ggml_backend_buffer_clear(pimpl->pred_buf.get(), 0);
    pimpl->pred_step = 0;
    return pimpl->pred_state;
}

uint64_t & llama_moe_slot_runtime::predictor_step() {
    return pimpl->pred_step;
}

static void read_f32_logits_tensor(const ggml_tensor * tensor, std::vector<float> & out) {
    const int64_t n_cols = tensor->ne[0];
    const int64_t n_rows = tensor->ne[1];
    out.resize((size_t) n_cols * (size_t) n_rows);
    const size_t row_bytes   = (size_t) n_cols * sizeof(float);
    const size_t total_bytes = row_bytes * (size_t) n_rows;
    const bool contiguous    = tensor->nb[0] == sizeof(float) && tensor->nb[1] == row_bytes;
    if (tensor->buffer == nullptr || ggml_backend_buffer_is_host(tensor->buffer)) {
        const uint8_t * src = static_cast<const uint8_t *>(tensor->data);
        if (contiguous) {
            std::memcpy(out.data(), src, total_bytes);
            return;
        }
        for (int64_t r = 0; r < n_rows; ++r) {
            std::memcpy(out.data() + (size_t) r * (size_t) n_cols,
                        src + (size_t) r * tensor->nb[1], row_bytes);
        }
        return;
    }
    if (contiguous) {
        ggml_backend_tensor_get(tensor, out.data(), 0, total_bytes);
        return;
    }
    for (int64_t r = 0; r < n_rows; ++r) {
        ggml_backend_tensor_get(tensor,
                                out.data() + (size_t) r * (size_t) n_cols,
                                (size_t) r * tensor->nb[1],
                                row_bytes);
    }
}

void llama_moe_slot_runtime::impl::snapshot_lookahead_pred_for_phase_b(
        const ggml_tensor * lookahead_pred, decode_phase_b_state & ds) {
    ds.has_lookahead_pred = false;
    if (!lookahead_pred) {
        return;
    }
    ds.lookahead_type = lookahead_pred->type;
    ds.lookahead_ne0  = lookahead_pred->ne[0];
    ds.lookahead_ne1  = lookahead_pred->ne[1];
    if (lookahead_pred->type == GGML_TYPE_F32) {
        const size_t n_cols = (size_t) lookahead_pred->ne[0];
        const size_t n_r    = (size_t) lookahead_pred->ne[1];
        const size_t row_bytes = n_cols * sizeof(float);
        const bool contiguous = lookahead_pred->nb[0] == sizeof(float) &&
                                (n_r <= 1 || lookahead_pred->nb[1] == row_bytes);
        if (const uint8_t * hsrc = host_data(lookahead_pred)) {
            ds.lookahead_f32.resize(n_cols * n_r);
            if (contiguous) {
                std::memcpy(ds.lookahead_f32.data(), hsrc, n_r * row_bytes);
            } else {
                for (size_t r = 0; r < n_r; ++r) {
                    std::memcpy(ds.lookahead_f32.data() + r * n_cols,
                                hsrc + r * lookahead_pred->nb[1], row_bytes);
                }
            }
        } else {
            read_f32_logits_tensor(lookahead_pred, ds.lookahead_f32);
        }
        ds.has_lookahead_pred = true;
    } else if (lookahead_pred->type == GGML_TYPE_I32) {
        read_i32_ids(lookahead_pred, ds.lookahead_i32);
        ds.has_lookahead_pred = true;
    }
}

void llama_moe_slot_runtime::impl::process_lookahead_predictions_from_snapshot(
        int layer, layer_state & state, decode_phase_b_state & ds) {
    if (!ds.has_lookahead_pred) {
        return;
    }
    ds.has_lookahead_pred = false;
    process_lookahead_predictions_core(layer, state, ds.eff_pf_depth, ds.n_rows, ds.trace_context, nullptr, &ds);
}

void llama_moe_slot_runtime::impl::process_lookahead_predictions(
        int layer, layer_state & state, const ggml_tensor * lookahead_pred,
        int32_t eff_pf_depth, int32_t n_rows, const moe_handoff_context & trace_context) {
    process_lookahead_predictions_core(layer, state, eff_pf_depth, n_rows, trace_context, lookahead_pred, nullptr);
}

void llama_moe_slot_runtime::impl::process_lookahead_predictions_core(
        int layer, layer_state & state, int32_t eff_pf_depth, int32_t n_rows,
        const moe_handoff_context & trace_context,
        const ggml_tensor * lookahead_pred,
        const decode_phase_b_state * snap) {
    auto & all_ids = state.scratch_all_ids;
    int32_t ranks_total = 0;
    int32_t rows        = 0;
    int32_t horizon     = 0;

    const ggml_type pred_type = snap ? snap->lookahead_type : lookahead_pred->type;
    const int64_t pred_ne0    = snap ? snap->lookahead_ne0  : lookahead_pred->ne[0];
    const int64_t pred_ne1    = snap ? snap->lookahead_ne1  : lookahead_pred->ne[1];

    if (pred_type == GGML_TYPE_F32 &&
        owner_runtime && owner_runtime->momentum_state &&
        pred_ne0 == n_expert && n_rows > 0 &&
        pred_ne1 >= n_rows && (pred_ne1 % n_rows) == 0) {
        auto * ms = owner_runtime->momentum_state.get();
        const float * logits_ptr = nullptr;
        if (snap) {
            logits_ptr = snap->lookahead_f32.data();
        } else {
            auto c = trace_context; c.source = "prediction";
            moe_handoff_span get(handoff_trace, "PRED_GET_BEGIN", "PRED_GET_DONE", c);
            const size_t row_bytes = (size_t) lookahead_pred->ne[0] * sizeof(float);
            const bool contiguous = lookahead_pred->nb[0] == sizeof(float) &&
                                    (lookahead_pred->ne[1] <= 1 || lookahead_pred->nb[1] == row_bytes);
            if (const uint8_t * hsrc = host_data(lookahead_pred)) {
                if (contiguous && (reinterpret_cast<uintptr_t>(hsrc) % alignof(float)) == 0) {
                    // Direct zero-copy, zero-lock read from host-mapped backend buffer
                    // (scheduler already synchronized HTP before invoking CPU map_custom).
                    logits_ptr = reinterpret_cast<const float *>(hsrc);
                } else {
                    const int64_t n_cols = lookahead_pred->ne[0];
                    const int64_t n_r    = lookahead_pred->ne[1];
                    ms->scratch_logits.resize((size_t) n_cols * (size_t) n_r);
                    if (contiguous) {
                        std::memcpy(ms->scratch_logits.data(), hsrc, (size_t) n_r * row_bytes);
                    } else {
                        for (int64_t r = 0; r < n_r; ++r) {
                            std::memcpy(ms->scratch_logits.data() + (size_t) r * (size_t) n_cols,
                                        hsrc + (size_t) r * lookahead_pred->nb[1], row_bytes);
                        }
                    }
                    logits_ptr = ms->scratch_logits.data();
                }
            } else {
                read_f32_logits_tensor(lookahead_pred, ms->scratch_logits);
                logits_ptr = ms->scratch_logits.data();
            }
            get.complete();
        }
        // Block 0 holds cur_logits (z_true for `layer`); update delta_z_ring[layer].
        ms->momentum.observe_cur_logits(layer, graph_epoch, logits_ptr, n_rows);

        const int32_t n_blocks    = (int32_t) (pred_ne1 / n_rows);
        const int32_t horizon_eff = std::min<int32_t>(env.lookahead_horizon, n_blocks - 1);
        if (horizon_eff <= 0) {
            return;
        }
        // Precision filter scans at most top-8 (near) / top-6 (far), so capping CPU top-K at 8
        // avoids sorting tail ranks 9..16 that are never consumed.
        const int32_t depth_k = std::max<int32_t>(
            1, std::min<int32_t>(8, std::min<int32_t>(n_expert, std::min<int32_t>(std::max(1, lookahead.depth), eff_pf_depth))));
        ranks_total = horizon_eff * depth_k;
        rows        = n_rows;
        horizon     = horizon_eff;
        all_ids.resize((size_t) rows * (size_t) ranks_total);
        const size_t block_floats = (size_t) rows * (size_t) n_expert;
        for (int32_t kb = 0; kb < horizon_eff; ++kb) {
            const int32_t target = layer + kb + 1;
            const int32_t kb_k = (kb > 0 && rows > 1) ? std::min<int32_t>(depth_k, 6) : depth_k;
            const float * pf_block = logits_ptr + (size_t) (kb + 1) * block_floats;
            ms->momentum.predict_topk(
                target, kb, graph_epoch, pf_block, rows, kb_k,
                all_ids.data(), ranks_total, depth_k);
        }
    } else {
        // pred 的形状是 [horizon*depth, rows]：ne0 上连着 horizon 个目标层，
        // 第 kb 块（0 基）= 目标层 `layer + kb + 1`。horizon==1 时与旧行为完全一致。
        ranks_total = (int32_t) pred_ne0;
        rows        = (int32_t) pred_ne1;
        const int32_t depth       = std::max(1, lookahead.depth);
        const int32_t horizon_env = env.lookahead_horizon;
        // 建图侧按 depth 插了 H 块、运行侧按 horizon 切块；两边不一致会**沿 ne0 切错**，
        // 把第 A 层的分数当成第 B 层的。所以这里以**张量实际宽度**为准夹紧：
        // ranks_total 必须是 depth 的整数倍，horizon 不能超过实际块数。
        horizon = std::max(1, std::min(horizon_env, ranks_total / depth));
        if (ranks_total % depth != 0) {
            // 预测张量宽度不是 depth 的整数倍 —— 只能按 1 块处理（防御）。
            horizon = 1;
        }
        if (horizon != horizon_env) {
            // 出现这种夹紧有**两种正常来源**，不能笼统解释成"尾部层现象"：
            //   1. qwen35moe 的建图循环 `k <= horizon && il + k < n_layer` —— 靠后的层
            //      能建出的块数依次是 H-1、H-2……（H=8 时尾部 7…1 块）；
            //   2. qwen3moe 等只建 1 块预测的路径 —— **每一层**都会退到 1 块。
            // 日志带 layer，且只打前 16 条；**限流后可见条数不等于实际次数**，
            // 所以另有 per-runtime 的累计计数 g_n_horizon_clamped，收尾打一行 summary。
            static std::atomic<int> clamp_logs{0};
            g_n_horizon_clamped.fetch_add(1, std::memory_order_relaxed);
            const int n_logged = clamp_logs.fetch_add(1, std::memory_order_relaxed);
            if (n_logged < 16) {   // 量化前 16 条，避免每层每步刷屏
                moe_log("lookahead-horizon: layer=%d 只建出 %d 块（请求 %d，depth=%d），夹到 %d%s",
                        (int) layer, (int) (ranks_total / depth), (int) horizon_env, (int) depth,
                        (int) horizon, n_logged == 15 ? "（后续同类日志已节流）" : "");
            }
        }

        if (snap) {
            if (ranks_total <= 0 || rows <= 0 ||
                snap->lookahead_i32.size() < (size_t) ranks_total * (size_t) rows) {
                return;
            }
            all_ids.assign(snap->lookahead_i32.begin(), snap->lookahead_i32.end());
        } else {
            auto c = trace_context; c.source = "prediction";
            moe_handoff_span get(handoff_trace, "PRED_GET_BEGIN", "PRED_GET_DONE", c);
            read_i32_ids(lookahead_pred, all_ids); get.complete();
        }
    }

    for (int32_t kb = 0; kb < horizon; ++kb) {
        const int32_t target = layer + kb + 1;
        if (target > last_moe_layer) {
            break;
        }
        const bool extra_h1_front = h1_front && layer == first_moe_layer && kb == 0 && horizon > 1;
        if (extra_h1_front) ++h1_front_eligible;
        const int32_t block_stride = ranks_total / horizon;   // 本块在张量里的 rank 步长（= configured depth）
        const int32_t active_width = std::max<int32_t>(1, std::min(block_stride, eff_pf_depth));
        if (handoff_trace.enabled()) {
            auto c = trace_context; c.layer = target; c.source = "prediction";
            for (int32_t row = 0; row < rows; ++row) for (int32_t rank = 0; rank < active_width; ++rank) {
                handoff_trace.emit("PRED_CANDIDATE", c, all_ids[(size_t) row * ranks_total + kb * block_stride + rank], row, rank);
            }
        }
        auto & pred = state.scratch_pred_out;
        const bool far_horizon = (kb > 0);
        if (rows > 1) {
            llama_moe::precision_filter_predicted_experts(
                    all_ids.data(), rows, ranks_total, kb, block_stride, active_width, n_expert,
                    far_horizon, pred, /*max_candidates=*/0, all_ids.size());
        } else {
            llama_moe::config::expand_predicted_experts(
                    all_ids.data(), rows, ranks_total, kb, block_stride, active_width, n_expert,
                    pred, state.scratch_pred_seen);
        }
        if (pred.empty()) {
            continue;
        }

        // 「缓存 + 预测」的结合点（零 I/O）：把预测留给**目标层**，
        // 它下一步淘汰时可以避开这些条目。不是预读 —— 不读任何字节。
        //
        // **两份预测，语义不同，必须分开存**（评审指出过这里曾经混在一起）：
        //   - `predicted[L]`  = **真正被 arm 的那一份**（来自 L-horizon，recall ≈71.6%）
        //     → 这是"已经读进缓存、绝不能又被淘汰出去"的集合，保护集必须与它一致；
        //   - `pred_hint[L]`  = 紧邻上一层给的预测（来自 L-1，recall ≈83%）
        //     → 精度更高，但不是我们读的那一份，只作为额外的淘汰提示。
        // 只用一个槽位时，后写覆盖先写（L-1 那份），保护集就和 arm 集分家了
        // —— 被读进来的专家反而没有保护，这正是白读的来源。
        {
            std::lock_guard<std::mutex> lk(pred_mtx);
            if (kb + 1 == horizon) {
                predicted[(size_t) target].assign(pred.begin(), pred.end());
            }
            if (kb == 0) {
                pred_hint[(size_t) target].assign(pred.begin(), pred.end());
            }
            auto & hist = pred_hist[(size_t) target];
            size_t & hlen = pred_hist_len[(size_t) target];
            if (hlen < hist.size()) {
                hist[hlen].first = layer;
                hist[hlen].second.assign(pred.begin(), pred.end());
            } else {
                hist.emplace_back(layer, pred);
            }
            ++hlen;
        }
        // **只给最远那一层 arm**。这一条是量出来的关键：
        //   每个目标层会被 K 个来源各预测一次（层 T-1 猜它=1 层提前、T-2 猜它=2 层…），
        //   如果每块都 arm，目标层实际读到的是 K 份预测的**并集**，密度远高于单份 →
        //   总字节上涨（实测 h4q4 比 h1q1 多读 28%），而带宽是瓶颈，于是更慢。
        //   只 arm 最远那份（k=horizon），每个目标层就只读一份预测，字节数与
        //   horizon=1 相同，但**发起时刻提前了 horizon 层** —— 这正是流水要的。
        // Optional first-layer coverage only: the original farthest job
        // keeps its read budget and still follows H1 in the existing loop.
        const bool refresh_far = llama_moe::prefetch_schedule::should_refresh_far(
            lookahead.refresh, horizon, kb, target, last_moe_layer);
        const bool refresh_near = llama_moe::prefetch_schedule::should_refresh_near(
            lookahead.refresh, horizon, env.lookahead_horizon, kb,
            target, first_moe_layer, last_moe_layer, extra_h1_front);
        const bool near_fill_arm = near_fill && chunk_pool_share_slots &&
            !extra_h1_front && kb == 0 && horizon > 1;
        const bool regular_arm = (kb + 1 == horizon || extra_h1_front);
        const int32_t total_uncached_cap = adaptive_lookahead.effective_uncached_cap(false, eff_pf_depth);
        const int32_t far_uncached_cap   = adaptive_lookahead.effective_uncached_cap(true,  eff_pf_depth);
        // Under chunk_paging, adapt speculative lookahead to each target layer's live capacity:
        //   - Full layer (k8_missing == 0): unchanged full lookahead.
        //   - Base-only layer (e.g. 2/4 chunks = 94 slots): skip lookahead I/O completely
        //     (keep zero-I/O pred_hint) so speculative reads cannot evict hot demand experts
        //     or saturate UFS under tight co-resident RAM pressure.
        //   - Partially shrunk layer (e.g. 3/4 chunks = 141 slots): keep lookahead active
        //     with a bounded top-K prediction cap (default 8; LLAMA_MOE_SHRUNK_PF_CAP=0
        //     disables prefetch on all shrunk layers) so the ~55% prefetch hit rate still
        //     hides per-layer demand misses without flooding UFS.
        bool skip_shrunk_prefetch = false;
        if (chunk_paging && target >= 0 && (size_t) target < layers.size() &&
            layers[(size_t) target].k8_missing != 0) {
            const int32_t prefetch_cap = shrunk_pf_cap;
            const auto & tgt_st = layers[(size_t) target];
            const int32_t base_slots = pager
                ? pager->base_chunks() * pager->slots_per_chunk()
                : 0;
            int32_t backed_slots = 0;
            if (tgt_st.manager) {
                backed_slots = tgt_st.manager->backed_slots();
            } else if (pager) {
                const int32_t pl = chunk_paging_pl((size_t) target);
                if (pl >= 0) {
                    backed_slots = pager->resident_chunks_in_layer(pl) *
                                   pager->slots_per_chunk();
                }
            }
            // Only throttle lookahead when the layer is at base_slots or the pager is
            // genuinely memory-pressure shrunk below its full budget (not when a full-budget
            // non-uniform virtual-ceiling layer intentionally holds 3/4 chunks = 120-156 slots).
            const bool pressure_shrunk = pager &&
                chunk_paging_full_budget_chunks > 0 &&
                pager->resident_chunks() < chunk_paging_full_budget_chunks;
            if (backed_slots <= base_slots) {
                skip_shrunk_prefetch = true;
            } else if (pressure_shrunk) {
                if (prefetch_cap <= 0) {
                    skip_shrunk_prefetch = true;
                } else if ((int32_t) pred.size() > prefetch_cap) {
                    pred.resize((size_t) prefetch_cap);
                }
            }
        }
        if (skip_shrunk_prefetch ||
            (target >= 0 && (size_t) target < layers.size() &&
             (layers[(size_t) target].dsp_fastpath_ready.load(std::memory_order_acquire) ||
              layer_stage2_bypasses_lookahead(layers[(size_t) target], rows)))) {
            // Keep pred_hint updated above; skip speculative UFS prefetch I/O while shrunk
            // or when the target layer is served by the DSP slot fast-path (Stage-1/Stage-2).
        } else if (refresh_far || refresh_near) {
            // Precision-gated uncached budget cap before entering arm_refreshed:
            //   - far  (k >= 2): submit at most `far_uncached_cap` uncached high-confidence experts.
            //   - near (k == 1): keep confirmed far-armed experts (so cancel_refresh_tasks does not
            //     cancel still-valid far work) and add at most `total_uncached_cap - already_spent`
            //     new uncached experts.
            // Always invoke arm_refreshed even when need_read is empty so the epoch plan is
            // registered (far) or refined/cancelled (near).
            auto & need_read = state.scratch_need_read;
            need_read.clear();
            if (need_read.capacity() < pred.size()) {
                need_read.reserve(pred.size());
            }
            auto & prior_armed = state.scratch_armed;
            if (refresh_near) {
                lookahead.refreshed_predictions_into(target, graph_epoch, prior_armed);
            } else {
                prior_armed.clear();
            }
            const int32_t already_spent = refresh_near ? (int32_t) prior_armed.size() : 0;
            const int32_t new_budget = refresh_near
                ? std::max<int32_t>(0, total_uncached_cap - already_spent)
                : far_uncached_cap;
            int32_t new_added = 0;
            size_t cached_skipped = 0;
            {
                auto & tgt = layers[(size_t) target];
                std::lock_guard<std::mutex> lk(tgt.mutex);
                for (int32_t e : pred) {
                    if (e < 0 || e >= n_expert) {
                        continue;
                    }
                    if (refresh_near &&
                        std::find(prior_armed.begin(), prior_armed.end(), e) != prior_armed.end()) {
                        need_read.push_back(e);
                        continue;
                    }
                    if (cached_slot(tgt, e, true) >= 0) {
                        ++cached_skipped;
                        continue;
                    }
                    if (new_added < new_budget) {
                        need_read.push_back(e);
                        ++new_added;
                    }
                }
            }
            if (cached_skipped > 0) {
                lookahead.n_pred_cached.fetch_add(cached_skipped, std::memory_order_relaxed);
            }
            if (lookahead.arm_refreshed(target, need_read, graph_epoch, n_rows, refresh_near, &prior_armed)) {
                std::lock_guard<std::mutex> lk(pred_mtx);
                predicted[(size_t) target].assign(prior_armed.begin(), prior_armed.end());
            }
        } else if (near_fill_arm || regular_arm) {
            // arm 前先去掉**目标层缓存里已有**的预测专家。
            // 它们本来就不需要读（worker 也会查表跳过），但会让批次看起来更大、
            // worker 跑得更久 —— 而队列满时 arm 是直接丢的。
            auto & need_read = state.scratch_need_read;
            need_read.clear();
            if (need_read.capacity() < pred.size()) {
                need_read.reserve(pred.size());
            }
            if (direct_prefetch) {
                std::lock_guard<std::mutex> lock(packed_mutex);
                for (int32_t e : pred) {
                    if (!global_slots->contains(target, e)) {
                        need_read.push_back(e);
                    }
                }
            } else {
                auto & tgt = layers[(size_t) target];
                std::lock_guard<std::mutex> lk(tgt.mutex);
                for (int32_t e : pred) {
                    if (e >= 0 && e < n_expert && cached_slot(tgt, e, true) < 0) {
                        need_read.push_back(e);
                    }
                }
            }
            lookahead.n_pred_cached.fetch_add(pred.size() - need_read.size(),
                                                     std::memory_order_relaxed);
            if (near_fill_arm && !need_read.empty()) {
                // The far job may still be installing its experts. Admit only
                // candidates absent from that prediction, in near-gate order.
                {
                    std::lock_guard<std::mutex> lock(pred_mtx);
                    const auto & far = predicted[(size_t) target];
                    need_read.erase(std::remove_if(need_read.begin(), need_read.end(), [&](int32_t e) {
                        return std::find(far.begin(), far.end(), e) != far.end();
                    }), need_read.end());
                }
                if (!need_read.empty()) {
                    if (need_read.size() > 2) need_read.resize(2);
                    lookahead.arm(target, need_read, graph_epoch, n_rows);
                }
            } else if (regular_arm && !need_read.empty()) {
                if (total_uncached_cap > 0 && (int32_t) need_read.size() > total_uncached_cap) {
                    need_read.resize((size_t) total_uncached_cap);
                }
                if (extra_h1_front) {
                    ++h1_front_attempted;
                    h1_front_candidate_ids += need_read.size();
                    {
                        std::lock_guard<std::mutex> lk(pred_mtx);
                        predicted[(size_t) target].assign(pred.begin(), pred.end());
                    }
                    auto c = trace_context; c.layer = target; c.source = "prefetch";
                    handoff_trace.emit("H1_FRONT_ARM", c, -1, -1, (int32_t) need_read.size());
                }
                lookahead.arm(target, need_read, graph_epoch, n_rows);
            }
        }
        // 记下 horizon 内各目标层的预测，供该层做 recall(k) 统计与扫描记录。
        if (sweep_fp && target < (int) sweep_pred.size()) {
            sweep_pred[target] = pred;
        }
    }
}
