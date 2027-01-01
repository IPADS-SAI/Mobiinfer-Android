// MoE slot runtime: per-layer prefill execution paths (split-overlap Phase A/B,
// chained prefill prefetch, tail-prefill UFS cap, and adaptive prefill thresholds).

#include "llama-moe-slot-impl.h"
#include "llama-moe-prefill-io.h"
#include "llama-moe-yield-internal.h"

using namespace llama_moe_detail;

void llama_moe_slot_runtime::process_prefill_phase_b(int layer, ggml_tensor * ids_b) {
    if (layer < 0 || layer >= (int) pimpl->layers.size()) {
        return;
    }
    if (pimpl->has_step_error()) {
        pimpl->write_error_slot_ids(layer, ids_b, /*partial_scatter=*/true);
        if ((size_t) layer < pimpl->phase_b_states.size()) {
            pimpl->phase_b_states[(size_t) layer].active = false;
            pimpl->phase_b_states[(size_t) layer].has_b  = false;
        }
        return;
    }
    if ((size_t) layer >= pimpl->phase_b_states.size() || !pimpl->phase_b_states[(size_t) layer].active) {
        pimpl->write_error_slot_ids(layer, ids_b, /*partial_scatter=*/true);
        return;
    }
    auto & pbs = pimpl->phase_b_states[(size_t) layer];
    auto & state = pimpl->layers[(size_t) layer];
    if (pbs.has_b) {
        const int64_t tw0 = now_ns();
        auto & bp = pimpl->bank_pf[layer & 1];
        std::unique_lock<std::mutex> lk(pimpl->prefill_pf_mtx);
        if (bp.layer == layer && !bp.complete && !pimpl->prefill_pf_stop_flag) {
            const bool yield_ok = llama_moe_detail::can_yield_during_install(
                *pimpl, state, layer, /*window_mode=*/false);
            if (yield_ok && llama_moe_detail::bubble_yield_wanted()) {
                lk.unlock();
                {
                    llama_moe_detail::moe_bubble_yield_guard bubble_guard(
                        layer, std::max<int32_t>(1, (int32_t) pbs.experts.size()),
                        /*is_prefill=*/true, yield_ok);
                    std::unique_lock<std::mutex> wait_lk(pimpl->prefill_pf_mtx);
                    pimpl->prefill_pf_cv.wait(wait_lk, [&]() {
                        return bp.layer != layer || bp.complete || pimpl->prefill_pf_stop_flag;
                    });
                }
                lk.lock();
            } else {
                pimpl->prefill_pf_cv.wait(lk, [&]() {
                    return bp.layer != layer || bp.complete || pimpl->prefill_pf_stop_flag;
                });
            }
        }
        const int64_t dw = now_ns() - tw0;
        pimpl->prefill_split_wait_b_ns.fetch_add(dw, std::memory_order_relaxed);
        std::vector<llama_moe_slot_runtime::impl::pending_install> phase_b_missing;
        std::array<uint8_t, 512> seen_missing{};
        for (int32_t e : pbs.experts) {
            if (e >= 0 && e < 512 && !bp.ready[(size_t) e].load(std::memory_order_acquire) &&
                !seen_missing[(size_t) e]) {
                seen_missing[(size_t) e] = 1;
                phase_b_missing.push_back({ e, e, {}, 0 });
            }
        }
        const auto handoff = llama_moe::classify_pf_delta_worker_result(
            bp.failed, bp.needs_main_sync, !phase_b_missing.empty());
        if (handoff == llama_moe::pf_delta_worker_handoff::main_thread_sync && bp.layer == layer) {
            lk.unlock();
            try {
                pimpl->install_pending(state, phase_b_missing, /*window_mode=*/false, &bp,
                                       /*expert_priority=*/nullptr, /*allow_dsp_sync=*/true);
            } catch (const std::exception & ex) {
                lk.lock();
                bp.failed = true;
                bp.error_msg = ex.what();
                lk.unlock();
            } catch (...) {
                lk.lock();
                bp.failed = true;
                bp.error_msg = "prefill phase-b main-sync fallback failed";
                lk.unlock();
            }
            lk.lock();
            bp.needs_main_sync = false;
        }
        int not_ready = 0;
        for (int32_t e : pbs.experts) {
            if (e >= 0 && e < 512 && !bp.ready[(size_t) e].load(std::memory_order_acquire)) {
                not_ready++;
            }
        }
        if (not_ready > 0 || bp.layer != layer || bp.failed) {
            moe_log("prefill-phase-b-ERROR: layer=%d bp.layer=%d bp.complete=%d bp.failed=%d not_ready=%d what=%s",
                    layer, bp.layer, bp.complete ? 1 : 0, bp.failed ? 1 : 0, not_ready,
                    bp.error_msg.c_str());
            pimpl->record_step_error(layer, bp.error_msg.empty() ? "prefill phase-b missing experts" : bp.error_msg);
            std::fill(pbs.ids_b.begin(), pbs.ids_b.end(), -1);
        }
    }
    {
        const int64_t t0 = now_ns();
        pimpl->write_i32_ids(ids_b, pbs.ids_b);
        pimpl->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
    if (!pimpl->pf_shared_routes_active && pbs.need_warm && pimpl->prefill_warm_rows() > 0 &&
        (!state.dec_overlaps_prefill || state.prefill_hybrid_reuse)) {
        if (!pimpl->verify_slot_enabled()) {
            pimpl->prefill_warm_submit(layer, std::move(pbs.experts), std::move(pbs.full_slots), pbs.n_rows, pbs.is_tail_warm);
        } else {
            pimpl->warm_from_prefill(state, layer, pbs.experts, pbs.full_slots, pbs.n_rows, pbs.is_tail_warm);
            state.dec_warmed_once.store(true, std::memory_order_release);
            if (pbs.n_rows >= 256) {
                state.dec_warmed_wide.store(true, std::memory_order_release);
            }
        }
    }
    pbs.active = false;
    pbs.is_tail_warm = false;
    pbs.ids_b.clear();
    pbs.experts.clear();
    pbs.full_slots.clear();
}

int llama_moe_slot_runtime::impl::prefill_prefetch_all_rows_effective() const {
    if (env.prefill_all_rows_present) {
        return env.prefill_all_rows_val;
    }
    if (!env.prefill_adaptive_io) {
        return llama_moe::config::default_prefill_prefetch_all_rows;
    }
    if (first_moe_layer < 0 || (size_t) first_moe_layer >= layers.size()) {
        return llama_moe::config::default_prefill_prefetch_all_rows;
    }
    const auto & st = layers[(size_t) first_moe_layer];
    int32_t eff_w = st.window_width > 0 ? st.window_width : decode_window.load(std::memory_order_relaxed);
    if (chunk_paging && st.manager) {
        const int32_t backed = st.manager->backed_slots();
        if (backed > 0 && backed < eff_w) {
            eff_w = backed;
        }
    }
    const int32_t cache_cap = std::max<int32_t>(0, eff_w - prefetch_slots);
    const size_t exp_bytes = layer_expert_bytes(st);
    return llama_moe::config::resolve_adaptive_prefill_all_rows(n_expert, cache_cap, exp_bytes);
}

int llama_moe_slot_runtime::impl::prefill_prefetch_topk_effective(int32_t n_rows, int32_t n_expert_used) const {
    if (env.prefill_pf_topk_present && env.prefill_pf_topk_val > 0) {
        const int pf_k_raw = env.prefill_pf_topk_val;
        const int pf_k_eff = (n_rows < 128 && pf_k_raw > n_expert_used) ? n_expert_used : pf_k_raw;
        return std::min<int>(n_expert, pf_k_eff);
    }
    if (!env.prefill_adaptive_io) {
        const int pf_k_raw = (int) n_expert_used + 4;
        const int pf_k_eff = (n_rows < 128 && pf_k_raw > n_expert_used) ? n_expert_used : pf_k_raw;
        return std::min<int>(n_expert, pf_k_eff);
    }
    if (first_moe_layer < 0 || (size_t) first_moe_layer >= layers.size()) {
        return std::min<int>(n_expert, std::max<int>(1, (int) n_expert_used));
    }
    // Prefer a fully disjoint eligible layer over a hybrid layer so Turn 2
    // Chunk 0 sees L2..L31 as warm immediately after Decode reset hybrid L0/L1.
    const layer_state * ref = nullptr;
    for (const auto & cand : layers) {
        if (!cand.dec_overlaps_prefill && prefill_dec_ram_hit_eligible(cand)) {
            ref = &cand;
            break;
        }
    }
    if (!ref) {
        for (const auto & cand : layers) {
            if (prefill_dec_ram_hit_eligible(cand)) {
                ref = &cand;
                break;
            }
        }
    }
    if (!ref) {
        ref = &layers[(size_t) first_moe_layer];
    }
    const auto & st = *ref;
    int32_t eff_w = st.window_width > 0 ? st.window_width : decode_window.load(std::memory_order_relaxed);
    if (chunk_paging && st.manager) {
        const int32_t backed = st.manager->backed_slots();
        if (backed > 0 && backed < eff_w) {
            eff_w = backed;
        }
    }
    // Use the layer's backed decode window capacity even on cold Chunk 0/1:
    // direct cold-fills populate that decode window during Chunk 1, and dropping
    // cold Chunk 1 to tight top-8 on ub=512 causes ~1,000+ synchronous Wave-2
    // `extra` misses (39 barriers + shattered 1-expert LBA reads) as well as a
    // Chunk 1 -> Chunk 2 graph-cache miss when pf_k flips from 8 to 16.
    const bool dec_eligible = prefill_dec_ram_hit_eligible(st);
    const int32_t cache_cap = dec_eligible ? std::max<int32_t>(0, eff_w - prefetch_slots) : 0;
    const size_t exp_bytes = layer_expert_bytes(st);
    return llama_moe::config::resolve_adaptive_prefill_topk(
        n_expert, n_expert_used, cache_cap, exp_bytes, n_rows);
}

namespace {

// Builds the next-layer prefetch list for tail/small prefill chunks (n_rows < 128)
// using llama_moe::prefill_io::compute_tail_prefill_ufs_cap() so tight top-K
// lookahead predictions are not truncated at 32 experts into synchronous Wave-2
// `extra` barriers across all layers.
template <typename Impl>
std::vector<int32_t> build_tail_prefill_pf_request(
        Impl & self,
        int target,
        const ggml_tensor * lookahead_pred,
        int n_used_row,
        int n_rows,
        size_t pack_bytes,
        bool sort_by_hotness,
        std::vector<uint32_t> * priority_out = nullptr) {
    std::vector<int32_t> req;
    if (priority_out) {
        priority_out->clear();
    }
    if (!lookahead_pred || self.n_expert <= 0) {
        return req;
    }

    std::vector<int32_t> pf_ids;
    self.read_i32_ids(lookahead_pred, pf_ids);
    const int pf_k = std::max(1, (int) lookahead_pred->ne[0]);
    const int pf_rows = std::max(1, (int) lookahead_pred->ne[1]);
    std::vector<uint32_t> pf_score((size_t) self.n_expert, 0);
    for (int r = 0; r < pf_rows; ++r) {
        const size_t base = (size_t) r * (size_t) pf_k;
        for (int k = 0; k < pf_k && base + (size_t) k < pf_ids.size(); ++k) {
            const int32_t e = pf_ids[base + (size_t) k];
            if (e >= 0 && e < self.n_expert) {
                const uint32_t w = (k < n_used_row) ? (uint32_t) (n_used_row - k) : 1u;
                pf_score[(size_t) e] += w;
            }
        }
    }
    if (priority_out) {
        *priority_out = pf_score;
    }

    std::vector<int32_t> ram_hits;
    std::vector<int32_t> ufs_cands;
    ufs_cands.reserve((size_t) self.n_expert);
    bool check_ram_hit = false;
    if (target >= 0 && target < (int) self.layers.size()) {
        const auto & tgt = self.layers[(size_t) target];
        auto probe_ctx = self.make_prefill_dec_ram_hit_ctx(tgt, /*window_mode=*/false);
        if (self.pf_shared_routes_active) {
            probe_ctx.hybrid_prefill_reuse = false;
            probe_ctx.feature_enabled      = true;
        }
        const bool eligible = llama_moe::prefill_dec_ram_hit_eligible(probe_ctx);
        const bool disjoint_managed = (tgt.manager != nullptr) && !tgt.dec_overlaps_prefill;
        check_ram_hit = llama_moe::prefill_io::should_exempt_dec_ram_hits_from_pf_cap(
            eligible,
            tgt.dec_warmed_once.load(std::memory_order_acquire),
            self.pf_shared_routes_active,
            disjoint_managed);
    }
    if (check_ram_hit) {
        auto & tgt = self.layers[(size_t) target];
        std::lock_guard<std::mutex> lk(tgt.mutex);
        auto ram_hit_ctx = self.make_prefill_dec_ram_hit_ctx(tgt, /*window_mode=*/false);
        if (self.pf_shared_routes_active) {
            ram_hit_ctx.hybrid_prefill_reuse = false;
            ram_hit_ctx.feature_enabled      = true;
        }
        ram_hits.reserve((size_t) self.n_expert);
        for (int32_t e = 0; e < self.n_expert; ++e) {
            if (pf_score[(size_t) e] == 0) continue;
            const bool excl_ok = !ram_hit_ctx.hybrid_prefill_reuse ||
                (e < 512 && tgt.pf_exclusive_resident[(size_t) e].load(std::memory_order_acquire) != 0);
            const bool is_hit = excl_ok && llama_moe::resolve_prefill_dec_ram_hit_slot(
                ram_hit_ctx, e, [&](int32_t slot) { return tgt.window_slot_backed(slot); }) >= 0;
            if (is_hit) {
                ram_hits.push_back(e);
            } else {
                ufs_cands.push_back(e);
            }
        }
    } else {
        for (int32_t e = 0; e < self.n_expert; ++e) {
            if (pf_score[(size_t) e] > 0) {
                ufs_cands.push_back(e);
            }
        }
    }

    llama_moe::prefill_io::tail_pf_budget_params params;
    params.n_rows         = n_rows;
    params.n_used_row     = n_used_row;
    params.budget_mult    = self.env.prefill_pf_budget_mult;
    const bool tgt_rec    = target >= 0 && (uint32_t) target < self.model.hparams.n_layer &&
                            self.model.hparams.is_recurrent((uint32_t) target);
    params.ema_htp_ns     = self.pf_htp_shadow.query(target, self.first_moe_layer, tgt_rec, 0.0);
    params.ema_ns_per_exp = self.pf_ema_ns_per_exp.load(std::memory_order_relaxed);
    params.pack_bytes     = pack_bytes;
    const int pf_cap = llama_moe::prefill_io::compute_tail_prefill_ufs_cap(ufs_cands, pf_score, params);
    auto score_cmp = [&](int32_t a, int32_t b) {
        if (pf_score[(size_t) a] != pf_score[(size_t) b]) {
            return pf_score[(size_t) a] > pf_score[(size_t) b];
        }
        return a < b;
    };
    if ((int) ufs_cands.size() > pf_cap) {
        std::partial_sort(ufs_cands.begin(), ufs_cands.begin() + pf_cap, ufs_cands.end(), score_cmp);
        ufs_cands.resize((size_t) pf_cap);
    } else if (ufs_cands.size() > 1) {
        std::sort(ufs_cands.begin(), ufs_cands.end(), score_cmp);
    }

    req.reserve(ram_hits.size() + ufs_cands.size());
    req.insert(req.end(), ram_hits.begin(), ram_hits.end());
    req.insert(req.end(), ufs_cands.begin(), ufs_cands.end());
    if (sort_by_hotness) {
        std::sort(req.begin(), req.end(), [&](int32_t a, int32_t b) {
            if (pf_score[(size_t) a] != pf_score[(size_t) b]) {
                return pf_score[(size_t) a] > pf_score[(size_t) b];
            }
            return a < b;
        });
    }
    return req;
}

} // namespace

void llama_moe_slot_runtime::impl::process_prefill_split(
        int layer, layer_state & state, int32_t n_rows, int n_unique,
        const ggml_tensor * expert_ids, const ggml_tensor * lookahead_pred,
        moe_handoff_lock_scope & process_lock, moe_handoff_span & callback,
        safe_slot_ids_guard & safe_slots, bool need_ram_cache_warm) {
    auto & experts = state.scratch_experts;
    auto & slots = state.scratch_slots;
    const auto & requested = state.scratch_requested;
    const size_t count = experts.size();

    // Release layer mutex before touching prefill_pf_mtx / waiting on I/O worker.
    process_lock.release();

    std::vector<uint32_t> req_freq((size_t) n_expert, 0);
    for (size_t i = 0; i < count; ++i) {
        req_freq[(size_t) experts[i]]++;
    }
    unique_sum.fetch_add(n_unique, std::memory_order_relaxed);
    bank_unique += (uint64_t) n_unique;

    // Prepare next-layer lookahead request (ordered by descending hotness so Wave 1 = top 50% hot experts)
    // BEFORE taking prefill_pf_mtx so read_i32_ids never holds the mutex.
    // Stop prefill lookahead prefetch at `last_moe_layer - 1` (Layer 38 on Qwen4-35B):
    // the final transformer layer slices to `inp_out_ids` (0 or 1 token) before FFN, so
    // prefetching 256 experts for Layer 39 wastes ~250 MiB UFS I/O and stalls the next
    // chunk's `prefetch_first_layer()` drain by ~55-65 ms!
    const int last_prefill_layer = last_moe_layer > first_moe_layer
        ? (last_moe_layer - 1) : last_moe_layer;
    int next_target = -1;
    std::vector<int32_t> next_req;
    std::vector<uint32_t> next_prio;
    const bool single_bank_low_mem =
        pf_delta_pool_active && pf_delta_single_bank_requested.load(std::memory_order_acquire);
    if (!single_bank_low_mem &&
        layer + 1 <= last_prefill_layer &&
        layer + 1 < (int) layers.size() &&
        layers[(size_t) (layer + 1)].enabled) {
        next_req = (n_rows < 128 && lookahead_pred != nullptr)
            ? build_tail_prefill_pf_request(
                  *this, layer + 1, lookahead_pred, (int) expert_ids->ne[0], n_rows,
                  layers[(size_t) (layer + 1)].pack_bytes, /*sort_by_hotness=*/true, &next_prio)
            : build_prefill_pf_request(
                  layer + 1, lookahead_pred, (int) expert_ids->ne[0], n_rows,
                  layers[(size_t) (layer + 1)].pack_bytes, /*sort_by_hotness=*/true, &next_prio);
        if (!next_req.empty()) {
            next_target = layer + 1;
        }
    }

    prefill_pf_ensure_started();
    const int bank = layer & 1;
    auto & bp = bank_pf[bank];
    int n_miss = 0;
    bool bp_failed = false;
    bool bp_needs_main_sync = false;
    std::string bp_error_msg;
    {
        const int64_t tw0 = now_ns();
        std::unique_lock<std::mutex> lk(prefill_pf_mtx);
        if (prefill_pf_next_target == layer) {
            prefill_pf_cv.wait(lk, [&]() {
                return prefill_pf_next_target != layer || prefill_pf_stop_flag;
            });
        }
        if (bp.layer != layer) {
            // No prefetch was started for this layer yet: wait for any stale work, then submit
            // requested experts sorted by descending hotness so Wave 1 feeds Phase A immediately.
            prefill_pf_cv.wait(lk, [&]() {
                return prefill_pf_stop_flag ||
                       (!prefill_pf_busy &&
                        prefill_pf_target < 0 &&
                        (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                        (prefill_pf_next_target < 0 || prefill_pf_next_req.empty()));
            });
            if (pf_delta_pool_active &&
                pf_delta_single_bank_requested.load(std::memory_order_acquire) &&
                !pf_delta_single_bank_active.load(std::memory_order_acquire)) {
                lk.unlock();
                maybe_activate_pf_delta_single_bank();
                lk.lock();
            }
            bp.reset_for_layer(layer, n_expert);
            std::vector<int32_t> req_now;
            req_now.reserve((size_t) n_unique);
            for (int32_t e = 0; e < n_expert; ++e) {
                if (requested[(size_t) e]) {
                    req_now.push_back(e);
                    bp.planned[(size_t) e] = 1;
                }
            }
            std::sort(req_now.begin(), req_now.end(), [&](int32_t a, int32_t b) {
                if (req_freq[(size_t) a] != req_freq[(size_t) b]) {
                    return req_freq[(size_t) a] > req_freq[(size_t) b];
                }
                return a < b;
            });
            n_miss = (int) req_now.size();
            if (req_now.empty() || prefill_pf_stop_flag) {
                bp.complete = true;
            } else {
                prefill_pf_target = layer;
                prefill_pf_req = std::move(req_now);
                prefill_pf_req_prio = req_freq;
                prefill_pf_busy = true;
                prefill_pf_has_state.store(true, std::memory_order_release);
            }
        } else {
            // Prefetch already running or done for `layer`: publish exact demand
            // mask so in-flight workers skip queued false-positive predictions,
            // and enqueue any unpredicted misses into extra queue.
            const int lim = std::min(n_expert, 512);
            for (int e = 0; e < lim; ++e) {
                bp.demand[(size_t) e].store(requested[(size_t) e], std::memory_order_relaxed);
            }
            bp.demand_known.store(true, std::memory_order_release);
            std::vector<int32_t> extra;
            for (int32_t e = 0; e < n_expert; ++e) {
                if (!requested[(size_t) e]) continue;
                if ((size_t) e < bp.planned.size() && bp.planned[(size_t) e]) {
                    prefill_pf_hits.fetch_add(1, std::memory_order_relaxed);
                } else {
                    if ((size_t) e < bp.planned.size()) bp.planned[(size_t) e] = 1;
                    extra.push_back(e);
                }
            }
            if (extra.size() > 1) {
                std::sort(extra.begin(), extra.end(), [&](int32_t a, int32_t b) {
                    if (req_freq[(size_t) a] != req_freq[(size_t) b]) {
                        return req_freq[(size_t) a] > req_freq[(size_t) b];
                    }
                    return a < b;
                });
            }
            n_miss = (int) extra.size();
            if (!extra.empty()) {
                bp.complete = false;
                if (prefill_pf_extra_layer != layer) {
                    prefill_pf_extra.clear();
                    prefill_pf_extra_layer = layer;
                }
                prefill_pf_extra.insert(prefill_pf_extra.end(), extra.begin(), extra.end());
                prefill_pf_extra_prio = req_freq;
                prefill_pf_busy = true;
                prefill_pf_has_state.store(true, std::memory_order_release);
            }
        }

        // Chain next layer's prefetch directly into the worker so Bank[(L+1)%2] begins streaming
        // the instant Layer L finishes — zero idle UFS bubbles between layers!
        if (!bp.needs_main_sync && next_target >= 0 && !next_req.empty()) {
            prefill_pf_submitted.fetch_add((uint64_t) next_req.size(), std::memory_order_relaxed);
            prefill_pf_next_target = next_target;
            prefill_pf_next_req = std::move(next_req);
            prefill_pf_next_prio = std::move(next_prio);
            prefill_pf_busy = true;
            prefill_pf_has_state.store(true, std::memory_order_release);
        } else {
            prefill_pf_next_target = -1;
            prefill_pf_next_req.clear();
            prefill_pf_next_prio.clear();
        }
        prefill_pf_cv.notify_one();

        // Wait only until enough requested experts are ready to launch Phase A (or layer complete).
        const int min_ready = std::max(1, (n_unique * 45) / 100);
        auto count_ready = [&]() -> int {
            int r = 0;
            for (int32_t e = 0; e < n_expert; ++e) {
                if (requested[(size_t) e] && bp.ready[(size_t) e].load(std::memory_order_acquire)) {
                    ++r;
                }
            }
            return r;
        };
        if (!bp.complete && count_ready() < min_ready) {
            const bool yield_ok = llama_moe_detail::can_yield_during_install(
                *this, state, layer, /*window_mode=*/false);
            if (yield_ok && llama_moe_detail::bubble_yield_wanted()) {
                lk.unlock();
                {
                    llama_moe_detail::moe_bubble_yield_guard bubble_guard(
                        layer, std::max<int32_t>(1, n_unique), /*is_prefill=*/true, yield_ok);
                    std::unique_lock<std::mutex> wait_lk(prefill_pf_mtx);
                    prefill_pf_cv.wait(wait_lk, [&]() {
                        return bp.complete || prefill_pf_stop_flag || count_ready() >= min_ready;
                    });
                }
                lk.lock();
            } else {
                prefill_pf_cv.wait(lk, [&]() {
                    return bp.complete || prefill_pf_stop_flag || count_ready() >= min_ready;
                });
            }
        }
        bp_failed          = bp.failed;
        bp_needs_main_sync = bp.needs_main_sync;
        bp_error_msg       = bp.error_msg;
        prefill_split_wait_a_ns.fetch_add(now_ns() - tw0, std::memory_order_relaxed);
    }

    if (bp_failed) {
        record_step_error(layer, bp_error_msg);
        std::vector<int32_t> masked(count, -1);
        safe_slots.commit(masked);
        if (phase_b_states.size() < layers.size()) {
            phase_b_states.resize(layers.size());
        }
        phase_b_states[(size_t) layer].active = false;
        phase_b_states[(size_t) layer].has_b  = false;
        callback.complete();
        return;
    }

    if (bp_needs_main_sync) {
        std::vector<llama_moe_slot_runtime::impl::pending_install> split_missing;
        for (int32_t e = 0; e < n_expert; ++e) {
            if (requested[(size_t) e] && !bp.ready[(size_t) e].load(std::memory_order_acquire)) {
                split_missing.push_back({ e, e, {}, 0 });
            }
        }
        if (!split_missing.empty()) {
            try {
                install_pending(state, split_missing, /*window_mode=*/false, &bp,
                                req_freq.empty() ? nullptr : &req_freq, /*allow_dsp_sync=*/true);
            } catch (const std::exception & ex) {
                record_step_error(layer, ex.what());
                std::vector<int32_t> masked(count, -1);
                safe_slots.commit(masked);
                if (phase_b_states.size() < layers.size()) {
                    phase_b_states.resize(layers.size());
                }
                phase_b_states[(size_t) layer].active = false;
                phase_b_states[(size_t) layer].has_b  = false;
                callback.complete();
                return;
            } catch (...) {
                record_step_error(layer, "prefill split main-sync fallback failed");
                std::vector<int32_t> masked(count, -1);
                safe_slots.commit(masked);
                if (phase_b_states.size() < layers.size()) {
                    phase_b_states.resize(layers.size());
                }
                phase_b_states[(size_t) layer].active = false;
                phase_b_states[(size_t) layer].has_b  = false;
                callback.complete();
                return;
            }
        }
        std::lock_guard<std::mutex> lk(prefill_pf_mtx);
        bp.needs_main_sync = false;
    }

    // Snapshot ready experts and split `(r, t)` into Phase A (`ids_A`) and Phase B (`ids_B`).
    uint8_t ready_now[512] = {0};
    for (int32_t e = 0; e < n_expert; ++e) {
        if (requested[(size_t) e]) {
            ready_now[(size_t) e] = bp.ready[(size_t) e].load(std::memory_order_acquire);
        }
    }
    std::vector<int32_t> ids_a(count, -1);
    std::vector<int32_t> ids_b(count, -1);
    uint64_t cnt_a = 0, cnt_b = 0;
    for (size_t i = 0; i < count; ++i) {
        const int32_t e = experts[i];
        slots[i] = e;
        if (ready_now[(size_t) e]) {
            ids_a[i] = e;
            cnt_a++;
        } else {
            ids_b[i] = e;
            cnt_b++;
        }
    }
    prefill_split_phase_a_slots.fetch_add(cnt_a, std::memory_order_relaxed);
    prefill_split_phase_b_slots.fetch_add(cnt_b, std::memory_order_relaxed);
    bank_miss += (uint64_t) n_miss;
    demand_miss_sum.fetch_add((uint64_t) n_miss, std::memory_order_relaxed);

    if (phase_b_states.size() < layers.size()) {
        phase_b_states.resize(layers.size());
    }
    auto & pbs = phase_b_states[(size_t) layer];
    pbs.active     = true;
    pbs.has_b      = (cnt_b > 0);
    const bool warm_enabled = prefill_warm_enabled.load(std::memory_order_acquire);
    pbs.need_warm    = (warm_enabled || need_ram_cache_warm);
    pbs.is_tail_warm = warm_enabled;
    pbs.n_rows     = n_rows;
    pbs.ids_b      = std::move(ids_b);
    pbs.experts    = std::move(experts);
    pbs.full_slots = std::move(slots);

    if (layer == first_moe_layer && n_rows >= 24) {
        pf_l0_last_mask = requested;
    }
    if (n_rows >= 256 && n_expert > 0) {
        state.pf_prev_chunk_freq.assign((size_t) n_expert, 0u);
        for (int32_t e = 0; e < n_expert; ++e) {
            state.pf_prev_chunk_freq[(size_t) e] = (uint16_t) std::min<uint32_t>(req_freq[(size_t) e], 65535u);
        }
    }
    safe_slots.commit(ids_a);

    if (layer == last_prefill_layer && n_rows > 8) {
        const uint64_t sa = prefill_split_phase_a_slots.exchange(0, std::memory_order_relaxed);
        const uint64_t sb = prefill_split_phase_b_slots.exchange(0, std::memory_order_relaxed);
        const int64_t  wa = prefill_split_wait_a_ns.exchange(0, std::memory_order_relaxed);
        const int64_t  wb = prefill_split_wait_b_ns.exchange(0, std::memory_order_relaxed);
        moe_log("prefill-accel-chunk: tok=%d dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu "
                "split_a=%llu split_b=%llu wait_a=%.1fms wait_b=%.1fms",
                n_rows,
                (unsigned long long) prefill_ram_hits.load(std::memory_order_relaxed),
                (double) prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                (unsigned long long) prefill_pf_submitted.load(std::memory_order_relaxed),
                (unsigned long long) prefill_pf_hits.load(std::memory_order_relaxed),
                (unsigned long long) sa, (unsigned long long) sb,
                (double) wa / 1e6, (double) wb / 1e6);
    }
    pf_prev_exit_ns = now_ns();
    pf_prev_layer = layer;
    pf_prev_nrows = n_rows;
    callback.complete();
}

void llama_moe_slot_runtime::impl::process_prefill_chained(
        int layer, layer_state & state, int32_t n_rows, int n_unique,
        const ggml_tensor * expert_ids, const ggml_tensor * lookahead_pred,
        moe_handoff_lock_scope & process_lock, moe_handoff_span & callback,
        safe_slot_ids_guard & safe_slots, bool need_ram_cache_warm) {
    auto & experts = state.scratch_experts;
    auto & slots = state.scratch_slots;
    const auto & requested = state.scratch_requested;
    const size_t count = experts.size();

    // Zero-bubble chained 2-bank prefill prefetch (non-split):
    // 1. Read lookahead_pred BEFORE locking prefill_pf_mtx so HTP readback overlaps
    //    with the tail of Layer L's in-flight UFS prefetch.
    // 2. Append any unpredicted misses for Layer L into prefill_pf_extra AND chain
    //    Layer L+1 into prefill_pf_next_target (Bank[(L+1)%2] == Bank[(L-1)%2] is
    //    already free because Layer L-1 finished on HTP and prefill_warm_drain ran).
    // 3. The microsecond Layer L completes, the worker wakes us AND immediately starts
    //    Layer L+1 with zero inter-layer UFS idle bubble.
    process_lock.release();

    const int64_t t_chain_enter = env.prefill_profile ? now_ns() : 0;
    int64_t htp_gap_ns = 0;
    if (env.prefill_profile) {
        if (layer == first_moe_layer) {
            if (!pf_prof.chunk_reset_by_l0) {
                pf_prof.chunk_idx++;
                pf_prof.reset_chunk();
            }
            pf_prof.chunk_reset_by_l0 = false;
            pf_prof.chunk_start_ns = t_chain_enter;
        } else if (pf_prev_layer == layer - 1 && pf_prev_nrows == n_rows && pf_prev_exit_ns > 0) {
            htp_gap_ns = std::max<int64_t>(0, t_chain_enter - pf_prev_exit_ns);
            pf_prof.htp_gap_ns_sum += htp_gap_ns;
        }
    }

    unique_sum.fetch_add(n_unique, std::memory_order_relaxed);
    bank_unique += (uint64_t) n_unique;

    std::vector<uint32_t> req_freq((size_t) std::max<int32_t>(0, n_expert), 0u);
    for (size_t i = 0; i < count; ++i) {
        const int32_t e = experts[i];
        if (e >= 0 && (size_t) e < req_freq.size()) {
            ++req_freq[(size_t) e];
        }
    }
    auto freq_cmp = [&](int32_t a, int32_t b) {
        if (req_freq[(size_t) a] != req_freq[(size_t) b]) {
            return req_freq[(size_t) a] > req_freq[(size_t) b];
        }
        return a < b;
    };

    const int last_prefill_layer = last_moe_layer > first_moe_layer
        ? (last_moe_layer - 1) : last_moe_layer;
    int next_target = -1;
    std::vector<int32_t> next_req;
    std::vector<uint32_t> next_prio;
    const bool single_bank_low_mem =
        pf_delta_pool_active && pf_delta_single_bank_requested.load(std::memory_order_acquire);
    if (!single_bank_low_mem &&
        layer + 1 <= last_prefill_layer &&
        layer + 1 < (int) layers.size() &&
        layers[(size_t) (layer + 1)].enabled) {
        next_req = (n_rows < 128 && lookahead_pred != nullptr)
            ? build_tail_prefill_pf_request(
                  *this, layer + 1, lookahead_pred, (int) expert_ids->ne[0], n_rows,
                  layers[(size_t) (layer + 1)].pack_bytes, /*sort_by_hotness=*/false, &next_prio)
            : build_prefill_pf_request(
                  layer + 1, lookahead_pred, (int) expert_ids->ne[0], n_rows,
                  layers[(size_t) (layer + 1)].pack_bytes, /*sort_by_hotness=*/false, &next_prio);
        if (!next_req.empty()) {
            next_target = layer + 1;
        }
    }

    prefill_pf_ensure_started();
    const int bank = layer & 1;
    auto & bp = bank_pf[bank];
    int n_miss = 0;
    int64_t wait_ns = 0;
    bool bp_failed = false;
    bool bp_needs_main_sync = false;
    std::string bp_error_msg;
    {
        const int64_t tw0 = now_ns();
        std::unique_lock<std::mutex> lk(prefill_pf_mtx);
        if (prefill_pf_next_target == layer) {
            prefill_pf_cv.wait(lk, [&]() {
                return prefill_pf_next_target != layer || prefill_pf_stop_flag;
            });
        }
        if (bp.layer != layer) {
            prefill_pf_cv.wait(lk, [&]() {
                return prefill_pf_stop_flag ||
                       (!prefill_pf_busy &&
                        prefill_pf_target < 0 &&
                        (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                        (prefill_pf_next_target < 0 || prefill_pf_next_req.empty()));
            });
            if (pf_delta_pool_active &&
                pf_delta_single_bank_requested.load(std::memory_order_acquire) &&
                !pf_delta_single_bank_active.load(std::memory_order_acquire)) {
                lk.unlock();
                maybe_activate_pf_delta_single_bank();
                lk.lock();
            }
            bp.reset_for_layer(layer, n_expert);
            std::vector<int32_t> req_now;
            req_now.reserve((size_t) n_unique);
            for (int32_t e = 0; e < n_expert; ++e) {
                if (requested[(size_t) e]) {
                    req_now.push_back(e);
                    bp.planned[(size_t) e] = 1;
                }
            }
            if (req_now.size() > 1) {
                std::sort(req_now.begin(), req_now.end(), freq_cmp);
            }
            n_miss = (int) req_now.size();
            if (req_now.empty() || prefill_pf_stop_flag) {
                bp.complete = true;
            } else {
                prefill_pf_target = layer;
                prefill_pf_req = std::move(req_now);
                prefill_pf_req_prio = req_freq;
                prefill_pf_busy = true;
                prefill_pf_has_state.store(true, std::memory_order_release);
            }
        } else {
            const int lim = std::min(n_expert, 512);
            for (int e = 0; e < lim; ++e) {
                bp.demand[(size_t) e].store(requested[(size_t) e], std::memory_order_relaxed);
            }
            bp.demand_known.store(true, std::memory_order_release);
            std::vector<int32_t> extra;
            for (int32_t e = 0; e < n_expert; ++e) {
                if (!requested[(size_t) e]) continue;
                if ((size_t) e < bp.planned.size() && bp.planned[(size_t) e]) {
                    prefill_pf_hits.fetch_add(1, std::memory_order_relaxed);
                } else {
                    if ((size_t) e < bp.planned.size()) bp.planned[(size_t) e] = 1;
                    extra.push_back(e);
                }
            }
            if (extra.size() > 1) {
                std::sort(extra.begin(), extra.end(), freq_cmp);
            }
            n_miss = (int) extra.size();
            if (!extra.empty()) {
                bp.complete = false;
                if (prefill_pf_extra_layer != layer) {
                    prefill_pf_extra.clear();
                    prefill_pf_extra_layer = layer;
                }
                prefill_pf_extra.insert(prefill_pf_extra.end(), extra.begin(), extra.end());
                prefill_pf_extra_prio = req_freq;
                prefill_pf_busy = true;
                prefill_pf_has_state.store(true, std::memory_order_release);
            }
        }

        // Chain Layer L+1 BEFORE waiting on Layer L so early-finishing moe-io threads
        // immediately work-steal Layer L+1 on the opposite bank ((L+1)%2 != L%2) and
        // the worker transitions L -> L+1 with zero sleep/wake bubble.
        if (!prefill_pf_stop_flag && !bp.needs_main_sync && next_target >= 0 && !next_req.empty()) {
            prefill_pf_submitted.fetch_add((uint64_t) next_req.size(), std::memory_order_relaxed);
            prefill_pf_next_target = next_target;
            prefill_pf_next_req = std::move(next_req);
            prefill_pf_next_prio = std::move(next_prio);
            prefill_pf_busy = true;
            prefill_pf_has_state.store(true, std::memory_order_release);
        } else {
            prefill_pf_next_target = -1;
            prefill_pf_next_req.clear();
            prefill_pf_next_prio.clear();
        }

        prefill_pf_cv.notify_one();

        if (!bp.complete) {
            const bool yield_ok = llama_moe_detail::can_yield_during_install(
                *this, state, layer, /*window_mode=*/false);
            if (yield_ok && llama_moe_detail::bubble_yield_wanted()) {
                lk.unlock();
                {
                    llama_moe_detail::moe_bubble_yield_guard bubble_guard(
                        layer, std::max<int32_t>(1, n_unique), /*is_prefill=*/true, yield_ok);
                    std::unique_lock<std::mutex> wait_lk(prefill_pf_mtx);
                    prefill_pf_cv.wait(wait_lk, [&]() {
                        return bp.complete || prefill_pf_stop_flag;
                    });
                }
                lk.lock();
            } else {
                prefill_pf_cv.wait(lk, [&]() {
                    return bp.complete || prefill_pf_stop_flag;
                });
            }
        }
        bp_failed          = bp.failed;
        bp_needs_main_sync = bp.needs_main_sync;
        bp_error_msg       = bp.error_msg;
        wait_ns = now_ns() - tw0;
        prefill_pf_wait_ns.fetch_add(wait_ns, std::memory_order_relaxed);
    }

    if (bp_failed) {
        record_step_error(layer, bp_error_msg);
        std::vector<int32_t> masked(count, -1);
        safe_slots.commit(masked);
        install_ns.fetch_add(wait_ns, std::memory_order_relaxed);
        callback.complete();
        return;
    }

    // Defensive fallback if any requested expert failed on the worker thread or
    // was deferred because mid-graph ext_prepare requires main-thread sync_pf_dsp().
    // Safe while next_target runs on the opposite bank ((L+1)%2 != L%2).
    std::vector<llama_moe_slot_runtime::impl::pending_install> fallback_missing;
    for (int32_t e = 0; e < n_expert; ++e) {
        if (requested[(size_t) e] && !bp.ready[(size_t) e].load(std::memory_order_acquire)) {
            fallback_missing.push_back({ e, e, {}, 0 });
        }
    }
    if (!fallback_missing.empty()) {
        if (fallback_missing.size() > 1) {
            std::sort(fallback_missing.begin(), fallback_missing.end(),
                [&](const llama_moe_slot_runtime::impl::pending_install & a,
                    const llama_moe_slot_runtime::impl::pending_install & b) {
                    return freq_cmp(a.expert, b.expert);
                });
        }
        try {
            install_pending(state, fallback_missing, /*window_mode=*/false, &bp,
                            req_freq.empty() ? nullptr : &req_freq, /*allow_dsp_sync=*/true);
        } catch (const std::exception & ex) {
            record_step_error(layer, ex.what());
            std::vector<int32_t> masked(count, -1);
            safe_slots.commit(masked);
            install_ns.fetch_add(wait_ns, std::memory_order_relaxed);
            callback.complete();
            return;
        } catch (...) {
            record_step_error(layer, "prefill fallback install failed");
            std::vector<int32_t> masked(count, -1);
            safe_slots.commit(masked);
            install_ns.fetch_add(wait_ns, std::memory_order_relaxed);
            callback.complete();
            return;
        }
    }
    if (bp_needs_main_sync) {
        std::lock_guard<std::mutex> lk(prefill_pf_mtx);
        bp.needs_main_sync = false;
    }

    for (size_t i = 0; i < count; ++i) {
        slots[i] = experts[i];
    }
    bank_miss += (uint64_t) n_miss;
    demand_miss_sum.fetch_add((uint64_t) n_miss, std::memory_order_relaxed);
    install_ns.fetch_add(wait_ns, std::memory_order_relaxed);

    if (layer == first_moe_layer && n_rows >= 24) {
        pf_l0_last_mask = requested;
    }
    if (n_rows >= 256 && n_expert > 0) {
        state.pf_prev_chunk_freq.assign((size_t) n_expert, 0u);
        for (int32_t e = 0; e < n_expert; ++e) {
            state.pf_prev_chunk_freq[(size_t) e] = (uint16_t) std::min<uint32_t>(req_freq[(size_t) e], 65535u);
        }
    }
    safe_slots.commit(slots);

    if (env.prefill_profile) {
        if (layer == first_moe_layer) {
            pf_prof.l0_wait_ns = wait_ns;
        }
        pf_prof.extra_miss_sum += (uint64_t) n_miss;
        moe_log("prefill-prof-layer: chunk=%lld L=%d tok=%d uniq=%d extra=%d wait=%.2fms htp_gap=%.2fms",
                (long long) pf_prof.chunk_idx, layer, n_rows, n_unique, n_miss,
                (double) wait_ns / 1e6, (double) htp_gap_ns / 1e6);
    }

    if (layer == last_prefill_layer && n_rows > 8) {
        const int64_t wp = prefill_pf_wait_ns.exchange(0, std::memory_order_relaxed);
        const auto io_tel = pf_io_telemetry.take();
        moe_log("prefill-accel-chunk: tok=%d dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu wait_pf=%.1fms htp_ema=%.2fms npe_ema=%.3fms io_runs=%llu io_exp=%llu io_min=%.1fms io_max=%.1fms steals=%llu",
                n_rows,
                (unsigned long long) prefill_ram_hits.load(std::memory_order_relaxed),
                (double) prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                (unsigned long long) prefill_pf_submitted.load(std::memory_order_relaxed),
                (unsigned long long) prefill_pf_hits.load(std::memory_order_relaxed),
                (double) wp / 1e6,
                pf_ema_htp_ns / 1e6,
                (double) pf_ema_ns_per_exp.load(std::memory_order_relaxed) / 1e6,
                (unsigned long long) io_tel.runs,
                (unsigned long long) io_tel.experts,
                (double) io_tel.min_ns_sum / 1e6,
                (double) io_tel.max_ns_sum / 1e6,
                (unsigned long long) io_tel.steals);
        if (env.prefill_profile) {
            const int64_t chunk_wall = (pf_prof.chunk_start_ns > 0) ? (now_ns() - pf_prof.chunk_start_ns) : 0;
            const int64_t io_wall    = pf_prof.io_wall_ns_sum.load(std::memory_order_relaxed);
            const uint64_t ufs_bytes = pf_prof.ufs_bytes_sum.load(std::memory_order_relaxed);
            const double ufs_gbs     = (io_wall > 0) ? ((double) ufs_bytes / (double) io_wall) : 0.0;
            moe_log("prefill-prof-chunk: chunk=%lld tok=%d l0_to_l38_wall=%.1fms htp_gap_sum=%.1fms wait_pf=%.1fms l0_wait=%.1fms ufs_io_wall=%.1fms ufs_bytes=%.1fMiB ufs_gbs=%.2f pread_t=%.1fms copy_t=%.1fms crc_t=%.1fms prep=%.1fms commit=%.1fms hits=%llu cold=%llu dm=%llu extra=%llu runs=%llu steals=%llu",
                    (long long) pf_prof.chunk_idx, n_rows,
                    (double) chunk_wall / 1e6,
                    (double) pf_prof.htp_gap_ns_sum / 1e6,
                    (double) wp / 1e6,
                    (double) pf_prof.l0_wait_ns / 1e6,
                    (double) io_wall / 1e6,
                    (double) ufs_bytes / (1024.0 * 1024.0),
                    ufs_gbs,
                    (double) pf_prof.pread_ns_sum.load(std::memory_order_relaxed) / 1e6,
                    (double) pf_prof.copy_ns_sum.load(std::memory_order_relaxed) / 1e6,
                    (double) pf_prof.crc_ns_sum.load(std::memory_order_relaxed) / 1e6,
                    (double) pf_prof.prep_ns_sum.load(std::memory_order_relaxed) / 1e6,
                    (double) pf_prof.commit_ns_sum.load(std::memory_order_relaxed) / 1e6,
                    (unsigned long long) pf_prof.ram_hits_sum.load(std::memory_order_relaxed),
                    (unsigned long long) pf_prof.cold_fills_sum.load(std::memory_order_relaxed),
                    (unsigned long long) pf_prof.delta_misses_sum.load(std::memory_order_relaxed),
                    (unsigned long long) pf_prof.extra_miss_sum,
                    (unsigned long long) pf_prof.io_runs_sum.load(std::memory_order_relaxed),
                    (unsigned long long) io_tel.steals);
        }
    }

    const bool warm_enabled = prefill_warm_enabled.load(std::memory_order_acquire);
    if (!pf_shared_routes_active && (!state.dec_overlaps_prefill || state.prefill_hybrid_reuse) &&
        (warm_enabled || need_ram_cache_warm) && prefill_warm_rows() > 0) {
        if (!verify_slot_enabled()) {
            prefill_warm_submit(layer, std::move(experts), std::move(slots), n_rows, warm_enabled);
        } else {
            warm_from_prefill(state, layer, experts, slots, n_rows, warm_enabled);
            state.dec_warmed_once.store(true, std::memory_order_release);
            if (n_rows >= 256) {
                state.dec_warmed_wide.store(true, std::memory_order_release);
            }
        }
    }
    pf_prev_exit_ns = now_ns();
    pf_prev_layer = layer;
    pf_prev_nrows = n_rows;
    callback.complete();
}
