// MoE slot runtime: per-layer demand slot planning, live-union admission,
// recall/keep hints, pending batch construction, demand install, post-install
// paging, window finalization, publish tail, and main process() entry point.

#include "llama-moe-slot-impl.h"
#include "llama-context.h"
#include "llama-moe-prefill-error.h"
#include "llama-moe-yield-internal.h"

#include <cstring>

namespace llama_moe_detail {
namespace {
thread_local llama_moe_bubble_yield_hooks tl_bubble_yield_hooks{};
thread_local bool tl_stage2_miss_active = false;
} // namespace

LLAMA_API llama_moe_bubble_yield_hooks get_thread_bubble_yield_hooks() noexcept {
    return tl_bubble_yield_hooks;
}

LLAMA_API bool is_stage2_miss_active() noexcept {
    return tl_stage2_miss_active;
}

LLAMA_API bool set_stage2_miss_active(bool active) noexcept {
    const bool prev = tl_stage2_miss_active;
    tl_stage2_miss_active = active;
    return prev;
}
} // namespace llama_moe_detail

extern "C" struct llama_moe_bubble_yield_hooks llama_moe_set_thread_bubble_yield_hooks(
        struct llama_moe_bubble_yield_hooks hooks) {
    const auto prev = llama_moe_detail::tl_bubble_yield_hooks;
    llama_moe_detail::tl_bubble_yield_hooks = hooks;
    return prev;
}

extern "C" void llama_moe_sync_htp_backends(struct llama_context * ctx) {
    if (!ctx) {
        return;
    }
    ggml_backend_sched_t sched = ctx->get_sched();
    if (!sched) {
        return;
    }
    const int n_backends = ggml_backend_sched_get_n_backends(sched);
    for (int i = 0; i < n_backends; ++i) {
        ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
        if (!b) {
            continue;
        }
        const char * name = ggml_backend_name(b);
        if (name != nullptr && std::strncmp(name, "HTP", 3) == 0) {
            ggml_backend_synchronize(b);
        }
    }
}

using namespace llama_moe_detail;

llama_moe_slot_runtime::impl::safe_slot_ids_guard::~safe_slot_ids_guard() {
    if (!committed && owner && dst) {
        owner->write_error_slot_ids(layer, dst, partial_scatter);
    }
}

void llama_moe_slot_runtime::impl::safe_slot_ids_guard::commit(const std::vector<int32_t> & ids) {
    const int64_t t0 = now_ns();
    owner->write_i32_ids(dst, ids);
    committed = true;
    owner->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
}

void llama_moe_slot_runtime::impl::process_begin_round() {
    abort_all_decode_split();
    if (!stage2_step_active.load(std::memory_order_acquire)) {
        reset_step_telemetry(/*keep_cleared=*/true);
        ++graph_epoch;
        if (global_slots) sample_packed_pressure();
    }
    // 每张图的 I/O 计时窗口：从第一个 MoE 层进入 process() 到最后一个 MoE 层结束。
    // 只用于诊断，不改变任何读路径/调度。
    if (env.q4_io_timing) {
        io_round_active = true;
        io_round_begin_ns = now_ns();
        io_round_self_start = q4_read_self_io();
        io_round_start_pread_calls = io_direct.pread_calls.load(std::memory_order_relaxed);
        io_round_start_pread_bytes = io_direct.pread_bytes.load(std::memory_order_relaxed);
        io_round_start_copy_bytes  = io_direct.copy_bytes.load(std::memory_order_relaxed);
        io_round_start_direct_ok   = io_direct.direct_ok.load(std::memory_order_relaxed);
        io_round_start_direct_fallback = io_direct.direct_fallback.load(std::memory_order_relaxed);
        io_round_start_io_bytes = io_bytes_all.load(std::memory_order_relaxed);
        io_round_start_io_calls = io_calls_all.load(std::memory_order_relaxed);
    }
}

void llama_moe_slot_runtime::impl::process_release_previous_protected(const moe_handoff_context & trace_context) {
    auto & previous = layers[(size_t) protected_layer];
    std::lock_guard<std::mutex> release(previous.mutex);
    if (previous.manager) {
        if (handoff_trace.enabled()) {
            auto c = trace_context; c.layer = protected_layer; c.domain = "window";
            for (size_t i = 0; i < previous.manager->selected_size(); ++i) {
                const int32_t e = previous.manager->selected_ids()[i]; const auto resident = previous.manager->lookup(e);
                handoff_trace.emit("LEASE_RELEASE", handoff_request(c, resident.request), e, resident.request.slot);
            }
        }
        previous.manager->release_selected();
    } else std::fill(previous.protected_experts.begin(), previous.protected_experts.end(), 0);
    protected_layer = -1;
}

void llama_moe_slot_runtime::impl::process_prepare_prefill_pf(int layer, int64_t t_enter_ns, int32_t n_rows, bool window_mode, bool phase_window, bool prefill_pf_mode, bool prefill_split_mode, bool prefill_pf_chained) {
    if (prefill_pf_mode) {
        if (layer == first_moe_layer) {
            if (!prefill_pf_first_layer_primed) {
                // Chunk started without prefetch_first_layer() (e.g. ubatch < 512): drain and
                // invalidate any stale bank_pf / prefill_pf_next_target from a prior/aborted chunk.
                prefill_pf_drain(true);
                if (pf_shared_routes_active) {
                    pf_chunk_gen.fetch_add(1, std::memory_order_acq_rel);
                    reset_pf_delta_cursors();
                }
            }
            prefill_pf_first_layer_primed = false;
        }
        if (pf_prev_layer == layer - 1 && pf_prev_nrows == n_rows && pf_prev_exit_ns > 0) {
            // Cap single-sample HTP delta at 2s so OS suspend/preemption spikes cannot poison the EMA.
            const double htp_dt = std::min(
                (double) std::max<int64_t>(0, t_enter_ns - pf_prev_exit_ns), 2.0e9);
            const bool is_rec = layer >= 0 && (uint32_t) layer < model.hparams.n_layer &&
                                model.hparams.is_recurrent((uint32_t) layer);
            pf_htp_shadow.observe(layer, first_moe_layer, is_rec, htp_dt);
            pf_ema_htp_ns = pf_htp_shadow.scalar_ema;
        } else if (pf_prev_nrows != n_rows) {
            pf_htp_shadow.rescale_for_rows(pf_prev_nrows, n_rows);
            pf_ema_htp_ns = pf_htp_shadow.scalar_ema;
        }
    } else if (!window_mode && pf_shared_routes_active && layer == first_moe_layer) {
        pf_chunk_gen.fetch_add(1, std::memory_order_acq_rel);
        reset_pf_delta_cursors();
    }
    if (window_mode || !prefill_pf_mode) {
        prefill_pf_drain(true);
    } else if (!prefill_split_mode && !prefill_pf_chained) {
        prefill_pf_drain(false);
    }
    const bool pf_delta_active_now =
        pf_delta_pool_active &&
        (pf_delta_in_use.load(std::memory_order_acquire) ||
         pf_delta_prealloc_active.load(std::memory_order_acquire));
    if (pf_delta_active_now &&
        llama_moe::should_release_pf_delta_on_layer_lazy(
            layer, first_moe_layer, phase_window, true, env.pf_delta_retain,
            [] { return (int64_t) pressure_read_avail_kb(); },
            [this] {
                return llama_moe::pf_delta_prealloc_safety_floor_kb(
                    chunk_paging_grow_floor_kb, effective_pf_delta_shrink_low_kb());
            })) {
        release_pf_delta_pool();
    }
}

bool llama_moe_slot_runtime::impl::process_prepare_layer_phase(int layer, layer_state & state, int32_t n_rows, bool phase_window, bool phase_reuse, bool window_mode, bool lookahead_step, bool prefill_tail_output_layer, const moe_handoff_context & trace_context) {
    if (managers_active() && phase_window != was_window) {
        lookahead.reset(); lookahead.drain();
        if (phase_reuse) {
            if (prefill_tail_output_layer) {
                // Final layer sliced to inp_out_ids inside a multi-token prefill
                // ubatch: reset only this layer's overlapping decode cache so
                // hybrid early layers (L0/L1) stay warm across prefill chunks.
                if (state.manager && state.dec_overlaps_prefill) {
                    std::lock_guard<std::mutex> reset(state.mutex);
                    state.manager->reset_binding();
                    state.clear_pf_exclusive_resident();
                    state.dec_warmed_once.store(false, std::memory_order_release);
                    state.dec_warmed_wide.store(false, std::memory_order_release);
                    invalidate_dsp_fastpath_layer(state);
                    auto c = trace_context; c.layer = layer; c.binding = state.manager->binding_generation(); c.domain = "window";
                    handoff_trace.emit("BINDING_RESET", c);
                }
            } else {
                for (size_t il = 0; il < layers.size(); ++il) {
                    auto & old = layers[il];
                    if (!old.manager || !old.dec_overlaps_prefill) continue;
                    std::lock_guard<std::mutex> reset(old.mutex); old.manager->reset_binding();
                    old.clear_pf_exclusive_resident();
                    old.dec_warmed_once.store(false, std::memory_order_release);
                    old.dec_warmed_wide.store(false, std::memory_order_release);
                    invalidate_dsp_fastpath_layer(old);
                    auto c = trace_context; c.layer = (int32_t) il; c.binding = old.manager->binding_generation(); c.domain = "window";
                    handoff_trace.emit("BINDING_RESET", c);
                }
            }
        }
    }

    if (!window_mode && layer == first_moe_layer && n_rows > 8) {
        prefill_turn_tokens.fetch_add((int64_t) n_rows, std::memory_order_acq_rel);
        prefill_pf_l0_turn_tokens_hint.store(0, std::memory_order_release);
    }

    const bool warm_enabled = prefill_warm_enabled.load(std::memory_order_acquire);
    const bool need_ram_cache_warm = prefill_dec_ram_hit_eligible(state, window_mode) &&
        n_rows > 8 && prefill_warm_rows() > 0 &&
        (!state.dec_warmed_once.load(std::memory_order_acquire) ||
         (!pf_shared_routes_active && n_rows >= 256 &&
          !state.dec_warmed_wide.load(std::memory_order_acquire)));
    if (!window_mode && !(direct_prefetch && lookahead_step) && (((warm_enabled || need_ram_cache_warm) && prefill_warm_rows() > 0) || phase_reuse) && lookahead.enabled) {
        // Drain before taking a layer lock: the worker also locks its target.
        lookahead.reset();
        lookahead.drain();
    }

    if (phase_reuse && !window_mode) {
        // Bank writes only invalidate placement snapshots for layers whose
        // decode window physically overlaps the prefill bank(s). Never resurrect
        // prewarm_ready once it has already been consumed by an earlier decode.
        prewarm_placed.erase(
            std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
                [&](const llama_moe_slot_runtime::impl::prewarm_place & p) {
                    return p.layer < 0 || p.layer >= (int) layers.size() ||
                           layers[(size_t) p.layer].dec_overlaps_prefill;
                }),
            prewarm_placed.end());
        prewarm_ready = prewarm_ready && !prewarm_placed.empty();
    }
    return need_ram_cache_warm;
}

void llama_moe_slot_runtime::impl::process_enter_window_phase(int layer, layer_state & state) {
    prefill_turn_tokens.store(0, std::memory_order_release);
    prefill_pf_l0_turn_tokens_hint.store(0, std::memory_order_release);
    for (auto & st : layers) {
        if (!st.enabled) {
            continue;
        }
        // Entering Decode: reset per-turn wide prefill warm & previous-chunk
        // frequency history so the next prefill turn refreshes dec_ram with the
        // new document's hot experts while preserving existing residents on Chunk 1.
        st.dec_warmed_wide.store(false, std::memory_order_release);
        st.pf_prev_chunk_freq.clear();
        // Under shared zero-evict prefill routes with disjoint decode arenas,
        // prefill never writes to Decode's slot_to_expert / expert_to_slot map,
        // so preserve Decode residents & cold-fills directly without clearing.
        if (pf_shared_routes_active && !st.dec_overlaps_prefill) {
            continue;
        }
        // 当前层（layer 0）的 mutex 已经被上面那个 lock_guard 持有了，
        // 再锁一次会**自死锁**（std::mutex 不可重入）。它由下面那段直接清。
        if (&st == &state) {
            continue;
        }
        std::lock_guard<std::mutex> lk(st.mutex);
        clear_layer_cache(st);
        st.clear_pf_exclusive_resident();
    }
    // 当前层自己在锁内清（不用再锁）
    if (!(pf_shared_routes_active && !state.dec_overlaps_prefill)) {
        clear_layer_cache(state);
        state.clear_pf_exclusive_resident();
    }

    // 缓存预热：窗口刚开、缓存刚清空（每轮生成都会走到这里一次）。
    //
    // 若这轮已经在 prefill 之前调过 `prewarm_experts()`（App 的正常路径），
    // 那批专家**已经读进窗口**且 prefill 碰不到它（decode 段与 prefill 段物理分离），
    // 这里只需**重新发布映射**（纯整数操作、零 I/O）；否则退回「现在读」的老路径。
    // 此刻 layer 0 的锁已被本函数持有，两个函数对当前层都不再加锁。
    if (prewarm_ready) {
        const size_t n_before = prewarm_placed.size();
        publish_prewarm_placed(layer);
        moe_log("prewarm: 重挂 %zu 个已预热专家（无 I/O，数据活过 prefill）", n_before);
    } else {
        prewarm_windows(layer);
    }
    // Both paths have installed live mappings. Window computation can now
    // evict these slots, so their placement snapshot must not be republished
    // after a later prefill (including the initialization seq-rm probe).
    prewarm_ready = false;
    prewarm_placed.clear();
}

void llama_moe_slot_runtime::impl::process_clear_shared_decode(layer_state & state, int32_t n_rows) {
    clear_shared_decode();
    if (!(pf_shared_routes_active && !state.dec_overlaps_prefill)) {
        clear_layer_cache(state);
        if (!state.manager || state.dec_overlaps_prefill) {
            ++step_telemetry.cleared_decode_layers;
        }
    }
    if (shared_decode_cache && n_rows > 1 && !warned_multi_row_shared) {
        warned_multi_row_shared = true;
        moe_log("shared-decode: a %d-row batch clears the shared ClassLRU map; shared decode "
                "only caches single-row decode (prefill clears it once, --spec-type makes "
                "speculative verification clear it every decode step)", n_rows);
    }
}

void llama_moe_slot_runtime::impl::process_record_window_miss(layer_state & state) {
    const auto & experts = state.scratch_experts;
    miss_pos_steps++;
    for (size_t i = 0; i < experts.size() && i < 16; ++i) {
        if (experts[i] >= 0 && experts[i] < n_expert &&
            cached_slot(state, experts[i], /*window_mode=*/true) < 0) {
            miss_pos[i]++;
        }
    }
}

int llama_moe_slot_runtime::impl::process_build_demand_request(
        int layer, layer_state & state, bool window_mode, bool managed,
        llama_moe::shared_slot_cache * shared_decode, int32_t n_used,
        std::array<uint8_t, 512> * exp_min_row, int32_t & resident_at_lookup,
        const moe_handoff_context & trace_context) {
    const auto & experts = state.scratch_experts;
    auto & requested = state.scratch_requested;
    const bool indexed_union = managed && live_union_active && env.live_union_indexed;
    auto & union_ids = state.scratch_union_ids;
    if (indexed_union) {
        union_ids.clear();
        const size_t max_unique = std::min(experts.size(), (size_t) n_expert);
        if (union_ids.capacity() < max_unique) {
            union_ids.reserve(max_unique);
        }
    }
    int n_unique = 0;
    for (size_t i = 0; i < experts.size(); ++i) {
        if (experts[i] < 0 || experts[i] >= n_expert) {
            throw std::runtime_error("MoE expert id is out of range");
        }
        if (exp_min_row && (size_t) experts[i] < exp_min_row->size()) {
            auto & first_row = (*exp_min_row)[(size_t) experts[i]];
            first_row = std::min(first_row, (uint8_t) (i / (size_t) n_used));
        }
        if (handoff_trace.enabled()) handoff_trace.emit("DEMAND_ROUTE", trace_context, experts[i], -1, (int32_t) i);
        if (!requested[(size_t) experts[i]]) {
            ++n_unique;
            if (indexed_union) {
                union_ids.push_back(experts[i]);
            }
            if (managed) {
                state.requests[(size_t) experts[i]] = {};
                resident_at_lookup += state.manager->resident_slot(experts[i]) >= 0 ? 1 : 0;
            }
            if (handoff_trace.enabled()) {
                const auto o = managed ? state.manager->lookup(experts[i]) : llama_moe::slot_manager::observation{};
                const int32_t slot = shared_decode ? shared_decode->slot(layer, experts[i]) :
                    cached_slot(state, experts[i], window_mode);
                const auto name = slot >= 0 ? "LOOKUP_READY" : managed && o.state == llama_moe::slot_manager::phase::queued ? "LOOKUP_QUEUED" :
                    managed && o.state == llama_moe::slot_manager::phase::loading ? "LOOKUP_LOADING" : "LOOKUP_MISS";
                handoff_trace.emit(name, handoff_request(trace_context, o.request), experts[i], slot >= 0 ? slot : o.request.slot);
            }
            if (shared_decode) {
                shared_decode->touch(layer, experts[i]);
            }
            requested[experts[i]] = 1;
        }
    }
    if (hot_cache_active) {
        record_hot_expert_hits_locked(state, experts.data(), experts.size(), window_mode ? 2u : 1u);
    }
    return n_unique;
}

void llama_moe_slot_runtime::impl::process_live_union_admit(
        int layer, layer_state & state, int32_t n_rows, int32_t union_size,
        moe_handoff_lock_scope & process_lock) {
    const auto decision = live_union_admit(state, layer, n_rows, union_size, state.scratch_requested, process_lock);
    if (decision.v == llama_moe::admission_decision::verdict::bank) {
        // **按静态不变量不可达**：resolve_live_union_rows() 保证
        //   min(window_max_rows × top_k, n_expert) + pins <= 每层物理容量，
        // 而 |U| <= min(rows × top_k, n_expert)、在途预读也已经在上面让位了。
        // 真到了这里说明不变量被破坏（例如运行期改了窗口宽度/预读深度）。
        // 此时**不能**退到 bank：图已经按每层 `.dec` 张量建好，改槽段会静默
        // 读错专家权重。宁可在这里干净地停下 —— 位置在发布之前，没有半发布。
        throw std::runtime_error(format(
            "live-union: layer %d rows %d union %d cannot fit the window (%d slots); "
            "the graph was built with per-layer decode tensors, so falling back to the bank "
            "would read the wrong expert weights. Reduce LLAMA_MOE_WINDOW_MAX_ROWS or pins.",
            layer, (int) n_rows, (int) union_size, (int) demand_capacity(state)));
    }
}

void llama_moe_slot_runtime::impl::process_record_recall(int layer, const std::vector<uint8_t> & requested) {
    std::lock_guard<std::mutex> lk(pred_mtx);
    const auto & hist = pred_hist[(size_t) layer];
    const size_t hlen = pred_hist_len[(size_t) layer];
    for (size_t hi = 0; hi < hlen; ++hi) {
        const auto & entry = hist[hi];
        const int32_t k = layer - entry.first;
        if (k < 1 || k > 8) {
            continue;
        }
        uint64_t hit = 0;
        for (int32_t e : entry.second) {
            if (e >= 0 && e < n_expert && requested[(size_t) e]) {
                hit++;
            }
        }
        recall_hit[k]  += hit;
        recall_pred[k] += entry.second.size();
    }
    pred_hist_len[(size_t) layer] = 0;
}

void llama_moe_slot_runtime::impl::process_take_lookahead_hits(int layer, layer_state & state) {
    const auto & requested = state.scratch_requested;
    std::vector<lookahead_expert_prefetch::hit> hits;
    lookahead.take(layer, hits);
    for (const auto & h : hits) {
        if (h.expert < 0 || h.expert >= n_expert) {
            continue;
        }
        if (!requested[(size_t) h.expert] || state.expert_to_slot[h.expert] >= 0) {
            continue;
        }
        state.slot_to_expert[h.slot] = h.expert;
        state.expert_to_slot[h.expert] = h.slot;
        state.slot_age[h.slot] = state.touch_age();
        lookahead.n_hits.fetch_add(1, std::memory_order_relaxed);
    }
}

std::pair<int32_t, int32_t> llama_moe_slot_runtime::impl::process_compute_alloc_range(
        const layer_state & state, bool window_mode, bool lookahead_step) {
    int32_t alloc_lo = 0;
    int32_t alloc_hi = n_slots;
    if (window_mode) {
        alloc_lo = state.window_start;
        // 分区模式：主路径只从缓存区分配，暂存区留给预读（互不挤占）。
        // 统一模式：主路径也可用整个窗口 —— 用到的专家因此天然进入跨 token LRU，
        // 不会被「预读区每步重填」冲掉。
        // 边界用**本层宽度**（各层不同，见 layer_state::window_width）。
        const int32_t w_il = state.window_width > 0
            ? state.window_width : (decode_window + prefetch_slots);
        alloc_hi = state.window_start + w_il -
                   (prefetch_unified ? 0 : prefetch_slots);
    } else if (lookahead_step && !lookahead.window_mode) {
        alloc_hi = lookahead.slot_floor();
    }
    return {alloc_lo, alloc_hi};
}

bool llama_moe_slot_runtime::impl::process_record_recall_and_prepare_keep_hints(
        int layer, layer_state & state, bool managed, bool do_recall, bool do_keep,
        const std::vector<uint8_t> & requested) {
    auto & pred = state.scratch_pred_in;
    if (do_keep) {
        pred.clear();
    }
    if (do_recall || do_keep) {
        std::lock_guard<std::mutex> lk(pred_mtx);
        if (do_recall) {
            const auto & hist = pred_hist[(size_t) layer];
            const size_t hlen = pred_hist_len[(size_t) layer];
            for (size_t hi = 0; hi < hlen; ++hi) {
                const auto & entry = hist[hi];
                const int32_t k = layer - entry.first;
                if (k < 1 || k > 8) {
                    continue;
                }
                uint64_t hit = 0;
                for (int32_t e : entry.second) {
                    if (e >= 0 && e < n_expert && requested[(size_t) e]) {
                        hit++;
                    }
                }
                recall_hit[k]  += hit;
                recall_pred[k] += entry.second.size();
            }
            pred_hist_len[(size_t) layer] = 0;
        }
        if (do_keep) {
            auto & armed = predicted[(size_t) layer];
            auto & hint  = pred_hint[(size_t) layer];
            if (!armed.empty()) {
                pred.insert(pred.end(), armed.begin(), armed.end());
                armed.clear();
            }
            if (!hint.empty()) {
                pred.insert(pred.end(), hint.begin(), hint.end());
                hint.clear();
            }
        }
    }
    if (!do_keep) {
        return false;
    }
    if (managed) {
        state.manager->set_hints(pred);
        return false;
    }
    if (pred.empty()) {
        return false;
    }
    auto & keep = state.scratch_keep;
    keep.assign((size_t) n_expert, 0);
    for (int32_t e : pred) {
        if (e >= 0 && e < n_expert) {
            keep[(size_t) e] = 1;
        }
    }
    return true;
}

bool llama_moe_slot_runtime::impl::process_prepare_keep_hints(int layer, layer_state & state, bool managed) {
    auto & pred = state.scratch_pred_in;
    pred.clear();
    {
        std::lock_guard<std::mutex> lk(pred_mtx);
        auto & armed = predicted[(size_t) layer];
        auto & hint  = pred_hint[(size_t) layer];
        if (!armed.empty()) {
            pred.insert(pred.end(), armed.begin(), armed.end());
            armed.clear();             // 用完即清且保留容量
        }
        if (!hint.empty()) {
            pred.insert(pred.end(), hint.begin(), hint.end());
            hint.clear();              // 用完即清且保留容量
        }
    }
    if (managed) {
        state.manager->set_hints(pred);
        return false;
    }
    if (pred.empty()) {
        return false;
    }
    auto & keep = state.scratch_keep;
    keep.assign((size_t) n_expert, 0);
    for (int32_t e : pred) {
        if (e >= 0 && e < n_expert) {
            keep[(size_t) e] = 1;
        }
    }
    return true;
}

void llama_moe_slot_runtime::impl::process_build_pending(
        int layer, layer_state & state, bool window_mode, bool managed,
        bool prefill_pf_mode, bool allow_defer, llama_moe::shared_slot_cache * shared_decode,
        int32_t n_used_row, int32_t alloc_lo, int32_t alloc_hi, bool has_keep,
        bool & paging_evicted, const moe_handoff_context & trace_context) {
    const auto & experts = state.scratch_experts;
    const auto & requested = state.scratch_requested;
    const size_t count = experts.size();
    auto & slots = state.scratch_slots;
    auto & pending = state.scratch_pending;
    const auto & keep = state.scratch_keep;
    auto & defer_list = deferred[(size_t) layer];
    defer_list.clear();
    const int32_t split_at   = n_used_row - matmul_split;
    const bool defer_by_rank = allow_defer && window_mode && matmul_split > 0 && split_at > 0;

    try {
    const size_t max_window_slots = (size_t) std::min<int64_t>(
        (int64_t) count,
        std::max<int64_t>(0, (int64_t) (alloc_hi - alloc_lo)));
    if (!managed) {
        const size_t max_pending = std::max<size_t>(
            max_window_slots,
            (size_t) std::min<int64_t>((int64_t) count, (int64_t) n_expert));
        if (pending.capacity() < pending.size() + max_pending) {
            pending.reserve(pending.size() + max_pending);
        }
    }
    if (defer_by_rank) {
        const size_t max_defer = max_window_slots;
        if (defer_list.capacity() < max_defer) {
            if (llama_moe::env::live_test_fail_defer_alloc()) {
                throw std::bad_alloc();
            }
            defer_list.reserve(max_defer);
        }
    }
    if (shared_decode) {
        for (int32_t expert = 0; expert < n_expert; ++expert) {
            if (requested[expert] && shared_decode->slot(layer, expert) < 0) {
                const int32_t slot = shared_decode->claim(layer, expert, requested);
                auto submitted = trace_context;
                submitted.io_id = handoff_trace.new_io_id();
                pending.push_back({expert, slot, {}, submitted.io_id});
                handoff_trace.emit("DEMAND_READ_SUBMIT", submitted, expert, slot);
            }
        }
    }

    if (!window_mode && pf_shared_routes_active && !state.dec_overlaps_prefill) {
        // Shared zero-evict prefill (synchronous path): route via identity logical slot
        // (slot == expert) and NEVER mutate Decode's state.slot_to_expert / expert_to_slot!
        std::vector<uint8_t> pf_queued((size_t) n_expert, 0);
        for (size_t pos = 0; pos < count; ++pos) {
            const int32_t expert = experts[pos];
            slots[pos] = expert;
            if (!pf_queued[(size_t) expert]) {
                pf_queued[(size_t) expert] = 1;
                if (prefill_pf_mode &&
                    prefill_pf_done_layer == layer &&
                    (size_t) expert < prefill_pf_done_mask.size() &&
                    prefill_pf_done_mask[(size_t) expert]) {
                    prefill_pf_hits.fetch_add(1, std::memory_order_relaxed);
                } else {
                    pending.push_back({ expert, expert, {}, 0 });
                }
            }
        }
    } else for (size_t pos = 0; pos < count; ++pos) {
        const int32_t expert = experts[pos];
        if (shared_decode) {
            slots[pos] = shared_decode->slot(layer, expert);
            continue;
        }
        if (prefill_pf_mode) {
            // Identity slot mapping in Bank (layer % 2) when n_slots == n_expert.
            if (state.expert_to_slot[expert] >= 0) {
                slots[pos] = state.expert_to_slot[expert];
                continue;
            }
            const int32_t slot = expert;
            state.slot_to_expert[slot] = expert;
            state.expert_to_slot[expert] = slot;
            state.slot_age[slot] = ++state.age;
            slots[pos] = slot;
            if (prefill_pf_done_layer == layer &&
                (size_t) expert < prefill_pf_done_mask.size() &&
                prefill_pf_done_mask[(size_t) expert]) {
                prefill_pf_hits.fetch_add(1, std::memory_order_relaxed);
            } else {
                pending.push_back({ expert, slot, {}, 0 });
            }
            continue;
        }
        if (managed) {
            auto & r = state.requests[(size_t) expert];
            if (!r.request) {
                r = state.manager->acquire(expert, {graph_epoch, 0});
                if (!r.request) {
                    handoff_trace.emit("SLOT_CAPACITY_FAIL", trace_context, expert);
                    throw std::runtime_error("selected MoE experts exceed unpinned managed window capacity");
                }
                trace_managed_claim(state, r, trace_context);
                if (chunk_paging && r.victim) {
                    paging_evicted = true;
                }
                const auto c = handoff_request(trace_context, r.request);
                if (r.owner) {
                    auto submitted = c; submitted.io_id = handoff_trace.new_io_id();
                    pending.push_back({expert, r.request.slot, r.request, submitted.io_id});
                    handoff_trace.emit("DEMAND_READ_SUBMIT", submitted, expert, r.request.slot);
                } else if (r.action == llama_moe::slot_manager::outcome::joined) {
                    ++manager_joined; handoff_trace.emit("JOIN_LOADING", c, expert, r.request.slot);
                } else { ++manager_reused; handoff_trace.emit("RESIDENT_REUSE", c, expert, r.request.slot); }
            }
            slots[pos] = r.request.slot; continue;
        }
        if (state.expert_to_slot[expert] >= 0) {
            slots[pos] = state.expert_to_slot[expert];   // 已驻留，无需读取
            continue;
        }

        int32_t slot = state.first_free_slot(alloc_lo, alloc_hi, window_mode, expert);
        if (slot < 0) {
            // 淘汰时跳过 kSlotPending：那是预读 worker 正在写的 slot，
            // 动它会让 worker 把内容写到一个已经属于别人的位置。
            //
            // 两轮挑选：第一轮只考虑「预测下一步不会用」的条目（keep[]==0），
            // 第二轮才放宽。这样预测会用的条目能多留一步 —— 零 I/O 成本的收益。
            for (int pass = 0; pass < 2 && slot < 0; ++pass) {
                for (int32_t candidate = alloc_lo; candidate < alloc_hi; ++candidate) {
                    if (window_mode && !state.window_slot_backed(candidate)) continue;
                    const int32_t resident = state.slot_to_expert[candidate];
                    if (resident == kSlotPending) {
                        continue;
                    }
                    if (resident == kSlotFree) {
                        if (window_mode && !state.claim_physical_slot(candidate)) continue;
                        slot = candidate;
                        break;
                    }
                    if (resident < 0 || resident >= n_expert) {
                        throw std::runtime_error("invalid resident expert in MoE eviction");
                    }
                    if (pass == 0 && has_keep && keep[(size_t) resident]) {
                        continue;   // 预测下一步要用，先不动它
                    }
                    if (!requested[resident] && (slot < 0 || (window_mode && state.preferred_slot(candidate, expert) != state.preferred_slot(slot, expert)
                            ? state.preferred_slot(candidate, expert) : state.unmanaged_evict_better(candidate, slot)))) {
                        slot = candidate;
                    }
                }
                if (pass == 0) {
                    if (slot >= 0) {
                        lookahead.n_evict_saved.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        // pass0 一个都没找到 —— 说明候选**全在预测集里**，
                        // 也就是「保护预测条目」这个策略真的起了约束作用。
                        lookahead.n_evict_forced.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }
        if (global_spare_target && window_mode && (slot < 0 || state.slot_to_expert[(size_t) slot] >= 0) &&
                !state.cold_offers.empty()) {
            const int borrowed = take_cold_offer(layer, alloc_lo, alloc_hi, slot < 0 ? UINT64_MAX : state.slot_age[(size_t) slot]);
            if (borrowed >= 0) {
                slot = borrowed;
                paging_evicted = true;
            }
        }
        if (slot < 0) {
            throw std::runtime_error(format(
                "layer %d requires more than %d unique experts in one graph; reduce ubatch or increase --moe-slot-bank",
                layer, alloc_hi - alloc_lo));
        }

        auto submitted = trace_context; submitted.io_id = handoff_trace.new_io_id();
        const bool defer_this = defer_by_rank &&
            (int32_t) (pos % (size_t) n_used_row) >= split_at;
        // Track the slot in defer_list / pending BEFORE evicting or publishing
        // kSlotPending so a throwing vector growth can never orphan a slot
        // outside rollback_unmanaged_pending_locked().
        if (defer_this) {
            if (defer_list.size() == defer_list.capacity() && llama_moe::env::live_test_fail_defer_alloc()) {
                throw std::bad_alloc();
            }
            defer_list.push_back({ expert, slot, {} });
        } else {
            pending.push_back({ expert, slot, {}, submitted.io_id });
        }

        const int32_t evicted = state.slot_to_expert[slot];
        clear_legacy_pf_fresh(state, slot, evicted >= 0);
        if (evicted >= 0) {
            handoff_trace.emit("LEGACY_SLOT_EVICT", submitted, evicted, slot);
            state.expert_to_slot[evicted] = kSlotFree;
            if (chunk_paging) {
                paging_evicted = true;
            }
        }
        state.slot_age[slot] = state.touch_age();
        slots[pos] = slot;
        if (defer_this) {
            // 延后：槽位标 kSlotPending 占住（别处不会动它），phase B 读完再发布。
            state.slot_to_expert[slot] = kSlotPending;
        } else {
            state.slot_to_expert[slot] = expert;
            state.expert_to_slot[expert] = slot;
            handoff_trace.emit("DEMAND_READ_SUBMIT", submitted, expert, slot);
            handoff_trace.emit("LEGACY_MAPPING_VISIBLE", submitted, expert, slot);
        }
    }
    } catch (...) {
        if (!managed) {
            rollback_unmanaged_pending_locked(layer, state, pending, window_mode);
            pending.clear();
        }
        throw;
    }
}

size_t llama_moe_slot_runtime::impl::process_prepare_install_budget(int layer, layer_state & state, const moe_handoff_context & trace_context, io_trace_payload & needed_trace) {
    if (handoff_trace.enabled()) {
        for (size_t i = 0; i < state.manager->selected_size(); ++i) {
            const int32_t expert = state.manager->selected_ids()[i];
            const auto request = state.requests[(size_t) expert].request;
            handoff_trace.emit("LEASE_ACQUIRE", handoff_request(trace_context, request), expert, request.slot);
        }
    }
    size_t io_needed_count = 0;
    if (io_budget) {
        needed_trace.context.binding = state.manager->binding_generation();
        for (size_t i = 0; i < state.manager->selected_size(); ++i) {
            const int32_t expert = state.manager->selected_ids()[i]; const auto & r = state.requests[(size_t) expert];
            if (r.action != llama_moe::slot_manager::outcome::joined) continue;
            io_needed_snapshot[io_needed_count++] = {layer, expert, r.request.binding, r.request.generation};
        }
        needed_trace.needed_count = (int32_t) io_needed_count;
    }
    return io_needed_count;
}

llama_moe_slot_runtime::impl::install_timing llama_moe_slot_runtime::impl::process_install_demand(
        int layer, layer_state & state, bool managed, bool window_mode,
        moe_handoff_lock_scope & process_lock, const moe_handoff_context & trace_context,
        io_trace_payload & needed_trace, size_t io_needed_count) {
    auto & pending = state.scratch_pending;
    if (direct_buft && direct_small) route_resident_experts(layer, pending);

    // Reading in expert-file order changes only the I/O schedule. Slot assignments
    // and router rank order remain untouched, so the matmul reduction is identical.
    if (!window_mode && env.prefill_sort_reads) {
        std::sort(pending.begin(), pending.end(), [](const auto & a, const auto & b) {
            return a.expert < b.expert;
        });
    }

    const bool yield_ok = can_yield_during_install(*this, state, layer, window_mode);
    llama_moe_slot_runtime::impl::install_timing timing;
    {
        moe_handoff_span loading(handoff_trace, "LOAD_WAIT_BEGIN", "LOAD_WAIT_END", trace_context);
        const int64_t begin = now_ns();
        if (managed) {
            process_lock.release();
            try {
                bool has_joined = false;
                if (pending.empty() && yield_ok) {
                    for (size_t i = 0; i < state.manager->selected_size(); ++i) {
                        const int32_t expert = state.manager->selected_ids()[i];
                        if (state.requests[(size_t) expert].action == llama_moe::slot_manager::outcome::joined) {
                            has_joined = true;
                            break;
                        }
                    }
                }
                {
                    moe_bubble_yield_guard bubble_guard(
                        layer,
                        !pending.empty() ? (int32_t) pending.size() : (has_joined ? 1 : 0),
                        !window_mode,
                        yield_ok);
                    auto needed = io_budget ? io_budget->begin_needed(io_needed_snapshot.data(), io_needed_count, &needed_trace) :
                        llama_moe::io_admission::needed_scope{};
                    {
                        auto demand_guard = !pending.empty()
                            ? adaptive_lookahead.demand_gate().acquire_demand()
                            : llama_moe::demand_priority_gate::demand_scope{};
                        timing = install_pending(state, pending, true);
                    }
                    // All own misses are in flight/completed before joining only the
                    // selected Loading generations; queued PF was stolen above.
                    // demand_guard is already released so joined prefetches are never delayed.
                    for (size_t i = 0; i < state.manager->selected_size(); ++i) {
                        const int32_t expert = state.manager->selected_ids()[i];
                        auto & r = state.requests[(size_t) expert];
                        if (r.action == llama_moe::slot_manager::outcome::joined) r.request = wait_managed(state, r.request, trace_context, timing);
                    }
                } // Needed scope & bubble_guard are cleared before taking L, including exceptions.
                process_lock.acquire();
                const auto & experts = state.scratch_experts;
                auto & slots = state.scratch_slots;
                for (size_t pos = 0; pos < experts.size(); ++pos) {
                    const int32_t expert = experts[pos]; const auto o = state.manager->lookup(expert);
                    if (o.state != llama_moe::slot_manager::phase::resident) throw std::runtime_error("selected MoE request did not become Resident");
                    slots[pos] = o.request.slot;
                }
            } catch (...) { process_lock.acquire(); throw; }
            timing.wall_ns = now_ns() - begin;
        } else {
            std::vector<uint32_t> pf_freq;
            if (!window_mode && pf_shared_routes_active && pending.size() > 1 && n_expert > 0) {
                pf_freq.assign((size_t) n_expert, 0u);
                for (int32_t e : state.scratch_experts) {
                    if (e >= 0 && (size_t) e < pf_freq.size()) {
                        ++pf_freq[(size_t) e];
                    }
                }
            }
            auto demand_guard = !pending.empty()
                ? adaptive_lookahead.demand_gate().acquire_demand()
                : llama_moe::demand_priority_gate::demand_scope{};
            try {
                moe_bubble_yield_guard bubble_guard(
                    layer, (int32_t) pending.size(), !window_mode, yield_ok);
                timing = install_pending(state, pending, window_mode, nullptr,
                                         pf_freq.empty() ? nullptr : &pf_freq);
            } catch (...) {
                // Roll back eagerly published unmanaged mappings and deferred kSlotPending
                // reservations so a failed read never leaves corrupt/partial slots visible
                // as resident hits or permanently leaked kSlotPending slots on recovery.
                rollback_unmanaged_pending_locked(layer, state, pending, window_mode);
                pending.clear();
                throw;
            }
        }
        loading.complete();
    }
    if (audit_spare && window_mode) {
        moe_log("spare-install tick=%lld ns=%lld", (long long)chunk_paging_tick_seq, (long long)timing.wall_ns);
        for (const auto & entry : pending) moe_log("spare-load layer=%d expert=%d", (int)layer, entry.expert);
    }
    install_ns.fetch_add(timing.wall_ns, std::memory_order_relaxed);
    return timing;
}

void llama_moe_slot_runtime::impl::process_post_install_paging(
        int layer, layer_state & state, int32_t n_rows, int32_t alloc_lo,
        int32_t alloc_hi, bool managed, bool paging_evicted) {
    const auto & slots = state.scratch_slots;
    const size_t count = slots.size();
    ++chunk_paging_install_seen;
    if (!paging_evicted) {
        ++chunk_paging_install_no_evict;
    }
    if (chunk_paging_install_seen <= 8) {
        int32_t mn = 1 << 30, mx = -1;
        for (size_t pos = 0; pos < count; ++pos) if (slots[pos] >= 0) { mn = std::min(mn, slots[pos]); mx = std::max(mx, slots[pos]); }
        moe_log("chunk-paging: install seen=%llu layer=%zu count=%zu evicted=%d slots=[%d,%d] no_evict=%llu",
                (unsigned long long) chunk_paging_install_seen, layer, count,
                (int) paging_evicted, mn, mx,
                (unsigned long long) chunk_paging_install_no_evict);
    }
    for (size_t pos = 0; pos < count; ++pos) {
        if (slots[pos] >= 0) {
            chunk_paging_touch((int32_t) layer, slots[pos]);
        }
    }
    // Ask for an addressable peer while this layer still has slack.
    // The safe boundary coalesces requests before publishing DSP peers.
    bool low = false;
    if (!paging_evicted && global_spare_target && state.k8_missing) {
        const int needed = std::min(global_spare_target, state.k8_group_width);
        int free = 0;
        for (int slot = alloc_lo; slot < alloc_hi && free < needed; ++slot) {
            if (!state.window_slot_backed(slot) || state.slot_to_expert[(size_t) slot] != kSlotFree) continue;
            const int g = slot / state.k8_group_width;
            auto * shared = state.shared_chunks[(size_t) g];
            if (!shared) continue;
            const int id = state.shared_binding_base + g;
            const int owner = shared->owners[(size_t) (slot % state.k8_group_width)].load();
            if (owner == id || (!owner && (id == shared->primary || !shared->loan_budget ||
                                            shared->loan_budget->load() > 0))) ++free;
        }
        low = free < needed;
    }
    if (advance_spare) state.needs_spare |= paging_evicted || low;
    if (paging_evicted || low) {
        chunk_paging_note_shortage((int32_t) layer);
    }
    if (chunk_paging_trace) {
        moe_profile_log("{\"ev\":\"chunk-paging-path\",\"tick\":%lld,\"layer\":%zu,"
                "\"rows\":%zu,\"count\":%zu,\"evicted\":%d,\"window_mode\":1,"
                "\"managed\":%d,\"generation\":%llu}",
                (long long) chunk_paging_tick_seq, layer, (size_t) n_rows, count,
                (int) paging_evicted, managed ? 1 : 0, (unsigned long long) window_generation);
    }
}

void llama_moe_slot_runtime::impl::process_finish_window_layer(
        int layer, layer_state & state, bool window_mode, bool managed,
        const std::array<uint8_t, 512> * exp_min_row, int n_unique, int32_t n_rows, int32_t n_used,
        bool shared_decode, int32_t eff_pf_depth, size_t io_needed_count,
        const moe_handoff_context & trace_context, moe_handoff_lock_scope & process_lock) {
    const auto & experts = state.scratch_experts;
    const auto & slots = state.scratch_slots;
    const auto & pending = state.scratch_pending;
    const size_t count = experts.size();
    if (exp_min_row) {
        for (const auto & entry : pending) {
            const int32_t e = entry.expert;
            if (e >= 0 && (size_t) e < exp_min_row->size()) {
                const uint8_t mr = (*exp_min_row)[(size_t) e];
                if (mr > 0 && mr < 0xFF &&
                    (size_t) state.spec_miss_count < llama_moe_slot_runtime::impl::layer_state::kMaxSpecMiss) {
                    const size_t idx = state.spec_miss_count++;
                    state.spec_miss_exp[idx] = e;
                    state.spec_miss_min_row[idx] = mr;
                }
            }
        }
    }
    bool any_pf_promoted = false;
    bool any_pf_fresh_used = false;
    uint32_t layer_pf_fresh_hits = 0;
    if (window_mode) {
        if (managed) {
            state.manager->begin_step(n_rows);
        } else if (!shared_decode && state.unmanaged_evict_policy == llama_moe::slot_manager::evict_policy::lrfu) {
            state.unmanaged_lrfu.begin_step(n_rows);
        }
    }
    for (size_t step = 0; step < count; ++step) {
        const size_t i = exp_min_row ? (count - 1 - step) : step;
        if (slots[i] < 0) {
            throw std::runtime_error("MoE expert was not installed");
        }
        const int32_t rank = n_used > 0 ? (int32_t) (i % (size_t) n_used) : -1;
        if (managed) {
            bool pf_fresh_hit = false;
            const bool promoted = state.manager->touch(experts[i], &pf_fresh_hit, rank);
            if (pf_fresh_hit) {
                any_pf_fresh_used = true;
                ++layer_pf_fresh_hits;
            }
            if (promoted) {
                any_pf_promoted = true;
                if (handoff_trace.enabled()) {
                    const auto request = state.manager->lookup(experts[i]).request;
                    handoff_trace.emit("PF_PROBATION_PROMOTE", handoff_request(trace_context, request), experts[i], request.slot);
                }
            }
        } else if (!shared_decode &&
                   (window_mode || !pf_shared_routes_active || state.dec_overlaps_prefill)) {
            if (window_mode && (size_t) slots[i] < state.slot_pf_fresh.size() &&
                state.slot_pf_fresh[(size_t) slots[i]]) {
                state.slot_pf_fresh[(size_t) slots[i]] = 0;
                any_pf_fresh_used = true;
                ++layer_pf_fresh_hits;
                legacy_pf_used.fetch_add(1, std::memory_order_relaxed);
            }
            state.slot_age[(size_t) slots[i]] = state.touch_age();
            if (window_mode && state.unmanaged_evict_policy == llama_moe::slot_manager::evict_policy::lrfu) {
                state.unmanaged_lrfu.touch(experts[i], rank);
            }
        }
        // 诊断：这个专家来自预读区吗？预读区每步重填，所以它**用完就没了** ——
        // 下次再需要就得重读。理想情况应该把它升格到缓存区。
        if (window_mode && prefetch_slots > 0 &&
            slots[i] >= state.window_start + (state.window_width > 0
                        ? state.window_width - prefetch_slots : decode_window.load(std::memory_order_relaxed))) {
            lookahead.n_used_from_pf.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (window_mode && !managed) {
        state.protected_experts = state.scratch_requested;
        protected_layer = layer;
    }
    if (window_mode && env.dsp_slot_fastpath &&
        state.window_width >= n_expert &&
        !state.dsp_fastpath_ready.load(std::memory_order_relaxed)) {
        try_activate_dsp_fastpath_locked(state, layer);
    }
    if (window_mode) {
        ++step_telemetry.decode_layers;
        step_telemetry.unique += (uint32_t) n_unique;
        step_telemetry.misses += (uint32_t) pending.size();
        step_telemetry.pf_used += layer_pf_fresh_hits;
    }
    if (window_mode && state.stage2_slot_table) {
        // Check whether background lookahead actually assisted this layer's hits
        // (via joined in-flight loads, probation promotion, or freshly-prefetched
        // slot hits). Wasted background prefetches that dirtied the table without
        // serving any demand expert must NOT falsely block Stage-2 graduation.
        const bool lookahead_assisted =
            io_needed_count > 0 ||
            any_pf_promoted ||
            any_pf_fresh_used;
        sync_stage2_slot_table_locked(state);
        if (pending.empty() && !lookahead_assisted) {
            state.stage2_miss_streak = 0;
            ++state.stage2_hit_streak;
            if (env.dsp_slot_map_stage2_streak > 0 &&
                !state.stage2_hot.load(std::memory_order_relaxed) &&
                !state.stage2_want_hot.load(std::memory_order_relaxed) &&
                layer_stage2_window_meets_floor(state, /*check_backed=*/true) &&
                state.stage2_hit_streak >= env.dsp_slot_map_stage2_streak) {
                state.stage2_want_hot.store(true, std::memory_order_release);
                stage2_flip_pending.store(true, std::memory_order_release);
            }
        } else {
            state.stage2_hit_streak = 0;
            if (!state.stage2_hot.load(std::memory_order_relaxed) &&
                state.stage2_want_hot.load(std::memory_order_relaxed)) {
                state.stage2_want_hot.store(false, std::memory_order_release);
            }
            if (!pending.empty() && stage2_step_active.load(std::memory_order_acquire) &&
                (state.stage2_hot.load(std::memory_order_relaxed) || env.dsp_slot_map_stage2_streak == 0)) {
                stage2_dsp_misses.fetch_add(1, std::memory_order_relaxed);
                const bool hold_warm_stage2 =
                    env.dsp_slot_map_stage2_warm_promote &&
                    adaptive_lookahead.enabled() &&
                    eff_pf_depth == 0;
                if (env.dsp_slot_map_stage2_streak > 0 && !hold_warm_stage2) {
                    ++state.stage2_miss_streak;
                    if (state.stage2_miss_streak >= 2 &&
                        state.stage2_hot.load(std::memory_order_relaxed)) {
                        state.stage2_want_hot.store(false, std::memory_order_release);
                        stage2_flip_pending.store(true, std::memory_order_release);
                    }
                }
            }
        }
        if (stage2_step_active.load(std::memory_order_acquire) && state.stage2_hit_log) {
            const int32_t sentinel = -1;
            if (uint8_t * hptr = host_data(state.stage2_hit_log)) {
                std::memcpy(hptr, &sentinel, sizeof(sentinel));
            } else {
                ggml_backend_tensor_set(state.stage2_hit_log, &sentinel, 0, sizeof(sentinel));
            }
        }
    }
    if (window_mode) {
        process_lock.release();
    }
}

void llama_moe_slot_runtime::impl::process_accumulate_pending_runs(const layer_state & state) {
    // Count this layer's runs once, independently of the running batch total.
    const auto runs = accumulate_runs(state.scratch_pending, state.expert_to_pos, merge_max_experts());
    add_runs(cur.runs, runs);
    add_runs(g_runs, runs);
}

void llama_moe_slot_runtime::impl::process_publish_tail(
        int layer, layer_state & state, const ggml_tensor * lookahead_pred,
        int32_t n_rows, bool window_mode, bool prefill_pf_mode, bool need_ram_cache_warm,
        llama_moe::shared_slot_cache * shared_decode, safe_slot_ids_guard & safe_slots) {
    auto & experts = state.scratch_experts;
    auto & slots = state.scratch_slots;
    safe_slots.commit(slots);
    if (shared_decode) {
        shared_decode->advance(layer);
    }
    const int last_prefill_layer = last_moe_layer > first_moe_layer
        ? (last_moe_layer - 1) : last_moe_layer;
    if (prefill_pf_mode && layer + 1 <= last_prefill_layer) {
        if (lookahead_pred) {
            auto & pf_ids = state.scratch_pf_ids;
            read_i32_ids(lookahead_pred, pf_ids);
            auto & pf_freq = state.scratch_pf_freq;
            pf_freq.assign((size_t) n_expert, 0);
            std::vector<int32_t> pf_unique;
            pf_unique.reserve((size_t) n_expert);
            for (int32_t e : pf_ids) {
                if (e >= 0 && e < n_expert) {
                    if (pf_freq[(size_t) e] == 0) {
                        pf_unique.push_back(e);
                    }
                    pf_freq[(size_t) e]++;
                }
            }
            // For short prefill chunks (<128 tokens), Layer L DSP compute takes only ~5-8 ms
            // while speculative prefetch of 120+ experts stalls Layer L+1 on prefill_pf_drain
            // with ~28% false-positive UFS reads. Prefetch only the 32 hottest predicted
            // experts (overlapping DSP with >95% precision) and let Layer L+1 demand-load
            // exact remaining misses with zero wasted UFS bandwidth.
            if (n_rows < 128 && pf_unique.size() > 32) {
                std::partial_sort(pf_unique.begin(), pf_unique.begin() + 32, pf_unique.end(),
                    [&](int32_t a, int32_t b) {
                        if (pf_freq[(size_t) a] != pf_freq[(size_t) b]) {
                            return pf_freq[(size_t) a] > pf_freq[(size_t) b];
                        }
                        return a < b;
                    });
                pf_unique.resize(32);
            }
            if (!pf_unique.empty()) {
                prefill_pf_submit(layer + 1, std::move(pf_unique), std::vector<uint32_t>(pf_freq));
            }
        } else {
            const int pf_all_rows = prefill_prefetch_all_rows_effective();
            if (llama_moe_slot_runtime::should_prefill_prefetch_all(n_rows, pf_all_rows)) {
                std::vector<int32_t> pf_unique((size_t) n_expert);
                for (int32_t e = 0; e < n_expert; ++e) {
                    pf_unique[(size_t) e] = e;
                }
                auto prev_prio = (layer + 1 < (int) layers.size())
                    ? llama_moe::snapshot_prev_chunk_priority(
                          layers[(size_t) (layer + 1)].pf_prev_chunk_freq, n_expert)
                    : std::vector<uint32_t>{};
                prefill_pf_submit(layer + 1, std::move(pf_unique), std::move(prev_prio));
            }
        }
    }
    const bool warm_enabled = prefill_warm_enabled.load(std::memory_order_acquire);
    if (!window_mode && !pf_shared_routes_active && (!state.dec_overlaps_prefill || state.prefill_hybrid_reuse) &&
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
}

void llama_moe_slot_runtime::process(
        int layer,
        const ggml_tensor * expert_ids,
        ggml_tensor * slot_ids,
        const ggml_tensor * lookahead_pred) {
    process(layer, expert_ids, slot_ids, /*deferred=*/false, lookahead_pred);
}

void llama_moe_slot_runtime::process(
        int layer,
        const ggml_tensor * expert_ids,
        ggml_tensor * slot_ids,
        bool deferred,
        const ggml_tensor * lookahead_pred) {
    // PR: 解码进行中禁止窗口释放/恢复；ensure_unparked 已在下方的安全写之后调用。
    struct active_guard {
        std::atomic<int> & a;
        explicit active_guard(std::atomic<int> & v) : a(v) { a.fetch_add(1, std::memory_order_relaxed); }
        ~active_guard() { a.fetch_sub(1, std::memory_order_relaxed); }
    } guard_(pimpl->decode_active);
    if (!uses_layer(layer) ||
        !expert_ids ||
        !slot_ids ||
        expert_ids->type != GGML_TYPE_I32 ||
        slot_ids->type != GGML_TYPE_I32 ||
        expert_ids->ne[0] != slot_ids->ne[0] ||
        expert_ids->ne[1] != slot_ids->ne[1]) {
        throw std::runtime_error(format(
            "invalid MoE slot map tensors at layer %d type=%s/%s shape=%lldx%lld vs %lldx%lld",
            layer,
            ggml_type_name(expert_ids ? expert_ids->type : GGML_TYPE_COUNT),
            ggml_type_name(slot_ids ? slot_ids->type : GGML_TYPE_COUNT),
            expert_ids ? (long long) expert_ids->ne[0] : -1,
            expert_ids ? (long long) expert_ids->ne[1] : -1,
            slot_ids ? (long long) slot_ids->ne[0] : -1,
            slot_ids ? (long long) slot_ids->ne[1] : -1));
    }

    // Lazy exception-safety guard: mask slot_ids safely if process() exits
    // abnormally without committing valid slot_ids (our map_custom* C-ABI
    // trampolines catch exceptions before returning to pure-C ggml-cpu.c, so
    // downstream nodes must never read stale slot IDs before the step fails).
    llama_moe_slot_runtime::impl::safe_slot_ids_guard safe_slots{pimpl.get(), slot_ids, layer, /*partial_scatter=*/false};
    if (pimpl->has_step_error()) {
        pimpl->write_error_slot_ids(layer, slot_ids, /*partial_scatter=*/false);
        safe_slots.committed = true;
        return;
    }
    pimpl->abort_all_decode_split();
    pimpl->ensure_unparked();

    if (layer == pimpl->first_moe_layer) {
        pimpl->process_begin_round();
    }
    const moe_handoff_context trace_context = {0, pimpl->graph_epoch, layer, (int32_t) expert_ids->ne[1], "demand", 0,
        pimpl->decode_window > 0 && expert_ids->ne[1] <= pimpl->window_max_rows ? "window" : "bank"};
    moe_handoff_scope process_scope(pimpl->handoff_trace.enabled() ? &pimpl->handoff_trace : nullptr, trace_context);
    moe_handoff_span callback(pimpl->handoff_trace, "CALLBACK_BEGIN", "CALLBACK_DONE", trace_context);
    pimpl->lookahead.observe_demand(layer, pimpl->graph_epoch, (int) expert_ids->ne[1]);

    // This callback depends on the preceding layer output, so the previous
    // layer weights are no longer in use. Keep current weights protected from
    // late prefetch eviction until the next dependent callback is reached.
    if (pimpl->protected_layer >= 0) {
        pimpl->process_release_previous_protected(trace_context);
    }
    auto & state = pimpl->layers[layer];

    const int32_t n_rows = (int32_t) expert_ids->ne[1];
    struct direct_eval_thread_guard {
        bool active = false;
        const llama_moe_slot_runtime::impl * prev = nullptr;
        explicit direct_eval_thread_guard(const llama_moe_slot_runtime::impl * owner) {
            if (owner) {
                prev = llama_moe_slot_runtime::impl::set_direct_eval_thread(owner);
                active = true;
            }
        }
        ~direct_eval_thread_guard() {
            if (active) {
                llama_moe_slot_runtime::impl::set_direct_eval_thread(prev);
            }
        }
    } direct_eval_guard(pimpl->direct_buft ? pimpl.get() : nullptr);
    if (pimpl->direct_buft) pimpl->begin_direct_layer(state, n_rows, (int) expert_ids->ne[0]);
    const bool decode = n_rows == 1;
    // 窗口也覆盖投机验证这类**小批次**（批宽 = n_max+1）：它们与单 token decode 走
    // 同一条 mul_mv_id 路径、同一套每层 `.dec` 张量，跨轮复用同一批专家。
    // 大批次（prefill）不走 —— 它拿的是 prefill 共享视图，只能用 [0, prefill_cap) 那段。
    const bool phase_window = pimpl->decode_window > 0 && n_rows <= pimpl->window_max_rows;
    // **静默降级告警**：批宽超过 window_max_rows 时整个走 bank 路径。
    if (pimpl->chunk_paging && pimpl->decode_window > 0 && n_rows > pimpl->window_max_rows) {
        static std::atomic<bool> warned{false};   // 进程级，只报一次
        bool expected = false;
        if (warned.compare_exchange_strong(expected, true)) {
            moe_log("chunk-paging: WARNING batch width %d > window_max_rows %d; "
                    "chunk paging does NOT cover this batch (it falls back to the bank path, "
                    "so paging gives no capacity/benefit for it). If this is speculative "
                    "decoding, set LLAMA_MOE_WINDOW_MAX_ROWS=%d to enable paging for it.",
                    (int) n_rows, (int) pimpl->window_max_rows, (int) n_rows);
        }
    }
    bool window_mode = phase_window;
    // P2 实验：被整组释放的层没有自己的窗口，强制走 bank 路径。
    if (window_mode && state.slab_released && pimpl->slab_experiment_enabled()) {
        window_mode = false;
    }
    const bool managed = window_mode && state.manager != nullptr;
    if (!window_mode && n_rows > pimpl->window_max_rows) {
        pimpl->step_telemetry.prefill_rows = std::max(pimpl->step_telemetry.prefill_rows, n_rows);
    }
    const bool phase_reuse = pimpl->model.moe_phase_reuse();
    const int32_t eff_pf_depth = pimpl->effective_lookahead_depth();
    const bool lookahead_step = eff_pf_depth > 0 && n_rows <= lookahead_prefetch_max_rows() &&
                                (!phase_reuse || window_mode || pimpl->direct_prefetch);

    // **只在窗口模式下**需要在加锁之前等预读收工（避免与预读 worker 锁序反转）。
    if (lookahead_step && (window_mode || pimpl->direct_prefetch)) {
        std::vector<lookahead_expert_prefetch::hit> ignored;   // 窗口模式不返回 hit
        pimpl->lookahead.take(layer, ignored);
    }

    const int64_t t_enter_ns = now_ns();
    pimpl->prefill_warm_drain();
    const bool is_shared_decode = decode && pimpl->shared_decode_cache != nullptr;
    const bool prefill_pf_mode = !window_mode && !is_shared_decode &&
        n_rows > lookahead_prefetch_max_rows() && pimpl->prefill_pf_active();
    const bool prefill_split_mode = deferred && prefill_pf_mode &&
        !pimpl->pf_shared_routes_active && pimpl->prefill_split_active();
    const bool prefill_pf_chained = prefill_pf_mode && !prefill_split_mode && pimpl->n_expert <= 512;

    const bool prefill_tail_output_layer =
        phase_window && !pimpl->was_window.load(std::memory_order_acquire) &&
        layer == pimpl->last_moe_layer && pimpl->last_moe_layer > pimpl->first_moe_layer &&
        pimpl->cur_ubatch_tokens > pimpl->window_max_rows;

    pimpl->process_prepare_prefill_pf(layer, t_enter_ns, n_rows, window_mode, phase_window,
                                      prefill_pf_mode, prefill_split_mode, prefill_pf_chained);
    const bool need_ram_cache_warm = pimpl->process_prepare_layer_phase(
        layer, state, n_rows, phase_window, phase_reuse, window_mode, lookahead_step,
        prefill_tail_output_layer, trace_context);

    // Read expert_ids into layer-local reusable scratch buffer BEFORE locking state.mutex.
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

    pimpl->handoff_trace.emit("PROCESS_LOCK_WAIT", trace_context);
    if (pimpl->chunk_paging_pool_debug) {
        moe_log("POOLDBG process lock layer=%d thread=%zu", (int) layer,
                (unsigned long) std::hash<std::thread::id>{}(std::this_thread::get_id()));
    }
    std::unique_lock<std::mutex> lock(state.mutex);
    if (pimpl->chunk_paging_pool_debug) {
        moe_log("POOLDBG process locked layer=%d thread=%zu", (int) layer,
                (unsigned long) std::hash<std::thread::id>{}(std::this_thread::get_id()));
    }
    moe_handoff_lock_scope process_lock(pimpl->handoff_trace, lock, trace_context);

    if (phase_window && !pimpl->was_window) {
        if (prefill_tail_output_layer) {
            if (!(pimpl->pf_shared_routes_active && !state.dec_overlaps_prefill)) {
                pimpl->clear_layer_cache(state);
                state.clear_pf_exclusive_resident();
            }
        } else {
            pimpl->process_enter_window_phase(layer, state);
        }
    }
    // Single-token decode and speculative verification share a phase, even when
    // a released layer uses the bank. Publish it on every callback (except a
    // final-layer output slice inside a multi-token prefill ubatch).
    if (!prefill_tail_output_layer) {
        pimpl->was_window.store(phase_window, std::memory_order_release);
    }

    auto * shared_decode = decode ? pimpl->shared_decode_cache.get() : nullptr;
    if (shared_decode) {
        pimpl->shared_decode_active = true;
    } else if (pimpl->shared_bank && !window_mode) {
        pimpl->process_clear_shared_decode(state, n_rows);
    }
    if (window_mode && decode) {
        pimpl->process_record_window_miss(state);
    }

    const int32_t n_used = (int32_t) expert_ids->ne[0];
    // Always clear stale misses, but only initialize row tracking for speculative batches.
    state.spec_miss_count = 0;
    std::array<uint8_t, 512> row_storage;
    const bool track_spec_rows = window_mode && n_rows > 1 && n_rows <= 8 && n_used > 0;
    auto * exp_min_row = track_spec_rows ? &row_storage : nullptr;
    if (exp_min_row) {
        exp_min_row->fill(0xFF);
    }

    int32_t resident_at_lookup = 0;
    // Admission and telemetry reuse this count. Keep scratch_requested read-only after routing.
    const int n_unique = pimpl->process_build_demand_request(layer, state, window_mode, managed,
        shared_decode, n_used, exp_min_row, resident_at_lookup, trace_context);

    if (prefill_split_mode) {
        pimpl->process_prefill_split(layer, state, n_rows, n_unique, expert_ids, lookahead_pred,
            process_lock, callback, safe_slots, need_ram_cache_warm);
        return;
    }
    if (prefill_pf_chained) {
        pimpl->process_prefill_chained(layer, state, n_rows, n_unique, expert_ids, lookahead_pred,
            process_lock, callback, safe_slots, need_ram_cache_warm);
        return;
    }

    // ── live-union 准入：在任何槽位发布前判定。──
    if (pimpl->live_union_active && window_mode) {
        pimpl->process_live_union_admit(layer, state, n_rows, n_unique, process_lock);
    }

    if (managed) {
        state.manager->pin_selected(experts.data(), experts.size());
        pimpl->protected_layer = layer;
    }
    struct selected_cleanup {
        llama_moe_slot_runtime::impl & owner;
        llama_moe_slot_runtime::impl::layer_state & state;
        moe_handoff_lock_scope & lock;
        const std::vector<int32_t> & experts;
        moe_handoff_context context;
        bool active, success = false;
        ~selected_cleanup() {
            if (!active || success) return;
            lock.acquire();
            for (int32_t e : experts) {
                const auto & r = state.requests[(size_t) e];
                if (r.owner) owner.finish_managed(state, r.request, context, false, {});
            }
            state.manager->release_selected(); owner.protected_layer = -1;
        }
    } selected_guard{*pimpl, state, process_lock, experts, trace_context, managed};

    const bool do_recall = pimpl->lookahead.enabled && layer < (int) pimpl->pred_hist.size();
    if (eff_pf_depth > 0 && !lookahead_step) {
        pimpl->lookahead.reset();
    } else if (lookahead_step && !window_mode && !pimpl->direct_prefetch) {
        // Window and direct prefetch already consumed their results before locking.
        pimpl->process_take_lookahead_hits(layer, state);
    }
    const auto alloc_range = pimpl->process_compute_alloc_range(state, window_mode, lookahead_step);
    const int32_t alloc_lo = alloc_range.first;
    const int32_t alloc_hi = alloc_range.second;
    const bool do_keep = window_mode && eff_pf_depth > 0;
    const bool has_keep = pimpl->process_record_recall_and_prepare_keep_hints(
        layer, state, managed, do_recall, do_keep, requested);

    auto & pending = state.scratch_pending;
    pending.clear();
    const size_t pending_cap = (size_t) std::min(managed ? alloc_hi - alloc_lo : (int32_t) pimpl->n_slots, pimpl->n_expert);
    if (pending.capacity() < pending_cap) {
        pending.reserve(pending_cap);
    }
    struct unmanaged_pending_guard {
        llama_moe_slot_runtime::impl & owner;
        int layer;
        llama_moe_slot_runtime::impl::layer_state & state;
        bool active;
        bool window_mode;
        bool committed = false;
        ~unmanaged_pending_guard() {
            if (!active || committed) {
                return;
            }
            owner.rollback_unmanaged_pending_locked(layer, state, state.scratch_pending, window_mode);
            state.scratch_pending.clear();
        }
    } unmanaged_guard{*pimpl, layer, state, !managed, window_mode};

    bool paging_evicted = false;
    pimpl->process_build_pending(layer, state, window_mode, managed, prefill_pf_mode,
        deferred, shared_decode, n_used, alloc_lo, alloc_hi, has_keep, paging_evicted, trace_context);

    llama_moe_slot_runtime::impl::io_trace_payload needed_trace{trace_context, -1, 0};
    size_t io_needed_count = 0;
    if (managed && (pimpl->io_budget || pimpl->handoff_trace.enabled())) {
        io_needed_count = pimpl->process_prepare_install_budget(layer, state, trace_context, needed_trace);
    }
    pimpl->unique_sum.fetch_add(n_unique, std::memory_order_relaxed);

    impl::install_timing timing;
    try {
        timing = pimpl->process_install_demand(layer, state, managed, window_mode,
            process_lock, trace_context, needed_trace, io_needed_count);
        unmanaged_guard.committed = true;
    } catch (const llama_moe_prefill_allocation_failure & ex) {
        // Synchronous fills run inside a graph callback. Mirror the worker
        // failure path so no exception escapes through the CPU backend.
        pimpl->record_step_error(layer, ex.what());
        pimpl->write_error_slot_ids(layer, slot_ids, /*partial_scatter=*/false);
        safe_slots.committed = true;
        process_lock.complete();
        callback.complete();
        return;
    }
    if (pimpl->chunk_paging && window_mode) {
        pimpl->process_post_install_paging(layer, state, n_rows, alloc_lo, alloc_hi, managed, paging_evicted);
        if (pimpl->pager) {
            const int32_t pl = pimpl->chunk_paging_pl(layer);
            if (pl >= 0) pimpl->pager->note_layer_access(pl, n_unique, managed ? (n_unique - resident_at_lookup) : (int32_t) pending.size());
        }
    }
    pimpl->process_finish_window_layer(layer, state, window_mode, managed, exp_min_row, n_unique,
        n_rows, n_used, shared_decode != nullptr, eff_pf_depth, io_needed_count, trace_context, process_lock);
    if (!pending.empty()) {
        pimpl->process_accumulate_pending_runs(state);
    }

    if (lookahead_step && lookahead_pred) {
        pimpl->process_lookahead_predictions(layer, state, lookahead_pred, eff_pf_depth, n_rows, trace_context);
    }
    pimpl->process_record_and_log_layer(layer, state, expert_ids, n_unique, resident_at_lookup,
                                        window_mode, managed, timing);
    pimpl->process_publish_tail(layer, state, lookahead_pred, n_rows, window_mode,
        prefill_pf_mode, need_ram_cache_warm, shared_decode, safe_slots);

    selected_guard.success = true;
    process_lock.complete(); callback.complete();
}
