// MoE slot runtime: dynamic per-layer decode window resize and legacy K8
// reclaim, premap, release, and restore.

#include "llama-moe-slot-impl.h"

using namespace llama_moe_detail;

/// 每层每 slot 的窗口字节（用 prefill tensor 的 nbytes/ne[2] 估算），
/// 只用于「先分配还是先释放」的内存决策，不参与精确账本。
size_t llama_moe_slot_runtime::impl::layer_window_bytes_per_slot(size_t il) const {
    size_t total = 0;
    const auto & L = model.layers[il];
    const ggml_tensor * ts[4] = { L.ffn_gate_up_exps, L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps };
    for (const ggml_tensor * t : ts) {
        if (!t || t->ne[2] <= 0) {
            continue;
        }
        total += ggml_nbytes(t) / (size_t) t->ne[2];
    }
    return total;
}



/// P1b：resize 前预检 slot-manager 预算（persistent pins + 最坏选中 ≤ 新 cache）。
/// 避免「发布新窗口后才在 init_slot_managers 抛异常 → 整窗退 bank-only」的事务漏洞。
bool llama_moe_slot_runtime::impl::manager_budget_ok(const std::vector<char> & affected,
                       const std::vector<int32_t> & target, int32_t staged_prefetch,
                       std::string & why) const {
    why.clear();
    if (!slot_manager_enabled() || matmul_split > 0) {
        return true;
    }
    // W0 -> positive grow: OLD decode_window can be 0 while target widths are
    // valid, so the preflight must validate the target, not the old window.
    // Same capacity rule as the staging/init gates: unified live-union may use
    // the whole staged window (c+K), split/legacy only the cache region.
    auto usable_of = [&](int32_t w) {
        int32_t u = (live_union_active && prefetch_unified) ? w : std::max<int32_t>(0, w - staged_prefetch);
        if (chunk_paging && chunk_paging_base_chunks > 0 && chunk_slots > 0) {
            const int32_t backed = chunk_paging_base_chunks * chunk_slots;
            u = std::min(u, (live_union_active && prefetch_unified)
                    ? backed
                    : std::max<int32_t>(0, backed - staged_prefetch));
        }
        return u;
    };
    int32_t cache_min = 0;
    bool have_capacity = false;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled) {
            continue;
        }
        const int32_t w = affected[il] ? target[il] : (il < layer_width.size() ? layer_width[il] : 0);
        if (w <= 0) {
            continue;
        }
        // Match compute_window_max_rows_for(): permanent pins never evict and
        // must always be subtracted from usable row capacity.
        const int32_t pins = (int32_t) std::count(layers[il].pinned_experts.begin(),
                                                  layers[il].pinned_experts.end(), (uint8_t) 1);
        const int32_t usable = std::max<int32_t>(0, usable_of(w) - pins);
        if (!have_capacity || usable < cache_min) {
            cache_min = usable;
            have_capacity = true;
        }
    }
    if (!have_capacity) {
        cache_min = decode_window;
    }
    const int32_t rows_want = std::min(std::max(1, env.window_max_rows),
                                       llama_moe::kWindowMaxRowsGraphLimit);
    const int32_t n_used = (int32_t) model.hparams.n_expert_used;
    int32_t rows = rows_want;
    while (rows > 1 && cache_min < std::min(rows * n_used, n_expert)) {
        rows--;
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled) {
            continue;
        }
        // The new row limit is global: validate unchanged layers too, using
        // their current width (an unchanged pinned layer can become illegal
        // when another layer's grow lifts the global row limit).
        const int32_t w = affected[il] ? target[il] : (il < layer_width.size() ? layer_width[il] : 0);
        const int32_t persistent = (int32_t) std::count(
                layers[il].pinned_experts.begin(), layers[il].pinned_experts.end(), (uint8_t) 1);
        const int32_t worst_selected = std::min(n_expert - persistent, rows * n_used);
        const int32_t cache = usable_of(w);
        if (persistent + worst_selected > cache) {
            why = format("layer %zu: persistent %d + worst selected %d > cache %d",
                         il, persistent, worst_selected, cache);
            return false;
        }
    }
    return true;
}



/// Free the current decode arena and all runtime state that points into it.
/// The caller must guarantee that no decode is in flight.  This publishes a
/// valid bank-only configuration before returning; it never leaves dangling
/// model->.dec pointers.
/// Drop one layer's runtime state (manager/cache/bindings/dec pointers) without
/// touching other layers or other groups' arenas.  Caller must hold the safety
/// guarantee (drained lookahead, no decode in flight).
void llama_moe_slot_runtime::impl::drop_layer_state_locked(size_t il) {
    auto & st = layers[il];
    if (!st.enabled) {
        return;
    }
    std::lock_guard<std::mutex> lk(st.mutex);
    if (st.manager) {
        st.manager->release_selected();
        st.manager->reset_binding();
        st.manager.reset();
    }
    clear_layer_cache(st);
    st.clear_pf_exclusive_resident();
    st.dec_warmed_once.store(false, std::memory_order_release);
    st.dec_warmed_wide.store(false, std::memory_order_release);
    st.pf_prev_chunk_freq.clear();
    st.dec_bindings.clear();
    st.dec_pack_order.clear();
    st.dec_pack_ok = false;
    st.dec_tiled_fd.store(-1, std::memory_order_release);
    crc_verified.clear_layer((int32_t) (&st - layers.data()));
    st.dec_pack_base = 0;
    st.dec_pack_stride = 0;
    st.dec_pack_path.clear();
    st.window_start = 0;
    st.window_width = 0;
    st.slot_to_expert.assign(n_slots, kSlotFree);
    st.slot_age.assign(n_slots, 0);
    st.expert_to_slot.assign(n_expert, kSlotFree);
    st.protected_experts.assign(n_expert, 0);
    st.requests.clear();
    st.slab_released = false;
    // P1b：arena 换掉后，旧组里被重建层的 prewarm 落位记录必须移除；
    // 否则首次进入窗口时 publish_prewarm_placed() 只重挂整数映射、不重读字节，
    // 会把新 arena 的空槽当成预热点（静默读错权重）。
    if (!prewarm_placed.empty()) {
        prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
            [&](const prewarm_place & p) { return p.layer == (int) il; }), prewarm_placed.end());
        // prewarm_ready=false 可能表示「本轮的 placement 已被消费/清缓存」，
        // 删掉一层后不能把它重新置 true（否则下一次窗口会重挂被淘汰的旧 slot）。
        prewarm_ready = prewarm_ready && !prewarm_placed.empty();
    }
}



void llama_moe_slot_runtime::impl::clear_layer_dec_pointers(size_t il) {
    dec_bindings.clear_layer(il);
}



void llama_moe_slot_runtime::impl::drop_decode_window_locked(resize_phase_acc * prof) {
    int64_t t_phase = prof ? now_ns() : 0;
    // Always drain: lookahead and prefill workers may be touching dec_bindings
    // or the arena even when the managed slot-manager path is disabled.
    // Releasing the backing buffer before they stop is a use-after-free.
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    if (prof) {
        prof->drain_ns = now_ns() - t_phase;
        t_phase = now_ns();
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        drop_layer_state_locked(il);
        // The pool owns shared_chunks. Bank-only execution must not use
        // slot owners or reservations from the window being destroyed.
        auto & st = layers[il];
        st.shared_chunks.fill(nullptr);
        st.shared_reservation.fill(0);
        st.shared_binding_base = 0;
        st.placement_classes = nullptr;
        st.k8_missing = 0;
        st.k8_group_width = 0;
        st.cold_offers.clear();
        st.shared_shortages = 0;
        st.needs_spare = false;
        if (il < layer_generation.size()) {
            ++layer_generation[il];
        }
    }
    clear_dec_bindings();
    if (prof) {
        prof->drop_state_ns = now_ns() - t_phase;
        t_phase = now_ns();
    }
    const size_t freed_bytes = window_bytes;
    for (auto & a : fallback_active) a.reset();
    fallback_pool.clear();
    free_arenas();
    if (prof) {
        prof->free_ns = now_ns() - t_phase;
        prof->freed_bytes = freed_bytes;
        prof->ownership_group = ownership_group;
        prof->groups_total = n_arena_groups;
        prof->groups_rebuilt = n_arena_groups;
        prof->layers_rebuilt = (int32_t) layers.size();
    }
    if (freed_bytes) {
        moe_log("decode-cache: released decode arenas %.2f MiB", freed_bytes / 1024.0 / 1024.0);
    }
    decode_window = 0;
    prefetch_slots = 0;
    window_max_rows = 1;
    layer_width.assign(layers.size(), 0);
    // refresh_far/near in process() does not re-check window_mode and calls
    // arm_refreshed()->enqueue_fn; after the managers are gone that would
    // dereference a null st.manager.  Static W0 is rejected at init for the
    // same reason, so a dynamic shrink must disable refresh permanently
    // (a later grow keeps the simpler non-refresh prefetch path).
    if (lookahead.refresh) {
        lookahead.refresh = false;
        moe_log("decode-cache: prefetch-refresh disabled after window drop");
    }
    lookahead.window_mode = false;
    prewarm_ready = false;
    prewarm_placed.clear();
    // Predictions and deferred installs refer to the old arena/slots.
    // Workers are drained above and no decode is active, so it is safe to
    // drop them before the next resize publishes a new generation.
    {
        std::lock_guard<std::mutex> lk(pred_mtx);
        for (auto & v : predicted) v.clear();
        for (auto & v : pred_hint) v.clear();
        for (auto & v : pred_hist) v.clear();
    }
    for (auto & v : deferred) v.clear();
    ++window_generation;
}



int32_t llama_moe_slot_runtime::impl::collect_resize_rebuild_groups(
        std::vector<char> & affected, std::set<int32_t> & rebuild_groups) const {
    rebuild_groups.clear();
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!affected[il]) {
            continue;
        }
        const int32_t g = (il < layer_arena.size() && layer_arena[il] >= 0 && layer_arena[il] < n_arena_groups)
                              ? layer_arena[il]
                              : layer_to_group(il);
        if (g >= 0 && g < n_arena_groups) {
            rebuild_groups.insert(g);
        }
    }
    // arena 是组级替换：组内**所有** enabled 层都必须 drop/rebind，否则未改
    // 宽度的层的 dec_bindings 会指向已释放的旧 arena（UAF）。
    int32_t n_layers_rebuilt = 0;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled) {
            continue;
        }
        if (!affected[il]) {
            const int32_t g = (il < layer_arena.size() && layer_arena[il] >= 0 && layer_arena[il] < n_arena_groups)
                                  ? layer_arena[il]
                                  : layer_to_group(il);
            if (g >= 0 && rebuild_groups.count(g)) {
                affected[il] = 1;
            }
        }
        if (affected[il]) {
            ++n_layers_rebuilt;
        }
    }
    return n_layers_rebuilt;
}



/// Per-layer runtime resize.  `widths` is indexed by model layer and must
/// contain exactly model.layers.size() entries; disabled entries are
/// ignored.  All enabled entries must be positive, or all zero (bank-only).
bool llama_moe_slot_runtime::impl::resize_decode_window_layers(const std::vector<int32_t> & widths) {
    if (pool_enabled() && std::any_of(fallback_active.begin(), fallback_active.end(),
                                      [](const std::unique_ptr<moe_window_arena> & a) { return a != nullptr; })) {
        moe_log("decode-cache: resize rejected while slab fallback pool is active; restore first");
        return false;
    }
    if (!dynamic_window) {
        moe_log("decode-cache: resize rejected (LLAMA_MOE_DYNAMIC_WINDOW is off)");
        return false;
    }
    std::lock_guard<std::mutex> lk(resize_mutex);
    if (cur.n_layers > 0) {
        moe_log("decode-cache: resize rejected (decode state is active)");
        return false;
    }
    std::vector<uint8_t> enabled_layers(layers.size(), 0);
    for (size_t il = 0; il < layers.size(); ++il) {
        enabled_layers[il] = layers[il].enabled ? 1 : 0;
    }
    const int32_t n_used = (int32_t) model.hparams.n_expert_used;
    const auto plan = llama_moe::config::validate_layer_resize_widths(widths, enabled_layers, n_used, 1024);
    switch (plan.status) {
        case llama_moe::config::layer_resize_status::err_size_mismatch:
            moe_log("decode-cache: resize rejected (got %zu widths, expected %zu)",
                    widths.size(), layers.size());
            return false;
        case llama_moe::config::layer_resize_status::err_negative:
            moe_log("decode-cache: resize rejected (negative width %d at layer %zu)",
                    (int) plan.bad_width, plan.bad_layer);
            return false;
        case llama_moe::config::layer_resize_status::err_mixed_zero:
            moe_log("decode-cache: resize rejected (mixed zero/non-zero layer widths)");
            return false;
        case llama_moe::config::layer_resize_status::ok_bank_only: {
            if (decode_window == 0) {
                return true;
            }
            resize_phase_acc prof;
            const bool prof_on = moe_resize_profile();
            if (prof_on) {
                prof.begin_ns = now_ns();
                prof.from_w = decode_window;
            }
            moe_log("decode-cache: resize %d -> 0 (bank-only)", (int) decode_window);
            drop_decode_window_locked(prof_on ? &prof : nullptr);
            init_dsp_slot_tables();
            const int64_t t_pub = prof_on ? now_ns() : 0;
            moe_log("decode-cache: bank-only published (generation %llu)",
                    (unsigned long long) window_generation);
            if (prof_on) {
                prof.publish_ns = now_ns() - t_pub;
                prof.to_w = 0;
                prof.total_ns = now_ns() - prof.begin_ns;
                log_resize_profile("resize", "shrink-bank-only", prof);
            }
            return true;
        }
        case llama_moe::config::layer_resize_status::ok_positive:
            break;
    }

    const std::vector<int32_t> & want = plan.clamped;
    const int32_t max_w = plan.max_w;
    if (configured_prefetch <= 0) {
        configured_prefetch = model.moe_prefetch_slots();
    }
    const int32_t K = std::max(0, configured_prefetch);
    bool changed = (int32_t) decode_window != max_w || prefetch_slots != K;
    for (size_t il = 0; il < layers.size() && !changed; ++il) {
        if (layers[il].enabled && il < layer_width.size() && layer_width[il] != want[il] + K) {
            changed = true;
        }
    }
    if (!changed) {
        return true;
    }

    // ── P1b：按层组增量 resize ────────────────────────────────────────
    // 旧实现靠 drop_decode_window_locked() 里的 lookahead.drain() 保证没有
    // 预读 worker 还在写 arena；P1b 不再整窗 drop，必须在改动任何 arena 前
    // 自己 drain，否则可能在释放/重绑定时与在飞 I/O 竞争（UAF）。
    const int64_t t_drain = now_ns();
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    const int64_t drain_ns = now_ns() - t_drain;

    // target[il] = cache 宽度 + K；只重建受影响层所在的组，未受影响的组
    // 保留自己的 buffer/映射/slot 缓存。
    std::vector<int32_t> target(layers.size(), 0);
    std::vector<char> affected(layers.size(), 0);
    int32_t n_layers_rebuilt = 0;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled) {
            continue;
        }
        const int32_t t = want[il] + K;
        target[il] = t;
        const int32_t cur = (il < layer_width.size()) ? layer_width[il] : 0;
        if (cur != t || (il < layer_arena.size() && layer_arena[il] < 0)) {
            affected[il] = 1;
            ++n_layers_rebuilt;
        }
    }
    std::set<int32_t> rebuild_groups;
    n_layers_rebuilt = collect_resize_rebuild_groups(affected, rebuild_groups);
    if (n_layers_rebuilt == 0 && (int32_t) decode_window == max_w && prefetch_slots == K) {
        return true;
    }

    resize_phase_acc prof;
    const bool prof_on = moe_resize_profile();
    if (prof_on) {
        prof.begin_ns = now_ns() - drain_ns;
        prof.drain_ns = drain_ns;
        prof.from_w = decode_window;
        prof.ownership_group = ownership_group;
        prof.groups_total = n_arena_groups;
        prof.groups_rebuilt = (int32_t) rebuild_groups.size();
        prof.layers_rebuilt = n_layers_rebuilt;
    }
    moe_log("decode-cache: resize layers max %d -> %d (K=%d), ownership_group=%d, "
            "rebuild %d group(s)/%d layer(s), generation %llu",
            (int) decode_window, (int) max_w, (int) K, (int) ownership_group,
            (int) rebuild_groups.size(), (int) n_layers_rebuilt,
            (unsigned long long) (window_generation + 1));

    // 1) 先分配新组 arena：失败时旧窗口原样保留（P1b 的原子性要求）。
    std::vector<int32_t> new_widths(layers.size(), 0);
    for (size_t il = 0; il < layers.size(); ++il) {
        new_widths[il] = affected[il] ? target[il] : layer_width[il];
    }
    if (prof_on) {
        std::string mgr_why;
        if (!manager_budget_ok(affected, target, K, mgr_why)) {
            moe_log("decode-cache: resize rejected before allocation: %s; keeping old window",
                    mgr_why.c_str());
            prof.to_w = decode_window;
            prof.total_ns = now_ns() - prof.begin_ns;
            log_resize_profile("resize", "manager-rejected-keep-old", prof);
            return false;
        }
    } else {
        std::string mgr_why;
        if (!manager_budget_ok(affected, target, K, mgr_why)) {
            moe_log("decode-cache: resize rejected before allocation: %s; keeping old window",
                    mgr_why.c_str());
            return false;
        }
    }

    // 1) 决定「先分配后释放（局部、原子）」还是「先释放后分配（全窗/内存不足）」：
    //    - 全窗重建（ownership_group=层数，或重建覆盖所有组）沿用旧机制路径，
    //      否则会同时持有 2× 窗口（vivo 15GB 装不下，实测会被 LMKD 杀掉）；
    //    - 局部重建时，若估计新增字节 + 2 GiB 余量超过 MemAvailable，也先释放，
    //      并在 JSONL 里记 atomic=0，避免把非原子路径当原子证据。
    const bool full_rebuild = rebuild_groups.size() == (size_t) n_arena_groups;
    size_t new_est_bytes = 0;
    for (int32_t g : rebuild_groups) {
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (layers[il].enabled && new_widths[il] > 0) {
                new_est_bytes += layer_window_bytes_per_slot(il) * (size_t) new_widths[il];
            }
        }
    }
    new_est_bytes += new_est_bytes / 64; // ~2% 对齐/guard 余量
    const long avail_kb = moe_read_proc_value("/proc/meminfo", "MemAvailable");
    // 原子路径要**同时持有旧组 + 新组**，所需额外内存是整份 new_est（不是差值）。
    const double new_est_mb = (double) new_est_bytes / (1024.0 * 1024.0);
    const bool allow_atomic = !full_rebuild &&
            (avail_kb < 0 || new_est_mb + 2048.0 <= (double) (avail_kb / 1024));
    prof.atomic = allow_atomic ? 1 : 0;

    std::map<int32_t, std::unique_ptr<moe_window_arena>> new_arenas;
    size_t freed_bytes = 0;
    int64_t t_phase = prof_on ? now_ns() : 0;

    if (!allow_atomic) {
        // 先释放受影响组/层（旧窗口这一步就没了；失败则退回 bank-only）。
        for (int32_t g : rebuild_groups) {
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (!affected[il]) {
                    continue;
                }
                drop_layer_state_locked(il);
                clear_layer_dec_pointers(il);
            }
            if ((size_t) g < window_arenas.size() && window_arenas[(size_t) g]) {
                freed_bytes += window_arenas[(size_t) g]->bytes;
                window_arenas[(size_t) g].reset();
            }
        }
        window_bytes = 0;
        for (const auto & a : window_arenas) {
            if (a) {
                window_bytes += a->bytes;
            }
        }
        if (prof_on) {
            prof.free_ns = now_ns() - t_phase;
            prof.freed_bytes = freed_bytes;
            t_phase = now_ns();
        }
    }

    const int64_t t_alloc = prof_on ? now_ns() : 0;
    try {
        for (int32_t g : rebuild_groups) {
            bool any = false;
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (layers[il].enabled && new_widths[il] > 0) {
                    any = true;
                    break;
                }
            }
            if (!any) {
                new_arenas[g] = nullptr;
                continue;
            }
            new_arenas[g] = moe_window_arena::create(
                    model, env, new_widths, K, group_begin(g), group_end(g),
                    allow_atomic ? false : true, /*is_resize=*/true);
            if (!new_arenas[g]) {
                throw std::runtime_error("empty group arena");
            }
            fixedva_apply_group(*new_arenas[g], g, "resize");
        }
    } catch (const std::exception & e) {
        const auto recovery = llama_moe::config::classify_resize_failure_recovery(allow_atomic);
        moe_log("decode-cache: resize allocation failed: %s (%s)", e.what(),
                recovery == llama_moe::config::resize_failure_recovery::keep_old_window
                    ? "keeping old window" : "old window already released");
        if (prof_on) {
            prof.alloc_ns = now_ns() - t_alloc;
        }
        if (recovery == llama_moe::config::resize_failure_recovery::keep_old_window) {
            // 两阶段发布：create(publish=false) 没有改 model->.dec / runtime 状态，
            // 旧窗口的指针、映射、缓存全部原样保留。
            if (prof_on) {
                prof.to_w = decode_window;
                prof.total_ns = now_ns() - prof.begin_ns;
                log_resize_profile("resize", "alloc-failed-keep-old", prof);
            }
            return false;
        }
        const int64_t t_rb = prof_on ? now_ns() : 0;
        drop_decode_window_locked();
        if (prof_on) {
            prof.rollback_ns = now_ns() - t_rb;
            prof.to_w = 0;
            prof.total_ns = now_ns() - prof.begin_ns;
            log_resize_profile("resize", "alloc-failed-bank-only", prof);
        }
        return false;
    }
    if (prof_on) {
        prof.alloc_ns = now_ns() - t_alloc;
        for (const auto & kv : new_arenas) {
            if (kv.second) {
                prof.alloc_bytes += kv.second->bytes;
            }
        }
    }

    // 1.5) 局部事务：在释放旧组之前完成「新张量绑定」和「slot_manager 构造」，
    //      所有 staging 写入临时对象，失败时旧窗口的绑定与缓存原样不动。
    staged_layers staged;
    bool staged_ok = false;
    if (allow_atomic) {
        try {
            staged = stage_window_layers(new_arenas, new_widths, K, prof_on ? &prof : nullptr);
            staged_ok = true;
        } catch (const std::exception & e) {
            moe_log("decode-cache: staged resize failed: %s; keeping old window", e.what());
            if (prof_on) {
                prof.to_w = decode_window;
                prof.total_ns = now_ns() - prof.begin_ns;
                log_resize_profile("resize", "staged-failed-keep-old", prof);
            }
            return false;
        } catch (...) {
            moe_log("decode-cache: staged resize failed: staging exception (unknown); keeping old window");
            if (prof_on) {
                prof.to_w = decode_window;
                prof.total_ns = now_ns() - prof.begin_ns;
                log_resize_profile("resize", "staged-failed-keep-old", prof);
            }
            return false;
        }
    }

    // 2) 发布：统一把新 arena 视图发布到 context 持有的 dec_bindings，再释放旧组；
    //    未受影响的层/组完全不动。
    for (const auto & kv : new_arenas) {
        if (kv.second) {
            kv.second->publish_dec_bindings(dec_bindings);
        }
    }
    decode_window = max_w;
    prefetch_slots = K;
    int64_t t_pub = prof_on ? now_ns() : 0;
    if ((int32_t) window_arenas.size() < n_arena_groups) {
        window_arenas.resize((size_t) n_arena_groups);
    }
    for (int32_t g : rebuild_groups) {
        if (allow_atomic) {
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (!affected[il]) {
                    continue;
                }
                drop_layer_state_locked(il);
                auto it = staged.find(il);
                if (it != staged.end()) {
                    it->second.publish(layers[il]);
                }
            }
            if ((size_t) g < window_arenas.size() && window_arenas[(size_t) g]) {
                freed_bytes += window_arenas[(size_t) g]->bytes;
                window_arenas[(size_t) g].reset();
            }
        }
        window_arenas[(size_t) g] = std::move(new_arenas[g]);
    }
    if (allow_atomic && prof_on) {
        prof.free_ns = now_ns() - t_pub;
        prof.freed_bytes = freed_bytes;
    }
    if (prof_on) {
        t_phase = now_ns();
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled || !affected[il]) {
            continue;
        }
        layer_width[il] = target[il];
        layers[il].window_start = 0;
        layers[il].window_width = target[il];
        layers[il].slab_released = false;
        if (!staged_ok) {
            const size_t capacity = (size_t) std::max(n_slots, target[il]);
            layers[il].slot_to_expert.assign(capacity, kSlotFree);
            layers[il].slot_age.assign(capacity, 0);
        }
    }
    for (int32_t g = 0; g < n_arena_groups; ++g) {
        const bool have = (size_t) g < window_arenas.size() && window_arenas[(size_t) g] != nullptr;
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (!layers[il].enabled) {
                continue;
            }
            layer_arena[il] = (have && new_widths[il] > 0) ? g : -1;
        }
    }
    window_bytes = 0;
    for (const auto & a : window_arenas) {
        if (a) {
            window_bytes += a->bytes;
        }
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        if (layers[il].enabled && affected[il] && il < layer_generation.size()) {
            ++layer_generation[il];
        }
    }
    compute_window_max_rows();
    resolve_live_union_rows();   // resize/fallback 收缩+恢复后按当前物理容量重算
    ++window_generation;
    if (prof_on) {
        if (prof.free_ns < 0) {
            // 非原子路径没有单独的 free 窗口时（理论上不会到这里）才兜底。
            prof.free_ns = now_ns() - t_phase;
            prof.freed_bytes = freed_bytes;
        }
        t_phase = now_ns();
    }

    // 3) 只 bind/初始化受影响的层；未受影响的层保留原 binding/manager/cache。
    //    原子路径已在发布前完成绑定/manager（staged_ok），这里只处理非原子路径。
    if (staged_ok) {
        if (prof_on) {
            t_phase = now_ns();
        }
        lookahead.window_mode = prefetch_slots > 0;
    } else {
    std::string fail;
    if (!bind_decode_tensors(fail, &affected)) {
        moe_log("decode-cache: partial resize bind failed: %s; dropping to bank-only", fail.c_str());
        if (prof_on) {
            prof.bind_ns = now_ns() - t_phase;
        }
        const int64_t t_rb = prof_on ? now_ns() : 0;
        drop_decode_window_locked();
        init_dsp_slot_tables();
        if (prof_on) {
            prof.rollback_ns = now_ns() - t_rb;
            prof.to_w = 0;
            prof.total_ns = now_ns() - prof.begin_ns;
            log_resize_profile("resize", "bind-failed", prof);
        }
        return false;
    }
    if (prof_on) {
        prof.bind_ns = now_ns() - t_phase;
        t_phase = now_ns();
    }
    lookahead.window_mode = prefetch_slots > 0;
    try {
        init_slot_managers(&affected);
    } catch (const std::exception & e) {
        moe_log("decode-cache: partial resize manager init failed: %s; dropping to bank-only", e.what());
        if (prof_on) {
            prof.manager_ns = now_ns() - t_phase;
        }
        const int64_t t_rb = prof_on ? now_ns() : 0;
        drop_decode_window_locked();
        init_dsp_slot_tables();
        if (prof_on) {
            prof.rollback_ns = now_ns() - t_rb;
            prof.to_w = 0;
            prof.total_ns = now_ns() - prof.begin_ns;
            log_resize_profile("resize", "manager-failed", prof);
        }
        return false;
    }
    if (prof_on) {
        prof.manager_ns = now_ns() - t_phase;
        t_phase = now_ns();
    }
    }
    init_dsp_slot_tables();
    moe_log("decode-cache: window %d (K=%d, rows<=%d) published, %.2f MiB in %d arenas, "
            "rebuilt %d layer(s), generation %llu",
            (int) decode_window, (int) prefetch_slots, (int) window_max_rows,
            window_bytes / 1024.0 / 1024.0, (int) n_arena_groups, (int) n_layers_rebuilt,
            (unsigned long long) window_generation);
    if (prof_on) {
        prof.publish_ns = now_ns() - t_phase;
        prof.to_w = decode_window;
        prof.total_ns = now_ns() - prof.begin_ns;
        log_resize_profile("resize", "published", prof);
    }
    return true;
}



void llama_moe_slot_runtime::impl::recompute_window_bytes() {
    size_t mapped = 0;
    for (const auto & a : window_arenas) {
        if (a) {
            mapped += a->bytes;
        }
    }
    for (const auto & a : fallback_active) {
        if (a) {
            mapped += a->bytes;
        }
    }
    for (const auto & a : fallback_pool) {
        if (a) {
            mapped += a->bytes;
        }
    }
    if (chunk_paging) {
        // ROADMAP §4.3：window_bytes 是"配置全窗字节"（llama_moe_decode_window_bytes /
        // moe-window-resize / check-w80-pressure 依赖它）；paging 的当前映射量单列。
        // 半全局池的 chunk 在 init 就常驻映射，所以恒计入 mapped
        // （v1：free 只 unassign，不 unmap/free；trim 未实现）。
        chunk_paging_mapped_bytes = mapped + chunk_pool_bytes;
        window_bytes = chunk_paging_full_bytes;
        return;
    }
    window_bytes = mapped;
}



llama_moe_slot_runtime::impl::k8_sparse_bind_fn llama_moe_slot_runtime::impl::k8_sparse_bind(ggml_tensor * t) {
    auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? (k8_sparse_bind_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_bind_sparse") : nullptr;
}



void llama_moe_slot_runtime::impl::init_k8_reclaim() {
    if (!env.k8_reclaim) return;
    if (!dynamic_window ||
        decode_window <= 0 || ownership_group != 1 || !arena_group_ranges.empty() || !fixedva_layers.empty() ||
        matmul_split > 0 || slot_manager_enabled() || !prefetch_unified) {
        throw std::runtime_error("K8 reclaim requires dynamic per-layer ownership and legacy unified slots");
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!k8_split_layers[il]) continue;
        if (il >= window_arenas.size()) {
            throw std::runtime_error(format("K8 reclaim layer %zu out of arena range (arenas=%zu)",
                    il, window_arenas.size()));
        }
        auto & arena = window_arenas[il];
        auto & st = layers[il];
        if (arena) {
            for (const auto & part : arena->parts) {
                if (part_is_multi(part)) {
                    throw std::runtime_error(format("K8 reclaim layer %zu: part is split into multi-buffer leaves; "
                            "single-backing parts required", il));
                }
            }
        }
        if (k8_view_live(il) || !arena || arena->k8_entries.size() != 3 || st.dec_bindings.size() != 3) {
            throw std::runtime_error(format("K8 reclaim layer %zu requires three live split families", il));
        }
        const int32_t per = (int32_t) arena->k8_entries[0].view->ne[2];
        for (const auto & ke : arena->k8_entries) {
            if (ke.peers.size() != (size_t) k8_backings || !k8_sparse_bind(ke.view)) {
                throw std::runtime_error("K8 reclaim requires sparse Hexagon bindings on every family");
            }
        }
        std::vector<ggml_backend_buffer_t> backings((size_t) k8_backings);
        for (size_t g = 0; g < backings.size(); ++g) {
            auto * buf = arena->k8_entries[0].peers[g]->buffer;
            const auto procs = lookup_fixedva_procs(buf);
            if (!buf || !procs.ext_unmap || !procs.ext_prepare ||
                std::find(backings.begin(), backings.begin() + g, buf) != backings.begin() + g) {
                throw std::runtime_error("K8 reclaim requires eight independent DSP backings and explicit unmap");
            }
            backings[g] = buf;
            for (const auto & ke : arena->k8_entries) {
                if (ke.peers[g]->buffer != buf || ke.peers[g]->ne[2] != per) {
                    throw std::runtime_error("K8 reclaim requires one packed backing per group");
                }
            }
        }
        st.k8_group_width = per;
        st.k8_backings = k8_backings;
        k8_reclaim_layers.push_back(il);
        moe_log("K8-RECLAIM init layer=%zu logical=%d group_width=%d", il, st.window_width, per);
    }
    if (k8_reclaim_layers.empty()) {
        throw std::runtime_error("K8 reclaim requires a nonempty split layer selection");
    }
    // 预映射必须排在**全部校验之后**：校验失败时一个 buffer 都还没碰过，
    // 不会留下半映射。默认关闭时这里什么都不做。
    // 解析一次并缓存：restore 路径（B4）读这个成员，避免在压力路径里重复解析
    // env、也避免非法 env 在 restore 中途抛异常。
    premap_watch_enabled = env.k8_premap();
    if (premap_watch_enabled) {
        premap_k8_backings();
    }
}



/// 找到 backing 所属的 part（premap 记账用）。
/// 只按 **part 实例** 记账，不用 buffer 指针的全局集合（见 part::premap_backing）；
/// 这里按指针查找只在"该 backing 仍然存活、尚未被 release/restore 替换"时使用。
moe_window_arena::part * llama_moe_slot_runtime::impl::find_arena_part(ggml_backend_buffer_t buf) {
    if (!buf) return nullptr;
    for (auto & arena : window_arenas) {
        if (!arena) continue;
        for (auto & part : arena->parts) {
            if (part.buf == buf) return &part;
            // multi part 的 k8 peer 指向 leaf，不是 wrapper。
            if (part_is_multi(part)) {
                for (ggml_backend_buffer_t leaf : part_leaf_buffers(part)) {
                    if (leaf == buf) return &part;
                }
            }
        }
    }
    return nullptr;
}



/// 回滚 premap 已尝试的 backing（逆序）。
/// - `ext_unmap` 成功（或 host 本来就未映射）→ state=unmapped：清掉 premap 标记，
///   随后随 arena 正常 free 是安全的；
/// - `ext_unmap` 失败 → DSP unmap 结果不确定 → **保留** premap 标记，让构造 guard
///   的 `free_arenas()` 在 teardown 再尝试一次；仍失败则由
///   `extended_unmap_group(…, quarantine_premap=true)` 摘除（fail closed）。
/// 只回滚**尝试过**的 buffer；未尝试的 backing 仍是干净的未映射状态。
void llama_moe_slot_runtime::impl::k8_premap_rollback(const std::vector<k8_premap_entry> & tried) {
    k8_premap_log("K8-PREMAP rollback begin tried=%zu", tried.size());
    size_t unmapped = 0;
    size_t uncertain = 0;
    for (size_t i = tried.size(); i-- > 0;) {
        const auto & e = tried[i];
        const auto procs = lookup_fixedva_procs(e.buf);
        const bool ok = procs.ext_unmap && procs.ext_unmap(e.buf);
        if (ok) {
            ++unmapped;
            if (auto * p = find_arena_part(e.buf)) p->premap_backing = false;
            k8_premap_log("K8-PREMAP rollback layer=%zu group=%zu state=unmapped", e.layer, e.group);
            continue;
        }
        ++uncertain;
        // 不在这里摘除：teardown 会再试一次 unmap（成功即可安全回收），
        // 仍失败才摘除。避免"一次瞬时失败就把 16 MiB 终生 leak"。
        k8_premap_log("K8-PREMAP rollback layer=%zu group=%zu state=uncertain deferred=teardown",
                e.layer, e.group);
    }
    k8_premap_log("K8-PREMAP rollback done unmapped=%zu uncertain=%zu", unmapped, uncertain);
}



/// LLAMA_MOE_K8_PREMAP=1 的第二遍：host 注册 + DSP HAP map 全部提前到 init。
///
/// 复用 restore 路径验证过的 `procs.ext_prepare(buf)`（与 lazy 路径最终同一个
/// htp_mmap），不改 backend/IDL/skel，也不改 ext_prepare 本身。
/// 失败语义：先回滚已尝试的 backing，再抛异常让 `llama_init_from_model` 在
/// decode 之前干净失败；不静默降级、不做猜测重试。
/// 生命周期：成功的 backing 在各自 part 上留 `premap_backing` 标记，
/// 构造失败与正常析构都由 free_arenas() 的 fail-closed teardown 覆盖
/// （unmap 不确定 → 摘除不 free），见 extended_unmap_group()。
void llama_moe_slot_runtime::impl::premap_k8_backings() {
    // ext_prepare 在 backend session 上做同步 map RPC（in-band 返回 err），不进
    // dspqueue；它要求"此刻没有别人在同一 session 上提交/映射"。
    // 唯一调用点是构造函数里的 init_k8_reclaim()（首次 graph build/submit 之前）：
    // 此时 lookahead/IO worker 尚未启动、graph_epoch==0、dynamic claim 保证同一
    // model 只有一个 live context。
    // **N1 审查边界**：下面这行 if 只是 runtime 自己的计数器，**不是** backend/
    // dspqueue 的同步查询，也不构成"队列已证明空闲"的证据。真正的保证是
    //   (a) ctor 内、首次 submit 前；(b) `moe_claim_dynamic_context()`（per-model
    //   单 live context）；(c) 调用方是**单 CLI session**（一个 model、一个
    //   llama_context、无并发提交者）。
    // 多 context / 多 model / 多线程共享同一 HTP session 时 (a)(c) 不成立；那种
    // 场景必须先加 backend 级同步原语，不能靠这里的断言。
    // 断言保留为防御：未来把调用点挪出 ctor 会立刻失败，而不是在队列非空时映射。
    if (graph_epoch != 0 || n_decode_step != 0 || n_prefill_ubatch != 0 || cur.n_layers != 0) {
        throw std::runtime_error("K8 premap requires ctor-time single-session ownership (init only)");
    }
    const size_t per_layer = (size_t) k8_backings;
    size_t expected_maps = 0;
    uint64_t expected_bytes = 0;
    for (size_t il : k8_reclaim_layers) {
        auto & arena = *window_arenas[il];
        for (size_t g = 0; g < per_layer; ++g) {
            ggml_backend_buffer_t buf = arena.k8_entries[0].peers[g]->buffer;
            if (!buf) {
                throw std::runtime_error(format("K8 premap layer %zu group %zu has no backing", il, g));
            }
            expected_bytes += (uint64_t) ggml_backend_buffer_get_size(buf);
        }
        expected_maps += per_layer;
    }
    // 口径提醒：expected_bytes 是 runtime 的 buffer 账本（ggml_backend_buffer_get_size）；
    // 真正 host/DSP 映射的是 rpcmem 尺寸（含 2 MiB 对齐/guard），逐条见
    // `ggml-hex: extended_prepare fd=… bytes=…`。两者不必逐字节相等。
    // 不再打 `queue=quiescent`：那会把 runtime 计数器说成 backend 队列证据。
    // 这里只声明"计数器口径 + 已验证的 ownership 范围"，不声明 backend 同步。
    k8_premap_log("K8-PREMAP begin layers=%zu per_layer=%zu expected_maps=%zu expected_bytes=%llu "
            "sync=ctor_runtime_counters_only scope=single_cli_session",
            k8_reclaim_layers.size(), per_layer, expected_maps, (unsigned long long) expected_bytes);

    std::vector<k8_premap_entry> tried;
    tried.reserve(expected_maps);
    size_t maps = 0;
    uint64_t bytes = 0;
    bool first_prepare = true;
    for (size_t il : k8_reclaim_layers) {
        auto & arena = *window_arenas[il];
        for (size_t g = 0; g < per_layer; ++g) {
            ggml_backend_buffer_t buf = arena.k8_entries[0].peers[g]->buffer;
            const auto procs = lookup_fixedva_procs(buf);
            if (!procs.ext_prepare) {
                // 第一遍校验已要求该 proc 存在；走到这里说明 backend 代次错配。
                // 本 buffer 没有调用 ext_prepare，所以不需要回滚（仍是干净未映射），
                // 只回滚此前真正尝试过的那些。
                k8_premap_log("K8-PREMAP FAIL layer=%zu group=%zu maps=%zu bytes=%llu reason=no_ext_prepare",
                        il, g, maps, (unsigned long long) bytes);
                k8_premap_rollback(tried);
                throw std::runtime_error("K8 premap requires ggml_backend_extended_prepare_buffer");
            }
            const size_t size = ggml_backend_buffer_get_size(buf);
            // 标记在 ext_prepare 之前置位：一旦开始 prepare，该 backing 的
            // host 注册/DSP 映射状态就"不再确定"，teardown 必须按 premap 规则
            // fail closed；只有 rollback 确认 unmap 成功才清标记。
            auto * part = find_arena_part(buf);
            if (!part) {
                k8_premap_log("K8-PREMAP FAIL layer=%zu group=%zu maps=%zu bytes=%llu reason=no_arena_part",
                        il, g, maps, (unsigned long long) bytes);
                k8_premap_rollback(tried);
                throw std::runtime_error(format(
                        "K8 premap layer %zu group %zu backing has no owning arena part", il, g));
            }
            // premap 的 fail-closed 只支持单 backing：multi part 的 wrapper 是
            // 唯一 owner，teardown 无法只摘除失败的那一个 leaf。
            if (part_is_multi(*part)) {
                k8_premap_log("K8-PREMAP FAIL layer=%zu group=%zu maps=%zu bytes=%llu reason=multi_buffer_backing",
                        il, g, maps, (unsigned long long) bytes);
                k8_premap_rollback(tried);
                throw std::runtime_error(format(
                        "K8 premap layer %zu group %zu backing is split into multi-buffer leaves; "
                        "single backing required", il, g));
            }
            part->premap_backing = true;
            // B3 注入标记：在**第一个 startup ext_prepare 之前**打一次，且只在
            // LLAMA_MOE_TEST_FAIL_K8_MAP 与 backend 同 truthiness 置位时打。
            // 它声明的是"注入环境已武装"，**不**证明这次失败一定来自注入：
            //   - backend 可能在注入分支之前返回 false（!opt_dma64 / host 注册失败），
            //     此时机器上看不到 `extended_prepare` 行，runner 不得据此判 PASS；
            //   - env 未置位时永远不会打这行 → 真实 DSP 失败不会被标成注入。
            // 真正的判据仍是 backend 自己打印的 `extended_prepare … err=0x…`。
            if (first_prepare) {
                first_prepare = false;
                if (llama_moe::env::live_test_fail_k8_map() && !k8_premap_fault_marker_logged) {
                    k8_premap_fault_marker_logged = true;
                    k8_premap_log("K8-PREMAP fault_injection=first_map layer=0 group=0");
                }
            }
            const bool ok = procs.ext_prepare(buf);
            tried.push_back({il, g, buf});
            if (ok) {
                ++maps;
                bytes += (uint64_t) size;
            }
            k8_premap_log("K8-PREMAP layer=%zu group=%zu size=%zu result=%d maps=%zu bytes=%llu",
                    il, g, size, (int) ok, maps, (unsigned long long) bytes);
            if (!ok) {
                // ext_prepare 自己已在紧邻行打印 fd/size/DSP 返回码 err=0x…。
                k8_premap_log("K8-PREMAP FAIL layer=%zu group=%zu maps=%zu bytes=%llu reason=ext_prepare",
                        il, g, maps, (unsigned long long) bytes);
                k8_premap_rollback(tried);
                throw std::runtime_error(format(
                        "K8 premap failed at layer=%zu group=%zu after maps=%zu bytes=%llu",
                        il, g, maps, (unsigned long long) bytes));
            }
        }
    }
    k8_premap_log("K8-PREMAP done maps=%zu bytes=%llu", maps, (unsigned long long) bytes);
}



// The owner has synchronized HTP and drained the writers before calling
// this. All fallible binding changes precede publication to the slot table.
bool llama_moe_slot_runtime::impl::k8_change_peers(moe_window_arena & arena, size_t g,
                            const std::array<ggml_tensor *, 3> & replacement) {
    // Fixed-capacity storage: this runs under memory pressure, so the bind
    // and rollback paths must not allocate (a throw after an earlier family
    // was rebound would leave the arena pointing at a staging backing that
    // the caller then frees).
    static constexpr size_t kMaxBackings = 8;   // moe_k8_backings() range is [2,8]
    auto bind = [&](size_t n, ggml_tensor * t) {
        auto & ke = arena.k8_entries[n];
        const size_t k = ke.peers.size();
        GGML_ASSERT(k <= kMaxBackings);
        std::array<ggml_tensor *, kMaxBackings> peers{};
        std::copy_n(ke.peers.begin(), k, peers.begin());
        peers[g] = t;
        return k8_sparse_bind(ke.view)(ke.view, peers.data(), (int32_t) k);
    };
    for (size_t n = 0; n < replacement.size(); ++n) {
        if (!bind(n, replacement[n])) {
            while (n > 0) {
                --n;
                GGML_ASSERT(bind(n, arena.k8_entries[n].peers[g]));
            }
            return false;
        }
    }
    for (size_t n = 0; n < replacement.size(); ++n) arena.k8_entries[n].peers[g] = replacement[n];
    return true;
}



llama_moe_slot_runtime::impl::k8_retained_snapshot llama_moe_slot_runtime::impl::k8_snapshot(const layer_state & st, const moe_window_arena & arena, size_t skip) const {
    k8_retained_snapshot out;
    if (!env.verify_slab_release) return out;
    for (const auto & ke : arena.k8_entries) {
        auto buft = ggml_backend_buffer_get_type(ke.view->buffer);
        const size_t stride = moe_packed_slot_bytes(buft, ke.view, ke.compact_q3k);
        GGML_ASSERT(stride);
        for (size_t g = 0; g < ke.peers.size(); ++g) {
            if (g == skip || !ke.peers[g]) continue;
            const int per = st.k8_group_width;
            for (int s = 0; s < per; ++s) {
                if (st.slot_to_expert[g * per + s] < 0) continue;
                const auto * data = (const uint8_t *) ke.peers[g]->data + (size_t) s * stride;
                for (size_t b = 0; b < stride; ++b) {
                    out.digest ^= data[b];
                    out.digest *= 1099511628211ull;
                }
                out.bytes += stride;
            }
        }
    }
    return out;
}



void llama_moe_slot_runtime::impl::k8_check_retained(const layer_state & st, const moe_window_arena & arena, size_t skip,
                       k8_retained_snapshot before, const char * action) const {
    if (!before.bytes) return;
    const auto after = k8_snapshot(st, arena, skip);
    const bool equal = before.bytes == after.bytes && before.digest == after.digest;
    moe_log("K8-RETAIN action=%s group=%zu bytes=%zu equal=%d", action, skip, before.bytes, (int) equal);
    GGML_ASSERT(equal);
}



llama_moe_slot_runtime::impl::k8_victim llama_moe_slot_runtime::impl::k8_pick_victim(const layer_state & st) const {
    const int per = st.k8_group_width;
    int live = 0;
    for (int g = 0; g < k8_backings; ++g) live += st.window_slot_backed(g * per);
    const int pins = (int) std::count(st.pinned_experts.begin(), st.pinned_experts.end(), (uint8_t) 1);
    const int pf_reserve = (live_union_active && prefetch_unified) ? 0 : prefetch_slots;
    const int floor = pf_reserve + pins + std::min(n_expert - pins,
            window_max_rows * (int) model.hparams.n_expert_used);
    if ((live - 1) * per < floor) return {};
    int victim = -1;
    uint64_t coldest = UINT64_MAX;
    // P1：跳过**所有** base chunk（rows>1 时不止 chunk 0），它们永不回收。
    const int g_lo = pager ? pager->base_chunks() : 1;
    for (int g = k8_backings - 1; g >= g_lo; --g) {
        if (!st.window_slot_backed(g * per)) continue;
        bool busy = false;
        uint64_t newest = 0;
        for (int s = g * per; s < (g + 1) * per; ++s) {
            const int e = st.slot_to_expert[(size_t) s];
            busy |= e == kSlotPending || (e >= 0 && st.pinned_experts[(size_t) e]);
            if (e >= 0) newest = std::max(newest, st.slot_age[(size_t) s]);
        }
        if (!busy && newest < coldest) { victim = g; coldest = newest; }
    }
    return { victim, live, coldest == 0 ? UINT64_MAX : st.age - std::min(st.age, coldest) };
}



size_t llama_moe_slot_runtime::impl::k8_release_one() {
    const bool timing = env.timing;
    const int64_t t_begin = timing ? now_ns() / 1000 : 0;
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    const int64_t t_drain = timing ? now_ns() / 1000 : 0;
    size_t il = 0;
    k8_victim best;
    for (size_t layer : k8_reclaim_layers) {
        auto & st = layers[layer];
        std::lock_guard<std::mutex> lock(st.mutex);
        const auto candidate = k8_pick_victim(st);
        if (candidate.group >= 0 && (best.group < 0 || candidate.stale > best.stale ||
                (candidate.stale == best.stale && candidate.live > best.live))) {
            best = candidate;
            il = layer;
        }
    }
    if (best.group < 0) return 0;
    const int64_t t_pick = timing ? now_ns() / 1000 : 0;
    auto & st = layers[il];
    auto & arena = *window_arenas[il];
    std::lock_guard<std::mutex> lock(st.mutex);
    const int per = st.k8_group_width;
    const int victim = best.group;
    const size_t g = (size_t) victim;
    std::array<ggml_tensor *, 3> old;
    for (size_t i = 0; i < old.size(); ++i) old[i] = arena.k8_entries[i].peers[g];
    auto p = std::find_if(arena.parts.begin(), arena.parts.end(), [&](const moe_window_arena::part & part) {
        return part.buf == old[0]->buffer;
    });
    GGML_ASSERT(p != arena.parts.end());
    const auto retained = k8_snapshot(st, arena, g);
    const int64_t t_snap = timing ? now_ns() / 1000 : 0;
    if (!k8_change_peers(arena, g, {})) return 0;
    const int64_t t_peers = timing ? now_ns() / 1000 : 0;
    if (!lookup_fixedva_procs(p->buf).ext_unmap(p->buf)) {
        GGML_ASSERT(k8_change_peers(arena, g, old));
        return 0;
    }
    const int64_t t_unmap = timing ? now_ns() / 1000 : 0;
    const bool stage2_floor_before = layer_stage2_window_meets_floor(st, /*check_backed=*/true);
    st.k8_missing |= (uint8_t) (1u << g);
    invalidate_dsp_stage1_preserve_stage2_layer(st, stage2_floor_before);
    int evicted = 0;
    for (int s = victim * per; s < (victim + 1) * per; ++s) {
        const int e = st.slot_to_expert[(size_t) s];
        if (e >= 0) {
            st.expert_to_slot[(size_t) e] = kSlotFree;
            st.protected_experts[(size_t) e] = 0;
            ++evicted;
        }
        clear_legacy_pf_fresh(st, s, e >= 0);
        st.slot_to_expert[(size_t) s] = kSlotFree;
        st.slot_age[(size_t) s] = 0;
    }
    mark_stage2_table_dirty(st);
    if (stage2_step_active.load(std::memory_order_acquire) && st.stage2_slot_table) {
        sync_stage2_slot_table_locked(st);
    }
    prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(), [&](const prewarm_place & v) {
        return v.layer == (int32_t) il && v.slot / per == victim;
    }), prewarm_placed.end());
    const size_t bytes = ggml_backend_buffer_get_size(p->buf);
    ggml_backend_buffer_free(p->buf);
    ggml_free(p->ctx);
    *p = {};   // 值初始化同时清掉 part::premap_backing（新 backing 不是 premap 实例）
    const int64_t t_free = timing ? now_ns() / 1000 : 0;
    arena.bytes -= bytes;
    recompute_window_bytes();
    k8_check_retained(st, arena, g, retained, "release");
    const int64_t t_retain = timing ? now_ns() / 1000 : 0;
    if (timing) {
        moe_log("K8-TIME release layer=%zu group=%d bytes=%zu total_ms=%lld drain_ms=%lld "
                "pick_ms=%lld snap_ms=%lld peers_ms=%lld unmap_ms=%lld free_ms=%lld retain_ms=%lld",
                il, victim, bytes, (long long) ((t_retain - t_begin) / 1000),
                (long long) ((t_drain - t_begin) / 1000), (long long) ((t_pick - t_drain) / 1000),
                (long long) ((t_snap - t_pick) / 1000), (long long) ((t_peers - t_snap) / 1000),
                (long long) ((t_unmap - t_peers) / 1000), (long long) ((t_free - t_unmap) / 1000),
                (long long) ((t_retain - t_free) / 1000));
    }
    moe_log("K8-RECLAIM release layer=%zu group=%d bytes=%zu evicted=%d live=%d epoch=%llu",
            il, victim, bytes, evicted, best.live - 1, (unsigned long long) window_generation);
    return bytes;
}



size_t llama_moe_slot_runtime::impl::k8_restore_one() {
    if (k8_restore_quarantined) return 0;
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    for (size_t i = 0; i < k8_reclaim_layers.size(); ++i) {
        const size_t index = (k8_restore_cursor + i) % k8_reclaim_layers.size();
        const size_t il = k8_reclaim_layers[index];
        if (!layers[il].k8_missing) continue;
        const size_t bytes = k8_restore_layer(il);
        k8_restore_cursor = (index + 1) % k8_reclaim_layers.size();
        return bytes;
    }
    return 0;
}



size_t llama_moe_slot_runtime::impl::k8_restore_layer(size_t il) {
    const bool timing = env.timing;
    const int64_t t_begin = timing ? now_ns() : 0;
    auto & st = layers[il];
    auto & arena = *window_arenas[il];
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.k8_missing) return 0;
    size_t g = 1;
    while (!(st.k8_missing & (1u << g))) ++g;
    auto p = std::find_if(arena.parts.begin(), arena.parts.end(), [](const moe_window_arena::part & part) {
        return !part.ctx && !part.buf;
    });
    GGML_ASSERT(p != arena.parts.end());
    try {
        if (llama_moe::env::live_test_fail_arena(/*is_resize=*/true)) return 0;
        moe_window_arena staging;
        staging.parts.resize(1);
        auto & part = staging.parts[0];
        part.buft = ggml_backend_buffer_get_type(arena.k8_entries[0].view->buffer);
        ggml_init_params params = { 3 * ggml_tensor_overhead(), nullptr, true };
        part.ctx = ggml_init(params);
        if (!part.ctx) return 0;
        std::array<ggml_tensor *, 3> peers;
        for (size_t i = 0; i < peers.size(); ++i) {
            const ggml_tensor * src = arena.k8_entries[i].view;
            peers[i] = ggml_new_tensor_3d(part.ctx, src->type, src->ne[0], src->ne[1], src->ne[2]);
            ggml_set_name(peers[i], src->name);
            if (!moe_mark_compact_if_needed(part.buft, peers[i], arena.k8_entries[i].compact_q3k)) {
                moe_unmark_compact_all(part.buft, part.tensors);
                return 0;
            }
            part.tensors.push_back(peers[i]);
            part.bytes += ggml_nbytes(peers[i]);
        }
        part.buf = ggml_backend_alloc_ctx_tensors_from_buft(part.ctx, part.buft);
        if (!part.buf) {
            moe_unmark_compact_all(part.buft, part.tensors);
            return 0;
        }
        // K8 的 fail-closed 只支持单 backing；restore 若被 MBUF 拆成
        // multi buffer，直接放弃这次 restore 并 free 掉 staging wrapper，
        // 不把它发布进 arena（保持单 backing 不变量）。
        if (part_is_multi(part)) {
            moe_log("K8-RECLAIM restore layer=%zu group=%zu refused: split into multi-buffer leaves", il, g);
            ggml_backend_buffer_free(part.buf);
            part.buf = nullptr;
            return 0;
        }
        ggml_backend_buffer_set_usage(part.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const size_t bytes = ggml_backend_buffer_get_size(part.buf);
        const int64_t t_alloc = timing ? now_ns() : 0;
        const auto retained = k8_snapshot(st, arena, g);
        if (!k8_change_peers(arena, g, peers)) return 0;
        const int64_t t_peers = timing ? now_ns() : 0;
        const auto procs = lookup_fixedva_procs(part.buf);
        const bool prep_ok = procs.ext_prepare(part.buf);
        const int64_t t_prep = timing ? now_ns() : 0;
        if (!prep_ok) {
            GGML_ASSERT(k8_change_peers(arena, g, {}));
            if (!procs.ext_unmap(part.buf)) {
                // The RPC result is ambiguous: do not free a potentially
                // mapped buffer or keep allocating more failed candidates.
                // 本 part 是 staging 局部对象（不在 window_arenas 里），置空即
                // 进程级泄漏；teardown 不会碰它，所以这里不需要 premap 标记。
                k8_restore_quarantined = true;
                part.buf = nullptr;
                moe_log("K8-RECLAIM quarantine layer=%zu group=%zu after failed map cleanup", il, g);
            }
            k8_check_retained(st, arena, g, retained, "restore-rollback");
            moe_log("K8-RECLAIM restore rollback layer=%zu group=%zu bytes=%zu", il, g, bytes);
            return 0;
        }
        // B4：ext_prepare 成功的 restore backing 与 premap backing **同一条**
        // per-instance fail-closed 规则：标记随 move 进入 arena part，teardown
        // unmap 不确定时摘除而不 free。只在 premap=1 时置位；premap=0 时保持
        // V2 之前的行为（默认路径零变化）。
        // 失败分支仍走上面的既有逻辑（确认 unmap 后由 staging 析构 free；不确定则
        // part.buf=nullptr 泄漏），本标记不改变那里的语义。
        part.premap_backing = premap_watch_enabled;
        *p = std::move(part);
        part.buf = nullptr;
        part.ctx = nullptr;
        arena.bytes += bytes;
        st.k8_missing &= (uint8_t) ~(1u << g);
        recompute_window_bytes();
        k8_check_retained(st, arena, g, retained, "restore");
        if (timing) {
            moe_log("K8-TIME restore layer=%zu group=%zu bytes=%zu total_us=%lld alloc_us=%lld peers_us=%lld prep_us=%lld retain_us=%lld",
                    il, g, bytes, (long long) ((now_ns() - t_begin) / 1000),
                    (long long) ((t_alloc - t_begin) / 1000),
                    (long long) ((t_peers - t_alloc) / 1000),
                    (long long) ((t_prep - t_peers) / 1000),
                    (long long) ((now_ns() - t_prep) / 1000));
        }
        moe_log("K8-RECLAIM restore layer=%zu group=%zu bytes=%zu epoch=%llu",
                il, g, bytes, (unsigned long long) window_generation);
        return bytes;
    } catch (const std::exception & e) {
        moe_log("K8-RECLAIM restore failed: %s", e.what());
        return 0;
    }
}



/// Uniform convenience wrapper.
bool llama_moe_slot_runtime::impl::resize_decode_window(int32_t new_width) {
    std::vector<int32_t> widths(layers.size(), new_width);
    return resize_decode_window_layers(widths);
}

