// MoE slot runtime: core lifecycle (ctor/dtor), decode window resolution,
// stats/logging, public API forwarding, map_custom callbacks, and process().

#include "llama-moe-slot-impl.h"
#include "llama-moe-prefill-io.h"
#include "llama-moe-lookahead-momentum.h"

using namespace llama_moe_detail;


llama_moe_slot_runtime::impl::impl(const llama_model & model) :
    predicted(model.layers.size()),
    pred_hint(model.layers.size()),
    miss_per_layer(model.layers.size(), 0),
    deferred(model.layers.size()),
    model(model),
    n_expert((int32_t) model.hparams.n_expert),
    n_slots(model.moe_slot_bank_size()),
    layers(model.layers.size()),
    userdata(model.layers.size()),
    userdata_deferred(model.layers.size()),
    handoff_trace(env),
    dec_bindings(model.layers.size()) {
    moe_set_io_demand_priority(env.io_demand_priority);
    io_pool.configure(env);
    warm_pool.configure(env);
    ram_hit_pool.configure(env);
    decode_split_driver.configure(env);
    crc_verified.init((int32_t) layers.size(), n_expert);
    if (env.o_direct_auto_warn) {
        fprintf(stderr, "[moe-ssd] O_DIRECT: \"auto\" 已删除（实测输给全开），按 1 处理\n");
    }
    k8_backings = env.k8_backings();
    shrunk_pf_cap = env.shrunk_pf_cap;
    spec_demote_enabled = env.spec_demote;
    dynamic_window = model.moe_dynamic_window();
    if (dynamic_window && !model.moe_claim_dynamic_context()) {
        throw std::runtime_error("dynamic MoE window supports only one live context per model");
    }
    // If the constructor throws after the arena has published model->.dec
    // pointers, ~impl() does not run (the object was never constructed) and
    // member destruction would free the arena first, leaving dangling
    // pointers in the model.  This guard clears them during unwinding.
    struct construction_guard {
        impl * self;
        bool active = true;
        ~construction_guard() {
            if (active && self->dynamic_window) {
                self->adaptive_lookahead.demand_gate().close();
                self->lookahead.stop();
                self->clear_dec_bindings();
                self->free_arenas();
                self->model.moe_release_dynamic_context();
            }
        }
        void dismiss() { active = false; }
    } guard{this};
    // llama_moe_slot_runtime is only instantiated for non-MTP contexts (see llama-context.cpp).
    // Skip trailing nextn_predict_layers (MTP blocks) so we do not allocate unused decode windows
    // or DSP mappings for layers never executed by the main decoder graph.
    const size_t n_active_moe_layers =
        (model.hparams.nextn_predict_layers > 0 && model.hparams.nextn_predict_layers < model.layers.size())
            ? model.layers.size() - model.hparams.nextn_predict_layers
            : model.layers.size();
    for (size_t il = 0; il < n_active_moe_layers; ++il) {
        auto & state = layers[il];
        const auto & layer = model.layers[il];

        const int32_t pf_bind_slots = model.moe_prefill_bank_slots();
        bind(state, layer.ffn_gate_up_exps, pf_bind_slots);
        bind(state, layer.ffn_gate_exps,    pf_bind_slots);
        bind(state, layer.ffn_up_exps,      pf_bind_slots);
        bind(state, layer.ffn_down_exps,    pf_bind_slots);

        if (state.bindings.empty()) {
            continue;
        }
        if (!layer.ffn_down_exps ||
            (!layer.ffn_gate_up_exps && (!layer.ffn_gate_exps || !layer.ffn_up_exps))) {
            throw std::runtime_error(format("incomplete MoE slot bindings for layer %zu", il));
        }

        state.enabled = true;
        if (first_moe_layer < 0) first_moe_layer = (int) il;
        moe_log("MOE-LAYER il=%zu enabled=%d width=%d first=%d", il, (int) layers[(size_t) il].enabled,
                (int) (il < layer_width.size() ? layer_width[(size_t) il] : 0), first_moe_layer);
        finalize_pack(state);
        state.tiled = get_tiled_span(state.bindings, state.pack_order, state.pack_path);
        if (state.tiled.stride) {
            state.pack_bytes = state.tiled.stride;
        }
        state.slot_to_expert.assign(n_slots, kSlotFree);
        state.expert_to_slot.assign(n_expert, kSlotFree);
        state.expert_to_pos.resize((size_t) n_expert);
        for (int32_t expert = 0; expert < n_expert; ++expert) {
            state.expert_to_pos[(size_t) expert] = expert;
        }
        if (const std::vector<int32_t> * order = model.moe_experts_order(state.bindings[0].entry->layer)) {
            if (order->size() != (size_t) n_expert) {
                throw std::runtime_error(format(
                    "MoE expert order for layer %d has %zu entries, expected %d",
                    state.bindings[0].entry->layer, order->size(), n_expert));
            }
            state.expert_to_pos = *order;
        }
        state.protected_experts.assign(n_expert, 0);
        state.pinned_experts.assign(n_expert, 0);
        state.slot_age.assign(n_slots, 0);
        // window_start 不在这里算 —— decode_window 要到 resolve_decode_window()
        // 才确定，此处还是 0。在那边统一赋值，否则所有层会共用窗口起点 [0, W)，
        // 层间互相覆盖（曾经的实际 bug）。
        userdata[il] = { nullptr, (int) il, false };
        userdata_deferred[il] = { nullptr, (int) il, true };
        n_enabled++;
        last_moe_layer = (int) il;
        if (state.pack_ok) {
            n_pack_ok++;
        }
        for (const auto & b : state.bindings) {
            if (b.tensor && b.tensor->view_src) {
                shared_bank = true;
                break;
            }
        }
    }
    size_t stride0 = 0;
    if (last_moe_layer >= 0) {
        stride0 = layers[(size_t) last_moe_layer].pack_bytes;
        for (const auto & layer : layers) {
            if (layer.enabled && layer.pack_bytes > 0) {
                stride0 = layer.pack_bytes;
                break;
            }
        }
    }
    // Experts loading preadv's the packed expert span straight into its slot, which requires both a
    // packed layout and CPU-addressable slot tensors. Do not guess either, and do not silently fall
    // back to an upload path: private Metal buffers (non-unified memory) expose tensor->data as a
    // virtual address that is not writable from the CPU.
    for (const auto & layer : layers) {
        if (layer.enabled && !layer.pack_ok) {
            throw std::runtime_error(
                "MoE experts layer is not packed; preadv loading requires gate/up/down contiguous per expert");
        }
        for (const auto & b : layer.bindings) {
            if (!b.tensor->buffer || !ggml_backend_buffer_is_host_addressable(b.tensor->buffer)) {
                throw std::runtime_error(format(
                    "MoE slot tensor '%s' is not CPU-addressable; preadv loading requires host-visible slots",
                    ggml_get_name(b.tensor)));
            }
        }
    }

    moe_log("init pack=%s pack_layers=%d/%d bank=%d shared=%s experts=%d io_threads=%d stride0=%zu preadv=on park_window=%s",
        n_pack_ok == n_enabled && n_enabled > 0 ? "on" : (n_pack_ok > 0 ? "partial" : "off"),
        n_pack_ok, n_enabled, (int) n_slots, shared_bank ? "on" : "off",
        (int) n_expert, env.io_threads, stride0,
        env.park_window ? "on" : "off");
    if (const std::string cfg_summary = env.format_summary(); !cfg_summary.empty()) {
        LLAMA_LOG_INFO("[moe-cfg] %s\n", cfg_summary.c_str());
    }

    // recall(k) 的预测历史：按层存「谁在哪层提交的预测」，到该层执行时逐条结算。
    // 在 init() 里定容，避免塞进 ctor 的初始化列表（那边字段顺序很挤，加一项会触发 -Wreorder-ctor）。
    pred_hist.assign(layers.size(), {});
    pred_hist_len.assign(layers.size(), 0);

    if (env.o_direct_mode != 0) {
        std::string probe_path;
        for (const auto & st : layers) {
            if (!st.enabled) continue;
            probe_path = !st.dec_pack_path.empty() ? st.dec_pack_path : st.pack_path;
            if (!probe_path.empty()) break;
        }
        if (!probe_path.empty() && probe_o_direct(probe_path)) {
            g_o_direct_ok.store(true, std::memory_order_relaxed);
        }
    }

    // 预读必须先 init：resolve_decode_window() 要用 lookahead.enabled/depth 算
    // prefetch_slots（缓存+预读的分区宽度）。这里曾经把 init 放在 resolve 之后，
    // 导致 lookahead 还没就绪时读到 depth=0 -> prefetch_slots=0 -> 窗口
    // 只分配缓存区、预读永远写不进去（usedpf=0，decode 慢约 18%）。
    lookahead.init((int32_t) n_slots, n_expert, last_moe_layer, env,
        [this](int layer, int expert, int slot, bool to_window, llama_moe::slot_manager::ticket request) {
            if (!adaptive_lookahead.demand_gate().wait_if_demand_active()) {
                return lookahead_expert_prefetch::read_result::skipped;
            }
            if (direct_prefetch) return prefetch_direct_expert(layer, expert);
            if (to_window && layers[(size_t) layer].manager) return install_managed_prefetch(layer, expert, request);
            if (to_window) {
                return install_prefetch_into_window(layer, expert);
            }
            read_expert_directv(layers[(size_t) layer], expert, slot);
            return lookahead_expert_prefetch::read_result::published;
        }, handoff_trace.enabled() ? &handoff_trace : nullptr);
    lookahead.read_batch_fn = [this](const std::vector<lookahead_expert_prefetch::task> & batch) {
        if (!adaptive_lookahead.demand_gate().wait_if_demand_active()) {
            return std::vector<lookahead_expert_prefetch::read_result>(
                batch.size(), lookahead_expert_prefetch::read_result::skipped);
        }
        return install_prefetch_batch(batch);
    };
    lookahead_configured_read_n = lookahead.read_n;
    configure_adaptive_lookahead(lookahead.enabled ? lookahead.depth : 0);
    adaptive_lookahead.set_pack_bytes(stride0);
    if (lookahead.enabled) {
        moe_log("adaptive-lookahead: enabled=%d configured=%d effective=%d window=%d min_residency=%d%% stage2_warm_promote=%d pack_kib=%zu uncached_cap=%d/%d",
                (int) adaptive_lookahead.enabled(),
                (int) adaptive_lookahead.configured_depth(),
                (int) effective_lookahead_depth(),
                (int) env.lookahead_adaptive_window,
                (int) env.lookahead_adaptive_min_residency,
                (int) env.dsp_slot_map_stage2_warm_promote,
                (size_t) (stride0 / 1024u),
                (int) adaptive_lookahead.effective_uncached_cap(true, effective_lookahead_depth()),
                (int) adaptive_lookahead.effective_uncached_cap(false, effective_lookahead_depth()));
    }
    resolve_decode_window();
    if (decode_window > 0 && n_expert > 0) {
        const double init_res_pct =
            100.0 * (double) std::min<int32_t>(decode_window + prefetch_slots, n_expert) / (double) n_expert;
        adaptive_lookahead.set_pack_profile(stride0, init_res_pct);
        if (lookahead.enabled) {
            moe_log("adaptive-lookahead: profile pack_kib=%zu init_res=%.1f%% uncached_cap=%d/%d",
                    (size_t) (stride0 / 1024u), init_res_pct,
                    (int) adaptive_lookahead.effective_uncached_cap(true, effective_lookahead_depth()),
                    (int) adaptive_lookahead.effective_uncached_cap(false, effective_lookahead_depth()));
        }
    }
    k8_split_layers = env.k8_split_layers(layers.size());
    fixedva_layers = env.fixedva_layers();
    if (!fixedva_layers.empty()) {
        moe_log("fixedva: B fixed-VA enabled for %zu layer(s); ownership_group forced to 1",
                fixedva_layers.size());
    }
    ownership_group = resolve_ownership_group();
    n_arena_groups = (int32_t) ((model.layers.size() + (size_t) ownership_group - 1) / (size_t) ownership_group);
    layer_arena.assign(model.layers.size(), -1);
    layer_generation.assign(model.layers.size(), 0);
    fallback_active.clear(); fallback_active.resize(model.layers.size());
    fallback_pool.clear();
    window_arenas.clear();
    window_arenas.resize((size_t) n_arena_groups);
    {
        matmul_split = env.matmul_split;
        if (matmul_split > 0) {
            moe_log("matmul-split: 末尾 %d 个位置的缺失专家延后读取（读与算重叠）",
                    (int) matmul_split);
        }
    }

    if (env.baseless_pool) {
        init_global_slot_pool();
    }
    init_shared_decode();

    chunk_paging_init_config();
    // Keep the shared bank as the startup path on memory-constrained devices.
    // Decide before creating any per-layer arena or binding decode tensors.
    if (chunk_paging && default_global && shared_bank && !(model.moe_prefill_bank_slots() < n_slots)) {
        const int64_t available_kib = pressure_read_avail_kb();
        size_t base_bytes = 0;
        for (const int32_t il : chunk_paging_layers) {
            const int32_t slots = layer_width[il] / k8_backings * chunk_paging_base_chunks;
            base_bytes += layer_window_bytes_per_slot(il) * slots;
        }
        const int64_t reserve_kib = std::max<int64_t>(chunk_paging_grow_floor_kb,
                (int64_t) env.chunk_grow_high_mb() * 1024);
        if (available_kib < reserve_kib + (int64_t) ((base_bytes + 1023) / 1024)) {
            suspended_base_bytes = base_bytes;
            suspended_layer_width = layer_width;
            suspended_decode_window = decode_window;
            suspended_prefetch = prefetch_slots;
            suspended_rows = window_max_rows;
            configured_prefetch = prefetch_slots;
            chunk_paging = false;
            live_union_active = false;
            decode_window = 0;
            prefetch_slots = 0;
            window_max_rows = 1;
            lookahead.drain();
            lookahead.enabled = false;
            lookahead.window_mode = false;
            moe_log("decode-cache: shared bank selected at startup, MemAvailable=%lld KiB",
                    (long long) available_kib);
        }
    }
    // decode 窗口那一套绑定要等 resolve_decode_window() —— 它依赖 shared_bank
    // 和 last_moe_layer，两者都在上面的层循环里才确定。
    if (decode_window > 0) {
        if (dynamic_window) {
            try {
                build_arenas();
                if (!chunk_paging_auto_byte_gate()) {
                    // The probe above built the base-only paging layout. Its
                    // real get_size values leave no growth chunk under the
                    // byte/map budget, so keep the ordinary full per-layer
                    // window instead of letting init_chunk_paging() throw.
                    // free_arenas() is the same teardown path used when an
                    // arena build fails; rebuild before binding dec tensors.
                    chunk_paging = false;
                    live_union_active = false;
                    default_global = false;
                    chunk_paging_global_pool = false;
                    chunk_pool_share_slots = false;
                    global_spare_target = 0;
                    advance_spare = false;
                    audit_spare = false;
                    clear_chunk_paging_state();
                    compute_window_max_rows();
                    clear_dec_bindings();
                    free_arenas();
                    build_arenas();
                    moe_log("chunk-paging: auto byte gate failed; rebuilt the per-layer window");
                }
                configured_prefetch = prefetch_slots;
                moe_log("decode-cache: dynamic arenas %.2f MiB (width=%d K=%d, ownership_group=%d, groups=%d)",
                        window_bytes / 1024.0 / 1024.0, (int) decode_window, (int) prefetch_slots,
                        (int) ownership_group, (int) n_arena_groups);
            } catch (const std::exception & e) {
                moe_log("decode-cache: dynamic arena allocation failed: %s", e.what());
                // 分页依赖 per-layer arena + dec 绑定；arena 没了就不能继续
                // 静默退回共享 bank —— 那样 chunk_paging 仍为真、
                // chunk_paging_layers 非空，而 window_arenas 已被 free_arenas()
                // 清空，init_chunk_paging() 会先下标访问空 vector 再越界。
                // 显式 paging 是用户要求：明确报错；自动选择的 paging 是默认
                // 便利路径：同步关掉 paging，让 pager/pool/压力控制器都不初始化，
                // 继续走共享 bank。
                clear_dec_bindings();
                free_arenas();
                decode_window = 0;
                prefetch_slots = 0;
                lookahead.window_mode = false;
                disable_chunk_paging_after_window_loss(
                    std::string("dynamic arena construction failed: ") + e.what(), "arena failure");
            }
        }
        std::string fail;
        if (decode_window > 0 && !bind_decode_tensors(fail)) {
            // 绑不上就退回共享 bank（那是正确路径），但必须**大声**报出来 ——
            // 静默回退会让人以为窗口生效了，测出来的数是假的。
            moe_log("decode-cache: 绑定失败，回退到共享 bank（窗口关闭）。原因: %s",
                    fail.c_str());
            for (auto & st : layers) {
                st.dec_bindings.clear();
                st.dec_pack_order.clear();
                st.dec_pack_ok = false;
            }
            clear_dec_bindings();
            free_arenas();
            decode_window = 0;
            prefetch_slots = 0;
            lookahead.window_mode = false;
            // 与上面的 arena 构建失败同一处理：分页依赖每层 arena + dec 绑定，
            // 绑定失败后 window_arenas 已被释放、窗口已关。显式 paging 明确报错，
            // 自动选择的 paging 同步关闭（否则 init_chunk_paging() 会在空
            // window_arenas 上取下标）。
            disable_chunk_paging_after_window_loss(
                "decode tensor binding failed: " + fail, "binding failure");
        } else if (decode_window > 0) {
            const bool ref_pack_ok = first_moe_layer >= 0 && (size_t) first_moe_layer < layers.size() &&
                layers[(size_t) first_moe_layer].dec_pack_ok;
            moe_log("decode-cache: %d 层绑定 decode 张量（每层 %d = cache %d + prefetch %d slot，pack %s）",
                    (int) std::count_if(layers.begin(), layers.end(),
                        [](const layer_state & st) { return !st.dec_bindings.empty(); }),
                    (int) (decode_window + prefetch_slots), (int) decode_window,
                    (int) prefetch_slots, ref_pack_ok ? "ok" : "off");
        }
    }
    // chunk 分页：arena 与 dec binding 都已就绪，只保留 base chunk 的显式映射，
    // 然后建 pager。失败直接抛（init 明确拒绝，不静默降级）。
    init_chunk_paging();
    init_chunk_pool();
    init_k8_reclaim();
    sweep_init();
    prewarm_init();
    // Recompute window_max_rows after permanent pins are loaded so pinned layers
    // never advertise more rows than their remaining unpinned capacity can hold.
    compute_window_max_rows();
    // 必须在 prewarm_init() 之后：pins 会影响「最坏并集还装不装得下」。
    resolve_live_union_rows();
    try { init_slot_managers(); init_io_admission(); init_h1_front(); init_prefetch_refresh(); }
    catch (...) { adaptive_lookahead.demand_gate().close(); lookahead.stop(); if (io_budget) io_budget->close(); throw; }
    // Default H1_FRONT policy for early-layer L1 coverage:
    // When LLAMA_MOE_PREFETCH_H1_FRONT is unset (not explicitly disabled by the
    // user), horizon >= 2, active window lookahead, and L1 is partial-resident
    // (W < n_expert), enable L0 -> L1 front-layer prefetch automatically.
    // This covers L1 even under refresh=1 (where L1 otherwise has no L(-1) far stage).
    if (!h1_front && env.prefetch_h1_front_raw.empty() &&
        managers_active() && matmul_split == 0 && !io_budget &&
        lookahead.enabled && lookahead.window_mode && lookahead.read_n > 0 &&
        env.lookahead_horizon >= 2 && first_moe_layer >= 0 &&
        first_moe_layer + 1 <= last_moe_layer &&
        layers[(size_t) (first_moe_layer + 1)].enabled &&
        layers[(size_t) (first_moe_layer + 1)].window_width < n_expert &&
        (int64_t) layers[(size_t) (first_moe_layer + 1)].window_width * 100 <= (int64_t) n_expert * 60) {
        h1_front = true;
        moe_log("h1-front: auto-enabled=1 first_moe_layer=%d target_l1=%d w=%d/%d refresh=%d",
                first_moe_layer, first_moe_layer + 1,
                (int) layers[(size_t) (first_moe_layer + 1)].window_width,
                (int) n_expert, (int) lookahead.refresh);
    }
    init_shared_pf_routes();
    init_dsp_slot_tables();
    try_preload_full_resident_identity();
    {
        int n_ds_active = 0;
        int n_ds_enabled = 0;
        size_t sample_exp_bytes = 0;
        const int probe_rows = std::max(1, (int) window_max_rows);
        for (int il = 0; il < (int) layers.size(); ++il) {
            if (!layers[(size_t) il].enabled) continue;
            ++n_ds_enabled;
            if (sample_exp_bytes == 0) sample_exp_bytes = layer_expert_bytes(layers[(size_t) il]);
            if (decode_split_layer_enabled(il, probe_rows)) ++n_ds_active;
        }
        moe_log("decode-split: mode=%s active_layers=%d/%d W=%d min_rows=%d expert_bytes=%.2fMiB",
                llama_moe::decode_split::mode_name(env.decode_split_overlap),
                n_ds_active, n_ds_enabled, (int) decode_window,
                env.decode_split_overlap == llama_moe::decode_split::mode::auto_mode
                    ? (int) llama_moe::decode_split::kAutoMinRows : 1,
                (double) sample_exp_bytes / (1024.0 * 1024.0));
    }
    if (!env.slab_profile.empty()) {
        if (env.slab_profile == "memory") fallback_width_profile = 16;
        else if (env.slab_profile == "balanced") fallback_width_profile = 24;
        else if (env.slab_profile == "throughput") fallback_width_profile = 32;
    }
    prefill_bank_bytes = model.moe_prefill_bank_bytes();
    {
        if (env.slab_pool_prelow_mb >= 0) pool_prelow_mb = env.slab_pool_prelow_mb;
        if (env.slab_restore_step_mb >= 0) restore_step_mb = env.slab_restore_step_mb;
        if (env.slab_restore_gap_ms >= 0) restore_gap_ms = env.slab_restore_gap_ms;
        if (env.slab_restore_delay_ms >= 0) restore_delay_ms = env.slab_restore_delay_ms;
        if (env.slab_pool_trim_mb >= 0) pool_trim_mb = env.slab_pool_trim_mb;
        const int want = env.slab_pool_prealloc;
        int budget_mb = 0;
        if (env.slab_pool_budget_mb_raw.empty() && fallback_width_profile > 0) {
            // profile 预设：目标 8 层深度（小窗口 ≈ 完整窗口/40 * W/full）。
            const int64_t full = decode_window + prefetch_slots;
            const int64_t est = (int64_t) (window_bytes >> 20) * fallback_width_profile /
                    std::max<int64_t>(1, (int64_t) layers.size() * full) * 8;
            budget_mb = (int) std::min<int64_t>(512, std::max<int64_t>(96, est));
        } else if (!env.slab_pool_budget_mb_raw.empty()) {
            if (env.slab_pool_budget_mb_raw == "auto") {
                // 默认预算：完整窗口的 4%，clamp 到 [96, 512] MiB。
                budget_mb = (int) std::min<int64_t>(512, std::max<int64_t>(96,
                        (int64_t) (window_bytes >> 20) * 4 / 100));
            } else {
                budget_mb = std::atoi(env.slab_pool_budget_mb_raw.c_str());
            }
        }
        // PREALLOC selects the initial depth. BUDGET bounds later growth in
        // actual backend bytes, even if layer packs have different strides.
        if (budget_mb > 0) {
            pool_budget_bytes = (size_t) budget_mb << 20;
        }
        if (want > 0 || pool_budget_bytes > 0) {
            grow_pool_to(want > 0 ? want : 64);
        }
        pool_target_depth = (pool_budget_bytes > 0 && want > 0) ? 64 : (int32_t) fallback_pool.size();
        pool_base_depth = (int32_t) fallback_pool.size();
    }
    if (moe_resize_profile()) {
        resize_phase_acc prof;
        prof.begin_ns = now_ns();
        prof.from_w = decode_window;
        prof.to_w   = decode_window;
        prof.alloc_bytes = window_bytes;
        prof.ownership_group = ownership_group;
        prof.groups_total = n_arena_groups;
        prof.groups_rebuilt = n_arena_groups;
        prof.layers_rebuilt = (int32_t) std::count_if(layers.begin(), layers.end(),
                [](const layer_state & st) { return st.enabled; });
        // 初始化不是一次 resize：阶段计时字段保持 -1，只有字节账本有意义。
        prof.total_ns = -1;
        log_resize_profile("init", dynamic_window ? "init-dynamic" : "init-static", prof);
    }
    if (env.test_busy) {
        decode_active.fetch_add(1, std::memory_order_relaxed);
        moe_log("decode-cache: LLAMA_MOE_TEST_BUSY forced decode_active=1 (release/restore will be rejected)");
    }
    guard.dismiss();
}



/// 决定 decode 缓存的窗口宽度，并把结果打出来。
///
/// 为什么 prefill 用不了窗口：实测 prefill 一层要用 105~215 个专家（`unique/l`），
/// 而窗口只有 bank/40 个 slot，根本装不下。所以 prefill 必须保持「整块 bank + 逐层清空」，
/// decode 才切窗口 —— 两者是天然分离的阶段，在 `process()` 里按 `n_tokens == 1` 切换。
void llama_moe_slot_runtime::impl::resolve_decode_window() {
    if (!env.decode_window_set) {
        moe_log("decode-cache: off（设 LLAMA_MOE_DECODE_WINDOW 开启，留空=按 bank 自动取最大）");
        return;
    }
    if (!shared_bank) {
        moe_log("decode-cache: off（仅共享 bank 模式支持按层窗口）");
        return;
    }
    // 窗口宽度以**模型侧**为唯一来源（`moe_decode_window()`）。
    // 模型加载时按它建了张量布局，运行时若自己另算一遍就会对不上 ——
    // 而且旧的上限（bank / 层数）属于共享张量方案，现在不再成立：
    // 每层有自己的张量，c 只受 RAM 和 ne[2] <= 1024 约束。
    const int32_t want = model.moe_decode_window();
    if (want < 1) {
        moe_log("decode-cache: off（模型侧未开启窗口）");
        return;
    }
    decode_window = want;
    // 预读暂存区大小 = 预读深度（K）。没开预读就是 0，等于退回「只有缓存区」。
    prefetch_slots = lookahead.enabled ? std::max(0, (int32_t) lookahead.depth) : 0;
    if (lookahead.enabled && dynamic_window && decode_window <= 48) {
        const bool explicit_geom_or_depth =
            env.lookahead_depth_present || !env.chunk_slots_raw.empty() || !env.k8_backings_raw.empty();
        const int32_t scaled_pf = llama_moe::config::scale_low_w_prefetch_slots(
            decode_window, prefetch_slots, explicit_geom_or_depth);
        if (scaled_pf < prefetch_slots) {
            moe_log("decode-cache: low-W=%d scaled default prefetch_slots %d -> %d",
                    (int) decode_window, (int) prefetch_slots, (int) scaled_pf);
            prefetch_slots = scaled_pf;
            lookahead.set_depth(scaled_pf);
            if (lookahead.read_n > scaled_pf) {
                lookahead.read_n = scaled_pf;
                lookahead_configured_read_n = lookahead.read_n;
            }
            configure_adaptive_lookahead(lookahead.enabled ? lookahead.depth : 0);
        }
    }
    if (dynamic_window) {
        configured_prefetch = prefetch_slots;
    }
    {
        prefetch_unified = env.prefetch_unified;
        moe_log("decode-cache: %s（窗口 %d slot，K=%d）",
                prefetch_unified ? "预读与缓存共用一个 LRU 窗口" : "预读/缓存分区",
                (int) (decode_window + prefetch_slots), (int) prefetch_slots);
    }

    // 各层窗口起点**不再是 il*c** —— 现在每层有自己的 decode 张量
    // （base 上的 view），它的 slot 空间就是 [0, 宽度)，所以起点恒为 0。
    // 这一点让运行时更简单：层间天然不冲突。
    //
    // **宽度按层**：模型侧已按 LLAMA_MOE_LAYER_WINDOWS 建好布局（base 容量是
    // 各层宽度之和），这里必须用**同一份**数据，否则张量对不上。
    {
        const std::vector<int32_t> per_layer_c = model.moe_layer_windows();
        layer_width.assign(layers.size(), 0);
        int32_t max_c = 0;
        size_t moe_idx = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!layers[il].enabled) {
                layers[il].window_start = 0;
                layers[il].window_width = 0;
                layer_width[il] = 0;
                continue;
            }
            const int32_t c_il = moe_idx < per_layer_c.size() ? per_layer_c[moe_idx] : decode_window;
            ++moe_idx;
            max_c = std::max(max_c, c_il);
            const int32_t w = c_il + prefetch_slots;
            layers[il].window_start = 0;
            layers[il].window_width = w;
            // Runtime metadata must cover both the prefill bank and the
            // complete per-layer cache/prefetch window.
            const size_t capacity = (size_t) std::max(n_slots, w);
            layers[il].slot_to_expert.resize(capacity, kSlotFree);
            layers[il].slot_age.resize(capacity, 0);
            layer_width[il] = w;
        }
        // 打印一下分布，确认按层生效
        std::string dist;
        for (size_t il = 0; il < layer_width.size() && il < 6; ++il) {
            dist += format("%zu:%d ", il, (int) layer_width[il]);
        }
        moe_log("decode-cache: 按层宽度 %s（前几层 %s）",
                (env.layer_windows_present ? "on" : "off（均匀）"), dist.c_str());
        // Keep the public/runtime "window width" equal to the maximum cache
        // width, not the env default, when LLAMA_MOE_LAYER_WINDOWS is used.
        if (max_c > 0) {
            decode_window = max_c;
        }
        moe_log("decode-cache: effective max window %d slot（c=%d K=%d）",
                (int) (decode_window + prefetch_slots), (int) decode_window,
                (int) prefetch_slots);
    }

    // ── 窗口覆盖多大的批宽 ──────────────────────────────────────────────
    //
    // 单 token decode 之外，投机验证（DSpark）也会送进批宽 = n_max+1 的小批次。
    // 让它们走窗口，吃的是**跨轮**的专家复用（连续解码同一段文本，路由高度重合）。
    // 上限由**容量**决定：必须保证「该批宽在最坏情况下的专家并集」装得进缓存区。
    //   最坏并集 = min(行数 × top-k, n_expert)——每行最多 top-k 个，全库只有 n_expert 个。
    //
    // 取**各层里最窄的那个**来夹：窗口可逐层不同（LLAMA_MOE_LAYER_WINDOWS），
    // 夹紧必须对最窄的层也成立，否则那一层会在 process() 里抛异常。
    {
        const int32_t rows_want = std::max(1, env.window_max_rows);

        int32_t cache_min = 0;
        for (size_t il = 0; il < layer_width.size() && il < layers.size(); ++il) {
            if (!layers[il].enabled || layer_width[il] <= 0) {
                continue;
            }
            // A unified LRU still contains slots claimed by in-flight
            // prefetch reads. Demand allocation cannot evict kSlotPending,
            // so reserve that capacity when bounding a graph's worst-case
            // expert union, just as in the partitioned layout.
            const int32_t usable = layer_width[il] - prefetch_slots;
            if (usable > 0 && (cache_min == 0 || usable < cache_min)) {
                cache_min = usable;
            }
        }
        if (cache_min <= 0) {
            cache_min = decode_window;
        }

        const int32_t n_used = (int32_t) model.hparams.n_expert_used;
        int32_t rows = rows_want;
        while (rows > 1 && cache_min < std::min(rows * n_used, n_expert)) {
            rows--;
        }
        // 图侧硬约束：批宽必须 < 32，否则 mul_mat_id 寻址不到每层 `.dec` 视图。
        rows = std::min(rows, llama_moe::kWindowMaxRowsGraphLimit);
        window_max_rows = rows;

        if (rows != rows_want) {
            moe_log("decode-cache: 缓存区只有 %d 格，装不下 %d 行的最坏并集（%d），"
                    "窗口适用的批宽从 %d 夹到 %d",
                    (int) cache_min, (int) rows_want,
                    (int) std::min(rows_want * n_used, n_expert), (int) rows_want, (int) rows);
        }
        moe_log("decode-cache: 窗口覆盖批宽 1..%d%s", (int) window_max_rows,
                window_max_rows > 1 ? "（投机验证也走窗口）" : "（只服务单 token decode）");
    }

    // 预读**保留**，并改成写进目标层自己的窗口（见 install_prefetch_into_window）。
    //
    // 为什么不关掉它：预读的字节是在上一层计算期间并发读的，只要
    // `预读字节 / 带宽 <= 单层计算时间` 就完全被隐藏 —— 那部分是白赚的。
    // 真正加在耗时上的是**关键路径**字节（卡住下一层开始的那些）。
    // 缓存的另一个作用正是把预读从「超出预算、部分暴露」压回「完全隐藏」：
    //   无缓存 depth 8: 预读 14.2 MiB/层 → 8.2ms > 6ms 预算  ❌
    //   缓存 24 + K=8 : 预读 6.6 MiB/层 → 3.8ms < 6ms 预算  ✅
    // 所以两者是互补的，不该二选一。
    if (lookahead.enabled && !lookahead.window_mode) {
        lookahead.window_mode = true;
        moe_log("decode-cache: 预读保留，改为写进目标层窗口（depth=%d）",
                (int) lookahead.depth);
    }

    const int32_t n_moe_layers = model.moe_experts_layer_count();
    const size_t total = (size_t) decode_window * (size_t) n_moe_layers;
    const size_t ref_pack_bytes = (first_moe_layer >= 0 && (size_t) first_moe_layer < layers.size())
        ? layers[(size_t) first_moe_layer].pack_bytes
        : 0;
    moe_log("decode-cache: on cache=%d + prefetch=%d slots/layer × %d 层 = %zu slots "
            "(%.0f MiB，%s)",
            (int) decode_window, (int) prefetch_slots, (int) n_moe_layers, total,
            (double) total * (double) ref_pack_bytes / 1024.0 / 1024.0,
            dynamic_window ? "独立 decode arena（prefill bank 常驻）"
                           : format("与 %d-slot 的 prefill 共享 bank 同处一块 base", (int) n_slots).c_str());
}



/// 本批 demand 能用的槽数 —— 与 process() 里 `alloc_hi - alloc_lo` **同一条公式**：
/// 统一 LRU 用整层窗口 (c+K)，分区模式只有缓存区 c。
/// （在 process() 里它就是 capacity；这里只是给 init 的静态夹紧复用同一份定义。）
int32_t llama_moe_slot_runtime::impl::demand_capacity(const layer_state & st) const {
    const int32_t w = st.window_width > 0 ? st.window_width : decode_window + prefetch_slots;
    int32_t cap = prefetch_unified ? w : std::max<int32_t>(0, w - prefetch_slots);
    if (chunk_paging && chunk_paging_base_chunks > 0 && chunk_slots > 0) {
        const int32_t backed = chunk_paging_base_chunks * chunk_slots;
        cap = std::min(cap, prefetch_unified ? backed : std::max<int32_t>(0, backed - prefetch_slots));
    }
    return cap;
}



/// `LLAMA_MOE_LIVE_UNION=1` 的 init 段：把窗口批宽放宽到「最坏并集仍装得进
/// **物理**窗口」的最大值。
///
/// 旧夹紧（resolve_decode_window 里那个 while）用的是缓存区 `c = 窗口 - K`，
/// 等于把预读暂存 K 当成**静态预留**扣掉。但 K 只是**在途上限**：实际在途的
/// 预读写者通常 0~2 个，而且运行期可以让它们让位（见 live_union_admit）。
/// W24/K8 下旧夹紧把 4 行判成 3 行（4×8=32 > 24），4 行 verify 整批掉到 bank
/// （实测 8.0 t/s vs 16.1@W32）；按物理 32 算则 4 行成立，且最坏并集 32 ≤ 32。
///
/// 必须满足的不变量（docs/live-union.md 里也写了）：
///   min(rows_want, R) × top_k（再与 n_expert 取小）+ pins_max
///       <= min over enabled layers of (demand_capacity(il) - pins(il))
/// 于是每层 |U| + pins <= capacity 恒成立（|U| 只会比最坏并集小），
/// 所以窗口批次上「装不下」不可达 —— 这也正是**不允许**在运行期临时改槽空间的
/// 原因：图已经按每层 `.dec` 张量建好了，改槽段就会读错专家权重。
void llama_moe_slot_runtime::impl::resolve_live_union_rows() {
    // Allow live-union under managed slot_manager OR chunk_paging (both forbid
    // matmul_split > 0, deduplicate via expert_to_slot, and support runtime
    // yield_prefetch() when |U| > avail + evictable).
    const bool eligible = slot_manager_enabled() || (chunk_paging && prefetch_unified);
    if (!env.live_union || !eligible ||
        decode_window <= 0 || matmul_split > 0) {
        live_union_active = false;
        return;
    }
    const int32_t rows_want = std::max(1, env.window_max_rows);
    const int32_t n_used = (int32_t) model.hparams.n_expert_used;

    int32_t cap_min = INT32_MAX, pins_max = 0;
    bool any_layer = false;
    for (size_t il = 0; il < layers.size() && il < layer_width.size(); ++il) {
        const auto & st = layers[il];
        if (!st.enabled || layer_width[il] <= 0) {
            continue;
        }
        any_layer = true;
        // 常驻 pin（PREWARM）永远不淘汰，必须先扣掉它们才谈得上最坏并集。
        // 只有 unified 模型把 pins 从整窗容量里扣；split 模型仍用 cache 区，
        // pin+worst 由 slot_manager 的 per-layer 闸门负责。
        const int32_t pins = (int32_t) std::count(st.pinned_experts.begin(), st.pinned_experts.end(), (uint8_t) 1);
        const int32_t capacity = prefetch_unified ? demand_capacity(st) - pins : demand_capacity(st);
        cap_min  = std::min(cap_min, capacity);
        pins_max = std::max(pins_max, pins);
    }
    if (!any_layer) {
        live_union_active = false;
        return;
    }
    if (cap_min <= 0) {
        if (prefetch_unified) {
            // 例如被缩小的层全部是 pins：最坏并集只剩 0 个非 pin 槽，但 1 行
            // 仍可安全跑（|U| 只由 pins 构成）；不能关掉 live-union，否则
            // init 会按 cache 闸门拒绝并整窗掉到 bank-only。
            window_max_rows = 1;
            live_union_active = true;
            moe_log("live-union: 1 row（min capacity=%d, pins=%d）", (int) cap_min, (int) pins_max);
            return;
        }
        moe_log("live-union: off（没有可用的窗口容量：min=%d, pins=%d）",
                any_layer ? (int) cap_min : 0, (int) pins_max);
        live_union_active = false;
        return;
    }

    // 纯函数（src/llama-moe-live-union.h）：最坏并集仍装得进 cap_min 的最大批宽。
    const int32_t rows = llama_moe::live_union_max_rows(rows_want, n_used, n_expert, cap_min);
    const int32_t prev = window_max_rows;
    if (chunk_paging && prefetch_unified) {
        // Under chunk_paging, base_chunks omitted static +prefetch_slots assuming
        // runtime live_union_admit + yield_prefetch(). Keep live_union_active=true
        // even when rows == prev, and clamp downward if prewarm pins tightened cap_min.
        window_max_rows = rows;
        live_union_active = true;
        moe_log("live-union: on (chunk_paging) 窗口批宽 1..%d（原 1..%d；"
                "base容量 min=%d，pins=%d，最坏并集 %d；运行期按本批实际并集复核）",
                (int) window_max_rows, (int) prev, (int) cap_min + (int) pins_max, (int) pins_max,
                (int) std::min(rows * n_used, n_expert));
        return;
    }
    if (rows <= prev) {
        if (live_union_active && rows < prev) {
            // Capacity shrank after a release/pool resize and the pin-aware
            // bound is now tighter than the freshly recomputed legacy cap:
            // lower the published width instead of keeping stale rows.
            window_max_rows = rows;
            moe_log("live-union: lower 窗口批宽 %d -> %d（物理容量 min=%d − pins=%d）",
                    (int) prev, (int) rows, (int) cap_min + (int) pins_max, (int) pins_max);
        } else {
            moe_log("live-union: off（物理容量 min=%d − pins=%d 只够 %d 行（最坏并集 %d），"
                    "不比旧夹紧 %d 宽；保持原样）",
                    (int) cap_min + (int) pins_max, (int) pins_max, (int) rows,
                    (int) std::min(rows * n_used, n_expert), (int) prev);
        }
        return;
    }
    window_max_rows = rows;
    live_union_active = true;
    // 注意日志顺序：`decode-cache: 窗口覆盖批宽 1..N` 是**夹紧后、放宽前**打的
    // （那时 pins 还不知道），所以这里必须明确说"覆盖上面那行"，否则读者会
    // 以为 4 行仍然走 bank。
    moe_log("live-union: on 窗口批宽 1..%d（覆盖上面 decode-cache 的 1..%d；"
            "物理宽度 min=%d，pins=%d，最坏并集 %d；运行期按本批实际并集复核）",
            (int) window_max_rows, (int) prev, (int) cap_min + (int) pins_max, (int) pins_max,
            (int) std::min(rows * n_used, n_expert));
}



llama_moe_slot_runtime::impl::~impl() {
    abort_all_decode_split();
    prefill_warm_stop();
    prefill_pf_stop();
    join_pf_delta_prealloc(/*cancel=*/true);
    if (direct_prefetch) {
        adaptive_lookahead.demand_gate().close();
        lookahead.stop();
    }
    if (decode_split_layers_total.load(std::memory_order_relaxed) > 0) {
        moe_log("decode-split-summary: layers=%llu split=%llu all_hit=%llu all_miss=%llu "
                "phase_a=%llu phase_b=%llu io=%.1fms wait_b=%.1fms hidden=%.1fms",
                (unsigned long long) decode_split_layers_total.load(std::memory_order_relaxed),
                (unsigned long long) decode_split_layers_split.load(std::memory_order_relaxed),
                (unsigned long long) decode_split_layers_all_hit.load(std::memory_order_relaxed),
                (unsigned long long) decode_split_layers_all_miss.load(std::memory_order_relaxed),
                (unsigned long long) decode_split_phase_a_slots.load(std::memory_order_relaxed),
                (unsigned long long) decode_split_phase_b_slots.load(std::memory_order_relaxed),
                (double) decode_split_io_ns.load(std::memory_order_relaxed) / 1e6,
                (double) decode_split_wait_b_ns.load(std::memory_order_relaxed) / 1e6,
                (double) decode_split_hidden_ns.load(std::memory_order_relaxed) / 1e6);
        if (env.decode_split_profile && decode_split_prof.layers > 0) {
            const double nl = (double) decode_split_prof.layers;
            const double ns = (double) std::max<uint64_t>(1, decode_split_prof.split_layers);
            moe_log("decode-split-profile: layers=%llu split=%llu defer_la=%d | "
                    "A_us/l(pre=%.1f lock=%.1f plan=%.1f launch=%.1f la=%.1f commit=%.1f sum=%.1f) | "
                    "B_us/s(la=%.1f wait=%.1f fin=%.1f wr=%.1f)",
                    (unsigned long long) decode_split_prof.layers,
                    (unsigned long long) decode_split_prof.split_layers,
                    env.decode_split_defer_lookahead ? 1 : 0,
                    decode_split_prof.a_pre_lock_ns / (nl * 1e3),
                    decode_split_prof.a_lock_wait_ns / (nl * 1e3),
                    decode_split_prof.a_plan_ns / (nl * 1e3),
                    decode_split_prof.a_launch_ns / (ns * 1e3),
                    decode_split_prof.a_lookahead_ns / (nl * 1e3),
                    decode_split_prof.a_commit_ns / (nl * 1e3),
                    (decode_split_prof.a_pre_lock_ns + decode_split_prof.a_lock_wait_ns +
                     decode_split_prof.a_plan_ns + decode_split_prof.a_launch_ns +
                     decode_split_prof.a_lookahead_ns + decode_split_prof.a_commit_ns) / (nl * 1e3),
                    decode_split_prof.b_lookahead_ns / (ns * 1e3),
                    decode_split_prof.b_wait_ns / (ns * 1e3),
                    decode_split_prof.b_finish_ns / (ns * 1e3),
                    decode_split_prof.b_write_ns / (ns * 1e3));
        }
    }
    if (cur.n_layers > 0) {
        flush_ubatch(cur.n_tokens <= 1 ? "decode" : "prefill",
            cur.n_tokens <= 1 ? n_decode_step : n_prefill_ubatch);
    }
    if (prefill_ram_hits.load(std::memory_order_relaxed) > 0 ||
        prefill_pf_submitted.load(std::memory_order_relaxed) > 0 ||
        pf_zero_copy_hits.load(std::memory_order_relaxed) > 0) {
        moe_log("prefill-accel-summary: dec_ram_hits=%llu (%.1f MiB) zero_copy_hits=%llu (%.1f MiB) "
                "cold_fills=%llu delta_streamed=%llu pf_submitted=%llu pf_hits=%llu",
                (unsigned long long) prefill_ram_hits.load(std::memory_order_relaxed),
                (double) prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                (unsigned long long) pf_zero_copy_hits.load(std::memory_order_relaxed),
                (double) pf_zero_copy_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                (unsigned long long) pf_direct_cold_fills.load(std::memory_order_relaxed),
                (unsigned long long) pf_delta_streamed.load(std::memory_order_relaxed),
                (unsigned long long) prefill_pf_submitted.load(std::memory_order_relaxed),
                (unsigned long long) prefill_pf_hits.load(std::memory_order_relaxed));
    }
    teardown_shared_pf_routes();
    if (dynamic_window) {
        clear_dec_bindings();
    }
    lookahead.report();
    if (direct_buft) {
        moe_log("baseless-direct: direct_hits=%zu prefetched=%zu", direct_hits, packed_prefetched);
        for (auto & kv : packed_chunks) {
            auto buf = kv.second.buffer.get();
            if (!buf) continue;
            auto procs = lookup_fixedva_procs(buf);
            if (!procs.ext_unmap || !procs.ext_unmap(buf)) kv.second.buffer.release();
        }
    }
    if (direct_buft) moe_log("baseless-backing: allocation_failures=%u mapping_failures=%u fd_failures=%u",
            packed_backing_failures, packed_mapping_failures, packed_fd_failures);
    if (global_slots) moe_log("baseless-growth: low_memory=%u allocation_failures=%u allocation_ms=%.1f target=%zu auto_target=%zu",
            packed_growth_low_memory, packed_growth_alloc_failures, packed_growth_alloc_us / 1e3,
            size_t(packed_target), size_t(packed_auto_target));
    if (global_slots) moe_log("baseless-pool: chunks=%zu bytes=%zu hits=%llu misses=%llu restore_ms=%.1f store_ms=%.1f lock_wait_ms=%.1f", packed_chunks.size(),
            packed_chunks.size() * packed_chunk_bytes, (unsigned long long) packed_hits, (unsigned long long) packed_misses,
            packed_restore_ns / 1e6, packed_store_ns / 1e6, packed_wait_ns / 1e6);
    moe_log("cache-summary: scope=all_graphs_including_initialization "
            "window_unique=%llu window_hit=%llu window_miss=%llu "
            "bank_unique=%llu bank_miss=%llu",
            (unsigned long long) window_unique,
            (unsigned long long) (window_unique - window_miss),
            (unsigned long long) window_miss,
            (unsigned long long) bank_unique,
            (unsigned long long) bank_miss);
    if (miss_pos_steps > 0) {
        std::string s;
        for (int i = 0; i < 16; ++i) {
            if (miss_pos[i] == 0 && i >= 8) break;
            s += format("%d:%.2f ", i, (double) miss_pos[i] / (double) miss_pos_steps);
        }
        moe_log("miss position (score order, avg over %llu steps): %s",
                (unsigned long long) miss_pos_steps, s.c_str());
    }
    if (miss_per_layer_steps > 0 && decode_window > 0) {
        // 逐层 miss 分布：判断「每层都有几个」还是「少数层很多」。
        std::string s;
        for (size_t il = 0; il < miss_per_layer.size(); ++il) {
            if (miss_per_layer[il] == 0) continue;
            s += format("%zu:%.2f ", il, (double) miss_per_layer[il] / (double) miss_per_layer_steps);
        }
        moe_log("miss/layer (avg over %llu steps): %s",
                (unsigned long long) miss_per_layer_steps, s.c_str());
    }
    {
        std::string s;
        for (int k = 1; k <= 8; ++k) {
            if (recall_pred[k] == 0) continue;
            s += format("k=%d:%.1f%%(%llu/%llu) ", k,
                        100.0 * (double) recall_hit[k] / (double) recall_pred[k],
                        (unsigned long long) recall_hit[k],
                        (unsigned long long) recall_pred[k]);
        }
        if (!s.empty()) {
            moe_log("horizon-recall: %s", s.c_str());
        }
    }
    adaptive_lookahead.demand_gate().close();
    lookahead.stop();
    if (dynamic_window) {
        // The claim must cover the whole lifetime: workers are joined and
        // the arena is released before another context may claim the model.
        free_arenas();
        model.moe_release_dynamic_context();
    }
    if (io_budget) io_budget->close();
    const auto admission = io_budget ? io_budget->snapshot() : llama_moe::io_admission::statistics{};
    moe_log("io-budget-summary: enabled=%d limit=%u scope=ready-window peak=%u grants=%llu releases=%llu cancelled=%llu "
            "boosted=%llu demand_grants=%llu needed_grants=%llu background_grants=%llu active_final=%u waiters_final=%u",
            (int) (io_budget != nullptr), io_budget ? env.expert_io_budget() : 0, admission.peak,
            (unsigned long long) admission.grants, (unsigned long long) admission.releases,
            (unsigned long long) admission.cancelled, (unsigned long long) admission.boosted,
            (unsigned long long) admission.demand_grants, (unsigned long long) admission.needed_grants,
            (unsigned long long) admission.background_grants, admission.active, admission.waiting);
    {
        const auto dg = adaptive_lookahead.demand_gate().snapshot();
        moe_log("demand-priority-gate-summary: scopes=%llu pf_waits=%llu pf_passed=%llu",
                (unsigned long long) dg.demand_scopes,
                (unsigned long long) dg.prefetch_waits,
                (unsigned long long) dg.prefetch_passed);
    }
    {
        const uint64_t crc_r = stats.crc_reads.load(std::memory_order_relaxed);
        const uint64_t crc_s = stats.crc_skipped.load(std::memory_order_relaxed);
        if (crc_r > 0 || crc_s > 0) {
            moe_log("crc-verify-summary: once=%d verified=%llu skipped=%llu crc_ms=%.2f",
                    (int) env.verify_crc_once,
                    (unsigned long long) crc_r,
                    (unsigned long long) crc_s,
                    (double) stats.crc_ns.load(std::memory_order_relaxed) / 1e6);
        }
    }
    lookahead.report_completed();
    llama_moe::slot_manager::probation_counters probation;
    for (const auto & st : layers) if (st.manager) {
        const auto counts = st.manager->probation_stats();
        probation.promotions += counts.promotions; probation.demand_victims += counts.demand_victims;
    }
    moe_log("pf-probation-summary: enabled=%d promotions=%llu demand_victims=%llu",
            (int) pf_probation, (unsigned long long) probation.promotions, (unsigned long long) probation.demand_victims);
    {
        uint64_t pf_used_total = legacy_pf_used.load(std::memory_order_relaxed);
        uint64_t pf_wasted_total = legacy_pf_wasted_evict.load(std::memory_order_relaxed);
        for (const auto & st : layers) {
            if (st.manager) {
                const auto u = st.manager->pf_utility_stats();
                pf_used_total += u.used;
                pf_wasted_total += u.wasted_evict;
            }
        }
        const auto as = adaptive_lookahead.snapshot();
        const uint64_t pf_pub = lookahead.n_pred_published.load(std::memory_order_relaxed);
        if (as.configured_depth > 0 || pf_pub > 0 || pf_used_total > 0) {
            moe_log("adaptive-lookahead-summary: enabled=%d configured=%d final=%d steps=%llu "
                    "tiers=[%d:%llu,%d:%llu,%d:%llu] down=%llu up=%llu pf_resets=%llu "
                    "pf_pub=%llu pf_used=%llu pf_wasted=%llu (pf_hit=%.1f%%)",
                    (int) adaptive_lookahead.enabled(),
                    (int) as.configured_depth, (int) as.effective_depth,
                    (unsigned long long) as.total_steps,
                    (int) as.tier_depths[0], (unsigned long long) as.steps_at_tier[0],
                    (int) as.tier_depths[1], (unsigned long long) as.steps_at_tier[1],
                    (int) as.tier_depths[2], (unsigned long long) as.steps_at_tier[2],
                    (unsigned long long) as.transitions_down,
                    (unsigned long long) as.transitions_up,
                    (unsigned long long) as.prefill_resets,
                    (unsigned long long) pf_pub,
                    (unsigned long long) pf_used_total,
                    (unsigned long long) pf_wasted_total,
                    pf_pub > 0 ? (100.0 * (double) std::min(pf_used_total, pf_pub) / (double) pf_pub) : 0.0);
        }
    }
    if (env.dsp_slot_map_stage2 || stage2_dsp_hits.load(std::memory_order_relaxed) > 0 ||
        stage2_dsp_misses.load(std::memory_order_relaxed) > 0) {
        const uint64_t s2_hits   = stage2_dsp_hits.load(std::memory_order_relaxed);
        const uint64_t s2_misses = stage2_dsp_misses.load(std::memory_order_relaxed);
        const uint64_t s2_total  = s2_hits + s2_misses;
        moe_log("dsp-slot-stage2-summary: enabled=%d tables=%d hits=%llu misses=%llu hit_rate=%.1f%%",
                (int) env.dsp_slot_map_stage2, (int) stage2_n_tables,
                (unsigned long long) s2_hits, (unsigned long long) s2_misses,
                s2_total > 0 ? (100.0 * (double) s2_hits / (double) s2_total) : 0.0);
    }
    moe_log("h1-front-summary: enabled=%d eligible=%llu attempted=%llu candidate_ids=%llu",
            (int) h1_front, (unsigned long long) h1_front_eligible,
            (unsigned long long) h1_front_attempted, (unsigned long long) h1_front_candidate_ids);
    moe_log("slot-manager-summary: enabled=%d requested=%d coalesced=%llu promoted=%llu joined=%llu reused=%llu "
            "reads=%llu evicted=%llu stale_tasks=%llu failed=%llu own_reads=%llu retry_reads=%llu pf_reads=%llu prewarm_reads=%llu quota_skipped=%llu capacity_skipped=%llu",
            (int) managers_active(), (int) slot_manager_enabled(),
            (unsigned long long) manager_coalesced.load(), (unsigned long long) manager_promoted.load(),
            (unsigned long long) manager_joined.load(), (unsigned long long) manager_reused.load(),
            (unsigned long long) manager_reads.load(), (unsigned long long) manager_evicted.load(),
            (unsigned long long) manager_stale.load(), (unsigned long long) manager_failed.load(),
            (unsigned long long) manager_demand_reads.load(), (unsigned long long) manager_retry_reads.load(),
            (unsigned long long) manager_prefetch_reads.load(), (unsigned long long) manager_prewarm_reads.load(),
            (unsigned long long) manager_quota_skipped.load(), (unsigned long long) manager_capacity_skipped.load());
    if (live_union_active) {
        moe_log("live-union-summary: decisions=%llu window=%llu evict=%llu yield=%llu bank=%llu",
                (unsigned long long) lu_decisions.load(), (unsigned long long) lu_window.load(),
                (unsigned long long) lu_evict.load(), (unsigned long long) lu_yield.load(),
                (unsigned long long) lu_bank.load());
    }
    handoff_trace.flush();
    if (g_n_horizon_clamped.load()) {
        moe_log("horizon-clamp-summary: 本 runtime 累计夹紧 %llu 次（可见日志条数≠实际次数）",
                (unsigned long long) g_n_horizon_clamped.load());
    }
    if (n_verify_ok.load() || n_verify_bad.load() || n_slot_collision.load()) {
        moe_log("verify-slot: ok=%llu bad=%llu slot_collision=%llu",
                (unsigned long long) n_verify_ok.load(),
                (unsigned long long) n_verify_bad.load(),
                (unsigned long long) n_slot_collision.load());
    }
    moe_log("io-summary: scope=all_graphs_including_initialization_and_prefetch "
            "requested_bytes=%llu span_requests=%llu",
            (unsigned long long) io_bytes_all.load(std::memory_order_relaxed),
            (unsigned long long) io_calls_all.load(std::memory_order_relaxed));
    log_io("final");
    report_merge();
    if (sweep_fp) {
        fclose(sweep_fp);
        sweep_fp = nullptr;
    }
    for (const auto & item : fds) {
#ifdef _WIN32
        _close(item.second);
#else
        close(item.second);
#endif
    }
    for (const auto & item : buffered_fds) {
#ifdef _WIN32
        _close(item.second);
#else
        close(item.second);
#endif
    }
}



bool llama_moe_slot_runtime::impl::should_log_ubatch(int n_tokens, uint64_t idx) const {
    // LLAMA_MOE_LOG_EVERY_STEP=1：每步都打，供性能归因用。
    // 稀疏打印时 counter 的累计窗口和 span 容易搞错（实测踩过），
    // 逐步打印后 span 恒为 1，消费方不用做任何归一。
    if (env.log_every_step) {
        return true;
    }
    if (idx <= 8) {
        return true;
    }
    if (n_tokens <= 1) {
        return idx <= 4 || (idx % 32) == 0;
    }
    return (idx % 8) == 0;
}



const char * llama_moe_slot_runtime::impl::merge_gate_managed_name(const llama_moe::merge_gate::inputs & in) {
    if (!in.any_managed && in.all_managed) return "none";
    if (in.any_managed && in.all_managed) return "all";
    return "mixed";
}



void llama_moe_slot_runtime::impl::record_merge_gate_demand(const llama_moe::merge_gate::decision & d, int n,
                              bool any_managed, bool all_managed) {
    if (!merge_gate_log_enabled()) return;
    std::lock_guard<std::mutex> lock(merge_gate_mutex);
    merge_gate_state.demand_seen = true;
    merge_gate_state.demand_inputs.n = n;
    merge_gate_state.demand_inputs.any_managed = any_managed;
    merge_gate_state.demand_inputs.all_managed = all_managed;
    merge_gate_state.demand_decision = d;
}



void llama_moe_slot_runtime::impl::record_merge_gate_prefetch(const llama_moe::merge_gate::decision & d, int n) {
    if (!merge_gate_log_enabled()) return;
    std::lock_guard<std::mutex> lock(merge_gate_mutex);
    merge_gate_state.prefetch_seen = true;
    merge_gate_state.prefetch_inputs.n = n;
    merge_gate_state.prefetch_decision = d;
}



/// 每步（每个 ubatch）一行。字段固定，方便和手机日志/脚本对照：
///   merge-gate: reads=%d prefetch=%d io_budget=%d read_mode=%d managed=%s n=%d
///               -> demand=%d prefetch=%d reason=%s
/// `demand`/`prefetch` 是门控是否允许合并（不表示本步真的发生了合并）；
/// reason 选 demand 侧最常见的原因，demand 允许时再看 prefetch 侧。
void llama_moe_slot_runtime::impl::log_merge_gate_step() {
    if (!merge_gate_log_enabled()) return;

    merge_gate_step snap;
    {
        std::lock_guard<std::mutex> lock(merge_gate_mutex);
        snap = merge_gate_state;
        merge_gate_state = merge_gate_step{};
    }

    const int reads    = merge_reads_mode();
    const int prefetch = merge_prefetch_mode();
    const int budget   = io_budget ? 1 : 0;
    const int rm       = read_mode();

    const char * managed = "none";
    int n = 0;
    if (snap.demand_seen) {
        n = snap.demand_inputs.n;
        managed = merge_gate_managed_name(snap.demand_inputs);
    } else if (snap.prefetch_seen) {
        n = snap.prefetch_inputs.n;
    }

    const bool demand_merge = snap.demand_seen && snap.demand_decision.merge_demand;
    const bool prefetch_merge = snap.prefetch_seen && snap.prefetch_decision.merge_prefetch;

    llama_moe::merge_gate::reason why = llama_moe::merge_gate::reason::ok;
    if (snap.demand_seen && !snap.demand_decision.merge_demand &&
        snap.demand_decision.why != llama_moe::merge_gate::reason::ok) {
        why = snap.demand_decision.why;
    } else if (snap.prefetch_seen && !snap.prefetch_decision.merge_prefetch &&
               snap.prefetch_decision.why != llama_moe::merge_gate::reason::ok) {
        why = snap.prefetch_decision.why;
    } else if (!snap.demand_seen && !snap.prefetch_seen) {
        // 本步没有任何 demand/prefetch 批（全部命中）时也要给一个原因。
        why = llama_moe::merge_gate::decide({
            reads, prefetch, budget, rm, 0, false, true}).why;
    }

    moe_log("merge-gate: reads=%d prefetch=%d io_budget=%d read_mode=%d managed=%s "
            "n=%d -> demand=%d prefetch=%d reason=%s",
        reads, prefetch, budget, rm, managed, n,
        demand_merge ? 1 : 0, prefetch_merge ? 1 : 0,
        llama_moe::merge_gate::reason_name(why));
}



void llama_moe_slot_runtime::impl::flush_ubatch(const char * kind, uint64_t idx) {
    if (cur.n_layers <= 0) {
        return;
    }
    // 本步的**完整** I/O：主路径 + 预读。用全局计数器的增量，避免口径混淆。
    const uint64_t all_now = io_bytes_all.load(std::memory_order_relaxed);
    const uint64_t calls_now = io_calls_all.load(std::memory_order_relaxed);
    const int64_t proc_now = process_ns.load(std::memory_order_relaxed);
    const int64_t install_now = install_ns.load(std::memory_order_relaxed);
    const int64_t readids_now = readids_ns.load(std::memory_order_relaxed);
    const int64_t writeids_now = writeids_ns.load(std::memory_order_relaxed);
    const uint64_t arm_skip_now = lookahead.n_arm_skipped.load(std::memory_order_relaxed);
    const uint64_t wait_now     = lookahead.n_waits.load(std::memory_order_relaxed);
    const int64_t  wait_ns_now  = lookahead.n_wait_ns.load(std::memory_order_relaxed);
    const uint64_t pred_read_now = lookahead.n_pred_read.load(std::memory_order_relaxed);
    const uint64_t pf_hits_now = lookahead.n_hits.load(std::memory_order_relaxed);
    const uint64_t pf_pub_now  = lookahead.n_pred_published.load(std::memory_order_relaxed);
    const uint64_t pf_proj_runs_now = pf_proj_runs.load(std::memory_order_relaxed);
    const uint64_t pf_proj_syscalls_now = pf_proj_syscalls.load(std::memory_order_relaxed);
    const uint64_t all_delta = all_now - last_io_bytes;
    const uint64_t calls_delta = calls_now - last_io_calls;
    const int64_t proc_delta = proc_now - last_process_ns;
    // 子项与 pmgmt 用**同一段**增量（同一 span）。三者是 process_ns 的子集，
    // 差值 pmgmt_other 包含分配/淘汰/LRU/锁等待/统计等其余部分；若子项存在
    // 嵌套/重叠导致差值为负，如实打印负数，不 clamp。
    const int64_t install_delta = install_now - last_install_ns;
    const int64_t readids_delta = readids_now - last_readids_ns;
    const int64_t writeids_delta = writeids_now - last_writeids_ns;
    const int64_t pmgmt_other_delta =
        proc_delta - install_delta - readids_delta - writeids_delta;
    const uint64_t arm_skip_delta = arm_skip_now - last_arm_skipped;
    const uint64_t wait_delta = wait_now - last_wait_count;
    const int64_t wait_ns_delta = wait_ns_now - last_wait_ns;
    const uint64_t pred_read_delta = pred_read_now - last_pred_read;
    const uint64_t pf_hits_delta = pf_hits_now - last_pf_hits;
    const uint64_t pf_pub_delta  = pf_pub_now - last_pf_pub;
    const uint64_t pf_proj_runs_delta = pf_proj_runs_now - last_pf_proj_runs;
    const uint64_t pf_proj_syscalls_delta = pf_proj_syscalls_now - last_pf_proj_syscalls;
    last_io_bytes = all_now;
    last_io_calls = calls_now;
    last_process_ns = proc_now;
    last_install_ns = install_now;
    last_readids_ns = readids_now;
    last_writeids_ns = writeids_now;
    last_arm_skipped = arm_skip_now;
    last_wait_count = wait_now;
    last_wait_ns = wait_ns_now;
    last_pred_read = pred_read_now;
    last_pf_hits = pf_hits_now;
    last_pf_pub  = pf_pub_now;
    last_pf_proj_runs = pf_proj_runs_now;
    last_pf_proj_syscalls = pf_proj_syscalls_now;

    // 这些计数器只在 flush 时前进，而 flush 受 should_log_ubatch 节流。
    // 所以必须把「本次 flush 覆盖了多少步」一起打出来，否则消费方会把
    // 多步累计当成单步值（实测虚报过 24 倍）。`span=` 就是干这个的。
    const uint64_t span = idx > last_flush_idx ? idx - last_flush_idx : 1;
    last_flush_idx = idx;
    const int64_t flush_ns = now_ns();
    const double interval_s = (flush_ns - last_io_flush_ns) / 1e9;
    last_io_flush_ns = flush_ns;
    const double wall_s = cur.wall_ns / 1e9;
    const double mibs = wall_s > 0.0 ? (cur.bytes / (1024.0 * 1024.0)) / wall_s : 0.0;
    const double uniq = cur.n_layers > 0 ? (double) cur.unique_sum / (double) cur.n_layers : 0.0;
    const double avg_run = cur.runs.n > 0 ? (double) cur.runs.experts / (double) cur.runs.n : 0.0;
    // runs/step = cur.runs.n（本 ubatch 一条日志的窗口就是 step 的 span），
    // merge_syscalls/step = 按 MERGE_MAX_EXPERTS 切段后的 preadv 次数投影；
    // MERGE=0/1 的实际 syscall 数仍等于专家数（看同一行的 calls=）。
    const double scatter_pct = cur.runs.experts > 0
        ? 100.0 * (double) cur.runs.scatter_ex / (double) cur.runs.experts : 0.0;
    moe_log("%s #%llu tok=%d used=%d layers=%d unique/l=%.0f miss=%d hit=%d pack=%d/%d nth=%d "
            "pread_wall=%.0fms pread_sum=%.0fms bytes=%.0fMiB par=%.2f io=%.0fMiB/s "
            "readall=%.0fMiB calls=%llu realio=%.0fMiB/s interval_ms=%.1f span=%llu pmgmt=%.1fms "
            "pfskip=%llu pfwait=%llu/%.1fms pfread=%llu pfpub=%llu pfhit=%llu pfpredict=%llu pevsave=%llu pevforced=%llu pfcached=%llu usedpf=%llu "
            "runs=%d merge_syscalls=%d avg_run=%.1f max_run=%d zerocopy=%.0f%% scatter=%.0f%% "
            "prefetch_runs=%llu prefetch_syscalls=%llu prefetch_mode=%d "
            "install=%.1fms readids=%.1fms writeids=%.1fms pmgmt_other=%.1fms",
        kind,
        (unsigned long long) idx,
        cur.n_tokens,
        cur.n_used,
        cur.n_layers,
        uniq,
        cur.miss_sum,
        cur.unique_sum - cur.miss_sum,
        cur.pack_layers,
        cur.n_layers,
        cur.n_th,
        ms_of(cur.wall_ns),
        ms_of(cur.pread_sum_ns),
        mib_of(cur.bytes),
        par_of(cur.pread_sum_ns, cur.wall_ns),
        mibs,
        mib_of(all_delta),
        (unsigned long long) calls_delta,
        // Complete bytes and elapsed time cover the same logging interval.
        // This is process throughput, including compute between callbacks.
        interval_s > 0.0 ? (double) all_delta / (1024.0 * 1024.0) / interval_s : 0.0,
        interval_s * 1000.0,
        (unsigned long long) span,
        ms_of(proc_delta),
        (unsigned long long) arm_skip_delta,
        (unsigned long long) wait_delta,
        ms_of(wait_ns_delta),
        (unsigned long long) pred_read_delta,
        (unsigned long long) pf_pub_delta,
        (unsigned long long) pf_hits_delta,
        (unsigned long long) lookahead.n_predict_only.load(std::memory_order_relaxed),
        (unsigned long long) lookahead.n_evict_saved.load(std::memory_order_relaxed),
        (unsigned long long) lookahead.n_evict_forced.load(std::memory_order_relaxed),
        (unsigned long long) lookahead.n_pred_cached.load(std::memory_order_relaxed),
        (unsigned long long) lookahead.n_used_from_pf.load(std::memory_order_relaxed),
        cur.runs.n,
        cur.runs.syscalls,
        avg_run,
        cur.runs.max,
        cur.runs.experts > 0 ? 100.0 * (double) cur.runs.ok_ex / (double) cur.runs.experts : 0.0,
        scatter_pct,
        (unsigned long long) pf_proj_runs_delta,
        (unsigned long long) pf_proj_syscalls_delta,
        merge_prefetch_mode(),
        ms_of(install_delta),
        ms_of(readids_delta),
        ms_of(writeids_delta),
        ms_of(pmgmt_other_delta));
    cur = ubatch_acc{};
}



/// 整个进程的「合并读」汇总：先答「形状」（物理连续段多少、平均多长、多少要
/// scratch 散写），再答「实际执行」（MERGE=2 下合并了多少次、省了多少 syscall）。
/// 形状统计与 MERGE 开关无关（MERGE=0/1/2 都会算），所以可以直接对照 identity /
/// ordered 两种 pack；执行计数只在 MERGE=2 时非零。
void llama_moe_slot_runtime::impl::report_merge() {
    // R4a：预读合并的投影/执行计数。MERGE_PREFETCH=0 时明确标 disabled，
    // 不产生任何非零计数，旧日志解析不受影响。
    const int pmode = merge_prefetch_mode();
    if (pmode == 0) {
        moe_log("merge-prefetch-exec: disabled merge_prefetch=0");
    } else {
        const uint64_t pe = pf_proj_experts.load(std::memory_order_relaxed);
        if (pe > 0) {
            moe_log("merge-prefetch-scan: experts=%llu runs=%llu syscalls=%llu zerocopy_runs=%llu scatter_runs=%llu merge_prefetch=%d",
                (unsigned long long) pe,
                (unsigned long long) pf_proj_runs.load(std::memory_order_relaxed),
                (unsigned long long) pf_proj_syscalls.load(std::memory_order_relaxed),
                (unsigned long long) pf_proj_zerocopy.load(std::memory_order_relaxed),
                (unsigned long long) pf_proj_scatter.load(std::memory_order_relaxed), pmode);
        }
        moe_log("merge-prefetch-exec: runs=%llu syscalls_saved=%llu zerocopy_runs=%llu scatter_runs=%llu "
                "experts=%llu fallback_runs=%llu merge_prefetch=%d",
            (unsigned long long) pf_exec_runs.load(std::memory_order_relaxed),
            (unsigned long long) pf_exec_saved.load(std::memory_order_relaxed),
            (unsigned long long) pf_exec_zerocopy.load(std::memory_order_relaxed),
            (unsigned long long) pf_exec_scatter.load(std::memory_order_relaxed),
            (unsigned long long) pf_exec_experts.load(std::memory_order_relaxed),
            (unsigned long long) pf_exec_fallback.load(std::memory_order_relaxed), pmode);
    }
    if (g_runs.experts <= 0) {
        return;
    }
    const double avg_run = (double) g_runs.experts / (double) g_runs.n;
    const double zc_pct  = 100.0 * (double) g_runs.ok_ex / (double) g_runs.experts;
    const double sc_pct  = 100.0 * (double) g_runs.scatter_ex / (double) g_runs.experts;
    // 全合并（按 MERGE_MAX_EXPERTS 切段）后 syscall 数占「每专家一次」的比例。
    const double syscall_ratio = (double) g_runs.syscalls / (double) g_runs.experts;
    const uint64_t mr = n_merge_runs.load(std::memory_order_relaxed);
    const uint64_t me = n_merge_experts.load(std::memory_order_relaxed);
    const uint64_t mz = n_merge_zerocopy.load(std::memory_order_relaxed);
    const uint64_t ms = n_merge_scatter.load(std::memory_order_relaxed);
    const uint64_t mf = n_merge_fallback_runs.load(std::memory_order_relaxed);
    moe_log("merge-scan: experts=%d runs=%d avg_run=%.2f max_run=%d "
            "zerocopy=%.1f%% scatter_experts=%d (%.1f%%) "
            "syscalls=%d (%.1f%% of current, avg read = %.2f experts) merge=%d",
        g_runs.experts, g_runs.n, avg_run, g_runs.max,
        zc_pct, g_runs.scatter_ex, sc_pct,
        g_runs.syscalls, 100.0 * syscall_ratio, avg_run, merge_reads_mode());
    if (mr > 0 || mf > 0) {
        moe_log("merge-exec: runs=%llu experts=%llu zerocopy_runs=%llu scatter_runs=%llu "
                "fallback_runs=%llu syscalls_saved=%llu",
            (unsigned long long) mr, (unsigned long long) me,
            (unsigned long long) mz, (unsigned long long) ms,
            (unsigned long long) mf,
            (unsigned long long) (me > mr ? me - mr : 0));
    }
}



void llama_moe_slot_runtime::impl::log_io(const char * tag) {        const uint64_t miss = stats.n_miss.load(std::memory_order_relaxed);
    if (miss == 0) {
        return;
    }
    const int64_t pread_ns = stats.pread_ns.load(std::memory_order_relaxed);
    const uint64_t bytes = stats.n_bytes.load(std::memory_order_relaxed);
    moe_log("total[%s]: miss=%llu bytes=%.1f MiB pread=%.0fms",
        tag,
        (unsigned long long) miss,
        mib_of((size_t) bytes),
        pread_ns / 1e6);
}



void llama_moe_slot_runtime::impl::init_shared_decode() {
    if (!model.moe_shared_decode()) {
        return;
    }
    if (lookahead.enabled || matmul_split > 0 || decode_window > 0) {
        throw std::runtime_error("shared MoE decode requires window, lookahead and matmul split disabled");
    }
    if (first_moe_layer < 0 || !shared_bank) {
        throw std::runtime_error("shared MoE decode requires an aliased expert bank");
    }
    const auto & reference = layers[first_moe_layer].bindings;
    for (const auto & state : layers) {
        if (!state.enabled) {
            continue;
        }
        const auto same_storage = [](const binding & a, const binding & b) {
            return a.tensor->buffer == b.tensor->buffer && a.tensor->data == b.tensor->data &&
                   a.tensor->type == b.tensor->type && ggml_are_same_shape(a.tensor, b.tensor) &&
                   a.tiled_bytes == b.tiled_bytes;
        };
        if (!state.tiled.index ||
                !std::equal(reference.begin(), reference.end(), state.bindings.begin(), state.bindings.end(), same_storage)) {
            throw std::runtime_error("shared MoE decode requires one compatible indexed, packed expert bank");
        }
    }
    env.reject_inert_slot_manager_env();
    if (!model.acquire_moe_shared_bank()) {
        throw std::runtime_error("the shared MoE expert bank is already used by another context");
    }
    shared_decode_owner.reset(&model);
    shared_decode_cache = std::make_unique<llama_moe::shared_slot_cache>(
        (int32_t) layers.size(), n_expert, n_slots);
    moe_log("shared-decode: %d slots, %d routed layers, ClassLRU", n_slots, n_enabled);
}



void llama_moe_slot_runtime::impl::clear_shared_decode() noexcept {
    if (shared_decode_active) {
        shared_decode_cache->clear();
        shared_decode_active = false;
    }
}



std::vector<ggml_backend_buffer_t> llama_moe_slot_runtime::impl::expert_buffers() const {
    std::set<ggml_backend_buffer_t> uniq;
    auto add = [&](const std::vector<binding> & bs) {
        for (const auto & b : bs) {
            ggml_tensor * t = b.tensor;
            if (!t) {
                continue;
            }
            ggml_backend_buffer_t buf = t->buffer;
            if (!buf && t->view_src) {
                buf = t->view_src->buffer;
            }
            if (buf) {
                uniq.insert(buf);
            }
        }
    };
    for (const auto & st : layers) {
        add(st.bindings);
        add(st.dec_bindings);
    }
    return { uniq.begin(), uniq.end() };
}



void llama_moe_slot_runtime::impl::park_expert_memory() {
    if (!env.park_window) {
        return;
    }
    abort_all_decode_split();
    prefill_warm_drain();
    prefill_pf_drain(true);
    lookahead.drain();
    release_pf_delta_pool();
    std::lock_guard<std::mutex> lk(park_mutex);
    if (parked.load(std::memory_order_relaxed)) {
        return;
    }
    // 一轮结束：窗口数据随本轮 decode churn 过，落位记录作废。
    prewarm_ready = false;
    prewarm_placed.clear();
    int n_ok = 0;
    for (ggml_backend_buffer_t buf : expert_buffers()) {
        metal_buf_fn fn = lookup_metal_buf_fn(buf, "ggml_backend_metal_buffer_park");
        if (fn && fn(buf)) {
            n_ok++;
        }
    }
    for (auto & st : layers) {
        if (st.enabled) {
            std::lock_guard<std::mutex> state_lock(st.mutex);
            st.dec_warmed_once.store(false, std::memory_order_release);
            st.dec_warmed_wide.store(false, std::memory_order_release);
            st.pf_prev_chunk_freq.clear();
            if (st.manager) {
                st.manager->release_selected(); st.manager->reset_binding();
                handoff_trace.emit("BINDING_RESET", {0, graph_epoch, (int32_t) (&st - layers.data()), 0, "control", 0,
                    "window", st.manager->binding_generation()});
            }
            clear_layer_cache(st);
            st.clear_pf_exclusive_resident();
            st.dec_warmed_once.store(false, std::memory_order_release);
            st.dec_warmed_wide.store(false, std::memory_order_release);
        }
    }
    pf_l0_last_mask.clear();
    pf_htp_shadow.reset();
    pf_ema_htp_ns = 0.0;
    prefill_turn_tokens.store(0, std::memory_order_release);
    protected_layer = -1;
    was_window = false;
    cur_ubatch_tokens = 0;
    invalidate_all_dsp_fastpath();
    parked.store(true, std::memory_order_release);
    moe_log("park expert memory: %d metal buffer(s)", n_ok);
}



void llama_moe_slot_runtime::impl::ensure_unparked() {
    if (!parked.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lk(park_mutex);
    if (!parked.load(std::memory_order_relaxed)) {
        return;
    }
    for (ggml_backend_buffer_t buf : expert_buffers()) {
        metal_buf_fn fn = lookup_metal_buf_fn(buf, "ggml_backend_metal_buffer_unpark");
        if (fn && !fn(buf)) {
            throw std::runtime_error("failed to unpark MoE expert Metal buffer");
        }
    }
    parked.store(false, std::memory_order_release);
    moe_log("unparked expert memory");
}



void llama_moe_slot_runtime::map_custom_slab(
        ggml_tensor * dst,
        const ggml_tensor * ids_unused,
        const ggml_tensor * expert_ids,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    GGML_UNUSED(ids_unused);
    if (ith != 0) return;
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, expert_ids, dst, data->deferred);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    // 这里在**图执行期间**被调用（CPU 自定义 op），所以这段耗时直接落在关键路径上。
    // 每层一次、每 token 40 次，量出来才能知道它是不是瓶颈。
    const int64_t t0 = now_ns();
    // process() 在 first_moe_layer 上会递增 graph_epoch；MAP_BEGIN/END 必须带同一个
    // epoch，否则每 verify 的第一层会被记到上一轮。
    auto * pimpl = data->runtime->pimpl.get();
    const uint64_t epoch = pimpl->graph_epoch + (data->layer == pimpl->first_moe_layer ? 1 : 0);
    const moe_handoff_context map_context = {0, epoch, data->layer, (int32_t) src->ne[1], "graph", 0, "graph"};
    moe_handoff_map_span map_span(&pimpl->handoff_trace, map_context, t0);
    data->runtime->process(data->layer, src, dst, data->deferred);
    const int64_t t1 = now_ns();
    data->runtime->add_process_ns(t1 - t0);
    map_span.finish(t1);
}

void llama_moe_slot_runtime::map_custom_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    auto * pimpl = data->runtime->pimpl.get();
    const uint64_t epoch = pimpl->graph_epoch + (data->layer == pimpl->first_moe_layer ? 1 : 0);
    const moe_handoff_context map_context = {0, epoch, data->layer, (int32_t) a->ne[1], "graph", 0, "graph"};
    moe_handoff_map_span map_span(&pimpl->handoff_trace, map_context, t0);
    data->runtime->process(data->layer, a, dst, data->deferred, b);
    const int64_t t1 = now_ns();
    data->runtime->add_process_ns(t1 - t0);
    map_span.finish(t1);
}

void llama_moe_slot_runtime::map_custom_prefill_a(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, src, dst, /*deferred=*/true, nullptr);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_prefill_a_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, a, dst, /*deferred=*/true, b);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_prefill_b(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(a);
    GGML_UNUSED(b);
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process_prefill_phase_b(data->layer, dst);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_decode_a(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process_decode_phase_a(data->layer, src, dst, nullptr);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_decode_a_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process_decode_phase_a(data->layer, a, dst, b);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_decode_b(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(a);
    GGML_UNUSED(b);
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process_decode_phase_b(data->layer, dst);
    data->runtime->add_process_ns(now_ns() - t0);
}

llama_moe_slot_runtime::llama_moe_slot_runtime(const llama_model & model) :
    momentum_state(std::make_unique<llama_moe::lookahead_momentum_state>()),
    pimpl(std::make_unique<impl>(model)) {
    pimpl->owner_runtime = this;
    for (auto & item : pimpl->userdata) {
        item.runtime = this;
    }
    for (auto & item : pimpl->userdata_deferred) {
        item.runtime = this;
    }
    for (auto & st : pimpl->layers) {
        st.stage2_desc.runtime_ctx = this;
    }
    std::vector<uint8_t> is_full_attn(pimpl->layers.size(), 0);
    for (size_t il = 0; il < pimpl->layers.size(); ++il) {
        is_full_attn[il] = !model.hparams.is_recurrent((uint32_t) il) ? 1 : 0;
    }
    const auto mom_cfg = llama_moe::lookahead_momentum_config::from_env(
        pimpl->env.lookahead_horizon, pimpl->window_max_rows);
    momentum_state->momentum.init(
        (int32_t) pimpl->layers.size(), pimpl->n_expert, is_full_attn, mom_cfg);
    momentum_state->l0_lut.init(
        pimpl->n_expert, (int32_t) model.hparams.n_expert_used,
        llama_moe::l0_lut_prefetch_env_enabled());
    if (pimpl->lookahead.enabled) {
        moe_log("lookahead-momentum: enabled=%d horizons=%d max_rows=%d mem_kib=%.1f | l0-lut: enabled=%d bytes=%zu",
                (int) momentum_state->momentum.enabled(),
                (int) momentum_state->momentum.n_horizons(),
                (int) momentum_state->momentum.max_rows(),
                (double) momentum_state->momentum.memory_bytes() / 1024.0,
                (int) momentum_state->l0_lut.enabled(),
                momentum_state->l0_lut.table_bytes());
    }
}

llama_moe_slot_runtime::~llama_moe_slot_runtime() {
    // Destroy pimpl (stopping worker threads) before reading final stats and freeing momentum_state.
    pimpl.reset();
    if (momentum_state) {
        const auto ms = momentum_state->momentum.snapshot();
        const auto ls = momentum_state->l0_lut.snapshot();
        if (ms.ring_hits > 0 || ms.ring_misses > 0 || ls.lookups > 0 || ls.updates > 0) {
            const uint64_t m_tot = ms.ring_hits + ms.ring_misses;
            moe_log("lookahead-momentum-summary: enabled=%d hits=%llu misses=%llu (hit=%.1f%%) updates=%llu resets=%llu | "
                    "l0-lut: enabled=%d lookups=%llu hits=%llu (cov=%.1f%%) updates=%llu arms=%llu reads=%llu",
                    (int) momentum_state->momentum.enabled(),
                    (unsigned long long) ms.ring_hits,
                    (unsigned long long) ms.ring_misses,
                    m_tot > 0 ? 100.0 * (double) ms.ring_hits / (double) m_tot : 0.0,
                    (unsigned long long) ms.ring_updates,
                    (unsigned long long) ms.ring_resets,
                    (int) momentum_state->l0_lut.enabled(),
                    (unsigned long long) ls.lookups,
                    (unsigned long long) ls.tok_hits,
                    ls.lookups > 0 ? 100.0 * (double) ls.tok_hits / (double) ls.lookups : 0.0,
                    (unsigned long long) ls.updates,
                    (unsigned long long) ls.arms,
                    (unsigned long long) ls.armed_reads);
        }
    }
}

void llama_moe_slot_runtime::discard_deferred() {
    pimpl->abort_all_decode_split();
    for (auto & pending : pimpl->deferred) {
        pending.clear();
    }
    for (auto & pbs : pimpl->phase_b_states) {
        pbs.active = false;
        pbs.has_b  = false;
    }
}

bool llama_moe_slot_runtime::uses_layer(int layer) const {
    return layer >= 0 && layer < (int) pimpl->layers.size() && pimpl->layers[layer].enabled;
}




int llama_moe_slot_runtime::matmul_split() const {
    return pimpl->matmul_split;
}

/// A2 的 phase B 节点：把 slot_ids 拷一份作为输出（这样本节点自然依赖 phase A），
/// 同时依赖前段专家的 matmul 输出 `b` —— 于是调度器会把它排在前段算完之后、
/// 后段 matmul 之前执行。
void llama_moe_slot_runtime::map_custom_deferred(
        ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b,
        int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    GGML_UNUSED(b);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    memcpy(dst->data, a->data, ggml_nbytes(a));
    data->runtime->process_deferred(data->layer);
}

ggml_tensor * llama_moe_slot_runtime::build_deferred_trigger(
        ggml_context * ctx, ggml_tensor * slot_ids, ggml_tensor * dep, int layer) {
    return ggml_map_custom2(ctx, slot_ids, dep, map_custom_deferred, 1, &pimpl->userdata[(size_t) layer]);
}

ggml_tensor * llama_moe_slot_runtime::build_prefill_phase_a(
        ggml_context * ctx, ggml_tensor * expert_ids, int layer) {
    if (!uses_layer(layer)) {
        return expert_ids;
    }
    ggml_tensor * pred = pimpl->lookahead_pending;
    pimpl->lookahead_pending = nullptr;
    if ((pimpl->lookahead.enabled || prefill_prefetch_enabled()) && pred) {
        return ggml_map_custom2(ctx, expert_ids, pred, map_custom_prefill_a_lookahead, 1, &pimpl->userdata[(size_t) layer]);
    }
    return ggml_map_custom1(ctx, expert_ids, map_custom_prefill_a, 1, &pimpl->userdata[(size_t) layer]);
}

ggml_tensor * llama_moe_slot_runtime::build_prefill_phase_b(
        ggml_context * ctx, ggml_tensor * ids_a, ggml_tensor * dep, int layer) {
    return ggml_map_custom2(ctx, ids_a, dep, map_custom_prefill_b, 1, &pimpl->userdata[(size_t) layer]);
}

void llama_moe_slot_runtime::process_prefill_phase_b(int layer, ggml_tensor * ids_b) {
    if (layer < 0 || layer >= (int) pimpl->layers.size()) {
        return;
    }
    if (pimpl->has_step_error()) {
        const size_t n = (size_t) ids_b->ne[0] * (size_t) ids_b->ne[1];
        std::vector<int32_t> empty_ids(n, -1);
        pimpl->write_i32_ids(ids_b, empty_ids);
        if ((size_t) layer < pimpl->phase_b_states.size()) {
            pimpl->phase_b_states[(size_t) layer].active = false;
            pimpl->phase_b_states[(size_t) layer].has_b  = false;
        }
        return;
    }
    if ((size_t) layer >= pimpl->phase_b_states.size() || !pimpl->phase_b_states[(size_t) layer].active) {
        const size_t n = (size_t) ids_b->ne[0] * (size_t) ids_b->ne[1];
        std::vector<int32_t> empty_ids(n, -1);
        pimpl->write_i32_ids(ids_b, empty_ids);
        return;
    }
    auto & pbs = pimpl->phase_b_states[(size_t) layer];
    auto & state = pimpl->layers[(size_t) layer];
    if (pbs.has_b) {
        const int64_t tw0 = now_ns();
        auto & bp = pimpl->bank_pf[layer & 1];
        std::unique_lock<std::mutex> lk(pimpl->prefill_pf_mtx);
        pimpl->prefill_pf_cv.wait(lk, [&]() {
            return bp.layer != layer || bp.complete || pimpl->prefill_pf_stop_flag;
        });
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

void llama_moe_slot_runtime::add_process_ns(int64_t ns) {
    pimpl->process_ns.fetch_add(ns, std::memory_order_relaxed);
}

bool llama_moe_slot_runtime::lookahead_prefetch_enabled() const {
    return pimpl->effective_lookahead_depth() > 0;
}

bool llama_moe_slot_runtime::lookahead_momentum_enabled() const {
    return momentum_state && momentum_state->momentum.enabled();
}

bool llama_moe_slot_runtime::prefill_prefetch_enabled() const {
    return pimpl->prefill_pf_active();
}

bool llama_moe_slot_runtime::prefill_split_overlap_enabled() const {
    return pimpl->prefill_split_active();
}

int llama_moe_slot_runtime::prefill_prefetch_all_rows_for_chunk() const {
    return pimpl->prefill_prefetch_all_rows_effective();
}

int llama_moe_slot_runtime::prefill_prefetch_topk_for_chunk(int32_t n_rows, int32_t n_expert_used) const {
    return pimpl->prefill_prefetch_topk_effective(n_rows, n_expert_used);
}

bool llama_moe_slot_runtime::prefill_adaptive_io_enabled() const {
    return pimpl->env.prefill_adaptive_io;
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
    int32_t eff_w = st.window_width > 0 ? st.window_width : decode_window;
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
    int32_t eff_w = st.window_width > 0 ? st.window_width : decode_window;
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

bool llama_moe_slot_runtime::impl::decode_split_layer_enabled(int layer, int n_rows) const {
    if (layer < 0 || layer >= (int) layers.size()) {
        return false;
    }
    const auto & st = layers[(size_t) layer];
    if (!st.enabled) {
        return false;
    }
    const bool phase_window = decode_window > 0 && n_rows > 0 && n_rows <= window_max_rows;
    if (!phase_window) {
        return false;
    }
    const bool includes_pf = (st.window_width > 0);
    int32_t eff_w = includes_pf ? st.window_width : decode_window;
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

bool llama_moe_slot_runtime::decode_split_overlap_enabled(int layer, int n_rows) const {
    return pimpl->decode_split_layer_enabled(layer, n_rows);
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
            for (const auto & item : ds.pending) {
                if (item.slot >= 0 && (size_t) item.slot < state.slot_to_expert.size() &&
                    state.slot_to_expert[(size_t) item.slot] == kSlotPending) {
                    clear_legacy_pf_fresh(state, item.slot, false);
                    state.slot_to_expert[(size_t) item.slot] = kSlotFree;
                }
                if (item.expert >= 0 && (size_t) item.expert < state.expert_to_slot.size() &&
                    state.expert_to_slot[(size_t) item.expert] == item.slot) {
                    state.expert_to_slot[(size_t) item.expert] = kSlotFree;
                    mark_stage2_table_dirty(state);
                }
            }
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

void llama_moe_slot_runtime::prefetch_first_layer(int n_rows) {
    if (pimpl && pimpl->full_resident_identity_active.load(std::memory_order_acquire)) {
        return;
    }
    if (n_rows <= lookahead_prefetch_max_rows() || !pimpl->prefill_pf_active()) {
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
        pimpl->prealloc_pf_delta_pool_async();
    }
    pimpl->prefill_pf_submit(l0, std::move(pf_all));
    pimpl->prefill_pf_first_layer_primed = true;
}

void llama_moe_slot_runtime::cancel_first_layer_prefetch() {
    pimpl->prefill_pf_drain(true);
    pimpl->join_pf_delta_prealloc(/*cancel=*/true);
    pimpl->prefill_pf_first_layer_primed = false;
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
        st.stage2_hot.load(std::memory_order_acquire) ||
        (pimpl->env.dsp_slot_map_stage2 && pimpl->env.dsp_slot_map_stage2_streak == 0)) {
        return false;
    }
    // Keep L0 LUT prefetch OFF at high decode windows (W >= 192 or L0 residency >= 85%)
    // for zero regression on warm/high-residency regimes.
    const int32_t eff_w = st.window_width > 0 ? st.window_width : pimpl->decode_window;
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
        pimpl->n_expert, /*far_horizon=*/false, pred);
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

int llama_moe_slot_runtime::lookahead_prefetch_depth() const {
    // Keep graph lookahead_pred shape constant at configured depth whenever
    // lookahead is active (>0) so adaptive depth transitions like 16 <-> 4
    // take effect via zero-rebuild rank slicing in process() without graph
    // recompilation. Only >0 <-> 0 toggles the graph topology.
    return (pimpl->lookahead.enabled && pimpl->effective_lookahead_depth() > 0)
        ? (int) pimpl->lookahead.depth
        : 0;
}

/// 跨层流水 horizon：一次性把接下来 horizon 层的 gate 都算出来（都用当前层的
/// attn_post_norm 当 hidden 的近似），于是读盘可以提前 horizon 层发起。
/// **默认 2**；1 = 旧行为；上限 8（再多预测精度会崩，见 exps/pipe-in-layer 的 recall(k)）。
int llama_moe_slot_runtime::lookahead_horizon() const {
    // 这里**直接给值**，不再看 pimpl->lookahead.enabled。
    //
    // 原因（2026-11-05 由独立评审纠正过一次）：**在启用预取且 depth 有效时**，
    // `enabled` 在构造期就由 init() → set_depth() 置 true（见 `:424` → `:451`），
    // 建图时早已是 true；env 关掉预取、或 bank 太小导致 depth 归一化为 0 时才是 false。
    // 而唯一调用方 qwen35moe 外层已经用 `lookahead_prefetch_enabled()`（= 同一个 enabled）
    // 闸过一遍：它为 false 时**一块预测都不建**。所以原来的 `if (!enabled) return 1;`
    // 在可达路径上不可达，删掉它是去冗余检查，**不是** bug 修复 —— 曾一度误当成
    // 「horizon 从未生效」的证据，已更正（exps/pipe-in-layer-20261105/README.md §3.33）。
    // 保留这条约束的语义：建不建块由调用方判，这里只负责给值。
    return pimpl->env.lookahead_horizon;
}

// Opt-in: speculative verification can overlap next-layer expert I/O too.
// Clamp to the established window capacity so prefill stays on its shared bank.
int llama_moe_slot_runtime::lookahead_prefetch_max_rows() const {
    const int requested = pimpl->env.prefetch_max_rows;
    const int capacity = pimpl->direct_prefetch ? 8 : (int) pimpl->window_max_rows;
    return std::max(1, std::min(requested, capacity));
}

int llama_moe_slot_runtime::decode_window() const {
    return (int) pimpl->decode_window;
}

int llama_moe_slot_runtime::window_max_rows() const {
    return (int) pimpl->window_max_rows;
}

uint64_t llama_moe_slot_runtime::window_generation() const {
    return pimpl->window_generation;
}

int64_t llama_moe_slot_runtime::total_unique() const {
    return pimpl->unique_sum.load(std::memory_order_relaxed);
}

int64_t llama_moe_slot_runtime::total_miss() const {
    return (int64_t) pimpl->stats.n_miss.load(std::memory_order_relaxed);
}

int64_t llama_moe_slot_runtime::total_demand_miss() const {
    return (int64_t) pimpl->demand_miss_sum.load(std::memory_order_relaxed);
}

int64_t llama_moe_slot_runtime::total_wait_ns() const {
    return pimpl->install_ns.load(std::memory_order_relaxed) +
           pimpl->lookahead.n_wait_ns.load(std::memory_order_relaxed);
}

int64_t llama_moe_slot_runtime::total_pread_bytes() const {
    return (int64_t) pimpl->stats.n_bytes.load(std::memory_order_relaxed);
}

size_t llama_moe_slot_runtime::pool_bytes() const {
    if (pimpl->global_slots) {
        std::lock_guard<std::mutex> lock(pimpl->packed_mutex);
        return pimpl->packed_chunks.size() * pimpl->packed_chunk_bytes;
    }
    size_t n = 0;
    for (const auto & a : pimpl->fallback_pool) if (a) n += a->bytes;
    for (const auto & a : pimpl->fallback_active) if (a) n += a->bytes;
    return n;
}

size_t llama_moe_slot_runtime::pressure_full_bytes() const {
    if (pimpl->global_slots) return pimpl->packed_limit * pimpl->packed_chunk_bytes;
    return pimpl->pressure_full_bytes;
}

bool llama_moe_slot_runtime::decode_in_flight() const {
    return pimpl->decode_active.load(std::memory_order_relaxed) != 0;
}

int64_t llama_moe_slot_runtime::pressure_step(int32_t low_mb, int32_t high_mb,
                                               int32_t need_mb, int32_t cooldown_ms) {
    return pimpl->pressure_step(low_mb, high_mb, need_mb, cooldown_ms);
}

bool llama_moe_slot_runtime::progressive_boot_pending() const {
    return pimpl->progressive_boot_pending();
}

int64_t llama_moe_slot_runtime::progressive_boot_step(int32_t max_chunks, int32_t max_ms) {
    return pimpl->progressive_boot_step(max_chunks, max_ms);
}

size_t llama_moe_slot_runtime::release_window_slabs(size_t target_bytes) {
    if (pimpl->env.k8_view) {
        moe_log("K8-view MVP: release_window_slabs rejected（K8 层不支持 release）");
        return 0;
    }
    pimpl->abort_all_decode_split();
    return pimpl->release_window_slabs(target_bytes);
}

size_t llama_moe_slot_runtime::restore_window_slabs(size_t target_bytes) {
    if (pimpl->env.k8_view) {
        moe_log("K8-view MVP: restore_window_slabs rejected（K8 层不支持 restore）");
        return 0;
    }
    return pimpl->restore_window_slabs(target_bytes);
}

size_t llama_moe_slot_runtime::decode_window_bytes() const {
    return pimpl->window_bytes;
}

bool llama_moe_slot_runtime::chunk_paging_enabled() const {
    return pimpl->chunk_paging;
}

bool llama_moe_slot_runtime::chunk_paging_needs_tick() const {
    return pimpl->chunk_paging_needs_tick();
}

int64_t llama_moe_slot_runtime::chunk_paging_tick(int64_t sync_us) {
    return pimpl->chunk_paging_tick(sync_us);
}

size_t llama_moe_slot_runtime::chunk_paging_mapped_bytes() const {
    if (pimpl->direct_buft) {
        std::lock_guard<std::mutex> lock(pimpl->packed_mutex);
        return pimpl->packed_chunks.size() * pimpl->packed_chunk_bytes;
    }
    // Quarantined payload remains mapped even after the window switches to the bank,
    // so it must stay visible after chunk_paging is cleared and the mapped ledger
    // is reset. The non-quarantined mapped ledger is only valid while paging is on;
    // when paging was never enabled both terms are zero.
    return (pimpl->chunk_paging ? pimpl->chunk_paging_mapped_bytes : 0) +
           pimpl->paging_quarantined_bytes;
}

int32_t llama_moe_slot_runtime::chunk_paging_resident_chunks() const {
    if (pimpl->global_slots) {
        std::lock_guard<std::mutex> lock(pimpl->packed_mutex);
        return (int32_t) pimpl->global_slots->size();
    }
    // 契约（include/llama.h）：未启用 paging 返回 -1（0 是"paging 开但 0 常驻"）。
    return pimpl->pager ? pimpl->pager->resident_chunks() : -1;
}

uint64_t llama_moe_slot_runtime::layer_generation(int32_t layer) const {
    if (layer < 0 || (size_t) layer >= pimpl->layer_generation.size()) {
        return 0;
    }
    return pimpl->layer_generation[(size_t) layer];
}

int32_t llama_moe_slot_runtime::layer_cached_experts(int32_t layer) const {
    if (layer < 0 || (size_t) layer >= pimpl->layers.size()) {
        return -1;
    }
    const auto & st = pimpl->layers[(size_t) layer];
    if (!st.enabled) {
        return -1;
    }
    int32_t n = 0;
    for (int32_t slot : st.expert_to_slot) {
        if (slot != kSlotFree) {
            ++n;
        }
    }
    return n;
}

uint64_t llama_moe_slot_runtime::layer_cache_digest(int32_t layer) const {
    if (layer < 0 || (size_t) layer >= pimpl->layers.size()) return 0;
    const auto & st = pimpl->layers[(size_t) layer];
    if (!st.enabled || st.dec_bindings.empty()) return 0;
    uint64_t h = 1469598103934665603ull;
    for (size_t si = 0; si < st.expert_to_slot.size(); ++si) {
        const int32_t slot = st.expert_to_slot[si];
        if (slot == kSlotFree) continue;
        for (const auto & b : st.dec_bindings) {
            const ggml_tensor * t = b.tensor;
            if (!t || !t->data || !t->buffer || !b.entry ||
                !ggml_backend_buffer_is_host_addressable(t->buffer)) return 0;
            if (slot < 0 || slot >= t->ne[2]) return 0;
            const size_t bytes = b.entry->bytes_per_expert;
            const size_t off = (size_t) slot * bytes;
            if (off + bytes > ggml_nbytes(t)) return 0;
            const uint8_t * p = (const uint8_t *) t->data + off;
            for (size_t i = 0; i < bytes; ++i) {
                h ^= p[i];
                h *= 1099511628211ull;
            }
        }
    }
    return h == 0 ? 1 : h;
}

namespace {

bool stage2_miss_trampoline(
        void *                     runtime_ctx,
        int32_t                    layer,
        const struct ggml_tensor * expert_ids,
        struct ggml_tensor *       slot_ids) {
    auto * rt = static_cast<llama_moe_slot_runtime *>(runtime_ctx);
    if (!rt || !expert_ids || !slot_ids) {
        return false;
    }
    try {
        const int64_t t0 = now_ns();
        rt->process(layer, expert_ids, slot_ids, /*deferred=*/false, /*lookahead_pred=*/nullptr);
        rt->add_process_ns(now_ns() - t0);
        return true;
    } catch (const std::exception & e) {
        moe_log("dsp-slot-stage2: miss handler exception at layer=%d: %s", (int) layer, e.what());
        return false;
    } catch (...) {
        moe_log("dsp-slot-stage2: miss handler unknown exception at layer=%d", (int) layer);
        return false;
    }
}

void map_custom_stage2_cpu_fallback(
        struct ggml_tensor * dst,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * desc = static_cast<ggml_hexagon_moe_slot_map_desc *>(userdata);
    if (!desc || !desc->runtime_ctx || !dst || !dst->src[1]) {
        return;
    }
    auto * rt = static_cast<llama_moe_slot_runtime *>(desc->runtime_ctx);
    const int64_t t0 = now_ns();
    rt->process(desc->layer, dst->src[1], dst, /*deferred=*/false, /*lookahead_pred=*/nullptr);
    rt->add_process_ns(now_ns() - t0);
}

} // namespace

void llama_moe_slot_runtime::impl::init_dsp_slot_tables() {
    const bool had_s2 = (stage2_n_tables > 0);
    invalidate_all_dsp_fastpath();
    for (auto & st : layers) {
        st.dsp_slot_table    = nullptr;
        st.stage2_slot_table = nullptr;
        st.stage2_hit_log    = nullptr;
        st.stage2_table_dirty.store(true, std::memory_order_release);
        st.stage2_desc = {};
    }
    dsp_slot_buf.reset();
    dsp_slot_ctx.reset();
    stage2_max_ids  = 0;
    stage2_n_tables = 0;

    const bool want_s1 = env.dsp_slot_fastpath;
    const bool want_s2 = env.dsp_slot_map_stage2;
    if ((!want_s1 && !want_s2) || decode_window <= 0 || n_expert <= 0 ||
        shared_decode_cache || direct_buft || matmul_split > 0) {
        if (had_s2) {
            dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
        }
        return;
    }

    const int32_t n_used = std::max<int32_t>(1, (int32_t) model.hparams.n_expert_used);
    const int32_t max_rows = std::max<int32_t>(1, window_max_rows);
    const int32_t max_ids = std::min<int32_t>(k_stage2_max_hit_log_ids, n_used * max_rows);

    size_t n_s1 = 0;
    size_t n_s2 = 0;
    ggml_backend_buffer_type_t target_buft = nullptr;
    for (const auto & st : layers) {
        if (!st.enabled || st.window_width <= 0 || st.dec_bindings.empty()) {
            continue;
        }
        const auto * wt = st.dec_bindings.front().tensor;
        if (!wt || !wt->buffer) {
            continue;
        }
        const bool e_s1 = want_s1 && st.window_width >= n_expert;
        const bool e_s2 = want_s2 && st.window_width > 0 && st.window_width <= INT16_MAX && max_ids > 0;
        if (!e_s1 && !e_s2) {
            continue;
        }
        if (!target_buft) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(wt->buffer);
            ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
            target_buft = dev ? ggml_backend_dev_buffer_type(dev) : buft;
        }
        if (e_s1) ++n_s1;
        if (e_s2) ++n_s2;
    }
    if ((n_s1 == 0 && n_s2 == 0) || !target_buft) {
        if (had_s2) {
            dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
        }
        return;
    }

    const size_t n_tensors = n_s1 + n_s2 * 2 + 4;
    dsp_slot_ctx.reset(ggml_init({ggml_tensor_overhead() * n_tensors, nullptr, true}));
    if (!dsp_slot_ctx) {
        if (had_s2) {
            dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
        }
        return;
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        auto & st = layers[il];
        if (!st.enabled || st.window_width <= 0 || st.dec_bindings.empty()) {
            continue;
        }
        const auto * wt = st.dec_bindings.front().tensor;
        if (!wt || !wt->buffer) {
            continue;
        }
        if (want_s1 && st.window_width >= n_expert) {
            ggml_tensor * tbl = ggml_new_tensor_2d(dsp_slot_ctx.get(), GGML_TYPE_I32, 1, n_expert);
            ggml_format_name(tbl, "moe_dsp_slot_table.%zu", il);
            st.dsp_slot_table = tbl;
        }
        if (want_s2 && st.window_width > 0 && st.window_width <= INT16_MAX && max_ids > 0) {
            ggml_tensor * tbl16 = ggml_new_tensor_1d(dsp_slot_ctx.get(), GGML_TYPE_I16, n_expert);
            ggml_format_name(tbl16, "moe_dsp_slot_table16.%zu", il);
            ggml_tensor * hlog  = ggml_new_tensor_1d(dsp_slot_ctx.get(), GGML_TYPE_I32, max_ids);
            ggml_format_name(hlog, "moe_dsp_hit_log.%zu", il);
            st.stage2_slot_table = tbl16;
            st.stage2_hit_log    = hlog;
            st.stage2_desc.magic       = GGML_HEXAGON_MOE_SLOT_MAP_MAGIC;
            st.stage2_desc.layer       = (int32_t) il;
            st.stage2_desc.n_slots     = (uint32_t) st.window_width;
            st.stage2_desc.reserved    = 0;
            st.stage2_desc.runtime_ctx = owner_runtime;
            st.stage2_desc.on_miss     = &stage2_miss_trampoline;
            st.stage2_table_dirty.store(true, std::memory_order_release);
        }
    }
    dsp_slot_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(dsp_slot_ctx.get(), target_buft));
    if (!dsp_slot_buf) {
        invalidate_all_dsp_fastpath();
        for (auto & st : layers) {
            st.dsp_slot_table    = nullptr;
            st.stage2_slot_table = nullptr;
            st.stage2_hit_log    = nullptr;
            st.stage2_desc       = {};
        }
        dsp_slot_ctx.reset();
        if (had_s2) {
            dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
        }
        return;
    }
    std::vector<int32_t> init_neg32((size_t) std::max(n_expert, max_ids), -1);
    std::vector<int16_t> init_neg16((size_t) n_expert, (int16_t) -1);
    for (auto & st : layers) {
        if (st.dsp_slot_table) {
            ggml_backend_tensor_set(st.dsp_slot_table, init_neg32.data(), 0,
                                    (size_t) n_expert * sizeof(int32_t));
        }
        if (st.stage2_slot_table) {
            ggml_backend_tensor_set(st.stage2_slot_table, init_neg16.data(), 0,
                                    (size_t) n_expert * sizeof(int16_t));
        }
        if (st.stage2_hit_log) {
            ggml_backend_tensor_set(st.stage2_hit_log, init_neg32.data(), 0,
                                    (size_t) max_ids * sizeof(int32_t));
        }
    }
    stage2_max_ids  = max_ids;
    stage2_n_tables = (int32_t) n_s2;
    dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
    if (n_s1 > 0) {
        moe_log("dsp-slot-fastpath: allocated %zu per-layer I32 slot table(s) (%zu KiB total)",
                n_s1, (n_s1 * (size_t) n_expert * sizeof(int32_t) + 1023) / 1024);
    }
    if (n_s2 > 0) {
        moe_log("dsp-slot-stage2: allocated %zu per-layer I16 slot table(s) + hit logs (max_ids=%d, %zu KiB total)",
                n_s2, (int) max_ids,
                (n_s2 * ((size_t) n_expert * sizeof(int16_t) + (size_t) max_ids * sizeof(int32_t)) + 1023) / 1024);
    }
}

void llama_moe_slot_runtime::impl::sync_stage2_slot_table_locked(layer_state & st) {
    if (!st.stage2_slot_table || n_expert <= 0) {
        return;
    }
    // Clear dirty BEFORE scanning while st.mutex is held so any concurrent
    // lock-free dirty mark cannot be lost after the snapshot is taken.
    st.stage2_table_dirty.store(false, std::memory_order_relaxed);
    int16_t stack_buf[512];
    std::vector<int16_t> heap_buf;
    int16_t * tmp = stack_buf;
    if ((size_t) n_expert > sizeof(stack_buf) / sizeof(stack_buf[0])) {
        heap_buf.resize((size_t) n_expert);
        tmp = heap_buf.data();
    }
    const int32_t win_w = st.window_width;
    for (int32_t e = 0; e < n_expert; ++e) {
        int32_t s = -1;
        if (st.manager) {
            s = st.manager->resident_slot(e);
        } else if ((size_t) e < st.expert_to_slot.size()) {
            s = st.expert_to_slot[(size_t) e];
        }
        if (s >= 0 && s < win_w && s <= INT16_MAX && st.window_slot_backed(s)) {
            tmp[e] = (int16_t) s;
        } else {
            tmp[e] = (int16_t) -1;
        }
    }
    ggml_backend_tensor_set(st.stage2_slot_table, tmp, 0, (size_t) n_expert * sizeof(int16_t));
}

void llama_moe_slot_runtime::impl::mark_stage2_table_dirty(layer_state & st) {
    if (st.stage2_slot_table) {
        st.stage2_table_dirty.store(true, std::memory_order_release);
    }
}

void llama_moe_slot_runtime::impl::mark_all_stage2_tables_dirty() {
    for (auto & st : layers) {
        if (st.stage2_slot_table) {
            st.stage2_table_dirty.store(true, std::memory_order_release);
        }
    }
}

void llama_moe_slot_runtime::impl::release_protected_layer_locked() {
    if (protected_layer >= 0 && protected_layer < (int) layers.size()) {
        auto & previous = layers[(size_t) protected_layer];
        std::lock_guard<std::mutex> release(previous.mutex);
        if (previous.manager) {
            previous.manager->release_selected();
        } else {
            std::fill(previous.protected_experts.begin(), previous.protected_experts.end(), 0);
        }
        protected_layer = -1;
    }
}

void llama_moe_slot_runtime::impl::invalidate_dsp_fastpath_layer(layer_state & st) {
    bool changed = st.dsp_fastpath_ready.exchange(false, std::memory_order_acq_rel);
    if (st.full_resident_identity_ready.exchange(false, std::memory_order_acq_rel)) {
        changed = true;
    }
    if (full_resident_identity_active.exchange(false, std::memory_order_acq_rel)) {
        changed = true;
    }
    if (st.stage2_hot.exchange(false, std::memory_order_acq_rel)) {
        changed = true;
    }
    st.stage2_want_hot.store(false, std::memory_order_release);
    st.stage2_hit_streak  = 0;
    st.stage2_miss_streak = 0;
    if (changed) {
        dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
    }
    mark_stage2_table_dirty(st);
}

void llama_moe_slot_runtime::impl::invalidate_all_dsp_fastpath() {
    bool any = full_resident_identity_active.exchange(false, std::memory_order_acq_rel);
    for (auto & st : layers) {
        if (st.dsp_fastpath_ready.exchange(false, std::memory_order_acq_rel)) {
            any = true;
        }
        if (st.full_resident_identity_ready.exchange(false, std::memory_order_acq_rel)) {
            any = true;
        }
        if (st.stage2_hot.exchange(false, std::memory_order_acq_rel)) {
            any = true;
        }
        st.stage2_want_hot.store(false, std::memory_order_release);
        st.stage2_hit_streak  = 0;
        st.stage2_miss_streak = 0;
        mark_stage2_table_dirty(st);
    }
    stage2_flip_pending.store(false, std::memory_order_release);
    if (any) {
        dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
    }
}

llama_moe::startup_preload_mode llama_moe_slot_runtime::impl::plan_startup_preload(
        std::vector<size_t> & out_eligible_layers) const {
    llama_moe::full_resident_runtime_desc rt{};
    rt.dsp_slot_fastpath        = env.dsp_slot_fastpath;
    rt.decode_window            = decode_window;
    rt.n_expert                 = n_expert;
    rt.shared_decode_cache      = (shared_decode_cache != nullptr);
    rt.direct_buft              = (direct_buft != nullptr);
    rt.matmul_split             = matmul_split;
    rt.chunk_paging             = chunk_paging;
    rt.chunk_pool_shared        = chunk_pool_share_slots || chunk_paging_pool_chunks_eff > 0;
    rt.progressive_boot_pending = progressive_boot.pending();
    rt.phase_reuse              = model.moe_phase_reuse();
    rt.verify_slot              = env.verify_slot;
    rt.first_moe_layer          = first_moe_layer;
    rt.has_k8_split             = has_k8_split();
    rt.k8_view                  = env.k8_view;
    rt.no_alloc                 = model.hparams.no_alloc;

    if (!llama_moe::runtime_allows_full_resident_preload(rt) || rt.progressive_boot_pending) {
        out_eligible_layers.clear();
        return llama_moe::startup_preload_mode::none;
    }

    std::vector<llama_moe::full_resident_layer_desc> descs(layers.size());
    std::unordered_set<const void *> seen_bases;
    for (size_t il = 0; il < layers.size(); ++il) {
        const auto & st = layers[il];
        auto & d = descs[il];
        d.enabled            = st.enabled;
        d.slab_released      = st.slab_released;
        d.is_chunk_paged     = chunk_paging && pager && chunk_paging_pl(il) >= 0;
        d.uses_shared_chunks = st.shared_binding_base != 0;
        d.has_dsp_slot_table = st.dsp_slot_table != nullptr;
        d.dec_overlaps_pf    = st.dec_overlaps_prefill;
        d.k8_missing         = st.k8_missing;
        d.window_start       = st.window_start;
        d.window_width       = st.window_width;
        if (!st.enabled) {
            continue;
        }

        bool valid = !st.dec_bindings.empty() &&
                     st.dec_bindings.size() == st.bindings.size() &&
                     st.slot_to_expert.size() >= (size_t) n_expert &&
                     st.slot_age.size() >= (size_t) n_expert &&
                     st.expert_to_slot.size() >= (size_t) n_expert;

        if (valid && st.tiled.index && !st.tiled.index->materialized.empty()) {
            if (st.tiled.index->materialized.size() < (size_t) n_expert) {
                valid = false;
            } else {
                for (int32_t pos = 0; pos < n_expert; ++pos) {
                    if (!st.tiled.index->materialized[(size_t) pos]) {
                        valid = false;
                        break;
                    }
                }
            }
        }

        int32_t backed_slots = 0;
        if (valid && d.is_chunk_paged) {
            const bool arena_ok = il < window_arenas.size() && window_arenas[il] != nullptr &&
                                  st.k8_group_width > 0 && st.k8_backings == k8_backings && k8_backings >= 2 &&
                                  window_arenas[il]->k8_entries.size() == st.dec_bindings.size();
            if (!arena_ok) {
                valid = false;
            } else {
                const auto & k8_entries = window_arenas[il]->k8_entries;
                int32_t min_backed = INT32_MAX;
                for (const auto & ke : k8_entries) {
                    if (ke.il != il || ke.peers.size() != (size_t) k8_backings) {
                        valid = false;
                        break;
                    }
                    int64_t sum_slots = 0;
                    for (const ggml_tensor * peer : ke.peers) {
                        if (!peer || !peer->data || !peer->buffer || peer->ne[2] != st.k8_group_width) {
                            valid = false;
                            break;
                        }
                        sum_slots += peer->ne[2];
                    }
                    if (!valid) {
                        break;
                    }
                    min_backed = std::min<int32_t>(min_backed, (int32_t) std::min<int64_t>(sum_slots, INT32_MAX));
                }
                if (valid && !k8_entries.empty()) {
                    for (const ggml_tensor * peer : k8_entries[0].peers) {
                        if (!seen_bases.insert(peer->data).second) {
                            valid = false;
                            break;
                        }
                    }
                }
                if (valid) {
                    backed_slots = min_backed == INT32_MAX ? 0 : min_backed;
                }
            }
        } else if (valid) {
            int32_t min_ne2 = INT32_MAX;
            for (const auto & b : st.dec_bindings) {
                if (!b.tensor || !b.tensor->data || b.tensor->ne[2] < n_expert) {
                    valid = false;
                    break;
                }
                min_ne2 = std::min<int32_t>(min_ne2, (int32_t) std::min<int64_t>(b.tensor->ne[2], INT32_MAX));
            }
            if (valid && !seen_bases.insert(st.dec_bindings[0].tensor->data).second) {
                valid = false;
            }
            if (valid) {
                backed_slots = min_ne2 == INT32_MAX ? 0 : min_ne2;
            }
        }
        d.backed_slots   = backed_slots;
        d.bindings_valid = valid;
    }

    return llama_moe::decide_startup_preload(rt, descs, out_eligible_layers);
}

bool llama_moe_slot_runtime::impl::can_full_resident_identity() const {
    std::vector<size_t> eligible;
    return plan_startup_preload(eligible) == llama_moe::startup_preload_mode::full_resident_identity;
}

bool llama_moe_slot_runtime::impl::try_preload_full_resident_identity() {
    std::vector<size_t> eligible_layers;
    const auto mode = plan_startup_preload(eligible_layers);
    if (mode == llama_moe::startup_preload_mode::none || eligible_layers.empty()) {
        return false;
    }
    const bool enable_identity_bypass =
        mode == llama_moe::startup_preload_mode::full_resident_identity;
    const int64_t t0 = now_ns();
    size_t total_bytes = 0;
    int n_layers_loaded = 0;
    int n_enabled_total = 0;
    for (const auto & st : layers) {
        if (st.enabled) {
            ++n_enabled_total;
        }
    }

    std::vector<int32_t> id_table((size_t) n_expert);
    for (int32_t e = 0; e < n_expert; ++e) {
        id_table[(size_t) e] = e;
    }

    auto rollback_all = [&]() {
        invalidate_all_dsp_fastpath();
        for (size_t il : eligible_layers) {
            auto & st = layers[il];
            if (!st.enabled) {
                continue;
            }
            std::lock_guard<std::mutex> lk(st.mutex);
            if (st.manager) {
                st.manager->release_selected();
                st.manager->reset_binding();
            }
            clear_layer_cache(st);
            st.dec_warmed_once.store(false, std::memory_order_release);
            st.dec_warmed_wide.store(false, std::memory_order_release);
        }
    };

    for (size_t il : eligible_layers) {
        auto & st = layers[il];
        if (!st.enabled || st.dec_warmed_wide.load(std::memory_order_acquire)) {
            continue;
        }
        std::vector<pending_install> pending;
        pending.reserve((size_t) n_expert);
        std::vector<llama_moe::slot_manager::ticket> tickets;

        if (st.manager) {
            tickets.reserve((size_t) n_expert);
            bool acquire_ok = true;
            {
                std::lock_guard<std::mutex> lk(st.mutex);
                for (int32_t e = 0; e < n_expert; ++e) {
                    const auto r = st.manager->acquire(e, {0, 0}, llama_moe::slot_manager::origin::prewarm, false);
                    if (!r.owner || r.request.slot != e) {
                        if (r.owner && st.manager->lookup(r.request.expert).state == llama_moe::slot_manager::phase::loading) {
                            const auto ctx = handoff_request({0, 0, (int32_t) il, 0, "prewarm", 0, "window"}, r.request);
                            finish_managed(st, r.request, ctx, false, nullptr);
                        }
                        for (const auto & prev : tickets) {
                            if (st.manager->lookup(prev.expert).state == llama_moe::slot_manager::phase::loading) {
                                const auto ctx = handoff_request({0, 0, (int32_t) il, 0, "prewarm", 0, "window"}, prev);
                                finish_managed(st, prev, ctx, false, nullptr);
                            }
                        }
                        st.manager->release_selected();
                        st.manager->reset_binding();
                        acquire_ok = false;
                        break;
                    }
                    tickets.push_back(r.request);
                    pending.push_back({ e, e, r.request, 0 });
                }
            }
            if (!acquire_ok) {
                rollback_all();
                return false;
            }
        } else {
            for (int32_t e = 0; e < n_expert; ++e) {
                pending.push_back({ e, e, {}, 0 });
            }
        }

        try {
            install_pending(st, pending, /*window_mode=*/true);
        } catch (...) {
            if (st.manager) {
                const auto err = std::current_exception();
                std::lock_guard<std::mutex> lk(st.mutex);
                for (const auto & req : tickets) {
                    if (st.manager->lookup(req.expert).state == llama_moe::slot_manager::phase::loading) {
                        const auto ctx = handoff_request({0, 0, (int32_t) il, 0, "prewarm", 0, "window"}, req);
                        finish_managed(st, req, ctx, false, err);
                    }
                }
            }
            rollback_all();
            throw;
        }

        {
            std::lock_guard<std::mutex> lk(st.mutex);
            if (st.manager) {
                for (const auto & req : tickets) {
                    if (st.manager->lookup(req.expert).state == llama_moe::slot_manager::phase::loading) {
                        const auto ctx = handoff_request({0, 0, (int32_t) il, 0, "prewarm", 0, "window"}, req);
                        finish_managed(st, req, ctx, true, nullptr);
                    }
                }
            } else {
                for (int32_t e = 0; e < n_expert; ++e) {
                    st.expert_to_slot[(size_t) e] = e;
                    st.slot_to_expert[(size_t) e] = e;
                    st.slot_age[(size_t) e] = st.touch_age();
                }
            }
            if (st.dsp_slot_table) {
                ggml_backend_tensor_set(st.dsp_slot_table, id_table.data(), 0,
                                        (size_t) n_expert * sizeof(int32_t));
                st.dsp_fastpath_ready.store(true, std::memory_order_release);
            }
            if (enable_identity_bypass) {
                st.full_resident_identity_ready.store(true, std::memory_order_release);
            }
            st.dec_warmed_once.store(true, std::memory_order_release);
            st.dec_warmed_wide.store(true, std::memory_order_release);
            mark_stage2_table_dirty(st);
        }
        total_bytes += layer_expert_bytes(st) * (size_t) n_expert;
        ++n_layers_loaded;
    }

    if (n_layers_loaded == 0) {
        return false;
    }

    if (enable_identity_bypass) {
        full_resident_identity_active.store(true, std::memory_order_release);
        was_window.store(true, std::memory_order_release);
        prewarm_ready = true;
    }
    dsp_fastpath_gen.fetch_add(1, std::memory_order_release);

    const double ms = (double) (now_ns() - t0) / 1e6;
    const double mib = (double) total_bytes / (1024.0 * 1024.0);
    const double bw = ms > 0.0 ? mib / (ms / 1000.0) : 0.0;
    if (enable_identity_bypass) {
        moe_log("full-resident-identity: preloaded %d layers x %d experts (%.1f MiB in %.0f ms, %.1f MiB/s, chunk_paging=%d) — 1-split bypass active",
                n_layers_loaded, (int) n_expert, mib, ms, bw, chunk_paging ? 1 : 0);
    } else {
        moe_log("chunk-paging-preload: preloaded %d/%d full layers x %d experts (%.1f MiB in %.0f ms, %.1f MiB/s) — Stage-1 DSP fastpath active",
                n_layers_loaded, n_enabled_total, (int) n_expert, mib, ms, bw);
    }
    return true;
}

bool llama_moe_slot_runtime::full_resident_identity() const {
    return pimpl && pimpl->full_resident_identity_active.load(std::memory_order_acquire);
}

bool llama_moe_slot_runtime::layer_full_resident_identity(int layer) const {
    if (!full_resident_identity() || layer < 0 || layer >= (int) pimpl->layers.size()) {
        return false;
    }
    const auto & st = pimpl->layers[(size_t) layer];
    return st.enabled && !st.slab_released && st.k8_missing == 0 &&
           st.window_width >= pimpl->n_expert &&
           st.full_resident_identity_ready.load(std::memory_order_acquire);
}

bool llama_moe_slot_runtime::impl::should_lend_for_elastic_compute(size_t extra_bytes) const {
    if (!chunk_paging || extra_bytes == 0) {
        return false;
    }
    const bool frid = full_resident_identity_active.load(std::memory_order_acquire);
    if (!frid) {
        return true;
    }
    const long avail_kb = moe_read_proc_value("/proc/meminfo", "MemAvailable");
    const int64_t reserve_kb = std::max<int64_t>(chunk_paging_grow_floor_kb, (int64_t) 1536 * 1024);
    return llama_moe::should_lend_chunks_for_elastic_compute(frid, extra_bytes, avail_kb, reserve_kb);
}

bool llama_moe_slot_runtime::should_lend_for_elastic_compute(size_t extra_bytes) const {
    return pimpl && pimpl->should_lend_for_elastic_compute(extra_bytes);
}

bool llama_moe_slot_runtime::impl::try_reenter_full_resident_identity() {
    if (full_resident_identity_active.load(std::memory_order_acquire) ||
        decode_active.load(std::memory_order_relaxed) != 0) {
        return false;
    }
    std::vector<size_t> eligible_layers;
    const auto mode = plan_startup_preload(eligible_layers);
    if (mode != llama_moe::startup_preload_mode::full_resident_identity || eligible_layers.empty()) {
        return false;
    }

    struct layer_reentry_plan {
        size_t il = 0;
        llama_moe::frid_layer_reentry_action action = llama_moe::frid_layer_reentry_action::already_identity;
        std::vector<int32_t> missing_experts;
    };

    std::vector<layer_reentry_plan> plans;
    plans.reserve(eligible_layers.size());
    std::vector<int32_t> slot_snapshot((size_t) n_expert, -1);

    for (size_t il : eligible_layers) {
        auto & st = layers[il];
        std::lock_guard<std::mutex> lk(st.mutex);
        if (!st.enabled || st.slab_released || st.k8_missing != 0 || st.window_width < n_expert) {
            return false;
        }
        if (st.manager) {
            if (st.manager->writers() != 0 || st.manager->pins() != 0 ||
                st.manager->backed_slots() < n_expert) {
                return false;
            }
            for (int32_t e = 0; e < n_expert; ++e) {
                slot_snapshot[(size_t) e] = st.manager->resident_slot(e);
            }
        } else {
            for (int32_t s = 0; s < n_expert; ++s) {
                if (st.slot_to_expert[(size_t) s] == kSlotPending) {
                    return false;
                }
            }
            for (int32_t e = 0; e < n_expert; ++e) {
                slot_snapshot[(size_t) e] = st.expert_to_slot[(size_t) e];
            }
        }
        layer_reentry_plan lp;
        lp.il = il;
        lp.action = llama_moe::plan_frid_layer_reentry(n_expert, slot_snapshot.data(), lp.missing_experts);
        if (!st.manager && lp.action == llama_moe::frid_layer_reentry_action::reset_and_reload) {
            for (int32_t e = 0; e < n_expert; ++e) {
                if (st.pinned_experts[(size_t) e] != 0) {
                    return false;
                }
            }
        }
        plans.push_back(std::move(lp));
    }

    const int64_t t0 = now_ns();
    size_t reloaded_layers = 0;
    size_t reloaded_experts = 0;
    size_t total_bytes = 0;

    for (auto & lp : plans) {
        if (lp.action == llama_moe::frid_layer_reentry_action::already_identity) {
            continue;
        }
        auto & st = layers[lp.il];
        std::vector<pending_install> pending;
        std::vector<llama_moe::slot_manager::ticket> tickets;

        auto acquire_list_locked = [&](const std::vector<int32_t> & targets, bool reset_first) -> bool {
            pending.clear();
            tickets.clear();
            if (reset_first) {
                if (st.manager) {
                    st.manager->release_selected();
                    st.manager->reset_binding();
                }
                clear_layer_cache(st);
                st.dec_warmed_once.store(false, std::memory_order_release);
                st.dec_warmed_wide.store(false, std::memory_order_release);
            }
            pending.reserve(targets.size());
            if (!st.manager) {
                for (int32_t e : targets) {
                    pending.push_back({ e, e, {}, 0 });
                }
                return true;
            }
            tickets.reserve(targets.size());
            for (int32_t e : targets) {
                const auto r = st.manager->acquire(e, {0, 0}, llama_moe::slot_manager::origin::prewarm, false);
                if (!r.owner || r.request.slot != e) {
                    if (r.owner && st.manager->lookup(r.request.expert).state == llama_moe::slot_manager::phase::loading) {
                        const auto ctx = handoff_request({0, 0, (int32_t) lp.il, 0, "prewarm", 0, "window"}, r.request);
                        finish_managed(st, r.request, ctx, false, nullptr);
                    }
                    for (const auto & prev : tickets) {
                        if (st.manager->lookup(prev.expert).state == llama_moe::slot_manager::phase::loading) {
                            const auto ctx = handoff_request({0, 0, (int32_t) lp.il, 0, "prewarm", 0, "window"}, prev);
                            finish_managed(st, prev, ctx, false, nullptr);
                        }
                    }
                    tickets.clear();
                    pending.clear();
                    return false;
                }
                tickets.push_back(r.request);
                pending.push_back({ e, e, r.request, 0 });
            }
            return true;
        };

        bool acquire_ok = false;
        {
            std::lock_guard<std::mutex> lk(st.mutex);
            if (lp.action == llama_moe::frid_layer_reentry_action::fill_missing_identity) {
                acquire_ok = acquire_list_locked(lp.missing_experts, /*reset_first=*/false);
            }
            if (!acquire_ok) {
                std::vector<int32_t> all_experts((size_t) n_expert);
                for (int32_t e = 0; e < n_expert; ++e) {
                    all_experts[(size_t) e] = e;
                }
                acquire_ok = acquire_list_locked(all_experts, /*reset_first=*/true);
            }
        }
        if (!acquire_ok) {
            invalidate_all_dsp_fastpath();
            moe_log("full-resident-identity: re-entry aborted at layer %zu (slot acquire mismatch); staying non-FRID", lp.il);
            return false;
        }

        try {
            install_pending(st, pending, /*window_mode=*/true);
        } catch (const std::exception & ex) {
            if (st.manager) {
                const auto err = std::current_exception();
                std::lock_guard<std::mutex> lk(st.mutex);
                for (const auto & req : tickets) {
                    if (st.manager->lookup(req.expert).state == llama_moe::slot_manager::phase::loading) {
                        const auto ctx = handoff_request({0, 0, (int32_t) lp.il, 0, "prewarm", 0, "window"}, req);
                        finish_managed(st, req, ctx, false, err);
                    }
                }
            }
            invalidate_all_dsp_fastpath();
            moe_log("full-resident-identity: re-entry I/O error at layer %zu (%s); staying non-FRID", lp.il, ex.what());
            return false;
        } catch (...) {
            if (st.manager) {
                const auto err = std::current_exception();
                std::lock_guard<std::mutex> lk(st.mutex);
                for (const auto & req : tickets) {
                    if (st.manager->lookup(req.expert).state == llama_moe::slot_manager::phase::loading) {
                        const auto ctx = handoff_request({0, 0, (int32_t) lp.il, 0, "prewarm", 0, "window"}, req);
                        finish_managed(st, req, ctx, false, err);
                    }
                }
            }
            invalidate_all_dsp_fastpath();
            moe_log("full-resident-identity: re-entry unknown I/O error at layer %zu; staying non-FRID", lp.il);
            return false;
        }

        {
            std::lock_guard<std::mutex> lk(st.mutex);
            if (st.manager) {
                for (const auto & req : tickets) {
                    if (st.manager->lookup(req.expert).state == llama_moe::slot_manager::phase::loading) {
                        const auto ctx = handoff_request({0, 0, (int32_t) lp.il, 0, "prewarm", 0, "window"}, req);
                        finish_managed(st, req, ctx, true, nullptr);
                    }
                }
            } else {
                for (const auto & item : pending) {
                    st.expert_to_slot[(size_t) item.expert] = item.slot;
                    st.slot_to_expert[(size_t) item.slot] = item.expert;
                    st.slot_age[(size_t) item.slot] = st.touch_age();
                }
            }
        }
        ++reloaded_layers;
        reloaded_experts += pending.size();
        total_bytes += layer_expert_bytes(st) * pending.size();
    }

    std::vector<int32_t> id_table((size_t) n_expert);
    for (int32_t e = 0; e < n_expert; ++e) {
        id_table[(size_t) e] = e;
    }
    for (size_t il : eligible_layers) {
        auto & st = layers[il];
        std::lock_guard<std::mutex> lk(st.mutex);
        if (st.dsp_slot_table) {
            ggml_backend_tensor_set(st.dsp_slot_table, id_table.data(), 0,
                                    (size_t) n_expert * sizeof(int32_t));
            st.dsp_fastpath_ready.store(true, std::memory_order_release);
        }
        st.full_resident_identity_ready.store(true, std::memory_order_release);
        st.dec_warmed_once.store(true, std::memory_order_release);
        st.dec_warmed_wide.store(true, std::memory_order_release);
        mark_stage2_table_dirty(st);
    }

    full_resident_identity_active.store(true, std::memory_order_release);
    was_window.store(true, std::memory_order_release);
    prewarm_ready = true;
    dsp_fastpath_gen.fetch_add(1, std::memory_order_release);

    const double ms = (double) (now_ns() - t0) / 1e6;
    const double mib = (double) total_bytes / (1024.0 * 1024.0);
    moe_log("full-resident-identity: re-entered across %zu layers (reloaded %zu layers, %zu experts, %.1f MiB in %.1f ms) — 1-split bypass active",
            eligible_layers.size(), reloaded_layers, reloaded_experts, mib, ms);
    return true;
}

bool llama_moe_slot_runtime::impl::try_activate_dsp_fastpath_locked(layer_state & st, int layer) {
    if (!env.dsp_slot_fastpath || !st.dsp_slot_table ||
        decode_window <= 0 || n_expert <= 0 ||
        st.window_width < n_expert || st.k8_missing != 0 || st.slab_released ||
        shared_decode_cache || direct_buft || matmul_split > 0) {
        return false;
    }
    std::vector<int32_t> table((size_t) n_expert, -1);
    for (int32_t e = 0; e < n_expert; ++e) {
        const int32_t slot = st.manager ? st.manager->resident_slot(e)
                                        : st.expert_to_slot[(size_t) e];
        if (slot < 0 || slot >= st.window_width || !st.window_slot_backed(slot)) {
            return false;
        }
        table[(size_t) e] = slot;
    }
    ggml_backend_tensor_set(st.dsp_slot_table, table.data(), 0,
                            (size_t) n_expert * sizeof(int32_t));
    st.dsp_fastpath_ready.store(true, std::memory_order_release);
    dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
    moe_log("dsp-slot-fastpath: layer=%d graduated (all %d experts resident in W=%d)",
            layer, (int) n_expert, (int) st.window_width);
    return true;
}

ggml_tensor * llama_moe_slot_runtime::layer_dsp_slot_table(int layer, int n_rows) const {
    if (!pimpl || !pimpl->env.dsp_slot_fastpath ||
        pimpl->decode_window <= 0 || n_rows <= 0 || n_rows > pimpl->window_max_rows ||
        !pimpl->was_window.load(std::memory_order_acquire) ||
        pimpl->shared_decode_cache || pimpl->direct_buft || pimpl->matmul_split > 0 ||
        layer < 0 || layer >= (int) pimpl->layers.size()) {
        return nullptr;
    }
    const auto & st = pimpl->layers[(size_t) layer];
    if (!st.enabled || st.slab_released || st.k8_missing != 0 ||
        st.window_width < pimpl->n_expert ||
        !st.dsp_fastpath_ready.load(std::memory_order_acquire) ||
        !st.dsp_slot_table) {
        return nullptr;
    }
    return st.dsp_slot_table;
}

bool llama_moe_slot_runtime::layer_dsp_stage2_eligible(int layer, int n_rows) const {
    if (!pimpl || !pimpl->env.dsp_slot_map_stage2 ||
        pimpl->decode_window <= 0 || n_rows <= 0 || n_rows > pimpl->window_max_rows ||
        !pimpl->was_window.load(std::memory_order_acquire) ||
        pimpl->shared_decode_cache || pimpl->direct_buft || pimpl->matmul_split > 0 ||
        pimpl->stage2_n_tables <= 0 || pimpl->stage2_max_ids <= 0 ||
        layer < 0 || layer >= (int) pimpl->layers.size()) {
        return false;
    }
    const int64_t n_ids = (int64_t) pimpl->model.hparams.n_expert_used * (int64_t) n_rows;
    if (n_ids <= 0 || n_ids > pimpl->stage2_max_ids) {
        return false;
    }
    const auto & st = pimpl->layers[(size_t) layer];
    if (!st.enabled || st.slab_released || st.window_width <= 0 ||
        !st.stage2_slot_table || !st.stage2_hit_log ||
        st.stage2_desc.magic != GGML_HEXAGON_MOE_SLOT_MAP_MAGIC ||
        !st.stage2_desc.runtime_ctx) {
        return false;
    }
    if (pimpl->env.dsp_slot_map_stage2_streak > 0 &&
        !st.stage2_hot.load(std::memory_order_acquire)) {
        return false;
    }
    return true;
}

ggml_tensor * llama_moe_slot_runtime::build_stage2_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer) {
    if (!uses_layer(layer) || !pimpl || layer < 0 || layer >= (int) pimpl->layers.size()) {
        return expert_ids;
    }
    auto & st = pimpl->layers[(size_t) layer];
    if (!st.stage2_slot_table || !st.stage2_hit_log) {
        return build_slot_ids_tensor(ctx, expert_ids, layer);
    }
    st.stage2_desc.n_slots = (uint32_t) st.window_width;
    ggml_tensor * args[3] = { st.stage2_slot_table, expert_ids, st.stage2_hit_log };
    ggml_tensor * out = ggml_custom_4d(
        ctx, GGML_TYPE_I32,
        expert_ids->ne[0], expert_ids->ne[1], 1, 1,
        args, 3,
        map_custom_stage2_cpu_fallback,
        1,
        &st.stage2_desc);
    // Tag op_params[15] with our magic so ggml-hexagon identifies Stage-2 custom ops
    // without ever dereferencing arbitrary GGML_OP_CUSTOM userdata pointers.
    // ggml_custom_4d stores { ggml_custom_op_t fun; int n_tasks; void * userdata; } at op_params[0..].
    struct expected_ggml_custom_op_params {
        ggml_custom_op_t fun;
        int              n_tasks;
        void           * userdata;
    };
    static_assert(sizeof(out->op_params) / sizeof(out->op_params[0]) > 15,
                  "ggml_tensor::op_params must have at least 16 int32_t slots for Stage-2 magic");
    static_assert(sizeof(expected_ggml_custom_op_params) <= 15 * sizeof(int32_t),
                  "Stage-2 magic at op_params[15] would overlap ggml_custom_op_params");
    out->op_params[15] = (int32_t) GGML_HEXAGON_MOE_SLOT_MAP_MAGIC;
    return out;
}

bool llama_moe_slot_runtime::begin_stage2_step(int n_rows) {
    if (!pimpl || !pimpl->env.dsp_slot_map_stage2 ||
        pimpl->stage2_n_tables <= 0 || pimpl->decode_window <= 0 ||
        n_rows <= 0 || n_rows > pimpl->window_max_rows ||
        !pimpl->was_window.load(std::memory_order_acquire) ||
        pimpl->shared_decode_cache || pimpl->direct_buft || pimpl->matmul_split > 0) {
        return false;
    }
    const int64_t n_ids = (int64_t) pimpl->model.hparams.n_expert_used * (int64_t) n_rows;
    if (n_ids <= 0 || n_ids > pimpl->stage2_max_ids) {
        return false;
    }

    // Fast-skip when adaptive hotness streak > 0 and no layer has graduated yet:
    // keeps cold warm-up steps on full lookahead-overlapped CPU map_custom with 0 drain!
    int32_t n_active_s2 = 0;
    for (const auto & st : pimpl->layers) {
        if (!st.enabled || st.slab_released || !st.stage2_slot_table || !st.stage2_hit_log) {
            continue;
        }
        if (pimpl->env.dsp_slot_map_stage2_streak == 0 ||
            st.stage2_hot.load(std::memory_order_acquire)) {
            ++n_active_s2;
        }
    }
    if (n_active_s2 == 0) {
        return false;
    }

    pimpl->decode_active.fetch_add(1, std::memory_order_relaxed);
    pimpl->ensure_unparked();
    // Lookahead never arms/prefetches into stage2_hot layers (or any layer when
    // streak==0), and commit_stage2_transitions() drains lookahead once on any
    // false->true graduation. Only drain once on the very first Stage-2 step so
    // non-hot layers retain full async lookahead overlap across steps.
    if (pimpl->stage2_steps_run == 0 && pimpl->lookahead.enabled) {
        pimpl->lookahead.drain();
    }
    pimpl->release_protected_layer_locked();
    pimpl->reset_step_telemetry();
    ++pimpl->graph_epoch;
    if (pimpl->global_slots) {
        pimpl->sample_packed_pressure();
    }

    const int32_t sentinel = -1;
    for (auto & st : pimpl->layers) {
        if (!st.enabled || st.slab_released || !st.stage2_slot_table || !st.stage2_hit_log) {
            continue;
        }
        if (pimpl->env.dsp_slot_map_stage2_streak > 0 &&
            !st.stage2_hot.load(std::memory_order_acquire)) {
            continue;
        }
        if (st.stage2_table_dirty.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(st.mutex);
            if (st.stage2_table_dirty.load(std::memory_order_relaxed)) {
                pimpl->sync_stage2_slot_table_locked(st);
            }
        }
        // Reset hit-log sentinel so end_stage2_step() only replays layers that
        // actually executed and hit 100% on DSP during this step.
        // Direct host pointer write avoids per-layer flush_mtx lock overhead when
        // stage2_hit_log lives in a host-addressable buffer and already holds -1.
        if (uint8_t * hptr = pimpl->host_data(st.stage2_hit_log)) {
            int32_t cur_sentinel = 0;
            std::memcpy(&cur_sentinel, hptr, sizeof(cur_sentinel));
            if (cur_sentinel != sentinel) {
                std::memcpy(hptr, &sentinel, sizeof(sentinel));
            }
        } else {
            ggml_backend_tensor_set(st.stage2_hit_log, &sentinel, 0, sizeof(sentinel));
        }
    }

    pimpl->stage2_step_active = true;
    pimpl->stage2_step_n_rows = n_rows;
    return true;
}

void llama_moe_slot_runtime::end_stage2_step(bool ok) {
    if (!pimpl || !pimpl->stage2_step_active) {
        return;
    }
    const int32_t n_rows = pimpl->stage2_step_n_rows;
    pimpl->stage2_step_active = false;
    pimpl->stage2_step_n_rows = 0;

    // Release any selected-expert pins held by a layer that bailed out to CPU miss handling.
    pimpl->release_protected_layer_locked();

    if (ok && n_rows > 0) {
        constexpr size_t k_max_log_ids = (size_t) llama_moe_slot_runtime::impl::k_stage2_max_hit_log_ids;
        const size_t count = (size_t) pimpl->model.hparams.n_expert_used * (size_t) n_rows;
        const bool track_spec_rows = (n_rows > 1);
        int32_t log_ids[k_max_log_ids];
        uint8_t seen[512];
        std::vector<uint8_t> seen_heap;
        uint8_t * seen_ptr = seen;
        if ((size_t) pimpl->n_expert > sizeof(seen)) {
            seen_heap.resize((size_t) pimpl->n_expert);
            seen_ptr = seen_heap.data();
        }
        const int32_t sentinel = -1;
        if (count > 0 && count <= k_max_log_ids && count <= (size_t) pimpl->stage2_max_ids) {
            for (size_t il = 0; il < pimpl->layers.size(); ++il) {
                auto & st = pimpl->layers[il];
                if (!st.enabled || !st.stage2_hit_log) {
                    continue;
                }
                if (pimpl->env.dsp_slot_map_stage2_streak > 0 &&
                    !st.stage2_hot.load(std::memory_order_acquire)) {
                    continue;
                }
                if (uint8_t * hptr = pimpl->host_data(st.stage2_hit_log)) {
                    int32_t first_id = -1;
                    std::memcpy(&first_id, hptr, sizeof(first_id));
                    if (first_id < 0) {
                        continue; // Layer missed (handled by process()) or did not run Stage-2
                    }
                    std::memcpy(log_ids, hptr, count * sizeof(int32_t));
                    std::memcpy(hptr, &sentinel, sizeof(sentinel));
                } else {
                    ggml_backend_tensor_get(st.stage2_hit_log, log_ids, 0, count * sizeof(int32_t));
                    if (log_ids[0] < 0) {
                        continue; // Layer missed (handled by process()) or did not run Stage-2
                    }
                    ggml_backend_tensor_set(st.stage2_hit_log, &sentinel, 0, sizeof(sentinel));
                }
                if ((int) il == pimpl->first_moe_layer) {
                    observe_l0_experts(log_ids, n_rows, (int32_t) pimpl->model.hparams.n_expert_used);
                }

                std::lock_guard<std::mutex> lk(st.mutex);
                const bool managed = (st.manager != nullptr);
                if (pimpl->chunk_paging) {
                    ++pimpl->chunk_paging_install_seen;
                    ++pimpl->chunk_paging_install_no_evict;
                }
                std::memset(seen_ptr, 0, (size_t) pimpl->n_expert);
                int n_unique = 0;
                const int32_t n_used_s2 = (int32_t) pimpl->model.hparams.n_expert_used;
                if (managed) {
                    st.manager->begin_step((int32_t) n_rows);
                } else if (st.unmanaged_evict_policy == llama_moe::slot_manager::evict_policy::lrfu) {
                    st.unmanaged_lrfu.begin_step((int32_t) n_rows);
                }
                for (size_t step = 0; step < count; ++step) {
                    const size_t i = track_spec_rows ? (count - 1 - step) : step;
                    const int32_t e = log_ids[i];
                    if (e < 0 || e >= pimpl->n_expert) {
                        continue;
                    }
                    if (!seen_ptr[(size_t) e]) {
                        seen_ptr[(size_t) e] = 1;
                        ++n_unique;
                    }
                    const int32_t slot = managed ? st.manager->resident_slot(e)
                                                 : ((size_t) e < st.expert_to_slot.size() ? st.expert_to_slot[(size_t) e] : -1);
                    if (pimpl->chunk_paging && slot >= 0) {
                        pimpl->chunk_paging_touch((int32_t) il, slot);
                    }
                    const int32_t rank = n_used_s2 > 0 ? (int32_t) (i % (size_t) n_used_s2) : -1;
                    if (managed) {
                        bool pf_fresh_hit = false;
                        st.manager->touch(e, &pf_fresh_hit, rank);
                        if (pf_fresh_hit) {
                            ++pimpl->step_telemetry.pf_used;
                        }
                    } else if (slot >= 0 && (size_t) slot < st.slot_age.size()) {
                        if ((size_t) slot < st.slot_pf_fresh.size() && st.slot_pf_fresh[(size_t) slot]) {
                            st.slot_pf_fresh[(size_t) slot] = 0;
                            pimpl->legacy_pf_used.fetch_add(1, std::memory_order_relaxed);
                            ++pimpl->step_telemetry.pf_used;
                        }
                        st.slot_age[(size_t) slot] = st.touch_age();
                        if (st.unmanaged_evict_policy == llama_moe::slot_manager::evict_policy::lrfu) {
                            st.unmanaged_lrfu.touch(e, rank);
                        }
                    }
                }
                st.stage2_miss_streak = 0;
                ++st.stage2_hit_streak;
                if (pimpl->chunk_paging && pimpl->pager) {
                    const int32_t pl = pimpl->chunk_paging_pl(il);
                    if (pl >= 0) {
                        pimpl->pager->note_layer_access(pl, n_unique, 0);
                    }
                }
                ++pimpl->step_telemetry.decode_layers;
                pimpl->step_telemetry.unique += (uint32_t) n_unique;
                pimpl->unique_sum.fetch_add(n_unique, std::memory_order_relaxed);
                pimpl->stage2_dsp_hits.fetch_add(1, std::memory_order_relaxed);
            }
        }
        ++pimpl->stage2_steps_run;
        if (pimpl->stage2_steps_run == 1 || (pimpl->stage2_steps_run % 16) == 0) {
            int32_t hot_now = 0;
            for (const auto & st : pimpl->layers) {
                if (st.stage2_slot_table &&
                    (pimpl->env.dsp_slot_map_stage2_streak == 0 ||
                     st.stage2_hot.load(std::memory_order_relaxed))) {
                    ++hot_now;
                }
            }
            const uint64_t sh = pimpl->stage2_dsp_hits.load(std::memory_order_relaxed);
            const uint64_t sm = pimpl->stage2_dsp_misses.load(std::memory_order_relaxed);
            moe_log("dsp-slot-stage2: step=%llu hot=%d/%d streak=%d flips=%llu hits=%llu misses=%llu (hit_rate=%.1f%%)",
                    (unsigned long long) pimpl->stage2_steps_run,
                    (int) hot_now, (int) pimpl->stage2_n_tables,
                    (int) pimpl->env.dsp_slot_map_stage2_streak,
                    (unsigned long long) pimpl->stage2_graph_flips,
                    (unsigned long long) sh, (unsigned long long) sm,
                    (sh + sm) > 0 ? (100.0 * (double) sh / (double) (sh + sm)) : 0.0);
        }
    }

    pimpl->decode_active.fetch_sub(1, std::memory_order_relaxed);
}

const llama_moe_routed_views * llama_moe_slot_runtime::dec_views(int layer) const {
    if (!pimpl || layer < 0) {
        return nullptr;
    }
    return pimpl->dec_bindings.get((size_t) layer);
}

void llama_moe_slot_runtime::impl::compute_partial_residency(uint32_t & res_num, uint32_t & res_den) const {
    res_num = 0;
    res_den = 0;
    for (const auto & st : layers) {
        if (!st.enabled || st.slab_released || st.window_width <= 0 ||
            st.window_width >= n_expert ||
            st.dsp_fastpath_ready.load(std::memory_order_acquire)) {
            continue;
        }
        int32_t backed = st.window_width;
        if (st.manager) {
            backed = st.manager->backed_slots();
        } else if (chunk_paging && pager) {
            const int32_t pl = chunk_paging_pl((size_t) (&st - layers.data()));
            if (pl >= 0) {
                backed = pager->resident_chunks_in_layer(pl) *
                         pager->slots_per_chunk();
            }
        }
        res_num += (uint32_t) std::max<int32_t>(0, std::min<int32_t>(backed, n_expert));
        res_den += (uint32_t) n_expert;
    }
}

void llama_moe_slot_runtime::impl::commit_step_transitions(const llama_moe::step_runtime_state & captured) {
    bool graph_gen_bumped = false;
    bool adaptive_changed = false;
    int32_t adaptive_new_depth = effective_lookahead_depth();

    // Phase 1: Residency- and utility-aware adaptive lookahead depth control.
    if (adaptive_lookahead.enabled() &&
        lookahead.enabled &&
        decode_window > 0 &&
        lookahead.window_mode &&
        !shared_decode_cache &&
        !direct_buft) {
        const uint64_t pf_pub_now = captured.pf_published_end;
        const uint32_t delta_pf_pub = (pf_pub_now >= adaptive_prev_pf_pub)
            ? (uint32_t) std::min<uint64_t>(pf_pub_now - adaptive_prev_pf_pub, UINT32_MAX)
            : 0u;
        adaptive_prev_pf_pub = pf_pub_now;

        llama_moe::adaptive_lookahead_decision dec{};
        if (captured.telemetry.prefill_rows > 0 && captured.telemetry.decode_layers == 0) {
            dec = adaptive_lookahead.on_prefill(
                captured.telemetry.prefill_rows, captured.telemetry.cleared_decode_layers);
        } else if (captured.telemetry.decode_layers > 0 && captured.telemetry.unique > 0) {
            llama_moe::adaptive_lookahead_sample sample{};
            sample.unique_experts = captured.telemetry.unique;
            sample.demand_misses  = captured.telemetry.misses;
            sample.pf_published   = delta_pf_pub;
            sample.pf_used        = captured.telemetry.pf_used;
            sample.residency_num  = captured.residency_num;
            sample.residency_den  = captured.residency_den;
            dec = adaptive_lookahead.observe_decode_step(sample);
        }

        if (dec.changed) {
            // Drain all in-flight lookahead tasks before mutating effective depth/read_n.
            lookahead.drain();
            adaptive_eff_depth.store(dec.new_depth, std::memory_order_release);
            lookahead.read_n = std::min(lookahead_configured_read_n, dec.new_depth);
            if (dec.new_depth <= 0 && managers_active()) {
                for (auto & st : layers) {
                    if (!st.manager) continue;
                    std::lock_guard<std::mutex> lk(st.mutex);
                    st.manager->set_hints({});
                }
            }
            adaptive_changed   = ((dec.prev_depth == 0) != (dec.new_depth == 0));
            adaptive_new_depth = dec.new_depth;
            moe_log("adaptive-lookahead: depth %d -> %d (reason=%s hit=%.1f%% self=%.1f%% pf_hit=%.1f%% res=%.1f%% graph_flip=%d)",
                    (int) dec.prev_depth, (int) dec.new_depth, dec.reason,
                    dec.win_hit_pct, dec.win_self_hit_pct, dec.win_pf_hit_pct, dec.residency_pct,
                    (int) adaptive_changed);

            // Stage-2 synergy: once lookahead converges to depth=0, no partial layer
            // benefits from CPU map_custom + lookahead; promote all eligible Stage-2
            // layers in the same graph flip so zero-repack slice resume covers 100%
            // of partial-resident layers without extra graph rebuilds.
            if (dec.new_depth == 0 &&
                env.dsp_slot_map_stage2 &&
                env.dsp_slot_map_stage2_streak > 0 &&
                env.dsp_slot_map_stage2_warm_promote &&
                stage2_n_tables > 0) {
                int32_t n_warm_prom = 0;
                for (auto & st : layers) {
                    if (!st.enabled || st.slab_released || !st.stage2_slot_table) {
                        continue;
                    }
                    // Also assert stage2_want_hot on already-hot layers so Phase 2
                    // cannot demote them in the same flip.
                    st.stage2_want_hot.store(true, std::memory_order_release);
                    st.stage2_miss_streak = 0;
                    if (!st.stage2_hot.load(std::memory_order_relaxed)) {
                        st.stage2_hot.store(true, std::memory_order_release);
                        mark_stage2_table_dirty(st);
                        ++n_warm_prom;
                    }
                }
                if (n_warm_prom > 0) {
                    ++stage2_graph_flips;
                    stage2_last_grad_step = stage2_decode_steps;
                    moe_log("dsp-slot-stage2: warm-promoted %d layer(s) as adaptive lookahead reached depth=0",
                            (int) n_warm_prom);
                }
            } else if (dec.prev_depth == 0 && dec.new_depth > 0 &&
                       env.dsp_slot_map_stage2 &&
                       env.dsp_slot_map_stage2_streak > 0 &&
                       stage2_n_tables > 0) {
                for (auto & st : layers) {
                    st.stage2_miss_streak = 0;
                }
            }
        }
    }

    // Phase 2: Stage-2 per-layer graduation/demotion transitions.
    if (env.dsp_slot_map_stage2 &&
        env.dsp_slot_map_stage2_streak > 0 &&
        stage2_n_tables > 0) {
        ++stage2_decode_steps;
        if (stage2_flip_pending.load(std::memory_order_acquire)) {
            int32_t n_grad = 0;
            int32_t n_demote = 0;
            for (const auto & st : layers) {
                if (!st.enabled || !st.stage2_slot_table) {
                    continue;
                }
                const bool is_hot   = st.stage2_hot.load(std::memory_order_relaxed);
                const bool want_hot = st.stage2_want_hot.load(std::memory_order_acquire);
                if (!is_hot && want_hot) {
                    ++n_grad;
                } else if (is_hot && !want_hot) {
                    ++n_demote;
                }
            }
            if (n_grad == 0 && n_demote == 0) {
                stage2_flip_pending.store(false, std::memory_order_release);
            } else {
                // Throttle graph rebuild flips (both graduations and demotions) so a decode
                // run triggers at most a handful of graph rebuilds instead of flipping on
                // every single step.
                const bool interval_ready =
                    adaptive_changed ||
                    (stage2_graph_flips == 0 && (n_grad >= 4 || stage2_decode_steps >= 16)) ||
                    (stage2_decode_steps - stage2_last_grad_step) >= 16;
                if (interval_ready) {
                    bool any_grad = false;
                    bool any_changed = false;
                    for (auto & st : layers) {
                        if (!st.enabled || !st.stage2_slot_table) {
                            continue;
                        }
                        const bool is_hot   = st.stage2_hot.load(std::memory_order_relaxed);
                        const bool want_hot = st.stage2_want_hot.load(std::memory_order_acquire);
                        if (is_hot && !want_hot) {
                            st.stage2_hot.store(false, std::memory_order_release);
                            st.stage2_hit_streak  = 0;
                            st.stage2_miss_streak = 0;
                            any_changed = true;
                        } else if (!is_hot && want_hot) {
                            st.stage2_hot.store(true, std::memory_order_release);
                            st.stage2_miss_streak = 0;
                            mark_stage2_table_dirty(st);
                            any_grad    = true;
                            any_changed = true;
                        }
                    }

                    if (any_grad && !adaptive_changed) {
                        // One-time drain ensures no in-flight background lookahead prefetch
                        // touches a newly graduated layer's slot manager or DSP slot table.
                        if (lookahead.enabled && adaptive_new_depth > 0) {
                            lookahead.drain();
                        }
                    }
                    if (any_changed) {
                        ++stage2_graph_flips;
                        stage2_last_grad_step = stage2_decode_steps;
                        dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
                        graph_gen_bumped = true;
                    }
                    stage2_flip_pending.store(false, std::memory_order_release);
                }
            }
        }
    }

    if (adaptive_changed && !graph_gen_bumped) {
        dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
    }
}

void llama_moe_slot_runtime::impl::record_step_error(int layer, const std::string & msg) {
    {
        std::lock_guard<std::mutex> lk(step_error_mtx);
        if (step_error_msg.empty()) {
            step_error_msg = format("layer %d: %s", layer, msg.empty() ? "prefill/slot error" : msg.c_str());
        }
    }
    if (!step_error_flag.exchange(true, std::memory_order_acq_rel)) {
        moe_log("step-error: layer=%d what=%s", layer, msg.empty() ? "prefill/slot error" : msg.c_str());
    }
}

void llama_moe_slot_runtime::impl::clear_step_error() {
    step_error_flag.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lk(step_error_mtx);
    step_error_msg.clear();
}

bool llama_moe_slot_runtime::impl::has_step_error() const {
    return step_error_flag.load(std::memory_order_acquire);
}

std::string llama_moe_slot_runtime::impl::step_error_message() {
    std::lock_guard<std::mutex> lk(step_error_mtx);
    return step_error_msg;
}

bool llama_moe_slot_runtime::begin_graph_step(uint64_t epoch, int n_rows) {
    if (!pimpl) {
        return false;
    }
    pimpl->clear_step_error();
    pimpl->active_step_epoch = epoch;
    if (pimpl->full_resident_identity_active.load(std::memory_order_acquire)) {
        pimpl->prepare_pf_delta_for_graph(/*is_prefill=*/false);
        return false;
    }
    const bool phase_window = pimpl->decode_window > 0 && n_rows <= pimpl->window_max_rows;
    pimpl->prepare_pf_delta_for_graph(/*is_prefill=*/!phase_window);
    return begin_stage2_step(n_rows);
}

bool llama_moe_slot_runtime::has_step_error() const {
    return pimpl && pimpl->has_step_error();
}

void llama_moe_slot_runtime::clear_step_error() {
    if (pimpl) {
        pimpl->clear_step_error();
    }
}

std::string llama_moe_slot_runtime::step_error_message() const {
    return pimpl ? pimpl->step_error_message() : std::string();
}

void llama_moe_slot_runtime::capture_step_state(llama_moe::step_runtime_state & out) {
    if (!pimpl) {
        return;
    }
    out.telemetry             = pimpl->step_telemetry;
    out.residency_num         = 0;
    out.residency_den         = 0;
    if (pimpl->adaptive_lookahead.enabled() && out.telemetry.decode_layers > 0 && out.telemetry.unique > 0) {
        pimpl->compute_partial_residency(out.residency_num, out.residency_den);
    }
    out.pf_published_end      = pimpl->lookahead.n_pred_published.load(std::memory_order_relaxed);
    out.touched               = out.telemetry.decode_layers > 0 ||
                                out.telemetry.prefill_rows > 0 ||
                                out.telemetry.cleared_decode_layers > 0;
    pimpl->reset_step_telemetry();
    pimpl->active_step_epoch  = 0;

    out.history.tokens.clear();
    out.history.experts.clear();
    out.history.l0_stride = 0;
    out.history.rows = 0;
    if (momentum_state && !momentum_state->pending_l0.empty() &&
        !momentum_state->cur_tokens.empty() && momentum_state->pending_l0_stride > 0) {
        out.history.tokens.swap(momentum_state->cur_tokens);
        out.history.experts.swap(momentum_state->pending_l0);
        out.history.l0_stride = momentum_state->pending_l0_stride;
        out.history.rows      = (int32_t) out.history.tokens.size();
        momentum_state->pending_l0_stride = 0;
    }
}

bool llama_moe_slot_runtime::finish_graph_step(
        uint64_t epoch, bool committed, llama_moe::step_runtime_state & captured) {
    (void) epoch;
    if (!pimpl) {
        return false;
    }
    if (momentum_state && !captured.history.experts.empty()) {
        if (committed && !captured.history.tokens.empty() && captured.history.l0_stride > 0) {
            const int32_t n_rows = (int32_t) captured.history.tokens.size();
            if ((size_t) n_rows * (size_t) captured.history.l0_stride == captured.history.experts.size()) {
                momentum_state->l0_lut.update_batch(
                    captured.history.tokens.data(),
                    captured.history.experts.data(),
                    n_rows,
                    captured.history.l0_stride);
            }
        }
        captured.history.tokens.clear();
        captured.history.experts.clear();
        captured.history.l0_stride = 0;
        captured.history.rows = 0;
        if (momentum_state->cur_tokens.empty() && momentum_state->cur_tokens.capacity() == 0) {
            momentum_state->cur_tokens.swap(captured.history.tokens);
        }
        if (momentum_state->pending_l0.empty() && momentum_state->pending_l0.capacity() == 0) {
            momentum_state->pending_l0.swap(captured.history.experts);
        }
    }
    if (committed) {
        pimpl->commit_step_transitions(captured);
    }
    return committed;
}

void llama_moe_slot_runtime::commit_stage2_transitions() {
    if (!pimpl) {
        return;
    }
    llama_moe::step_runtime_state captured{};
    capture_step_state(captured);
    pimpl->commit_step_transitions(captured);
}

void llama_moe_slot_runtime::mark_stage2_slot_table_dirty(int layer) {
    if (!pimpl) {
        return;
    }
    if (layer < 0) {
        pimpl->mark_all_stage2_tables_dirty();
        return;
    }
    if ((size_t) layer < pimpl->layers.size()) {
        pimpl->mark_stage2_table_dirty(pimpl->layers[(size_t) layer]);
    }
}

void llama_moe_slot_runtime::sync_stage2_slot_tables() {
    if (!pimpl || pimpl->stage2_n_tables <= 0) {
        return;
    }
    for (auto & st : pimpl->layers) {
        if (!st.enabled || st.slab_released || !st.stage2_slot_table) {
            continue;
        }
        if (st.stage2_table_dirty.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(st.mutex);
            if (st.stage2_table_dirty.load(std::memory_order_relaxed)) {
                pimpl->sync_stage2_slot_table_locked(st);
            }
        }
    }
}

uint64_t llama_moe_slot_runtime::dsp_fastpath_generation() const {
    if (!pimpl) {
        return 0;
    }
    const uint64_t gen = pimpl->dsp_fastpath_gen.load(std::memory_order_acquire);
    const uint64_t win = pimpl->was_window.load(std::memory_order_acquire) ? 1ULL : 0ULL;
    return (gen << 1) | win;
}

int32_t llama_moe_slot_runtime::dsp_fastpath_layer_count() const {
    if (!pimpl) {
        return 0;
    }
    int32_t count = 0;
    for (const auto & st : pimpl->layers) {
        if (st.full_resident_identity_ready.load(std::memory_order_acquire) ||
            (st.dsp_fastpath_ready.load(std::memory_order_acquire) && st.dsp_slot_table)) {
            ++count;
        }
    }
    return count;
}

bool llama_moe_slot_runtime::resize_decode_window(int width) {
    if (pimpl->chunk_paging || !pimpl->suspended_layer_width.empty()) {
        moe_log("chunk-paging: geometry resize rejected (paging owns the chunk table)");
        return false;
    }
    if (pimpl->env.k8_view || pimpl->has_k8_split()) {
        moe_log("K8 experiment: geometry resize rejected");
        return false;
    }
    pimpl->abort_all_decode_split();
    if (!pimpl->resize_decode_window(width)) {
        return false;
    }
    pimpl->slab_widths.clear();
    return true;
}

bool llama_moe_slot_runtime::resize_decode_window_layers(const std::vector<int32_t> & widths) {
    if (pimpl->chunk_paging || !pimpl->suspended_layer_width.empty()) {
        moe_log("chunk-paging: geometry resize rejected (paging owns the chunk table)");
        return false;
    }
    if (pimpl->env.k8_view || pimpl->has_k8_split()) {
        moe_log("K8 experiment: geometry resize rejected");
        return false;
    }
    pimpl->abort_all_decode_split();
    if (!pimpl->resize_decode_window_layers(widths)) {
        return false;
    }
    pimpl->slab_widths.clear();
    return true;
}

void llama_moe_slot_runtime::park_expert_memory() {
    pimpl->park_expert_memory();
}

void llama_moe_slot_runtime::ensure_unparked() {
    pimpl->ensure_unparked();
}

int32_t llama_moe_slot_runtime::prefill_warm_rows() const {
    return pimpl->prefill_warm_rows();
}

bool llama_moe_slot_runtime::prefill_warm_enabled() const {
    return pimpl->prefill_warm_enabled.load(std::memory_order_acquire);
}

void llama_moe_slot_runtime::set_prefill_warm_enabled(bool enabled) {
    pimpl->prefill_warm_enabled.store(enabled, std::memory_order_release);
}

void llama_moe_slot_runtime::reset_prefill_turn_tokens() {
    pimpl->prefill_turn_tokens.store(0, std::memory_order_release);
}

void llama_moe_slot_runtime::spec_feedback(int32_t n_accepted) {
    if (!pimpl->spec_demote_enabled) {
        for (auto & st : pimpl->layers) {
            if (!st.enabled) {
                continue;
            }
            std::lock_guard<std::mutex> lk(st.mutex);
            st.spec_miss_count = 0;
        }
        return;
    }
    if (n_accepted < 0) {
        return;
    }
    for (auto & st : pimpl->layers) {
        if (!st.enabled) {
            continue;
        }
        std::lock_guard<std::mutex> lk(st.mutex);
        const size_t n = st.spec_miss_count;
        st.spec_miss_count = 0;
        if (n == 0) {
            continue;
        }
        for (size_t i = 0; i < n; ++i) {
            if ((int32_t) st.spec_miss_min_row[i] <= n_accepted) {
                continue;
            }
            const int32_t expert = st.spec_miss_exp[i];
            if (expert < 0 || expert >= pimpl->n_expert) {
                continue;
            }
            if (st.manager) {
                st.manager->demote(expert);
            } else if ((size_t) expert < st.expert_to_slot.size()) {
                const int32_t slot = st.expert_to_slot[(size_t) expert];
                if (slot >= 0 && (size_t) slot < st.slot_age.size()) {
                    st.slot_age[(size_t) slot] = 0;
                }
            }
        }
    }
}

void llama_moe_slot_runtime::prewarm_experts() {
    pimpl->prewarm_experts();
}

llama_moe_slot_runtime::counters llama_moe_slot_runtime::counters_snapshot() const {
    counters c;
    c.process  = pimpl->process_ns.load(std::memory_order_relaxed);
    c.readids  = pimpl->readids_ns.load(std::memory_order_relaxed);
    c.install  = pimpl->install_ns.load(std::memory_order_relaxed);
    c.writeids = pimpl->writeids_ns.load(std::memory_order_relaxed);
    c.miss     = (int64_t) pimpl->stats.n_miss.load(std::memory_order_relaxed);
    c.bytes    = (int64_t) pimpl->stats.n_bytes.load(std::memory_order_relaxed);
    c.unique   = pimpl->unique_sum.load(std::memory_order_relaxed);
    return c;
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
    {
        size_t ref_pack_bytes = 0;
        for (const auto & st : pimpl->layers) {
            if (st.enabled && st.pack_bytes > 0) {
                ref_pack_bytes = st.pack_bytes;
                break;
            }
        }
        const double cur_res_pct = (pimpl->decode_window > 0 && pimpl->n_expert > 0)
            ? (100.0 * (double) std::min<int32_t>(pimpl->decode_window + pimpl->prefetch_slots, pimpl->n_expert) / (double) pimpl->n_expert)
            : 0.0;
        pimpl->adaptive_lookahead.set_pack_profile(ref_pack_bytes, cur_res_pct);
    }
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

ggml_tensor * llama_moe_slot_runtime::build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer) {
    return build_slot_ids_tensor(ctx, expert_ids, layer, /*deferred=*/false);
}

llama_moe_slot_runtime::impl::safe_slot_ids_guard::~safe_slot_ids_guard() {
    if (!committed) {
        try {
            owner->write_safe_slot_ids(dst);
        } catch (const std::exception & e) {
            moe_log("safe_slot_ids_guard: write_safe_slot_ids failed during unwind: %s", e.what());
        } catch (...) {
            moe_log("safe_slot_ids_guard: write_safe_slot_ids failed during unwind: unknown exception");
        }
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
    if (!stage2_step_active) {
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
    if (pf_delta_pool_active &&
        llama_moe::should_release_pf_delta_on_layer(
            layer, first_moe_layer, phase_window,
            pf_delta_in_use.load(std::memory_order_acquire) ||
                pf_delta_prealloc_active.load(std::memory_order_acquire))) {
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

inline void llama_moe_slot_runtime::impl::process_record_window_miss(layer_state & state) {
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
    return n_unique;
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
        bool sort_by_hotness) {
    std::vector<int32_t> req;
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
    const bool single_bank_low_mem =
        pf_delta_pool_active && pf_delta_single_bank_requested.load(std::memory_order_acquire);
    if (!single_bank_low_mem &&
        layer + 1 <= last_prefill_layer &&
        layer + 1 < (int) layers.size() &&
        layers[(size_t) (layer + 1)].enabled) {
        next_req = (n_rows < 128 && lookahead_pred != nullptr)
            ? build_tail_prefill_pf_request(
                  *this, layer + 1, lookahead_pred, (int) expert_ids->ne[0], n_rows,
                  layers[(size_t) (layer + 1)].pack_bytes, /*sort_by_hotness=*/true)
            : build_prefill_pf_request(
                  layer + 1, lookahead_pred, (int) expert_ids->ne[0], n_rows,
                  layers[(size_t) (layer + 1)].pack_bytes, /*sort_by_hotness=*/true);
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
            prefill_pf_busy = true;
            prefill_pf_has_state.store(true, std::memory_order_release);
        } else {
            prefill_pf_next_target = -1;
            prefill_pf_next_req.clear();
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
            prefill_pf_cv.wait(lk, [&]() {
                return bp.complete || prefill_pf_stop_flag || count_ready() >= min_ready;
            });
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
                                /*expert_priority=*/nullptr, /*allow_dsp_sync=*/true);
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

    if (layer == first_moe_layer && n_rows >= 192) {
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
    const bool single_bank_low_mem =
        pf_delta_pool_active && pf_delta_single_bank_requested.load(std::memory_order_acquire);
    if (!single_bank_low_mem &&
        layer + 1 <= last_prefill_layer &&
        layer + 1 < (int) layers.size() &&
        layers[(size_t) (layer + 1)].enabled) {
        next_req = (n_rows < 128 && lookahead_pred != nullptr)
            ? build_tail_prefill_pf_request(
                  *this, layer + 1, lookahead_pred, (int) expert_ids->ne[0], n_rows,
                  layers[(size_t) (layer + 1)].pack_bytes, /*sort_by_hotness=*/false)
            : build_prefill_pf_request(
                  layer + 1, lookahead_pred, (int) expert_ids->ne[0], n_rows,
                  layers[(size_t) (layer + 1)].pack_bytes, /*sort_by_hotness=*/false);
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
            prefill_pf_busy = true;
            prefill_pf_has_state.store(true, std::memory_order_release);
        } else {
            prefill_pf_next_target = -1;
            prefill_pf_next_req.clear();
        }

        prefill_pf_cv.notify_one();

        if (!bp.complete) {
            prefill_pf_cv.wait(lk, [&]() {
                return bp.complete || prefill_pf_stop_flag;
            });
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
                            /*expert_priority=*/nullptr, /*allow_dsp_sync=*/true);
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

    if (layer == first_moe_layer && n_rows >= 192) {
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

inline std::pair<int32_t, int32_t> llama_moe_slot_runtime::impl::process_compute_alloc_range(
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
        const bool defer_this = defer_by_rank &&
            (int32_t) (pos % (size_t) n_used_row) >= split_at;
        if (defer_this) {
            // 延后：槽位标 kSlotPending 占住（别处不会动它），phase B 读完再发布。
            state.slot_to_expert[slot] = kSlotPending;
            defer_list.push_back({ expert, slot, {} });
        } else {
            state.slot_to_expert[slot] = expert;
            state.expert_to_slot[expert] = slot;
            pending.push_back({ expert, slot, {}, submitted.io_id });
            handoff_trace.emit("DEMAND_READ_SUBMIT", submitted, expert, slot);
            handoff_trace.emit("LEGACY_MAPPING_VISIBLE", submitted, expert, slot);
        }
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

    llama_moe_slot_runtime::impl::install_timing timing;
    {
        moe_handoff_span loading(handoff_trace, "LOAD_WAIT_BEGIN", "LOAD_WAIT_END", trace_context);
        const int64_t begin = now_ns();
        if (managed) {
            process_lock.release();
            try {
                {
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
                } // Needed scope is cleared before taking L, including exceptions.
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
            timing = install_pending(state, pending, window_mode, nullptr,
                                     pf_freq.empty() ? nullptr : &pf_freq);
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
                        ? state.window_width - prefetch_slots : decode_window)) {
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
            if (!pending.empty() && stage2_step_active &&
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
        if (stage2_step_active && state.stage2_hit_log) {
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

inline void llama_moe_slot_runtime::impl::process_accumulate_pending_runs(const layer_state & state) {
    // Count this layer's runs once, independently of the running batch total.
    const auto runs = accumulate_runs(state.scratch_pending, state.expert_to_pos, merge_max_experts());
    add_runs(cur.runs, runs);
    add_runs(g_runs, runs);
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
    float scores_by_horizon[2][256];
    bool spec_active[2] = {};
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
            const int     spec_index = model.spec_projection_index(layer, target, env.lookahead_horizon);
            if (spec_index >= 0 && rows <= 16 && n_expert == 256) {
                // Score candidates against the eighth-ranked expert of each
                // verification row. Max pooling counts a shared read only once.
                auto *        spec_scores = scores_by_horizon[kb];
                float         raw[16 * 256];
                int32_t       top[16 * 16];
                const float * bias = model.spec_bias.data() + spec_index * 256;
                for (int r = 0; r < rows; ++r) {
                    for (int e = 0; e < 256; ++e) {
                        raw[256 * r + e] = pf_block[256 * r + e] + bias[e];
                    }
                }
                ms->momentum.predict_topk(target, kb, graph_epoch, raw, rows, 8, top, 16, 8, raw);
                std::fill_n(spec_scores, 256, -1.0f);
                for (int r = 0; r < rows; ++r) {
                    auto * v   = raw + 256 * r;
                    float  sum = 0, ss = 0;
                    for (int e = 0; e < 256; ++e) {
                        sum += v[e];
                        ss += v[e] * v[e];
                    }
                    float  inv = 1.0f / std::sqrt(std::max(1e-9f, (ss - sum * sum / 256) / 255));
                    auto * ids = top + r * 16 + kb * 8;
                    for (int j = 0; j < 8; ++j) {
                        const int e    = ids[j];
                        spec_scores[e] = std::max(spec_scores[e], (v[e] - v[ids[7]]) * inv);
                    }
                    std::copy_n(ids, depth_k, all_ids.data() + r * ranks_total + kb * depth_k);
                }
                spec_active[kb] = true;
            } else {
                ms->momentum.predict_topk(target, kb, graph_epoch, pf_block, rows, kb_k, all_ids.data(), ranks_total,
                                          depth_k);
            }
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
        if (kb < 2 && spec_active[kb]) {
            const float threshold = kb ? 0.12f : 0.06f;
            const auto * spec_scores = scores_by_horizon[kb];
            pred.clear();
            for (int e = 0; e < 256; ++e) {
                if (spec_scores[e] >= threshold) {
                    pred.push_back(e);
                }
            }
            std::sort(pred.begin(), pred.end(), [&](int a, int b) { return spec_scores[a] > spec_scores[b]; });
        } else if (rows > 1) {
            llama_moe::precision_filter_predicted_experts(
                    all_ids.data(), rows, ranks_total, kb, block_stride, active_width, n_expert,
                    far_horizon, pred);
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
        // Shift reads earlier only for the learned two-layer predictor.
        // Never increase the adaptive per-layer budget or affect other horizons.
        constexpr int32_t requested_far = 4;
        const int32_t far_uncached_cap = kb == 1 && spec_active[1]
            ? std::min(total_uncached_cap, requested_far)
            : adaptive_lookahead.effective_uncached_cap(true, eff_pf_depth);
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
              layers[(size_t) target].stage2_hot.load(std::memory_order_acquire) ||
              (env.dsp_slot_map_stage2 && env.dsp_slot_map_stage2_streak == 0)))) {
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

void llama_moe_slot_runtime::impl::process_record_and_log_layer(
        int layer, layer_state & state, const ggml_tensor * expert_ids, int n_unique,
        int32_t resident_at_lookup, bool window_mode, bool managed, const install_timing & timing) {
    const auto & experts = state.scratch_experts;
    const auto & requested = state.scratch_requested;
    auto & pending = state.scratch_pending;
    const bool decode = expert_ids->ne[1] == 1;
    // 命中率扫描：decode 记录整批的 E（真实用到）；prefill 只记**最后一个 token** 的 E
    // （用于判断 prefill 能否给 decode 留初始缓存）。
    if (sweep_fp) {
        if (decode) {
            auto & used = state.scratch_used;
            used.clear();
            if (used.capacity() < 32) {
                used.reserve(32);
            }
            for (int32_t e = 0; e < n_expert; ++e) {
                if (requested[e]) {
                    used.push_back(e);
                }
            }
            sweep_write(layer, used, sweep_pred[layer]);
        } else {
            sweep_write_prefill(layer, experts.data(),
                                       (int) expert_ids->ne[0], (int) expert_ids->ne[1]);
        }
    }

    const int n_tokens = (int) expert_ids->ne[1];
    const int n_used = (int) expert_ids->ne[0];
    const int n_miss = (int) pending.size();
    const int n_hit = n_unique - n_miss;
    demand_miss_sum.fetch_add((uint64_t) n_miss, std::memory_order_relaxed);
    // Count every layer and batch, including multi-token draft verification.
    // Periodic ubatch diagnostics sample batches and cannot establish this rate.
    if (window_mode) {
        window_unique += (uint64_t) n_unique;
        window_miss += (uint64_t) (managed ? n_unique - resident_at_lookup : n_miss);
    } else {
        bank_unique += (uint64_t) n_unique;
        bank_miss += (uint64_t) n_miss;
    }

    if (layer == first_moe_layer) {
        if (cur.n_layers > 0) {
            flush_ubatch(cur.n_tokens <= 1 ? "decode" : "prefill",
                cur.n_tokens <= 1 ? n_decode_step : n_prefill_ubatch);
        }
        if (n_tokens <= 1) {
            n_decode_step++;
            miss_per_layer_steps++;   // 每 decode 步一次（不是每层）
        } else {
            n_prefill_ubatch++;
        }
        cur.n_tokens = n_tokens;
        cur.n_used = n_used;
    }

    cur.n_layers++;
    cur.unique_sum += n_unique;
    cur.miss_sum += n_miss;
    cur.n_th = std::max(cur.n_th, timing.n_th);
    cur.pack_layers += state.pack_ok ? 1 : 0;
    cur.wall_ns += timing.wall_ns;
    cur.pread_sum_ns += timing.pread_sum_ns;
    cur.bytes += timing.bytes;
    cur.unit_total_sum_ns += timing.unit_total_sum_ns;
    cur.sum_layer_max_read_ns += timing.unit_total_max_ns;
    cur.sum_layer_max_pread_ns += timing.pread_seg_max_ns;
    cur.sum_layer_max_copy_ns += timing.copy_seg_max_ns;
    cur.pread_calls += timing.pread_calls;
    cur.pread_bytes += timing.pread_bytes;
    cur.copy_bytes += timing.copy_bytes;
    cur.units += timing.units;
    if (window_mode && n_tokens <= 1 && layer < (int) miss_per_layer.size()) {
        miss_per_layer[(size_t) layer] += (uint64_t) n_miss;
    }

    const uint64_t ubatch_idx = n_tokens <= 1 ? n_decode_step : n_prefill_ubatch;
    const bool sample_layer = (layer == first_moe_layer || layer == first_moe_layer + 1 ||
        layer == last_moe_layer / 2 || layer == last_moe_layer);
    if (ubatch_idx <= 2 && sample_layer && (n_miss > 0 || layer == first_moe_layer)) {
        moe_log("layer l=%d tok=%d used=%d unique=%d miss=%d hit=%d pack=%d nth=%d "
                "pread_wall=%.1fms pread_sum=%.1fms pread_max=%.1fms bytes=%.1fMiB par=%.2f",
            layer, n_tokens, n_used, n_unique, n_miss, n_hit,
            timing.pack ? 1 : 0, timing.n_th,
            llama_moe_slot_runtime::impl::ms_of(timing.wall_ns),
            llama_moe_slot_runtime::impl::ms_of(timing.pread_sum_ns),
            llama_moe_slot_runtime::impl::ms_of(timing.pread_max_ns),
            llama_moe_slot_runtime::impl::mib_of(timing.bytes),
            llama_moe_slot_runtime::impl::par_of(timing.pread_sum_ns, timing.wall_ns));
    }

    if (env.q4_io_timing && io_round_active && layer == last_moe_layer) {
        const int64_t round_wall = now_ns() - io_round_begin_ns;
        const q4_self_io self_end = q4_read_self_io();
        const uint64_t pread_calls = io_direct.pread_calls.load(std::memory_order_relaxed)
            - io_round_start_pread_calls;
        const uint64_t pread_bytes = io_direct.pread_bytes.load(std::memory_order_relaxed)
            - io_round_start_pread_bytes;
        const uint64_t copy_bytes = io_direct.copy_bytes.load(std::memory_order_relaxed)
            - io_round_start_copy_bytes;
        const uint64_t direct_ok = io_direct.direct_ok.load(std::memory_order_relaxed)
            - io_round_start_direct_ok;
        const uint64_t direct_fallback = io_direct.direct_fallback.load(std::memory_order_relaxed)
            - io_round_start_direct_fallback;
        const uint64_t all_bytes = io_bytes_all.load(std::memory_order_relaxed)
            - io_round_start_io_bytes;
        const uint64_t all_calls = io_calls_all.load(std::memory_order_relaxed)
            - io_round_start_io_calls;
        const bool self_ok = io_round_self_start.ok && self_end.ok;
        const uint64_t self_rchar = self_ok ? self_end.rchar - io_round_self_start.rchar : 0;
        const uint64_t self_read = self_ok ? self_end.read_bytes - io_round_self_start.read_bytes : 0;
        const uint64_t self_syscr = self_ok ? self_end.syscr - io_round_self_start.syscr : 0;
        moe_log("q4io-round schema=1 apk_sha=%s round=%llu kind=%s layers=%d wall_ns=%lld "
                "unit_total_sum_ns=%lld sum_max_read_ns=%lld sum_max_pread_ns=%lld sum_max_copy_ns=%lld "
                "syscalls=%llu bytes=%llu copy_bytes=%llu direct_ok=%llu direct_fallback=%llu "
                "self_io_ok=%d self_io_rchar=%llu self_io_read_bytes=%llu self_io_syscr=%llu "
                "io_bytes_all=%llu io_calls=%llu",
            env.q4_io_apk_sha.c_str(),
            (unsigned long long) (n_tokens <= 1 ? n_decode_step : n_prefill_ubatch),
            n_tokens <= 1 ? "decode" : "prefill", cur.n_layers,
            (long long) round_wall,
            (long long) cur.unit_total_sum_ns,
            (long long) cur.sum_layer_max_read_ns,
            (long long) cur.sum_layer_max_pread_ns,
            (long long) cur.sum_layer_max_copy_ns,
            (unsigned long long) pread_calls,
            (unsigned long long) pread_bytes,
            (unsigned long long) copy_bytes,
            (unsigned long long) direct_ok,
            (unsigned long long) direct_fallback,
            self_ok ? 1 : 0,
            (unsigned long long) self_rchar,
            (unsigned long long) self_read,
            (unsigned long long) self_syscr,
            (unsigned long long) all_bytes,
            (unsigned long long) all_calls);
        io_round_active = false;
    }

    if (layer == last_moe_layer - 1 && n_tokens > 8 &&
        (prefill_ram_hits.load(std::memory_order_relaxed) > 0 ||
         prefill_pf_submitted.load(std::memory_order_relaxed) > 0)) {
        moe_log("prefill-accel-chunk: tok=%d dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu",
                n_tokens,
                (unsigned long long) prefill_ram_hits.load(std::memory_order_relaxed),
                (double) prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                (unsigned long long) prefill_pf_submitted.load(std::memory_order_relaxed),
                (unsigned long long) prefill_pf_hits.load(std::memory_order_relaxed));
    }
    if (layer == last_moe_layer) {
        const char * kind = n_tokens <= 1 ? "decode" : "prefill";
        const uint64_t idx = n_tokens <= 1 ? n_decode_step : n_prefill_ubatch;
        if (should_log_ubatch(n_tokens, idx)) {
            flush_ubatch(kind, idx);
        } else {
            cur = llama_moe_slot_runtime::impl::ubatch_acc{};
        }
        if (n_tokens > 8 && (prefill_ram_hits.load(std::memory_order_relaxed) > 0 ||
                             prefill_pf_submitted.load(std::memory_order_relaxed) > 0)) {
            moe_log("prefill-accel-chunk: tok=%d dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu",
                    n_tokens,
                    (unsigned long long) prefill_ram_hits.load(std::memory_order_relaxed),
                    (double) prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                    (unsigned long long) prefill_pf_submitted.load(std::memory_order_relaxed),
                    (unsigned long long) prefill_pf_hits.load(std::memory_order_relaxed));
        }
        // 显式设置 MERGE_READS / MERGE_PREFETCH 时每步一行；默认关闭时零开销、零新行。
        log_merge_gate_step();
        if (idx == 8 || (idx > 8 && (idx % 8) == 0)) {
            log_io(kind);
        }
    }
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
                prefill_pf_submit(layer + 1, std::move(pf_unique));
            }
        } else {
            const int pf_all_rows = prefill_prefetch_all_rows_effective();
            if (llama_moe_slot_runtime::should_prefill_prefetch_all(n_rows, pf_all_rows)) {
                std::vector<int32_t> pf_unique((size_t) n_expert);
                for (int32_t e = 0; e < n_expert; ++e) {
                    pf_unique[(size_t) e] = e;
                }
                prefill_pf_submit(layer + 1, std::move(pf_unique));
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

    // Lazy exception-safety guard: only zero-fill slot_ids if process() exits
    // abnormally without committing valid slot_ids (run_graph_op swallows
    // exceptions, so DSP must never read stale slot IDs on error).
    llama_moe_slot_runtime::impl::safe_slot_ids_guard safe_slots{pimpl.get(), slot_ids};
    if (pimpl->has_step_error()) {
        const size_t n = (size_t) slot_ids->ne[0] * (size_t) slot_ids->ne[1];
        std::vector<int32_t> masked(n, -1);
        safe_slots.commit(masked);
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
    bool paging_evicted = false;
    pimpl->process_build_pending(layer, state, window_mode, managed, prefill_pf_mode,
        deferred, shared_decode, n_used, alloc_lo, alloc_hi, has_keep, paging_evicted, trace_context);

    llama_moe_slot_runtime::impl::io_trace_payload needed_trace{trace_context, -1, 0};
    size_t io_needed_count = 0;
    if (managed && (pimpl->io_budget || pimpl->handoff_trace.enabled())) {
        io_needed_count = pimpl->process_prepare_install_budget(layer, state, trace_context, needed_trace);
    }
    pimpl->unique_sum.fetch_add(n_unique, std::memory_order_relaxed);

    const auto timing = pimpl->process_install_demand(layer, state, managed, window_mode,
        process_lock, trace_context, needed_trace, io_needed_count);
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

void llama_moe_slot_runtime::process_decode_phase_a(
        int layer,
        const ggml_tensor * expert_ids,
        ggml_tensor * ids_a,
        const ggml_tensor * lookahead_pred) {
    if (!uses_layer(layer) ||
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

    llama_moe_slot_runtime::impl::safe_slot_ids_guard safe_slots{pimpl.get(), ids_a};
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
            for (const auto & item : plist) {
                if (item.slot >= 0 && (size_t) item.slot < state.slot_to_expert.size() &&
                    state.slot_to_expert[(size_t) item.slot] == kSlotPending) {
                    pimpl->clear_legacy_pf_fresh(state, item.slot, false);
                    state.slot_to_expert[(size_t) item.slot] = kSlotFree;
                }
                if (item.expert >= 0 && (size_t) item.expert < state.expert_to_slot.size() &&
                    state.expert_to_slot[(size_t) item.expert] == item.slot) {
                    state.expert_to_slot[(size_t) item.expert] = kSlotFree;
                    pimpl->mark_stage2_table_dirty(state);
                }
            }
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
// Compatibility overloads for the A2 call sites merged from main. The branch
// implementation keeps its own deferred list; ignore the phase flag.
ggml_tensor * llama_moe_slot_runtime::build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer, bool deferred) {
    if (!uses_layer(layer)) {
        return expert_ids;
    }
    // Only defer matmul_split misses when the caller actually emits a Phase B
    // deferred trigger; fused/LoRA fallbacks pass deferred=false and must read all misses.
    auto & ud = deferred ? pimpl->userdata_deferred[(size_t) layer] : pimpl->userdata[(size_t) layer];
    ggml_tensor * pred = pimpl->lookahead_pending;
    pimpl->lookahead_pending = nullptr;
    if ((pimpl->lookahead.enabled || prefill_prefetch_enabled()) && pred) {
        return ggml_map_custom2(ctx, expert_ids, pred, map_custom_lookahead, 1, &ud);
    }
    return ggml_map_custom1(ctx, expert_ids, map_custom, 1, &ud);
}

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
