// MoE slot runtime: core lifecycle (ctor/dtor), decode window resolution,
// shared-decode parking, C-ABI map_custom callbacks, graph tensor builders,
// and lightweight public API forwarding.

#include "llama-moe-slot-impl.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-batch.h"
#include "llama-moe-shared-pf-pool.h"
#include "llama-moe-dsp-slot-plan.h"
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
    const size_t median_pack_bytes = compute_median_pack_bytes();
    if (lookahead.enabled) {
        moe_log("adaptive-lookahead: enabled=%d configured=%d effective=%d window=%d min_residency=%d%% stage2_warm_promote=%d pack_kib=%zu uncached_cap=%d/%d",
                (int) adaptive_lookahead.enabled(),
                (int) adaptive_lookahead.configured_depth(),
                (int) effective_lookahead_depth(),
                (int) env.lookahead_adaptive_window,
                (int) env.lookahead_adaptive_min_residency,
                (int) env.dsp_slot_map_stage2_warm_promote,
                (size_t) (median_pack_bytes / 1024u),
                (int) adaptive_lookahead.effective_uncached_cap(true, effective_lookahead_depth()),
                (int) adaptive_lookahead.effective_uncached_cap(false, effective_lookahead_depth()));
    }
    resolve_decode_window();
    if (decode_window > 0 && n_expert > 0) {
        const double init_res_pct = compute_current_residency_pct();
        adaptive_lookahead.set_pack_profile(median_pack_bytes, init_res_pct);
        if (lookahead.enabled) {
            moe_log("adaptive-lookahead: profile pack_kib=%zu init_res=%.1f%% uncached_cap=%d/%d",
                    (size_t) (median_pack_bytes / 1024u), init_res_pct,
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
    {
        int n_ds_active = 0;
        int n_ds_enabled = 0;
        int64_t sum_window_slots = 0;
        size_t sample_exp_bytes = 0;
        const int probe_rows = std::max(1, (int) window_max_rows);
        for (int il = 0; il < (int) layers.size(); ++il) {
            if (!layers[(size_t) il].enabled) continue;
            ++n_ds_enabled;
            sum_window_slots += layers[(size_t) il].window_width;
            if (sample_exp_bytes == 0) sample_exp_bytes = layer_expert_bytes(layers[(size_t) il]);
            if (decode_split_layer_enabled(il, probe_rows, probe_rows)) ++n_ds_active;
        }
        uint32_t res_num = 0;
        uint32_t res_den = 0;
        compute_partial_residency(res_num, res_den);
        llama_moe::stage2_residency_input res_in{};
        res_in.chunk_paging          = chunk_paging && pager != nullptr;
        res_in.pager_budget_chunks   = pager ? pager->budget() : 0;
        res_in.pager_resident_chunks = pager ? pager->resident_chunks() : 0;
        res_in.pager_slots_per_chunk = pager ? pager->slots_per_chunk() : 0;
        res_in.pager_n_layers        = pager ? pager->n_layers() : 0;
        res_in.sum_window_slots      = sum_window_slots;
        res_in.n_enabled_layers      = n_ds_enabled;
        res_in.partial_res_num       = res_num;
        res_in.partial_res_den       = res_den;
        res_in.n_expert              = n_expert;
        const int32_t phys_avg_slots = llama_moe::resolve_stage2_phys_avg_slots(res_in);

        llama_moe::stage2_policy_input s2_in{};
        s2_in.explicit_stage2     = env.dsp_slot_map_stage2_explicit;
        s2_in.env_stage2          = env.dsp_slot_map_stage2;
        s2_in.explicit_streak     = env.dsp_slot_map_stage2_streak_explicit;
        s2_in.env_streak          = env.dsp_slot_map_stage2_streak;
        s2_in.explicit_warm       = env.dsp_slot_map_stage2_warm_promote_explicit;
        s2_in.env_warm            = env.dsp_slot_map_stage2_warm_promote;
        // Keep automatic Stage-2 selection OFF by default; explicit
        // LLAMA_MOE_DSP_SLOT_MAP_STAGE2=1 opts into the hardened Stage-2 path.
        s2_in.allow_auto          = false;
        s2_in.n_expert            = n_expert;
        s2_in.phys_avg_slots      = phys_avg_slots;
        s2_in.decode_split_layers = n_ds_active;
        s2_in.shared_decode       = (shared_decode_cache != nullptr);
        s2_in.direct_buft         = (direct_buft != nullptr);
        s2_in.matmul_split        = matmul_split;
        const auto s2_res = llama_moe::resolve_stage2_policy(s2_in);
        env.dsp_slot_map_stage2              = s2_res.enabled;
        env.dsp_slot_map_stage2_streak       = s2_res.streak;
        env.dsp_slot_map_stage2_warm_promote = s2_res.warm_promote;
        stage2_auto_max_rows                 = env.dsp_stage2_fixed_window ? 1 : s2_res.max_rows;
        if (s2_res.auto_selected || s2_in.explicit_stage2) {
            moe_log("dsp-slot-stage2: policy=%s enabled=%d phys_avg=%d/%d (%.1f%%) streak=%d max_rows=%d warm_promote=%d decode_split_layers=%d",
                    s2_res.auto_selected ? "auto" : "explicit",
                    s2_res.enabled ? 1 : 0,
                    (int) phys_avg_slots, (int) n_expert,
                    n_expert > 0 ? (100.0 * (double) phys_avg_slots / (double) n_expert) : 0.0,
                    (int) s2_res.streak,
                    (int) stage2_effective_max_rows(),
                    s2_res.warm_promote ? 1 : 0,
                    n_ds_active);
        }
        init_dsp_slot_tables();
        try_preload_full_resident_identity();
        if (env.prewarm_fill_empty && decode_window > 0 &&
            !full_resident_identity_active.load(std::memory_order_acquire) &&
            !progressive_boot.pending() &&
            !model.moe_phase_reuse()) {
            prewarm_fill_empty_slots(-1);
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
            const int32_t c_il = moe_idx < per_layer_c.size() ? per_layer_c[moe_idx] : decode_window.load(std::memory_order_relaxed);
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
    if (hot_cache_active) {
        maybe_save_hot_cache(/*force=*/true);
    }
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
    report_stage2_attribution();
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
    if (physical_mode) {
        uint64_t lost = 0, reload = 0, demand = 0;
        for (auto & st : layers) if (st.manager) {
            std::lock_guard<std::mutex> lock(st.mutex);
            lost += st.manager->displaced;
            reload += st.manager->reinstalled;
            demand += st.manager->demand_reinstalled;
        }
        moe_log("physical loans lost=%llu reinstalled=%llu demand=%llu",
                (unsigned long long) lost, (unsigned long long) reload, (unsigned long long) demand);
    }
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
    if (hot_cache_active) {
        maybe_save_hot_cache(/*force=*/false);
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
    prefill_pf_l0_turn_tokens_hint.store(0, std::memory_order_release);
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



namespace {

template <typename Fn>
void invoke_custom_op_noexcept(
        llama_moe_slot_runtime * rt,
        int layer,
        ggml_tensor * dst,
        bool partial_scatter,
        const char * op_name,
        Fn && fn) noexcept {
    try {
        fn();
    } catch (const std::exception & e) {
        if (rt) {
            rt->handle_custom_op_exception(layer, dst, partial_scatter, op_name, e.what());
        }
    } catch (...) {
        if (rt) {
            rt->handle_custom_op_exception(layer, dst, partial_scatter, op_name, "unknown exception");
        }
    }
}

} // namespace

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
    if (!data || !data->runtime) {
        return;
    }
    invoke_custom_op_noexcept(
            data->runtime, data->layer, dst, /*partial_scatter=*/false, "map_custom_slab",
            [&]() {
                const int64_t t0 = now_ns();
                data->runtime->process(data->layer, expert_ids, dst, data->deferred);
                data->runtime->add_process_ns(now_ns() - t0);
            });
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
    if (!data || !data->runtime) {
        return;
    }
    invoke_custom_op_noexcept(
            data->runtime, data->layer, dst, /*partial_scatter=*/false, "map_custom",
            [&]() {
                // 这里在**图执行期间**被调用（CPU 自定义 op），所以这段耗时直接落在关键路径上。
                // 每层一次、每 token 40 次，量出来才能知道它是不是瓶颈。
                const int64_t t0 = now_ns();
                // process() 在 first_moe_layer 上会递增 graph_epoch；MAP_BEGIN/END 必须带同一个
                // epoch，否则每 verify 的第一层会被记到上一轮。
                auto * pimpl = data->runtime->pimpl.get();
                const uint64_t epoch = pimpl->graph_epoch + (data->layer == pimpl->first_moe_layer ? 1 : 0);
                const moe_handoff_context map_context = {0, epoch, data->layer, src ? (int32_t) src->ne[1] : 0, "graph", 0, "graph"};
                moe_handoff_map_span map_span(&pimpl->handoff_trace, map_context, t0);
                data->runtime->process(data->layer, src, dst, data->deferred);
                const int64_t t1 = now_ns();
                data->runtime->add_process_ns(t1 - t0);
                map_span.finish(t1);
            });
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
    if (!data || !data->runtime) {
        return;
    }
    invoke_custom_op_noexcept(
            data->runtime, data->layer, dst, /*partial_scatter=*/false, "map_custom_lookahead",
            [&]() {
                const int64_t t0 = now_ns();
                auto * pimpl = data->runtime->pimpl.get();
                const uint64_t epoch = pimpl->graph_epoch + (data->layer == pimpl->first_moe_layer ? 1 : 0);
                const moe_handoff_context map_context = {0, epoch, data->layer, a ? (int32_t) a->ne[1] : 0, "graph", 0, "graph"};
                moe_handoff_map_span map_span(&pimpl->handoff_trace, map_context, t0);
                data->runtime->process(data->layer, a, dst, data->deferred, b);
                const int64_t t1 = now_ns();
                data->runtime->add_process_ns(t1 - t0);
                map_span.finish(t1);
            });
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
    if (!data || !data->runtime) {
        return;
    }
    invoke_custom_op_noexcept(
            data->runtime, data->layer, dst, /*partial_scatter=*/true, "map_custom_prefill_a",
            [&]() {
                const int64_t t0 = now_ns();
                data->runtime->process(data->layer, src, dst, /*deferred=*/true, nullptr);
                data->runtime->add_process_ns(now_ns() - t0);
            });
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
    if (!data || !data->runtime) {
        return;
    }
    invoke_custom_op_noexcept(
            data->runtime, data->layer, dst, /*partial_scatter=*/true, "map_custom_prefill_a_lookahead",
            [&]() {
                const int64_t t0 = now_ns();
                data->runtime->process(data->layer, a, dst, /*deferred=*/true, b);
                data->runtime->add_process_ns(now_ns() - t0);
            });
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
    if (!data || !data->runtime) {
        return;
    }
    invoke_custom_op_noexcept(
            data->runtime, data->layer, dst, /*partial_scatter=*/true, "map_custom_prefill_b",
            [&]() {
                const int64_t t0 = now_ns();
                data->runtime->process_prefill_phase_b(data->layer, dst);
                data->runtime->add_process_ns(now_ns() - t0);
            });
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
    if (!data || !data->runtime) {
        return;
    }
    invoke_custom_op_noexcept(
            data->runtime, data->layer, dst, /*partial_scatter=*/true, "map_custom_decode_a",
            [&]() {
                const int64_t t0 = now_ns();
                data->runtime->process_decode_phase_a(data->layer, src, dst, nullptr);
                data->runtime->add_process_ns(now_ns() - t0);
            });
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
    if (!data || !data->runtime) {
        return;
    }
    invoke_custom_op_noexcept(
            data->runtime, data->layer, dst, /*partial_scatter=*/true, "map_custom_decode_a_lookahead",
            [&]() {
                const int64_t t0 = now_ns();
                data->runtime->process_decode_phase_a(data->layer, a, dst, b);
                data->runtime->add_process_ns(now_ns() - t0);
            });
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
    if (!data || !data->runtime) {
        return;
    }
    invoke_custom_op_noexcept(
            data->runtime, data->layer, dst, /*partial_scatter=*/true, "map_custom_decode_b",
            [&]() {
                const int64_t t0 = now_ns();
                data->runtime->process_decode_phase_b(data->layer, dst);
                data->runtime->add_process_ns(now_ns() - t0);
            });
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
    if (!data || !data->runtime) {
        return;
    }
    invoke_custom_op_noexcept(
            data->runtime, data->layer, dst, /*partial_scatter=*/false, "map_custom_deferred",
            [&]() {
                if (data->runtime->has_step_error()) {
                    data->runtime->pimpl->discard_layer_transient_state(data->layer);
                    data->runtime->pimpl->write_error_slot_ids(data->layer, dst, /*partial_scatter=*/false);
                    return;
                }
                if (!dst || !dst->data || !a || !a->data || ggml_nbytes(dst) < ggml_nbytes(a)) {
                    throw std::runtime_error("invalid MoE deferred trigger tensors");
                }
                memcpy(dst->data, a->data, ggml_nbytes(a));
                data->runtime->process_deferred(data->layer);
            });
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
    return pimpl->decode_window.load(std::memory_order_relaxed);
}

int llama_moe_slot_runtime::window_max_rows() const {
    return pimpl->window_max_rows.load(std::memory_order_relaxed);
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

bool llama_moe_slot_runtime::unified_window_init(llama_memory_hybrid_idx & cache, size_t cap, bool verify) {
    auto & s = *pimpl;
    auto * attn = cache.get_mem_attn();
    auto * idx = cache.get_mem_idx();
    const int32_t ceiling = llama_unified::window_ceiling(
            s.chunk_paging_budget_chunks, s.chunk_paging_full_budget_chunks);
    if (!cap || !attn || !idx || !attn->is_paged() || !idx->is_paged() || !s.dynamic_window ||
        !attn->can_revert_append() || !idx->can_revert_append() ||
        s.decode_window <= 0 || !s.window_bytes || !s.chunk_paging || !s.pager ||
        s.chunk_paging_pool_chunks_eff || !s.chunk_paging_chunk_bytes || !s.pf_delta_pool_active ||
        s.pf_delta_groups.size() != 1 || !s.slot_manager_enabled() || ceiling <= 0 ||
        s.pf_delta_chunk_slots <= 0 || !s.pf_delta_groups.front().expert_stride ||
        s.pf_delta_groups.front().expert_stride > SIZE_MAX / size_t(s.pf_delta_chunk_slots) ||
        !s.engram.init(s.model.per_layer_tok_embd)) {
        return false;
    }
    s.physical_mode = true;
    s.physical_verify = verify;
    // The shared prefill group uses its largest layer stride even on
    // mixed layouts. Decode's average chunk size can be much smaller.
    s.window_unit = s.pf_delta_groups.front().expert_stride * size_t(s.pf_delta_chunk_slots);
    s.window_ceiling = ceiling;
    s.window_budget = cap;
    s.unified_cache = &cache;
    attn->physical_pool = idx->physical_pool = this;
    return true;
}

std::shared_ptr<llama_physical::slice> llama_moe_slot_runtime::physical_kv(
        ggml_backend_buffer_type_t bt, size_t bytes) {
    auto & s = *pimpl;
    if (!s.physical_mode || !bytes || bytes > s.window_unit || !s.chunk_paging || !s.pager ||
        decode_in_flight() || s.paging_quarantined_bytes) return {};
    const auto align = ggml_backend_buft_get_alignment(bt);
    if (!align || bytes % align || !llama_physical::proc<void *>(bt, "ggml_backend_hexagon_handoff")) return {};
    for (auto & f : s.frames) {
        if (ggml_backend_buffer_get_type(f->buf) != bt) continue;
        auto lease = llama_physical::frame::reserve(f,bytes);
        if (lease) {
            moe_log("physical kv buf=%p off=%zu bytes=%zu live=%zu", (void *)f->buf,lease->offset,bytes,f->live());
            return lease;
        }
    }
    // Only transfer a growth page when a new KV group does not fit an
    // existing one. Initial and single-page rollback remain independent.
    auto f = s.borrow_frame(bt);
    if (!f) return {};
    s.frames.push_back(f);
    moe_log("physical kv buf=%p off=0 bytes=%zu live=%zu", (void *)f->buf,bytes,bytes);
    return llama_physical::frame::reserve(f,bytes);
}

bool llama_moe_slot_runtime::physical_engram() const {
    return pimpl->physical_mode && !pimpl->frames.empty();
}

void llama_moe_slot_runtime::physical_gather(const ggml_tensor * src, const std::vector<int32_t> & idx, float * out) {
    auto & s = *pimpl;
    const size_t width = src->ne[0]*sizeof(float);
    const auto convert = ggml_get_type_traits(src->type)->to_float;
    GGML_ASSERT(src->data && (convert || src->type == GGML_TYPE_F32));
    // Cache decoded rows in slack only. Never reclaim an expert solely
    // to cache a row. A new KV lease invalidates overlapped tail tags.
    llama_physical::frame * best = nullptr;
    size_t slots = 0;
    for (auto & f : s.frames) {
        const size_t n = (f->capacity-f->end())/width;
        if (n > slots) { best = f.get(); slots = n; }
    }
    if (best) {
        if (best->row_bytes != width) best->tags.clear();
        best->row_bytes = width;
        best->tags.resize(slots,-1);
    }
    size_t hits = 0;
    std::vector<float> reference;
    if (s.physical_verify) reference.resize(src->ne[0]);
    for (int32_t row : idx) {
        GGML_ASSERT(row >= 0 && row < src->ne[1]);
        const size_t slot = slots ? size_t(row)%slots : 0;
        auto * dest = !best ? out : reinterpret_cast<float *>(
                static_cast<char *>(ggml_backend_buffer_get_base(best->buf))+best->capacity-(slot+1)*width);
        if (best && best->tags[slot] == row) {
            ++hits;
        } else {
            const auto * input = static_cast<const char *>(src->data)+row*src->nb[1];
            if (convert) convert(input,dest,src->ne[0]);
            else memcpy(dest,input,width);
            if (best) best->tags[slot] = row;
        }
        if (s.physical_verify) {
            const auto * input = static_cast<const char *>(src->data)+row*src->nb[1];
            if (convert) convert(input,reference.data(),src->ne[0]);
            else memcpy(reference.data(),input,width);
            GGML_ASSERT(memcmp(reference.data(),dest,width) == 0);
        }
        if (best) memcpy(out,dest,width);
        out += src->ne[0];
    }
    if (s.physical_verify && s.engram.in_prefill) moe_log("physical verified rows=%zu", idx.size());
    if (best && s.engram.in_prefill) {
        moe_log("physical engram buf=%p kv_end=%zu slots=%zu rows=%zu hits=%zu",
                (void *)best->buf,best->end(),slots,idx.size(),hits);
    }
}

size_t llama_moe_slot_runtime::shared_kv_bytes() const {
    size_t n = 0;
    for (const auto & f : pimpl->frames) n += f->live();
    return n;
}

// The persistent QSA block keys follow the indexer's actual backing,
// independently of the optional Flash KV hot-block LRU.
size_t llama_moe_slot_runtime::impl::window_index_bytes() const {
    return unified_cache->get_mem_idx()->unified_bytes() + unified_cache->get_blk_cache_bytes();
}

// Project the final resident KV footprint, excluding the staging and LRU
// storage replaced by the restore. System pressure checks its allocation peak
// separately. Capture this value before an idle eviction removes the tensors.
size_t llama_moe_slot_runtime::resident_window_kv_bytes() const {
    auto & s = *pimpl;
    if (!s.physical_mode) return 0;
    const auto * kv = s.unified_cache->get_mem_attn();
    const auto stream = kv->flash_streaming_usage();
    const size_t attn = kv->unified_bytes();
    return attn - std::min(attn, stream.host) + stream.backend_saved + s.window_index_bytes();
}

// A transfer changes ownership, never the size of a live mapping. Include
// quarantine until the backend confirms a release. KV already includes the
// live slices, so add only the remainder of each parent buffer.
size_t llama_moe_slot_runtime::impl::window_backing_bytes(size_t kv) const {
    size_t used = kv + chunk_paging_mapped_bytes + paging_quarantined_bytes.load();
    for (const auto & f : frames) used += f->capacity - f->live();
    return used;
}

size_t llama_moe_slot_runtime::window_backing_bytes() const {
    auto & s = *pimpl;
    // The trim caller accounts for the block cache before and after its
    // own capacity update.
    return s.physical_mode ? s.window_backing_bytes(
            s.unified_cache->get_mem_attn()->unified_bytes() + s.unified_cache->get_mem_idx()->unified_bytes()) : 0;
}

// Called after draining transient banks, or while they are inactive.
size_t llama_moe_slot_runtime::impl::window_excess(size_t kv) const {
    const size_t used = window_backing_bytes(kv) + prefill_bank_bytes + engram.charge;
    return used - std::min(used, window_budget);
}

bool llama_moe_slot_runtime::impl::can_grow_window(size_t bytes) const {
    if (paging_quarantined_bytes || pf_delta_in_use.load(std::memory_order_acquire) ||
        pf_delta_prealloc_active.load(std::memory_order_acquire) ||
        unified_cache->is_evicted() ||
        size_t(pager->resident_chunks()) + frames.size() >= size_t(window_ceiling)) {
        return false;
    }
    size_t hot = 0;
    const auto * unified_attn = unified_cache->get_mem_attn();
    const size_t current = unified_attn->unified_bytes(&hot) + window_index_bytes();
    // Preserve the published LRU allowance even during a pressure
    // release. A high watermark can reopen it before the next graph.
    const size_t room = std::max(unified_attn->flash_streaming_qsa_cache_capacity_bytes(),
                                 unified_attn->flash_streaming_qsa_cache_restore_bytes());
    return window_excess(current + (room - std::min(room, hot)) + bytes) == 0;
}

bool llama_moe_slot_runtime::admit_window_restore(size_t resident_kv) {
    auto & s = *pimpl;
    if (!s.physical_mode) return true;
    if (decode_in_flight() || s.paging_quarantined_bytes) return false;
    s.release_pf_delta_pool();
    if (const size_t need = s.window_excess(resident_kv)) {
        release_unused_frames(need);
        if (const size_t rest = s.window_excess(resident_kv)) {
            s.release_window_slabs(rest);
            s.clamp_pager_budget();
        }
    }
    return !s.paging_quarantined_bytes && !s.window_excess(resident_kv);
}

size_t llama_moe_slot_runtime::impl::drop_frame(llama_physical::frame & f) {
    GGML_ASSERT(f.buf && !f.live());
    const uintptr_t address = reinterpret_cast<uintptr_t>(f.buf);
    const size_t bytes = f.release();
    if (bytes) {
        moe_log("physical release buf=%p bytes=%zu", reinterpret_cast<void *>(address), bytes);
    } else {
        paging_quarantined_bytes += f.capacity;
        chunk_paging_alloc_blocked = true;
    }
    return bytes;
}

// Only the synchronized owner can detach a parent mapping. Keep live
// slices and outstanding references intact even during explicit trim.
size_t llama_moe_slot_runtime::release_unused_frames(size_t target) {
    auto & s = *pimpl;
    if (!s.physical_mode || decode_in_flight()) return 0;
    size_t released = 0;
    for (auto it = s.frames.begin(); it != s.frames.end() && released < target;) {
        auto & f = **it;
        if (it->use_count() != 1 || f.live()) { ++it; continue; }
        const size_t bytes = s.drop_frame(f);
        released += bytes;
        it = s.frames.erase(it);
        if (!bytes) break;
    }
    return released;
}

// Soft working-set budget at a synchronized target graph boundary. A
// resize invalidates existing window bindings. Never rebuild for growth
// during verification, or resize while an expert read still owns a slot.
bool llama_moe_slot_runtime::unified_window_step(size_t headroom, const llama_ubatch & ubatch,
        const llama_kv_cache_context * attn, uint32_t staging_tokens, size_t & shortfall) {
    auto & s = *pimpl;
    shortfall = 0;
    // Only a measured deficit is a capacity error. A failed unmap leaves a
    // quarantined mapping and must still surface as an execution failure.
    const auto deny = [&](size_t bytes) {
        if (!s.paging_quarantined_bytes) shortfall = bytes;
        return false;
    };
    size_t hot = 0;
    auto * unified_attn = s.unified_cache->get_mem_attn();
    const size_t attn_bytes = unified_attn->unified_bytes(&hot, staging_tokens);
    // Price mandatory KV first. The QSA LRU is optional and can grow during gather.
    const size_t kv = attn_bytes - hot + s.window_index_bytes();
    const size_t fixed = kv + s.prefill_bank_bytes;
    if (s.chunk_paging) {
        // Use the native Ready pager. Its free transaction checks pins and
        // pending reads, unmaps one cold backing and preserves the other slots.
        if (!s.pager || decode_in_flight() || s.paging_quarantined_bytes) return false;
        if (!attn) return false;
        // Finish asynchronous ledger updates before pricing or recycling banks.
        s.join_pf_delta_prealloc(/*cancel=*/false);
        if (s.paging_quarantined_bytes) return false;
        const bool first = !s.engram.charge;
        s.engram.indices = llama_qwen4_ple_indices(s.model.hparams, &ubatch, attn, s.engram.prev);
        s.engram.record(s.engram.indices);
        // Match begin_graph_step's actual routing. A one-token prompt tail
        // can use Decode slots while still being part of the same prompt.
        const bool pf = int(ubatch.n_tokens) > s.window_max_rows;
        const bool decoding = !s.engram.in_prefill && !pf;
        const size_t unit = s.window_unit;
        // A single bank can need multiple chunks after a donor leaves
        // Decode. Size it from the least-backed layer. Optional overlap
        // stays subject to native watermarks. Preserve the control arm.
        size_t reserve = pf ? unit : 0;
        if (pf && s.physical_mode) {
            reserve = unit * std::max(1, s.compute_pf_delta_target_chunks().front());
        }
        const bool bank_loans = s.model.moe_prefill_banks() == 2;
        if (!pf && s.pf_delta_in_use.load(std::memory_order_acquire)) s.release_pf_delta_pool(true);
        // Sample at the existing decode probe cadence. Do not interrupt
        // an active Prefill ledger to satisfy an optional system reserve.
        const bool probe = headroom && s.physical_mode && decoding && s.engram.steps % 8 == 0;
        const long sample = probe ? pressure_read_avail_kb() : -1;
        const size_t deficit = sample < 0 ? 0 : llama_unified::pager_deficit(0, 0, size_t(sample)*1024, headroom);
        const size_t dropped = release_unused_frames(deficit);
        if (s.paging_quarantined_bytes) return false;
        size_t slack = 0;
        for (const auto & frame : s.frames) {
            const size_t live = frame->live();
            if (live) slack += frame->capacity - live;
        }
        for (auto it = s.frames.begin(); it != s.frames.end();) {
            auto & f = **it;
            const size_t live = f.live();
            if (!live) {
                // No KV views remain. Drop row tags, preserve the mmap
                // source and return the same mapped backing to MoE.
                f.tags.clear();
                // In the two-bank path the repaid KV chunk is itself an
                // eligible donor. Price the banks after rebinding, so we
                // do not unmap a chunk and allocate it again at Decode.
                const size_t pending = bank_loans ? 0 : reserve;
                if (s.pager->resident_chunks() < s.window_ceiling &&
                    s.chunk_paging_mapped_bytes + fixed + s.engram.charge + pending +
                            f.capacity + slack <= s.window_budget) {
                    llama_physical::transfer_scope scope(s.return_frame, f);
                    s.restore_window_slabs(1);
                }
                if (f.buf) s.drop_frame(f);
                it = s.frames.erase(it);
                if (s.paging_quarantined_bytes) return false;
                continue;
            }
            ++it;
        }
        // Price prefill loans and mandatory mappings at the allocator's
        // effective watermark. Decode repayment keeps the pager watermark.
        const int64_t admission_shrink_kb = pf ? s.effective_pf_delta_shrink_low_kb()
                                               : s.chunk_paging_watermarks.shrink_low_kb;
        if (bank_loans && pf) {
            const int target = int(reserve / unit);
            const auto soft = llama_moe::pf_delta_prealloc_safety_floor_kb(
                    s.chunk_paging_grow_floor_kb, admission_shrink_kb);
            if (first) {
                const auto hard = llama_moe::pf_delta_sync_hard_floor_kb(
                        s.chunk_paging_grow_floor_kb, admission_shrink_kb);
                size_t existing = 0;
                {
                    std::lock_guard<std::mutex> lock(s.pf_delta_mutex);
                    for (const auto & ledger : s.pf_delta_groups.front().ledgers) {
                        existing += std::min(reserve, ledger.chunks.size() * unit);
                    }
                }
                const bool must_drain = fixed + s.engram.charge + slack + std::max(existing, reserve) + s.chunk_paging_mapped_bytes > s.window_budget;
                if (llama_moe::pf_delta_may_lend(pressure_read_avail_kb(), hard, soft,
                        (2 * reserve + 1023) / 1024, existing / 1024, must_drain)) {
                    s.lend_prefill_banks(target);
                    reserve = unit * std::max(1, s.compute_pf_delta_target_chunks().front());
                }
            }
        }
        if (s.paging_quarantined_bytes) return false;
        const int before = s.pager->resident_chunks();
        size_t primary_needed = reserve;
        size_t missing = 0;
        if (pf) {
            std::lock_guard<std::mutex> lock(s.pf_delta_mutex);
            const size_t primary = s.pf_delta_groups.front().ledgers[0].chunks.size() * unit;
            size_t temporary = 0;
            for (const auto & chunk : s.pf_delta_owned) {
                if (chunk.buf && !chunk.quarantined) temporary += chunk.bytes;
            }
            reserve = llama_unified::bank_charge(reserve, primary, temporary);
            missing = reserve - temporary;
        }
        const size_t non_bank = fixed + s.engram.charge + slack;
        const bool transition = decoding && !s.engram.steps;
        const bool repay = transition && before + int(s.frames.size()) < s.window_ceiling && s.pager->budget() == before;
        if (repay) s.release_pf_delta_pool();
        if (s.paging_quarantined_bytes) return false;
        const size_t hard = pf || transition ? 1024 * size_t(llama_moe::pf_delta_sync_hard_floor_kb(
                s.chunk_paging_grow_floor_kb, admission_shrink_kb)) : 0;
        const auto available_bytes = [](int64_t kib) { return kib < 0 ? SIZE_MAX : size_t(kib) * 1024; };
        int64_t avail_kb = pf || repay ? pressure_read_avail_kb() : -1;
        // Draining optional mappings can cover the entire debt even at the
        // pager floor. The pager reports only freed Decode chunks, so settle
        // these banks and resample RAM before asking it to evict experts.
        const auto banks = llama_unified::plan_banks(
                s.window_budget, non_bank + s.chunk_paging_mapped_bytes, primary_needed);
        if (pf && banks.drop_optional(reserve, available_bytes(avail_kb), hard + missing)) {
            s.release_pf_delta_pool();
            if (s.paging_quarantined_bytes) return false;
            missing = reserve = primary_needed;
            avail_kb = pressure_read_avail_kb();
        }
        size_t demand = non_bank + reserve;
        const size_t available = available_bytes(avail_kb);
        const size_t floor = hard + missing;
        const size_t used = demand + s.chunk_paging_mapped_bytes;
        const size_t debt = llama_unified::pager_deficit(used, s.window_budget, available, pf ? floor : 0);
        const size_t external = deficit - std::min(deficit, dropped);
        size_t release = std::max(debt, external);
        size_t freed = 0;
        if (release) {
            freed = s.release_window_slabs(release);
            s.clamp_pager_budget();
            if (s.paging_quarantined_bytes) return false;
            if (freed < debt) {
                size_t remaining = debt - freed;
                if (pf && freed) {
                    // Even a partial release drained the ledgers and may have
                    // increased the least-backed layer's primary bank target.
                    const size_t chunks = std::max(1, s.compute_pf_delta_target_chunks().front());
                    const size_t physical = floor - std::min(floor, available);
                    remaining = llama_unified::pager_shortfall(non_bank + s.chunk_paging_mapped_bytes,
                            s.window_budget, chunks, unit, physical, freed);
                }
                moe_log("unified-pager denied debt=%zu freed=%zu shortfall=%zu", debt, freed, remaining);
                return deny(remaining);
            }
            if (pf && freed) {
                // release_window_slabs drained the old ledgers. Losing a
                // Decode chunk can also increase the least-backed layer's
                // workspace. Reprice before allowing the next async top-up.
                for (;;) {
                    primary_needed = unit * std::max(1, s.compute_pf_delta_target_chunks().front());
                    reserve = primary_needed;
                    demand = non_bank + reserve;
                    const size_t next = demand + s.chunk_paging_mapped_bytes;
                    if (next <= s.window_budget) break;
                    const size_t more = s.release_window_slabs(next - s.window_budget);
                    s.clamp_pager_budget();
                    if (s.paging_quarantined_bytes) return false;
                    if (!more) return deny(next - s.window_budget);
                    freed += more;
                }
            }
        } else if (!dropped && repay && avail_kb >= 0 &&
                   llama_unified::pager_repay(used, s.window_budget, available, std::max(floor, headroom), unit)) {
            // One chunk at most on entry to Decode. Repayment also respects
            // the native MemAvailable gate and the configured ceiling.
            const size_t grown = s.restore_window_slabs(1);
            if (grown) moe_log("unified-restore avail_kb=%lld bytes=%zu", (long long) avail_kb, grown);
        }
        if (deficit || freed) {
            moe_log("unified-reclaim avail_kb=%ld deficit=%zu frames=%zu pager=%zu remaining=%zu",
                    sample, deficit, dropped, freed, external-std::min(external, freed));
        }
        const size_t after = demand + s.chunk_paging_mapped_bytes;
        if (after > s.window_budget) return deny(after - s.window_budget);
        const size_t committed = non_bank + s.chunk_paging_mapped_bytes;
        const auto plan = llama_unified::plan_banks(s.window_budget, committed, primary_needed);
        const size_t qsa = unified_attn->set_unified_qsa_limit(plan.qsa_room(reserve, pf && bank_loans));
        if (!unified_attn->reserve_unified_staging(staging_tokens)) return false;
        {
            std::lock_guard<std::mutex> lock(s.pf_delta_alloc_mtx);
            s.window_banks = llama_unified::plan_banks(
                    s.window_budget, committed + qsa, primary_needed);
            if (pf && bank_loans && !s.window_banks.overlap()) {
                s.pf_delta_single_bank_requested.store(true, std::memory_order_release);
            }
        }
        if (pf || before != s.pager->resident_chunks() || !s.engram.steps) {
            moe_log("unified-pager cap=%zu kv=%zu bank=%zu engram=%zu reserve=%zu used=%zu avail=%lld chunks=%d->%d qsa_limit=%zu",
                    s.window_budget, kv + qsa, s.prefill_bank_bytes, s.engram.charge, reserve, after + qsa,
                    (long long) avail_kb, before, s.pager->resident_chunks(), qsa);
        }
        return true;
    }
    return false;
}

void llama_moe_slot_runtime::engram_finish_admission(bool accepted) {
    pimpl->engram.finish_admission(accepted);
}

void llama_moe_slot_runtime::engram_begin_turn() {
    pimpl->engram.begin_turn();
}

const std::vector<int32_t> * llama_moe_slot_runtime::engram_indices() const {
    return pimpl->physical_mode ? &pimpl->engram.indices : nullptr;
}

void llama_moe_slot_runtime::engram_barrier(bool prefill, bool after) {
    auto & e = pimpl->engram;
    if (prefill && !e.in_prefill && e.steps) e.start();
    e.in_prefill = prefill;
    if (after) ++e.steps;
}

size_t llama_moe_slot_runtime::pressure_full_bytes() const {
    if (pimpl->global_slots) return pimpl->packed_limit * pimpl->packed_chunk_bytes;
    return pimpl->pressure_full_bytes;
}

bool llama_moe_slot_runtime::pressure_shrunk() const {
    // The Android poller needs the full target to reopen demand growth.
    // Flash KV only has to wait for previously resident pages, not unused
    // capacity in an on-demand pool. A suspended bank still uses the byte test.
    if (pimpl->chunk_paging && pimpl->global_pressure) {
        return pimpl->pressure_restore_chunks > 0;
    }
    const size_t full = pressure_full_bytes();
    const size_t mapped = chunk_paging_mapped_bytes();
    return full > 0 && (mapped > 0 ? mapped : decode_window_bytes()) < full;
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
    auto & st = pimpl->layers[(size_t) layer];
    if (!st.enabled) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(st.mutex);
    if (st.manager) {
        int32_t n = 0;
        for (int32_t e = 0; e < pimpl->n_expert; ++e) {
            if (st.manager->resident_slot(e) >= 0) {
                ++n;
            }
        }
        return n;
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

const llama_moe_routed_views * llama_moe_slot_runtime::dec_views(int layer) const {
    if (!pimpl || layer < 0) {
        return nullptr;
    }
    return pimpl->dec_bindings.get((size_t) layer);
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

void llama_moe_slot_runtime::prewarm_experts() {
    pimpl->prewarm_experts();
}

bool llama_moe_slot_runtime::save_hot_cache(bool force) noexcept {
    return pimpl->maybe_save_hot_cache(force);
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

ggml_tensor * llama_moe_slot_runtime::build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer) {
    return build_slot_ids_tensor(ctx, expert_ids, layer, /*deferred=*/false);
}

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
