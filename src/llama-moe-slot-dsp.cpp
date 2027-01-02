// MoE slot runtime: DSP Stage-1/Stage-2 slot table management, full-resident
// identity preload/re-entry, and Stage-2 step lifecycle.

#include "llama-moe-slot-impl.h"
#include "llama-moe-dsp-slot-plan.h"
#include "llama-moe-yield-internal.h"

#include <unordered_set>

using namespace llama_moe_detail;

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
    rt->record_stage2_callback(/*dsp_miss=*/true);
    try {
        llama_moe_detail::scoped_stage2_miss_suppress stage2_suppress;
        const int64_t t0 = now_ns();
        rt->process(layer, expert_ids, slot_ids, /*deferred=*/false, /*lookahead_pred=*/nullptr);
        rt->add_process_ns(now_ns() - t0);
        return true;
    } catch (const std::exception & e) {
        rt->handle_custom_op_exception(layer, slot_ids, /*partial_scatter=*/true, "stage2_miss_trampoline", e.what());
        return false;
    } catch (...) {
        rt->handle_custom_op_exception(layer, slot_ids, /*partial_scatter=*/true, "stage2_miss_trampoline", "unknown exception");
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
    rt->record_stage2_callback(/*dsp_miss=*/false);
    try {
        const int64_t t0 = now_ns();
        rt->process(desc->layer, dst->src[1], dst, /*deferred=*/false, /*lookahead_pred=*/nullptr);
        rt->add_process_ns(now_ns() - t0);
    } catch (const std::exception & e) {
        rt->handle_custom_op_exception(desc->layer, dst, /*partial_scatter=*/true,
                                       "map_custom_stage2_cpu_fallback", e.what());
    } catch (...) {
        rt->handle_custom_op_exception(desc->layer, dst, /*partial_scatter=*/true,
                                       "map_custom_stage2_cpu_fallback", "unknown exception");
    }
}

} // namespace

bool llama_moe_slot_runtime::impl::layer_stage2_bypasses_lookahead(
        const layer_state & st, int32_t step_n_rows) const {
    if (!st.enabled || st.slab_released || !st.stage2_slot_table || !st.stage2_hit_log ||
        !layer_stage2_window_meets_floor(st, /*check_backed=*/true)) {
        return false;
    }
    return llama_moe::stage2_bypasses_lookahead(
        env.dsp_slot_map_stage2,
        stage2_n_tables > 0 && stage2_max_ids > 0 && decode_window > 0 &&
            !shared_decode_cache && !direct_buft && matmul_split <= 0,
        st.stage2_hot.load(std::memory_order_acquire),
        env.dsp_slot_map_stage2_streak,
        stage2_effective_max_rows(),
        step_n_rows,
        /*window_meets_floor=*/true);
}

bool llama_moe_slot_runtime::impl::probe_stage2_backend_custom_support(
        ggml_backend_dev_t dev, int32_t max_ids) const {
    if (!dev || n_expert <= 0 || max_ids <= 0) {
        return false;
    }
    const int32_t n_used = std::max<int32_t>(1, (int32_t) model.hparams.n_expert_used);
    if (n_used > max_ids) {
        return false;
    }
    ggml_context_ptr probe_ctx(ggml_init({ggml_tensor_overhead() * 8, nullptr, true}));
    if (!probe_ctx) {
        return false;
    }
    ggml_tensor * tbl16 = ggml_new_tensor_1d(probe_ctx.get(), GGML_TYPE_I16, n_expert);
    ggml_tensor * ids   = ggml_new_tensor_2d(probe_ctx.get(), GGML_TYPE_I32, n_used, 1);
    ggml_tensor * hlog  = ggml_new_tensor_1d(probe_ctx.get(), GGML_TYPE_I32, max_ids);
    ggml_hexagon_moe_slot_map_desc desc{};
    desc.magic       = GGML_HEXAGON_MOE_SLOT_MAP_MAGIC;
    desc.layer       = 0;
    desc.n_slots     = (uint32_t) std::max<int32_t>(1, decode_window);
    desc.reserved    = 0;
    desc.runtime_ctx = owner_runtime;
    desc.on_miss     = &stage2_miss_trampoline;
    ggml_tensor * args[3] = { tbl16, ids, hlog };
    ggml_tensor * op = ggml_custom_4d(
        probe_ctx.get(), GGML_TYPE_I32,
        n_used, 1, 1, 1,
        args, 3,
        map_custom_stage2_cpu_fallback,
        1,
        &desc);
    if (!op) {
        return false;
    }
    op->op_params[15] = (int32_t) GGML_HEXAGON_MOE_SLOT_MAP_MAGIC;
    return ggml_backend_dev_supports_op(dev, op);
}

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
    dsp_slot_bufs.clear();
    dsp_slot_ctxs.clear();
    stage2_max_ids  = 0;
    stage2_n_tables = 0;

    const bool want_s1 = env.dsp_slot_fastpath;
    // When FIXED_WINDOW=1 is requested, restrict Stage-2 to fixed non-paged
    // windows; adaptive paged DMA64 uses FIXED_WINDOW=0 with safe mid-graph
    // slab/buffer rebuild recovery and the W >= 32 floor.
    bool want_s2 = env.dsp_slot_map_stage2 &&
        (!env.dsp_stage2_fixed_window || (!chunk_paging && !has_k8_split()));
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

    // Stage-2 requires a single backend session that natively supports
    // GGML_OP_CUSTOM (dual-HTP sessions reject GGML_OP_CUSTOM and would
    // otherwise silently fall back to the host CPU callback).
    if (want_s2) {
        ggml_backend_buffer_type_t s2_buft = nullptr;
        ggml_backend_dev_t         s2_dev  = nullptr;
        size_t                     s2_distinct_bufts = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            const auto & st = layers[il];
            if (!st.enabled || st.window_width <= 0 || st.window_width > INT16_MAX ||
                st.dec_bindings.empty()) {
                continue;
            }
            const auto * wt = st.dec_bindings.front().tensor;
            if (!wt || !wt->buffer) {
                continue;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(wt->buffer);
            ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
            ggml_backend_buffer_type_t target_buft = dev ? ggml_backend_dev_buffer_type(dev) : buft;
            if (!target_buft) {
                continue;
            }
            if (!s2_buft) {
                s2_buft = target_buft;
                s2_dev  = dev;
                s2_distinct_bufts = 1;
            } else if (target_buft != s2_buft) {
                ++s2_distinct_bufts;
                break;
            }
        }
        if (s2_distinct_bufts > 1) {
            want_s2 = false;
            moe_log("dsp-slot-stage2: disabled (layers span %zu backend buffer types; multi-HTP rejects GGML_OP_CUSTOM)",
                    s2_distinct_bufts);
        } else if (s2_dev) {
            // Also fail closed if the model itself splits non-MoE layers or output
            // across >1 device of the same backend registry (e.g. HTP0 + HTP1),
            // even if all MoE layers happened to land on HTP0.
            ggml_backend_reg_t s2_reg = ggml_backend_dev_backend_reg(s2_dev);
            bool model_spans_multi_dev = false;
            if (s2_reg) {
                for (uint32_t il = 0; il < model.hparams.n_layer; ++il) {
                    ggml_backend_dev_t ld = model.dev_layer((int) il);
                    if (ld && ld != s2_dev && ggml_backend_dev_backend_reg(ld) == s2_reg) {
                        model_spans_multi_dev = true;
                        break;
                    }
                }
                if (!model_spans_multi_dev) {
                    ggml_backend_dev_t od = model.dev_output();
                    if (od && od != s2_dev && ggml_backend_dev_backend_reg(od) == s2_reg) {
                        model_spans_multi_dev = true;
                    }
                }
            }
            if (model_spans_multi_dev) {
                want_s2 = false;
                moe_log("dsp-slot-stage2: disabled (model spans multiple %s devices; Stage-2 requires single-session HTP0)",
                        ggml_backend_reg_name(s2_reg));
            } else if (!probe_stage2_backend_custom_support(s2_dev, max_ids)) {
                want_s2 = false;
                const char * dname = ggml_backend_dev_name(s2_dev);
                moe_log("dsp-slot-stage2: disabled (backend '%s' rejects GGML_OP_CUSTOM MOE_MAP_SLOTS)",
                        dname ? dname : "unknown");
            }
        }
    }

    std::vector<llama_moe::dsp_slot_layer_req> reqs;
    reqs.reserve(layers.size());
    size_t n_s1 = 0;
    size_t n_s2 = 0;
    for (size_t il = 0; il < layers.size(); ++il) {
        const auto & st = layers[il];
        if (!st.enabled || st.window_width <= 0 || st.dec_bindings.empty()) {
            continue;
        }
        const auto * wt = st.dec_bindings.front().tensor;
        if (!wt || !wt->buffer) {
            continue;
        }
        const bool e_s1 = want_s1 && st.window_width >= n_expert;
        const bool e_s2 = want_s2 &&
                          layer_stage2_window_meets_floor(st, /*check_backed=*/false) &&
                          st.window_width <= INT16_MAX && max_ids > 0;
        if (!e_s1 && !e_s2) {
            continue;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(wt->buffer);
        ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        ggml_backend_buffer_type_t target_buft = dev ? ggml_backend_dev_buffer_type(dev) : buft;
        if (!target_buft) {
            continue;
        }
        reqs.push_back({il, (void *) target_buft, e_s1, e_s2});
        if (e_s1) ++n_s1;
        if (e_s2) ++n_s2;
    }
    const auto groups = llama_moe::group_dsp_slot_layers_by_buft(reqs);
    if ((n_s1 == 0 && n_s2 == 0) || groups.empty()) {
        if (had_s2) {
            dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
        }
        return;
    }

    auto fail_closed = [&]() {
        invalidate_all_dsp_fastpath();
        for (auto & st : layers) {
            st.dsp_slot_table    = nullptr;
            st.stage2_slot_table = nullptr;
            st.stage2_hit_log    = nullptr;
            st.stage2_desc       = {};
        }
        dsp_slot_bufs.clear();
        dsp_slot_ctxs.clear();
        if (had_s2) {
            dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
        }
    };

    dsp_slot_ctxs.reserve(groups.size());
    dsp_slot_bufs.reserve(groups.size());
    const bool ok = llama_moe::allocate_dsp_slot_groups_fail_closed(
        groups,
        [&](const llama_moe::dsp_slot_buft_group & grp) -> bool {
            const size_t n_tensors = grp.n_s1 + grp.n_s2 * 2 + 4;
            ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * n_tensors, nullptr, true}));
            if (!ctx) {
                return false;
            }
            for (size_t il : grp.layer_indices) {
                auto & st = layers[il];
                if (want_s1 && st.window_width >= n_expert) {
                    ggml_tensor * tbl = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, n_expert);
                    ggml_format_name(tbl, "moe_dsp_slot_table.%zu", il);
                    st.dsp_slot_table = tbl;
                }
                if (want_s2 && layer_stage2_window_meets_floor(st, /*check_backed=*/false) &&
                    st.window_width <= INT16_MAX && max_ids > 0) {
                    ggml_tensor * tbl16 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I16, n_expert);
                    ggml_format_name(tbl16, "moe_dsp_slot_table16.%zu", il);
                    ggml_tensor * hlog  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, max_ids);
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
            auto * buft = static_cast<ggml_backend_buffer_type_t>(grp.buft_key);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
            if (!buf) {
                return false;
            }
            dsp_slot_ctxs.push_back(std::move(ctx));
            dsp_slot_bufs.push_back(std::move(buf));
            return true;
        },
        fail_closed);
    if (!ok) {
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

void llama_moe_slot_runtime::impl::invalidate_dsp_stage1_preserve_stage2_layer(
        layer_state & st, bool stage2_floor_was_met) {
    // Single-chunk paging release invalidates Stage-1 (which requires all n_expert
    // slots resident), but Stage-2 safely maps unbacked/evicted slots to -1
    // (HTP_MOE_SLOT_MISS) via sync_stage2_slot_table_locked() without dropping
    // stage2_hot or triggering a 12-15 ms full graph rebuild — UNLESS the chunk
    // release dropped backed slots below the adaptive paged floor (W >= 32), in
    // which case Stage-2 must demote and bump dsp_fastpath_gen so the next step
    // rebuilds cleanly (dropping ffn_moe_slots_dsp2 / re-enabling decode_split).
    bool changed = st.dsp_fastpath_ready.exchange(false, std::memory_order_acq_rel);
    if (st.full_resident_identity_ready.exchange(false, std::memory_order_acq_rel)) {
        changed = true;
    }
    if (full_resident_identity_active.exchange(false, std::memory_order_acq_rel)) {
        changed = true;
    }
    if (chunk_paging && !env.dsp_stage2_fixed_window &&
        !layer_stage2_window_meets_floor(st, /*check_backed=*/true)) {
        const bool was_hot = st.stage2_hot.exchange(false, std::memory_order_acq_rel);
        if (was_hot ||
            (stage2_floor_was_met && env.dsp_slot_map_stage2 && st.stage2_slot_table != nullptr &&
             (env.dsp_slot_map_stage2_streak == 0 ||
              env.decode_split_overlap != llama_moe::decode_split::mode::off))) {
            changed = true;
        }
        st.stage2_want_hot.store(false, std::memory_order_release);
        st.stage2_hit_streak  = 0;
        st.stage2_miss_streak = 0;
    }
    if (changed) {
        dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
    }
    mark_stage2_table_dirty(st);
}

void llama_moe_slot_runtime::impl::invalidate_all_dsp_fastpath() {
    stage2_prev_step_active = false;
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

llama_moe::stage2_reason llama_moe_slot_runtime::layer_dsp_stage2_reason(int layer, int n_rows) const {
    using reason = llama_moe::stage2_reason;
    return llama_moe::stage2_first_failure([&](reason why) {
        switch (why) {
            case reason::no_runtime: return pimpl != nullptr;
            case reason::no_env: return pimpl->env.dsp_slot_map_stage2;
            case reason::no_window: return pimpl->decode_window > 0;
            case reason::was_not_window: return pimpl->was_window.load(std::memory_order_acquire);
            case reason::shared_cache: return !pimpl->shared_decode_cache;
            case reason::direct_buft: return !pimpl->direct_buft;
            case reason::matmul_split: return pimpl->matmul_split <= 0;
            case reason::no_tables: return pimpl->stage2_n_tables > 0;
            case reason::max_ids: return pimpl->stage2_max_ids > 0;
            case reason::rows: return pimpl->stage2_rows_allowed(n_rows);
            case reason::invalid_layer: return layer >= 0 && layer < (int) pimpl->layers.size();
            case reason::disabled_layer: return pimpl->layers[(size_t) layer].enabled;
            case reason::slab_released: return !pimpl->layers[(size_t) layer].slab_released;
            case reason::floor: return pimpl->layer_stage2_window_meets_floor(pimpl->layers[(size_t) layer], /*check_backed=*/true);
            case reason::table: return pimpl->layers[(size_t) layer].stage2_slot_table != nullptr;
            case reason::hit_log: return pimpl->layers[(size_t) layer].stage2_hit_log != nullptr;
            case reason::desc_magic: return pimpl->layers[(size_t) layer].stage2_desc.magic == GGML_HEXAGON_MOE_SLOT_MAP_MAGIC;
            case reason::runtime_ctx: return pimpl->layers[(size_t) layer].stage2_desc.runtime_ctx != nullptr;
            case reason::cold_streak: return pimpl->env.dsp_slot_map_stage2_streak <= 0 ||
                pimpl->layers[(size_t) layer].stage2_hot.load(std::memory_order_acquire);
            default: return true; // graph gates are checked by the caller
        }
    }, reason::no_runtime);
}

bool llama_moe_slot_runtime::layer_dsp_stage2_eligible(int layer, int n_rows) const {
    return layer_dsp_stage2_reason(layer, n_rows) == llama_moe::stage2_reason::engaged;
}

void llama_moe_slot_runtime::record_stage2_graph_reason(llama_moe::stage2_reason reason) {
    if (pimpl) {
        pimpl->stage2_graph_reasons[(size_t) reason].fetch_add(1, std::memory_order_relaxed);
    }
}

void llama_moe_slot_runtime::record_stage2_callback(bool dsp_miss) {
    if (pimpl) {
        (dsp_miss ? pimpl->stage2_miss_callbacks : pimpl->stage2_cpu_fallbacks)
            .fetch_add(1, std::memory_order_relaxed);
    }
}

void llama_moe_slot_runtime::impl::report_stage2_attribution() const {
    uint64_t total = 0;
    uint64_t engaged = 0;
    std::string failures;
    for (size_t i = 0; i < (size_t) llama_moe::stage2_reason::count; ++i) {
        const uint64_t n = stage2_graph_reasons[i].load(std::memory_order_relaxed);
        total += n;
        if (i == (size_t) llama_moe::stage2_reason::engaged) {
            engaged = n;
        } else if (n) {
            if (!failures.empty()) failures += ",";
            failures += llama_moe::stage2_reason_name((llama_moe::stage2_reason) i);
            failures += "=" + std::to_string(n);
        }
    }
    if (!total) return;
    moe_log("stage2-attrib: runtime=%p scope=cumulative_graph_layer_checks engaged=%llu/%llu "
            "step_checks=%llu steps_completed=%llu cpu_fallbacks=%llu miss_callbacks=%llu fail{%s}",
            (void *) owner_runtime, (unsigned long long) engaged, (unsigned long long) total,
            (unsigned long long) stage2_step_checks.load(std::memory_order_relaxed),
            (unsigned long long) stage2_steps_completed.load(std::memory_order_relaxed),
            (unsigned long long) stage2_cpu_fallbacks.load(std::memory_order_relaxed),
            (unsigned long long) stage2_miss_callbacks.load(std::memory_order_relaxed), failures.c_str());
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
    if (pimpl) pimpl->stage2_step_checks.fetch_add(1, std::memory_order_relaxed);
    if (!pimpl || !pimpl->env.dsp_slot_map_stage2 ||
        pimpl->stage2_n_tables <= 0 || pimpl->decode_window <= 0 ||
        !pimpl->was_window.load(std::memory_order_acquire) ||
        pimpl->shared_decode_cache || pimpl->direct_buft || pimpl->matmul_split > 0 ||
        !pimpl->stage2_rows_allowed(n_rows)) {
        if (pimpl) {
            pimpl->stage2_prev_step_active = false;
        }
        return false;
    }

    // Fast-skip when adaptive hotness streak > 0 and no layer has graduated yet:
    // keeps cold warm-up steps on full lookahead-overlapped CPU map_custom with 0 drain!
    int32_t n_active_s2 = 0;
    for (const auto & st : pimpl->layers) {
        if (!st.enabled || st.slab_released ||
            !pimpl->layer_stage2_window_meets_floor(st, /*check_backed=*/true) ||
            !st.stage2_slot_table || !st.stage2_hit_log) {
            continue;
        }
        if (pimpl->env.dsp_slot_map_stage2_streak == 0 ||
            st.stage2_hot.load(std::memory_order_acquire)) {
            ++n_active_s2;
        }
    }
    if (n_active_s2 == 0) {
        pimpl->stage2_prev_step_active = false;
        return false;
    }

    pimpl->decode_active.fetch_add(1, std::memory_order_relaxed);
    pimpl->ensure_unparked();
    // Lookahead never arms/prefetches into stage2_hot layers (or any layer when
    // streak==0), and commit_stage2_transitions() drains lookahead once on any
    // false->true graduation. Also drain when re-entering Stage-2 after a
    // non-Stage-2 step (e.g. multi-row verify -> B=1) so no in-flight lookahead
    // worker from the prior step can evict a slot now mapped on DSP.
    if (pimpl->lookahead.enabled &&
        (pimpl->stage2_steps_run == 0 || !pimpl->stage2_prev_step_active)) {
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
        if (!st.enabled || st.slab_released ||
            !pimpl->layer_stage2_window_meets_floor(st, /*check_backed=*/true) ||
            !st.stage2_slot_table || !st.stage2_hit_log) {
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

    pimpl->stage2_step_active.store(true, std::memory_order_release);
    pimpl->stage2_step_n_rows = n_rows;
    pimpl->stage2_prev_step_active = true;
    return true;
}

void llama_moe_slot_runtime::end_stage2_step(bool ok) {
    if (!pimpl || !pimpl->stage2_step_active.load(std::memory_order_acquire)) {
        return;
    }
    const int32_t n_rows = pimpl->stage2_step_n_rows;
    pimpl->stage2_step_active.store(false, std::memory_order_release);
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
                // Rely on the -1 hit_log sentinel rather than st.stage2_hot: a donor
                // layer that hit on DSP earlier in the step may be demoted mid-step
                // by a later layer's chunk release and must still replay/reset its log.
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
                    if (pimpl->hot_cache_active && n_rows > 0) {
                        pimpl->hot_cache_tokens.fetch_add((uint64_t) n_rows, std::memory_order_relaxed);
                    }
                }

                std::lock_guard<std::mutex> lk(st.mutex);
                if (pimpl->hot_cache_active) {
                    pimpl->record_hot_expert_hits_locked(st, log_ids, count, 2u);
                }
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
        pimpl->stage2_steps_completed.fetch_add(1, std::memory_order_relaxed);
        ++pimpl->stage2_steps_run;
        if (pimpl->stage2_steps_run == 1 || (pimpl->stage2_steps_run % 16) == 0) {
            pimpl->report_stage2_attribution();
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
