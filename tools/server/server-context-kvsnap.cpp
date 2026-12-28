#include "server-context-impl.h"

#include "ggml-backend.h"
#include "log.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <memory>
#include <new>

void server_context_impl::emit_kv_diag_log(const std::string & line) const {
    server_context::kv_diag_log_cb_t cb;
    {
        std::lock_guard<std::mutex> lock(kv_snapshot_mtx);
        cb = kv_diag_log_cb;
    }
    if (cb && !line.empty()) {
        cb(line.c_str());
    }
}

const char * server_context_impl::kv_offload_mode_to_str(int32_t mode) {
    switch (mode) {
        case LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT: return "idle_evict";
        case LLAMA_KV_OFFLOAD_MODE_STREAMING:  return "streaming";
        case LLAMA_KV_OFFLOAD_MODE_NONE:
        default:                               return "resident";
    }
}

server_context_impl::kv_snapshot_handle_state server_context_impl::inspect_kv_snapshot_state() const {
    kv_snapshot_handle_state st{};
    std::shared_ptr<std::atomic<bool>> flag;
    {
        std::lock_guard<std::mutex> lock(kv_snapshot_mtx);
        st.store      = kv_snapshot_store;
        flag          = kv_snapshot_enabled_flag;
        st.min_tokens = kv_snapshot_min_tokens;
    }
    st.enabled    = flag && flag->load(std::memory_order_acquire);
    st.propagated = st.store && st.store->is_open();
    return st;
}

std::shared_ptr<llama_kv_snapshot_store> server_context_impl::acquire_active_kv_snapshot_store(uint32_t * out_min_tokens) const {
    std::shared_ptr<llama_kv_snapshot_store> store;
    std::shared_ptr<std::atomic<bool>>       flag;
    uint32_t                                 min_tok = k_llama_kv_snapshot_default_min_tokens;
    {
        std::lock_guard<std::mutex> lock(kv_snapshot_mtx);
        store   = kv_snapshot_store;
        flag    = kv_snapshot_enabled_flag;
        min_tok = kv_snapshot_min_tokens;
    }
    if (out_min_tokens) {
        *out_min_tokens = min_tok;
    }
    if (!flag || !flag->load(std::memory_order_acquire) || !store || !store->is_open()) {
        return nullptr;
    }
    return store;
}

bool server_context_impl::is_kv_snapshot_active() const {
    return acquire_active_kv_snapshot_store() != nullptr;
}

std::string server_context::kv_snapshot_backend_suffix(const llama_context * ctx) {
    // Android may restore environment variables after registration. Query the
    // immutable backend configuration that actually controls prefill.
    auto * reg = ggml_backend_reg_by_name("HTP");
    if (!reg || !ctx) {
        return {};
    }
    using get_config_fn = uint32_t (*)(ggml_backend_reg_t);
    auto get_config = reinterpret_cast<get_config_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_get_int_hmx_config"));
    const uint32_t id = get_config ? get_config(reg) : 0;
    if (!id) {
        return {};
    }
    // Registration alone says nothing about placement. CPU-only contexts
    // (including -ngl 0) and other backends keep their original key. Record
    // which transformer layers can use INT so partial offloads are distinct.
    const auto * model = llama_get_model(ctx);
    std::string placement;
    for (int i = 0; i < llama_model_n_layer(model); ++i) {
        auto * dev = llama_model_get_layer_device(model, i);
        placement += dev && ggml_backend_dev_backend_reg(dev) == reg ? '1' : '0';
    }
    if (placement.find('1') == std::string::npos) {
        return {};
    }
    // The number of rows in a graph determines whether it crosses the INT threshold.
    return "|int-hmx-v2=" + std::to_string(id) + "," + std::to_string(llama_n_batch(ctx)) +
           "," + std::to_string(llama_n_ubatch(ctx)) + "," + placement;
}

llama_kv_snapshot_context_spec server_context_impl::build_kv_snapshot_spec() const {
    std::string model_id = params_base.model.path +
        (params_base.kv_paged ? "|paged=1" : "|paged=0");
    if (model_tgt && llama_model_has_residual_proj(model_tgt)) {
        const float rp_scale = llama_model_get_residual_proj_scale(model_tgt);
        if (std::isfinite(rp_scale) && rp_scale > 0.0f) {
            char scale_buf[32];
            std::snprintf(scale_buf, sizeof(scale_buf), "%.4f", (double) rp_scale);
            model_id += "|rproj=";
            model_id += scale_buf;
            if (!loaded_residual_proj_path.empty()) {
                model_id += ":";
                model_id += loaded_residual_proj_path;
            }
        }
    }
    model_id += server_context::kv_snapshot_backend_suffix(ctx_tgt);
    return llama_kv_snapshot_store::make_spec(
        ctx_tgt, model_id, params_base.cache_type_k, params_base.cache_type_v);
}

llama_kv_snapshot_context_spec server_context_impl::build_kv_snapshot_draft_spec() const {
    if (!ctx_dft) {
        return {};
    }
    std::string model_id = (!params_base.speculative.draft.mparams.path.empty()
            ? params_base.speculative.draft.mparams.path
            : params_base.model.path) +
        (params_base.kv_paged ? "|paged=1" : "|paged=0") +
        "|ctx_type=" + std::to_string((int) dft_ctx_type) +
        "|swa=" + std::to_string(dft_n_swa_active) +
        "|all_swa=" + std::to_string(dft_all_swa) +
        "|sink=" + std::to_string(dft_swa_sink) +
        (dft_swa_full ? "|swa_full=1" : "|swa_full=0");
    model_id += server_context::kv_snapshot_backend_suffix(ctx_dft.get());
    return llama_kv_snapshot_store::make_spec(
        ctx_dft.get(), model_id,
        dft_type_k,
        dft_type_v);
}

bool server_context_impl::draft_requires_kv_snapshot(size_t n_tokens) const {
    if (!ctx_dft) {
        return false;
    }
    const bool feature_conditioned = std::any_of(
        params_base.speculative.types.begin(),
        params_base.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
        });
    if (!feature_conditioned) {
        return false;
    }
    int32_t safe_ctx = (int32_t) llama_n_ctx_seq(ctx_dft.get());
    if (const llama_model * dft_model = llama_get_model(ctx_dft.get())) {
        const int32_t n_ctx_train = (int32_t) llama_model_n_ctx_train(dft_model);
        if (n_ctx_train > 0 && n_ctx_train < safe_ctx) {
            safe_ctx = n_ctx_train;
        }
    }
    if (const int32_t v = common_runtime_config::draft_max_ctx_from_env(); v > 0 && v < safe_ctx) {
        safe_ctx = v;
    }
    const uint32_t block_need = (uint32_t) std::max<int32_t>(1, params_base.speculative.draft.n_max) + 1u;
    return safe_ctx > (int32_t) block_need && (n_tokens + block_need) <= (size_t) safe_ctx;
}

bool server_context_impl::draft_state_ready_for_snapshot(const server_slot & slot, size_t n_tokens) const {
    if (!ctx_dft || n_tokens == 0) {
        return false;
    }
    const llama_memory_t dft_mem = llama_get_memory(ctx_dft.get());
    if (!dft_mem) {
        return false;
    }
    const llama_pos dft_pos_min = llama_memory_seq_pos_min(dft_mem, slot.id);
    const llama_pos dft_pos_max = llama_memory_seq_pos_max(dft_mem, slot.id);
    if (dft_pos_min < 0 || dft_pos_max < 0) {
        return false;
    }
    const bool is_eagle3 = std::any_of(
        params_base.speculative.types.begin(),
        params_base.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3;
        });
    // Always verify both upper and lower KV bounds (even for draft-simple) so holey or
    // partially-filled draft caches are never persisted as valid paired snapshots.
    const bool pos_max_ok = is_eagle3
        ? (dft_pos_max + 1 == (llama_pos) n_tokens ||
           (n_tokens >= 2u && dft_pos_max + 2 == (llama_pos) n_tokens))
        : (dft_pos_max + 1 == (llama_pos) n_tokens);
    if (!pos_max_ok) {
        return false;
    }
    if (dft_n_swa_active == 0) {
        return dft_pos_min == 0;
    }
    // Active SWA draft (all-SWA or interleaved):
    // - With attention sinks, sink positions [0..dft_swa_sink-1] stay pinned so pos_min == 0.
    // - Without sinks, the active SWA window must cover [max(0, pos_max + 1 - dft_n_swa_active)..pos_max].
    if (dft_swa_sink > 0) {
        return dft_pos_min == 0;
    }
    const llama_pos max_allowed_pos_min = std::max<llama_pos>(0, (dft_pos_max + 1) - dft_n_swa_active);
    return dft_pos_min <= max_allowed_pos_min;
}

bool server_context_impl::is_checkpoint_usable(
        const common_prompt_checkpoint & cur,
        llama_pos                        pos_next,
        llama_pos                        pos_min_thold,
        bool                             allow_exact_tail) const {
    if (n_swa > 0 && n_swa_sink > 0) {
        return server_swa_sink_checkpoint_usable(cur.pos_min, cur.pos_max, pos_next, n_swa, n_swa_sink);
    }
    if (allow_exact_tail && n_swa == 0) {
        return cur.pos_min <= pos_min_thold && cur.pos_max < pos_next;
    }
    return cur.pos_min < pos_min_thold || cur.pos_min == 0;
}


// Compute the lossless all-SWA DFlash2 prompt-prefix skip plan for `slot` when active.
// Returns an empty plan (`!has_skip_gap()`) when `dflash_swa_skip` is disabled, multiple
// slots are active, the draft is not all-SWA DFlash non-A4, or the prompt fits in `dft_all_swa`.
server_dflash_swa_plan server_context_impl::compute_slot_dflash_swa_plan(const server_slot & slot) const {
    server_dflash_swa_plan plan;
    if (!runtime_cfg.dflash_swa_skip || dft_all_swa <= 0 || !dft_is_dflash_non_a4 ||
        !spec || !ctx_dft) {
        return plan;
    }
    int n_non_idle = 0;
    for (const auto & s : slots) {
        if (s.state != SLOT_STATE_IDLE) {
            ++n_non_idle;
        }
    }
    if (n_non_idle != 1 ||
        (slot.state != SLOT_STATE_PROCESSING_PROMPT && slot.state != SLOT_STATE_DONE_PROMPT) ||
        slot.task == nullptr ||
        slot.task->type != SERVER_TASK_TYPE_COMPLETION ||
        slot.prompt.tokens.has_mtmd ||
        slot.task->tokens.has_mtmd ||
        (int32_t) slot.task->n_tokens() <= dft_all_swa) {
        return plan;
    }

    llama_pos earliest_query_pos = (llama_pos) slot.task->n_tokens();
    llama_pos extra_margin = 0;
    if (params_base.n_ctx_checkpoints > 0) {
        const int32_t batch_tgt  = (int32_t) llama_n_batch(ctx_tgt);
        const int32_t ubatch_tgt = (int32_t) llama_n_ubatch(ctx_tgt);
        const bool has_penultimate_ckpt =
            params_base.moe_experts.empty() || params_base.n_ctx_checkpoints > 1;
        const llama_pos tail_margin = (llama_pos) (batch_tgt + (has_penultimate_ckpt ? ubatch_tgt : 0));
        earliest_query_pos = std::max<llama_pos>(0, earliest_query_pos - tail_margin);
        extra_margin = 1;
        if (slot.task->params.cache_prompt &&
            slot.task->params.n_before_user > 0 &&
            (params_base.n_ctx_checkpoints > 1 || n_swa > 0)) {
            earliest_query_pos = std::min<llama_pos>(
                earliest_query_pos, (llama_pos) slot.task->params.n_before_user);
        }
    }
    return server_dflash_swa_make_plan(earliest_query_pos, dft_all_swa, dft_swa_sink, extra_margin);
}

// Compute how many prefix tokens of input_tokens can actually be reused from
// live RAM state (including rollback checkpoints) on hybrid/recurrent/SWA models.
size_t server_context_impl::effective_ram_prefix_tokens(
        const server_slot   & slot,
        const server_tokens & input_tokens,
        size_t                raw_lcp) const {
    if (raw_lcp == 0 || slot.prompt.tokens.empty()) {
        return 0u;
    }

    const llama_pos pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
    if (pos_min < 0) {
        return 0u;
    }

    if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART && n_swa == 0) {
        return raw_lcp;
    }

    const llama_pos pos_next      = slot.prompt.tokens.pos_next(raw_lcp);
    const llama_pos n_swa_local   = n_swa > n_swa_sink ? (n_swa - n_swa_sink) : n_swa;
    const llama_pos pos_min_thold = std::max<llama_pos>(0, pos_next - n_swa_local - 1);
    const llama_pos pos_max       = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

    const bool exact_recr_tail =
        n_swa == 0 &&
        pos_next == (llama_pos) raw_lcp &&
        (int64_t) raw_lcp == slot.prompt.n_tokens() &&
        raw_lcp < input_tokens.size() &&
        pos_min == pos_next - 1 &&
        pos_max == pos_next - 1;

    const bool need_ckpt_or_reset = server_swa_sink_needs_ckpt_or_reset(
        pos_min, pos_max, pos_next, n_swa, n_swa_sink);
    if (!need_ckpt_or_reset || exact_recr_tail) {
        return raw_lcp;
    }

    const bool allow_exact_tail = (n_swa == 0 && raw_lcp < input_tokens.size());
    const auto it = std::find_if(
        slot.prompt.checkpoints.rbegin(),
        slot.prompt.checkpoints.rend(),
        [&](const auto & cur) {
            return is_checkpoint_usable(cur, pos_next, pos_min_thold, allow_exact_tail);
        });
    if (it == slot.prompt.checkpoints.rend()) {
        return 0u;
    }

    const llama_pos ckpt_pos_next = std::min(pos_next, std::max(it->pos_min + 1, it->pos_max));
    return std::min(slot.prompt.tokens.size_up_to_pos(ckpt_pos_next), (size_t) it->n_tokens);
}

bool server_context_impl::try_restore_kv_snapshot(server_slot & slot, const server_tokens & input_tokens) {
    const auto snap_state = inspect_kv_snapshot_state();
    const uint32_t min_tokens = snap_state.min_tokens;
    if (!snap_state.enabled) {
        slot.diag_kv_snap_restore_status = "skip_disabled";
        return false;
    }
    if (!snap_state.propagated || !snap_state.store) {
        slot.diag_kv_snap_restore_status = "skip_unattached";
        return false;
    }
    auto & snap_store = snap_state.store;
    if (!ctx_tgt || !slot.task) {
        slot.diag_kv_snap_restore_status = "skip_non_completion";
        return false;
    }
    if (slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        slot.diag_kv_snap_restore_status = "skip_non_completion";
        return false;
    }
    if (input_tokens.has_media()) {
        slot.diag_kv_snap_restore_status = "skip_media";
        return false;
    }
    if (n_swa != 0) {
        slot.diag_kv_snap_restore_status = "skip_swa";
        return false;
    }
    const llama_tokens raw_prompt = input_tokens.get_text_tokens();
    if (raw_prompt.size() != input_tokens.size()) {
        slot.diag_kv_snap_restore_status = "skip_media";
        return false;
    }
    if (raw_prompt.size() < min_tokens) {
        slot.diag_kv_snap_restore_status = "skip_below_min_tokens";
        return false;
    }

    const size_t raw_lcp = slot.task->params.cache_prompt
        ? (size_t) slot.prompt.tokens.get_common_prefix(input_tokens)
        : 0u;
    const size_t in_ram_prefix = effective_ram_prefix_tokens(slot, input_tokens, raw_lcp);
    if (in_ram_prefix + 1u >= raw_prompt.size()) {
        slot.diag_kv_snap_restore_status = "skip_ram_covered";
        return false;
    }

    const auto spec = build_kv_snapshot_spec();
    const std::string want_spec_hash = llama_kv_snapshot_store::compute_spec_hash(spec);
    const bool has_dft_ctx = (ctx_dft != nullptr);
    const auto dft_spec = has_dft_ctx ? build_kv_snapshot_draft_spec() : llama_kv_snapshot_context_spec{};
    const std::string want_dft_spec_hash = has_dft_ctx
        ? llama_kv_snapshot_store::compute_spec_hash(dft_spec)
        : std::string();
    auto entries = snap_store->list_entries();
    if (entries.empty()) {
        slot.diag_kv_snap_restore_status = "skip_no_entries";
        return false;
    }

    // Longest matching prefix first (bounded to <= max_entries, default 8).
    std::sort(entries.begin(), entries.end(),
        [](const llama_kv_snapshot_entry_info & a, const llama_kv_snapshot_entry_info & b) {
            if (a.n_tokens != b.n_tokens) {
                return a.n_tokens > b.n_tokens;
            }
            return a.last_used_epoch_ms > b.last_used_epoch_ms;
        });

    const bool require_strict_prefix = (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART);
    const bool require_dft = draft_requires_kv_snapshot(raw_prompt.size());

    bool saw_spec_mismatch   = false;
    bool saw_ram_covered     = false;
    bool saw_strict_prefix   = false;
    bool saw_draft_mismatch  = false;
    bool saw_key_miss        = false;

    for (const auto & e : entries) {
        if (e.spec_hash != want_spec_hash ||
            e.n_ctx     != spec.n_ctx ||
            e.type_k    != spec.type_k ||
            e.type_v    != spec.type_v) {
            saw_spec_mismatch = true;
            continue;
        }
        if (e.n_tokens < min_tokens || e.n_tokens <= in_ram_prefix) {
            if (e.n_tokens <= in_ram_prefix && e.n_tokens >= min_tokens) {
                saw_ram_covered = true;
            }
            continue;
        }
        if (require_strict_prefix ? (e.n_tokens >= raw_prompt.size()) : (e.n_tokens > raw_prompt.size())) {
            if (require_strict_prefix && e.n_tokens == raw_prompt.size()) {
                saw_strict_prefix = true;
            }
            continue;
        }
        if (require_dft &&
            (!e.has_draft() ||
             e.dft_spec_hash != want_dft_spec_hash ||
             e.dft_n_ctx     != dft_spec.n_ctx ||
             e.dft_type_k    != dft_spec.type_k ||
             e.dft_type_v    != dft_spec.type_v)) {
            saw_draft_mismatch = true;
            continue;
        }
        const std::string cand_key = llama_kv_snapshot_store::compute_key(spec, raw_prompt.data(), e.n_tokens);
        if (cand_key != e.key) {
            saw_key_miss = true;
            continue;
        }

        if (!ensure_kv_resident_for_server("kv_snapshot_restore")) {
            slot.diag_kv_snap_restore_status = "failed_evicted";
            slot.diag_slot_reset_forced      = true;
            slot.diag_slot_reset_reason      = "kv_evicted_no_snapshot";
            return false;
        }

        const uint64_t corrupt_before = snap_store->stats().corrupt_removed;
        const int64_t t0 = ggml_time_us();
        std::vector<llama_token> loaded_tokens;
        bool dft_restored = false;
        if (snap_store->load_session_snapshot(
                ctx_tgt, slot.id, e.key, spec, &loaded_tokens, raw_prompt.data(), e.n_tokens,
                has_dft_ctx ? ctx_dft.get() : nullptr,
                has_dft_ctx ? &dft_spec : nullptr,
                require_dft,
                &dft_restored)) {
            if (has_dft_ctx && !dft_restored) {
                if (slots.size() == 1) {
                    llama_memory_clear(llama_get_memory(ctx_dft.get()), true);
                } else {
                    common_context_seq_rm(ctx_dft.get(), slot.id, -1, -1);
                }
            }
            if (this->spec) {
                common_speculative_begin(this->spec.get(), slot.id, {});
            }
            slot.prompt.tokens.clear();
            slot.prompt.checkpoints.clear();
            slot.spec_ckpt.clear();
            slot.prompt.tokens.insert(loaded_tokens);
            const double load_ms              = (ggml_time_us() - t0) / 1000.0;
            slot.diag_disk_snapshot_restored  = true;
            slot.diag_snapshot_restore_ms     = load_ms;
            slot.diag_kv_snap_restore_status  = "hit";
            slot.diag_kv_snap_restored_tokens = (int32_t) loaded_tokens.size();
            const std::string log_line = string_format(
                "[kv-snapshot] HIT restored %zu tokens in %.1f ms (key=%.12s, draft=%d)",
                loaded_tokens.size(), load_ms, e.key.c_str(), dft_restored ? 1 : 0);
            LOG_INF("%s\n", log_line.c_str());
            emit_kv_diag_log(log_line);
            return true;
        }

        const double fail_ms = (ggml_time_us() - t0) / 1000.0;
        const uint64_t corrupt_after = snap_store->stats().corrupt_removed;
        slot.diag_snapshot_restore_ms    = fail_ms;
        slot.diag_kv_snap_restore_status = "failed_invalidated";
        slot.diag_kv_snap_invalidation   = (corrupt_after > corrupt_before)
            ? "restore_corrupt_cleared"
            : "restore_failed_cleared";
        slot.diag_slot_reset_forced      = true;
        slot.diag_slot_reset_reason      = "restore_failed";
        const std::string fail_line = string_format(
            "[kv-snapshot] RESTORE FAILED key=%.12s in %.1f ms (invalidation=%s)",
            e.key.c_str(), fail_ms, slot.diag_kv_snap_invalidation.c_str());
        LOG_WRN("%s\n", fail_line.c_str());
        emit_kv_diag_log(fail_line);

        // Failed restore: leave slot + context cleanly empty for normal prefill.
        if (slots.size() == 1) {
            llama_memory_clear(llama_get_memory(ctx_tgt), true);
        } else {
            common_context_seq_rm(ctx_tgt, slot.id, -1, -1);
        }
        if (ctx_dft) {
            if (slots.size() == 1) {
                llama_memory_clear(llama_get_memory(ctx_dft.get()), true);
            } else {
                common_context_seq_rm(ctx_dft.get(), slot.id, -1, -1);
            }
        }
        if (this->spec) {
            common_speculative_begin(this->spec.get(), slot.id, {});
        }
        slot.prompt.tokens.clear();
        slot.prompt.checkpoints.clear();
        slot.spec_ckpt.clear();
        return false;
    }

    if (saw_key_miss) {
        slot.diag_kv_snap_restore_status = "miss";
    } else if (saw_draft_mismatch) {
        slot.diag_kv_snap_restore_status = "skip_draft_mismatch";
    } else if (saw_strict_prefix) {
        slot.diag_kv_snap_restore_status = "skip_strict_prefix";
    } else if (saw_ram_covered) {
        slot.diag_kv_snap_restore_status = "skip_ram_covered";
    } else if (saw_spec_mismatch) {
        slot.diag_kv_snap_restore_status = "skip_spec_mismatch";
    } else {
        slot.diag_kv_snap_restore_status = "miss";
    }
    return false;
}

void server_context_impl::try_create_post_prefill_checkpoint(server_slot & slot) {
    if (params_base.n_ctx_checkpoints <= 0 || !ctx_tgt || !slot.task) {
        return;
    }
    if (slot.task->type != SERVER_TASK_TYPE_COMPLETION ||
        !slot.task->params.cache_prompt ||
        slot.prompt.tokens.has_media()) {
        return;
    }
    const bool needs_ckpt =
        n_swa == 0 &&
        (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
         ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS);
    if (!needs_ckpt) {
        return;
    }
    const bool streaming_ultra_long =
        llama_n_ctx(ctx_tgt) > 131072u ||
        llama_context_get_pressure_stats(ctx_tgt).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING;
    if (streaming_ultra_long) {
        return;
    }

    const auto memory  = llama_get_memory(ctx_tgt);
    const auto pos_min = llama_memory_seq_pos_min(memory, slot.id);
    const auto pos_max = llama_memory_seq_pos_max(memory, slot.id);
    if (pos_min < 0 || pos_max + 1 != slot.prompt.tokens.pos_next()) {
        return;
    }
    if (!slot.prompt.checkpoints.empty() &&
        slot.prompt.n_tokens() <= slot.prompt.checkpoints.back().n_tokens) {
        return;
    }
    // If we already placed a pre-<think> checkpoint right before the trailing
    // generation thinking tag (for templates that strip <think> from history),
    // keep it instead of overwriting or evicting earlier checkpoints for 1-4 tokens.
    if (slot.task->params.n_before_gen_think > 0 &&
        !slot.prompt.checkpoints.empty() &&
        slot.prompt.checkpoints.back().n_tokens == slot.task->params.n_before_gen_think) {
        return;
    }

    const int64_t t0 = ggml_time_us();
    create_checkpoint(slot, /*n_tokens_cur=*/ 0, pos_min, pos_max);
    const int64_t ckpt_us = ggml_time_us() - t0;
    if (slot.t_start_generation > 0 && ckpt_us > 0) {
        slot.t_start_generation += ckpt_us;
    }
}

// The last user boundary advances on every chat turn. Both that boundary
// and the full prompt must observe the same resave interval. Check the
// actual store: a slot can change conversations, inherit a parent's prompt,
// or outlive a cleared/evicted entry. Only hash lengths inside the interval.
bool server_context_impl::has_recent_kv_snapshot_prefix(
        const llama_kv_snapshot_store & store,
        const llama_kv_snapshot_context_spec & spec,
        const llama_kv_snapshot_context_spec * required_draft,
        const llama_tokens & prompt, size_t n_tokens, uint32_t min_tokens) const {
    const auto spec_hash = llama_kv_snapshot_store::compute_spec_hash(spec);
    for (const auto & e : store.list_entries()) {
        if (e.spec_hash != spec_hash || e.n_tokens < min_tokens || e.n_tokens >= n_tokens ||
            n_tokens - e.n_tokens >= k_kv_snapshot_min_new_tokens_resave) {
            continue;
        }
        if (llama_kv_snapshot_store::compute_key(spec, prompt.data(), e.n_tokens) == e.key &&
            store.has_snapshot(e.key, spec, required_draft, required_draft != nullptr)) {
            return true;
        }
    }
    return false;
}

void server_context_impl::try_save_kv_snapshot_prefix(server_slot & slot, int32_t n_prefix) {
    slot.kv_snapshot_prefix_pending = false;
    uint32_t min_tokens = k_llama_kv_snapshot_default_min_tokens;
    auto snap_store = acquire_active_kv_snapshot_store(&min_tokens);
    if (!snap_store || !ctx_tgt || !slot.task || n_prefix <= 0) {
        return;
    }
    if (slot.task->type != SERVER_TASK_TYPE_COMPLETION ||
        slot.task->tokens.has_media() || slot.prompt.tokens.has_media() ||
        n_swa != 0 || (uint32_t) n_prefix < min_tokens) {
        return;
    }
    const llama_tokens raw_prompt = slot.prompt.tokens.get_text_tokens();
    if (raw_prompt.size() != slot.prompt.tokens.size() ||
        raw_prompt.size() < (size_t) n_prefix) {
        return;
    }
    const auto spec = build_kv_snapshot_spec();
    const bool require_dft = draft_requires_kv_snapshot((size_t) n_prefix);
    const bool save_dft    = draft_state_ready_for_snapshot(slot, (size_t) n_prefix);
    if (require_dft && !save_dft) {
        return;
    }
    const auto dft_spec = save_dft ? build_kv_snapshot_draft_spec() : llama_kv_snapshot_context_spec{};
    const std::string key = llama_kv_snapshot_store::compute_key(spec, raw_prompt.data(), (size_t) n_prefix);
    if (snap_store->has_snapshot(key, spec, save_dft ? &dft_spec : nullptr, require_dft) ||
        has_recent_kv_snapshot_prefix(*snap_store, spec, require_dft ? &dft_spec : nullptr,
                                      raw_prompt, (size_t) n_prefix, min_tokens)) {
        return;
    }

    const int64_t t0 = ggml_time_us();
    std::string saved_key;
    uint64_t saved_bytes = 0;
    uint64_t saved_dft_bytes = 0;
    const bool ok = snap_store->save_session_snapshot(
        ctx_tgt, slot.id, raw_prompt.data(), (size_t) n_prefix, spec, &saved_key, &saved_bytes,
        save_dft ? ctx_dft.get() : nullptr,
        save_dft ? &dft_spec : nullptr,
        &saved_dft_bytes);
    const int64_t save_us = ggml_time_us() - t0;
    if (ok) {
        slot.diag_kv_snap_save_status  = "saved_prefix";
        slot.diag_kv_snap_saved_tokens = n_prefix;
        slot.diag_snapshot_save_ms    += save_us / 1000.0;
        const std::string log_line = string_format(
            "[kv-snapshot] SAVED prefix %d tokens (%.2f MiB, draft %.2f MiB in %.1f ms, key=%.12s)",
            n_prefix,
            (double) saved_bytes / (1024.0 * 1024.0),
            (double) saved_dft_bytes / (1024.0 * 1024.0),
            save_us / 1000.0,
            saved_key.c_str());
        LOG_INF("%s\n", log_line.c_str());
        emit_kv_diag_log(log_line);
    }
}

void server_context_impl::try_save_kv_snapshot_after_prefill(server_slot & slot) {
    const auto snap_state = inspect_kv_snapshot_state();
    const uint32_t min_tokens = snap_state.min_tokens;
    const bool already_saved_prefix = (slot.diag_kv_snap_save_status == "saved_prefix");
    auto set_skip = [&](const char * reason) {
        if (!already_saved_prefix) {
            slot.diag_kv_snap_save_status = reason;
        }
    };
    if (!snap_state.enabled) {
        set_skip("skip_disabled");
        return;
    }
    if (!snap_state.propagated || !snap_state.store) {
        set_skip("skip_unattached");
        return;
    }
    auto & snap_store = snap_state.store;
    if (!ctx_tgt || !slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        set_skip("skip_non_completion");
        return;
    }
    if (slot.task->tokens.has_media() || slot.prompt.tokens.has_media()) {
        set_skip("skip_media");
        return;
    }
    if (n_swa != 0) {
        set_skip("skip_swa");
        return;
    }
    const llama_tokens raw_prompt = slot.prompt.tokens.get_text_tokens();
    if (raw_prompt.size() != slot.prompt.tokens.size()) {
        set_skip("skip_media");
        return;
    }
    if (raw_prompt.size() < min_tokens) {
        set_skip("skip_below_min_tokens");
        return;
    }
    const auto spec = build_kv_snapshot_spec();
    const bool require_dft = draft_requires_kv_snapshot(raw_prompt.size());
    const bool save_dft    = draft_state_ready_for_snapshot(slot, raw_prompt.size());
    if (require_dft && !save_dft) {
        set_skip("skip_draft_not_ready");
        return;
    }
    const auto dft_spec = save_dft ? build_kv_snapshot_draft_spec() : llama_kv_snapshot_context_spec{};
    const std::string key = llama_kv_snapshot_store::compute_key(spec, raw_prompt.data(), raw_prompt.size());
    if (snap_store->has_snapshot(key, spec, save_dft ? &dft_spec : nullptr, require_dft)) {
        set_skip("already_present");
        return;
    }
    if (has_recent_kv_snapshot_prefix(*snap_store, spec, require_dft ? &dft_spec : nullptr,
                                      raw_prompt, raw_prompt.size(), min_tokens)) {
        set_skip("skip_resave_delta");
        return;
    }

    const int64_t t0 = ggml_time_us();
    std::string saved_key;
    uint64_t saved_bytes = 0;
    uint64_t saved_dft_bytes = 0;
    const bool ok = snap_store->save_session_snapshot(
        ctx_tgt, slot.id, raw_prompt.data(), raw_prompt.size(), spec, &saved_key, &saved_bytes,
        save_dft ? ctx_dft.get() : nullptr,
        save_dft ? &dft_spec : nullptr,
        &saved_dft_bytes);
    const int64_t save_us = ggml_time_us() - t0;
    if (slot.t_start_generation > 0 && save_us > 0) {
        slot.t_start_generation += save_us;
    }
    if (ok) {
        slot.diag_kv_snap_save_status  = "saved";
        slot.diag_kv_snap_saved_tokens = (int32_t) raw_prompt.size();
        slot.diag_snapshot_save_ms    += save_us / 1000.0;
        const std::string log_line = string_format(
            "[kv-snapshot] SAVED %zu tokens (%.2f MiB, draft %.2f MiB in %.1f ms, key=%.12s)",
            raw_prompt.size(),
            (double) saved_bytes / (1024.0 * 1024.0),
            (double) saved_dft_bytes / (1024.0 * 1024.0),
            save_us / 1000.0,
            saved_key.c_str());
        LOG_INF("%s\n", log_line.c_str());
        emit_kv_diag_log(log_line);
    } else {
        slot.diag_kv_snap_save_status = "failed";
        slot.diag_snapshot_save_ms   += save_us / 1000.0;
        const std::string fail_line = string_format(
            "[kv-snapshot] SAVE FAILED %zu tokens in %.1f ms (key=%.12s)",
            raw_prompt.size(), save_us / 1000.0, key.c_str());
        LOG_WRN("%s\n", fail_line.c_str());
        emit_kv_diag_log(fail_line);
    }
}

bool server_context_impl::are_all_slots_idle() const {
    for (const auto & slot : slots) {
        if (slot.is_processing()) {
            return false;
        }
    }
    return true;
}

void server_context_impl::maybe_trim_kv_memory() {
    if (!kv_trim_pending) {
        return;
    }
    kv_trim_pending = false;

    // llama_memory_trim() is an O(1) no-op when paged KV is disabled,
    // preserves all live cells via order-preserving compaction, and
    // reclaims free physical pages back to the backend/OS.
    size_t freed_tgt = 0;
    if (ctx_tgt) {
        freed_tgt = llama_memory_trim(llama_get_memory(ctx_tgt));
    }
    size_t freed_dft = 0;
    if (ctx_dft) {
        freed_dft = llama_memory_trim(llama_get_memory(ctx_dft.get()));
    }
    if (freed_tgt > 0 || freed_dft > 0) {
        SRV_INF("paged KV idle trim reclaimed %.2f MiB (target: %.2f MiB, draft: %.2f MiB)\n",
                (double) (freed_tgt + freed_dft) / (1024.0 * 1024.0),
                (double) freed_tgt / (1024.0 * 1024.0),
                (double) freed_dft / (1024.0 * 1024.0));
    }
}

// Clear cached slot prompts/checkpoints after an unrecoverable idle-evict
// restore failure (or unexpected eviction) so active/next turns re-prefill
// cleanly from pos 0 instead of hitting pos_min == -1.
void server_context_impl::invalidate_all_slots_kv(const char * reason, bool clear_tgt, bool clear_dft) {
    SRV_WRN("%s: %s — clearing cached slot prompts and checkpoints for clean re-prefill\n",
            __func__, reason);
    if (clear_tgt && ctx_tgt) {
        if (llama_memory_t mem = llama_get_memory(ctx_tgt)) {
            llama_memory_clear(mem, false);
        }
        // Flush any stale IDLE_EVICT metadata & backing file now that clear_gen incremented.
        (void) llama_context_kv_ensure_resident(ctx_tgt);
    }
    if (clear_dft && ctx_dft) {
        if (llama_memory_t mem = llama_get_memory(ctx_dft.get())) {
            llama_memory_clear(mem, false);
        }
        (void) llama_context_kv_ensure_resident(ctx_dft.get());
    }
    for (auto & s : slots) {
        if (clear_tgt) {
            if (s.spec) {
                common_speculative_begin(s.spec, s.id, {});
            }
            s.prompt.tokens.clear();
            s.prompt.checkpoints.clear();
            s.spec_ckpt.clear();
            s.n_prompt_tokens_cache = 0;
            s.diag_kv_evicted_before_start = true;
            if (s.state == SLOT_STATE_PROCESSING_PROMPT) {
                s.n_prompt_tokens_processed = 0;
            } else if (s.state == SLOT_STATE_GENERATING) {
                send_error(s, "KV cache lost after failed idle restore", ERROR_TYPE_SERVER);
                s.release();
            }
        } else if (clear_dft) {
            if (s.spec) {
                common_speculative_begin(s.spec, s.id, {});
            }
            for (auto & ckpt : s.prompt.checkpoints) {
                ckpt.clear_dft();
            }
            s.spec_ckpt.clear_dft();
        }
    }
}

// Ensure target and draft KV/recurrent buffers are resident when resuming
// from LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT (leaving STREAMING mode untouched).
// Returns true if memory is intact/resident; returns false if restore failed
// (after gracefully invalidating affected slots so callers never abort).
bool server_context_impl::ensure_kv_resident_for_server(const char * caller) {
    bool ok = true;

    auto ensure_one = [&](llama_context * ctx, const char * label, bool is_tgt) {
        if (!ctx) {
            return;
        }
        llama_memory_t mem = llama_get_memory(ctx);
        if (!mem) {
            return;
        }
        const bool was_evicted = llama_memory_is_evicted(mem);
        const auto pstats      = llama_context_get_pressure_stats(ctx);
        const bool was_idle    = (pstats.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT);
        if (!was_evicted && !was_idle) {
            return;
        }
        if (!llama_context_kv_ensure_resident(ctx)) {
            SRV_WRN("%s: failed to restore %s KV from IDLE_EVICT\n", caller, label);
            invalidate_all_slots_kv(
                    is_tgt ? "target IDLE_EVICT restore failed" : "draft IDLE_EVICT restore failed",
                    is_tgt, is_tgt ? (ctx_dft != nullptr) : true);
            ok = false;
            return;
        }
        if (llama_memory_is_evicted(mem)) {
            bool any_cached = false;
            for (const auto & s : slots) {
                if (s.prompt.n_tokens() > 0 || !s.prompt.checkpoints.empty()) {
                    any_cached = true;
                    break;
                }
            }
            if (any_cached) {
                SRV_WRN("%s: %s memory remains evicted without a restorable snapshot\n", caller, label);
                invalidate_all_slots_kv(
                        is_tgt ? "target KV evicted without snapshot" : "draft KV evicted without snapshot",
                        is_tgt, is_tgt ? (ctx_dft != nullptr) : true);
                ok = false;
            }
        }
    };

    ensure_one(ctx_tgt,       "target", true);
    ensure_one(ctx_dft.get(), "draft",  false);
    return ok;
}

void server_context_impl::slot_save_and_clear(server_slot & slot) {
    if (slot.prompt.n_tokens() == 0) {
        return;
    }
    if (slot.prompt_cacheable) {
        if (!ensure_kv_resident_for_server("slot_save_and_clear") || slot.prompt.n_tokens() == 0) {
            return;
        }
        SLT_INF(slot, "%s", "saving idle slot to prompt cache\n");
        SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
        slot.prompt_save(*prompt_cache);
        prompt_cache->update();
    }
    slot.prompt_clear(false);
    kv_trim_pending = true;
}

// n_tokens_cur: the number of tokens added to the batch for the current slot
bool server_context_impl::create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
    if (slot.skip_ram_checkpoints || params_base.n_ctx_checkpoints <= 0) {
        return false;
    }
    while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
        // make room for the new checkpoint, if needed
        const auto & cur = slot.prompt.checkpoints.front();

        SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

        slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
    }

    const bool dft_aligned = ctx_dft &&
        llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), slot.id) == pos_max;
    // This cache is optional. Check the combined target and aligned draft
    // before allocating either, and never expose a partially saved entry.
    auto skip = [&]() {
        slot.skip_ram_checkpoints = true;
        slot.prompt.checkpoints.clear();
        return false;
    };
    try {
        const size_t budget = checkpoint_budget_cb ? checkpoint_budget_cb() : SIZE_MAX;
        common_prompt_checkpoint next{};
        next.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);
        if (!next.try_save_prompt(ctx_tgt, dft_aligned ? ctx_dft.get() : nullptr, slot.id, budget)) {
            SLT_WRN(slot, "skipping optional RAM checkpoint (budget=%zu bytes or incomplete state)\n", budget);
            return skip();
        }
        slot.prompt.checkpoints.emplace_back(std::move(next));
    } catch (const std::bad_alloc &) {
        SLT_WRN(slot, "%s", "skipping optional RAM checkpoint after allocation failure\n");
        return skip();
    }

    const auto & cur = slot.prompt.checkpoints.back();
    SLT_INF(slot,
            "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
            (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
            cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    return true;
}
