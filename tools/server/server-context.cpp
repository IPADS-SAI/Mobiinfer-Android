#include "server-context-impl.h"
#include "server-greedy-argmax.h"
#include "server-media-embd-batch.h"
#include "server-prompt-progress.h"
#include "src/llama-ext.h"
#include "q4-diag.h"
#include "q4-trace.h"

#include "log.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

int32_t server_kv_snapshot_stable_prefix(const llama_vocab * vocab, const server_tokens & input);

void server_context_impl::handle_sleeping_state(bool new_state) {
    GGML_ASSERT(sleeping != new_state);
    if (new_state) {
        SRV_INF("%s", "server is entering sleeping state\n");
        destroy();
    } else {
        SRV_INF("%s", "server is exiting sleeping state\n");
        if (!load_model(params_base)) {
            SRV_ERR("%s", "failed to reload model after sleeping; terminating server queue\n");
            // start_loop() holds queue_tasks.mutex_tasks while invoking on_sleeping_state(false).
            queue_tasks.terminate_locked();
            queue_results.wakeup();
            return;
        }
    }
    sleeping = new_state;
}

int32_t server_context_impl::prefill_warm_tail() const {
    if (params_base.moe_experts.empty() || runtime_cfg.moe_prefill_warm_rows <= 0) return 0;
    return std::min({runtime_cfg.moe_prefill_warm_rows,
                     params_base.n_batch, params_base.n_ubatch});
}

int32_t server_context_impl::prefill_batch_limit(const server_slot & slot, int32_t capacity) const {
    const int32_t remaining = slot.task->n_tokens() - slot.prompt.n_tokens();
    int32_t tail = prefill_warm_tail();
    if (tail > 0) capacity = std::min(capacity, params_base.n_ubatch);
    if (params_base.prefill_short_batch > 0 &&
            slot.task->type == SERVER_TASK_TYPE_COMPLETION && !slot.task->tokens.has_media()) {
        const int32_t ubatch = llama_n_ubatch(ctx_tgt);
        const int32_t uncached = slot.task->n_tokens() - slot.n_prompt_tokens_cache;
        // Keep the choice for the full request, including the final prompt chunk.
        const int32_t limit = uncached <= params_base.prefill_short_batch ? params_base.prefill_short_batch : ubatch;
        if (slot.n_prompt_tokens_processed == 0) {
            SLT_INF(slot, "adaptive prefill: uncached=%d cached=%d chunk_limit=%d\n",
                    uncached, slot.n_prompt_tokens_cache, limit);
        }
        capacity = std::min({capacity, limit, ubatch});
        tail = std::min(tail, capacity);
    }
    if (tail > 0 && remaining > capacity && remaining - capacity < tail) {
        return remaining - tail;
    }
    return capacity;
}

void server_context_impl::update_slots() {
    const auto pressure_cb = moe_pressure_owner_cb.load(std::memory_order_acquire);
    if (pressure_cb && ctx_tgt) {
        pressure_cb(ctx_tgt, are_all_slots_idle());
    }
    if (ctx_tgt && llama_moe_progressive_boot_pending(ctx_tgt)) {
        llama_moe_progressive_boot_step(ctx_tgt, /*max_chunks=*/0, /*max_ms=*/25);
    }

    // check if all slots are idle
    if (are_all_slots_idle()) {
        SRV_INF("%s", "all slots are idle\n");
        maybe_trim_kv_memory();
        try_unload_mmproj_after_encode(/*allow_generating_slots=*/false);
        return;
    }

    // Auto-restore idle Flash-offloaded KV before inspecting pos_min/pos_max,
    // checkpoints, prompt cache reuse, or running seq_rm/seq_add.
    if (!ensure_kv_resident_for_server("update_slots") && are_all_slots_idle()) {
        return;
    }

    {
        SRV_DBG("%s", "posting NEXT_RESPONSE\n");

        server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
        task.id = queue_tasks.get_new_id();
        queue_tasks.post(std::move(task));
    }

    // apply context-shift if needed
    // TODO: simplify and improve
    for (server_slot & slot : slots) {
        if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            if (!params_base.ctx_shift) {
                // Redundant guard: normally caught in process_token(); stop cleanly as
                // finish_reason="length" instead of failing with HTTP 500.
                slot.truncated      = true;
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;
                slot.print_timings();
                send_final_response(slot);
                metrics.on_prediction(slot);
                slot.release();
                continue;
            }

            if (mctx) {
                // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                // we don't support ctx_shift because an image chunk may contains multiple tokens
                send_error(slot, "context shift is not supported by multimodal", ERROR_TYPE_SERVER);
                slot.release();
                continue;
            }

            if (slot.task->is_parent() || slot.task->is_child()) {
                send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                slot.release();
                continue;
            }

            // Shift context
            int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

            if (add_bos_token) {
                n_keep += 1;
            }

            n_keep = std::min(slot.n_ctx - 4, n_keep);

            const int n_left    = slot.prompt.n_tokens() - n_keep;
            const int n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

            SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

            common_context_seq_rm (ctx_tgt, slot.id, n_keep            , n_keep + n_discard);
            common_context_seq_add(ctx_tgt, slot.id, n_keep + n_discard, slot.prompt.n_tokens(), -n_discard);

            if (ctx_dft) {
                if (dft_swa_sink > 0 || !llama_memory_can_shift(llama_get_memory(ctx_dft.get()))) {
                    // Shifting KV positions across fixed sink RoPE positions (or non-shiftable
                    // draft memory) would corrupt draft KV; clear draft sequence cleanly.
                    common_context_seq_rm(ctx_dft.get(), slot.id, -1, -1);
                } else {
                    common_context_seq_rm (ctx_dft.get(), slot.id, n_keep            , n_keep + n_discard);
                    common_context_seq_add(ctx_dft.get(), slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);
                }
            }

            // add generated tokens to cache
            // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
            {
                GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                    new_tokens[i - n_discard] = new_tokens[i];
                }

                new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                slot.prompt.tokens.clear();
                slot.prompt.tokens.insert(new_tokens);
            }

            slot.truncated = true;
            slot.diag_context_shifted = true;
        }
    }

    // start populating the batch for this iteration
    common_batch_clear(batch);
    batch_is_embd = false;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    std::vector<server_slot *> generating;
    std::vector<server_slot *> drafting;
    int32_t n_batch = llama_n_batch(ctx_tgt);
    int32_t replay_rows = 0;

    // determine which slots are generating and drafting
    for (auto & slot : slots) {
        if (slot.state != SLOT_STATE_GENERATING) {
            continue;
        }

        // check if we can batch this slot with the previous one
        if (!slot_batched) {
            slot_batched = &slot;
        } else if (!slot_batched->can_batch_with(slot)) {
            continue;
        }

        generating.push_back(&slot);
        replay_rows += (int32_t) slot.spec_draft.size();
    }

    // A checkpoint replay includes a target-sampled replacement. Never
    // truncate or split those rows. They fit together because they are a
    // subset of the previous verification batch. New arrivals can wait.
    if (replay_rows > 0 && replay_rows + (int32_t) generating.size() > n_batch) {
        generating.erase(std::remove_if(generating.begin(), generating.end(),
                [](const server_slot * slot) { return slot->spec_draft.empty(); }), generating.end());
        slot_batched = generating.front();
    }

    for (auto * slot_ptr : generating) {
        auto & slot = *slot_ptr;

        // Optional text-only recurrent checkpoints reduce history replay on
        // the next chat turn. Save before drafting or appending batch tokens.
        const int decode_checkpoint_step = runtime_cfg.decode_checkpoint_step;
        const int64_t checkpoint_tokens = slot.prompt.n_tokens();
        const bool checkpoint_spacing = slot.prompt.checkpoints.empty() ||
            checkpoint_tokens >= slot.prompt.checkpoints.back().n_tokens + decode_checkpoint_step;
        const bool streaming_ultra_long =
            llama_n_ctx(ctx_tgt) > 131072u ||
            llama_context_get_pressure_stats(ctx_tgt).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING;
        if (!streaming_ultra_long && !slot.skip_ram_checkpoints &&
            decode_checkpoint_step > 0 && params_base.n_ctx_checkpoints > 0 &&
            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
            slot.task->params.cache_prompt && !slot.prompt.tokens.has_mtmd &&
            slot.spec_draft.empty() && slot.n_decoded >= decode_checkpoint_step && checkpoint_spacing) {
            const auto memory = llama_get_memory(ctx_tgt);
            const auto pos_min = llama_memory_seq_pos_min(memory, slot.id);
            const auto pos_max = llama_memory_seq_pos_max(memory, slot.id);
            const bool draft_aligned = !ctx_dft || dft_is_dspine ||
                llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), slot.id) == pos_max;
            // A checkpoint must describe precisely the accepted prefix, not
            // speculative future tokens still present in a context.
            if (pos_min >= 0 && pos_max + 1 == slot.prompt.tokens.pos_next() && draft_aligned &&
                    create_checkpoint(slot, 0, pos_min, pos_max)) {
                SLT_INF(slot, "decode checkpoint at %" PRId64 " cached tokens, n_decoded=%d\n",
                        checkpoint_tokens, slot.n_decoded);
            }
        }

        if (spec) {
            common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

            const bool use_ckpt_tgt =
                ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL || q4diag::env_force_ckpt();
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            const int n_draft_max = slot.spec_decode_replacement ? 0 : slot.get_n_draft_max();
            slot.spec_decode_replacement = false;

            if (n_draft_max > 0) {
                GGML_ASSERT(slot.can_speculate());

                if (!slot.spec_draft.empty()) {
                    // we have a previous (partial) draft to reuse
                    if (use_ckpt_tgt) {
                        GGML_ASSERT(!slot.spec_ckpt.empty());
                    }
                } else {
                    GGML_ASSERT(slot.spec_i_batch.empty());

                    slot.spec_ckpt.update_pos(
                            slot.prompt.n_tokens(),
                            llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                            llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));

                    if (use_ckpt_dft) {
                        slot.spec_ckpt.update_dft(ctx_dft.get(), slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
                    }

                    // Zero-copy prompt view whenever no media chunks are present (even on VLM
                    // sessions where has_mtmd == true); only filter via get_text_tokens() when
                    // multimodal placeholders actually exist.
                    const llama_tokens * spec_prompt_ptr = nullptr;
                    if (!slot.prompt.tokens.has_media()) {
                        spec_prompt_ptr = &slot.prompt.tokens.get_tokens_no_media();
                    } else {
                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();
                        spec_prompt_ptr  = &slot.spec_prompt;
                    }

                    int eff_draft_max = n_draft_max;
                    float eff_draft_p_min = -1.0f;
                    int32_t eff_window_slots = -1;
                    bool window_pressure_shrunk = false;
                    {
                        const int32_t win_w   = llama_moe_window_width(ctx_tgt);
                        const size_t full_b   = llama_moe_pressure_full_bytes(ctx_tgt);
                        const size_t mapped_b = llama_moe_chunk_paging_mapped_bytes(ctx_tgt);
                        if (win_w > 0) {
                            if (full_b > 0 && mapped_b > 0 && mapped_b < full_b) {
                                eff_window_slots = (int32_t) std::max<int64_t>(
                                        1, ((int64_t) win_w * (int64_t) mapped_b) / (int64_t) full_b);
                            } else {
                                eff_window_slots = win_w;
                            }
                        }
                        if (full_b > 0 && mapped_b > 0 && mapped_b * 100 < full_b * 85) {
                            window_pressure_shrunk = true;
                            if (runtime_cfg.moe_shrunk_draft_pmin > 0.0f) {
                                eff_draft_p_min = runtime_cfg.moe_shrunk_draft_pmin;
                            }
                            if (runtime_cfg.moe_shrunk_draft_nmax > 0) {
                                eff_draft_max = std::min(eff_draft_max, runtime_cfg.moe_shrunk_draft_nmax);
                            }
                        }
                    }

                    slot.spec_tree.clear();
                    slot.spec_tree_armed = false;
                    slot.spec_tree_anchor_pos = -1;

                    const bool spec_deterministic =
                        slot.task != nullptr &&
                        (slot.task->params.sampling.temp <= 0.0f ||
                         slot.task->params.sampling.seed != LLAMA_DEFAULT_SEED);

                    common_speculative_get_draft_params(spec.get(), slot.id) = {
                        /* .drafting               = */ true,
                        /* .n_max                  = */ eff_draft_max,
                        /* .n_past                 = */ slot.prompt.n_tokens(),
                        /* .id_last                = */ slot.sampled,
                        /* .prompt                 = */ spec_prompt_ptr,
                        /* .result                 = */ &slot.spec_draft,
                        /* .p_min                  = */ eff_draft_p_min,
                        /* .eff_window_slots       = */ eff_window_slots,
                        /* .window_pressure_shrunk = */ window_pressure_shrunk,
                        /* .ddtree_result          = */ &slot.spec_tree,
                        /* .deterministic          = */ spec_deterministic,
                    };

                    drafting.push_back(&slot);
                }
            }
        }
    }

    // All verification logits must come from one target decode. Reserve the
    // sampled token for every slot and share the remaining rows among fresh
    // drafts. A zero n_max means unlimited, so disable a slot with no rows.
    if (!drafting.empty()) {
        int32_t available = std::max(0, n_batch - replay_rows - (int32_t) generating.size());
        const size_t n = drafting.size();
        const int32_t minimum = std::max(1, params_base.speculative.draft.n_min);
        // Replay slots temporarily drop out of this list. Keep the cursor in
        // slot IDs. If replay leaves less than a minimum draft, give this
        // slot first choice again when all verification rows are free.
        size_t first = 0;
        if (available > 0) {
            while (first < n && drafting[first]->id < next_draft_slot) {
                ++first;
            }
            if (first == n) {
                first = 0;
            }
            if (replay_rows == 0 || available >= minimum) {
                next_draft_slot = drafting[first]->id + 1;
            }
        }
        for (size_t j = 0; j < n; ++j) {
            auto * slot = drafting[(first + j) % n];
            auto & dp = common_speculative_get_draft_params(spec.get(), slot->id);
            // Rotate whole drafts if an even split would leave every slot
            // below the draft model's configured minimum.
            const int32_t shares = std::min((int32_t) (n - j), std::max(1, available / minimum));
            const int32_t share = available / shares + (available % shares != 0);
            dp.n_max = std::min(dp.n_max, share);
            dp.drafting = dp.n_max > 0;
            available -= dp.n_max;
        }
        drafting.erase(std::remove_if(drafting.begin(), drafting.end(), [&](const server_slot * slot) {
            return !common_speculative_get_draft_params(spec.get(), slot->id).drafting;
        }), drafting.end());
    }

    // Pre-arm MoE anchor-token early layers during the speculative draft HTP window (flash I/O idle).
    if (!drafting.empty() && ctx_tgt != nullptr) {
        std::array<llama_token, 8> anchor_tokens{};
        int32_t n_anchors = 0;
        for (const auto * slot_ptr : drafting) {
            if (!slot_ptr || slot_ptr->sampled == LLAMA_TOKEN_NULL) {
                continue;
            }
            const llama_token tok = slot_ptr->sampled;
            bool dup = false;
            for (int32_t i = 0; i < n_anchors; ++i) {
                if (anchor_tokens[(size_t) i] == tok) {
                    dup = true;
                    break;
                }
            }
            if (!dup && n_anchors < (int32_t) anchor_tokens.size()) {
                anchor_tokens[(size_t) n_anchors++] = tok;
            }
        }
        if (n_anchors > 0) {
            llama_moe_prefetch_anchor(ctx_tgt, anchor_tokens.data(), n_anchors);
        }
    }

    // generate the actual drafts (if any)
    {
        common_speculative_draft(spec.get());
        if (q4trace::enabled() && !drafting.empty()) {
            int n_draft = 0;
            for (const auto * slot_ptr : drafting) {
                n_draft += (int) slot_ptr->spec_draft.size();
            }
            q4trace::draft_call(n_draft, (int) llama_n_rs_seq(ctx_tgt));
        }
    }

    // Decide whether a single generating slot can run single-sequence DDTree verification
    // in this batch. Requires an exclusive single-slot decode (no other active slots sharing
    // the batch), n_leaves() > 1 (pure chains already took the zero-overhead linear path),
    // valid tree dimensions, and no forced checkpoint rollback.
    server_slot * tree_verify_slot = nullptr;
    {
        int n_active_slots = 0;
        for (const auto & s : slots) {
            if (s.state != SLOT_STATE_IDLE) {
                ++n_active_slots;
            }
        }
        const int32_t max_tree_batch = std::min<int32_t>({ 8, (int32_t) llama_n_batch(ctx_tgt), (int32_t) llama_n_ubatch(ctx_tgt) });
        for (auto * slot_ptr : drafting) {
            auto & slot = *slot_ptr;
            slot.spec_tree_armed = false;
            if (slot.spec_tree.n_leaves() <= 1) {
                slot.spec_tree.clear();
                continue;
            }
            const bool can_arm_tree =
                generating.size() == 1 &&
                n_active_slots == 1 &&
                !q4diag::env_force_ckpt() &&
                slot.spec_tree.size() >= 2 &&
                slot.spec_tree.size() <= max_tree_batch &&
                slot.spec_draft.size() == (size_t) slot.spec_tree.n_draft_nodes() &&
                common_speculative_ddtree::can_use_single_seq_tree(model_tgt, ctx_tgt, slot.spec_tree.size());
            if (can_arm_tree) {
                slot.spec_tree_armed = true;
                tree_verify_slot = &slot;
            } else {
                // Multi-slot or constrained context fallback: demote branching tree to its primary linear chain.
                slot.spec_draft = slot.spec_tree.extract_primary_chain();
                slot.spec_tree.clear();
                common_speculative_set_verified(spec.get(), slot.id, (uint16_t) slot.spec_draft.size());
            }
        }
    }

    // make checkpoints if needed
    for (auto * slot_ptr : drafting) {
        auto & slot = *slot_ptr;

        auto & draft = slot.spec_draft;
        auto & ckpt  = slot.spec_ckpt;

        slot.n_draft_total += draft.size();

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

        if (ctx_dft) {
            if (use_ckpt_dft) {
                ckpt.load_dft(ctx_dft.get(), slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
            }

            common_context_seq_rm(ctx_dft.get(), slot.id, ckpt.pos_max + 1, -1);
        }

        if (!draft.empty() && !slot.spec_tree_armed) {
            const bool use_ckpt_tgt =
                ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                q4diag::env_force_ckpt() ||
               (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

            const bool use_ckpt_dft =
               (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft.get()));

            if (use_ckpt_tgt) {
                //const int64_t t_start = ggml_time_us();

                ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);

                //const int64_t t_total = ggml_time_us() - t_start;
                //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                        ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                        (float) ckpt.size() / 1024 / 1024,
                        (float) ckpt.data_dft.size() / 1024 / 1024);
            }

            if (use_ckpt_dft) {
                ckpt.update_dft(ctx_dft.get(), slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
            }
        }
    }

    // update the batch with the sampled/drafted tokens
    for (auto * slot_ptr : generating) {
        auto & slot = *slot_ptr;

        slot.update_batch(batch);
    }

    // process in chunks of params.n_batch
    int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    // next, batch any pending prompts without exceeding n_batch
    if (!tree_verify_slot && (params_base.cont_batching || batch.n_tokens == 0)) {
        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                continue;
            }

            // check if we can batch this slot with the previous one
            if (slot_batched && !slot_batched->can_batch_with(slot)) {
                continue;
            }

            // check if this is a child slot
            if (slot.state == SLOT_STATE_WAIT_OTHER) {
                SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                continue;
            }

            // this slot still has a prompt to be processed
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                const auto & input_tokens = slot.task->tokens;
                int32_t n_stable_prefix = 0;
                if (slot.kv_snapshot_prefix_pending ||
                    (slot.state == SLOT_STATE_STARTED && slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                     n_swa == 0 && is_kv_snapshot_active())) {
                    n_stable_prefix = server_kv_snapshot_stable_prefix(vocab, input_tokens);
                }
                int32_t n_snapshot_prefix = n_stable_prefix > 0 && slot.prompt.n_tokens() <= n_stable_prefix
                    ? n_stable_prefix : slot.task->params.n_before_user;

                // used to determine the number of tokens added to the batch for the current slot
                const auto n_tokens_prev = batch.n_tokens;

                // TODO: maybe move branch to outside of this loop in the future
                if (slot.state == SLOT_STATE_STARTED) {
                    slot.t_start_process_prompt = ggml_time_us();
                    slot.t_start_generation = 0;
                    slot.reset_request_diagnostics(/*preserve_idle_signals=*/ true);
                    record_last_request_diagnostics(result_mobi_diagnostics{});
                    const bool had_prior_slot_tokens = !slot.prompt.tokens.empty();
                    const bool had_kv_evicted_prior  = slot.diag_kv_evicted_before_start;
                    slot.diag_kv_evicted_before_start = false;

                    slot.state = SLOT_STATE_PROCESSING_PROMPT;

                    SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                            slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                    // print prompt tokens (for debugging)
                    /*if (1) {
                        // first 16 tokens (avoid flooding logs)
                        for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                            SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                        }
                    } else {
                        // all
                        for (int i = 0; i < (int) input_tokens.size(); i++) {
                            SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                        }
                    }*/

                    // keep track how many tokens we can reuse from the previous state
                    int n_past = 0;

                    // empty prompt passed -> release the slot and send empty response
                    if (input_tokens.empty()) {
                        SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                        slot.print_timings();
                        send_final_response(slot);
                        slot.release();

                        continue;
                    }

                    // TODO: support memory-less logits computation
                    if (slot.task->need_logits() && !llama_get_memory(ctx_tgt)) {
                        send_error(slot, "the current context does not logits computation. skipping", ERROR_TYPE_SERVER);
                        slot.release();
                        continue;
                    }

                    if (!slot.can_split()) {
                        if (slot.task->n_tokens() > n_ubatch) {
                            send_error(slot,
                                       string_format(
                                           "input (%d tokens) is too large to process. increase the physical batch "
                                           "size (current batch size: %d)",
                                           slot.task->n_tokens(), n_ubatch),
                                       ERROR_TYPE_SERVER);
                            slot.release();
                            continue;
                        }

                        if (slot.task->n_tokens() > slot.n_ctx) {
                            send_error(
                                slot,
                                string_format(
                                    "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                    slot.task->n_tokens(), slot.n_ctx),
                                ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                            slot.release();
                            continue;
                        }
                    } else {
                        if (slot.task->n_tokens() >= slot.n_ctx) {
                            send_error(slot,
                                       string_format("request (%d tokens) exceeds the available context size (%d "
                                                     "tokens), try increasing it",
                                                     slot.task->n_tokens(), slot.n_ctx),
                                       ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                            slot.release();
                            continue;
                        }

                        const bool disk_snapshot_restored = try_restore_kv_snapshot(slot, input_tokens);

                        if (slot.task->params.cache_prompt || disk_snapshot_restored) {
                            // reuse any previously computed tokens that are common with the new prompt
                            n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                            // if there is an alora invoked, don't cache after the invocation start
                            if (slot.alora_invocation_start > 0) {
                                SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                n_past = std::min(n_past, slot.alora_invocation_start - 1);
                            }

                            const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                            const bool can_cache_reuse =
                                llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                !slot.prompt.tokens.has_mtmd &&
                                !mctx;

                            if (!can_cache_reuse && n_cache_reuse > 0) {
                                SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                            }

                            // reuse chunks from the cached prompt by shifting their KV cache in the new position
                            if (can_cache_reuse && n_cache_reuse > 0) {
                                GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                size_t head_c = n_past; // cache
                                size_t head_p = n_past; // current prompt

                                SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                while (head_c < slot.prompt.tokens.size() &&
                                       head_p < input_tokens.size()) {

                                    size_t n_match = 0;
                                    while (head_c + n_match < slot.prompt.tokens.size() &&
                                           head_p + n_match < input_tokens.size()       &&
                                           slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                        n_match++;
                                    }

                                    if (n_match >= (size_t) n_cache_reuse) {
                                        SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                        //for (size_t i = head_p; i < head_p + n_match; i++) {
                                        //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                        //}

                                        const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                        common_context_seq_rm (ctx_tgt, slot.id, head_p, head_c);
                                        common_context_seq_add(ctx_tgt, slot.id, head_c, head_c + n_match, kv_shift);

                                        if (ctx_dft) {
                                            if (dft_swa_sink > 0 || !llama_memory_can_shift(llama_get_memory(ctx_dft.get()))) {
                                                // Shifting KV positions across the sink boundary would corrupt fixed sink RoPE positions.
                                                common_context_seq_rm(ctx_dft.get(), slot.id, -1, -1);
                                            } else {
                                                common_context_seq_rm (ctx_dft.get(), slot.id, head_p, head_c);
                                                common_context_seq_add(ctx_dft.get(), slot.id, head_c, head_c + n_match, kv_shift);
                                            }
                                        }

                                        for (size_t i = 0; i < n_match; i++) {
                                            slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                            n_past++;
                                        }

                                        head_c += n_match;
                                        head_p += n_match;
                                    } else {
                                        head_c += 1;
                                    }
                                }

                                SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                            }
                        } else {
                            // if we don't cache the prompt, we have to remove all previous tokens
                            n_past = 0;
                        }

                        llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                        // the largest pos_min required for a checkpoint to be useful
                        const auto n_swa_local = n_swa > n_swa_sink ? (n_swa - n_swa_sink) : n_swa;
                        const auto pos_min_thold = std::max(0, pos_next - n_swa_local - 1);

                        if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                            const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                            if (pos_min == -1) {
                                if (llama_memory_is_evicted(llama_get_memory(ctx_tgt))) {
                                    SLT_WRN(slot, "KV memory is evicted with n_past = %d; resetting slot cache to re-prefill cleanly\n", n_past);
                                    if (slot.spec) {
                                        common_speculative_begin(slot.spec, slot.id, {});
                                    }
                                    slot.prompt.tokens.clear();
                                    slot.prompt.checkpoints.clear();
                                    slot.spec_ckpt.clear();
                                    slot.diag_slot_reset_forced = true;
                                    slot.diag_slot_reset_reason = "kv_evicted_no_snapshot";
                                    n_past   = 0;
                                    pos_next = 0;
                                } else {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d; resetting slot cache to re-prefill cleanly\n",
                                            n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    common_context_seq_rm(ctx_tgt, slot.id, -1, -1);
                                    if (ctx_dft) {
                                        common_context_seq_rm(ctx_dft.get(), slot.id, -1, -1);
                                    }
                                    if (slot.spec) {
                                        common_speculative_begin(slot.spec, slot.id, {});
                                    }
                                    slot.prompt.tokens.clear();
                                    slot.prompt.checkpoints.clear();
                                    slot.spec_ckpt.clear();
                                    slot.diag_slot_reset_forced = true;
                                    slot.diag_slot_reset_reason = "kv_pos_min_missing";
                                    n_past   = 0;
                                    pos_next = 0;
                                }
                            }
                        }

                        if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                            const auto pos_min     = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                            const auto pos_max_tgt = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                            // when the prompt prefix does not match, print the tokens around the mismatch
                            // this is useful for debugging prompt caching
                            if (slots_debug) {
                                const int np0 = std::max<int>(n_past - 4, 0);
                                const int np1 = std::min<int>(n_past + 6, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                std::stringstream ss0;
                                std::stringstream ss1;

                                std::stringstream st0;
                                std::stringstream st1;

                                ss0 << "old: ... ";
                                ss1 << "new: ... ";

                                for (int i = np0; i < np1; i++) {
                                    if (i == n_past) {
                                        ss0 << " | ";
                                        ss1 << " | ";
                                    }

                                    {
                                        const auto token = slot.prompt.tokens[i];
                                        const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                        ss0 << piece;
                                        st0 << std::setw(8) << token;
                                    }

                                    {
                                        const auto token = slot.task->tokens[i];
                                        const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                        ss1 << piece;
                                        st1 << std::setw(8) << token;
                                    }
                                }

                                SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                SLT_WRN(slot, "%s\n", st0.str().c_str());
                                SLT_WRN(slot, "%s\n", st1.str().c_str());
                            }

                            // Exact recurrent/hybrid tail continuation: when the entire cached slot
                            // matches a strict prefix of the incoming prompt (so [TAG_PROMPT_LOGITS]
                            // will NOT decrement n_past) and non-SWA memory sits at pos_min == pos_max
                            // == pos_next - 1 (e.g. after SLOT_RESTORE on a hybrid GDN model), no
                            // rollback is required and the next token can decode directly at pos_next.
                            const bool exact_recr_tail =
                                n_swa == 0 &&
                                n_past > 0 &&
                                !slot.prompt.tokens.empty() &&
                                pos_next == n_past &&
                                n_past == slot.prompt.n_tokens() &&
                                n_past < slot.task->n_tokens() &&
                                pos_min == pos_next - 1 &&
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) == pos_next - 1;

                            const bool need_ckpt_or_reset = server_swa_sink_needs_ckpt_or_reset(
                                pos_min, pos_max_tgt, pos_next, n_swa, n_swa_sink);
                            if (need_ckpt_or_reset && !exact_recr_tail) {
                                // search for a context checkpoint
                                const bool allow_exact_tail = (n_swa == 0 && n_past < slot.task->n_tokens());
                                const auto it = std::find_if(
                                    slot.prompt.checkpoints.rbegin(),
                                    slot.prompt.checkpoints.rend(),
                                    [&, func_name = __func__](const auto & cur) {
                                        // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
                                        LOG_INF("slot %12.*s: id %2d | task %d | Checking checkpoint with [%d, %d] against %d...\n", 12,
                                            func_name, (slot).id, ((slot).task ? (slot).task->id : -1), cur.pos_min, cur.pos_max, pos_min_thold);
                                        return is_checkpoint_usable(cur, pos_next, pos_min_thold, allow_exact_tail);
                                    }
                                );

                                const bool found = it != slot.prompt.checkpoints.rend();
                                if (found && it->try_load_prompt(ctx_tgt, ctx_dft.get(), slot.id)) {
                                    if (ctx_dft && !it->has_dft) {
                                        common_context_seq_rm(ctx_dft.get(), slot.id, -1, -1);
                                    }

                                    pos_next = std::min(pos_next, std::max(it->pos_min + 1, it->pos_max));
                                    n_past   = std::min(slot.prompt.tokens.size_up_to_pos(pos_next), (size_t) it->n_tokens);
                                    SLT_WRN(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", it->pos_min, it->pos_max, it->n_tokens, n_past, (float) it->size() / 1024 / 1024);
                                } else {
                                    if (found) {
                                        // Even a failed load may have changed target or draft state.
                                        // Discard this slot's history but allow new checkpoints on replay.
                                        const bool cacheable = slot.prompt_cacheable;
                                        slot.prompt_clear(/*allow_processing=*/ true);
                                        slot.prompt_cacheable = cacheable;
                                        SLT_WRN(slot, "%s", "failed to restore RAM checkpoint, replaying full prompt\n");
                                    } else {
                                        SLT_WRN(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                                "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                    }
                                    pos_next = 0;
                                    n_past = 0;
                                    slot.diag_slot_reset_forced = true;
                                    slot.diag_slot_reset_reason = found ? "ram_ckpt_failed" : "no_usable_checkpoint";
                                }
                            }
                        }

                        {
                            // erase any checkpoints whose span reaches or exceeds pos_next
                            // (tokens at >= pos_next are removed/replaced, so pos_max == pos_next is stale)
                            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                const auto & cur = *it;
                                if (cur.pos_max >= pos_next) {
                                    SLT_WRN(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                    it = slot.prompt.checkpoints.erase(it);
                                } else {
                                    ++it;
                                }
                            }
                        }
                    }

                    if (n_past == 0) {
                        slot.spec_suspended = false;
                    }

                    // [TAG_PROMPT_LOGITS]
                    if (n_past == slot.task->n_tokens() && n_past > 0) {
                        SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                        n_past--;
                        SLT_WRN(slot, "n_past was set to %d\n", n_past);
                    }

                    slot.n_prompt_tokens_cache = n_past;
                    slot.n_prompt_tokens_processed = 0;
                    if (slots.size() == 1 && llama_unified_window_enabled(ctx_tgt)) {
                        llama_unified_begin_prompt(ctx_tgt);
                    }

                    if (n_past == 0 && slot.diag_slot_reset_reason == "none") {
                        if (had_kv_evicted_prior) {
                            slot.diag_slot_reset_forced = true;
                            slot.diag_slot_reset_reason = "kv_evicted_no_snapshot";
                        } else if (!slot.task->params.cache_prompt && !slot.diag_disk_snapshot_restored) {
                            slot.diag_slot_reset_forced = true;
                            slot.diag_slot_reset_reason = "cache_prompt_false";
                        } else if (had_prior_slot_tokens) {
                            slot.diag_slot_reset_reason = "prefix_mismatch";
                        }
                    }

                    slot.prompt.tokens.keep_first(n_past);

                    n_snapshot_prefix = n_stable_prefix > 0 && n_past <= n_stable_prefix
                        ? n_stable_prefix : slot.task->params.n_before_user;
                    const bool stable_snapshot = n_stable_prefix > 0 && n_snapshot_prefix == n_stable_prefix;

                    // Arm a disk snapshot at the stable prefix or the legacy conversation boundary.
                    slot.kv_snapshot_prefix_pending = false;
                    uint32_t snap_min_tokens = k_llama_kv_snapshot_default_min_tokens;
                    if (auto snap_store = acquire_active_kv_snapshot_store(&snap_min_tokens);
                        snap_store && n_swa == 0 &&
                        slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                        !input_tokens.has_media() && !slot.prompt.tokens.has_media() &&
                        n_snapshot_prefix > 0 &&
                        (stable_snapshot || (uint32_t) n_snapshot_prefix >= snap_min_tokens) &&
                        n_snapshot_prefix < slot.task->n_tokens() &&
                        n_past <= n_snapshot_prefix) {
                        const llama_tokens raw_in = input_tokens.get_text_tokens();
                        if (raw_in.size() == input_tokens.size()) {
                            const auto spec = build_kv_snapshot_spec();
                            const bool require_dft = draft_requires_kv_snapshot((size_t) n_snapshot_prefix);
                            const auto dft_spec = require_dft ? build_kv_snapshot_draft_spec() : llama_kv_snapshot_context_spec{};
                            const std::string pkey = llama_kv_snapshot_store::compute_key(
                                spec, raw_in.data(), (size_t) n_snapshot_prefix);
                            slot.kv_snapshot_prefix_pending =
                                !snap_store->has_snapshot(pkey, spec, require_dft ? &dft_spec : nullptr, require_dft) &&
                                (stable_snapshot ||
                                 !has_recent_kv_snapshot_prefix(*snap_store, spec, require_dft ? &dft_spec : nullptr,
                                                               raw_in, (size_t) n_snapshot_prefix, snap_min_tokens));
                        }
                    }

                    // send initial 0% progress update if needed
                    // this is to signal the client that the request has started processing
                    if (slot.task->params.stream && slot.task->params.return_progress) {
                        send_partial_response(slot, {}, true);
                    }
                }

                if (!slot.can_split()) {
                    // cannot fit the prompt in the current batch - will try next iter
                    if (batch.n_tokens + slot.task->n_tokens() > n_batch) {
                        continue;
                    }
                }

                const int64_t t_current = ggml_time_us();
                slot.t_prompt_processing = (t_current - slot.t_start_process_prompt) / 1e3;
                slot.print_timings_pp();

                // truncate any tokens that are beyond n_past for this slot
                const llama_pos p0 = slot.prompt.tokens.pos_next();

                SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                common_context_seq_rm(ctx_tgt, slot.id, p0, -1);
                if (ctx_dft && !slot.spec_suspended) {
                    const llama_pos dft_max_before = (dft_swa_sink > 0 && p0 > 0)
                        ? llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), slot.id)
                        : -1;
                    common_context_seq_rm(ctx_dft.get(), slot.id, p0, -1);
                    if (dft_swa_sink > 0 && p0 > 0) {
                        const llama_pos dft_max_after = llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), slot.id);
                        const server_dflash_swa_plan active_plan = compute_slot_dflash_swa_plan(slot);
                        if (server_dflash_swa_should_clear_after_seq_rm(
                                dft_swa_sink, p0, dft_max_before, dft_max_after, active_plan)) {
                            // Rollback dropped into an evicted/skipped SWA-sink middle gap
                            // [n_swa_sink, local_min), or an aborted mid-prefill left a gap
                            // not covered by the current prompt's active dflash_swa_skip plan.
                            // Clear draft KV cleanly rather than leaving an inconsistent gap.
                            SLT_WRN(slot, "draft SWA-sink gap at pos %d (dft_pos_max_before = %d, dft_pos_max_after = %d, n_swa_sink = %d, plan_keep_from = %d); clearing draft KV\n",
                                    (int) p0, (int) dft_max_before, (int) dft_max_after, dft_swa_sink, (int) active_plan.keep_from);
                            common_context_seq_rm(ctx_dft.get(), slot.id, -1, -1);
                        }
                    }
                }

                // Best-effort upfront paged-KV reservation for the full prompt so long prefills
                // allocate once instead of triggering O(N^2) per-page resizes on target & draft.
                // Automatically clamped to each cache's max / SWA window; falls back cleanly on OOM.
                if (slot.n_prompt_tokens_processed == 0 && slot.task->n_tokens() > slot.prompt.n_tokens()) {
                    uint64_t reserve_cells = (uint64_t) slot.task->n_tokens();
                    if (params_base.kv_unified) {
                        for (const auto & other : slots) {
                            if (other.id != slot.id) {
                                const int32_t other_needed = std::max<int32_t>(
                                    other.prompt.n_tokens(),
                                    (other.is_processing() && other.task) ? other.task->n_tokens() : 0);
                                reserve_cells += (uint64_t) other_needed;
                            }
                        }
                    }
                    const uint32_t reserve_u32 = (uint32_t) std::min<uint64_t>(reserve_cells, UINT32_MAX);
                    if (!llama_memory_reserve(llama_get_memory(ctx_tgt), reserve_u32)) {
                        SLT_WRN(slot, "paged KV upfront reserve(%u cells) on target failed; falling back to incremental growth\n", reserve_u32);
                    }
                    if (ctx_dft && !slot.spec_suspended &&
                        slot.task->n_tokens() <= (int32_t) llama_n_ctx_seq(ctx_dft.get()) &&
                        !llama_memory_reserve(llama_get_memory(ctx_dft.get()), reserve_u32)) {
                        SLT_WRN(slot, "paged KV upfront reserve(%u cells) on draft failed; falling back to incremental growth\n", reserve_u32);
                    }
                }

                // If using an alora, there may be uncached tokens that come
                // before the invocation sequence. When this happens, the
                // tokens before the invocation sequence need to be
                // processed without the adapter in a separate batch, then
                // the adapter needs to be enabled for the remaining tokens.
                if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                    SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                    const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                    GGML_ASSERT(enabled_loras.size() == 1);
                    alora_scale = slot.lora[enabled_loras[0]].scale;
                    slot.lora[enabled_loras[0]].scale = 0.0f;
                    alora_disabled_id = enabled_loras[0];
                }

                bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                // make checkpoints only for completion tasks
                do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                // make a checkpoint of the parts of the memory that cannot be rolled back.
                // checkpoints are created only if:
                // - the model does not support partial sequence removal
                // - the model uses SWA (and we are not using `swa_full`)
                // - the model supports partial sequence removal but only up to a fixed bound
                do_checkpoint = do_checkpoint && (
                        ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                        ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                        n_swa > 0);

                // With a single checkpoint slot on non-SWA hybrid/recurrent models, defer
                // checkpointing to exact prompt end (try_create_post_prefill_checkpoint) so
                // follow-up turns after <think>-stripping hit 100% of the prompt without
                // paying a redundant mid-prompt copy that prompt-end would immediately evict.
                if (do_checkpoint && n_swa == 0 && params_base.n_ctx_checkpoints == 1 &&
                    slot.task->params.cache_prompt && !slot.task->tokens.has_media() &&
                    !slot.prompt.tokens.has_media()) {
                    do_checkpoint = false;
                }

                const int32_t n_before_user = slot.task->params.n_before_user;
                const bool n_before_user_known = n_before_user > 0;
                const int32_t n_before_gen_think = slot.task->params.n_before_gen_think;
                const bool use_gen_think_ckpt =
                    params_base.n_ctx_checkpoints > 0 &&
                    slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                    slot.task->params.cache_prompt &&
                    n_swa == 0 &&
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                     ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) &&
                    !slot.task->tokens.has_media() &&
                    !slot.prompt.tokens.has_media() &&
                    n_before_gen_think > 0 &&
                    n_before_gen_think < slot.task->n_tokens();

                bool has_mtmd = false;

                // Defensive on-demand reload if encoder weights were released
                // while this slot still has unencoded media chunks remaining.
                if (mctx != nullptr && slot.prompt.n_tokens() < slot.task->n_tokens() &&
                    input_tokens.has_media() && !mtmd_vision_loaded(mctx)) {
                    std::string reload_err;
                    if (!reload_mmproj_weights_worker(reload_err)) {
                        SLT_ERR(slot, "%s\n", reload_err.empty() ? "failed to reload multimodal projector" : reload_err.c_str());
                        send_error(slot, reload_err.empty() ? "failed to reload multimodal projector" : reload_err, ERROR_TYPE_SERVER);
                        slot.release();
                        slot.prompt_clear(false);
                        continue;
                    }
                }

                // [路线 A] 图文混合时把整段拼成一个 embedding 批次，一次 decode。
                // 返回 >0 表示已接管，跳过下面的「逐 chunk 解码」与「逐 token 入批」两个循环。
                if (prefill_media_embd_batch(slot, input_tokens, n_batch, alora_scale > 0.0f) > 0) {
                    has_mtmd = true;
                } else if (!slot.is_processing()) {
                    continue;
                } else {

                // check if we should process the image
                while (slot.is_processing() && slot.prompt.n_tokens() < slot.task->n_tokens() && input_tokens[slot.prompt.n_tokens()] == LLAMA_TOKEN_NULL) {
                    if (mctx == nullptr) {
                        SLT_ERR(slot, "%s\n", "multimodal chunk received without loaded mtmd context");
                        send_error(slot, "multimodal context is not loaded", ERROR_TYPE_INVALID_REQUEST);
                        slot.release();
                        break;
                    }
                    // process the image
                    size_t n_tokens_out = 0;
                    int64_t vision_start = mtmd_get_vision_encode_time_us(mctx);
                    int32_t res = input_tokens.process_chunk(ctx_tgt, mctx, slot.prompt.n_tokens(), slot.prompt.tokens.pos_next(), slot.id, n_tokens_out);
                    slot.t_vision_encode += (mtmd_get_vision_encode_time_us(mctx) - vision_start) / 1e3;
                    if (res != 0) {
                        SLT_ERR(slot, "failed to process image, res = %d\n", res);
                        const bool kv_exceeded = (res == 1 && slot.n_ctx > 0 && slot.task && slot.task->n_tokens() > 0);
                        send_error(slot,
                                   kv_exceeded
                                       ? "Context size has been exceeded while processing media."
                                       : "failed to process image",
                                   kv_exceeded ? ERROR_TYPE_EXCEED_CONTEXT_SIZE : ERROR_TYPE_SERVER);
                        slot.release();
                        // Clear any partially-decoded media KV cells so slot state never desyncs.
                        slot.prompt_clear(false);
                        break;
                    }

                    if (ctx_dft && dft_is_feature_draft) {
                        // DFlash/DSpark drafts consume encoded target hidden states rather than raw
                        // mmproj vision embeddings; skip the duplicate vision encode and reset draft KV
                        // for this sequence so subsequent text chunks inject cleanly.
                        llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), slot.id, -1, -1);
                    } else if (ctx_dft) {
                        // TODO: in the future, figure out how to infuse target embeddings to the images
                        //       for now, we skip this for simplicity
                        //       maybe we simply need to call `common_speculative_process()` on the mtmd batches in the `process_chunk` above?
                        vision_start = mtmd_get_vision_encode_time_us(mctx);
                        res = input_tokens.process_chunk(ctx_dft.get(), mctx, slot.prompt.n_tokens(), slot.prompt.tokens.pos_next(), slot.id, n_tokens_out);
                        slot.t_vision_encode += (mtmd_get_vision_encode_time_us(mctx) - vision_start) / 1e3;
                        if (res != 0) {
                            SLT_WRN(slot, "failed to process multi-modal data on draft context (res = %d); "
                                          "clearing draft KV and continuing with target-only decoding\n", res);
                            llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), slot.id, -1, -1);
                        }
                    }

                    slot.n_prompt_tokens_processed += n_tokens_out;

                    // add the image chunk to cache
                    {
                        const auto & chunk = input_tokens.find_chunk(slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(chunk.get()); // copy
                    }

                    has_mtmd = true;
                }
                if (!slot.is_processing()) {
                    continue;
                }

                // add prompt tokens for processing in the current batch
                const int32_t prompt_batch_end = batch.n_tokens +
                    prefill_batch_limit(slot, n_batch - batch.n_tokens);
                while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.n_tokens < prompt_batch_end) {
                    // get next token to process
                    llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                    if (cur_tok == LLAMA_TOKEN_NULL) {
                        break; // end of text chunk
                    }

                    // if this is an alora request with pre-invocation
                    // tokens that are not cached, we need to stop filling
                    // this batch at those pre-invocation tokens.
                    if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                        SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        break;
                    }

                    // embedding requires all tokens in the batch to be output;
                    // MTP also wants logits at every prompt position so the
                    // streaming hook can mirror t_h_pre_norm into ctx_dft.
                    // DSpine2 has no draft KV cache and only reads h_prev on rows
                    // that already request logits (final prompt token + verify rows),
                    // so intermediate prompt tokens keep logits=false (zero lm_head waste).
                    common_batch_add(batch,
                        cur_tok,
                        slot.prompt.tokens.pos_next(),
                        { slot.id },
                        slot.task->need_embd() || (slot.need_embd() && !dft_is_dspine));
                    slot.prompt.tokens.push_back(cur_tok);

                    slot.n_prompt_tokens_processed++;

                    // Stop at the checkpoint or disk snapshot boundary.
                    if ((do_checkpoint && slot.task->params.cache_prompt && n_before_user_known &&
                         slot.prompt.n_tokens() == n_before_user) ||
                        (slot.kv_snapshot_prefix_pending && slot.prompt.n_tokens() == n_snapshot_prefix)) {
                        break;
                    }

                    // for templates that strip <think> from historical assistant turns (e.g. Qwen3/Qwen3.5),
                    // stop right before the trailing generation thinking tag so a rollback checkpoint sits at
                    // the exact LCP boundary of subsequent <think>-stripped turns.
                    if (use_gen_think_ckpt && slot.prompt.n_tokens() == n_before_gen_think) {
                        break;
                    }

                    // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                    // create checkpoints that many tokens before the end of the prompt:
                    //  - 4 + n_ubatch
                    //  - 4
                    // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                    // For streaming MoE models, splitting a final <= n_ubatch chunk into a separate
                    // tail pass (e.g. 768 + 256) adds an entire redundant 40-layer UFS expert sweep;
                    // multi-chunk prompts still create a checkpoint before their final chunk below.
                    if (do_checkpoint && params_base.moe_experts.empty() &&
                        (!n_before_user_known || n_swa > 0 || !slot.task->params.cache_prompt)) {
                        const int tail = std::max(4, prefill_warm_tail());
                        const int checkpoint_offsets[] = {tail + n_ubatch, tail};

                        bool should_break = false;
                        for (int offset : checkpoint_offsets) {
                            const int n_last = std::min(n_batch, offset);
                            if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                should_break = true;
                                break;
                            }
                        }
                        if (should_break) {
                            break;
                        }
                    }
                }
                } // 路线 A 未接管时的原路径

                // the number of tokens added to the batch for the current slot
                const auto n_tokens_cur = batch.n_tokens - n_tokens_prev;

                const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                // entire prompt has been processed
                if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                    slot.state = SLOT_STATE_DONE_PROMPT;
                    if (should_unload_mmproj_after_encode() &&
                        mtmd_ready.load(std::memory_order_acquire) &&
                        (has_mtmd || slot.task->tokens.has_media())) {
                        mmproj_unload_pending = true;
                    }

                    GGML_ASSERT(batch.n_tokens > 0);

                    // extract the logits only for the last token
                    batch.logits[batch.n_tokens - 1] = true;

                    slot.n_decoded = 0;
                    slot.i_batch   = batch.n_tokens - 1;

                    slot.init_sampler();
                } else {
                    // skip ordinary mid-prompt checkpoints; with a single checkpoint slot on
                    // streaming MoE models, also skip the penultimate near-end checkpoint that
                    // the final prompt chunk would immediately overwrite.
                    if (!n_before_user_known &&
                            (!near_prompt_end || (!params_base.moe_experts.empty() && params_base.n_ctx_checkpoints <= 1))) {
                        do_checkpoint = false;
                    }
                }

                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                // checkpoints are created before the current batch is decoded, so
                // their token position is the batch start rather than the prompt end
                const int32_t n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                const bool is_on_gen_think =
                    use_gen_think_ckpt &&
                    n_tokens_start == n_before_gen_think;

                {
                    const bool is_on_user =
                        n_before_user_known &&
                        n_tokens_start == n_before_user;

                    const bool is_after_user =
                        n_before_user_known &&
                        n_tokens_start > n_before_user;

                    const bool defer_final_to_post_prefill =
                        n_swa == 0 &&
                        slot.task->params.cache_prompt &&
                        !slot.task->tokens.has_media() &&
                        !slot.prompt.tokens.has_media();

                    const bool is_allowed =
                        !n_before_user_known ||
                        is_on_user ||
                        (is_after_user && near_prompt_end && !defer_final_to_post_prefill);

                    if (do_checkpoint && !is_allowed) {
                        do_checkpoint = false;
                    }
                    if (is_on_gen_think) {
                        do_checkpoint = true;
                    }
                }

                // nothing to checkpoint yet
                // TODO: is this check needed?
                if (do_checkpoint && pos_min < 0) {
                    do_checkpoint = false;
                }

                // do not checkpoint after mtmd chunks or during ultra-long / streaming KV offload
                // (serializing multi-hundred-MiB KV/indexer checkpoints risks LMK/OOM at 256K-1M)
                const bool streaming_ultra_long =
                    llama_n_ctx(ctx_tgt) > 131072u ||
                    llama_context_get_pressure_stats(ctx_tgt).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING;
                do_checkpoint = do_checkpoint && !has_mtmd && !streaming_ultra_long;

                // no need to create checkpoints that are too close together (except exact pre-<think> boundary)
                do_checkpoint = do_checkpoint && (slot.prompt.checkpoints.empty() ||
                    (is_on_gen_think
                        ? (n_tokens_start > slot.prompt.checkpoints.back().n_tokens)
                        : (n_tokens_start > slot.prompt.checkpoints.back().n_tokens + params_base.checkpoint_min_step)));
                SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                //       yet processed and therefore it is not part of the checkpoint.
                if (do_checkpoint) {
                    create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                }

                // The prefix has been decoded when it sits exactly at the batch start.
                if (slot.kv_snapshot_prefix_pending && !has_mtmd &&
                    n_tokens_start == n_snapshot_prefix &&
                    pos_min >= 0 && pos_max + 1 == n_snapshot_prefix) {
                    try_save_kv_snapshot_prefix(slot, n_snapshot_prefix);
                }
            }

            if (!slot_batched) {
                slot_batched = &slot;
            }

            if (server_media_embd_batch_should_stop_batching(batch.n_tokens, n_batch, batch_is_embd)) {
                break;
            }
        }
    }

    SRV_DBG("decoding batch, n_tokens = %d\n", batch.n_tokens);

    auto accept_special_token = [&](server_slot & slot, llama_token token) {
        return params_base.special ||
            slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
    };

    if (slot_batched) {
        // apply lora, only need to do it once per batch
        common_set_adapter_lora(ctx_tgt, slot_batched->lora);

        // if the lora is temporarily disabled for an alora, re-enable it
        // for next time
        if (alora_scale > 0.0f) {
            SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
            slot_batched->lora[alora_disabled_id].scale = alora_scale;
        }

        llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
    }

    if (batch.n_tokens == 0) {
        SRV_WRN("%s", "no tokens to decode\n");

        if (++n_empty_consecutive > 3) {
            SRV_ERR("fatal empty batch loop (%d consecutive empty batches) - failing active slots; please provide logs and repro in %s\n",
                    n_empty_consecutive, "https://github.com/ggml-org/llama.cpp/pull/20277");
            for (auto & slot : slots) {
                if (slot.is_processing()) {
                    send_error(slot, "internal server error: empty decode batch loop", ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
            n_empty_consecutive = 0;
            return;
        }
    } else {
        n_empty_consecutive = 0;
    }

    int32_t i_next = 0;

    // process the created batch of tokens
    for (int32_t i = 0; i < batch.n_tokens; i = i_next) {
        const int32_t n_tokens = std::min(n_batch, batch.n_tokens - i);

        // 路线 A：整段 embedding 批次按 embd 送（token 与 embd 二者互斥，见
        // llama-batch.cpp 的 ubatch_add）。helper 已把批次规模限制在 n_batch 以内，
        // 所以这里恒为单切片（i == 0），位置的 section-major 布局无需再切。
        if (batch_is_embd) {
            GGML_ASSERT(i == 0 && n_tokens == batch.n_tokens);
        }
        llama_batch batch_view = {
            n_tokens,
            batch_is_embd ? nullptr     : batch.token + i,
            batch_is_embd ? batch.embd  : nullptr,
            batch.pos      + i,
            batch.n_seq_id + i,
            batch.seq_id   + i,
            batch.logits   + i,
        };

        // Warm at prompt completion, inside the final tail-warm window (when the
        // remaining prompt tail is smaller than min(n_batch, warm_rows)), or just
        // before its checkpoint tail. Mixed sequences skip it.
        bool final_prefill = false;
        const int32_t moe_warm_rows = llama_moe_prefill_warm_rows(ctx_tgt);
        if (moe_warm_rows > 0 && batch_view.n_tokens > 0) {
            for (const auto & slot : slots) {
                const bool done_prompt = slot.state == SLOT_STATE_DONE_PROMPT &&
                    slot.i_batch >= i && slot.i_batch < i + n_tokens;
                const int32_t rem_prompt = (slot.task && slot.task->n_tokens() >= slot.prompt.n_tokens())
                    ? (int32_t) (slot.task->n_tokens() - slot.prompt.n_tokens())
                    : 0;
                const bool at_prompt_frontier = !batch_is_embd &&
                    slot.state == SLOT_STATE_PROCESSING_PROMPT &&
                    slot.task && slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                    batch_view.pos[n_tokens - 1] + 1 == slot.prompt.tokens.pos_next();
                const bool before_checkpoint_tail = at_prompt_frontier &&
                    !slot.prompt.tokens.has_mtmd && params_base.n_ctx_checkpoints > 0 &&
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                     ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS || n_swa > 0) &&
                    rem_prompt == std::min(n_batch, std::max(4, prefill_warm_tail()));
                const bool in_tail_warm_window = at_prompt_frontier &&
                    rem_prompt > 0 && rem_prompt < std::min<int32_t>(n_batch, moe_warm_rows);
                if (!done_prompt && !before_checkpoint_tail && !in_tail_warm_window) continue;
                final_prefill = true;
                for (int32_t row = 0; row < batch_view.n_tokens; ++row) {
                    if (batch_view.n_seq_id[row] != 1 || batch_view.seq_id[row][0] != slot.id) {
                        final_prefill = false;
                        break;
                    }
                }
                break;
            }
        }
        llama_set_moe_prefill_final(ctx_tgt, final_prefill);

        // 100%-lossless DFlash2 all-SWA prompt-prefix skip (with Attention-Sink SWA support):
        // When every draft layer uses standard SWA (window W, sink S, local L = W - S) and
        // swa_full is off, draft KV entries in the evicted middle gap [S, keep_from) are
        // strictly masked (-inf) and evicted before the first draft step. Keep BOTH the sink
        // prefix [0, S) and local tail [keep_from, prompt_end), skip target hc_stream_mean +
        // D2H layer-input extraction and draft KV injection for fully-skipped middle chunks,
        // and filter straddling chunks (including split chunk 0!) to kept rows only.
        server_dflash_swa_plan dflash_swa_plan;
        server_dflash_swa_chunk_action dflash_swa_action = SERVER_DFLASH_SWA_CHUNK_KEEP_ALL;
        if (runtime_cfg.dflash_swa_skip && dft_all_swa > 0 && dft_is_dflash_non_a4 &&
            spec && ctx_dft && !batch_is_embd && tree_verify_slot == nullptr &&
            batch_view.n_tokens > 0 && batch_view.pos != nullptr) {
            const server_slot * swa_slot = nullptr;
            int n_non_idle = 0;
            for (const auto & s : slots) {
                if (s.state != SLOT_STATE_IDLE) {
                    ++n_non_idle;
                    swa_slot = &s;
                }
            }
            if (n_non_idle == 1 && swa_slot != nullptr) {
                bool single_slot_batch = true;
                for (int32_t r = 0; r < batch_view.n_tokens; ++r) {
                    if (batch_view.n_seq_id[r] != 1 || batch_view.seq_id[r][0] != swa_slot->id) {
                        single_slot_batch = false;
                        break;
                    }
                }
                if (single_slot_batch) {
                    dflash_swa_plan = compute_slot_dflash_swa_plan(*swa_slot);
                    dflash_swa_action = server_dflash_swa_classify_chunk(
                        dflash_swa_plan, batch_view.pos, batch_view.n_tokens);
                }
            }
        }
        // 100%-lossless DSpine2 intermediate prefill chunk skip:
        // DSpine2 has zero draft KV cache and only needs the final 3 prompt tokens for
        // GDN boundary activations and the final 1 token for aux_prev / h_prev / qsa_topk.
        // Any intermediate prompt chunk strictly before [prompt_end - 3, prompt_end) with
        // no logits requested skips layer-input / qsa_topk capture and spec process_rows,
        // preserving full HTP prefill fusion and zero D2H traffic.
        bool dspine_prefill_skip_full = false;
        if (dft_is_dspine && spec && ctx_dft && !batch_is_embd && tree_verify_slot == nullptr &&
            batch_view.n_tokens > 0 && batch_view.pos != nullptr) {
            const server_slot * dspine_slot = nullptr;
            int n_non_idle = 0;
            for (const auto & s : slots) {
                if (s.state != SLOT_STATE_IDLE) {
                    ++n_non_idle;
                    dspine_slot = &s;
                }
            }
            if (n_non_idle == 1 && dspine_slot != nullptr &&
                dspine_slot->state == SLOT_STATE_PROCESSING_PROMPT &&
                dspine_slot->task != nullptr &&
                dspine_slot->task->type == SERVER_TASK_TYPE_COMPLETION &&
                !dspine_slot->prompt.tokens.has_mtmd &&
                !dspine_slot->task->tokens.has_mtmd) {
                const llama_pos keep_from = (llama_pos) dspine_slot->task->n_tokens() - 3;
                bool can_skip = (keep_from > 0);
                for (int32_t r = 0; can_skip && r < batch_view.n_tokens; ++r) {
                    if (batch_view.n_seq_id[r] != 1 || batch_view.seq_id[r][0] != dspine_slot->id ||
                        batch_view.pos[r] >= keep_from ||
                        (batch_view.logits != nullptr && batch_view.logits[r] != 0)) {
                        can_skip = false;
                    }
                }
                dspine_prefill_skip_full = can_skip;
            }
        }
        const bool dflash_swa_skip_full    = (dflash_swa_action == SERVER_DFLASH_SWA_CHUNK_SKIP_ALL);
        const bool dflash_swa_skip_partial = (dflash_swa_action == SERVER_DFLASH_SWA_CHUNK_PARTIAL);
        const bool spec_prefill_skip_full  = dflash_swa_skip_full || dspine_prefill_skip_full;
        struct layer_inp_skip_guard {
            llama_context * ctx;
            bool active;
            ~layer_inp_skip_guard() {
                if (active) {
                    llama_set_embeddings_layer_inp_skip(ctx, false);
                }
            }
        } layer_inp_guard{ ctx_tgt, spec_prefill_skip_full };
        if (spec_prefill_skip_full) {
            llama_set_embeddings_layer_inp_skip(ctx_tgt, true);
        }
        const bool greedy_argmax_batch_ok = server_batch_greedy_argmax_eligible(
            runtime_cfg.q4_greedy_argmax && !runtime_cfg.q4_rs_rows_probe &&
                !common_speculative_need_target_logits(spec.get()),
            batch_is_embd,
            batch_view,
            [&](llama_seq_id seq_id) -> bool {
                for (const auto & slot : slots) {
                    if (slot.id == seq_id) {
                        return slot.state != SLOT_STATE_IDLE &&
                               slot.task != nullptr &&
                               slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                               slot.task->params.sampling.n_probs == 0 &&
                               common_sampler_is_greedy_argmax_eligible(slot.smpl.get());
                    }
                }
                return false;
            });
        struct greedy_argmax_guard {
            llama_context * ctx;
            bool active;
            ~greedy_argmax_guard() {
                if (active) {
                    llama_set_greedy_argmax(ctx, false);
                }
            }
        } greedy_guard{ ctx_tgt, greedy_argmax_batch_ok };
        if (greedy_argmax_batch_ok) {
            llama_set_greedy_argmax(ctx_tgt, true);
        }
        const bool profile_target = runtime_cfg.profile_target;
        const bool q4_trace = q4trace::enabled();
        bool q4_recompute = false;
        if (q4_trace) {
            for (auto * slot_ptr : generating) {
                if (slot_ptr->q4_recompute_pending) {
                    q4_recompute = true;
                    slot_ptr->q4_recompute_pending = false;
                }
            }
        }
        const char * q4_phase = generating.empty() ? "prompt" : "decode";
        const int64_t target_start = (profile_target || q4_trace) ? ggml_time_us() : 0;
        bool armed_tree_this_decode = false;
        if (tree_verify_slot != nullptr && i == 0 && n_tokens == batch.n_tokens) {
            armed_tree_this_decode = tree_verify_slot->spec_tree.arm_tree_verify(ctx_tgt);
            if (!armed_tree_this_decode) {
                SRV_ERR("%s", "failed to arm DDTree verify topology before llama_decode\n");
            }
        }
        const int ret = armed_tree_this_decode || tree_verify_slot == nullptr
            ? decode_batch_with_prompt_progress(batch_view, generating.empty())
            : -1;
        if (profile_target) {
            // Diagnostic synchronization makes this inclusive of completed
            // device work. Do not use this run for normal throughput claims.
            llama_synchronize(ctx_tgt);
            SRV_INF("profile-target tokens=%d wall_us=%lld ret=%d\n", batch_view.n_tokens,
                    (long long) (ggml_time_us() - target_start), ret);
        } else if (q4_trace) {
            // Include the completed HTP work in the per-graph wall.  Only
            // the explicitly enabled trace pays for the synchronization.
            llama_synchronize(ctx_tgt);
        }
        if (q4_trace) {
            q4trace::target_graph(q4_phase, (int) batch_view.n_tokens,
                    (int) llama_n_rs_seq(ctx_tgt), q4_recompute, ret,
                    ggml_time_us() - target_start);
        }

        // Qwen4 diagnostic: the RS ring path never goes through
        // common_prompt_checkpoint::update_tgt()/load_tgt(), whose
        // llama_state_seq_*_ext() entry points synchronize the target
        // context.  Add exactly that synchronization after the verify
        // decode returns and before sampling/rollback can read state or
        // reuse buffers.  No rollback decision or snapshot byte changes.
        if (q4diag::should_sync_rs(llama_n_rs_seq(ctx_tgt), q4_rs_sync)) {
            llama_synchronize(ctx_tgt);
        }

        llama_set_moe_prefill_final(ctx_tgt, false);

        metrics.on_decoded(slots);

        if (ret != 0) {
            bool has_spec_verify = (tree_verify_slot != nullptr);
            if (!has_spec_verify) {
                for (const auto & s : slots) {
                    if (s.state == SLOT_STATE_GENERATING && !s.spec_draft.empty()) {
                        has_spec_verify = true;
                        break;
                    }
                }
            }

            {
                std::string err;
                error_type  err_type = ERROR_TYPE_SERVER;

                if (ret == 1) {
                    // Try reclaiming idle slots first before giving up or shrinking n_batch.
                    if (try_clear_idle_slots()) {
                        SRV_WRN("cleared idle slots after KV exhaustion, retrying batch, i = %d, n_batch = %d, ret = %d\n", i, n_batch, ret);
                        continue;
                    }

                    // Non-splittable batches (embedding M-RoPE batch, DDTree verify, or linear
                    // speculative verify) and single-token batches cannot be sub-split without
                    // violating batch invariants or repeating identical failed retries.
                    if (batch_is_embd || has_spec_verify || n_tokens <= 1 || n_batch <= 1) {
                        err      = "Context size has been exceeded.";
                        err_type = ERROR_TYPE_EXCEED_CONTEXT_SIZE;
                    }
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    const auto failure = llama_get_moe_prefill_error(ctx_tgt);
                    if (failure.required_slots > 0) {
                        err_type = ERROR_TYPE_MOE_PREFILL_ALLOCATION;
                        err = string_format("Shared MoE prefill pool could not allocate or map the buffer for "
                                "layer %d, group %d (requested %d expert slots). ",
                                failure.layer, failure.group, failure.required_slots);
                        if (failure.reserve_mib > 0) {
                            err += string_format("Memory safety limit reached: %d MiB available, "
                                    "%d MiB reserved, %d MiB per chunk (rounded up). ",
                                    failure.available_mib, failure.reserve_mib, failure.chunk_mib);
                        }
                        err += "Free memory or shorten the prompt, then retry.";
                    } else if (const auto shortfall = llama_get_unified_window_shortfall(ctx_tgt)) {
                        err_type = ERROR_TYPE_UNAVAILABLE;
                        err = format_unified_window_failure(shortfall);
                    } else {
                        err = format_decode_failure(ret, n_tokens, batch_is_embd, has_spec_verify);
                    }
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s i = %d, n_batch = %d, n_tokens = %d, ret = %d\n", err.c_str(), i, n_batch, n_tokens, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            const error_type slot_err_type =
                                (err_type == ERROR_TYPE_EXCEED_CONTEXT_SIZE && (slot.n_ctx <= 0 || !slot.task || slot.task->n_tokens() <= 0))
                                    ? ERROR_TYPE_SERVER
                                    : err_type;
                            send_error(slot, err, slot_err_type);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear(false);
                        }
                    }

                    break;
                }
            }

            // Strictly shrink below the failing slice size (n_tokens) rather than halving
            // a much larger n_batch and repeating identical failing batches.
            n_batch = std::max<int32_t>(1, n_tokens / 2);

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, i = %d, n_batch = %d, ret = %d\n", i, n_batch, ret);

            continue; // continue loop of n_batch
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        //
        // | spec type   | need re-eval |
        // | ---         | ---          |
        // | draft model | no           | because the draft model does not use embeddings from the target
        // | MTP (std)   | yes          |
        // | MTP Gemma4  | no           | because the KV cache is shared
        // | Eagle3      | yes          |
        // | DFlash      | yes          | https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4405406982
        //
        // note: this logic is now moved in `common_speculative_process()`
        //       keeping the sketch here until for a bit, until the logic is finalized
        //
        //if (ctx_dft) {
        //    // TODO: update as needed for MTP, Eagle3, etc.
        //    const bool need_tgt_embd = false;

        //    if (need_tgt_embd) {
        //        llama_synchronize(ctx_tgt);
        //    }

        //    // the logic here varies depending on the speculative decoding method
        //    //  - some draft contexts require embeddings from the target context, others don't
        //    //  - some draft contexts involve an encoder step to transform the target embeddings to draft embeddings
        //    // TODO: extract this in a function ?
        //    {
        //        // TODO: hook the embeddings from the last target batch here
        //        if (llama_model_has_encoder(model_dft.get())) {
        //            //llama_encode(ctx_dft, ...);

        //            GGML_ABORT("not implemented yet\n");
        //        }

        //        const int ret = llama_decode(ctx_dft.get(), batch_view);

        //        if (ret != 0) {
        //            SRV_ERR("failed to decode draft batch, ret = %d\n", ret);

        //            // TODO: handle error
        //            break;
        //        }
        //    }
        //}
        // When this decode contains speculative verify slot(s) and the speculative
        // implementation supports deferred processing (DFlash / DSpark non-A4 / DSpine), defer
        // common_speculative_process_rows() for each verifying slot until after
        // sample_and_accept_n() so we only encode and inject the accepted prefix rows (never
        // rejected draft rows, and never on checkpoint rollback). In mixed multi-slot batches,
        // any non-speculative rows (e.g. concurrent prefill or non-speculating decode slots)
        // are processed immediately via their exact source row indices.
        auto process_spec_subbatch = [&](const std::vector<int32_t> & src_rows) -> bool {
            if (src_rows.empty()) {
                return true;
            }
            const size_t n_rows = src_rows.size();
            std::vector<llama_token>    sub_tokens(n_rows);
            std::vector<llama_pos>      sub_pos(n_rows);
            std::vector<int32_t>        sub_n_seq_id(n_rows);
            std::vector<llama_seq_id *> sub_seq_id(n_rows);
            std::vector<int8_t>         sub_logits(n_rows);
            for (size_t idx = 0; idx < n_rows; ++idx) {
                const int32_t r = src_rows[idx];
                sub_tokens[idx]   = batch_view.token  ? batch_view.token[r]  : 0;
                sub_pos[idx]      = batch_view.pos    ? batch_view.pos[r]    : 0;
                sub_n_seq_id[idx] = batch_view.n_seq_id[r];
                sub_seq_id[idx]   = batch_view.seq_id[r];
                sub_logits[idx]   = batch_view.logits ? batch_view.logits[r] : 0;
            }
            llama_batch sub_batch = {
                /* .n_tokens = */ (int32_t) n_rows,
                /* .token    = */ batch_view.token  ? sub_tokens.data() : nullptr,
                /* .embd     = */ nullptr,
                /* .pos      = */ batch_view.pos    ? sub_pos.data()    : nullptr,
                /* .n_seq_id = */ sub_n_seq_id.data(),
                /* .seq_id   = */ sub_seq_id.data(),
                /* .logits   = */ batch_view.logits ? sub_logits.data() : nullptr,
            };
            return common_speculative_process_rows(spec.get(), sub_batch, src_rows.data());
        };

        auto spec_row_suspended = [&](int32_t row) {
            // Server token batches carry one slot ID per row.
            return slots[batch_view.seq_id[row][0]].spec_suspended;
        };
        const bool has_suspended_slot = spec && std::any_of(slots.begin(), slots.end(), [](const server_slot & slot) {
            return slot.spec_suspended;
        });

        server_slot * deferred_spec_slot = nullptr;
        std::unordered_map<llama_seq_id, std::vector<int32_t>> deferred_rows_by_seq;
        std::unordered_set<llama_seq_id> deferred_spec_seqs;
        if (tree_verify_slot != nullptr && i == 0 && n_tokens == batch.n_tokens) {
            // Branching tree batches have duplicate positions across siblings; ALWAYS defer
            // common_speculative_process_rows() until after tree verification selects vr.path_nodes.
            deferred_spec_slot = tree_verify_slot;
        } else if (spec && common_speculative_can_defer_process(spec.get()) &&
            !spec_prefill_skip_full && !dflash_swa_skip_partial &&
            i == 0 && n_tokens == batch.n_tokens &&
            batch_view.token != nullptr && batch_view.embd == nullptr) {
            bool all_single_seq = true;
            for (int32_t k = 0; k < batch_view.n_tokens; ++k) {
                if (batch_view.n_seq_id[k] != 1 || batch_view.seq_id[k] == nullptr) {
                    all_single_seq = false;
                    break;
                }
                deferred_rows_by_seq[batch_view.seq_id[k][0]].push_back(k);
            }
            if (all_single_seq) {
                for (auto & s : slots) {
                    if (s.state == SLOT_STATE_GENERATING && s.can_speculate() && !s.spec_draft.empty()) {
                        auto it = deferred_rows_by_seq.find(s.id);
                        if (it != deferred_rows_by_seq.end() &&
                            it->second.size() == s.spec_draft.size() + 1 &&
                            it->second == s.spec_i_batch) {
                            deferred_spec_seqs.insert(s.id);
                        }
                    }
                }
            }
            // Pure single-slot verify fast path: zero sub-batch allocation/copy overhead.
            if (deferred_spec_seqs.size() == 1 && deferred_rows_by_seq.size() == 1) {
                for (auto & s : slots) {
                    if (deferred_spec_seqs.count(s.id)) {
                        deferred_spec_slot = &s;
                        deferred_spec_seqs.clear();
                        break;
                    }
                }
            }
        }

        if (deferred_spec_slot == nullptr && !spec_prefill_skip_full) {
            bool spec_ok = true;
            if (!deferred_spec_seqs.empty()) {
                std::vector<int32_t> non_spec_rows;
                non_spec_rows.reserve((size_t) batch_view.n_tokens);
                for (int32_t k = 0; k < batch_view.n_tokens; ++k) {
                    const llama_seq_id sid = batch_view.seq_id[k][0];
                    if (deferred_spec_seqs.count(sid) == 0 && !spec_row_suspended(k)) {
                        non_spec_rows.push_back(k);
                    }
                }
                if (!non_spec_rows.empty()) {
                    spec_ok = process_spec_subbatch(non_spec_rows);
                }
            } else if (dflash_swa_skip_partial || (has_suspended_slot && !batch_is_embd)) {
                std::vector<int32_t> src_rows;
                if (dflash_swa_skip_partial) {
                    server_dflash_swa_filter_rows(dflash_swa_plan, batch_view.pos, batch_view.n_tokens, src_rows);
                    src_rows.erase(std::remove_if(src_rows.begin(), src_rows.end(), spec_row_suspended), src_rows.end());
                } else {
                    for (int32_t k = 0; k < batch_view.n_tokens; ++k) {
                        if (!spec_row_suspended(k)) {
                            src_rows.push_back(k);
                        }
                    }
                }
                spec_ok = process_spec_subbatch(src_rows);
            } else {
                spec_ok = common_speculative_process(spec.get(), batch_view);
            }
            if (!spec_ok) {
                SRV_ERR("%s", "failed to process speculative batch; aborting active slots\n");

                for (auto & slot : slots) {
                    if (slot.is_processing()) {
                        send_error(slot, "failed to process speculative draft batch", ERROR_TYPE_SERVER);
                        slot.release();
                        slot.prompt_clear(false);
                    }
                }

                break;
            }
        }

        // move the head of the batch forward with the number of tokens we just processed
        i_next = i + n_tokens;

        // on successful decode, restore the original batch size
        n_batch = llama_n_batch(ctx_tgt);

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_INF(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        for (auto & slot : slots) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (slot.i_batch < (int) i || slot.i_batch >= (int) (i + n_tokens)) {
                continue; // continue loop of slots
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch_view);
                    slot.release();
                    slot.i_batch = -1;
                    continue; // continue loop of slots
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch_view);
                    slot.release();
                    slot.i_batch = -1;
                    continue; // continue loop of slots
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                continue; // continue loop of slots
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                continue; // sample using speculative decoding
            }

            const int tok_idx = slot.i_batch - i;

            llama_token id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_current = ggml_time_us();

            slot.n_decoded += 1;

            if (slot.n_decoded == 1) {
                slot.t_start_generation = t_current;
                slot.t_prompt_processing = (slot.t_start_generation - slot.t_start_process_prompt) / 1e3;
                slot.diag_ttft_ms = slot.t_prompt_processing;
                metrics.on_prompt_eval(slot);
            }

            slot.t_token_generation = std::max<int64_t>(1, t_current - slot.t_start_generation) / 1e3;

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            const bool should_save_kv_snapshot = (slot.n_decoded == 1);
            if (should_save_kv_snapshot) {
                try_create_post_prefill_checkpoint(slot);
                try_save_kv_snapshot_after_prefill(slot);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                metrics.on_prediction(slot);
                slot.release();

                continue;
            }

            slot.print_timings_tg();
        }

        // Only verify slots actually batched in this iteration.
        for (auto * slot_ptr : generating) {
            auto & slot = *slot_ptr;
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() || slot.spec_draft.empty()) {
                continue;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            const bool was_tree_verify = slot.spec_tree_armed;
            if (was_tree_verify) {
                slot.spec_tree_armed = false;
                GGML_ASSERT(slot.spec_i_batch.size() == (size_t) slot.spec_tree.size());

                const auto vr = slot.spec_tree.verify_sampler([&](int32_t node_idx) -> llama_token {
                    const llama_token id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, slot.spec_i_batch[(size_t) node_idx]);
                    common_sampler_accept(slot.smpl.get(), id, true);
                    return id;
                });
                slot.spec_i_batch.clear();

                if (runtime_cfg.spec_probe) {
                    fprintf(stderr, "[spec] draft=%zu acc=%d\n", n_draft, vr.n_accepted);
                }

                if (trace > 0) {
                    SLT_INF(slot, "DDTree accepted %2d/%2zu draft nodes (leaves=%d, kv_moves=%zu)\n",
                            vr.n_accepted, n_draft, slot.spec_tree.n_leaves(), vr.kv_moves.size());
                }

                if (!slot.spec_tree.commit_tree_single_seq(
                        llama_get_memory(slot.ctx_tgt), slot.id, slot.spec_tree_anchor_pos, vr)) {
                    SRV_ERR("%s", "failed to commit DDTree winning path; aborting slot\n");
                    send_error(slot, "failed to commit speculative tree state", ERROR_TYPE_SERVER);
                    slot.release();
                    slot.prompt_clear(false);
                    continue;
                }

                if (vr.win_node + 1 < slot.spec_tree.size()) {
                    // Only demote missed experts strictly beyond the winning node index so
                    // experts used by a winning non-primary branch are never demoted.
                    llama_moe_spec_feedback(slot.ctx_tgt, vr.win_node);
                }

                // Gather winning-path target hidden states via vr.path_nodes and inject contiguous
                // accepted rows [anchor_pos .. anchor_pos + vr.n_accepted] into ctx_dft.
                if (spec) {
                    const int32_t path_len = (int32_t) vr.path_nodes.size();
                    GGML_ASSERT(path_len >= 1 && path_len <= 8);
                    llama_token  acc_tokens[8];
                    llama_pos    acc_pos[8];
                    int32_t      acc_n_seq[8];
                    llama_seq_id acc_seq_storage[8];
                    llama_seq_id * acc_seq_ptrs[8];
                    int8_t       acc_logits[8];
                    for (int32_t k = 0; k < path_len; ++k) {
                        const int32_t nid = vr.path_nodes[(size_t) k];
                        acc_tokens[k]      = slot.spec_tree.nodes[(size_t) nid].token;
                        acc_pos[k]         = slot.spec_tree_anchor_pos + k;
                        acc_n_seq[k]       = 1;
                        acc_seq_storage[k] = slot.id;
                        acc_seq_ptrs[k]    = &acc_seq_storage[k];
                        // Every verified tree node ran with logits = 1 in update_batch(),
                        // so target embeddings exist for every accepted node (matches chain_verify).
                        acc_logits[k]      = 1;
                    }
                    llama_batch batch_acc = {
                        /* .n_tokens = */ path_len,
                        /* .token    = */ acc_tokens,
                        /* .embd     = */ nullptr,
                        /* .pos      = */ acc_pos,
                        /* .n_seq_id = */ acc_n_seq,
                        /* .seq_id   = */ acc_seq_ptrs,
                        /* .logits   = */ acc_logits,
                    };
                    if (!common_speculative_process_rows(spec.get(), batch_acc, vr.path_nodes.data())) {
                        SRV_ERR("%s", "failed to process gathered DDTree winning-path batch; aborting slot\n");
                        send_error(slot, "failed to process speculative tree batch", ERROR_TYPE_SERVER);
                        slot.release();
                        slot.prompt_clear(false);
                        continue;
                    }
                }

                if (!vr.kv_moves.empty()) {
                    common_speculative_ddtree_record_branch_win(spec.get());
                }

                common_speculative_set_verified(spec.get(), slot.id, (uint16_t) n_draft);
                common_speculative_accept(spec.get(), slot.id, (uint16_t) vr.n_accepted);

                // Commit winning path tokens to slot.prompt.tokens (which did not push the tree nodes).
                slot.prompt.tokens.push_back(slot.spec_tree.nodes[0].token);
                slot.prompt.tokens.insert(vr.accepted_tokens);

                llama_tokens accepted = vr.accepted_tokens;
                accepted.push_back(vr.bonus_token);
                slot.spec_draft = std::move(accepted);
                slot.spec_tree.clear();
                slot.spec_tree_anchor_pos = -1;
            } else {
                // verify and try to accept the draft (linear chain path)
                // Only clone sampler state when a checkpoint rollback can actually occur
                // (since n_rollback <= n_draft, n_draft <= llama_n_rs_seq guarantees RS rollback
                // without ever needing to restore sampler state).
                const bool may_use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    q4diag::env_force_ckpt() ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
                    n_draft > llama_n_rs_seq(ctx_tgt));
                common_sampler_ptr smpl_save(may_use_ckpt_tgt ? common_sampler_clone(slot.smpl.get()) : nullptr);

                GGML_ASSERT(slot.spec_i_batch.size() == n_draft + 1);
                auto accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, slot.spec_i_batch, slot.spec_draft);
                if (runtime_cfg.q4_rs_rows_probe) {
                    const auto * vocab = llama_model_get_vocab(llama_get_model(slot.ctx_tgt));
                    const int32_t vocab_size = llama_vocab_n_tokens(vocab);
                    const llama_pos start = slot.prompt.tokens.pos_next() - (llama_pos) n_draft - 1;
                    for (size_t i = 0; i <= n_draft; ++i) {
                        const llama_pos pos = start + (llama_pos) i;
                        if (!(pos >= 271 && pos <= 768) || vocab_size < 2) {
                            continue;
                        }
                        const float * logits = llama_get_logits_ith(slot.ctx_tgt, slot.spec_i_batch[i]);
                        if (!logits) {
                            continue;
                        }
                        llama_token best = logits[0] >= logits[1] ? 0 : 1;
                        llama_token second = 1 - best;
                        for (llama_token token = 2; token < vocab_size; ++token) {
                            if (logits[token] > logits[best]) {
                                second = best;
                                best = token;
                            } else if (logits[token] > logits[second]) {
                                second = token;
                            }
                        }
                        const llama_token proposal = i < n_draft ? slot.spec_draft[i] : -1;
                        const llama_token sampled = i < accepted.size() ? accepted[i] : -1;
                        const float proposal_gap = proposal >= 0 && proposal < vocab_size
                            ? logits[best] - logits[proposal] : -1.0f;
                        const llama_token input = slot.prompt.tokens[slot.prompt.n_tokens() - n_draft - 1 + i];
                        SLT_INF(slot, "Q4RSLOGIT start=%d pos=%d row=%zu input=%d proposal=%d sampled=%d "
                                "best=%d second=%d best_logit=%.9g margin=%.9g proposal_gap=%.9g\n",
                                start, pos, i, input, proposal, sampled, best, second, logits[best],
                                logits[best] - logits[second], proposal_gap);
                    }
                }
                slot.spec_i_batch.clear();

                GGML_ASSERT(accepted.size() >= 1);

                if (runtime_cfg.spec_probe) {
                    fprintf(stderr, "[spec] draft=%zu acc=%zu\n", n_draft, accepted.size() - 1);
                }

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    q4diag::env_force_ckpt() ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
                    (n_rollback > llama_n_rs_seq(ctx_tgt) || n_draft > llama_n_rs_seq(ctx_tgt)));

                if (runtime_cfg.q4_rs_rows_probe) {
                    SLT_INF(slot, "Q4RSROLL end=%d drafts=%zu rollback=%u depth=%u path=%s\n",
                            slot.prompt.tokens.pos_next(), n_draft, n_rollback, llama_n_rs_seq(ctx_tgt),
                            n_rollback == 0 ? "none" : use_ckpt_tgt ? "checkpoint" : "rs");
                }

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        const size_t matched = accepted.size() - 1;
                        slot.spec_replay_draft_prefix = std::min(
                                slot.spec_replay_draft_prefix.value_or(matched), matched);
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        {
                            ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);

                            common_context_seq_rm(slot.ctx_tgt, slot.id, ckpt.pos_max + 1, -1);

                            if (q4trace::enabled()) {
                                slot.q4_recompute_pending = true;
                            }
                        }

                        if (slot.ctx_dft) {
                            ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);

                            common_context_seq_rm(slot.ctx_dft, slot.id, ckpt.pos_max + 1, -1);
                        }

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        GGML_ASSERT(smpl_save != nullptr);
                        slot.smpl = std::move(smpl_save);

                        continue;
                    }
                }

                // Match the checkpoint cadence by decoding only the target-sampled
                // replacement after an RS rollback, without re-evaluating its prefix.
                if (n_rollback > 0 && ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
                    slot.spec_decode_replacement = runtime_cfg.q4_rs_replacement_step;
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                // Notify MoE expert cache of rejected speculative rows so newly-missed
                // experts pulled in solely by rejected tokens are demoted before hot experts.
                if (n_rollback > 0) {
                    llama_moe_spec_feedback(slot.ctx_tgt, (int32_t) (accepted.size() - 1));
                }

                // Deferred DFlash/DSpark/DSpine process(): encode & inject only the accepted prefix
                // rows [0 .. accepted.size() - 1] (never rejected rows, never on checkpoint rollback).
                if (deferred_spec_slot == &slot) {
                    llama_batch batch_acc = batch_view;
                    batch_acc.n_tokens    = (int32_t) accepted.size();
                    if (!common_speculative_process(spec.get(), batch_acc)) {
                        SRV_ERR("%s", "failed to process deferred speculative accepted batch; aborting slot\n");
                        send_error(slot, "failed to process speculative draft batch", ERROR_TYPE_SERVER);
                        slot.release();
                        slot.prompt_clear(false);
                        continue;
                    }
                } else if (deferred_spec_seqs.count(slot.id)) {
                    const auto & slot_rows = deferred_rows_by_seq[slot.id];
                    const size_t n_acc = std::min(accepted.size(), slot_rows.size());
                    if (n_acc > 0) {
                        std::vector<int32_t> acc_src_rows(slot_rows.begin(), slot_rows.begin() + (ptrdiff_t) n_acc);
                        if (!process_spec_subbatch(acc_src_rows)) {
                            SRV_ERR("%s", "failed to process multi-slot deferred speculative accepted batch; aborting slot\n");
                            send_error(slot, "failed to process speculative draft batch", ERROR_TYPE_SERVER);
                            slot.release();
                            slot.prompt_clear(false);
                            continue;
                        }
                    }
                }

                common_speculative_set_verified(spec.get(), slot.id, (uint16_t) n_draft);
                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);

                slot.spec_draft = std::move(accepted);
            }

            const int64_t t_current = ggml_time_us();

            const auto ids = std::move(slot.spec_draft);

            slot.t_token_generation = std::max<int64_t>(1, t_current - slot.t_start_generation) / 1e3;

            // A checkpoint replay contains a target-sampled ID after the original draft prefix.
            const size_t matched = ids.size() - 1;
            slot.n_draft_accepted += std::min(slot.spec_replay_draft_prefix.value_or(matched), matched);
            slot.spec_replay_draft_prefix.reset();

            if (!was_tree_verify) {
                // add accepted tokens to the prompt (tree verify already committed exact winning path)
                slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
                slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});
            }

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            if (!was_tree_verify) {
                common_context_seq_rm(slot.ctx_tgt, slot.id, slot.prompt.tokens.pos_next(), -1);
            }
            if (slot.ctx_dft) {
                common_context_seq_rm(slot.ctx_dft, slot.id, slot.prompt.tokens.pos_next(), -1);
            }

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // TODO: set result.probs

                slot.n_decoded += 1;
                slot.n_spec_pending = (int32_t) (ids.size() - 1 - i);

                if (!process_token(result, slot)) {
                    slot.n_spec_pending = 0;
                    slot.print_timings();
                    send_final_response(slot);
                    metrics.on_prediction(slot);
                    slot.release();

                    break;
                }
            }
            slot.n_spec_pending = 0;

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) ids.size() - 1, (int) n_draft, slot.prompt.n_tokens());
        }
    }

    // Inter-chunk thermal pacing for long-context prefill (e.g. 128K-1M on mobile).
    // Zero overhead on short prompts (< min_prompt_tokens), cool thermals (< SEVERE), or decode.
    {
        bool    has_active       = false;
        bool    has_generating   = false;
        int32_t max_prefill_toks = 0;
        for (const auto & slot : slots) {
            if (slot.state != SLOT_STATE_IDLE) {
                has_active = true;
            }
            if (slot.state == SLOT_STATE_GENERATING) {
                has_generating = true;
            } else if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                max_prefill_toks = std::max(max_prefill_toks, slot.n_prompt_tokens_processed);
            }
        }
        if (!has_active) {
            thermal_guard.reset_streak();
        } else if (!has_generating && max_prefill_toks > 0) {
            const auto pace = thermal_guard.maybe_pace(
                    max_prefill_toks,
                    [this](int64_t slice_ms) { return queue_tasks.wait_interruptible(slice_ms); },
                    [this]() {
                        if (ctx_tgt) {
                            llama_synchronize(ctx_tgt);
                        }
                    });
            if (pace.first_poll) {
                SRV_INF("[thermal-guard] active probe=%s status=%d min_tokens=%d\n",
                        pace.probe_ok ? "AThermal" : "unavailable",
                        pace.status, thermal_guard.config().min_prompt_tokens);
            }
            if (pace.paused) {
                SRV_WRN("[thermal-guard] status=%d streak=%d prompt_tokens=%d paused=%" PRId64 "ms%s\n",
                        pace.status, pace.severe_streak, max_prefill_toks, pace.paused_ms,
                        pace.interrupted ? " (interrupted)" : "");
            }
        }
    }

    try_unload_mmproj_after_encode(/*allow_generating_slots=*/true);

    SRV_DBG("%s", "run slots completed\n");
}
