#include "server-context-impl.h"
#include "server-media-embd-batch.h"
#include "server-prompt-progress.h"
#include "src/llama-decode-progress.h"
#include "q4-trace.h"

#include "log.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <exception>
#include <memory>
#include <utility>

void server_slot::reset_request_diagnostics(bool preserve_idle_signals) {
    if (!preserve_idle_signals) {
        diag_loaded_from_ram_prompt_cache = false;
        diag_kv_evicted_before_start      = false;
    }
    diag_disk_snapshot_restored  = false;
    diag_context_shifted         = false;
    diag_slot_reset_forced       = false;
    diag_slot_reset_reason       = "none";
    diag_snapshot_restore_ms     = 0.0;
    diag_snapshot_save_ms        = 0.0;
    diag_kv_snap_restore_status  = "not_attempted";
    diag_kv_snap_restored_tokens = 0;
    diag_kv_snap_save_status     = "not_attempted";
    diag_kv_snap_saved_tokens    = 0;
    diag_kv_snap_invalidation    = "none";
    diag_ttft_ms                 = 0.0;
}

void server_slot::prompt_save(server_prompt_cache & prompt_cache) const {
    if (!prompt_cacheable) {
        return;
    }
    GGML_ASSERT(prompt.data.size() == 0);

    const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
    const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

    const size_t cur_size = cur_size_tgt + cur_size_dft;

    SRV_WRN(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
            (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

    prompt_cache.save(prompt, ctx_tgt, ctx_dft, id, cur_size_tgt, cur_size_dft);
}

bool server_slot::prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens) {
    const auto result = prompt_cache.load(prompt, tokens, ctx_tgt, ctx_dft, id);
    diag_loaded_from_ram_prompt_cache = result == server_prompt_cache::load_result::restored;
    if (result == server_prompt_cache::load_result::failed) {
        SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        return false;
    }
    if (diag_loaded_from_ram_prompt_cache) {
        if (spec) {
            common_speculative_begin(spec, id, {});
        }
        spec_ckpt.clear();
        prompt_cacheable           = true;
        kv_snapshot_prefix_pending = false;
    }
    return true;
}

void server_slot::prompt_clear(bool allow_processing) {
    if (!allow_processing) {
        GGML_ASSERT(!is_processing());
    }

    SLT_INF(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

    common_context_seq_rm(ctx_tgt, id, -1, -1);
    if (ctx_dft) {
        common_context_seq_rm(ctx_dft, id, -1, -1);
    }
    if (spec) {
        common_speculative_begin(spec, id, {});
    }

    spec_suspended = false;
    prompt.tokens.clear();
    prompt.checkpoints.clear();
    spec_ckpt.clear();
    prompt_cacheable                  = false;
    kv_snapshot_prefix_pending        = false;
    diag_loaded_from_ram_prompt_cache = false;
}

void server_slot::reset() {
    SLT_DBG(*this, "%s", "\n");

    n_prompt_tokens_cache = 0;
    n_spec_pending = 0;
    kv_snapshot_prefix_pending = false;
    skip_ram_checkpoints = false;
    t_vision_encode = 0.0;
    reset_request_diagnostics(/*preserve_idle_signals=*/ false);

    last_nl_pos    = 0;
    generated_text = "";
    has_new_line   = false;
    truncated      = false;
    stop           = STOP_TYPE_NONE;
    stopping_word  = "";
    n_sent_text    = 0;
    n_sent_first   = false;

    if (can_speculate()) {
        spec_draft.clear();
        spec_tree.clear();
        spec_tree_armed = false;
        spec_tree_anchor_pos = -1;
        spec_replay_draft_prefix.reset();
        spec_decode_replacement = false;
        spec_i_batch.clear();
        spec_ckpt.clear();
    }
    generated_tokens.clear();
    generated_token_probs.clear();
    json_schema = json();

    // clear speculative decoding stats
    n_draft_total = 0;
    n_draft_accepted = 0;
    q4_recompute_pending = false;
    i_batch = -1;

    task_prev = std::move(task);
    task.reset();

    llama_set_sampler(ctx_tgt, id, nullptr);

    // clear alora start
    alora_invocation_start = -1;
}

void server_slot::init_sampler() const {
    common_sampler_reset(smpl.get());

    if (!task->need_sampling()) {
        return;
    }

    const int64_t t_start = ggml_time_us();

    int n_text = 0;

    // Only penalties and the recent-token buffer need prompt history after
    // reset. Keep full replay for DRY or a context-sized (-1) penalty window;
    // the server normally resolves -1 to n_ctx before this point.
    const auto & sampling = task->params.sampling;
    size_t first = 0;
    if (sampling.dry_multiplier == 0.0f && sampling.penalty_last_n >= 0) {
        int remaining = std::max({32, sampling.n_prev, sampling.penalty_last_n});
        first = prompt.tokens.size();
        while (first > 0 && remaining > 0) {
            if (prompt.tokens[--first] != LLAMA_TOKEN_NULL) {
                --remaining;
            }
        }
    }

    for (size_t i = first; i < prompt.tokens.size(); i++) {
        const llama_token id = prompt.tokens[i];

        if (id != LLAMA_TOKEN_NULL) {
            common_sampler_accept(smpl.get(), id, false);
            n_text++;
        }
    }

    SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
            (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
}

bool server_slot::need_embd() const {
    GGML_ASSERT(task);
    return task->need_embd() || (spec && common_speculative_need_embd(spec));
}

bool server_slot::need_embd_pre_norm() const {
    GGML_ASSERT(task);
    return spec && common_speculative_need_embd_pre_norm(spec);
}

// if the context does not have a memory module then all embeddings have to be computed within a single ubatch
// also we cannot split if the pooling would require any past tokens
// (MTP supports splitting — uses task->need_embd() not need_embd())
bool server_slot::can_split() const {
    GGML_ASSERT(task);

    return
        !task->need_embd() ||
        (llama_get_memory(ctx_tgt) && llama_pooling_type(ctx_tgt) == LLAMA_POOLING_TYPE_LAST);
}

bool server_slot::can_batch_with(server_slot & other_slot) const {
    GGML_ASSERT(task);

    return task->type == other_slot.task->type && are_lora_equal(lora, other_slot.lora);
}

bool server_slot::has_budget(const common_params & global_params) {
    GGML_ASSERT(task);

    if (task->params.n_predict == -1 && global_params.n_predict == -1) {
        return true; // limitless
    }

    n_remaining = -1;

    if (task->params.n_predict != -1) {
        n_remaining = task->params.n_predict - n_decoded;
    } else if (global_params.n_predict != -1) {
        n_remaining = global_params.n_predict - n_decoded;
    }

    return n_remaining > 0; // no budget
}

void server_slot::add_token(const completion_token_output & token) {
    if (!is_processing()) {
        SLT_WRN(*this, "%s", "slot is not processing\n");
        return;
    }

    generated_token_probs.push_back(token);
}

int server_slot::get_n_draft_max() const {
    GGML_ASSERT(task);

    if (!can_speculate()) {
        return 0;
    }

    // determine the max draft that fits the current slot state
    // note: slot.prompt is not yet expanded with the `id` token sampled above
    //       also, need to leave space for 1 extra token to allow context shifts
    int n_draft_max = n_ctx - prompt.n_tokens() - 2;

    if (n_remaining > 0) {
        n_draft_max = std::min(n_draft_max, n_remaining - 1);
    }

    SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

    return n_draft_max;
}

void server_slot::update_batch(llama_batch & batch) {
    if (spec_tree_armed) {
        GGML_ASSERT(spec_i_batch.empty());
        GGML_ASSERT(spec_tree.size() >= 2 && spec_tree.size() <= 8);
        GGML_ASSERT(batch.n_tokens == 0);

        spec_tree_anchor_pos = prompt.tokens.pos_next();
        for (int32_t u = 0; u < spec_tree.size(); ++u) {
            const auto & node = spec_tree.nodes[(size_t) u];
            spec_i_batch.push_back(batch.n_tokens);
            common_batch_add(batch, node.token, spec_tree_anchor_pos + node.depth, { this->id }, true);
        }

        SLT_DBG(*this, "generate_draft (DDTree): id=%d, #nodes=%d, #leaves=%d, anchor_pos=%d\n",
                sampled, spec_tree.size(), spec_tree.n_leaves(), spec_tree_anchor_pos);
        // Winning path tokens [root, acc_1, ..., acc_d] are pushed into prompt.tokens after tree verify.
        return;
    }

    if (spec_draft.empty()) {
        // no speculative decoding
        i_batch = batch.n_tokens;

        common_batch_add(batch, sampled, prompt.tokens.pos_next(), { this->id }, true);

        SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                sampled, n_ctx, prompt.n_tokens(), truncated);
    } else {
        SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

        GGML_ASSERT(spec_i_batch.empty());

        spec_i_batch.push_back(batch.n_tokens);
        for (size_t i = 0; i < spec_draft.size(); i++) {
            spec_i_batch.push_back(batch.n_tokens + i + 1);
        }

        auto pos0 = prompt.tokens.pos_next();

        common_batch_add(batch, sampled, pos0++, { this->id }, true);
        for (auto token : spec_draft) {
            common_batch_add(batch, token, pos0++, { this->id }, true);
        }
    }

    prompt.tokens.push_back(sampled);
    prompt.tokens.insert(spec_draft);
}

void server_slot::release() {
    if (is_processing()) {
        GGML_ASSERT(task);

        SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

        t_last_used        =  ggml_time_us();
        t_token_generation = (ggml_time_us() - t_start_generation) / 1e3;

        state = SLOT_STATE_IDLE;

        // Child slots share their parent's prefix. A reusable slot must first
        // commit any deferred accepted rows so the target and draft match.
        // A target-only snapshot can serve this request, but the next request
        // needs an aligned pair or a new prefill from position zero.
        if (task->is_child() || spec_suspended || !common_speculative_finish(spec, id)) {
            prompt_clear(false);
        }

        reset();

        callback_on_release(id);
    }
}

result_timings server_slot::get_timings() const {
    result_timings timings;
    timings.cache_n = n_prompt_tokens_cache;

    timings.prompt_n            = n_prompt_tokens_processed;
    timings.prompt_ms           = t_prompt_processing;
    timings.prompt_restore_ms   = diag_snapshot_restore_ms;
    timings.vision_encode_ms    = t_vision_encode;
    timings.prompt_per_token_ms = t_prompt_processing / n_prompt_tokens_processed;
    timings.prompt_per_second   = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

    timings.predicted_n            = n_decoded;
    timings.predicted_ms           = t_token_generation;
    timings.predicted_per_token_ms = t_token_generation / n_decoded;
    timings.predicted_per_second   = 1e3 / t_token_generation * n_decoded;

    // Add speculative metrics
    if (n_draft_total > 0) {
        timings.draft_n          = n_draft_total;
        timings.draft_n_accepted = n_draft_accepted;
    }

    return timings;
}

size_t server_slot::find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
    GGML_ASSERT(task);

    size_t stop_pos = std::string::npos;

    for (const std::string & word : task->params.antiprompt) {
        size_t pos;

        if (is_full_stop) {
            const size_t tmp      = word.size() + last_token_size;
            const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

            pos = text.find(word, from_pos);
        } else {
            // otherwise, partial stop
            pos = string_find_partial_stop(text, word);
        }

        if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
            if (is_full_stop) {
                stop           = STOP_TYPE_WORD;
                stopping_word  = word;
                has_next_token = false;
            }
            stop_pos = pos;
        }
    }

    return stop_pos;
}

void server_slot::print_timings_tg() {
    if (n_decoded < 100) {
        return;
    }

    const int64_t t_now = ggml_time_us();

    if (t_now - t_print_last < 3*1000*1000) {
        return;
    }

    t_print_last = t_now;

    const double n_gen_second = 1e3 / t_token_generation * n_decoded;

    SLT_INF(*this, "n_decoded = %6d, tg = %6.2f t/s\n", n_decoded, n_gen_second);
}

void server_slot::print_timings_pp() const {
    const double n_prompt_second = 1e3 / t_prompt_processing * n_prompt_tokens_processed;
    const double f_progress = (float) prompt.n_tokens() / task->n_tokens();

    if (t_prompt_processing < 3000.0) {
        return;
    }

    SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
            n_prompt_tokens_processed, f_progress, t_prompt_processing / 1e3, n_prompt_second);
}

void server_slot::print_timings() const {
    const double t_prompt        =       t_prompt_processing / n_prompt_tokens_processed;
    const double n_prompt_second = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

    const double t_gen        =       t_token_generation / n_decoded;
    const double n_gen_second = 1e3 / t_token_generation * n_decoded;

    SLT_INF(*this,
            "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            t_prompt_processing, n_prompt_tokens_processed, t_prompt, n_prompt_second);

    SLT_INF(*this,
            "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            t_token_generation, n_decoded, t_gen, n_gen_second);

    SLT_INF(*this,
            "      total time = %10.2f ms / %5d tokens\n",
            t_prompt_processing + t_token_generation, n_prompt_tokens_processed + n_decoded);

    SLT_INF(*this,
            "   graphs reused = %10d\n",
            llama_perf_context(ctx_tgt).n_reused);

    if (n_draft_total > 0) {
        const float draft_ratio = (float) n_draft_accepted / n_draft_total;
        SLT_INF(*this,
                "draft acceptance = %0.5f (%5d accepted / %5d generated)\n",
                draft_ratio, n_draft_accepted, n_draft_total);
    }

    common_speculative_print_stats(spec);
}

json server_slot::to_json(bool only_metrics) const {
    json res;

    res = {
        {"id",            id},
        {"n_ctx",         n_ctx},
        {"speculative",   can_speculate()},
        {"is_processing", is_processing()},
    };

    const auto & ptask = task ? task : task_prev;

    if (ptask) {
        res["id_task"] = ptask->id;
        res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
        res["n_prompt_tokens_processed"] = n_prompt_tokens_processed;
        res["n_prompt_tokens_cache"]     = n_prompt_tokens_cache;
        res["params"] = ptask->params.to_json(only_metrics);
        res["next_token"] = {
            {
                {"has_next_token", has_next_token},
                {"has_new_line",   has_new_line},
                {"n_remain",       n_remaining},
                {"n_decoded",      n_decoded},
            }
        };

        if (!only_metrics) {
            res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
            res["generated"] = generated_text.empty() ? debug_generated_text : generated_text;
        }
    }

    return res;
}

void server_slot::copy_state_to(server_slot & other) const {
    GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

    common_context_seq_rm(ctx_tgt, other.id,     -1, -1);
    common_context_seq_cp(ctx_tgt, id, other.id, -1, -1);

    if (ctx_dft) {
        common_context_seq_rm(ctx_dft, other.id,     -1, -1);
        common_context_seq_cp(ctx_dft, id, other.id, -1, -1);
    }

    other.n_decoded   = n_decoded;
    other.n_remaining = n_remaining;
    other.i_batch     = i_batch;

    other.t_start_process_prompt    = t_start_process_prompt;
    other.t_prompt_processing       = t_prompt_processing;
    other.t_vision_encode           = t_vision_encode;
    other.n_prompt_tokens_cache     = n_prompt_tokens_cache;
    other.n_prompt_tokens_processed = n_prompt_tokens_processed;

    other.spec_suspended = spec_suspended;
    other.prompt = prompt.clone();
    other.init_sampler();
}

server_slot * server_context_impl::get_slot_by_id(int id_slot) {
    // note: allow id_slot to be out of bounds (wrap around)
    id_slot = id_slot % slots.size();

    for (server_slot & slot : slots) {
        if (slot.id == id_slot) {
            return &slot;
        }
    }

    return nullptr;
}

server_slot * server_context_impl::get_available_slot(const server_task & task) {
    server_slot * ret = nullptr;

    bool update_cache = false;

    // find the slot that has at least n% prompt similarity
    if (ret == nullptr && slot_prompt_similarity != 0.0f) {
        float sim_best = 0;

        for (server_slot & slot : slots) {
            // skip the slot if it is not available
            if (slot.is_processing()) {
                continue;
            }

            const auto & tokens = slot.prompt.tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const float sim_cur = float(tokens.get_common_prefix(task.tokens)) / task.tokens.size();

            // select the current slot if the criteria match
            if (sim_cur > sim_best && sim_cur > slot_prompt_similarity) {
                sim_best = sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            const float f_keep = (sim_best*task.tokens.size()) / ret->prompt.tokens.size();

            SLT_INF(*ret, "selected slot by LCP similarity, sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                    sim_best, slot_prompt_similarity, f_keep);

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find the slot that has been least recently used
    if (ret == nullptr) {
        int64_t t_last = -1;

        for (server_slot & slot : slots) {
            // skip the slot if it is not available
            if (slot.is_processing()) {
                continue;
            }

            // select the current slot if the criteria match
            if (!ret || slot.t_last_used <= t_last) {
                t_last = slot.t_last_used;
                ret = &slot;
            }
        }

        if (ret != nullptr) {
            SLT_INF(*ret, "selected slot by LRU, t_last = %" PRId64 "\n", t_last);

            update_cache = true;
        }
    }

    if (ret) {
        const auto & tokens = ret->prompt.tokens;

        update_cache = update_cache && prompt_cache;

        // cache prompts only for completion tasks
        update_cache = update_cache && task.type == SERVER_TASK_TYPE_COMPLETION;

        const bool do_save = ret->prompt_cacheable && tokens.size() > 0;
        const bool do_load = task.params.cache_prompt;

        if (update_cache && (do_save || do_load)) {
            SRV_INF("%s", "updating prompt cache\n");

            const int64_t t_start = ggml_time_us();

            (void) ensure_kv_resident_for_server("get_available_slot");

            // don't save the slot's state if its context is empty or came from a cache_prompt=false task
            if (do_save) {
                ret->prompt_save(*prompt_cache);
            }

            if (!do_load || !ret->prompt_load(*prompt_cache, task.tokens)) {
                ret->prompt_clear(false);
            }

            prompt_cache->update();

            SRV_INF("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
        }
    }

    return ret;
}

// return true if at least one slot has been cleared
// TODO: improve logic
//       - smarter decision which slot to clear (LRU or longest prompt?)
//       - move slot to level 2 cache instead of removing?
//       - instead of purging, try to store and resume later?
bool server_context_impl::try_clear_idle_slots() {
    bool res = false;

    if (!params_base.kv_unified) {
        return res;
    }

    for (auto & slot : slots) {
        if (slot.is_processing()) {
            continue;
        }

        if (slot.prompt.n_tokens() > 0) {
            SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

            slot.prompt_clear(false);

            res = true;

            // clear slots one by one
            break;
        }
    }

    return res;
}

std::vector<common_adapter_lora_info> server_context_impl::construct_lora_list(const std::map<int, float> & config) const {
    std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
    for (size_t i = 0; i < output.size(); ++i) {
        auto it = config.find(i);
        if (it != config.end()) {
            output[i].scale = it->second;
        } else {
            output[i].scale = 0.0f;
        }
    }
    return output;
}

bool server_context_impl::launch_slot_with_task(server_slot & slot, server_task && task) {
    // process per-request lora adapters
    if (!task.params.lora.empty()) {
        auto task_loras = construct_lora_list(task.params.lora);
        if (!are_lora_equal(task_loras, slot.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.lora.size(), task.params.lora.size());
                slot.prompt.tokens.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
            slot.lora = task_loras;
        }
    } else {
        slot.lora = params_base.lora_adapters;
    }

    // if using alora, make sure it's only a single one requested and active
    size_t alora_invocation_start = task.tokens.size();
    if (lora_all_alora(slot.lora)) {
        const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
        // TODO: This will error out if a user requests two aloras, but only
        // provides the activation string for one. We could, instead search
        // for all requested alora activation strings and then either keep
        // only the last one, or reject if multiple are found.
        if (enabled_ids.size() != 1) {
            send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        const auto & lora = slot.lora[enabled_ids[0]].ptr;

        // get the pointer and count for the invocation tokens
        const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
        const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

        // scan backwards through the prompt tokens to find the last
        // occurrence of the invocation sequence
        int match_idx = static_cast<int>(n_invocation_tokens) - 1;
        for (int i = task.tokens.size() - 1; i >= 0; --i) {
            // the token in this position matches the next token to find in
            // the invocation sequence
            if (task.tokens[i] == invocation_tokens[match_idx]) {
                // if it's a full match, we've found the start
                if (match_idx == 0) {
                    alora_invocation_start = i;
                    break;
                }
                // otherwise, check the next token in the sequence
                --match_idx;
            } else {
                // no match in this position, so start looking over again
                match_idx = static_cast<int>(n_invocation_tokens) - 1;
            }
        }

        // if the activation string is not found, disable the alora
        if (alora_invocation_start == task.tokens.size()) {
            SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
            slot.lora[enabled_ids[0]].scale = 0.0f;
        } else {
            SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
            slot.alora_invocation_start = alora_invocation_start;
        }
    }

    if (!task.tokens.validate(ctx_tgt)) {
        send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
        return false;
    }

    SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

    // initialize samplers
    if (task.need_sampling()) {
        try {
            slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
        } catch (std::exception & e) {
            std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
            send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

        bool backend_sampling = true;

        backend_sampling &= task.params.sampling.backend_sampling;

        // TODO: speculative decoding requires multiple samples per batch - not supported yet
        backend_sampling &= !(slot.can_speculate());

        // TODO: getting pre sampling logits is not yet supported with backend sampling
        backend_sampling &= !need_pre_sample_logits;

        // TODO: tmp until backend sampling is fully implemented
        if (backend_sampling) {
            llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
        } else {
            llama_set_sampler(ctx_tgt, slot.id, nullptr);
        }

        SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
        SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());
    } else {
        slot.smpl.reset();
    }

    slot.task = std::make_unique<const server_task>(std::move(task));
    slot.prompt_cacheable =
        (slot.task->type == SERVER_TASK_TYPE_COMPLETION && slot.task->params.cache_prompt);

    slot.state = slot.task->is_child()
        ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
        : SLOT_STATE_STARTED;

    // reset server kill-switch counter
    n_empty_consecutive = 0;

    SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
    return true;
}

bool server_context_impl::process_token(completion_token_output & result, server_slot & slot) {
    // remember which tokens were sampled - used for repetition penalties during sampling
    const std::string token_str = result.text_to_send;
    slot.sampled = result.tok;

    slot.generated_text += token_str;
    if (slot.task->params.return_tokens) {
        slot.generated_tokens.push_back(result.tok);
    }
    slot.has_next_token = true;

    // check if there is incomplete UTF-8 character at the end
    bool incomplete = validate_utf8(slot.generated_text) < slot.generated_text.size();

    // search stop word and delete it
    if (!incomplete) {
        size_t pos = std::min(slot.n_sent_text, slot.generated_text.size());

        const std::string str_test = slot.generated_text.substr(pos);
        bool send_text = true;

        size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
        if (stop_pos != std::string::npos) {
            slot.generated_text.erase(
                slot.generated_text.begin() + pos + stop_pos,
                slot.generated_text.end());
            pos = std::min(slot.n_sent_text, slot.generated_text.size());
        } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
            stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
            send_text = stop_pos == std::string::npos;
        }

        // check if there is any token to predict
        if (send_text) {
            // no send the stop word in the response
            result.text_to_send = slot.generated_text.substr(pos, std::string::npos);
            slot.n_sent_text += result.text_to_send.size();
            // add the token to slot queue and cache
        } else {
            result.text_to_send = "";
        }

        slot.add_token(result);
        if (slot.task->params.stream) {
            send_partial_response(slot, result, false);
        }
    }

    if (incomplete) {
        slot.has_next_token = true;
    }

    // if context shifting is disabled, make sure that we don't run out of context
    if (!params_base.ctx_shift && slot.prompt.n_tokens() - slot.n_spec_pending + 1 >= slot.n_ctx) {
        slot.truncated      = true;
        slot.stop           = STOP_TYPE_LIMIT;
        slot.has_next_token = false;

        SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_decoded = %d, n_ctx = %d\n",
                slot.prompt.n_tokens(), slot.task->n_tokens(), slot.n_decoded, slot.n_ctx);
    }

    // check the limits
    if (slot.n_decoded > 0 && slot.has_next_token && !slot.has_budget(params_base)) {
        slot.stop           = STOP_TYPE_LIMIT;
        slot.has_next_token = false;

        SLT_DBG(slot, "stopped by limit, n_decoded = %d, n_predict = %d\n", slot.n_decoded, slot.task->params.n_predict);
    }

    if (slot.has_new_line) {
        // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
        if (slot.task->params.n_indent > 0) {
            // check the current indentation
            // TODO: improve by not doing it more than once for each new line
            if (slot.last_nl_pos > 0) {
                size_t pos = slot.last_nl_pos;

                int n_indent = 0;
                while (pos < slot.generated_text.size() && (slot.generated_text[pos] == ' ' || slot.generated_text[pos] == '\t')) {
                    n_indent++;
                    pos++;
                }

                if (pos < slot.generated_text.size() && n_indent < slot.task->params.n_indent) {
                    slot.stop           = STOP_TYPE_LIMIT;
                    slot.has_next_token = false;

                    // cut the last line
                    slot.generated_text.erase(pos, std::string::npos);

                    SLT_DBG(slot, "stopped by indentation limit, n_decoded = %d, n_indent = %d\n", slot.n_decoded, n_indent);
                }
            }

            // find the next new line
            {
                const size_t pos = slot.generated_text.find('\n', slot.last_nl_pos);

                if (pos != std::string::npos) {
                    slot.last_nl_pos = pos + 1;
                }
            }
        }
    }

    // check if there is a new line in the generated text
    if (result.text_to_send.find('\n') != std::string::npos) {
        slot.has_new_line = true;

        // if we have seen a new line, we stop after a certain time limit, but only upon another new line
        if (slot.task->params.t_max_predict_ms > 0 && (ggml_time_us() - slot.t_start_generation > 1000.0f*slot.task->params.t_max_predict_ms)) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by time limit, n_decoded = %d, t_max_predict_ms = %d ms\n", slot.n_decoded, (int) slot.task->params.t_max_predict_ms);
        }
    }

    if (llama_vocab_is_eog(vocab, result.tok)) {
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;

        SLT_DBG(slot, "%s", "stopped by EOS\n");
    }

    SLT_DBG(slot, "n_decoded = %d, n_remaining = %d, next token: %5d '%s'\n", slot.n_decoded, slot.n_remaining, result.tok, token_str.c_str());

    return slot.has_next_token; // continue
}

void server_context_impl::populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
    const size_t n_probs_request = slot.task->params.sampling.n_probs;

    if (post_sampling) {
        const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
        const size_t max_probs = cur_p->size;
        const size_t n_probs = std::min(max_probs, n_probs_request);

        // set probability for sampled token
        for (size_t i = 0; i < max_probs; i++) {
            if (cur_p->data[i].id == result.tok) {
                result.prob = cur_p->data[i].p;
                break;
            }
        }

        // set probability for top n_probs tokens
        result.probs.reserve(n_probs);
        for (size_t i = 0; i < n_probs; i++) {
            // Some samplers do return 0.0 probabilities, others don't.
            // Filter 0.0 probailities, to ensure the behavior is consistent.
            if (cur_p->data[i].p == 0.0) {
                break;
            }

            result.probs.push_back({
                cur_p->data[i].id,
                common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                cur_p->data[i].p
            });
        }
    } else {
        // TODO: optimize this with min-p optimization
        std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx);
        const size_t max_probs = cur.size();
        const size_t n_probs = std::min(max_probs, n_probs_request);

        // set probability for sampled token
        for (size_t i = 0; i < max_probs; i++) {
            // set probability for sampled token
            if (cur[i].id == result.tok) {
                result.prob = cur[i].p;
                break;
            }
        }

        // set probability for top n_probs tokens
        result.probs.reserve(n_probs);
        for (size_t i = 0; i < n_probs; i++) {
            result.probs.push_back({
                cur[i].id,
                common_token_to_piece(ctx_tgt, cur[i].id, special),
                cur[i].p
            });
        }
    }
}

void server_context_impl::send_error(const server_task & task, const std::string & error, const enum error_type type) {
    send_error(task.id, error, type);
}

void server_context_impl::send_error(const server_slot & slot, const std::string & error, const enum error_type type) {
    if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
        record_last_request_diagnostics(build_slot_diagnostics(slot, "exceed_context_error"));
    }
    send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
}

void server_context_impl::send_error(const int id_task, const std::string & error, const enum error_type type, const int32_t n_prompt_tokens, const int32_t n_ctx) {
    SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

    if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
        GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
    }

    auto res = std::make_unique<server_task_result_error>();
    res->id              = id_task;
    res->err_type        = type;
    res->err_msg         = error;
    if (type == ERROR_TYPE_MOE_PREFILL_ALLOCATION) {
        res->prefill_error = llama_get_moe_prefill_error(ctx_tgt);
    }
    res->n_prompt_tokens = n_prompt_tokens;
    res->n_ctx           = n_ctx;

    queue_results.send(std::move(res));
}

// if multimodal is enabled, send an error and return false
bool server_context_impl::check_no_mtmd(const int id_task) {
    if (mctx) {
        send_error(id_task, "This feature is not supported by multimodal", ERROR_TYPE_NOT_SUPPORTED);
        return false;
    }
    return true;
}

void server_context_impl::send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress,
                           int32_t prompt_processed) {
    auto res = std::make_unique<server_task_result_cmpl_partial>();

    res->id    = slot.task->id;
    res->index = slot.task->index;

    if (is_progress) {
        res->is_progress        = true;
        res->progress.total     = slot.task->n_tokens();
        res->progress.cache     = slot.n_prompt_tokens_cache;
        res->progress.processed = prompt_processed >= 0 ? prompt_processed : (int32_t) slot.prompt.tokens.size();
        res->progress.time_ms   = (ggml_time_us() - slot.t_start_process_prompt) / 1000;
    } else {
        res->content  = tkn.text_to_send;
        res->tokens   = { tkn.tok };
        res->is_first = !slot.n_sent_first;
        slot.n_sent_first = true;
    }

    res->n_decoded             = slot.n_decoded;
    res->n_prompt_tokens       = slot.task->n_tokens();
    res->n_prompt_tokens_cache = slot.n_prompt_tokens_cache;
    res->post_sampling_probs   = slot.task->params.post_sampling_probs;

    res->verbose           = slot.task->params.verbose;
    res->res_type          = slot.task->params.res_type;
    res->oaicompat_model   = slot.task->params.oaicompat_model;
    res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

    // populate res.probs_output
    if (slot.task->params.sampling.n_probs > 0) {
        res->prob_output = tkn; // copy the token probs
    }

    // populate timings if this is final response or timings_per_token is enabled
    if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
        res->timings = slot.get_timings();
    }

    queue_results.send(std::move(res));
}

int32_t server_context_impl::decode_batch_with_prompt_progress(const llama_batch & batch_view, bool prompt) {
    const bool phased = slots.size() == 1 && llama_unified_window_enabled(ctx_tgt);
    const auto decode_without_progress = [&]() {
        return phased
            ? llama_decode_with_phase(ctx_tgt, batch_view, prompt)
            : llama_decode(ctx_tgt, batch_view);
    };
    // Long contexts can lower the actual microbatch size below the
    // configured llama_n_ubatch(). Let decode report its real boundaries.
    if ((phased && !prompt) || batch_view.n_tokens != batch.n_tokens || batch_view.n_tokens <= 1 ||
            batch_view.n_seq_id[0] != 1) {
        return decode_without_progress();
    }

    const llama_seq_id id = batch_view.seq_id[0][0];
    auto * slot = get_slot_by_id(id);
    if (!slot || !slot->task ||
            (slot->state != SLOT_STATE_PROCESSING_PROMPT && slot->state != SLOT_STATE_DONE_PROMPT) ||
            slot->task->type != SERVER_TASK_TYPE_COMPLETION ||
            !slot->task->params.stream || !slot->task->params.return_progress) {
        return decode_without_progress();
    }

    // Only translate microbatch row counts when this whole batch belongs
    // to one prompt. Mixed batches keep their normal per-slot updates.
    for (int32_t i = 1; i < batch_view.n_tokens; ++i) {
        if (batch_view.n_seq_id[i] != 1 || batch_view.seq_id[i][0] != id) {
            return decode_without_progress();
        }
    }

    const int32_t before = (int32_t) slot->prompt.tokens.size() - batch_view.n_tokens;
    if (before < slot->n_prompt_tokens_cache) {
        return decode_without_progress();
    }

    struct progress_data {
        server_context_impl * server;
        server_slot * slot;
        server_prompt_progress progress;
    } progress{this, slot, {before, batch_view.n_tokens, ggml_time_us()}};

    return llama_decode_with_progress(ctx_tgt, batch_view, [](int32_t processed, void * data) {
        auto & p = *static_cast<progress_data *>(data);
        const int32_t count = p.progress.intermediate(processed, ggml_time_us());
        if (count >= 0) {
            p.server->send_partial_response(*p.slot, {}, true, count);
        }
    }, &progress);
}

void server_context_impl::send_final_response(server_slot & slot) {
    q4trace::summary("final_response");

    // Stop matching is skipped while the text ends in an incomplete UTF-8 sequence. If
    // generation ends there, apply it to the unsent text before anything is delivered.
    if (slot.n_sent_text < slot.generated_text.size()) {
        const std::string pending = slot.generated_text.substr(slot.n_sent_text);
        const size_t stop_pos = slot.find_stopping_strings(pending, pending.size(), /*is_full_stop=*/true);
        if (stop_pos != std::string::npos) {
            slot.generated_text.erase(slot.n_sent_text + stop_pos);
        }
    }

    // Text held back as a possible stop-string prefix (or an incomplete UTF-8 tail) is
    // released by the next token. When generation ends on a limit instead, no next token
    // comes: flush it as a last partial chunk so every stream consumer receives it.
    if (slot.task->params.stream && slot.n_sent_text < slot.generated_text.size()) {
        auto flush = std::make_unique<server_task_result_cmpl_partial>();
        flush->id                    = slot.task->id;
        flush->index                 = slot.task->index;
        flush->content               = slot.generated_text.substr(slot.n_sent_text);
        flush->n_decoded             = slot.n_decoded;
        flush->n_prompt_tokens       = slot.task->n_tokens();
        flush->n_prompt_tokens_cache = slot.n_prompt_tokens_cache;
        flush->post_sampling_probs   = slot.task->params.post_sampling_probs;
        flush->verbose               = slot.task->params.verbose;
        flush->res_type              = slot.task->params.res_type;
        flush->oaicompat_model       = slot.task->params.oaicompat_model;
        flush->oaicompat_cmpl_id     = slot.task->params.oaicompat_cmpl_id;
        flush->is_first              = !slot.n_sent_first;
        slot.n_sent_first            = true;
        slot.n_sent_text             = slot.generated_text.size();
        queue_results.send(std::move(flush));
    }
    auto res = std::make_unique<server_task_result_cmpl_final>();

    res->id      = slot.task->id;
    res->id_slot = slot.id;

    res->index = slot.task->index;

    // keep copy of last generated text for debugging purposes
    if (slots_debug) {
        slot.debug_generated_text = slot.generated_text;
    }

    // in stream mode, content and tokens are already in last partial chunk
    if (slot.task->params.stream) {
        res->content     = "";
        res->tokens      = llama_tokens{};
    } else {
        res->content     = std::move(slot.generated_text);
        res->tokens      = std::move(slot.generated_tokens);
    }
    res->timings         = slot.get_timings();
    res->mobi_diag       = build_slot_diagnostics(slot);
    res->emit_mobi_diagnostics =
        slot.task->params.return_progress ||
        slot.task->params.include_usage ||
        slot.task->cli;
    record_last_request_diagnostics(res->mobi_diag);
    res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
    res->response_fields = std::move(slot.task->params.response_fields);

    res->truncated             = slot.truncated;
    res->n_decoded             = slot.n_decoded;
    res->n_prompt_tokens       = slot.task->n_tokens();
    res->n_prompt_tokens_cache = slot.n_prompt_tokens_cache;
    res->n_tokens_cached       = slot.prompt.n_tokens();
    res->has_new_line          = slot.has_new_line;
    res->stopping_word         = slot.stopping_word;
    res->stop                  = slot.stop;
    res->post_sampling_probs   = slot.task->params.post_sampling_probs;

    res->verbose           = slot.task->params.verbose;
    res->stream            = slot.task->params.stream;
    res->include_usage     = slot.task->params.include_usage;
    res->res_type          = slot.task->params.res_type;
    res->oaicompat_model   = slot.task->params.oaicompat_model;
    res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

    // populate res.probs_output
    if (slot.task->params.sampling.n_probs > 0) {
        if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
            const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

            size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
            res->probs_output = std::vector<completion_token_output>(
                    slot.generated_token_probs.begin(),
                    slot.generated_token_probs.end() - safe_offset);
        } else {
            res->probs_output = std::vector<completion_token_output>(
                    slot.generated_token_probs.begin(),
                    slot.generated_token_probs.end());
        }
    }

    res->generation_params = slot.task->params; // copy the parameters

    queue_results.send(std::move(res));
}

void server_context_impl::send_embedding(const server_slot & slot, const llama_batch & batch) {
    auto res = std::make_unique<server_task_result_embd>();
    res->id        = slot.task->id;
    res->index     = slot.task->index;
    res->n_tokens  = slot.task->n_tokens();
    res->res_type  = slot.task->params.res_type;

    const int n_embd_out = llama_model_n_embd_out(model_tgt);

    std::vector<float> embd_res(n_embd_out, 0.0f);

    for (int i = 0; i < batch.n_tokens; ++i) {
        if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
            continue;
        }

        const float * embd = nullptr;
        if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
            embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
        } else {
            embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.seq_id[i][0]);
        }

        if (embd == nullptr) {
            SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

            res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
            continue;
        }

        // normalize only when there is pooling
        if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
            common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
            res->embedding.push_back(embd_res);
            break;
        }

        res->embedding.emplace_back(embd, embd + n_embd_out);
    }

    SLT_DBG(slot, "%s", "sending embeddings\n");

    queue_results.send(std::move(res));
}

void server_context_impl::send_rerank(const server_slot & slot, const llama_batch & batch) {
    auto res = std::make_unique<server_task_result_rerank>();
    res->id       = slot.task->id;
    res->index    = slot.task->index;
    res->n_tokens = slot.task->n_tokens();

    for (int i = 0; i < batch.n_tokens; ++i) {
        if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
            continue;
        }

        const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.seq_id[i][0]);
        if (embd == NULL) {
            embd = llama_get_embeddings_ith(ctx_tgt, i);
        }

        if (embd == NULL) {
            SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

            res->score = -1e6;
            continue;
        }

        res->score = embd[0];
    }

    SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

    queue_results.send(std::move(res));
}

//
// Functions to process the task
//

// tokenize the input if it's set by CLI, return false on error
bool server_context_impl::tokenize_cli_input(server_task & task) {
    try {
        auto & prompt = task.cli_prompt;
        if (mctx != nullptr) {
            if (!task.cli_files.empty() && !mtmd_vision_loaded(mctx)) {
                std::string reload_err;
                if (!reload_mmproj_weights_worker(reload_err)) {
                    send_error(task, reload_err.empty() ? "Failed to reload multimodal projector" : reload_err, ERROR_TYPE_SERVER);
                    return false;
                }
            }
            task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files);
        } else {
            task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true)[0]);
        }
        if (task.cli_thinking_gen_prefix_byte_pos > 0 && task.cli_files.empty() && !task.tokens.has_media()) {
            task.params.n_before_gen_think = prompt_prefix_token_count(
                task.cli_thinking_gen_prefix_byte_pos, prompt, task.cli_files, vocab, mctx, &task.tokens);
        }
        task.cli_prompt.clear();
        task.cli_files.clear();
    } catch (const std::exception & e) {
        send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
        return false;
    }
    return true;
}

std::vector<server_slot *> server_context_impl::get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
    std::vector<server_slot *> free_slots;
    for (auto & slot : slots) {
        if (!slot.is_processing() && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
        if (free_slots.size() >= n_slots_needed) {
            break;
        }
    }
    return free_slots;
}

// launch multiple slots for parent + child tasks
bool server_context_impl::launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
    GGML_ASSERT(!parent_slot.is_processing());
    GGML_ASSERT(parent_task.is_parent());
    GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

    int id_parent = parent_task.id;

    SRV_INF("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

    // to be called in case of failure to release all launched slots
    auto release_slots = [this, id_parent]() {
        for (auto & slot : slots) {
            if (slot.is_processing() && (
                    slot.task->id == id_parent ||
                    slot.task->id_parent == id_parent
            )) {
                slot.release();
            }
        }
    };

    // launch all child tasks first
    size_t idx = 0;
    GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
    for (auto * slot : child_slots) {
        int id_child = parent_task.child_tasks[idx].id;
        if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
            SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
            release_slots();
            return false;
        }
        idx++;
    }

    // finally, launch the parent task
    if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
        release_slots();
        return false;
    }

    return true;
}

// ── 路线 A：图像 + 文本整段拼成一个 embedding 批次，只做一次 llama_decode ────────
//
// 现状：每个图像切片是一个独立 chunk，逐个解码（见 server_tokens::process_chunk）。
// 一张 640-token 的图 = 10 次 64 行前向 + 若干条 2~3 行的文本批。而 64 行就已经要用掉
// 每层约 90/256 个专家 → 每 token 读盘是长文本的 ~8 倍；同时 64 行的 matmul 效率
// 也只有 1024 行的 ~1/3。两项叠加就是「图像 prefill 比长文本慢 6.8 倍」。
//
// llama 的 ubatch 只能是「全 token」或「全 embedding」（见 llama-batch.cpp 的
// ubatch_add：embd 指针全有或全无），所以要让图文进同一个前向，唯一办法是把这段
// 序列**整体**当 embedding 送：
//   * 文本 token → llama_model_token_embd()（token_embd 的第 token 行）
//   * 图像 token → 视觉塔输出
//   * 位置      → M-RoPE 的 [t;y;x;z] **分段存放**（ubatch_add 按 batch.token ? 0 : j*n_tokens
//                 取源偏移，所以 embedding 批的位置必须是 section-major，不能逐 token 交错）
//                 文本按 token 路径的规则广播成 [p,p,p,0]
// 这样整段一次前向：MoE 每层只读一轮专家，批宽也够大。
//
// 由 MB_MEDIA_EMBD_BATCH=1 开启，默认关闭。
// 返回写入 batch 的 token 数；0 表示没走这条路，调用方退回原逻辑。
int32_t server_context_impl::prefill_media_embd_batch(
        server_slot & slot,
        const server_tokens & input_tokens,
        int32_t n_batch_max,
        bool has_alora_pending) {
    if (!runtime_cfg.media_embd_batch || batch.n_tokens != 0 || !input_tokens.has_mtmd || mctx == nullptr) {
        return 0;
    }

    const llama_model * model      = llama_get_model(ctx_tgt);
    const int32_t       n_embd     = model != nullptr ? llama_model_n_embd(model) : 0;
    const int32_t       n_embd_inp = model != nullptr ? llama_model_n_embd_inp(model) : 0;
    const bool          use_mrope      = mtmd_decode_use_mrope(mctx);
    const bool          use_non_causal = mtmd_decode_use_non_causal(mctx, nullptr);
    const bool          has_active_lora = has_alora_pending || !lora_get_enabled_ids(slot.lora).empty();
    const bool          has_token_draft = (ctx_dft != nullptr && !dft_is_feature_draft);

    const server_media_embd_batch_eligibility elig {
        /*enabled            =*/ runtime_cfg.media_embd_batch,
        /*batch_n_tokens     =*/ batch.n_tokens,
        /*has_mtmd_tokens    =*/ input_tokens.has_mtmd,
        /*has_mctx           =*/ mctx != nullptr,
        /*has_batch_embd     =*/ batch.embd != nullptr,
        /*n_embd             =*/ n_embd,
        /*n_embd_inp         =*/ n_embd_inp,
        /*use_mrope          =*/ use_mrope,
        /*use_non_causal     =*/ use_non_causal,
        /*batch_pos_cap_mult =*/ batch_pos_cap_mult,
        /*has_active_lora    =*/ has_active_lora,
        /*has_token_draft    =*/ has_token_draft,
    };
    const auto reject = server_media_embd_batch_check(elig);
    if (reject != server_media_embd_batch_reject_reason::NONE) {
        if (slot.n_prompt_tokens_processed == 0) {
            SLT_INF(slot, "media-embd-batch: bypassed (%s; n_embd=%d n_embd_inp=%d mrope=%d non_causal=%d pos_mult=%d), falling back to chunk path\n",
                    server_media_embd_batch_reason_str(reject),
                    n_embd, n_embd_inp, use_mrope ? 1 : 0, use_non_causal ? 1 : 0, batch_pos_cap_mult);
        }
        return 0;
    }

    const int32_t n_pos = use_mrope ? 4 : 1;

    // 上限取 n_batch：保证整段能落在**一次** llama_decode 里 —— embedding 路径的位置是
    // section-major（步长 = 总 token 数），跨切片就没法按偏移切了。
    const int32_t limit = prefill_batch_limit(slot, n_batch_max);
    if (batch_cap <= 0 || limit <= 0) {
        return 0;
    }
    const size_t cap = std::min<size_t>((size_t) batch_cap, (size_t) limit);

    // Phase 1: plan segments read-only without encoding media or mutating slot state.
    std::vector<server_media_embd_batch_segment> plan;
    size_t cursor = (size_t) slot.prompt.n_tokens();
    const size_t total_tokens = (size_t) slot.task->n_tokens();
    size_t planned_tokens = 0;
    bool has_image_chunk = false;

    while (cursor < total_tokens && planned_tokens < cap) {
        const llama_token cur = input_tokens[cursor];
        if (cur == LLAMA_TOKEN_NULL) {
            const mtmd_input_chunk * chunk = input_tokens.find_chunk(cursor).get();
            if (chunk == nullptr) {
                break;
            }
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                // Non-image media (e.g. audio) must go through the chunk fallback path.
                break;
            }
            if (mtmd_decode_use_non_causal(mctx, chunk)) {
                // Non-causal media cannot be fused with causal text tokens in one batch.
                break;
            }
            const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(chunk);
            if (it == nullptr) {
                break;
            }
            const int32_t n_tok = (int32_t) mtmd_input_chunk_get_n_tokens(chunk);
            if (n_tok <= 0 || planned_tokens + (size_t) n_tok > cap) {
                break; // 装不下就留给下一批
            }
            plan.push_back(server_media_embd_batch_segment{
                /*is_image  =*/ true,
                /*start_idx =*/ cursor,
                /*n_tokens  =*/ (size_t) n_tok,
                /*chunk_ptr =*/ chunk,
            });
            cursor         += (size_t) n_tok;
            planned_tokens += (size_t) n_tok;
            has_image_chunk = true;
        } else {
            size_t run = 0;
            while (cursor + run < total_tokens && planned_tokens + run < cap) {
                if (input_tokens[cursor + run] == LLAMA_TOKEN_NULL) {
                    break;
                }
                run++;
            }
            if (run == 0) {
                break;
            }
            plan.push_back(server_media_embd_batch_segment{
                /*is_image  =*/ false,
                /*start_idx =*/ cursor,
                /*n_tokens  =*/ run,
                /*chunk_ptr =*/ nullptr,
            });
            cursor         += run;
            planned_tokens += run;
        }
    }

    // Pure text segments (no image chunk in this batch) stay on the native token path.
    if (!has_image_chunk || planned_tokens == 0) {
        return 0;
    }

    // Phase 2: populate batch.embd and local position buffers WITHOUT mutating slot state.
    // 注意：seq_id 必须写进 **batch 自己分配** 的数组（llama_batch_init 里 malloc 的），
    // 不能让 batch.seq_id[i] 指向本函数的局部缓冲 —— 解码发生在本函数返回之后，
    // 那样就是悬空指针（踩过：seq_id 读到垃圾值 → "Invalid input batch"）。
    std::vector<llama_pos> pos_t(planned_tokens, 0);
    std::vector<llama_pos> pos_y(planned_tokens, 0);
    std::vector<llama_pos> pos_x(planned_tokens, 0);
    std::vector<llama_pos> pos_z(planned_tokens, 0);

    size_t n_added = 0;
    llama_pos pos = slot.prompt.tokens.pos_next();
    double t_vision_encode_ms = 0.0;

    auto encode_image = [&](const server_media_embd_batch_segment & seg) -> bool {
        const auto * chunk = static_cast<const mtmd_input_chunk *>(seg.chunk_ptr);
        const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(chunk);
        if (it == nullptr) {
            return false;
        }
        const int64_t vision_start = mtmd_get_vision_encode_time_us(mctx);
        const int32_t encode_result = mtmd_encode_chunk(mctx, chunk);
        t_vision_encode_ms += (mtmd_get_vision_encode_time_us(mctx) - vision_start) / 1e3;
        if (encode_result != 0) {
            SRV_ERR("%s", "media-embd-batch: vision encode failed; falling back without mutating slot\n");
            return false;
        }
        const float * src = mtmd_get_output_embd(mctx);
        if (src == nullptr) {
            SRV_ERR("%s", "media-embd-batch: vision output embd is null; falling back without mutating slot\n");
            return false;
        }
        std::memcpy(batch.embd + n_added * (size_t) n_embd,
                    src, seg.n_tokens * (size_t) n_embd * sizeof(float));

        // 位置：chunk 自带 (t,y,x,z)
        std::vector<mtmd_decoder_pos> rel(seg.n_tokens);
        mtmd_helper_image_get_decoder_pos(it, pos, rel.data());
        for (size_t i = 0; i < seg.n_tokens; ++i) {
            pos_t[n_added + i] = rel[i].t;
            pos_y[n_added + i] = rel[i].y;
            pos_x[n_added + i] = rel[i].x;
            pos_z[n_added + i] = rel[i].z;
        }
        n_added += seg.n_tokens;
        pos     += mtmd_input_chunk_get_n_pos(chunk);
        return true;
    };

    auto embed_text = [&](const server_media_embd_batch_segment & seg) -> bool {
        std::vector<llama_token> ids(seg.n_tokens);
        for (size_t i = 0; i < seg.n_tokens; ++i) {
            ids[i] = input_tokens[seg.start_idx + i];
        }
        if (llama_model_token_embd(model, ids.data(), (int32_t) seg.n_tokens,
                                   batch.embd + n_added * (size_t) n_embd) != 0) {
            SRV_ERR("%s", "media-embd-batch: llama_model_token_embd failed; falling back without mutating slot\n");
            return false;
        }
        for (size_t i = 0; i < seg.n_tokens; ++i) {
            pos_t[n_added + i] = pos;
            pos_y[n_added + i] = pos;
            pos_x[n_added + i] = pos;
            pos_z[n_added + i] = n_pos > 1 ? 0 : pos; // 第 4 维与 token 路径一致，填 0
            pos++;
        }
        n_added += seg.n_tokens;
        return true;
    };

    // Phase 3: atomic commit — only runs if every segment in `plan` succeeded.
    auto commit = [&]() -> bool {
        const size_t pos_cap_elems = (size_t) batch_cap * (size_t) batch_pos_cap_mult;
        if (!server_media_embd_batch_write_positions(
                batch.pos, pos_cap_elems,
                pos_t.data(), pos_y.data(), pos_x.data(), pos_z.data(),
                n_added, n_pos)) {
            SRV_ERR("%s", "media-embd-batch: batch.pos capacity check failed; falling back without mutating slot\n");
            return false;
        }
        for (size_t i = 0; i < n_added; ++i) {
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = slot.id; // 写进 batch 自己分配的数组，不用局部缓冲
            // 与 common_batch_add(…, slot.need_embd()) 保持一致：原路径每个 prompt token
            // 都按 need_embd() 设 logits。DSpine2 仅读取最终输出行的 embd，无需为中间 prompt token 设 logits。
            batch.logits[i]    = slot.task->need_embd() || (slot.need_embd() && !dft_is_dspine);
        }
        for (const auto & seg : plan) {
            if (seg.is_image) {
                const auto * chunk = static_cast<const mtmd_input_chunk *>(seg.chunk_ptr);
                slot.prompt.tokens.push_back(chunk);
            } else {
                for (size_t i = 0; i < seg.n_tokens; ++i) {
                    slot.prompt.tokens.push_back(input_tokens[seg.start_idx + i]);
                }
            }
        }

        // Commit batch/slot counters only after all prompt token pushes succeed.
        batch.n_tokens                 = (int32_t) n_added;
        batch_is_embd                  = true;
        slot.t_vision_encode          += t_vision_encode_ms;
        slot.n_prompt_tokens_processed += n_added;
        return true;
    };

    const size_t committed = server_media_embd_batch_execute_atomic(
        plan, encode_image, embed_text, commit);
    if (committed == 0) {
        return 0;
    }

    SLT_INF(slot, "media-embd-batch: %zu tokens as one embedding batch (%s)\n",
            committed, n_pos > 1 ? "M-RoPE" : "1D");
    return (int32_t) committed;
}
