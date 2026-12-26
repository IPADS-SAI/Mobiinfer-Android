
#include "server-context.h"
#include "server-greedy-argmax.h"
#include "server-chat.h"
#include "server-common.h"
#include "server-prompt-progress.h"
#include "src/llama-decode-progress.h"
#include "src/llama-kv-snapshot-store.h"
#include <optional>
#include <cstdlib>
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-dflash-swa.h"
#include "server-media-embd-batch.h"
#include "server-runtime-config.h"
#include "server-thermal-guard.h"
#include "q4-rs-probe.h"
#include "q4-trace.h"
#include "q4-diag.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "gguf.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cinttypes>
#include <exception>
#include <new>
#include <memory>
#include <filesystem>
#include <fstream>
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

using json = nlohmann::ordered_json;

constexpr int HTTP_POLLING_SECONDS = 1;

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

enum server_state {
    SERVER_STATE_LOADING_MODEL,  // Server is starting up, model not fully loaded yet
    SERVER_STATE_READY,          // Server is ready and model is loaded
};

struct server_slot {
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    // multimodal
    mtmd_context * mctx = nullptr;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;
    llama_tokens spec_prompt;
    size_t kv_snapshot_saved_tokens = 0;
    bool   kv_snapshot_prefix_pending = false;
    bool   skip_ram_checkpoints = false;

    // Per-request prefill & KV reuse diagnostics (cold-boundary only, zero decode hot-path work).
    bool        diag_loaded_from_ram_prompt_cache = false;
    bool        diag_disk_snapshot_restored       = false;
    bool        diag_kv_evicted_before_start      = false;
    bool        diag_context_shifted              = false;
    bool        diag_slot_reset_forced            = false;
    std::string diag_slot_reset_reason            = "none";
    double      diag_snapshot_restore_ms          = 0.0;
    double      diag_snapshot_save_ms             = 0.0;
    std::string diag_kv_snap_restore_status       = "not_attempted";
    int32_t     diag_kv_snap_restored_tokens      = 0;
    std::string diag_kv_snap_save_status          = "not_attempted";
    int32_t     diag_kv_snap_saved_tokens         = 0;
    std::string diag_kv_snap_invalidation         = "none";
    double      diag_ttft_ms                      = 0.0;

    void reset_request_diagnostics(bool preserve_idle_signals) {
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
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    common_speculative_ddtree spec_tree;
    bool                      spec_tree_armed      = false;
    llama_pos                 spec_tree_anchor_pos = -1;

    // TODO: move members that belong to the task (such as `generated_text`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx       = 0;  // context size per slot
    int32_t n_keep      = 0;
    int32_t n_decoded   = 0;
    int32_t n_remaining = -1;
    int32_t i_batch     = -1;

    int32_t n_prompt_tokens_cache     = 0;
    int32_t n_prompt_tokens_processed = 0;

    size_t last_nl_pos = 0;

    std::string  generated_text;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    // q4trace: the next target graph follows a partial-accept checkpoint
    // restore, i.e. it re-evaluates tokens that were already accepted.
    bool q4_recompute_pending = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;
    // Whether the slot's current KV/prompt state was produced by a task with
    // `cache_prompt == true` (or loaded from `prompt_cache`). When false, the
    // slot MUST NOT be serialized into `server_prompt_cache` on slot reuse or
    // idle eviction.
    bool prompt_cacheable = false;

    void prompt_save(server_prompt_cache & prompt_cache) const {
        if (!prompt_cacheable) {
            return;
        }
        GGML_ASSERT(prompt.data.size() == 0);

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_WRN(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft);
        if (cur == nullptr) {
            return;
        }

        llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (ctx_dft) {
            llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens) {
        bool res = prompt_cache.load(prompt, tokens, ctx_tgt, ctx_dft, id);
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        } else {
            if (spec) {
                common_speculative_begin(spec, id, {});
            }
            spec_ckpt.clear();
            prompt_cacheable                  = true;
            kv_snapshot_saved_tokens          = 0;
            kv_snapshot_prefix_pending        = false;
            diag_loaded_from_ram_prompt_cache = true;
        }

        return res;
    }

    void prompt_clear(bool allow_processing) {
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

        prompt.tokens.clear();
        prompt.checkpoints.clear();
        spec_ckpt.clear();
        prompt_cacheable                  = false;
        kv_snapshot_saved_tokens          = 0;
        kv_snapshot_prefix_pending        = false;
        diag_loaded_from_ram_prompt_cache = false;
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // stats
    size_t n_sent_text = 0; // number of sent text character

    int64_t t_print_last = 0;
    int64_t t_start_process_prompt;
    int64_t t_start_generation;

    double t_prompt_processing = 0.0; // ms
    double t_vision_encode = 0.0; // ms, actual encoder work within this request
    double t_token_generation = 0.0;  // ms

    std::function<void(int /* id_slot */)> callback_on_release;

    // Speculative decoding stats
    int32_t n_draft_total = 0;      // Total draft tokens generated
    int32_t n_draft_accepted = 0;   // Draft tokens actually accepted
    bool spec_decode_replacement = false;
    std::optional<size_t> spec_replay_draft_prefix; // Original draft IDs in a checkpoint replay

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        n_prompt_tokens_cache = 0;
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

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd() || (spec && common_speculative_need_embd(spec));
    }

    bool need_embd_pre_norm() const {
        GGML_ASSERT(task);
        return spec && common_speculative_need_embd_pre_norm(spec);
    }

    // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
    // also we cannot split if the pooling would require any past tokens
    // (MTP supports splitting — uses task->need_embd() not need_embd())
    bool can_split() const {
        GGML_ASSERT(task);

        return
            !task->need_embd() ||
            (llama_get_memory(ctx_tgt) && llama_pooling_type(ctx_tgt) == LLAMA_POOLING_TYPE_LAST);
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        return task->type == other_slot.task->type && are_lora_equal(lora, other_slot.lora);
    }

    bool has_budget(const common_params & global_params) {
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

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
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

    void update_batch(llama_batch & batch) {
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

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used        =  ggml_time_us();
            t_token_generation = (ggml_time_us() - t_start_generation) / 1e3;

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            if (task->is_child()) {
                prompt_clear(false);
            }

            reset();

            callback_on_release(id);
        }
    }

    result_timings get_timings() const {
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

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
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

    void print_timings_tg() {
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

    void print_timings_pp() const {
        const double n_prompt_second = 1e3 / t_prompt_processing * n_prompt_tokens_processed;
        const double f_progress = (float) prompt.n_tokens() / task->n_tokens();

        if (t_prompt_processing < 3000.0) {
            return;
        }

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                n_prompt_tokens_processed, f_progress, t_prompt_processing / 1e3, n_prompt_second);
    }

    void print_timings() const {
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

    json to_json(bool only_metrics = false) const {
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

    void copy_state_to(server_slot & other) const {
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

        other.prompt = prompt.clone();
        other.init_sampler();
    }
};



//
// server_metrics
//

struct server_metrics {
    int64_t t_start = 0;

    uint64_t n_prompt_tokens_processed_total = 0;
    uint64_t t_prompt_processing_total       = 0;
    uint64_t n_tokens_predicted_total        = 0;
    uint64_t t_tokens_generation_total       = 0;

    uint64_t n_tokens_max = 0;

    uint64_t n_prompt_tokens_processed = 0;
    uint64_t t_prompt_processing       = 0;

    uint64_t n_tokens_predicted  = 0;
    uint64_t t_tokens_generation = 0;

    uint64_t n_decode_total     = 0;
    uint64_t n_busy_slots_total = 0;

    void init() {
        t_start = ggml_time_us();
    }

    void on_prompt_eval(const server_slot & slot) {
        n_prompt_tokens_processed_total += slot.n_prompt_tokens_processed;
        n_prompt_tokens_processed       += slot.n_prompt_tokens_processed;
        t_prompt_processing             += slot.t_prompt_processing;
        t_prompt_processing_total       += slot.t_prompt_processing;

        n_tokens_max = std::max(n_tokens_max, (uint64_t) slot.prompt.n_tokens());
    }

    void on_prediction(const server_slot & slot) {
        n_tokens_predicted_total   += slot.n_decoded;
        n_tokens_predicted         += slot.n_decoded;
        t_tokens_generation        += slot.t_token_generation;
        t_tokens_generation_total  += slot.t_token_generation;
    }

    void on_decoded(const std::vector<server_slot> & slots) {
        n_decode_total++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                n_busy_slots_total++;
            }
            n_tokens_max = std::max(n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }
    }

    void reset_bucket() {
        n_prompt_tokens_processed = 0;
        t_prompt_processing       = 0;
        n_tokens_predicted        = 0;
        t_tokens_generation       = 0;
    }
};


//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    std::atomic<mtmd_context *> mctx_atomic{nullptr};
    std::atomic<bool>           mtmd_ready{false};
    std::atomic<bool>           mtmd_allow_image{false};
    std::atomic<bool>           mtmd_allow_audio{false};
    std::atomic<bool>           deferred_mmproj_configured{false};
    const llama_vocab * vocab = nullptr;

    // batch.embd 的容量（token 数）；batch_is_embd 标记本批次是否为「整段 embedding」。
    // 两者都服务于路线 A（prefill_media_embd_batch），默认路径不受影响。
    int32_t batch_cap          = 0;
    int32_t batch_pos_cap_mult = 1;
    bool    batch_is_embd      = false;

    mtmd_context * get_mctx() const {
        return mctx_atomic.load(std::memory_order_acquire);
    }

    bool is_mtmd_ready() const {
        return mtmd_ready.load(std::memory_order_acquire);
    }

    bool has_deferred_mmproj() const {
        return deferred_mmproj_configured.load(std::memory_order_acquire);
    }

    bool needs_deferred_mmproj_load() const {
        return !mtmd_ready.load(std::memory_order_acquire) &&
               deferred_mmproj_configured.load(std::memory_order_acquire);
    }

    bool allows_image() const {
        return mtmd_allow_image.load(std::memory_order_acquire);
    }

    bool allows_audio() const {
        return mtmd_allow_audio.load(std::memory_order_acquire);
    }

    server_queue          queue_tasks;
    server_response       queue_results;
    server_runtime_config runtime_cfg;
    server_thermal_guard  thermal_guard{server_thermal_guard_config{}};

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_context_impl() {
        mtmd_helper_log_set_default(common_log_default_callback, nullptr);
        // Read once after the JNI/init environment is final.  The switch only
        // inserts a synchronization for a live RS ring; it never changes which
        // rollback path is chosen.
        q4_rs_sync = q4diag::env_rs_sync();
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    // Per-instance decode-owner MoE pressure callback invoked at the top of update_slots().
    std::atomic<server_context::moe_pressure_owner_cb_t> moe_pressure_owner_cb{nullptr};

    llama_batch batch {};

    llama_model_ptr model_dft;
    llama_context_ptr ctx_dft;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_speculative_ptr spec;

    // Optional disk-backed LRU session KV snapshot store for long-document / long-chat prefill skip.
    // Guarded by kv_snapshot_mtx so live reconfiguration from host/JNI threads never races
    // shared_ptr reads on the server worker loop.
    mutable std::mutex                       kv_snapshot_mtx;
    std::shared_ptr<llama_kv_snapshot_store> kv_snapshot_store;
    std::shared_ptr<std::atomic<bool>>       kv_snapshot_enabled_flag = std::make_shared<std::atomic<bool>>(false);
    uint32_t                                 kv_snapshot_min_tokens   = k_llama_kv_snapshot_default_min_tokens;
    static constexpr int32_t                 k_kv_snapshot_min_new_tokens_resave = 2048;
    server_context::kv_diag_log_cb_t         kv_diag_log_cb;
    server_context::checkpoint_budget_cb_t   checkpoint_budget_cb;
    mutable std::mutex                       last_request_diag_mtx;
    result_mobi_diagnostics                  last_request_diag;
    std::string                              loaded_residual_proj_path;
    server_deferred_mmproj_config            deferred_mmproj;

    void emit_kv_diag_log(const std::string & line) const {
        server_context::kv_diag_log_cb_t cb;
        {
            std::lock_guard<std::mutex> lock(kv_snapshot_mtx);
            cb = kv_diag_log_cb;
        }
        if (cb && !line.empty()) {
            cb(line.c_str());
        }
    }

    static const char * kv_offload_mode_to_str(int32_t mode) {
        switch (mode) {
            case LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT: return "idle_evict";
            case LLAMA_KV_OFFLOAD_MODE_STREAMING:  return "streaming";
            case LLAMA_KV_OFFLOAD_MODE_NONE:
            default:                               return "resident";
        }
    }

    struct kv_snapshot_handle_state {
        std::shared_ptr<llama_kv_snapshot_store> store;
        bool     enabled    = false;
        bool     propagated = false;
        uint32_t min_tokens = k_llama_kv_snapshot_default_min_tokens;
    };

    kv_snapshot_handle_state inspect_kv_snapshot_state() const {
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

    result_mobi_diagnostics build_slot_diagnostics(
            const server_slot & slot,
            const char        * overflow_override = nullptr) const {
        result_mobi_diagnostics d{};
        d.present = true;

        const int32_t task_tokens = slot.task ? slot.task->n_tokens() : (int32_t) slot.prompt.tokens.size();
        d.prompt_tokens_total = std::max<int32_t>(0, task_tokens);
        d.cached_tokens       = std::max<int32_t>(0, slot.n_prompt_tokens_cache);
        d.eval_tokens         = std::max<int32_t>(0, slot.n_prompt_tokens_processed);
        d.predicted_tokens    = std::max<int32_t>(0, slot.n_decoded);

        d.prefill_ms          = std::max(0.0, slot.t_prompt_processing);
        d.snapshot_restore_ms = std::max(0.0, slot.diag_snapshot_restore_ms);
        d.snapshot_save_ms    = std::max(0.0, slot.diag_snapshot_save_ms);
        d.vision_encode_ms    = std::max(0.0, slot.t_vision_encode);
        d.prompt_eval_ms      = std::max(0.0, d.prefill_ms - d.snapshot_restore_ms - d.vision_encode_ms);
        d.ttft_ms             = slot.diag_ttft_ms > 0.0 ? slot.diag_ttft_ms : d.prefill_ms;
        d.decode_ms           = std::max(0.0, slot.t_token_generation);

        if (d.cached_tokens > 0) {
            if (slot.diag_disk_snapshot_restored) {
                d.prefix_cache_source = "disk_snapshot";
            } else if (slot.diag_loaded_from_ram_prompt_cache) {
                d.prefix_cache_source = "ram_prompt_cache";
            } else {
                d.prefix_cache_source = "ram_slot";
            }
        } else {
            d.prefix_cache_source = "none";
        }

        d.kv_used_tokens         = std::max<int32_t>(0, slot.prompt.n_tokens());
        d.kv_capacity_tokens     = std::max<int32_t>(0, slot.n_ctx);
        d.cache_prompt_requested = slot.task ? slot.task->params.cache_prompt : true;

        if (overflow_override != nullptr) {
            d.kv_overflow = overflow_override;
        } else if (slot.diag_context_shifted) {
            d.kv_overflow = "context_shifted";
        } else if (slot.truncated) {
            d.kv_overflow = "context_limit_truncated";
        } else {
            d.kv_overflow = "none";
        }

        if (ctx_tgt) {
            const auto pstats = llama_context_get_pressure_stats(ctx_tgt);
            d.kv_offload_mode = kv_offload_mode_to_str(pstats.kv_offload_mode);
        }

        const auto snap_state = inspect_kv_snapshot_state();
        d.kv_snap_enabled         = snap_state.enabled;
        d.kv_snap_propagated      = snap_state.propagated;
        d.kv_snap_min_tokens      = snap_state.min_tokens;
        d.kv_snap_restore_status  = slot.diag_kv_snap_restore_status;
        d.kv_snap_restored_tokens = slot.diag_kv_snap_restored_tokens;
        d.kv_snap_save_status     = slot.diag_kv_snap_save_status;
        d.kv_snap_saved_tokens    = slot.diag_kv_snap_saved_tokens;
        d.kv_snap_invalidation    = slot.diag_kv_snap_invalidation;
        if (snap_state.propagated && snap_state.store) {
            const auto st = snap_state.store->stats();
            d.kv_snap_store_hits      = st.hits;
            d.kv_snap_store_misses    = st.misses;
            d.kv_snap_store_saves     = st.saves;
            d.kv_snap_store_evictions = st.evictions;
            d.kv_snap_store_corrupt   = st.corrupt_removed;
        }

        d.slot_kv_reused    = (d.cached_tokens > 0);
        d.slot_reset_forced = slot.diag_slot_reset_forced;
        d.slot_reset_reason = slot.diag_slot_reset_reason;
        return d;
    }

    void record_last_request_diagnostics(const result_mobi_diagnostics & diag) {
        std::lock_guard<std::mutex> lock(last_request_diag_mtx);
        last_request_diag = diag;
    }

    void set_deferred_mmproj(server_deferred_mmproj_config config) {
        deferred_mmproj = std::move(config);
        const bool enabled = !deferred_mmproj.path.empty() || static_cast<bool>(deferred_mmproj.custom_loader);
        deferred_mmproj_configured.store(enabled, std::memory_order_release);
        if (!mtmd_ready.load(std::memory_order_acquire)) {
            const bool allow_img = enabled && deferred_mmproj.allow_image;
            const bool allow_aud = enabled && deferred_mmproj.allow_audio;
            chat_params.allow_image = allow_img;
            chat_params.allow_audio = allow_aud;
            mtmd_allow_image.store(allow_img, std::memory_order_release);
            mtmd_allow_audio.store(allow_aud, std::memory_order_release);
        }
    }

    std::shared_ptr<llama_kv_snapshot_store> acquire_active_kv_snapshot_store(uint32_t * out_min_tokens = nullptr) const {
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

    bool is_kv_snapshot_active() const {
        return acquire_active_kv_snapshot_store() != nullptr;
    }

    llama_kv_snapshot_context_spec build_kv_snapshot_spec() const {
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
        return llama_kv_snapshot_store::make_spec(
            ctx_tgt, model_id, params_base.cache_type_k, params_base.cache_type_v);
    }

    llama_kv_snapshot_context_spec build_kv_snapshot_draft_spec() const {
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
        return llama_kv_snapshot_store::make_spec(
            ctx_dft.get(), model_id,
            dft_type_k,
            dft_type_v);
    }

    bool draft_requires_kv_snapshot(size_t n_tokens) const {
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

    bool draft_state_ready_for_snapshot(const server_slot & slot, size_t n_tokens) const {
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

    bool is_checkpoint_usable(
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
    server_dflash_swa_plan compute_slot_dflash_swa_plan(const server_slot & slot) const {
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
    size_t effective_ram_prefix_tokens(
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

    bool try_restore_kv_snapshot(server_slot & slot, const server_tokens & input_tokens) {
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
                slot.kv_snapshot_saved_tokens     = loaded_tokens.size();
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
            slot.kv_snapshot_saved_tokens = 0;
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

    void try_create_post_prefill_checkpoint(server_slot & slot) {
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

    void try_save_kv_snapshot_prefix(server_slot & slot, int32_t n_prefix) {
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
        if (snap_store->has_snapshot(key, spec, save_dft ? &dft_spec : nullptr, require_dft)) {
            slot.kv_snapshot_saved_tokens = std::max(slot.kv_snapshot_saved_tokens, (size_t) n_prefix);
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
            slot.kv_snapshot_saved_tokens  = std::max(slot.kv_snapshot_saved_tokens, (size_t) n_prefix);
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

    void try_save_kv_snapshot_after_prefill(server_slot & slot) {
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
        // Reset tracked watermark if the active prefix diverged/shrank before the last saved snapshot.
        if (slot.kv_snapshot_saved_tokens > (size_t) std::max<int32_t>(0, slot.n_prompt_tokens_cache)) {
            slot.kv_snapshot_saved_tokens = 0;
        }
        // Save immediately the first time a conversation crosses min_tokens (even if built
        // across multiple smaller turns), then refresh whenever cumulative new tokens reach the threshold.
        if (slot.kv_snapshot_saved_tokens > 0 &&
            raw_prompt.size() < slot.kv_snapshot_saved_tokens + k_kv_snapshot_min_new_tokens_resave) {
            set_skip("skip_resave_delta");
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
            slot.kv_snapshot_saved_tokens = raw_prompt.size();
            set_skip("already_present");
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
            slot.kv_snapshot_saved_tokens  = raw_prompt.size();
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

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa = 0;
    int32_t n_swa_sink = 0;

    // Non-zero when the draft model has active SWA (all-SWA or interleaved) and draft swa_full is off.
    int32_t dft_n_swa_active = 0;
    // Non-zero when the draft model is pure standard-SWA across all layers (e.g. DFlash2 SWA=2048)
    // and swa_full is off, enabling 100%-lossless SWA-masked prefix skip during prompt prefill.
    int32_t dft_all_swa = 0;
    // Non-zero whenever the draft model uses standard SWA attention sinks (all-SWA or interleaved)
    // and swa_full is off, protecting sink positions during context shift, cache reuse, and rollback.
    int32_t dft_swa_sink = 0;
    // Effective swa_full and ctx_type captured at draft context init (before params_base.swa_full
    // may be cleared for non-SWA target models).
    bool               dft_swa_full = false;
    llama_context_type dft_ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    ggml_type          dft_type_k   = GGML_TYPE_F16;
    ggml_type          dft_type_v   = GGML_TYPE_F16;
    bool               dft_is_dflash_non_a4 = false;
    bool               dft_is_dspine        = false;
    bool               dft_is_feature_draft = false;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;
    int slots_debug = 0;
    int n_empty_consecutive = 0;

    // debug.mobiinfer.q4_rs_sync -> LLAMA_Q4_RS_SYNC.  Diagnostic only.
    bool q4_rs_sync = false;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_metrics metrics;

    json json_ui_settings = json::object();    // Primary: new name
    json json_webui_settings = json::object();    // Deprecated: use json_ui_settings instead (kept for compat)

    // Necessary similarity of prompt for slot selection
    float slot_prompt_similarity = 0.0f;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;
    bool kv_trim_pending = false;

    bool are_all_slots_idle() const {
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                return false;
            }
        }
        return true;
    }

    void maybe_trim_kv_memory() {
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

    void destroy() {
        spec.reset();
        ctx_dft.reset();
        model_dft.reset();
        dft_n_swa_active = 0;
        dft_all_swa = 0;
        dft_swa_sink = 0;
        dft_swa_full = false;
        dft_ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
        dft_type_k = GGML_TYPE_F16;
        dft_type_v = GGML_TYPE_F16;
        dft_is_dflash_non_a4 = false;
        dft_is_dspine = false;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;
        kv_trim_pending = false;

        mtmd_free(mctx);
        mctx = nullptr;
        mctx_atomic.store(nullptr, std::memory_order_release);
        mtmd_ready.store(false, std::memory_order_release);
        batch_pos_cap_mult = 1;

        llama_batch_free(batch);
    }

    // Clear cached slot prompts/checkpoints after an unrecoverable idle-evict
    // restore failure (or unexpected eviction) so active/next turns re-prefill
    // cleanly from pos 0 instead of hitting pos_min == -1.
    void invalidate_all_slots_kv(const char * reason, bool clear_tgt, bool clear_dft) {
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
    bool ensure_kv_resident_for_server(const char * caller) {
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

    void slot_save_and_clear(server_slot & slot) {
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

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool mmproj_load_failed = false;

    bool load_model(common_params & params, std::chrono::steady_clock::time_point mmproj_retry_until = {}) {
        bool is_resume = sleeping;
        mmproj_load_failed = false;
        kv_trim_pending = false;

        SRV_INF("loading model '%s'\n", params.model.path.c_str());

        runtime_cfg = server_runtime_config::from_env();
        thermal_guard.set_config(server_thermal_guard_config::from_runtime_config(runtime_cfg));
        if (const std::string summary = runtime_cfg.format_summary(); !summary.empty()) {
            SRV_INF("[server-cfg] %s\n", summary.c_str());
        }

        params_base = params;

        // Auto-detect CLSM-DFlash / DSpine2 draft GGUFs before creating ctx_tgt so
        // llama-server --model <target> --model-draft <clsm.gguf> works out of the box
        // with draft-dspine, default n_max=6 (m=7 verify rows matching MoE
        // window_max_rows=7), and properly sized target recurrent rollback snapshots
        // (n_rs_seq == n_max) even when --spec-type draft-dspine / --spec-draft-n-max
        // are omitted. Explicit --spec-draft-n-max 7 still overrides up to block_size - 1.
        if (params_base.speculative.has_dft()) {
            const std::string & dft_path = params_base.speculative.draft.mparams.path;
            gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
            gguf_context * dft_gguf = gguf_init_from_file(dft_path.c_str(), gparams);
            if (dft_gguf != nullptr) {
                const int64_t arch_kid = gguf_find_key(dft_gguf, "general.architecture");
                if (arch_kid >= 0 && gguf_get_kv_type(dft_gguf, arch_kid) == GGUF_TYPE_STRING) {
                    const char * dft_arch = gguf_get_val_str(dft_gguf, arch_kid);
                    if (dft_arch != nullptr && std::strcmp(dft_arch, "dspine") == 0) {
                        const bool has_explicit_spec = std::any_of(
                            params_base.speculative.types.begin(),
                            params_base.speculative.types.end(),
                            [](common_speculative_type t) { return t != COMMON_SPECULATIVE_TYPE_NONE; });
                        if (!has_explicit_spec) {
                            params_base.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE };
                        }
                        if (!params_base.speculative.draft.n_max_explicit) {
                            uint32_t block_size = 8;
                            const int64_t bs_kid = gguf_find_key(dft_gguf, "dspine.block_size");
                            if (bs_kid >= 0 && gguf_get_kv_type(dft_gguf, bs_kid) == GGUF_TYPE_UINT32) {
                                const uint32_t bs = gguf_get_val_u32(dft_gguf, bs_kid);
                                if (bs >= 2) {
                                    block_size = bs;
                                }
                            }
                            params_base.speculative.draft.n_max = std::min<int32_t>((int32_t) (block_size - 1), 6);
                        }
                        SRV_INF("auto-configured CLSM-DFlash/DSpine2 draft '%s' (spec_type=%s, n_max=%d, n_rs_seq=%u)\n",
                                dft_path.c_str(),
                                common_speculative_type_name_str(params_base.speculative.types).c_str(),
                                params_base.speculative.draft.n_max,
                                params_base.speculative.need_n_rs_seq());
                    }
                }
                gguf_free(dft_gguf);
            }
        }

        std::string & mmproj_path = params_base.mmproj.path;
        bool has_mmproj = !mmproj_path.empty();
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.media_marker     = get_media_marker();
        }

        // optionally get the memory usage of mmproj
        if (has_mmproj && params_base.fit_params) {
            auto mmproj_mem = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_INF("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB\n", total / (1024.0 * 1024.0));
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // optionally reserve VRAM for the draft / MTP context before fitting the target model
        if (params_base.fit_params) {
            const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                            params_base.speculative.types.end(),
                                            COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
            const bool has_draft = params_base.speculative.has_dft();

            if (has_draft || spec_mtp) {
                common_params params_dft = params_base;
                bool measure_model_bytes = true;

                if (has_draft) {
                    const auto & params_spec = params_base.speculative.draft;
                    params_dft.devices               = params_spec.devices;
                    params_dft.model                 = params_spec.mparams;
                    params_dft.n_gpu_layers          = params_spec.n_gpu_layers;
                    params_dft.cache_type_k          = params_spec.cache_type_k;
                    params_dft.cache_type_v          = params_spec.cache_type_v;
                    params_dft.tensor_buft_overrides = params_spec.tensor_buft_overrides;

                    // draft models (DFlash/DSpark/EAGLE3) are dense, not the qwen35moe target
                    params_dft.moe_experts.clear();
                    params_dft.moe_slot_bank = 0;
                    params_dft.moe_k_prefill = 0;
                    params_dft.moe_k_decode  = 0;
                    params_dft.moe_k_decode_cycle.clear();
                    params_dft.moe_k_decode_schedule.clear();
                } else {
                    // MTP draft context lives on the target model, only context+compute are new
                    measure_model_bytes = false;
                }

                auto mparams_dft = common_model_params_to_llama(params_dft);
                auto cparams_dft = common_context_params_to_llama(params_dft);
                // Cap draft batch/ubatch to 128 (or max(32, n_seq_max * (n_max + 1)) for non-A4 DFlash)
                // so large target prefill ubatches (288/512/1024) do not waste HTP compute buffer.
                const bool fit_dflash_non_a4 =
                    !params_base.speculative.a4_selected() &&
                    std::find(params_base.speculative.types.begin(),
                              params_base.speculative.types.end(),
                              COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params_base.speculative.types.end();
                const bool fit_dspine =
                    std::find(params_base.speculative.types.begin(),
                              params_base.speculative.types.end(),
                              COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE) != params_base.speculative.types.end();
                const uint64_t fit_dft_n_par = std::max<uint32_t>(1u, cparams_dft.n_seq_max);
                const uint64_t fit_dft_block = (uint64_t) std::max<int32_t>(1, params_base.speculative.draft.n_max) + 1u;
                const uint32_t fit_dft_cap = fit_dspine
                    ? (uint32_t) std::min<uint64_t>(32u, std::max<uint64_t>(8u, fit_dft_block))
                    : (fit_dflash_non_a4
                        ? (uint32_t) std::min<uint64_t>(128u, std::max<uint64_t>(32u, fit_dft_n_par * fit_dft_block))
                        : 128u);
                if (cparams_dft.n_ubatch > fit_dft_cap) {
                    cparams_dft.n_ubatch = fit_dft_cap;
                }
                if (cparams_dft.n_batch > fit_dft_cap) {
                    cparams_dft.n_batch = fit_dft_cap;
                }
                if (spec_mtp) {
                    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
                    cparams_dft.type_k   = params_base.speculative.draft.cache_type_k;
                    cparams_dft.type_v   = params_base.speculative.draft.cache_type_v;
                }
                cparams_dft.n_rs_seq = 0;

                std::vector<ggml_backend_dev_t> devs;
                uint32_t hp_ngl = 0;
                uint32_t hp_nct = 0;
                uint32_t hp_nex = 0;
                try {
                    auto dmd = common_get_device_memory_data(
                        params_dft.model.path.c_str(), &mparams_dft, &cparams_dft,
                        devs, hp_ngl, hp_nct, hp_nex, GGML_LOG_LEVEL_ERROR);

                    GGML_ASSERT(!params_base.fit_params_target.empty());
                    size_t total = 0;

                    std::vector<ggml_backend_dev_t> tgt_devices = params.devices;

                    if (tgt_devices.empty()) {
                        for(size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                           tgt_devices.push_back(ggml_backend_dev_get(i));
                        }
                    }

                    for (size_t j = 0; j < devs.size(); ++j) {
                        const size_t bytes =
                            (measure_model_bytes ? dmd[j].mb.model : 0) +
                            dmd[j].mb.context +
                            dmd[j].mb.compute;
                        total += bytes;
                        for (size_t i = 0; i < tgt_devices.size(); i++) {
                            if (tgt_devices[i] == devs[j]) {
                                SRV_DBG("[spec] adding %.2f MiB to fit_params_target for device %s\n",
                                        bytes / (1024.0 * 1024.0), ggml_backend_dev_name(devs[j]));
                                params_base.fit_params_target[i] += bytes;
                                break;
                            }
                        }
                    }
                    SRV_INF("[spec] estimated memory usage of %s is %.2f MiB\n",
                            has_draft ? "draft model" : "MTP context",
                            total / (1024.0 * 1024.0));
                } catch (const std::exception & e) {
                    SRV_ERR("[spec] failed to measure %s memory: %s\n",
                            has_draft ? "draft model" : "MTP context", e.what());
                }
            }
        }

        llama_init = common_init_from_params(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }
        if (llama_model_has_residual_proj(model_tgt) && !params_base.residual_proj_path.empty()) {
            loaded_residual_proj_path = params_base.residual_proj_path;
        } else {
            loaded_residual_proj_path.clear();
        }

        // A model can load while its first context still fails (e.g. an MoE slot-bank
        // configuration rejected during llama_context construction). Dereferencing the
        // null context here would crash instead of reporting the load error.
        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create context, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (params_base.speculative.has_dft()) {
            // TODO speculative: move to common/speculative.cpp?
            const auto & params_spec = params_base.speculative.draft;

            SRV_INF("loading draft model '%s'\n", params_spec.mparams.path.c_str());

            auto params_dft = params_base;

            params_dft.devices      = params_spec.devices;
            params_dft.model        = params_spec.mparams;
            params_dft.n_gpu_layers = params_spec.n_gpu_layers;
            params_dft.cache_type_k = params_spec.cache_type_k;
            params_dft.cache_type_v = params_spec.cache_type_v;

            if (params_spec.cpuparams.n_threads > 0) {
                params_dft.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
                params_dft.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
            }

            params_dft.tensor_buft_overrides = params_spec.tensor_buft_overrides;

            // draft models (DFlash/DSpark/EAGLE3) are dense, not the qwen35moe target;
            // inheriting --moe-experts would try to open the target expert bank on the draft GGUF
            params_dft.moe_experts.clear();
            params_dft.moe_slot_bank = 0;
            params_dft.moe_k_prefill = 0;
            params_dft.moe_k_decode  = 0;
            params_dft.moe_k_decode_cycle.clear();
            params_dft.moe_k_decode_schedule.clear();

            auto mparams_dft = common_model_params_to_llama(params_dft);

            model_dft.reset(llama_model_load_from_file(params_dft.model.path.c_str(), mparams_dft));
            if (model_dft == nullptr) {
                SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                return false;
            }

            try {
                common_speculative_validate_a4_models(params_base.speculative, model_tgt, model_dft.get());
            } catch (const std::exception & e) {
                SRV_ERR("A4 draft/target model pairing rejected: %s\n", e.what());
                return false;
            }

            auto cparams = common_context_params_to_llama(params_dft);
            // A4 reads the draft pre-norm channel per token; any pooling mode other than NONE
            // makes llama_context skip that readback and leave stale/zero bytes in the buffer.
            if (params_base.speculative.a4_selected()) {
                cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
            }

            const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                            params_base.speculative.types.end(),
                                            COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
            if (spec_mtp) {
                cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            }

            // note: for small models maybe we can set this to the maximum possible draft from all speculative types
            //       the extra memory for small models is likely negligible?
            cparams.n_rs_seq = 0;
            const bool is_dflash_non_a4 =
                !params_base.speculative.a4_selected() &&
                std::find(params_base.speculative.types.begin(),
                          params_base.speculative.types.end(),
                          COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params_base.speculative.types.end();
            const bool is_dspine_draft = llama_model_is_dspine(model_dft.get());
            const uint64_t dft_n_par = std::max<uint32_t>(1u, cparams.n_seq_max);
            const uint64_t dft_block = (uint64_t) std::max<int32_t>(1, params_base.speculative.draft.n_max) + 1u;
            const uint32_t dft_min_cap = (uint32_t) std::min<uint64_t>(
                128u, std::max<uint64_t>(32u, dft_n_par * dft_block));
            const uint32_t dft_ubatch_cap = is_dspine_draft
                ? (uint32_t) std::min<uint64_t>(32u, std::max<uint64_t>(8u, dft_block))
                : (is_dflash_non_a4 ? dft_min_cap : 128u);
            if (cparams.n_ubatch > dft_ubatch_cap) {
                cparams.n_ubatch = dft_ubatch_cap;
            }
            if (cparams.n_batch > dft_ubatch_cap) {
                cparams.n_batch = dft_ubatch_cap;
            }
            // Protect draft context at ultra-long target contexts (64K-128K):
            // - Never exceed the draft model's native n_ctx_train.
            // - Non-SWA drafts (e.g. DSpark / simple draft) scale linearly with context
            //   (at 32K: 85 MiB Q8_0 / 160 MiB F16 for 5L MiniCPM5 DSpark, or 170/320 MiB
            //   for 512-dim); cap their per-slot context at 32K (or LLAMA_DRAFT_MAX_CTX)
            //   so speculative decoding smoothly falls back to lossless target decoding
            //   past the safe ceiling. SWA drafts (e.g. Qwen4 DFlash2 with n_swa=2048)
            //   keep a constant ~11 MiB KV cache and stay full.
            {
                const uint32_t dft_n_ctx_train = (uint32_t) llama_model_n_ctx_train(model_dft.get());
                const bool dft_has_swa = llama_model_n_swa(model_dft.get()) > 0 && !cparams.swa_full;
                const uint32_t n_par = std::max<uint32_t>(1u, cparams.n_seq_max);
                uint32_t dft_slot_ctx = cparams.n_ctx > 0 ? (cparams.n_ctx / n_par) : 0;
                uint32_t dft_cap = dft_slot_ctx;
                if (dft_n_ctx_train > 0 && dft_cap > dft_n_ctx_train) {
                    dft_cap = dft_n_ctx_train;
                }
                if (!dft_has_swa && dft_cap > 32768u) {
                    dft_cap = std::min(dft_cap, runtime_cfg.draft_max_ctx);
                }
                if (dft_cap > 0 && dft_cap < dft_slot_ctx) {
                    SRV_INF("capping draft context size %u -> %u per slot (n_ctx_train=%u, swa=%d); "
                            "speculative decoding will auto-fallback past draft limit\n",
                            dft_slot_ctx, dft_cap, dft_n_ctx_train, dft_has_swa ? 1 : 0);
                    cparams.n_ctx = dft_cap * n_par;
                    dft_slot_ctx = dft_cap;
                }

                // Auto-enable Hadamard-rotated Q8_0 draft KV for wide-SWA DFlash drafts
                // (n_swa >= 8192 when effective per-slot context >= 8192) when target KV is Q8_0
                // and -ctkd/-ctvd were not explicitly overridden. Narrow SWA (<= 4096) stays F16.
                const int32_t eff_dft_n_swa = !cparams.swa_full ? llama_model_n_swa(model_dft.get()) : 0;
                char dft_arch_buf[64] = {};
                const bool is_dflash_arch =
                    llama_model_meta_val_str(model_dft.get(), "general.architecture", dft_arch_buf, sizeof(dft_arch_buf)) > 0 &&
                    std::strcmp(dft_arch_buf, "dflash") == 0;
                uint32_t dft_head_k = 0;
                uint32_t dft_head_v = 0;
                if (is_dflash_arch) {
                    const int32_t n_embd_d = llama_model_n_embd(model_dft.get());
                    const int32_t n_head_d = llama_model_n_head(model_dft.get());
                    const uint32_t default_head = (n_embd_d > 0 && n_head_d > 0)
                        ? static_cast<uint32_t>(n_embd_d / n_head_d)
                        : 0u;
                    auto parse_meta_u32 = [&](const char * key, uint32_t fallback) -> uint32_t {
                        char vbuf[32] = {};
                        if (llama_model_meta_val_str(model_dft.get(), key, vbuf, sizeof(vbuf)) > 0) {
                            char * end = nullptr;
                            const long long v = std::strtoll(vbuf, &end, 10);
                            if (end != vbuf && *end == '\0' && v > 0 && v <= 65536) {
                                return static_cast<uint32_t>(v);
                            }
                        }
                        return fallback;
                    };
                    dft_head_k = parse_meta_u32("dflash.attention.key_length", default_head);
                    dft_head_v = parse_meta_u32("dflash.attention.value_length", default_head);
                }
                const uint32_t eff_dft_slot_ctx = dft_slot_ctx > 0 ? dft_slot_ctx : (dft_n_ctx_train / n_par);
                if (server_dflash_should_auto_q8_draft_kv(
                        is_dflash_arch, eff_dft_n_swa, eff_dft_slot_ctx,
                        params_base.cache_type_k, params_base.cache_type_v,
                        params_spec.cache_type_k_explicit, params_spec.cache_type_v_explicit,
                        cparams.type_k, cparams.type_v,
                        dft_head_k, dft_head_v)) {
                    cparams.type_k = GGML_TYPE_Q8_0;
                    cparams.type_v = GGML_TYPE_Q8_0;
                    SRV_INF("auto-enabling Hadamard-rotated Q8_0 draft KV for wide-SWA draft "
                            "(n_swa=%d, slot_ctx=%u, head_k=%u, head_v=%u)\n",
                            eff_dft_n_swa, eff_dft_slot_ctx, dft_head_k, dft_head_v);
                }
            }
            // a DFlash/DSpark draft ships no token embedding or lm head of its own and reads both
            // from the target model through this link
            cparams.ctx_other = ctx_tgt;
            ctx_dft.reset(llama_init_from_model(model_dft.get(), cparams));
            if (ctx_dft == nullptr) {
                SRV_ERR("%s", "failed to create draft context\n");
                return false;
            }

            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft.get());
            dft_is_dflash_non_a4 = is_dflash_non_a4;
            dft_is_dspine = llama_model_is_dspine(model_dft.get());
            dft_swa_full = cparams.swa_full;
            dft_ctx_type = cparams.ctx_type;
            dft_type_k   = cparams.type_k;
            dft_type_v   = cparams.type_v;
            dft_is_feature_draft =
                dft_is_dspine ||
                std::find(params_base.speculative.types.begin(),
                          params_base.speculative.types.end(),
                          COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params_base.speculative.types.end() ||
                std::find(params_base.speculative.types.begin(),
                          params_base.speculative.types.end(),
                          COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params_base.speculative.types.end() ||
                std::find(params_base.speculative.types.begin(),
                          params_base.speculative.types.end(),
                          COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE) != params_base.speculative.types.end();
            const int32_t dft_n_swa = !cparams.swa_full ? llama_model_n_swa(model_dft.get()) : 0;
            dft_n_swa_active = dft_n_swa;
            dft_all_swa = (dft_n_swa > 0 && llama_model_is_all_swa(model_dft.get()))
                ? dft_n_swa
                : 0;
            dft_swa_sink = dft_n_swa > 0
                ? llama_model_n_swa_sink(model_dft.get())
                : 0;
            if (dft_swa_sink < 0 || dft_swa_sink >= dft_n_swa) {
                dft_swa_sink = 0;
            }

            params_base.speculative.draft.ctx_tgt = ctx_tgt;
            params_base.speculative.draft.ctx_dft = ctx_dft.get();
        } else if (std::find(params_base.speculative.types.begin(), params_base.speculative.types.end(),
                             COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end()) {
            SRV_INF("creating MTP draft context against the target model '%s'\n",
                    params_base.model.path.c_str());

            auto cparams_mtp = common_context_params_to_llama(params_base);
            cparams_mtp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            cparams_mtp.type_k   = params_base.speculative.draft.cache_type_k;
            cparams_mtp.type_v   = params_base.speculative.draft.cache_type_v;
            cparams_mtp.n_rs_seq = 0;

            ctx_dft.reset(llama_init_from_model(model_tgt, cparams_mtp));
            if (ctx_dft == nullptr) {
                SRV_ERR("%s", "failed to create MTP context\n");
                return false;
            }

            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft.get());
            dft_is_dflash_non_a4 = false;
            dft_is_dspine = false;
            dft_swa_full = cparams_mtp.swa_full;
            dft_ctx_type = cparams_mtp.ctx_type;
            dft_type_k   = cparams_mtp.type_k;
            dft_type_v   = cparams_mtp.type_v;
            dft_n_swa_active = 0;
            dft_is_feature_draft = false;
            dft_all_swa = 0;
            dft_swa_sink = 0;

            params_base.speculative.draft.ctx_tgt = ctx_tgt;
            params_base.speculative.draft.ctx_dft = ctx_dft.get();
        }

        if (has_mmproj) {
            if (!is_resume) {
                mtmd_helper_log_set_default(common_log_default_callback, nullptr);
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr && mparams.use_gpu && std::chrono::steady_clock::now() < mmproj_retry_until) {
                SRV_WRN("%s\n", "retrying multimodal projector on CPU with the loaded text and draft models");
                mparams.use_gpu = false;
                mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
                if (mctx != nullptr) {
                    params_base.mmproj_use_gpu = false;
                    params.mmproj_use_gpu = false;
                }
            }
            if (mctx == nullptr) {
                mmproj_load_failed = true;
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            mctx_atomic.store(mctx, std::memory_order_release);
            mtmd_allow_image.store(mtmd_support_vision(mctx), std::memory_order_release);
            mtmd_allow_audio.store(mtmd_support_audio(mctx), std::memory_order_release);
            mtmd_ready.store(true, std::memory_order_release);

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);
        n_swa_sink = n_swa > 0 ? llama_model_n_swa_sink(model_tgt) : 0;
        if (n_swa_sink < 0 || n_swa_sink >= n_swa) {
            n_swa_sink = 0;
        }

        // Necessary similarity of prompt for slot selection
        slot_prompt_similarity = params_base.slot_prompt_similarity;

        // setup slots
        SRV_INF("initializing slots, n_slots = %d\n", params_base.n_parallel);

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        int n_ctx_slot = llama_n_ctx_seq(ctx_tgt);
        if (n_ctx_slot > n_ctx_train) {
            SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n", n_ctx_slot, n_ctx_train);
            n_ctx_slot = n_ctx_train;
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_WRN("%s", "speculative decoding will use checkpoints\n");
        }

        // Qwen4 diagnostic (debug.mobiinfer.q4_force_ckpt=1):
        // force the target checkpoint path even when RS rollback is available.
        // This separates ring/snapshot state from kernel/graph behaviour.
        const bool q4_force_ckpt = q4diag::env_force_ckpt();
        if (q4_force_ckpt) {
            SRV_INF("%s", "Qwen4 diagnostic: force target checkpoints (LLAMA_Q4_FORCE_CKPT=1)\n");
        }

        // Qwen4 diagnostic (debug.mobiinfer.q4_rs_sync=1): add the per-cycle
        // target synchronization that the RS=0/checkpoint path gets implicitly
        // from update_tgt()/load_tgt().  It is a no-op when n_rs_seq == 0.
        if (q4_rs_sync) {
            SRV_INF("Qwen4 diagnostic: RS sync enabled (LLAMA_Q4_RS_SYNC=1, n_rs_seq=%u; "
                    "synchronize after each target decode)\n", llama_n_rs_seq(ctx_tgt));
        }

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // G2-A4 (draft-pool) prototype: the pool ids live in the draft context and assume a
        // single drafting sequence. Refuse multi-slot servers here instead of aborting in the
        // middle of a decode.
        // TODO(G2-A4): per-seq pool slots + multi-sequence aux grouping.
        const bool a4_pool_arm = params_base.speculative.a4_selected();
        if (a4_pool_arm && params_base.n_parallel != 1) {
            SRV_ERR("G2-A4 (--spec-pool-size %d) currently supports --parallel 1 only (n_parallel = %d) - "
                    "disabling speculative decoding\n", (int) params_base.speculative.draft.pool_size,
                    (int) params_base.n_parallel);
        }

        if (!is_resume) {
            // q4-rs-probe (experimental, default off): run the rollback logits
            // matrix on this target context before speculative state is created
            // and before start_loop().  The probe restores seq 0 before
            // returning; failures never fail model loading.
            q4_rs_probe_run(model_tgt, ctx_tgt, params_base.model.path.c_str());
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO && !(a4_pool_arm && params_base.n_parallel != 1)) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
            }
        }

        if (spec) {
            SRV_INF("%s", "speculative decoding context initialized\n");
            if (model_dft) {
                llama_model_compact_draft_vocab(model_dft.get());
            }
        } else {
            ctx_dft.reset();
            dft_n_swa_active = 0;
            dft_all_swa = 0;
            dft_swa_sink = 0;
            dft_swa_full = false;
            dft_ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
            dft_type_k   = GGML_TYPE_F16;
            dft_type_v   = GGML_TYPE_F16;
            dft_is_dflash_non_a4 = false;
            dft_is_dspine = false;
            dft_is_feature_draft = false;
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft.get();
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot;

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            SLT_INF(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                kv_trim_pending = true;
                queue_tasks.pop_deferred_task(id_slot);
            };

            slot.reset();
        }

        trace = runtime_cfg.trace;
        if (trace) {
            SRV_WRN("LLAMA_TRACE = %d\n", trace);
        }

        slots_debug = runtime_cfg.slots_debug;
        if (slots_debug) {
            SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            batch_cap = std::max(n_batch, params_base.n_parallel);
            // 分配 embd 缓冲：路线 A 会把「文本 + 图像」整段当 embedding 送（见
            // prefill_media_embd_batch）。纯文本批次仍走 token 路径，不碰这块缓冲。
            // 代价 = batch_cap × n_embd × 4 字节。
            batch = llama_batch_init(batch_cap, llama_model_n_embd(model_tgt), 1);

            // llama_batch_init() 在 embd != 0 时**不分配 token 缓冲**（两者二选一），
            // 但服务器的正常解码走的正是 token 路径，所以这里把 token 缓冲补上。
            // 两段内存不会同时被使用：路线 A 的 embedding 批次不看 token，普通批次不看 embd。
            batch.token = (llama_token *) malloc(sizeof(llama_token) * (size_t) batch_cap);

            // llama_batch_init() 只按 n_tokens 分配 pos，但 M-RoPE 的 **embedding** 批次
            // 每个 token 要 n_pos_per_embd 个位置（见 llama-batch.cpp 的 ubatch_add：
            // 源偏移 = j*n_tokens）。路线 A 正好用得到，所以这里按 n_tokens*n_pos_per_embd
            // 重新分配。（mtmd-helper 的 decode_embd_batch 也是自己另开 pos 数组，同理。）
            const int32_t n_pos_per_embd = (mctx != nullptr) ? 4 : 1;
            batch_pos_cap_mult = 1;
            if (n_pos_per_embd > 1) {
                free(batch.pos);
                batch.pos = (llama_pos *) malloc(sizeof(llama_pos) * (size_t) batch_cap * n_pos_per_embd);
                batch_pos_cap_mult = n_pos_per_embd;
            }
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_INF("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_INF("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_INF("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
        } else {
            SRV_INF("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        SRV_INF("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_INF("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_INF("%s", "context checkpoints disabled\n");
        }

        if (!params_base.model_alias.empty()) {
            // backward compat: use first alias as model name
            model_name = *params_base.model_alias.begin();
        } else if (!params_base.model.name.empty()) {
            model_name = params_base.model.name;
        } else {
            // fallback: derive model name from file name
            auto model_path = std::filesystem::path(params_base.model.path);
            model_name = model_path.filename().string();
        }

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task) {
            process_single_task(std::move(task));
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (!params_base.kv_unified) {
                SRV_WRN("%s", "--cache-idle-slots requires --kv-unified, disabling\n");
                params_base.cache_idle_slots = false;
            } else if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                SRV_INF("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        // populate UI settings (from either new ui_config_json or deprecated webui_config_json)
        {
            const std::string & cfg = !params_base.ui_config_json.empty()
                ? params_base.ui_config_json
                : params_base.webui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                    json_webui_settings = json_settings; // deprecated: keep in sync
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                LOG_INF("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            // thinking is enabled if:
            // 1. It's not explicitly disabled via --reasoning off
            // 2. The chat template supports it
            const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
            const bool enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
            SRV_INF("%s: chat template, thinking = %d\n", __func__, enable_thinking);

            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mctx ? mtmd_support_vision(mctx) : false,
                /* allow_audio           */ mctx ? mtmd_support_audio (mctx) : false,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* force_pure_content    */ params_base.force_pure_content_parser
            };
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_available_slot(const server_task & task) {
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
    bool try_clear_idle_slots() {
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

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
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

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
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

    bool process_token(completion_token_output & result, server_slot & slot) {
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
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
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

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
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

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            record_last_request_diagnostics(build_slot_diagnostics(slot, "exceed_context_error"));
        }
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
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
    bool check_no_mtmd(const int id_task) {
        if (mctx) {
            send_error(id_task, "This feature is not supported by multimodal", ERROR_TYPE_NOT_SUPPORTED);
            return false;
        }
        return true;
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress,
                               int32_t prompt_processed = -1) {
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
            res->content = tkn.text_to_send;
            res->tokens  = { tkn.tok };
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

    int32_t decode_batch_with_prompt_progress(const llama_batch & batch_view, bool prompt) {
        const auto decode_without_progress = [&]() {
            return slots.size() == 1
                ? llama_decode_with_phase(ctx_tgt, batch_view, prompt)
                : llama_decode(ctx_tgt, batch_view);
        };
        // Long contexts can lower the actual microbatch size below the
        // configured llama_n_ubatch(). Let decode report its real boundaries.
        if ((slots.size() == 1 && !prompt) || batch_view.n_tokens != batch.n_tokens || batch_view.n_tokens <= 1 ||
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

    void send_final_response(server_slot & slot) {
        q4trace::summary("final_response");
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

    void send_embedding(const server_slot & slot, const llama_batch & batch) {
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

    void send_rerank(const server_slot & slot, const llama_batch & batch) {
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
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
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
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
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

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    bool create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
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

    void process_single_task(server_task && task) {
        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                {
                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_slot = task.id_slot;
                    const int id_task = task.id;

                    server_slot * slot = id_slot != -1 ? get_slot_by_id(id_slot) : get_available_slot(task);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        std::vector<server_slot *> child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    if (params_base.cache_idle_slots) {
                        for (auto & s : slots) {
                            if (!s.is_processing()) {
                                slot_save_and_clear(s);
                            }
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            if (slot.is_processing()) {
                                record_last_request_diagnostics(build_slot_diagnostics(slot));
                            }
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    json slots_data = json::array();

                    int n_idle_slots       = 0;
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        json slot_data = slot.to_json(slots_debug == 0);

                        if (slot.is_processing()) {
                            n_processing_slots++;
                        } else {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot_data);
                    }
                    SRV_DBG("n_idle_slots = %d, n_processing_slots = %d\n", n_idle_slots, n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->slots_data          = std::move(slots_data);
                    res->n_idle_slots        = n_idle_slots;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->t_start             = metrics.t_start;

                    res->n_prompt_tokens_processed_total = metrics.n_prompt_tokens_processed_total;
                    res->t_prompt_processing_total       = metrics.t_prompt_processing_total;
                    res->n_tokens_predicted_total        = metrics.n_tokens_predicted_total;
                    res->t_tokens_generation_total       = metrics.t_tokens_generation_total;

                    res->n_tokens_max = metrics.n_tokens_max;

                    res->n_prompt_tokens_processed = metrics.n_prompt_tokens_processed;
                    res->t_prompt_processing       = metrics.t_prompt_processing;
                    res->n_tokens_predicted        = metrics.n_tokens_predicted;
                    res->t_tokens_generation       = metrics.t_tokens_generation;

                    res->n_decode_total          = metrics.n_decode_total;
                    res->n_busy_slots_total      = metrics.n_busy_slots_total;

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    if (!check_no_mtmd(task.id)) {
                        break;
                    }

                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (!ensure_kv_resident_for_server("slot_save")) {
                        send_error(task, "Unable to save slot: failed to restore idle-offloaded KV cache", ERROR_TYPE_SERVER);
                        break;
                    }

                    const size_t token_count = slot->prompt.tokens.size();
                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    const llama_tokens & tokens = slot->prompt.tokens.get_tokens();
                    const size_t nwrite = llama_state_seq_save_file(ctx_tgt, filepath.c_str(), slot->id, tokens.data(), token_count);
                    if (nwrite > 0 && ctx_dft) {
                        const std::string dft_path = filepath + ".dft";
                        const bool dft_has_mem = !dft_is_dspine && llama_get_memory(ctx_dft.get()) != nullptr;
                        if (dft_has_mem) {
                            const size_t dft_nwrite = llama_state_seq_save_file(
                                    ctx_dft.get(), dft_path.c_str(), slot->id, tokens.data(), token_count);
                            if (dft_nwrite == 0) {
                                std::remove(dft_path.c_str());
                            }
                        } else {
                            std::remove(dft_path.c_str());
                        }
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = token_count;
                    res->n_bytes  = nwrite;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    if (!check_no_mtmd(task.id)) break;
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // If other slots hold cached prompts under IDLE_EVICT, restore them first
                    // (or cleanly reset stale slots if restore fails) before overwriting this slot.
                    (void) ensure_kv_resident_for_server("slot_restore");

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    // Clear any prior KV / indexer / recurrent / draft state on this slot BEFORE
                    // loading the snapshot so dirty cells or non-zero ring heads from a previous
                    // conversation (e.g. an in-session New Chat under paged KV) can never linger
                    // alongside restored prefix cells.
                    if (slots.size() == 1) {
                        llama_memory_clear(llama_get_memory(ctx_tgt), true);
                        if (ctx_dft) {
                            llama_memory_clear(llama_get_memory(ctx_dft.get()), true);
                        }
                    } else {
                        common_context_seq_rm(ctx_tgt, slot->id, -1, -1);
                        if (ctx_dft) {
                            common_context_seq_rm(ctx_dft.get(), slot->id, -1, -1);
                        }
                    }

                    llama_tokens tokens;
                    tokens.resize(slot->n_ctx);
                    size_t token_count = 0;
                    size_t nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, tokens.data(), tokens.size(), &token_count);
                    if (nread == 0) {
                        common_context_seq_rm(ctx_tgt, slot->id, -1, -1);
                        if (ctx_dft) {
                            common_context_seq_rm(ctx_dft.get(), slot->id, -1, -1);
                        }
                        if (spec) {
                            common_speculative_begin(spec.get(), slot->id, {});
                        }
                        slot->prompt.tokens.clear(); // KV may already been invalidated?
                        slot->prompt.checkpoints.clear();
                        slot->spec_ckpt.clear();
                        slot->prompt_cacheable           = false;
                        slot->kv_snapshot_saved_tokens   = 0;
                        slot->kv_snapshot_prefix_pending = false;
                        send_error(task, "Unable to restore slot, no available space in KV cache or invalid slot save file", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (ctx_dft && !dft_is_dspine && llama_get_memory(ctx_dft.get()) != nullptr) {
                        const std::string dft_path = filepath + ".dft";
                        std::error_code dft_ec;
                        if (std::filesystem::is_regular_file(dft_path, dft_ec)) {
                            llama_tokens dft_tokens(slot->n_ctx);
                            size_t dft_token_count = 0;
                            const size_t dft_nread = llama_state_seq_load_file(
                                    ctx_dft.get(), dft_path.c_str(), slot->id,
                                    dft_tokens.data(), dft_tokens.size(), &dft_token_count);
                            if (dft_nread == 0 || dft_token_count != token_count) {
                                common_context_seq_rm(ctx_dft.get(), slot->id, -1, -1);
                            }
                        }
                    }
                    if (spec) {
                        common_speculative_begin(spec.get(), slot->id, {});
                    }
                    tokens.resize(token_count);
                    slot->prompt.tokens.clear();
                    slot->prompt.checkpoints.clear();
                    slot->spec_ckpt.clear();
                    slot->prompt_cacheable           = true;
                    slot->kv_snapshot_saved_tokens   = 0;
                    slot->kv_snapshot_prefix_pending = false;
                    slot->prompt.tokens.insert(tokens);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = token_count;
                    res->n_bytes  = nread;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    if (!check_no_mtmd(task.id)) {
                        break;
                    }
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    bool other_slots_have_cache = false;
                    for (const auto & s : slots) {
                        if (s.id != slot->id && (s.prompt.n_tokens() > 0 || !s.prompt.checkpoints.empty())) {
                            other_slots_have_cache = true;
                            break;
                        }
                    }
                    if (other_slots_have_cache) {
                        // In multi-slot mode, restore IDLE_EVICT first so erasing one slot
                        // does not bump clear_gen and invalidate sibling slots' snapshot.
                        (void) ensure_kv_resident_for_server("slot_erase");
                    }

                    slot->prompt_clear(false);
                    if (!other_slots_have_cache) {
                        // Single-slot (or all other slots empty): drop any stale IDLE_EVICT
                        // snapshot without reading it back from Flash.
                        if (ctx_tgt) {
                            (void) llama_context_kv_ensure_resident(ctx_tgt);
                        }
                        if (ctx_dft) {
                            (void) llama_context_kv_ensure_resident(ctx_dft.get());
                        }
                    }
                    kv_trim_pending = true;
                    if (are_all_slots_idle()) {
                        maybe_trim_kv_memory();
                    }

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_INF("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_RESIDUAL_PROJ:
                {
                    // Serialize HTP0/backend buffer allocation and scale mutations strictly at
                    // a turn boundary when all slots are idle (never concurrent with llama_decode).
                    if (!are_all_slots_idle()) {
                        SRV_DBG("slots busy, deferring SET_RESIDUAL_PROJ task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }
                    const std::string & path  = task.residual_proj.path;
                    const float         scale = task.residual_proj.scale;

                    const bool prev_active = model_tgt != nullptr &&
                        llama_model_has_residual_proj(model_tgt) &&
                        llama_model_get_residual_proj_scale(model_tgt) > 0.0f;
                    const float prev_scale = model_tgt ? llama_model_get_residual_proj_scale(model_tgt) : 0.0f;
                    const std::string prev_path = loaded_residual_proj_path;

                    bool ok = false;
                    if (model_tgt && std::isfinite(scale) && scale >= 0.0f) {
                        if (scale == 0.0f) {
                            ok = (llama_model_set_residual_proj_scale(model_tgt, 0.0f) == 0);
                        } else if (!path.empty()) {
                            if (loaded_residual_proj_path == path && llama_model_has_residual_proj(model_tgt)) {
                                ok = (llama_model_set_residual_proj_scale(model_tgt, scale) == 0);
                            } else {
                                ok = (llama_model_load_residual_proj(model_tgt, path.c_str(), scale) == 0);
                                if (ok) {
                                    loaded_residual_proj_path = path;
                                }
                            }
                        }
                    }

                    const bool next_active = model_tgt != nullptr &&
                        llama_model_has_residual_proj(model_tgt) &&
                        llama_model_get_residual_proj_scale(model_tgt) > 0.0f;
                    const float next_scale = model_tgt ? llama_model_get_residual_proj_scale(model_tgt) : 0.0f;
                    const bool state_changed = ok && (
                        prev_active != next_active ||
                        (next_active && (prev_scale != next_scale || prev_path != loaded_residual_proj_path)));

                    if (state_changed) {
                        // Erase all slots' RAM KV/GDN caches so stock and adapted prefixes never mix.
                        for (auto & slot : slots) {
                            slot.prompt_clear(false);
                        }
                        if (ctx_tgt) {
                            (void) llama_context_kv_ensure_resident(ctx_tgt);
                        }
                        if (ctx_dft) {
                            (void) llama_context_kv_ensure_resident(ctx_dft.get());
                        }
                        kv_trim_pending = true;
                        maybe_trim_kv_memory();
                        SRV_INF("residual projection state changed (active=%d, scale=%.2f); cleared slot KV caches\n",
                                next_active ? 1 : 0, (double) next_scale);
                    }

                    auto res = std::make_unique<server_task_result_set_residual_proj>();
                    res->id            = task.id;
                    res->ok            = ok;
                    res->state_changed = state_changed;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_ENSURE_MMPROJ:
                {
                    // Serialize lazy multimodal projector loading and slot/batch
                    // mutation strictly at an idle turn boundary (never concurrent
                    // with llama_decode).
                    if (!are_all_slots_idle()) {
                        SRV_DBG("slots busy, deferring ENSURE_MMPROJ task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    auto res = std::make_unique<server_task_result_ensure_mmproj>();
                    res->id = task.id;

                    if (mtmd_ready.load(std::memory_order_acquire)) {
                        res->ok          = true;
                        res->allow_image = mtmd_allow_image.load(std::memory_order_acquire);
                        res->allow_audio = mtmd_allow_audio.load(std::memory_order_acquire);
                        queue_results.send(std::move(res));
                        queue_tasks.pop_deferred_task(-2);
                        break;
                    }

                    if (!deferred_mmproj_configured.load(std::memory_order_acquire)) {
                        res->ok    = false;
                        res->error = "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj";
                        queue_results.send(std::move(res));
                        queue_tasks.pop_deferred_task(-2);
                        break;
                    }

                    mtmd_context * new_mctx = nullptr;
                    bool actual_use_gpu = deferred_mmproj.use_gpu;
                    bool allow_img = false;
                    bool allow_aud = false;
                    bool loaded_ok = false;
                    std::string load_err;

                    try {
                        if (deferred_mmproj.custom_loader) {
                            if (deferred_mmproj.before_load) {
                                deferred_mmproj.before_load(ctx_tgt, /*is_cpu_fallback=*/false);
                            }
                            const auto custom_res = deferred_mmproj.custom_loader(
                                    ctx_tgt, deferred_mmproj.path, actual_use_gpu);
                            loaded_ok = custom_res.ok;
                            allow_img = custom_res.allow_image;
                            allow_aud = custom_res.allow_audio;
                            load_err  = custom_res.error;
                        } else {
                            if (deferred_mmproj.path.empty()) {
                                load_err = "deferred mmproj path is empty";
                            } else {
                                std::ifstream probe_file(deferred_mmproj.path, std::ios::binary);
                                if (!probe_file) {
                                    load_err = "failed to open multimodal projector: " + deferred_mmproj.path;
                                } else {
                                    probe_file.close();
                                    mtmd_context_params mparams = mtmd_context_params_default();
                                    mparams.use_gpu          = deferred_mmproj.use_gpu;
                                    mparams.print_timings    = false;
                                    mparams.n_threads        = params_base.cpuparams.n_threads;
                                    mparams.flash_attn_type  = params_base.flash_attn_type;
                                    mparams.warmup           = deferred_mmproj.warmup || task.prewarm_mmproj;
                                    mparams.image_min_tokens = deferred_mmproj.image_min_tokens > 0
                                        ? deferred_mmproj.image_min_tokens
                                        : params_base.image_min_tokens;
                                    mparams.image_max_tokens = deferred_mmproj.image_max_tokens > 0
                                        ? deferred_mmproj.image_max_tokens
                                        : params_base.image_max_tokens;
                                    mparams.media_marker     = get_media_marker();

                                    const auto retry_until = (mparams.use_gpu && deferred_mmproj.retry_timeout_ms > 0)
                                        ? std::chrono::steady_clock::now() + std::chrono::milliseconds(deferred_mmproj.retry_timeout_ms)
                                        : std::chrono::steady_clock::time_point{};

                                    if (deferred_mmproj.before_load) {
                                        deferred_mmproj.before_load(ctx_tgt, /*is_cpu_fallback=*/false);
                                    }
                                    new_mctx = mtmd_init_from_file(deferred_mmproj.path.c_str(), model_tgt, mparams);
                                    if (new_mctx == nullptr && mparams.use_gpu && std::chrono::steady_clock::now() < retry_until) {
                                        SRV_WRN("%s\n", "lazy mmproj: retrying multimodal projector on CPU with the loaded text and draft models");
                                        if (deferred_mmproj.before_load) {
                                            deferred_mmproj.before_load(ctx_tgt, /*is_cpu_fallback=*/true);
                                        }
                                        mparams.use_gpu = false;
                                        new_mctx = mtmd_init_from_file(deferred_mmproj.path.c_str(), model_tgt, mparams);
                                    }
                                    if (new_mctx != nullptr) {
                                        loaded_ok      = true;
                                        actual_use_gpu = mparams.use_gpu;
                                        allow_img      = mtmd_support_vision(new_mctx);
                                        allow_aud      = mtmd_support_audio(new_mctx);
                                    } else {
                                        load_err = "failed to load multimodal projector: " + deferred_mmproj.path;
                                    }
                                }
                            }
                        }
                    } catch (const std::exception & e) {
                        if (new_mctx != nullptr) {
                            mtmd_free(new_mctx);
                            new_mctx = nullptr;
                        }
                        loaded_ok = false;
                        load_err  = std::string("failed to load multimodal projector: ") + e.what();
                    } catch (...) {
                        if (new_mctx != nullptr) {
                            mtmd_free(new_mctx);
                            new_mctx = nullptr;
                        }
                        loaded_ok = false;
                        load_err  = "failed to load multimodal projector: unknown error";
                    }

                    if (!loaded_ok) {
                        mmproj_load_failed = true;
                        SRV_ERR("%s\n", load_err.c_str());
                        res->ok    = false;
                        res->error = load_err.empty() ? "failed to load multimodal projector" : load_err;
                        queue_results.send(std::move(res));
                        queue_tasks.pop_deferred_task(-2);
                        break;
                    }

                    // Ensure batch.pos has 4x M-RoPE/media-embd-batch capacity before publishing mctx.
                    if (batch_pos_cap_mult < 4) {
                        llama_pos * new_pos = (llama_pos *) std::malloc(sizeof(llama_pos) * (size_t) batch_cap * 4);
                        if (new_pos == nullptr) {
                            if (new_mctx != nullptr) {
                                mtmd_free(new_mctx);
                                new_mctx = nullptr;
                            }
                            mmproj_load_failed = true;
                            res->ok    = false;
                            res->error = "failed to allocate multimodal batch positions";
                            queue_results.send(std::move(res));
                            queue_tasks.pop_deferred_task(-2);
                            break;
                        }
                        std::free(batch.pos);
                        batch.pos = new_pos;
                        batch_pos_cap_mult = 4;
                    }

                    params_base.mmproj.path    = deferred_mmproj.path;
                    params_base.mmproj_use_gpu = actual_use_gpu;
                    if (params_base.ctx_shift) {
                        params_base.ctx_shift = false;
                        SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
                    }
                    if (params_base.n_cache_reuse) {
                        params_base.n_cache_reuse = 0;
                        SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
                    }
                    if (prompt_cache) {
                        prompt_cache->states.clear();
                    }
                    for (auto & slot : slots) {
                        slot.prompt_clear(false);
                        slot.mctx                   = new_mctx;
                        slot.prompt.tokens.has_mtmd = true;
                    }
                    if (ctx_tgt) {
                        (void) llama_context_kv_ensure_resident(ctx_tgt);
                    }
                    if (ctx_dft) {
                        (void) llama_context_kv_ensure_resident(ctx_dft.get());
                    }
                    kv_trim_pending = true;
                    maybe_trim_kv_memory();

                    mctx = new_mctx;
                    mmproj_load_failed = false;
                    mtmd_allow_image.store(allow_img, std::memory_order_release);
                    mtmd_allow_audio.store(allow_aud, std::memory_order_release);
                    mctx_atomic.store(new_mctx, std::memory_order_release);
                    mtmd_ready.store(true, std::memory_order_release);

                    SRV_INF("lazily loaded multimodal model, '%s' (use_gpu=%d, vision=%d, audio=%d)\n",
                            deferred_mmproj.path.c_str(),
                            actual_use_gpu ? 1 : 0,
                            allow_img ? 1 : 0,
                            allow_aud ? 1 : 0);

                    if (deferred_mmproj.on_loaded) {
                        deferred_mmproj.on_loaded(actual_use_gpu);
                    }

                    res->ok          = true;
                    res->allow_image = allow_img;
                    res->allow_audio = allow_aud;
                    queue_results.send(std::move(res));
                    queue_tasks.pop_deferred_task(-2);
                } break;
            case SERVER_TASK_TYPE_SET_IMAGE_TOKEN_LIMITS:
                {
                    if (!are_all_slots_idle()) {
                        SRV_DBG("slots busy, deferring SET_IMAGE_TOKEN_LIMITS task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int next_min = task.image_token_limits.min_tokens;
                    const int next_max = task.image_token_limits.max_tokens;
                    params_base.image_min_tokens = next_min;
                    params_base.image_max_tokens = next_max;
                    if (deferred_mmproj_configured.load(std::memory_order_acquire)) {
                        deferred_mmproj.image_min_tokens = next_min;
                        deferred_mmproj.image_max_tokens = next_max;
                    }
                    bool applied_live = false;
                    if (mctx != nullptr) {
                        mtmd_set_image_token_limits(mctx, next_min, next_max);
                        if (prompt_cache) {
                            prompt_cache->states.clear();
                        }
                        applied_live = true;
                    }
                    SRV_INF("updated image token limits: min=%d max=%d (live_mctx=%d)\n",
                            next_min, next_max, applied_live ? 1 : 0);

                    auto res = std::make_unique<server_task_result_set_image_token_limits>();
                    res->id           = task.id;
                    res->ok           = true;
                    res->applied_live = applied_live;
                    queue_results.send(std::move(res));
                    queue_tasks.pop_deferred_task(-2);
                } break;
            case SERVER_TASK_TYPE_KV_FLASH_OFFLOAD:
                {
                    // Serialize KV buffer release / flash offload strictly on the sole
                    // start_loop() owner thread. Full IDLE_EVICT defers until every slot
                    // is idle (including after any pending SERVER_TASK_TYPE_CANCEL drains).
                    if (task.kv_flash_offload.idle_full_evict && !are_all_slots_idle()) {
                        SRV_DBG("slots busy, deferring KV_FLASH_OFFLOAD task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    size_t freed_bytes = 0;
                    if (ctx_tgt) {
                        if (task.kv_flash_offload.idle_full_evict) {
                            maybe_trim_kv_memory();
                        }
                        freed_bytes = llama_context_kv_flash_offload(
                                ctx_tgt, task.kv_flash_offload.idle_full_evict);
                    }

                    auto res = std::make_unique<server_task_result_kv_flash_offload>();
                    res->id          = task.id;
                    res->freed_bytes = freed_bytes;
                    queue_results.send(std::move(res));
                    queue_tasks.pop_deferred_task(-2);
                } break;
        }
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
    int32_t prefill_media_embd_batch(
            server_slot & slot,
            const server_tokens & input_tokens,
            int32_t n_batch_max,
            bool has_alora_pending = false) {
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

    int32_t prefill_warm_tail() const {
        if (params_base.moe_experts.empty() || runtime_cfg.moe_prefill_warm_rows <= 0) return 0;
        return std::min({runtime_cfg.moe_prefill_warm_rows,
                         params_base.n_batch, params_base.n_ubatch});
    }

    int32_t prefill_batch_limit(const server_slot & slot, int32_t capacity) const {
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

    void update_slots() {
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
                    GGML_ABORT("not supported by multimodal");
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
                        };

                        drafting.push_back(&slot);
                    }
                }
            }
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
        int32_t n_batch  = llama_n_batch(ctx_tgt);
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
                                    !slot.prompt.tokens.has_mtmd;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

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
                                        SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                        GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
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

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.n_prompt_tokens_cache = n_past;
                        slot.n_prompt_tokens_processed = 0;
                        if (slots.size() == 1) llama_unified_begin_prompt(ctx_tgt);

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

                        // Arm a one-shot [system + tools] prefix disk snapshot at n_before_user
                        // so subsequent independent coding-agent sessions reuse the shared prefix.
                        slot.kv_snapshot_prefix_pending = false;
                        uint32_t snap_min_tokens = k_llama_kv_snapshot_default_min_tokens;
                        if (auto snap_store = acquire_active_kv_snapshot_store(&snap_min_tokens);
                            snap_store && n_swa == 0 &&
                            slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                            !input_tokens.has_media() && !slot.prompt.tokens.has_media() &&
                            slot.task->params.n_before_user >= (int32_t) snap_min_tokens &&
                            slot.task->params.n_before_user < slot.task->n_tokens() &&
                            n_past <= slot.task->params.n_before_user) {
                            const llama_tokens raw_in = input_tokens.get_text_tokens();
                            if (raw_in.size() == input_tokens.size() &&
                                (int32_t) raw_in.size() > slot.task->params.n_before_user) {
                                const auto spec = build_kv_snapshot_spec();
                                const bool require_dft = draft_requires_kv_snapshot((size_t) slot.task->params.n_before_user);
                                const auto dft_spec = require_dft ? build_kv_snapshot_draft_spec() : llama_kv_snapshot_context_spec{};
                                const std::string pkey = llama_kv_snapshot_store::compute_key(
                                    spec, raw_in.data(), (size_t) slot.task->params.n_before_user);
                                slot.kv_snapshot_prefix_pending = !snap_store->has_snapshot(
                                    pkey, spec, require_dft ? &dft_spec : nullptr, require_dft);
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
                    if (ctx_dft) {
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
                        if (ctx_dft && slot.task->n_tokens() <= (int32_t) llama_n_ctx_seq(ctx_dft.get()) &&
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

                        // stop the prompt batch exactly before the latest user input, so a checkpoint
                        // or reusable [system + tools] disk snapshot can be created after previous messages
                        if (((do_checkpoint && slot.task->params.cache_prompt) || slot.kv_snapshot_prefix_pending) &&
                            n_before_user_known &&
                            slot.prompt.n_tokens() == n_before_user) {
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

                    // save reusable [system + tools] prefix disk snapshot right at n_before_user
                    if (slot.kv_snapshot_prefix_pending && !has_mtmd &&
                        n_before_user_known && n_tokens_start == n_before_user &&
                        pos_min >= 0 && pos_max + 1 == n_before_user) {
                        try_save_kv_snapshot_prefix(slot, n_before_user);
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
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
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
                        if (deferred_spec_seqs.count(sid) == 0) {
                            non_spec_rows.push_back(k);
                        }
                    }
                    if (!non_spec_rows.empty()) {
                        spec_ok = process_spec_subbatch(non_spec_rows);
                    }
                } else if (dflash_swa_skip_partial) {
                    std::vector<int32_t> src_rows;
                    std::vector<llama_token> sub_tokens;
                    std::vector<llama_pos> sub_pos;
                    std::vector<int32_t> sub_n_seq_id;
                    std::vector<llama_seq_id *> sub_seq_id;
                    std::vector<int8_t> sub_logits;
                    server_dflash_swa_filter_rows(dflash_swa_plan, batch_view.pos, batch_view.n_tokens, src_rows);
                    if (!src_rows.empty()) {
                        sub_tokens.resize(src_rows.size());
                        sub_pos.resize(src_rows.size());
                        sub_n_seq_id.resize(src_rows.size());
                        sub_seq_id.resize(src_rows.size());
                        sub_logits.resize(src_rows.size());
                        for (size_t k = 0; k < src_rows.size(); ++k) {
                            const int32_t r = src_rows[k];
                            sub_tokens[k]   = batch_view.token ? batch_view.token[r] : 0;
                            sub_pos[k]      = batch_view.pos[r];
                            sub_n_seq_id[k] = batch_view.n_seq_id[r];
                            sub_seq_id[k]   = batch_view.seq_id[r];
                            sub_logits[k]   = batch_view.logits[r];
                        }
                        llama_batch sub_batch = {
                            /*n_tokens =*/ (int32_t) src_rows.size(),
                            /*token    =*/ batch_view.token ? sub_tokens.data() : nullptr,
                            /*embd     =*/ nullptr,
                            /*pos      =*/ sub_pos.data(),
                            /*n_seq_id =*/ sub_n_seq_id.data(),
                            /*seq_id   =*/ sub_seq_id.data(),
                            /*logits   =*/ sub_logits.data(),
                        };
                        spec_ok = common_speculative_process_rows(spec.get(), sub_batch, src_rows.data());
                    }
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

            // speculative decoding - main model sample and accept
            for (auto & slot : slots) {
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
                            acc_logits[k]      = 0;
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

                    if (!process_token(result, slot)) {
                        slot.print_timings();
                        send_final_response(slot);
                        metrics.on_prediction(slot);
                        slot.release();

                        break;
                    }
                }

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

        SRV_DBG("%s", "run slots completed\n");
    }

    int get_slot_n_ctx() {
        return slots.back().n_ctx;
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params, std::chrono::steady_clock::time_point mmproj_retry_until) {
    return impl->load_model(params, mmproj_retry_until);
}

bool server_context::mmproj_load_failed() const {
    return impl->mmproj_load_failed;
}

void server_context::set_deferred_mmproj(server_deferred_mmproj_config config) {
    impl->set_deferred_mmproj(std::move(config));
}

bool server_context::has_deferred_mmproj() const {
    return impl->has_deferred_mmproj();
}

bool server_context::is_mmproj_loaded() const {
    return impl->is_mtmd_ready();
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.wakeup();
}

void server_context::wakeup() {
    impl->queue_tasks.wakeup();
}

void server_context::wakeup_responses() {
    impl->queue_results.wakeup();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

size_t server_context::kv_flash_offload(
        bool                          idle_full_evict,
        const std::function<bool()> & should_stop) {
    if (!impl || impl->queue_tasks.is_terminated()) {
        return 0;
    }
    auto rd = impl->get_response_reader();
    server_task task(SERVER_TASK_TYPE_KV_FLASH_OFFLOAD);
    task.id                               = rd.get_new_id();
    task.kv_flash_offload.idle_full_evict = idle_full_evict;
    rd.post_task(std::move(task));
    auto res = rd.next([this, &should_stop]() {
        return impl->queue_tasks.is_terminated() || (should_stop && should_stop());
    });
    if (!res || res->is_error()) {
        return 0;
    }
    auto * off_res = dynamic_cast<server_task_result_kv_flash_offload *>(res.get());
    return off_res ? off_res->freed_bytes : 0;
}

llama_context * server_context::get_draft_context() const {
    return impl->ctx_dft.get();
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const bool has_mtmd = impl->is_mtmd_ready() || impl->has_deferred_mmproj();
    return server_context_meta {
        /* build_info             */ std::string(llama_build_info()),
        /* model_name             */ impl->model_name,
        /* model_aliases          */ impl->model_aliases,
        /* model_tags             */ impl->model_tags,
        /* model_path             */ impl->params_base.model.path,
        /* has_mtmd               */ has_mtmd,
        /* has_inp_image          */ impl->allows_image(),
        /* has_inp_audio          */ impl->allows_audio(),
        /* json_ui_settings       */ impl->json_ui_settings,
        /* json_webui_settings    */ impl->json_webui_settings,  // Deprecated
        /* slot_n_ctx             */ impl->get_slot_n_ctx(),
        /* pooling_type           */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params            */ impl->chat_params,
        /* chat_template_caps     */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str          */ bos_token_str,
        /* eos_token_str          */ eos_token_str,
        /* fim_pre_token          */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token          */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token          */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token          */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token          */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token          */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog         */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type       */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens   */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train      */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp       */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params         */ llama_model_n_params(impl->model_tgt),
        /* model_size             */ llama_model_size(impl->model_tgt),
    };
}



// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_http_res {
    server_response_reader rd;
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::on_sleeping_changed(std::function<void(bool)> callback) {
    impl->queue_tasks.on_sleeping_state(std::move(callback));
}

void server_context::set_moe_pressure_owner_cb(moe_pressure_owner_cb_t cb) {
    impl->moe_pressure_owner_cb.store(cb, std::memory_order_release);
}

void server_context::configure_kv_snapshot_store(
        const std::string & snapshot_dir,
        bool                enabled,
        uint64_t            max_bytes,
        size_t              max_entries,
        uint32_t            min_tokens) {
    std::shared_ptr<llama_kv_snapshot_store> new_store;
    if (!snapshot_dir.empty()) {
        llama_kv_snapshot_store_config cfg{};
        cfg.snapshot_dir = snapshot_dir;
        cfg.max_bytes    = max_bytes;
        cfg.max_entries  = max_entries;
        new_store = std::make_shared<llama_kv_snapshot_store>(cfg);
    }
    std::shared_ptr<llama_kv_snapshot_store> old_store;
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        impl->kv_snapshot_min_tokens = min_tokens;
        if (!impl->kv_snapshot_enabled_flag) {
            impl->kv_snapshot_enabled_flag = std::make_shared<std::atomic<bool>>(enabled);
        } else {
            impl->kv_snapshot_enabled_flag->store(enabled, std::memory_order_release);
        }
        old_store = std::move(impl->kv_snapshot_store);
        impl->kv_snapshot_store = std::move(new_store);
    }
}

void server_context::set_kv_snapshot_store(
        std::shared_ptr<llama_kv_snapshot_store> store,
        std::shared_ptr<std::atomic<bool>>       enabled_flag,
        uint32_t                                 min_tokens) {
    auto next_flag = enabled_flag
        ? std::move(enabled_flag)
        : std::make_shared<std::atomic<bool>>(false);
    std::shared_ptr<llama_kv_snapshot_store> old_store;
    std::shared_ptr<std::atomic<bool>>       old_flag;
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        old_store = std::move(impl->kv_snapshot_store);
        old_flag  = std::move(impl->kv_snapshot_enabled_flag);
        impl->kv_snapshot_store        = std::move(store);
        impl->kv_snapshot_enabled_flag = std::move(next_flag);
        impl->kv_snapshot_min_tokens   = min_tokens;
    }
}

void server_context::set_kv_snapshot_enabled(bool enabled) {
    std::shared_ptr<std::atomic<bool>> flag;
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        flag = impl->kv_snapshot_enabled_flag;
    }
    if (flag) {
        flag->store(enabled, std::memory_order_release);
    }
}

server_kv_snapshot_stats server_context::get_kv_snapshot_stats() const {
    std::shared_ptr<llama_kv_snapshot_store> store;
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        store = impl->kv_snapshot_store;
    }
    server_kv_snapshot_stats out{};
    if (store && store->is_open()) {
        const auto st = store->stats();
        out.total_bytes = st.total_bytes;
        out.max_bytes   = st.max_bytes;
        out.entry_count = st.entry_count;
        out.max_entries = st.max_entries;
        out.hits            = st.hits;
        out.misses          = st.misses;
        out.saves           = st.saves;
        out.evictions       = st.evictions;
        out.corrupt_removed = st.corrupt_removed;
    }
    return out;
}

void server_context::clear_kv_snapshots() {
    std::shared_ptr<llama_kv_snapshot_store> store;
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        store = impl->kv_snapshot_store;
    }
    if (store && store->is_open()) {
        store->clear_all();
    }
}

void server_context::set_checkpoint_budget_cb(checkpoint_budget_cb_t cb) {
    impl->checkpoint_budget_cb = std::move(cb);
}

void server_context::set_kv_diag_log_cb(kv_diag_log_cb_t cb) {
    std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
    impl->kv_diag_log_cb = std::move(cb);
}

result_mobi_diagnostics server_context::get_last_request_diagnostics() const {
    std::lock_guard<std::mutex> lock(impl->last_request_diag_mtx);
    return impl->last_request_diag;
}

void server_context::clear_last_request_diagnostics() {
    impl->record_last_request_diagnostics(result_mobi_diagnostics{});
}

// compute the token count of prompt[0..byte_pos)
static int32_t prompt_prefix_token_count(
        int32_t byte_pos,
        const std::string & prompt,
        const std::vector<raw_buffer> & files,
        const llama_vocab * vocab,
        mtmd_context * mctx,
        const server_tokens * verify_against = nullptr) {
    if (byte_pos < 0 || (size_t) byte_pos > prompt.size()) {
        return -1;
    }

    const std::string prefix = prompt.substr(0, (size_t) byte_pos);

    const std::string marker = get_media_marker();
    size_t n_prefix_media = 0;
    for (size_t pos = 0; (pos = prefix.find(marker, pos)) != std::string::npos; pos += marker.size()) {
        n_prefix_media++;
    }

    if (n_prefix_media > files.size()) {
        return -1;
    }

    if (mctx != nullptr && n_prefix_media > 0) {
        std::vector<raw_buffer> prefix_files(files.begin(), files.begin() + n_prefix_media);

        return (int32_t) process_mtmd_prompt(mctx, prefix, prefix_files).size();
    }

    auto prefix_list = tokenize_input_prompts(vocab, nullptr, prefix, true, true);
    const auto & prefix_toks = prefix_list[0];
    if (verify_against != nullptr) {
        if (prefix_toks.empty() || prefix_toks.size() >= verify_against->size() ||
            prefix_toks.get_common_prefix(*verify_against) != prefix_toks.size()) {
            return -1;
        }
    }
    return (int32_t) prefix_toks.size();
}

// compute the number of tokens before the last user message in the prompt
static int32_t prompt_get_n_before_user(
        const json & message_spans,
        const std::string & prompt,
        const std::vector<raw_buffer> & files,
        const llama_vocab * vocab,
        mtmd_context * mctx) {
    int32_t byte_pos = -1;

    for (const auto & span : message_spans) {
        const std::string role = json_value(span, "role", std::string());

        if (role == "user") {
            byte_pos = json_value(span, "pos", -1);
        }
    }

    const int32_t result = prompt_prefix_token_count(byte_pos, prompt, files, vocab, mctx);
    if (result >= 0) {
        SRV_TRC("message_spans: last user message: byte_pos=%d, n_before_user=%d\n", byte_pos, result);
    }

    return result;
}


//
// server_routes
//

static bool chat_body_requests_media(const json & body, bool & want_image, bool & want_audio) {
    want_image = false;
    want_audio = false;
    const auto it_msgs = body.find("messages");
    if (it_msgs == body.end() || !it_msgs->is_array()) {
        return false;
    }
    for (const auto & msg : *it_msgs) {
        if (!msg.is_object()) {
            continue;
        }
        const auto it_content = msg.find("content");
        if (it_content == msg.end() || !it_content->is_array()) {
            continue;
        }
        for (const auto & part : *it_content) {
            if (!part.is_object()) {
                continue;
            }
            const auto it_type = part.find("type");
            if (it_type == part.end() || !it_type->is_string()) {
                continue;
            }
            const std::string & type = it_type->get_ref<const std::string &>();
            if (type == "image_url") {
                want_image = true;
            } else if (type == "input_audio") {
                want_audio = true;
            }
        }
    }
    return want_image || want_audio;
}

static bool prompt_json_requests_media(const json & prompt) {
    if (prompt.is_object()) {
        return prompt.contains("multimodal_data");
    }
    if (prompt.is_array()) {
        for (const auto & elem : prompt) {
            if (elem.is_object() && elem.contains("multimodal_data")) {
                return true;
            }
        }
    }
    return false;
}

bool server_routes::ensure_mmproj_loaded(
        const std::function<bool()> & should_stop,
        std::string & err_msg,
        error_type & err_kind) {
    if (ctx_server.is_mtmd_ready()) {
        return true;
    }
    if (!ctx_server.has_deferred_mmproj()) {
        err_msg = "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj";
        err_kind = ERROR_TYPE_SERVER;
        return false;
    }
    server_response_reader rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    server_task task(SERVER_TASK_TYPE_ENSURE_MMPROJ);
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));
    auto result = rd.next(should_stop);
    if (!result) {
        err_msg = "request cancelled while loading multimodal projector";
        err_kind = ERROR_TYPE_UNAVAILABLE;
        return false;
    }
    if (result->is_error()) {
        if (auto * err = dynamic_cast<server_task_result_error *>(result.get())) {
            err_msg = err->err_msg;
            err_kind = err->err_type;
        } else {
            err_msg = "failed to load multimodal projector";
            err_kind = ERROR_TYPE_SERVER;
        }
        return false;
    }
    auto * res_mm = dynamic_cast<server_task_result_ensure_mmproj *>(result.get());
    if (!res_mm || !res_mm->ok) {
        err_msg = (res_mm && !res_mm->error.empty())
            ? res_mm->error
            : "failed to load multimodal projector";
        err_kind = ERROR_TYPE_SERVER;
        return false;
    }
    return true;
}

bool server_routes::ensure_mmproj_for_chat_body(
        const json & body,
        const std::function<bool()> & should_stop,
        std::unique_ptr<server_res_generator> & res) {
    bool want_image = false;
    bool want_audio = false;
    if (!chat_body_requests_media(body, want_image, want_audio)) {
        return true; // text-only fast path: keep deferred mmproj unloaded
    }
    if (ctx_server.needs_deferred_mmproj_load()) {
        std::string err_msg;
        error_type err_kind = ERROR_TYPE_SERVER;
        if (!ensure_mmproj_loaded(should_stop, err_msg, err_kind)) {
            if (should_stop && should_stop()) {
                return false;
            }
            res->error(format_error_response(err_msg, err_kind));
            return false;
        }
    }
    if (ctx_server.is_mtmd_ready()) {
        if (want_image && !ctx_server.allows_image()) {
            res->error(format_error_response(
                "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj",
                ERROR_TYPE_SERVER));
            return false;
        }
        if (want_audio && !ctx_server.allows_audio()) {
            res->error(format_error_response(
                "audio input is not supported - hint: if this is unexpected, you may need to provide the mmproj",
                ERROR_TYPE_SERVER));
            return false;
        }
    }
    return true;
}

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (ctx_server.needs_deferred_mmproj_load() &&
            (!files.empty() || prompt_json_requests_media(prompt))) {
            std::string err_msg;
            error_type err_kind = ERROR_TYPE_SERVER;
            if (!ensure_mmproj_loaded(req.should_stop, err_msg, err_kind)) {
                if (!req.should_stop || !req.should_stop()) {
                    res->error(format_error_response(err_msg, err_kind));
                }
                return res;
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;
        mtmd_context * cur_mctx = ctx_server.get_mctx();

        if (res_type != TASK_RESPONSE_TYPE_NONE && cur_mctx != nullptr) {
            // This is the case used by OAI compatible chat path with MTMD. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(cur_mctx, prompt.get<std::string>(), files));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, cur_mctx, prompt, true, true);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_task::params_from_json_cmpl(
                    ctx_server.vocab,
                    params,
                    meta->slot_n_ctx,
                    meta->logit_bias_eog,
                    data);

            const auto message_spans = json_value(data, "message_spans", json::array());
            if (prompt.is_string() && message_spans.is_array()) {
                task.params.n_before_user =
                    prompt_get_n_before_user(
                        message_spans,
                        prompt.get<std::string>(),
                        files,
                        ctx_server.vocab,
                        cur_mctx);
            }
            const int32_t thinking_gen_prefix_byte_pos = json_value(data, "thinking_gen_prefix_byte_pos", -1);
            if (prompt.is_string() && thinking_gen_prefix_byte_pos > 0 && !task.tokens.has_media()) {
                task.params.n_before_gen_think =
                    prompt_prefix_token_count(
                        thinking_gen_prefix_byte_pos,
                        prompt.get<std::string>(),
                        files,
                        ctx_server.vocab,
                        cur_mctx,
                        &task.tokens);
            }

            task.id_slot = json_value(data, "id_slot", -1);

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks));
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }
                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        // Media prefill can take minutes without a progress event. Keep an
        // established chat stream open while the worker processes the media.
        const int keepalive_seconds = res_type == TASK_RESPONSE_TYPE_OAI_CHAT && !files.empty() &&
            json_value(data, "return_progress", false) ? 15 : 0;
        res->next = [res_this = res.get(), res_type, should_stop = req.should_stop, keepalive_seconds](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            try {
                if (should_stop && should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                auto result = rd.next(should_stop, keepalive_seconds);
                if (result == nullptr) {
                    if (keepalive_seconds > 0 && !(should_stop && should_stop())) {
                        output = ": keepalive\n\n";
                        return true;
                    }
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(!should_stop || should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            } catch (...) {
                json error_json = format_error_response("Unknown streaming error", ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on unknown exception
                return false;
            }
        };
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_METRICS);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        // TODO: get rid of this dynamic_cast
        auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
        json all_metrics_def = json {
            {"counter", {{
                    {"name",  "prompt_tokens_total"},
                    {"help",  "Number of prompt tokens processed."},
                    {"value",  (uint64_t) res_task->n_prompt_tokens_processed_total}
            }, {
                    {"name",  "prompt_seconds_total"},
                    {"help",  "Prompt process time"},
                    {"value",  (uint64_t) res_task->t_prompt_processing_total / 1.e3}
            }, {
                    {"name",  "tokens_predicted_total"},
                    {"help",  "Number of generation tokens processed."},
                    {"value",  (uint64_t) res_task->n_tokens_predicted_total}
            }, {
                    {"name",  "tokens_predicted_seconds_total"},
                    {"help",  "Predict process time"},
                    {"value",  (uint64_t) res_task->t_tokens_generation_total / 1.e3}
            }, {
                    {"name",  "n_decode_total"},
                    {"help",  "Total number of llama_decode() calls"},
                    {"value",  res_task->n_decode_total}
            }, {
                    {"name",  "n_tokens_max"},
                    {"help",  "Largest observed n_tokens."},
                    {"value",  res_task->n_tokens_max}
            }}},
            {"gauge", {{
                    {"name",  "prompt_tokens_seconds"},
                    {"help",  "Average prompt throughput in tokens/s."},
                    {"value",  res_task->n_prompt_tokens_processed ? 1.e3 / res_task->t_prompt_processing * res_task->n_prompt_tokens_processed : 0.}
            },{
                    {"name",  "predicted_tokens_seconds"},
                    {"help",  "Average generation throughput in tokens/s."},
                    {"value",  res_task->n_tokens_predicted ? 1.e3 / res_task->t_tokens_generation * res_task->n_tokens_predicted : 0.}
            },{
                    {"name",  "requests_processing"},
                    {"help",  "Number of requests processing."},
                    {"value",  (uint64_t) res_task->n_processing_slots}
            },{
                    {"name",  "requests_deferred"},
                    {"help",  "Number of requests deferred."},
                    {"value",  (uint64_t) res_task->n_tasks_deferred}
            },{
                    {"name",  "n_busy_slots_per_decode"},
                    {"help",  "Average number of busy slots per llama_decode() call"},
                    {"value",  (float) res_task->n_busy_slots_total / std::max((float) res_task->n_decode_total, 1.f)}
            }}}
        };

        std::stringstream prometheus;

        for (const auto & el : all_metrics_def.items()) {
            const auto & type        = el.key();
            const auto & metrics_def = el.value();

            for (const auto & metric_def : metrics_def) {
                const std::string name = metric_def.at("name");
                const std::string help = metric_def.at("help");

                auto value = json_value(metric_def, "value", 0.);
                prometheus << "# HELP llamacpp:" << name << " " << help  << "\n"
                            << "# TYPE llamacpp:" << name << " " << type  << "\n"
                            << "llamacpp:"        << name << " " << value << "\n";
            }
        }

        res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->t_start);
        res->content_type = "text/plain; version=0.0.4";
        res->status = 200;
        res->data = prometheus.str();
        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_METRICS);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        // TODO: get rid of this dynamic_cast
        auto * res_task = dynamic_cast<server_task_result_metrics*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->slots_data);
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        task_params tparams;
        tparams.sampling = params.sampling;
        json default_generation_settings_for_props = json {
            { "params", tparams.to_json(true) },
            { "n_ctx",  meta->slot_n_ctx },
        };

        std::string tmpl_default = common_chat_templates_source(meta->chat_params.tmpls.get(), "");
        std::string tmpl_tools   = common_chat_templates_source(meta->chat_params.tmpls.get(), "tool_use");

        json props = {
            { "default_generation_settings", default_generation_settings_for_props },
            { "total_slots",                 params.n_parallel },
            { "model_alias",                 meta->model_name },
            { "model_path",                  meta->model_path },
            { "modalities",                  json {
                {"vision", meta->has_inp_image},
                {"audio",  meta->has_inp_audio},
            } },
            { "media_marker",                get_media_marker() },
            { "endpoint_slots",              params.endpoint_slots },
            { "endpoint_props",              params.endpoint_props },
            { "endpoint_metrics",            params.endpoint_metrics },
            // New keys
            { "ui",                           params.ui },
            { "ui_settings",                  meta->json_ui_settings },
            // Deprecated: use ui/ui_settings instead (kept for backward compat)
            { "webui",                        params.webui },
            { "webui_settings",               meta->json_webui_settings },
            { "chat_template",               tmpl_default },
            { "chat_template_caps",          meta->chat_template_caps },
            { "bos_token",                   meta->bos_token_str },
            { "eos_token",                   meta->eos_token_str },
            { "build_info",                  meta->build_info },
            { "is_sleeping",                 queue_tasks.is_sleeping() },
            { "cors_proxy_enabled",          params.ui_mcp_proxy || params.webui_mcp_proxy },
        };
        if (params.use_jinja) {
            if (!tmpl_tools.empty()) {
                props["chat_template_tool_use"] = tmpl_tools;
            }
        }
        res->ok(props);
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.get_mctx(), prompt, false, true);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        if (!ensure_mmproj_for_chat_body(body, req.should_stop, res)) {
            return res;
        }
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        if (!ensure_mmproj_for_chat_body(body, req.should_stop, res)) {
            return res;
        }
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->has_inp_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        if (ctx_server.needs_deferred_mmproj_load()) {
            std::string err_msg;
            error_type err_kind = ERROR_TYPE_SERVER;
            if (!ensure_mmproj_loaded(req.should_stop, err_msg, err_kind)) {
                if (!req.should_stop || !req.should_stop()) {
                    res->error(format_error_response(err_msg, err_kind));
                }
                return res;
            }
        }
        if (!ctx_server.allows_audio()) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR);
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        if (!ensure_mmproj_for_chat_body(body, req.should_stop, res)) {
            return res;
        }
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);

        json prompt = body_parsed.at("prompt");
        llama_tokens tokens = tokenize_mixed(ctx_server.vocab, prompt, true, true);
        res->ok({{"input_tokens", static_cast<int>(tokens.size())}});
        return res;
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        json models = {
            {"models", {
                {
                    {"name",  meta->model_name},
                    {"model", meta->model_name},
                    {"modified_at", ""},
                    {"size", ""},
                    {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                    {"type", "model"},
                    {"description", ""},
                    {"tags", {""}},
                    {"capabilities", meta->has_mtmd ? json({"completion","multimodal"}) : json({"completion"})},
                    {"parameters", ""},
                    {"details", {
                        {"parent_model", ""},
                        {"format", "gguf"},
                        {"family", ""},
                        {"families", {""}},
                        {"parameter_size", ""},
                        {"quantization_level", ""}
                    }}
                }
            }},
            {"object", "list"},
            {"data", {
                get_model_info(),
            }}
        };

        res->ok(models);
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens");
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
            res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);

        // if true, use TEI API format, otherwise use Jina API format
        // Jina: https://jina.ai/reranker/
        // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
        bool is_tei_format = body.contains("texts");

        json query;
        if (body.count("query") == 1) {
            query = body.at("query");
            if (!query.is_string()) {
                res->error(format_error_response("\"query\" must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        } else {
            res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::vector<std::string> documents = json_value(body, "documents",
                                             json_value(body, "texts", std::vector<std::string>()));
        if (documents.empty()) {
            res->error(format_error_response("\"documents\" must be a non-empty string array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        int top_n = json_value(body, "top_n", (int)documents.size());

        // create and queue the task
        json responses = json::array();
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            tasks.reserve(documents.size());
            for (size_t i = 0; i < documents.size(); i++) {
                auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.get_mctx(), query, documents[i]);
                server_task task = server_task(SERVER_TASK_TYPE_RERANK);
                task.id     = rd.get_new_id();
                task.tokens = std::move(tmp);
                tasks.push_back(std::move(task));
            }
            rd.post_tasks(std::move(tasks));
        }

        // wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);

        // collect results
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
                responses.push_back(res->to_json());
            }
        }

        // write JSON response
        json root = format_response_rerank(
            body,
            meta->model_name,
            responses,
            is_tei_format,
            documents,
            top_n);

        res->ok(root);
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

json server_routes::get_model_info() const {
    return json {
        {"id",       meta->model_name},
        {"aliases",  meta->model_aliases},
        {"tags",     meta->model_tags},
        {"object",   "model"},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta->model_vocab_type},
            {"n_vocab",     meta->model_vocab_n_tokens},
            {"n_ctx",       meta->slot_n_ctx},
            {"n_ctx_train", meta->model_n_ctx_train},
            {"n_embd",      meta->model_n_embd_inp},
            {"n_params",    meta->model_n_params},
            {"size",        meta->model_size},
        }},
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    if (ctx_server.needs_deferred_mmproj_load() && prompt_json_requests_media(prompt)) {
        std::string err_msg;
        error_type err_kind = ERROR_TYPE_SERVER;
        if (!ensure_mmproj_loaded(req.should_stop, err_msg, err_kind)) {
            if (!req.should_stop || !req.should_stop()) {
                res->error(format_error_response(err_msg, err_kind));
            }
            return res;
        }
    }

    auto tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.get_mctx(), prompt, true, true);
    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize");
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}
