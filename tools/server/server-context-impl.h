#pragma once

#include "server-context.h"
#include "server-chat.h"
#include "server-common.h"
#include "server-dflash-swa.h"
#include "server-http.h"
#include "server-queue.h"
#include "server-runtime-config.h"
#include "server-task.h"
#include "server-thermal-guard.h"
#include "src/llama-kv-snapshot-store.h"

#include "common.h"
#include "llama.h"
#include "mtmd.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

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
    // Target KV was restored without matching draft history for this request.
    bool spec_suspended = false;

    llama_tokens spec_draft;
    llama_tokens spec_prompt;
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

    // accepted speculative tokens already appended to prompt.tokens but not yet passed
    // through process_token(); excluded from the context-capacity check
    int32_t n_spec_pending = 0;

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

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // stats
    size_t n_sent_text = 0; // number of sent text character
    bool   n_sent_first = false; // a content partial (stream start) has been sent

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

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return spec != nullptr && !spec_suspended;
    }

    void reset_request_diagnostics(bool preserve_idle_signals);
    void prompt_save(server_prompt_cache & prompt_cache) const;
    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens);
    void prompt_clear(bool allow_processing);
    void reset();
    void init_sampler() const;
    bool need_embd() const;
    bool need_embd_pre_norm() const;
    bool can_split() const;
    bool can_batch_with(server_slot & other_slot) const;
    bool has_budget(const common_params & global_params);
    void add_token(const completion_token_output & token);
    int get_n_draft_max() const;
    void update_batch(llama_batch & batch);
    void release();
    result_timings get_timings() const;
    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop);
    void print_timings_tg();
    void print_timings_pp() const;
    void print_timings() const;
    json to_json(bool only_metrics = false) const;
    void copy_state_to(server_slot & other) const;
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
    mutable std::mutex            mctx_mtx;
    std::shared_ptr<mtmd_context> mctx_shared;
    std::atomic<mtmd_context *> mctx_atomic{nullptr};
    std::atomic<bool>           mtmd_ready{false};
    std::atomic<bool>           mtmd_allow_image{false};
    std::atomic<bool>           mtmd_allow_audio{false};
    std::atomic<bool>           deferred_mmproj_configured{false};
    const llama_vocab * vocab = nullptr;

    // batch.embd capacity (in tokens) and whole-batch embedding flag for
    // media embedding batch prefill (prefill_media_embd_batch).
    int32_t batch_cap          = 0;
    int32_t batch_pos_cap_mult = 1;
    bool    batch_is_embd      = false;

    void publish_mctx(mtmd_context * raw) {
        std::shared_ptr<mtmd_context> next;
        if (raw != nullptr) {
            next = std::shared_ptr<mtmd_context>(raw, [](mtmd_context * p) {
                if (p != nullptr) {
                    mtmd_free(p);
                }
            });
        }
        std::shared_ptr<mtmd_context> prev;
        {
            std::lock_guard<std::mutex> lock(mctx_mtx);
            prev = std::move(mctx_shared);
            mctx_shared = std::move(next);
            mctx = raw;
            mctx_atomic.store(raw, std::memory_order_release);
        }
        prev.reset();
    }

    std::shared_ptr<mtmd_context> get_mctx_shared() const {
        std::lock_guard<std::mutex> lock(mctx_mtx);
        return mctx_shared;
    }

    // Atomically checks encoder weight residency and pins mctx_shared under
    // mctx_mtx so HTTP threads never observe an unloaded shell for media
    // preprocessing and the worker cannot unload while a caller holds it.
    bool acquire_ready_mctx_shared(std::shared_ptr<mtmd_context> * out_mctx) const {
        std::lock_guard<std::mutex> lock(mctx_mtx);
        if (!mtmd_ready.load(std::memory_order_acquire)) {
            if (out_mctx) {
                out_mctx->reset();
            }
            return false;
        }
        if (out_mctx) {
            *out_mctx = mctx_shared;
        }
        return true;
    }

    bool can_load_or_reload_mmproj() const {
        return deferred_mmproj_configured.load(std::memory_order_acquire) ||
               mctx_atomic.load(std::memory_order_acquire) != nullptr;
    }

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

    // note: chat_params must not be refreshed upon exiting sleeping state
    server_chat_params chat_params;

    server_context_impl();
    ~server_context_impl();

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
    int32_t next_draft_slot = 0; // first slot in the next round of verification row allocation

    // Optional disk-backed LRU session KV snapshot store for long-document / long-chat prefill skip.
    // Guarded by kv_snapshot_mtx so live reconfiguration from host/JNI threads never races
    // shared_ptr reads on the server worker loop.
    mutable std::mutex                       kv_snapshot_mtx;
    std::shared_ptr<llama_kv_snapshot_store> kv_snapshot_store;
    // Weight-file identities captured in load_model (see server_kv_snapshot_file_identity).
    std::string                              kv_snapshot_model_fid;
    std::string                              kv_snapshot_experts_fid;
    std::string                              kv_snapshot_draft_fid;
    // Set once expert files are seen to differ from the loaded identity; persisted snapshots are
    // then disabled until the model is loaded again (the string is used by the inference worker only).
    mutable std::string                      kv_snapshot_experts_drift;
    mutable std::atomic<bool>                kv_snapshot_weights_drifted{false};
    std::shared_ptr<std::atomic<bool>>       kv_snapshot_enabled_flag = std::make_shared<std::atomic<bool>>(false);
    uint32_t                                 kv_snapshot_min_tokens   = k_llama_kv_snapshot_default_min_tokens;
    static constexpr int32_t                 k_kv_snapshot_min_new_tokens_resave = 2048;
    server_context::kv_diag_log_cb_t         kv_diag_log_cb;
    server_context::checkpoint_budget_cb_t   checkpoint_budget_cb;
    mutable std::mutex                       last_request_diag_mtx;
    result_mobi_diagnostics                  last_request_diag;
    std::string                              loaded_residual_proj_path;
    server_deferred_mmproj_config            deferred_mmproj;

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
    bool mmproj_unload_pending = false;

    bool mmproj_load_failed = false;

    bool should_unload_mmproj_after_encode() const {
        return runtime_cfg.mmproj_unload_after_encode ||
               (deferred_mmproj_configured.load(std::memory_order_acquire) && deferred_mmproj.unload_after_encode);
    }

    struct kv_snapshot_handle_state {
        std::shared_ptr<llama_kv_snapshot_store> store;
        bool     enabled    = false;
        bool     propagated = false;
        uint32_t min_tokens = k_llama_kv_snapshot_default_min_tokens;
    };

    // KV snapshot, checkpoint, and residency management (server-context-kvsnap.cpp)
    void emit_kv_diag_log(const std::string & line) const;
    static const char * kv_offload_mode_to_str(int32_t mode);
    kv_snapshot_handle_state inspect_kv_snapshot_state() const;
    std::shared_ptr<llama_kv_snapshot_store> acquire_active_kv_snapshot_store(uint32_t * out_min_tokens = nullptr) const;
    bool is_kv_snapshot_active() const;
    llama_kv_snapshot_context_spec build_kv_snapshot_spec() const;
    llama_kv_snapshot_context_spec build_kv_snapshot_draft_spec() const;
    bool draft_requires_kv_snapshot(size_t n_tokens) const;
    bool draft_state_ready_for_snapshot(const server_slot & slot, size_t n_tokens) const;
    bool is_checkpoint_usable(
            const common_prompt_checkpoint & cur,
            llama_pos                        pos_next,
            llama_pos                        pos_min_thold,
            bool                             allow_exact_tail) const;
    server_dflash_swa_plan compute_slot_dflash_swa_plan(const server_slot & slot) const;
    size_t effective_ram_prefix_tokens(
            const server_slot   & slot,
            const server_tokens & input_tokens,
            size_t                raw_lcp) const;
    bool try_restore_kv_snapshot(server_slot & slot, const server_tokens & input_tokens);
    void try_create_post_prefill_checkpoint(server_slot & slot);
    bool has_recent_kv_snapshot_prefix(
            const llama_kv_snapshot_store & store,
            const llama_kv_snapshot_context_spec & spec,
            const llama_kv_snapshot_context_spec * required_draft,
            const llama_tokens & prompt, size_t n_tokens, uint32_t min_tokens) const;

    void try_save_kv_snapshot_prefix(server_slot & slot, int32_t n_prefix);
    void try_save_kv_snapshot_after_prefill(server_slot & slot);
    bool create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max);
    bool are_all_slots_idle() const;
    void maybe_trim_kv_memory();
    void invalidate_all_slots_kv(const char * reason, bool clear_tgt, bool clear_dft);
    bool ensure_kv_resident_for_server(const char * caller);
    void slot_save_and_clear(server_slot & slot);

    // Model & context lifecycle and diagnostics (server-context-lifecycle.cpp)
    result_mobi_diagnostics build_slot_diagnostics(
            const server_slot & slot,
            const char        * overflow_override = nullptr) const;
    void record_last_request_diagnostics(const result_mobi_diagnostics & diag);
    void set_deferred_mmproj(server_deferred_mmproj_config config);
    void destroy();
    bool load_model(common_params & params, std::chrono::steady_clock::time_point mmproj_retry_until = {});
    bool init();

    // Slot scheduling, token emission, and media prefill helpers (server-context-slot.cpp)
    server_slot * get_slot_by_id(int id_slot);
    server_slot * get_available_slot(const server_task & task);
    bool try_clear_idle_slots();
    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const;
    bool launch_slot_with_task(server_slot & slot, server_task && task);
    bool process_token(completion_token_output & result, server_slot & slot);
    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const;
    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER);
    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER);
    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0);
    bool check_no_mtmd(const int id_task);
    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress,
            int32_t prompt_processed = -1);
    int32_t decode_batch_with_prompt_progress(const llama_batch & batch_view, bool prompt);
    void send_final_response(server_slot & slot);
    void send_embedding(const server_slot & slot, const llama_batch & batch);
    void send_rerank(const server_slot & slot, const llama_batch & batch);
    bool tokenize_cli_input(server_task & task);
    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot);
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && task);
    int32_t prefill_media_embd_batch(
            server_slot & slot,
            const server_tokens & input_tokens,
            int32_t n_batch_max,
            bool has_alora_pending = false);

    // Task dispatch (server-context-tasks.cpp)
    bool reload_mmproj_weights_worker(std::string & err_msg);
    void try_unload_mmproj_after_encode(bool allow_generating_slots);
    void process_single_task(server_task && task);

    // Core decode & speculative slot loop (server-context.cpp)
    void handle_sleeping_state(bool new_state);
    int32_t prefill_warm_tail() const;
    int32_t prefill_batch_limit(const server_slot & slot, int32_t capacity) const;
    void update_slots();

    int get_slot_n_ctx() {
        return slots.back().n_ctx;
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }
};

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_http_res {
    server_response_reader rd;
    server_queue * sleep_hold = nullptr;
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            // keep the server awake while this handler may touch ctx_server
            queue_tasks.wait_until_no_sleep(/*hold=*/true);
            sleep_hold = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (sleep_hold) {
            sleep_hold->release_sleep_hold();
        }
    }
    server_res_generator(const server_res_generator &) = delete;
    server_res_generator & operator=(const server_res_generator &) = delete;
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};
