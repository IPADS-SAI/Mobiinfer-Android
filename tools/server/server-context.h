#pragma once

#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"

#include <nlohmann/json_fwd.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>

struct server_context_impl; // private implementation
class llama_kv_snapshot_store;

struct server_kv_snapshot_stats {
    uint64_t total_bytes     = 0;
    uint64_t max_bytes       = 0;
    size_t   entry_count     = 0;
    size_t   max_entries     = 0;
    uint64_t hits            = 0;
    uint64_t misses          = 0;
    uint64_t saves           = 0;
    uint64_t evictions       = 0;
    uint64_t corrupt_removed = 0;
};

struct server_reset_conversation_result {
    bool   ok                           = false;
    bool   skipped_busy                 = false;
    bool   mmproj_unloaded              = false;
    size_t erased_tokens                = 0;
    size_t cleared_checkpoints          = 0;
    size_t cleared_prompt_cache_entries = 0;
    size_t kv_trimmed_bytes             = 0;
    size_t moe_freed_bytes              = 0;
};

struct server_context_meta {
    std::string build_info;
    std::string model_name;
    std::set<std::string> model_aliases;
    std::set<std::string> model_tags;
    std::string model_path;
    bool has_mtmd;
    bool has_inp_image;
    bool has_inp_audio;
    json json_ui_settings;            // Primary: new name
    json json_webui_settings;            // Deprecated: use json_ui_settings instead (kept for backward compat)
    int slot_n_ctx;
    enum llama_pooling_type pooling_type;

    // chat params
    server_chat_params & chat_params;
    std::map<std::string, bool> chat_template_caps;

    // tokens
    std::string bos_token_str;
    std::string eos_token_str;
    llama_token fim_pre_token;
    llama_token fim_sub_token;
    llama_token fim_mid_token;
    llama_token fim_pad_token;
    llama_token fim_rep_token;
    llama_token fim_sep_token;

    // sampling
    std::vector<llama_logit_bias> logit_bias_eog;

    // model meta
    enum llama_vocab_type model_vocab_type;
    int32_t model_vocab_n_tokens;
    int32_t model_n_ctx_train;
    int32_t model_n_embd_inp;
    uint64_t model_n_params;
    uint64_t model_size;
};

struct server_deferred_mmproj_config {
    std::string path;
    bool        use_gpu              = true;
    bool        warmup               = true;
    bool        allow_image          = true;
    bool        allow_audio          = false;
    int         image_min_tokens     = -1;
    int         image_max_tokens     = -1;
    int         image_max_slice_nums = -1;
    bool        unload_after_encode  = false;
    int64_t     retry_timeout_ms     = 60000;

    // Optional hook for on-demand media requests on the idle worker, right
    // before mtmd_init_from_file(), e.g. to free elastic MoE headroom.
    std::function<void(llama_context * ctx, bool is_cpu_fallback)> before_load;

    // Optional prewarm admission check on the idle worker, in place of before_load.
    // use_cpu covers both CPU-only configurations and a GPU-to-CPU retry.
    // Returning false leaves the projector deferred for a later attempt or real input.
    std::function<bool(llama_context * ctx, bool use_cpu)> can_prewarm;

    // Optional hook invoked on the inference worker thread immediately after
    // lazy mmproj initialization succeeds, receiving the effective use_gpu flag.
    std::function<void(bool actual_use_gpu)> on_loaded;

    // Optional hook invoked on the inference worker thread immediately after
    // a deferred mmproj is unloaded back to lazy mode (e.g. during low-memory
    // conversation reset), so embedded runtimes stay synchronized even if the
    // reset caller timed out waiting for the reply.
    std::function<void()> on_unloaded;

    // Optional custom loader override (primarily for host unit tests without a
    // real mmproj GGUF). When unset, server_context loads `path` via mtmd_init_from_file().
    struct custom_load_result {
        bool        ok          = false;
        bool        allow_image = false;
        bool        allow_audio = false;
        std::string error;
    };
    std::function<custom_load_result(llama_context * ctx, const std::string & path, bool use_gpu)> custom_loader;
};

struct server_context {
    std::unique_ptr<server_context_impl> impl;

    server_context();
    ~server_context();

    // load the model and initialize llama_context
    // returns true on success
    // Embedded callers can allow a projector-only CPU retry until this deadline.
    bool load_model(common_params & params, std::chrono::steady_clock::time_point mmproj_retry_until = {});
    bool mmproj_load_failed() const;

    // Register a deferred multimodal projector that stays unloaded during
    // text-only startup while advertising multimodal capabilities in /v1/models
    // and /props, loading on demand on the worker thread when the first
    // multimodal request arrives. Call after load_model() and before
    // server_routes::update_meta() / start_loop().
    void set_deferred_mmproj(server_deferred_mmproj_config config);
    bool has_deferred_mmproj() const;
    bool is_mmproj_loaded() const;
    bool has_mmproj_context() const;

    // this function will block main thread until termination
    void start_loop();

    // terminate main loop (will unblock start_loop)
    void terminate();

    // Reset task/result queues and transient slot state after start_loop() has
    // terminated and its worker thread has been joined, allowing start_loop()
    // to be restarted after an in-process context lease completes.
    void restart_after_park();

    // wake an idle worker loop iteration so update_slots() runs on the owner thread
    void wakeup();

    // wake all waiting response readers so stopping HTTP handlers can check should_stop() immediately
    void wakeup_responses();

    // get the underlying llama_model, can return nullptr if sleeping or unloaded
    llama_model * get_llama_model() const;

    // get the underlaying llama_context, can return nullptr if sleeping
    // not thread-safe, should only be used from the main/owner thread (never invoke
    // mutating operations such as llama_context_kv_flash_offload() concurrently while
    // start_loop() is running on another thread; use kv_flash_offload() instead)
    llama_context * get_llama_context() const;

    // queue a KV flash offload operation onto the sole start_loop() owner thread.
    // when idle_full_evict is true, defers until all slots are idle (including any
    // pending cancel tasks), drains pending idle trims, and returns bytes freed
    // (or 0 if stopped/terminated or nothing was evicted).
    size_t kv_flash_offload(bool idle_full_evict, const std::function<bool()> & should_stop = {});

    // Clear all conversation-scoped state (slot KV/recurrent state, prompt
    // checkpoints, speculative rollback buffers, RAM prompt cache, stale
    // IDLE_EVICT flash snapshots) and immediately trim paged KV pages on the
    // sole start_loop() owner thread while preserving model weights, HTP/DSP
    // sessions, and MoE base windows. When reclaim_moe_low_mb > 0 and live
    // MemAvailable is below that watermark, also reclaims excess MoE decode
    // growth slabs (shrink-only; never grows or evicts base chunks). When
    // unload_mmproj_low_mb > 0, deferred mmproj is configured, no HTTP thread
    // or queued task holds the projector, and live MemAvailable is below that
    // watermark, unloads the lazy mmproj back to deferred mode for on-demand reload.
    // With a finite deadline, only acknowledge results received before it.
    server_reset_conversation_result reset_conversation(
            int32_t                       reclaim_moe_low_mb   = 0,
            int32_t                       unload_mmproj_low_mb = 0,
            bool                          wait_if_busy         = true,
            const std::function<bool()> & should_stop          = {},
            std::chrono::steady_clock::time_point deadline    = std::chrono::steady_clock::time_point::max());

    // get the underlying draft llama_context (if speculative draft is attached), or nullptr
    // not thread-safe, should only be used from the main thread
    llama_context * get_draft_context() const;

    // get a new response reader, used by CLI application
    server_response_reader get_response_reader();

    // get server metadata (read-only), can only be called after load_model()
    // not thread-safe, should only be used from the main thread
    server_context_meta get_meta() const;

    // register a callback to be called when sleeping state changes
    // must be set before load_model() is called
    void on_sleeping_changed(std::function<void(bool)> callback);

    // Set before start_loop(). Limits only optional prompt history snapshots,
    // leaving the active KV state and speculative rollback buffers untouched.
    using checkpoint_budget_cb_t = std::function<size_t()>;
    void set_checkpoint_budget_cb(checkpoint_budget_cb_t cb);

    // Per-instance decode-owner MoE pressure callback, consumed on the worker
    // thread at the top of update_slots(). `all_slots_idle` reports whether
    // every server slot is currently idle (no active or draining request).
    // Pass nullptr to unregister.
    using moe_pressure_owner_cb_t = void (*)(llama_context * ctx, bool all_slots_idle);
    void set_moe_pressure_owner_cb(moe_pressure_owner_cb_t cb);

    // Configure disk-backed LRU session KV snapshot persistence for long prompts.
    void configure_kv_snapshot_store(
            const std::string & snapshot_dir,
            bool                enabled,
            uint64_t            max_bytes   = k_llama_kv_snapshot_default_max_bytes,
            size_t              max_entries = k_llama_kv_snapshot_default_max_entries,
            uint32_t            min_tokens  = k_llama_kv_snapshot_default_min_tokens);

    // Attach an externally owned, thread-safe llama_kv_snapshot_store + live enable flag.
    void set_kv_snapshot_store(
            std::shared_ptr<llama_kv_snapshot_store> store,
            std::shared_ptr<std::atomic<bool>>       enabled_flag,
            uint32_t                                 min_tokens = k_llama_kv_snapshot_default_min_tokens);

    void set_kv_snapshot_enabled(bool enabled);
    server_kv_snapshot_stats get_kv_snapshot_stats() const;
    void clear_kv_snapshots();

    // Optional lightweight log sink for cold-boundary `[kv-snapshot]` events so
    // embedded runtimes (e.g. Android) can mirror them into logcat without
    // forwarding noisy per-batch common_log traffic. Pass nullptr to clear.
    using kv_diag_log_cb_t = std::function<void(const char * line)>;
    void set_kv_diag_log_cb(kv_diag_log_cb_t cb);

    // Thread-safe snapshot of the most recently completed (or context-overflow
    // rejected) request's structured prefill & KV reuse diagnostics.
    result_mobi_diagnostics get_last_request_diagnostics() const;
    void clear_last_request_diagnostics();
};


// forward declarations
struct server_res_generator;

struct server_routes {
    server_routes(const common_params & params, server_context & ctx_server);

    void init_routes();

    // note: this is not thread-safe and can only when ctx_http.is_ready is false
    void update_meta(const server_context & ctx_server) {
        this->meta = std::make_unique<server_context_meta>(ctx_server.get_meta());
    }

    // handlers using lambda function, so that they can capture `this` without `std::bind`
    // they won't be called until ctx_http.is_ready is set to true
    server_http_context::handler_t get_health;
    server_http_context::handler_t get_metrics;
    server_http_context::handler_t get_slots;
    server_http_context::handler_t post_slots;
    server_http_context::handler_t get_props;
    server_http_context::handler_t post_props;
    server_http_context::handler_t post_infill;
    server_http_context::handler_t post_completions;
    server_http_context::handler_t post_completions_oai;
    server_http_context::handler_t post_chat_completions;
    server_http_context::handler_t post_responses_oai;
    server_http_context::handler_t post_transcriptions_oai;
    server_http_context::handler_t post_anthropic_messages;
    server_http_context::handler_t post_anthropic_count_tokens;
    server_http_context::handler_t post_apply_template;
    server_http_context::handler_t get_models;
    server_http_context::handler_t post_tokenize;
    server_http_context::handler_t post_detokenize;
    server_http_context::handler_t post_embeddings;
    server_http_context::handler_t post_embeddings_oai;
    server_http_context::handler_t post_rerank;
    server_http_context::handler_t get_lora_adapters;
    server_http_context::handler_t post_lora_adapters;

    // to be used in router mode
    json get_model_info() const;

private:
    bool ensure_mmproj_loaded(
            const std::function<bool()> & should_stop,
            std::string & err_msg,
            error_type & err_kind,
            std::shared_ptr<mtmd_context> * out_mctx = nullptr);
    bool ensure_mmproj_for_chat_body(
            const json & body,
            const std::function<bool()> & should_stop,
            std::unique_ptr<server_res_generator> & res,
            std::shared_ptr<mtmd_context> * out_mctx = nullptr);
    std::unique_ptr<server_res_generator> handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            std::shared_ptr<mtmd_context> pinned_mctx = nullptr);
    std::unique_ptr<server_res_generator> handle_slots_save(const server_http_req & req, int id_slot);
    std::unique_ptr<server_res_generator> handle_slots_restore(const server_http_req & req, int id_slot);
    std::unique_ptr<server_res_generator> handle_slots_erase(const server_http_req &, int id_slot);
    std::unique_ptr<server_res_generator> handle_embeddings_impl(const server_http_req & req, task_response_type res_type);

    // using unique_ptr to allow late initialization of const
    std::unique_ptr<const server_context_meta> meta;

    const common_params & params;
    const server_context_impl & ctx_server;

    server_queue & queue_tasks;
    server_response & queue_results;
    std::unique_ptr<server_res_generator> create_response(bool bypass_sleep = false);
};
