#pragma once

// Private implementation header shared between moe_runtime.cpp and moe_local_api.cpp.
// Internal to Android-App/MobiInfer-Android/app/src/main/cpp/; NOT part of moe_runtime.h public API.

#include "moe_runtime.h"
#include "local_api_status.h"
#include "local_api_telemetry.h"
#include "moe_kvsnap.h"
#include "moe_pressure_bridge.h"
#include "android_env_guard.h"
#include "src/llama-ext.h"
#include "src/llama-kv-snapshot-store.h"
#include "src/llama-thread-affinity.h"
#include "moe_memory.h"
#include "moe_config.h"
#include "logging.h"
#include "server-common.h"
#include "server-context.h"
#include "server-http.h"
#include "chat.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct MoeRuntime::Impl {
    // Declared first so it is destroyed LAST (after server/worker teardown)
    // and unwinds cleanly even if the MoeRuntime constructor throws.
    mobiinfer::ScopedEnvGuard env_guard;
    common_params params;
    std::unique_ptr<server_context> server;
    std::mutex api_mutex;
    std::unique_ptr<server_routes> api_routes;
    const server_context * api_routes_owner = nullptr;
    std::unique_ptr<server_http_context> api_http;
    std::atomic<int> api_port{0};
    std::string api_bind_host;
    mobiinfer::LocalApiKeyVerifier active_key_verifier;
    std::string api_model_id;
    std::string api_internal_token = mobiinfer::generate_internal_token();
    mobiinfer::LocalApiTelemetry api_telemetry;
    std::unique_ptr<server_response_reader> reader;
    std::thread worker;
    std::thread boot_pacer;
    std::mutex boot_pacer_mutex;
    std::condition_variable boot_pacer_cv;
    bool boot_pacer_stop = false;
    std::atomic<bool> request_active{false};
    std::atomic<int> api_active_requests{0};
    std::atomic<int> api_active_app_requests{0};
    std::atomic<int> api_active_external_requests{0};
    std::atomic<uint64_t> slot_external_seq{0};
    std::atomic<bool> cancel_requested{false};
    std::atomic<bool> llm_borrowed{false};
    std::mutex failure_mutex;
    std::atomic<bool> worker_failed{false};
    std::string worker_failure;
    std::string last_error;

    bool failed() const {
        return worker_failed.load(std::memory_order_acquire);
    }

    // Stops the active HTTP server socket without letting blocked client I/O
    // or server_response_reader polling stall llamaDispatcher across rebind or
    // unload. Caller must hold api_mutex.
    void stop_api_http_locked(bool reset_routes);

    // Re-arms the worker-thread pressure callback and spawns the embedded
    // server_context start_loop() worker thread after a zero-reload park/borrow.
    void respawn_server_worker();

    void check_worker() {
        std::lock_guard<std::mutex> lock(failure_mutex);
        if (!worker_failure.empty()) throw std::runtime_error(worker_failure);
    }

    void fail_worker(const char * detail) {
        std::lock_guard<std::mutex> lock(failure_mutex);
        worker_failure = std::string("Inference stopped; reload the model. ") + detail;
        worker_failed.store(true, std::memory_order_release);
        LOGe("MoE runtime: worker failed: %s", worker_failure.c_str());
    }
    std::vector<common_chat_msg> messages;
    std::vector<raw_buffer> files;
    std::string pending_media;
    size_t pending_file_count = 0; // Uncommitted trailing entries in files.
    std::optional<common_chat_msg> pending_user_turn;
    std::string response;
    std::string reasoning;
    bool reasoning_started = false;
    bool reasoning_closed = false;
    std::atomic<bool> thinking{false};
    std::atomic<float> sampling_temp{mobiinfer::kSamplingTempDefault};
    mobiinfer::RuntimeSamplingOverride runtime_sampling_override{};
    mutable std::mutex residual_proj_mtx;
    std::string residual_proj_path;
    float residual_proj_scale = 0.0f;

    bool run_set_residual_proj_sync(const std::string & path,
                                    float scale,
                                    bool * out_state_changed = nullptr) {
        if (out_state_changed) {
            *out_state_changed = false;
        }
        // The preceding generation may have been cancelled to free its slot.
        // Its cancellation flag does not govern this separate control task.
        if (!server || !worker.joinable() || llm_borrowed.load(std::memory_order_acquire) || failed()) {
            return false;
        }
        auto rd = server->get_response_reader();
        server_task task(SERVER_TASK_TYPE_SET_RESIDUAL_PROJ);
        task.id = rd.get_new_id();
        task.residual_proj.path = path;
        task.residual_proj.scale = scale;
        rd.post_task(std::move(task));
        auto res = rd.next([this] { return failed(); });
        if (!res || res->is_error()) {
            return false;
        }
        auto * rp_res = dynamic_cast<server_task_result_set_residual_proj *>(res.get());
        if (!rp_res) {
            return false;
        }
        if (out_state_changed) {
            *out_state_changed = rp_res->state_changed;
        }
        return rp_res->ok;
    }

    bool run_set_image_token_limits_sync(int min_tokens, int max_tokens, int max_slice_nums = 0, bool * out_applied_live = nullptr) {
        if (out_applied_live) {
            *out_applied_live = false;
        }
        if (!server || !worker.joinable() || llm_borrowed.load(std::memory_order_acquire) || failed()) {
            return false;
        }
        auto rd = server->get_response_reader();
        server_task task(SERVER_TASK_TYPE_SET_IMAGE_TOKEN_LIMITS);
        task.id = rd.get_new_id();
        task.image_token_limits.min_tokens = min_tokens;
        task.image_token_limits.max_tokens = max_tokens;
        task.image_token_limits.max_slice_nums = max_slice_nums;
        rd.post_task(std::move(task));
        auto res = rd.next([this] { return failed(); });
        if (!res || res->is_error()) {
            return false;
        }
        auto * lim_res = dynamic_cast<server_task_result_set_image_token_limits *>(res.get());
        if (!lim_res) {
            return false;
        }
        if (out_applied_live) {
            *out_applied_live = lim_res->applied_live;
        }
        return lim_res->ok;
    }

    bool is_moe = true;
    std::string backend_code = "hexagon";
    std::atomic<bool> vision_htp{true};
    bool unload_mmproj_after_encode = false;
    bool dspark = true;
    // Filled once after all load retries and before starting the server worker.
    std::string active_draft_family;
    bool cache_prompt = false;
    int64_t request_start = 0;
    int64_t first_token = 0;
    std::string directory;
    std::string vision_path;
    std::atomic<bool> vision_loaded{false};
    std::atomic<bool> mmproj_prewarm_in_flight{false};
    bool elastic_active = false;
    bool kv_paged_active = false;
    bool kv_streaming_upfront = false;
    bool chunk_paging_active = false;
    bool custom_cache_override = false;
    bool custom_ubatch_override = false;
    bool custom_prefetch_override = false;
    bool custom_chunk_slots_override = false;
    bool custom_k8_backings_override = false;
    bool custom_budget_chunks_override = false;
    bool custom_prefill_banks_override = false;
    bool auto_prefill_banks_eligible = false;
    int min_quant_group_layers = 0;
    int prefill_banks = 1;
    MoeMemoryProbe memory_probe{};

    int resolve_auto_prefill_banks(int base_banks, int total_w) const {
        // Under phase_reuse=1 (!dynamic_window, !chunk_paging, !baseless_pool, n_htp=1),
        // llama-model.cpp allocates max(prefill_total, group_total) per quant group.
        // 2 prefill banks (2 * n_expert slots) add zero extra RAM iff every quant group
        // spans at least 2 * n_expert slots (min_quant_group_layers * total_w >= 2 * n_expert).
        if (auto_prefill_banks_eligible && !chunk_paging_active &&
            min_quant_group_layers > 0 && memory_probe.n_expert > 0 &&
            (int64_t) min_quant_group_layers * total_w >= 2LL * memory_probe.n_expert) {
            return std::max(base_banks, 2);
        }
        return base_banks;
    }
    bool benchmark_eager_mmproj = false;
    std::string label;
    int benchmark_max_tokens = 0;
    std::vector<std::string> benchmark_prompt_files;
    size_t benchmark_turn_idx = 0;
    int memory_budget_mb = 6000;
    int image_min_tokens = -1;
    int image_max_tokens = -1;
    int image_max_slice_nums = -1;
    int cache_slots = 0;
    int prefetch = 0;
    bool custom_layer_windows = false;
    int ready = 1;    // LLAMA_MOE_EXPERT_READY (runtime.json "ready")
    int refresh = 1;  // LLAMA_MOE_PREFETCH_REFRESH (runtime.json "refresh")
    bool context_truncated = false;
    std::array<double, 5> last_performance_stats = {0.0, 0.0, 0.0, 0.0, 0.0};

    // Persisted System Prompt `.kvsnap` state (Feature #3A).
    bool kvsnap_enabled = true;
    size_t kvsnap_max_entries = 3;
    uint64_t kvsnap_max_bytes = 256ULL * 1024ULL * 1024ULL;
    std::string kvsnap_dir_override;
    std::unique_ptr<mobiinfer::KvSnapStore> kvsnap_store;

    // Disk-backed LRU session KV snapshot store for long-document / long-chat prefill skip.
    // Guarded by kv_snapshot_mtx so live store reopens from JNI never race server lifecycle
    // transitions (start/retry/vision reload/destructor) on llamaDispatcher.
    mutable std::mutex                       kv_snapshot_mtx;
    server_context                         * kv_snap_server = nullptr;
    std::shared_ptr<llama_kv_snapshot_store> session_kv_snapshot_store;
    std::shared_ptr<std::atomic<bool>>       session_kv_snapshot_enabled_flag;
    uint32_t                                 session_kv_snapshot_min_tokens = k_llama_kv_snapshot_default_min_tokens;

    // Last turn diagnostics captured for legacy JNI submit()/next() path (including
    // system-prompt `.kvsnap` overlay, which is only exercised on the legacy JNI path).
    mutable std::mutex                       last_diag_mtx;
    std::string                              last_sysprompt_kvsnap_status = "not_applicable";
    int32_t                                  last_sysprompt_kvsnap_tokens = 0;
    double                                   last_sysprompt_kvsnap_ms     = 0.0;
    bool                                     last_submit_was_legacy_jni   = false;
    double                                   last_legacy_ttft_ms          = 0.0;
    uint64_t model_file_size = 0;
    int64_t model_file_mtime_ns = 0;
    // server_kv_snapshot_experts_identity(params.moe_experts), captured when the experts are configured.
    std::string experts_file_identity;
    uint64_t draft_file_size = 0;
    int64_t draft_file_mtime_ns = 0;
    bool kvsnap_fresh_conversation = true;
    std::string kvsnap_preloaded_key;
    std::string kvsnap_preloaded_prefix;
    uint64_t kvsnap_preloaded_ext_seq = 0;
    int32_t kvsnap_preloaded_tokens = 0;
    double kvsnap_preloaded_load_ms = 0.0;

    void reset_server_safely() {
        {
            std::lock_guard<std::mutex> lock(kv_snapshot_mtx);
            kv_snap_server = nullptr;
        }
        server.reset();
    }

    bool is_sysprompt_kvsnap_enabled() const {
        if (!kvsnap_enabled) {
            return false;
        }
        std::shared_ptr<std::atomic<bool>> flag;
        {
            std::lock_guard<std::mutex> lock(kv_snapshot_mtx);
            flag = session_kv_snapshot_enabled_flag;
        }
        if (flag && !flag->load(std::memory_order_acquire)) {
            return false;
        }
        return true;
    }

    bool init_kvsnap_store() {
        if (!kvsnap_enabled) {
            kvsnap_store.reset();
            return false;
        }
        std::string root = kvsnap_dir_override;
        if (root.empty()) {
            root = mobiinfer::pressure_controller().resolve_sysprompt_kvsnap_dir();
        }
        if (root.empty()) {
            kvsnap_store.reset();
            return false;
        }
        mobiinfer::KvSnapConfig cfg{};
        cfg.max_entries = kvsnap_max_entries;
        cfg.max_total_bytes = kvsnap_max_bytes;
        kvsnap_store = std::make_unique<mobiinfer::KvSnapStore>(root, cfg);
        kvsnap_store->sweep_temp_files();
        (void) kvsnap_store->evict_to_quota();
        const auto st = kvsnap_store->stats();
        LOGi("MoE runtime: kvsnap store ready: dir=%s entries=%zu/%zu bytes=%.2f/%.1f MiB",
             root.c_str(), st.entry_count, cfg.max_entries,
             st.total_bytes / (1024.0 * 1024.0), cfg.max_total_bytes / (1024.0 * 1024.0));
        return true;
    }

    bool is_cancelled_or_failed() {
        return cancel_requested.load(std::memory_order_acquire) || failed();
    }

    bool build_sysprompt_kvsnap_key(const std::string & sys_text,
                                    bool enable_thinking,
                                    std::string & out_sys_prefix,
                                    std::string & out_key) const {
        if (sys_text.empty() || !server || !worker.joinable() ||
            llm_borrowed.load(std::memory_order_acquire) || vision_loaded) {
            return false;
        }
        llama_context * ctx = server->get_llama_context();
        if (!ctx) {
            return false;
        }
        const auto meta = server->get_meta();
        common_chat_msg sys_msg;
        sys_msg.role = "system";
        sys_msg.content = sys_text;
        common_chat_templates_inputs inputs;
        inputs.messages = {sys_msg};
        inputs.use_jinja = meta.chat_params.use_jinja;
        inputs.add_generation_prompt = false;
        inputs.enable_thinking = enable_thinking;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        common_chat_params formatted{};
        try {
            formatted = common_chat_templates_apply(meta.chat_params.tmpls.get(), inputs);
        } catch (const std::exception & e) {
            LOGw("MoE runtime: kvsnap chat template apply failed (%s); falling back to normal prefill",
                 e.what());
            return false;
        }
        if (formatted.prompt.empty()) {
            return false;
        }
        out_sys_prefix = formatted.prompt;

        const char * tmpl_raw = llama_model_chat_template(llama_get_model(ctx), nullptr);
        std::string tmpl_material;
        if (tmpl_raw) {
            tmpl_material.assign(tmpl_raw);
        }
        tmpl_material.push_back('\0');
        tmpl_material.append(out_sys_prefix);
        tmpl_material.push_back('\0');
        tmpl_material.push_back(enable_thinking ? '1' : '0');

        std::string spec_sig;
        spec_sig.reserve(48);
        spec_sig.append(dspark ? "d1:" : "d0:");
        spec_sig.append(std::to_string(params.speculative.draft.n_max));
        spec_sig.push_back(':');
        for (const auto stype : params.speculative.types) {
            spec_sig.append(std::to_string(static_cast<int>(stype)));
            spec_sig.push_back(',');
        }
        if (dspark && (params.speculative.draft.cache_type_k != GGML_TYPE_F16 ||
                       params.speculative.draft.cache_type_v != GGML_TYPE_F16)) {
            spec_sig.append("|dkv=");
            spec_sig.append(ggml_type_name(params.speculative.draft.cache_type_k));
            spec_sig.push_back('/');
            spec_sig.append(ggml_type_name(params.speculative.draft.cache_type_v));
        }
        {
            const llama_model * model = llama_get_model(ctx);
            if (model && llama_model_has_residual_proj(model)) {
                const float rp_scale = llama_model_get_residual_proj_scale(model);
                if (std::isfinite(rp_scale) && rp_scale > 0.0f) {
                    char scale_buf[32];
                    std::snprintf(scale_buf, sizeof(scale_buf), "%.4f", (double) rp_scale);
                    std::string rp_path;
                    {
                        std::lock_guard<std::mutex> lock(residual_proj_mtx);
                        rp_path = residual_proj_path;
                    }
                    spec_sig.append("|rproj=");
                    spec_sig.append(scale_buf);
                    if (!rp_path.empty()) {
                        spec_sig.push_back(':');
                        spec_sig.append(rp_path);
                    }
                }
            }
        }

        if (!params.moe_experts.empty()) {
            // Expert shards live outside the main GGUF and can be updated in place.
            spec_sig.append("|experts=");
            spec_sig.append(params.moe_experts);
            spec_sig.append(experts_file_identity);
        }

        mobiinfer::KvSnapFingerprint fp{};
        fp.model_path = params.model.path;
        fp.model_size = model_file_size;
        fp.model_mtime_ns = model_file_mtime_ns;
        fp.draft_model_path = params.speculative.draft.mparams.path;
        fp.draft_model_size = fp.draft_model_path.empty() ? 0 : draft_file_size;
        fp.draft_model_mtime_ns = fp.draft_model_path.empty() ? 0 : draft_file_mtime_ns;
        fp.speculative_mode = spec_sig;
        fp.n_ctx = params.n_ctx;
        fp.kv_type_k = ggml_type_name(params.cache_type_k);
        fp.kv_type_v = ggml_type_name(params.cache_type_v);
        fp.kv_paged = kv_paged_active;
        llama_kv_attn_rot_dims(ctx, &fp.attn_rot_k, &fp.attn_rot_v);
        fp.system_prompt = sys_text;
        fp.chat_template_hash = mobiinfer::kvsnap_sha256_hex(tmpl_material);
        out_key = fp.compute_key();
        return mobiinfer::KvSnapStore::is_valid_key(out_key);
    }

    bool run_slot_erase_sync() {
        if (!server || !worker.joinable() || llm_borrowed.load(std::memory_order_acquire) || is_cancelled_or_failed()) {
            return false;
        }
        auto rd = server->get_response_reader();
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = 0;
        rd.post_task(std::move(task));
        auto res = rd.next([this] { return is_cancelled_or_failed(); });
        return res && !res->is_error();
    }

    bool run_slot_restore_sync(const std::string & snap_path,
                               const std::string & key,
                               size_t & out_tokens,
                               size_t & out_bytes,
                               double & out_ms) {
        out_tokens = 0;
        out_bytes = 0;
        out_ms = 0.0;
        if (!server || !worker.joinable() || llm_borrowed.load(std::memory_order_acquire) ||
            is_cancelled_or_failed() || vision_loaded) {
            return false;
        }
        (void) run_slot_erase_sync();
        if (is_cancelled_or_failed()) {
            return false;
        }
        auto rd = server->get_response_reader();
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = 0;
        task.slot_action.filename = key + ".kvsnap";
        task.slot_action.filepath = snap_path;
        rd.post_task(std::move(task));
        auto res = rd.next([this] { return is_cancelled_or_failed(); });
        if (!res || res->is_error()) {
            (void) run_slot_erase_sync();
            return false;
        }
        if (auto * sl = dynamic_cast<server_task_result_slot_save_load *>(res.get())) {
            if (sl->n_tokens == 0 || sl->n_bytes == 0) {
                (void) run_slot_erase_sync();
                return false;
            }
            out_tokens = sl->n_tokens;
            out_bytes = sl->n_bytes;
            out_ms = sl->t_ms;
            return true;
        }
        (void) run_slot_erase_sync();
        return false;
    }

    bool run_sysprompt_prefill_and_save_sync(const std::string & sys_prefix,
                                             const std::string & key) {
        if (!server || !worker.joinable() || llm_borrowed.load(std::memory_order_acquire) ||
            is_cancelled_or_failed() || vision_loaded || !kvsnap_store) {
            return false;
        }
        (void) run_slot_erase_sync();
        if (is_cancelled_or_failed()) {
            return false;
        }

        double prefill_ms = 0.0;
        int32_t prompt_n = 0;
        {
            auto rd = server->get_response_reader();
            server_task task(SERVER_TASK_TYPE_COMPLETION);
            task.id = rd.get_new_id();
            task.cli = true;
            task.cli_prompt = sys_prefix;
            task.params.n_predict = 0;
            task.params.stream = false;
            task.params.return_progress = false;
            task.params.cache_prompt = false;
            task.params.timings_per_token = false;
            task.params.sampling = params.sampling;
            task.params.speculative = params.speculative;
            rd.post_task(std::move(task));

            bool got_final = false;
            while (auto res = rd.next([this] { return is_cancelled_or_failed(); })) {
                if (res->is_error()) {
                    (void) run_slot_erase_sync();
                    return false;
                }
                if (auto * fin = dynamic_cast<server_task_result_cmpl_final *>(res.get())) {
                    prefill_ms = fin->timings.prompt_ms;
                    prompt_n = fin->timings.prompt_n;
                    got_final = true;
                    break;
                }
            }
            if (is_cancelled_or_failed()) {
                return false;
            }
            if (!got_final || prompt_n < 4) {
                // Keep slot state if prefill worked, or clean up if nothing ran.
                return got_final && prompt_n > 0;
            }
        }

        const std::string staged_path = kvsnap_store->make_staging_path(key);
        if (staged_path.empty()) {
            return true; // Slot 0 still holds the freshly prefilled system prompt.
        }
        auto rd = server->get_response_reader();
        server_task save_task(SERVER_TASK_TYPE_SLOT_SAVE);
        save_task.id = rd.get_new_id();
        save_task.slot_action.id_slot = 0;
        save_task.slot_action.filename = key + ".kvsnap";
        save_task.slot_action.filepath = staged_path;
        rd.post_task(std::move(save_task));
        auto res = rd.next([this] { return is_cancelled_or_failed(); });
        if (res && !res->is_error()) {
            if (auto * sl = dynamic_cast<server_task_result_slot_save_load *>(res.get())) {
                if (sl->n_tokens >= 4 && sl->n_bytes > 0) {
                    const bool committed = kvsnap_store->commit_staged(key, staged_path, sl->n_tokens);
                    LOGi("MoE runtime: kvsnap SAVE key=%.12s tokens=%zu bytes=%zu prefill_ms=%.1f save_ms=%.1f committed=%d",
                         key.c_str(), sl->n_tokens, sl->n_bytes, prefill_ms, sl->t_ms, committed ? 1 : 0);
                    return true;
                }
            }
        }
        std::error_code rm_ec;
        std::filesystem::remove(staged_path, rm_ec);
        std::filesystem::remove(staged_path + ".dft", rm_ec);
        LOGw("MoE runtime: kvsnap SAVE failed for key=%.12s (continuing with in-memory prefix)", key.c_str());
        return !is_cancelled_or_failed();
    }

    void stop_boot_pacer() {
        {
            std::lock_guard<std::mutex> lock(boot_pacer_mutex);
            boot_pacer_stop = true;
        }
        boot_pacer_cv.notify_all();
        if (boot_pacer.joinable()) {
            boot_pacer.join();
        }
        {
            std::lock_guard<std::mutex> lock(boot_pacer_mutex);
            boot_pacer_stop = false;
        }
    }

    void start_boot_pacer_if_needed() {
        stop_boot_pacer();
        if (!server || llm_borrowed.load(std::memory_order_acquire)) {
            return;
        }
        llama_context * ctx = server->get_llama_context();
        if (!ctx || !llama_moe_progressive_boot_pending(ctx)) {
            return;
        }
        boot_pacer = std::thread([this, ctx] {
            llama_configure_worker_thread("moe-boot-pacer", llama_worker_class::background_io);
            while (true) {
                {
                    std::unique_lock<std::mutex> lock(boot_pacer_mutex);
                    boot_pacer_cv.wait_for(lock, std::chrono::milliseconds(40), [this] {
                        return boot_pacer_stop;
                    });
                    if (boot_pacer_stop) {
                        break;
                    }
                }
                if (!llama_moe_progressive_boot_pending(ctx) || failed()) {
                    break;
                }
                if (!request_active.load(std::memory_order_acquire) &&
                    api_active_requests.load(std::memory_order_acquire) == 0) {
                    mobiinfer::pressure_controller().kick_progressive_boot();
                    server->wakeup();
                }
            }
        });
    }

    // Drop the media staged for a user turn that will not be committed, so it
    // cannot attach to the next prompt. Committed history keeps its files.
    void discard_pending_media() {
        files.resize(files.size() - std::min(pending_file_count, files.size()));
        pending_file_count = 0;
        pending_media.clear();
    }

    void finish() {
        request_active.store(false, std::memory_order_release);
        if (pending_user_turn) {
            // The submitted turn never produced output and is not committed.
            discard_pending_media();
        }
        pending_user_turn.reset();
        if (!response.empty() || !reasoning.empty()) {
            common_chat_msg msg;
            msg.role = "assistant";
            msg.content = response;
            msg.reasoning_content = reasoning;
            messages.push_back(std::move(msg));
        }
        response.clear();
        reasoning.clear();
        reasoning_started = false;
        reasoning_closed = false;
        reader.reset();
    }

    void apply_effective_sampling(common_params_sampling & out) const {
        const auto eff = mobiinfer::resolve_effective_sampling(
            sampling_temp.load(std::memory_order_acquire),
            runtime_sampling_override);
        out.temp           = eff.temp;
        out.top_k          = eff.top_k;
        out.top_p          = eff.top_p;
        out.penalty_repeat = eff.penalty_repeat;
        out.seed           = eff.seed;
        out.user_sampling_config |=
            COMMON_PARAMS_SAMPLING_CONFIG_TEMP |
            COMMON_PARAMS_SAMPLING_CONFIG_TOP_K |
            COMMON_PARAMS_SAMPLING_CONFIG_TOP_P |
            COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT;
    }

    // Keep server_context's shared baseline OpenAI-neutral so external Local API
    // requests can freely select greedy (temp=0 -> fast_greedy) or stochastic
    // (temp>0 -> top_k=40) without inheriting in-app top_k=1 or repeat_penalty=1.1.
    void apply_server_baseline_sampling(common_params_sampling & out) const {
        const auto base = mobiinfer::resolve_server_baseline_sampling(
            sampling_temp.load(std::memory_order_acquire),
            runtime_sampling_override);
        out.temp           = base.temp;
        out.top_k          = base.top_k;
        out.top_p          = base.top_p;
        out.penalty_repeat = base.penalty_repeat;
        out.seed           = base.seed;
        out.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_TEMP;
    }

    bool apply_vision_memory_budget(const char * reason,
                                    bool require_known_mmproj_bytes,
                                    MoeMemoryProbe & out_probe,
                                    MoeMemoryPlan & out_plan);
};
