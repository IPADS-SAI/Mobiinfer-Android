#include "moe_runtime.h"
#include "moe_runtime_impl.h"
#include "android_openmp.h"
#include "android_prop_bridge.h"
#include "llama_shared_bridge.h"
#include "moe_probe.h"
#include "moe_pressure_bridge.h"
#include "moe_config.h"
#include "logging.h"
#include "server-common.h"
#include "server-context.h"
#include "chat.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __ANDROID__
#include <dlfcn.h>
#include <pthread.h>
#endif

namespace {

void moe_session_pressure_owner_cb(llama_context * ctx, bool all_slots_idle) {
    mobiinfer::pressure_controller().worker_step(ctx, all_slots_idle);
}

bool can_render_system_only(const server_context_meta & meta) {
    const auto * tmpls = meta.chat_params.tmpls.get();
    // Snapshot keys render the default template without tools or a user turn.
    return tmpls && (!meta.chat_params.use_jinja ||
        common_chat_templates_source(tmpls).find("No user query found in messages") == std::string::npos);
}

// Sentinel stored in MoeRuntime::Impl::kvsnap_preloaded_tokens when
// MoeRuntime::reset() fails or times out before server_context clears its
// KV/GDN/checkpoint/prompt-cache state. Valid preloaded token counts are
// strictly positive (> 0) and 0 means no preload; keeping the dirty flag in
// Impl avoids static pointer maps (ABA-free), avoids header churn, and is
// preserved across invalidateKvSnapPreload().
constexpr int32_t kResetDirtySentinel         = -1;
constexpr int64_t kConversationResetTimeoutMs = 500;

template <typename ImplT>
inline bool is_reset_dirty(const ImplT & impl) {
    return impl.kvsnap_preloaded_tokens == kResetDirtySentinel;
}

template <typename ImplT>
inline void mark_reset_dirty(ImplT & impl, const std::string & reason) {
    impl.cache_prompt              = false;
    impl.kvsnap_fresh_conversation = false;
    impl.kvsnap_preloaded_key.clear();
    impl.kvsnap_preloaded_prefix.clear();
    impl.kvsnap_preloaded_tokens   = kResetDirtySentinel;
    impl.kvsnap_preloaded_load_ms  = 0.0;
    impl.last_error                = reason;
}

template <typename ImplT>
inline void clear_local_conversation_state(ImplT & impl) {
    std::vector<common_chat_msg>().swap(impl.messages);
    std::vector<raw_buffer>().swap(impl.files);
    std::string().swap(impl.pending_media);
    impl.pending_file_count = 0;
    std::string().swap(impl.response);
    std::string().swap(impl.reasoning);
    impl.reasoning_started         = false;
    impl.reasoning_closed          = false;
    impl.cache_prompt              = false;
    impl.kvsnap_fresh_conversation = true;
    impl.kvsnap_preloaded_key.clear();
    impl.kvsnap_preloaded_prefix.clear();
    impl.kvsnap_preloaded_tokens   = 0;
    impl.kvsnap_preloaded_load_ms  = 0.0;
    impl.last_error.clear();
}

template <typename ImplT>
inline void check_not_reset_dirty(const ImplT & impl, const char * op) {
    if (is_reset_dirty(impl)) {
        throw std::runtime_error(
            std::string("Cannot ") + op +
            " while previous conversation reset is incomplete; retry reset() first");
    }
}

} // namespace

void MoeRuntime::Impl::respawn_server_worker() {
    if (!server) {
        return;
    }
    auto & pressure = mobiinfer::pressure_controller();
    pressure.set_elastic(elastic_active);
    pressure.set_kv_paged(kv_paged_active);
    pressure.set_kv_streaming_pinned(kv_streaming_upfront);
    server->set_moe_pressure_owner_cb(
            (elastic_active || kv_paged_active)
                ? &moe_session_pressure_owner_cb
                : nullptr);
    worker = std::thread([this] {
#ifdef __ANDROID__
        pthread_setname_np(pthread_self(), "mobiinfer-infer");
        const auto cpu_policy = mobiinfer::android_resolve_dense_cpu_thread_policy(
            backend_code, mobiinfer::read_android_cpu_poll_prop());
        const int blocktime_ms = mobiinfer::android_worker_blocktime_ms(
            cpu_policy, !mobiinfer::read_android_kmp_blocktime_prop().empty(),
            mobiinfer::android_env_get("OMP_WAIT_POLICY"));
        const mobiinfer::ScopedOpenmpBlocktime worker_blocktime(
            blocktime_ms > 0, blocktime_ms, 0,
            reinterpret_cast<mobiinfer::ScopedOpenmpBlocktime::SetFn>(dlsym(RTLD_DEFAULT, "kmp_set_blocktime")),
            reinterpret_cast<mobiinfer::ScopedOpenmpBlocktime::GetFn>(dlsym(RTLD_DEFAULT, "kmp_get_blocktime")));
        if (cpu_policy.pin_non_prime) {
            mobiinfer::pin_current_thread_non_prime();
        }
#endif
        try {
            server->start_loop();
        } catch (const std::exception & e) {
            fail_worker(e.what());
        } catch (...) {
            fail_worker("Unknown native error");
        }
    });
}

const std::string & MoeRuntime::modelPath() const { return impl->params.model.path; }

const std::string & MoeRuntime::backendCode() const { return impl->backend_code; }

bool MoeRuntime::isBorrowed() const {
    return impl && impl->llm_borrowed.load(std::memory_order_acquire);
}

bool MoeRuntime::acquireBorrowedLlm(mobiinfer::BorrowedLlmHandles & out, int32_t sidecar_headroom_mb) {
    out = {};
    if (!impl || !impl->server || !impl->worker.joinable() || impl->failed() ||
        impl->llm_borrowed.load(std::memory_order_acquire) ||
        impl->api_active_external_requests.load(std::memory_order_acquire) > 0) {
        return false;
    }

    cancel();
    impl->stop_boot_pacer();
    {
        std::lock_guard<std::mutex> lk(impl->api_mutex);
        impl->api_telemetry.mark_stopped();
        impl->stop_api_http_locked(/*reset_routes=*/false);
    }

    if (impl->failed() ||
        impl->api_active_external_requests.load(std::memory_order_acquire) > 0) {
        return false;
    }

    // Stop routine pressure growth before the worker reclaims memory for the lease.
    impl->server->set_moe_pressure_owner_cb(nullptr);
    const int32_t headroom_mb = std::max<int32_t>(0, sidecar_headroom_mb);
    const int32_t unload_mmproj_mb = impl->server->has_deferred_mmproj() ? headroom_mb : 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
    const auto res = impl->server->reset_conversation(
            /*reclaim_moe_low_mb=*/headroom_mb,
            /*unload_mmproj_low_mb=*/unload_mmproj_mb,
            /*wait_if_busy=*/true,
            [this]() {
                return impl->failed() ||
                       impl->api_active_external_requests.load(std::memory_order_acquire) > 0;
            },
            deadline);
    if (res.mmproj_unloaded) {
        impl->vision_loaded.store(false, std::memory_order_release);
    }
    if (res.ok) {
        LOGi("MoE runtime: pre-borrow reset reclaimed tokens=%zu kv_trimmed=%.2f MiB "
             "moe_freed=%.2f MiB mmproj_unloaded=%d (headroom_mb=%d)",
             res.erased_tokens,
             (double) res.kv_trimmed_bytes / (1024.0 * 1024.0),
             (double) res.moe_freed_bytes / (1024.0 * 1024.0),
             res.mmproj_unloaded ? 1 : 0,
             headroom_mb);
    } else {
        LOGw("MoE runtime: pre-borrow reset_conversation timed out or skipped (skipped_busy=%d); reclaiming directly after park",
             res.skipped_busy ? 1 : 0);
    }

    impl->server->terminate();
    if (impl->worker.joinable()) {
        impl->worker.join();
    }

    llama_model * m = impl->server->get_llama_model();
    llama_context * c = impl->server->get_llama_context();
    if (!m || !c || impl->failed() ||
        impl->api_active_external_requests.load(std::memory_order_acquire) > 0) {
        if (!impl->failed() && impl->server) {
            impl->cancel_requested.store(false, std::memory_order_release);
            impl->server->restart_after_park();
            impl->respawn_server_worker();
            impl->start_boot_pacer_if_needed();
        }
        return false;
    }

    llama_synchronize(c);
    llama_set_embeddings(c, false);
    if (llama_memory_t mem = llama_get_memory(c)) {
        llama_memory_clear(mem, /*data=*/true);
        if (!res.ok) {
            (void) llama_memory_trim(mem);
        }
    }
    if (!res.ok) {
        if (llama_context * draft = impl->server->get_draft_context()) {
            llama_synchronize(draft);
            if (llama_memory_t mem = llama_get_memory(draft)) {
                llama_memory_clear(mem, /*data=*/true);
                (void) llama_memory_trim(mem);
            }
        }
        (void) llama_moe_reclaim_growth(c, headroom_mb);
    }

    out.model       = m;
    out.ctx         = c;
    out.n_ctx       = static_cast<int32_t>(llama_n_ctx(c));
    out.n_batch     = static_cast<int32_t>(llama_n_batch(c));
    out.n_ubatch    = static_cast<int32_t>(llama_n_ubatch(c));
    out.moe_experts = impl->params.moe_experts;
    impl->cancel_requested.store(false, std::memory_order_release);
    impl->llm_borrowed.store(true, std::memory_order_release);
    LOGi("MoE runtime: parked worker and leased resident LLM to Omni (n_ctx=%d, n_batch=%d, n_ubatch=%d)",
         out.n_ctx, out.n_batch, out.n_ubatch);
    return true;
}

void MoeRuntime::releaseBorrowedLlm() {
    if (!impl || !impl->llm_borrowed.load(std::memory_order_acquire)) {
        return;
    }
    if (impl->server) {
        if (llama_context * ctx_tgt = impl->server->get_llama_context()) {
            llama_synchronize(ctx_tgt);
            llama_set_embeddings(ctx_tgt, false);
            if (llama_memory_t mem = llama_get_memory(ctx_tgt)) {
                llama_memory_clear(mem, /*data=*/true);
                (void) llama_memory_trim(mem);
            }
        }
        if (llama_context * ctx_dft = impl->server->get_draft_context()) {
            llama_synchronize(ctx_dft);
            if (llama_memory_t dmem = llama_get_memory(ctx_dft)) {
                llama_memory_clear(dmem, /*data=*/true);
                (void) llama_memory_trim(dmem);
            }
        }
        impl->server->restart_after_park();
    }

    impl->cancel_requested.store(false, std::memory_order_release);
    impl->cache_prompt = false;
    impl->kvsnap_fresh_conversation = true;
    impl->kvsnap_preloaded_key.clear();
    impl->kvsnap_preloaded_prefix.clear();
    impl->slot_external_seq.fetch_add(1, std::memory_order_acq_rel);

    if (impl->server && !impl->failed()) {
        impl->respawn_server_worker();
    }
    impl->llm_borrowed.store(false, std::memory_order_release);
    if (impl->server && !impl->failed()) {
        impl->start_boot_pacer_if_needed();
    }
    LOGi("MoE runtime: Omni lease released; resident server worker resumed");
}

std::string MoeRuntime::lastError() const { return impl->last_error; }

void MoeRuntime::setThinking(bool enabled) {
    // Thread-safe atomic update: may be called from Android main/UI thread while
    // llamaDispatcher runs setSystemPrompt()/submit(). Both sample `thinking` once
    // and include it in the `.kvsnap` fingerprint key, so toggles naturally miss
    // any preloaded key without mutating llamaDispatcher-owned strings.
    impl->thinking.store(enabled, std::memory_order_release);
}

void MoeRuntime::setSamplingTemperature(float temp) {
    const float sanitized = mobiinfer::sanitize_ui_sampling_temperature(temp);
    impl->sampling_temp.store(sanitized, std::memory_order_release);
    if (impl->runtime_sampling_override.has_temp) {
        LOGi("MoE runtime: sampling temp updated to %.1f (overridden by runtime.json temp=%.2f)",
             (double) sanitized, (double) impl->runtime_sampling_override.temp);
    } else {
        LOGi("MoE runtime: sampling temp updated to %.1f", (double) sanitized);
    }
}

bool MoeRuntime::setResidualProjection(const std::string & path, float scale) {
    if (!std::isfinite(scale) || scale < 0.0f) {
        return false;
    }
    if (scale > 0.0f && path.empty()) {
        return false;
    }

    if (impl->server && impl->worker.joinable() && !impl->llm_borrowed.load(std::memory_order_acquire)) {
        // Dispatch through server_context's task queue onto impl->worker (strictly
        // at an idle turn boundary; never hold residual_proj_mtx across rd.next()).
        bool state_changed = false;
        const bool ok = impl->run_set_residual_proj_sync(path, scale, &state_changed);
        if (!ok) {
            LOGw("MoE runtime: worker failed to apply residual projection (scale=%.2f)", (double) scale);
            return false;
        }
        {
            std::lock_guard<std::mutex> lock(impl->residual_proj_mtx);
            if (scale == 0.0f) {
                impl->residual_proj_scale = 0.0f;
                if (!path.empty()) {
                    impl->residual_proj_path = path;
                }
            } else {
                impl->residual_proj_path = path;
                impl->residual_proj_scale = scale;
            }
        }
        if (state_changed) {
            impl->kvsnap_preloaded_key.clear();
            impl->kvsnap_preloaded_prefix.clear();
        }
        LOGi("MoE runtime: residual projection applied on worker (scale=%.2f, state_changed=%d)",
             (double) scale, state_changed ? 1 : 0);
        return true;
    }

    std::lock_guard<std::mutex> lock(impl->residual_proj_mtx);
    if (scale == 0.0f) {
        impl->residual_proj_scale = 0.0f;
        if (!path.empty()) {
            impl->residual_proj_path = path;
        }
    } else {
        impl->residual_proj_path = path;
        impl->residual_proj_scale = scale;
    }
    return true;
}

bool MoeRuntime::setImageTokenLimits(int min_tokens, int max_tokens) {
    const int eff_max = max_tokens > 0 ? max_tokens : 64;
    const int eff_min = min_tokens > 0 ? std::min(min_tokens, eff_max) : -1;
    impl->image_min_tokens = min_tokens;
    impl->image_max_tokens = max_tokens;
    impl->params.image_min_tokens = eff_min;
    impl->params.image_max_tokens = eff_max;

    if (impl->server && impl->worker.joinable() && !impl->llm_borrowed.load(std::memory_order_acquire)) {
        bool applied_live = false;
        const bool ok = impl->run_set_image_token_limits_sync(eff_min, eff_max, /*max_slice_nums=*/0, &applied_live);
        LOGi("MoE runtime: image token limits updated on worker (%d..%d, ok=%d, live_mctx=%d)",
             eff_min, eff_max, ok ? 1 : 0, applied_live ? 1 : 0);
        return ok;
    }

    LOGi("MoE runtime: image token limits stored for next start (%d..%d)", eff_min, eff_max);
    return true;
}

bool MoeRuntime::setImageMaxSliceNums(int max_slice_nums) {
    const int eff_slice = (max_slice_nums >= 1 && max_slice_nums <= 9) ? max_slice_nums : -1;
    impl->image_max_slice_nums = eff_slice;
    impl->params.image_max_slice_nums = eff_slice;

    if (impl->server && impl->worker.joinable() && !impl->llm_borrowed.load(std::memory_order_acquire)) {
        bool applied_live = false;
        const bool ok = impl->run_set_image_token_limits_sync(
            impl->params.image_min_tokens, impl->params.image_max_tokens, eff_slice, &applied_live);
        LOGi("MoE runtime: image_max_slice_nums updated on worker (%d, ok=%d, live_mctx=%d)",
             eff_slice, ok ? 1 : 0, applied_live ? 1 : 0);
        return ok;
    }

    LOGi("MoE runtime: image_max_slice_nums stored for next start (%d)", eff_slice);
    return true;
}

std::string MoeRuntime::chatTemplate() const {
    if (!impl || impl->llm_borrowed.load(std::memory_order_acquire) ||
        !impl->server || !impl->worker.joinable() || !impl->server->get_llama_context()) {
        return {};
    }
    const auto meta = impl->server->get_meta();
    if (meta.chat_params.tmpls) {
        std::string src = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");
        if (src.empty()) {
            src = common_chat_templates_source(meta.chat_params.tmpls.get());
        }
        if (!src.empty()) {
            return src;
        }
    }
    llama_context * ctx = impl->server->get_llama_context();
    if (ctx) {
        const char * raw = llama_model_chat_template(llama_get_model(ctx), /*name=*/nullptr);
        if (raw != nullptr) {
            return std::string(raw);
        }
    }
    return {};
}

void MoeRuntime::setSystemPrompt(const std::string & text) {
    check_not_reset_dirty(*impl, "set system prompt");
    impl->cancel_requested.store(false, std::memory_order_release);
    common_chat_msg msg;
    msg.role = "system";
    msg.content = text;
    impl->messages.push_back(std::move(msg));

    // Preload a validated `.kvsnap` right when a fresh conversation sets its
    // system prompt (before the user even finishes typing) so submit() pays
    // 0 ms disk I/O. On cache miss, do NOT block here — Turn 1 submit() will
    // prefill and persist atomically.
    if (impl->is_sysprompt_kvsnap_enabled() && impl->kvsnap_store && impl->kvsnap_fresh_conversation &&
        impl->messages.size() == 1 && !text.empty() && !impl->vision_loaded &&
        !impl->llm_borrowed.load(std::memory_order_acquire) &&
        !impl->reader && impl->server && impl->worker.joinable() && !impl->failed() &&
        can_render_system_only(impl->server->get_meta())) {
        const bool enable_thinking = impl->thinking.load(std::memory_order_acquire);
        std::string sys_prefix;
        std::string key;
        if (impl->build_sysprompt_kvsnap_key(text, enable_thinking, sys_prefix, key)) {
            mobiinfer::KvSnapEntry entry{};
            if (impl->kvsnap_store->lookup_and_validate(key, entry)) {
                const uint64_t ext_seq_before = impl->slot_external_seq.load(std::memory_order_acquire);
                size_t n_toks = 0;
                size_t n_bytes = 0;
                double load_ms = 0.0;
                if (impl->run_slot_restore_sync(entry.snap_path, key, n_toks, n_bytes, load_ms)) {
                    if (impl->slot_external_seq.load(std::memory_order_acquire) == ext_seq_before) {
                        impl->kvsnap_preloaded_key = key;
                        impl->kvsnap_preloaded_prefix = sys_prefix;
                        impl->kvsnap_preloaded_ext_seq = ext_seq_before;
                        impl->kvsnap_preloaded_tokens = static_cast<int32_t>(
                            std::min<size_t>(n_toks, static_cast<size_t>(std::numeric_limits<int32_t>::max())));
                        impl->kvsnap_preloaded_load_ms = load_ms;
                        impl->cache_prompt = true;
                        LOGi("MoE runtime: kvsnap preload HIT key=%.12s tokens=%zu bytes=%zu load_ms=%.1f",
                             key.c_str(), n_toks, n_bytes, load_ms);
                    } else {
                        impl->kvsnap_preloaded_key.clear();
                        impl->kvsnap_preloaded_prefix.clear();
                        impl->cache_prompt = false;
                    }
                } else {
                    LOGw("MoE runtime: kvsnap preload restore failed for key=%.12s; invalidating and falling back",
                         key.c_str());
                    impl->kvsnap_store->invalidate(key);
                    impl->kvsnap_preloaded_key.clear();
                    impl->kvsnap_preloaded_prefix.clear();
                    impl->cache_prompt = false;
                }
            }
        }
    }
}

void MoeRuntime::addImage(const uint8_t * data, size_t size) {
    if (impl->reader) throw std::runtime_error("Cannot attach an image during generation");
    check_not_reset_dirty(*impl, "attach image");
    impl->files.emplace_back(data, data + size);
    ++impl->pending_file_count;
    impl->pending_media += get_media_marker();
}

void MoeRuntime::submit(const std::string & text, int n_predict) {
    impl->check_worker();
    if (impl->llm_borrowed.load(std::memory_order_acquire)) {
        throw std::runtime_error("Resident LLM is currently leased to Omni");
    }
    if (impl->reader) throw std::runtime_error("A completion is already active");
    check_not_reset_dirty(*impl, "submit prompt");
    // From here on the staged media belongs to this attempt. If it fails or
    // returns before the request is posted, drop the media with the turn.
    struct PendingMediaRollback {
        MoeRuntime::Impl * impl;
        bool armed = true;
        ~PendingMediaRollback() {
            if (armed) {
                impl->discard_pending_media();
            }
        }
    } media_rollback{impl.get()};
    // Clear prior turn's native diagnostics at submit() entry so any pre-slot
    // failure (vision reload, template error, early cancel) never leaks Turn N-1.
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        if (impl->kv_snap_server) {
            impl->kv_snap_server->clear_last_request_diagnostics();
        }
    }
    {
        std::lock_guard<std::mutex> lock(impl->last_diag_mtx);
        impl->last_sysprompt_kvsnap_status = "not_applicable";
        impl->last_sysprompt_kvsnap_tokens = 0;
        impl->last_sysprompt_kvsnap_ms     = 0.0;
        impl->last_submit_was_legacy_jni   = true;
        impl->last_legacy_ttft_ms          = 0.0;
    }
    // The worker can reload an existing projector shell without restarting the LLM.
    if (!impl->files.empty() && !impl->vision_loaded && !impl->server->has_mmproj_context()) {
        if (impl->vision_path.empty()) {
            throw std::runtime_error("Image input requires an mmproj model");
        }
        std::ifstream projector(impl->vision_path, std::ios::binary);
        if (!projector) {
            throw std::runtime_error("Missing mmproj model: " + impl->vision_path);
        }
        // Multimodal slots, positions and DSpark state are initialized together
        // by server_context. Recreate them before submitting any image tokens.
        // Release the text runtime first so two target/draft models never coexist.
        LOGi("MoE runtime: first image: switching to vision runtime; preserving chat history");
        stopLocalApi();
        impl->stop_boot_pacer();
        auto & pressure = mobiinfer::pressure_controller();
        pressure.set_elastic(false);
        pressure.set_kv_paged(false);
        impl->server->terminate();
        if (impl->worker.joinable()) impl->worker.join();
        impl->server->set_moe_pressure_owner_cb(nullptr);
        impl->reset_server_safely();
        impl->cache_prompt = false;
        impl->kvsnap_fresh_conversation = false;
        impl->kvsnap_preloaded_key.clear();
        impl->kvsnap_preloaded_prefix.clear();
        impl->params.mmproj.path = impl->vision_path;
        MoeMemoryProbe vp{};
        MoeMemoryPlan vplan{};
        if (impl->apply_vision_memory_budget("vision reload", /*require_known_mmproj_bytes=*/false, vp, vplan)) {
            LOGi("MoE runtime: vision reload: stepping MoE cache to W=%d (cache=%d + prefetch=%d, K=%d cs=%d) for mmproj headroom",
                 impl->cache_slots + impl->prefetch, impl->cache_slots, impl->prefetch,
                 vplan.chunk.k, vplan.chunk.chunk_slots);
        }
        try {
            if (!start()) {
                const std::string detail = impl->last_error;
                throw std::runtime_error(detail.empty()
                    ? std::string("Failed to load vision runtime")
                    : ("Failed to load vision runtime: " + detail));
            }
        } catch (const std::exception & e) {
            impl->fail_worker(e.what());
            throw;
        } catch (...) {
            impl->fail_worker("Failed to load vision runtime");
            throw;
        }
    }
    std::string effective_text = text;
    if (!impl->benchmark_prompt_files.empty()) {
        const size_t idx = std::min(impl->benchmark_turn_idx, impl->benchmark_prompt_files.size() - 1);
        impl->benchmark_turn_idx++;
        const std::string & pfile = impl->benchmark_prompt_files[idx];
        const std::string full_path = (!pfile.empty() && pfile[0] == '/') ? pfile : (impl->directory + "/" + pfile);
        std::ifstream ifs(full_path, std::ios::binary);
        if (ifs) {
            std::string loaded((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            while (!loaded.empty() && (loaded.back() == '\n' || loaded.back() == '\r')) loaded.pop_back();
            if (!loaded.empty()) {
                LOGi("MoE runtime: benchmark_prompt_file[%zu]: %s (%zu bytes)", idx, full_path.c_str(), loaded.size());
                effective_text = std::move(loaded);
            }
        } else {
            LOGw("MoE runtime: benchmark_prompt_file not found: %s", full_path.c_str());
        }
    }
    common_chat_msg msg;
    msg.role = "user";
    msg.content = impl->pending_media + effective_text;
    impl->last_performance_stats = {0.0, 0.0, 0.0, 0.0, 0.0};
    impl->context_truncated = false;
    impl->reasoning_started = false;
    impl->reasoning_closed = false;
    impl->cancel_requested.store(false, std::memory_order_release);
    const bool enable_thinking = impl->thinking.load(std::memory_order_acquire);
    const auto meta = impl->server->get_meta();
    common_chat_templates_inputs inputs;
    inputs.messages = impl->messages;
    inputs.messages.push_back(msg);
    inputs.use_jinja = meta.chat_params.use_jinja;
    inputs.add_generation_prompt = true;
    inputs.enable_thinking = enable_thinking;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    auto formatted = common_chat_templates_apply(meta.chat_params.tmpls.get(), inputs);
    impl->request_start = ggml_time_ms();
    impl->first_token = 0;
    // Mark active before any `.kvsnap` save/restore so the idle progressive-boot
    // pacer never injects chunk expansion into the TTFT critical path.
    impl->request_active.store(true, std::memory_order_release);
    struct SubmitActiveGuard {
        std::atomic<bool> * flag = nullptr;
        ~SubmitActiveGuard() {
            if (flag) {
                flag->store(false, std::memory_order_release);
            }
        }
    } active_guard{&impl->request_active};

    // Feature #3A: System Prompt `.kvsnap` persistence on fresh text conversations.
    // On HIT, slot 0 already holds the system prompt KV+GDN state (preloaded in
    // setSystemPrompt() or restored here) so the user turn skips system prefill.
    // On MISS, prefill only the system prefix (n_predict=0), atomically save to
    // `<cache_dir>/kvsnap/<sha256>.kvsnap`, and immediately reuse it for this turn.
    std::string sys_kvsnap_status = "not_applicable";
    int32_t     sys_kvsnap_tokens = 0;
    double      sys_kvsnap_ms     = 0.0;
    if (impl->kvsnap_fresh_conversation) {
        const bool eligible =
            impl->is_sysprompt_kvsnap_enabled() && impl->kvsnap_store &&
            !impl->vision_loaded && impl->files.empty() &&
            impl->messages.size() == 1 &&
            impl->messages[0].role == "system" &&
            !impl->messages[0].content.empty() &&
            can_render_system_only(meta);
        if (eligible) {
            std::string sys_prefix;
            std::string key;
            if (impl->build_sysprompt_kvsnap_key(impl->messages[0].content, enable_thinking, sys_prefix, key) &&
                formatted.prompt.size() > sys_prefix.size() &&
                formatted.prompt.rfind(sys_prefix, 0) == 0) {
                const bool preload_intact =
                    impl->kvsnap_preloaded_key == key &&
                    impl->kvsnap_preloaded_prefix == sys_prefix &&
                    impl->kvsnap_preloaded_ext_seq == impl->slot_external_seq.load(std::memory_order_acquire);
                if (preload_intact) {
                    impl->cache_prompt = true;
                    sys_kvsnap_status = "hit_preloaded";
                    sys_kvsnap_tokens = impl->kvsnap_preloaded_tokens;
                    sys_kvsnap_ms     = impl->kvsnap_preloaded_load_ms;
                    LOGi("MoE runtime: kvsnap HIT (preloaded) key=%.12s", key.c_str());
                } else {
                    // Any stale preloaded state for another key/thinking mode/API turn must not be reused.
                    impl->cache_prompt = false;
                    mobiinfer::KvSnapEntry entry{};
                    bool restored = false;
                    if (impl->kvsnap_store->lookup_and_validate(key, entry)) {
                        size_t n_toks = 0;
                        size_t n_bytes = 0;
                        double load_ms = 0.0;
                        if (impl->run_slot_restore_sync(entry.snap_path, key, n_toks, n_bytes, load_ms)) {
                            impl->cache_prompt = true;
                            restored = true;
                            sys_kvsnap_status = "hit_on_submit";
                            sys_kvsnap_tokens = static_cast<int32_t>(n_toks);
                            sys_kvsnap_ms     = load_ms;
                            LOGi("MoE runtime: kvsnap HIT (on-submit) key=%.12s tokens=%zu bytes=%zu load_ms=%.1f",
                                 key.c_str(), n_toks, n_bytes, load_ms);
                        } else if (!impl->is_cancelled_or_failed()) {
                            sys_kvsnap_status = "failed_invalidated";
                            LOGw("MoE runtime: kvsnap restore failed for key=%.12s; invalidating and falling back",
                                 key.c_str());
                            impl->kvsnap_store->invalidate(key);
                        }
                    }
                    if (!restored && !impl->is_cancelled_or_failed() &&
                        impl->run_sysprompt_prefill_and_save_sync(sys_prefix, key)) {
                        impl->cache_prompt = true;
                        if (sys_kvsnap_status == "not_applicable") {
                            sys_kvsnap_status = "saved";
                        }
                    } else if (!restored && sys_kvsnap_status == "not_applicable") {
                        sys_kvsnap_status = "miss";
                    }
                }
            } else if (!impl->kvsnap_preloaded_key.empty()) {
                // Template rewrote the system prefix dynamically; do not reuse preloaded slot.
                impl->cache_prompt = false;
                sys_kvsnap_status = "skip_prefix_mismatch";
            }
        } else if (!impl->kvsnap_preloaded_key.empty()) {
            impl->cache_prompt = false;
            sys_kvsnap_status = "skip_ineligible";
        }
        impl->kvsnap_fresh_conversation = false;
        impl->kvsnap_preloaded_key.clear();
        impl->kvsnap_preloaded_prefix.clear();
    }
    {
        std::lock_guard<std::mutex> lock(impl->last_diag_mtx);
        impl->last_sysprompt_kvsnap_status = std::move(sys_kvsnap_status);
        impl->last_sysprompt_kvsnap_tokens = sys_kvsnap_tokens;
        impl->last_sysprompt_kvsnap_ms     = sys_kvsnap_ms;
        impl->last_submit_was_legacy_jni   = true;
        impl->last_legacy_ttft_ms          = 0.0;
    }

    if (impl->is_cancelled_or_failed()) {
        return;
    }

    auto reader = std::make_unique<server_response_reader>(impl->server->get_response_reader());
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader->get_new_id();
    task.cli = true;
    task.cli_prompt = formatted.prompt;
    task.cli_files = impl->files;
    if (task.cli_files.empty()) {
        task.cli_thinking_gen_prefix_byte_pos = prompt_get_thinking_gen_prefix_byte_pos(formatted);
    }
    task.params.n_predict = impl->benchmark_max_tokens > 0 ? impl->benchmark_max_tokens : n_predict;
    task.params.stream = true;
    task.params.return_progress = true;
    task.params.cache_prompt = impl->cache_prompt;
    impl->cache_prompt = true;
    task.params.timings_per_token = true;
    task.params.sampling = impl->params.sampling;
    impl->apply_effective_sampling(task.params.sampling);
    task.params.speculative = impl->params.speculative;
    task.params.chat_parser_params = common_chat_parser_params(formatted);
    if (!formatted.parser.empty()) task.params.chat_parser_params.parser.load(formatted.parser);
    LOGi("MoE runtime: request: vision=%s dspark=%d images=%zu max_tokens=%d temp=%.2f",
         impl->vision_htp.load(std::memory_order_acquire) ? "HTP" : "CPU", impl->dspark, impl->files.size(), n_predict,
         (double) task.params.sampling.temp);
    reader->post_task(std::move(task));
    impl->pending_user_turn.emplace(std::move(msg));
    media_rollback.armed = false; // finish() or the first result now owns the media
    impl->reader = std::move(reader);
    active_guard.flag = nullptr; // Ownership transferred to active request until finish().
}

std::string MoeRuntime::next(bool & done, const PrefillProgressCallback & on_progress) {
    done = false;
    if (impl->llm_borrowed.load(std::memory_order_acquire) || !impl->reader) { done = true; return {}; }
    impl->check_worker();
    while (auto result = impl->reader->next([this] { return impl->failed(); })) {
        if (result->is_error()) {
            const auto error = result->to_json().dump();
            impl->finish();
            throw std::runtime_error(error);
        }
        auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get());
        auto * final = dynamic_cast<server_task_result_cmpl_final *>(result.get());
        // Progress may arrive before prefill finishes. Keep the turn and its
        // media markers pending until the worker produces completion output.
        if (impl->pending_user_turn && ((partial && !partial->is_progress) || final)) {
            impl->messages.push_back(std::move(*impl->pending_user_turn));
            impl->pending_user_turn.reset();
            impl->pending_media.clear();
            impl->pending_file_count = 0;
        }
        if (partial) {
            if (partial->is_progress) {
                if (on_progress && partial->progress.total > 0) {
                    PrefillProgress prog{};
                    prog.processed = partial->progress.processed;
                    prog.total     = partial->progress.total;
                    prog.cache     = partial->progress.cache;
                    prog.time_ms   = partial->progress.time_ms;
                    on_progress(prog);
                }
                continue;
            }
            std::string chunk;
            for (const auto & diff : partial->oaicompat_msg_diffs) {
                if (!diff.reasoning_content_delta.empty()) {
                    if (!impl->reasoning_started) {
                        chunk += mobiinfer::kThinkOpen + "\n";
                        impl->reasoning_started = true;
                    }
                    impl->reasoning += diff.reasoning_content_delta;
                    chunk += diff.reasoning_content_delta;
                }
                if (!diff.content_delta.empty()) {
                    if (impl->reasoning_started && !impl->reasoning_closed) {
                        chunk += "\n" + mobiinfer::kThinkClose + "\n";
                        impl->reasoning_closed = true;
                    }
                    impl->response += diff.content_delta;
                    chunk += diff.content_delta;
                }
            }
            if (!chunk.empty()) {
                if (!impl->first_token) {
                    impl->first_token = ggml_time_ms();
                    LOGi("MoE runtime: first_token_ms=%lld", (long long)(impl->first_token - impl->request_start));
                }
                return chunk;
            }
        }
        if (final) {
            impl->last_performance_stats = {
                final->timings.prompt_ms,
                static_cast<double>(final->timings.prompt_n),
                final->timings.predicted_ms,
                static_cast<double>(final->timings.predicted_n),
                final->timings.vision_encode_ms
            };
            impl->context_truncated = final->truncated;
            const int64_t wall = ggml_time_ms() - impl->request_start;
            const int64_t ttft = impl->first_token ? impl->first_token - impl->request_start : -1;
            {
                std::lock_guard<std::mutex> lock(impl->last_diag_mtx);
                impl->last_legacy_ttft_ms = ttft > 0 ? static_cast<double>(ttft) : final->timings.prompt_ms;
            }
            nlohmann::json record = {
                {"vision_htp", impl->vision_htp.load(std::memory_order_acquire)}, {"dspark", impl->dspark},
                {"label", impl->label}, {"images", impl->files.size()},
                {"wall_ms", wall}, {"ttft_ms", ttft},
                {"timings", final->timings.to_json()}, {"response", impl->response}
            };
            std::ofstream(impl->directory + "/benchmark.jsonl", std::ios::app) << record.dump() << '\n';
            common_log_flush(common_log_main());
            LOGi("MoE runtime: BENCH vision=%s dspark=%d wall_ms=%lld ttft_ms=%lld timings=%s",
                 impl->vision_htp.load(std::memory_order_acquire) ? "HTP" : "CPU", impl->dspark,
                 (long long)(ggml_time_ms() - impl->request_start),
                 (long long)(impl->first_token ? impl->first_token - impl->request_start : -1),
                 final->timings.to_json().dump().c_str());
            impl->finish();
            done = true;
            return {};
        }
    }
    impl->finish();
    impl->check_worker();
    done = true;
    return {};
}

void MoeRuntime::cancel() {
    impl->cancel_requested.store(true, std::memory_order_release);
    if (impl->server && !impl->llm_borrowed.load(std::memory_order_acquire)) {
        impl->server->wakeup();
    }
    impl->finish();
}

void MoeRuntime::reset() {
    cancel();

    // Immediately clear conversation-scoped state on the sole server_context
    // worker thread (KV/GDN state, prompt checkpoints, speculative rollback
    // buffers, RAM prompt cache, stale IDLE_EVICT snapshots, paged KV trim,
    // and water-level MoE decode-growth reclaim) while keeping model weights,
    // HTP sessions, and MoE base windows hot. Skip when an external Local API
    // client owns a slot so in-app "New chat" never interferes with `:8080`.
    //
    // With a live server, preserve local history until the worker acknowledges
    // the reset. Block subsequent turns while the reset remains incomplete.
    const auto defer_external_reset = [this]() {
        const std::string err = "Conversation reset blocked by an active external Local API request; retry reset()";
        mark_reset_dirty(*impl, err);
        LOGw("MoE runtime: %s", err.c_str());
        throw std::runtime_error(err);
    };
    if (impl->failed()) {
        mark_reset_dirty(*impl, "Conversation reset failed: inference worker stopped");
        impl->check_worker();
        throw std::runtime_error(impl->last_error);
    }

    if (impl->llm_borrowed.load(std::memory_order_acquire)) {
        // Omni owns the parked context and clears its memory on release.
        check_not_reset_dirty(*impl, "reset conversation while the resident LLM is leased to Omni");
        clear_local_conversation_state(*impl);
        return;
    }

    if (!impl->server || !impl->worker.joinable()) {
        clear_local_conversation_state(*impl);
        return;
    }

    if (impl->api_active_external_requests.load(std::memory_order_acquire) > 0) {
        defer_external_reset();
    }

    int32_t configured_low_mb = 0;
    if (impl->chunk_paging_active) {
        configured_low_mb = mobiinfer::android_env_get_int_bounded(
                "LLAMA_MOE_CHUNK_SHRINK_LOW_MB", 0, 1, 65536);
    }
    const int32_t reclaim_low_mb = mobiinfer::resolve_conversation_reset_reclaim_low_mb(
            impl->elastic_active,
            impl->memory_probe.phys_ram_bytes,
            impl->memory_probe.kv_streaming,
            /*reserve_q3k_prefill=*/false,
            configured_low_mb);
    const int32_t unload_mmproj_low_mb = impl->server->has_deferred_mmproj()
            ? mobiinfer::resolve_conversation_reset_reclaim_low_mb(
                    /*elastic_active=*/true,
                    impl->memory_probe.phys_ram_bytes,
                    impl->memory_probe.kv_streaming,
                    /*reserve_q3k_prefill=*/false,
                    configured_low_mb)
            : 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kConversationResetTimeoutMs);
    bool external_request = false;
    const auto res = impl->server->reset_conversation(
            reclaim_low_mb,
            unload_mmproj_low_mb,
            /*wait_if_busy=*/true,
            [this, &external_request]() {
                external_request = impl->api_active_external_requests.load(std::memory_order_acquire) > 0;
                return impl->failed() || external_request;
            },
            deadline);
    if (res.ok) {
        if (res.mmproj_unloaded) {
            impl->vision_loaded.store(false, std::memory_order_release);
        }
        clear_local_conversation_state(*impl);
        LOGi("MoE runtime: reset reclaimed tokens=%zu checkpoints=%zu prompt_cache=%zu "
             "kv_trimmed=%.2f MiB moe_freed=%.2f MiB mmproj_unloaded=%d (reclaim_low_mb=%d)",
             res.erased_tokens,
             res.cleared_checkpoints,
             res.cleared_prompt_cache_entries,
             (double) res.kv_trimmed_bytes / (1024.0 * 1024.0),
             (double) res.moe_freed_bytes / (1024.0 * 1024.0),
             res.mmproj_unloaded ? 1 : 0,
             reclaim_low_mb);
        return;
    }

    if (impl->failed()) {
        mark_reset_dirty(*impl, "Conversation reset aborted: inference worker stopped");
        LOGw("MoE runtime: reset_conversation aborted because inference worker failed");
        impl->check_worker();
        throw std::runtime_error(impl->last_error);
    }

    if (external_request || impl->api_active_external_requests.load(std::memory_order_acquire) > 0) {
        defer_external_reset();
    }

    const std::string err = res.skipped_busy
        ? "Conversation reset rejected while inference worker was busy; retry reset()"
        : "Conversation reset timed out after 500 ms while inference worker was busy; retry reset()";
    mark_reset_dirty(*impl, err);
    LOGw("MoE runtime: reset_conversation failed without committing local clear (skipped_busy=%d): %s",
         res.skipped_busy ? 1 : 0, err.c_str());
    throw std::runtime_error(err);
}

void MoeRuntime::restore(const std::vector<RestoreTurn> & turns) {
    check_not_reset_dirty(*impl, "restore conversation");
    cancel();
    impl->messages.clear();
    impl->files.clear();
    impl->pending_media.clear();
    impl->pending_file_count = 0;
    impl->response.clear();
    for (const auto & turn : turns) {
        common_chat_msg msg;
        msg.role = turn.role;
        std::string content = turn.text;
        if (turn.role == "assistant") {
            std::string reasoning;
            std::string answer;
            if (mobiinfer::split_thinking_content(content, reasoning, answer)) {
                msg.reasoning_content = std::move(reasoning);
                content = std::move(answer);
            }
        }
        // Media markers must precede the turn's text, one per attached image,
        // mirroring addImage()/submit(). The server maps markers to cli_files
        // positionally, so the file order must match the marker order.
        for (const auto & image : turn.images) {
            content = std::string(get_media_marker()) + content;
            impl->files.emplace_back(image.begin(), image.end());
        }
        msg.content = std::move(content);
        impl->messages.push_back(std::move(msg));
    }
    // Force the next submit() to evaluate the whole restored history instead
    // of trying to reuse a (now stale) KV prefix.
    impl->cache_prompt = false;
    impl->kvsnap_fresh_conversation = false;
    impl->kvsnap_preloaded_key.clear();
    impl->kvsnap_preloaded_prefix.clear();
    LOGi("MoE runtime: restore: %zu turns, %zu images", turns.size(), impl->files.size());
}

void MoeRuntime::resetPerformanceStats() {
    impl->last_performance_stats = {0.0, 0.0, 0.0, 0.0, 0.0};
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        if (impl->kv_snap_server) {
            impl->kv_snap_server->clear_last_request_diagnostics();
        }
    }
    {
        std::lock_guard<std::mutex> lock(impl->last_diag_mtx);
        impl->last_sysprompt_kvsnap_status = "not_applicable";
        impl->last_sysprompt_kvsnap_tokens = 0;
        impl->last_sysprompt_kvsnap_ms     = 0.0;
        impl->last_submit_was_legacy_jni   = false;
        impl->last_legacy_ttft_ms          = 0.0;
    }
}

std::array<double, 5> MoeRuntime::performanceStats() const {
    return impl->last_performance_stats;
}

std::string MoeRuntime::lastRequestDiagnosticsJson() const {
    // Acquire kv_snapshot_mtx to read kv_snap_server safely against reset_server_safely().
    // Lock order: kv_snapshot_mtx -> server_context::last_request_diag_mtx (never reversed).
    result_mobi_diagnostics diag{};
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        if (!impl->kv_snap_server) {
            return "{}";
        }
        diag = impl->kv_snap_server->get_last_request_diagnostics();
    }
    if (!diag.present) {
        return "{}";
    }
    nlohmann::ordered_json j = diag.to_json();
    std::string sys_status;
    int32_t sys_tokens = 0;
    double sys_ms = 0.0;
    bool was_legacy = false;
    double legacy_ttft = 0.0;
    {
        std::lock_guard<std::mutex> lock(impl->last_diag_mtx);
        sys_status  = impl->last_sysprompt_kvsnap_status;
        sys_tokens  = impl->last_sysprompt_kvsnap_tokens;
        sys_ms      = impl->last_sysprompt_kvsnap_ms;
        was_legacy  = impl->last_submit_was_legacy_jni;
        legacy_ttft = impl->last_legacy_ttft_ms;
    }
    if (was_legacy && legacy_ttft > 0.0 && j.contains("ttft_ms")) {
        j["ttft_ms"] = legacy_ttft;
    }
    j["sysprompt_kvsnap"] = {
        {"status",  was_legacy ? sys_status : std::string("not_applicable")},
        {"tokens",  was_legacy ? sys_tokens : 0},
        {"load_ms", was_legacy ? sys_ms : 0.0},
    };
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

bool MoeRuntime::contextTruncated() const {
    return impl->context_truncated;
}

MoePressureOutcome MoeRuntime::pressureStep(int32_t low_mb, int32_t high_mb,
                                            int32_t need_mb, int32_t cooldown_ms,
                                            int64_t requested_at_ms) {
    MoePressureOutcome out;
    if (impl->llm_borrowed.load(std::memory_order_acquire)) {
        out.busy = true;
        return out;
    }
    // Default-off fast path: strictly zero wakeup, zero llama_synchronize,
    // zero /proc/meminfo read when neither elastic mode nor paged KV is active.
    if ((!impl->elastic_active && !impl->kv_paged_active) || !impl->server) {
        return out;
    }
    // A completion is in flight (either direct app chat via impl->reader or
    // Local API / Server-First HTTP traffic): the worker hook will consume
    // async/poll pressure at the next update_slots() boundary without blocking
    // llamaDispatcher, and background IDLE_EVICT must not run while busy.
    if (impl->reader || impl->api_active_requests.load(std::memory_order_acquire) > 0) {
        out.busy = true;
        return out;
    }
    // Route exclusively to the sole context owner (impl->worker): never call
    // llama_moe_pressure_step(ctx_tgt) directly from llamaDispatcher, because
    // impl->worker may still be draining an async cancel or final response.
    auto & pressure = mobiinfer::pressure_controller();
    const uint64_t seq = pressure.submit_sync(
            low_mb, high_mb, need_mb, cooldown_ms, requested_at_ms);
    impl->server->wakeup();
    int64_t delta = 0;
    MoeWindowStats stats{};
    bool worker_busy = false;
    if (pressure.wait_sync(seq, /*timeout_ms=*/1500, &delta, &stats, &worker_busy)) {
        if (worker_busy) {
            out.busy = true;
            out.stats = stats;
        } else {
            out.executed = true;
            out.delta_bytes = delta;
            out.stats = stats;
        }
    } else {
        // Worker did not reach update_slots() within 1500 ms (e.g. still
        // finishing a cancelled decode); report busy so Kotlin re-queues.
        out.busy = true;
    }
    return out;
}

MoeWindowStats MoeRuntime::moeWindowStats() const {
    MoeWindowStats stats{};
    if (impl->llm_borrowed.load(std::memory_order_acquire)) {
        stats = mobiinfer::populate_moe_window_stats(nullptr, {});
        stats.has_context = (impl->server != nullptr);
    } else if (impl->server) {
        if (llama_context * ctx = impl->server->get_llama_context()) {
            stats = mobiinfer::populate_moe_window_stats(ctx, llama_context_get_pressure_stats(ctx));
        } else {
            stats = mobiinfer::populate_moe_window_stats(nullptr, {});
        }
    } else {
        stats = mobiinfer::populate_moe_window_stats(nullptr, {});
    }
    if (stats.has_context && impl->is_moe) {
        stats.startup_budget_mb = impl->memory_budget_mb;
    }
    stats.active_draft_family = impl->active_draft_family;
    stats.mmproj_loaded = impl->server && impl->server->is_mmproj_loaded();
    if (stats.context_size <= 0 && impl->params.n_ctx > 0) {
        stats.context_size = impl->params.n_ctx;
    }
    return stats;
}

std::string MoeRuntime::moeWindowStatsJson() const {
    return mobiinfer::moe_window_stats_to_json(moeWindowStats()).dump();
}
