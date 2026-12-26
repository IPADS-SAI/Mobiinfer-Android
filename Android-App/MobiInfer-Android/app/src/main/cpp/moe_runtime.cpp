#include "moe_runtime.h"
#include "local_api_status.h"
#include "local_api_telemetry.h"
#include "moe_kvsnap.h"
#include "moe_pressure_bridge.h"
#include "android_env_guard.h"
#include "android_prop_bridge.h"
#include "src/llama-thread-affinity.h"
#include "moe_memory.h"
#include "moe_config.h"
#include "logging.h"
#include "server-common.h"
#include "server-context.h"
#include "server-http.h"
#include "speculative.h"
#include "q4-diag.h"
#include "chat.h"
#include "log.h"
#include "gguf.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
#include <chrono>
#include <condition_variable>
#include <stdexcept>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __ANDROID__
#include <pthread.h>
#include <sched.h>
#endif

static int64_t probe_gguf_resident_dense_bytes(const std::string & model_path, bool has_external_experts) {
    if (model_path.empty()) {
        return 0;
    }
    struct gguf_init_params gparams = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(
        gguf_init_from_file(model_path.c_str(), gparams), &gguf_free);
    if (!gctx) {
        return 0;
    }
    int effective_layers = -1;
    const int64_t arch_key = gguf_find_key(gctx.get(), "general.architecture");
    if (arch_key >= 0 && gguf_get_kv_type(gctx.get(), arch_key) == GGUF_TYPE_STRING) {
        const char * arch = gguf_get_val_str(gctx.get(), arch_key);
        if (arch && arch[0] != '\0') {
            const std::string blk_key_name = std::string(arch) + ".block_count";
            const std::string nextn_key_name = std::string(arch) + ".nextn_predict_layers";
            const int64_t blk_key = gguf_find_key(gctx.get(), blk_key_name.c_str());
            const int64_t nextn_key = gguf_find_key(gctx.get(), nextn_key_name.c_str());
            if (blk_key >= 0 && gguf_get_kv_type(gctx.get(), blk_key) == GGUF_TYPE_UINT32 &&
                nextn_key >= 0 && gguf_get_kv_type(gctx.get(), nextn_key) == GGUF_TYPE_UINT32) {
                const uint32_t blk_cnt = gguf_get_val_u32(gctx.get(), blk_key);
                const uint32_t nextn_cnt = gguf_get_val_u32(gctx.get(), nextn_key);
                if (nextn_cnt > 0 && blk_cnt > nextn_cnt && blk_cnt <= 4096u) {
                    effective_layers = (int) (blk_cnt - nextn_cnt);
                }
            }
        }
    }
    int64_t total = 0;
    const int64_t n_tensors = gguf_get_n_tensors(gctx.get());
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx.get(), i);
        if (!moe_should_count_resident_dense_tensor(name, has_external_experts, effective_layers)) {
            continue;
        }
        const size_t sz = gguf_get_tensor_size(gctx.get(), i);
        if (sz > (size_t) (std::numeric_limits<int64_t>::max() - total)) {
            return 0;
        }
        total += (int64_t) sz;
    }
    return total;
}

static int probe_gguf_draft_n_swa(const std::string & draft_path) {
    if (draft_path.empty()) {
        return 0;
    }
    struct gguf_init_params gparams = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(
        gguf_init_from_file(draft_path.c_str(), gparams), &gguf_free);
    if (!gctx) {
        return 0;
    }
    std::string arch;
    const int64_t arch_key = gguf_find_key(gctx.get(), "general.architecture");
    if (arch_key >= 0 && gguf_get_kv_type(gctx.get(), arch_key) == GGUF_TYPE_STRING) {
        const char * s = gguf_get_val_str(gctx.get(), arch_key);
        if (s && s[0] != '\0') {
            arch = s;
        }
    }
    if (arch.empty()) {
        return 0;
    }
    auto read_u32_key = [&](const std::string & key) -> uint32_t {
        const int64_t k = gguf_find_key(gctx.get(), key.c_str());
        if (k < 0) {
            return 0u;
        }
        const gguf_type t = gguf_get_kv_type(gctx.get(), k);
        if (t == GGUF_TYPE_UINT32) {
            return gguf_get_val_u32(gctx.get(), k);
        }
        if (t == GGUF_TYPE_INT32) {
            const int32_t v = gguf_get_val_i32(gctx.get(), k);
            return v > 0 ? static_cast<uint32_t>(v) : 0u;
        }
        return 0u;
    };

    uint32_t n_swa = read_u32_key(arch + ".attention.sliding_window");
    const uint32_t n_ctx_train = read_u32_key(arch + ".context_length");

    // Mirror llama-model-config.h / llama-model.cpp LLAMA_DFLASH_SWA runtime override so memory
    // planning and auto-Q8_0 draft KV selection match the effective runtime SWA window.
    if (arch == "dflash") {
        if (const char * env_swa = std::getenv("LLAMA_DFLASH_SWA"); env_swa && *env_swa) {
            errno = 0;
            char * end = nullptr;
            const long long v = std::strtoll(env_swa, &end, 10);
            if (end != env_swa) {
                while (*end && std::isspace(static_cast<unsigned char>(*end))) {
                    ++end;
                }
            }
            if (errno == 0 && end != env_swa && *end == '\0' &&
                v > 0 && v <= std::numeric_limits<int32_t>::max()) {
                uint64_t req = static_cast<uint64_t>(v);
                if (n_ctx_train > 0 && req > static_cast<uint64_t>(n_ctx_train)) {
                    req = static_cast<uint64_t>(n_ctx_train);
                }
                n_swa = static_cast<uint32_t>(req);
            }
        }
    }
    return n_swa > static_cast<uint32_t>(std::numeric_limits<int>::max())
        ? std::numeric_limits<int>::max()
        : static_cast<int>(n_swa);
}

static void log_debug_env_override(const char * prop,
                                   const char * env,
                                   const std::string & value) {
    if (value == "unset") {
        LOGi("debug env override: unset %s (from %s)", env, prop);
    } else {
        LOGi("debug env override: %s=%s (from %s)", env, value.c_str(), prop);
    }
}

// Debug-only env overrides: some dynamic-window/slab/paging paths are env-gated
// and must be set before the model/slot runtime initializes. Defaults stay off;
// `unset` removes an inherited env var. Every change is tracked by `guard` so
// teardown restores the exact pre-load process environment.
static void apply_debug_env_override(mobiinfer::ScopedEnvGuard & guard,
                                     const char * prop,
                                     const char * env) {
    std::string value;
    if (!mobiinfer::android_apply_prop_override(guard, prop, env, &value)) {
        return;
    }
    log_debug_env_override(prop, env, value);
}

using mobiinfer::env_flag_enabled;

#ifdef __ANDROID__
// Detect heterogeneous non-prime cores (e.g. cpu0..5 on 6+2 Snapdragon SoCs)
// so MobiInfer's background HTP dispatch/poll & CPU helper threads leave prime
// cores dedicated to foreground UI and co-resident app rendering.
struct NonPrimeCpuTopology {
    bool cpumask[GGML_MAX_N_THREADS] = {false};
    cpu_set_t set;
    int non_prime_count = 0;

    NonPrimeCpuTopology() {
        CPU_ZERO(&set);
        const long conf_cpus = sysconf(_SC_NPROCESSORS_CONF);
        if (conf_cpus < 6 || conf_cpus > 64 || conf_cpus > CPU_SETSIZE || conf_cpus > GGML_MAX_N_THREADS) {
            return;
        }
        long freqs[64] = {0};
        long max_freq = 0;
        int n_cpus = 0;
        for (int c = 0; c < (int) conf_cpus; ++c) {
            char path[128];
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            FILE * fp = std::fopen(path, "rb");
            if (!fp) continue;
            long f = 0;
            if (std::fscanf(fp, "%ld", &f) == 1 && f > 0) {
                freqs[c] = f;
                if (f > max_freq) max_freq = f;
                ++n_cpus;
            }
            std::fclose(fp);
        }
        // Require frequencies for every configured CPU so transiently offline
        // prime cores at startup can never be misclassified as homogeneous.
        if (n_cpus == (int) conf_cpus && max_freq > 0) {
            for (int c = 0; c < (int) conf_cpus; ++c) {
                if (freqs[c] > 0 && freqs[c] < max_freq) {
                    cpumask[c] = true;
                    CPU_SET(c, &set);
                    ++non_prime_count;
                }
            }
        }
    }
};

static const NonPrimeCpuTopology & get_non_prime_topology() {
    static const NonPrimeCpuTopology topo;
    return topo;
}

static bool pin_non_prime_enabled() {
    return mobiinfer::android_env_flag_default_true("LLAMA_MOE_PIN_NON_PRIME");
}

static void apply_non_prime_cpumask(common_cpu_params & cp) {
    if (!pin_non_prime_enabled()) {
        return;
    }
    const auto & topo = get_non_prime_topology();
    if (topo.non_prime_count < 4) {
        return;
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return;
    }
    cpu_set_t effective;
    CPU_ZERO(&effective);
    CPU_AND(&effective, &topo.set, &allowed);

    bool merged[GGML_MAX_N_THREADS] = {false};
    int merged_count = 0;
    for (int i = 0; i < GGML_MAX_N_THREADS && i < CPU_SETSIZE; ++i) {
        if (CPU_ISSET(i, &effective) && (!cp.mask_valid || cp.cpumask[i])) {
            merged[i] = true;
            ++merged_count;
        }
    }
    const int min_required = std::max(4, cp.n_threads);
    if (merged_count < min_required) {
        return;
    }
    for (int i = 0; i < GGML_MAX_N_THREADS; ++i) {
        cp.cpumask[i] = merged[i];
    }
    cp.mask_valid = true;
}
#endif

// Hexagon HTP FLASH_ATTN_EXT (HMX & HVX), SET_ROWS, GET_ROWS, and HADAMARD
// natively accelerate F16 and Q8_0 KV caches; Q4_0 is unsupported on HTP.
static bool parse_htp_kv_cache_type(const std::string & raw, ggml_type & out) {
    std::string low = raw;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return (char) std::tolower(c); });
    if (low == "f16" || low == "fp16") {
        out = GGML_TYPE_F16;
        return true;
    }
    if (low == "q8_0" || low == "q8") {
        out = GGML_TYPE_Q8_0;
        return true;
    }
    return false;
}

static void mobiinfer_pressure_owner_cb(llama_context * ctx) {
    mobiinfer::pressure_controller().worker_step(ctx);
}

static const std::string kThinkOpen = "\x3Cthink\x3E";
static const std::string kThinkClose = "\x3C/think\x3E";

static bool split_thinking_content(const std::string & raw, std::string & reasoning, std::string & content) {
    const auto think_start = raw.find(kThinkOpen);
    if (think_start == std::string::npos) {
        return false;
    }
    const std::string body = raw.substr(think_start + kThinkOpen.size());
    const auto think_end = body.find(kThinkClose);
    if (think_end == std::string::npos) {
        reasoning = body;
        content.clear();
    } else {
        reasoning = body.substr(0, think_end);
        content = body.substr(think_end + kThinkClose.size());
        const auto first = content.find_first_not_of("\r\n");
        content.erase(0, first == std::string::npos ? content.size() : first);
    }
    return true;
}

static_assert(mobiinfer::kSamplingRandomSeed == LLAMA_DEFAULT_SEED,
              "kSamplingRandomSeed must match LLAMA_DEFAULT_SEED");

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
    std::string api_key_active;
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
    void stop_api_http_locked(bool reset_routes) {
        if (api_http) {
            const int active_ext = api_active_external_requests.load(std::memory_order_acquire);
            const int active_app = api_active_app_requests.load(std::memory_order_acquire);
            if (active_ext > 0 || active_app > 0) {
                LOGi("MoE runtime: cancelling in-flight HTTP streams before %s (external=%d, app=%d)",
                     reset_routes ? "stop" : "rebind", active_ext, active_app);
            }
            // Mark is_stopping=true, close the listening socket, and shut down
            // active client sockets so blocked TCP reads/writes unblock immediately.
            api_http->stop();
            // Wake every server_response_reader::next() waiter immediately so
            // active /v1/chat/completions handlers observe should_stop()==true,
            // exit without waiting for HTTP_POLLING_SECONDS, and cancel their
            // in-flight server tasks via ~server_response_reader().
            if (server) {
                server->wakeup_responses();
                server->wakeup();
            }
            if (api_http->thread.joinable()) {
                api_http->thread.join();
            }
            api_http.reset();
        }
        api_port.store(0, std::memory_order_release);
        api_bind_host.clear();
        api_key_active.clear();
        if (reset_routes) {
            api_routes.reset();
            api_routes_owner = nullptr;
            api_model_id.clear();
        }
    }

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
        if (!server || !worker.joinable() || is_cancelled_or_failed()) {
            return false;
        }
        auto rd = server->get_response_reader();
        server_task task(SERVER_TASK_TYPE_SET_RESIDUAL_PROJ);
        task.id = rd.get_new_id();
        task.residual_proj.path = path;
        task.residual_proj.scale = scale;
        rd.post_task(std::move(task));
        auto res = rd.next([this] { return is_cancelled_or_failed(); });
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

    bool run_set_image_token_limits_sync(int min_tokens, int max_tokens, bool * out_applied_live = nullptr) {
        if (out_applied_live) {
            *out_applied_live = false;
        }
        if (!server || !worker.joinable() || is_cancelled_or_failed()) {
            return false;
        }
        auto rd = server->get_response_reader();
        server_task task(SERVER_TASK_TYPE_SET_IMAGE_TOKEN_LIMITS);
        task.id = rd.get_new_id();
        task.image_token_limits.min_tokens = min_tokens;
        task.image_token_limits.max_tokens = max_tokens;
        rd.post_task(std::move(task));
        auto res = rd.next([this] { return is_cancelled_or_failed(); });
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

    std::atomic<bool> vision_htp{true};
    bool dspark = true;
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
    uint32_t                                 session_kv_snapshot_min_tokens = 4096;
    uint64_t model_file_size = 0;
    int64_t model_file_mtime_ns = 0;
    uint64_t draft_file_size = 0;
    int64_t draft_file_mtime_ns = 0;
    bool kvsnap_fresh_conversation = true;
    std::string kvsnap_preloaded_key;
    std::string kvsnap_preloaded_prefix;
    uint64_t kvsnap_preloaded_ext_seq = 0;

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
        if (sys_text.empty() || !server || !worker.joinable() || vision_loaded) {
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
        fp.system_prompt = sys_text;
        fp.chat_template_hash = mobiinfer::kvsnap_sha256_hex(tmpl_material);
        out_key = fp.compute_key();
        return mobiinfer::KvSnapStore::is_valid_key(out_key);
    }

    bool run_slot_erase_sync() {
        if (!server || !worker.joinable() || is_cancelled_or_failed()) {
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
        if (!server || !worker.joinable() || is_cancelled_or_failed() || vision_loaded) {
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
        if (!server || !worker.joinable() || is_cancelled_or_failed() || vision_loaded || !kvsnap_store) {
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
        if (!server) {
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

    void finish() {
        request_active.store(false, std::memory_order_release);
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

static std::string probe_experts_bundle(const std::string & experts_dir,
                                        MoeMemoryProbe & probe,
                                        int & min_quant_group_layers) {
    std::string arch;
    min_quant_group_layers = 0;
    std::error_code ec;
    const std::filesystem::path root(experts_dir);
    if (!std::filesystem::is_directory(root, ec)) {
        return arch;
    }
    // 1. Read arch, expert_count, expert_used_count & quant-group sizes from manifest.json if present.
    {
        std::ifstream mf(root / "manifest.json");
        if (mf) {
            try {
                const auto j = nlohmann::json::parse(mf);
                if (j.contains("model") && j["model"].is_object()) {
                    const auto & m = j["model"];
                    if (m.contains("arch") && m["arch"].is_string()) {
                        arch = m["arch"].get<std::string>();
                    }
                    if (m.contains("expert_count") && m["expert_count"].is_number_integer()) {
                        probe.n_expert = m["expert_count"].get<int>();
                    }
                    if (m.contains("expert_used_count") && m["expert_used_count"].is_number_integer()) {
                        probe.n_expert_used = m["expert_used_count"].get<int>();
                    }
                }
                if (j.contains("entries") && j["entries"].is_array()) {
                    // Mirror llama-model.cpp quant grouping: (tensor_family, bytes_per_expert, quant_type).
                    using group_key = std::tuple<std::string, int64_t, std::string>;
                    std::map<group_key, std::set<int>> group_layers;
                    for (const auto & item : j["entries"]) {
                        if (!item.is_object()) continue;
                        const std::string fam = item.value("tensor_family", std::string());
                        if (fam != "ffn_gate_up_exps" && fam != "ffn_gate_exps" &&
                            fam != "ffn_up_exps" && fam != "ffn_down_exps") {
                            continue;
                        }
                        const int layer = item.value("layer", -1);
                        const int64_t bpe = item.value("bytes_per_expert", int64_t(0));
                        const std::string qtype = item.value("quant_type", std::string());
                        if (layer < 0 || bpe <= 0 || qtype.empty()) continue;
                        group_layers[{fam, bpe, qtype}].insert(layer);
                    }
                    if (!group_layers.empty()) {
                        int min_cnt = INT32_MAX;
                        for (const auto & kv : group_layers) {
                            min_cnt = std::min(min_cnt, (int) kv.second.size());
                        }
                        if (min_cnt != INT32_MAX && min_cnt > 0) {
                            min_quant_group_layers = min_cnt;
                        }
                    }
                }
            } catch (...) {
                // Non-fatal: keep defaults if manifest.json cannot be parsed.
            }
        }
    }
    // 2. Measure actual on-disk layer_NNN.bin sizes (handles Q2_K/Q3_K/Q4_K_M & mixed quant).
    // llama-moe-slot skips trailing nextn_predict_layers (e.g. layer_040.bin on 41-layer
    // Qwen3.5 / Sage MTP bundles) in non-MTP contexts, so exclude that unused MTP file
    // from active layer count and expert RAM accounting.
    int n_files = 0;
    int64_t total_bytes = 0;
    int64_t layer0_bytes = 0;
    int64_t layer40_bytes = 0;
    for (const auto & entry : std::filesystem::directory_iterator(root, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (name.size() < 10 || name.rfind("layer_", 0) != 0 ||
            name.substr(name.size() - 4) != ".bin") {
            continue;
        }
        const auto sz = (int64_t) entry.file_size(ec);
        if (ec || sz <= 0) continue;
        ++n_files;
        total_bytes += sz;
        if (name == "layer_000.bin") {
            layer0_bytes = sz;
        } else if (name == "layer_040.bin") {
            layer40_bytes = sz;
        }
    }
    if (n_files > 0) {
        int active_files = n_files;
        int64_t active_bytes = total_bytes;
        if (n_files == 41 && layer40_bytes > 0 && (arch == "qwen35moe" || arch == "qwen4exp")) {
            active_files = 40;
            active_bytes = std::max<int64_t>(layer0_bytes, total_bytes - layer40_bytes);
        }
        probe.n_active_layers = active_files;
        probe.total_expert_bytes = active_bytes;
        probe.layer0_bytes = layer0_bytes > 0 ? layer0_bytes : (probe.total_expert_bytes / probe.n_active_layers);
    }
    return arch;
}

static bool apply_planned_window_envs(mobiinfer::ScopedEnvGuard & env_guard,
                                      int & cache_slots, int & prefetch,
                                      const MoeChunkGeometry & chunk,
                                      bool chunk_paging_on,
                                      bool explicit_chunk_slots,
                                      bool explicit_k8_backings,
                                      bool explicit_budget_chunks = false,
                                      int min_cache_slots = 8) {
    const int min_slots = std::max(8, min_cache_slots);
    if (!explicit_budget_chunks) {
        env_guard.unset("LLAMA_MOE_CHUNK_BUDGET_CHUNKS");
    }
    const bool any_chunk_override = explicit_chunk_slots || explicit_k8_backings;
    if (chunk_paging_on && any_chunk_override) {
        // Respect ONLY explicitly supplied overrides and stay within the planned
        // total_w budget (falling back to disabling chunk_paging if both cs and K
        // were explicitly pinned to a layout larger than the vision budget).
        const int cs = explicit_chunk_slots
            ? mobiinfer::android_env_get_int_bounded("LLAMA_MOE_CHUNK_SLOTS", 0, 1, INT32_MAX)
            : 0;
        const int k8 = explicit_k8_backings
            ? mobiinfer::android_env_get_int_bounded("LLAMA_MOE_K8_BACKINGS", 0, 1, INT32_MAX)
            : 0;
        const int budget_w = cache_slots + prefetch;
        if (explicit_chunk_slots && explicit_k8_backings) {
            if (cs >= min_slots && cs <= 64 && k8 >= 2 && k8 <= 8 && cs * k8 <= budget_w) {
                const int adj_w = cs * k8;
                if (adj_w - prefetch < min_slots) prefetch = 0;
                cache_slots = std::max(min_slots, adj_w - prefetch);
            } else {
                env_guard.unset("LLAMA_MOE_CHUNK_PAGING");
                env_guard.unset("LLAMA_MOE_K8_BACKINGS");
                env_guard.unset("LLAMA_MOE_CHUNK_SLOTS");
                chunk_paging_on = false;
            }
        } else if (explicit_chunk_slots && cs >= min_slots && cs <= 64) {
            const int k = budget_w / cs;
            if (k >= 2 && k <= 8 && k * cs - prefetch >= min_slots) {
                cache_slots = k * cs - prefetch;
                env_guard.set_int("LLAMA_MOE_K8_BACKINGS", k);
            } else if (k >= 2 && k <= 8 && k * cs >= min_slots) {
                prefetch = 0;
                cache_slots = k * cs;
                env_guard.set_int("LLAMA_MOE_K8_BACKINGS", k);
            } else {
                env_guard.unset("LLAMA_MOE_CHUNK_PAGING");
                env_guard.unset("LLAMA_MOE_K8_BACKINGS");
                env_guard.unset("LLAMA_MOE_CHUNK_SLOTS");
                chunk_paging_on = false;
            }
        } else if (explicit_k8_backings && k8 >= 2 && k8 <= 8) {
            const int adj_cs = budget_w / k8;
            if (adj_cs >= min_slots && adj_cs <= 64 && k8 * adj_cs - prefetch >= min_slots) {
                cache_slots = k8 * adj_cs - prefetch;
                env_guard.set_int("LLAMA_MOE_CHUNK_SLOTS", adj_cs);
            } else if (adj_cs >= min_slots && adj_cs <= 64 && k8 * adj_cs >= min_slots) {
                prefetch = 0;
                cache_slots = k8 * adj_cs;
                env_guard.set_int("LLAMA_MOE_CHUNK_SLOTS", adj_cs);
            } else {
                env_guard.unset("LLAMA_MOE_CHUNK_PAGING");
                env_guard.unset("LLAMA_MOE_K8_BACKINGS");
                env_guard.unset("LLAMA_MOE_CHUNK_SLOTS");
                chunk_paging_on = false;
            }
        }
    }
    env_guard.set_int("LLAMA_MOE_DECODE_WINDOW", cache_slots);
    env_guard.set_bool("LLAMA_MOE_LOOKAHEAD_PREFETCH", prefetch > 0);
    env_guard.set_int("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", prefetch);
    if (chunk_paging_on && !any_chunk_override) {
        if (chunk.k > 0 && chunk.chunk_slots > 0) {
            env_guard.set_int("LLAMA_MOE_K8_BACKINGS", chunk.k);
            env_guard.set_int("LLAMA_MOE_CHUNK_SLOTS", chunk.chunk_slots);
        } else {
            env_guard.unset("LLAMA_MOE_CHUNK_PAGING");
            env_guard.unset("LLAMA_MOE_K8_BACKINGS");
            env_guard.unset("LLAMA_MOE_CHUNK_SLOTS");
            return false;
        }
    }
    return chunk_paging_on;
}

MoeRuntime::MoeRuntime(const std::string & model, const std::string & experts, int memory_budget_mb,
                                   int context_size, int image_min_tokens, int image_max_tokens,
                                   bool elastic_resize)
    : impl(std::make_unique<Impl>()) {
    auto & p = impl->params;
    impl->image_min_tokens = image_min_tokens;
    impl->image_max_tokens = image_max_tokens;
    const auto dir = model.substr(0, model.find_last_of('/'));
    impl->directory = dir;

    // Hexagon v73 and older (8 Gen 2 / 8 Gen 1) map the DSP session through a
    // 32-bit window; the normal layout does not fit. Pick the low-VMEM defaults
    // first, then let runtime.json override them explicitly.
    const bool low_vmem = mobiinfer::low_vmem_required();
    if (low_vmem) {
        impl->vision_htp.store(false, std::memory_order_release);
        impl->dspark = false;
    }

    const std::string model_filename = std::filesystem::path(model).filename().string();
    const bool qwen4  = model_filename == "qwen4-les-hexagon.gguf";
    const bool qwen35 = model_filename == "qwen35-les-hexagon.gguf";
    const bool sage   = model_filename == "sage-a1.5-les-hexagon.gguf";

    // Read device physical RAM and main GGUF size.
    const long phys_pages = sysconf(_SC_PHYS_PAGES);
    const long page_size  = sysconf(_SC_PAGE_SIZE);
    const int64_t phys_bytes = (phys_pages > 0 && page_size > 0)
        ? (int64_t) phys_pages * (int64_t) page_size : 0;

    int io_threads = 8;
    int benchmark_cache_slots = -1;
    int cfg_draft_n_max = -1;
    int cfg_draft_n_base = 0;
    float cfg_draft_p_min = -1.0f;
    bool has_cfg_spec_ddtree = false;
    bool cfg_spec_ddtree = false;
    bool has_cfg_spec_io_adaptive = false;
    bool cfg_spec_io_adaptive = true;
    int  cfg_spec_io_adaptive_min = -1;
    int cfg_spec_ddtree_rows = -1;
    float cfg_spec_ddtree_temp = -1.0f;
    int cfg_spec_ddtree_top_k = -1;
    int cfg_batch = 0;
    bool config_had_batch = false;
    int cfg_ubatch = -1;
    int cfg_bank = -1;
    int cfg_ctx_size = 0;
    std::string cfg_cache_type_k;
    std::string cfg_cache_type_v;
    std::string cfg_draft_cache_type_k;
    std::string cfg_draft_cache_type_v;
    mobiinfer::RuntimeKvPagedConfig cfg_kv_paged_opt{};
    int cfg_lookahead_horizon = 2;
    int cfg_hc_fused = 1;
    int cfg_hc_group_norm = 2;
    bool config_had_prefill_warm_rows = false;
    bool config_had_prefill_warm_rank_first = false;
    int cfg_prefill_warm_rows = (qwen4 && !low_vmem) ? 1024 : 0;
    int cfg_prefill_warm_rank_first = (qwen4 && !low_vmem) ? 1 : 0;
    int cfg_prefill_warm_threads = -1;
    int cfg_prefill_warm_pace_us = 0;
    int cfg_merge_reads = -1;
    int cfg_merge_max_experts = 0;
    int cfg_mm_dense_hvx_max_rows = -1;
    int cfg_moe_hvx_first_max_nrows = -1;
    bool config_had_prefill_banks = false;
    int cfg_prefill_banks = -1;
    bool config_had_prefill_prefetch = false;
    bool config_had_prefill_prefetch_topk = false;
    bool config_had_prefill_prefetch_all_rows = false;
    int cfg_prefill_prefetch = (qwen4 && !low_vmem) ? 1 : 0;
    int cfg_prefill_prefetch_topk = 0;
    int cfg_prefill_prefetch_all_rows = mobiinfer::default_prefill_prefetch_all_rows;
    int cfg_prefill_dec_ram_hit = 1;
    int cfg_prefill_split = 0;
    int cfg_moe_hmx_pipeline = 1;
    int cfg_dflash_sel_cpu = qwen4 ? 1 : 0;
    int cfg_ctx_checkpoints = 1;
    bool config_had_ctx_checkpoints = false;
    int cfg_cache_ram_mib = 0;
    bool config_had_cache_ram_mib = false;
    int prop_cache_ram_mib = -1;
    mobiinfer::LayerWindows layer_windows;
    std::string cfg_prewarm;
    bool phase_reuse = true;
    bool config_had_phase_reuse = false;
    int cfg_prefetch = -1;
    bool config_had_prefetch = false;
    std::string draft_path_cfg;
    std::string spec_override_cfg;

    // All runtime-scoped env vars are written through `env` (ScopedEnvGuard) so
    // teardown or constructor exceptions automatically restore every touched var.
    auto & env = impl->env_guard;
    mobiinfer::apply_idle_snapshot_default(env);
    env.set("LLAMA_MOE_HTP_PACKED_DIR", experts);
    env.set("LLAMA_MOE_IO_POOL", "1");
    bool dynamic_window = elastic_resize;
    if (elastic_resize) {
        env.set("LLAMA_MOE_OWNERSHIP_GROUP", "1");
        env.set("LLAMA_MOE_CHUNK_PAGING", "1");
    }
    bool has_cfg_dynamic_window = false;
    bool cfg_baseless_pool = false;
    bool has_cfg_baseless_pool = false;
    bool cfg_baseless_direct = false;
    bool has_cfg_baseless_direct = false;
    bool cfg_chunk_paging = false;
    bool has_cfg_chunk_paging = false;
    bool cfg_progressive_boot = false;
    bool has_cfg_progressive_boot = false;
    int  cfg_boot_window = -1;
    int  cfg_boot_step_chunks = -1;
    bool cfg_shared_pf_dec_pool = false;
    bool has_cfg_shared_pf_dec_pool = false;

    // Optional local benchmark overrides. Normal use defaults to HTP + DSpark/DFlash
    // with deferred mmproj (loads only when an image is attached).
    nlohmann::json config;
    std::string runtime_json_err;
    const bool has_runtime_config = mobiinfer::load_runtime_json_file(dir, config, &runtime_json_err);
    if (!runtime_json_err.empty()) {
        LOGw("MoE runtime: ignoring invalid runtime.json (%s)", runtime_json_err.c_str());
    }
    bool use_v75_dual_htp_defaults = false;
    if (mobiinfer::qwen4_v75_dual_htp_registered() && !experts.empty()) {
        const int config_ctx = config.is_object() ? config.value("ctx_size", 0) : 0;
        const int ctx = config_ctx > 0 ? config_ctx : (context_size > 0 ? context_size : kDefaultContextSize);
        if (mobiinfer::use_qwen4_v75_dual_htp_defaults(model, memory_budget_mb, ctx, config)) {
            const std::string draft = dir + "/" + mobiinfer::kQwen4V75DflashDraft;
            ggml_backend_dev_t htp1 = ggml_backend_dev_by_name("HTP1");
            struct stat draft_stat{};
            if (htp1 && stat(draft.c_str(), &draft_stat) == 0 && S_ISREG(draft_stat.st_mode) &&
                draft_stat.st_size > 0 && access(draft.c_str(), R_OK) == 0) {
                try {
                    if (ggml_backend_t backend = ggml_backend_dev_init(htp1, nullptr)) {
                        ggml_backend_free(backend);
                        use_v75_dual_htp_defaults = true;
                    }
                } catch (const std::exception & e) {
                    LOGw("Qwen4 Hexagon v75: HTP1 unavailable (%s)", e.what());
                }
            }
        }
    }
    if (use_v75_dual_htp_defaults) {
        nlohmann::json defaults = {{"cache_slots", 96}, {"dspark", true},
            {"draft", mobiinfer::kQwen4V75DflashDraft}, {"draft_n_base", 2}, {"draft_n_max", 3},
            {"ubatch", 4}, {"bank", 32}, {"draft_p_min", 0.4}, {"spec_io_adaptive", false}};
        if (has_runtime_config) {
            defaults.update(config);
        }
        config = std::move(defaults);
    }
    if (has_runtime_config || use_v75_dual_htp_defaults) {
        impl->runtime_sampling_override = mobiinfer::parse_runtime_sampling_override(config);
        impl->vision_htp.store(
            config.value("vision_htp", impl->vision_htp.load(std::memory_order_acquire)),
            std::memory_order_release);
        impl->dspark = config.value("dspark", impl->dspark);
        impl->label = config.value("label", std::string());
        impl->benchmark_max_tokens = config.value("max_tokens", 0);
        impl->benchmark_eager_mmproj = config.value("eager_mmproj", impl->benchmark_eager_mmproj);
        draft_path_cfg = config.value("draft", std::string());
        spec_override_cfg = config.value("speculative_type", std::string());
        cfg_draft_n_max = config.value("draft_n_max", cfg_draft_n_max);
        cfg_draft_n_base = config.value("draft_n_base", cfg_draft_n_base);
        if (config.contains("draft_p_min")) {
            cfg_draft_p_min = config.value("draft_p_min", -1.0f);
        }
        has_cfg_spec_io_adaptive = mobiinfer::parse_json_bool_or_int(
                config, "spec_io_adaptive", cfg_spec_io_adaptive);
        if (config.contains("spec_io_adaptive_min") && config["spec_io_adaptive_min"].is_number_integer()) {
            const int64_t v = config["spec_io_adaptive_min"].get<int64_t>();
            if (v >= 0 && v <= 16) {
                cfg_spec_io_adaptive_min = static_cast<int>(v);
            }
        }
        has_cfg_spec_ddtree = mobiinfer::parse_json_bool_or_int(
                config, "spec_ddtree", cfg_spec_ddtree);
        if (config.contains("spec_ddtree_rows") && config["spec_ddtree_rows"].is_number_integer()) {
            const int64_t v = config["spec_ddtree_rows"].get<int64_t>();
            if (v >= 2 && v <= 8) {
                cfg_spec_ddtree_rows = static_cast<int>(v);
            }
        }
        if (config.contains("spec_ddtree_temp") && config["spec_ddtree_temp"].is_number()) {
            const float v = config["spec_ddtree_temp"].get<float>();
            if (std::isfinite(v) && v > 1e-4f) {
                cfg_spec_ddtree_temp = v;
            }
        }
        if (config.contains("spec_ddtree_top_k") && config["spec_ddtree_top_k"].is_number_integer()) {
            const int64_t v = config["spec_ddtree_top_k"].get<int64_t>();
            if (v >= 1 && v <= 16) {
                cfg_spec_ddtree_top_k = static_cast<int>(v);
            }
        }
        if (config.contains("batch")) {
            config_had_batch = true;
            cfg_batch = config.value("batch", 0);
        }
        cfg_ctx_size = config.value("ctx_size", cfg_ctx_size);
        cfg_cache_type_k = config.value("cache_type_k", cfg_cache_type_k);
        cfg_cache_type_v = config.value("cache_type_v", cfg_cache_type_v);
        cfg_draft_cache_type_k = config.value("draft_cache_type_k", cfg_draft_cache_type_k);
        cfg_draft_cache_type_v = config.value("draft_cache_type_v", cfg_draft_cache_type_v);
        cfg_kv_paged_opt = mobiinfer::parse_runtime_kv_paged_json(config);
        cfg_lookahead_horizon = config.value("lookahead_horizon", cfg_lookahead_horizon);
        cfg_hc_fused = config.value("hc_fused", cfg_hc_fused);
        cfg_hc_group_norm = config.value("hc_group_norm", cfg_hc_group_norm);
        if (config.contains("prefill_warm_rows")) {
            config_had_prefill_warm_rows = true;
            cfg_prefill_warm_rows = config.value("prefill_warm_rows", cfg_prefill_warm_rows);
        }
        if (config.contains("prefill_warm_rank_first")) {
            config_had_prefill_warm_rank_first = true;
            cfg_prefill_warm_rank_first = config.value("prefill_warm_rank_first", cfg_prefill_warm_rank_first);
        }
        cfg_prefill_warm_threads = config.value("prefill_warm_threads", cfg_prefill_warm_threads);
        cfg_prefill_warm_pace_us = config.value("prefill_warm_pace_us", cfg_prefill_warm_pace_us);
        if (config.contains("merge_reads")) {
            cfg_merge_reads = config.value("merge_reads", cfg_merge_reads);
        }
        if (config.contains("merge_max_experts")) {
            cfg_merge_max_experts = config.value("merge_max_experts", cfg_merge_max_experts);
        }
        cfg_mm_dense_hvx_max_rows = config.value("mm_dense_hvx_max_rows", cfg_mm_dense_hvx_max_rows);
        cfg_moe_hvx_first_max_nrows = config.value("moe_hvx_first_max_nrows", cfg_moe_hvx_first_max_nrows);
        if (config.contains("prefill_banks")) {
            config_had_prefill_banks = true;
            cfg_prefill_banks = config.value("prefill_banks", 1);
        }
        if (config.contains("prefill_prefetch")) {
            config_had_prefill_prefetch = true;
            cfg_prefill_prefetch = config.value("prefill_prefetch", cfg_prefill_prefetch);
        }
        if (config.contains("prefill_prefetch_topk")) {
            config_had_prefill_prefetch_topk = true;
            cfg_prefill_prefetch_topk = config.value("prefill_prefetch_topk", cfg_prefill_prefetch_topk);
        }
        if (config.contains("prefill_prefetch_all_rows")) {
            config_had_prefill_prefetch_all_rows = true;
            cfg_prefill_prefetch_all_rows = mobiinfer::prefill_prefetch_all_rows(config);
        }
        cfg_prefill_dec_ram_hit = config.value("prefill_dec_ram_hit", cfg_prefill_dec_ram_hit);
        cfg_prefill_split = config.value("prefill_split", cfg_prefill_split);
        cfg_moe_hmx_pipeline = config.value("moe_hmx_pipeline", cfg_moe_hmx_pipeline);
        cfg_dflash_sel_cpu = config.value("dflash_sel_cpu", cfg_dflash_sel_cpu);
        mobiinfer::parse_json_bool_or_int(config, "kvsnap", impl->kvsnap_enabled);
        if (config.contains("kvsnap_max_entries") && config["kvsnap_max_entries"].is_number_integer()) {
            const int v = config["kvsnap_max_entries"].get<int>();
            if (v >= 1 && v <= 32) impl->kvsnap_max_entries = static_cast<size_t>(v);
        }
        if (config.contains("kvsnap_max_mb") && config["kvsnap_max_mb"].is_number_integer()) {
            const int v = config["kvsnap_max_mb"].get<int>();
            if (v >= 1 && v <= 1024) impl->kvsnap_max_bytes = static_cast<uint64_t>(v) * 1024ULL * 1024ULL;
        }
        if (config.contains("ctx_checkpoints")) {
            config_had_ctx_checkpoints = true;
            cfg_ctx_checkpoints = config.value("ctx_checkpoints", cfg_ctx_checkpoints);
        }
        if (config.contains("cache_ram_mib") && config["cache_ram_mib"].is_number_integer()) {
            config_had_cache_ram_mib = true;
            cfg_cache_ram_mib = std::max(0, config["cache_ram_mib"].get<int>());
        }
        if (config.contains("benchmark_prompt_files") && config["benchmark_prompt_files"].is_array()) {
            for (const auto & item : config["benchmark_prompt_files"]) {
                if (item.is_string() && !item.get<std::string>().empty()) {
                    impl->benchmark_prompt_files.push_back(item.get<std::string>());
                }
            }
        } else if (config.contains("benchmark_prompt_file") && config["benchmark_prompt_file"].is_string()) {
            const auto pf = config["benchmark_prompt_file"].get<std::string>();
            if (!pf.empty()) impl->benchmark_prompt_files.push_back(pf);
        }
        impl->ready   = config.value("ready", 1);
        impl->refresh = config.value("refresh", 1);
        if (impl->ready != 0 && impl->ready != 1) {
            throw std::invalid_argument("runtime.json ready must be 0 or 1");
        }
        if (impl->refresh != 0 && impl->refresh != 1) {
            throw std::invalid_argument("runtime.json refresh must be 0 or 1");
        }
        if (impl->refresh && !impl->ready) {
            throw std::invalid_argument("runtime.json refresh=1 requires ready=1");
        }
        layer_windows = mobiinfer::LayerWindows::from_config(config);
        cfg_prewarm = config.value("prewarm", std::string());
        if (config.contains("phase_reuse")) {
            config_had_phase_reuse = true;
            phase_reuse = config.value("phase_reuse", true);
        }
        if (config.contains("dynamic_window")) {
            has_cfg_dynamic_window = true;
            dynamic_window = config.value("dynamic_window", false);
        }
        if (config.contains("baseless_pool")) {
            has_cfg_baseless_pool = true;
            cfg_baseless_pool = config.value("baseless_pool", false);
        }
        if (config.contains("baseless_direct")) {
            has_cfg_baseless_direct = true;
            cfg_baseless_direct = config.value("baseless_direct", false);
        }
        if (config.contains("chunk_paging")) {
            has_cfg_chunk_paging = true;
            cfg_chunk_paging = config.value("chunk_paging", false);
        }
        has_cfg_progressive_boot = mobiinfer::parse_json_bool_or_int(
                config, "progressive_boot", cfg_progressive_boot);
        if (config.contains("boot_window") && config["boot_window"].is_number_integer()) {
            cfg_boot_window = config["boot_window"].get<int>();
        }
        if (config.contains("boot_step_chunks") && config["boot_step_chunks"].is_number_integer()) {
            cfg_boot_step_chunks = config["boot_step_chunks"].get<int>();
        }
        if (config.contains("shared_pf_dec_pool")) {
            has_cfg_shared_pf_dec_pool = true;
            cfg_shared_pf_dec_pool = config.value("shared_pf_dec_pool", false);
        }
        if (config.contains("prefetch")) {
            config_had_prefetch = true;
            cfg_prefetch = config.value("prefetch", 0);
        }
        io_threads = config.value("io_threads", io_threads);
        benchmark_cache_slots = config.value("cache_slots", -1);
        if (config.contains("ubatch")) {
            cfg_ubatch = config.value("ubatch", -1);
        }
        if (config.contains("bank") || config.contains("moe_slot_bank")) {
            cfg_bank = config.value("bank", config.value("moe_slot_bank", -1));
        }
        if (cfg_bank != -1 && (cfg_bank < 8 || cfg_bank > 256)) {
            throw std::invalid_argument("Benchmark bank must be 8..256");
        }
        if (benchmark_cache_slots != -1 && (benchmark_cache_slots < 8 || benchmark_cache_slots > 256)) {
            throw std::invalid_argument("Benchmark cache_slots must be 8..256");
        }
        if (cfg_lookahead_horizon < 0 || cfg_lookahead_horizon > 4) {
            throw std::invalid_argument("Benchmark lookahead_horizon must be 0..4");
        }
        if ((config_had_prefetch && (cfg_prefetch < 0 || cfg_prefetch > 16)) ||
            io_threads < 1 || io_threads > 32) {
            throw std::invalid_argument("Benchmark prefetch must be 0..16 and io_threads 1..32");
        }
    }

    // Apply Android debug overrides for draft_n_max, draft_p_min, cache_slots, and elastic toggles.
    {
        if (const int v = mobiinfer::android_prop_get_int("debug.mobiinfer.draft_n_max", -1); v > 0 && v <= 15) {
            cfg_draft_n_max = v;
            LOGi("debug override: draft_n_max=%d", cfg_draft_n_max);
        }
        if (const std::string prop = mobiinfer::android_prop_get("debug.mobiinfer.draft_p_min"); !prop.empty()) {
            const float parsed = mobiinfer::android_prop_parse_float(prop, -1.0f);
            if (parsed >= 0.0f) {
                cfg_draft_p_min = parsed;
                LOGi("debug override: draft_p_min=%.3f", cfg_draft_p_min);
            }
        }
        if (const int v = mobiinfer::android_prop_get_int("debug.mobiinfer.cache_slots", -1); v >= 8 && v <= 256) {
            benchmark_cache_slots = v;
            LOGi("debug override: cache_slots=%d", benchmark_cache_slots);
        }
        if (const int v = mobiinfer::android_prop_get_int("debug.mobiinfer.ubatch", -1); v >= 16 && v <= 1024) {
            cfg_ubatch = v;
            LOGi("debug override: ubatch=%d", cfg_ubatch);
        }
        if (const std::string prop = mobiinfer::android_prop_get("debug.mobiinfer.kv_type"); !prop.empty()) {
            cfg_cache_type_k = prop;
            cfg_cache_type_v = prop;
            LOGi("debug override: kv_type=%s", prop.c_str());
        }
        if (const std::string prop = mobiinfer::android_prop_get("debug.mobiinfer.draft_kv_type"); !prop.empty()) {
            cfg_draft_cache_type_k = prop;
            cfg_draft_cache_type_v = prop;
            LOGi("debug override: draft_kv_type=%s", prop.c_str());
        }
        if (const std::string prop = mobiinfer::android_prop_get("debug.mobiinfer.kvsnap"); !prop.empty()) {
            impl->kvsnap_enabled = (prop != "0" && prop != "false" && prop != "off");
            LOGi("debug override: kvsnap=%d", impl->kvsnap_enabled ? 1 : 0);
        }
        if (const int v = mobiinfer::android_prop_get_int("debug.mobiinfer.kvsnap_max_entries", -1); v >= 1 && v <= 32) {
            impl->kvsnap_max_entries = static_cast<size_t>(v);
            LOGi("debug override: kvsnap_max_entries=%zu", impl->kvsnap_max_entries);
        }
        if (const int v = mobiinfer::android_prop_get_int("debug.mobiinfer.kvsnap_max_mb", -1); v >= 1 && v <= 1024) {
            impl->kvsnap_max_bytes = static_cast<uint64_t>(v) * 1024ULL * 1024ULL;
            LOGi("debug override: kvsnap_max_mb=%d", v);
        }
        if (const std::string prop = mobiinfer::android_prop_get("debug.mobiinfer.kvsnap_dir"); !prop.empty()) {
            impl->kvsnap_dir_override = prop;
            LOGi("debug override: kvsnap_dir=%s", prop.c_str());
        }
        if (const int v = mobiinfer::android_prop_get_int("debug.mobiinfer.cache_ram_mib", -1, /*allow_zero=*/true);
                v >= 0 && v <= 8192) {
            prop_cache_ram_mib = v;
            LOGi("debug override: cache_ram_mib=%d", prop_cache_ram_mib);
        }
    }

    // Apply runtime.json elastic settings first (honoring explicit false), then
    // let Android debug properties override for debug runs.
    if (has_cfg_baseless_pool) {
        if (cfg_baseless_pool) env.set("LLAMA_MOE_BASELESS_POOL", "1");
        else env.unset("LLAMA_MOE_BASELESS_POOL");
    }
    if (has_cfg_baseless_direct) {
        if (cfg_baseless_direct) env.set("LLAMA_MOE_BASELESS_DIRECT", "1");
        else env.unset("LLAMA_MOE_BASELESS_DIRECT");
    }
    if (has_cfg_chunk_paging) {
        if (cfg_chunk_paging) env.set("LLAMA_MOE_CHUNK_PAGING", "1");
        else env.unset("LLAMA_MOE_CHUNK_PAGING");
    }
    const bool inherited_shared_pf_env = mobiinfer::android_env_is_set("LLAMA_MOE_SHARED_PF_DEC_POOL");
    if (has_cfg_shared_pf_dec_pool) {
        if (cfg_shared_pf_dec_pool) env.set("LLAMA_MOE_SHARED_PF_DEC_POOL", "1");
        else env.set("LLAMA_MOE_SHARED_PF_DEC_POOL", "0");
    }
    if (const std::string prop = mobiinfer::android_prop_get("debug.mobiinfer.dynamic_window"); !prop.empty()) {
        dynamic_window = prop != "0" && prop != "unset";
    }
    (void) has_cfg_dynamic_window;
    if (!dynamic_window) {
        env.unset("LLAMA_MOE_SLAB_EXPERIMENT");
        env.unset("LLAMA_MOE_CHUNK_PAGING");
        env.unset("LLAMA_MOE_OWNERSHIP_GROUP");
        env.unset("LLAMA_MOE_SHARED_PF_DEC_POOL");
    }
    bool explicit_shared_pf_prop = false;
    bool explicit_chunk_paging_prop = false;
    mobiinfer::android_apply_prop_overrides(
        env, mobiinfer::kMoePreSlabPropOverrides,
        [&](const char * prop, const char * env_name, const std::string & val) {
            if (std::strcmp(prop, "debug.mobiinfer.shared_pf_dec_pool") == 0) {
                explicit_shared_pf_prop = true;
            } else if (std::strcmp(prop, "debug.mobiinfer.chunk_paging") == 0) {
                explicit_chunk_paging_prop = true;
            }
            log_debug_env_override(prop, env_name, val);
        });
    if (env_flag_enabled("LLAMA_MOE_SLAB_EXPERIMENT") && !has_cfg_chunk_paging && !explicit_chunk_paging_prop) {
        env.unset("LLAMA_MOE_CHUNK_PAGING");
    }
    mobiinfer::android_apply_prop_overrides(
        env, mobiinfer::kMoeChunkPropOverrides, log_debug_env_override);
    if (has_cfg_spec_io_adaptive) {
        env.set("LLAMA_SPEC_IO_ADAPTIVE", cfg_spec_io_adaptive ? "1" : "0");
    }
    if (cfg_spec_io_adaptive_min >= 0) {
        env.set("LLAMA_SPEC_IO_ADAPTIVE_MIN", std::to_string(cfg_spec_io_adaptive_min));
    }
    mobiinfer::android_apply_prop_overrides(
        env, mobiinfer::kMoeSpecAndRuntimePropOverrides, log_debug_env_override);
    const bool baseless_pool_on = env_flag_enabled("LLAMA_MOE_BASELESS_POOL");
    bool chunk_paging_on = env_flag_enabled("LLAMA_MOE_CHUNK_PAGING");

    // Detect speculative draft before planning memory so draft size and verify_rows
    // feed directly into the unified physical memory formula.
    std::string spec_probe_low = spec_override_cfg;
    std::transform(spec_probe_low.begin(), spec_probe_low.end(), spec_probe_low.begin(),
                   [](unsigned char c) { return (char) std::tolower(c); });
    const bool mtp_self = impl->dspark && draft_path_cfg.empty() &&
                          spec_probe_low.find("mtp") != std::string::npos;
    std::string resolved_draft_path = draft_path_cfg;
    bool draft_scan_failed = false;
    if (impl->dspark && !mtp_self && resolved_draft_path.empty()) {
        // Deterministically prefer DSpark over legacy DFlash and Q4_0 over legacy
        // Q8_0 if multiple drafts reside in `dir` after an incremental upgrade.
        std::vector<std::string> draft_candidates;
        std::error_code ec;
        std::filesystem::directory_iterator it(dir, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
            const auto & entry = *it;
            std::string low = entry.path().filename().string();
            std::transform(low.begin(), low.end(), low.begin(),
                           [](unsigned char c) { return (char) std::tolower(c); });
            const bool is_dspark_name = low.find("dspark") != std::string::npos;
            const bool is_dflash_name = !is_dspark_name && low.find("dflash") != std::string::npos;
            if (low.size() > 5 && low.substr(low.size() - 5) == ".gguf" &&
                (is_dspark_name || is_dflash_name)) {
                std::error_code candidate_ec;
                if (!entry.is_regular_file(candidate_ec)) {
                    if (candidate_ec) {
                        draft_scan_failed = true;
                        LOGw("MoE runtime: cannot inspect draft candidate '%s': %s (code=%d)",
                             entry.path().c_str(), candidate_ec.message().c_str(), candidate_ec.value());
                    } else {
                        LOGw("MoE runtime: draft candidate '%s' is not a regular file", entry.path().c_str());
                    }
                    continue;
                }
                draft_candidates.push_back(entry.path().filename().string());
            }
        }
        resolved_draft_path = mobiinfer::select_preferred_draft(draft_candidates);
        if (ec) {
            draft_scan_failed = true;
            LOGw("MoE runtime: cannot scan draft directory '%s': %s (code=%d)",
                 dir.c_str(), ec.message().c_str(), ec.value());
        }
    }
    if (!resolved_draft_path.empty() && resolved_draft_path.front() != '/') {
        resolved_draft_path = dir + "/" + resolved_draft_path;
    }

    // Build physical memory probe from actual on-disk bundle files.
    MoeMemoryProbe probe{};
    probe.phys_ram_bytes = phys_bytes;
    probe.is_qwen4 = qwen4;
    probe.eager_mmproj = impl->benchmark_eager_mmproj;
    probe.low_vmem = low_vmem;
    {
        struct stat st{};
        if (stat(model.c_str(), &st) == 0 && st.st_size > 0) {
            probe.dense_bytes = (int64_t) st.st_size;
            impl->model_file_size = static_cast<uint64_t>(st.st_size);
            impl->model_file_mtime_ns =
                static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
                static_cast<int64_t>(st.st_mtim.tv_nsec);
        }
        std::error_code ec;
        if (probe.dense_bytes <= 0) {
            const auto m_sz = std::filesystem::file_size(model, ec);
            if (!ec && m_sz > 0) {
                probe.dense_bytes = (int64_t) m_sz;
                impl->model_file_size = static_cast<uint64_t>(m_sz);
            }
        }
        const int64_t probed_dense = probe_gguf_resident_dense_bytes(model, !experts.empty());
        if (probed_dense > 0) {
            probe.resident_dense_bytes = probed_dense;
        }
        if (impl->dspark && !resolved_draft_path.empty()) {
            struct stat dst{};
            if (stat(resolved_draft_path.c_str(), &dst) == 0 && dst.st_size > 0) {
                probe.draft_bytes = (int64_t) dst.st_size;
                impl->draft_file_size = static_cast<uint64_t>(dst.st_size);
                impl->draft_file_mtime_ns =
                    static_cast<int64_t>(dst.st_mtim.tv_sec) * 1000000000LL +
                    static_cast<int64_t>(dst.st_mtim.tv_nsec);
            } else {
                const auto d_sz = std::filesystem::file_size(resolved_draft_path, ec);
                if (ec) {
                    LOGw("MoE runtime: cannot determine draft GGUF size '%s': %s (code=%d)",
                         resolved_draft_path.c_str(), ec.message().c_str(), ec.value());
                } else if (d_sz == 0) {
                    LOGw("MoE runtime: draft GGUF is empty: '%s'", resolved_draft_path.c_str());
                } else {
                    probe.draft_bytes = (int64_t) d_sz;
                    impl->draft_file_size = static_cast<uint64_t>(d_sz);
                }
            }
            if (access(resolved_draft_path.c_str(), R_OK) != 0) {
                const int error = errno;
                LOGw("MoE runtime: draft GGUF read-access check failed for '%s': %s (errno=%d)",
                     resolved_draft_path.c_str(), std::strerror(error), error);
            }
        }
    }
    int min_quant_group_layers = 0;
    const std::string expert_arch = probe_experts_bundle(experts, probe, min_quant_group_layers);
    const bool is_minicpm5 = (model_filename == "minicpm5-les-hexagon.gguf") ||
                             (expert_arch == "minicpm5_moe");
    const int requested_ctx = cfg_ctx_size > 0 ? cfg_ctx_size : (context_size > 0 ? context_size : kDefaultContextSize);
    probe.context_size = moe_clamp_context_size(
            requested_ctx, qwen4, qwen35, low_vmem, phys_bytes, is_minicpm5);
    if (probe.context_size != requested_ctx) {
        LOGw("MoE runtime: clamping context_size %d -> %d (qwen4=%d qwen35=%d minicpm5=%d low_vmem=%d ram_gb=%.1f)",
             requested_ctx, probe.context_size, qwen4 ? 1 : 0, qwen35 ? 1 : 0, is_minicpm5 ? 1 : 0,
             low_vmem ? 1 : 0, phys_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    probe.is_minicpm5 = is_minicpm5;
    const bool prefill_accel_arch = qwen4 || expert_arch == "qwen35moe" ||
                                    expert_arch == "qwen4exp" || is_minicpm5;
    if (prefill_accel_arch && !low_vmem) {
        if (!config_had_prefill_warm_rows) {
            cfg_prefill_warm_rows = 1024;
        }
        if (!config_had_prefill_warm_rank_first) {
            cfg_prefill_warm_rank_first = 1;
        }
        if (!config_had_prefill_prefetch) {
            cfg_prefill_prefetch = 1;
        }
        if (!config_had_prefill_prefetch_all_rows && expert_arch == "qwen35moe") {
            config_had_prefill_prefetch_all_rows = true;
            cfg_prefill_prefetch_all_rows = 0;
        }
    }
    // qwen35moe, qwen4exp, and minicpm5_moe all declare dynamic_window, phase_reuse,
    // shared_pf_dec_pool, and chunk_paging in src/llama-moe-model-spec.h (qwen3moe
    // does not). Keep hybrid-GDN KV geometry distinct from elastic capability so
    // all-attention minicpm5_moe (28 full-attn layers, 2x128=256 KV dim) accounts
    // for its real attention layer count instead of n/4.
    const bool is_hybrid_gdn_arch =
        (!is_minicpm5 && expert_arch.empty()) || expert_arch == "qwen35moe" || expert_arch == "qwen4exp";
    const bool arch_supports_elastic = is_hybrid_gdn_arch || is_minicpm5;
    if (!arch_supports_elastic) {
        if (dynamic_window || chunk_paging_on) {
            LOGi("MoE runtime: disabling elastic/chunk_paging for arch=%s (unsupported)",
                 expert_arch.c_str());
        }
        dynamic_window = false;
        chunk_paging_on = false;
        phase_reuse = false;
        env.unset("LLAMA_MOE_DYNAMIC_WINDOW");
        env.unset("LLAMA_MOE_CHUNK_PAGING");
        env.unset("LLAMA_MOE_OWNERSHIP_GROUP");
        env.unset("LLAMA_MOE_SLAB_EXPERIMENT");
    }
    const int requested_htp = use_v75_dual_htp_defaults ? 2 : mobiinfer::htp_session_count();
    ggml_backend_dev_t htp0 = ggml_backend_dev_by_name("HTP0");
    if (!htp0) {
        throw std::runtime_error("MoE runtime requires HTP0, but Hexagon backend did not expose HTP0");
    }
    std::vector<ggml_backend_dev_t> htp_devices{htp0};
    for (int index = 1; index < requested_htp; ++index) {
        const std::string name = "HTP" + std::to_string(index);
        ggml_backend_dev_t device = ggml_backend_dev_by_name(name.c_str());
        if (!device) {
            LOGw("MoE runtime: requested %d HTP sessions but %s is unavailable; using %d sessions",
                 requested_htp, name.c_str(), index);
            break;
        }
        htp_devices.push_back(device);
    }
    const int n_htp = static_cast<int>(htp_devices.size());
    htp_devices.push_back(nullptr);
    // Chunk paging requires all three expert tensor families to share one HTP buffer
    // type; dual-HTP layer splitting (e.g. SM8750 HTP0+HTP1) splits layers across two
    // buffer types, so force LLAMA_MOE_CHUNK_PAGING=0 (blocking llama-moe-slot's
    // unset-env default_global auto-enable too) and fall back to standard dynamic window.
    // Even single-HTP v79 cannot premap a base chunk: extended_prepare
    // rejects buffers before the first DSP call when DMA64 is disabled.
    const auto reg = ggml_backend_dev_backend_reg(htp0);
    using has_dma64_fn = bool (*)(ggml_backend_reg_t);
    const auto has_dma64 = reg ? reinterpret_cast<has_dma64_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_has_dma64")) : nullptr;
    const bool dma64 = has_dma64 && has_dma64(reg);
    if (!dma64 || !mobiinfer::supports_chunk_paging(arch_supports_elastic, n_htp)) {
        if (chunk_paging_on) {
            LOGw("MoE runtime: disabling chunk_paging (n_htp=%d dma64=%d), using standard dynamic window",
                 n_htp, (int) dma64);
            chunk_paging_on = false;
        }
        env.set("LLAMA_MOE_CHUNK_PAGING", "0");
        env.unset("LLAMA_MOE_K8_BACKINGS");
        env.unset("LLAMA_MOE_CHUNK_SLOTS");
        env.unset("LLAMA_MOE_CHUNK_BUDGET_CHUNKS");
    }
    // Resolve the physical budget before choosing KV, draft, batch and slot
    // geometry. A paged session can instead grow into its virtual ceiling.
    if (dynamic_window && !chunk_paging_on) {
        const int64_t available_mib = mobiinfer::read_proc_mem_available_mb();
        const int startup_mb = moe_nonpaged_startup_budget_mb(memory_budget_mb, available_mib);
        LOGi("MoE runtime: nonpaged elastic startup requested=%dMB available=%lldMiB budget=%dMB",
             memory_budget_mb, (long long) available_mib, startup_mb);
        memory_budget_mb = startup_mb;
    }
    impl->memory_budget_mb = memory_budget_mb;
    probe.budget_mb = memory_budget_mb;
    // Budget against the effective engine layout: llama_model::moe_phase_reuse()
    // disables phase reuse whenever dynamic_window is active or arch is unsupported.
    const bool explicit_shared_pf = has_cfg_shared_pf_dec_pool || explicit_shared_pf_prop || inherited_shared_pf_env;
    const bool shared_pf_eligible = mobiinfer::supports_shared_pf_dec_pool(
        chunk_paging_on, low_vmem, baseless_pool_on, arch_supports_elastic, n_htp);
    bool shared_pf_dec_pool_on = shared_pf_eligible &&
        (explicit_shared_pf ? env_flag_enabled("LLAMA_MOE_SHARED_PF_DEC_POOL") : true);
    probe.is_hybrid_gdn = is_hybrid_gdn_arch;
    if (is_minicpm5 && probe.n_attention_layers < 0 && probe.n_active_layers > 0) {
        // MiniCPM5-15B-A2.5B: 1 leading dense attention layer (blk.0) + n_active_layers (27) MoE layers = 28.
        probe.n_attention_layers = probe.n_active_layers + 1;
    }
    probe.phase_reuse = phase_reuse && !dynamic_window && !chunk_paging_on && arch_supports_elastic;
    probe.chunk_paging = chunk_paging_on;
    probe.shared_pf_dec_pool = shared_pf_dec_pool_on;
    probe.low_ram_slimming = !low_vmem && memory_budget_mb <= kLowRamSlimmingMaxBudgetMb;

    // Resolve target KV cache quantization (F16 for <8K on hybrid GDN models, auto Q8_0
    // for >=8K or >=4K on all-attention MiniCPM5 on non-low-VMEM HTP). Non-SWA DSpark/DFlash
    // draft KV follows moe_should_use_q8_draft_kv() once spec_type and draft_swa are resolved.
    const ggml_type default_kv_type = moe_should_use_q8_kv(probe.context_size, low_vmem, is_minicpm5)
        ? GGML_TYPE_Q8_0
        : GGML_TYPE_F16;
    ggml_type resolved_kv_k = default_kv_type;
    ggml_type resolved_kv_v = default_kv_type;
    if (!cfg_cache_type_k.empty() && !parse_htp_kv_cache_type(cfg_cache_type_k, resolved_kv_k)) {
        LOGw("MoE runtime: unsupported Hexagon cache_type_k='%s'; using %s",
             cfg_cache_type_k.c_str(), ggml_type_name(resolved_kv_k));
    }
    if (!cfg_cache_type_v.empty() && !parse_htp_kv_cache_type(cfg_cache_type_v, resolved_kv_v)) {
        LOGw("MoE runtime: unsupported Hexagon cache_type_v='%s'; using %s",
             cfg_cache_type_v.c_str(), ggml_type_name(resolved_kv_v));
    }
    probe.kv_q8_0 = (resolved_kv_k == GGML_TYPE_Q8_0 && resolved_kv_v == GGML_TYPE_Q8_0);
    // Unified paged KV policy (respects runtime.json, env, low_vmem, and >32K safety gate).
    const KvPagedPolicy kv_paged_policy = mobiinfer::resolve_runtime_kv_paged_policy(
            probe.context_size, cfg_kv_paged_opt, low_vmem, memory_budget_mb);
    if (probe.context_size > 32768 && !low_vmem) {
        if (resolved_kv_k != GGML_TYPE_Q8_0 || resolved_kv_v != GGML_TYPE_Q8_0) {
            LOGw("MoE runtime: forcing Q8_0 KV cache for ultra-long context (%d)", probe.context_size);
            resolved_kv_k = GGML_TYPE_Q8_0;
            resolved_kv_v = GGML_TYPE_Q8_0;
            probe.kv_q8_0 = true;
        }
    }
    probe.kv_paged = kv_paged_policy.enabled;
    probe.kv_streaming = moe_should_use_streaming_kv(probe.context_size, qwen4, low_vmem) && probe.kv_paged;
    impl->kv_streaming_upfront = probe.kv_streaming;
    const int htp_arch = mobiinfer::hexagon_htp_arch();
    const bool gsq_q3k = qwen4 && mobiinfer::is_qwen4_gsq_q3k(model);
    const bool gsq_v81 = mobiinfer::use_gsq_v81_profile(gsq_q3k, htp_arch);
    const bool is_q2k_layer = mobiinfer::use_q2k_layer_defaults(probe.layer0_bytes, gsq_q3k);
    const bool is_16g_device = phys_bytes >= 14LL * 1024LL * 1024LL * 1024LL;
    const bool qwen4_q2k_16g = qwen4 && !low_vmem && is_q2k_layer &&
        (memory_budget_mb >= 12000 || (is_16g_device && memory_budget_mb >= 10200));

    // Resolve speculative type and draft_n_max so verify_rows enters the memory plan.
    common_speculative_type spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
    int resolved_n_max = 0;
    int resolved_n_base = 0;
    float resolved_p_min_ext = -1.0f;
    bool resolved_adaptive = false;
    if (impl->dspark) {
        if (mtp_self) {
            spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
            resolved_n_max = cfg_draft_n_max > 0 ? cfg_draft_n_max : kMoeDefaultDraft;
            resolved_n_base = resolved_n_max;
        } else if (resolved_draft_path.empty()) {
            LOGw("MoE runtime: %s in %s; disabling speculative decoding",
                 draft_scan_failed ? "draft GGUF scan failed" : "no matching draft GGUF found", dir.c_str());
            impl->dspark = false;
        } else {
            std::string spec_low = spec_override_cfg.empty() ? resolved_draft_path : spec_override_cfg;
            std::transform(spec_low.begin(), spec_low.end(), spec_low.begin(),
                           [](unsigned char c) { return (char) std::tolower(c); });
            if (spec_low.find("dflash") != std::string::npos) {
                spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
            } else if (spec_low.find("dspark") != std::string::npos) {
                spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
            } else if (spec_low.find("eagle3") != std::string::npos) {
                spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3;
            } else if (spec_low.find("mtp") != std::string::npos) {
                spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
            } else if (spec_low.find("simple") != std::string::npos) {
                spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE;
            }
            mobiinfer::DraftDefaultsInput dft_in{};
            dft_in.is_dflash      = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
            dft_in.is_dspark      = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK);
            dft_in.qwen4          = qwen4;
            dft_in.qwen35         = qwen35;
            dft_in.minicpm5       = is_minicpm5;
            dft_in.sage           = sage;
            dft_in.is_q2k_layer   = is_q2k_layer;
            dft_in.fallback_draft = kMoeDefaultDraft;
            if (!config.contains("hc_group_norm")) {
                cfg_hc_group_norm = mobiinfer::default_hc_group_norm(dft_in);
            }
            const int default_n_base = mobiinfer::default_draft_n_max(dft_in);
            const int adapt_tri = mobiinfer::android_env_tribool("LLAMA_SPEC_ADAPTIVE");
            const bool adapt_disabled = (adapt_tri == 0);
            const bool adapt_forced = (adapt_tri == 1);
            const bool auto_adapt = !adapt_disabled && cfg_draft_n_max <= 0 &&
                                    mobiinfer::default_adaptive_draft_enabled(dft_in, gsq_v81);
            if (cfg_draft_n_max > 0) {
                resolved_n_max = cfg_draft_n_max;
                resolved_n_base = cfg_draft_n_base > 0
                    ? std::min(cfg_draft_n_base, resolved_n_max)
                    : resolved_n_max;
                resolved_adaptive = use_v75_dual_htp_defaults && !adapt_disabled;
            } else if (auto_adapt || adapt_forced) {
                resolved_n_base = mobiinfer::default_adaptive_draft_n_base(dft_in, memory_budget_mb);
                resolved_n_max = mobiinfer::default_adaptive_draft_n_max_cap(dft_in, memory_budget_mb);
                resolved_p_min_ext = mobiinfer::default_adaptive_draft_p_min_ext(dft_in);
                resolved_adaptive = true;
            } else {
                resolved_n_base = default_n_base;
                resolved_n_max = default_n_base;
                resolved_adaptive = false;
            }
        }
    }
    probe.draft_n_max = resolved_n_max;
    const bool draft_is_dspark_or_dflash =
        impl->dspark && !mtp_self &&
        (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
         spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
    probe.draft_n_swa = (draft_is_dspark_or_dflash && !resolved_draft_path.empty())
        ? probe_gguf_draft_n_swa(resolved_draft_path)
        : 0;
    probe.draft_swa = (probe.draft_n_swa > 0) ||
        (qwen4 && impl->dspark && spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
    const ggml_type default_draft_kv_type =
        (draft_is_dspark_or_dflash &&
         moe_should_use_q8_draft_kv(probe.context_size, probe.draft_swa, low_vmem, probe.kv_q8_0, probe.draft_n_swa))
        ? GGML_TYPE_Q8_0
        : GGML_TYPE_F16;
    ggml_type resolved_draft_kv_k = default_draft_kv_type;
    ggml_type resolved_draft_kv_v = default_draft_kv_type;
    if (!cfg_draft_cache_type_k.empty() && !parse_htp_kv_cache_type(cfg_draft_cache_type_k, resolved_draft_kv_k)) {
        LOGw("MoE runtime: unsupported Hexagon draft_cache_type_k='%s'; using %s",
             cfg_draft_cache_type_k.c_str(), ggml_type_name(resolved_draft_kv_k));
    }
    if (!cfg_draft_cache_type_v.empty() && !parse_htp_kv_cache_type(cfg_draft_cache_type_v, resolved_draft_kv_v)) {
        LOGw("MoE runtime: unsupported Hexagon draft_cache_type_v='%s'; using %s",
             cfg_draft_cache_type_v.c_str(), ggml_type_name(resolved_draft_kv_v));
    }
    probe.draft_kv_q8_0 = (resolved_draft_kv_k == GGML_TYPE_Q8_0 && resolved_draft_kv_v == GGML_TYPE_Q8_0);
    {
        mobiinfer::DraftDefaultsInput dft_dd{};
        dft_dd.is_dflash    = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
        dft_dd.is_dspark    = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK);
        dft_dd.qwen4        = qwen4;
        dft_dd.qwen35       = qwen35;
        dft_dd.minicpm5     = is_minicpm5;
        dft_dd.sage         = sage;
        dft_dd.is_q2k_layer = is_q2k_layer;
        probe.ddtree_enabled = has_cfg_spec_ddtree
            ? cfg_spec_ddtree
            : mobiinfer::default_spec_ddtree_enabled(dft_dd, low_vmem);
    }

    // Unified physical memory derivation across all models, quants, and RAM tiers.
    MoeMemoryPlan plan = moe_plan_memory(probe);
    // For top-16 MiniCPM5 under elastic chunk paging, keep adaptive n_max_cap=7 (8-row FRID
    // verify on full-resident K=4x40, base=3) gated on a full-resident K<=4 window and step
    // down cleanly (7 -> 4 -> 3) so extreme long-context / tight budgets never lose K=4 SLAB_NX fusion.
    if (resolved_adaptive && cfg_draft_n_max <= 0 &&
        spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK && is_minicpm5) {
        if (resolved_n_max > 4 &&
            (plan.total_slots < plan.n_expert || (chunk_paging_on && (plan.chunk.k == 0 || plan.chunk.k > 4)))) {
            resolved_n_base = std::min(resolved_n_base, 4);
            resolved_n_max  = std::min(resolved_n_max, 4);
            probe.draft_n_max = resolved_n_max;
            plan = moe_plan_memory(probe);
        }
        if (resolved_n_max > 3 && chunk_paging_on && (plan.chunk.k == 0 || plan.chunk.k > 4)) {
            resolved_n_base = std::min(resolved_n_base, 3);
            resolved_n_max  = std::min(resolved_n_max, 3);
            probe.draft_n_max = resolved_n_max;
            plan = moe_plan_memory(probe);
        }
    }
    // Keep 12 GB Qwen4 Q3_K adaptive speculative expansion gated on a healthy decode cache
    // (>= 48 cache slots) so long-context / tight-window setups never over-verify on narrow windows.
    if (resolved_adaptive && cfg_draft_n_max <= 0 &&
        spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && qwen4 && !is_q2k_layer &&
        plan.cache_slots < 48) {
        resolved_n_base = std::min(resolved_n_base, 3);
        resolved_n_max  = std::min(resolved_n_max, 3);
    }
    shared_pf_dec_pool_on = plan.shared_pf_dec_pool;
    probe.shared_pf_dec_pool = shared_pf_dec_pool_on;
    impl->memory_probe = probe;
    impl->cache_slots = plan.cache_slots;
    // Keep this default local to the tested Hexagon v81 elastic Q2_K profile.
    // Explicit runtime overrides, including zero, always take precedence.
    const bool v81_prefetch_profile = mobiinfer::use_v81_16g_q2k_prefetch_profile(
        qwen4_q2k_16g, is_16g_device, chunk_paging_on,
        memory_budget_mb, probe.context_size, htp_arch);
    const int default_prefetch = v81_prefetch_profile ? 8 : plan.prefetch;
    int prefetch = config_had_prefetch ? cfg_prefetch : default_prefetch;
    if (prefetch != plan.prefetch) {
        // Keep the total decode window within the budget when comparing prefetch depths.
        impl->cache_slots += plan.prefetch - prefetch;
    }
    if (benchmark_cache_slots != -1) {
        impl->cache_slots = benchmark_cache_slots;
    }
    const int eff_expert = std::max(1, plan.n_expert);
    const int eff_expert_used = std::max(1, plan.n_expert_used);
    const int min_cache_slots = std::min(eff_expert, std::max(8, eff_expert_used));
    if (impl->cache_slots < min_cache_slots) {
        throw std::invalid_argument("MoE cache window leaves fewer than required expert cache slots");
    }
    if (impl->cache_slots + prefetch > eff_expert) {
        if (benchmark_cache_slots != -1) {
            throw std::invalid_argument("MoE cache window exceeds model expert count");
        }
        impl->cache_slots = std::max(min_cache_slots, eff_expert - prefetch);
    }
    impl->prefetch = prefetch;
    impl->custom_cache_override = (benchmark_cache_slots != -1);
    impl->custom_ubatch_override = (cfg_ubatch != -1);
    impl->custom_prefetch_override = config_had_prefetch;

    int benchmark_bank = cfg_bank != -1 ? cfg_bank : plan.bank;
    int benchmark_batch = config_had_batch ? cfg_batch : plan.batch;
    int benchmark_ubatch = cfg_ubatch != -1 ? cfg_ubatch : plan.ubatch;
    if (cfg_ubatch == -1 && benchmark_batch > 0 && benchmark_ubatch > benchmark_batch) {
        benchmark_ubatch = benchmark_batch;
    }
    if (benchmark_ubatch < 1 || benchmark_ubatch > std::max(kMoeDefaultBatch, benchmark_batch)) {
        throw std::invalid_argument("Benchmark ubatch must be 1..batch");
    }
    if (benchmark_bank < eff_expert && benchmark_ubatch > benchmark_bank / eff_expert_used) {
        throw std::invalid_argument("MoE runtime: ubatch exceeds the expert bank capacity");
    }
    if (benchmark_batch < 0 || (benchmark_batch > 0 && benchmark_batch < benchmark_ubatch)) {
        throw std::invalid_argument("Benchmark batch must be >= ubatch");
    }
    if (!config_had_prefill_banks) {
        cfg_prefill_banks = plan.prefill_banks;
    }
    if (!config_had_phase_reuse) {
        phase_reuse = plan.phase_reuse;
    }
    if (prefetch <= 0 && impl->refresh) {
        LOGi("MoE runtime: refresh disabled: prefetch=%d (small-budget config)", prefetch);
        impl->refresh = 0;
    }
    if (!impl->ready && impl->refresh) {
        impl->refresh = 0;
    }
    LOGi("MoE memory plan: budget=%dMB ctx=%d kv=%s/%s dkv=%s/%s kv_paged=%d(%u/%u) kv_stream=%d extra_ctx=%.1fMiB layers=%d n_expert=%d slot=%.1fMiB dense=%.2fGiB fixed=%.2fGiB "
         "pool=%.2fGiB est=%.2fGiB dec_est=%.2fGiB shared_pf=%d -> W=%d (cache=%d + prefetch=%d) ubatch=%d batch=%d banks=%d",
         plan.budget_mb, probe.context_size, ggml_type_name(resolved_kv_k), ggml_type_name(resolved_kv_v),
         ggml_type_name(resolved_draft_kv_k), ggml_type_name(resolved_draft_kv_v),
         kv_paged_policy.enabled ? 1 : 0, kv_paged_policy.page_size, kv_paged_policy.init_pages,
         plan.kv_streaming ? 1 : 0,
         plan.extra_ctx_bytes / (1024.0 * 1024.0),
         plan.n_active_layers, plan.n_expert,
         plan.slot_bytes / (1024.0 * 1024.0),
         (probe.resident_dense_bytes > 0 ? probe.resident_dense_bytes : probe.dense_bytes) / (1024.0 * 1024.0 * 1024.0),
         plan.fixed_bytes / (1024.0 * 1024.0 * 1024.0),
         plan.pool_bytes / (1024.0 * 1024.0 * 1024.0),
         plan.estimated_bytes / (1024.0 * 1024.0 * 1024.0),
         plan.decode_estimated_bytes / (1024.0 * 1024.0 * 1024.0),
         plan.shared_pf_dec_pool ? 1 : 0,
         impl->cache_slots + prefetch, impl->cache_slots, prefetch,
         benchmark_ubatch, benchmark_batch, cfg_prefill_banks);

    p.model.path = model;
    p.moe_experts = experts;
    p.moe_slot_bank = benchmark_bank;
    p.n_ctx = probe.context_size;
    p.cache_type_k = resolved_kv_k;
    p.cache_type_v = resolved_kv_v;
    p.kv_paged = kv_paged_policy.enabled;
    p.kv_paged_explicit = true;
    p.kv_page_size = kv_paged_policy.page_size;
    p.kv_paged_init_pages = kv_paged_policy.init_pages;
    impl->kv_paged_active = kv_paged_policy.enabled;
    p.n_batch = benchmark_batch > 0 ? benchmark_batch : kMoeDefaultBatch;
    p.n_ubatch = benchmark_ubatch;
    impl->elastic_active = dynamic_window || baseless_pool_on || chunk_paging_on;
    if (cfg_ubatch == -1 && benchmark_ubatch >= 128 &&
            (benchmark_ubatch == 1024 || impl->elastic_active)) {
        // Reuse the elastic memory plan's allocation ceiling (typically 256).
        p.prefill_short_batch = benchmark_ubatch / 2;
    }
    p.n_ctx_checkpoints = cfg_ctx_checkpoints;
    // Disable upstream's 8 GiB RAM prompt cache by default on Android so
    // serialized KV+GDN states cannot accumulate outside moe_memory budgets;
    // explicit runtime.json (`cache_ram_mib`) or `debug.mobiinfer.cache_ram_mib`
    // overrides still take precedence.
    p.cache_ram_mib = mobiinfer::resolve_android_cache_ram_mib(
            config_had_cache_ram_mib, cfg_cache_ram_mib, prop_cache_ram_mib);
    if (probe.low_ram_slimming || probe.kv_streaming) {
        // Avoid retaining 63-400+ MiB of serialized GDN/KV state in per-slot
        // context checkpoints under tight budgets or ultra-long (>128K)
        // streaming KV contexts.
        if (!config_had_ctx_checkpoints) {
            p.n_ctx_checkpoints = 0;
        }
    }
    p.n_parallel = 1;
    p.n_gpu_layers = 99;
    p.devices = htp_devices;
    if (n_htp > 1) {
        p.split_mode = LLAMA_SPLIT_MODE_LAYER;
        std::fill_n(p.tensor_split, n_htp, 1.0f);
    }
    p.fit_params = false;
    p.warmup = false;
    p.ctx_shift = false;
    const int parsed_cpu_poll = mobiinfer::android_prop_get_int(
            "debug.mobiinfer.cpu_poll", 0, /*allow_zero=*/true);
    const uint32_t cpu_poll = static_cast<uint32_t>(std::clamp(parsed_cpu_poll, 0, 100));
    p.cpuparams.n_threads = p.cpuparams_batch.n_threads = 4;
    p.cpuparams.poll = p.cpuparams_batch.poll = cpu_poll;
#ifdef __ANDROID__
    apply_non_prime_cpumask(p.cpuparams);
    apply_non_prime_cpumask(p.cpuparams_batch);
#endif
    const bool use_vision_htp = impl->vision_htp.load(std::memory_order_acquire);
    p.mmproj_use_gpu = use_vision_htp;
    if (use_vision_htp) {
        // Pin vision explicitly to HTP0 so a co-registered Vulkan GPU never steals
        // vision offloading away from Hexagon on Snapdragon devices.
        env.set("MTMD_BACKEND_DEVICE", "HTP0");
    } else {
        env.unset("MTMD_BACKEND_DEVICE");
    }
    const int eff_max_tokens = impl->image_max_tokens > 0 ? impl->image_max_tokens : 64;
    const int eff_min_tokens = impl->image_min_tokens > 0
        ? std::min(impl->image_min_tokens, eff_max_tokens)
        : -1;
    if (eff_min_tokens > 0) p.image_min_tokens = eff_min_tokens;
    p.image_max_tokens = eff_max_tokens;
    p.enable_reasoning = impl->thinking.load(std::memory_order_acquire) ? -1 : 0;
    impl->apply_server_baseline_sampling(p.sampling);
    p.sampling.no_perf = false;

    if (impl->dspark) {
        if (mtp_self) {
            p.speculative.types = {COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
            p.speculative.draft.mparams.path.clear();
            p.speculative.draft.n_max = resolved_n_max;
            p.speculative.draft.cpuparams.n_threads = p.speculative.draft.cpuparams_batch.n_threads = 4;
            p.speculative.draft.cpuparams.poll = p.speculative.draft.cpuparams_batch.poll = cpu_poll;
#ifdef __ANDROID__
            apply_non_prime_cpumask(p.speculative.draft.cpuparams);
            apply_non_prime_cpumask(p.speculative.draft.cpuparams_batch);
#endif
            LOGi("MoE runtime: speculative type = draft-mtp (target MTP head, no draft model, n_max=%d)",
                 p.speculative.draft.n_max);
        } else if (!resolved_draft_path.empty()) {
            p.speculative.types = {spec_type};
            LOGi("MoE runtime: speculative type = %s",
                 common_speculative_type_to_str(spec_type).c_str());
            if (q4diag::env_a4_force()) {
                const bool shape_present = p.speculative.draft.block_rows > 0 &&
                                           p.speculative.draft.pool_size > 0;
                const bool type_compatible = spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
                LOGi("MoE runtime: A4 force diagnostic: spec_type=%s block_rows=%d "
                     "proposal_k=%d head_k=%d aux_rows=%d pool_size=%d shape_present=%d "
                     "type_compatible=%d",
                     common_speculative_type_to_str(spec_type).c_str(),
                     p.speculative.draft.block_rows, p.speculative.draft.proposal_k,
                     p.speculative.draft.head_k, p.speculative.draft.aux_rows,
                     p.speculative.draft.pool_size, shape_present ? 1 : 0,
                     type_compatible ? 1 : 0);
                if (!shape_present || !type_compatible) {
                    LOGw("MoE runtime: A4 force diagnostic: not arming A4 pool "
                         "(App has no block_rows/pool_size source; A4 also requires "
                         "draft-dspark + qwen35moe). Selected path stays %s.",
                         common_speculative_type_to_str(spec_type).c_str());
                } else {
                    LOGi("MoE runtime: A4 force diagnostic: A4 shape already "
                         "present; existing selection left unchanged");
                }
            }
            p.speculative.draft.mparams.path = resolved_draft_path;
            p.speculative.draft.n_gpu_layers = 99;
            p.speculative.draft.devices = p.devices;
            p.speculative.draft.cache_type_k = resolved_draft_kv_k;
            p.speculative.draft.cache_type_v = resolved_draft_kv_v;
            p.speculative.draft.cache_type_k_explicit = true;
            p.speculative.draft.cache_type_v_explicit = true;
            p.speculative.draft.n_max = resolved_n_max;
            p.speculative.draft.n_base = resolved_n_base;
            p.speculative.draft.p_min_ext = resolved_p_min_ext;
            p.speculative.draft.adaptive = resolved_adaptive;
            if (cfg_draft_p_min >= 0.0f && cfg_draft_p_min <= 1.0f) {
                p.speculative.draft.p_min = cfg_draft_p_min;
            }
            {
                mobiinfer::DraftDefaultsInput dft_ddtree{};
                dft_ddtree.is_dflash    = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
                dft_ddtree.is_dspark    = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK);
                dft_ddtree.qwen4        = qwen4;
                dft_ddtree.qwen35       = qwen35;
                dft_ddtree.minicpm5     = is_minicpm5;
                dft_ddtree.sage         = sage;
                dft_ddtree.is_q2k_layer = is_q2k_layer;
                const bool default_ddtree = mobiinfer::default_spec_ddtree_enabled(dft_ddtree, low_vmem);
                p.speculative.draft.ddtree_enabled = has_cfg_spec_ddtree ? cfg_spec_ddtree : default_ddtree;
                p.speculative.draft.ddtree_max_rows = mobiinfer::resolve_spec_ddtree_max_rows(
                        cfg_spec_ddtree_rows, p.speculative.draft.n_max);
                if (cfg_spec_ddtree_temp > 1e-4f) {
                    p.speculative.draft.ddtree_temp = cfg_spec_ddtree_temp;
                }
                if (cfg_spec_ddtree_top_k >= 1) {
                    p.speculative.draft.ddtree_top_k = cfg_spec_ddtree_top_k;
                }
            }
            if (qwen4) {
                auto set_default_env = [&](const char * name, const char * val) {
                    if (env.set_if_unset(name, val)) {
                        LOGi("MoE runtime: auto-enabled %s=%s for Qwen4", name, val);
                    }
                };
                const std::string rs_str = std::to_string(p.speculative.draft.n_max);
                set_default_env("LLAMA_QWEN4_RS", rs_str.c_str());
                if (cfg_dflash_sel_cpu) {
                    // Whole-graph batched DFlash2 execution (no per-node selector cb_eval split;
                    // safe on v81+ with 64B dcache flush stride and dst dirty overlap handling).
                    set_default_env("LLAMA_Q4_DFLASH_SYNC_SCOPE", "7");
                }
                set_default_env("LLAMA_Q4_FUSED_RS_VERIFY", "2");
                set_default_env("LLAMA_Q4_RS_HOST_BUFFER", "1");
                mobiinfer::apply_qwen4_target_sync_default(env, gsq_v81);
                if (probe.low_ram_slimming && p.speculative.draft.n_max >= 2 && !p.speculative.draft.ddtree_enabled) {
                    set_default_env("LLAMA_GDN_DEFERRED_COMMIT", "1");
                }
                apply_debug_env_override(env, "debug.mobiinfer.gdn_deferred_commit", "LLAMA_GDN_DEFERRED_COMMIT");
            }
            if ((spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
                 spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) &&
                p.speculative.draft.n_max >= p.n_ubatch) {
                if (!low_vmem) {
                    p.n_ubatch = std::max<int32_t>(p.n_ubatch, p.speculative.draft.n_max + 1);
                    if (p.n_batch < p.n_ubatch) {
                        p.n_batch = p.n_ubatch;
                    }
                    LOGw("MoE runtime: bumped n_ubatch=%d to satisfy draft n_max=%d",
                         p.n_ubatch, p.speculative.draft.n_max);
                } else {
                    throw std::invalid_argument("Speculative decoding requires ubatch >= draft length + 1");
                }
            }
            p.speculative.draft.cpuparams.n_threads = p.speculative.draft.cpuparams_batch.n_threads = 4;
            p.speculative.draft.cpuparams.poll = p.speculative.draft.cpuparams_batch.poll = cpu_poll;
#ifdef __ANDROID__
            apply_non_prime_cpumask(p.speculative.draft.cpuparams);
            apply_non_prime_cpumask(p.speculative.draft.cpuparams_batch);
#endif
        }
    }

    const int verify_rows = (!p.speculative.types.empty() && p.speculative.draft.n_max > 0)
        ? std::clamp(p.speculative.draft.n_max + 1, 1, 8)
        : 1;
    int physical_cache_slots = impl->cache_slots;
    if (chunk_paging_on) {
        dynamic_window = true;
        env.unset("LLAMA_MOE_SLAB_EXPERIMENT");
        if (!mobiinfer::android_env_is_set("LLAMA_MOE_OWNERSHIP_GROUP")) {
            env.set("LLAMA_MOE_OWNERSHIP_GROUP", "1");
        }
        if (!mobiinfer::android_env_is_set("LLAMA_MOE_CHUNK_PREALLOC")) {
            env.set("LLAMA_MOE_CHUNK_PREALLOC", "1");
        }
        if (!mobiinfer::android_env_is_set("LLAMA_MOE_PROGRESSIVE_BOOT")) {
            const bool enable_pb = has_cfg_progressive_boot ? cfg_progressive_boot : true;
            env.set_bool("LLAMA_MOE_PROGRESSIVE_BOOT", enable_pb);
        }
        const int phys_avg_w = impl->cache_slots + prefetch;
        if (!mobiinfer::android_env_is_set("LLAMA_MOE_BOOT_WINDOW")) {
            if (cfg_boot_window >= 16 && cfg_boot_window <= eff_expert) {
                env.set_int("LLAMA_MOE_BOOT_WINDOW", cfg_boot_window);
            } else {
                // Start boot_window higher (min(phys_avg_W, min(n_expert, 160))) for snappy out-of-the-box
                // R1 warm-up; try_prealloc_one()'s 1200 MiB RAM safety reserve still halts
                // synchronously if device MemAvailable is tight.
                const int boot_lo = std::min(eff_expert, std::max(16, min_cache_slots));
                const int auto_boot_w = std::clamp(std::min(phys_avg_w, std::min(eff_expert, 160)), boot_lo, eff_expert);
                env.set_int("LLAMA_MOE_BOOT_WINDOW", auto_boot_w);
            }
        }
        if (cfg_boot_step_chunks >= 1 && cfg_boot_step_chunks <= 32 &&
            !mobiinfer::android_env_is_set("LLAMA_MOE_BOOT_STEP_CHUNKS")) {
            env.set_int("LLAMA_MOE_BOOT_STEP_CHUNKS", cfg_boot_step_chunks);
        }
        if (!mobiinfer::android_env_is_set("LLAMA_MOE_PF_PROBATION")) {
            if (mobiinfer::should_default_enable_pf_probation(impl->ready != 0, prefetch)) {
                env.set("LLAMA_MOE_PF_PROBATION", "1");
            } else {
                env.unset("LLAMA_MOE_PF_PROBATION");
            }
        }
        if (!mobiinfer::android_env_is_set("LLAMA_MOE_CHUNK_EVICT_WEIGHTS")) {
            if (qwen4) {
                env.set("LLAMA_MOE_CHUNK_EVICT_WEIGHTS", mobiinfer::kQwen4ChunkEvictWeights);
            } else if (qwen35) {
                env.set("LLAMA_MOE_CHUNK_EVICT_WEIGHTS", mobiinfer::kQwen35ChunkEvictWeights);
            }
        }
        impl->custom_chunk_slots_override = mobiinfer::android_env_is_nonempty("LLAMA_MOE_CHUNK_SLOTS");
        impl->custom_k8_backings_override = mobiinfer::android_env_is_nonempty("LLAMA_MOE_K8_BACKINGS");
        impl->custom_budget_chunks_override = mobiinfer::android_env_is_nonempty("LLAMA_MOE_CHUNK_BUDGET_CHUNKS");
        const bool any_chunk_override = impl->custom_chunk_slots_override || impl->custom_k8_backings_override;
        const bool any_budget_override = mobiinfer::android_env_is_nonempty("LLAMA_MOE_CHUNK_BUDGET_MB") ||
                                         impl->custom_budget_chunks_override;
        const bool has_evict_weights = mobiinfer::android_env_is_nonempty("LLAMA_MOE_CHUNK_EVICT_WEIGHTS");
        const int total_w = impl->cache_slots + prefetch;
        if (!any_chunk_override) {
            int nonunif_budget_chunks = 0;
            MoeChunkGeometry geom{};
            const bool allow_nonunif = (qwen4 || qwen35) && !any_budget_override &&
                                       has_evict_weights;
            if (allow_nonunif) {
                geom = moe_select_nonuniform_chunk_geometry(
                    total_w, prefetch, verify_rows, probe.n_expert_used,
                    probe.n_expert, probe.n_active_layers, nonunif_budget_chunks);
            }
            if (geom.k > 0 && geom.chunk_slots > 0 && nonunif_budget_chunks > 0) {
                physical_cache_slots = std::max(min_cache_slots, total_w - prefetch);
                impl->cache_slots = geom.total_slots - prefetch;
                env.set_int("LLAMA_MOE_K8_BACKINGS", geom.k);
                env.set_int("LLAMA_MOE_CHUNK_SLOTS", geom.chunk_slots);
                env.set_int("LLAMA_MOE_CHUNK_BUDGET_CHUNKS", nonunif_budget_chunks);
                LOGi("MoE runtime: chunk_paging non-uniform geometry: virt_W=%d (cache=%d + prefetch=%d) phys_avg_W=%d rows=%d K=%d chunk_slots=%d base=%d budget_chunks=%d",
                     geom.total_slots, impl->cache_slots, prefetch, total_w, verify_rows,
                     geom.k, geom.chunk_slots, geom.base_chunks, nonunif_budget_chunks);
            } else {
                geom = moe_select_chunk_geometry(
                    total_w, prefetch, verify_rows, probe.n_expert_used, probe.n_expert);
                if (geom.k > 0 && geom.chunk_slots > 0) {
                    impl->cache_slots = geom.total_slots - prefetch;
                    physical_cache_slots = impl->cache_slots;
                    env.set_int("LLAMA_MOE_K8_BACKINGS", geom.k);
                    env.set_int("LLAMA_MOE_CHUNK_SLOTS", geom.chunk_slots);
                    LOGi("MoE runtime: chunk_paging auto-geometry: W=%d (cache=%d + prefetch=%d) rows=%d K=%d chunk_slots=%d base=%d",
                         geom.total_slots, impl->cache_slots, prefetch, verify_rows,
                         geom.k, geom.chunk_slots, geom.base_chunks);
                } else {
                    const int need_base = std::min(verify_rows * probe.n_expert_used, probe.n_expert) + prefetch;
                    LOGw("MoE runtime: chunk_paging: no valid K for W=%d (need_base=%d, rows=%d); falling back to standard dynamic window",
                         total_w, need_base, verify_rows);
                    chunk_paging_on = false;
                    env.unset("LLAMA_MOE_CHUNK_PAGING");
                }
            }
        } else if (impl->custom_chunk_slots_override && !impl->custom_k8_backings_override) {
            const int cs = mobiinfer::android_env_get_int_bounded("LLAMA_MOE_CHUNK_SLOTS", 0, min_cache_slots, 64);
            if (cs >= min_cache_slots && cs <= 64) {
                int k = std::max(2, std::min(8, total_w / cs));
                const int adj_w = k * cs;
                if (adj_w - prefetch >= min_cache_slots) {
                    impl->cache_slots = adj_w - prefetch;
                    physical_cache_slots = impl->cache_slots;
                    env.set_int("LLAMA_MOE_K8_BACKINGS", k);
                    LOGi("MoE runtime: chunk_paging matched K=%d for chunk_slots=%d -> W=%d (cache=%d + prefetch=%d)",
                         k, cs, adj_w, impl->cache_slots, prefetch);
                }
            }
        }
    }
    impl->chunk_paging_active = chunk_paging_on;
    impl->memory_probe.chunk_paging = chunk_paging_on;
    if (chunk_paging_on) {
        // Apply RAM-tiered default watermarks across all chunk_paging models (4K/13K/128K/1M)
        // so init prealloc, progressive boot, and post-load/post-generate pressure recovery
        // share one ZRAM-safe floor above OEM lmkd thresholds. Explicit user/prop overrides win
        // while preserving strict shrink_low < grow_high hysteresis on partial overrides.
        const bool reserve_q3k_prefill = shared_pf_dec_pool_on && gsq_v81 && memory_budget_mb >= 12000;
        const auto wm = mobiinfer::resolve_default_chunk_watermarks(
            phys_bytes, probe.kv_streaming, reserve_q3k_prefill);
        const bool has_low  = mobiinfer::android_env_is_set("LLAMA_MOE_CHUNK_SHRINK_LOW_MB");
        const bool has_high = mobiinfer::android_env_is_set("LLAMA_MOE_CHUNK_GROW_HIGH_MB");
        int32_t eff_low  = wm.shrink_low_mb;
        int32_t eff_high = wm.grow_high_mb;
        if (!has_low && !has_high) {
            env.set_int("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", eff_low);
            env.set_int("LLAMA_MOE_CHUNK_GROW_HIGH_MB",  eff_high);
        } else if (!has_low && has_high) {
            eff_high = mobiinfer::android_env_get_int_bounded("LLAMA_MOE_CHUNK_GROW_HIGH_MB", wm.grow_high_mb, 1, 65536);
            eff_low  = std::min<int32_t>(wm.shrink_low_mb, std::max<int32_t>(1, eff_high - 256));
            if (eff_low < eff_high) {
                env.set_int("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", eff_low);
            }
        } else if (has_low && !has_high) {
            eff_low  = mobiinfer::android_env_get_int_bounded("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", wm.shrink_low_mb, 1, 65536);
            eff_high = std::max<int32_t>(wm.grow_high_mb, std::min<int32_t>(65536, eff_low + 256));
            env.set_int("LLAMA_MOE_CHUNK_GROW_HIGH_MB", eff_high);
        } else {
            eff_low  = mobiinfer::android_env_get_int_bounded("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", wm.shrink_low_mb, 1, 65536);
            eff_high = mobiinfer::android_env_get_int_bounded("LLAMA_MOE_CHUNK_GROW_HIGH_MB",  wm.grow_high_mb,  1, 65536);
        }
        LOGi("MoE runtime: chunk_paging watermarks: shrink_low=%dMB grow_high=%dMB (ram_gb=%.1f kv_streaming=%d)",
             (int) eff_low, (int) eff_high, phys_bytes / (1024.0 * 1024.0 * 1024.0),
             probe.kv_streaming ? 1 : 0);
    } else {
        shared_pf_dec_pool_on = false;
    }
    impl->memory_probe.shared_pf_dec_pool = shared_pf_dec_pool_on;
    if (shared_pf_dec_pool_on) {
        env.set("LLAMA_MOE_SHARED_PF_DEC_POOL", "1");
    } else {
        env.unset("LLAMA_MOE_SHARED_PF_DEC_POOL");
    }
    const int ec_cap = (chunk_paging_on && plan.elastic_compute_cap > 0 && p.n_ubatch > plan.elastic_compute_cap)
        ? plan.elastic_compute_cap
        : ((chunk_paging_on && p.n_ubatch > 256) ? 256 : 0);
    if (ec_cap > 0) {
        env.set_int("LLAMA_ELASTIC_COMPUTE_UBATCH", ec_cap);
        LOGi("MoE runtime: elastic HTP compute buffer enabled (resident_cap=%d, burst_ubatch=%d)", ec_cap, p.n_ubatch);
    } else {
        env.unset("LLAMA_ELASTIC_COMPUTE_UBATCH");
    }
    if (impl->dspark && !mtp_self && !resolved_draft_path.empty()) {
        mobiinfer::DraftDefaultsInput dft_in{};
        dft_in.is_dflash   = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
        dft_in.is_dspark   = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK);
        dft_in.qwen4       = qwen4;
        dft_in.qwen35      = qwen35;
        dft_in.minicpm5    = is_minicpm5;
        dft_in.sage        = sage;
        dft_in.is_q2k_layer = is_q2k_layer;
        dft_in.cache_slots = physical_cache_slots;
        const float auto_p_min = mobiinfer::default_draft_p_min(dft_in);
        const float eff_p_min  = mobiinfer::resolve_draft_p_min(cfg_draft_p_min, auto_p_min);
        if (eff_p_min != p.speculative.draft.p_min) {
            p.speculative.draft.p_min = eff_p_min;
            LOGi("MoE runtime: auto draft_p_min=%.2f (cache_slots=%d)",
                 p.speculative.draft.p_min, physical_cache_slots);
        }
        const auto eff_ddtree = common_speculative_resolve_ddtree_config(p.speculative.draft);
        LOGi("MoE runtime: draft = %s (n_max=%d p_min=%.2f ddtree=%d rows=%d temp=%.2f top_k=%d)",
             resolved_draft_path.c_str(), p.speculative.draft.n_max, p.speculative.draft.p_min,
             eff_ddtree.enabled ? 1 : 0, eff_ddtree.effective_max_rows(),
             (double) eff_ddtree.effective_temp(), eff_ddtree.effective_top_k());
        if (eff_ddtree.enabled && qwen4 &&
            eff_ddtree.effective_max_rows() - 1 > p.speculative.draft.n_max) {
            LOGw("MoE runtime: DDTree max_rows=%d exceeds draft n_max+1=%d (RS ring depth); "
                 "DDTree will fall back to linear verification unless LLAMA_QWEN4_RS >= %d",
                 eff_ddtree.effective_max_rows(), p.speculative.draft.n_max + 1,
                 eff_ddtree.effective_max_rows() - 1);
        }
    }
    if (baseless_pool_on) {
        // READY/REFRESH slot-manager is incompatible with baseless direct pool;
        // force both off cleanly instead of crashing at init.
        // Note: chunk_paging now supports READY=1 / REFRESH=1 via sparse backed
        // slot ranges in slot_manager.
        if (impl->ready || impl->refresh) {
            LOGi("MoE runtime: forcing READY=0 REFRESH=0 (baseless_pool=1)");
            impl->ready = 0;
            impl->refresh = 0;
        }
        if (cfg_prefill_banks > 1) {
            LOGi("MoE runtime: forcing single prefill bank for baseless_pool=1 (was %d)",
                 cfg_prefill_banks);
            cfg_prefill_banks = 1;
            cfg_prefill_prefetch = 0;
            cfg_prefill_dec_ram_hit = 0;
            cfg_prefill_split = 0;
        }
    } else if (chunk_paging_on && !config_had_prefill_banks && cfg_prefill_banks > 1 && plan.prefill_banks <= 1) {
        // Under dynamic_window/chunk_paging, prefill banks cannot phase-reuse the decode pool.
        // Only downgrade when moe_plan_memory() did not explicitly budget 2 banks for this tier.
        LOGi("MoE runtime: using single prefill bank for chunk_paging=1 (was %d, saves 252 MiB)",
             cfg_prefill_banks);
        cfg_prefill_banks = 1;
        cfg_prefill_prefetch = 0;
        cfg_prefill_split = 0;
    }
    // Must be set before server_context::load_model(): the model captures the
    // dynamic-window mode once and allocates its own arena on that basis.
    if (dynamic_window) {
        env.set("LLAMA_MOE_DYNAMIC_WINDOW", "1");
    } else {
        env.unset("LLAMA_MOE_DYNAMIC_WINDOW");
    }
    env.set_int("LLAMA_MOE_DECODE_WINDOW", impl->cache_slots);
    env.set_bool("LLAMA_MOE_PHASE_REUSE", phase_reuse);
    // Optional per-layer decode windows ("llama,windows" style: "0:16,1:19,...").
    // Overrides the uniform DECODE_WINDOW above; needed to reallocate the same
    // RAM across layers (dispersed early layers need bigger windows than
    // concentrated late layers).
    const bool allow_default_lw = mobiinfer::android_env_leading_one("LLAMA_MOE_DEFAULT_LAYER_WINDOWS");
    impl->custom_layer_windows = layer_windows.custom();
    const std::string resolved_layer_windows = layer_windows.resolve(
            qwen4_q2k_16g, benchmark_cache_slots, config_had_prefetch,
            impl->cache_slots, prefetch, n_htp, allow_default_lw);
    if (mobiinfer::apply_layer_windows(env, resolved_layer_windows, chunk_paging_on)) {
        LOGi("MoE runtime: layer windows: %s (cache=%d prefetch=%d n_htp=%d)",
             impl->custom_layer_windows ? "custom" : "qwen4-16g-nonuniform",
             impl->cache_slots, prefetch, n_htp);
    }
    // Optional static hot-expert table (one layer per line, expert ids).
    // Default LLAMA_MOE_PREWARM_PIN=0 so prewarm warms the initial window
    // without permanently pinning slots against LRU eviction across language
    // or domain shifts (unless overridden by env or debug.mobiinfer.prewarm_pin).
    // Relative paths resolve against the model directory.
    if (!cfg_prewarm.empty()) {
        const std::string p = cfg_prewarm.front() == '/'
                ? cfg_prewarm : impl->directory + "/" + cfg_prewarm;
        env.set("LLAMA_MOE_PREWARM", p);
    } else {
        env.unset("LLAMA_MOE_PREWARM");
    }
    env.set_if_unset("LLAMA_MOE_PREWARM_PIN", "0");
    apply_debug_env_override(env, "debug.mobiinfer.prewarm_pin", "LLAMA_MOE_PREWARM_PIN");
    env.set_int("LLAMA_MOE_IO_THREADS", io_threads);
    env.set_bool("LLAMA_MOE_LOOKAHEAD_PREFETCH", prefetch > 0);
    env.set_int("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", prefetch);
    // bench v3 default (fastest arm, 2026-11-10): H2/Q4/MAX_ROWS 8,
    // IO8/W80/P8, READY=1/REFRESH=1 (bench measured 21.9 t/s). Human asked
    // the App default to match the bench default, so enable the ready/refresh
    // pair here; it needs READY=1, H2, prefetch/read>0, window/depth>0 and
    // bank>=2*depth+8, all of which hold for the defaults above.
    env.set_int("LLAMA_MOE_LOOKAHEAD_HORIZON", cfg_lookahead_horizon);
    env.set_bool("LLAMA_Q4_HC_FUSED", cfg_hc_fused != 0);
    env.set_int("LLAMA_Q4_HC_GROUP_NORM", cfg_hc_group_norm);
    env.set("LLAMA_MOE_PREFETCH_QUEUE", "4");
    env.set_int("LLAMA_MOE_WINDOW_MAX_ROWS", chunk_paging_on ? verify_rows : 8);
    env.set_bool("LLAMA_MOE_EXPERT_READY", impl->ready != 0);
    env.set_bool("LLAMA_MOE_PREFETCH_REFRESH", impl->refresh != 0);
    if (use_v75_dual_htp_defaults) {
        LOGi("Qwen4 Hexagon v75 defaults: htp=%d cache=%d draft_n_base=%d draft_n_max=%d adaptive=%d ubatch=%u bank=%d ctx=%u",
             n_htp, impl->cache_slots, resolved_n_base, resolved_n_max, resolved_adaptive ? 1 : 0,
             p.n_ubatch, p.moe_slot_bank, p.n_ctx);
    }
    LOGi("MoE runtime: expert configuration: cache=%d prefetch=%d io_threads=%d dynamic_window=%d baseless=%d chunk_paging=%d",
         impl->cache_slots, prefetch, io_threads, dynamic_window ? 1 : 0,
         baseless_pool_on ? 1 : 0, chunk_paging_on ? 1 : 0);
    if (mobiinfer::android_env_is_one("LLAMA_Q4_TRACE")) {
        const auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        nlohmann::json config={{"version",1},{"cache_slots",impl->cache_slots},{"prefetch",prefetch},
            {"io_threads",io_threads},{"ready",impl->ready},{"refresh",impl->refresh},{"configured_ms",ms},{"complete",true}};
        const std::string trace_cfg_path = mobiinfer::pressure_controller().get_files_dir() + "/q4-expert-config.json";
        std::ofstream config_file(trace_cfg_path, std::ios::trunc);
        config_file << config.dump() << "\n";config_file.close();
        if (!config_file)throw std::runtime_error("failed to persist traced expert configuration");
    }
    env.set_int("LLAMA_MOE_PREFILL_WARM_ROWS", cfg_prefill_warm_rows);
    if (cfg_prefill_warm_rank_first) {
        env.set("LLAMA_MOE_PREFILL_WARM_RANK_FIRST", "1");
    } else {
        env.unset("LLAMA_MOE_PREFILL_WARM_RANK_FIRST");
    }
    if (cfg_prefill_warm_threads > 0) {
        env.set_int("LLAMA_MOE_PREFILL_WARM_THREADS", cfg_prefill_warm_threads);
    } else {
        env.unset("LLAMA_MOE_PREFILL_WARM_THREADS");
    }
    if (cfg_prefill_warm_pace_us > 0) {
        env.set_int("LLAMA_MOE_PREFILL_WARM_PACE_US", cfg_prefill_warm_pace_us);
    } else {
        env.unset("LLAMA_MOE_PREFILL_WARM_PACE_US");
    }
    if (cfg_mm_dense_hvx_max_rows >= 0) {
        env.set_int("GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS", cfg_mm_dense_hvx_max_rows);
    } else {
        env.unset("GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS");
    }
    if (cfg_moe_hvx_first_max_nrows >= 4) {
        env.set_int("GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS", cfg_moe_hvx_first_max_nrows);
    } else {
        env.unset("GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS");
    }
    impl->min_quant_group_layers = min_quant_group_layers;
    impl->auto_prefill_banks_eligible =
        !config_had_prefill_banks && !impl->custom_layer_windows &&
        prefill_accel_arch && !low_vmem &&
        phase_reuse && !dynamic_window && !chunk_paging_on && !baseless_pool_on &&
        n_htp == 1 && probe.n_expert > 0 && min_quant_group_layers > 0;
    const int resolved_prefill_banks =
        impl->resolve_auto_prefill_banks(cfg_prefill_banks, impl->cache_slots + prefetch);
    if (resolved_prefill_banks != cfg_prefill_banks) {
        cfg_prefill_banks = resolved_prefill_banks;
        LOGi("MoE runtime: enabling %d-bank phase-reuse prefill prefetch for arch=%s "
             "(W=%d, min_group_layers=%d, 0 extra RAM)",
             cfg_prefill_banks, expert_arch.empty() ? "qwen4" : expert_arch.c_str(),
             impl->cache_slots + prefetch, min_quant_group_layers);
    }
    impl->custom_prefill_banks_override = config_had_prefill_banks;
    impl->prefill_banks = cfg_prefill_banks;
    env.set_int("LLAMA_MOE_PREFILL_BANKS", cfg_prefill_banks);
    env.set_bool("LLAMA_MOE_PREFILL_PREFETCH", cfg_prefill_prefetch != 0);
    if (cfg_merge_reads >= 0) {
        env.set_int("LLAMA_MOE_MERGE_READS", cfg_merge_reads);
    } else {
        env.unset("LLAMA_MOE_MERGE_READS");
    }
    if (cfg_merge_max_experts > 0) {
        env.set_int("LLAMA_MOE_MERGE_MAX_EXPERTS", cfg_merge_max_experts);
    } else {
        env.unset("LLAMA_MOE_MERGE_MAX_EXPERTS");
    }
    if (config_had_prefill_prefetch_topk && cfg_prefill_prefetch_topk > 0) {
        env.set_int("LLAMA_MOE_PREFILL_PREFETCH_TOPK", cfg_prefill_prefetch_topk);
    } else {
        env.unset("LLAMA_MOE_PREFILL_PREFETCH_TOPK");
    }
    if (config_had_prefill_prefetch_all_rows) {
        mobiinfer::apply_prefetch_all_rows(env, cfg_prefill_prefetch_all_rows);
    } else {
        env.unset("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS");
    }
    env.set_bool("LLAMA_MOE_PREFILL_DEC_RAM_HIT", cfg_prefill_dec_ram_hit != 0);
    env.set_int("LLAMA_MOE_PREFILL_SPLIT", cfg_prefill_split);
    env.set_bool("GGML_HEXAGON_MOE_HMX_PIPELINE", cfg_moe_hmx_pipeline != 0);
    env.set_bool("LLAMA_Q4_DFLASH_SEL_CPU", cfg_dflash_sel_cpu != 0);
    env.set("LLAMA_MOE_PREFETCH_MAX_ROWS", "8");
    env.set("LLAMA_MOE_PREFILL_SORT_READS", "1");
    env.set("MB_MEDIA_EMBD_BATCH", "1");
    env.set("LLAMA_DSPARK_MEDIA_FEATURES", "1");
    env.set("LLAMA_DSPARK_TARGET_POSITIONS", "1");
}

MoeRuntime::~MoeRuntime() {
    // Stop and join the loopback HTTP server first so every in-flight request
    // drains and cancels cleanly before server_context terminates.
    impl->cancel_requested.store(true, std::memory_order_release);
    if (impl->server) impl->server->wakeup();
    stopLocalApi();
    impl->stop_boot_pacer();
    // Disarm pressure first (waking any waiter) and stop the decode owner
    // before unregistering the callback or restoring runtime-managed env vars.
    auto & pressure = mobiinfer::pressure_controller();
    pressure.set_elastic(false);
    pressure.set_kv_paged(false);
    pressure.set_kv_streaming_pinned(false);
    impl->reader.reset();
    if (impl->server) {
        impl->server->terminate();
    }
    if (impl->worker.joinable()) impl->worker.join();
    if (impl->server) {
        impl->server->set_moe_pressure_owner_cb(nullptr);
    }
    impl->reset_server_safely();
    impl->env_guard.restore();
}

bool MoeRuntime::Impl::apply_vision_memory_budget(
        const char * reason,
        bool require_known_mmproj_bytes,
        MoeMemoryProbe & out_probe,
        MoeMemoryPlan & out_plan) {
    if (custom_cache_override || custom_prefetch_override) {
        return false;
    }
    if (require_known_mmproj_bytes && memory_probe.mmproj_bytes <= 0) {
        return false;
    }
    out_probe = memory_probe;
    if (!require_known_mmproj_bytes && out_probe.mmproj_bytes <= 0 && !vision_path.empty()) {
        std::error_code ec;
        const auto mm_sz = std::filesystem::file_size(vision_path, ec);
        if (!ec && mm_sz > 0) {
            out_probe.mmproj_bytes = (int64_t) mm_sz;
        }
    }
    out_probe.eager_mmproj = true;
    out_plan = moe_plan_memory(out_probe);
    int vcache = out_plan.cache_slots;
    int vpref = out_plan.prefetch;
    const int min_vcache = std::min(std::max(1, out_plan.n_expert), std::max(8, out_plan.n_expert_used));
    chunk_paging_active = apply_planned_window_envs(
        env_guard, vcache, vpref, out_plan.chunk, chunk_paging_active,
        custom_chunk_slots_override, custom_k8_backings_override,
        custom_budget_chunks_override, min_vcache);
    if (out_plan.shared_pf_dec_pool && chunk_paging_active) {
        env_guard.set("LLAMA_MOE_SHARED_PF_DEC_POOL", "1");
    } else {
        env_guard.unset("LLAMA_MOE_SHARED_PF_DEC_POOL");
    }
    cache_slots = vcache;
    prefetch = vpref;
    if (!custom_ubatch_override && out_plan.ubatch > 0 && out_plan.ubatch != params.n_ubatch) {
        const int min_ubatch = std::max(1, params.speculative.draft.n_max + 1);
        const int max_ubatch = std::max(min_ubatch, std::max(params.n_batch, out_plan.batch));
        const int vubatch = std::clamp(out_plan.ubatch, min_ubatch, max_ubatch);
        params.n_ubatch = vubatch;
        if (out_plan.batch > 0) {
            params.n_batch = std::max(vubatch, out_plan.batch);
        }
        params.prefill_short_batch = (vubatch >= 128 && (vubatch == 1024 || elastic_active))
            ? (vubatch / 2)
            : 0;
        LOGi("MoE runtime: %s updated n_ubatch=%d n_batch=%d prefill_short_batch=%d",
             reason, params.n_ubatch, params.n_batch, params.prefill_short_batch);
    }
    const int resize_ec_cap = (chunk_paging_active && out_plan.elastic_compute_cap > 0 && params.n_ubatch > out_plan.elastic_compute_cap)
        ? out_plan.elastic_compute_cap
        : ((chunk_paging_active && params.n_ubatch > 256) ? 256 : 0);
    if (resize_ec_cap > 0) {
        env_guard.set_int("LLAMA_ELASTIC_COMPUTE_UBATCH", resize_ec_cap);
    } else {
        env_guard.unset("LLAMA_ELASTIC_COMPUTE_UBATCH");
    }
    if (!custom_prefill_banks_override) {
        const int vbanks = auto_prefill_banks_eligible
            ? resolve_auto_prefill_banks(out_plan.prefill_banks, cache_slots + prefetch)
            : out_plan.prefill_banks;
        if (vbanks != prefill_banks) {
            prefill_banks = vbanks;
            env_guard.set_int("LLAMA_MOE_PREFILL_BANKS", vbanks);
            if (vbanks <= 1) {
                env_guard.set("LLAMA_MOE_PREFILL_PREFETCH", "0");
            }
            LOGi("MoE runtime: %s updated LLAMA_MOE_PREFILL_BANKS=%d (W=%d, min_group_layers=%d)",
                 reason, vbanks, cache_slots + prefetch, min_quant_group_layers);
        }
    }
    if (prefetch <= 0 && refresh) {
        refresh = 0;
        env_guard.set("LLAMA_MOE_PREFETCH_REFRESH", "0");
    }
    mobiinfer::reset_vision_layer_windows(env_guard, custom_layer_windows);
    return true;
}

void MoeRuntime::setVisionPath(const std::string & path) {
    impl->vision_path = path;
    std::error_code ec;
    const auto mm_sz = std::filesystem::file_size(path, ec);
    if (!ec && mm_sz > 0) {
        impl->memory_probe.mmproj_bytes = (int64_t) mm_sz;
    }
    if (impl->benchmark_eager_mmproj) {
        impl->params.mmproj.path = path;
        MoeMemoryProbe vp{};
        MoeMemoryPlan vplan{};
        if (impl->apply_vision_memory_budget("eager mmproj", /*require_known_mmproj_bytes=*/true, vp, vplan)) {
            LOGi("MoE runtime: eager mmproj plan (%.1f MiB): W=%d (cache=%d + prefetch=%d) K=%d cs=%d",
                 vp.mmproj_bytes / (1024.0 * 1024.0), impl->cache_slots + impl->prefetch,
                 impl->cache_slots, impl->prefetch, vplan.chunk.k, vplan.chunk.chunk_slots);
        }
    }
}

void MoeRuntime::setSessionKvSnapshotStore(
        std::shared_ptr<llama_kv_snapshot_store> store,
        std::shared_ptr<std::atomic<bool>>       enabled_flag,
        uint32_t                                 min_tokens) {
    std::shared_ptr<llama_kv_snapshot_store> old_store;
    std::shared_ptr<std::atomic<bool>>       old_flag;
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        old_store = std::move(impl->session_kv_snapshot_store);
        old_flag  = std::move(impl->session_kv_snapshot_enabled_flag);
        impl->session_kv_snapshot_store        = std::move(store);
        impl->session_kv_snapshot_enabled_flag = std::move(enabled_flag);
        impl->session_kv_snapshot_min_tokens   = min_tokens;
        if (impl->kv_snap_server) {
            impl->kv_snap_server->set_kv_snapshot_store(
                impl->session_kv_snapshot_store,
                impl->session_kv_snapshot_enabled_flag,
                impl->session_kv_snapshot_min_tokens);
        }
    }
}

void MoeRuntime::invalidateKvSnapPreload() {
    impl->slot_external_seq.fetch_add(1, std::memory_order_acq_rel);
}

bool MoeRuntime::start() {
    impl->last_error.clear();
    common_log_set_file(common_log_main(), (impl->directory + "/runtime.log").c_str());
    common_log_set_timestamps(common_log_main(), true);
    // Avoid starting a retry late in LlamaEngine's 120s prepare window.
    // These admission limits do not interrupt a synchronous model load.
    constexpr int64_t kStartRetryBudgetMs  = 60'000;
    constexpr int64_t kStartMaxEstimatedMs = 95'000;
    using steady_clock = std::chrono::steady_clock;
    const auto start_tp = steady_clock::now();
    const auto elapsed_ms_since = [](steady_clock::time_point since) -> int64_t {
        return std::chrono::duration_cast<std::chrono::milliseconds>(steady_clock::now() - since).count();
    };

    const bool initial_dspark = impl->dspark;
    const bool initial_vision_htp = impl->vision_htp.load(std::memory_order_acquire);
    const bool has_mmproj = !impl->params.mmproj.path.empty();
    int attempts = 0;
    bool retry_budget_exceeded = false;
    std::string skipped_retry_reason;

    auto run_attempt = [&]() -> std::pair<bool, int64_t> {
        ++attempts;
        const auto attempt_tp = steady_clock::now();
        impl->server = std::make_unique<server_context>();
        {
            std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
            impl->kv_snap_server = impl->server.get();
            if (impl->session_kv_snapshot_store || impl->session_kv_snapshot_enabled_flag) {
                impl->kv_snap_server->set_kv_snapshot_store(
                    impl->session_kv_snapshot_store,
                    impl->session_kv_snapshot_enabled_flag,
                    impl->session_kv_snapshot_min_tokens);
            }
        }
        const auto mmproj_retry_until = impl->vision_htp.load(std::memory_order_acquire)
            ? start_tp + std::chrono::milliseconds(kStartRetryBudgetMs)
            : steady_clock::time_point{};
        impl->params.enable_reasoning =
            impl->thinking.load(std::memory_order_acquire) ? -1 : 0;
        impl->apply_server_baseline_sampling(impl->params.sampling);
        const bool ok = impl->server->load_model(impl->params, mmproj_retry_until);
        if (ok && has_mmproj) {
            impl->vision_htp.store(impl->params.mmproj_use_gpu, std::memory_order_release);
        }
        return { ok, elapsed_ms_since(attempt_tp) };
    };

    auto within_retry_budget = [&](int64_t last_attempt_ms, const char * label) -> bool {
        const int64_t total_ms = elapsed_ms_since(start_tp);
        if (total_ms >= kStartRetryBudgetMs || total_ms + last_attempt_ms > kStartMaxEstimatedMs) {
            retry_budget_exceeded = true;
            skipped_retry_reason = label;
            LOGw("MoE runtime: skipping %s retry (elapsed=%lldms, last_attempt=%lldms, budget=%lldms/%lldms)",
                 label, (long long) total_ms, (long long) last_attempt_ms,
                 (long long) kStartRetryBudgetMs, (long long) kStartMaxEstimatedMs);
            return false;
        }
        return true;
    };

    LOGi("MoE runtime: mmproj: %s", has_mmproj ? "loading" : "deferred until image input");
    LOGi("MoE runtime: vision=%s dspark=%d bank=%d batch=%d ubatch=%d n_max=%d budget=%dMB cache=%d image_tokens=%d..%d temp=0 seed=42",
         impl->vision_htp.load(std::memory_order_acquire) ? "HTP" : "CPU", impl->dspark, impl->params.moe_slot_bank,
         impl->params.n_batch, impl->params.n_ubatch, impl->params.speculative.draft.n_max,
         impl->memory_budget_mb, impl->cache_slots, impl->params.image_min_tokens,
         impl->params.image_max_tokens);
    auto [loaded, last_attempt_ms] = run_attempt();
    if (!loaded && impl->dspark && !impl->server->mmproj_load_failed() &&
        within_retry_budget(last_attempt_ms, "no-draft")) {
        LOGw("MoE runtime: model initialization failed with speculative decoding enabled; "
             "retrying without it (see preceding loader errors for cause)");
        impl->reset_server_safely();
        impl->dspark = false;
        impl->params.speculative.types.clear();
        impl->params.speculative.draft.mparams.path.clear();
        impl->draft_file_size = 0;
        impl->draft_file_mtime_ns = 0;
        std::tie(loaded, last_attempt_ms) = run_attempt();
    }
    if (!loaded) {
        impl->reset_server_safely();
        const int64_t total_ms = elapsed_ms_since(start_tp);
        const char * init_vis  = !has_mmproj ? "none" : (initial_vision_htp ? "HTP" : "CPU");
        const char * final_vis = !has_mmproj ? "none" : (impl->vision_htp.load(std::memory_order_acquire) ? "HTP" : "CPU");
        std::ostringstream oss;
        oss << "server_context::load_model failed (model="
            << std::filesystem::path(impl->params.model.path).filename().string()
            << ", budget=" << impl->memory_budget_mb << "MB"
            << ", cache=" << impl->cache_slots
            << ", vision=" << init_vis;
        if (std::strcmp(init_vis, final_vis) != 0) {
            oss << "->" << final_vis;
        }
        oss << ", dspark=" << (initial_dspark ? 1 : 0);
        if (initial_dspark != impl->dspark) {
            oss << "->" << (impl->dspark ? 1 : 0);
        }
        oss << ", attempts=" << attempts
            << ", elapsed=" << (total_ms / 1000) << "." << ((total_ms % 1000) / 100) << "s";
        if (retry_budget_exceeded) {
            oss << ", retry_budget_exceeded=" << skipped_retry_reason;
        }
        oss << ")";
        impl->last_error = oss.str();
        LOGe("MoE runtime: %s", impl->last_error.c_str());
        impl->env_guard.restore();
        return false;
    }
    impl->vision_loaded.store(!impl->params.mmproj.path.empty(), std::memory_order_release);
    if (!impl->vision_loaded.load(std::memory_order_acquire) && !impl->vision_path.empty()) {
        std::error_code ec;
        const bool readable_file =
            std::filesystem::is_regular_file(impl->vision_path, ec) && !ec &&
            std::filesystem::file_size(impl->vision_path, ec) > 0 && !ec &&
            std::ifstream(impl->vision_path, std::ios::binary).good();
        if (readable_file) {
            server_deferred_mmproj_config deferred{};
            deferred.path             = impl->vision_path;
            deferred.use_gpu          = impl->vision_htp.load(std::memory_order_acquire);
            deferred.warmup           = true;
            deferred.allow_image      = true;
            deferred.allow_audio      = false;
            deferred.image_min_tokens = impl->params.image_min_tokens;
            deferred.image_max_tokens = impl->params.image_max_tokens;
            deferred.retry_timeout_ms = kStartRetryBudgetMs;
            deferred.before_load = [impl_ptr = impl.get()](llama_context * ctx, bool is_cpu_fallback) {
                if (!ctx || (!impl_ptr->elastic_active && !impl_ptr->kv_paged_active && !impl_ptr->chunk_paging_active)) {
                    return;
                }
                int64_t mm_bytes = impl_ptr->memory_probe.mmproj_bytes;
                if (mm_bytes <= 0 && !impl_ptr->vision_path.empty()) {
                    std::error_code sz_ec;
                    const auto sz = std::filesystem::file_size(impl_ptr->vision_path, sz_ec);
                    if (!sz_ec && sz > 0) {
                        mm_bytes = (int64_t) sz;
                    }
                }
                const int32_t mm_mb = static_cast<int32_t>(std::clamp<int64_t>(
                    (mm_bytes + (1024 * 1024 - 1)) / (1024 * 1024), 256, 2048));
                // Reserve headroom for mmproj weights + capped clip warmup compute buffers (~130 MiB)
                // + shared-pf-pool low-memory floor (~944 MiB) + photo picker RAM overhead.
                const int32_t low_mb  = is_cpu_fallback
                    ? std::max<int32_t>(2048, mm_mb * 2 + 1024)
                    : std::max<int32_t>(1856, mm_mb + 1408);
                const int32_t high_mb = low_mb + 512;
                const int32_t need_mb = mm_mb + 512;
                const int64_t delta = llama_moe_pressure_step(ctx, low_mb, high_mb, need_mb, /*cooldown_ms=*/0);
                if (delta > 0) {
                    LOGi("MoE runtime: lazy mmproj pre-load reclaimed %.1f MiB (cpu_fallback=%d)",
                         delta / (1024.0 * 1024.0), is_cpu_fallback ? 1 : 0);
                }
            };
            deferred.on_loaded = [impl_ptr = impl.get()](bool actual_use_gpu) {
                impl_ptr->vision_htp.store(actual_use_gpu, std::memory_order_release);
                impl_ptr->vision_loaded.store(true, std::memory_order_release);
                impl_ptr->slot_external_seq.fetch_add(1, std::memory_order_acq_rel);
                LOGi("MoE runtime: lazy mmproj ready on demand (vision=%s)",
                     actual_use_gpu ? "HTP" : "CPU");
            };
            impl->server->set_deferred_mmproj(std::move(deferred));
            LOGi("MoE runtime: registered deferred mmproj for Local API (%s)", impl->vision_path.c_str());
        } else {
            LOGw("MoE runtime: deferred mmproj path unreadable, keeping text-only capabilities: %s",
                 impl->vision_path.c_str());
        }
    }
    llama_context * loaded_ctx = impl->server->get_llama_context();
    auto & pressure = mobiinfer::pressure_controller();
    pressure.apply_kv_offload_dir(loaded_ctx);
    if (impl->kv_streaming_upfront && loaded_ctx) {
        const size_t saved = llama_context_kv_flash_offload(loaded_ctx, /*idle_full_evict=*/false);
        const llama_pressure_stats ps = llama_context_get_pressure_stats(loaded_ctx);
        LOGi("MoE runtime: upfront streaming KV offload for ctx=%d: mode=%d saved=%.2f MiB (%zu bytes)",
             impl->params.n_ctx, (int) ps.kv_offload_mode,
             saved / (1024.0 * 1024.0), saved);
    }
    // Register the worker-thread pressure hook when elastic resize or paged KV
    // is active; default-off (4K non-elastic) has strictly zero callback overhead.
    pressure.set_elastic(impl->elastic_active);
    pressure.set_kv_paged(impl->kv_paged_active);
    pressure.set_kv_streaming_pinned(impl->kv_streaming_upfront);
    impl->server->set_moe_pressure_owner_cb(
            (impl->elastic_active || impl->kv_paged_active) ? &mobiinfer_pressure_owner_cb : nullptr);
    {
        const auto window = moeWindowStats();
        const int64_t ready_ms = elapsed_ms_since(start_tp);
        LOGi("MoE runtime: expert window: ready=%d dynamic_env=%d width=%d window_mib=%.1f "
             "full_mib=%.1f pool_mib=%.1f generation=%llu load_ready_ms=%lld",
             window.has_context ? 1 : 0, window.dynamic_window_env ? 1 : 0, window.width,
             window.window_bytes / 1024.0 / 1024.0, window.full_bytes / 1024.0 / 1024.0,
             window.pool_bytes / 1024.0 / 1024.0, (unsigned long long) window.generation,
             (long long) ready_ms);
    }
    {
        mobiinfer::AndroidEffectiveConfigSummary summary{};
        summary.runtime_mode  = "moe";
        summary.backend       = "hexagon";
        summary.budget_mb     = impl->memory_budget_mb;
        summary.context_size  = impl->params.n_ctx;
        summary.kv_type_k     = ggml_type_name(impl->params.cache_type_k);
        summary.kv_type_v     = ggml_type_name(impl->params.cache_type_v);
        summary.kv_paged      = impl->kv_paged_active;
        summary.kv_page_size  = impl->params.kv_page_size;
        summary.kv_init_pages = impl->params.kv_paged_init_pages;
        summary.kv_streaming  = impl->kv_streaming_upfront;
        summary.thinking      = impl->thinking.load(std::memory_order_acquire);
        summary.elastic       = impl->elastic_active;
        summary.chunk_paging  = impl->chunk_paging_active;
        summary.cache_slots   = impl->cache_slots;
        summary.prefetch      = impl->prefetch;
        summary.ubatch        = impl->params.n_ubatch;
        summary.draft_n_max   = impl->dspark ? impl->params.speculative.draft.n_max : 0;
        summary.guarded_envs  = impl->env_guard.size();
        LOGi("%s", mobiinfer::format_android_effective_config(summary).c_str());
    }
    impl->worker = std::thread([this] {
#ifdef __ANDROID__
        pthread_setname_np(pthread_self(), "mobiinfer-infer");
        if (pin_non_prime_enabled()) {
            const auto & topo = get_non_prime_topology();
            if (topo.non_prime_count >= 4) {
                cpu_set_t allowed;
                CPU_ZERO(&allowed);
                if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
                    cpu_set_t effective;
                    CPU_ZERO(&effective);
                    CPU_AND(&effective, &topo.set, &allowed);
                    const int eff_count = CPU_COUNT(&effective);
                    if (eff_count >= 4) {
                        const int rc = sched_setaffinity(0, sizeof(effective), &effective);
                        LOGi("MoE runtime: inference worker pinned to %d non-prime CPUs (rc=%d)",
                             eff_count, rc);
                    }
                }
            }
        }
#endif
        try {
            impl->server->start_loop();
        } catch (const std::exception & e) {
            impl->fail_worker(e.what());
        } catch (...) {
            impl->fail_worker("Unknown native error");
        }
    });
    impl->kvsnap_fresh_conversation = impl->messages.empty();
    impl->kvsnap_preloaded_key.clear();
    impl->kvsnap_preloaded_prefix.clear();
    {
        std::string rp_path;
        float rp_scale = 0.0f;
        {
            std::lock_guard<std::mutex> lock(impl->residual_proj_mtx);
            rp_path = impl->residual_proj_path;
            rp_scale = impl->residual_proj_scale;
        }
        if (rp_scale > 0.0f && !rp_path.empty()) {
            if (!impl->run_set_residual_proj_sync(rp_path, rp_scale)) {
                LOGw("MoE runtime: persisted residual projection failed on start; continuing with base model");
            }
        }
    }
    if (!impl->vision_loaded) {
        impl->init_kvsnap_store();
    }
    impl->start_boot_pacer_if_needed();
    return true;
}

std::string MoeRuntime::lastError() const { return impl->last_error; }

int MoeRuntime::startLocalApi(int port, const std::string & api_key) {
    return rebindLocalApi(kLocalApiLoopbackHost, port, api_key);
}

int MoeRuntime::startLocalApi(int port, const std::string & api_key, const std::string & bind_host) {
    return rebindLocalApi(bind_host, port, api_key);
}

int MoeRuntime::rebindLocalApi(const std::string & bind_host, int port, const std::string & api_key) {
    std::lock_guard<std::mutex> lock(impl->api_mutex);
    impl->check_worker();
    if (!impl->server || !impl->worker.joinable()) return 0;
    if (!isValidLocalApiBindHost(bind_host)) {
        LOGw("MoE runtime: rejecting unsupported local API bind host '%s'", bind_host.c_str());
        return -3;
    }
    const bool ephemeral_loopback = (port == 0 && bind_host == kLocalApiLoopbackHost);
    if (!ephemeral_loopback && (port < kLocalApiMinPort || port > kLocalApiMaxPort)) {
        LOGw("MoE runtime: rejecting invalid local API port %d (allowed %d..%d)",
             port, kLocalApiMinPort, kLocalApiMaxPort);
        return -2;
    }
    if (impl->api_http) {
        if ((ephemeral_loopback || impl->api_http->port == port) &&
            impl->api_bind_host == bind_host &&
            impl->api_key_active == api_key) {
            return impl->api_http->port;
        }
        // Zero-reload listener swap: stop ONLY the HTTP server socket while
        // keeping impl->server, MoE weights, KV cache, and api_routes intact.
        // In-flight HTTP streams are cancelled and active sockets shut down
        // before joining so llamaDispatcher never stalls on long timeouts.
        impl->stop_api_http_locked(/*reset_routes=*/false);
    }

    const bool loopback_only = (bind_host == kLocalApiLoopbackHost);
    const std::string internal_token = impl->api_internal_token;
    common_params http_params;
    http_params.hostname = bind_host;
    http_params.port = port;
    http_params.ui = false;
    http_params.n_threads_http = loopback_only ? 2 : 4;
    if (impl->params.n_ctx > kUltraLongStreamingCtxThreshold) {
        // Long prompts up to 1M tokens (~4-6 MB JSON payload + multi-minute prefill)
        // need generous read/write timeouts on loopback HTTP.
        http_params.timeout_read = 120;
        http_params.timeout_write = 600;
    } else if (impl->params.n_ctx > kMaxHybridLongContextSize) {
        http_params.timeout_read = 60;
        http_params.timeout_write = 300;
    } else {
        // Interactive 4K-32K prompts (including PDF pastes and multi-MB base64
        // images) need headroom under Android GC/CPU load; keep_alive_max_count=1
        // keeps teardown immediate on stop/rebind.
        http_params.timeout_read = 30;
        http_params.timeout_write = 60;
    }
    // Do NOT populate http_params.api_keys here: server_http_context's
    // pre-route middleware rejects invalid keys with 401 before route handlers
    // execute, bypassing our constant-time, remote_addr-verified
    // classify_http_request_auth() checks and hiding external 401 failures from
    // api_telemetry. Every non-/health route registered below (/v1/models,
    // /v1/status, /v1/chat/completions) enforces auth via wrap_handler /
    // wrap_chat_handler and records external 401 rejections accurately.

    const auto meta = impl->server->get_meta();
    const bool template_supports_thinking =
        meta.chat_params.use_jinja &&
        meta.chat_params.tmpls &&
        common_chat_templates_support_enable_thinking(meta.chat_params.tmpls.get());
    const bool server_default_thinking = meta.chat_params.enable_thinking;
    std::string status_model_id = meta.model_name;
    if (status_model_id.empty()) {
        status_model_id = std::filesystem::path(impl->params.model.path).filename().string();
    }

    if (!impl->api_routes || impl->api_routes_owner != impl->server.get()) {
        impl->api_routes = std::make_unique<server_routes>(impl->params, *impl->server);
        impl->api_routes_owner = impl->server.get();
    }
    impl->api_routes->update_meta(*impl->server);
    auto * routes_ptr = impl->api_routes.get();
    auto http = std::make_unique<server_http_context>();
    if (!http->init(http_params, /*loopback_only=*/loopback_only, /*mobile_embedded=*/true)) {
        impl->api_routes.reset();
        impl->api_routes_owner = nullptr;
        return 0;
    }
    auto * http_raw = http.get();

    auto make_unauthorized_res = []() -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        res->status = 401;
        res->data = safe_json_to_str(nlohmann::ordered_json {
            {"error", {
                {"message", "Invalid API Key"},
                {"type", "authentication_error"},
                {"code", 401}
            }}
        });
        return res;
    };

    auto wrap_handler = [this, api_key, internal_token, loopback_only, make_unauthorized_res](
                            const server_http_context::handler_t & handler,
                            const char * method,
                            const char * route_path,
                            bool require_auth = true,
                            bool track_telemetry = false) -> server_http_context::handler_t {
        const std::string method_str = method ? method : "GET";
        const std::string fallback_path = route_path ? route_path : "/";
        return [this, handler, method_str, fallback_path, require_auth, track_telemetry,
                api_key, internal_token, loopback_only,
                make_unauthorized_res](const server_http_req & req) -> server_http_res_ptr {
            const std::string req_path = req.path.empty() ? fallback_path : req.path;
            bool record_external = false;
            if (require_auth) {
                const auto verdict = mobiinfer::classify_http_request_auth(
                    req.headers, req.remote_addr, api_key, internal_token, loopback_only);
                if (!verdict.authorized) {
                    if (track_telemetry) {
                        mobiinfer::LocalApiRequestRecord rec;
                        rec.method = method_str;
                        rec.path = req_path;
                        rec.remote_addr = req.remote_addr;
                        rec.status_code = 401;
                        impl->api_telemetry.record_request(rec);
                    }
                    return make_unauthorized_res();
                }
                record_external = track_telemetry && !verdict.is_internal_app;
            }
            if (impl->failed()) {
                if (record_external) {
                    mobiinfer::LocalApiRequestRecord rec;
                    rec.method = method_str;
                    rec.path = req_path;
                    rec.remote_addr = req.remote_addr;
                    rec.status_code = 503;
                    impl->api_telemetry.record_request(rec);
                }
                auto res = std::make_unique<server_http_res>();
                res->status = 503;
                res->data = safe_json_to_str(nlohmann::ordered_json {
                    {"error", format_error_response("Inference worker stopped; reload the model", ERROR_TYPE_UNAVAILABLE)}
                });
                return res;
            }
            const int64_t start_ms = record_external ? mobiinfer::LocalApiTelemetry::now_steady_ms() : 0;
            struct ExternalSimpleGuard {
                mobiinfer::LocalApiTelemetry * telemetry = nullptr;
                int64_t start_ms = 0;
                std::string method;
                std::string path;
                std::string remote_addr;
                int status_code = 500;
                ~ExternalSimpleGuard() {
                    if (!telemetry) return;
                    mobiinfer::LocalApiRequestRecord rec;
                    rec.method = std::move(method);
                    rec.path = std::move(path);
                    rec.remote_addr = std::move(remote_addr);
                    rec.status_code = status_code;
                    rec.duration_ms = std::max<int64_t>(0, mobiinfer::LocalApiTelemetry::now_steady_ms() - start_ms);
                    telemetry->record_request(rec);
                    telemetry->on_external_request_end();
                }
            };
            ExternalSimpleGuard ext_guard;
            if (record_external) {
                impl->api_telemetry.on_external_request_begin();
                ext_guard.telemetry = &impl->api_telemetry;
                ext_guard.start_ms = start_ms;
                ext_guard.method = method_str;
                ext_guard.path = req_path;
                ext_guard.remote_addr = req.remote_addr;
            }
            auto finish = [&](server_http_res_ptr res) -> server_http_res_ptr {
                if (record_external) {
                    ext_guard.status_code = res ? res->status : 500;
                }
                return res;
            };
            try {
                return finish(handler(req));
            } catch (const nlohmann::json::exception & e) {
                auto res = std::make_unique<server_http_res>();
                res->status = 400;
                res->data = safe_json_to_str(nlohmann::ordered_json {
                    {"error", format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST)}
                });
                return finish(std::move(res));
            } catch (const std::invalid_argument & e) {
                auto res = std::make_unique<server_http_res>();
                res->status = 400;
                res->data = safe_json_to_str(nlohmann::ordered_json {
                    {"error", format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST)}
                });
                return finish(std::move(res));
            } catch (const std::out_of_range & e) {
                auto res = std::make_unique<server_http_res>();
                res->status = 400;
                res->data = safe_json_to_str(nlohmann::ordered_json {
                    {"error", format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST)}
                });
                return finish(std::move(res));
            } catch (const std::exception & e) {
                auto res = std::make_unique<server_http_res>();
                res->status = 500;
                res->data = safe_json_to_str(nlohmann::ordered_json {
                    {"error", format_error_response(e.what(), ERROR_TYPE_SERVER)}
                });
                return finish(std::move(res));
            } catch (...) {
                auto res = std::make_unique<server_http_res>();
                res->status = 500;
                res->data = safe_json_to_str(nlohmann::ordered_json {
                    {"error", format_error_response("Internal server error", ERROR_TYPE_SERVER)}
                });
                return finish(std::move(res));
            }
        };
    };

    auto wrap_chat_handler = [this, wrap_handler, template_supports_thinking,
                              server_default_thinking, api_key, internal_token,
                              loopback_only, make_unauthorized_res](
                                 const server_http_context::handler_t & handler,
                                 const char * route_path) -> server_http_context::handler_t {
        const std::string fallback_path = route_path ? route_path : "/v1/chat/completions";
        auto wrapped = wrap_handler(handler, "POST", fallback_path.c_str(), /*require_auth=*/false, /*track_telemetry=*/false);
        return [this, wrapped, fallback_path, template_supports_thinking, server_default_thinking,
                api_key, internal_token, loopback_only, make_unauthorized_res](
                   const server_http_req & req) -> server_http_res_ptr {
            const std::string req_path = req.path.empty() ? fallback_path : req.path;
            const auto auth = mobiinfer::classify_http_request_auth(
                req.headers, req.remote_addr, api_key, internal_token, loopback_only);
            if (!auth.authorized) {
                mobiinfer::LocalApiRequestRecord rec;
                rec.method = "POST";
                rec.path = req_path;
                rec.remote_addr = req.remote_addr;
                rec.status_code = 401;
                impl->api_telemetry.record_request(rec);
                return make_unauthorized_res();
            }

            // Track active Local API requests (split by internal app vs external
            // client) so /v1/status reports accurate slot ownership and boot_pacer
            // stays quiet during inference, while bumping slot_external_seq so
            // any preloaded UI `.kvsnap` in slot 0 is never assumed still intact.
            std::atomic<int> * source_counter = auth.is_internal_app
                ? &impl->api_active_app_requests
                : &impl->api_active_external_requests;
            impl->api_active_requests.fetch_add(1, std::memory_order_acq_rel);
            source_counter->fetch_add(1, std::memory_order_acq_rel);
            impl->slot_external_seq.fetch_add(1, std::memory_order_acq_rel);
            struct ApiSlotGuard {
                std::atomic<int> * active;
                std::atomic<int> * source;
                std::atomic<uint64_t> * seq;
                ApiSlotGuard(std::atomic<int> * a, std::atomic<int> * src, std::atomic<uint64_t> * s)
                    : active(a), source(src), seq(s) {}
                ApiSlotGuard(const ApiSlotGuard &) = delete;
                ApiSlotGuard & operator=(const ApiSlotGuard &) = delete;
                ~ApiSlotGuard() {
                    seq->fetch_add(1, std::memory_order_acq_rel);
                    source->fetch_sub(1, std::memory_order_acq_rel);
                    active->fetch_sub(1, std::memory_order_acq_rel);
                }
            };
            auto api_guard = std::make_shared<ApiSlotGuard>(
                &impl->api_active_requests, source_counter, &impl->slot_external_seq);

            struct ExternalChatTelemetryGuard {
                mobiinfer::LocalApiTelemetry * telemetry = nullptr;
                int64_t start_ms = 0;
                std::string path;
                std::string remote_addr;
                int status_code = 500;
                mobiinfer::LocalApiTimings timings{};
                ExternalChatTelemetryGuard(mobiinfer::LocalApiTelemetry * t, std::string p, std::string ip)
                    : telemetry(t),
                      start_ms(mobiinfer::LocalApiTelemetry::now_steady_ms()),
                      path(std::move(p)),
                      remote_addr(std::move(ip)) {
                    if (telemetry) {
                        telemetry->on_external_request_begin();
                    }
                }
                ~ExternalChatTelemetryGuard() {
                    if (!telemetry) return;
                    mobiinfer::LocalApiRequestRecord rec;
                    rec.method = "POST";
                    rec.path = std::move(path);
                    rec.remote_addr = std::move(remote_addr);
                    rec.status_code = status_code;
                    rec.duration_ms = std::max<int64_t>(0, mobiinfer::LocalApiTelemetry::now_steady_ms() - start_ms);
                    if (timings.present) {
                        rec.prompt_tokens = timings.prompt_tokens;
                        rec.gen_tokens = timings.gen_tokens;
                        rec.prefill_tps = timings.prefill_tps;
                        rec.decode_tps = timings.decode_tps;
                    }
                    telemetry->record_request(rec);
                    telemetry->on_external_request_end();
                }
            };
            std::shared_ptr<ExternalChatTelemetryGuard> ext_telemetry;
            if (!auth.is_internal_app) {
                ext_telemetry = std::make_shared<ExternalChatTelemetryGuard>(
                    &impl->api_telemetry, req_path, req.remote_addr);
            }

            // Rewrite opt-in `"mobi_progress": true` -> `"return_progress": true`
            // and reflect live Deep Thinking UI toggles without mutating
            // server_context's shared chat_params concurrently. Standard OpenAI
            // requests without `"mobi_progress"` and matching default thinking
            // bypass JSON parsing completely.
            std::shared_ptr<server_http_req> patched;
            const bool want_thinking =
                template_supports_thinking && impl->thinking.load(std::memory_order_acquire);
            std::string patched_body;
            bool mobi_progress = false;
            if (mobiinfer::patch_chat_completions_body(
                    req.body,
                    want_thinking != server_default_thinking,
                    want_thinking,
                    patched_body,
                    mobi_progress)) {
                patched = std::make_shared<server_http_req>(req);
                patched->body = std::move(patched_body);
            }
            auto res = patched ? wrapped(*patched) : wrapped(req);
            if (ext_telemetry) {
                ext_telemetry->status_code = res ? res->status : 500;
                if (res && !res->is_stream()) {
                    mobiinfer::extract_timings_from_json_payload(res->data, ext_telemetry->timings);
                }
            }
            if (res && res->is_stream()) {
                auto inner_next = std::move(res->next);
                res->next = [inner_next = std::move(inner_next),
                             patched = std::move(patched),
                             api_guard = std::move(api_guard),
                             ext_telemetry = std::move(ext_telemetry)](std::string & output) mutable -> bool {
                    const bool has_more = inner_next(output);
                    if (ext_telemetry && !output.empty() &&
                        output.find("\"timings\"") != std::string::npos) {
                        mobiinfer::extract_timings_from_json_payload(output, ext_telemetry->timings);
                    }
                    return has_more;
                };
            }
            return res;
        };
    };

    auto status_handler = [this, bind_host, http_raw, loopback_only, status_model_id](
                              const server_http_req &) -> server_http_res_ptr {
        mobiinfer::LocalApiStatusSnapshot snap;
        snap.ready = !impl->failed() && impl->server != nullptr && impl->worker.joinable();
        snap.app_request_active = impl->request_active.load(std::memory_order_acquire);
        snap.http_app_active = impl->api_active_app_requests.load(std::memory_order_acquire);
        snap.http_external_active = impl->api_active_external_requests.load(std::memory_order_acquire);
        snap.bound_host = bind_host;
        const int active_port = impl->api_port.load(std::memory_order_acquire);
        snap.bound_port = active_port > 0 ? active_port : http_raw->port;
        snap.lan_enabled = !loopback_only;
        snap.thinking = impl->thinking.load(std::memory_order_acquire);
        snap.model_id = status_model_id;
        const MoeWindowStats ws = moeWindowStats();
        snap.moe_slots_cur = ws.moe_slots_cur;
        snap.moe_slots_max = ws.moe_slots_max;
        snap.moe_window_width = ws.width;
        snap.pressure_tier = ws.pressure_tier;
        const auto tel = impl->api_telemetry.read_summary_atomics();
        snap.total_external_requests = tel.total_requests;
        snap.total_external_errors = tel.total_errors;
        snap.last_status_code = tel.last_status_code;
        snap.last_decode_tps = tel.last_decode_tps;
        snap.uptime_sec = tel.uptime_sec;

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = mobiinfer::build_local_api_status_json(snap);
        return res;
    };

    auto prewarm_vision_handler = [this, internal_token, loopback_only,
                                   make_unauthorized_res](const server_http_req & req) -> server_http_res_ptr {
        // Strictly require direct constant-time internal_token + loopback peer/host
        // (never falls back to X-MobiInfer-Client header or empty user API key).
        if (!mobiinfer::is_authorized_internal_token_request(
                req.headers, req.remote_addr, internal_token, loopback_only)) {
            return make_unauthorized_res();
        }
        if (impl->failed() || !impl->server || !impl->worker.joinable()) {
            auto res = std::make_unique<server_http_res>();
            res->status = 503;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "unavailable"},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }
        if (impl->vision_loaded.load(std::memory_order_acquire) || impl->server->is_mmproj_loaded()) {
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "already_loaded"},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }
        if (!impl->server->has_deferred_mmproj()) {
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "skipped"},
                {"reason", "no_deferred_mmproj"},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }
        if (impl->request_active.load(std::memory_order_acquire) ||
            impl->api_active_app_requests.load(std::memory_order_acquire) > 0 ||
            impl->api_active_external_requests.load(std::memory_order_acquire) > 0) {
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "skipped"},
                {"reason", "busy"},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }
        static constexpr int64_t kVisionPrewarmMinAvailMb = 1024;
        const int64_t avail_mb = mobiinfer::read_proc_mem_available_mb();
        if (avail_mb >= 0 && avail_mb < kVisionPrewarmMinAvailMb) {
            LOGi("MoE runtime: skipping async mmproj prewarm (MemAvailable=%lld MiB < %lld MiB)",
                 (long long) avail_mb, (long long) kVisionPrewarmMinAvailMb);
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "skipped"},
                {"reason", "low_ram"},
                {"avail_mb", avail_mb},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }
        bool expected = false;
        if (!impl->mmproj_prewarm_in_flight.compare_exchange_strong(
                expected, true, std::memory_order_acq_rel)) {
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "in_flight"},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }
        struct PrewarmFlightGuard {
            std::atomic<bool> * flag = nullptr;
            ~PrewarmFlightGuard() {
                if (flag) {
                    flag->store(false, std::memory_order_release);
                }
            }
        } flight_guard{&impl->mmproj_prewarm_in_flight};

        if (impl->vision_loaded.load(std::memory_order_acquire) || impl->server->is_mmproj_loaded()) {
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "already_loaded"},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }

        const int64_t t0_ms = mobiinfer::LocalApiTelemetry::now_steady_ms();
        std::string err_msg;
        bool ok = false;
        {
            auto rd = impl->server->get_response_reader();
            server_task task(SERVER_TASK_TYPE_ENSURE_MMPROJ);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
            auto task_res = rd.next([this, &req]() {
                return impl->is_cancelled_or_failed() || (req.should_stop && req.should_stop());
            });
            if (!task_res) {
                err_msg = "cancelled";
            } else if (task_res->is_error()) {
                if (auto * err = dynamic_cast<server_task_result_error *>(task_res.get())) {
                    err_msg = err->err_msg;
                } else {
                    err_msg = "mmproj_load_error";
                }
            } else if (auto * mm_res = dynamic_cast<server_task_result_ensure_mmproj *>(task_res.get())) {
                ok = mm_res->ok;
                if (!ok) {
                    err_msg = mm_res->error.empty() ? "mmproj_load_failed" : mm_res->error;
                }
            } else {
                err_msg = "unexpected_result";
            }
        }
        const int64_t elapsed_ms = std::max<int64_t>(0, mobiinfer::LocalApiTelemetry::now_steady_ms() - t0_ms);
        const bool vision_htp_now = impl->vision_htp.load(std::memory_order_acquire);
        LOGi("MoE runtime: async mmproj prewarm finished in %lld ms (ok=%d, vision=%s, err=%s)",
             (long long) elapsed_ms,
             ok ? 1 : 0,
             vision_htp_now ? "HTP" : "CPU",
             err_msg.empty() ? "none" : err_msg.c_str());

        auto res = std::make_unique<server_http_res>();
        if (ok) {
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "loaded"},
                {"prewarmed", true},
                {"elapsed_ms", elapsed_ms},
                {"vision_htp", vision_htp_now}
            });
        } else {
            res->status = 503;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "failed"},
                {"reason", err_msg.empty() ? "mmproj_load_failed" : err_msg},
                {"prewarmed", false},
                {"elapsed_ms", elapsed_ms}
            });
        }
        return res;
    };

    http->get("/health", wrap_handler(routes_ptr->get_health, "GET", "/health", /*require_auth=*/false, /*track_telemetry=*/false));
    http->get("/v1/models", wrap_handler(routes_ptr->get_models, "GET", "/v1/models", /*require_auth=*/true, /*track_telemetry=*/true));
    http->get("/v1/status", wrap_handler(status_handler, "GET", "/v1/status", /*require_auth=*/true, /*track_telemetry=*/false));
    http->post("/v1/internal/vision/prewarm", prewarm_vision_handler);
    http->post("/v1/chat/completions", wrap_chat_handler(routes_ptr->post_chat_completions, "/v1/chat/completions"));
    http->is_ready.store(true);
    if (!http->start()) {
        impl->api_routes.reset();
        impl->api_routes_owner = nullptr;
        return 0;
    }

    const int bound_port = http->port;
    const bool is_silent_internal_loopback =
        loopback_only && !internal_token.empty() && mobiinfer::constant_time_equals(api_key, internal_token);
    if (is_silent_internal_loopback) {
        impl->api_telemetry.mark_stopped();
    } else {
        impl->api_telemetry.mark_started();
    }
    impl->api_http = std::move(http);
    impl->api_bind_host = bind_host;
    impl->api_key_active = api_key;
    impl->api_model_id = status_model_id;
    impl->api_port.store(bound_port, std::memory_order_release);
    LOGi("MoE runtime: local OpenAI API listening on http://%s:%d/v1 (lan=%d, auth=%d, thinking=%d)",
         bind_host.c_str(),
         bound_port,
         loopback_only ? 0 : 1,
         api_key.empty() ? 0 : 1,
         (template_supports_thinking && impl->thinking.load(std::memory_order_acquire)) ? 1 : 0);
    return bound_port;
}

int MoeRuntime::localApiPort() const {
    return impl->api_port.load(std::memory_order_acquire);
}

std::string MoeRuntime::localApiBindHost() const {
    std::lock_guard<std::mutex> lock(impl->api_mutex);
    return impl->api_http ? impl->api_bind_host : std::string();
}

std::string MoeRuntime::localApiInternalToken() const {
    return impl->api_internal_token;
}

std::string MoeRuntime::localApiTelemetryJson(int64_t mem_available_mb) const {
    mobiinfer::LocalApiTelemetryContext ctx;
    ctx.mem_available_mb = mem_available_mb;
    ctx.app_request_active = impl->request_active.load(std::memory_order_acquire);
    ctx.http_app_active = impl->api_active_app_requests.load(std::memory_order_acquire);
    ctx.http_external_active = impl->api_active_external_requests.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lock(impl->api_mutex);
        const bool listener_live = impl->api_http != nullptr;
        ctx.ready = listener_live && !impl->failed() && impl->server != nullptr && impl->worker.joinable();
        if (listener_live) {
            const int active_port = impl->api_port.load(std::memory_order_acquire);
            const std::string host = impl->api_bind_host.empty()
                ? std::string(kLocalApiLoopbackHost)
                : impl->api_bind_host;
            ctx.lan_enabled = (host == kLocalApiLanHost);
            if (active_port > 0) {
                ctx.endpoint = "http://" + host + ":" + std::to_string(active_port) + "/v1";
            }
            ctx.model_id = impl->api_model_id;
            const MoeWindowStats ws = moeWindowStats();
            ctx.moe_slots_cur = ws.moe_slots_cur;
            ctx.moe_slots_max = ws.moe_slots_max;
        }
    }
    return impl->api_telemetry.to_json(ctx);
}

void MoeRuntime::resetLocalApiTelemetry() {
    impl->api_telemetry.reset();
}

void MoeRuntime::stopLocalApi() {
    std::lock_guard<std::mutex> lock(impl->api_mutex);
    impl->api_telemetry.mark_stopped();
    if (!impl->api_http) {
        impl->stop_api_http_locked(/*reset_routes=*/true);
        return;
    }
    LOGi("MoE runtime: stopping local OpenAI API on %s:%d",
         impl->api_bind_host.c_str(), impl->api_http->port);
    impl->stop_api_http_locked(/*reset_routes=*/true);
}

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

    if (impl->server && impl->worker.joinable()) {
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

    if (impl->server && impl->worker.joinable()) {
        bool applied_live = false;
        const bool ok = impl->run_set_image_token_limits_sync(eff_min, eff_max, &applied_live);
        LOGi("MoE runtime: image token limits updated on worker (%d..%d, ok=%d, live_mctx=%d)",
             eff_min, eff_max, ok ? 1 : 0, applied_live ? 1 : 0);
        return ok;
    }

    LOGi("MoE runtime: image token limits stored for next start (%d..%d)", eff_min, eff_max);
    return true;
}

void MoeRuntime::setSystemPrompt(const std::string & text) {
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
        !impl->reader && impl->server && impl->worker.joinable() && !impl->failed()) {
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
    impl->files.emplace_back(data, data + size);
    impl->pending_media += get_media_marker();
}

void MoeRuntime::submit(const std::string & text, int n_predict) {
    impl->check_worker();
    if (impl->reader) throw std::runtime_error("A completion is already active");
    if (!impl->files.empty() && !impl->vision_loaded) {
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
    impl->pending_media.clear();
    impl->last_performance_stats = {0.0, 0.0, 0.0, 0.0, 0.0};
    impl->context_truncated = false;
    impl->reasoning_started = false;
    impl->reasoning_closed = false;
    impl->messages.push_back(std::move(msg));
    impl->cancel_requested.store(false, std::memory_order_release);
    const bool enable_thinking = impl->thinking.load(std::memory_order_acquire);
    const auto meta = impl->server->get_meta();
    common_chat_templates_inputs inputs;
    inputs.messages = impl->messages;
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
    if (impl->kvsnap_fresh_conversation) {
        const bool eligible =
            impl->is_sysprompt_kvsnap_enabled() && impl->kvsnap_store &&
            !impl->vision_loaded && impl->files.empty() &&
            impl->messages.size() == 2 &&
            impl->messages[0].role == "system" &&
            !impl->messages[0].content.empty();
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
                            LOGi("MoE runtime: kvsnap HIT (on-submit) key=%.12s tokens=%zu bytes=%zu load_ms=%.1f",
                                 key.c_str(), n_toks, n_bytes, load_ms);
                        } else if (!impl->is_cancelled_or_failed()) {
                            LOGw("MoE runtime: kvsnap restore failed for key=%.12s; invalidating and falling back",
                                 key.c_str());
                            impl->kvsnap_store->invalidate(key);
                        }
                    }
                    if (!restored && !impl->is_cancelled_or_failed() &&
                        impl->run_sysprompt_prefill_and_save_sync(sys_prefix, key)) {
                        impl->cache_prompt = true;
                    }
                }
            } else if (!impl->kvsnap_preloaded_key.empty()) {
                // Template rewrote the system prefix dynamically; do not reuse preloaded slot.
                impl->cache_prompt = false;
            }
        } else if (!impl->kvsnap_preloaded_key.empty()) {
            impl->cache_prompt = false;
        }
        impl->kvsnap_fresh_conversation = false;
        impl->kvsnap_preloaded_key.clear();
        impl->kvsnap_preloaded_prefix.clear();
    }

    if (impl->is_cancelled_or_failed()) {
        return;
    }

    impl->reader = std::make_unique<server_response_reader>(impl->server->get_response_reader());
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = impl->reader->get_new_id();
    task.cli = true;
    task.cli_prompt = formatted.prompt;
    task.cli_files = impl->files;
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
    impl->reader->post_task(std::move(task));
    active_guard.flag = nullptr; // Ownership transferred to active request until finish().
}

std::string MoeRuntime::next(bool & done, const PrefillProgressCallback & on_progress) {
    done = false;
    if (!impl->reader) { done = true; return {}; }
    impl->check_worker();
    while (auto result = impl->reader->next([this] { return impl->failed(); })) {
        if (result->is_error()) {
            const auto error = result->to_json().dump();
            impl->finish();
            throw std::runtime_error(error);
        }
        if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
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
                        chunk += kThinkOpen + "\n";
                        impl->reasoning_started = true;
                    }
                    impl->reasoning += diff.reasoning_content_delta;
                    chunk += diff.reasoning_content_delta;
                }
                if (!diff.content_delta.empty()) {
                    if (impl->reasoning_started && !impl->reasoning_closed) {
                        chunk += "\n" + kThinkClose + "\n";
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
        if (auto * final = dynamic_cast<server_task_result_cmpl_final *>(result.get())) {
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
            json record = {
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
    if (impl->server) {
        impl->server->wakeup();
    }
    impl->finish();
}

void MoeRuntime::reset() {
    cancel();
    impl->messages.clear();
    impl->files.clear();
    impl->pending_media.clear();
    // SLOT_ERASE rejects multimodal contexts. The next completion instead starts
    // with n_past=0, which clears both target and draft state on the server thread.
    impl->cache_prompt = false;
    impl->kvsnap_fresh_conversation = true;
    impl->kvsnap_preloaded_key.clear();
    impl->kvsnap_preloaded_prefix.clear();
}

void MoeRuntime::restore(const std::vector<RestoreTurn> & turns) {
    cancel();
    impl->messages.clear();
    impl->files.clear();
    impl->pending_media.clear();
    impl->response.clear();
    for (const auto & turn : turns) {
        common_chat_msg msg;
        msg.role = turn.role;
        std::string content = turn.text;
        if (turn.role == "assistant") {
            std::string reasoning;
            std::string answer;
            if (split_thinking_content(content, reasoning, answer)) {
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
}

std::array<double, 5> MoeRuntime::performanceStats() const {
    return impl->last_performance_stats;
}

bool MoeRuntime::contextTruncated() const {
    return impl->context_truncated;
}

MoePressureOutcome MoeRuntime::pressureStep(int32_t low_mb, int32_t high_mb,
                                                  int32_t need_mb, int32_t cooldown_ms,
                                                  int64_t requested_at_ms) {
    MoePressureOutcome out;
    // Default-off fast path: strictly zero wakeup, zero llama_synchronize,
    // zero /proc/meminfo read when neither elastic mode nor paged KV is active.
    if ((!impl->elastic_active && !impl->kv_paged_active) || !impl->server) {
        return out;
    }
    // A completion is in flight: the worker hook will consume pending pressure
    // at the next update_slots() boundary without blocking llamaDispatcher.
    if (impl->reader) {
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
    if (pressure.wait_sync(seq, /*timeout_ms=*/1500, &delta, &stats)) {
        out.executed = true;
        out.delta_bytes = delta;
        out.stats = stats;
    } else {
        // Worker did not reach update_slots() within 1500 ms (e.g. still
        // finishing a cancelled decode); report busy so Kotlin re-queues.
        out.busy = true;
    }
    return out;
}

MoeWindowStats MoeRuntime::moeWindowStats() const {
    MoeWindowStats stats{};
    if (impl->server) {
        if (llama_context * ctx = impl->server->get_llama_context()) {
            stats = mobiinfer::populate_moe_window_stats(ctx, llama_context_get_pressure_stats(ctx));
        } else {
            stats = mobiinfer::populate_moe_window_stats(nullptr, {});
        }
    } else {
        stats = mobiinfer::populate_moe_window_stats(nullptr, {});
    }
    if (stats.context_size <= 0 && impl->params.n_ctx > 0) {
        stats.context_size = impl->params.n_ctx;
    }
    return stats;
}

std::string MoeRuntime::moeWindowStatsJson() const {
    return mobiinfer::moe_window_stats_to_json(moeWindowStats()).dump();
}
