#include "arg.h"
#include "common.h"
#include "gguf.h"
#include "llama-thread-affinity.h"
#include "log.h"
#include "server-android-config.h"
#include "server-context.h"
#include "server-http.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <string>
#include <thread>

#if defined(__ANDROID__)
#include <pthread.h>
#endif

namespace {

constexpr int streaming_kv_ctx_threshold = server_android::k_streaming_kv_ctx_threshold;
constexpr uint32_t streaming_kv_page_size = server_android::k_streaming_kv_page_size;
constexpr uint32_t streaming_kv_init_pages = server_android::k_streaming_kv_init_pages;
std::atomic<bool> stop_requested{false};
static_assert(std::atomic<bool>::is_always_lock_free);

struct log_flush_guard {
    ~log_flush_guard() {
        common_log_flush(common_log_main());
    }
};

void request_stop(int) {
    stop_requested.store(true, std::memory_order_relaxed);
}

void set_env_default(const char * name, const char * value) {
    if (std::getenv(name) == nullptr) {
        setenv(name, value, 0);
    }
}

bool has_spec_type(const common_params & params, common_speculative_type target) {
    return std::find(params.speculative.types.begin(),
                     params.speculative.types.end(),
                     target) != params.speculative.types.end();
}

bool is_gsq_rco_q3k_model(const std::string & model_path) {
    std::string lower = model_path;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return (char) std::tolower(c);
    });
    return lower.find("qwen4-35b-a3b-gsq-rco-q3k") != std::string::npos;
}

bool is_hexagon_v81() {
    // ci-allow-env: read before backend config convergence
    const char * raw = std::getenv("GGML_HEXAGON_ARCH");
    if (raw == nullptr || *raw == '\0') {
        return false;
    }
    if (raw[0] == 'v' || raw[0] == 'V') {
        ++raw;
    }
    char * end = nullptr;
    errno = 0;
    const long arch = std::strtol(raw, &end, 10);
    return errno == 0 && end != raw && *end == '\0' && arch == 81;
}

void apply_android_runtime_defaults(const common_params & params) {
    // Match the Android App's non-spinning OpenMP and Hexagon polling defaults
    // before backend registration caches them. Explicit user env vars always win.
    set_env_default("KMP_BLOCKTIME", "0");
    if (const char * kmp = std::getenv("KMP_BLOCKTIME"); kmp && std::strcmp(kmp, "0") == 0) {
        set_env_default("OMP_WAIT_POLICY", "PASSIVE");
    }
    set_env_default("GGML_HEXAGON_OPPOLL", "1");
    if (params.n_ctx > streaming_kv_ctx_threshold) {
        // Above 128K (up to 1M), a single Q8_0 streaming KV staging layer reaches
        // ~1,088 MiB; ensure static mbuf >= 1536M and dyn mbuf >= 512M by default.
        set_env_default("GGML_HEXAGON_MBUF", "512M,1536M,4G");
    }

    if (!params.moe_experts.empty()) {
        set_env_default("LLAMA_MOE_PREWARM_PIN", "0");
        set_env_default("LLAMA_MOE_PREFETCH_MAX_ROWS", "8");
        set_env_default("LLAMA_MOE_PREFILL_SORT_READS", "1");
    }

    if (has_spec_type(params, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)) {
        const int n_max = params.speculative.draft.n_max > 0 ? params.speculative.draft.n_max : 5;
        const std::string rs_str = std::to_string(n_max);
        set_env_default("LLAMA_QWEN4_RS", rs_str.c_str());
        set_env_default("LLAMA_Q4_DFLASH_SEL_CPU", "1");
        set_env_default("LLAMA_Q4_DFLASH_SYNC_SCOPE", "7");
        set_env_default("LLAMA_Q4_FUSED_RS_VERIFY", "2");
        set_env_default("LLAMA_Q4_RS_HOST_BUFFER", "1");
        const bool gsq_v81 = is_gsq_rco_q3k_model(params.model.path) && is_hexagon_v81();
        set_env_default("LLAMA_Q4_TARGET_SYNC_SCOPE", gsq_v81 ? "0" : "3");
    } else if (has_spec_type(params, COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE) || params.speculative.has_dft()) {
        bool is_dspine = has_spec_type(params, COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE);
        int  dft_n_max = params.speculative.draft.n_max_explicit && params.speculative.draft.n_max > 0
                             ? params.speculative.draft.n_max
                             : 6;
        if (params.speculative.has_dft()) {
            gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
            gguf_context * dft_gguf = gguf_init_from_file(params.speculative.draft.mparams.path.c_str(), gparams);
            if (dft_gguf != nullptr) {
                const int64_t arch_kid = gguf_find_key(dft_gguf, "general.architecture");
                if (arch_kid >= 0 && gguf_get_kv_type(dft_gguf, arch_kid) == GGUF_TYPE_STRING) {
                    const char * dft_arch = gguf_get_val_str(dft_gguf, arch_kid);
                    if (dft_arch != nullptr && std::strcmp(dft_arch, "dspine") == 0) {
                        is_dspine = true;
                        if (!params.speculative.draft.n_max_explicit) {
                            const int64_t bs_kid = gguf_find_key(dft_gguf, "dspine.block_size");
                            if (bs_kid >= 0 && gguf_get_kv_type(dft_gguf, bs_kid) == GGUF_TYPE_UINT32) {
                                const uint32_t bs = gguf_get_val_u32(dft_gguf, bs_kid);
                                if (bs >= 2) {
                                    dft_n_max = std::min<int>((int) (bs - 1), 6);
                                }
                            }
                        }
                    }
                }
                gguf_free(dft_gguf);
            }
        }
        if (is_dspine) {
            const std::string rs_str = std::to_string(std::max(1, dft_n_max));
            set_env_default("LLAMA_QWEN4_RS", rs_str.c_str());
            set_env_default("LLAMA_Q4_FUSED_RS_VERIFY", "2");
            set_env_default("LLAMA_Q4_RS_HOST_BUFFER", "1");
            set_env_default("LLAMA_Q4_TARGET_SYNC_SCOPE", "3");
        }
        const bool gsq_v81 = is_gsq_rco_q3k_model(params.model.path) && is_hexagon_v81();
        set_env_default("LLAMA_Q4_TARGET_SYNC_SCOPE", gsq_v81 ? "0" : "3");

    }
}

void apply_non_prime_cpumask(common_cpu_params & cp) {
    const int n = llama_intersect_non_prime_cpumask(cp.cpumask, GGML_MAX_N_THREADS, cp.mask_valid, 4);
    if (n > 0) {
        cp.mask_valid = true;
    }
}

} // namespace

int main(int argc, char ** argv) {
    common_params params;
    server_android::init_default_params(params);

    server_android::init_logging(params);
    const log_flush_guard flush_logs_on_exit;

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    const server_android::validation_result check = server_android::validate_and_normalize_params(params);
    if (!check.ok) {
        std::fprintf(stderr, "%s\n", check.error.c_str());
        return 1;
    }
    if (!check.warning.empty()) {
        std::fprintf(stderr, "%s\n", check.warning.c_str());
    }
    if (params.n_ctx > streaming_kv_ctx_threshold) {
        if (params.cache_type_k != GGML_TYPE_Q8_0 || params.cache_type_v != GGML_TYPE_Q8_0) {
            std::fprintf(stderr, "Forcing Q8_0 KV cache for ultra-long context (%d > %d).\n",
                         params.n_ctx, streaming_kv_ctx_threshold);
            params.cache_type_k = GGML_TYPE_Q8_0;
            params.cache_type_v = GGML_TYPE_Q8_0;
        }
        params.kv_paged = true;
        params.kv_paged_explicit = true;
        if (params.kv_page_size == 0) {
            params.kv_page_size = streaming_kv_page_size;
        }
        if (params.kv_paged_init_pages == 0) {
            params.kv_paged_init_pages = streaming_kv_init_pages;
        }
    }
    if (params.n_parallel < 1) {
        params.n_parallel = 1;
    }
    params.ui = false;
    if (params.n_threads_http <= 0) {
        params.n_threads_http = 4;
    }

    apply_android_runtime_defaults(params);

#if defined(__ANDROID__)
    apply_non_prime_cpumask(params.cpuparams);
    apply_non_prime_cpumask(params.cpuparams_batch);
    apply_non_prime_cpumask(params.speculative.draft.cpuparams);
    apply_non_prime_cpumask(params.speculative.draft.cpuparams_batch);
#endif

    llama_backend_init();
    llama_numa_init(params.numa);

    server_context context;
    if (!context.load_model(params)) {
        std::fputs("Model load failed. See preceding runtime logs.\n", stderr);
        return 1;
    }
    if (params.n_ctx > streaming_kv_ctx_threshold) {
        if (llama_context * lctx = context.get_llama_context()) {
            const size_t saved = llama_context_kv_flash_offload(lctx, /*idle_full_evict=*/false);
            const llama_pressure_stats ps = llama_context_get_pressure_stats(lctx);
            std::fprintf(stderr,
                         "Upfront streaming KV offload for ctx=%d: mode=%d saved=%.2f MiB (%zu bytes)\n",
                         params.n_ctx, (int) ps.kv_offload_mode,
                         saved / (1024.0 * 1024.0), saved);
        }
    }

    server_routes routes(params, context);
    routes.update_meta(context);
    server_http_context http;
    if (!http.init(params)) {
        return 1;
    }
    http.get("/health", routes.get_health);
    http.get("/metrics", routes.get_metrics);
    http.get("/slots", routes.get_slots);
    http.get("/v1/models", routes.get_models);
    http.post("/completion", routes.post_completions);
    http.post("/v1/completions", routes.post_completions_oai);
    http.post("/v1/chat/completions", routes.post_chat_completions);

    std::signal(SIGINT, request_stop);
    std::signal(SIGTERM, request_stop);
    http.is_ready.store(true);
    if (!http.start()) {
        return 1;
    }
    std::fprintf(stderr, "Listening at %s\n", http.listening_address.c_str());

    std::thread inference([&context] {
#if defined(__ANDROID__)
        pthread_setname_np(pthread_self(), "llama-srv-infer");
        llama_pin_current_thread_non_prime(4);
#endif
        context.start_loop();
    });
    while (!stop_requested.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    http.stop();
    context.terminate();
    inference.join();
    http.thread.join();
    return 0;
}
