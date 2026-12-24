#pragma once

#include "ggml-backend.h"
#include "llama-cpp.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace moe_test {

struct BackendGuard {
    BackendGuard() {
        ggml_backend_load_all();
        llama_backend_init();
    }
    ~BackendGuard() { llama_backend_free(); }
    BackendGuard(const BackendGuard &) = delete;
    BackendGuard & operator=(const BackendGuard &) = delete;
};

// Preserve the caller's logger, including on an exceptional load. Failure
// tests check the error level so wording changes do not invalidate them.
struct ErrorLog {
    ggml_log_callback previous = nullptr;
    void * previous_data = nullptr;
    std::atomic<bool> seen{false};

    ErrorLog() {
        llama_log_get(&previous, &previous_data);
        llama_log_set([](ggml_log_level level, const char * text, void * data) {
            auto & log = *static_cast<ErrorLog *>(data);
            if (level == GGML_LOG_LEVEL_ERROR && text && *text) {
                log.seen = true;
            }
            if (log.previous) {
                log.previous(level, text, log.previous_data);
            }
        }, this);
    }
    ~ErrorLog() { llama_log_set(previous, previous_data); }
};

inline std::string env_path(const char * name) {
    const char * value = std::getenv(name);
    return value ? value : "";
}

inline std::string model_arch(const llama_model * model) {
    char name[128] = {};
    return llama_model_meta_val_str(model, "general.architecture", name, sizeof(name)) > 0 ? name : "";
}

inline llama_model_params cpu_model_params(const char * experts, int bank = 4) {
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.use_mmap = false;
    params.use_extra_bufts = false;
    params.moe_experts_path = experts;
    params.moe_slot_bank = bank;
    return params;
}

inline llama_context_params cpu_context_params() {
    auto params = llama_context_default_params();
    params.n_ctx = 64;
    params.n_batch = params.n_ubatch = 4;
    params.n_threads = params.n_threads_batch = 2;
    params.offload_kqv = params.op_offload = false;
    return params;
}

inline bool select_greedy_token(llama_context * ctx, int32_t vocab_size, llama_token & token) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits || vocab_size <= 0 ||
            !std::all_of(logits, logits + vocab_size, [](float v) { return std::isfinite(v); })) {
        std::fprintf(stderr, "Missing or non-finite logits\n");
        return false;
    }
    token = static_cast<llama_token>(std::max_element(logits, logits + vocab_size) - logits);
    return true;
}

// The same one-layer Qwen3MoE fixture is used for clean load and manifest recovery.
inline bool check_qwen3_decode(llama_context * ctx, llama_token & next) {
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    llama_token input[] = { 1, 2 };
    int count = 2;
    for (llama_token expected : { 16, 31, 31, 31, 31 }) {
        const auto before = llama_moe_total_unique(ctx);
        const int rc = llama_decode(ctx, llama_batch_get_one(input, count));
        if (rc != 0 || !select_greedy_token(ctx, vocab, next) ||
                next != expected || llama_moe_total_unique(ctx) <= before) {
            std::fprintf(stderr, "Decode rc=%d expected=%d got=%d routed=%lld\n",
                         rc, expected, next, (long long) (llama_moe_total_unique(ctx) - before));
            return false;
        }
        input[0] = next;
        count = 1;
    }
    return true;
}

} // namespace moe_test
