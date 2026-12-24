#pragma once

#include "common.h"
#include "log.h"

#include <cstdint>
#include <string>

namespace server_android {

constexpr int      k_max_context_size           = 1024 * 1024;
constexpr int      k_streaming_kv_ctx_threshold = 128 * 1024;
constexpr uint32_t k_streaming_kv_page_size     = 16384u;
constexpr uint32_t k_streaming_kv_init_pages    = 1u;

struct validation_result {
    bool        ok = true;
    std::string error;
    std::string warning;
};

// Apply standalone Android CLI defaults prior to common_params_parse().
// Setting verbosity = LOG_LEVEL_TRACE (4) ensures GGML/LLAMA INFO summaries
// ([hexagon-cfg], [kv-cfg], [ctx-cfg], [moe-cfg], model/KV init logs) are not
// filtered out by common_log_default_callback (which maps GGML_LOG_LEVEL_INFO
// to LOG_LEVEL_TRACE), while still honoring explicit CLI -lv / -v overrides.
inline void init_default_params(common_params & params) {
    params.n_ctx = 4096;
    params.verbosity = LOG_LEVEL_TRACE;
    params.cpuparams.poll = 0;
    params.cpuparams_batch.poll = 0;
    params.speculative.draft.cpuparams.poll = 0;
    params.speculative.draft.cpuparams_batch.poll = 0;
}

// Initialize common logging and prime the verbosity threshold BEFORE
// common_params_parse() runs, because common_params_parser_init() triggers
// backend registration (e.g. ggml_backend_hexagon_reg() -> [hexagon-cfg]
// at GGML_LOG_LEVEL_INFO) prior to common_params_parse_ex() applying
// params.verbosity. Explicit CLI flags (-lv / -v / --no-log-*) still
// override these defaults during common_params_parse().
inline void init_logging(const common_params & params) {
    common_init();
    common_log_set_verbosity_thold(params.verbosity);
}

inline bool is_loopback_host(const std::string & host) {
    if (host == "127.0.0.1" || host == "localhost" || host == "::1" || host == "[::1]") {
        return true;
    }
    if (host.size() > 5 && host.compare(host.size() - 5, 5, ".sock") == 0) {
        return true;
    }
    return false;
}

inline validation_result validate_and_normalize_params(common_params & params) {
    validation_result res;
    if (params.model.path.empty()) {
        res.ok = false;
        res.error = "Provide --model <path>.";
        return res;
    }
    if (params.hostname.empty()) {
        params.hostname = "127.0.0.1";
    }
    if (!is_loopback_host(params.hostname)) {
        res.warning = "WARNING: Binding to non-loopback host '" + params.hostname +
                      "' (API will be reachable on the network; omit --host or pass --host 127.0.0.1 for loopback-only).";
    }
    if (params.n_ctx < 1 || params.n_ctx > k_max_context_size) {
        res.ok = false;
        res.error = "Specify --ctx-size between 1 and 1048576 tokens.";
        return res;
    }
    return res;
}

} // namespace server_android
