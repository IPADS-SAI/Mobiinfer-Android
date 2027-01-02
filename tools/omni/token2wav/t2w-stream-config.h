#pragma once

#include "token2wav.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace omni::flow {

constexpr int kFastStartWindow = Token2Mel::kMinFirstChunkTokens;
constexpr int kDefaultFirstWindow = Token2Mel::kDt;
constexpr int kFastStartWindows = 2;

constexpr int duplex_t2w_fast_start_windows(int first_window) {
    return first_window < Token2Mel::kDt ? kFastStartWindows : 0;
}

// The setting counts the complete window, including the three lookahead tokens.
// Default to the full steady 28-token (25 main + 3 lookahead) window so Chunk 1
// emits ~840 ms PCM (>= 480 ms prefill) without an early 13+13 crossfade seam.
// Explicit OMNI_T2W_FIRST_CHUNK_TOKENS overrides in [16, 28] remain supported.
inline int first_chunk_tokens(const char * value) {
    if (!value || !*value) {
        return kDefaultFirstWindow;
    }
    int tokens = 0;
    for (const char * digit = value; *digit; ++digit) {
        if (*digit < '0' || *digit > '9') {
            return kDefaultFirstWindow;
        }
        tokens = tokens * 10 + (*digit - '0');
        if (tokens > Token2Mel::kDt) {
            return kDefaultFirstWindow;
        }
    }
    return tokens >= kFastStartWindow ? tokens : kDefaultFirstWindow;
}

struct DuplexT2WWindow {
    size_t tokens = 0;
    size_t advance = 0;
    bool final = false;
};

inline DuplexT2WWindow duplex_t2w_window(size_t buffered, size_t window, bool final) {
    if (final && buffered <= Token2Mel::kDt) {
        // Use the full final graph for the tail, even before the first streaming window.
        return {buffered, buffered, true};
    }
    if (buffered < window) {
        return {};
    }
    return {window, window - Token2Mel::kPreLookahead, false};
}

inline bool duplex_t2w_ready_to_enqueue(size_t total, int first_window) {
    const size_t first_hop = first_window - Token2Mel::kPreLookahead;
    const size_t ramp = duplex_t2w_fast_start_windows(first_window) * first_hop;
    if (total == 0) {
        return false;
    }
    return total <= ramp ? total % first_hop == 0 : (total - ramp) % Token2Mel::kChunkMain == 0;
}

// A full 25-token chunk already travels with its end marker. Only a short
// startup window can need audio sooner, including across chunk boundaries.
inline bool duplex_t2w_enqueue_mid_chunk(size_t total, int first_window, bool last_step) {
    return !last_step && first_window < Token2Mel::kDt && duplex_t2w_ready_to_enqueue(total, first_window);
}

inline bool t2w_requests_nt2(const std::string & cache_override, const std::string & nt) {
    return cache_override == "nt2" || cache_override == "2" ||
           (cache_override.empty() && (nt == "2" || nt == "nt2"));
}

// Prefer an explicit caller-supplied prompt cache path/token over the process
// environment override so runtime callers (e.g. Android JNI) never mutate environ.
inline std::string resolve_t2w_prompt_cache_override(
        const std::string & explicit_override,
        const std::string & env_override) {
    return !explicit_override.empty() ? explicit_override : env_override;
}

std::vector<std::string> t2w_prompt_cache_candidates(
        const std::string & dir, bool duplex, const std::string & cache_override, const std::string & nt);
bool t2w_prompt_cache_is_usable(const std::string & path);

} // namespace omni::flow
