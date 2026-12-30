#pragma once

#include "token2wav.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

namespace omni::flow {

constexpr int kFastStartWindow = Token2Mel::kMinFirstChunkTokens;

// The setting counts the complete window, including the three lookahead tokens.
inline int first_chunk_tokens(const char * value) {
    if (!value || !*value) {
        return kFastStartWindow;
    }
    int tokens = 0;
    for (const char * digit = value; *digit; ++digit) {
        if (*digit < '0' || *digit > '9') {
            return kFastStartWindow;
        }
        tokens = tokens * 10 + (*digit - '0');
        if (tokens > Token2Mel::kDt) {
            return kFastStartWindow;
        }
    }
    return tokens >= kFastStartWindow ? tokens : kFastStartWindow;
}

// Reuse the existing short graph only with the standard fast-start window.
inline int second_chunk_tokens(const char * value, int first_window) {
    return first_window == kFastStartWindow && value && std::strcmp(value, "16") == 0
        ? kFastStartWindow : Token2Mel::kDt;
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

struct DuplexT2WSchedule {
    int first;
    int second;

    size_t window(size_t index) const {
        return index == 0 ? first : index == 1 ? second : Token2Mel::kDt;
    }

    bool ready_to_enqueue(size_t total) const {
        // The three prefix tokens cover the first window's lookahead.
        const size_t first_hop = first - Token2Mel::kPreLookahead;
        const size_t second_end = first_hop + second - Token2Mel::kPreLookahead;
        return total == first_hop ||
               (total >= second_end && (total - second_end) % Token2Mel::kChunkMain == 0);
    }
};

inline bool t2w_requests_nt2(const std::string & cache_override, const std::string & nt) {
    return cache_override == "nt2" || cache_override == "2" ||
           (cache_override.empty() && (nt == "2" || nt == "nt2"));
}

std::vector<std::string> t2w_prompt_cache_candidates(
        const std::string & dir, bool duplex, const std::string & cache_override, const std::string & nt);
bool t2w_prompt_cache_is_usable(const std::string & path);

} // namespace omni::flow
