#pragma once

// Per-layer hot-expert history persistence and synchronous empty-slot pre-fill
// planning for the MoE slot runtime (Scheme A).
//
// File format (~10-40 KB human-readable text, compatible with prewarm concept):
//   # mobiinfer-moe-hot v1 n_layer=<L> n_expert=<E>
//   <expert_id_0> <expert_id_1> ...    (layer 0, descending blended heat)
//   ...
//   <expert_id_0> <expert_id_1> ...    (layer L-1; "-" for empty/inactive layers)
//
// Design invariants:
//   - Header & dimension mismatch, truncation, or malformed tokens fail closed
//     cleanly (return false + diagnostic message, zero crash).
//   - Saves are crash-safe atomic writes: write temp file -> fsync -> close ->
//     rename(), unlinking the temp file on any error.
//   - Blended heat decays prior loaded rank exponentially and adds current
//     session hit counts so a short turn never wipes long-term hot experts.
//   - Fill planner strictly deduplicates across static -> history -> sequential
//     0..n_expert-1 and skips already-resident experts.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace llama_moe {

inline constexpr const char * kHotCacheHeaderPrefix = "# mobiinfer-moe-hot v1 ";
inline constexpr double       kHotCacheDefaultDecay = 0.65;
inline constexpr double       kHotCachePriorTopScore = 64.0;
inline constexpr uint64_t     kHotCacheMinTokens = 16;
inline constexpr int64_t      kHotCacheThrottleNs = 30LL * 1000LL * 1000LL * 1000LL;
inline constexpr uint64_t     kHotCacheMaxFileBytes = 16ULL * 1024ULL * 1024ULL;

enum class prewarm_fill_source : uint8_t {
    none = 0,
    static_table = 1,
    history = 2,
    sequential = 3,
};

struct prewarm_fill_item {
    int32_t             expert = -1;
    prewarm_fill_source source = prewarm_fill_source::none;
};

struct prewarm_fill_plan {
    std::vector<prewarm_fill_item> items;
    size_t                         from_static  = 0;
    size_t                         from_history = 0;
    size_t                         from_seq     = 0;
};

inline bool is_hot_cache_disabled_token(const std::string & raw) {
    if (raw.empty()) {
        return true;
    }
    std::string lower;
    lower.reserve(raw.size());
    for (unsigned char c : raw) {
        lower.push_back((char) std::tolower(c));
    }
    return lower == "0" || lower == "false" || lower == "off" || lower == "no" || lower == "none";
}

inline std::string hot_cache_trim_line(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
        --e;
    }
    return s.substr(b, e - b);
}

inline bool load_hot_cache_file(
        const std::string & path,
        int32_t expect_n_layer,
        int32_t expect_n_expert,
        std::vector<std::vector<int32_t>> & out_layers,
        std::string & err_out) {
    out_layers.clear();
    err_out.clear();
    if (path.empty()) {
        err_out = "empty path";
        return false;
    }
    if (expect_n_layer <= 0 || expect_n_expert <= 0) {
        err_out = "invalid expected dimensions";
        return false;
    }

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        err_out = "missing or unreadable";
        return false;
    }
    const std::streamoff file_sz = in.tellg();
    if (file_sz < 0) {
        err_out = "unreadable file size";
        return false;
    }
    if ((uint64_t) file_sz > kHotCacheMaxFileBytes) {
        err_out = "file too large (" + std::to_string((uint64_t) file_sz) + " B > " +
                  std::to_string(kHotCacheMaxFileBytes) + " B)";
        return false;
    }
    in.seekg(0, std::ios::beg);
    if (!in.good()) {
        err_out = "seek failed";
        return false;
    }

    std::string line;
    bool got_header = false;
    int32_t hdr_layers = -1;
    int32_t hdr_experts = -1;
    while (std::getline(in, line)) {
        const std::string trimmed = hot_cache_trim_line(line);
        if (trimmed.empty()) {
            continue;
        }
        long l_val = -1;
        long e_val = -1;
        char extra = '\0';
        if (std::sscanf(trimmed.c_str(), "# mobiinfer-moe-hot v1 n_layer=%ld n_expert=%ld %c",
                        &l_val, &e_val, &extra) == 2 &&
            l_val > 0 && e_val > 0 && l_val <= 100000 && e_val <= 1000000) {
            hdr_layers = (int32_t) l_val;
            hdr_experts = (int32_t) e_val;
            got_header = true;
            break;
        }
        err_out = "invalid header";
        return false;
    }
    if (!got_header) {
        err_out = "empty file";
        return false;
    }
    if (hdr_layers != expect_n_layer || hdr_experts != expect_n_expert) {
        err_out = "dimension mismatch (file n_layer=" + std::to_string(hdr_layers) +
                  " n_expert=" + std::to_string(hdr_experts) +
                  ", model n_layer=" + std::to_string(expect_n_layer) +
                  " n_expert=" + std::to_string(expect_n_expert) + ")";
        return false;
    }

    std::vector<std::vector<int32_t>> parsed;
    parsed.reserve((size_t) expect_n_layer);
    std::vector<uint8_t> seen((size_t) expect_n_expert, 0);

    while (std::getline(in, line)) {
        const std::string trimmed = hot_cache_trim_line(line);
        if (trimmed.empty() || trimmed[0] == '#') {
            continue;
        }
        if ((int32_t) parsed.size() >= expect_n_layer) {
            err_out = "extra trailing layer lines";
            return false;
        }
        std::vector<int32_t> ids;
        if (trimmed != "-") {
            std::fill(seen.begin(), seen.end(), 0);
            const char * p = trimmed.c_str();
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == ',') {
                    ++p;
                }
                if (!*p || *p == '#') {
                    break;
                }
                char * end = nullptr;
                errno = 0;
                const long v = std::strtol(p, &end, 10);
                if (errno != 0 || end == p ||
                    (*end != '\0' && *end != ' ' && *end != '\t' && *end != ',' && *end != '#') ||
                    v < 0 || v >= expect_n_expert) {
                    err_out = "malformed expert id at layer " + std::to_string(parsed.size());
                    return false;
                }
                if (!seen[(size_t) v]) {
                    seen[(size_t) v] = 1;
                    ids.push_back((int32_t) v);
                }
                p = end;
            }
        }
        parsed.push_back(std::move(ids));
    }

    if ((int32_t) parsed.size() != expect_n_layer) {
        err_out = "truncated file (got " + std::to_string(parsed.size()) +
                  " of " + std::to_string(expect_n_layer) + " layers)";
        return false;
    }

    out_layers = std::move(parsed);
    return true;
}

// Blend previously persisted rank order (decayed exponentially) with current
// session hit counts into a single deduplicated descending-heat expert list.
inline std::vector<int32_t> blend_hot_expert_order(
        const std::vector<int32_t> & prev_order,
        const std::vector<uint32_t> & session_hits,
        int32_t n_expert,
        double decay = kHotCacheDefaultDecay,
        double prior_top = kHotCachePriorTopScore) {
    if (n_expert <= 0) {
        return {};
    }
    const size_t n = (size_t) n_expert;
    std::vector<double> score(n, 0.0);

    // Reconstruct smooth rank-based prior score from prior persisted order.
    if (!prev_order.empty() && decay > 0.0 && prior_top > 0.0) {
        std::vector<int32_t> clean_prev;
        clean_prev.reserve(std::min(prev_order.size(), n));
        std::vector<uint8_t> seen(n, 0);
        for (int32_t e : prev_order) {
            if (e >= 0 && e < n_expert && !seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                clean_prev.push_back(e);
            }
        }
        const size_t m = clean_prev.size();
        const double scaled_top = prior_top * decay;
        for (size_t r = 0; r < m; ++r) {
            const double rank_weight = (double) (m - r) / (double) m;
            score[(size_t) clean_prev[r]] += scaled_top * rank_weight;
        }
    }

    // Add current session hit counts.
    const size_t hits_n = std::min(session_hits.size(), n);
    for (size_t e = 0; e < hits_n; ++e) {
        if (session_hits[e] > 0) {
            score[e] += (double) session_hits[e];
        }
    }

    std::vector<int32_t> order;
    order.reserve(n);
    for (int32_t e = 0; e < n_expert; ++e) {
        if (score[(size_t) e] > 0.0) {
            order.push_back(e);
        }
    }
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        if (score[(size_t) a] != score[(size_t) b]) {
            return score[(size_t) a] > score[(size_t) b];
        }
        return a < b;
    });
    return order;
}

inline bool save_hot_cache_file(
        const std::string & path,
        int32_t n_layer,
        int32_t n_expert,
        const std::vector<std::vector<int32_t>> & layers,
        size_t * out_bytes = nullptr,
        std::string * err_out = nullptr) {
    if (out_bytes) {
        *out_bytes = 0;
    }
    if (err_out) {
        err_out->clear();
    }
    if (path.empty() || n_layer <= 0 || n_expert <= 0 || (int32_t) layers.size() != n_layer) {
        if (err_out) *err_out = "invalid arguments";
        return false;
    }

    std::string payload;
    payload.reserve((size_t) n_layer * 512u + 128u);
    payload += kHotCacheHeaderPrefix;
    payload += "n_layer=" + std::to_string(n_layer) + " n_expert=" + std::to_string(n_expert) + "\n";

    std::vector<uint8_t> seen((size_t) n_expert, 0);
    for (int32_t il = 0; il < n_layer; ++il) {
        const auto & ids = layers[(size_t) il];
        std::fill(seen.begin(), seen.end(), 0);
        bool first = true;
        for (int32_t e : ids) {
            if (e < 0 || e >= n_expert || seen[(size_t) e]) {
                continue;
            }
            seen[(size_t) e] = 1;
            if (!first) {
                payload.push_back(' ');
            }
            first = false;
            payload += std::to_string(e);
        }
        if (first) {
            payload.push_back('-');
        }
        payload.push_back('\n');
    }

    static std::atomic<uint64_t> tmp_seq{0};
    const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
    const long long pid = (long long) _getpid();
    const std::string tmp_path = path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
    FILE * fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) {
        if (err_out) *err_out = std::string("fopen failed: ") + std::strerror(errno);
        return false;
    }
    const size_t written = std::fwrite(payload.data(), 1, payload.size(), fp);
    const int flush_rc = std::fflush(fp);
    const int close_rc = std::fclose(fp);
    if (written != payload.size() || flush_rc != 0 || close_rc != 0) {
        std::remove(tmp_path.c_str());
        if (err_out) *err_out = "write failed";
        return false;
    }
    std::remove(path.c_str());
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        if (err_out) *err_out = std::string("rename failed: ") + std::strerror(errno);
        return false;
    }
#else
    const long long pid = (long long) ::getpid();
    const std::string tmp_path = path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0644);
    if (fd < 0) {
        if (err_out) *err_out = std::string("open failed: ") + std::strerror(errno);
        return false;
    }
    size_t off = 0;
    while (off < payload.size()) {
        const ssize_t n = ::write(fd, payload.data() + off, payload.size() - off);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) {
                continue;
            }
            const int saved = (n < 0) ? errno : EIO;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            if (err_out) *err_out = (n == 0)
                    ? std::string("write returned 0 bytes")
                    : (std::string("write failed: ") + std::strerror(saved));
            return false;
        }
        off += (size_t) n;
    }
    if (::fsync(fd) != 0) {
        // Some virtual/tmp filesystems disallow fsync with EINVAL/EROFS; treat
        // real I/O errors as fatal and clean up temp file.
        if (errno != EINVAL && errno != ENOTSUP) {
            const int saved = errno;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            if (err_out) *err_out = std::string("fsync failed: ") + std::strerror(saved);
            return false;
        }
    }
    if (::close(fd) != 0) {
        const int saved = errno;
        ::unlink(tmp_path.c_str());
        if (err_out) *err_out = std::string("close failed: ") + std::strerror(saved);
        return false;
    }
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        const int saved = errno;
        ::unlink(tmp_path.c_str());
        if (err_out) *err_out = std::string("rename failed: ") + std::strerror(saved);
        return false;
    }
#endif
    if (out_bytes) {
        *out_bytes = payload.size();
    }
    return true;
}

// Build a deduplicated per-layer pre-fill plan up to `target_slots`:
//   1. Explicit static prewarm IDs (`static_ids`);
//   2. Persisted hot-expert history IDs (`history_ids`);
//   3. Sequential 0..n_expert-1 (when `fill_empty == true`).
// Skips any expert already marked in `already_resident` (if sized >= n_expert)
// and guarantees 0 duplicate expert IDs in the returned plan.
inline prewarm_fill_plan build_layer_prewarm_fill_plan(
        int32_t n_expert,
        int32_t target_slots,
        const std::vector<int32_t> & static_ids,
        const std::vector<int32_t> & history_ids,
        const std::vector<uint8_t> & already_resident,
        bool fill_empty) {
    prewarm_fill_plan plan;
    if (n_expert <= 0 || target_slots <= 0) {
        return plan;
    }
    const size_t limit = (size_t) std::min<int32_t>(target_slots, n_expert);
    plan.items.reserve(limit);
    std::vector<uint8_t> taken((size_t) n_expert, 0);
    if (already_resident.size() >= (size_t) n_expert) {
        for (int32_t e = 0; e < n_expert; ++e) {
            if (already_resident[(size_t) e]) {
                taken[(size_t) e] = 1;
            }
        }
    }

    auto try_add = [&](int32_t e, prewarm_fill_source src) -> bool {
        if (plan.items.size() >= limit) {
            return false;
        }
        if (e < 0 || e >= n_expert || taken[(size_t) e]) {
            return true;
        }
        taken[(size_t) e] = 1;
        plan.items.push_back({ e, src });
        if (src == prewarm_fill_source::static_table) {
            ++plan.from_static;
        } else if (src == prewarm_fill_source::history) {
            ++plan.from_history;
        } else if (src == prewarm_fill_source::sequential) {
            ++plan.from_seq;
        }
        return plan.items.size() < limit;
    };

    for (int32_t e : static_ids) {
        if (!try_add(e, prewarm_fill_source::static_table)) {
            return plan;
        }
    }
    for (int32_t e : history_ids) {
        if (!try_add(e, prewarm_fill_source::history)) {
            return plan;
        }
    }
    if (fill_empty) {
        for (int32_t e = 0; e < n_expert; ++e) {
            if (!try_add(e, prewarm_fill_source::sequential)) {
                return plan;
            }
        }
    }
    return plan;
}

} // namespace llama_moe
