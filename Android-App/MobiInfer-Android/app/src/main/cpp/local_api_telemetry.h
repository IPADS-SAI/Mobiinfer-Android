#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace mobiinfer {

struct LocalApiTimings {
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;
    int32_t gen_tokens    = 0;
    double  prompt_ms     = 0.0;
    double  decode_ms     = 0.0;
    double  prefill_tps   = 0.0;
    double  decode_tps    = 0.0;
    bool    present       = false;
};

struct LocalApiRequestRecord {
    int64_t     timestamp_ms  = 0;
    std::string method;
    std::string path;
    std::string remote_addr;
    int         status_code   = 0;
    int64_t     duration_ms   = 0;
    int32_t     prompt_tokens = 0;
    int32_t     cached_tokens = 0;
    int32_t     gen_tokens    = 0;
    double      prefill_tps   = 0.0;
    double      decode_tps    = 0.0;
};

struct LocalApiTelemetrySummary {
    int      active_external = 0;
    uint64_t total_requests  = 0;
    uint64_t total_errors    = 0;
    int      last_status_code = 0;
    double   last_decode_tps = 0.0;
    int64_t  uptime_sec      = 0;
};

struct LocalApiTelemetryContext {
    bool        ready                = false;
    bool        app_request_active   = false;
    int         http_app_active      = 0;
    int         http_external_active = 0;
    int32_t     moe_slots_cur        = 0;
    int32_t     moe_slots_max        = 0;
    int64_t     mem_available_mb     = -1;
    std::string model_id;
    std::string endpoint;
    bool        lan_enabled          = false;
};

inline std::string sanitize_telemetry_field(const std::string & raw, size_t max_len) {
    std::string out;
    out.reserve(std::min(raw.size(), max_len));
    for (unsigned char c : raw) {
        if (out.size() >= max_len) {
            break;
        }
        if (c >= 0x20 && c <= 0x7e) {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

inline double sanitize_non_negative_rate(double value) {
    if (!std::isfinite(value) || value < 0.0) {
        return 0.0;
    }
    return value;
}

inline int32_t round_rate_x10(double value) {
    const double clean = sanitize_non_negative_rate(value);
    const double scaled = std::round(clean * 10.0);
    if (scaled >= static_cast<double>(INT32_MAX)) {
        return INT32_MAX;
    }
    return static_cast<int32_t>(scaled);
}

inline bool extract_timings_from_json_object(const nlohmann::json & obj, LocalApiTimings & out) {
    if (!obj.is_object()) {
        return false;
    }
    const auto it = obj.find("timings");
    if (it == obj.end() || !it->is_object()) {
        return false;
    }
    const auto & t = *it;
    LocalApiTimings parsed{};
    if (const auto p = t.find("prompt_n"); p != t.end() && p->is_number_integer()) {
        const int64_t v = p->get<int64_t>();
        parsed.prompt_tokens = v > 0 ? static_cast<int32_t>(std::min<int64_t>(v, INT32_MAX)) : 0;
    }
    if (const auto c = t.find("cache_n"); c != t.end() && c->is_number_integer()) {
        const int64_t v = c->get<int64_t>();
        parsed.cached_tokens = v > 0 ? static_cast<int32_t>(std::min<int64_t>(v, INT32_MAX)) : 0;
    }
    if (const auto g = t.find("predicted_n"); g != t.end() && g->is_number_integer()) {
        const int64_t v = g->get<int64_t>();
        parsed.gen_tokens = v > 0 ? static_cast<int32_t>(std::min<int64_t>(v, INT32_MAX)) : 0;
    }
    if (const auto pm = t.find("prompt_ms"); pm != t.end() && pm->is_number()) {
        parsed.prompt_ms = sanitize_non_negative_rate(pm->get<double>());
    }
    if (const auto dm = t.find("predicted_ms"); dm != t.end() && dm->is_number()) {
        parsed.decode_ms = sanitize_non_negative_rate(dm->get<double>());
    }
    if (const auto ps = t.find("prompt_per_second"); ps != t.end() && ps->is_number()) {
        parsed.prefill_tps = sanitize_non_negative_rate(ps->get<double>());
    }
    if (const auto ds = t.find("predicted_per_second"); ds != t.end() && ds->is_number()) {
        parsed.decode_tps = sanitize_non_negative_rate(ds->get<double>());
    }
    parsed.present = true;
    out = parsed;
    return true;
}

// Fast-path timings extractor for both non-streaming JSON bodies and streaming
// SSE chunks. Bypasses JSON parsing completely unless `"timings"` appears in
// the payload, keeping hot-loop per-token overhead effectively zero.
inline bool extract_timings_from_json_payload(const std::string & payload, LocalApiTimings & out) {
    if (payload.empty() || payload.find("\"timings\"") == std::string::npos) {
        return false;
    }

    auto try_parse_slice = [&out](const char * begin, size_t len) -> bool {
        if (len == 0) {
            return false;
        }
        auto j = nlohmann::json::parse(begin, begin + len, nullptr, /*allow_exceptions=*/false);
        if (j.is_discarded()) {
            return false;
        }
        return extract_timings_from_json_object(j, out);
    };

    // Fast path: raw JSON object (non-streaming /v1/chat/completions).
    size_t first_non_ws = payload.find_first_not_of(" \t\r\n");
    if (first_non_ws != std::string::npos && payload[first_non_ws] == '{') {
        if (try_parse_slice(payload.data() + first_non_ws, payload.size() - first_non_ws)) {
            return true;
        }
    }

    // SSE framing path: scan only `data:` lines that contain `"timings"`.
    size_t pos = 0;
    while (pos < payload.size()) {
        size_t eol = payload.find('\n', pos);
        if (eol == std::string::npos) {
            eol = payload.size();
        }
        size_t line_len = eol - pos;
        if (line_len > 0 && payload[pos + line_len - 1] == '\r') {
            --line_len;
        }
        if (line_len > 5 && payload.compare(pos, 5, "data:") == 0) {
            size_t json_pos = pos + 5;
            while (json_pos < pos + line_len && (payload[json_pos] == ' ' || payload[json_pos] == '\t')) {
                ++json_pos;
            }
            const size_t json_len = (pos + line_len) - json_pos;
            if (json_len >= 2 && payload[json_pos] == '{' &&
                payload.find("\"timings\"", json_pos) < pos + line_len) {
                if (try_parse_slice(payload.data() + json_pos, json_len)) {
                    return true;
                }
            }
        }
        pos = (eol < payload.size()) ? (eol + 1) : payload.size();
    }
    return false;
}

inline int64_t read_proc_mem_available_mb() {
    std::ifstream in("/proc/meminfo");
    if (!in) {
        return -1;
    }
    std::string line;
    for (int i = 0; i < 64 && std::getline(in, line); ++i) {
        static constexpr const char * kPrefix = "MemAvailable:";
        static constexpr size_t kPrefixLen = 13;
        if (line.size() > kPrefixLen && line.compare(0, kPrefixLen, kPrefix) == 0) {
            const char * p = line.c_str() + kPrefixLen;
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            char * end = nullptr;
            const long long kib = std::strtoll(p, &end, 10);
            if (end != p && kib >= 0) {
                return static_cast<int64_t>(kib / 1024LL);
            }
            return -1;
        }
    }
    return -1;
}

class LocalApiTelemetry {
public:
    static constexpr size_t kMaxRecentRecords = 16;

    static int64_t now_epoch_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }

    static int64_t now_steady_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void mark_started(int64_t epoch_ms = 0) {
        const int64_t ts = epoch_ms > 0 ? epoch_ms : now_epoch_ms();
        int64_t expected = 0;
        started_epoch_ms_.compare_exchange_strong(expected, ts, std::memory_order_acq_rel);
    }

    void mark_stopped() {
        started_epoch_ms_.store(0, std::memory_order_release);
    }

    void on_external_request_begin() {
        active_external_requests_.fetch_add(1, std::memory_order_acq_rel);
    }

    void on_external_request_end() {
        int cur = active_external_requests_.load(std::memory_order_acquire);
        while (cur > 0 && !active_external_requests_.compare_exchange_weak(
                   cur, cur - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        }
    }

    void record_request(const LocalApiRequestRecord & raw) {
        LocalApiRequestRecord rec;
        rec.timestamp_ms  = raw.timestamp_ms > 0 ? raw.timestamp_ms : now_epoch_ms();
        rec.method        = sanitize_telemetry_field(raw.method.empty() ? "GET" : raw.method, 16);
        rec.path          = sanitize_telemetry_field(raw.path.empty() ? "/" : raw.path, 128);
        rec.remote_addr   = sanitize_telemetry_field(raw.remote_addr, 64);
        rec.status_code   = raw.status_code;
        rec.duration_ms   = std::max<int64_t>(0, raw.duration_ms);
        rec.prompt_tokens = std::max<int32_t>(0, raw.prompt_tokens);
        rec.cached_tokens = std::max<int32_t>(0, raw.cached_tokens);
        rec.gen_tokens    = std::max<int32_t>(0, raw.gen_tokens);
        rec.prefill_tps   = sanitize_non_negative_rate(raw.prefill_tps);
        rec.decode_tps    = sanitize_non_negative_rate(raw.decode_tps);

        total_requests_.fetch_add(1, std::memory_order_relaxed);
        if (rec.status_code >= 400) {
            total_errors_.fetch_add(1, std::memory_order_relaxed);
        }
        last_request_epoch_ms_.store(rec.timestamp_ms, std::memory_order_release);
        last_status_code_.store(rec.status_code, std::memory_order_release);
        last_duration_ms_.store(rec.duration_ms, std::memory_order_release);

        // Preserve last inference throughput across lightweight metadata polls
        // (such as GET /v1/models) so the monitor keeps showing real tok/s.
        if (rec.prompt_tokens > 0 || rec.gen_tokens > 0 || rec.prefill_tps > 0.0 || rec.decode_tps > 0.0) {
            last_prompt_tokens_.store(rec.prompt_tokens, std::memory_order_release);
            last_gen_tokens_.store(rec.gen_tokens, std::memory_order_release);
            last_prefill_tps_x10_.store(round_rate_x10(rec.prefill_tps), std::memory_order_release);
            last_decode_tps_x10_.store(round_rate_x10(rec.decode_tps), std::memory_order_release);
        }

        std::lock_guard<std::mutex> lock(ring_mutex_);
        ring_[ring_head_] = std::move(rec);
        ring_head_ = (ring_head_ + 1) % kMaxRecentRecords;
        if (ring_count_ < kMaxRecentRecords) {
            ++ring_count_;
        }
    }

    // Clears cumulative counters and recent request history without disrupting
    // live active_external_requests or server uptime.
    void reset() {
        total_requests_.store(0, std::memory_order_release);
        total_errors_.store(0, std::memory_order_release);
        last_request_epoch_ms_.store(0, std::memory_order_release);
        last_status_code_.store(0, std::memory_order_release);
        last_duration_ms_.store(0, std::memory_order_release);
        last_prompt_tokens_.store(0, std::memory_order_release);
        last_gen_tokens_.store(0, std::memory_order_release);
        last_prefill_tps_x10_.store(0, std::memory_order_release);
        last_decode_tps_x10_.store(0, std::memory_order_release);
        std::lock_guard<std::mutex> lock(ring_mutex_);
        ring_head_ = 0;
        ring_count_ = 0;
        for (auto & slot : ring_) {
            slot = LocalApiRequestRecord{};
        }
    }

    // Lock-free atomic summary for /v1/status (never touches ring_mutex_).
    LocalApiTelemetrySummary read_summary_atomics(int64_t now_ms = 0) const {
        LocalApiTelemetrySummary s;
        s.active_external  = std::max(0, active_external_requests_.load(std::memory_order_acquire));
        s.total_requests   = total_requests_.load(std::memory_order_acquire);
        s.total_errors     = total_errors_.load(std::memory_order_acquire);
        s.last_status_code = last_status_code_.load(std::memory_order_acquire);
        s.last_decode_tps  = static_cast<double>(last_decode_tps_x10_.load(std::memory_order_acquire)) / 10.0;
        const int64_t started = started_epoch_ms_.load(std::memory_order_acquire);
        if (started > 0) {
            const int64_t ts = now_ms > 0 ? now_ms : now_epoch_ms();
            s.uptime_sec = ts > started ? (ts - started) / 1000 : 0;
        }
        return s;
    }

    std::vector<LocalApiRequestRecord> recent_records_newest_first() const {
        std::vector<LocalApiRequestRecord> out;
        std::lock_guard<std::mutex> lock(ring_mutex_);
        out.reserve(ring_count_);
        for (size_t i = 0; i < ring_count_; ++i) {
            const size_t idx = (ring_head_ + kMaxRecentRecords - 1 - i) % kMaxRecentRecords;
            out.push_back(ring_[idx]);
        }
        return out;
    }

    std::string to_json(const LocalApiTelemetryContext & ctx, int64_t now_ms = 0) const {
        const auto summary = read_summary_atomics(now_ms);
        const int active_ext = std::max(summary.active_external, std::max(0, ctx.http_external_active));
        const int active_app = std::max(0, ctx.http_app_active) + (ctx.app_request_active ? 1 : 0);
        const double last_prefill_tps =
            static_cast<double>(last_prefill_tps_x10_.load(std::memory_order_acquire)) / 10.0;
        const double last_decode_tps =
            static_cast<double>(last_decode_tps_x10_.load(std::memory_order_acquire)) / 10.0;

        nlohmann::ordered_json recent_arr = nlohmann::ordered_json::array();
        for (const auto & r : recent_records_newest_first()) {
            recent_arr.push_back({
                {"ts_ms", r.timestamp_ms},
                {"method", r.method},
                {"path", r.path},
                {"remote_addr", r.remote_addr},
                {"status", r.status_code},
                {"duration_ms", r.duration_ms},
                {"prompt_tokens", r.prompt_tokens},
                {"cached_tokens", r.cached_tokens},
                {"gen_tokens", r.gen_tokens},
                {"prefill_tps", static_cast<double>(round_rate_x10(r.prefill_tps)) / 10.0},
                {"decode_tps", static_cast<double>(round_rate_x10(r.decode_tps)) / 10.0},
            });
        }

        nlohmann::ordered_json payload = {
            {"ready", ctx.ready},
            {"active_external", active_ext},
            {"active_app", active_app},
            {"total_requests", summary.total_requests},
            {"total_errors", summary.total_errors},
            {"uptime_sec", summary.uptime_sec},
            {"last_request_ms", last_request_epoch_ms_.load(std::memory_order_acquire)},
            {"last_status_code", summary.last_status_code},
            {"last_duration_ms", last_duration_ms_.load(std::memory_order_acquire)},
            {"last_prompt_tokens", last_prompt_tokens_.load(std::memory_order_acquire)},
            {"last_gen_tokens", last_gen_tokens_.load(std::memory_order_acquire)},
            {"last_prefill_tps", last_prefill_tps},
            {"last_decode_tps", last_decode_tps},
            {"moe_slots_cur", ctx.moe_slots_cur},
            {"moe_slots_max", ctx.moe_slots_max},
            {"mem_available_mb", ctx.mem_available_mb},
            {"model_id", ctx.model_id},
            {"endpoint", ctx.endpoint},
            {"lan_enabled", ctx.lan_enabled},
            {"recent", std::move(recent_arr)},
        };
        return payload.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    }

private:
    std::atomic<int>      active_external_requests_{0};
    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> total_errors_{0};
    std::atomic<int64_t>  started_epoch_ms_{0};
    std::atomic<int64_t>  last_request_epoch_ms_{0};
    std::atomic<int>      last_status_code_{0};
    std::atomic<int64_t>  last_duration_ms_{0};
    std::atomic<int32_t>  last_prompt_tokens_{0};
    std::atomic<int32_t>  last_gen_tokens_{0};
    std::atomic<int32_t>  last_prefill_tps_x10_{0};
    std::atomic<int32_t>  last_decode_tps_x10_{0};

    mutable std::mutex ring_mutex_;
    std::array<LocalApiRequestRecord, kMaxRecentRecords> ring_{};
    size_t ring_head_  = 0;
    size_t ring_count_ = 0;
};

} // namespace mobiinfer
