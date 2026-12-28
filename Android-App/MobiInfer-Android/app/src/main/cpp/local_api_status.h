#pragma once

#include "tools/server/q4-sha256.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <string_view>

namespace mobiinfer {

struct LocalApiStatusSnapshot {
    bool        ready                 = false;
    bool        app_request_active    = false;
    int         http_app_active       = 0;
    int         http_external_active  = 0;
    std::string bound_host;
    int         bound_port            = 0;
    bool        lan_enabled           = false;
    bool        thinking              = false;
    std::string model_id;
    int32_t     moe_slots_cur         = 0;
    int32_t     moe_slots_max         = 0;
    int32_t     moe_window_width      = 0;
    int32_t     pressure_tier         = 0;
    uint64_t    total_external_requests = 0;
    uint64_t    total_external_errors   = 0;
    int         last_status_code        = 0;
    double      last_decode_tps         = 0.0;
    int64_t     uptime_sec              = 0;
};

struct HttpRequestAuthVerdict {
    bool authorized      = false;
    bool is_internal_app = false;
};

inline bool constant_time_equals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    volatile uint8_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff = static_cast<uint8_t>(diff | (static_cast<uint8_t>(a[i]) ^ static_cast<uint8_t>(b[i])));
    }
    return diff == 0;
}

// Only this verifier may outlive a bind call. An explicitly empty key keeps
// the listener's no-auth mode distinct from any configured key's digest.
class LocalApiKeyVerifier {
public:
    LocalApiKeyVerifier() = default;
    explicit LocalApiKeyVerifier(std::string_view key) {
        if (!key.empty()) {
            digest_ = q4::sha256_hex(key.data(), key.size());
        }
    }

    bool empty() const { return digest_.empty(); }

    bool matches(std::string_view presented) const {
        return !empty() && constant_time_equals(digest_, q4::sha256_hex(presented.data(), presented.size()));
    }

    bool operator==(const LocalApiKeyVerifier & other) const {
        return constant_time_equals(digest_, other.digest_);
    }

private:
    std::string digest_;
};

inline std::string generate_internal_token() {
    uint8_t bytes[32] = {};
    bool ok = false;
    {
        std::ifstream urandom("/dev/urandom", std::ios::in | std::ios::binary);
        if (urandom) {
            urandom.read(reinterpret_cast<char *>(bytes), sizeof(bytes));
            ok = urandom.gcount() == static_cast<std::streamsize>(sizeof(bytes));
        }
    }
    if (!ok) {
        std::random_device rd;
        for (size_t i = 0; i < sizeof(bytes); ++i) {
            bytes[i] = static_cast<uint8_t>(rd() & 0xffu);
        }
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(sizeof(bytes) * 2);
    for (uint8_t b : bytes) {
        out.push_back(kHex[(b >> 4) & 0x0fu]);
        out.push_back(kHex[b & 0x0fu]);
    }
    return out;
}

inline std::string to_lower_ascii(std::string_view text) {
    std::string s(text);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

// Views borrow the request's headers for the duration of the auth check.
inline std::string_view find_header_ci(const std::map<std::string, std::string> & headers, std::string_view name_lower) {
    for (const auto & [k, v] : headers) {
        if (to_lower_ascii(k) == name_lower) {
            return v;
        }
    }
    return {};
}

inline std::string_view extract_bearer_or_api_key(const std::map<std::string, std::string> & headers) {
    auto raw = find_header_ci(headers, "authorization");
    if (raw.empty()) {
        raw = find_header_ci(headers, "x-api-key");
    }
    if (raw.size() >= 7 && to_lower_ascii(raw.substr(0, 7)) == "bearer ") {
        return raw.substr(7);
    }
    return raw;
}

inline bool is_loopback_host_header(std::string_view host_header) {
    if (host_header.empty()) {
        return false;
    }
    std::string host = to_lower_ascii(host_header);
    // Strip optional whitespace around the host header.
    const auto first = host.find_first_not_of(" \t");
    if (first == std::string::npos) {
        return false;
    }
    const auto last = host.find_last_not_of(" \t");
    host = host.substr(first, last - first + 1);

    if (host.front() == '[') {
        const auto close = host.find(']');
        if (close == std::string::npos) {
            return false;
        }
        const std::string bracketed = host.substr(0, close + 1);
        return bracketed == "[::1]";
    }
    const auto colon = host.find(':');
    const std::string name = (colon == std::string::npos) ? host : host.substr(0, colon);
    return name == "127.0.0.1" || name == "localhost";
}

inline bool is_valid_ipv4_loopback(const std::string & ip) {
    if (ip.empty()) {
        return false;
    }
    int octets[4] = {};
    int octet_idx = 0;
    size_t pos = 0;
    while (pos < ip.size()) {
        if (octet_idx >= 4) {
            return false;
        }
        size_t start = pos;
        int val = 0;
        while (pos < ip.size() && ip[pos] != '.') {
            const unsigned char c = static_cast<unsigned char>(ip[pos]);
            if (c < '0' || c > '9') {
                return false;
            }
            val = val * 10 + (c - '0');
            if (val > 255) {
                return false;
            }
            ++pos;
        }
        const size_t digits = pos - start;
        if (digits == 0 || digits > 3) {
            return false;
        }
        // Reject leading zeros on multi-digit octets (e.g. "01") to prevent ambiguity.
        if (digits > 1 && ip[start] == '0') {
            return false;
        }
        octets[octet_idx++] = val;
        if (pos < ip.size()) {
            if (ip[pos] != '.' || pos + 1 >= ip.size()) {
                return false;
            }
            ++pos;
        }
    }
    return octet_idx == 4 && octets[0] == 127;
}

// Kernel-verified peer IP loopback check (fail-closed on empty/non-loopback):
// accepts IPv4 loopback (127.0.0.0/8), IPv6 loopback (::1 / [::1]), and
// IPv4-mapped IPv6 loopback (::ffff:127.0.0.0/8).
inline bool is_loopback_remote_addr(const std::string & addr) {
    if (addr.empty()) {
        return false;
    }
    std::string s = to_lower_ascii(addr);
    const auto first = s.find_first_not_of(" \t");
    if (first == std::string::npos) {
        return false;
    }
    const auto last = s.find_last_not_of(" \t");
    s = s.substr(first, last - first + 1);
    if (s == "::1" || s == "[::1]") {
        return true;
    }
    static constexpr const char * kV4MappedPrefix = "::ffff:";
    static constexpr size_t kV4MappedPrefixLen = 7;
    if (s.size() > kV4MappedPrefixLen && s.compare(0, kV4MappedPrefixLen, kV4MappedPrefix) == 0) {
        return is_valid_ipv4_loopback(s.substr(kV4MappedPrefixLen));
    }
    return is_valid_ipv4_loopback(s);
}

// Fail-closed request auth & source classification:
// - Per-runtime internal_token is ONLY accepted when the kernel-verified peer
//   IP (`remote_addr`) is loopback AND (loopback_only || Host is loopback).
// - When user_api_key is configured, external requests must present user_api_key.
// - When user_api_key is empty, external requests are permitted; loopback-only
//   requests from a loopback peer with X-MobiInfer-Client: app classify as app.
inline HttpRequestAuthVerdict classify_http_request_auth(
        const std::map<std::string, std::string> & headers,
        const std::string & remote_addr,
        const LocalApiKeyVerifier & user_api_key,
        const std::string & internal_token,
        bool loopback_only) {
    const auto presented = extract_bearer_or_api_key(headers);
    const auto host_header = find_header_ci(headers, "host");
    const bool loopback_peer = is_loopback_remote_addr(remote_addr);
    const bool loopback_host = is_loopback_host_header(host_header);

    const bool matches_internal = !internal_token.empty() && constant_time_equals(presented, internal_token);
    if (matches_internal) {
        if (!loopback_peer || (!loopback_only && !loopback_host)) {
            return {false, false};
        }
        return {true, true};
    }

    if (!user_api_key.empty()) {
        return {user_api_key.matches(presented), false};
    }

    const bool client_app = to_lower_ascii(find_header_ci(headers, "x-mobiinfer-client")) == "app";
    return {true, loopback_only && loopback_peer && client_app};
}

// Strict authentication gate for internal-app-only endpoints (e.g. /v1/internal/vision/prewarm).
// Requires an explicit constant-time match against the per-runtime internal_token plus a loopback
// peer/host — never falls back to X-MobiInfer-Client or empty user_api_key.
inline bool is_authorized_internal_token_request(
        const std::map<std::string, std::string> & headers,
        const std::string & remote_addr,
        const std::string & internal_token,
        bool loopback_only) {
    if (internal_token.empty()) {
        return false;
    }
    const auto presented = extract_bearer_or_api_key(headers);
    if (!constant_time_equals(presented, internal_token)) {
        return false;
    }
    if (!is_loopback_remote_addr(remote_addr)) {
        return false;
    }
    if (!loopback_only && !is_loopback_host_header(find_header_ci(headers, "host"))) {
        return false;
    }
    return true;
}

inline std::string build_local_api_status_json(const LocalApiStatusSnapshot & snap) {
    const bool busy = snap.app_request_active || snap.http_app_active > 0 || snap.http_external_active > 0;
    const char * active_source = "none";
    if (snap.http_external_active > 0) {
        active_source = "external";
    } else if (snap.app_request_active || snap.http_app_active > 0) {
        active_source = "app";
    }

    nlohmann::ordered_json payload = {
        {"ready", snap.ready},
        {"state", busy ? "busy" : "idle"},
        {"active_source", active_source},
        {"bound_host", snap.bound_host},
        {"bound_port", snap.bound_port},
        {"lan_enabled", snap.lan_enabled},
        {"thinking", snap.thinking},
        {"model_id", snap.model_id},
        {"moe_slots", {
            {"cur", snap.moe_slots_cur},
            {"max", snap.moe_slots_max},
            {"width", snap.moe_window_width},
            {"pressure_tier", snap.pressure_tier},
        }},
        {"total_external_requests", snap.total_external_requests},
        {"total_external_errors", snap.total_external_errors},
        {"last_status_code", snap.last_status_code},
        {"last_decode_tps", snap.last_decode_tps},
        {"uptime_sec", snap.uptime_sec},
    };
    return payload.dump();
}

// Rewrites opt-in `"mobi_progress": true` into server_context's native
// `"return_progress": true` (stripping `"mobi_progress"`) and optionally
// injects `chat_template_kwargs.enable_thinking` when no explicit override was
// supplied. Standard OpenAI requests without `"mobi_progress"` and with
// `inject_thinking == false` bypass JSON parsing completely and return false.
inline bool patch_chat_completions_body(
        const std::string & raw_body,
        bool inject_thinking,
        bool want_thinking,
        std::string & out_body,
        bool & out_mobi_progress) {
    out_mobi_progress = false;
    if (raw_body.empty()) {
        return false;
    }
    const bool may_have_progress = raw_body.find("mobi_progress") != std::string::npos;
    if (!inject_thinking && !may_have_progress) {
        return false;
    }

    auto body = nlohmann::ordered_json::parse(raw_body, nullptr, /*allow_exceptions=*/false);
    if (body.is_discarded() || !body.is_object()) {
        return false;
    }

    bool modified = false;
    if (const auto it_prog = body.find("mobi_progress"); it_prog != body.end()) {
        const bool enabled = it_prog->is_boolean() && it_prog->get<bool>();
        body.erase(it_prog);
        modified = true;
        if (enabled) {
            out_mobi_progress = true;
            if (!body.contains("return_progress")) {
                body["return_progress"] = true;
            }
        }
    }

    if (inject_thinking) {
        const auto it = body.find("chat_template_kwargs");
        const bool has_explicit_override =
            it != body.end() && !it->is_null() &&
            (!it->is_object() || it->contains("enable_thinking"));
        if (!has_explicit_override) {
            if (it == body.end() || it->is_null()) {
                body["chat_template_kwargs"] = nlohmann::ordered_json::object();
            }
            body["chat_template_kwargs"]["enable_thinking"] = want_thinking;
            modified = true;
        }
    }

    if (!modified) {
        return false;
    }
    out_body = body.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    return true;
}

} // namespace mobiinfer
