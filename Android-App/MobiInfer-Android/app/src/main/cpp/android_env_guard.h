#pragma once

#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

namespace mobiinfer {

using EnvLookupFn = std::function<const char *(const char *)>;

// Single-point raw process environment reader for Android-App/cpp/.
// All Android JNI/runtime env queries route through this helper (or an
// injected EnvLookupFn in host unit tests) with zero process-wide caching.
inline const char * android_env_get(const char * name) {
    if (!name || *name == '\0') {
        return nullptr;
    }
    return std::getenv(name);
}

inline bool android_env_is_set(const char * name, const EnvLookupFn & lookup = android_env_get) {
    return (lookup && name && *name != '\0') ? (lookup(name) != nullptr) : false;
}

inline bool android_env_is_nonempty(const char * name, const EnvLookupFn & lookup = android_env_get) {
    const char * v = (lookup && name && *name != '\0') ? lookup(name) : nullptr;
    return v != nullptr && *v != '\0';
}

inline std::string android_env_get_string(const char * name, const EnvLookupFn & lookup = android_env_get) {
    const char * v = (lookup && name && *name != '\0') ? lookup(name) : nullptr;
    return (v != nullptr) ? std::string(v) : std::string();
}

// True iff env var is exact "1".
inline bool android_env_is_one(const char * name, const EnvLookupFn & lookup = android_env_get) {
    const char * v = (lookup && name && *name != '\0') ? lookup(name) : nullptr;
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// True iff env var starts with '1' (matches historical `v && *v == '1'`).
inline bool android_env_leading_one(const char * name, const EnvLookupFn & lookup = android_env_get) {
    const char * v = (lookup && name && *name != '\0') ? lookup(name) : nullptr;
    return v != nullptr && v[0] == '1';
}

// Tri-state leading-nonzero flag (matches historical `v && *v` -> `*v != '0'`).
// Returns -1 when unset/empty, 0 when leading '0', 1 otherwise.
inline int android_env_leading_nonzero(const char * name, const EnvLookupFn & lookup = android_env_get) {
    const char * v = (lookup && name && *name != '\0') ? lookup(name) : nullptr;
    if (!v || !*v) {
        return -1;
    }
    return v[0] != '0' ? 1 : 0;
}

// Tri-state boolean: -1 = unset/empty, 0 = explicit off ("0"/"false"/"off"), 1 = explicit on.
inline int android_env_tribool(const char * name, const EnvLookupFn & lookup = android_env_get) {
    const char * v = (lookup && name && *name != '\0') ? lookup(name) : nullptr;
    if (!v || !*v) {
        return -1;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0) {
        return 0;
    }
    return 1;
}

// Default-true boolean flag: true when unset/empty, false only for "0"/"false"/"off".
inline bool android_env_flag_default_true(const char * name, const EnvLookupFn & lookup = android_env_get) {
    return android_env_tribool(name, lookup) != 0;
}

// Exact bounded integer parser: accepts base-10 integer in [min_val, max_val]
// with no trailing garbage, returning fallback on unset/invalid/out-of-range.
inline int32_t android_env_get_int_bounded(const char * name,
                                           int32_t fallback,
                                           int32_t min_val,
                                           int32_t max_val,
                                           const EnvLookupFn & lookup = android_env_get) {
    const char * raw = (lookup && name && *name != '\0') ? lookup(name) : nullptr;
    if (!raw || !*raw) {
        return fallback;
    }
    errno = 0;
    char * end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (errno == ERANGE || end == raw || (end && *end != '\0') ||
        v < static_cast<long>(min_val) || v > static_cast<long>(max_val)) {
        return fallback;
    }
    return static_cast<int32_t>(v);
}

// RAII environment variable guard / registry for scoped runtime configuration.
//
// Every environment variable set, unset, or tracked through a ScopedEnvGuard
// records its original process-wide state (absent or prior string value) on
// first touch. Calling restore() — or letting the guard go out of scope,
// including during exception unwinding — deterministically restores every
// touched variable in reverse order so model switches and failed loads leave
// zero sticky process environment residue.
class ScopedEnvGuard {
public:
    ScopedEnvGuard() = default;
    ~ScopedEnvGuard() noexcept { restore(); }

    ScopedEnvGuard(const ScopedEnvGuard &) = delete;
    ScopedEnvGuard & operator=(const ScopedEnvGuard &) = delete;

    ScopedEnvGuard(ScopedEnvGuard && other) noexcept
        : saved_(std::move(other.saved_))
        , index_(std::move(other.index_)) {
        other.saved_.clear();
        other.index_.clear();
    }

    ScopedEnvGuard & operator=(ScopedEnvGuard && other) noexcept {
        if (this != &other) {
            restore();
            saved_ = std::move(other.saved_);
            index_ = std::move(other.index_);
            other.saved_.clear();
            other.index_.clear();
        }
        return *this;
    }

    // Snapshot the current state of `name` if not already tracked, without
    // modifying it. Useful before invoking external helpers that mutate `name`.
    void track(const char * name) {
        if (!name || *name == '\0') {
            return;
        }
        std::string key(name);
        if (index_.find(key) != index_.end()) {
            return;
        }
        SavedEntry entry;
        entry.name = key;
        if (const char * cur = android_env_get(name)) {
            entry.existed = true;
            entry.value = cur;
        } else {
            entry.existed = false;
        }
        const size_t pos = saved_.size();
        saved_.push_back(std::move(entry));
        index_.emplace(std::move(key), pos);
    }

    bool set(const char * name, const char * value) {
        if (!name || *name == '\0') {
            return false;
        }
        track(name);
        return ::setenv(name, value ? value : "", 1) == 0;
    }

    bool set(const char * name, const std::string & value) {
        return set(name, value.c_str());
    }

    bool set_int(const char * name, int value) {
        return set(name, std::to_string(value));
    }

    bool set_bool(const char * name, bool value) {
        return set(name, value ? "1" : "0");
    }

    // Set `name` to `value` only when `name` is currently unset or empty.
    // Returns true if written, false if an existing non-empty value was kept.
    bool set_if_unset(const char * name, const char * value) {
        if (!name || *name == '\0') {
            return false;
        }
        const char * cur = android_env_get(name);
        if (cur != nullptr && *cur != '\0') {
            return false;
        }
        return set(name, value);
    }

    bool set_if_unset(const char * name, const std::string & value) {
        return set_if_unset(name, value.c_str());
    }

    bool unset(const char * name) {
        if (!name || *name == '\0') {
            return false;
        }
        track(name);
        return ::unsetenv(name) == 0;
    }

    bool set_or_unset(const char * name, bool enabled, const char * value) {
        if (enabled && value && *value != '\0') {
            return set(name, value);
        }
        return unset(name);
    }

    // Apply a property/override string: empty is a no-op, literal "unset"
    // removes the variable, any other non-empty string sets it.
    bool apply_override(const char * name, const char * value) {
        if (!name || *name == '\0' || !value || *value == '\0') {
            return false;
        }
        if (std::strcmp(value, "unset") == 0) {
            return unset(name);
        }
        return set(name, value);
    }

    bool apply_override(const char * name, const std::string & value) {
        return apply_override(name, value.c_str());
    }

    // Restore all tracked variables to their original pre-guard values in
    // reverse order of first touch. Safe to call multiple times (idempotent).
    void restore() noexcept {
        for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) {
            if (it->existed) {
                ::setenv(it->name.c_str(), it->value.c_str(), 1);
            } else {
                ::unsetenv(it->name.c_str());
            }
        }
        saved_.clear();
        index_.clear();
    }

    size_t size() const noexcept { return saved_.size(); }
    bool empty() const noexcept { return saved_.empty(); }

    bool tracks(const char * name) const {
        if (!name || *name == '\0') {
            return false;
        }
        return index_.find(name) != index_.end();
    }

private:
    struct SavedEntry {
        std::string name;
        bool        existed = false;
        std::string value;
    };

    std::vector<SavedEntry>                 saved_;
    std::unordered_map<std::string, size_t> index_;
};

using ManagedEnvRegistry = ScopedEnvGuard;

inline bool env_flag_enabled(const char * name, const EnvLookupFn & lookup = android_env_get) {
    return android_env_tribool(name, lookup) == 1;
}

// Single shared Android system property reader used by both llama_jni.cpp and
// moe_runtime.cpp. Returns an empty string when unset or on non-Android hosts.
inline std::string android_prop_get(const char * prop) {
    if (!prop || *prop == '\0') {
        return {};
    }
#ifdef __ANDROID__
    char value[PROP_VALUE_MAX] = {0};
    __system_property_get(prop, value);
    return std::string(value);
#else
    return {};
#endif
}

inline int android_prop_parse_int(const std::string & raw, int fallback, bool allow_zero = false) {
    if (raw.empty()) {
        return fallback;
    }
    errno = 0;
    char * endptr = nullptr;
    const long parsed = std::strtol(raw.c_str(), &endptr, 10);
    if (errno == ERANGE || endptr == nullptr || endptr == raw.c_str()) {
        return fallback;
    }
    while (*endptr != '\0' && std::isspace(static_cast<unsigned char>(*endptr))) {
        ++endptr;
    }
    if (*endptr != '\0') {
        return fallback;
    }
    if (parsed > INT_MAX || parsed < INT_MIN) {
        return fallback;
    }
    if (allow_zero ? parsed >= 0 : parsed > 0) {
        return static_cast<int>(parsed);
    }
    return fallback;
}

inline int android_prop_get_int(const char * prop, int fallback, bool allow_zero = false) {
    return android_prop_parse_int(android_prop_get(prop), fallback, allow_zero);
}

inline float android_prop_parse_float(const std::string & raw, float fallback) {
    if (raw.empty()) {
        return fallback;
    }
    errno = 0;
    char * endptr = nullptr;
    const float parsed = std::strtof(raw.c_str(), &endptr);
    if (errno == ERANGE || endptr == nullptr || endptr == raw.c_str() || !std::isfinite(parsed)) {
        return fallback;
    }
    while (*endptr != '\0' && std::isspace(static_cast<unsigned char>(*endptr))) {
        ++endptr;
    }
    if (*endptr != '\0') {
        return fallback;
    }
    return parsed;
}

// Apply a pre-read property value to `env_name` through `guard`.
// Empty value is a no-op; "unset" unsets; any other value sets `env_name`.
inline bool android_apply_prop_override_value(ScopedEnvGuard & guard,
                                              const char * env_name,
                                              const std::string & prop_value) {
    if (prop_value.empty()) {
        return false;
    }
    return guard.apply_override(env_name, prop_value);
}

// Read an Android system property and apply it through `guard` (tracking its
// previous env state for automatic restoration). Returns true iff the property
// was non-empty.
inline bool android_apply_prop_override(ScopedEnvGuard & guard,
                                        const char * prop,
                                        const char * env_name,
                                        std::string * out_value = nullptr) {
    const std::string val = android_prop_get(prop);
    if (out_value) {
        *out_value = val;
    }
    return android_apply_prop_override_value(guard, env_name, val);
}

// One-time process-init helper: set `env_name` to `value` when `enabled` and
// `value` is non-empty, otherwise unset `env_name`.
inline void android_set_or_unset_env(const char * env_name, bool enabled, const char * value) {
    if (!env_name || *env_name == '\0') {
        return;
    }
    if (enabled && value && *value != '\0') {
        ::setenv(env_name, value, 1);
    } else {
        ::unsetenv(env_name);
    }
}

// One-time process-init bridge: mirror a pre-read property string into a
// process environment variable (setting it when non-empty, unsetting otherwise).
inline std::string android_bridge_prop_value_to_env(const char * env_name, const std::string & val) {
    android_set_or_unset_env(env_name, !val.empty(), val.c_str());
    return val;
}

// One-time process-init bridge: mirror an Android system property into a
// process environment variable (setting it when non-empty, unsetting otherwise)
// and return the raw property string.
inline std::string android_bridge_prop_to_env(const char * prop, const char * env_name) {
    return android_bridge_prop_value_to_env(env_name, android_prop_get(prop));
}

// One-time process-init helper for KMP_AFFINITY on Android:
// Heterogeneous big.LITTLE Android SoCs (e.g. SM8250, SM8850, SM8850P) can
// abort inside libomp's __kmp_aux_affinity_initialize during topology probing.
// Defaults KMP_AFFINITY=disabled on all Android devices unless explicitly
// overridden via `debug.mobiinfer.kmp_affinity` (or a pre-existing non-empty
// KMP_AFFINITY env value). Passing "unset" clears KMP_AFFINITY.
inline std::string android_apply_kmp_affinity_init_value(const std::string & prop_value) {
    if (!prop_value.empty()) {
        if (prop_value == "unset") {
            ::unsetenv("KMP_AFFINITY");
            return "(unset)";
        }
        ::setenv("KMP_AFFINITY", prop_value.c_str(), 1);
        return prop_value;
    }
    const char * existing = android_env_get("KMP_AFFINITY");
    if (existing != nullptr && *existing != '\0') {
        return std::string(existing);
    }
    ::setenv("KMP_AFFINITY", "disabled", 1);
    return "disabled";
}

// Default active OpenMP barrier blocktime (ms) for pure-CPU inference on Android.
// 20 ms keeps worker threads hot across ~400 intra-graph barriers (~20-100 us
// apart) while capping idle tail spin to 20 ms (10x shorter than libomp's 200 ms).
constexpr int kAndroidCpuActiveKmpBlocktimeMs = 20;

struct AndroidKmpBlocktimeInitPolicy {
    std::string blocktime_env;
    int         blocktime_ms = 0;
    bool        set_passive_wait_policy = false;
    bool        explicit_override = false;
};

// Resolve process-init OpenMP wait policy from `debug.mobiinfer.kmp_blocktime`.
// When unset: default KMP_BLOCKTIME="0" WITHOUT OMP_WAIT_POLICY=PASSIVE so
// HTP+MoE/Vulkan/idle threads stay at 0 ms (zero spin, zero I/O starvation),
// while pure-CPU compute scopes and poll>0 threadpools can dynamically engage
// bounded barrier spinning via kmp_set_blocktime().
// When explicitly overridden to "0": keep strict passive mode (PASSIVE).
inline AndroidKmpBlocktimeInitPolicy android_resolve_kmp_blocktime_init_policy(
        const std::string & prop_value) {
    AndroidKmpBlocktimeInitPolicy pol;
    if (!prop_value.empty()) {
        pol.explicit_override = true;
        pol.blocktime_env = prop_value;
        pol.blocktime_ms = android_prop_parse_int(prop_value, 0, /*allow_zero=*/true);
        pol.set_passive_wait_policy = (prop_value == "0");
        return pol;
    }
    pol.blocktime_env = "0";
    pol.blocktime_ms = 0;
    pol.set_passive_wait_policy = false;
    return pol;
}

// One-time process-init helper for KMP_BLOCKTIME / OMP_WAIT_POLICY on Android.
inline AndroidKmpBlocktimeInitPolicy android_apply_kmp_blocktime_init_value(
        const std::string & prop_value) {
    const auto pol = android_resolve_kmp_blocktime_init_policy(prop_value);
    ::setenv("KMP_BLOCKTIME", pol.blocktime_env.c_str(), 1);
    if (pol.set_passive_wait_policy) {
        ::setenv("OMP_WAIT_POLICY", "PASSIVE", 1);
    }
    return pol;
}

// Pure decision helper for Dense embedded-server CPU threadpool configuration.
struct AndroidDenseCpuThreadPolicy {
    int      n_threads = 4;
    uint32_t poll = 0;
    bool     pin_non_prime = true;
};

inline AndroidDenseCpuThreadPolicy android_resolve_dense_cpu_thread_policy(
        const std::string & backend_code,
        const std::string & cpu_poll_prop) {
    const bool is_cpu_dense = (backend_code == "cpu");
    const int default_poll = is_cpu_dense ? 50 : 0;
    const int parsed = android_prop_parse_int(cpu_poll_prop, default_poll, /*allow_zero=*/true);
    const int clamped = parsed < 0 ? 0 : (parsed > 100 ? 100 : parsed);
    AndroidDenseCpuThreadPolicy pol;
    pol.n_threads = 4;
    pol.poll = static_cast<uint32_t>(clamped);
    // Never exclude Prime cores on pure-CPU inference (measured -8.5% to -17.9%
    // regression); retain non-prime pinning only for HTP/Vulkan co-resident threads.
    pol.pin_non_prime = !is_cpu_dense;
    return pol;
}

// RAII guard that activates bounded OpenMP barrier spin-wait for the duration
// of a pure-CPU compute call and restores the prior/idle blocktime (0 ms by
// default) on scope exit so idle periods incur zero continuous CPU spin.
class ScopedOpenmpBlocktime {
public:
    using SetFn = void (*)(int);
    using GetFn = int (*)();

    ScopedOpenmpBlocktime(bool active,
                          int active_ms,
                          int restore_ms,
                          SetFn set_fn,
                          GetFn get_fn = nullptr) noexcept
        : set_fn_(set_fn) {
        if (!active || !set_fn_ || active_ms <= restore_ms) {
            return;
        }
        prev_ms_ = get_fn ? get_fn() : restore_ms;
        if (prev_ms_ < 0) {
            prev_ms_ = restore_ms;
        }
        if (prev_ms_ != active_ms) {
            set_fn_(active_ms);
            engaged_ = true;
        }
    }

    ~ScopedOpenmpBlocktime() noexcept {
        if (engaged_ && set_fn_) {
            set_fn_(prev_ms_);
        }
    }

    ScopedOpenmpBlocktime(const ScopedOpenmpBlocktime &) = delete;
    ScopedOpenmpBlocktime & operator=(const ScopedOpenmpBlocktime &) = delete;

    bool engaged() const noexcept { return engaged_; }

private:
    SetFn set_fn_  = nullptr;
    int   prev_ms_ = 0;
    bool  engaged_ = false;
};

// Merge a semicolon-delimited search path (such as ADSP_LIBRARY_PATH) cleanly:
//   - Always places `prepend_dir` first (when non-empty) so skel discovery
//     finds the app's nativeLibraryDir as the primary entry.
//   - Preserves existing unique entries in order.
//   - Appends unique default fallback directories at the tail.
inline std::string android_merge_search_path(
        const std::string & prepend_dir,
        const std::string & existing_path,
        const std::vector<std::string> & default_fallbacks = {
            "/vendor/lib/rfsa/adsp",
            "/system/lib/rfsa/adsp",
            "/system/vendor/lib/rfsa/adsp",
        }) {
    auto trim = [](const std::string & s) -> std::string {
        size_t b = 0;
        size_t e = s.size();
        while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
        while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
        return s.substr(b, e - b);
    };

    std::vector<std::string> entries;
    auto push_unique = [&](const std::string & raw) {
        const std::string t = trim(raw);
        if (t.empty()) {
            return;
        }
        for (const auto & cur : entries) {
            if (cur == t) {
                return;
            }
        }
        entries.push_back(t);
    };

    push_unique(prepend_dir);

    size_t pos = 0;
    while (pos < existing_path.size()) {
        const size_t sep = existing_path.find(';', pos);
        if (sep == std::string::npos) {
            push_unique(existing_path.substr(pos));
            break;
        }
        push_unique(existing_path.substr(pos, sep - pos));
        pos = sep + 1;
    }

    for (const auto & fallback : default_fallbacks) {
        push_unique(fallback);
    }

    std::string out;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) {
            out.push_back(';');
        }
        out += entries[i];
    }
    return out;
}

// Idempotently update process ADSP_LIBRARY_PATH so co-resident engines
// (LlamaEngine and ImageEngine) never clobber each other's search entries.
inline std::string android_ensure_adsp_library_path(const char * prepend_dir) {
    const std::string prepend = (prepend_dir && *prepend_dir) ? std::string(prepend_dir) : std::string();
    const std::string existing = android_env_get_string("ADSP_LIBRARY_PATH");
    const std::string merged = android_merge_search_path(prepend, existing);
    if (!merged.empty() && merged != existing) {
        ::setenv("ADSP_LIBRARY_PATH", merged.c_str(), 1);
    }
    return merged;
}

} // namespace mobiinfer
