#pragma once

#include "android_env_guard.h"
#include "ggml/src/ggml-cpu/ggml-openmp-policy.h"

namespace mobiinfer {

// A millisecond covers the short barriers inside a dense CPU graph and
// bounds the spin tail when generation stops. Keep the TTS policy separate.
constexpr int kAndroidCpuActiveKmpBlocktimeMs = 1;
constexpr int kAndroidTtsActiveKmpBlocktimeMs = 20;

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
    android_set_or_unset_env("KMP_BLOCKTIME", true, pol.blocktime_env.c_str());
    if (pol.set_passive_wait_policy) {
        android_set_or_unset_env("OMP_WAIT_POLICY", true, "PASSIVE");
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
    // Keep barriers hot inside a graph with a short idle tail per worker.
    const int default_poll = is_cpu_dense ? 3 : 0; // 1 ms
    const int parsed = android_prop_parse_int(cpu_poll_prop, default_poll, /*allow_zero=*/true);
    const int clamped = parsed < 0 ? 0 : (parsed > 100 ? 100 : parsed);
    AndroidDenseCpuThreadPolicy pol;
    pol.n_threads = 4;
    pol.poll = static_cast<uint32_t>(clamped);
    // Co-resident backends keep the non-prime mask.
    pol.pin_non_prime = !is_cpu_dense;
    return pol;
}

inline bool android_openmp_can_spin(bool explicit_override, const char * wait_policy) {
    return !explicit_override && !ggml_openmp_wait_is_passive(wait_policy);
}

inline int android_worker_blocktime_ms(const AndroidDenseCpuThreadPolicy & policy,
                                       bool explicit_override, const char * wait_policy) {
    if (policy.pin_non_prime || !android_openmp_can_spin(explicit_override, wait_policy)) {
        return 0;
    }
    return ggml_openmp_poll_to_blocktime_ms(policy.poll);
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
        // Do not replace a nested guard or a pre-existing per-thread policy.
        if (prev_ms_ != restore_ms) {
            return;
        }
        set_fn_(active_ms);
        engaged_ = true;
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

} // namespace mobiinfer
