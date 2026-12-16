#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>

#ifdef __ANDROID__
#include <dlfcn.h>
#endif

// Mirrors Android NDK <android/thermal.h> AThermalStatus (API 30+).
enum server_thermal_status : int {
    SERVER_THERMAL_STATUS_ERROR     = -1,
    SERVER_THERMAL_STATUS_NONE      = 0,
    SERVER_THERMAL_STATUS_LIGHT     = 1,
    SERVER_THERMAL_STATUS_MODERATE  = 2,
    SERVER_THERMAL_STATUS_SEVERE    = 3,
    SERVER_THERMAL_STATUS_CRITICAL  = 4,
    SERVER_THERMAL_STATUS_EMERGENCY = 5,
    SERVER_THERMAL_STATUS_SHUTDOWN  = 6,
};

struct server_thermal_guard_config {
#ifdef __ANDROID__
    bool    enabled              = true;
#else
    bool    enabled              = false;
#endif
    int32_t min_prompt_tokens    = 8192;
    int64_t poll_interval_ms     = 2000;
    int64_t severe_base_pause_ms = 2000;
    int64_t severe_step_pause_ms = 1000;
    int64_t severe_max_pause_ms  = 6000;
    int64_t critical_pause_ms    = 6000;
    int64_t critical_max_pause_ms = 8000;
    int64_t slice_ms             = 100;

    static server_thermal_guard_config from_env() {
        server_thermal_guard_config cfg;
        if (const char * v = std::getenv("LLAMA_THERMAL_GUARD"); v && *v) {
            if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0) {
                cfg.enabled = false;
            } else if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0) {
                cfg.enabled = true;
            }
        }
        if (const char * v = std::getenv("LLAMA_THERMAL_GUARD_MIN_TOKENS"); v && *v) {
            char * end = nullptr;
            const long parsed = std::strtol(v, &end, 10);
            if (end != v && parsed >= 0) {
                cfg.min_prompt_tokens = static_cast<int32_t>(std::min<long>(parsed, 1L << 30));
            }
        }
        if (const char * v = std::getenv("LLAMA_THERMAL_GUARD_POLL_MS"); v && *v) {
            char * end = nullptr;
            const long long parsed = std::strtoll(v, &end, 10);
            if (end != v && parsed >= 0) {
                cfg.poll_interval_ms = static_cast<int64_t>(std::min<long long>(parsed, 60000LL));
            }
        }
        return cfg;
    }
};

// Dynamic loader for Android NDK AThermalManager (API 30+) via libandroid.so so builds
// targeting minSdk < 30 link cleanly and safely no-op on older APIs or non-Android hosts.
class server_android_thermal_probe {
public:
    server_android_thermal_probe() = default;

    ~server_android_thermal_probe() {
        release();
    }

    server_android_thermal_probe(const server_android_thermal_probe &) = delete;
    server_android_thermal_probe & operator=(const server_android_thermal_probe &) = delete;

    bool is_available() {
#ifdef __ANDROID__
        if (!initialized_) {
            init_once();
        }
        return mgr_ != nullptr && fn_get_status_ != nullptr;
#else
        return false;
#endif
    }

    int read_status() {
#ifdef __ANDROID__
        if (!initialized_) {
            init_once();
        }
        if (!mgr_ || !fn_get_status_) {
            return SERVER_THERMAL_STATUS_NONE;
        }
        return fn_get_status_(mgr_);
#else
        return SERVER_THERMAL_STATUS_NONE;
#endif
    }

private:
#ifdef __ANDROID__
    struct AThermalManager;
    using fn_acquire_t    = AThermalManager * (*)(void);
    using fn_release_t    = void (*)(AThermalManager *);
    using fn_get_status_t = int (*)(AThermalManager *);

    void init_once() {
        initialized_ = true;
        lib_ = dlopen("libandroid.so", RTLD_LAZY | RTLD_LOCAL);
        if (!lib_) {
            return;
        }
        auto fn_acquire = reinterpret_cast<fn_acquire_t>(dlsym(lib_, "AThermal_acquireManager"));
        fn_release_     = reinterpret_cast<fn_release_t>(dlsym(lib_, "AThermal_releaseManager"));
        fn_get_status_  = reinterpret_cast<fn_get_status_t>(dlsym(lib_, "AThermal_getCurrentThermalStatus"));
        if (!fn_acquire || !fn_release_ || !fn_get_status_) {
            release();
            return;
        }
        mgr_ = fn_acquire();
        if (!mgr_) {
            release();
        }
    }

    void release() {
        if (mgr_ && fn_release_) {
            fn_release_(mgr_);
        }
        mgr_           = nullptr;
        fn_release_    = nullptr;
        fn_get_status_ = nullptr;
        if (lib_) {
            dlclose(lib_);
            lib_ = nullptr;
        }
    }

    bool              initialized_   = false;
    void *            lib_           = nullptr;
    AThermalManager * mgr_           = nullptr;
    fn_release_t      fn_release_    = nullptr;
    fn_get_status_t   fn_get_status_ = nullptr;
#else
    void release() {}
#endif
};

// Inter-chunk thermal pacing guard for long-context prefill (e.g. 128K-1M on mobile).
// 100% lossless: only inserts interruptible cooldown slices between prefill chunks when
// thermal status reaches SEVERE (>= 3), adding zero overhead on short or cool prompts.
class server_thermal_guard {
public:
    using status_fn_t     = std::function<int(void)>;
    using now_ms_fn_t     = std::function<int64_t(void)>;
    using wait_slice_fn_t = std::function<bool(int64_t)>;
    using pre_pause_fn_t  = std::function<void(void)>;

    struct pace_result {
        bool    polled        = false;
        bool    first_poll    = false;
        bool    probe_ok      = false;
        bool    paused        = false;
        bool    interrupted   = false;
        int     status        = SERVER_THERMAL_STATUS_NONE;
        int     severe_streak = 0;
        int64_t paused_ms     = 0;
    };

    explicit server_thermal_guard(
            server_thermal_guard_config cfg = server_thermal_guard_config::from_env(),
            status_fn_t status_fn = nullptr,
            now_ms_fn_t now_ms_fn = nullptr) :
        cfg_(cfg),
        status_fn_(std::move(status_fn)),
        now_ms_fn_(std::move(now_ms_fn)) {}

    void reset_streak() {
        severe_streak_ = 0;
    }

    int severe_streak() const {
        return severe_streak_;
    }

    uint64_t total_pauses() const {
        return total_pauses_;
    }

    int64_t total_paused_ms() const {
        return total_paused_ms_;
    }

    const server_thermal_guard_config & config() const {
        return cfg_;
    }

    pace_result maybe_pace(
            int32_t prompt_tokens_processed,
            const wait_slice_fn_t & wait_slice_fn,
            const pre_pause_fn_t  & pre_pause_fn = nullptr) {
        pace_result res;
        res.status        = last_status_;
        res.severe_streak = severe_streak_;

        if (!cfg_.enabled || prompt_tokens_processed < cfg_.min_prompt_tokens) {
            return res;
        }

        const int64_t now_ms = read_now_ms();
        if (has_polled_ && cfg_.poll_interval_ms > 0 && (now_ms - last_poll_ms_) < cfg_.poll_interval_ms) {
            return res;
        }

        const bool first_poll = !has_polled_;
        has_polled_   = true;
        last_poll_ms_ = now_ms;
        res.polled     = true;
        res.first_poll = first_poll;

        const int status = read_status();
        res.probe_ok     = status_fn_ ? true : android_probe_.is_available();
        last_status_     = status;
        res.status       = status;

        if (status < SERVER_THERMAL_STATUS_SEVERE) {
            severe_streak_    = 0;
            res.severe_streak = 0;
            return res;
        }

        ++severe_streak_;
        res.severe_streak = severe_streak_;

        int64_t target_ms = 0;
        if (status == SERVER_THERMAL_STATUS_SEVERE) {
            const int64_t base = std::max<int64_t>(0, cfg_.severe_base_pause_ms);
            const int64_t step = std::max<int64_t>(0, cfg_.severe_step_pause_ms);
            const int64_t cap  = std::max<int64_t>(base, cfg_.severe_max_pause_ms);
            target_ms = std::min<int64_t>(cap, base + static_cast<int64_t>(severe_streak_ - 1) * step);
        } else {
            const int64_t base = std::max<int64_t>(0, cfg_.critical_pause_ms);
            const int64_t cap  = std::max<int64_t>(base, cfg_.critical_max_pause_ms);
            const int64_t extra = static_cast<int64_t>(status - SERVER_THERMAL_STATUS_CRITICAL) * 1000;
            target_ms = std::min<int64_t>(cap, base + extra);
        }

        if (target_ms <= 0 || !wait_slice_fn) {
            return res;
        }

        if (pre_pause_fn) {
            pre_pause_fn();
        }

        const int64_t slice_ms = std::max<int64_t>(1, cfg_.slice_ms);
        int64_t remaining      = target_ms;
        int64_t elapsed        = 0;
        bool    interrupted    = false;

        while (remaining > 0) {
            const int64_t step = std::min<int64_t>(remaining, slice_ms);
            const int64_t t0   = read_now_ms();
            const bool stopped = wait_slice_fn(step);
            const int64_t t1   = read_now_ms();
            elapsed += (t1 > t0) ? (t1 - t0) : (stopped ? 0 : step);
            remaining -= step;
            if (stopped) {
                interrupted = true;
                break;
            }
        }

        last_poll_ms_     = read_now_ms();
        res.paused        = true;
        res.interrupted   = interrupted;
        res.paused_ms     = elapsed;
        ++total_pauses_;
        total_paused_ms_ += elapsed;
        return res;
    }

private:
    int read_status() {
        if (status_fn_) {
            return status_fn_();
        }
        return android_probe_.read_status();
    }

    int64_t read_now_ms() const {
        if (now_ms_fn_) {
            return now_ms_fn_();
        }
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    server_thermal_guard_config  cfg_;
    status_fn_t                  status_fn_;
    now_ms_fn_t                  now_ms_fn_;
    server_android_thermal_probe android_probe_;

    bool     has_polled_      = false;
    int64_t  last_poll_ms_    = 0;
    int      last_status_     = SERVER_THERMAL_STATUS_NONE;
    int      severe_streak_   = 0;
    uint64_t total_pauses_    = 0;
    int64_t  total_paused_ms_ = 0;
};
