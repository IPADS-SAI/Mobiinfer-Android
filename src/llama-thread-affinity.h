#pragma once

//
// Unified non-prime CPU affinity, thread naming, and nice priority helpers.
//
// On heterogeneous mobile SoCs (e.g., 6+2 or 1+3+4 big.LITTLE / Snapdragon),
// pinning inference dispatch and background I/O / prefetch / madvise worker
// threads off the highest-frequency prime cores prevents background LLM work
// from preempting foreground UI rendering and co-resident applications.
//
// Cross-platform: all helpers degrade cleanly to zero-warning no-ops on
// non-Linux platforms (macOS, Windows).
//

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

enum class llama_worker_class {
    inference,      // Main inference/dispatch thread: non-prime pinned, nice unchanged (0)
    background_io,  // Background UFS/mmap/madvise/KV/MoE I/O threads: non-prime pinned, nice +4 on Android
};

// Pure helper: classify CPUs whose max frequency is strictly below the SoC's
// peak frequency as non-prime. Requires every configured CPU [0, n_cpus) to
// report a positive frequency so transiently offline prime cores at startup
// can never misclassify the SoC as homogeneous.
// Returns the number of non-prime CPUs (0 if homogeneous or incomplete).
inline int llama_classify_non_prime_freqs(
        const long * freqs,
        int          n_cpus,
        bool *       out_non_prime) {
    if (freqs == nullptr || out_non_prime == nullptr || n_cpus < 6) {
        return 0;
    }
    long max_freq = 0;
    for (int c = 0; c < n_cpus; ++c) {
        out_non_prime[c] = false;
        if (freqs[c] <= 0) {
            return 0;
        }
        if (freqs[c] > max_freq) {
            max_freq = freqs[c];
        }
    }
    if (max_freq <= 0) {
        return 0;
    }
    int count = 0;
    for (int c = 0; c < n_cpus; ++c) {
        if (freqs[c] < max_freq) {
            out_non_prime[c] = true;
            ++count;
        }
    }
    return count;
}

// Pure helper: identify the lowest-frequency cluster when a heterogeneous SoC has
// at least 4 cores in the lowest tier and at least 4 higher-frequency compute cores
// (e.g. Dimensity 8400 4x2.1GHz + 3x3.0GHz + 1x3.25GHz all-big-core layout).
// On CPU-compute devices without an NPU, pinning MoE flash I/O & prefetch threads
// to the lower-frequency cluster keeps the 4 fast compute cores completely uncontended.
inline int llama_classify_low_tier_io_freqs(
        const long * freqs,
        int          n_cpus,
        bool *       out_low_tier) {
    if (freqs == nullptr || out_low_tier == nullptr || n_cpus < 8) {
        return 0;
    }
    long min_freq = 0;
    long max_freq = 0;
    for (int c = 0; c < n_cpus; ++c) {
        out_low_tier[c] = false;
        if (freqs[c] <= 0) {
            return 0;
        }
        if (c == 0 || freqs[c] < min_freq) min_freq = freqs[c];
        if (c == 0 || freqs[c] > max_freq) max_freq = freqs[c];
    }
    if (max_freq <= min_freq) {
        return 0;
    }
    int low_count = 0;
    int fast_count = 0;
    for (int c = 0; c < n_cpus; ++c) {
        if (freqs[c] == min_freq) {
            out_low_tier[c] = true;
            ++low_count;
        } else {
            ++fast_count;
        }
    }
    if (low_count < 4 || fast_count < 4) {
        for (int c = 0; c < n_cpus; ++c) out_low_tier[c] = false;
        return 0;
    }
    return low_count;
}

inline bool llama_affinity_env_is_false(const char * val) {
    if (!val || !*val) {
        return false;
    }
    std::string s(val);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return (char) std::tolower(c);
    });
    return s == "0" || s == "false" || s == "off" || s == "no";
}

inline const char * llama_affinity_getenv(const char * name) {
    return (name && *name) ? std::getenv(name) : nullptr;
}

// Whether non-prime core pinning is active:
//   - Android: enabled by default unless LLAMA_MOE_PIN_NON_PRIME=0/false/off/no.
//   - Non-Android Linux: opt-in via LLAMA_MOE_PIN_NON_PRIME=1 (or any non-false value).
inline bool llama_pin_non_prime_enabled() {
    const char * env = llama_affinity_getenv("LLAMA_MOE_PIN_NON_PRIME");
    const bool explicitly_off = llama_affinity_env_is_false(env);
#if defined(__ANDROID__)
    return !explicitly_off;
#else
    return env && *env && !explicitly_off;
#endif
}

// Resolve background I/O worker nice priority from LLAMA_MOE_IO_NICE
// (default 0; clamped to [0, 19]).
inline int llama_io_worker_nice_value(int default_android_nice = 0) {
    const char * nice_env = llama_affinity_getenv("LLAMA_MOE_IO_NICE");
    int nice_val = 0;
    if (nice_env && *nice_env) {
        char * end = nullptr;
        const long parsed = std::strtol(nice_env, &end, 10);
        if (end != nice_env) {
            nice_val = (int) std::max<long>(0l, std::min<long>(parsed, 19l));
        }
    } else {
#if defined(__ANDROID__)
        nice_val = std::max(0, std::min(default_android_nice, 19));
#else
        (void) default_android_nice;
        nice_val = 0;
#endif
    }
    return nice_val;
}

// Set the calling thread's OS name (safely truncated to Linux's 15-char limit).
inline void llama_set_current_thread_name(const char * thread_name) {
#if defined(__linux__)
    if (!thread_name || !*thread_name) {
        return;
    }
    char buf[16];
    const size_t n = std::min<size_t>(std::strlen(thread_name), sizeof(buf) - 1);
    std::memcpy(buf, thread_name, n);
    buf[n] = '\0';
    (void) pthread_setname_np(pthread_self(), buf);
#else
    (void) thread_name;
#endif
}

#if defined(__linux__)

struct llama_non_prime_topology {
    static constexpr int kMaxCpus = 64;

    bool      cpumask[kMaxCpus] = { false };
    cpu_set_t mask;
    int       non_prime_count   = 0;
    int       total_cpus        = 0;

    llama_non_prime_topology() {
        CPU_ZERO(&mask);
        const long conf_cpus = sysconf(_SC_NPROCESSORS_CONF);
        if (conf_cpus < 6 || conf_cpus > kMaxCpus || conf_cpus > CPU_SETSIZE) {
            return;
        }
        long freqs[kMaxCpus] = { 0 };
        for (int c = 0; c < (int) conf_cpus; ++c) {
            char path[128];
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            FILE * fp = std::fopen(path, "rb");
            if (!fp) {
                return;
            }
            long f = 0;
            const bool ok = (std::fscanf(fp, "%ld", &f) == 1 && f > 0);
            std::fclose(fp);
            if (!ok) {
                return;
            }
            freqs[c] = f;
        }
        non_prime_count = llama_classify_non_prime_freqs(freqs, (int) conf_cpus, cpumask);
        if (non_prime_count > 0) {
            total_cpus = (int) conf_cpus;
            for (int c = 0; c < total_cpus; ++c) {
                if (cpumask[c]) {
                    CPU_SET(c, &mask);
                }
            }
        }
    }
};

inline const llama_non_prime_topology & llama_get_non_prime_topology() {
    static const llama_non_prime_topology topo;
    return topo;
}

struct llama_low_tier_io_topology {
    static constexpr int kMaxCpus = 64;

    cpu_set_t mask;
    int       low_tier_count = 0;

    llama_low_tier_io_topology() {
        CPU_ZERO(&mask);
        const long conf_cpus = sysconf(_SC_NPROCESSORS_CONF);
        if (conf_cpus < 8 || conf_cpus > kMaxCpus || conf_cpus > CPU_SETSIZE) {
            return;
        }
        long freqs[kMaxCpus] = { 0 };
        for (int c = 0; c < (int) conf_cpus; ++c) {
            char path[128];
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            FILE * fp = std::fopen(path, "rb");
            if (!fp) {
                return;
            }
            long f = 0;
            const bool ok = (std::fscanf(fp, "%ld", &f) == 1 && f > 0);
            std::fclose(fp);
            if (!ok) {
                return;
            }
            freqs[c] = f;
        }
        bool is_low[kMaxCpus] = { false };
        low_tier_count = llama_classify_low_tier_io_freqs(freqs, (int) conf_cpus, is_low);
        if (low_tier_count > 0) {
            for (int c = 0; c < (int) conf_cpus; ++c) {
                if (is_low[c]) {
                    CPU_SET(c, &mask);
                }
            }
        }
    }
};

inline const llama_low_tier_io_topology & llama_get_low_tier_io_topology() {
    static const llama_low_tier_io_topology topo;
    return topo;
}

inline bool llama_io_cpumask_is_legacy() {
    const char * env = llama_affinity_getenv("LLAMA_MOE_IO_CPUMASK");
    if (!env || !*env) {
        return false;
    }
    std::string s(env);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return (char) std::tolower(c);
    });
    return s == "legacy" || s == "perf" || s == "0" || s == "off";
}

// Parse explicit hex CPU mask from LLAMA_MOE_IO_CPUMASK (e.g. "0x0f" or "0f").
// Returns >0 (pinned CPU count) if applied, 0 if unset/invalid/legacy.
inline int llama_pin_current_thread_io_cpumask_env() {
    const char * env = llama_affinity_getenv("LLAMA_MOE_IO_CPUMASK");
    if (!env || !*env || llama_io_cpumask_is_legacy()) {
        return 0;
    }
    char * end = nullptr;
    const unsigned long long bits = std::strtoull(env, &end, 16);
    if (end == env || bits == 0) {
        return 0;
    }
    cpu_set_t req;
    CPU_ZERO(&req);
    const long conf_cpus = sysconf(_SC_NPROCESSORS_CONF);
    const int limit = std::min<int>(conf_cpus > 0 ? (int) conf_cpus : 64, std::min<int>(64, (int) CPU_SETSIZE));
    for (int c = 0; c < limit; ++c) {
        if ((bits >> c) & 1ULL) {
            CPU_SET(c, &req);
        }
    }
    if (CPU_COUNT(&req) == 0) {
        return 0;
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        cpu_set_t effective;
        CPU_ZERO(&effective);
        CPU_AND(&effective, &req, &allowed);
        if (CPU_COUNT(&effective) > 0) {
            if (sched_setaffinity(0, sizeof(effective), &effective) == 0) {
                return CPU_COUNT(&effective);
            }
        }
    }
    if (sched_setaffinity(0, sizeof(req), &req) == 0) {
        return CPU_COUNT(&req);
    }
    return 0;
}

inline int llama_pin_current_thread_low_tier_io_if(bool enabled, int min_required = 4) {
    if (!enabled) {
        return 0;
    }
    const auto & topo = llama_get_low_tier_io_topology();
    if (topo.low_tier_count < min_required) {
        return 0;
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return 0;
    }
    cpu_set_t effective;
    CPU_ZERO(&effective);
    CPU_AND(&effective, &topo.mask, &allowed);
    const int eff_count = CPU_COUNT(&effective);
    if (eff_count < min_required) {
        return 0;
    }
    if (sched_setaffinity(0, sizeof(effective), &effective) != 0) {
        return 0;
    }
    return eff_count;
}

#endif // defined(__linux__)

// Intersect detected non-prime CPUs with the calling thread's current
// sched_getaffinity() mask and (when existing_mask_valid is true) with
// out_mask[0..max_cpus). Writes the intersected mask into out_mask only when
// at least min_required CPUs survive; returns the surviving CPU count (or 0).
inline int llama_intersect_non_prime_cpumask(
        bool * out_mask,
        int    max_cpus,
        bool   existing_mask_valid = false,
        int    min_required        = 4) {
#if defined(__linux__)
    if (!out_mask || max_cpus <= 0 || !llama_pin_non_prime_enabled()) {
        return 0;
    }
    const auto & topo = llama_get_non_prime_topology();
    if (topo.non_prime_count < min_required) {
        return 0;
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return 0;
    }
    cpu_set_t effective;
    CPU_ZERO(&effective);
    CPU_AND(&effective, &topo.mask, &allowed);

    const int limit = std::min(max_cpus, std::min(llama_non_prime_topology::kMaxCpus, (int) CPU_SETSIZE));
    bool merged[llama_non_prime_topology::kMaxCpus] = { false };
    int merged_count = 0;
    for (int i = 0; i < limit; ++i) {
        if (CPU_ISSET(i, &effective) && (!existing_mask_valid || out_mask[i])) {
            merged[i] = true;
            ++merged_count;
        }
    }
    if (merged_count < min_required) {
        return 0;
    }
    for (int i = 0; i < max_cpus; ++i) {
        out_mask[i] = (i < limit) ? merged[i] : false;
    }
    return merged_count;
#else
    (void) out_mask;
    (void) max_cpus;
    (void) existing_mask_valid;
    (void) min_required;
    return 0;
#endif
}

// Pin the calling thread to the intersection of detected non-prime CPUs and
// the thread's current sched_getaffinity() mask when `enabled` is true,
// requiring at least min_required surviving CPUs. Returns the number of
// effective non-prime CPUs pinned, or 0 if disabled, unsupported, or failed.
inline int llama_pin_current_thread_non_prime_if(bool enabled, int min_required = 4) {
#if defined(__linux__)
    if (!enabled) {
        return 0;
    }
    const auto & topo = llama_get_non_prime_topology();
    if (topo.non_prime_count < min_required) {
        return 0;
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return 0;
    }
    cpu_set_t effective;
    CPU_ZERO(&effective);
    CPU_AND(&effective, &topo.mask, &allowed);
    const int eff_count = CPU_COUNT(&effective);
    if (eff_count < min_required) {
        return 0;
    }
    if (sched_setaffinity(0, sizeof(effective), &effective) != 0) {
        return 0;
    }
    return eff_count;
#else
    (void) enabled;
    (void) min_required;
    return 0;
#endif
}

// Pin the calling thread to non-prime CPUs when LLAMA_MOE_PIN_NON_PRIME is active.
inline int llama_pin_current_thread_non_prime(int min_required = 4) {
    return llama_pin_current_thread_non_prime_if(llama_pin_non_prime_enabled(), min_required);
}

// Configure the calling worker thread's name, non-prime CPU affinity, and
// nice priority using explicit pre-resolved settings (e.g. from a per-instance
// env config snapshot).
// Returns the number of non-prime CPUs pinned (0 if affinity was unchanged).
inline int llama_configure_worker_thread_explicit(
        const char * thread_name,
        bool         pin_non_prime,
        int          io_nice) {
    llama_set_current_thread_name(thread_name);
    int pinned = 0;
#if defined(__linux__)
    pinned = llama_pin_current_thread_io_cpumask_env();
#if !defined(GGML_USE_HEXAGON)
    if (pinned == 0 && pin_non_prime && !llama_io_cpumask_is_legacy()) {
        pinned = llama_pin_current_thread_low_tier_io_if(true, 4);
    }
#endif
#endif
    if (pinned == 0) {
        pinned = llama_pin_current_thread_non_prime_if(pin_non_prime, 4);
    }
#if defined(__linux__)
    if (io_nice > 0) {
        const int nice_val = std::min(io_nice, 19);
        (void) setpriority(PRIO_PROCESS, 0, nice_val);
    }
#else
    (void) io_nice;
#endif
    return pinned;
}

// Configure the calling worker thread's name, non-prime CPU affinity, and
// nice priority according to its worker class.
// Returns the number of non-prime CPUs pinned (0 if affinity was unchanged).
inline int llama_configure_worker_thread(
        const char *       thread_name,
        llama_worker_class wclass = llama_worker_class::background_io) {
    const int nice_val = (wclass == llama_worker_class::background_io)
        ? llama_io_worker_nice_value(0)
        : 0;
    return llama_configure_worker_thread_explicit(
        thread_name, llama_pin_non_prime_enabled(), nice_val);
}

// Convenience overload formatting "<name_prefix>-<worker_index>" (e.g., "kv-io-0", "ple-madv-3").
inline int llama_configure_worker_thread(
        const char *       name_prefix,
        int                worker_index,
        llama_worker_class wclass = llama_worker_class::background_io) {
    char name_buf[32];
    if (name_prefix && *name_prefix) {
        const size_t prefix_len = std::min<size_t>(std::strlen(name_prefix), 15);
        std::memcpy(name_buf, name_prefix, prefix_len);
        std::snprintf(name_buf + prefix_len, sizeof(name_buf) - prefix_len, "-%d", worker_index);
    } else {
        name_buf[0] = '\0';
    }
    return llama_configure_worker_thread(name_buf, wclass);
}
