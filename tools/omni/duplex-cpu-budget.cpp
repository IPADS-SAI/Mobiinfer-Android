#include "duplex-cpu-budget.h"

#include "common/common-runtime-config.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <string>

#if defined(__linux__)
#include <sched.h>
#endif

namespace omni::duplex_cpu {

static int read_limit(const char * value, int fallback) {
    int limit = 0;
    for (const char * digit = value; digit && *digit; ++digit) {
        if (*digit < '0' || *digit > '9') {
            return fallback;
        }
        limit = limit * 10 + (*digit - '0');
        if (limit > GGML_MAX_N_THREADS) {
            return fallback;
        }
    }
    return limit > 0 ? limit : fallback;
}

options parse_options(const char * affinity, const char * tts_threads, const char * vocoder_threads) {
    options result;
    std::string value = affinity ? affinity : "";
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (value == "force") {
        result.policy = options::mode::force;
    } else if (value != "1" && value != "true" && value != "on" && value != "yes") {
        result.policy = options::mode::disabled;
    }
    result.tts_limit = read_limit(tts_threads, result.tts_limit);
    result.vocoder_limit = read_limit(vocoder_threads, result.vocoder_limit);
    return result;
}

budget plan(const std::vector<core> & allowed, bool android, const options & config) {
    const bool forced = config.policy == options::mode::force;
    if (config.policy == options::mode::disabled || (!android && !forced)) {
        return {};
    }

    std::vector<core> ranked;
    std::array<bool, GGML_MAX_N_THREADS> seen{};
    for (const auto & cpu : allowed) {
        if (cpu.id < 0 || cpu.id >= GGML_MAX_N_THREADS || seen[cpu.id]) {
            continue;
        }
        seen[cpu.id] = true;
        ranked.push_back(cpu);
    }

    const int count = static_cast<int>(ranked.size());
    if (count < (forced ? 4 : 6)) {
        return {};
    }
    if (std::any_of(ranked.begin(), ranked.end(), [](const core & cpu) { return cpu.max_khz <= 0; })) {
        if (!forced) {
            return {};
        }
        for (auto & cpu : ranked) {
            cpu.max_khz = 0;
        }
    }

    std::sort(ranked.begin(), ranked.end(), [](const core & a, const core & b) {
        return a.max_khz == b.max_khz ? a.id > b.id : a.max_khz > b.max_khz;
    });

    // A top tier of at most two cores is the prime cluster. On wider
    // top tiers, leave one fast core for dispatch and one slow core for
    // foreground work without relegating both speech stages to slow CPUs.
    const bool two_primes = ranked[0].max_khz == ranked[1].max_khz &&
                            ranked[1].max_khz > ranked[2].max_khz;
    const int begin = two_primes ? 2 : 1;
    int end = two_primes ? count : count - 1;

    // Keep both pools on the fastest remaining tier when it can serve
    // both stages. Small performance tiers can fall back to slower cores.
    int fast_end = begin + 1;
    while (fast_end < end && ranked[fast_end].max_khz == ranked[begin].max_khz) {
        ++fast_end;
    }
    if (fast_end - begin >= 2) {
        end = fast_end;
    }

    budget result;
    const int available = end - begin;
    const int tts_limit = std::clamp(config.tts_limit, 1, available - 1);
    const int voc_limit = std::clamp(config.vocoder_limit, 1, available - 1);
    const int tts_share = std::max((available + 1) / 2, available - voc_limit);
    result.tts.threads = std::min(tts_limit, tts_share);
    result.vocoder.threads = std::min(voc_limit, available - result.tts.threads);
    for (int i = begin; i < begin + result.tts.threads; ++i) {
        result.tts.cpumask[ranked[i].id] = true;
    }
    for (int i = begin + result.tts.threads; i < begin + result.tts.threads + result.vocoder.threads; ++i) {
        result.vocoder.cpumask[ranked[i].id] = true;
    }
    return result;
}

budget detect() {
    return detect(parse_options(common_runtime_config::raw_env("OMNI_DUPLEX_CPU_AFFINITY"),
                                common_runtime_config::raw_env("OMNI_DUPLEX_TTS_THREADS"),
                                common_runtime_config::raw_env("OMNI_DUPLEX_VOCODER_THREADS")));
}

budget detect(const options & config) {
#if defined(__linux__)
#if defined(__ANDROID__)
    constexpr bool android = true;
#else
    constexpr bool android = false;
#endif
    if (config.policy == options::mode::disabled || (!android && config.policy != options::mode::force)) {
        return {};
    }

    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return {};
    }
    std::vector<core> cores;
    for (int id = 0; id < std::min<int>(CPU_SETSIZE, GGML_MAX_N_THREADS); ++id) {
        if (CPU_ISSET(id, &allowed)) {
            long max_khz = 0;
            std::ifstream freq("/sys/devices/system/cpu/cpu" + std::to_string(id) + "/cpufreq/cpuinfo_max_freq");
            freq >> max_khz;
            cores.push_back({id, max_khz});
        }
    }
    return plan(cores, android, config);
#else
    (void) config;
    return {};
#endif
}

ggml_threadpool_t make_pool(const stage & allocation, uint32_t poll) {
    if (allocation.threads <= 0) {
        return nullptr;
    }
    auto params = ggml_threadpool_params_default(allocation.threads);
    std::copy(allocation.cpumask.begin(), allocation.cpumask.end(), params.cpumask);
    params.strict_cpu = true;
    params.poll = poll;
    return ggml_threadpool_new_scoped(&params);
}

} // namespace omni::duplex_cpu
