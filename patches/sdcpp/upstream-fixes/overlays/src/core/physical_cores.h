#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>

namespace sd_detail {

constexpr bool default_assume_no_smt() {
#if defined(__ANDROID__) && defined(__aarch64__)
    return true;
#else
    return false;
#endif
}

inline int32_t fallback_physical_cores(unsigned int logical_cores, bool assume_no_smt) {
    if (logical_cores == 0u) {
        return 4;
    }
    const unsigned int capped =
        std::min<unsigned int>(logical_cores, static_cast<unsigned int>(std::numeric_limits<int32_t>::max()));
    if (assume_no_smt || capped <= 4u) {
        return static_cast<int32_t>(capped);
    }
    return static_cast<int32_t>(capped / 2u);
}

// Enumerate unique non-empty thread_siblings masks under <sysfs_cpu_root>/cpu<N>/topology/thread_siblings.
// Tolerates offline CPU holes within [0, max(logical_hint, configured_hint)) so a hotplugged-off
// middle core does not truncate the count, while terminating immediately once past the hinted CPU
// range so restricted/unreadable sysfs paths incur only bounded open attempts.
inline int32_t count_linux_sysfs_physical_cores(const std::string& sysfs_cpu_root,
                                                unsigned int logical_hint,
                                                unsigned int configured_hint) {
    if (sysfs_cpu_root.empty()) {
        return 0;
    }
    constexpr uint32_t kMaxScanCpus = 4096u;
    const uint32_t min_scan = static_cast<uint32_t>(
        std::min<unsigned int>(std::max(logical_hint, configured_hint), kMaxScanCpus));

    std::unordered_set<std::string> siblings;
    for (uint32_t cpu = 0; cpu < kMaxScanCpus; ++cpu) {
        std::ifstream thread_siblings(sysfs_cpu_root + "/cpu" + std::to_string(cpu) + "/topology/thread_siblings");
        if (!thread_siblings.is_open()) {
            if (cpu >= min_scan) {
                break;  // past hinted CPUs and no more contiguous entries
            }
            continue;  // tolerate offline CPU holes within [0, min_scan)
        }
        std::string line;
        if (std::getline(thread_siblings, line)) {
            const size_t first = line.find_first_not_of(" \t\r\n");
            if (first != std::string::npos) {
                const size_t last = line.find_last_not_of(" \t\r\n");
                siblings.insert(line.substr(first, last - first + 1));
            }
        }
    }
    return static_cast<int32_t>(siblings.size());
}

inline int32_t resolve_linux_physical_cores(const std::string& sysfs_cpu_root,
                                            unsigned int logical_cores,
                                            unsigned int configured_cores,
                                            bool assume_no_smt) {
    const int32_t sysfs_cores =
        count_linux_sysfs_physical_cores(sysfs_cpu_root, logical_cores, configured_cores);
    if (sysfs_cores > 0) {
        return sysfs_cores;
    }
    return fallback_physical_cores(logical_cores, assume_no_smt);
}

}  // namespace sd_detail
