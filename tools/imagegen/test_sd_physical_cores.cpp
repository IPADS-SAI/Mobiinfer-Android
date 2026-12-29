// Host and Android unit tests for sdcpp's src/core/physical_cores.h.
// Verifies Android ARM64 non-SMT fallback, non-ARM64 SMT fallback preservation,
// Linux sysfs thread_siblings parsing, offline CPU hotplug gaps, EACCES/missing
// sysfs fallback, whitespace/empty-file hardening, and integer overflow bounds.

#include "core/physical_cores.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

#if defined(__ANDROID__) && defined(__aarch64__)
static_assert(sd_detail::default_assume_no_smt(),
              "Android ARM64 must assume no SMT in hardware_concurrency fallback");
#else
static_assert(!sd_detail::default_assume_no_smt(),
              "Non-Android/non-ARM64 targets must preserve SMT halving heuristic");
#endif

int g_failures = 0;

void check_eq(const char* label, int32_t actual, int32_t expected) {
    if (actual != expected) {
        std::fprintf(stderr, "FAIL [%s]: actual=%d expected=%d\n", label, actual, expected);
        ++g_failures;
    }
}

void check_gt(const char* label, int32_t actual, int32_t bound) {
    if (!(actual > bound)) {
        std::fprintf(stderr, "FAIL [%s]: actual=%d expected > %d\n", label, actual, bound);
        ++g_failures;
    }
}

struct TempDir {
    std::filesystem::path path;

    explicit TempDir(const char* tag) {
        const auto base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            std::filesystem::path candidate =
                base / (std::string("test-sd-physcores-") + tag + "-" + std::to_string(attempt) +
#if !defined(_WIN32)
                        "-" + std::to_string(static_cast<long>(getpid()))
#endif
                );
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec)) {
                path = candidate;
                return;
            }
        }
        std::fprintf(stderr, "FAIL: unable to create temp directory for %s\n", tag);
        std::exit(2);
    }

    ~TempDir() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::permissions(
                path, std::filesystem::perms::owner_all, std::filesystem::perm_options::add, ec);
            for (auto it = std::filesystem::recursive_directory_iterator(
                     path, std::filesystem::directory_options::skip_permission_denied, ec);
                 !ec && it != std::filesystem::recursive_directory_iterator();
                 it.increment(ec)) {
                std::error_code pec;
                std::filesystem::permissions(
                    it->path(), std::filesystem::perms::owner_all, std::filesystem::perm_options::add, pec);
            }
            std::filesystem::remove_all(path, ec);
        }
    }
};

void write_siblings(const std::filesystem::path& root, uint32_t cpu, const std::string& content) {
    const auto topo = root / ("cpu" + std::to_string(cpu)) / "topology";
    std::filesystem::create_directories(topo);
    std::ofstream out(topo / "thread_siblings", std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        std::fprintf(stderr, "FAIL: could not write %s\n", (topo / "thread_siblings").string().c_str());
        std::exit(2);
    }
    out << content;
}

void test_fallback_matrix() {
    // Android ARM64 (no SMT): must return full logical core count (0 -> 4 fallback preserved).
    check_eq("arm64 fallback 0", sd_detail::fallback_physical_cores(0u, true), 4);
    check_eq("arm64 fallback 1", sd_detail::fallback_physical_cores(1u, true), 1);
    check_eq("arm64 fallback 2", sd_detail::fallback_physical_cores(2u, true), 2);
    check_eq("arm64 fallback 3", sd_detail::fallback_physical_cores(3u, true), 3);
    check_eq("arm64 fallback 4", sd_detail::fallback_physical_cores(4u, true), 4);
    check_eq("arm64 fallback 5", sd_detail::fallback_physical_cores(5u, true), 5);
    check_eq("arm64 fallback 6", sd_detail::fallback_physical_cores(6u, true), 6);
    check_eq("arm64 fallback 7", sd_detail::fallback_physical_cores(7u, true), 7);
    check_eq("arm64 fallback 8", sd_detail::fallback_physical_cores(8u, true), 8);
    check_eq("arm64 fallback 10", sd_detail::fallback_physical_cores(10u, true), 10);
    check_eq("arm64 fallback 12", sd_detail::fallback_physical_cores(12u, true), 12);
    check_eq("arm64 fallback 16", sd_detail::fallback_physical_cores(16u, true), 16);

    // Non-Android / non-ARM64 (preserve upstream SMT halving heuristic for > 4).
    check_eq("smt fallback 0", sd_detail::fallback_physical_cores(0u, false), 4);
    check_eq("smt fallback 1", sd_detail::fallback_physical_cores(1u, false), 1);
    check_eq("smt fallback 2", sd_detail::fallback_physical_cores(2u, false), 2);
    check_eq("smt fallback 3", sd_detail::fallback_physical_cores(3u, false), 3);
    check_eq("smt fallback 4", sd_detail::fallback_physical_cores(4u, false), 4);
    check_eq("smt fallback 5", sd_detail::fallback_physical_cores(5u, false), 2);
    check_eq("smt fallback 6", sd_detail::fallback_physical_cores(6u, false), 3);
    check_eq("smt fallback 8", sd_detail::fallback_physical_cores(8u, false), 4);
    check_eq("smt fallback 16", sd_detail::fallback_physical_cores(16u, false), 8);

    // Overflow clamp against unsigned > INT32_MAX.
    constexpr unsigned int kIntMax = static_cast<unsigned int>(std::numeric_limits<int32_t>::max());
    check_eq("arm64 clamp UINT_MAX",
             sd_detail::fallback_physical_cores(std::numeric_limits<unsigned int>::max(), true),
             std::numeric_limits<int32_t>::max());
    check_eq("smt clamp UINT_MAX",
             sd_detail::fallback_physical_cores(std::numeric_limits<unsigned int>::max(), false),
             static_cast<int32_t>(kIntMax / 2u));
}

void test_sysfs_normal_and_smt() {
    // 8-core ARM64 topology: each core has a distinct sibling mask.
    {
        TempDir dir("arm64-8c");
        const char* masks[8] = {"01\n", "02\n", "04\n", "08\n", "10\n", "20\n", "40\n", "80\n"};
        for (uint32_t c = 0; c < 8; ++c) {
            write_siblings(dir.path, c, masks[c]);
        }
        check_eq("sysfs 8c arm64",
                 sd_detail::resolve_linux_physical_cores(dir.path.string(), 8u, 8u, true), 8);
        check_eq("sysfs 8c smt=false",
                 sd_detail::resolve_linux_physical_cores(dir.path.string(), 8u, 8u, false), 8);
    }

    // 4-core / 8-thread x86 SMT topology: 4 unique masks across 8 logical CPUs.
    {
        TempDir dir("x86-4c8t");
        const char* masks[8] = {"11\n", "22\n", "44\n", "88\n", " 11 \r\n", "22\n", "44\n", "88\n"};
        for (uint32_t c = 0; c < 8; ++c) {
            write_siblings(dir.path, c, masks[c]);
        }
        check_eq("sysfs 4c8t smt",
                 sd_detail::resolve_linux_physical_cores(dir.path.string(), 8u, 8u, false), 4);
        // When sysfs topology is readable, it stays authoritative even if assume_no_smt=true.
        check_eq("sysfs 4c8t authoritative",
                 sd_detail::resolve_linux_physical_cores(dir.path.string(), 8u, 8u, true), 4);
    }
}

void test_sysfs_unreadable_and_missing_fallback() {
    // Missing / inaccessible sysfs root.
    const std::string missing = "/nonexistent/sdcpp/sysfs/cpu/root";
    check_eq("missing sysfs count=0", sd_detail::count_linux_sysfs_physical_cores(missing, 8u, 8u), 0);
    check_eq("missing sysfs arm64 -> 8", sd_detail::resolve_linux_physical_cores(missing, 8u, 8u, true), 8);
    check_eq("missing sysfs non-arm64 -> 4", sd_detail::resolve_linux_physical_cores(missing, 8u, 8u, false), 4);
    check_eq("missing sysfs zero logical -> 4", sd_detail::resolve_linux_physical_cores(missing, 0u, 0u, true), 4);

    // Empty root string.
    check_eq("empty root count=0", sd_detail::count_linux_sysfs_physical_cores("", 8u, 8u), 0);
    check_eq("empty root arm64 -> 8", sd_detail::resolve_linux_physical_cores("", 8u, 8u, true), 8);

    // Empty/whitespace-only thread_siblings files must not be counted as a core.
    {
        TempDir dir("blank");
        write_siblings(dir.path, 0, "");
        write_siblings(dir.path, 1, "   \r\n");
        check_eq("blank sysfs count=0",
                 sd_detail::count_linux_sysfs_physical_cores(dir.path.string(), 8u, 8u), 0);
        check_eq("blank sysfs arm64 -> 8",
                 sd_detail::resolve_linux_physical_cores(dir.path.string(), 8u, 8u, true), 8);
        check_eq("blank sysfs non-arm64 -> 4",
                 sd_detail::resolve_linux_physical_cores(dir.path.string(), 8u, 8u, false), 4);
    }

#if !defined(_WIN32)
    // Real EACCES permission denial check (skip chmod assertion only when running as root).
    if (geteuid() != 0) {
        TempDir dir("eacces");
        for (uint32_t c = 0; c < 8; ++c) {
            write_siblings(dir.path, c, std::to_string(1u << c) + "\n");
            const auto topo = dir.path / ("cpu" + std::to_string(c)) / "topology";
            chmod((topo / "thread_siblings").c_str(), 0);
        }
        check_eq("eacces arm64 -> 8",
                 sd_detail::resolve_linux_physical_cores(dir.path.string(), 8u, 8u, true), 8);
        check_eq("eacces non-arm64 -> 4",
                 sd_detail::resolve_linux_physical_cores(dir.path.string(), 8u, 8u, false), 4);
    }
#endif
}

void test_sysfs_hotplug_holes_and_zero_hints() {
    // Hotplugged-off middle core: cpu4 offline while cpu0..3 and cpu5..7 are online (7 physical cores).
    {
        TempDir dir("hole-mid");
        const uint32_t online[7] = {0, 1, 2, 3, 5, 6, 7};
        for (uint32_t c : online) {
            write_siblings(dir.path, c, std::to_string(1u << c) + "\n");
        }
        check_eq("hotplug mid hole -> 7",
                 sd_detail::resolve_linux_physical_cores(dir.path.string(), 7u, 8u, true), 7);
    }

    // Leading offline cores: cpu0..1 offline, cpu2..7 online (6 physical cores).
    {
        TempDir dir("hole-lead");
        for (uint32_t c = 2; c < 8; ++c) {
            write_siblings(dir.path, c, std::to_string(1u << c) + "\n");
        }
        check_eq("hotplug lead hole -> 6",
                 sd_detail::resolve_linux_physical_cores(dir.path.string(), 6u, 8u, true), 6);
    }

    // Zero OS hints (logical=0, configured=0) must still read contiguous sysfs cpu0..3.
    {
        TempDir dir("zero-hint");
        for (uint32_t c = 0; c < 4; ++c) {
            write_siblings(dir.path, c, std::to_string(1u << c) + "\n");
        }
        check_eq("zero hint contiguous -> 4",
                 sd_detail::resolve_linux_physical_cores(dir.path.string(), 0u, 0u, false), 4);
    }
}

void test_live_host_sysfs_smoke() {
#if defined(__linux__)
    const unsigned int hw = std::thread::hardware_concurrency();
    const long conf_raw   = sysconf(_SC_NPROCESSORS_CONF);
    const unsigned int conf = conf_raw > 0 ? static_cast<unsigned int>(conf_raw) : 0u;
    const int32_t detected = sd_detail::resolve_linux_physical_cores(
        "/sys/devices/system/cpu", hw, conf, sd_detail::default_assume_no_smt());
    check_gt("live host detected > 0", detected, 0);
#endif
}

}  // namespace

int main() {
    test_fallback_matrix();
    test_sysfs_normal_and_smt();
    test_sysfs_unreadable_and_missing_fallback();
    test_sysfs_hotplug_holes_and_zero_hints();
    test_live_host_sysfs_smoke();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_sd_physical_cores: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_sd_physical_cores: ALL PASS\n");
    return 0;
}
