#pragma once

#include <cstdint>

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <cerrno>
#include <sys/auxv.h>
#endif

namespace mobiinfer {

struct Arm64CpuFeatures {
    bool crc32 = false;
    bool atomics = false;
    bool fp16_scalar = false;
    bool fp16_asimd = false;
    bool asimdrdm = false;
    bool dotprod = false;
    bool i8mm = false;
    bool bf16 = false;
    bool sve = false;
    bool sve2 = false;
};

inline constexpr uint64_t kArm64HwcapCrc32 = 1ULL << 7;
inline constexpr uint64_t kArm64HwcapAtomics = 1ULL << 8;
inline constexpr uint64_t kArm64HwcapFphp = 1ULL << 9;
inline constexpr uint64_t kArm64HwcapAsimdhp = 1ULL << 10;
inline constexpr uint64_t kArm64HwcapAsimdrdm = 1ULL << 12;
inline constexpr uint64_t kArm64HwcapAsimddp = 1ULL << 20;
inline constexpr uint64_t kArm64HwcapSve = 1ULL << 22;
inline constexpr uint64_t kArm64Hwcap2Sve2 = 1ULL << 1;
inline constexpr uint64_t kArm64Hwcap2I8mm = 1ULL << 13;
inline constexpr uint64_t kArm64Hwcap2Bf16 = 1ULL << 14;

constexpr Arm64CpuFeatures arm64_cpu_features_from_hwcap(uint64_t hwcap, uint64_t hwcap2) {
    return {
        (hwcap & kArm64HwcapCrc32) != 0,
        (hwcap & kArm64HwcapAtomics) != 0,
        (hwcap & kArm64HwcapFphp) != 0,
        (hwcap & kArm64HwcapAsimdhp) != 0,
        (hwcap & kArm64HwcapAsimdrdm) != 0,
        (hwcap & kArm64HwcapAsimddp) != 0,
        (hwcap2 & kArm64Hwcap2I8mm) != 0,
        (hwcap2 & kArm64Hwcap2Bf16) != 0,
        (hwcap & kArm64HwcapSve) != 0,
        (hwcap2 & kArm64Hwcap2Sve2) != 0,
    };
}

constexpr uint64_t arm64_cpu_features_to_mask(const Arm64CpuFeatures & f) {
    return (f.crc32       ? 1ULL << 0 : 0) |
           (f.atomics     ? 1ULL << 1 : 0) |
           (f.fp16_scalar ? 1ULL << 2 : 0) |
           (f.fp16_asimd  ? 1ULL << 3 : 0) |
           (f.asimdrdm    ? 1ULL << 4 : 0) |
           (f.dotprod     ? 1ULL << 5 : 0) |
           (f.i8mm        ? 1ULL << 6 : 0) |
           (f.bf16        ? 1ULL << 7 : 0) |
           (f.sve         ? 1ULL << 8 : 0) |
           (f.sve2        ? 1ULL << 9 : 0);
}

inline int64_t probe_arm64_cpu_feature_mask() {
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
    errno = 0;
    const uint64_t hwcap = static_cast<uint64_t>(getauxval(AT_HWCAP));
    if (hwcap == 0 && errno != 0) {
        return -1;
    }
#ifdef AT_HWCAP2
    const uint64_t hwcap2 = static_cast<uint64_t>(getauxval(AT_HWCAP2));
#else
    const uint64_t hwcap2 = 0;
#endif
    return static_cast<int64_t>(arm64_cpu_features_to_mask(
        arm64_cpu_features_from_hwcap(hwcap, hwcap2)));
#else
    return -1;
#endif
}

} // namespace mobiinfer
