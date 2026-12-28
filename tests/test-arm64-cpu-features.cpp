#if __has_include("common/arm64_cpu_features.h")
#include "common/arm64_cpu_features.h"
#elif __has_include("../common/arm64_cpu_features.h")
#include "../common/arm64_cpu_features.h"
#else
#error "arm64_cpu_features.h is required"
#endif

#include <cstdio>

int main() {
    // FP + ASIMD with no tracked extensions is a valid probe result.
    static_assert(mobiinfer::arm64_cpu_features_to_mask(
        mobiinfer::arm64_cpu_features_from_hwcap(3, 0)) == 0);
    static_assert(mobiinfer::arm64_cpu_features_to_mask(
        mobiinfer::arm64_cpu_features_from_hwcap(3, (1ULL << 13) | (1ULL << 14))) == 0xc0);
    const auto armv80 = mobiinfer::arm64_cpu_features_from_hwcap(1ULL << 7, 0);
    if (!armv80.crc32 || armv80.atomics || armv80.dotprod || armv80.fp16_scalar ||
        armv80.fp16_asimd || armv80.i8mm || armv80.bf16) {
        std::fprintf(stderr, "ARMv8.0 fixture decoded unsupported extensions\n");
        return 1;
    }

    const auto armv82 = mobiinfer::arm64_cpu_features_from_hwcap(
        (1ULL << 7) | (1ULL << 8) | (1ULL << 9) | (1ULL << 10) |
        (1ULL << 12) | (1ULL << 20), (1ULL << 13) | (1ULL << 14));
    if (!armv82.crc32 || !armv82.atomics || !armv82.dotprod || !armv82.fp16_scalar ||
        !armv82.fp16_asimd || !armv82.i8mm || !armv82.bf16 ||
        mobiinfer::arm64_cpu_features_to_mask(armv82) != 0xff) {
        std::fprintf(stderr, "full ARM64 fixture lost a decoded extension\n");
        return 1;
    }
    std::printf("PASS: test-arm64-cpu-features\n");
    return 0;
}
