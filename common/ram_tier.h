#pragma once

#include <cstdint>
#include <string_view>

namespace mobiinfer {

inline constexpr int kRamTierPolicyVersion = 1;
inline constexpr uint64_t kRamTier6GbBytes  =  7000000000ULL;
inline constexpr uint64_t kRamTier12GbBytes = 11000000000ULL;
inline constexpr uint64_t kRamTier16GbBytes = 14000000000ULL;
inline constexpr uint64_t kRamTier24GbBytes = 20000000000ULL;

enum class RamTier {
    UNKNOWN,
    RAM_LE_6G,
    RAM_8G,
    RAM_12G,
    RAM_16G,
    RAM_24G_PLUS,
};

constexpr RamTier ram_tier_from_bytes(uint64_t bytes) {
    if (bytes == 0) return RamTier::UNKNOWN;
    if (bytes < kRamTier6GbBytes) return RamTier::RAM_LE_6G;
    if (bytes < kRamTier12GbBytes) return RamTier::RAM_8G;
    if (bytes < kRamTier16GbBytes) return RamTier::RAM_12G;
    if (bytes < kRamTier24GbBytes) return RamTier::RAM_16G;
    return RamTier::RAM_24G_PLUS;
}

constexpr RamTier ram_tier_from_decimal_mb(uint64_t megabytes) {
    return ram_tier_from_bytes(megabytes * 1000ULL * 1000ULL);
}

constexpr std::string_view ram_tier_name(RamTier tier) {
    switch (tier) {
        case RamTier::RAM_LE_6G: return "RAM_LE_6G";
        case RamTier::RAM_8G: return "RAM_8G";
        case RamTier::RAM_12G: return "RAM_12G";
        case RamTier::RAM_16G: return "RAM_16G";
        case RamTier::RAM_24G_PLUS: return "RAM_24G_PLUS";
        case RamTier::UNKNOWN: return "UNKNOWN";
    }
    return "UNKNOWN";
}

} // namespace mobiinfer
