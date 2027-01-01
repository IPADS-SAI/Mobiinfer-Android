#if __has_include("common/arm64_cpu_features.h")
#include "common/arm64_cpu_features.h"
#include "common/ram_tier.h"
#include "Android-App/MobiInfer-Android/app/src/main/cpp/hexagon_arch.h"
#include "ggml/src/ggml-hexagon/ggml-hexagon-skel.h"
#include "tools/imagegen/image_policy.h"
#elif __has_include("../common/arm64_cpu_features.h")
#include "../common/arm64_cpu_features.h"
#include "../common/ram_tier.h"
#include "../Android-App/MobiInfer-Android/app/src/main/cpp/hexagon_arch.h"
#include "../ggml/src/ggml-hexagon/ggml-hexagon-skel.h"
#include "../tools/imagegen/image_policy.h"
#else
#error "device capability headers are required"
#endif

#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

// Compile-time parity between common/arm64_cpu_features.h and tools/imagegen/image_policy.h.
static_assert(mobiinfer::kArm64HwcapCrc32 == imagegen_policy::kArm64HwcapCrc32, "HWCAP_CRC32 drift");
static_assert(mobiinfer::kArm64HwcapAtomics == imagegen_policy::kArm64HwcapAtomics, "HWCAP_ATOMICS drift");
static_assert(mobiinfer::kArm64HwcapFphp == imagegen_policy::kArm64HwcapFphp, "HWCAP_FPHP drift");
static_assert(mobiinfer::kArm64HwcapAsimdhp == imagegen_policy::kArm64HwcapAsimdhp, "HWCAP_ASIMDHP drift");
static_assert(mobiinfer::kArm64HwcapAsimdrdm == imagegen_policy::kArm64HwcapAsimdrdm, "HWCAP_ASIMDRDM drift");
static_assert(mobiinfer::kArm64HwcapAsimddp == imagegen_policy::kArm64HwcapAsimddp, "HWCAP_ASIMDDP drift");
static_assert(mobiinfer::kArm64HwcapSve == imagegen_policy::kArm64HwcapSve, "HWCAP_SVE drift");
static_assert(mobiinfer::kArm64Hwcap2Sve2 == imagegen_policy::kArm64Hwcap2Sve2, "HWCAP2_SVE2 drift");
static_assert(mobiinfer::kArm64Hwcap2I8mm == imagegen_policy::kArm64Hwcap2I8mm, "HWCAP2_I8MM drift");
static_assert(mobiinfer::kArm64Hwcap2Bf16 == imagegen_policy::kArm64Hwcap2Bf16, "HWCAP2_BF16 drift");

constexpr uint64_t kHwcapArmv80 = mobiinfer::kArm64HwcapCrc32;
constexpr uint64_t kHwcapArmv82 =
    mobiinfer::kArm64HwcapCrc32 | mobiinfer::kArm64HwcapAtomics |
    mobiinfer::kArm64HwcapFphp | mobiinfer::kArm64HwcapAsimdhp |
    mobiinfer::kArm64HwcapAsimdrdm | mobiinfer::kArm64HwcapAsimddp;
constexpr uint64_t kHwcap2Armv86 =
    mobiinfer::kArm64Hwcap2I8mm | mobiinfer::kArm64Hwcap2Bf16;

void test_arm64_hwcap_decoding() {
    // FP + ASIMD with no tracked extensions is a valid probe result.
    static_assert(mobiinfer::arm64_cpu_features_to_mask(
        mobiinfer::arm64_cpu_features_from_hwcap(3, 0)) == 0);
    static_assert(mobiinfer::arm64_cpu_features_to_mask(
        mobiinfer::arm64_cpu_features_from_hwcap(3, kHwcap2Armv86)) == 0xc0);

    const auto armv80 = mobiinfer::arm64_cpu_features_from_hwcap(kHwcapArmv80, 0);
    CHECK(armv80.crc32 && !armv80.atomics && !armv80.dotprod && !armv80.fp16_scalar &&
          !armv80.fp16_asimd && !armv80.i8mm && !armv80.bf16,
          "ARMv8.0 fixture decodes only crc32");

    const auto armv86 = mobiinfer::arm64_cpu_features_from_hwcap(kHwcapArmv82, kHwcap2Armv86);
    CHECK(armv86.crc32 && armv86.atomics && armv86.dotprod && armv86.fp16_scalar &&
          armv86.fp16_asimd && armv86.i8mm && armv86.bf16 &&
          mobiinfer::arm64_cpu_features_to_mask(armv86) == 0xff,
          "full ARMv8.6 fixture retains all 8 tracked extensions");
}

void test_ram_tier_exact_boundaries() {
    using mobiinfer::RamTier;
    using mobiinfer::ram_tier_from_bytes;
    using mobiinfer::ram_tier_from_decimal_mb;
    using mobiinfer::ram_tier_name;

    CHECK(ram_tier_from_bytes(0) == RamTier::UNKNOWN, "0 bytes -> UNKNOWN");
    CHECK(ram_tier_from_bytes(mobiinfer::kRamTier6GbBytes - 1) == RamTier::RAM_LE_6G, "< 6 GB cutoff -> RAM_LE_6G");
    CHECK(ram_tier_from_bytes(mobiinfer::kRamTier6GbBytes) == RamTier::RAM_8G, "at 6 GB cutoff -> RAM_8G");
    CHECK(ram_tier_from_bytes(mobiinfer::kRamTier12GbBytes - 1) == RamTier::RAM_8G, "< 12 GB cutoff -> RAM_8G");
    CHECK(ram_tier_from_bytes(mobiinfer::kRamTier12GbBytes) == RamTier::RAM_12G, "at 12 GB cutoff -> RAM_12G");
    CHECK(ram_tier_from_bytes(mobiinfer::kRamTier16GbBytes - 1) == RamTier::RAM_12G, "< 16 GB cutoff -> RAM_12G");
    CHECK(ram_tier_from_bytes(mobiinfer::kRamTier16GbBytes) == RamTier::RAM_16G, "at 16 GB cutoff -> RAM_16G");
    CHECK(ram_tier_from_bytes(mobiinfer::kRamTier24GbBytes - 1) == RamTier::RAM_16G, "< 24 GB cutoff -> RAM_16G");
    CHECK(ram_tier_from_bytes(mobiinfer::kRamTier24GbBytes) == RamTier::RAM_24G_PLUS, "at 24 GB cutoff -> RAM_24G_PLUS");

    CHECK(ram_tier_from_decimal_mb(0) == RamTier::UNKNOWN, "0 MB -> UNKNOWN");
    CHECK(ram_tier_from_decimal_mb(6000) == RamTier::RAM_LE_6G, "6000 MB -> RAM_LE_6G");
    CHECK(ram_tier_from_decimal_mb(8000) == RamTier::RAM_8G, "8000 MB -> RAM_8G");
    CHECK(ram_tier_from_decimal_mb(12000) == RamTier::RAM_12G, "12000 MB -> RAM_12G");
    CHECK(ram_tier_from_decimal_mb(16000) == RamTier::RAM_16G, "16000 MB -> RAM_16G");
    CHECK(ram_tier_from_decimal_mb(24000) == RamTier::RAM_24G_PLUS, "24000 MB -> RAM_24G_PLUS");
    CHECK(ram_tier_name(RamTier::RAM_LE_6G) == "RAM_LE_6G" &&
          ram_tier_name(RamTier::RAM_8G) == "RAM_8G" &&
          ram_tier_name(RamTier::RAM_12G) == "RAM_12G" &&
          ram_tier_name(RamTier::RAM_16G) == "RAM_16G" &&
          ram_tier_name(RamTier::RAM_24G_PLUS) == "RAM_24G_PLUS",
          "ram_tier_name matches canonical wire strings");
}

struct DeviceMatrixFixture {
    const char *           name;
    const char *           soc_model;
    int                    raw_arch;
    uint64_t               ram_bytes;
    uint64_t               hwcap;
    uint64_t               hwcap2;
    uint32_t               hexagon_status;
    uint32_t               vulkan_status;
    uint32_t               cap_flags;
    mobiinfer::RamTier     expect_ram_tier;
    mobiinfer::HexagonHtpArch expect_soc_arch;
    int                    expect_resolved_skel;
    bool                   expect_armv82_compat;
    uint32_t               expect_allow_hex;
    uint32_t               expect_allow_vk;
    uint32_t               expect_preferred_backend;
    uint32_t               expect_vmem_tier;
    uint32_t               expect_htp_sessions;
    uint32_t               expect_force_tiling;
    const char *           expect_mbuf; // nullptr -> arch default / empty
    uint32_t               expect_required_notes;
};

void test_twelve_device_fixture_matrix() {
    using mobiinfer::HexagonHtpArch;
    using mobiinfer::RamTier;

    const std::vector<int> shipped_skels = { 73, 75, 79, 81, 85 };

    // 12 canonical devices (14 states covering SM8650 12G/24G and Unknown Qualcomm v87 pre/post probe),
    // aligned 1:1 with Android JVM CompatibilityEvaluatorTest.
    const DeviceMatrixFixture matrix[] = {
        {
            "SM8350 v68 8G", "SM8350", 68, 8000000000ULL, kHwcapArmv82, 0,
            IMAGEGEN_BACKEND_STATUS_UNSUPPORTED, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_CAP_FLAG_NONE,
            RamTier::RAM_8G, HexagonHtpArch::UNKNOWN, 0, true,
            0u, 1u, IMAGEGEN_BACKEND_VULKAN, IMAGEGEN_VMEM_TIER_NONE, 0u, 1u, nullptr,
            IMAGEGEN_POLICY_NOTE_HEXAGON_REJECTED_LOW_ARCH,
        },
        {
            "SM8475 v69 12G", "SM8475", 69, 12000000000ULL, kHwcapArmv82, kHwcap2Armv86,
            IMAGEGEN_BACKEND_STATUS_UNSUPPORTED, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_CAP_FLAG_NONE,
            RamTier::RAM_12G, HexagonHtpArch::UNKNOWN, 0, true,
            0u, 1u, IMAGEGEN_BACKEND_VULKAN, IMAGEGEN_VMEM_TIER_NONE, 0u, 1u, nullptr,
            IMAGEGEN_POLICY_NOTE_HEXAGON_REJECTED_LOW_ARCH,
        },
        {
            "SM8550 v73 8G", "SM8550", 73, 8000000000ULL, kHwcapArmv82, kHwcap2Armv86,
            IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_CAP_FLAG_NONE,
            RamTier::RAM_8G, HexagonHtpArch::V73, 73, true,
            1u, 1u, IMAGEGEN_BACKEND_HEXAGON, IMAGEGEN_VMEM_TIER_CONSTRAINED, 1u, 1u, nullptr,
            IMAGEGEN_POLICY_NOTE_NONE,
        },
        {
            "SM8650 v75 12G", "SM8650", 75, 12000000000ULL, kHwcapArmv82, kHwcap2Armv86,
            IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_CAP_FLAG_NONE,
            RamTier::RAM_12G, HexagonHtpArch::V75, 75, true,
            1u, 1u, IMAGEGEN_BACKEND_HEXAGON, IMAGEGEN_VMEM_TIER_CONSTRAINED, 1u, 1u, nullptr,
            IMAGEGEN_POLICY_NOTE_NONE,
        },
        {
            "SM8650 v75 24G", "SM8650", 75, 24000000000ULL, kHwcapArmv82, kHwcap2Armv86,
            IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_CAP_FLAG_NONE,
            RamTier::RAM_24G_PLUS, HexagonHtpArch::V75, 75, true,
            1u, 1u, IMAGEGEN_BACKEND_HEXAGON, IMAGEGEN_VMEM_TIER_STANDARD, 1u, 1u, "512M,1024M,3072M",
            IMAGEGEN_POLICY_NOTE_NONE,
        },
        {
            "SM8750 v79 16G HyperOS", "SM8750", 79, 16000000000ULL, kHwcapArmv82, kHwcap2Armv86,
            IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_BACKEND_STATUS_READY,
            IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP | IMAGEGEN_CAP_FLAG_DUAL_HTP_SUPPORTED,
            RamTier::RAM_16G, HexagonHtpArch::V79, 79, true,
            1u, 1u, IMAGEGEN_BACKEND_HEXAGON, IMAGEGEN_VMEM_TIER_CONSTRAINED, 1u, 1u, "256M,512M,1280M",
            IMAGEGEN_POLICY_NOTE_HYPEROS_DMABUF_CAPPED,
        },
        {
            "SM8845 v81 12G", "SM8845", 81, 12000000000ULL, kHwcapArmv82, kHwcap2Armv86,
            IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_CAP_FLAG_NONE,
            RamTier::RAM_12G, HexagonHtpArch::V81, 81, true,
            1u, 1u, IMAGEGEN_BACKEND_HEXAGON, IMAGEGEN_VMEM_TIER_STANDARD, 1u, 1u, "1536M,1536M,5120M",
            IMAGEGEN_POLICY_NOTE_NONE,
        },
        {
            "SM8850 v81 16G", "SM8850", 81, 14500000000ULL, kHwcapArmv82, kHwcap2Armv86,
            IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_CAP_FLAG_NONE,
            RamTier::RAM_16G, HexagonHtpArch::V81, 81, true,
            1u, 1u, IMAGEGEN_BACKEND_HEXAGON, IMAGEGEN_VMEM_TIER_HIGH, 1u, 0u, "3072M,1536M,6144M",
            IMAGEGEN_POLICY_NOTE_NONE,
        },
        {
            "SM8975 v85 24G", "SM8975", 85, 24000000000ULL, kHwcapArmv82, kHwcap2Armv86,
            IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_CAP_FLAG_NONE,
            RamTier::RAM_24G_PLUS, HexagonHtpArch::V85, 85, true,
            1u, 1u, IMAGEGEN_BACKEND_HEXAGON, IMAGEGEN_VMEM_TIER_HIGH, 1u, 0u, "3072M,1536M,6144M",
            IMAGEGEN_POLICY_NOTE_NONE,
        },
        {
            "Unknown Qualcomm v87 (pre-probe)", "SM9050", 87, 16000000000ULL, kHwcapArmv82, kHwcap2Armv86,
            IMAGEGEN_BACKEND_STATUS_PENDING, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_CAP_FLAG_NONE,
            RamTier::RAM_16G, HexagonHtpArch::UNKNOWN, 85, true,
            0u, 1u, IMAGEGEN_BACKEND_VULKAN, IMAGEGEN_VMEM_TIER_NONE, 0u, 1u, nullptr,
            IMAGEGEN_POLICY_NOTE_NONE,
        },
        {
            "Unknown Qualcomm v87 (post-probe)", "SM9050", 87, 16000000000ULL, kHwcapArmv82, kHwcap2Armv86,
            IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_CAP_FLAG_NONE,
            RamTier::RAM_16G, HexagonHtpArch::UNKNOWN, 85, true,
            1u, 1u, IMAGEGEN_BACKEND_HEXAGON, IMAGEGEN_VMEM_TIER_HIGH, 1u, 0u, "3072M,1536M,6144M",
            IMAGEGEN_POLICY_NOTE_NONE,
        },
        {
            "Dimensity 9400", "MT6991", 0, 12000000000ULL, kHwcapArmv82, kHwcap2Armv86,
            IMAGEGEN_BACKEND_STATUS_NOT_PRESENT, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_CAP_FLAG_NONE,
            RamTier::RAM_12G, HexagonHtpArch::UNKNOWN, 0, true,
            0u, 1u, IMAGEGEN_BACKEND_VULKAN, IMAGEGEN_VMEM_TIER_NONE, 0u, 1u, nullptr,
            IMAGEGEN_POLICY_NOTE_NONE,
        },
        {
            "Kirin 9020 failed Vulkan smoke", "Kirin9020", 0, 12000000000ULL, kHwcapArmv82, 0,
            IMAGEGEN_BACKEND_STATUS_NOT_PRESENT, IMAGEGEN_BACKEND_STATUS_FAILED, IMAGEGEN_CAP_FLAG_NONE,
            RamTier::RAM_12G, HexagonHtpArch::UNKNOWN, 0, true,
            0u, 0u, IMAGEGEN_BACKEND_CPU, IMAGEGEN_VMEM_TIER_NONE, 0u, 1u, nullptr,
            IMAGEGEN_POLICY_NOTE_NONE,
        },
        {
            "Legacy ARMv8.0 Android 9", "MSM8998", 0, 6000000000ULL, kHwcapArmv80, 0,
            IMAGEGEN_BACKEND_STATUS_NOT_PRESENT, IMAGEGEN_BACKEND_STATUS_NOT_PRESENT, IMAGEGEN_CAP_FLAG_NONE,
            RamTier::RAM_LE_6G, HexagonHtpArch::UNKNOWN, 0, false,
            0u, 0u, IMAGEGEN_BACKEND_CPU, IMAGEGEN_VMEM_TIER_NONE, 0u, 1u, nullptr,
            IMAGEGEN_POLICY_NOTE_NONE,
        },
    };

    static_assert(sizeof(matrix) / sizeof(matrix[0]) == 14, "expected 14 states covering all 12 devices");

    for (const auto & fx : matrix) {
        const RamTier actual_ram = mobiinfer::ram_tier_from_bytes(fx.ram_bytes);
        CHECK(actual_ram == fx.expect_ram_tier, "%s: RAM tier mismatch", fx.name);

        const HexagonHtpArch soc_arch = mobiinfer::detect_hexagon_htp_arch(0, fx.soc_model);
        CHECK(soc_arch == fx.expect_soc_arch, "%s: SoC HTP arch mismatch", fx.name);

        const int resolved_arch = ggml_hexagon_resolve_arch(
            true, std::nullopt, [&]() { return fx.raw_arch; });
        const int selected_skel =
            resolved_arch > 0 ? ggml_hexagon_select_skel_arch(resolved_arch, shipped_skels) : 0;
        CHECK(selected_skel == fx.expect_resolved_skel,
              "%s: resolved skel mismatch (got %d, expect %d)", fx.name, selected_skel, fx.expect_resolved_skel);

        if (fx.raw_arch > 0 && fx.raw_arch < 73) {
            CHECK(ggml_hexagon_resolve_arch(true, 73, [&]() { return fx.raw_arch; }) == 0,
                  "%s: explicit v73 override must never upward-clamp v%d", fx.name, fx.raw_arch);
        }

        const auto cpu_img = imagegen_policy::arm64_cpu_features_from_hwcap(fx.hwcap, fx.hwcap2);
        std::string cpu_reason;
        const bool armv82_ok =
            imagegen_policy::check_arm64_cpu_compatibility("armv8.2-a+dotprod+fp16", cpu_img, &cpu_reason);
        CHECK(armv82_ok == fx.expect_armv82_compat,
              "%s: armv8.2-a+dotprod+fp16 compatibility mismatch (reason='%s')", fx.name, cpu_reason.c_str());
        if (!fx.expect_armv82_compat) {
            CHECK(cpu_reason.find("dotprod") != std::string::npos &&
                  cpu_reason.find("fp16") != std::string::npos,
                  "%s: missing ISA diagnostic should identify dotprod and fp16 (got '%s')",
                  fx.name, cpu_reason.c_str());
            CHECK(imagegen_policy::check_arm64_cpu_compatibility("armv8-a", cpu_img),
                  "%s: baseline armv8-a remains compatible", fx.name);
        }

        imagegen_capability_config_v1 cfg;
        imagegen_capability_config_v1_init(&cfg);
        cfg.ram_tier       = static_cast<uint32_t>(imagegen_policy::ram_tier_to_imagegen_c(actual_ram));
        cfg.hexagon_arch   = fx.raw_arch;
        cfg.hexagon_status = fx.hexagon_status;
        cfg.vulkan_status  = fx.vulkan_status;
        cfg.flags          = fx.cap_flags;

        imagegen_policy_resolution_v1 res;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(imagegen_policy::resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK,
              "%s: resolve_capability_policy_v1 must succeed", fx.name);
        CHECK(res.allow_hexagon == fx.expect_allow_hex, "%s: allow_hexagon mismatch", fx.name);
        CHECK(res.allow_vulkan == fx.expect_allow_vk, "%s: allow_vulkan mismatch", fx.name);
        CHECK(res.preferred_backend == fx.expect_preferred_backend, "%s: preferred_backend mismatch", fx.name);
        CHECK(res.effective_vmem_tier == fx.expect_vmem_tier, "%s: vmem_tier mismatch", fx.name);
        CHECK(res.recommended_htp_sessions == fx.expect_htp_sessions, "%s: htp_sessions mismatch", fx.name);
        CHECK(res.force_vae_tiling == fx.expect_force_tiling, "%s: force_vae_tiling mismatch", fx.name);
        if (fx.expect_mbuf == nullptr) {
            CHECK(res.hexagon_mbuf[0] == '\0', "%s: expected empty/arch-default mbuf (got '%s')",
                  fx.name, res.hexagon_mbuf);
        } else {
            CHECK(std::strcmp(res.hexagon_mbuf, fx.expect_mbuf) == 0,
                  "%s: mbuf mismatch (got '%s', expect '%s')", fx.name, res.hexagon_mbuf, fx.expect_mbuf);
        }
        if (fx.expect_required_notes != IMAGEGEN_POLICY_NOTE_NONE) {
            CHECK((res.notes_flags & fx.expect_required_notes) == fx.expect_required_notes,
                  "%s: expected policy note mask 0x%x (got 0x%x)",
                  fx.name, fx.expect_required_notes, res.notes_flags);
        }
    }

    // Even if a corrupted payload marks v68/v69 READY, policy must hard-reject Hexagon.
    for (int low_arch : { 68, 69 }) {
        imagegen_capability_config_v1 spoof;
        imagegen_capability_config_v1_init(&spoof);
        spoof.ram_tier       = IMAGEGEN_RAM_TIER_12G;
        spoof.hexagon_arch   = low_arch;
        spoof.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
        spoof.vulkan_status  = IMAGEGEN_BACKEND_STATUS_READY;
        imagegen_policy_resolution_v1 res;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(imagegen_policy::resolve_capability_policy_v1(&spoof, &res) == IMAGEGEN_POLICY_OK,
              "spoofed v%d resolves cleanly", low_arch);
        CHECK(res.allow_hexagon == 0u && res.preferred_backend == IMAGEGEN_BACKEND_VULKAN &&
              (res.notes_flags & IMAGEGEN_POLICY_NOTE_HEXAGON_REJECTED_LOW_ARCH) != 0u,
              "spoofed v%d READY never enables Hexagon", low_arch);
    }

    // Unknown Qualcomm v87 preserves raw arch version in detect_hexagon_htp_arch_version.
    CHECK(mobiinfer::detect_hexagon_htp_arch_version(87, "SM9050") == 87,
          "v87 raw arch preserved before downward skel selection");
}

} // namespace

int main() {
    test_arm64_hwcap_decoding();
    test_ram_tier_exact_boundaries();
    test_twelve_device_fixture_matrix();

    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: test-arm64-cpu-features (%d passed, %d failed)\n", g_pass, g_fail);
        return 1;
    }
    std::printf("PASS: test-arm64-cpu-features (%d assertions passed)\n", g_pass);
    return 0;
}
