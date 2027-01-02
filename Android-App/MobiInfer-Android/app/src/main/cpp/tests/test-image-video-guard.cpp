#include "image_video_guard.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifndef IMAGEGEN_TEST_PUBLIC_ABI
// Forward the two C ABI policy entrypoints to the exact header-inline
// implementations used by tools/imagegen/imagegen.cpp so standalone host CTest
// exercises android_image_policy::configure() without requiring stable-diffusion.cpp.
extern "C" {

uint32_t imagegen_resolve_policy_v1(
        const struct imagegen_capability_config_v1 * cfg,
        struct imagegen_policy_resolution_v1 * out) {
    return imagegen_policy::resolve_capability_policy_v1(cfg, out);
}

uint32_t imagegen_apply_capability_config_v1(
        const struct imagegen_capability_config_v1 * cfg,
        struct imagegen_runtime_config_v1 * runtime_cfg,
        struct imagegen_policy_resolution_v1 * resolution_out) {
    return imagegen_policy::apply_capability_config_v1(cfg, runtime_cfg, resolution_out);
}

} // extern "C"
#endif

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n",                   \
                         __FILE__, __LINE__, #expr);                              \
            return 1;                                                             \
        }                                                                         \
    } while (0)

static int test_video_rgb_buffer_bounds() {
    using namespace mobiinfer::image_video;
    int32_t bytes = -1;
    std::string err;

    // Valid H3 4.5s (107 frames) and 6.6s (158 frames) 512x288 clips.
    CHECK(validate_video_rgb_buffer_bytes(512, 288, 107, &bytes, &err));
    CHECK(bytes == 512 * 288 * 3 * 107);

    CHECK(validate_video_rgb_buffer_bytes(512, 288, 158, &bytes, &err));
    CHECK(bytes == 512 * 288 * 3 * 158);

    // Minimum valid 1x1x1 clip.
    CHECK(validate_video_rgb_buffer_bytes(1, 1, 1, &bytes, &err));
    CHECK(bytes == 3);

    // Maximum valid 4096x4096 frame count fitting in jsize (INT32_MAX = 2,147,483,647):
    // 4096 * 4096 * 3 = 50,331,648 -> 42 frames = 2,113,929,216 (fits), 43 frames = 2,164,260,864 (overflows jsize).
    CHECK(validate_video_rgb_buffer_bytes(4096, 4096, 42, &bytes, &err));
    CHECK(bytes == 2113929216);

    bytes = 12345;
    err.clear();
    CHECK(!validate_video_rgb_buffer_bytes(4096, 4096, 43, &bytes, &err));
    CHECK(bytes == 12345); // Must not clobber out param on failure.
    CHECK(!err.empty());

    // Exact jsize boundary with 1x1 frames: INT32_MAX / 3 = 715,827,882 fits; +1 overflows.
    const int32_t max_1x1_frames = std::numeric_limits<int32_t>::max() / 3;
    CHECK(validate_video_rgb_buffer_bytes(1, 1, max_1x1_frames, &bytes, &err));
    CHECK(bytes == max_1x1_frames * 3);
    CHECK(!validate_video_rgb_buffer_bytes(1, 1, max_1x1_frames + 1, &bytes, &err));

    // Reject zero, negative, INT32_MIN, and above-4096 dimensions without signed overflow UB.
    const int32_t bad_dims[][3] = {
        {0, 288, 56},
        {512, 0, 56},
        {512, 288, 0},
        {-1, 288, 56},
        {512, -288, 56},
        {512, 288, -1},
        {std::numeric_limits<int32_t>::min(), 288, 1},
        {512, std::numeric_limits<int32_t>::min(), 1},
        {512, 288, std::numeric_limits<int32_t>::min()},
        {4097, 288, 1},
        {512, 4097, 1},
        {1024, 1024, 1000},
        {std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max()},
    };
    for (const auto & d : bad_dims) {
        err.clear();
        CHECK(!validate_video_rgb_buffer_bytes(d[0], d[1], d[2], &bytes, &err));
        CHECK(!err.empty());
    }

    // Reject non-positive custom cap and enforce tight custom cap.
    CHECK(!validate_video_rgb_buffer_bytes(2, 5, 1, &bytes, &err, 0));
    CHECK(!validate_video_rgb_buffer_bytes(2, 5, 1, &bytes, &err, -10));
    CHECK(validate_video_rgb_buffer_bytes(2, 5, 1, &bytes, &err, 30));
    CHECK(bytes == 30);
    CHECK(!validate_video_rgb_buffer_bytes(2, 5, 2, &bytes, &err, 30));
    return 0;
}

static int test_video_pcm_bounds() {
    using namespace mobiinfer::image_video;
    int32_t samples = -1;
    std::string err;

    // Audio metadata bounds (sampleRate / channels <= INT32_MAX).
    const uint32_t kIntMax = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
    CHECK(validate_video_audio_metadata(0u, 0u, &err));
    CHECK(validate_video_audio_metadata(32000u, 2u, &err));
    CHECK(validate_video_audio_metadata(kIntMax, kIntMax, &err));
    err.clear();
    CHECK(!validate_video_audio_metadata(kIntMax + 1u, 2u, &err));
    CHECK(!err.empty());
    err.clear();
    CHECK(!validate_video_audio_metadata(32000u, kIntMax + 1u, &err));
    CHECK(!err.empty());

    // 6.6s @ 32 kHz stereo = 211200 * 2 = 422400 samples.
    CHECK(validate_video_pcm_samples(211200u, 2u, &samples, &err));
    CHECK(samples == 422400);

    // Exact INT32_MAX boundary for stereo.
    const uint64_t max_stereo = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) / 2u;
    CHECK(validate_video_pcm_samples(max_stereo, 2u, &samples, &err));
    CHECK(samples == static_cast<int32_t>(max_stereo * 2u));

    samples = 777;
    CHECK(!validate_video_pcm_samples(max_stereo + 1u, 2u, &samples, &err));
    CHECK(samples == 777);

    // Zero and extreme 64-bit overflow values must fail cleanly without wrapping.
    CHECK(!validate_video_pcm_samples(0u, 2u, &samples, &err));
    CHECK(!validate_video_pcm_samples(100u, 0u, &samples, &err));
    CHECK(!validate_video_pcm_samples(std::numeric_limits<uint64_t>::max(), 2u, &samples, &err));
    CHECK(!validate_video_pcm_samples(1024u, std::numeric_limits<uint32_t>::max(), &samples, &err));
    return 0;
}

static int test_video_gen_request_validation() {
    using namespace mobiinfer::image_video;
    std::string err;
    const float valid_sigmas[3] = {1.0f, 0.8571429f, 0.0f};

    CHECK(validate_video_gen_request(512, 288, 158, 24, 2, 1.0f, valid_sigmas, 3, 320, 288, &err));
    CHECK(validate_video_gen_request(512, 288, 56, 24, 0, -1.0f, nullptr, 0, 0, 0, &err));
    CHECK(validate_video_gen_request(512, 288, 56, 240, 2, 1.0f, nullptr, 0, 256, 288, &err));

    // Reject bad dimensions, fps, steps, non-finite cfg, bad tiles, and non-finite sigmas.
    CHECK(!validate_video_gen_request(0, 288, 56, 24, 2, 1.0f, nullptr, 0, 256, 288, &err));
    CHECK(!validate_video_gen_request(4096, 4096, 43, 24, 2, 1.0f, nullptr, 0, 256, 288, &err));
    CHECK(!validate_video_gen_request(512, 288, 56, 0, 2, 1.0f, nullptr, 0, 256, 288, &err));
    CHECK(!validate_video_gen_request(512, 288, 56, 241, 2, 1.0f, nullptr, 0, 256, 288, &err));
    CHECK(!validate_video_gen_request(512, 288, 56, 24, 513, 1.0f, nullptr, 0, 256, 288, &err));
    CHECK(!validate_video_gen_request(512, 288, 56, 24, 2, std::numeric_limits<float>::quiet_NaN(), nullptr, 0, 256, 288, &err));
    CHECK(!validate_video_gen_request(512, 288, 56, 24, 2, std::numeric_limits<float>::infinity(), nullptr, 0, 256, 288, &err));
    CHECK(!validate_video_gen_request(512, 288, 56, 24, 2, -std::numeric_limits<float>::infinity(), nullptr, 0, 256, 288, &err));
    CHECK(!validate_video_gen_request(512, 288, 56, 24, 2, 100.5f, nullptr, 0, 256, 288, &err));
    CHECK(!validate_video_gen_request(512, 288, 56, 24, 2, 1.0f, nullptr, 0, -1, 288, &err));
    CHECK(!validate_video_gen_request(512, 288, 56, 24, 2, 1.0f, nullptr, 0, 256, 4097, &err));
    CHECK(!validate_video_gen_request(512, 288, 56, 24, 2, 1.0f, nullptr, 2, 256, 288, &err));

    const float nan_sigmas[3] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f};
    const float inf_sigmas[2] = {std::numeric_limits<float>::infinity(), 0.0f};
    CHECK(!validate_video_gen_request(512, 288, 56, 24, 2, 1.0f, nan_sigmas, 3, 256, 288, &err));
    CHECK(!validate_video_gen_request(512, 288, 56, 24, 2, 1.0f, inf_sigmas, 2, 256, 288, &err));
    return 0;
}

static int test_video_runtime_capability_policy() {
    using namespace mobiinfer::image_video;
    const std::string h3_be   = "diffusion=HTP0,te=cpu,vae=HTP0";
    const std::string dual_be = "diffusion=HTP0,te=HTP1,vae=HTP0";
    const std::string large_mbuf = "3072M,1536M,6144M";
    const std::string small_mbuf = "128M,512M,1024M";

    imagegen_runtime_config_v1 rt;
    imagegen_policy_resolution_v1 policy;
    std::string arch;

    // 1. Legacy v69 / v68 and non-ready HTP status must be rejected.
    CHECK(!configure_video_runtime(
        69, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_RAM_TIER_16G, IMAGEGEN_VMEM_TIER_STANDARD,
        IMAGEGEN_CAP_FLAG_NONE, h3_be, "", false, 0, false, 0, rt, policy, arch));
    CHECK(!configure_video_runtime(
        0, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_RAM_TIER_16G, IMAGEGEN_VMEM_TIER_STANDARD,
        IMAGEGEN_CAP_FLAG_NONE, h3_be, "", false, 0, false, 0, rt, policy, arch));
    CHECK(!configure_video_runtime(
        79, IMAGEGEN_BACKEND_STATUS_PENDING, IMAGEGEN_RAM_TIER_16G, IMAGEGEN_VMEM_TIER_STANDARD,
        IMAGEGEN_CAP_FLAG_NONE, h3_be, "", false, 0, false, 0, rt, policy, arch));

    // 2. Quarantined Hexagon and <=6 GB RAM must be rejected.
    CHECK(!configure_video_runtime(
        81, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_RAM_TIER_16G, IMAGEGEN_VMEM_TIER_HIGH,
        IMAGEGEN_CAP_FLAG_HEXAGON_QUARANTINED, h3_be, "", false, 0, false, 0, rt, policy, arch));
    CHECK(!configure_video_runtime(
        79, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_RAM_TIER_LE_6G, IMAGEGEN_VMEM_TIER_NONE,
        IMAGEGEN_CAP_FLAG_NONE, h3_be, "", false, 0, false, 0, rt, policy, arch));

    // 3. Invalid negative enum values must be rejected.
    CHECK(!configure_video_runtime(
        79, -1, IMAGEGEN_RAM_TIER_16G, IMAGEGEN_VMEM_TIER_STANDARD,
        IMAGEGEN_CAP_FLAG_NONE, h3_be, "", false, 0, false, 0, rt, policy, arch));

    // 4. Dual HTP placement rejected without DUAL_HTP_SUPPORTED.
    CHECK(!configure_video_runtime(
        81, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_RAM_TIER_16G, IMAGEGEN_VMEM_TIER_HIGH,
        IMAGEGEN_CAP_FLAG_NONE, dual_be, "", false, 0, false, 0, rt, policy, arch));

    // 5. Ready v79 16 GB configures "v79" arch, conv2d=1, oppoll=0, profile/batch_stats.
    CHECK(configure_video_runtime(
        79, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_RAM_TIER_16G, IMAGEGEN_VMEM_TIER_STANDARD,
        IMAGEGEN_CAP_FLAG_NONE, h3_be, "", false, 0, true, 2, rt, policy, arch));
    CHECK(arch == "v79");
    CHECK(rt.hexagon_conv2d == 1);
    CHECK(rt.hexagon_oppoll == 0);
    CHECK(rt.hexagon_profile == 2);
    CHECK(rt.hexagon_batch_stats == 1);
    CHECK(rt.capacity_margin_mb == 64);
    CHECK(policy.allow_hexagon == 1u);
    CHECK(policy.effective_vmem_tier == IMAGEGEN_VMEM_TIER_STANDARD);

    // 6. HyperOS DMA-BUF cap clamps MBUF, refuses oversized overrides, and accepts smaller overrides.
    CHECK(configure_video_runtime(
        81, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_RAM_TIER_16G, IMAGEGEN_VMEM_TIER_HIGH,
        IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP, h3_be, large_mbuf, true, 7, false, 0, rt, policy, arch));
    CHECK(arch == "v81");
    CHECK(rt.hexagon_conv2d == 1);
    CHECK(rt.hexagon_oppoll == 7);
    CHECK(rt.hexagon_profile == -1);
    CHECK(rt.capacity_margin_mb == 768);
    CHECK(rt.hexagon_mbuf != nullptr && std::string(rt.hexagon_mbuf) == "256M,512M,1280M");

    CHECK(configure_video_runtime(
        81, IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_RAM_TIER_16G, IMAGEGEN_VMEM_TIER_HIGH,
        IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP, h3_be, small_mbuf, false, 0, false, 0, rt, policy, arch));
    CHECK(rt.hexagon_mbuf != nullptr && std::string(rt.hexagon_mbuf) == small_mbuf);
    CHECK(policy.mbuf_dyn_bytes == 128LL * imagegen_policy::kMiB);

    return 0;
}

int main() {
    if (test_video_rgb_buffer_bounds() != 0) return 1;
    if (test_video_pcm_bounds() != 0) return 1;
    if (test_video_gen_request_validation() != 0) return 1;
    if (test_video_runtime_capability_policy() != 0) return 1;
    std::printf("test-image-video-guard: ALL PASS\n");
    return 0;
}
