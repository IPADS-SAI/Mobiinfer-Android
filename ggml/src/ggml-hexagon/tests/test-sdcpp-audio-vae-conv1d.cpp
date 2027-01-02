#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>

#include "ggml-hexagon-sd-config.h"
#include "htp-ops.h"
#include "conv1d-ops.h"
#include "dwconv1d-ops.h"

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

static int test_abi_version() {
    CHECK(HTP_IMG_IFACE_ABI_VERSION >= 6u);
    CHECK(HTP_OP_DWCONV1D < HTP_OP_INVALID);
    CHECK(HTP_OP_CONV1D < HTP_OP_INVALID);
    CHECK(HTP_OP_DWCONV1D != HTP_OP_CONV1D);
    return 0;
}

static int test_sd_config_conv1d_toggles() {
    // Defaults: all three audio/1D conv fusion toggles enabled.
    {
        ggml_hexagon_sd_runtime_overrides ov{};
        auto cfg = ggml_hexagon_sd_resolve_config(
            81, ov, [](const char *) -> const char * { return nullptr; });
        CHECK(cfg.dwconv1d_fused);
        CHECK(cfg.dwconv1d_padfuse);
        CHECK(cfg.conv1d_fused);
    }
    // Legacy SD_H3_* fallback disables each toggle independently.
    {
        std::unordered_map<std::string, std::string> env = {
            { "SD_H3_DWCONV1D_FUSED",   "0" },
            { "SD_H3_DWCONV1D_PADFUSE", "0" },
            { "SD_H3_CONV1D_FUSED",     "0" },
        };
        ggml_hexagon_sd_runtime_overrides ov{};
        auto cfg = ggml_hexagon_sd_resolve_config(
            81, ov, [&](const char * k) -> const char * {
                auto it = env.find(k ? k : "");
                return it == env.end() ? nullptr : it->second.c_str();
            });
        CHECK(!cfg.dwconv1d_fused);
        CHECK(!cfg.dwconv1d_padfuse);
        CHECK(!cfg.conv1d_fused);
    }
    // SD_HEXAGON_* takes precedence over SD_H3_*.
    {
        std::unordered_map<std::string, std::string> env = {
            { "SD_H3_DWCONV1D_FUSED",        "0" },
            { "SD_HEXAGON_DWCONV1D_FUSED",   "1" },
            { "SD_H3_DWCONV1D_PADFUSE",      "1" },
            { "SD_HEXAGON_DWCONV1D_PADFUSE", "0" },
            { "SD_H3_CONV1D_FUSED",          "0" },
            { "SD_HEXAGON_CONV1D_FUSED",     "1" },
        };
        ggml_hexagon_sd_runtime_overrides ov{};
        auto cfg = ggml_hexagon_sd_resolve_config(
            81, ov, [&](const char * k) -> const char * {
                auto it = env.find(k ? k : "");
                return it == env.end() ? nullptr : it->second.c_str();
            });
        CHECK(cfg.dwconv1d_fused);
        CHECK(!cfg.dwconv1d_padfuse);
        CHECK(cfg.conv1d_fused);
    }
    return 0;
}

static int test_conv1d_plan_and_layout() {
    struct htp_conv1d_kernel_params kp;
    std::memset(&kp, 0, sizeof(kp));

    // Mode 1 (IC*KW % 64 == 0): IC=16, KW=4 -> K=64, IW=128, pad=1, stride=1, dilation=1 -> OW=127
    CHECK(htp_conv1d_plan_build(
        128, 127, 16, 32, 4, 1, 1, 1,
        128 * 4, 64 * 4, 127 * 4,
        4, 2ULL * 1024 * 1024, &kp));
    CHECK(kp.gather_mode == 1u);
    CHECK(kp.gather_period == 1u);
    CHECK(kp.tile_out >= HTP_CONV1D_TILE_STEP && (kp.tile_out % HTP_CONV1D_TILE_STEP) == 0u);
    struct htp_conv1d_vtcm_layout L;
    htp_conv1d_vtcm_layout_build(&kp, &L);
    CHECK(L.x_c16_bytes > 0 && L.x_c16_bytes <= UINT16_MAX);
    CHECK((uint64_t) L.act_bytes + (uint64_t) L.per_thread * kp.n_threads == kp.vtcm_total);
    CHECK(kp.vtcm_total <= 2ULL * 1024 * 1024);

    // Mode 2 (IC*KW % 64 != 0) with non-64B dst_oc_stride (ow=33 -> 132 B)
    CHECK(htp_conv1d_plan_build(
        65, 33, 6, 11, 7, 2, 3, 1,
        65 * 4, 42 * 4, 33 * 4,
        4, 2ULL * 1024 * 1024, &kp));
    CHECK(kp.gather_mode == 2u);
    CHECK(kp.gather_period == 1u);
    htp_conv1d_vtcm_layout_build(&kp, &L);
    CHECK(L.x_c16_bytes <= UINT16_MAX);
    CHECK(L.per_thread == kp.vtcm_per_thread);

    // Tight VTCM shrinks tile_out cleanly and rejects impossible budgets.
    CHECK(!htp_conv1d_plan_build(
        128, 127, 16, 32, 4, 1, 1, 1,
        128 * 4, 64 * 4, 127 * 4,
        4, 1024, &kp));

    // Reject invalid params: null kp, IC < 2, KW > 32, misaligned stride, bad OW, zero vtcm.
    CHECK(!htp_conv1d_plan_build(128, 127, 16, 32, 4, 1, 1, 1, 128 * 4, 64 * 4, 127 * 4, 4, 2ULL << 20, nullptr));
    CHECK(!htp_conv1d_plan_build(128, 127, 1, 32, 4, 1, 1, 1, 128 * 4, 4 * 4, 127 * 4, 4, 2ULL << 20, &kp));
    CHECK(!htp_conv1d_plan_build(128, 97, 2, 8, 33, 1, 0, 1, 128 * 4, 66 * 4, 97 * 4, 4, 2ULL << 20, &kp));
    CHECK(!htp_conv1d_plan_build(128, 127, 16, 32, 4, 1, 1, 1, 128 * 4 + 2, 64 * 4, 127 * 4, 4, 2ULL << 20, &kp));
    CHECK(!htp_conv1d_plan_build(128, 120, 16, 32, 4, 1, 1, 1, 128 * 4, 64 * 4, 120 * 4, 4, 2ULL << 20, &kp));
    CHECK(!htp_conv1d_plan_build(128, 127, 16, 32, 4, 1, 1, 1, 128 * 4, 64 * 4, 127 * 4, 4, 0, &kp));
    return 0;
}

static int test_dwconv1d_layout() {
    for (uint32_t stride : { 1u, 2u }) {
        for (uint32_t preload : { 0u, 1u }) {
            struct htp_dwconv1d_kernel_params kp;
            std::memset(&kp, 0, sizeof(kp));
            kp.n_threads      = 4;
            kp.kernel         = 12;
            kp.iw             = 256;
            kp.ow             = stride == 1u ? 256 : 128;
            kp.channels       = 64;
            kp.stride         = stride;
            kp.pad            = 5;
            kp.pad_mode       = 1;
            kp.tile_out       = 64;
            kp.filter_preload = preload;
            kp.filter_bytes   = preload ? (64u * 12u * 4u) : 0u;

            struct htp_dwconv1d_vtcm_layout L;
            htp_dwconv1d_vtcm_layout_build(&kp, &L);
            CHECK(L.flt == 0);
            CHECK((L.raw & 255u) == 0 && L.raw > L.flt);
            CHECK((L.xq & 255u) == 0 && L.xq > L.raw);
            CHECK((L.out & 255u) == 0 && L.out > L.xq);
            CHECK((L.total & 255u) == 0 && L.total > L.out);
            const size_t raw_floats = htp_dwconv1d_raw_floats(&kp);
            CHECK((raw_floats & 63u) == 0);
            CHECK(L.xq - L.raw >= raw_floats * sizeof(float));
            CHECK(L.total - L.out >= kp.tile_out * sizeof(float));
        }
    }
    return 0;
}

int main() {
    if (test_abi_version() != 0) return 1;
    if (test_sd_config_conv1d_toggles() != 0) return 1;
    if (test_conv1d_plan_and_layout() != 0) return 1;
    if (test_dwconv1d_layout() != 0) return 1;
    std::printf("test-sdcpp-audio-vae-conv1d: PASS\n");
    return 0;
}
