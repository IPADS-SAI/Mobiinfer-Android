#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>

#include "ggml-hexagon-sd-config.h"
#include "htp-ops.h"
#include "matmul-ops.h"
#include "unary-ops.h"

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

static int test_abi_and_epilogue_contract() {
    // Coordinated wire ABI versioning: #1062 (Audio VAE) = 6u, #1067 (Video VAE) = 7u, #1071 (DiT) = 8u.
    CHECK(HTP_IMG_IFACE_ABI_VERSION >= 7u);
    CHECK(sizeof(struct htp_mm_kernel_params) <= HTP_OP_MAX_KERN_PARAMS * sizeof(int32_t));
    CHECK(HTP_MM_EPI_QKV_INTERLEAVED_QK_ROPE_V_F16 == 6);
    CHECK(HTP_MM_EPI_VAE_FFN_SWIGLU == 7);
    CHECK(HTP_MM_EPI_LINEAR_GATE_RESIDUAL == 8);

    struct htp_mm_kernel_params kp;
    std::memset(&kp, 0, sizeof(kp));
    CHECK(!htp_mm_epi_compact_f16(&kp));
    CHECK(!htp_mm_epi_vae_act_norm(&kp));
    kp.epi_reserved[0] = HTP_MM_EPI_FLAG_INTERLEAVED_QKV | HTP_MM_EPI_FLAG_WEIGHTLESS_RMS |
                         HTP_MM_EPI_FLAG_BIAS | HTP_MM_EPI_FLAG_PARTIAL_ROPE | HTP_MM_EPI_FLAG_KV_F16;
    kp.epi_reserved[1] = 16;
    kp.epi_reserved[2] = HTP_MM_EPI_RESERVED_COMPACT_F16 | HTP_MM_EPI_RESERVED_ACT_NORM_PRE;
    CHECK(htp_mm_epi_compact_f16(&kp));
    CHECK(htp_mm_epi_vae_act_norm(&kp));
    CHECK(htp_mm_epi_vae_flags(&kp) == kp.epi_reserved[0]);
    CHECK(htp_mm_epi_vae_half_dim(&kp) == 16);
    return 0;
}

static int test_sd_config_video_vae_toggles() {
    // Defaults: all Video VAE fusion & F16 pre-tiling toggles enabled.
    {
        ggml_hexagon_sd_runtime_overrides ov{};
        auto cfg = ggml_hexagon_sd_resolve_config(
            81, ov, [](const char *) -> const char * { return nullptr; });
        CHECK(cfg.f16_pretile);
        CHECK(cfg.vae_gate_epi_fused);
        CHECK(cfg.vae_ffn_swiglu_fused);
        CHECK(cfg.vae_qkv_epi_fused);
        CHECK(cfg.vae_act_norm_fold);
        CHECK(cfg.vae_qkv_kv_f16);
    }
    // Legacy SD_* fallback disables each toggle independently.
    {
        std::unordered_map<std::string, std::string> env = {
            { "SD_F16_PRETILE",          "0" },
            { "SD_VAE_GATE_EPI_FUSED",   "0" },
            { "SD_VAE_FFN_SWIGLU_FUSED", "0" },
            { "SD_VAE_QKV_EPI_FUSED",    "0" },
            { "SD_VAE_ACT_NORM_FOLD",    "0" },
            { "SD_VAE_QKV_KV_F16",       "0" },
        };
        ggml_hexagon_sd_runtime_overrides ov{};
        auto cfg = ggml_hexagon_sd_resolve_config(
            81, ov, [&](const char * k) -> const char * {
                auto it = env.find(k ? k : "");
                return it == env.end() ? nullptr : it->second.c_str();
            });
        CHECK(!cfg.f16_pretile);
        CHECK(!cfg.vae_gate_epi_fused);
        CHECK(!cfg.vae_ffn_swiglu_fused);
        CHECK(!cfg.vae_qkv_epi_fused);
        CHECK(!cfg.vae_act_norm_fold);
        CHECK(!cfg.vae_qkv_kv_f16);
    }
    // SD_HEXAGON_* takes precedence over legacy SD_* names.
    {
        std::unordered_map<std::string, std::string> env = {
            { "SD_F16_PRETILE",                  "0" },
            { "SD_HEXAGON_F16_PRETILE",          "1" },
            { "SD_VAE_GATE_EPI_FUSED",           "1" },
            { "SD_HEXAGON_VAE_GATE_EPI_FUSED",   "0" },
            { "SD_VAE_FFN_SWIGLU_FUSED",         "0" },
            { "SD_HEXAGON_VAE_FFN_SWIGLU_FUSED", "1" },
            { "SD_VAE_QKV_EPI_FUSED",            "1" },
            { "SD_HEXAGON_VAE_QKV_EPI_FUSED",    "0" },
            { "SD_VAE_ACT_NORM_FOLD",            "0" },
            { "SD_HEXAGON_VAE_ACT_NORM_FOLD",    "1" },
            { "SD_VAE_QKV_KV_F16",               "1" },
            { "SD_HEXAGON_VAE_QKV_KV_F16",       "0" },
        };
        ggml_hexagon_sd_runtime_overrides ov{};
        auto cfg = ggml_hexagon_sd_resolve_config(
            81, ov, [&](const char * k) -> const char * {
                auto it = env.find(k ? k : "");
                return it == env.end() ? nullptr : it->second.c_str();
            });
        CHECK(cfg.f16_pretile);
        CHECK(!cfg.vae_gate_epi_fused);
        CHECK(cfg.vae_ffn_swiglu_fused);
        CHECK(!cfg.vae_qkv_epi_fused);
        CHECK(cfg.vae_act_norm_fold);
        CHECK(!cfg.vae_qkv_kv_f16);
    }
    return 0;
}

static int test_hmx_2d_solver_n_dst_bufs() {
    size_t mc2 = 0, nc2 = 0, vtcm2 = 0;
    size_t mc4 = 0, nc4 = 0, vtcm4 = 0;
    int at2 = 0, at4 = 0;
    const size_t budget = 4ULL * 1024 * 1024;
    CHECK(htp_mm_hmx_solve_2d_params_n(
        HTP_TYPE_F16, 512, 0, 2048, 256, 256, 4, true, false,
        HTP_MM_HMX_TILE_SIZE, 2048 * 4, true, budget,
        0, 0, 0, &mc2, &nc2, &at2, &vtcm2, 64, 2048, 2));
    CHECK(htp_mm_hmx_solve_2d_params_n(
        HTP_TYPE_F16, 512, 0, 2048, 256, 256, 4, true, false,
        HTP_MM_HMX_TILE_SIZE, 2048 * 4, true, budget,
        0, 0, 0, &mc4, &nc4, &at4, &vtcm4, 64, 2048, 4));
    CHECK(vtcm2 <= budget && vtcm4 <= budget);
    CHECK(mc2 > 0 && nc2 > 0 && (nc2 % 64u) == 0);
    CHECK(mc4 > 0 && nc4 > 0 && (nc4 % 64u) == 0);
    return 0;
}

int main() {
    if (test_abi_and_epilogue_contract() != 0) return 1;
    if (test_sd_config_video_vae_toggles() != 0) return 1;
    if (test_hmx_2d_solver_n_dst_bufs() != 0) return 1;
    std::printf("test-sdcpp-video-vae-config: PASS\n");
    return 0;
}
