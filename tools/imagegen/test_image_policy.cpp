#include "image_policy.h"
#include "imagegen.h"
#include "../../Android-App/MobiInfer-Android/app/src/main/cpp/android_env_guard.h"
#include "../../src/moe/sd_moe_abi.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>

// C ABI layout freeze for imagegen_gen_params: new fields must only be appended
// at the tail so prebuilt JNI/host callers never observe shifted field offsets.
static_assert(std::is_standard_layout_v<imagegen_gen_params>,
              "imagegen_gen_params must remain standard-layout for C ABI");
static_assert(std::is_trivially_copyable_v<imagegen_gen_params>,
              "imagegen_gen_params must remain trivially copyable for C ABI");
static_assert(offsetof(imagegen_gen_params, prompt) == 0,
              "imagegen_gen_params.prompt must stay at offset 0");
static_assert(offsetof(imagegen_gen_params, negative_prompt) > offsetof(imagegen_gen_params, prompt));
static_assert(offsetof(imagegen_gen_params, width) > offsetof(imagegen_gen_params, negative_prompt));
static_assert(offsetof(imagegen_gen_params, height) > offsetof(imagegen_gen_params, width));
static_assert(offsetof(imagegen_gen_params, steps) > offsetof(imagegen_gen_params, height));
static_assert(offsetof(imagegen_gen_params, cfg_scale) > offsetof(imagegen_gen_params, steps));
static_assert(offsetof(imagegen_gen_params, seed) > offsetof(imagegen_gen_params, cfg_scale));
static_assert(offsetof(imagegen_gen_params, vae_tiling) > offsetof(imagegen_gen_params, seed));
static_assert(offsetof(imagegen_gen_params, on_step) > offsetof(imagegen_gen_params, vae_tiling));
static_assert(offsetof(imagegen_gen_params, on_step_user_data) > offsetof(imagegen_gen_params, on_step));
static_assert(offsetof(imagegen_gen_params, on_preview) > offsetof(imagegen_gen_params, on_step_user_data));
static_assert(offsetof(imagegen_gen_params, on_preview_user_data) > offsetof(imagegen_gen_params, on_preview));
static_assert(offsetof(imagegen_gen_params, vae_tile_size) > offsetof(imagegen_gen_params, on_preview_user_data));
static_assert(offsetof(imagegen_gen_params, vae_tile_overlap) > offsetof(imagegen_gen_params, vae_tile_size));
#if defined(__LP64__)
static_assert(offsetof(imagegen_gen_params, prompt) == 0);
static_assert(offsetof(imagegen_gen_params, negative_prompt) == 8);
static_assert(offsetof(imagegen_gen_params, width) == 16);
static_assert(offsetof(imagegen_gen_params, height) == 20);
static_assert(offsetof(imagegen_gen_params, steps) == 24);
static_assert(offsetof(imagegen_gen_params, cfg_scale) == 28);
static_assert(offsetof(imagegen_gen_params, seed) == 32);
static_assert(offsetof(imagegen_gen_params, vae_tiling) == 40);
static_assert(offsetof(imagegen_gen_params, on_step) == 48);
static_assert(offsetof(imagegen_gen_params, on_step_user_data) == 56);
static_assert(offsetof(imagegen_gen_params, on_preview) == 64);
static_assert(offsetof(imagegen_gen_params, on_preview_user_data) == 72);
static_assert(offsetof(imagegen_gen_params, vae_tile_size) == 80);
static_assert(offsetof(imagegen_gen_params, vae_tile_overlap) == 84);
static_assert(sizeof(imagegen_gen_params) == 88,
              "imagegen_gen_params LP64 ABI size changed; update ABI tests if intentionally extended");
#endif

// Freeze the public imagegen initialization ABI. These structures cross the
// JNI shared-library boundary and may only grow through an explicitly versioned
// entrypoint or an append-only tail extension.
static_assert(std::is_standard_layout_v<imagegen_params>);
static_assert(std::is_trivially_copyable_v<imagegen_params>);
static_assert(offsetof(imagegen_params, diffusion_model_path) == 0);
static_assert(offsetof(imagegen_params, llm_path) > offsetof(imagegen_params, diffusion_model_path));
static_assert(offsetof(imagegen_params, vae_path) > offsetof(imagegen_params, llm_path));
static_assert(offsetof(imagegen_params, tokenizer) > offsetof(imagegen_params, vae_path));
static_assert(offsetof(imagegen_params, n_threads) > offsetof(imagegen_params, tokenizer));
static_assert(offsetof(imagegen_params, wtype) > offsetof(imagegen_params, n_threads));
static_assert(offsetof(imagegen_params, backend) > offsetof(imagegen_params, wtype));
static_assert(offsetof(imagegen_params, enable_mmap) > offsetof(imagegen_params, backend));
static_assert(offsetof(imagegen_params, conv_direct_mode) > offsetof(imagegen_params, enable_mmap));
static_assert(offsetof(imagegen_params, release_te_after_encode) > offsetof(imagegen_params, conv_direct_mode));
static_assert(offsetof(imagegen_params, keep_te_after_encode) > offsetof(imagegen_params, release_te_after_encode));
static_assert(offsetof(imagegen_params, params_backend) > offsetof(imagegen_params, keep_te_after_encode));
static_assert(offsetof(imagegen_params, hexagon_arch) > offsetof(imagegen_params, params_backend));
static_assert(offsetof(imagegen_params, on_load_step) > offsetof(imagegen_params, hexagon_arch));
static_assert(offsetof(imagegen_params, on_load_step_user_data) > offsetof(imagegen_params, on_load_step));

static_assert(std::is_standard_layout_v<imagegen_moe_params>);
static_assert(std::is_trivially_copyable_v<imagegen_moe_params>);
static_assert(offsetof(imagegen_moe_params, embeddings_connectors_path) == 0);
static_assert(offsetof(imagegen_moe_params, moe_mode) == 8);
static_assert(offsetof(imagegen_moe_params, reserved) == 12);
static_assert(offsetof(imagegen_moe_params, moe_provider) == 16);
static_assert(offsetof(imagegen_moe_params, moe_session) == 24);

static_assert(std::is_standard_layout_v<sd_moe_layer_v1>);
static_assert(std::is_trivially_copyable_v<sd_moe_layer_v1>);
static_assert(offsetof(sd_moe_layer_v1, abi_version) == 0);
static_assert(offsetof(sd_moe_layer_v1, struct_bytes) == 4);
static_assert(offsetof(sd_moe_layer_v1, generation) == 8);
static_assert(offsetof(sd_moe_layer_v1, component) == 16);
static_assert(offsetof(sd_moe_layer_v1, component_len) == 24);
static_assert(offsetof(sd_moe_layer_v1, layer_path) == 32);
static_assert(offsetof(sd_moe_layer_v1, layer_path_len) == 40);
static_assert(offsetof(sd_moe_layer_v1, pack_id) == 48);
static_assert(offsetof(sd_moe_layer_v1, pack_id_len) == 56);
static_assert(offsetof(sd_moe_layer_v1, gate_tensor_name) == 64);
static_assert(offsetof(sd_moe_layer_v1, gate_tensor_name_len) == 72);
static_assert(offsetof(sd_moe_layer_v1, up_tensor_name) == 80);
static_assert(offsetof(sd_moe_layer_v1, up_tensor_name_len) == 88);
static_assert(offsetof(sd_moe_layer_v1, down_tensor_name) == 96);
static_assert(offsetof(sd_moe_layer_v1, down_tensor_name_len) == 104);
static_assert(offsetof(sd_moe_layer_v1, hidden) == 108);
static_assert(offsetof(sd_moe_layer_v1, intermediate) == 112);
static_assert(offsetof(sd_moe_layer_v1, num_experts) == 116);
static_assert(offsetof(sd_moe_layer_v1, top_k) == 120);
static_assert(offsetof(sd_moe_layer_v1, layout) == 124);
static_assert(offsetof(sd_moe_layer_v1, activation) == 128);
static_assert(offsetof(sd_moe_layer_v1, weight_apply) == 132);
static_assert(offsetof(sd_moe_layer_v1, gate_dtype) == 136);
static_assert(offsetof(sd_moe_layer_v1, up_dtype) == 140);
static_assert(offsetof(sd_moe_layer_v1, down_dtype) == 144);
static_assert(offsetof(sd_moe_layer_v1, flags) == 148);

static_assert(std::is_standard_layout_v<sd_moe_call_v1>);
static_assert(std::is_trivially_copyable_v<sd_moe_call_v1>);
static_assert(offsetof(sd_moe_call_v1, abi_version) == 0);
static_assert(offsetof(sd_moe_call_v1, struct_bytes) == 4);
static_assert(offsetof(sd_moe_call_v1, request_id) == 8);
static_assert(offsetof(sd_moe_call_v1, generation) == 16);
static_assert(offsetof(sd_moe_call_v1, layer_handle) == 24);
static_assert(offsetof(sd_moe_call_v1, rows) == 32);
static_assert(offsetof(sd_moe_call_v1, hidden) == 36);
static_assert(offsetof(sd_moe_call_v1, top_k) == 40);
static_assert(offsetof(sd_moe_call_v1, reserved) == 44);
static_assert(offsetof(sd_moe_call_v1, x) == 48);
static_assert(offsetof(sd_moe_call_v1, logical_ids) == 56);
static_assert(offsetof(sd_moe_call_v1, weights) == 64);
static_assert(offsetof(sd_moe_call_v1, y) == 72);
static_assert(offsetof(sd_moe_call_v1, x_bytes) == 80);
static_assert(offsetof(sd_moe_call_v1, ids_bytes) == 88);
static_assert(offsetof(sd_moe_call_v1, weights_bytes) == 96);
static_assert(offsetof(sd_moe_call_v1, y_bytes) == 104);

static_assert(std::is_standard_layout_v<sd_moe_provider_v1>);
static_assert(std::is_trivially_copyable_v<sd_moe_provider_v1>);
static_assert(offsetof(sd_moe_provider_v1, abi_version) == 0);
static_assert(offsetof(sd_moe_provider_v1, struct_bytes) == 4);
static_assert(offsetof(sd_moe_provider_v1, prepare) == 8);
static_assert(offsetof(sd_moe_provider_v1, run) == 16);
static_assert(offsetof(sd_moe_provider_v1, cancel) == 24);
static_assert(offsetof(sd_moe_provider_v1, drain) == 32);
static_assert(offsetof(sd_moe_provider_v1, release) == 40);

static_assert(std::is_standard_layout_v<sd_moe_config_t>);
static_assert(std::is_trivially_copyable_v<sd_moe_config_t>);
static_assert(offsetof(sd_moe_config_t, mode) == 0);
static_assert(offsetof(sd_moe_config_t, reserved) == 4);
static_assert(offsetof(sd_moe_config_t, provider) == 8);
static_assert(offsetof(sd_moe_config_t, session) == 16);

#if defined(__LP64__)
static_assert(offsetof(imagegen_params, diffusion_model_path) == 0);
static_assert(offsetof(imagegen_params, llm_path) == 8);
static_assert(offsetof(imagegen_params, vae_path) == 16);
static_assert(offsetof(imagegen_params, tokenizer) == 24);
static_assert(offsetof(imagegen_params, n_threads) == 32);
static_assert(offsetof(imagegen_params, wtype) == 40);
static_assert(offsetof(imagegen_params, backend) == 48);
static_assert(offsetof(imagegen_params, enable_mmap) == 56);
static_assert(offsetof(imagegen_params, conv_direct_mode) == 64);
static_assert(offsetof(imagegen_params, release_te_after_encode) == 72);
static_assert(offsetof(imagegen_params, keep_te_after_encode) == 73);
static_assert(offsetof(imagegen_params, params_backend) == 80);
static_assert(offsetof(imagegen_params, hexagon_arch) == 88);
static_assert(offsetof(imagegen_params, on_load_step) == 96);
static_assert(offsetof(imagegen_params, on_load_step_user_data) == 104);
static_assert(offsetof(imagegen_moe_params, embeddings_connectors_path) == 0);
static_assert(offsetof(imagegen_moe_params, moe_mode) == 8);
static_assert(offsetof(imagegen_moe_params, reserved) == 12);
static_assert(offsetof(imagegen_moe_params, moe_provider) == 16);
static_assert(offsetof(imagegen_moe_params, moe_session) == 24);
static_assert(sizeof(imagegen_params) == 112);
static_assert(sizeof(imagegen_moe_params) == 32);
static_assert(sizeof(sd_moe_layer_v1) == 152);
static_assert(sizeof(sd_moe_call_v1) == 112);
static_assert(sizeof(sd_moe_provider_v1) == 48);
static_assert(sizeof(sd_moe_config_t) == 24);
#endif

// C ABI layout freeze for imagegen_runtime_config_v1: append-only so older
// callers passing a smaller struct_bytes remain binary-compatible.
static_assert(std::is_standard_layout_v<imagegen_runtime_config_v1>,
              "imagegen_runtime_config_v1 must remain standard-layout for C ABI");
static_assert(std::is_trivially_copyable_v<imagegen_runtime_config_v1>,
              "imagegen_runtime_config_v1 must remain trivially copyable for C ABI");
static_assert(offsetof(imagegen_runtime_config_v1, abi_version) == 0,
              "imagegen_runtime_config_v1.abi_version must stay at offset 0");
static_assert(offsetof(imagegen_runtime_config_v1, struct_bytes) == 4,
              "imagegen_runtime_config_v1.struct_bytes must stay at offset 4");
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_mbuf) > offsetof(imagegen_runtime_config_v1, struct_bytes));
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_hostbuf) > offsetof(imagegen_runtime_config_v1, hexagon_mbuf));
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_conv2d) > offsetof(imagegen_runtime_config_v1, hexagon_hostbuf));
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_parallel_load) > offsetof(imagegen_runtime_config_v1, hexagon_conv2d));
static_assert(offsetof(imagegen_runtime_config_v1, capacity_margin_mb) > offsetof(imagegen_runtime_config_v1, hexagon_parallel_load));
static_assert(offsetof(imagegen_runtime_config_v1, te_cut_stride) > offsetof(imagegen_runtime_config_v1, capacity_margin_mb));
static_assert(offsetof(imagegen_runtime_config_v1, profile_segments) > offsetof(imagegen_runtime_config_v1, te_cut_stride));
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_oppoll) > offsetof(imagegen_runtime_config_v1, profile_segments));
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_profile) > offsetof(imagegen_runtime_config_v1, hexagon_oppoll));
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_batch_stats) > offsetof(imagegen_runtime_config_v1, hexagon_profile));
#if defined(__LP64__)
static_assert(offsetof(imagegen_runtime_config_v1, abi_version) == 0);
static_assert(offsetof(imagegen_runtime_config_v1, struct_bytes) == 4);
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_mbuf) == 8);
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_hostbuf) == 16);
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_conv2d) == 20);
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_parallel_load) == 24);
static_assert(offsetof(imagegen_runtime_config_v1, capacity_margin_mb) == 28);
static_assert(offsetof(imagegen_runtime_config_v1, te_cut_stride) == 32);
static_assert(offsetof(imagegen_runtime_config_v1, profile_segments) == 36);
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_oppoll) == 40);
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_profile) == 44);
static_assert(offsetof(imagegen_runtime_config_v1, hexagon_batch_stats) == 48);
static_assert(sizeof(imagegen_runtime_config_v1) == 56,
              "imagegen_runtime_config_v1 LP64 ABI size changed; update ABI tests if intentionally extended");
#endif

using namespace imagegen_policy;

// Unconditional assertion macro: never elided under -DNDEBUG.
#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, \
                         #cond);                                                   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

static void test_arch_parsing() {
    CHECK(parse_hexagon_arch_version("v85") == 85);
    CHECK(parse_hexagon_arch_version("V81") == 81);
    CHECK(parse_hexagon_arch_version("79") == 79);
    CHECK(parse_hexagon_arch_version(" v73 ") == 73);
    CHECK(parse_hexagon_arch_version("") == 0);
    CHECK(parse_hexagon_arch_version("auto") == 0);
    CHECK(parse_hexagon_arch_version("v81x") == 0);

    CHECK(is_high_vmem_hexagon_arch("v85"));
    CHECK(is_high_vmem_hexagon_arch("v81"));
    CHECK(!is_high_vmem_hexagon_arch("v79"));
    CHECK(!is_high_vmem_hexagon_arch("v75"));
    CHECK(!is_high_vmem_hexagon_arch("v73"));
    CHECK(!is_high_vmem_hexagon_arch(""));
}

static void test_size_token_parsing() {
    CHECK(parse_size_token_bytes("3072M") == 3072LL * kMiB);
    CHECK(parse_size_token_bytes("512MB") == 512LL * kMiB);
    CHECK(parse_size_token_bytes(" 512 mb ") == 512LL * kMiB);
    CHECK(parse_size_token_bytes("4G") == 4LL * kGiB);
    CHECK(parse_size_token_bytes("4GB") == 4LL * kGiB);
    CHECK(parse_size_token_bytes("1.5G") == 1536LL * kMiB);
    CHECK(parse_size_token_bytes("1.5GB") == 1536LL * kMiB);
    CHECK(parse_size_token_bytes("2.5M") == 2560LL * 1024LL);
    CHECK(parse_size_token_bytes("64KB") == 64LL * 1024LL);
    CHECK(parse_size_token_bytes("1024B") == 1024LL);
    CHECK(parse_size_token_bytes("268435456B") == 256LL * kMiB);
    // Unitless tokens default to MiB (matching ggml-hexagon parse_mbuf_size).
    CHECK(parse_size_token_bytes("1536") == 1536LL * kMiB);
    CHECK(parse_size_token_bytes(" 512 ") == 512LL * kMiB);
    CHECK(parse_size_token_bytes("1.5") == 1536LL * 1024LL);
    CHECK(parse_size_token_bytes("512M") == 512LL * kMiB);

    // Invalid / rejected inputs
    CHECK(parse_size_token_bytes("") == 0);
    CHECK(parse_size_token_bytes("0M") == 0);
    CHECK(parse_size_token_bytes("-512M") == 0);
    CHECK(parse_size_token_bytes("NaN") == 0);
    CHECK(parse_size_token_bytes("inf") == 0);
    CHECK(parse_size_token_bytes("0x100M") == 0);
    CHECK(parse_size_token_bytes("512MX") == 0);
    CHECK(parse_size_token_bytes("abc") == 0);

    // MBUF dyn extraction with unitless (MiB), fractional, explicit bytes, & two-letter units
    CHECK(parse_mbuf_dyn_bytes("1536,1536,5120") == 1536LL * kMiB);
    CHECK(parse_mbuf_dyn_bytes("512M,1024M,4G") == 512LL * kMiB);
    CHECK(parse_mbuf_dyn_bytes("1024B,1536,5120") == 0);
    CHECK(parse_mbuf_dyn_bytes("1.5GB,1536MB,5GB") == 1536LL * kMiB);
    CHECK(parse_mbuf_dyn_bytes("512MB,1024MB,4GB") == 512LL * kMiB);
    CHECK(parse_mbuf_total_bytes("3072M,512M,512M") == 512LL * kMiB);
    CHECK(parse_mbuf_total_bytes("3072M,512M") == 0);
}

static void test_mbuf_and_oppoll_policy() {
    // 16 GB v81 / v85 -> 3072M,1536M,6144M and OPPOLL=0
    {
        auto p = resolve_imagegen_hexagon_env(15LL * kGiB, "v81", "", "");
        CHECK(p.mbuf == "3072M,1536M,6144M");
        CHECK(p.mbuf_dyn_bytes == 3072LL * kMiB);
        CHECK(p.oppoll == "0");
        CHECK(!p.mbuf_overridden && !p.oppoll_overridden);
    }
    {
        auto p = resolve_imagegen_hexagon_env(16LL * kGiB, "v85", "", "");
        CHECK(p.mbuf == "3072M,1536M,6144M");
        CHECK(p.mbuf_dyn_bytes == 3072LL * kMiB);
        CHECK(p.oppoll == "0");
    }
    // 12 GB v81 / v85 -> 1536M,1536M,5120M
    {
        auto p = resolve_imagegen_hexagon_env(11LL * kGiB, "v81", "", "");
        CHECK(p.mbuf == "1536M,1536M,5120M");
        CHECK(p.mbuf_dyn_bytes == 1536LL * kMiB);
        CHECK(p.oppoll == "0");
    }
    // 8 GB v81 -> conservative
    {
        auto p = resolve_imagegen_hexagon_env(8LL * kGiB, "v81", "", "");
        CHECK(p.mbuf == "256M,512M,4096M");
        CHECK(p.mbuf_dyn_bytes == 256LL * kMiB);
    }
    // v79 / v75 / v73 -> defer to arch-generation defaults (empty mbuf), preserving arch dyn caps
    {
        auto p16 = resolve_imagegen_hexagon_env(15LL * kGiB, "v79", "", "");
        CHECK(p16.mbuf.empty());
        CHECK(p16.mbuf_dyn_bytes == 512LL * kMiB);
        CHECK(p16.oppoll == "0");

        auto p8 = resolve_imagegen_hexagon_env(8LL * kGiB, "v75", "", "");
        CHECK(p8.mbuf.empty());
        CHECK(p8.mbuf_dyn_bytes == 256LL * kMiB);

        auto p73 = resolve_imagegen_hexagon_env(12LL * kGiB, "v73", "", "");
        CHECK(p73.mbuf.empty());
        CHECK(p73.mbuf_dyn_bytes == 256LL * kMiB);
    }
    // Explicit overrides win (including fractional sizes and unitless MiB overrides)
    {
        auto p = resolve_imagegen_hexagon_env(15LL * kGiB, "v81", "1.5GB,1536MB,5GB", "1");
        CHECK(p.mbuf == "1.5GB,1536MB,5GB");
        CHECK(p.mbuf_dyn_bytes == 1536LL * kMiB);
        CHECK(p.vmem_bytes == 3200LL * kMiB);
        CHECK(p.oppoll == "1");
        CHECK(p.mbuf_overridden && p.oppoll_overridden);
    }
    // Overridden mbuf_dyn exceeding arch vmem is clamped in policy accounting
    {
        auto p81 = resolve_imagegen_hexagon_env(16LL * kGiB, "v81", "4096M,1536M,6144M", "");
        CHECK(p81.vmem_bytes == 3200LL * kMiB);
        CHECK(p81.mbuf_dyn_bytes == 3200LL * kMiB);

        auto p73 = resolve_imagegen_hexagon_env(12LL * kGiB, "v73", "3200M,128M,4096M", "");
        CHECK(p73.vmem_bytes == 3000LL * kMiB);
        CHECK(p73.mbuf_dyn_bytes == 3000LL * kMiB);
    }
    {
        auto p = resolve_imagegen_hexagon_env(15LL * kGiB, "v81", "1536,1536,5120", "");
        CHECK(p.mbuf == "1536,1536,5120");
        CHECK(p.mbuf_dyn_bytes == 1536LL * kMiB);
        CHECK(p.mbuf_overridden && !p.oppoll_overridden);
        // Unitless 1536 MiB dyn cap must select 576px tiling at 1024x1024, not 256px.
        auto d = resolve_vae_tiling_policy(1024, 1024, 7LL * kGiB, p.mbuf_dyn_bytes, "", "", 0, 0.0f);
        CHECK(d.enabled);
        CHECK(d.tile_size == 576);
    }
    // The backend clamps dyn to the explicit total field before applying vmem.
    // Keep JNI policy accounting identical for the diagnostic v81 override.
    {
        auto p = resolve_imagegen_hexagon_env(16LL * kGiB, "v81", "3072M,512M,512M", "");
        CHECK(p.vmem_bytes == 3200LL * kMiB);
        CHECK(p.mbuf_dyn_bytes == 512LL * kMiB);
    }
}

static void test_vae_tiling_policy() {
    const int64_t dyn_3g   = 3072LL * kMiB;
    const int64_t dyn_1_5g = 1536LL * kMiB;
    const int64_t dyn_512m = 512LL * kMiB;
    const int64_t dyn_256m = 256LL * kMiB;

    // 1024x1024 on 16 GB v81 with >= 6.0 GiB avail -> untiled
    {
        auto d = resolve_vae_tiling_policy(1024, 1024, 7LL * kGiB, dyn_3g, "", "", 0, 0.0f);
        CHECK(!d.enabled);
    }
    // 1024x1024 on 16 GB v81 with 4.5 GiB avail -> 576px, overlap=0.25
    {
        auto d = resolve_vae_tiling_policy(1024, 1024, static_cast<int64_t>(4.5 * kGiB), dyn_3g, "", "", 0, 0.0f);
        CHECK(d.enabled);
        CHECK(d.tile_size == 576);
        CHECK(std::fabs(d.tile_overlap - 0.25f) < 1e-5f);
    }
    // 1024x1024 with 3.0 GiB avail -> 384px, overlap=0.25
    {
        auto d = resolve_vae_tiling_policy(1024, 1024, 3LL * kGiB, dyn_3g, "", "", 0, 0.0f);
        CHECK(d.enabled);
        CHECK(d.tile_size == 384);
        CHECK(std::fabs(d.tile_overlap - 0.25f) < 1e-5f);
    }
    // 1024x1024 with 2.0 GiB avail -> 256px, overlap=0.25
    {
        auto d = resolve_vae_tiling_policy(1024, 1024, 2LL * kGiB, dyn_3g, "", "", 0, 0.0f);
        CHECK(d.enabled);
        CHECK(d.tile_size == 256);
        CHECK(std::fabs(d.tile_overlap - 0.25f) < 1e-5f);
    }
    // 12 GB v81 (dyn=1536M) with 6.5 GiB avail at 1024x1024 -> dyn caps untiled, selects 576px
    {
        auto d = resolve_vae_tiling_policy(1024, 1024, static_cast<int64_t>(6.5 * kGiB), dyn_1_5g, "", "", 0, 0.0f);
        CHECK(d.enabled);
        CHECK(d.tile_size == 576);
        CHECK(std::fabs(d.tile_overlap - 0.25f) < 1e-5f);
    }
    // 16 GB v79 (dyn=512M) at 1024x1024 -> dyn caps 576px, selects 384px
    {
        auto d = resolve_vae_tiling_policy(1024, 1024, 8LL * kGiB, dyn_512m, "", "", 0, 0.0f);
        CHECK(d.enabled);
        CHECK(d.tile_size == 384);
        CHECK(std::fabs(d.tile_overlap - 0.25f) < 1e-5f);
    }
    // 8 GB v73/v75 (dyn=256M) at 1024x1024 -> selects 256px
    {
        auto d = resolve_vae_tiling_policy(1024, 1024, 3LL * kGiB, dyn_256m, "", "", 0, 0.0f);
        CHECK(d.enabled);
        CHECK(d.tile_size == 256);
        CHECK(std::fabs(d.tile_overlap - 0.25f) < 1e-5f);
    }
    // 256x256 even when MemAvailable < 1.0 GiB -> fits in single 256px tile, keep untiled
    {
        auto d = resolve_vae_tiling_policy(256, 256, static_cast<int64_t>(0.5 * kGiB), dyn_256m, "", "", 0, 0.0f);
        CHECK(!d.enabled);
        CHECK(std::strcmp(d.reason, "untiled-fits-single-tile") == 0);
    }
    // Explicit override ON + custom geometry (e.g. legacy 256px / 0.50 diagnostic)
    {
        auto d = resolve_vae_tiling_policy(1024, 1024, 9LL * kGiB, dyn_3g, "1", "", 256, 0.5f);
        CHECK(d.enabled);
        CHECK(d.tile_size == 256);
        CHECK(std::fabs(d.tile_overlap - 0.5f) < 1e-5f);
    }
    // Explicit override accepts true/on/false/off (case-insensitive)
    {
        auto d_true = resolve_vae_tiling_policy(1024, 1024, 9LL * kGiB, dyn_3g, "TRUE", "", 0, 0.0f);
        CHECK(d_true.enabled);
        auto d_on = resolve_vae_tiling_policy(1024, 1024, 9LL * kGiB, dyn_3g, "", " on ", 0, 0.0f);
        CHECK(d_on.enabled);
        auto d_false = resolve_vae_tiling_policy(1024, 1024, 2LL * kGiB, dyn_3g, "false", "", 0, 0.0f);
        CHECK(!d_false.enabled);
        auto d_off = resolve_vae_tiling_policy(1024, 1024, 2LL * kGiB, dyn_3g, "", "OFF", 0, 0.0f);
        CHECK(!d_off.enabled);
        // Unrecognized override falls back to automatic policy
        auto d_bad = resolve_vae_tiling_policy(1024, 1024, 2LL * kGiB, dyn_3g, "maybe", "", 0, 0.0f);
        CHECK(d_bad.enabled);
        CHECK(d_bad.tile_size == 256);
    }
}

static void test_scoped_env_restoration() {
    // Simulate LlamaEngine process-global env before imagegen runs.
    mobiinfer::ScopedEnvGuard outer;
    outer.set("GGML_HEXAGON_MBUF", "512M,1536M,4G");
    outer.set("GGML_HEXAGON_HOSTBUF", "0");
    outer.set("GGML_HEXAGON_OPPOLL", "1");
    outer.set("GGML_HEXAGON_PROFILE", "1");
    outer.unset("SD_CUT_STRIDE");

    {
        mobiinfer::ScopedEnvGuard image_guard;
        auto p = resolve_imagegen_hexagon_env(15LL * kGiB, "v81", "", "");
        image_guard.set("GGML_HEXAGON_MBUF", p.mbuf);
        image_guard.set("GGML_HEXAGON_HOSTBUF", "1");
        image_guard.set("GGML_HEXAGON_OPPOLL", p.oppoll);
        image_guard.set("GGML_HEXAGON_PROFILE", "0");
        image_guard.set("SD_CUT_STRIDE", "12");

        CHECK(mobiinfer::android_env_get_string("GGML_HEXAGON_MBUF") == "3072M,1536M,6144M");
        CHECK(mobiinfer::android_env_get_string("GGML_HEXAGON_HOSTBUF") == "1");
        CHECK(mobiinfer::android_env_get_string("GGML_HEXAGON_OPPOLL") == "0");
        CHECK(mobiinfer::android_env_get_string("GGML_HEXAGON_PROFILE") == "0");
        CHECK(mobiinfer::android_env_get_string("SD_CUT_STRIDE") == "12");
    }

    // After image_guard destructs, LLM env is bit-for-bit restored.
    CHECK(mobiinfer::android_env_get_string("GGML_HEXAGON_MBUF") == "512M,1536M,4G");
    CHECK(mobiinfer::android_env_get_string("GGML_HEXAGON_HOSTBUF") == "0");
    CHECK(mobiinfer::android_env_get_string("GGML_HEXAGON_OPPOLL") == "1");
    CHECK(mobiinfer::android_env_get_string("GGML_HEXAGON_PROFILE") == "1");
    CHECK(!mobiinfer::android_env_is_set("SD_CUT_STRIDE"));
}

static void test_runtime_config_init_defaults() {
    imagegen_runtime_config_v1 cfg;
    imagegen_runtime_config_v1_init(&cfg);
    CHECK(cfg.abi_version == IMAGEGEN_RUNTIME_CONFIG_ABI_VERSION);
    CHECK(cfg.struct_bytes == sizeof(imagegen_runtime_config_v1));
    CHECK(cfg.hexagon_mbuf == nullptr);
    CHECK(cfg.hexagon_hostbuf == -1);
    CHECK(cfg.hexagon_conv2d == -1);
    CHECK(cfg.hexagon_parallel_load == -1);
    CHECK(cfg.capacity_margin_mb == 0);
    CHECK(cfg.te_cut_stride == 0);
    CHECK(cfg.profile_segments == -1);
    CHECK(cfg.hexagon_oppoll == -1);
    CHECK(cfg.hexagon_profile == -1);
    CHECK(cfg.hexagon_batch_stats == -1);
}

static void test_wan3d_and_vmem_tiling_policy() {
    const int64_t dyn_3g   = 3072LL * kMiB;
    const int64_t dyn_1_5g = 1536LL * kMiB;
    const int64_t dyn_512m = 512LL * kMiB;
    const int64_t dyn_256m = 256LL * kMiB;
    const int64_t vmem_3200 = 3200LL * kMiB;
    const int64_t vmem_3000 = 3000LL * kMiB;

    // VAE family normalization (2D vs Wan3d vs conservative 3D fallback)
    CHECK(parse_vae_family("flux2") == VaeFamily::Flux2Or2d);
    CHECK(parse_vae_family("FLUX") == VaeFamily::Flux2Or2d);
    CHECK(parse_vae_family("kl") == VaeFamily::Flux2Or2d);
    CHECK(parse_vae_family("taesd") == VaeFamily::Flux2Or2d);
    CHECK(parse_vae_family("fake") == VaeFamily::Flux2Or2d);
    CHECK(parse_vae_family("") == VaeFamily::Flux2Or2d);
    CHECK(parse_vae_family("wan") == VaeFamily::Wan3d);
    CHECK(parse_vae_family("  WAN_VAE ") == VaeFamily::Wan3d);
    CHECK(parse_vae_family("hunyuan") == VaeFamily::Conservative3d);
    CHECK(parse_vae_family("ltxav") == VaeFamily::Conservative3d);
    CHECK(parse_vae_family("minimax_h3") == VaeFamily::Conservative3d);
    CHECK(parse_vae_family("mage") == VaeFamily::Conservative3d);
    CHECK(parse_vae_family("unknown") == VaeFamily::Conservative3d);

    // Arch default vmem and SD_HEXAGON_VMEM override resolution
    CHECK(default_arch_vmem_bytes("v73") == vmem_3000);
    CHECK(default_arch_vmem_bytes("v75") == vmem_3200);
    CHECK(default_arch_vmem_bytes("v79") == vmem_3200);
    CHECK(default_arch_vmem_bytes("v81") == vmem_3200);
    CHECK(default_arch_vmem_bytes("v85") == vmem_3200);
    CHECK(default_arch_vmem_bytes("") == vmem_3200);
    CHECK(resolve_effective_vmem_bytes("v81", "2048M") == 2048LL * kMiB);
    CHECK(resolve_effective_vmem_bytes("v81", "128M") == vmem_3200); // below 512M floor
    CHECK(resolve_effective_vmem_bytes("v73", "bogus") == vmem_3000);

    // 16 GB v81 (dyn=3072M, vmem=3200M) with Krea 2 / wan_vae:
    // 1024x1024, 768x768, and 640x640 must tile at 576px (never untiled VMEM overflow!).
    for (int side : { 1024, 768, 640 }) {
        auto d = resolve_vae_tiling_policy(
            side, side, 8LL * kGiB, dyn_3g, vmem_3200, VaeFamily::Wan3d, "", "", 0, 0.0f);
        CHECK(d.enabled);
        CHECK(d.tile_size == 576);
        CHECK(std::fabs(d.tile_overlap - 0.25f) < 1e-5f);
    }
    // 512x512 wan_vae (~1.65 GiB raw / 1.875 GiB budgeted) fits cleanly untiled on 16 GB v81
    {
        auto d = resolve_vae_tiling_policy(
            512, 512, 8LL * kGiB, dyn_3g, vmem_3200, VaeFamily::Wan3d, "", "", 0, 0.0f);
        CHECK(!d.enabled);
        CHECK(std::strcmp(d.reason, "untiled-high-headroom") == 0);
    }
    // Same 16 GB v81 latched dyn/vmem with flux2-vae (MOSS-Image) keeps untiled 1024x1024 (zero regression)
    {
        auto d_moss1 = resolve_vae_tiling_policy(
            1024, 1024, 8LL * kGiB, dyn_3g, vmem_3200, parse_vae_family("flux2"), "", "", 0, 0.0f);
        CHECK(!d_moss1.enabled);
        CHECK(std::strcmp(d_moss1.reason, "untiled-high-headroom") == 0);

        // Switching to Krea 2 (wan) then back to MOSS-Image (flux2) reflects per-context vae_kind
        auto d_krea = resolve_vae_tiling_policy(
            1024, 1024, 8LL * kGiB, dyn_3g, vmem_3200, parse_vae_family("wan"), "", "", 0, 0.0f);
        CHECK(d_krea.enabled && d_krea.tile_size == 576);

        auto d_moss2 = resolve_vae_tiling_policy(
            1024, 1024, 8LL * kGiB, dyn_3g, vmem_3200, parse_vae_family("flux2"), "", "", 0, 0.0f);
        CHECK(!d_moss2.enabled);
    }

    // 16 GB v81 wan_vae under tighter MemAvailable steps down 576 -> 384 -> 256
    {
        auto d384 = resolve_vae_tiling_policy(
            1024, 1024, static_cast<int64_t>(3.5 * kGiB), dyn_3g, vmem_3200, VaeFamily::Wan3d, "", "", 0, 0.0f);
        CHECK(d384.enabled && d384.tile_size == 384);

        auto d256 = resolve_vae_tiling_policy(
            1024, 1024, static_cast<int64_t>(2.0 * kGiB), dyn_3g, vmem_3200, VaeFamily::Wan3d, "", "", 0, 0.0f);
        CHECK(d256.enabled && d256.tile_size == 256);
    }

    // 12 GB v81 (dyn=1536M, vmem=3200M) wan_vae: 576px (~2.4 GiB) exceeds 1536M -> selects 384px
    {
        auto d1024 = resolve_vae_tiling_policy(
            1024, 1024, 7LL * kGiB, dyn_1_5g, vmem_3200, VaeFamily::Wan3d, "", "", 0, 0.0f);
        CHECK(d1024.enabled && d1024.tile_size == 384);

        auto d512 = resolve_vae_tiling_policy(
            512, 512, 7LL * kGiB, dyn_1_5g, vmem_3200, VaeFamily::Wan3d, "", "", 0, 0.0f);
        CHECK(d512.enabled && d512.tile_size == 384);
    }

    // v79 (dyn=512M) and v73 (dyn=256M, vmem=3000M) wan_vae -> 256px
    {
        auto dv79 = resolve_vae_tiling_policy(
            1024, 1024, 8LL * kGiB, dyn_512m, vmem_3200, VaeFamily::Wan3d, "", "", 0, 0.0f);
        CHECK(dv79.enabled && dv79.tile_size == 256);

        auto dv73 = resolve_vae_tiling_policy(
            1024, 1024, 4LL * kGiB, dyn_256m, vmem_3000, VaeFamily::Wan3d, "", "", 0, 0.0f);
        CHECK(dv73.enabled && dv73.tile_size == 256);
    }

    // VMEM ceiling triggers tiling even when mbuf_dyn alone would have fit
    {
        // vmem=3000M -> safe_vmem = 2744 MiB (< 2.80 GiB = 2867 MiB) even if dyn=3000M
        auto d = resolve_vae_tiling_policy(
            1024, 1024, 8LL * kGiB, vmem_3000, vmem_3000, VaeFamily::Flux2Or2d, "", "", 0, 0.0f);
        CHECK(d.enabled);
        CHECK(d.tile_size == 576);
        CHECK(std::strcmp(d.reason, "tiled-576-vmem-cap") == 0);
    }

    // Explicit override-on respects wan_vae tile sizing on 12 GB v81 (384px, not 576px)
    {
        auto d = resolve_vae_tiling_policy(
            1024, 1024, 7LL * kGiB, dyn_1_5g, vmem_3200, VaeFamily::Wan3d, "1", "", 0, 0.0f);
        CHECK(d.enabled && d.tile_size == 384);
        CHECK(std::strcmp(d.reason, "override-on") == 0);
    }
}

static void test_arm64_cpu_capability_gate() {
    const uint64_t hwcap_v82_dotprod_fp16 =
        kArm64HwcapCrc32 | kArm64HwcapAtomics | kArm64HwcapAsimdrdm |
        kArm64HwcapAsimddp | kArm64HwcapFphp | kArm64HwcapAsimdhp;

    // 1. Baseline opt-out ("", "armv8-a", "armv8.0-a") allows legacy ARMv8.0 CPUs with zero optional HWCAP bits.
    {
        const auto zero_cpu = arm64_cpu_features_from_hwcap(0, 0);
        std::string reason = "sentinel";
        CHECK(check_arm64_cpu_compatibility("", zero_cpu, &reason));
        CHECK(reason.empty());
        CHECK(check_arm64_cpu_compatibility("armv8-a", zero_cpu, &reason));
        CHECK(reason.empty());
        CHECK(check_arm64_cpu_compatibility("armv8.0-a", zero_cpu, &reason));
        CHECK(reason.empty());
    }

    // 2. Supported branch: armv8.2-a+dotprod+fp16 on Snapdragon HTP-class ARMv8.2+ CPU passes.
    {
        const auto supported_cpu = arm64_cpu_features_from_hwcap(hwcap_v82_dotprod_fp16, 0);
        CHECK(supported_cpu.crc32 && supported_cpu.atomics && supported_cpu.asimdrdm);
        CHECK(supported_cpu.dotprod && supported_cpu.has_fp16());
        std::string reason = "sentinel";
        CHECK(check_arm64_cpu_compatibility("armv8.2-a+dotprod+fp16", supported_cpu, &reason));
        CHECK(reason.empty());
        // Case-insensitive and whitespace-tolerant parsing.
        CHECK(check_arm64_cpu_compatibility(" ARMv8.2-A+DOTPROD+FP16 ", supported_cpu, &reason));
        CHECK(reason.empty());
    }

    // 3. Unsupported branch: legacy ARMv8.0 CPU (e.g. Cortex-A53 / SD820) rejected cleanly before SIGILL.
    {
        const auto legacy_v80 = arm64_cpu_features_from_hwcap(kArm64HwcapCrc32, 0);
        std::string reason;
        CHECK(!check_arm64_cpu_compatibility("armv8.2-a+dotprod+fp16", legacy_v80, &reason));
        CHECK(reason.find("armv8.2-a+dotprod+fp16") != std::string::npos);
        CHECK(reason.find("atomics") != std::string::npos);
        CHECK(reason.find("asimdrdm") != std::string::npos);
        CHECK(reason.find("asimddp") != std::string::npos);
        CHECK(reason.find("fphp") != std::string::npos);
        CHECK(reason.find("asimdhp") != std::string::npos);
    }

    // 4. Unsupported branch: missing ASIMDDP (dotprod) only.
    {
        const auto no_dotprod = arm64_cpu_features_from_hwcap(
            hwcap_v82_dotprod_fp16 & ~kArm64HwcapAsimddp, 0);
        std::string reason;
        CHECK(!check_arm64_cpu_compatibility("armv8.2-a+dotprod+fp16", no_dotprod, &reason));
        CHECK(reason.find("asimddp") != std::string::npos);
        CHECK(reason.find("fphp") == std::string::npos);
        CHECK(reason.find("asimdhp") == std::string::npos);
    }

    // 5. Unsupported branch: missing FPHP (scalar FP16) or ASIMDHP (vector FP16) independently.
    {
        const auto no_fphp = arm64_cpu_features_from_hwcap(
            hwcap_v82_dotprod_fp16 & ~kArm64HwcapFphp, 0);
        std::string reason;
        CHECK(!check_arm64_cpu_compatibility("armv8.2-a+dotprod+fp16", no_fphp, &reason));
        CHECK(reason.find("fphp") != std::string::npos);
        CHECK(reason.find("asimdhp") == std::string::npos);

        const auto no_asimdhp = arm64_cpu_features_from_hwcap(
            hwcap_v82_dotprod_fp16 & ~kArm64HwcapAsimdhp, 0);
        CHECK(!check_arm64_cpu_compatibility("armv8.2-a+dotprod+fp16", no_asimdhp, &reason));
        CHECK(reason.find("asimdhp") != std::string::npos);
        CHECK(reason.find("fphp") == std::string::npos);
    }

    // 6. Unsupported branch: missing ARMv8.1 LSE atomics or RDMA or CRC32.
    {
        std::string reason;
        const auto no_lse = arm64_cpu_features_from_hwcap(
            hwcap_v82_dotprod_fp16 & ~kArm64HwcapAtomics, 0);
        CHECK(!check_arm64_cpu_compatibility("armv8.2-a+dotprod+fp16", no_lse, &reason));
        CHECK(reason.find("atomics") != std::string::npos);

        const auto no_rdm = arm64_cpu_features_from_hwcap(
            hwcap_v82_dotprod_fp16 & ~kArm64HwcapAsimdrdm, 0);
        CHECK(!check_arm64_cpu_compatibility("armv8.2-a+dotprod+fp16", no_rdm, &reason));
        CHECK(reason.find("asimdrdm") != std::string::npos);

        const auto no_crc = arm64_cpu_features_from_hwcap(
            hwcap_v82_dotprod_fp16 & ~kArm64HwcapCrc32, 0);
        CHECK(!check_arm64_cpu_compatibility("armv8.2-a+dotprod+fp16", no_crc, &reason));
        CHECK(reason.find("crc32") != std::string::npos);
    }

    // 7. Higher arch levels (armv8.6-a, armv9-a) and +no* negation overrides.
    {
        const auto v82_only = arm64_cpu_features_from_hwcap(hwcap_v82_dotprod_fp16, 0);
        std::string reason;
        CHECK(!check_arm64_cpu_compatibility("armv8.6-a+fp16", v82_only, &reason));
        CHECK(reason.find("i8mm") != std::string::npos);
        CHECK(reason.find("bf16") != std::string::npos);

        const auto v86_cpu = arm64_cpu_features_from_hwcap(
            hwcap_v82_dotprod_fp16, kArm64Hwcap2I8mm | kArm64Hwcap2Bf16);
        CHECK(check_arm64_cpu_compatibility("armv8.6-a+fp16", v86_cpu, &reason));
        CHECK(!check_arm64_cpu_compatibility("armv9-a", v86_cpu, &reason));
        CHECK(reason.find("sve2") != std::string::npos);

        // Negating dotprod/fp16 relaxes those specific requirements.
        const auto v81_only = arm64_cpu_features_from_hwcap(
            kArm64HwcapCrc32 | kArm64HwcapAtomics | kArm64HwcapAsimdrdm, 0);
        CHECK(check_arm64_cpu_compatibility(
            "armv8.2-a+dotprod+fp16+nodotprod+nofp16", v81_only, &reason));
        CHECK(check_arm64_cpu_compatibility("armv8.6-a+noi8mm+nobf16+nodotprod", v81_only, &reason));
    }

    // 8. Null reason_out is accepted cleanly on both supported and unsupported paths.
    {
        const auto zero_cpu = arm64_cpu_features_from_hwcap(0, 0);
        CHECK(!check_arm64_cpu_compatibility("armv8.2-a+dotprod+fp16", zero_cpu, nullptr));
        const auto ok_cpu = arm64_cpu_features_from_hwcap(hwcap_v82_dotprod_fp16, 0);
        CHECK(check_arm64_cpu_compatibility("armv8.2-a+dotprod+fp16", ok_cpu, nullptr));
    }
}

int main() {
    test_arch_parsing();
    test_size_token_parsing();
    test_mbuf_and_oppoll_policy();
    test_vae_tiling_policy();
    test_wan3d_and_vmem_tiling_policy();
    test_scoped_env_restoration();
    test_runtime_config_init_defaults();
    test_arm64_cpu_capability_gate();
    std::printf("test_image_policy: ALL PASS\n");
    return 0;
}
