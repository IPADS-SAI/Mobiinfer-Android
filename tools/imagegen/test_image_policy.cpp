#include "image_policy.h"
#include "android_image_policy.h"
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
static_assert(offsetof(imagegen_params, audio_vae_path) > offsetof(imagegen_params, on_load_step_user_data));
static_assert(offsetof(imagegen_params, llm_vision_path) > offsetof(imagegen_params, audio_vae_path));
static_assert(offsetof(imagegen_params, weights_override_path) > offsetof(imagegen_params, llm_vision_path));
static_assert(offsetof(imagegen_params, max_vram) > offsetof(imagegen_params, weights_override_path));
static_assert(offsetof(imagegen_params, disable_prefetch) > offsetof(imagegen_params, max_vram));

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
static_assert(offsetof(imagegen_params, audio_vae_path) == 112);
static_assert(offsetof(imagegen_params, llm_vision_path) == 120);
static_assert(offsetof(imagegen_params, weights_override_path) == 128);
static_assert(offsetof(imagegen_params, max_vram) == 136);
static_assert(offsetof(imagegen_params, disable_prefetch) == 144);
static_assert(offsetof(imagegen_moe_params, embeddings_connectors_path) == 0);
static_assert(offsetof(imagegen_moe_params, moe_mode) == 8);
static_assert(offsetof(imagegen_moe_params, reserved) == 12);
static_assert(offsetof(imagegen_moe_params, moe_provider) == 16);
static_assert(offsetof(imagegen_moe_params, moe_session) == 24);
static_assert(sizeof(imagegen_params) == 152);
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

// C ABI layout freeze for imagegen_capability_config_v1 and imagegen_policy_resolution_v1.
static_assert(std::is_standard_layout_v<imagegen_capability_config_v1>,
              "imagegen_capability_config_v1 must remain standard-layout for C ABI");
static_assert(std::is_trivially_copyable_v<imagegen_capability_config_v1>,
              "imagegen_capability_config_v1 must remain trivially copyable for C ABI");
static_assert(offsetof(imagegen_capability_config_v1, struct_size) == 0);
static_assert(offsetof(imagegen_capability_config_v1, abi_version) == 4);
static_assert(offsetof(imagegen_capability_config_v1, ram_tier) == 8);
static_assert(offsetof(imagegen_capability_config_v1, vmem_tier) == 12);
static_assert(offsetof(imagegen_capability_config_v1, hexagon_arch) == 16);
static_assert(offsetof(imagegen_capability_config_v1, hexagon_status) == 20);
static_assert(offsetof(imagegen_capability_config_v1, vulkan_status) == 24);
static_assert(offsetof(imagegen_capability_config_v1, flags) == 28);
static_assert(offsetof(imagegen_capability_config_v1, reserved) == 32);
static_assert(sizeof(imagegen_capability_config_v1) == 64,
              "imagegen_capability_config_v1 ABI size must stay 64 bytes with zero implicit padding");

static_assert(std::is_standard_layout_v<imagegen_policy_resolution_v1>,
              "imagegen_policy_resolution_v1 must remain standard-layout for C ABI");
static_assert(std::is_trivially_copyable_v<imagegen_policy_resolution_v1>,
              "imagegen_policy_resolution_v1 must remain trivially copyable for C ABI");
static_assert(offsetof(imagegen_policy_resolution_v1, struct_size) == 0);
static_assert(offsetof(imagegen_policy_resolution_v1, abi_version) == 4);
static_assert(offsetof(imagegen_policy_resolution_v1, effective_vmem_tier) == 8);
static_assert(offsetof(imagegen_policy_resolution_v1, preferred_backend) == 12);
static_assert(offsetof(imagegen_policy_resolution_v1, recommended_htp_sessions) == 16);
static_assert(offsetof(imagegen_policy_resolution_v1, allow_hexagon) == 20);
static_assert(offsetof(imagegen_policy_resolution_v1, allow_vulkan) == 24);
static_assert(offsetof(imagegen_policy_resolution_v1, force_vae_tiling) == 28);
static_assert(offsetof(imagegen_policy_resolution_v1, recommended_tile_size) == 32);
static_assert(offsetof(imagegen_policy_resolution_v1, capacity_margin_mb) == 36);
static_assert(offsetof(imagegen_policy_resolution_v1, mbuf_dyn_bytes) == 40);
static_assert(offsetof(imagegen_policy_resolution_v1, notes_flags) == 48);
static_assert(offsetof(imagegen_policy_resolution_v1, status_code) == 52);
static_assert(offsetof(imagegen_policy_resolution_v1, hexagon_mbuf) == 56);
static_assert(offsetof(imagegen_policy_resolution_v1, reserved) == 88);
static_assert(sizeof(imagegen_policy_resolution_v1) == 104,
              "imagegen_policy_resolution_v1 ABI size must stay 104 bytes with zero implicit padding");

static_assert(IMAGEGEN_VMEM_TIER_NONE == 0);
static_assert(IMAGEGEN_VMEM_TIER_CONSTRAINED == 1);
static_assert(IMAGEGEN_VMEM_TIER_STANDARD == 2);
static_assert(IMAGEGEN_VMEM_TIER_HIGH == 3);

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
    CHECK(parse_mbuf_dyn_bytes("1024B,1536,5120") == 1024LL);
    CHECK(parse_mbuf_dyn_bytes("1.5GB,1536MB,5GB") == 1536LL * kMiB);
    CHECK(parse_mbuf_dyn_bytes("512MB,1024MB,4GB") == 512LL * kMiB);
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
        CHECK(p.oppoll == "1");
        CHECK(p.mbuf_overridden && p.oppoll_overridden);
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

static void test_generated_image_validation() {
    // 1. Null / zero-dimension / zero-channel buffers must be rejected.
    {
        auto v = validate_generated_image(nullptr, 256, 256, 3);
        CHECK(!v.valid);
        uint8_t dummy[12] = {0};
        CHECK(!validate_generated_image(dummy, 0, 256, 3).valid);
        CHECK(!validate_generated_image(dummy, 256, 0, 3).valid);
        CHECK(!validate_generated_image(dummy, 256, 256, 0).valid);
    }

    // 2. Solid mid-grey 256x256x3 (128, 128, 128) — exact GitHub #436 symptom
    //    when zeroed VAE float output is mapped via (0 + 1) * 0.5 -> 128.
    {
        std::string grey(256u * 256u * 3u, static_cast<char>(128));
        auto v = validate_generated_image(reinterpret_cast<const uint8_t *>(grey.data()), 256, 256, 3);
        CHECK(!v.valid);
        CHECK(v.sample_rgb[0] == 128 && v.sample_rgb[1] == 128 && v.sample_rgb[2] == 128);
        CHECK(std::strstr(v.reason, "degenerate") != nullptr);
    }

    // 3. Solid black 256x256x3 (0, 0, 0) from unwritten or NaN-clamped buffer -> rejected.
    {
        std::string black(256u * 256u * 3u, static_cast<char>(0));
        auto v = validate_generated_image(reinterpret_cast<const uint8_t *>(black.data()), 256, 256, 3);
        CHECK(!v.valid);
        CHECK(v.sample_rgb[0] == 0 && v.sample_rgb[1] == 0 && v.sample_rgb[2] == 0);
    }

    // 4. RGBA constant RGB with varying alpha -> still rejected as degenerate RGB.
    {
        std::string rgba(64u * 64u * 4u, static_cast<char>(127));
        for (size_t p = 0; p < 64u * 64u; ++p) {
            rgba[p * 4u + 3u] = static_cast<char>(p & 0xFFu);
        }
        auto v = validate_generated_image(reinterpret_cast<const uint8_t *>(rgba.data()), 64, 64, 4);
        CHECK(!v.valid);
        CHECK(v.sample_rgb[0] == 127 && v.sample_rgb[1] == 127 && v.sample_rgb[2] == 127);
    }

    // 5. Real image differing by even 1 LSB on the very last pixel -> accepted.
    {
        std::string img(256u * 256u * 3u, static_cast<char>(128));
        img.back() = static_cast<char>(129);
        auto v = validate_generated_image(reinterpret_cast<const uint8_t *>(img.data()), 256, 256, 3);
        CHECK(v.valid);
    }

    // 6. Legitimate near-uniform 512x512 scene (261,633 pixels at (240,240,240)
    //    and 511 pixels at (240,240,239)) stays accepted by the exact-constant guard.
    //    Mixed NaN + finite corruption (e.g. #547 white+yellow) is caught upstream
    //    in VAE::decode() before scaling/clamping rather than loosening this guard.
    {
        std::vector<uint8_t> near_uniform(512u * 512u * 3u, 240u);
        const size_t last_row = 511u * 512u * 3u;
        for (size_t x = 0; x < 511u; ++x) {
            near_uniform[last_row + x * 3u + 2u] = 239u;
        }
        auto v = validate_generated_image(near_uniform.data(), 512, 512, 3);
        CHECK(v.valid);

        // Pure solid white (all 255) is still rejected as degenerate.
        std::vector<uint8_t> solid_white(512u * 512u * 3u, 255u);
        auto vw = validate_generated_image(solid_white.data(), 512, 512, 3);
        CHECK(!vw.valid);
        CHECK(vw.sample_rgb[0] == 255 && vw.sample_rgb[1] == 255 && vw.sample_rgb[2] == 255);
    }

    // 7. Grayscale 1-channel constant rejected, non-constant accepted.
    {
        std::string g_const(16u * 16u, static_cast<char>(128));
        CHECK(!validate_generated_image(reinterpret_cast<const uint8_t *>(g_const.data()), 16, 16, 1).valid);
        g_const[10] = static_cast<char>(127);
        CHECK(validate_generated_image(reinterpret_cast<const uint8_t *>(g_const.data()), 16, 16, 1).valid);
    }

    // 8. Tiny synthetic buffer (< 64 pixels) is allowed for unit fixtures.
    {
        std::string tiny(4u * 4u * 3u, static_cast<char>(128));
        CHECK(validate_generated_image(reinterpret_cast<const uint8_t *>(tiny.data()), 4, 4, 3).valid);
    }

    // 9. Error line sanitizer folds newlines, trims, bounds length, and avoids mid-UTF-8 cuts.
    {
        CHECK(sanitize_single_line_error(nullptr).empty());
        CHECK(sanitize_single_line_error("  \n ggml-hex:\tHTP0  timeout \r\n 0xc \n ", 64) ==
              "ggml-hex: HTP0 timeout 0xc");
        const std::string utf8_trunc = sanitize_single_line_error("abc\xE4\xB8\xAD\xE6\x96\x87", 5);
        CHECK(utf8_trunc == "abc");
        const std::string utf8_space_trunc = sanitize_single_line_error("abc \xE4\xB8\xAD", 5);
        CHECK(utf8_space_trunc == "abc");
        const std::string utf8_fit = sanitize_single_line_error("abc\xE4\xB8\xAD", 6);
        CHECK(utf8_fit == "abc\xE4\xB8\xAD");
    }

    // 10. Root-cause SD_LOG_ERROR capture priority: latch first error, allow
    //     fatal DSP timeout/error to override earlier recoverable error, and
    //     preserve the first fatal DSP error once latched.
    {
        std::string cur;
        CHECK(!should_capture_sd_error(cur, nullptr));
        CHECK(!should_capture_sd_error(cur, "   \n\t "));
        const char * rec1 = "vae untiled ALLOC_FAILED; retrying tiled";
        CHECK(should_capture_sd_error(cur, rec1));
        cur = sanitize_single_line_error(rec1);
        CHECK(!should_capture_sd_error(cur, "secondary non-fatal warning/error"));

        const char * fatal1 = "ggml-hex: HTP0 fatal DSP error 0x0000000c at flush_pending dspqueue_read timeout";
        CHECK(should_capture_sd_error(cur, fatal1));
        cur = sanitize_single_line_error(fatal1);
        CHECK(!should_capture_sd_error(cur, "ggml-hex: HTP0 fatal DSP error 0x8000040d at cascading op"));
        CHECK(!should_capture_sd_error(cur, "compute failed: failed"));

        // Async dspqueue error callback also supersedes earlier recoverable error.
        std::string cur_async = sanitize_single_line_error(rec1);
        const char * async_cb = "ggml-hex: HTP0 async dspqueue error callback: err=0x8000040d";
        CHECK(should_capture_sd_error(cur_async, async_cb));
        cur_async = sanitize_single_line_error(async_cb);
        CHECK(!should_capture_sd_error(cur_async, fatal1));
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

static void test_capability_config_validation_and_version_evolution() {
    // 1. Default initialization zeroes reserved slots and fills exact struct sizes.
    imagegen_capability_config_v1 cfg;
    imagegen_capability_config_v1_init(&cfg);
    CHECK(cfg.struct_size == sizeof(imagegen_capability_config_v1));
    CHECK(cfg.abi_version == IMAGEGEN_CAPABILITY_CONFIG_ABI_VERSION);
    CHECK(cfg.ram_tier == IMAGEGEN_RAM_TIER_UNKNOWN);
    CHECK(cfg.vmem_tier == IMAGEGEN_VMEM_TIER_NONE);
    CHECK(cfg.hexagon_arch == 0);
    CHECK(cfg.hexagon_status == IMAGEGEN_BACKEND_STATUS_UNKNOWN);
    CHECK(cfg.vulkan_status == IMAGEGEN_BACKEND_STATUS_UNKNOWN);
    CHECK(cfg.flags == IMAGEGEN_CAP_FLAG_NONE);
    for (int i = 0; i < 4; ++i) {
        CHECK(cfg.reserved[i] == 0u);
    }

    imagegen_policy_resolution_v1 res;
    imagegen_policy_resolution_v1_init(&res);
    CHECK(res.struct_size == sizeof(imagegen_policy_resolution_v1));
    CHECK(res.abi_version == IMAGEGEN_POLICY_RESOLUTION_ABI_VERSION);
    CHECK(res.reserved[0] == 0u && res.reserved[1] == 0u);

    // Null init helpers are safe no-ops.
    imagegen_capability_config_v1_init(nullptr);
    imagegen_policy_resolution_v1_init(nullptr);

    // 2. Null pointer checks.
    CHECK(validate_capability_config_v1(nullptr) == IMAGEGEN_POLICY_ERR_NULL_ARG);
    CHECK(resolve_capability_policy_v1(nullptr, &res) == IMAGEGEN_POLICY_ERR_NULL_ARG);
    CHECK(resolve_capability_policy_v1(&cfg, nullptr) == IMAGEGEN_POLICY_ERR_NULL_ARG);

    // 3. Truncated struct_size rejected BEFORE touching output struct.
    {
        imagegen_capability_config_v1 truncated = cfg;
        truncated.struct_size = static_cast<uint32_t>(sizeof(imagegen_capability_config_v1) - 1u);
        imagegen_policy_resolution_v1 sentinel;
        imagegen_policy_resolution_v1_init(&sentinel);
        sentinel.preferred_backend = IMAGEGEN_BACKEND_VULKAN;
        CHECK(resolve_capability_policy_v1(&truncated, &sentinel) == IMAGEGEN_POLICY_ERR_STRUCT_TOO_SMALL);
        CHECK(sentinel.preferred_backend == IMAGEGEN_BACKEND_VULKAN);

        imagegen_capability_config_v1 zero_sized = cfg;
        zero_sized.struct_size = 0u;
        CHECK(resolve_capability_policy_v1(&zero_sized, &sentinel) == IMAGEGEN_POLICY_ERR_STRUCT_TOO_SMALL);

        // Truncated output struct_size is also rejected cleanly.
        imagegen_policy_resolution_v1 tiny_out;
        imagegen_policy_resolution_v1_init(&tiny_out);
        tiny_out.struct_size = static_cast<uint32_t>(sizeof(imagegen_policy_resolution_v1) - 4u);
        CHECK(resolve_capability_policy_v1(&cfg, &tiny_out) == IMAGEGEN_POLICY_ERR_STRUCT_TOO_SMALL);
    }

    // 4. Version 0 rejected; higher future abi_version safely downgraded to v1 prefix.
    {
        imagegen_capability_config_v1 bad_ver = cfg;
        bad_ver.abi_version = 0u;
        CHECK(resolve_capability_policy_v1(&bad_ver, &res) == IMAGEGEN_POLICY_ERR_INVALID_VERSION);

        struct FutureCapabilityConfigV2 {
            imagegen_capability_config_v1 v1;
            uint64_t future_extra_budget_bytes;
            uint32_t future_policy_mode;
            uint32_t future_padding;
        };
        FutureCapabilityConfigV2 v2{};
        imagegen_capability_config_v1_init(&v2.v1);
        v2.v1.struct_size               = static_cast<uint32_t>(sizeof(FutureCapabilityConfigV2));
        v2.v1.abi_version               = 2u;
        v2.v1.ram_tier                  = IMAGEGEN_RAM_TIER_16G;
        v2.v1.hexagon_arch              = 81;
        v2.v1.hexagon_status            = IMAGEGEN_BACKEND_STATUS_READY;
        v2.v1.flags                     = IMAGEGEN_CAP_FLAG_DUAL_HTP_SUPPORTED | (1u << 29);
        v2.future_extra_budget_bytes    = 999999999ULL;
        v2.future_policy_mode           = 42u;

        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&v2.v1, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_HIGH);
        CHECK(res.preferred_backend == IMAGEGEN_BACKEND_HEXAGON);
        CHECK(res.recommended_htp_sessions == 2u);
        CHECK((res.notes_flags & IMAGEGEN_POLICY_NOTE_FORWARD_VERSION_DOWNGRADED) != 0u);
        CHECK((res.notes_flags & IMAGEGEN_POLICY_NOTE_UNKNOWN_FLAGS_IGNORED) != 0u);

        // Higher abi_version with truncated v1 prefix MUST still be rejected.
        v2.v1.struct_size = 16u;
        CHECK(resolve_capability_policy_v1(&v2.v1, &res) == IMAGEGEN_POLICY_ERR_STRUCT_TOO_SMALL);
    }

    // 5. Out-of-range enums and implausible hexagon_arch values are rejected cleanly.
    {
        imagegen_capability_config_v1 bad = cfg;
        bad.ram_tier = 99u;
        CHECK(resolve_capability_policy_v1(&bad, &res) == IMAGEGEN_POLICY_ERR_INVALID_ENUM);

        bad = cfg;
        bad.vmem_tier = 4u;
        CHECK(resolve_capability_policy_v1(&bad, &res) == IMAGEGEN_POLICY_ERR_INVALID_ENUM);

        bad = cfg;
        bad.hexagon_status = 6u;
        CHECK(resolve_capability_policy_v1(&bad, &res) == IMAGEGEN_POLICY_ERR_INVALID_ENUM);

        bad = cfg;
        bad.vulkan_status = 42u;
        CHECK(resolve_capability_policy_v1(&bad, &res) == IMAGEGEN_POLICY_ERR_INVALID_ENUM);

        bad = cfg;
        bad.hexagon_arch = -1;
        CHECK(resolve_capability_policy_v1(&bad, &res) == IMAGEGEN_POLICY_ERR_UNSUPPORTED_ARCH);

        bad = cfg;
        bad.hexagon_arch = 1001;
        CHECK(resolve_capability_policy_v1(&bad, &res) == IMAGEGEN_POLICY_ERR_UNSUPPORTED_ARCH);
    }
}

static void test_capability_v68_v69_rejection_and_vmem_tiers() {
    imagegen_capability_config_v1 cfg;
    imagegen_policy_resolution_v1 res;

    // A stale architecture alone, or a READY flag without an architecture, is insufficient.
    // The independently tested Vulkan backend remains eligible in either case.
    for (auto status : {IMAGEGEN_BACKEND_STATUS_READY, IMAGEGEN_BACKEND_STATUS_PENDING,
                        IMAGEGEN_BACKEND_STATUS_UNKNOWN, IMAGEGEN_BACKEND_STATUS_FAILED}) {
        imagegen_capability_config_v1_init(&cfg);
        cfg.hexagon_arch = status == IMAGEGEN_BACKEND_STATUS_READY ? 0 : 79;
        cfg.ram_tier = cfg.hexagon_arch ? IMAGEGEN_RAM_TIER_16G : IMAGEGEN_RAM_TIER_UNKNOWN;
        cfg.hexagon_status = status;
        cfg.vulkan_status = IMAGEGEN_BACKEND_STATUS_READY;
        cfg.vmem_tier = IMAGEGEN_VMEM_TIER_HIGH;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(!res.allow_hexagon && res.allow_vulkan);
        CHECK(res.preferred_backend == IMAGEGEN_BACKEND_VULKAN);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_NONE);
        CHECK(res.recommended_htp_sessions == 0u);
    }

    // 1. v68 (SM8350) and v69 (SM8450/SM8475) MUST be rejected with zero upward clamping,
    // even if a caller erroneously marks hexagon_status=READY and requests VMEM_TIER_HIGH.
    for (int low_arch : {68, 69, 72}) {
        imagegen_capability_config_v1_init(&cfg);
        cfg.ram_tier       = IMAGEGEN_RAM_TIER_16G;
        cfg.vmem_tier      = IMAGEGEN_VMEM_TIER_HIGH;
        cfg.hexagon_arch   = low_arch;
        cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
        cfg.vulkan_status  = IMAGEGEN_BACKEND_STATUS_READY;

        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.allow_hexagon == 0u);
        CHECK(res.allow_vulkan == 1u);
        CHECK(res.preferred_backend == IMAGEGEN_BACKEND_VULKAN);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_NONE);
        CHECK(res.recommended_htp_sessions == 0u);
        CHECK(res.mbuf_dyn_bytes == 0);
        CHECK(res.hexagon_mbuf[0] == '\0');
        CHECK((res.notes_flags & IMAGEGEN_POLICY_NOTE_HEXAGON_REJECTED_LOW_ARCH) != 0u);
        CHECK(derive_vmem_tier(low_arch, IMAGEGEN_RAM_TIER_24G_PLUS) == IMAGEGEN_VMEM_TIER_NONE);
    }

    // Without Vulkan READY, v69 falls back cleanly to CPU.
    {
        imagegen_capability_config_v1_init(&cfg);
        cfg.ram_tier       = IMAGEGEN_RAM_TIER_12G;
        cfg.hexagon_arch   = 69;
        cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_UNSUPPORTED;
        cfg.vulkan_status  = IMAGEGEN_BACKEND_STATUS_FAILED;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.allow_hexagon == 0u);
        CHECK(res.allow_vulkan == 0u);
        CHECK(res.preferred_backend == IMAGEGEN_BACKEND_CPU);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_NONE);
    }

    // 2. Explicit 4-tier VMEM policy matrix across RAM tiers and Hexagon arches.
    // Tier 0 (NONE): <= 6 GB RAM even on v81.
    {
        imagegen_capability_config_v1_init(&cfg);
        cfg.ram_tier       = IMAGEGEN_RAM_TIER_LE_6G;
        cfg.hexagon_arch   = 81;
        cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_NONE);
        CHECK(res.allow_hexagon == 0u);
        CHECK(res.recommended_htp_sessions == 0u);
        CHECK(res.force_vae_tiling == 1u);
        CHECK(res.recommended_tile_size == 256);
    }

    // Tier 1 (CONSTRAINED): v73 8G/16G, v75 12G, v79 8G, v81 8G.
    {
        CHECK(derive_vmem_tier(73, IMAGEGEN_RAM_TIER_8G) == IMAGEGEN_VMEM_TIER_CONSTRAINED);
        CHECK(derive_vmem_tier(73, IMAGEGEN_RAM_TIER_24G_PLUS) == IMAGEGEN_VMEM_TIER_CONSTRAINED);
        CHECK(derive_vmem_tier(75, IMAGEGEN_RAM_TIER_12G) == IMAGEGEN_VMEM_TIER_CONSTRAINED);
        CHECK(derive_vmem_tier(79, IMAGEGEN_RAM_TIER_8G) == IMAGEGEN_VMEM_TIER_CONSTRAINED);
        CHECK(derive_vmem_tier(81, IMAGEGEN_RAM_TIER_8G) == IMAGEGEN_VMEM_TIER_CONSTRAINED);

        imagegen_capability_config_v1_init(&cfg);
        cfg.ram_tier       = IMAGEGEN_RAM_TIER_12G;
        cfg.hexagon_arch   = 75;
        cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_CONSTRAINED);
        CHECK(res.allow_hexagon == 1u);
        CHECK(res.recommended_htp_sessions == 1u);
        CHECK(res.force_vae_tiling == 1u);
        CHECK(res.recommended_tile_size == 256);
        CHECK(res.mbuf_dyn_bytes == 256LL * kMiB);
        CHECK(res.hexagon_mbuf[0] == '\0');  // arch default
    }

    // Tier 2 (STANDARD): v75 24G+, v79 16G, v81 12G.
    {
        // v75 24G+ gets STANDARD with 3.2 GiB-safe MBUF ("512M,1024M,3072M").
        imagegen_capability_config_v1_init(&cfg);
        cfg.ram_tier       = IMAGEGEN_RAM_TIER_24G_PLUS;
        cfg.hexagon_arch   = 75;
        cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_STANDARD);
        CHECK(res.mbuf_dyn_bytes == 512LL * kMiB);
        CHECK(std::strcmp(res.hexagon_mbuf, "512M,1024M,3072M") == 0);
        CHECK(res.force_vae_tiling == 1u);
        CHECK(res.recommended_tile_size == 384);

        // v79 16G gets STANDARD (arch default 512M dyn).
        imagegen_capability_config_v1_init(&cfg);
        cfg.ram_tier       = IMAGEGEN_RAM_TIER_16G;
        cfg.hexagon_arch   = 79;
        cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
        cfg.flags          = IMAGEGEN_CAP_FLAG_DUAL_HTP_SUPPORTED;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_STANDARD);
        CHECK(res.recommended_htp_sessions == 2u);
        CHECK(res.mbuf_dyn_bytes == 512LL * kMiB);
        CHECK(res.hexagon_mbuf[0] == '\0');
        CHECK(res.recommended_tile_size == 384);

        // v81 12G gets STANDARD with 1536M dyn -> 576px tiled VAE.
        imagegen_capability_config_v1_init(&cfg);
        cfg.ram_tier       = IMAGEGEN_RAM_TIER_12G;
        cfg.hexagon_arch   = 81;
        cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_STANDARD);
        CHECK(std::strcmp(res.hexagon_mbuf, "1536M,1536M,5120M") == 0);
        CHECK(res.mbuf_dyn_bytes == 1536LL * kMiB);
        CHECK(res.force_vae_tiling == 1u);
        CHECK(res.recommended_tile_size == 576);
    }

    // Tier 3 (HIGH): v81/v85/v87 16G/24G+ unlocks untiled VAE (3072M dyn).
    {
        imagegen_capability_config_v1_init(&cfg);
        cfg.ram_tier       = IMAGEGEN_RAM_TIER_16G;
        cfg.hexagon_arch   = 85;
        cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_HIGH);
        CHECK(std::strcmp(res.hexagon_mbuf, "3072M,1536M,6144M") == 0);
        CHECK(res.mbuf_dyn_bytes == 3072LL * kMiB);
        CHECK(res.force_vae_tiling == 0u);
        CHECK(res.recommended_tile_size == 0);
        CHECK((res.notes_flags & IMAGEGEN_POLICY_NOTE_VMEM_AUTO_DERIVED) != 0u);

        // Caller explicit downgrade (CONSTRAINED on v85 16G) is respected.
        cfg.vmem_tier = IMAGEGEN_VMEM_TIER_CONSTRAINED;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_CONSTRAINED);
        CHECK(std::strcmp(res.hexagon_mbuf, "256M,512M,4096M") == 0);
        CHECK(res.force_vae_tiling == 1u);
        CHECK(res.recommended_tile_size == 256);
        CHECK((res.notes_flags & IMAGEGEN_POLICY_NOTE_VMEM_AUTO_DERIVED) == 0u);

        // Caller over-request (HIGH on v73 16G) is clamped safely to CONSTRAINED.
        imagegen_capability_config_v1_init(&cfg);
        cfg.ram_tier       = IMAGEGEN_RAM_TIER_16G;
        cfg.vmem_tier      = IMAGEGEN_VMEM_TIER_HIGH;
        cfg.hexagon_arch   = 73;
        cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_CONSTRAINED);
        CHECK((res.notes_flags & IMAGEGEN_POLICY_NOTE_VMEM_AUTO_DERIVED) != 0u);
    }

    // 3. HyperOS DMA-BUF cap clamps v81/v79 16G+ down to CONSTRAINED + 1280M total cap + single HTP.
    {
        imagegen_capability_config_v1_init(&cfg);
        cfg.ram_tier       = IMAGEGEN_RAM_TIER_24G_PLUS;
        cfg.vmem_tier      = IMAGEGEN_VMEM_TIER_HIGH;
        cfg.hexagon_arch   = 81;
        cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
        cfg.flags          = IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP | IMAGEGEN_CAP_FLAG_DUAL_HTP_SUPPORTED;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_CONSTRAINED);
        CHECK(res.recommended_htp_sessions == 1u);
        CHECK(std::strcmp(res.hexagon_mbuf, "256M,512M,1280M") == 0);
        CHECK(res.mbuf_dyn_bytes == 256LL * kMiB);
        CHECK(res.force_vae_tiling == 1u);
        CHECK(res.recommended_tile_size == 256);
        CHECK(res.capacity_margin_mb == kHyperOsCapacityMarginMb);
        CHECK((res.notes_flags & IMAGEGEN_POLICY_NOTE_HYPEROS_DMABUF_CAPPED) != 0u);
    }

    // 4. Low-memory pressure steps HIGH -> STANDARD and forces tiling.
    {
        imagegen_capability_config_v1_init(&cfg);
        cfg.ram_tier       = IMAGEGEN_RAM_TIER_16G;
        cfg.hexagon_arch   = 81;
        cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
        cfg.flags          = IMAGEGEN_CAP_FLAG_LOW_MEMORY_PRESSURE;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_STANDARD);
        CHECK(res.force_vae_tiling == 1u);
        CHECK(res.capacity_margin_mb == 128);
        CHECK((res.notes_flags & IMAGEGEN_POLICY_NOTE_LOW_MEMORY_CLAMPED) != 0u);
    }

    // 5. Runtime quarantine flags disable the quarantined backend without touching persistent capability.
    {
        imagegen_capability_config_v1_init(&cfg);
        cfg.ram_tier       = IMAGEGEN_RAM_TIER_16G;
        cfg.hexagon_arch   = 81;
        cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
        cfg.vulkan_status  = IMAGEGEN_BACKEND_STATUS_READY;
        cfg.flags          = IMAGEGEN_CAP_FLAG_HEXAGON_QUARANTINED;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.allow_hexagon == 0u);
        CHECK(res.allow_vulkan == 1u);
        CHECK(res.preferred_backend == IMAGEGEN_BACKEND_VULKAN);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_NONE);
        CHECK((res.notes_flags & IMAGEGEN_POLICY_NOTE_HEXAGON_QUARANTINED) != 0u);

        cfg.flags |= IMAGEGEN_CAP_FLAG_VULKAN_QUARANTINED;
        imagegen_policy_resolution_v1_init(&res);
        CHECK(resolve_capability_policy_v1(&cfg, &res) == IMAGEGEN_POLICY_OK);
        CHECK(res.allow_hexagon == 0u);
        CHECK(res.allow_vulkan == 0u);
        CHECK(res.preferred_backend == IMAGEGEN_BACKEND_CPU);
        CHECK((res.notes_flags & IMAGEGEN_POLICY_NOTE_VULKAN_QUARANTINED) != 0u);
    }
}

static void test_apply_capability_config_transaction_and_overrides() {
    imagegen_capability_config_v1 cfg;
    imagegen_capability_config_v1_init(&cfg);
    cfg.ram_tier       = IMAGEGEN_RAM_TIER_16G;
    cfg.hexagon_arch   = 81;
    cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
    cfg.flags          = IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP;

    // 1. Atomic apply updates unset runtime_cfg fields and populates optional resolution_out.
    {
        imagegen_runtime_config_v1 rt;
        imagegen_runtime_config_v1_init(&rt);
        imagegen_policy_resolution_v1 res;
        imagegen_policy_resolution_v1_init(&res);

        CHECK(apply_capability_config_v1(&cfg, &rt, &res) == IMAGEGEN_POLICY_OK);
        CHECK(rt.hexagon_mbuf != nullptr);
        CHECK(std::strcmp(rt.hexagon_mbuf, "256M,512M,1280M") == 0);
        CHECK(rt.capacity_margin_mb == kHyperOsCapacityMarginMb);
        CHECK(rt.hexagon_oppoll == 0);
        CHECK(res.effective_vmem_tier == IMAGEGEN_VMEM_TIER_CONSTRAINED);
    }

    // 2. Caller explicit overrides on runtime_cfg are preserved, and resolution_out may be NULL.
    {
        imagegen_runtime_config_v1 rt;
        imagegen_runtime_config_v1_init(&rt);
        rt.hexagon_mbuf       = "768M,768M,2048M";
        rt.capacity_margin_mb = 1024;
        rt.hexagon_oppoll     = 1;

        CHECK(apply_capability_config_v1(&cfg, &rt, nullptr) == IMAGEGEN_POLICY_OK);
        CHECK(std::strcmp(rt.hexagon_mbuf, "768M,768M,2048M") == 0);
        CHECK(rt.capacity_margin_mb == 1024);
        CHECK(rt.hexagon_oppoll == 1);
    }

    // 3. Transaction atomicity: any validation failure leaves runtime_cfg byte-for-byte unchanged.
    {
        imagegen_runtime_config_v1 rt;
        imagegen_runtime_config_v1_init(&rt);
        rt.hexagon_hostbuf = 1;
        const imagegen_runtime_config_v1 before = rt;

        // Invalid enum in cfg
        imagegen_capability_config_v1 bad_cfg = cfg;
        bad_cfg.vmem_tier = 99u;
        CHECK(apply_capability_config_v1(&bad_cfg, &rt, nullptr) == IMAGEGEN_POLICY_ERR_INVALID_ENUM);
        CHECK(std::memcmp(&rt, &before, sizeof(rt)) == 0);

        // Truncated resolution_out must NOT mutate runtime_cfg before failing!
        imagegen_policy_resolution_v1 tiny_out;
        imagegen_policy_resolution_v1_init(&tiny_out);
        tiny_out.struct_size = 8u;
        CHECK(apply_capability_config_v1(&cfg, &rt, &tiny_out) == IMAGEGEN_POLICY_ERR_STRUCT_TOO_SMALL);
        CHECK(std::memcmp(&rt, &before, sizeof(rt)) == 0);

        // Bad runtime_cfg abi_version / truncated struct_bytes
        imagegen_runtime_config_v1 bad_rt = rt;
        bad_rt.abi_version = 99u;
        CHECK(apply_capability_config_v1(&cfg, &bad_rt, nullptr) == IMAGEGEN_POLICY_ERR_INVALID_VERSION);
        bad_rt = rt;
        bad_rt.struct_bytes = 4u;
        CHECK(apply_capability_config_v1(&cfg, &bad_rt, nullptr) == IMAGEGEN_POLICY_ERR_STRUCT_TOO_SMALL);

        // Null args
        CHECK(apply_capability_config_v1(nullptr, &rt, nullptr) == IMAGEGEN_POLICY_ERR_NULL_ARG);
        CHECK(apply_capability_config_v1(&cfg, nullptr, nullptr) == IMAGEGEN_POLICY_ERR_NULL_ARG);
    }

    // 4. Helper sanity: vmem_tier_name and ram_tier_to_imagegen_c.
    CHECK(std::strcmp(vmem_tier_name(IMAGEGEN_VMEM_TIER_NONE), "NONE") == 0);
    CHECK(std::strcmp(vmem_tier_name(IMAGEGEN_VMEM_TIER_CONSTRAINED), "CONSTRAINED") == 0);
    CHECK(std::strcmp(vmem_tier_name(IMAGEGEN_VMEM_TIER_STANDARD), "STANDARD") == 0);
    CHECK(std::strcmp(vmem_tier_name(IMAGEGEN_VMEM_TIER_HIGH), "HIGH") == 0);
    CHECK(std::strcmp(vmem_tier_name(77u), "UNKNOWN") == 0);
    CHECK(ram_tier_to_imagegen_c(mobiinfer::RamTier::RAM_16G) == IMAGEGEN_RAM_TIER_16G);
}

static void test_android_image_limits() {
    using namespace android_image_policy;
    CHECK(htp_init_failed("[sdcpp:E] failed to initialize backend 'HTP0' --- ggml_extend_backend.cpp:1379"));
    CHECK(htp_init_failed("[sdcpp:E] backend 'HTP0' was not found --- ggml_extend_backend.cpp:1373"));
    CHECK(!htp_init_failed("[sdcpp:W] failed to initialize backend 'HTP0' --- ggml_extend_backend.cpp:1379"));
    CHECK(!htp_init_failed("[sdcpp:E] failed to initialize backend 'CPU' --- ggml_extend_backend.cpp:1379"));
    CHECK(!htp_init_failed("[sdcpp:E] model /tmp/backend 'HTP0' was not found --- ggml_extend_backend.cpp:1379"));
    CHECK(!htp_init_failed("[sdcpp:E] failed to initialize backend 'HTP0' --- model_loader.cpp:1379"));

    CHECK(within_mbuf_cap("128M,512M,1024M", "256M,512M,1280M"));
    for (const char * invalid : {"", "256M", "1M,2M", "0,2M,3M", "1M,2M,3M,4M",
                                 "512M,256M,1024M", "128M,1024M,1280M", "128M,256M,2048M"}) {
        CHECK(!within_mbuf_cap(invalid, "256M,512M,1280M"));
    }
    VaeTilingDecision vae;
    limit_vae(vae, 0, 0, 0, 0, 0);
    CHECK(!vae.enabled);
    limit_vae(vae, 576, 0, 1536 * kMiB, 0, 0);
    CHECK(vae.enabled && vae.tile_size == 576);
    limit_vae(vae, 576, 0, 512 * kMiB, 0, 0);
    CHECK(vae.tile_size == 384);
    limit_vae(vae, 256, 0, 512 * kMiB, 0, 0);
    CHECK(vae.tile_size == 256);
    vae = {};
    limit_vae(vae, 256, 0, 256 * kMiB, 128, 0.125f);
    CHECK(vae.enabled && vae.tile_size == 128 && vae.tile_overlap == 0.125f);
    vae = {};
    limit_vae(vae, 576, 100 * kMiB, 3072 * kMiB, 4096, 0);
    CHECK(vae.tile_size == 256);
}

// The host CMake target links the exported ABI. The standalone header test
// remains usable without building stable-diffusion.cpp.
#ifdef IMAGEGEN_TEST_PUBLIC_ABI
static void test_android_image_runtime() {
    using namespace android_image_policy;
    const std::string one = "diffusion=HTP0,te=HTP0,vae=HTP0";
    const std::string two = "diffusion=HTP0,te=HTP1,vae=HTP0";
    const std::string small = "128M,512M,1024M";
    const std::string large = "3072M,1536M,6144M";
    imagegen_capability_config_v1 cfg;
    imagegen_capability_config_v1_init(&cfg);
    imagegen_runtime_config_v1 rt;
    imagegen_runtime_config_v1_init(&rt);
    rt.hexagon_oppoll = 11;
    rt.capacity_margin_mb = 64;
    imagegen_policy_resolution_v1 policy;
    cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_PENDING;
    cfg.hexagon_arch = 81;
    cfg.ram_tier = IMAGEGEN_RAM_TIER_16G;
    cfg.vulkan_status = IMAGEGEN_BACKEND_STATUS_READY;
    CHECK(!configure(cfg, one, "", rt, policy));
    CHECK(!policy.allow_hexagon && policy.allow_vulkan);
    cfg.hexagon_status = IMAGEGEN_BACKEND_STATUS_READY;
    CHECK(configure(cfg, one, "", rt, policy));
    CHECK(policy.effective_vmem_tier == IMAGEGEN_VMEM_TIER_HIGH && !policy.force_vae_tiling);
    CHECK(rt.hexagon_mbuf && std::string(rt.hexagon_mbuf) == large);
    CHECK(rt.capacity_margin_mb == 64 && rt.hexagon_oppoll == 11);
    const auto high = policy;
    CHECK(!configure(cfg, two, "", rt, policy));
    cfg.flags = IMAGEGEN_CAP_FLAG_DUAL_HTP_SUPPORTED;
    CHECK(configure(cfg, two, "", rt, policy));
    CHECK(policy.recommended_htp_sessions == 2);
    cfg.flags |= IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP;
    CHECK(!configure(cfg, two, "", rt, policy));
    CHECK(configure(cfg, one, large, rt, policy));
    CHECK(policy.recommended_htp_sessions == 1 && rt.capacity_margin_mb == 768);
    CHECK(std::string(rt.hexagon_mbuf) == "256M,512M,1280M");
    CHECK(tile_ceiling(high.mbuf_dyn_bytes, policy) == 256);
    CHECK(tile_ceiling(policy.mbuf_dyn_bytes, high) == 256);
    CHECK(configure(cfg, one, small, rt, policy));
    CHECK(std::string(rt.hexagon_mbuf) == small && policy.mbuf_dyn_bytes == 128 * kMiB);
    cfg.flags = IMAGEGEN_CAP_FLAG_LOW_MEMORY_PRESSURE;
    CHECK(configure(cfg, one, large, rt, policy));
    CHECK(rt.capacity_margin_mb == 128 && policy.recommended_tile_size == 576);
    CHECK(std::string(rt.hexagon_mbuf) == "1536M,1536M,5120M");
    CHECK(tile_ceiling(policy.mbuf_dyn_bytes, policy) == 576);
    const auto first_low_memory_pool = policy.mbuf_dyn_bytes;
    cfg.flags = IMAGEGEN_CAP_FLAG_NONE;
    CHECK(configure(cfg, one, "", rt, policy));
    CHECK(rt.capacity_margin_mb == 64 && tile_ceiling(first_low_memory_pool, policy) == 0);

    // A pressure-limited first load on v79 latches a genuinely smaller pool.
    cfg.flags = IMAGEGEN_CAP_FLAG_LOW_MEMORY_PRESSURE;
    cfg.hexagon_arch = 79;
    CHECK(configure(cfg, one, "", rt, policy));
    CHECK(rt.capacity_margin_mb == 128 && policy.recommended_tile_size == 256);
    const auto first_constrained_pool = policy.mbuf_dyn_bytes;
    cfg.flags = IMAGEGEN_CAP_FLAG_NONE;
    CHECK(configure(cfg, one, "", rt, policy));
    CHECK(policy.recommended_tile_size == 384);
    CHECK(tile_ceiling(first_constrained_pool, policy) == 256);

    cfg.hexagon_arch = 75;
    CHECK(configure(cfg, one, "", rt, policy));
    CHECK(policy.recommended_tile_size == 384 && rt.capacity_margin_mb == 64);
    cfg.hexagon_arch = 79;
    CHECK(configure(cfg, one, "", rt, policy));
    CHECK(rt.hexagon_mbuf == nullptr && policy.recommended_tile_size == 384);
    CHECK(configure(cfg, one, small, rt, policy));
    CHECK(rt.hexagon_mbuf == small.c_str());
    cfg.flags = IMAGEGEN_CAP_FLAG_HEXAGON_QUARANTINED;
    CHECK(!configure(cfg, one, "", rt, policy));
    CHECK(policy.allow_vulkan && !policy.allow_hexagon);
    std::puts("test_android_image_runtime: linked imagegen ABI PASS");
}
#endif

static void test_h3_prefetch_policy() {
    using namespace imagegen_policy;
    // Non-H3 models always preserve params->disable_prefetch regardless of env.
    {
        const auto d = resolve_h3_prefetch_policy(false, true, "0");
        CHECK(d.disable_prefetch == true);
        CHECK(std::strcmp(d.source, "param") == 0);
        CHECK(!d.overrode_param && !d.invalid_env);
    }
    {
        const auto d = resolve_h3_prefetch_policy(false, false, "1");
        CHECK(d.disable_prefetch == false);
        CHECK(std::strcmp(d.source, "param") == 0);
        CHECK(!d.overrode_param && !d.invalid_env);
    }
    // H3 video preserves caller's explicit disable_prefetch when env is unset/empty.
    {
        const auto d = resolve_h3_prefetch_policy(true, true, nullptr);
        CHECK(d.disable_prefetch == true);
        CHECK(std::strcmp(d.source, "param") == 0);
        CHECK(!d.overrode_param && !d.invalid_env);
    }
    {
        const auto d = resolve_h3_prefetch_policy(true, false, "");
        CHECK(d.disable_prefetch == false);
        CHECK(std::strcmp(d.source, "param") == 0);
        CHECK(!d.overrode_param && !d.invalid_env);
    }
    // Explicit env opt-out values override param=false.
    for (const char * v : {"1", "true", "TRUE", " on ", "Yes"}) {
        const auto d = resolve_h3_prefetch_policy(true, false, v);
        CHECK(d.disable_prefetch == true);
        CHECK(std::strcmp(d.source, "env") == 0);
        CHECK(d.overrode_param && !d.invalid_env);
    }
    // Explicit env opt-in values override param=true.
    for (const char * v : {"0", "false", "OFF", " no "}) {
        const auto d = resolve_h3_prefetch_policy(true, true, v);
        CHECK(d.disable_prefetch == false);
        CHECK(std::strcmp(d.source, "env") == 0);
        CHECK(d.overrode_param && !d.invalid_env);
    }
    // Invalid env value falls back to caller's param and flags invalid_env.
    {
        const auto d = resolve_h3_prefetch_policy(true, true, "maybe");
        CHECK(d.disable_prefetch == true);
        CHECK(std::strcmp(d.source, "param") == 0);
        CHECK(!d.overrode_param && d.invalid_env);
    }
    {
        const auto d = resolve_h3_prefetch_policy(true, false, "maybe");
        CHECK(d.disable_prefetch == false);
        CHECK(std::strcmp(d.source, "param") == 0);
        CHECK(!d.overrode_param && d.invalid_env);
    }
}

int main() {
    test_arch_parsing();
    test_size_token_parsing();
    test_mbuf_and_oppoll_policy();
    test_vae_tiling_policy();
    test_scoped_env_restoration();
    test_runtime_config_init_defaults();
    test_generated_image_validation();
    test_arm64_cpu_capability_gate();
    test_android_image_limits();
#ifdef IMAGEGEN_TEST_PUBLIC_ABI
    test_android_image_runtime();
#endif
    test_capability_config_validation_and_version_evolution();
    test_capability_v68_v69_rejection_and_vmem_tiers();
    test_apply_capability_config_transaction_and_overrides();
    test_h3_prefetch_policy();
    std::printf("test_image_policy: ALL PASS\n");
    return 0;
}
