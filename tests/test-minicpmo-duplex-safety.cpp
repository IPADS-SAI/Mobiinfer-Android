// Host + ASan/UBSan safety regression suite for MiniCPM-o 5.5 full-duplex stack:
// 1. Unified Omni memory headroom & HyperOS DMA-BUF policy SSOT (omni-impl.h + ram_tier.h)
// 2. Explicit prompt_cache_override plumbing without mutating process environ
// 3. Fail-closed Vision & Audition error propagation (zero GGML_ABORT on invalid inputs/models)
// 4. MiniCpmOHandleRegistry shared_ptr + shared_mutex + leaf stop_signal_mtx concurrency safety

#include "omni-impl.h"
#include "audition.h"
#include "common/common.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "minicpmo_handle_registry.h"
#include "omni.h"
#include "ram_tier.h"
#include "token2wav/t2w-stream-config.h"
#include "vision.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<int> g_pass{0};
std::atomic<int> g_fail{0};
std::mutex g_log_mtx;

void check_impl(bool cond, const char * expr, const std::string & msg, int line) {
    if (!cond) {
        std::lock_guard<std::mutex> lk(g_log_mtx);
        std::cerr << "[FAIL] line " << line << ": " << expr;
        if (!msg.empty()) {
            std::cerr << " (" << msg << ")";
        }
        std::cerr << "\n";
        g_fail.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_pass.fetch_add(1, std::memory_order_relaxed);
    }
}

#define CHECK(cond)          check_impl((cond), #cond, "", __LINE__)
#define CHECK_MSG(cond, msg) check_impl((cond), #cond, (msg), __LINE__)

struct ScopedTempDir {
    std::filesystem::path dir;

    explicit ScopedTempDir(const std::string & tag) {
        static std::atomic<int> counter{0};
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() /
              ("mobi_minicpmo_duplex_test_" + tag + "_" + std::to_string(stamp) + "_" +
               std::to_string(counter.fetch_add(1)));
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

// ----------------------------------------------------------------------------
// Suite 1: Unified Omni Memory Policy SSOT & HyperOS DMA-BUF Gating
// ----------------------------------------------------------------------------
void test_omni_memory_policy_ssot_and_hyperos() {
    // Verify 1-to-1 SSOT constants mirrored by Kotlin EngineCapabilityArbitrator.
    CHECK(kOmniMemoryPolicyVersion == 1);
    CHECK(kOmniAudioBorrowHeadroomMib == 1450);
    CHECK(kOmniVideoBorrowHeadroomMib == 2600);
    CHECK(kOmniDsparkHeadroomMib == 320);
    CHECK(kOmniHyperOsDmaBufHardCapMib == 1536);
    CHECK(kOmniHyperOsBorrowCushionMib == 512);
    CHECK(kOmniHyperOsVoiceMinAvailMib == 2048);
    CHECK(kOmniStandaloneDsparkMinAvailMib == 5200);
    CHECK(kOmniDuplexHighHeadroomMinAvailMib == 7000);

    // Borrow headroom parity (non-HyperOS vs HyperOS).
    CHECK(omni_borrow_base_headroom_mib(/*is_video=*/false, /*hyperos=*/false) == 1450);
    CHECK(omni_borrow_base_headroom_mib(/*is_video=*/true,  /*hyperos=*/false) == 2600);
    CHECK(omni_borrow_base_headroom_mib(/*is_video=*/false, /*hyperos=*/true)  == 2048);
    CHECK(omni_borrow_base_headroom_mib(/*is_video=*/true,  /*hyperos=*/true)  == 3112);

    CHECK(omni_borrow_total_headroom_mib(/*is_video=*/false, /*has_draft=*/true, /*hyperos=*/false) == 1770);
    CHECK(omni_borrow_total_headroom_mib(/*is_video=*/true,  /*has_draft=*/true, /*hyperos=*/false) == 2920);
    CHECK(omni_borrow_total_headroom_mib(/*is_video=*/false, /*has_draft=*/true, /*hyperos=*/true)  == 2048);
    CHECK(omni_borrow_total_headroom_mib(/*is_video=*/true,  /*has_draft=*/true, /*hyperos=*/true)  == 3112);

    // RAM tier gating using common/ram_tier.h boundaries.
    const int64_t ram_6g  = static_cast<int64_t>(mobiinfer::kRamTier6GbBytes - 1000000ULL);
    const int64_t ram_8g  = static_cast<int64_t>(mobiinfer::kRamTier6GbBytes + 1000000000ULL);
    const int64_t ram_12g = static_cast<int64_t>(mobiinfer::kRamTier12GbBytes + 1000000000ULL);
    const int64_t ram_16g = static_cast<int64_t>(mobiinfer::kRamTier16GbBytes + 2000000000ULL);
    const int64_t ram_24g = static_cast<int64_t>(mobiinfer::kRamTier24GbBytes + 4000000000ULL);

    CHECK(!omni_ram_tier_admits_native_init(ram_6g));
    CHECK(omni_ram_tier_admits_native_init(ram_8g));
    CHECK(omni_ram_tier_admits_native_init(ram_12g));
    CHECK(omni_ram_tier_admits_native_init(ram_16g));
    CHECK(omni_ram_tier_admits_native_init(ram_24g));
    CHECK(omni_ram_tier_admits_native_init(0)); // unknown RAM stays conservative, not hard-blocked

    // Constrained video ceiling: <14 GiB OR HyperOS DMA-BUF-capped.
    CHECK(omni_requires_constrained_video_ceiling(ram_12g, false));
    CHECK(!omni_requires_constrained_video_ceiling(ram_16g, false));
    CHECK(omni_requires_constrained_video_ceiling(ram_16g, true));
    CHECK(omni_requires_constrained_video_ceiling(ram_24g, true));

    // DSpark draft admission across RAM tiers, borrow/standalone, and HyperOS cap.
    CHECK(!omni_allow_dspark_draft(false, false, false, 16000, ram_24g, false));
    CHECK(!omni_allow_dspark_draft(true,  false, false, 16000, ram_6g,  false));
    CHECK(!omni_allow_dspark_draft(true,  false, false, 16000, ram_8g,  false));
    CHECK(!omni_allow_dspark_draft(true,  false, false, 16000, ram_24g, true));
    CHECK(!omni_allow_dspark_draft(true,  true,  true,  16000, ram_24g, true));
    CHECK(!omni_allow_dspark_draft(true,  false, false, 5199,  ram_16g, false));
    CHECK(omni_allow_dspark_draft(true,   false, false, 5200,  ram_16g, false));
    CHECK(!omni_allow_dspark_draft(true,  true,  true,  2919,  ram_16g, false));
    CHECK(omni_allow_dspark_draft(true,   true,  true,  2920,  ram_16g, false));
    CHECK(!omni_allow_dspark_draft(true,  true,  false, 1769,  ram_16g, false));
    CHECK(omni_allow_dspark_draft(true,   true,  false, 1770,  ram_16g, false));

    // Duplex pf-delta retain & graph cache gating.
    CHECK(!omni_allow_duplex_pf_delta_retain(true, 2, 7000, ram_12g, false));
    CHECK(!omni_allow_duplex_pf_delta_retain(true, 2, 6999, ram_16g, false));
    CHECK(!omni_allow_duplex_pf_delta_retain(true, 2, 9000, ram_24g, true));
    CHECK(!omni_allow_duplex_pf_delta_retain(true, 1, 9000, ram_24g, false));
    CHECK(omni_allow_duplex_pf_delta_retain(true,  2, 7000, ram_16g, false));
    CHECK(omni_duplex_graph_cache_size(true, 9000, ram_24g, false) == 16);
    CHECK(omni_duplex_graph_cache_size(true, 9000, ram_24g, true)  == 8);

    // Paged & fixed-window MoE profiles reject <=6G and enforce HyperOS caps.
    CHECK(omni_paged_moe_profile(16000, 4500, 320, 58, ram_6g, false, 0, false).window == 0);
    CHECK(omni_fixed_window_moe_profile(16000, 4500, 320, 58, ram_6g, false, false).window == 0);

    const auto hyperos_paged_video = omni_paged_moe_profile(16000, 6700, 320, 58, ram_24g, true, 0, true);
    CHECK(hyperos_paged_video.window == 16 && hyperos_paged_video.draft_max == 0);

    const auto hyperos_paged_voice = omni_paged_moe_profile(16000, 4500, 320, 58, ram_24g, false, 0, true);
    CHECK(hyperos_paged_voice.window <= 32 && hyperos_paged_voice.draft_max == 0);

    const auto hyperos_fixed_video = omni_fixed_window_moe_profile(16000, 6700, 320, 58, ram_24g, true, true);
    CHECK(hyperos_fixed_video.window == 16 && hyperos_fixed_video.draft_max == 0);

    const auto hyperos_fixed_voice = omni_fixed_window_moe_profile(16000, 4500, 320, 58, ram_24g, false, true);
    CHECK(hyperos_fixed_voice.window == 32 && hyperos_fixed_voice.draft_max == 0);
}

// ----------------------------------------------------------------------------
// Suite 2: Explicit prompt_cache_override plumbing without touching environ
// ----------------------------------------------------------------------------
void test_explicit_prompt_cache_plumbing_no_env_mutation() {
    using omni::flow::resolve_t2w_prompt_cache_override;
    using omni::flow::t2w_prompt_cache_candidates;

    // Precedence: explicit override wins over env; empty falls back to env; both empty -> "".
    CHECK(resolve_t2w_prompt_cache_override("/explicit/male.gguf", "/env/other.gguf") == "/explicit/male.gguf");
    CHECK(resolve_t2w_prompt_cache_override("/explicit/male.gguf", "") == "/explicit/male.gguf");
    CHECK(resolve_t2w_prompt_cache_override("", "/env/other.gguf") == "/env/other.gguf");
    CHECK(resolve_t2w_prompt_cache_override("", "").empty());

    // Candidate generation with explicit path places explicit path first.
    const auto explicit_cands = t2w_prompt_cache_candidates(
        "/tmp/t2w", /*duplex=*/true,
        resolve_t2w_prompt_cache_override("/tmp/t2w/prompt_cache-nt3-warm.gguf", ""),
        "");
    CHECK(!explicit_cands.empty() && explicit_cands.front() == "/tmp/t2w/prompt_cache-nt3-warm.gguf");

    // Verify default order when explicit and env are both empty.
    const auto default_cands = t2w_prompt_cache_candidates(
        "/tmp/t2w", /*duplex=*/true,
        resolve_t2w_prompt_cache_override("", ""),
        "");
    CHECK(!default_cands.empty());
    CHECK(default_cands.front() != "/tmp/t2w/prompt_cache-nt3-warm.gguf");

    // Concurrent readers of getenv("OMNI_T2W_PROMPT_CACHE") alongside omni_init
    // carrying explicit prompt_cache_override must observe zero process-env mutation.
    const char * env_before_ptr = std::getenv("OMNI_T2W_PROMPT_CACHE");
    const std::string env_before = env_before_ptr ? env_before_ptr : "<UNSET>";
    std::atomic<bool> stop_readers{false};
    std::atomic<bool> env_changed{false};

    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&]() {
            while (!stop_readers.load(std::memory_order_acquire)) {
                const char * cur_ptr = std::getenv("OMNI_T2W_PROMPT_CACHE");
                const std::string cur = cur_ptr ? cur_ptr : "<UNSET>";
                if (cur != env_before) {
                    env_changed.store(true, std::memory_order_release);
                }
                std::this_thread::yield();
            }
        });
    }

    // Exercise omni_init with explicit prompt_cache_override on a fast-fail missing path:
    // proves the new parameter compiles, routes cleanly, rolls back on error, and never mutates environ.
    for (const std::string & cache_path : {
             std::string(""),
             std::string("/nonexistent/prompt_cache-nt3-male.gguf"),
             std::string("nt2") }) {
        common_params params;
        params.model.path = "/nonexistent/minicpmo-llm.gguf";
        params.apm_model  = "/nonexistent/minicpmo-audio.gguf";
        omni_context * ctx = omni_init(
            &params, /*media_type=*/1, /*use_tts=*/false, "",
            /*tts_gpu_layers=*/0, /*token2wav_device=*/"cpu", /*duplex_mode=*/true,
            /*existing_model=*/nullptr, /*existing_ctx=*/nullptr,
            /*base_output_dir=*/"", /*audio_use_gpu=*/false,
            /*prompt_cache_override=*/cache_path);
        CHECK(ctx == nullptr);
    }

    // Explicit allow_vision_htp=false must not mutate OMNI_VISION_ALLOW_HTP in environ.
    {
        const auto had_vhtp = std::getenv("OMNI_VISION_ALLOW_HTP");
        const std::string before_vhtp = had_vhtp ? std::string(had_vhtp) : std::string("<unset>");
        common_params params;
        params.model.path = "/nonexistent/minicpmo-llm.gguf";
        omni_context * ctx = omni_init(
            &params, 2, false, "", 0, "cpu", true, nullptr, nullptr, "", false,
            /*prompt_cache_override=*/"", /*allow_vision_htp=*/false);
        CHECK(ctx == nullptr);
        const auto after_vhtp = std::getenv("OMNI_VISION_ALLOW_HTP");
        CHECK((after_vhtp ? std::string(after_vhtp) : std::string("<unset>")) == before_vhtp);
    }

    stop_readers.store(true, std::memory_order_release);
    for (auto & t : readers) {
        t.join();
    }
    CHECK(!env_changed.load(std::memory_order_acquire));
}

// ----------------------------------------------------------------------------
// Suite 3: Vision & Audition Fail-Closed Error Propagation (Zero GGML_ABORT)
// ----------------------------------------------------------------------------
static bool write_synthetic_vpm_o55(const std::filesystem::path & path, int scale_factor = 2) {
    constexpr int image_size = 32;
    constexpr int patch_size = 4;
    constexpr int embd = 32;
    constexpr float mean[] = {0.5f, 0.5f, 0.5f};
    constexpr float stddev[] = {0.5f, 0.5f, 0.5f};

    const gguf_context_ptr gguf(gguf_init_empty());
    const ggml_context_ptr weights(ggml_init({8 * 1024 * 1024, nullptr, false}));
    if (!gguf || !weights) {
        return false;
    }
    gguf_set_val_str(gguf.get(), "general.model_type", "MiniCPM-o-5.5");
    gguf_set_val_u32(gguf.get(), "clip.vision.image_size", image_size);
    gguf_set_val_u32(gguf.get(), "clip.vision.patch_size", patch_size);
    gguf_set_val_u32(gguf.get(), "clip.vision.embedding_length", embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.feed_forward_length", 2 * embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.projection_dim", embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.attention.head_count", 2);
    gguf_set_val_u32(gguf.get(), "clip.vision.block_count", 1);
    gguf_set_val_u32(gguf.get(), "clip.vision.projector.scale_factor", static_cast<uint32_t>(scale_factor));
    gguf_set_val_f32(gguf.get(), "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_arr_data(gguf.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gguf.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, stddev, 3);
    const int32_t insert_layer[] = {0};
    gguf_set_arr_data(gguf.get(), "clip.vision.wa_layer_indexes", GGUF_TYPE_INT32, insert_layer, 1);

    auto add_zeros = [&](const char * name, ggml_tensor * t, float fill = 0.05f) {
        ggml_set_name(t, name);
        std::vector<float> vals(ggml_nelements(t), fill);
        if (t->type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(vals.data(), static_cast<ggml_fp16_t *>(t->data), vals.size());
        } else {
            std::memcpy(t->data, vals.data(), ggml_nbytes(t));
        }
        gguf_add_tensor(gguf.get(), t);
    };

    add_zeros("v.patch_embd.weight", ggml_new_tensor_4d(weights.get(), GGML_TYPE_F16, patch_size, patch_size, 3, embd));
    add_zeros("v.position_embd.weight", ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, embd, 70 * 70));
    for (const char * name : {"v.blk.0.attn_q.weight", "v.blk.0.attn_k.weight", "v.blk.0.attn_v.weight", "v.blk.0.attn_out.weight"}) {
        add_zeros(name, ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, embd, embd));
    }
    add_zeros("v.blk.0.ffn_up.weight",   ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, embd, 2 * embd));
    add_zeros("v.blk.0.ffn_down.weight", ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, 2 * embd, embd));
    if (scale_factor == 4) {
        add_zeros("v.vit_merger.ln1.weight",      ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, embd), 1.0f);
        add_zeros("v.vit_merger.ln1.bias",        ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, embd), 0.0f);
        for (const char * name : {"v.vit_merger.attn_q.weight", "v.vit_merger.attn_k.weight",
                                  "v.vit_merger.attn_v.weight", "v.vit_merger.attn_out.weight"}) {
            add_zeros(name, ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, embd, embd));
        }
        add_zeros("v.vit_merger.ds_ln.weight",       ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 4 * embd), 1.0f);
        add_zeros("v.vit_merger.ds_ln.bias",         ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 4 * embd), 0.0f);
        add_zeros("v.vit_merger.ds_ffn_up.weight",   ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, 4 * embd, 4 * embd));
        add_zeros("v.vit_merger.ds_ffn_down.weight", ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, 4 * embd, embd));
    }
    add_zeros("mm.input_norm.weight",    ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 4 * embd), 1.0f);
    add_zeros("mm.up.weight",            ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, 4 * embd, 2 * embd));
    add_zeros("mm.down.weight",          ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, 2 * embd, embd));
    return gguf_write_to_file(gguf.get(), path.string().c_str(), false);
}

// Writes a legacy MiniCPM_o VPM with an unsupported minicpmv_version (999) and
// minicpmv_query_num == 0 so vision_n_output_tokens_for_image hits the exact
// branch that previously invoked GGML_ABORT("Unknown minicpmv version").
static bool write_legacy_vpm_unknown_version(const std::filesystem::path & path) {
    constexpr int image_size = 28;
    constexpr int patch_size = 14;
    constexpr int embd = 128;
    constexpr float mean[] = {0.5f, 0.5f, 0.5f};
    constexpr float stddev[] = {0.5f, 0.5f, 0.5f};

    const gguf_context_ptr gguf(gguf_init_empty());
    const ggml_context_ptr weights(ggml_init({8 * 1024 * 1024, nullptr, false}));
    if (!gguf || !weights) {
        return false;
    }
    gguf_set_val_str(gguf.get(), "general.model_type", "MiniCPM-o");
    gguf_set_val_u32(gguf.get(), "clip.vision.image_size", image_size);
    gguf_set_val_u32(gguf.get(), "clip.vision.patch_size", patch_size);
    gguf_set_val_u32(gguf.get(), "clip.vision.embedding_length", embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.feed_forward_length", 2 * embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.projection_dim", embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.attention.head_count", 2);
    gguf_set_val_u32(gguf.get(), "clip.vision.block_count", 1);
    gguf_set_val_f32(gguf.get(), "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_arr_data(gguf.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gguf.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, stddev, 3);
    gguf_set_val_i32(gguf.get(), "clip.minicpmv_version", 999);
    gguf_set_val_i32(gguf.get(), "clip.minicpmv_query_num", 0);

    auto add = [&](const char * name, ggml_tensor * t, float fill = 0.05f) {
        ggml_set_name(t, name);
        std::vector<float> vals(ggml_nelements(t), fill);
        if (t->type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(vals.data(), static_cast<ggml_fp16_t *>(t->data), vals.size());
        } else {
            std::memcpy(t->data, vals.data(), ggml_nbytes(t));
        }
        gguf_add_tensor(gguf.get(), t);
    };

    add("v.patch_embd.weight", ggml_new_tensor_4d(weights.get(), GGML_TYPE_F16, patch_size, patch_size, 3, embd));
    add("v.position_embd.weight", ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, embd, 70 * 70));
    add("v.post_ln.weight", ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, embd), 1.0f);
    add("v.post_ln.bias",   ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, embd), 0.0f);
    for (const char * name : {"v.blk.0.attn_q.weight", "v.blk.0.attn_k.weight", "v.blk.0.attn_v.weight", "v.blk.0.attn_out.weight"}) {
        add(name, ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, embd, embd));
    }
    add("v.blk.0.ffn_up.weight",   ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, embd, 2 * embd));
    add("v.blk.0.ffn_down.weight", ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, 2 * embd, embd));
    add("resampler.pos_embed_k",   ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, embd, 70 * 70));
    add("resampler.query",         ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, embd, 64));
    add("resampler.kv.weight",     ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, embd, embd));
    add("resampler.proj.weight",   ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, embd, embd));
    add("resampler.ln_q.weight",   ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, embd), 1.0f);
    add("resampler.ln_q.bias",     ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, embd), 0.0f);
    add("resampler.ln_kv.weight",  ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, embd), 1.0f);
    add("resampler.ln_kv.bias",    ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, embd), 0.0f);
    add("resampler.ln_post.weight",ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, embd), 1.0f);
    add("resampler.ln_post.bias",  ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, embd), 0.0f);
    for (const char * name : {"resampler.attn.q.weight", "resampler.attn.k.weight", "resampler.attn.v.weight", "resampler.attn.out.weight"}) {
        add(name, ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, embd, embd));
    }
    for (const char * name : {"resampler.attn.q.bias", "resampler.attn.k.bias", "resampler.attn.v.bias", "resampler.attn.out.bias"}) {
        add(name, ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, embd), 0.0f);
    }
    return gguf_write_to_file(gguf.get(), path.string().c_str(), false);
}

void test_vision_and_audition_fail_closed_no_abort() {
    ScopedTempDir tmp("vision_audition");

    // 1. Null-context fail-closed checks on vision and audition public APIs.
    CHECK(vision_n_mmproj_embd(nullptr) < 0);
    CHECK(vision_n_output_tokens(nullptr) < 0);
    CHECK(vision_n_output_tokens_for_image(nullptr, nullptr) < 0);
    int gh = -1, gw = -1;
    vision_image_grid_dims(nullptr, nullptr, &gh, &gw);
    CHECK(gh == 0 && gw == 0);
    vision_image_f32_batch empty_batch;
    vision_image_u8 bad_u8{0, 0, {}};
    CHECK(!vision_image_preprocess(nullptr, &bad_u8, &empty_batch));
    vision_image_f32 dummy_f32{32, 32, std::vector<float>(3 * 32 * 32, 0.0f), true};
    float dummy_out[64] = {};
    CHECK(!vision_image_encode(nullptr, 1, &dummy_f32, dummy_out));
    CHECK(!vision_image_batch_encode(nullptr, 1, &empty_batch, dummy_out));

    CHECK(audition_n_mmproj_embd(nullptr) < 0);
    CHECK(audition_n_output_tokens(nullptr, nullptr) < 0);
    audition_audio_f32 dummy_mel{10, 80, std::vector<float>(800, 0.0f)};
    CHECK(!audition_audio_encode(nullptr, 1, &dummy_mel, dummy_out, 64));

    // 2. Real loaded MiniCPM-o 5.5 VPM: valid encode succeeds with finite output,
    //    abnormal inputs fail closed cleanly without aborting.
    const auto vpm_o55_path = tmp.dir / "vpm_o55.gguf";
    CHECK(write_synthetic_vpm_o55(vpm_o55_path));
    vision_context_params vparams{};
    vparams.use_gpu = false;
    vparams.verbosity = GGML_LOG_LEVEL_WARN;
    std::unique_ptr<vision_ctx, decltype(&vision_free)> vctx(
        vision_init(vpm_o55_path.string().c_str(), vparams), vision_free);
    CHECK(vctx != nullptr);
    if (vctx) {
        CHECK(vision_n_mmproj_embd(vctx.get()) == 32);
        CHECK(vision_n_output_tokens(vctx.get()) == 16);

        // Positive sanity: near-uniform valid RGB frame encodes with finite embeddings.
        vision_image_u8 valid_img{32, 32, std::vector<uint8_t>(3 * 32 * 32, 128)};
        vision_image_f32_batch prep;
        CHECK(vision_image_preprocess(vctx.get(), &valid_img, &prep));
        CHECK(prep.entries.size() == 1);
        std::vector<float> out(static_cast<size_t>(vision_n_mmproj_embd(vctx.get())) *
                               static_cast<size_t>(vision_n_output_tokens_for_image(vctx.get(), prep.entries[0].get())),
                               0.0f);
        CHECK(vision_image_encode(vctx.get(), 1, prep.entries[0].get(), out.data()));
        bool all_finite = true;
        for (float v : out) {
            if (!std::isfinite(v)) {
                all_finite = false;
                break;
            }
        }
        CHECK(all_finite);

        // Negative abnormal inputs: zero/negative/unaligned/truncated/null-output -> fail closed!
        CHECK(!vision_image_preprocess(vctx.get(), nullptr, &prep));
        CHECK(!vision_image_preprocess(vctx.get(), &bad_u8, &prep));
        vision_image_u8 trunc_u8{32, 32, std::vector<uint8_t>(10, 0)};
        CHECK(!vision_image_preprocess(vctx.get(), &trunc_u8, &prep));

        vision_image_f32 unaligned{33, 32, std::vector<float>(3 * 33 * 32, 0.0f), true};
        CHECK(!vision_image_encode(vctx.get(), 1, &unaligned, out.data()));
        vision_image_f32 zero_img{0, 32, {}, true};
        CHECK(!vision_image_encode(vctx.get(), 1, &zero_img, out.data()));
        vision_image_f32 short_buf{32, 32, std::vector<float>(16, 0.0f), true};
        CHECK(!vision_image_encode(vctx.get(), 1, &short_buf, out.data()));
        CHECK(!vision_image_encode(vctx.get(), 1, prep.entries[0].get(), nullptr));
        CHECK(!vision_image_batch_encode(vctx.get(), 1, nullptr, out.data()));
        CHECK(!vision_image_batch_encode(vctx.get(), 1, &prep, nullptr));

        // Zero-sized image query fails closed with -1 (no division/abort).
        CHECK(vision_n_output_tokens_for_image(vctx.get(), &zero_img) < 0);
    }

    // Writes a tiny valid MiniCPM-o Whisper audition GGUF for fail-closed audio tests.
    auto write_synthetic_audition_gguf = [](const std::filesystem::path & path) -> bool {
        constexpr int n_mels  = 80;
        constexpr int n_fft   = 201;
        constexpr int n_state = 32;
        constexpr int n_head  = 2;
        constexpr int n_layer = 1;
        constexpr int n_ctx   = 40;
        constexpr int n_proj  = 16;

        const gguf_context_ptr gguf(gguf_init_empty());
        const ggml_context_ptr weights(ggml_init({16 * 1024 * 1024, nullptr, false}));
        if (!gguf || !weights) {
            return false;
        }
        gguf_set_val_str(gguf.get(), "general.model_type", "MiniCPM-o");
        gguf_set_val_u32(gguf.get(), "d_model", n_state);
        gguf_set_val_u32(gguf.get(), "encoder_attention_heads", n_head);
        gguf_set_val_u32(gguf.get(), "encoder_layers", n_layer);
        gguf_set_val_u32(gguf.get(), "n_mel", n_mels);
        gguf_set_val_u32(gguf.get(), "n_fft", n_fft);
        gguf_set_val_u32(gguf.get(), "max_source_positions", n_ctx);
        gguf_set_val_u32(gguf.get(), "audio_pool_step", 2);
        std::vector<float> filters(static_cast<size_t>(n_mels * n_fft), 0.01f);
        gguf_set_arr_data(gguf.get(), "filters", GGUF_TYPE_FLOAT32, filters.data(), filters.size());

        auto add = [&](const char * name, ggml_tensor * t, float fill = 0.02f) {
            ggml_set_name(t, name);
            std::vector<float> vals(ggml_nelements(t), fill);
            if (t->type == GGML_TYPE_F16) {
                ggml_fp32_to_fp16_row(vals.data(), static_cast<ggml_fp16_t *>(t->data), vals.size());
            } else {
                std::memcpy(t->data, vals.data(), ggml_nbytes(t));
            }
            gguf_add_tensor(gguf.get(), t);
        };

        add("encoder.positional_embedding", ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_state, n_ctx));
        add("encoder.conv1.weight", ggml_new_tensor_3d(weights.get(), GGML_TYPE_F16, 3, n_mels, n_state));
        add("encoder.conv1.bias",   ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 1, n_state), 0.0f);
        add("encoder.conv2.weight", ggml_new_tensor_3d(weights.get(), GGML_TYPE_F16, 3, n_state, n_state));
        add("encoder.conv2.bias",   ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 1, n_state), 0.0f);
        add("encoder.ln_post.weight", ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_state), 1.0f);
        add("encoder.ln_post.bias",   ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_state), 0.0f);

        add("encoder.blocks.0.attn_ln.weight",    ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_state), 1.0f);
        add("encoder.blocks.0.attn_ln.bias",      ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_state), 0.0f);
        add("encoder.blocks.0.attn.query.weight", ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, n_state, n_state));
        add("encoder.blocks.0.attn.query.bias",   ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_state), 0.0f);
        add("encoder.blocks.0.attn.key.weight",   ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, n_state, n_state));
        add("encoder.blocks.0.attn.value.weight", ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, n_state, n_state));
        add("encoder.blocks.0.attn.value.bias",   ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_state), 0.0f);
        add("encoder.blocks.0.attn.out.weight",   ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, n_state, n_state));
        add("encoder.blocks.0.attn.out.bias",     ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_state), 0.0f);
        add("encoder.blocks.0.mlp_ln.weight",     ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_state), 1.0f);
        add("encoder.blocks.0.mlp_ln.bias",       ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_state), 0.0f);
        add("encoder.blocks.0.mlp.0.weight",      ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, n_state, 4 * n_state));
        add("encoder.blocks.0.mlp.0.bias",        ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 4 * n_state), 0.0f);
        add("encoder.blocks.0.mlp.2.weight",      ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, 4 * n_state, n_state));
        add("encoder.blocks.0.mlp.2.bias",        ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_state), 0.0f);

        add("audio_projector.linear1.weight", ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, n_state, n_state));
        add("audio_projector.linear1.bias",   ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_state), 0.0f);
        add("audio_projector.linear2.weight", ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, n_state, n_proj));
        add("audio_projector.linear2.bias",   ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_proj), 0.0f);
        return gguf_write_to_file(gguf.get(), path.string().c_str(), false);
    };

    // 3. Non-finite pixel inputs (NaN / +Inf / -Inf) & interleaved / null-img fail closed
    //    before staging/upload without overwriting caller output.
    if (vctx) {
        std::vector<float> sentinel(static_cast<size_t>(vision_n_mmproj_embd(vctx.get())) * 16, -777.0f);
        vision_image_f32 nan_img{32, 32, std::vector<float>(3 * 32 * 32, 0.25f), true};
        nan_img.buf[17] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!vision_image_encode(vctx.get(), 1, &nan_img, sentinel.data()));
        CHECK(sentinel[0] == -777.0f);

        vision_image_f32 inf_img{32, 32, std::vector<float>(3 * 32 * 32, 0.25f), false};
        inf_img.buf[3 * 12 + 1] = std::numeric_limits<float>::infinity();
        CHECK(!vision_image_encode(vctx.get(), 1, &inf_img, sentinel.data()));
        CHECK(sentinel[0] == -777.0f);

        CHECK(!vision_image_encode(vctx.get(), 1, nullptr, sentinel.data()));

        // Interleaved valid near-uniform RGB encodes cleanly with finite outputs.
        vision_image_f32 valid_interleaved{32, 32, std::vector<float>(3 * 32 * 32, 0.125f), false};
        CHECK(vision_image_encode(vctx.get(), 1, &valid_interleaved, sentinel.data()));
        bool interleaved_finite = true;
        for (float v : sentinel) {
            if (!std::isfinite(v)) {
                interleaved_finite = false;
                break;
            }
        }
        CHECK(interleaved_finite);

        // Batch containing null entry fails closed.
        vision_image_f32_batch bad_batch;
        bad_batch.entries.push_back(nullptr);
        CHECK(!vision_image_batch_encode(vctx.get(), 1, &bad_batch, sentinel.data()));

        // Regression A1 (4x odd-patch): 12x12 -> 3x3 patches (divisible by patch=4, NOT by scale_factor=2).
        // Must fail closed without hitting GGML_ASSERT or touching sentinel output.
        std::fill(sentinel.begin(), sentinel.end(), -777.0f);
        vision_image_f32 odd_patch_4x{12, 12, std::vector<float>(3 * 12 * 12, 0.2f), true};
        CHECK(vision_n_output_tokens_for_image(vctx.get(), &odd_patch_4x) < 0);
        CHECK(!vision_image_encode(vctx.get(), 1, &odd_patch_4x, sentinel.data()));
        CHECK(std::all_of(sentinel.begin(), sentinel.end(), [](float v) { return v == -777.0f; }));

        // Regression A3 (merger multi-image transactionality): entries[0] valid, entries[1] has NaN.
        // Batch must fail BEFORE encoding entries[0], leaving every output slot untouched.
        const size_t stride = static_cast<size_t>(vision_n_mmproj_embd(vctx.get())) * 16;
        std::vector<float> batch_sentinel(2 * stride, -777.0f);
        vision_image_f32_batch mixed_batch;
        mixed_batch.entries.emplace_back(new vision_image_f32{32, 32, std::vector<float>(3 * 32 * 32, 0.15f), true});
        auto * bad_second = new vision_image_f32{32, 32, std::vector<float>(3 * 32 * 32, 0.15f), true};
        bad_second->buf[5] = std::numeric_limits<float>::quiet_NaN();
        mixed_batch.entries.emplace_back(bad_second);
        CHECK(!vision_image_batch_encode(vctx.get(), 1, &mixed_batch, batch_sentinel.data()));
        CHECK(std::all_of(batch_sentinel.begin(), batch_sentinel.end(), [](float v) { return v == -777.0f; }));
    }

    // 3b. 16x MiniCPM-o 5.5 VPM (scale_factor=4): valid 32x32 (8x8 patches) succeeds,
    //     non-divisible 8x8 (2x2 patches, divisible by patch=4 and 2 but NOT by 4) fails closed!
    const auto vpm_o55_16x_path = tmp.dir / "vpm_o55_16x.gguf";
    CHECK(write_synthetic_vpm_o55(vpm_o55_16x_path, /*scale_factor=*/4));
    std::unique_ptr<vision_ctx, decltype(&vision_free)> vctx16(
        vision_init(vpm_o55_16x_path.string().c_str(), vparams), vision_free);
    CHECK(vctx16 != nullptr);
    if (vctx16) {
        CHECK(vision_n_mmproj_embd(vctx16.get()) == 32);
        CHECK(vision_n_output_tokens(vctx16.get()) == 4);
        std::vector<float> out16(static_cast<size_t>(vision_n_mmproj_embd(vctx16.get())) * 4, -888.0f);
        vision_image_f32 non_div_16x{8, 8, std::vector<float>(3 * 8 * 8, 0.2f), true};
        CHECK(vision_n_output_tokens_for_image(vctx16.get(), &non_div_16x) < 0);
        CHECK(!vision_image_encode(vctx16.get(), 1, &non_div_16x, out16.data()));
        CHECK(std::all_of(out16.begin(), out16.end(), [](float v) { return v == -888.0f; }));

        vision_image_f32 valid_16x{32, 32, std::vector<float>(3 * 32 * 32, 0.2f), true};
        CHECK(vision_image_encode(vctx16.get(), 1, &valid_16x, out16.data()));
        CHECK(std::all_of(out16.begin(), out16.end(), [](float v) { return std::isfinite(v); }));
    }

    // 4. Legacy MiniCPM_o VPM with unknown minicpmv_version=999 loads via fallback query_num=64
    //    and fails closed on out-of-range legacy grids without aborting.
    const auto vpm_bad_ver_path = tmp.dir / "vpm_bad_version.gguf";
    CHECK(write_legacy_vpm_unknown_version(vpm_bad_ver_path));
    std::unique_ptr<vision_ctx, decltype(&vision_free)> bad_vctx(
        vision_init(vpm_bad_ver_path.string().c_str(), vparams), vision_free);
    CHECK(bad_vctx != nullptr);
    if (bad_vctx) {
        CHECK(vision_n_mmproj_embd(bad_vctx.get()) == 128);
        CHECK(vision_n_output_tokens(bad_vctx.get()) == 64);
        vision_image_f32 huge_grid{14 * 1025, 14, {}, true};
        std::vector<float> out(128 * 64, 0.0f);
        CHECK(!vision_image_encode(bad_vctx.get(), 1, &huge_grid, out.data()));
        vision_image_f32 odd_img{15, 28, std::vector<float>(3 * 15 * 28, 0.0f), true};
        CHECK(!vision_image_encode(bad_vctx.get(), 1, &odd_img, out.data()));
    }

    // 5. Real loaded Audition Whisper encoder: valid mel succeeds with finite outputs;
    //    null args, zero/oversized chunks, truncated mel, NaN/Inf mel, and short output capacity
    //    all fail closed with false (zero GGML_ABORT, zero uncaught exception).
    const auto aud_path = tmp.dir / "audition_minicpmo.gguf";
    CHECK(write_synthetic_audition_gguf(aud_path));
    audition_context_params aparams{};
    aparams.use_gpu = false;
    aparams.verbosity = GGML_LOG_LEVEL_WARN;
    std::unique_ptr<audition_ctx, decltype(&audition_free)> actx(
        audition_init(aud_path.string().c_str(), aparams), audition_free);
    CHECK(actx != nullptr);
    if (actx) {
        const int a_embd = audition_n_mmproj_embd(actx.get());
        CHECK(a_embd == 16);
        audition_audio_f32 valid_mel{20, 80, std::vector<float>(20 * 80, 0.1f)};
        const int a_toks = audition_n_output_tokens(actx.get(), &valid_mel);
        CHECK(a_toks > 0);
        std::vector<float> a_out(static_cast<size_t>(a_toks * a_embd), -555.0f);
        CHECK(audition_audio_encode(actx.get(), 1, &valid_mel, a_out.data(), a_out.size()));
        bool audio_finite = true;
        for (float v : a_out) {
            if (!std::isfinite(v)) {
                audio_finite = false;
                break;
            }
        }
        CHECK(audio_finite);

        // Negative cases: null audio, null batch, zero frames, oversized (> max_ctx with ample
        // destination buffer), mel bin mismatch (B1), is_audio=false with invalid ny (B3),
        // short output capacity, truncated mel buffer, NaN/Inf mel -> all fail closed!
        CHECK(!audition_audio_encode(actx.get(), 1, nullptr, a_out.data(), a_out.size()));
        CHECK(!audition_audio_batch_encode(actx.get(), 1, nullptr, a_out.data(), a_out.size()));
        audition_audio_f32 zero_mel{0, 80, {}};
        CHECK(!audition_audio_encode(actx.get(), 1, &zero_mel, a_out.data(), a_out.size()));

        // Oversized chunk (nx=200 -> 100 conv tokens > n_ctx=40) with FULL output capacity so
        // this genuinely exercises chunk_tokens > max_tokens rather than capacity rejection.
        audition_audio_f32 oversized_mel{200, 80, std::vector<float>(200 * 80, 0.1f)};
        const int oversized_toks = audition_n_output_tokens(actx.get(), &oversized_mel);
        CHECK(oversized_toks > 0);
        std::vector<float> oversized_out(static_cast<size_t>(oversized_toks * a_embd), -555.0f);
        CHECK(!audition_audio_encode(actx.get(), 1, &oversized_mel, oversized_out.data(), oversized_out.size()));
        CHECK(std::all_of(oversized_out.begin(), oversized_out.end(), [](float v) { return v == -555.0f; }));

        // Regression B1: mel bin mismatch (ny=16 != expected 80) must fail closed, never SIGABRT.
        std::fill(a_out.begin(), a_out.end(), -555.0f);
        audition_audio_f32 wrong_mels{20, 16, std::vector<float>(20 * 16, 0.1f)};
        CHECK(!audition_audio_encode(actx.get(), 1, &wrong_mels, a_out.data(), a_out.size()));
        CHECK(std::all_of(a_out.begin(), a_out.end(), [](float v) { return v == -555.0f; }));

        // Regression B3: is_audio=false with ny=-1 must fail closed, never bypass ny check to SIGABRT.
        audition_audio_f32_batch bad_non_audio_batch;
        bad_non_audio_batch.is_audio = false;
        bad_non_audio_batch.entries.emplace_back(new audition_audio_f32{20, -1, {}});
        CHECK(!audition_audio_batch_encode(actx.get(), 1, &bad_non_audio_batch, a_out.data(), a_out.size()));
        CHECK(std::all_of(a_out.begin(), a_out.end(), [](float v) { return v == -555.0f; }));

        CHECK(!audition_audio_encode(actx.get(), 1, &valid_mel, a_out.data(), 1));
        audition_audio_f32 short_mel{20, 80, std::vector<float>(10, 0.1f)};
        CHECK(!audition_audio_encode(actx.get(), 1, &short_mel, a_out.data(), a_out.size()));
        audition_audio_f32 nan_mel = valid_mel;
        nan_mel.buf[42] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!audition_audio_encode(actx.get(), 1, &nan_mel, a_out.data(), a_out.size()));
        audition_audio_f32 inf_mel = valid_mel;
        inf_mel.buf[7] = -std::numeric_limits<float>::infinity();
        CHECK(!audition_audio_encode(actx.get(), 1, &inf_mel, a_out.data(), a_out.size()));
    }
}

// ----------------------------------------------------------------------------
// Suite 4: MiniCpmOHandleRegistry + shared_mutex + stop_signal_mtx stress test
// ----------------------------------------------------------------------------
struct FakeOmniCtx {
    std::atomic<uint64_t> audio_generation{1};
    std::atomic<bool>     stop_event{false};
    std::atomic<bool>     freed{false};
    std::atomic<int>      active_readers{0};
    std::atomic<int>      active_writers{0};
    std::atomic<int>      race_violations{0};
    uint64_t              canary = 0xCAFEBABE12345678ULL;

    void check_alive_reader() {
        if (canary != 0xCAFEBABE12345678ULL || freed.load(std::memory_order_acquire)) {
            race_violations.fetch_add(1, std::memory_order_relaxed);
        }
        active_readers.fetch_add(1, std::memory_order_acq_rel);
        if (active_writers.load(std::memory_order_acquire) != 0) {
            race_violations.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void exit_reader() {
        active_readers.fetch_sub(1, std::memory_order_acq_rel);
    }

    void check_alive_writer() {
        if (canary != 0xCAFEBABE12345678ULL || freed.load(std::memory_order_acquire)) {
            race_violations.fetch_add(1, std::memory_order_relaxed);
        }
        const int w = active_writers.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (w != 1 || active_readers.load(std::memory_order_acquire) != 0) {
            race_violations.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void exit_writer() {
        active_writers.fetch_sub(1, std::memory_order_acq_rel);
    }
};

struct TestMiniCpmOHandle {
    std::mutex            mtx;
    std::shared_mutex     ctx_rw_mtx;
    std::mutex            stop_signal_mtx;
    FakeOmniCtx *         ctx = nullptr;
    FakeOmniCtx *         stop_ctx = nullptr;
    std::atomic<bool>     stop_requested{false};
};

void test_handle_registry_duplex_concurrency_and_uaf_safety() {
    mobiinfer::MiniCpmOHandleRegistry<TestMiniCpmOHandle> registry;
    CHECK(registry.acquire(0) == nullptr);
    CHECK(registry.acquire(12345) == nullptr);
    CHECK(registry.retire(0) == nullptr);
    CHECK(registry.retire(12345) == nullptr);

    std::atomic<int> total_created{0};
    std::atomic<int> total_freed{0};
    std::atomic<int> total_violations{0};

    constexpr int kCycles = 120;
    for (int cycle = 0; cycle < kCycles; ++cycle) {
        auto h = std::make_shared<TestMiniCpmOHandle>();
        auto * raw_ctx = new FakeOmniCtx();
        total_created.fetch_add(1, std::memory_order_relaxed);
        h->ctx = raw_ctx;
        h->stop_ctx = raw_ctx;
        const int64_t id = registry.publish(std::move(h));
        CHECK(id != 0 && registry.size() == 1);

        std::atomic<bool> go{false};
        std::vector<std::thread> workers;

        // 4 concurrent bargeIn + pushUnit + pollResult readers (shared_lock on ctx_rw_mtx)
        for (int r = 0; r < 4; ++r) {
            workers.emplace_back([&, id]() {
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                for (int i = 0; i < 40; ++i) {
                    auto pinned = registry.acquire(id);
                    if (!pinned) {
                        break;
                    }
                    std::shared_lock<std::shared_mutex> rlock(pinned->ctx_rw_mtx);
                    if (pinned->ctx != nullptr && !pinned->stop_requested.load(std::memory_order_acquire)) {
                        pinned->ctx->check_alive_reader();
                        pinned->ctx->audio_generation.fetch_add(1, std::memory_order_acq_rel);
                        pinned->ctx->exit_reader();
                    }
                }
            });
        }

        // 2 concurrent leaf requestStop callers (stop_signal_mtx only)
        for (int s = 0; s < 2; ++s) {
            workers.emplace_back([&, id]() {
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                for (int i = 0; i < 20; ++i) {
                    auto pinned = registry.acquire(id);
                    if (!pinned) {
                        break;
                    }
                    std::lock_guard<std::mutex> slk(pinned->stop_signal_mtx);
                    if (pinned->stop_ctx != nullptr) {
                        pinned->stop_ctx->stop_event.store(true, std::memory_order_release);
                    }
                }
            });
        }

        // 1 concurrent duplexEnd writer (stop_signal_mtx -> mtx -> unique_lock ctx_rw_mtx)
        workers.emplace_back([&, id]() {
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int i = 0; i < 6; ++i) {
                auto pinned = registry.acquire(id);
                if (!pinned) {
                    break;
                }
                {
                    std::lock_guard<std::mutex> slk(pinned->stop_signal_mtx);
                    if (pinned->stop_ctx != nullptr) {
                        pinned->stop_ctx->stop_event.store(true, std::memory_order_release);
                    }
                }
                std::lock_guard<std::mutex> lk(pinned->mtx);
                std::unique_lock<std::shared_mutex> wlock(pinned->ctx_rw_mtx);
                if (pinned->ctx != nullptr) {
                    pinned->ctx->check_alive_writer();
                    pinned->ctx->stop_event.store(false, std::memory_order_release);
                    pinned->ctx->exit_writer();
                }
            }
        });

        // 2 racing nativeFree callers (only one may retire & free!)
        for (int f = 0; f < 2; ++f) {
            workers.emplace_back([&, id]() {
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                std::this_thread::yield();
                auto retired = registry.retire(id);
                if (!retired) {
                    return;
                }
                retired->stop_requested.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> slk(retired->stop_signal_mtx);
                    if (retired->stop_ctx != nullptr) {
                        retired->stop_ctx->stop_event.store(true, std::memory_order_release);
                    }
                }
                FakeOmniCtx * to_free = nullptr;
                {
                    std::lock_guard<std::mutex> lk(retired->mtx);
                    std::unique_lock<std::shared_mutex> wlock(retired->ctx_rw_mtx);
                    {
                        std::lock_guard<std::mutex> slk(retired->stop_signal_mtx);
                        retired->stop_ctx = nullptr;
                    }
                    if (retired->ctx != nullptr) {
                        retired->ctx->check_alive_writer();
                        retired->ctx->exit_writer();
                        to_free = retired->ctx;
                        retired->ctx = nullptr;
                    }
                }
                if (to_free != nullptr) {
                    total_violations.fetch_add(to_free->race_violations.load(std::memory_order_acquire),
                                               std::memory_order_relaxed);
                    to_free->freed.store(true, std::memory_order_release);
                    to_free->canary = 0xDEADBEEFDEADBEEFULL;
                    delete to_free;
                    total_freed.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }

        go.store(true, std::memory_order_release);
        for (auto & t : workers) {
            t.join();
        }
        CHECK(registry.size() == 0);
        CHECK(registry.acquire(id) == nullptr);
    }

    CHECK(total_created.load() == kCycles);
    CHECK(total_freed.load() == kCycles);
    CHECK(total_violations.load() == 0);
}

} // namespace

int main() {
    test_omni_memory_policy_ssot_and_hyperos();
    test_explicit_prompt_cache_plumbing_no_env_mutation();
    test_vision_and_audition_fail_closed_no_abort();
    test_handle_registry_duplex_concurrency_and_uaf_safety();

    std::cout << "test-minicpmo-duplex-safety: passed=" << g_pass.load()
              << " failed=" << g_fail.load() << "\n";
    return g_fail.load() == 0 ? 0 : 1;
}
