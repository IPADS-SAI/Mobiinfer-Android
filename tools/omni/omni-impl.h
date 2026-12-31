#pragma once

#include "ram_tier.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// Single source of truth for MiniCPM-o Omni memory headroom and HyperOS DMA-BUF
// gating. Must match EngineCapabilityArbitrator.OMNI_* constants in Kotlin 1-to-1.
inline constexpr int     kOmniMemoryPolicyVersion           = 1;
inline constexpr int32_t kOmniAudioBorrowHeadroomMib        = 1450;
inline constexpr int32_t kOmniVideoBorrowHeadroomMib        = 2600;
inline constexpr int32_t kOmniDsparkHeadroomMib             = 320;
inline constexpr int32_t kOmniHyperOsDmaBufHardCapMib       = 1536;
inline constexpr int32_t kOmniHyperOsBorrowCushionMib       = 512;
inline constexpr int32_t kOmniHyperOsVoiceMinAvailMib       = 2048;
inline constexpr int32_t kOmniStandaloneDsparkMinAvailMib   = 5200;
inline constexpr int32_t kOmniDuplexHighHeadroomMinAvailMib = 7000;
inline constexpr int32_t kOmniVideoSoftShrinkMib            = 1500;
inline constexpr int32_t kOmniVideoSoftGrowHighMib          = 1850;
inline constexpr int32_t kOmniVideoEmergencyFloorMib        = 800;

inline bool omni_ram_tier_admits_native_init(int64_t physical_ram_bytes) {
    if (physical_ram_bytes <= 0) {
        return true;
    }
    return mobiinfer::ram_tier_from_bytes(static_cast<uint64_t>(physical_ram_bytes)) !=
           mobiinfer::RamTier::RAM_LE_6G;
}

inline bool omni_requires_low_ram_video_ceiling(int64_t physical_ram_bytes) {
    // ci-allow-ram-threshold: DMA64 video admission uses a measured 14 GiB safety cutoff, independent of decimal RAM tiers.
    return physical_ram_bytes < 14LL * 1024 * 1024 * 1024;
}

inline bool omni_requires_constrained_video_ceiling(
        int64_t physical_ram_bytes, bool hyperos_dmabuf_capped = false) {
    return hyperos_dmabuf_capped || omni_requires_low_ram_video_ceiling(physical_ram_bytes);
}

inline int32_t omni_borrow_base_headroom_mib(bool is_video, bool hyperos_dmabuf_capped = false) {
    const int32_t base = is_video ? kOmniVideoBorrowHeadroomMib : kOmniAudioBorrowHeadroomMib;
    if (!hyperos_dmabuf_capped) {
        return base;
    }
    return is_video ? (kOmniVideoBorrowHeadroomMib + kOmniHyperOsBorrowCushionMib)
                    : std::max(base, kOmniHyperOsVoiceMinAvailMib);
}

inline int32_t omni_borrow_total_headroom_mib(
        bool is_video, bool has_draft, bool hyperos_dmabuf_capped = false) {
    const int32_t draft_mib = (has_draft && !hyperos_dmabuf_capped) ? kOmniDsparkHeadroomMib : 0;
    return omni_borrow_base_headroom_mib(is_video, hyperos_dmabuf_capped) + draft_mib;
}

inline bool omni_allow_dspark_draft(
        bool has_draft, bool has_borrowed, bool is_video, int64_t avail_mb,
        int64_t physical_ram_bytes, bool hyperos_dmabuf_capped = false) {
    if (!has_draft || hyperos_dmabuf_capped) {
        return false;
    }
    if (physical_ram_bytes > 0) {
        const auto tier = mobiinfer::ram_tier_from_bytes(static_cast<uint64_t>(physical_ram_bytes));
        if (tier == mobiinfer::RamTier::RAM_LE_6G || tier == mobiinfer::RamTier::RAM_8G) {
            return false;
        }
    }
    if (has_borrowed) {
        return (!is_video && avail_mb < 0) ||
               avail_mb >= omni_borrow_total_headroom_mib(is_video, /*has_draft=*/true, /*hyperos_dmabuf_capped=*/false);
    }
    return avail_mb < 0 || avail_mb >= kOmniStandaloneDsparkMinAvailMib;
}

inline bool omni_allow_duplex_pf_delta_retain(
        bool is_duplex, int prefill_banks, int64_t avail_mb,
        int64_t physical_ram_bytes, bool hyperos_dmabuf_capped = false) {
    if (!is_duplex || prefill_banks < 2 || hyperos_dmabuf_capped ||
        avail_mb < kOmniDuplexHighHeadroomMinAvailMib) {
        return false;
    }
    if (physical_ram_bytes > 0) {
        const auto tier = mobiinfer::ram_tier_from_bytes(static_cast<uint64_t>(physical_ram_bytes));
        if (tier < mobiinfer::RamTier::RAM_16G) {
            return false;
        }
    }
    return true;
}

inline bool omni_can_share_vision_htp(bool has_headroom, bool has_moe_telemetry, int window) {
    return has_headroom && has_moe_telemetry && window > 0 && window < 56;
}

inline bool omni_hq4_class_dense(int64_t dense_bytes) {
    // The HQ3 resident payload is below 2 GiB. Treat an unknown size conservatively.
    return dense_bytes <= 0 || dense_bytes >= 2048LL * 1024 * 1024;
}

inline int64_t omni_paged_moe_reserve_mib(
        int64_t dense_bytes, int64_t vision_bytes, int n_ctx, bool is_video) {
    constexpr int64_t mib = 1024 * 1024;
    const auto round_up_mib = [](int64_t bytes) {
        return bytes / mib + (bytes % mib != 0);
    };
    const int64_t dense_mib = dense_bytes > 0 ? round_up_mib(dense_bytes) : 2400;
    int64_t reserve_mib = std::max<int64_t>(4500, dense_mib + 2100);
    if (is_video) {
        if (vision_bytes <= 0) {
            reserve_mib = std::max<int64_t>(6700, dense_mib + 4300);
        } else {
            const int64_t measured_video = dense_mib + 3400 + round_up_mib(vision_bytes);
            reserve_mib = omni_hq4_class_dense(dense_bytes)
                ? std::max<int64_t>(6700, measured_video) : measured_video;
        }
    }
    return reserve_mib + std::max<int64_t>(0, n_ctx - 8192LL) / 8;
}

struct OmniPagedMoeProfile {
    int window;
    int chunk_slots;
    int backings;
    int max_maps;
    int draft_max;
    int budget_mib;
};

// Budget the whole paged window across layers, including the eight lookahead
// slots. The pager enforces this budget with the allocated chunk sizes.
inline OmniPagedMoeProfile omni_paged_moe_profile(
        int64_t available_mib, int64_t reserve_mib, int64_t draft_mib, int64_t expert_slot_mib,
        int64_t physical_ram_bytes = 0, bool is_video = false, int64_t dense_bytes = 0,
        bool hyperos_dmabuf_capped = false) {
    if (!omni_ram_tier_admits_native_init(physical_ram_bytes)) {
        return {};
    }
    if (available_mib <= reserve_mib) {
        return {};
    }
    const int64_t budget = available_mib - reserve_mib;
    if (expert_slot_mib <= 0 || budget < 24 * expert_slot_mib) {
        return {};
    }
    if (is_video && omni_requires_constrained_video_ceiling(physical_ram_bytes, hyperos_dmabuf_capped)) {
        return {16, 8, 3, 112, 0,
                static_cast<int>(std::min<int64_t>(budget, INT32_MAX))};
    }

    const auto tier = physical_ram_bytes > 0
        ? mobiinfer::ram_tier_from_bytes(static_cast<uint64_t>(physical_ram_bytes))
        : mobiinfer::RamTier::UNKNOWN;
    const bool draft_tier_allowed = tier != mobiinfer::RamTier::RAM_8G &&
                                    tier != mobiinfer::RamTier::RAM_LE_6G;
    const bool allow_draft = !hyperos_dmabuf_capped && draft_tier_allowed &&
                             draft_mib > 0 && budget - draft_mib >= 40 * expert_slot_mib;
    const int64_t expert_budget = budget - (allow_draft ? draft_mib : 0);
    const bool cap_hq4_video = is_video && omni_hq4_class_dense(dense_bytes) &&
        tier == mobiinfer::RamTier::RAM_16G;
    const bool cap_hyperos_voice = hyperos_dmabuf_capped && !is_video;
    const int64_t slots = std::min(expert_budget / expert_slot_mib,
                                  (cap_hq4_video || cap_hyperos_voice) ? int64_t{40} : INT64_MAX);
    const int mib = static_cast<int>(std::min<int64_t>(expert_budget, INT32_MAX));
    if (slots >= 168) {
        return {160, 24, 7, 192, allow_draft ? 4 : 0, mib};
    }
    if (slots >= 128) {
        return {120, 16, 8, 192, allow_draft ? 4 : 0, mib};
    }
    if (slots >= 88) {
        return {80, 22, 4, 192, allow_draft ? 4 : 0, mib};
    }
    if (slots >= 64) {
        return {56, 16, 4, 160, allow_draft ? 4 : 0, mib};
    }
    if (slots >= 56) {
        return {48, 8, 7, 160, allow_draft ? 4 : 0, mib};
    }
    if (slots >= 40) {
        return {32, 8, 5, 144, allow_draft ? 2 : 0, mib};
    }
    return {16, 8, 3, 112, 0, mib};
}

struct OmniFixedWindowMoeProfile {
    int window;
    int draft_max;
};

// Size fixed-window (!dma64) Hexagon LES from live MemAvailable, probed model
// memory (dense weights + sidecars + KV context scaling), draft size, packed
// expert slot width, and physical RAM. Low-RAM devices (< 14 GiB) and HyperOS
// DMA-BUF-capped devices always keep the conservative W=16, DSpark=OFF video
// ceiling, while 16 GiB+ unconstrained devices scale W and DSpark dynamically.
inline OmniFixedWindowMoeProfile omni_fixed_window_moe_profile(
        int64_t available_mib, int64_t reserve_mib, int64_t draft_mib, int64_t expert_slot_mib,
        int64_t physical_ram_bytes, bool is_video, bool hyperos_dmabuf_capped = false) {
    if (!omni_ram_tier_admits_native_init(physical_ram_bytes)) {
        return {0, 0};
    }
    constexpr int64_t kVideoMinAvailMib       = 5000;
    constexpr int64_t kAudioMinAvailMib       = 3200;
    constexpr int64_t kFullDraftSafetyCushion = 2048;
    const int64_t minimum_mib = is_video ? kVideoMinAvailMib : kAudioMinAvailMib;
    if ((is_video || available_mib >= 0) && available_mib < minimum_mib) {
        return {0, 0};
    }

    if (!is_video) {
        if (hyperos_dmabuf_capped) {
            return {32, 0};
        }
        const auto tier = physical_ram_bytes > 0
            ? mobiinfer::ram_tier_from_bytes(static_cast<uint64_t>(physical_ram_bytes))
            : mobiinfer::RamTier::UNKNOWN;
        const bool draft_tier_allowed = tier != mobiinfer::RamTier::RAM_8G &&
                                        tier != mobiinfer::RamTier::RAM_LE_6G;
        const int64_t budget_mib = available_mib > 0 ? available_mib - 4200 : 2200;
        const bool allow_draft = draft_tier_allowed && draft_mib > 0 &&
                                 budget_mib >= std::max<int64_t>(2100, draft_mib);
        return {48, allow_draft ? 2 : 0};
    }

    if (omni_requires_constrained_video_ceiling(physical_ram_bytes, hyperos_dmabuf_capped)) {
        return {16, 0};
    }

    if (expert_slot_mib <= 0 || available_mib <= reserve_mib) {
        return {16, 0};
    }
    const int64_t budget = available_mib - reserve_mib;
    // Fixed window allocates W cache slots + 8 lookahead prefetch slots per layer.
    const int64_t wide_window_mib   = 56 * expert_slot_mib;
    const int64_t medium_window_mib = 40 * expert_slot_mib;
    if (budget >= wide_window_mib) {
        int draft_k = 0;
        if (draft_mib > 0) {
            const int64_t post_draft_budget = budget - draft_mib;
            if (post_draft_budget >= wide_window_mib + kFullDraftSafetyCushion) {
                draft_k = 4;
            } else if (post_draft_budget >= wide_window_mib) {
                draft_k = 2;
            }
        }
        return {48, draft_k};
    }
    if (budget >= medium_window_mib) {
        return {32, 0};
    }
    return {16, 0};
}

struct OmniPrefillBatchProfile {
    int n_batch;
    int n_ubatch;
    int prefill_banks;
};

inline OmniPrefillBatchProfile omni_prefill_batch_profile(
        const OmniPagedMoeProfile & profile, bool shared_pf_dec_pool) {
    if (profile.window >= 32 && shared_pf_dec_pool) {
        return {profile.window >= 80 ? 1024 : 512, 512, 2};
    }
    return {512, 512, 1};
}

inline int omni_prefill_delta_maps(const OmniPagedMoeProfile & profile, int expert_slots, int banks) {
    // One shared delta pool on HTP0, with up to one chunk mapping per group
    // of expert slots in each bank. Budget for zero decode-cache reuse.
    return banks * ((expert_slots + profile.chunk_slots - 1) / profile.chunk_slots);
}

inline int omni_progressive_boot_window(int window, bool is_video) {
    if (is_video) {
        if (window >= 48) {
            return std::min(window, 56) + 8;
        }
        return (window > 16 ? std::min(window, 32) : window) + 8;
    }
    return (window > 16 ? std::min(window, 80) : window) + 8;
}

inline int omni_duplex_graph_cache_size(
        bool is_duplex, int64_t avail_mb, int64_t physical_ram_bytes,
        bool hyperos_dmabuf_capped = false) {
    if (is_duplex && !hyperos_dmabuf_capped && avail_mb >= kOmniDuplexHighHeadroomMinAvailMib &&
        (physical_ram_bytes <= 0 || !omni_requires_low_ram_video_ceiling(physical_ram_bytes))) {
        return 16;
    }
    return 8;
}

inline bool omni_should_pin_dspark_to_htp1(
        bool is_borrowed, std::size_t target_htp_count, bool has_htp1, uint64_t draft_bytes) {
    return !is_borrowed && target_htp_count >= 2 && has_htp1 &&
        draft_bytes > 0 && draft_bytes <= 768ULL * 1024 * 1024;
}

template <typename DeviceHandle, typename IsHtpFn>
inline std::vector<DeviceHandle> omni_resolve_dspark_draft_devices(
        bool is_borrowed,
        const std::vector<DeviceHandle> & target_devices,
        DeviceHandle htp0,
        DeviceHandle htp1,
        uint64_t draft_bytes,
        IsHtpFn is_htp) {
    std::vector<DeviceHandle> active;
    active.reserve(target_devices.size());
    for (DeviceHandle dev : target_devices) {
        if (dev == nullptr) {
            break;
        }
        active.push_back(dev);
    }
    if (!active.empty()) {
        if (!is_borrowed && active.size() >= 2) {
            std::size_t target_htp_count = 0;
            for (DeviceHandle dev : active) {
                if (is_htp(dev)) {
                    ++target_htp_count;
                }
            }
            if (omni_should_pin_dspark_to_htp1(is_borrowed, target_htp_count, htp1 != nullptr, draft_bytes)) {
                return {htp1, nullptr};
            }
        }
        active.push_back(nullptr);
        return active;
    }
    if (!target_devices.empty()) {
        return {nullptr};
    }
    if (htp0 != nullptr) {
        return {htp0, nullptr};
    }
    return {};
}

inline int omni_prefill_batch_rows(int configured, int context_rows) {
    return std::max(1, std::min(configured, context_rows));
}

inline int omni_duplex_draft_count(int configured, int reply_rows, int batch_rows,
        int ubatch_rows, int rollback_rows, int moe_rows, int kv_rows) {
    const int verify_rows = std::min({reply_rows, batch_rows, ubatch_rows, kv_rows});
    int drafts = std::min({configured, 4, verify_rows - 1});
    if (rollback_rows > 0) {
        drafts = std::min(drafts, rollback_rows);
    }
    if (moe_rows > 0) {
        drafts = std::min(drafts, moe_rows - 1);
    }
    return std::max(0, drafts);
}


#ifndef OMNI_LLM_POLICY_ONLY

#include "ggml.h"
#include "ggml-backend.h"
#include "vision.h"
#include "audition.h"
#include "omni.h"

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cinttypes>
#include <fstream>
#include <functional>
#include <optional>
#include <sstream>
#include <vector>
#include <set>

bool omni_is_end_token(omni_context * ctx, llama_token token);
bool duplex_do_decode(omni_context * ctx, common_params * params, const std::string & debug_dir,
                      int round_idx, bool generate_audio, uint64_t perf_turn_id, uint64_t audio_generation);

struct OmniSpeechAck {
    enum class Claim { pending, claimed, cancelled };
    std::chrono::steady_clock::time_point deadline;

    // Protected by speek_mtx. Claiming the marker does not extend its deadline.
    Claim claim = Claim::pending;
    std::optional<bool> result;
    bool tts_reset_done = false;
};
#include <string>
#include <memory>

struct OmniDuplexPendingFrame {
    OmniDuplexFrame frame;
    int64_t frame_id;
    uint64_t generation;
    std::chrono::high_resolution_clock::time_point t_push;
};

struct OmniDuplexInflightFrame {
    int64_t frame_id;
    uint64_t generation;
    int64_t user_seq;
    std::chrono::high_resolution_clock::time_point t_push;
    std::chrono::high_resolution_clock::time_point t_prefilled;
    bool prefill_failed;
};

struct DuplexSession {
    std::atomic<bool> running{false};
    std::string debug_dir;

    // pending: push_frame -> prefill_worker
    std::queue<OmniDuplexPendingFrame> pending_frames;
    std::mutex pending_mtx;
    std::condition_variable pending_cv;
    static constexpr size_t PENDING_MAX = 64;

    // decode_pending: prefill_worker -> decode_worker
    std::queue<OmniDuplexInflightFrame> decode_pending;
    std::mutex decode_mtx;
    std::condition_variable decode_cv;
    bool prefill_exited = false; // Protected by decode_mtx.

    // done: decode_worker -> wait_next_frame
    std::queue<OmniDuplexFrameResult> done_results;
    std::mutex done_mtx;
    std::condition_variable done_cv;

    std::atomic<int64_t> frame_id_counter{0};
    std::atomic<int>     in_flight{0};   // push 但还未出 done_results 的帧数

    std::thread prefill_worker;
    std::thread decode_worker;
};

#define KEY_FTYPE               "general.file_type"
#define KEY_NAME                "general.name"
#define KEY_DESCRIPTION         "general.description"
#define KEY_MODEL_TYPE          "general.model_type"
#define KEY_PROJ_TYPE           "clip.projector_type"
#define KEY_HAS_AUDIO_ENC       "clip.has_audio_encoder"
#define KEY_HAS_VISION_ENC      "clip.has_vision_encoder"
#define KEY_USE_GELU            "clip.use_gelu"
#define KEY_USE_SILU            "clip.use_silu"

#define KEY_N_EMBD              "clip.%s.embedding_length"
#define KEY_N_FF                "clip.%s.feed_forward_length"
#define KEY_N_BLOCK             "clip.%s.block_count"
#define KEY_PROJ_DIM            "clip.%s.projection_dim"
#define KEY_N_HEAD              "clip.%s.attention.head_count"
#define KEY_LAYER_NORM_EPS      "clip.%s.attention.layer_norm_epsilon"

// vision-specific
#define KEY_IMAGE_SIZE          "clip.vision.image_size"
#define KEY_PREPROC_IMAGE_SIZE  "clip.vision.preproc_image_size"
#define KEY_PATCH_SIZE          "clip.vision.patch_size"
#define KEY_IMAGE_MEAN          "clip.vision.image_mean"
#define KEY_IMAGE_STD           "clip.vision.image_std"
#define KEY_FEATURE_LAYER       "clip.vision.feature_layer"
#define KEY_PROJ_SCALE_FACTOR   "clip.vision.projector.scale_factor"
#define KEY_SPATIAL_MERGE_SIZE  "clip.vision.spatial_merge_size"

#define KEY_MM_PATCH_MERGE_TYPE   "clip.vision.mm_patch_merge_type"
#define KEY_IMAGE_GRID_PINPOINTS  "clip.vision.image_grid_pinpoints"
#define KEY_IMAGE_CROP_RESOLUTION "clip.vision.image_crop_resolution"
#define KEY_WIN_ATTN_PATTERN      "clip.vision.n_wa_pattern"
#define KEY_WIN_ATTN_LAYER_INDEXES "clip.vision.wa_layer_indexes"
#define KEY_ATTN_WINDOW_SIZE      "clip.vision.window_size"
#define KEY_MAX_SLICE_NUMS        "clip.vision.max_slice_nums"
#define KEY_MINICPMV_VERSION      "clip.minicpmv_version"
#define KEY_MINICPMV_QUERY_NUM    "clip.minicpmv_query_num"

// audio-specific
#define KEY_A_NUM_MEL_BINS      "clip.audio.num_mel_bins"
#define KEY_A_PROJ_STACK_FACTOR "clip.audio.projector.stack_factor"

#define TN_POS_EMBD        "%s.position_embd.weight"
#define TN_CLASS_EMBD      "v.class_embd"
#define TN_PATCH_EMBD      "v.patch_embd.weight"  // not rename tensor with ".0" postfix for backwrad compat
#define TN_PATCH_EMBD_1    "v.patch_embd.weight.1"
#define TN_PATCH_BIAS      "v.patch_embd.bias"
#define TN_ATTN_K          "%s.blk.%d.attn_k.%s"
#define TN_ATTN_Q          "%s.blk.%d.attn_q.%s"
#define TN_ATTN_V          "%s.blk.%d.attn_v.%s"
#define TN_ATTN_OUTPUT     "%s.blk.%d.attn_out.%s"
#define TN_ATTN_K_NORM     "%s.blk.%d.attn_k_norm.%s"
#define TN_ATTN_Q_NORM     "%s.blk.%d.attn_q_norm.%s"
#define TN_FFN_DOWN        "%s.blk.%d.ffn_down.%s"
#define TN_FFN_GATE        "%s.blk.%d.ffn_gate.%s"
#define TN_FFN_UP          "%s.blk.%d.ffn_up.%s"
#define TN_FFN_GATE        "%s.blk.%d.ffn_gate.%s"
#define TN_LN_1            "%s.blk.%d.ln1.%s" // layer norm
#define TN_LN_2            "%s.blk.%d.ln2.%s" // layer norm
#define TN_LS_1            "%s.blk.%d.ls1.%s" // layer scale
#define TN_LS_2            "%s.blk.%d.ls2.%s" // layer scale
#define TN_LN_PRE          "%s.pre_ln.%s"
#define TN_LN_POST         "%s.post_ln.%s"
#define TN_LLAVA_PROJ      "mm.%d.%s"
#define TN_MM_UP           "mm.up.%s"
#define TN_MM_DOWN         "mm.down.%s"
#define TN_MVLM_PROJ_MLP   "mm.model.mlp.%d.%s"
#define TN_MVLM_PROJ_BLOCK "mm.model.mb_block.%d.block.%d.%s"
#define TN_MVLM_PROJ_PEG   "mm.model.peg.%d.%s"
#define TN_IMAGE_NEWLINE   "model.image_newline"
#define TN_MM_INP_NORM     "mm.input_norm.weight"
#define TN_MM_INP_NORM_B   "mm.input_norm.bias"
#define TN_MM_INP_PROJ     "mm.input_projection.weight" // gemma3
#define TN_MM_SOFT_EMB_N   "mm.soft_emb_norm.weight"    // gemma3
#define TN_MM_PROJECTOR    "mm.model.fc.weight"         // idefics3
#define TN_MM_PATCH_MERGER "mm.patch_merger.weight"     // mistral small 3.1
#define TN_TOK_IMG_BREAK   "v.token_embd.img_break"     // pixtral
#define TN_TOK_GLM_BOI     "adapter.boi"                // glm-edge (these embeddings are not in text model)
#define TN_TOK_GLM_EOI     "adapter.eoi"                // glm-edge (these embeddings are not in text model)

// mimicpmv
#define TN_MINICPMV_POS_EMBD_K "resampler.pos_embed_k"
#define TN_MINICPMV_QUERY      "resampler.query"
#define TN_MINICPMV_PROJ       "resampler.proj.weight"
#define TN_MINICPMV_KV_PROJ    "resampler.kv.weight"
#define TN_MINICPMV_ATTN       "resampler.attn.%s.%s"
#define TN_MINICPMV_LN         "resampler.ln_%s.%s"

// MiniCPM-o 4.6 ViT merger (ported from MiniCPM-V 4.6 vision tower)
#define TN_VIT_MERGER_LN1      "v.vit_merger.ln1.%s"
#define TN_VIT_MERGER_ATTN_Q   "v.vit_merger.attn_q.%s"
#define TN_VIT_MERGER_ATTN_K   "v.vit_merger.attn_k.%s"
#define TN_VIT_MERGER_ATTN_V   "v.vit_merger.attn_v.%s"
#define TN_VIT_MERGER_ATTN_O   "v.vit_merger.attn_out.%s"
#define TN_VIT_MERGER_DS_LN    "v.vit_merger.ds_ln.%s"
#define TN_VIT_MERGER_DS_UP    "v.vit_merger.ds_ffn_up.%s"
#define TN_VIT_MERGER_DS_DOWN  "v.vit_merger.ds_ffn_down.%s"

#define TN_GLM_ADAPER_CONV      "adapter.conv.%s"
#define TN_GLM_ADAPTER_LINEAR   "adapter.linear.linear.%s"
#define TN_GLM_ADAPTER_NORM_1   "adapter.linear.norm1.%s"
#define TN_GLM_ADAPTER_D_H_2_4H "adapter.linear.dense_h_to_4h.%s"
#define TN_GLM_ADAPTER_GATE     "adapter.linear.gate.%s"
#define TN_GLM_ADAPTER_D_4H_2_H "adapter.linear.dense_4h_to_h.%s"

// align x to upper multiple of n
#define VISION_ALIGN(x, n) ((((x) + (n) - 1) / (n)) * (n))

enum omni_model_type {
    MiniCPM_o,
    MiniCPM_o_4_6,
    MiniCPM_o_5,
    OMNI_MODEL_TYPE_UNKNOWN,
};

static std::map<omni_model_type, std::string> OMNI_MODEL_TYPE_NAMES = {
    { MiniCPM_o,     "MiniCPM-o" },
    { MiniCPM_o_4_6, "MiniCPM-o-4_6" },
    { MiniCPM_o_5,   "MiniCPM-o-5" },
};

static omni_model_type omni_model_type_from_string(const std::string & str) {
    for (const auto & pair : OMNI_MODEL_TYPE_NAMES) {
        if (pair.second == str) {
            return pair.first;
        }
    }
    return OMNI_MODEL_TYPE_UNKNOWN;
}

//
// logging
//
static void omni_log_callback_default(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    fputs(text, stderr);
    fflush(stderr);
}

struct omni_logger_state {
    std::atomic<ggml_log_level> verbosity_thold;
    ggml_log_callback log_callback;
    void * log_callback_user_data;
};

#ifndef OMNI_LOGGER_STATE
#define OMNI_LOGGER_STATE g_omni_logger_state
#endif
extern struct omni_logger_state OMNI_LOGGER_STATE;

static void omni_log_internal_v(enum ggml_log_level level, const char * format, va_list args) {
    if (format == NULL) {
        return;
    }
    va_list args_copy;
    va_copy(args_copy, args);
    char buffer[128];
    int len = vsnprintf(buffer, 128, format, args);
    if (len < 128) {
        OMNI_LOGGER_STATE.log_callback(level, buffer, OMNI_LOGGER_STATE.log_callback_user_data);
    } else {
        char * buffer2 = (char *) calloc(len + 1, sizeof(char));
        vsnprintf(buffer2, len + 1, format, args_copy);
        buffer2[len] = 0;
        OMNI_LOGGER_STATE.log_callback(level, buffer2, OMNI_LOGGER_STATE.log_callback_user_data);
        free(buffer2);
    }
    va_end(args_copy);
}

static void omni_log_internal(enum ggml_log_level level, const char * format, ...) {
    va_list args;
    va_start(args, format);
    omni_log_internal_v(level, format, args);
    va_end(args);
}

#define LOG_TMPL(level, ...) \
    do { \
        if ((level) >= OMNI_LOGGER_STATE.verbosity_thold.load(std::memory_order_relaxed)) { \
            omni_log_internal((level), __VA_ARGS__); \
        } \
    } while (0)
#define LOG_INF(...) LOG_TMPL(GGML_LOG_LEVEL_INFO,  __VA_ARGS__)
#define LOG_WRN(...) LOG_TMPL(GGML_LOG_LEVEL_WARN,  __VA_ARGS__)
#define LOG_ERR(...) LOG_TMPL(GGML_LOG_LEVEL_ERROR, __VA_ARGS__)
#define LOG_DBG(...) LOG_TMPL(GGML_LOG_LEVEL_DEBUG, __VA_ARGS__)
#define LOG_CNT(...) LOG_TMPL(GGML_LOG_LEVEL_CONT,  __VA_ARGS__)


//
// common utils
//

static std::string string_format(const char * fmt, ...) {
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int size = vsnprintf(NULL, 0, fmt, ap);
    GGML_ASSERT(size >= 0 && size < INT_MAX); // NOLINT
    std::vector<char> buf(size + 1);
    int size2 = vsnprintf(buf.data(), size + 1, fmt, ap2);
    GGML_ASSERT(size2 == size);
    va_end(ap2);
    va_end(ap);
    return std::string(buf.data(), buf.size());
}



struct omni_context;
bool omni_enable_vision_with_memory_probe(omni_context * ctx, const std::string & path,
                                          const std::function<uint64_t()> & available_bytes,
                                          bool enforce_low_ram_ceiling = false);

#endif // OMNI_LLM_POLICY_ONLY
