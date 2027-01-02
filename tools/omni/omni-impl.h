#pragma once

#include "ram_tier.h"
#include "duplex-cpu-budget.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Video speech gets at most four graph workers in total (callers included).
// The remaining CPU consumers are independently scheduled; this is not a
// process-wide runnable-thread cap. Detection still rejects unknown topology.
inline omni::duplex_cpu::options omni_video_speech_cpu_options(
        omni::duplex_cpu::options config, bool enabled, bool duplex, bool video,
        bool cpu_tts, bool cpu_vocoder) {
    if (enabled && duplex && video && cpu_tts && cpu_vocoder) {
        if (config.policy != omni::duplex_cpu::options::mode::force) {
            config.policy = omni::duplex_cpu::options::mode::automatic;
        }
        config.tts_limit = std::clamp(config.tts_limit, 1, 2);
        config.vocoder_limit = std::clamp(config.vocoder_limit, 1, 2);
    }
    return config;
}

inline bool omni_requires_low_ram_video_ceiling(int64_t physical_ram_bytes) {
    // ci-allow-ram-threshold: DMA64 video admission uses a measured 14 GiB safety cutoff, independent of decimal RAM tiers.
    return physical_ram_bytes < 14LL * 1024 * 1024 * 1024;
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
        int64_t physical_ram_bytes = 0, bool is_video = false, int64_t dense_bytes = 0) {
    if (available_mib <= reserve_mib) {
        return {};
    }
    const int64_t budget = available_mib - reserve_mib;
    if (expert_slot_mib <= 0 || budget < 24 * expert_slot_mib) {
        return {};
    }
    if (is_video && omni_requires_low_ram_video_ceiling(physical_ram_bytes)) {
        return {16, 8, 3, 112, 0,
                static_cast<int>(std::min<int64_t>(budget, INT32_MAX))};
    }

    const bool allow_draft = draft_mib > 0 && budget - draft_mib >= 40 * expert_slot_mib;
    const int64_t expert_budget = budget - (allow_draft ? draft_mib : 0);
    const bool cap_hq4_video = is_video && omni_hq4_class_dense(dense_bytes) &&
        mobiinfer::ram_tier_from_bytes(static_cast<uint64_t>(physical_ram_bytes)) == mobiinfer::RamTier::RAM_16G;
    const int64_t slots = std::min(expert_budget / expert_slot_mib,
                                  cap_hq4_video ? int64_t{40} : INT64_MAX);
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
// expert slot width, and physical RAM. Low-RAM devices (< 14 GiB) always keep
// the conservative W=16, DSpark=OFF video ceiling, while 16 GiB+ devices scale
// W and DSpark dynamically by actual expert slot and reserve headroom.
inline OmniFixedWindowMoeProfile omni_fixed_window_moe_profile(
        int64_t available_mib, int64_t reserve_mib, int64_t draft_mib, int64_t expert_slot_mib,
        int64_t physical_ram_bytes, bool is_video) {
    constexpr int64_t kVideoMinAvailMib       = 5000;
    constexpr int64_t kAudioMinAvailMib       = 3200;
    constexpr int64_t kFullDraftSafetyCushion = 2048;
    const int64_t minimum_mib = is_video ? kVideoMinAvailMib : kAudioMinAvailMib;
    if ((is_video || available_mib >= 0) && available_mib < minimum_mib) {
        return {0, 0};
    }

    if (!is_video) {
        const int64_t budget_mib = available_mib > 0 ? available_mib - 4200 : 2200;
        const bool allow_draft = draft_mib > 0 && budget_mib >= std::max<int64_t>(2100, draft_mib);
        return {48, allow_draft ? 2 : 0};
    }

    if (omni_requires_low_ram_video_ceiling(physical_ram_bytes)) {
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

// Zero-extra-RAM non-uniform per-layer decode window planner for 40-layer
// Qwen3.5 / MiniCPM-o 5.5 fixed-window (!dma64) Hexagon LES across arbitrary
// cache window budgets (e.g., W=32, 48, 56, 64, 80, ...).
//
// Calibrated from 40-layer UFS miss profiles where L0-L3 account for ~44.5% of
// demand misses while 18 concentrated mid/tail layers saturate well below
// uniform width. Applies an exact bounded zero-sum integer shift from uniform
// W (water-filled onto [min_width, max_width] with Hamilton largest-remainder
// rounding) so:
//   - sum(widths) == n_layers * window (exact zero extra RAM);
//   - min(widths) >= max(3 * n_expert_used, (draft_max + 1) * n_expert_used)
//     so window_max_rows never clamps below draft_max + 1 and cold layers never
//     drop into the 16-slot thrashing cliff (2 * top-k);
//   - no cold layer is trimmed by more than 2 * n_expert_used (16 slots),
//     preventing mid/tail working-set starvation at larger windows (e.g., W=64);
//   - max(widths) <= n_expert - n_expert_used (leaves lookahead headroom);
//   - W=48 with draft_max <= 3 reproduces the exact SM8750-verified profile;
//   - out-of-scope geometries or insufficient slack cleanly return empty
//     (uniform fallback).
inline std::vector<int> omni_fixed_window_layer_widths(
        int window, int draft_max, int n_layers, int n_expert, int n_expert_used) {
    constexpr int kExpectedLayers = 40;
    constexpr int kExpectedExperts = 256;
    constexpr int kExpectedExpertUsed = 8;
    if (n_layers != kExpectedLayers || n_expert != kExpectedExperts ||
        n_expert_used != kExpectedExpertUsed || window <= 0 || draft_max < 0) {
        return {};
    }

    const int64_t min_w = std::max<int64_t>(
        3LL * n_expert_used,
        (static_cast<int64_t>(draft_max) + 1) * n_expert_used);
    const int64_t max_w = static_cast<int64_t>(n_expert) - n_expert_used;
    if (window <= min_w || window >= max_w) {
        return {};
    }

    // Preserve the SM8750-verified W=48, K=4 profile (kW48Min40: +200 slots across
    // L0-L6/L10-L11/L22 funded by trimming 25 concentrated layers by -8 to 40).
    if (window == 48 && draft_max == 4) {
        return {
            80, 80, 80, 72, 64, 64, 56, 48, 40, 40,
            64, 64, 48, 40, 40, 40, 40, 40, 40, 40,
            40, 40, 56, 40, 40, 40, 40, 40, 40, 40,
            40, 40, 40, 48, 48, 40, 40, 40, 40, 48,
        };
    }

    // Calibrated zero-sum per-layer reference deltas (at W=48, K<=3):
    //   L0-L2: +56, L3: +40, L4/L5/L10/L11: +16, L6/L22: +8 (+288 total);
    //   12 neutral layers: 0; 18 concentrated cold layers: -16 (-288 total).
    static constexpr std::array<int64_t, kExpectedLayers> kRefDelta = {
         56,  56,  56,  40,  16,  16,   8,   0,   0,   0,
         16,  16,   0, -16, -16, -16, -16, -16, -16, -16,
        -16, -16,   8,   0, -16, -16, -16, -16, -16, -16,
          0,   0,   0,   0,   0,   0, -16, -16, -16,   0,
    };

    std::vector<int> hot_layers;
    std::vector<int> cold_layers;
    hot_layers.reserve(10);
    cold_layers.reserve(18);
    for (int i = 0; i < kExpectedLayers; ++i) {
        if (kRefDelta[i] > 0) {
            hot_layers.push_back(i);
        } else if (kRefDelta[i] < 0) {
            cold_layers.push_back(i);
        }
    }

    const int64_t step = (window % n_expert_used == 0 &&
                          min_w % n_expert_used == 0 &&
                          max_w % n_expert_used == 0)
        ? n_expert_used : 1;
    const int64_t max_cut_u = std::min<int64_t>(2LL * n_expert_used, window - min_w) / step;
    const int64_t hot_cap_u = (max_w - window) / step;
    if (max_cut_u <= 0 || hot_cap_u <= 0) {
        return {};
    }

    const int64_t transfer_u = std::min<int64_t>(
        static_cast<int64_t>(cold_layers.size()) * max_cut_u,
        static_cast<int64_t>(hot_layers.size()) * hot_cap_u);
    if (transfer_u <= 0) {
        return {};
    }

    std::vector<int> widths(kExpectedLayers, window);

    // 1. Trim transfer_u units evenly across the 18 cold layers (always >= min_w and >= W - 16).
    const int64_t n_cold = static_cast<int64_t>(cold_layers.size());
    const int64_t base_cut_u = transfer_u / n_cold;
    const int64_t extra_cut_u = transfer_u % n_cold;
    for (int64_t rank = 0; rank < n_cold; ++rank) {
        const int64_t cut_u = base_cut_u + (rank < extra_cut_u ? 1 : 0);
        widths[cold_layers[static_cast<size_t>(rank)]] -= static_cast<int>(cut_u * step);
    }

    // 2. Distribute +transfer_u units across the 10 hot layers via exact monotone
    //    water-filling capped at hot_cap_u with Hamilton largest-remainder rounding.
    const size_t n_hot = hot_layers.size();
    std::vector<bool> fixed(n_hot, false);
    std::vector<int64_t> add_u(n_hot, 0);
    int64_t rem_u = transfer_u;
    for (;;) {
        int64_t sum_w = 0;
        for (size_t j = 0; j < n_hot; ++j) {
            if (!fixed[j]) {
                sum_w += kRefDelta[hot_layers[j]];
            }
        }
        if (sum_w <= 0) {
            break;
        }
        const int64_t iter_rem = rem_u;
        const int64_t hi_bound = hot_cap_u * sum_w;
        bool changed = false;
        for (size_t j = 0; j < n_hot; ++j) {
            if (fixed[j]) {
                continue;
            }
            if (iter_rem * kRefDelta[hot_layers[j]] >= hi_bound) {
                add_u[j] = hot_cap_u;
                fixed[j] = true;
                rem_u -= hot_cap_u;
                changed = true;
            }
        }
        if (!changed) {
            break;
        }
    }

    int64_t active_sum_w = 0;
    for (size_t j = 0; j < n_hot; ++j) {
        if (!fixed[j]) {
            active_sum_w += kRefDelta[hot_layers[j]];
        }
    }
    if (active_sum_w > 0) {
        struct RemainderEntry {
            int64_t rem;
            int64_t weight;
            int     layer;
            size_t  idx;
        };
        std::vector<RemainderEntry> active;
        active.reserve(n_hot);
        int64_t used = 0;
        for (size_t j = 0; j < n_hot; ++j) {
            if (fixed[j]) {
                continue;
            }
            const int64_t w_j = kRefDelta[hot_layers[j]];
            const int64_t num = rem_u * w_j;
            const int64_t q = std::min<int64_t>(num / active_sum_w, hot_cap_u);
            const int64_t r = num % active_sum_w;
            add_u[j] = q;
            used += q;
            active.push_back({r, w_j, hot_layers[j], j});
        }
        int64_t leftover = rem_u - used;
        if (leftover > 0) {
            std::sort(active.begin(), active.end(), [](const RemainderEntry & a, const RemainderEntry & b) {
                if (a.rem != b.rem) return a.rem > b.rem;
                if (a.weight != b.weight) return a.weight > b.weight;
                return a.layer < b.layer;
            });
            for (const auto & entry : active) {
                if (leftover <= 0) {
                    break;
                }
                if (add_u[entry.idx] < hot_cap_u) {
                    add_u[entry.idx] += 1;
                    --leftover;
                }
            }
        }
        if (leftover != 0) {
            return {};
        }
    } else if (rem_u != 0) {
        return {};
    }

    for (size_t j = 0; j < n_hot; ++j) {
        widths[hot_layers[j]] += static_cast<int>(add_u[j] * step);
    }

    int64_t total_slots = 0;
    bool any_nonuniform = false;
    for (int i = 0; i < kExpectedLayers; ++i) {
        if (widths[i] < min_w || widths[i] > max_w) {
            return {};
        }
        total_slots += widths[i];
        if (widths[i] != window) {
            any_nonuniform = true;
        }
    }
    if (!any_nonuniform || total_slots != static_cast<int64_t>(kExpectedLayers) * window) {
        return {};
    }
    return widths;
}

inline std::string omni_fixed_window_layer_windows(
        int window, int draft_max, int n_layers, int n_expert, int n_expert_used) {
    const std::vector<int> widths = omni_fixed_window_layer_widths(
        window, draft_max, n_layers, n_expert, n_expert_used);
    if (widths.empty()) {
        return {};
    }
    std::string spec;
    spec.reserve(widths.size() * 7);
    for (size_t i = 0; i < widths.size(); ++i) {
        if (widths[i] == window) {
            continue;
        }
        if (!spec.empty()) {
            spec.push_back(',');
        }
        spec += std::to_string(i);
        spec.push_back(':');
        spec += std::to_string(widths[i]);
    }
    return spec;
}

// Resolve persistent per-layer hot-expert history file path for standalone Omni
// MoE sessions, matching MoeRuntime's `<stem>.moe_hot_experts.v1.prewarm`
// naming in the model's directory so chat and duplex share warm history when
// writable, and falling back to persistent model_dir / experts parent then
// persistent cache_dir (disambiguated by a cross-session stable FNV-1a tag)
// when llm_path resides in a read-only directory.
//
// Ephemeral session sidecar views (Android `<cacheDir>/omni-sidecars-<UUID>`
// or any strict subdirectory under `cache_dir`) are strictly excluded so hot
// history is never written into a view deleted on session close, and random
// UUID view paths are never hashed into the cache filename.
// Returns empty string when no persistent writable directory is available.
template <typename IsWritableDirFn>
inline std::string omni_resolve_hot_cache_path(
        const std::string & llm_path,
        const std::string & model_dir,
        const std::string & cache_dir,
        const std::string & experts_dir,
        const std::string & canonical_llm_path,
        IsWritableDirFn is_writable_dir) {
    auto trim_trailing_seps = [](std::string dir) {
        while (dir.size() > 1 && (dir.back() == '/' || dir.back() == '\\')) {
            dir.pop_back();
        }
        return dir;
    };
    auto parent_of = [&](const std::string & path) {
        const std::string norm = trim_trailing_seps(path);
        const size_t slash = norm.find_last_of("/\\");
        if (slash == std::string::npos) {
            return std::string();
        }
        return slash == 0 ? std::string("/") : trim_trailing_seps(norm.substr(0, slash));
    };
    auto join_dir_file = [](const std::string & dir, const std::string & file) {
        if (dir.empty()) {
            return file;
        }
        if (dir.back() == '/' || dir.back() == '\\') {
            return dir + file;
        }
        return dir + "/" + file;
    };
    auto has_ephemeral_sidecar_component = [](const std::string & path) {
        constexpr const char * kViewPrefix = "omni-sidecars-";
        constexpr size_t kViewPrefixLen = 14;
        size_t pos = 0;
        while (pos < path.size()) {
            while (pos < path.size() && (path[pos] == '/' || path[pos] == '\\')) {
                ++pos;
            }
            if (pos >= path.size()) {
                break;
            }
            size_t end = path.find_first_of("/\\", pos);
            if (end == std::string::npos) {
                end = path.size();
            }
            if (end - pos >= kViewPrefixLen &&
                path.compare(pos, kViewPrefixLen, kViewPrefix) == 0) {
                return true;
            }
            pos = end;
        }
        return false;
    };

    const std::string norm_cache_dir = trim_trailing_seps(cache_dir);
    auto is_ephemeral_view_dir = [&](const std::string & dir) {
        if (dir.empty()) {
            return false;
        }
        const std::string norm = trim_trailing_seps(dir);
        if (has_ephemeral_sidecar_component(norm)) {
            return true;
        }
        // Any strict subdirectory under cache_dir is treated as transient session storage;
        // persistent cache fallback always lands directly in norm_cache_dir itself.
        if (!norm_cache_dir.empty() && norm.size() > norm_cache_dir.size() &&
            norm.compare(0, norm_cache_dir.size(), norm_cache_dir) == 0) {
            const char sep = (norm_cache_dir.back() == '/' || norm_cache_dir.back() == '\\')
                ? '/' : norm[norm_cache_dir.size()];
            if (sep == '/' || sep == '\\') {
                return true;
            }
        }
        return false;
    };

    const std::string norm_llm = trim_trailing_seps(llm_path);
    const size_t slash = norm_llm.find_last_of("/\\");
    const std::string llm_parent = (slash == std::string::npos)
        ? std::string()
        : (slash == 0 ? std::string("/") : trim_trailing_seps(norm_llm.substr(0, slash)));
    const std::string base = (slash == std::string::npos)
        ? norm_llm
        : norm_llm.substr(slash + 1);
    std::string stem;
    if (base == "." || base == "..") {
        stem = base;
    } else {
        const size_t dot = base.find_last_of('.');
        stem = (dot != std::string::npos && dot > 0) ? base.substr(0, dot) : base;
    }
    const bool valid_stem = !stem.empty() && stem != "." && stem != "..";
    const std::string hc_filename = valid_stem
        ? (stem + ".moe_hot_experts.v1.prewarm")
        : std::string("moe_hot_experts.v1.prewarm");

    const std::string norm_model_dir = trim_trailing_seps(model_dir);
    const std::string norm_experts_dir = trim_trailing_seps(experts_dir);
    const std::string canon_llm_parent = parent_of(canonical_llm_path);

    // Prefer the canonical (symlink-resolved) LLM parent when available and persistent,
    // otherwise the literal LLM parent if it is not inside an ephemeral sidecar view.
    std::string persistent_llm_parent;
    if (!canon_llm_parent.empty() && !is_ephemeral_view_dir(canon_llm_parent)) {
        persistent_llm_parent = canon_llm_parent;
    } else if (!llm_parent.empty() && !is_ephemeral_view_dir(llm_parent)) {
        persistent_llm_parent = llm_parent;
    }

    const std::string persistent_model_dir =
        (!norm_model_dir.empty() && !is_ephemeral_view_dir(norm_model_dir))
            ? norm_model_dir : std::string();
    const std::string persistent_experts_dir =
        (!norm_experts_dir.empty() && !is_ephemeral_view_dir(norm_experts_dir))
            ? norm_experts_dir : std::string();
    const std::string persistent_experts_parent = !persistent_experts_dir.empty()
        ? parent_of(persistent_experts_dir) : std::string();

    // Build ordered deduplicated persistent model-side candidates.
    std::vector<std::string> candidates;
    auto push_candidate = [&](const std::string & dir) {
        if (dir.empty() || is_ephemeral_view_dir(dir)) {
            return;
        }
        if (std::find(candidates.begin(), candidates.end(), dir) == candidates.end()) {
            candidates.push_back(dir);
        }
    };

    push_candidate(persistent_llm_parent);

    // When isolateLlm hard-linked llm_path into an ephemeral view (so canonical resolution
    // remains inside the view), recover the real model directory from persistent experts_dir
    // (preserving any relative subdir such as `models/` inside the view).
    if (persistent_llm_parent.empty() && !persistent_experts_parent.empty() &&
        !is_ephemeral_view_dir(persistent_experts_parent)) {
        if (!norm_model_dir.empty() && llm_parent.size() > norm_model_dir.size() &&
            llm_parent.compare(0, norm_model_dir.size(), norm_model_dir) == 0 &&
            (llm_parent[norm_model_dir.size()] == '/' || llm_parent[norm_model_dir.size()] == '\\')) {
            const std::string rel_subdir = llm_parent.substr(norm_model_dir.size() + 1);
            if (!rel_subdir.empty() && !has_ephemeral_sidecar_component(rel_subdir)) {
                push_candidate(join_dir_file(persistent_experts_parent, rel_subdir));
            }
        }
        push_candidate(persistent_experts_parent);
    }

    push_candidate(persistent_model_dir);
    push_candidate(persistent_experts_parent);

    for (const std::string & dir : candidates) {
        if (is_writable_dir(dir)) {
            return join_dir_file(dir, hc_filename);
        }
    }

    // Persistent cache_dir root fallback (never an ephemeral sidecar view).
    if (!norm_cache_dir.empty() && !has_ephemeral_sidecar_component(norm_cache_dir) &&
        is_writable_dir(norm_cache_dir)) {
        // Hash only cross-session stable non-ephemeral identity (never a UUID sidecar view).
        const std::string & stable_identity = !persistent_llm_parent.empty()
            ? persistent_llm_parent
            : (!persistent_experts_dir.empty() ? persistent_experts_dir : persistent_model_dir);
        if (!stable_identity.empty()) {
            uint32_t hash = 2166136261u;
            for (unsigned char ch : stable_identity) {
                hash ^= static_cast<uint32_t>(ch);
                hash *= 16777619u;
            }
            static constexpr char kHex[] = "0123456789abcdef";
            std::string tag(8, '0');
            for (int i = 7; i >= 0; --i) {
                tag[static_cast<size_t>(i)] = kHex[hash & 0xFu];
                hash >>= 4;
            }
            const std::string disambiguated = valid_stem
                ? (stem + "." + tag + ".moe_hot_experts.v1.prewarm")
                : (tag + ".moe_hot_experts.v1.prewarm");
            return join_dir_file(norm_cache_dir, disambiguated);
        }
        return join_dir_file(norm_cache_dir, hc_filename);
    }
    return {};
}

template <typename IsWritableDirFn>
inline std::string omni_resolve_hot_cache_path(
        const std::string & llm_path,
        const std::string & model_dir,
        const std::string & cache_dir,
        IsWritableDirFn is_writable_dir) {
    return omni_resolve_hot_cache_path(
        llm_path, model_dir, cache_dir, std::string(), std::string(), is_writable_dir);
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
        bool is_duplex, int64_t avail_mb, int64_t physical_ram_bytes) {
    if (is_duplex && avail_mb >= 7000 &&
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

inline bool omni_duplex_can_speculate(int decode_step, bool has_spec, bool suspended,
        bool step0_spec = false) {
    // Step zero still samples the target's LISTEN/SPEAK decision before drafting.
    return (decode_step != 0 || step0_spec) && has_spec && !suspended;
}

inline bool omni_duplex_step0_spec_safe(bool enabled, bool snapshot_rollover,
        int n_past, int n_keep, int n_ctx) {
    // At most four drafts plus the anchor. Do not advance a legacy window
    // slide from step 1 to step 0: that could change the anchor's context.
    return enabled && (snapshot_rollover ||
        int64_t(n_past) + 5 < std::max<int64_t>(n_keep, int64_t(n_ctx) - 2048));
}

inline int omni_duplex_reply_rows(int chunk_limit, int chunk_tokens, int generated, int remaining) {
    // TTS emission boundaries do not constrain verification. The spoken-token
    // unit limit, generation guard and remaining reply budget still do.
    const int chunk_rows = chunk_limit > 0 ? chunk_limit - chunk_tokens : 96;
    return std::min({chunk_rows, 96 - generated, remaining});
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
