#pragma once

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <string>

namespace minicpm47 {

inline constexpr int default_prefill_prefetch_all_rows = 512;

inline int prefill_prefetch_all_rows(const nlohmann::json & config) {
    return config.value("prefill_prefetch_all_rows", default_prefill_prefetch_all_rows);
}

inline void apply_prefetch_all_rows(int rows) {
    setenv("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS", std::to_string(rows).c_str(), 1);
}

// Default 40-layer non-uniform decode window profile for Qwen4-35B-A3B Q2_K 16GB+
// single-HTP text mode (W172/P16, phase_reuse=1, 2 prefill banks = 512 slots):
//   - Exact same total decode cache slots: sum = 6,880 = 40 * 172 (ZERO extra RAM!)
//   - Dispersed early/mid layers (0..21) boosted to 184..204 slots (200..220 w/ P16)
//   - Concentrated late layers (24..36) trimmed to 132..148 slots (all >= 132 >> 64)
//   - Tail layers (37..39) sized 156,156,152 -> view widths 172+172+168 = 512 EXACTLY,
//     aligning tail-placed 2-bank phase_reuse [7008, 7520) cleanly on the layer 36/37
//     boundary so all 37/40 layers (0..36) retain prefill-warm + prefill RAM-hit!
inline constexpr char kQwen4Q2k16gDefaultLayerWindows[] =
    "0:204,1:204,2:204,3:204,"
    "4:196,5:196,6:196,7:196,8:196,9:196,10:196,11:196,"
    "12:192,13:192,14:192,15:192,16:192,17:192,18:192,19:192,"
    "20:184,21:184,22:164,23:164,"
    "24:148,25:148,26:148,27:148,"
    "28:136,29:136,30:136,31:136,32:136,"
    "33:132,34:132,35:132,36:132,"
    "37:156,38:156,39:152";

struct LayerWindows {
    bool specified = false;
    std::string value;

    static LayerWindows from_config(const nlohmann::json & config) {
        return {config.contains("layer_windows"), config.value("layer_windows", std::string())};
    }

    bool custom() const {
        return specified && !value.empty();
    }

    std::string resolve(bool qwen4_q2k_16g, int benchmark_cache_slots, bool config_had_prefetch,
                        int cache_slots, int prefetch, int n_htp, bool allow_builtin) const {
        if (specified) {
            // An explicit empty string requests uniform windows.
            return value;
        }
        if (allow_builtin && qwen4_q2k_16g && n_htp == 1 &&
            benchmark_cache_slots == -1 && !config_had_prefetch &&
            cache_slots == 172 && prefetch == 16) {
            return kQwen4Q2k16gDefaultLayerWindows;
        }
        return {};
    }
};

inline bool apply_layer_windows(const std::string & widths, bool chunk_paging) {
    if (widths.empty() || chunk_paging) {
        unsetenv("LLAMA_MOE_LAYER_WINDOWS");
        return false;
    }
    setenv("LLAMA_MOE_LAYER_WINDOWS", widths.c_str(), 1);
    return true;
}

// A vision budget change invalidates the text profile but keeps explicit widths.
inline void reset_vision_layer_windows(bool custom) {
    if (!custom) {
        unsetenv("LLAMA_MOE_LAYER_WINDOWS");
    }
}

// Default speculative draft length (n_max) and confidence early-stop threshold (p_min)
// calibrated from SM8850/SM8975 real-device sweeps:
//   - Qwen4 DFlash2: n_max=5 on Q2_K, n_max=3 on Q3_K/Q4_K; narrow initial window
//     (cache_slots <= 64) enables cumulative p_min=0.20 to suppress wasted expert misses.
//   - Qwen3.5 DSpark (qwen35-les-hexagon.gguf): n_max=5 + p_min=0.35 beats n_max=3 on both
//     full window (27.63 vs 26.68 t/s) and W=48 shrunk window (+21.8% vs old DFlash).
//   - Sage-A1.5 DSpark (sage-a1.5-les-hexagon.gguf): n_max=5, p_min=0.0.
//   - MiniCPM-V-4.7 (also arch=qwen35moe): stays on fallback_draft (3) and p_min=0.0.
struct DraftDefaultsInput {
    bool is_dflash = false;
    bool is_dspark = false;
    bool qwen4 = false;
    bool qwen35 = false;
    bool sage = false;
    bool is_q2k_layer = false;
    int  cache_slots = 0;
    int  fallback_draft = 3;
};

inline int default_draft_n_max(const DraftDefaultsInput & in) {
    if (in.is_dflash) {
        return in.qwen4 ? (in.is_q2k_layer ? 5 : 3) : 5;
    }
    if (in.is_dspark && (in.sage || in.qwen35)) {
        return 5;
    }
    return in.fallback_draft;
}

inline float default_draft_p_min(const DraftDefaultsInput & in) {
    if (in.is_dspark && in.qwen35) {
        return 0.35f;
    }
    if (in.is_dflash && in.qwen4 && in.cache_slots > 0) {
        if (!in.is_q2k_layer && in.cache_slots <= 140) {
            return 0.30f;
        }
        if (in.cache_slots <= 64) {
            return 0.20f;
        }
    }
    return 0.0f;
}

inline float resolve_draft_p_min(float cfg_draft_p_min, float auto_p_min) {
    if (cfg_draft_p_min >= 0.0f && cfg_draft_p_min <= 1.0f) {
        return cfg_draft_p_min;
    }
    return auto_p_min > 0.0f ? auto_p_min : 0.0f;
}

// Chunk paging requires all three MoE expert tensor families to share one HTP buffer
// type (src/llama-moe-slot.cpp); dual-HTP layer splitting (e.g. SM8750 HTP0+HTP1)
// splits layers across two buffer types and must fall back to standard dynamic window.
inline bool supports_chunk_paging(bool arch_supports_elastic, int n_htp) {
    return arch_supports_elastic && n_htp <= 1;
}

} // namespace minicpm47
