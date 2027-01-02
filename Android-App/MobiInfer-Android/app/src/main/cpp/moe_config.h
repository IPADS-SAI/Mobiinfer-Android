#pragma once

#include "android_env_guard.h"
#include "hexagon_arch.h"
#if __has_include("common/ram_tier.h")
#include "common/ram_tier.h"
#elif __has_include("../../../../../../common/ram_tier.h")
#include "../../../../../../common/ram_tier.h"
#else
#error "ram_tier.h is required"
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace mobiinfer {

// Rounding FP32 recurrent state to FP16 can change the next greedy token
// when a conversation resumes after an idle eviction.
inline void apply_idle_snapshot_default(ScopedEnvGuard & guard) {
    guard.set_if_unset("LLAMA_KV_OFFLOAD_IDLE_COMPACT", "0");
}

inline constexpr int default_prefill_prefetch_all_rows = 512;

inline int prefill_prefetch_all_rows(const nlohmann::json & config) {
    return config.value("prefill_prefetch_all_rows", default_prefill_prefetch_all_rows);
}

inline void apply_prefetch_all_rows(ScopedEnvGuard & guard, int rows) {
    guard.set_int("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS", rows);
}

inline void apply_prefetch_all_rows(int rows) {
    const std::string val = std::to_string(rows);
    android_set_or_unset_env("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS", true, val.c_str());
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

// Entropy-aware chunk_paging prealloc/eviction weights calibrated from SM8850/SM8975
// 40-layer per-layer UFS miss profiles:
//   - Qwen4 (Q2_K & Q3_K): L00-L04, L12-L14, L17-L18, L22, and L39 carry the highest
//     routing entropy and UFS miss stalls; L24-L33 are concentrated and shed first.
//   - Qwen3.5 (Q2_K): L00-L04 (4.4..2.5 ms/step), L05, L10-L11, and L39 (2.1 ms/step)
//     dominate UFS misses; L13-L36 average ~0.7 ms/step and shed first.
inline constexpr char kQwen4ChunkEvictWeights[] =
    "0:236,1:220,2:232,3:212,4:204,5:180,6:152,7:148,8:148,9:160,"
    "10:144,11:148,12:176,13:188,14:204,15:152,16:156,17:176,18:188,19:156,"
    "20:136,21:136,22:184,23:152,24:132,25:128,26:160,27:144,28:132,29:140,"
    "30:124,31:144,32:136,33:132,34:156,35:144,36:152,37:160,38:168,39:216";

inline constexpr char kQwen35ChunkEvictWeights[] =
    "0:244,1:240,2:236,3:228,4:224,5:188,6:168,7:160,8:164,9:152,"
    "10:188,11:176,12:164,13:120,14:124,15:128,16:124,17:116,18:132,19:124,"
    "20:112,21:140,22:120,23:144,24:136,25:112,26:136,27:124,28:128,29:116,"
    "30:124,31:132,32:140,33:144,34:132,35:132,36:124,37:152,38:148,39:216";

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

inline bool apply_layer_windows(ScopedEnvGuard & guard, const std::string & widths, bool chunk_paging) {
    if (widths.empty() || chunk_paging) {
        guard.unset("LLAMA_MOE_LAYER_WINDOWS");
        return false;
    }
    guard.set("LLAMA_MOE_LAYER_WINDOWS", widths);
    return true;
}

inline bool apply_layer_windows(const std::string & widths, bool chunk_paging) {
    if (widths.empty() || chunk_paging) {
        android_set_or_unset_env("LLAMA_MOE_LAYER_WINDOWS", false, nullptr);
        return false;
    }
    android_set_or_unset_env("LLAMA_MOE_LAYER_WINDOWS", true, widths.c_str());
    return true;
}

// A vision budget change invalidates the text profile but keeps explicit widths.
inline void reset_vision_layer_windows(ScopedEnvGuard & guard, bool custom) {
    if (!custom) {
        guard.unset("LLAMA_MOE_LAYER_WINDOWS");
    }
}

inline void reset_vision_layer_windows(bool custom) {
    if (!custom) {
        android_set_or_unset_env("LLAMA_MOE_LAYER_WINDOWS", false, nullptr);
    }
}

// GSQ-RCO Q3_K uses mixed expert sizes. Its 254 MiB first layer falls
// below the legacy Q2_K threshold despite the package being Q3_K.
inline bool is_qwen4_gsq_q3k(const std::string & path) {
    return path.find("/qwen4-35b-a3b-gsq-rco-q3k/") != std::string::npos;
}

// Hexagon v81 devices running the standard GSQ-RCO Q3_K package need
// conservative sync scope and draft depth to avoid DSP queue stalls.
inline bool use_gsq_v81_profile(bool gsq_q3k, HexagonHtpArch arch) {
    return gsq_q3k && arch == HexagonHtpArch::V81;
}

inline bool use_gsq_v81_profile(bool gsq_q3k, int htp_arch) {
    return use_gsq_v81_profile(gsq_q3k, hexagon_htp_arch_from_version(htp_arch));
}

// Backwards-compatible wrapper resolving SoC model strings through the
// unified Hexagon HTP arch helper.
inline bool use_gsq_sm8850_profile(bool gsq_q3k, std::string_view soc) {
    return use_gsq_v81_profile(gsq_q3k, detect_hexagon_htp_arch(0, soc));
}

// Tested 16 GB Hexagon v81 elastic Q2_K profile (11200 MB budget, 4K ctx)
// uses prefetch=8 by default unless overridden in runtime config.
inline bool use_v81_16g_q2k_prefetch_profile(
        bool qwen4_q2k_16g, bool is_16g_device, bool chunk_paging_on,
        int memory_budget_mb, int context_size, int htp_arch) {
    return qwen4_q2k_16g && is_16g_device && chunk_paging_on &&
           memory_budget_mb == 11200 && context_size == 4096 &&
           hexagon_htp_arch_from_version(htp_arch) == HexagonHtpArch::V81;
}

// Scope 3 skips split synchronization on narrow target graphs. On Hexagon v81
// with GSQ-RCO Q3_K this can corrupt later replies during DFlash verification.
// Scope 0 waits at backend boundaries while keeping each split batched.
inline void apply_qwen4_target_sync_default(ScopedEnvGuard & guard, bool gsq_v81) {
    guard.set_if_unset("LLAMA_Q4_TARGET_SYNC_SCOPE", gsq_v81 ? "0" : "3");
}

inline int64_t effective_avg_layer_bytes(
        int64_t layer0_bytes,
        int64_t total_expert_bytes,
        int     n_active_layers) {
    if (total_expert_bytes > 0 && n_active_layers > 0) {
        return total_expert_bytes / n_active_layers;
    }
    return layer0_bytes;
}

inline bool use_q2k_layer_defaults(
        int64_t layer0_bytes,
        bool    gsq_q3k,
        int64_t total_expert_bytes = 0,
        int     n_active_layers    = 0) {
    const int64_t avg_bytes = effective_avg_layer_bytes(
            layer0_bytes, total_expert_bytes, n_active_layers);
    return !gsq_q3k && avg_bytes > 0 && avg_bytes < 300LL * 1024 * 1024;
}

// Default speculative draft length (n_max) and confidence early-stop threshold (p_min)
// calibrated from SM8850/SM8975 real-device sweeps:
//   - Qwen4 DFlash2: n_max=5 on Q2_K, n_max=3 on Q3_K/Q4_K; narrow initial window
//     (cache_slots <= 64) enables cumulative p_min=0.20 to suppress wasted expert misses.
//   - Qwen3.5 DSpark (qwen35-les-hexagon.gguf): n_max=5 + p_min=0.35 beats n_max=3 on both
//     full window (27.63 vs 26.68 t/s) and W=48 shrunk window (+21.8% vs old DFlash).
//   - Sage-A1.5 DSpark (sage-a1.5-les-hexagon.gguf): n_max=5, p_min=0.0.
//   - MiniCPM5-15B-A2.5B DSpark (minicpm5-les-hexagon.gguf): n_max=5, p_min=0.30 with adaptive
//     speculative decoding enabled (n_base=5, n_max_cap=7, p_min_ext=0.45 on >= 10 GB full-resident
//     budgets where FRID runs 8-row verify at 1-split with K=4x40 base=3; n_base=4, n_max_cap=4
//     on 8-9.9 GB budgets; n_base=3, n_max_cap=3 below 8 GB so top-16 chunk paging always keeps
//     base_chunks < K with K=4 fused SLAB_NX).
//   - MiniCPM-V-4.7 (also arch=qwen35moe): stays on fallback_draft (3) and p_min=0.0.
struct DraftDefaultsInput {
    bool is_dflash = false;
    bool is_dspark = false;
    bool qwen4 = false;
    bool qwen35 = false;
    bool minicpm5 = false;
    bool sage = false;
    bool is_q2k_layer = false;
    int  cache_slots = 0;
    int  fallback_draft = 3;
    bool is_dspine = false;
    int  dspine_block_size = 0;
};

// DRAFT_DSPINE keeps fused HC group norm (2): mode 1 (/q4_nf) disables
// 80 HTP DSV4_HC_POST + RMS_NORM + MUL fusions (~7% prefill/decode regression).
inline int default_hc_group_norm(const DraftDefaultsInput & in) {
    return in.is_dflash && in.qwen4 && in.is_q2k_layer ? 1 : 2;
}

inline int default_draft_n_max(const DraftDefaultsInput & in) {
    if (in.is_dspine) {
        const int bs = in.dspine_block_size >= 2 ? in.dspine_block_size : 8;
        return std::min(bs - 1, 6);
    }
    if (in.is_dflash) {
        return in.qwen4 ? (in.is_q2k_layer ? 6 : 3) : 5;
    }
    if (in.is_dspark && (in.sage || in.qwen35 || in.minicpm5)) {
        return 5;
    }
    return in.fallback_draft;
}

inline float default_draft_p_min(const DraftDefaultsInput & in) {
    if (in.is_dspine) {
        // DSpine manages per-step confidence cutoff via its own conf_cfg.
        return 0.0f;
    }
    if (in.is_dspark && in.qwen35) {
        return 0.35f;
    }
    if (in.is_dspark && in.minicpm5) {
        return 0.30f;
    }
    if (in.is_dflash && in.qwen4 && in.cache_slots > 0) {
        if (!in.is_q2k_layer) {
            return in.cache_slots <= 140 ? 0.30f : 0.0f;
        }
        // Wide Q2_K windows (>= 128 slots, 96-98%+ hit rate) keep p_min=0.0 so
        // cumulative-product truncation never clips DFlash2 n_max=6 prematurely
        // (io_adapt throttles k dynamically if real UFS misses occur). Retain
        // moderate static protection only for tighter windows (<= 64: 0.20, 65..127: 0.10).
        if (in.cache_slots <= 64) {
            return 0.20f;
        }
        if (in.cache_slots < 128) {
            return 0.10f;
        }
        return 0.0f;
    }
    return 0.0f;
}

inline float resolve_draft_p_min(float cfg_draft_p_min, float auto_p_min) {
    if (cfg_draft_p_min >= 0.0f && cfg_draft_p_min <= 1.0f) {
        return cfg_draft_p_min;
    }
    return auto_p_min > 0.0f ? auto_p_min : 0.0f;
}

// Dynamic adaptive speculative decoding policy (calibrated on SM8850 / SM8750 devices):
//   - Qwen4 Q3_K DFlash2 (>= 7 GB / 12 GB+ devices): starts at n_base=5, expands to n_max_cap=6
//     on code/structured outputs (+21..25% on 12 GB W=64, +20.8% on 16 GB zh_fib) and contracts
//     to 3 on sustained prose while keeping LLAMA_QWEN4_RS=6 < 7 so q4_fused_verify & FP16 GDN
//     snapshots stay enabled. Sub-7 GB budgets stay at n_base=3 / n_max_cap=3.
//   - Qwen3.5 Q2_K DSpark (>= 9 GB): starts at n_base=5, expands to n_max_cap=7 on high-confidence
//     streaks (verify_rows=8 <= WINDOW_MAX_ROWS=8) with p_min_ext=0.45.
//   - Qwen4 Q2_K DFlash2 defaults to six drafts. I/O-aware depth control can
//     still shorten individual steps independently of LLAMA_SPEC_ADAPTIVE.
inline bool default_adaptive_draft_enabled(const DraftDefaultsInput & in, bool gsq_v81 = false) {
    if (in.is_dspine) {
        return false;
    }
    // Wider speculative verification repeatedly caused DSP queue error 0x27
    // on Hexagon v81 with GSQ-RCO. Use the Q3_K three-draft default there unless
    // the caller explicitly selects a draft depth or adaptive mode.
    return (in.is_dflash && in.qwen4 && !in.is_q2k_layer && !gsq_v81) ||
           (in.is_dspark && (in.qwen35 || in.minicpm5));
}

inline int default_adaptive_draft_n_base(const DraftDefaultsInput & in, int budget_mb) {
    const int base = default_draft_n_max(in);
    if (in.is_dspark && in.minicpm5) {
        if (budget_mb >= 10000) {
            return 5;
        }
        if (budget_mb >= 8000) {
            return 4;
        }
        return 3;
    }
    if (budget_mb >= 7000 && in.is_dflash && in.qwen4 && !in.is_q2k_layer) {
        // On 12 GB+ Q3_K (where p_min=0.30 already prunes uncertain tails per step),
        // starting at n_base=5 lets code/JSON/tables hit n=5..6 immediately while prose contracts to 3.
        return std::max(base, 5);
    }
    return base;
}

inline int default_adaptive_draft_n_max_cap(const DraftDefaultsInput & in, int budget_mb) {
    const int base = default_draft_n_max(in);
    if (in.is_dspark && in.minicpm5) {
        // Top-16 MoE requires base_chunks < K with K=4 fused SLAB_NX:
        // >= 10 GB yields full-resident W=160 (K=4 x 40, base=3 < 4), where FRID executes
        // 8-row verify (n_max_cap=7, matching DSpark's trained block_size=7) in 1-split bypass
        // while keeping 1 shrinkable chunk and clamping shrunk non-FRID fallback to 7 rows;
        // 8-9.9 GB fits K=4 with base <= 3 at n_max_cap=4; < 8 GB stays at n_max_cap=3.
        if (budget_mb >= 10000) {
            return 7;
        }
        if (budget_mb >= 8000) {
            return 4;
        }
        return 3;
    }
    if (budget_mb >= 7000 && in.is_dflash && in.qwen4 && !in.is_q2k_layer) {
        return std::max(base, 6);
    }
    if (budget_mb < 9000) {
        return base;
    }
    if (in.is_dflash && in.qwen4) {
        return std::max(base, 6);
    }
    if (in.is_dspark && in.qwen35) {
        return std::max(base, 7);
    }
    return base;
}

inline float default_adaptive_draft_p_min_ext(const DraftDefaultsInput & in) {
    if (in.is_dflash && in.qwen4) {
        return in.is_q2k_layer ? 0.55f : 0.25f;
    }
    if (in.is_dspark && (in.qwen35 || in.minicpm5)) {
        return 0.45f;
    }
    return -1.0f;
}

// Conditional Dynamic DDTree (Best-First Heap speculative draft tree, zero-rebuild
// canonical DFS + fused tree SSM_CONV/SiLU/snapshot on HTP).
// Remains opt-in by default (enable via runtime.json `"spec_ddtree": true` or
// `debug.mobiinfer.spec_ddtree=1` / `LLAMA_SPEC_DDTREE=1`): on high-entropy prose
// (zh_qa) DDTree delivers +5.3%..+9.9% tok/s (and passes 8K paged-KV NIAH with 0 SSR),
// but on low-entropy code (zh_fib) branching steps currently regress throughput
// (-4.8%..-14.6%) and alter greedy temp=0 output hashes vs linear chain verification.
inline bool default_spec_ddtree_enabled(const DraftDefaultsInput & in, bool low_vmem) {
    (void) in;
    (void) low_vmem;
    return false;
}

// Resolve DDTree total verify rows m (1 root + m-1 draft nodes).
// Explicit runtime.json override [2, 8] wins; otherwise bind to draft_n_max + 1
// clamped to [2, 6] so Q3_K/Q4_K narrow drafts (n_max=3 -> RS=3 -> m=4) satisfy
// can_use_single_seq_tree() while Q2_K keeps the six-row tree cap.
inline int resolve_spec_ddtree_max_rows(int cfg_rows, int draft_n_max) {
    if (cfg_rows >= 2 && cfg_rows <= 8) {
        return cfg_rows;
    }
    if (draft_n_max <= 0 || draft_n_max >= 5) {
        return 6;
    }
    return draft_n_max + 1;
}

// Resolve effective target verify rows for MoE chunk geometry and
// LLAMA_MOE_WINDOW_MAX_ROWS. When DDTree is enabled, take the max of
// (draft_n_max + 1) and ddtree_effective_max_rows so tree verify batches never
// exceed LLAMA_MOE_WINDOW_MAX_ROWS and spill into the cold bank.
inline int resolve_effective_verify_rows(
        int  draft_n_max,
        bool ddtree_enabled,
        int  ddtree_effective_max_rows) {
    if (draft_n_max <= 0) {
        return 1;
    }
    int rows = draft_n_max + 1;
    if (ddtree_enabled) {
        rows = std::max(rows, ddtree_effective_max_rows);
    }
    return std::clamp(rows, 1, 8);
}

// Chunk paging requires all three MoE expert tensor families to share one HTP buffer
// type (src/llama-moe-slot.cpp); dual-HTP layer splitting (e.g. SM8750 HTP0+HTP1)
// splits layers across two buffer types and must fall back to standard dynamic window.
inline bool supports_chunk_paging(bool arch_supports_elastic, int n_htp) {
    return arch_supports_elastic && n_htp <= 1;
}

struct ChunkWatermarks {
    int32_t shrink_low_mb = 0;
    int32_t grow_high_mb  = 0;
};

// RAM-tiered default chunk_paging memory-pressure watermarks (MiB of host MemAvailable).
// Keeps MemAvailable safely above Android OEM lmkd & ZRAM swap-storm floors across all
// context lengths (4K / 13K / 128K / 256K-1M), while giving 16 GB devices a tighter
// 350 MiB hysteresis band (1200 / 1550 MiB) so larger quants (e.g. Q4_0 16K) keep a
// wider resident decode window without sacrificing ZRAM protection.
inline ChunkWatermarks resolve_default_chunk_watermarks(
        int64_t phys_ram_bytes, bool kv_streaming, bool reserve_q3k_prefill = false) {
    ChunkWatermarks wm{};
    if (reserve_q3k_prefill && !kv_streaming &&
        phys_ram_bytes >= static_cast<int64_t>(kRamTier16GbBytes) &&
        phys_ram_bytes < static_cast<int64_t>(kRamTier24GbBytes)) {
        // Restoring the idle KV/recurrent state (~268 MiB) can starve the first
        // mandatory shared prefill bank (up to four ~80 MiB chunks). Leave
        // room before decode cache growth, retaining the 350 MiB hysteresis.
        wm.shrink_low_mb = 1600;
        wm.grow_high_mb  = 1950;
    } else if (phys_ram_bytes >= static_cast<int64_t>(kRamTier16GbBytes)) {
        wm.shrink_low_mb = 1200;
        wm.grow_high_mb  = 1550;
    } else if (phys_ram_bytes >= static_cast<int64_t>(kRamTier12GbBytes)) {
        wm.shrink_low_mb = 950;
        wm.grow_high_mb  = 1450;
    } else {
        wm.shrink_low_mb = 600;
        wm.grow_high_mb  = 1000;
    }
    if (kv_streaming) {
        wm.shrink_low_mb = std::max<int32_t>(wm.shrink_low_mb, 1600);
        wm.grow_high_mb  = std::max<int32_t>(wm.grow_high_mb,  2400);
    }
    return wm;
}

// Extra headroom above the chunk-pager shrink floor when reclaiming excess
// MoE decode growth chunks on a fresh conversation reset, leaving room for
// the next conversation's initial prefill delta bank without evicting base
// chunks or touching chunks when plenty of RAM is available.
inline constexpr int32_t kConversationResetPrefillHeadroomMb = 384;

inline int32_t resolve_conversation_reset_reclaim_low_mb(
        bool    elastic_active,
        int64_t phys_ram_bytes,
        bool    kv_streaming,
        bool    reserve_q3k_prefill,
        int32_t configured_shrink_low_mb = 0) {
    if (!elastic_active) {
        return 0;
    }
    const int32_t base_low_mb = configured_shrink_low_mb > 0
        ? configured_shrink_low_mb
        : resolve_default_chunk_watermarks(phys_ram_bytes, kv_streaming, reserve_q3k_prefill).shrink_low_mb;
    return base_low_mb + kConversationResetPrefillHeadroomMb;
}

// A prompt checkpoint is an optional copy, separate from live KV and disk
// snapshots. Preserve the pager's system reserve before making the copy.
inline size_t prompt_checkpoint_budget_bytes(int64_t available_mib, int32_t reserve_mib) {
    constexpr size_t mib = 1024 * 1024;
    constexpr size_t unlimited = std::numeric_limits<size_t>::max();
    if (available_mib < 0) {
        return unlimited; // no usable reading: preserve existing behavior
    }
    reserve_mib = std::max<int32_t>(0, reserve_mib);
    if (available_mib <= reserve_mib) {
        return 0;
    }
    const uint64_t spare = uint64_t(available_mib - reserve_mib);
    return spare > unlimited / mib ? unlimited : size_t(spare) * mib;
}

// Shared zero-evict Prefill/Decode expert pool (Design A+, LLAMA_MOE_SHARED_PF_DEC_POOL=1)
// requires active single-HTP chunk_paging on a non-low-VMEM, non-baseless elastic arch.
inline bool supports_shared_pf_dec_pool(
        bool chunk_paging,
        bool low_vmem,
        bool baseless_pool,
        bool arch_supports_elastic,
        int  n_htp) {
    return chunk_paging && !low_vmem && !baseless_pool &&
           supports_chunk_paging(arch_supports_elastic, n_htp);
}

enum class DraftSpecKind {
    UNKNOWN,
    DSPINE,
    DFLASH,
    DSPARK,
    EAGLE3,
    MTP,
    SIMPLE,
};

// For diagnostics, use the draft attached to the initialized server. A
// low-VMEM plan or a fallback can leave an unused GGUF in the model directory.
// DFlashSpine shares the DSPINE implementation. Inspect only its actual basename
// to preserve the product name without putting a local path into diagnostics.
inline std::string active_draft_family(
        bool enabled, bool attached, int n_max, std::string type, std::string_view path) {
    if (!enabled || !attached || n_max <= 0 || type == "none") {
        return {};
    }
    if (type == "draft-dspine") {
        std::string name(path.substr(path.find_last_of('/') + 1));
        std::transform(name.begin(), name.end(), name.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        if (name.find("dflashspine") != std::string::npos) {
            return "draft-dflashspine";
        }
    }
    return type;
}

inline bool is_dspine_draft_token(std::string_view low) {
    return low.find("dspine") != std::string_view::npos ||
           low.find("dflashspine") != std::string_view::npos ||
           low.find("clsm") != std::string_view::npos;
}

inline bool is_draft_gguf_filename(std::string_view filename) {
    if (filename.size() <= 5) {
        return false;
    }
    std::string low(filename.size(), '\0');
    for (size_t i = 0; i < filename.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(filename[i]);
        low[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
    }
    if (low.compare(low.size() - 5, 5, ".gguf") != 0) {
        return false;
    }
    return is_dspine_draft_token(low) ||
           low.find("dspark") != std::string::npos ||
           low.find("dflash") != std::string::npos;
}

// Classify speculative draft kind from optional explicit override, probed GGUF
// `general.architecture`, and draft filename.
// Priority:
//   1. Explicit non-empty override (`spec_override`)
//   2. Probed GGUF `general.architecture == "dspine"` (authoritative even if
//      the filename contains "dflash", e.g. Qwen4-35B-A3B-DFlashSpine-IQ2.gguf)
//   3. Filename token match, checking dspine/dflashspine/clsm BEFORE dflash
inline DraftSpecKind classify_draft_spec_kind(
        std::string_view spec_override,
        std::string_view gguf_arch,
        std::string_view draft_filename) {
    auto to_lower = [](std::string_view sv) {
        std::string low(sv.size(), '\0');
        for (size_t i = 0; i < sv.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(sv[i]);
            low[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
        }
        return low;
    };
    auto match_str = [](const std::string & low) -> DraftSpecKind {
        if (is_dspine_draft_token(low)) {
            return DraftSpecKind::DSPINE;
        }
        if (low.find("dflash") != std::string::npos) {
            return DraftSpecKind::DFLASH;
        }
        if (low.find("dspark") != std::string::npos) {
            return DraftSpecKind::DSPARK;
        }
        if (low.find("eagle3") != std::string::npos) {
            return DraftSpecKind::EAGLE3;
        }
        if (low.find("mtp") != std::string::npos) {
            return DraftSpecKind::MTP;
        }
        if (low.find("simple") != std::string::npos) {
            return DraftSpecKind::SIMPLE;
        }
        return DraftSpecKind::UNKNOWN;
    };
    if (!spec_override.empty()) {
        return match_str(to_lower(spec_override));
    }
    if (to_lower(gguf_arch) == "dspine") {
        return DraftSpecKind::DSPINE;
    }
    return match_str(to_lower(draft_filename));
}

// Deterministically select the best speculative draft filename from a directory
// listing so incremental updates (e.g. DFlash2 -> DFlashSpine, DFlash-Q8_0 ->
// DSpark-Q4_0, or DFlash2-Q8_0 -> DFlash2-Q4_0) never depend on filesystem
// iteration order.
// Priority:
//   1. DSpine (dspine / dflashspine / clsm) over DSpark over DFlash
//   2. Q4_0 / Q4 quant over legacy Q8_0 within the same family
//   3. Lexicographically smallest filename as deterministic tie-breaker
inline std::string select_preferred_draft(const std::vector<std::string> & filenames) {
    auto to_lower = [](std::string s) {
        for (char & c : s) {
            if (c >= 'A' && c <= 'Z') {
                c = (char) (c - 'A' + 'a');
            }
        }
        return s;
    };
    auto rank_of = [&](const std::string & name) -> int {
        const std::string low = to_lower(name);
        if (low.size() <= 5 || low.compare(low.size() - 5, 5, ".gguf") != 0) {
            return -1;
        }
        const bool is_dspine = is_dspine_draft_token(low);
        const bool is_dspark = !is_dspine && low.find("dspark") != std::string::npos;
        const bool is_dflash = !is_dspine && !is_dspark && low.find("dflash") != std::string::npos;
        if (!is_dspine && !is_dspark && !is_dflash) {
            return -1;
        }
        const bool is_q4_0 = low.find("q4_0") != std::string::npos;
        const bool is_q4   = !is_q4_0 && low.find("q4") != std::string::npos;
        const int family_rank = is_dspine ? 20 : (is_dspark ? 10 : 0);
        const int quant_rank  = is_q4_0 ? 2 : (is_q4 ? 1 : 0);
        return family_rank + quant_rank;
    };
    std::string best;
    int best_rank = -1;
    for (const std::string & name : filenames) {
        const int r = rank_of(name);
        if (r < 0) {
            continue;
        }
        if (r > best_rank || (r == best_rank && name < best)) {
            best_rank = r;
            best = name;
        }
    }
    return best;
}

// Live in-app sampling temperature defaults & resolution policy.
// Default 0.6 enables PR #236's NEON 248K fast sampler (top_k=40, top_p=0.95,
// repeat_penalty=1.1, random seed) for lively chat and higher speculative
// acceptance, while 0.0 switches to exact deterministic greedy argmax (top_k=1,
// repeat_penalty=1.0, seed=42). An explicit `runtime.json` `"temp"` /
// `"temperature"` override always takes precedence so deterministic regression
// benchmarks remain bit-exact regardless of persisted UI preferences.
inline constexpr float    kSamplingTempDefault              = 0.6f;
inline constexpr float    kSamplingTempMin                  = 0.0f;
inline constexpr float    kSamplingTempMax                  = 1.5f;
inline constexpr float    kSamplingRuntimeOverrideMax       = 2.0f;
inline constexpr int32_t  kSamplingInteractiveTopK          = 40;
inline constexpr float    kSamplingInteractiveTopP          = 0.95f;
inline constexpr float    kSamplingInteractiveRepeatPenalty = 1.1f;
inline constexpr uint32_t kSamplingGreedySeed               = 42u;
inline constexpr uint32_t kSamplingRandomSeed               = 0xFFFFFFFFu; // == LLAMA_DEFAULT_SEED

inline float sanitize_ui_sampling_temperature(float temp) {
    if (!std::isfinite(temp)) {
        return kSamplingTempDefault;
    }
    const float clamped = std::clamp(temp, kSamplingTempMin, kSamplingTempMax);
    const int tenths = static_cast<int>(std::lround(clamped * 10.0f));
    const int bounded_tenths = std::clamp(tenths, 0, 15);
    return bounded_tenths == 0 ? 0.0f : static_cast<float>(bounded_tenths) / 10.0f;
}

struct RuntimeSamplingOverride {
    bool     has_temp = false;
    float    temp     = 0.0f;
    bool     has_seed = false;
    uint32_t seed     = kSamplingGreedySeed;
};

// I/O timing can change the number of rows verified together. On Hexagon
// this can change logits even before the first sampled token diverges.
// Keep speculation enabled, but avoid timing-driven depth changes for an
// explicit greedy runtime unless the caller supplied an adaptive policy.
inline void apply_greedy_spec_io_default(ScopedEnvGuard & env, const RuntimeSamplingOverride & sampling) {
    if (sampling.has_temp && sampling.temp == 0.0f && !android_env_is_nonempty("LLAMA_SPEC_IO_ADAPTIVE_MIN")) {
        env.set_if_unset("LLAMA_SPEC_IO_ADAPTIVE", "0");
    }
}

inline RuntimeSamplingOverride parse_runtime_sampling_override(const nlohmann::json & config) {
    RuntimeSamplingOverride out{};
    if (!config.is_object()) {
        return out;
    }
    const char * temp_key = nullptr;
    if (config.contains("temp") && config["temp"].is_number()) {
        temp_key = "temp";
    } else if (config.contains("temperature") && config["temperature"].is_number()) {
        temp_key = "temperature";
    }
    if (temp_key != nullptr) {
        const double raw = config[temp_key].get<double>();
        if (std::isfinite(raw)) {
            out.has_temp = true;
            const double clamped = std::clamp(raw, 0.0, static_cast<double>(kSamplingRuntimeOverrideMax));
            out.temp = clamped <= 0.0 ? 0.0f : static_cast<float>(clamped);
        }
    }
    if (config.contains("seed") && config["seed"].is_number_integer()) {
        const int64_t raw_seed = config["seed"].get<int64_t>();
        if (raw_seed == -1) {
            out.has_seed = true;
            out.seed = kSamplingRandomSeed;
        } else if (raw_seed >= 0 &&
                   raw_seed <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
            out.has_seed = true;
            out.seed = static_cast<uint32_t>(raw_seed);
        }
    }
    return out;
}

inline constexpr size_t kMaxSamplingRuntimeJsonBytes = 256u * 1024u;

inline RuntimeSamplingOverride load_runtime_sampling_override(
        const std::string & model_dir,
        std::string * out_error = nullptr) {
    if (out_error) {
        out_error->clear();
    }
    if (model_dir.empty()) {
        return {};
    }
    std::ifstream ifs(model_dir + "/runtime.json", std::ios::binary);
    if (!ifs) {
        return {};
    }
    std::string content;
    content.reserve(4096);
    char buf[4096];
    while (ifs.read(buf, sizeof(buf)) || ifs.gcount() > 0) {
        const auto got = static_cast<size_t>(ifs.gcount());
        if (content.size() + got > kMaxSamplingRuntimeJsonBytes) {
            if (out_error) {
                *out_error = "runtime.json exceeds 256 KiB size cap";
            }
            return {};
        }
        content.append(buf, got);
        if (!ifs) {
            break;
        }
    }
    try {
        return parse_runtime_sampling_override(nlohmann::json::parse(content));
    } catch (const std::exception & e) {
        if (out_error) {
            *out_error = e.what();
        }
        return {};
    } catch (...) {
        if (out_error) {
            *out_error = "unknown error";
        }
        return {};
    }
}

struct EffectiveSamplingParams {
    float    temp           = kSamplingTempDefault;
    int32_t  top_k          = kSamplingInteractiveTopK;
    float    top_p          = kSamplingInteractiveTopP;
    float    penalty_repeat = kSamplingInteractiveRepeatPenalty;
    uint32_t seed           = kSamplingRandomSeed;
    bool     greedy         = false;
};

inline EffectiveSamplingParams resolve_effective_sampling(
        float ui_temp,
        const RuntimeSamplingOverride & rt_override) {
    const float eff_temp = rt_override.has_temp
        ? ((std::isfinite(rt_override.temp) && rt_override.temp > 0.0f)
               ? std::min(rt_override.temp, kSamplingRuntimeOverrideMax)
               : 0.0f)
        : sanitize_ui_sampling_temperature(ui_temp);

    EffectiveSamplingParams out{};
    if (eff_temp <= 0.0f) {
        out.temp           = 0.0f;
        out.top_k          = 1;
        out.top_p          = 1.0f;
        out.penalty_repeat = 1.0f;
        out.seed           = rt_override.has_seed ? rt_override.seed : kSamplingGreedySeed;
        out.greedy         = true;
    } else {
        out.temp           = eff_temp;
        out.top_k          = kSamplingInteractiveTopK;
        out.top_p          = kSamplingInteractiveTopP;
        out.penalty_repeat = kSamplingInteractiveRepeatPenalty;
        out.seed           = rt_override.has_seed ? rt_override.seed : kSamplingRandomSeed;
        out.greedy         = false;
    }
    return out;
}

// Neutral OpenAI-safe baseline for server_context's shared `params.sampling`.
// Never stamps in-app greedy `top_k = 1` (which would force greedy decoding
// even when an external Local API client explicitly sends `temperature > 0`)
// and never stamps `penalty_repeat = 1.1` (which would disable `fast_greedy`
// when an external client explicitly sends `temperature = 0`).
inline EffectiveSamplingParams resolve_server_baseline_sampling(
        float ui_temp,
        const RuntimeSamplingOverride & rt_override) {
    const auto eff = resolve_effective_sampling(ui_temp, rt_override);
    EffectiveSamplingParams out{};
    out.temp           = eff.temp;
    out.top_k          = kSamplingInteractiveTopK;
    out.top_p          = kSamplingInteractiveTopP;
    out.penalty_repeat = 1.0f;
    out.seed           = rt_override.has_seed ? rt_override.seed : kSamplingRandomSeed;
    out.greedy         = eff.greedy;
    return out;
}

// Enable LLAMA_MOE_PF_PROBATION by default only when managed slots (EXPERT_READY=1)
// AND active lookahead prefetch (prefetch > 0) are both enabled. At prefetch == 0
// there are no background prefetch producers, so probation should stay unset unless
// explicitly overridden by env or auto-enabled for non-LRU eviction policies.
inline bool should_default_enable_pf_probation(bool expert_ready, int prefetch_slots) {
    return expert_ready && prefetch_slots > 0;
}

// Resolve `common_params::cache_ram_mib` for the Android app runtime.
// Upstream llama.cpp defaults `cache_ram_mib = 8192` (8 GiB), which sits outside
// `moe_memory` budgets and can retain 500+ MiB of serialized KV/GDN prompt state
// on 16-24 GB phones. Disable the RAM prompt cache by default on Android unless
// explicitly opted in via `runtime.json` (`cache_ram_mib`) or Android system
// property (`debug.mobiinfer.cache_ram_mib`).
inline int resolve_android_cache_ram_mib(
        bool has_config_value, int config_value, int prop_override) {
    if (prop_override >= 0) {
        return prop_override;
    }
    if (has_config_value) {
        return std::max(0, config_value);
    }
    return 0;
}

// Opt-in gate allowing Dense models (empty `experts_dir`) to run on
// MoeRuntime's embedded `server_context` + silent loopback + Local API (#292 PR-C).
// Strictly false by default until real-device soak completes. An explicit
// Android debug property (`debug.mobiinfer.dense_server_first`) overrides the
// Kotlin flag (`0`/`false`/`off` forces off; any other non-empty value forces on).
inline bool resolve_dense_server_first_enabled(
        bool kotlin_opt_in,
        const std::string & prop_value) {
    if (!prop_value.empty()) {
        if (prop_value == "0" || prop_value == "false" || prop_value == "off") {
            return false;
        }
        return true;
    }
    return kotlin_opt_in;
}

// Normalize JNI / CLI backend identifiers (e.g. "NPU_HEXAGON", "GPU_VULKAN",
// "CPU", or "hexagon" / "htp" / "vulkan" / "cpu") to the canonical dense
// MoeRuntime backend code ("hexagon", "vulkan", or "cpu").
inline std::string normalize_dense_backend_code(std::string_view code) {
    while (!code.empty() && std::isspace(static_cast<unsigned char>(code.front()))) {
        code.remove_prefix(1);
    }
    while (!code.empty() && std::isspace(static_cast<unsigned char>(code.back()))) {
        code.remove_suffix(1);
    }
    std::string low;
    low.reserve(code.size());
    for (unsigned char c : code) {
        low.push_back(static_cast<char>(std::tolower(c)));
    }
    if (low == "npu_hexagon" || low == "hexagon" || low == "htp") {
        return "hexagon";
    }
    if (low == "gpu_vulkan" || low == "vulkan") {
        return "vulkan";
    }
    return "cpu";
}

// Partial-resident (W/E <= 65%) single-HTP Qwen4 decode with lookahead active:
// keep Stage-2 OFF so 100% of layers retain Hit-DSP || Miss-UFS DECODE_SPLIT
// overlap and active lookahead prefetch, with always-on subexpert split & chunk steal.
inline bool should_default_decode_split_io_overlap(
        bool is_qwen4,
        int n_htp,
        int cache_slots,
        int n_expert,
        int prefetch_slots) {
    if (!is_qwen4 || n_htp != 1 || cache_slots <= 0 || prefetch_slots <= 0) {
        return false;
    }
    if (n_expert > 0) {
        if (cache_slots + prefetch_slots >= n_expert) {
            return false;
        }
        return (int64_t) cache_slots * 100 <= (int64_t) n_expert * 65;
    }
    return true;
}

// High-residency (65% < W/E < 100%, e.g. 24 GB phones) single-HTP Qwen4 decode:
// enable hybrid adaptive Stage-2 DSP slot-map (streak=2, warm_promote=0) +
// always-on subexpert split & chunk work-steal.
inline bool should_default_hybrid_stage2_overlap(
        bool is_qwen4,
        int n_htp,
        int cache_slots,
        int n_expert,
        int prefetch_slots) {
    if (!is_qwen4 || n_htp != 1 || cache_slots <= 0 || prefetch_slots <= 0 || n_expert <= 0) {
        return false;
    }
    if (cache_slots + prefetch_slots >= n_expert) {
        return false;
    }
    return (int64_t) cache_slots * 100 > (int64_t) n_expert * 65;
}

// Maximum draft GGUF size eligible for single-HTP1 pinning on dual-HTP layer
// splits (DFlashSpine ~226 MiB, DFlash2 Q4_0 ~233 MiB, DFlash2 Q8_0 ~431 MiB).
inline constexpr int64_t kUpperHtpDraftPinMaxBytes = 768LL * 1024 * 1024;

// Pin compact DFlashSpine and DFlash2 draft models to the upper-half HTP
// session (HTP1) on dual-HTP layer splits instead of inheriting the target's
// {HTP0, HTP1} device list. Keeping compact drafts on HTP1 avoids splitting a
// small draft across HTP0/HTP1 (eliminating cross-HTP peer-dependency batch
// flushes on every draft step) and preserves single-device HTP fastpaths
// (Q8_0 QSA KV and direct HTP GDN for DFlashSpine).
inline bool should_pin_draft_to_upper_htp(
        bool is_dspine, bool is_dflash, int n_htp, bool has_htp1, int64_t draft_bytes = 0) {
    if (!(is_dspine || is_dflash) || n_htp <= 1 || !has_htp1) {
        return false;
    }
    return draft_bytes <= 0 || draft_bytes <= kUpperHtpDraftPinMaxBytes;
}

inline bool should_pin_dspine_draft_to_upper_htp(bool is_dspine, int n_htp, bool has_htp1) {
    return should_pin_draft_to_upper_htp(is_dspine, /*is_dflash=*/false, n_htp, has_htp1);
}

} // namespace mobiinfer
