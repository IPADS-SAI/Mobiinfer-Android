#pragma once

#include "src/llama-moe-config.h"
#include "src/llama-moe-layout.h"
#if __has_include("common/ram_tier.h")
#include "common/ram_tier.h"
#elif __has_include("../../../../../../common/ram_tier.h")
#include "../../../../../../common/ram_tier.h"
#else
#error "ram_tier.h is required"
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Unified MoE runtime memory planning defaults (decimal MB/GB; these are
// planner targets, not allocator-enforced process limits).
inline constexpr int kMoeMinBudgetMb  = 5200;
inline constexpr int kMoeDefaultBatch = 512;
inline constexpr int kMoeDefaultDraft = 3;

inline int64_t moe_byte_sum(int64_t a, int64_t b) {
    if (a < 0 || b < 0 || a > std::numeric_limits<int64_t>::max() - b) {
        throw std::overflow_error("MoE memory byte sum overflow");
    }
    return a + b;
}

inline int64_t moe_byte_product(int64_t a, int64_t b) {
    if (a < 0 || b < 0 || (b > 0 && a > std::numeric_limits<int64_t>::max() / b)) {
        throw std::overflow_error("MoE memory byte product overflow");
    }
    return a * b;
}

/// KV cache quantization format for target and draft attention/indexer layers.
enum class MoeKvType : uint8_t {
    DEFAULT = 0, // Resolve from legacy kv_q8_0 / draft_kv_q8_0 boolean (F16 or Q8_0)
    F16     = 1, // 256 B / 128 elems (2.0 B/elem)
    Q8_0    = 2, // 136 B / 128 elems (1.0625 B/elem, 4 * sizeof(block_q8_0))
    TQ4_0   = 3, //  66 B / 128 elems (0.515625 B/elem, sizeof(block_tq4_0))
    TQ3_0   = 4, //  50 B / 128 elems (0.390625 B/elem, sizeof(block_tq3_0))
    Q4_0    = 5, //  72 B / 128 elems (0.5625 B/elem, 4 * sizeof(block_q4_0))
};

/// Resolve an explicit MoeKvType, falling back to legacy F16/Q8_0 flag when DEFAULT.
inline MoeKvType moe_resolve_kv_type(MoeKvType explicit_type, bool legacy_q8_0) {
    if (explicit_type != MoeKvType::DEFAULT) {
        return explicit_type;
    }
    return legacy_q8_0 ? MoeKvType::Q8_0 : MoeKvType::F16;
}

/// True iff the KV cache quantization format requires 128-element TurboQuant alignment
/// (head_dim >= 128, head_dim % 128 == 0, non-Vulkan backend).
inline bool moe_kv_type_requires_head_dim_128(MoeKvType type) {
    return type == MoeKvType::TQ4_0 || type == MoeKvType::TQ3_0;
}

/// True iff the KV cache quantization format uses sub-F16 quantized storage.
inline bool moe_kv_type_is_quantized(MoeKvType type) {
    return type == MoeKvType::Q8_0  ||
           type == MoeKvType::Q4_0  ||
           type == MoeKvType::TQ4_0 ||
           type == MoeKvType::TQ3_0;
}

/// True iff the resolved V cache format is quantized and requires Flash Attention enabled.
inline bool moe_kv_requires_flash_attn(MoeKvType type_v) {
    return moe_kv_type_is_quantized(type_v);
}

inline const char * moe_kv_type_canonical_name(MoeKvType type) {
    switch (type) {
        case MoeKvType::F16:     return "f16";
        case MoeKvType::Q8_0:    return "q8_0";
        case MoeKvType::Q4_0:    return "q4_0";
        case MoeKvType::TQ4_0:   return "tq4_0";
        case MoeKvType::TQ3_0:   return "tq3_0";
        case MoeKvType::DEFAULT:
        default:                 return "default";
    }
}

/// Parse a single KV cache type token (case-insensitive, ASCII-trimmed).
/// Transactional: leaves `out` untouched on failure.
inline bool moe_parse_kv_type_token(const std::string & raw, MoeKvType & out) {
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    if (b >= e) {
        return false;
    }
    std::string low;
    low.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
    }
    if (low == "f16" || low == "fp16") {
        out = MoeKvType::F16;
        return true;
    }
    if (low == "q8_0" || low == "q8") {
        out = MoeKvType::Q8_0;
        return true;
    }
    if (low == "q4_0" || low == "q4") {
        out = MoeKvType::Q4_0;
        return true;
    }
    if (low == "tq4_0" || low == "tq4") {
        out = MoeKvType::TQ4_0;
        return true;
    }
    if (low == "tq3_0" || low == "tq3") {
        out = MoeKvType::TQ3_0;
        return true;
    }
    return false;
}

/// Parse either a single KV type (applied to both K and V) or a mixed K/V pair
/// (`tq4_0/tq3_0`, `tq4+tq3`, `q8_0,q4_0`, `q8_0:q4_0`, or compact aliases `k8v4`,
/// `k4v4`, `tq4_tq3`, `tq4tq3`). Transactional: never mutates `out_k`/`out_v` on failure.
inline bool moe_parse_kv_type_pair(const std::string & raw, MoeKvType & out_k, MoeKvType & out_v) {
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    if (b >= e) {
        return false;
    }
    const std::string trimmed = raw.substr(b, e - b);
    MoeKvType single = MoeKvType::DEFAULT;
    if (moe_parse_kv_type_token(trimmed, single)) {
        out_k = single;
        out_v = single;
        return true;
    }
    std::string low;
    low.reserve(trimmed.size());
    for (unsigned char c : trimmed) {
        low.push_back(static_cast<char>(std::tolower(c)));
    }
    if (low == "k8v4") {
        out_k = MoeKvType::Q8_0;
        out_v = MoeKvType::Q4_0;
        return true;
    }
    if (low == "k4v4") {
        out_k = MoeKvType::Q4_0;
        out_v = MoeKvType::Q4_0;
        return true;
    }
    if (low == "tq4_tq3" || low == "tq4tq3" || low == "tq4_0_tq3_0") {
        out_k = MoeKvType::TQ4_0;
        out_v = MoeKvType::TQ3_0;
        return true;
    }
    const size_t sep = trimmed.find_first_of("/,+:");
    if (sep == std::string::npos || sep == 0 || sep + 1 >= trimmed.size()) {
        return false;
    }
    // Reject extra delimiters to avoid silently ignoring trailing garbage.
    if (trimmed.find_first_of("/,+:", sep + 1) != std::string::npos) {
        return false;
    }
    MoeKvType parsed_k = MoeKvType::DEFAULT;
    MoeKvType parsed_v = MoeKvType::DEFAULT;
    if (!moe_parse_kv_type_token(trimmed.substr(0, sep), parsed_k) ||
        !moe_parse_kv_type_token(trimmed.substr(sep + 1), parsed_v)) {
        return false;
    }
    out_k = parsed_k;
    out_v = parsed_v;
    return true;
}

struct MoeKvTypeResolution {
    MoeKvType type_k = MoeKvType::F16;
    MoeKvType type_v = MoeKvType::F16;
    bool      invalid_k = false;
    bool      invalid_v = false;
    bool      tq_fallback = false;
    bool      ultralong_upgraded_f16 = false;
};

/// Unified KV cache type resolution + safety gates shared by MoE target, Dense Server-First,
/// and MoE draft paths:
///   - Parses explicit K/V strings (falling back per-component to `default_type` on invalid input).
///   - Gates both TQ4_0 and TQ3_0 on non-Vulkan backend AND GGUF head_dim % 128 == 0
///     (`probe_supports_tq_fn`, invoked lazily only when TQ is requested on a non-Vulkan backend);
///     falls back only unsupported TQ component(s) to F16 (`low_vmem`) or Q8_0 (normal).
///   - On >32K non-low-VMEM contexts (when `allow_ultralong_f16_upgrade` is true), upgrades F16
///     component(s) to Q8_0 while preserving validated Q4_0 / TQ4_0 / TQ3_0 / mixed types.
inline MoeKvTypeResolution moe_resolve_kv_types(
        const std::string &           cfg_k,
        const std::string &           cfg_v,
        MoeKvType                     default_type,
        int                           context_size,
        bool                          low_vmem,
        bool                          is_vulkan,
        bool                          allow_ultralong_f16_upgrade,
        const std::function<bool()> & probe_supports_tq_fn) {
    MoeKvTypeResolution res{};
    const MoeKvType safe_default = (default_type == MoeKvType::DEFAULT) ? MoeKvType::F16 : default_type;
    res.type_k = safe_default;
    res.type_v = safe_default;

    if (!cfg_k.empty()) {
        if (!moe_parse_kv_type_token(cfg_k, res.type_k)) {
            res.invalid_k = true;
            res.type_k = safe_default;
        }
    }
    if (!cfg_v.empty()) {
        if (!moe_parse_kv_type_token(cfg_v, res.type_v)) {
            res.invalid_v = true;
            res.type_v = safe_default;
        }
    }

    const bool need_tq_k = moe_kv_type_requires_head_dim_128(res.type_k);
    const bool need_tq_v = moe_kv_type_requires_head_dim_128(res.type_v);
    if (need_tq_k || need_tq_v) {
        const bool tq_ok = !is_vulkan && probe_supports_tq_fn && probe_supports_tq_fn();
        if (!tq_ok) {
            const MoeKvType fb = low_vmem ? MoeKvType::F16 : MoeKvType::Q8_0;
            if (need_tq_k) res.type_k = fb;
            if (need_tq_v) res.type_v = fb;
            res.tq_fallback = true;
        }
    }

    if (allow_ultralong_f16_upgrade && context_size > 32768 && !low_vmem) {
        if (res.type_k == MoeKvType::F16 || res.type_v == MoeKvType::F16) {
            if (res.type_k == MoeKvType::F16) res.type_k = MoeKvType::Q8_0;
            if (res.type_v == MoeKvType::F16) res.type_v = MoeKvType::Q8_0;
            res.ultralong_upgraded_f16 = true;
        }
    }
    return res;
}

/// Convenience wrapper over `moe_parse_kv_type_pair` + `moe_resolve_kv_types` for single-string
/// KV preference sources (e.g., `debug.mobiinfer.kv_type` or `kv_cache_type.pref`, which may hold
/// either a single type like `"q4_0"` / `"tq3_0"` or a mixed K/V pair like `"tq4_0/tq3_0"` / `"k8v4"`).
/// When `kv_pref` is empty, resolves from `default_type`; when non-empty and unparseable, marks
/// both `invalid_k` and `invalid_v` and falls back to `default_type`.
inline MoeKvTypeResolution moe_resolve_kv_type_pair_pref(
        const std::string &           kv_pref,
        MoeKvType                     default_type,
        int                           context_size,
        bool                          low_vmem,
        bool                          is_vulkan,
        bool                          allow_ultralong_f16_upgrade,
        const std::function<bool()> & probe_supports_tq_fn) {
    if (kv_pref.empty()) {
        return moe_resolve_kv_types(
            "", "", default_type, context_size, low_vmem, is_vulkan,
            allow_ultralong_f16_upgrade, probe_supports_tq_fn);
    }
    MoeKvType parsed_k = MoeKvType::DEFAULT;
    MoeKvType parsed_v = MoeKvType::DEFAULT;
    if (moe_parse_kv_type_pair(kv_pref, parsed_k, parsed_v)) {
        return moe_resolve_kv_types(
            moe_kv_type_canonical_name(parsed_k),
            moe_kv_type_canonical_name(parsed_v),
            default_type, context_size, low_vmem, is_vulkan,
            allow_ultralong_f16_upgrade, probe_supports_tq_fn);
    }
    MoeKvTypeResolution res = moe_resolve_kv_types(
        "", "", default_type, context_size, low_vmem, is_vulkan,
        allow_ultralong_f16_upgrade, probe_supports_tq_fn);
    res.invalid_k = true;
    res.invalid_v = true;
    return res;
}

/// Exact storage bytes per 128 elements for a KV cache quantization type.
inline int64_t moe_kv_bytes_per_128_elems(MoeKvType type) {
    switch (type) {
        case MoeKvType::TQ3_0: return 50LL;
        case MoeKvType::TQ4_0: return 66LL;
        case MoeKvType::Q4_0:  return 72LL;
        case MoeKvType::Q8_0:  return 136LL;
        case MoeKvType::F16:
        case MoeKvType::DEFAULT:
        default:               return 256LL;
    }
}

/// Per-layer K+V bytes/token for target or draft attention (512-dim standard, 256-dim MiniCPM5).
inline int64_t moe_kv_attn_layer_bpt(bool is_minicpm5, MoeKvType type_k, MoeKvType type_v) {
    const int64_t chunks_per_dim = is_minicpm5 ? 2LL : 4LL;
    return chunks_per_dim * (moe_kv_bytes_per_128_elems(type_k) + moe_kv_bytes_per_128_elems(type_v));
}

/// Per-layer Qwen4 QSA indexer side-cache bytes/token (one 128-element K head).
inline int64_t moe_kv_qwen4_idx_layer_bpt(MoeKvType type_k) {
    return moe_kv_bytes_per_128_elems(type_k);
}

// Physical probe of an on-disk MoE bundle + device RAM used by moe_plan_memory()
// to derive the decode cache window, prefetch depth, ubatch/batch, and chunk-paging
// geometry from one unified formula across all models (Qwen4, Qwen3.5, MiniCPM-4.7,
// Sage-A1.5, Qwen3-30B) and quantizations (Q2_K, Q3_K, Q3_K_M, Q4_0, Q4_K_M).
struct MoeMemoryProbe {
    int budget_mb = 10200;               // Slider / device budget (min 5200 MB; 3800 MB when low_ram_slimming is enabled)
    int context_size = 4096;             // Target KV context length
    int64_t phys_ram_bytes = 0;          // Device physical RAM in bytes (0 = unknown)
    int n_active_layers = 40;            // Active MoE layers allocated in decode window
    int n_attention_layers = -1;         // Optional explicit full-attention layer count (-1 = derive from n_active_layers/is_hybrid_gdn)
    int n_expert = 256;                  // Experts per layer (from manifest.json)
    int n_expert_used = 8;               // Top-k experts per token (from manifest.json)
    int64_t total_expert_bytes = 0;      // Sum of active layer_NNN.bin bytes (0 = fallback)
    int64_t layer0_bytes = 0;            // Single expert layer file size (0 = derive/fallback)
    llama_moe::expert_layout layout;     // Optional per-(family, device, quant) physical bank grouping
    int64_t dense_bytes = 0;             // Main GGUF bytes (if >= 4 GB, experts/PLE are embedded and skipped)
    int64_t resident_dense_bytes = 0;    // Exact resident non-PLE, non-external-expert GGUF tensor bytes (0 = use dense_bytes heuristic)
    int64_t draft_bytes = 0;             // Speculative draft GGUF bytes (0 if none)
    int64_t mmproj_bytes = 0;            // Vision projector GGUF bytes (0 if none)
    int draft_n_max = 0;                 // Speculative draft length (0 if no draft)
    bool is_qwen4 = false;               // Qwen4 uses bounded RS ring + wider prefill ubatch on Q2_K
    bool auto_minicpm_o55_prefill = false; // Packed MiniCPM-o 5.5 text profile with automatic geometry
    int min_phase_reuse_group_layers = 0;  // Smallest group eligible for automatic two-bank overlap
    bool is_minicpm5 = false;            // MiniCPM5-15B-A2.5B: 28 full-attn layers (1 dense + 27 MoE), 2x128=256 KV dim, no GDN
    bool is_hybrid_gdn = true;           // True for 75% GDN + 25% full-attn hybrids (Qwen4/Qwen3.5/MiniCPM-4.7); false for all-attn (Qwen3-30B/MiniCPM5)
    bool kv_q8_0 = false;                // True when target KV cache uses native Hexagon Q8_0 (or other quantized) KV
    MoeKvType kv_type_k = MoeKvType::DEFAULT; // Optional explicit target K cache quant (DEFAULT -> kv_q8_0)
    MoeKvType kv_type_v = MoeKvType::DEFAULT; // Optional explicit target V cache quant (DEFAULT -> kv_q8_0)
    bool kv_paged = false;               // True when on-demand paged KV cache allocation is active
    bool kv_streaming = false;           // True when upfront Flash KV streaming (3/10 FA layers resident) is active
    bool draft_swa = false;              // True when draft uses fixed-window SWA KV (e.g. Qwen4 DFlash2)
    int  draft_n_swa = 0;                // Effective draft SWA window in tokens (0 = non-SWA or legacy narrow SWA)
    bool draft_kv_q8_0 = false;          // True when draft KV cache uses native Hexagon Q8_0 quantization
    MoeKvType draft_kv_type_k = MoeKvType::DEFAULT; // Optional explicit draft K cache quant (DEFAULT -> draft_kv_q8_0)
    MoeKvType draft_kv_type_v = MoeKvType::DEFAULT; // Optional explicit draft V cache quant (DEFAULT -> draft_kv_q8_0)
    bool draft_zero_kv = false;          // True for zero-KV drafts (DRAFT_DSPINE / DRAFT_MTP) that allocate no draft KV cache
    bool eager_mmproj = false;           // True when mmproj is loaded upfront; false = deferred until image
    bool phase_reuse = true;             // Prefill bank overlaps decode pool when chunk_paging is off
    bool chunk_paging = false;           // Elastic chunk paging (dedicated bank + K-aligned window)
    bool shared_pf_dec_pool = false;     // Design A+: zero-copy shared prefill/decode pool + reclaimable delta chunks
    bool low_vmem = false;               // Hexagon v73 or older (32-bit HAP_mmap ceiling)
    bool low_ram_slimming = false;       // 100%-lossless low-RAM slimming (u16 elastic compute, compact draft/sched/vocab, 4K paged KV)
    bool ddtree_enabled = false;         // Tree-verify speculative decoding (disables linear deferred-commit GDN)
    int requested_bank = 0;              // Optional explicit prefill bank slot count override (0 = default 256)
    int requested_ubatch = 0;            // Optional explicit ubatch override (0 = auto)

    int attention_layers() const {
        if (n_attention_layers >= 0) {
            return n_attention_layers;
        }
        const int n = !layout.layer_bytes.empty()
            ? (int) layout.layer_bytes.size()
            : (n_active_layers > 0 ? n_active_layers : (is_minicpm5 ? 27 : 40));
        if (is_minicpm5) {
            // MiniCPM5-15B-A2.5B has 1 leading dense attention layer (blk.0)
            // plus n routed MoE full-attention layers (27 -> 28 total).
            return n + 1;
        }
        return is_hybrid_gdn ? std::max(1, n / 4) : n;
    }
};

// Auto-enable native Hexagon Q8_0 target KV quantization at >= 8K context (8K-1M),
// and at >= 4K for MiniCPM5 (28 full-attention layers with no GDN, where 4K-8K F16 KV
// is 112-224 MiB vs 59.5-119 MiB Q8_0).
// Hexagon HTP FLASH_ATTN_EXT (both HMX & HVX for DK=DV=128), SET_ROWS, GET_ROWS, and
// HADAMARD natively accelerate Q8_0 KV (-46.9% KV RAM and ~2x lower KV read bandwidth).
inline bool moe_should_use_q8_kv(int context_size, bool low_vmem, bool is_minicpm5 = false) {
    if (low_vmem) {
        return false;
    }
    if (is_minicpm5 && context_size >= 4096) {
        return true;
    }
    return context_size >= 8192;
}

// Minimum effective SWA window (and context length) for auto-enabling Hadamard-rotated
// Q8_0 draft KV on SWA drafts. Narrow SWA drafts (<= 4096, ~10-20 MiB) stay F16; wide SWA
// drafts (>= 8192, e.g. 8192/256 DFlash2: 40.0 -> 21.25 MiB, -46.9% RAM & KV bandwidth)
// auto-enable Q8_0 when target KV is Q8_0 on non-low-VMEM devices.
inline constexpr int kWideSwaQ8DraftKvThreshold = 8192;

// Auto-enable native Hexagon Hadamard-rotated Q8_0 draft KV quantization when target KV
// uses Q8_0 on non-low-VMEM devices:
//   - Non-SWA DSpark/DFlash drafts (n_swa == 0): at >= 4K context (saves 46.9% RAM & BW:
//     5,120 -> 2,720 B/tok for MiniCPM5 DSpark: 20 -> 10.6 MiB at 4K, 40 -> 21.3 MiB at 8K).
//   - Wide-SWA drafts (draft_n_swa >= 8192): at >= 8K context (effective draft KV span >= 8192:
//     40.0 -> 21.25 MiB at 8192, -46.9% RAM & KV bandwidth, 100% lossless target outputs).
//   - Narrow-SWA drafts (0 < draft_n_swa < 8192, or legacy draft_swa with draft_n_swa == 0):
//     stay F16 (~10-20 MiB) unless explicitly overridden.
inline bool moe_should_use_q8_draft_kv(
        int  context_size,
        bool draft_swa,
        bool low_vmem,
        bool target_kv_q8_0,
        int  draft_n_swa = 0) {
    if (low_vmem || !target_kv_q8_0) {
        return false;
    }
    if (draft_swa || draft_n_swa > 0) {
        return draft_n_swa >= kWideSwaQ8DraftKvThreshold &&
               context_size >= kWideSwaQ8DraftKvThreshold;
    }
    return context_size >= 4096;
}

// Auto-enable on-demand paged KV cache above 4K context (8K / 16K / 32K / 64K / 128K / 256K / 512K / 1M) on
// non-low-VMEM devices so users who pick long context don't pay full KV RAM upfront on short chats.
// Default geometry: 256-token pages with 2 initial resident pages (512 tokens) up to 128K;
// above 128K (streaming KV tier, up to 1M), 16K-token pages with 1 initial page avoid hundreds of reallocs.
inline constexpr uint32_t kDefaultKvPageSize              = 256u;
inline constexpr uint32_t kDefaultKvPagedInitPages        = 2u;
inline constexpr uint32_t kStreamingKvPageSize            = 16384u;
inline constexpr uint32_t kStreamingKvInitPages           = 1u;

inline constexpr int      kMaxHybridLongContextSize       = 32768;
inline constexpr int      kMaxQwen35ContextSize           = 131072;
inline constexpr int      kUltraLongStreamingCtxThreshold = 131072;
inline constexpr int      kMaxQwen4Streaming12GbCtxSize   = 262144;
inline constexpr int      kMaxQwen4ContextSize            = 1048576;
inline constexpr int      kDefaultContextSize             = 16384;
inline constexpr int      kMaxLowVmemHybridContextSize    = 32768;
inline constexpr int      kMaxLowVmemAttnContextSize      = 16384;
inline constexpr int      kMaxLowVmemAttnLowRamCtxSize    = 8192;
inline constexpr int kLowRamSlimmingMinMb       = 3800;
inline constexpr int kLowRamSlimmingMaxBudgetMb = 7500;
inline constexpr int kLowRamElasticComputeCap   = 16;
inline constexpr int kNonpaged16gSweetSpotMaxMb = 8400;

// Coarse picker guard shared with VisionPrewarmPolicy. The actual load must
// meet the projector-specific watermark for the chosen device on each attempt.
inline constexpr int32_t kVisionPrewarmMinAvailMiB = 1024;

inline int32_t moe_mmproj_low_watermark_mib(int32_t projector_mib, bool cpu_headroom) {
    return cpu_headroom
        ? std::max<int32_t>(2048, projector_mib * 2 + 1024)
        : std::max<int32_t>(1856, projector_mib + 1408);
}

template<typename ReadAvailable, typename ReclaimGrowth>
inline bool moe_can_prewarm_mmproj(int32_t low_mib, bool can_reclaim,
                                   ReadAvailable read_available, ReclaimGrowth reclaim_growth) {
    const int64_t available = read_available();
    if (available >= low_mib) {
        return true;
    }
    if (available < kVisionPrewarmMinAvailMiB || !can_reclaim) {
        return false;
    }
    // A release may be partial, delayed or consumed by the picker. Only a
    // fresh MemAvailable reading can admit a speculative load.
    reclaim_growth(low_mib);
    return read_available() >= low_mib;
}

// Without chunk paging, the dynamic expert window is backed at startup.
// On < 14 GB devices (or unknown phys_ram_bytes == 0), target 2 GiB of system
// headroom plus 512 MiB of startup scratch, subject to the 3.8 GB planner floor.
// On 16 GB-tier devices ([14 GB, 20 GB), e.g. 16 GB SM8750 dual-HTP where
// chunk_paging is off), reserve ~1.8 GiB of MemAvailable headroom and cap
// startup at 8400 MB so healthy 16 GB devices clear the 8000 MB Q2_K/HQ2
// ubatch=256/batch=512 (banks=1) gate and reach W >= 128 while staying ~1.0 GB
// below the legacy >= 9.4 GB ZRAM-storm range; tighter MemAvailable still backs
// off smoothly via (available_mib - 1800 MiB). On >= 20 GB (24 GB+) devices,
// keep the full requested ceiling uncapped AND preserve the conservative
// 2560 MiB reserve. An unreadable MemAvailable must not turn a virtual ceiling
// into an eager allocation. Android reports MiB here, the UI uses MB.
inline int moe_nonpaged_startup_budget_mb(
        int requested_mb, int64_t available_mib, int64_t phys_ram_bytes = 0) {
    const bool is_16g_tier = phys_ram_bytes >= static_cast<int64_t>(mobiinfer::kRamTier16GbBytes) &&
                             phys_ram_bytes < static_cast<int64_t>(mobiinfer::kRamTier24GbBytes);
    const int64_t reserve_mib = is_16g_tier ? 1800LL : (2048LL + 512LL);
    const int cap_mb = is_16g_tier ? std::min(requested_mb, kNonpaged16gSweetSpotMaxMb) : requested_mb;
    constexpr int64_t mib = 1024 * 1024;
    if (available_mib < 0) {
        return std::min(requested_mb, kLowRamSlimmingMinMb);
    }
    // Bound the conversion even for an invalid sample. One MiB exceeds one MB.
    if (available_mib - reserve_mib >= cap_mb) {
        return cap_mb;
    }
    const int64_t usable_mib = std::max<int64_t>(0, available_mib - reserve_mib);
    const int64_t usable_mb = usable_mib * mib / 1000000;
    return (int) std::min<int64_t>(cap_mb, std::max<int64_t>(kLowRamSlimmingMinMb, usable_mb));
}

inline bool moe_should_use_streaming_kv(int context_size, bool is_qwen4, bool low_vmem = false) {
    return !low_vmem && is_qwen4 && context_size > kUltraLongStreamingCtxThreshold;
}

// Clamp requested context length to safe architecture + device-RAM ceilings:
// - low_vmem (Hexagon v73/v75, 32-bit HAP_mmap window, non-paged F16 KV):
//   - Hybrid GDN models (Qwen4 / Qwen3.5, 10 full-attn layers, ~20 KiB/tok F16 KV): 32K (~640 MiB KV)
//   - All-attention / other MoE models (e.g., MiniCPM5): 16K on >= 12 GB (~448 MiB KV), 8K on < 12 GB
// - non-low_vmem:
//   - non-Qwen4/non-Qwen3.5/non-MiniCPM5 models: 32K
//   - Qwen3.5 & MiniCPM5-15B-A2.5B: 128K
//   - Qwen4: up to 1M (1,048,576) on >= 16 GB devices, 256K on 12 GB devices, 128K on < 12 GB devices
inline int moe_clamp_context_size(
        int     requested_ctx,
        bool    is_qwen4,
        bool    is_qwen35,
        bool    low_vmem,
        int64_t phys_ram_bytes = 0,
        bool    is_minicpm5 = false) {
    const int ctx = requested_ctx > 0 ? requested_ctx : kDefaultContextSize;
    if (low_vmem) {
        if (is_qwen4 || is_qwen35) {
            return std::min(ctx, kMaxLowVmemHybridContextSize);
        }
        const int attn_cap = (phys_ram_bytes > 0 && phys_ram_bytes < static_cast<int64_t>(mobiinfer::kRamTier12GbBytes))
            ? kMaxLowVmemAttnLowRamCtxSize
            : kMaxLowVmemAttnContextSize;
        return std::min(ctx, attn_cap);
    }
    if (!is_qwen4 && !is_qwen35 && !is_minicpm5) {
        return std::min(ctx, kMaxHybridLongContextSize);
    }
    if (!is_qwen4) {
        return std::min(ctx, kMaxQwen35ContextSize);
    }
    int cap = kMaxQwen4ContextSize;
    if (phys_ram_bytes > 0) {
        if (phys_ram_bytes < static_cast<int64_t>(mobiinfer::kRamTier12GbBytes)) {
            cap = kMaxQwen35ContextSize;
        } else if (phys_ram_bytes < static_cast<int64_t>(mobiinfer::kRamTier16GbBytes)) {
            cap = kMaxQwen4Streaming12GbCtxSize;
        }
    }
    return std::min(ctx, cap);
}

inline bool moe_should_use_paged_kv(int context_size, bool low_vmem = false, int budget_mb = 0) {
    if (low_vmem) {
        return false;
    }
    if (context_size > 4096) {
        return true;
    }
    return budget_mb > 0 && budget_mb <= kLowRamSlimmingMaxBudgetMb && context_size >= 2048;
}

struct KvPagedPolicy {
    bool     enabled    = false;
    uint32_t page_size  = 0;
    uint32_t init_pages = 0;
};

inline KvPagedPolicy moe_resolve_kv_paged_policy(
        int          context_size,
        bool         has_cfg_kv_paged = false,
        bool         cfg_kv_paged = false,
        uint32_t     cfg_kv_page_size = 0,
        uint32_t     cfg_kv_paged_init_pages = 0,
        const char * env_kv_paged = nullptr,
        const char * env_kv_page_size = nullptr,
        const char * env_kv_paged_init_pages = nullptr,
        bool         low_vmem = false,
        int          budget_mb = 0) {
    KvPagedPolicy out{};
    bool enabled = has_cfg_kv_paged ? cfg_kv_paged : moe_should_use_paged_kv(context_size, low_vmem, budget_mb);

    if (env_kv_paged && *env_kv_paged) {
        if ((env_kv_paged[0] == '0' && env_kv_paged[1] == '\0') ||
            std::strcmp(env_kv_paged, "false") == 0 || std::strcmp(env_kv_paged, "FALSE") == 0 ||
            std::strcmp(env_kv_paged, "off") == 0   || std::strcmp(env_kv_paged, "OFF") == 0 ||
            std::strcmp(env_kv_paged, "no") == 0    || std::strcmp(env_kv_paged, "NO") == 0) {
            enabled = false;
        } else if (std::strcmp(env_kv_paged, "true") == 0 || std::strcmp(env_kv_paged, "TRUE") == 0 ||
                   std::strcmp(env_kv_paged, "on") == 0   || std::strcmp(env_kv_paged, "ON") == 0 ||
                   std::strcmp(env_kv_paged, "yes") == 0  || std::strcmp(env_kv_paged, "YES") == 0) {
            enabled = true;
        } else {
            errno = 0;
            char * end = nullptr;
            const long v = std::strtol(env_kv_paged, &end, 10);
            enabled = (errno == 0 && end != env_kv_paged && v != 0);
        }
    }

    // Hard safety gates:
    // - Low-VMEM (Hexagon v73 and older) devices never enable paged KV.
    // - Ultra-long contexts (>32K) always force paged KV so cold start never reserves
    //   0.77-1.53 GiB of contiguous KV RAM upfront (cannot be bypassed by config/env).
    if (low_vmem) {
        enabled = false;
    } else if (context_size > 32768) {
        enabled = true;
    }

    auto parse_pos_u32 = [](const char * s) -> uint32_t {
        if (!s || !*s) {
            return 0u;
        }
        errno = 0;
        char * end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (errno != 0 || end == s || v <= 0 || v > (long long) std::numeric_limits<uint32_t>::max()) {
            return 0u;
        }
        return (uint32_t) v;
    };

    out.enabled = enabled;
    if (enabled) {
        const uint32_t env_ps = parse_pos_u32(env_kv_page_size);
        const uint32_t env_ip = parse_pos_u32(env_kv_paged_init_pages);
        const bool streaming_tier = context_size > kUltraLongStreamingCtxThreshold;
        const uint32_t default_ps = streaming_tier ? kStreamingKvPageSize : kDefaultKvPageSize;
        const uint32_t default_ip = streaming_tier ? kStreamingKvInitPages : kDefaultKvPagedInitPages;
        out.page_size  = cfg_kv_page_size > 0        ? cfg_kv_page_size        : (env_ps > 0 ? env_ps : default_ps);
        out.init_pages = cfg_kv_paged_init_pages > 0 ? cfg_kv_paged_init_pages : (env_ip > 0 ? env_ip : default_ip);
    }
    return out;
}

// Exact per-token KV cache bytes (target attention + Qwen4 QSA indexer + draft).
// Hybrid GDN models (Qwen4, Qwen3.5, MiniCPM-4.7, Sage) have 75% GDN layers with
// fixed recurrent state and only n_layers/4 (10) full-attention layers, so KV scales
// at just 20 KiB/tok (F16), 10.625 KiB/tok (Q8_0), or 5.15625 KiB/tok (TQ4_0) for target attention.
inline int64_t moe_kv_bytes_per_token(
        const MoeMemoryProbe & probe,
        MoeKvType target_k,
        MoeKvType target_v,
        MoeKvType draft_k = MoeKvType::F16,
        MoeKvType draft_v = MoeKvType::F16) {
    const int n_attn_layers = probe.attention_layers();
    const int64_t attn_bpt_per_layer = moe_kv_attn_layer_bpt(probe.is_minicpm5, target_k, target_v);
    int64_t bpt = (int64_t) n_attn_layers * attn_bpt_per_layer;
    // Qwen4 hybrid indexer side-cache (llama_memory_hybrid_idx): 1 head per full-attn layer
    // K-only; llama_memory_hybrid_idx sets both V dimensions to zero.
    if (probe.is_qwen4) {
        bpt += (int64_t) n_attn_layers * moe_kv_qwen4_idx_layer_bpt(target_k);
    }
    // Speculative draft (DFlash2/DSpark, up to 5 layers).
    // Zero-KV drafts (DRAFT_DSPINE / DRAFT_MTP) allocate no draft KV cache.
    if (probe.draft_n_max > 0 && !probe.draft_zero_kv) {
        bpt += 5LL * moe_kv_attn_layer_bpt(probe.is_minicpm5, draft_k, draft_v);
    }
    return bpt;
}

inline int64_t moe_kv_bytes_per_token(const MoeMemoryProbe & probe) {
    return moe_kv_bytes_per_token(
        probe,
        moe_resolve_kv_type(probe.kv_type_k, probe.kv_q8_0),
        moe_resolve_kv_type(probe.kv_type_v, probe.kv_q8_0),
        moe_resolve_kv_type(probe.draft_kv_type_k, probe.draft_kv_q8_0),
        moe_resolve_kv_type(probe.draft_kv_type_v, probe.draft_kv_q8_0));
}

inline int64_t moe_kv_bytes_per_token(
        const MoeMemoryProbe & probe,
        bool target_q8_0,
        bool draft_q8_0 = false) {
    const MoeKvType tgt = target_q8_0 ? MoeKvType::Q8_0 : MoeKvType::F16;
    const MoeKvType dft = draft_q8_0  ? MoeKvType::Q8_0 : MoeKvType::F16;
    return moe_kv_bytes_per_token(probe, tgt, tgt, dft, dft);
}

struct MoeChunkGeometry {
    int k = 0;            // Number of chunks per layer (0 = chunk_paging cannot fit)
    int chunk_slots = 0;  // Slots per chunk (8..64)
    int base_chunks = 0;  // Minimum pinned chunks per layer (< k)
    int total_slots = 0;  // Aligned total window width (k * chunk_slots)
};

struct MoeMemoryPlan {
    int budget_mb = 0;
    int bank = 256;
    int batch = 512;
    int ubatch = 128;
    int prefill_banks = 1;
    int prefetch = 0;
    int cache_slots = 8;
    int total_slots = 8;
    int verify_rows = 1;
    int n_expert = 256;
    int n_expert_used = 8;
    int n_active_layers = 40;
    int64_t slot_bytes = 0;
    int64_t bank_bytes = 0;              // Prefill bank / stub+delta peak charge
    int64_t fixed_bytes = 0;
    int64_t extra_ctx_bytes = 0;
    int64_t pool_bytes = 0;
    int64_t estimated_bytes = 0;
    int64_t decode_estimated_bytes = 0;  // Steady-state Decode RAM (reclaimable prefill delta released)
    int prefill_delta_slots = 0;         // Worst-case missing experts per layer during Prefill (0 = legacy full bank)
    int64_t prefill_delta_bytes = 0;     // Peak temporary Prefill delta staging bytes (0 during Decode)
    bool kv_q8_0 = false;
    bool draft_kv_q8_0 = false;
    MoeKvType kv_type_k = MoeKvType::F16;
    MoeKvType kv_type_v = MoeKvType::F16;
    MoeKvType draft_kv_type_k = MoeKvType::F16;
    MoeKvType draft_kv_type_v = MoeKvType::F16;
    bool kv_streaming = false;
    bool phase_reuse = true;
    bool shared_pf_dec_pool = false;
    int elastic_compute_cap = 0;         // Resident HTP compute cap (0 = disabled, 16 = low-RAM slimming, 256 = wide u1024)
    MoeChunkGeometry chunk{};
    int budget_chunks = 0;               // Physical cap for a nonuniform virtual window (0 = uniform)
};

// Report a validated, uniform static window using the low-VMEM planner's
// fixed baseline. The model normalizes prefetch against the selected bank.
// Saturate diagnostic byte counts so logging cannot reject an override.
struct MoeWindowEstimate {
    int prefetch;
    int64_t pool_bytes;
    int64_t estimated_bytes;
    int64_t decode_estimated_bytes;
};

inline MoeWindowEstimate moe_low_vmem_window_estimate(
        const MoeMemoryPlan & plan, int cache_slots, int requested_prefetch, int bank) {
    const int prefetch = llama_moe::config::normalize_prefetch_depth(bank, requested_prefetch);
    const int64_t width = int64_t(cache_slots) + prefetch;
    constexpr int64_t limit = std::numeric_limits<int64_t>::max();
    const int64_t pool = width > 0 && plan.slot_bytes > limit / width ? limit : width * plan.slot_bytes;
    const int64_t total = pool > limit - plan.fixed_bytes ? limit : plan.fixed_bytes + pool;
    return {prefetch, pool, total, total};
}

// Select a safe chunk_paging geometry (K, chunk_slots) that divides window_width,
// satisfies MUL_MAT_ID_SLAB_NX fusion (K <= 4 preferred -> 2*K + 2 <= HTP_OP_MAX_INPUTS=10),
// keeps chunk_slots in [8, 64], and leaves at least 1 shrinkable growth chunk
// beyond need_base = min(verify_rows * n_expert_used, n_expert) + prefetch.
inline MoeChunkGeometry moe_select_chunk_geometry(
        int total_w, int prefetch, int verify_rows, int n_expert_used, int n_expert) {
    MoeChunkGeometry best{};
    const int eff_used = n_expert_used > 0 ? n_expert_used : 8;
    const int eff_expert = n_expert > 0 ? n_expert : 256;
    const int min_cache = std::min(eff_expert, std::max(8, eff_used));
    const int eff_rows = std::clamp(verify_rows, 1, 8);
    const int need_base = std::min(eff_rows * eff_used, eff_expert) + std::max(0, prefetch);
    static constexpr int kFusedCandidates[] = {4, 3, 2};
    for (int k : kFusedCandidates) {
        const int cs = total_w / k;
        if (cs < min_cache || cs > 64) {
            continue;
        }
        const int adj_w = k * cs;
        if (adj_w - prefetch < min_cache) {
            continue;
        }
        const int base_c = (need_base + cs - 1) / cs;
        if (base_c < k) {
            best.k = k;
            best.chunk_slots = cs;
            best.base_chunks = base_c;
            best.total_slots = adj_w;
            return best;
        }
    }
    // Full-resident window (total_w >= eff_expert, prefetch == 0): when all chunks are
    // resident, full_resident_identity bypasses per-row window capacity completely; prefer
    // K <= 4 fused SLAB_NX with base_chunks = k - 1 (leaving 1 shrinkable growth chunk, and
    // letting resolve_live_union_rows clamp shrunk non-FRID fallback) over dropping to K > 4.
    if (total_w >= eff_expert && prefetch <= 0) {
        for (int k : kFusedCandidates) {
            const int cs = total_w / k;
            if (cs < min_cache || cs > 64 || k * cs != total_w) {
                continue;
            }
            if ((k - 1) * cs >= min_cache) {
                best.k = k;
                best.chunk_slots = cs;
                best.base_chunks = k - 1;
                best.total_slots = total_w;
                return best;
            }
        }
    }
    static constexpr int kFallbackCandidates[] = {6, 5};
    for (int k : kFallbackCandidates) {
        const int cs = total_w / k;
        if (cs < min_cache || cs > 64) {
            continue;
        }
        const int adj_w = k * cs;
        if (adj_w - prefetch < min_cache) {
            continue;
        }
        const int base_c = (need_base + cs - 1) / cs;
        if (base_c < k) {
            best.k = k;
            best.chunk_slots = cs;
            best.base_chunks = base_c;
            best.total_slots = adj_w;
            return best;
        }
    }
    return best;
}

// Over-provisioned virtual chunk geometry (K=4, keeping MUL_MAT_ID_SLAB_NX fused)
// paired with an exact physical resident chunk budget <= n_layers * phys_avg_w.
// Unallocated chunks consume zero RAM and zero DSP mappings. Using a balanced
// ~1.22x virtual ceiling guarantees every layer keeps a 3-chunk floor (120-156
// slots, avoiding cold-layer cache starvation) while lifting the 8-18 hottest
// high-entropy layers (L00-L04, L39, etc.) to 4 chunks (160-208 slots) within
// the exact same physical RAM budget.
inline MoeChunkGeometry moe_select_nonuniform_chunk_geometry(
        int phys_avg_w, int prefetch, int verify_rows, int n_expert_used,
        int n_expert, int n_layers, int & out_budget_chunks) {
    out_budget_chunks = 0;
    MoeChunkGeometry best{};
    const int eff_used = n_expert_used > 0 ? n_expert_used : 8;
    const int eff_expert = n_expert > 0 ? n_expert : 256;
    const int eff_rows = std::clamp(verify_rows, 1, 8);
    const int eff_layers = n_layers > 0 ? n_layers : 40;
    if (eff_expert < 128 || phys_avg_w < 112 || phys_avg_w > 200) {
        return best;
    }
    const int need_base = std::min(eff_rows * eff_used, eff_expert) + std::max(0, prefetch);
    const int max_cs = std::min(64, eff_expert / 4);
    const int total_phys_slots = eff_layers * phys_avg_w;
    // Pick the largest 4-slot-aligned chunk size around ~1.22x phys_avg_w/4 that
    // guarantees a 3-chunk floor for all layers plus >= 6 hot 4-chunk layers,
    // while keeping base_chunks <= 2 (so elastic shrink still has >= 1-2 reclaimable chunks).
    int target_cs = (((phys_avg_w * 124) / 400 + 2) / 4) * 4;
    target_cs = std::clamp(target_cs, 32, max_cs);
    for (int cs = target_cs; cs >= 32; cs -= 4) {
        if (4 * cs <= phys_avg_w) {
            break;
        }
        const int base_c = (need_base + cs - 1) / cs;
        if (base_c > 2) {
            continue;
        }
        const int budget_chunks = total_phys_slots / cs;
        if (budget_chunks >= 3 * eff_layers + 6 && budget_chunks < 4 * eff_layers) {
            best.k = 4;
            best.chunk_slots = cs;
            best.base_chunks = base_c;
            best.total_slots = 4 * cs;
            out_budget_chunks = budget_chunks;
            return best;
        }
    }
    return best;
}

inline int64_t moe_prefill_delta_bytes(int missing, int chunk_slots, int64_t expert_bytes, int banks) {
    if (missing <= 0 || chunk_slots <= 0) {
        throw std::invalid_argument("invalid MoE delta geometry");
    }
    const int64_t slots = ((int64_t(missing) + chunk_slots - 1) / chunk_slots) * chunk_slots;
    return moe_byte_product(slots, moe_byte_product(expert_bytes, banks));
}

// A count cap permits any layer to receive its growth chunks. Charge the most
// expensive legal assignment, including the minimum backing on every layer.
inline int64_t moe_nonuniform_pool_bytes(
        const MoeMemoryProbe & probe,
        const MoeChunkGeometry & geom,
        int chunks) {
    const int n = int(probe.layout.layer_bytes.size());
    if (n <= 0 || geom.k <= 0 || geom.chunk_slots <= 0 || geom.base_chunks < 0 || geom.base_chunks >= geom.k ||
            chunks < int64_t(n) * geom.base_chunks || chunks > int64_t(n) * geom.k) {
        throw std::invalid_argument("invalid nonuniform MoE chunk budget");
    }
    std::vector<int64_t> costs;
    costs.reserve((size_t) n);
    int64_t total = 0;
    for (const auto & layer : probe.layout.layer_bytes) {
        const int64_t cost = moe_byte_product(geom.chunk_slots, layer.second);
        total = moe_byte_sum(total, moe_byte_product(geom.base_chunks, cost));
        costs.push_back(cost);
    }
    std::sort(costs.begin(), costs.end(), std::greater<int64_t>());
    int growth = chunks - n * geom.base_chunks;
    for (const auto cost : costs) {
        const int count = std::min(growth, geom.k - geom.base_chunks);
        total = moe_byte_sum(total, moe_byte_product(count, cost));
        growth -= count;
    }
    return total;
}

namespace mobiinfer {
// Runtime publication and profile admission use the same geometry and byte cap.
inline MoeChunkGeometry plan_moe_chunks(
        const MoeMemoryProbe & probe, int width, int prefetch,
        int rows, bool nonuniform, int & chunks) {
    chunks = 0;
    if (nonuniform) {
        const int eff_layers = !probe.layout.layer_bytes.empty()
            ? (int) probe.layout.layer_bytes.size()
            : probe.n_active_layers;
        auto geom = moe_select_nonuniform_chunk_geometry(
            width, prefetch, rows, probe.n_expert_used,
            probe.n_expert, eff_layers, chunks);
        if (chunks > 0 && !probe.layout.layer_bytes.empty() && probe.layout.slot_bytes > 0) {
            const int64_t budget = moe_byte_product(width, probe.layout.slot_bytes);
            const int minimum = 3 * eff_layers + 6;
            while (chunks >= minimum && moe_nonuniform_pool_bytes(probe, geom, chunks) > budget) {
                --chunks;
            }
            if (chunks < minimum) {
                chunks = 0;
            }
        }
        if (chunks > 0) {
            return geom;
        }
    }
    return moe_select_chunk_geometry(width, prefetch, rows, probe.n_expert_used, probe.n_expert);
}
} // namespace mobiinfer

// Decide whether a GGUF tensor contributes to resident host/NPU dense weight memory
// when an external MoE expert bundle is attached:
//   - `per_layer_token_embd` is demand-paged via mmap on disk (not resident).
//   - `*_exps.weight` tensors are virtualized to 1-2 stub slots when external experts exist.
//   - Trailing `blk.<L>.*` layers with `L >= effective_layers` (e.g. MTP nextn layers)
//     are ignored during model loading.
inline bool moe_should_count_resident_dense_tensor(
        const char * name, bool has_external_experts, int effective_layers = -1) {
    if (!name || name[0] == '\0') {
        return false;
    }
    if (std::strstr(name, "per_layer_token_embd") != nullptr) {
        return false;
    }
    if (has_external_experts && std::strstr(name, "_exps.weight") != nullptr) {
        return false;
    }
    if (effective_layers > 0 && std::strncmp(name, "blk.", 4) == 0) {
        const char * p = name + 4;
        if (*p >= '0' && *p <= '9') {
            int layer = 0;
            while (*p >= '0' && *p <= '9') {
                if (layer < 100000) {
                    layer = layer * 10 + (*p - '0');
                }
                ++p;
            }
            if (*p == '.' && layer >= effective_layers) {
                return false;
            }
        }
    }
    return true;
}

inline int moe_prefetch_for_window(int total_w) {
    if (total_w >= 172) return 16;
    if (total_w >= 120) return 12;
    if (total_w >= 64)  return 8;
    return 0;
}

inline MoeMemoryPlan moe_plan_memory(const MoeMemoryProbe & probe) {
    const bool allow_low_floor = probe.low_ram_slimming || probe.low_vmem;
    const int min_budget_mb = allow_low_floor
        ? kLowRamSlimmingMinMb
        : kMoeMinBudgetMb;
    if (probe.budget_mb < min_budget_mb) {
        throw std::invalid_argument(allow_low_floor
            ? "MoE memory budget must be at least 3800 MB"
            : "MoE memory budget must be at least 5200 MB");
    }

    constexpr int64_t kMiB = 1024LL * 1024LL;
    constexpr int64_t kLegacyLayerBytes = 384LL * kMiB; // 402,653,184 B (Q3 fallback)

    const bool has_layout = !probe.layout.groups.empty();
    if (has_layout) {
        if (probe.layout.slot_bytes <= 0 || probe.layout.delta_stride <= 0 ||
            probe.layout.layer_bytes.empty() ||
            probe.layout.layer_bytes.size() > (size_t) std::numeric_limits<int>::max()) {
            throw std::invalid_argument("incomplete MoE physical layout (call expert_layout::finish() first)");
        }
    }
    const int n_layers = has_layout
        ? (int) probe.layout.layer_bytes.size()
        : (probe.n_active_layers > 0 ? probe.n_active_layers : 40);
    const int n_expert = probe.n_expert > 0 ? probe.n_expert : 256;
    const int n_expert_used = probe.n_expert_used > 0
        ? std::min(probe.n_expert_used, n_expert)
        : std::min(8, n_expert);
    const int64_t total_expert_bytes = has_layout
        ? moe_byte_product(probe.layout.slot_bytes, n_expert)
        : (probe.total_expert_bytes > 0
            ? probe.total_expert_bytes
            : (int64_t) n_layers * (probe.layer0_bytes > 0 ? probe.layer0_bytes : kLegacyLayerBytes));
    const int64_t layer0_bytes = has_layout
        ? std::max<int64_t>(1, total_expert_bytes / n_layers)
        : (probe.layer0_bytes > 0
            ? probe.layer0_bytes
            : (probe.total_expert_bytes > 0 ? probe.total_expert_bytes / n_layers : kLegacyLayerBytes));
    const int64_t slot_bytes = has_layout
        ? probe.layout.slot_bytes
        : std::max<int64_t>(1, total_expert_bytes / n_expert);

    MoeMemoryPlan plan{};
    plan.budget_mb = probe.budget_mb;
    plan.n_expert = n_expert;
    plan.n_expert_used = n_expert_used;
    plan.n_active_layers = n_layers;
    plan.slot_bytes = slot_bytes;
    plan.kv_q8_0 = probe.kv_q8_0;
    plan.draft_kv_q8_0 = probe.draft_kv_q8_0;
    plan.kv_type_k = moe_resolve_kv_type(probe.kv_type_k, probe.kv_q8_0);
    plan.kv_type_v = moe_resolve_kv_type(probe.kv_type_v, probe.kv_q8_0);
    plan.draft_kv_type_k = moe_resolve_kv_type(probe.draft_kv_type_k, probe.draft_kv_q8_0);
    plan.draft_kv_type_v = moe_resolve_kv_type(probe.draft_kv_type_v, probe.draft_kv_q8_0);

    // Low-VMEM (Hexagon v73 and older): 32-bit HAP_mmap ceiling dominates, not host RAM.
    if (probe.low_vmem) {
        const int min_low_slots = std::min(n_expert, std::max(8, n_expert_used));
        plan.bank = std::min(n_expert, std::max(16, n_expert_used));
        plan.batch = 512;
        plan.ubatch = std::max(1, plan.bank / std::max(1, n_expert_used));
        plan.prefill_banks = 1;
        plan.prefetch = 0;
        plan.cache_slots = min_low_slots;
        plan.total_slots = min_low_slots;
        plan.verify_rows = 1;
        plan.phase_reuse = true;
        // The fixed baseline includes 4K. Non-paged KV grows with the full
        // requested context, except for the fixed-window draft.
        const int64_t extra_tokens = std::max<int64_t>(0, int64_t(probe.context_size) - 4096);
        auto kv_probe = probe;
        if (probe.draft_swa || probe.draft_n_swa > 0 || probe.draft_zero_kv) {
            kv_probe.draft_n_max = 0;
        }
        plan.extra_ctx_bytes = moe_byte_product(extra_tokens, moe_kv_bytes_per_token(kv_probe));
        plan.fixed_bytes = moe_byte_sum(4650000000LL, plan.extra_ctx_bytes);
        plan.pool_bytes = moe_byte_product(plan.total_slots, slot_bytes);
        plan.estimated_bytes = moe_byte_sum(plan.fixed_bytes, plan.pool_bytes);
        plan.decode_estimated_bytes = plan.estimated_bytes;
        plan.shared_pf_dec_pool = false;
        return plan;
    }

    // Resident dense target weights: prefer exact GGUF-probed resident dense bytes
    // (excluding demand-paged PLE, virtualized external experts, and unused nextn layers)
    // so heavy-dense mixed-precision bundles (e.g. Q8_0/BF16 dense backbones inside a
    // >= 4 GB PLE GGUF) do not under-estimate fixed RAM by >1.5 GiB.
    const int64_t dense_bytes = probe.resident_dense_bytes > 0
        ? probe.resident_dense_bytes
        : ((probe.dense_bytes > 0 && probe.dense_bytes < 4000000000LL)
            ? probe.dense_bytes
            : std::clamp<int64_t>((layer0_bytes * 43LL) / 10LL, 1300000000LL, 1850000000LL));

    const bool is_16g_device =
        mobiinfer::ram_tier_from_bytes(static_cast<uint64_t>(std::max<int64_t>(0, probe.phys_ram_bytes))) >=
        mobiinfer::RamTier::RAM_16G;
    const bool streaming_kv = !probe.low_vmem && probe.kv_paged &&
        (probe.kv_streaming || moe_should_use_streaming_kv(probe.context_size, probe.is_qwen4, probe.low_vmem));
    const int64_t avg_layer_bytes = (has_layout || probe.total_expert_bytes > 0)
        ? (total_expert_bytes / n_layers)
        : layer0_bytes;
    const bool is_q2k_layer = avg_layer_bytes < 300LL * kMiB;
    const bool high_budget_16g =
        !probe.eager_mmproj &&
        (probe.context_size <= 16384 ||
         (probe.is_qwen4 && probe.kv_paged &&
          (probe.context_size <= kUltraLongStreamingCtxThreshold || probe.chunk_paging))) &&
        (probe.budget_mb >= 12000 || (is_16g_device && probe.budget_mb >= 10200));

    // Prefill ubatch / batch / bank count:
    // - High-budget 16 GB text Qwen4 Q2_K (ctx <= 16K, both elastic chunk_paging=1 and
    //   non-elastic) unlocks u1024/b1024 with 2 prefill banks (keep u1024 ceiling so
    //   SM8850 v81 8 MiB VTCM act_f16_cache never spills). Under chunk_paging=1, elastic
    //   compute reserves 256 tokens permanently, leaving K=4x43 (W=172, ~3.4 GiB reclaimable).
    // - High-budget 16 GB text Qwen4 Q3_K (ctx <= 16K) unlocks u512/b1024 with 2 prefill
    //   banks (K=4, ~3.0 GiB reclaimable).
    // - Mid-budget elastic Qwen4 (chunk_paging=1, budget >= 6000 MB, text, ctx <= 16K or
    //   paged KV) keeps a u512/b1024 floor with 2 prefill banks (elastic compute caps
    //   permanent compute RAM at 256 or 16 tokens while avoiding 2.4-3.2x TTFT drops).
    // - Low budgets (< 6000 MB), 32K non-paged context, eager mmproj, and non-Qwen4 Q2_K
    //   MoE bundles keep u256/b512 (or u128/b256 on tight budgets) with 1 bank.
    int ubatch = 128;
    int batch = 512;
    int prefill_banks = 1;
    if (probe.is_qwen4) {
        // Above 16K context (e.g. 32K) without paged KV, cap ubatch to 256 even on 16 GB so
        // Qwen4's F32 QSA attention mask/score scratch buffers ([n_kv, ubatch]) stay ~84 MiB
        // instead of spiking to ~384 MiB at u1024.
        const bool mid_budget_elastic_u512 =
            probe.chunk_paging &&
            !probe.eager_mmproj &&
            (probe.context_size <= 16384 || probe.kv_paged) &&
            probe.budget_mb >= 6000;
        // On non-elastic phase-reuse devices (e.g. Hexagon v79 where DMA64 chunk_paging is
        // unavailable), 12 GB text budgets (>= 8000 MB) overlap prefill banks with the decode
        // pool at zero extra bank RAM, so promoting to u512/b1024/2-bank delivers ~2.5x faster
        // prefill while keeping W >= 64 within budget.
        const bool mid_budget_phase_reuse_u512 =
            !probe.chunk_paging &&
            probe.phase_reuse &&
            !probe.eager_mmproj &&
            (probe.context_size <= 16384 ||
             (probe.kv_paged && probe.context_size <= kUltraLongStreamingCtxThreshold)) &&
            probe.budget_mb >= 8000;
        if (is_q2k_layer && high_budget_16g) {
            ubatch = 1024;
            batch = 1024;
            prefill_banks = 2;
        } else if ((!is_q2k_layer && high_budget_16g) || mid_budget_elastic_u512 || mid_budget_phase_reuse_u512) {
            ubatch = 512;
            batch = 1024;
            prefill_banks = 2;
        } else if ((is_q2k_layer && probe.budget_mb >= 8000) || probe.budget_mb >= 10000) {
            ubatch = 256;
            batch = 512;
            prefill_banks = 1;
        } else {
            ubatch = 128;
            batch = 256;
            prefill_banks = 1;
        }
    } else if (is_q2k_layer && probe.budget_mb >= 8000 && !probe.eager_mmproj) {
        ubatch = 256;
        batch = 512;
        prefill_banks = 1;
    }
    if (probe.requested_ubatch > 0) {
        ubatch = probe.requested_ubatch;
        batch = std::max(batch, ubatch);
    }

    // Fixed (non-decode-window) memory accounting:
    //   - dense weights + draft weights + optional eager mmproj
    //   - dedicated prefill expert bank(s) when chunk_paging is on or phase_reuse is off
    //   - HTP compute buffer (~1.18 MiB per ubatch token)
    //   - RS rollback ring (Qwen4: ~46 MiB * n_max; GDN/MiniCPM/Qwen3.5: ~165 MiB)
    //   - KV(4k) + HTP/Java runtime baseline (~420 MiB) + exact extra KV & KQ mask above 4096 ctx
    const int eff_draft = std::max(0, probe.draft_n_max);
    bool use_shared_pf_pool = probe.chunk_paging && probe.shared_pf_dec_pool && !probe.low_vmem;
    const int64_t expert_bytes = has_layout
        ? probe.layout.delta_stride
        : std::max<int64_t>(1, layer0_bytes / n_expert);
    constexpr int64_t compute_bytes_per_row = 1237320LL;
    // Under low_ram_slimming on Qwen4 with speculative draft (n_max >= 2), single-slot
    // deferred-commit GDN keeps only 1 live FP32 S plane (~60 MiB) + conv (~18.6 MiB) +
    // replay tape (~4.3 MiB) + commit scratch (~4 MiB) = ~88 MiB instead of 230 MiB (RS=5).
    // Reserve a conservative 100 MiB (104,857,600 B) for deferred-commit RS.
    const int64_t rs_bytes = probe.is_qwen4
        ? ((probe.low_ram_slimming && eff_draft >= 2 && !probe.ddtree_enabled)
            ? 104857600LL
            : ((int64_t) std::max(1, eff_draft) * 48234496LL))
        : (probe.is_minicpm5 ? 0LL : 173015040LL);
    int64_t extra_kv_bytes = 0;
    int64_t extra_mask_bytes_per_row = 0;
    int64_t mask_ubatch_cap = std::numeric_limits<int64_t>::max();
    if (probe.context_size > 4096) {
        // Compute exact target KV + draft KV bytes across Qwen4 and Qwen3.5/MoE:
        // - Target full-attention layers: n_layers/4 (10) on hybrid GDN, all layers otherwise.
        //   F16: 2048 B/tok/layer; Q8_0: 1088 B/tok/layer (-46.9%).
        // - With llama-qwen4-kv-streamer active (>128K streaming KV offload), only 1 backend
        //   staging layer + 2 host staging slots = 3 of 10 Full-Attn layers remain resident
        //   (-70% net Full-Attn KV RAM: 3.19 GiB at 1M Q8_0 vs 10.63 GiB unstreamed).
        // - Qwen4's K-only indexer side-cache stays resident across all full-attention layers.
        // - Draft KV: SWA drafts (Qwen4 DFlash2, SWA=2048) stay F16 (~11 MiB constant)
        //   and are excluded when paged; non-SWA drafts (DSpark, 5 layers) use Q8_0 when
        //   probe.draft_kv_q8_0 is set (2,720 B/tok MiniCPM5 / 5,440 B/tok 512-dim vs
        //   5,120 / 10,240 B/tok F16), are capped at 32K by server-context.cpp, and
        //   auto-suspend past 32K, so their KV never grows beyond min(budgeted_ctx, 32768).
        const int n_attn_layers = probe.attention_layers();
        const int n_resident_attn_layers = streaming_kv ? std::min(3, n_attn_layers) : n_attn_layers;
        const int64_t attn_bpt = moe_kv_attn_layer_bpt(probe.is_minicpm5, plan.kv_type_k, plan.kv_type_v);
        int64_t target_only_bpt = (int64_t) n_resident_attn_layers * attn_bpt;
        if (probe.is_qwen4) {
            const int64_t idx_bpt = moe_kv_qwen4_idx_layer_bpt(plan.kv_type_k);
            target_only_bpt += (int64_t) n_attn_layers * idx_bpt;
        }
        // The measured 4K fixed baseline was calibrated with the legacy
        // F16 K+V indexer allowance. Preserve that baseline when charging
        // the additional context so paged estimates don't move.
        const int64_t legacy_idx_v_bpt = probe.is_qwen4 ? (int64_t) n_attn_layers * 512LL : 0LL;
        const int64_t base_4k_f16_kv = 4096LL * (
            moe_kv_bytes_per_token(probe, /*target_q8_0=*/false) + legacy_idx_v_bpt);
        // Under on-demand paged KV + elastic chunk_paging, cold start allocates only initial pages
        // and elastic expert chunks yield RAM dynamically as KV grows. Reserve a 32K working-set
        // ceiling up to 128K, 256K (~1.13 GiB) at 256K, and 384K + 96 MiB QSA LRU (~1.82 GiB) at
        // 512K-1M so 16 GB devices keep >= 2.0-2.5 GiB MemAvailable headroom above OEM low-memory
        // watchers (e.g. ColorOS LOWMEM_WATCHER_EVENT) while preserving healthy K=4 decode windows.
        const int64_t elastic_ctx_cap = streaming_kv
            ? (probe.context_size >= 524288 ? 393216LL : 262144LL)
            : 32768LL;
        const int64_t budgeted_ctx = (probe.kv_paged && probe.chunk_paging)
            ? std::min<int64_t>(probe.context_size, elastic_ctx_cap)
            : (int64_t) probe.context_size;
        int64_t target_kv = budgeted_ctx * target_only_bpt;
        const bool is_draft_swa = probe.draft_swa || probe.draft_n_swa > 0;
        const bool narrow_qwen4_paged_swa =
            probe.kv_paged && probe.is_qwen4 && is_draft_swa &&
            probe.draft_n_swa < kWideSwaQ8DraftKvThreshold;
        if (probe.draft_n_max > 0 && !probe.draft_zero_kv && !narrow_qwen4_paged_swa) {
            const int64_t swa_cap = probe.draft_n_swa > 0 ? (int64_t) probe.draft_n_swa : 2048LL;
            const int64_t draft_ctx = is_draft_swa
                ? std::min<int64_t>(budgeted_ctx, swa_cap)
                : std::min<int64_t>(budgeted_ctx, 32768LL);
            const int64_t draft_bpt = 5LL * moe_kv_attn_layer_bpt(probe.is_minicpm5, plan.draft_kv_type_k, plan.draft_kv_type_v);
            target_kv += draft_ctx * draft_bpt;
        }
        extra_kv_bytes = std::max<int64_t>(0, target_kv - base_4k_f16_kv);
        if (streaming_kv && probe.kv_paged && probe.chunk_paging) {
            // Account for auto-enabled 96 MiB QSA Hot-Block RAM LRU cache in streaming mode.
            extra_kv_bytes += 96LL * kMiB;
        }
        // Attention KQ mask ([n_kv, ubatch] F16) plus Qwen4 QSA F32 mask/score working tensors
        // live inside the sched compute buffer. With adaptive ubatch capping (n_kv * u <= 16M
        // for QSA; u <= 256 above 64K for non-QSA) and token-sliced QSA top-k at >128K
        // (<= 256 MiB total scratch ceiling), peak mask/working set stays bounded up to 1M.
        extra_mask_bytes_per_row = std::max<int64_t>(0, budgeted_ctx - 4096LL) * (probe.is_qwen4 ? 12LL : 2LL);
        if (probe.is_qwen4 && probe.kv_paged && budgeted_ctx > 16384LL) {
            mask_ubatch_cap = std::max<int64_t>(128LL, (16LL * 1024LL * 1024LL) / budgeted_ctx);
        } else if (!probe.is_qwen4 && probe.kv_paged && budgeted_ctx > 65536LL) {
            mask_ubatch_cap = 256;
        }
    }
    const auto extra_mask_bytes = [&](int rows) {
        const int64_t bytes = extra_mask_bytes_per_row * std::min<int64_t>(rows, mask_ubatch_cap);
        return probe.is_qwen4 && streaming_kv ? std::min<int64_t>(bytes, 256LL * kMiB) : bytes;
    };
    int64_t base_kv_rt_bytes = 440401920LL; // Legacy 420 MiB baseline
    if (probe.low_ram_slimming) {
        // Conservative credit for 100%-lossless systems slimming:
        //   - fused-GDN max_nodes + lazy gf_res_reserve + graph_cache_cap=8 (~-100 MiB RssAnon)
        //   - compacted draft tokenizer tables (~-45 MiB RssAnon)
        //   - DFlash2 draft u32 compute cap (~-30 MiB ION)
        //   - post-upload mmap MADV_DONTNEED (~-30 MiB RssFile)
        //   - n_ctx_checkpoints=0 + small HTP-HOST/fence 32-bit align (~-55 MiB RssAnon+ION)
        // Total conservative permanent credit: 220 MiB (230,686,720 B).
        base_kv_rt_bytes -= 230686720LL;
        // On-demand paged F16 KV at <=4K context starts with 2 pages (512 tok) consolidated
        // into 1-2 rpcmem groups per cache (~18 MiB dmabuf vs ~46 MiB 8-group / ~90 MiB full).
        if (probe.kv_paged && probe.context_size <= 4096) {
            base_kv_rt_bytes -= 99614720LL; // 95 MiB
        }
    }
    const int64_t mm_bytes = probe.eager_mmproj ? std::max<int64_t>(0, probe.mmproj_bytes) : 0;
    const int64_t fixed_before_compute = dense_bytes
        + std::max<int64_t>(0, probe.draft_bytes)
        + mm_bytes
        + rs_bytes
        + base_kv_rt_bytes
        + extra_kv_bytes;

    // Derive total window slots directly from remaining budget / exact slot_bytes.
    // Match LlamaEngine.kt's decimal MB convention (1 MB = 1,000,000 B).
    const int64_t budget_bytes = (int64_t) probe.budget_mb * 1000000LL;
    const int min_slots = std::min(n_expert, std::max(8, n_expert_used));
    const int verify_rows = eff_draft > 0 ? std::clamp(eff_draft + 1, 1, 8) : 1;

    const int bank = probe.requested_bank > 0 ? probe.requested_bank : n_expert;
    const int64_t legacy_bank_bytes = has_layout
        ? probe.layout.bank_bytes(moe_byte_product(bank, prefill_banks))
        : moe_byte_product(layer0_bytes, prefill_banks);
    int64_t bank_bytes = (probe.chunk_paging || !probe.phase_reuse)
        ? legacy_bank_bytes
        : 0;
    int prefill_delta_slots = 0;
    int64_t prefill_delta_bytes = 0;

    auto solve_window = [&](int64_t cur_fixed, int & out_total_w, int & out_prefetch, MoeChunkGeometry & out_chunk) {
        const int64_t avail_bytes = std::max<int64_t>(0, budget_bytes - cur_fixed);
        const int raw_w = int(std::min<int64_t>(avail_bytes / slot_bytes, n_expert));
        if (raw_w < min_slots) {
            // Let the caller distinguish an infeasible window from a valid
            // minimum-width result. The final estimate still charges the floor.
            out_total_w = 0;
            out_prefetch = 0;
            out_chunk = {};
            return;
        }
        int pf = (raw_w >= n_expert) ? 0 : moe_prefetch_for_window(raw_w);
        if (pf > raw_w - min_slots) {
            pf = 0;
        }
        int tw = raw_w;
        MoeChunkGeometry cg{};
        if (probe.chunk_paging) {
            cg = moe_select_chunk_geometry(raw_w, pf, verify_rows, n_expert_used, n_expert);
            if ((cg.k == 0 || cg.k > 4) && pf > 0) {
                const auto retry = moe_select_chunk_geometry(raw_w, 0, verify_rows, n_expert_used, n_expert);
                if (retry.k > 0 && (cg.k == 0 || retry.k <= 4)) {
                    pf = 0;
                    cg = retry;
                }
            }
            if (cg.k > 0) {
                tw = cg.total_slots;
            }
        } else if (raw_w >= 16) {
            const int aligned = (raw_w / 4) * 4;
            if (aligned - pf >= min_slots) {
                tw = aligned;
            }
        }
        out_total_w = tw;
        out_prefetch = pf;
        out_chunk = cg;
    };

    const bool auto_o55_prefill = probe.auto_minicpm_o55_prefill && !probe.is_qwen4 && !probe.eager_mmproj &&
        !probe.low_ram_slimming && probe.requested_ubatch == 0 && bank >= n_expert;
    if (auto_o55_prefill) {
        ubatch = 128;
        // Keep the window at the existing decode prefetch threshold (W >= 64), and
        // preserve two-bank phase reuse where the runtime can overlap both banks.
        const int min_window = std::min(64, n_expert);
        for (const int candidate : {512, 256}) {
            const int64_t compute = moe_byte_sum(
                moe_byte_product(candidate, compute_bytes_per_row), extra_mask_bytes(candidate));
            const int64_t peak_fixed = moe_byte_sum(moe_byte_sum(fixed_before_compute, compute), bank_bytes);
            int candidate_window = 0;
            int candidate_prefetch = 0;
            MoeChunkGeometry candidate_chunk{};
            solve_window(peak_fixed, candidate_window, candidate_prefetch, candidate_chunk);
            if (candidate_window < min_window ||
                (probe.chunk_paging && candidate_chunk.k == 0) ||
                (probe.phase_reuse && (int64_t) probe.min_phase_reuse_group_layers * candidate_window < 2LL * bank)) {
                continue;
            }
            ubatch = candidate;
            break;
        }
    }

    // Elastic compute can borrow chunks during prefill on other profiles.
    // For this profile, reserve the full promoted compute size in the window budget.
    int elastic_compute_cap = 0;
    if (probe.low_ram_slimming && probe.chunk_paging && ubatch > kLowRamElasticComputeCap) {
        elastic_compute_cap = kLowRamElasticComputeCap;
    } else if (probe.chunk_paging && ubatch > 256 && !auto_o55_prefill) {
        elastic_compute_cap = 256;
    }
    const int resident_compute_ubatch = elastic_compute_cap > 0 ? elastic_compute_cap : ubatch;
    const int64_t resident_mask_bytes = extra_mask_bytes(resident_compute_ubatch);
    const int64_t extra_ctx_bytes = extra_kv_bytes + resident_mask_bytes;
    const int64_t non_bank_fixed = fixed_before_compute +
        resident_compute_ubatch * compute_bytes_per_row + resident_mask_bytes;

    int total_w = min_slots;
    int prefetch = 0;
    MoeChunkGeometry chunk{};
    if (use_shared_pf_pool) {
        // Shared Zero-Evict Prefill/Decode Pool (Design A+):
        //   - Permanent prefill stub = 1 slot/bank (~1-1.5 MiB)
        //   - Peak temporary prefill delta = ceil((n_expert - cache_slots)/cs) * cs * expert_bytes * banks
        //   - Released on Decode -> 0 MiB idle prefill delta during Decode!
        // Monotonic fixed-point solve: if stub + delta ever meets or exceeds legacy_bank_bytes
        // (e.g. tight budget with coarse chunk rounding), fall back cleanly to legacy accounting.
        const int64_t stub_bytes = has_layout
            ? probe.layout.bank_bytes(prefill_banks)
            : moe_byte_product(prefill_banks, expert_bytes);
        int64_t cur_bank = stub_bytes;
        bool converged = false;
        for (int it = 0; it < 16; ++it) {
            solve_window(moe_byte_sum(non_bank_fixed, cur_bank), total_w, prefetch, chunk);
            if (total_w == 0 || chunk.k == 0) {
                use_shared_pf_pool = false;
                break;
            }
            const int cache_w = std::max(0, total_w - prefetch);
            const int delta_s = std::max(1, n_expert - cache_w);
            const int cs = chunk.chunk_slots > 0 ? chunk.chunk_slots : delta_s;
            const int delta_chunks = (delta_s + cs - 1) / cs;
            const int64_t d_bytes = moe_byte_product(
                moe_byte_product((int64_t) delta_chunks * (int64_t) cs, expert_bytes),
                prefill_banks);
            const int64_t next_bank = moe_byte_sum(stub_bytes, d_bytes);
            if (next_bank >= legacy_bank_bytes) {
                use_shared_pf_pool = false;
                break;
            }
            prefill_delta_slots = delta_s;
            prefill_delta_bytes = d_bytes;
            const int64_t peak = moe_byte_sum(moe_byte_sum(non_bank_fixed, next_bank), moe_byte_product(total_w, slot_bytes));
            if (next_bank <= cur_bank && peak <= budget_bytes) {
                cur_bank = next_bank;
                converged = true;
                break;
            }
            cur_bank = std::max(cur_bank, next_bank);
        }
        if (use_shared_pf_pool && converged) {
            bank_bytes = cur_bank;
        } else {
            use_shared_pf_pool = false;
            prefill_delta_slots = 0;
            prefill_delta_bytes = 0;
            bank_bytes = legacy_bank_bytes;
            solve_window(moe_byte_sum(non_bank_fixed, bank_bytes), total_w, prefetch, chunk);
        }
    } else {
        solve_window(moe_byte_sum(non_bank_fixed, bank_bytes), total_w, prefetch, chunk);
    }

    const int64_t fixed_bytes = moe_byte_sum(non_bank_fixed, bank_bytes);
    // Retain the mandatory expert floor for callers that report or reject an
    // infeasible budget. The estimate exposes its actual cost.
    total_w = std::max(min_slots, total_w);

    plan.bank = bank;
    plan.bank_bytes = bank_bytes;
    plan.batch = batch;
    plan.ubatch = ubatch;
    plan.prefill_banks = prefill_banks;
    plan.prefetch = prefetch;
    plan.total_slots = total_w;
    plan.cache_slots = total_w - prefetch;
    plan.verify_rows = verify_rows;
    plan.kv_streaming = streaming_kv;
    plan.phase_reuse = probe.phase_reuse;
    plan.shared_pf_dec_pool = use_shared_pf_pool;
    plan.elastic_compute_cap = elastic_compute_cap;
    plan.prefill_delta_slots = prefill_delta_slots;
    plan.prefill_delta_bytes = prefill_delta_bytes;
    plan.fixed_bytes = fixed_bytes;
    plan.extra_ctx_bytes = extra_ctx_bytes;
    plan.pool_bytes = moe_byte_product(total_w, slot_bytes);
    plan.estimated_bytes = moe_byte_sum(fixed_bytes, plan.pool_bytes);
    plan.decode_estimated_bytes = plan.estimated_bytes - prefill_delta_bytes;
    plan.chunk = chunk;
    return plan;
}
