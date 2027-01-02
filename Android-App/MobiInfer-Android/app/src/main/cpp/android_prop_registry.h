#pragma once

// Single unified registry and typed reader layer for Android `debug.mobiinfer.*`
// system properties across llama_jni.cpp, moe_runtime.cpp, image_jni.cpp,
// omni_jni.cpp, and moe_pressure_bridge.h.
//
// Deliberately depends ONLY on standard C++17 headers and `android_env_guard.h`
// (no nlohmann/json or llama/moe headers) so standalone libimagegen.so and host
// unit tests can include it directly without extra include paths.

#include "android_env_guard.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace mobiinfer {

// Canonical `debug.mobiinfer.*` system-property keys.
namespace prop_keys {

// Process-init OpenMP / HTP / backend selection
inline constexpr const char * kForceBackend         = "debug.mobiinfer.force_backend";
inline constexpr const char * kMoeVulkanExperts     = "debug.mobiinfer.moe_vulkan_experts";
inline constexpr const char * kDenseServerFirst     = "debug.mobiinfer.dense_server_first";
inline constexpr const char * kKmpAffinity          = "debug.mobiinfer.kmp_affinity";
inline constexpr const char * kKmpBlocktime         = "debug.mobiinfer.kmp_blocktime";
inline constexpr const char * kCpuPoll              = "debug.mobiinfer.cpu_poll";
inline constexpr const char * kHtpPoll              = "debug.mobiinfer.htp_poll";
inline constexpr const char * kHtpProfile           = "debug.mobiinfer.htp_profile";
inline constexpr const char * kHtpSessions          = "debug.mobiinfer.htp_sessions";
inline constexpr const char * kHexagonMbuf          = "debug.mobiinfer.hexagon_mbuf";
inline constexpr const char * kOmniTtsGpuLayers     = "debug.mobiinfer.omni_tts_gpu_layers";
inline constexpr const char * kOmniVideoSpeechBudget = "debug.mobiinfer.omni_video_speech_budget";
inline constexpr const char * kDmaPaceMode          = "debug.mobiinfer.dma_pace_mode";
inline constexpr const char * kHyperOsDmaBufCap     = "debug.mobiinfer.hyperos_dmabuf_cap";

// Process-init Qwen4 diagnostics & probes
inline constexpr const char * kQwen4Rs              = "debug.mobiinfer.qwen4_rs";
inline constexpr const char * kQ4CkptTrace          = "debug.mobiinfer.q4_ckpt_trace";
inline constexpr const char * kQ4Trace              = "debug.mobiinfer.q4_trace";
inline constexpr const char * kQ4TargetSyncScope    = "debug.mobiinfer.q4_target_sync_scope";
inline constexpr const char * kQ4FaNumerics         = "debug.mobiinfer.q4_fa_numerics";
inline constexpr const char * kQ4HcNormDump         = "debug.mobiinfer.q4_hc_norm_dump";
inline constexpr const char * kQ4IndexerNumerics    = "debug.mobiinfer.q4_indexer_numerics";
inline constexpr const char * kQ4GdnStateDump       = "debug.mobiinfer.q4_gdn_state_dump";
inline constexpr const char * kQ4DspProfile         = "debug.mobiinfer.q4_dsp_profile";
inline constexpr const char * kQ4GdnSelect          = "debug.mobiinfer.q4_gdn_select";
inline constexpr const char * kQ4ForceCkpt          = "debug.mobiinfer.q4_force_ckpt";
inline constexpr const char * kQ4RsDump             = "debug.mobiinfer.q4_rs_dump";

// Runtime / MoE / KV / Snapshot overrides
inline constexpr const char * kUbatch               = "debug.mobiinfer.ubatch";
inline constexpr const char * kKvType               = "debug.mobiinfer.kv_type";
inline constexpr const char * kDraftKvType          = "debug.mobiinfer.draft_kv_type";
inline constexpr const char * kDraftNMax            = "debug.mobiinfer.draft_n_max";
inline constexpr const char * kDraftPMin            = "debug.mobiinfer.draft_p_min";
inline constexpr const char * kCacheSlots           = "debug.mobiinfer.cache_slots";
inline constexpr const char * kKvsnap               = "debug.mobiinfer.kvsnap";
inline constexpr const char * kKvsnapMaxEntries     = "debug.mobiinfer.kvsnap_max_entries";
inline constexpr const char * kKvsnapMaxMb          = "debug.mobiinfer.kvsnap_max_mb";
inline constexpr const char * kKvsnapDir            = "debug.mobiinfer.kvsnap_dir";
inline constexpr const char * kOmniPrefixSnapshot   = "debug.mobiinfer.omni_prefix_snapshot";
inline constexpr const char * kCacheRamMib          = "debug.mobiinfer.cache_ram_mib";
inline constexpr const char * kDynamicWindow        = "debug.mobiinfer.dynamic_window";
inline constexpr const char * kSharedPfDecPool      = "debug.mobiinfer.shared_pf_dec_pool";
inline constexpr const char * kChunkPaging          = "debug.mobiinfer.chunk_paging";
inline constexpr const char * kGdnDeferredCommit    = "debug.mobiinfer.gdn_deferred_commit";
inline constexpr const char * kPrewarmPin           = "debug.mobiinfer.prewarm_pin";
inline constexpr const char * kPrewarmFillEmpty     = "debug.mobiinfer.prewarm_fill_empty";
inline constexpr const char * kHotCachePath         = "debug.mobiinfer.hot_cache_path";

// Pressure watermarks
inline constexpr const char * kPressureLowMb        = "debug.mobiinfer.pressure_low_mb";
inline constexpr const char * kPressureHighMb       = "debug.mobiinfer.pressure_high_mb";
inline constexpr const char * kPressureNeedMb       = "debug.mobiinfer.pressure_need_mb";
inline constexpr const char * kPressureCooldownMs   = "debug.mobiinfer.pressure_cooldown_ms";

// ImageGen (libimagegen.so) overrides
inline constexpr const char * kSdHexagonMbuf        = "debug.mobiinfer.sd_hexagon_mbuf";
inline constexpr const char * kImgMbuf              = "debug.mobiinfer.img_mbuf";
inline constexpr const char * kImgOppoll            = "debug.mobiinfer.img_oppoll";
inline constexpr const char * kImgProfile           = "debug.mobiinfer.img_profile";
inline constexpr const char * kImgVaeTiling         = "debug.mobiinfer.img_vae_tiling";
inline constexpr const char * kImgVaeTileSize       = "debug.mobiinfer.img_vae_tile_size";
inline constexpr const char * kImgVaeTileOverlap    = "debug.mobiinfer.img_vae_tile_overlap";
inline constexpr const char * kImgCutStride         = "debug.mobiinfer.img_cut_stride";

} // namespace prop_keys

// Declarative Android system-property -> process-env mapping.
struct PropEnvMapping {
    const char * prop;
    const char * env;
};

// Declarative strict "1"-only boolean debug flag mapping (used by Qwen4
// diagnostic switches that share q4diag::apply_debug_flag semantics).
struct PropDebugFlagMapping {
    const char * prop;
    const char * env;
    const char * label;
};

// One-time process-init direct property -> env bridges (used in JNI init).
inline constexpr PropEnvMapping kJniInitDirectPropBridges[] = {
    { "debug.mobiinfer.q4_fused_rs_verify",      "LLAMA_Q4_FUSED_RS_VERIFY" },
    { "debug.mobiinfer.q4_hc_group_norm",        "LLAMA_Q4_HC_GROUP_NORM" },
    { "debug.mobiinfer.q4_fa_fixed_bc",          "LLAMA_Q4_FA_FIXED_BC" },
    { "debug.mobiinfer.q4_verify_slot",          "LLAMA_MOE_VERIFY_SLOT" },
    { "debug.mobiinfer.q4_dsp_boundary",         "LLAMA_Q4_DSP_BOUNDARY" },
    { "debug.mobiinfer.q4_boundary_op_mask",     "LLAMA_Q4_BOUNDARY_OP_MASK" },
    { "debug.mobiinfer.q4_rs_host_buffer",       "LLAMA_Q4_RS_HOST_BUFFER" },
    { "debug.mobiinfer.q4_fa_select",            "GGML_HEXAGON_FA_SELECT" },
    { "debug.mobiinfer.q4_io_timing",            "LLAMA_Q4_IO_TIMING" },
    { "debug.mobiinfer.qwen4_ple_prefetch",      "LLAMA_QWEN4_PLE_PREFETCH" },
    { "debug.mobiinfer.qwen4_ple_hoist",         "LLAMA_QWEN4_PLE_HOIST" },
    { "debug.mobiinfer.gallocr_fusion_layout",   "GGML_GALLOCR_FUSION_LAYOUT" },
    { "debug.mobiinfer.gallocr_ssm_conv",        "GGML_GALLOCR_FUSION_SSM_CONV" },
    { "debug.mobiinfer.hex_opfusion",            "GGML_HEXAGON_OPFUSION" },
    { "debug.mobiinfer.hex_fuse_qsa_expand_add", "GGML_HEXAGON_FUSE_QSA_EXPAND_ADD" },
    { "debug.mobiinfer.hex_4row",                "GGML_HEXAGON_4ROW" },
    { "debug.mobiinfer.hmx_smallm_pipe",         "GGML_HEXAGON_HMX_SMALLM_PIPELINE" },
    { "debug.mobiinfer.q4_rs_replacement_step",  "LLAMA_Q4_RS_REPLACEMENT_STEP" },
};

// One-time process-init Qwen4 probe property -> env bridges.
inline constexpr PropEnvMapping kJniInitQ4ProbePropBridges[] = {
    { "debug.mobiinfer.q4_probe",        "LLAMA_Q4_PROBE" },
    { "debug.mobiinfer.q4_probe_cases",  "LLAMA_Q4_PROBE_CASES" },
    { "debug.mobiinfer.q4_probe_refs",   "LLAMA_Q4_PROBE_REFS" },
    { "debug.mobiinfer.q4_probe_repeat", "LLAMA_Q4_PROBE_REPEAT" },
    { "debug.mobiinfer.q4_apk_sha",      "LLAMA_Q4_APK_SHA256" },
    { "debug.mobiinfer.q4_model_sha",    "LLAMA_Q4_MODEL_SHA256" },
};

// One-time process-init strict-"1" Qwen4 diagnostic debug flag properties.
inline constexpr PropDebugFlagMapping kJniInitQ4DebugFlagProps[] = {
    { "debug.mobiinfer.q4_spec_margin",  "LLAMA_SPEC_MARGIN_DBG", "Qwen4 spec margin" },
    { "debug.mobiinfer.q4_a4_hash",      "LLAMA_A4_STATE_HASH",   "Qwen4 A4 state hash" },
    { "debug.mobiinfer.q4_pin_kv_width", "LLAMA_Q4_PIN_KV_WIDTH", "Qwen4 KV width" },
    { "debug.mobiinfer.q4_rs_rows",      "LLAMA_Q4_RS_ROWS",      "Qwen4 RS input rows" },
    { "debug.mobiinfer.q4_rs_sync",      "LLAMA_Q4_RS_SYNC",      "Qwen4 RS sync" },
    { "debug.mobiinfer.q4_a4_force",     "LLAMA_Q4_A4_FORCE",     "Qwen4 A4 force" },
};

// One-time process-init adaptive DMA pacing sub-property bridges.
inline constexpr PropEnvMapping kJniInitDmaPacePropBridges[] = {
    { "debug.mobiinfer.dma_pace_l1",            "GGML_HEXAGON_DMA_PACE_L1" },
    { "debug.mobiinfer.dma_pace_l2",            "GGML_HEXAGON_DMA_PACE_L2" },
    { "debug.mobiinfer.dma_pace_force",         "GGML_HEXAGON_DMA_PACE_FORCE" },
    { "debug.mobiinfer.dma_pace_single_flight", "GGML_HEXAGON_DMA_PACE_SINGLE_FLIGHT" },
    { "debug.mobiinfer.dma_pace_auto_max",      "GGML_HEXAGON_DMA_PACE_AUTO_MAX" },
    { "debug.mobiinfer.dma_pace_auto_thresh",   "GGML_HEXAGON_DMA_PACE_AUTO_THRESH" },
    { "debug.mobiinfer.dma_pace_hw_l1",         "GGML_HEXAGON_DMA_PACE_HW_L1" },
    { "debug.mobiinfer.dma_pace_hw_l2",         "GGML_HEXAGON_DMA_PACE_HW_L2" },
};

// Scoped MoE runtime property overrides applied BEFORE the slab/chunk_paging
// conflict resolution check.
inline constexpr PropEnvMapping kMoePreSlabPropOverrides[] = {
    { "debug.mobiinfer.slab_experiment",    "LLAMA_MOE_SLAB_EXPERIMENT" },
    { "debug.mobiinfer.ownership_group",    "LLAMA_MOE_OWNERSHIP_GROUP" },
    { "debug.mobiinfer.resize_profile",     "LLAMA_MOE_RESIZE_PROFILE" },
    { "debug.mobiinfer.baseless_pool",      "LLAMA_MOE_BASELESS_POOL" },
    { "debug.mobiinfer.baseless_direct",    "LLAMA_MOE_BASELESS_DIRECT" },
    { "debug.mobiinfer.baseless_prefetch",  "LLAMA_MOE_BASELESS_PREFETCH" },
    { prop_keys::kChunkPaging,              "LLAMA_MOE_CHUNK_PAGING" },
    { prop_keys::kSharedPfDecPool,          "LLAMA_MOE_SHARED_PF_DEC_POOL" },
};

// Scoped MoE runtime property overrides applied AFTER slab resolution and
// BEFORE runtime.json spec_io_adaptive defaults.
inline constexpr PropEnvMapping kMoeChunkPropOverrides[] = {
    { "debug.mobiinfer.chunk_slots",         "LLAMA_MOE_CHUNK_SLOTS" },
    { "debug.mobiinfer.chunk_budget_mb",     "LLAMA_MOE_CHUNK_BUDGET_MB" },
    { "debug.mobiinfer.chunk_budget_chunks", "LLAMA_MOE_CHUNK_BUDGET_CHUNKS" },
    { "debug.mobiinfer.chunk_max_maps",      "LLAMA_MOE_CHUNK_MAX_MAPS" },
    { "debug.mobiinfer.chunk_prealloc",      "LLAMA_MOE_CHUNK_PREALLOC" },
    { "debug.mobiinfer.progressive_boot",    "LLAMA_MOE_PROGRESSIVE_BOOT" },
    { "debug.mobiinfer.boot_window",         "LLAMA_MOE_BOOT_WINDOW" },
    { "debug.mobiinfer.boot_step_chunks",    "LLAMA_MOE_BOOT_STEP_CHUNKS" },
    { "debug.mobiinfer.chunk_shrink_low_mb", "LLAMA_MOE_CHUNK_SHRINK_LOW_MB" },
    { "debug.mobiinfer.chunk_grow_high_mb",  "LLAMA_MOE_CHUNK_GROW_HIGH_MB" },
    { "debug.mobiinfer.k8_backings",         "LLAMA_MOE_K8_BACKINGS" },
    { "debug.mobiinfer.moe_evict",           "LLAMA_MOE_EVICT" },
    { "debug.mobiinfer.pf_probation",        "LLAMA_MOE_PF_PROBATION" },
    { "debug.mobiinfer.shrunk_pf_cap",       "LLAMA_MOE_SHRUNK_PF_CAP" },
    { "debug.mobiinfer.chunk_evict_weights", "LLAMA_MOE_CHUNK_EVICT_WEIGHTS" },
    { "debug.mobiinfer.shrunk_draft_pmin",   "LLAMA_MOE_SHRUNK_DRAFT_PMIN" },
    { "debug.mobiinfer.shrunk_draft_nmax",   "LLAMA_MOE_SHRUNK_DRAFT_NMAX" },
    { "debug.mobiinfer.dflash_causal",       "LLAMA_DFLASH_CAUSAL" },
};

// Scoped MoE runtime property overrides applied AFTER runtime.json
// spec_io_adaptive defaults so debug properties win over runtime.json.
inline constexpr PropEnvMapping kMoeSpecAndRuntimePropOverrides[] = {
    { "debug.mobiinfer.spec_adaptive",            "LLAMA_SPEC_ADAPTIVE" },
    { "debug.mobiinfer.spec_io_adaptive",         "LLAMA_SPEC_IO_ADAPTIVE" },
    { "debug.mobiinfer.spec_io_adaptive_min",     "LLAMA_SPEC_IO_ADAPTIVE_MIN" },
    { "debug.mobiinfer.spec_io_adaptive_win_cap", "LLAMA_SPEC_IO_ADAPTIVE_WIN_CAP" },
    { "debug.mobiinfer.spec_ngram_prematch",      "LLAMA_SPEC_NGRAM_PREMATCH" },
    { "debug.mobiinfer.spec_ddtree",              "LLAMA_SPEC_DDTREE" },
    { "debug.mobiinfer.spec_ddtree_rows",         "LLAMA_SPEC_DDTREE_ROWS" },
    { "debug.mobiinfer.spec_ddtree_temp",         "LLAMA_SPEC_DDTREE_TEMP" },
    { "debug.mobiinfer.spec_ddtree_topk",         "LLAMA_SPEC_DDTREE_TOPK" },
    { "debug.mobiinfer.spec_ddtree_max_depth",    "LLAMA_SPEC_DDTREE_MAX_DEPTH" },
    { "debug.mobiinfer.spec_ddtree_min_prob",     "LLAMA_SPEC_DDTREE_MIN_PROB" },
    { "debug.mobiinfer.dflash_fused_inject",      "LLAMA_DFLASH_FUSED_INJECT" },
    { "debug.mobiinfer.dflash_defer_process",     "LLAMA_DFLASH_DEFER_PROCESS" },
    { "debug.mobiinfer.q4_dflash_sync_scope",     "LLAMA_Q4_DFLASH_SYNC_SCOPE" },
    { "debug.mobiinfer.moe_spec_demote",          "LLAMA_MOE_SPEC_DEMOTE" },
    { "debug.mobiinfer.graph_cache_size",         "LLAMA_GRAPH_CACHE_SIZE" },
    { "debug.mobiinfer.pin_non_prime",            "LLAMA_MOE_PIN_NON_PRIME" },
    { "debug.mobiinfer.io_nice",                  "LLAMA_MOE_IO_NICE" },
};

// Bridge a table of (prop, env) pairs into process env once (setting non-empty
// values and unsetting empty values). Returns the number of non-empty values set.
template <typename PropReader>
inline size_t android_bridge_props_to_env(const PropEnvMapping * entries,
                                          size_t count,
                                          PropReader && reader) {
    size_t set_count = 0;
    for (size_t i = 0; i < count; ++i) {
        const std::string val = reader(entries[i].prop);
        android_bridge_prop_value_to_env(entries[i].env, val);
        if (!val.empty()) {
            ++set_count;
        }
    }
    return set_count;
}

template <size_t N, typename PropReader>
inline size_t android_bridge_props_to_env(const PropEnvMapping (&entries)[N],
                                          PropReader && reader) {
    return android_bridge_props_to_env(entries, N, std::forward<PropReader>(reader));
}

template <size_t N>
inline size_t android_bridge_props_to_env(const PropEnvMapping (&entries)[N]) {
    return android_bridge_props_to_env(entries, N, android_prop_get);
}

// Apply a table of scoped (prop, env) overrides through `guard`, invoking
// `on_applied(prop, env, value)` for each non-empty property value.
template <typename PropReader, typename OnApplied>
inline size_t android_apply_prop_overrides(ScopedEnvGuard & guard,
                                           const PropEnvMapping * entries,
                                           size_t count,
                                           PropReader && reader,
                                           OnApplied && on_applied) {
    size_t applied = 0;
    for (size_t i = 0; i < count; ++i) {
        const std::string val = reader(entries[i].prop);
        if (android_apply_prop_override_value(guard, entries[i].env, val)) {
            ++applied;
            on_applied(entries[i].prop, entries[i].env, val);
        }
    }
    return applied;
}

template <size_t N, typename PropReader, typename OnApplied>
inline size_t android_apply_prop_overrides(ScopedEnvGuard & guard,
                                           const PropEnvMapping (&entries)[N],
                                           PropReader && reader,
                                           OnApplied && on_applied) {
    return android_apply_prop_overrides(
        guard, entries, N, std::forward<PropReader>(reader), std::forward<OnApplied>(on_applied));
}

template <size_t N, typename OnApplied>
inline size_t android_apply_prop_overrides(ScopedEnvGuard & guard,
                                           const PropEnvMapping (&entries)[N],
                                           OnApplied && on_applied) {
    return android_apply_prop_overrides(
        guard, entries, N, android_prop_get, std::forward<OnApplied>(on_applied));
}

// Parse a non-empty boolean-like debug property ("0"/"false"/"off" -> false,
// any other non-empty string -> true).
inline bool android_prop_parse_bool(const std::string & raw) {
    return !raw.empty() && raw != "0" && raw != "false" && raw != "off";
}

// Parse a bounded integer property from a custom PropReader (returns fallback
// when absent, malformed, or outside [min_val, max_val]).
template <typename PropReader>
inline int android_prop_read_int_bounded(const char * prop,
                                         int fallback,
                                         int min_val,
                                         int max_val,
                                         bool allow_zero,
                                         PropReader && reader) {
    const int parsed = android_prop_parse_int(reader(prop), fallback, allow_zero);
    if (parsed < min_val || parsed > max_val) {
        return fallback;
    }
    return parsed;
}

// Common runtime debug property overrides shared by Dense Server-First and MoE
// paths in moe_runtime.cpp (and kv_type in llama_jni.cpp).
struct AndroidRuntimeCommonPropOverrides {
    int         ubatch        = -1; // [16, 1024]
    std::string kv_type;
    bool        has_kvsnap    = false;
    bool        kvsnap        = false;
    int         cache_ram_mib = -1; // [0, 8192]
};

template <typename PropReader>
inline AndroidRuntimeCommonPropOverrides read_android_runtime_common_props(PropReader && reader) {
    AndroidRuntimeCommonPropOverrides out{};
    out.ubatch = android_prop_read_int_bounded(prop_keys::kUbatch, -1, 16, 1024, false, reader);
    out.kv_type = reader(prop_keys::kKvType);
    if (const std::string kvsnap_raw = reader(prop_keys::kKvsnap); !kvsnap_raw.empty()) {
        out.has_kvsnap = true;
        out.kvsnap = android_prop_parse_bool(kvsnap_raw);
    }
    out.cache_ram_mib = android_prop_read_int_bounded(prop_keys::kCacheRamMib, -1, 0, 8192, true, reader);
    return out;
}

inline AndroidRuntimeCommonPropOverrides read_android_runtime_common_props() {
    return read_android_runtime_common_props(android_prop_get);
}

// Full MoE runtime debug property overrides (superset of common overrides).
struct AndroidMoeRuntimePropOverrides {
    AndroidRuntimeCommonPropOverrides common{};
    int         draft_n_max        = -1;    // [1, 15]
    float       draft_p_min        = -1.0f; // >= 0.0f
    int         cache_slots        = -1;    // [8, 256]
    std::string draft_kv_type;
    size_t      kvsnap_max_entries = 0;     // [1, 32]
    int         kvsnap_max_mb      = 0;     // [1, 1024]
    std::string kvsnap_dir;
    bool        has_dynamic_window = false;
    bool        dynamic_window     = false;
};

template <typename PropReader>
inline AndroidMoeRuntimePropOverrides read_android_moe_runtime_props(PropReader && reader) {
    AndroidMoeRuntimePropOverrides out{};
    out.common = read_android_runtime_common_props(reader);
    out.draft_n_max = android_prop_read_int_bounded(prop_keys::kDraftNMax, -1, 1, 15, false, reader);
    if (const std::string pmin_raw = reader(prop_keys::kDraftPMin); !pmin_raw.empty()) {
        const float parsed = android_prop_parse_float(pmin_raw, -1.0f);
        if (parsed >= 0.0f) {
            out.draft_p_min = parsed;
        }
    }
    out.cache_slots = android_prop_read_int_bounded(prop_keys::kCacheSlots, -1, 8, 256, false, reader);
    out.draft_kv_type = reader(prop_keys::kDraftKvType);
    if (const int v = android_prop_read_int_bounded(prop_keys::kKvsnapMaxEntries, -1, 1, 32, false, reader);
            v >= 1) {
        out.kvsnap_max_entries = static_cast<size_t>(v);
    }
    if (const int v = android_prop_read_int_bounded(prop_keys::kKvsnapMaxMb, -1, 1, 1024, false, reader);
            v >= 1) {
        out.kvsnap_max_mb = v;
    }
    out.kvsnap_dir = reader(prop_keys::kKvsnapDir);
    if (const std::string dyn_raw = reader(prop_keys::kDynamicWindow); !dyn_raw.empty()) {
        out.has_dynamic_window = true;
        out.dynamic_window = (dyn_raw != "0" && dyn_raw != "unset");
    }
    return out;
}

inline AndroidMoeRuntimePropOverrides read_android_moe_runtime_props() {
    return read_android_moe_runtime_props(android_prop_get);
}

// ImageGen (libimagegen.so) property snapshots.
struct AndroidImagegenInitPropOverrides {
    std::string mbuf;        // debug.mobiinfer.sd_hexagon_mbuf, fallback debug.mobiinfer.img_mbuf
    std::string oppoll_raw;  // debug.mobiinfer.img_oppoll
    std::string profile_raw; // debug.mobiinfer.img_profile
};

template <typename PropReader>
inline AndroidImagegenInitPropOverrides read_android_imagegen_init_props(PropReader && reader) {
    AndroidImagegenInitPropOverrides out{};
    out.mbuf = reader(prop_keys::kSdHexagonMbuf);
    if (out.mbuf.empty()) {
        out.mbuf = reader(prop_keys::kImgMbuf);
    }
    out.oppoll_raw = reader(prop_keys::kImgOppoll);
    out.profile_raw = reader(prop_keys::kImgProfile);
    return out;
}

inline AndroidImagegenInitPropOverrides read_android_imagegen_init_props() {
    return read_android_imagegen_init_props(android_prop_get);
}

struct AndroidImagegenVaePropOverrides {
    std::string tiling_raw;       // debug.mobiinfer.img_vae_tiling
    int         tile_size = 0;    // debug.mobiinfer.img_vae_tile_size
    std::string tile_overlap_raw; // debug.mobiinfer.img_vae_tile_overlap
};

template <typename PropReader>
inline AndroidImagegenVaePropOverrides read_android_imagegen_vae_props(PropReader && reader) {
    AndroidImagegenVaePropOverrides out{};
    out.tiling_raw = reader(prop_keys::kImgVaeTiling);
    out.tile_size = android_prop_parse_int(reader(prop_keys::kImgVaeTileSize), 0, /*allow_zero=*/true);
    out.tile_overlap_raw = reader(prop_keys::kImgVaeTileOverlap);
    return out;
}

inline AndroidImagegenVaePropOverrides read_android_imagegen_vae_props() {
    return read_android_imagegen_vae_props(android_prop_get);
}

template <typename PropReader>
inline std::string read_android_imagegen_cut_stride_prop(PropReader && reader) {
    return reader(prop_keys::kImgCutStride);
}

inline std::string read_android_imagegen_cut_stride_prop() {
    return read_android_imagegen_cut_stride_prop(android_prop_get);
}

// Pressure watermark property overrides (used by moe_pressure_bridge.h).
struct AndroidPressurePropOverrides {
    int32_t low_mb      = 0;
    int32_t high_mb     = 0;
    int32_t need_mb     = 0;
    int32_t cooldown_ms = 0;
};

template <typename PropReader>
inline AndroidPressurePropOverrides read_android_pressure_props(
        int32_t default_low_mb,
        int32_t default_high_mb,
        int32_t default_need_mb,
        int32_t default_cooldown_ms,
        PropReader && reader) {
    AndroidPressurePropOverrides out{};
    out.low_mb      = android_prop_parse_int(reader(prop_keys::kPressureLowMb), default_low_mb);
    out.high_mb     = android_prop_parse_int(reader(prop_keys::kPressureHighMb), default_high_mb);
    out.need_mb     = android_prop_parse_int(reader(prop_keys::kPressureNeedMb), default_need_mb, /*allow_zero=*/true);
    out.cooldown_ms = android_prop_parse_int(reader(prop_keys::kPressureCooldownMs), default_cooldown_ms);
    return out;
}

inline AndroidPressurePropOverrides read_android_pressure_props(
        int32_t default_low_mb,
        int32_t default_high_mb,
        int32_t default_need_mb,
        int32_t default_cooldown_ms) {
    return read_android_pressure_props(
        default_low_mb, default_high_mb, default_need_mb, default_cooldown_ms, android_prop_get);
}

// Single-property typed accessors so callers never scatter raw `debug.mobiinfer.*` strings.
inline std::string read_android_moe_vulkan_experts_prop() {
    return android_prop_get(prop_keys::kMoeVulkanExperts);
}

inline std::string read_android_force_backend_prop() {
    return android_prop_get(prop_keys::kForceBackend);
}

inline std::string read_android_dense_server_first_prop() {
    return android_prop_get(prop_keys::kDenseServerFirst);
}

inline std::string read_android_kmp_affinity_prop() {
    return android_prop_get(prop_keys::kKmpAffinity);
}

inline std::string read_android_kmp_blocktime_prop() {
    return android_prop_get(prop_keys::kKmpBlocktime);
}

inline std::string read_android_cpu_poll_prop() {
    return android_prop_get(prop_keys::kCpuPoll);
}

inline uint32_t read_android_cpu_poll_clamped() {
    const int parsed = android_prop_get_int(prop_keys::kCpuPoll, 0, /*allow_zero=*/true);
    return static_cast<uint32_t>(std::clamp(parsed, 0, 100));
}

inline bool read_android_htp_poll_enabled() {
    return android_prop_get(prop_keys::kHtpPoll) != "0";
}

inline bool read_android_htp_profile_enabled() {
    return android_prop_get(prop_keys::kHtpProfile) == "1";
}

// A missing or invalid override leaves session selection on automatic.
template <typename PropReader>
inline int read_android_htp_sessions_prop(PropReader && reader) {
    return android_prop_read_int_bounded(prop_keys::kHtpSessions, 0, 1, 2, false, reader);
}

inline int read_android_htp_sessions_prop() {
    return read_android_htp_sessions_prop(android_prop_get);
}

inline std::string read_android_hexagon_mbuf_prop() {
    return android_prop_get(prop_keys::kHexagonMbuf);
}

inline std::string read_android_kv_type_prop() {
    return android_prop_get(prop_keys::kKvType);
}

inline constexpr const char * kHyperOsDmaBufCapEnv = "MOBI_HYPEROS_DMABUF_CAP";
inline constexpr int          kHyperOsDefaultImageMaxSliceNums = 2;

// Resolves whether the HyperOS DMA-BUF cap policy is active.
// Precedence: explicit `debug.mobiinfer.hyperos_dmabuf_cap` system property
// ("0"/"false"/"off"/"unset" -> false, "1"/"true"/"on" -> true; malformed
// values fall through) > `MOBI_HYPEROS_DMABUF_CAP` env tribool (1 -> true).
inline bool resolve_hyperos_dmabuf_cap(const std::string & prop_raw, int env_tribool) {
    size_t b = 0;
    size_t e = prop_raw.size();
    while (b < e && (prop_raw[b] == ' ' || prop_raw[b] == '\t' || prop_raw[b] == '\r' || prop_raw[b] == '\n')) {
        ++b;
    }
    while (e > b && (prop_raw[e - 1] == ' ' || prop_raw[e - 1] == '\t' || prop_raw[e - 1] == '\r' || prop_raw[e - 1] == '\n')) {
        --e;
    }
    if (b < e) {
        std::string norm = prop_raw.substr(b, e - b);
        for (char & c : norm) {
            if (c >= 'A' && c <= 'Z') {
                c = static_cast<char>(c - 'A' + 'a');
            }
        }
        if (norm == "0" || norm == "false" || norm == "off" || norm == "unset") {
            return false;
        }
        if (norm == "1" || norm == "true" || norm == "on") {
            return true;
        }
    }
    return env_tribool == 1;
}

template <typename PropReader>
inline bool is_hyperos_dmabuf_capped(PropReader && reader) {
    return resolve_hyperos_dmabuf_cap(
        reader(prop_keys::kHyperOsDmaBufCap),
        android_env_tribool(kHyperOsDmaBufCapEnv));
}

inline bool is_hyperos_dmabuf_capped() {
    return is_hyperos_dmabuf_capped(android_prop_get);
}

// Default Hexagon HTP vision offload policy: disable HTP0 on low-VMEM (v73/v75)
// and HyperOS DMA-BUF-capped devices unless explicitly overridden.
inline bool resolve_default_vision_htp(bool low_vmem, bool hyperos_dmabuf_cap) {
    return !low_vmem && !hyperos_dmabuf_cap;
}

// Resolve effective image_max_slice_nums when no explicit positive override is
// supplied: tighten to 2 slices on HyperOS DMA-BUF-capped devices, else keep -1
// (model default). Positive values are clamped to [1, 9].
inline int resolve_hyperos_image_max_slice_nums(int requested_slices, bool hyperos_dmabuf_cap) {
    if (requested_slices > 0) {
        return std::clamp(requested_slices, 1, 9);
    }
    return hyperos_dmabuf_cap ? kHyperOsDefaultImageMaxSliceNums : -1;
}

} // namespace mobiinfer
