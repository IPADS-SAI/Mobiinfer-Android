#pragma once

#include "android_env_guard.h"
#include "moe_memory.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace mobiinfer {

// Declarative Android system-property -> process-env mapping.
struct PropEnvMapping {
    const char * prop;
    const char * env;
};

// One-time process-init direct property -> env bridges (used in llama_jni.cpp).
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
    { "debug.mobiinfer.hex_sync_virtual_copy",   "GGML_HEXAGON_SYNC_VIRTUAL_COPY" },
    { "debug.mobiinfer.hex_virtual_event_seq",   "GGML_HEXAGON_VIRTUAL_EVENT_SEQ" },
    { "debug.mobiinfer.hex_fuse_qsa_expand_add", "GGML_HEXAGON_FUSE_QSA_EXPAND_ADD" },
    { "debug.mobiinfer.hex_4row",                "GGML_HEXAGON_4ROW" },
    { "debug.mobiinfer.hmx_smallm_pipe",         "GGML_HEXAGON_HMX_SMALLM_PIPELINE" },
    { "debug.mobiinfer.q4_rs_replacement_step",  "LLAMA_Q4_RS_REPLACEMENT_STEP" },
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
    { "debug.mobiinfer.slab_experiment",   "LLAMA_MOE_SLAB_EXPERIMENT" },
    { "debug.mobiinfer.ownership_group",   "LLAMA_MOE_OWNERSHIP_GROUP" },
    { "debug.mobiinfer.resize_profile",    "LLAMA_MOE_RESIZE_PROFILE" },
    { "debug.mobiinfer.baseless_pool",     "LLAMA_MOE_BASELESS_POOL" },
    { "debug.mobiinfer.baseless_direct",   "LLAMA_MOE_BASELESS_DIRECT" },
    { "debug.mobiinfer.baseless_prefetch", "LLAMA_MOE_BASELESS_PREFETCH" },
    { "debug.mobiinfer.chunk_paging",      "LLAMA_MOE_CHUNK_PAGING" },
    { "debug.mobiinfer.shared_pf_dec_pool","LLAMA_MOE_SHARED_PF_DEC_POOL" },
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

// Unified boolean-or-integer JSON field reader shared across runtime.json fields.
inline bool parse_json_bool_or_int(const nlohmann::json & obj, const char * key, bool & out) {
    if (!obj.is_object() || !key || *key == '\0' || !obj.contains(key)) {
        return false;
    }
    const auto & val = obj.at(key);
    if (val.is_boolean()) {
        out = val.get<bool>();
        return true;
    }
    if (val.is_number_integer()) {
        out = val.get<int64_t>() != 0;
        return true;
    }
    return false;
}

// Unified runtime.json paged-KV configuration shared by llama_jni.cpp (dense)
// and moe_runtime.cpp (MoE) so both paths parse and resolve identically.
struct RuntimeKvPagedConfig {
    bool     has_kv_paged = false;
    bool     kv_paged     = false;
    uint32_t page_size    = 0;
    uint32_t init_pages   = 0;
};

inline RuntimeKvPagedConfig parse_runtime_kv_paged_json(const nlohmann::json & cfg) {
    RuntimeKvPagedConfig out{};
    if (!cfg.is_object()) {
        return out;
    }
    out.has_kv_paged = parse_json_bool_or_int(cfg, "kv_paged", out.kv_paged);
    if (cfg.contains("kv_page_size") && cfg["kv_page_size"].is_number_integer()) {
        const int64_t v = cfg["kv_page_size"].get<int64_t>();
        if (v > 0 && v <= INT32_MAX) {
            out.page_size = static_cast<uint32_t>(v);
        }
    }
    if (cfg.contains("kv_paged_init_pages") && cfg["kv_paged_init_pages"].is_number_integer()) {
        const int64_t v = cfg["kv_paged_init_pages"].get<int64_t>();
        if (v > 0 && v <= INT32_MAX) {
            out.init_pages = static_cast<uint32_t>(v);
        }
    }
    return out;
}

inline constexpr size_t kMaxRuntimeJsonBytes = 256 * 1024; // 256 KiB

// Reads and parses `<model_dir>/runtime.json` with a strict 256 KiB cap and
// exception containment. Returns true if the file existed and parsed as a JSON
// object (stored in `out_json`). Returns false when absent (leaving `out_error`
// untouched) or when oversized/malformed/non-object (populating `out_error`).
inline bool load_runtime_json_file(
        const std::string & model_dir,
        nlohmann::json & out_json,
        std::string * out_error = nullptr) {
    if (model_dir.empty()) {
        return false;
    }
    std::ifstream cfg_file(model_dir + "/runtime.json", std::ios::binary);
    if (!cfg_file) {
        return false;
    }
    std::string content;
    content.reserve(4096);
    char buf[4096];
    while (cfg_file.read(buf, sizeof(buf)) || cfg_file.gcount() > 0) {
        const auto got = static_cast<size_t>(cfg_file.gcount());
        if (content.size() + got > kMaxRuntimeJsonBytes) {
            if (out_error) {
                *out_error = "runtime.json exceeds 256 KiB size cap";
            }
            return false;
        }
        content.append(buf, got);
        if (!cfg_file) {
            break;
        }
    }
    try {
        auto parsed = nlohmann::json::parse(content);
        if (!parsed.is_object()) {
            if (out_error) {
                *out_error = "runtime.json root is not a JSON object";
            }
            return false;
        }
        out_json = std::move(parsed);
        return true;
    } catch (const std::exception & e) {
        if (out_error) {
            *out_error = e.what();
        }
        return false;
    }
}

inline RuntimeKvPagedConfig load_runtime_kv_paged_config(
        const std::string & model_dir,
        std::string * out_error = nullptr) {
    nlohmann::json cfg;
    if (!load_runtime_json_file(model_dir, cfg, out_error)) {
        return {};
    }
    return parse_runtime_kv_paged_json(cfg);
}

inline KvPagedPolicy resolve_runtime_kv_paged_policy(
        int context_size,
        const RuntimeKvPagedConfig & cfg,
        bool low_vmem = false,
        int budget_mb = 0,
        const char * env_kv_paged = android_env_get("LLAMA_KV_PAGED"),
        const char * env_kv_page_size = android_env_get("LLAMA_KV_PAGED_BLOCK_SIZE"),
        const char * env_kv_paged_init_pages = android_env_get("LLAMA_KV_PAGED_INIT_PAGES")) {
    return moe_resolve_kv_paged_policy(
        context_size,
        cfg.has_kv_paged,
        cfg.kv_paged,
        cfg.page_size,
        cfg.init_pages,
        env_kv_paged,
        env_kv_page_size,
        env_kv_paged_init_pages,
        low_vmem,
        budget_mb);
}

// Concise, deterministic effective-config log summary emitted once on model load.
struct AndroidEffectiveConfigSummary {
    const char * runtime_mode  = "dense";
    const char * backend       = "cpu";
    int          budget_mb     = 0;
    int          context_size  = 0;
    const char * kv_type_k     = "f16";
    const char * kv_type_v     = "f16";
    bool         kv_paged      = false;
    uint32_t     kv_page_size  = 0;
    uint32_t     kv_init_pages = 0;
    bool         kv_streaming  = false;
    bool         thinking      = false;
    bool         elastic       = false;
    bool         chunk_paging  = false;
    int          cache_slots   = 0;
    int          prefetch      = 0;
    int          ubatch        = 0;
    int          draft_n_max   = 0;
    size_t       guarded_envs  = 0;
};

inline std::string format_android_effective_config(const AndroidEffectiveConfigSummary & cfg) {
    const auto safe_str = [](const char * s, const char * fallback) -> const char * {
        return (s && *s) ? s : fallback;
    };
    std::ostringstream oss;
    oss << "[android-cfg]"
        << " mode=" << safe_str(cfg.runtime_mode, "unknown")
        << " backend=" << safe_str(cfg.backend, "unknown")
        << " budget_mb=" << cfg.budget_mb
        << " ctx=" << cfg.context_size
        << " kv=" << safe_str(cfg.kv_type_k, "?") << "/" << safe_str(cfg.kv_type_v, "?")
        << " kv_paged=" << (cfg.kv_paged ? 1 : 0)
        << "(" << cfg.kv_page_size << "/" << cfg.kv_init_pages << ")"
        << " kv_stream=" << (cfg.kv_streaming ? 1 : 0)
        << " thinking=" << (cfg.thinking ? 1 : 0)
        << " elastic=" << (cfg.elastic ? 1 : 0)
        << " chunk_paging=" << (cfg.chunk_paging ? 1 : 0)
        << " cache=" << cfg.cache_slots
        << " prefetch=" << cfg.prefetch
        << " ubatch=" << cfg.ubatch
        << " draft_n_max=" << cfg.draft_n_max
        << " guarded_envs=" << cfg.guarded_envs;
    return oss.str();
}

} // namespace mobiinfer
