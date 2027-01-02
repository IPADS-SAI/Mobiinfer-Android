#include "llama-moe-env.h"
#include "llama-moe-config.h"
#include "llama-moe-io-timing.h"
#include "llama-moe-lookahead-config.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

namespace llama_moe {
namespace env {

namespace {

// Single raw environment lookup point for the entire MoE runtime.
const char * raw_env(const char * name) {
    return (name && *name) ? std::getenv(name) : nullptr;
}

bool eq_icase(const char * a, const char * b) {
    while (*a && *b) {
        if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

bool is_false_token(const char * v) {
    return std::strcmp(v, "0") == 0 || eq_icase(v, "false") || eq_icase(v, "off") || eq_icase(v, "no");
}

bool is_true_token(const char * v) {
    return std::strcmp(v, "1") == 0 || eq_icase(v, "true") || eq_icase(v, "on");
}

bool parse_flag_raw(const char * v, bool default_val) {
    if (!v || !*v) {
        return default_val;
    }
    if (is_false_token(v)) {
        return false;
    }
    if (is_true_token(v)) {
        return true;
    }
    return true;
}

bool try_parse_int(const char * raw, int & out) {
    if (!raw || !*raw) {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (errno == ERANGE || end == raw || *end != '\0' || v < (long) INT_MIN || v > (long) INT_MAX) {
        return false;
    }
    out = (int) v;
    return true;
}

int parse_int_clamped_strtol(const char * raw, int default_val, int min_val, int max_val) {
    int v = 0;
    if (!try_parse_int(raw, v)) {
        return default_val;
    }
    if (v < min_val) {
        return min_val;
    }
    if (v > max_val) {
        return max_val;
    }
    return v;
}

int64_t parse_int64_clamped_strtoll(const char * raw, int64_t default_val, int64_t min_val, int64_t max_val) {
    if (!raw || !*raw) {
        return default_val;
    }
    errno = 0;
    char * end = nullptr;
    const long long v = std::strtoll(raw, &end, 10);
    if (errno == ERANGE || end == raw || *end != '\0' || v < (long long) INT64_MIN || v > (long long) INT64_MAX) {
        return default_val;
    }
    const int64_t n = (int64_t) v;
    if (n < min_val) {
        return min_val;
    }
    if (n > max_val) {
        return max_val;
    }
    return n;
}

} // namespace

// Single Android system-property lookup point for the MoE runtime and lookahead config.
std::string read_android_prop(const char * prop_name) {
#if defined(__ANDROID__)
    if (prop_name && *prop_name) {
        char prop_val[PROP_VALUE_MAX] = {0};
        if (__system_property_get(prop_name, prop_val) > 0 && prop_val[0] != '\0') {
            return std::string(prop_val);
        }
    }
#else
    (void) prop_name;
#endif
    return std::string();
}

namespace {
const bool g_register_lookahead_prop_lookup = []() {
    llama_moe::detail::register_default_prop_lookup(&read_android_prop);
    return true;
}();
} // namespace

bool present(const char * name) {
    return raw_env(name) != nullptr;
}

bool nonempty(const char * name) {
    const char * v = raw_env(name);
    return v != nullptr && *v != '\0';
}

std::string str(const char * name, const char * default_val) {
    const char * v = raw_env(name);
    if (!v || !*v) {
        return default_val ? std::string(default_val) : std::string();
    }
    return std::string(v);
}

bool flag(const char * name, bool default_val) {
    return parse_flag_raw(raw_env(name), default_val);
}

bool parse_strict_bool(const char * name, const std::string & raw, bool default_val) {
    if (raw.empty()) {
        return default_val;
    }
    if (raw == "0") {
        return false;
    }
    if (raw == "1") {
        return true;
    }
    throw std::runtime_error(std::string(name) + " must be 0 or 1");
}

int int_clamped(const char * name, int default_val, int min_val, int max_val) {
    return parse_int_clamped_strtol(raw_env(name), default_val, min_val, max_val);
}

int32_t parse_strict_int32(const std::string & raw, int32_t default_val,
                           int32_t min_val, int32_t max_val, const char * err_msg) {
    if (raw.empty()) {
        return default_val;
    }
    char * end = nullptr;
    errno = 0;
    const long n = std::strtol(raw.c_str(), &end, 10);
    if (errno || !end || end == raw.c_str() || *end != '\0' || n < (long) min_val || n > (long) max_val) {
        throw std::runtime_error(err_msg);
    }
    return (int32_t) n;
}

int64_t parse_strict_int64(const std::string & raw, int64_t default_val,
                           int64_t min_val, int64_t max_val, const char * err_msg) {
    if (raw.empty()) {
        return default_val;
    }
    char * end = nullptr;
    errno = 0;
    const long long n = std::strtoll(raw.c_str(), &end, 10);
    if (errno || !end || end == raw.c_str() || *end != '\0' || n < (long long) min_val || n > (long long) max_val) {
        throw std::runtime_error(err_msg);
    }
    return (int64_t) n;
}

double dbl(const char * name, double default_val, double min_val, double max_val) {
    const char * v = raw_env(name);
    if (!v || !*v) {
        return default_val;
    }
    char * end = nullptr;
    const double parsed = std::strtod(v, &end);
    if (end == v) {
        return default_val;
    }
    return (parsed >= min_val && parsed <= max_val) ? parsed : default_val;
}

bool expert_order_enabled() {
    const char * v = raw_env("LLAMA_MOE_EXPERT_ORDER");
    return !(v && std::strcmp(v, "0") == 0);
}

// ── Live (mid-runtime mutable) diagnostic & test-injection hooks ─────────────

bool live_resize_profile() {
    return flag("LLAMA_MOE_RESIZE_PROFILE", false);
}

bool live_test_clock_ms(int64_t & out_ms) {
    const char * v = raw_env("LLAMA_MOE_TEST_CLOCK_MS");
    if (!v || !*v) {
        return false;
    }
    char * end = nullptr;
    const long long ms = std::strtoll(v, &end, 10);
    if (end && !*end) {
        out_ms = (int64_t) ms;
        return true;
    }
    return false;
}

bool live_test_memavail_kb(long & out_kb) {
    const char * v = raw_env("LLAMA_MOE_TEST_MEMAVAIL_KB");
    if (!v || !*v) {
        return false;
    }
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end && !*end) {
        out_kb = n;
        return true;
    }
    return false;
}

bool live_test_fail_arena(bool is_resize) {
    return flag(is_resize ? "LLAMA_MOE_TEST_FAIL_ARENA_RESIZE" : "LLAMA_MOE_TEST_FAIL_ARENA", false);
}

bool live_test_fail_bind() {
    return flag("LLAMA_MOE_TEST_FAIL_BIND", false);
}

bool live_test_fail_chunk_map() {
    return flag("LLAMA_MOE_TEST_FAIL_CHUNK_MAP", false);
}

bool live_test_fail_k8_map() {
    return flag("LLAMA_MOE_TEST_FAIL_K8_MAP", false);
}

bool live_test_fail_pool_unmap() {
    return flag("LLAMA_MOE_TEST_FAIL_POOL_UNMAP", false);
}

bool live_test_fail_defer_alloc() {
    return flag("LLAMA_MOE_TEST_FAIL_DEFER_ALLOC", false);
}

bool live_test_force_chunk_shortage() {
    return flag("LLAMA_MOE_TEST_FORCE_CHUNK_SHORTAGE", false);
}

bool live_test_no_tick_grow() {
    return flag("LLAMA_MOE_CHUNK_TEST_NO_TICK_GROW", false);
}

int live_test_unmap_passes() {
    return parse_int_clamped_strtol(raw_env("LLAMA_MOE_TEST_UNMAP_PASSES"), 1, 1, INT_MAX);
}

bool live_test_unmap_fail_enabled() {
    return flag("LLAMA_MOE_TEST_UNMAP_FAIL", false);
}

size_t live_test_unmap_fail_leaf() {
    const char * v = raw_env("LLAMA_MOE_TEST_UNMAP_FAIL_LEAF");
    if (!v || !*v) {
        return 0;
    }
    return (size_t) std::strtoul(v, nullptr, 10);
}

size_t live_test_unmap_fail_part() {
    const char * v = raw_env("LLAMA_MOE_TEST_UNMAP_FAIL_PART");
    if (!v || !*v) {
        return 0;
    }
    return (size_t) std::strtoul(v, nullptr, 10);
}

int live_test_unmap_fail_group() {
    const char * v = raw_env("LLAMA_MOE_TEST_UNMAP_FAIL_GROUP");
    if (!v || !*v) {
        return -1;
    }
    return (int) std::strtol(v, nullptr, 10);
}

bool live_test_unmap_fail_persist() {
    return flag("LLAMA_MOE_TEST_UNMAP_FAIL_PERSIST", false);
}

} // namespace env
} // namespace llama_moe

// ── llama_moe_env_config implementation ──────────────────────────────────────

llama_moe_env_config llama_moe_env_config::from_env() {
    llama_moe::detail::register_default_prop_lookup(&llama_moe::env::read_android_prop);
    return from_lookup(
        [](const char * name) { return llama_moe::env::raw_env(name); },
        [](const char * prop) { return llama_moe::env::read_android_prop(prop); });
}

llama_moe_env_config llama_moe_env_config::from_lookup(
        const lookup_fn & lookup, const prop_lookup_fn & prop_lookup) {
    using namespace llama_moe::env;
    llama_moe_env_config cfg;

    auto get_raw = [&](const char * name) -> const char * {
        return lookup ? lookup(name) : nullptr;
    };
    auto get_prop = [&](const char * prop_name) -> std::string {
        return (prop_lookup && prop_name && *prop_name) ? prop_lookup(prop_name) : std::string();
    };
    auto get_present = [&](const char * name) -> bool {
        return get_raw(name) != nullptr;
    };
    auto get_nonempty = [&](const char * name) -> bool {
        const char * v = get_raw(name);
        return v != nullptr && *v != '\0';
    };
    auto get_str = [&](const char * name, const char * default_val = "") -> std::string {
        const char * v = get_raw(name);
        if (!v || !*v) {
            return default_val ? std::string(default_val) : std::string();
        }
        return std::string(v);
    };
    auto get_flag = [&](const char * name, bool default_val) -> bool {
        return parse_flag_raw(get_raw(name), default_val);
    };
    auto get_int_clamped = [&](const char * name, int default_val, int min_val, int max_val) -> int {
        return parse_int_clamped_strtol(get_raw(name), default_val, min_val, max_val);
    };
    auto get_bool_prop_or_env = [&](const char * prop_name, const char * env_name, bool default_val) -> bool {
        const std::string p = get_prop(prop_name);
        if (!p.empty()) {
            return !is_false_token(p.c_str());
        }
        return get_flag(env_name, default_val);
    };
    auto get_int_prop_or_env = [&](const char * prop_name, const char * env_name, int default_val, int min_val, int max_val) -> int {
        const std::string p = get_prop(prop_name);
        if (!p.empty()) {
            return parse_int_clamped_strtol(p.c_str(), default_val, min_val, max_val);
        }
        return parse_int_clamped_strtol(get_raw(env_name), default_val, min_val, max_val);
    };
    auto get_prop_or_env_nonempty = [&](const char * prop_name, const char * env_name) -> bool {
        return !get_prop(prop_name).empty() || get_nonempty(env_name);
    };

    // 1. Core Production
    cfg.decode_window_set     = get_nonempty("LLAMA_MOE_DECODE_WINDOW");
    cfg.layer_windows_present = get_present("LLAMA_MOE_LAYER_WINDOWS");
    cfg.window_max_rows       = get_int_clamped("LLAMA_MOE_WINDOW_MAX_ROWS", 1, 1, INT_MAX);
    cfg.htp_packed_dir        = get_str("LLAMA_MOE_HTP_PACKED_DIR");
    cfg.expert_order          = (get_str("LLAMA_MOE_EXPERT_ORDER") != "0");
    {
        int v = 0;
        cfg.io_threads = (try_parse_int(get_raw("LLAMA_MOE_IO_THREADS"), v) && v > 0 && v <= 64) ? v : 4;
    }
    cfg.io_pool = get_flag("LLAMA_MOE_IO_POOL", true);
    {
        const char * v = get_raw("LLAMA_MOE_O_DIRECT");
        if (!v || !*v) {
            cfg.o_direct_mode = 1;
        } else if (is_false_token(v)) {
            cfg.o_direct_mode = 0;
        } else {
            if (eq_icase(v, "auto")) {
                cfg.o_direct_auto_warn = true;
            }
            cfg.o_direct_mode = 1;
        }
    }
    cfg.io_zerocopy_direct    = get_flag("LLAMA_MOE_IO_ZEROCOPY_DIRECT", true);
    cfg.io_subexpert_split    = get_int_prop_or_env(
            "debug.mobiinfer.moe_io_subexpert_split", "LLAMA_MOE_IO_SUBEXPERT_SPLIT", 1, 0, 2);
    {
        const std::string p = get_prop("debug.mobiinfer.moe_io_chunk_steal");
        const char * raw = !p.empty() ? p.c_str() : get_raw("LLAMA_MOE_IO_CHUNK_STEAL");
        cfg.io_chunk_steal = llama_moe_parse_chunk_steal_mode(raw);
    }
    cfg.io_aio_mode           = get_int_clamped("LLAMA_MOE_IO_AIO", 0, 0, 8);
    cfg.io_demand_priority    = get_flag("LLAMA_MOE_IO_DEMAND_PRIORITY", true);
    cfg.prefetch_cancel_stale = get_flag("LLAMA_MOE_PREFETCH_CANCEL_STALE", true);
#if defined(__ANDROID__)
    cfg.pin_non_prime = get_flag("LLAMA_MOE_PIN_NON_PRIME", true);
    cfg.io_nice       = get_int_clamped("LLAMA_MOE_IO_NICE", 0, 0, 19);
#else
    cfg.pin_non_prime = get_flag("LLAMA_MOE_PIN_NON_PRIME", false);
    cfg.io_nice       = get_int_clamped("LLAMA_MOE_IO_NICE", 0, 0, 19);
#endif
    cfg.expert_ready_raw      = get_str("LLAMA_MOE_EXPERT_READY");
    cfg.expert_ready          = (cfg.expert_ready_raw == "1");
    cfg.evict_raw             = get_str("LLAMA_MOE_EVICT");
    cfg.evict_layers_raw      = get_str("LLAMA_MOE_EVICT_LAYERS");
    cfg.pf_probation_raw      = get_str("LLAMA_MOE_PF_PROBATION");
    cfg.live_union            = get_flag("LLAMA_MOE_LIVE_UNION", true);
    cfg.live_union_indexed    = get_flag("LLAMA_MOE_LIVE_UNION_INDEXED", true);
    cfg.prefetch_h1_front_raw = get_str("LLAMA_MOE_PREFETCH_H1_FRONT");
    cfg.prefetch_refresh_raw  = get_str("LLAMA_MOE_PREFETCH_REFRESH");
    cfg.expert_io_budget_raw  = get_str("LLAMA_MOE_EXPERT_IO_BUDGET");
    cfg.lookahead_prefetch_raw = get_str("LLAMA_MOE_LOOKAHEAD_PREFETCH");
    cfg.lookahead_prefetch    = get_flag("LLAMA_MOE_LOOKAHEAD_PREFETCH", false);
    {
        int v = 0;
        if (try_parse_int(get_raw("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH"), v)) {
            cfg.lookahead_depth_present = true;
            cfg.lookahead_depth         = v;
        }
    }
    cfg.lookahead_horizon = get_int_clamped("LLAMA_MOE_LOOKAHEAD_HORIZON", 2, 1, 8);
    cfg.lookahead_adaptive = get_bool_prop_or_env(
            "debug.mobiinfer.moe_lookahead_adaptive", "LLAMA_MOE_LOOKAHEAD_ADAPTIVE", true);
    cfg.lookahead_adaptive_window = get_int_prop_or_env(
            "debug.mobiinfer.moe_lookahead_adaptive_window", "LLAMA_MOE_LOOKAHEAD_ADAPTIVE_WINDOW", 4, 2, 32);
    cfg.lookahead_adaptive_min_residency = get_int_prop_or_env(
            "debug.mobiinfer.moe_lookahead_adaptive_min_residency", "LLAMA_MOE_LOOKAHEAD_ADAPTIVE_MIN_RESIDENCY", 60, 0, 100);
    {
        int v = 0;
        if (try_parse_int(get_raw("LLAMA_MOE_PREFETCH_READ"), v)) {
            cfg.prefetch_read = v;
        }
    }
    {
        int v = 0;
        cfg.prefetch_queue = (try_parse_int(get_raw("LLAMA_MOE_PREFETCH_QUEUE"), v) && v > 0 && v <= 64) ? v : 4;
    }
    {
        int vw = 0;
        cfg.prefetch_workers = (try_parse_int(get_raw("LLAMA_MOE_PREFETCH_WORKERS"), vw) && vw > 0 && vw <= 64) ? vw : 0;
    }
    cfg.prefetch_max_rows = get_int_clamped("LLAMA_MOE_PREFETCH_MAX_ROWS", 1, INT_MIN, INT_MAX);
    cfg.prefetch_unified  = get_flag("LLAMA_MOE_PREFETCH_UNIFIED", true);
    {
        int v = 0;
        if (try_parse_int(get_raw("LLAMA_MOE_MATMUL_SPLIT"), v)) {
            cfg.matmul_split = v;
        }
    }
    {
        int v = 0;
        if (try_parse_int(get_raw("LLAMA_MOE_OWNERSHIP_GROUP"), v)) {
            cfg.ownership_group_present = true;
            cfg.ownership_group         = (int32_t) v;
        }
    }
    cfg.ownership_max_mib = get_int_clamped("LLAMA_MOE_OWNERSHIP_MAX_MIB", 0, 0, 16384);
    cfg.park_window  = get_flag("LLAMA_MOE_PARK_WINDOW", true);
    cfg.prewarm_path       = get_str("LLAMA_MOE_PREWARM");
    cfg.prewarm_pin        = get_flag("LLAMA_MOE_PREWARM_PIN", true);
    cfg.prewarm_fill_empty = get_bool_prop_or_env(
            "debug.mobiinfer.prewarm_fill_empty", "LLAMA_MOE_PREWARM_FILL_EMPTY", false);
    {
        const std::string raw_hc = get_str("LLAMA_MOE_HOT_CACHE_PATH");
        if (!raw_hc.empty() && !is_false_token(raw_hc.c_str()) && !eq_icase(raw_hc.c_str(), "none")) {
            cfg.hot_cache_path = raw_hc;
        }
    }
    cfg.shrunk_pf_cap = get_int_clamped("LLAMA_MOE_SHRUNK_PF_CAP", 8, 0, INT_MAX);
    cfg.spec_demote   = get_flag("LLAMA_MOE_SPEC_DEMOTE", false);
    cfg.merge_reads_present    = get_present("LLAMA_MOE_MERGE_READS");
    cfg.merge_reads            = get_int_clamped("LLAMA_MOE_MERGE_READS", 0, 0, 2);
    cfg.merge_prefetch_present = get_present("LLAMA_MOE_MERGE_PREFETCH");
    cfg.merge_prefetch         = get_int_clamped("LLAMA_MOE_MERGE_PREFETCH", 0, 0, 2);
    cfg.merge_max_experts      = get_int_clamped("LLAMA_MOE_MERGE_MAX_EXPERTS", 4, 1, 64);
    {
        const int mb = parse_int_clamped_strtol(get_raw("LLAMA_MOE_MERGE_SCRATCH_MB"), 16, 1, 256);
        cfg.merge_scratch_bytes = (size_t) mb * 1024u * 1024u;
    }
    cfg.fadvise_random           = get_flag("LLAMA_MOE_FADVISE_RANDOM", false);
    cfg.drop_cached_expert_pages = get_flag("LLAMA_MOE_DROP_CACHED_EXPERT_PAGES", false);
    cfg.dsp_slot_fastpath        = get_flag("LLAMA_MOE_DSP_SLOT_FASTPATH", true);
    cfg.dsp_slot_map_stage2_explicit = get_prop_or_env_nonempty(
            "debug.mobiinfer.moe_dsp_slot_map_stage2", "LLAMA_MOE_DSP_SLOT_MAP_STAGE2");
    cfg.dsp_slot_map_stage2      = get_bool_prop_or_env(
            "debug.mobiinfer.moe_dsp_slot_map_stage2", "LLAMA_MOE_DSP_SLOT_MAP_STAGE2", false);
    cfg.dsp_slot_map_stage2_streak_explicit = get_prop_or_env_nonempty(
            "debug.mobiinfer.moe_dsp_stage2_streak", "LLAMA_MOE_DSP_STAGE2_STREAK");
    cfg.dsp_slot_map_stage2_streak = get_int_prop_or_env(
            "debug.mobiinfer.moe_dsp_stage2_streak", "LLAMA_MOE_DSP_STAGE2_STREAK", 6, 0, 32);
    cfg.dsp_slot_map_stage2_warm_promote_explicit = get_prop_or_env_nonempty(
            "debug.mobiinfer.moe_dsp_stage2_warm_promote", "LLAMA_MOE_DSP_STAGE2_WARM_PROMOTE");
    cfg.dsp_slot_map_stage2_warm_promote = get_bool_prop_or_env(
            "debug.mobiinfer.moe_dsp_stage2_warm_promote", "LLAMA_MOE_DSP_STAGE2_WARM_PROMOTE", false);
    cfg.dsp_stage2_fixed_window = get_flag("LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW", false);
    if (cfg.dsp_stage2_fixed_window) {
        // The caller owns this policy, including its kill switch. Require a
        // hit streak even when the diagnostic property requests immediate use.
        cfg.dsp_slot_map_stage2 = get_flag("LLAMA_MOE_DSP_SLOT_MAP_STAGE2", false);
        cfg.dsp_slot_map_stage2_streak = std::max(1, cfg.dsp_slot_map_stage2_streak);
        cfg.dsp_slot_map_stage2_warm_promote = false;
    }
    if (const char * omni_s2 = get_raw("OMNI_DSP_SLOT_MAP_STAGE2");
        omni_s2 && *omni_s2 && is_false_token(omni_s2)) {
        // Explicit Omni kill switch always wins over debug.mobiinfer.moe_dsp_slot_map_stage2,
        // including in adaptive paged mode (LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW=0).
        cfg.dsp_slot_map_stage2_explicit = true;
        cfg.dsp_slot_map_stage2          = false;
    }
    {
        const std::string p = get_prop("debug.mobiinfer.moe_decode_split_overlap");
        const char * raw_split = !p.empty() ? p.c_str() : get_raw("LLAMA_MOE_DECODE_SPLIT_OVERLAP");
        cfg.decode_split_overlap = llama_moe::decode_split::parse_mode(raw_split);
    }

    // 2. Prefill & Shared Pool
    cfg.prefill_prefetch    = get_flag("LLAMA_MOE_PREFILL_PREFETCH", false);
    cfg.prefill_split       = get_flag("LLAMA_MOE_PREFILL_SPLIT", false);
    cfg.prefill_dec_ram_hit = get_flag("LLAMA_MOE_PREFILL_DEC_RAM_HIT", true);
    {
        const char * v = get_raw("LLAMA_MOE_PREFILL_PF_BUDGET");
        if (!v || !*v) {
            cfg.prefill_pf_budget_mult = 1.15;
        } else if (is_false_token(v)) {
            cfg.prefill_pf_budget_mult = 0.0;
        } else {
            char * end = nullptr;
            const double parsed = std::strtod(v, &end);
            if (end == v) {
                cfg.prefill_pf_budget_mult = 1.15;
            } else if (parsed == 0.0) {
                cfg.prefill_pf_budget_mult = 0.0;
            } else {
                cfg.prefill_pf_budget_mult = (parsed > 0.0 && parsed <= 8.0) ? parsed : 1.15;
            }
        }
    }
    cfg.prefill_sort_reads = get_flag("LLAMA_MOE_PREFILL_SORT_READS", false);
    cfg.prefill_profile    = get_flag("LLAMA_MOE_PREFILL_PROFILE", false);
    cfg.decode_split_defer_lookahead = get_flag("LLAMA_MOE_DECODE_SPLIT_DEFER_LOOKAHEAD", true);
    cfg.decode_split_profile         = get_flag("LLAMA_MOE_DECODE_SPLIT_PROFILE", false);
    cfg.prefill_adaptive_io = get_flag("LLAMA_MOE_PREFILL_ADAPTIVE_IO", true);
    cfg.prefill_delta_prealloc    = get_flag("LLAMA_MOE_PREFILL_DELTA_PREALLOC", true);
    cfg.prefill_delta_interleaved = get_flag("LLAMA_MOE_PREFILL_DELTA_INTERLEAVED", false);
    cfg.pf_delta_retain           = get_flag("LLAMA_MOE_PF_DELTA_RETAIN", false);
    if (const char * ar = get_raw("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS"); ar && *ar) {
        char * end = nullptr;
        const long parsed = std::strtol(ar, &end, 10);
        if (end && end != ar) {
            cfg.prefill_all_rows_present = true;
            cfg.prefill_all_rows_val     = (int) std::max<long>(0, std::min<long>(65536, parsed));
        }
    }
    if (const char * tk = get_raw("LLAMA_MOE_PREFILL_PREFETCH_TOPK"); tk && *tk) {
        char * end = nullptr;
        const long parsed = std::strtol(tk, &end, 10);
        if (end && end != tk && parsed > 0) {
            cfg.prefill_pf_topk_present = true;
            cfg.prefill_pf_topk_val     = (int) std::min<long>(256, parsed);
        }
    }
    cfg.prefill_max_run_experts = get_int_clamped("LLAMA_MOE_PREFILL_MAX_RUN_EXP", 8, 1, 64);
    cfg.prefill_max_run_mb      = get_int_clamped("LLAMA_MOE_PREFILL_MAX_RUN_MB", 8, 1, 64);
    cfg.prefill_zero_copy  = get_flag("LLAMA_MOE_PREFILL_ZERO_COPY", false);
    {
        int parsed = 0;
        if (try_parse_int(get_raw("LLAMA_MOE_PREFILL_WARM_ROWS"), parsed)) {
            cfg.prefill_warm_rows_present = true;
            cfg.prefill_warm_rows_val     = std::max(0, std::min(1024, parsed));
        }
    }
    cfg.prefill_warm_rank_first = get_flag("LLAMA_MOE_PREFILL_WARM_RANK_FIRST", false);
    {
        int v = 0;
        if (try_parse_int(get_raw("LLAMA_MOE_PREFILL_WARM_THREADS"), v)) {
            cfg.prefill_warm_threads = v;
        }
    }
    cfg.prefill_warm_pace_us = get_int_clamped("LLAMA_MOE_PREFILL_WARM_PACE_US", 0, 0, INT_MAX);

    // 3. Paging, Pool & Pressure
    cfg.chunk_paging_raw        = get_str("LLAMA_MOE_CHUNK_PAGING");
    cfg.chunk_slots_raw         = get_str("LLAMA_MOE_CHUNK_SLOTS");
    cfg.chunk_budget_mb_raw     = get_str("LLAMA_MOE_CHUNK_BUDGET_MB");
    cfg.chunk_budget_chunks_raw = get_str("LLAMA_MOE_CHUNK_BUDGET_CHUNKS");
    cfg.chunk_hot_age_raw       = get_str("LLAMA_MOE_CHUNK_HOT_AGE");
    cfg.chunk_trace             = get_flag("LLAMA_MOE_CHUNK_TRACE", false);
    cfg.chunk_ops_max_raw       = get_str("LLAMA_MOE_CHUNK_OPS_MAX");
    cfg.chunk_max_maps_raw      = get_str("LLAMA_MOE_CHUNK_MAX_MAPS");
    cfg.chunk_prealloc          = get_flag("LLAMA_MOE_CHUNK_PREALLOC", false);
    cfg.chunk_progressive_boot  = get_flag("LLAMA_MOE_PROGRESSIVE_BOOT", false);
    cfg.chunk_boot_window_raw   = get_str("LLAMA_MOE_BOOT_WINDOW");
    cfg.chunk_boot_step_chunks_raw = get_str("LLAMA_MOE_BOOT_STEP_CHUNKS");
    cfg.chunk_grow_burst_raw    = get_str("LLAMA_MOE_CHUNK_GROW_BURST");
    cfg.chunk_tick_ms_raw       = get_str("LLAMA_MOE_CHUNK_TICK_MS");
    cfg.chunk_grow_floor_mb_raw = get_str("LLAMA_MOE_CHUNK_GROW_FLOOR_MB");
    cfg.chunk_grow_headroom     = get_flag("LLAMA_MOE_CHUNK_GROW_HEADROOM", false);
    cfg.chunk_grow_high_mb_raw  = get_str("LLAMA_MOE_CHUNK_GROW_HIGH_MB");
    cfg.chunk_shrink_low_mb_raw = get_str("LLAMA_MOE_CHUNK_SHRINK_LOW_MB");
    cfg.chunk_inline_map        = get_flag("LLAMA_MOE_CHUNK_INLINE_MAP", false);
    cfg.chunk_pool_chunks_raw   = get_str("LLAMA_MOE_CHUNK_POOL_CHUNKS");
    cfg.chunk_map_reserve_raw   = get_str("LLAMA_MOE_CHUNK_MAP_RESERVE");
    cfg.chunk_pool_unmap_only   = get_flag("LLAMA_MOE_CHUNK_POOL_UNMAP_ONLY", false);
    cfg.chunk_pool_trim_present = get_present("LLAMA_MOE_CHUNK_POOL_TRIM");
    cfg.chunk_pool_trim         = get_flag("LLAMA_MOE_CHUNK_POOL_TRIM", false);
    cfg.chunk_pool_floor_raw    = get_str("LLAMA_MOE_CHUNK_POOL_FLOOR");
    cfg.chunk_pool_release_compact_hot_age = parse_int64_clamped_strtoll(
            get_raw("LLAMA_MOE_CHUNK_POOL_RELEASE_COMPACT_HOT_AGE"), 64, 1, INT64_MAX);
    cfg.chunk_pool_debug = get_flag("LLAMA_MOE_CHUNK_POOL_DEBUG", false);
    cfg.chunk_pool_churn = get_flag("LLAMA_MOE_CHUNK_POOL_CHURN", true);
    cfg.global_pool_present = get_present("LLAMA_MOE_GLOBAL_POOL");
    cfg.global_pool         = get_flag("LLAMA_MOE_GLOBAL_POOL", false);
    cfg.global_floor_raw    = get_str("LLAMA_MOE_GLOBAL_FLOOR");
    if (const char * sh = get_raw("LLAMA_MOE_CHUNK_POOL_SHARE_SLOTS")) {
        cfg.chunk_pool_share_slots_present = true;
        cfg.chunk_pool_share_slots         = (std::strcmp(sh, "1") == 0);
    }
    if (const char * gss = get_raw("LLAMA_MOE_GLOBAL_SPARE_SLOTS")) {
        cfg.global_spare_slots_present = true;
        cfg.global_spare_slots_raw     = gss;
    }
    cfg.advance_spare = (get_str("LLAMA_MOE_ADVANCE_SPARE") == "1");
    cfg.audit_spare   = (get_str("LLAMA_MOE_AUDIT_SPARE") == "1");
    if (const char * gp = get_raw("LLAMA_MOE_GLOBAL_PRESSURE")) {
        cfg.global_pressure_present = true;
        cfg.global_pressure         = (std::strcmp(gp, "1") == 0);
    }
    cfg.chunk_evict_weights    = get_str("LLAMA_MOE_CHUNK_EVICT_WEIGHTS");
    cfg.chunk_near_prefetch    = (get_str("LLAMA_MOE_CHUNK_NEAR_PREFETCH") == "1");
    cfg.chunk_online_rebalance = get_flag("LLAMA_MOE_CHUNK_ONLINE_REBALANCE", true);

    // Legacy / experimental pool & window paths
    cfg.k8_backings_raw          = get_str("LLAMA_MOE_K8_BACKINGS");
    cfg.k8_extended_backings_raw = get_str("LLAMA_MOE_K8_EXTENDED_BACKINGS");
    cfg.k8_premap_raw            = get_str("LLAMA_MOE_K8_PREMAP");
    cfg.k8_reclaim_present       = get_present("LLAMA_MOE_K8_RECLAIM");
    cfg.k8_reclaim               = get_flag("LLAMA_MOE_K8_RECLAIM", false);
    cfg.k8_view_present          = get_present("LLAMA_MOE_K8_VIEW");
    cfg.k8_view                  = get_flag("LLAMA_MOE_K8_VIEW", false);
    cfg.k8_layers_raw            = get_str("LLAMA_MOE_K8_LAYERS");
    cfg.k8_split_layers_raw      = get_str("LLAMA_MOE_K8_SPLIT_LAYERS");
    cfg.k8_layer_raw             = get_str("LLAMA_MOE_K8_LAYER");
    cfg.fixedva_layers_raw       = get_str("LLAMA_MOE_FIXEDVA_LAYERS");
    cfg.fixedva_strict           = get_flag("LLAMA_MOE_FIXEDVA_STRICT", false);
    cfg.slab_experiment_present  = get_present("LLAMA_MOE_SLAB_EXPERIMENT");
    cfg.slab_experiment          = get_flag("LLAMA_MOE_SLAB_EXPERIMENT", false);
    {
        int v = 0;
        if (try_parse_int(get_raw("LLAMA_MOE_SLAB_FALLBACK_W"), v)) {
            cfg.slab_fallback_w = (int32_t) v;
        }
    }
    cfg.slab_pool_present     = get_present("LLAMA_MOE_SLAB_POOL");
    cfg.slab_pool             = get_flag("LLAMA_MOE_SLAB_POOL", false);
    cfg.slab_profile_present  = get_present("LLAMA_MOE_SLAB_PROFILE");
    cfg.slab_profile          = get_str("LLAMA_MOE_SLAB_PROFILE");
    cfg.slab_pool_prelow_mb   = get_int_clamped("LLAMA_MOE_SLAB_POOL_PRELOW_MB", -1, 0, INT_MAX);
    cfg.slab_restore_step_mb  = get_int_clamped("LLAMA_MOE_SLAB_RESTORE_STEP_MB", -1, 0, INT_MAX);
    cfg.slab_restore_gap_ms   = get_int_clamped("LLAMA_MOE_SLAB_RESTORE_GAP_MS", -1, 0, INT_MAX);
    cfg.slab_restore_delay_ms = get_int_clamped("LLAMA_MOE_SLAB_RESTORE_DELAY_MS", -1, 0, INT_MAX);
    cfg.slab_pool_trim_mb     = get_int_clamped("LLAMA_MOE_SLAB_POOL_TRIM_MB", -1, 0, INT_MAX);
    cfg.slab_pool_prealloc_present = get_present("LLAMA_MOE_SLAB_POOL_PREALLOC");
    {
        int v = 0;
        if (try_parse_int(get_raw("LLAMA_MOE_SLAB_POOL_PREALLOC"), v)) {
            cfg.slab_pool_prealloc = v;
        }
    }
    cfg.slab_pool_budget_mb_present = get_present("LLAMA_MOE_SLAB_POOL_BUDGET_MB");
    cfg.slab_pool_budget_mb_raw     = get_str("LLAMA_MOE_SLAB_POOL_BUDGET_MB");
    cfg.baseless_pool     = (get_str("LLAMA_MOE_BASELESS_POOL") == "1");
    cfg.baseless_reserve  = (get_str("LLAMA_MOE_BASELESS_RESERVE") == "1");
    cfg.baseless_direct   = (get_str("LLAMA_MOE_BASELESS_DIRECT") == "1");
    cfg.baseless_prefetch = (get_str("LLAMA_MOE_BASELESS_PREFETCH") == "1");

    // 4. Diagnostics, Debug & Test Injection
    cfg.timing = get_flag("LLAMA_MOE_TIMING", false);
    {
        const std::string p = get_prop("debug.mobiinfer.q4_io_timing");
        if (!p.empty()) {
            cfg.q4_io_timing = (p[0] != '0');
        } else {
            cfg.q4_io_timing = get_flag("LLAMA_Q4_IO_TIMING", false);
        }
    }
    {
        const std::string p = get_prop("debug.mobiinfer.apk_sha");
#if defined(__ANDROID__)
        cfg.q4_io_apk_sha = !p.empty() ? p : std::string("unset");
#else
        cfg.q4_io_apk_sha = !p.empty() ? p : get_str("Q4_IO_APK_SHA", "unset");
#endif
    }
    cfg.debug_parts                = get_flag("LLAMA_MOE_DEBUG_PARTS", false);
    cfg.sigsegv_bt                 = get_flag("LLAMA_MOE_SIGSEGV_BT", false);
    cfg.handoff_trace_path         = get_str("LLAMA_MOE_HANDOFF_TRACE");
    cfg.handoff_trace_capacity_raw = get_str("LLAMA_MOE_HANDOFF_TRACE_CAPACITY");
    cfg.prefetch_timing            = get_flag("LLAMA_MOE_PREFETCH_TIMING", false);
    cfg.prefetch_trace             = cfg.prefetch_timing && get_flag("LLAMA_MOE_PREFETCH_TRACE", false);
    cfg.log_every_step             = get_flag("LLAMA_MOE_LOG_EVERY_STEP", false);
    cfg.sweep_path                 = get_str("LLAMA_MOE_SWEEP");
    cfg.verify_slot                = get_flag("LLAMA_MOE_VERIFY_SLOT", false);
    cfg.verify_crc                 = get_flag("LLAMA_MOE_VERIFY_CRC", true);
    cfg.verify_crc_once            = get_flag("LLAMA_MOE_VERIFY_CRC_ONCE", true);
    cfg.verify_slab_release        = get_flag("LLAMA_MOE_VERIFY_SLAB_RELEASE", false);
    if (get_flag("LLAMA_MOE_DUMMY_READ", false)) {
        cfg.read_mode = 1;
    } else if (get_flag("LLAMA_MOE_SKIP_READ", false)) {
        cfg.read_mode = 2;
    } else {
        cfg.read_mode = 0;
    }
    {
        int v = 0;
        if (try_parse_int(get_raw("LLAMA_MOE_READ_DELAY_US"), v)) {
            cfg.read_delay_us = v;
        }
    }
    cfg.test_busy              = get_flag("LLAMA_MOE_TEST_BUSY", false);
    cfg.test_live_trim         = get_flag("LLAMA_MOE_TEST_LIVE_TRIM", false);
    cfg.test_fail_pool_publish = get_int_clamped("LLAMA_MOE_TEST_FAIL_POOL_PUBLISH", 0, 0, INT_MAX);

    return cfg;
}

std::string llama_moe_env_config::format_summary() const {
    std::string out;
    auto append = [&](const std::string & kv) {
        if (!out.empty()) {
            out += ", ";
        }
        out += kv;
    };

#if defined(__ANDROID__)
    constexpr bool k_default_pin_non_prime = true;
#else
    constexpr bool k_default_pin_non_prime = false;
#endif

    if (decode_window_set) {
        append("decode_window=set");
    }
    if (layer_windows_present) {
        append("layer_windows=set");
    }
    if (window_max_rows != 1) {
        append("window_max_rows=" + std::to_string(window_max_rows));
    }
    if (!htp_packed_dir.empty()) {
        append("htp_packed_dir=set");
    }
    if (!expert_order) {
        append("expert_order=0");
    }
    if (io_threads != 4) {
        append("io_threads=" + std::to_string(io_threads));
    }
    if (!io_pool) {
        append("io_pool=0");
    }
    if (o_direct_mode != 1) {
        append("o_direct=" + std::to_string(o_direct_mode));
    }
    if (!io_zerocopy_direct) {
        append("io_zerocopy_direct=0");
    }
    if (io_subexpert_split != 1) {
        append("io_subexpert_split=" + std::to_string(io_subexpert_split));
    }
    if (io_chunk_steal != 1) {
        append("io_chunk_steal=" + std::to_string(io_chunk_steal));
    }
    if (io_aio_mode != 0) {
        append("io_aio=" + std::to_string(io_aio_mode));
    }
    if (!io_demand_priority) {
        append("io_demand_priority=0");
    }
    if (!prefetch_cancel_stale) {
        append("prefetch_cancel_stale=0");
    }
    if (pin_non_prime != k_default_pin_non_prime) {
        append(std::string("pin_non_prime=") + (pin_non_prime ? "1" : "0"));
    }
    if (io_nice != 0) {
        append("io_nice=" + std::to_string(io_nice));
    }
    if (expert_ready) {
        append("expert_ready=1");
    }
    if (!evict_raw.empty()) {
        append("evict=" + evict_raw);
    }
    if (lookahead_prefetch) {
        append("lookahead=1(d=" + std::to_string(lookahead_depth) + ",h=" + std::to_string(lookahead_horizon) + ")");
    }
    if (!lookahead_adaptive) {
        append("lookahead_adaptive=0");
    }
    if (matmul_split != 0) {
        append("matmul_split=" + std::to_string(matmul_split));
    }
    if (ownership_group != 0) {
        append("ownership_group=" + std::to_string(ownership_group));
    }
    if (ownership_max_mib > 0) {
        append("ownership_max_mib=" + std::to_string(ownership_max_mib));
    }
    if (!park_window) {
        append("park_window=0");
    }
    if (prewarm_fill_empty) {
        append("prewarm_fill_empty=1");
    }
    if (!hot_cache_path.empty()) {
        append("hot_cache=set");
    }
    if (merge_reads != 0) {
        append("merge_reads=" + std::to_string(merge_reads));
    }
    if (merge_prefetch != 0) {
        append("merge_prefetch=" + std::to_string(merge_prefetch));
    }
    if (!dsp_slot_fastpath) {
        append("dsp_slot_fastpath=0");
    }
    if (dsp_slot_map_stage2) {
        append("dsp_stage2=1(streak=" + std::to_string(dsp_slot_map_stage2_streak) + ")");
    }
    if (decode_split_overlap == llama_moe::decode_split::mode::off) {
        append("decode_split=0");
    } else if (decode_split_overlap == llama_moe::decode_split::mode::on) {
        append("decode_split=1");
    }
    if (prefill_prefetch) {
        append("prefill_prefetch=1");
    }
    if (prefill_split) {
        append("prefill_split=1");
    }
    if (!prefill_dec_ram_hit) {
        append("prefill_dec_ram_hit=0");
    }
    if (!prefill_adaptive_io) {
        append("prefill_adaptive_io=0");
    }
    if (pf_delta_retain) {
        append("pf_delta_retain=1");
    }
    if (prefill_all_rows_present) {
        append("prefill_all_rows=" + std::to_string(prefill_all_rows_val));
    }
    if (prefill_pf_topk_present) {
        append("prefill_pf_topk=" + std::to_string(prefill_pf_topk_val));
    }
    if (!chunk_paging_raw.empty()) {
        append("chunk_paging=" + chunk_paging_raw);
    }
    if (chunk_prealloc) {
        append("chunk_prealloc=1");
    }
    if (chunk_progressive_boot) {
        append("progressive_boot=1");
    }
    if (!chunk_online_rebalance) {
        append("chunk_online_rebalance=0");
    }
    if (!verify_crc) {
        append("verify_crc=0");
    }
    if (!verify_crc_once) {
        append("verify_crc_once=0");
    }
    if (read_mode != 0) {
        append("read_mode=" + std::to_string(read_mode));
    }
    if (timing) {
        append("timing=1");
    }
    return out;
}

// ── Conditional strict validating accessors ──────────────────────────────────

int llama_moe_env_config::k8_backings() const {
    return llama_moe::env::parse_strict_int32(
        k8_backings_raw, 8, 2, 8,
        "LLAMA_MOE_K8_BACKINGS must be in [2,8]");
}

int llama_moe_env_config::k8_extended_backings() const {
    if (k8_extended_backings_raw.empty()) {
        return 0;
    }
    if (k8_extended_backings_raw.size() != 1 ||
        k8_extended_backings_raw[0] < '0' || k8_extended_backings_raw[0] > '7') {
        throw std::runtime_error("LLAMA_MOE_K8_EXTENDED_BACKINGS must be in [0,7]");
    }
    return k8_extended_backings_raw[0] - '0';
}

bool llama_moe_env_config::k8_premap() const {
    return llama_moe::env::parse_strict_bool("LLAMA_MOE_K8_PREMAP", k8_premap_raw, false);
}

bool llama_moe_env_config::pf_probation() const {
    return llama_moe::env::parse_strict_bool("LLAMA_MOE_PF_PROBATION", pf_probation_raw, false);
}

bool llama_moe_env_config::prefetch_h1_front() const {
    return llama_moe::env::parse_strict_bool("LLAMA_MOE_PREFETCH_H1_FRONT", prefetch_h1_front_raw, false);
}

bool llama_moe_env_config::prefetch_refresh() const {
    return llama_moe::env::parse_strict_bool("LLAMA_MOE_PREFETCH_REFRESH", prefetch_refresh_raw, false);
}

uint32_t llama_moe_env_config::expert_io_budget() const {
    if (expert_io_budget_raw.empty()) {
        return 0;
    }
    const char * text = expert_io_budget_raw.c_str();
    if (*text < '0' || *text > '9') {
        throw std::runtime_error("LLAMA_MOE_EXPERT_IO_BUDGET must be an integer in 0..64");
    }
    char * end = nullptr;
    errno = 0;
    const unsigned long parsed = std::strtoul(text, &end, 10);
    if (errno || !end || *end != '\0' || parsed > 64) {
        throw std::runtime_error("LLAMA_MOE_EXPERT_IO_BUDGET must be an integer in 0..64");
    }
    return (uint32_t) parsed;
}

bool llama_moe_env_config::chunk_paging_enabled() const {
    return llama_moe::env::parse_strict_bool("LLAMA_MOE_CHUNK_PAGING", chunk_paging_raw, false);
}

int32_t llama_moe_env_config::chunk_slots(bool default_global) const {
    return llama_moe::env::parse_strict_int32(
        chunk_slots_raw, default_global ? 11 : 10, 1, 64,
        "LLAMA_MOE_CHUNK_SLOTS must be an integer in [1,64]");
}

int32_t llama_moe_env_config::chunk_budget_mb() const {
    return llama_moe::env::parse_strict_int32(
        chunk_budget_mb_raw, 0, 0, INT32_MAX,
        "LLAMA_MOE_CHUNK_BUDGET_MB must be >= 0 (0 = full window)");
}

int32_t llama_moe_env_config::chunk_budget_chunks() const {
    return llama_moe::env::parse_strict_int32(
        chunk_budget_chunks_raw, 0, 0, 100000,
        "LLAMA_MOE_CHUNK_BUDGET_CHUNKS must be an integer in [0,100000]");
}

int64_t llama_moe_env_config::chunk_hot_age() const {
    return llama_moe::env::parse_strict_int64(
        chunk_hot_age_raw, 0, 0, INT64_MAX,
        "LLAMA_MOE_CHUNK_HOT_AGE must be >= 0");
}

int32_t llama_moe_env_config::chunk_ops_max(bool default_global) const {
    return llama_moe::env::parse_strict_int32(
        chunk_ops_max_raw, default_global ? 16 : 4, 1, 64,
        "LLAMA_MOE_CHUNK_OPS_MAX must be an integer in [1,64]");
}

int32_t llama_moe_env_config::chunk_max_maps() const {
    return llama_moe::env::parse_strict_int32(
        chunk_max_maps_raw, 200, 0, 100000,
        "LLAMA_MOE_CHUNK_MAX_MAPS must be an integer in [0,100000] (0 = off)");
}

int32_t llama_moe_env_config::chunk_grow_burst(bool default_global) const {
    return llama_moe::env::parse_strict_int32(
        chunk_grow_burst_raw, default_global ? 8 : 2, 1, 8,
        "LLAMA_MOE_CHUNK_GROW_BURST must be an integer in [1,8]");
}

int32_t llama_moe_env_config::chunk_tick_ms(bool default_global) const {
    return llama_moe::env::parse_strict_int32(
        chunk_tick_ms_raw, default_global ? 16 : 8, 0, 100,
        "LLAMA_MOE_CHUNK_TICK_MS must be an integer in [0,100] (0 = no time cap)");
}

int32_t llama_moe_env_config::chunk_grow_floor_mb() const {
    return llama_moe::env::parse_strict_int32(
        chunk_grow_floor_mb_raw, 0, 0, 65536,
        "LLAMA_MOE_CHUNK_GROW_FLOOR_MB must be an integer in [0,65536] (0 = off)");
}

int32_t llama_moe_env_config::chunk_boot_window() const {
    return llama_moe::env::parse_strict_int32(
        chunk_boot_window_raw, 64, 16, 256,
        "LLAMA_MOE_BOOT_WINDOW must be an integer in [16,256]");
}

int32_t llama_moe_env_config::chunk_boot_step_chunks() const {
    return llama_moe::env::parse_strict_int32(
        chunk_boot_step_chunks_raw, 8, 1, 32,
        "LLAMA_MOE_BOOT_STEP_CHUNKS must be an integer in [1,32]");
}

int32_t llama_moe_env_config::chunk_grow_high_mb() const {
    return llama_moe::env::parse_strict_int32(
        chunk_grow_high_mb_raw, 3072, 0, 65536,
        "LLAMA_MOE_CHUNK_GROW_HIGH_MB must be an integer in [0,65536]");
}

int32_t llama_moe_env_config::chunk_shrink_low_mb() const {
    return llama_moe::env::parse_strict_int32(
        chunk_shrink_low_mb_raw, 1536, 0, 65536,
        "LLAMA_MOE_CHUNK_SHRINK_LOW_MB must be an integer in [0,65536]");
}

void llama_moe_env_config::check_chunk_inline_map() const {
    if (chunk_inline_map) {
        throw std::runtime_error(
            "LLAMA_MOE_CHUNK_INLINE_MAP=1 is not supported: in-batch chunk mapping is known to "
            "trigger DSP 0x2e; it requires the P0 device probe. Keep it 0 (boundary-only paging).");
    }
}

int32_t llama_moe_env_config::chunk_pool_chunks(bool default_global) const {
    return llama_moe::env::parse_strict_int32(
        chunk_pool_chunks_raw, default_global ? 24 : 0, 0, 4096,
        "LLAMA_MOE_CHUNK_POOL_CHUNKS must be an integer in [0,4096]");
}

int32_t llama_moe_env_config::chunk_map_reserve() const {
    return llama_moe::env::parse_strict_int32(
        chunk_map_reserve_raw, 8, 0, 128,
        "LLAMA_MOE_CHUNK_MAP_RESERVE must be an integer in [0,128]");
}

int32_t llama_moe_env_config::chunk_pool_floor() const {
    return llama_moe::env::parse_strict_int32(
        chunk_pool_floor_raw, 0, 0, 4096,
        "LLAMA_MOE_CHUNK_POOL_FLOOR must be an integer in [0,4096]");
}

int32_t llama_moe_env_config::global_floor() const {
    return llama_moe::env::parse_strict_int32(
        global_floor_raw, 2, 1, 8,
        "LLAMA_MOE_GLOBAL_FLOOR must be an integer in [1,8]");
}

bool llama_moe_env_config::chunk_pool_dormant_trim() const {
    if (test_live_trim) {
        std::fprintf(stderr, "chunk-pool: WARN TEST_LIVE_TRIM=1: live trim is experimental and "
                "does not yet satisfy the full clone/HAP/worker ordering contract\n");
        return false;
    }
    return true;
}

bool llama_moe_env_config::has_legacy_paging_blocker() const {
    return k8_reclaim_present || k8_view_present ||
           slab_pool_present || slab_pool_prealloc_present ||
           slab_pool_budget_mb_present || slab_profile_present ||
           slab_experiment_present;
}

const char * llama_moe_env_config::first_incompatible_slab_env() const {
    if (slab_pool)                      return "LLAMA_MOE_SLAB_POOL";
    if (slab_pool_prealloc != 0)        return "LLAMA_MOE_SLAB_POOL_PREALLOC";
    if (!slab_pool_budget_mb_raw.empty() && slab_pool_budget_mb_raw != "0") return "LLAMA_MOE_SLAB_POOL_BUDGET_MB";
    if (!slab_profile.empty() && slab_profile != "0") return "LLAMA_MOE_SLAB_PROFILE";
    if (slab_experiment)                return "LLAMA_MOE_SLAB_EXPERIMENT";
    return nullptr;
}

std::set<int32_t> llama_moe_env_config::fixedva_layers() const {
    std::set<int32_t> out;
    if (fixedva_layers_raw.empty() || fixedva_layers_raw == "0") {
        return out;
    }
    const std::string & s = fixedva_layers_raw;
    const bool list = s.find(',') != std::string::npos || s.find('-') != std::string::npos;
    if (!list) {
        int n = 0;
        if (llama_moe::env::try_parse_int(s.c_str(), n) && n > 0) {
            for (int i = 0; i < n; ++i) out.insert(i);
        }
        return out;
    }
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t comma = s.find(',', pos);
        const std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!tok.empty()) {
            const size_t dash = tok.find('-');
            if (dash != std::string::npos && dash > 0 && dash + 1 < tok.size()) {
                int a = 0;
                int b = 0;
                if (llama_moe::env::try_parse_int(tok.substr(0, dash).c_str(), a) &&
                    llama_moe::env::try_parse_int(tok.substr(dash + 1).c_str(), b)) {
                    for (int i = std::min(a, b); i <= std::max(a, b); ++i) out.insert(i);
                }
            } else {
                int v = 0;
                if (llama_moe::env::try_parse_int(tok.c_str(), v)) {
                    out.insert(v);
                }
            }
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

std::vector<char> llama_moe_env_config::k8_split_layers(size_t count) const {
    std::vector<char> selected(count, 0);
    const bool ranges = !k8_split_layers_raw.empty();
    const char * spec = ranges ? k8_split_layers_raw.c_str() : k8_layer_raw.c_str();
    if (!spec || !*spec) {
        return selected;
    }
    if (ranges && std::strcmp(spec, "all") == 0) {
        std::fill(selected.begin(), selected.end(), 1);
        return selected;
    }
    auto index = [&]() {
        if (*spec < '0' || *spec > '9') {
            throw std::runtime_error("invalid K8 split layer list");
        }
        char * end = nullptr;
        const long v = std::strtol(spec, &end, 10);
        if (v < 0 || (size_t) v >= count) {
            throw std::runtime_error("K8 split layer out of range");
        }
        spec = end;
        return v;
    };
    for (;;) {
        const long lo = index();
        long hi = lo;
        if (ranges && *spec == '-') { ++spec; hi = index(); }
        if (hi < lo) {
            throw std::runtime_error("descending K8 split layer range");
        }
        for (long l = lo; l <= hi; ++l) selected[(size_t) l] = 1;
        if (!*spec) break;
        if (!ranges || *spec++ != ',') {
            throw std::runtime_error("invalid K8 split layer list");
        }
    }
    return selected;
}

void llama_moe_env_config::reject_inert_slot_manager_env() const {
    const auto reject = [](const char * name, const char * value, const char * hint = "") {
        throw std::runtime_error(
            std::string(name) + "=" + value +
            " is not supported with LLAMA_MOE_SHARED_DECODE=1: shared decode has its own ClassLRU "
            "and does not use the decode window or slot_manager" + hint);
    };
    if (!expert_ready_raw.empty() && expert_ready_raw != "0") {
        reject("LLAMA_MOE_EXPERT_READY", expert_ready_raw.c_str());
    }
    if (!evict_raw.empty() && evict_raw != "lru") {
        const auto parsed = llama_moe::config::parse_evict_spec(evict_raw.c_str(), "LLAMA_MOE_EVICT");
        reject("LLAMA_MOE_EVICT", evict_raw.c_str(),
               parsed.error.empty() ? "" : " (value must be lru | lfu | lfu<N> | lrfu | lrfu<H>)");
    }
    if (!evict_layers_raw.empty()) {
        reject("LLAMA_MOE_EVICT_LAYERS", evict_layers_raw.c_str(), " (per-layer eviction override)");
    }
    if (!expert_io_budget_raw.empty()) {
        if (std::strtoul(expert_io_budget_raw.c_str(), nullptr, 10) > 0) {
            reject("LLAMA_MOE_EXPERT_IO_BUDGET", expert_io_budget_raw.c_str());
        }
    }
    if (pf_probation_raw == "1") {
        reject("LLAMA_MOE_PF_PROBATION", pf_probation_raw.c_str());
    }
    if (prefetch_h1_front_raw == "1") {
        reject("LLAMA_MOE_PREFETCH_H1_FRONT", prefetch_h1_front_raw.c_str());
    }
}
