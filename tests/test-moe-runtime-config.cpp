// Dedicated host unit tests for single-point MoE runtime config parsing,
// Android property precedence, lookahead config lookup, dynamic re-read
// isolation, and deterministic [moe-cfg] summary formatting.

#include "llama-moe-env.h"
#include "llama-moe-lookahead-config.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

int g_failures = 0;

void check_cond(const char * expr, bool ok, int line) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(expr) check_cond(#expr, (bool)(expr), __LINE__)

struct ScopedEnv {
    std::string key;
    bool        had_prev = false;
    std::string prev_val;

    ScopedEnv(const char * k, const char * val) : key(k) {
        if (const char * old = std::getenv(k)) {
            had_prev = true;
            prev_val = old;
        }
        set(val);
    }

    ~ScopedEnv() {
        if (had_prev) {
            set(prev_val.c_str());
        } else {
            unset();
        }
    }

    void set(const char * val) const {
#ifdef _WIN32
        _putenv_s(key.c_str(), val ? val : "");
#else
        if (val) {
            setenv(key.c_str(), val, 1);
        } else {
            unsetenv(key.c_str());
        }
#endif
    }

    void unset() const {
#ifdef _WIN32
        _putenv_s(key.c_str(), "");
#else
        unsetenv(key.c_str());
#endif
    }

    ScopedEnv(const ScopedEnv &) = delete;
    ScopedEnv & operator=(const ScopedEnv &) = delete;
};

using kv_map = std::unordered_map<std::string, std::string>;

llama_moe_env_config parse_from_maps(const kv_map & env_map, const kv_map & prop_map = {}) {
    auto env_fn = [&](const char * name) -> const char * {
        if (!name) return nullptr;
        auto it = env_map.find(name);
        return it == env_map.end() ? nullptr : it->second.c_str();
    };
    auto prop_fn = [&](const char * name) -> std::string {
        if (!name) return std::string();
        auto it = prop_map.find(name);
        return it == prop_map.end() ? std::string() : it->second;
    };
    return llama_moe_env_config::from_lookup(env_fn, prop_fn);
}

void test_defaults_via_lookup() {
    const llama_moe_env_config cfg = parse_from_maps({});
    CHECK(!cfg.decode_window_set);
    CHECK(!cfg.layer_windows_present);
    CHECK(cfg.window_max_rows == 1);
    CHECK(cfg.htp_packed_dir.empty());
    CHECK(cfg.expert_order == true);
    CHECK(cfg.io_threads == 4);
    CHECK(cfg.io_pool == true);
    CHECK(cfg.o_direct_mode == 1);
    CHECK(!cfg.o_direct_auto_warn);
    CHECK(cfg.io_zerocopy_direct == true);
    CHECK(cfg.io_subexpert_split == 1);
    CHECK(cfg.io_chunk_steal == 1);
    CHECK(cfg.io_aio_mode == 0);
    CHECK(cfg.io_demand_priority == true);
    CHECK(cfg.prefetch_cancel_stale == true);
    CHECK(cfg.io_nice == 0);
    CHECK(!cfg.expert_ready);
    CHECK(cfg.live_union == true);
    CHECK(!cfg.lookahead_prefetch);
    CHECK(!cfg.lookahead_depth_present);
    CHECK(cfg.lookahead_depth == 8);
    CHECK(cfg.lookahead_horizon == 2);
    CHECK(cfg.lookahead_adaptive == true);
    CHECK(cfg.lookahead_adaptive_window == 4);
    CHECK(cfg.lookahead_adaptive_min_residency == 60);
    CHECK(cfg.prefetch_read == -1);
    CHECK(cfg.prefetch_queue == 4);
    CHECK(cfg.prefetch_workers == 0);
    CHECK(cfg.prefetch_max_rows == 1);
    CHECK(cfg.prefetch_unified == true);
    CHECK(cfg.matmul_split == 0);
    CHECK(cfg.ownership_group == 0);
    CHECK(cfg.park_window == true);
    CHECK(cfg.prewarm_pin == true);
    CHECK(cfg.prewarm_fill_empty == false);
    CHECK(cfg.hot_cache_path.empty());
    CHECK(cfg.shrunk_pf_cap == 8);
    CHECK(cfg.merge_reads == 0);
    CHECK(cfg.merge_prefetch == 0);
    CHECK(cfg.merge_max_experts == 4);
    CHECK(cfg.merge_scratch_bytes == 16u * 1024u * 1024u);
    CHECK(cfg.dsp_slot_fastpath == true);
    CHECK(cfg.dsp_slot_map_stage2 == false);
    CHECK(cfg.dsp_slot_map_stage2_streak == 6);
    CHECK(cfg.dsp_slot_map_stage2_warm_promote == false);
    CHECK(cfg.decode_split_overlap == llama_moe::decode_split::mode::auto_mode);
    CHECK(cfg.decode_split_defer_lookahead == true);
    CHECK(!cfg.prefill_prefetch);
    CHECK(!cfg.prefill_split);
    CHECK(cfg.prefill_dec_ram_hit == true);
    CHECK(std::fabs(cfg.prefill_pf_budget_mult - 1.15) < 1e-9);
    CHECK(cfg.prefill_adaptive_io == true);
    CHECK(cfg.prefill_delta_prealloc == true);
    CHECK(cfg.prefill_delta_interleaved == false);
    CHECK(cfg.prefill_max_run_experts == 8);
    CHECK(cfg.prefill_max_run_mb == 8);
    CHECK(cfg.chunk_online_rebalance == true);
    CHECK(cfg.verify_crc == true);
    CHECK(cfg.verify_crc_once == true);
    CHECK(cfg.read_mode == 0);
    CHECK(cfg.q4_io_apk_sha == "unset");
    CHECK(cfg.format_summary().empty());
}

void test_overrides_and_clamping() {
    // Valid overrides
    {
        const kv_map env = {
            {"LLAMA_MOE_DECODE_WINDOW", "64"},
            {"LLAMA_MOE_WINDOW_MAX_ROWS", "6"},
            {"LLAMA_MOE_HTP_PACKED_DIR", "/tmp/experts"},
            {"LLAMA_MOE_EXPERT_ORDER", "0"},
            {"LLAMA_MOE_IO_THREADS", "8"},
            {"LLAMA_MOE_O_DIRECT", "auto"},
            {"LLAMA_MOE_IO_AIO", "4"},
            {"LLAMA_MOE_IO_NICE", "10"},
            {"LLAMA_MOE_LOOKAHEAD_PREFETCH", "1"},
            {"LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "12"},
            {"LLAMA_MOE_LOOKAHEAD_HORIZON", "4"},
            {"LLAMA_MOE_PREFETCH_QUEUE", "16"},
            {"LLAMA_MOE_PREFETCH_WORKERS", "6"},
            {"LLAMA_MOE_MERGE_READS", "2"},
            {"LLAMA_MOE_MERGE_PREFETCH", "1"},
            {"LLAMA_MOE_MERGE_MAX_EXPERTS", "12"},
            {"LLAMA_MOE_MERGE_SCRATCH_MB", "32"},
            {"LLAMA_MOE_DECODE_SPLIT_OVERLAP", "0"},
            {"LLAMA_MOE_PREFILL_PREFETCH", "1"},
            {"LLAMA_MOE_PREFILL_DELTA_INTERLEAVED", "1"},
            {"LLAMA_MOE_PREFILL_PF_BUDGET", "2.5"},
            {"LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS", "256"},
            {"LLAMA_MOE_PREFILL_PREFETCH_TOPK", "12"},
            {"LLAMA_MOE_PREFILL_WARM_ROWS", "512"},
            {"LLAMA_MOE_CHUNK_PAGING", "1"},
            {"LLAMA_MOE_CHUNK_ONLINE_REBALANCE", "0"},
            {"LLAMA_MOE_SKIP_READ", "1"},
        };
        const auto cfg = parse_from_maps(env);
        CHECK(cfg.decode_window_set);
        CHECK(cfg.window_max_rows == 6);
        CHECK(cfg.htp_packed_dir == "/tmp/experts");
        CHECK(cfg.expert_order == false);
        CHECK(cfg.io_threads == 8);
        CHECK(cfg.o_direct_mode == 1);
        CHECK(cfg.o_direct_auto_warn == true);
        CHECK(cfg.io_aio_mode == 4);
        CHECK(cfg.io_nice == 10);
        CHECK(cfg.lookahead_prefetch == true);
        CHECK(cfg.lookahead_depth_present == true);
        CHECK(cfg.lookahead_depth == 12);
        CHECK(cfg.lookahead_horizon == 4);
        CHECK(cfg.prefetch_queue == 16);
        CHECK(cfg.prefetch_workers == 6);
        CHECK(cfg.merge_reads == 2);
        CHECK(cfg.merge_prefetch == 1);
        CHECK(cfg.merge_max_experts == 12);
        CHECK(cfg.merge_scratch_bytes == 32u * 1024u * 1024u);
        CHECK(cfg.decode_split_overlap == llama_moe::decode_split::mode::off);
        CHECK(cfg.prefill_prefetch == true);
        CHECK(cfg.prefill_delta_interleaved == true);
        CHECK(std::fabs(cfg.prefill_pf_budget_mult - 2.5) < 1e-9);
        CHECK(cfg.prefill_all_rows_present && cfg.prefill_all_rows_val == 256);
        CHECK(cfg.prefill_pf_topk_present && cfg.prefill_pf_topk_val == 12);
        CHECK(cfg.prefill_warm_rows_present && cfg.prefill_warm_rows_val == 512);
        CHECK(cfg.chunk_paging_enabled() == true);
        CHECK(cfg.chunk_online_rebalance == false);
        CHECK(cfg.read_mode == 2);
    }

    // Invalid / out-of-range clamping & fallbacks
    {
        const kv_map env = {
            {"LLAMA_MOE_IO_THREADS", "999"},
            {"LLAMA_MOE_O_DIRECT", "false"},
            {"LLAMA_MOE_EXPERT_ORDER", "1"},
            {"LLAMA_MOE_WINDOW_MAX_ROWS", "-5"},
            {"LLAMA_MOE_IO_AIO", "99"},
            {"LLAMA_MOE_IO_NICE", "50"},
            {"LLAMA_MOE_LOOKAHEAD_HORIZON", "99"},
            {"LLAMA_MOE_PREFETCH_QUEUE", "-1"},
            {"LLAMA_MOE_PREFETCH_WORKERS", "128"},
            {"LLAMA_MOE_MERGE_READS", "9"},
            {"LLAMA_MOE_MERGE_PREFETCH", "-3"},
            {"LLAMA_MOE_MERGE_MAX_EXPERTS", "0"},
            {"LLAMA_MOE_MERGE_SCRATCH_MB", "9999"},
            {"LLAMA_MOE_PREFILL_PF_BUDGET", "not-a-number"},
            {"LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS", "999999"},
            {"LLAMA_MOE_PREFILL_PREFETCH_TOPK", "0"},
            {"LLAMA_MOE_PREFILL_WARM_ROWS", "5000"},
            {"LLAMA_MOE_CHUNK_POOL_RELEASE_COMPACT_HOT_AGE", "0"},
        };
        const auto cfg = parse_from_maps(env);
        CHECK(cfg.io_threads == 4);
        CHECK(cfg.o_direct_mode == 0);
        CHECK(cfg.expert_order == true);
        CHECK(cfg.window_max_rows == 1);
        CHECK(cfg.io_aio_mode == 8);
        CHECK(cfg.io_nice == 19);
        CHECK(cfg.lookahead_horizon == 8);
        CHECK(cfg.prefetch_queue == 4);
        CHECK(cfg.prefetch_workers == 0);
        CHECK(cfg.merge_reads == 2);
        CHECK(cfg.merge_prefetch == 0);
        CHECK(cfg.merge_max_experts == 1);
        CHECK(cfg.merge_scratch_bytes == 256u * 1024u * 1024u);
        CHECK(std::fabs(cfg.prefill_pf_budget_mult - 1.15) < 1e-9);
        CHECK(cfg.prefill_all_rows_present && cfg.prefill_all_rows_val == 65536);
        CHECK(!cfg.prefill_pf_topk_present);
        CHECK(cfg.prefill_warm_rows_present && cfg.prefill_warm_rows_val == 1024);
        CHECK(cfg.chunk_pool_release_compact_hot_age == 1);
    }

    // DUMMY_READ takes priority over SKIP_READ
    {
        const kv_map env = {
            {"LLAMA_MOE_DUMMY_READ", "1"},
            {"LLAMA_MOE_SKIP_READ", "1"},
        };
        CHECK(parse_from_maps(env).read_mode == 1);
    }

    // Explicit LLAMA_MOE_OWNERSHIP_GROUP=0 preserves ownership_group_present=true
    // so 32-bit Hexagon VMEM targets honor explicit =0 instead of defaulting to 1.
    {
        const auto cfg_unset = parse_from_maps({});
        CHECK(!cfg_unset.ownership_group_present && cfg_unset.ownership_group == 0);
        const auto cfg_zero = parse_from_maps({{"LLAMA_MOE_OWNERSHIP_GROUP", "0"}});
        CHECK(cfg_zero.ownership_group_present && cfg_zero.ownership_group == 0);
        const auto cfg_four = parse_from_maps({{"LLAMA_MOE_OWNERSHIP_GROUP", "4"}});
        CHECK(cfg_four.ownership_group_present && cfg_four.ownership_group == 4);
    }

    // LLAMA_MOE_OWNERSHIP_MAX_MIB parsing & clamping [0, 16384]
    {
        CHECK(parse_from_maps({}).ownership_max_mib == 0);
        CHECK(parse_from_maps({{"LLAMA_MOE_OWNERSHIP_MAX_MIB", "-5"}}).ownership_max_mib == 0);
        CHECK(parse_from_maps({{"LLAMA_MOE_OWNERSHIP_MAX_MIB", "abc"}}).ownership_max_mib == 0);
        CHECK(parse_from_maps({{"LLAMA_MOE_OWNERSHIP_MAX_MIB", "450"}}).ownership_max_mib == 450);
        CHECK(parse_from_maps({{"LLAMA_MOE_OWNERSHIP_MAX_MIB", "20000"}}).ownership_max_mib == 16384);
    }
}

void test_prop_precedence() {
    const kv_map env = {
        {"LLAMA_MOE_IO_SUBEXPERT_SPLIT", "0"},
        {"LLAMA_MOE_IO_CHUNK_STEAL", "0"},
        {"LLAMA_MOE_LOOKAHEAD_ADAPTIVE", "1"},
        {"LLAMA_MOE_LOOKAHEAD_ADAPTIVE_WINDOW", "10"},
        {"LLAMA_MOE_LOOKAHEAD_ADAPTIVE_MIN_RESIDENCY", "80"},
        {"LLAMA_MOE_DSP_SLOT_MAP_STAGE2", "0"},
        {"LLAMA_MOE_DSP_STAGE2_STREAK", "2"},
        {"LLAMA_MOE_DSP_STAGE2_WARM_PROMOTE", "0"},
        {"LLAMA_MOE_DECODE_SPLIT_OVERLAP", "0"},
        {"LLAMA_Q4_IO_TIMING", "0"},
        {"Q4_IO_APK_SHA", "env-sha"},
    };
    const kv_map props = {
        {"debug.mobiinfer.moe_io_subexpert_split", "2"},
        {"debug.mobiinfer.moe_io_chunk_steal", "2"},
        {"debug.mobiinfer.moe_lookahead_adaptive", "false"},
        {"debug.mobiinfer.moe_lookahead_adaptive_window", "16"},
        {"debug.mobiinfer.moe_lookahead_adaptive_min_residency", "45"},
        {"debug.mobiinfer.moe_dsp_slot_map_stage2", "1"},
        {"debug.mobiinfer.moe_dsp_stage2_streak", "12"},
        {"debug.mobiinfer.moe_dsp_stage2_warm_promote", "true"},
        {"debug.mobiinfer.moe_decode_split_overlap", "1"},
        {"debug.mobiinfer.q4_io_timing", "1"},
        {"debug.mobiinfer.apk_sha", "prop-sha"},
    };
    const auto cfg = parse_from_maps(env, props);
    CHECK(cfg.io_subexpert_split == 2);
    CHECK(cfg.io_chunk_steal == 2);
    CHECK(cfg.lookahead_adaptive == false);
    CHECK(cfg.lookahead_adaptive_window == 16);
    CHECK(cfg.lookahead_adaptive_min_residency == 45);
    CHECK(cfg.dsp_slot_map_stage2 == true);
    CHECK(cfg.dsp_slot_map_stage2_streak == 12);
    CHECK(cfg.dsp_slot_map_stage2_warm_promote == true);
    CHECK(cfg.decode_split_overlap == llama_moe::decode_split::mode::on);
    CHECK(cfg.q4_io_timing == true);
    CHECK(cfg.q4_io_apk_sha == "prop-sha");

    // Invalid prop for strtol-backed streak falls back to default 6 (not env)
    const kv_map bad_prop = {
        {"debug.mobiinfer.moe_dsp_stage2_streak", "bad"},
    };
    const auto cfg_bad = parse_from_maps(env, bad_prop);
    CHECK(cfg_bad.dsp_slot_map_stage2_streak == 6);
}

void test_lookahead_momentum_from_lookup() {
    auto parse_mom = [](int32_t horizon, int32_t max_rows, const kv_map & env, const kv_map & props = {}) {
        auto env_fn = [&](const char * k) -> const char * {
            auto it = env.find(k);
            return it == env.end() ? nullptr : it->second.c_str();
        };
        auto prop_fn = [&](const char * k) -> std::string {
            auto it = props.find(k);
            return it == props.end() ? std::string() : it->second;
        };
        return llama_moe::lookahead_momentum_config::from_lookup(horizon, max_rows, env_fn, prop_fn);
    };

    const auto dflt = parse_mom(2, 6, {});
    CHECK(dflt.enabled == true);
    CHECK(std::fabs(dflt.gamma_gdn - 0.50f) < 1e-6f);
    CHECK(std::fabs(dflt.gamma_full - 0.75f) < 1e-6f);
    CHECK(std::fabs(dflt.row_decay - 0.75f) < 1e-6f);
    CHECK(dflt.max_horizons == 2);
    CHECK(dflt.max_rows == 6);

    // Env overrides prop for lookahead_momentum_config; invalid float falls back; bounds clamp
    const auto custom = parse_mom(
        9, 32,
        {
            {"LLAMA_MOE_LOOKAHEAD_MOMENTUM", "1"},
            {"LLAMA_MOE_LOOKAHEAD_MOMENTUM_GAMMA_GDN", "5.0"},
            {"LLAMA_MOE_LOOKAHEAD_MOMENTUM_GAMMA_FULL", "nan"},
            {"LLAMA_MOE_LOOKAHEAD_MOMENTUM_ROW_DECAY", "-0.5"},
        },
        {
            {"debug.mobiinfer.lookahead_momentum", "0"},
        });
    CHECK(custom.enabled == true);
    CHECK(std::fabs(custom.gamma_gdn - 1.50f) < 1e-6f);
    CHECK(std::fabs(custom.gamma_full - 0.75f) < 1e-6f);
    CHECK(std::fabs(custom.row_decay - 0.0f) < 1e-6f);
    CHECK(custom.max_horizons == 4);
    CHECK(custom.max_rows == 16);

    // Prop takes effect when env is unset
    const auto prop_only = parse_mom(0, 0, {}, {{"debug.mobiinfer.lookahead_momentum", "off"}});
    CHECK(prop_only.enabled == false);
    CHECK(prop_only.max_horizons == 1);
    CHECK(prop_only.max_rows == 1);

    // Standalone boolean parser helper semantics
    CHECK(llama_moe::detail::parse_bool_str("true", false));
    CHECK(llama_moe::detail::parse_bool_str("YES", false));
    CHECK(!llama_moe::detail::parse_bool_str("0", true));
    CHECK(!llama_moe::detail::parse_bool_str("off", true));
    CHECK(llama_moe::detail::parse_bool_str("garbage", true));
    CHECK(!llama_moe::detail::parse_bool_str(nullptr, false));
}

void test_dynamic_reread_isolation() {
    ScopedEnv g_threads("LLAMA_MOE_IO_THREADS", nullptr);
    ScopedEnv g_odirect("LLAMA_MOE_O_DIRECT", nullptr);
    ScopedEnv g_order("LLAMA_MOE_EXPERT_ORDER", nullptr);
    ScopedEnv g_rebal("LLAMA_MOE_CHUNK_ONLINE_REBALANCE", nullptr);
    ScopedEnv g_merge_pf("LLAMA_MOE_MERGE_PREFETCH", nullptr);
    ScopedEnv g_la("LLAMA_MOE_LOOKAHEAD_PREFETCH", nullptr);
    ScopedEnv g_cp("LLAMA_MOE_CHUNK_PAGING", nullptr);

    const auto c0 = llama_moe_env_config::from_env();
    CHECK(c0.io_threads == 4);
    CHECK(c0.o_direct_mode == 1);
    CHECK(c0.expert_order == true);
    CHECK(llama_moe::env::expert_order_enabled() == true);
    CHECK(c0.chunk_online_rebalance == true);
    CHECK(c0.merge_prefetch == 0);
    CHECK(!c0.lookahead_prefetch);
    CHECK(!c0.chunk_paging_enabled());

    g_threads.set("12");
    g_odirect.set("0");
    g_order.set("0");
    g_rebal.set("0");
    g_merge_pf.set("2");
    g_la.set("1");
    g_cp.set("1");

    const auto c1 = llama_moe_env_config::from_env();
    CHECK(c1.io_threads == 12);
    CHECK(c1.o_direct_mode == 0);
    CHECK(c1.expert_order == false);
    CHECK(llama_moe::env::expert_order_enabled() == false);
    CHECK(c1.chunk_online_rebalance == false);
    CHECK(c1.merge_prefetch == 2);
    CHECK(c1.lookahead_prefetch == true);
    CHECK(c1.chunk_paging_enabled() == true);

    // Mutate back within same process: must observe new values immediately (no static cache)
    g_threads.set("6");
    g_order.set("1");
    g_rebal.set("1");
    g_merge_pf.set("0");

    const auto c2 = llama_moe_env_config::from_env();
    CHECK(c2.io_threads == 6);
    CHECK(c2.expert_order == true);
    CHECK(llama_moe::env::expert_order_enabled() == true);
    CHECK(c2.chunk_online_rebalance == true);
    CHECK(c2.merge_prefetch == 0);
}

void test_format_summary() {
    CHECK(parse_from_maps({}).format_summary().empty());

    const kv_map env = {
        {"LLAMA_MOE_IO_THREADS", "8"},
        {"LLAMA_MOE_O_DIRECT", "0"},
        {"LLAMA_MOE_EXPERT_ORDER", "0"},
        {"LLAMA_MOE_LOOKAHEAD_PREFETCH", "1"},
        {"LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "4"},
        {"LLAMA_MOE_LOOKAHEAD_HORIZON", "3"},
        {"LLAMA_MOE_MERGE_PREFETCH", "2"},
        {"LLAMA_MOE_DSP_SLOT_MAP_STAGE2", "1"},
        {"LLAMA_MOE_DSP_STAGE2_STREAK", "3"},
        {"LLAMA_MOE_DECODE_SPLIT_OVERLAP", "0"},
        {"LLAMA_MOE_CHUNK_PAGING", "1"},
        {"LLAMA_MOE_CHUNK_ONLINE_REBALANCE", "0"},
        {"LLAMA_MOE_OWNERSHIP_GROUP", "4"},
        {"LLAMA_MOE_OWNERSHIP_MAX_MIB", "450"},
    };
    const std::string s1 = parse_from_maps(env).format_summary();
    const std::string s2 = parse_from_maps(env).format_summary();
    CHECK(s1 == s2);
    CHECK(s1.find("expert_order=0") != std::string::npos);
    CHECK(s1.find("io_threads=8") != std::string::npos);
    CHECK(s1.find("o_direct=0") != std::string::npos);
    CHECK(s1.find("lookahead=1(d=4,h=3)") != std::string::npos);
    CHECK(s1.find("merge_prefetch=2") != std::string::npos);
    CHECK(s1.find("dsp_stage2=1(streak=3)") != std::string::npos);
    CHECK(s1.find("decode_split=0") != std::string::npos);
    CHECK(s1.find("chunk_paging=1") != std::string::npos);
    CHECK(s1.find("chunk_online_rebalance=0") != std::string::npos);
    CHECK(s1.find("ownership_group=4") != std::string::npos);
    CHECK(s1.find("ownership_max_mib=450") != std::string::npos);
}

} // namespace

int main() {
    test_defaults_via_lookup();
    test_overrides_and_clamping();
    test_prop_precedence();
    test_lookahead_momentum_from_lookup();
    test_dynamic_reread_isolation();
    test_format_summary();

    if (g_failures == 0) {
        std::printf("test-moe-runtime-config: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "test-moe-runtime-config: %d FAILURE(S)\n", g_failures);
    return 1;
}
