// Deterministic host unit tests for single-point Hexagon backend configuration
// (ggml/src/ggml-hexagon/ggml-hexagon-config.{h,cpp}).

#include "ggml-hexagon-config.h"
#include "ggml-hexagon-skel.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

using EnvMap = std::map<std::string, std::string>;

ggml_hexagon_env_lookup_fn make_lookup(const EnvMap & env) {
    return [&env](const char * key) -> const char * {
        auto it = env.find(key);
        return it == env.end() ? nullptr : it->second.c_str();
    };
}

bool has_warning_substr(const std::vector<std::string> & warnings, const char * needle) {
    for (const auto & w : warnings) {
        if (w.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

void test_int_hmx() {
    using hmx_config = ggml_hexagon_int_hmx_config;
    CHECK(!hmx_config::auto_experts(511, 8, 256), "Too few rows for top-8");
    CHECK(hmx_config::auto_experts(512, 8, 64), "Top-8 can share the activation cache");
    CHECK(!hmx_config::auto_experts(512, 8, 256), "Too few tokens per expert");
    CHECK(!hmx_config::auto_experts(2047, 8, 256), "Top-8 below one full tile per expert");
    CHECK(hmx_config::auto_experts(2048, 8, 256), "Top-8 reaches one full tile per expert");
    CHECK(!hmx_config::auto_experts(2048, 8, 257), "Count the last partial group of experts");
    CHECK(!hmx_config::auto_experts(4096, 0, 256), "Reject missing routes");
    CHECK(!hmx_config::auto_experts(4096, 8, 0), "Reject missing experts");
    CHECK(!hmx_config::auto_experts(512, 4, 16), "Too few rows for top-4");
    CHECK(!hmx_config::auto_experts(1024, 4, 256), "Sparse top-4 stays on FP16");
    CHECK(hmx_config::auto_experts(4096, 4, 256), "Large top-4 prefill");
    CHECK(!hmx_config::auto_experts(1024, 2, 64), "Sparse top-2 stays on FP16");
    CHECK(hmx_config::auto_experts(1024, 2, 16), "Small expert set with long top-2 prefill");
    CHECK(!hmx_config::auto_experts(2048, 1, 16), "One route cannot reuse A8 rows");
    for (const auto & entry : std::map<std::string, int>{{"0", 0}, {"1", 64}, {"256", 8}, {"512", 16},
                                                      {"1024", 32}, {"2048", 64}, {"4096", 128}, {"auto", 64}, {"512bad", 0}, {"32", 0}}) {
        const EnvMap env = {{"GGML_HEXAGON_INT_HMX", entry.first}, {"GGML_HEXAGON_INT_HMX_FWHT", "1"},
                            {"GGML_HEXAGON_INT_HMX_MOE", "1"}};
        const auto cfg = ggml_hexagon_config_parse(81, make_lookup(env), false);
        const auto & hmx = cfg.int_hmx;
        CHECK(hmx.group_tiles == entry.second, "INT HMX group %s", entry.first.c_str());
        CHECK(hmx.automatic == (entry.first == "auto"), "INT HMX auto %s", entry.first.c_str());
        CHECK(hmx.fwht, "FWHT enabled");
        CHECK(hmx.enabled(true) == (entry.second != 0), "Expert INT HMX requires a valid group");
        CHECK(hmx.enabled(false) == (entry.second != 0), "Dense INT HMX requires a valid group");
        CHECK((hmx.snapshot_id() != 0) == (entry.second != 0), "Only active modes change the snapshot key");
        CHECK(has_warning_substr(cfg.warnings, "invalid GGML_HEXAGON_INT_HMX") ==
              (entry.second == 0 && entry.first != "0"), "INT HMX warning %s", entry.first.c_str());
    }
    std::set<uint32_t> ids;
    for (const char * group : {"256", "512", "1024", "2048", "4096", "auto"}) {
        for (const char * scope : {"0", "1", "only"}) {
            for (const char * fwht : {"0", "1"}) {
                EnvMap config = {{"GGML_HEXAGON_INT_HMX", group}, {"GGML_HEXAGON_INT_HMX_MOE", scope},
                                 {"GGML_HEXAGON_INT_HMX_FWHT", fwht}};
                const auto id = ggml_hexagon_config_parse(79, make_lookup(config), false).int_hmx.snapshot_id();
                CHECK(id && ids.insert(id).second, "Separate KV snapshot for group=%s scope=%s fwht=%s", group, scope, fwht);
                if (std::string(group) == "2048") {
                    config["GGML_HEXAGON_INT_HMX"] = "1";
                    CHECK(ggml_hexagon_config_parse(79, make_lookup(config), false).int_hmx.snapshot_id() == id,
                          "Numeric aliases share a snapshot key");
                }
            }
        }
    }
    EnvMap env = {{"GGML_HEXAGON_INT_HMX", "auto"}};
    auto cfg = ggml_hexagon_config_parse(79, make_lookup(env), false);
    CHECK(cfg.int_hmx.enabled(false) && !cfg.int_hmx.enabled(true), "Auto only changes dense projections by default");
    EnvMap dynamic;
    const auto model_key = [&](bool repack, int rows = 0, bool pipeline = true) {
        return ggml_hexagon_cfg_int_hmx_snapshot_id(cfg.int_hmx, repack, rows, pipeline, make_lookup(dynamic));
    };
    CHECK(model_key(false) != model_key(true), "Disabling runtime repack can prevent integer prefill");
    const auto policy = ggml_hexagon_config_int_hmx_policy(cfg);
    CHECK(policy == cfg.int_hmx_policy, "Capture immutable settings during registration");
    cfg.opfusion = 0;
    CHECK(ggml_hexagon_config_int_hmx_policy(cfg) != policy, "Unfused projections can select a different path");
    cfg.opfusion = (1ULL << 32) | 1;
    CHECK(ggml_hexagon_config_int_hmx_policy(cfg) != policy, "Include the high bits of the fusion mask");
    cfg.opfusion = 1;
    cfg.opfilter = "MUL_MAT";
    CHECK(ggml_hexagon_config_int_hmx_policy(cfg) != policy, "An operator filter can force CPU fallback");
    CHECK(model_key(true, 4096, false) == model_key(true), "Expert dispatch cannot affect dense-only settings");
    env["GGML_HEXAGON_INT_HMX_MOE"] = "only";
    cfg = ggml_hexagon_config_parse(79, make_lookup(env), false);
    CHECK(!cfg.int_hmx.enabled(false) && cfg.int_hmx.enabled(true), "Expert-only scope leaves attention unchanged");
    const auto expert_key = model_key(true);
    CHECK(model_key(true, 32) == expert_key, "HVX window below the integer kernel minimum");
    CHECK(model_key(true, 64) != expert_key, "HVX can now replace a 64-row integer projection");
    CHECK(model_key(true, 4096) != model_key(true, 64), "Keep the full HVX override range");
    dynamic["GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS"] = "64";
    CHECK(model_key(true) != expert_key, "Re-read the model-specific HVX override");
    dynamic["GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS"] = "4097";
    CHECK(model_key(true) == expert_key, "Ignore invalid HVX windows like the solver");
    dynamic["GGML_HEXAGON_MOE_HMX_PIPELINE"] = "0";
    CHECK(model_key(true) != expert_key, "Separate the serial and pipelined expert paths");
    cfg.int_hmx = {};
    CHECK(model_key(false, 4096, false) == 0, "Preserve the original namespace when integer HMX is off");
    for (const auto & disable : EnvMap{{"GGML_HEXAGON_NHMX", "0"}, {"GGML_HEXAGON_MM_SELECT", "1"}}) {
        auto forced = env;
        forced.insert(disable);
        forced["GGML_HEXAGON_INT_HMX_MOE"] = "1";
        forced["GGML_HEXAGON_INT_HMX_FWHT"] = "1";
        const auto off = ggml_hexagon_config_parse(79, make_lookup(forced), false);
        CHECK(!off.int_hmx.enabled(false) && !off.int_hmx.enabled(true) && off.int_hmx.snapshot_id() == 0 &&
                  off.int_hmx_policy.empty(),
              "Forced-off HMX leaves integer projections and KV suffix disabled");
        CHECK(has_warning_substr(off.warnings, "HMX matmul disabled"), "Explain the inactive INT HMX switch");
    }
    env["GGML_HEXAGON_INT_HMX_MOE"] = "only1";
    env["GGML_HEXAGON_INT_HMX_FWHT"] = "1foo";
    cfg = ggml_hexagon_config_parse(79, make_lookup(env), false);
    CHECK(!cfg.int_hmx.enabled(true) && !cfg.int_hmx.fwht, "Invalid switches stay off");
    CHECK(has_warning_substr(cfg.warnings, "invalid GGML_HEXAGON_INT_HMX_MOE"), "Invalid expert switch warning");
    CHECK(has_warning_substr(cfg.warnings, "invalid GGML_HEXAGON_INT_HMX_FWHT"), "Invalid FWHT switch warning");
}

void test_arch_defaults() {
    const EnvMap empty;
    const auto lookup = make_lookup(empty);

    // v73: 3000 MiB vmem, dma64 off
    const auto c73 = ggml_hexagon_config_parse(73, lookup, false);
    CHECK(!c73.int_hmx.enabled(false) && !c73.int_hmx.fwht && !c73.int_hmx.enabled(true), "INT HMX defaults off");
    CHECK(c73.arch == 73, "v73 arch");
    CHECK(c73.vmem == 3000ul * 1024 * 1024, "v73 default vmem is 3000 MiB");
    CHECK(!c73.dma64, "v73 default dma64 is false");
    CHECK(c73.devices.size() == 1 && c73.devices[0].name == "HTP0", "v73 default device is HTP0");
    CHECK(c73.power_mode == HTP_POWER_MODE_BURST, "default power mode is burst");
    CHECK(c73.oppoll == 0, "default oppoll is 0");
    CHECK(c73.opfusion == 1, "default opfusion is 1");
    CHECK(c73.vtcm_pin == 1, "default vtcm_pin is 1");
    CHECK(c73.graph_cache_entries == (int) GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES, "default graph cache entries");
    CHECK(c73.compiled_batch_cache == 1, "default compiled_batch_cache is 1");
    CHECK(c73.moe_hmx_pipeline, "default moe_hmx_pipeline is true");
    CHECK(!c73.moe_hmx_serial, "default moe_hmx_serial is false");
    CHECK(c73.hmx_smallm_pipeline, "default hmx_smallm_pipeline is true");
    CHECK(!c73.disable_vec_dot_32x4, "default 4-row enabled");
    CHECK(c73.warnings.empty(), "empty env produces zero warnings");
    CHECK(c73.non_default_overrides.empty(), "empty env produces zero overrides");

    // v79: HTP_OP_MAX_VMEM_DEFAULT, dma64 still off
    const auto c79 = ggml_hexagon_config_parse(79, lookup, false);
    CHECK(c79.vmem == HTP_OP_MAX_VMEM_DEFAULT, "v79 default vmem");
    CHECK(!c79.dma64, "v79 default dma64 is false");

    // v81 / v85: HTP_OP_MAX_VMEM_DEFAULT, dma64 on
    const auto c81 = ggml_hexagon_config_parse(81, lookup, false);
    CHECK(c81.vmem == HTP_OP_MAX_VMEM_DEFAULT, "v81 default vmem");
    CHECK(c81.dma64, "v81 default dma64 is true");

    const auto c85 = ggml_hexagon_config_parse(85, lookup, false);
    CHECK(c85.dma64, "v85 default dma64 is true");

    // Summary formatting with all defaults is single-line and deterministic
    const std::string s81 = ggml_hexagon_config_format_summary(c81);
    CHECK(s81.find("[hexagon-cfg] arch=v81 ndev=1") == 0, "summary prefix matches: %s", s81.c_str());
    CHECK(s81.find("dma64=1") != std::string::npos, "summary includes dma64=1");
    CHECK(s81.find("power=burst") != std::string::npos, "summary includes power=burst");
    CHECK(s81.find("overrides=none") != std::string::npos, "summary includes overrides=none");
    CHECK(s81.find('\n') == std::string::npos, "summary is strictly single-line");
}

void test_arch_override_parsing() {
    auto check_arch = [](const char * raw, int expect_arch, bool expect_override, bool expect_warn) {
        EnvMap env;
        if (raw) env["GGML_HEXAGON_ARCH"] = raw;
        bool has_ov = false;
        std::vector<std::string> warnings;
        const int a = ggml_hexagon_config_parse_arch_override(make_lookup(env), &has_ov, &warnings);
        CHECK(a == expect_arch, "arch '%s' -> %d (got %d)", raw ? raw : "(null)", expect_arch, a);
        CHECK(has_ov == expect_override, "arch '%s' has_override=%d", raw ? raw : "(null)", (int) has_ov);
        CHECK(!warnings.empty() == expect_warn, "arch '%s' warn=%d", raw ? raw : "(null)", (int) !warnings.empty());
    };
    check_arch(nullptr, 0, false, false);
    check_arch("",      0, false, false);
    check_arch("v79",  79, true,  false);
    check_arch("V81",  81, true,  false);
    check_arch("85",   85, true,  false);
    check_arch("0x4f", 79, true,  false);
    check_arch("v",     0, false, true);
    check_arch("abc",   0, false, true);
    check_arch("81x",   0, false, true);
}

void test_arch_probe_policy() {
    auto check = [](int raw, std::optional<int> requested, int expected, bool android = true) {
        int probes = 0;
        const int arch = ggml_hexagon_resolve_arch(android, requested, [&]() {
            ++probes;
            return raw;
        });
        CHECK(arch == expected, "raw=%d requested=%d android=%d -> v%d (got v%d)",
              raw, requested.value_or(0), (int) android, expected, arch);
        CHECK(probes == (android || !requested ? 1 : 0), "probe count=%d (android=%d)", probes, (int) android);
    };

    for (int raw : { 0, 68, 69, 72 }) {
        check(raw, std::nullopt, 0);
        check(raw, 73, 0);
        check(raw, std::nullopt, 0, false);
    }
    for (int raw : { 73, 75, 79, 81, 85 }) {
        check(raw, std::nullopt, raw);
        check(raw, raw, raw);
    }
    check(81, 79, 79);
    check(81, 69, 0);
    check(73, 75, 0);
    check(87, std::nullopt, 85);
    check(0, 81, 81, false);

    const int arch = ggml_hexagon_resolve_arch(true, std::nullopt, []() { return 85; });
    CHECK(ggml_hexagon_select_skel_arch(arch, { 79, 81 }) == 81, "fall back to an older packaged skel");
    CHECK(ggml_hexagon_select_skel_arch(73, { 79, 81 }) == 73, "do not force a newer packaged skel");
}

void test_valid_overrides() {
    EnvMap env = {
        { "GGML_HEXAGON_ARCH",                   "v81" },
        { "GGML_HEXAGON_LIBHTP_DIR",             "/opt/htp/lib" },
        { "GGML_HEXAGON_DMA64",                  "0" },
        { "GGML_HEXAGON_NHVX",                   "6" },
        { "GGML_HEXAGON_NHMX",                   "0" },
        { "GGML_HEXAGON_VTCM_SIZE",              "4M" },
        { "GGML_HEXAGON_VMEM",                   "2G" },
        { "GGML_HEXAGON_MBUF",                   "256M, 2G, 4G" },
        { "GGML_HEXAGON_HOSTBUF",                "0" },
        { "GGML_HEXAGON_POWER_MODE",             "Sustained_High_Performance" },
        { "GGML_HEXAGON_OPBATCH",                "1024" },
        { "GGML_HEXAGON_OPQUEUE",                "16" },
        { "GGML_HEXAGON_OPPOLL",                 "2" },
        { "GGML_HEXAGON_OPFUSION",               " 0x15" },
        { "GGML_HEXAGON_VTCM_PIN",               "0" },
        { "GGML_HEXAGON_GRAPH_CACHE_ENTRIES",    "128" },
        { "GGML_HEXAGON_COMPILED_BATCH_CACHE",   "0" },
        { "GGML_HEXAGON_MOE_HMX_PIPELINE",       "0" },
        { "GGML_HEXAGON_MOE_HMX_SERIAL",         "1" },
        { "GGML_HEXAGON_HMX_SMALLM_PIPELINE",    "0" },
        { "GGML_HEXAGON_4ROW",                   "0" },
        { "GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS","24" },
        { "GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS",  "16" },
        { "GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX",   "1" },
        { "GGML_HEXAGON_FUSE_WNORM",             "0" },
        { "GGML_HEXAGON_FUSE_ROUTER",            "0" },
        { "GGML_HEXAGON_FUSE_ATTN_ROPE",         "0" },
        { "GGML_HEXAGON_FUSE_QSA_EXPAND_ADD",    "0" },
        { "GGML_HEXAGON_RT_REPACK",              "0" },
        { "GGML_HEXAGON_OPFILTER",               "SOFT_MAX" },
        { "GGML_HEXAGON_OPBUFSTAT",              "1" },
        { "GGML_HEXAGON_VERBOSE",                "2" },
        { "GGML_HEXAGON_RTT_TRACE",              "/tmp/rtt.tsv" },
        { "GGML_HEXAGON_RTT_TRACE_V2",           "1" },
        { "GGML_HEXAGON_TRACE_BUF",              "1" },
        { "GGML_HEXAGON_DMA_PACE_MODE",          "2" },
        { "GGML_HEXAGON_DMA_PACE_L1",            "300" },
        { "GGML_HEXAGON_DMA_PACE_L2",            "500" },
        { "GGML_HEXAGON_DMA_PACE_SINGLE_FLIGHT", "0" },
        { "GGML_HEXAGON_DMA_PACE_HW_L1",         "12" },
        { "GGML_HEXAGON_DMA_PACE_HW_L2",         "10" }, // <= hw_l1 -> bumped to hw_l1 + 4
        { "LLAMA_Q4_DSP_BOUNDARY",               "5" },
        { "LLAMA_Q4_BOUNDARY_OP_MASK",           "42" },
        { "LLAMA_Q4_DSP_PROFILE_PATH",           "/tmp/q4.tsv" },
        { "LLAMA_Q4_FA_NUMERICS",                "2" },
        { "LLAMA_Q4_FA_FIXED_BC",                "128" },
        { "LLAMA_Q4_INDEXER_NUMERICS",           "2" },
        { "LLAMA_Q4_GDN_DIRECT_SLOT",            "0" },
        { "LLAMA_MOE_RESIZE_PROFILE",            "1" },
        { "LLAMA_MOE_TEST_FAIL_K8_MAP",          "1" },
    };

    const auto cfg = ggml_hexagon_config_parse(81, make_lookup(env), false);
    CHECK(cfg.warnings.empty(), "valid overrides produce zero warnings (got %zu)", cfg.warnings.size());
    CHECK(cfg.arch == 81, "arch override");
    CHECK(!cfg.dma64, "dma64 disabled on v81");
    CHECK(cfg.nhvx == 6 && cfg.nhmx == 0, "nhvx/nhmx");
    CHECK(cfg.vtcm_size == 4ul * 1024 * 1024, "vtcm_size=4M");
    CHECK(cfg.vmem == 2ul * 1024 * 1024 * 1024, "vmem=2G");
    CHECK(cfg.mbuf_dyn == 256ul * 1024 * 1024, "mbuf_dyn=256M");
    CHECK(cfg.mbuf_static == 2ul * 1024 * 1024 * 1024, "mbuf_static=2G");
    CHECK(cfg.mbuf_total == 4ul * 1024 * 1024 * 1024, "mbuf_total=4G");
    CHECK(!cfg.hostbuf, "hostbuf=0");
    CHECK(cfg.power_mode == HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE, "power_mode case-insensitive");
    CHECK(cfg.opbatch == 1024 && cfg.opqueue == 16, "opbatch/opqueue");
    CHECK(cfg.optrace == 1024 * HTP_TRACE_MAX_EVENTS + 131072, "optrace derived from overridden opbatch");
    CHECK(cfg.oppoll == 2, "oppoll=2");
    CHECK(cfg.opfusion == 0x15u, "opfusion hex");
    CHECK(cfg.vtcm_pin == 0, "vtcm_pin=0");
    CHECK(cfg.graph_cache_entries == 128, "graph_cache_entries=128");
    CHECK(cfg.compiled_batch_cache == 0, "compiled_batch_cache=0");
    CHECK(!cfg.moe_hmx_pipeline && cfg.moe_hmx_serial && !cfg.hmx_smallm_pipeline, "hmx pipeline flags");
    CHECK(cfg.disable_vec_dot_32x4, "GGML_HEXAGON_4ROW=0 disables 32x4");
    CHECK(cfg.mm_moe_hvx_first_max_nrows == 24, "moe hvx first max nrows");
    CHECK(cfg.has_mm_dense_hvx_override && cfg.mm_dense_hvx_max_rows == 16, "dense hvx max rows");
    CHECK(cfg.fuse_wnorm == 0 && cfg.fuse_router == 0 && cfg.fuse_attn_rope == 0 && cfg.fuse_qsa_expand_add == 0, "fusion switches");
    CHECK(cfg.rt_repack == 0 && cfg.opfilter == "SOFT_MAX", "repack/opfilter");
    CHECK(cfg.opbufstat == 1 && cfg.verbose == 2, "opbufstat/verbose");
    CHECK(cfg.rtt_trace == "/tmp/rtt.tsv" && cfg.rtt_trace_v2 == 1 && cfg.trace_buf, "trace options");
    CHECK(cfg.dma_bw.pace_mode == 2 && cfg.dma_bw.pace_l1 == 300 && cfg.dma_bw.pace_l2 == 500 && !cfg.dma_bw.single_flight, "dma pace");
    CHECK(cfg.dma_bw.hw_l1_gbps == 12.0 && cfg.dma_bw.hw_l2_gbps == 16.0, "dma hw_l2 bumped above hw_l1");
    CHECK(cfg.q4_dsp_boundary == 5 && cfg.q4_boundary_op_mask == 42, "q4 boundary");
    CHECK(cfg.q4_dsp_profile_path == "/tmp/q4.tsv", "q4 profile path");
    CHECK(cfg.q4_fa_numerics == 2 && cfg.q4_fa_fixed_bc == 128 && cfg.q4_indexer_numerics == 2, "q4 probes");
    CHECK(cfg.moe_resize_profile && cfg.test_fail_k8_map, "moe diagnostic flags");

    const std::string summary = ggml_hexagon_config_format_summary(cfg);
    CHECK(summary.find("overrides=none") == std::string::npos, "summary lists overrides");
    CHECK(summary.find("GGML_HEXAGON_ARCH=v81") != std::string::npos, "summary contains ARCH override");
    CHECK(summary.find("GGML_HEXAGON_LIBHTP_DIR=/opt/htp/lib") != std::string::npos, "summary contains LIBHTP_DIR override");
    CHECK(summary.find("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX=1") != std::string::npos, "summary contains SWIGLU_MMID_HMX override");
    CHECK(summary.find("LLAMA_Q4_GDN_DIRECT_SLOT=0") != std::string::npos, "summary contains Q4_GDN_DIRECT_SLOT override");
    CHECK(summary.find("GGML_HEXAGON_OPPOLL=2") != std::string::npos, "summary contains OPPOLL override");
    CHECK(summary.find("GGML_HEXAGON_DMA_PACE_MODE=2") != std::string::npos, "summary contains DMA_PACE_MODE override");
    CHECK(summary.find('\n') == std::string::npos, "overridden summary is single-line");
}

void test_invalid_clamping_and_deprecation() {
    EnvMap env = {
        { "GGML_HEXAGON_OPPOLL",                 "99" },
        { "GGML_HEXAGON_GRAPH_CACHE_ENTRIES",    "4096" },
        { "GGML_HEXAGON_POWER_MODE",             "turbo_invalid" },
        { "GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS","3" },
        { "GGML_HEXAGON_OPFUSION",               "-5" },
        { "GGML_HEXAGON_Q2K_4ROW",               "0" },
        { "GGML_HEXAGON_NDEV",                   "2" },
        { "GGML_HEXAGON_PROFILE",                "not_a_number" },
        { "GGML_HEXAGON_MBUF",                   ",2G" }, // partial: only static overridden
        { "LLAMA_Q4_DSP_BOUNDARY",               "9" },
    };

    // Android v73 clamps ndev=2 -> 1 as well
    const auto cfg = ggml_hexagon_config_parse(73, make_lookup(env), true);
    CHECK(cfg.oppoll == 2, "out-of-range OPPOLL clamped to 2");
    CHECK(has_warning_substr(cfg.warnings, "GGML_HEXAGON_OPPOLL"), "OPPOLL warning emitted");
    CHECK(cfg.graph_cache_entries == (int) GGML_HEXAGON_GRAPH_CACHE_MAX_ENTRIES, "graph cache clamped to max");
    CHECK(has_warning_substr(cfg.warnings, "GGML_HEXAGON_GRAPH_CACHE_ENTRIES"), "graph cache warning emitted");
    CHECK(cfg.power_mode == HTP_POWER_MODE_BURST, "unknown power mode falls back to burst");
    CHECK(has_warning_substr(cfg.warnings, "GGML_HEXAGON_POWER_MODE"), "power mode warning emitted");
    CHECK(cfg.mm_moe_hvx_first_max_nrows == 0, "out-of-range MOE_HVX_FIRST_MAX_NROWS falls back to 0");
    CHECK(has_warning_substr(cfg.warnings, "GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS"), "MOE_HVX warning emitted");
    CHECK(cfg.opfusion == 0, "negative OPFUSION -> 0");
    CHECK(cfg.disable_vec_dot_32x4, "legacy GGML_HEXAGON_Q2K_4ROW=0 works");
    CHECK(has_warning_substr(cfg.warnings, "GGML_HEXAGON_Q2K_4ROW"), "Q2K_4ROW deprecation warning emitted");
    CHECK(has_warning_substr(cfg.warnings, "GGML_HEXAGON_NDEV"), "NDEV deprecation warning emitted");
    CHECK(cfg.devices.size() == 1, "Android v73 clamps ndev=2 -> 1");
    CHECK(has_warning_substr(cfg.warnings, "forcing ndev to 1"), "Android v73 ndev clamp warning emitted");
    CHECK(cfg.profile == 0 && cfg.pmu_evt.empty(), "garbage PROFILE disables profiling cleanly");
    CHECK(has_warning_substr(cfg.warnings, "GGML_HEXAGON_PROFILE"), "PROFILE warning emitted");
    CHECK(cfg.mbuf_dyn == 512ul * 1024 * 1024 && cfg.mbuf_static == 2ul * 1024 * 1024 * 1024 && cfg.mbuf_total == 0,
          "partial MBUF preserves omitted defaults");
    CHECK(cfg.q4_dsp_boundary == 0, "invalid Q4_DSP_BOUNDARY ignored");

    // Non-numeric OPPOLL falls back to 0 with warning
    {
        EnvMap e2 = { { "GGML_HEXAGON_OPPOLL", "abc" } };
        const auto c2 = ggml_hexagon_config_parse(81, make_lookup(e2), false);
        CHECK(c2.oppoll == 0, "non-numeric OPPOLL falls back to 0");
        CHECK(has_warning_substr(c2.warnings, "is not an integer"), "non-numeric OPPOLL warning emitted");
    }

    // Precedence: GGML_HEXAGON_4ROW overrides GGML_HEXAGON_Q2K_4ROW
    {
        EnvMap e3 = { { "GGML_HEXAGON_4ROW", "1" }, { "GGML_HEXAGON_Q2K_4ROW", "0" } };
        const auto c3 = ggml_hexagon_config_parse(81, make_lookup(e3), false);
        CHECK(!c3.disable_vec_dot_32x4, "GGML_HEXAGON_4ROW=1 takes precedence over Q2K_4ROW=0");
        CHECK(c3.warnings.empty(), "no deprecation warning when canonical GGML_HEXAGON_4ROW is set");
    }

    // Invalid LLAMA_Q4_BOUNDARY_OP_MASK throws std::invalid_argument
    for (const char * bad : { "-1", "64", "abc", "12x" }) {
        EnvMap e_bad = { { "LLAMA_Q4_BOUNDARY_OP_MASK", bad } };
        bool threw = false;
        try {
            (void) ggml_hexagon_config_parse(81, make_lookup(e_bad), false);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        CHECK(threw, "invalid LLAMA_Q4_BOUNDARY_OP_MASK='%s' throws std::invalid_argument", bad);
    }
}

void test_devices_and_profile_parsing() {
    // Explicit device list + composite group
    {
        EnvMap env = {
            { "GGML_HEXAGON_DEVICES", "HTP0, HTP1:2, MDEV[0-1:3]" },
            { "GGML_HEXAGON_PROFILE", "0x1,0x2,0x3,0x4,0x5,0x6,0x7,0x8" },
        };
        const auto cfg = ggml_hexagon_config_parse(81, make_lookup(env), false);
        CHECK(cfg.warnings.empty(), "valid devices + 8-event PMU have 0 warnings");
        CHECK(cfg.devices.size() == 3, "3 devices parsed");
        CHECK(cfg.devices[0].name == "HTP0" && cfg.devices[0].physical_idx == 0 && cfg.devices[0].virtual_idx == 0, "dev 0");
        CHECK(cfg.devices[1].name == "HTP1:2" && cfg.devices[1].physical_idx == 1 && cfg.devices[1].virtual_idx == 2, "dev 1");
        CHECK(cfg.devices[2].name == "MDEV" && cfg.devices[2].physical_idx == 0 && cfg.devices[2].virtual_idx == 3 &&
              cfg.devices[2].mdev_group.size() == 1 && cfg.devices[2].mdev_group[0].physical_idx == 1, "dev 2 composite");
        CHECK(cfg.profile == 2 && cfg.pmu_evt.size() == 8 && cfg.pmu_evt[7] == 0x8u, "8-event custom PMU");
    }

    // Single-number clamping + profile=1 clears default pmu_evt
    {
        EnvMap env = {
            { "GGML_HEXAGON_DEVICES", "99" },
            { "GGML_HEXAGON_PROFILE", "1" },
        };
        const auto cfg = ggml_hexagon_config_parse(81, make_lookup(env), false);
        CHECK(cfg.devices.size() == GGML_HEXAGON_MAX_SESSIONS, "devices count clamped to MAX_SESSIONS");
        CHECK(cfg.profile == 1 && cfg.pmu_evt.empty(), "profile=1 clears default PMU list");
    }

    // Trace mode (3) is valid and clears default pmu_evt; unknown modes (4, 99)
    // must be rejected cleanly so unknown values cannot select uninitialized profiling data.
    {
        EnvMap env = { { "GGML_HEXAGON_PROFILE", "3" } };
        const auto cfg = ggml_hexagon_config_parse(81, make_lookup(env), false);
        CHECK(cfg.warnings.empty(), "profile=3 emits 0 warnings");
        CHECK(cfg.profile == 3 && cfg.pmu_evt.empty(), "profile=3 valid and clears PMU list");
    }
    for (const char * bad_mode : { "4", "99", "4294967295" }) {
        EnvMap env = { { "GGML_HEXAGON_PROFILE", bad_mode } };
        const auto cfg = ggml_hexagon_config_parse(81, make_lookup(env), false);
        CHECK(cfg.profile == 0 && cfg.pmu_evt.empty(),
              "unknown GGML_HEXAGON_PROFILE='%s' disables profiling (got %d)", bad_mode, cfg.profile);
        CHECK(has_warning_substr(cfg.warnings, "unsupported GGML_HEXAGON_PROFILE"),
              "unknown GGML_HEXAGON_PROFILE='%s' emits warning", bad_mode);
    }
}

void test_inline_resolvers_match_config() {
    EnvMap env = {
        { "GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS",    "8" },
        { "GGML_HEXAGON_MOE_HMX_PIPELINE",         "0" },
        { "GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS",  "64" },
        { "GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX",     "1" },
        { "LLAMA_Q4_GDN_DIRECT_SLOT",              "0" },
        { "GGML_HEXAGON_LIBHTP_DIR",               "/custom/skel" },
    };
    const auto lk = make_lookup(env);
    CHECK(ggml_hexagon_cfg_resolve_mm_dense_hvx_max_rows(-1, lk) == 8, "resolve mm_dense_hvx_max_rows");
    CHECK(!ggml_hexagon_cfg_resolve_moe_hmx_pipeline(true, lk), "resolve moe_hmx_pipeline");
    bool invalid = true;
    CHECK(ggml_hexagon_cfg_resolve_moe_hvx_first_max_nrows(0, lk, &invalid) == 64 && !invalid, "resolve moe_hvx_first_max_nrows");
    CHECK(ggml_hexagon_cfg_resolve_fuse_swiglu_mmid_hmx(lk), "resolve fuse_swiglu_mmid_hmx");
    CHECK(!ggml_hexagon_cfg_resolve_q4_gdn_direct_slot(lk), "resolve q4_gdn_direct_slot");
    CHECK(std::string(ggml_hexagon_cfg_resolve_libhtp_dir(lk)) == "/custom/skel", "resolve libhtp_dir");

    // Empty env falls back cleanly
    const EnvMap empty;
    const auto elk = make_lookup(empty);
    CHECK(ggml_hexagon_cfg_resolve_mm_dense_hvx_max_rows(-1, elk) == -1, "empty mm_dense fallback");
    CHECK(ggml_hexagon_cfg_resolve_moe_hmx_pipeline(true, elk), "empty moe_hmx_pipeline fallback");
    CHECK(ggml_hexagon_cfg_resolve_moe_hvx_first_max_nrows(16, elk, &invalid) == 16 && !invalid, "empty moe_hvx fallback");
    CHECK(!ggml_hexagon_cfg_resolve_fuse_swiglu_mmid_hmx(elk), "empty swiglu_mmid_hmx fallback");
    CHECK(ggml_hexagon_cfg_resolve_q4_gdn_direct_slot(elk), "empty q4_gdn_direct_slot fallback");
    CHECK(ggml_hexagon_cfg_resolve_libhtp_dir(elk) == nullptr, "empty libhtp_dir fallback");

    // LLAMA_Q4_GDN_DIRECT_SLOT boolean parity with src/llama-kv-config.h
    for (const char * off_val : { "0", "false", "FALSE", " off ", "\tNo\n" }) {
        EnvMap e = { { "LLAMA_Q4_GDN_DIRECT_SLOT", off_val } };
        CHECK(!ggml_hexagon_cfg_resolve_q4_gdn_direct_slot(make_lookup(e)),
              "q4_gdn_direct_slot='%s' must resolve false", off_val);
    }
    for (const char * on_val : { "1", "true", "TRUE", " on ", "yes", "  " }) {
        EnvMap e = { { "LLAMA_Q4_GDN_DIRECT_SLOT", on_val } };
        CHECK(ggml_hexagon_cfg_resolve_q4_gdn_direct_slot(make_lookup(e)),
              "q4_gdn_direct_slot='%s' must resolve true", on_val);
    }
}

void test_size_and_queue_parsing_guards() {
    // Non-finite, negative, and overflowing size strings must return 0 safely.
    for (const char * bad_sz : { "", "nan", "NaN", "inf", "INF", "-inf", "infM", "-1", "-4M", "abc", "1e300G", "1e400" }) {
        CHECK(ggml_hexagon_config_parse_size(bad_sz) == 0,
              "parse_size('%s') must return 0", bad_sz);
    }
    CHECK(ggml_hexagon_config_parse_size("512K") == 512ul * 1024, "parse_size('512K')");
    CHECK(ggml_hexagon_config_parse_size("4M") == 4ul * 1024 * 1024, "parse_size('4M')");
    CHECK(ggml_hexagon_config_parse_size("2G") == 2ul * 1024 * 1024 * 1024, "parse_size('2G')");
    CHECK(ggml_hexagon_config_parse_size("64") == 64ul * 1024 * 1024, "parse_size('64') default MiB");
    CHECK(ggml_hexagon_config_parse_size("1024", 1) == 1024ul, "parse_size('1024', 1)");

    // Invalid OPBATCH / OPQUEUE / OPTRACE values must warn and keep defaults.
    for (const char * bad_int : { "-1", "abc", "12x", "2147483648", "99999999999999999999999999" }) {
        EnvMap env = {
            { "GGML_HEXAGON_OPBATCH", bad_int },
            { "GGML_HEXAGON_OPQUEUE", bad_int },
            { "GGML_HEXAGON_OPTRACE", bad_int },
        };
        const auto cfg = ggml_hexagon_config_parse(81, make_lookup(env), false);
        const int expect_optrace = 2048 * HTP_TRACE_MAX_EVENTS + 131072;
        CHECK(cfg.opbatch == 2048, "bad OPBATCH='%s' preserves default 2048 (got %d)", bad_int, cfg.opbatch);
        CHECK(cfg.opqueue == 8, "bad OPQUEUE='%s' preserves default 8 (got %d)", bad_int, cfg.opqueue);
        CHECK(cfg.optrace == expect_optrace, "bad OPTRACE='%s' preserves default (got %d)", bad_int, cfg.optrace);
        CHECK(has_warning_substr(cfg.warnings, "GGML_HEXAGON_OPBATCH"), "bad OPBATCH='%s' warns", bad_int);
        CHECK(has_warning_substr(cfg.warnings, "GGML_HEXAGON_OPQUEUE"), "bad OPQUEUE='%s' warns", bad_int);
        CHECK(has_warning_substr(cfg.warnings, "GGML_HEXAGON_OPTRACE"), "bad OPTRACE='%s' warns", bad_int);
    }

    // Valid decimal/hex/whitespace-padded non-negative values parse cleanly.
    {
        EnvMap env = {
            { "GGML_HEXAGON_OPBATCH", " 0x400 " },
            { "GGML_HEXAGON_OPQUEUE", "12" },
            { "GGML_HEXAGON_OPTRACE", "0" },
        };
        const auto cfg = ggml_hexagon_config_parse(81, make_lookup(env), false);
        CHECK(cfg.warnings.empty(), "valid OPBATCH/OPQUEUE/OPTRACE emit 0 warnings");
        CHECK(cfg.opbatch == 1024 && cfg.opqueue == 12 && cfg.optrace == 0,
              "valid OPBATCH/OPQUEUE/OPTRACE parsed");
    }
}

void test_fault_injection_env_parsing() {
    // Default (unset) and explicit "0" stay completely dormant with 0 warnings/overrides.
    {
        EnvMap empty;
        const auto c_def = ggml_hexagon_config_parse(81, make_lookup(empty), false);
        CHECK(c_def.test_inject_error_once == 0u, "unset TEST_INJECT_ERROR_ONCE defaults to 0");
        CHECK(c_def.warnings.empty(), "unset TEST_INJECT_ERROR_ONCE emits 0 warnings");

        EnvMap zero = {{ "GGML_HEXAGON_TEST_INJECT_ERROR_ONCE", "0" }};
        const auto c_zero = ggml_hexagon_config_parse(81, make_lookup(zero), false);
        CHECK(c_zero.test_inject_error_once == 0u, "TEST_INJECT_ERROR_ONCE=0 stays dormant");
        CHECK(c_zero.warnings.empty(), "TEST_INJECT_ERROR_ONCE=0 emits 0 warnings");
        CHECK(c_zero.non_default_overrides.empty(), "TEST_INJECT_ERROR_ONCE=0 records 0 overrides");
    }

    // Valid non-fatal HTP_STATUS error codes (2..15 excluding HTP_STATUS_MOE_MISS=6).
    for (uint32_t code : { 2u, 3u, 4u, 5u, 7u, 15u }) {
        EnvMap env = {{ "GGML_HEXAGON_TEST_INJECT_ERROR_ONCE", " " + std::to_string(code) + " " }};
        const auto cfg = ggml_hexagon_config_parse(81, make_lookup(env), false);
        CHECK(cfg.test_inject_error_once == code,
              "TEST_INJECT_ERROR_ONCE=%u parsed (got %u)", code, cfg.test_inject_error_once);
        CHECK(cfg.warnings.empty(), "valid TEST_INJECT_ERROR_ONCE=%u emits 0 warnings", code);
        CHECK(ggml_hexagon_config_format_summary(cfg).find("GGML_HEXAGON_TEST_INJECT_ERROR_ONCE=" + std::to_string(code)) != std::string::npos,
              "valid TEST_INJECT_ERROR_ONCE=%u recorded in overrides summary", code);
    }

    // Invalid values (HTP_STATUS_OK=1, HTP_STATUS_MOE_MISS=6, negative, >15, ERANGE overflow,
    // whitespace-only, non-integer) stay dormant + warn.
    for (const char * bad : { "1", "6", "-1", "16", "999", "999999999999999999999999999", "   ", "abc", "5x", "0x5" }) {
        EnvMap env = {{ "GGML_HEXAGON_TEST_INJECT_ERROR_ONCE", bad }};
        const auto cfg = ggml_hexagon_config_parse(81, make_lookup(env), false);
        CHECK(cfg.test_inject_error_once == 0u,
              "invalid TEST_INJECT_ERROR_ONCE='%s' stays dormant (got %u)", bad, cfg.test_inject_error_once);
        CHECK(has_warning_substr(cfg.warnings, "GGML_HEXAGON_TEST_INJECT_ERROR_ONCE"),
              "invalid TEST_INJECT_ERROR_ONCE='%s' emits warning", bad);
    }
}

} // namespace

int main() {
    test_int_hmx();
    test_arch_defaults();
    test_arch_override_parsing();
    test_arch_probe_policy();
    test_valid_overrides();
    test_invalid_clamping_and_deprecation();
    test_devices_and_profile_parsing();
    test_inline_resolvers_match_config();
    test_size_and_queue_parsing_guards();
    test_fault_injection_env_parsing();

    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: test-hexagon-config (%d passed, %d failed)\n", g_pass, g_fail);
        return 1;
    }
    std::printf("PASS: test-hexagon-config (%d assertions passed)\n", g_pass);
    return 0;
}
