#include "common-runtime-config.h"
#include "q4-diag.h"
#include "speculative-adaptive.h"
#include "speculative-ddtree.h"
#include "speculative-ngram.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>

#define ASSERT_TRUE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

#define ASSERT_EQ(a, b) do { \
    const auto _a = (a); \
    const auto _b = (b); \
    if (!(_a == _b)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s != %s\n", __FILE__, __LINE__, #a, #b); \
        std::exit(1); \
    } \
} while (0)

#define ASSERT_NEAR(a, b, eps) do { \
    const double _a = static_cast<double>(a); \
    const double _b = static_cast<double>(b); \
    if (std::fabs(_a - _b) > (eps)) { \
        std::fprintf(stderr, "FAIL %s:%d: |%.6f - %.6f| > %.6f\n", __FILE__, __LINE__, _a, _b, (double)(eps)); \
        std::exit(1); \
    } \
} while (0)

namespace {

using env_map = std::unordered_map<std::string, std::string>;

auto make_lookup(const env_map & m) {
    return [&m](const char * key) -> const char * {
        auto it = m.find(key);
        return it == m.end() ? nullptr : it->second.c_str();
    };
}

struct ScopedEnv {
    std::string key;
    bool had_prev = false;
    std::string prev;

    ScopedEnv(const char * k, const char * val) : key(k) {
        if (const char * old = std::getenv(key.c_str())) {
            had_prev = true;
            prev = old;
        }
        set(val);
    }

    ~ScopedEnv() {
        if (had_prev) {
            set(prev.c_str());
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
};

void test_defaults_and_empty_summary() {
    const auto cfg = common_runtime_config::from_lookup(nullptr);
    ASSERT_EQ(cfg.draft_max_ctx, 0);
    ASSERT_TRUE(!cfg.dflash_causal);
    ASSERT_TRUE(cfg.dflash_fused_inject);
    ASSERT_TRUE(!cfg.dflash_fused_inject_denoise);
    ASSERT_TRUE(cfg.dflash_defer_process);
    ASSERT_EQ(cfg.spec_adaptive, -1);
    ASSERT_TRUE(!cfg.dspark_media_features);
    ASSERT_TRUE(!cfg.dspark_target_positions);
    ASSERT_TRUE(!cfg.a4_resync_after_reject);
    ASSERT_TRUE(!cfg.a4_guard_log);
    ASSERT_NEAR(cfg.a4_guard_tau, 0.0f, 1e-6);
    ASSERT_TRUE(!cfg.a4_allow_htp_pool);
    ASSERT_TRUE(cfg.a4_allow_htp_pool_raw.empty());
    ASSERT_TRUE(!cfg.dspark_a4_dev_pool);
    ASSERT_TRUE(!cfg.spec_a4_stats);
    ASSERT_TRUE(!cfg.spec_a4_timing);
    ASSERT_TRUE(!cfg.a4_rs_seq_present);
    ASSERT_TRUE(cfg.a4_rs_seq_raw.empty());
    ASSERT_TRUE(!cfg.aux_topk_dev);
    ASSERT_TRUE(!cfg.aux_topk_host);
    ASSERT_TRUE(!cfg.a4_pool_static);
    ASSERT_TRUE(!cfg.a4_state_hash);
    ASSERT_TRUE(!cfg.spec_margin_dbg);
    ASSERT_TRUE(cfg.a4_force_pool_cycles.empty());
    ASSERT_TRUE(cfg.a4_force_reject_cycles.empty());
    ASSERT_TRUE(!cfg.q4_rs_rows);
    ASSERT_TRUE(cfg.format_summary().empty());
}

void test_overrides_and_parsing_edge_cases() {
    const env_map m = {
        {"LLAMA_DRAFT_MAX_CTX",          "16384"},
        {"LLAMA_DFLASH_CAUSAL",          "1"},
        {"LLAMA_DFLASH_FUSED_INJECT",    "0"},
        {"LLAMA_DFLASH_FUSED_INJECT_DENOISE", "1"},
        {"LLAMA_DFLASH_DEFER_PROCESS",   "0"},
        {"LLAMA_SPEC_ADAPTIVE",          "false"},
        {"LLAMA_DSPARK_MEDIA_FEATURES",  "1"},
        {"LLAMA_DSPARK_TARGET_POSITIONS","1"},
        {"LLAMA_A4_RESYNC_AFTER_REJECT", "1"},
        {"LLAMA_A4_GUARD_LOG",           "1"},
        {"LLAMA_A4_GUARD_TAU",           "0.75"},
        {"LLAMA_A4_ALLOW_HTP_POOL",      "1"},
        {"LLAMA_DSPARK_A4_DEV_POOL",     "1"},
        {"LLAMA_SPEC_A4_STATS",          "1"},
        {"LLAMA_SPEC_A4_TIMING",         "1"},
        {"LLAMA_A4_RS_SEQ",              "8"},
        {"LLAMA_AUX_TOPK_DEV",           "1"},
        {"LLAMA_AUX_TOPK_HOST",          "1"},
        {"LLAMA_A4_POOL_STATIC",         "1"},
        {"LLAMA_A4_STATE_HASH",          "1"},
        {"LLAMA_SPEC_MARGIN_DBG",        "1"},
        {"LLAMA_A4_FORCE_POOL_CYCLE",    "41,42,0,-3,43"},
        {"LLAMA_A4_FORCE_REJECT_CYCLE",  "7,9"},
        {"LLAMA_Q4_RS_ROWS",             "1"},
    };
    const auto cfg = common_runtime_config::from_lookup(make_lookup(m));
    ASSERT_EQ(cfg.draft_max_ctx, 16384);
    ASSERT_TRUE(cfg.dflash_causal);
    ASSERT_TRUE(!cfg.dflash_fused_inject);
    ASSERT_TRUE(cfg.dflash_fused_inject_denoise);
    ASSERT_TRUE(!cfg.dflash_defer_process);
    ASSERT_EQ(cfg.spec_adaptive, 0);
    ASSERT_TRUE(cfg.dspark_media_features);
    ASSERT_TRUE(cfg.dspark_target_positions);
    ASSERT_TRUE(cfg.a4_resync_after_reject);
    ASSERT_TRUE(cfg.a4_guard_log);
    ASSERT_NEAR(cfg.a4_guard_tau, 0.75f, 1e-6);
    ASSERT_TRUE(cfg.a4_allow_htp_pool);
    ASSERT_EQ(cfg.a4_allow_htp_pool_raw, std::string("1"));
    ASSERT_TRUE(cfg.dspark_a4_dev_pool);
    ASSERT_TRUE(cfg.spec_a4_stats);
    ASSERT_TRUE(cfg.spec_a4_timing);
    ASSERT_TRUE(cfg.a4_rs_seq_present);
    ASSERT_EQ(cfg.a4_rs_seq_raw, std::string("8"));
    ASSERT_TRUE(cfg.aux_topk_dev);
    ASSERT_TRUE(cfg.aux_topk_host);
    ASSERT_TRUE(cfg.a4_pool_static);
    ASSERT_TRUE(cfg.a4_state_hash);
    ASSERT_TRUE(cfg.spec_margin_dbg);
    ASSERT_EQ(cfg.a4_force_pool_cycles.size(), size_t(3));
    ASSERT_TRUE(cfg.a4_force_pool_cycles.count(41) == 1);
    ASSERT_TRUE(cfg.a4_force_pool_cycles.count(42) == 1);
    ASSERT_TRUE(cfg.a4_force_pool_cycles.count(43) == 1);
    ASSERT_TRUE(cfg.a4_force_pool_cycles.count(0) == 0);
    ASSERT_EQ(cfg.a4_force_reject_cycles.size(), size_t(2));
    ASSERT_TRUE(cfg.a4_force_reject_cycles.count(7) == 1);
    ASSERT_TRUE(cfg.a4_force_reject_cycles.count(9) == 1);
    ASSERT_TRUE(cfg.q4_rs_rows);

    const std::string s1 = cfg.format_summary();
    const std::string s2 = cfg.format_summary();
    ASSERT_EQ(s1, s2);
    ASSERT_TRUE(s1.find("draft_max_ctx=16384") != std::string::npos);
    ASSERT_TRUE(s1.find("dflash_fused_inject=0") != std::string::npos);
    ASSERT_TRUE(s1.find("dflash_fused_inject_denoise=1") != std::string::npos);
    ASSERT_TRUE(s1.find("spec_adaptive=0") != std::string::npos);
    ASSERT_TRUE(s1.find("a4_allow_htp_pool=1") != std::string::npos);
    ASSERT_TRUE(s1.find("a4_force_pool_cycles=3") != std::string::npos);
    ASSERT_TRUE(s1.find("q4_rs_rows=1") != std::string::npos);

    // Invalid / boundary inputs preserve exact legacy semantics.
    const env_map invalid = {
        {"LLAMA_DRAFT_MAX_CTX",         "-42"},
        {"LLAMA_DFLASH_CAUSAL",         "0"},
        {"LLAMA_DFLASH_FUSED_INJECT_DENOISE", "10"},
        {"LLAMA_DFLASH_FUSED_INJECT",   "00"},     // only exact "0" disables
        {"LLAMA_DFLASH_DEFER_PROCESS",  "false"},  // only exact "0" disables
        {"LLAMA_SPEC_ADAPTIVE",         "off"},
        {"LLAMA_A4_GUARD_TAU",          "nan"},
        {"LLAMA_A4_ALLOW_HTP_POOL",     "yes"},    // only exact "1" enables; raw kept for warning
        {"LLAMA_A4_FORCE_POOL_CYCLE",   "abc,5"},  // stops at non-numeric prefix
        {"LLAMA_Q4_RS_ROWS",            "0"},
        {"LLAMA_A4_RS_SEQ",             ""},
    };
    const auto cfg_inv = common_runtime_config::from_lookup(make_lookup(invalid));
    ASSERT_EQ(cfg_inv.draft_max_ctx, 0);
    ASSERT_TRUE(!cfg_inv.dflash_causal);
    ASSERT_TRUE(cfg_inv.dflash_fused_inject);
    ASSERT_TRUE(!cfg_inv.dflash_fused_inject_denoise);
    ASSERT_TRUE(cfg_inv.dflash_defer_process);
    ASSERT_EQ(cfg_inv.spec_adaptive, 0);
    ASSERT_NEAR(cfg_inv.a4_guard_tau, 0.0f, 1e-6);
    ASSERT_TRUE(!cfg_inv.a4_allow_htp_pool);
    ASSERT_EQ(cfg_inv.a4_allow_htp_pool_raw, std::string("yes"));
    ASSERT_TRUE(cfg_inv.a4_force_pool_cycles.empty());
    ASSERT_TRUE(!cfg_inv.q4_rs_rows);
    ASSERT_TRUE(cfg_inv.a4_rs_seq_present);
    ASSERT_TRUE(cfg_inv.a4_rs_seq_raw.empty());

    // LLAMA_SPEC_ADAPTIVE="1" -> 1
    const env_map adapt_on = {{"LLAMA_SPEC_ADAPTIVE", "1"}};
    ASSERT_EQ(common_runtime_config::from_lookup(make_lookup(adapt_on)).spec_adaptive, 1);

    // Overflowing draft_max_ctx safely yields 0.
    const env_map overflow = {{"LLAMA_DRAFT_MAX_CTX", "999999999999999999999"}};
    ASSERT_EQ(common_runtime_config::from_lookup(make_lookup(overflow)).draft_max_ctx, 0);
}

void test_dynamic_env_reread_and_single_var_helpers() {
    {
        ScopedEnv e_ctx("LLAMA_DRAFT_MAX_CTX", nullptr);
        ScopedEnv e_rows("LLAMA_Q4_RS_ROWS", nullptr);
        ScopedEnv e_htp("LLAMA_A4_ALLOW_HTP_POOL", nullptr);
        ASSERT_EQ(common_runtime_config::draft_max_ctx_from_env(), 0);
        ASSERT_TRUE(!common_runtime_config::q4_rs_rows_from_env());
        ASSERT_TRUE(!common_runtime_config::from_env().a4_allow_htp_pool);

        e_ctx.set("8192");
        e_rows.set("1");
        e_htp.set("1");
        ASSERT_EQ(common_runtime_config::draft_max_ctx_from_env(), 8192);
        ASSERT_TRUE(common_runtime_config::q4_rs_rows_from_env());
        const auto c1 = common_runtime_config::from_env();
        ASSERT_EQ(c1.draft_max_ctx, 8192);
        ASSERT_TRUE(c1.q4_rs_rows);
        ASSERT_TRUE(c1.a4_allow_htp_pool);

        // Mutate again: must NOT be frozen by any static cache.
        e_ctx.set("4096");
        e_rows.set("0");
        e_htp.set("0");
        ASSERT_EQ(common_runtime_config::draft_max_ctx_from_env(), 4096);
        ASSERT_TRUE(!common_runtime_config::q4_rs_rows_from_env());
        const auto c2 = common_runtime_config::from_env();
        ASSERT_EQ(c2.draft_max_ctx, 4096);
        ASSERT_TRUE(!c2.q4_rs_rows);
        ASSERT_TRUE(!c2.a4_allow_htp_pool);
    }

    // q4diag env helpers routed through common_runtime_config::raw_env.
    {
        ScopedEnv e_ckpt("LLAMA_Q4_FORCE_CKPT", "1");
        ScopedEnv e_sync("LLAMA_Q4_RS_SYNC", "1");
        ScopedEnv e_a4("LLAMA_Q4_A4_FORCE", "1");
        ASSERT_TRUE(q4diag::env_force_ckpt());
        ASSERT_TRUE(q4diag::env_rs_sync());
        ASSERT_TRUE(q4diag::env_a4_force());

        e_ckpt.set("0");
        e_sync.set("0");
        e_a4.set("0");
        ASSERT_TRUE(!q4diag::env_force_ckpt());
        ASSERT_TRUE(!q4diag::env_rs_sync());
        ASSERT_TRUE(!q4diag::env_a4_force());
    }
}

void test_subsystem_apply_lookup_helpers() {
    // 1. Adaptive verify length
    {
        const env_map m = {
            {"LLAMA_SPEC_ADAPTIVE_LEN",          "1"},
            {"LLAMA_SPEC_ADAPTIVE_LEN_MIN",      "3"},
            {"LLAMA_SPEC_ADAPTIVE_LEN_MAX",      "99"},
            {"LLAMA_SPEC_ADAPTIVE_LEN_P_MIN",    "0.25"},
            {"LLAMA_SPEC_ADAPTIVE_LEN_ROW_COST", "0.20"},
            {"LLAMA_SPEC_ADAPTIVE_LEN_TEMP",     "1.5"},
            {"LLAMA_SPEC_ADAPTIVE_LEN_BUCKETS",  "1,3,5"},
        };
        const auto cfg = common_speculative_adaptive_len_apply_lookup(
            common_speculative_adaptive_len_config{}, make_lookup(m));
        ASSERT_TRUE(cfg.enabled);
        ASSERT_EQ(cfg.min_draft, 3);
        ASSERT_EQ(cfg.max_draft, COMMON_SPEC_ADAPTIVE_LEN_MAX_CAP);
        ASSERT_NEAR(cfg.p_surv_min, 0.25f, 1e-6);
        ASSERT_NEAR(cfg.row_cost_ratio, 0.20f, 1e-6);
        ASSERT_NEAR(cfg.temp, 1.5f, 1e-6);
        ASSERT_EQ(cfg.allowed_k_mask, (1u << 1) | (1u << 3) | (1u << 5));
    }

    // 2. IO-adaptive controller
    {
        const env_map m = {
            {"LLAMA_SPEC_IO_ADAPTIVE",          "0"},
            {"LLAMA_SPEC_IO_ADAPTIVE_WIN_CAP",  "false"},
            {"LLAMA_SPEC_IO_ADAPTIVE_MIN",      "2"},
            {"LLAMA_SPEC_IO_ADAPTIVE_COOLDOWN", "5"},
            {"LLAMA_SPEC_IO_ADAPTIVE_HYST",     "0.08"},
            {"LLAMA_SPEC_IO_ADAPTIVE_HIGH_HIT", "0.90"},
            {"LLAMA_SPEC_IO_ADAPTIVE_MISS_EXP", "0.75"},
        };
        const auto cfg = common_speculative_io_adaptive_apply_lookup(
            common_speculative_io_adaptive_config{}, make_lookup(m));
        ASSERT_TRUE(!cfg.enabled);
        ASSERT_TRUE(!cfg.win_cap_enabled);
        ASSERT_EQ(cfg.min_draft, 2);
        ASSERT_EQ(cfg.cooldown_steps, 5);
        ASSERT_NEAR(cfg.hysteresis, 0.08f, 1e-6);
        ASSERT_NEAR(cfg.high_hit_bypass, 0.90f, 1e-6);
        ASSERT_NEAR(cfg.miss_exp, 0.75f, 1e-6);
    }

    // 3. DDTree
    {
        const env_map m = {
            {"LLAMA_SPEC_DDTREE",           "1"},
            {"LLAMA_SPEC_DDTREE_ROWS",      "8"},
            {"LLAMA_SPEC_DDTREE_TOPK",      "4"},
            {"LLAMA_SPEC_DDTREE_MAX_DEPTH", "5"},
            {"LLAMA_SPEC_DDTREE_TEMP",      "0.8"},
            {"LLAMA_SPEC_DDTREE_MIN_PROB",  "0.12"},
        };
        const auto cfg = common_speculative_ddtree_apply_lookup(
            common_speculative_ddtree_config{}, make_lookup(m));
        ASSERT_TRUE(cfg.enabled);
        ASSERT_EQ(cfg.max_rows, 8);
        ASSERT_EQ(cfg.top_k, 4);
        ASSERT_EQ(cfg.max_depth, 5);
        ASSERT_NEAR(cfg.temp, 0.8f, 1e-6);
        ASSERT_NEAR(cfg.min_cum_prob, 0.12f, 1e-6);
    }

    // 4. N-gram pre-matcher
    {
        const env_map m = {
            {"LLAMA_SPEC_NGRAM_PREMATCH",     "1"},
            {"LLAMA_SPEC_NGRAM_MIN",          "3"},
            {"LLAMA_SPEC_NGRAM_MAX_GRAM",     "10"},
            {"LLAMA_SPEC_NGRAM_AMBIG_MIN",    "5"},
            {"LLAMA_SPEC_NGRAM_MIN_DRAFT",    "2"},
            {"LLAMA_SPEC_NGRAM_MAX_DRAFT",    "6"},
            {"LLAMA_SPEC_NGRAM_WINDOW",       "4096"},
            {"LLAMA_SPEC_NGRAM_COOLDOWN",     "4"},
            {"LLAMA_SPEC_NGRAM_MAX_COOLDOWN", "16"},
            {"LLAMA_SPEC_NGRAM_UNIQUE",       "0"},
            {"LLAMA_SPEC_NGRAM_LONG_CTX_KV",        "4096"},
            {"LLAMA_SPEC_NGRAM_LONG_CTX_MIN",       "6"},
            {"LLAMA_SPEC_NGRAM_LONG_CTX_AMBIG_MIN", "8"},
            {"LLAMA_SPEC_NGRAM_INFLATED_MAX_DRAFT", "3"},
            {"LLAMA_SPEC_NGRAM_K0_FALLBACK",        "0"},
            {"LLAMA_SPEC_NGRAM_NEURAL_HI_PGEO",     "0.75"},
            {"LLAMA_SPEC_NGRAM_NEURAL_HI_MIN",      "7"},
            {"LLAMA_SPEC_NGRAM_NEURAL_HI_AMBIG_MIN","9"},
        };
        const auto cfg = common_speculative_ngram_apply_lookup(
            common_speculative_ngram_config{}, make_lookup(m));
        ASSERT_TRUE(cfg.enabled);
        ASSERT_EQ(cfg.n_min, 3);
        ASSERT_EQ(cfg.n_max_gram, 10);
        ASSERT_EQ(cfg.n_ambig_min, 5);
        ASSERT_EQ(cfg.min_draft, 2);
        ASSERT_EQ(cfg.max_draft, 6);
        ASSERT_EQ(cfg.max_window, 4096);
        ASSERT_EQ(cfg.cooldown_steps, 4);
        ASSERT_EQ(cfg.max_cooldown_steps, 16);
        ASSERT_TRUE(!cfg.require_unique);
        ASSERT_EQ(cfg.long_ctx_n_kv, 4096);
        ASSERT_EQ(cfg.long_ctx_n_min, 6);
        ASSERT_EQ(cfg.long_ctx_ambig_min, 8);
        ASSERT_EQ(cfg.inflated_max_draft, 3);
        ASSERT_TRUE(!cfg.fallback_on_k0);
        ASSERT_NEAR(cfg.neural_hi_p_geo, 0.75f, 1e-6);
        ASSERT_EQ(cfg.neural_hi_n_min, 7);
        ASSERT_EQ(cfg.neural_hi_ambig_min, 9);
    }

    // 5. DSpine conf-cutoff & hit-rate gate
    {
        const env_map m = {
            {"LLAMA_DSPINE_CONF_CUTOFF",              "on"},
            {"LLAMA_DSPINE_CONF_MIN_P",               "0.30"},
            {"LLAMA_DSPINE_CONF_MIN_CUM",             "0.20"},
            {"LLAMA_DSPINE_CONF_MIN_KEEP",            "3"},
            {"LLAMA_DSPINE_CONF_BYPASS_P_GEO",        "0.82"},
            {"LLAMA_DSPINE_CONF_HIT_ENABLE",          "0.90"},
            {"LLAMA_DSPINE_CONF_HIT_DISABLE",         "0.95"},
            {"LLAMA_DSPINE_CONF_HIT_MIN_UPDATES",     "10"},
            {"LLAMA_DSPINE_CONF_LOW_RESIDENCY_RATIO", "0.45"},
        };
        const auto cfg = common_speculative_dspine_conf_apply_lookup(
            common_speculative_dspine_conf_config{}, make_lookup(m));
        ASSERT_EQ(cfg.mode, COMMON_SPEC_DSPINE_CONF_MODE_FORCE_ON);
        ASSERT_NEAR(cfg.p_min_tok, 0.30f, 1e-6);
        ASSERT_NEAR(cfg.p_min_cum, 0.20f, 1e-6);
        ASSERT_EQ(cfg.min_keep, 3);
        ASSERT_NEAR(cfg.bypass_p_geo, 0.82f, 1e-6);
        ASSERT_NEAR(cfg.hit_gate_enable, 0.90f, 1e-6);
        ASSERT_NEAR(cfg.hit_gate_disable, 0.95f, 1e-6);
        ASSERT_EQ(cfg.hit_gate_min_updates, 10u);
        ASSERT_NEAR(cfg.hit_gate_low_residency_ratio, 0.45f, 1e-6);

        // Bounds clamping / invalid values for cold-start warmup envs.
        const env_map m_clamp = {
            {"LLAMA_DSPINE_CONF_HIT_MIN_UPDATES",     "999"},
            {"LLAMA_DSPINE_CONF_LOW_RESIDENCY_RATIO", "1.5"},
        };
        const auto cfg_clamp = common_speculative_dspine_conf_apply_lookup(
            common_speculative_dspine_conf_config{}, make_lookup(m_clamp));
        ASSERT_EQ(cfg_clamp.hit_gate_min_updates, 64u);
        ASSERT_NEAR(cfg_clamp.hit_gate_low_residency_ratio, 0.39f, 1e-6);

        const env_map m_zero = {
            {"LLAMA_DSPINE_CONF_HIT_MIN_UPDATES",     "0"},
            {"LLAMA_DSPINE_CONF_LOW_RESIDENCY_RATIO", "0.0"},
        };
        const auto cfg_zero = common_speculative_dspine_conf_apply_lookup(
            common_speculative_dspine_conf_config{}, make_lookup(m_zero));
        ASSERT_EQ(cfg_zero.hit_gate_min_updates, 0u);
        ASSERT_NEAR(cfg_zero.hit_gate_low_residency_ratio, 0.0f, 1e-6);

        // Single-sided threshold override clamps cleanly so enable <= disable.
        const env_map m_hi_only = {
            {"LLAMA_DSPINE_CONF_CUTOFF",      "auto"},
            {"LLAMA_DSPINE_CONF_HIT_DISABLE", "0.88"},
        };
        const auto cfg_hi = common_speculative_dspine_conf_apply_lookup(
            common_speculative_dspine_conf_config{}, make_lookup(m_hi_only));
        ASSERT_EQ(cfg_hi.mode, COMMON_SPEC_DSPINE_CONF_MODE_AUTO);
        ASSERT_NEAR(cfg_hi.hit_gate_enable, 0.88f, 1e-6);
        ASSERT_NEAR(cfg_hi.hit_gate_disable, 0.88f, 1e-6);

        const env_map m_lo_only = {
            {"LLAMA_DSPINE_CONF_CUTOFF",     "false"},
            {"LLAMA_DSPINE_CONF_HIT_ENABLE", "0.96"},
        };
        const auto cfg_lo = common_speculative_dspine_conf_apply_lookup(
            common_speculative_dspine_conf_config{}, make_lookup(m_lo_only));
        ASSERT_EQ(cfg_lo.mode, COMMON_SPEC_DSPINE_CONF_MODE_FORCE_OFF);
        ASSERT_NEAR(cfg_lo.hit_gate_enable, 0.96f, 1e-6);
        ASSERT_NEAR(cfg_lo.hit_gate_disable, 0.96f, 1e-6);
    }

    // 6. Unified 2-Layer Env Surface: Outer (LLAMA_SPEC_DEPTH_*) & Inner (LLAMA_SPEC_PRUNE_*)
    //    Strict precedence: new unified > legacy alias > default.
    {
        // 6a. Outer LLAMA_SPEC_DEPTH_* beats legacy LLAMA_SPEC_IO_ADAPTIVE* when both set
        const env_map m_depth_both = {
            {"LLAMA_SPEC_DEPTH_MODE",           "legacy"},
            {"LLAMA_SPEC_IO_ADAPTIVE",          "1"},
            {"LLAMA_SPEC_DEPTH_MIN",            "3"},
            {"LLAMA_SPEC_IO_ADAPTIVE_MIN",      "1"},
            {"LLAMA_SPEC_DEPTH_WIN_CAP",        "0"},
            {"LLAMA_SPEC_IO_ADAPTIVE_WIN_CAP",  "1"},
            {"LLAMA_SPEC_DEPTH_LONG_CTX_KV",    "8192"},
            {"LLAMA_SPEC_DEPTH_HYST",           "0.11"},
            {"LLAMA_SPEC_IO_ADAPTIVE_HYST",     "0.05"},
            {"LLAMA_SPEC_DEPTH_COOLDOWN",       "7"},
            {"LLAMA_SPEC_IO_ADAPTIVE_COOLDOWN", "2"},
            {"LLAMA_SPEC_DEPTH_HIGH_HIT",       "0.97"},
            {"LLAMA_SPEC_IO_ADAPTIVE_HIGH_HIT", "0.88"},
            {"LLAMA_SPEC_DEPTH_MISS_EXP",       "0.70"},
            {"LLAMA_SPEC_IO_ADAPTIVE_MISS_EXP", "0.95"},
        };
        const auto d_both = common_speculative_io_adaptive_apply_lookup(
            common_speculative_io_adaptive_config{}, make_lookup(m_depth_both));
        ASSERT_EQ(d_both.depth_mode, COMMON_SPEC_DEPTH_MODE_LEGACY);
        ASSERT_TRUE(d_both.depth_mode_explicit);
        ASSERT_TRUE(!d_both.enabled);
        ASSERT_EQ(d_both.min_draft, 3);
        ASSERT_TRUE(!d_both.win_cap_enabled);
        ASSERT_EQ(d_both.zero_bypass_min_n_kv, 8192);
        ASSERT_NEAR(d_both.hysteresis, 0.11f, 1e-6);
        ASSERT_EQ(d_both.cooldown_steps, 7);
        ASSERT_NEAR(d_both.high_hit_bypass, 0.97f, 1e-6);
        ASSERT_NEAR(d_both.miss_exp, 0.70f, 1e-6);

        // All 4 LLAMA_SPEC_DEPTH_MODE values: auto, io, legacy, off
        const auto d_auto = common_speculative_io_adaptive_apply_lookup(
            common_speculative_io_adaptive_config{}, make_lookup({{"LLAMA_SPEC_DEPTH_MODE", "auto"}, {"LLAMA_SPEC_IO_ADAPTIVE", "0"}}));
        ASSERT_EQ(d_auto.depth_mode, COMMON_SPEC_DEPTH_MODE_AUTO);
        ASSERT_TRUE(d_auto.enabled);

        const auto d_io = common_speculative_io_adaptive_apply_lookup(
            common_speculative_io_adaptive_config{}, make_lookup({{"LLAMA_SPEC_DEPTH_MODE", "io"}, {"LLAMA_SPEC_IO_ADAPTIVE", "0"}}));
        ASSERT_EQ(d_io.depth_mode, COMMON_SPEC_DEPTH_MODE_IO);
        ASSERT_TRUE(d_io.enabled);

        const auto d_off = common_speculative_io_adaptive_apply_lookup(
            common_speculative_io_adaptive_config{}, make_lookup({{"LLAMA_SPEC_DEPTH_MODE", "off"}, {"LLAMA_SPEC_IO_ADAPTIVE", "1"}}));
        ASSERT_EQ(d_off.depth_mode, COMMON_SPEC_DEPTH_MODE_OFF);
        ASSERT_TRUE(!d_off.enabled);

        // Invalid unified value falls back cleanly to legacy alias
        const auto d_inv_fb = common_speculative_io_adaptive_apply_lookup(
            common_speculative_io_adaptive_config{}, make_lookup({
                {"LLAMA_SPEC_DEPTH_MODE",      "bogus"},
                {"LLAMA_SPEC_IO_ADAPTIVE",     "0"},
                {"LLAMA_SPEC_DEPTH_MIN",       "not_an_int"},
                {"LLAMA_SPEC_IO_ADAPTIVE_MIN", "2"},
            }));
        ASSERT_TRUE(!d_inv_fb.depth_mode_explicit);
        ASSERT_TRUE(!d_inv_fb.enabled);
        ASSERT_EQ(d_inv_fb.min_draft, 2);
        ASSERT_EQ(d_inv_fb.zero_bypass_min_n_kv, 4096); // default 4096

        // 6b. Inner LLAMA_SPEC_PRUNE_* beats legacy LLAMA_DSPINE_CONF_* when both set
        const env_map m_prune_dspine = {
            {"LLAMA_SPEC_PRUNE_MODE",         "utility"},
            {"LLAMA_DSPINE_CONF_CUTOFF",      "off"},
            {"LLAMA_SPEC_PRUNE_MIN_KEEP",     "3"},
            {"LLAMA_DSPINE_CONF_MIN_KEEP",    "1"},
            {"LLAMA_SPEC_PRUNE_MIN_P",        "0.33"},
            {"LLAMA_DSPINE_CONF_MIN_P",       "0.10"},
            {"LLAMA_SPEC_PRUNE_MIN_CUM",      "0.22"},
            {"LLAMA_DSPINE_CONF_MIN_CUM",     "0.05"},
            {"LLAMA_SPEC_PRUNE_ROW_COST",     "0.18"},
            {"LLAMA_SPEC_PRUNE_BYPASS_P_GEO", "0.84"},
            {"LLAMA_DSPINE_CONF_BYPASS_P_GEO","0.60"},
        };
        const auto p_dsp = common_speculative_dspine_conf_apply_lookup(
            common_speculative_dspine_conf_config{}, make_lookup(m_prune_dspine));
        ASSERT_EQ(p_dsp.mode, COMMON_SPEC_DSPINE_CONF_MODE_UTILITY);
        ASSERT_EQ(p_dsp.min_keep, 3);
        ASSERT_NEAR(p_dsp.p_min_tok, 0.33f, 1e-6);
        ASSERT_NEAR(p_dsp.p_min_cum, 0.22f, 1e-6);
        ASSERT_TRUE(p_dsp.row_cost_explicit);
        ASSERT_NEAR(p_dsp.row_cost_ratio, 0.18f, 1e-6);
        ASSERT_NEAR(p_dsp.bypass_p_geo, 0.84f, 1e-6);

        // 6c. Inner LLAMA_SPEC_PRUNE_* beats legacy LLAMA_SPEC_ADAPTIVE_LEN* when both set
        const env_map m_prune_alen = {
            {"LLAMA_SPEC_PRUNE_MODE",            "auto"},
            {"LLAMA_SPEC_ADAPTIVE_LEN",          "0"},
            {"LLAMA_SPEC_PRUNE_MIN_KEEP",        "4"},
            {"LLAMA_SPEC_ADAPTIVE_LEN_MIN",      "1"},
            {"LLAMA_SPEC_PRUNE_MIN_CUM",         "0.19"},
            {"LLAMA_SPEC_ADAPTIVE_LEN_P_MIN",    "0.04"},
            {"LLAMA_SPEC_PRUNE_ROW_COST",        "0.14"},
            {"LLAMA_SPEC_ADAPTIVE_LEN_ROW_COST", "0.30"},
            {"LLAMA_SPEC_PRUNE_BYPASS_P_GEO",    "0.81"},
        };
        const auto p_al = common_speculative_adaptive_len_apply_lookup(
            common_speculative_adaptive_len_config{}, make_lookup(m_prune_alen));
        ASSERT_TRUE(p_al.enabled);
        ASSERT_TRUE(p_al.couple_outer_row_cost);
        ASSERT_EQ(p_al.min_draft, 4);
        ASSERT_NEAR(p_al.p_surv_min, 0.19f, 1e-6);
        ASSERT_TRUE(p_al.row_cost_explicit);
        ASSERT_NEAR(p_al.row_cost_ratio, 0.14f, 1e-6);
        ASSERT_NEAR(p_al.bypass_p_geo, 0.81f, 1e-6);
    }
}

void test_common_utility_env_helpers() {
    // NO_COLOR (https://no-color.org/): only non-empty disables colors.
    ASSERT_TRUE(!common_runtime_config::is_no_color_env(nullptr));
    ASSERT_TRUE(!common_runtime_config::is_no_color_env(""));
    ASSERT_TRUE(common_runtime_config::is_no_color_env("1"));
    ASSERT_TRUE(common_runtime_config::is_no_color_env("0"));

    // TERM: only exact "dumb" disables colors.
    ASSERT_TRUE(!common_runtime_config::is_dumb_term_env(nullptr));
    ASSERT_TRUE(!common_runtime_config::is_dumb_term_env(""));
    ASSERT_TRUE(!common_runtime_config::is_dumb_term_env("xterm-256color"));
    ASSERT_TRUE(common_runtime_config::is_dumb_term_env("dumb"));

    // MODEL_ENDPOINT / HF_ENDPOINT resolution & trailing slash normalization.
    ASSERT_EQ(common_runtime_config::resolve_model_endpoint(nullptr, nullptr),
              std::string("https://huggingface.co/"));
    ASSERT_EQ(common_runtime_config::resolve_model_endpoint(nullptr, "https://hf-mirror.com"),
              std::string("https://hf-mirror.com/"));
    ASSERT_EQ(common_runtime_config::resolve_model_endpoint(nullptr, "https://hf-mirror.com/"),
              std::string("https://hf-mirror.com/"));
    ASSERT_EQ(common_runtime_config::resolve_model_endpoint("https://models.example.com", "https://hf-mirror.com"),
              std::string("https://models.example.com/"));
    // Empty string is safe (no UB on .back()) and preserves non-null precedence.
    ASSERT_EQ(common_runtime_config::resolve_model_endpoint("", "https://hf-mirror.com"),
              std::string(""));

    // Non-empty string env parsing (used by server-http GCP AIP_* vars).
    ASSERT_EQ(common_runtime_config::parse_non_empty_env(nullptr, "8080"),
              std::string("8080"));
    ASSERT_EQ(common_runtime_config::parse_non_empty_env("", "8080"),
              std::string("8080"));
    ASSERT_EQ(common_runtime_config::parse_non_empty_env("9090", "8080"),
              std::string("9090"));
    ASSERT_EQ(common_runtime_config::parse_non_empty_env("predict", "/predict", true),
              std::string("/predict"));
    ASSERT_EQ(common_runtime_config::parse_non_empty_env("/custom", "/predict", true),
              std::string("/custom"));
    ASSERT_EQ(common_runtime_config::parse_non_empty_env("", "", true),
              std::string(""));

    // Live env lookup via read_non_empty_env (no static caching).
    {
        ScopedEnv e_mode("AIP_MODE", nullptr);
        ScopedEnv e_route("AIP_PREDICT_ROUTE", nullptr);
        ASSERT_EQ(common_runtime_config::read_non_empty_env("AIP_MODE", ""), std::string(""));
        ASSERT_EQ(common_runtime_config::read_non_empty_env("AIP_PREDICT_ROUTE", "/predict", true),
                  std::string("/predict"));

        e_mode.set("PREDICTION");
        e_route.set("v1/predict");
        ASSERT_EQ(common_runtime_config::read_non_empty_env("AIP_MODE", ""), std::string("PREDICTION"));
        ASSERT_EQ(common_runtime_config::read_non_empty_env("AIP_PREDICT_ROUTE", "/predict", true),
                  std::string("/v1/predict"));

        e_route.set("");
        ASSERT_EQ(common_runtime_config::read_non_empty_env("AIP_PREDICT_ROUTE", "/predict", true),
                  std::string("/predict"));
    }
}

} // namespace

int main() {
    test_defaults_and_empty_summary();
    test_overrides_and_parsing_edge_cases();
    test_dynamic_env_reread_and_single_var_helpers();
    test_subsystem_apply_lookup_helpers();
    test_common_utility_env_helpers();
    std::printf("test-spec-runtime-config: ALL PASSED\n");
    return 0;
}
